//! Model downloader for Hugging Face Hub
//!
//! Downloads models in shards with resume support and progress reporting.

use crate::{integrity::IntegrityChecker, LoaderError};
use futures::StreamExt;
use indicatif::{ProgressBar, ProgressStyle};
use reqwest::Client;
use std::path::{Path, PathBuf};
use tokio::fs::{self, File};
use tokio::io::AsyncWriteExt;

/// Download progress callback
pub type DownloadProgress = Box<dyn Fn(DownloadStatus) + Send + Sync>;

/// Status update during download
#[derive(Debug, Clone)]
pub enum DownloadStatus {
    /// Starting download of a file
    Starting { filename: String, total_bytes: u64 },
    /// Progress update
    Progress {
        filename: String,
        downloaded_bytes: u64,
        total_bytes: u64,
    },
    /// File download complete
    Completed { filename: String },
    /// Verifying integrity
    Verifying { filename: String },
    /// All downloads complete
    AllComplete,
    /// Error occurred
    Error { filename: String, message: String },
}

/// Configuration for model downloading
#[derive(Debug, Clone)]
pub struct DownloadConfig {
    /// Hugging Face Hub base URL
    pub hub_url: String,
    /// Chunk size for streaming downloads (256MB default)
    pub chunk_size: usize,
    /// Whether to verify SHA-256 checksums
    pub verify_integrity: bool,
    /// Number of retries for failed downloads
    pub max_retries: u32,
    /// Request timeout in seconds
    pub timeout_secs: u64,
}

impl Default for DownloadConfig {
    fn default() -> Self {
        Self {
            hub_url: "https://huggingface.co".to_string(),
            chunk_size: 256 * 1024 * 1024, // 256MB
            verify_integrity: true,
            max_retries: 3,
            timeout_secs: 300,
        }
    }
}

/// Model downloader with progress reporting and integrity verification
pub struct ModelDownloader {
    client: Client,
    config: DownloadConfig,
}

impl ModelDownloader {
    /// Create a new downloader with default configuration
    pub fn new() -> Result<Self, LoaderError> {
        Self::with_config(DownloadConfig::default())
    }

    /// Create a new downloader with custom configuration
    pub fn with_config(config: DownloadConfig) -> Result<Self, LoaderError> {
        let client = Client::builder()
            .timeout(std::time::Duration::from_secs(config.timeout_secs))
            .build()
            .map_err(|e| LoaderError::DownloadError(e.to_string()))?;

        Ok(Self { client, config })
    }

    /// Download a model from Hugging Face Hub
    ///
    /// # Arguments
    /// * `repo_id` - Repository ID (e.g., "google/gemma-4-E2B-it")
    /// * `output_dir` - Directory to save the model
    /// * `progress` - Optional progress callback
    ///
    /// # Returns
    /// Path to the downloaded model directory
    pub async fn download(
        &self,
        repo_id: &str,
        output_dir: &Path,
        progress: Option<DownloadProgress>,
    ) -> Result<PathBuf, LoaderError> {
        // Create output directory
        fs::create_dir_all(output_dir)
            .await
            .map_err(|e| LoaderError::IoError(e))?;

        // Fetch file list from the repository
        let files = self.fetch_file_list(repo_id).await?;

        tracing::info!("Found {} files to download for {}", files.len(), repo_id);

        // Download each file
        for file_info in &files {
            self.download_file(repo_id, file_info, output_dir, progress.as_ref())
                .await?;
        }

        if let Some(ref cb) = progress {
            cb(DownloadStatus::AllComplete);
        }

        Ok(output_dir.to_path_buf())
    }

    /// Fetch the list of files in a repository
    async fn fetch_file_list(&self, repo_id: &str) -> Result<Vec<FileInfo>, LoaderError> {
        let url = format!(
            "{}/api/models/{}/tree/main",
            self.config.hub_url, repo_id
        );

        let response = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| LoaderError::DownloadError(e.to_string()))?;

        if !response.status().is_success() {
            return Err(LoaderError::DownloadError(format!(
                "Failed to fetch file list: HTTP {}",
                response.status()
            )));
        }

        let items: Vec<HfTreeItem> = response
            .json()
            .await
            .map_err(|e| LoaderError::DownloadError(e.to_string()))?;

        // Filter to important files and convert to FileInfo
        let files: Vec<FileInfo> = items
            .into_iter()
            .filter(|item| {
                item.item_type == "file"
                    && (item.path.ends_with(".safetensors")
                        || item.path.ends_with(".json")
                        || item.path == "tokenizer.model"
                        || item.path.ends_with(".txt"))
            })
            .map(|item| FileInfo {
                path: item.path,
                size: item.size.unwrap_or(0),
                sha256: item.lfs.map(|l| l.sha256),
            })
            .collect();

        Ok(files)
    }

    /// Download a single file
    async fn download_file(
        &self,
        repo_id: &str,
        file_info: &FileInfo,
        output_dir: &Path,
        progress: Option<&DownloadProgress>,
    ) -> Result<(), LoaderError> {
        let url = format!(
            "{}/{}/resolve/main/{}",
            self.config.hub_url, repo_id, file_info.path
        );

        let output_path = output_dir.join(&file_info.path);

        // Create parent directories if needed
        if let Some(parent) = output_path.parent() {
            fs::create_dir_all(parent)
                .await
                .map_err(|e| LoaderError::IoError(e))?;
        }

        // Check if file already exists with correct size
        if output_path.exists() {
            if let Ok(metadata) = fs::metadata(&output_path).await {
                if metadata.len() == file_info.size {
                    tracing::info!("Skipping {} (already exists)", file_info.path);
                    if let Some(cb) = progress {
                        cb(DownloadStatus::Completed {
                            filename: file_info.path.clone(),
                        });
                    }
                    return Ok(());
                }
            }
        }

        if let Some(cb) = progress {
            cb(DownloadStatus::Starting {
                filename: file_info.path.clone(),
                total_bytes: file_info.size,
            });
        }

        // Download with retries
        let mut retries = 0;
        loop {
            match self
                .download_file_inner(&url, &output_path, file_info, progress)
                .await
            {
                Ok(()) => break,
                Err(e) if retries < self.config.max_retries => {
                    retries += 1;
                    tracing::warn!(
                        "Download failed for {}, retry {}/{}: {}",
                        file_info.path,
                        retries,
                        self.config.max_retries,
                        e
                    );
                    tokio::time::sleep(std::time::Duration::from_secs(2_u64.pow(retries))).await;
                }
                Err(e) => return Err(e),
            }
        }

        // Verify integrity if SHA256 is available
        if self.config.verify_integrity {
            if let Some(ref expected_sha256) = file_info.sha256 {
                if let Some(cb) = progress {
                    cb(DownloadStatus::Verifying {
                        filename: file_info.path.clone(),
                    });
                }

                let actual_sha256 = IntegrityChecker::sha256_file(&output_path).await?;
                if actual_sha256 != *expected_sha256 {
                    return Err(LoaderError::IntegrityError {
                        expected: expected_sha256.clone(),
                        actual: actual_sha256,
                    });
                }
            }
        }

        if let Some(cb) = progress {
            cb(DownloadStatus::Completed {
                filename: file_info.path.clone(),
            });
        }

        Ok(())
    }

    /// Inner download function (no retries)
    async fn download_file_inner(
        &self,
        url: &str,
        output_path: &Path,
        file_info: &FileInfo,
        progress: Option<&DownloadProgress>,
    ) -> Result<(), LoaderError> {
        let response = self
            .client
            .get(url)
            .send()
            .await
            .map_err(|e| LoaderError::DownloadError(e.to_string()))?;

        if !response.status().is_success() {
            return Err(LoaderError::DownloadError(format!(
                "Failed to download {}: HTTP {}",
                file_info.path,
                response.status()
            )));
        }

        let mut file = File::create(output_path)
            .await
            .map_err(|e| LoaderError::IoError(e))?;

        let mut stream = response.bytes_stream();
        let mut downloaded: u64 = 0;

        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|e| LoaderError::DownloadError(e.to_string()))?;

            file.write_all(&chunk)
                .await
                .map_err(|e| LoaderError::IoError(e))?;

            downloaded += chunk.len() as u64;

            if let Some(cb) = progress {
                cb(DownloadStatus::Progress {
                    filename: file_info.path.clone(),
                    downloaded_bytes: downloaded,
                    total_bytes: file_info.size,
                });
            }
        }

        file.flush().await.map_err(|e| LoaderError::IoError(e))?;

        Ok(())
    }

    /// Download with a terminal progress bar
    pub async fn download_with_progress_bar(
        &self,
        repo_id: &str,
        output_dir: &Path,
    ) -> Result<PathBuf, LoaderError> {
        let pb = ProgressBar::new(0);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("{spinner:.green} [{bar:40.cyan/blue}] {bytes}/{total_bytes} ({eta}) {msg}")
                .unwrap()
                .progress_chars("#>-"),
        );

        let progress: DownloadProgress = Box::new(move |status| match status {
            DownloadStatus::Starting {
                filename,
                total_bytes,
            } => {
                pb.set_length(total_bytes);
                pb.set_position(0);
                pb.set_message(filename);
            }
            DownloadStatus::Progress {
                downloaded_bytes, ..
            } => {
                pb.set_position(downloaded_bytes);
            }
            DownloadStatus::Verifying { filename } => {
                pb.set_message(format!("Verifying {}", filename));
            }
            DownloadStatus::Completed { filename } => {
                pb.println(format!("✓ {}", filename));
            }
            DownloadStatus::AllComplete => {
                pb.finish_with_message("Download complete!");
            }
            DownloadStatus::Error { filename, message } => {
                pb.println(format!("✗ {}: {}", filename, message));
            }
        });

        self.download(repo_id, output_dir, Some(progress)).await
    }
}

impl Default for ModelDownloader {
    fn default() -> Self {
        Self::new().expect("Failed to create default downloader")
    }
}

/// File information from Hugging Face API
#[derive(Debug, Clone)]
struct FileInfo {
    path: String,
    size: u64,
    sha256: Option<String>,
}

/// Hugging Face tree API item
#[derive(Debug, serde::Deserialize)]
struct HfTreeItem {
    #[serde(rename = "type")]
    item_type: String,
    path: String,
    size: Option<u64>,
    lfs: Option<HfLfsInfo>,
}

/// LFS info from Hugging Face API
#[derive(Debug, serde::Deserialize)]
struct HfLfsInfo {
    sha256: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = DownloadConfig::default();
        assert_eq!(config.chunk_size, 256 * 1024 * 1024);
        assert!(config.verify_integrity);
    }
}
