//! Gemma 4 Loader - Model downloading, loading, and quantization
//!
//! This crate handles:
//! - Downloading models from Hugging Face Hub
//! - Memory-mapped weight loading via safetensors
//! - Quantization support (Q4_K_M, Q6_K)
//! - Integrity verification with SHA-256

pub mod downloader;
pub mod integrity;
pub mod quantization;

use memmap2::Mmap;
use safetensors::SafeTensors;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use thiserror::Error;

pub use downloader::{DownloadConfig, DownloadProgress, DownloadStatus, ModelDownloader};
pub use integrity::IntegrityChecker;
pub use quantization::{QuantizationType, QuantizedWeight};

#[derive(Debug, Error)]
pub enum LoaderError {
    #[error("Failed to open file: {0}")]
    IoError(#[from] std::io::Error),

    #[error("Failed to parse safetensors: {0}")]
    SafetensorsError(#[from] safetensors::SafeTensorError),

    #[error("Weight not found: {0}")]
    WeightNotFound(String),

    #[error("Download error: {0}")]
    DownloadError(String),

    #[error("Integrity check failed: expected {expected}, got {actual}")]
    IntegrityError { expected: String, actual: String },

    #[error("Unsupported quantization type: {0}")]
    UnsupportedQuantization(String),
}

/// Memory-mapped safetensors file
///
/// Provides zero-copy access to model weights, essential for
/// memory-constrained iOS devices.
pub struct MmapedSafetensors {
    /// Memory map of the file
    _mmap: Mmap,
    /// Parsed safetensors view
    tensors: SafeTensors<'static>,
    /// File path for reference
    path: String,
}

impl MmapedSafetensors {
    /// Open a safetensors file with memory mapping
    ///
    /// The file remains mapped in memory for the lifetime of this struct.
    /// The OS kernel manages paging, so only accessed portions use RAM.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, LoaderError> {
        let path_str = path.as_ref().to_string_lossy().to_string();
        let file = File::open(&path)?;

        // Safety: We ensure the mmap outlives the SafeTensors view
        // by storing both in the same struct
        let mmap = unsafe { Mmap::map(&file)? };

        // We need to transmute the lifetime to 'static since SafeTensors
        // borrows from the mmap, but we own both in the same struct
        let tensors = unsafe {
            let bytes: &'static [u8] = std::mem::transmute(mmap.as_ref());
            SafeTensors::deserialize(bytes)?
        };

        Ok(Self {
            _mmap: mmap,
            tensors,
            path: path_str,
        })
    }

    /// Get list of all tensor names in the file
    pub fn tensor_names(&self) -> Vec<String> {
        self.tensors.names().into_iter().map(|s| s.to_string()).collect()
    }

    /// Get a tensor by name
    pub fn tensor(&self, name: &str) -> Result<safetensors::tensor::TensorView<'_>, LoaderError> {
        self.tensors
            .tensor(name)
            .map_err(|_| LoaderError::WeightNotFound(name.to_string()))
    }

    /// Check if a tensor exists
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.tensor(name).is_ok()
    }

    /// Get the file path
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Get the number of tensors in the file
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Check if the file contains no tensors
    pub fn is_empty(&self) -> bool {
        self.tensors.len() == 0
    }
}

/// Load multiple safetensors files (for sharded models)
pub struct ShardedSafetensors {
    shards: Vec<MmapedSafetensors>,
    /// Map from tensor name to shard index
    tensor_to_shard: HashMap<String, usize>,
}

impl ShardedSafetensors {
    /// Load all safetensors files from a directory
    pub fn from_directory<P: AsRef<Path>>(dir: P) -> Result<Self, LoaderError> {
        let mut shards = Vec::new();
        let mut tensor_to_shard = HashMap::new();

        let mut entries: Vec<_> = std::fs::read_dir(&dir)?
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.path()
                    .extension()
                    .map(|ext| ext == "safetensors")
                    .unwrap_or(false)
            })
            .collect();

        // Sort by filename for deterministic order
        entries.sort_by_key(|e| e.path());

        for (idx, entry) in entries.into_iter().enumerate() {
            let shard = MmapedSafetensors::open(entry.path())?;

            // Map tensor names to this shard
            for name in shard.tensor_names() {
                tensor_to_shard.insert(name.to_string(), idx);
            }

            shards.push(shard);
        }

        if shards.is_empty() {
            return Err(LoaderError::IoError(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("No safetensors files found in {:?}", dir.as_ref()),
            )));
        }

        tracing::info!(
            "Loaded {} safetensors shards with {} total tensors",
            shards.len(),
            tensor_to_shard.len()
        );

        Ok(Self {
            shards,
            tensor_to_shard,
        })
    }

    /// Load from a single file (convenience method)
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, LoaderError> {
        let shard = MmapedSafetensors::open(&path)?;
        let mut tensor_to_shard = HashMap::new();

        for name in shard.tensor_names() {
            tensor_to_shard.insert(name.to_string(), 0);
        }

        Ok(Self {
            shards: vec![shard],
            tensor_to_shard,
        })
    }

    /// Get a tensor by name
    pub fn tensor(&self, name: &str) -> Result<safetensors::tensor::TensorView<'_>, LoaderError> {
        let shard_idx = self
            .tensor_to_shard
            .get(name)
            .ok_or_else(|| LoaderError::WeightNotFound(name.to_string()))?;

        self.shards[*shard_idx].tensor(name)
    }

    /// Check if a tensor exists
    pub fn contains(&self, name: &str) -> bool {
        self.tensor_to_shard.contains_key(name)
    }

    /// Get all tensor names across all shards
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensor_to_shard.keys().map(|s| s.as_str())
    }

    /// Get number of shards
    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mmaped_safetensors_not_found() {
        let result = MmapedSafetensors::open("/nonexistent/path.safetensors");
        assert!(result.is_err());
    }
}
