//! Integrity verification for downloaded models
//!
//! Provides SHA-256 checksum verification to ensure downloaded
//! model weights are not corrupted.

use crate::LoaderError;
use sha2::{Digest, Sha256};
use std::path::Path;
use tokio::fs::File;
use tokio::io::AsyncReadExt;

/// Integrity checker for model files
pub struct IntegrityChecker;

impl IntegrityChecker {
    /// Compute SHA-256 hash of a file
    pub async fn sha256_file<P: AsRef<Path>>(path: P) -> Result<String, LoaderError> {
        let mut file = File::open(path).await.map_err(LoaderError::IoError)?;

        let mut hasher = Sha256::new();
        let mut buffer = vec![0u8; 64 * 1024]; // 64KB buffer

        loop {
            let bytes_read = file.read(&mut buffer).await.map_err(LoaderError::IoError)?;

            if bytes_read == 0 {
                break;
            }

            hasher.update(&buffer[..bytes_read]);
        }

        let result = hasher.finalize();
        Ok(hex::encode(result))
    }

    /// Compute SHA-256 hash of bytes
    pub fn sha256_bytes(data: &[u8]) -> String {
        let mut hasher = Sha256::new();
        hasher.update(data);
        hex::encode(hasher.finalize())
    }

    /// Verify a file against an expected SHA-256 hash
    pub async fn verify_file<P: AsRef<Path>>(
        path: P,
        expected_sha256: &str,
    ) -> Result<bool, LoaderError> {
        let actual = Self::sha256_file(path).await?;
        Ok(actual.eq_ignore_ascii_case(expected_sha256))
    }

    /// Verify multiple files against a checksum manifest
    pub async fn verify_manifest<P: AsRef<Path>>(
        base_dir: P,
        manifest: &[(String, String)], // (filename, sha256)
    ) -> Result<Vec<(String, bool)>, LoaderError> {
        let base = base_dir.as_ref();
        let mut results = Vec::with_capacity(manifest.len());

        for (filename, expected_sha256) in manifest {
            let path = base.join(filename);
            let valid = Self::verify_file(&path, expected_sha256).await?;
            results.push((filename.clone(), valid));
        }

        Ok(results)
    }
}

/// Hex encoding helper (since we don't want to add hex crate just for this)
mod hex {
    const HEX_CHARS: &[u8; 16] = b"0123456789abcdef";

    pub fn encode(bytes: impl AsRef<[u8]>) -> String {
        let bytes = bytes.as_ref();
        let mut hex = String::with_capacity(bytes.len() * 2);

        for &byte in bytes {
            hex.push(HEX_CHARS[(byte >> 4) as usize] as char);
            hex.push(HEX_CHARS[(byte & 0x0f) as usize] as char);
        }

        hex
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_bytes() {
        // SHA-256 of empty string
        let hash = IntegrityChecker::sha256_bytes(b"");
        assert_eq!(
            hash,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        // SHA-256 of "hello world"
        let hash = IntegrityChecker::sha256_bytes(b"hello world");
        assert_eq!(
            hash,
            "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
        );
    }

    #[test]
    fn test_hex_encode() {
        assert_eq!(hex::encode([0x00]), "00");
        assert_eq!(hex::encode([0xff]), "ff");
        assert_eq!(hex::encode([0xde, 0xad, 0xbe, 0xef]), "deadbeef");
    }
}
