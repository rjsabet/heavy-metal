//! Gemma 4 Runtime - High-level inference API
//!
//! This crate provides the main `Gemma4Runtime` struct for text generation.
//! It wraps the core model and loader functionality into a simple API
//! suitable for both library usage and FFI bindings.

mod runtime;

pub use runtime::{
    GenerationConfig, GenerationOutput, Gemma4Runtime, RuntimeConfig, RuntimeError, StopReason,
};

// Re-export core types for convenience
pub use gemma4_core::{Channel, ChanneledToken, Gemma4Config, ThinkingParser};
pub use gemma4_loader::{DownloadProgress, DownloadStatus, ModelDownloader, QuantizationType};
