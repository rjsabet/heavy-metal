//! Gemma 4 model configuration
//!
//! Parses config.json from Hugging Face model repositories.

use serde::Deserialize;
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("Failed to read config file: {0}")]
    IoError(#[from] std::io::Error),
    #[error("Failed to parse config JSON: {0}")]
    ParseError(#[from] serde_json::Error),
}

/// Main Gemma 4 model configuration
#[derive(Debug, Clone, Deserialize)]
pub struct Gemma4Config {
    /// Model architecture identifier
    #[serde(default = "default_model_type")]
    pub model_type: String,

    /// Vocabulary size (typically 262,144 for Gemma 4)
    pub vocab_size: usize,

    /// Hidden dimension of the model
    pub hidden_size: usize,

    /// Number of transformer layers (35 for E2B)
    pub num_hidden_layers: usize,

    /// Number of attention heads
    pub num_attention_heads: usize,

    /// Number of key-value heads (for GQA)
    pub num_key_value_heads: usize,

    /// Intermediate size in FFN
    pub intermediate_size: usize,

    /// Maximum sequence length (128K for Gemma 4)
    #[serde(default = "default_max_position")]
    pub max_position_embeddings: usize,

    /// Sliding window size for local attention (512 tokens)
    #[serde(default = "default_sliding_window")]
    pub sliding_window: Option<usize>,

    /// RoPE theta base
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,

    /// RMS norm epsilon
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,

    /// PLE (Per-Layer Embedding) dimension (256 for Gemma 4)
    #[serde(default = "default_ple_dim")]
    pub hidden_size_per_layer_input: usize,

    /// Vision encoder configuration (optional)
    pub vision_config: Option<VisionConfig>,

    /// Audio encoder configuration (optional)
    pub audio_config: Option<AudioConfig>,

    /// Beginning of sequence token ID
    pub bos_token_id: Option<u32>,

    /// End of sequence token ID
    pub eos_token_id: Option<u32>,

    /// Pad token ID
    pub pad_token_id: Option<u32>,
}

fn default_model_type() -> String {
    "gemma4".to_string()
}

fn default_max_position() -> usize {
    131072 // 128K
}

fn default_sliding_window() -> Option<usize> {
    Some(512)
}

fn default_rope_theta() -> f32 {
    10000.0
}

fn default_rms_norm_eps() -> f32 {
    1e-6
}

fn default_ple_dim() -> usize {
    256
}

/// Vision encoder configuration
#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    /// Input image size (height/width)
    pub image_size: usize,

    /// Patch size for ViT
    pub patch_size: usize,

    /// Hidden dimension
    pub hidden_size: usize,

    /// Number of transformer layers
    pub num_hidden_layers: usize,

    /// Number of attention heads
    pub num_attention_heads: usize,

    /// Token budget options for different image resolutions
    #[serde(default)]
    pub token_budgets: Vec<usize>,
}

/// Audio encoder configuration
#[derive(Debug, Clone, Deserialize)]
pub struct AudioConfig {
    /// Sample rate (typically 16000 Hz)
    #[serde(default = "default_sample_rate")]
    pub sample_rate: usize,

    /// Maximum audio duration in seconds
    #[serde(default = "default_max_duration")]
    pub max_duration_seconds: f32,

    /// Number of mel filterbank channels
    #[serde(default = "default_n_mels")]
    pub n_mels: usize,

    /// Hop length for spectrogram
    #[serde(default = "default_hop_length")]
    pub hop_length: usize,

    /// Hidden dimension
    pub hidden_size: usize,
}

fn default_sample_rate() -> usize {
    16000
}

fn default_max_duration() -> f32 {
    30.0
}

fn default_n_mels() -> usize {
    128
}

fn default_hop_length() -> usize {
    160
}

impl Gemma4Config {
    /// Load configuration from a config.json file
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, ConfigError> {
        let contents = std::fs::read_to_string(path)?;
        let config: Self = serde_json::from_str(&contents)?;
        Ok(config)
    }

    /// Load configuration from JSON string
    pub fn from_json(json: &str) -> Result<Self, ConfigError> {
        let config: Self = serde_json::from_str(json)?;
        Ok(config)
    }

    /// Get the head dimension
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// Check if this is a trimodal model (has vision and audio)
    pub fn is_trimodal(&self) -> bool {
        self.vision_config.is_some() && self.audio_config.is_some()
    }

    /// Check if this model has PLE (Per-Layer Embedding)
    pub fn has_ple(&self) -> bool {
        self.hidden_size_per_layer_input > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_minimal_config() {
        let json = r#"{
            "vocab_size": 262144,
            "hidden_size": 2048,
            "num_hidden_layers": 35,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "intermediate_size": 8192
        }"#;

        let config = Gemma4Config::from_json(json).unwrap();
        assert_eq!(config.vocab_size, 262144);
        assert_eq!(config.num_hidden_layers, 35);
        assert_eq!(config.sliding_window, Some(512)); // default
        assert_eq!(config.hidden_size_per_layer_input, 256); // default PLE dim
    }

    #[test]
    fn test_head_dim() {
        let json = r#"{
            "vocab_size": 262144,
            "hidden_size": 2048,
            "num_hidden_layers": 35,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "intermediate_size": 8192
        }"#;

        let config = Gemma4Config::from_json(json).unwrap();
        assert_eq!(config.head_dim(), 128); // 2048 / 16
    }
}
