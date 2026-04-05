//! UniFFI bindings for Gemma 4 Runtime
//!
//! This module provides Swift/Kotlin bindings for the Gemma 4 runtime
//! via Mozilla's UniFFI proc-macro approach.

use gemma4_core::{Channel as CoreChannel, ChanneledToken as CoreChanneledToken};
use gemma4_runtime::{
    GenerationConfig as RuntimeGenerationConfig, GenerationOutput as RuntimeGenerationOutput,
    Gemma4Runtime as InnerRuntime, RuntimeConfig, RuntimeError as InnerRuntimeError, StopReason,
};
use std::sync::Mutex;
use thiserror::Error;

uniffi::setup_scaffolding!();

/// Error type exposed to FFI
#[derive(Debug, Error, uniffi::Error)]
pub enum Gemma4Error {
    #[error("Model not found: {message}")]
    ModelNotFound { message: String },

    #[error("Configuration error: {message}")]
    ConfigError { message: String },

    #[error("Weight loading error: {message}")]
    WeightError { message: String },

    #[error("Tokenization error: {message}")]
    TokenizerError { message: String },

    #[error("Generation error: {message}")]
    GenerationError { message: String },

    #[error("Runtime not initialized")]
    NotInitialized,
}

impl From<InnerRuntimeError> for Gemma4Error {
    fn from(err: InnerRuntimeError) -> Self {
        match err {
            InnerRuntimeError::ModelNotFound(path) => Gemma4Error::ModelNotFound { message: path },
            InnerRuntimeError::ConfigError(msg) => Gemma4Error::ConfigError { message: msg },
            InnerRuntimeError::WeightError(e) => Gemma4Error::WeightError {
                message: e.to_string(),
            },
            InnerRuntimeError::TokenizerError(msg) => Gemma4Error::TokenizerError { message: msg },
            InnerRuntimeError::GenerationError(msg) => Gemma4Error::GenerationError { message: msg },
            InnerRuntimeError::IoError(e) => Gemma4Error::ConfigError {
                message: e.to_string(),
            },
        }
    }
}

/// Output channel (for thinking mode)
#[derive(Debug, Clone, uniffi::Enum)]
pub enum Channel {
    /// Internal reasoning
    Thought,
    /// Final result
    Result,
}

impl From<CoreChannel> for Channel {
    fn from(c: CoreChannel) -> Self {
        match c {
            CoreChannel::Thought => Channel::Thought,
            CoreChannel::Result => Channel::Result,
        }
    }
}

/// A token with channel information
#[derive(Debug, Clone, uniffi::Record)]
pub struct ChanneledToken {
    pub text: String,
    pub channel: Channel,
}

impl From<CoreChanneledToken> for ChanneledToken {
    fn from(t: CoreChanneledToken) -> Self {
        Self {
            text: t.text,
            channel: t.channel.into(),
        }
    }
}

/// Generation configuration
#[derive(Debug, Clone, uniffi::Record)]
pub struct GenerationConfig {
    /// Maximum tokens to generate
    pub max_tokens: u32,
    /// Temperature (0.0 - 2.0)
    pub temperature: f32,
    /// Top-p sampling threshold
    pub top_p: f32,
    /// Top-k sampling (0 = disabled)
    pub top_k: u32,
    /// Repetition penalty
    pub repetition_penalty: f32,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_tokens: 2048,
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            repetition_penalty: 1.1,
        }
    }
}

impl From<GenerationConfig> for RuntimeGenerationConfig {
    fn from(cfg: GenerationConfig) -> Self {
        Self {
            max_tokens: cfg.max_tokens as usize,
            temperature: cfg.temperature,
            top_p: cfg.top_p,
            top_k: cfg.top_k as usize,
            repetition_penalty: cfg.repetition_penalty,
            stop_sequences: vec![],
        }
    }
}

/// Generation result
#[derive(Debug, Clone, uniffi::Enum)]
pub enum GenerationResult {
    /// A text token
    Token { text: String },
    /// A channeled token (thinking mode)
    Channeled { token: ChanneledToken },
    /// Generation complete
    Done {
        tokens_generated: u32,
        reason: String,
    },
}

/// Model information
#[derive(Debug, Clone, uniffi::Record)]
pub struct ModelInfo {
    pub num_layers: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub max_position_embeddings: u32,
    pub has_vision: bool,
    pub has_audio: bool,
}

/// Main Gemma 4 runtime exposed to FFI
#[derive(uniffi::Object)]
pub struct Gemma4Runtime {
    inner: Mutex<InnerRuntime>,
    tokio_runtime: tokio::runtime::Runtime,
}

#[uniffi::export]
impl Gemma4Runtime {
    /// Create a new runtime by loading a model from a directory
    #[uniffi::constructor]
    pub fn new(model_path: String) -> Result<Self, Gemma4Error> {
        // Create a tokio runtime for async operations
        let tokio_runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .map_err(|e| Gemma4Error::ConfigError {
                message: format!("Failed to create async runtime: {}", e),
            })?;

        let inner = InnerRuntime::new(&model_path)?;

        Ok(Self {
            inner: Mutex::new(inner),
            tokio_runtime,
        })
    }

    /// Create a new runtime with custom memory budget
    #[uniffi::constructor]
    pub fn with_memory_budget(
        model_path: String,
        max_memory_mb: u32,
    ) -> Result<Self, Gemma4Error> {
        let tokio_runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .map_err(|e| Gemma4Error::ConfigError {
                message: format!("Failed to create async runtime: {}", e),
            })?;

        let config = RuntimeConfig {
            max_memory_bytes: (max_memory_mb as usize) * 1024 * 1024,
            ..Default::default()
        };

        let inner = InnerRuntime::with_config(&model_path, config)?;

        Ok(Self {
            inner: Mutex::new(inner),
            tokio_runtime,
        })
    }

    /// Enable or disable thinking mode
    pub fn set_thinking_mode(&self, enabled: bool) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.set_thinking_mode(enabled);
        }
    }

    /// Check if thinking mode is enabled
    pub fn thinking_mode(&self) -> bool {
        self.inner
            .lock()
            .map(|inner| inner.thinking_mode())
            .unwrap_or(false)
    }

    /// Get model information
    pub fn model_info(&self) -> Result<ModelInfo, Gemma4Error> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| Gemma4Error::NotInitialized)?;

        let config = inner.config();

        Ok(ModelInfo {
            num_layers: config.num_hidden_layers as u32,
            hidden_size: config.hidden_size as u32,
            vocab_size: config.vocab_size as u32,
            max_position_embeddings: config.max_position_embeddings as u32,
            has_vision: config.vision_config.is_some(),
            has_audio: config.audio_config.is_some(),
        })
    }

    /// Generate text synchronously
    ///
    /// This blocks until generation is complete. For streaming,
    /// use the callback-based `generate_streaming` method.
    pub fn generate(
        &self,
        prompt: String,
        config: GenerationConfig,
    ) -> Result<String, Gemma4Error> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| Gemma4Error::NotInitialized)?;

        let result = self
            .tokio_runtime
            .block_on(inner.generate_sync(&prompt, config.into()))?;

        Ok(result)
    }

    /// Generate text and return all results
    ///
    /// Returns a list of generation results including tokens and completion info.
    pub fn generate_all(
        &self,
        prompt: String,
        config: GenerationConfig,
    ) -> Result<Vec<GenerationResult>, Gemma4Error> {
        use futures::StreamExt;

        let mut inner = self
            .inner
            .lock()
            .map_err(|_| Gemma4Error::NotInitialized)?;

        let results = self.tokio_runtime.block_on(async {
            let mut stream = inner.generate(&prompt, config.into());
            let mut results = Vec::new();

            while let Some(output) = stream.next().await {
                let result = match output {
                    RuntimeGenerationOutput::Token(text) => GenerationResult::Token { text },
                    RuntimeGenerationOutput::Channeled(token) => GenerationResult::Channeled {
                        token: token.into(),
                    },
                    RuntimeGenerationOutput::Done {
                        tokens_generated,
                        stop_reason,
                    } => {
                        let reason = match stop_reason {
                            StopReason::EndOfSequence => "end_of_sequence".to_string(),
                            StopReason::MaxTokens => "max_tokens".to_string(),
                            StopReason::StopSequence(s) => format!("stop_sequence:{}", s),
                            StopReason::UserStop => "user_stop".to_string(),
                        };
                        GenerationResult::Done {
                            tokens_generated: tokens_generated as u32,
                            reason,
                        }
                    }
                };
                results.push(result);
            }

            results
        });

        Ok(results)
    }

    /// Clear cached state (KV cache, etc.)
    pub fn clear_cache(&self) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.clear_cache();
        }
    }
}

/// Create a default generation config
#[uniffi::export]
pub fn default_generation_config() -> GenerationConfig {
    GenerationConfig::default()
}
