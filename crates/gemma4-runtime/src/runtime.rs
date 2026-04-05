//! Main runtime implementation

use async_stream::stream;
use futures::Stream;
use gemma4_core::{Channel, ChanneledToken, Gemma4Config, ThinkingParser};
use gemma4_loader::{LoaderError, ShardedSafetensors};
use std::path::Path;
use std::pin::Pin;
use thiserror::Error;
use tokenizers::Tokenizer;

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("Model not found at path: {0}")]
    ModelNotFound(String),

    #[error("Failed to load configuration: {0}")]
    ConfigError(String),

    #[error("Failed to load weights: {0}")]
    WeightError(#[from] LoaderError),

    #[error("Tokenization error: {0}")]
    TokenizerError(String),

    #[error("Generation error: {0}")]
    GenerationError(String),

    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),
}

/// Configuration for the runtime
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    /// Maximum memory budget in bytes (for KV cache)
    pub max_memory_bytes: usize,
    /// Device to run on ("cpu", "gpu", "metal")
    pub device: String,
    /// Number of threads for CPU inference
    pub num_threads: usize,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            max_memory_bytes: 4 * 1024 * 1024 * 1024, // 4GB
            device: "metal".to_string(),
            num_threads: num_cpus::get(),
        }
    }
}

/// Configuration for text generation
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    /// Maximum number of tokens to generate
    pub max_tokens: usize,
    /// Temperature for sampling (higher = more random)
    pub temperature: f32,
    /// Top-p (nucleus) sampling threshold
    pub top_p: f32,
    /// Top-k sampling (0 = disabled)
    pub top_k: usize,
    /// Repetition penalty (1.0 = disabled)
    pub repetition_penalty: f32,
    /// Stop sequences
    pub stop_sequences: Vec<String>,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_tokens: 2048,
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            repetition_penalty: 1.1,
            stop_sequences: vec![],
        }
    }
}

/// Output from generation
#[derive(Debug, Clone)]
pub enum GenerationOutput {
    /// A token (or partial token for streaming)
    Token(String),
    /// A channeled token (when thinking mode is enabled)
    Channeled(ChanneledToken),
    /// Generation is complete
    Done {
        /// Total tokens generated
        tokens_generated: usize,
        /// Stop reason
        stop_reason: StopReason,
    },
}

/// Reason generation stopped
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    /// Hit end of sequence token
    EndOfSequence,
    /// Hit max tokens limit
    MaxTokens,
    /// Hit a stop sequence
    StopSequence(String),
    /// User requested stop
    UserStop,
}

/// High-level runtime for Gemma 4 inference
///
/// This is the main entry point for using Gemma 4. It handles:
/// - Model loading with memory mapping
/// - Tokenization
/// - Generation with streaming
/// - Thinking mode parsing
pub struct Gemma4Runtime {
    /// Model configuration
    config: Gemma4Config,
    /// Tokenizer
    tokenizer: Tokenizer,
    /// Memory-mapped weights
    #[allow(dead_code)]
    weights: ShardedSafetensors,
    /// Runtime configuration
    runtime_config: RuntimeConfig,
    /// Thinking mode parser (if enabled)
    thinking_parser: Option<ThinkingParser>,
}

impl Gemma4Runtime {
    /// Load a model from a directory
    ///
    /// The directory should contain:
    /// - `config.json` - Model configuration
    /// - `tokenizer.json` - Tokenizer
    /// - `*.safetensors` - Model weights (can be sharded)
    pub fn new<P: AsRef<Path>>(model_path: P) -> Result<Self, RuntimeError> {
        Self::with_config(model_path, RuntimeConfig::default())
    }

    /// Load a model with custom runtime configuration
    pub fn with_config<P: AsRef<Path>>(
        model_path: P,
        runtime_config: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        let model_path = model_path.as_ref();

        if !model_path.exists() {
            return Err(RuntimeError::ModelNotFound(
                model_path.to_string_lossy().to_string(),
            ));
        }

        // Load configuration
        let config_path = model_path.join("config.json");
        let config = Gemma4Config::from_file(&config_path).map_err(|e| {
            RuntimeError::ConfigError(format!("Failed to load config.json: {}", e))
        })?;

        tracing::info!(
            "Loaded config: {} layers, {} hidden size, {} vocab",
            config.num_hidden_layers,
            config.hidden_size,
            config.vocab_size
        );

        // Load tokenizer
        let tokenizer_path = model_path.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| RuntimeError::TokenizerError(format!("Failed to load tokenizer: {}", e)))?;

        tracing::info!("Loaded tokenizer with {} vocab size", tokenizer.get_vocab_size(true));

        // Load weights (memory-mapped)
        let weights = ShardedSafetensors::from_directory(model_path)?;

        tracing::info!("Loaded {} weight shards", weights.num_shards());

        Ok(Self {
            config,
            tokenizer,
            weights,
            runtime_config,
            thinking_parser: None,
        })
    }

    /// Enable or disable thinking mode
    ///
    /// When enabled, output is parsed for `<|channel|>thought` and
    /// `<|channel|>result` markers and routed to separate channels.
    pub fn set_thinking_mode(&mut self, enabled: bool) {
        if enabled {
            self.thinking_parser = Some(ThinkingParser::new());
        } else {
            self.thinking_parser = None;
        }
    }

    /// Check if thinking mode is enabled
    pub fn thinking_mode(&self) -> bool {
        self.thinking_parser.is_some()
    }

    /// Get the model configuration
    pub fn config(&self) -> &Gemma4Config {
        &self.config
    }

    /// Get the runtime configuration
    pub fn runtime_config(&self) -> &RuntimeConfig {
        &self.runtime_config
    }

    /// Tokenize input text
    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>, RuntimeError> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| RuntimeError::TokenizerError(e.to_string()))?;

        Ok(encoding.get_ids().to_vec())
    }

    /// Decode token IDs to text
    pub fn decode(&self, token_ids: &[u32]) -> Result<String, RuntimeError> {
        self.tokenizer
            .decode(token_ids, true)
            .map_err(|e| RuntimeError::TokenizerError(e.to_string()))
    }

    /// Generate text from a prompt
    ///
    /// Returns a stream of generation outputs for real-time streaming.
    pub fn generate<'a>(
        &'a mut self,
        prompt: &'a str,
        config: GenerationConfig,
    ) -> Pin<Box<dyn Stream<Item = GenerationOutput> + Send + 'a>> {
        Box::pin(stream! {
            // Tokenize the prompt
            let input_ids = match self.tokenize(prompt) {
                Ok(ids) => ids,
                Err(e) => {
                    tracing::error!("Tokenization failed: {}", e);
                    yield GenerationOutput::Done {
                        tokens_generated: 0,
                        stop_reason: StopReason::UserStop,
                    };
                    return;
                }
            };

            tracing::debug!("Tokenized prompt to {} tokens", input_ids.len());

            // TODO: Actual inference implementation
            // For now, we'll emit a placeholder response
            // This will be replaced with mistralrs integration

            let placeholder_response = format!(
                "[Gemma4 Runtime initialized. Model: {} layers, {} hidden. \
                Prompt tokenized to {} tokens. Generation config: temp={}, top_p={}, max_tokens={}. \
                Full inference coming in next phase.]",
                self.config.num_hidden_layers,
                self.config.hidden_size,
                input_ids.len(),
                config.temperature,
                config.top_p,
                config.max_tokens
            );

            // Simulate streaming response
            let mut tokens_generated = 0;
            for word in placeholder_response.split_whitespace() {
                let token_text = format!("{} ", word);
                tokens_generated += 1;

                if let Some(ref mut parser) = self.thinking_parser {
                    if let Some(channeled) = parser.feed(&token_text) {
                        yield GenerationOutput::Channeled(channeled);
                    }
                } else {
                    yield GenerationOutput::Token(token_text);
                }

                // Small delay to simulate generation
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }

            // Flush any remaining content in thinking parser
            if let Some(ref mut parser) = self.thinking_parser {
                if let Some(channeled) = parser.flush() {
                    yield GenerationOutput::Channeled(channeled);
                }
            }

            yield GenerationOutput::Done {
                tokens_generated,
                stop_reason: StopReason::EndOfSequence,
            };
        })
    }

    /// Generate text synchronously (blocking)
    ///
    /// Collects all tokens and returns the complete response.
    pub async fn generate_sync(
        &mut self,
        prompt: &str,
        config: GenerationConfig,
    ) -> Result<String, RuntimeError> {
        use futures::StreamExt;

        let mut output = String::new();
        let mut stream = self.generate(prompt, config);

        while let Some(item) = stream.next().await {
            match item {
                GenerationOutput::Token(text) => output.push_str(&text),
                GenerationOutput::Channeled(token) => {
                    // For sync generation, only include Result channel
                    if token.channel == Channel::Result {
                        output.push_str(&token.text);
                    }
                }
                GenerationOutput::Done { .. } => break,
            }
        }

        Ok(output)
    }

    /// Clear any cached state (KV cache, etc.)
    pub fn clear_cache(&mut self) {
        // TODO: Clear KV cache when implemented
        if let Some(ref mut parser) = self.thinking_parser {
            parser.reset();
        }
    }
}

// Helper to get number of CPUs
mod num_cpus {
    pub fn get() -> usize {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generation_config_default() {
        let config = GenerationConfig::default();
        assert_eq!(config.max_tokens, 2048);
        assert!((config.temperature - 0.7).abs() < 0.01);
    }

    #[test]
    fn test_runtime_config_default() {
        let config = RuntimeConfig::default();
        assert_eq!(config.max_memory_bytes, 4 * 1024 * 1024 * 1024);
        assert_eq!(config.device, "metal");
    }
}
