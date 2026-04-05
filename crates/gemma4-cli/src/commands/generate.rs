//! Generate command - text generation from prompts

use anyhow::Result;
use clap::Args;
use futures::StreamExt;
use gemma4_runtime::{GenerationConfig, GenerationOutput, Gemma4Runtime};
use std::io::{self, Write};

#[derive(Args)]
pub struct GenerateArgs {
    /// Path to the model directory
    #[arg(short, long, env = "GEMMA4_MODEL_PATH")]
    model: String,

    /// Prompt for generation (reads from stdin if not provided)
    #[arg(short, long)]
    prompt: Option<String>,

    /// Maximum tokens to generate
    #[arg(long, default_value = "2048")]
    max_tokens: usize,

    /// Temperature for sampling (0.0 - 2.0)
    #[arg(long, default_value = "0.7")]
    temperature: f32,

    /// Top-p (nucleus) sampling threshold
    #[arg(long, default_value = "0.9")]
    top_p: f32,

    /// Top-k sampling (0 = disabled)
    #[arg(long, default_value = "40")]
    top_k: usize,

    /// Enable thinking mode (show thought/result channels)
    #[arg(long)]
    thinking: bool,

    /// Show timing information
    #[arg(long)]
    timing: bool,
}

pub async fn run(args: GenerateArgs) -> Result<()> {
    // Get prompt from argument or stdin
    let prompt = match args.prompt {
        Some(p) => p,
        None => {
            eprintln!("Enter prompt (Ctrl+D to finish):");
            let mut input = String::new();
            io::stdin().read_line(&mut input)?;
            input.trim().to_string()
        }
    };

    if prompt.is_empty() {
        anyhow::bail!("Prompt cannot be empty");
    }

    tracing::info!("Loading model from: {}", args.model);
    let start_load = std::time::Instant::now();

    let mut runtime = Gemma4Runtime::new(&args.model)?;
    let load_time = start_load.elapsed();

    if args.timing {
        eprintln!("Model loaded in {:.2}s", load_time.as_secs_f64());
    }

    // Configure thinking mode
    if args.thinking {
        runtime.set_thinking_mode(true);
        tracing::info!("Thinking mode enabled");
    }

    // Create generation config
    let config = GenerationConfig {
        max_tokens: args.max_tokens,
        temperature: args.temperature,
        top_p: args.top_p,
        top_k: args.top_k,
        ..Default::default()
    };

    tracing::info!("Generating with prompt: {}...", &prompt[..prompt.len().min(50)]);
    let start_gen = std::time::Instant::now();

    // Stream generation output
    let mut stream = runtime.generate(&prompt, config);
    let mut tokens_generated = 0;
    let mut first_token_time = None;

    let stdout = io::stdout();
    let mut handle = stdout.lock();

    while let Some(output) = stream.next().await {
        match output {
            GenerationOutput::Token(text) => {
                if first_token_time.is_none() {
                    first_token_time = Some(std::time::Instant::now());
                }
                write!(handle, "{}", text)?;
                handle.flush()?;
                tokens_generated += 1;
            }
            GenerationOutput::Channeled(token) => {
                if first_token_time.is_none() {
                    first_token_time = Some(std::time::Instant::now());
                }
                // Color-code by channel
                let prefix = match token.channel {
                    gemma4_runtime::Channel::Thought => "\x1b[90m[thought] ",
                    gemma4_runtime::Channel::Result => "\x1b[0m[result] ",
                };
                write!(handle, "{}{}\x1b[0m", prefix, token.text)?;
                handle.flush()?;
                tokens_generated += 1;
            }
            GenerationOutput::Done { stop_reason, .. } => {
                writeln!(handle)?;
                if args.timing {
                    let total_time = start_gen.elapsed();
                    let first_token = first_token_time
                        .map(|t| t.duration_since(start_gen))
                        .unwrap_or_default();

                    eprintln!("\n--- Generation Stats ---");
                    eprintln!("Tokens generated: {}", tokens_generated);
                    eprintln!("First token: {:.0}ms", first_token.as_millis());
                    eprintln!("Total time: {:.2}s", total_time.as_secs_f64());
                    eprintln!(
                        "Tokens/sec: {:.1}",
                        tokens_generated as f64 / total_time.as_secs_f64()
                    );
                    eprintln!("Stop reason: {:?}", stop_reason);
                }
                break;
            }
        }
    }

    Ok(())
}
