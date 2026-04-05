//! Info command - display model information

use anyhow::Result;
use clap::Args;
use gemma4_core::Gemma4Config;
use gemma4_loader::ShardedSafetensors;
use std::path::Path;

#[derive(Args)]
pub struct InfoArgs {
    /// Path to the model directory
    #[arg(short, long)]
    model: String,

    /// Show detailed weight information
    #[arg(long)]
    weights: bool,
}

pub async fn run(args: InfoArgs) -> Result<()> {
    let model_path = Path::new(&args.model);

    if !model_path.exists() {
        anyhow::bail!("Model path does not exist: {}", args.model);
    }

    println!("Gemma 4 Model Information");
    println!("=========================\n");
    println!("Path: {}\n", model_path.display());

    // Load and display config
    let config_path = model_path.join("config.json");
    if config_path.exists() {
        let config = Gemma4Config::from_file(&config_path)?;

        println!("Model Configuration:");
        println!("  Model type:      {}", config.model_type);
        println!("  Vocab size:      {}", config.vocab_size);
        println!("  Hidden size:     {}", config.hidden_size);
        println!("  Num layers:      {}", config.num_hidden_layers);
        println!("  Attention heads: {}", config.num_attention_heads);
        println!("  KV heads:        {}", config.num_key_value_heads);
        println!("  Intermediate:    {}", config.intermediate_size);
        println!("  Max positions:   {}", config.max_position_embeddings);

        if let Some(sw) = config.sliding_window {
            println!("  Sliding window:  {}", sw);
        }

        println!("  PLE dimension:   {}", config.hidden_size_per_layer_input);
        println!("  RoPE theta:      {}", config.rope_theta);
        println!("  RMS norm eps:    {}", config.rms_norm_eps);

        if config.vision_config.is_some() {
            println!("  Vision encoder:  Yes");
        }
        if config.audio_config.is_some() {
            println!("  Audio encoder:   Yes");
        }

        // Calculate approximate parameter count
        let params = estimate_parameters(&config);
        println!("\n  Estimated parameters: {:.2}B", params / 1e9);
    } else {
        println!("Warning: config.json not found");
    }

    // Check tokenizer
    let tokenizer_path = model_path.join("tokenizer.json");
    println!("\nTokenizer: {}", if tokenizer_path.exists() { "Found" } else { "Missing" });

    // Load and display weight info
    if args.weights {
        println!("\nWeight Files:");

        match ShardedSafetensors::from_directory(model_path) {
            Ok(weights) => {
                println!("  Shards: {}", weights.num_shards());
                println!("  Tensors: {}", weights.tensor_names().count());

                println!("\n  Sample tensors:");
                for (i, name) in weights.tensor_names().take(10).enumerate() {
                    if let Ok(tensor) = weights.tensor(name) {
                        println!(
                            "    {}. {} - {:?} ({:?})",
                            i + 1,
                            name,
                            tensor.shape(),
                            tensor.dtype()
                        );
                    }
                }

                if weights.tensor_names().count() > 10 {
                    println!("    ... and {} more", weights.tensor_names().count() - 10);
                }

                // Check for PLE weights
                let ple_count = weights
                    .tensor_names()
                    .filter(|n| n.contains("ple") || n.contains("per_layer"))
                    .count();
                if ple_count > 0 {
                    println!("\n  PLE tensors found: {}", ple_count);
                }
            }
            Err(e) => {
                println!("  Error loading weights: {}", e);
            }
        }
    }

    Ok(())
}

/// Estimate total parameter count from config
fn estimate_parameters(config: &Gemma4Config) -> f64 {
    let h = config.hidden_size as f64;
    let l = config.num_hidden_layers as f64;
    let v = config.vocab_size as f64;
    let i = config.intermediate_size as f64;
    let n_heads = config.num_attention_heads as f64;
    let n_kv = config.num_key_value_heads as f64;
    let head_dim = h / n_heads;
    let ple_dim = config.hidden_size_per_layer_input as f64;

    // Embedding
    let embed = v * h;

    // Per-layer
    let qkv = h * (n_heads + 2.0 * n_kv) * head_dim; // Q, K, V projections
    let out = h * h; // Output projection
    let ffn = 2.0 * h * i + h * i; // Up, gate, down projections
    let norms = 2.0 * h; // RMS norms
    let attn_layer = qkv + out + ffn + norms;

    // PLE (if present)
    let ple = if ple_dim > 0.0 {
        v * l * ple_dim + h * l * ple_dim + l * ple_dim // embed + proj + norm
    } else {
        0.0
    };

    // LM head (often tied to embedding)
    let lm_head = v * h;

    embed + (attn_layer * l) + ple + lm_head
}
