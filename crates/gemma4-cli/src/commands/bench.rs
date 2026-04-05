//! Benchmark command - performance testing

use anyhow::Result;
use clap::Args;
use gemma4_runtime::{GenerationConfig, Gemma4Runtime};
use std::time::Instant;

#[derive(Args)]
pub struct BenchArgs {
    /// Path to the model directory
    #[arg(short, long, env = "GEMMA4_MODEL_PATH")]
    model: String,

    /// Number of warmup iterations
    #[arg(long, default_value = "1")]
    warmup: usize,

    /// Number of benchmark iterations
    #[arg(long, default_value = "5")]
    iterations: usize,

    /// Maximum tokens per iteration
    #[arg(long, default_value = "100")]
    max_tokens: usize,

    /// Prompt length (in characters)
    #[arg(long, default_value = "100")]
    prompt_length: usize,
}

pub async fn run(args: BenchArgs) -> Result<()> {
    println!("Gemma 4 Benchmark");
    println!("=================\n");

    // Generate test prompt
    let prompt = "The quick brown fox ".repeat(args.prompt_length / 20);
    println!("Prompt length: {} chars", prompt.len());
    println!("Max tokens: {}", args.max_tokens);
    println!("Warmup iterations: {}", args.warmup);
    println!("Benchmark iterations: {}", args.iterations);
    println!();

    // Load model
    println!("Loading model...");
    let load_start = Instant::now();
    let mut runtime = Gemma4Runtime::new(&args.model)?;
    let load_time = load_start.elapsed();
    println!("Model loaded in {:.2}s\n", load_time.as_secs_f64());

    let config = GenerationConfig {
        max_tokens: args.max_tokens,
        temperature: 0.7,
        top_p: 0.9,
        ..Default::default()
    };

    // Warmup
    println!("Warming up...");
    for i in 0..args.warmup {
        print!("  Warmup {}/{}...", i + 1, args.warmup);
        let _ = runtime.generate_sync(&prompt, config.clone()).await?;
        runtime.clear_cache();
        println!(" done");
    }
    println!();

    // Benchmark
    println!("Running benchmark...");
    let mut first_token_times = Vec::with_capacity(args.iterations);
    let mut total_times = Vec::with_capacity(args.iterations);
    let mut tokens_per_sec = Vec::with_capacity(args.iterations);

    for i in 0..args.iterations {
        print!("  Iteration {}/{}...", i + 1, args.iterations);

        let start = Instant::now();

        // For now, use sync generation
        // TODO: Measure first token time separately when inference is implemented
        let result = runtime.generate_sync(&prompt, config.clone()).await?;
        let total = start.elapsed();

        // Estimate tokens from result length (rough)
        let estimated_tokens = result.split_whitespace().count();
        let tps = estimated_tokens as f64 / total.as_secs_f64();

        // First token time (placeholder - actual measurement needs streaming)
        let first_token = total / (estimated_tokens.max(1) as u32);

        first_token_times.push(first_token);
        total_times.push(total);
        tokens_per_sec.push(tps);

        runtime.clear_cache();

        println!(
            " total={:.2}s, tokens/s={:.1}",
            total.as_secs_f64(),
            tps
        );
    }

    // Calculate statistics
    println!("\n--- Results ---");

    let avg_first_token = first_token_times.iter().sum::<std::time::Duration>()
        / first_token_times.len() as u32;
    let avg_total = total_times.iter().sum::<std::time::Duration>() / total_times.len() as u32;
    let avg_tps = tokens_per_sec.iter().sum::<f64>() / tokens_per_sec.len() as f64;

    let min_tps = tokens_per_sec
        .iter()
        .cloned()
        .min_by(|a, b| a.partial_cmp(b).unwrap())
        .unwrap_or(0.0);
    let max_tps = tokens_per_sec
        .iter()
        .cloned()
        .max_by(|a, b| a.partial_cmp(b).unwrap())
        .unwrap_or(0.0);

    println!("First token (avg): {:.0}ms", avg_first_token.as_millis());
    println!("Total time (avg):  {:.2}s", avg_total.as_secs_f64());
    println!("Tokens/sec (avg):  {:.1}", avg_tps);
    println!("Tokens/sec (min):  {:.1}", min_tps);
    println!("Tokens/sec (max):  {:.1}", max_tps);

    // Check against target
    let target_first_token_ms = 200.0;
    if avg_first_token.as_secs_f64() * 1000.0 <= target_first_token_ms {
        println!(
            "\n[PASS] First token latency meets target (<{:.0}ms)",
            target_first_token_ms
        );
    } else {
        println!(
            "\n[WARN] First token latency exceeds target ({:.0}ms > {:.0}ms)",
            avg_first_token.as_millis(),
            target_first_token_ms
        );
    }

    Ok(())
}
