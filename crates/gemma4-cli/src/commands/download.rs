//! Download command - download models from Hugging Face Hub

use anyhow::Result;
use clap::Args;
use gemma4_loader::ModelDownloader;
use std::path::PathBuf;

#[derive(Args)]
pub struct DownloadArgs {
    /// Hugging Face repository ID (e.g., "google/gemma-4-E2B-it")
    #[arg(short, long)]
    repo: String,

    /// Output directory for the model
    #[arg(short, long, default_value = "./models")]
    output: PathBuf,

    /// Skip integrity verification
    #[arg(long)]
    skip_verify: bool,

    /// Maximum retries for failed downloads
    #[arg(long, default_value = "3")]
    retries: u32,
}

pub async fn run(args: DownloadArgs) -> Result<()> {
    tracing::info!("Downloading model: {}", args.repo);
    tracing::info!("Output directory: {}", args.output.display());

    // Create output directory name from repo
    let model_name = args.repo.split('/').last().unwrap_or(&args.repo);
    let output_dir = args.output.join(model_name);

    // Create downloader
    let config = gemma4_loader::downloader::DownloadConfig {
        verify_integrity: !args.skip_verify,
        max_retries: args.retries,
        ..Default::default()
    };

    let downloader = ModelDownloader::with_config(config)?;

    // Download with progress bar
    let result = downloader
        .download_with_progress_bar(&args.repo, &output_dir)
        .await?;

    tracing::info!("Download complete: {}", result.display());
    println!("\nModel downloaded to: {}", result.display());
    println!("To use: gemma4 generate --model {}", result.display());

    Ok(())
}
