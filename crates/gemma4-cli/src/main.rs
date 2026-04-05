//! Gemma 4 CLI - Command-line interface for testing and inference

mod commands;

use clap::{Parser, Subcommand};
use tracing_subscriber::{fmt, prelude::*, EnvFilter};

#[derive(Parser)]
#[command(name = "gemma4")]
#[command(author = "Kwatt Research")]
#[command(version)]
#[command(about = "Gemma 4 inference engine CLI", long_about = None)]
struct Cli {
    /// Enable verbose logging
    #[arg(short, long, global = true)]
    verbose: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Generate text from a prompt
    Generate(commands::generate::GenerateArgs),

    /// Download a model from Hugging Face Hub
    Download(commands::download::DownloadArgs),

    /// Run performance benchmarks
    Bench(commands::bench::BenchArgs),

    /// Show model information
    Info(commands::info::InfoArgs),
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    // Initialize logging
    let filter = if cli.verbose {
        EnvFilter::new("debug")
    } else {
        EnvFilter::new("info")
    };

    tracing_subscriber::registry()
        .with(fmt::layer().with_target(false))
        .with(filter)
        .init();

    match cli.command {
        Commands::Generate(args) => commands::generate::run(args).await,
        Commands::Download(args) => commands::download::run(args).await,
        Commands::Bench(args) => commands::bench::run(args).await,
        Commands::Info(args) => commands::info::run(args).await,
    }
}
