//! Gemma 4 Core - Model wrapper and core inference logic
//!
//! This crate provides the core components for Gemma 4 inference:
//! - Model configuration parsing
//! - Thinking-state stream parsing
//! - KV cache management

pub mod config;
pub mod thinking;

pub use config::{Gemma4Config, VisionConfig, AudioConfig};
pub use thinking::{Channel, ChanneledToken, ThinkingParser};
