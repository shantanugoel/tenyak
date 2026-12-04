//! tenyak-model: Qwen4 config, safetensors mmap store and weight residency.

pub mod config;
pub mod ngram;
pub mod ple;
pub mod safetensors;
pub mod store;

pub use config::{Config, TextConfig, VisionConfig};
pub use ple::NgramHasher;
pub use safetensors::Dtype;
pub use store::{ModelStore, NgramTable, TensorInfo};
