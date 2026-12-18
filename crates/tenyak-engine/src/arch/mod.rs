//! Model-specific code, one module per architecture. Shared infrastructure
//! (`Runtime`, `ModelRunner`, the scheduler, prefix cache, KV pool) stays outside
//! `arch/`.

pub mod inkling2;
pub mod qwen3;
pub mod qwen4;
