//! Model-specific code, one module per architecture. Shared infrastructure
//! (`Runtime`, `ModelRunner`, the scheduler, prefix cache, KV pool) stays outside
//! `arch/`; the old top-level paths (`crate::dspark`, `crate::runner::qwen4`, …)
//! are re-exports kept so callers and binaries do not change.

pub mod inkling2;
pub mod qwen4;
