//! Model-specific code, one module per architecture. Shared infrastructure
//! (`Runtime`, `ModelRunner`, the scheduler, prefix cache, KV pool) stays outside
//! `arch/`.

pub mod inkling2;
pub(crate) mod nemochonk;
pub mod qwen4;
