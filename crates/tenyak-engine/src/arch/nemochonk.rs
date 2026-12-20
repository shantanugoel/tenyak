//! NemoChonk state geometry. A sparse layer owns its KV and indexer banks.

/// Map a CUDA call error into the NemoChonk error string; `module` is the
/// calling component's label with its trailing space (`"FFN "`, `""`, ...).
pub(crate) fn cuda<T>(
    module: &str,
    op: &str,
    r: tenyak_cuda::CudaResult<T>,
) -> Result<T, String> {
    r.map_err(|e| format!("NemoChonk {module}{op}: CUDA error {e}"))
}

pub mod state;
pub use state::{SparsePlan, SparseStateView, StatePlan, StatePool};

pub(crate) mod ffn;
pub(crate) mod gdp;
pub(crate) mod head;
pub(crate) mod moe;
pub(crate) mod sparse;

pub(crate) mod mtp;
pub(crate) mod runner;
pub(crate) mod verify;
pub mod vision;
