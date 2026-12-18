//! NemoChonk state geometry. A sparse layer owns its KV and indexer banks.

pub mod state;
pub use state::{SparseLayerView, SparseStateView, StatePlan, StatePool};

pub mod bench;
pub(crate) mod ffn;
pub(crate) mod gdp;
pub(crate) mod head;
pub(crate) mod moe;
pub(crate) mod sparse;

pub(crate) const FORWARD_PENDING: &str = "NemoChonk forward pass is not implemented yet";
