//! NemoChonk state geometry. A sparse layer owns its KV and indexer banks.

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
pub(crate) mod vision;
