//! Policy helpers for the memory plan live in [`crate::memguard::MarginPolicy`]
//! and [`crate::memplan::model::MemoryPlan`]; this module re-exports the
//! constants for callers that use the plan's vocabulary.
pub use crate::memguard::{
    MarginPolicy, HC_DRIFT, HOST_BASELINE, LATE_MARGIN, OPTIONAL_FLOOR, STARTUP_UNMODELED,
};
