//! Bump by hand in any PR whose outputs drift for a reason the canonical SASS
//! (KERNEL_ID) cannot see: Rust or C++ host code that picks a split, chunk,
//! order or format (launchers in kernels/*.cu included), or a numerics knob's
//! default.  `tools/gate --allow-drift` refuses an unbumped epoch.  Rule:
//! docs/DEVELOPING.md, "Changes allowed to round differently".
pub const NUMERICS_EPOCH: u32 = 1;
