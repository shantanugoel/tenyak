//! The tracked paths compiled into these binaries: `dirty` is scoped to them.
//!
//! `crates/tenyak-engine/build.rs` includes this file, so the stamp it writes and the
//! provenance test that checks it read one list and cannot drift apart.

/// `tools/sasscmp` is in the list because `tenyak-cuda`'s build reads it to compute the
/// `KERNEL_ID` it stamps into the archive (#99), so an edit to it changes what the
/// binaries are.
pub const BUILD_INPUTS: [&str; 5] = ["crates", "kernels", "tools/sasscmp", "Cargo.toml", "Cargo.lock"];
