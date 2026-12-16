//! tenyak-engine: forward pass, decode loop and scheduler across supported
//! model architectures (Qwen4-35B-A3B, Inkling-2).

pub mod arch;
pub mod benchprompt;
pub mod benchstate;
pub mod checkkit;
pub mod coded;
pub mod drafter;
pub(crate) mod fingerprint;
pub mod foldcache;
pub mod forward;
pub mod pick;
pub mod prefix;
pub mod prefixdisk;
pub mod prefixstore;
pub mod provenance;
pub mod golden;
pub mod hc;
pub mod imageproc;
pub mod kvfloor;
pub mod kvpool;
pub mod memguard;
pub mod memplan;
pub mod numerics_epoch;
pub mod options;
pub mod mixload;
pub mod videoproc;
pub mod jpeg;
pub mod profile;
pub mod rope;
pub mod row_window;
pub mod runner;
pub mod scheduler;
pub mod spec;
pub mod state;
pub(crate) mod util;
pub mod vision;
pub mod weights;
pub mod workspace;

pub use forward::Engine;
pub use options::{CheckValues, DrafterPlan, EngineOptions, EngineSpec, PlannedStartup, WarmKnobs};
pub use knobs;

/// Host-side bf16 conversions, for checks that model the prompt hooks' rounding.
pub mod bf16 {
    pub use tenyak_cuda::{bf16_to_f32, f32_to_bf16};
}
pub use numerics_epoch::NUMERICS_EPOCH;
pub use runner::{DraftVocabPolicy, GraphStats, Inkling2Runner, ModelRunner, Qwen4Runner, Runtime};
pub use tenyak_cuda::kernels::KvDtype;
pub use tenyak_cuda::memledger;
pub use profile::{Profile, Stage};
pub use rope::RopeTable;
pub use row_window::ROW_INVARIANT_MAX_T;
pub use scheduler::{Scheduler, StepReport};
pub use vision::{Grid, VisionOutput, VisionTower};
pub use weights::Qwen4Weights;
// The old paths of the modules that moved under `arch/` (#102).
pub use arch::inkling2::{dspark, imageproc_inkling2, vision_inkling2};
pub use arch::qwen4::{dflash, mtp};

/// Whether the MTP head should be built and its weights promoted from the
/// environment (`TENYAK_MTP` overrides; otherwise off when `TENYAK_DFLASH` is set).
pub fn mtp_head_wanted() -> bool {
    match std::env::var("TENYAK_MTP") {
        Ok(v) if v == "1" || v.eq_ignore_ascii_case("true") => true,
        Ok(v) if v == "0" || v.eq_ignore_ascii_case("false") => false,
        _ => std::env::var("TENYAK_DFLASH").is_err(),
    }
}

#[cfg(test)]
pub(crate) mod testcfg;

#[cfg(test)]
mod knob_tests {
    /// The registry's expiry is judged against this crate's release: a row that is
    /// due at the version we are about to ship must not ship with it.
    #[test]
    fn no_knob_has_expired_at_this_release() {
        let v = knobs::render::parse_version(env!("CARGO_PKG_VERSION")).expect("the package version is x.y.z");
        if let Err(why) = knobs::validate_expiry(v) {
            panic!("{why}");
        }
    }

    /// The table the engine's banner, #93's provenance and the generated reference
    /// all read is well formed (names, order, owners, lifecycle, secrecy).
    #[test]
    fn the_knob_registry_is_valid() {
        if let Err(bad) = knobs::validate() {
            panic!("the knob registry is invalid:\n{}", bad.join("\n"));
        }
    }
}
