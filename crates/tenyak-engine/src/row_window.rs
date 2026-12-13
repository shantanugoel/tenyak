//! The exactness window: one constant, and the refusal of every knob value that moves it.
//!
//! Speculative decoding commits exactly what plain decoding would because, up to
//! [`ROW_INVARIANT_MAX_T`] rows, every kernel on the verify path computes row `i` of a `T`-row call
//! as a one-row call does (`rowinv` checks it).  Three knobs choose where a path crosses over to a
//! different kernel; set below the window (or to 0, which sends *every* row down the other path)
//! they would split a verify batch across two kernels and break `speculative == plain`.  The
//! engine refuses such values at start-up, before any weights are opened:
//!
//! | knob | 0 means |
//! |---|---|
//! | `TENYAK_SKINNY_MAX_M` | cuBLASLt for every dense GEMM |
//! | `TENYAK_MOE_DECODE_MAX_T` | the grouped tensor-core MoE GEMM |
//! | `TENYAK_HC_SMALL_MAX_T` | the unfused hyper-connection path |
//!
//! `1..window` is always refused, `0` only while speculating (a drafter is configured and
//! `TENYAK_SPEC_K > 0`), a value that is not a non-negative integer always, and `>= window` never:
//! above the window the kernels refuse the shape and fall back, which leaves the window alone.
//!
//! All three share one grammar, `ty_row_knob_parse` in `kernels/tenyak_skinny.cu`, so a typo is an
//! error and not a silent 0.  Each value is parsed once and the readers (`forward::moe_decode_max_t`,
//! `hc::small`, `ty_lt_gemm_bf16`) use the validated value.

use std::sync::OnceLock;

use tenyak_cuda::kernels;

/// Most rows a speculative verify may hold, and the boundary every row-crossover path keeps: up to
/// this many rows, every kernel on the verify path computes row i of a T-row call exactly as a
/// one-row call would (`rowinv` checks it), so speculative output == plain output.  Mirrored as
/// `TY_ROW_INVARIANT_MAX_T` in `kernels/tenyak_api.h` (a unit test checks the two agree).
pub const ROW_INVARIANT_MAX_T: usize = 16;

const _: () = assert!(crate::scheduler::SPEC_MAX_ROWS <= ROW_INVARIANT_MAX_T);
const _: () = assert!(crate::scheduler::SPEC_MAX_K < ROW_INVARIANT_MAX_T);
const _: () = assert!(crate::dflash::MAX_BLOCK < ROW_INVARIANT_MAX_T);

/// The three row-crossover knobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Knob {
    SkinnyMaxM,
    MoeDecodeMaxT,
    HcSmallMaxT,
}

impl Knob {
    pub(crate) const ALL: [Knob; 3] = [Knob::SkinnyMaxM, Knob::MoeDecodeMaxT, Knob::HcSmallMaxT];

    pub(crate) fn env(self) -> &'static str {
        match self {
            Knob::SkinnyMaxM => "TENYAK_SKINNY_MAX_M",
            Knob::MoeDecodeMaxT => "TENYAK_MOE_DECODE_MAX_T",
            Knob::HcSmallMaxT => "TENYAK_HC_SMALL_MAX_T",
        }
    }

    /// What the knob's `0` selects.
    fn zero_means(self) -> &'static str {
        match self {
            Knob::SkinnyMaxM => "cuBLASLt for every dense GEMM",
            Knob::MoeDecodeMaxT => "the grouped tensor-core MoE GEMM",
            Knob::HcSmallMaxT => "the unfused hyper-connection path",
        }
    }

    /// The value the engine uses: `Ok(n)`, or `Err(raw text)` when the variable is malformed.
    /// Parsed once (`TENYAK_SKINNY_MAX_M` in C, where `ty_lt_gemm_bf16` reads the same value).
    pub(crate) fn value(self) -> Result<usize, String> {
        static MOE: OnceLock<Result<usize, String>> = OnceLock::new();
        static HC: OnceLock<Result<usize, String>> = OnceLock::new();
        match self {
            Knob::SkinnyMaxM => kernels::skinny_max_m().ok_or_else(|| raw_env(self.env())),
            Knob::MoeDecodeMaxT => MOE.get_or_init(|| parse_env(self.env())).clone(),
            Knob::HcSmallMaxT => HC.get_or_init(|| parse_env(self.env())).clone(),
        }
    }
}

/// The variable's text, for a message.
fn raw_env(name: &str) -> String {
    std::env::var_os(name).map(|v| v.to_string_lossy().into_owned()).unwrap_or_default()
}

fn parse_env(name: &str) -> Result<usize, String> {
    match std::env::var_os(name) {
        None => Ok(ROW_INVARIANT_MAX_T),
        Some(v) => match v.to_str() {
            Some(s) => kernels::row_knob_parse(Some(s), ROW_INVARIANT_MAX_T).ok_or_else(|| s.to_string()),
            None => Err(v.to_string_lossy().into_owned()),
        },
    }
}

/// Rejects a malformed value, `1..ROW_INVARIANT_MAX_T` always, and 0 while speculating.
pub(crate) fn check_knob(k: Knob, v: Result<usize, String>, speculating: bool) -> Result<(), String> {
    let env = k.env();
    let w = ROW_INVARIANT_MAX_T;
    match v {
        Err(raw) => Err(format!("{env}=\"{raw}\": not a non-negative integer (unset = {w})")),
        Ok(0) if speculating => Err(format!(
            "{env}=0 while speculating: 0 means {}, which is not guaranteed row-invariant across \
             verify batch sizes, so speculative output can differ from plain; use >= {w}, or turn \
             speculation off (TENYAK_SPEC_K=0, TENYAK_MTP=0 or --drafter off)",
            k.zero_means()
        )),
        Ok(0) => Ok(()),
        Ok(n) if n < w => Err(format!(
            "{env}={n}: use 0 ({}) or >= {w}; a smaller value runs the rows of a speculative verify \
             batch (up to {w}) through a different kernel than a one-row decode, so speculative \
             output can differ from plain",
            k.zero_means()
        )),
        Ok(_) => Ok(()),
    }
}

/// [`check_knob`] over the three knobs with their live values; the first error wins.
pub fn row_window_ok(speculating: bool) -> Result<(), String> {
    Knob::ALL.into_iter().try_for_each(|k| check_knob(k, k.value(), speculating))
}

/// Whether an engine with (or about to get) a drafter will speculate: the drafter exists and
/// `spec_k` (`TENYAK_SPEC_K`, [`crate::scheduler::default_spec_k`]) is not 0.
pub fn speculating(drafter: bool, spec_k: usize) -> bool {
    drafter && spec_k > 0
}

/// The check every engine entry runs before it opens any weights: [`row_window_ok`] for an engine
/// that will speculate when `drafter` is true and `TENYAK_SPEC_K` is not 0.
pub fn start_check(drafter: bool) -> Result<(), String> {
    row_window_ok(speculating(drafter, crate::scheduler::default_spec_k()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_is_refused_only_while_speculating() {
        for k in Knob::ALL {
            assert!(check_knob(k, Ok(0), false).is_ok(), "{k:?}");
            let e = check_knob(k, Ok(0), true).unwrap_err();
            assert!(e.contains(k.env()) && e.contains("=0") && e.contains("speculat"), "{e}");
        }
    }

    #[test]
    fn values_below_the_window_are_refused_either_way() {
        for k in Knob::ALL {
            for v in [1, 8, ROW_INVARIANT_MAX_T - 1] {
                for spec in [false, true] {
                    let e = check_knob(k, Ok(v), spec).unwrap_err();
                    let want = format!(">= {ROW_INVARIANT_MAX_T}");
                    assert!(e.contains(k.env()) && e.contains(&format!("={v}")) && e.contains(&want), "{e}");
                }
            }
        }
    }

    #[test]
    fn the_window_and_above_are_accepted() {
        for k in Knob::ALL {
            for v in [ROW_INVARIANT_MAX_T, ROW_INVARIANT_MAX_T + 1, 1 << 20] {
                for spec in [false, true] {
                    assert!(check_knob(k, Ok(v), spec).is_ok(), "{k:?} {v} {spec}");
                }
            }
        }
    }

    #[test]
    fn a_malformed_value_is_refused_either_way() {
        for k in Knob::ALL {
            for raw in ["abc", "-1", "", "+16", " 16"] {
                for spec in [false, true] {
                    let e = check_knob(k, Err(raw.into()), spec).unwrap_err();
                    assert!(e.contains(k.env()) && e.contains("not a non-negative integer"), "{e}");
                    assert!(e.contains(&format!("\"{raw}\"")), "{e}");
                }
            }
        }
    }

    #[test]
    fn speculating_needs_a_drafter_and_a_draft_length() {
        assert!(speculating(true, 2));
        assert!(!speculating(true, 0));
        assert!(!speculating(false, 2));
        assert!(!speculating(false, 0));
    }

    #[test]
    fn the_cuda_header_mirrors_the_constant() {
        let header = include_str!("../../../kernels/tenyak_api.h");
        let want = format!("#define TY_ROW_INVARIANT_MAX_T {ROW_INVARIANT_MAX_T}");
        assert!(header.lines().any(|l| l.trim_end() == want), "kernels/tenyak_api.h lacks `{want}`");
    }

    #[test]
    fn the_window_equals_the_names_derived_from_it() {
        assert_eq!(crate::scheduler::SPEC_MAX_ROWS, ROW_INVARIANT_MAX_T);
    }
}
