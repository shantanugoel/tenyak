//! The exactness window: one constant.
//!
//! Speculative decoding commits exactly what plain decoding would because, up to
//! [`ROW_INVARIANT_MAX_T`] rows, every kernel on the verify path computes row `i` of a `T`-row call
//! as a one-row call does (`rowinv` checks it).  The paths that pick a kernel by row count (the
//! skinny GEMM, the fused small-T MoE and the decode-sized hyper-connection kernels) all cross over
//! at this constant, so a verify batch is never split across two kernels (#85).

/// Most rows a speculative verify may hold, and the boundary every row-crossover path keeps: up to
/// this many rows, every kernel on the verify path computes row i of a T-row call exactly as a
/// one-row call would (`rowinv` checks it), so speculative output == plain output.  Mirrored as
/// `TY_ROW_INVARIANT_MAX_T` in `kernels/tenyak_api.h` (a unit test checks the two agree).
pub const ROW_INVARIANT_MAX_T: usize = 16;

const _: () = assert!(crate::scheduler::SPEC_MAX_ROWS <= ROW_INVARIANT_MAX_T);
const _: () = assert!(crate::scheduler::SPEC_MAX_K < ROW_INVARIANT_MAX_T);
const _: () = assert!(crate::arch::qwen4::dflash::MAX_BLOCK < ROW_INVARIANT_MAX_T);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forward::takes_moe_decode;
    use crate::hc;
    use crate::scheduler::lookup_rows;
    use tenyak_cuda::kernels;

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
    #[test]
    fn hc_small_takes_exactly_the_window() {
        for t in 1..=ROW_INVARIANT_MAX_T {
            assert!(hc::small(t, 1024, 2, 256), "T={t}");
        }
        assert!(!hc::small(0, 1024, 2, 256));
        assert!(!hc::small(ROW_INVARIANT_MAX_T + 1, 1024, 2, 256));
    }

    #[test]
    fn hc_small_refuses_unsupported_shapes_inside_the_window() {
        assert!(!hc::small(1, 1028, 2, 256), "h not a multiple of 8");
        assert!(!hc::small(1, 1024, 5, 256), "more than four hyper-connections");
        assert!(!hc::small(1, 1024, 2, 128), "low rank not a multiple of 256");
    }

    #[test]
    fn fused_moe_stops_at_the_window_though_its_kernels_take_more_rows() {
        let room = usize::MAX;
        assert!(takes_moe_decode(ROW_INVARIANT_MAX_T, 8, 1024, 256, 256, room));
        assert!(kernels::moe_decode_ok(ROW_INVARIANT_MAX_T + 1, 8, 1024, 256, 256));
        assert!(!takes_moe_decode(ROW_INVARIANT_MAX_T + 1, 8, 1024, 256, 256, room));
    }

    #[test]
    fn fused_moe_refuses_unsupported_shapes_inside_the_window() {
        let room = usize::MAX;
        assert!(!takes_moe_decode(1, 7, 1024, 256, 256, room), "top-7");
        assert!(!takes_moe_decode(1, 8, 1028, 256, 256, room), "h");
        assert!(!takes_moe_decode(1, 8, 1024, 260, 256, room), "intermediate size");
        assert!(!takes_moe_decode(1, 8, 1024, 256, 260, room), "shared intermediate size");
    }

    #[test]
    fn fused_moe_needs_its_whole_workspace() {
        let need = kernels::moe_decode_workspace_bytes(ROW_INVARIANT_MAX_T, 8, 256, 256);
        assert!(takes_moe_decode(ROW_INVARIANT_MAX_T, 8, 1024, 256, 256, need));
        assert!(!takes_moe_decode(ROW_INVARIANT_MAX_T, 8, 1024, 256, 256, need - 1));
    }

    #[test]
    fn a_lookup_draft_and_its_input_row_stay_inside_every_bound() {
        let big = 1 << 20;
        // the widest draft plus the input row fills the window
        assert_eq!(lookup_rows(big, big, big, big, big) + 1, ROW_INVARIANT_MAX_T);
        assert_eq!(lookup_rows(5, big, big, big, big), 5, "the configured length");
        assert_eq!(lookup_rows(big, 5, big, big, big), 4, "remaining output");
        assert_eq!(lookup_rows(big, big, 10, big, big), 8, "room left");
        assert_eq!(lookup_rows(big, big, big, 4, big), 3, "tokens per forward");
        assert_eq!(lookup_rows(big, big, big, big, 8), 7, "logits rows");
        assert_eq!(lookup_rows(big, 0, 1, 0, 0), 0);
    }
}
