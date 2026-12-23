// Private C++ interface between tenyak_qsa.cu (the indexer: scorers, the legacy
// select, ty_qsa_indexer) and tenyak_qsa_select.cu (the multi-block and
// tile-max selects, the indexer's workspace layout).  Not part of the extern "C"
// surface, so not in tenyak_api.h; included by both .cu files so a signature
// drift between them is a compile or link error.
#pragma once
#include <cstddef>
#include <cuda_runtime.h>

// the select sorts `group_budget` keys in shared memory: npow2 <= 4096
#define QSA_MAX_NPOW2 4096
// multi-block select: at most this many rows per launch (decode, MTP verify and
// the 16-row multi-sequence verify); more rows already fill the GPU with the
// one-block-per-row kernel
#define QSA_MB_MAX_T 32
#define QSA_MB_MAX_NB 64
// tile-max select: groups per tile, survivor list capacity (tiles)
#define QSA_TM_TILE 8
#define QSA_TM_SURV_CAP 2048
// prepared queries of the tensor-core scorer: [T][4 heads][128] bf16
#define QSA_QPREP_ROW_BYTES (4 * 128 * 2)

// size thresholds of the select paths (490d0d1; the 512k measurements are in docs/research/README.md)
#define QSA_MB_MIN_GROUPS 8192  // multi-block from this many groups (auto)
#define QSA_MB_SLICE 4096       // groups per multi-block slice
#define QSA_TM_MIN_GROUPS 8192  // tile-max from this many groups (auto)

// the check keys qsa-select and qsa-score-ws-mib, read once
enum QsaSelectMode { QSA_SEL_AUTO = 0, QSA_SEL_LEGACY = 1, QSA_SEL_FORCE = 2, QSA_SEL_BSEARCH = 3 };
struct QsaSelEnv {
    int mode;              // QsaSelectMode
    size_t score_ws_bytes; // budget for the row-batched score buffer
};
const QsaSelEnv &qsa_sel_env();

// shape constants every select kernel needs
struct QsaSelShape {
    int ratio, budget, group_budget, max_groups, idx_width, npow2_pairs;
};

// the indexer's workspace: [slot map 3S ints | scores R rows | tmax R rows |
// multi-block state | prepared queries T rows]; one helper for the size
// function and for ty_qsa_indexer, so the two cannot disagree
struct QsaIdxLayout {
    int R;           // rows per score batch (== T below 64 rows or when it fits the budget)
    int ntile_max;   // ceil(max_groups / QSA_TM_TILE)
    bool tm_reserved;
    size_t off_scores, off_tmax, off_sel, off_qprep, total;
};
QsaIdxLayout qsa_idx_layout(int T, int S, int max_groups);
// per-row multi-block state, sized for the largest npow2 so the size function
// needs no budget argument
size_t qsa_selrow_bytes(int npow2_pairs);

// the legacy one-block-per-row select (defined in tenyak_qsa.cu; the oracle)
cudaError_t qsa_select_legacy_launch(const int *slot, const int *pos, float *scores, int *out_idx,
                                     int T, const QsaSelShape &sh, cudaStream_t st);
// the 32-pass binary search (the A/B reference, no PDL)
cudaError_t qsa_select_bsearch_launch(const int *slot, const int *pos, float *scores, int *out_idx,
                                      int T, const QsaSelShape &sh, cudaStream_t st);

// multi-block select, T <= QSA_MB_MAX_T rows; `state` is qsa_selrow_bytes(QSA_MAX_NPOW2) * T bytes
// of scratch.  neg_ctl reverses the canonical tie order (the check's negative control).
cudaError_t qsa_mb_select_launch(const int *slot, const int *pos, const float *scores,
                                 int *out_idx, void *state, int T, const QsaSelShape &sh,
                                 cudaStream_t st, bool neg_ctl = false);
// tile-max select over `tmax` [T][ntile_max] (the scorer's 8-group maxima)
cudaError_t qsa_tm_select_launch(const int *slot, const int *pos, const float *scores,
                                 const unsigned *tmax, int ntile_max, int *out_idx, int T,
                                 const QsaSelShape &sh, cudaStream_t st,
                                 const int *only_if_flag = nullptr);
// lossless tmax-only + union-MMA rescore helpers (used at long context)
cudaError_t qsa_tm_surv_launch(const int *pos, const unsigned *tmax, int ntile_max,
                               int *surv_tiles, int *surv_cnt, int *overflow_flag, int T,
                               const QsaSelShape &sh, cudaStream_t st);
cudaError_t qsa_tm_build_union_launch(const int *slot, const int *surv_tiles_in,
                                      const int *surv_cnt_in, int *surv_tiles_out,
                                      int *surv_cnt_out, int *union_tiles,
                                      unsigned long long *union_masks, int *union_cnt,
                                      int *union_slot, int *overflow_flag, int T, int ntile_max,
                                      int qblock_rows, cudaStream_t st);
cudaError_t qsa_tm_select_from_surv_launch(const int *slot, const int *pos, const float *scores,
                                           const int *surv_tiles, const int *surv_cnt,
                                           int *overflow_flag, int *out_idx, int T,
                                           const QsaSelShape &sh, cudaStream_t st);
// derive the 8-group maxima from a finished score matrix (the tests' stand-in for the scorer)
cudaError_t qsa_tmax_from_scores_launch(const int *pos, const float *scores, unsigned *tmax,
                                        int ntile_max, int T, const QsaSelShape &sh,
                                        cudaStream_t st);

// debug: compare the production path with the reference (see TENYAK_CHECK=qsa-exactcheck)
struct QsaExactArgs {
    const char *path;       // "legacy" | "multiblock" | "tilemax"
    int call, batches, T, t0_last, rows_last, max_groups, ratio, budget, group_budget, idx_width;
    int ntile_max;
    const int *pos_host;                // [T]
    const float *ref_scores;            // device [T][max_groups]
    const int *ref_idx;                 // device [T][idx_width]
    const int *out_idx;                 // device [T][idx_width]
    const float *scores_last;           // device [rows_last][max_groups]
    const unsigned *tmax_last;          // device [rows_last][ntile_max] or null
};
void qsa_exactcheck_report(const QsaExactArgs &a);
