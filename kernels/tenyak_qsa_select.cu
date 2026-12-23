// QSA indexer: the selects that replace the one-block-per-row k_qsa_select where
// that is slow, and the indexer's workspace layout.
//
//   * multi-block select (decode, T <= QSA_MB_MAX_T): a decode step has one
//     query, so the legacy select runs one block on a 48-SM GPU and its five
//     passes over the score row cost 5 ms per step at 512k.  Here each row is
//     split over `nb` blocks per pass; per-row state lives in the workspace and
//     the last block of a pass to finish decides the bin (a ticket, no spin
//     waits, so it is safe under PDL and graph replay).
//   * tile-max select (prefill, mma scorer): the scorer also writes the maximum
//     of every 8 consecutive groups; the select finds the k-th largest tile
//     maximum U, and only tiles whose maximum is >= U (a few thousand groups
//     instead of the whole row) can hold a selected group or a tie at the
//     threshold, so only those are read.
//
// Both reproduce the legacy kernel's output bit for bit.  What the legacy
// kernel computes: v = the k_sel-th largest key (key = the score's bits with the
// sign cleared), `above` = the number of keys > v, need = k_sel - above >= 1.
// The selected set is every key > v plus `need` of the keys == v, and WHICH of
// the ties is decided by the legacy traversal: 256 threads, `chunk = ceil(cg/8)`
// groups per warp, thread (warp, lane) owns g = warp*chunk + lane + 32*i, and
// ties are ranked by (warp*32 + lane, i).  `canon_key(g)` computes that rank
// from g alone, so any block split, atomic order or survivor order picks the
// same ties.  The set is then sorted by (key desc, g asc) and expanded into
// out_idx, so the output is a function of the set.
#define PDL_GROUP 16
#include "tenyak_api.h"
#include "tenyak_pdl.cuh"
#include "ty_common.cuh"
#include "tenyak_qsa_common.cuh"
#include "tenyak_qsa_select.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static_assert(QSA_QPREP_ROW_BYTES == 4 * 128 * sizeof(unsigned short), "prepared-query row size");

// ---- environment ------------------------------------------------------------

const QsaSelEnv &qsa_sel_env() {
    static QsaSelEnv env;
    static bool init = false;
    if (!init) {
        env.mode = QSA_SEL_AUTO;
        char b[32];
        const char *sel = nullptr;
        if (ty_ns_get("TENYAK_CHECK", "qsa-select", b, sizeof b)) sel = b;
        if (sel) {
            if (!strcmp(sel, "legacy")) env.mode = QSA_SEL_LEGACY;
            else if (!strcmp(sel, "force")) env.mode = QSA_SEL_FORCE;
            else if (!strcmp(sel, "bsearch")) env.mode = QSA_SEL_BSEARCH;
        }
        int mib = 512;
        if (ty_ns_get("TENYAK_CHECK", "qsa-score-ws-mib", b, sizeof b)) {
            int v = atoi(b);
            if (v > 0) mib = v;
        }
        env.score_ws_bytes = (size_t)mib << 20;
        init = true;
    }
    return env;
}

// ---- multi-block state ------------------------------------------------------

struct SelHdr {
    int hist[3][QSA_HIST_BINS];
    unsigned v, vmask;
    int above;
    int ticket[4]; // one per pass (0..2), 3 = collect
    int cnt_gt, cnt_tie;
    int pad;
};
static_assert(sizeof(SelHdr) % 8 == 0, "pairs follow the header, 8-byte aligned");

__host__ __device__ static inline int qsa_tiecap(int npow2_pairs) { return npow2_pairs > 512 ? npow2_pairs : 512; }

size_t qsa_selrow_bytes(int npow2_pairs) {
    const size_t b = sizeof(SelHdr) + (size_t)npow2_pairs * 8 + (size_t)qsa_tiecap(npow2_pairs) * 4;
    return (b + 255) & ~(size_t)255;
}

// ---- workspace layout --------------------------------------------------------

static inline size_t al256(size_t b) { return (b + 255) & ~(size_t)255; }

QsaIdxLayout qsa_idx_layout(int T, int S, int max_groups) {
    const QsaSelEnv &env = qsa_sel_env();
    QsaIdxLayout L;
    const size_t mg = max_groups > 0 ? (size_t)max_groups : 1;
    L.ntile_max = (int)((mg + QSA_TM_TILE - 1) / QSA_TM_TILE);
    const bool new_paths = env.mode == QSA_SEL_AUTO || env.mode == QSA_SEL_FORCE;
    L.tm_reserved = new_paths && T >= 64 && (env.mode == QSA_SEL_FORCE || (int)mg >= QSA_TM_MIN_GROUPS);
    // rows per score batch.  Below 64 rows (decode, verify) there is nothing to
    // batch; above, the score buffer is capped (and a multiple of the 64-row
    // mma block, so a batch is whole blocks).
    long long R = T;
    if (T >= 64) {
        const size_t per_row = mg * 4 + (L.tm_reserved ? (size_t)L.ntile_max * 4 : 0);
        long long fit = (long long)(env.score_ws_bytes / per_row);
        fit &= ~63ll;
        if (fit < 64) fit = 64;
        if (fit < R) R = fit;
    }
    L.R = (int)R;
    L.off_scores = (size_t)S * 3 * sizeof(int);
    L.off_tmax = al256(L.off_scores + (size_t)L.R * mg * sizeof(float));
    L.off_sel = L.off_tmax + (L.tm_reserved ? al256((size_t)L.R * L.ntile_max * 4) : 0);
    L.off_qprep = L.off_sel + (new_paths ? al256((size_t)QSA_MB_MAX_T * qsa_selrow_bytes(QSA_MAX_NPOW2)) : 0);
    L.total = L.off_qprep + (size_t)T * QSA_QPREP_ROW_BYTES;
    return L;
}

// ---- shared device code ------------------------------------------------------

// The legacy tie rank of group g: (warp*32 + lane) << 32 | iteration, for the
// 256-thread traversal with chunk = ceil(cg / 8) groups per warp.
__device__ __forceinline__ unsigned long long canon_key(int g, int chunk) {
    const int w = g / chunk, off = g - w * chunk;
    return ((unsigned long long)(w * 32 + (off & 31)) << 32) | (unsigned)(off >> 5);
}
__device__ __forceinline__ int canon_g(unsigned long long k, int chunk) {
    const int tidc = (int)(k >> 32), i = (int)(k & 0xffffffffu);
    return (tidc >> 5) * chunk + (tidc & 31) + 32 * i;
}

__device__ __forceinline__ int row_cg(const int *pos, int t, int ratio, int max_groups) {
    const int c = (pos[t] + 1) / ratio;
    return c > max_groups ? max_groups : c;
}

// the -1 / tail-group part of an output row, for rows with no selected group
__device__ __forceinline__ void write_row_nosel(int *orow, int cg, int query_count, int ratio,
                                                int budget, int idx_width, int tid, int nthreads) {
    for (int e = tid; e < idx_width; e += nthreads) {
        int val;
        if (e < budget) val = -1;
        else {
            const int tp = cg * ratio + (e - budget);
            val = (tp < query_count) ? tp : -1;
        }
        orow[e] = val;
    }
}

// pad, sort and expand: `pairs[0..k_sel)` holds the selected (~key << 32 | g)
__device__ __forceinline__ void finish_row(unsigned long long *pairs, int k_sel, int cg,
                                           int query_count, int ratio, int budget, int idx_width,
                                           int npow2_pairs, int *orow, int tid, int nthreads) {
    for (int i = tid; i < npow2_pairs; i += nthreads)
        if (i >= k_sel) pairs[i] = 0xffffffffffffffffull;
    __syncthreads();
    bitonic_sort_ull(pairs, npow2_pairs, tid, nthreads);
    for (int e = tid; e < idx_width; e += nthreads) {
        int val;
        if (e < k_sel * ratio) {
            const int g = (int)(pairs[e / ratio] & 0xffffffffu);
            val = g * ratio + (e % ratio);
        } else if (e < budget) {
            val = -1;
        } else {
            const int tp = cg * ratio + (e - budget);
            val = (tp < query_count) ? tp : -1;
        }
        orow[e] = val;
    }
}

// The tie scan of the legacy kernel over the whole row: pairs[above + rank] for
// the first `need` ties in (thread, iteration) order.  Used when more keys tie
// at the threshold than a tie buffer holds.  256 threads, all of them.
static __device__ void legacy_tie_scan(const float *srow, int cg, unsigned v, int above, int need,
                                unsigned long long *pairs, int *scan, int tid) {
    const int lane = tid & 31, warp = tid >> 5;
    const int chunk = (cg + 7) / 8;
    const int lo = warp * chunk, hi = min(cg, lo + chunk);
    int tie_local = 0;
    for (int g = lo + lane; g < hi; g += 32) tie_local += (fkey(srow[g]) == v) ? 1 : 0;
    const int tie_base = block_excl_scan(tie_local, scan, tid, 256);
    int written = 0;
    for (int g = lo + lane; g < hi; g += 32) {
        if (fkey(srow[g]) == v && tie_base + written < need) {
            pairs[above + tie_base + written] = ((unsigned long long)(~v) << 32) | (unsigned)g;
            ++written;
        }
    }
}

// The legacy kernel's body for one row, verbatim (the oracle is k_qsa_select in
// tenyak_qsa.cu; this copy serves the tile-max select's fallback rows).
// smem: pairs[npow2] | sw[32] | scan[256] | cnt[1] | hist[2048].
static __device__ void legacy_row(const float *srow, int cg, int query_count, int ratio, int budget,
                           int group_budget, int idx_width, int npow2_pairs, int *orow,
                           unsigned long long *pairs, int *sw, int *scan, int *cnt, int *hist) {
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int nwarps = nthreads >> 5;
    const int k_sel = min(group_budget, cg);
    if (k_sel > 0) {
        const int chunk = (cg + nwarps - 1) / nwarps;
        const int lo = warp * chunk;
        const int hi = min(cg, lo + chunk);
        const int niter = (hi > lo) ? ((hi - lo + 31) >> 5) : 0;
        unsigned v = 0u, vmask = 0u;
        int above = 0;
        for (int pass = 0; pass < QSA_HIST_PASSES; ++pass) {
            const int sh = (pass == 0) ? 21 : (pass == 1) ? 10 : 0;
            const int nb = (pass == 2) ? 10 : QSA_HIST_BITS;
            const unsigned bm = (1u << nb) - 1u;
            const int bins = 1 << nb;
            for (int b = tid; b < bins; b += nthreads) hist[b] = 0;
            __syncthreads();
            for (int it = 0; it < niter; ++it) {
                const int g = lo + lane + it * 32;
                const bool valid = (g < hi);
                const unsigned key = valid ? fkey(srow[g]) : 0u;
                const bool in = valid && ((key & vmask) == v);
                const unsigned bin = in ? ((key >> sh) & bm) : 0xffffffffu;
                const unsigned m = __match_any_sync(0xffffffffu, bin);
                if (in && lane == (__ffs(m) - 1)) atomicAdd(&hist[bin], __popc(m));
            }
            __syncthreads();
            const int per = bins / nthreads;
            int loc = 0;
            for (int i = 0; i < per; ++i) loc += hist[tid * per + i];
            const int total = block_sum_int(loc, sw, nwarps, tid, lane, warp);
            const int base = block_excl_scan(loc, scan, tid, nthreads);
            const int limit = total - (k_sel - above);
            int my_found = -1, my_add = 0;
            int pref = base;
            for (int i = 0; i < per; ++i) {
                const int b = tid * per + i;
                const int h = hist[b];
                if (pref <= limit && pref + h > limit) {
                    my_found = b;
                    my_add = total - pref - h;
                }
                pref += h;
            }
            const int found = block_max_int(my_found, sw, nwarps, tid, lane, warp);
            above += block_sum_int(my_add, sw, nwarps, tid, lane, warp);
            v |= ((unsigned)found) << sh;
            vmask |= bm << sh;
            __syncthreads();
        }
        const int c_gt = above;
        const int need = k_sel - c_gt;
        int tie_local = 0;
        for (int g = lo + lane; g < hi; g += 32) tie_local += (fkey(srow[g]) == v) ? 1 : 0;
        const int tie_base = block_excl_scan(tie_local, scan, tid, nthreads);
        if (tid == 0) *cnt = 0;
        __syncthreads();
        int written = 0;
        for (int g = lo + lane; g < hi; g += 32) {
            const unsigned key = fkey(srow[g]);
            if (key > v) {
                const int q = atomicAdd(cnt, 1);
                pairs[q] = ((unsigned long long)(~key) << 32) | (unsigned)g;
            } else if (key == v && tie_base + written < need) {
                pairs[c_gt + tie_base + written] = ((unsigned long long)(~key) << 32) | (unsigned)g;
                ++written;
            }
        }
        __syncthreads();
        finish_row(pairs, k_sel, cg, query_count, ratio, budget, idx_width, npow2_pairs, orow, tid,
                   nthreads);
    } else {
        write_row_nosel(orow, cg, query_count, ratio, budget, idx_width, tid, nthreads);
    }
}

// ============================================================================
// multi-block select
// ============================================================================

__device__ __forceinline__ SelHdr *sel_row(void *state, int t, size_t stride) {
    return (SelHdr *)((char *)state + (size_t)t * stride);
}
__device__ __forceinline__ unsigned long long *sel_pairs(SelHdr *S) {
    return (unsigned long long *)(S + 1);
}
__device__ __forceinline__ int *sel_ties(SelHdr *S, int npow2_pairs) {
    return (int *)(sel_pairs(S) + npow2_pairs);
}

__global__ void k_qsa_mb_init(void *state, size_t stride) {
    pdl_trigger();
    pdl_wait_launder(state);
    SelHdr *S = sel_row(state, blockIdx.x, stride);
    int *w = (int *)S;
    // the histograms, v/vmask/above (rewritten by pass 0's last block), tickets and counters
    const int n = (int)(offsetof(SelHdr, pad) / sizeof(int));
    for (int i = threadIdx.x; i < n; i += blockDim.x) w[i] = 0;
}

// One radix pass over a slice of the row.  The last block of the row to finish
// reads the global histogram and decides the bin.
__global__ __launch_bounds__(256) void k_qsa_mb_hist(const int *__restrict__ pos,
                                                     const float *__restrict__ scores, void *state,
                                                     size_t stride, int ratio, int group_budget,
                                                     int max_groups, int pass) {
    pdl_trigger();
    pdl_wait_launder(pos, scores, state);
    __shared__ int hist[QSA_HIST_BINS];
    __shared__ int sw[32];
    __shared__ int scan[256];
    __shared__ int last;
    const int t = blockIdx.y, b = blockIdx.x, nb = gridDim.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int cg = row_cg(pos, t, ratio, max_groups);
    const int k_sel = min(group_budget, cg);
    if (k_sel <= 0) return; // row-uniform: every block of the row leaves
    SelHdr *S = sel_row(state, t, stride);
    const unsigned v = pass ? S->v : 0u;
    const unsigned vmask = pass ? S->vmask : 0u;
    const int sh = (pass == 0) ? 21 : (pass == 1) ? 10 : 0;
    const int nbits = (pass == 2) ? 10 : QSA_HIST_BITS;
    const unsigned bm = (1u << nbits) - 1u;
    const int bins = 1 << nbits;
    for (int i = tid; i < bins; i += 256) hist[i] = 0;
    __syncthreads();
    const int per = (cg + nb - 1) / nb;
    const int g0 = b * per, g1 = min(cg, g0 + per);
    const float *srow = scores + (size_t)t * max_groups;
    for (int base = g0 + warp * 32; base < g1; base += 256) {
        const int g = base + lane;
        const bool valid = g < g1;
        const unsigned key = valid ? fkey(srow[g]) : 0u;
        const bool in = valid && ((key & vmask) == v);
        const unsigned bin = in ? ((key >> sh) & bm) : 0xffffffffu;
        const unsigned m = __match_any_sync(0xffffffffu, bin);
        if (in && lane == (__ffs(m) - 1)) atomicAdd(&hist[bin], __popc(m));
    }
    __syncthreads();
    for (int i = tid; i < bins; i += 256) {
        const int h = hist[i];
        if (h) atomicAdd(&S->hist[pass][i], h);
    }
    __threadfence(); // release: this block's histogram adds are visible before its ticket
    __syncthreads();
    // an empty slice still takes its ticket; the acquire fence is on the thread that took it, and
    // the barrier carries it to the other threads of the (last) block
    if (tid == 0) {
        last = (atomicAdd(&S->ticket[pass], 1) == nb - 1);
        if (last) __threadfence();
    }
    __syncthreads();
    if (!last) return;
    const int above0 = pass ? S->above : 0;
    const int *gh = S->hist[pass];
    const int pb = bins / 256;
    int loc = 0;
    for (int i = 0; i < pb; ++i) loc += __ldcg(gh + tid * pb + i);
    const int total = block_sum_int(loc, sw, 8, tid, lane, warp);
    const int basep = block_excl_scan(loc, scan, tid, 256);
    const int limit = total - (k_sel - above0);
    int my_found = -1, my_add = 0, pref = basep;
    for (int i = 0; i < pb; ++i) {
        const int h = __ldcg(gh + tid * pb + i);
        if (pref <= limit && pref + h > limit) {
            my_found = tid * pb + i;
            my_add = total - pref - h;
        }
        pref += h;
    }
    const int found = block_max_int(my_found, sw, 8, tid, lane, warp);
    const int add = block_sum_int(my_add, sw, 8, tid, lane, warp);
    if (tid == 0) {
        S->v = v | ((unsigned)found << sh);
        S->vmask = vmask | (bm << sh);
        S->above = above0 + add;
    }
}

// Collect the keys above the threshold and the keys at it; the last block of the
// row picks the ties, sorts and writes the row.  NEG reverses the canonical tie
// choice (the check's negative control; no cost in the real kernel).
template <bool NEG>
__global__ __launch_bounds__(256) void k_qsa_mb_collect(const int *__restrict__ pos,
                                                        const float *__restrict__ scores,
                                                        void *state, size_t stride,
                                                        int *__restrict__ out_idx, int ratio,
                                                        int budget, int group_budget,
                                                        int max_groups, int idx_width,
                                                        int npow2_pairs) {
    pdl_trigger();
    pdl_wait_launder(pos, scores, state, out_idx);
    extern __shared__ __align__(16) unsigned char smem_mb[];
    const int tiecap = qsa_tiecap(npow2_pairs);
    unsigned long long *pairs = (unsigned long long *)smem_mb;
    unsigned long long *tk = pairs + npow2_pairs;
    int *scan = (int *)(tk + tiecap);
    int *lastp = scan + 256;
    const int t = blockIdx.y, b = blockIdx.x, nb = gridDim.x;
    const int tid = threadIdx.x;
    const int query_count = pos[t] + 1;
    const int cg = row_cg(pos, t, ratio, max_groups);
    const int k_sel = min(group_budget, cg);
    SelHdr *S = sel_row(state, t, stride);
    const float *srow = scores + (size_t)t * max_groups;
    int *orow = out_idx + (size_t)t * idx_width;
    if (k_sel <= 0) {
        if (b == 0) write_row_nosel(orow, cg, query_count, ratio, budget, idx_width, tid, 256);
        return;
    }
    const unsigned v = S->v;
    const int above = S->above;
    const int need = k_sel - above;
    unsigned long long *gpairs = sel_pairs(S);
    int *gties = sel_ties(S, npow2_pairs);
    const int per = (cg + nb - 1) / nb;
    const int g0 = b * per, g1 = min(cg, g0 + per);
    for (int g = g0 + tid; g < g1; g += 256) {
        const unsigned key = fkey(srow[g]);
        if (key > v) {
            const int q = atomicAdd(&S->cnt_gt, 1);
            gpairs[q] = ((unsigned long long)(~key) << 32) | (unsigned)g;
        } else if (key == v) {
            const int q = atomicAdd(&S->cnt_tie, 1);
            if (q < tiecap) gties[q] = g;
        }
    }
    __threadfence(); // release: this block's pairs / ties are visible before its ticket
    __syncthreads();
    if (tid == 0) {
        const bool l = (atomicAdd(&S->ticket[3], 1) == nb - 1);
        if (l) __threadfence(); // acquire, carried to the block's other threads by the barrier
        *lastp = l;
    }
    __syncthreads();
    if (!*lastp) return;
    const int n_eq = __ldcg(&S->cnt_tie);
    const int chunk = (cg + 7) / 8;
    for (int i = tid; i < above; i += 256) pairs[i] = __ldcg(gpairs + i);
    if (n_eq == need) {
        for (int i = tid; i < n_eq; i += 256)
            pairs[above + i] = ((unsigned long long)(~v) << 32) | (unsigned)__ldcg(gties + i);
    } else if (n_eq <= tiecap) {
        int np = 1;
        while (np < n_eq) np <<= 1;
        for (int i = tid; i < np; i += 256)
            tk[i] = (i < n_eq) ? canon_key(__ldcg(gties + i), chunk) : 0xffffffffffffffffull;
        __syncthreads();
        bitonic_sort_ull(tk, np, tid, 256);
        for (int i = tid; i < need; i += 256) {
            const int j = NEG ? (n_eq - 1 - i) : i;
            pairs[above + i] = ((unsigned long long)(~v) << 32) | (unsigned)canon_g(tk[j], chunk);
        }
    } else {
        __syncthreads();
        legacy_tie_scan(srow, cg, v, above, need, pairs, scan, tid);
    }
    __syncthreads();
    finish_row(pairs, k_sel, cg, query_count, ratio, budget, idx_width, npow2_pairs, orow, tid, 256);
}

static size_t mb_collect_smem(int npow2_pairs) {
    return (size_t)npow2_pairs * 8 + (size_t)qsa_tiecap(npow2_pairs) * 8 + (256 + 4) * sizeof(int);
}

template <typename K>
static cudaError_t set_dyn_smem(K kernel, size_t bytes, size_t &cur) {
    if (bytes <= 48 * 1024 || bytes <= cur) return cudaSuccess;
    const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    if (e == cudaSuccess) cur = bytes;
    return e;
}

cudaError_t qsa_mb_select_launch(const int *slot, const int *pos, const float *scores,
                                 int *out_idx, void *state, int T, const QsaSelShape &sh,
                                 cudaStream_t st, bool neg_ctl) {
    (void)slot;
    if (T < 1 || T > QSA_MB_MAX_T || sh.npow2_pairs > QSA_MAX_NPOW2) return cudaErrorInvalidValue;
    int nb = (sh.max_groups + QSA_MB_SLICE - 1) / QSA_MB_SLICE;
    if (nb > QSA_MB_MAX_NB) nb = QSA_MB_MAX_NB;
    const int cap = 256 / T; // 256 blocks per pass already fill the 48 SMs several times
    if (nb > cap) nb = cap;
    if (nb < 1) nb = 1;
    const size_t stride = qsa_selrow_bytes(sh.npow2_pairs);
    cudaError_t e;
    e = launch_pdl(k_qsa_mb_init, dim3(T), dim3(256), 0, st, state, stride);
    if (e != cudaSuccess) return e;
    for (int pass = 0; pass < 3; ++pass) {
        e = launch_pdl(k_qsa_mb_hist, dim3(nb, T), dim3(256), 0, st, pos, scores, state, stride,
                       sh.ratio, sh.group_budget, sh.max_groups, pass);
        if (e != cudaSuccess) return e;
    }
    const size_t smem = mb_collect_smem(sh.npow2_pairs);
    static size_t cur_a = 0, cur_b = 0;
    if (neg_ctl) {
        e = set_dyn_smem(k_qsa_mb_collect<true>, smem, cur_a);
        if (e != cudaSuccess) return e;
        return launch_pdl(k_qsa_mb_collect<true>, dim3(nb, T), dim3(256), smem, st, pos, scores,
                          state, stride, out_idx, sh.ratio, sh.budget, sh.group_budget,
                          sh.max_groups, sh.idx_width, sh.npow2_pairs);
    }
    e = set_dyn_smem(k_qsa_mb_collect<false>, smem, cur_b);
    if (e != cudaSuccess) return e;
    return launch_pdl(k_qsa_mb_collect<false>, dim3(nb, T), dim3(256), smem, st, pos, scores, state,
                      stride, out_idx, sh.ratio, sh.budget, sh.group_budget, sh.max_groups,
                      sh.idx_width, sh.npow2_pairs);
}

// ============================================================================
// tile-max select
// ============================================================================

// the k-th largest of N keys, by three radix passes over `acc(e, valid, key)`.
// Every thread of the block calls this.  Leaves v and the number of keys > v.
template <typename Acc>
__device__ void radix_kth(Acc acc, int N, int k_sel, int *hist, int *sw, int *scan, unsigned &v_out,
                          int &above_out) {
    const int tid = threadIdx.x, nthreads = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, nwarps = nthreads >> 5;
    unsigned v = 0u, vmask = 0u;
    int above = 0;
    for (int pass = 0; pass < QSA_HIST_PASSES; ++pass) {
        const int sh = (pass == 0) ? 21 : (pass == 1) ? 10 : 0;
        const int nb = (pass == 2) ? 10 : QSA_HIST_BITS;
        const unsigned bm = (1u << nb) - 1u;
        const int bins = 1 << nb;
        for (int b = tid; b < bins; b += nthreads) hist[b] = 0;
        __syncthreads();
        // warp-uniform trip count: every lane reaches the match with a full mask
        for (int base = warp * 32; base < N; base += nthreads) {
            const int e = base + lane;
            bool valid = false;
            unsigned key = 0u;
            if (e < N) acc(e, valid, key);
            const bool in = valid && ((key & vmask) == v);
            const unsigned bin = in ? ((key >> sh) & bm) : 0xffffffffu;
            const unsigned m = __match_any_sync(0xffffffffu, bin);
            if (in && lane == (__ffs(m) - 1)) atomicAdd(&hist[bin], __popc(m));
        }
        __syncthreads();
        const int per = bins / nthreads;
        int loc = 0;
        for (int i = 0; i < per; ++i) loc += hist[tid * per + i];
        const int total = block_sum_int(loc, sw, nwarps, tid, lane, warp);
        const int base = block_excl_scan(loc, scan, tid, nthreads);
        const int limit = total - (k_sel - above);
        int my_found = -1, my_add = 0;
        int pref = base;
        for (int i = 0; i < per; ++i) {
            const int b = tid * per + i;
            const int h = hist[b];
            if (pref <= limit && pref + h > limit) {
                my_found = b;
                my_add = total - pref - h;
            }
            pref += h;
        }
        const int found = block_max_int(my_found, sw, nwarps, tid, lane, warp);
        above += block_sum_int(my_add, sw, nwarps, tid, lane, warp);
        v |= ((unsigned)found) << sh;
        vmask |= bm << sh;
        __syncthreads();
    }
    v_out = v;
    above_out = above;
}

// smem: pairs[npow2] | tk[tiecap] aliased with hist[2048] | sw[32] | scan[256] | cnt[4] | surv[SURV_CAP]
// (hist is dead once the survivors' radix select ends; tk is first written after it, and the
// fallback legacy_row never touches tk)
__host__ __device__ static inline size_t tm_alias_bytes(int npow2_pairs) {
    const size_t a = (size_t)qsa_tiecap(npow2_pairs) * 8, b = (size_t)QSA_HIST_BINS * sizeof(int);
    return a > b ? a : b;
}
static size_t tm_smem(int npow2_pairs) {
    return (size_t)npow2_pairs * 8 + tm_alias_bytes(npow2_pairs) +
           (size_t)(32 + 256 + 4 + QSA_TM_SURV_CAP) * sizeof(int);
}

__global__ __launch_bounds__(256) void k_qsa_select_tm(
    const int *__restrict__ slot, const int *__restrict__ pos, const float *__restrict__ scores,
    const unsigned *__restrict__ tmax, const int *__restrict__ only_if_flag, int ntile_max,
    int *__restrict__ out_idx, int ratio, int budget, int group_budget, int max_groups,
    int idx_width, int npow2_pairs) {
    if (only_if_flag && *only_if_flag == 0) return;
    pdl_trigger();
    pdl_wait_launder(slot, pos, scores, tmax, out_idx);
    extern __shared__ __align__(16) unsigned char smem_tm[];
    const int tiecap = qsa_tiecap(npow2_pairs);
    unsigned long long *pairs = (unsigned long long *)smem_tm;
    unsigned long long *tk = pairs + npow2_pairs;
    int *hist = (int *)tk; // aliases tk: see tm_smem
    int *sw = (int *)((unsigned char *)tk + tm_alias_bytes(npow2_pairs));
    int *scan = sw + 32;
    int *cnt = scan + 256; // [0] keys > v, [1] survivors, [2] ties
    int *surv = cnt + 4;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int query_count = pos[t] + 1;
    const int cg = row_cg(pos, t, ratio, max_groups);
    const int k_sel = min(group_budget, cg);
    const float *srow = scores + (size_t)t * max_groups;
    int *orow = out_idx + (size_t)t * idx_width;
    if (k_sel <= 0) {
        write_row_nosel(orow, cg, query_count, ratio, budget, idx_width, tid, 256);
        return;
    }
    const int ntiles = (cg + QSA_TM_TILE - 1) / QSA_TM_TILE;
    if (ntiles <= k_sel) { // nothing to prune
        legacy_row(srow, cg, query_count, ratio, budget, group_budget, idx_width, npow2_pairs, orow,
                   pairs, sw, scan, cnt, hist);
        return;
    }
    const unsigned *trow = tmax + (size_t)t * ntile_max;
    // 1. U = the k_sel-th largest tile maximum
    unsigned U;
    int dummy;
    radix_kth([&](int e, bool &valid, unsigned &key) { valid = true; key = trow[e]; }, ntiles,
              k_sel, hist, sw, scan, U, dummy);
    // 2. the tiles that can hold a selected group or a tie
    if (tid == 0) cnt[1] = 0;
    __syncthreads();
    for (int m = tid; m < ntiles; m += 256) {
        if (trow[m] >= U) {
            const int q = atomicAdd(&cnt[1], 1);
            if (q < QSA_TM_SURV_CAP) surv[q] = m;
        }
    }
    __syncthreads();
    const int nsurv = cnt[1];
    __syncthreads();
    if (nsurv > QSA_TM_SURV_CAP) { // ties at U (typically U == 0): as slow as the legacy kernel
        legacy_row(srow, cg, query_count, ratio, budget, group_budget, idx_width, npow2_pairs, orow,
                   pairs, sw, scan, cnt, hist);
        return;
    }
    // 3. the threshold over the survivors' groups
    const int nel = nsurv * QSA_TM_TILE;
    unsigned v;
    int above;
    radix_kth(
        [&](int e, bool &valid, unsigned &key) {
            const int g = surv[e >> 3] * QSA_TM_TILE + (e & 7);
            valid = g < cg;
            key = valid ? fkey(srow[g]) : 0u;
        },
        nel, k_sel, hist, sw, scan, v, above);
    const int need = k_sel - above;
    // 4. keys above v and the ties at v (as canonical ranks)
    const int chunk = (cg + 7) / 8;
    if (tid == 0) { cnt[0] = 0; cnt[2] = 0; }
    __syncthreads();
    for (int e = tid; e < nel; e += 256) {
        const int g = surv[e >> 3] * QSA_TM_TILE + (e & 7);
        if (g < cg) {
            const unsigned key = fkey(srow[g]);
            if (key > v) {
                const int q = atomicAdd(&cnt[0], 1);
                pairs[q] = ((unsigned long long)(~key) << 32) | (unsigned)g;
            } else if (key == v) {
                const int q = atomicAdd(&cnt[2], 1);
                if (q < tiecap) tk[q] = canon_key(g, chunk);
            }
        }
    }
    __syncthreads();
    const int n_eq = cnt[2];
    if (n_eq == need) {
        for (int i = tid; i < n_eq; i += 256)
            pairs[above + i] = ((unsigned long long)(~v) << 32) | (unsigned)canon_g(tk[i], chunk);
    } else if (n_eq <= tiecap) {
        int np = 1;
        while (np < n_eq) np <<= 1;
        for (int i = n_eq + tid; i < np; i += 256) tk[i] = 0xffffffffffffffffull;
        __syncthreads();
        bitonic_sort_ull(tk, np, tid, 256);
        for (int i = tid; i < need; i += 256)
            pairs[above + i] = ((unsigned long long)(~v) << 32) | (unsigned)canon_g(tk[i], chunk);
    } else {
        legacy_tie_scan(srow, cg, v, above, need, pairs, scan, tid);
    }
    __syncthreads();
    finish_row(pairs, k_sel, cg, query_count, ratio, budget, idx_width, npow2_pairs, orow, tid, 256);
}

cudaError_t qsa_tm_select_launch(const int *slot, const int *pos, const float *scores,
                                 const unsigned *tmax, int ntile_max, int *out_idx, int T,
                                 const QsaSelShape &sh, cudaStream_t st,
                                 const int *only_if_flag) {
    if (T < 1 || sh.npow2_pairs > QSA_MAX_NPOW2) return cudaErrorInvalidValue;
    const size_t smem = tm_smem(sh.npow2_pairs);
    static size_t cur = 0;
    cudaError_t e = set_dyn_smem(k_qsa_select_tm, smem, cur);
    if (e != cudaSuccess) return e;
    return launch_pdl(k_qsa_select_tm, dim3(T), dim3(256), smem, st, slot, pos, scores, tmax,
                      only_if_flag, ntile_max, out_idx, sh.ratio, sh.budget, sh.group_budget,
                      sh.max_groups, sh.idx_width, sh.npow2_pairs);
}

// ---- lossless tmax-only + union-MMA rescore helpers ----

__global__ __launch_bounds__(256) void k_qsa_tm_surv(
    const int *__restrict__ pos, const unsigned *__restrict__ tmax, int ntile_max,
    int *__restrict__ surv_tiles, int *__restrict__ surv_cnt, int *__restrict__ overflow_flag,
    int ratio, int group_budget, int max_groups) {
    extern __shared__ __align__(16) unsigned char smem_s[];
    int *hist = (int *)smem_s;
    int *sw = hist + QSA_HIST_BINS;
    int *scan = sw + 32;
    int *cnt = scan + 256;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int cg = row_cg(pos, t, ratio, max_groups);
    const int k_sel = min(group_budget, cg);
    const int ntiles = (cg + QSA_TM_TILE - 1) / QSA_TM_TILE;
    if (k_sel <= 0 || ntiles <= k_sel) {
        if (tid == 0) {
            surv_cnt[t] = 0;
            atomicExch(overflow_flag, 1);
        }
        return;
    }
    const unsigned *trow = tmax + (size_t)t * ntile_max;
    unsigned U;
    int dummy;
    radix_kth([&](int e, bool &valid, unsigned &key) { valid = true; key = trow[e]; }, ntiles,
              k_sel, hist, sw, scan, U, dummy);
    if (tid == 0) cnt[0] = 0;
    __syncthreads();
    int *dst = surv_tiles + (size_t)t * QSA_TM_SURV_CAP;
    for (int m = tid; m < ntiles; m += 256) {
        if (trow[m] >= U) {
            const int q = atomicAdd(&cnt[0], 1);
            if (q < QSA_TM_SURV_CAP) dst[q] = m;
        }
    }
    __syncthreads();
    if (tid == 0) {
        const int nsurv = cnt[0];
        if (nsurv > QSA_TM_SURV_CAP) {
            surv_cnt[t] = 0;
            atomicExch(overflow_flag, 1);
        } else {
            surv_cnt[t] = nsurv;
        }
    }
}

__global__ __launch_bounds__(512) void k_qsa_tm_build_union(
    const int *__restrict__ slot, const int *__restrict__ surv_tiles_in,
    const int *__restrict__ surv_cnt_in, int *__restrict__ surv_tiles_out,
    int *__restrict__ surv_cnt_out, int *__restrict__ union_tiles,
    unsigned long long *__restrict__ union_masks, int *__restrict__ union_cnt,
    int *__restrict__ union_slot, int *__restrict__ overflow_flag, int T, int ntile_max,
    int qblock_rows) {
    if (*overflow_flag != 0) return;
    __shared__ int s_cnt;
    __shared__ int s_mixed;
    const int qb = blockIdx.x;
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const int r0 = qb * qblock_rows;
    const int nr = min(qblock_rows, T - r0);
    if (nr <= 0) return;
    const int s0 = slot[r0];
    if (tid == 0) {
        s_cnt = 0;
        s_mixed = 0;
    }
    __syncthreads();
    if (tid < nr && slot[r0 + tid] != s0) atomicExch(&s_mixed, 1);
    __syncthreads();
    if (s_mixed != 0) {
        if (tid == 0) atomicExch(overflow_flag, 1);
        return;
    }
    unsigned long long *umasks = union_masks + (size_t)qb * ntile_max;
    int *utiles = union_tiles + (size_t)qb * ntile_max;
    for (int i = tid; i < ntile_max; i += nth) umasks[i] = 0ull;
    __syncthreads();

    // Copy surv_tiles / surv_cnt out of scores into tmax and accumulate row masks.
    if (tid < nr) surv_cnt_out[r0 + tid] = surv_cnt_in[r0 + tid];
    for (int r = 0; r < nr; ++r) {
        const int nsurv = surv_cnt_in[r0 + r];
        const int *src = surv_tiles_in + (size_t)(r0 + r) * QSA_TM_SURV_CAP;
        int *dst = surv_tiles_out + (size_t)(r0 + r) * QSA_TM_SURV_CAP;
        const unsigned long long bit = 1ull << r;
        for (int e = tid; e < nsurv; e += nth) {
            const int m = src[e];
            dst[e] = m;
            atomicOr(&umasks[m], bit);
        }
    }
    __syncthreads();

    const int lane = tid & 31;
    for (int base = 0; base < ntile_max; base += nth) {
        const int m = base + tid;
        const bool nz = (m < ntile_max) && (umasks[m] != 0ull);
        const unsigned bm = __ballot_sync(0xffffffffu, nz);
        if (bm) {
            int wbase = 0;
            if (lane == 0) wbase = atomicAdd(&s_cnt, __popc(bm));
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (nz) {
                const int off = __popc(bm & ((1u << lane) - 1u));
                utiles[wbase + off] = m;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        union_cnt[qb] = s_cnt;
        union_slot[qb] = s0;
    }
}

__global__ __launch_bounds__(256) void k_qsa_select_from_surv(
    const int *__restrict__ slot, const int *__restrict__ pos, const float *__restrict__ scores,
    const int *__restrict__ surv_tiles, const int *__restrict__ surv_cnt,
    int *__restrict__ overflow_flag, int *__restrict__ out_idx, int ratio, int budget,
    int group_budget, int max_groups, int idx_width, int npow2_pairs) {
    if (*overflow_flag != 0) return;
    extern __shared__ __align__(16) unsigned char smem_tm[];
    const int tiecap = qsa_tiecap(npow2_pairs);
    unsigned long long *pairs = (unsigned long long *)smem_tm;
    unsigned long long *tk = pairs + npow2_pairs;
    int *hist = (int *)tk;
    int *sw = (int *)((unsigned char *)tk + tm_alias_bytes(npow2_pairs));
    int *scan = sw + 32;
    int *cnt = scan + 256;
    int *surv = cnt + 4;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int query_count = pos[t] + 1;
    const int cg = row_cg(pos, t, ratio, max_groups);
    const int k_sel = min(group_budget, cg);
    const float *srow = scores + (size_t)t * max_groups;
    int *orow = out_idx + (size_t)t * idx_width;
    const int nsurv = surv_cnt[t];
    const int *ssrc = surv_tiles + (size_t)t * QSA_TM_SURV_CAP;
    for (int i = tid; i < nsurv; i += 256) surv[i] = ssrc[i];
    __syncthreads();

    const int nel = nsurv * QSA_TM_TILE;
    unsigned v;
    int above;
    radix_kth(
        [&](int e, bool &valid, unsigned &key) {
            const int g = surv[e >> 3] * QSA_TM_TILE + (e & 7);
            valid = g < cg;
            key = valid ? fkey(srow[g]) : 0u;
        },
        nel, k_sel, hist, sw, scan, v, above);
    const int need = k_sel - above;
    const int chunk = (cg + 7) / 8;
    if (tid == 0) { cnt[0] = 0; cnt[2] = 0; }
    __syncthreads();
    for (int e = tid; e < nel; e += 256) {
        const int g = surv[e >> 3] * QSA_TM_TILE + (e & 7);
        if (g < cg) {
            const unsigned key = fkey(srow[g]);
            if (key > v) {
                const int q = atomicAdd(&cnt[0], 1);
                pairs[q] = ((unsigned long long)(~key) << 32) | (unsigned)g;
            } else if (key == v) {
                const int q = atomicAdd(&cnt[2], 1);
                if (q < tiecap) tk[q] = canon_key(g, chunk);
            }
        }
    }
    __syncthreads();
    const int n_eq = cnt[2];
    if (n_eq == need) {
        for (int i = tid; i < n_eq; i += 256)
            pairs[above + i] = ((unsigned long long)(~v) << 32) | (unsigned)canon_g(tk[i], chunk);
    } else if (n_eq <= tiecap) {
        int np = 1;
        while (np < n_eq) np <<= 1;
        for (int i = n_eq + tid; i < np; i += 256) tk[i] = 0xffffffffffffffffull;
        __syncthreads();
        bitonic_sort_ull(tk, np, tid, 256);
        for (int i = tid; i < need; i += 256)
            pairs[above + i] = ((unsigned long long)(~v) << 32) | (unsigned)canon_g(tk[i], chunk);
    } else {
        if (tid == 0) atomicExch(overflow_flag, 1);
        return;
    }
    __syncthreads();
    finish_row(pairs, k_sel, cg, query_count, ratio, budget, idx_width, npow2_pairs, orow, tid, 256);
}

cudaError_t qsa_tm_surv_launch(const int *pos, const unsigned *tmax, int ntile_max,
                               int *surv_tiles, int *surv_cnt, int *overflow_flag, int T,
                               const QsaSelShape &sh, cudaStream_t st) {
    if (T < 1) return cudaErrorInvalidValue;
    const size_t smem = (size_t)(QSA_HIST_BINS + 32 + 256 + 4) * sizeof(int);
    k_qsa_tm_surv<<<dim3(T), dim3(256), smem, st>>>(pos, tmax, ntile_max, surv_tiles, surv_cnt,
                                                    overflow_flag, sh.ratio, sh.group_budget,
                                                    sh.max_groups);
    return cudaGetLastError();
}

cudaError_t qsa_tm_build_union_launch(const int *slot, const int *surv_tiles_in,
                                      const int *surv_cnt_in, int *surv_tiles_out,
                                      int *surv_cnt_out, int *union_tiles,
                                      unsigned long long *union_masks, int *union_cnt,
                                      int *union_slot, int *overflow_flag, int T, int ntile_max,
                                      int qblock_rows, cudaStream_t st) {
    if (T < 1 || ntile_max < 1) return cudaErrorInvalidValue;
    const int nq = (T + qblock_rows - 1) / qblock_rows;
    k_qsa_tm_build_union<<<dim3(nq), dim3(512), 0, st>>>(
        slot, surv_tiles_in, surv_cnt_in, surv_tiles_out, surv_cnt_out, union_tiles, union_masks,
        union_cnt, union_slot, overflow_flag, T, ntile_max, qblock_rows);
    return cudaGetLastError();
}

cudaError_t qsa_tm_select_from_surv_launch(const int *slot, const int *pos, const float *scores,
                                           const int *surv_tiles, const int *surv_cnt,
                                           int *overflow_flag, int *out_idx, int T,
                                           const QsaSelShape &sh, cudaStream_t st) {
    if (T < 1 || sh.npow2_pairs > QSA_MAX_NPOW2) return cudaErrorInvalidValue;
    const size_t smem = tm_smem(sh.npow2_pairs);
    static size_t cur = 0;
    cudaError_t e = set_dyn_smem(k_qsa_select_from_surv, smem, cur);
    if (e != cudaSuccess) return e;
    k_qsa_select_from_surv<<<dim3(T), dim3(256), smem, st>>>(
        slot, pos, scores, surv_tiles, surv_cnt, overflow_flag, out_idx, sh.ratio, sh.budget,
        sh.group_budget, sh.max_groups, sh.idx_width, sh.npow2_pairs);
    return cudaGetLastError();
}

// the 8-group maxima of a finished score matrix (what the scorer writes)
__global__ void k_qsa_tmax_from_scores(const int *__restrict__ pos, const float *__restrict__ scores,
                                       unsigned *__restrict__ tmax, int ntile_max, int ratio,
                                       int max_groups) {
    pdl_trigger();
    pdl_wait_launder(pos, scores, tmax);
    const int t = blockIdx.x;
    const int cg = row_cg(pos, t, ratio, max_groups);
    const float *srow = scores + (size_t)t * max_groups;
    for (int m = threadIdx.x; m * QSA_TM_TILE < cg; m += blockDim.x) {
        unsigned mx = 0u;
        for (int g = m * QSA_TM_TILE; g < min(cg, (m + 1) * QSA_TM_TILE); ++g) mx = max(mx, fkey(srow[g]));
        tmax[(size_t)t * ntile_max + m] = mx;
    }
}

cudaError_t qsa_tmax_from_scores_launch(const int *pos, const float *scores, unsigned *tmax,
                                        int ntile_max, int T, const QsaSelShape &sh,
                                        cudaStream_t st) {
    return launch_pdl(k_qsa_tmax_from_scores, dim3(T), dim3(256), 0, st, pos, scores, tmax,
                      ntile_max, sh.ratio, sh.max_groups);
}

// ============================================================================
// FFI test entry: run one select over a finished score matrix
// ============================================================================

static bool select_shape(int T, int max_groups, int budget, int ratio, QsaSelShape &sh) {
    if (T < 1 || max_groups < 1 || budget < ratio || ratio < 1) return false;
    sh.ratio = ratio;
    sh.budget = budget;
    sh.group_budget = budget / ratio;
    sh.max_groups = max_groups;
    sh.idx_width = budget + ratio - 1;
    sh.npow2_pairs = npow2(sh.group_budget > 0 ? sh.group_budget : 1);
    return sh.npow2_pairs <= QSA_MAX_NPOW2;
}

extern "C" int ty_qsa_select_rows_workspace(int T, int max_groups, int budget, int compress_ratio,
                                            size_t *bytes) {
    QsaSelShape sh;
    if (!bytes || !select_shape(T, max_groups, budget, compress_ratio, sh)) return -1;
    const int ntile_max = (max_groups + QSA_TM_TILE - 1) / QSA_TM_TILE;
    *bytes = al256((size_t)QSA_MB_MAX_T * qsa_selrow_bytes(QSA_MAX_NPOW2)) +
             al256((size_t)T * ntile_max * sizeof(unsigned));
    return 0;
}

extern "C" int ty_qsa_select_rows(const float *scores, const int *pos, int *out_idx, void *ws,
                                  size_t ws_bytes, int T, int max_groups, int budget,
                                  int compress_ratio, int mode, void *stream) {
    QsaSelShape sh;
    if (!select_shape(T, max_groups, budget, compress_ratio, sh)) return -1;
    size_t need = 0;
    if (ty_qsa_select_rows_workspace(T, max_groups, budget, compress_ratio, &need) != 0) return -1;
    if (ws_bytes < need) return -1;
    cudaStream_t st = (cudaStream_t)stream;
    char *state = (char *)ws;
    unsigned *tmax = (unsigned *)(state + al256((size_t)QSA_MB_MAX_T * qsa_selrow_bytes(QSA_MAX_NPOW2)));
    const int ntile_max = (max_groups + QSA_TM_TILE - 1) / QSA_TM_TILE;
    float *sc = const_cast<float *>(scores);
    cudaError_t e = cudaSuccess;
    switch (mode) {
    case 0:
        e = qsa_select_legacy_launch(pos, pos, sc, out_idx, T, sh, st);
        break;
    case 1:
    case -1: // the negative control: the tie choice reversed
        // the multi-block state holds QSA_MB_MAX_T rows: run longer matrices in row groups
        for (int t0 = 0; t0 < T && e == cudaSuccess; t0 += QSA_MB_MAX_T) {
            const int rb = std::min(QSA_MB_MAX_T, T - t0);
            e = qsa_mb_select_launch(pos + t0, pos + t0, sc + (size_t)t0 * max_groups,
                                     out_idx + (size_t)t0 * sh.idx_width, state, rb, sh, st, mode < 0);
        }
        break;
    case 2:
        e = qsa_tmax_from_scores_launch(pos, sc, tmax, ntile_max, T, sh, st);
        if (e == cudaSuccess)
            e = qsa_tm_select_launch(pos, pos, sc, tmax, ntile_max, out_idx, T, sh, st);
        break;
    default:
        return -1;
    }
    return (int)e;
}

// ============================================================================
// TENYAK_CHECK=qsa-exactcheck: compare the production selection with the legacy one
// ============================================================================

void qsa_exactcheck_report(const QsaExactArgs &a) {
    const size_t ni = (size_t)a.T * a.idx_width;
    std::vector<int> ia(ni), ib(ni);
    if (cudaMemcpy(ia.data(), a.ref_idx, ni * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(ib.data(), a.out_idx, ni * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        fprintf(stderr, "[tenyak] qsa exactcheck call=%d: device-to-host copy failed (DIFFER)\n", a.call);
        return;
    }
    long long diff_rows = 0;
    int first_row = -1, first_e = -1;
    for (int t = 0; t < a.T; ++t) {
        const int *x = ia.data() + (size_t)t * a.idx_width, *y = ib.data() + (size_t)t * a.idx_width;
        if (memcmp(x, y, (size_t)a.idx_width * 4) != 0) {
            if (first_row < 0) {
                first_row = t;
                for (int e = 0; e < a.idx_width; ++e)
                    if (x[e] != y[e]) { first_e = e; break; }
            }
            ++diff_rows;
        }
    }
    // counters and the scorer comparison on a bounded sample of rows
    long long B = 0, K = 0, Z = 0, F = 0, rows = 0, sc_bad = 0, tm_bad = 0, sc_checked = 0;
    const auto copy_failed = [&]() {
        fprintf(stderr, "[tenyak] qsa exactcheck call=%d: device-to-host copy failed (DIFFER)\n", a.call);
    };
    const long long max_work = 1ll << 27;
    long long nsample = std::max<long long>(1, std::min<long long>(a.T, max_work / a.max_groups));
    nsample = std::min<long long>(nsample, 2048);
    std::vector<float> ref((size_t)a.max_groups), got((size_t)a.max_groups);
    std::vector<unsigned> tgot((size_t)a.ntile_max), keys, tmx;
    // a stride sample over all rows, plus up to 16 rows spread over the last batch (the stride can
    // step over a short last batch, which would leave its scores unchecked)
    std::vector<int> sample;
    for (long long s = 0; s < nsample; ++s) sample.push_back((int)(s * a.T / nsample));
    for (int j = 0; j < std::min(16, a.rows_last); ++j)
        sample.push_back(a.t0_last + (int)((long long)j * a.rows_last / std::min(16, a.rows_last)));
    for (const int t : sample) {
        const int cg = std::min((a.pos_host[t] + 1) / a.ratio, a.max_groups);
        const int k_sel = std::min(a.group_budget, cg);
        if (cg <= 0) continue;
        ++rows;
        if (cudaMemcpy(ref.data(), a.ref_scores + (size_t)t * a.max_groups, (size_t)cg * 4,
                       cudaMemcpyDeviceToHost) != cudaSuccess)
            return copy_failed();
        if (t >= a.t0_last && t < a.t0_last + a.rows_last) {
            if (cudaMemcpy(got.data(), a.scores_last + (size_t)(t - a.t0_last) * a.max_groups,
                           (size_t)cg * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
                return copy_failed();
            ++sc_checked;
            if (memcmp(ref.data(), got.data(), (size_t)cg * 4) != 0) ++sc_bad;
        }
        keys.resize(cg);
        for (int g = 0; g < cg; ++g) {
            unsigned u;
            memcpy(&u, &ref[g], 4);
            keys[g] = u & 0x7fffffffu;
        }
        const int ntiles = (cg + QSA_TM_TILE - 1) / QSA_TM_TILE;
        tmx.assign(ntiles, 0u);
        for (int g = 0; g < cg; ++g) tmx[g / QSA_TM_TILE] = std::max(tmx[g / QSA_TM_TILE], keys[g]);
        if (a.tmax_last && t >= a.t0_last && t < a.t0_last + a.rows_last) {
            if (cudaMemcpy(tgot.data(), a.tmax_last + (size_t)(t - a.t0_last) * a.ntile_max,
                           (size_t)ntiles * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
                return copy_failed();
            if (memcmp(tgot.data(), tmx.data(), (size_t)ntiles * 4) != 0) ++tm_bad;
        }
        if (cg > a.group_budget) ++B;
        if (k_sel > 0) {
            std::vector<unsigned> tmp(keys);
            std::nth_element(tmp.begin(), tmp.begin() + (k_sel - 1), tmp.end(), std::greater<unsigned>());
            const unsigned v = tmp[k_sel - 1];
            long long gt = 0, eq = 0;
            for (unsigned k : keys) { gt += k > v; eq += k == v; }
            if (eq > k_sel - gt) ++K;
            if (v == 0) ++Z;
            if (ntiles > k_sel) {
                std::vector<unsigned> tt(tmx);
                std::nth_element(tt.begin(), tt.begin() + (k_sel - 1), tt.end(), std::greater<unsigned>());
                const unsigned U = tt[k_sel - 1];
                long long ns = 0;
                for (unsigned m : tmx) ns += m >= U;
                if (ns > QSA_TM_SURV_CAP) ++F;
            }
        }
    }
    char idxmsg[160];
    if (diff_rows == 0)
        snprintf(idxmsg, sizeof idxmsg, "out_idx IDENTICAL");
    else
        snprintf(idxmsg, sizeof idxmsg, "out_idx DIFFER: %lld rows (first row %d entry %d: ref %d got %d)",
                 diff_rows, first_row, first_e, ia[(size_t)first_row * a.idx_width + first_e],
                 ib[(size_t)first_row * a.idx_width + first_e]);
    fprintf(stderr,
            "[tenyak] qsa exactcheck call=%d T=%d max_groups=%d path=%s batches=%d: %s, last-batch scores %s%s "
            "(binding rows %lld, n_eq>need rows %lld, v==0 rows %lld, tilemax fallback rows %lld; %lld rows sampled)\n",
            a.call, a.T, a.max_groups, a.path, a.batches, idxmsg,
            sc_bad ? "DIFFER" : sc_checked ? "BIT-IDENTICAL" : "untested",
            a.tmax_last ? (tm_bad ? ", tile maxima DIFFER" : sc_checked ? ", tile maxima IDENTICAL" : ", tile maxima untested") : "", B, K, Z,
            F, rows);
}
