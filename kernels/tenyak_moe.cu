// tenyak MoE kernels: router + routed-expert grouped GEMMs.
//
// Model: Qwen/Qwen4-35B-A3B.  256 experts, top-8, hidden 2048,
// moe_intermediate 512, silu activation.
//
// Conventions (identical to kernels/tenyak_ops.cu and the rest of the project):
//   * tensors are row-major, activations/weights are __nv_bfloat16,
//   * a "linear layer" is stored like torch: W[out_features, in_features],
//     so the canonical GEMM is
//         C[m,n] = A[m,k] * W[n,k]^T
//     (accumulated in fp32),
//   * there is no batch dimension: rows are tokens T,
//   * entry points are `extern "C" int ty_moe_xxx(..., void* stream)`,
//     return 0 on success or a nonzero cudaError_t, launch on the given
//     stream and never synchronise.
//
// Pipeline implemented here
// -----------------------
//   ty_moe_route        softmax(fp32) -> top-k -> (optional) renormalise
//                       -> fp32 weights + bf16 weights + int32 indices.
//   ty_moe_sort_pairs   groups the T*K (token, expert) pairs by expert.
//   ty_moe_experts      routed expert GEMMs:
//                         gate,up = gate_up_proj[e] @ x[t]^T      (fused)
//                         h      = silu(gate) * up
//                         o      = down_proj[e] @ h
//                         out[t] = sum_k  w[t,k] * o
//
// Upstream (refdata/upstream/modeling_qwen4_moe.py, Qwen4MoeTextExperts.forward) loops
// over the experts that are hit, computes the same expression per expert and
// accumulates with index_add_.  Here the pairs are sorted by expert instead,
// so every expert's weights are streamed exactly once per call.
//
// Numerical notes (deviations from upstream are listed in the report):
//   * upstream rounds every intermediate to bf16 (linear outputs, silu, the
//     silu*up product) and accumulates the per-expert contributions into a
//     bf16 tensor with index_add_.  Here the GEMMs accumulate in fp32 (same
//     as upstream's cuBLAS calls) but the *sum over experts* is accumulated in
//     fp32 as well, in a fixed order (the token's experts in router order, in
//     k_moe_combine / the decode kernels), which is strictly more accurate
//     than upstream's bf16 accumulation and bitwise deterministic.  All intermediate bf16 roundings that upstream performs
//     are reproduced exactly (see k_moe_gemm_gate_up / k_moe_gemm_down).
//   * upstream's `silu(gate) * up` rounds silu(gate) to bf16 before the
//     multiply; so do we.

#include <cuda_runtime.h>
#define PDL_GROUP 8
#include "tenyak_pdl.cuh"
#include <cuda_bf16.h>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define TY_CHECK(expr)                                                       \
    do {                                                                     \
        cudaError_t _e = (expr);                                             \
        if (_e != cudaSuccess) {                                             \
            fprintf(stderr, "[tenyak] CUDA error %s at %s:%d: %s\n",         \
                    #expr, __FILE__, __LINE__, cudaGetErrorString(_e));      \
            return (int)_e;                                                  \
        }                                                                    \
    } while (0)

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float to_f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 to_b(float v) { return __float2bfloat16(v); }

// silu exactly as the upstream bf16 tensor op does it: the input is already
// bf16, the sigmoid is evaluated in fp32 and the result is rounded back to
// bf16 by the caller.
__device__ __forceinline__ float silu_f(float v) { return v / (1.f + expf(-v)); }

// --------------------------------------------------------------- tile config

// M-tile: number of (token,expert) pairs handled by one block.
// N-tile: output features per block.  K-tile: reduction chunk.
// The M-tile must be large enough that a single pass over an expert's
// weights is enough (64 pairs == 64 tokens for one expert at prefill), and
// the N-tile small enough to keep enough blocks in flight for the decode
// case (memory bound on the expert weights).
#define TY_BM 64
#define TY_BN 32
#define TY_BK 64
#define TY_PAD 8                       // smem row padding (avoids bank conflicts)
#define TY_NTHREADS 128
#define TY_WARPS (TY_NTHREADS / 32)
// Narrow tile for decode-sized calls: one live row per tile, so the padded mma
// work is what costs.  16 is the smallest height mma.m16n8k16 accepts.
#define TY_BM_NARROW 16
// BN must be 64 here: with 4 warps all in N, WN = BN/4 must be >= 16 so NI >= 2
// and the B fragment array is not zero-sized.  BN=32 gives WN=8, NI=1.
#define TY_BN_NARROW 64
// The narrow tile covers every decode-sized call that is too large for the
// fused `moe_decode` path (T <= 16) and too small for the pipelined 128-row
// kernel (T >= 256): at T=32..255 each expert holds well under one routed pair,
// so a 64-row tile is almost entirely padding.  Measured at B=32/64/128 on real
// text: 177.7 -> 191.1, 249.7 -> 252.1, 273.9 -> 326.6 tok/s.  The unpipelined
// narrow kernel wins because the padding it removes costs more than the
// pipelining it gives up.  `TENYAK_MOE_NARROW_MAX_T` A/Bs it.
#define TY_BM_NARROW_MAX_T 255

// Upper bound on the number of M-tiles: each expert contributes at most
// ceil(count/BM) tiles, so the total is <= P/BM + E.
static inline size_t ty_moe_max_tiles(size_t P, int E) {
    return (P + TY_BM - 1) / TY_BM + (size_t)E;
}

// ================================================================ router

// ------------------------------------------------------------------ helpers

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ unsigned long long warp_max64(unsigned long long v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        unsigned long long o = __shfl_xor_sync(0xffffffffu, v, off);
        v = o > v ? o : v;
    }
    return v;
}

// block reductions; `sh` needs 32 floats / 32 unsigned long longs.
// Every call leaves the block synchronised so the scratch can be reused.
__device__ __forceinline__ float block_max(float v, float *sh) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < nw) ? sh[lane] : -INFINITY;
        x = warp_max(x);
        if (lane == 0) sh[32] = x;
    }
    __syncthreads();
    float r = sh[32];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float block_sum(float v, float *sh) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < nw) ? sh[lane] : 0.f;
        x = warp_sum(x);
        if (lane == 0) sh[32] = x;
    }
    __syncthreads();
    float r = sh[32];
    __syncthreads();
    return r;
}

__device__ __forceinline__ unsigned long long block_max64(unsigned long long v,
                                                          unsigned long long *sh) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    v = warp_max64(v);
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        unsigned long long x = (lane < nw) ? sh[lane] : 0ull;
        x = warp_max64(x);
        if (lane == 0) sh[32] = x;
    }
    __syncthreads();
    unsigned long long r = sh[32];
    __syncthreads();
    return r;
}

// -------------------------------------------------------------- route kernel

// One block per token.
//
//   p_i   = softmax_fp32(logits_i)                      (E experts)
//   sel   = top-K of p, ties broken by the smaller expert index
//   v_k   = sel probability, divided by sum_k sel if norm_topk_prob
//   out   = (v_k, bf16(v_k), expert_id)
//
// The (value, index) pair is packed into one 64 bit key so that a plain
// integer max-reduction implements "largest value, smallest index on ties":
// the high 32 bits hold the IEEE-754 bit pattern of the (non-negative)
// probability, which is monotone in the value, and the low 32 bits hold
// ~index, so a larger key means a smaller index.
__global__ void k_moe_route(const bf16 *__restrict__ logits,
                             float *__restrict__ w_f32, bf16 *__restrict__ w_bf16,
                             int *__restrict__ idx_out, int E, int K,
                             int norm_topk_prob) {
    pdl_trigger();
    pdl_wait_launder(logits, w_f32, w_bf16, idx_out);
    extern __shared__ unsigned long long smem[];
    unsigned long long *mask = smem;                       // ceil(E/64) words
    float *sv = (float *)(mask + ((E + 63) / 64));         // K floats
    int *si = (int *)(sv + K);                             // K ints
    __shared__ float red_f[33];
    __shared__ unsigned long long red_u[33];

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const bf16 *lr = logits + (size_t)t * E;

    // max
    float mx = -INFINITY;
    for (int i = tid; i < E; i += nth) mx = fmaxf(mx, to_f(lr[i]));
    mx = block_max(mx, red_f);

    // sum of exp
    float s = 0.f;
    for (int i = tid; i < E; i += nth) s += expf(to_f(lr[i]) - mx);
    s = block_sum(s, red_f);

    // selected mask
    for (int i = tid; i < (E + 63) / 64; i += nth) mask[i] = 0ull;
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        unsigned long long best = 0ull;
        for (int i = tid; i < E; i += nth) {
            if (mask[i >> 6] & (1ull << (i & 63))) continue;
            float p = expf(to_f(lr[i]) - mx) / s;
            unsigned long long key =
                ((unsigned long long)__float_as_uint(p) << 32) |
                (unsigned long long)(unsigned)(~i);
            if (key > best) best = key;
        }
        best = block_max64(best, red_u);
        if (tid == 0) {
            int sel = ~(int)(unsigned)(best & 0xffffffffu);
            si[k] = sel;
            sv[k] = __uint_as_float((unsigned)(best >> 32));
            mask[sel >> 6] |= (1ull << (sel & 63));
        }
        __syncthreads();
    }

    // renormalise over the selected probabilities only
    float ssum = 0.f;
    for (int k = tid; k < K; k += nth) ssum += sv[k];
    ssum = block_sum(ssum, red_f);

    for (int k = tid; k < K; k += nth) {
        float v = sv[k];
        if (norm_topk_prob) v = v / ssum;
        w_f32[(size_t)t * K + k] = v;
        w_bf16[(size_t)t * K + k] = to_b(v);
        idx_out[(size_t)t * K + k] = si[k];
    }
}

extern "C" int ty_moe_route(const void *logits, float *weights, void *weights_bf16,
                             int *indices, int T, int E, int K, int norm_topk_prob,
                             void *stream) {
    if (T <= 0) return 0;
    if (E <= 0 || K <= 0 || K > E) return -1;
    int nth = 256;
    size_t smem = ((size_t)((E + 63) / 64)) * sizeof(unsigned long long) +
                  (size_t)K * (sizeof(float) + sizeof(int));
    launch_pdl(k_moe_route, dim3(T), dim3(nth), smem, (cudaStream_t)((cudaStream_t)stream), (const bf16 *)logits, weights, (bf16 *)weights_bf16, indices, E, K,
        norm_topk_prob ? 1 : 0);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ================================================================ host API
//
// extern "C" int ty_moe_route(
//     const void* logits,      // bf16  [T, E]   router logits
//     float* weights,          // fp32  [T, K]   routing weights (renormalised)
//     void*  weights_bf16,     // bf16  [T, K]   the same values rounded to bf16
//     int*   indices,          // int32 [T, K]   selected expert ids
//     int T, int E, int K, int norm_topk_prob, void* stream);
//
// extern "C" int ty_moe_sort_pairs(
//     const void* indices, const void* weights_bf16,
//     void* workspace, size_t workspace_bytes, int T, int E, int K, void* stream);
//
// extern "C" int ty_moe_experts(
//     const void* x, const void* weights_bf16, const int* indices,
//     const void* gate_up_proj, const void* down_proj, void* out,
//     void* workspace, size_t workspace_bytes,
//     int T, int E, int K, int H, int I, void* stream);
//
// extern "C" size_t ty_moe_workspace_bytes(int T, int E, int K, int H, int I);
//
// Requirements: H % 8 == 0 and I % 8 == 0 (the GEMM stages 16B chunks along
// the reduction dimension); E >= K >= 1.  Every entry point returns 0 on
// success or a nonzero error code (-1 for a bad argument, otherwise the
// cudaError_t of the failing call).
//
// Workspace contract: the workspace does NOT have to be zeroed.  Every region
// that a call reads is written by that call before it is read:
//   * the pair arrays and the expert/tile descriptors are rewritten by the
//     sort kernel, and the descriptors of the tiles that the call does not
//     use are cleared (the GEMM grids are sized for the upper bound
//     max_tiles, so stale descriptors from a previous call with a different
//     shape would otherwise be picked up),
//   * the h buffer is written for every pair by the gate/up GEMM,
//   * the y buffer is written for every pair by the down GEMM, and the
//     combine reads only the slots of real pairs.
// The workspace may therefore be reused across calls with different
// T/E/K/H/I.

// ============================================================== pair sorting

// The router produces T*K (token, expert) pairs.  The expert GEMMs want them
// grouped by expert so that each expert's weights are streamed once.  The
// pairs are stored as an array of length P = T*K where pair p corresponds to
// (token p/K, slot p%K).
//
// One block does the whole job (count -> prefix sum -> M-tile descriptors ->
// scatter) so that the host only pays for a single launch; E and P are small
// enough for that (P is at most a few tens of thousands).

// Exclusive prefix sum over data[0..E) with E <= blockDim.x (block-wide,
// two level warp scan).  `warp_scratch` needs one int per warp.
__device__ __forceinline__ void block_excl_scan(const int *in, int *out, int E,
                                               int *warp_scratch) {
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    int v = (tid < E) ? in[tid] : 0;
    int sum = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, sum, off);
        if (lane >= off) sum += n;
    }
    if (lane == 31) warp_scratch[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        int t = (lane < nw) ? warp_scratch[lane] : 0;
        int s = t;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, s, off);
            if (lane >= off) s += n;
        }
        if (lane < nw) warp_scratch[lane] = s - t;  // exclusive prefix of warps
    }
    __syncthreads();
    int base = warp_scratch[warp];
    if (tid < E) out[tid] = base + sum - v;
    // publish `out` and release warp_scratch for the next scan
    __syncthreads();
}

__global__ void k_moe_sort_all(const int *__restrict__ indices,
                                const bf16 *__restrict__ weights, int P, int K,
                                int E, int BM, int max_tiles,
                                int *__restrict__ pair_token,
                                bf16 *__restrict__ pair_weight,
                                int *__restrict__ count, int *__restrict__ off,
                                int *__restrict__ tile_expert,
                                int *__restrict__ tile_start,
                                int *__restrict__ tile_count,
                                int *__restrict__ pair_slot) {
    // shared: [0,E) counts, [E,2E) tiles per expert, [2E,3E) pair offsets,
    //         [3E,4E) tile offsets, then the warp scan scratch
    extern __shared__ int scnt[];
    int *scratch = scnt + 4 * E;
    int *s_cnt = scnt;          // [0,E)
    int *s_ntile = scnt + E;     // [E,2E)
    int *s_poff = scnt + 2 * E;  // [2E,3E)
    int *s_toff = scnt + 3 * E;  // [3E,4E)
    const int tid = threadIdx.x;
    const int nth = blockDim.x;

    for (int e = tid; e < E; e += nth) s_cnt[e] = 0;
    __syncthreads();

    // count
    for (int p = tid; p < P; p += nth) {
        int e = indices[p];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    // tiles per expert + the two exclusive prefix sums
    for (int e = tid; e < E; e += nth) {
        count[e] = s_cnt[e];
        s_ntile[e] = (s_cnt[e] + BM - 1) / BM;
    }
    __syncthreads();
    block_excl_scan(s_cnt, s_poff, E, scratch);    // pair offsets
    block_excl_scan(s_ntile, s_toff, E, scratch);  // tile offsets

    // M-tile descriptors (parallel: every expert writes its own tiles)
    for (int e = tid; e < E; e += nth) {
        int c = count[e];
        int tbase = s_toff[e];
        int ntiles = s_ntile[e];
        for (int j = 0; j < ntiles; ++j) {
            int t = j * BM;
            tile_expert[tbase + j] = e;
            tile_start[tbase + j] = s_poff[e] + t;
            tile_count[tbase + j] = min(BM, c - t);
        }
        off[e] = s_poff[e];
    }
    if (tid == 0) off[E] = s_poff[E - 1] + count[E - 1];   // total pairs

    // The GEMM grids are sized for max_tiles (an upper bound), so the
    // descriptors of the tiles that this call does not use must be cleared:
    // otherwise a previous call with a different shape leaves stale tiles
    // behind and those blocks would compute (and accumulate) garbage.
    int num_tiles = s_toff[E - 1] + s_ntile[E - 1];
    for (int t = num_tiles + tid; t < max_tiles; t += nth) {
        tile_expert[t] = 0;
        tile_start[t] = 0;
        tile_count[t] = 0;
    }
    __syncthreads();

    // scatter: the order inside an expert is unspecified (the sum over
    // experts is accumulated in fp32), the grouping is exact.
    for (int e = tid; e < E; e += nth) s_cnt[e] = 0;
    __syncthreads();
    for (int p = tid; p < P; p += nth) {
        int e = indices[p];
        if (e < 0 || e >= E) {
            if (pair_slot) pair_slot[p] = -1;
            continue;
        }
        int slot = off[e] + atomicAdd(&scnt[e], 1);
        pair_token[slot] = p / K;
        pair_weight[slot] = weights[p];
        if (pair_slot) pair_slot[p] = slot;
    }
}

// ============================================================== workspace

struct MoeWs {
    size_t pair_token;    // int32 [P]
    size_t pair_weight;   // bf16  [P]
    size_t expert_count;  // int32 [E]
    size_t expert_offset; // int32 [E+1]
    size_t tile_expert;   // int32 [max_tiles]
    size_t tile_start;    // int32 [max_tiles]
    size_t tile_count;    // int32 [max_tiles]
    size_t h;             // bf16  [P, I]
    size_t pair_slot;     // int32 [P]     sorted slot of original pair p
    size_t y;             // bf16  [P, H]  per-pair down output (pipelined path)
    size_t acc;           // fp32  [T, H]
};

static inline size_t ty_align256(size_t x) { return (x + 255) & ~(size_t)255; }

static inline void moe_ws_layout(MoeWs &w, size_t P, int E, size_t max_tiles,
                                 size_t T, size_t H, size_t I) {
    size_t o = 0;
    w.pair_token = o;    o += ty_align256(P * sizeof(int));
    w.pair_weight = o;   o += ty_align256(P * sizeof(bf16));
    w.expert_count = o;  o += ty_align256((size_t)E * sizeof(int));
    w.expert_offset = o; o += ty_align256((size_t)(E + 1) * sizeof(int));
    w.tile_expert = o;   o += ty_align256(max_tiles * sizeof(int));
    w.tile_start = o;    o += ty_align256(max_tiles * sizeof(int));
    w.tile_count = o;    o += ty_align256(max_tiles * sizeof(int));
    w.pair_slot = o;     o += ty_align256(P * sizeof(int));   // before the H/I-sized parts:
                                                              // the sorter lays out with H=I=0
    w.h = o;             o += ty_align256(P * I * sizeof(bf16));
    w.y = o;             o += ty_align256(P * H * sizeof(bf16));
    w.acc = o;           o += ty_align256(T * H * sizeof(float));
    o = ty_align256(o);
}

// Workspace needed by ty_moe_experts (and ty_moe_sort_pairs).
extern "C" size_t ty_moe_workspace_bytes(int T, int E, int K, int H, int I) {
    if (T <= 0 || E <= 0 || K <= 0) return 0;
    size_t P = (size_t)T * K;
    // Size for the *largest* tile count any dispatch can ask for, not just the
    // 64-row tile: a BM=16 call needs ceil(P/16)+E tiles, and for E=256, K=8,
    // T=129..255 that is more than ceil(P/64)+E by one 256-byte alignment slot
    // per tile array (768 B), which made an exactly-sized workspace fail.
    size_t narrow_tiles = (P + TY_BM_NARROW - 1) / TY_BM_NARROW + (size_t)E;
    size_t wide_tiles = ty_moe_max_tiles(P, E);
    size_t max_tiles = narrow_tiles > wide_tiles ? narrow_tiles : wide_tiles;
    MoeWs w;
    moe_ws_layout(w, P, E, max_tiles, (size_t)T, (size_t)H, (size_t)I);
    return w.acc + ty_align256((size_t)T * H * sizeof(float));
}

// ------------------------------------------------------------------ sorting

// Groups the T*K (token, expert) pairs by expert.
//
// Writes into `workspace` (see ty_moe_workspace_bytes for the size).  The
// workspace layout is (all sections 256B aligned):
//
//   off  size              content
//   0   P*4                int32 pair_token[p]    token of pair p
//   ..  P*2                bf16  pair_weight[p]   routing weight of pair p
//   ..  E*4                int32 expert_count[e]  pairs routed to expert e
//   ..  (E+1)*4            int32 expert_offset[e] prefix sum, [E] == P
//   ..  max_tiles*4        int32 tile_expert[t]
//   ..  max_tiles*4        int32 tile_start[t]
//   ..  max_tiles*4        int32 tile_count[t]
//   ..  P*I*2              bf16  h[p, :]          silu(gate)*up per pair
//   ..  T*H*4              fp32  acc[t, :]        expert sum (before the cast)
//
// with P = T*K and max_tiles = ceil(P/TY_BM) + E.
//
// tile t holds the pairs [tile_start[t], tile_start[t]+tile_count[t]) of
// expert tile_expert[t]; tiles are ordered by expert id and hold at most
// TY_BM pairs each.
extern "C" int ty_moe_sort_pairs(const void *indices, const void *weights_bf16,
                                 void *workspace, size_t workspace_bytes, int T,
                                 int E, int K, int BM, void *stream) {
    if (T <= 0) return 0;
    if (E <= 0 || K <= 0 || K > E) return -1;
    size_t P = (size_t)T * K;
    size_t max_tiles = (P + BM - 1) / BM + (size_t)E;
    MoeWs w;
    moe_ws_layout(w, P, E, max_tiles, (size_t)T, 0, 0);  // H/I irrelevant here
    if (workspace_bytes < w.pair_slot + P * sizeof(int)) return -1;

    char *ws = (char *)workspace;
    int *count = (int *)(ws + w.expert_count);
    int *off = (int *)(ws + w.expert_offset);
    int *te = (int *)(ws + w.tile_expert);
    int *ts = (int *)(ws + w.tile_start);
    int *tc = (int *)(ws + w.tile_count);
    int *pt = (int *)(ws + w.pair_token);
    bf16 *pw = (bf16 *)(ws + w.pair_weight);
    int *ps = (int *)(ws + w.pair_slot);

    cudaStream_t st = (cudaStream_t)stream;
    int nth = 256;
    k_moe_sort_all<<<1, nth, (size_t)(4 * E + (nth + 31) / 32) * sizeof(int), st>>>(
        (const int *)indices, (const bf16 *)weights_bf16, (int)P, K, E, BM,
        (int)max_tiles, pt, pw, count, off, te, ts, tc, ps);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ============================================================== tensor cores

__device__ __forceinline__ void mma_m16n8k16(float *d, const uint32_t *a,
                                              const uint32_t *b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t *r, const void *addr) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(addr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}

__device__ __forceinline__ void ldg16(const bf16 *p, uint32_t out[4]) {
    uint4 v = *reinterpret_cast<const uint4 *>(p);
    out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
}

__device__ __forceinline__ void sts16(bf16 *p, const uint32_t in[4]) {
    *reinterpret_cast<uint4 *>(p) = make_uint4(in[0], in[1], in[2], in[3]);
}

// ============================================================== grouped GEMM

// ---------------------------------------------------------------- gate_up
//
// out[p, n] = silu(gate_p[n]) * up_p[n]   with
//   gate_p = gate_up_proj[e] @ x[token_p]^T   (rows n of the gate half)
//   up_p   = gate_up_proj[e] @ x[token_p]^T   (rows I+n of the up half)
//
// The gate and the up halves are computed by the same block (they share the
// A tile) and combined in registers, which is where upstream's bf16 roundings
// are reproduced.
//
// Grid: (M-tiles, ceil(I/BN)), block: 128 threads (4 warps, 2x2).
template <int BM, int BN, int BK, int NTHREADS, int NWM, int NWN>
__global__ __launch_bounds__(NTHREADS) void k_moe_gemm_gate_up(
    const bf16 *__restrict__ x, const bf16 *__restrict__ Wg,
    const int *__restrict__ tile_expert, const int *__restrict__ tile_start,
    const int *__restrict__ tile_count, const int *__restrict__ pair_token,
    bf16 *__restrict__ hout, float *__restrict__ acc, size_t acc_n, int H, int I) {
    constexpr int PAD = TY_PAD;
    constexpr int LD = BK + PAD;
    constexpr int WM = BM / NWM, WN = BN / NWN;
    constexpr int MI = WM / 16, NI = WN / 8;      // mma tiles per warp
    constexpr int CH = BK / 8;                    // 16B chunks per row
    constexpr int TPR = NTHREADS / CH;            // rows copied per iteration
    constexpr int RA = BM / TPR, RB = BN / TPR;   // copy iterations
    constexpr int KSTEPS = BK / 16;

    __shared__ bf16 sA[2][BM][LD];
    __shared__ bf16 sB[2][2 * BN][LD];
    __shared__ int sTok[BM];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / NWN, wn = warp % NWN;
    const int tile = blockIdx.y;
    const int n0 = blockIdx.x * BN;

    // zero the fp32 accumulator used by the down GEMM (saves a separate
    // memset launch; GEMM1 always runs before GEMM2 on the stream)
    for (size_t i = (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * NTHREADS + tid;
         i < acc_n; i += (size_t)gridDim.x * gridDim.y * NTHREADS)
        acc[i] = 0.f;

    const int cnt = tile_count[tile];
    if (cnt <= 0) return;
    const int e = tile_expert[tile];
    const int p0 = tile_start[tile];

    for (int m = tid; m < BM; m += NTHREADS)
        sTok[m] = (m < cnt) ? pair_token[p0 + m] : -1;
    __syncthreads();

    const bf16 *Wbase = Wg + (size_t)e * (2 * I) * H;
    const int ridx = tid / CH;       // row inside the copy group
    const int rchunk = tid % CH;     // 16B chunk inside the row

    uint32_t ra[RA][4];
    uint32_t rb[RB][2][4];

    auto load_tile = [&](int kt) {
        const int k0 = kt * BK;
        const bool kok = (k0 + rchunk * 8 + 8) <= H;
        for (int i = 0; i < RA; ++i) {
            int row = i * TPR + ridx;
            int tok = sTok[row];
            if (tok >= 0 && kok) {
                ldg16(x + (size_t)tok * H + k0 + rchunk * 8, ra[i]);
            } else {
                ra[i][0] = ra[i][1] = ra[i][2] = ra[i][3] = 0u;
            }
        }
        for (int i = 0; i < RB; ++i) {
            int brow = i * TPR + ridx;
            int g = n0 + brow;
            bool ok = (g < I) && kok;
            const bf16 *pg = Wbase + (size_t)g * H + k0 + rchunk * 8;
            const bf16 *pu = pg + (size_t)I * H;
            if (ok) {
                ldg16(pg, rb[i][0]);
                ldg16(pu, rb[i][1]);
            } else {
                rb[i][0][0] = rb[i][0][1] = rb[i][0][2] = rb[i][0][3] = 0u;
                rb[i][1][0] = rb[i][1][1] = rb[i][1][2] = rb[i][1][3] = 0u;
            }
        }
    };

    auto store_tile = [&](int buf) {
        for (int i = 0; i < RA; ++i)
            sts16(&sA[buf][i * TPR + ridx][rchunk * 8], ra[i]);
        for (int i = 0; i < RB; ++i) {
            sts16(&sB[buf][i * TPR + ridx][rchunk * 8], rb[i][0]);
            sts16(&sB[buf][BN + i * TPR + ridx][rchunk * 8], rb[i][1]);
        }
    };

    const int niter = (H + BK - 1) / BK;
    float accg[MI][NI][4], accu[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) { accg[mi][ni][q] = 0.f; accu[mi][ni][q] = 0.f; }

    load_tile(0);
    store_tile(0);
    __syncthreads();

    for (int kt = 0; kt < niter; ++kt) {
        if (kt + 1 < niter) load_tile(kt + 1);   // issue the global loads early
        const int buf = kt & 1;
#pragma unroll
        for (int ks = 0; ks < KSTEPS; ++ks) {
            uint32_t af[MI][4];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const bf16 *a = &sA[buf][wm * WM + mi * 16 + (lane & 15)]
                                     [ks * 16 + (lane >= 16 ? 8 : 0)];
                ldmatrix_x4(af[mi], a);
            }
            uint32_t bgt[NI / 2][4], bup[NI / 2][4];
#pragma unroll
            for (int h = 0; h < NI / 2; ++h) {
                const int noff = (lane & 7) + (lane >= 16 ? 8 : 0);
                const int koff = ((lane >> 3) & 1) ? 8 : 0;
                ldmatrix_x4(bgt[h], &sB[buf][wn * WN + h * 16 + noff][ks * 16 + koff]);
                ldmatrix_x4(bup[h], &sB[buf][BN + wn * WN + h * 16 + noff][ks * 16 + koff]);
            }
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    uint32_t bg[2] = {bgt[ni >> 1][2 * (ni & 1)], bgt[ni >> 1][2 * (ni & 1) + 1]};
                    uint32_t bu[2] = {bup[ni >> 1][2 * (ni & 1)], bup[ni >> 1][2 * (ni & 1) + 1]};
                    mma_m16n8k16(accg[mi][ni], af[mi], bg);
                    mma_m16n8k16(accu[mi][ni], af[mi], bu);
                }
            }
        }
        if (kt + 1 < niter) {
            __syncthreads();          // everyone is done with buf[(kt+1)&1]
            store_tile((kt + 1) & 1);
            __syncthreads();
        }
    }

    // epilogue: silu(gate) * up, with upstream's bf16 roundings
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                int m = wm * WM + mi * 16 + (lane >> 2) + ((q >= 2) ? 8 : 0);
                int n = n0 + wn * WN + ni * 8 + 2 * (lane & 3) + (q & 1);
                if (m >= cnt || n >= I) continue;
                bf16 gb = to_b(accg[mi][ni][q]);       // bf16(linear output)
                bf16 sb = to_b(silu_f(to_f(gb)));       // bf16(silu(gate))
                bf16 ub = to_b(accu[mi][ni][q]);        // bf16(linear output)
                hout[(size_t)(p0 + m) * I + n] = to_b(to_f(sb) * to_f(ub));
            }
        }
    }
}

// ------------------------------------------------------------------- down
//
// acc[token, n] += bf16(down_proj[e] @ h_p) * w_p
//
// The per-expert contributions of one token are summed in fp32 (upstream
// sums them in bf16 with index_add_); the linear output is rounded to bf16
// first, exactly like upstream's nn.functional.linear.
template <int BM, int BN, int BK, int NTHREADS, int NWM, int NWN>
__global__ __launch_bounds__(NTHREADS) void k_moe_gemm_down(
    const bf16 *__restrict__ hbuf, const bf16 *__restrict__ Wd,
    const int *__restrict__ tile_expert, const int *__restrict__ tile_start,
    const int *__restrict__ tile_count, bf16 *__restrict__ y, int H, int I) {
    constexpr int PAD = TY_PAD;
    constexpr int LD = BK + PAD;
    constexpr int WM = BM / NWM, WN = BN / NWN;
    constexpr int MI = WM / 16, NI = WN / 8;
    constexpr int CH = BK / 8;
    constexpr int TPR = NTHREADS / CH;
    constexpr int RA = BM / TPR, RB = BN / TPR;
    constexpr int KSTEPS = BK / 16;

    __shared__ bf16 sA[2][BM][LD];
    __shared__ bf16 sB[2][BN][LD];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / NWN, wn = warp % NWN;
    const int tile = blockIdx.y;
    const int cnt = tile_count[tile];
    if (cnt <= 0) return;
    const int e = tile_expert[tile];
    const int p0 = tile_start[tile];
    const int n0 = blockIdx.x * BN;

    const bf16 *Wbase = Wd + (size_t)e * H * I;
    const int ridx = tid / CH;
    const int rchunk = tid % CH;

    uint32_t ra[RA][4];
    uint32_t rb[RB][4];

    auto load_tile = [&](int kt) {
        const int k0 = kt * BK;
        const bool kok = (k0 + rchunk * 8 + 8) <= I;
        for (int i = 0; i < RA; ++i) {
            int row = i * TPR + ridx;
            if (row < cnt && kok) {
                ldg16(hbuf + (size_t)(p0 + row) * I + k0 + rchunk * 8, ra[i]);
            } else {
                ra[i][0] = ra[i][1] = ra[i][2] = ra[i][3] = 0u;
            }
        }
        for (int i = 0; i < RB; ++i) {
            int brow = i * TPR + ridx;
            int g = n0 + brow;
            if (g < H && kok) {
                ldg16(Wbase + (size_t)g * I + k0 + rchunk * 8, rb[i]);
            } else {
                rb[i][0] = rb[i][1] = rb[i][2] = rb[i][3] = 0u;
            }
        }
    };

    auto store_tile = [&](int buf) {
        for (int i = 0; i < RA; ++i)
            sts16(&sA[buf][i * TPR + ridx][rchunk * 8], ra[i]);
        for (int i = 0; i < RB; ++i)
            sts16(&sB[buf][i * TPR + ridx][rchunk * 8], rb[i]);
    };

    const int niter = (I + BK - 1) / BK;
    float ac[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) ac[mi][ni][q] = 0.f;

    load_tile(0);
    store_tile(0);
    __syncthreads();

    for (int kt = 0; kt < niter; ++kt) {
        if (kt + 1 < niter) load_tile(kt + 1);
        const int buf = kt & 1;
#pragma unroll
        for (int ks = 0; ks < KSTEPS; ++ks) {
            uint32_t af[MI][4];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const bf16 *a = &sA[buf][wm * WM + mi * 16 + (lane & 15)]
                                     [ks * 16 + (lane >= 16 ? 8 : 0)];
                ldmatrix_x4(af[mi], a);
            }
            uint32_t bg[NI / 2][4];
#pragma unroll
            for (int h = 0; h < NI / 2; ++h) {
                const int noff = (lane & 7) + (lane >= 16 ? 8 : 0);
                const int koff = ((lane >> 3) & 1) ? 8 : 0;
                ldmatrix_x4(bg[h], &sB[buf][wn * WN + h * 16 + noff][ks * 16 + koff]);
            }
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    uint32_t b2[2] = {bg[ni >> 1][2 * (ni & 1)], bg[ni >> 1][2 * (ni & 1) + 1]};
                    mma_m16n8k16(ac[mi][ni], af[mi], b2);
                }
            }
        }
        if (kt + 1 < niter) {
            __syncthreads();
            store_tile((kt + 1) & 1);
            __syncthreads();
        }
    }

#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                int m = wm * WM + mi * 16 + (lane >> 2) + ((q >= 2) ? 8 : 0);
                int n = n0 + wn * WN + ni * 8 + 2 * (lane & 3) + (q & 1);
                if (m >= cnt || n >= H) continue;
                // bf16(linear output) per pair; the weighted sum over a
                // token's experts happens in k_moe_combine, in fixed order
                // (an fp32 atomicAdd here made the sum's order, and so its
                // rounding, depend on block scheduling)
                y[(size_t)(p0 + m) * H + n] = to_b(ac[mi][ni][q]);
            }
        }
    }
}

// ======================================================== pipelined prefill GEMM
//
// The BM=64/BN=32 kernels above stage the next K tile through registers and
// run at 7-12 TFLOP/s at a 4096-token chunk (nsys: gate_up 231 ms, down 200 ms
// per call).  This version is the classic sm_80 multistage design that the
// static 48 KB shared-memory limit ruled out: a 3-stage cp.async pipeline in
// 96 KB of *dynamic* shared memory, XOR-swizzled rows so ldmatrix is
// conflict-free, 8 warps and a 128-row M tile.
//
// The K dimension is still walked in 16-wide mma steps in increasing order and
// every output element is owned by one thread for the whole K loop, so each
// fp32 accumulation is performed in exactly the same order as the kernels
// above: gate_up and down are bit-identical to them (both write per-pair
// outputs that k_moe_combine sums in a fixed order).

#define TP_BM 128
#define TP_BK 64
#define TP_STAGES 3
#define TP_NT 256

__device__ __forceinline__ void tp_cp16(void *dst, const void *src, bool valid) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src),
                 "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void tp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void tp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
// [rows][BK=64] bf16 tile, 8 chunks of 16 B per row, chunk ^= row & 7
__device__ __forceinline__ int tp_off(int row, int chunk) {
    return row * TP_BK + ((chunk ^ (row & 7)) << 3);
}

// MODE 0: gate_up.  B rows [0,BN) are gate rows n0.., rows [BN,2BN) up rows
//         I+n0..; epilogue writes bf16(silu(bf16 g)) * bf16(u) into hout.
// MODE 1: down.     B rows [0,BN) are down rows n0..; epilogue writes
//         bf16(acc) per pair into hout (y), summed by k_moe_combine.
template <int MODE, int BN, int NWM, int NWN>
__global__ __launch_bounds__(TP_NT) void k_moe_gemm_pipe(
    const bf16 *__restrict__ A, const bf16 *__restrict__ W,
    const int *__restrict__ tile_expert, const int *__restrict__ tile_start,
    const int *__restrict__ tile_count, const int *__restrict__ pair_token,
    const bf16 *__restrict__ pair_weight, bf16 *__restrict__ hout, float *__restrict__ acc,
    size_t acc_n, int H, int I) {
    constexpr int BROWS = (MODE == 0) ? 2 * BN : BN;
    constexpr int WM = TP_BM / NWM, WN = BN / NWN;
    constexpr int MI = WM / 16, NI = WN / 8;
    constexpr int NACC = (MODE == 0) ? 2 : 1;
    static_assert(NI % 2 == 0, "B fragments load 16 columns at a time");
    extern __shared__ __align__(16) unsigned char tp_smem[];
    bf16 *sA = (bf16 *)tp_smem;                          // [S][BM][BK]
    bf16 *sB = sA + TP_STAGES * TP_BM * TP_BK;           // [S][BROWS][BK]
    int *sTok = (int *)(sB + TP_STAGES * BROWS * TP_BK); // [BM]
    float *sW = (float *)(sTok + TP_BM);                 // [BM]

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / NWN, wn = warp % NWN;
    const int tile = blockIdx.y;
    const int n0 = blockIdx.x * BN;

    if (MODE == 0) {
        for (size_t i = (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * TP_NT + tid; i < acc_n;
             i += (size_t)gridDim.x * gridDim.y * TP_NT)
            acc[i] = 0.f;
    }
    const int cnt = tile_count[tile];
    if (cnt <= 0) return;
    const int e = tile_expert[tile];
    const int p0 = tile_start[tile];
    for (int m = tid; m < TP_BM; m += TP_NT) {
        sTok[m] = (m < cnt) ? pair_token[p0 + m] : -1;
        if (MODE == 1) sW[m] = (m < cnt) ? to_f(pair_weight[p0 + m]) : 0.f;
    }
    __syncthreads();

    const int K = (MODE == 0) ? H : I;
    const bf16 *Wbase = (MODE == 0) ? W + (size_t)e * (2 * I) * H : W + (size_t)e * H * I;
    const int nrows_w = (MODE == 0) ? I : H; // valid output features

    auto load_stage = [&](int kt, int st) {
        const int k0 = kt * TP_BK;
        bf16 *a = sA + st * TP_BM * TP_BK;
        bf16 *b = sB + st * BROWS * TP_BK;
#pragma unroll
        for (int i = 0; i < TP_BM * 8 / TP_NT; ++i) {
            const int c = i * TP_NT + tid;
            const int row = c >> 3, ch = c & 7;
            const bf16 *src;
            bool ok;
            if (MODE == 0) {
                const int tok = sTok[row];
                ok = tok >= 0;
                src = A + (size_t)(ok ? tok : 0) * H + k0 + ch * 8;
            } else {
                ok = row < cnt;
                src = A + (size_t)(p0 + (ok ? row : 0)) * I + k0 + ch * 8;
            }
            tp_cp16(a + tp_off(row, ch), src, ok);
        }
#pragma unroll
        for (int i = 0; i < BROWS * 8 / TP_NT; ++i) {
            const int c = i * TP_NT + tid;
            const int row = c >> 3, ch = c & 7;
            int g;
            if (MODE == 0) g = (row < BN) ? (n0 + row) : (n0 + row - BN);
            else g = n0 + row;
            const bool ok = g < nrows_w;
            const size_t wrow = (MODE == 0 && row >= BN) ? (size_t)(I + g) : (size_t)g;
            tp_cp16(b + tp_off(row, ch), Wbase + (ok ? wrow : 0) * K + k0 + ch * 8, ok);
        }
    };

    float ac[NACC][MI][NI][4];
#pragma unroll
    for (int z = 0; z < NACC; ++z)
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
            for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                for (int q = 0; q < 4; ++q) ac[z][mi][ni][q] = 0.f;

    const int niter = K / TP_BK;
#pragma unroll
    for (int s = 0; s < TP_STAGES - 1; ++s) {
        if (s < niter) load_stage(s, s);
        tp_commit();
    }
    for (int kt = 0; kt < niter; ++kt) {
        tp_wait<TP_STAGES - 2>();
        __syncthreads();
        {
            const int nk = kt + TP_STAGES - 1;
            if (nk < niter) load_stage(nk, nk % TP_STAGES);
            tp_commit();
        }
        const int st = kt % TP_STAGES;
        const bf16 *a = sA + st * TP_BM * TP_BK;
        const bf16 *b = sB + st * BROWS * TP_BK;
#pragma unroll
        for (int ks = 0; ks < TP_BK / 16; ++ks) {
            uint32_t af[MI][4];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int row = wm * WM + mi * 16 + (lane & 15);
                const int ch = ks * 2 + (lane >> 4);
                ldmatrix_x4(af[mi], a + tp_off(row, ch));
            }
#pragma unroll
            for (int z = 0; z < NACC; ++z) {
                uint32_t bf[NI / 2][4];
#pragma unroll
                for (int h = 0; h < NI / 2; ++h) {
                    const int row = z * BN + wn * WN + h * 16 + (lane & 7) + ((lane >> 4) << 3);
                    const int ch = ks * 2 + ((lane >> 3) & 1);
                    ldmatrix_x4(bf[h], b + tp_off(row, ch));
                }
#pragma unroll
                for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                    for (int ni = 0; ni < NI; ++ni) {
                        uint32_t bb[2] = {bf[ni >> 1][2 * (ni & 1)], bf[ni >> 1][2 * (ni & 1) + 1]};
                        mma_m16n8k16(ac[z][mi][ni], af[mi], bb);
                    }
            }
        }
    }
    tp_wait<0>();

#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
#pragma unroll
            for (int hq = 0; hq < 2; ++hq) {
                const int m = wm * WM + mi * 16 + (lane >> 2) + hq * 8;
                const int n = n0 + wn * WN + ni * 8 + 2 * (lane & 3);
                if (m >= cnt || n >= nrows_w) continue;
                if (MODE == 0) {
                    bf16 o2[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const bf16 gb = to_b(ac[0][mi][ni][hq * 2 + j]);
                        const bf16 sb = to_b(silu_f(to_f(gb)));
                        const bf16 ub = to_b(ac[NACC - 1][mi][ni][hq * 2 + j]);
                        o2[j] = to_b(to_f(sb) * to_f(ub));
                    }
                    *reinterpret_cast<__nv_bfloat162 *>(hout + (size_t)(p0 + m) * I + n) =
                        __halves2bfloat162(o2[0], o2[1]);
                } else {
                    // bf16(linear output) per pair; the weighted sum over a
                    // token's experts happens in k_moe_combine, in fixed order
                    *reinterpret_cast<__nv_bfloat162 *>(hout + (size_t)(p0 + m) * H + n) =
                        __floats2bfloat162_rn(ac[0][mi][ni][hq * 2 + 0],
                                              ac[0][mi][ni][hq * 2 + 1]);
                }
            }
        }
    }
}

// out[t, :] = bf16( sum_j bf16(y[slot(t,j), :]) * w[t, j] ), j in order 0..K-1.
// Replaces 67M fp32 atomics per layer (at T=4096) into a 32 MB accumulator
// that does not fit in L2, and is deterministic.
// With `sh` (the shared expert's ungated output [T, H]) the shared gate and the
// final add are folded in, with upstream's bf16 roundings (k_sigmoid,
// k_mul_row_scalar, k_add, which this replaces):
//   sg = bf16(sigmoid(gl[t]));  out = bf16(experts + bf16(sh * sg))
// and `dbg`, if set, receives the routed sum alone.
__device__ __forceinline__ bf16 moe_shared_mix(bf16 eo, bf16 so, float sg) {
    return to_b(to_f(eo) + to_f(to_b(to_f(so) * sg)));
}
__device__ __forceinline__ float moe_shared_gate(const bf16 *gl, int t) {
    return to_f(to_b(1.f / (1.f + expf(-to_f(gl[t])))));
}

__global__ void k_moe_combine(const bf16 *__restrict__ y, const int *__restrict__ pair_slot,
                              const bf16 *__restrict__ weights, bf16 *__restrict__ out, int T,
                              int K, int H, const bf16 *__restrict__ sh,
                              const bf16 *__restrict__ gl, bf16 *__restrict__ dbg) {
    const int t = blockIdx.x;
    const int c = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
    if (t >= T || c >= H) return;
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < K; ++j) {
        const int sl = pair_slot[t * K + j];
        if (sl < 0) continue;
        const float wv = to_f(weights[t * K + j]);
        const uint4 v = *reinterpret_cast<const uint4 *>(y + (size_t)sl * H + c);
        const bf16 *b = reinterpret_cast<const bf16 *>(&v);
#pragma unroll
        for (int q = 0; q < 8; ++q) a[q] += to_f(b[q]) * wv;
    }
    uint4 o;
    bf16 *ob = reinterpret_cast<bf16 *>(&o);
#pragma unroll
    for (int q = 0; q < 8; ++q) ob[q] = to_b(a[q]);
    if (sh) {
        if (dbg) *reinterpret_cast<uint4 *>(dbg + (size_t)t * H + c) = o;
        const float sg = moe_shared_gate(gl, t);
        const uint4 sv = *reinterpret_cast<const uint4 *>(sh + (size_t)t * H + c);
        const bf16 *sb = reinterpret_cast<const bf16 *>(&sv);
#pragma unroll
        for (int q = 0; q < 8; ++q) ob[q] = moe_shared_mix(ob[q], sb[q], sg);
    }
    *reinterpret_cast<uint4 *>(out + (size_t)t * H + c) = o;
}

static inline size_t tp_smem_bytes(int brows) {
    return (size_t)TP_STAGES * (TP_BM + brows) * TP_BK * sizeof(bf16) + TP_BM * 8;
}

// ------------------------------------------------------------------ epilogue

// ============================================================== entry point

// Routed experts.
//
//   x            bf16  [T, H]
//   weights_bf16 bf16  [T, K]   routing weights (upstream multiplies in bf16)
//   indices      int32 [T, K]   selected expert ids
//   gate_up_proj bf16  [E, 2I, H]
//   down_proj    bf16  [E, H, I]
//   out          bf16  [T, H]  fully overwritten
//
// The expert weights may live in device memory or in zero-copy mapped host
// memory; any valid device pointer works.
// ty_moe_experts_ex: the same, plus the shared expert folded into the final
// pass when `sh_out` is set: out = bf16(experts + bf16(sh_out *
// bf16(sigmoid(sh_gate_logit[t])))), and `dbg_experts` (optional) gets the
// routed sum.
extern "C" int ty_moe_experts_ex(const void *x, const void *weights_bf16,
                                 const int *indices, const void *gate_up_proj,
                                 const void *down_proj, void *out, void *workspace,
                                 size_t workspace_bytes, int T, int E, int K, int H, int I,
                                 const void *sh_out, const void *sh_gate_logit,
                                 void *dbg_experts, void *stream);
extern "C" int ty_moe_experts(const void *x, const void *weights_bf16,
                              const int *indices, const void *gate_up_proj,
                              const void *down_proj, void *out, void *workspace,
                              size_t workspace_bytes, int T, int E, int K, int H,
                              int I, void *stream) {
    return ty_moe_experts_ex(x, weights_bf16, indices, gate_up_proj, down_proj, out, workspace,
                             workspace_bytes, T, E, K, H, I, nullptr, nullptr, nullptr, stream);
}
extern "C" int ty_moe_experts_ex(const void *x, const void *weights_bf16,
                                 const int *indices, const void *gate_up_proj,
                                 const void *down_proj, void *out, void *workspace,
                                 size_t workspace_bytes, int T, int E, int K, int H, int I,
                                 const void *sh_out, const void *sh_gate_logit,
                                 void *dbg_experts, void *stream) {
    const bf16 *shb = (const bf16 *)sh_out, *glb = (const bf16 *)sh_gate_logit;
    bf16 *dbgb = (bf16 *)dbg_experts;
    if (T <= 0) return 0;
    if (E <= 0 || K <= 0 || H <= 0 || I <= 0) return -1;
    if (H % 8 || I % 8) return -1;          // 16B chunk granularity

    size_t P = (size_t)T * K;
    // A decode step has one live row per tile, so BM=64 pads 63 of them and
    // burns 128.8 GFLOP/token of pure padding -- 6.44 ms at 20 TFLOP/s, which is
    // the entire gap between MoE's 9.6 ms DRAM floor and its measured 15.4 ms.
    // mma.m16n8k16 needs M >= 16, so 16 is the smallest tile that keeps tensor
    // cores: 4x less padded work.  The warp tiling changes with it, because
    // BM=16 cannot split two ways in M and still fill a 16-row mma.  The tile
    // height decides how many tiles the sorter produces, so it is chosen here,
    // before `max_tiles`.
    // Prefill-sized calls take the pipelined 128-row kernel; it needs H and I
    // to be multiples of its 64-wide K tile.  TENYAK_MOE_PIPE=0 disables it.
    // (re-read per call, so a check can A/B both paths in one process)
    const char *pe = getenv("TENYAK_MOE_PIPE");
    const int pipe_env = pe ? atoi(pe) : 1;
    const char *pm = getenv("TENYAK_MOE_PIPE_MIN_T");
    const int pipe_min_t = pm ? atoi(pm) : 256;
    const bool pipe = pipe_env && T >= pipe_min_t && (H % TP_BK) == 0 && (I % TP_BK) == 0;
    // `TENYAK_MOE_PIPE_BM` A/Bs the pipelined tile height (issue #29).  At
    // T=16384 each expert holds ~512 routed pairs, so a 128-row tile is 4 full
    // tiles and the Poisson spread in the counts leaves ~12.5% padded rows; a
    // 64-row tile halves the padding but doubles the tiles.  Which wins is a
    // measurement, so the default stays at 128.
    const char *pb = getenv("TENYAK_MOE_PIPE_BM");
    const int pipe_bm = (pb && atoi(pb) == 64) ? 64 : TP_BM;
    // The narrow tile exists for decode-sized calls, where a 64-row tile is
    // almost entirely padding (at T=32 each expert holds ~1 routed pair).  It
    // used to be capped at T <= 8, which left 9..255 rows on the 64-row tile.
    // `TENYAK_MOE_NARROW_MAX_T` A/Bs it against the old cap of 8.
    const char *nm = getenv("TENYAK_MOE_NARROW_MAX_T");
    const int narrow_max_t = nm ? atoi(nm) : TY_BM_NARROW_MAX_T;
    const int BM = pipe ? pipe_bm : (T <= narrow_max_t) ? TY_BM_NARROW : TY_BM;
    size_t max_tiles = (P + BM - 1) / BM + (size_t)E;
    MoeWs w;
    moe_ws_layout(w, P, E, max_tiles, (size_t)T, (size_t)H, (size_t)I);
    size_t need = w.acc + ty_align256((size_t)T * H * sizeof(float));
    if (workspace_bytes < need) return -1;

    int rc = ty_moe_sort_pairs(indices, weights_bf16, workspace, workspace_bytes,
                               T, E, K, BM, stream);
    if (rc) return rc;

    char *ws = (char *)workspace;
    const int *te = (const int *)(ws + w.tile_expert);
    const int *ts = (const int *)(ws + w.tile_start);
    const int *tc = (const int *)(ws + w.tile_count);
    const int *pt = (const int *)(ws + w.pair_token);
    const bf16 *pw = (const bf16 *)(ws + w.pair_weight);
    bf16 *hbuf = (bf16 *)(ws + w.h);
    float *acc = (float *)(ws + w.acc);
    bf16 *outb = (bf16 *)out;

    cudaStream_t st = (cudaStream_t)stream;

    // blockIdx.x = N tile, blockIdx.y = M tile: consecutive blocks then work
    // on the same expert (same gathered activations), so the activation tile
    // is fetched from DRAM once and hits in L2 for the other N tiles.
    const int BN = (BM == TY_BM_NARROW) ? TY_BN_NARROW : TY_BN;
    dim3 g1((unsigned)((I + BN - 1) / BN), (unsigned)max_tiles);
    dim3 g2((unsigned)((H + BN - 1) / BN), (unsigned)max_tiles);
    if (pipe) {
        constexpr int BN1 = 64, BN2 = 128;
        const size_t sm1 = tp_smem_bytes(2 * BN1), sm2 = tp_smem_bytes(BN2);
        static bool attr = false;
        if (!attr) {
            TY_CHECK(cudaFuncSetAttribute(k_moe_gemm_pipe<0, BN1, 2, 4>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm1));
            TY_CHECK(cudaFuncSetAttribute(k_moe_gemm_pipe<1, BN2, 2, 4>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm2));
            attr = true;
        }
        dim3 p1((unsigned)((I + BN1 - 1) / BN1), (unsigned)max_tiles);
        dim3 p2((unsigned)((H + BN2 - 1) / BN2), (unsigned)max_tiles);
        bf16 *ybuf = (bf16 *)(ws + w.y);
        const int *ps = (const int *)(ws + w.pair_slot);
        k_moe_gemm_pipe<0, BN1, 2, 4><<<p1, TP_NT, sm1, st>>>(
            (const bf16 *)x, (const bf16 *)gate_up_proj, te, ts, tc, pt, pw, hbuf, acc, 0, H,
            I);
        TY_CHECK(cudaGetLastError());
        k_moe_gemm_pipe<1, BN2, 2, 4><<<p2, TP_NT, sm2, st>>>(
            hbuf, (const bf16 *)down_proj, te, ts, tc, pt, pw, ybuf, acc, 0, H, I);
        TY_CHECK(cudaGetLastError());
        dim3 cg((unsigned)T, (unsigned)((H / 8 + 127) / 128));
        k_moe_combine<<<cg, 128, 0, st>>>(ybuf, ps, (const bf16 *)weights_bf16, outb, T, K, H,
                                          shb, glb, dbgb);
        TY_CHECK(cudaGetLastError());
        return 0;
    }
    // the grouped kernels: per-pair bf16 down outputs, then the same fixed-order
    // combine as the pipelined path (deterministic; no fp32 accumulator)
    bf16 *ybuf = (bf16 *)(ws + w.y);
    const int *ps = (const int *)(ws + w.pair_slot);
    if (BM == TY_BM_NARROW) {
        k_moe_gemm_gate_up<TY_BM_NARROW, TY_BN_NARROW, TY_BK, TY_NTHREADS, 1, 4>
            <<<g1, TY_NTHREADS, 0, st>>>((const bf16 *)x, (const bf16 *)gate_up_proj, te, ts,
                                         tc, pt, hbuf, acc, 0, H, I);
        TY_CHECK(cudaGetLastError());
        k_moe_gemm_down<TY_BM_NARROW, TY_BN_NARROW, TY_BK, TY_NTHREADS, 1, 4>
            <<<g2, TY_NTHREADS, 0, st>>>(hbuf, (const bf16 *)down_proj, te, ts, tc, ybuf, H, I);
        TY_CHECK(cudaGetLastError());
    } else {
        k_moe_gemm_gate_up<TY_BM, TY_BN, TY_BK, TY_NTHREADS, 2, 2>
            <<<g1, TY_NTHREADS, 0, st>>>((const bf16 *)x, (const bf16 *)gate_up_proj, te, ts,
                                         tc, pt, hbuf, acc, 0, H, I);
        TY_CHECK(cudaGetLastError());
        k_moe_gemm_down<TY_BM, TY_BN, TY_BK, TY_NTHREADS, 2, 2>
            <<<g2, TY_NTHREADS, 0, st>>>(hbuf, (const bf16 *)down_proj, te, ts, tc, ybuf, H, I);
        TY_CHECK(cudaGetLastError());
    }
    dim3 cg((unsigned)T, (unsigned)((H / 8 + 127) / 128));
    k_moe_combine<<<cg, 128, 0, st>>>(ybuf, ps, (const bf16 *)weights_bf16, outb, T, K, H, shb,
                                      glb, dbgb);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ============================================================== decode path
//
// A decode step routes one token (or a handful) to K=8 of 256 experts: the
// grouped GEMM above then runs 64 useful blocks on 48 SMs at ~180 GB/s, plus
// a sort, a cast and the shared expert's five separate launches.  These two
// kernels are the whole routed + shared MLP for T <= a few tokens:
//
//   k_moed_up    per (token, expert-or-shared) pair, gate|up GEMV with the
//                activation fused:  h = bf16( bf16(silu(bf16 g)) * bf16 u )
//                and the shared expert's gate logit  sg = bf16(sigmoid(bf16 .))
//   k_moed_down  per (token, output row): the K routed dots and the shared dot,
//                combined in a fixed order (deterministic, no atomics):
//                  experts = bf16( sum_j bf16(d_j) * w_j )      (j = 0..K-1)
//                  shared  = bf16( bf16(d_s) * sg )
//                  out     = bf16( experts + shared )
//
// The roundings are upstream's: every nn.Linear output is bf16, act_fn(gate)
// is a bf16 tensor before the multiply, sigmoid(shared_expert_gate(x)) is
// bf16, and the gated shared output and the final add are bf16 operations.
// The routed sum keeps the grouped path's fp32 accumulation (see
// k_moe_combine).  Weights stream through once, so they are read with
// evict-first loads.

__device__ __forceinline__ uint4 ld_stream16(const bf16 *p) {
    return __ldcs(reinterpret_cast<const uint4 *>(p));
}
__device__ __forceinline__ float dot8(uint4 a, uint4 b) {
    const __nv_bfloat162 *x = reinterpret_cast<const __nv_bfloat162 *>(&a);
    const __nv_bfloat162 *y = reinterpret_cast<const __nv_bfloat162 *>(&b);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fx = __bfloat1622float2(x[i]);
        const float2 fy = __bfloat1622float2(y[i]);
        s = fmaf(fx.x, fy.x, s);
        s = fmaf(fx.y, fy.y, s);
    }
    return s;
}
#define MD_NPW 2      // gate|up output features per warp
#define MD_WARPS 8

// grid: (T * (K + 1), ceil(max(I, Is) / (MD_WARPS * MD_NPW))), block 256.
// The pair is the fast grid dimension, so every pair's blocks for one row
// tile run together: an expert that two tokens route to (and the shared
// expert, which every token uses) has its rows read from DRAM once and hit
// in L2 for the other tokens.
__global__ __launch_bounds__(256) void k_moed_up(
    const bf16 *__restrict__ x, const int *__restrict__ idx, const bf16 *__restrict__ Wgu,
    const bf16 *__restrict__ Wsg, const bf16 *__restrict__ Wsu, const bf16 *__restrict__ Wse,
    bf16 *__restrict__ hbuf, bf16 *__restrict__ sgate, int K, int H, int I, int Is, int Imax) {
    pdl_trigger();
    pdl_wait_launder(x, idx, Wgu, Wsg, Wsu, Wse, hbuf, sgate);  // idx and x come from the previous kernels
    const int pair = blockIdx.x;
    const int t = pair / (K + 1), j = pair % (K + 1);
    const bool shared = (j == K);
    const int nI = shared ? Is : I;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = (blockIdx.y * MD_WARPS + warp) * MD_NPW;
    // the shared expert gate's single row rides along in one warp
    const bool with_sg = shared && blockIdx.y == 0 && warp == 0;
    if (n0 >= nI && !with_sg) return;
    const bf16 *G, *U;
    if (shared) {
        G = Wsg;
        U = Wsu;
    } else {
        const int e = idx[t * K + j];
        G = Wgu + (size_t)e * 2 * I * H;
        U = G + (size_t)I * H;
    }
    const bf16 *xr = x + (size_t)t * H;
    float g[MD_NPW], u[MD_NPW], s = 0.f;
#pragma unroll
    for (int q = 0; q < MD_NPW; ++q) g[q] = u[q] = 0.f;
#pragma unroll 4
    for (int c = lane * 8; c < H; c += 256) {
        const uint4 xv = *reinterpret_cast<const uint4 *>(xr + c);
#pragma unroll
        for (int q = 0; q < MD_NPW; ++q) {
            if (n0 + q < nI) {
                g[q] += dot8(ld_stream16(G + (size_t)(n0 + q) * H + c), xv);
                u[q] += dot8(ld_stream16(U + (size_t)(n0 + q) * H + c), xv);
            }
        }
        if (with_sg) s += dot8(ld_stream16(Wse + c), xv);
    }
#pragma unroll
    for (int q = 0; q < MD_NPW; ++q) {
        const float gs = warp_sum(g[q]);
        const float us = warp_sum(u[q]);
        if (lane == q && n0 + q < nI) {
            const bf16 gb = to_b(gs);
            const bf16 sb = to_b(silu_f(to_f(gb)));
            hbuf[(size_t)pair * Imax + n0 + q] = to_b(to_f(sb) * to_f(to_b(us)));
        }
    }
    if (with_sg) {
        s = warp_sum(s);
        if (lane == 0) sgate[t] = to_b(1.f / (1.f + expf(-to_f(to_b(s)))));
    }
}

// grid: (T, ceil(H / MD_WARPS)), block 256: one warp per output row.  The
// token is the fast grid dimension, so the tokens' blocks for one row tile
// run together and an expert row two tokens share is read from DRAM once.
template <int KK>
__global__ __launch_bounds__(256) void k_moed_down(
    const bf16 *__restrict__ hbuf, const int *__restrict__ idx, const bf16 *__restrict__ wts,
    const bf16 *__restrict__ Wd, const bf16 *__restrict__ Wsd, const bf16 *__restrict__ sgate,
    bf16 *__restrict__ out, bf16 *__restrict__ dbg_experts, bf16 *__restrict__ dbg_shared, int H,
    int I, int Is, int Imax) {
    pdl_trigger();
    pdl_wait_launder(hbuf, idx, wts, Wd, Wsd, sgate, out, dbg_experts, dbg_shared);
    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.y * MD_WARPS + warp;
    if (n >= H) return;
    const bf16 *hp = hbuf + (size_t)t * (KK + 1) * Imax;
    float d[KK + 1];
    const bf16 *W[KK];
#pragma unroll
    for (int j = 0; j < KK; ++j) {
        d[j] = 0.f;
        W[j] = Wd + ((size_t)idx[t * KK + j] * H + n) * I;
    }
    d[KK] = 0.f;
#pragma unroll 2
    for (int c = lane * 8; c < I; c += 256) {
#pragma unroll
        for (int j = 0; j < KK; ++j)
            d[j] += dot8(ld_stream16(W[j] + c), *reinterpret_cast<const uint4 *>(hp + (size_t)j * Imax + c));
    }
    for (int c = lane * 8; c < Is; c += 256)
        d[KK] += dot8(ld_stream16(Wsd + (size_t)n * Is + c),
                      *reinterpret_cast<const uint4 *>(hp + (size_t)KK * Imax + c));
#pragma unroll
    for (int j = 0; j <= KK; ++j) d[j] = warp_sum(d[j]);
    if (lane == 0) {
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < KK; ++j) a += to_f(to_b(d[j])) * to_f(wts[t * KK + j]);
        const bf16 eo = to_b(a);
        const bf16 so = to_b(d[KK]);
        const bf16 sh = to_b(to_f(so) * to_f(sgate[t]));
        out[(size_t)t * H + n] = to_b(to_f(eo) + to_f(sh));
        if (dbg_experts) dbg_experts[(size_t)t * H + n] = eo;
        if (dbg_shared) dbg_shared[(size_t)t * H + n] = so;
    }
}

// Whether the decode path handles this shape.
extern "C" int ty_moe_decode_ok(int T, int K, int H, int I, int Is) {
    return T >= 1 && T <= 64 && K == 8 && H % 8 == 0 && I % 8 == 0 && Is % 8 == 0;
}

extern "C" size_t ty_moe_decode_workspace_bytes(int T, int K, int I, int Is) {
    const int Imax = I > Is ? I : Is;
    return ty_align256((size_t)T * (K + 1) * Imax * sizeof(bf16)) + ty_align256((size_t)T * sizeof(bf16));
}

// Routed + shared MLP for a small T.
//   x [T,H]; idx [T,K] int32; wts [T,K] bf16 routing weights
//   Wgu [E,2I,H]; Wd [E,H,I]; Wsg, Wsu [Is,H]; Wsd [H,Is]; Wse [1,H]
//   out [T,H] = experts + sigmoid(shared_gate) * shared
//   dbg_experts / dbg_shared [T,H] (optional): the routed sum and the ungated
//   shared expert output, for captures.
extern "C" int ty_moe_decode(const void *x, const int *idx, const void *wts, const void *Wgu,
                             const void *Wd, const void *Wsg, const void *Wsu, const void *Wsd,
                             const void *Wse, void *out, void *dbg_experts, void *dbg_shared,
                             void *workspace, size_t workspace_bytes, int T, int K, int H, int I,
                             int Is, void *stream) {
    if (!ty_moe_decode_ok(T, K, H, I, Is)) return -1;
    if (workspace_bytes < ty_moe_decode_workspace_bytes(T, K, I, Is)) return -1;
    const int Imax = I > Is ? I : Is;
    bf16 *hbuf = (bf16 *)workspace;
    bf16 *sg = (bf16 *)((char *)workspace + ty_align256((size_t)T * (K + 1) * Imax * sizeof(bf16)));
    cudaStream_t st = (cudaStream_t)stream;
    dim3 g1((unsigned)(T * (K + 1)), (unsigned)((Imax + MD_WARPS * MD_NPW - 1) / (MD_WARPS * MD_NPW)));
    TY_CHECK(launch_pdl(k_moed_up, g1, dim3(256), 0, st, (const bf16 *)x, idx, (const bf16 *)Wgu,
                        (const bf16 *)Wsg, (const bf16 *)Wsu, (const bf16 *)Wse, hbuf, sg, K, H, I,
                        Is, Imax));
    dim3 g2((unsigned)T, (unsigned)((H + MD_WARPS - 1) / MD_WARPS));
    TY_CHECK(launch_pdl(k_moed_down<8>, g2, dim3(256), 0, st, (const bf16 *)hbuf, idx,
                        (const bf16 *)wts, (const bf16 *)Wd, (const bf16 *)Wsd, (const bf16 *)sg,
                        (bf16 *)out, (bf16 *)dbg_experts, (bf16 *)dbg_shared, H, I, Is, Imax));
    return 0;
}

// ================================================================ FP8 experts
//
// Routed experts stored as OCP E4M3 with an fp32 `weight_scale_inv` per
// 128x128 block (Qwen/Qwen4-35B-A3B-FP8; DeepSeek-V3-style block FP8):
//
//   Wgu  u8  [E, 2I, H]          Sgu  f32 [E, 2*ceil(I/128), ceil(H/128)]
//   Wd   u8  [E, H, I]           Sd   f32 [E, ceil(H/128), ceil(I/128)]
//
// gate row n of expert e uses scale row n/128, up row n uses ceil(I/128) +
// n/128 (the store concatenates each expert's gate then up blocks).
//
// Numerics: a weight is used as bf16(f32(q) * s) -- exactly the value
// transformers' Fp8Dequantize gives it -- and everything after that is the
// bf16 kernels' arithmetic, element for element and in the same order.  So
// these kernels are bit-identical to the bf16 kernels run on the dequantised
// weights (`moefp8check` holds them to that), and every property the bf16
// path has (row invariance for speculative verification, determinism) carries
// over.  Activations stay bf16: upstream's dynamic FP8 activation
// quantisation is a speed device of its FP8 GEMMs and is not reproduced.

#include <cuda_fp8.h>

#define FP8_BLK 128

// 8 E4M3 weights -> f32 values of bf16(f32(q) * s)
__device__ __forceinline__ void fp8_deq8(uint2 q, float s, float w[8]) {
    const __nv_fp8x2_storage_t *p = reinterpret_cast<const __nv_fp8x2_storage_t *>(&q);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(p[i], __NV_E4M3);
        const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&hr));
        const float2 r = __bfloat1622float2(__floats2bfloat162_rn(f.x * s, f.y * s));
        w[2 * i] = r.x;
        w[2 * i + 1] = r.y;
    }
}
// the same 8 values as packed bf16 (one 16-byte smem chunk)
__device__ __forceinline__ uint4 fp8_deq8_bf16(uint2 q, float s) {
    const __nv_fp8x2_storage_t *p = reinterpret_cast<const __nv_fp8x2_storage_t *>(&q);
    uint4 o;
    uint32_t *ov = reinterpret_cast<uint32_t *>(&o);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(p[i], __NV_E4M3);
        const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&hr));
        const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * s, f.y * s);
        ov[i] = *reinterpret_cast<const uint32_t *>(&b);
    }
    return o;
}
__device__ __forceinline__ uint2 ld_stream8(const uint8_t *p) {
    return __ldcs(reinterpret_cast<const uint2 *>(p));
}
// dot8 with the weights from fp8: the same fmaf chain as dot8(w, x)
__device__ __forceinline__ float dot8_fp8(uint2 q, float s, uint4 b) {
    float w[8];
    fp8_deq8(q, s, w);
    const __nv_bfloat162 *y = reinterpret_cast<const __nv_bfloat162 *>(&b);
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fy = __bfloat1622float2(y[i]);
        acc = fmaf(w[2 * i], fy.x, acc);
        acc = fmaf(w[2 * i + 1], fy.y, acc);
    }
    return acc;
}

// ------------------------------------------------------------ decode path
//
// k_moed_up / k_moed_down with FP8 routed experts (the shared expert stays
// bf16).  Same grids, same lane-to-element assignment (8 elements per lane,
// 256 per warp step), same fmaf order.

__global__ __launch_bounds__(256) void k_moed_up_fp8(
    const bf16 *__restrict__ x, const int *__restrict__ idx, const uint8_t *__restrict__ Wgu,
    const float *__restrict__ Sgu, const bf16 *__restrict__ Wsg, const bf16 *__restrict__ Wsu,
    const bf16 *__restrict__ Wse, bf16 *__restrict__ hbuf, bf16 *__restrict__ sgate, int K, int H,
    int I, int Is, int Imax) {
    pdl_trigger();
    pdl_wait_launder(x, idx, Wgu, Sgu, Wsg, Wsu, Wse, hbuf, sgate);
    const int pair = blockIdx.x;
    const int t = pair / (K + 1), j = pair % (K + 1);
    const bool shared = (j == K);
    const int nI = shared ? Is : I;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = (blockIdx.y * MD_WARPS + warp) * MD_NPW;
    const bool with_sg = shared && blockIdx.y == 0 && warp == 0;
    if (n0 >= nI && !with_sg) return;
    const bf16 *xr = x + (size_t)t * H;
    float g[MD_NPW], u[MD_NPW], s = 0.f;
#pragma unroll
    for (int q = 0; q < MD_NPW; ++q) g[q] = u[q] = 0.f;
    if (shared) {
#pragma unroll 4
        for (int c = lane * 8; c < H; c += 256) {
            const uint4 xv = *reinterpret_cast<const uint4 *>(xr + c);
#pragma unroll
            for (int q = 0; q < MD_NPW; ++q) {
                if (n0 + q < nI) {
                    g[q] += dot8(ld_stream16(Wsg + (size_t)(n0 + q) * H + c), xv);
                    u[q] += dot8(ld_stream16(Wsu + (size_t)(n0 + q) * H + c), xv);
                }
            }
            if (with_sg) s += dot8(ld_stream16(Wse + c), xv);
        }
    } else {
        const int e = idx[t * K + j];
        const uint8_t *G = Wgu + (size_t)e * 2 * I * H;
        const uint8_t *U = G + (size_t)I * H;
        const int bi = (I + FP8_BLK - 1) / FP8_BLK, bh = (H + FP8_BLK - 1) / FP8_BLK;
        const float *S = Sgu + (size_t)e * 2 * bi * bh;
#pragma unroll 4
        for (int c = lane * 8; c < H; c += 256) {
            const uint4 xv = *reinterpret_cast<const uint4 *>(xr + c);
            const int kb = c / FP8_BLK;
#pragma unroll
            for (int q = 0; q < MD_NPW; ++q) {
                const int n = n0 + q;
                if (n < nI) {
                    const float sg_ = S[(n / FP8_BLK) * bh + kb];
                    const float su_ = S[(bi + n / FP8_BLK) * bh + kb];
                    g[q] += dot8_fp8(ld_stream8(G + (size_t)n * H + c), sg_, xv);
                    u[q] += dot8_fp8(ld_stream8(U + (size_t)n * H + c), su_, xv);
                }
            }
        }
    }
#pragma unroll
    for (int q = 0; q < MD_NPW; ++q) {
        const float gs = warp_sum(g[q]);
        const float us = warp_sum(u[q]);
        if (lane == q && n0 + q < nI) {
            const bf16 gb = to_b(gs);
            const bf16 sb = to_b(silu_f(to_f(gb)));
            hbuf[(size_t)pair * Imax + n0 + q] = to_b(to_f(sb) * to_f(to_b(us)));
        }
    }
    if (with_sg) {
        s = warp_sum(s);
        if (lane == 0) sgate[t] = to_b(1.f / (1.f + expf(-to_f(to_b(s)))));
    }
}

template <int KK>
__global__ __launch_bounds__(256) void k_moed_down_fp8(
    const bf16 *__restrict__ hbuf, const int *__restrict__ idx, const bf16 *__restrict__ wts,
    const uint8_t *__restrict__ Wd, const float *__restrict__ Sd, const bf16 *__restrict__ Wsd,
    const bf16 *__restrict__ sgate, bf16 *__restrict__ out, bf16 *__restrict__ dbg_experts,
    bf16 *__restrict__ dbg_shared, int H, int I, int Is, int Imax) {
    pdl_trigger();
    pdl_wait_launder(hbuf, idx, wts, Wd, Sd, Wsd, sgate, out, dbg_experts, dbg_shared);
    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.y * MD_WARPS + warp;
    if (n >= H) return;
    const int bi = (I + FP8_BLK - 1) / FP8_BLK, bh = (H + FP8_BLK - 1) / FP8_BLK;
    const bf16 *hp = hbuf + (size_t)t * (KK + 1) * Imax;
    float d[KK + 1];
    const uint8_t *W[KK];
    const float *S[KK];
#pragma unroll
    for (int j = 0; j < KK; ++j) {
        d[j] = 0.f;
        const int e = idx[t * KK + j];
        W[j] = Wd + ((size_t)e * H + n) * I;
        S[j] = Sd + ((size_t)e * bh + n / FP8_BLK) * bi;
    }
    d[KK] = 0.f;
#pragma unroll 2
    for (int c = lane * 8; c < I; c += 256) {
        const int kb = c / FP8_BLK;
#pragma unroll
        for (int j = 0; j < KK; ++j)
            d[j] += dot8_fp8(ld_stream8(W[j] + c), S[j][kb],
                             *reinterpret_cast<const uint4 *>(hp + (size_t)j * Imax + c));
    }
    for (int c = lane * 8; c < Is; c += 256)
        d[KK] += dot8(ld_stream16(Wsd + (size_t)n * Is + c),
                      *reinterpret_cast<const uint4 *>(hp + (size_t)KK * Imax + c));
#pragma unroll
    for (int j = 0; j <= KK; ++j) d[j] = warp_sum(d[j]);
    if (lane == 0) {
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < KK; ++j) a += to_f(to_b(d[j])) * to_f(wts[t * KK + j]);
        const bf16 eo = to_b(a);
        const bf16 so = to_b(d[KK]);
        const bf16 sh = to_b(to_f(so) * to_f(sgate[t]));
        out[(size_t)t * H + n] = to_b(to_f(eo) + to_f(sh));
        if (dbg_experts) dbg_experts[(size_t)t * H + n] = eo;
        if (dbg_shared) dbg_shared[(size_t)t * H + n] = so;
    }
}

// ty_moe_decode with FP8 routed experts; the same contract otherwise.
extern "C" int ty_moe_decode_fp8(const void *x, const int *idx, const void *wts, const void *Wgu,
                                 const float *Sgu, const void *Wd, const float *Sd,
                                 const void *Wsg, const void *Wsu, const void *Wsd,
                                 const void *Wse, void *out, void *dbg_experts, void *dbg_shared,
                                 void *workspace, size_t workspace_bytes, int T, int K, int H,
                                 int I, int Is, void *stream) {
    if (!ty_moe_decode_ok(T, K, H, I, Is)) return -1;
    if (workspace_bytes < ty_moe_decode_workspace_bytes(T, K, I, Is)) return -1;
    const int Imax = I > Is ? I : Is;
    bf16 *hbuf = (bf16 *)workspace;
    bf16 *sg = (bf16 *)((char *)workspace + ty_align256((size_t)T * (K + 1) * Imax * sizeof(bf16)));
    cudaStream_t st = (cudaStream_t)stream;
    dim3 g1((unsigned)(T * (K + 1)), (unsigned)((Imax + MD_WARPS * MD_NPW - 1) / (MD_WARPS * MD_NPW)));
    TY_CHECK(launch_pdl(k_moed_up_fp8, g1, dim3(256), 0, st, (const bf16 *)x, idx,
                        (const uint8_t *)Wgu, Sgu, (const bf16 *)Wsg, (const bf16 *)Wsu,
                        (const bf16 *)Wse, hbuf, sg, K, H, I, Is, Imax));
    dim3 g2((unsigned)T, (unsigned)((H + MD_WARPS - 1) / MD_WARPS));
    TY_CHECK(launch_pdl(k_moed_down_fp8<8>, g2, dim3(256), 0, st, (const bf16 *)hbuf, idx,
                        (const bf16 *)wts, (const uint8_t *)Wd, Sd, (const bf16 *)Wsd,
                        (const bf16 *)sg, (bf16 *)out, (bf16 *)dbg_experts, (bf16 *)dbg_shared,
                        H, I, Is, Imax));
    return 0;
}

// ------------------------------------------------------ pipelined grouped GEMM
//
// k_moe_gemm_pipe with an FP8 B operand: B tiles arrive by cp.async as bytes
// (half the traffic), each stage is dequantised once into a bf16 tile in the
// layout k_moe_gemm_pipe's B tile has, and the mma loop and epilogue are
// k_moe_gemm_pipe's, unchanged.  Bit-identical to k_moe_gemm_pipe on the
// dequantised weights.

#define TPF_BKB 64 // fp8 bytes per B row per stage (= TP_BK elements)

template <int MODE, int BN, int NWM, int NWN>
__global__ __launch_bounds__(TP_NT) void k_moe_gemm_pipe_fp8(
    const bf16 *__restrict__ A, const uint8_t *__restrict__ W, const float *__restrict__ Sc,
    const int *__restrict__ tile_expert, const int *__restrict__ tile_start,
    const int *__restrict__ tile_count, const int *__restrict__ pair_token,
    bf16 *__restrict__ hout, int H, int I) {
    constexpr int BROWS = (MODE == 0) ? 2 * BN : BN;
    constexpr int WM = TP_BM / NWM, WN = BN / NWN;
    constexpr int MI = WM / 16, NI = WN / 8;
    constexpr int NACC = (MODE == 0) ? 2 : 1;
    static_assert(NI % 2 == 0, "B fragments load 16 columns at a time");
    extern __shared__ __align__(16) unsigned char tp_smem[];
    bf16 *sA = (bf16 *)tp_smem;                                   // [S][BM][BK]
    bf16 *sB = sA + TP_STAGES * TP_BM * TP_BK;                    // [BROWS][BK] bf16
    uint8_t *sQ = (uint8_t *)(sB + BROWS * TP_BK);                // [S][BROWS][BKB] fp8
    int *sTok = (int *)(sQ + TP_STAGES * BROWS * TPF_BKB);        // [BM]

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / NWN, wn = warp % NWN;
    const int tile = blockIdx.y;
    const int n0 = blockIdx.x * BN;

    const int cnt = tile_count[tile];
    if (cnt <= 0) return;
    const int e = tile_expert[tile];
    const int p0 = tile_start[tile];
    for (int m = tid; m < TP_BM; m += TP_NT) sTok[m] = (m < cnt) ? pair_token[p0 + m] : -1;
    __syncthreads();

    const int K = (MODE == 0) ? H : I;
    const uint8_t *Wbase = (MODE == 0) ? W + (size_t)e * (2 * I) * H : W + (size_t)e * H * I;
    const int nrows_w = (MODE == 0) ? I : H;
    const int bi = (I + FP8_BLK - 1) / FP8_BLK, bh = (H + FP8_BLK - 1) / FP8_BLK;
    // scale matrix of this expert: [srows][scols]
    const int scols = (MODE == 0) ? bh : bi;
    const float *Sbase = Sc + (size_t)e * ((MODE == 0) ? 2 * bi * bh : bh * bi);

    auto load_stage = [&](int kt, int st) {
        const int k0 = kt * TP_BK;
        bf16 *a = sA + st * TP_BM * TP_BK;
        uint8_t *q = sQ + st * BROWS * TPF_BKB;
#pragma unroll
        for (int i = 0; i < TP_BM * 8 / TP_NT; ++i) {
            const int c = i * TP_NT + tid;
            const int row = c >> 3, ch = c & 7;
            const bf16 *src;
            bool ok;
            if (MODE == 0) {
                const int tok = sTok[row];
                ok = tok >= 0;
                src = A + (size_t)(ok ? tok : 0) * H + k0 + ch * 8;
            } else {
                ok = row < cnt;
                src = A + (size_t)(p0 + (ok ? row : 0)) * I + k0 + ch * 8;
            }
            tp_cp16(a + tp_off(row, ch), src, ok);
        }
        // B: BROWS rows of 64 bytes = 4 chunks of 16
#pragma unroll
        for (int i = 0; i < (BROWS * 4 + TP_NT - 1) / TP_NT; ++i) {
            const int c = i * TP_NT + tid;
            if (c >= BROWS * 4) break;
            const int row = c >> 2, ch = c & 3;
            int g;
            if (MODE == 0) g = (row < BN) ? (n0 + row) : (n0 + row - BN);
            else g = n0 + row;
            const bool ok = g < nrows_w;
            const size_t wrow = (MODE == 0 && row >= BN) ? (size_t)(I + g) : (size_t)g;
            tp_cp16(q + row * TPF_BKB + ch * 16, Wbase + (ok ? wrow : 0) * K + k0 + ch * 16, ok);
        }
    };

    // stage st (k tile kt) -> sB as bf16(q * s), in k_moe_gemm_pipe's swizzle
    auto dequant_stage = [&](int kt, int st) {
        const int kb = (kt * TP_BK) / FP8_BLK;
        const uint8_t *q = sQ + st * BROWS * TPF_BKB;
#pragma unroll
        for (int i = 0; i < BROWS * 8 / TP_NT; ++i) {
            const int c = i * TP_NT + tid;
            const int row = c >> 3, ch = c & 7;
            int srow;
            if (MODE == 0) srow = (row < BN) ? (n0 + row) / FP8_BLK : bi + (n0 + row - BN) / FP8_BLK;
            else srow = (n0 + row) / FP8_BLK;
            const int g = (MODE == 0) ? ((row < BN) ? n0 + row : n0 + row - BN) : n0 + row;
            // rows past the matrix were zero-filled by cp.async; any scale works
            const float s = (g < nrows_w) ? Sbase[srow * scols + kb] : 0.f;
            const uint2 v = *reinterpret_cast<const uint2 *>(q + row * TPF_BKB + ch * 8);
            *reinterpret_cast<uint4 *>(sB + tp_off(row, ch)) = fp8_deq8_bf16(v, s);
        }
    };

    float ac[NACC][MI][NI][4];
#pragma unroll
    for (int z = 0; z < NACC; ++z)
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
            for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                for (int q = 0; q < 4; ++q) ac[z][mi][ni][q] = 0.f;

    const int niter = K / TP_BK;
#pragma unroll
    for (int s = 0; s < TP_STAGES - 1; ++s) {
        if (s < niter) load_stage(s, s);
        tp_commit();
    }
    for (int kt = 0; kt < niter; ++kt) {
        tp_wait<TP_STAGES - 2>();
        __syncthreads();   // stage kt landed; the previous mma loop is done with sB
        {
            const int nk = kt + TP_STAGES - 1;
            if (nk < niter) load_stage(nk, nk % TP_STAGES);
            tp_commit();
        }
        const int st = kt % TP_STAGES;
        dequant_stage(kt, st);
        __syncthreads();
        const bf16 *a = sA + st * TP_BM * TP_BK;
        const bf16 *b = sB;
#pragma unroll
        for (int ks = 0; ks < TP_BK / 16; ++ks) {
            uint32_t af[MI][4];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int row = wm * WM + mi * 16 + (lane & 15);
                const int ch = ks * 2 + (lane >> 4);
                ldmatrix_x4(af[mi], a + tp_off(row, ch));
            }
#pragma unroll
            for (int z = 0; z < NACC; ++z) {
                uint32_t bf[NI / 2][4];
#pragma unroll
                for (int h = 0; h < NI / 2; ++h) {
                    const int row = z * BN + wn * WN + h * 16 + (lane & 7) + ((lane >> 4) << 3);
                    const int ch = ks * 2 + ((lane >> 3) & 1);
                    ldmatrix_x4(bf[h], b + tp_off(row, ch));
                }
#pragma unroll
                for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                    for (int ni = 0; ni < NI; ++ni) {
                        uint32_t bb[2] = {bf[ni >> 1][2 * (ni & 1)], bf[ni >> 1][2 * (ni & 1) + 1]};
                        mma_m16n8k16(ac[z][mi][ni], af[mi], bb);
                    }
            }
        }
    }
    tp_wait<0>();

#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
#pragma unroll
            for (int hq = 0; hq < 2; ++hq) {
                const int m = wm * WM + mi * 16 + (lane >> 2) + hq * 8;
                const int n = n0 + wn * WN + ni * 8 + 2 * (lane & 3);
                if (m >= cnt || n >= nrows_w) continue;
                if (MODE == 0) {
                    bf16 o2[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const bf16 gb = to_b(ac[0][mi][ni][hq * 2 + j]);
                        const bf16 sb = to_b(silu_f(to_f(gb)));
                        const bf16 ub = to_b(ac[NACC - 1][mi][ni][hq * 2 + j]);
                        o2[j] = to_b(to_f(sb) * to_f(ub));
                    }
                    *reinterpret_cast<__nv_bfloat162 *>(hout + (size_t)(p0 + m) * I + n) =
                        __halves2bfloat162(o2[0], o2[1]);
                } else {
                    *reinterpret_cast<__nv_bfloat162 *>(hout + (size_t)(p0 + m) * H + n) =
                        __floats2bfloat162_rn(ac[0][mi][ni][hq * 2 + 0],
                                              ac[0][mi][ni][hq * 2 + 1]);
                }
            }
        }
    }
}

static inline size_t tpf_smem_bytes(int brows) {
    return (size_t)TP_STAGES * TP_BM * TP_BK * sizeof(bf16) + (size_t)brows * TP_BK * sizeof(bf16) +
           (size_t)TP_STAGES * brows * TPF_BKB + TP_BM * sizeof(int);
}

// ty_moe_experts_ex with FP8 routed experts.  Every T takes the pipelined
// grouped GEMM (it needs H and I to be multiples of 64); a call small enough
// for the decode path should use ty_moe_decode_fp8.
extern "C" int ty_moe_experts_fp8(const void *x, const void *weights_bf16, const int *indices,
                                  const void *gate_up_proj, const float *gate_up_scale,
                                  const void *down_proj, const float *down_scale, void *out,
                                  void *workspace, size_t workspace_bytes, int T, int E, int K,
                                  int H, int I, const void *sh_out, const void *sh_gate_logit,
                                  void *dbg_experts, void *stream) {
    if (T <= 0) return 0;
    if (E <= 0 || K <= 0 || H <= 0 || I <= 0) return -1;
    if (H % TP_BK || I % TP_BK) return -1;
    const size_t P = (size_t)T * K;
    const int BM = TP_BM;
    const size_t max_tiles = (P + BM - 1) / BM + (size_t)E;
    MoeWs w;
    moe_ws_layout(w, P, E, max_tiles, (size_t)T, (size_t)H, (size_t)I);
    if (workspace_bytes < w.acc) return -1;
    int rc = ty_moe_sort_pairs(indices, weights_bf16, workspace, workspace_bytes, T, E, K, BM,
                               stream);
    if (rc) return rc;
    char *ws = (char *)workspace;
    const int *te = (const int *)(ws + w.tile_expert);
    const int *ts = (const int *)(ws + w.tile_start);
    const int *tc = (const int *)(ws + w.tile_count);
    const int *pt = (const int *)(ws + w.pair_token);
    const int *ps = (const int *)(ws + w.pair_slot);
    bf16 *hbuf = (bf16 *)(ws + w.h);
    bf16 *ybuf = (bf16 *)(ws + w.y);
    cudaStream_t st = (cudaStream_t)stream;
    constexpr int BN1 = 64, BN2 = 128;
    const size_t sm1 = tpf_smem_bytes(2 * BN1), sm2 = tpf_smem_bytes(BN2);
    static bool attr = false;
    if (!attr) {
        TY_CHECK(cudaFuncSetAttribute(k_moe_gemm_pipe_fp8<0, BN1, 2, 4>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm1));
        TY_CHECK(cudaFuncSetAttribute(k_moe_gemm_pipe_fp8<1, BN2, 2, 4>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm2));
        attr = true;
    }
    dim3 p1((unsigned)((I + BN1 - 1) / BN1), (unsigned)max_tiles);
    dim3 p2((unsigned)((H + BN2 - 1) / BN2), (unsigned)max_tiles);
    k_moe_gemm_pipe_fp8<0, BN1, 2, 4><<<p1, TP_NT, sm1, st>>>(
        (const bf16 *)x, (const uint8_t *)gate_up_proj, gate_up_scale, te, ts, tc, pt, hbuf, H, I);
    TY_CHECK(cudaGetLastError());
    k_moe_gemm_pipe_fp8<1, BN2, 2, 4><<<p2, TP_NT, sm2, st>>>(
        hbuf, (const uint8_t *)down_proj, down_scale, te, ts, tc, pt, ybuf, H, I);
    TY_CHECK(cudaGetLastError());
    dim3 cg((unsigned)T, (unsigned)((H / 8 + 127) / 128));
    k_moe_combine<<<cg, 128, 0, st>>>(ybuf, ps, (const bf16 *)weights_bf16, (bf16 *)out, T, K, H,
                                      (const bf16 *)sh_out, (const bf16 *)sh_gate_logit,
                                      (bf16 *)dbg_experts);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// Dequantise block-FP8 [R, C] (fp32 scales [ceil(R/128), ceil(C/128)]) to
// bf16(q * s), the reference the FP8 kernels are checked against.
__global__ void k_fp8_dequant(const uint8_t *__restrict__ q, const float *__restrict__ s,
                              bf16 *__restrict__ out, size_t R, int C) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * (size_t)C) return;
    const size_t r = i / C;
    const int c = (int)(i % C);
    const int bc = (C + FP8_BLK - 1) / FP8_BLK;
    const __nv_fp8_e4m3 v = *reinterpret_cast<const __nv_fp8_e4m3 *>(q + i);
    out[i] = to_b(float(v) * s[(r / FP8_BLK) * bc + c / FP8_BLK]);
}
extern "C" int ty_fp8_dequant(const void *q, const float *s, void *out, size_t R, int C,
                              void *stream) {
    const size_t n = R * (size_t)C;
    if (!n) return 0;
    k_fp8_dequant<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const uint8_t *)q, s, (bf16 *)out, R, C);
    TY_CHECK(cudaGetLastError());
    return 0;
}
