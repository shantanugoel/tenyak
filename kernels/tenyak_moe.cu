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
// Upstream (tmp/modeling_qwen4_moe.py, Qwen4MoeTextExperts.forward) loops
// over the experts that are hit, computes the same expression per expert and
// accumulates with index_add_.  Here the pairs are sorted by expert instead,
// so every expert's weights are streamed exactly once per call.
//
// Numerical notes (deviations from upstream are listed in the report):
//   * upstream rounds every intermediate to bf16 (linear outputs, silu, the
//     silu*up product) and accumulates the per-expert contributions into a
//     bf16 tensor with index_add_.  Here the GEMMs accumulate in fp32 (same
//     as upstream's cuBLAS calls) but the *sum over experts* is accumulated in
//     fp32 as well, which is strictly more accurate than upstream's bf16
//     accumulation.  All intermediate bf16 roundings that upstream performs
//     are reproduced exactly (see k_moe_gemm_gate_up / k_moe_gemm_down).
//   * upstream's `silu(gate) * up` rounds silu(gate) to bf16 before the
//     multiply; so do we.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>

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
#define TY_BM_NARROW_MAX_T 8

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
    k_moe_route<<<T, nth, smem, (cudaStream_t)stream>>>(
        (const bf16 *)logits, weights, (bf16 *)weights_bf16, indices, E, K,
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
//   * the fp32 accumulator is zeroed by the gate/up GEMM.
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
                                int *__restrict__ tile_count) {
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
        if (e < 0 || e >= E) continue;
        int slot = off[e] + atomicAdd(&scnt[e], 1);
        pair_token[slot] = p / K;
        pair_weight[slot] = weights[p];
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
    w.h = o;             o += ty_align256(P * I * sizeof(bf16));
    w.acc = o;           o += ty_align256(T * H * sizeof(float));
    o = ty_align256(o);
}

// Workspace needed by ty_moe_experts (and ty_moe_sort_pairs).
extern "C" size_t ty_moe_workspace_bytes(int T, int E, int K, int H, int I) {
    if (T <= 0 || E <= 0 || K <= 0) return 0;
    size_t P = (size_t)T * K;
    size_t max_tiles = ty_moe_max_tiles(P, E);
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
    moe_ws_layout(w, P, E, max_tiles, (size_t)T, 2048, 1);  // H/I irrelevant here
    if (workspace_bytes < w.acc + 64) return -1;

    char *ws = (char *)workspace;
    int *count = (int *)(ws + w.expert_count);
    int *off = (int *)(ws + w.expert_offset);
    int *te = (int *)(ws + w.tile_expert);
    int *ts = (int *)(ws + w.tile_start);
    int *tc = (int *)(ws + w.tile_count);
    int *pt = (int *)(ws + w.pair_token);
    bf16 *pw = (bf16 *)(ws + w.pair_weight);

    cudaStream_t st = (cudaStream_t)stream;
    int nth = 256;
    k_moe_sort_all<<<1, nth, (size_t)(4 * E + (nth + 31) / 32) * sizeof(int), st>>>(
        (const int *)indices, (const bf16 *)weights_bf16, (int)P, K, E, BM,
        (int)max_tiles, pt, pw, count, off, te, ts, tc);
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
    const bf16 *__restrict__ pair_weight, const int *__restrict__ tile_expert,
    const int *__restrict__ tile_start, const int *__restrict__ tile_count,
    const int *__restrict__ pair_token, float *__restrict__ acc, int H, int I) {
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
    __shared__ int sTok[BM];
    __shared__ float sW[BM];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / NWN, wn = warp % NWN;
    const int tile = blockIdx.y;
    const int cnt = tile_count[tile];
    if (cnt <= 0) return;
    const int e = tile_expert[tile];
    const int p0 = tile_start[tile];
    const int n0 = blockIdx.x * BN;

    for (int m = tid; m < BM; m += NTHREADS) {
        sTok[m] = (m < cnt) ? pair_token[p0 + m] : -1;
        sW[m] = (m < cnt) ? to_f(pair_weight[p0 + m]) : 0.f;
    }
    __syncthreads();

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
                int tok = sTok[m];
                float v = to_f(to_b(ac[mi][ni][q])) * sW[m];
                atomicAdd(&acc[(size_t)tok * H + n], v);
            }
        }
    }
}

// ------------------------------------------------------------------ epilogue

// out[t, n] = bf16(acc[t, n])
__global__ void k_moe_cast_out(const float *__restrict__ acc,
                               bf16 *__restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = to_b(acc[i]);
}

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
extern "C" int ty_moe_experts(const void *x, const void *weights_bf16,
                              const int *indices, const void *gate_up_proj,
                              const void *down_proj, void *out, void *workspace,
                              size_t workspace_bytes, int T, int E, int K, int H,
                              int I, void *stream) {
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
    const int BM = (T <= TY_BM_NARROW_MAX_T) ? TY_BM_NARROW : TY_BM;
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
    if (BM == TY_BM_NARROW) {
        k_moe_gemm_gate_up<TY_BM_NARROW, TY_BN_NARROW, TY_BK, TY_NTHREADS, 1, 4>
            <<<g1, TY_NTHREADS, 0, st>>>((const bf16 *)x, (const bf16 *)gate_up_proj, te, ts,
                                         tc, pt, hbuf, acc, (size_t)T * H, H, I);
        TY_CHECK(cudaGetLastError());
        k_moe_gemm_down<TY_BM_NARROW, TY_BN_NARROW, TY_BK, TY_NTHREADS, 1, 4>
            <<<g2, TY_NTHREADS, 0, st>>>(hbuf, (const bf16 *)down_proj, pw, te, ts, tc, pt,
                                         acc, H, I);
        TY_CHECK(cudaGetLastError());
    } else {
        k_moe_gemm_gate_up<TY_BM, TY_BN, TY_BK, TY_NTHREADS, 2, 2>
            <<<g1, TY_NTHREADS, 0, st>>>((const bf16 *)x, (const bf16 *)gate_up_proj, te, ts,
                                         tc, pt, hbuf, acc, (size_t)T * H, H, I);
        TY_CHECK(cudaGetLastError());
        k_moe_gemm_down<TY_BM, TY_BN, TY_BK, TY_NTHREADS, 2, 2>
            <<<g2, TY_NTHREADS, 0, st>>>(hbuf, (const bf16 *)down_proj, pw, te, ts, tc, pt,
                                         acc, H, I);
        TY_CHECK(cudaGetLastError());
    }

    size_t nout = (size_t)T * H;
    int nth = 256;
    k_moe_cast_out<<<(unsigned)((nout + nth - 1) / nth), nth, 0, st>>>(acc, outb, nout);
    TY_CHECK(cudaGetLastError());
    return 0;
}
