// tenyak QSA (Qwen Sparse Attention) kernels.
//
// Implements the Qwen4-MoE "QSA" path of `Qwen/Qwen4-35B-A3B`:
//   * the *indexer*  (Qwen4MoeTextQSAIndexer): mean-pools raw indexer keys
//     into compression groups of `compress_ratio` tokens, scores every group
//     with a relu-MQA head, and selects the top `budget / compress_ratio`
//     complete groups plus the (incomplete) tail group.
//   * the *attention* (Qwen4MoeTextAttention): sparse GQA attention over
//     exactly the positions that the indexer selected.
//
// Reference: refdata/upstream/modeling_qwen4_moe.py (transformers Qwen4-MoE).
//
// ---------------------------------------------------------------------------
// Conventions (identical to kernels/tenyak_ops.cu)
// ---------------------------------------------------------------------------
//   * activations / weights are `__nv_bfloat16` (bf16), row-major, contiguous.
//   * every kernel computes in fp32 (fp64 for the RMSNorm reductions) and
//     rounds exactly once, on store, with `__float2bfloat16`.
//   * there is no batch dimension.  Rows are tokens (T).  Multiple sequences
//     are packed: the caller passes `slot[T]` (sequence id) and `pos[T]`
//     (0-based position of the row inside its own sequence).
//   * `extern "C" int ty_qsa_xxx(..., void* stream)` returns 0 on success or a
//     non-zero `cudaError_t`.  Launches are asynchronous; no synchronisation.
//
// ---------------------------------------------------------------------------
// Cache layouts (the Rust host must match these exactly)
// ---------------------------------------------------------------------------
//   compressed indexer keys, one row per compression group
//       bf16  idx_k_cache  [S][max_groups][D_idx]
//              group g holds the mean-pooled, k_layernorm'ed and RoPE'd key of
//              the tokens with rank [g*compress_ratio, (g+1)*compress_ratio).
//              A group whose tokens are not all present yet ("incomplete") is
//              stored as well and overwritten when it completes; it is never
//              selected for scoring.
//
//   the "tail": the raw (un-normalised, un-RoPE'd) indexer keys of the tokens
//   that do not yet fill a complete group
//       bf16  idx_tail_k   [S][compress_ratio][D_idx]
//       int32 idx_tail_pos [S][compress_ratio]     position of each tail token
//       int32 idx_tail_len [S]                      number of valid tail tokens
//       int32 idx_ngroups  [S]                      number of completed groups
//
//   main attention KV cache (shared with the other layers' kernels)
//       bf16  k_cache [S][max_len][Hkv][D]
//       bf16  v_cache [S][max_len][Hkv][D]
//       int32 kv_len  [S]                           == pos+1 of the last token
//
// ---------------------------------------------------------------------------
// Workspace
// ---------------------------------------------------------------------------
//   `ty_qsa_indexer` needs T*max_groups fp32 (the per-row group scores) plus
//   3*S int32 (row_begin / row_len / first position per slot).  Call
//   `ty_qsa_indexer_workspace()` for the exact byte count.  No other entry
//   point needs a workspace.
//
// ---------------------------------------------------------------------------
// Assumptions
// ---------------------------------------------------------------------------
//   * `pos[t]` is the 0-based position of row t *inside its own sequence* and
//     the rows of one sequence are contiguous in t and ordered by position.
//     The indexer's "rank" (the index of a token inside the sequence) is then
//     identical to `pos`.
//   * `compress_ratio` is even and `rotary_dim` is even.

#define PDL_GROUP 16
#include "tenyak_api.h"
#include "tenyak_pdl.cuh"
#include "ty_common.cuh"
#include "ty_mma.cuh"
#include "tenyak_kvq.cuh"
#include "tenyak_qsa_common.cuh"
#include "tenyak_qsa_select.h"
#include <cmath>
#include <cstdint>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <iterator>
#include <vector>

__device__ __forceinline__ float to_f(bf16 v) { return ty_to_f(v); }
__device__ __forceinline__ bf16 to_b(float v) { return ty_to_b(v); }

// Explicit round-to-nearest fp64 ops: they keep the kernel bit-identical to
// the host reference, whose compiler cannot contract `a*b + c` into an FMA.
__device__ __forceinline__ double ty_dmul(double a, double b) { return __dmul_rn(a, b); }
__device__ __forceinline__ double ty_dadd(double a, double b) { return __dadd_rn(a, b); }

// explicit round-to-nearest helpers: they keep the RoPE bit-identical to the
// host reference (whose compiler does not contract mul+add into an FMA).
__device__ __forceinline__ float rmul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float radd(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float rsub(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ float ty_rsqrt(float x) { return __fdiv_rn(1.0f, __fsqrt_rn(x)); }

// ===========================================================================
// 1. RMSNorm over head_dim, with (1 + w)
// ===========================================================================
//
//   out[t,h,:] = bf16( x[t,h,:] * rsqrt(mean(x^2)+eps) * (1 + w) )
//
// The sum of squares is accumulated in fp64 so that the result does not depend
// on the reduction order (the squares of bf16 values are exact in fp32 and
// their sum is exact in fp64 for any realistic dynamic range).

__global__ void k_qsa_norm_heads(const bf16 *__restrict__ x, const bf16 *__restrict__ w,
                                 bf16 *__restrict__ out, int rows, int D, float eps) {
    pdl_trigger();
    pdl_wait_launder(x, w, out);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int row = blockIdx.x * warps_per_block + warp;
    if (row >= rows) return;

    const bf16 *xr = x + (size_t)row * D;
    bf16 *orow = out + (size_t)row * D;

    double acc = 0.0;
    for (int i = lane; i < D; i += 32) {
        const double v = (double)to_f(xr[i]);
        acc = ty_dadd(acc, ty_dmul(v, v));
    }
    for (int off = 16; off > 0; off >>= 1) acc = ty_dadd(acc, __shfl_xor_sync(0xffffffffu, acc, off));

    const float inv = (float)(1.0 / sqrt(acc / (double)D + (double)eps));
    for (int i = lane; i < D; i += 32) {
        const float v = to_f(xr[i]) * inv;
        const float wv = to_f(w[i]);
        orow[i] = to_b(v * (1.0f + wv));
    }
}

extern "C" int ty_qsa_norm_heads(const void *x, const void *w, void *out, int T, int H,
                                 int D, float eps, void *stream) {
    const int rows = T * H;
    if (rows <= 0) return 0;
    const int threads = 256;
    const int wpb = threads / 32;
    launch_pdl(k_qsa_norm_heads, dim3((rows + wpb - 1) / wpb), dim3(threads), 0, (cudaStream_t)((cudaStream_t)stream), (const bf16 *)x, (const bf16 *)w, (bf16 *)out, rows, D, eps);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ===========================================================================
// 2. partial RoPE (rotate_half convention) on q and k
// ===========================================================================
//
//   out[i]      = x[i]*cos[i] - x[i+half]*sin[i]              (i <  half)
//   out[i+half] = x[i+half]*cos[i+half] + x[i]*sin[i+half]
//   out[i]      = x[i]                                        (i >= rotary_dim)
//
// half = rotary_dim/2.  cos/sin are looked up in the host-provided fp32 table
// at row `pos[t]`; the angles are never recomputed here.

__global__ void k_qsa_rope(const bf16 *__restrict__ x, bf16 *__restrict__ out,
                            const float *__restrict__ cos_tab,
                            const float *__restrict__ sin_tab, const int *__restrict__ pos,
                            int T, int H, int D, int rotary_dim) {
    pdl_trigger();
    pdl_wait_launder(x, out, cos_tab, sin_tab, pos);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int r = blockIdx.x * warps_per_block + warp;
    if (r >= T * H) return;

    const int t = r / H;
    const bf16 *xr = x + (size_t)r * D;
    bf16 *orow = out + (size_t)r * D;

    const float *cs = cos_tab + (size_t)pos[t] * rotary_dim;
    const float *sn = sin_tab + (size_t)pos[t] * rotary_dim;
    const int half = rotary_dim >> 1;

    if (lane < half) {
        const float c0 = cs[lane], s0 = sn[lane];
        const float c1 = cs[lane + half], s1 = sn[lane + half];
        const float x0 = to_f(xr[lane]), x1 = to_f(xr[lane + half]);
        orow[lane] = to_b(rsub(rmul(x0, c0), rmul(x1, s0)));
        orow[lane + half] = to_b(radd(rmul(x1, c1), rmul(x0, s1)));
    }
    for (int i = rotary_dim + lane; i < D; i += 32) orow[i] = xr[i];
}

extern "C" int ty_qsa_rope_qk(void *q, void *k, const float *cos_tab,
                              const float *sin_tab, const int *pos, int T, int Hq, int Hkv,
                              int D, int rotary_dim, void *stream) {
    const int threads = 256;
    const int wpb = threads / 32;
    if (T > 0 && Hq > 0) {
        launch_pdl(k_qsa_rope, dim3((T * Hq + wpb - 1) / wpb), dim3(threads), 0, (cudaStream_t)((cudaStream_t)stream), (const bf16 *)q, (bf16 *)q, cos_tab, sin_tab, pos, T, Hq, D, rotary_dim);
        TY_CHECK(cudaGetLastError());
    }
    if (T > 0 && Hkv > 0) {
        launch_pdl(k_qsa_rope, dim3((T * Hkv + wpb - 1) / wpb), dim3(threads), 0, (cudaStream_t)((cudaStream_t)stream), (const bf16 *)k, (bf16 *)k, cos_tab, sin_tab, pos, T, Hkv, D, rotary_dim);
        TY_CHECK(cudaGetLastError());
    }
    return 0;
}

// q_proj emits [T, H, 2*D]: query first, gate second.  The query half is
// normalised and rotated straight out of it into `out` [T, H, D] -- the
// arithmetic of k_split_halves + k_qsa_norm_heads + k_qsa_rope, bit for bit
// (the normalised row goes through shared memory as bf16, exactly what the
// rope kernel would have read) -- and the gate half stays where it is for the
// attention epilogue.  One warp per (row, head).
__global__ void k_qsa_q_prep(const bf16 *__restrict__ x, const bf16 *__restrict__ w,
                             bf16 *__restrict__ out, const float *__restrict__ cos_tab,
                             const float *__restrict__ sin_tab, const int *__restrict__ pos,
                             int T, int H, int D, int rotary_dim, float eps) {
    extern __shared__ bf16 qp_sh[];
    pdl_trigger();
    pdl_wait_launder(x, w, out, cos_tab, sin_tab, pos);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= T * H) return;
    const int t = r / H;
    const bf16 *xr = x + (size_t)r * 2 * D;
    bf16 *nr = qp_sh + (size_t)warp * D;
    bf16 *orow = out + (size_t)r * D;
    double acc = 0.0;
    for (int i = lane; i < D; i += 32) {
        const double v = (double)to_f(xr[i]);
        acc = ty_dadd(acc, ty_dmul(v, v));
    }
    for (int off = 16; off > 0; off >>= 1) acc = ty_dadd(acc, __shfl_xor_sync(0xffffffffu, acc, off));
    const float inv = (float)(1.0 / sqrt(acc / (double)D + (double)eps));
    for (int i = lane; i < D; i += 32) {
        const float v = to_f(xr[i]) * inv;
        nr[i] = to_b(v * (1.0f + to_f(w[i])));
    }
    __syncwarp();
    const float *cs = cos_tab + (size_t)pos[t] * rotary_dim;
    const float *sn = sin_tab + (size_t)pos[t] * rotary_dim;
    const int half = rotary_dim >> 1;
    if (lane < half) {
        const float c0 = cs[lane], s0 = sn[lane];
        const float c1 = cs[lane + half], s1 = sn[lane + half];
        const float x0 = to_f(nr[lane]), x1 = to_f(nr[lane + half]);
        orow[lane] = to_b(rsub(rmul(x0, c0), rmul(x1, s0)));
        orow[lane + half] = to_b(radd(rmul(x1, c1), rmul(x0, s1)));
    }
    for (int i = rotary_dim + lane; i < D; i += 32) orow[i] = nr[i];
}

extern "C" int ty_qsa_q_prep(const void *x, const void *w, void *out, const float *cos_tab,
                             const float *sin_tab, const int *pos, int T, int H, int D,
                             int rotary_dim, float eps, void *stream) {
    const int rows = T * H;
    if (rows <= 0) return 0;
    if (rotary_dim > 64 || rotary_dim > D || (rotary_dim & 1)) return -1;
    const int threads = 256, wpb = threads / 32;
    launch_pdl(k_qsa_q_prep, dim3((rows + wpb - 1) / wpb), dim3(threads),
               (size_t)wpb * D * sizeof(bf16), (cudaStream_t)stream, (const bf16 *)x,
               (const bf16 *)w, (bf16 *)out, cos_tab, sin_tab, pos, T, H, D, rotary_dim, eps);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// out[r, d] = bf16(out[r, d] * bf16(sigmoid(gate[r * gate_ld + d]))): the
// k_sigmoid + k_mul pair on a gate read in place from q_proj's output.
__global__ void k_qsa_gate_strided(bf16 *__restrict__ out, const bf16 *__restrict__ gate,
                                   int rows, int D, int gate_ld) {
    pdl_trigger();
    pdl_wait_launder(out, gate);
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * D) return;
    const size_t r = i / D, d = i - r * D;
    const bf16 sg = to_b(1.f / (1.f + expf(-to_f(gate[r * gate_ld + d]))));
    out[i] = to_b(to_f(out[i]) * to_f(sg));
}

// ===========================================================================
// 3. the QSA indexer
// ===========================================================================

// ---- 3a: per-slot bookkeeping ---------------------------------------------

__global__ void k_qsa_slot_map(const int *__restrict__ slot, const int *__restrict__ pos,
                                int T, int S, int *__restrict__ row_begin,
                                int *__restrict__ row_len, int *__restrict__ p0) {
    pdl_trigger();
    pdl_wait_launder(slot, pos, row_begin, row_len, p0);
    for (int s = threadIdx.x; s < S; s += blockDim.x) {
        row_len[s] = 0;
        row_begin[s] = INT_MAX;
    }
    __syncthreads();
    for (int t = threadIdx.x; t < T; t += blockDim.x) atomicAdd(&row_len[slot[t]], 1);
    __syncthreads();
    // The rows of one slot are contiguous; the first row of a slot is the one
    // whose predecessor belongs to another slot.
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const int s = slot[t];
        if (t == 0 || slot[t - 1] != s) atomicMin(&row_begin[s], t);
    }
    __syncthreads();
    for (int s = threadIdx.x; s < S; s += blockDim.x) {
        const int rb = row_begin[s];
        p0[s] = (rb == INT_MAX) ? 0 : pos[rb];
    }
}

// ---- 3b: pooling ----------------------------------------------------------
//
// one block per (slot, group).  The block gathers the `compress_ratio` raw keys
// of the group (from the persistent tail and/or from the incoming rows),
// mean-pools them, applies k_layernorm and the group-start RoPE and stores the
// result in idx_k_cache.

__global__ void k_qsa_pool(const bf16 *__restrict__ qk_raw, const bf16 *__restrict__ k_norm_w,
                            const float *__restrict__ cos_tab,
                            const float *__restrict__ sin_tab,
                            const bf16 *__restrict__ idx_tail_k,
                            bf16 *__restrict__ idx_k_cache, const int *__restrict__ row_begin,
                            const int *__restrict__ row_len, const int *__restrict__ p0,
                            const int *__restrict__ idx_ngroups,
                            const int *__restrict__ idx_tail_len,
                            const int *__restrict__ rpos, const int *__restrict__ idx_tail_pos,
                            int Hq_idx, int Hkv_idx,
                            int D_idx, int rotary_dim, int compress_ratio, int max_groups,
                            float eps) {
    pdl_trigger();
    pdl_wait_launder(qk_raw, k_norm_w, cos_tab, sin_tab, idx_tail_k, idx_k_cache, row_begin, row_len, p0, idx_ngroups, idx_tail_len, rpos, idx_tail_pos);
    extern __shared__ char smem_raw[];
    const int slot_id = blockIdx.y;
    const int ng = idx_ngroups[slot_id];
    const int rb = row_begin[slot_id];
    const int rl = row_len[slot_id];
    if (rl <= 0) return;

    const int p_first = p0[slot_id];
    const int p_last = p_first + rl - 1;
    const int g = ng + blockIdx.x;
    if (g > p_last / compress_ratio) return;

    float *m_sh = (float *)smem_raw;             // D_idx floats
    bf16 *n_sh = (bf16 *)(m_sh + D_idx);         // D_idx bf16 (normalised)
    double *s_red = (double *)(n_sh + D_idx);    // 32 doubles (block reduction scratch)
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int nwarps = nthreads >> 5;

    const size_t qkv_dim = (size_t)(Hq_idx + Hkv_idx) * D_idx;
    const bf16 *k_base = qk_raw + (size_t)Hq_idx * D_idx; // k part of a row

    // --- mean of the group's raw keys (per dimension) ---
    for (int d = tid; d < D_idx; d += nthreads) m_sh[d] = 0.f;
    __syncthreads();
    for (int i = 0; i < compress_ratio; ++i) {
        const int p = g * compress_ratio + i;
        const bf16 *src = nullptr;
        if (p < p_first) {
            src = idx_tail_k + ((size_t)slot_id * compress_ratio + (p - ng * compress_ratio)) * D_idx;
        } else if (p <= p_last) {
            src = k_base + (size_t)(rb + (p - p_first)) * qkv_dim;
        }
        if (src) {
            for (int d = tid; d < D_idx; d += nthreads) m_sh[d] += to_f(src[d]);
        }
    }
    __syncthreads();
    for (int d = tid; d < D_idx; d += nthreads) m_sh[d] = to_f(to_b(m_sh[d] * (1.0f / (float)compress_ratio)));
    __syncthreads();

    // --- RMSNorm over D_idx (fp64 accumulation) ---
    double acc = 0.0;
    for (int d = tid; d < D_idx; d += nthreads) {
        const double v = (double)m_sh[d];
        acc = ty_dadd(acc, ty_dmul(v, v));
    }
    for (int off = 16; off > 0; off >>= 1) acc = ty_dadd(acc, __shfl_xor_sync(0xffffffffu, acc, off));
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        double t = (lane < nwarps) ? s_red[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) t = ty_dadd(t, __shfl_xor_sync(0xffffffffu, t, off));
        if (lane == 0) s_red[0] = t;
    }
    __syncthreads();
    acc = s_red[0];
    const float inv = (float)(1.0 / sqrt(acc / (double)D_idx + (double)eps));

    // --- scale by (1 + w); upstream rounds to bf16 here ---
    for (int d = tid; d < D_idx; d += nthreads) {
        const float v = m_sh[d] * inv;
        n_sh[d] = to_b(v * (1.0f + to_f(k_norm_w[d])));
    }
    __syncthreads();

    // --- RoPE with the group-start token's rotary row ---
    // That row is the group start's position for text; under M-RoPE (after an
    // image) it is whatever row the forward gave that token, which the tail
    // keeps for a group that started in an earlier call.
    const int half = rotary_dim >> 1;
    const int gpos = g * compress_ratio;
    const int grow = gpos < p_first ? idx_tail_pos[(size_t)slot_id * compress_ratio + (gpos - ng * compress_ratio)]
                                    : rpos[rb + (gpos - p_first)];
    const float *cs = cos_tab + (size_t)grow * rotary_dim;
    const float *sn = sin_tab + (size_t)grow * rotary_dim;
    for (int d = tid; d < D_idx; d += nthreads) {
        if (d >= rotary_dim) {
            m_sh[d] = to_f(n_sh[d]);
        } else if (d < half) {
            const float x0 = to_f(n_sh[d]);
            const float x1 = to_f(n_sh[d + half]);
            m_sh[d] = to_f(to_b(rsub(rmul(x0, cs[d]), rmul(x1, sn[d]))));
        } else {
            const float x0 = to_f(n_sh[d - half]);
            const float x1 = to_f(n_sh[d]);
            m_sh[d] = to_f(to_b(radd(rmul(x1, cs[d]), rmul(x0, sn[d]))));
        }
    }
    __syncthreads();

    bf16 *crow = idx_k_cache + ((size_t)slot_id * max_groups + g) * D_idx;
    for (int d = tid; d < D_idx; d += nthreads) crow[d] = to_b(m_sh[d]);
}

// ---- 3c: tail bookkeeping --------------------------------------------------
//
// After the call the tail holds the raw keys of the tokens that do not fill a
// complete group.

__global__ void k_qsa_tail_update(const bf16 *__restrict__ qk_raw,
                                  bf16 *__restrict__ idx_tail_k,
                                  int *__restrict__ idx_tail_pos, int *__restrict__ idx_tail_len,
                                  int *__restrict__ idx_ngroups, const int *__restrict__ row_begin,
                                  const int *__restrict__ row_len, const int *__restrict__ p0,
                                  const int *__restrict__ rpos,
                                  int Hq_idx, int Hkv_idx, int D_idx, int compress_ratio) {
    pdl_trigger();
    pdl_wait_launder(qk_raw, idx_tail_k, idx_tail_pos, idx_tail_len, idx_ngroups, row_begin, row_len, p0, rpos);
    const int slot_id = blockIdx.x;
    const int rb = row_begin[slot_id];
    const int rl = row_len[slot_id];
    if (rl <= 0) return;

    const int ng = idx_ngroups[slot_id];
    const int p_first = p0[slot_id];
    const int p_last = p_first + rl - 1;
    const int new_ng = (p_last + 1) / compress_ratio;
    const int new_len = (p_last + 1) - new_ng * compress_ratio;

    const size_t qkv_dim = (size_t)(Hq_idx + Hkv_idx) * D_idx;
    const bf16 *k_base = qk_raw + (size_t)Hq_idx * D_idx;

    const int total = new_len * D_idx;
    for (int e = threadIdx.x; e < total; e += blockDim.x) {
        const int j = e / D_idx;
        const int d = e - j * D_idx;
        const int p = new_ng * compress_ratio + j;
        const bf16 *src;
        if (p < p_first)
            src = idx_tail_k + ((size_t)slot_id * compress_ratio + (p - ng * compress_ratio)) * D_idx;
        else
            src = k_base + (size_t)(rb + (p - p_first)) * qkv_dim;
        idx_tail_k[((size_t)slot_id * compress_ratio + j) * D_idx + d] = src[d];
    }
    // the rotary row of each tail token (its position for text): the pool
    // reads the first one when the group completes.  A tail token from an
    // earlier call stays at its own index (new_ng == ng then), so in place is
    // safe.
    for (int j = threadIdx.x; j < new_len; j += blockDim.x) {
        const int p = new_ng * compress_ratio + j;
        if (p >= p_first)
            idx_tail_pos[(size_t)slot_id * compress_ratio + j] = rpos[rb + (p - p_first)];
    }
    if (threadIdx.x == 0) {
        idx_tail_len[slot_id] = new_len;
        idx_ngroups[slot_id] = new_ng;
    }
}

// ---- 3d: scoring + selection ----------------------------------------------

// Normalise and RoPE one indexer query into `q_sh` (Hq_idx * D_idx floats).
//
// Split out of the scoring kernel because the scoring grid now has many blocks
// per query, and each of them needs the prepared query.  It is a handful of
// 128-wide rows, so recomputing it per block costs nothing next to the scan.
__device__ __forceinline__ void qsa_prepare_query(const bf16 *__restrict__ qk_raw,
                                                  const bf16 *__restrict__ q_norm_w,
                                                  const float *__restrict__ cos_tab,
                                                  const float *__restrict__ sin_tab,
                                                  float *__restrict__ q_sh,
                                                  float *__restrict__ inv_sh, int t, int p,
                                                  int Hq_idx, int D_idx, int rotary_dim,
                                                  float eps, int tid, int lane, int warp,
                                                  int nwarps) {
    const size_t qkv_dim = (size_t)(Hq_idx + 1) * D_idx; // Hq_idx + Hkv_idx(=1)
    for (int h = warp; h < Hq_idx; h += nwarps) {
        const bf16 *xr = qk_raw + ((size_t)t * qkv_dim + (size_t)h * D_idx);
        double acc = 0.0;
        for (int i = lane; i < D_idx; i += 32) {
            const double v = (double)to_f(xr[i]);
            acc = ty_dadd(acc, ty_dmul(v, v));
        }
        for (int off = 16; off > 0; off >>= 1) acc = ty_dadd(acc, __shfl_xor_sync(0xffffffffu, acc, off));
        if (lane == 0) inv_sh[h] = (float)(1.0 / sqrt(acc / (double)D_idx + (double)eps));
    }
    __syncthreads();
    for (int h = warp; h < Hq_idx; h += nwarps) {
        const bf16 *xr = qk_raw + ((size_t)t * qkv_dim + (size_t)h * D_idx);
        for (int i = lane; i < D_idx; i += 32) {
            const float v = to_f(xr[i]) * inv_sh[h];
            q_sh[(size_t)h * D_idx + i] = to_f(to_b(v * (1.0f + to_f(q_norm_w[i]))));
        }
    }
    __syncthreads();
    {
        const int half = rotary_dim >> 1;
        const float *cs = cos_tab + (size_t)p * rotary_dim;
        const float *sn = sin_tab + (size_t)p * rotary_dim;
        for (int h = warp; h < Hq_idx; h += nwarps) {
            for (int i = lane; i < half; i += 32) {
                const float x0 = q_sh[(size_t)h * D_idx + i];
                const float x1 = q_sh[(size_t)h * D_idx + i + half];
                q_sh[(size_t)h * D_idx + i] = to_f(to_b(rsub(rmul(x0, cs[i]), rmul(x1, sn[i]))));
                q_sh[(size_t)h * D_idx + i + half] =
                    to_f(to_b(radd(rmul(x1, cs[i + half]), rmul(x0, sn[i + half]))));
            }
        }
    }
    __syncthreads();
}

// Score one chunk of the visible groups for one query.
//
// Grid is (T, nchunks): one block per (query, group-chunk).  This is the fix
// for long-context decode.  The old kernel launched `<<<T, threads>>>` and did
// the whole group scan inside one block per query, so a decode step -- T = 1 --
// put a single block on a 48-SM GPU and scanned every group with it.  Decode
// then cost ~0.58 us per token of context, which extrapolates to well over half
// a second per token at 1M.  Splitting the scan over chunks puts the whole GPU
// on it.
//
// This is the oracle of every other scorer, bit for bit (`TENYAK_CHECK=qsa-selfcheck`, `qsaselcheck`),
// and the fallback for shapes without a tiled or decode instance; decode (T < 32)
// normally takes `k_qsa_score_dec`.  Do not change its arithmetic: it defines the scores.
__global__ void k_qsa_score(const bf16 *__restrict__ qk_raw, const bf16 *__restrict__ q_norm_w,
                            const bf16 *__restrict__ idx_k_cache,
                            const float *__restrict__ cos_tab,
                            const float *__restrict__ sin_tab, const int *__restrict__ slot,
                            const int *__restrict__ pos, const int *__restrict__ rpos,
                            float *__restrict__ scores,
                            int T, int Hq_idx, int Hkv_idx, int D_idx, int rotary_dim,
                            int compress_ratio, int max_groups, int nchunks, float eps) {
    pdl_trigger();
    pdl_wait_launder(qk_raw, q_norm_w, idx_k_cache, cos_tab, sin_tab, slot, pos, rpos, scores);
    extern __shared__ char smem_raw[];
    const int t = blockIdx.x;
    const int chunk_id = blockIdx.y;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int nwarps = nthreads >> 5;

    float *q_sh = (float *)smem_raw;
    float *inv_sh = q_sh + (size_t)Hq_idx * D_idx;

    const int s = slot[t];
    const int p = pos[t];
    qsa_prepare_query(qk_raw, q_norm_w, cos_tab, sin_tab, q_sh, inv_sh, t, rpos[t], Hq_idx, D_idx,
                      rotary_dim, eps, tid, lane, warp, nwarps);

    int cg = (p + 1) / compress_ratio;
    if (cg > max_groups) cg = max_groups;
    if (cg <= 0) return;

    const int per = (cg + nchunks - 1) / nchunks;
    const int g0 = chunk_id * per;
    const int g1 = min(cg, g0 + per);
    if (g0 >= g1) return;

    float *srow = scores + (size_t)t * max_groups;
    const bf16 *cache_base = idx_k_cache + (size_t)s * max_groups * D_idx;
    const int vd = D_idx / 32; // dims per lane (D_idx must be a multiple of 32)
    const float inv_sqrt_d = ty_rsqrt((float)D_idx);
    for (int g = g0 + warp; g < g1; g += nwarps) {
        const bf16 *kg = cache_base + (size_t)g * D_idx;
        float acc_score = 0.f;
        for (int h = 0; h < Hq_idx; ++h) {
            float a = 0.f;
            for (int j = 0; j < vd; ++j)
                a += q_sh[(size_t)h * D_idx + lane * vd + j] * to_f(kg[lane * vd + j]);
            for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
            acc_score += (a > 0.f) ? a : 0.f;
        }
        if (lane == 0) srow[g] = acc_score * inv_sqrt_d;
    }
}

// ---- 3d': tiled scoring ----------------------------------------------------
//
// `k_qsa_score` gives every query its own pass over the whole key set, so a
// prefill chunk of T queries reads T * G * 256 B of pooled keys -- 137 GB per
// layer at 1M context.  The key set is identical for every query in the chunk,
// so this kernel blocks over *queries* too: one block owns BQ = 8 warps * QP
// consecutive queries and a chunk of groups, stages 32 group keys in shared
// memory once, and reuses them across all BQ of its queries.  The key set is
// then read T/BQ times instead of T times.
//
// The per-(query, group) arithmetic is deliberately unchanged: one warp still
// reduces one D_idx-wide dot product per head with VD sequential FMAs per lane
// followed by a 32-lane butterfly, then relu-and-sums over the heads and scales
// by rsqrt(D_idx).  Only the source of the key bytes differs, so the scores are
// bit-identical to `k_qsa_score`.
//
// Write coalescing: the butterfly leaves the score in *every* lane, so instead
// of a 4-byte store from lane 0 the warp keeps a running `myval` selected by
// `lane == j` and stores 32 consecutive groups at the end of the tile.

// Read VD contiguous bf16 starting at `p` into floats.  `to_f` on a bf16 is
// exactly a 16-bit left shift, so this is bit-identical to VD scalar loads; it
// exists because the scalar form compiles to VD `LDS.U16` with a 2-way bank
// conflict (32 lanes at a VD*2-byte stride), which costs more than the FMAs it
// feeds.  VD is always a power of two in {1,2,4,8}.
template <int VD>
__device__ __forceinline__ void qsa_load_bf16_run(const bf16 *__restrict__ p, float *out) {
    if (VD == 1) {
        out[0] = to_f(p[0]);
    } else if (VD == 2) {
        const unsigned w = *(const unsigned *)p;
        out[0] = __uint_as_float((w & 0x0000ffffu) << 16);
        out[1] = __uint_as_float(w & 0xffff0000u);
    } else if (VD == 4) {
        const uint2 w = *(const uint2 *)p;
        out[0] = __uint_as_float((w.x & 0x0000ffffu) << 16);
        out[1] = __uint_as_float(w.x & 0xffff0000u);
        out[2] = __uint_as_float((w.y & 0x0000ffffu) << 16);
        out[3] = __uint_as_float(w.y & 0xffff0000u);
    } else {
        const uint4 w = *(const uint4 *)p;
        out[0] = __uint_as_float((w.x & 0x0000ffffu) << 16);
        out[1] = __uint_as_float(w.x & 0xffff0000u);
        out[2] = __uint_as_float((w.y & 0x0000ffffu) << 16);
        out[3] = __uint_as_float(w.y & 0xffff0000u);
        out[4] = __uint_as_float((w.z & 0x0000ffffu) << 16);
        out[5] = __uint_as_float(w.z & 0xffff0000u);
        out[6] = __uint_as_float((w.w & 0x0000ffffu) << 16);
        out[7] = __uint_as_float(w.w & 0xffff0000u);
    }
}

// Warp-local variant of `qsa_prepare_query`: prepares one query into a private
// `Hq_idx * D_idx` bf16 scratch row.  Every value it writes has already been
// rounded to bf16, so a bf16 scratch is lossless.  Each lane reads back exactly
// the dims it wrote itself in the RoPE pass, and the scale pass is separated
// from it by a `__syncwarp()`, so this is race-free for any `rotary_dim`.
__device__ __forceinline__ void qsa_prepare_query_warp(const bf16 *__restrict__ qk_raw,
                                                       const bf16 *__restrict__ q_norm_w,
                                                       const float *__restrict__ cos_tab,
                                                       const float *__restrict__ sin_tab,
                                                       bf16 *__restrict__ q_sh, int t, int p,
                                                       int Hq_idx, int D_idx, int rotary_dim,
                                                       float eps, int lane) {
    const size_t qkv_dim = (size_t)(Hq_idx + 1) * D_idx; // Hq_idx + Hkv_idx(=1)
    const bf16 *xr = qk_raw + (size_t)t * qkv_dim;
    for (int h = 0; h < Hq_idx; ++h) {
        const bf16 *row = xr + (size_t)h * D_idx;
        double acc = 0.0;
        for (int i = lane; i < D_idx; i += 32) {
            const double v = (double)to_f(row[i]);
            acc = ty_dadd(acc, ty_dmul(v, v));
        }
        for (int off = 16; off > 0; off >>= 1) acc = ty_dadd(acc, __shfl_xor_sync(0xffffffffu, acc, off));
        const float inv = (float)(1.0 / sqrt(acc / (double)D_idx + (double)eps));
        for (int i = lane; i < D_idx; i += 32) {
            const float v = to_f(row[i]) * inv;
            q_sh[(size_t)h * D_idx + i] = to_b(v * (1.0f + to_f(q_norm_w[i])));
        }
    }
    __syncwarp();
    const int half = rotary_dim >> 1;
    const float *cs = cos_tab + (size_t)p * rotary_dim;
    const float *sn = sin_tab + (size_t)p * rotary_dim;
    for (int h = 0; h < Hq_idx; ++h) {
        bf16 *qh = q_sh + (size_t)h * D_idx;
        for (int i = lane; i < half; i += 32) {
            const float x0 = to_f(qh[i]);
            const float x1 = to_f(qh[i + half]);
            qh[i] = to_b(rsub(rmul(x0, cs[i]), rmul(x1, sn[i])));
            qh[i + half] = to_b(radd(rmul(x1, cs[i + half]), rmul(x0, sn[i + half])));
        }
    }
    __syncwarp();
}

// HQ = Hq_idx, VD = D_idx / 32, QP = queries per warp.  Must be launched with
// exactly 256 threads (8 warps).
template <int HQ, int VD, int QP>
__global__ __launch_bounds__(256) void k_qsa_score_tiled(
    const bf16 *__restrict__ qk_raw, const bf16 *__restrict__ q_norm_w,
    const bf16 *__restrict__ idx_k_cache, const float *__restrict__ cos_tab,
    const float *__restrict__ sin_tab, const int *__restrict__ slot,
    const int *__restrict__ pos, const int *__restrict__ rpos, float *__restrict__ scores,
    int T, int D_idx, int rotary_dim, int compress_ratio, int max_groups, int nchunks, float eps) {
    constexpr int NW = 8;
    constexpr int NT = NW * 32;
    constexpr int BQ = NW * QP;
    constexpr int SG = 32; // groups per shared-memory key tile

    // The per-warp query scratch and the key tile have disjoint lifetimes, so
    // they share one union region; 32 ints follow it for the cgmax reduction.
    extern __shared__ char smem_raw[];
    const size_t q_bytes = (size_t)NW * HQ * D_idx * sizeof(bf16);
    const size_t k_bytes = (size_t)SG * D_idx * sizeof(bf16);
    const size_t un = q_bytes > k_bytes ? q_bytes : k_bytes;
    bf16 *q_sh = (bf16 *)smem_raw;
    bf16 *ktile = (bf16 *)smem_raw;
    int *red = (int *)(smem_raw + un);

    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int tbase = blockIdx.x * BQ;
    const int chunk_id = blockIdx.y;

    bf16 *q_sh_w = q_sh + (size_t)warp * HQ * D_idx;
    float q[QP][HQ][VD];
    int trow[QP], cgq[QP], srow[QP];
    bool tiled[QP];
    int cgmax = 0;
    int cgmax_blk = 0;

    const int s_blk = slot[min(tbase, T - 1)];
    for (int i = 0; i < QP; ++i) {
        const int t = tbase + warp * QP + i;
        trow[i] = t;
        cgq[i] = 0;
        srow[i] = s_blk;
        tiled[i] = false;
        if (t >= T) continue;
        const int p = pos[t];
        int c = (p + 1) / compress_ratio;
        if (c > max_groups) c = max_groups;
        cgq[i] = c;
        if (c > cgmax) cgmax = c;
        srow[i] = slot[t];
        tiled[i] = (srow[i] == s_blk);
        if (tiled[i] && c > cgmax_blk) cgmax_blk = c;
        qsa_prepare_query_warp(qk_raw, q_norm_w, cos_tab, sin_tab, q_sh_w, t, rpos[t], HQ, D_idx,
                               rotary_dim, eps, lane);
#pragma unroll
        for (int h = 0; h < HQ; ++h)
            qsa_load_bf16_run<VD>(q_sh_w + (size_t)h * D_idx + lane * VD, q[i][h]);
    }

    // block-wide max of the visible group count: rows of one slot are ordered
    // by position, but a block can straddle a slot boundary, so reduce both
    // overall cgmax and s_blk's own cgmax_blk (so pooled idx_k_cache for s_blk
    // is never staged past s_blk's backed pages).
    for (int off = 16; off > 0; off >>= 1) {
        cgmax = max(cgmax, __shfl_xor_sync(0xffffffffu, cgmax, off));
        cgmax_blk = max(cgmax_blk, __shfl_xor_sync(0xffffffffu, cgmax_blk, off));
    }
    if (lane == 0) {
        red[warp] = cgmax;
        red[NW + warp] = cgmax_blk;
    }
    __syncthreads();
    if (warp == 0) {
        int v = (lane < NW) ? red[lane] : 0;
        int vb = (lane < NW) ? red[NW + lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            v = max(v, __shfl_xor_sync(0xffffffffu, v, off));
            vb = max(vb, __shfl_xor_sync(0xffffffffu, vb, off));
        }
        // lane 0 writes only the two slots it read itself (red[0], red[NW]); red[1] would
        // overwrite what lane 1 just read, a cross-lane WAR that racecheck reports
        if (lane == 0) {
            red[0] = v;
            red[NW] = vb;
        }
    }
    __syncthreads();
    cgmax = red[0];
    cgmax_blk = red[NW];
    __syncthreads();
    if (cgmax <= 0) return;

    const int per = (cgmax + nchunks - 1) / nchunks;
    const int g0 = chunk_id * per;
    const int g1 = min(cgmax, g0 + per);
    if (g0 >= g1) return;

    const float inv_sqrt_d = ty_rsqrt((float)D_idx);
    const int dvec = D_idx >> 3; // bf16x8 per 128-bit load; D_idx % 8 == 0

    for (int gt = g0; gt < g1; gt += SG) {
        const int nt = min(SG, g1 - gt);
        // stage only groups visible to s_blk: rows of other slots read their own slot directly
        const int nt_blk = max(0, min(nt, cgmax_blk - gt));
        for (int e = tid; e < nt_blk * dvec; e += NT) {
            const int gg = e / dvec;
            const int dv = e - gg * dvec;
            *(uint4 *)(ktile + (size_t)gg * D_idx + (size_t)dv * 8) =
                *(const uint4 *)(idx_k_cache + ((size_t)s_blk * max_groups + gt + gg) * D_idx +
                                 (size_t)dv * 8);
        }
        __syncthreads();

        float myval[QP];
#pragma unroll
        for (int i = 0; i < QP; ++i) myval[i] = 0.f;

        for (int j = 0; j < nt; ++j) {
            const int g = gt + j;
#pragma unroll
            for (int i = 0; i < QP; ++i) {
                if (g >= cgq[i]) continue;
                float kd[VD];
                if (tiled[i]) {
                    qsa_load_bf16_run<VD>(ktile + (size_t)j * D_idx + lane * VD, kd);
                } else {
                    const bf16 *kg =
                        idx_k_cache + ((size_t)srow[i] * max_groups + g) * D_idx;
                    qsa_load_bf16_run<VD>(kg + lane * VD, kd);
                }
                float acc_score = 0.f;
#pragma unroll
                for (int h = 0; h < HQ; ++h) {
                    float a = 0.f;
#pragma unroll
                    for (int v = 0; v < VD; ++v) a += q[i][h][v] * kd[v];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        a += __shfl_xor_sync(0xffffffffu, a, off);
                    acc_score += (a > 0.f) ? a : 0.f;
                }
                if (lane == j) myval[i] = acc_score * inv_sqrt_d;
            }
        }

#pragma unroll
        for (int i = 0; i < QP; ++i) {
            const int g = gt + lane;
            if (lane < nt && g < cgq[i] && trow[i] < T)
                scores[(size_t)trow[i] * max_groups + g] = myval[i];
        }
        __syncthreads();
    }
}

// Tuning of the decode scorer (k_qsa_score_dec), fixed by the #130 sweep (UG 2 / 4 / 8, WAVES
// 1 / 2 / 3, MIN_PER 4 / 8 / 16, with and without the streaming key load and with the first loads
// issued before or after the query is prepared).
#define QSA_DEC_UG 4        // groups in flight per warp (2 and 8 are within noise of it)
#define QSA_DEC_WAVES 1     // waves of blocks over the machine's resident blocks (2 and 3 lose at short context)
#define QSA_DEC_MIN_PER 8   // fewest groups a warp is given before the grid stops growing

// ---- 3d'': decode scoring --------------------------------------------------
//
// `k_qsa_score` serves every launch with fewer than 32 rows: decode (T = 1), verify and the rows of
// several decoding streams.  At 512k context one call scans 131k groups x 256 B = 33.5 MB and ran at
// ~150 GB/s: each warp walks its groups one at a time, every key element is a scalar 2-byte load
// that the head loop reloads, the query comes from shared memory with a 4-way bank conflict, and
// lane 0 stores each score alone.  This kernel computes the same per-(row, group) value with the
// body of `k_qsa_score_tiled` and a different schedule:
//
//   * a lane's VD bf16 are ONE vector load (8 B at D = 128, a warp reads one group's 256 B in a
//     single coalesced instruction), and UG groups' loads are issued before any of them is used;
//   * the query is prepared exactly as `k_qsa_score` does (`qsa_prepare_query`) and then lives in
//     registers (`q[HQ][VD]`, the same floats), so the hot loop has no shared-memory reads; the
//     first key loads do not depend on it and fly while it is prepared;
//   * each warp takes one contiguous slice of the row's groups, scores it in tiles of 32 and stores
//     one coalesced 128 B row per tile;
//   * the grid is sized from the occupancy of this kernel, not from a minimum groups-per-block
//     knob, and a block whose groups are all past the row's live `cg` leaves before preparing the
//     query (the grid depends only on the pool's capacity, which keeps it graph-replay safe).
//
// What must not change is the arithmetic of one (row, group): per head, VD fused multiply-adds in
// order j = 0 .. VD-1 over the lane's own dims, then the xor butterfly 16, 8, 4, 2, 1, then ReLU
// and a sum over the heads in ascending order (`RevHeads` descends: the scorer check's negative
// control), then the multiply by rsqrt(D).  A 16 B load per lane would change the FMA chain and the
// butterfly tree, so it is not an option.  Which warp scores which group, how many are in flight and
// how the scores are stored are free, because no value ever combines two groups or two rows.
//
// HQ = Hq_idx, VD = D_idx / 32 (1 or 4), UG = groups in flight per warp.  256 threads (8 warps).

// One lane's VD bf16 of a group as raw words (VD * 2 bytes: one 2 B, or one 8 B, load).  The keys
// are read once per layer per step, so the load is streaming (`.cs`): it leaves the rest of L2
// alone.  Values are unaffected.
template <int VD>
__device__ __forceinline__ void qsa_dec_ld(const bf16 *__restrict__ p, unsigned *raw) {
    static_assert(VD == 1 || VD == 4, "no decode scorer instance for this D");
    if (VD == 1) {
        raw[0] = __ldcs((const unsigned short *)p);
    } else {
        const uint2 w = __ldcs((const uint2 *)p);
        raw[0] = w.x;
        raw[1] = w.y;
    }
}

// The same floats `qsa_load_bf16_run` yields: bf16 -> f32 is an exact shift.
template <int VD>
__device__ __forceinline__ void qsa_dec_unpack(const unsigned *raw, float *out) {
    if (VD == 1) {
        out[0] = __uint_as_float(raw[0] << 16);
    } else {
        out[0] = __uint_as_float((raw[0] & 0x0000ffffu) << 16);
        out[1] = __uint_as_float(raw[0] & 0xffff0000u);
        out[2] = __uint_as_float((raw[1] & 0x0000ffffu) << 16);
        out[3] = __uint_as_float(raw[1] & 0xffff0000u);
    }
}

template <int HQ, int VD, int UG, bool RevHeads = false>
__global__ __launch_bounds__(256) void k_qsa_score_dec(
    const bf16 *__restrict__ qk_raw, const bf16 *__restrict__ q_norm_w,
    const bf16 *__restrict__ idx_k_cache, const float *__restrict__ cos_tab,
    const float *__restrict__ sin_tab, const int *__restrict__ slot, const int *__restrict__ pos,
    const int *__restrict__ rpos, float *__restrict__ scores, int D_idx, int rotary_dim,
    int compress_ratio, int max_groups, float eps) {
    constexpr int NW = 8;
    constexpr int D = VD * 32;
    constexpr int RW = (VD == 1) ? 1 : 2; // raw words per group per lane
    pdl_trigger();
    pdl_wait_launder(qk_raw, q_norm_w, idx_k_cache, cos_tab, sin_tab, slot, pos, rpos, scores);
    extern __shared__ char smem_raw[];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;

    int cg = (pos[t] + 1) / compress_ratio;
    if (cg > max_groups) cg = max_groups;
    if (cg <= 0) return;
    const int nw_row = gridDim.y * NW;            // warps scoring this row
    const int per = (cg + nw_row - 1) / nw_row;   // groups per warp: one contiguous slice each
    if ((int)blockIdx.y * NW * per >= cg) return; // block-uniform: nothing of this row is here
    const int w = (int)blockIdx.y * NW + warp;
    const int gfirst = w * per;
    const int glimit = min(cg, gfirst + per);
    const bool work = gfirst < glimit;

    const bf16 *kbase = idx_k_cache + (size_t)slot[t] * max_groups * D_idx + lane * VD;
    // a step is UG groups [gb + j, gb + j + UG) of the tile [gb, gb + n); never read a group >= cg
    // (the pool's pages past a slot's backed range may be unmapped)
    int gb = gfirst, j = 0, n = work ? min(32, glimit - gfirst) : 0;
    unsigned raw[UG][RW];
    auto issue = [&](int gb_, int j_, int n_) {
#pragma unroll
        for (int u = 0; u < UG; ++u)
            if (j_ + u < n_) qsa_dec_ld<VD>(kbase + (size_t)(gb_ + j_ + u) * D_idx, raw[u]);
    };
    // the first loads do not depend on the query: they fly while it is prepared
    if (work) issue(gb, j, n);

    float *q_sh = (float *)smem_raw;
    float *inv_sh = q_sh + (size_t)HQ * D;
    qsa_prepare_query(qk_raw, q_norm_w, cos_tab, sin_tab, q_sh, inv_sh, t, rpos[t], HQ, D_idx,
                      rotary_dim, eps, tid, lane, warp, NW);

    if (!work) return;

    float q[HQ][VD];
#pragma unroll
    for (int h = 0; h < HQ; ++h)
#pragma unroll
        for (int v = 0; v < VD; ++v) q[h][v] = q_sh[h * D + lane * VD + v];

    float *srow = scores + (size_t)t * max_groups;
    const float inv_sqrt_d = ty_rsqrt((float)D_idx);
    float myval = 0.f;
    for (;;) {
#pragma unroll
        for (int u = 0; u < UG; ++u) {
            if (j + u < n) {
                float kd[VD];
                qsa_dec_unpack<VD>(raw[u], kd);
                float acc_score = 0.f;
#pragma unroll
                for (int hh = 0; hh < HQ; ++hh) {
                    // ascending head order; RevHeads descends (the scorer check's negative control)
                    const int h = RevHeads ? (HQ - 1 - hh) : hh;
                    float a = 0.f;
#pragma unroll
                    for (int v = 0; v < VD; ++v) a += q[h][v] * kd[v];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
                    acc_score += (a > 0.f) ? a : 0.f;
                }
                if (lane == j + u) myval = acc_score * inv_sqrt_d;
            }
        }
        if (j + UG >= n) { // the tile is done: one coalesced store of its scores
            if (lane < n) srow[gb + lane] = myval;
            myval = 0.f;
            gb += 32;
            j = 0;
            if (gb >= glimit) break;
            n = min(32, glimit - gb);
        } else {
            j += UG;
        }
        issue(gb, j, n); // the next step's loads, before the next step's arithmetic
    }
}

// Launch of k_qsa_score_dec, shared by `ty_qsa_indexer` and the `ty_qsa_score_rows` test entry so
// that the check runs the production grid.  The grid is `Rb` rows x `nblk` blocks with `nblk` from
// the kernel's occupancy: enough blocks for QSA_DEC_WAVES waves of the machine, never more than
// one block per QSA_DEC_MIN_PER groups of a warp.  It depends on the pool's capacity `cg_max` and
// `Rb` only, so it is the same in every replay of a CUDA graph.  Static per instantiation: two
// shapes differ in registers and shared memory, so they differ in occupancy.
template <int HQ, int VD, int UG, bool RevHeads>
static cudaError_t qsa_score_dec_launch_impl(const bf16 *qk_b, const bf16 *q_norm_w,
                                             const bf16 *idx_k_cache, const float *cos_tab,
                                             const float *sin_tab, const int *slot_b,
                                             const int *pos_b, const int *rpos_b, float *sc,
                                             int Rb, int D_idx, int rotary_dim,
                                             int compress_ratio, int max_groups, int cg_max,
                                             float eps, cudaStream_t st) {
    constexpr int NW = 8;
    const size_t smem = (size_t)HQ * D_idx * sizeof(float) + (size_t)(((HQ + 1) & ~1) * (int)sizeof(float));
    static int occ = -1, sms = 0;
    if (occ < 0) {
        int dev = 0, o = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, k_qsa_score_dec<HQ, VD, UG, RevHeads>, 256, smem);
        occ = std::max(1, o);
        sms = std::max(1, sms);
    }
    const int hi = std::max(1, (cg_max + NW * QSA_DEC_MIN_PER - 1) / (NW * QSA_DEC_MIN_PER));
    const int want = (occ * sms * QSA_DEC_WAVES + Rb - 1) / std::max(1, Rb);
    const int nblk = std::min(hi, std::max(1, want));
    return launch_pdl(k_qsa_score_dec<HQ, VD, UG, RevHeads>, dim3(Rb, nblk), dim3(256), smem, st,
                      qk_b, q_norm_w, idx_k_cache, cos_tab, sin_tab, slot_b, pos_b, rpos_b, sc,
                      D_idx, rotary_dim, compress_ratio, max_groups, eps);
}

// Is there a decode-scorer instance for this indexer shape?
static bool qsa_dec_shape_ok(int Hq_idx, int D_idx, int rotary_dim) {
    return Hq_idx == 4 && (D_idx == 32 || D_idx == 128) && rotary_dim <= D_idx;
}

// Launch the decode scorer; `*launched` is false (and nothing ran) for a shape with no instance.
// `rev_heads` is the check's negative control (D = 128 only).
static cudaError_t qsa_score_dec_launch(bool rev_heads, const bf16 *qk_b, const bf16 *q_norm_w,
                                        const bf16 *idx_k_cache, const float *cos_tab,
                                        const float *sin_tab, const int *slot_b, const int *pos_b,
                                        const int *rpos_b, float *sc, int Rb, int Hq_idx,
                                        int D_idx, int rotary_dim, int compress_ratio,
                                        int max_groups, int cg_max, float eps, cudaStream_t st,
                                        bool *launched) {
    *launched = qsa_dec_shape_ok(Hq_idx, D_idx, rotary_dim) && (!rev_heads || D_idx == 128);
    if (!*launched) return cudaSuccess;
#define TY_QSA_DEC_ARGS                                                                          \
    qk_b, q_norm_w, idx_k_cache, cos_tab, sin_tab, slot_b, pos_b, rpos_b, sc, Rb, D_idx,        \
        rotary_dim, compress_ratio, max_groups, cg_max, eps, st
    if (D_idx == 128) {
        if (rev_heads) return qsa_score_dec_launch_impl<4, 4, QSA_DEC_UG, true>(TY_QSA_DEC_ARGS);
        return qsa_score_dec_launch_impl<4, 4, QSA_DEC_UG, false>(TY_QSA_DEC_ARGS);
    }
    return qsa_score_dec_launch_impl<4, 1, QSA_DEC_UG, false>(TY_QSA_DEC_ARGS);
#undef TY_QSA_DEC_ARGS
}

// ------------------------------------------------------------ mma scoring
//
// k_qsa_score_tiled computes every (query, head, group) dot with FMAs and a
// 5-step shuffle reduction: ~2 TFLOP/s, 8 ms per layer at an 8192-row chunk.
// Here the dots are mma.sync.m16n8k16 (bf16 in, fp32 accumulate): a block
// owns 64 queries (16 per warp), stages 64 key groups at a time with
// cp.async (double buffered), and for each head h computes the 16 x 64 tile
// q_h . k^T; relu and the sum over heads happen in registers in head order
// 0..3, as upstream's `scores.relu().sum(dim=-2)`.  The products are exact
// in fp32 either way (bf16 x bf16), so only the fp32 summation order of the
// 128-wide dot differs from the FMA kernel -- upstream's own fp32 matmul has
// a third order.  The queries come prepared (rmsnorm + rope, the same
// arithmetic as the other scorers) from k_qsa_prep_q.
//
// A block whose rows span several sequences runs the key loop once per
// distinct slot and writes only that slot's rows.
#define QSM_BQ 64
#define QSM_KG 32  // 64 does not fit sm_121's 99 KB per block
#define QSM_BLOCK_TARGET 512  // blocks one score launch is split into, where the groups allow
#define QSM_HQ 4
#define QSM_D 128
#define QSM_QS (QSM_HQ * QSM_D + 8)  // query row stride (bf16), 16 B pad
#define QSM_KS (QSM_D + 8)           // key row stride (bf16), 16 B pad

__device__ __forceinline__ void qsm_ldsm_x4(uint32_t r[4], const bf16 *p) {
    ty_ldmatrix_x4(r[0], r[1], r[2], r[3], p);
}
__device__ __forceinline__ void qsm_mma(float c[4], const uint32_t a[4], const uint32_t b[2]) {
    ty_mma_m16n8k16_bf16(c, a, b[0], b[1]);
}
__device__ __forceinline__ void qsm_cp16(void *dst, const void *src, bool valid) {
    ty_cp_async_16(dst, src, valid);
}

// qprep[t, h, :] = the bf16 query k_qsa_score_tiled prepares in shared memory
// (qsa_prepare_query_warp: rmsnorm with the fp64 sum, then rope), one warp per
// (row, head).  Preparing inside the scorer serialised ~64 of these
// latency-bound chains per warp and was redone by every group split.
__global__ __launch_bounds__(QSM_HQ * 32) void k_qsa_prep_q(
    const bf16 *__restrict__ qk_raw, const bf16 *__restrict__ q_norm_w,
    const float *__restrict__ cos_tab, const float *__restrict__ sin_tab,
    const int *__restrict__ rpos, bf16 *__restrict__ qprep, int T, int rotary_dim, float eps) {
    __shared__ bf16 sh[QSM_HQ][QSM_D];
    pdl_trigger();
    pdl_wait_launder(qk_raw, q_norm_w, cos_tab, sin_tab, rpos, qprep);
    const int t = blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (t >= T) return;
    const bf16 *row = qk_raw + (size_t)t * (QSM_HQ + 1) * QSM_D + (size_t)h * QSM_D;
    bf16 *qh = sh[h];
    double acc = 0.0;
    for (int i = lane; i < QSM_D; i += 32) {
        const double v = (double)to_f(row[i]);
        acc = ty_dadd(acc, ty_dmul(v, v));
    }
    for (int off = 16; off > 0; off >>= 1) acc = ty_dadd(acc, __shfl_xor_sync(0xffffffffu, acc, off));
    const float inv = (float)(1.0 / sqrt(acc / (double)QSM_D + (double)eps));
    for (int i = lane; i < QSM_D; i += 32) {
        const float v = to_f(row[i]) * inv;
        qh[i] = to_b(v * (1.0f + to_f(q_norm_w[i])));
    }
    __syncwarp();
    const int half = rotary_dim >> 1;
    const int p = rpos[t];
    const float *cs = cos_tab + (size_t)p * rotary_dim;
    const float *sn = sin_tab + (size_t)p * rotary_dim;
    for (int i = lane; i < half; i += 32) {
        const float x0 = to_f(qh[i]);
        const float x1 = to_f(qh[i + half]);
        qh[i] = to_b(rsub(rmul(x0, cs[i]), rmul(x1, sn[i])));
        qh[i + half] = to_b(radd(rmul(x1, cs[i + half]), rmul(x0, sn[i + half])));
    }
    __syncwarp();
    bf16 *dst = qprep + ((size_t)t * QSM_HQ + h) * QSM_D;
    for (int i = lane; i < QSM_D; i += 32) dst[i] = qh[i];
}

template <bool WriteScores>
__global__ __launch_bounds__(128) void k_qsa_score_mma(
    const bf16 *__restrict__ qprep, const bf16 *__restrict__ idx_k_cache,
    const int *__restrict__ slot, const int *__restrict__ pos, float *__restrict__ scores,
    unsigned *__restrict__ tmax, const int *__restrict__ only_if_flag, int ntile_max, int T,
    int compress_ratio, int max_groups, int nchunks) {
    if (only_if_flag && *only_if_flag == 0) return;
    extern __shared__ __align__(16) unsigned char qsm_smem[];
    bf16 *sQ = (bf16 *)qsm_smem;                    // [BQ][QS]
    bf16 *sK = sQ + QSM_BQ * QSM_QS;                // [2][KG][KS]
    int *sRow = (int *)(sK + 2 * QSM_KG * QSM_KS);  // [BQ] slot of row (-1 past T)
    int *sCg = sRow + QSM_BQ;                       // [BQ] visible groups of row
    int *sSlots = sCg + QSM_BQ;                     // [BQ] distinct slots
    int *sNs = sSlots + QSM_BQ;                     // [1]
    // no early trigger: k_qsa_select's blocks would only sit on the SMs
    pdl_wait_launder(qprep, idx_k_cache, slot, pos, scores, tmax);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int tbase = blockIdx.x * QSM_BQ;

    for (int i = tid; i < QSM_BQ; i += 128) {
        const int t = tbase + i;
        int s = -1, c = 0;
        if (t < T) {
            s = slot[t];
            c = (pos[t] + 1) / compress_ratio;
            if (c > max_groups) c = max_groups;
        }
        sRow[i] = s;
        sCg[i] = c;
    }
    // the prepared queries (k_qsa_prep_q); rows past T are zero
    for (int c = tid; c < QSM_BQ * QSM_HQ * QSM_D / 8; c += 128) {
        const int i = c / (QSM_HQ * QSM_D / 8), ch = c % (QSM_HQ * QSM_D / 8);
        const int t = tbase + i;
        qsm_cp16(sQ + (size_t)i * QSM_QS + ch * 8,
                 qprep + (size_t)(t < T ? t : 0) * QSM_HQ * QSM_D + ch * 8, t < T);
    }
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    if (tid == 0) {
        int ns = 0;
        for (int i = 0; i < QSM_BQ; ++i) {
            const int s = sRow[i];
            if (s < 0) continue;
            bool seen = false;
            for (int j = 0; j < ns; ++j) seen |= (sSlots[j] == s);
            if (!seen) sSlots[ns++] = s;
        }
        *sNs = ns;
    }
    __syncthreads();
    const int ns = *sNs;
    const float inv_sqrt_d = ty_rsqrt((float)QSM_D);

    // this thread's two output rows (mma accumulator layout)
    const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    const int t0 = tbase + r0, t1 = tbase + r1;

    for (int si = 0; si < ns; ++si) {
        const int s = sSlots[si];
        int cgmax = 0;
        for (int i = 0; i < QSM_BQ; ++i)
            if (sRow[i] == s && sCg[i] > cgmax) cgmax = sCg[i];
        int per = (cgmax + nchunks - 1) / nchunks;
        // with tile maxima a block's range is whole 8-group tiles (and whole 32-group key tiles):
        // a score is a function of (query row, key) only, so rounding `per` up moves no value
        if (tmax) per = (per + QSM_KG - 1) & ~(QSM_KG - 1);
        const int g0 = blockIdx.y * per;
        const int g1 = min(cgmax, g0 + per);
        if (g0 >= g1) continue;  // uniform across the block
        const bool w0 = sRow[r0] == s, w1 = sRow[r1] == s;
        const int c0 = sCg[r0], c1 = sCg[r1];
        const bf16 *kbase = idx_k_cache + (size_t)s * max_groups * QSM_D;

        auto load_tile = [&](int gt, int buf) {
            bf16 *dst = sK + (size_t)buf * QSM_KG * QSM_KS;
            // KG groups x 16 chunks of 16 B, KG/8 per thread
#pragma unroll
            for (int i = 0; i < QSM_KG / 8; ++i) {
                const int c = i * 128 + tid;
                const int row = c >> 4, ch = c & 15;
                const bool ok = gt + row < g1;
                qsm_cp16(dst + row * QSM_KS + ch * 8,
                         kbase + (size_t)(ok ? gt + row : g0) * QSM_D + ch * 8, ok);
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };

        int buf = 0;
        load_tile(g0, 0);
        for (int gt = g0; gt < g1; gt += QSM_KG) {
            if (gt + QSM_KG < g1) {
                load_tile(gt + QSM_KG, buf ^ 1);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();
            const bf16 *kt = sK + (size_t)buf * QSM_KG * QSM_KS;
            float sum[QSM_KG / 8][4];
#pragma unroll
            for (int n = 0; n < QSM_KG / 8; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) sum[n][q] = 0.f;
#pragma unroll
            for (int h = 0; h < QSM_HQ; ++h) {
                float acc[QSM_KG / 8][4];
#pragma unroll
                for (int n = 0; n < QSM_KG / 8; ++n)
#pragma unroll
                    for (int q = 0; q < 4; ++q) acc[n][q] = 0.f;
#pragma unroll
                for (int ks = 0; ks < QSM_D / 16; ++ks) {
                    uint32_t af[4];
                    qsm_ldsm_x4(af, sQ + (size_t)(warp * 16 + (lane & 15)) * QSM_QS + h * QSM_D +
                                        ks * 16 + (lane >> 4) * 8);
#pragma unroll
                    for (int hb = 0; hb < QSM_KG / 16; ++hb) {
                        uint32_t bfr[4];
                        qsm_ldsm_x4(bfr, kt + (size_t)(hb * 16 + (lane & 7) + ((lane >> 4) << 3)) * QSM_KS +
                                             ks * 16 + ((lane >> 3) & 1) * 8);
                        const uint32_t b0[2] = {bfr[0], bfr[1]}, b1[2] = {bfr[2], bfr[3]};
                        qsm_mma(acc[2 * hb], af, b0);
                        qsm_mma(acc[2 * hb + 1], af, b1);
                    }
                }
#pragma unroll
                for (int n = 0; n < QSM_KG / 8; ++n)
#pragma unroll
                    for (int q = 0; q < 4; ++q) sum[n][q] += acc[n][q] > 0.f ? acc[n][q] : 0.f;
            }
#pragma unroll
            for (int n = 0; n < QSM_KG / 8; ++n) {
                const int g = gt + n * 8 + 2 * (lane & 3);
                unsigned m0 = 0u, m1 = 0u;  // this lane's maxima of the stored keys (0 never raises one)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if (w0 && g + j < g1 && g + j < c0) {
                        const float sv = sum[n][j] * inv_sqrt_d;
                        if constexpr (WriteScores) scores[(size_t)t0 * max_groups + g + j] = sv;
                        m0 = max(m0, fkey(sv));
                    }
                    if (w1 && g + j < g1 && g + j < c1) {
                        const float sv = sum[n][2 + j] * inv_sqrt_d;
                        if constexpr (WriteScores) scores[(size_t)t1 * max_groups + g + j] = sv;
                        m1 = max(m1, fkey(sv));
                    }
                }
                if (tmax) {
                    // the 8 groups of tile n sit in the 4 lanes of a quad: reduce over it (all lanes
                    // take the shuffles, never inside a branch)
                    m0 = max(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
                    m0 = max(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
                    m1 = max(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
                    m1 = max(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
                    const int g8 = gt + n * 8;
                    if ((lane & 3) == 0) {
                        if (w0 && g8 < g1 && g8 < c0) tmax[(size_t)t0 * ntile_max + (g8 >> 3)] = m0;
                        if (w1 && g8 < g1 && g8 < c1) tmax[(size_t)t1 * ntile_max + (g8 >> 3)] = m1;
                    }
                }
            }
            __syncthreads();  // the buffer is refilled next iteration
            buf ^= 1;
        }
    }
}

static inline size_t qsa_score_mma_smem() {
    return (size_t)QSM_BQ * QSM_QS * sizeof(bf16) + (size_t)2 * QSM_KG * QSM_KS * sizeof(bf16) +
           (size_t)(3 * QSM_BQ + 1) * sizeof(int);
}

// Lossless union-tile rescorer for QSA: packs 4 surviving 8-group tiles (= 32 groups = QSM_KG)
// per iteration for a 64-row single-slot query block and runs the exact same BF16 MMA as
// k_qsa_score_mma, writing scores only for (row, tile) pairs whose bit is set in union_masks.
__global__ __launch_bounds__(128) void k_qsa_rescore_union(
    const bf16 *__restrict__ qprep, const bf16 *__restrict__ idx_k_cache,
    const int *__restrict__ pos, const int *__restrict__ union_tiles,
    const unsigned long long *__restrict__ union_masks, const int *__restrict__ union_cnt,
    const int *__restrict__ union_slot, const int *__restrict__ overflow_flag,
    float *__restrict__ scores, int T, int compress_ratio, int max_groups, int ntile_max,
    int nchunks) {
    if (*overflow_flag != 0) return;
    const int qb = blockIdx.x;
    const int ucnt = union_cnt[qb];
    const int ugroups = (ucnt + 3) >> 2;
    if (ugroups <= 0) return;
    const int per = (ugroups + nchunks - 1) / nchunks;
    const int g_start = blockIdx.y * per;
    const int g_end = min(ugroups, g_start + per);
    if (g_start >= g_end) return;

    extern __shared__ __align__(16) unsigned char qsm_smem[];
    bf16 *sQ = (bf16 *)qsm_smem;
    bf16 *sK = sQ + QSM_BQ * QSM_QS;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int tbase = qb * QSM_BQ;
    for (int c = tid; c < QSM_BQ * QSM_HQ * QSM_D / 8; c += 128) {
        const int i = c / (QSM_HQ * QSM_D / 8), ch = c % (QSM_HQ * QSM_D / 8);
        const int t = tbase + i;
        qsm_cp16(sQ + (size_t)i * QSM_QS + ch * 8,
                 qprep + (size_t)(t < T ? t : 0) * QSM_HQ * QSM_D + ch * 8, t < T);
    }
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

    const int s = union_slot[qb];
    const bf16 *kbase = idx_k_cache + (size_t)s * max_groups * QSM_D;
    const int *utiles = union_tiles + (size_t)qb * ntile_max;
    const unsigned long long *umasks = union_masks + (size_t)qb * ntile_max;
    const float inv_sqrt_d = ty_rsqrt((float)QSM_D);

    const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    const int t0 = tbase + r0, t1 = tbase + r1;
    const int c0 = t0 < T ? min((pos[t0] + 1) / compress_ratio, max_groups) : 0;
    const int c1 = t1 < T ? min((pos[t1] + 1) / compress_ratio, max_groups) : 0;
    const unsigned long long bit0 = 1ull << r0;
    const unsigned long long bit1 = 1ull << r1;

    auto load_group = [&](int ug, int buf) {
        bf16 *dst = sK + (size_t)buf * QSM_KG * QSM_KS;
#pragma unroll
        for (int i = 0; i < QSM_KG / 8; ++i) {
            const int c = i * 128 + tid;
            const int row = c >> 4, ch = c & 15;
            const int ui = (ug << 2) + (row >> 3);
            const int grp = ui < ucnt ? ((utiles[ui] << 3) + (row & 7)) : max_groups;
            const bool ok = grp < max_groups;
            qsm_cp16(dst + row * QSM_KS + ch * 8, kbase + (size_t)(ok ? grp : 0) * QSM_D + ch * 8,
                     ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    int buf = 0;
    load_group(g_start, 0);
    for (int ug = g_start; ug < g_end; ++ug) {
        if (ug + 1 < g_end) {
            load_group(ug + 1, buf ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const bf16 *kt = sK + (size_t)buf * QSM_KG * QSM_KS;
        float sum[QSM_KG / 8][4];
#pragma unroll
        for (int n = 0; n < QSM_KG / 8; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) sum[n][q] = 0.f;
#pragma unroll
        for (int h = 0; h < QSM_HQ; ++h) {
            float acc[QSM_KG / 8][4];
#pragma unroll
            for (int n = 0; n < QSM_KG / 8; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[n][q] = 0.f;
#pragma unroll
            for (int ks = 0; ks < QSM_D / 16; ++ks) {
                uint32_t af[4];
                qsm_ldsm_x4(af, sQ + (size_t)(warp * 16 + (lane & 15)) * QSM_QS + h * QSM_D +
                                    ks * 16 + (lane >> 4) * 8);
#pragma unroll
                for (int hb = 0; hb < QSM_KG / 16; ++hb) {
                    uint32_t bfr[4];
                    qsm_ldsm_x4(bfr,
                                kt + (size_t)(hb * 16 + (lane & 7) + ((lane >> 4) << 3)) * QSM_KS +
                                    ks * 16 + ((lane >> 3) & 1) * 8);
                    const uint32_t b0[2] = {bfr[0], bfr[1]}, b1[2] = {bfr[2], bfr[3]};
                    qsm_mma(acc[2 * hb], af, b0);
                    qsm_mma(acc[2 * hb + 1], af, b1);
                }
            }
#pragma unroll
            for (int n = 0; n < QSM_KG / 8; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) sum[n][q] += acc[n][q] > 0.f ? acc[n][q] : 0.f;
        }
#pragma unroll
        for (int n = 0; n < QSM_KG / 8; ++n) {
            const int ui = (ug << 2) + n;
            if (ui >= ucnt) continue;
            const int m = utiles[ui];
            const unsigned long long rmask = umasks[m];
            const int g = (m << 3) + 2 * (lane & 3);
            const bool need0 = (t0 < T) && ((rmask & bit0) != 0ull);
            const bool need1 = (t1 < T) && ((rmask & bit1) != 0ull);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                if (need0 && g + j < c0)
                    scores[(size_t)t0 * max_groups + g + j] = sum[n][j] * inv_sqrt_d;
                if (need1 && g + j < c1)
                    scores[(size_t)t1 * max_groups + g + j] = sum[n][2 + j] * inv_sqrt_d;
            }
        }
        __syncthreads();
        buf ^= 1;
    }
}

// Deterministic top-k over the scores `k_qsa_score` wrote, one block per query.
//
// The threshold is found with three radix passes over the 32-bit score key
// (11 + 11 + 10 bits) instead of a 32-pass binary search.  The binary search
// re-read the whole score row once per bit, so at 1M context it moved
// 32 * 262144 * 4 B * 2048 queries = 68 GB per layer -- as much as the scoring
// it selects from.  Three histograms plus two collection passes is 6.4x less.
//
// `hist` needs QSA_HIST_BINS ints of shared memory; see `ty_qsa_indexer`.
__global__ void k_qsa_select(const int *__restrict__ slot, const int *__restrict__ pos,
                             float *__restrict__ scores, int *__restrict__ out_idx, int T,
                             int compress_ratio, int budget, int group_budget, int max_groups,
                             int idx_width, int npow2_pairs) {
    pdl_trigger();
    pdl_wait_launder(slot, pos, scores, out_idx);
    extern __shared__ char smem_raw[];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x; // must be 256: the bin prefix sum needs it
    const int lane = tid & 31, warp = tid >> 5;
    const int nwarps = nthreads >> 5;

    unsigned long long *pairs = (unsigned long long *)smem_raw;
    int *sw = (int *)(pairs + npow2_pairs);
    int *scan = sw + 32;
    int *cnt = scan + nthreads;
    int *hist = cnt + 1;

    const int p = pos[t];
    const int query_count = p + 1;
    int cg = query_count / compress_ratio;
    if (cg > max_groups) cg = max_groups;
    float *srow = scores + (size_t)t * max_groups;

    const int k_sel = min(group_budget, cg);
    if (k_sel > 0) {
        // Warp-uniform chunks and a warp-uniform trip count, so every lane of
        // the warp reaches `__match_any_sync` with a full mask.
        const int chunk = (cg + nwarps - 1) / nwarps;
        const int lo = warp * chunk;
        const int hi = min(cg, lo + chunk);
        const int niter = (hi > lo) ? ((hi - lo + 31) >> 5) : 0;

        // ---- threshold: the k_sel-th largest key, 11 + 11 + 10 bits at a time
        unsigned v = 0u, vmask = 0u;
        int above = 0; // keys strictly greater than v in the bits decided so far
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
                // lanes that are out of range or outside the prefix take a
                // sentinel bin, so the whole warp still reaches the match; their
                // group leader does not add.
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
            // the largest bin whose exclusive prefix is <= total - need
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

        // ---- collect: everything above v, then the first `need` ties ----
        const int c_gt = above;
        const int need = k_sel - c_gt;
        // `need > 0` means ties at the threshold reach the k boundary, so the
        // tie-break decides which groups are selected.  The current rule is
        // traversal-order, not lowest-index, so a slab merge that used
        // lowest-index would pick a different set -- this counts how often that
        // would matter.
        int tie_local = 0;
        for (int g = lo + lane; g < hi; g += 32) tie_local += (fkey(srow[g]) == v) ? 1 : 0;
        const int tie_base = block_excl_scan(tie_local, scan, tid, nthreads);
        // `need > 0` is a tautology -- the radix search maintains `above < k_sel`,
        // so `need >= 1` for every row with `k_sel > 0`.  The quantity that
        // answers the question is `n_eq > need`: more groups tie at the
        // threshold than the tie-break takes, so the rule decides which one
        // survives.  `block_sum_int` contains `__syncthreads()`, so it must run
        // on every thread -- calling it under `tid == 0` is a divergent barrier
        // and deadlocks.
        const int n_eq = block_sum_int(tie_local, sw, nwarps, tid, lane, warp);

        if (tid == 0) *cnt = 0;
        __syncthreads();

        int written = 0;
        for (int g = lo + lane; g < hi; g += 32) {
            const unsigned key = fkey(srow[g]);
            if (key > v) {
                const int q = atomicAdd(cnt, 1);
                pairs[q] = ((unsigned long long)(~key) << 32) | (unsigned)g;
            } else if (key == v && tie_base + written < need) {
                pairs[c_gt + tie_base + written] =
                    ((unsigned long long)(~key) << 32) | (unsigned)g;
                ++written;
            }
        }
        __syncthreads();

        for (int i = tid; i < npow2_pairs; i += nthreads)
            if (i >= k_sel) pairs[i] = 0xffffffffffffffffull;
        __syncthreads();
        bitonic_sort_ull(pairs, npow2_pairs, tid, nthreads);
    }

    // ---- write out_idx ----------------------------------------------------
    int *orow = out_idx + (size_t)t * idx_width;
    for (int e = tid; e < idx_width; e += nthreads) {
        int val;
        if (k_sel > 0 && e < k_sel * compress_ratio) {
            const int g = (int)(pairs[e / compress_ratio] & 0xffffffffu);
            val = g * compress_ratio + (e % compress_ratio);
        } else if (e < budget) {
            val = -1;
        } else {
            const int tp = cg * compress_ratio + (e - budget);
            val = (tp < query_count) ? tp : -1;
        }
        orow[e] = val;
    }
}

// Reference implementation of the threshold search: the 32-pass binary search
// `k_qsa_select` replaced.  Kept so `TENYAK_CHECK=qsa-selfcheck` can prove the radix
// version picks the same groups, and as `TENYAK_CHECK=qsa-select=bsearch`.
__global__ void k_qsa_select_bsearch(const int *__restrict__ slot, const int *__restrict__ pos,
                                     float *__restrict__ scores, int *__restrict__ out_idx, int T,
                                     int compress_ratio, int budget, int group_budget,
                                     int max_groups, int idx_width, int npow2_pairs) {
    extern __shared__ char smem_raw[];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int nwarps = nthreads >> 5;

    unsigned long long *pairs = (unsigned long long *)smem_raw;
    int *sw = (int *)(pairs + npow2_pairs);
    int *scan = sw + 32;
    int *cnt = scan + nthreads;

    const int p = pos[t];
    const int query_count = p + 1;
    int cg = query_count / compress_ratio;
    if (cg > max_groups) cg = max_groups;
    float *srow = scores + (size_t)t * max_groups;

    const int k_sel = min(group_budget, cg);
    if (k_sel > 0) {
        const int chunk = (cg + nthreads - 1) / nthreads;
        const int lo = tid * chunk;
        const int hi = min(cg, lo + chunk);

        // binary search for the k_sel-th largest key.  The midpoint must be
        // computed without overflowing: `hi_u - lo_u + 1` wraps to 0 when
        // hi_u == 0xffffffff, which would freeze the search.
        unsigned lo_u = 0u, hi_u = 0xffffffffu;
        while (lo_u < hi_u) {
            const unsigned mid = lo_u + ((hi_u - lo_u) >> 1) + 1u;
            int cnt_local = 0;
            for (int g = lo; g < hi; ++g) cnt_local += (fkey(srow[g]) >= mid) ? 1 : 0;
            const int c = block_sum_int(cnt_local, sw, nwarps, tid, lane, warp);
            if (c >= k_sel) lo_u = mid; else hi_u = mid - 1u;
        }
        const unsigned v = lo_u;

        int c_gt = 0;
        for (int g = lo; g < hi; ++g) c_gt += (fkey(srow[g]) > v) ? 1 : 0;
        c_gt = block_sum_int(c_gt, sw, nwarps, tid, lane, warp);
        const int need = k_sel - c_gt; // number of "== v" entries to keep

        // ties must be the first `need` in index order -> per-thread counts + scan
        int tie_local = 0;
        for (int g = lo; g < hi; ++g) tie_local += (fkey(srow[g]) == v) ? 1 : 0;
        const int tie_base = block_excl_scan(tie_local, scan, tid, nthreads);

        if (tid == 0) *cnt = 0;
        __syncthreads();

        int written = 0;
        for (int g = lo; g < hi; ++g) {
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

        for (int i = tid; i < npow2_pairs; i += nthreads)
            if (i >= k_sel) pairs[i] = 0xffffffffffffffffull;
        __syncthreads();
        bitonic_sort_ull(pairs, npow2_pairs, tid, nthreads);
    }

    // ---- write out_idx ----------------------------------------------------
    int *orow = out_idx + (size_t)t * idx_width;
    for (int e = tid; e < idx_width; e += nthreads) {
        int val;
        if (k_sel > 0 && e < k_sel * compress_ratio) {
            const int g = (int)(pairs[e / compress_ratio] & 0xffffffffu);
            val = g * compress_ratio + (e % compress_ratio);
        } else if (e < budget) {
            val = -1;
        } else {
            const int tp = cg * compress_ratio + (e - budget);
            val = (tp < query_count) ? tp : -1;
        }
        orow[e] = val;
    }
}

// Launchers for tenyak_qsa_select.cu (the test entry and the dispatch there) and the
// `TENYAK_CHECK=qsa-select=legacy|bsearch` paths.
static inline size_t qsa_legacy_select_smem(int npow2_pairs) {
    return (size_t)npow2_pairs * sizeof(unsigned long long) +
           (size_t)(32 + 256 + 1 + QSA_HIST_BINS) * sizeof(int);
}
cudaError_t qsa_select_legacy_launch(const int *slot, const int *pos, float *scores, int *out_idx,
                                     int T, const QsaSelShape &sh, cudaStream_t st) {
    return launch_pdl(k_qsa_select, dim3(T), dim3(256), qsa_legacy_select_smem(sh.npow2_pairs), st,
                      slot, pos, scores, out_idx, T, sh.ratio, sh.budget, sh.group_budget,
                      sh.max_groups, sh.idx_width, sh.npow2_pairs);
}
cudaError_t qsa_select_bsearch_launch(const int *slot, const int *pos, float *scores, int *out_idx,
                                      int T, const QsaSelShape &sh, cudaStream_t st) {
    k_qsa_select_bsearch<<<T, 256, qsa_legacy_select_smem(sh.npow2_pairs), st>>>(
        slot, pos, scores, out_idx, T, sh.ratio, sh.budget, sh.group_budget, sh.max_groups,
        sh.idx_width, sh.npow2_pairs);
    return cudaGetLastError();
}

// Verification aid: run both scoring kernels over the same inputs and compare
// the fp32 scores bit for bit.  `TENYAK_CHECK=qsa-selfcheck=N` enables it; it costs a
// second T*max_groups buffer and a device->host copy, so it is debug-only.
static int qsa_selfcheck_left = -1;

// Attribution aid: `TENYAK_DEBUG=qsa-timing` wraps the indexer's three phases in
// cudaEvent timers and prints a running per-chunk split.  It synchronises
// inside the entry point, so it is for attribution only, never for a headline
// number.
static int qsa_timing = -1;
static int qsa_timing_calls = 0;
static double qsa_t_pool = 0.0, qsa_t_score = 0.0, qsa_t_select = 0.0;

// Bit-compare the scores of the visible groups only (the scorers never write g >= cg, so those
// bytes are stale or uninitialised); `-0.0` vs `+0.0` and NaN payloads count as differences.
static void qsa_selfcheck_compare(const float *ref, const float *got, int T, int max_groups,
                                  const int *hpos, int ratio) {
    size_t bad = 0, first = (size_t)-1, n = 0;
    double worst = 0.0;
    for (int t = 0; t < T; ++t) {
        int cg = (hpos[t] + 1) / ratio;
        if (cg > max_groups) cg = max_groups;
        const float *a = ref + (size_t)t * max_groups, *b = got + (size_t)t * max_groups;
        n += (size_t)cg;
        for (int g = 0; g < cg; ++g) {
            if (memcmp(a + g, b + g, sizeof(float)) != 0) {
                if (bad == 0) first = (size_t)t * max_groups + g;
                ++bad;
                const double d = std::fabs((double)a[g] - (double)b[g]);
                if (d > worst) worst = d;
            }
        }
    }
    if (bad == 0) {
        fprintf(stderr, "[tenyak] qsa selfcheck T=%d max_groups=%d: %zu scores BIT-IDENTICAL\n",
                T, max_groups, n);
    } else {
        fprintf(stderr,
                "[tenyak] qsa selfcheck T=%d max_groups=%d: %zu of %zu scores differ "
                "(first at row %zu group %zu, max |d| %.3e)\n",
                T, max_groups, bad, n, first / (size_t)max_groups, first % (size_t)max_groups,
                worst);
    }
}

static void qsa_selfcheck_compare_idx(const int *ref, const int *got, size_t n, int T,
                                      int idx_width) {
    size_t bad = 0, first = (size_t)-1;
    for (size_t i = 0; i < n; ++i) {
        if (ref[i] != got[i]) {
            if (bad == 0) first = i;
            ++bad;
        }
    }
    if (bad == 0) {
        fprintf(stderr, "[tenyak] qsa selfcheck T=%d width=%d: %zu selected indices IDENTICAL\n",
                T, idx_width, n);
    } else {
        fprintf(stderr,
                "[tenyak] qsa selfcheck T=%d width=%d: %zu of %zu selected indices differ "
                "(first at row %zu entry %zu: %d vs %d; the reference breaks ties by lowest index, "
                "the shipped select by its traversal order, so rows with n_eq > need differ by design: "
                "TENYAK_CHECK=qsa-exactcheck is the bit-exact oracle)\n",
                T, idx_width, bad, n, first / (size_t)idx_width, first % (size_t)idx_width,
                ref[first], got[first]);
    }
}

extern "C" int ty_qsa_indexer_workspace(int T, int S, int max_groups, size_t *bytes) {
    if (!bytes) return -1;
    *bytes = qsa_idx_layout(T, S, max_groups).total;
    return 0;
}

// The largest visible group count a pool of `max_groups` groups can hold.  It comes from the
// pool's capacity, not from the live position, so a launch grid sized from it is the same under
// CUDA-graph replay.
static int qsa_cg_max(int max_groups, int compress_ratio) {
    const int max_pos = (max_groups * compress_ratio) + 1;
    int cg_max = max_pos / compress_ratio;
    if (cg_max > max_groups) cg_max = max_groups;
    return cg_max;
}

// How many chunks to split each query's group scan into in a launch of the legacy scorer
// `k_qsa_score` (the fallback for shapes without a decode or tiled instance, and the SELFCHECK
// reference).
//
// A decode step is T = 1, so without chunking the whole scan runs in one
// block on a 48-SM GPU.  Aim for enough blocks to fill the machine several
// times over, but keep at least ~512 groups per block so the per-block
// query preparation stays amortised.
//
// The minimum is 64 groups per block (b05a4b6).  It was 512, which at decode
// left a 2048-group (8k-token) scan on 5 of 48 SMs: 75 us per layer; the query
// preparation it amortises is ~1 us.
static int qsa_legacy_score_chunks(int cg_max, int rows) {
    constexpr int gpb = 64;
    int nchunks = (cg_max + gpb - 1) / gpb;
    if (nchunks < 1) nchunks = 1;
    if (nchunks > 512) nchunks = 512;
    // With many queries already filling the machine, chunking buys less; cap
    // the grid so a 2048-token prefill chunk does not launch millions of blocks.
    const long long want_blocks = 4096;
    long long have = (long long)rows * nchunks;
    if (have > want_blocks && rows > 1) {
        int cap = (int)(want_blocks / rows);
        if (cap < 1) cap = 1;
        if (nchunks > cap) nchunks = cap;
    }
    return nchunks;
}

// `TENYAK_CHECK=qsa-exactcheck=N`: for the first N calls whose largest row position is
// at least `qsa-exactcheck-min-pos`, run the legacy scorer launch and the
// legacy select over the same inputs and compare `out_idx` byte for byte with
// what the production path wrote (and the production scores / tile maxima of the
// last row batch).  Debug only: it synchronises, and costs 2 x T*max_groups*4 B.
struct QsaExactCfg {
    int left = -1, minpos = 0, calls = 0;
    bool capture_noted = false;
};
static QsaExactCfg qsa_exact;

extern "C" int ty_qsa_indexer(const void *qk_raw, const void *q_norm_w,
                               const void *k_norm_w, const float *cos_tab,
                               const float *sin_tab, const int *slot, const int *pos,
                               const int *rope_pos,
                               void *idx_k_cache, void *idx_tail_k, int *idx_tail_pos,
                               int *idx_tail_len, int *idx_ngroups, int *out_idx,
                               void *workspace, size_t workspace_bytes, int T, int S,
                               int max_groups, int Hq_idx, int Hkv_idx, int D_idx,
                               int rotary_dim, int budget, int compress_ratio, float eps,
                               void *stream) {
    if (T <= 0) return 0;
    if (Hkv_idx != 1) return -1; // upstream squeezes the single indexer kv head
    // rotary rows: the positions, unless the caller has M-RoPE rows
    const int *rpos = rope_pos ? rope_pos : pos;
    if (D_idx % 32 != 0) return -1;
    if (compress_ratio % 2 != 0 || rotary_dim % 2 != 0) return -1;

    const int threads = 256;
    const int group_budget = budget / compress_ratio;
    const int npow2_pairs = npow2(group_budget > 0 ? group_budget : 1);
    // the selection sorts `group_budget` keys in shared memory
    if (npow2_pairs > QSA_MAX_NPOW2) return -1;
    const QsaSelEnv &senv = qsa_sel_env();
    const QsaIdxLayout L = qsa_idx_layout(T, S, max_groups);
    if (workspace_bytes < L.total) return -1;

    char *ws = (char *)workspace;
    int *row_begin = (int *)ws;
    int *row_len = row_begin + S;
    int *p0 = row_len + S;
    float *scores = (float *)(ws + L.off_scores);
    unsigned *tmax_ws = (unsigned *)(ws + L.off_tmax);
    void *sel_state = ws + L.off_sel;
    bf16 *qprep = (bf16 *)(ws + L.off_qprep);

    cudaStream_t st = (cudaStream_t)stream;

    if (qsa_timing < 0) {
        qsa_timing = ty_ns_get("TENYAK_DEBUG", "qsa-timing", nullptr, 0) ? 1 : 0;
    }
    std::vector<cudaEvent_t> evs;  // start, after pooling, then (scored, selected) per batch
    if (qsa_timing) {
        evs.resize(2);
        cudaEventCreate(&evs[0]);
        cudaEventCreate(&evs[1]);
        cudaEventRecord(evs[0], st);
    }

    launch_pdl(k_qsa_slot_map, dim3(1), dim3(256), 0, (cudaStream_t)(st), slot, pos, T, S, row_begin, row_len, p0);
    TY_CHECK(cudaGetLastError());

    // pooling: one block per (slot, group)
    const int max_g = (T + compress_ratio - 1) / compress_ratio + 1;
    const size_t pool_smem = (size_t)D_idx * sizeof(float) + (size_t)D_idx * sizeof(bf16) +
                             (size_t)32 * sizeof(double);
    dim3 pgrid(max_g, S);
    launch_pdl(k_qsa_pool, dim3(pgrid), dim3(threads), pool_smem, (cudaStream_t)(st), (const bf16 *)qk_raw, (const bf16 *)k_norm_w, cos_tab, sin_tab,
        (const bf16 *)idx_tail_k, (bf16 *)idx_k_cache, row_begin, row_len, p0, idx_ngroups,
        idx_tail_len, rpos, (const int *)idx_tail_pos, Hq_idx, Hkv_idx, D_idx, rotary_dim, compress_ratio, max_groups, eps);
    TY_CHECK(cudaGetLastError());

    launch_pdl(k_qsa_tail_update, dim3(S), dim3(256), 0, (cudaStream_t)(st), (const bf16 *)qk_raw, (bf16 *)idx_tail_k,
                                         idx_tail_pos, idx_tail_len, idx_ngroups, row_begin,
                                         row_len, p0, rpos, Hq_idx, Hkv_idx, D_idx, compress_ratio);
    TY_CHECK(cudaGetLastError());

    if (qsa_timing) cudaEventRecord(evs[1], st);

    // scoring, then selection
    const size_t q_bytes = (size_t)Hq_idx * D_idx * sizeof(float);
    const size_t inv_bytes = (size_t)(((Hq_idx + 1) & ~1) * (int)sizeof(float));
    const size_t score_smem = q_bytes + inv_bytes;
    const int idx_width = budget + compress_ratio - 1;
    QsaSelShape shape;
    shape.ratio = compress_ratio;
    shape.budget = budget;
    shape.group_budget = group_budget;
    shape.max_groups = max_groups;
    shape.idx_width = idx_width;
    shape.npow2_pairs = npow2_pairs;

    // The legacy scorer's chunking and the largest visible group count of the pool
    // (see qsa_legacy_score_chunks).
    const int cg_max = qsa_cg_max(max_groups, compress_ratio);
    auto score_chunks = [&](int rows) { return qsa_legacy_score_chunks(cg_max, rows); };

    // the scorer is chosen once, on the full T: a short last row batch must not switch to
    // another scorer (the mma scores differ from the FMA scorers' in the last bits)
    bool tiled_ok = (T >= 32) && (D_idx % 32 == 0) && (D_idx % 8 == 0) &&
                    (D_idx / 32 <= 8) && (rotary_dim <= D_idx) &&
                    (Hq_idx == 1 || Hq_idx == 2 || Hq_idx == 4 || Hq_idx == 8);
    // fewer than 32 rows (decode, verify, several decoding streams): the decode scorer, unless the
    // shape has no instance (then k_qsa_score)
    const bool dec_ok = !tiled_ok && qsa_dec_shape_ok(Hq_idx, D_idx, rotary_dim);

    if (qsa_selfcheck_left < 0) {
        char b[32];  // the largest validated value is 10 characters (0x7fffffff / 2147483647)
        qsa_selfcheck_left = ty_ns_get("TENYAK_CHECK", "qsa-selfcheck", b, sizeof b) ? atoi(b) : 0;
    }
    const bool mma_ok = tiled_ok && T >= QSM_BQ && Hq_idx == QSM_HQ &&
                        D_idx == QSM_D && rotary_dim <= D_idx;

    // which select: tile-max needs the mma scorer's tile maxima; multi-block is for few rows
    const bool bsearch = senv.mode == QSA_SEL_BSEARCH;
    const bool new_sel = senv.mode == QSA_SEL_AUTO || senv.mode == QSA_SEL_FORCE;
    const bool use_tm = new_sel && mma_ok && L.tm_reserved;
    const bool use_mb = new_sel && !mma_ok && T <= QSA_MB_MAX_T &&
                        (senv.mode == QSA_SEL_FORCE || max_groups >= QSA_MB_MIN_GROUPS);
    const char *path = bsearch ? "bsearch" : use_tm ? "tilemax" : use_mb ? "multiblock" : "legacy";
    const int R = L.R;
    const int nbatch = (T + R - 1) / R;
    unsigned *tmax = use_tm ? tmax_ws : nullptr;

    // ---- the scorers, over rows [t0, t0 + Rb) into `sc` (row 0 = row t0) ----
    static bool mattr = false;
    static bool mattr_tm = false;
    static bool mattr_rescore = false;
    auto score_rows = [&](float *sc, unsigned *tm, int t0, int Rb,
                          const int *only_if_flag = nullptr) -> cudaError_t {
        const int *slot_b = slot + t0, *pos_b = pos + t0, *rpos_b = rpos + t0;
        const bf16 *qk_b = (const bf16 *)qk_raw + (size_t)t0 * (Hq_idx + Hkv_idx) * D_idx;
        const int nchunks = score_chunks(Rb);
        dim3 sgrid(Rb, nchunks);
        if (mma_ok) {
            // 64 queries per block; split the groups so the grid is ~QSM_BLOCK_TARGET blocks
            const int nq = (Rb + QSM_BQ - 1) / QSM_BQ;
            int mchunk = (int)(((long long)QSM_BLOCK_TARGET + nq - 1) / nq);
            int max_mchunk = cg_max / QSM_KG;
            if (max_mchunk < 1) max_mchunk = 1;
            if (mchunk > max_mchunk) mchunk = max_mchunk;
            if (mchunk < 1) mchunk = 1;
            const size_t msmem = qsa_score_mma_smem();
            if (sc != nullptr) {
                if (!mattr) {
                    const cudaError_t e = cudaFuncSetAttribute(
                        k_qsa_score_mma<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                        (int)msmem);
                    if (e != cudaSuccess) return e;
                    mattr = true;
                }
                return launch_pdl(k_qsa_score_mma<true>, dim3(nq, mchunk), dim3(128), msmem,
                                  (cudaStream_t)(st),
                                  (const bf16 *)(qprep + (size_t)t0 * QSM_HQ * QSM_D),
                                  (const bf16 *)idx_k_cache, slot_b, pos_b, sc, tm, only_if_flag,
                                  L.ntile_max, Rb, compress_ratio, max_groups, mchunk);
            } else {
                if (!mattr_tm) {
                    const cudaError_t e = cudaFuncSetAttribute(
                        k_qsa_score_mma<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                        (int)msmem);
                    if (e != cudaSuccess) return e;
                    mattr_tm = true;
                }
                return launch_pdl(k_qsa_score_mma<false>, dim3(nq, mchunk), dim3(128), msmem,
                                  (cudaStream_t)(st),
                                  (const bf16 *)(qprep + (size_t)t0 * QSM_HQ * QSM_D),
                                  (const bf16 *)idx_k_cache, slot_b, pos_b, nullptr, tm, nullptr,
                                  L.ntile_max, Rb, compress_ratio, max_groups, mchunk);
            }
        }
        if (!tiled_ok) {
            if (dec_ok) {
                bool launched = false;
                const cudaError_t e = qsa_score_dec_launch(
                    false, qk_b, (const bf16 *)q_norm_w, (const bf16 *)idx_k_cache, cos_tab, sin_tab,
                    slot_b, pos_b, rpos_b, sc, Rb, Hq_idx, D_idx, rotary_dim, compress_ratio,
                    max_groups, cg_max, eps, st, &launched);
                if (launched) return e;
            }
            return launch_pdl(k_qsa_score, dim3(sgrid), dim3(threads), score_smem, (cudaStream_t)(st), qk_b,
                              (const bf16 *)q_norm_w, (const bf16 *)idx_k_cache, cos_tab, sin_tab, slot_b,
                              pos_b, rpos_b, sc, Rb, Hq_idx, Hkv_idx, D_idx, rotary_dim, compress_ratio,
                              max_groups, nchunks, eps);
        }
        // Tiled scoring.  BQ = 8 warps * 4 queries, so a 2048-token prefill chunk
        // is 64 query-blocks and the 67 MB key set at 1M is read 64 times
        // instead of 2048 times.  Chunk the groups so the grid fills the machine
        // several times over without starving a block of groups.
        const int BQ = 8 * 4;
        const int nq = (Rb + BQ - 1) / BQ;
        int tchunk = (int)(((long long)512 + nq - 1) / nq);
        int max_tchunk = cg_max / 64;
        if (max_tchunk < 1) max_tchunk = 1;
        if (tchunk > max_tchunk) tchunk = max_tchunk;
        if (tchunk > 512) tchunk = 512;
        if (tchunk < 1) tchunk = 1;

        const size_t tq_bytes = (size_t)8 * Hq_idx * D_idx * sizeof(bf16);
        const size_t tk_bytes = (size_t)32 * D_idx * sizeof(bf16);
        const size_t un = tq_bytes > tk_bytes ? tq_bytes : tk_bytes;
        const size_t tiled_smem = un + 32 * sizeof(int);
        dim3 tgrid(nq, tchunk);

#define TY_QSA_TILED(HQ_, VD_)                                                            \
    k_qsa_score_tiled<HQ_, VD_, 4><<<tgrid, threads, tiled_smem, st>>>(                   \
        qk_b, (const bf16 *)q_norm_w, (const bf16 *)idx_k_cache, cos_tab,                  \
        sin_tab, slot_b, pos_b, rpos_b, sc, Rb, D_idx, rotary_dim, compress_ratio, max_groups, \
        tchunk, eps)

        const int vd = D_idx / 32;
        bool launched = true;
        if (Hq_idx == 4) {
            switch (vd) {
            case 1: TY_QSA_TILED(4, 1); break;
            case 2: TY_QSA_TILED(4, 2); break;
            case 4: TY_QSA_TILED(4, 4); break;
            case 8: TY_QSA_TILED(4, 8); break;
            default: launched = false; break;
            }
        } else if (Hq_idx == 1) {
            switch (vd) {
            case 1: TY_QSA_TILED(1, 1); break;
            case 2: TY_QSA_TILED(1, 2); break;
            case 4: TY_QSA_TILED(1, 4); break;
            case 8: TY_QSA_TILED(1, 8); break;
            default: launched = false; break;
            }
        } else if (Hq_idx == 2) {
            switch (vd) {
            case 1: TY_QSA_TILED(2, 1); break;
            case 2: TY_QSA_TILED(2, 2); break;
            case 4: TY_QSA_TILED(2, 4); break;
            case 8: TY_QSA_TILED(2, 8); break;
            default: launched = false; break;
            }
        } else if (Hq_idx == 8) {
            switch (vd) {
            case 1: TY_QSA_TILED(8, 1); break;
            case 2: TY_QSA_TILED(8, 2); break;
            case 4: TY_QSA_TILED(8, 4); break;
            case 8: TY_QSA_TILED(8, 8); break;
            default: launched = false; break;
            }
        } else {
            launched = false;
        }
#undef TY_QSA_TILED
        if (launched) return cudaGetLastError();
        return launch_pdl(k_qsa_score, dim3(sgrid), dim3(threads), score_smem, (cudaStream_t)(st), qk_b,
                          (const bf16 *)q_norm_w, (const bf16 *)idx_k_cache, cos_tab, sin_tab, slot_b, pos_b,
                          rpos_b, sc, Rb, Hq_idx, Hkv_idx, D_idx, rotary_dim, compress_ratio, max_groups,
                          nchunks, eps);
    };

    // ---- the prepared queries of the mma scorer, once over all T rows ----
    if (mma_ok) {
        launch_pdl(k_qsa_prep_q, dim3(T), dim3(QSM_HQ * 32), 0, (cudaStream_t)(st),
                   (const bf16 *)qk_raw, (const bf16 *)q_norm_w, cos_tab, sin_tab, rpos, qprep, T,
                   rotary_dim, eps);
        TY_CHECK(cudaGetLastError());
    }

    // ---- debug references (qsa-selfcheck / qsa-exactcheck) ----
    float *ref_scores = nullptr;
    int *ref_idx = nullptr;
    // the reference is the legacy launch; the tiled / mma scorers (T >= 32) and the decode scorer
    // (T < 32) are compared against it, bit for bit
    bool selfcheck_run = (tiled_ok || dec_ok) && qsa_selfcheck_left > 0;
    if (selfcheck_run) {
        // it synchronises, which a stream under CUDA-graph capture cannot do
        static bool capture_noted = false;
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(st, &cs);
        if (cs != cudaStreamCaptureStatusNone) {
            if (!capture_noted) {
                fprintf(stderr, "[tenyak] qsa selfcheck: skipped under graph capture (set TENYAK_CHECK=graph-max-t=0)\n");
                capture_noted = true;
            }
            selfcheck_run = false;
        }
    }
    if (selfcheck_run) {
        --qsa_selfcheck_left;
        const size_t nb = (size_t)T * (size_t)max_groups * sizeof(float);
        const size_t ni = (size_t)T * (size_t)idx_width * sizeof(int);
        if (cudaMalloc((void **)&ref_scores, nb) != cudaSuccess ||
            cudaMalloc((void **)&ref_idx, ni) != cudaSuccess) {
            fprintf(stderr, "[tenyak] qsa selfcheck: cudaMalloc(%zu / %zu) failed\n", nb, ni);
            cudaFree(ref_scores);
            cudaFree(ref_idx);
            ref_scores = nullptr;
            ref_idx = nullptr;
            cudaGetLastError();
        } else {
            const int nchunks_t = score_chunks(T);
            launch_pdl(k_qsa_score, dim3(T, nchunks_t), dim3(threads), score_smem, (cudaStream_t)(st), (const bf16 *)qk_raw, (const bf16 *)q_norm_w, (const bf16 *)idx_k_cache, cos_tab,
                sin_tab, slot, pos, rpos, ref_scores, T, Hq_idx, Hkv_idx, D_idx, rotary_dim,
                compress_ratio, max_groups, nchunks_t, eps);
            TY_CHECK(cudaGetLastError());
            TY_CHECK(qsa_select_bsearch_launch(slot, pos, ref_scores, ref_idx, T, shape, st));
        }
    }
    if (qsa_exact.left < 0) {
        char b[32];  // the largest validated value is 10 characters (0x7fffffff / 2147483647)
        qsa_exact.left = ty_ns_get("TENYAK_CHECK", "qsa-exactcheck", b, sizeof b) ? atoi(b) : 0;
        qsa_exact.minpos = ty_ns_get("TENYAK_CHECK", "qsa-exactcheck-min-pos", b, sizeof b) ? atoi(b) : 0;
    }
    float *ec_scores = nullptr;
    int *ec_idx = nullptr;
    std::vector<int> ec_pos;
    int ec_call = 0;
    if (qsa_exact.left > 0) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(st, &cs);
        if (cs != cudaStreamCaptureStatusNone) {
            if (!qsa_exact.capture_noted) {
                fprintf(stderr, "[tenyak] qsa exactcheck: skipped under graph capture (set TENYAK_CHECK=graph-max-t=0)\n");
                qsa_exact.capture_noted = true;
            }
        } else {
            ec_pos.resize(T);
            TY_CHECK(cudaMemcpyAsync(ec_pos.data(), pos, (size_t)T * sizeof(int), cudaMemcpyDeviceToHost, st));
            TY_CHECK(cudaStreamSynchronize(st));
            int maxpos = 0;
            for (int t = 0; t < T; ++t) maxpos = std::max(maxpos, ec_pos[t]);
            if (maxpos >= qsa_exact.minpos) {
                --qsa_exact.left;
                ec_call = ++qsa_exact.calls;
                const size_t nb = (size_t)T * (size_t)max_groups * sizeof(float);
                const size_t ni = (size_t)T * (size_t)idx_width * sizeof(int);
                if (cudaMalloc((void **)&ec_scores, nb) != cudaSuccess ||
                    cudaMalloc((void **)&ec_idx, ni) != cudaSuccess) {
                    fprintf(stderr, "[tenyak] qsa exactcheck: cudaMalloc(%zu / %zu) failed\n", nb, ni);
                    cudaFree(ec_scores);
                    cudaFree(ec_idx);
                    ec_scores = nullptr;
                    ec_idx = nullptr;
                    cudaGetLastError();
                } else {
                    // the scorer of the production path with the pre-batching launch shape
                    // (all T rows in one launch, no tile maxima), then the legacy select
                    TY_CHECK(score_rows(ec_scores, nullptr, 0, T));
                    TY_CHECK(qsa_select_legacy_launch(slot, pos, ec_scores, ec_idx, T, shape, st));
                }
            }
        }
    }

    // ---- scoring and selection over row batches ----
    std::vector<float> sb_host;  // SELFCHECK: the production scores of every batch
    if (ref_scores && ref_idx) sb_host.resize((size_t)T * (size_t)max_groups);
    for (int t0 = 0; t0 < T; t0 += R) {
        const int Rb = std::min(R, T - t0);
        const int *slot_b = slot + t0, *pos_b = pos + t0;
        int *out_b = out_idx + (size_t)t0 * idx_width;

        // Lossless tmax-only + union-MMA rescore at long context (>= 256k tokens):
        // skips dense score writes, extracts surviving 8-group tiles from tmax,
        // unions them per 64-row block inside the now-dead tmax buffer, rescores
        // only the union on BF16 tensor cores, and falls back to dense on overflow
        // or multi-slot blocks with zero host sync.
        const int nq_u = (Rb + QSM_BQ - 1) / QSM_BQ;
        auto al16 = [](size_t x) { return (x + 15) & ~(size_t)15; };
        const size_t off_scnt_tm = al16((size_t)Rb * QSA_TM_SURV_CAP * sizeof(int));
        const size_t off_ucnt_tm = al16(off_scnt_tm + (size_t)Rb * sizeof(int));
        const size_t off_uslot_tm = al16(off_ucnt_tm + (size_t)nq_u * sizeof(int));
        const size_t off_utiles_tm = al16(off_uslot_tm + (size_t)nq_u * sizeof(int));
        const size_t off_umasks_tm =
            al16(off_utiles_tm + (size_t)nq_u * (size_t)L.ntile_max * sizeof(int));
        const size_t union_tm_bytes =
            off_umasks_tm + (size_t)nq_u * (size_t)L.ntile_max * sizeof(unsigned long long);
        const size_t tmax_bytes = (size_t)R * (size_t)L.ntile_max * sizeof(unsigned);
        const size_t scores_bytes = (size_t)R * (size_t)max_groups * sizeof(float);
        const size_t surv_in_bytes = off_scnt_tm + (size_t)Rb * sizeof(int);
        const bool use_tm_rescore = use_tm && !bsearch && !selfcheck_run &&
                                    max_groups >= 65536 && tmax_bytes >= union_tm_bytes &&
                                    scores_bytes >= surv_in_bytes;

        if (use_tm_rescore) {
            int *overflow_flag = (int *)sel_state;
            TY_CHECK(cudaMemsetAsync(overflow_flag, 0, sizeof(int), st));
            TY_CHECK(score_rows(nullptr, tmax, t0, Rb));
            if (qsa_timing) {
                evs.resize(evs.size() + 2);
                cudaEventCreate(&evs[evs.size() - 2]);
                cudaEventCreate(&evs[evs.size() - 1]);
                cudaEventRecord(evs[evs.size() - 2], st);
            }
            unsigned char *sbase = (unsigned char *)scores;
            int *surv_tiles_in = (int *)sbase;
            int *surv_cnt_in = (int *)(sbase + off_scnt_tm);
            TY_CHECK(qsa_tm_surv_launch(pos_b, tmax, L.ntile_max, surv_tiles_in, surv_cnt_in,
                                        overflow_flag, Rb, shape, st));
            unsigned char *tbase = (unsigned char *)tmax;
            int *surv_tiles_out = (int *)tbase;
            int *surv_cnt_out = (int *)(tbase + off_scnt_tm);
            int *union_cnt = (int *)(tbase + off_ucnt_tm);
            int *union_slot = (int *)(tbase + off_uslot_tm);
            int *union_tiles = (int *)(tbase + off_utiles_tm);
            unsigned long long *union_masks = (unsigned long long *)(tbase + off_umasks_tm);
            TY_CHECK(qsa_tm_build_union_launch(slot_b, surv_tiles_in, surv_cnt_in, surv_tiles_out,
                                               surv_cnt_out, union_tiles, union_masks, union_cnt,
                                               union_slot, overflow_flag, Rb, L.ntile_max, QSM_BQ,
                                               st));
            const size_t msmem = qsa_score_mma_smem();
            if (!mattr_rescore) {
                const cudaError_t e = cudaFuncSetAttribute(
                    k_qsa_rescore_union, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)msmem);
                if (e != cudaSuccess) return e;
                mattr_rescore = true;
            }
            const int rchunks = std::max(1, (QSM_BLOCK_TARGET + nq_u - 1) / nq_u);
            k_qsa_rescore_union<<<dim3(nq_u, rchunks), dim3(128), msmem, st>>>(
                (const bf16 *)(qprep + (size_t)t0 * QSM_HQ * QSM_D), (const bf16 *)idx_k_cache,
                pos_b, union_tiles, union_masks, union_cnt, union_slot, overflow_flag, scores, Rb,
                compress_ratio, max_groups, L.ntile_max, rchunks);
            TY_CHECK(cudaGetLastError());
            TY_CHECK(qsa_tm_select_from_surv_launch(slot_b, pos_b, scores, surv_tiles_out,
                                                    surv_cnt_out, overflow_flag, out_b, Rb, shape,
                                                    st));
            // Zero-sync exact fallback if any row overflowed or a block had multiple slots.
            TY_CHECK(score_rows(scores, tmax, t0, Rb, overflow_flag));
            TY_CHECK(qsa_tm_select_launch(slot_b, pos_b, scores, tmax, L.ntile_max, out_b, Rb,
                                          shape, st, overflow_flag));
            if (qsa_timing) cudaEventRecord(evs.back(), st);
        } else {
            TY_CHECK(score_rows(scores, tmax, t0, Rb));
            if (qsa_timing) {
                evs.resize(evs.size() + 2);
                cudaEventCreate(&evs[evs.size() - 2]);
                cudaEventCreate(&evs[evs.size() - 1]);
                cudaEventRecord(evs[evs.size() - 2], st);
            }
            if (bsearch) {
                TY_CHECK(qsa_select_bsearch_launch(slot_b, pos_b, scores, out_b, Rb, shape, st));
            } else if (use_tm) {
                TY_CHECK(qsa_tm_select_launch(slot_b, pos_b, scores, tmax, L.ntile_max, out_b, Rb,
                                              shape, st));
            } else if (use_mb) {
                TY_CHECK(qsa_mb_select_launch(slot_b, pos_b, scores, out_b, sel_state, Rb, shape,
                                              st));
            } else {
                TY_CHECK(qsa_select_legacy_launch(slot_b, pos_b, scores, out_b, Rb, shape, st));
            }
            if (qsa_timing) cudaEventRecord(evs.back(), st);
            if (!sb_host.empty()) {
                TY_CHECK(cudaStreamSynchronize(st));
                TY_CHECK(cudaMemcpy(sb_host.data() + (size_t)t0 * max_groups, scores,
                                    (size_t)Rb * max_groups * sizeof(float),
                                    cudaMemcpyDeviceToHost));
            }
        }
    }

    if (ref_scores && ref_idx) {
        const size_t ns = (size_t)T * (size_t)max_groups;
        const size_t ni = (size_t)T * (size_t)idx_width;
        float *sa = (float *)malloc(ns * sizeof(float));
        int *ia = (int *)malloc(ni * sizeof(int));
        int *ib = (int *)malloc(ni * sizeof(int));
        std::vector<int> hpos(T);
        if (sa && ia && ib) {
            TY_CHECK(cudaStreamSynchronize(st));
            TY_CHECK(cudaMemcpy(sa, ref_scores, ns * sizeof(float), cudaMemcpyDeviceToHost));
            TY_CHECK(cudaMemcpy(ia, ref_idx, ni * sizeof(int), cudaMemcpyDeviceToHost));
            TY_CHECK(cudaMemcpy(ib, out_idx, ni * sizeof(int), cudaMemcpyDeviceToHost));
            TY_CHECK(cudaMemcpy(hpos.data(), pos, T * sizeof(int), cudaMemcpyDeviceToHost));
            const float *sb = sb_host.data();
            qsa_selfcheck_compare(sa, sb, T, max_groups, hpos.data(), compress_ratio);
            qsa_selfcheck_compare_idx(ia, ib, ni, T, idx_width);
            if (mma_ok) {
                // Which scorer's top groups are closer to the exact ones?  For
                // rows whose selections differ, score every visible group in
                // fp64 from the same prepared query and keys and compare each
                // scorer's top-`group_budget` set against the exact one.
                std::vector<bf16> hq((size_t)T * QSM_HQ * QSM_D);
                std::vector<int> hslot(T);
                TY_CHECK(cudaMemcpy(hq.data(), qprep, hq.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
                TY_CHECK(cudaMemcpy(hslot.data(), slot, T * sizeof(int), cudaMemcpyDeviceToHost));
                const int *hp = hpos.data();
                std::vector<bf16> hk((size_t)max_groups * QSM_D);
                int cur_slot = -1, rows = 0;
                long long miss_a = 0, miss_b = 0;
                for (int t = 0; t < T && rows < 256; ++t) {
                    if (memcmp(ia + (size_t)t * idx_width, ib + (size_t)t * idx_width, idx_width * sizeof(int)) == 0) continue;
                    int cg = (hp[t] + 1) / compress_ratio;
                    if (cg > max_groups) cg = max_groups;
                    if (cg <= group_budget) continue;
                    if (hslot[t] != cur_slot) {
                        cur_slot = hslot[t];
                        TY_CHECK(cudaMemcpy(hk.data(), (const bf16 *)idx_k_cache + (size_t)cur_slot * max_groups * QSM_D,
                                            hk.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
                    }
                    std::vector<double> ex(cg);
                    for (int g = 0; g < cg; ++g) {
                        double sc = 0.0;
                        for (int h = 0; h < QSM_HQ; ++h) {
                            double d = 0.0;
                            for (int i = 0; i < QSM_D; ++i)
                                d += (double)__bfloat162float(hq[((size_t)t * QSM_HQ + h) * QSM_D + i]) *
                                     (double)__bfloat162float(hk[(size_t)g * QSM_D + i]);
                            sc += d > 0 ? d : 0;
                        }
                        ex[g] = sc;
                    }
                    auto top = [&](auto key) {
                        std::vector<int> o(cg);
                        for (int g = 0; g < cg; ++g) o[g] = g;
                        std::stable_sort(o.begin(), o.end(), [&](int x, int y) { return key(x) > key(y); });
                        o.resize(group_budget);
                        std::sort(o.begin(), o.end());
                        return o;
                    };
                    const auto te = top([&](int g) { return ex[g]; });
                    const auto ta = top([&](int g) { return (double)sa[(size_t)t * max_groups + g]; });
                    const auto tb = top([&](int g) { return (double)sb[(size_t)t * max_groups + g]; });
                    auto miss = [&](const std::vector<int> &x) {
                        std::vector<int> d;
                        std::set_difference(x.begin(), x.end(), te.begin(), te.end(), std::back_inserter(d));
                        return (long long)d.size();
                    };
                    miss_a += miss(ta);
                    miss_b += miss(tb);
                    ++rows;
                }
                fprintf(stderr,
                        "[tenyak] qsa selfcheck exact (fp64) top-%d over %d differing rows: "
                        "FMA scorer %lld groups off, mma scorer %lld groups off\n",
                        group_budget, rows, miss_a, miss_b);
            }
        }
        free(sa);
        free(ia);
        free(ib);
        cudaFree(ref_scores);
        cudaFree(ref_idx);
    }

    if (ec_scores && ec_idx) {
        TY_CHECK(cudaStreamSynchronize(st));
        QsaExactArgs a;
        a.path = path;
        a.call = ec_call;
        a.batches = nbatch;
        a.T = T;
        a.t0_last = (nbatch - 1) * R;
        a.rows_last = T - a.t0_last;
        a.max_groups = max_groups;
        a.ratio = compress_ratio;
        a.budget = budget;
        a.group_budget = group_budget;
        a.idx_width = idx_width;
        a.ntile_max = L.ntile_max;
        a.pos_host = ec_pos.data();
        a.ref_scores = ec_scores;
        a.ref_idx = ec_idx;
        a.out_idx = out_idx;
        a.scores_last = scores;
        a.tmax_last = tmax;
        qsa_exactcheck_report(a);
        cudaFree(ec_scores);
        cudaFree(ec_idx);
    }

    if (qsa_timing) {
        cudaEvent_t last = evs.back();
        cudaEventSynchronize(last);
        float a = 0.f, b = 0.f, c = 0.f;
        cudaEventElapsedTime(&a, evs[0], evs[1]);
        cudaEvent_t prev = evs[1];
        for (size_t i = 2; i + 1 < evs.size(); i += 2) {
            float x = 0.f, y = 0.f;
            cudaEventElapsedTime(&x, prev, evs[i]);
            cudaEventElapsedTime(&y, evs[i], evs[i + 1]);
            b += x;
            c += y;
            prev = evs[i + 1];
        }
        qsa_t_pool += a;
        qsa_t_score += b;
        qsa_t_select += c;
        if (++qsa_timing_calls % 10 == 0) {
            fprintf(stderr,
                    "[tenyak] qsa timing T=%d max_groups=%d path=%s batches=%d  per layer: pool %.3f  score %.3f  "
                    "select %.3f ms\n",
                    T, max_groups, path, nbatch, qsa_t_pool / 10.0, qsa_t_score / 10.0, qsa_t_select / 10.0);
            qsa_t_pool = qsa_t_score = qsa_t_select = 0.0;
        }
        for (cudaEvent_t e : evs) cudaEventDestroy(e);
    }
    return 0;
}

// Test entry for the QSA indexer's scorer (`qsaselcheck`): one scoring launch over `T` rows of
// a finished pool, with the scorer picked by `mode` instead of by environment variables, so a
// check can run two scorers over the same inputs in one process.  `scores` is `[T][max_groups]`;
// the groups past a row's visible count are not written.  `rpos` may be null (= `pos`).
// mode 0 = the legacy `k_qsa_score` with the production chunking.
// mode 1 = the decode scorer `k_qsa_score_dec` with the production grid (-1 if the shape has no
//          instance: a check must not pass on a silent fall-back to the legacy kernel).
// mode -1 = the decode scorer with the head sum in descending order: the check's negative control.
extern "C" int ty_qsa_score_rows(const void *qk_raw, const void *q_norm_w, const void *idx_k_cache,
                                 const float *cos_tab, const float *sin_tab, const int *slot,
                                 const int *pos, const int *rpos, float *scores, int T,
                                 int Hq_idx, int D_idx, int rotary_dim, int compress_ratio,
                                 int max_groups, float eps, int mode, void *stream) {
    if (T <= 0) return 0;
    if (D_idx % 32 != 0 || compress_ratio % 2 != 0 || rotary_dim % 2 != 0) return -1;
    if (rpos == nullptr) rpos = pos;
    cudaStream_t st = (cudaStream_t)stream;
    const size_t q_bytes = (size_t)Hq_idx * D_idx * sizeof(float);
    const size_t inv_bytes = (size_t)(((Hq_idx + 1) & ~1) * (int)sizeof(float));
    const size_t score_smem = q_bytes + inv_bytes;
    if (mode == 0) {
        const int nchunks =
            qsa_legacy_score_chunks(qsa_cg_max(max_groups, compress_ratio), T);
        return launch_pdl(k_qsa_score, dim3(T, nchunks), dim3(256), score_smem, st,
                          (const bf16 *)qk_raw, (const bf16 *)q_norm_w, (const bf16 *)idx_k_cache,
                          cos_tab, sin_tab, slot, pos, rpos, scores, T, Hq_idx, 1, D_idx,
                          rotary_dim, compress_ratio, max_groups, nchunks, eps);
    }
    if (mode == 1 || mode == -1) {
        bool launched = false;
        const cudaError_t e = qsa_score_dec_launch(
            mode == -1, (const bf16 *)qk_raw, (const bf16 *)q_norm_w, (const bf16 *)idx_k_cache, cos_tab,
            sin_tab, slot, pos, rpos, scores, T, Hq_idx, D_idx, rotary_dim, compress_ratio, max_groups,
            qsa_cg_max(max_groups, compress_ratio), eps, st, &launched);
        if (!launched) return -1;
        return e;
    }
    return -1;
}

// ===========================================================================
// 4. sparse GQA attention
// ===========================================================================

#define QSA_TILE 64
#define QSA_MAX_REP 16
// keys per online-softmax tile of the rewritten attention kernel
#ifndef QSA_ATTN_TILE
#define QSA_ATTN_TILE 256
#endif
// the split-K partials scratch: `qsa_part_need` sizes a call's partials,
// `qsa_part_need_for` clamps that to this budget (the launcher checks it
// again), and the static_assert under `qsa_part_need` ties the size to the
// window.  Sized for the row-invariant split up to TY_ROW_INVARIANT_MAX_T rows
// on the real shape (16 rows x 2 kv heads x 96 chunks x 8 x 258 floats =
// 25.4 MB): a smaller scratch made 6..16-row verifies fall back to one block per
// (row, kv head), ~1 ms per layer at 9 rows and not row-invariant.
#define QSA_PART_BYTES (32u << 20)

// write this row's k/v into the KV cache
__global__ void k_qsa_cache_write(const bf16 *__restrict__ k, const bf16 *__restrict__ v,
                                   bf16 *__restrict__ k_cache, bf16 *__restrict__ v_cache,
                                   const int *__restrict__ slot, const int *__restrict__ pos,
                                   int *__restrict__ kv_len, int T, int Hkv, int D,
                                   int max_len) {
    pdl_trigger();
    pdl_wait_launder(k, v, k_cache, v_cache, slot, pos, kv_len);
    const int t = blockIdx.x;
    const int s = slot[t];
    const int p = pos[t];
    const bf16 *krow = k + (size_t)t * Hkv * D;
    const bf16 *vrow = v + (size_t)t * Hkv * D;
    bf16 *kdst = k_cache + ((size_t)s * max_len + p) * Hkv * D;
    bf16 *vdst = v_cache + ((size_t)s * max_len + p) * Hkv * D;
    for (int e = threadIdx.x; e < Hkv * D; e += blockDim.x) {
        kdst[e] = krow[e];
        vdst[e] = vrow[e];
    }
    if (threadIdx.x == 0) atomicMax(&kv_len[s], p + 1);
}

// The same write into a quantised cache (tenyak_kvq.cuh): one warp per head
// row of K or V, `slot_bytes` the cache's per-slot stride, `row_bytes` one
// token's row.  The row's padding is zeroed so the bytes of a row depend only
// on its k/v (prefix-cache copies are compared byte for byte).
template <int FMT, int EPL>
__global__ void k_qsa_cache_write_q(const bf16 *__restrict__ k, const bf16 *__restrict__ v,
                                    uint8_t *__restrict__ k_cache, uint8_t *__restrict__ v_cache,
                                    const int *__restrict__ slot, const int *__restrict__ pos,
                                    int *__restrict__ kv_len, int T, int Hkv, int D,
                                    long long slot_bytes, int row_bytes) {
    pdl_trigger();
    pdl_wait_launder(k, v, k_cache, v_cache, slot, pos, kv_len);
    const int t = blockIdx.x;
    const int s = slot[t];
    const int p = pos[t];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const size_t at = (size_t)s * slot_bytes + (size_t)p * row_bytes;
    for (int it = warp; it < 2 * Hkv; it += nw) {
        const int h = it % Hkv;
        const bool is_v = it >= Hkv;
        const bf16 *x = (is_v ? v : k) + ((size_t)t * Hkv + h) * D;
        kvq_store_head<FMT, EPL>(x, (is_v ? v_cache : k_cache) + at, h, Hkv, D, lane);
    }
    const int used = kvq_rs_off(FMT, Hkv, D) + Hkv * 4;
    for (int b = used + (int)threadIdx.x; b < row_bytes; b += blockDim.x) {
        k_cache[at + b] = 0;
        v_cache[at + b] = 0;
    }
    if (threadIdx.x == 0) atomicMax(&kv_len[s], p + 1);
}

// ---------------------------------------------------------------------------
// 4a. the rewritten attention
// ---------------------------------------------------------------------------
//
// One block owns ONE (query, kv head) and a contiguous range of that query's
// selected positions.  Two independent parameters:
//
//   QD  = D/32   dims per lane in the QK phase.  A warp's 32 lanes then cover
//                exactly one 256-dim key, so one 16 B load per lane fetches a
//                whole key and no key is ever fetched twice by the block.
//
//   NWB          warps per block.  In the PV phase warp w owns the
//                32*VEC = D/NWB dims starting at w*D/NWB, VEC = QD/NWB of them
//                per lane, so the NWB warps tile D exactly and no cross-warp
//                merge of the accumulator is ever needed.
//
// The old kernel gave one warp one key and had it reduce a 256-wide dot
// product with five dependent `__shfl_xor_sync` rounds per query head, and it
// launched `<<<T, Hkv>>>` blocks -- two blocks on a 48-SM GPU at decode.  The
// reductions are the same here (same per-lane product order, same butterfly),
// so a score is bit-identical to the old kernel's; what changes is that the
// online softmax now runs on 256-key tiles instead of 64-key tiles, which
// moves the fp32 rescale points.
//
// Both gather loops are unrolled over several keys with the loads issued
// before any of them is consumed.  Without that the warp has exactly one
// outstanding 512 B request at a time and the kernel runs at memory *latency*
// rather than memory bandwidth.
//
// Decode splits the selected positions over `nchunks` blocks (flash-decoding)
// and merges the partial `(max, sum, weighted-V)` triples in a second kernel.

// Two keys in flight per warp is enough to cover the DRAM latency and keeps
// the register cost of the staged K halves down; four measured slower.
#ifndef QSA_QK_UNROLL
#define QSA_QK_UNROLL 2
#endif
#ifndef QSA_PV_UNROLL
#define QSA_PV_UNROLL 8
#endif

template <int N>
__device__ __forceinline__ void qsa_load_f(float *dst, const bf16 *src) {
    if (N == 8) {
        const uint4 v = *reinterpret_cast<const uint4 *>(src);
        const bf16 *b = reinterpret_cast<const bf16 *>(&v);
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = to_f(b[j]);
    } else if (N == 4) {
        const uint2 v = *reinterpret_cast<const uint2 *>(src);
        const bf16 *b = reinterpret_cast<const bf16 *>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[j] = to_f(b[j]);
    } else if (N == 2) {
        const unsigned v = *reinterpret_cast<const unsigned *>(src);
        const bf16 *b = reinterpret_cast<const bf16 *>(&v);
#pragma unroll
        for (int j = 0; j < 2; ++j) dst[j] = to_f(b[j]);
    } else {
#pragma unroll
        for (int j = 0; j < N; ++j) dst[j] = to_f(src[j]);
    }
}

template <int N>
__device__ __forceinline__ void qsa_load_ff(float *dst, const float *src) {
    if (N == 8) {
        const float4 a = *reinterpret_cast<const float4 *>(src);
        const float4 b = *reinterpret_cast<const float4 *>(src + 4);
        dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
        dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
    } else if (N == 4) {
        const float4 a = *reinterpret_cast<const float4 *>(src);
        dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
    } else if (N == 2) {
        const float2 a = *reinterpret_cast<const float2 *>(src);
        dst[0] = a.x; dst[1] = a.y;
    } else {
#pragma unroll
        for (int j = 0; j < N; ++j) dst[j] = src[j];
    }
}

// Shared-memory layout of one attention block.
struct QsaAttnSmem {
    bf16 *q;      // [n_rep][D]
    float *sc;    // [QSA_ATTN_TILE][n_rep]  scores, then p = exp(score - max)
    int *idx;     // [QSA_ATTN_TILE]        selected position, -1 for padding
    int *safe;    // [QSA_ATTN_TILE]        the same, clamped to 0 so a padded
                  //                        entry can still be loaded blindly
    float *m;     // [n_rep]                running max
    float *l;     // [n_rep]                running sum of p
    float *corr;  // [n_rep]                rescale applied to the accumulator
    float *tmax;  // [n_rep]                max over the current tile
};

__device__ __forceinline__ QsaAttnSmem qsa_attn_smem(char *raw, int n_rep, int D) {
    QsaAttnSmem s;
    s.q = (bf16 *)raw;
    s.sc = (float *)(s.q + (size_t)n_rep * D);
    s.idx = (int *)(s.sc + (size_t)QSA_ATTN_TILE * n_rep);
    s.safe = s.idx + QSA_ATTN_TILE;
    s.m = (float *)(s.safe + QSA_ATTN_TILE);
    s.l = s.m + n_rep;
    s.corr = s.l + n_rep;
    s.tmax = s.corr + n_rep;
    return s;
}

__host__ __forceinline__ size_t qsa_attn_smem_bytes(int n_rep, int D) {
    return (size_t)n_rep * D * sizeof(bf16) + (size_t)QSA_ATTN_TILE * n_rep * sizeof(float) +
           (size_t)QSA_ATTN_TILE * 2 * sizeof(int) + (size_t)n_rep * 4 * sizeof(float);
}

// Runs the online softmax over the selected positions [k0, k1) of one query
// and one kv head.  On return `acc[r*VEC + v]` holds this thread's dims of the
// un-normalised weighted V for query head r, and `sm.m` / `sm.l` the running
// max and sum.  `q` already points at this query's `n_rep` head rows.
//
// FMT (tenyak_kvq.cuh) is the cache format.  For bf16, `kbase` / `vbase`
// already point at this slot's and kv head's first row; for a quantised
// format they point at the slot's first token row (`row_bytes` apart) and
// the loads pick head `kvh` out of it, dequantised to the same bf16 values
// every other kernel sees.
template <int QD, int NWB, int FMT>
__device__ __forceinline__ void qsa_attn_core(const bf16 *__restrict__ q,
                                              const void *__restrict__ kbase,
                                              const void *__restrict__ vbase,
                                              const int *__restrict__ idx_row, int k0, int k1,
                                              int D, int HkvD, int n_rep, float scale,
                                              char *smem_raw,
                                              float (&acc)[QSA_MAX_REP * (QD / NWB)],
                                              int kvh, int Hkv, int row_bytes) {
    constexpr int VEC = QD / NWB; // dims per lane in the PV phase
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int dim0 = warp * (32 * VEC) + lane * VEC; // this thread's first dim
    const int nthreads = NWB * 32;

    QsaAttnSmem sm = qsa_attn_smem(smem_raw, n_rep, D);

    for (int e = tid; e < n_rep * D; e += nthreads) sm.q[e] = q[e];
    if (tid < n_rep) {
        sm.m[tid] = -INFINITY;
        sm.l[tid] = 0.f;
    }
#pragma unroll
    for (int r = 0; r < QSA_MAX_REP; ++r)
#pragma unroll
        for (int v = 0; v < VEC; ++v) acc[r * VEC + v] = 0.f;
    __syncthreads();

    for (int base = k0; base < k1; base += QSA_ATTN_TILE) {
        const int nt = min(QSA_ATTN_TILE, k1 - base);
        for (int i = tid; i < nt; i += nthreads) {
            const int p = idx_row[base + i];
            sm.idx[i] = p;
            sm.safe[i] = (p >= 0) ? p : 0;
        }
        __syncthreads();

        // ---- QK: warp w takes keys w, w+NWB, w+2*NWB, ... ----
        {
            int i = warp;
            for (; i + (QSA_QK_UNROLL - 1) * NWB < nt; i += QSA_QK_UNROLL * NWB) {
                float kf[QSA_QK_UNROLL][QD];
#pragma unroll
                for (int u = 0; u < QSA_QK_UNROLL; ++u) {
                    if constexpr (FMT == KVQ_BF16)
                        qsa_load_f<QD>(kf[u], (const bf16 *)kbase +
                                                (size_t)sm.safe[i + u * NWB] * HkvD + lane * QD);
                    else
                        kvq_load<FMT, QD>(kf[u], (const uint8_t *)kbase +
                                                     (size_t)sm.safe[i + u * NWB] * row_bytes,
                                          kvh, lane * QD, Hkv, D);
                }
#pragma unroll
                for (int u = 0; u < QSA_QK_UNROLL; ++u) {
                    const int p = sm.idx[i + u * NWB];
                    float *srow = sm.sc + (size_t)(i + u * NWB) * n_rep;
#pragma unroll
                    for (int r = 0; r < QSA_MAX_REP; ++r) {
                        if (r < n_rep) {
                            float qf[QD];
                            qsa_load_f<QD>(qf, sm.q + (size_t)r * D + lane * QD);
                            float a = 0.f;
#pragma unroll
                            for (int j = 0; j < QD; ++j) a += qf[j] * kf[u][j];
                            for (int off = 16; off > 0; off >>= 1)
                                a += __shfl_xor_sync(0xffffffffu, a, off);
                            if (lane == 0) srow[r] = (p >= 0) ? a * scale : -INFINITY;
                        }
                    }
                }
            }
            for (; i < nt; i += NWB) {
                const int p = sm.idx[i];
                float kf[QD];
                if constexpr (FMT == KVQ_BF16)
                    qsa_load_f<QD>(kf, (const bf16 *)kbase + (size_t)sm.safe[i] * HkvD + lane * QD);
                else
                    kvq_load<FMT, QD>(kf, (const uint8_t *)kbase + (size_t)sm.safe[i] * row_bytes,
                                      kvh, lane * QD, Hkv, D);
                float *srow = sm.sc + (size_t)i * n_rep;
#pragma unroll
                for (int r = 0; r < QSA_MAX_REP; ++r) {
                    if (r < n_rep) {
                        float qf[QD];
                        qsa_load_f<QD>(qf, sm.q + (size_t)r * D + lane * QD);
                        float a = 0.f;
#pragma unroll
                        for (int j = 0; j < QD; ++j) a += qf[j] * kf[j];
                        for (int off = 16; off > 0; off >>= 1)
                            a += __shfl_xor_sync(0xffffffffu, a, off);
                        if (lane == 0) srow[r] = (p >= 0) ? a * scale : -INFINITY;
                    }
                }
            }
        }
        __syncthreads();

        // ---- tile max per head ----
        for (int r = warp; r < n_rep; r += NWB) {
            float mx = -INFINITY;
            for (int i = lane; i < nt; i += 32) {
                const float v = sm.sc[(size_t)i * n_rep + r];
                if (v > mx) mx = v;
            }
            for (int off = 16; off > 0; off >>= 1)
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            if (lane == 0) sm.tmax[r] = mx;
        }
        __syncthreads();

        // ---- running max / sum update ----
        for (int r = tid; r < n_rep; r += nthreads) {
            const float mn = sm.m[r];
            const float m_new = fmaxf(mn, sm.tmax[r]);
            const float corr = (mn == -INFINITY) ? 0.f : expf(mn - m_new);
            sm.m[r] = m_new;
            sm.corr[r] = corr;
            sm.l[r] *= corr;
        }
        __syncthreads();

        // ---- p = exp(score - m), in place over the score tile ----
        for (int e = tid; e < nt * n_rep; e += nthreads) {
            const int r = e - (e / n_rep) * n_rep;
            const float sc = sm.sc[e];
            sm.sc[e] = (sc == -INFINITY) ? 0.f : expf(sc - sm.m[r]);
        }
        __syncthreads();

        // ---- sum of p ----
        for (int r = warp; r < n_rep; r += NWB) {
            float ls = 0.f;
            for (int i = lane; i < nt; i += 32) ls += sm.sc[(size_t)i * n_rep + r];
            for (int off = 16; off > 0; off >>= 1)
                ls += __shfl_xor_sync(0xffffffffu, ls, off);
            if (lane == 0) sm.l[r] += ls;
        }
        __syncthreads();

        // ---- rescale the accumulator, then accumulate P*V ----
#pragma unroll
        for (int r = 0; r < QSA_MAX_REP; ++r)
            if (r < n_rep)
#pragma unroll
                for (int v = 0; v < VEC; ++v) acc[r * VEC + v] *= sm.corr[r];

        // A padded entry has p == 0, so loading its (clamped) V and
        // multiplying adds exactly zero: the load can be issued blindly and the
        // accumulation order over keys is unchanged.
        int i = 0;
        for (; i + QSA_PV_UNROLL <= nt; i += QSA_PV_UNROLL) {
            float vv[QSA_PV_UNROLL][VEC];
#pragma unroll
            for (int u = 0; u < QSA_PV_UNROLL; ++u) {
                if constexpr (FMT == KVQ_BF16)
                    qsa_load_f<VEC>(vv[u], (const bf16 *)vbase + (size_t)sm.safe[i + u] * HkvD + dim0);
                else
                    kvq_load<FMT, VEC>(vv[u], (const uint8_t *)vbase + (size_t)sm.safe[i + u] * row_bytes,
                                       kvh, dim0, Hkv, D);
            }
            const float *prow = sm.sc + (size_t)i * n_rep;
#pragma unroll
            for (int u = 0; u < QSA_PV_UNROLL; ++u)
#pragma unroll
                for (int r = 0; r < QSA_MAX_REP; ++r)
                    if (r < n_rep)
#pragma unroll
                        for (int v = 0; v < VEC; ++v)
                            acc[r * VEC + v] += prow[(size_t)u * n_rep + r] * vv[u][v];
        }
        for (; i < nt; ++i) {
            float vv[VEC];
            if constexpr (FMT == KVQ_BF16)
                qsa_load_f<VEC>(vv, (const bf16 *)vbase + (size_t)sm.safe[i] * HkvD + dim0);
            else
                kvq_load<FMT, VEC>(vv, (const uint8_t *)vbase + (size_t)sm.safe[i] * row_bytes, kvh,
                                   dim0, Hkv, D);
            const float *prow = sm.sc + (size_t)i * n_rep;
#pragma unroll
            for (int r = 0; r < QSA_MAX_REP; ++r)
                if (r < n_rep)
#pragma unroll
                    for (int v = 0; v < VEC; ++v) acc[r * VEC + v] += prow[r] * vv[v];
        }
        __syncthreads();
    }
}

// The whole selection for one (query, kv head): writes the final output.
// (a quantised FMT: the cache's per-slot stride is `slot_bytes`, a token row
// `row_bytes`; max_len is unused)
template <int QD, int NWB, int FMT>
__global__ void k_qsa_attn(const bf16 *__restrict__ q, const void *__restrict__ k_cache,
                           const void *__restrict__ v_cache, const int *__restrict__ out_idx,
                           const int *__restrict__ slot, bf16 *__restrict__ out, int T, int Hq,
                           int Hkv, int D, int W, int max_len, int n_rep, float scale,
                           long long slot_bytes, int row_bytes) {
    pdl_trigger();
    pdl_wait_launder(q, k_cache, v_cache, out_idx, slot, out);
    extern __shared__ char smem_raw[];
    constexpr int VEC = QD / NWB;
    const int t = blockIdx.x;
    const int kvh = blockIdx.y;
    const int s = slot[t];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int HkvD = Hkv * D;

    float acc[QSA_MAX_REP * VEC];
    const bf16 *qbase = q + ((size_t)t * Hq + (size_t)kvh * n_rep) * D;
    const void *kbase, *vbase;
    if constexpr (FMT == KVQ_BF16) {
        kbase = (const bf16 *)k_cache + (size_t)s * max_len * HkvD + (size_t)kvh * D;
        vbase = (const bf16 *)v_cache + (size_t)s * max_len * HkvD + (size_t)kvh * D;
    } else {
        kbase = (const uint8_t *)k_cache + (size_t)s * slot_bytes;
        vbase = (const uint8_t *)v_cache + (size_t)s * slot_bytes;
    }
    qsa_attn_core<QD, NWB, FMT>(qbase, kbase, vbase, out_idx + (size_t)t * W, 0, W, D, HkvD, n_rep,
                                scale, smem_raw, acc, kvh, Hkv, row_bytes);

    QsaAttnSmem sm = qsa_attn_smem(smem_raw, n_rep, D);
    const int dim0 = warp * (32 * VEC) + lane * VEC;
#pragma unroll
    for (int r = 0; r < QSA_MAX_REP; ++r) {
        if (r < n_rep) {
            const float l = sm.l[r];
            const float inv_l = (l > 0.f) ? (1.0f / l) : 0.f;
#pragma unroll
            for (int v = 0; v < VEC; ++v)
                out[((size_t)t * Hq + (size_t)kvh * n_rep + r) * D + dim0 + v] =
                    to_b(acc[r * VEC + v] * inv_l);
        }
    }
}

// One chunk of the selection: writes a partial (max, sum, weighted-V).
//
// Partials live at `ws + (((t*Hkv + kvh)*nchunks + c) * n_rep*(D+2))`, laid out
// as n_rep maxima, n_rep sums, then n_rep*D accumulator values.
template <int QD, int NWB, int FMT>
__global__ void k_qsa_attn_part(const bf16 *__restrict__ q, const void *__restrict__ k_cache,
                                const void *__restrict__ v_cache, const int *__restrict__ out_idx,
                                const int *__restrict__ slot, float *__restrict__ ws, int T,
                                int Hq, int Hkv, int D, int W, int max_len, int n_rep,
                                float scale, int kpc, int nchunks, long long slot_bytes,
                                int row_bytes) {
    pdl_trigger();
    pdl_wait_launder(q, k_cache, v_cache, out_idx, slot, ws);
    extern __shared__ char smem_raw[];
    constexpr int VEC = QD / NWB;
    const int c = blockIdx.x;
    const int kvh = blockIdx.y;
    const int t = blockIdx.z;
    const int s = slot[t];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int HkvD = Hkv * D;
    const int k0 = c * kpc;
    const int k1 = min(W, k0 + kpc);
    const int stride = n_rep * (D + 2);

    float acc[QSA_MAX_REP * VEC];
    float *w = ws + (size_t)((t * Hkv + kvh) * nchunks + c) * stride;

    if (k0 < k1) {
        const bf16 *qbase = q + ((size_t)t * Hq + (size_t)kvh * n_rep) * D;
        const void *kbase, *vbase;
        if constexpr (FMT == KVQ_BF16) {
            kbase = (const bf16 *)k_cache + (size_t)s * max_len * HkvD + (size_t)kvh * D;
            vbase = (const bf16 *)v_cache + (size_t)s * max_len * HkvD + (size_t)kvh * D;
        } else {
            kbase = (const uint8_t *)k_cache + (size_t)s * slot_bytes;
            vbase = (const uint8_t *)v_cache + (size_t)s * slot_bytes;
        }
        qsa_attn_core<QD, NWB, FMT>(qbase, kbase, vbase, out_idx + (size_t)t * W, k0, k1, D, HkvD,
                                    n_rep, scale, smem_raw, acc, kvh, Hkv, row_bytes);
        QsaAttnSmem sm = qsa_attn_smem(smem_raw, n_rep, D);
        const int dim0 = warp * (32 * VEC) + lane * VEC;
        if (tid < n_rep) {
            w[tid] = sm.m[tid];
            w[n_rep + tid] = sm.l[tid];
        }
#pragma unroll
        for (int r = 0; r < QSA_MAX_REP; ++r)
            if (r < n_rep)
#pragma unroll
                for (int v = 0; v < VEC; ++v)
                    w[2 * n_rep + (size_t)r * D + dim0 + v] = acc[r * VEC + v];
    } else {
        // an empty chunk: the merge treats max == -inf as "contributes nothing"
        if (tid < n_rep) {
            w[tid] = -INFINITY;
            w[n_rep + tid] = 0.f;
        }
    }
}

// Merge the partials of one (query, kv head, query head) and write the output.
__global__ void k_qsa_attn_comb(const float *__restrict__ ws, bf16 *__restrict__ out, int T,
                                int Hq, int Hkv, int D, int n_rep, int nchunks) {
    const int t = blockIdx.x;
    const int hk = blockIdx.y; // kvh * n_rep + r
    const int r = hk - (hk / n_rep) * n_rep;
    const int kvh = hk / n_rep;
    const int dchunk = blockIdx.z;
    const int d = dchunk * blockDim.x + threadIdx.x;
    if (d >= D) return;

    const int stride = n_rep * (D + 2);
    const float *w = ws + (size_t)((t * Hkv + kvh) * nchunks) * stride;

    float m = -INFINITY, l = 0.f, a = 0.f;
    for (int c = 0; c < nchunks; ++c) {
        const float *wc = w + (size_t)c * stride;
        const float mc = wc[r];
        if (mc == -INFINITY) continue;
        const float lc = wc[n_rep + r];
        const float m_new = fmaxf(m, mc);
        const float so = (m == -INFINITY) ? 0.f : expf(m - m_new);
        const float sn = expf(mc - m_new);
        a = a * so + wc[2 * n_rep + (size_t)r * D + d] * sn;
        l = l * so + lc * sn;
        m = m_new;
    }
    const float inv_l = (l > 0.f) ? (1.0f / l) : 0.f;
    out[((size_t)t * Hq + hk) * D + d] = to_b(a * inv_l);
}
// Same combine, two-pass: the global max over the chunks first (a block
// reduction over the per-chunk maxima in shared memory), then every chunk's
// partial is scaled by exp(m_c - M) and summed.  The online version above
// walks the chunks serially, and each step waits on an L2 load: at decode with
// 86 chunks that is ~31 us for 16 heads.  Here the loads are independent and
// unrolled.  The result is the ordinary max-subtracted softmax (the online
// rescaling's extra roundings are gone), so it can differ from the online form
// in the last fp32 bits.
// grid (T, Hq), block: up to 256 threads striding over D; smem 2*nchunks floats
__global__ void k_qsa_attn_comb2(const float *__restrict__ ws, bf16 *__restrict__ out, int T,
                                 int Hq, int Hkv, int D, int n_rep, int nchunks) {
    pdl_trigger();
    pdl_wait_launder(ws, out);
    extern __shared__ float sc[]; // [nchunks] scale factors, then [nchunks] l
    __shared__ float red[32];
    const int t = blockIdx.x;
    const int hk = blockIdx.y;
    const int r = hk - (hk / n_rep) * n_rep;
    const int kvh = hk / n_rep;
    const int stride = n_rep * (D + 2);
    const float *w = ws + (size_t)((t * Hkv + kvh) * nchunks) * stride;
    float m = -INFINITY;
    for (int c = threadIdx.x; c < nchunks; c += blockDim.x) {
        const float mc = w[(size_t)c * stride + r];
        sc[c] = mc;
        sc[nchunks + c] = w[(size_t)c * stride + n_rep + r];
        m = fmaxf(m, mc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x + 31) / 32) ? red[threadIdx.x] : -INFINITY;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float M = red[0];
    for (int c = threadIdx.x; c < nchunks; c += blockDim.x)
        sc[c] = (sc[c] == -INFINITY) ? 0.f : expf(sc[c] - M);
    __syncthreads();
    float l = 0.f;
    for (int c = 0; c < nchunks; ++c) l += sc[nchunks + c] * sc[c];
    const float inv_l = (l > 0.f) ? (1.0f / l) : 0.f;
    const float *wa = w + 2 * n_rep + (size_t)r * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float a = 0.f;
#pragma unroll 8
        for (int c = 0; c < nchunks; ++c) {
            const float s = sc[c];
            const float v = wa[(size_t)c * stride + d];
            a += (s != 0.f) ? v * s : 0.f;
        }
        out[((size_t)t * Hq + hk) * D + d] = to_b(a * inv_l);
    }
}

// ---------------------------------------------------------------------------
// 4b. the previous kernel, kept only as a measurement baseline
// ---------------------------------------------------------------------------
//
// Selected with the `legacy` attention mode.  It is not used by the engine.

__global__ void k_qsa_attn_legacy(const bf16 *__restrict__ q, const bf16 *__restrict__ k_cache,
                                  const bf16 *__restrict__ v_cache, const int *__restrict__ out_idx,
                                  const int *__restrict__ slot, bf16 *__restrict__ out, int T,
                                  int Hq, int Hkv, int D, int W, int max_len, int n_rep,
                                  float scale) {
    extern __shared__ char smem_raw[];
    const int t = blockIdx.x;
    const int kvh = blockIdx.y;
    const int s = slot[t];
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int nwarps = nthreads >> 5;

    float *q_sh = (float *)smem_raw;                              // n_rep*D
    float *sc_sh = q_sh + (size_t)n_rep * D;                      // n_rep*TILE
    float *p_sh = sc_sh + (size_t)n_rep * QSA_TILE;                // n_rep*TILE
    float *m_sh = p_sh + (size_t)n_rep * QSA_TILE;                 // n_rep
    float *l_sh = m_sh + n_rep;                                   // n_rep
    float *corr_sh = l_sh + n_rep;                                // n_rep
    float *tmax_sh = corr_sh + n_rep;                             // n_rep
    int *idx_sh = (int *)(tmax_sh + n_rep);                       // TILE

    for (int r = 0; r < n_rep; ++r) {
        const bf16 *qr = q + ((size_t)t * Hq + kvh * n_rep + r) * D;
        for (int d = tid; d < D; d += nthreads) q_sh[(size_t)r * D + d] = to_f(qr[d]);
    }
    for (int r = 0; r < n_rep; ++r) {
        m_sh[r] = -INFINITY;
        l_sh[r] = 0.f;
    }
    __syncthreads();

    float acc[QSA_MAX_REP];
#pragma unroll
    for (int r = 0; r < QSA_MAX_REP; ++r) acc[r] = 0.f;

    const int *idx_row = out_idx + (size_t)t * W;
    const int vd = D / 32;
    const bf16 *kbase = k_cache + ((size_t)s * max_len) * Hkv * D + (size_t)kvh * D;
    const bf16 *vbase = v_cache + ((size_t)s * max_len) * Hkv * D + (size_t)kvh * D;
    const bool has_dim = (tid < D);

    for (int base = 0; base < W; base += QSA_TILE) {
        for (int i = tid; i < QSA_TILE; i += nthreads)
            idx_sh[i] = (base + i < W) ? idx_row[base + i] : -1;
        __syncthreads();

        for (int r = 0; r < n_rep; ++r) {
            for (int i = warp; i < QSA_TILE; i += nwarps) {
                const int p = idx_sh[i];
                float a = 0.f;
                if (p >= 0) {
                    const bf16 *kp = kbase + (size_t)p * Hkv * D;
                    const float *qs = q_sh + (size_t)r * D + lane * vd;
                    for (int j = 0; j < vd; ++j) a += qs[j] * to_f(kp[lane * vd + j]);
                }
                for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
                if (lane == 0) sc_sh[(size_t)r * QSA_TILE + i] = (p >= 0) ? a * scale : -INFINITY;
            }
        }
        __syncthreads();

        for (int r = warp; r < n_rep; r += nwarps) {
            float mx = -INFINITY;
            for (int i = lane; i < QSA_TILE; i += 32) {
                const float v = sc_sh[(size_t)r * QSA_TILE + i];
                if (v > mx) mx = v;
            }
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            if (lane == 0) tmax_sh[r] = mx;
        }
        __syncthreads();

        bool empty = true;
        for (int r = 0; r < n_rep; ++r)
            if (tmax_sh[r] > -INFINITY) empty = false;
        if (empty) continue;

        for (int r = tid; r < n_rep; r += nthreads) {
            const float mn = m_sh[r];
            const float m_new = fmaxf(mn, tmax_sh[r]);
            const float corr = (mn == -INFINITY) ? 0.f : expf(mn - m_new);
            m_sh[r] = m_new;
            corr_sh[r] = corr;
            l_sh[r] *= corr;
        }
        __syncthreads();

        for (int e = tid; e < n_rep * QSA_TILE; e += nthreads) {
            const int r = e / QSA_TILE;
            const int i = e - r * QSA_TILE;
            const float sc = sc_sh[(size_t)r * QSA_TILE + i];
            p_sh[(size_t)r * QSA_TILE + i] = (sc == -INFINITY) ? 0.f : expf(sc - m_sh[r]);
        }
        __syncthreads();

        for (int r = warp; r < n_rep; r += nwarps) {
            float ls = 0.f;
            for (int i = lane; i < QSA_TILE; i += 32) ls += p_sh[(size_t)r * QSA_TILE + i];
            for (int off = 16; off > 0; off >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, off);
            if (lane == 0) l_sh[r] += ls;
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < QSA_MAX_REP; ++r)
            if (r < n_rep) acc[r] *= corr_sh[r];

        if (has_dim) {
            for (int i = 0; i < QSA_TILE; ++i) {
                const int p = idx_sh[i];
                if (p < 0) continue;
                const bf16 *vp = vbase + (size_t)p * Hkv * D;
                const float vv = to_f(vp[tid]);
#pragma unroll
                for (int r = 0; r < QSA_MAX_REP; ++r)
                    if (r < n_rep) acc[r] += p_sh[(size_t)r * QSA_TILE + i] * vv;
            }
        }
        __syncthreads();
    }

    for (int r = 0; r < n_rep; ++r) {
        const int h = kvh * n_rep + r;
        bf16 *orow = out + ((size_t)t * Hq + h) * D;
        const float l = l_sh[r];
        const float inv_l = (l > 0.f) ? (1.0f / l) : 0.f;
        for (int d = tid; d < D; d += nthreads) orow[d] = to_b(acc[r] * inv_l);
    }
}

// ---------------------------------------------------------------------------
// 4c. launch
// ---------------------------------------------------------------------------

// Warps per block of the attention kernel for `qd` = D/32 dims per lane.  Half the
// warps, each owning twice the dims of the accumulator: the PV phase then reads the
// p tile half as often and the V load is twice as wide.  Measured on D=256: 8 warps
// 404 ms, 4 warps 254 ms, 2 warps 309 ms per 2048-token chunk.
static constexpr int qsa_nwb(int qd) { return (qd >= 4 && (qd % 2) == 0) ? qd / 2 : qd; }

// `QD` is D/32 (dims per lane in the QK phase) and `NWB` the warps per block;
// only pairs with NWB dividing QD are instantiated.
#define QSA_CASE(kernel, qd, nwb, grid, threads, smem, st, ...)                                   \
    case (qd) * 16 + (nwb):                                                                      \
        launch_pdl(kernel<qd, nwb, KVQ_BF16>, dim3(grid), dim3(threads), smem, st, __VA_ARGS__);  \
        break;

#define QSA_LAUNCH(kernel, qd, nwb, grid, threads, smem, st, ...)                                 \
    do {                                                                                          \
        switch ((qd) * 16 + (nwb)) {                                                              \
            QSA_CASE(kernel, 1, 1, grid, threads, smem, st, __VA_ARGS__)                          \
            QSA_CASE(kernel, 2, 1, grid, threads, smem, st, __VA_ARGS__)                          \
            QSA_CASE(kernel, 2, 2, grid, threads, smem, st, __VA_ARGS__)                          \
            QSA_CASE(kernel, 3, 1, grid, threads, smem, st, __VA_ARGS__)                          \
            QSA_CASE(kernel, 4, 1, grid, threads, smem, st, __VA_ARGS__)                          \
            QSA_CASE(kernel, 4, 2, grid, threads, smem, st, __VA_ARGS__)                          \
            QSA_CASE(kernel, 4, 4, grid, threads, smem, st, __VA_ARGS__)                          \
            QSA_CASE(kernel, 5, 1, grid, threads, smem, st, __VA_ARGS__)                          \
            QSA_CASE(kernel, 6, 1, grid, threads, smem, st, __VA_ARGS__)                          \
            QSA_CASE(kernel, 6, 2, grid, threads, smem, st, __VA_ARGS__)                          \
            QSA_CASE(kernel, 7, 1, grid, threads, smem, st, __VA_ARGS__)                          \
            QSA_CASE(kernel, 8, 1, grid, threads, smem, st, __VA_ARGS__)                          \
            QSA_CASE(kernel, 8, 2, grid, threads, smem, st, __VA_ARGS__)                          \
            QSA_CASE(kernel, 8, 4, grid, threads, smem, st, __VA_ARGS__)                          \
            default:                                                                              \
                launch_pdl(kernel<8, 8, KVQ_BF16>, dim3(grid), dim3(threads), smem, st, __VA_ARGS__); \
                break;                                                                            \
        }                                                                                         \
    } while (0)

// A quantised cache (FMT a constant): only the default warp counts of
// D = 64, 128, 256 are instantiated; anything else is refused (-1).
#define QSAQ_CASE(kernel, qd, nwb, fmt, grid, threads, smem, st, ...)                              \
    case (qd) * 16 + (nwb):                                                                      \
        launch_pdl(kernel<qd, nwb, fmt>, dim3(grid), dim3(threads), smem, st, __VA_ARGS__);       \
        break;
#define QSAQ_LAUNCH(kernel, qd, nwb, fmt, grid, threads, smem, st, ...)                            \
    do {                                                                                          \
        switch ((qd) * 16 + (nwb)) {                                                              \
            QSAQ_CASE(kernel, 2, 2, fmt, grid, threads, smem, st, __VA_ARGS__)                    \
            QSAQ_CASE(kernel, 4, 2, fmt, grid, threads, smem, st, __VA_ARGS__)                    \
            QSAQ_CASE(kernel, 8, 4, fmt, grid, threads, smem, st, __VA_ARGS__)                    \
            default: return -1;                                                                   \
        }                                                                                         \
    } while (0)
// QSA_LAUNCH or QSAQ_LAUNCH by the runtime format `fmt`
#define QSA_LAUNCH_FMT(fmt, kernel, qd, nwb, grid, threads, smem, st, ...)                         \
    do {                                                                                          \
        if ((fmt) == KVQ_FP8)                                                                     \
            QSAQ_LAUNCH(kernel, qd, nwb, KVQ_FP8, grid, threads, smem, st, __VA_ARGS__);          \
        else if ((fmt) == KVQ_NVFP4)                                                              \
            QSAQ_LAUNCH(kernel, qd, nwb, KVQ_NVFP4, grid, threads, smem, st, __VA_ARGS__);        \
        else                                                                                      \
            QSA_LAUNCH(kernel, qd, nwb, grid, threads, smem, st, __VA_ARGS__);                    \
    } while (0)


// Split-K partials one call needs, before the scratch-size clamp (0 = no split).
// constexpr so the assert below evaluates the same arithmetic the runtime does.
static constexpr size_t qsa_part_need(int T, int Hq, int Hkv, int D, int W) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0 || D <= 0 || D % 32 != 0 || Hq % Hkv != 0) return 0;
    const int n_rep = Hq / Hkv;
    const int qd = D / 32;
    const int nwb = qsa_nwb(qd);
    const int want_blocks = 192;
    if ((long long)T * Hkv >= want_blocks || W <= nwb) return 0;
    const long long rows = T <= TY_ROW_INVARIANT_MAX_T ? 1 : (long long)T;
    int nchunks = (int)(((long long)want_blocks + rows * Hkv - 1) / (rows * Hkv));
    int per = (W + nchunks - 1) / nchunks;
    per = ((per + nwb - 1) / nwb) * nwb;
    if (per < nwb) per = nwb;
    nchunks = (W + per - 1) / per;
    if (nchunks <= 1) return 0;
    return (size_t)T * Hkv * nchunks * n_rep * (D + 2) * sizeof(float);
}

// The scratch must hold the split for every row of the exactness window at the
// shipped shape (16 q heads, 2 kv heads, D = 256): with
// T <= TY_ROW_INVARIANT_MAX_T each row keeps the T = 1 chunk count, and W = 384
// saturates it (192 blocks / 2 kv heads = 96 chunks), so this is the peak over W
// at that shape.  A smaller scratch would make a verify fall back to one block
// per (row, kv head), which is not row-invariant.  It is a capacity check at
// this one shape, not at every shape the kernel can be called with; the other
// window-dependent capacities have their own asserts (`tenyak_skinny.cu`,
// `tenyak_hc.cu`, `tenyak_inkling2_head.cu`), which a window raise past 16 trips
// even where this one still holds.
static_assert(qsa_part_need(TY_ROW_INVARIANT_MAX_T, 16, 2, 256, 384) <= QSA_PART_BYTES,
              "QSA_PART_BYTES does not hold the row-invariant split for TY_ROW_INVARIANT_MAX_T rows");

static size_t qsa_part_need_for(int T, int Hq, int Hkv, int D, int W) {
    const size_t need = qsa_part_need(T, Hq, Hkv, D, W);
    return need <= QSA_PART_BYTES ? need : 0;
}

// Workspace bytes needed by `ty_qsa_attention_gated_kv` / `ty_qsa_attention`
// across all call lengths 1..=max_T (covers both flash-decoding split-K partials
// and the tensor-core tile-union path).
extern "C" size_t ty_qsa_attention_workspace_bytes(int max_T, int S, int Hq, int Hkv, int D,
                                                   int W) {
    if (max_T <= 0 || S <= 0 || Hq <= 0 || Hkv <= 0 || D <= 0 || W <= 0) return 0;
    // Split-K only activates when T * Hkv < 192, so scanning t in 1..=min(max_T, 191)
    // finds the exact peak.
    size_t part = 0;
    const int t_lim = max_T < 192 ? max_T : 191;
    for (int t = 1; t <= t_lim; ++t) {
        const size_t p = qsa_part_need_for(t, Hq, Hkv, D, W);
        if (p > part) part = p;
    }
    const int tc_t = max_T > 65536 ? 65536 : max_T;
    const size_t tc = (D == 256 && Hq == Hkv * 8) ? ty_qsa_tc_workspace_bytes(tc_t, S, W) : 0;
    return part > tc ? part : tc;
}

// `gate` (may be null): out = bf16(attn * bf16(sigmoid(gate))), the gate of
// row (t, h) at gate + (t * Hq + h) * gate_ld.  The tensor-core path applies
// it in its epilogue (*fused = 1); otherwise the caller runs the gate pass.
// `kv_fmt` (tenyak_kvq.cuh) is the cache format; `slot_bytes` its per-slot
// stride in bytes (unused for bf16, whose stride is max_len rows).
// `mode`: -1 = default (TC-eligible), 0 = TC-eligible, 1 = FMA, 2 = BF16 legacy;
// `combine`: -1 = default (two-pass), 0 = two-pass, 1 = online.  `bits` receives
// the TY_QSA_RAN_* path on success.
static int qsa_attention_core(const void *q, const void *k, const void *v,
                              const int *out_idx, void *k_cache, void *v_cache,
                              const int *slot, const int *pos, int *kv_len, void *out,
                              int T, int S, int max_len, int Hq, int Hkv, int D, int W,
                              const void *gate, int gate_ld, int *fused, int kv_fmt,
                              long long slot_bytes, void *workspace, size_t workspace_bytes,
                              int mode, int combine, int *bits, void *stream);

extern "C" int ty_kv_row_bytes(int kv_fmt, int Hkv, int D) {
    if (kv_fmt != KVQ_BF16) {
        // one warp per head row, at most 8 elements a lane, aligned scales
        if (D % 32 != 0 || D > 256 || kvq_rs_off(kv_fmt, Hkv, D) % 4 != 0) return 0;
    }
    return kvq_row_bytes(kv_fmt, Hkv, D);
}

// Write k/v rows into a quantised cache (or a bf16 one), as the attention
// does before it reads; standalone for the checks.
extern "C" int ty_qsa_kv_write(const void *k, const void *v, void *k_cache, void *v_cache,
                               const int *slot, const int *pos, int *kv_len, int T, int Hkv, int D,
                               int max_len, int kv_fmt, long long slot_bytes, void *stream) {
    if (T <= 0) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    const int row = ty_kv_row_bytes(kv_fmt, Hkv, D);
    if (row == 0) return -1;
    if (kv_fmt == KVQ_BF16) {
        launch_pdl(k_qsa_cache_write, dim3(T), dim3(256), 0, st, (const bf16 *)k, (const bf16 *)v,
                   (bf16 *)k_cache, (bf16 *)v_cache, slot, pos, kv_len, T, Hkv, D, max_len);
    } else {
#define KVW(F, E)                                                                                 \
    launch_pdl(k_qsa_cache_write_q<F, E>, dim3(T), dim3(256), 0, st, (const bf16 *)k,               \
               (const bf16 *)v, (uint8_t *)k_cache, (uint8_t *)v_cache, slot, pos, kv_len, T, Hkv, \
               D, slot_bytes, row)
        const int epl = D / 32;
        const int key = kv_fmt * 16 + epl;
        switch (key) {
            case KVQ_FP8 * 16 + 1: KVW(KVQ_FP8, 1); break;
            case KVQ_FP8 * 16 + 2: KVW(KVQ_FP8, 2); break;
            case KVQ_FP8 * 16 + 4: KVW(KVQ_FP8, 4); break;
            case KVQ_FP8 * 16 + 8: KVW(KVQ_FP8, 8); break;
            case KVQ_NVFP4 * 16 + 1: KVW(KVQ_NVFP4, 1); break;
            case KVQ_NVFP4 * 16 + 2: KVW(KVQ_NVFP4, 2); break;
            case KVQ_NVFP4 * 16 + 4: KVW(KVQ_NVFP4, 4); break;
            case KVQ_NVFP4 * 16 + 8: KVW(KVQ_NVFP4, 8); break;
            default: return -1;
        }
#undef KVW
    }
    TY_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int ty_qsa_attention_gated_kv_opts(const void *q, const void *k, const void *v,
                                              const int *out_idx, void *k_cache, void *v_cache,
                                              const int *slot, const int *pos, int *kv_len,
                                              void *out, int T, int S, int max_len, int Hq,
                                              int Hkv, int D, int W, const void *gate,
                                              int gate_ld, int kv_fmt, long long slot_bytes,
                                              void *workspace, size_t workspace_bytes, int mode,
                                              int combine, int *ran, void *stream) {
    if (ran) *ran = 0;
    int bits = 0;
    int fused = 0;
    const int rc = qsa_attention_core(q, k, v, out_idx, k_cache, v_cache, slot, pos, kv_len, out,
                                      T, S, max_len, Hq, Hkv, D, W, gate, gate_ld, &fused, kv_fmt,
                                      slot_bytes, workspace, workspace_bytes, mode, combine, &bits,
                                      stream);
    if (rc != 0) return rc;
    if (!gate || fused || T <= 0) {
        if (ran) *ran = bits;
        return 0;
    }
    const size_t n = (size_t)T * Hq * D;
    launch_pdl(k_qsa_gate_strided, dim3((unsigned)((n + 255) / 256)), dim3(256), 0,
               (cudaStream_t)stream, (bf16 *)out, (const bf16 *)gate, T * Hq, D, gate_ld);
    TY_CHECK(cudaGetLastError());
    if (ran) *ran = bits;
    return 0;
}

extern "C" int ty_qsa_attention_gated_kv(const void *q, const void *k, const void *v,
                                         const int *out_idx, void *k_cache, void *v_cache,
                                         const int *slot, const int *pos, int *kv_len, void *out,
                                         int T, int S, int max_len, int Hq, int Hkv, int D, int W,
                                         const void *gate, int gate_ld, int kv_fmt,
                                         long long slot_bytes, void *workspace,
                                         size_t workspace_bytes, void *stream) {
    return ty_qsa_attention_gated_kv_opts(q, k, v, out_idx, k_cache, v_cache, slot, pos, kv_len,
                                          out, T, S, max_len, Hq, Hkv, D, W, gate, gate_ld, kv_fmt,
                                          slot_bytes, workspace, workspace_bytes, -1, -1, nullptr,
                                          stream);
}

extern "C" int ty_qsa_attention_opts(const void *q, const void *k, const void *v,
                                       const int *out_idx, void *k_cache, void *v_cache,
                                       const int *slot, const int *pos, int *kv_len, void *out,
                                       int T, int S, int max_len, int Hq, int Hkv, int D, int W,
                                       void *workspace, size_t workspace_bytes, int mode,
                                       int combine, int *ran, void *stream) {
    return ty_qsa_attention_gated_kv_opts(q, k, v, out_idx, k_cache, v_cache, slot, pos, kv_len,
                                          out, T, S, max_len, Hq, Hkv, D, W, nullptr, 0, KVQ_BF16,
                                          0, workspace, workspace_bytes, mode, combine, ran,
                                          stream);
}

extern "C" int ty_qsa_attention(const void *q, const void *k, const void *v,
                                const int *out_idx, void *k_cache, void *v_cache,
                                const int *slot, const int *pos, int *kv_len, void *out,
                                int T, int S, int max_len, int Hq, int Hkv, int D, int W,
                                void *workspace, size_t workspace_bytes, void *stream) {
    return ty_qsa_attention_gated_kv_opts(q, k, v, out_idx, k_cache, v_cache, slot, pos, kv_len,
                                          out, T, S, max_len, Hq, Hkv, D, W, nullptr, 0, KVQ_BF16,
                                          0, workspace, workspace_bytes, -1, -1, nullptr, stream);
}

static int qsa_attention_core(const void *q, const void *k, const void *v,
                              const int *out_idx, void *k_cache, void *v_cache,
                              const int *slot, const int *pos, int *kv_len, void *out,
                              int T, int S, int max_len, int Hq, int Hkv, int D, int W,
                              const void *gate, int gate_ld, int *fused, int kv_fmt,
                              long long slot_bytes, void *workspace, size_t workspace_bytes,
                              int mode, int combine, int *bits, void *stream) {
    *fused = 0;
    *bits = 0;
    if (mode < -1 || mode > 2 || combine < -1 || combine > 1) return -4;
    if (T <= 0) return 0;
    if (D > 256 || D % 32 != 0) return -1;
    if (Hq % Hkv != 0) return -1;
    const int n_rep = Hq / Hkv;
    if (n_rep > QSA_MAX_REP) return -1;
    const int row_bytes = ty_kv_row_bytes(kv_fmt, Hkv, D);
    if (row_bytes == 0) return -1;
    const int mode_eff = mode == -1 ? 0 : mode;
    const int combine_eff = combine == -1 ? 0 : combine;

    cudaStream_t st = (cudaStream_t)stream;

    if (kv_fmt == KVQ_BF16) {
        launch_pdl(k_qsa_cache_write, dim3(T), dim3(256), 0, (cudaStream_t)(st), (const bf16 *)k, (const bf16 *)v, (bf16 *)k_cache,
                                             (bf16 *)v_cache, slot, pos, kv_len, T, Hkv, D, max_len);
        TY_CHECK(cudaGetLastError());
    } else {
        const int rc = ty_qsa_kv_write(k, v, k_cache, v_cache, slot, pos, kv_len, T, Hkv, D,
                                       max_len, kv_fmt, slot_bytes, stream);
        if (rc != 0) return rc;
    }

    const float scale = 1.0f / sqrtf((float)D); // host side: correctly rounded

    // Prefill-sized calls take the tensor-core tile-union kernel
    // (tenyak_qsa_tc.cu); decode and short verify calls keep flash-decoding.
    if (T >= 64 && mode_eff == 0) {
        // TENYAK_CHECK=qsa-attn-selfcheck=N: for N calls, also run the FMA kernel
        // (per query, fp32, no tensor cores) on a copy of q -- the call is in
        // place -- and report how far the tensor-core output is from it.
        static int sc_left = -1;
        if (sc_left < 0) {
            char b[32];  // the largest validated value is 10 characters (0x7fffffff / 2147483647)
            sc_left = ty_ns_get("TENYAK_CHECK", "qsa-attn-selfcheck", b, sizeof b) ? atoi(b) : 0;
        }
        const size_t nel = (size_t)T * Hq * D;
        bf16 *qcopy = nullptr;
        if (sc_left > 0 && cudaMalloc((void **)&qcopy, nel * sizeof(bf16)) == cudaSuccess)
            TY_CHECK(cudaMemcpyAsync(qcopy, q, nel * sizeof(bf16), cudaMemcpyDeviceToDevice, st));
        int tc_ran = 0;
        // the selfcheck compares ungated outputs
        const void *tc_gate = qcopy ? nullptr : gate;
        const int rc = ty_qsa_attention_tc_kv(q, out_idx, k_cache, v_cache, slot, pos, out, T, S,
                                              max_len, Hq, Hkv, D, W, tc_gate, gate_ld, kv_fmt,
                                              slot_bytes, workspace, workspace_bytes, stream,
                                              &tc_ran);
        if (rc != 0) return rc;
        if (tc_ran && tc_gate) *fused = 1;
        if (qcopy) {
            --sc_left;
            bf16 *ref = nullptr;
            if (tc_ran && cudaMalloc((void **)&ref, nel * sizeof(bf16)) == cudaSuccess) {
                const int qd = D / 32;
                const int nwb = (qd >= 4 && (qd % 2) == 0) ? qd / 2 : qd;
                const size_t smem = qsa_attn_smem_bytes(n_rep, D);
                dim3 grid(T, Hkv);
                QSA_LAUNCH_FMT(kv_fmt, k_qsa_attn, qd, nwb, grid, nwb * 32, smem, st,
                               (const bf16 *)qcopy, (const void *)k_cache, (const void *)v_cache,
                               out_idx, slot, ref, T, Hq, Hkv, D, W, max_len, n_rep, scale,
                               slot_bytes, row_bytes);
                TY_CHECK(cudaStreamSynchronize(st));
                std::vector<bf16> ha(nel), hb(nel);
                cudaMemcpy(ha.data(), ref, nel * sizeof(bf16), cudaMemcpyDeviceToHost);
                cudaMemcpy(hb.data(), out, nel * sizeof(bf16), cudaMemcpyDeviceToHost);
                size_t bad = 0, ulp2 = 0;
                double worst = 0, se = 0, sa = 0;
                for (size_t i = 0; i < nel; ++i) {
                    const float a = __bfloat162float(ha[i]), b = __bfloat162float(hb[i]);
                    sa += (double)a * a;
                    se += ((double)a - b) * ((double)a - b);
                    if (a != b) {
                        ++bad;
                        const double d = fabs((double)a - b);
                        if (d > worst) worst = d;
                        // more than one bf16 ulp apart
                        if (d > fabs((double)a) * (1.0 / 128) * 1.0001 + 1e-30) ++ulp2;
                    }
                }
                fprintf(stderr,
                        "[tenyak] qsa attn selfcheck T=%d: tc vs fma: %zu of %zu differ (%zu by "
                        "more than 1 ulp), max |d| %.3e, rel rms %.3e\n",
                        T, bad, nel, ulp2, worst, sa > 0 ? sqrt(se / sa) : 0.0);
                cudaFree(ref);
            }
            cudaFree(qcopy);
        }
        if (tc_ran) {
            *bits = TY_QSA_RAN_TC;
            return 0;
        }
    }

    if (mode_eff == 2 && kv_fmt == KVQ_BF16) {
        const size_t smem = (size_t)n_rep * D * sizeof(float) +
                            (size_t)n_rep * QSA_TILE * sizeof(float) * 2 +
                            (size_t)n_rep * 4 * sizeof(float) + (size_t)QSA_TILE * sizeof(int);
        dim3 grid(T, Hkv);
        k_qsa_attn_legacy<<<grid, 256, smem, st>>>(
            (const bf16 *)q, (const bf16 *)k_cache, (const bf16 *)v_cache, out_idx, slot,
            (bf16 *)out, T, Hq, Hkv, D, W, max_len, n_rep, scale);
        TY_CHECK(cudaGetLastError());
        *bits = TY_QSA_RAN_LEGACY;
        return 0;
    }

    // `qd` is forced by D: a warp's 32 lanes must cover exactly one key in the
    // QK phase.  `nwb` is free: see qsa_nwb.
    const int qd = D / 32;
    const int nwb = qsa_nwb(qd);
    const int threads = nwb * 32;
    const size_t smem = qsa_attn_smem_bytes(n_rep, D);

    // Flash-decoding: split the selected positions over enough blocks to fill
    // the GPU.  A decode step is T = 1 and Hkv = 2, which is two blocks; a
    // 2048-token prefill chunk is already 4096.  The chunk length is rounded up
    // to a whole number of keys per warp so no warp is left idle.
    const int want_blocks = 192;
    int nchunks = 1;
    int kpc = W;
    // Up to QSA_SPLIT_INVARIANT_T rows the split is the T = 1 split for every
    // row, so a row's attention is computed (and rounded) the same whatever
    // else is in the call: a speculative verify's rows then equal the
    // one-token decode steps they stand for.  Past it, the blocks are shared
    // out over the rows.
    constexpr int QSA_SPLIT_INVARIANT_T = TY_ROW_INVARIANT_MAX_T;
    if ((long long)T * Hkv < want_blocks && W > nwb) {
        const long long rows = T <= QSA_SPLIT_INVARIANT_T ? 1 : (long long)T;
        nchunks = (int)(((long long)want_blocks + rows * Hkv - 1) / (rows * Hkv));
        int per = (W + nchunks - 1) / nchunks;
        per = ((per + nwb - 1) / nwb) * nwb;
        if (per < nwb) per = nwb;
        kpc = per;
        nchunks = (W + kpc - 1) / kpc;
        if (nchunks < 1) nchunks = 1;
    }

    const int stride = n_rep * (D + 2);
    const size_t need = (size_t)T * Hkv * nchunks * stride * sizeof(float);
    float *ws = nullptr;
    if (nchunks > 1) {
        if (workspace && workspace_bytes >= need && need <= QSA_PART_BYTES) {
            ws = (float *)workspace;
        } else { // scratch unavailable: fall back to one block per (query, kv head)
            nchunks = 1;
            kpc = W;
        }
    }

    if (nchunks <= 1) {
        dim3 grid(T, Hkv);
        QSA_LAUNCH_FMT(kv_fmt, k_qsa_attn, qd, nwb, grid, threads, smem, st,
                       (const bf16 *)q, (const void *)k_cache, (const void *)v_cache, out_idx,
                       slot, (bf16 *)out, T, Hq, Hkv, D, W, max_len, n_rep, scale, slot_bytes,
                       row_bytes);
        TY_CHECK(cudaGetLastError());
        *bits = TY_QSA_RAN_FMA_SINGLE;
        return 0;
    }

    dim3 grid(nchunks, Hkv, T);
    QSA_LAUNCH_FMT(kv_fmt, k_qsa_attn_part, qd, nwb, grid, threads, smem, st,
                   (const bf16 *)q, (const void *)k_cache, (const void *)v_cache, out_idx, slot,
                   ws, T, Hq, Hkv, D, W, max_len, n_rep, scale, kpc, nchunks, slot_bytes,
                   row_bytes);
    TY_CHECK(cudaGetLastError());

    // `combine` option 1 is the serial online-softmax combine (per call, for A/B checks);
    // 0 is the two-pass combine.
    if (combine_eff == 1) {
        const int cthreads = 64;
        dim3 cgrid(T, Hkv * n_rep, (D + cthreads - 1) / cthreads);
        k_qsa_attn_comb<<<cgrid, cthreads, 0, st>>>(ws, (bf16 *)out, T, Hq, Hkv, D, n_rep, nchunks);
        TY_CHECK(cudaGetLastError());
        *bits = TY_QSA_RAN_FMA_SPLIT | TY_QSA_RAN_COMB_ONLINE;
    } else {
        const int cthreads = D < 256 ? ((D + 31) / 32) * 32 : 256;
        dim3 cgrid(T, Hkv * n_rep);
        launch_pdl(k_qsa_attn_comb2, dim3(cgrid), dim3(cthreads), 2 * nchunks * sizeof(float), (cudaStream_t)(st), ws, (bf16 *)out, T, Hq, Hkv, D, n_rep, nchunks);
        TY_CHECK(cudaGetLastError());
        *bits = TY_QSA_RAN_FMA_SPLIT | TY_QSA_RAN_COMB_TWOPASS;
    }
    return 0;
}
