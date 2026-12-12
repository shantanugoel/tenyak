// Inkling-2-Mini non-MMA (and attention/LM-head) CUDA kernels for sm_121.
//
// Conventions:
//   * Tensors are row-major; activations/weights are __nv_bfloat16 unless noted.
//   * Reductions and nonlinearities run in fp32 and round once on bf16 store.
//   * Multi-sequence batches pack contiguous sequence spans in [0, T) with
//     `seq_ids[t]` (slot index) and `positions[t]` (0-based token position).
//   * All `extern "C" int ty_inkling_*(..., void *stream)` entry points return 0
//     on success (or nonzero CUDA/validation error) and never synchronize.

#define PDL_GROUP 256
#include "tenyak_api.h"
#include "tenyak_kvq.cuh"
#include "tenyak_pdl.cuh"
#include "ty_common.cuh"
#include "ty_mma.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

__device__ __forceinline__ float to_f(bf16 v) { return ty_to_f(v); }
__device__ __forceinline__ bf16 to_b(float v) { return ty_to_b(v); }

__device__ __forceinline__ float warp_sum(float v) { return ty_warp_sum(v); }

__device__ __forceinline__ unsigned long long warp_max64(unsigned long long v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        unsigned long long o = __shfl_xor_sync(0xffffffffu, v, off);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ float block_sum(float v, float *sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < nw) ? sh[lane] : 0.0f;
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
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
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

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ void ty_ldm2(uint32_t (&r)[2], const bf16 *p) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(a));
}

__device__ __forceinline__ void ty_ldm4(uint32_t (&r)[4], const bf16 *p) {
    ty_ldmatrix_x4(r[0], r[1], r[2], r[3], p);
}

__device__ __forceinline__ void ty_ldm4t(uint32_t (&r)[4], const bf16 *p) {
    ty_ldmatrix_x4_trans(r[0], r[1], r[2], r[3], p);
}

__device__ __forceinline__ void ty_mma16816(float (&d)[4], const uint32_t (&a)[4],
                                            const uint32_t (&b)[2]) {
    ty_mma_m16n8k16_bf16(d, a, b[0], b[1]);
}

__device__ __forceinline__ uint32_t ty_pack2(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t *>(&v);
}

__device__ __forceinline__ float dot8_bf16_f32(const uint4 &w, const float *x) {
    const __nv_bfloat162 *wb = reinterpret_cast<const __nv_bfloat162 *>(&w);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(wb[i]);
        acc = fmaf(f.x, x[2 * i], acc);
        acc = fmaf(f.y, x[2 * i + 1], acc);
    }
    return acc;
}

__device__ __forceinline__ uint4 ld_stream(const void *p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_pre(const void *p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ float2 bf2(uint32_t u) {
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}

__device__ __forceinline__ float dot8(float acc, const uint4 &w, const uint4 &x) {
    float2 a, b;
    a = bf2(w.x); b = bf2(x.x); acc = fmaf(a.x, b.x, acc); acc = fmaf(a.y, b.y, acc);
    a = bf2(w.y); b = bf2(x.y); acc = fmaf(a.x, b.x, acc); acc = fmaf(a.y, b.y, acc);
    a = bf2(w.z); b = bf2(x.z); acc = fmaf(a.x, b.x, acc); acc = fmaf(a.y, b.y, acc);
    a = bf2(w.w); b = bf2(x.w); acc = fmaf(a.x, b.x, acc); acc = fmaf(a.y, b.y, acc);
    return acc;
}

__device__ __forceinline__ float load_state_val(const void *ptr, size_t idx, int is_f32) {
    return is_f32 ? static_cast<const float *>(ptr)[idx] : to_f(static_cast<const bf16 *>(ptr)[idx]);
}

// ============================================================================
// 1. Block Attention Residuals & Cross-Pass Messages
// ============================================================================

constexpr int ATTN_RES_MAX_M = 5;  // up to 4 blocks + 1 partial
constexpr int ATTN_RES_MAX_Q = 4;  // supports 1..=4 queries

__global__ void k_attn_res_ref(const bf16 *b0, const bf16 *b1, const bf16 *b2, const bf16 *b3,
                           const void *__restrict__ partial, const float *__restrict__ queries,
                           const bf16 *__restrict__ norm_weights, void *__restrict__ out,
                           int T, int H, int num_blocks, int num_q, int partial_is_f32, float eps) {
    pdl_trigger();
    pdl_wait_launder(b0, b1, b2, b3, partial, queries, norm_weights, out);

    const int t = blockIdx.x;
    if (t >= T) return;

    const int tid = threadIdx.x;
    const int M = num_blocks + 1;
    const bf16 *blocks[4] = {b0, b1, b2, b3};
    const size_t row_off = (size_t)t * H;

    __shared__ float red[33];
    __shared__ float sh_inv[ATTN_RES_MAX_M];
    __shared__ float sh_w[ATTN_RES_MAX_Q][ATTN_RES_MAX_M];
    __shared__ float sh_out_inv[ATTN_RES_MAX_Q];

    // Pass 1: unweighted RMSNorm inverse-RMS per state j in 0..M.
    float sq[ATTN_RES_MAX_M];
#pragma unroll
    for (int j = 0; j < ATTN_RES_MAX_M; ++j) sq[j] = 0.0f;

    for (int i = tid; i < H; i += blockDim.x) {
        const size_t idx = row_off + i;
        for (int j = 0; j < num_blocks; ++j) {
            float v = to_f(blocks[j][idx]);
            sq[j] += v * v;
        }
        float vp = load_state_val(partial, idx, partial_is_f32);
        sq[num_blocks] += vp * vp;
    }

    for (int j = 0; j < M; ++j) {
        float tot = block_sum(sq[j], red);
        if (tid == 0) sh_inv[j] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();

    // Pass 2: dot(S_hat[j], q[k]) for all k in 0..num_q, j in 0..M.
    float dots[ATTN_RES_MAX_Q][ATTN_RES_MAX_M];
#pragma unroll
    for (int k = 0; k < ATTN_RES_MAX_Q; ++k)
#pragma unroll
        for (int j = 0; j < ATTN_RES_MAX_M; ++j) dots[k][j] = 0.0f;

    for (int i = tid; i < H; i += blockDim.x) {
        const size_t idx = row_off + i;
        float shat[ATTN_RES_MAX_M];
        for (int j = 0; j < num_blocks; ++j) shat[j] = to_f(blocks[j][idx]) * sh_inv[j];
        shat[num_blocks] = load_state_val(partial, idx, partial_is_f32) * sh_inv[num_blocks];

        for (int k = 0; k < num_q; ++k) {
            float qv = queries[(size_t)k * H + i];
            for (int j = 0; j < M; ++j) dots[k][j] += shat[j] * qv;
        }
    }

    const float scale = rsqrtf((float)H);
    for (int k = 0; k < num_q; ++k) {
        float logits[ATTN_RES_MAX_M];
        float mx = -INFINITY;
        for (int j = 0; j < M; ++j) {
            float s = block_sum(dots[k][j], red) * scale;
            logits[j] = s;
            mx = fmaxf(mx, s);
        }
        if (tid == 0) {
            float l = 0.0f;
            for (int j = 0; j < M; ++j) {
                float e = expf(logits[j] - mx);
                sh_w[k][j] = e;
                l += e;
            }
            float inv_l = 1.0f / l;
            for (int j = 0; j < M; ++j) sh_w[k][j] *= inv_l;
        }
    }
    __syncthreads();

    // Pass 3: weighted sum (plus optional fused Inkling2LoopRMSNorm -> bf16).
    if (norm_weights == nullptr) {
        float *fout = static_cast<float *>(out);
        for (int i = tid; i < H; i += blockDim.x) {
            const size_t idx = row_off + i;
            float shat[ATTN_RES_MAX_M];
            for (int j = 0; j < num_blocks; ++j) shat[j] = to_f(blocks[j][idx]) * sh_inv[j];
            shat[num_blocks] = load_state_val(partial, idx, partial_is_f32) * sh_inv[num_blocks];

            for (int k = 0; k < num_q; ++k) {
                float acc = 0.0f;
                for (int j = 0; j < M; ++j) acc += sh_w[k][j] * shat[j];
                fout[((size_t)k * T + t) * H + i] = acc;
            }
        }
        return;
    }

    // Fused RMSNorm path: compute weighted sum + sum-of-squares, then normalize and write bf16.
    constexpr int MAX_REG_E = 16;  // covers H <= 4096 with 256 threads
    const bool use_regs = (H <= (int)blockDim.x * MAX_REG_E);
    float reg_val[ATTN_RES_MAX_Q][MAX_REG_E];
    float out_sq[ATTN_RES_MAX_Q];
#pragma unroll
    for (int k = 0; k < ATTN_RES_MAX_Q; ++k) out_sq[k] = 0.0f;

    int step = 0;
    for (int i = tid; i < H; i += blockDim.x, ++step) {
        const size_t idx = row_off + i;
        float shat[ATTN_RES_MAX_M];
        for (int j = 0; j < num_blocks; ++j) shat[j] = to_f(blocks[j][idx]) * sh_inv[j];
        shat[num_blocks] = load_state_val(partial, idx, partial_is_f32) * sh_inv[num_blocks];

        for (int k = 0; k < num_q; ++k) {
            float acc = 0.0f;
            for (int j = 0; j < M; ++j) acc += sh_w[k][j] * shat[j];
            out_sq[k] += acc * acc;
            if (use_regs) reg_val[k][step] = acc;
        }
    }

    for (int k = 0; k < num_q; ++k) {
        float tot = block_sum(out_sq[k], red);
        if (tid == 0) sh_out_inv[k] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();

    bf16 *bout = static_cast<bf16 *>(out);
    step = 0;
    for (int i = tid; i < H; i += blockDim.x, ++step) {
        if (use_regs) {
            for (int k = 0; k < num_q; ++k) {
                float wv = to_f(norm_weights[(size_t)k * H + i]);
                bout[((size_t)k * T + t) * H + i] = to_b(wv * (reg_val[k][step] * sh_out_inv[k]));
            }
        } else {
            const size_t idx = row_off + i;
            float shat[ATTN_RES_MAX_M];
            for (int j = 0; j < num_blocks; ++j) shat[j] = to_f(blocks[j][idx]) * sh_inv[j];
            shat[num_blocks] = load_state_val(partial, idx, partial_is_f32) * sh_inv[num_blocks];
            for (int k = 0; k < num_q; ++k) {
                float acc = 0.0f;
                for (int j = 0; j < M; ++j) acc += sh_w[k][j] * shat[j];
                float wv = to_f(norm_weights[(size_t)k * H + i]);
                bout[((size_t)k * T + t) * H + i] = to_b(wv * (acc * sh_out_inv[k]));
            }
        }
    }
}

// One block per (t, l): computes [l, 0..3, t, :] = (q, k, v, mlp) messages.
__global__ void k_cross_pass_msgs(const bf16 *__restrict__ b_prev,
                                  const void *__restrict__ partial_prev,
                                  const float *__restrict__ q_mlp_queries,
                                  const float *__restrict__ kv_queries,
                                  float *__restrict__ msg_out,
                                  int T, int H, int L_core, int partial_is_f32, float eps) {
    pdl_trigger();
    pdl_wait_launder(b_prev, partial_prev, q_mlp_queries, kv_queries, msg_out);

    const int t = blockIdx.x;
    const int l = blockIdx.y;
    if (t >= T || l >= L_core) return;

    const int tid = threadIdx.x;
    const size_t row_off = (size_t)t * H;
    const bool has_b = (b_prev != nullptr);

    __shared__ float red[33];
    __shared__ float sh_inv[2];
    __shared__ float sh_w[4][2];

    float sq0 = 0.0f;
    float sq1 = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        const size_t idx = row_off + i;
        if (has_b) {
            float v0 = to_f(b_prev[idx]);
            sq0 += v0 * v0;
        }
        float v1 = load_state_val(partial_prev, idx, partial_is_f32);
        sq1 += v1 * v1;
    }
    if (has_b) {
        float tot0 = block_sum(sq0, red);
        if (tid == 0) sh_inv[0] = rsqrtf(tot0 / (float)H + eps);
    }
    float tot1 = block_sum(sq1, red);
    if (tid == 0) sh_inv[has_b ? 1 : 0] = rsqrtf(tot1 / (float)H + eps);
    __syncthreads();

    const float *qp[4] = {
        q_mlp_queries + (size_t)(2 * l + 0) * H,  // 0: q
        kv_queries + (size_t)(2 * l + 0) * H,     // 1: k
        kv_queries + (size_t)(2 * l + 1) * H,     // 2: v
        q_mlp_queries + (size_t)(2 * l + 1) * H,  // 3: mlp
    };

    float dots[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    if (has_b) {
        const float inv0 = sh_inv[0];
        const float inv1 = sh_inv[1];
        for (int i = tid; i < H; i += blockDim.x) {
            const size_t idx = row_off + i;
            const float s0 = to_f(b_prev[idx]) * inv0;
            const float s1 = load_state_val(partial_prev, idx, partial_is_f32) * inv1;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                float qv = qp[m][i];
                dots[m][0] += s0 * qv;
                dots[m][1] += s1 * qv;
            }
        }
        const float scale = rsqrtf((float)H);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            float d0 = block_sum(dots[m][0], red) * scale;
            float d1 = block_sum(dots[m][1], red) * scale;
            if (tid == 0) {
                float mx = fmaxf(d0, d1);
                float e0 = expf(d0 - mx);
                float e1 = expf(d1 - mx);
                float inv_l = 1.0f / (e0 + e1);
                sh_w[m][0] = e0 * inv_l;
                sh_w[m][1] = e1 * inv_l;
            }
        }
        __syncthreads();

        for (int i = tid; i < H; i += blockDim.x) {
            const size_t idx = row_off + i;
            const float s0 = to_f(b_prev[idx]) * inv0;
            const float s1 = load_state_val(partial_prev, idx, partial_is_f32) * inv1;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                msg_out[(((size_t)l * 4 + m) * T + t) * H + i] = sh_w[m][0] * s0 + sh_w[m][1] * s1;
            }
        }
    } else {
        const float inv0 = sh_inv[0];
        for (int i = tid; i < H; i += blockDim.x) {
            const size_t idx = row_off + i;
            const float s0 = load_state_val(partial_prev, idx, partial_is_f32) * inv0;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                msg_out[(((size_t)l * 4 + m) * T + t) * H + i] = s0;
            }
        }
    }
}

// Single-layer variant: computes [4, T, H] for layer `l` only (eliminates L_core * 4 * T * H buffer).
__global__ void k_cross_pass_msgs_layer_ref(const bf16 *__restrict__ b_prev,
                                        const void *__restrict__ partial_prev,
                                        const float *__restrict__ q_mlp_queries,
                                        const float *__restrict__ kv_queries,
                                        float *__restrict__ msg_out,
                                        int T, int H, int l, int partial_is_f32, float eps) {
    pdl_trigger();
    pdl_wait_launder(b_prev, partial_prev, q_mlp_queries, kv_queries, msg_out);

    const int t = blockIdx.x;
    if (t >= T) return;

    const int tid = threadIdx.x;
    const size_t row_off = (size_t)t * H;
    const bool has_b = (b_prev != nullptr);

    __shared__ float red[33];
    __shared__ float sh_inv[2];
    __shared__ float sh_w[4][2];

    float sq0 = 0.0f;
    float sq1 = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        const size_t idx = row_off + i;
        if (has_b) {
            float v0 = to_f(b_prev[idx]);
            sq0 += v0 * v0;
        }
        float v1 = load_state_val(partial_prev, idx, partial_is_f32);
        sq1 += v1 * v1;
    }
    if (has_b) {
        float tot0 = block_sum(sq0, red);
        if (tid == 0) sh_inv[0] = rsqrtf(tot0 / (float)H + eps);
    }
    float tot1 = block_sum(sq1, red);
    if (tid == 0) sh_inv[has_b ? 1 : 0] = rsqrtf(tot1 / (float)H + eps);
    __syncthreads();

    const float *qp[4] = {
        q_mlp_queries + (size_t)(2 * l + 0) * H,
        kv_queries + (size_t)(2 * l + 0) * H,
        kv_queries + (size_t)(2 * l + 1) * H,
        q_mlp_queries + (size_t)(2 * l + 1) * H,
    };

    if (has_b) {
        float dots[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        const float inv0 = sh_inv[0];
        const float inv1 = sh_inv[1];
        for (int i = tid; i < H; i += blockDim.x) {
            const size_t idx = row_off + i;
            const float s0 = to_f(b_prev[idx]) * inv0;
            const float s1 = load_state_val(partial_prev, idx, partial_is_f32) * inv1;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                float qv = qp[m][i];
                dots[m][0] += s0 * qv;
                dots[m][1] += s1 * qv;
            }
        }
        const float scale = rsqrtf((float)H);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            float d0 = block_sum(dots[m][0], red) * scale;
            float d1 = block_sum(dots[m][1], red) * scale;
            if (tid == 0) {
                float mx = fmaxf(d0, d1);
                float e0 = expf(d0 - mx);
                float e1 = expf(d1 - mx);
                float inv_l = 1.0f / (e0 + e1);
                sh_w[m][0] = e0 * inv_l;
                sh_w[m][1] = e1 * inv_l;
            }
        }
        __syncthreads();

        for (int i = tid; i < H; i += blockDim.x) {
            const size_t idx = row_off + i;
            const float s0 = to_f(b_prev[idx]) * inv0;
            const float s1 = load_state_val(partial_prev, idx, partial_is_f32) * inv1;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                msg_out[((size_t)m * T + t) * H + i] = sh_w[m][0] * s0 + sh_w[m][1] * s1;
            }
        }
    } else {
        const float inv0 = sh_inv[0];
        for (int i = tid; i < H; i += blockDim.x) {
            const size_t idx = row_off + i;
            const float s0 = load_state_val(partial_prev, idx, partial_is_f32) * inv0;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                msg_out[((size_t)m * T + t) * H + i] = s0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fix A (#66): the loop-state kernels without serial block reductions.
//
// `k_attn_res_ref` and its two siblings above are the original kernels, kept untouched:
// they reduce one value at a time (up to 23 block_sum calls, three __syncthreads each, and
// per-thread arrays indexed by a runtime j / step, i.e. 528 B of local-memory stack).  The
// kernels below compute the same bits with the loops unrolled on NB / NQ / RE (every array in
// registers, no stack) and the reductions batched: one shared-memory round reduces every value
// of a pass at once.  A value's reduction tree is block_sum's, unchanged: `warp_sum` of its 32
// lane values (xor 16, 8, 4, 2, 1), one partial per warp in shared memory, then warp 0's
// `warp_sum` of those partials with the lanes >= nw zero-filled.  Which warp performs that
// second step does not change the tree.  The element-to-thread map (i = tid + s * 256), the
// order each thread accumulates in and every expression are the original's, so every output
// is bit-identical (inkattncheck holds that).  The 256-thread block is a template constant:
// a different blockDim would change the trees.
//
// The softmax, rsqrtf and expf run in every thread instead of thread 0 alone: the same
// instructions on the same bits, so every thread gets thread 0's value, with no shared-memory
// round trip and no extra barrier.
//
// `NEG` is the check's negative control: the per-warp partials of lanes 1 and 2 swap places in the
// second step (a different tree).  No cost in the real kernels (a different instantiation).
// ---------------------------------------------------------------------------
constexpr int BSN_NW = 8;            // warps in the 256-thread blocks these kernels launch with
constexpr int BSN_LD = BSN_NW + 1;   // odd row stride of the per-warp partials: no bank conflicts

// Block-wide sum of N values at once: v[j] = block_sum(v[j]) for every j.  `sh` holds
// N * BSN_LD floats and `res` N floats, both used for this call only (a later call takes its own
// buffers, so no barrier separates a read of one call from the writes of the next).
template <int N, bool NEG>
__device__ __forceinline__ void block_sum_n(float (&v)[N], float *sh, float *res) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float x = warp_sum(v[j]);
        if (lane == 0) sh[j * BSN_LD + warp] = x;
    }
    __syncthreads();
    for (int j = warp; j < N; j += BSN_NW) {
        float x = 0.0f;
        // NEG: lanes 1 and 2 swap places.  (A reversed lane order would be the same tree: l -> 7 - l
        // is l ^ 7, and the xor butterfly maps onto itself.)
        if (lane < BSN_NW) x = sh[j * BSN_LD + (NEG ? (lane == 1 ? 2 : (lane == 2 ? 1 : lane)) : lane)];
        x = warp_sum(x);
        if (lane == 0) res[j] = x;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < N; ++j) v[j] = res[j];
}

// One 256-thread block per row; RE = elements per thread (H <= 256 * RE); NB blocks + 1 partial.
template <int NB, int NQ, bool NORM, int RE, bool NEG>
__global__ void __launch_bounds__(256)
k_attn_res_v2(const bf16 *b0, const bf16 *b1, const bf16 *b2, const bf16 *b3,
              const void *__restrict__ partial, const float *__restrict__ queries,
              const bf16 *__restrict__ norm_weights, void *__restrict__ out, int T, int H,
              int partial_is_f32, float eps) {
    pdl_trigger();
    pdl_wait_launder(b0, b1, b2, b3, partial, queries, norm_weights, out);

    const int t = blockIdx.x;
    if (t >= T) return;

    constexpr int M = NB + 1;
    const int tid = threadIdx.x;
    const bf16 *blocks[4] = {b0, b1, b2, b3};
    const size_t row_off = (size_t)t * H;

    __shared__ float sh1[M * BSN_LD];
    __shared__ float r1[M];
    __shared__ float sh2[NQ * M * BSN_LD];
    __shared__ float r2[NQ * M];
    __shared__ float sh3[NQ * BSN_LD];
    __shared__ float r3[NQ];

    // The states, once, in registers (the original re-reads them from L2 in each of its passes).
    float st[M][RE];
#pragma unroll
    for (int s = 0; s < RE; ++s) {
        const int i = tid + s * 256;
        if (i < H) {
            const size_t idx = row_off + i;
#pragma unroll
            for (int j = 0; j < NB; ++j) st[j][s] = to_f(blocks[j][idx]);
            st[NB][s] = load_state_val(partial, idx, partial_is_f32);
        } else {
#pragma unroll
            for (int j = 0; j < M; ++j) st[j][s] = 0.0f;
        }
    }

    // Pass 1: unweighted RMSNorm inverse-RMS per state.
    float sq[M];
#pragma unroll
    for (int j = 0; j < M; ++j) sq[j] = 0.0f;
#pragma unroll
    for (int s = 0; s < RE; ++s) {
        if (tid + s * 256 < H) {
#pragma unroll
            for (int j = 0; j < M; ++j) sq[j] += st[j][s] * st[j][s];
        }
    }
    block_sum_n<M, NEG>(sq, sh1, r1);
    float inv[M];
#pragma unroll
    for (int j = 0; j < M; ++j) inv[j] = rsqrtf(sq[j] / (float)H + eps);

    // Pass 2: dot(S_hat[j], q[k]).
    float d[NQ * M];
#pragma unroll
    for (int x = 0; x < NQ * M; ++x) d[x] = 0.0f;
#pragma unroll
    for (int s = 0; s < RE; ++s) {
        const int i = tid + s * 256;
        if (i < H) {
            float shat[M];
#pragma unroll
            for (int j = 0; j < M; ++j) shat[j] = st[j][s] * inv[j];
#pragma unroll
            for (int k = 0; k < NQ; ++k) {
                const float qv = queries[(size_t)k * H + i];
#pragma unroll
                for (int j = 0; j < M; ++j) d[k * M + j] += shat[j] * qv;
            }
        }
    }
    block_sum_n<NQ * M, NEG>(d, sh2, r2);

    const float scale = rsqrtf((float)H);
    float w[NQ][M];
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        float logits[M];
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < M; ++j) {
            const float sc = d[k * M + j] * scale;
            logits[j] = sc;
            mx = fmaxf(mx, sc);
        }
        float l = 0.0f;
#pragma unroll
        for (int j = 0; j < M; ++j) {
            const float e = expf(logits[j] - mx);
            w[k][j] = e;
            l += e;
        }
        const float inv_l = 1.0f / l;
#pragma unroll
        for (int j = 0; j < M; ++j) w[k][j] *= inv_l;
    }

    // Pass 3: weighted sum (plus the optional fused Inkling2LoopRMSNorm -> bf16).
    if constexpr (!NORM) {
        float *fout = static_cast<float *>(out);
#pragma unroll
        for (int s = 0; s < RE; ++s) {
            const int i = tid + s * 256;
            if (i < H) {
                float shat[M];
#pragma unroll
                for (int j = 0; j < M; ++j) shat[j] = st[j][s] * inv[j];
#pragma unroll
                for (int k = 0; k < NQ; ++k) {
                    float acc = 0.0f;
#pragma unroll
                    for (int j = 0; j < M; ++j) acc += w[k][j] * shat[j];
                    fout[((size_t)k * T + t) * H + i] = acc;
                }
            }
        }
    } else {
        float rv[NQ][RE];
        float out_sq[NQ];
#pragma unroll
        for (int k = 0; k < NQ; ++k) out_sq[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < RE; ++s) {
            if (tid + s * 256 < H) {
                float shat[M];
#pragma unroll
                for (int j = 0; j < M; ++j) shat[j] = st[j][s] * inv[j];
#pragma unroll
                for (int k = 0; k < NQ; ++k) {
                    float acc = 0.0f;
#pragma unroll
                    for (int j = 0; j < M; ++j) acc += w[k][j] * shat[j];
                    out_sq[k] += acc * acc;
                    rv[k][s] = acc;
                }
            }
        }
        block_sum_n<NQ, NEG>(out_sq, sh3, r3);
        float oinv[NQ];
#pragma unroll
        for (int k = 0; k < NQ; ++k) oinv[k] = rsqrtf(out_sq[k] / (float)H + eps);

        bf16 *bout = static_cast<bf16 *>(out);
#pragma unroll
        for (int s = 0; s < RE; ++s) {
            const int i = tid + s * 256;
            if (i < H) {
#pragma unroll
                for (int k = 0; k < NQ; ++k) {
                    const float wv = to_f(norm_weights[(size_t)k * H + i]);
                    bout[((size_t)k * T + t) * H + i] = to_b(wv * (rv[k][s] * oinv[k]));
                }
            }
        }
    }
}

// k_cross_pass_msgs_layer without the serial reductions: [4, T, H] messages for loop layer l.
template <bool HAS_B, int RE, bool NEG>
__global__ void __launch_bounds__(256)
k_cross_pass_msgs_layer_v2(const bf16 *__restrict__ b_prev, const void *__restrict__ partial_prev,
                           const float *__restrict__ q_mlp_queries,
                           const float *__restrict__ kv_queries, float *__restrict__ msg_out,
                           int T, int H, int l, int partial_is_f32, float eps) {
    pdl_trigger();
    pdl_wait_launder(b_prev, partial_prev, q_mlp_queries, kv_queries, msg_out);

    const int t = blockIdx.x;
    if (t >= T) return;

    const int tid = threadIdx.x;
    const size_t row_off = (size_t)t * H;

    __shared__ float sh1[2 * BSN_LD];
    __shared__ float r1[2];
    __shared__ float sh2[8 * BSN_LD];
    __shared__ float r2[8];

    float bv[RE], pv[RE];
#pragma unroll
    for (int s = 0; s < RE; ++s) {
        const int i = tid + s * 256;
        bv[s] = 0.0f;
        pv[s] = 0.0f;
        if (i < H) {
            const size_t idx = row_off + i;
            if (HAS_B) bv[s] = to_f(b_prev[idx]);
            pv[s] = load_state_val(partial_prev, idx, partial_is_f32);
        }
    }

    constexpr int NS = HAS_B ? 2 : 1;
    float sq[NS];
#pragma unroll
    for (int x = 0; x < NS; ++x) sq[x] = 0.0f;
#pragma unroll
    for (int s = 0; s < RE; ++s) {
        if (tid + s * 256 < H) {
            if (HAS_B) sq[0] += bv[s] * bv[s];
            sq[NS - 1] += pv[s] * pv[s];
        }
    }
    block_sum_n<NS, NEG>(sq, sh1, r1);
    float inv[NS];
#pragma unroll
    for (int x = 0; x < NS; ++x) inv[x] = rsqrtf(sq[x] / (float)H + eps);

    const float *qp[4] = {
        q_mlp_queries + (size_t)(2 * l + 0) * H,
        kv_queries + (size_t)(2 * l + 0) * H,
        kv_queries + (size_t)(2 * l + 1) * H,
        q_mlp_queries + (size_t)(2 * l + 1) * H,
    };

    if constexpr (HAS_B) {
        const float inv0 = inv[0];
        const float inv1 = inv[1];
        float d[8];
#pragma unroll
        for (int x = 0; x < 8; ++x) d[x] = 0.0f;
#pragma unroll
        for (int s = 0; s < RE; ++s) {
            const int i = tid + s * 256;
            if (i < H) {
                const float s0 = bv[s] * inv0;
                const float s1 = pv[s] * inv1;
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const float qv = qp[m][i];
                    d[m * 2 + 0] += s0 * qv;
                    d[m * 2 + 1] += s1 * qv;
                }
            }
        }
        block_sum_n<8, NEG>(d, sh2, r2);
        const float scale = rsqrtf((float)H);
        float w[4][2];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float d0 = d[m * 2 + 0] * scale;
            const float d1 = d[m * 2 + 1] * scale;
            const float mx = fmaxf(d0, d1);
            const float e0 = expf(d0 - mx);
            const float e1 = expf(d1 - mx);
            const float inv_l = 1.0f / (e0 + e1);
            w[m][0] = e0 * inv_l;
            w[m][1] = e1 * inv_l;
        }
#pragma unroll
        for (int s = 0; s < RE; ++s) {
            const int i = tid + s * 256;
            if (i < H) {
                const float s0 = bv[s] * inv0;
                const float s1 = pv[s] * inv1;
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    msg_out[((size_t)m * T + t) * H + i] = w[m][0] * s0 + w[m][1] * s1;
                }
            }
        }
    } else {
        const float inv0 = inv[0];
#pragma unroll
        for (int s = 0; s < RE; ++s) {
            const int i = tid + s * 256;
            if (i < H) {
                const float s0 = pv[s] * inv0;
#pragma unroll
                for (int m = 0; m < 4; ++m) msg_out[((size_t)m * T + t) * H + i] = s0;
            }
        }
    }
}

// k_msg_gate_prep without the two serial reductions: [RMSNorm_unw(h) || RMSNorm_unw(m)] -> bf16.
template <int RE, bool NEG>
__global__ void __launch_bounds__(256)
k_msg_gate_prep_v2(const float *__restrict__ h, const float *__restrict__ m,
                   bf16 *__restrict__ out, int T, int H, float eps) {
    pdl_trigger();
    pdl_wait_launder(h, m, out);

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;

    __shared__ float sh1[2 * BSN_LD];
    __shared__ float r1[2];

    const float *hr = h + (size_t)t * H;
    const float *mr = m + (size_t)t * H;
    bf16 *orow = out + (size_t)t * 2 * H;

    float hv[RE], mv[RE];
    float sq[2] = {0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < RE; ++s) {
        const int i = tid + s * 256;
        hv[s] = 0.0f;
        mv[s] = 0.0f;
        if (i < H) {
            hv[s] = hr[i];
            mv[s] = mr[i];
            sq[0] += hv[s] * hv[s];
            sq[1] += mv[s] * mv[s];
        }
    }
    block_sum_n<2, NEG>(sq, sh1, r1);
    const float inv_h = rsqrtf(sq[0] / (float)H + eps);
    const float inv_m = rsqrtf(sq[1] / (float)H + eps);
#pragma unroll
    for (int s = 0; s < RE; ++s) {
        const int i = tid + s * 256;
        if (i < H) {
            orow[i] = to_b(hv[s] * inv_h);
            orow[H + i] = to_b(mv[s] * inv_m);
        }
    }
}

// Elements per thread of the rows these kernels take (H <= 256 * RE); a longer row runs the _ref
// kernel, as does anything the templates do not cover.
constexpr int LOOPK_RE_LO = 9;    // H <= 2304: Inkling-2-Mini (H = 2304)
constexpr int LOOPK_RE_HI = 10;   // H <= 2560

struct AttnResArgs {
    const bf16 *b0, *b1, *b2, *b3;
    const void *partial;
    const float *queries;
    const bf16 *norm_weights;
    void *out;
    int T, H, partial_is_f32;
    float eps;
};

template <int NB, int NQ, bool NORM, int RE, bool NEG>
static cudaError_t attn_res_go(const AttnResArgs &a, cudaStream_t st) {
    return launch_pdl(k_attn_res_v2<NB, NQ, NORM, RE, NEG>, dim3(a.T), dim3(256), 0, st, a.b0, a.b1,
                      a.b2, a.b3, a.partial, a.queries, a.norm_weights, a.out, a.T, a.H,
                      a.partial_is_f32, a.eps);
}

template <int NQ, bool NORM, int RE, bool NEG>
static cudaError_t attn_res_nb(int nb, const AttnResArgs &a, cudaStream_t st) {
    switch (nb) {
    case 0: return attn_res_go<0, NQ, NORM, RE, NEG>(a, st);
    case 1: return attn_res_go<1, NQ, NORM, RE, NEG>(a, st);
    case 2: return attn_res_go<2, NQ, NORM, RE, NEG>(a, st);
    case 3: return attn_res_go<3, NQ, NORM, RE, NEG>(a, st);
    default: return attn_res_go<4, NQ, NORM, RE, NEG>(a, st);
    }
}

template <int RE, bool NEG>
static cudaError_t attn_res_nq(int nb, int nq, bool norm, const AttnResArgs &a, cudaStream_t st) {
    if (nq == 1) return norm ? attn_res_nb<1, true, RE, NEG>(nb, a, st) : attn_res_nb<1, false, RE, NEG>(nb, a, st);
    return norm ? attn_res_nb<3, true, RE, NEG>(nb, a, st) : attn_res_nb<3, false, RE, NEG>(nb, a, st);
}

// ============================================================================
// 2. Cross-Pass Message Gates
// ============================================================================

__global__ void k_msg_gate_prep_ref(const float *__restrict__ h, const float *__restrict__ m,
                                bf16 *__restrict__ out, int T, int H, float eps) {
    pdl_trigger();
    pdl_wait_launder(h, m, out);

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;

    __shared__ float red[33];
    __shared__ float sh_inv[2];

    const float *hr = h + (size_t)t * H;
    const float *mr = m + (size_t)t * H;
    bf16 *orow = out + (size_t)t * 2 * H;

    float sq_h = 0.0f;
    float sq_m = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float hv = hr[i];
        float mv = mr[i];
        sq_h += hv * hv;
        sq_m += mv * mv;
    }
    float th = block_sum(sq_h, red);
    float tm = block_sum(sq_m, red);
    if (tid == 0) {
        sh_inv[0] = rsqrtf(th / (float)H + eps);
        sh_inv[1] = rsqrtf(tm / (float)H + eps);
    }
    __syncthreads();

    const float inv_h = sh_inv[0];
    const float inv_m = sh_inv[1];
    for (int i = tid; i < H; i += blockDim.x) {
        orow[i] = to_b(hr[i] * inv_h);
        orow[H + i] = to_b(mr[i] * inv_m);
    }
}

__global__ void k_msg_gate_apply(const float *__restrict__ h, const float *__restrict__ m,
                                 const void *__restrict__ forget_raw,
                                 const void *__restrict__ gain_raw,
                                 const bf16 *__restrict__ norm_w, bf16 *__restrict__ out,
                                 int T, int H, int raw_is_f32, float eps) {
    pdl_trigger();
    pdl_wait_launder(h, m, forget_raw, gain_raw, norm_w, out);

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const size_t row_off = (size_t)t * H;

    if (norm_w == nullptr) {
        for (int i = tid; i < H; i += blockDim.x) {
            const size_t idx = row_off + i;
            float fg = tanhf(load_state_val(forget_raw, idx, raw_is_f32));
            float gg = tanhf(load_state_val(gain_raw, idx, raw_is_f32));
            out[idx] = to_b((1.0f - fg) * h[idx] + gg * m[idx]);
        }
        return;
    }

    __shared__ float red[33];
    __shared__ float sh_inv;

    constexpr int MAX_REG_E = 16;  // covers H <= 4096 with 256 threads
    const bool use_regs = (H <= (int)blockDim.x * MAX_REG_E);
    float reg_val[MAX_REG_E];

    float sq = 0.0f;
    int step = 0;
    for (int i = tid; i < H; i += blockDim.x, ++step) {
        const size_t idx = row_off + i;
        float fg = tanhf(load_state_val(forget_raw, idx, raw_is_f32));
        float gg = tanhf(load_state_val(gain_raw, idx, raw_is_f32));
        float v = (1.0f - fg) * h[idx] + gg * m[idx];
        sq += v * v;
        if (use_regs) reg_val[step] = v;
    }
    float tot = block_sum(sq, red);
    if (tid == 0) sh_inv = rsqrtf(tot / (float)H + eps);
    __syncthreads();

    const float inv = sh_inv;
    step = 0;
    for (int i = tid; i < H; i += blockDim.x, ++step) {
        const size_t idx = row_off + i;
        float v;
        if (use_regs) {
            v = reg_val[step];
        } else {
            float fg = tanhf(load_state_val(forget_raw, idx, raw_is_f32));
            float gg = tanhf(load_state_val(gain_raw, idx, raw_is_f32));
            v = (1.0f - fg) * h[idx] + gg * m[idx];
        }
        out[idx] = to_b(to_f(norm_w[i]) * (v * inv));
    }
}

// Fused msg_gate up-projection (forget + gain) + gate apply + optional RMSNorm.
// 2-stage split for small T (T <= 16): splits H into 128-row tiles across blocks for full SM utilization,
// strictly row-invariant (fixed tile reduction order independent of T).
constexpr int MG_PART_ROWS = 128;

__global__ __launch_bounds__(256) void k_msg_gate_up_part(
    const float *__restrict__ h, const float *__restrict__ m,
    const bf16 *__restrict__ msg_low, const bf16 *__restrict__ forget_w,
    const bf16 *__restrict__ gain_w, float *__restrict__ tmp_val,
    float *__restrict__ tmp_sq, int T, int H, int gate_rank, int n_tiles) {
    pdl_trigger();
    pdl_wait_launder(h, m, msg_low, forget_w, gain_w, tmp_val, tmp_sq);

    const int tile = blockIdx.x;
    const int t = blockIdx.y;
    if (tile >= n_tiles || t >= T) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_warp = lane >> 3;
    const int g_lane = lane & 7;

    __shared__ float sh_low[256];
    __shared__ float sh_red[33];

    const bf16 *lr = msg_low + (size_t)t * gate_rank;
    for (int k = tid; k < gate_rank; k += blockDim.x) sh_low[k] = to_f(lr[k]);
    __syncthreads();

    const bool vec_k8 = ((gate_rank & 7) == 0) &&
                        (((((uintptr_t)forget_w) | ((uintptr_t)gain_w)) & 15) == 0);
    const int k8_lim = gate_rank >> 3;
    const int base_i = tile * MG_PART_ROWS;

    float sq = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int row = base_i + (it * 8 + warp) * 4 + r_in_warp;
        float fg = 0.0f;
        float gg = 0.0f;
        if (row < H) {
            if (vec_k8) {
                const uint4 *fwp = reinterpret_cast<const uint4 *>(forget_w + (size_t)row * gate_rank);
                const uint4 *gwp = reinterpret_cast<const uint4 *>(gain_w + (size_t)row * gate_rank);
                for (int k8 = g_lane; k8 < k8_lim; k8 += 8) {
                    const uint4 fw = __ldg(fwp + k8);
                    const uint4 gw = __ldg(gwp + k8);
                    fg += dot8_bf16_f32(fw, &sh_low[k8 * 8]);
                    gg += dot8_bf16_f32(gw, &sh_low[k8 * 8]);
                }
            } else {
                const bf16 *fwp = forget_w + (size_t)row * gate_rank;
                const bf16 *gwp = gain_w + (size_t)row * gate_rank;
                for (int k = g_lane; k < gate_rank; k += 8) {
                    const float lv = sh_low[k];
                    fg = fmaf(lv, to_f(fwp[k]), fg);
                    gg = fmaf(lv, to_f(gwp[k]), gg);
                }
            }
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            fg += __shfl_xor_sync(0xffffffffu, fg, off);
            gg += __shfl_xor_sync(0xffffffffu, gg, off);
        }
        if (row < H && g_lane == 0) {
            const size_t idx = (size_t)t * H + row;
            const float val = (1.0f - tanhf(fg)) * h[idx] + tanhf(gg) * m[idx];
            tmp_val[idx] = val;
            sq += val * val;
        }
    }

    const float tot = block_sum(sq, sh_red);
    if (tid == 0) tmp_sq[(size_t)t * n_tiles + tile] = tot;
}

__global__ __launch_bounds__(256) void k_msg_gate_norm_write(
    const float *__restrict__ tmp_val, const float *__restrict__ tmp_sq,
    const bf16 *__restrict__ norm_w, bf16 *__restrict__ out, int T, int H,
    int n_tiles, float eps) {
    pdl_trigger();
    pdl_wait_launder(tmp_val, tmp_sq, norm_w, out);

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const float *vr = tmp_val + (size_t)t * H;
    bf16 *orow = out + (size_t)t * H;

    if (norm_w == nullptr) {
        for (int i = tid; i < H; i += blockDim.x) orow[i] = to_b(vr[i]);
        return;
    }

    __shared__ float sh_red[33];
    __shared__ float sh_inv;

    float sq = 0.0f;
    for (int j = tid; j < n_tiles; j += blockDim.x) sq += tmp_sq[(size_t)t * n_tiles + j];
    const float tot = block_sum(sq, sh_red);
    if (tid == 0) sh_inv = rsqrtf(tot / (float)H + eps);
    __syncthreads();

    const float inv = sh_inv;
    for (int i = tid; i < H; i += blockDim.x) orow[i] = to_b(to_f(norm_w[i]) * (vr[i] * inv));
}

// Single-launch fused msg_gate up-projection + gate apply + RMSNorm for T > 16.
__global__ __launch_bounds__(256) void k_msg_gate_up_apply(
    const float *__restrict__ h, const float *__restrict__ m,
    const bf16 *__restrict__ msg_low, const bf16 *__restrict__ forget_w,
    const bf16 *__restrict__ gain_w, const bf16 *__restrict__ norm_w,
    bf16 *__restrict__ out, int T, int H, int gate_rank, float eps) {
    pdl_trigger();
    pdl_wait_launder(h, m, msg_low, forget_w, gain_w, norm_w, out);

    const int t = blockIdx.x;
    if (t >= T) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_warp = lane >> 3;
    const int g_lane = lane & 7;

    __shared__ float sh_low[256];
    __shared__ float sh_fg[8][32];
    __shared__ float sh_gg[8][32];
    __shared__ float sh_red[33];
    __shared__ float sh_inv;

    const bf16 *lr = msg_low + (size_t)t * gate_rank;
    for (int k = tid; k < gate_rank; k += blockDim.x) sh_low[k] = to_f(lr[k]);
    __syncthreads();

    const bool vec_k8 = ((gate_rank & 7) == 0) &&
                        (((((uintptr_t)forget_w) | ((uintptr_t)gain_w)) & 15) == 0);
    const int k8_lim = gate_rank >> 3;

    constexpr int MAX_REG_STEPS = 16;  // covers H <= 4096
    const bool use_regs = (H <= 256 * MAX_REG_STEPS);
    float reg_val[MAX_REG_STEPS];
    float sq = 0.0f;

    auto compute_32 = [&](int base_i) {
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int row = base_i + s * 4 + r_in_warp;
            float fg = 0.0f;
            float gg = 0.0f;
            if (row < H) {
                if (vec_k8) {
                    const uint4 *fwp =
                        reinterpret_cast<const uint4 *>(forget_w + (size_t)row * gate_rank);
                    const uint4 *gwp =
                        reinterpret_cast<const uint4 *>(gain_w + (size_t)row * gate_rank);
                    for (int k8 = g_lane; k8 < k8_lim; k8 += 8) {
                        const uint4 fw = __ldg(fwp + k8);
                        const uint4 gw = __ldg(gwp + k8);
                        fg += dot8_bf16_f32(fw, &sh_low[k8 * 8]);
                        gg += dot8_bf16_f32(gw, &sh_low[k8 * 8]);
                    }
                } else {
                    const bf16 *fwp = forget_w + (size_t)row * gate_rank;
                    const bf16 *gwp = gain_w + (size_t)row * gate_rank;
                    for (int k = g_lane; k < gate_rank; k += 8) {
                        const float lv = sh_low[k];
                        fg = fmaf(lv, to_f(fwp[k]), fg);
                        gg = fmaf(lv, to_f(gwp[k]), gg);
                    }
                }
            }
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                fg += __shfl_xor_sync(0xffffffffu, fg, off);
                gg += __shfl_xor_sync(0xffffffffu, gg, off);
            }
            if (g_lane == 0) {
                sh_fg[warp][s * 4 + r_in_warp] = fg;
                sh_gg[warp][s * 4 + r_in_warp] = gg;
            }
        }
        __syncwarp();
    };

    int step = 0;
    for (int base_i = warp * 32; base_i < H; base_i += 256, ++step) {
        compute_32(base_i);
        const int my_i = base_i + lane;
        if (my_i < H) {
            const size_t idx = (size_t)t * H + my_i;
            const float val = (1.0f - tanhf(sh_fg[warp][lane])) * h[idx] +
                              tanhf(sh_gg[warp][lane]) * m[idx];
            if (norm_w == nullptr) {
                out[idx] = to_b(val);
            } else {
                sq += val * val;
                if (use_regs) reg_val[step] = val;
            }
        }
        __syncwarp();
    }

    if (norm_w == nullptr) return;

    const float tot = block_sum(sq, sh_red);
    if (tid == 0) sh_inv = rsqrtf(tot / (float)H + eps);
    __syncthreads();

    const float inv = sh_inv;
    step = 0;
    for (int base_i = warp * 32; base_i < H; base_i += 256, ++step) {
        const int my_i = base_i + lane;
        if (use_regs) {
            if (my_i < H) {
                out[(size_t)t * H + my_i] = to_b(to_f(norm_w[my_i]) * (reg_val[step] * inv));
            }
        } else {
            compute_32(base_i);
            if (my_i < H) {
                const size_t idx = (size_t)t * H + my_i;
                const float val = (1.0f - tanhf(sh_fg[warp][lane])) * h[idx] +
                                  tanhf(sh_gg[warp][lane]) * m[idx];
                out[idx] = to_b(to_f(norm_w[my_i]) * (val * inv));
            }
            __syncwarp();
        }
    }
}

__global__ __launch_bounds__(256) void k_split_qrg_sink(
    const bf16 *__restrict__ src, bf16 *__restrict__ q, bf16 *__restrict__ r,
    bf16 *__restrict__ gate, bf16 *__restrict__ sink, int T, int q_dim, int r_dim, int nq) {
    pdl_trigger();
    pdl_wait_launder(src, q, r, gate, sink);

    const int t = blockIdx.y;
    if (t >= T) return;
    const int total = 2 * q_dim + r_dim + nq;
    const bf16 *srow = src + (size_t)t * total;

    if (((q_dim | r_dim | nq) & 7) == 0 &&
        (((((uintptr_t)src) | ((uintptr_t)q) | ((uintptr_t)r) | ((uintptr_t)gate) |
           ((uintptr_t)sink)) &
          15) == 0)) {
        const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
        const int total8 = total >> 3;
        if (c8 >= total8) return;
        const int c = c8 << 3;
        const uint4 v = reinterpret_cast<const uint4 *>(srow)[c8];
        if (c < q_dim) {
            *reinterpret_cast<uint4 *>(q + (size_t)t * q_dim + c) = v;
        } else if (c < q_dim + r_dim) {
            *reinterpret_cast<uint4 *>(r + (size_t)t * r_dim + (c - q_dim)) = v;
        } else if (c < 2 * q_dim + r_dim) {
            *reinterpret_cast<uint4 *>(gate + (size_t)t * q_dim + (c - q_dim - r_dim)) = v;
        } else {
            *reinterpret_cast<uint4 *>(sink + (size_t)t * nq + (c - 2 * q_dim - r_dim)) = v;
        }
    } else {
        const int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c >= total) return;
        const bf16 v = srow[c];
        if (c < q_dim) {
            q[(size_t)t * q_dim + c] = v;
        } else if (c < q_dim + r_dim) {
            r[(size_t)t * r_dim + (c - q_dim)] = v;
        } else if (c < 2 * q_dim + r_dim) {
            gate[(size_t)t * q_dim + (c - q_dim - r_dim)] = v;
        } else {
            sink[(size_t)t * nq + (c - 2 * q_dim - r_dim)] = v;
        }
    }
}

__global__ __launch_bounds__(256) void k_split_kv(const bf16 *__restrict__ src,
                                                  bf16 *__restrict__ k, bf16 *__restrict__ v,
                                                  int T, int kv_dim) {
    pdl_trigger();
    pdl_wait_launder(src, k, v);

    const int t = blockIdx.y;
    if (t >= T) return;
    const int total = 2 * kv_dim;
    const bf16 *srow = src + (size_t)t * total;

    if ((kv_dim & 7) == 0 &&
        (((((uintptr_t)src) | ((uintptr_t)k) | ((uintptr_t)v)) & 15) == 0)) {
        const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
        const int total8 = total >> 3;
        if (c8 >= total8) return;
        const int c = c8 << 3;
        const uint4 val = reinterpret_cast<const uint4 *>(srow)[c8];
        if (c < kv_dim) {
            *reinterpret_cast<uint4 *>(k + (size_t)t * kv_dim + c) = val;
        } else {
            *reinterpret_cast<uint4 *>(v + (size_t)t * kv_dim + (c - kv_dim)) = val;
        }
    } else {
        const int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c >= total) return;
        const bf16 val = srow[c];
        if (c < kv_dim) {
            k[(size_t)t * kv_dim + c] = val;
        } else {
            v[(size_t)t * kv_dim + (c - kv_dim)] = val;
        }
    }
}

// ============================================================================
// 3. Static & Dynamic Causal Short Convolutions (k = 4)
// ============================================================================

__device__ __forceinline__ void write_sconv_out(void *out, const void *residual, size_t idx,
                                                float val, int out_mode) {
    if (out_mode == 0) {
        static_cast<bf16 *>(out)[idx] = to_b(val);
    } else {
        val = to_f(to_b(val));
        if (out_mode == 1) {
            static_cast<float *>(out)[idx] = val;
        } else if (out_mode == 2) {
            static_cast<float *>(out)[idx] = static_cast<const float *>(residual)[idx] + val;
        } else if (out_mode == 3) {
            static_cast<bf16 *>(out)[idx] =
                to_b(static_cast<const float *>(residual)[idx] + val);
        } else {
            static_cast<float *>(out)[idx] =
                to_f(static_cast<const bf16 *>(residual)[idx]) + val;
        }
    }
}

// Compute lags h[1..3] (lag=1,2,3) for row t, channel c from batch or conv_state (read-only).
__device__ __forceinline__ void sconv_load_lags(const bf16 *__restrict__ x,
                                                const float *__restrict__ conv_state,
                                                const int *__restrict__ seq_ids,
                                                const int *__restrict__ positions,
                                                int t, int c, int C, float (&h)[4]) {
    const int slot = seq_ids[t];
    const int pos = positions[t];
    h[0] = to_f(x[(size_t)t * C + c]);
    int local_avail = 0;
    for (int l = 1; l <= 3; ++l) {
        if (t >= l && seq_ids[t - l] == slot && positions[t - l] == pos - l) {
            local_avail = l;
            h[l] = to_f(x[(size_t)(t - l) * C + c]);
        } else {
            break;
        }
    }
    for (int l = local_avail + 1; l <= 3; ++l) {
        if (pos < l) {
            h[l] = 0.0f;
        } else {
            int state_idx = 3 - (l - local_avail);
            h[l] = conv_state[((size_t)slot * 3 + state_idx) * C + c];
        }
    }
}

// Small-T (T <= 64) single-pass sequential kernel: 1 thread per channel, zero state races.
template <bool IsDynamic>
__global__ void k_sconv_seq(const bf16 *__restrict__ x, const bf16 *__restrict__ w_static,
                            const bf16 *__restrict__ dyn_w, const void *__restrict__ residual,
                            void *__restrict__ out, float *__restrict__ conv_state,
                            const int *__restrict__ seq_ids, const int *__restrict__ positions,
                            int T, int C, int nkv, int hd, int out_mode) {
    pdl_trigger();
    pdl_wait_launder(x, w_static, dyn_w, residual, out, conv_state, seq_ids, positions);

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float w0, w1, w2, w3;
    const int kv_h = IsDynamic ? (c / hd) : 0;
    if constexpr (!IsDynamic) {
        // Static: w[c, 3]=lag0, w[c, 2]=lag1, w[c, 1]=lag2, w[c, 0]=lag3
        const bf16 *wc = w_static + (size_t)c * 4;
        w3 = to_f(wc[0]);
        w2 = to_f(wc[1]);
        w1 = to_f(wc[2]);
        w0 = to_f(wc[3]);
    } else {
        // Dynamic: static_w[lag, c] where lag 0..3 -> w0..w3
        w0 = to_f(w_static[(size_t)0 * C + c]);
        w1 = to_f(w_static[(size_t)1 * C + c]);
        w2 = to_f(w_static[(size_t)2 * C + c]);
        w3 = to_f(w_static[(size_t)3 * C + c]);
    }

    const float scale = IsDynamic ? (1.0f / 3.0f) : rsqrtf(5.0f);
    float h[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int cur_slot = -1;
    int cur_pos = -1;

    for (int t = 0; t < T; ++t) {
        const int slot = seq_ids[t];
        const int pos = positions[t];
        if (t == 0 || slot != cur_slot || pos != cur_pos + 1) {
            sconv_load_lags(x, conv_state, seq_ids, positions, t, c, C, h);
        } else {
            h[3] = h[2];
            h[2] = h[1];
            h[1] = h[0];
            h[0] = to_f(x[(size_t)t * C + c]);
        }
        cur_slot = slot;
        cur_pos = pos;

        float conv_sum;
        if constexpr (!IsDynamic) {
            conv_sum = w3 * h[3] + w2 * h[2] + w1 * h[1] + w0 * h[0];
        } else {
            const bf16 *dw = dyn_w + ((size_t)t * nkv + kv_h) * 4;
            float t0 = w0 + to_f(dw[0]);
            float t1 = w1 + to_f(dw[1]);
            float t2 = w2 + to_f(dw[2]);
            float t3 = w3 + to_f(dw[3]);
            conv_sum = t0 * h[0] + t1 * h[1] + t2 * h[2] + t3 * h[3];
        }
        const float conv_out = (h[0] + conv_sum) * scale;
        write_sconv_out(out, residual, (size_t)t * C + c, conv_out, out_mode);

        if (t + 1 == T || seq_ids[t + 1] != slot) {
            float *st = conv_state + (size_t)slot * 3 * C;
            st[0 * C + c] = h[2];
            st[1 * C + c] = h[1];
            st[2 * C + c] = h[0];
        }
    }
}

constexpr int SCONV_PREFILL_TT = 32;

// Large-T prefill compute kernel (read-only on conv_state).
template <bool IsDynamic>
__global__ void k_sconv_prefill(const bf16 *__restrict__ x, const bf16 *__restrict__ w_static,
                                const bf16 *__restrict__ dyn_w, const void *__restrict__ residual,
                                void *__restrict__ out, const float *__restrict__ conv_state,
                                const int *__restrict__ seq_ids, const int *__restrict__ positions,
                                int T, int C, int nkv, int hd, int out_mode) {
    pdl_trigger();
    pdl_wait_launder(x, w_static, dyn_w, residual, out, conv_state, seq_ids, positions);

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int ta = blockIdx.y * SCONV_PREFILL_TT;
    if (c >= C || ta >= T) return;
    const int tb = min(T, ta + SCONV_PREFILL_TT);

    float w0, w1, w2, w3;
    const int kv_h = IsDynamic ? (c / hd) : 0;
    if constexpr (!IsDynamic) {
        const bf16 *wc = w_static + (size_t)c * 4;
        w3 = to_f(wc[0]);
        w2 = to_f(wc[1]);
        w1 = to_f(wc[2]);
        w0 = to_f(wc[3]);
    } else {
        w0 = to_f(w_static[(size_t)0 * C + c]);
        w1 = to_f(w_static[(size_t)1 * C + c]);
        w2 = to_f(w_static[(size_t)2 * C + c]);
        w3 = to_f(w_static[(size_t)3 * C + c]);
    }

    const float scale = IsDynamic ? (1.0f / 3.0f) : rsqrtf(5.0f);
    float h[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int cur_slot = -1;
    int cur_pos = -1;

    for (int t = ta; t < tb; ++t) {
        const int slot = seq_ids[t];
        const int pos = positions[t];
        if (t == ta || slot != cur_slot || pos != cur_pos + 1) {
            sconv_load_lags(x, conv_state, seq_ids, positions, t, c, C, h);
        } else {
            h[3] = h[2];
            h[2] = h[1];
            h[1] = h[0];
            h[0] = to_f(x[(size_t)t * C + c]);
        }
        cur_slot = slot;
        cur_pos = pos;

        float conv_sum;
        if constexpr (!IsDynamic) {
            conv_sum = w3 * h[3] + w2 * h[2] + w1 * h[1] + w0 * h[0];
        } else {
            const bf16 *dw = dyn_w + ((size_t)t * nkv + kv_h) * 4;
            float t0 = w0 + to_f(dw[0]);
            float t1 = w1 + to_f(dw[1]);
            float t2 = w2 + to_f(dw[2]);
            float t3 = w3 + to_f(dw[3]);
            conv_sum = t0 * h[0] + t1 * h[1] + t2 * h[2] + t3 * h[3];
        }
        const float conv_out = (h[0] + conv_sum) * scale;
        write_sconv_out(out, residual, (size_t)t * C + c, conv_out, out_mode);
    }
}

// Large-T state update kernel: launched after k_sconv_prefill completes on stream.
__global__ void k_sconv_state_update(const bf16 *__restrict__ x, float *__restrict__ conv_state,
                                     const int *__restrict__ seq_ids,
                                     const int *__restrict__ positions, int T, int C) {
    const int tb = blockIdx.y * 64;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int tid = threadIdx.x;

    __shared__ int ends[64];
    __shared__ int n_ends;
    if (tid == 0) n_ends = 0;
    __syncthreads();

    if (tid < 64) {
        int t = tb + tid;
        if (t < T && (t + 1 == T || seq_ids[t + 1] != seq_ids[t])) {
            int idx = atomicAdd(&n_ends, 1);
            ends[idx] = t;
        }
    }
    __syncthreads();

    if (n_ends == 0 || c >= C) return;

    for (int e = 0; e < n_ends; ++e) {
        const int t_end = ends[e];
        const int slot = seq_ids[t_end];
        const int pos = positions[t_end];
        float *st = conv_state + (size_t)slot * 3 * C;

        const float old1 = st[1 * C + c];
        const float old2 = st[2 * C + c];

        float s2 = to_f(x[(size_t)t_end * C + c]);
        float s1 = 0.0f;
        float s0 = 0.0f;
        bool has_prev1 = (t_end >= 1 && seq_ids[t_end - 1] == slot && positions[t_end - 1] == pos - 1);
        if (pos >= 1) {
            s1 = has_prev1 ? to_f(x[(size_t)(t_end - 1) * C + c]) : old2;
        }
        if (pos >= 2) {
            bool has_prev2 = (has_prev1 && t_end >= 2 && seq_ids[t_end - 2] == slot &&
                              positions[t_end - 2] == pos - 2);
            if (has_prev2) {
                s0 = to_f(x[(size_t)(t_end - 2) * C + c]);
            } else if (has_prev1) {
                s0 = old2;
            } else {
                s0 = old1;
            }
        }
        st[0 * C + c] = s0;
        st[1 * C + c] = s1;
        st[2 * C + c] = s2;
    }
}

// ============================================================================
// 4. Q/K/V/R Post-Norm, L2-Clip, Log-Scale & KV Scatter + SWA Ring Commit
// ============================================================================

// FP8: one warp writes head `h` of token `phys_pos`'s row of the global cache
// (slot stride `kv_stride` in bytes) and, for head 0, zeroes the row's padding
// (the Qwen4 cache write does the same: prefix copies and kvqcheck compare bytes).
// `x` holds the head's bf16-rounded values lane-strided.
__device__ __forceinline__ void fp8_store_row(uint8_t *base, int slot, int phys_pos, int h,
                                              const float *x, int64_t kv_stride, int nkv, int hd,
                                              int lane) {
    const int row_bytes = kvq_row_bytes(KVQ_FP8, nkv, hd);
    uint8_t *row = base + (int64_t)slot * kv_stride + (int64_t)phys_pos * row_bytes;
    kvq_store_head_fp8_strided(x, row, h, nkv, hd, lane);
    if (h == 0) {
        for (int i = kvq_rs_off(KVQ_FP8, nkv, hd) + nkv * 4 + lane; i < row_bytes; i += 32) row[i] = 0;
    }
}

// FMT is the KV cache format (KVQ_BF16 / KVQ_FP8, tenyak_kvq.cuh).  `kv_k` / `kv_v`
// are the cache: bf16 `[slot][pos][nkv][hd]` or, for FP8, the global-visit cache's
// 1056-byte-class rows (kvq_row_bytes), written quantised here.  `kv_stride` is in
// the cache's storage unit: bf16 elements, or bytes for FP8.  FP8 needs ring_cap == 0,
// non-null kv_k / kv_v and hd % 32 == 0 (the launcher enforces all three).
template <int FMT>
__global__ void k_qkvr_prep(bf16 *__restrict__ q, bf16 *__restrict__ k, bf16 *__restrict__ v,
                            bf16 *__restrict__ r, const bf16 *__restrict__ q_scale,
                            const bf16 *__restrict__ rel_scale, void *__restrict__ kv_k_raw,
                            void *__restrict__ kv_v_raw, const int *__restrict__ seq_ids,
                            const int *__restrict__ positions, int T, int nq, int nkv, int hd,
                            int d_rel, int ring_cap, int64_t kv_stride, float qk_clip_thresh,
                            float rel_clip_thresh, int is_global, float log_n_floor,
                            float log_alpha, float eps) {
    pdl_trigger();
    pdl_wait_launder(q, k, v, r, q_scale, rel_scale, kv_k_raw, kv_v_raw, seq_ids, positions);
    bf16 *__restrict__ kv_k = static_cast<bf16 *>(kv_k_raw);  // the bf16 branches only
    bf16 *__restrict__ kv_v = static_cast<bf16 *>(kv_v_raw);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int wpb = blockDim.x >> 5;
    const int gidx = blockIdx.x * wpb + warp;

    const int q_cnt = T * nq;
    const int k_cnt = T * nkv;
    const int v_cnt = T * nkv;
    const int r_cnt = (r != nullptr && d_rel > 0) ? (T * nq) : 0;
    const int total = q_cnt + k_cnt + v_cnt + r_cnt;
    if (gidx >= total) return;

    const int64_t slot_stride = (ring_cap > 0) ? ((int64_t)ring_cap * nkv * hd) : kv_stride;

    if (gidx < q_cnt) {
        const int t = gidx / nq;
        const int h = gidx - t * nq;
        const int pos = positions[t];
        bf16 *qp = q + (size_t)gidx * hd;
        const bf16 *sp = q_scale + (size_t)h * hd;

        float vals[8];  // supports hd <= 256
        float sq = 0.0f;
        int j = 0;
        for (int d = lane; d < hd; d += 32, ++j) {
            float x = to_f(qp[d]) * to_f(sp[d]);
            vals[j] = x;
            sq += x * x;
        }
        const float norm = sqrtf(warp_sum(sq));
        const float s = fminf(1.0f, qk_clip_thresh / (norm + 1e-6f));
        const float tau =
            is_global ? (1.0f + log_alpha * logf(fmaxf(1.0f, (float)(pos + 1) / log_n_floor)))
                      : 1.0f;

        j = 0;
        for (int d = lane; d < hd; d += 32, ++j) {
            bf16 qc = to_b(vals[j] * s);
            if (is_global) qc = to_b(to_f(qc) * tau);
            qp[d] = qc;
        }
    } else if (gidx < q_cnt + k_cnt) {
        const int idx = gidx - q_cnt;
        const int t = idx / nkv;
        const int h = idx - t * nkv;
        const int slot = seq_ids[t];
        const int pos = positions[t];
        const int phys_pos = (ring_cap > 0) ? (pos % ring_cap) : pos;

        bf16 *kp = k + (size_t)idx * hd;
        bf16 *dst = (FMT == KVQ_BF16 && kv_k != nullptr)
                        ? (kv_k + (int64_t)slot * slot_stride + (int64_t)phys_pos * nkv * hd +
                           (int64_t)h * hd)
                        : kp;

        float vals[8];
        float sq = 0.0f;
        int j = 0;
        for (int d = lane; d < hd; d += 32, ++j) {
            float x = to_f(kp[d]);
            vals[j] = x;
            sq += x * x;
        }
        const float norm = sqrtf(warp_sum(sq));
        const float s = fminf(1.0f, qk_clip_thresh / (norm + 1e-6f));
        j = 0;
        if constexpr (FMT == KVQ_BF16) {
            for (int d = lane; d < hd; d += 32, ++j) dst[d] = to_b(vals[j] * s);
        } else {
            // quantise what the bf16 cache would hold: round to bf16 first
            for (int d = lane; d < hd; d += 32, ++j) vals[j] = to_f(to_b(vals[j] * s));
            fp8_store_row(static_cast<uint8_t *>(kv_k_raw), slot, phys_pos, h, vals, kv_stride, nkv, hd, lane);
        }
    } else if (gidx < q_cnt + k_cnt + v_cnt) {
        const int idx = gidx - q_cnt - k_cnt;
        const int t = idx / nkv;
        const int h = idx - t * nkv;
        const int slot = seq_ids[t];
        const int pos = positions[t];
        const int phys_pos = (ring_cap > 0) ? (pos % ring_cap) : pos;

        bf16 *vp = v + (size_t)idx * hd;
        bf16 *dst = (FMT == KVQ_BF16 && kv_v != nullptr)
                        ? (kv_v + (int64_t)slot * slot_stride + (int64_t)phys_pos * nkv * hd +
                           (int64_t)h * hd)
                        : vp;

        float vals[8];
        float sq = 0.0f;
        int j = 0;
        for (int d = lane; d < hd; d += 32, ++j) {
            float x = to_f(vp[d]);
            vals[j] = x;
            sq += x * x;
        }
        const float inv = rsqrtf(warp_sum(sq) / (float)hd + eps);
        j = 0;
        if constexpr (FMT == KVQ_BF16) {
            for (int d = lane; d < hd; d += 32, ++j) dst[d] = to_b(vals[j] * inv);
        } else {
            for (int d = lane; d < hd; d += 32, ++j) vals[j] = to_f(to_b(vals[j] * inv));
            fp8_store_row(static_cast<uint8_t *>(kv_v_raw), slot, phys_pos, h, vals, kv_stride, nkv, hd, lane);
        }
    } else {
        const int idx = gidx - q_cnt - k_cnt - v_cnt;
        const int t = idx / nq;
        const int h = idx - t * nq;
        const int pos = positions[t];
        bf16 *rp = r + (size_t)idx * d_rel;
        const bf16 *sp = rel_scale + (size_t)h * d_rel;

        float vals[8];
        float sq = 0.0f;
        int j = 0;
        for (int d = lane; d < d_rel; d += 32, ++j) {
            float x = to_f(rp[d]) * to_f(sp[d]);
            vals[j] = x;
            sq += x * x;
        }
        const float norm = sqrtf(warp_sum(sq));
        const float s = fminf(1.0f, rel_clip_thresh / (norm + 1e-6f));
        const float tau =
            is_global ? (1.0f + log_alpha * logf(fmaxf(1.0f, (float)(pos + 1) / log_n_floor)))
                      : 1.0f;

        j = 0;
        for (int d = lane; d < d_rel; d += 32, ++j) {
            bf16 rc = to_b(vals[j] * s);
            if (is_global) rc = to_b(to_f(rc) * tau);
            rp[d] = rc;
        }
    }
}

__global__ void k_swa_ring_commit(const bf16 *__restrict__ ws_k, const bf16 *__restrict__ ws_v,
                                  bf16 *__restrict__ kv_k, bf16 *__restrict__ kv_v,
                                  const int *__restrict__ seq_ids,
                                  const int *__restrict__ positions, int T, int row_elems,
                                  int ring_cap, int window) {
    pdl_trigger();
    pdl_wait_launder(ws_k, ws_v, kv_k, kv_v, seq_ids, positions);

    const int t = blockIdx.x;
    if (t >= T) return;
    const int slot = seq_ids[t];
    const int copy_win = min(window, ring_cap);
    if (t + copy_win < T && seq_ids[t + copy_win] == slot) return;

    const int phys_pos = positions[t] % ring_cap;
    const bf16 *sk = ws_k + (size_t)t * row_elems;
    const bf16 *sv = ws_v + (size_t)t * row_elems;
    bf16 *dk = kv_k + ((size_t)slot * ring_cap + phys_pos) * row_elems;
    bf16 *dv = kv_v + ((size_t)slot * ring_cap + phys_pos) * row_elems;

    if ((row_elems & 7) == 0 &&
        ((((uintptr_t)sk) | ((uintptr_t)sv) | ((uintptr_t)dk) | ((uintptr_t)dv)) & 15) == 0) {
        const int vecs = row_elems >> 3;
        const uint4 *sk4 = reinterpret_cast<const uint4 *>(sk);
        const uint4 *sv4 = reinterpret_cast<const uint4 *>(sv);
        uint4 *dk4 = reinterpret_cast<uint4 *>(dk);
        uint4 *dv4 = reinterpret_cast<uint4 *>(dv);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            dk4[i] = sk4[i];
            dv4[i] = sv4[i];
        }
    } else {
        for (int i = threadIdx.x; i < row_elems; i += blockDim.x) {
            dk[i] = sk[i];
            dv[i] = sv[i];
        }
    }
}

// ============================================================================
// 5. Hybrid Dense Attention (Decode & Prefill)
// ============================================================================

constexpr int ATTN_DEC_WARPS = 4;
constexpr int ATTN_DEC_THREADS = ATTN_DEC_WARPS * 32;
constexpr int ATTN_DEC_SPLIT_KV = 256;
constexpr int ATTN_DEC_MAX_SPLITS_GQA = 128;  // workspace splits the grouped path may use

// Single-pass decode (used when max_splits <= 1 or workspace == nullptr), OR split-K part.
// FMT is the format of kv_k / kv_v (KVQ_BF16, or KVQ_FP8 for the global cache:
// ring_cap == 0, `kv_stride` in bytes, rows of kvq_row_bytes).  An fp8 element
// is read as f32(bf16(f32(e4m3) * rs)) (kvq_round), so the arithmetic after the
// load is the bf16 kernel's.
template <bool SplitK, int HD_SPEC, int FMT>
__global__ void k_attn_decode(const bf16 *__restrict__ q, const void *__restrict__ kv_k_raw,
                              const void *__restrict__ kv_v_raw, const void *__restrict__ rel_logits,
                              const bf16 *__restrict__ sink, const bf16 *__restrict__ gate_attn,
                              void *__restrict__ out_or_ws, const int *__restrict__ seq_ids,
                              const int *__restrict__ positions, int T, int nq, int nkv, int hd,
                              int rel_extent, int window, int ring_cap, int64_t kv_stride,
                              int rel_is_f32, int s_max) {
    pdl_trigger();
    pdl_wait_launder(q, kv_k_raw, kv_v_raw, rel_logits, sink, gate_attn, out_or_ws, seq_ids, positions);
    const bf16 *__restrict__ kv_k = static_cast<const bf16 *>(kv_k_raw);  // bf16 only
    const bf16 *__restrict__ kv_v = static_cast<const bf16 *>(kv_v_raw);

    const int h_q = blockIdx.x;
    const int t = blockIdx.y;
    const int sp = SplitK ? blockIdx.z : 0;
    if (h_q >= nq || t >= T) return;

    const int p_q = positions[t];
    const int k_start = (window > 0) ? max(0, p_q - window + 1) : 0;
    const int kv_len = p_q - k_start + 1;

    int k0 = k_start;
    int k1 = p_q + 1;
    int splits_for_row = 1;
    if constexpr (SplitK) {
        splits_for_row = min(s_max, (kv_len + ATTN_DEC_SPLIT_KV - 1) / ATTN_DEC_SPLIT_KV);
        if (splits_for_row < 1) splits_for_row = 1;
        if (sp >= splits_for_row) return;
        const int per = (kv_len + splits_for_row - 1) / splits_for_row;
        k0 = k_start + sp * per;
        k1 = min(p_q + 1, k0 + per);
    }

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_rep = nq / nkv;
    const int kv_h = h_q / n_rep;
    const int slot = seq_ids[t];
    const int H_DIM = (HD_SPEC > 0) ? HD_SPEC : hd;
    const int64_t slot_stride = (ring_cap > 0) ? ((int64_t)ring_cap * nkv * H_DIM) : kv_stride;
    const float scale = rsqrtf((float)H_DIM);

    const bf16 *qp = q + ((size_t)t * nq + h_q) * H_DIM;
    const bf16 *k_base = kv_k + (int64_t)slot * slot_stride + (int64_t)kv_h * H_DIM;
    const bf16 *v_base = kv_v + (int64_t)slot * slot_stride + (int64_t)kv_h * H_DIM;
    // fp8: this slot's rows, `row_bytes` apart; head kv_h's values start at kv_h * H_DIM
    const int fp8_row_bytes = (FMT == KVQ_FP8) ? kvq_row_bytes(KVQ_FP8, nkv, H_DIM) : 0;
    const uint8_t *k8 = static_cast<const uint8_t *>(kv_k_raw) + (int64_t)slot * kv_stride;
    const uint8_t *v8 = static_cast<const uint8_t *>(kv_v_raw) + (int64_t)slot * kv_stride;
    const void *rel_row =
        (rel_logits != nullptr && rel_extent > 0)
            ? (rel_is_f32
                   ? (const void *)(static_cast<const float *>(rel_logits) +
                                    ((size_t)t * nq + h_q) * rel_extent)
                   : (const void *)(static_cast<const bf16 *>(rel_logits) +
                                    ((size_t)t * nq + h_q) * rel_extent))
            : nullptr;

    constexpr int MAX_D_LANE = 8;  // hd <= 256
    float q_reg[MAX_D_LANE];
    float acc[MAX_D_LANE];
    if constexpr (HD_SPEC == 128) {
        const uint2 qv = *reinterpret_cast<const uint2 *>(qp + lane * 4);
        const __nv_bfloat162 *qb = reinterpret_cast<const __nv_bfloat162 *>(&qv);
        const float2 qf0 = __bfloat1622float2(qb[0]);
        const float2 qf1 = __bfloat1622float2(qb[1]);
        q_reg[0] = qf0.x;
        q_reg[1] = qf0.y;
        q_reg[2] = qf1.x;
        q_reg[3] = qf1.y;
        acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
    } else {
        int j = 0;
        for (int d = lane; d < H_DIM; d += 32, ++j) {
            q_reg[j] = to_f(qp[d]);
            acc[j] = 0.0f;
        }
    }

    float m_w = (!SplitK && warp == 0 && sink != nullptr) ? to_f(sink[(size_t)t * nq + h_q]) : -INFINITY;
    float l_w = (!SplitK && warp == 0 && sink != nullptr) ? 1.0f : 0.0f;

    for (int p_k = k0 + warp; p_k < k1; p_k += ATTN_DEC_WARPS) {
        const int phys = (ring_cap > 0) ? (p_k % ring_cap) : p_k;
        const bf16 *kp = k_base + (int64_t)phys * nkv * H_DIM;
        const bf16 *vp = v_base + (int64_t)phys * nkv * H_DIM;

        float dot = 0.0f;
        if constexpr (FMT == KVQ_FP8) {
            const uint8_t *krow = k8 + (int64_t)p_k * fp8_row_bytes;
            if constexpr (HD_SPEC == 128) {
                float kf[4];
                kvq_load<KVQ_FP8, 4>(kf, krow, kv_h, lane * 4, nkv, H_DIM);
                dot = fmaf(q_reg[0], kf[0], dot);
                dot = fmaf(q_reg[1], kf[1], dot);
                dot = fmaf(q_reg[2], kf[2], dot);
                dot = fmaf(q_reg[3], kf[3], dot);
            } else {
                const float rs = *reinterpret_cast<const float *>(krow + kvq_rs_off(KVQ_FP8, nkv, H_DIM) + kv_h * 4);
                int j = 0;
                for (int d = lane; d < H_DIM; d += 32, ++j)
                    dot += q_reg[j] * kvq_round(kvq_e4m3(krow[kv_h * H_DIM + d]), rs);
            }
        } else if constexpr (HD_SPEC == 128) {
            const uint2 kv = *reinterpret_cast<const uint2 *>(kp + lane * 4);
            const __nv_bfloat162 *kb = reinterpret_cast<const __nv_bfloat162 *>(&kv);
            const float2 kf0 = __bfloat1622float2(kb[0]);
            const float2 kf1 = __bfloat1622float2(kb[1]);
            dot = fmaf(q_reg[0], kf0.x, dot);
            dot = fmaf(q_reg[1], kf0.y, dot);
            dot = fmaf(q_reg[2], kf1.x, dot);
            dot = fmaf(q_reg[3], kf1.y, dot);
        } else {
            int j = 0;
            for (int d = lane; d < H_DIM; d += 32, ++j) dot += q_reg[j] * to_f(kp[d]);
        }
        dot = warp_sum(dot);

        float s = dot * scale;
        const int dist = p_q - p_k;
        if (rel_row != nullptr && dist >= 0 && dist < rel_extent) {
            s += rel_is_f32 ? static_cast<const float *>(rel_row)[dist]
                            : to_f(static_cast<const bf16 *>(rel_row)[dist]);
        }

        const float m_new = fmaxf(m_w, s);
        const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
        const float p = expf(s - m_new);
        l_w = l_w * alpha + p;
        if constexpr (FMT == KVQ_FP8) {
            const uint8_t *vrow = v8 + (int64_t)p_k * fp8_row_bytes;
            if constexpr (HD_SPEC == 128) {
                float vf[4];
                kvq_load<KVQ_FP8, 4>(vf, vrow, kv_h, lane * 4, nkv, H_DIM);
                acc[0] = fmaf(p, vf[0], acc[0] * alpha);
                acc[1] = fmaf(p, vf[1], acc[1] * alpha);
                acc[2] = fmaf(p, vf[2], acc[2] * alpha);
                acc[3] = fmaf(p, vf[3], acc[3] * alpha);
            } else {
                const float rs = *reinterpret_cast<const float *>(vrow + kvq_rs_off(KVQ_FP8, nkv, H_DIM) + kv_h * 4);
                int j = 0;
                for (int d = lane; d < H_DIM; d += 32, ++j)
                    acc[j] = acc[j] * alpha + p * kvq_round(kvq_e4m3(vrow[kv_h * H_DIM + d]), rs);
            }
        } else if constexpr (HD_SPEC == 128) {
            const uint2 vv = *reinterpret_cast<const uint2 *>(vp + lane * 4);
            const __nv_bfloat162 *vb = reinterpret_cast<const __nv_bfloat162 *>(&vv);
            const float2 vf0 = __bfloat1622float2(vb[0]);
            const float2 vf1 = __bfloat1622float2(vb[1]);
            acc[0] = fmaf(p, vf0.x, acc[0] * alpha);
            acc[1] = fmaf(p, vf0.y, acc[1] * alpha);
            acc[2] = fmaf(p, vf1.x, acc[2] * alpha);
            acc[3] = fmaf(p, vf1.y, acc[3] * alpha);
        } else {
            int j = 0;
            for (int d = lane; d < H_DIM; d += 32, ++j) acc[j] = acc[j] * alpha + p * to_f(vp[d]);
        }
        m_w = m_new;
    }

    __shared__ float sh_m[ATTN_DEC_WARPS];
    __shared__ float sh_l[ATTN_DEC_WARPS];
    __shared__ float sh_acc[ATTN_DEC_WARPS][256];  // supports hd <= 256

    if (lane == 0) {
        sh_m[warp] = m_w;
        sh_l[warp] = l_w;
    }
    if constexpr (HD_SPEC == 128) {
        sh_acc[warp][lane * 4 + 0] = acc[0];
        sh_acc[warp][lane * 4 + 1] = acc[1];
        sh_acc[warp][lane * 4 + 2] = acc[2];
        sh_acc[warp][lane * 4 + 3] = acc[3];
    } else {
        int j = 0;
        for (int d = lane; d < H_DIM; d += 32, ++j) sh_acc[warp][d] = acc[j];
    }
    __syncthreads();

    // Merge across the 4 warps in fixed warp order 0..3.
    const int part_stride = 2 + H_DIM;
    float *ws = static_cast<float *>(out_or_ws);
    bf16 *bout = static_cast<bf16 *>(out_or_ws);

    for (int d = tid; d < H_DIM; d += blockDim.x) {
        float m = sh_m[0];
        float l = sh_l[0];
        float a = sh_acc[0][d];
#pragma unroll
        for (int w = 1; w < ATTN_DEC_WARPS; ++w) {
            float mw = sh_m[w];
            float lw = sh_l[w];
            if (lw == 0.0f && mw == -INFINITY) continue;
            float m_new = fmaxf(m, mw);
            float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
            float beta = expf(mw - m_new);
            a = a * alpha + sh_acc[w][d] * beta;
            l = l * alpha + lw * beta;
            m = m_new;
        }
        if constexpr (SplitK) {
            float *dst = ws + (((size_t)t * nq + h_q) * s_max + sp) * part_stride;
            if (d == 0) {
                dst[0] = m;
                dst[1] = l;
            }
            dst[2 + d] = a;
        } else {
            const size_t oidx = ((size_t)t * nq + h_q) * H_DIM + d;
            const float g = (gate_attn != nullptr) ? (1.0f / (1.0f + expf(-to_f(gate_attn[oidx])))) : 1.0f;
            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            bout[oidx] = to_b((a * inv_l) * g);
        }
    }
}

__global__ void k_attn_decode_comb(const float *__restrict__ ws, const bf16 *__restrict__ sink,
                                   const bf16 *__restrict__ gate_attn, bf16 *__restrict__ out,
                                   const int *__restrict__ positions, int T, int nq, int hd,
                                   int window, int s_max) {
    pdl_trigger();
    pdl_wait_launder(ws, sink, gate_attn, out, positions);

    const int h_q = blockIdx.x;
    const int t = blockIdx.y;
    if (h_q >= nq || t >= T) return;

    const int p_q = positions[t];
    const int k_start = (window > 0) ? max(0, p_q - window + 1) : 0;
    const int kv_len = p_q - k_start + 1;
    int splits_for_row = min(s_max, (kv_len + ATTN_DEC_SPLIT_KV - 1) / ATTN_DEC_SPLIT_KV);
    if (splits_for_row < 1) splits_for_row = 1;

    const int part_stride = 2 + hd;
    const float *base = ws + ((size_t)t * nq + h_q) * s_max * part_stride;
    const float sink_val = (sink != nullptr) ? to_f(sink[(size_t)t * nq + h_q]) : -INFINITY;

    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float m = sink_val;
        float l = (sink != nullptr) ? 1.0f : 0.0f;
        float a = 0.0f;
        for (int sp = 0; sp < splits_for_row; ++sp) {
            const float *p = base + (size_t)sp * part_stride;
            const float ms = p[0];
            const float ls = p[1];
            if (ls == 0.0f && ms == -INFINITY) continue;
            const float m_new = fmaxf(m, ms);
            const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
            const float beta = expf(ms - m_new);
            a = a * alpha + p[2 + d] * beta;
            l = l * alpha + ls * beta;
            m = m_new;
        }
        const size_t oidx = ((size_t)t * nq + h_q) * hd + d;
        const float g = (gate_attn != nullptr) ? (1.0f / (1.0f + expf(-to_f(gate_attn[oidx])))) : 1.0f;
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        out[oidx] = to_b((a * inv_l) * g);
    }
}

// GQA-grouped split-K decode for hd == 128 (issue #52).  One block per
// (kv head, token row, split): each K/V row is read once for the NREP q heads
// that share it (the per-q-head kernel above reads it NREP times).  The warp
// is split into 4 groups of 8 lanes, one key per group, 16 dims per lane, so a
// dot product needs 3 shuffles instead of 5 and a warp has 4 keys (and with
// the 2-key unroll, 8 K and 8 V rows) in flight instead of one.  The 16
// groups of a block keep separate online-softmax states, merged in fixed order
// 0..15; the split count depends only on the row's kv_len and s_max, never on
// T, so a row's result does not depend on what it is batched with.
constexpr int ATTN_GQA_SPLIT_KV = 128;  // fewest keys per split
constexpr int ATTN_GQA_GROUPS = ATTN_DEC_THREADS / 8;  // 16 key groups per block
constexpr int ATTN_GQA_UNROLL = 2;
// keys in flight per group of the fp8 kernel (raw rows are 4 registers, not 16
// floats): each group still visits keys g, g+16, g+32, ... in the same order,
// so any value gives the same result
constexpr int ATTN_GQA_UNROLL_FP8 = 2;

__device__ __forceinline__ void load_bf16x16(const bf16 *p, float (&f)[16]) {
    const uint4 a = __ldg(reinterpret_cast<const uint4 *>(p));
    const uint4 b = __ldg(reinterpret_cast<const uint4 *>(p) + 1);
    const __nv_bfloat162 *ab = reinterpret_cast<const __nv_bfloat162 *>(&a);
    const __nv_bfloat162 *bb = reinterpret_cast<const __nv_bfloat162 *>(&b);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 x = __bfloat1622float2(ab[i]);
        const float2 y = __bfloat1622float2(bb[i]);
        f[2 * i] = x.x;
        f[2 * i + 1] = x.y;
        f[8 + 2 * i] = y.x;
        f[8 + 2 * i + 1] = y.y;
    }
}

// Sum over the 8 lanes of a key group.  The mask names only the group's own
// lanes: groups of one warp leave the key loop at different iterations.
__device__ __forceinline__ float group8_sum(float v) {
    const unsigned mask = 0xffu << (threadIdx.x & 24);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

// FMT: KVQ_BF16, or KVQ_FP8 (ring_cap == 0, `kv_stride` in bytes, rows of
// kvq_row_bytes(FP8, nkv, 128)).  A lane's 16 dims are 16 contiguous bytes of
// the fp8 row, one uint4; the 8 lanes of a key group read the head's 128 bytes
// and all the same fp32 row scale.
template <int NREP, int FMT>
__global__ void __launch_bounds__(ATTN_DEC_THREADS)
    k_attn_decode_gqa(const bf16 *__restrict__ q, const void *__restrict__ kv_k_raw,
                      const void *__restrict__ kv_v_raw, const void *__restrict__ rel_logits,
                      float *__restrict__ ws, const int *__restrict__ seq_ids,
                      const int *__restrict__ positions, int T, int nq, int nkv,
                      int rel_extent, int window, int ring_cap, int64_t kv_stride,
                      int rel_is_f32, int s_max) {
    constexpr int HD = 128;
    static_assert(ATTN_DEC_THREADS == HD, "the merge gives thread tid dim tid");
    constexpr int UNROLL = (FMT == KVQ_FP8) ? ATTN_GQA_UNROLL_FP8 : ATTN_GQA_UNROLL;
    pdl_trigger();
    pdl_wait_launder(q, kv_k_raw, kv_v_raw, rel_logits, ws, seq_ids, positions);
    const bf16 *__restrict__ kv_k = static_cast<const bf16 *>(kv_k_raw);  // bf16 only
    const bf16 *__restrict__ kv_v = static_cast<const bf16 *>(kv_v_raw);

    const int kv_h = blockIdx.x;
    const int t = blockIdx.y;
    const int sp = blockIdx.z;
    if (kv_h >= nkv || t >= T) return;

    const int p_q = positions[t];
    const int k_start = (window > 0) ? max(0, p_q - window + 1) : 0;
    const int kv_len = p_q - k_start + 1;
    int splits_for_row = min(s_max, (kv_len + ATTN_GQA_SPLIT_KV - 1) / ATTN_GQA_SPLIT_KV);
    if (splits_for_row < 1) splits_for_row = 1;
    if (sp >= splits_for_row) return;
    const int per = (kv_len + splits_for_row - 1) / splits_for_row;
    const int k0 = k_start + sp * per;
    const int k1 = min(p_q + 1, k0 + per);

    const int tid = threadIdx.x;
    const int g = tid >> 3;   // key group 0..15
    const int sub = tid & 7;  // 16-dim slice of the head
    const int slot = seq_ids[t];
    const int64_t slot_stride = (ring_cap > 0) ? ((int64_t)ring_cap * nkv * HD) : kv_stride;
    const int64_t row_stride = (int64_t)nkv * HD;
    const float scale = rsqrtf((float)HD);
    const bf16 *k_base = kv_k + (int64_t)slot * slot_stride + (int64_t)kv_h * HD + sub * 16;
    const bf16 *v_base = kv_v + (int64_t)slot * slot_stride + (int64_t)kv_h * HD + sub * 16;
    // fp8: byte row stride, this slot's start, the head's scale address within a row
    const int row_bytes8 = (FMT == KVQ_FP8) ? kvq_row_bytes(KVQ_FP8, nkv, HD) : 0;
    const uint8_t *k8 = static_cast<const uint8_t *>(kv_k_raw) + (int64_t)slot * kv_stride;
    const uint8_t *v8 = static_cast<const uint8_t *>(kv_v_raw) + (int64_t)slot * kv_stride;
    const int rs_off8 = kvq_rs_off(KVQ_FP8, nkv, HD) + kv_h * 4;

    float qr[NREP][16];
    float acc[NREP][16];
    float m[NREP], l[NREP];
#pragma unroll
    for (int r = 0; r < NREP; ++r) {
        load_bf16x16(q + ((size_t)t * nq + kv_h * NREP + r) * HD + sub * 16, qr[r]);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            qr[r][i] *= scale;
            acc[r][i] = 0.0f;
        }
        m[r] = -INFINITY;
        l[r] = 0.0f;
    }
    const size_t rel_row0 = ((size_t)t * nq + kv_h * NREP) * rel_extent;
    // keys at distance >= rel_extent get no relative logit: most splits of a
    // long global row have none at all
    const bool has_rel = rel_logits != nullptr && rel_extent > 0 && p_q - (k1 - 1) < rel_extent;

    for (int base = k0 + g; base < k1; base += ATTN_GQA_GROUPS * UNROLL) {
        float kf[UNROLL][16], vf[UNROLL][16];
        // fp8: the raw rows and their scales are loaded here, dequantised below
        uint4 kraw[UNROLL], vraw[UNROLL];
        float krs[UNROLL], vrs[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int p_k = base + u * ATTN_GQA_GROUPS;
            if (p_k < k1) {
                if constexpr (FMT == KVQ_FP8) {
                    const uint8_t *kr = k8 + (int64_t)p_k * row_bytes8;
                    const uint8_t *vr = v8 + (int64_t)p_k * row_bytes8;
                    kraw[u] = __ldg(reinterpret_cast<const uint4 *>(kr + kv_h * HD + sub * 16));
                    vraw[u] = __ldg(reinterpret_cast<const uint4 *>(vr + kv_h * HD + sub * 16));
                    krs[u] = __ldg(reinterpret_cast<const float *>(kr + rs_off8));
                    vrs[u] = __ldg(reinterpret_cast<const float *>(vr + rs_off8));
                } else {
                    const int phys = (ring_cap > 0) ? (p_k % ring_cap) : p_k;
                    load_bf16x16(k_base + (int64_t)phys * row_stride, kf[u]);
                    load_bf16x16(v_base + (int64_t)phys * row_stride, vf[u]);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int p_k = base + u * ATTN_GQA_GROUPS;
            if (p_k >= k1) break;  // uniform across the group's 8 lanes
            if constexpr (FMT == KVQ_FP8) {
                kvq_fp8x16(kraw[u], krs[u], kf[u]);
                kvq_fp8x16(vraw[u], vrs[u], vf[u]);
            }
            const int dist = p_q - p_k;
#pragma unroll
            for (int r = 0; r < NREP; ++r) {
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) dot = fmaf(qr[r][i], kf[u][i], dot);
                float s = group8_sum(dot);
                if (has_rel && dist < rel_extent) {
                    const size_t ri = rel_row0 + (size_t)r * rel_extent + dist;
                    s += rel_is_f32 ? static_cast<const float *>(rel_logits)[ri]
                                    : to_f(static_cast<const bf16 *>(rel_logits)[ri]);
                }
                const float m_new = fmaxf(m[r], s);
                const float alpha = (m[r] == -INFINITY) ? 0.0f : expf(m[r] - m_new);
                const float p = (m_new == -INFINITY) ? 0.0f : expf(s - m_new);
                l[r] = l[r] * alpha + p;
#pragma unroll
                for (int i = 0; i < 16; ++i) acc[r][i] = fmaf(p, vf[u][i], acc[r][i] * alpha);
                m[r] = m_new;
            }
        }
    }

    __shared__ float sh_m[ATTN_GQA_GROUPS][NREP];
    __shared__ float sh_l[ATTN_GQA_GROUPS][NREP];
    __shared__ float sh_acc[ATTN_GQA_GROUPS][NREP][HD];
#pragma unroll
    for (int r = 0; r < NREP; ++r) {
        if (sub == 0) {
            sh_m[g][r] = m[r];
            sh_l[g][r] = l[r];
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) sh_acc[g][r][sub * 16 + i] = acc[r][i];
    }
    __syncthreads();

    // merge the 16 groups in fixed order; thread tid owns dim tid of every head
    const int part_stride = 2 + HD;
    for (int r = 0; r < NREP; ++r) {
        const int d = tid;
        float mm = -INFINITY, ll = 0.0f, a = 0.0f;
#pragma unroll 4
        for (int w = 0; w < ATTN_GQA_GROUPS; ++w) {
            const float mw = sh_m[w][r];
            const float lw = sh_l[w][r];
            if (lw == 0.0f && mw == -INFINITY) continue;
            const float m_new = fmaxf(mm, mw);
            const float alpha = (mm == -INFINITY) ? 0.0f : expf(mm - m_new);
            const float beta = expf(mw - m_new);
            a = a * alpha + sh_acc[w][r][d] * beta;
            ll = ll * alpha + lw * beta;
            mm = m_new;
        }
        const int h_q = kv_h * NREP + r;
        float *dst = ws + (((size_t)t * nq + h_q) * s_max + sp) * part_stride;
        if (d == 0) {
            dst[0] = mm;
            dst[1] = ll;
        }
        dst[2 + d] = a;
    }
}

// Combine for k_attn_decode_gqa's partials: the weight of every split is
// computed once (max by tree reduction, then exp), so the per-dim sum over
// splits is a chain of independent loads, not of dependent exps.
__global__ void __launch_bounds__(ATTN_DEC_THREADS)
    k_attn_decode_gqa_comb(const float *__restrict__ ws, const bf16 *__restrict__ sink,
                           const bf16 *__restrict__ gate_attn, bf16 *__restrict__ out,
                           const int *__restrict__ positions, int T, int nq, int window,
                           int s_max) {
    constexpr int HD = 128;
    pdl_trigger();
    pdl_wait_launder(ws, sink, gate_attn, out, positions);

    const int h_q = blockIdx.x;
    const int t = blockIdx.y;
    if (h_q >= nq || t >= T) return;

    const int p_q = positions[t];
    const int k_start = (window > 0) ? max(0, p_q - window + 1) : 0;
    const int kv_len = p_q - k_start + 1;
    int splits = min(s_max, (kv_len + ATTN_GQA_SPLIT_KV - 1) / ATTN_GQA_SPLIT_KV);
    if (splits < 1) splits = 1;

    const int part_stride = 2 + HD;
    const float *base = ws + ((size_t)t * nq + h_q) * s_max * part_stride;
    const float sink_val = (sink != nullptr) ? to_f(sink[(size_t)t * nq + h_q]) : -INFINITY;

    __shared__ float sh_w[ATTN_DEC_MAX_SPLITS_GQA];  // the launcher caps s_max at this
    __shared__ float sh_red[ATTN_DEC_THREADS / 32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // M = max(sink, m_sp)
    float mx = sink_val;
    for (int sp = tid; sp < splits; sp += blockDim.x) {
        const float ms = base[(size_t)sp * part_stride];
        const float ls = base[(size_t)sp * part_stride + 1];
        if (!(ls == 0.0f && ms == -INFINITY)) mx = fmaxf(mx, ms);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) sh_red[warp] = mx;
    __syncthreads();
    float M = sh_red[0];
#pragma unroll
    for (int w = 1; w < ATTN_DEC_THREADS / 32; ++w) M = fmaxf(M, sh_red[w]);
    __syncthreads();

    // weights and L = exp(sink - M) + sum_sp l_sp * w_sp, summed in fixed order
    float lsum = 0.0f;
    for (int sp = tid; sp < splits; sp += blockDim.x) {
        const float ms = base[(size_t)sp * part_stride];
        const float ls = base[(size_t)sp * part_stride + 1];
        const float w = (ls == 0.0f && ms == -INFINITY) ? 0.0f : expf(ms - M);
        sh_w[sp] = w;
        lsum += ls * w;
    }
    lsum = warp_sum(lsum);
    if (lane == 0) sh_red[warp] = lsum;
    __syncthreads();
    float L = (sink != nullptr && M != -INFINITY) ? expf(sink_val - M) : 0.0f;
#pragma unroll
    for (int w = 0; w < ATTN_DEC_THREADS / 32; ++w) L += sh_red[w];

    for (int d = tid; d < HD; d += blockDim.x) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int sp = 0;
        for (; sp + 4 <= splits; sp += 4) {
            a0 = fmaf(base[(size_t)(sp + 0) * part_stride + 2 + d], sh_w[sp + 0], a0);
            a1 = fmaf(base[(size_t)(sp + 1) * part_stride + 2 + d], sh_w[sp + 1], a1);
            a2 = fmaf(base[(size_t)(sp + 2) * part_stride + 2 + d], sh_w[sp + 2], a2);
            a3 = fmaf(base[(size_t)(sp + 3) * part_stride + 2 + d], sh_w[sp + 3], a3);
        }
        for (; sp < splits; ++sp) a0 = fmaf(base[(size_t)sp * part_stride + 2 + d], sh_w[sp], a0);
        const float a = (a0 + a1) + (a2 + a3);
        const size_t oidx = ((size_t)t * nq + h_q) * HD + d;
        const float gt = (gate_attn != nullptr) ? (1.0f / (1.0f + expf(-to_f(gate_attn[oidx])))) : 1.0f;
        const float inv_l = (L > 0.0f) ? (1.0f / L) : 0.0f;
        out[oidx] = to_b((a * inv_l) * gt);
    }
}

// Prefill FlashAttention: MMA QK^T + MMA P@V (mma.m16n8k16) + on-the-fly d_rel bias + sinks + gate.
constexpr int PF_BQ = 64;
constexpr int PF_BK = 32;
constexpr int PF_NT = PF_BK / 8;
constexpr int PF_THREADS = 128;

__device__ __forceinline__ float dot8_bf16_pair(const uint4 &a, const uint4 &b) {
    const __nv_bfloat162 *ab = reinterpret_cast<const __nv_bfloat162 *>(&a);
    const __nv_bfloat162 *bb = reinterpret_cast<const __nv_bfloat162 *>(&b);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fa = __bfloat1622float2(ab[i]);
        const float2 fb = __bfloat1622float2(bb[i]);
        acc = fmaf(fa.x, fb.x, acc);
        acc = fmaf(fa.y, fb.y, acc);
    }
    return acc;
}

// Shared memory of k_attn_prefill_mma.  Q is staged once and held in registers; its
// smem is then reused for the K/V tiles.  bf16: two bf16 tiles, filled with cp.async one
// tile ahead (#52).  fp8: one bf16 tile that the dequant fills from two raw-byte staging
// buffers (+ their row scales), which cp.async fills one tile ahead: 34,304 B at HD 128,
// below bf16's 34,816, so the kernel's occupancy is unchanged.
template <int HD, int FMT>
union PfSmem;
template <int HD>
union PfSmem<HD, KVQ_BF16> {
    bf16 Qs[PF_BQ][HD + 8];
    struct {
        bf16 K[2][PF_BK][HD + 8];
        bf16 V[2][PF_BK][HD + 8];
    } kv;
};
template <int HD>
union PfSmem<HD, KVQ_FP8> {
    bf16 Qs[PF_BQ][HD + 8];
    struct {
        bf16 K[PF_BK][HD + 8];
        bf16 V[PF_BK][HD + 8];
        uint8_t Kr[2][PF_BK][HD];
        uint8_t Vr[2][PF_BK][HD];
        float Krs[2][PF_BK];
        float Vrs[2][PF_BK];
    } kv;
};

// FMT: KVQ_BF16, or KVQ_FP8 (ring_cap == 0, `kv_stride` in bytes, rows of
// kvq_row_bytes(FP8, nkv, HD)): the cache is read as f32(bf16(f32(e4m3) * rs)), staged
// raw and dequantised into the bf16 tile the (unchanged) MMA code reads.
template <int HD, int FMT>
__global__ void __launch_bounds__(PF_THREADS, 2)
k_attn_prefill_mma(const bf16 *__restrict__ q, const bf16 *__restrict__ r,
                   const bf16 *__restrict__ rel_proj, const bf16 *__restrict__ sink,
                   const bf16 *__restrict__ gate_attn, const void *__restrict__ kv_k_raw,
                   const void *__restrict__ kv_v_raw, const bf16 *__restrict__ ws_k,
                   const bf16 *__restrict__ ws_v, bf16 *__restrict__ out,
                   const int *__restrict__ seq_ids, const int *__restrict__ positions, int T,
                   int nq, int nkv, int d_rel, int rel_extent, int window, int ring_cap,
                   int64_t kv_stride, int rel_transposed) {
    static_assert(HD % 16 == 0, "HD must be a multiple of 16");
    pdl_trigger();
    pdl_wait_launder(q, r, rel_proj, sink, gate_attn, kv_k_raw, kv_v_raw, ws_k, ws_v, out, seq_ids,
                     positions);
    const bf16 *__restrict__ kv_k = static_cast<const bf16 *>(kv_k_raw);  // bf16 only
    const bf16 *__restrict__ kv_v = static_cast<const bf16 *>(kv_v_raw);

    constexpr int MMA_LD = HD + 8;  // 72 (HD=64) or 136 (HD=128): 0 ldmatrix bank conflicts
    constexpr int MMA_KT = HD / 16;
    constexpr int MMA_OT = HD / 8;

    static_assert(MMA_LD == HD + 8, "PfSmem's row width");
    __shared__ __align__(16) PfSmem<HD, FMT> qv_smem;
    __shared__ __align__(16) bf16 Rs[PF_BQ][32];
    __shared__ int sh_slot[PF_BQ];
    __shared__ int sh_pq[PF_BQ];
    __shared__ int sh_klo[PF_BQ];

    const int qt0 = blockIdx.x * PF_BQ;
    const int h_q = blockIdx.y;
    if (qt0 >= T || h_q >= nq) return;

    const int nr = min(PF_BQ, T - qt0);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int R = warp * 16;
    const int n_rep = nq / nkv;
    const int kv_h = h_q / n_rep;
    const float scale = rsqrtf((float)HD);
    const int64_t slot_stride = (ring_cap > 0) ? ((int64_t)ring_cap * nkv * HD) : kv_stride;
    constexpr float LOG2_E = 1.4426950408889634f;

    if (tid < PF_BQ) {
        if (tid < nr) {
            const int pq = positions[qt0 + tid];
            sh_slot[tid] = seq_ids[qt0 + tid];
            sh_pq[tid] = pq;
            sh_klo[tid] = (window > 0) ? max(0, pq - window + 1) : 0;
        } else {
            sh_slot[tid] = -1;
            sh_pq[tid] = -1;
            sh_klo[tid] = 0;
        }
    }

    {
        constexpr int PER_ROW = HD / 8;
        constexpr int TOTAL = PF_BQ * PER_ROW;
        for (int i = tid; i < TOTAL; i += PF_THREADS) {
            const int row = i / PER_ROW;
            const int g = i - row * PER_ROW;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (row < nr) {
                const bf16 *qp = q + ((size_t)(qt0 + row) * nq + h_q) * HD + 8 * g;
                v = *reinterpret_cast<const uint4 *>(qp);
            }
            *reinterpret_cast<uint4 *>(&qv_smem.Qs[row][8 * g]) = v;
        }
    }

    const bool use_r_smem = (r != nullptr && rel_proj != nullptr && d_rel > 0 && d_rel <= 32);
    if (use_r_smem) {
        for (int i = tid; i < nr * d_rel; i += PF_THREADS) {
            const int row = i / d_rel;
            const int u = i - row * d_rel;
            Rs[row][u] = r[((size_t)(qt0 + row) * nq + h_q) * d_rel + u];
        }
    }
    __syncthreads();

    const int ld_row = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ld_col = (lane >> 4) * 8;

    uint32_t qf[MMA_KT][4];
#pragma unroll
    for (int i = 0; i < MMA_KT; ++i) {
        ty_ldm4(qf[i], &qv_smem.Qs[R + ld_row][16 * i + ld_col]);
    }
    __syncthreads();  // all warps hold Q in registers before the K/V buffers overwrite Qs

    const int row0 = R + (lane >> 2);
    const int row1 = row0 + 8;
    const int mykey = 2 * (lane & 3);
    const bool rel_t_vec16 =
        rel_transposed && (d_rel == 16) && ((((uintptr_t)rel_proj) & 15) == 0);

    float m_i[2];
    float l_i[2];
    m_i[0] = (row0 < nr && sink != nullptr)
                 ? (to_f(sink[(size_t)(qt0 + row0) * nq + h_q]) * LOG2_E)
                 : -INFINITY;
    m_i[1] = (row1 < nr && sink != nullptr)
                 ? (to_f(sink[(size_t)(qt0 + row1) * nq + h_q]) * LOG2_E)
                 : -INFINITY;
    l_i[0] = (row0 < nr && sink != nullptr) ? 1.0f : 0.0f;
    l_i[1] = (row1 < nr && sink != nullptr) ? 1.0f : 0.0f;

    float acc[MMA_OT][4];
#pragma unroll
    for (int i = 0; i < MMA_OT; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[i][e] = 0.0f;

    int run_r0 = 0;
    while (run_r0 < nr) {
        const int run_slot = sh_slot[run_r0];
        int run_r1 = run_r0 + 1;
        while (run_r1 < nr && sh_slot[run_r1] == run_slot) ++run_r1;

        int run_kmin = sh_klo[run_r0];
        int run_kmax = sh_pq[run_r0];
        for (int rr = run_r0 + 1; rr < run_r1; ++rr) {
            if (sh_klo[rr] < run_kmin) run_kmin = sh_klo[rr];
            if (sh_pq[rr] > run_kmax) run_kmax = sh_pq[rr];
        }

        const int t_ref = qt0 + run_r0;
        const int p_ref = sh_pq[run_r0];
        const bf16 *k_slot_base = kv_k + (int64_t)run_slot * slot_stride + (int64_t)kv_h * HD;
        const bf16 *v_slot_base = kv_v + (int64_t)run_slot * slot_stride + (int64_t)kv_h * HD;
        // fp8: this slot's rows (`row_bytes` apart); the head's values start at kv_h * HD,
        // its row scale at rs_off
        const int row_bytes8 = (FMT == KVQ_FP8) ? kvq_row_bytes(KVQ_FP8, nkv, HD) : 0;
        const uint8_t *k_slot8 = static_cast<const uint8_t *>(kv_k_raw) + (int64_t)run_slot * kv_stride;
        const uint8_t *v_slot8 = static_cast<const uint8_t *>(kv_v_raw) + (int64_t)run_slot * kv_stride;
        const int rs_off8 = kvq_rs_off(KVQ_FP8, nkv, HD) + kv_h * 4;

        const bool active0 = (row0 >= run_r0 && row0 < run_r1);
        const bool active1 = (row1 >= run_r0 && row1 < run_r1);
        const int pq0 = active0 ? sh_pq[row0] : -1;
        const int klo0 = active0 ? sh_klo[row0] : 0;
        const int pq1 = active1 ? sh_pq[row1] : -1;
        const int klo1 = active1 ? sh_klo[row1] : 0;

        int wkmin = 0x7fffffff;
        int wkmax = -1;
        const int wr_lo = max(R, run_r0);
        const int wr_hi = min(R + 16, run_r1);
        for (int rr = wr_lo; rr < wr_hi; ++rr) {
            wkmin = min(wkmin, sh_klo[rr]);
            wkmax = max(wkmax, sh_pq[rr]);
        }

        // queue the cp.async copies of the tile starting at key kb into buffer buf
        auto issue = [&](int kb, int buf) {
            const int kc = min(PF_BK, run_kmax - kb + 1);
            if constexpr (FMT == KVQ_FP8) {
                // value bytes: HD / 16 sixteen-byte copies per row; one 4-byte copy of the
                // row scale per row.  An invalid row is zero-filled (codes and scale), so
                // it dequantises to 0 as bf16's zero fill is 0.
                constexpr int PER_ROW8 = HD / 16;
                constexpr int TOTAL8 = PF_BK * PER_ROW8;
                for (int i = tid; i < TOTAL8; i += PF_THREADS) {
                    const int krow = i / PER_ROW8;
                    const int g = i - krow * PER_ROW8;
                    const bool valid = krow < kc;
                    const int64_t off = valid ? (int64_t)(kb + krow) * row_bytes8 : 0;
                    ty_cp_async_16(&qv_smem.kv.Kr[buf][krow][16 * g], k_slot8 + off + kv_h * HD + 16 * g, valid);
                    ty_cp_async_16(&qv_smem.kv.Vr[buf][krow][16 * g], v_slot8 + off + kv_h * HD + 16 * g, valid);
                }
                for (int krow = tid; krow < PF_BK; krow += PF_THREADS) {
                    const bool valid = krow < kc;
                    const int64_t off = valid ? (int64_t)(kb + krow) * row_bytes8 : 0;
                    ty_cp_async_4(&qv_smem.kv.Krs[buf][krow], k_slot8 + off + rs_off8, valid);
                    ty_cp_async_4(&qv_smem.kv.Vrs[buf][krow], v_slot8 + off + rs_off8, valid);
                }
                ty_cp_async_commit();
                return;
            }
            constexpr int PER_ROW = HD / 8;
            constexpr int TOTAL = PF_BK * PER_ROW;
            for (int i = tid; i < TOTAL; i += PF_THREADS) {
                const int krow = i / PER_ROW;
                const int g = i - krow * PER_ROW;
                // zero-filled rows still need an aligned, mapped source address:
                // ws_k / ws_v are checked non-null for SWA, kv_k / kv_v may not be
                const bf16 *ks = (ring_cap > 0) ? ws_k : k_slot_base;
                const bf16 *vs = (ring_cap > 0) ? ws_v : v_slot_base;
                const bool valid = krow < kc;
                if (valid) {
                    const int pk = kb + krow;
                    if (ring_cap == 0) {
                        const int64_t off = (int64_t)pk * nkv * HD;
                        ks = k_slot_base + off;
                        vs = v_slot_base + off;
                    } else {
                        const int64_t ws_row = (int64_t)t_ref + (int64_t)(pk - p_ref);
                        const bool in_ws = (ws_row >= 0 && ws_row < T &&
                                            seq_ids[ws_row] == run_slot && positions[ws_row] == pk);
                        if (in_ws) {
                            const size_t off = ((size_t)ws_row * nkv + kv_h) * HD;
                            ks = ws_k + off;
                            vs = ws_v + off;
                        } else {
                            const int64_t off = (int64_t)(pk % ring_cap) * nkv * HD;
                            ks = k_slot_base + off;
                            vs = v_slot_base + off;
                        }
                    }
                }
                // invalid rows are zero-filled (src-size 0: nothing is read)
                if constexpr (FMT == KVQ_BF16) {
                    ty_cp_async_16(&qv_smem.kv.K[buf][krow][8 * g], ks + 8 * g, valid);
                    ty_cp_async_16(&qv_smem.kv.V[buf][krow][8 * g], vs + 8 * g, valid);
                }
            }
            ty_cp_async_commit();
        };

        // an empty key range (no valid position) queues nothing
        if (run_kmin <= run_kmax) issue(run_kmin, 0);
        int buf = 0;
        for (int kb = run_kmin; kb <= run_kmax; kb += PF_BK, buf ^= 1) {
            const int kc = min(PF_BK, run_kmax - kb + 1);
            if (kb + PF_BK <= run_kmax) {
                issue(kb + PF_BK, buf ^ 1);
                ty_cp_async_wait<1>();  // tile kb landed, kb + PF_BK may still be in flight
            } else {
                ty_cp_async_wait<0>();  // last tile: nothing left in flight
            }
            __syncthreads();
            if constexpr (FMT == KVQ_FP8) {
                // dequantise the staged raw tile into the one bf16 tile: 8 elements per item,
                // K items then V items.  This and the sync after it sit outside the
                // per-warp skip below: every thread takes part.
                constexpr int ITEMS = PF_BK * (HD / 8);
                for (int i = tid; i < 2 * ITEMS; i += PF_THREADS) {
                    const bool isv = i >= ITEMS;
                    const int rem = isv ? i - ITEMS : i;
                    const int krow = rem / (HD / 8);
                    const int g = rem - krow * (HD / 8);
                    const uint2 raw = *reinterpret_cast<const uint2 *>(isv ? &qv_smem.kv.Vr[buf][krow][8 * g]
                                                                           : &qv_smem.kv.Kr[buf][krow][8 * g]);
                    const float rs = isv ? qv_smem.kv.Vrs[buf][krow] : qv_smem.kv.Krs[buf][krow];
                    const uint32_t w[2] = {raw.x, raw.y};
                    uint32_t pk[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f = kvq_e4m3x2((uint16_t)((w[j >> 1] >> (16 * (j & 1))) & 0xffffu));
                        const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * rs, f.y * rs);
                        pk[j] = *reinterpret_cast<const uint32_t *>(&b);
                    }
                    *reinterpret_cast<uint4 *>(isv ? &qv_smem.kv.V[krow][8 * g] : &qv_smem.kv.K[krow][8 * g]) =
                        make_uint4(pk[0], pk[1], pk[2], pk[3]);
                }
                __syncthreads();
            }
            auto &Ks = [&]() -> auto & {
                if constexpr (FMT == KVQ_FP8) return qv_smem.kv.K;
                else return qv_smem.kv.K[buf];
            }();
            auto &Vs = [&]() -> auto & {
                if constexpr (FMT == KVQ_FP8) return qv_smem.kv.V;
                else return qv_smem.kv.V[buf];
            }();

            const bool warp_skip = (wkmax < kb) || (wkmin > kb + kc - 1);
            if (!warp_skip) {
                float s[PF_NT][4];
#pragma unroll
                for (int j = 0; j < PF_NT; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) s[j][e] = 0.0f;

#pragma unroll
                for (int i = 0; i < MMA_KT; ++i) {
#pragma unroll
                    for (int j2 = 0; j2 < PF_NT / 2; ++j2) {
                        uint32_t kf[4];
                        ty_ldm4(kf, &Ks[8 * (2 * j2) + ld_row][16 * i + ld_col]);
                        uint32_t kb0[2] = {kf[0], kf[2]};
                        uint32_t kb1[2] = {kf[1], kf[3]};
                        ty_mma16816(s[2 * j2], qf[i], kb0);
                        ty_mma16816(s[2 * j2 + 1], qf[i], kb1);
                    }
                }

                auto compute_bias = [&](int r_local, int dist) -> float {
                    if (rel_t_vec16 && use_r_smem) {
                        const uint4 r_a = *reinterpret_cast<const uint4 *>(&Rs[r_local][0]);
                        const uint4 r_b = *reinterpret_cast<const uint4 *>(&Rs[r_local][8]);
                        const uint4 *rp =
                            reinterpret_cast<const uint4 *>(rel_proj + (size_t)dist * 16);
                        const uint4 p_a = __ldg(rp);
                        const uint4 p_b = __ldg(rp + 1);
                        return dot8_bf16_pair(r_a, p_a) + dot8_bf16_pair(r_b, p_b);
                    }
                    float bias = 0.0f;
                    if (use_r_smem) {
                        if (rel_transposed) {
                            const bf16 *rp = rel_proj + (size_t)dist * d_rel;
                            for (int u = 0; u < d_rel; ++u) {
                                bias = fmaf(to_f(Rs[r_local][u]), to_f(__ldg(&rp[u])), bias);
                            }
                        } else {
                            for (int u = 0; u < d_rel; ++u) {
                                bias = fmaf(to_f(Rs[r_local][u]),
                                            to_f(__ldg(&rel_proj[(size_t)u * rel_extent + dist])),
                                            bias);
                            }
                        }
                    } else {
                        const bf16 *rr = r + ((size_t)(qt0 + r_local) * nq + h_q) * d_rel;
                        if (rel_transposed) {
                            const bf16 *rp = rel_proj + (size_t)dist * d_rel;
                            for (int u = 0; u < d_rel; ++u) {
                                bias = fmaf(to_f(rr[u]), to_f(__ldg(&rp[u])), bias);
                            }
                        } else {
                            for (int u = 0; u < d_rel; ++u) {
                                bias = fmaf(to_f(rr[u]),
                                            to_f(__ldg(&rel_proj[(size_t)u * rel_extent + dist])),
                                            bias);
                            }
                        }
                    }
                    return bias;
                };

                float tmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
                for (int j = 0; j < PF_NT; ++j) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int kcol = 8 * j + mykey + (e & 1);
                        const int pk = kb + kcol;
                        const bool is_r0 = (e < 2);
                        const int pq = is_r0 ? pq0 : pq1;
                        const int klo = is_r0 ? klo0 : klo1;
                        const bool ok = (is_r0 ? active0 : active1) && (kcol < kc) && (pk >= klo) &&
                                        (pk <= pq);
                        float sc = -INFINITY;
                        if (ok) {
                            sc = s[j][e] * scale;
                            const int dist = pq - pk;
                            if (rel_proj != nullptr && r != nullptr && dist >= 0 &&
                                dist < rel_extent) {
                                sc += compute_bias(is_r0 ? row0 : row1, dist);
                            }
                            sc *= LOG2_E;
                        }
                        s[j][e] = sc;
                        tmax[e >> 1] = fmaxf(tmax[e >> 1], sc);
                    }
                }
#pragma unroll
                for (int off = 1; off <= 2; off <<= 1) {
                    tmax[0] = fmaxf(tmax[0], __shfl_xor_sync(0xffffffffu, tmax[0], off));
                    tmax[1] = fmaxf(tmax[1], __shfl_xor_sync(0xffffffffu, tmax[1], off));
                }

                float corr[2];
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const float newm = fmaxf(m_i[rr], tmax[rr]);
                    corr[rr] = (m_i[rr] == -INFINITY) ? 0.0f : exp2f(m_i[rr] - newm);
                    m_i[rr] = newm;
                }

                float tsum[2] = {0.0f, 0.0f};
#pragma unroll
                for (int j = 0; j < PF_NT; ++j) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float p = (s[j][e] == -INFINITY) ? 0.0f : exp2f(s[j][e] - m_i[e >> 1]);
                        s[j][e] = p;
                        tsum[e >> 1] += p;
                    }
                }
#pragma unroll
                for (int off = 1; off <= 2; off <<= 1) {
                    tsum[0] += __shfl_xor_sync(0xffffffffu, tsum[0], off);
                    tsum[1] += __shfl_xor_sync(0xffffffffu, tsum[1], off);
                }
                l_i[0] = l_i[0] * corr[0] + tsum[0];
                l_i[1] = l_i[1] * corr[1] + tsum[1];

#pragma unroll
                for (int i = 0; i < MMA_OT; ++i) {
                    acc[i][0] *= corr[0];
                    acc[i][1] *= corr[0];
                    acc[i][2] *= corr[1];
                    acc[i][3] *= corr[1];
                }

#pragma unroll
                for (int m = 0; m < PF_BK / 16; ++m) {
                    uint32_t pf[4];
                    pf[0] = ty_pack2(s[2 * m][0], s[2 * m][1]);
                    pf[1] = ty_pack2(s[2 * m][2], s[2 * m][3]);
                    pf[2] = ty_pack2(s[2 * m + 1][0], s[2 * m + 1][1]);
                    pf[3] = ty_pack2(s[2 * m + 1][2], s[2 * m + 1][3]);
                    const int vrow = 16 * m + ld_row;
#pragma unroll
                    for (int d2 = 0; d2 < MMA_OT / 2; ++d2) {
                        uint32_t vf[4];
                        ty_ldm4t(vf, &Vs[vrow][16 * d2 + ld_col]);
                        uint32_t vb0[2] = {vf[0], vf[1]};
                        uint32_t vb1[2] = {vf[2], vf[3]};
                        ty_mma16816(acc[2 * d2], pf, vb0);
                        ty_mma16816(acc[2 * d2 + 1], pf, vb1);
                    }
                }
            }
            __syncthreads();
        }
        run_r0 = run_r1;
    }

    const float inv0 = (l_i[0] > 0.0f) ? (1.0f / l_i[0]) : 0.0f;
    const float inv1 = (l_i[1] > 0.0f) ? (1.0f / l_i[1]) : 0.0f;
    const int col0 = 2 * (lane & 3);
#pragma unroll
    for (int i = 0; i < MMA_OT; ++i) {
        const int c = 8 * i + col0;
        if (row0 < nr) {
            const size_t oidx = ((size_t)(qt0 + row0) * nq + h_q) * HD + c;
            float g0 = 1.0f, g1 = 1.0f;
            if (gate_attn != nullptr) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162 *>(gate_attn + oidx);
                const float2 gf = __bfloat1622float2(gv);
                g0 = 1.0f / (1.0f + expf(-gf.x));
                g1 = 1.0f / (1.0f + expf(-gf.y));
            }
            *reinterpret_cast<__nv_bfloat162 *>(out + oidx) =
                __floats2bfloat162_rn((acc[i][0] * inv0) * g0, (acc[i][1] * inv0) * g1);
        }
        if (row1 < nr) {
            const size_t oidx = ((size_t)(qt0 + row1) * nq + h_q) * HD + c;
            float g0 = 1.0f, g1 = 1.0f;
            if (gate_attn != nullptr) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162 *>(gate_attn + oidx);
                const float2 gf = __bfloat1622float2(gv);
                g0 = 1.0f / (1.0f + expf(-gf.x));
                g1 = 1.0f / (1.0f + expf(-gf.y));
            }
            *reinterpret_cast<__nv_bfloat162 *>(out + oidx) =
                __floats2bfloat162_rn((acc[i][2] * inv1) * g0, (acc[i][3] * inv1) * g1);
        }
    }
}

// Generic SIMT fallback for arbitrary head_dim (not 64 or 128).
// FMT as in k_attn_prefill_mma: KVQ_FP8 reads the global cache (ring_cap == 0, byte
// `kv_stride`) with kvq_round after each element's load.
template <int FMT>
__global__ void k_attn_prefill_simt(const bf16 *__restrict__ q, const bf16 *__restrict__ r,
                                    const bf16 *__restrict__ rel_proj,
                                    const bf16 *__restrict__ sink,
                                    const bf16 *__restrict__ gate_attn,
                                    const void *__restrict__ kv_k_raw, const void *__restrict__ kv_v_raw,
                                    const bf16 *__restrict__ ws_k, const bf16 *__restrict__ ws_v,
                                    bf16 *__restrict__ out, const int *__restrict__ seq_ids,
                                    const int *__restrict__ positions, int T, int nq, int nkv,
                                    int hd, int d_rel, int rel_extent, int window, int ring_cap,
                                    int64_t kv_stride, int rel_transposed) {
    pdl_trigger();
    pdl_wait_launder(q, r, rel_proj, sink, gate_attn, kv_k_raw, kv_v_raw, ws_k, ws_v, out, seq_ids,
                     positions);
    const bf16 *__restrict__ kv_k = static_cast<const bf16 *>(kv_k_raw);  // bf16 only
    const bf16 *__restrict__ kv_v = static_cast<const bf16 *>(kv_v_raw);

    const int t = blockIdx.x;
    const int h_q = blockIdx.y;
    if (t >= T || h_q >= nq) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_rep = nq / nkv;
    const int kv_h = h_q / n_rep;
    const int slot = seq_ids[t];
    const int p_q = positions[t];
    const int k_start = (window > 0) ? max(0, p_q - window + 1) : 0;
    const float scale = rsqrtf((float)hd);
    const int64_t slot_stride = (ring_cap > 0) ? ((int64_t)ring_cap * nkv * hd) : kv_stride;

    const bf16 *qp = q + ((size_t)t * nq + h_q) * hd;
    const bf16 *rp = (r != nullptr) ? (r + ((size_t)t * nq + h_q) * d_rel) : nullptr;
    const bf16 *k_slot_base = kv_k + (int64_t)slot * slot_stride + (int64_t)kv_h * hd;
    const bf16 *v_slot_base = kv_v + (int64_t)slot * slot_stride + (int64_t)kv_h * hd;

    constexpr int MAX_D_LANE = 8;
    float q_reg[MAX_D_LANE];
    float acc[MAX_D_LANE];
    int j = 0;
    for (int d = lane; d < hd; d += 32, ++j) {
        q_reg[j] = to_f(qp[d]);
        acc[j] = 0.0f;
    }

    float m_w = (warp == 0 && sink != nullptr) ? to_f(sink[(size_t)t * nq + h_q]) : -INFINITY;
    float l_w = (warp == 0 && sink != nullptr) ? 1.0f : 0.0f;

    for (int p_k = k_start + warp; p_k <= p_q; p_k += ATTN_DEC_WARPS) {
        const bf16 *kp;
        const bf16 *vp;
        if (ring_cap == 0) {
            kp = k_slot_base + (int64_t)p_k * nkv * hd;
            vp = v_slot_base + (int64_t)p_k * nkv * hd;
        } else {
            const int64_t ws_row = (int64_t)t - (int64_t)(p_q - p_k);
            const bool in_ws = (ws_row >= 0 && ws_row < T && seq_ids[ws_row] == slot &&
                                positions[ws_row] == p_k);
            if (in_ws) {
                const size_t off = ((size_t)ws_row * nkv + kv_h) * hd;
                kp = ws_k + off;
                vp = ws_v + off;
            } else {
                const int64_t off = (int64_t)(p_k % ring_cap) * nkv * hd;
                kp = k_slot_base + off;
                vp = v_slot_base + off;
            }
        }

        float dot = 0.0f;
        j = 0;
        if constexpr (FMT == KVQ_FP8) {
            const uint8_t *krow = static_cast<const uint8_t *>(kv_k_raw) + (int64_t)slot * kv_stride +
                                  (int64_t)p_k * kvq_row_bytes(KVQ_FP8, nkv, hd);
            const float rs = *reinterpret_cast<const float *>(krow + kvq_rs_off(KVQ_FP8, nkv, hd) + kv_h * 4);
            for (int d = lane; d < hd; d += 32, ++j) dot += q_reg[j] * kvq_round(kvq_e4m3(krow[kv_h * hd + d]), rs);
        } else {
            for (int d = lane; d < hd; d += 32, ++j) dot += q_reg[j] * to_f(kp[d]);
        }
        dot = warp_sum(dot);
        float s = dot * scale;
        const int dist = p_q - p_k;
        if (rel_proj != nullptr && rp != nullptr && dist >= 0 && dist < rel_extent) {
            float bias = 0.0f;
            if (rel_transposed) {
                const bf16 *rpp = rel_proj + (size_t)dist * d_rel;
                for (int u = 0; u < d_rel; ++u) {
                    bias += to_f(rp[u]) * to_f(__ldg(&rpp[u]));
                }
            } else {
                for (int u = 0; u < d_rel; ++u) {
                    bias += to_f(rp[u]) * to_f(__ldg(&rel_proj[(size_t)u * rel_extent + dist]));
                }
            }
            s += bias;
        }

        const float m_new = fmaxf(m_w, s);
        const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
        const float p = expf(s - m_new);
        l_w = l_w * alpha + p;
        j = 0;
        if constexpr (FMT == KVQ_FP8) {
            const uint8_t *vrow = static_cast<const uint8_t *>(kv_v_raw) + (int64_t)slot * kv_stride +
                                  (int64_t)p_k * kvq_row_bytes(KVQ_FP8, nkv, hd);
            const float rs = *reinterpret_cast<const float *>(vrow + kvq_rs_off(KVQ_FP8, nkv, hd) + kv_h * 4);
            for (int d = lane; d < hd; d += 32, ++j)
                acc[j] = acc[j] * alpha + p * kvq_round(kvq_e4m3(vrow[kv_h * hd + d]), rs);
        } else {
            for (int d = lane; d < hd; d += 32, ++j) acc[j] = acc[j] * alpha + p * to_f(vp[d]);
        }
        m_w = m_new;
    }

    __shared__ float sh_m[ATTN_DEC_WARPS];
    __shared__ float sh_l[ATTN_DEC_WARPS];
    __shared__ float sh_acc[ATTN_DEC_WARPS][256];
    if (lane == 0) {
        sh_m[warp] = m_w;
        sh_l[warp] = l_w;
    }
    j = 0;
    for (int d = lane; d < hd; d += 32, ++j) sh_acc[warp][d] = acc[j];
    __syncthreads();

    for (int d = tid; d < hd; d += blockDim.x) {
        float m = sh_m[0], l = sh_l[0], a = sh_acc[0][d];
#pragma unroll
        for (int w = 1; w < ATTN_DEC_WARPS; ++w) {
            if (sh_l[w] == 0.0f && sh_m[w] == -INFINITY) continue;
            float m_new = fmaxf(m, sh_m[w]);
            float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
            float beta = expf(sh_m[w] - m_new);
            a = a * alpha + sh_acc[w][d] * beta;
            l = l * alpha + sh_l[w] * beta;
            m = m_new;
        }
        const size_t oidx = ((size_t)t * nq + h_q) * hd + d;
        const float g = (gate_attn != nullptr) ? (1.0f / (1.0f + expf(-to_f(gate_attn[oidx])))) : 1.0f;
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        out[oidx] = to_b((a * inv_l) * g);
    }
}

// ============================================================================
// 6. Inkling2 MoE Router & Combine
// ============================================================================

__global__ void k_router_topk(const float *__restrict__ logits, const float *__restrict__ bias,
                              float *__restrict__ weights, int *__restrict__ indices, int E,
                              int top_k, float route_scale) {
    pdl_trigger();
    pdl_wait_launder(logits, bias, weights, indices);

    extern __shared__ unsigned long long smem[];
    unsigned long long *mask = smem;               // ceil(E/64) words
    float *sv = (float *)(mask + ((E + 63) / 64)); // top_k floats
    int *si = (int *)(sv + top_k);                 // top_k ints
    __shared__ float red_f[33];
    __shared__ unsigned long long red_u[33];

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const float *lr = logits + (size_t)t * E;

    for (int i = tid; i < (E + 63) / 64; i += nth) mask[i] = 0ull;
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        unsigned long long best = 0ull;
        for (int e = tid; e < E; e += nth) {
            if (mask[e >> 6] & (1ull << (e & 63))) continue;
            const float s = 1.0f / (1.0f + expf(-lr[e]));
            const float sel_score = (bias != nullptr) ? (s + bias[e]) : s;
            unsigned long long key = ((unsigned long long)float_to_ordered_u32(sel_score) << 32) |
                                     (unsigned long long)(unsigned)(~e);
            if (key > best) best = key;
        }
        best = block_max64(best, red_u);
        if (tid == 0) {
            const int sel = ~(int)(unsigned)(best & 0xffffffffu);
            si[k] = sel;
            sv[k] = 1.0f / (1.0f + expf(-lr[sel]));
            mask[sel >> 6] |= (1ull << (sel & 63));
        }
        __syncthreads();
    }

    float ssum = 0.0f;
    for (int k = tid; k < top_k; k += nth) ssum += sv[k];
    ssum = block_sum(ssum, red_f);

    const float denom = ssum + 1e-20f;
    for (int k = tid; k < top_k; k += nth) {
        weights[(size_t)t * top_k + k] = route_scale * sv[k] / denom;
        indices[(size_t)t * top_k + k] = si[k];
    }
}

__global__ void k_moe_combine(const bf16 *__restrict__ expert_out,
                              const float *__restrict__ router_w, bf16 *__restrict__ out, int T,
                              int top_k, int H) {
    pdl_trigger();
    pdl_wait_launder(expert_out, router_w, out);

    const int t = blockIdx.x;
    if (t >= T) return;

    const float *wr = router_w + (size_t)t * top_k;
    const bf16 *er = expert_out + (size_t)t * top_k * H;
    bf16 *orow = out + (size_t)t * H;

    if ((H & 7) == 0 && ((((uintptr_t)er) | ((uintptr_t)orow)) & 15) == 0) {
        const int vecs = H >> 3;
        for (int vi = threadIdx.x; vi < vecs; vi += blockDim.x) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int k = 0; k < top_k; ++k) {
                const float w = wr[k];
                const uint4 xv = *reinterpret_cast<const uint4 *>(er + (size_t)k * H + (vi << 3));
                const bf16 *xb = reinterpret_cast<const bf16 *>(&xv);
#pragma unroll
                for (int q = 0; q < 8; ++q) acc[q] += w * to_f(xb[q]);
            }
            uint4 ov;
            bf16 *ob = reinterpret_cast<bf16 *>(&ov);
#pragma unroll
            for (int q = 0; q < 8; ++q) ob[q] = to_b(acc[q]);
            *reinterpret_cast<uint4 *>(orow + (vi << 3)) = ov;
        }
    } else {
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k) acc += wr[k] * to_f(er[(size_t)k * H + d]);
            orow[d] = to_b(acc);
        }
    }
}

// ============================================================================
// 7. FP32 LM-Head + Logit Softcap
// ============================================================================

template <int M, int R, int KS, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
k_lm_head_skinny(const bf16 *__restrict__ x, const bf16 *__restrict__ w,
                 float *__restrict__ out, int n, int k, float cap) {
    constexpr int U = 8 / R;
    constexpr int GROUPS = WARPS / KS;
    __shared__ float part[KS > 1 ? WARPS : 1][R * M];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int grp = warp / KS;
    const int ks = warp % KS;
    const int row0 = (blockIdx.x * GROUPS + grp) * R;
    const int chunks = k >> 3;
    const int per = (chunks + KS - 1) / KS;
    const int c0 = ks * per;
    const int c1 = min(chunks, c0 + per);

    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    pdl_trigger();
    if (row0 >= n) pdl_wait_launder(x, out);
    if (row0 < n) {
        const uint4 *wr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = min(row0 + r, n - 1);
            wr[r] = reinterpret_cast<const uint4 *>(w + (size_t)row * k);
        }
        uint4 wv0[U][R];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int r = 0; r < R; ++r)
                wv0[u][r] = ld_pre(wr[r] + min(c0 + lane + 32 * u, c1 - 1));
        pdl_wait_launder(x, out);

        const uint4 *xr = reinterpret_cast<const uint4 *>(x);
        auto body = [&](const uint4 (&wv)[U][R], int c) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                if (c + 32 * u < c1) {
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        uint4 xv = __ldg(xr + (size_t)m * chunks + c + 32 * u);
#pragma unroll
                        for (int r = 0; r < R; ++r) acc[r][m] = dot8(acc[r][m], wv[u][r], xv);
                    }
                }
            }
        };
        body(wv0, c0 + lane);
        for (int c = c0 + lane + 32 * U; c < c1; c += 32 * U) {
            uint4 wv[U][R];
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int r = 0; r < R; ++r)
                    if (c + 32 * u < c1) wv[u][r] = ld_stream(wr[r] + c + 32 * u);
            body(wv, c);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = warp_sum(acc[r][m]);

    auto apply_cap = [&](float v) -> float {
        return (cap > 0.0f) ? (cap * tanhf(v / cap)) : v;
    };

    if constexpr (KS == 1) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m)
                if (lane == r * M + m && row0 + r < n)
                    out[(size_t)m * n + row0 + r] = apply_cap(acc[r][m]);
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m)
                if (lane == r * M + m) part[warp][r * M + m] = acc[r][m];
        __syncthreads();
        if (ks == 0 && lane < R * M) {
            int r = lane / M;
            int m = lane % M;
            float v = part[warp][lane];
#pragma unroll
            for (int j = 1; j < KS; ++j) v += part[warp + j][lane];
            if (row0 + r < n) out[(size_t)m * n + row0 + r] = apply_cap(v);
        }
    }
}

template <int M, int R, int KS, int W>
cudaError_t launch_lm_skinny(const bf16 *x, const bf16 *w, float *out, int n, int k, float cap,
                             cudaStream_t s) {
    int rows_per_block = (W / KS) * R;
    int blocks = (n + rows_per_block - 1) / rows_per_block;
    return launch_pdl(k_lm_head_skinny<M, R, KS, W>, dim3(blocks), dim3(W * 32), 0, s, x, w, out,
                      n, k, cap);
}

template <int M>
cudaError_t launch_lm_m(const bf16 *x, const bf16 *w, float *out, int n, int k, float cap,
                        cudaStream_t s) {
    constexpr int RB = M > 8 ? 2 : 4;
    if (n >= 3072) return launch_lm_skinny<M, RB, 1, 4>(x, w, out, n, k, cap, s);
    return launch_lm_skinny<M, 2, 2, 4>(x, w, out, n, k, cap, s);
}

// General MMA GEMM + softcap epilogue for T > 16 when H % 32 == 0 and aligned.
__global__ void __launch_bounds__(128)
k_lm_head_mma(const bf16 *__restrict__ x, const bf16 *__restrict__ w, float *__restrict__ out,
              int T, int V, int H, float cap) {
    pdl_trigger();
    pdl_wait_launder(x, w, out);

    __shared__ __align__(16) bf16 As[16][40];
    __shared__ __align__(16) bf16 Bs[32][40];

    const int n0 = blockIdx.x * 32;
    const int m0 = blockIdx.y * 16;
    if (m0 >= T || n0 >= V) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int a_row = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int a_col = (lane >> 4) * 8;
    const int b_row = 8 * warp + (lane & 7);
    const int b_col = ((lane >> 3) & 1) * 8;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k < H; k += 32) {
        if (tid < 64) {
            int mr = tid >> 2;
            int g = tid & 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (m0 + mr < T) v = *reinterpret_cast<const uint4 *>(x + (size_t)(m0 + mr) * H + k + 8 * g);
            *reinterpret_cast<uint4 *>(&As[mr][8 * g]) = v;
        }
        {
            int nr = tid >> 2;
            int g = tid & 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (n0 + nr < V) v = *reinterpret_cast<const uint4 *>(w + (size_t)(n0 + nr) * H + k + 8 * g);
            *reinterpret_cast<uint4 *>(&Bs[nr][8 * g]) = v;
        }
        __syncthreads();

#pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            uint32_t af[4], bf[2];
            ty_ldm4(af, &As[a_row][16 * ki + a_col]);
            ty_ldm2(bf, &Bs[b_row][16 * ki + b_col]);
            ty_mma_m16n8k16_bf16(acc, af, bf[0], bf[1]);
        }
        __syncthreads();
    }

    const int r0 = m0 + (lane >> 2);
    const int r1 = r0 + 8;
    const int c0 = n0 + 8 * warp + 2 * (lane & 3);
    const int c1 = c0 + 1;
    auto write_val = [&](int r, int c, float v) {
        if (r < T && c < V) out[(size_t)r * V + c] = (cap > 0.0f) ? (cap * tanhf(v / cap)) : v;
    };
    write_val(r0, c0, acc[0]);
    write_val(r0, c1, acc[1]);
    write_val(r1, c0, acc[2]);
    write_val(r1, c1, acc[3]);
}

__global__ void k_lm_head_scalar(const bf16 *__restrict__ x, const bf16 *__restrict__ w,
                                 float *__restrict__ out, int T, int V, int H, float cap) {
    pdl_trigger();
    pdl_wait_launder(x, w, out);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int wpb = blockDim.x >> 5;
    const int col = blockIdx.x * wpb + warp;
    const int row = blockIdx.y;
    if (row >= T || col >= V) return;

    const bf16 *xr = x + (size_t)row * H;
    const bf16 *wr = w + (size_t)col * H;
    float acc = 0.0f;
    for (int i = lane; i < H; i += 32) acc += to_f(xr[i]) * to_f(wr[i]);
    acc = warp_sum(acc);
    if (lane == 0) out[(size_t)row * V + col] = (cap > 0.0f) ? (cap * tanhf(acc / cap)) : acc;
}

__global__ void k_softcap_f32(float *__restrict__ x, size_t n, float cap) {
    pdl_trigger();
    pdl_wait_launder(x);

    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && cap > 0.0f) x[idx] = cap * tanhf(x[idx] / cap);
}

__global__ void k_rel_logits(const bf16 *__restrict__ r, const bf16 *__restrict__ proj,
                             const int *__restrict__ positions, float *__restrict__ out, int T,
                             int nq, int d_rel, int rel_extent) {
    pdl_trigger();
    pdl_wait_launder(r, proj, positions, out);

    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    if (h >= nq || t >= T) return;

    const int max_d = (positions != nullptr) ? min(rel_extent - 1, positions[t]) : (rel_extent - 1);
    if ((int)(blockIdx.x * blockDim.x) > max_d) return;

    __shared__ float sh_r[64];
    const bf16 *rp = r + ((size_t)t * nq + h) * d_rel;

    if (d_rel <= 64) {
        if (threadIdx.x < d_rel) sh_r[threadIdx.x] = to_f(rp[threadIdx.x]);
        __syncthreads();
        if (d > max_d) return;
        float acc = 0.0f;
        for (int j = 0; j < d_rel; ++j) {
            acc = fmaf(sh_r[j], to_f(__ldg(&proj[(size_t)j * rel_extent + d])), acc);
        }
        out[((size_t)t * nq + h) * rel_extent + d] = acc;
    } else {
        if (d > max_d) return;
        float acc = 0.0f;
        for (int j = 0; j < d_rel; ++j) {
            acc = fmaf(to_f(rp[j]), to_f(__ldg(&proj[(size_t)j * rel_extent + d])), acc);
        }
        out[((size_t)t * nq + h) * rel_extent + d] = acc;
    }
}

__global__ void k_bf16_to_f32(const bf16 *__restrict__ src, float *__restrict__ dst, size_t n) {
    pdl_trigger();
    pdl_wait_launder(src, dst);
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = to_f(src[i]);
}

__global__ void k_add_bf16_to_f32(const bf16 *__restrict__ src, float *__restrict__ dst, size_t n) {
    pdl_trigger();
    pdl_wait_launder(src, dst);
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += to_f(src[i]);
}

__global__ void k_sconv_rollback(const float *__restrict__ pre_state_f32,
                                 const bf16 *__restrict__ hist_in_bf16,
                                 float *__restrict__ state_out_f32, int C, int row_off,
                                 int committed, int state_len) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (int j = 0; j < state_len; ++j) {
        const int idx = committed + j;
        float v;
        if (idx < state_len) {
            v = pre_state_f32[(size_t)idx * C + c];
        } else {
            const int src_row = row_off + idx - state_len;
            v = to_f(hist_in_bf16[(size_t)src_row * C + c]);
        }
        state_out_f32[(size_t)j * C + c] = v;
    }
}

struct SconvDesc {
    float *state_base;
    const bf16 *hist_base;
    uint64_t slot_stride_f32;
    uint32_t snap_off_f32;
    int32_t c;
};
// copied to the device as raw bytes from `SconvDesc` in crates/tenyak-cuda/src/inkling2.rs,
// which asserts the same layout
static_assert(sizeof(SconvDesc) == 32 && offsetof(SconvDesc, state_base) == 0 &&
                  offsetof(SconvDesc, hist_base) == 8 && offsetof(SconvDesc, slot_stride_f32) == 16 &&
                  offsetof(SconvDesc, snap_off_f32) == 24 && offsetof(SconvDesc, c) == 28,
              "SconvDesc layout is shared with Rust");

__global__ void k_sconv_snapshot_batched(const SconvDesc *__restrict__ descs, int n_convs,
                                         int slot, float *__restrict__ snap_out, int state_len) {
    const int idx_conv = blockIdx.y;
    if (idx_conv >= n_convs) return;
    const SconvDesc d = descs[idx_conv];
    const int n_elems = state_len * d.c;
    const float *src = d.state_base + (size_t)slot * d.slot_stride_f32;
    float *dst = snap_out + d.snap_off_f32;

    if (((n_elems & 3) == 0) && (((((uintptr_t)src) | ((uintptr_t)dst)) & 15) == 0)) {
        const int vecs = n_elems >> 2;
        const float4 *src4 = reinterpret_cast<const float4 *>(src);
        float4 *dst4 = reinterpret_cast<float4 *>(dst);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vecs; i += gridDim.x * blockDim.x) {
            dst4[i] = src4[i];
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_elems;
             i += gridDim.x * blockDim.x) {
            dst[i] = src[i];
        }
    }
}

__global__ void k_sconv_rollback_batched(const SconvDesc *__restrict__ descs, int n_convs,
                                         int slot, const float *__restrict__ pre_base,
                                         int row_off, int committed, int state_len) {
    const int idx_conv = blockIdx.y;
    if (idx_conv >= n_convs) return;
    const SconvDesc d = descs[idx_conv];
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d.c) return;

    const float *pre = pre_base + d.snap_off_f32;
    const bf16 *hist = d.hist_base;
    float *dst = d.state_base + (size_t)slot * d.slot_stride_f32;
    for (int j = 0; j < state_len; ++j) {
        const int idx = committed + j;
        float v;
        if (idx < state_len) {
            v = pre[(size_t)idx * d.c + c];
        } else {
            const int src_row = row_off + idx - state_len;
            v = to_f(hist[(size_t)src_row * d.c + c]);
        }
        dst[(size_t)j * d.c + c] = v;
    }
}

}  // namespace

// ============================================================================
// C ABI Entry Points
// ============================================================================

// mode 0: the batched kernel (the reference kernel for any shape it does not cover), 1: the
// reference kernel (`TENYAK_INKLING_ATTN_RES=ref`, inkattncheck), 2: the negative control.
static int attn_res_entry(int mode, const void *b0, const void *b1, const void *b2, const void *b3,
                          const void *partial, const float *queries, const void *norm_weights,
                          void *out, int T, int H, int num_blocks, int num_q, int partial_is_f32,
                          float eps, void *stream) {
    if (T <= 0) return 0;
    if (num_blocks < 0 || num_blocks > 4 || num_q <= 0 || num_q > ATTN_RES_MAX_Q || H <= 0)
        return -1;
    const int re = H <= 256 * LOOPK_RE_LO ? LOOPK_RE_LO : (H <= 256 * LOOPK_RE_HI ? LOOPK_RE_HI : 0);
    const bool v2 = mode != 1 && re != 0 && (num_q == 1 || num_q == 3);
    if (mode == 2 && !(v2 && re == LOOPK_RE_LO)) return -3;  // the control covers H <= 2304 only
    if (!v2) {
        TY_CHECK(launch_pdl(k_attn_res_ref, dim3(T), dim3(256), 0, (cudaStream_t)stream,
                            (const bf16 *)b0, (const bf16 *)b1, (const bf16 *)b2, (const bf16 *)b3,
                            partial, queries, (const bf16 *)norm_weights, out, T, H, num_blocks,
                            num_q, partial_is_f32, eps));
        return 0;
    }
    const AttnResArgs a{(const bf16 *)b0, (const bf16 *)b1, (const bf16 *)b2, (const bf16 *)b3,
                        partial, queries, (const bf16 *)norm_weights, out, T, H, partial_is_f32, eps};
    const bool norm = norm_weights != nullptr;
    const cudaStream_t st = (cudaStream_t)stream;
    if (mode == 2) {
        TY_CHECK((attn_res_nq<LOOPK_RE_LO, true>(num_blocks, num_q, norm, a, st)));
    } else if (re == LOOPK_RE_LO) {
        TY_CHECK((attn_res_nq<LOOPK_RE_LO, false>(num_blocks, num_q, norm, a, st)));
    } else {
        TY_CHECK((attn_res_nq<LOOPK_RE_HI, false>(num_blocks, num_q, norm, a, st)));
    }
    return 0;
}

extern "C" int ty_inkling_attn_res(const void *b0, const void *b1, const void *b2, const void *b3,
                                   const void *partial, const float *queries,
                                   const void *norm_weights, void *out, int T, int H,
                                   int num_blocks, int num_q, int partial_is_f32, float eps,
                                   void *stream) {
    return attn_res_entry(0, b0, b1, b2, b3, partial, queries, norm_weights, out, T, H, num_blocks,
                          num_q, partial_is_f32, eps, stream);
}

extern "C" int ty_inkling_attn_res_ref(const void *b0, const void *b1, const void *b2,
                                       const void *b3, const void *partial, const float *queries,
                                       const void *norm_weights, void *out, int T, int H,
                                       int num_blocks, int num_q, int partial_is_f32, float eps,
                                       void *stream) {
    return attn_res_entry(1, b0, b1, b2, b3, partial, queries, norm_weights, out, T, H, num_blocks,
                          num_q, partial_is_f32, eps, stream);
}

extern "C" int ty_inkling_attn_res_negctl(const void *b0, const void *b1, const void *b2,
                                          const void *b3, const void *partial,
                                          const float *queries, const void *norm_weights,
                                          void *out, int T, int H, int num_blocks, int num_q,
                                          int partial_is_f32, float eps, void *stream) {
    return attn_res_entry(2, b0, b1, b2, b3, partial, queries, norm_weights, out, T, H, num_blocks,
                          num_q, partial_is_f32, eps, stream);
}

extern "C" int ty_inkling_cross_pass_msgs(const void *b_prev, const void *partial_prev,
                                          const float *q_mlp_queries, const float *kv_queries,
                                          float *msg_out, int T, int H, int L_core,
                                          int partial_is_f32, float eps, void *stream) {
    if (T <= 0 || L_core <= 0) return 0;
    if (H <= 0) return -1;
    const int threads = 256;
    TY_CHECK(launch_pdl(k_cross_pass_msgs, dim3(T, L_core), dim3(threads), 0,
                        (cudaStream_t)stream, (const bf16 *)b_prev, partial_prev, q_mlp_queries,
                        kv_queries, msg_out, T, H, L_core, partial_is_f32, eps));
    return 0;
}

template <bool HAS_B, int RE, bool NEG>
static cudaError_t cross_pass_go(const bf16 *b_prev, const void *partial_prev, const float *qm,
                                 const float *kvq, float *msg_out, int T, int H, int l,
                                 int partial_is_f32, float eps, cudaStream_t st) {
    return launch_pdl(k_cross_pass_msgs_layer_v2<HAS_B, RE, NEG>, dim3(T), dim3(256), 0, st, b_prev,
                      partial_prev, qm, kvq, msg_out, T, H, l, partial_is_f32, eps);
}

// mode as attn_res_entry's
static int cross_pass_entry(int mode, const void *b_prev, const void *partial_prev,
                            const float *q_mlp_queries, const float *kv_queries, float *msg_out,
                            int T, int H, int layer_idx, int partial_is_f32, float eps,
                            void *stream) {
    if (T <= 0) return 0;
    if (H <= 0 || layer_idx < 0) return -1;
    const int re = H <= 256 * LOOPK_RE_LO ? LOOPK_RE_LO : (H <= 256 * LOOPK_RE_HI ? LOOPK_RE_HI : 0);
    const bool v2 = mode != 1 && re != 0;
    if (mode == 2 && !(v2 && re == LOOPK_RE_LO)) return -3;
    const cudaStream_t st = (cudaStream_t)stream;
    const bf16 *bp = (const bf16 *)b_prev;
    if (!v2) {
        TY_CHECK(launch_pdl(k_cross_pass_msgs_layer_ref, dim3(T), dim3(256), 0, st, bp, partial_prev,
                            q_mlp_queries, kv_queries, msg_out, T, H, layer_idx, partial_is_f32,
                            eps));
        return 0;
    }
    const bool has_b = bp != nullptr;
    if (mode == 2) {
        TY_CHECK((has_b ? cross_pass_go<true, LOOPK_RE_LO, true>(bp, partial_prev, q_mlp_queries, kv_queries, msg_out, T, H, layer_idx, partial_is_f32, eps, st)
                        : cross_pass_go<false, LOOPK_RE_LO, true>(bp, partial_prev, q_mlp_queries, kv_queries, msg_out, T, H, layer_idx, partial_is_f32, eps, st)));
    } else if (re == LOOPK_RE_LO) {
        TY_CHECK((has_b ? cross_pass_go<true, LOOPK_RE_LO, false>(bp, partial_prev, q_mlp_queries, kv_queries, msg_out, T, H, layer_idx, partial_is_f32, eps, st)
                        : cross_pass_go<false, LOOPK_RE_LO, false>(bp, partial_prev, q_mlp_queries, kv_queries, msg_out, T, H, layer_idx, partial_is_f32, eps, st)));
    } else {
        TY_CHECK((has_b ? cross_pass_go<true, LOOPK_RE_HI, false>(bp, partial_prev, q_mlp_queries, kv_queries, msg_out, T, H, layer_idx, partial_is_f32, eps, st)
                        : cross_pass_go<false, LOOPK_RE_HI, false>(bp, partial_prev, q_mlp_queries, kv_queries, msg_out, T, H, layer_idx, partial_is_f32, eps, st)));
    }
    return 0;
}

extern "C" int ty_inkling_cross_pass_msgs_layer(const void *b_prev, const void *partial_prev,
                                                 const float *q_mlp_queries,
                                                 const float *kv_queries, float *msg_out, int T,
                                                 int H, int layer_idx, int partial_is_f32,
                                                 float eps, void *stream) {
    return cross_pass_entry(0, b_prev, partial_prev, q_mlp_queries, kv_queries, msg_out, T, H,
                            layer_idx, partial_is_f32, eps, stream);
}

extern "C" int ty_inkling_cross_pass_msgs_layer_ref(const void *b_prev, const void *partial_prev,
                                                     const float *q_mlp_queries,
                                                     const float *kv_queries, float *msg_out,
                                                     int T, int H, int layer_idx,
                                                     int partial_is_f32, float eps, void *stream) {
    return cross_pass_entry(1, b_prev, partial_prev, q_mlp_queries, kv_queries, msg_out, T, H,
                            layer_idx, partial_is_f32, eps, stream);
}

extern "C" int ty_inkling_cross_pass_msgs_layer_negctl(const void *b_prev, const void *partial_prev,
                                                        const float *q_mlp_queries,
                                                        const float *kv_queries, float *msg_out,
                                                        int T, int H, int layer_idx,
                                                        int partial_is_f32, float eps,
                                                        void *stream) {
    return cross_pass_entry(2, b_prev, partial_prev, q_mlp_queries, kv_queries, msg_out, T, H,
                            layer_idx, partial_is_f32, eps, stream);
}

// mode as attn_res_entry's
static int msg_gate_prep_entry(int mode, const float *h, const float *m, void *out, int T, int H,
                               float eps, void *stream) {
    if (T <= 0) return 0;
    if (H <= 0) return -1;
    const int re = H <= 256 * LOOPK_RE_LO ? LOOPK_RE_LO : (H <= 256 * LOOPK_RE_HI ? LOOPK_RE_HI : 0);
    const bool v2 = mode != 1 && re != 0;
    if (mode == 2 && !(v2 && re == LOOPK_RE_LO)) return -3;
    const cudaStream_t st = (cudaStream_t)stream;
    if (!v2) {
        TY_CHECK(launch_pdl(k_msg_gate_prep_ref, dim3(T), dim3(256), 0, st, h, m, (bf16 *)out, T, H,
                            eps));
    } else if (mode == 2) {
        TY_CHECK(launch_pdl(k_msg_gate_prep_v2<LOOPK_RE_LO, true>, dim3(T), dim3(256), 0, st, h, m,
                            (bf16 *)out, T, H, eps));
    } else if (re == LOOPK_RE_LO) {
        TY_CHECK(launch_pdl(k_msg_gate_prep_v2<LOOPK_RE_LO, false>, dim3(T), dim3(256), 0, st, h, m,
                            (bf16 *)out, T, H, eps));
    } else {
        TY_CHECK(launch_pdl(k_msg_gate_prep_v2<LOOPK_RE_HI, false>, dim3(T), dim3(256), 0, st, h, m,
                            (bf16 *)out, T, H, eps));
    }
    return 0;
}

extern "C" int ty_inkling_msg_gate_prep(const float *h, const float *m, void *out, int T, int H,
                                        float eps, void *stream) {
    return msg_gate_prep_entry(0, h, m, out, T, H, eps, stream);
}

extern "C" int ty_inkling_msg_gate_prep_ref(const float *h, const float *m, void *out, int T, int H,
                                            float eps, void *stream) {
    return msg_gate_prep_entry(1, h, m, out, T, H, eps, stream);
}

extern "C" int ty_inkling_msg_gate_prep_negctl(const float *h, const float *m, void *out, int T,
                                               int H, float eps, void *stream) {
    return msg_gate_prep_entry(2, h, m, out, T, H, eps, stream);
}

extern "C" int ty_inkling_msg_gate_apply(const float *h, const float *m, const void *forget_raw,
                                         const void *gain_raw, const void *norm_w, void *out,
                                         int T, int H, int raw_is_f32, float eps, void *stream) {
    if (T <= 0) return 0;
    if (H <= 0) return -1;
    const int threads = 256;
    TY_CHECK(launch_pdl(k_msg_gate_apply, dim3(T), dim3(threads), 0, (cudaStream_t)stream, h, m,
                        forget_raw, gain_raw, (const bf16 *)norm_w, (bf16 *)out, T, H, raw_is_f32,
                        eps));
    return 0;
}

extern "C" int ty_inkling_msg_gate_up_apply(const float *h, const float *m, const void *msg_low,
                                            const void *forget_w, const void *gain_w,
                                            const void *norm_w, void *out, float *tmp_f32, int T,
                                            int H, int gate_rank, float eps, void *stream) {
    if (T <= 0) return 0;
    if (H <= 0 || gate_rank <= 0 || gate_rank > 256) return -1;
    cudaStream_t st = (cudaStream_t)stream;
    const int n_tiles = (H + MG_PART_ROWS - 1) / MG_PART_ROWS;
    if (T <= 16 && tmp_f32 != nullptr && n_tiles <= 64) {
        float *tmp_val = tmp_f32;
        float *tmp_sq = tmp_f32 + (size_t)T * H;
        TY_CHECK(launch_pdl(k_msg_gate_up_part, dim3((unsigned)n_tiles, (unsigned)T), dim3(256), 0,
                            st, h, m, (const bf16 *)msg_low, (const bf16 *)forget_w,
                            (const bf16 *)gain_w, tmp_val, tmp_sq, T, H, gate_rank, n_tiles));
        TY_CHECK(launch_pdl(k_msg_gate_norm_write, dim3((unsigned)T), dim3(256), 0, st, tmp_val,
                            tmp_sq, (const bf16 *)norm_w, (bf16 *)out, T, H, n_tiles, eps));
        return 0;
    }
    TY_CHECK(launch_pdl(k_msg_gate_up_apply, dim3((unsigned)T), dim3(256), 0, st, h, m,
                        (const bf16 *)msg_low, (const bf16 *)forget_w, (const bf16 *)gain_w,
                        (const bf16 *)norm_w, (bf16 *)out, T, H, gate_rank, eps));
    return 0;
}

extern "C" int ty_inkling_split_qrg_sink(const void *src, void *q, void *r, void *gate, void *sink,
                                         int T, int q_dim, int r_dim, int nq, void *stream) {
    if (T <= 0) return 0;
    if (q_dim <= 0 || r_dim <= 0 || nq <= 0) return -1;
    const int total = 2 * q_dim + r_dim + nq;
    const bool vec8 = (((q_dim | r_dim | nq) & 7) == 0) &&
                      (((((uintptr_t)src) | ((uintptr_t)q) | ((uintptr_t)r) | ((uintptr_t)gate) |
                         ((uintptr_t)sink)) &
                        15) == 0);
    const int count = vec8 ? (total >> 3) : total;
    const int threads = 256;
    dim3 g((unsigned)((count + threads - 1) / threads), (unsigned)T);
    TY_CHECK(launch_pdl(k_split_qrg_sink, g, dim3(threads), 0, (cudaStream_t)stream,
                        (const bf16 *)src, (bf16 *)q, (bf16 *)r, (bf16 *)gate, (bf16 *)sink, T,
                        q_dim, r_dim, nq));
    return 0;
}

extern "C" int ty_inkling_split_kv(const void *src, void *k, void *v, int T, int kv_dim,
                                   void *stream) {
    if (T <= 0) return 0;
    if (kv_dim <= 0) return -1;
    const int total = 2 * kv_dim;
    const bool vec8 =
        ((kv_dim & 7) == 0) && (((((uintptr_t)src) | ((uintptr_t)k) | ((uintptr_t)v)) & 15) == 0);
    const int count = vec8 ? (total >> 3) : total;
    const int threads = 256;
    dim3 g((unsigned)((count + threads - 1) / threads), (unsigned)T);
    TY_CHECK(launch_pdl(k_split_kv, g, dim3(threads), 0, (cudaStream_t)stream, (const bf16 *)src,
                        (bf16 *)k, (bf16 *)v, T, kv_dim));
    return 0;
}

extern "C" int ty_inkling_sconv_static(const void *x, const void *w, const void *residual,
                                       void *out, float *conv_state, const int *seq_ids,
                                       const int *positions, int T, int C, int out_mode,
                                       void *stream) {
    if (T <= 0) return 0;
    if (C <= 0 || out_mode < 0 || out_mode > 4) return -1;
    if (out_mode >= 2 && residual == nullptr) return -1;
    const int threads = 128;
    const int c_blocks = (C + threads - 1) / threads;
    if (T <= 64) {
        TY_CHECK(launch_pdl(k_sconv_seq<false>, dim3(c_blocks), dim3(threads), 0,
                            (cudaStream_t)stream, (const bf16 *)x, (const bf16 *)w,
                            (const bf16 *)nullptr, residual, out, conv_state, seq_ids, positions,
                            T, C, 1, 1, out_mode));
        return 0;
    }
    const int t_blocks = (T + SCONV_PREFILL_TT - 1) / SCONV_PREFILL_TT;
    TY_CHECK(launch_pdl(k_sconv_prefill<false>, dim3(c_blocks, t_blocks), dim3(threads), 0,
                        (cudaStream_t)stream, (const bf16 *)x, (const bf16 *)w,
                        (const bf16 *)nullptr, residual, out, conv_state, seq_ids, positions, T, C,
                        1, 1, out_mode));
    // Launched without PDL so prefill reads finish before state writes begin.
    const int st_t_blocks = (T + 63) / 64;
    k_sconv_state_update<<<dim3(c_blocks, st_t_blocks), threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, conv_state, seq_ids, positions, T, C);
    TY_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int ty_inkling_sconv_dynamic(const void *x, const void *static_w, const void *dyn_w,
                                        const void *residual, void *out, float *conv_state,
                                        const int *seq_ids, const int *positions, int T, int C,
                                        int nkv, int out_mode, void *stream) {
    if (T <= 0) return 0;
    if (C <= 0 || nkv <= 0 || (C % nkv) != 0 || out_mode < 0 || out_mode > 4) return -1;
    if (out_mode >= 2 && residual == nullptr) return -1;
    const int hd = C / nkv;
    const int threads = 128;
    const int c_blocks = (C + threads - 1) / threads;
    if (T <= 64) {
        TY_CHECK(launch_pdl(k_sconv_seq<true>, dim3(c_blocks), dim3(threads), 0,
                            (cudaStream_t)stream, (const bf16 *)x, (const bf16 *)static_w,
                            (const bf16 *)dyn_w, residual, out, conv_state, seq_ids, positions, T,
                            C, nkv, hd, out_mode));
        return 0;
    }
    const int t_blocks = (T + SCONV_PREFILL_TT - 1) / SCONV_PREFILL_TT;
    TY_CHECK(launch_pdl(k_sconv_prefill<true>, dim3(c_blocks, t_blocks), dim3(threads), 0,
                        (cudaStream_t)stream, (const bf16 *)x, (const bf16 *)static_w,
                        (const bf16 *)dyn_w, residual, out, conv_state, seq_ids, positions, T, C,
                        nkv, hd, out_mode));
    const int st_t_blocks = (T + 63) / 64;
    k_sconv_state_update<<<dim3(c_blocks, st_t_blocks), threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, conv_state, seq_ids, positions, T, C);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// The KV cache arguments every attention launcher takes: `kv_fmt` (0 bf16, 1 fp8: the
// Rust KvDtype::code) and `kv_slot_bytes`, the byte stride between slots (used only when
// ring_cap == 0).  Returns the stride in the kernels' storage unit (bf16 elements, fp8
// bytes) or -1 when the arguments are refused: an unknown format; fp8 on a ring (SWA
// never reads a quantised stride), with null cache pointers, with hd not a multiple of
// 32, or with a slot stride / pointers not 4-byte aligned (the row scale is a float);
// bf16 with an odd slot stride (it would silently truncate).
static int64_t kv_stride_units(int kv_fmt, int64_t kv_slot_bytes, int ring_cap, int hd,
                               const void *kv_k, const void *kv_v) {
    if (ring_cap < 0) return -1;
    if (kv_fmt == KVQ_FP8) {
        if (ring_cap > 0 || kv_k == nullptr || kv_v == nullptr || hd % 32 != 0) return -1;
        if ((kv_slot_bytes & 3) != 0 || (((uintptr_t)kv_k | (uintptr_t)kv_v) & 3) != 0) return -1;
        return kv_slot_bytes;
    }
    if (kv_fmt != KVQ_BF16) return -1;
    if (ring_cap == 0 && (kv_slot_bytes & 1) != 0) return -1;
    return kv_slot_bytes / 2;
}

extern "C" int ty_inkling_qkvr_prep(void *q, void *k, void *v, void *r, const void *q_scale,
                                    const void *rel_scale, void *kv_k, void *kv_v,
                                    const int *seq_ids, const int *positions, int T, int nq,
                                    int nkv, int hd, int d_rel, int ring_cap, int kv_fmt,
                                    int64_t kv_slot_bytes, float qk_clip_thresh,
                                    float rel_clip_thresh, int is_global, float log_n_floor,
                                    float log_alpha, float eps, void *stream) {
    if (T <= 0) return 0;
    if (nq <= 0 || nkv <= 0 || hd <= 0 || hd > 256 || d_rel > 256) return -1;
    const int64_t kv_stride = kv_stride_units(kv_fmt, kv_slot_bytes, ring_cap, hd, kv_k, kv_v);
    if (kv_stride < 0) return -1;
    const int r_cnt = (r != nullptr && d_rel > 0) ? (T * nq) : 0;
    const int total_warps = T * (nq + 2 * nkv) + r_cnt;
    const int threads = 256;
    const int wpb = threads / 32;
    const int blocks = (total_warps + wpb - 1) / wpb;
    TY_CHECK(launch_pdl(kv_fmt == KVQ_FP8 ? k_qkvr_prep<KVQ_FP8> : k_qkvr_prep<KVQ_BF16>,
                        dim3(blocks), dim3(threads), 0, (cudaStream_t)stream,
                        (bf16 *)q, (bf16 *)k, (bf16 *)v, (bf16 *)r, (const bf16 *)q_scale,
                        (const bf16 *)rel_scale, kv_k, kv_v, seq_ids, positions,
                        T, nq, nkv, hd, d_rel, ring_cap, kv_stride, qk_clip_thresh,
                        rel_clip_thresh, is_global, log_n_floor, log_alpha, eps));
    return 0;
}

extern "C" int ty_inkling_swa_ring_commit(const void *ws_k, const void *ws_v, void *kv_k,
                                          void *kv_v, const int *seq_ids, const int *positions,
                                          int T, int nkv, int hd, int ring_cap, int window,
                                          void *stream) {
    if (T <= 0 || window <= 0) return 0;
    if (ring_cap <= 0 || nkv <= 0 || hd <= 0) return -1;
    const int row_elems = nkv * hd;
    const int threads = 256;
    TY_CHECK(launch_pdl(k_swa_ring_commit, dim3(T), dim3(threads), 0, (cudaStream_t)stream,
                        (const bf16 *)ws_k, (const bf16 *)ws_v, (bf16 *)kv_k, (bf16 *)kv_v,
                        seq_ids, positions, T, row_elems, ring_cap, window));
    return 0;
}

extern "C" size_t ty_inkling_attn_decode_workspace_bytes(int max_T, int nq, int hd,
                                                         int max_splits) {
    if (max_T <= 0 || nq <= 0 || hd <= 0 || max_splits <= 1) return 0;
    return (size_t)max_T * nq * max_splits * (size_t)(2 + hd) * sizeof(float);
}

extern "C" int ty_inkling_attn_decode(const void *q, const void *kv_k, const void *kv_v,
                                      const void *rel_logits, const void *sink,
                                      const void *gate_attn, void *out, const int *seq_ids,
                                      const int *positions, void *workspace, size_t workspace_bytes,
                                      int T, int nq, int nkv, int hd, int rel_extent, int window,
                                      int ring_cap, int kv_fmt, int64_t kv_slot_bytes,
                                      int rel_is_f32, int max_splits, void *stream) {
    if (T <= 0) return 0;
    if (nq <= 0 || nkv <= 0 || (nq % nkv) != 0 || hd <= 0 || hd > 256) return -1;
    const int64_t kv_stride = kv_stride_units(kv_fmt, kv_slot_bytes, ring_cap, hd, kv_k, kv_v);
    if (kv_stride < 0) return -1;
    const bool fp8 = kv_fmt == KVQ_FP8;

    // grouped path (#52): hd 128, 16-byte aligned rows, up to 4 q heads per kv head
    // (kv_stride is in elements for bf16, bytes for fp8: 16 bytes either way)
    const int nrep = nq / nkv;
    const bool gqa =
        (hd == 128) && nrep >= 1 && nrep <= 4 && (ring_cap > 0 || (kv_stride & (fp8 ? 15 : 7)) == 0) &&
        (((((uintptr_t)q) | ((uintptr_t)kv_k) | ((uintptr_t)kv_v)) & 15) == 0);
    int g_max = std::min(max_splits, ATTN_DEC_MAX_SPLITS_GQA);
    if (window > 0) g_max = std::min(g_max, (window + ATTN_GQA_SPLIT_KV - 1) / ATTN_GQA_SPLIT_KV);
    if (workspace != nullptr && gqa && g_max > 1) {
        const int s_max = g_max;
        size_t need = ty_inkling_attn_decode_workspace_bytes(T, nq, hd, s_max);
        if (workspace_bytes < need) return -1;
        auto launch = [&](auto kern) {
            return launch_pdl(kern, dim3(nkv, T, s_max), dim3(ATTN_DEC_THREADS), 0,
                              (cudaStream_t)stream, (const bf16 *)q, kv_k, kv_v, rel_logits,
                              (float *)workspace, seq_ids, positions, T, nq, nkv, rel_extent,
                              window, ring_cap, kv_stride, rel_is_f32, s_max);
        };
        switch (nrep) {
            case 1: TY_CHECK(fp8 ? launch(k_attn_decode_gqa<1, KVQ_FP8>) : launch(k_attn_decode_gqa<1, KVQ_BF16>)); break;
            case 2: TY_CHECK(fp8 ? launch(k_attn_decode_gqa<2, KVQ_FP8>) : launch(k_attn_decode_gqa<2, KVQ_BF16>)); break;
            case 3: TY_CHECK(fp8 ? launch(k_attn_decode_gqa<3, KVQ_FP8>) : launch(k_attn_decode_gqa<3, KVQ_BF16>)); break;
            default: TY_CHECK(fp8 ? launch(k_attn_decode_gqa<4, KVQ_FP8>) : launch(k_attn_decode_gqa<4, KVQ_BF16>)); break;
        }
        TY_CHECK(launch_pdl(k_attn_decode_gqa_comb, dim3(nq, T), dim3(ATTN_DEC_THREADS), 0,
                            (cudaStream_t)stream, (const float *)workspace, (const bf16 *)sink,
                            (const bf16 *)gate_attn, (bf16 *)out, positions, T, nq, window,
                            s_max));
        return 0;
    }

    // the per-q-head kernel keeps its old cap of 8 splits of >= 256 keys
    int s_max = std::min(max_splits, 8);
    if (window > 0) {
        int win_splits = (window + ATTN_DEC_SPLIT_KV - 1) / ATTN_DEC_SPLIT_KV;
        if (win_splits < s_max) s_max = win_splits;
    }

    const bool hd128_vec =
        (hd == 128) && (ring_cap > 0 || (kv_stride & 3) == 0) &&
        (((((uintptr_t)q) | ((uintptr_t)kv_k) | ((uintptr_t)kv_v)) & 7) == 0);

    if (workspace != nullptr && s_max > 1) {
        size_t need = ty_inkling_attn_decode_workspace_bytes(T, nq, hd, s_max);
        if (workspace_bytes < need) return -1;
        auto launch = [&](auto kern) {
            return launch_pdl(kern, dim3(nq, T, s_max), dim3(ATTN_DEC_THREADS), 0,
                              (cudaStream_t)stream, (const bf16 *)q, kv_k, kv_v, rel_logits,
                              (const bf16 *)sink, (const bf16 *)gate_attn, workspace, seq_ids,
                              positions, T, nq, nkv, hd, rel_extent, window, ring_cap, kv_stride,
                              rel_is_f32, s_max);
        };
        if (hd128_vec) {
            TY_CHECK(fp8 ? launch(k_attn_decode<true, 128, KVQ_FP8>) : launch(k_attn_decode<true, 128, KVQ_BF16>));
        } else {
            TY_CHECK(fp8 ? launch(k_attn_decode<true, 0, KVQ_FP8>) : launch(k_attn_decode<true, 0, KVQ_BF16>));
        }
        TY_CHECK(launch_pdl(k_attn_decode_comb, dim3(nq, T), dim3(ATTN_DEC_THREADS), 0,
                            (cudaStream_t)stream, (const float *)workspace, (const bf16 *)sink,
                            (const bf16 *)gate_attn, (bf16 *)out, positions, T, nq, hd, window,
                            s_max));
        return 0;
    }

    auto launch1 = [&](auto kern) {
        return launch_pdl(kern, dim3(nq, T), dim3(ATTN_DEC_THREADS), 0, (cudaStream_t)stream,
                          (const bf16 *)q, kv_k, kv_v, rel_logits, (const bf16 *)sink,
                          (const bf16 *)gate_attn, out, seq_ids, positions, T, nq, nkv, hd,
                          rel_extent, window, ring_cap, kv_stride, rel_is_f32, 1);
    };
    if (hd128_vec) {
        TY_CHECK(fp8 ? launch1(k_attn_decode<false, 128, KVQ_FP8>) : launch1(k_attn_decode<false, 128, KVQ_BF16>));
    } else {
        TY_CHECK(fp8 ? launch1(k_attn_decode<false, 0, KVQ_FP8>) : launch1(k_attn_decode<false, 0, KVQ_BF16>));
    }
    return 0;
}

extern "C" int ty_inkling_attn_prefill(const void *q, const void *r, const void *rel_proj,
                                       const void *sink, const void *gate_attn, const void *kv_k,
                                       const void *kv_v, const void *ws_k, const void *ws_v,
                                       void *out, const int *seq_ids, const int *positions, int T,
                                       int nq, int nkv, int hd, int d_rel, int rel_extent,
                                       int window, int ring_cap, int kv_fmt,
                                       int64_t kv_slot_bytes, int rel_transposed, void *stream) {
    if (T <= 0) return 0;
    if (nq <= 0 || nkv <= 0 || (nq % nkv) != 0 || hd <= 0 || hd > 256) return -1;
    if (ring_cap > 0 && (ws_k == nullptr || ws_v == nullptr)) return -1;
    const int64_t kv_stride = kv_stride_units(kv_fmt, kv_slot_bytes, ring_cap, hd, kv_k, kv_v);
    if (kv_stride < 0) return -1;
    const bool fp8 = kv_fmt == KVQ_FP8;

    // (kv_stride is in elements for bf16, bytes for fp8: 16 bytes either way)
    const bool aligned16 =
        (ring_cap > 0 || (kv_stride & (fp8 ? 15 : 7)) == 0) &&
        ((((uintptr_t)q) | ((uintptr_t)gate_attn) | ((uintptr_t)kv_k) | ((uintptr_t)kv_v) |
          ((uintptr_t)ws_k) | ((uintptr_t)ws_v) | ((uintptr_t)out)) &
         15) == 0;
    auto launch_mma = [&](auto kern) {
        return launch_pdl(kern, dim3((T + PF_BQ - 1) / PF_BQ, nq), dim3(PF_THREADS), 0,
                          (cudaStream_t)stream, (const bf16 *)q, (const bf16 *)r,
                          (const bf16 *)rel_proj, (const bf16 *)sink, (const bf16 *)gate_attn,
                          kv_k, kv_v, (const bf16 *)ws_k, (const bf16 *)ws_v, (bf16 *)out,
                          seq_ids, positions, T, nq, nkv, d_rel, rel_extent, window, ring_cap,
                          kv_stride, rel_transposed);
    };
    if (aligned16 && hd == 128) {
        TY_CHECK(fp8 ? launch_mma(k_attn_prefill_mma<128, KVQ_FP8>) : launch_mma(k_attn_prefill_mma<128, KVQ_BF16>));
        return 0;
    }
    if (aligned16 && hd == 64) {
        TY_CHECK(fp8 ? launch_mma(k_attn_prefill_mma<64, KVQ_FP8>) : launch_mma(k_attn_prefill_mma<64, KVQ_BF16>));
        return 0;
    }
    auto launch_simt = [&](auto kern) {
        return launch_pdl(kern, dim3(T, nq), dim3(ATTN_DEC_THREADS), 0, (cudaStream_t)stream,
                          (const bf16 *)q, (const bf16 *)r, (const bf16 *)rel_proj,
                          (const bf16 *)sink, (const bf16 *)gate_attn, kv_k, kv_v,
                          (const bf16 *)ws_k, (const bf16 *)ws_v, (bf16 *)out, seq_ids, positions,
                          T, nq, nkv, hd, d_rel, rel_extent, window, ring_cap, kv_stride,
                          rel_transposed);
    };
    TY_CHECK(fp8 ? launch_simt(k_attn_prefill_simt<KVQ_FP8>) : launch_simt(k_attn_prefill_simt<KVQ_BF16>));
    return 0;
}

extern "C" int ty_inkling_router_topk(const float *logits, const float *bias, float *weights,
                                      int *indices, int T, int E, int top_k, float route_scale,
                                      void *stream) {
    if (T <= 0) return 0;
    if (E <= 0 || top_k <= 0 || top_k > E) return -1;
    const int threads = 128;
    const size_t smem = ((size_t)((E + 63) / 64)) * sizeof(unsigned long long) +
                        (size_t)top_k * (sizeof(float) + sizeof(int));
    TY_CHECK(launch_pdl(k_router_topk, dim3(T), dim3(threads), smem, (cudaStream_t)stream, logits,
                        bias, weights, indices, E, top_k, route_scale));
    return 0;
}

extern "C" int ty_inkling_moe_combine(const void *expert_out, const float *router_w, void *out,
                                      int T, int top_k, int H, void *stream) {
    if (T <= 0) return 0;
    if (top_k <= 0 || H <= 0) return -1;
    const int threads = 256;
    TY_CHECK(launch_pdl(k_moe_combine, dim3(T), dim3(threads), 0, (cudaStream_t)stream,
                        (const bf16 *)expert_out, router_w, (bf16 *)out, T, top_k, H));
    return 0;
}

extern "C" int ty_inkling_lm_head_f32_softcap(const void *x, const void *w, float *out, int T,
                                              int V_unpad, int H, float cap, void *stream) {
    if (T <= 0 || V_unpad <= 0) return 0;
    if (H <= 0) return -1;
    cudaStream_t s = (cudaStream_t)stream;
    const bf16 *xb = (const bf16 *)x;
    const bf16 *wb = (const bf16 *)w;
    const bool aligned16 = ((((uintptr_t)x) | ((uintptr_t)w)) & 15) == 0;

    if (T <= 16 && (H & 7) == 0 && H >= 8 && aligned16) {
        cudaError_t e;
        switch (T) {
            case 1: e = launch_lm_m<1>(xb, wb, out, V_unpad, H, cap, s); break;
            case 2: e = launch_lm_m<2>(xb, wb, out, V_unpad, H, cap, s); break;
            case 3: e = launch_lm_m<3>(xb, wb, out, V_unpad, H, cap, s); break;
            case 4: e = launch_lm_m<4>(xb, wb, out, V_unpad, H, cap, s); break;
            case 5: e = launch_lm_m<5>(xb, wb, out, V_unpad, H, cap, s); break;
            case 6: e = launch_lm_m<6>(xb, wb, out, V_unpad, H, cap, s); break;
            case 7: e = launch_lm_m<7>(xb, wb, out, V_unpad, H, cap, s); break;
            case 8: e = launch_lm_m<8>(xb, wb, out, V_unpad, H, cap, s); break;
            case 9: e = launch_lm_m<9>(xb, wb, out, V_unpad, H, cap, s); break;
            case 10: e = launch_lm_m<10>(xb, wb, out, V_unpad, H, cap, s); break;
            case 11: e = launch_lm_m<11>(xb, wb, out, V_unpad, H, cap, s); break;
            case 12: e = launch_lm_m<12>(xb, wb, out, V_unpad, H, cap, s); break;
            case 13: e = launch_lm_m<13>(xb, wb, out, V_unpad, H, cap, s); break;
            case 14: e = launch_lm_m<14>(xb, wb, out, V_unpad, H, cap, s); break;
            case 15: e = launch_lm_m<15>(xb, wb, out, V_unpad, H, cap, s); break;
            default: e = launch_lm_m<16>(xb, wb, out, V_unpad, H, cap, s); break;
        }
        TY_CHECK(e);
        return 0;
    }

    if ((H & 31) == 0 && aligned16) {
        dim3 grid((V_unpad + 31) / 32, (T + 15) / 16);
        TY_CHECK(launch_pdl(k_lm_head_mma, grid, dim3(128), 0, s, xb, wb, out, T, V_unpad, H, cap));
        return 0;
    }

    const int threads = 256;
    const int wpb = threads / 32;
    TY_CHECK(launch_pdl(k_lm_head_scalar, dim3((V_unpad + wpb - 1) / wpb, T), dim3(threads), 0, s,
                        xb, wb, out, T, V_unpad, H, cap));
    return 0;
}

extern "C" int ty_inkling_softcap_f32(float *x, size_t n, float cap, void *stream) {
    if (n == 0) return 0;
    const int threads = 256;
    TY_CHECK(launch_pdl(k_softcap_f32, dim3((unsigned int)((n + threads - 1) / threads)),
                        dim3(threads), 0, (cudaStream_t)stream, x, n, cap));
    return 0;
}

extern "C" int ty_inkling_rel_logits(const void *r, const void *proj, float *out, int T, int nq,
                                     int d_rel, int rel_extent, void *stream) {
    if (T <= 0 || nq <= 0 || rel_extent <= 0) return 0;
    if (d_rel < 0) return -1;
    const int threads = 256;
    dim3 grid((unsigned)((rel_extent + threads - 1) / threads), (unsigned)nq, (unsigned)T);
    TY_CHECK(launch_pdl(k_rel_logits, grid, dim3(threads), 0, (cudaStream_t)stream,
                        (const bf16 *)r, (const bf16 *)proj, (const int *)nullptr, out, T, nq,
                        d_rel, rel_extent));
    return 0;
}

extern "C" int ty_inkling_rel_logits_pos(const void *r, const void *proj, const int *positions,
                                         float *out, int T, int nq, int d_rel, int rel_extent,
                                         void *stream) {
    if (T <= 0 || nq <= 0 || rel_extent <= 0) return 0;
    if (d_rel < 0) return -1;
    const int threads = 256;
    dim3 grid((unsigned)((rel_extent + threads - 1) / threads), (unsigned)nq, (unsigned)T);
    TY_CHECK(launch_pdl(k_rel_logits, grid, dim3(threads), 0, (cudaStream_t)stream,
                        (const bf16 *)r, (const bf16 *)proj, positions, out, T, nq, d_rel,
                        rel_extent));
    return 0;
}

extern "C" int ty_inkling_bf16_to_f32(const void *src, float *dst, size_t n, void *stream) {
    if (n == 0) return 0;
    const int threads = 256;
    TY_CHECK(launch_pdl(k_bf16_to_f32, dim3((unsigned int)((n + threads - 1) / threads)),
                        dim3(threads), 0, (cudaStream_t)stream, (const bf16 *)src, dst, n));
    return 0;
}

extern "C" int ty_inkling_add_bf16_to_f32(const void *src, float *dst, size_t n, void *stream) {
    if (n == 0) return 0;
    const int threads = 256;
    TY_CHECK(launch_pdl(k_add_bf16_to_f32, dim3((unsigned int)((n + threads - 1) / threads)),
                        dim3(threads), 0, (cudaStream_t)stream, (const bf16 *)src, dst, n));
    return 0;
}

extern "C" int ty_inkling_sconv_rollback(const float *pre_state_f32, const void *hist_in_bf16,
                                         float *state_out_f32, int c, int row_off, int committed,
                                         int state_len, void *stream) {
    if (c <= 0 || state_len <= 0 || row_off < 0 || committed < 0) return -1;
    const int threads = 128;
    const int blocks = (c + threads - 1) / threads;
    k_sconv_rollback<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        pre_state_f32, (const bf16 *)hist_in_bf16, state_out_f32, c, row_off, committed, state_len);
    TY_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int ty_inkling_sconv_snapshot_batched(const void *descs, int n_convs, int slot,
                                                 void *snap_out, int max_c, int state_len,
                                                 void *stream) {
    if (n_convs <= 0) return 0;
    if (descs == nullptr || snap_out == nullptr || max_c <= 0 || state_len <= 0 || slot < 0)
        return -1;
    const int threads = 256;
    const int max_elems = state_len * max_c;
    const int blocks_x = ((max_elems / 4) + threads - 1) / threads;
    dim3 g((unsigned)max(1, blocks_x), (unsigned)n_convs);
    k_sconv_snapshot_batched<<<g, threads, 0, (cudaStream_t)stream>>>(
        (const SconvDesc *)descs, n_convs, slot, (float *)snap_out, state_len);
    TY_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int ty_inkling_sconv_rollback_batched(const void *descs, int n_convs, int slot,
                                                 const void *pre_base, int max_c, int row_off,
                                                 int committed, int state_len, void *stream) {
    if (n_convs <= 0) return 0;
    if (descs == nullptr || pre_base == nullptr || max_c <= 0 || state_len <= 0 || slot < 0 ||
        row_off < 0 || committed < 0)
        return -1;
    const int threads = 128;
    const int blocks_x = (max_c + threads - 1) / threads;
    dim3 g((unsigned)blocks_x, (unsigned)n_convs);
    k_sconv_rollback_batched<<<g, threads, 0, (cudaStream_t)stream>>>(
        (const SconvDesc *)descs, n_convs, slot, (const float *)pre_base, row_off, committed,
        state_len);
    TY_CHECK(cudaGetLastError());
    return 0;
}
