// Inkling-2-Mini block attention residuals and cross-pass messages (sm_121).
// Shared helpers and conventions: tenyak_inkling2.cuh.

#define PDL_GROUP 256
#include "tenyak_api.h"
#include "tenyak_inkling2.cuh"

namespace {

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

// Computes the [4, T, H] messages (q, k, v, mlp) for loop layer `l`.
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
// `k_attn_res_ref` and `k_cross_pass_msgs_layer_ref` above are the original kernels, kept
// untouched:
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
