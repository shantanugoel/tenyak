// Inkling-2-Mini cross-pass message gates (sm_121).
// Shared helpers and conventions: tenyak_inkling2.cuh.

#define PDL_GROUP 256
#include "tenyak_api.h"
#include "tenyak_inkling2.cuh"

namespace {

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

}  // namespace

// ============================================================================
// C ABI Entry Points
// ============================================================================

// mode as attn_res_entry's (tenyak_inkling2_attnres.cu)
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

extern "C" int ty_inkling_msg_gate_up_apply(const float *h, const float *m, const void *msg_low,
                                            const void *forget_w, const void *gain_w,
                                            const void *norm_w, void *out, float *tmp_f32, int T,
                                            int H, int gate_rank, float eps, void *stream) {
    if (T <= 0) return 0;
    if (H <= 0 || gate_rank <= 0 || gate_rank > 256) return -1;
    cudaStream_t st = (cudaStream_t)stream;
    const int n_tiles = (H + MG_PART_ROWS - 1) / MG_PART_ROWS;
    if (T <= TY_ROW_INVARIANT_MAX_T && tmp_f32 != nullptr && n_tiles <= 64) {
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
