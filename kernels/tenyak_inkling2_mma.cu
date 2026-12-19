// ty-gencode: sm_121a
// sm_121a NVFP4 (fouroversix_mae) & MXFP8 (ue8m0) MoE kernels for Inkling-2-Mini.
//
// The `ty-gencode: sm_121a` directive on line 1 compiles this unit with
// `-gencode arch=compute_121a,code=sm_121a` in crates/tenyak-cuda/build.rs, so hardware `cvt.rn.satfinite.e2m1x2.f32`,
// `mma.sync.aligned.m16n8k64...kind::mxf4nvf4.block_scale.scale_vec::4X`, and
// `mma.sync.aligned.m16n8k32...kind::mxf8f6f4.block_scale.scale_vec::1X` are
// available without affecting any sm_121 translation unit.
//
// Conventions:
//   * Tensors are row-major; activations/outputs are __nv_bfloat16 unless noted.
//   * w13 weights are interleaved along dim 1: row 2*j = gate[j], row 2*j+1 = up[j].
//   * NVFP4 packed bytes store even element in low nibble [3:0], odd in high [7:4];
//     block size = 16, block scales = unsigned E4M3FN, per-row amax + per-expert w_amax / w_denom[0].
//   * MXFP8 uses E4M3FN elements, block size = 32, UE8M0 scales (uint8_t exponent, bias 127).
//   * Decode kernels (`ty_inkling_moed_*`) are strictly row-invariant across T.
//   * All `extern "C"` functions return 0 on success or nonzero on error, launch on
//     the given stream, and never synchronize.

#define PDL_GROUP 16
#include "tenyak_api.h"
#include "tenyak_pdl.cuh"
#include "ty_common.cuh"
#include "ty_mma.cuh"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#define INK_FLT_MAX 3.4028234663852886e38f

__device__ __forceinline__ float to_f(bf16 v) { return ty_to_f(v); }
__device__ __forceinline__ bf16 to_b(float v) { return ty_to_b(v); }

// ------------------------------------------------------------------ hardware cvt & decode

__device__ __forceinline__ uint8_t hw_e2m1x2(float lo, float hi) {
    unsigned short s;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; mov.b16 %0, {t, 0}; }"
        : "=h"(s)
        : "f"(lo), "f"(hi));
    return (uint8_t)(s & 0xffu);
}

__device__ __forceinline__ uint16_t hw_e4m3x2(float lo, float hi) {
    unsigned short s;
    asm("{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; mov.b16 %0, t; }"
        : "=h"(s)
        : "f"(lo), "f"(hi));
    return s;
}

__device__ __forceinline__ uint8_t hw_e4m3_nonneg(float v) {
    return (uint8_t)(hw_e4m3x2(fmaxf(0.f, v), 0.f) & 0x7fu);
}

__device__ __forceinline__ float e2m1_value(uint32_t code) {
    const uint32_t m = code & 7u;
    float mag;
    if (m < 2u) {
        mag = m ? 0.5f : 0.f;
    } else {
        mag = ((m & 1u) ? 1.5f : 1.0f) * (float)(1u << ((m >> 1) - 1u));
    }
    return (code & 8u) ? -mag : mag;
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t v) {
    const int e = (v >> 3) & 0xf;
    const int m = v & 7;
    float val;
    if (e == 0) {
        val = (float)m * (1.f / 512.f);
    } else {
        const float p = __int_as_float((e - 7 + 127) << 23);
        val = (1.f + (float)m * 0.125f) * p;
    }
    return (v & 0x80u) ? -val : val;
}

__device__ __forceinline__ float ue8m0_prod_to_f32(uint8_t xs, uint8_t ws) {
    const int e = (int)xs + (int)ws - 254;
    if (e >= -126 && e <= 127) {
        return __int_as_float((e + 127) << 23);
    }
    return ldexpf(1.f, e);
}

__device__ __forceinline__ bf16 softcapped_swiglu_bf16(float g, float u, float gate_cap,
                                                        float up_cap) {
    const float gc = (gate_cap > 0.f) ? (gate_cap * tanhf(g / gate_cap)) : g;
    const float sig = 1.f / (1.f + expf(-g));
    const float uc = (up_cap > 0.f) ? (up_cap * tanhf(u / up_cap)) : u;
    return to_b(gc * sig * uc);
}

// ------------------------------------------------------------------ sm_121a block-scaled MMA

__device__ __forceinline__ void mma_m16n8k64_nvfp4(float *d, const uint32_t *a,
                                                     const uint32_t *b, uint32_t sfa,
                                                     uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb));
}

template <int BID>
__device__ __forceinline__ void mma_m16n8k32_mxfp8(float *d, const uint32_t *a,
                                                     const uint32_t *b, uint32_t sfa,
                                                     uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, 0}, %11, {%12, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb),
          "n"(BID));
}

// ------------------------------------------------------------------ reductions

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

__device__ __forceinline__ float block_max(float v, float *sh) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < nw) ? sh[lane] : 0.f;
        x = warp_max(x);
        if (lane == 0) sh[32] = x;
    }
    __syncthreads();
    float r = sh[32];
    __syncthreads();
    return r;
}

// ================================================================== 1. Quantizers

// Exact SGLang fouroversix_mae on a 16-element block.
__device__ __forceinline__ void quant_nvfp4_block16(const float v[16], float encoder_scale,
                                                    float decoder_scale, float outer_scale,
                                                    uint8_t out_q[8], uint8_t &out_s) {
    float bmax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));

    const uint8_t s6_u8 = hw_e4m3_nonneg(fminf(bmax * (encoder_scale * (1.f / 6.f)), 448.f));
    const uint8_t s4_u8 = hw_e4m3_nonneg(fminf(bmax * (encoder_scale * 0.25f), 448.f));
    const float s6 = e4m3_to_f32(s6_u8);
    const float s4 = e4m3_to_f32(s4_u8);

    const float denom6 = s6 * decoder_scale;
    const float denom4 = s4 * decoder_scale;
    const float inv6 = (denom6 > 0.f) ? fminf(__fdiv_rn(1.f, denom6), INK_FLT_MAX) : 0.f;
    const float inv4 = (denom4 > 0.f) ? fminf(__fdiv_rn(1.f, denom4), INK_FLT_MAX) : 0.f;

    uint8_t q6[8], q4[8];
    float err6 = 0.f, err4 = 0.f;
    const float rscale6 = s6 * outer_scale;
    const float rscale4 = s4 * outer_scale;

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float x0 = v[2 * i];
        const float x1 = v[2 * i + 1];
        const uint8_t b6 = hw_e2m1x2(x0 * inv6, x1 * inv6);
        const uint8_t b4 = hw_e2m1x2(x0 * inv4, x1 * inv4);
        q6[i] = b6;
        q4[i] = b4;
        err6 += fabsf(e2m1_value(b6 & 0xfu) * rscale6 - x0);
        err6 += fabsf(e2m1_value(b6 >> 4) * rscale6 - x1);
        err4 += fabsf(e2m1_value(b4 & 0xfu) * rscale4 - x0);
        err4 += fabsf(e2m1_value(b4 >> 4) * rscale4 - x1);
    }

    const bool choose4 = (err4 < err6);
    out_s = choose4 ? s4_u8 : s6_u8;
#pragma unroll
    for (int i = 0; i < 8; ++i) out_q[i] = choose4 ? q4[i] : q6[i];
}

// Exact SGLang _mxfp8_block on a 32-element block.
__device__ __forceinline__ void quant_mxfp8_block32(const float v[32], uint8_t out_q[32],
                                                    uint8_t &out_s) {
    float bmax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) bmax = fmaxf(bmax, fabsf(v[i]));

    const float raw_scale = bmax * (1.f / 448.f);
    const float min_thresh = __int_as_float(0x00400000);  // 2^-127
    uint8_t exp_u8 = 0;
    float scale = min_thresh;
    if (raw_scale > min_thresh) {
        int exp = ((__float_as_int(raw_scale) + 0x007FFFFF) & 0x7F800000) >> 23;
        if (exp > 254) exp = 254;
        exp_u8 = (uint8_t)exp;
        scale = __int_as_float(exp << 23);
    }
    out_s = exp_u8;
    const float inv_scale = 1.f / scale;

    uint16_t *dst16 = reinterpret_cast<uint16_t *>(out_q);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float v0 = fminf(fmaxf(v[2 * i] * inv_scale, -448.f), 448.f);
        const float v1 = fminf(fmaxf(v[2 * i + 1] * inv_scale, -448.f), 448.f);
        dst16[i] = hw_e4m3x2(v0, v1);
    }
}

__global__ __launch_bounds__(256) void k_quant_nvfp4(const bf16 *__restrict__ x,
                                                     uint8_t *__restrict__ x_q,
                                                     uint8_t *__restrict__ x_s,
                                                     float *__restrict__ x_amax, int R, int K) {
    pdl_trigger();
    pdl_wait_launder(x, x_q, x_s, x_amax);
    __shared__ float sh_red[33];

    const int r = blockIdx.x;
    if (r >= R) return;
    const int tid = threadIdx.x;
    const bf16 *xr = x + (size_t)r * K;
    uint8_t *qr = x_q + (size_t)r * (K / 2);
    uint8_t *sr = x_s + (size_t)r * (K / 16);

    float amax = 0.f;
    for (int c = tid * 8; c < K; c += blockDim.x * 8) {
        const uint4 v = *reinterpret_cast<const uint4 *>(xr + c);
        const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(b2[i]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    amax = block_max(amax, sh_red);

    if (tid == 0) x_amax[r] = amax;

    const int nblk = K / 16;
    if (amax == 0.f) {
        for (int b = tid; b < nblk; b += blockDim.x) {
            *reinterpret_cast<uint2 *>(qr + b * 8) = make_uint2(0u, 0u);
            sr[b] = 0;
        }
        return;
    }

    const float encoder_scale = fminf(__fdiv_rn(1536.f, amax), INK_FLT_MAX);
    const float decoder_scale = __fdiv_rn(1.f, encoder_scale);
    const float outer_scale = amax * (1.f / 1536.f);

    for (int b = tid; b < nblk; b += blockDim.x) {
        const bf16 *xb = xr + b * 16;
        const uint4 v0 = *reinterpret_cast<const uint4 *>(xb);
        const uint4 v1 = *reinterpret_cast<const uint4 *>(xb + 8);
        float vals[16];
        const __nv_bfloat162 *p0 = reinterpret_cast<const __nv_bfloat162 *>(&v0);
        const __nv_bfloat162 *p1 = reinterpret_cast<const __nv_bfloat162 *>(&v1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f0 = __bfloat1622float2(p0[i]);
            const float2 f1 = __bfloat1622float2(p1[i]);
            vals[2 * i] = f0.x;
            vals[2 * i + 1] = f0.y;
            vals[8 + 2 * i] = f1.x;
            vals[8 + 2 * i + 1] = f1.y;
        }
        alignas(8) uint8_t q8[8];
        uint8_t s8;
        quant_nvfp4_block16(vals, encoder_scale, decoder_scale, outer_scale, q8, s8);
        *reinterpret_cast<uint2 *>(qr + b * 8) = *reinterpret_cast<const uint2 *>(q8);
        sr[b] = s8;
    }
}

__global__ __launch_bounds__(256) void k_quant_mxfp8(const bf16 *__restrict__ x,
                                                     uint8_t *__restrict__ x_q,
                                                     uint8_t *__restrict__ x_s, int R, int K) {
    pdl_trigger();
    pdl_wait_launder(x, x_q, x_s);

    const int r = blockIdx.x;
    if (r >= R) return;
    const int tid = threadIdx.x;
    const bf16 *xr = x + (size_t)r * K;
    uint8_t *qr = x_q + (size_t)r * K;
    uint8_t *sr = x_s + (size_t)r * (K / 32);

    const int nblk = K / 32;
    for (int b = tid; b < nblk; b += blockDim.x) {
        const bf16 *xb = xr + b * 32;
        float vals[32];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 v = *reinterpret_cast<const uint4 *>(xb + c * 8);
            const __nv_bfloat162 *p = reinterpret_cast<const __nv_bfloat162 *>(&v);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(p[i]);
                vals[c * 8 + 2 * i] = f.x;
                vals[c * 8 + 2 * i + 1] = f.y;
            }
        }
        alignas(16) uint8_t q32[32];
        uint8_t s8;
        quant_mxfp8_block32(vals, q32, s8);
        *reinterpret_cast<uint4 *>(qr + b * 32) = *reinterpret_cast<const uint4 *>(q32);
        *reinterpret_cast<uint4 *>(qr + b * 32 + 16) = *reinterpret_cast<const uint4 *>(q32 + 16);
        sr[b] = s8;
    }
}

// Fused interleaved Softcapped SwiGLU + NVFP4 quantization.
// Uses shared memory `s_act[I]` when `use_smem` is true to evaluate tanh/exp once.
template <typename InT>
__global__ __launch_bounds__(256) void k_swiglu_quant_nvfp4(
    const InT *__restrict__ w13_out, uint8_t *__restrict__ mid_q, uint8_t *__restrict__ mid_s,
    float *__restrict__ mid_amax, int R, int I, float gate_cap, float up_cap, int use_smem) {
    pdl_trigger();
    pdl_wait_launder(w13_out, mid_q, mid_s, mid_amax);
    extern __shared__ bf16 s_act[];
    __shared__ float sh_red[33];

    const int r = blockIdx.x;
    if (r >= R) return;
    const int tid = threadIdx.x;
    const InT *in_r = w13_out + (size_t)r * (2 * I);
    uint8_t *qr = mid_q + (size_t)r * (I / 2);
    uint8_t *sr = mid_s + (size_t)r * (I / 16);

    float amax = 0.f;
    for (int j = tid; j < I; j += blockDim.x) {
        float g, u;
        if constexpr (sizeof(InT) == 2) {
            const __nv_bfloat162 gu = *reinterpret_cast<const __nv_bfloat162 *>(in_r + 2 * j);
            const float2 f = __bfloat1622float2(gu);
            g = f.x;
            u = f.y;
        } else {
            const float2 gu = *reinterpret_cast<const float2 *>(in_r + 2 * j);
            g = gu.x;
            u = gu.y;
        }
        const bf16 act_b = softcapped_swiglu_bf16(g, u, gate_cap, up_cap);
        if (use_smem) s_act[j] = act_b;
        amax = fmaxf(amax, fabsf(to_f(act_b)));
    }
    amax = block_max(amax, sh_red);
    if (tid == 0) mid_amax[r] = amax;

    const int nblk = I / 16;
    if (amax == 0.f) {
        for (int b = tid; b < nblk; b += blockDim.x) {
            *reinterpret_cast<uint2 *>(qr + b * 8) = make_uint2(0u, 0u);
            sr[b] = 0;
        }
        return;
    }

    const float encoder_scale = fminf(__fdiv_rn(1536.f, amax), INK_FLT_MAX);
    const float decoder_scale = __fdiv_rn(1.f, encoder_scale);
    const float outer_scale = amax * (1.f / 1536.f);

    if (use_smem) __syncthreads();

    for (int b = tid; b < nblk; b += blockDim.x) {
        float vals[16];
        if (use_smem) {
            const bf16 *sb = s_act + b * 16;
            const uint4 v0 = *reinterpret_cast<const uint4 *>(sb);
            const uint4 v1 = *reinterpret_cast<const uint4 *>(sb + 8);
            const __nv_bfloat162 *p0 = reinterpret_cast<const __nv_bfloat162 *>(&v0);
            const __nv_bfloat162 *p1 = reinterpret_cast<const __nv_bfloat162 *>(&v1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f0 = __bfloat1622float2(p0[i]);
                const float2 f1 = __bfloat1622float2(p1[i]);
                vals[2 * i] = f0.x;
                vals[2 * i + 1] = f0.y;
                vals[8 + 2 * i] = f1.x;
                vals[8 + 2 * i + 1] = f1.y;
            }
        } else {
            for (int i = 0; i < 16; ++i) {
                const int j = b * 16 + i;
                float g, u;
                if constexpr (sizeof(InT) == 2) {
                    const __nv_bfloat162 gu = *reinterpret_cast<const __nv_bfloat162 *>(in_r + 2 * j);
                    const float2 f = __bfloat1622float2(gu);
                    g = f.x;
                    u = f.y;
                } else {
                    const float2 gu = *reinterpret_cast<const float2 *>(in_r + 2 * j);
                    g = gu.x;
                    u = gu.y;
                }
                vals[i] = to_f(softcapped_swiglu_bf16(g, u, gate_cap, up_cap));
            }
        }
        alignas(8) uint8_t q8[8];
        uint8_t s8;
        quant_nvfp4_block16(vals, encoder_scale, decoder_scale, outer_scale, q8, s8);
        *reinterpret_cast<uint2 *>(qr + b * 8) = *reinterpret_cast<const uint2 *>(q8);
        sr[b] = s8;
    }
}

template <typename InT>
__global__ __launch_bounds__(256) void k_swiglu_quant_mxfp8(
    const InT *__restrict__ w13_out, uint8_t *__restrict__ mid_q, uint8_t *__restrict__ mid_s,
    int R, int I, float gate_cap, float up_cap) {
    pdl_trigger();
    pdl_wait_launder(w13_out, mid_q, mid_s);

    const int r = blockIdx.x;
    if (r >= R) return;
    const int tid = threadIdx.x;
    const InT *in_r = w13_out + (size_t)r * (2 * I);
    uint8_t *qr = mid_q + (size_t)r * I;
    uint8_t *sr = mid_s + (size_t)r * (I / 32);

    const int nblk = I / 32;
    for (int b = tid; b < nblk; b += blockDim.x) {
        float vals[32];
        const int j0 = b * 32;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            float g, u;
            if constexpr (sizeof(InT) == 2) {
                const __nv_bfloat162 gu =
                    *reinterpret_cast<const __nv_bfloat162 *>(in_r + 2 * (j0 + i));
                const float2 f = __bfloat1622float2(gu);
                g = f.x;
                u = f.y;
            } else {
                const float2 gu = *reinterpret_cast<const float2 *>(in_r + 2 * (j0 + i));
                g = gu.x;
                u = gu.y;
            }
            vals[i] = to_f(softcapped_swiglu_bf16(g, u, gate_cap, up_cap));
        }
        alignas(16) uint8_t q32[32];
        uint8_t s8;
        quant_mxfp8_block32(vals, q32, s8);
        *reinterpret_cast<uint4 *>(qr + b * 32) = *reinterpret_cast<const uint4 *>(q32);
        *reinterpret_cast<uint4 *>(qr + b * 32 + 16) = *reinterpret_cast<const uint4 *>(q32 + 16);
        sr[b] = s8;
    }
}

__global__ __launch_bounds__(256) void k_swiglu_interleaved_bf16(
    const bf16 *__restrict__ w13_out, bf16 *__restrict__ out, int R, int I, float gate_cap,
    float up_cap) {
    pdl_trigger();
    pdl_wait_launder(w13_out, out);

    const int r = blockIdx.x;
    const int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= R || j >= I) return;
    const __nv_bfloat162 gu =
        *reinterpret_cast<const __nv_bfloat162 *>(w13_out + (size_t)r * (2 * I) + 2 * j);
    const float2 f = __bfloat1622float2(gu);
    out[(size_t)r * I + j] = softcapped_swiglu_bf16(f.x, f.y, gate_cap, up_cap);
}

extern "C" int ty_inkling_quant_nvfp4(const void *x, void *x_q, void *x_s, float *x_amax, int R,
                                      int K, void *stream) {
    if (R <= 0) return 0;
    if (K <= 0 || (K % 16) != 0) return -1;
    TY_CHECK(launch_pdl(k_quant_nvfp4, dim3((unsigned)R), dim3(256), 0, (cudaStream_t)stream,
                        (const bf16 *)x, (uint8_t *)x_q, (uint8_t *)x_s, x_amax, R, K));
    return 0;
}

extern "C" int ty_inkling_quant_mxfp8(const void *x, void *x_q, void *x_s, int R, int K,
                                      void *stream) {
    if (R <= 0) return 0;
    if (K <= 0 || (K % 32) != 0) return -1;
    TY_CHECK(launch_pdl(k_quant_mxfp8, dim3((unsigned)R), dim3(256), 0, (cudaStream_t)stream,
                        (const bf16 *)x, (uint8_t *)x_q, (uint8_t *)x_s, R, K));
    return 0;
}

extern "C" int ty_inkling_swiglu_quant_nvfp4(const void *w13_out, void *mid_q, void *mid_s,
                                             float *mid_amax, int R, int I, float gate_cap,
                                             float up_cap, int in_is_f32, void *stream) {
    if (R <= 0) return 0;
    if (I <= 0 || (I % 16) != 0) return -1;
    const int use_smem = (I <= 16384) ? 1 : 0;
    const size_t smem = use_smem ? (size_t)I * sizeof(bf16) : 0;
    if (in_is_f32) {
        TY_CHECK(launch_pdl(k_swiglu_quant_nvfp4<float>, dim3((unsigned)R), dim3(256), smem,
                            (cudaStream_t)stream, (const float *)w13_out, (uint8_t *)mid_q,
                            (uint8_t *)mid_s, mid_amax, R, I, gate_cap, up_cap, use_smem));
    } else {
        TY_CHECK(launch_pdl(k_swiglu_quant_nvfp4<bf16>, dim3((unsigned)R), dim3(256), smem,
                            (cudaStream_t)stream, (const bf16 *)w13_out, (uint8_t *)mid_q,
                            (uint8_t *)mid_s, mid_amax, R, I, gate_cap, up_cap, use_smem));
    }
    return 0;
}

extern "C" int ty_inkling_swiglu_quant_mxfp8(const void *w13_out, void *mid_q, void *mid_s, int R,
                                             int I, float gate_cap, float up_cap, int in_is_f32,
                                             void *stream) {
    if (R <= 0) return 0;
    if (I <= 0 || (I % 32) != 0) return -1;
    if (in_is_f32) {
        TY_CHECK(launch_pdl(k_swiglu_quant_mxfp8<float>, dim3((unsigned)R), dim3(256), 0,
                            (cudaStream_t)stream, (const float *)w13_out, (uint8_t *)mid_q,
                            (uint8_t *)mid_s, R, I, gate_cap, up_cap));
    } else {
        TY_CHECK(launch_pdl(k_swiglu_quant_mxfp8<bf16>, dim3((unsigned)R), dim3(256), 0,
                            (cudaStream_t)stream, (const bf16 *)w13_out, (uint8_t *)mid_q,
                            (uint8_t *)mid_s, R, I, gate_cap, up_cap));
    }
    return 0;
}

extern "C" int ty_inkling_swiglu_interleaved_bf16(const void *w13_out, void *out, int R, int I,
                                                  float gate_cap, float up_cap, void *stream) {
    if (R <= 0) return 0;
    if (I <= 0) return -1;
    dim3 g((unsigned)R, (unsigned)((I + 255) / 256));
    TY_CHECK(launch_pdl(k_swiglu_interleaved_bf16, g, dim3(256), 0, (cudaStream_t)stream,
                        (const bf16 *)w13_out, (bf16 *)out, R, I, gate_cap, up_cap));
    return 0;
}

/* Format-named host forwarders (issue #122): every argument is passed through
   unchanged, stream last.  The old ty_inkling_* symbols above stay exported. */
extern "C" int ty_nvfp4_quant(const void *x, void *x_q, void *x_s, float *x_amax, int R, int K,
                              void *stream) {
    return ty_inkling_quant_nvfp4(x, x_q, x_s, x_amax, R, K, stream);
}

extern "C" int ty_mxfp8_quant(const void *x, void *x_q, void *x_s, int R, int K, void *stream) {
    return ty_inkling_quant_mxfp8(x, x_q, x_s, R, K, stream);
}

extern "C" int ty_nvfp4_swiglu_quant(const void *w13_out, void *mid_q, void *mid_s,
                                     float *mid_amax, int R, int I, float gate_cap, float up_cap,
                                     int in_is_f32, void *stream) {
    return ty_inkling_swiglu_quant_nvfp4(w13_out, mid_q, mid_s, mid_amax, R, I, gate_cap, up_cap,
                                         in_is_f32, stream);
}

extern "C" int ty_mxfp8_swiglu_quant(const void *w13_out, void *mid_q, void *mid_s, int R, int I,
                                     float gate_cap, float up_cap, int in_is_f32, void *stream) {
    return ty_inkling_swiglu_quant_mxfp8(w13_out, mid_q, mid_s, R, I, gate_cap, up_cap, in_is_f32,
                                         stream);
}

extern "C" int ty_bf16_swiglu_interleaved(const void *w13_out, void *out, int R, int I,
                                          float gate_cap, float up_cap, void *stream) {
    return ty_inkling_swiglu_interleaved_bf16(w13_out, out, R, I, gate_cap, up_cap, stream);
}

// ================================================================== 2. Decode GEMVs

#define INK_MD_WARPS 8
#define INK_MD_NPW 2

__device__ __forceinline__ float dot8_nvfp4_u32(uint32_t x, uint32_t w) {
    uint32_t xh0, xh1, xh2, xh3;
    uint32_t wh0, wh1, wh2, wh3;
    asm("{ .reg .b8 x0, x1, x2, x3;\n"
        "  mov.b32 {x0, x1, x2, x3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, x0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, x1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, x2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, x3; }\n"
        : "=r"(xh0), "=r"(xh1), "=r"(xh2), "=r"(xh3)
        : "r"(x));
    asm("{ .reg .b8 w0, w1, w2, w3;\n"
        "  mov.b32 {w0, w1, w2, w3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, w0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, w1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, w2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, w3; }\n"
        : "=r"(wh0), "=r"(wh1), "=r"(wh2), "=r"(wh3)
        : "r"(w));
    const __half2 p0 = __hmul2(*reinterpret_cast<const __half2 *>(&xh0),
                               *reinterpret_cast<const __half2 *>(&wh0));
    const __half2 p1 = __hmul2(*reinterpret_cast<const __half2 *>(&xh1),
                               *reinterpret_cast<const __half2 *>(&wh1));
    const __half2 p2 = __hmul2(*reinterpret_cast<const __half2 *>(&xh2),
                               *reinterpret_cast<const __half2 *>(&wh2));
    const __half2 p3 = __hmul2(*reinterpret_cast<const __half2 *>(&xh3),
                               *reinterpret_cast<const __half2 *>(&wh3));
    const __half2 s01 = __hadd2(p0, p1);
    const __half2 s23 = __hadd2(p2, p3);
    const float2 f = __half22float2(__hadd2(s01, s23));
    return f.x + f.y;
}

__device__ __forceinline__ float dot16_nvfp4(uint2 xq, uint2 wq) {
    return dot8_nvfp4_u32(xq.x, wq.x) + dot8_nvfp4_u32(xq.y, wq.y);
}

__device__ __forceinline__ float dot16_mxfp8(uint4 xq, uint4 wq) {
    const __nv_fp8x2_storage_t *xp = reinterpret_cast<const __nv_fp8x2_storage_t *>(&xq);
    const __nv_fp8x2_storage_t *wp = reinterpret_cast<const __nv_fp8x2_storage_t *>(&wq);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const __half2_raw xh = __nv_cvt_fp8x2_to_halfraw2(xp[i], __NV_E4M3);
        const __half2_raw wh = __nv_cvt_fp8x2_to_halfraw2(wp[i], __NV_E4M3);
        const float2 fx = __half22float2(*reinterpret_cast<const __half2 *>(&xh));
        const float2 fw = __half22float2(*reinterpret_cast<const __half2 *>(&wh));
        s = fmaf(fx.x, fw.x, s);
        s = fmaf(fx.y, fw.y, s);
    }
    return s;
}

__global__ __launch_bounds__(256) void k_moed_w13_nvfp4(
    const uint8_t *__restrict__ x_q, const uint8_t *__restrict__ x_s,
    const float *__restrict__ x_amax, const uint8_t *__restrict__ w_q,
    const uint8_t *__restrict__ w_s, const float *__restrict__ w_amax,
    const float *__restrict__ w_denom, const int *__restrict__ router_idx, bf16 *__restrict__ out,
    int E, int top_k, int H, int I, float gate_cap, float up_cap) {
    pdl_trigger();
    pdl_wait_launder(x_q, x_s, x_amax, w_q, w_s, w_amax, w_denom, router_idx, out);

    const int pair = blockIdx.x;
    const int t = pair / top_k;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.y * INK_MD_WARPS + warp) * INK_MD_NPW;
    if (n0 >= I) return;

    const int e = router_idx[pair];
    if (e < 0 || e >= E) {
        if (lane == 0) {
#pragma unroll
            for (int q = 0; q < INK_MD_NPW; ++q) {
                if (n0 + q < I) out[(size_t)pair * I + n0 + q] = to_b(0.f);
            }
        }
        return;
    }

    const int H2 = H >> 1;
    const int H16 = H >> 4;
    const uint8_t *xr_q = x_q + (size_t)t * H2;
    const uint8_t *xr_s = x_s + (size_t)t * H16;
    const uint8_t *we_q = w_q + (size_t)e * (2 * I) * H2;
    const uint8_t *we_s = w_s + (size_t)e * (2 * I) * H16;

    float g[INK_MD_NPW], u[INK_MD_NPW];
#pragma unroll
    for (int q = 0; q < INK_MD_NPW; ++q) g[q] = u[q] = 0.f;

    for (int c = lane * 16; c < H; c += 512) {
        const uint2 xq = *reinterpret_cast<const uint2 *>(xr_q + (c >> 1));
        const float xs = e4m3_to_f32(xr_s[c >> 4]);
#pragma unroll
        for (int q = 0; q < INK_MD_NPW; ++q) {
            const int n = n0 + q;
            if (n < I) {
                const size_t gr = (size_t)(2 * n);
                const size_t ur = gr + 1;
                const uint2 wqg = __ldcs(reinterpret_cast<const uint2 *>(we_q + gr * H2 + (c >> 1)));
                const uint2 wqu = __ldcs(reinterpret_cast<const uint2 *>(we_q + ur * H2 + (c >> 1)));
                const float wsg = e4m3_to_f32(__ldcs(&we_s[gr * H16 + (c >> 4)]));
                const float wsu = e4m3_to_f32(__ldcs(&we_s[ur * H16 + (c >> 4)]));
                g[q] = fmaf(xs * wsg, dot16_nvfp4(xq, wqg), g[q]);
                u[q] = fmaf(xs * wsu, dot16_nvfp4(xq, wqu), u[q]);
            }
        }
    }

    const float outer =
        (x_amax[t] * (1.f / 1536.f)) * (w_amax[e] / (w_denom ? w_denom[0] : 1.f));
#pragma unroll
    for (int q = 0; q < INK_MD_NPW; ++q) {
        const float gs = warp_sum(g[q]);
        const float us = warp_sum(u[q]);
        if (lane == q && n0 + q < I) {
            const float gf = to_f(to_b(gs * outer));
            const float uf = to_f(to_b(us * outer));
            out[(size_t)pair * I + n0 + q] = softcapped_swiglu_bf16(gf, uf, gate_cap, up_cap);
        }
    }
}

template <int KK>
__global__ __launch_bounds__(256) void k_moed_w2_nvfp4(
    const uint8_t *__restrict__ mid_q, const uint8_t *__restrict__ mid_s,
    const float *__restrict__ mid_amax, const uint8_t *__restrict__ w_q,
    const uint8_t *__restrict__ w_s, const float *__restrict__ w_amax,
    const float *__restrict__ w_denom, const int *__restrict__ router_idx,
    const float *__restrict__ router_w, bf16 *__restrict__ out, int E, int top_k, int H, int I) {
    pdl_trigger();
    pdl_wait_launder(mid_q, mid_s, mid_amax, w_q, w_s, w_amax, w_denom, router_idx, router_w, out);

    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.y * INK_MD_WARPS + warp;
    if (n >= H) return;

    const int Kact = (KK > 0) ? KK : top_k;
    const int I2 = I >> 1;
    const int I16 = I >> 4;
    const float wd = w_denom ? w_denom[0] : 1.f;

    float sum = 0.f;
    // Process in chunks of up to 8 slots at a time to bound register pressure for large top_k
    for (int j0 = 0; j0 < Kact; j0 += 8) {
        const int rem = (KK > 0) ? KK : min(8, Kact - j0);
        float d[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) d[j] = 0.f;

        for (int c = lane * 16; c < I; c += 512) {
            for (int j = 0; j < rem; ++j) {
                const int pair = t * top_k + j0 + j;
                const int e = router_idx[pair];
                if (e < 0 || e >= E) continue;
                const uint2 mq =
                    *reinterpret_cast<const uint2 *>(mid_q + (size_t)pair * I2 + (c >> 1));
                const float ms = e4m3_to_f32(mid_s[(size_t)pair * I16 + (c >> 4)]);
                const uint2 wq = __ldcs(
                    reinterpret_cast<const uint2 *>(w_q + ((size_t)e * H + n) * I2 + (c >> 1)));
                const float ws = e4m3_to_f32(__ldcs(&w_s[((size_t)e * H + n) * I16 + (c >> 4)]));
                d[j] = fmaf(ms * ws, dot16_nvfp4(mq, wq), d[j]);
            }
        }
        for (int j = 0; j < rem; ++j) {
            const float ds = warp_sum(d[j]);
            if (lane == 0) {
                const int pair = t * top_k + j0 + j;
                const int e = router_idx[pair];
                if (e >= 0 && e < E) {
                    const float outer = (mid_amax[pair] * (1.f / 1536.f)) * (w_amax[e] / wd);
                    const bf16 eo = to_b(ds * outer);
                    sum = fmaf(router_w[pair], to_f(eo), sum);
                }
            }
        }
        if constexpr (KK > 0) break;
    }

    if (lane == 0) out[(size_t)t * H + n] = to_b(sum);
}

__global__ __launch_bounds__(256) void k_moed_w13_mxfp8(
    const uint8_t *__restrict__ x_q, const uint8_t *__restrict__ x_s,
    const uint8_t *__restrict__ w_q, const uint8_t *__restrict__ w_s,
    const int *__restrict__ router_idx, bf16 *__restrict__ out, int E, int top_k, int H, int I,
    float gate_cap, float up_cap) {
    pdl_trigger();
    pdl_wait_launder(x_q, x_s, w_q, w_s, router_idx, out);

    const int pair = blockIdx.x;
    const int t = pair / top_k;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.y * INK_MD_WARPS + warp) * INK_MD_NPW;
    if (n0 >= I) return;

    const int e = router_idx[pair];
    if (e < 0 || e >= E) {
        if (lane == 0) {
#pragma unroll
            for (int q = 0; q < INK_MD_NPW; ++q) {
                if (n0 + q < I) out[(size_t)pair * I + n0 + q] = to_b(0.f);
            }
        }
        return;
    }

    const int H32 = H >> 5;
    const uint8_t *xr_q = x_q + (size_t)t * H;
    const uint8_t *xr_s = x_s + (size_t)t * H32;
    const uint8_t *we_q = w_q + (size_t)e * (2 * I) * H;
    const uint8_t *we_s = w_s + (size_t)e * (2 * I) * H32;

    float g[INK_MD_NPW], u[INK_MD_NPW];
#pragma unroll
    for (int q = 0; q < INK_MD_NPW; ++q) g[q] = u[q] = 0.f;

    for (int c = lane * 16; c < H; c += 512) {
        const uint4 xq = *reinterpret_cast<const uint4 *>(xr_q + c);
        const uint8_t xs = xr_s[c >> 5];
#pragma unroll
        for (int q = 0; q < INK_MD_NPW; ++q) {
            const int n = n0 + q;
            if (n < I) {
                const size_t gr = (size_t)(2 * n);
                const size_t ur = gr + 1;
                const uint4 wqg = __ldcs(reinterpret_cast<const uint4 *>(we_q + gr * H + c));
                const uint4 wqu = __ldcs(reinterpret_cast<const uint4 *>(we_q + ur * H + c));
                const uint8_t wsg = __ldcs(&we_s[gr * H32 + (c >> 5)]);
                const uint8_t wsu = __ldcs(&we_s[ur * H32 + (c >> 5)]);
                g[q] = fmaf(ue8m0_prod_to_f32(xs, wsg), dot16_mxfp8(xq, wqg), g[q]);
                u[q] = fmaf(ue8m0_prod_to_f32(xs, wsu), dot16_mxfp8(xq, wqu), u[q]);
            }
        }
    }

#pragma unroll
    for (int q = 0; q < INK_MD_NPW; ++q) {
        const float gs = warp_sum(g[q]);
        const float us = warp_sum(u[q]);
        if (lane == q && n0 + q < I) {
            const float gf = to_f(to_b(gs));
            const float uf = to_f(to_b(us));
            out[(size_t)pair * I + n0 + q] = softcapped_swiglu_bf16(gf, uf, gate_cap, up_cap);
        }
    }
}

template <int KK>
__global__ __launch_bounds__(256) void k_moed_w2_mxfp8(
    const uint8_t *__restrict__ mid_q, const uint8_t *__restrict__ mid_s,
    const uint8_t *__restrict__ w_q, const uint8_t *__restrict__ w_s,
    const int *__restrict__ router_idx, const float *__restrict__ router_w, bf16 *__restrict__ out,
    int E, int top_k, int H, int I) {
    pdl_trigger();
    pdl_wait_launder(mid_q, mid_s, w_q, w_s, router_idx, router_w, out);

    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.y * INK_MD_WARPS + warp;
    if (n >= H) return;

    const int Kact = (KK > 0) ? KK : top_k;
    const int I32 = I >> 5;

    float sum = 0.f;
    for (int j0 = 0; j0 < Kact; j0 += 8) {
        const int rem = (KK > 0) ? KK : min(8, Kact - j0);
        float d[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) d[j] = 0.f;

        for (int c = lane * 16; c < I; c += 512) {
            for (int j = 0; j < rem; ++j) {
                const int pair = t * top_k + j0 + j;
                const int e = router_idx[pair];
                if (e < 0 || e >= E) continue;
                const uint4 mq = *reinterpret_cast<const uint4 *>(mid_q + (size_t)pair * I + c);
                const uint8_t ms = mid_s[(size_t)pair * I32 + (c >> 5)];
                const uint4 wq =
                    __ldcs(reinterpret_cast<const uint4 *>(w_q + ((size_t)e * H + n) * I + c));
                const uint8_t ws = __ldcs(&w_s[((size_t)e * H + n) * I32 + (c >> 5)]);
                d[j] = fmaf(ue8m0_prod_to_f32(ms, ws), dot16_mxfp8(mq, wq), d[j]);
            }
        }
        for (int j = 0; j < rem; ++j) {
            const float ds = warp_sum(d[j]);
            if (lane == 0) {
                const int pair = t * top_k + j0 + j;
                const int e = router_idx[pair];
                if (e >= 0 && e < E) {
                    const bf16 eo = to_b(ds);
                    sum = fmaf(router_w[pair], to_f(eo), sum);
                }
            }
        }
        if constexpr (KK > 0) break;
    }

    if (lane == 0) out[(size_t)t * H + n] = to_b(sum);
}

extern "C" int ty_inkling_moed_w13_nvfp4(const void *x_q, const void *x_s, const float *x_amax,
                                         const void *w_q, const void *w_s, const float *w_amax,
                                         const float *w_denom, const int *router_idx, void *out,
                                         int T, int E, int top_k, int H, int I, float gate_cap,
                                         float up_cap, void *stream) {
    if (T <= 0) return 0;
    if (E <= 0 || top_k <= 0 || H <= 0 || I <= 0 || (H % 16) != 0) return -1;
    dim3 g((unsigned)(T * top_k),
           (unsigned)((I + INK_MD_WARPS * INK_MD_NPW - 1) / (INK_MD_WARPS * INK_MD_NPW)));
    TY_CHECK(launch_pdl(k_moed_w13_nvfp4, g, dim3(256), 0, (cudaStream_t)stream,
                        (const uint8_t *)x_q, (const uint8_t *)x_s, x_amax, (const uint8_t *)w_q,
                        (const uint8_t *)w_s, w_amax, w_denom, router_idx, (bf16 *)out, E, top_k, H,
                        I, gate_cap, up_cap));
    return 0;
}

extern "C" int ty_inkling_moed_w2_nvfp4(const void *mid_q, const void *mid_s, const float *mid_amax,
                                        const void *w_q, const void *w_s, const float *w_amax,
                                        const float *w_denom, const int *router_idx,
                                        const float *router_w, void *out, int T, int E, int top_k,
                                        int H, int I, void *stream) {
    if (T <= 0) return 0;
    if (E <= 0 || top_k <= 0 || H <= 0 || I <= 0 || (I % 16) != 0) return -1;
    dim3 g((unsigned)T, (unsigned)((H + INK_MD_WARPS - 1) / INK_MD_WARPS));
    cudaStream_t st = (cudaStream_t)stream;
    if (top_k == 8) {
        TY_CHECK(launch_pdl(k_moed_w2_nvfp4<8>, g, dim3(256), 0, st, (const uint8_t *)mid_q,
                            (const uint8_t *)mid_s, mid_amax, (const uint8_t *)w_q,
                            (const uint8_t *)w_s, w_amax, w_denom, router_idx, router_w, (bf16 *)out,
                            E, top_k, H, I));
    } else if (top_k == 4) {
        TY_CHECK(launch_pdl(k_moed_w2_nvfp4<4>, g, dim3(256), 0, st, (const uint8_t *)mid_q,
                            (const uint8_t *)mid_s, mid_amax, (const uint8_t *)w_q,
                            (const uint8_t *)w_s, w_amax, w_denom, router_idx, router_w, (bf16 *)out,
                            E, top_k, H, I));
    } else if (top_k == 2) {
        TY_CHECK(launch_pdl(k_moed_w2_nvfp4<2>, g, dim3(256), 0, st, (const uint8_t *)mid_q,
                            (const uint8_t *)mid_s, mid_amax, (const uint8_t *)w_q,
                            (const uint8_t *)w_s, w_amax, w_denom, router_idx, router_w, (bf16 *)out,
                            E, top_k, H, I));
    } else {
        TY_CHECK(launch_pdl(k_moed_w2_nvfp4<0>, g, dim3(256), 0, st, (const uint8_t *)mid_q,
                            (const uint8_t *)mid_s, mid_amax, (const uint8_t *)w_q,
                            (const uint8_t *)w_s, w_amax, w_denom, router_idx, router_w, (bf16 *)out,
                            E, top_k, H, I));
    }
    return 0;
}

extern "C" int ty_inkling_moed_w13_mxfp8(const void *x_q, const void *x_s, const void *w_q,
                                        const void *w_s, const int *router_idx, void *out, int T,
                                        int E, int top_k, int H, int I, float gate_cap,
                                        float up_cap, void *stream) {
    if (T <= 0) return 0;
    if (E <= 0 || top_k <= 0 || H <= 0 || I <= 0 || (H % 32) != 0) return -1;
    dim3 g((unsigned)(T * top_k),
           (unsigned)((I + INK_MD_WARPS * INK_MD_NPW - 1) / (INK_MD_WARPS * INK_MD_NPW)));
    TY_CHECK(launch_pdl(k_moed_w13_mxfp8, g, dim3(256), 0, (cudaStream_t)stream,
                        (const uint8_t *)x_q, (const uint8_t *)x_s, (const uint8_t *)w_q,
                        (const uint8_t *)w_s, router_idx, (bf16 *)out, E, top_k, H, I, gate_cap,
                        up_cap));
    return 0;
}

extern "C" int ty_inkling_moed_w2_mxfp8(const void *mid_q, const void *mid_s, const void *w_q,
                                       const void *w_s, const int *router_idx,
                                       const float *router_w, void *out, int T, int E, int top_k,
                                       int H, int I, void *stream) {
    if (T <= 0) return 0;
    if (E <= 0 || top_k <= 0 || H <= 0 || I <= 0 || (I % 32) != 0) return -1;
    dim3 g((unsigned)T, (unsigned)((H + INK_MD_WARPS - 1) / INK_MD_WARPS));
    cudaStream_t st = (cudaStream_t)stream;
    if (top_k == 8) {
        TY_CHECK(launch_pdl(k_moed_w2_mxfp8<8>, g, dim3(256), 0, st, (const uint8_t *)mid_q,
                            (const uint8_t *)mid_s, (const uint8_t *)w_q, (const uint8_t *)w_s,
                            router_idx, router_w, (bf16 *)out, E, top_k, H, I));
    } else if (top_k == 4) {
        TY_CHECK(launch_pdl(k_moed_w2_mxfp8<4>, g, dim3(256), 0, st, (const uint8_t *)mid_q,
                            (const uint8_t *)mid_s, (const uint8_t *)w_q, (const uint8_t *)w_s,
                            router_idx, router_w, (bf16 *)out, E, top_k, H, I));
    } else if (top_k == 2) {
        TY_CHECK(launch_pdl(k_moed_w2_mxfp8<2>, g, dim3(256), 0, st, (const uint8_t *)mid_q,
                            (const uint8_t *)mid_s, (const uint8_t *)w_q, (const uint8_t *)w_s,
                            router_idx, router_w, (bf16 *)out, E, top_k, H, I));
    } else {
        TY_CHECK(launch_pdl(k_moed_w2_mxfp8<0>, g, dim3(256), 0, st, (const uint8_t *)mid_q,
                            (const uint8_t *)mid_s, (const uint8_t *)w_q, (const uint8_t *)w_s,
                            router_idx, router_w, (bf16 *)out, E, top_k, H, I));
    }
    return 0;
}

/* Format-named host forwarders for the row-invariant decode GEMVs (issue #122). */
extern "C" int ty_nvfp4_moed_w13(const void *x_q, const void *x_s, const float *x_amax,
                                 const void *w_q, const void *w_s, const float *w_amax,
                                 const float *w_denom, const int *router_idx, void *out, int T,
                                 int E, int top_k, int H, int I, float gate_cap, float up_cap,
                                 void *stream) {
    return ty_inkling_moed_w13_nvfp4(x_q, x_s, x_amax, w_q, w_s, w_amax, w_denom, router_idx, out,
                                     T, E, top_k, H, I, gate_cap, up_cap, stream);
}

extern "C" int ty_nvfp4_moed_w2(const void *mid_q, const void *mid_s, const float *mid_amax,
                                const void *w_q, const void *w_s, const float *w_amax,
                                const float *w_denom, const int *router_idx,
                                const float *router_w, void *out, int T, int E, int top_k, int H,
                                int I, void *stream) {
    return ty_inkling_moed_w2_nvfp4(mid_q, mid_s, mid_amax, w_q, w_s, w_amax, w_denom,
                                    router_idx, router_w, out, T, E, top_k, H, I, stream);
}

extern "C" int ty_mxfp8_moed_w13(const void *x_q, const void *x_s, const void *w_q,
                                 const void *w_s, const int *router_idx, void *out, int T, int E,
                                 int top_k, int H, int I, float gate_cap, float up_cap,
                                 void *stream) {
    return ty_inkling_moed_w13_mxfp8(x_q, x_s, w_q, w_s, router_idx, out, T, E, top_k, H, I,
                                     gate_cap, up_cap, stream);
}

extern "C" int ty_mxfp8_moed_w2(const void *mid_q, const void *mid_s, const void *w_q,
                                const void *w_s, const int *router_idx, const float *router_w,
                                void *out, int T, int E, int top_k, int H, int I,
                                void *stream) {
    return ty_inkling_moed_w2_mxfp8(mid_q, mid_s, w_q, w_s, router_idx, router_w, out, T, E,
                                    top_k, H, I, stream);
}

// ================================================================== 3. Prefill Sort & MMA

__device__ __forceinline__ void block_excl_scan(const int *in, int *out, int E, int *warp_scratch) {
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
        if (lane < nw) warp_scratch[lane] = s - t;
    }
    __syncthreads();
    int base = warp_scratch[warp];
    if (tid < E) out[tid] = base + sum - v;
    __syncthreads();
}

__global__ void k_inkling_moe_sort(const int *__restrict__ router_idx, int P, int top_k, int E,
                                   int BM, int max_tiles, int *__restrict__ dst2src,
                                   int *__restrict__ src2dst, int *__restrict__ pair_token,
                                   int *__restrict__ expert_count, int *__restrict__ expert_offset,
                                   int *__restrict__ tile_expert, int *__restrict__ tile_start,
                                   int *__restrict__ tile_count) {
    pdl_trigger();
    pdl_wait_launder(router_idx, dst2src, src2dst, pair_token, expert_count, expert_offset,
                     tile_expert, tile_start, tile_count);

    extern __shared__ int scnt[];
    int *s_cnt = scnt;
    int *s_ntile = scnt + E;
    int *s_poff = scnt + 2 * E;
    int *s_toff = scnt + 3 * E;
    int *scratch = scnt + 4 * E;

    const int tid = threadIdx.x;
    const int nth = blockDim.x;

    for (int e = tid; e < E; e += nth) s_cnt[e] = 0;
    __syncthreads();

    for (int p = tid; p < P; p += nth) {
        const int e = router_idx[p];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    for (int e = tid; e < E; e += nth) {
        if (expert_count) expert_count[e] = s_cnt[e];
        s_ntile[e] = (s_cnt[e] + BM - 1) / BM;
    }
    __syncthreads();

    block_excl_scan(s_cnt, s_poff, E, scratch);
    block_excl_scan(s_ntile, s_toff, E, scratch);

    for (int e = tid; e < E; e += nth) {
        const int c = s_cnt[e];
        const int tbase = s_toff[e];
        const int ntiles = s_ntile[e];
        for (int j = 0; j < ntiles; ++j) {
            const int t = j * BM;
            tile_expert[tbase + j] = e;
            tile_start[tbase + j] = s_poff[e] + t;
            tile_count[tbase + j] = min(BM, c - t);
        }
        if (expert_offset) expert_offset[e] = s_poff[e];
    }
    if (tid == 0 && expert_offset) expert_offset[E] = s_poff[E - 1] + s_cnt[E - 1];

    const int num_tiles = s_toff[E - 1] + s_ntile[E - 1];
    for (int t = num_tiles + tid; t < max_tiles; t += nth) {
        tile_expert[t] = 0;
        tile_start[t] = 0;
        tile_count[t] = 0;
    }
    __syncthreads();

    for (int e = tid; e < E; e += nth) s_cnt[e] = 0;
    __syncthreads();

    for (int p = tid; p < P; p += nth) {
        const int e = router_idx[p];
        if (e < 0 || e >= E) {
            if (src2dst) src2dst[p] = -1;
            continue;
        }
        const int slot = s_poff[e] + atomicAdd(&s_cnt[e], 1);
        if (dst2src) dst2src[slot] = p;
        if (src2dst) src2dst[p] = slot;
        if (pair_token) pair_token[slot] = p / top_k;
    }
}

extern "C" int ty_inkling_moe_tile_bm(int T) { return (T <= 255) ? 16 : 64; }

extern "C" size_t ty_inkling_moe_max_tiles(int T, int E, int top_k, int BM) {
    if (T <= 0 || E <= 0 || top_k <= 0 || BM <= 0) return 0;
    const size_t P = (size_t)T * top_k;
    return (P + (size_t)BM - 1) / (size_t)BM + (size_t)E;
}

extern "C" int ty_inkling_moe_sort(const int *router_idx, int *dst2src, int *src2dst,
                                   int *pair_token, int *expert_count, int *expert_offset,
                                   int *tile_expert, int *tile_start, int *tile_count, int T,
                                   int E, int top_k, int BM, void *stream) {
    if (T <= 0) return 0;
    if (E <= 0 || E > 1024 || top_k <= 0 || (BM != 16 && BM != 64 && BM != 128)) return -1;
    const int P = T * top_k;
    const int max_tiles = (int)ty_inkling_moe_max_tiles(T, E, top_k, BM);
    int nth = 256;
    while (nth < E) nth <<= 1;
    const size_t smem = (size_t)(4 * E + (nth + 31) / 32) * sizeof(int);
    TY_CHECK(launch_pdl(k_inkling_moe_sort, dim3(1), dim3((unsigned)nth), smem,
                        (cudaStream_t)stream, router_idx, P, top_k, E, BM, max_tiles, dst2src,
                        src2dst, pair_token, expert_count, expert_offset, tile_expert, tile_start,
                        tile_count));
    return 0;
}

// ------------------------------------------------------------------ Grouped NVFP4 MMA

template <int BM, int BN, int BK, int NWM, int NWN>
__global__ __launch_bounds__(128) void k_inkling_moe_gemm_nvfp4(
    const uint8_t *__restrict__ x_q, const uint8_t *__restrict__ x_s,
    const float *__restrict__ x_amax, const uint8_t *__restrict__ w_q,
    const uint8_t *__restrict__ w_s, const float *__restrict__ w_amax,
    const float *__restrict__ w_denom, const int *__restrict__ tile_expert,
    const int *__restrict__ tile_start, const int *__restrict__ tile_count,
    const int *__restrict__ pair_token, bf16 *__restrict__ out, int N, int K) {
    pdl_trigger();
    pdl_wait_launder(x_q, x_s, x_amax, w_q, w_s, w_amax, w_denom, tile_expert, tile_start,
                     tile_count, pair_token, out);

    constexpr int NTHREADS = 128;
    constexpr int BKB = BK / 2;              // 64 bytes per row
    constexpr int BKS = BK / 16;             // 8 scale bytes per row
    constexpr int PADB = 16;                 // 80B row stride -> 0 bank conflicts
    constexpr int LDS = 12;                  // 12B scale row stride -> 0 bank conflicts
    constexpr int WM = BM / NWM;
    constexpr int WN = BN / NWN;
    constexpr int MI = WM / 16;
    constexpr int NI = WN / 8;

    __shared__ __align__(16) uint8_t sA[2][BM][BKB + PADB];
    __shared__ __align__(16) uint8_t sB[2][BN][BKB + PADB];
    __shared__ __align__(4) uint8_t sAs[2][BM][LDS];
    __shared__ __align__(4) uint8_t sBs[2][BN][LDS];
    __shared__ int sRowIdx[BM];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int wm = warp / NWN;
    const int wn = warp % NWN;

    const int tile = blockIdx.y;
    const int n0 = blockIdx.x * BN;
    const int cnt = tile_count[tile];
    if (cnt <= 0) return;

    const int e = tile_expert[tile];
    const int p0 = tile_start[tile];

    for (int m = tid; m < BM; m += NTHREADS) {
        if (m < cnt) {
            sRowIdx[m] = pair_token ? pair_token[p0 + m] : (p0 + m);
        } else {
            sRowIdx[m] = -1;
        }
    }
    __syncthreads();

    const int K2 = K >> 1;
    const int K16 = K >> 4;
    const uint8_t *We_q = w_q + (size_t)e * N * K2;
    const uint8_t *We_s = w_s + (size_t)e * N * K16;
    const bool aligned16 = ((K & 31) == 0) && ((((uintptr_t)x_q | (uintptr_t)w_q) & 15) == 0);
    const bool aligned4s = ((K & 63) == 0) && ((((uintptr_t)x_s | (uintptr_t)w_s) & 3) == 0);

    auto load_stage = [&](int kt, int buf) {
        const int kb0 = kt * BKB;
        const int ks0 = kt * BKS;
        // A & B data (BKB=64 bytes = 4 x 16B chunks per row)
        if (aligned16) {
            constexpr int A_CHUNKS = BM * (BKB / 16);
#pragma unroll
            for (int i = 0; i < (A_CHUNKS + NTHREADS - 1) / NTHREADS; ++i) {
                const int idx = i * NTHREADS + tid;
                if (idx < A_CHUNKS) {
                    const int r = idx >> 2;
                    const int ch = idx & 3;
                    const int ridx = sRowIdx[r];
                    const int off = kb0 + ch * 16;
                    const bool ok = (ridx >= 0) && (off + 16 <= K2);
                    const uint8_t *src = x_q + (size_t)(ridx >= 0 ? ridx : 0) * K2 + off;
                    ty_cp_async_16(&sA[buf][r][ch * 16], src, ok);
                }
            }
            constexpr int B_CHUNKS = BN * (BKB / 16);
#pragma unroll
            for (int i = 0; i < (B_CHUNKS + NTHREADS - 1) / NTHREADS; ++i) {
                const int idx = i * NTHREADS + tid;
                if (idx < B_CHUNKS) {
                    const int r = idx >> 2;
                    const int ch = idx & 3;
                    const int g = n0 + r;
                    const int off = kb0 + ch * 16;
                    const bool ok = (g < N) && (off + 16 <= K2);
                    const uint8_t *src = We_q + (size_t)(g < N ? g : 0) * K2 + off;
                    ty_cp_async_16(&sB[buf][r][ch * 16], src, ok);
                }
            }
        } else {
            for (int idx = tid; idx < BM * BKB; idx += NTHREADS) {
                const int r = idx / BKB, c = idx % BKB;
                const int ridx = sRowIdx[r];
                const int off = kb0 + c;
                sA[buf][r][c] = (ridx >= 0 && off < K2) ? x_q[(size_t)ridx * K2 + off] : 0;
            }
            for (int idx = tid; idx < BN * BKB; idx += NTHREADS) {
                const int r = idx / BKB, c = idx % BKB;
                const int g = n0 + r;
                const int off = kb0 + c;
                sB[buf][r][c] = (g < N && off < K2) ? We_q[(size_t)g * K2 + off] : 0;
            }
        }

        // A & B scales (BKS=8 bytes per row)
        if (aligned4s) {
            constexpr int AS_WORDS = BM * 2;
#pragma unroll
            for (int i = 0; i < (AS_WORDS + NTHREADS - 1) / NTHREADS; ++i) {
                const int idx = i * NTHREADS + tid;
                if (idx < AS_WORDS) {
                    const int r = idx >> 1;
                    const int ch = idx & 1;
                    const int ridx = sRowIdx[r];
                    const int off = ks0 + ch * 4;
                    const bool ok = (ridx >= 0) && (off + 4 <= K16);
                    ty_cp_async_4(&sAs[buf][r][ch * 4],
                                  x_s + (size_t)(ridx >= 0 ? ridx : 0) * K16 + off, ok);
                }
            }
            constexpr int BS_WORDS = BN * 2;
#pragma unroll
            for (int i = 0; i < (BS_WORDS + NTHREADS - 1) / NTHREADS; ++i) {
                const int idx = i * NTHREADS + tid;
                if (idx < BS_WORDS) {
                    const int r = idx >> 1;
                    const int ch = idx & 1;
                    const int g = n0 + r;
                    const int off = ks0 + ch * 4;
                    const bool ok = (g < N) && (off + 4 <= K16);
                    ty_cp_async_4(&sBs[buf][r][ch * 4],
                                  We_s + (size_t)(g < N ? g : 0) * K16 + off, ok);
                }
            }
        } else {
            for (int idx = tid; idx < BM * BKS; idx += NTHREADS) {
                const int r = idx / BKS, c = idx % BKS;
                const int ridx = sRowIdx[r];
                const int off = ks0 + c;
                sAs[buf][r][c] = (ridx >= 0 && off < K16) ? x_s[(size_t)ridx * K16 + off] : 0;
            }
            for (int idx = tid; idx < BN * BKS; idx += NTHREADS) {
                const int r = idx / BKS, c = idx % BKS;
                const int g = n0 + r;
                const int off = ks0 + c;
                sBs[buf][r][c] = (g < N && off < K16) ? We_s[(size_t)g * K16 + off] : 0;
            }
        }
    };

    float acc[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.f;

    const int niter = (K + BK - 1) / BK;
    load_stage(0, 0);
    if (aligned16 || aligned4s) {
        ty_cp_async_commit();
        ty_cp_async_wait<0>();
    }
    __syncthreads();

    for (int kt = 0; kt < niter; ++kt) {
        if (kt + 1 < niter) {
            load_stage(kt + 1, (kt + 1) & 1);
            if (aligned16 || aligned4s) ty_cp_async_commit();
        }
        const int buf = kt & 1;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kb = ks * 32;
            const int sb = ks * 4;
            uint32_t af[MI][4], sfa[MI];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int r0 = wm * WM + mi * 16 + gid;
                const int r1 = r0 + 8;
                af[mi][0] = *reinterpret_cast<const uint32_t *>(&sA[buf][r0][kb + tig * 4]);
                af[mi][1] = *reinterpret_cast<const uint32_t *>(&sA[buf][r1][kb + tig * 4]);
                af[mi][2] = *reinterpret_cast<const uint32_t *>(&sA[buf][r0][kb + 16 + tig * 4]);
                af[mi][3] = *reinterpret_cast<const uint32_t *>(&sA[buf][r1][kb + 16 + tig * 4]);
                sfa[mi] = 0u;
                if (tig == 0) sfa[mi] = *reinterpret_cast<const uint32_t *>(&sAs[buf][r0][sb]);
                else if (tig == 1) sfa[mi] = *reinterpret_cast<const uint32_t *>(&sAs[buf][r1][sb]);
            }
            uint32_t bf[NI][2], sfb[NI];
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const int c0 = wn * WN + ni * 8 + gid;
                bf[ni][0] = *reinterpret_cast<const uint32_t *>(&sB[buf][c0][kb + tig * 4]);
                bf[ni][1] = *reinterpret_cast<const uint32_t *>(&sB[buf][c0][kb + 16 + tig * 4]);
                sfb[ni] = (tig == 0) ? *reinterpret_cast<const uint32_t *>(&sBs[buf][c0][sb]) : 0u;
            }
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    mma_m16n8k64_nvfp4(acc[mi][ni], af[mi], bf[ni], sfa[mi], sfb[ni]);
                }
            }
        }

        if (kt + 1 < niter) {
            if (aligned16 || aligned4s) ty_cp_async_wait<0>();
            __syncthreads();
        }
    }

    const float w_factor = w_amax[e] / (w_denom ? w_denom[0] : 1.f);
    const bool vec2_out = ((N & 1) == 0) && ((((uintptr_t)out) & 3) == 0);
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
        const int m_lo = wm * WM + mi * 16 + gid;
        const int m_hi = m_lo + 8;
        const int r_lo = (m_lo < cnt) ? sRowIdx[m_lo] : -1;
        const int r_hi = (m_hi < cnt) ? sRowIdx[m_hi] : -1;
        const float s_lo = (r_lo >= 0) ? (x_amax[r_lo] * (1.f / 1536.f)) * w_factor : 0.f;
        const float s_hi = (r_hi >= 0) ? (x_amax[r_hi] * (1.f / 1536.f)) * w_factor : 0.f;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            const int n_base = n0 + wn * WN + ni * 8 + 2 * tig;
            if (n_base >= N) continue;
            if (m_lo < cnt) {
                if (vec2_out && n_base + 1 < N) {
                    *reinterpret_cast<__nv_bfloat162 *>(out + (size_t)(p0 + m_lo) * N + n_base) =
                        __floats2bfloat162_rn(acc[mi][ni][0] * s_lo, acc[mi][ni][1] * s_lo);
                } else {
                    out[(size_t)(p0 + m_lo) * N + n_base] = to_b(acc[mi][ni][0] * s_lo);
                    if (n_base + 1 < N) {
                        out[(size_t)(p0 + m_lo) * N + n_base + 1] = to_b(acc[mi][ni][1] * s_lo);
                    }
                }
            }
            if (m_hi < cnt) {
                if (vec2_out && n_base + 1 < N) {
                    *reinterpret_cast<__nv_bfloat162 *>(out + (size_t)(p0 + m_hi) * N + n_base) =
                        __floats2bfloat162_rn(acc[mi][ni][2] * s_hi, acc[mi][ni][3] * s_hi);
                } else {
                    out[(size_t)(p0 + m_hi) * N + n_base] = to_b(acc[mi][ni][2] * s_hi);
                    if (n_base + 1 < N) {
                        out[(size_t)(p0 + m_hi) * N + n_base + 1] = to_b(acc[mi][ni][3] * s_hi);
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------------ Grouped MXFP8 MMA

template <int BM, int BN, int BK, int NWM, int NWN>
__global__ __launch_bounds__(128) void k_inkling_moe_gemm_mxfp8(
    const uint8_t *__restrict__ x_q, const uint8_t *__restrict__ x_s,
    const uint8_t *__restrict__ w_q, const uint8_t *__restrict__ w_s,
    const int *__restrict__ tile_expert, const int *__restrict__ tile_start,
    const int *__restrict__ tile_count, const int *__restrict__ pair_token, bf16 *__restrict__ out,
    int N, int K) {
    pdl_trigger();
    pdl_wait_launder(x_q, x_s, w_q, w_s, tile_expert, tile_start, tile_count, pair_token, out);

    constexpr int NTHREADS = 128;
    constexpr int BKB = BK;       // 128 bytes per row
    constexpr int BKS = BK / 32;  // 4 ue8m0 bytes per row
    constexpr int PADB = 16;      // 144B row stride -> 0 bank conflicts
    constexpr int LDS = 8;        // 8B scale row stride -> 0 bank conflicts
    constexpr int WM = BM / NWM;
    constexpr int WN = BN / NWN;
    constexpr int MI = WM / 16;
    constexpr int NI = WN / 8;

    __shared__ __align__(16) uint8_t sA[2][BM][BKB + PADB];
    __shared__ __align__(16) uint8_t sB[2][BN][BKB + PADB];
    __shared__ __align__(4) uint8_t sAs[2][BM][LDS];
    __shared__ __align__(4) uint8_t sBs[2][BN][LDS];
    __shared__ int sRowIdx[BM];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int wm = warp / NWN;
    const int wn = warp % NWN;

    const int tile = blockIdx.y;
    const int n0 = blockIdx.x * BN;
    const int cnt = tile_count[tile];
    if (cnt <= 0) return;

    const int e = tile_expert[tile];
    const int p0 = tile_start[tile];

    for (int m = tid; m < BM; m += NTHREADS) {
        if (m < cnt) {
            sRowIdx[m] = pair_token ? pair_token[p0 + m] : (p0 + m);
        } else {
            sRowIdx[m] = -1;
        }
    }
    __syncthreads();

    const int K32 = K >> 5;
    const uint8_t *We_q = w_q + (size_t)e * N * K;
    const uint8_t *We_s = w_s + (size_t)e * N * K32;
    const bool aligned16 = ((K & 15) == 0) && ((((uintptr_t)x_q | (uintptr_t)w_q) & 15) == 0);
    const bool aligned4s = ((K & 127) == 0) && ((((uintptr_t)x_s | (uintptr_t)w_s) & 3) == 0);

    auto load_stage = [&](int kt, int buf) {
        const int kb0 = kt * BKB;
        const int ks0 = kt * BKS;
        if (aligned16) {
            constexpr int A_CHUNKS = BM * (BKB / 16);
#pragma unroll
            for (int i = 0; i < (A_CHUNKS + NTHREADS - 1) / NTHREADS; ++i) {
                const int idx = i * NTHREADS + tid;
                if (idx < A_CHUNKS) {
                    const int r = idx >> 3;
                    const int ch = idx & 7;
                    const int ridx = sRowIdx[r];
                    const int off = kb0 + ch * 16;
                    const bool ok = (ridx >= 0) && (off + 16 <= K);
                    const uint8_t *src = x_q + (size_t)(ridx >= 0 ? ridx : 0) * K + off;
                    ty_cp_async_16(&sA[buf][r][ch * 16], src, ok);
                }
            }
            constexpr int B_CHUNKS = BN * (BKB / 16);
#pragma unroll
            for (int i = 0; i < (B_CHUNKS + NTHREADS - 1) / NTHREADS; ++i) {
                const int idx = i * NTHREADS + tid;
                if (idx < B_CHUNKS) {
                    const int r = idx >> 3;
                    const int ch = idx & 7;
                    const int g = n0 + r;
                    const int off = kb0 + ch * 16;
                    const bool ok = (g < N) && (off + 16 <= K);
                    const uint8_t *src = We_q + (size_t)(g < N ? g : 0) * K + off;
                    ty_cp_async_16(&sB[buf][r][ch * 16], src, ok);
                }
            }
        } else {
            for (int idx = tid; idx < BM * BKB; idx += NTHREADS) {
                const int r = idx / BKB, c = idx % BKB;
                const int ridx = sRowIdx[r];
                const int off = kb0 + c;
                sA[buf][r][c] = (ridx >= 0 && off < K) ? x_q[(size_t)ridx * K + off] : 0;
            }
            for (int idx = tid; idx < BN * BKB; idx += NTHREADS) {
                const int r = idx / BKB, c = idx % BKB;
                const int g = n0 + r;
                const int off = kb0 + c;
                sB[buf][r][c] = (g < N && off < K) ? We_q[(size_t)g * K + off] : 0;
            }
        }

        if (aligned4s) {
            if (tid < BM) {
                const int ridx = sRowIdx[tid];
                const bool ok = (ridx >= 0) && (ks0 + 4 <= K32);
                ty_cp_async_4(&sAs[buf][tid][0],
                              x_s + (size_t)(ridx >= 0 ? ridx : 0) * K32 + ks0, ok);
            }
            if (tid < BN) {
                const int g = n0 + tid;
                const bool ok = (g < N) && (ks0 + 4 <= K32);
                ty_cp_async_4(&sBs[buf][tid][0], We_s + (size_t)(g < N ? g : 0) * K32 + ks0, ok);
            }
        } else {
            for (int idx = tid; idx < BM * BKS; idx += NTHREADS) {
                const int r = idx / BKS, c = idx % BKS;
                const int ridx = sRowIdx[r];
                const int off = ks0 + c;
                sAs[buf][r][c] = (ridx >= 0 && off < K32) ? x_s[(size_t)ridx * K32 + off] : 127;
            }
            for (int idx = tid; idx < BN * BKS; idx += NTHREADS) {
                const int r = idx / BKS, c = idx % BKS;
                const int g = n0 + r;
                const int off = ks0 + c;
                sBs[buf][r][c] = (g < N && off < K32) ? We_s[(size_t)g * K32 + off] : 127;
            }
        }
    };

    float acc[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.f;

    const int niter = (K + BK - 1) / BK;
    load_stage(0, 0);
    if (aligned16 || aligned4s) {
        ty_cp_async_commit();
        ty_cp_async_wait<0>();
    }
    __syncthreads();

    for (int kt = 0; kt < niter; ++kt) {
        if (kt + 1 < niter) {
            load_stage(kt + 1, (kt + 1) & 1);
            if (aligned16 || aligned4s) ty_cp_async_commit();
        }
        const int buf = kt & 1;

        uint32_t sfa[MI], sfb[NI];
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            const int r0 = wm * WM + mi * 16 + gid;
            const int r1 = r0 + 8;
            sfa[mi] = 0u;
            if (tig == 0) sfa[mi] = *reinterpret_cast<const uint32_t *>(&sAs[buf][r0][0]);
            else if (tig == 1) sfa[mi] = *reinterpret_cast<const uint32_t *>(&sAs[buf][r1][0]);
        }
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            const int c0 = wn * WN + ni * 8 + gid;
            sfb[ni] = (tig == 0) ? *reinterpret_cast<const uint32_t *>(&sBs[buf][c0][0]) : 0u;
        }

        auto run_ks = [&](int kb, auto bid_tag) {
            constexpr int BID = decltype(bid_tag)::value;
            uint32_t af[MI][4], bf[NI][2];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int r0 = wm * WM + mi * 16 + gid;
                const int r1 = r0 + 8;
                af[mi][0] = *reinterpret_cast<const uint32_t *>(&sA[buf][r0][kb + tig * 4]);
                af[mi][1] = *reinterpret_cast<const uint32_t *>(&sA[buf][r1][kb + tig * 4]);
                af[mi][2] = *reinterpret_cast<const uint32_t *>(&sA[buf][r0][kb + 16 + tig * 4]);
                af[mi][3] = *reinterpret_cast<const uint32_t *>(&sA[buf][r1][kb + 16 + tig * 4]);
            }
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const int c0 = wn * WN + ni * 8 + gid;
                bf[ni][0] = *reinterpret_cast<const uint32_t *>(&sB[buf][c0][kb + tig * 4]);
                bf[ni][1] = *reinterpret_cast<const uint32_t *>(&sB[buf][c0][kb + 16 + tig * 4]);
            }
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    mma_m16n8k32_mxfp8<BID>(acc[mi][ni], af[mi], bf[ni], sfa[mi], sfb[ni]);
                }
            }
        };
        run_ks(0, std::integral_constant<int, 0>{});
        run_ks(32, std::integral_constant<int, 1>{});
        run_ks(64, std::integral_constant<int, 2>{});
        run_ks(96, std::integral_constant<int, 3>{});

        if (kt + 1 < niter) {
            if (aligned16 || aligned4s) ty_cp_async_wait<0>();
            __syncthreads();
        }
    }

    const bool vec2_out = ((N & 1) == 0) && ((((uintptr_t)out) & 3) == 0);
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
        const int m_lo = wm * WM + mi * 16 + gid;
        const int m_hi = m_lo + 8;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            const int n_base = n0 + wn * WN + ni * 8 + 2 * tig;
            if (n_base >= N) continue;
            if (m_lo < cnt) {
                if (vec2_out && n_base + 1 < N) {
                    *reinterpret_cast<__nv_bfloat162 *>(out + (size_t)(p0 + m_lo) * N + n_base) =
                        __floats2bfloat162_rn(acc[mi][ni][0], acc[mi][ni][1]);
                } else {
                    out[(size_t)(p0 + m_lo) * N + n_base] = to_b(acc[mi][ni][0]);
                    if (n_base + 1 < N) {
                        out[(size_t)(p0 + m_lo) * N + n_base + 1] = to_b(acc[mi][ni][1]);
                    }
                }
            }
            if (m_hi < cnt) {
                if (vec2_out && n_base + 1 < N) {
                    *reinterpret_cast<__nv_bfloat162 *>(out + (size_t)(p0 + m_hi) * N + n_base) =
                        __floats2bfloat162_rn(acc[mi][ni][2], acc[mi][ni][3]);
                } else {
                    out[(size_t)(p0 + m_hi) * N + n_base] = to_b(acc[mi][ni][2]);
                    if (n_base + 1 < N) {
                        out[(size_t)(p0 + m_hi) * N + n_base + 1] = to_b(acc[mi][ni][3]);
                    }
                }
            }
        }
    }
}

extern "C" int ty_inkling_moe_gemm_nvfp4(const void *x_q, const void *x_s, const float *x_amax,
                                         const void *w_q, const void *w_s, const float *w_amax,
                                         const float *w_denom, const int *tile_expert,
                                         const int *tile_start, const int *tile_count,
                                         const int *pair_token, void *out, int N, int K,
                                         int max_tiles, int BM, void *stream) {
    if (max_tiles <= 0) return 0;
    if (N <= 0 || K <= 0 || (K % 16) != 0 || (BM != 16 && BM != 64)) return -1;
    constexpr int BN = 64;
    constexpr int BK = 128;
    dim3 g((unsigned)((N + BN - 1) / BN), (unsigned)max_tiles);
    cudaStream_t st = (cudaStream_t)stream;
    if (BM == 16) {
        TY_CHECK(launch_pdl(k_inkling_moe_gemm_nvfp4<16, BN, BK, 1, 4>, g, dim3(128), 0, st,
                            (const uint8_t *)x_q, (const uint8_t *)x_s, x_amax,
                            (const uint8_t *)w_q, (const uint8_t *)w_s, w_amax, w_denom,
                            tile_expert, tile_start, tile_count, pair_token, (bf16 *)out, N, K));
    } else {
        TY_CHECK(launch_pdl(k_inkling_moe_gemm_nvfp4<64, BN, BK, 2, 2>, g, dim3(128), 0, st,
                            (const uint8_t *)x_q, (const uint8_t *)x_s, x_amax,
                            (const uint8_t *)w_q, (const uint8_t *)w_s, w_amax, w_denom,
                            tile_expert, tile_start, tile_count, pair_token, (bf16 *)out, N, K));
    }
    return 0;
}

extern "C" int ty_inkling_moe_gemm_mxfp8(const void *x_q, const void *x_s, const void *w_q,
                                         const void *w_s, const int *tile_expert,
                                         const int *tile_start, const int *tile_count,
                                         const int *pair_token, void *out, int N, int K,
                                         int max_tiles, int BM, void *stream) {
    if (max_tiles <= 0) return 0;
    if (N <= 0 || K <= 0 || (K % 32) != 0 || (BM != 16 && BM != 64)) return -1;
    constexpr int BN = 64;
    constexpr int BK = 128;
    dim3 g((unsigned)((N + BN - 1) / BN), (unsigned)max_tiles);
    cudaStream_t st = (cudaStream_t)stream;
    if (BM == 16) {
        TY_CHECK(launch_pdl(k_inkling_moe_gemm_mxfp8<16, BN, BK, 1, 4>, g, dim3(128), 0, st,
                            (const uint8_t *)x_q, (const uint8_t *)x_s, (const uint8_t *)w_q,
                            (const uint8_t *)w_s, tile_expert, tile_start, tile_count, pair_token,
                            (bf16 *)out, N, K));
    } else {
        TY_CHECK(launch_pdl(k_inkling_moe_gemm_mxfp8<64, BN, BK, 2, 2>, g, dim3(128), 0, st,
                            (const uint8_t *)x_q, (const uint8_t *)x_s, (const uint8_t *)w_q,
                            (const uint8_t *)w_s, tile_expert, tile_start, tile_count, pair_token,
                            (bf16 *)out, N, K));
    }
    return 0;
}

/* Format-named host forwarders for the grouped MMA GEMMs (issue #122). */
extern "C" int ty_nvfp4_moe_gemm(const void *x_q, const void *x_s, const float *x_amax,
                                 const void *w_q, const void *w_s, const float *w_amax,
                                 const float *w_denom, const int *tile_expert,
                                 const int *tile_start, const int *tile_count,
                                 const int *pair_token, void *out, int N, int K, int max_tiles,
                                 int BM, void *stream) {
    return ty_inkling_moe_gemm_nvfp4(x_q, x_s, x_amax, w_q, w_s, w_amax, w_denom, tile_expert,
                                     tile_start, tile_count, pair_token, out, N, K, max_tiles,
                                     BM, stream);
}

extern "C" int ty_mxfp8_moe_gemm(const void *x_q, const void *x_s, const void *w_q,
                                 const void *w_s, const int *tile_expert, const int *tile_start,
                                 const int *tile_count, const int *pair_token, void *out, int N,
                                 int K, int max_tiles, int BM, void *stream) {
    return ty_inkling_moe_gemm_mxfp8(x_q, x_s, w_q, w_s, tile_expert, tile_start, tile_count,
                                     pair_token, out, N, K, max_tiles, BM, stream);
}

// ------------------------------------------------------------------ Scatter-reduce & Combine

__global__ __launch_bounds__(256) void k_inkling_moe_scatter_accum(
    const bf16 *__restrict__ y_sorted, const int *__restrict__ dst2src,
    const float *__restrict__ router_w, float *__restrict__ acc_f32, int T, int top_k, int H) {
    pdl_trigger();
    pdl_wait_launder(y_sorted, dst2src, router_w, acc_f32);

    const int r = blockIdx.x;
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    const int P = T * top_k;
    if (r >= P || c >= H) return;
    const int p = dst2src[r];
    if (p < 0 || p >= P) return;
    const int t = p / top_k;
    const float w = router_w[p];
    const float v = to_f(y_sorted[(size_t)r * H + c]);
    atomicAdd(&acc_f32[(size_t)t * H + c], v * w);
}

__global__ __launch_bounds__(256) void k_inkling_f32_to_bf16(const float *__restrict__ src,
                                                             bf16 *__restrict__ dst, size_t n) {
    pdl_trigger();
    pdl_wait_launder(src, dst);
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = to_b(src[i]);
}

__global__ __launch_bounds__(256) void k_inkling_moe_combine_vec8(
    const bf16 *__restrict__ y_sorted, const int *__restrict__ src2dst,
    const float *__restrict__ router_w, bf16 *__restrict__ out, int T, int top_k, int H) {
    pdl_trigger();
    pdl_wait_launder(y_sorted, src2dst, router_w, out);

    const int t = blockIdx.x;
    const int c8 = blockIdx.y * blockDim.x + threadIdx.x;
    const int vecs = H >> 3;
    if (t >= T) return;

    __shared__ int sh_slot[32];
    __shared__ float sh_w[32];
    const bool use_smem = (top_k <= 32);
    if (use_smem) {
        if (threadIdx.x < top_k) {
            const int p = t * top_k + threadIdx.x;
            sh_slot[threadIdx.x] = src2dst[p];
            sh_w[threadIdx.x] = router_w[p];
        }
        __syncthreads();
    }
    if (c8 >= vecs) return;

    const int c = c8 << 3;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < top_k; ++j) {
        const int slot = use_smem ? sh_slot[j] : src2dst[t * top_k + j];
        if (slot < 0) continue;
        const float w = use_smem ? sh_w[j] : router_w[t * top_k + j];
        const uint4 xv = *reinterpret_cast<const uint4 *>(y_sorted + (size_t)slot * H + c);
        const bf16 *xb = reinterpret_cast<const bf16 *>(&xv);
#pragma unroll
        for (int q = 0; q < 8; ++q) acc[q] = fmaf(w, to_f(xb[q]), acc[q]);
    }
    uint4 ov;
    bf16 *ob = reinterpret_cast<bf16 *>(&ov);
#pragma unroll
    for (int q = 0; q < 8; ++q) ob[q] = to_b(acc[q]);
    *reinterpret_cast<uint4 *>(out + (size_t)t * H + c) = ov;
}

__global__ __launch_bounds__(256) void k_inkling_moe_combine(
    const bf16 *__restrict__ y_sorted, const int *__restrict__ src2dst,
    const float *__restrict__ router_w, bf16 *__restrict__ out, int T, int top_k, int H) {
    pdl_trigger();
    pdl_wait_launder(y_sorted, src2dst, router_w, out);

    const int t = blockIdx.x;
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (t >= T || c >= H) return;
    float acc = 0.f;
    for (int j = 0; j < top_k; ++j) {
        const int p = t * top_k + j;
        const int slot = src2dst[p];
        if (slot < 0) continue;
        acc = fmaf(router_w[p], to_f(y_sorted[(size_t)slot * H + c]), acc);
    }
    out[(size_t)t * H + c] = to_b(acc);
}

extern "C" int ty_inkling_moe_scatter_reduce(const void *y_sorted, const int *dst2src,
                                             const float *router_w, void *out, float *acc_f32,
                                             int T, int top_k, int H, void *stream) {
    if (T <= 0) return 0;
    if (top_k <= 0 || H <= 0 || acc_f32 == nullptr) return -1;
    cudaStream_t st = (cudaStream_t)stream;
    const size_t total = (size_t)T * H;
    TY_CHECK(cudaMemsetAsync(acc_f32, 0, total * sizeof(float), st));
    dim3 gs((unsigned)(T * top_k), (unsigned)((H + 255) / 256));
    TY_CHECK(launch_pdl(k_inkling_moe_scatter_accum, gs, dim3(256), 0, st, (const bf16 *)y_sorted,
                        dst2src, router_w, acc_f32, T, top_k, H));
    const unsigned blocks_cast = (unsigned)((total + 255) / 256);
    TY_CHECK(launch_pdl(k_inkling_f32_to_bf16, dim3(blocks_cast), dim3(256), 0, st, acc_f32,
                        (bf16 *)out, total));
    return 0;
}

extern "C" int ty_inkling_moe_combine_sorted(const void *y_sorted, const int *src2dst,
                                      const float *router_w, void *out, int T, int top_k, int H,
                                      void *stream) {
    if (T <= 0) return 0;
    if (top_k <= 0 || H <= 0) return -1;
    const bool aligned16 = ((((uintptr_t)y_sorted) | ((uintptr_t)out)) & 15) == 0;
    if ((H & 7) == 0 && aligned16) {
        const int vecs = H >> 3;
        dim3 g((unsigned)T, (unsigned)((vecs + 255) / 256));
        TY_CHECK(launch_pdl(k_inkling_moe_combine_vec8, g, dim3(256), 0, (cudaStream_t)stream,
                            (const bf16 *)y_sorted, src2dst, router_w, (bf16 *)out, T, top_k, H));
        return 0;
    }
    dim3 g((unsigned)T, (unsigned)((H + 255) / 256));
    TY_CHECK(launch_pdl(k_inkling_moe_combine, g, dim3(256), 0, (cudaStream_t)stream,
                        (const bf16 *)y_sorted, src2dst, router_w, (bf16 *)out, T, top_k, H));
    return 0;
}
