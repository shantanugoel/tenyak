// Shared device helpers for the NemoChonk FFN, router, experts and head kernels.
// One MXFP8 rounding rule (blocks of 32, the QUANTIZE bit rule of tiny.py) is
// used by every FP8 input, in decode and in prefill.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <stdint.h>
#include "ty_common.cuh"

namespace nemo {
constexpr int MaxDecodeRows = 16;

struct ExpertPtrs {
    const uint8_t *w1_q;
    const uint8_t *w1_s;
    const uint8_t *w2_q;
    const uint8_t *w2_s;
};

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

__device__ __forceinline__ unsigned sortable_key(float f) {
    const uint32_t b = __float_as_uint(f);
    if (f == 0.f) return 0x80000000u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ uint16_t e4m3x2(float lo, float hi) {
    unsigned short s;
    asm("{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; mov.b16 %0, t; }"
        : "=h"(s)
        : "f"(lo), "f"(hi));
    return s;
}

__device__ __forceinline__ uint8_t e8m0_from_amax(float amax) {
    const float raw = amax * (1.f / 448.f);
    const uint32_t bits = __float_as_uint(raw);
    const uint32_t exponent = (bits >> 23) & 0xffu;
    const uint32_t mantissa = bits & 0x7fffffu;
    const bool round_up =
        mantissa != 0 && (exponent != 0 || mantissa > 0x400000u);
    uint32_t e = exponent + (round_up ? 1u : 0u);
    if (e > 254u) e = 254u;
    return (uint8_t)e;
}

__device__ __forceinline__ float inverse_e8m0(uint8_t e) {
    if (e == 0) return 0.f;
    return __uint_as_float(((uint32_t)(254u - (uint32_t)e)) << 23);
}

__device__ __forceinline__ void quantize_block32(const float v[32], uint8_t out_q[32],
                                                 uint8_t &out_s) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const uint8_t e = e8m0_from_amax(amax);
    const float inv = inverse_e8m0(e);
    uint16_t *dst = reinterpret_cast<uint16_t *>(out_q);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float a = fminf(fmaxf(v[2 * i] * inv, -448.f), 448.f);
        const float b = fminf(fmaxf(v[2 * i + 1] * inv, -448.f), 448.f);
        dst[i] = e4m3x2(a, b);
    }
    out_s = e;
}

// Dequantised scale of two E8M0 codes as one float (both factors are powers of two).
__device__ __forceinline__ float scale_product(uint8_t a, uint8_t b) {
    const int e = (int)a + (int)b - 254;
    if (e >= -126 && e <= 127) return __int_as_float((uint32_t)(e + 127) << 23);
    return ldexpf(1.f, e);
}

__device__ __forceinline__ float e2m1_value(uint32_t code) {
    const uint32_t m = code & 7u;
    // E2M1 code m gives 2^((m>>1)-1) * (1 + (m&1)/2) for m != 0.
    uint32_t bits = m ? (126u + (m >> 1)) << 23 : 0u;
    if (m > 1u && (m & 1u)) bits |= 0x400000u;
    bits |= (code & 8u) << 28;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float2 fp8x2_to_f32(uint16_t raw) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2 *>(&h));
}

__device__ __forceinline__ float dot16_fp8(const uint4 &x, const uint4 &w) {
    const uint4 xv = x, wv = w;
    const uint16_t *xp = reinterpret_cast<const uint16_t *>(&xv);
    const uint16_t *wp = reinterpret_cast<const uint16_t *>(&wv);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 fx = fp8x2_to_f32(xp[i]);
        const float2 fw = fp8x2_to_f32(wp[i]);
        s = fmaf(fx.x, fw.x, s);
        s = fmaf(fx.y, fw.y, s);
    }
    return s;
}

// 32 E2M1 codes (16 packed bytes, even in the low nibble) against 32 E4M3 values.
__device__ __forceinline__ float dot32_mxfp4_fp8(const uint4 &x0, const uint4 &x1,
                                                const uint4 &wpack) {
    const uint4 xa = x0, xb = x1, wp = wpack;
    const uint16_t *xp = reinterpret_cast<const uint16_t *>(&xa);
    const uint16_t *xq = reinterpret_cast<const uint16_t *>(&xb);
    const uint32_t pw[4] = {wp.x, wp.y, wp.z, wp.w};
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t word = pw[i >> 2];
        const uint32_t byte = (word >> (8u * (uint32_t)(i & 3))) & 0xffu;
        const float w0 = e2m1_value(byte & 0xfu);
        const float w1 = e2m1_value(byte >> 4);
        const float2 fx = fp8x2_to_f32(i < 8 ? xp[i] : xq[i - 8]);
        s = fmaf(fx.x, w0, s);
        s = fmaf(fx.y, w1, s);
    }
    return s;
}

__device__ __forceinline__ float clamped_relu2(float x) {
    const float c = 16.f * tanhf(x * (1.f / 16.f));
    const float r = fmaxf(c, 0.f);
    return r * r;
}

// Packed E2M1 nibble to the exact E4M3 code of that value.
__device__ __forceinline__ uint8_t e2m1_to_e4m3(uint8_t code) {
    const uint8_t lut[8] = {0x00, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c};
    return (uint8_t)(((code & 8u) << 4) | lut[code & 7u]);
}
} // namespace nemo
