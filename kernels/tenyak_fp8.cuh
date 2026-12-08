// Shared FP8 E4M3 helpers, used by the MoE FP8 paths (tenyak_moe.cu) and the
// FP8 skinny GEMM (tenyak_skinny.cu, issue #36).
//
// A weight is used as `bf16(f32(q) * s)`, which is exactly what transformers'
// `Fp8Dequantize` produces, and the dot products then run in the BF16 kernels'
// order so an FP8 path is bit-identical to the BF16 path on the dequantised
// weights.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>

// The 8 fp8 values in `q` as 8 floats of `bf16(f32(q) * s)` -- the rounding to
// bf16 is what makes an FP8 path bit-identical to the BF16 path on the
// dequantised weights, and it is what transformers' `Fp8Dequantize` produces.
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

// The same 8 values as packed bf16 (one 16-byte smem chunk).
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

// 8 bytes, evict-first: the fp8 twin of `ld_stream16`.
__device__ __forceinline__ uint2 ld_stream8(const uint8_t *p) {
    return __ldcs(reinterpret_cast<const uint2 *>(p));
}

// `dot8` with the weights from fp8.
//
// The two translation units use DIFFERENT accumulator conventions, and an FP8
// path has to match whichever BF16 kernel it shadows:
//
//   tenyak_moe.cu     `dot8(a, b)`      starts at 0, call site `acc += dot8(...)`
//   tenyak_skinny.cu  `dot8(acc, a, b)` chains,    call site `acc = dot8(acc, ...)`
//
// `dot8_fp8` follows the MoE convention; `dot8_fp8_acc` follows the skinny one.
// Mixing them changes the rounding and breaks bit-identity -- using the chained
// form in the MoE kernels made `moefp8check` fail 7 checks.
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

/// The chained form, matching `tenyak_skinny.cu`'s `dot8(acc, w, x)`.
__device__ __forceinline__ float dot8_fp8_acc(float acc, uint2 q, float s, uint4 b) {
    float w[8];
    fp8_deq8(q, s, w);
    const __nv_bfloat162 *y = reinterpret_cast<const __nv_bfloat162 *>(&b);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fy = __bfloat1622float2(y[i]);
        acc = fmaf(w[2 * i], fy.x, acc);
        acc = fmaf(w[2 * i + 1], fy.y, acc);
    }
    return acc;
}
