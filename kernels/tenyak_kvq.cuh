// tenyak quantised KV cache formats (`--kv-cache-dtype`), shared by the QSA
// cache write, the FMA attention (tenyak_qsa.cu) and the tensor-core attention
// (tenyak_qsa_tc.cu).
//
// ---------------------------------------------------------------------------
// Formats
// ---------------------------------------------------------------------------
//   KVQ_BF16  (0)  the cache as it always was: bf16 [S][max_len][Hkv][D].
//   KVQ_FP8   (1)  E4M3 values with one fp32 scale per (token, head):
//                    rs = amax / 448,  code_i = e4m3_rn_satfinite(x_i / rs)
//   KVQ_NVFP4 (2)  E2M1 values in blocks of 16 along D, one E4M3 scale per
//                  block, and one fp32 scale per (token, head) in place of
//                  NVFP4's per-tensor one:
//                    rs   = amax / (6 * 448)
//                    sb   = e4m3_rn_satfinite(amax_block / (6 * rs)), 0 -> 1
//                           (an all-zero block keeps 0)
//                    code = e2m1_rne(x_i / (e4m3(sb) * rs))
//   A row whose amax is 0 stores rs = 0 and zero codes.
//
//   Every kernel reads a quantised element as the bf16 value
//       fp8:    bf16( f32(e4m3(code)) * rs )
//       nvfp4:  bf16( f32(e2m1(code) * e4m3(sb)) * rs )      (the inner product is exact)
//   so a quantised cache behaves exactly like a bf16 cache holding those
//   values: the attention code after the load is the bf16 code (`kvqcheck`
//   holds both paths to that, bit for bit).
//
// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------
// One token's row of one cache (K or V) is self-contained, so copying rows
// [0, r) between slots (prefix cache, n > 1 forks) and backing them by pages
// needs nothing beyond the row width:
//
//   [Hkv x D x bpe value bytes][Hkv x D/16 block scales (nvfp4)][Hkv x fp32 rs][pad to 16 B]
//
//   fp8:   value byte d of head h at h*D + d
//   nvfp4: element d of head h in byte h*D/2 + d/2, low nibble = even d
//
// Hkv=2, D=256: bf16 1024 B, fp8 528 B (1.94x), nvfp4 304 B (3.37x).  The
// cache's per-slot stride is passed in bytes (`slot_bytes`), so a pooled cache
// can round each slot's slice up to whole pages without changing max_len.
//
// Requirements: D a multiple of 32 and at most 256 (one warp covers a head
// row, at most 8 elements per lane).

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cstdint>

#define KVQ_BF16 0
#define KVQ_FP8 1
#define KVQ_NVFP4 2

// Bytes of one token's row (K or V) for `fmt`; 0 for an unknown format.
__host__ __device__ __forceinline__ int kvq_row_bytes(int fmt, int Hkv, int D) {
    if (fmt == KVQ_BF16) return Hkv * D * 2;
    if (fmt == KVQ_FP8) return (Hkv * D + Hkv * 4 + 15) & ~15;
    if (fmt == KVQ_NVFP4) return (Hkv * D / 2 + Hkv * (D / 16) + Hkv * 4 + 15) & ~15;
    return 0;
}
// value bytes of one head row
__host__ __device__ __forceinline__ int kvq_head_bytes(int fmt, int D) {
    return fmt == KVQ_NVFP4 ? D / 2 : D;
}
// offset of the block scales of head 0 (nvfp4), and of the row scale of head 0
__host__ __device__ __forceinline__ int kvq_bs_off(int fmt, int Hkv, int D) {
    return Hkv * kvq_head_bytes(fmt, D);
}
__host__ __device__ __forceinline__ int kvq_rs_off(int fmt, int Hkv, int D) {
    return Hkv * kvq_head_bytes(fmt, D) + (fmt == KVQ_NVFP4 ? Hkv * (D / 16) : 0);
}

// ---------------------------------------------------------------- E2M1 / E4M3

// E2M1 magnitude of a 4-bit code (sign in bit 3): 0 0.5 1 1.5 2 3 4 6
// (built from its bits: exact, no table, no ldexpf)
__device__ __forceinline__ float kvq_e2m1(uint32_t code) {
    const uint32_t m = code & 7u;
    const uint32_t mag = m < 2u ? (m ? 0x3f000000u : 0u) : ((((m >> 1) + 126u) << 23) | ((m & 1u) << 22));
    return __uint_as_float(mag | ((code & 8u) << 28));
}

// round-to-nearest-even onto the E2M1 grid, saturating (sm_121 has no
// cvt.rn.satfinite.e2m1x2.f32; see kernels/tenyak_nvfp4.cu)
__device__ __forceinline__ uint32_t kvq_e2m1_code(float v) {
    const uint32_t sign = __float_as_uint(v) >> 31;
    const float a = fabsf(v);
    uint32_t mag;
    if (a <= 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a <= 2.5f) mag = 4u;
    else if (a < 3.5f) mag = 5u;
    else if (a <= 5.0f) mag = 6u;
    else mag = 7u;
    return (sign << 3) | mag;
}

__device__ __forceinline__ uint8_t kvq_to_e4m3(float x) {
    return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float kvq_e4m3(uint8_t v) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)v, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half *>(&h));
}
// two E4M3 bytes (low byte first) -> floats
__device__ __forceinline__ float2 kvq_e4m3x2(uint16_t v) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)v, __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2 *>(&h));
}
// the element as every kernel sees it: f32 of bf16(m * rs)
__device__ __forceinline__ float kvq_round(float m, float rs) {
    return __bfloat162float(__float2bfloat16(m * rs));
}

// ---------------------------------------------------------------- loads

// N consecutive elements of one head row, starting at element d0, as the
// floats of their bf16 values.  `row` is the token's row, `h` the head.
template <int FMT, int N>
__device__ __forceinline__ void kvq_load(float *dst, const uint8_t *__restrict__ row, int h, int d0,
                                         int Hkv, int D) {
    const float rs = *reinterpret_cast<const float *>(row + kvq_rs_off(FMT, Hkv, D) + h * 4);
    if (FMT == KVQ_FP8) {
        const uint8_t *p = row + h * D + d0;
        if (N == 8) {
            const uint2 v = *reinterpret_cast<const uint2 *>(p);
            const uint16_t *w = reinterpret_cast<const uint16_t *>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = kvq_e4m3x2(w[j]);
                dst[2 * j] = kvq_round(f.x, rs);
                dst[2 * j + 1] = kvq_round(f.y, rs);
            }
        } else if (N == 4) {
            const uint32_t v = *reinterpret_cast<const uint32_t *>(p);
            const float2 a = kvq_e4m3x2((uint16_t)(v & 0xffffu)), b = kvq_e4m3x2((uint16_t)(v >> 16));
            dst[0] = kvq_round(a.x, rs);
            dst[1] = kvq_round(a.y, rs);
            dst[2] = kvq_round(b.x, rs);
            dst[3] = kvq_round(b.y, rs);
        } else if (N == 2) {
            const float2 a = kvq_e4m3x2(*reinterpret_cast<const uint16_t *>(p));
            dst[0] = kvq_round(a.x, rs);
            dst[1] = kvq_round(a.y, rs);
        } else {
#pragma unroll
            for (int j = 0; j < N; ++j) dst[j] = kvq_round(kvq_e4m3(p[j]), rs);
        }
    } else {
        // nvfp4: N elements never cross a 16-element block (N divides 16 and
        // d0 is a multiple of N)
        const float sb = kvq_e4m3(row[kvq_bs_off(FMT, Hkv, D) + h * (D / 16) + d0 / 16]);
        const uint8_t *p = row + h * (D / 2) + d0 / 2;
        if (N == 8) {
            const uint32_t v = *reinterpret_cast<const uint32_t *>(p);
#pragma unroll
            for (int j = 0; j < 8; ++j) dst[j] = kvq_round(kvq_e2m1((v >> (4 * j)) & 0xfu) * sb, rs);
        } else if (N == 1) {
            dst[0] = kvq_round(kvq_e2m1((p[0] >> (4 * (d0 & 1))) & 0xfu) * sb, rs);
        } else {
#pragma unroll
            for (int j = 0; j < N; j += 2) {
                const uint8_t b = p[j / 2];
                dst[j] = kvq_round(kvq_e2m1(b & 0xfu) * sb, rs);
                dst[j + 1] = kvq_round(kvq_e2m1(b >> 4) * sb, rs);
            }
        }
    }
}

// ---------------------------------------------------------------- quantise

// Verification-only fault injection (issue #20): a deliberately broken
// quantiser, to prove that `nllcheck`'s KLD catches a quality
// regression that argmax agreement plus a mean-NLL shift lets through.
// `kvqcheck` already catches these bit-exactly; the point is the
// end-to-end quality gate.  Build with -DTENYAK_KVQ_FAULT=n.
//   1  fp8 clipped at half its range (amax/224)
//   2  the row scale stored 1.1x too large
//   3  nvfp4 without its block scales
// Every fp8 store (the QSA cache write and Inkling's fused qkvr_prep) takes its
// row scale from `kvq_fp8_scale`, so the controls reach both.
#ifndef TENYAK_KVQ_FAULT
#define TENYAK_KVQ_FAULT 0
#endif

// the fp8 row scale of a head row whose largest magnitude is `amax`
__device__ __forceinline__ float kvq_fp8_scale(float amax) {
    return __fdiv_rn(amax, TENYAK_KVQ_FAULT == 1 ? 224.f : 448.f) * (TENYAK_KVQ_FAULT == 2 ? 1.1f : 1.f);
}

// Sixteen consecutive E4M3 codes (one uint4) of one head row -> the floats of
// their bf16 values, f32(bf16(f32(e4m3) * rs)): `kvq_load<FP8, 16>`.  The byte
// order is the element order (low byte of `raw.x` is element 0).
__device__ __forceinline__ void kvq_fp8x16(const uint4 &raw, float rs, float (&f)[16]) {
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 a = kvq_e4m3x2((uint16_t)(w[i] & 0xffffu));
        const float2 b = kvq_e4m3x2((uint16_t)(w[i] >> 16));
        f[4 * i + 0] = kvq_round(a.x, rs);
        f[4 * i + 1] = kvq_round(a.y, rs);
        f[4 * i + 2] = kvq_round(b.x, rs);
        f[4 * i + 3] = kvq_round(b.y, rs);
    }
}

// FP8 only.  One warp quantises one head row of D values that it holds
// lane-strided: lane l has x[j] = element l + 32*j for j < D/32 (already
// bf16-rounded, as the fused Inkling writer holds them).  The bytes equal
// `kvq_store_head<FP8>`'s for the same D values: the amax is a full-warp max
// (exact and order independent), each code is elementwise, and the scale is the
// same `kvq_fp8_scale`.  `x` has at least D/32 entries; no more are read.
__device__ __forceinline__ void kvq_store_head_fp8_strided(const float *x, uint8_t *__restrict__ row, int h,
                                                           int Hkv, int D, int lane) {
    float a = 0.f;
    for (int j = 0, d = lane; d < D; d += 32, ++j) a = fmaxf(a, fabsf(x[j]));
    float amax = a;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float rs = kvq_fp8_scale(amax);
    uint8_t *p = row + h * D;
    for (int j = 0, d = lane; d < D; d += 32, ++j) p[d] = amax > 0.f ? kvq_to_e4m3(__fdiv_rn(x[j], rs)) : (uint8_t)0;
    if (lane == 0) *reinterpret_cast<float *>(row + kvq_rs_off(KVQ_FP8, Hkv, D) + h * 4) = rs;
}

// One warp quantises one head row of D bf16 values (`x`) into `row`'s head
// `h`.  Lane l owns elements [l*EPL, (l+1)*EPL), EPL = D/32.
template <int FMT, int EPL>
__device__ __forceinline__ void kvq_store_head(const __nv_bfloat16 *__restrict__ x, uint8_t *__restrict__ row,
                                               int h, int Hkv, int D, int lane) {
    const int d0 = lane * EPL;
    float v[EPL];
#pragma unroll
    for (int j = 0; j < EPL; ++j) v[j] = __bfloat162float(x[d0 + j]);
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < EPL; ++j) a = fmaxf(a, fabsf(v[j]));
    float amax = a;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float *rsp = reinterpret_cast<float *>(row + kvq_rs_off(FMT, Hkv, D) + h * 4);
    if (FMT == KVQ_FP8) {
        const float rs = kvq_fp8_scale(amax);
        uint8_t *p = row + h * D + d0;
#pragma unroll
        for (int j = 0; j < EPL; ++j) p[j] = amax > 0.f ? kvq_to_e4m3(__fdiv_rn(v[j], rs)) : (uint8_t)0;
        if (lane == 0) *rsp = rs;
    } else {
        // block amax over the 16 / EPL lanes of this lane's block
        constexpr int LPB = 16 / EPL;
        float ab = a;
#pragma unroll
        for (int off = 1; off < LPB; off <<= 1) ab = fmaxf(ab, __shfl_xor_sync(0xffffffffu, ab, off));
        const float rs = __fdiv_rn(amax, 2688.f);
        uint8_t sb = 0;
        float se = 0.f;
        if (ab > 0.f) {
            sb = kvq_to_e4m3(__fdiv_rn(ab, __fmul_rn(6.f, rs)));
            if (sb == 0) sb = 1;
            se = __fmul_rn(kvq_e4m3(sb), rs);
        }
        if (TENYAK_KVQ_FAULT == 3) { sb = 1; se = rs; }
        uint8_t *p = row + h * (D / 2) + d0 / 2;
        if (EPL == 1) {
            // two lanes share a byte: lane pairs combine through a shuffle
            const uint32_t c = ab > 0.f ? kvq_e2m1_code(__fdiv_rn(v[0], se)) : 0u;
            const uint32_t o = __shfl_xor_sync(0xffffffffu, c, 1);
            if ((lane & 1) == 0) p[0] = (uint8_t)(c | (o << 4));
        } else {
#pragma unroll
            for (int j = 0; j < EPL; j += 2) {
                const uint32_t lo = ab > 0.f ? kvq_e2m1_code(__fdiv_rn(v[j], se)) : 0u;
                const uint32_t hi = ab > 0.f ? kvq_e2m1_code(__fdiv_rn(v[j + 1], se)) : 0u;
                p[j / 2] = (uint8_t)(lo | (hi << 4));
            }
        }
        if ((lane % LPB) == 0) row[kvq_bs_off(FMT, Hkv, D) + h * (D / 16) + d0 / 16] = sb;
        if (lane == 0) *rsp = rs;
    }
}
