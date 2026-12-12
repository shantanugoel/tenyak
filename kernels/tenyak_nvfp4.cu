// tenyak NVFP4 KV-cache quantisation kernels (phase 1: kernels + measurement).
//
// This is a KV *cache* format, not weight quantisation: the engine's weights
// stay bf16. What is quantised here is the 20,480 B/token QSA KV cache
// (10 full-attention layers x 2 KV heads x 256 head_dim x 2 for K and V).
//
// ---------------------------------------------------------------------------
// Format
// ---------------------------------------------------------------------------
// Per micro-block of BLK (16 by default) consecutive elements along head_dim:
//
//   amax  = max |x_i| over the block
//   s     = amax / 6                 (6 = E2M1 max representable magnitude)
//   s_q   = round_to_scale_dtype(s)  (E4M3 by default; fp16 / bf16 measured as
//                                     the 2 B/block alternatives)
//   v_i   = x_i / (s_q * g)          (g = optional per-tensor fp32 scale, 1.0)
//   code  = RNE_E2M1(v_i)            (4 bits, round-to-nearest-even, saturating)
//   x_i ~= E2M1_VALUE[code] * s_q * g
//
// E2M1 (1 sign, 2 exponent, 1 mantissa) magnitudes, code = sign<<3 | mag:
//
//   mag:      0     1     2     3     4     5     6     7
//   value:   0.0   0.5   1.0   1.5   2.0   3.0   4.0   6.0
//
// Rounding is round-to-nearest-even *on the E2M1 grid*, so the decision
// boundaries are the grid midpoints 0.25 0.75 1.25 1.75 2.5 3.5 5.0 with the
// tie going to the code whose mantissa bit is 0:
//
//   |v| <= 0.25 -> 0     |v| <= 1.25 -> 1.0   |v| <= 2.5 -> 2.0   |v| <= 5.0 -> 4.0
//   |v| <  0.75 -> 0.5   |v| <  1.75 -> 1.5   |v| <  3.5 -> 3.0   |v| >  5.0 -> 6.0
//
// `cvt.rn.satfinite.e2m1x2.f32` implements exactly this, but it is *not*
// available on `.target sm_121` (only on `sm_121a`, which the project does not
// build for) -- see kernels/tests/test_nvfp4_mma.cu, which cross-checks the
// software path below against the hardware instruction bit for bit.
//
// ---------------------------------------------------------------------------
// Layout (what a later attention kernel wants)
// ---------------------------------------------------------------------------
// The bf16 cache is [slot, max_len, nkv, head_dim] per layer, so one token's
// K row is nkv*head_dim contiguous bf16. The quantised cache keeps that shape
// and splits each row into two structure-of-arrays planes:
//
//   q  u8  [slot, max_len, nkv, head_dim/2]   two E2M1 nibbles per byte,
//                                             low nibble = even element
//   s  u8  [slot, max_len, nkv, head_dim/BLK] one E4M3 micro-scale per BLK
//
// Bytes per (token, head) = head_dim/2 + head_dim/BLK = 128 + 16 = 144 for
// head_dim 256, BLK 16.  16 B-aligned, so a row of `q` is eight 16 B loads and
// a row of `s` is exactly one 16 B load.  The current attention kernel
// (k_qsa_attn) gives each warp lane head_dim/32 = 8 contiguous dims, which lies
// inside one micro-block for BLK >= 8, so a phase-2 dequantise-to-shared-memory
// step needs 4 B of nibbles per lane plus one shared scale byte per lane pair.
// An interleaved (8 B values + 1 B scale) layout would save a load but breaks
// 16 B vector alignment (9 B stride), so the split planes win.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include "tenyak_api.h"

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

// ------------------------------------------------------------ E2M1 (FP4)

// Magnitude of an E2M1 code (3-bit magnitude field): 0 0.5 1 1.5 2 3 4 6.
// Computed rather than table-loaded so the dequantise loop needs no constant
// memory access; exact for every code.  `code` is the full 4-bit code, sign in
// bit 3.
__device__ __forceinline__ float e2m1_value(uint32_t code) {
    const uint32_t m = code & 7u;
    const float mag = (m < 2u) ? (m ? 0.5f : 0.f)
                               : ldexpf(1.f + 0.5f * (float)(m & 1u), (int)(m >> 1) - 1);
    return (code & 8u) ? -mag : mag;
}

// Round-to-nearest-even onto the E2M1 grid, saturating. Returns a 4-bit code.
// NaN maps to +MAXNORM (7), matching cvt.rn.satfinite.e2m1x2.f32.
__device__ __forceinline__ uint32_t e2m1_code(float v) {
    if (v != v) return 7u;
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

// ------------------------------------------------------------ E4M3 (FP8)

// fp32 -> E4M3 (OCP E4M3FN: 1 sign, 4 exp bias 7, 3 mantissa, no inf, max 448,
// min subnormal 2^-9), round-to-nearest-even, saturating.
__device__ __forceinline__ uint8_t f32_to_e4m3(float x) {
    const uint32_t b = __float_as_uint(x);
    const uint8_t sign = (uint8_t)(b >> 31);
    const float ax = fabsf(x);
    if (ax == 0.f) return (uint8_t)(sign << 7);
    // NaN canonicalises to +NaN (0x7f), which is what
    // cvt.rn.satfinite.e4m3x2.f32 does; see kernels/tests/test_nvfp4_mma.cu.
    if (ax != ax) return 0x7fu;
    if (!(ax <= 448.f)) return (uint8_t)((sign << 7) | 0x7eu);
    if (ax < 0.015625f) {
        // Subnormal region: grid step 2^-9.  rintf is round-to-nearest-even.
        // q in [0, 8]; 8 is the smallest normal and encodes as 0x08, which is
        // numerically contiguous with the subnormal codes.
        const int q = (int)rintf(ax * 512.f);
        return (uint8_t)((sign << 7) | (uint8_t)q);
    }
    int e;
    const float m = frexpf(ax, &e);   // ax = m * 2^e, m in [0.5, 1)
    const float f = m * 2.f;          // [1, 2)
    int ri = (int)rintf(f * 8.f);     // [8, 16], RNE
    int ex = e - 1;                   // unbiased exponent of f
    if (ri == 16) { ri = 8; ex += 1; }
    if (ex > 8) return (uint8_t)((sign << 7) | 0x7eu);
    const int eb = ex + 7;
    return (uint8_t)((sign << 7) | (uint8_t)(eb << 3) | (uint8_t)(ri - 8));
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t v) {
    const uint32_t sign = (v >> 7) & 1u;
    const int e = (v >> 3) & 0xf;
    const int m = v & 7;
    float val;
    if (e == 0) val = (float)m * (1.f / 512.f);
    else if (e == 15 && m == 7) val = __int_as_float(0x7fc00000);
    else val = ldexpf(1.f + (float)m * 0.125f, e - 7);
    return sign ? -val : val;
}

// ------------------------------------------------------------------ quantize

// One thread per micro-block of BLK elements.  `shift` is log2(blocks per row)
// when that is a power of two (always true for head_dim 256 and BLK in
// {8, 16, 32}); -1 falls back to an integer divide.
template <int BLK, int SDT>
__global__ void k_nvfp4_quantize(const bf16 *__restrict__ x,
                                 uint8_t *__restrict__ q, void *__restrict__ s,
                                 size_t nblocks, int dim, int bpr, int shift,
                                 float g) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x; b < nblocks;
         b += stride) {
        const size_t row = (shift >= 0) ? (b >> shift) : (b / (size_t)bpr);
        const size_t bi = (shift >= 0) ? (b & ((size_t)bpr - 1)) : (b - row * (size_t)bpr);
        const bf16 *xr = x + row * (size_t)dim + bi * BLK;

        // Vector load: BLK bf16 = BLK*2 bytes = BLK/8 x 16 B.  `dim` is a
        // multiple of 8 in every layout we use, so this is 16 B aligned.
        bf16 tmp[BLK];
#pragma unroll
        for (int k = 0; k < BLK / 8; ++k)
            ((uint4 *)tmp)[k] = ((const uint4 *)xr)[k];

        float v[BLK];
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < BLK; ++i) {
            v[i] = to_f(tmp[i]);
            amax = fmaxf(amax, fabsf(v[i]));
        }

        // s = amax / 6, rounded to the scale dtype.  `g` divides *before* the
        // rounding, so the stored scale stays in the dtype's normal range and
        // the effective scale is decode(s_q) * g ~= amax / 6.
        //
        // A zero scale would make the divide below produce NaN, so clamp to the
        // smallest positive subnormal: values below 0.25 * s then quantise to
        // 0, which is the honest answer for a block whose amax underflows the
        // scale dtype even after `g`.
        const float s_raw = amax / (6.f * g);
        float s_eff;
        if (SDT == 0) {
            uint8_t c = f32_to_e4m3(s_raw);
            if (c == 0) c = 1;
            ((uint8_t *)s)[b] = c;
            s_eff = e4m3_to_f32(c) * g;
        } else if (SDT == 1) {
            uint16_t h = __half_as_ushort(__float2half(s_raw));
            if (h == 0) h = 1;
            ((uint16_t *)s)[b] = h;
            s_eff = __half2float(__ushort_as_half(h)) * g;
        } else {
            uint16_t h = __bfloat16_as_ushort(to_b(s_raw));
            if (h == 0) h = 1;
            ((uint16_t *)s)[b] = h;
            s_eff = __bfloat162float(__ushort_as_bfloat16(h)) * g;
        }

        // Two nibbles per byte, low nibble = even element.
        uint8_t packed[BLK / 2];
#pragma unroll
        for (int i = 0; i < BLK; i += 2) {
            const uint32_t lo = e2m1_code(v[i] / s_eff);
            const uint32_t hi = e2m1_code(v[i + 1] / s_eff);
            packed[i / 2] = (uint8_t)(lo | (hi << 4));
        }
        uint8_t *qr = q + row * (size_t)(dim / 2) + bi * (BLK / 2);
        // BLK/2 bytes, written 4 at a time (BLK >= 8).
#pragma unroll
        for (int k = 0; k < BLK / 8; ++k)
            ((uint32_t *)qr)[k] = ((const uint32_t *)packed)[k];
    }
}

// ---------------------------------------------------------------- dequantize

template <int BLK, int SDT>
__global__ void k_nvfp4_dequantize(const uint8_t *__restrict__ q,
                                   const void *__restrict__ s,
                                   bf16 *__restrict__ out, size_t nblocks,
                                   int dim, int bpr, int shift, float g) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x; b < nblocks;
         b += stride) {
        const size_t row = (shift >= 0) ? (b >> shift) : (b / (size_t)bpr);
        const size_t bi = (shift >= 0) ? (b & ((size_t)bpr - 1)) : (b - row * (size_t)bpr);
        const uint8_t *qr = q + row * (size_t)(dim / 2) + bi * (BLK / 2);
        bf16 *orow = out + row * (size_t)dim + bi * BLK;
        bf16 tmp[BLK];

        float s_eff;
        if (SDT == 0) s_eff = e4m3_to_f32(((const uint8_t *)s)[b]) * g;
        else if (SDT == 1) s_eff = __half2float(__ushort_as_half(((const uint16_t *)s)[b])) * g;
        else s_eff = __bfloat162float(__ushort_as_bfloat16(((const uint16_t *)s)[b])) * g;

#pragma unroll
        for (int i = 0; i < BLK; i += 2) {
            const uint8_t byte = qr[i / 2];
            // E2M1 value x E4M3 value needs 4 mantissa bits, so the product is
            // exact in bf16 (8 mantissa bits) -- no second rounding.
            tmp[i] = to_b(e2m1_value(byte & 0xfu) * s_eff);
            tmp[i + 1] = to_b(e2m1_value((byte >> 4) & 0xfu) * s_eff);
        }
        // Vector store, 16 B at a time: 16 separate 2 B stores per thread cost
        // about 4x the achievable bandwidth.
#pragma unroll
        for (int k = 0; k < BLK / 8; ++k) ((uint4 *)orow)[k] = ((const uint4 *)tmp)[k];
    }
}

// ------------------------------------------------------------------ dispatch

static inline int ilog2_exact(size_t v) {
    int s = 0;
    while (((size_t)1 << s) < v) ++s;
    return (((size_t)1 << s) == v) ? s : -1;
}

// `scale_dtype`: 0 = E4M3 (the NVFP4 convention, 1 B/block), 1 = fp16
// (2 B/block), 2 = bf16 (2 B/block).  `blk` must be 8, 16 or 32 and `dim` a
// multiple of it.
extern "C" int ty_nvfp4_quantize(const void *x, void *q, void *s, size_t rows,
                                 int dim, int blk, int scale_dtype,
                                 float global_scale, void *stream) {
    if (blk <= 0 || dim <= 0 || dim % blk != 0) return -1;
    const int bpr = dim / blk;
    const size_t nblocks = rows * (size_t)bpr;
    if (nblocks == 0) return 0;
    const int shift = ilog2_exact((size_t)bpr);
    const int threads = 256;
    long long want = (long long)((nblocks + threads - 1) / threads);
    const int blocks = (int)(want > 65535 ? 65535 : want);
    const cudaStream_t st = (cudaStream_t)stream;
#define TY_Q(B, S)                                                             \
    k_nvfp4_quantize<B, S><<<blocks, threads, 0, st>>>(                        \
        (const bf16 *)x, (uint8_t *)q, s, nblocks, dim, bpr, shift, global_scale)
    switch (scale_dtype * 4 + (blk == 8 ? 0 : (blk == 16 ? 1 : 2))) {
        case 0: TY_Q(8, 0); break;
        case 1: TY_Q(16, 0); break;
        case 2: TY_Q(32, 0); break;
        case 4: TY_Q(8, 1); break;
        case 5: TY_Q(16, 1); break;
        case 6: TY_Q(32, 1); break;
        case 8: TY_Q(8, 2); break;
        case 9: TY_Q(16, 2); break;
        case 10: TY_Q(32, 2); break;
        default: return -2;
    }
#undef TY_Q
    TY_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int ty_nvfp4_dequantize(const void *q, const void *s, void *out,
                                   size_t rows, int dim, int blk,
                                   int scale_dtype, float global_scale,
                                   void *stream) {
    if (blk <= 0 || dim <= 0 || dim % blk != 0) return -1;
    const int bpr = dim / blk;
    const size_t nblocks = rows * (size_t)bpr;
    if (nblocks == 0) return 0;
    const int shift = ilog2_exact((size_t)bpr);
    const int threads = 256;
    long long want = (long long)((nblocks + threads - 1) / threads);
    const int blocks = (int)(want > 65535 ? 65535 : want);
    const cudaStream_t st = (cudaStream_t)stream;
#define TY_D(B, S)                                                             \
    k_nvfp4_dequantize<B, S><<<blocks, threads, 0, st>>>(                      \
        (const uint8_t *)q, s, (bf16 *)out, nblocks, dim, bpr, shift, global_scale)
    switch (scale_dtype * 4 + (blk == 8 ? 0 : (blk == 16 ? 1 : 2))) {
        case 0: TY_D(8, 0); break;
        case 1: TY_D(16, 0); break;
        case 2: TY_D(32, 0); break;
        case 4: TY_D(8, 1); break;
        case 5: TY_D(16, 1); break;
        case 6: TY_D(32, 1); break;
        case 8: TY_D(8, 2); break;
        case 9: TY_D(16, 2); break;
        case 10: TY_D(32, 2); break;
        default: return -2;
    }
#undef TY_D
    TY_CHECK(cudaGetLastError());
    return 0;
}

// Bytes a quantised cache of `rows` rows x `dim` elements occupies, so the host
// never has to restate the layout arithmetic.
extern "C" size_t ty_nvfp4_bytes(size_t rows, int dim, int blk, int scale_dtype) {
    return rows * (size_t)(dim / 2) + rows * (size_t)(dim / blk) * (scale_dtype == 0 ? 1u : 2u);
}
