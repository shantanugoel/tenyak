// A coded block reader shared by Inkling's BF16 projections and its FP32
// softcapped LM head. The original four-chunk BF16 kernel stays in
// tenyak_skinny_coded.cuh.
#pragma once
#include <type_traits>
#include "tenyak_coded_dec.cuh"
#include "tenyak_coded_fmt.h"
#include "ty_stream.cuh"

namespace {

template <bool FP32>
using CodedOutput = std::conditional_t<FP32, float, __nv_bfloat16>;

__device__ __forceinline__ uint2 coded_load_low(const void *p, bool pre) {
    uint2 result;
    if (pre) {
        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                     : "=r"(result.x), "=r"(result.y) : "l"(p));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                     : "=r"(result.x), "=r"(result.y) : "l"(p));
    }
    return result;
}

__device__ __forceinline__ uint32_t coded_load_codes(const void *p, bool pre) {
    uint32_t result;
    if (pre) {
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(result) : "l"(p));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(result) : "l"(p));
    }
    return result;
}

template <bool FP32>
__device__ __forceinline__ CodedOutput<FP32> coded_output(float value, float cap) {
    if constexpr (FP32) {
        return cap > 0.0f ? cap * tanhf(value / cap) : value;
    } else {
        return __float2bfloat16_rn(value);
    }
}

template <int M, int R, int KS, int T, bool FP32>
__global__ void __launch_bounds__(128)
k_skinny_coded_blocks(const __nv_bfloat16 *__restrict__ x, const uint8_t *__restrict__ cw,
                      const uint4 *__restrict__ rawtab, uint32_t base4,
                      CodedOutput<FP32> *__restrict__ y, int n, int k, int nblk, float cap) {
    using namespace ty_coded;
    using F = BlockFormat<T>;
    constexpr int W = 4;
    constexpr int GROUPS = W / KS;
    __shared__ float part[KS > 1 ? W : 1][R * M];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int ks = warp % KS, row0 = (blockIdx.x * GROUPS + warp / KS) * R;
    const int chunks = k >> 3, per = (chunks + KS - 1) / KS;
    const int c0 = ks * per, c1 = min(chunks, c0 + per);
    float acc[R][M] = {};

    pdl_trigger();
    if (row0 >= n) pdl_wait_launder(x, y);
    if (row0 < n) {
        struct LaneBlock {
            uint2 low[T];
            uint32_t codes[T];
            uint4 trailer;
        };
        const uint8_t *weight_row[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            size_t slice = (size_t)min(row0 + r, n - 1) * KS + ks;
            weight_row[r] = cw + slice * nblk * F::Bytes;
        }

        auto load_block = [&](LaneBlock (&loaded)[R], int b, bool pre) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t *p = weight_row[r] + (size_t)b * F::Bytes;
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    int chunk = lane * T + t;
                    loaded[r].low[t] = coded_load_low(p + 8 * chunk, pre);
                    loaded[r].codes[t] = coded_load_codes(p + F::Weights + 4 * chunk, pre);
                }
                loaded[r].trailer = pre ? ld_pre(p + F::Trailer) : ld_stream(p + F::Trailer);
            }
        };

        LaneBlock loaded[R];
        load_block(loaded, 0, true);
        pdl_wait_launder(x, y, rawtab);
        const uint4 *xr = reinterpret_cast<const uint4 *>(x);
        for (int b = 0; b < nblk; ++b) {
            if (b > 0) load_block(loaded, b, false);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                int c = c0 + lane + 32 * (T * b + t);
                if (c >= c1) continue;
                uint4 wv[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    uint4 tr = loaded[r].trailer;
                    if (tr.x == RAW_FLAG) {
                        wv[r] = rawtab[(size_t)tr.y * F::Chunks + lane * T + t];
                    } else {
                        const uint2 low = loaded[r].low[t];
                        wv[r] = coded_decode8(low.x, low.y, loaded[r].codes[t], base4);
                        if (tr.x > 0) coded_patch(wv[r], tr.y, lane, t);
                        if (tr.x > 1) coded_patch(wv[r], tr.z, lane, t);
                        if (tr.x > 2) coded_patch(wv[r], tr.w, lane, t);
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    uint4 xv = __ldg(xr + (size_t)m * chunks + c);
#pragma unroll
                    for (int r = 0; r < R; ++r) acc[r][m] = dot8(acc[r][m], wv[r], xv);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = acc[r][m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_xor_sync(0xffffffffu, v, off);
            acc[r][m] = v;
        }

    if constexpr (KS == 1) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m)
                if (lane == r * M + m && row0 + r < n)
                    y[(size_t)m * n + row0 + r] = coded_output<FP32>(acc[r][m], cap);
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m)
                if (lane == r * M + m) part[warp][r * M + m] = acc[r][m];
        __syncthreads();
        if (ks == 0 && lane < R * M) {
            int r = lane / M, m = lane % M;
            float v = part[warp][lane];
#pragma unroll
            for (int j = 1; j < KS; ++j) v += part[warp + j][lane];
            if (row0 + r < n) y[(size_t)m * n + row0 + r] = coded_output<FP32>(v, cap);
        }
    }
}

template <int M, int R, int KS, int T, bool FP32>
cudaError_t launch_coded_blocks(const void *x, const void *cw, const void *rawtab, int base,
                                void *y, int n, int k, int nblk, float cap, cudaStream_t s) {
    const int rows_per_block = (4 / KS) * R;
    return launch_pdl(k_skinny_coded_blocks<M, R, KS, T, FP32>,
                      dim3((n + rows_per_block - 1) / rows_per_block), dim3(128), 0, s,
                      (const __nv_bfloat16 *)x, (const uint8_t *)cw, (const uint4 *)rawtab,
                      (uint32_t)base * 0x01010101u, (CodedOutput<FP32> *)y, n, k, nblk, cap);
}

}  // namespace
