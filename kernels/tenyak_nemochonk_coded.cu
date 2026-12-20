// NemoChonk's lossless coded-weight decode kernels: the three-chunk shape
// launchers for 14-16 rows that the shared three-chunk kernels decline, the
// coded FP32 output head for those row counts, and the coded router/latent
// stacked projection whose arithmetic follows k_nemo_stacked_decode exactly.
// The coded layout and decoder are the shared ones (tenyak_coded_fmt.h,
// tenyak_coded_dec.cuh); the existing Qwen4 and Inkling kernels are untouched.
#define PDL_GROUP 128
#include "tenyak_api.h"
#include "ty_common.cuh"
#include "ty_stream.cuh"
#include "tenyak_pdl.cuh"
#include "tenyak_coded_dec.cuh"
#include "tenyak_coded_fmt.h"
#include "tenyak_skinny_coded_blocks.cuh"

namespace {

template <int M>
__global__ __launch_bounds__(256) void k_nemo_stacked_decode_coded(
    const bf16 *__restrict__ x, const uint8_t *__restrict__ cw,
    const uint4 *__restrict__ rawtab, uint32_t base4, float *__restrict__ router,
    bf16 *__restrict__ latent, int experts, int latent_n, int hidden, int ks, int nblk) {
    using namespace ty_coded;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 8 + warp;
    const int total = experts + latent_n;
    if (n >= total) return;
    const int chunks = hidden >> 3;
    const int T = hidden == 2304 || hidden == 3072 || hidden == 1536 || hidden == 768 ? 3 : 4;
    const int block_chunks = 32 * T;
    const int weights = block_chunks * 8;
    const int trailer = weights + weights / 2;
    const int block_bytes = trailer + 16;
    const int per = (chunks + ks - 1) / ks;
    const uint8_t *rowbase = cw + (size_t)n * ks * nblk * block_bytes;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
    for (int c = lane; c < chunks; c += 32) {
        const int s = c / per;
        const int local = c - s * per;
        const int q = local >> 5;
        const int b = q / T;
        const int t = q - b * T;
        const int pl = local & 31;
        const uint8_t *p = rowbase + ((size_t)s * nblk + b) * block_bytes;
        const uint2 low = *reinterpret_cast<const uint2 *>(p + 8 * (pl * T + t));
        const uint32_t code = *reinterpret_cast<const uint32_t *>(p + weights + 4 * (pl * T + t));
        const uint4 tr = *reinterpret_cast<const uint4 *>(p + trailer);
        uint4 wv;
        if (tr.x == RAW_FLAG) {
            wv = rawtab[(size_t)tr.y * block_chunks + pl * T + t];
        } else {
            wv = coded_decode8(low.x, low.y, code, base4);
            if (tr.x > 0) coded_patch(wv, tr.y, pl, t);
            if (tr.x > 1) coded_patch(wv, tr.z, pl, t);
            if (tr.x > 2) coded_patch(wv, tr.w, pl, t);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 xv = *reinterpret_cast<const uint4 *>(
                x + (size_t)m * hidden + c * 8);
            acc[m] = dot8(acc[m], wv, xv);
        }
    }
    if (n < experts) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float sum = ty_warp_sum(acc[m]);
            if (lane == 0) router[(size_t)m * experts + n] = sum;
        }
    } else {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float sum = ty_warp_sum(acc[m]);
            if (lane == 0)
                latent[(size_t)m * latent_n + (n - experts)] = ty_to_b(sum);
        }
    }
}

}  // namespace

extern "C" int ty_skinny_gemm_coded_extra(const void *x, const void *cw, const void *rawtab,
                                          int base, int ks, int nblk, void *y, int m, int n,
                                          int k, void *stream) {
    if (m < 14 || m > 16 || ks != 1 || ty_coded::chunks_per_lane(k) != 3) return 1;
    if (n < 1 || k < 8 || (k & 7) != 0 || base < 0 || base > 120) return 1;
    if ((((uintptr_t)x) | ((uintptr_t)cw) | ((uintptr_t)rawtab)) & 15) return 1;
    const int per = k >> 3;
    if (nblk != (per + 95) / 96) return 1;
    cudaStream_t s = (cudaStream_t)stream;
    cudaError_t e;
    switch (m) {
        case 14: e = launch_coded_blocks<14, 2, 1, 3, false>(x, cw, rawtab, base, y, n, k, nblk, 0.f, s); break;
        case 15: e = launch_coded_blocks<15, 2, 1, 3, false>(x, cw, rawtab, base, y, n, k, nblk, 0.f, s); break;
        default: e = launch_coded_blocks<16, 2, 1, 3, false>(x, cw, rawtab, base, y, n, k, nblk, 0.f, s); break;
    }
    return e == cudaSuccess ? 0 : -(int)e;
}

extern "C" int ty_nemo_lm_head_f32_coded_extra(const void *x, const void *cw,
                                               const void *rawtab, int base, int ks, int nblk,
                                               float *out, int m, int n, int k, float cap,
                                               void *stream) {
    if (m < 14 || m > 16 || ks != 1 || ty_coded::chunks_per_lane(k) != 3) return 1;
    if (n < 1 || k < 8 || (k & 7) != 0 || base < 0 || base > 120) return 1;
    if ((((uintptr_t)x) | ((uintptr_t)cw) | ((uintptr_t)rawtab)) & 15) return 1;
    const int per = k >> 3;
    if (nblk != (per + 95) / 96) return 1;
    cudaStream_t s = (cudaStream_t)stream;
    cudaError_t e;
    switch (m) {
        case 14: e = launch_coded_blocks<14, 2, 1, 3, true>(x, cw, rawtab, base, out, n, k, nblk, cap, s); break;
        case 15: e = launch_coded_blocks<15, 2, 1, 3, true>(x, cw, rawtab, base, out, n, k, nblk, cap, s); break;
        default: e = launch_coded_blocks<16, 2, 1, 3, true>(x, cw, rawtab, base, out, n, k, nblk, cap, s); break;
    }
    return e == cudaSuccess ? 0 : -(int)e;
}

extern "C" int ty_nemo_stacked_decode_coded(const void *x, const void *cw, const void *rawtab,
                                            int base, int ks, int nblk, float *router,
                                            void *latent, int rows, int experts, int latent_n,
                                            int hidden, void *stream) {
    if (rows <= 0 || rows > TY_ROW_INVARIANT_MAX_T) return -1;
    if (experts <= 0 || latent_n <= 0 || hidden <= 0 || (hidden % 8) != 0) return -1;
    if (ks < 1 || ks > 2 || base < 0 || base > 120) return -1;
    const int chunks = hidden >> 3;
    const int per = (chunks + ks - 1) / ks;
    const int block_chunks = 32 * ty_coded::chunks_per_lane(hidden);
    if (nblk != (per + block_chunks - 1) / block_chunks) return -1;
    if ((((uintptr_t)x) | ((uintptr_t)cw) | ((uintptr_t)rawtab)) & 15) return -1;
    const auto s = (cudaStream_t)stream;
    const dim3 grid(((experts + latent_n) + 7) / 8);
    const uint32_t base4 = (uint32_t)base * 0x01010101u;
    switch (rows) {
#define TY_NEMO_STACK_CODED_CASE(M)                                                     \
    case M:                                                                            \
        k_nemo_stacked_decode_coded<M><<<grid, 256, 0, s>>>(                            \
            (const bf16 *)x, (const uint8_t *)cw, (const uint4 *)rawtab, base4, router, \
            (bf16 *)latent, experts, latent_n, hidden, ks, nblk);                       \
        break;
        TY_NEMO_STACK_CODED_CASE(1) TY_NEMO_STACK_CODED_CASE(2)
        TY_NEMO_STACK_CODED_CASE(3) TY_NEMO_STACK_CODED_CASE(4)
        TY_NEMO_STACK_CODED_CASE(5) TY_NEMO_STACK_CODED_CASE(6)
        TY_NEMO_STACK_CODED_CASE(7) TY_NEMO_STACK_CODED_CASE(8)
        TY_NEMO_STACK_CODED_CASE(9) TY_NEMO_STACK_CODED_CASE(10)
        TY_NEMO_STACK_CODED_CASE(11) TY_NEMO_STACK_CODED_CASE(12)
        TY_NEMO_STACK_CODED_CASE(13) TY_NEMO_STACK_CODED_CASE(14)
        TY_NEMO_STACK_CODED_CASE(15)
    default:
        k_nemo_stacked_decode_coded<16><<<grid, 256, 0, s>>>(
            (const bf16 *)x, (const uint8_t *)cw, (const uint4 *)rawtab, base4, router,
            (bf16 *)latent, experts, latent_n, hidden, ks, nblk);
        break;
#undef TY_NEMO_STACK_CODED_CASE
    }
    return (int)cudaGetLastError();
}
