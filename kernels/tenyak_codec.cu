// Device packer for the lossless 12-bit coded BF16 weight layout (#60), layout in
// tenyak_coded_fmt.h.  Every kernel here is deterministic: the packed bytes depend
// only on the weights, never on scheduling (integer atomics only count, and the
// overflow blocks get their raw-table slots in block order).
//
// Pipeline for one matrix W[n][k] (the Rust driver batches matrices so there are
// three host syncs per boot, not three per matrix):
//   ty_codec_hist       128-bin histogram of the exponent bits 7..1 (bits 14..8)
//                       -> the host picks `base`, the start of the best 8-wide window
//   ty_codec_encode     one warp per block: low bytes, codes, trailer; a block with
//                       more than 3 escapes is flagged raw and listed
//   ty_codec_raw_fill   after the host sorted the list: raw blocks into rawtab, in
//                       block order, and their slot index into the trailer
//   ty_codec_zero_trailers   negative control only (every escape count := 0)

#include <cuda_runtime.h>
#include <stdint.h>

#include "tenyak_api.h"
#include "tenyak_coded_fmt.h"

namespace {

constexpr int ENC_WARPS = 4;  // warps (= blocks of the matrix) per CTA

// ---- histogram of (bf16 >> 8) & 0x7f --------------------------------------------------------
__global__ void __launch_bounds__(256) k_codec_hist(const uint4 *__restrict__ w, size_t chunks,
                                                    unsigned long long *__restrict__ hist) {
    __shared__ unsigned sh[128];
    for (int i = threadIdx.x; i < 128; i += blockDim.x) sh[i] = 0;
    __syncthreads();
    for (size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x; c < chunks; c += (size_t)gridDim.x * blockDim.x) {
        uint4 v = w[c];
        uint32_t p[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            atomicAdd(&sh[(p[i] >> 8) & 0x7f], 1u);
            atomicAdd(&sh[(p[i] >> 24) & 0x7f], 1u);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 128; i += blockDim.x)
        if (sh[i]) atomicAdd(&hist[i], (unsigned long long)sh[i]);
}

// ---- encode: one warp per (row, K slice, block) ----------------------------------------------
__global__ void __launch_bounds__(ENC_WARPS * 32)
k_codec_encode(const uint4 *__restrict__ w, int n, int k, int ks_n, int nblk, int base,
               uint8_t *__restrict__ cw, unsigned long long *__restrict__ stats,
               int *__restrict__ ovf_list, int ovf_cap) {
    using namespace ty_coded;
    __shared__ uint32_t ents[ENC_WARPS][4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const size_t blk = (size_t)blockIdx.x * ENC_WARPS + warp;
    const size_t total = (size_t)n * ks_n * nblk;
    if (blk >= total) return;  // whole warp: no later __syncthreads
    const int b = (int)(blk % nblk);
    const size_t rs = blk / nblk;
    const int ks = (int)(rs % ks_n);
    const int row = (int)(rs / ks_n);
    const int chunks = k >> 3;
    const int per = (chunks + ks_n - 1) / ks_n;
    const int c0 = ks * per, c1 = min(chunks, c0 + per);
    uint8_t *out = cw + blk * BLK;

    if (lane < 4) ents[warp][lane] = 0;
    uint32_t le[3] = {0, 0, 0};
    int ln = 0;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int c = c0 + lane + 32 * (4 * b + t);
        uint32_t lw0 = 0, lw1 = 0, code = 0;
        if (c < c1) {
            const uint4 v = w[(size_t)row * chunks + c];
            const uint32_t p[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t u = (p[e >> 1] >> ((e & 1) * 16)) & 0xffffu;
                const uint32_t lo = u & 0xffu, hb = u >> 8;
                const int s = (int)(hb >> 7), e7 = (int)(hb & 0x7f), o = e7 - base;
                const int oc = min(7, max(0, o));
                if (e < 4) lw0 |= lo << (8 * e); else lw1 |= lo << (8 * (e - 4));
                code |= (uint32_t)((s << 3) | oc) << (8 * (e & 3) + 4 * (e >> 2));
                if (o < 0 || o > 7) {
                    if (ln < 3) le[ln] = ((uint32_t)((lane << 5) | (t << 3) | e) << 8) | hb;
                    ++ln;
                }
            }
        }
        *reinterpret_cast<uint2 *>(out + lane * 32 + t * 8) = make_uint2(lw0, lw1);
        *reinterpret_cast<uint32_t *>(out + 1024 + lane * 16 + t * 4) = code;
    }
    // warp-wide, lane-ordered placement of the first three escapes
    int incl = ln;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int v = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) incl += v;
    }
    const int total_esc = __shfl_sync(0xffffffffu, incl, 31);
    const int off = incl - ln;
    __syncwarp();
    for (int i = 0; i < ln && i < 3; ++i)
        if (off + i < 3) ents[warp][1 + off + i] = le[i];
    __syncwarp();
    if (lane == 0) {
        uint4 tr;
        if (total_esc > MAX_ESC) {
            tr = make_uint4(RAW_FLAG, 0, 0, 0);
            const unsigned long long slot = atomicAdd(&stats[2], 1ull);
            if (slot < (unsigned long long)ovf_cap) ovf_list[slot] = (int)blk;
        } else {
            tr = make_uint4((uint32_t)total_esc, ents[warp][1], ents[warp][2], ents[warp][3]);
        }
        *reinterpret_cast<uint4 *>(out + TRAILER_OFF) = tr;
        if (total_esc > 0) {
            atomicAdd(&stats[0], (unsigned long long)total_esc);
            atomicAdd(&stats[1], 1ull);
        }
    }
}

// ---- raw blocks: one warp per listed block -----------------------------------------------------
__global__ void __launch_bounds__(ENC_WARPS * 32)
k_codec_raw_fill(const uint4 *__restrict__ w, int n, int k, int ks_n, int nblk,
                 uint8_t *__restrict__ cw, uint4 *__restrict__ rawtab,
                 const int *__restrict__ ovf_sorted, int count) {
    using namespace ty_coded;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int i = blockIdx.x * ENC_WARPS + warp;
    if (i >= count) return;
    const size_t blk = (size_t)ovf_sorted[i];
    const int b = (int)(blk % nblk);
    const size_t rs = blk / nblk;
    const int ks = (int)(rs % ks_n);
    const int row = (int)(rs / ks_n);
    const int chunks = k >> 3;
    const int per = (chunks + ks_n - 1) / ks_n;
    const int c0 = ks * per, c1 = min(chunks, c0 + per);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int c = c0 + lane + 32 * (4 * b + t);
        uint4 v = make_uint4(0, 0, 0, 0);
        if (c < c1) v = w[(size_t)row * chunks + c];
        rawtab[(size_t)i * BLK_CHUNKS + lane * 4 + t] = v;
    }
    if (lane == 0) *reinterpret_cast<uint32_t *>(cw + blk * BLK + TRAILER_OFF + 4) = (uint32_t)i;
}

__global__ void k_codec_zero_trailers(uint8_t *__restrict__ cw, size_t nblocks) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nblocks) *reinterpret_cast<uint32_t *>(cw + i * ty_coded::BLK + ty_coded::TRAILER_OFF) = 0u;
}

template <int T>
__global__ void __launch_bounds__(ENC_WARPS * 32)
k_codec_encode_small(const uint4 *__restrict__ w, int n, int k, int ks_n, int nblk, int base,
               uint8_t *__restrict__ cw, unsigned long long *__restrict__ stats,
               int *__restrict__ ovf_list, int ovf_cap) {
    using namespace ty_coded;
    using F = BlockFormat<T>;
    __shared__ uint32_t ents[ENC_WARPS][4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const size_t blk = (size_t)blockIdx.x * ENC_WARPS + warp;
    const size_t total = (size_t)n * ks_n * nblk;
    if (blk >= total) return;  // whole warp: no later __syncthreads
    const int b = (int)(blk % nblk);
    const size_t rs = blk / nblk;
    const int ks = (int)(rs % ks_n);
    const int row = (int)(rs / ks_n);
    const int chunks = k >> 3;
    const int per = (chunks + ks_n - 1) / ks_n;
    const int c0 = ks * per, c1 = min(chunks, c0 + per);
    uint8_t *out = cw + blk * F::Bytes;

    if (lane < 4) ents[warp][lane] = 0;
    uint32_t le[3] = {0, 0, 0};
    int ln = 0;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const int c = c0 + lane + 32 * (T * b + t);
        uint32_t lw0 = 0, lw1 = 0, code = 0;
        if (c < c1) {
            const uint4 v = w[(size_t)row * chunks + c];
            const uint32_t p[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t u = (p[e >> 1] >> ((e & 1) * 16)) & 0xffffu;
                const uint32_t lo = u & 0xffu, hb = u >> 8;
                const int s = (int)(hb >> 7), e7 = (int)(hb & 0x7f), o = e7 - base;
                const int oc = min(7, max(0, o));
                if (e < 4) lw0 |= lo << (8 * e); else lw1 |= lo << (8 * (e - 4));
                code |= (uint32_t)((s << 3) | oc) << (8 * (e & 3) + 4 * (e >> 2));
                if (o < 0 || o > 7) {
                    if (ln < 3) le[ln] = ((uint32_t)((lane << 5) | (t << 3) | e) << 8) | hb;
                    ++ln;
                }
            }
        }
        *reinterpret_cast<uint2 *>(out + lane * T * 8 + t * 8) = make_uint2(lw0, lw1);
        *reinterpret_cast<uint32_t *>(out + F::Weights + lane * T * 4 + t * 4) = code;
    }
    // warp-wide, lane-ordered placement of the first three escapes
    int incl = ln;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int v = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) incl += v;
    }
    const int total_esc = __shfl_sync(0xffffffffu, incl, 31);
    const int off = incl - ln;
    __syncwarp();
    for (int i = 0; i < ln && i < 3; ++i)
        if (off + i < 3) ents[warp][1 + off + i] = le[i];
    __syncwarp();
    if (lane == 0) {
        uint4 tr;
        if (total_esc > MAX_ESC) {
            tr = make_uint4(RAW_FLAG, 0, 0, 0);
            const unsigned long long slot = atomicAdd(&stats[2], 1ull);
            if (slot < (unsigned long long)ovf_cap) ovf_list[slot] = (int)blk;
        } else {
            tr = make_uint4((uint32_t)total_esc, ents[warp][1], ents[warp][2], ents[warp][3]);
        }
        *reinterpret_cast<uint4 *>(out + F::Trailer) = tr;
        if (total_esc > 0) {
            atomicAdd(&stats[0], (unsigned long long)total_esc);
            atomicAdd(&stats[1], 1ull);
        }
    }
}

// ---- raw blocks: one warp per listed block -----------------------------------------------------
template <int T>
__global__ void __launch_bounds__(ENC_WARPS * 32)
k_codec_raw_fill_small(const uint4 *__restrict__ w, int n, int k, int ks_n, int nblk,
                 uint8_t *__restrict__ cw, uint4 *__restrict__ rawtab,
                 const int *__restrict__ ovf_sorted, int count) {
    using namespace ty_coded;
    using F = BlockFormat<T>;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int i = blockIdx.x * ENC_WARPS + warp;
    if (i >= count) return;
    const size_t blk = (size_t)ovf_sorted[i];
    const int b = (int)(blk % nblk);
    const size_t rs = blk / nblk;
    const int ks = (int)(rs % ks_n);
    const int row = (int)(rs / ks_n);
    const int chunks = k >> 3;
    const int per = (chunks + ks_n - 1) / ks_n;
    const int c0 = ks * per, c1 = min(chunks, c0 + per);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const int c = c0 + lane + 32 * (T * b + t);
        uint4 v = make_uint4(0, 0, 0, 0);
        if (c < c1) v = w[(size_t)row * chunks + c];
        rawtab[(size_t)i * F::Chunks + lane * T + t] = v;
    }
    if (lane == 0) *reinterpret_cast<uint32_t *>(cw + blk * F::Bytes + F::Trailer + 4) = (uint32_t)i;
}

template <int T>
__global__ void k_codec_zero_trailers_small(uint8_t *__restrict__ cw, size_t nblocks) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nblocks) *reinterpret_cast<uint32_t *>(cw + i * ty_coded::BlockFormat<T>::Bytes + ty_coded::BlockFormat<T>::Trailer) = 0u;
}

inline int codec_status() {
    cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : -(int)e;
}

}  // namespace

extern "C" int ty_codec_hist(const void *w, size_t count, unsigned long long *hist, void *stream) {
    if (count == 0 || (count & 7) != 0 || (((uintptr_t)w) & 15)) return 1;
    const size_t chunks = count >> 3;
    size_t blocks = (chunks + 255) / 256;
    if (blocks > 1024) blocks = 1024;
    k_codec_hist<<<(unsigned)blocks, 256, 0, (cudaStream_t)stream>>>((const uint4 *)w, chunks, hist);
    return codec_status();
}

extern "C" int ty_codec_encode(const void *w, int n, int k, int ks, int nblk, int base, void *cw,
                               unsigned long long *stats, int *ovf_list, int ovf_cap, void *stream) {
    if (n < 1 || k < 8 || (k & 7) || ks < 1 || ks > 4 || nblk < 1 || base < 0 || base > 120) return 1;
    if ((((uintptr_t)w) | ((uintptr_t)cw)) & 15) return 1;
    const size_t total = (size_t)n * ks * nblk;
    if (ty_coded::chunks_per_lane(k) != 4) {
        k_codec_encode_small<ty_coded::chunks_per_lane(2304)><<<(unsigned)((total + ENC_WARPS - 1) / ENC_WARPS), ENC_WARPS * 32, 0, (cudaStream_t)stream>>>(
            (const uint4 *)w, n, k, ks, nblk, base, (uint8_t *)cw, stats, ovf_list, ovf_cap);
    } else {
        k_codec_encode<<<(unsigned)((total + ENC_WARPS - 1) / ENC_WARPS), ENC_WARPS * 32, 0, (cudaStream_t)stream>>>(
            (const uint4 *)w, n, k, ks, nblk, base, (uint8_t *)cw, stats, ovf_list, ovf_cap);
    }
    return codec_status();
}

extern "C" int ty_codec_raw_fill(const void *w, int n, int k, int ks, int nblk, void *cw, void *rawtab,
                                 const int *ovf_sorted, int count, void *stream) {
    if (count < 0 || n < 1 || k < 8 || (k & 7) || ks < 1 || ks > 4 || nblk < 1) return 1;
    if (count == 0) return 0;
    if ((((uintptr_t)w) | ((uintptr_t)cw) | ((uintptr_t)rawtab)) & 15) return 1;
    if (ty_coded::chunks_per_lane(k) != 4) {
        k_codec_raw_fill_small<ty_coded::chunks_per_lane(2304)><<<(unsigned)((count + ENC_WARPS - 1) / ENC_WARPS), ENC_WARPS * 32, 0, (cudaStream_t)stream>>>(
            (const uint4 *)w, n, k, ks, nblk, (uint8_t *)cw, (uint4 *)rawtab, ovf_sorted, count);
    } else {
        k_codec_raw_fill<<<(unsigned)((count + ENC_WARPS - 1) / ENC_WARPS), ENC_WARPS * 32, 0, (cudaStream_t)stream>>>(
            (const uint4 *)w, n, k, ks, nblk, (uint8_t *)cw, (uint4 *)rawtab, ovf_sorted, count);
    }
    return codec_status();
}

extern "C" int ty_codec_zero_trailers(void *cw, size_t nblocks, int k, void *stream) {
    if (nblocks == 0) return 0;
    const unsigned grid = (unsigned)((nblocks + 255) / 256);
    if (ty_coded::chunks_per_lane(k) != 4) {
        k_codec_zero_trailers_small<ty_coded::chunks_per_lane(2304)><<<grid, 256, 0, (cudaStream_t)stream>>>(
            (uint8_t *)cw, nblocks);
    } else {
        k_codec_zero_trailers<<<grid, 256, 0, (cudaStream_t)stream>>>((uint8_t *)cw, nblocks);
    }
    return codec_status();
}
