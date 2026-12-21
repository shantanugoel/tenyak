// Certified INT8 screens for NemoChonk's output head.
//
// The head is read once per decode step (1.22 GB in the lossless coded
// format).  The screen streams a 1-byte-per-weight copy (0.81 GB) with a
// per-row scale and a certified error bound, produces a certified lower and
// upper logit interval for every vocabulary row, keeps every row that can still
// be the argmax (ties included), and rescores only those rows with the exact
// BF16 head arithmetic.  If the interval math cannot be certified (non-finite
// inputs, too many survivors), the caller falls back to the full head.
//
// This is exact for greedy selection: the true argmax row is always among the
// survivors, and the rescore reproduces the full head's per-row fmaf chain and
// butterfly order bit for bit.
#include "tenyak_api.h"
#include "ty_common.cuh"
#include "ty_stream.cuh"
#include <math_constants.h>
#include <stdint.h>

namespace {
constexpr int ScreenRowsMax = 16;
constexpr int WarpsPerBlock = 8;
constexpr int Threads = WarpsPerBlock * 32;
// Must match `head::SCREEN_CAP` in Rust.
constexpr int ScreenCap = 4096;

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// One block quantises one vocab row: per-row scale = amax/127, signed 8-bit
// codes, and `err` = an upper bound on max_j |w_j - scale * q_j| (computed in
// double from the exact bf16 weights and the stored fp32 scale).
__global__ __launch_bounds__(256) void k_nemo_screen_quantize(
    const bf16 *__restrict__ w, int8_t *__restrict__ q, float *__restrict__ scale,
    float *__restrict__ err, int vocab, int hidden) {
    const int row = blockIdx.x;
    if (row >= vocab) return;
    const bf16 *wr = w + (size_t)row * hidden;
    int8_t *qr = q + (size_t)row * hidden;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    float amax = 0.f;
    for (int j = tid; j < hidden; j += 256) amax = fmaxf(amax, fabsf(ty_to_f(wr[j])));
    amax = warp_max_f32(amax);
    __shared__ float red[WarpsPerBlock];
    if (lane == 0) red[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float v = lane < WarpsPerBlock ? red[lane] : 0.f;
        v = warp_max_f32(v);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float am = red[0];
    const float sc = am / 127.f;
    const double sd = (double)sc;
    float local_err = 0.f;
    for (int j = tid; j < hidden; j += 256) {
        const double wd = (double)ty_to_f(wr[j]);
        double qd = sd > 0.0 ? rint(wd / sd) : 0.0;
        if (qd > 127.0) qd = 127.0;
        if (qd < -127.0) qd = -127.0;
        const int qi = (int)qd;
        qr[j] = (int8_t)qi;
        const double d = fabs(wd - sd * (double)qi);
        if (d > (double)local_err) {
            // round each thread's max up before the block max
            local_err = __double2float_ru(d * (1.0 + 1e-12) + 1e-300);
        }
    }
    local_err = warp_max_f32(local_err);
    __syncthreads();
    if (lane == 0) red[warp] = local_err;
    __syncthreads();
    if (warp == 0) {
        float v = lane < WarpsPerBlock ? red[lane] : 0.f;
        v = warp_max_f32(v);
        if (lane == 0) {
            scale[row] = sc;
            err[row] = v;
        }
    }
}

// L1 norm of each hidden row (upper-bounded, fp32 rounded up).
__global__ __launch_bounds__(256) void k_nemo_screen_l1(const bf16 *__restrict__ x,
                                                        float *__restrict__ l1, int rows,
                                                        int hidden) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ double part[256];
    const bf16 *xr = x + (size_t)row * hidden;
    double s = 0.0;
    for (int j = threadIdx.x; j < hidden; j += 256) s += fabs((double)ty_to_f(xr[j]));
    part[threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        double total = 0.0;
        for (int i = 0; i < 256; ++i) total += part[i];
        l1[row] = __double2float_ru(total * (1.0 + 1e-12) + 1e-300);
    }
}

// One warp per vocab row.  Reads the 1-byte screen copy and writes certified
// [lower, upper] logit intervals for every hidden row.
__global__ __launch_bounds__(256) void k_nemo_screen_score(
    const bf16 *__restrict__ x, const int8_t *__restrict__ q,
    const float *__restrict__ scale, const float *__restrict__ err,
    const float *__restrict__ l1, float *__restrict__ lo_out, float *__restrict__ hi_out,
    float *__restrict__ block_max, int rows, int hidden, int vocab, int nblocks) {
    __shared__ float sL[WarpsPerBlock][ScreenRowsMax];
    const int tid = threadIdx.x;
    for (int i = tid; i < WarpsPerBlock * ScreenRowsMax; i += blockDim.x)
        ((float *)sL)[i] = -CUDART_INF_F;
    __syncthreads();
    const int lane = tid & 31, warp = tid >> 5;
    const int r = blockIdx.x * WarpsPerBlock + warp;
    if (r < vocab) {
        const int8_t *qr = q + (size_t)r * hidden;
        float sums[ScreenRowsMax];
        for (int m = 0; m < rows; ++m) sums[m] = 0.f;
        const int nchunks = hidden >> 4;
        for (int c = lane; c < nchunks; c += 32) {
            const uint4 qv = ld_stream(qr + (size_t)c * 16);
            const int8_t *qb = reinterpret_cast<const int8_t *>(&qv);
            float qf[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) qf[i] = (float)qb[i];
            for (int m = 0; m < rows; ++m) {
                const bf16 *xb = x + (size_t)m * hidden + (size_t)c * 16;
                const uint4 x0 = __ldg(reinterpret_cast<const uint4 *>(xb));
                const uint4 x1 = __ldg(reinterpret_cast<const uint4 *>(xb + 8));
                const uint32_t *xw0 = reinterpret_cast<const uint32_t *>(&x0);
                const uint32_t *xw1 = reinterpret_cast<const uint32_t *>(&x1);
                float acc = sums[m];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&xw0[i]));
                    acc = fmaf(f.x, qf[2 * i], acc);
                    acc = fmaf(f.y, qf[2 * i + 1], acc);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&xw1[i]));
                    acc = fmaf(f.x, qf[8 + 2 * i], acc);
                    acc = fmaf(f.y, qf[8 + 2 * i + 1], acc);
                }
                sums[m] = acc;
            }
        }
        for (int m = 0; m < rows; ++m) sums[m] = ty_warp_sum(sums[m]);
        if (lane < rows) {
            const int m = lane;
            float c = sums[m] * scale[r];
            const float l1v = l1[m];
            const float er = err[r];
            const float am = scale[r] * 127.f;
            float lo, hi;
            if (!(l1v >= 0.f) || !isfinite(l1v) || !isfinite(c) || !isfinite(er) || !isfinite(am)) {
                lo = -CUDART_INF_F;
                hi = CUDART_INF_F;
            } else {
                // Bound the quantization error (er) plus both the screen's and
                // the exact head's fp32 summation rounding.  K=hidden, u=2^-24;
                // 0.001 is > 5x the worst-case 2*K*u relative summation error.
                const float bf = er + 0.001f * (am + er);
                const float pad = bf * l1v * 1.001f + fabsf(c) * 2e-6f + 1e-20f;
                lo = c - pad;
                hi = c + pad;
            }
            lo_out[(size_t)m * vocab + r] = lo;
            hi_out[(size_t)m * vocab + r] = hi;
            sL[warp][m] = lo;
        }
    }
    __syncthreads();
    if (tid < rows) {
        const int m = tid;
        float mx = -CUDART_INF_F;
#pragma unroll
        for (int w = 0; w < WarpsPerBlock; ++w) mx = fmaxf(mx, sL[w][m]);
        block_max[(size_t)m * nblocks + blockIdx.x] = mx;
    }
}

__global__ __launch_bounds__(256) void k_nemo_screen_threshold(
    const float *__restrict__ block_max, float *__restrict__ threshold, int *__restrict__ counts,
    int rows, int nblocks) {
    const int m = blockIdx.x;
    if (m >= rows) return;
    float mx = -CUDART_INF_F;
    const float *bm = block_max + (size_t)m * nblocks;
    for (int i = threadIdx.x; i < nblocks; i += blockDim.x) mx = fmaxf(mx, bm[i]);
    __shared__ float red[WarpsPerBlock];
    mx = warp_max_f32(mx);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = lane < WarpsPerBlock ? red[lane] : -CUDART_INF_F;
        v = warp_max_f32(v);
        if (lane == 0) {
            threshold[m] = v;
            counts[m] = 0;
        }
    }
}

__global__ __launch_bounds__(256) void k_nemo_screen_select(
    const float *__restrict__ hi_out, const float *__restrict__ threshold,
    int *__restrict__ cands, int *__restrict__ counts, int rows, int vocab, int cap) {
    const int m = blockIdx.x;
    if (m >= rows) return;
    const float t = threshold[m];
    const float *ur = hi_out + (size_t)m * vocab;
    int *cr = cands + (size_t)m * cap;
    for (int r = threadIdx.x; r < vocab; r += blockDim.x) {
        if (ur[r] >= t) {
            const int slot = atomicAdd(&counts[m], 1);
            if (slot < cap) cr[slot] = r;
        }
    }
}

// Exact BF16 head row rescore, one warp per (hidden row, candidate).  The lane
// chunk order (lane, lane+32, ...) and warp butterfly match k_lm_head_skinny,
// so each rescued logit is bit-identical to the full head's f32 output.
__global__ __launch_bounds__(256) void k_nemo_screen_rescore(
    const bf16 *__restrict__ x, const bf16 *__restrict__ w,
    const int *__restrict__ cands, const int *__restrict__ counts, float *__restrict__ clog,
    int rows, int vocab, int hidden, int cap, int max_count) {
    const int m = blockIdx.y;
    if (m >= rows) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int slot = blockIdx.x * WarpsPerBlock + warp;
    const int cnt = min(counts[m], cap);
    if (slot >= cnt || slot >= max_count) return;
    const int r = cands[(size_t)m * cap + slot];
    const bf16 *xr = x + (size_t)m * hidden;
    const bf16 *wr = w + (size_t)r * hidden;
    const int chunks = hidden >> 3;
    float acc = 0.f;
    for (int c = lane; c < chunks; c += 32) {
        const uint4 wv = ld_stream(wr + (size_t)c * 8);
        const uint4 xv = ld_stream(xr + (size_t)c * 8);
        acc = dot8(acc, wv, xv);
    }
    acc = ty_warp_sum(acc);
    if (lane == 0) clog[(size_t)m * cap + slot] = acc;
}

__global__ __launch_bounds__(256) void k_nemo_screen_fill(float *__restrict__ out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = -CUDART_INF_F;
}

__global__ __launch_bounds__(256) void k_nemo_screen_scatter(
    const int *__restrict__ cands, const float *__restrict__ clog,
    const int *__restrict__ counts, float *__restrict__ out, int rows, int vocab, int cap,
    int max_count) {
    const int m = blockIdx.y;
    if (m >= rows) return;
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    const int cnt = min(counts[m], cap);
    if (slot >= cnt || slot >= max_count) return;
    const int r = cands[(size_t)m * cap + slot];
    out[(size_t)m * vocab + r] = clog[(size_t)m * cap + slot];
}

}  // namespace

extern "C" int ty_nemo_head_screen_quantize(const void *w, void *q, float *scale, float *err,
                                            int vocab, int hidden, void *stream) {
    if (vocab <= 0 || hidden <= 0 || (hidden % 16) != 0) return -1;
    k_nemo_screen_quantize<<<vocab, 256, 0, (cudaStream_t)stream>>>(
        (const bf16 *)w, (int8_t *)q, scale, err, vocab, hidden);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_head_screen_l1(const void *x, float *l1, int rows, int hidden,
                                      void *stream) {
    if (rows <= 0 || rows > ScreenRowsMax || hidden <= 0) return -1;
    k_nemo_screen_l1<<<rows, 256, 0, (cudaStream_t)stream>>>((const bf16 *)x, l1, rows, hidden);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_head_screen_score(const void *x, const void *q, const float *scale,
                                         const float *err, const float *l1, float *lo_out,
                                         float *hi_out, float *block_max, int rows, int hidden,
                                         int vocab, int nblocks, void *stream) {
    if (rows <= 0 || rows > ScreenRowsMax || hidden <= 0 || (hidden % 16) != 0 || vocab <= 0 ||
        nblocks <= 0)
        return -1;
    const int blocks = (vocab + WarpsPerBlock - 1) / WarpsPerBlock;
    if (blocks != nblocks) return -1;
    k_nemo_screen_score<<<nblocks, 256, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, (const int8_t *)q, scale, err, l1, lo_out, hi_out, block_max, rows,
        hidden, vocab, nblocks);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_head_screen_threshold(const float *block_max, float *threshold, int *counts,
                                             int rows, int nblocks, void *stream) {
    if (rows <= 0 || rows > ScreenRowsMax || nblocks <= 0) return -1;
    k_nemo_screen_threshold<<<rows, 256, 0, (cudaStream_t)stream>>>(block_max, threshold, counts,
                                                                   rows, nblocks);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_head_screen_select(const float *hi_out, const float *threshold,
                                          int *cands, int *counts, int rows, int vocab, int cap,
                                          void *stream) {
    if (rows <= 0 || rows > ScreenRowsMax || vocab <= 0 || cap <= 0) return -1;
    k_nemo_screen_select<<<rows, 256, 0, (cudaStream_t)stream>>>(hi_out, threshold, cands, counts,
                                                               rows, vocab, cap);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_head_screen_rescore(const void *x, const void *w, const int *cands,
                                           const int *counts, float *clog, int rows, int vocab,
                                           int hidden, int cap, int max_count, void *stream) {
    if (rows <= 0 || rows > ScreenRowsMax || vocab <= 0 || hidden <= 0 || (hidden % 8) != 0 ||
        cap <= 0 || max_count <= 0)
        return -1;
    const dim3 grid((max_count + WarpsPerBlock - 1) / WarpsPerBlock, rows);
    k_nemo_screen_rescore<<<grid, 256, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, (const bf16 *)w, cands, counts, clog, rows, vocab, hidden, cap,
        max_count);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_head_screen_fill(float *out, int n, void *stream) {
    if (n < 0) return -1;
    if (n == 0) return 0;
    const unsigned blocks = (unsigned)(((size_t)n + 255) / 256);
    k_nemo_screen_fill<<<blocks, 256, 0, (cudaStream_t)stream>>>(out, (size_t)n);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_head_screen_scatter(const int *cands, const float *clog,
                                           const int *counts, float *out, int rows, int vocab,
                                           int cap, int max_count, void *stream) {
    if (rows <= 0 || rows > ScreenRowsMax || vocab <= 0 || cap <= 0 || max_count <= 0) return -1;
    const dim3 grid((max_count + 255) / 256, rows);
    k_nemo_screen_scatter<<<grid, 256, 0, (cudaStream_t)stream>>>(cands, clog, counts, out, rows,
                                                                 vocab, cap, max_count);
    return (int)cudaGetLastError();
}
