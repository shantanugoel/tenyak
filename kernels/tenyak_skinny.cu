// Skinny GEMM for decode and speculative verify: y[M][N] = x[M][K] . W[N][K]^T
// with M <= 16, bf16 in, fp32 accumulation, every output rounded to bf16 once.
//
// At M = 1..8 a projection is a pure weight stream: the weights are read once
// and the arithmetic is M FLOP per byte.  cuBLASLt's choice there is a gemv
// at M = 1 (240 GB/s on the big shapes, but ~150 GB/s on N = 4096 x K = 2048
// and on the small N = 32..640 shapes) and a cutlass tensor-op tile at M = 2..8
// that reads the weights ~10% slower.  This kernel gives every shape the same
// weight stream:
//
//   * one warp owns R consecutive rows of W; its 32 lanes walk K in 16-byte
//     chunks (lane j takes chunks j, j+32, ...), two chunks per row in flight;
//   * W is read with ld.global.nc.L1::no_allocate (each byte is used once);
//     x is tiny and L1-resident, so it is read with __ldg;
//   * each lane keeps fp32 partial sums acc[r][m]; a butterfly over the warp
//     finishes them, and lane (r*M + m) rounds and stores y[m][row r].
//
// The accumulation order is fixed by (K, lane), so the result is
// deterministic, and the single rounding matches upstream's linear.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>

#define PDL_GROUP 128
#include "tenyak_pdl.cuh"

#ifndef SK_UNROLL
#define SK_UNROLL 8  // chunks in flight per lane x R, for M <= 2
#endif

namespace {


__device__ __forceinline__ uint4 ld_stream(const void *p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// The same stream as a coherent evict-first load: ptxas keeps these above a
// griddepcontrol.wait, where it sinks the .nc (CONSTANT) form below it.
__device__ __forceinline__ uint4 ld_pre(const void *p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ float2 bf2(uint32_t u) {
    // bf16 -> fp32 is exact: the bits shift into the high half
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}

// acc += dot(w[0..8), x[0..8)), in element order
__device__ __forceinline__ float dot8(float acc, const uint4 &w, const uint4 &x) {
    float2 a, b;
    a = bf2(w.x); b = bf2(x.x); acc = fmaf(a.x, b.x, acc); acc = fmaf(a.y, b.y, acc);
    a = bf2(w.y); b = bf2(x.y); acc = fmaf(a.x, b.x, acc); acc = fmaf(a.y, b.y, acc);
    a = bf2(w.z); b = bf2(x.z); acc = fmaf(a.x, b.x, acc); acc = fmaf(a.y, b.y, acc);
    a = bf2(w.w); b = bf2(x.w); acc = fmaf(a.x, b.x, acc); acc = fmaf(a.y, b.y, acc);
    return acc;
}

// R rows of W per warp; the block's warps form (SK_WARPS / KS) row groups x KS
// slices of K.  U chunks per row are loaded before any is used, so a lane
// keeps R * U 16-byte loads in flight.
template <int M, int R, int KS, int SK_WARPS>
__global__ void __launch_bounds__(SK_WARPS * 32)
k_skinny(const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ w,
         __nv_bfloat16 *__restrict__ y, int n, int k) {
    constexpr int U = (M <= 2 ? SK_UNROLL : 8) / R;
    constexpr int GROUPS = SK_WARPS / KS;
    __shared__ float part[KS > 1 ? SK_WARPS : 1][R * M];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int grp = warp / KS, ks = warp % KS;
    const int row0 = (blockIdx.x * GROUPS + grp) * R;
    const int chunks = k >> 3;  // 16-byte chunks per row
    const int per = (chunks + KS - 1) / KS;
    const int c0 = ks * per, c1 = min(chunks, c0 + per);

    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.f;

    // let the next kernel launch (it waits for this one before reading y)
    pdl_trigger();
    if (row0 >= n) pdl_wait_launder(x, y);
    if (row0 < n) {
        // rows past n read row n-1 (valid memory) and are never stored
        const uint4 *wr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = min(row0 + r, n - 1);
            wr[r] = reinterpret_cast<const uint4 *>(w + (size_t)row * k);
        }
        // The first iteration's weights are loaded before the wait (they are
        // constant), so they stream while the previous kernel drains.  The
        // addresses are clamped instead of predicated.
        uint4 wv0[U][R];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int r = 0; r < R; ++r)
                wv0[u][r] = ld_pre(wr[r] + min(c0 + lane + 32 * u, c1 - 1));
        pdl_wait_launder(x, y);
        const uint4 *xr = reinterpret_cast<const uint4 *>(x);
        auto body = [&](const uint4 (&wv)[U][R], int c) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                if (c + 32 * u < c1) {
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        uint4 xv = __ldg(xr + (size_t)m * chunks + c + 32 * u);
#pragma unroll
                        for (int r = 0; r < R; ++r) acc[r][m] = dot8(acc[r][m], wv[u][r], xv);
                    }
                }
            }
        };
        body(wv0, c0 + lane);
        for (int c = c0 + lane + 32 * U; c < c1; c += 32 * U) {
            uint4 wv[U][R];
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int r = 0; r < R; ++r)
                    if (c + 32 * u < c1) wv[u][r] = ld_stream(wr[r] + c + 32 * u);
            body(wv, c);
        }
    }

    // butterfly: every lane ends with every sum of this warp's slice
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = acc[r][m];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            acc[r][m] = v;
        }
    if constexpr (KS == 1) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m)
                if (lane == r * M + m && row0 + r < n)
                    y[(size_t)m * n + row0 + r] = __float2bfloat16_rn(acc[r][m]);
    } else {
        // the K slices are summed in slice order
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
            if (row0 + r < n) y[(size_t)m * n + row0 + r] = __float2bfloat16_rn(v);
        }
    }
}

template <int M, int R, int KS, int W>
cudaError_t launch(const void *x, const void *w, void *y, int n, int k, cudaStream_t s) {
    int rows_per_block = (W / KS) * R;
    int blocks = (n + rows_per_block - 1) / rows_per_block;
    return launch_pdl(k_skinny<M, R, KS, W>, dim3(blocks), dim3(W * 32), 0, s,
                      (const __nv_bfloat16 *)x, (const __nv_bfloat16 *)w, (__nv_bfloat16 *)y, n, k);
}

// The shape picks the tiling: enough blocks to cover the SMs several times
// over, then as many rows per warp as that allows.
template <int M>
cudaError_t launch_m(const void *x, const void *w, void *y, int n, int k, cudaStream_t s) {
    static int big_n = -1, big_w = 4;
    if (big_n < 0) {
        const char *e = getenv("TENYAK_SKINNY_BIG_N");
        big_n = e ? atoi(e) : 3072;
        e = getenv("TENYAK_SKINNY_BIG_W");
        big_w = e ? atoi(e) : 4;
    }
    // a lane stores one (row, m) sum, so R * M must fit in a warp
    constexpr int RB = M > 8 ? 2 : 4;
    if (n >= big_n) {
        switch (big_w) {
            case 1: return launch<M, RB, 1, 1>(x, w, y, n, k, s);
            case 2: return launch<M, RB, 1, 2>(x, w, y, n, k, s);
            case 8: return launch<M, RB, 1, 8>(x, w, y, n, k, s);
            default: return launch<M, RB, 1, 4>(x, w, y, n, k, s);
        }
    }
    if (n >= 192 * 4 || k < 1024) return launch<M, 2, 2, 4>(x, w, y, n, k, s);  // 4 rows/block
    return launch<M, 1, 4, 4>(x, w, y, n, k, s);                         // 1 row/block
}

}  // namespace

// Returns 0 on success, 1 when the shape is not handled here (the caller
// falls back), or a negative CUDA error.
extern "C" int ty_skinny_gemm(const void *x, const void *w, void *y, int m, int n, int k,
                              void *stream) {
    if (m < 1 || m > 16 || n < 1 || k < 8 || (k & 7) != 0) return 1;
    if ((((uintptr_t)x) | ((uintptr_t)w)) & 15) return 1;
    cudaStream_t s = (cudaStream_t)stream;
    cudaError_t e;
    switch (m) {
        case 1: e = launch_m<1>(x, w, y, n, k, s); break;
        case 2: e = launch_m<2>(x, w, y, n, k, s); break;
        case 3: e = launch_m<3>(x, w, y, n, k, s); break;
        case 4: e = launch_m<4>(x, w, y, n, k, s); break;
        case 5: e = launch_m<5>(x, w, y, n, k, s); break;
        case 6: e = launch_m<6>(x, w, y, n, k, s); break;
        case 7: e = launch_m<7>(x, w, y, n, k, s); break;
        case 8: e = launch_m<8>(x, w, y, n, k, s); break;
        case 9: e = launch_m<9>(x, w, y, n, k, s); break;
        case 10: e = launch_m<10>(x, w, y, n, k, s); break;
        case 11: e = launch_m<11>(x, w, y, n, k, s); break;
        case 12: e = launch_m<12>(x, w, y, n, k, s); break;
        case 13: e = launch_m<13>(x, w, y, n, k, s); break;
        case 14: e = launch_m<14>(x, w, y, n, k, s); break;
        case 15: e = launch_m<15>(x, w, y, n, k, s); break;
        default: e = launch_m<16>(x, w, y, n, k, s); break;
    }
    return e == cudaSuccess ? 0 : -(int)e;
}
