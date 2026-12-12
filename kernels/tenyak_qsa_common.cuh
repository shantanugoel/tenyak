// Helpers shared by the QSA translation units (private: not part of the FFI
// header).  `tenyak_qsa.cu` holds the scorers and the legacy `k_qsa_select`,
// `tenyak_qsa_select.cu` the multi-block and tile-max selects; both include
// this, so the block reductions, the radix constants and the sort are one copy.
#pragma once
#include <climits>
#include <cuda_runtime.h>

// monotonic uint32 key of a non-negative float (sign bit cleared)
__device__ __forceinline__ unsigned fkey(float f) {
    return __float_as_uint(f) & 0x7fffffffu;
}

// smallest power of two >= n.  Saturates instead of overflowing: `p <<= 1`
// would be undefined for n > 2^30.
static inline int npow2(int n) {
    if (n <= 1) return 1;
    unsigned p = 1u;
    while (p < (unsigned)n && p < (1u << 30)) p <<= 1;
    return (int)p;
}

// block-wide integer sum; `sw` must have at least 32 ints.
__device__ __forceinline__ int block_sum_int(int v, int *sw, int nwarps, int tid,
                                              int lane, int warp) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) sw[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int t = (lane < nwarps) ? sw[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffu, t, off);
        if (lane == 0) sw[0] = t;
    }
    __syncthreads();
    const int total = sw[0];
    __syncthreads();
    return total;
}

// block-wide exclusive prefix sum over `scan[tid]`
__device__ __forceinline__ int block_excl_scan(int v, int *scan, int tid, int nthreads) {
    scan[tid] = v;
    __syncthreads();
    for (int off = 1; off < nthreads; off <<= 1) {
        const int t = (tid >= off) ? scan[tid - off] : 0;
        __syncthreads();
        scan[tid] += t;
        __syncthreads();
    }
    const int base = scan[tid] - v;
    __syncthreads();
    return base;
}

// block-wide integer max; `sw` must have at least 32 ints.
__device__ __forceinline__ int block_max_int(int v, int *sw, int nwarps, int tid,
                                              int lane, int warp) {
    for (int off = 16; off > 0; off >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) sw[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int t = (lane < nwarps) ? sw[lane] : INT_MIN;
        for (int off = 16; off > 0; off >>= 1) t = max(t, __shfl_xor_sync(0xffffffffu, t, off));
        if (lane == 0) sw[0] = t;
    }
    __syncthreads();
    const int total = sw[0];
    __syncthreads();
    return total;
}

// ascending bitonic sort of unsigned long long keys
static __device__ void bitonic_sort_ull(unsigned long long *a, int n, int tid, int nthreads) {
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n; i += nthreads) {
                const int l = i ^ j;
                if (l > i) {
                    const bool dir = ((i & k) == 0);
                    const unsigned long long ai = a[i], al = a[l];
                    if (dir ? (ai > al) : (ai < al)) {
                        a[i] = al;
                        a[l] = ai;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// The radix threshold search: three passes over the 32-bit score key,
// 11 + 11 + 10 bits, `QSA_HIST_BINS` ints of shared memory for the histogram.
#define QSA_HIST_BITS 11
#define QSA_HIST_BINS (1 << QSA_HIST_BITS)
#define QSA_HIST_PASSES 3
