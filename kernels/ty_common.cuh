// Shared CUDA boilerplate across tenyak kernels: error check macro, bf16
// typedef and conversion helpers, and warp sum reduction.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>

#ifndef TY_CHECK
#define TY_CHECK(expr)                                                       \
    do {                                                                     \
        cudaError_t _e = (expr);                                             \
        if (_e != cudaSuccess) {                                             \
            fprintf(stderr, "[tenyak] CUDA error %s at %s:%d: %s\n",         \
                    #expr, __FILE__, __LINE__, cudaGetErrorString(_e));      \
            return (int)_e;                                                  \
        }                                                                    \
    } while (0)
#endif

typedef __nv_bfloat16 bf16;

static __device__ __forceinline__ float ty_to_f(bf16 v) { return __bfloat162float(v); }
static __device__ __forceinline__ bf16 ty_to_b(float v) { return __float2bfloat16(v); }

static __device__ __forceinline__ float ty_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
