// tenyak PLE (per-layer n-gram embedding) kernels.
//
// The n-gram embedding itself needs no kernel: the host gathers 16 rows of 128
// bf16 values per token straight out of the mmap'd table, and
// [T, 16, 128] flattened is exactly the [T, ple_embed_dim] the layer wants.
//
// What is left on the device is
//   1. the gate:  per hyper-connection stream, a scaled dot product of the
//      normalised key and the normalised stream activation, squashed and
//      turned into a sigmoid multiplier on the shared value
//   2. the short dilated depthwise convolution over the gated values
//
// Norms (`norm_key`, `norm_query`, `norm_conv`) reuse ty_rmsnorm_grouped.

#include <cuda_runtime.h>
#define PDL_GROUP 32
#include "tenyak_api.h"
#include "tenyak_pdl.cuh"
#include <cuda_bf16.h>
#include <climits>
#include <cmath>
#include <cstdio>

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

// --------------------------------------------------------------- PLE gate

// gate[t, c]   = sum_h key[t, c, h] * query[t, c, h] / sqrt(dim)
// gate         = sqrt(clamp(|gate|, 1e-6)) * sign(gate)
// out[t, c, h] = sigmoid(gate) * value[t, h]
//
// `key` and `query` are [rows, hc, dim] (already grouped-RMSNorm'd), `value` is
// [rows, dim], `out` is [rows, hc, dim]. sign(0) is 0, matching torch.sign.
__global__ void k_ple_gate(const bf16 *__restrict__ key,
                           const bf16 *__restrict__ query,
                           const bf16 *__restrict__ value,
                           bf16 *__restrict__ out, int rows, int hc, int dim) {
    pdl_trigger();
    pdl_wait_launder(key, query, value, out);
    int r = blockIdx.x;
    int c = blockIdx.y;
    if (r >= rows || c >= hc) return;
    const size_t base = (size_t)r * hc * dim + (size_t)c * dim;
    const bf16 *krow = key + base;
    const bf16 *qrow = query + base;
    const bf16 *vrow = value + (size_t)r * dim;
    bf16 *orow = out + base;

    float acc = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        acc += to_f(krow[i]) * to_f(qrow[i]);

    __shared__ float s[32];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x + 31) / 32) ? s[threadIdx.x] : 0.f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (threadIdx.x == 0) s[0] = v;
    }
    __syncthreads();

    float g = s[0] / sqrtf((float)dim);
    float mag = fabsf(g);
    if (mag < 1e-6f) mag = 1e-6f;
    float sgn = (g > 0.f) ? 1.f : ((g < 0.f) ? -1.f : 0.f);
    g = sqrtf(mag) * sgn;
    float sig = 1.f / (1.f + expf(-g));

    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        orow[i] = to_b(sig * to_f(vrow[i]));
}

extern "C" int ty_ple_gate(const void *key, const void *query, const void *value,
                           void *out, int rows, int hc, int dim, void *stream) {
    int threads = dim < 1024 ? ((dim + 31) / 32) * 32 : 1024;
    if (threads < 32) threads = 32;
    dim3 grid(rows, hc);
    launch_pdl(k_ple_gate, dim3(grid), dim3(threads), 0, (cudaStream_t)((cudaStream_t)stream), (const bf16 *)key, (const bf16 *)query, (const bf16 *)value, (bf16 *)out,
        rows, hc, dim);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ------------------------------------------------------ dilated causal conv

// Depthwise causal conv1d over [T, C] with kernel K and dilation D, silu
// activation, reading and updating a state of L = (K-1)*D past steps:
//   out[t, c] = silu( sum_k w[k, c] * x[t - (K-1-k)*D, c] )
// `state` layout is [C, L] oldest-first, so state[c][j] is the value at time
// -(L-j). Same cross-correlation convention as torch.nn.Conv1d.
__global__ void k_causal_conv1d_dilated(const bf16 *__restrict__ x,
                                        const bf16 *__restrict__ w,
                                        bf16 *__restrict__ state,
                                        bf16 *__restrict__ out, int T, int C, int K,
                                        int D, int silu) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int L = (K - 1) * D;
    const bf16 *xw = w + (size_t)c * K;
    bf16 *st = state + (size_t)c * L;

    for (int t = 0; t < T; ++t) {
        float acc = 0.f;
        for (int k = 0; k < K; ++k) {
            int idx = t - (K - 1 - k) * D;
            float v = (idx >= 0) ? to_f(x[(size_t)idx * C + c]) : to_f(st[idx + L]);
            acc += to_f(xw[k]) * v;
        }
        if (silu) acc = acc / (1.f + expf(-acc));
        out[(size_t)t * C + c] = to_b(acc);
    }

    // New state = the last L values of (state ++ x), oldest-first.
    for (int j = 0; j < L; ++j) {
        int src = T + j;
        st[j] = (src < L) ? st[src] : x[(size_t)(src - L) * C + c];
    }
}

extern "C" int ty_causal_conv1d_dilated(const void *x, const void *w, void *state,
                                        void *out, int T, int C, int K, int D,
                                        int silu, void *stream) {
    int threads = 128;
    k_causal_conv1d_dilated<<<(C + threads - 1) / threads, threads, 0,
                              (cudaStream_t)stream>>>(
        (const bf16 *)x, (const bf16 *)w, (bf16 *)state, (bf16 *)out, T, C, K, D, silu);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// Batched variant of the dilated conv: the T rows belong to `n_groups`
// sequences with contiguous rows, `group_start[g]` / `group_slot[g]`, and each
// slot owns a `[C, (K-1)*D]` state at `state_base + slot * C * (K-1)*D`.
//
// Within a group the arithmetic is identical to `k_causal_conv1d_dilated` with
// the group's rows in place of `0..T`: a group never reads another group's rows
// or state.
__global__ void k_causal_conv1d_dilated_slots(const bf16 *__restrict__ x,
                                              const bf16 *__restrict__ w,
                                              bf16 *__restrict__ state_base,
                                              const int *__restrict__ group_start,
                                              const int *__restrict__ group_slot,
                                              bf16 *__restrict__ out, int T, int C,
                                              int K, int D, int silu, int n_groups) {
    pdl_trigger();
    pdl_wait_launder(x, w, state_base, group_start, group_slot, out);
    int g = blockIdx.y;
    if (g >= n_groups) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const int L = (K - 1) * D;
    const int t0 = group_start[g];
    const int t1 = (g + 1 < n_groups) ? group_start[g + 1] : T;
    const bf16 *xw = w + (size_t)c * K;
    bf16 *st = state_base + (size_t)group_slot[g] * C * L + (size_t)c * L;

    for (int t = t0; t < t1; ++t) {
        int tl = t - t0;
        float acc = 0.f;
        for (int k = 0; k < K; ++k) {
            int idx = tl - (K - 1 - k) * D;
            float v = (idx >= 0) ? to_f(x[(size_t)(t0 + idx) * C + c]) : to_f(st[idx + L]);
            acc += to_f(xw[k]) * v;
        }
        if (silu) acc = acc / (1.f + expf(-acc));
        out[(size_t)t * C + c] = to_b(acc);
    }

    // New state = the last L values of (state ++ this group's rows), oldest-first.
    const int n = t1 - t0;
    for (int j = 0; j < L; ++j) {
        int src = n + j;
        st[j] = (src < L) ? st[src] : x[(size_t)(t0 + src - L) * C + c];
    }
}

extern "C" int ty_causal_conv1d_dilated_slots(const void *x, const void *w,
                                              void *state_base,
                                              const int *group_start,
                                              const int *group_slot, void *out, int T,
                                              int C, int K, int D, int silu,
                                              int n_groups, void *stream) {
    if (n_groups <= 0) return 0;
    int threads = 128;
    dim3 grid((C + threads - 1) / threads, n_groups);
    launch_pdl(k_causal_conv1d_dilated_slots, dim3(grid), dim3(threads), 0, (cudaStream_t)((cudaStream_t)stream), (const bf16 *)x, (const bf16 *)w, (bf16 *)state_base, group_start, group_slot,
        (bf16 *)out, T, C, K, D, silu, n_groups);
    TY_CHECK(cudaGetLastError());
    return 0;
}
