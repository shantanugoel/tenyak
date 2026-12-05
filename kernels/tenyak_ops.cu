// tenyak elementwise / reduction ops.
//
// Conventions: activations are row-major bf16, shape [T, D] unless noted.
// Every kernel computes in fp32 internally and rounds once on store, which is
// what the upstream implementation does (it casts to float for norms and
// gates, then back).

#include <cuda_runtime.h>
#define PDL_GROUP 2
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

// --------------------------------------------------------------- RMSNorm

// out = x * rsqrt(mean(x^2) + eps) * (add_one ? 1 + w : w)
__global__ void k_rmsnorm(const bf16 *__restrict__ x, const bf16 *__restrict__ w,
                          bf16 *__restrict__ out, int rows, int dim, float eps,
                          int add_one) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const bf16 *xr = x + (size_t)r * dim;
    bf16 *orow = out + (size_t)r * dim;

    float sum = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = to_f(xr[i]);
        sum += v * v;
    }
    // block reduce
    __shared__ float s[32];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x + 31) / 32) ? s[threadIdx.x] : 0.f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (threadIdx.x == 0) s[0] = v;
    }
    __syncthreads();
    float mean = s[0] / (float)dim;
    float inv = rsqrtf(mean + eps);

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = to_f(xr[i]) * inv;
        float wv = to_f(w[i]);
        orow[i] = to_b(v * (add_one ? (1.f + wv) : wv));
    }
}

extern "C" int ty_rmsnorm(const void *x, const void *w, void *out, int rows,
                          int dim, float eps, int add_one, void *stream) {
    int threads = dim < 1024 ? ((dim + 31) / 32) * 32 : 1024;
    if (threads < 32) threads = 32;
    k_rmsnorm<<<rows, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, (const bf16 *)w, (bf16 *)out, rows, dim, eps, add_one);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// Grouped RMSNorm: the row is split into `groups` blocks of `group` dims and
// each block is normalised independently, then scaled by (1 + w).
// Used by the hyper-connection norm and the PLE norms.
__global__ void k_rmsnorm_grouped(const bf16 *__restrict__ x,
                                  const bf16 *__restrict__ w,
                                  bf16 *__restrict__ out, int rows, int dim,
                                  int group, float eps) {
    pdl_trigger();
    pdl_wait_launder(x, w, out);
    int r = blockIdx.x;
    int g = blockIdx.y;
    if (r >= rows || g >= dim / group) return;
    const bf16 *xr = x + (size_t)r * dim + (size_t)g * group;
    bf16 *orow = out + (size_t)r * dim + (size_t)g * group;

    float sum = 0.f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        float v = to_f(xr[i]);
        sum += v * v;
    }
    __shared__ float s[32];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x + 31) / 32) ? s[threadIdx.x] : 0.f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (threadIdx.x == 0) s[0] = v;
    }
    __syncthreads();
    float inv = rsqrtf(s[0] / (float)group + eps);

    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        float v = to_f(xr[i]) * inv;
        orow[i] = to_b(v * (1.f + to_f(w[(size_t)g * group + i])));
    }
}

extern "C" int ty_rmsnorm_grouped(const void *x, const void *w, void *out,
                                  int rows, int dim, int group, float eps,
                                  void *stream) {
    int threads = group < 1024 ? ((group + 31) / 32) * 32 : 1024;
    if (threads < 32) threads = 32;
    dim3 grid(rows, dim / group);
    launch_pdl(k_rmsnorm_grouped, dim3(grid), dim3(threads), 0, (cudaStream_t)((cudaStream_t)stream), (const bf16 *)x, (const bf16 *)w, (bf16 *)out, rows, dim, group, eps);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ------------------------------------------------------------ activations

__global__ void k_silu_scale(bf16 *__restrict__ x, size_t n, float scale) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = to_f(x[i]) * scale;
        x[i] = to_b(v / (1.f + expf(-v)));
    }
}

extern "C" int ty_silu_scale(void *x, size_t n, float scale, void *stream) {
    int threads = 256;
    k_silu_scale<<<(n + threads - 1) / threads, threads, 0, (cudaStream_t)stream>>>(
        (bf16 *)x, n, scale);
    TY_CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_sigmoid(bf16 *__restrict__ x, size_t n) {
    pdl_trigger();
    pdl_wait_launder(x);
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = to_b(1.f / (1.f + expf(-to_f(x[i]))));
}

extern "C" int ty_sigmoid(void *x, size_t n, void *stream) {
    int threads = 256;
    launch_pdl(k_sigmoid, dim3((n + threads - 1) / threads), dim3(threads), 0, (cudaStream_t)((cudaStream_t)stream), (bf16 *)x, n);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// out = scale * sigmoid(x), with the sigmoid rounded to bf16 *before* the
// scale, because upstream computes `2 * torch.sigmoid(x / hc_count)` on bf16
// tensors: the sigmoid produces a bf16 tensor and the `2 *` is a second bf16
// operation.  With `scale` a power of two the multiply is exact, so the only
// thing that matters is that the sigmoid itself is rounded first.
__global__ void k_sigmoid_scale(const bf16 *__restrict__ x, bf16 *__restrict__ out,
                                size_t n, float scale) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        bf16 sig = to_b(1.f / (1.f + expf(-to_f(x[i]))));
        out[i] = to_b(scale * to_f(sig));
    }
}

extern "C" int ty_sigmoid_scale(const void *x, void *out, size_t n, float scale,
                                void *stream) {
    int threads = 256;
    k_sigmoid_scale<<<(n + threads - 1) / threads, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, (bf16 *)out, n, scale);
    TY_CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_mul(const bf16 *__restrict__ a, const bf16 *__restrict__ b,
                      bf16 *__restrict__ out, size_t n) {
    pdl_trigger();
    pdl_wait_launder(a, b, out);
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = to_b(to_f(a[i]) * to_f(b[i]));
}

extern "C" int ty_mul(const void *a, const void *b, void *out, size_t n, void *stream) {
    int threads = 256;
    launch_pdl(k_mul, dim3((n + threads - 1) / threads), dim3(threads), 0, (cudaStream_t)((cudaStream_t)stream), (const bf16 *)a, (const bf16 *)b, (bf16 *)out, n);
    TY_CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_add(const bf16 *__restrict__ a, const bf16 *__restrict__ b,
                      bf16 *__restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = to_b(to_f(a[i]) + to_f(b[i]));
}

extern "C" int ty_add(const void *a, const void *b, void *out, size_t n, void *stream) {
    int threads = 256;
    k_add<<<(n + threads - 1) / threads, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)a, (const bf16 *)b, (bf16 *)out, n);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ------------------------------------------------------- gather / scatter

// out[r, :] = table[idx[r], :]
__global__ void k_gather_rows(const bf16 *__restrict__ table,
                              const int *__restrict__ idx, bf16 *__restrict__ out,
                              int rows, int dim) {
    pdl_trigger();
    pdl_wait_launder(table, idx, out);
    int r = blockIdx.x;
    if (r >= rows) return;
    const bf16 *src = table + (size_t)idx[r] * dim;
    bf16 *dst = out + (size_t)r * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = src[i];
}

extern "C" int ty_gather_rows(const void *table, const void *idx, void *out,
                              int rows, int dim, void *stream) {
    int threads = dim < 1024 ? ((dim + 31) / 32) * 32 : 1024;
    if (threads < 32) threads = 32;
    launch_pdl(k_gather_rows, dim3(rows), dim3(threads), 0, (cudaStream_t)((cudaStream_t)stream), (const bf16 *)table, (const int *)idx, (bf16 *)out, rows, dim);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// -------------------------------------------------------- hyper-connections

// x: [T, H] -> out: [T, hc*H] with every stream a copy of x.
__global__ void k_repeat_streams(const bf16 *__restrict__ x, bf16 *__restrict__ out,
                                 int rows, int dim, int hc) {
    pdl_trigger();
    pdl_wait_launder(x, out);
    int r = blockIdx.x;
    if (r >= rows) return;
    const bf16 *src = x + (size_t)r * dim;
    for (int c = 0; c < hc; ++c) {
        bf16 *dst = out + (size_t)r * dim * hc + (size_t)c * dim;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = src[i];
    }
}

extern "C" int ty_repeat_streams(const void *x, void *out, int rows, int dim,
                                 int hc, void *stream) {
    int threads = dim < 1024 ? ((dim + 31) / 32) * 32 : 1024;
    if (threads < 32) threads = 32;
    launch_pdl(k_repeat_streams, dim3(rows), dim3(threads), 0, (cudaStream_t)((cudaStream_t)stream), (const bf16 *)x, (bf16 *)out, rows, dim, hc);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// mixed[t, h] = (1/hc) * sum_c w[t, c, h] * normed[t, c, h]
//
// Upstream is `(input_mix_weight * hyper_input_normed).mean(dim=-2)` on bf16
// tensors: the product is a *bf16 tensor* (rounded element-wise) and only the
// reduction accumulates in fp32.  Rounding each product before adding is what
// makes the engine agree with the reference to the last bit; keeping the
// products in fp32 is more accurate but drifts from upstream by ~1e-3
// relative, which is enough to flip a near-tied QSA indexer selection.
__global__ void k_hc_mix_reduce(const bf16 *__restrict__ w,
                                const bf16 *__restrict__ normed,
                                bf16 *__restrict__ out, int rows, int dim, int hc) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const bf16 *wr = w + (size_t)r * dim * hc;
    const bf16 *nr = normed + (size_t)r * dim * hc;
    bf16 *orow = out + (size_t)r * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float acc = 0.f;
        for (int c = 0; c < hc; ++c) {
            bf16 prod = to_b(to_f(wr[(size_t)c * dim + i]) * to_f(nr[(size_t)c * dim + i]));
            acc += to_f(prod);
        }
        orow[i] = to_b(acc / (float)hc);
    }
}

// Fused `sigmoid` + `hc_mix_reduce`.
//
// These were two kernels over [rows, dim*hc]: one applying sigmoid in place to
// `w`, one reducing it against `normed`.  Together they moved 3 x rows*dim*hc
// bf16, and the hyper-connection runs twice per layer over 40 layers, so the
// pair was ~5.4 GB of pure elementwise traffic per 2048-token chunk -- about
// half of the whole hyper-conn stage.  Fusing removes one full read+write.
//
// The rounding is preserved exactly: sigmoid is computed in fp32 and rounded to
// bf16 before it multiplies `normed`, and the product is rounded to bf16 before
// it accumulates, matching `k_sigmoid` followed by `k_hc_mix_reduce`.
__global__ void k_hc_mix_reduce_sigmoid(const bf16 *__restrict__ w,
                                        const bf16 *__restrict__ normed,
                                        bf16 *__restrict__ out, int rows, int dim, int hc) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const bf16 *wr = w + (size_t)r * dim * hc;
    const bf16 *nr = normed + (size_t)r * dim * hc;
    bf16 *orow = out + (size_t)r * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float acc = 0.f;
        for (int c = 0; c < hc; ++c) {
            const size_t k = (size_t)c * dim + i;
            const bf16 gate = to_b(1.f / (1.f + expf(-to_f(wr[k]))));
            bf16 prod = to_b(to_f(gate) * to_f(nr[k]));
            acc += to_f(prod);
        }
        orow[i] = to_b(acc / (float)hc);
    }
}

extern "C" int ty_hc_mix_reduce_sigmoid(const void *w, const void *normed, void *out,
                                        int rows, int dim, int hc, void *stream) {
    int threads = dim < 1024 ? ((dim + 31) / 32) * 32 : 1024;
    if (threads < 32) threads = 32;
    k_hc_mix_reduce_sigmoid<<<rows, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)w, (const bf16 *)normed, (bf16 *)out, rows, dim, hc);
    TY_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int ty_hc_mix_reduce(const void *w, const void *normed, void *out,
                                int rows, int dim, int hc, void *stream) {
    int threads = dim < 1024 ? ((dim + 31) / 32) * 32 : 1024;
    if (threads < 32) threads = 32;
    k_hc_mix_reduce<<<rows, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)w, (const bf16 *)normed, (bf16 *)out, rows, dim, hc);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// out[t, c, h] = hyper[t, c, h] + block_out[t, h] * inj[t, c]
//
// Upstream is `hyper_input + (block_out.unsqueeze(-2) * inj.unsqueeze(-1))
// .flatten(-2)`: the injection product is a bf16 tensor, so it is rounded
// before the add.  See k_hc_mix_reduce for why that rounding matters.
__global__ void k_hc_post(const bf16 *__restrict__ hyper,
                          const bf16 *__restrict__ block_out,
                          const bf16 *__restrict__ inj, bf16 *__restrict__ out,
                          int rows, int dim, int hc) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const bf16 *bo = block_out + (size_t)r * dim;
    for (int c = 0; c < hc; ++c) {
        float iv = to_f(inj[(size_t)r * hc + c]);
        size_t base = (size_t)r * dim * hc + (size_t)c * dim;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            bf16 prod = to_b(to_f(bo[i]) * iv);
            out[base + i] = to_b(to_f(hyper[base + i]) + to_f(prod));
        }
    }
}

extern "C" int ty_hc_post(const void *hyper, const void *block_out,
                          const void *inj, void *out, int rows, int dim, int hc,
                          void *stream) {
    int threads = dim < 1024 ? ((dim + 31) / 32) * 32 : 1024;
    if (threads < 32) threads = 32;
    k_hc_post<<<rows, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)hyper, (const bf16 *)block_out, (const bf16 *)inj,
        (bf16 *)out, rows, dim, hc);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// --------------------------------------------------------------- conv1d

// Depthwise causal conv1d over [T, C] with kernel K, left-padded by the
// previous K-1 steps held in `state` (which is updated in place).
//   out[t, c] = silu( sum_k w[k, c] * x[t - (K-1-k), c] )
// where x[<0] comes from state. `state` layout: [C, K-1] oldest-first, i.e.
// state[c][0] is x[t-(K-1)] and state[c][K-2] is x[t-1]. This is the same
// cross-correlation convention as torch.nn.Conv1d.
//
// Internally the sliding window is kept newest-first (buf[0] = x[t]) so the
// conv weight index pairs with buf[K-1-k].
__global__ void k_causal_conv1d(const bf16 *__restrict__ x, const bf16 *__restrict__ w,
                                bf16 *__restrict__ state, bf16 *__restrict__ out,
                                int T, int C, int K, int silu) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const bf16 *xw = w + (size_t)c * K;

    float buf[8]; // K <= 8
    for (int k = 0; k < K - 1; ++k) buf[k] = to_f(state[(size_t)c * (K - 1) + (K - 2 - k)]);

    for (int t = 0; t < T; ++t) {
        for (int k = K - 1; k > 0; --k) buf[k] = buf[k - 1];
        buf[0] = to_f(x[(size_t)t * C + c]);
        float acc = 0.f;
        for (int k = 0; k < K; ++k) acc += to_f(xw[k]) * buf[K - 1 - k];
        if (silu) acc = acc / (1.f + expf(-acc));
        out[(size_t)t * C + c] = to_b(acc);
    }
    for (int k = 0; k < K - 1; ++k) state[(size_t)c * (K - 1) + k] = to_b(buf[K - 2 - k]);
}

extern "C" int ty_causal_conv1d(const void *x, const void *w, void *state,
                                void *out, int T, int C, int K, int silu,
                                void *stream) {
    if (K > 8) return -1;
    int threads = 128;
    k_causal_conv1d<<<(C + threads - 1) / threads, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, (const bf16 *)w, (bf16 *)state, (bf16 *)out, T, C, K, silu);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// Batched variant: the T rows belong to `n_groups` sequences, whose rows are
// contiguous and described by `group_start[g]` (first row of group g) and
// `group_slot[g]` (its slot).  Every group has its own `[C, K-1]` state inside
// `state_base`, which is indexed as `state_base + slot * C * (K-1)`.
//
// One launch covers any mix of prefill chunks and single-token decode steps, so
// a 256-stream decode step costs one conv launch per layer instead of 256.
//
// The math per group is exactly `k_causal_conv1d` restricted to that group's
// rows: the sliding window starts from the group's own state and walks only its
// own rows.
__global__ void k_causal_conv1d_slots(const bf16 *__restrict__ x,
                                      const bf16 *__restrict__ w,
                                      bf16 *__restrict__ state_base,
                                      const int *__restrict__ group_start,
                                      const int *__restrict__ group_slot,
                                      bf16 *__restrict__ out, int T, int C, int K,
                                      int silu, int n_groups) {
    int g = blockIdx.y;
    if (g >= n_groups) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const int t0 = group_start[g];
    const int t1 = (g + 1 < n_groups) ? group_start[g + 1] : T;
    const bf16 *xw = w + (size_t)c * K;
    bf16 *state = state_base + (size_t)group_slot[g] * C * (K - 1) + (size_t)c * (K - 1);

    float buf[8]; // K <= 8
    for (int k = 0; k < K - 1; ++k) buf[k] = to_f(state[K - 2 - k]);

    for (int t = t0; t < t1; ++t) {
        for (int k = K - 1; k > 0; --k) buf[k] = buf[k - 1];
        buf[0] = to_f(x[(size_t)t * C + c]);
        float acc = 0.f;
        for (int k = 0; k < K; ++k) acc += to_f(xw[k]) * buf[K - 1 - k];
        if (silu) acc = acc / (1.f + expf(-acc));
        out[(size_t)t * C + c] = to_b(acc);
    }
    for (int k = 0; k < K - 1; ++k) state[k] = to_b(buf[K - 2 - k]);
}

extern "C" int ty_causal_conv1d_slots(const void *x, const void *w, void *state_base,
                                      const int *group_start, const int *group_slot,
                                      void *out, int T, int C, int K, int silu,
                                      int n_groups, void *stream) {
    if (K > 8) return -1;
    if (n_groups <= 0) return 0;
    int threads = 128;
    dim3 grid((C + threads - 1) / threads, n_groups);
    k_causal_conv1d_slots<<<grid, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, (const bf16 *)w, (bf16 *)state_base, group_start, group_slot,
        (bf16 *)out, T, C, K, silu, n_groups);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// --------------------------------------------------------------- RoPE

// Partial RoPE with the `rotate_half` convention, applied per head:
//   out[..., i]        = x[i]*cos[i]        - x[i+half]*sin[i]
//   out[..., i+half]   = x[i+half]*cos[i+h] + x[i]*sin[i+half]
// for i < rotary_dim/2, and dims >= rotary_dim are copied through unchanged.
// `cos`/`sin` are fp32 tables [max_pos][rotary_dim] indexed by `pos[row]`.
// Table rows are [f, f] (the frequency vector concatenated with itself), which
// is what Qwen4MoeTextRotaryEmbedding produces for text-only positions.
__global__ void k_rope_partial(const bf16 *__restrict__ x,
                               const float *__restrict__ cos_tab,
                               const float *__restrict__ sin_tab,
                               const int *__restrict__ pos,
                               bf16 *__restrict__ out, int rows, int heads,
                               int dim, int rotary_dim) {
    int row = blockIdx.x;
    int h = blockIdx.y;
    if (row >= rows || h >= heads) return;
    const int half = rotary_dim / 2;
    const size_t base = ((size_t)row * heads + h) * dim;
    const float *c = cos_tab + (size_t)pos[row] * rotary_dim;
    const float *s = sin_tab + (size_t)pos[row] * rotary_dim;

    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float x0 = to_f(x[base + i]);
        float x1 = to_f(x[base + half + i]);
        out[base + i] = to_b(x0 * c[i] - x1 * s[i]);
        out[base + half + i] = to_b(x1 * c[half + i] + x0 * s[half + i]);
    }
    for (int i = rotary_dim + threadIdx.x; i < dim; i += blockDim.x)
        out[base + i] = x[base + i];
}

extern "C" int ty_rope_partial(const void *x, const float *cos_tab,
                                const float *sin_tab, const int *pos, void *out,
                                int rows, int heads, int dim, int rotary_dim,
                                void *stream) {
    if (rotary_dim % 2 != 0 || rotary_dim > dim) return -1;
    int threads = 128;
    dim3 grid(rows, heads);
    k_rope_partial<<<grid, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, cos_tab, sin_tab, pos, (bf16 *)out, rows, heads, dim,
        rotary_dim);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// --------------------------------------------------------------- extras

// Copy three column ranges out of a row-major [rows, d0+d1+d2] tensor.
// The DeltaNet conv runs over the concatenated q|k|v channels, but the delta
// rule wants three contiguous tensors.
__global__ void k_split_cols3(const bf16 *__restrict__ x, bf16 *__restrict__ a,
                              bf16 *__restrict__ b, bf16 *__restrict__ c, int rows,
                              int d0, int d1, int d2) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const bf16 *src = x + (size_t)r * (d0 + d1 + d2);
    bf16 *da = a + (size_t)r * d0;
    bf16 *db = b + (size_t)r * d1;
    bf16 *dc = c + (size_t)r * d2;
    for (int i = threadIdx.x; i < d0; i += blockDim.x) da[i] = src[i];
    for (int i = threadIdx.x; i < d1; i += blockDim.x) db[i] = src[d0 + i];
    for (int i = threadIdx.x; i < d2; i += blockDim.x) dc[i] = src[d0 + d1 + i];
}

extern "C" int ty_split_cols3(const void *x, void *a, void *b, void *c, int rows,
                              int d0, int d1, int d2, void *stream) {
    int threads = 256;
    k_split_cols3<<<rows, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, (bf16 *)a, (bf16 *)b, (bf16 *)c, rows, d0, d1, d2);
    TY_CHECK(cudaGetLastError());
    return 0;
}


// out_a[r, h, :] = x[r, h, :dim], out_b[r, h, :] = x[r, h, dim:]
// `q_proj` emits [rows, heads, 2*dim]; upstream chunks the last axis, so the
// query is the first half of every head and the sigmoid gate the second.
__global__ void k_split_halves(const bf16 *__restrict__ x, bf16 *__restrict__ a,
                               bf16 *__restrict__ b, int rows, int heads, int dim) {
    pdl_trigger();
    pdl_wait_launder(x, a, b);
    int r = blockIdx.x;
    int h = blockIdx.y;
    if (r >= rows || h >= heads) return;
    const bf16 *src = x + ((size_t)r * heads + h) * 2 * dim;
    bf16 *da = a + ((size_t)r * heads + h) * dim;
    bf16 *db = b + ((size_t)r * heads + h) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        da[i] = src[i];
        db[i] = src[dim + i];
    }
}

extern "C" int ty_split_halves(const void *x, void *a, void *b, int rows, int heads,
                               int dim, void *stream) {
    int threads = dim < 1024 ? ((dim + 31) / 32) * 32 : 1024;
    if (threads < 32) threads = 32;
    dim3 grid(rows, heads);
    launch_pdl(k_split_halves, dim3(grid), dim3(threads), 0, (cudaStream_t)((cudaStream_t)stream), (const bf16 *)x, (bf16 *)a, (bf16 *)b, rows, heads, dim);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// out[r, c] = a[r, c] * b[r]   (b broadcast across the row)
__global__ void k_mul_row_scalar(const bf16 *__restrict__ a, const bf16 *__restrict__ b,
                                 bf16 *__restrict__ out, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float s = to_f(b[r]);
    const bf16 *arow = a + (size_t)r * cols;
    bf16 *orow = out + (size_t)r * cols;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) orow[i] = to_b(to_f(arow[i]) * s);
}

extern "C" int ty_mul_row_scalar(const void *a, const void *b, void *out, int rows,
                                 int cols, void *stream) {
    int threads = cols < 1024 ? ((cols + 31) / 32) * 32 : 1024;
    if (threads < 32) threads = 32;
    k_mul_row_scalar<<<rows, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)a, (const bf16 *)b, (bf16 *)out, rows, cols);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// out = bf16(silu(a)) * b, elementwise. Used by the shared expert (and by the
// routed experts' activation when that is not fused into the grouped GEMM).
// Upstream's `act_fn(gate_proj(x)) * up_proj(x)` runs on bf16 tensors, so the
// activation is a bf16 tensor before the multiply -- the same rounding the
// routed experts' fused epilogue applies.
__global__ void k_silu_mul(const bf16 *__restrict__ a, const bf16 *__restrict__ b,
                           bf16 *__restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = to_f(a[i]);
        out[i] = to_b(to_f(to_b(g / (1.f + expf(-g)))) * to_f(b[i]));
    }
}

extern "C" int ty_silu_mul(const void *a, const void *b, void *out, size_t n,
                           void *stream) {
    int threads = 256;
    k_silu_mul<<<(n + threads - 1) / threads, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)a, (const bf16 *)b, (bf16 *)out, n);
    TY_CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_scale(bf16 *__restrict__ x, size_t n, float scale) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = to_b(to_f(x[i]) * scale);
}

extern "C" int ty_scale(void *x, size_t n, float scale, void *stream) {
    int threads = 256;
    k_scale<<<(n + threads - 1) / threads, threads, 0, (cudaStream_t)stream>>>(
        (bf16 *)x, n, scale);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// Row-wise argmax over [rows, cols] bf16. Ties resolve to the lowest column,
// which is what torch.argmax does. `out_idx` is int32[rows]; `out_val` may be
// NULL when only the index is wanted.
__global__ void k_argmax(const bf16 *__restrict__ x, int *__restrict__ out_idx,
                         bf16 *__restrict__ out_val, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const bf16 *xr = x + (size_t)r * cols;

    float best = -INFINITY;
    int best_i = -1;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = to_f(xr[i]);
        if (v > best) {
            best = v;
            best_i = i;
        }
    }
    // reduce (value, index) pairs, keeping the lowest index on ties
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best, off);
        int oi = __shfl_down_sync(0xffffffff, best_i, off);
        if (ov > best || (ov == best && oi < best_i)) {
            best = ov;
            best_i = oi;
        }
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sv[warp] = best;
        si[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        int nw = (blockDim.x + 31) / 32;
        float v = (lane < nw) ? sv[lane] : -INFINITY;
        int i = (lane < nw) ? si[lane] : INT_MAX;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, v, off);
            int oi = __shfl_down_sync(0xffffffff, i, off);
            if (ov > v || (ov == v && oi < i)) {
                v = ov;
                i = oi;
            }
        }
        if (lane == 0) {
            out_idx[r] = i;
            if (out_val) out_val[r] = to_b(v);
        }
    }
}

extern "C" int ty_argmax(const void *x, int *out_idx, void *out_val, int rows,
                         int cols, void *stream) {
    int threads = 256;
    k_argmax<<<rows, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, out_idx, (bf16 *)out_val, rows, cols);
    TY_CHECK(cudaGetLastError());
    return 0;
}


// --------------------------------------------------------------- gated RMSNorm
//
// Qwen4MoeTextRMSNormGated, with the gate activation chosen by the config's
// `output_gate_type` (which is "sigmoid" for Qwen4-35B-A3B, not the usual
// SiLU).  Upstream rounds to bf16 three times; we reproduce all three so the
// error does not accumulate over 30+ DeltaNet layers:
//
//   h  = bf16(x * rsqrt(mean(x^2) + eps))
//   h  = bf16(w * h)
//   out = bf16(h * act(gate))
//
// activation: 0 = SiLU, 1 = sigmoid.
__global__ void k_norm_gated(const bf16 *__restrict__ x, const bf16 *__restrict__ w,
                             const bf16 *__restrict__ gate, bf16 *__restrict__ out,
                             int rows, int dim, float eps, int activation) {
    pdl_trigger();
    pdl_wait_launder(x, w, gate, out);
    const int r = blockIdx.x;
    if (r >= rows) return;
    const bf16 *xr = x + (size_t)r * dim;
    const bf16 *gr = gate + (size_t)r * dim;
    bf16 *orow = out + (size_t)r * dim;

    float sum = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = to_f(xr[i]);
        sum += v * v;
    }
    __shared__ float red[32];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = 0.f;
        for (int i = 0; i < (blockDim.x + 31) / 32; ++i) v += red[i];
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / (float)dim + eps);

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float n = to_f(to_b(to_f(xr[i]) * inv));
        const float h = to_f(to_b(to_f(w[i]) * n));
        const float g = to_f(gr[i]);
        const float a = activation == 1 ? 1.f / (1.f + expf(-g)) : g / (1.f + expf(-g));
        orow[i] = to_b(h * a);
    }
}

extern "C" int ty_norm_gated(const void *x, const void *w, const void *gate, void *out,
                             int rows, int dim, float eps, int activation, void *stream) {
    if (dim <= 0 || rows <= 0) return 0;
    if (activation != 0 && activation != 1) return -1;
    int threads = dim < 1024 ? ((dim + 31) / 32) * 32 : 1024;
    if (threads < 32) threads = 32;
    launch_pdl(k_norm_gated, dim3(rows), dim3(threads), 0, (cudaStream_t)((cudaStream_t)stream), (const bf16 *)x, (const bf16 *)w, (const bf16 *)gate, (bf16 *)out, rows, dim, eps,
        activation);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ------------------------------------------- fused DeltaNet conv + split
//
// `k_causal_conv1d_slots` walks every row of a segment sequentially inside one
// thread, so a 4096-row prefill ran 8192 threads for 4096 dependent steps each
// (1.58 ms per layer).  This version tiles time as well as channels: each
// thread produces `TY_CONV_TT` rows of two adjacent channels and rebuilds its
// K-1 history from the input rows (or the slot's conv state at a segment
// start).  The arithmetic per output is identical -- fp32, weights applied
// oldest-first, one bf16 rounding after SiLU -- so the result is bit-identical
// to the sequential kernel.
//
// The output goes straight into the three q|k|v tensors the delta rule wants,
// which removes `k_split_cols3`.  The input is left intact (no in-place), and
// the conv state is advanced by a second, tiny kernel that runs after every
// read of the old state has finished -- except when T <= TY_CONV_TT (decode,
// verify): then each thread owns its channels for every row and advances
// their state itself at the end.
#define TY_CONV_TT 16

__device__ __forceinline__ int ty_find_group(const int *__restrict__ gs, int n, int t) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (gs[mid] <= t) lo = mid; else hi = mid - 1;
    }
    return lo;
}

__global__ void k_conv1d_split3(const bf16 *__restrict__ x, const bf16 *__restrict__ w,
                                const bf16 *__restrict__ state_base,
                                const int *__restrict__ group_start,
                                const int *__restrict__ group_slot,
                                bf16 *__restrict__ oa, bf16 *__restrict__ ob,
                                bf16 *__restrict__ oc, int T, int d0, int d1, int d2,
                                int K, int silu, int n_groups, int fuse_state) {
    pdl_trigger();
    const int C = d0 + d1 + d2;
    const int c = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    // the conv weights are constant: load them before waiting on the producer
    // of x (.cs loads stay above the wait; .nc ones would be sunk below it)
    float w0[8], w1[8];
    if (c < C)
        for (int k = 0; k < K; ++k) {
            w0[k] = to_f(__ldcs(w + (size_t)c * K + k));
            w1[k] = to_f(__ldcs(w + (size_t)(c + 1) * K + k));
        }
    pdl_wait_launder(x, w, state_base, group_start, group_slot, oa, ob, oc);
    if (c >= C) return;
    const int ta = blockIdx.y * TY_CONV_TT;
    if (ta >= T) return;
    const int tb = min(T, ta + TY_CONV_TT);
    bf16 *dst;
    int dc, dd;
    if (c < d0) { dst = oa; dc = c; dd = d0; }
    else if (c < d0 + d1) { dst = ob; dc = c - d0; dd = d1; }
    else { dst = oc; dc = c - d0 - d1; dd = d2; }

    // win[i] = input at time t-i for the current row t (i = 0..K-1)
    float h0[8], h1[8];
    int g = ty_find_group(group_start, n_groups, ta);
    int gs = group_start[g];
    int ge = (g + 1 < n_groups) ? group_start[g + 1] : T;
    auto load_hist = [&](int t) {
        // fill h[1..K-1] = input at t-1 .. t-(K-1)
        const bf16 *st = state_base + (size_t)group_slot[g] * C * (K - 1);
        for (int i = 1; i < K; ++i) {
            const int r = t - i;
            if (r >= gs) {
                const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162 *>(x + (size_t)r * C + c);
                h0[i] = __low2float(v); h1[i] = __high2float(v);
            } else {
                const int idx = (K - 1) - (gs - r);
                h0[i] = to_f(st[(size_t)c * (K - 1) + idx]);
                h1[i] = to_f(st[(size_t)(c + 1) * (K - 1) + idx]);
            }
        }
    };
    load_hist(ta);
    for (int t = ta; t < tb; ++t) {
        if (t >= ge) {
            g += 1;
            gs = group_start[g];
            ge = (g + 1 < n_groups) ? group_start[g + 1] : T;
            load_hist(t);
        }
        const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162 *>(x + (size_t)t * C + c);
        h0[0] = __low2float(v); h1[0] = __high2float(v);
        float a0 = 0.f, a1 = 0.f;
        for (int k = 0; k < K; ++k) {
            a0 += w0[k] * h0[K - 1 - k];
            a1 += w1[k] * h1[K - 1 - k];
        }
        if (silu) {
            a0 = a0 / (1.f + expf(-a0));
            a1 = a1 / (1.f + expf(-a1));
        }
        *reinterpret_cast<__nv_bfloat162 *>(dst + (size_t)t * dd + dc) = __floats2bfloat162_rn(a0, a1);
        for (int i = K - 1; i > 0; --i) { h0[i] = h0[i - 1]; h1[i] = h1[i - 1]; }
    }
    if (!fuse_state) return;
    // One row block covers every row (T <= TY_CONV_TT), so this thread has done
    // all the reads of its two channels' old state and can advance it itself
    // (k_conv1d_state_update, inlined).
    bf16 *stw = const_cast<bf16 *>(state_base);
    for (int gg = 0; gg < n_groups; ++gg) {
        const int s0 = group_start[gg];
        const int s1 = (gg + 1 < n_groups) ? group_start[gg + 1] : T;
        bf16 *st = stw + (size_t)group_slot[gg] * C * (K - 1);
        bf16 n0[8], n1[8];
        for (int j = 0; j < K - 1; ++j) {
            const int r = s1 - (K - 1) + j;
            if (r >= s0) {
                n0[j] = x[(size_t)r * C + c];
                n1[j] = x[(size_t)r * C + c + 1];
            } else {
                const int idx = (K - 1) - (s0 - r);
                n0[j] = st[(size_t)c * (K - 1) + idx];
                n1[j] = st[(size_t)(c + 1) * (K - 1) + idx];
            }
        }
        for (int j = 0; j < K - 1; ++j) {
            st[(size_t)c * (K - 1) + j] = n0[j];
            st[(size_t)(c + 1) * (K - 1) + j] = n1[j];
        }
    }
}

// Prefill form of k_conv1d_split3: 8 channels per thread (16 B loads and
// stores instead of 4 B) and the tile's TY_CONV_TT input rows loaded up front,
// so they are all in flight together.  Per element the arithmetic is
// k_conv1d_split3's (same products, same order, same silu), so the outputs
// are bit-identical.  Needs d0, d1, d2 % 8 == 0 (an 8-channel group never
// straddles two outputs).
template <int K>
__global__ void __launch_bounds__(128) k_conv1d_split3_v8(
    const bf16 *__restrict__ x, const bf16 *__restrict__ w, const bf16 *__restrict__ state_base,
    const int *__restrict__ group_start, const int *__restrict__ group_slot,
    bf16 *__restrict__ oa, bf16 *__restrict__ ob, bf16 *__restrict__ oc, int T, int d0, int d1,
    int d2, int silu, int n_groups) {
    const int C = d0 + d1 + d2;
    const int c = 8 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    const int ta = blockIdx.y * TY_CONV_TT;
    if (ta >= T) return;
    const int tb = min(T, ta + TY_CONV_TT);
    uint4 xr[TY_CONV_TT];
#pragma unroll
    for (int j = 0; j < TY_CONV_TT; ++j)
        if (ta + j < tb) xr[j] = *reinterpret_cast<const uint4 *>(x + (size_t)(ta + j) * C + c);
    float wv[8][K];
#pragma unroll
    for (int q = 0; q < 8; ++q)
#pragma unroll
        for (int k = 0; k < K; ++k) wv[q][k] = to_f(w[(size_t)(c + q) * K + k]);
    bf16 *dst;
    int dc, dd;
    if (c < d0) { dst = oa; dc = c; dd = d0; }
    else if (c < d0 + d1) { dst = ob; dc = c - d0; dd = d1; }
    else { dst = oc; dc = c - d0 - d1; dd = d2; }

    float h[8][K];  // h[q][i] = input of channel c+q at row t-i
    int g = ty_find_group(group_start, n_groups, ta);
    int gs = group_start[g];
    int ge = (g + 1 < n_groups) ? group_start[g + 1] : T;
    auto load_hist = [&](int t) {
        const bf16 *st = state_base + (size_t)group_slot[g] * C * (K - 1);
#pragma unroll
        for (int i = 1; i < K; ++i) {
            const int r = t - i;
            if (r >= gs) {
                const uint4 v = *reinterpret_cast<const uint4 *>(x + (size_t)r * C + c);
                const bf16 *vb = reinterpret_cast<const bf16 *>(&v);
#pragma unroll
                for (int q = 0; q < 8; ++q) h[q][i] = to_f(vb[q]);
            } else {
                const int idx = (K - 1) - (gs - r);
#pragma unroll
                for (int q = 0; q < 8; ++q) h[q][i] = to_f(st[(size_t)(c + q) * (K - 1) + idx]);
            }
        }
    };
    load_hist(ta);
#pragma unroll
    for (int j = 0; j < TY_CONV_TT; ++j) {
        const int t = ta + j;
        if (t >= tb) break;
        if (t >= ge) {
            g += 1;
            gs = group_start[g];
            ge = (g + 1 < n_groups) ? group_start[g + 1] : T;
            load_hist(t);
        }
        const bf16 *vb = reinterpret_cast<const bf16 *>(&xr[j]);
        uint4 o;
        bf16 *ob8 = reinterpret_cast<bf16 *>(&o);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            h[q][0] = to_f(vb[q]);
            float a = 0.f;
#pragma unroll
            for (int k = 0; k < K; ++k) a += wv[q][k] * h[q][K - 1 - k];
            if (silu) a = a / (1.f + expf(-a));
            ob8[q] = to_b(a);
#pragma unroll
            for (int i = K - 1; i > 0; --i) h[q][i] = h[q][i - 1];
        }
        *reinterpret_cast<uint4 *>(dst + (size_t)t * dd + dc) = o;
    }
}

// new_state[j] = input at row (end - (K-1) + j), taken from the old state when
// the segment is shorter than K-1.
__global__ void k_conv1d_state_update(const bf16 *__restrict__ x, bf16 *__restrict__ state_base,
                                      const int *__restrict__ group_start,
                                      const int *__restrict__ group_slot, int T, int C,
                                      int K, int n_groups) {
    pdl_trigger();
    pdl_wait_launder(x, state_base, group_start, group_slot);
    const int g = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups || c >= C) return;
    const int gs = group_start[g];
    const int ge = (g + 1 < n_groups) ? group_start[g + 1] : T;
    bf16 *st = state_base + (size_t)group_slot[g] * C * (K - 1) + (size_t)c * (K - 1);
    bf16 old[8], nw[8];
    for (int j = 0; j < K - 1; ++j) old[j] = st[j];
    for (int j = 0; j < K - 1; ++j) {
        const int r = ge - (K - 1) + j;
        nw[j] = (r >= gs) ? x[(size_t)r * C + c] : old[(K - 1) - (gs - r)];
    }
    for (int j = 0; j < K - 1; ++j) st[j] = nw[j];
}

extern "C" int ty_conv1d_split3(const void *x, const void *w, void *state_base,
                                const int *group_start, const int *group_slot, void *a,
                                void *b, void *c, int T, int d0, int d1, int d2, int K,
                                int silu, int n_groups, void *stream) {
    if (K > 8 || (d0 & 1) || (d1 & 1) || (d2 & 1)) return -1;
    if (n_groups <= 0 || T <= 0) return 0;
    const int C = d0 + d1 + d2;
    const int threads = 128;
    dim3 grid((C / 2 + threads - 1) / threads, (T + TY_CONV_TT - 1) / TY_CONV_TT);
    const int fuse = T <= TY_CONV_TT;
    if (!fuse && K == 4 && (d0 % 8) == 0 && (d1 % 8) == 0 && (d2 % 8) == 0) {
        dim3 g8((C / 8 + threads - 1) / threads, (T + TY_CONV_TT - 1) / TY_CONV_TT);
        k_conv1d_split3_v8<4><<<g8, threads, 0, (cudaStream_t)stream>>>(
            (const bf16 *)x, (const bf16 *)w, (const bf16 *)state_base, group_start, group_slot,
            (bf16 *)a, (bf16 *)b, (bf16 *)c, T, d0, d1, d2, silu, n_groups);
        TY_CHECK(cudaGetLastError());
        dim3 g2((C + 255) / 256, n_groups);
        launch_pdl(k_conv1d_state_update, dim3(g2), dim3(256), 0, (cudaStream_t)((cudaStream_t)stream), (const bf16 *)x, (bf16 *)state_base, group_start, group_slot, T, C, K, n_groups);
        TY_CHECK(cudaGetLastError());
        return 0;
    }
    launch_pdl(k_conv1d_split3, dim3(grid), dim3(threads), 0, (cudaStream_t)((cudaStream_t)stream), (const bf16 *)x, (const bf16 *)w, (const bf16 *)state_base, group_start, group_slot,
        (bf16 *)a, (bf16 *)b, (bf16 *)c, T, d0, d1, d2, K, silu, n_groups, fuse);
    TY_CHECK(cudaGetLastError());
    if (fuse) return 0;
    dim3 g2((C + 255) / 256, n_groups);
    launch_pdl(k_conv1d_state_update, dim3(g2), dim3(256), 0, (cudaStream_t)((cudaStream_t)stream), (const bf16 *)x, (bf16 *)state_base, group_start, group_slot, T, C, K, n_groups);
    TY_CHECK(cudaGetLastError());
    return 0;
}
