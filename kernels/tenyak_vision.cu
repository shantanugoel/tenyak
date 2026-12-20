// tenyak vision-tower kernels (the Qwen4-MoE vision encoder).
//
// Conventions (the same as the rest of tenyak):
//   * tensors are row-major;
//   * activations and weights are bf16, reductions are fp32;
//   * a "linear layer" is stored like torch: W[out, in], so the canonical GEMM
//     is C[m, n] = A[m, k] * W[n, k]^T.
//
// This file is self-contained on purpose: the vision tower owns a private
// cuBLASLt handle so it can use the **bias epilogue**.  Upstream's
// `F.linear` adds the bias to the fp32 accumulator and rounds to bf16 once;
// adding the bias in a separate kernel would round twice, which is a whole
// extra bf16 ulp of error on every projection.
//
// Layouts
//   * activations:  [tokens, hidden] bf16
//   * qkv output:   [tokens, 3 * num_heads * head_dim] bf16, i.e. upstream's
//     `reshape(seq, 3, num_heads, head_dim)` order: q at [0, H*D), k at
//     [H*D, 2*H*D), v at [2*H*D, 3*H*D).
//   * attention:    q/k/v are [tokens, heads, head_dim] bf16 (head-major
//     inside a token), the output is [tokens, heads * head_dim] bf16.

#include <cmath>
#include <cstdint>
#include "tenyak_api.h"
#include "ty_common.cuh"
#include "ty_mma.cuh"

static __device__ __forceinline__ float to_f(bf16 v) { return ty_to_f(v); }
static __device__ __forceinline__ bf16 to_b(float v) { return ty_to_b(v); }

// ---------------------------------------------------------------- LayerNorm
//
// out = (x - mean) * rsqrt(var + eps) * w + b.  Upstream's `nn.LayerNorm` on a
// bf16 tensor accumulates in fp32 and rounds once, so this does too.

__global__ void k_vision_layernorm(const bf16 *__restrict__ x,
                                    const bf16 *__restrict__ w,
                                    const bf16 *__restrict__ b,
                                    bf16 *__restrict__ out, int dim, float eps) {
    int r = blockIdx.x;
    const bf16 *xr = x + (size_t)r * dim;
    bf16 *orow = out + (size_t)r * dim;

    __shared__ float red[64];

    float sum = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += to_f(xr[i]);
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, off);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x + 31) / 32) ? red[threadIdx.x] : 0.f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    float mean = red[0] / (float)dim;

    __syncthreads();  // everybody has read `mean`; `red` is free again
    float var = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float d = to_f(xr[i]) - mean;
        var += d * d;
    }
    for (int off = 16; off > 0; off >>= 1)
        var += __shfl_down_sync(0xffffffff, var, off);
    if ((threadIdx.x & 31) == 0) red[32 + (threadIdx.x >> 5)] = var;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x + 31) / 32) ? red[32 + threadIdx.x] : 0.f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (threadIdx.x == 0) red[32] = v;
    }
    __syncthreads();
    float rstd = rsqrtf(red[32] / (float)dim + eps);

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = (to_f(xr[i]) - mean) * rstd;
        v = v * to_f(w[i]) + to_f(b[i]);
        orow[i] = to_b(v);
    }
}

extern "C" int ty_vision_layernorm(const void *x, const void *w, const void *b,
                                    void *out, int rows, int dim, float eps,
                                    void *stream) {
    int threads = dim < 1024 ? ((dim + 31) / 32) * 32 : 1024;
    if (threads < 32) threads = 32;
    k_vision_layernorm<<<rows, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, (const bf16 *)w, (const bf16 *)b, (bf16 *)out, dim, eps);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// --------------------------------------------------------------- GELU
//
// The tower uses *two different* GELUs: the MLP uses `gelu_pytorch_tanh`
// (upstream's `ACT2FN[hidden_act]`), the merger uses plain `nn.GELU()`, which
// is the exact erf form.  Both compute in fp32 and round once.

__global__ void k_vision_gelu_tanh(bf16 *x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = to_f(x[i]);
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    float inner = k * (v + 0.044715f * v * v * v);
    x[i] = to_b(0.5f * v * (1.0f + tanhf(inner)));
}

extern "C" int ty_vision_gelu_tanh(void *x, size_t n, void *stream) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    k_vision_gelu_tanh<<<blocks, threads, 0, (cudaStream_t)stream>>>((bf16 *)x, n);
    TY_CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_vision_gelu_erf(bf16 *x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = to_f(x[i]);
    x[i] = to_b(0.5f * v * (1.0f + erff(v * 0.7071067811865476f)));
}

extern "C" int ty_vision_gelu_erf(void *x, size_t n, void *stream) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    k_vision_gelu_erf<<<blocks, threads, 0, (cudaStream_t)stream>>>((bf16 *)x, n);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// SiLU, used only by visioncheck's negative control: it is a *genuinely* wrong
// activation for this tower, and the control needs something that is not merely
// a different-but-equivalent rounding of the right function.
__global__ void k_vision_silu(bf16 *x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = to_f(x[i]);
    x[i] = to_b(v / (1.0f + __expf(-v)));
}

extern "C" int ty_vision_silu(void *x, size_t n, void *stream) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    k_vision_silu<<<blocks, threads, 0, (cudaStream_t)stream>>>((bf16 *)x, n);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ------------------------------------------------- position-embed resample
//
// The learned position table is a 48x48 grid that upstream bilinearly
// resamples to each image's patch grid (align_corners=True) and then weights
// and sums over the four neighbours.  The host computes the four tap indices
// and their weights exactly like `get_vision_interpolation_indices_and_weights`
// and this kernel does the gather + weighted sum:
//
//   out[p, d] = sum_t w[p, t] * table[idx[p, t], d]
//
// in fp32, rounded once to bf16 (upstream casts the fp32 sum to bf16 before
// adding it to the patch embedding).

__global__ void k_vision_pos_embed(const bf16 *__restrict__ table,
                                    const int *__restrict__ idx,
                                    const float *__restrict__ w,
                                    bf16 *__restrict__ out, int dim) {
    int p = blockIdx.x;
    const float *wp = w + (size_t)p * 4;
    const int *ip = idx + (size_t)p * 4;
    bf16 *orow = out + (size_t)p * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float s = 0.f;
        for (int t = 0; t < 4; ++t) {
            s += wp[t] * to_f(table[(size_t)ip[t] * dim + d]);
        }
        orow[d] = to_b(s);
    }
}

extern "C" int ty_vision_pos_embed(const void *table, const void *indices,
                                    const void *weights, void *out, int patches,
                                    int dim, void *stream) {
    int threads = dim < 1024 ? dim : 1024;
    k_vision_pos_embed<<<patches, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)table, (const int *)indices, (const float *)weights,
        (bf16 *)out, dim);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ------------------------------------------------------------- axial RoPE
//
// Upstream's `apply_rotary_pos_emb_vision`: q and k are cast to fp32, rotated
// with the `rotate_half` convention against a per-token cos/sin of width
// head_dim (the frequency vector concatenated with itself), and cast back.
//
//   q'[d] = q[d] * cos[d] + rotate_half(q)[d] * sin[d]
//   rotate_half(q)[d] = -q[d + D/2]  for d <  D/2
//                     =  q[d - D/2]  for d >= D/2
//
// Out of place: a thread needs the partner element, so an in-place kernel
// would race with itself.

// `src` and `dst` are both strided: the element (token, head, dim) lives at
// `base[token * row + col + head * dim + dim]`.  The qkv buffer is
// [q | k | v] per token and the rope buffer is [q | k] per token, so the
// column offset differs between them.
__global__ void k_vision_rope_axial(const bf16 *__restrict__ src,
                                     bf16 *__restrict__ dst,
                                     const float *__restrict__ cos,
                                     const float *__restrict__ sin, int heads,
                                     int dim, int src_col, int src_row,
                                     int dst_col, int dst_row, size_t total) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += stride) {
        int d = (int)(i % (size_t)dim);
        size_t th = i / (size_t)dim;   // token * heads + head
        size_t t = th / (size_t)heads;
        size_t h = th - t * (size_t)heads;
        float c = cos[t * (size_t)dim + d];
        float s = sin[t * (size_t)dim + d];
        size_t so = t * (size_t)src_row + (size_t)src_col + h * (size_t)dim + d;
        float xh = to_f(src[so]);
        int partner = (d + dim / 2) % dim;
        float xp = to_f(src[so - (size_t)d + (size_t)partner]);
        float rot = (d < dim / 2) ? -xp : xp;
        size_t dof = t * (size_t)dst_row + (size_t)dst_col + h * (size_t)dim + d;
        dst[dof] = to_b(xh * c + rot * s);
    }
}

extern "C" int ty_vision_rope_axial(const void *src, void *dst, const void *cos,
                                     const void *sin, int tokens, int heads,
                                     int dim, int src_col, int src_row,
                                     int dst_col, int dst_row, void *stream) {
    size_t total = (size_t)tokens * (size_t)heads * (size_t)dim;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    if (blocks < 1) blocks = 1;
    if (blocks > 4096) blocks = 4096;
    k_vision_rope_axial<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)src, (bf16 *)dst, (const float *)cos, (const float *)sin,
        heads, dim, src_col, src_row, dst_col, dst_row, total);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ------------------------------------------------------------ pairwise RoPE
//
// Inkling2's 2D axial pairwise RoPE: pairs (2k, 2k+1) rotate together in
// fp32 and round back to bf16:
//
//   y[2k]   = x[2k]   * cos[2k]   - x[2k+1] * sin[2k]
//   y[2k+1] = x[2k+1] * cos[2k+1] + x[2k]   * sin[2k+1]

__global__ void k_vision_rope_pairwise(const bf16 *__restrict__ src,
                                       bf16 *__restrict__ dst,
                                       const float *__restrict__ cos,
                                       const float *__restrict__ sin,
                                       int heads, int dim, int src_col,
                                       int src_row, int dst_col, int dst_row,
                                       size_t total) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += stride) {
        int d = (int)(i % (size_t)dim);
        size_t th = i / (size_t)dim;
        size_t t = th / (size_t)heads;
        size_t h = th - t * (size_t)heads;
        float c = cos[t * (size_t)dim + d];
        float s = sin[t * (size_t)dim + d];
        size_t so = t * (size_t)src_row + (size_t)src_col + h * (size_t)dim + d;
        float xh = to_f(src[so]);
        int partner = d ^ 1;
        float xp = to_f(src[so - (size_t)d + (size_t)partner]);
        float rot = ((d & 1) == 0) ? -xp : xp;
        size_t dof = t * (size_t)dst_row + (size_t)dst_col + h * (size_t)dim + d;
        dst[dof] = to_b(xh * c + rot * s);
    }
}

extern "C" int ty_vision_rope_pairwise(const void *src, void *dst,
                                        const void *cos, const void *sin,
                                        int tokens, int heads, int dim,
                                        int src_col, int src_row, int dst_col,
                                        int dst_row, void *stream) {
    size_t total = (size_t)tokens * (size_t)heads * (size_t)dim;
    if (total == 0) return 0;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    if (blocks > 4096) blocks = 4096;
    k_vision_rope_pairwise<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)src, (bf16 *)dst, (const float *)cos, (const float *)sin,
        heads, dim, src_col, src_row, dst_col, dst_row, total);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ------------------------------------------------------ Inkling2 vision ops

// resid = bf16(f32(resid) + f32(bf16(f32(gamma) * f32(x))))
__global__ void k_vision_layerscale_add(const bf16 *__restrict__ x,
                                        const bf16 *__restrict__ gamma,
                                        bf16 *__restrict__ resid, int dim,
                                        size_t total) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        int col = (int)(i % (size_t)dim);
        bf16 scaled = to_b(to_f(gamma[col]) * to_f(x[i]));
        resid[i] = to_b(to_f(resid[i]) + to_f(scaled));
    }
}

extern "C" int ty_vision_layerscale_add(const void *x, const void *gamma,
                                        void *resid, int rows, int dim,
                                        void *stream) {
    size_t total = (size_t)rows * (size_t)dim;
    if (total == 0) return 0;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    k_vision_layerscale_add<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, (const bf16 *)gamma, (bf16 *)resid, dim, total);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// FP32 [n_tokens, merge, patch, merge, patch, channels] ->
// BF16 [n_tokens * merge * merge, patch * patch * channels] (transpose dims 2, 3)
__global__ void k_vision_unmerge_patches(const float *__restrict__ src,
                                         bf16 *__restrict__ dst, int merge,
                                         int patch, int channels,
                                         size_t total) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int patch_c = patch * channels;
    int patch_elems = patch * patch_c;
    size_t row = i / (size_t)patch_elems;
    int col = (int)(i - row * (size_t)patch_elems);
    int mm = merge * merge;
    size_t tok = row / (size_t)mm;
    int m = (int)(row - tok * (size_t)mm);
    int my = m / merge;
    int mx = m - my * merge;
    int py = col / patch_c;
    int rem = col - py * patch_c;
    size_t src_idx =
        ((((tok * (size_t)merge + (size_t)my) * (size_t)patch + (size_t)py) *
              (size_t)merge +
          (size_t)mx) *
             (size_t)patch_c) +
        (size_t)rem;
    dst[i] = to_b(src[src_idx]);
}

extern "C" int ty_vision_unmerge_patches(const void *pixel_values, void *out,
                                         int n_tokens, int merge, int patch,
                                         int channels, void *stream) {
    if (n_tokens <= 0) return 0;
    if (merge <= 0 || patch <= 0 || channels <= 0) return -1;
    size_t total = (size_t)n_tokens * (size_t)merge * (size_t)merge *
                   (size_t)patch * (size_t)patch * (size_t)channels;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    k_vision_unmerge_patches<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        (const float *)pixel_values, (bf16 *)out, merge, patch, channels, total);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// Place cls_emb = bf16(f32(class_emb) + f32(cls_pos_emb)) at cu_seqlens[img]
// and patch_emb[p] + pos_emb[p] at patch_index[p].
__global__ void k_vision_scatter_cls_and_patches(
    const bf16 *__restrict__ class_emb, const bf16 *__restrict__ cls_pos_emb,
    const bf16 *__restrict__ patch_emb, const bf16 *__restrict__ pos_emb,
    const int *__restrict__ cu_seqlens, const int *__restrict__ patch_index,
    bf16 *__restrict__ out, int num_images, int dim) {
    int r = blockIdx.x;
    if (r < num_images) {
        int dst_row = cu_seqlens[r];
        bf16 *orow = out + (size_t)dst_row * dim;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            orow[d] = to_b(to_f(class_emb[d]) + to_f(cls_pos_emb[d]));
        }
    } else {
        int p = r - num_images;
        int dst_row = patch_index[p];
        const bf16 *pe = patch_emb + (size_t)p * dim;
        const bf16 *pos = pos_emb + (size_t)p * dim;
        bf16 *orow = out + (size_t)dst_row * dim;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            orow[d] = to_b(to_f(pe[d]) + to_f(pos[d]));
        }
    }
}

extern "C" int ty_vision_scatter_cls_and_patches(
    const void *class_emb, const void *cls_pos_emb, const void *patch_emb,
    const void *pos_emb, const void *cu_seqlens, const void *patch_index,
    void *out, int num_images, int num_patches, int dim, void *stream) {
    int total_rows = num_images + num_patches;
    if (total_rows <= 0 || dim <= 0) return 0;
    int threads = dim < 1024 ? dim : 1024;
    if (threads < 32) threads = 32;
    k_vision_scatter_cls_and_patches<<<total_rows, threads, 0,
                                       (cudaStream_t)stream>>>(
        (const bf16 *)class_emb, (const bf16 *)cls_pos_emb,
        (const bf16 *)patch_emb, (const bf16 *)pos_emb,
        (const int *)cu_seqlens, (const int *)patch_index, (bf16 *)out,
        num_images, dim);
    TY_CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_vision_gather_patches(const bf16 *__restrict__ src,
                                        const int *__restrict__ patch_index,
                                        bf16 *__restrict__ out, int dim) {
    int p = blockIdx.x;
    int s = patch_index[p];
    const bf16 *srow = src + (size_t)s * dim;
    bf16 *orow = out + (size_t)p * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        orow[d] = srow[d];
    }
}

extern "C" int ty_vision_gather_patches(const void *src,
                                        const void *patch_index, void *out,
                                        int num_patches, int dim,
                                        void *stream) {
    if (num_patches <= 0 || dim <= 0) return 0;
    int threads = dim < 1024 ? dim : 1024;
    if (threads < 32) threads = 32;
    k_vision_gather_patches<<<num_patches, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)src, (const int *)patch_index, (bf16 *)out, dim);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ----------------------------------------------------- NemoChonk patch merger
//
// Pixtral's PatchMerger views each image's raster patches as an (rows, cols)
// grid and unfolds each 2x2 block in channel-major order: the output row is
// [p0[d], p1[d], p2[d], p3[d]] per feature d (feature outer, block patch
// raster inner), NOT the patch-major concatenation [p0[0..H], p1[0..H], ...].
// `patch_major` selects the wrong layout for visioncheck's negative control.
__global__ void k_vision_nemo_merge(const bf16 *__restrict__ src,
                                    bf16 *__restrict__ dst, int rows, int cols,
                                    int hidden, int patch_major) {
    const int blocks_w = cols / 2;
    const int m = blockIdx.x;
    const int br = m / blocks_w;
    const int bc = m - br * blocks_w;
    const size_t p0 = (size_t)(2 * br) * (size_t)cols + (size_t)(2 * bc);
    const size_t p1 = p0 + 1;
    const size_t p2 = p0 + (size_t)cols;
    const size_t p3 = p2 + 1;
    const bf16 *r0 = src + p0 * (size_t)hidden;
    const bf16 *r1 = src + p1 * (size_t)hidden;
    const bf16 *r2 = src + p2 * (size_t)hidden;
    const bf16 *r3 = src + p3 * (size_t)hidden;
    bf16 *o = dst + (size_t)m * (size_t)hidden * 4;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        if (patch_major) {
            o[(size_t)0 * hidden + d] = r0[d];
            o[(size_t)1 * hidden + d] = r1[d];
            o[(size_t)2 * hidden + d] = r2[d];
            o[(size_t)3 * hidden + d] = r3[d];
        } else {
            o[(size_t)4 * d + 0] = r0[d];
            o[(size_t)4 * d + 1] = r1[d];
            o[(size_t)4 * d + 2] = r2[d];
            o[(size_t)4 * d + 3] = r3[d];
        }
    }
}

extern "C" int ty_vision_nemo_merge(const void *src, void *dst, int rows,
                                    int cols, int hidden, int patch_major,
                                    void *stream) {
    if (rows <= 0 || cols <= 0 || hidden <= 0) return 0;
    if ((rows & 1) != 0 || (cols & 1) != 0) return -1;
    int blocks = (rows / 2) * (cols / 2);
    int threads = hidden < 256 ? ((hidden + 31) / 32) * 32 : 256;
    if (threads < 32) threads = 32;
    k_vision_nemo_merge<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)src, (bf16 *)dst, rows, cols, hidden, patch_major);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ------------------------------------------------------------- attention
//
// Non-causal, full attention **within one temporal frame** (upstream's
// `cu_seqlens` = repeat_interleave(h*w, t), `merge_temporal=False`): every
// token of a frame attends to every other token of that frame, and frames never
// see each other.  There is no window attention, no causal mask and no padding
// mask in this config — `Qwen4MoeVisionAttention` passes `attention_mask=None`
// and `is_causal=False` to sdpa, and the scaling is `head_dim ** -0.5`.
//
// Two implementations live here:
//
//   * `k_vision_attn`      — the original FMA (CUDA-core) flash-attention
//     kernel.  Correct, ~5 TFLOP/s, kept as the reference and as the fallback
//     for shapes the tensor-core path cannot take.
//   * `k_vision_attn_mma`  — the same algorithm on bf16 tensor cores
//     (`mma.m16n8k16`), ~4-8x faster.  Selected by `variant == 1`.
//
// Both are flash-attention style: one block per (segment, head, query tile), an
// online softmax over the key tiles, so the memory is O(tile) and not O(len^2).
//
// The head dim is a compile-time template parameter (`HD`: 72 for Qwen4,
// 64 for Inkling-2-Mini, 32 for tiny Inkling-2), keeping the register
// allocation static.

#define VBM 64      // queries per block
#define VBN 64      // keys per tile
#define VTHREADS 128
#define VROWS 4     // rows per thread in the score phase
#define VCOLS 8     // columns per thread in the score phase
#define VPROWS 4    // rows per thread in the P.V phase

template <int HD>
__global__ void k_vision_attn(const bf16 *__restrict__ q,
                               const bf16 *__restrict__ k,
                               const bf16 *__restrict__ v,
                               const int *__restrict__ cu_seqlens,
                               bf16 *__restrict__ out, int heads, int q_col,
                               int q_row, int k_col, int k_row, int v_col,
                               int v_row, float scale) {
    static_assert(HD % 8 == 0, "HD must be a multiple of 8");
    constexpr int VLD = HD + 4;      // padded shared-tile row stride (FMA)
    constexpr int VPDIMS = HD / 8;   // dims per thread in the P.V phase

    // The shared tiles are padded to VLD columns: the row stride then has a
    // different residue modulo 32 banks, which removes the bank conflict.
    __shared__ bf16 Qs[VBM][VLD];
    __shared__ bf16 Ks[VBN][VLD];
    __shared__ bf16 Vs[VBN][VLD];
    __shared__ float Ss[VBM][VBN];
    __shared__ float row_m[VBM];
    __shared__ float row_l[VBM];
    __shared__ float row_c[VBM];

    const int seg = blockIdx.z;
    const int head = blockIdx.y;
    const int qt = blockIdx.x;

    const int seg_start = cu_seqlens[seg];
    const int seg_end = cu_seqlens[seg + 1];
    const int q0 = seg_start + qt * VBM;
    if (q0 >= seg_end) return;
    const int nq = min(VBM, seg_end - q0);
    const int seg_len = seg_end - seg_start;
    const size_t hd = (size_t)heads * HD;  // the output's row stride

    const int tid = threadIdx.x;

    // ---- P.V phase mapping: thread owns VPROWS rows x VPDIMS dims ----
    const int pd_row0 = (tid / 8) * VPROWS;   // 16 row groups
    const int pd_dim0 = (tid % 8) * VPDIMS;   // 8 dim groups

    // ---- score phase mapping: thread owns VROWS rows x VCOLS cols ----
    const int sc_row0 = (tid / 8) * VROWS;    // 16 row groups
    const int sc_col0 = (tid % 8) * VCOLS;    // 8 column groups

    float acc[VPROWS][VPDIMS];
#pragma unroll
    for (int i = 0; i < VPROWS; ++i)
#pragma unroll
        for (int j = 0; j < VPDIMS; ++j) acc[i][j] = 0.f;

    if (tid < VBM) {
        row_m[tid] = -INFINITY;
        row_l[tid] = 0.f;
    }
    __syncthreads();

    // ---- load the query tile (rows past the segment are zeroed) ----
    for (int i = tid; i < VBM * HD; i += VTHREADS) {
        int r = i / HD, d = i - r * HD;
        Qs[r][d] = (r < nq)
                       ? q[(size_t)(q0 + r) * q_row + q_col +
                          (size_t)head * HD + d]
                       : (bf16)0;
    }
    __syncthreads();

    for (int kt = 0; kt < seg_len; kt += VBN) {
        const int kc = min(VBN, seg_len - kt);

        // ---- load the key / value tile ----
        for (int i = tid; i < VBN * HD; i += VTHREADS) {
            int c = i / HD, d = i - c * HD;
            bf16 kv = (c < kc) ? k[(size_t)(seg_start + kt + c) * k_row + k_col +
                                 (size_t)head * HD + d]
                               : (bf16)0;
            bf16 vv = (c < kc) ? v[(size_t)(seg_start + kt + c) * v_row + v_col +
                                 (size_t)head * HD + d]
                               : (bf16)0;
            Ks[c][d] = kv;
            Vs[c][d] = vv;
        }
        __syncthreads();

        // ---- scores: S[r][c] = scale * q[r] . k[c] ----
        float s[VROWS][VCOLS];
#pragma unroll
        for (int i = 0; i < VROWS; ++i)
#pragma unroll
            for (int j = 0; j < VCOLS; ++j) s[i][j] = 0.f;

        // Two dims per shared load: the tiles are bf16, so a 4-byte load
        // brings in a pair.  VLD is even, so every row stays 4-byte aligned.
        for (int d2 = 0; d2 < HD / 2; ++d2) {
            float2 qv[VROWS];
            float2 kv[VCOLS];
#pragma unroll
            for (int i = 0; i < VROWS; ++i) {
                __nv_bfloat162 q = *((const __nv_bfloat162 *)&Qs[sc_row0 + i][2 * d2]);
                qv[i] = __bfloat1622float2(q);
            }
#pragma unroll
            for (int j = 0; j < VCOLS; ++j) {
                __nv_bfloat162 k = *((const __nv_bfloat162 *)&Ks[sc_col0 + j][2 * d2]);
                kv[j] = __bfloat1622float2(k);
            }
#pragma unroll
            for (int i = 0; i < VROWS; ++i)
#pragma unroll
                for (int j = 0; j < VCOLS; ++j) {
                    s[i][j] += qv[i].x * kv[j].x;
                    s[i][j] += qv[i].y * kv[j].y;
                }
        }

        // ---- online softmax: row max over the tile ----
        float tmax[VROWS];
#pragma unroll
        for (int i = 0; i < VROWS; ++i) {
            float m = -INFINITY;
#pragma unroll
            for (int j = 0; j < VCOLS; ++j) {
                // columns past the end of the segment are -inf, not 0: a 0
                // would win the row max and could make every probability
                // underflow on a short frame.
                float x = (sc_col0 + j < kc) ? s[i][j] * scale : -INFINITY;
                s[i][j] = x;
                m = fmaxf(m, x);
            }
            tmax[i] = m;
        }
        // the 8 threads that share a row are 8 consecutive lanes
#pragma unroll
        for (int off = 1; off < 8; off <<= 1)
#pragma unroll
            for (int i = 0; i < VROWS; ++i)
                tmax[i] = fmaxf(tmax[i], __shfl_xor_sync(0xffffffff, tmax[i], off));

        float new_m[VROWS], corr[VROWS], tsum[VROWS];
#pragma unroll
        for (int i = 0; i < VROWS; ++i) {
            int r = sc_row0 + i;
            new_m[i] = fmaxf(row_m[r], tmax[i]);
            corr[i] = (row_m[r] == -INFINITY) ? 0.f : expf(row_m[r] - new_m[i]);
        }

        // ---- probabilities in place of the scores ----
#pragma unroll
        for (int i = 0; i < VROWS; ++i) {
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < VCOLS; ++j) {
                float p = (sc_col0 + j < kc) ? expf(s[i][j] - new_m[i]) : 0.f;
                s[i][j] = p;
                sum += p;
            }
            tsum[i] = sum;
        }
#pragma unroll
        for (int off = 1; off < 8; off <<= 1)
#pragma unroll
            for (int i = 0; i < VROWS; ++i)
                tsum[i] += __shfl_xor_sync(0xffffffff, tsum[i], off);

        if ((tid % 8) == 0) {
#pragma unroll
            for (int i = 0; i < VROWS; ++i) {
                int r = sc_row0 + i;
                row_c[r] = corr[i];
                row_m[r] = new_m[i];
                row_l[r] = row_l[r] * corr[i] + tsum[i];
            }
        }

        // ---- publish the probabilities ----
#pragma unroll
        for (int i = 0; i < VROWS; ++i)
#pragma unroll
            for (int j = 0; j < VCOLS; ++j)
                Ss[sc_row0 + i][sc_col0 + j] = s[i][j];
        __syncthreads();

        // ---- P.V ----
        for (int i = 0; i < VPROWS; ++i) {
            int r = pd_row0 + i;
            if (r >= nq) continue;
            float c = row_c[r];
#pragma unroll
            for (int j = 0; j < VPDIMS; ++j) acc[i][j] *= c;
        }
        for (int c = 0; c < kc; ++c) {
            float p[VPROWS];
            float vv[VPDIMS];
#pragma unroll
            for (int i = 0; i < VPROWS; ++i) {
                int r = pd_row0 + i;
                p[i] = (r < nq) ? Ss[r][c] : 0.f;
            }
#pragma unroll
            for (int j = 0; j < VPDIMS; ++j)
                vv[j] = to_f(Vs[c][pd_dim0 + j]);
#pragma unroll
            for (int i = 0; i < VPROWS; ++i)
#pragma unroll
                for (int j = 0; j < VPDIMS; ++j) acc[i][j] += p[i] * vv[j];
        }
        __syncthreads();
    }

    // ---- normalise and write ----
    for (int i = 0; i < VPROWS; ++i) {
        int r = pd_row0 + i;
        if (r >= nq) continue;
        float inv = 1.f / row_l[r];
        bf16 *orow = out + (size_t)(q0 + r) * hd + (size_t)head * HD;
#pragma unroll
        for (int j = 0; j < VPDIMS; ++j) orow[pd_dim0 + j] = to_b(acc[i][j] * inv);
    }
}

// ------------------------------------------------- attention, tensor cores
//
// The same algorithm, with the two inner products on bf16 tensor cores:
//
//   scores  S = scale * Q K^T   ->  5 x mma.m16n8k16 per n8 tile of keys
//   output  O = P V             ->  2 x mma.m16n8k16 per n8 tile of dims
//
// Geometry: one block owns VBM = 64 queries of one (segment, head) and walks
// the segment in tiles of MMA_BN = 32 keys.  The block is 4 warps; **each warp
// owns 16 query rows**, which is exactly the m16 of the MMA, so no warp ever
// has to cooperate with another on a tile.
//
// The tile sizes are the ones the measurements picked, not the ones that look
// best on paper.  32 keys rather than 64 halves the score accumulator and the
// K/V tiles, which takes the kernel from 147 registers / 33792 B of shared (3
// blocks per SM) to 122 registers / 22528 B (4 blocks per SM) and was worth
// 1.47x on its own.  16 keys is too far the other way (more softmax passes per
// key than it gains in occupancy): 0.246 ms/layer against 0.194 for 32.
//
// What the MMA fragment layouts buy us, in this order:
//
//  * **The scores need no shared memory and no transpose.**  `mma.m16n8k16`
//    leaves C in the layout `c0,c1 = C[t/4][2(t%4)], C[t/4][2(t%4)+1]`,
//    `c2,c3` the same two columns of row `t/4+8`.  That is *precisely* the A
//    fragment of the P.V MMA for the same 16 rows and the 16 keys two adjacent
//    n8 tiles cover, so the probabilities are converted to bf16 in registers
//    and fed straight back in.  The usual flash-attention "publish P to shared,
//    ldmatrix it back transposed" round trip does not exist here.
//  * **The softmax reduction is 4 lanes wide, not 8.**  A row of the C fragment
//    is spread over the 4 threads with the same `t/4`, so `__shfl_xor` with
//    masks 1 and 2 finishes the row.  Each thread keeps its own `m` and `l` for
//    its two rows; no shared row statistics at all.
//  * **`ldmatrix` feeds both operands.**  K is stored [key][dim], which is a
//    column-major B operand as-is; V is stored [key][dim] and is the *transpose*
//    of what B wants, so it goes through `ldmatrix.trans`.
//
// The head dim is 72 = 4.5 x 16, so the score MMA pads it to 80 (5 k16 tiles)
// with zeros in shared; the output side needs no padding because 72 = 9 x 8
// exactly.  The 11% of extra MMA work costs less than the extra instruction
// issue a mixed m16n8k16 / m16n8k8 sequence would need.
//
// Numerics: identical to the FMA kernel up to the P.V product and the base of
// the softmax.  Scores are bf16 x bf16 with fp32 accumulation, the softmax is
// fp32, and P is rounded to bf16 before P.V — which is what upstream's sdpa
// does too (it casts the softmax output to the query dtype before the second
// matmul), so this is if anything *closer* to the reference than the fp32 P
// the FMA kernel used.  The exponentials are base 2 (`exp2f`) with `log2 e`
// folded into the score scale; that is exact up to fp32 rounding and turns
// each one into a single MUFU.EX2, worth 1.27x.

#define MMA_NT 4       // n8 tiles over the MMA_BN keys of one tile
#define MMA_BN 32      // keys per tile

__device__ __forceinline__ uint32_t ty_smem_addr(const void *p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ty_ldm4(uint32_t (&r)[4], const bf16 *p) {
    ty_ldmatrix_x4(r[0], r[1], r[2], r[3], p);
}

__device__ __forceinline__ void ty_ldm2(uint32_t (&r)[2], const bf16 *p) {
    uint32_t a = ty_smem_addr(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(a));
}

__device__ __forceinline__ void ty_ldm4t(uint32_t (&r)[4], const bf16 *p) {
    ty_ldmatrix_x4_trans(r[0], r[1], r[2], r[3], p);
}

__device__ __forceinline__ void ty_ldm2t(uint32_t (&r)[2], const bf16 *p) {
    uint32_t a = ty_smem_addr(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(a));
}

__device__ __forceinline__ void ty_mma16816(float (&d)[4], const uint32_t (&a)[4],
                                             const uint32_t (&b)[2]) {
    ty_mma_m16n8k16_bf16(d, a, b[0], b[1]);
}

/// Two fp32 values as one bf16x2 register, `lo` in the low half.
__device__ __forceinline__ uint32_t ty_pack2(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t *>(&v);
}

/// Copy a `rows x HD` bf16 tile out of a strided global matrix into shared.
///
/// Rows past `rows` are zeroed: a masked key must contribute *exactly* zero to
/// P.V, and 0 * NaN from uninitialised shared memory would not.
template <int HD, int LD>
__device__ __forceinline__ void ty_load_tile(bf16 (*dst)[LD],
                                              const bf16 *__restrict__ src,
                                              int base, int rows, int col,
                                              int row_stride, int head_off,
                                              int tile_rows, int tid) {
    const int per_row = HD / 8;   // 16 B chunks per row (9, 8, or 4)
    const int total = tile_rows * per_row;
    for (int i = tid; i < total; i += VTHREADS) {
        int r = i / per_row;
        int g = i - r * per_row;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (r < rows) {
            const bf16 *p = src + (size_t)(base + r) * row_stride + col +
                            head_off + 8 * g;
            v = *reinterpret_cast<const uint4 *>(p);
        }
        *reinterpret_cast<uint4 *>(&dst[r][8 * g]) = v;
    }
}

template <int HD>
__global__ __launch_bounds__(VTHREADS, 4) void k_vision_attn_mma(
    const bf16 *__restrict__ q, const bf16 *__restrict__ k,
    const bf16 *__restrict__ v, const int *__restrict__ cu_seqlens,
    bf16 *__restrict__ out, int heads, int q_col, int q_row, int k_col,
    int k_row, int v_col, int v_row, float scale) {
    static_assert(HD % 8 == 0, "HD must be a multiple of 8");
    constexpr int MMA_KT = (HD + 15) / 16;    // 5 (72->80), 4 (64), 2 (32)
    constexpr int MMA_OT = HD / 8;            // 9 (72), 8 (64), 4 (32)
    constexpr int MMA_LD = MMA_KT * 16 + 8;   // 88 (72), 72 (64), 40 (32):
                                              // 16-B aligned and MMA_LD % 16 == 8
                                              // so ldmatrix has 0 bank conflicts

    __shared__ __align__(16) bf16 Qs[VBM][MMA_LD];
    __shared__ __align__(16) bf16 Ks[MMA_BN][MMA_LD];
    __shared__ __align__(16) bf16 Vs[MMA_BN][MMA_LD];

    const int seg = blockIdx.z;
    const int head = blockIdx.y;
    const int qt = blockIdx.x;

    const int seg_start = cu_seqlens[seg];
    const int seg_end = cu_seqlens[seg + 1];
    const int q0 = seg_start + qt * VBM;
    if (q0 >= seg_end) return;
    const int nq = min(VBM, seg_end - q0);
    const int seg_len = seg_end - seg_start;
    const int head_off = head * HD;   // this block's slice of a row

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int R = warp * 16;   // this warp's first query row

    // ldmatrix source addresses.  For an .x4 the four 8x8 tiles come from
    // lanes 0-7, 8-15, 16-23, 24-31, and the mma.m16n8k16 A fragment wants
    //   a0,a1 = A[g][2t], A[g][2t+1]      a2,a3 = A[g+8][2t], A[g+8][2t+1]
    //   a4,a5 = A[g][8+2t], A[g][9+2t]    a6,a7 = A[g+8][8+2t], ...
    // with g = lane/4 and t = lane%4, so
    //   tile0 = rows 0-7, dims 0-7    tile1 = rows 8-15, dims 0-7
    //   tile2 = rows 0-7, dims 8-15   tile3 = rows 8-15, dims 8-15
    // and the same address pattern serves every operand below.
    const int ld_row = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ld_col = (lane >> 4) * 8;
    const int a_row = ld_row;
    const int a_col = ld_col;
    // B operand from K [key][dim]: an 8x8 tile whose rows are keys is already a
    // column-major B, so a plain ldmatrix gives b0 (dims lo) and b1 (dims hi).
    // Two n8 tiles of keys per .x4, so tile0/tile2 are keys 0-7 (dims lo/hi)
    // and tile1/tile3 are keys 8-15 (dims lo/hi).
    const int b_row = ld_row;
    const int b_col = ld_col;

    // ---- the MMA pad columns: zero once, the tile loads never touch them ----
    if constexpr (HD % 16 != 0) {
        for (int i = tid; i < VBM; i += VTHREADS) {
            *reinterpret_cast<uint4 *>(&Qs[i][HD]) = make_uint4(0, 0, 0, 0);
            if (i < MMA_BN) {
                *reinterpret_cast<uint4 *>(&Ks[i][HD]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4 *>(&Vs[i][HD]) = make_uint4(0, 0, 0, 0);
            }
        }
    }

    ty_load_tile<HD, MMA_LD>(Qs, q, q0, nq, q_col, q_row, head_off, VBM, tid);
    __syncthreads();

    // ---- the Q fragments stay in registers for the whole segment ----
    uint32_t qf[MMA_KT][4];
#pragma unroll
    for (int i = 0; i < MMA_KT; ++i)
        ty_ldm4(qf[i], &Qs[R + a_row][16 * i + a_col]);

    float acc[MMA_OT][4];
#pragma unroll
    for (int i = 0; i < MMA_OT; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[i][e] = 0.f;

    // Row statistics for this thread's two rows: `lane/4` and `lane/4 + 8`
    // inside the warp's 16.  All four threads with the same `lane/4` hold the
    // same two rows, so the reduction below is a 4-lane shuffle.
    float m_i[2] = {-INFINITY, -INFINITY};
    float l_i[2] = {0.f, 0.f};
    const int mykey = 2 * (lane & 3);   // this thread's first key in an n8 tile
    // The softmax runs in base 2: exp(x) = exp2(x * log2 e), so log2(e) is
    // folded into the score scale and every exponential becomes one MUFU.EX2.
    scale *= 1.4426950408889634f;

    for (int kt = 0; kt < seg_len; kt += MMA_BN) {
        const int kc = min(MMA_BN, seg_len - kt);

        ty_load_tile<HD, MMA_LD>(Ks, k, seg_start + kt, kc, k_col, k_row,
                                 head_off, MMA_BN, tid);
        ty_load_tile<HD, MMA_LD>(Vs, v, seg_start + kt, kc, v_col, v_row,
                                 head_off, MMA_BN, tid);
        __syncthreads();

        // ---- scores: S[16 x 64] = scale * Q K^T ----
        float s[MMA_NT][4];
#pragma unroll
        for (int j = 0; j < MMA_NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) s[j][e] = 0.f;

#pragma unroll
        for (int i = 0; i < MMA_KT; ++i) {
#pragma unroll
            for (int j2 = 0; j2 < MMA_NT / 2; ++j2) {
                uint32_t kf[4];
                ty_ldm4(kf, &Ks[8 * (2 * j2) + b_row][16 * i + b_col]);
                // tile0 = keys 0-7 dims lo  -> b0 of n8 tile 2*j2
                // tile1 = keys 8-15 dims lo -> b0 of n8 tile 2*j2+1
                // tile2 = keys 0-7 dims hi  -> b1 of n8 tile 2*j2
                // tile3 = keys 8-15 dims hi -> b1 of n8 tile 2*j2+1
                uint32_t kb0[2] = {kf[0], kf[2]};
                uint32_t kb1[2] = {kf[1], kf[3]};
                ty_mma16816(s[2 * j2], qf[i], kb0);
                ty_mma16816(s[2 * j2 + 1], qf[i], kb1);
            }
        }

        // ---- online softmax ----
        float tmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int j = 0; j < MMA_NT; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                // Keys past the end of the segment are -inf, not 0: a 0 would
                // win the row max on a short final tile.
                float x = (8 * j + mykey + (e & 1) < kc) ? s[j][e] * scale
                                                          : -INFINITY;
                s[j][e] = x;
                tmax[e >> 1] = fmaxf(tmax[e >> 1], x);
            }
        }
#pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            tmax[0] = fmaxf(tmax[0], __shfl_xor_sync(0xffffffff, tmax[0], off));
            tmax[1] = fmaxf(tmax[1], __shfl_xor_sync(0xffffffff, tmax[1], off));
        }

        float corr[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float newm = fmaxf(m_i[r], tmax[r]);
            corr[r] = (m_i[r] == -INFINITY) ? 0.f : exp2f(m_i[r] - newm);
            m_i[r] = newm;
        }

        float tsum[2] = {0.f, 0.f};
#pragma unroll
        for (int j = 0; j < MMA_NT; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float p = (8 * j + mykey + (e & 1) < kc)
                              ? exp2f(s[j][e] - m_i[e >> 1])
                              : 0.f;
                s[j][e] = p;
                tsum[e >> 1] += p;
            }
        }
#pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            tsum[0] += __shfl_xor_sync(0xffffffff, tsum[0], off);
            tsum[1] += __shfl_xor_sync(0xffffffff, tsum[1], off);
        }
        l_i[0] = l_i[0] * corr[0] + tsum[0];
        l_i[1] = l_i[1] * corr[1] + tsum[1];

        // ---- rescale the running output by the softmax correction ----
#pragma unroll
        for (int i = 0; i < MMA_OT; ++i) {
            acc[i][0] *= corr[0];
            acc[i][1] *= corr[0];
            acc[i][2] *= corr[1];
            acc[i][3] *= corr[1];
        }

        // ---- O += P V ----
        // The A fragment for keys 16m..16m+15 is exactly the C fragments of
        // n8 tiles 2m and 2m+1, so P never leaves registers.
#pragma unroll
        for (int m = 0; m < MMA_BN / 16; ++m) {
            uint32_t pf[4];
            pf[0] = ty_pack2(s[2 * m][0], s[2 * m][1]);       // A[g][2t]
            pf[1] = ty_pack2(s[2 * m][2], s[2 * m][3]);       // A[g+8][2t]
            pf[2] = ty_pack2(s[2 * m + 1][0], s[2 * m + 1][1]);  // A[g][8+2t]
            pf[3] = ty_pack2(s[2 * m + 1][2], s[2 * m + 1][3]);  // A[g+8][8+2t]

            const int vrow = 16 * m + b_row;
#pragma unroll
            for (int d2 = 0; d2 < MMA_OT / 2; ++d2) {
                uint32_t vf[4];
                ty_ldm4t(vf, &Vs[vrow][16 * d2 + b_col]);
                uint32_t vb0[2] = {vf[0], vf[1]};   // dims 16*d2 .. +7
                uint32_t vb1[2] = {vf[2], vf[3]};   // dims 16*d2 + 8 .. +15
                ty_mma16816(acc[2 * d2], pf, vb0);
                ty_mma16816(acc[2 * d2 + 1], pf, vb1);
            }
            if constexpr (MMA_OT % 2 == 1) {
                uint32_t vf[2];
                ty_ldm2t(vf, &Vs[vrow][(MMA_OT - 1) * 8]);
                ty_mma16816(acc[MMA_OT - 1], pf, vf);   // trailing 8 dims
            }
        }
        __syncthreads();
    }

    // ---- normalise and write ----
    const size_t hd = (size_t)heads * HD;
    const float inv0 = 1.f / l_i[0];
    const float inv1 = 1.f / l_i[1];
    const int row0 = R + (lane >> 2);
    const int row1 = row0 + 8;
    const int col0 = 2 * (lane & 3);
#pragma unroll
    for (int i = 0; i < MMA_OT; ++i) {
        int c = 8 * i + col0;
        if (row0 < nq) {
            bf16 *o = out + (size_t)(q0 + row0) * hd + (size_t)head * HD + c;
            o[0] = to_b(acc[i][0] * inv0);
            o[1] = to_b(acc[i][1] * inv0);
        }
        if (row1 < nq) {
            bf16 *o = out + (size_t)(q0 + row1) * hd + (size_t)head * HD + c;
            o[0] = to_b(acc[i][2] * inv1);
            o[1] = to_b(acc[i][3] * inv1);
        }
    }
}

template <int HD>
static void launch_vision_attn(bool mma_ok, dim3 grid, const void *q,
                               const void *k, const void *v,
                               const void *cu_seqlens, void *out, int heads,
                               int q_col, int q_row, int k_col, int k_row,
                               int v_col, int v_row, float scale,
                               void *stream) {
    if constexpr (HD == 128) {
        // The FMA kernel's static shared memory (tiles + fp32 scores) exceeds
        // the 48 KiB static limit at HD=128; NemoChonk's alignment makes the
        // tensor-core kernel always usable, so only that instantiation exists.
        (void)mma_ok;
        k_vision_attn_mma<HD><<<grid, VTHREADS, 0, (cudaStream_t)stream>>>(
            (const bf16 *)q, (const bf16 *)k, (const bf16 *)v,
            (const int *)cu_seqlens, (bf16 *)out, heads, q_col, q_row, k_col,
            k_row, v_col, v_row, scale);
    } else if (mma_ok) {
        k_vision_attn_mma<HD><<<grid, VTHREADS, 0, (cudaStream_t)stream>>>(
            (const bf16 *)q, (const bf16 *)k, (const bf16 *)v,
            (const int *)cu_seqlens, (bf16 *)out, heads, q_col, q_row, k_col,
            k_row, v_col, v_row, scale);
    } else {
        k_vision_attn<HD><<<grid, VTHREADS, 0, (cudaStream_t)stream>>>(
            (const bf16 *)q, (const bf16 *)k, (const bf16 *)v,
            (const int *)cu_seqlens, (bf16 *)out, heads, q_col, q_row, k_col,
            k_row, v_col, v_row, scale);
    }
}

// `variant`: 0 = the FMA kernel, 1 = the tensor-core kernel.
extern "C" int ty_vision_attn(const void *q, const void *k, const void *v,
                               const void *cu_seqlens, void *out, int tokens,
                               int heads, int dim, int num_segments,
                               int max_seg_len, int q_col, int q_row,
                               int k_col, int k_row, int v_col, int v_row,
                               float scale, int variant, void *stream) {
    if (dim != 72 && dim != 64 && dim != 32 && dim != 128) {
        fprintf(stderr,
                "[tenyak] vision attn: head_dim %d unsupported (expected 72, 64, 32, or 128)\n",
                dim);
        return -1;
    }
    if (num_segments <= 0 || tokens <= 0) return 0;
    // The grid's x extent is the longest segment; shorter segments exit early.
    // (The segment lengths are known on the host — `cu_seqlens` is device
    // memory and cannot be read here.)
    if (max_seg_len <= 0) max_seg_len = 1;
    dim3 grid((max_seg_len + VBM - 1) / VBM, heads, num_segments);

    // The tensor-core path loads its tiles with 16-byte vector loads, so every
    // base offset and row stride has to be a multiple of 8 halves.  That holds
    // for these models (hidden 1152/1024/128, head_dim 72/64/32), but fall back
    // rather than fault if a caller ever passes a narrower one.
    bool mma_ok = variant == 1;
    if (mma_ok) {
        uintptr_t ptr_align = ((uintptr_t)q | (uintptr_t)k | (uintptr_t)v) & 15;
        if (ptr_align != 0 || ((q_col | q_row | k_col | k_row | v_col | v_row) & 7) != 0) {
            static bool warned = false;
            if (!warned) {
                fprintf(stderr,
                        "[tenyak] vision attn: unaligned ptrs/strides (align %llu, q %d/%d k %d/%d "
                        "v %d/%d), using the FMA kernel\n",
                        (unsigned long long)ptr_align, q_col, q_row, k_col, k_row, v_col, v_row);
                warned = true;
            }
            mma_ok = false;
        }
    }

    switch (dim) {
        case 72:
            launch_vision_attn<72>(mma_ok, grid, q, k, v, cu_seqlens, out, heads,
                                   q_col, q_row, k_col, k_row, v_col, v_row,
                                   scale, stream);
            break;
        case 64:
            launch_vision_attn<64>(mma_ok, grid, q, k, v, cu_seqlens, out, heads,
                                   q_col, q_row, k_col, k_row, v_col, v_row,
                                   scale, stream);
            break;
        case 32:
            launch_vision_attn<32>(mma_ok, grid, q, k, v, cu_seqlens, out, heads,
                                   q_col, q_row, k_col, k_row, v_col, v_row,
                                   scale, stream);
            break;
        case 128:
            launch_vision_attn<128>(mma_ok, grid, q, k, v, cu_seqlens, out, heads,
                                    q_col, q_row, k_col, k_row, v_col, v_row,
                                    scale, stream);
            break;
    }
    TY_CHECK(cudaGetLastError());
    return 0;
}
