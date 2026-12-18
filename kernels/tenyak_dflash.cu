// DFlash2 block-diffusion draft model (RadixArk/Qwen4-35B-A3B-Dflash2).
//
// The draft is 5 dense GQA layers (hidden 2048, 16 q heads / 2 kv heads of
// 128, SwiGLU 6144) with a grouped dynamic convolution around every attention
// and MLP sublayer, fed by the target's hidden states at five layers; it
// proposes a whole block of tokens in one forward.  Semantics follow SGLang
// `python/sglang/srt/models/dflash.py` and `speculative/dflash_worker_v2.py`;
// the PyTorch reference used to validate this file is `tools/oracle/dflash2_ref.py`.
//
// The GEMMs go through cuBLASLt / the skinny GEMM; this file holds the rest:
//   * tap copy        target attention-input rows -> the [rows, 5*2048] tap buffer
//   * ctx KV write    k_norm + rope of the projected taps into the per-slot ring
//   * grouped conv    y = (base0 + d0) * x_t + (base1 + d1) * x_{t-1}, per block
//   * q/k norm+rope   per-head RMSNorm, NeoX rotary over the full head (theta 1e7)
//   * attention       block queries over the ring (window 2048) + the causal block
//   * top-16          over the lm_head logits of the 7 proposal rows
//   * selector walk   the rank-256 pairwise lattice, greedy
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include "tenyak_api.h"
#include "tenyak_kvq.cuh"

#include "ty_common.cuh"
static __device__ __forceinline__ float df_f(bf16 v) { return __bfloat162float(v); }
static __device__ __forceinline__ bf16 df_b(float v) { return __float2bfloat16(v); }

#define DF_HD 128
#define DF_NKV 2
#define DF_NQ 16
#define DF_KVROW (2 * DF_NKV * DF_HD)  // one position of one layer: k heads then v heads

// ------------------------------------------------------------------ tap copy
// dst[r, tap*h + c] = src[(row0 + r), c]   (dst row stride 5*h)
__global__ void k_df_tap_copy(const bf16 *__restrict__ src, bf16 *__restrict__ dst, int rows,
                              int h, int ntap, int tap) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const uint4 *s = (const uint4 *)(src + (size_t)r * h);
    uint4 *d = (uint4 *)(dst + (size_t)r * ntap * h + (size_t)tap * h);
    for (int i = threadIdx.x; i < h / 8; i += blockDim.x) d[i] = s[i];
}

extern "C" int ty_df_tap_copy(const void *src, void *dst, int rows, int h, int ntap, int tap,
                              void *stream) {
    if (rows <= 0) return 0;
    k_df_tap_copy<<<rows, 256, 0, (cudaStream_t)stream>>>((const bf16 *)src, (bf16 *)dst, rows, h,
                                                          ntap, tap);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ------------------------------------------------------------- rope helpers
// NeoX rotary over the full head: pairs (i, i + HD/2).  The angle is formed in
// fp32 like SGLang's cos/sin cache (inv_freq = theta^(-2i/d) in fp32,
// angle = pos * inv_freq in fp32).
template <int HD>
static __device__ __forceinline__ void df_rope_pair_t(float &a, float &b, int i, int pos,
                                                      float theta) {
    float inv = 1.0f / powf(theta, (float)(2 * i) / (float)HD);
    float ang = (float)pos * inv;
    float c, s;
    sincosf(ang, &s, &c);
    float x1 = a, x2 = b;
    a = x1 * c - x2 * s;
    b = x2 * c + x1 * s;
}

static __device__ __forceinline__ void df_rope_pair(float &a, float &b, int i, int pos,
                                                    float theta) {
    df_rope_pair_t<DF_HD>(a, b, i, pos, theta);
}

// One warp normalises (plain RMSNorm, weight w) and ropes one HD-wide head in
// place.  Lane l holds dims l + 32*j (j = 0..HD/32-1).
template <int HD>
static __device__ __forceinline__ void df_head_norm_rope_t(bf16 *x, const bf16 *w, int pos,
                                                           float theta, float eps, int lane) {
    constexpr int ELEMS = HD / 32;
    constexpr int HALF_E = ELEMS / 2;
    float v[ELEMS];
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) v[j] = df_f(x[lane + 32 * j]);
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) ss += v[j] * v[j];
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    float inv = rsqrtf(ss / (float)HD + eps);
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) v[j] = df_f(df_b(v[j] * inv * df_f(w[lane + 32 * j])));
#pragma unroll
    for (int j = 0; j < HALF_E; ++j)
        df_rope_pair_t<HD>(v[j], v[j + HALF_E], lane + 32 * j, pos, theta);
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) x[lane + 32 * j] = df_b(v[j]);
}

// ------------------------------------------------- q/k norm + rope (block)
// qkv [rows, ld]: q heads at col 0, k heads at col nq*HD.  pos = pos0 + row.
template <int HD>
__global__ void k_df_qk_norm_rope_ex(bf16 *__restrict__ qkv, int rows, int ld,
                                     const bf16 *__restrict__ qw, const bf16 *__restrict__ kw,
                                     int nq, int nkv, int pos0, float theta, float eps) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int r = blockIdx.x;
    int hh = blockIdx.y * (blockDim.x / 32) + warp;
    if (r >= rows || hh >= nq + nkv) return;
    bf16 *x = qkv + (size_t)r * ld + (size_t)hh * HD;
    df_head_norm_rope_t<HD>(x, hh < nq ? qw : kw, pos0 + r, theta, eps, lane);
}

extern "C" int ty_df_qk_norm_rope(void *qkv, int rows, int ld, const void *qw, const void *kw,
                                  int pos0, float theta, float eps, void *stream) {
    dim3 grid(rows, (DF_NQ + DF_NKV + 5) / 6);
    k_df_qk_norm_rope_ex<DF_HD><<<grid, 192, 0, (cudaStream_t)stream>>>(
        (bf16 *)qkv, rows, ld, (const bf16 *)qw, (const bf16 *)kw, DF_NQ, DF_NKV, pos0, theta,
        eps);
    TY_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int ty_df_qk_norm_rope_ex(void *qkv, int rows, int ld, const void *qw, const void *kw,
                                     int nq, int nkv, int hd, int pos0, float theta, float eps,
                                     void *stream) {
    if (rows <= 0) return 0;
    dim3 grid(rows, (nq + nkv + 5) / 6);
    if (hd == 128) {
        k_df_qk_norm_rope_ex<128><<<grid, 192, 0, (cudaStream_t)stream>>>(
            (bf16 *)qkv, rows, ld, (const bf16 *)qw, (const bf16 *)kw, nq, nkv, pos0, theta, eps);
    } else if (hd == 64) {
        k_df_qk_norm_rope_ex<64><<<grid, 192, 0, (cudaStream_t)stream>>>(
            (bf16 *)qkv, rows, ld, (const bf16 *)qw, (const bf16 *)kw, nq, nkv, pos0, theta, eps);
    } else {
        fprintf(stderr, "[tenyak] ty_df_qk_norm_rope_ex: unsupported head_dim %d\n", hd);
        return -1;
    }
    TY_CHECK(cudaGetLastError());
    return 0;
}

// --------------------------------------------------------- ctx KV write
// kv [n, nlayer * 512]: layer l at col l*512, k heads (256) then v heads (256).
// cache: per slot [nlayer][ring][DF_KVROW].  One warp per (row, layer, head, k|v).
__global__ void k_df_ctx_write(const bf16 *__restrict__ kv, int n, int nlayer,
                               const bf16 *__restrict__ kw,  // [nlayer][128]
                               const int *__restrict__ pos, const int *__restrict__ slot,
                               bf16 *__restrict__ cache, int ring, float theta, float eps) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int r = blockIdx.x;
    int item = blockIdx.y * (blockDim.x / 32) + warp;  // l*4 + kind*2 + head
    if (r >= n || item >= nlayer * 4) return;
    int l = item / 4, kind = (item / 2) % 2, head = item % 2;
    int p = pos[r];
    const bf16 *src = kv + (size_t)r * nlayer * 512 + (size_t)l * 512 + kind * 256 + head * DF_HD;
    size_t slot_stride = (size_t)nlayer * ring * DF_KVROW;
    bf16 *dst = cache + (size_t)slot[r] * slot_stride + ((size_t)l * ring + (p % ring)) * DF_KVROW +
                kind * DF_NKV * DF_HD + head * DF_HD;
    if (kind == 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = src[lane + 32 * j];
        return;
    }
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = df_f(src[lane + 32 * j]);
    float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    float inv = rsqrtf(ss / (float)DF_HD + eps);
    const bf16 *w = kw + l * DF_HD;
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = df_f(df_b(v[j] * inv * df_f(w[lane + 32 * j])));
    df_rope_pair(v[0], v[2], lane, p, theta);
    df_rope_pair(v[1], v[3], lane + 32, p, theta);
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = df_b(v[j]);
}

extern "C" int ty_df_ctx_write(const void *kv, int n, int nlayer, const void *kw, const int *pos,
                               const int *slot, void *cache, int ring, float theta, float eps,
                               void *stream) {
    if (n <= 0) return 0;
    dim3 grid(n, (nlayer * 4 + 7) / 8);
    k_df_ctx_write<<<grid, 256, 0, (cudaStream_t)stream>>>((const bf16 *)kv, n, nlayer,
                                                           (const bf16 *)kw, pos, slot,
                                                           (bf16 *)cache, ring, theta, eps);
    TY_CHECK(cudaGetLastError());
    return 0;
}

template <int HD>
__global__ void k_df_ctx_write_ex(const bf16 *k_src, const bf16 *v_src, int n,
                                  const bf16 *__restrict__ kw, const int *__restrict__ pos,
                                  const int *__restrict__ slot, bf16 *__restrict__ cache_k,
                                  bf16 *__restrict__ cache_v, int interleaved, size_t slot_stride_k,
                                  size_t slot_stride_v, int cap, int nkv, size_t kv_src_stride,
                                  float theta, float eps) {
    constexpr int ELEMS = HD / 32;
    constexpr int HALF_E = ELEMS / 2;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int r = blockIdx.x;
    int item = blockIdx.y * (blockDim.x / 32) + warp;
    if (r >= n || item >= 2 * nkv) return;
    int kind = item / nkv;
    int head = item % nkv;
    int p = pos[r];
    int sl = slot[r];
    size_t row_idx = (cap > 0) ? (size_t)(p % cap) : (size_t)p;
    size_t src_ld = (kv_src_stride > 0) ? kv_src_stride : (size_t)nkv * HD;
    const bf16 *base_src = (kind == 0) ? k_src : (v_src ? v_src : k_src + (size_t)nkv * HD);
    const bf16 *src = base_src + (size_t)r * src_ld + (size_t)head * HD;
    bf16 *dst;
    if (interleaved) {
        size_t row_stride = (size_t)2 * nkv * HD;
        dst = cache_k + (size_t)sl * slot_stride_k + row_idx * row_stride +
              (size_t)kind * nkv * HD + (size_t)head * HD;
    } else {
        size_t row_stride = (size_t)nkv * HD;
        dst = (kind == 0 ? cache_k + (size_t)sl * slot_stride_k
                         : cache_v + (size_t)sl * slot_stride_v) +
              row_idx * row_stride + (size_t)head * HD;
    }
    if (kind == 1) {
#pragma unroll
        for (int j = 0; j < ELEMS; ++j) dst[lane + 32 * j] = src[lane + 32 * j];
        return;
    }
    float v[ELEMS];
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) v[j] = df_f(src[lane + 32 * j]);
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) ss += v[j] * v[j];
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    float inv = rsqrtf(ss / (float)HD + eps);
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) v[j] = df_f(df_b(v[j] * inv * df_f(kw[lane + 32 * j])));
#pragma unroll
    for (int j = 0; j < HALF_E; ++j)
        df_rope_pair_t<HD>(v[j], v[j + HALF_E], lane + 32 * j, p, theta);
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) dst[lane + 32 * j] = df_b(v[j]);
}

extern "C" int ty_df_ctx_write_ex(const void *k_src, const void *v_src, int n, const void *kw,
                                  const int *pos, const int *slot, void *cache_k, void *cache_v,
                                  int interleaved, size_t slot_stride_k, size_t slot_stride_v,
                                  int cap, int nkv, int hd, size_t kv_src_stride, float theta,
                                  float eps, void *stream) {
    if (n <= 0) return 0;
    dim3 grid(n, (2 * nkv + 7) / 8);
    if (hd == 128) {
        k_df_ctx_write_ex<128><<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const bf16 *)k_src, (const bf16 *)v_src, n, (const bf16 *)kw, pos, slot,
            (bf16 *)cache_k, (bf16 *)cache_v, interleaved, slot_stride_k, slot_stride_v, cap, nkv,
            kv_src_stride, theta, eps);
    } else if (hd == 64) {
        k_df_ctx_write_ex<64><<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const bf16 *)k_src, (const bf16 *)v_src, n, (const bf16 *)kw, pos, slot,
            (bf16 *)cache_k, (bf16 *)cache_v, interleaved, slot_stride_k, slot_stride_v, cap, nkv,
            kv_src_stride, theta, eps);
    } else {
        fprintf(stderr, "[tenyak] ty_df_ctx_write_ex: unsupported head_dim %d\n", hd);
        return -1;
    }
    TY_CHECK(cudaGetLastError());
    return 0;
}

// DSpark's full-attention bank: packed BF16 source rows [K, V], separate
// FP8 destination rows. Ring writes stay on k_df_ctx_write_ex.
template <int HD>
__global__ void k_df_ctx_write_kvq(const bf16 *kv, const bf16 *__restrict__ kw,
                                   const int *__restrict__ pos, const int *__restrict__ slot,
                                   uint8_t *__restrict__ cache_k, uint8_t *__restrict__ cache_v,
                                   size_t slot_bytes, size_t row_bytes, int nkv, float theta, float eps) {
    constexpr int ELEMS = HD / 32;
    constexpr int HALF_E = ELEMS / 2;
    int lane = threadIdx.x % 32;
    int item = blockIdx.y * (blockDim.x / 32) + threadIdx.x / 32;
    if (item >= 2 * nkv) return;
    int head = item % nkv;
    bool is_key = item < nkv;
    int r = blockIdx.x;
    int p = pos[r];
    const bf16 *src = kv + ((size_t)r * 2 * nkv + item) * HD;
    uint8_t *row = (is_key ? cache_k : cache_v) + (size_t)slot[r] * slot_bytes + (size_t)p * row_bytes;
    float v[ELEMS];
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) v[j] = df_f(src[lane + 32 * j]);
    if (is_key) {
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < ELEMS; ++j) ss += v[j] * v[j];
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        float inv = rsqrtf(ss / (float)HD + eps);
#pragma unroll
        for (int j = 0; j < ELEMS; ++j) v[j] = df_f(df_b(v[j] * inv * df_f(kw[lane + 32 * j])));
#pragma unroll
        for (int j = 0; j < HALF_E; ++j)
            df_rope_pair_t<HD>(v[j], v[j + HALF_E], lane + 32 * j, p, theta);
#pragma unroll
        for (int j = 0; j < ELEMS; ++j) v[j] = df_f(df_b(v[j]));
    }
    kvq_store_head_fp8_strided(v, row, head, nkv, HD, lane);
    // Prefix snapshots copy whole rows including the alignment padding.
    size_t payload = (size_t)nkv * (HD + sizeof(float));
    if (head == 0 && payload + lane < row_bytes) row[payload + lane] = 0;
}

extern "C" int ty_df_ctx_write_kvq(const void *kv, int n, const void *kw,
                                   const int *pos, const int *slot, void *cache_k, void *cache_v,
                                   size_t slot_bytes, int nkv, int hd, float theta, float eps,
                                   void *stream) {
    if (n <= 0) return 0;
    if (nkv <= 0 || (hd != 64 && hd != 128)) {
        fprintf(stderr, "[tenyak] ty_df_ctx_write_kvq: invalid nkv=%d hd=%d\n", nkv, hd);
        return -1;
    }
    size_t row_bytes = kvq_row_bytes(KVQ_FP8, nkv, hd);
    dim3 grid(n, (2 * nkv + 7) / 8);
    if (hd == 128) {
        k_df_ctx_write_kvq<128><<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const bf16 *)kv, (const bf16 *)kw, pos, slot, (uint8_t *)cache_k, (uint8_t *)cache_v,
            slot_bytes, row_bytes, nkv, theta, eps);
    } else {
        k_df_ctx_write_kvq<64><<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const bf16 *)kv, (const bf16 *)kw, pos, slot, (uint8_t *)cache_k, (uint8_t *)cache_v,
            slot_bytes, row_bytes, nkv, theta, eps);
    }
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ------------------------------------------------------------ grouped conv
// proj [rows, 512] = (side 2, tap 2, group 128); base [2(taps), h] for this side.
// out[r, c] = (base[0][c] + d0) * x[r][c] + (r % block >= 1) * (base[1][c] + d1) * x[r-1][c]
__global__ void k_df_conv(const bf16 *__restrict__ x, const bf16 *__restrict__ proj, int side,
                          const bf16 *__restrict__ base, bf16 *__restrict__ out, int rows,
                          int block, int h, int group) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int ng = h / group;
    const bf16 *pr = proj + (size_t)r * 4 * ng + (size_t)side * 2 * ng;
    bool has_prev = (r % block) >= 1;
    for (int c = threadIdx.x; c < h; c += blockDim.x) {
        int g = c / group;
        float k0 = df_f(base[c]) + df_f(pr[g]);
        float y = k0 * df_f(x[(size_t)r * h + c]);
        if (has_prev) {
            float k1 = df_f(base[h + c]) + df_f(pr[ng + g]);
            y += k1 * df_f(x[(size_t)(r - 1) * h + c]);
        }
        out[(size_t)r * h + c] = df_b(y);
    }
}

extern "C" int ty_df_conv(const void *x, const void *proj, int side, const void *base, void *out,
                          int rows, int block, int h, int group, void *stream) {
    k_df_conv<<<rows, 256, 0, (cudaStream_t)stream>>>((const bf16 *)x, (const bf16 *)proj, side,
                                                      (const bf16 *)base, (bf16 *)out, rows, block,
                                                      h, group);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// --------------------------------------------------------------- attention
// Query row i (position a + i) of the block attends to ctx positions
// [max(0, a + i - window + 1), a - 1] from the ring and to block rows 0..i.
// Grid (kv head, query row, split); 8 warps = the 8 q heads of the kv head.
// Keys are processed 32 at a time, one key per lane for QK, then one output
// dim quad per lane for PV.  Each split writes (m, l, acc[8][128]).
#define DF_ATT_TILE 32
#define DF_KPAD (DF_HD + 2)
template <int HD, int GROUP>
__global__ void __launch_bounds__(GROUP * 32) k_df_attn_part_t(
    const bf16 *__restrict__ qkv, int ld, const bf16 *__restrict__ cache_k,
    const bf16 *__restrict__ cache_v, int interleaved, int ring, int a, int rows, int window,
    int is_causal, int window_anchor_at_start, int nq, int nkv, int nsplit, float scale,
    float *__restrict__ part_ml, float *__restrict__ part_acc) {
    constexpr int ELEMS = HD / 32;
    __shared__ bf16 Ks[DF_ATT_TILE][HD + 2];
    __shared__ bf16 Vs[DF_ATT_TILE][HD];
    __shared__ float Qs[GROUP][HD];
    int kvh = blockIdx.x, i = blockIdx.y, sp = blockIdx.z;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int qh = kvh * GROUP + warp;
    int lo = 0;
    if (window > 0) {
        int anchor = window_anchor_at_start ? a : (a + i);
        lo = anchor - window + 1;
        if (lo < 0) lo = 0;
        if (lo > a) lo = a;
    }
    int nctx = a - lo;
    int nblk = is_causal ? (i + 1) : rows;
    int nkey = nctx + nblk;
    int per = (nkey + nsplit - 1) / nsplit;
    int k0 = sp * per, k1 = min(nkey, k0 + per);
    const bf16 *q = qkv + (size_t)i * ld + (size_t)qh * HD;
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) Qs[warp][lane + 32 * j] = df_f(q[lane + 32 * j]) * scale;
    float m = -INFINITY, l = 0.f, acc[ELEMS];
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) acc[j] = 0.f;
    __syncwarp();
    size_t cache_row_stride = interleaved ? (size_t)2 * nkv * HD : (size_t)nkv * HD;
    for (int t0 = k0; t0 < k1; t0 += DF_ATT_TILE) {
        __syncthreads();
        for (int e = threadIdx.x; e < DF_ATT_TILE * (HD / 2); e += blockDim.x) {
            int kk = e / (HD / 2), d2 = e % (HD / 2);
            int key = t0 + kk;
            __nv_bfloat162 kvk = __floats2bfloat162_rn(0.f, 0.f), kvv = kvk;
            if (key < k1) {
                if (key < nctx) {
                    size_t cpos = (ring > 0) ? (size_t)((lo + key) % ring) : (size_t)(lo + key);
                    if (interleaved) {
                        const bf16 *row = cache_k + cpos * cache_row_stride;
                        kvk = ((const __nv_bfloat162 *)(row + (size_t)kvh * HD))[d2];
                        kvv = ((const __nv_bfloat162 *)(row + (size_t)nkv * HD + (size_t)kvh * HD))[d2];
                    } else {
                        const bf16 *krow = cache_k + cpos * cache_row_stride;
                        const bf16 *vrow = cache_v + cpos * cache_row_stride;
                        kvk = ((const __nv_bfloat162 *)(krow + (size_t)kvh * HD))[d2];
                        kvv = ((const __nv_bfloat162 *)(vrow + (size_t)kvh * HD))[d2];
                    }
                } else {
                    const bf16 *row = qkv + (size_t)(key - nctx) * ld;
                    kvk = ((const __nv_bfloat162 *)(row + (size_t)nq * HD + (size_t)kvh * HD))[d2];
                    kvv = ((const __nv_bfloat162 *)(row + (size_t)(nq + nkv) * HD + (size_t)kvh * HD))[d2];
                }
            }
            *(__nv_bfloat162 *)&Ks[kk][2 * d2] = kvk;
            *(__nv_bfloat162 *)&Vs[kk][2 * d2] = kvv;
        }
        __syncthreads();
        int key = t0 + lane;
        float s = -INFINITY;
        if (key < k1) {
            float d = 0.f;
#pragma unroll 16
            for (int c = 0; c < HD; c += 2) {
                __nv_bfloat162 kk = *(const __nv_bfloat162 *)&Ks[lane][c];
                d += Qs[warp][c] * __low2float(kk) + Qs[warp][c + 1] * __high2float(kk);
            }
            s = d;
        }
        float tm = s;
#pragma unroll
        for (int o = 16; o; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffff, tm, o));
        float nm = fmaxf(m, tm);
        float p = (s == -INFINITY) ? 0.f : __expf(s - nm);
        float corr = (m == -INFINITY) ? 0.f : __expf(m - nm);
        float ps = p;
#pragma unroll
        for (int o = 16; o; o >>= 1) ps += __shfl_xor_sync(0xffffffff, ps, o);
        l = l * corr + ps;
#pragma unroll
        for (int j = 0; j < ELEMS; ++j) acc[j] *= corr;
        int nk = min(DF_ATT_TILE, k1 - t0);
        for (int kk = 0; kk < nk; ++kk) {
            float pk = __shfl_sync(0xffffffff, p, kk);
#pragma unroll
            for (int j = 0; j < ELEMS; ++j) acc[j] += pk * df_f(Vs[kk][lane + 32 * j]);
        }
        m = nm;
    }
    size_t pi = (((size_t)i * nq + qh) * nsplit + sp);
    if (lane == 0) {
        part_ml[pi * 2] = m;
        part_ml[pi * 2 + 1] = l;
    }
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) part_acc[pi * HD + lane + 32 * j] = acc[j];
}

template <int HD>
__global__ void k_df_attn_combine_t(const float *__restrict__ part_ml,
                                    const float *__restrict__ part_acc, int nq, int nsplit,
                                    bf16 *__restrict__ out) {
    int i = blockIdx.x, qh = blockIdx.y, d = threadIdx.x;
    size_t base = ((size_t)i * nq + qh) * nsplit;
    float M = -INFINITY;
    for (int s = 0; s < nsplit; ++s) M = fmaxf(M, part_ml[(base + s) * 2]);
    float L = 0.f, A = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        float ms = part_ml[(base + s) * 2];
        if (ms == -INFINITY) continue;
        float w = __expf(ms - M);
        L += part_ml[(base + s) * 2 + 1] * w;
        A += part_acc[(base + s) * HD + d] * w;
    }
    out[(size_t)i * nq * HD + qh * HD + d] = df_b(L > 0.f ? (A / L) : 0.f);
}

// Generic fallback for arbitrary (hd, group) with hd <= 256, hd % 32 == 0.
__global__ void k_df_attn_part_generic(
    const bf16 *__restrict__ qkv, int ld, const bf16 *__restrict__ cache_k,
    const bf16 *__restrict__ cache_v, int interleaved, int ring, int a, int rows, int window,
    int is_causal, int window_anchor_at_start, int nq, int nkv, int hd, int nsplit, float scale,
    float *__restrict__ part_ml, float *__restrict__ part_acc) {
    extern __shared__ unsigned char smem_raw[];
    int kpad = hd + 2;
    bf16 *Ks = (bf16 *)smem_raw;
    bf16 *Vs = Ks + DF_ATT_TILE * kpad;
    float *Qs = (float *)(Vs + DF_ATT_TILE * hd);

    int kvh = blockIdx.x, i = blockIdx.y, sp = blockIdx.z;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int nwarps = blockDim.x / 32;
    int group = nq / nkv;
    int elems = hd / 32;
    int lo = 0;
    if (window > 0) {
        int anchor = window_anchor_at_start ? a : (a + i);
        lo = anchor - window + 1;
        if (lo < 0) lo = 0;
        if (lo > a) lo = a;
    }
    int nctx = a - lo;
    int nblk = is_causal ? (i + 1) : rows;
    int nkey = nctx + nblk;
    int per = (nkey + nsplit - 1) / nsplit;
    int k0 = sp * per, k1 = min(nkey, k0 + per);
    size_t cache_row_stride = interleaved ? (size_t)2 * nkv * hd : (size_t)nkv * hd;

    for (int g = warp; g < group; g += nwarps) {
        int qh = kvh * group + g;
        const bf16 *q = qkv + (size_t)i * ld + (size_t)qh * hd;
        for (int j = 0; j < elems; ++j) Qs[g * hd + lane + 32 * j] = df_f(q[lane + 32 * j]) * scale;
    }
    __syncthreads();

    for (int g0 = 0; g0 < group; g0 += nwarps) {
        int g = g0 + warp;
        float m = -INFINITY, l = 0.f, acc[8] = {0.f};
        for (int t0 = k0; t0 < k1; t0 += DF_ATT_TILE) {
            __syncthreads();
            for (int e = threadIdx.x; e < DF_ATT_TILE * (hd / 2); e += blockDim.x) {
                int kk = e / (hd / 2), d2 = e % (hd / 2);
                int key = t0 + kk;
                __nv_bfloat162 kvk = __floats2bfloat162_rn(0.f, 0.f), kvv = kvk;
                if (key < k1) {
                    if (key < nctx) {
                        size_t cpos = (ring > 0) ? (size_t)((lo + key) % ring) : (size_t)(lo + key);
                        if (interleaved) {
                            const bf16 *row = cache_k + cpos * cache_row_stride;
                            kvk = ((const __nv_bfloat162 *)(row + (size_t)kvh * hd))[d2];
                            kvv = ((const __nv_bfloat162 *)(row + (size_t)nkv * hd + (size_t)kvh * hd))[d2];
                        } else {
                            const bf16 *krow = cache_k + cpos * cache_row_stride;
                            const bf16 *vrow = cache_v + cpos * cache_row_stride;
                            kvk = ((const __nv_bfloat162 *)(krow + (size_t)kvh * hd))[d2];
                            kvv = ((const __nv_bfloat162 *)(vrow + (size_t)kvh * hd))[d2];
                        }
                    } else {
                        const bf16 *row = qkv + (size_t)(key - nctx) * ld;
                        kvk = ((const __nv_bfloat162 *)(row + (size_t)nq * hd + (size_t)kvh * hd))[d2];
                        kvv = ((const __nv_bfloat162 *)(row + (size_t)(nq + nkv) * hd + (size_t)kvh * hd))[d2];
                    }
                }
                *(__nv_bfloat162 *)&Ks[kk * kpad + 2 * d2] = kvk;
                *(__nv_bfloat162 *)&Vs[kk * hd + 2 * d2] = kvv;
            }
            __syncthreads();
            if (g < group) {
                int key = t0 + lane;
                float s = -INFINITY;
                if (key < k1) {
                    float d = 0.f;
                    for (int c = 0; c < hd; c += 2) {
                        __nv_bfloat162 kk = *(const __nv_bfloat162 *)&Ks[lane * kpad + c];
                        d += Qs[g * hd + c] * __low2float(kk) + Qs[g * hd + c + 1] * __high2float(kk);
                    }
                    s = d;
                }
                float tm = s;
#pragma unroll
                for (int o = 16; o; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffff, tm, o));
                float nm = fmaxf(m, tm);
                float p = (s == -INFINITY) ? 0.f : __expf(s - nm);
                float corr = (m == -INFINITY) ? 0.f : __expf(m - nm);
                float ps = p;
#pragma unroll
                for (int o = 16; o; o >>= 1) ps += __shfl_xor_sync(0xffffffff, ps, o);
                l = l * corr + ps;
                for (int j = 0; j < elems; ++j) acc[j] *= corr;
                int nk = min(DF_ATT_TILE, k1 - t0);
                for (int kk = 0; kk < nk; ++kk) {
                    float pk = __shfl_sync(0xffffffff, p, kk);
                    for (int j = 0; j < elems; ++j) acc[j] += pk * df_f(Vs[kk * hd + lane + 32 * j]);
                }
                m = nm;
            }
        }
        if (g < group) {
            int qh = kvh * group + g;
            size_t pi = (((size_t)i * nq + qh) * nsplit + sp);
            if (lane == 0) {
                part_ml[pi * 2] = m;
                part_ml[pi * 2 + 1] = l;
            }
            for (int j = 0; j < elems; ++j) part_acc[pi * hd + lane + 32 * j] = acc[j];
        }
    }
}

__global__ void k_df_attn_combine_generic(const float *__restrict__ part_ml,
                                          const float *__restrict__ part_acc, int nq, int hd,
                                          int nsplit, bf16 *__restrict__ out) {
    int i = blockIdx.x, qh = blockIdx.y, d = threadIdx.x;
    if (d >= hd) return;
    size_t base = ((size_t)i * nq + qh) * nsplit;
    float M = -INFINITY;
    for (int s = 0; s < nsplit; ++s) M = fmaxf(M, part_ml[(base + s) * 2]);
    float L = 0.f, A = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        float ms = part_ml[(base + s) * 2];
        if (ms == -INFINITY) continue;
        float w = __expf(ms - M);
        L += part_ml[(base + s) * 2 + 1] * w;
        A += part_acc[(base + s) * hd + d] * w;
    }
    out[(size_t)i * nq * hd + qh * hd + d] = df_b(L > 0.f ? (A / L) : 0.f);
}

extern "C" int ty_df_attn_ex(const void *qkv, int ld, const void *cache_k, const void *cache_v,
                             int interleaved, int ring, int a, int rows, int window, int is_causal,
                             int window_anchor_at_start, int nq, int nkv, int hd, int nsplit,
                             void *scratch_ml, void *scratch_acc, void *out, void *stream) {
    if (rows <= 0) return 0;
    if (nkv <= 0 || nq <= 0 || (nq % nkv) != 0 || hd <= 0 || (hd % 32) != 0 || hd > 256) {
        fprintf(stderr, "[tenyak] ty_df_attn_ex: invalid nq=%d nkv=%d hd=%d\n", nq, nkv, hd);
        return -1;
    }
    int group = nq / nkv;
    float scale = 1.0f / sqrtf((float)hd);
    dim3 g1(nkv, rows, nsplit);
    dim3 g2(rows, nq);
    if (hd == 128 && group == 8) {
        k_df_attn_part_t<128, 8><<<g1, 256, 0, (cudaStream_t)stream>>>(
            (const bf16 *)qkv, ld, (const bf16 *)cache_k, (const bf16 *)cache_v, interleaved, ring,
            a, rows, window, is_causal, window_anchor_at_start, nq, nkv, nsplit, scale,
            (float *)scratch_ml, (float *)scratch_acc);
        TY_CHECK(cudaGetLastError());
        k_df_attn_combine_t<128><<<g2, 128, 0, (cudaStream_t)stream>>>(
            (const float *)scratch_ml, (const float *)scratch_acc, nq, nsplit, (bf16 *)out);
    } else if (hd == 128 && group == 3) {
        k_df_attn_part_t<128, 3><<<g1, 96, 0, (cudaStream_t)stream>>>(
            (const bf16 *)qkv, ld, (const bf16 *)cache_k, (const bf16 *)cache_v, interleaved, ring,
            a, rows, window, is_causal, window_anchor_at_start, nq, nkv, nsplit, scale,
            (float *)scratch_ml, (float *)scratch_acc);
        TY_CHECK(cudaGetLastError());
        k_df_attn_combine_t<128><<<g2, 128, 0, (cudaStream_t)stream>>>(
            (const float *)scratch_ml, (const float *)scratch_acc, nq, nsplit, (bf16 *)out);
    } else if (hd == 64 && group == 2) {
        k_df_attn_part_t<64, 2><<<g1, 64, 0, (cudaStream_t)stream>>>(
            (const bf16 *)qkv, ld, (const bf16 *)cache_k, (const bf16 *)cache_v, interleaved, ring,
            a, rows, window, is_causal, window_anchor_at_start, nq, nkv, nsplit, scale,
            (float *)scratch_ml, (float *)scratch_acc);
        TY_CHECK(cudaGetLastError());
        k_df_attn_combine_t<64><<<g2, 64, 0, (cudaStream_t)stream>>>(
            (const float *)scratch_ml, (const float *)scratch_acc, nq, nsplit, (bf16 *)out);
    } else {
        size_t smem = (size_t)DF_ATT_TILE * (hd + 2) * sizeof(bf16) +
                      (size_t)DF_ATT_TILE * hd * sizeof(bf16) +
                      (size_t)group * hd * sizeof(float);
        if (smem > 48 * 1024) {
            TY_CHECK(cudaFuncSetAttribute(k_df_attn_part_generic,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          (int)smem));
        }
        k_df_attn_part_generic<<<g1, 256, smem, (cudaStream_t)stream>>>(
            (const bf16 *)qkv, ld, (const bf16 *)cache_k, (const bf16 *)cache_v, interleaved, ring,
            a, rows, window, is_causal, window_anchor_at_start, nq, nkv, hd, nsplit, scale,
            (float *)scratch_ml, (float *)scratch_acc);
        TY_CHECK(cudaGetLastError());
        k_df_attn_combine_generic<<<g2, hd, 0, (cudaStream_t)stream>>>(
            (const float *)scratch_ml, (const float *)scratch_acc, nq, hd, nsplit, (bf16 *)out);
    }
    TY_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int ty_df_attn(const void *qkv, int ld, const void *cache_l, int ring, int a, int rows,
                          int window, int nsplit, void *scratch_ml, void *scratch_acc, void *out,
                          void *stream) {
    return ty_df_attn_ex(qkv, ld, cache_l, nullptr, 1, ring, a, rows, window, 1, 0, DF_NQ, DF_NKV,
                         DF_HD, nsplit, scratch_ml, scratch_acc, out, stream);
}

// The draft block's K/V stay BF16. Only committed context rows are
// dequantised, with the usual FP8-to-BF16 rounding before attention.
__device__ __forceinline__ __nv_bfloat162 df_kvq_load_pair(const uint8_t *row, int h, int d2,
                                                          int nkv, int hd) {
    float pair[2];
    kvq_load<KVQ_FP8, 2>(pair, row, h, 2 * d2, nkv, hd);
    return __floats2bfloat162_rn(pair[0], pair[1]);
}

template <int HD, int GROUP>
__global__ void __launch_bounds__(GROUP * 32) k_df_attn_part_kvq_t(
    const bf16 *__restrict__ qkv, int ld, const uint8_t *__restrict__ cache_k,
    const uint8_t *__restrict__ cache_v, size_t row_bytes, int a, int rows, int nq, int nkv,
    int nsplit, float scale,
    float *__restrict__ part_ml, float *__restrict__ part_acc) {
    constexpr int ELEMS = HD / 32;
    __shared__ bf16 Ks[DF_ATT_TILE][HD + 2];
    __shared__ bf16 Vs[DF_ATT_TILE][HD];
    __shared__ float Qs[GROUP][HD];
    int kvh = blockIdx.x, i = blockIdx.y, sp = blockIdx.z;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int qh = kvh * GROUP + warp;
    int nkey = a + rows;
    int per = (nkey + nsplit - 1) / nsplit;
    int k0 = sp * per, k1 = min(nkey, k0 + per);
    const bf16 *q = qkv + (size_t)i * ld + (size_t)qh * HD;
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) Qs[warp][lane + 32 * j] = df_f(q[lane + 32 * j]) * scale;
    float m = -INFINITY, l = 0.f, acc[ELEMS];
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) acc[j] = 0.f;
    __syncwarp();
    for (int t0 = k0; t0 < k1; t0 += DF_ATT_TILE) {
        __syncthreads();
        for (int e = threadIdx.x; e < DF_ATT_TILE * (HD / 2); e += blockDim.x) {
            int kk = e / (HD / 2), d2 = e % (HD / 2);
            int key = t0 + kk;
            __nv_bfloat162 kvk = __floats2bfloat162_rn(0.f, 0.f), kvv = kvk;
            if (key < k1) {
                if (key < a) {
                    size_t off = (size_t)key * row_bytes;
                    kvk = df_kvq_load_pair(cache_k + off, kvh, d2, nkv, HD);
                    kvv = df_kvq_load_pair(cache_v + off, kvh, d2, nkv, HD);
                } else {
                    const bf16 *row = qkv + (size_t)(key - a) * ld;
                    kvk = ((const __nv_bfloat162 *)(row + (size_t)nq * HD + (size_t)kvh * HD))[d2];
                    kvv = ((const __nv_bfloat162 *)(row + (size_t)(nq + nkv) * HD + (size_t)kvh * HD))[d2];
                }
            }
            *(__nv_bfloat162 *)&Ks[kk][2 * d2] = kvk;
            *(__nv_bfloat162 *)&Vs[kk][2 * d2] = kvv;
        }
        __syncthreads();
        int key = t0 + lane;
        float s = -INFINITY;
        if (key < k1) {
            float d = 0.f;
#pragma unroll 16
            for (int c = 0; c < HD; c += 2) {
                __nv_bfloat162 kk = *(const __nv_bfloat162 *)&Ks[lane][c];
                d += Qs[warp][c] * __low2float(kk) + Qs[warp][c + 1] * __high2float(kk);
            }
            s = d;
        }
        float tm = s;
#pragma unroll
        for (int o = 16; o; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffff, tm, o));
        float nm = fmaxf(m, tm);
        float p = (s == -INFINITY) ? 0.f : __expf(s - nm);
        float corr = (m == -INFINITY) ? 0.f : __expf(m - nm);
        float ps = p;
#pragma unroll
        for (int o = 16; o; o >>= 1) ps += __shfl_xor_sync(0xffffffff, ps, o);
        l = l * corr + ps;
#pragma unroll
        for (int j = 0; j < ELEMS; ++j) acc[j] *= corr;
        int nk = min(DF_ATT_TILE, k1 - t0);
        for (int kk = 0; kk < nk; ++kk) {
            float pk = __shfl_sync(0xffffffff, p, kk);
#pragma unroll
            for (int j = 0; j < ELEMS; ++j) acc[j] += pk * df_f(Vs[kk][lane + 32 * j]);
        }
        m = nm;
    }
    size_t pi = (((size_t)i * nq + qh) * nsplit + sp);
    if (lane == 0) {
        part_ml[pi * 2] = m;
        part_ml[pi * 2 + 1] = l;
    }
#pragma unroll
    for (int j = 0; j < ELEMS; ++j) part_acc[pi * HD + lane + 32 * j] = acc[j];
}

__global__ void k_df_attn_part_kvq_generic(
    const bf16 *__restrict__ qkv, int ld, const uint8_t *__restrict__ cache_k,
    const uint8_t *__restrict__ cache_v, size_t row_bytes, int a, int rows, int nq, int nkv,
    int hd, int nsplit, float scale,
    float *__restrict__ part_ml, float *__restrict__ part_acc) {
    extern __shared__ unsigned char smem_raw[];
    int kpad = hd + 2;
    bf16 *Ks = (bf16 *)smem_raw;
    bf16 *Vs = Ks + DF_ATT_TILE * kpad;
    float *Qs = (float *)(Vs + DF_ATT_TILE * hd);

    int kvh = blockIdx.x, i = blockIdx.y, sp = blockIdx.z;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int nwarps = blockDim.x / 32;
    int group = nq / nkv;
    int elems = hd / 32;
    int nkey = a + rows;
    int per = (nkey + nsplit - 1) / nsplit;
    int k0 = sp * per, k1 = min(nkey, k0 + per);

    for (int g = warp; g < group; g += nwarps) {
        int qh = kvh * group + g;
        const bf16 *q = qkv + (size_t)i * ld + (size_t)qh * hd;
        for (int j = 0; j < elems; ++j) Qs[g * hd + lane + 32 * j] = df_f(q[lane + 32 * j]) * scale;
    }
    __syncthreads();

    for (int g0 = 0; g0 < group; g0 += nwarps) {
        int g = g0 + warp;
        float m = -INFINITY, l = 0.f, acc[8] = {0.f};
        for (int t0 = k0; t0 < k1; t0 += DF_ATT_TILE) {
            __syncthreads();
            for (int e = threadIdx.x; e < DF_ATT_TILE * (hd / 2); e += blockDim.x) {
                int kk = e / (hd / 2), d2 = e % (hd / 2);
                int key = t0 + kk;
                __nv_bfloat162 kvk = __floats2bfloat162_rn(0.f, 0.f), kvv = kvk;
                if (key < k1) {
                    if (key < a) {
                        size_t off = (size_t)key * row_bytes;
                        kvk = df_kvq_load_pair(cache_k + off, kvh, d2, nkv, hd);
                        kvv = df_kvq_load_pair(cache_v + off, kvh, d2, nkv, hd);
                    } else {
                        const bf16 *row = qkv + (size_t)(key - a) * ld;
                        kvk = ((const __nv_bfloat162 *)(row + (size_t)nq * hd + (size_t)kvh * hd))[d2];
                        kvv = ((const __nv_bfloat162 *)(row + (size_t)(nq + nkv) * hd + (size_t)kvh * hd))[d2];
                    }
                }
                *(__nv_bfloat162 *)&Ks[kk * kpad + 2 * d2] = kvk;
                *(__nv_bfloat162 *)&Vs[kk * hd + 2 * d2] = kvv;
            }
            __syncthreads();
            if (g < group) {
                int key = t0 + lane;
                float s = -INFINITY;
                if (key < k1) {
                    float d = 0.f;
                    for (int c = 0; c < hd; c += 2) {
                        __nv_bfloat162 kk = *(const __nv_bfloat162 *)&Ks[lane * kpad + c];
                        d += Qs[g * hd + c] * __low2float(kk) + Qs[g * hd + c + 1] * __high2float(kk);
                    }
                    s = d;
                }
                float tm = s;
#pragma unroll
                for (int o = 16; o; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffff, tm, o));
                float nm = fmaxf(m, tm);
                float p = (s == -INFINITY) ? 0.f : __expf(s - nm);
                float corr = (m == -INFINITY) ? 0.f : __expf(m - nm);
                float ps = p;
#pragma unroll
                for (int o = 16; o; o >>= 1) ps += __shfl_xor_sync(0xffffffff, ps, o);
                l = l * corr + ps;
                for (int j = 0; j < elems; ++j) acc[j] *= corr;
                int nk = min(DF_ATT_TILE, k1 - t0);
                for (int kk = 0; kk < nk; ++kk) {
                    float pk = __shfl_sync(0xffffffff, p, kk);
                    for (int j = 0; j < elems; ++j) acc[j] += pk * df_f(Vs[kk * hd + lane + 32 * j]);
                }
                m = nm;
            }
        }
        if (g < group) {
            int qh = kvh * group + g;
            size_t pi = (((size_t)i * nq + qh) * nsplit + sp);
            if (lane == 0) {
                part_ml[pi * 2] = m;
                part_ml[pi * 2 + 1] = l;
            }
            for (int j = 0; j < elems; ++j) part_acc[pi * hd + lane + 32 * j] = acc[j];
        }
    }
}

extern "C" int ty_df_attn_kvq(const void *qkv, int ld, const void *cache_k, const void *cache_v,
                              size_t row_bytes, int a, int rows, int nq, int nkv, int hd,
                              int nsplit, void *scratch_ml, void *scratch_acc, void *out, void *stream) {
    if (rows <= 0) return 0;
    if (nkv <= 0 || nq <= 0 || nq % nkv != 0 || (hd != 64 && hd != 128)) {
        fprintf(stderr, "[tenyak] ty_df_attn_kvq: invalid nq=%d nkv=%d hd=%d\n", nq, nkv, hd);
        return -1;
    }
    int group = nq / nkv;
    float scale = 1.0f / sqrtf((float)hd);
    dim3 g1(nkv, rows, nsplit), g2(rows, nq);
    if (hd == 128 && group == 3) {
        k_df_attn_part_kvq_t<128, 3><<<g1, 96, 0, (cudaStream_t)stream>>>(
            (const bf16 *)qkv, ld, (const uint8_t *)cache_k, (const uint8_t *)cache_v, row_bytes,
            a, rows, nq, nkv, nsplit, scale, (float *)scratch_ml, (float *)scratch_acc);
        TY_CHECK(cudaGetLastError());
        k_df_attn_combine_t<128><<<g2, 128, 0, (cudaStream_t)stream>>>(
            (const float *)scratch_ml, (const float *)scratch_acc, nq, nsplit, (bf16 *)out);
    } else {
        size_t smem = (size_t)DF_ATT_TILE * (2 * hd + 2) * sizeof(bf16) +
                      (size_t)group * hd * sizeof(float);
        if (smem > 48 * 1024) {
            TY_CHECK(cudaFuncSetAttribute(k_df_attn_part_kvq_generic,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        }
        k_df_attn_part_kvq_generic<<<g1, 256, smem, (cudaStream_t)stream>>>(
            (const bf16 *)qkv, ld, (const uint8_t *)cache_k, (const uint8_t *)cache_v, row_bytes,
            a, rows, nq, nkv, hd, nsplit, scale, (float *)scratch_ml, (float *)scratch_acc);
        TY_CHECK(cudaGetLastError());
        k_df_attn_combine_generic<<<g2, hd, 0, (cudaStream_t)stream>>>(
            (const float *)scratch_ml, (const float *)scratch_acc, nq, hd, nsplit, (bf16 *)out);
    }
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ------------------------------------------------------------------- top-k
#define DF_TOPK 16
#define DF_TK_CH 32
// Per (row, chunk): each thread keeps a sorted local top-16, then 16 rounds of
// block argmax pick the chunk's top-16.  Ties go to the lower column.
static __device__ __forceinline__ bool df_better(float v, int i, float bv, int bi) {
    if (i == INT_MAX) return false;
    if (bi == INT_MAX) return true;
    bool vn = isnan(v), bn = isnan(bv);
    if (vn != bn) return !vn;
    return v > bv || ((v == bv || (vn && bn)) && i < bi);
}
__global__ void __launch_bounds__(256) k_df_topk_part(const bf16 *__restrict__ x, int cols, int ld,
                                                      float *__restrict__ pv, int *__restrict__ pi) {
    int r = blockIdx.x, ch = blockIdx.y;
    int per = (cols + DF_TK_CH - 1) / DF_TK_CH;
    int c0 = ch * per, c1 = min(cols, c0 + per);
    float lv[DF_TOPK];
    int li[DF_TOPK];
#pragma unroll
    for (int j = 0; j < DF_TOPK; ++j) { lv[j] = -INFINITY; li[j] = INT_MAX; }
    const bf16 *row = x + (size_t)r * ld;
    for (int c = c0 + threadIdx.x; c < c1; c += blockDim.x) {
        float v = df_f(row[c]);
        if (!df_better(v, c, lv[DF_TOPK - 1], li[DF_TOPK - 1])) continue;
        int j = DF_TOPK - 1;
        while (j > 0 && df_better(v, c, lv[j - 1], li[j - 1])) {
            lv[j] = lv[j - 1];
            li[j] = li[j - 1];
            --j;
        }
        lv[j] = v;
        li[j] = c;
    }
    __shared__ float sv[8];
    __shared__ int si[8], st[8];
    __shared__ int winner;
    int ptr = 0;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int round = 0; round < DF_TOPK; ++round) {
        float v = ptr < DF_TOPK ? lv[ptr] : -INFINITY;
        int i = ptr < DF_TOPK ? li[ptr] : INT_MAX;
        // dynamic index into a register array -> local memory; small and rare
        int t = threadIdx.x;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, v, o);
            int oi = __shfl_xor_sync(0xffffffff, i, o);
            int ot = __shfl_xor_sync(0xffffffff, t, o);
            if (df_better(ov, oi, v, i)) { v = ov; i = oi; t = ot; }
        }
        if (lane == 0) { sv[warp] = v; si[warp] = i; st[warp] = t; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bv = sv[0];
            int bi = si[0], bt = st[0];
            for (int w = 1; w < 8; ++w)
                if (df_better(sv[w], si[w], bv, bi)) { bv = sv[w]; bi = si[w]; bt = st[w]; }
            size_t o = ((size_t)r * DF_TK_CH + ch) * DF_TOPK + round;
            pv[o] = bv;
            pi[o] = bi;
            winner = bt;
        }
        __syncthreads();
        if (threadIdx.x == winner) ++ptr;
        __syncthreads();
    }
}

// Merge DF_TK_CH x 16 candidates per row into the row's top-16 (descending).
__global__ void k_df_topk_final(const float *__restrict__ pv, const int *__restrict__ pi,
                                float *__restrict__ ov, int *__restrict__ oi) {
    int r = blockIdx.x;
    const int n = DF_TK_CH * DF_TOPK;  // 512
    __shared__ float v[n];
    __shared__ int id[n];
    for (int e = threadIdx.x; e < n; e += blockDim.x) {
        v[e] = pv[(size_t)r * n + e];
        id[e] = pi[(size_t)r * n + e];
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        int lane = threadIdx.x;
        for (int round = 0; round < DF_TOPK; ++round) {
            float bv = -INFINITY;
            int bi = INT_MAX, be = -1;
            for (int e = lane; e < n; e += 32)
                if (id[e] != INT_MIN && df_better(v[e], id[e], bv, bi)) { bv = v[e]; bi = id[e]; be = e; }
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                float xv = __shfl_xor_sync(0xffffffff, bv, o);
                int xi = __shfl_xor_sync(0xffffffff, bi, o);
                int xe = __shfl_xor_sync(0xffffffff, be, o);
                if (df_better(xv, xi, bv, bi)) { bv = xv; bi = xi; be = xe; }
            }
            if (lane == 0) {
                ov[r * DF_TOPK + round] = bv;
                oi[r * DF_TOPK + round] = bi;
                if (be >= 0) id[be] = INT_MIN;
            }
            __syncwarp();
        }
    }
}

// Merge two top-16 sets per row into the row's top-16 (descending).  One warp
// per row, one candidate per lane; a lane's rank is how many of the 32 beat it
// under `df_better`, which is a strict total order because the two sets hold
// disjoint column indices, so every rank below 16 is unique and the scatter
// needs no atomics.
__global__ void k_df_merge16(const float *__restrict__ va, const int *__restrict__ ia,
                             const float *__restrict__ vb, const int *__restrict__ ib,
                             float *__restrict__ ov, int *__restrict__ oi, int rows) {
    int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int t = threadIdx.x & 31;
    // `rows` must be passed: the old guard compared r against
    // gridDim.x * (blockDim.x / 32), which is exactly the number of warps
    // launched, so it was never true and a 1-stream draft (rows = 7) ran an
    // extra out-of-bounds warp.
    if (r >= rows) return;
    const float *A = va + (size_t)r * DF_TOPK;
    const int *IA = ia + (size_t)r * DF_TOPK;
    const float *B = vb + (size_t)r * DF_TOPK;
    const int *IB = ib + (size_t)r * DF_TOPK;
    float v = t < DF_TOPK ? A[t] : B[t - DF_TOPK];
    int i = t < DF_TOPK ? IA[t] : IB[t - DF_TOPK];
    int rank = 0;
#pragma unroll
    for (int j = 0; j < 2 * DF_TOPK; ++j) {
        float w = j < DF_TOPK ? A[j] : B[j - DF_TOPK];
        int k = j < DF_TOPK ? IA[j] : IB[j - DF_TOPK];
        if (df_better(w, k, v, i)) ++rank;
    }
    if (rank < DF_TOPK) {
        ov[(size_t)r * DF_TOPK + rank] = v;
        oi[(size_t)r * DF_TOPK + rank] = i;
    }
}

// `k_df_topk16` reports column indices relative to the slice it was given, so
// the control-token topk returns 0..275, not real token ids.  Merging those
// against cand_i (0..vocab) made `<|im_end|>` arrive as id 2 with its own
// logit, and made the two id sets overlap, breaking df_better's strict total
// order.  Rebase them to [CTRL_FIRST, vocab) before the merge.
__global__ void k_df_add_offset(int *ix, int n, int off) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ix[i] += off;
}

extern "C" int ty_df_add_offset(void *ix, int n, int off, void *stream) {
    if (n <= 0) return 0;
    int th = 128, bl = (n + th - 1) / th;
    k_df_add_offset<<<bl, th, 0, (cudaStream_t)stream>>>((int *)ix, n, off);
    TY_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int ty_df_merge16(const void *va, const void *ia, const void *vb, const void *ib,
                             void *out_v, void *out_i, int rows, void *stream) {
    int warps_per_block = 8;
    int blocks = (rows + warps_per_block - 1) / warps_per_block;
    k_df_merge16<<<blocks, warps_per_block * 32, 0, (cudaStream_t)stream>>>(
        (const float *)va, (const int *)ia, (const float *)vb, (const int *)ib,
        (float *)out_v, (int *)out_i, rows);
    TY_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int ty_df_topk16(const void *x, int rows, int cols, int ld, void *scratch_v,
                            void *scratch_i, float *out_v, int *out_i, void *stream) {
    dim3 g(rows, DF_TK_CH);
    k_df_topk_part<<<g, 256, 0, (cudaStream_t)stream>>>((const bf16 *)x, cols, ld,
                                                        (float *)scratch_v, (int *)scratch_i);
    TY_CHECK(cudaGetLastError());
    k_df_topk_final<<<rows, 256, 0, (cudaStream_t)stream>>>(
        (const float *)scratch_v, (const int *)scratch_i, out_v, out_i);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------- selector walk
// score[e][c] = unary[e][c] + sum_r bf16(P[pred][r] * hp[e][r]) * S[cand[e][c]][r]
// pred = anchor for e = 0, else the candidate chosen at e - 1.  Greedy.
__global__ void __launch_bounds__(256) k_df_select(const int *__restrict__ cand,
                                                   const float *__restrict__ unary,
                                                   const bf16 *__restrict__ hp,  // [n][rank]
                                                   const bf16 *__restrict__ P,
                                                   const bf16 *__restrict__ S, int rank, int n,
                                                   const int *__restrict__ anchor,
                                                   int *__restrict__ out) {
    __shared__ float sc[DF_TOPK];
    __shared__ int pick;
    int t = threadIdx.x;
    int c = t / 16, part = t % 16;
    int pred = anchor[0];
    int chunk = rank / 16;
    for (int e = 0; e < n; ++e) {
        int cid = cand[e * DF_TOPK + c];
        const bf16 *pr = P + (size_t)pred * rank;
        const bf16 *sr = S + (size_t)cid * rank;
        const bf16 *hr = hp + (size_t)e * rank;
        float s = 0.f;
        for (int k = part * chunk; k < (part + 1) * chunk; ++k)
            s += df_f(df_b(df_f(pr[k]) * df_f(hr[k]))) * df_f(sr[k]);
#pragma unroll
        for (int o = 8; o; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        if (part == 0) sc[c] = unary[e * DF_TOPK + c] + s;
        __syncthreads();
        if (t == 0) {
            int b = 0;
            for (int j = 1; j < DF_TOPK; ++j)
                if (sc[j] > sc[b]) b = j;
            pick = b;
            out[e] = cand[e * DF_TOPK + b];
        }
        __syncthreads();
        pred = cand[e * DF_TOPK + pick];
        __syncthreads();
    }
}

extern "C" int ty_df_select(const int *cand, const float *unary, const void *hp, const void *P,
                            const void *S, int rank, int n, const int *anchor, int *out,
                            void *stream) {
    k_df_select<<<1, 256, 0, (cudaStream_t)stream>>>(cand, unary, (const bf16 *)hp,
                                                     (const bf16 *)P, (const bf16 *)S, rank, n,
                                                     anchor, out);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ============================================================================
// Inkling-2-Mini DSpark MTP kernels
// ============================================================================

// Mix `ntaps` target hidden tensors with `alpha_f32[ntaps]` and apply plain RMSNorm.
// taps: [*, ntaps, h] bf16, alpha_f32: [ntaps] f32, norm_w: [h] bf16, out: [*, h] bf16.
__global__ void k_dspark_mix_rmsnorm(const bf16 *__restrict__ taps,
                                     const float *__restrict__ alpha_f32,
                                     const bf16 *__restrict__ norm_w, bf16 *__restrict__ out,
                                     int rows, int ntaps, int h, float eps,
                                     const int *__restrict__ src_row_idx_opt,
                                     const int *__restrict__ dst_row_idx_opt) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int src_r = src_row_idx_opt ? src_row_idx_opt[r] : r;
    int dst_r = dst_row_idx_opt ? dst_row_idx_opt[r] : r;
    const bf16 *row_taps = taps + (size_t)src_r * ntaps * h;

    float reg_m[8];
    float ss = 0.f;
    int idx = 0;
    for (int c = threadIdx.x; c < h; c += blockDim.x) {
        float m = 0.f;
        for (int t = 0; t < ntaps; ++t) {
            m += df_f(row_taps[(size_t)t * h + c]) * alpha_f32[t];
        }
        if (idx < 8) reg_m[idx] = m;
        ++idx;
        ss += m * m;
    }

    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffff, ss, o);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        int nw = (blockDim.x + 31) / 32;
        float v = (threadIdx.x < nw) ? s[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (threadIdx.x == 0) s[0] = v;
    }
    __syncthreads();
    float inv = rsqrtf(s[0] / (float)h + eps);

    bf16 *orow = out + (size_t)dst_r * h;
    idx = 0;
    for (int c = threadIdx.x; c < h; c += blockDim.x) {
        float m;
        if (idx < 8) {
            m = reg_m[idx];
        } else {
            m = 0.f;
            for (int t = 0; t < ntaps; ++t) {
                m += df_f(row_taps[(size_t)t * h + c]) * alpha_f32[t];
            }
        }
        ++idx;
        orow[c] = df_b(m * inv * df_f(norm_w[c]));
    }
}

extern "C" int ty_dspark_mix_rmsnorm_indexed(const void *taps, const float *alpha_f32,
                                             const void *norm_w, void *out, int rows, int ntaps,
                                             int h, float eps, const int *src_row_idx_opt,
                                             const int *dst_row_idx_opt, void *stream) {
    if (rows <= 0) return 0;
    int threads = (h >= 1024) ? 512 : 256;
    k_dspark_mix_rmsnorm<<<rows, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)taps, alpha_f32, (const bf16 *)norm_w, (bf16 *)out, rows, ntaps, h, eps,
        src_row_idx_opt, dst_row_idx_opt);
    TY_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int ty_dspark_mix_rmsnorm(const void *taps, const float *alpha_f32, const void *norm_w,
                                     void *out, int rows, int ntaps, int h, float eps,
                                     void *stream) {
    return ty_dspark_mix_rmsnorm_indexed(taps, alpha_f32, norm_w, out, rows, ntaps, h, eps,
                                         nullptr, nullptr, stream);
}

// SwiGLU over packed [rows, 2 * inter] BF16 ([gate | up] per row) -> [rows, inter] BF16.
__global__ void k_dspark_swiglu_concat(const bf16 *__restrict__ gu, bf16 *__restrict__ out,
                                       int inter) {
    int r = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= inter) return;
    const bf16 *row = gu + (size_t)r * 2 * inter;
    float g = df_f(row[c]);
    float u = df_f(row[inter + c]);
    out[(size_t)r * inter + c] = df_b(df_f(df_b(g / (1.0f + expf(-g)))) * u);
}

extern "C" int ty_dspark_swiglu_concat(const void *gu, void *out, int rows, int inter,
                                       void *stream) {
    if (rows <= 0 || inter <= 0) return 0;
    dim3 grid((inter + 255) / 256, rows);
    k_dspark_swiglu_concat<<<grid, 256, 0, (cudaStream_t)stream>>>((const bf16 *)gu, (bf16 *)out,
                                                                   inter);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// Build [bs * block_size, h] block embeddings:
//   row 0 of each sequence: rmsnorm(anchor_embed[b], embed_norm_w, eps)
//   rows 1..block_size-1:   mask_embed
__global__ void k_dspark_build_block_embeds(const bf16 *__restrict__ anchor_embed,
                                            const bf16 *__restrict__ embed_norm_w,
                                            const bf16 *__restrict__ mask_embed,
                                            bf16 *__restrict__ out, int bs, int block_size, int h,
                                            float eps) {
    int b = blockIdx.x;
    int pos = blockIdx.y;
    if (b >= bs || pos >= block_size) return;
    bf16 *orow = out + ((size_t)b * block_size + pos) * h;
    if (pos > 0) {
        for (int c = threadIdx.x; c < h; c += blockDim.x) orow[c] = mask_embed[c];
        return;
    }
    const bf16 *arow = anchor_embed + (size_t)b * h;
    float ss = 0.f;
    for (int c = threadIdx.x; c < h; c += blockDim.x) {
        float v = df_f(arow[c]);
        ss += v * v;
    }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffff, ss, o);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        int nw = (blockDim.x + 31) / 32;
        float v = (threadIdx.x < nw) ? s[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (threadIdx.x == 0) s[0] = v;
    }
    __syncthreads();
    float inv = rsqrtf(s[0] / (float)h + eps);
    for (int c = threadIdx.x; c < h; c += blockDim.x) {
        orow[c] = df_b(df_f(arow[c]) * inv * df_f(embed_norm_w[c]));
    }
}

extern "C" int ty_dspark_build_block_embeds(const void *anchor_embed, const void *embed_norm_w,
                                            const void *mask_embed, void *out, int bs,
                                            int block_size, int h, float eps, void *stream) {
    if (bs <= 0 || block_size <= 0) return 0;
    dim3 grid(bs, block_size);
    int threads = (h >= 1024) ? 512 : 256;
    k_dspark_build_block_embeds<<<grid, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)anchor_embed, (const bf16 *)embed_norm_w, (const bf16 *)mask_embed,
        (bf16 *)out, bs, block_size, h, eps);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// Concatenate [state, markov_w1[prev_tokens], hidden, f_rnn] -> [bs, 2*rank + 2*h].
// If state == nullptr, zeros are written for [0..rank).
__global__ void k_dspark_rnn_inputs(const bf16 *__restrict__ state,
                                    const int *__restrict__ prev_tokens,
                                    const bf16 *__restrict__ markov_w1,
                                    const bf16 *__restrict__ hidden,
                                    const bf16 *__restrict__ f_rnn, bf16 *__restrict__ out, int bs,
                                    int rank, int h, int hidden_stride) {
    int b = blockIdx.x;
    if (b >= bs) return;
    int width = 2 * rank + 2 * h;
    bf16 *orow = out + (size_t)b * width;
    int tok = prev_tokens[b];
    const bf16 *w1_row = markov_w1 + (size_t)tok * rank;
    const bf16 *h_row = hidden + (size_t)b * hidden_stride;
    const bf16 *f_row = f_rnn + (size_t)b * h;
    const bf16 *s_row = state ? (state + (size_t)b * rank) : nullptr;
    bf16 zero = df_b(0.f);

    for (int i = threadIdx.x; i < rank; i += blockDim.x) {
        orow[i] = s_row ? s_row[i] : zero;
        orow[rank + i] = w1_row[i];
    }
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        orow[2 * rank + i] = h_row[i];
        orow[2 * rank + h + i] = f_row[i];
    }
}

extern "C" int ty_dspark_rnn_inputs(const void *state, const int *prev_tokens,
                                    const void *markov_w1, const void *hidden, const void *f_rnn,
                                    void *out, int bs, int rank, int h, int hidden_stride,
                                    void *stream) {
    if (bs <= 0) return 0;
    int threads = (h >= 1024) ? 512 : 256;
    k_dspark_rnn_inputs<<<bs, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)state, prev_tokens, (const bf16 *)markov_w1, (const bf16 *)hidden,
        (const bf16 *)f_rnn, (bf16 *)out, bs, rank, h, hidden_stride);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// Markov RNN gating with exact BF16 intermediate roundings matching SGLang:
//   gate = bf16(1 / (1 + exp(-f32(gate_raw))))
//   new_state = bf16(bf16(gate * state) + bf16(bf16(1 - gate) * bf16(tanh(cand_raw))))
//   latent = bf16(tanh(out_raw))
// If state == nullptr, treats state as 0.
__global__ void k_dspark_rnn_gates(const bf16 *__restrict__ proj, const bf16 *__restrict__ state,
                                   bf16 *__restrict__ new_state, bf16 *__restrict__ latent, int bs,
                                   int rank) {
    int b = blockIdx.x;
    if (b >= bs) return;
    const bf16 *pr = proj + (size_t)b * 3 * rank;
    const bf16 *sr = state ? (state + (size_t)b * rank) : nullptr;
    bf16 *nsr = new_state + (size_t)b * rank;
    bf16 *lr = latent + (size_t)b * rank;

    for (int c = threadIdx.x; c < rank; c += blockDim.x) {
        float gate_raw = df_f(pr[c]);
        float cand_raw = df_f(pr[rank + c]);
        float out_raw = df_f(pr[2 * rank + c]);
        float st = sr ? df_f(sr[c]) : 0.f;
        float gate = df_f(df_b(1.0f / (1.0f + expf(-gate_raw))));
        float kept = df_f(df_b(gate * st));
        float one_minus_gate = df_f(df_b(1.0f - gate));
        float cand = df_f(df_b(tanhf(cand_raw)));
        float blend = df_f(df_b(one_minus_gate * cand));
        nsr[c] = df_b(kept + blend);
        lr[c] = df_b(tanhf(out_raw));
    }
}

extern "C" int ty_dspark_rnn_gates(const void *proj, const void *state, void *new_state,
                                   void *latent, int bs, int rank, void *stream) {
    if (bs <= 0) return 0;
    int threads = rank < 256 ? ((rank + 31) / 32) * 32 : 256;
    if (threads < 32) threads = 32;
    k_dspark_rnn_gates<<<bs, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)proj, (const bf16 *)state, (bf16 *)new_state, (bf16 *)latent, bs, rank);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// Pre-fold unembed[:vocab, h] with hidden_out_w[h, rank] and hidden_out_b[h] in FP64 -> BF16.
// Its output is cached on disk (crates/tenyak-engine/src/foldcache.rs): if this
// kernel's arithmetic changes, bump KERNEL_TAG there.
__global__ void k_dspark_fold_fp64(const bf16 *__restrict__ unembed,
                                   const bf16 *__restrict__ hidden_out_w,
                                   const bf16 *__restrict__ hidden_out_b, bf16 *__restrict__ fold_w,
                                   bf16 *__restrict__ fold_b, int vocab, int h, int rank) {
    int v = blockIdx.x;
    if (v >= vocab) return;
    int t = threadIdx.x;
    __shared__ double sh_u[256];
    __shared__ double sh_b[256];

    double acc_b = 0.0;
    for (int r0 = 0; r0 < rank; r0 += blockDim.x) {
        int r = r0 + t;
        double acc_w = 0.0;
        for (int k0 = 0; k0 < h; k0 += 256) {
            int nk = min(256, h - k0);
            if (t < nk) sh_u[t] = (double)df_f(unembed[(size_t)v * h + k0 + t]);
            __syncthreads();
            if (r < rank) {
                for (int dk = 0; dk < nk; ++dk) {
                    acc_w += sh_u[dk] * (double)df_f(hidden_out_w[(size_t)(k0 + dk) * rank + r]);
                }
            }
            if (r0 == 0 && t < nk) {
                acc_b += sh_u[t] * (double)df_f(hidden_out_b[k0 + t]);
            }
            __syncthreads();
        }
        if (r < rank) {
            fold_w[(size_t)v * rank + r] = df_b((float)acc_w);
        }
    }
    sh_b[t] = acc_b;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) sh_b[t] += sh_b[t + s];
        __syncthreads();
    }
    if (t == 0) fold_b[v] = df_b((float)sh_b[0]);
}

extern "C" int ty_dspark_fold_fp64(const void *unembed, const void *hidden_out_w,
                                   const void *hidden_out_b, void *fold_w, void *fold_b, int vocab,
                                   int h, int rank, void *stream) {
    if (vocab <= 0) return 0;
    k_dspark_fold_fp64<<<vocab, 256, 0, (cudaStream_t)stream>>>(
        (const bf16 *)unembed, (const bf16 *)hidden_out_w, (const bf16 *)hidden_out_b,
        (bf16 *)fold_w, (bf16 *)fold_b, vocab, h, rank);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// Fused fold step + deterministic two-pass parallel argmax (ties to lowest id),
// with optional two-slice vocabulary [0..prefix_cols) U [tail_start..tail_start+tail_len)
// and exact online softmax probability p(argmax) over the evaluated vocabulary.
#define DF_FOLD_CH 256
#define DF_FOLD_MAX_B 8
__global__ void __launch_bounds__(256) k_dspark_fold_part(
    const void *__restrict__ base_logits, int base_is_f32,
    const void *__restrict__ base_tail_opt, int tail_start, int tail_len, int ld_tail,
    const bf16 *__restrict__ latent, const bf16 *__restrict__ fold_w,
    const bf16 *__restrict__ fold_b, int track_prob, float *__restrict__ out_logits_f32_opt,
    float *__restrict__ scratch_val, int *__restrict__ scratch_idx, int bs, int prefix_cols,
    int ld_base, int rank, float softcap) {
    int ch = blockIdx.x;
    int b_base = blockIdx.y * DF_FOLD_MAX_B;
    int b_cnt = min(DF_FOLD_MAX_B, bs - b_base);
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int total_eval = prefix_cols + tail_len;
    int per = (total_eval + DF_FOLD_CH - 1) / DF_FOLD_CH;
    int e0 = ch * per, e1 = min(total_eval, e0 + per);

    const bool vec_u4 =
        ((rank & 7) == 0) && (((((uintptr_t)fold_w) | ((uintptr_t)latent)) & 15) == 0);

    // sh_lat[bi][j][l] stores latent[b_base + bi, l * 8 + j] when rank <= 256 && vec_u4
    // for zero-bank-conflict warp reads aligned with coalesced uint4 loads of fold_w.
    __shared__ float sh_lat[DF_FOLD_MAX_B][8][32];
    if (rank <= 256) {
        if (vec_u4) {
            for (int bi = 0; bi < b_cnt; ++bi) {
                const bf16 *lat_b = latent + (size_t)(b_base + bi) * rank;
                for (int r = threadIdx.x; r < rank; r += blockDim.x) {
                    sh_lat[bi][r & 7][r >> 3] = df_f(lat_b[r]);
                }
            }
        } else {
            float (*sh_lat_flat)[256] = (float (*)[256])sh_lat;
            for (int bi = 0; bi < b_cnt; ++bi) {
                const bf16 *lat_b = latent + (size_t)(b_base + bi) * rank;
                for (int r = threadIdx.x; r < rank; r += blockDim.x) {
                    sh_lat_flat[bi][r] = df_f(lat_b[r]);
                }
            }
        }
        __syncthreads();
    }

    float best_v[DF_FOLD_MAX_B];
    int best_i[DF_FOLD_MAX_B];
    float max_l[DF_FOLD_MAX_B];
    float sum_exp[DF_FOLD_MAX_B];
#pragma unroll
    for (int bi = 0; bi < DF_FOLD_MAX_B; ++bi) {
        best_v[bi] = -INFINITY;
        best_i[bi] = INT_MAX;
        max_l[bi] = -INFINITY;
        sum_exp[bi] = 0.f;
    }

    for (int e = e0 + warp; e < e1; e += 8) {
        int v = (e < prefix_cols) ? e : (tail_start + (e - prefix_cols));
        float dot[DF_FOLD_MAX_B];
#pragma unroll
        for (int bi = 0; bi < DF_FOLD_MAX_B; ++bi) dot[bi] = 0.f;

        if (vec_u4) {
            const uint4 *fw_u4 = (const uint4 *)(fold_w + (size_t)v * rank);
            if (rank <= 256) {
                int k = lane * 8;
                if (k < rank) {
                    union {
                        uint4 u;
                        __nv_bfloat162 b[4];
                    } raw;
                    raw.u = fw_u4[lane];
                    float wf[8];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 f2 = __bfloat1622float2(raw.b[p]);
                        wf[2 * p] = f2.x;
                        wf[2 * p + 1] = f2.y;
                    }
                    for (int bi = 0; bi < b_cnt; ++bi) {
                        float acc = 0.f;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            acc += wf[j] * sh_lat[bi][j][lane];
                        }
                        dot[bi] += acc;
                    }
                }
            } else {
                for (int k = lane * 8; k < rank; k += 256) {
                    union {
                        uint4 u;
                        __nv_bfloat162 b[4];
                    } raw;
                    raw.u = fw_u4[k >> 3];
                    float wf[8];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 f2 = __bfloat1622float2(raw.b[p]);
                        wf[2 * p] = f2.x;
                        wf[2 * p + 1] = f2.y;
                    }
                    for (int bi = 0; bi < b_cnt; ++bi) {
                        const uint4 *lat_u4 =
                            (const uint4 *)(latent + (size_t)(b_base + bi) * rank);
                        union {
                            uint4 u;
                            __nv_bfloat162 b[4];
                        } lraw;
                        lraw.u = lat_u4[k >> 3];
                        float acc = 0.f;
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            float2 lf2 = __bfloat1622float2(lraw.b[p]);
                            acc += wf[2 * p] * lf2.x + wf[2 * p + 1] * lf2.y;
                        }
                        dot[bi] += acc;
                    }
                }
            }
        } else {
            const bf16 *fw = fold_w + (size_t)v * rank;
            float (*sh_lat_flat)[256] = (float (*)[256])sh_lat;
            for (int r = lane; r < rank; r += 32) {
                float wv = df_f(fw[r]);
                for (int bi = 0; bi < b_cnt; ++bi) {
                    float lv = (rank <= 256)
                                   ? sh_lat_flat[bi][r]
                                   : df_f(latent[(size_t)(b_base + bi) * rank + r]);
                    dot[bi] += wv * lv;
                }
            }
        }

        for (int bi = 0; bi < b_cnt; ++bi) {
#pragma unroll
            for (int o = 16; o; o >>= 1) dot[bi] += __shfl_xor_sync(0xffffffff, dot[bi], o);
        }

        if (lane == 0) {
            float fb = df_f(fold_b[v]);
            for (int bi = 0; bi < b_cnt; ++bi) {
                int b = b_base + bi;
                float base;
                if (e < prefix_cols) {
                    base = base_is_f32
                               ? ((const float *)base_logits)[(size_t)b * ld_base + e]
                               : df_f(((const bf16 *)base_logits)[(size_t)b * ld_base + e]);
                } else {
                    int j = e - prefix_cols;
                    base = base_is_f32
                               ? ((const float *)base_tail_opt)[(size_t)b * ld_tail + j]
                               : df_f(((const bf16 *)base_tail_opt)[(size_t)b * ld_tail + j]);
                }
                float val = base + (fb + dot[bi]);
                if (out_logits_f32_opt || track_prob) {
                    float logit = (softcap > 0.f) ? (softcap * tanhf(val / softcap)) : val;
                    if (out_logits_f32_opt) {
                        out_logits_f32_opt[(size_t)b * total_eval + e] = logit;
                    }
                    if (track_prob && !isnan(logit)) {
                        if (logit > max_l[bi]) {
                            sum_exp[bi] = (max_l[bi] == -INFINITY)
                                              ? 1.f
                                              : (sum_exp[bi] * __expf(max_l[bi] - logit) + 1.f);
                            max_l[bi] = logit;
                        } else if (logit == max_l[bi]) {
                            if (logit > -INFINITY) sum_exp[bi] += 1.f;
                        } else if (logit > -INFINITY) {
                            sum_exp[bi] += __expf(logit - max_l[bi]);
                        }
                    }
                }
                if (df_better(val, v, best_v[bi], best_i[bi])) {
                    best_v[bi] = val;
                    best_i[bi] = v;
                }
            }
        }
    }

    __shared__ float sv[DF_FOLD_MAX_B][8];
    __shared__ int si[DF_FOLD_MAX_B][8];
    __shared__ float sm[DF_FOLD_MAX_B][8];
    __shared__ float sl[DF_FOLD_MAX_B][8];
    if (lane == 0) {
        for (int bi = 0; bi < b_cnt; ++bi) {
            sv[bi][warp] = best_v[bi];
            si[bi][warp] = best_i[bi];
            if (track_prob) {
                sm[bi][warp] = max_l[bi];
                sl[bi][warp] = sum_exp[bi];
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < b_cnt) {
        int bi = threadIdx.x;
        int b = b_base + bi;
        float bv = sv[bi][0];
        int bi_idx = si[bi][0];
        for (int w = 1; w < 8; ++w) {
            if (df_better(sv[bi][w], si[bi][w], bv, bi_idx)) {
                bv = sv[bi][w];
                bi_idx = si[bi][w];
            }
        }
        size_t val_stride = track_prob ? (size_t)(3 * DF_FOLD_CH) : (size_t)DF_FOLD_CH;
        scratch_val[(size_t)b * val_stride + ch] = bv;
        scratch_idx[(size_t)b * DF_FOLD_CH + ch] = bi_idx;
        if (track_prob) {
            float cm = sm[bi][0];
            for (int w = 1; w < 8; ++w) cm = fmaxf(cm, sm[bi][w]);
            float cs = 0.f;
            if (cm > -INFINITY) {
                for (int w = 0; w < 8; ++w) {
                    if (sm[bi][w] > -INFINITY) {
                        cs += (sm[bi][w] == cm) ? sl[bi][w] : (sl[bi][w] * __expf(sm[bi][w] - cm));
                    }
                }
            }
            scratch_val[(size_t)b * val_stride + DF_FOLD_CH + ch] = cm;
            scratch_val[(size_t)b * val_stride + 2 * DF_FOLD_CH + ch] = cs;
        }
    }
}

__global__ void __launch_bounds__(256) k_dspark_fold_final(
    const float *__restrict__ scratch_val, const int *__restrict__ scratch_idx,
    int *__restrict__ out_tok, float *__restrict__ out_prob_opt) {
    int b = blockIdx.x;
    int t = threadIdx.x;
    int warp = t / 32, lane = t % 32;
    int track_prob = (out_prob_opt != nullptr);
    size_t val_stride = track_prob ? (size_t)(3 * DF_FOLD_CH) : (size_t)DF_FOLD_CH;
    float bv = scratch_val[(size_t)b * val_stride + t];
    int bi = scratch_idx[(size_t)b * DF_FOLD_CH + t];
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, bv, o);
        int oi = __shfl_xor_sync(0xffffffff, bi, o);
        if (df_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -INFINITY;
        int i = (lane < 8) ? si[lane] : INT_MAX;
#pragma unroll
        for (int o = 4; o; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, v, o);
            int oi = __shfl_xor_sync(0xffffffff, i, o);
            if (df_better(ov, oi, v, i)) {
                v = ov;
                i = oi;
            }
        }
        if (lane == 0) out_tok[b] = (i == INT_MAX) ? 0 : i;
    }
    if (!track_prob) return;

    float cm = scratch_val[(size_t)b * val_stride + DF_FOLD_CH + t];
    float cs = scratch_val[(size_t)b * val_stride + 2 * DF_FOLD_CH + t];
    float wm = cm;
#pragma unroll
    for (int o = 16; o; o >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffff, wm, o));
    __shared__ float sm[8];
    __shared__ float sh_gmax;
    if (lane == 0) sm[warp] = wm;
    __syncthreads();
    if (warp == 0) {
        float gm = (lane < 8) ? sm[lane] : -INFINITY;
#pragma unroll
        for (int o = 4; o; o >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, o));
        if (lane == 0) sh_gmax = gm;
    }
    __syncthreads();
    float gm = sh_gmax;
    float contrib =
        (gm > -INFINITY && cm > -INFINITY) ? ((cm == gm) ? cs : (cs * __expf(cm - gm))) : 0.f;
#pragma unroll
    for (int o = 16; o; o >>= 1) contrib += __shfl_xor_sync(0xffffffff, contrib, o);
    if (lane == 0) sm[warp] = contrib;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.f;
#pragma unroll
        for (int o = 4; o; o >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, o);
        if (lane == 0) {
            out_prob_opt[b] = (tot > 0.f && isfinite(tot)) ? fminf(1.0f, 1.0f / tot) : 0.0f;
        }
    }
}

// Note: when tail_len > 0, `out_logits_f32_opt` (if non-null) is written in compact
// `[bs, prefix_cols + tail_len]` layout rather than full `[bs, ld_base]` vocabulary stride.
extern "C" int ty_dspark_fold_step_argmax_ex(const void *base_logits, int base_is_f32,
                                             const void *base_tail_opt, int tail_start,
                                             int tail_len, int ld_tail, const void *latent,
                                             const void *fold_w, const void *fold_b, int *out_tok,
                                             float *out_prob_opt, float *out_logits_f32_opt,
                                             void *scratch_val, void *scratch_idx, int bs,
                                             int prefix_cols, int ld_base, int rank, float softcap,
                                             void *stream) {
    if (bs <= 0 || (prefix_cols <= 0 && tail_len <= 0)) return 0;
    int track_prob = (out_prob_opt != nullptr) ? 1 : 0;
    dim3 grid(DF_FOLD_CH, (bs + DF_FOLD_MAX_B - 1) / DF_FOLD_MAX_B);
    k_dspark_fold_part<<<grid, 256, 0, (cudaStream_t)stream>>>(
        base_logits, base_is_f32, base_tail_opt, tail_start, tail_len, ld_tail,
        (const bf16 *)latent, (const bf16 *)fold_w, (const bf16 *)fold_b, track_prob,
        out_logits_f32_opt, (float *)scratch_val, (int *)scratch_idx, bs, prefix_cols, ld_base,
        rank, softcap);
    TY_CHECK(cudaGetLastError());
    k_dspark_fold_final<<<bs, 256, 0, (cudaStream_t)stream>>>(
        (const float *)scratch_val, (const int *)scratch_idx, out_tok, out_prob_opt);
    TY_CHECK(cudaGetLastError());
    return 0;
}
