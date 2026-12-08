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
// NeoX rotary over the full head: pairs (i, i + 64).  The angle is formed in
// fp32 like SGLang's cos/sin cache (inv_freq = theta^(-2i/d) in fp32,
// angle = pos * inv_freq in fp32).
static __device__ __forceinline__ void df_rope_pair(float &a, float &b, int i, int pos,
                                                    float theta) {
    float inv = 1.0f / powf(theta, (float)(2 * i) / (float)DF_HD);
    float ang = (float)pos * inv;
    float c, s;
    sincosf(ang, &s, &c);
    float x1 = a, x2 = b;
    a = x1 * c - x2 * s;
    b = x2 * c + x1 * s;
}

// One warp normalises (plain RMSNorm, weight w) and ropes one 128-wide head in
// place.  Lane l holds dims l, l+32, l+64, l+96: pairs (l, l+64), (l+32, l+96).
static __device__ __forceinline__ void df_head_norm_rope(bf16 *x, const bf16 *w, int pos,
                                                         float theta, float eps, int lane) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = df_f(x[lane + 32 * j]);
    float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    float inv = rsqrtf(ss / (float)DF_HD + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = df_f(df_b(v[j] * inv * df_f(w[lane + 32 * j])));
    df_rope_pair(v[0], v[2], lane, pos, theta);
    df_rope_pair(v[1], v[3], lane + 32, pos, theta);
#pragma unroll
    for (int j = 0; j < 4; ++j) x[lane + 32 * j] = df_b(v[j]);
}

// ------------------------------------------------- q/k norm + rope (block)
// qkv [rows, ld]: q heads at col 0, k heads at col nq*128.  pos = pos0 + row.
__global__ void k_df_qk_norm_rope(bf16 *__restrict__ qkv, int rows, int ld,
                                  const bf16 *__restrict__ qw, const bf16 *__restrict__ kw,
                                  int pos0, float theta, float eps) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int r = blockIdx.x;
    int hh = blockIdx.y * (blockDim.x / 32) + warp;  // 0..17
    if (r >= rows || hh >= DF_NQ + DF_NKV) return;
    bf16 *x = qkv + (size_t)r * ld + (size_t)hh * DF_HD;
    df_head_norm_rope(x, hh < DF_NQ ? qw : kw, pos0 + r, theta, eps, lane);
}

extern "C" int ty_df_qk_norm_rope(void *qkv, int rows, int ld, const void *qw, const void *kw,
                                  int pos0, float theta, float eps, void *stream) {
    dim3 grid(rows, (DF_NQ + DF_NKV + 5) / 6);
    k_df_qk_norm_rope<<<grid, 192, 0, (cudaStream_t)stream>>>((bf16 *)qkv, rows, ld,
                                                              (const bf16 *)qw, (const bf16 *)kw,
                                                              pos0, theta, eps);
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
__global__ void __launch_bounds__(256) k_df_attn_part(
    const bf16 *__restrict__ qkv, int ld, const bf16 *__restrict__ cache_l,  // [ring][KVROW]
    int ring, int a, int rows, int window, int nsplit, float scale, float *__restrict__ part_ml,
    float *__restrict__ part_acc) {
    __shared__ bf16 Ks[DF_ATT_TILE][DF_KPAD];
    __shared__ bf16 Vs[DF_ATT_TILE][DF_HD];
    int kvh = blockIdx.x, i = blockIdx.y, sp = blockIdx.z;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int qh = kvh * (DF_NQ / DF_NKV) + warp;
    int lo = a + i - window + 1;
    if (lo < 0) lo = 0;
    int nctx = a - lo;          // ctx keys
    int nkey = nctx + i + 1;    // + block keys 0..i
    int per = (nkey + nsplit - 1) / nsplit;
    int k0 = sp * per, k1 = min(nkey, k0 + per);
    // lane-per-key QK needs the whole (pre-scaled) q of the warp's head
    const bf16 *q = qkv + (size_t)i * ld + (size_t)qh * DF_HD;
    __shared__ float Qs[8][DF_HD];
#pragma unroll
    for (int j = 0; j < 4; ++j) Qs[warp][lane + 32 * j] = df_f(q[lane + 32 * j]) * scale;
    float m = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    __syncwarp();
    for (int t0 = k0; t0 < k1; t0 += DF_ATT_TILE) {
        __syncthreads();
        // cooperative tile load: 32 keys x (128 k + 128 v) bf16
        for (int e = threadIdx.x; e < DF_ATT_TILE * (DF_HD / 2); e += blockDim.x) {
            int kk = e / (DF_HD / 2), d2 = e % (DF_HD / 2);
            int key = t0 + kk;
            __nv_bfloat162 kvk = __floats2bfloat162_rn(0.f, 0.f), kvv = kvk;
            if (key < k1) {
                const bf16 *row;
                if (key < nctx) {
                    row = cache_l + (size_t)((lo + key) % ring) * DF_KVROW;
                    kvk = ((const __nv_bfloat162 *)(row + kvh * DF_HD))[d2];
                    kvv = ((const __nv_bfloat162 *)(row + DF_NKV * DF_HD + kvh * DF_HD))[d2];
                } else {
                    row = qkv + (size_t)(key - nctx) * ld;
                    kvk = ((const __nv_bfloat162 *)(row + DF_NQ * DF_HD + kvh * DF_HD))[d2];
                    kvv = ((const __nv_bfloat162 *)(row + (DF_NQ + DF_NKV) * DF_HD + kvh * DF_HD))[d2];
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
            for (int c = 0; c < DF_HD; c += 2) {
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
        for (int j = 0; j < 4; ++j) acc[j] *= corr;
        int nk = min(DF_ATT_TILE, k1 - t0);
        for (int kk = 0; kk < nk; ++kk) {
            float pk = __shfl_sync(0xffffffff, p, kk);
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] += pk * df_f(Vs[kk][lane + 32 * j]);
        }
        m = nm;
    }
    size_t pi = (((size_t)i * DF_NQ + qh) * nsplit + sp);
    if (lane == 0) {
        part_ml[pi * 2] = m;
        part_ml[pi * 2 + 1] = l;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) part_acc[pi * DF_HD + lane + 32 * j] = acc[j];
}

// out[i, qh*128 + d] = sum_s acc_s * exp(m_s - M) / sum_s l_s * exp(m_s - M)
__global__ void k_df_attn_combine(const float *__restrict__ part_ml,
                                  const float *__restrict__ part_acc, int nsplit,
                                  bf16 *__restrict__ out) {
    int i = blockIdx.x, qh = blockIdx.y, d = threadIdx.x;
    size_t base = ((size_t)i * DF_NQ + qh) * nsplit;
    float M = -INFINITY;
    for (int s = 0; s < nsplit; ++s) M = fmaxf(M, part_ml[(base + s) * 2]);
    float L = 0.f, A = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        float ms = part_ml[(base + s) * 2];
        if (ms == -INFINITY) continue;
        float w = __expf(ms - M);
        L += part_ml[(base + s) * 2 + 1] * w;
        A += part_acc[(base + s) * DF_HD + d] * w;
    }
    out[(size_t)i * DF_NQ * DF_HD + qh * DF_HD + d] = df_b(A / L);
}

extern "C" int ty_df_attn(const void *qkv, int ld, const void *cache_l, int ring, int a, int rows,
                          int window, int nsplit, void *scratch_ml, void *scratch_acc, void *out,
                          void *stream) {
    float scale = 1.0f / sqrtf((float)DF_HD);
    dim3 g1(DF_NKV, rows, nsplit);
    k_df_attn_part<<<g1, 256, 0, (cudaStream_t)stream>>>(
        (const bf16 *)qkv, ld, (const bf16 *)cache_l, ring, a, rows, window, nsplit, scale,
        (float *)scratch_ml, (float *)scratch_acc);
    TY_CHECK(cudaGetLastError());
    dim3 g2(rows, DF_NQ);
    k_df_attn_combine<<<g2, DF_HD, 0, (cudaStream_t)stream>>>(
        (const float *)scratch_ml, (const float *)scratch_acc, nsplit, (bf16 *)out);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ------------------------------------------------------------------- top-k
#define DF_TOPK 16
#define DF_TK_CH 32
// Per (row, chunk): each thread keeps a sorted local top-16, then 16 rounds of
// block argmax pick the chunk's top-16.  Ties go to the lower column.
static __device__ __forceinline__ bool df_better(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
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
