// NemoChonk sparse attention helpers: indexer prep, cache row writes and the
// exact decode scorer / selector. Tensor-core prefill and attention live in
// tenyak_nemochonk_sparse_mma.cu.
#include "tenyak_api.h"
#include "ty_common.cuh"
#include "tenyak_nemochonk.cuh"
#include <math_constants.h>

namespace {
constexpr int IdxHeads = 4;
constexpr int IdxD = 128;
constexpr int KVD = 256;
constexpr int KVRowFp8 = 528;
constexpr int KVRowBf16 = 512;
constexpr int IndexRow = 132;
constexpr float WeightScale = 0.044194173824159216f; // 128^-0.5 * 4^-0.5

__device__ __forceinline__ float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint32_t pow2_scale_bits(float amax) {
    const uint32_t bits = __float_as_uint(amax * (1.f / 448.f));
    return (bits + 0x7fffffu) & 0x7f800000u;
}

__device__ __forceinline__ float inv_scale_of(uint32_t sb) {
    return sb == 0u ? 0.f : __uint_as_float((254u << 23) - sb);
}

__device__ __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) {
    const float cl = fminf(fmaxf(a, -448.f), 448.f);
    const float cm = fminf(fmaxf(b, -448.f), 448.f);
    const float cn = fminf(fmaxf(c, -448.f), 448.f);
    const float co = fminf(fmaxf(d, -448.f), 448.f);
    return (uint32_t)nemo::e4m3x2(cl, cm) | ((uint32_t)nemo::e4m3x2(cn, co) << 16);
}

__device__ __forceinline__ void fp8x4_to_f32(uint32_t raw, float &a, float &b, float &c, float &d) {
    const float2 lo = nemo::fp8x2_to_f32((uint16_t)(raw & 0xffffu));
    const float2 hi = nemo::fp8x2_to_f32((uint16_t)(raw >> 16));
    a = lo.x; b = lo.y; c = hi.x; d = hi.y;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void k_nemo_layer_norm(const bf16 *__restrict__ x, const bf16 *__restrict__ w,
                                  const bf16 *__restrict__ b, bf16 *__restrict__ out,
                                  int width, float eps) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const bf16 *xr = x + (size_t)r * width;
    __shared__ float red[8];
    float sum = 0.f;
    for (int i = tid; i < width; i += blockDim.x) sum += ty_to_f(xr[i]);
    sum = warp_sum(sum);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    float total = 0.f;
    for (int k = 0; k < (blockDim.x >> 5); ++k) total += red[k];
    const float mean = total / (float)width;
    float var = 0.f;
    for (int i = tid; i < width; i += blockDim.x) {
        const float d = ty_to_f(xr[i]) - mean;
        var = fmaf(d, d, var);
    }
    var = warp_sum(var);
    __syncthreads();
    if (lane == 0) red[warp] = var;
    __syncthreads();
    total = 0.f;
    for (int k = 0; k < (blockDim.x >> 5); ++k) total += red[k];
    const float inv = rsqrtf(total / (float)width + eps);
    bf16 *orow = out + (size_t)r * width;
    for (int i = tid; i < width; i += blockDim.x) {
        const float y = (ty_to_f(xr[i]) - mean) * inv * ty_to_f(w[i]) + ty_to_f(b[i]);
        orow[i] = __float2bfloat16_rn(y);
    }
}


// BF16 linear with Kahan-compensated fp32 accumulation: the indexer [wk;
// weights_proj] projection feeds a bf16 LayerNorm and FP8 rounding, where a
// one-ulp GEMM-order difference can flip a boundary code. The Kahan sum lands
// on the same side as the fp64 reference.
__global__ __launch_bounds__(256) void k_nemo_bf16_linear_kahan(
    const bf16 *__restrict__ x, const bf16 *__restrict__ w, bf16 *__restrict__ out, int M, int N,
    int K) {
    constexpr int BK = 64;
    constexpr int MR = 8;
    __shared__ bf16 sx[MR][BK];
    __shared__ bf16 sw[136][BK];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.x * MR;
    const int nr = min(MR, M - m0);
    float sum[MR], comp[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) {
        sum[r] = 0.f;
        comp[r] = 0.f;
    }
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int e = tid; e < MR * BK; e += blockDim.x) {
            const int r = e / BK, c = e % BK;
            sx[r][c] = r < nr ? x[(size_t)(m0 + r) * K + k0 + c] : ty_to_b(0.f);
        }
        for (int e = tid; e < N * BK; e += blockDim.x) {
            const int n = e / BK, c = e % BK;
            sw[n][c] = w[(size_t)n * K + k0 + c];
        }
        __syncthreads();
        if (tid < N) {
            const bf16 *wr = &sw[tid][0];
#pragma unroll
            for (int c = 0; c < BK; ++c) {
                const float wv = ty_to_f(wr[c]);
#pragma unroll
                for (int r = 0; r < MR; ++r) {
                    if (r < nr) {
                        const float prod = ty_to_f(sx[r][c]) * wv;
                        const float y = prod - comp[r];
                        const float t = sum[r] + y;
                        comp[r] = (t - sum[r]) - y;
                        sum[r] = t;
                    }
                }
            }
        }
        __syncthreads();
    }
    if (tid < N) {
        for (int r = 0; r < nr; ++r)
            out[(size_t)(m0 + r) * N + tid] = __float2bfloat16_rn(sum[r]);
    }
}
// One block per row: four warps quantise q per (row, head) and one warp does
// the k LayerNorm -> bf16 -> FP8 row.
__global__ __launch_bounds__(160) void k_nemo_indexer_prep(
    const bf16 *__restrict__ q_lin, const bf16 *__restrict__ kw_lin,
    const bf16 *__restrict__ k_norm_w, const bf16 *__restrict__ k_norm_b,
    uint8_t *__restrict__ q_fp8, float *__restrict__ q_scale, float *__restrict__ scaled_w,
    uint8_t *__restrict__ index_rows) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const bf16 *kw = kw_lin + (size_t)r * 132;
    if (warp < IdxHeads) {
        const bf16 *qr = q_lin + (size_t)r * (IdxHeads * IdxD) + warp * IdxD;
        const uint2 raw = *reinterpret_cast<const uint2 *>(qr + lane * 4);
        const __nv_bfloat162 *p = reinterpret_cast<const __nv_bfloat162 *>(&raw);
        float v[4];
        const float2 a = __bfloat1622float2(p[0]);
        const float2 b = __bfloat1622float2(p[1]);
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(v[i]));
        amax = warp_max(amax);
        const uint32_t sb = pow2_scale_bits(amax);
        const float scale = __uint_as_float(sb);
        const float inv = inv_scale_of(sb);
        const uint32_t out = e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
        uint8_t *dst = q_fp8 + (size_t)r * (IdxHeads * IdxD) + warp * IdxD + lane * 4;
        *reinterpret_cast<uint32_t *>(dst) = out;
        if (lane == 0) {
            if (q_scale) q_scale[(size_t)r * IdxHeads + warp] = scale;
            const float wraw = ty_to_f(kw[IdxD + warp]);
            scaled_w[(size_t)r * IdxHeads + warp] = wraw * scale * WeightScale;
        }
    } else if (warp == IdxHeads) {
        const uint2 raw = *reinterpret_cast<const uint2 *>(kw + lane * 4);
        const __nv_bfloat162 *p = reinterpret_cast<const __nv_bfloat162 *>(&raw);
        float v[4];
        const float2 a = __bfloat1622float2(p[0]);
        const float2 b = __bfloat1622float2(p[1]);
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) sum += v[i];
        const float mean = warp_sum(sum) * (1.f / (float)IdxD);
        float var = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float d = v[i] - mean;
            var = fmaf(d, d, var);
        }
        const float inv_std = rsqrtf(warp_sum(var) * (1.f / (float)IdxD) + 1e-6f);
        const uint2 nwraw = *reinterpret_cast<const uint2 *>(k_norm_w + lane * 4);
        const uint2 nbraw = *reinterpret_cast<const uint2 *>(k_norm_b + lane * 4);
        const __nv_bfloat162 *nwp = reinterpret_cast<const __nv_bfloat162 *>(&nwraw);
        const __nv_bfloat162 *nbp = reinterpret_cast<const __nv_bfloat162 *>(&nbraw);
        float2 nwf[2] = {__bfloat1622float2(nwp[0]), __bfloat1622float2(nwp[1])};
        float2 nbf[2] = {__bfloat1622float2(nbp[0]), __bfloat1622float2(nbp[1])};
        float nw[4] = {nwf[0].x, nwf[0].y, nwf[1].x, nwf[1].y};
        float nb[4] = {nbf[0].x, nbf[0].y, nbf[1].x, nbf[1].y};
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            y[i] = bf16_round((v[i] - mean) * inv_std * nw[i] + nb[i]);
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(y[i]));
        amax = warp_max(amax);
        const uint32_t sb = pow2_scale_bits(amax);
        const float inv = inv_scale_of(sb);
        const uint32_t out = e4m3x4(y[0] * inv, y[1] * inv, y[2] * inv, y[3] * inv);
        uint8_t *row = index_rows + (size_t)r * IndexRow;
        *reinterpret_cast<uint32_t *>(row + lane * 4) = out;
        if (lane == 0) *reinterpret_cast<float *>(row + IdxD) = __uint_as_float(sb);
    }
}

// One block (128 threads) per row: FP8 KV row uses four warps, one per
// 128-value block; BF16 copies the two banks; the 132-byte indexer row is copied.
__global__ __launch_bounds__(128) void k_nemo_sparse_cache_write(
    const bf16 *__restrict__ k, const bf16 *__restrict__ v, const uint8_t *__restrict__ index_rows,
    uint8_t *__restrict__ kv, uint8_t *__restrict__ k_bank, uint8_t *__restrict__ v_bank,
    uint8_t *__restrict__ indexer, const int *__restrict__ slots,
    const int *__restrict__ positions, int slot0, int pos0, long long kv_slot_bytes,
    long long index_slot_bytes, int fp8_kv) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int slot = slots ? slots[r] : slot0;
    const int pos = positions ? positions[r] : pos0 + r;
    if (fp8_kv) {
        const int lane = tid & 31, warp = tid >> 5;
        const bf16 *src = (warp < 2 ? k : v) + (size_t)r * KVD + (warp & 1) * IdxD;
        const uint2 raw = *reinterpret_cast<const uint2 *>(src + lane * 4);
        const __nv_bfloat162 *p = reinterpret_cast<const __nv_bfloat162 *>(&raw);
        const float2 a = __bfloat1622float2(p[0]);
        const float2 b = __bfloat1622float2(p[1]);
        float val[4] = {a.x, a.y, b.x, b.y};
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(val[i]));
        amax = warp_max(amax);
        const uint32_t sb = pow2_scale_bits(amax);
        const float inv = inv_scale_of(sb);
        const uint32_t out = sb == 0u ? 0u
                                      : e4m3x4(val[0] * inv, val[1] * inv, val[2] * inv, val[3] * inv);
        uint8_t *dst = kv + (size_t)slot * kv_slot_bytes + (size_t)pos * KVRowFp8;
        *reinterpret_cast<uint32_t *>(dst + warp * IdxD + lane * 4) = out;
        if (lane == 0)
            *reinterpret_cast<float *>(dst + 512 + warp * 4) = __uint_as_float(sb);
    } else {
        const bf16 *src_k = k + (size_t)r * KVD;
        const bf16 *src_v = v + (size_t)r * KVD;
        uint8_t *dst_k = k_bank + (size_t)slot * kv_slot_bytes + (size_t)pos * KVRowBf16;
        uint8_t *dst_v = v_bank + (size_t)slot * kv_slot_bytes + (size_t)pos * KVRowBf16;
        *reinterpret_cast<uint32_t *>(dst_k + tid * 4) =
            *reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(src_k) + tid * 4);
        *reinterpret_cast<uint32_t *>(dst_v + tid * 4) =
            *reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(src_v) + tid * 4);
    }
    if (tid < 33) {
        uint8_t *dst = indexer + (size_t)slot * index_slot_bytes + (size_t)pos * IndexRow;
        const uint8_t *src = index_rows + (size_t)r * IndexRow;
        *reinterpret_cast<uint32_t *>(dst + tid * 4) =
            *reinterpret_cast<const uint32_t *>(src + tid * 4);
    }
}

__device__ __forceinline__ unsigned nemo_key(float f) {
    const uint32_t b = __float_as_uint(f);
    if (f == 0.f) return 0x80000000u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ int nemo_block_sum(int v, int *sw, int nwarps, int tid, int lane,
                                              int warp) {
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

__device__ __forceinline__ int nemo_block_max(int v, int *sw, int nwarps, int tid, int lane,
                                              int warp) {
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

__device__ __forceinline__ int nemo_block_scan(int v, int *scan, int tid, int nthreads) {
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

static __device__ __forceinline__ void nemo_bitonic_int(int *a, int n, int tid, int nth) {
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n; i += nth) {
                const int l = i ^ j;
                if (l > i) {
                    const bool dir = ((i & k) == 0);
                    const int ai = a[i], al = a[l];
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

template <typename KeyFn>
__device__ void nemo_radix_kth(KeyFn keyfn, int N, int k_sel, int *hist, int *sw, int *scan,
                               unsigned &v_out, int &above_out) {
    const int tid = threadIdx.x, nth = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, nwarps = nth >> 5;
    unsigned v = 0u, vmask = 0u;
    int above = 0;
    const int per = (N + nth - 1) / nth;
    const int lo = tid * per, hi = min(N, lo + per);
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const int nb = pass == 2 ? 10 : 11;
        const unsigned bm = (1u << nb) - 1u;
        const int bins = 1 << nb;
        for (int b = tid; b < bins; b += nth) hist[b] = 0;
        __syncthreads();
        for (int e = lo; e < hi; ++e) {
            bool valid = false;
            unsigned key = 0u;
            keyfn(e, valid, key);
            if (valid && ((key & vmask) == v)) atomicAdd(&hist[(key >> sh) & bm], 1);
        }
        __syncthreads();
        const int bper = bins / nth;
        int loc = 0;
        for (int i = 0; i < bper; ++i) loc += hist[tid * bper + i];
        const int total = nemo_block_sum(loc, sw, nwarps, tid, lane, warp);
        const int base = nemo_block_scan(loc, scan, tid, nth);
        const int limit = total - (k_sel - above);
        int my_found = -1, my_add = 0;
        int pref = base;
        for (int i = 0; i < bper; ++i) {
            const int b = tid * bper + i;
            const int h = hist[b];
            if (pref <= limit && pref + h > limit) {
                my_found = b;
                my_add = total - pref - h;
            }
            pref += h;
        }
        const int found = nemo_block_max(my_found, sw, nwarps, tid, lane, warp);
        above += nemo_block_sum(my_add, sw, nwarps, tid, lane, warp);
        v |= ((unsigned)found) << sh;
        vmask |= bm << sh;
        __syncthreads();
    }
    v_out = v;
    above_out = above;
}

// Decode scorer: one block owns 128 positions (8 warps x 16-key tiles); each
// warp scores its 16 positions and writes the tile maximum.
__global__ __launch_bounds__(256) void k_nemo_score_decode(
    const uint8_t *__restrict__ q_fp8, const float *__restrict__ scaled_w,
    const uint8_t *__restrict__ index_layer, long long index_slot_bytes,
    const int *__restrict__ slots, const int *__restrict__ positions,
    float *__restrict__ scores, unsigned *__restrict__ tmax, int score_stride, int ntile_max,
    int topk) {
    const int row = blockIdx.y;
    const int vis = positions[row] + 1;
    if (vis <= topk) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int tile = blockIdx.x * 8 + warp;
    const int tile_pos = tile * 16;
    if (tile_pos >= vis) return;
    const uint8_t *qrow = q_fp8 + (size_t)row * (IdxHeads * IdxD);
    float qv[IdxHeads][4];
#pragma unroll
    for (int h = 0; h < IdxHeads; ++h)
        fp8x4_to_f32(*reinterpret_cast<const uint32_t *>(qrow + h * IdxD + lane * 4), qv[h][0],
                     qv[h][1], qv[h][2], qv[h][3]);
    float sw[IdxHeads];
#pragma unroll
    for (int h = 0; h < IdxHeads; ++h) sw[h] = scaled_w[(size_t)row * IdxHeads + h];
    const uint8_t *cache = index_layer +
                           (size_t)slots[row] * (size_t)index_slot_bytes;
    unsigned mx = 0u;
    for (int j = 0; j < 16; ++j) {
        const int pos = tile_pos + j;
        if (pos >= vis) break;
        const uint8_t *rp = cache + (size_t)pos * IndexRow;
        const uint32_t kraw = __ldcs(reinterpret_cast<const uint32_t *>(rp + lane * 4));
        const float ks = __ldcs(reinterpret_cast<const float *>(rp + IdxD));
        float kf[4];
        fp8x4_to_f32(kraw, kf[0], kf[1], kf[2], kf[3]);
#pragma unroll
        for (int i = 0; i < 4; ++i) kf[i] *= ks;
        float dot[IdxHeads];
#pragma unroll
        for (int h = 0; h < IdxHeads; ++h) {
            float d = qv[h][0] * kf[0];
            d = fmaf(qv[h][1], kf[1], d);
            d = fmaf(qv[h][2], kf[2], d);
            d = fmaf(qv[h][3], kf[3], d);
            dot[h] = warp_sum(d);
        }
        if (lane == 0) {
            float score = 0.f;
#pragma unroll
            for (int h = 0; h < IdxHeads; ++h)
                if (dot[h] > 0.f) score += sw[h] * dot[h];
            scores[(size_t)row * score_stride + pos] = score;
            mx = max(mx, nemo_key(score));
        }
    }
    if (lane == 0) tmax[(size_t)row * ntile_max + tile] = mx;
}

// Exact top-k over one row: tile-max threshold prunes the score read, then a
// radix threshold plus an ascending position scan selects with lowest-position
// tie breaks.
__global__ __launch_bounds__(256) void k_nemo_select_rows(
    const float *__restrict__ scores, const unsigned *__restrict__ tmax,
    const int *__restrict__ positions, int *__restrict__ out, int score_stride, int ntile_max,
    int topk, int idx_width, int tile) {
    __shared__ int hist[2048];
    __shared__ int sw[32];
    __shared__ int scan[256];
    __shared__ int surv[4096];
    __shared__ int nsurv_s;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = 256;
    const int vis = positions[row] + 1;
    int *orow = out + (size_t)row * idx_width;
    if (vis <= topk) {
        for (int e = tid; e < idx_width; e += nthreads) orow[e] = e < vis ? e : -1;
        return;
    }
    const float *srow = scores + (size_t)row * score_stride;
    unsigned v = 0u;
    int above = 0;
    int n_tiles = (vis + tile - 1) / tile;
    bool use_tiles = tmax != nullptr && n_tiles > topk;
    int cand_n = vis;
    int surv_n = 0;
    if (use_tiles) {
        const unsigned *trow = tmax + (size_t)row * ntile_max;
        unsigned U;
        int dummy;
        nemo_radix_kth(
            [&](int e, bool &valid, unsigned &key) {
                valid = true;
                key = trow[e];
            },
            n_tiles, topk, hist, sw, scan, U, dummy);
        if (tid == 0) nsurv_s = 0;
        __syncthreads();
        for (int m = tid; m < n_tiles; m += nthreads) {
            if (trow[m] >= U) {
                const int q = atomicAdd(&nsurv_s, 1);
                if (q < 4096) surv[q] = m;
            }
        }
        __syncthreads();
        surv_n = nsurv_s;
        __syncthreads();
        if (surv_n <= 4096) {
            int np = 1;
            while (np < surv_n) np <<= 1;
            for (int i = surv_n + tid; i < np; i += nthreads) surv[i] = 0x7fffffff;
            __syncthreads();
            nemo_bitonic_int(surv, np, tid, nthreads);
            cand_n = surv_n * tile;
        } else {
            use_tiles = false;
        }
    }
    auto key_at = [&](int e, bool &valid, unsigned &key) {
        int pos;
        if (use_tiles) {
            const int t = surv[e / tile];
            pos = t * tile + (e % tile);
        } else {
            pos = e;
        }
        valid = pos < vis;
        key = valid ? nemo_key(srow[pos]) : 0u;
    };
    nemo_radix_kth(key_at, cand_n, topk, hist, sw, scan, v, above);
    const int need = topk - above;
    const int per = (cand_n + nthreads - 1) / nthreads;
    const int lo = tid * per, hi = min(cand_n, lo + per);
    int ties = 0, gt = 0;
    for (int e = lo; e < hi; ++e) {
        bool valid = false;
        unsigned key = 0u;
        key_at(e, valid, key);
        if (!valid) continue;
        if (key > v) ++gt;
        else if (key == v) ++ties;
    }
    const int tie_base = nemo_block_scan(ties, scan, tid, nthreads);
    const int take_ties = max(0, min(ties, need - tie_base));
    const int sel = gt + take_ties;
    const int out_base = nemo_block_scan(sel, scan, tid, nthreads);
    int written = 0;
    int out_at = out_base;
    for (int e = lo; e < hi; ++e) {
        bool valid = false;
        unsigned key = 0u;
        key_at(e, valid, key);
        if (!valid) continue;
        int pos;
        if (use_tiles) pos = surv[e / tile] * tile + (e % tile);
        else pos = e;
        if (key > v) {
            orow[out_at++] = pos;
        } else if (key == v && written < take_ties) {
            orow[out_at++] = pos;
            ++written;
        }
    }
    if (idx_width > topk) {
        __syncthreads();
        for (int e = topk + tid; e < idx_width; e += nthreads) orow[e] = -1;
    }
}

} // namespace

extern "C" int ty_nemo_bf16_linear_kahan(const void *x, const void *w, void *out, int M, int N,
                                         int K, void *stream) {
    if (M <= 0) return 0;
    if (N <= 0 || N > 136 || K <= 0) return -1;
    const int blocks = (M + 7) / 8;
    k_nemo_bf16_linear_kahan<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, (const bf16 *)w, (bf16 *)out, M, N, K);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_layer_norm(const void *x, const void *weight, const void *bias, void *out,
                                  int rows, int width, float eps, void *stream) {
    if (rows <= 0) return 0;
    if (width <= 0) return -1;
    k_nemo_layer_norm<<<rows, 256, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, (const bf16 *)weight, (const bf16 *)bias, (bf16 *)out, width, eps);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_indexer_prep(const void *q_lin, const void *kw_lin, const void *k_norm_w,
                                    const void *k_norm_b, void *q_fp8, void *q_scale,
                                    void *scaled_w, void *index_rows, int rows, void *stream) {
    if (rows <= 0) return 0;
    k_nemo_indexer_prep<<<rows, 160, 0, (cudaStream_t)stream>>>(
        (const bf16 *)q_lin, (const bf16 *)kw_lin, (const bf16 *)k_norm_w,
        (const bf16 *)k_norm_b, (uint8_t *)q_fp8, (float *)q_scale, (float *)scaled_w,
        (uint8_t *)index_rows);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_sparse_cache_write(const void *k, const void *v, const void *index_rows,
                                          void *kv, void *k_bank, void *v_bank, void *indexer,
                                          const int *slots, const int *positions, int rows, int slot0,
                                          int pos0, long long kv_slot_bytes,
                                          long long index_slot_bytes, int fp8_kv, void *stream) {
    if (rows <= 0) return 0;
    k_nemo_sparse_cache_write<<<rows, 128, 0, (cudaStream_t)stream>>>(
        (const bf16 *)k, (const bf16 *)v, (const uint8_t *)index_rows, (uint8_t *)kv,
        (uint8_t *)k_bank, (uint8_t *)v_bank, (uint8_t *)indexer, slots, positions, slot0, pos0,
        kv_slot_bytes, index_slot_bytes, fp8_kv);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_score_decode(const void *q_fp8, const float *scaled_w,
                                    const void *index_layer, long long index_slot_bytes,
                                    const int *slots, const int *positions, float *scores,
                                    int *tmax, int score_stride, int ntile_max, int rows,
                                    int topk, int max_vis, void *stream) {
    if (rows <= 0) return 0;
    const int chunks = (max_vis + 127) / 128;
    if (chunks <= 0) return 0;
    k_nemo_score_decode<<<dim3(chunks, rows), 256, 0, (cudaStream_t)stream>>>(
        (const uint8_t *)q_fp8, scaled_w, (const uint8_t *)index_layer, index_slot_bytes, slots,
        positions, scores, reinterpret_cast<unsigned *>(tmax), score_stride, ntile_max, topk);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_select_rows(const float *scores, const int *tmax,
                                   const int *positions, int *out, int rows, int score_stride,
                                   int ntile_max, int topk, int idx_width, int tile, void *stream) {
    if (rows <= 0) return 0;
    k_nemo_select_rows<<<rows, 256, 0, (cudaStream_t)stream>>>(
        scores, reinterpret_cast<const unsigned *>(tmax), positions, out, score_stride, ntile_max, topk, idx_width, tile);
    return (int)cudaGetLastError();
}
