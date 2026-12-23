// NemoChonk sparse attention helpers: indexer prep, cache row writes and the
// exact decode scorer / selector. Tensor-core prefill and attention live in
// tenyak_nemochonk_sparse_mma.cu.
#include "tenyak_api.h"
#include "ty_common.cuh"
#include "tenyak_nemochonk.cuh"
#include "tenyak_qsa_common.cuh"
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

__device__ __forceinline__ float reduce_v4u4_lane(float lane_sum, int lane) {
    const int v = lane & 3;
    const float u0 = __shfl_sync(0xffffffffu, lane_sum, v);
    const float u1 = __shfl_sync(0xffffffffu, lane_sum, v + 4);
    const float u2 = __shfl_sync(0xffffffffu, lane_sum, v + 8);
    const float u3 = __shfl_sync(0xffffffffu, lane_sum, v + 12);
    const float su = __fadd_rn(__fadd_rn(__fadd_rn(u0, u1), u2), u3);
    const float t0 = __shfl_sync(0xffffffffu, su, 0);
    const float t1 = __shfl_sync(0xffffffffu, su, 1);
    const float t2 = __shfl_sync(0xffffffffu, su, 2);
    const float t3 = __shfl_sync(0xffffffffu, su, 3);
    return __fadd_rn(__fadd_rn(__fadd_rn(t0, t1), t2), t3);
}

// One warp per row, 16 lane accumulators matching PyTorch CPU's vectorised
// reduction order so the q_input LayerNorm rounds to the same bf16 values.
__device__ __forceinline__ float multi_sum_v4i4(const bf16 *row, int width, int lane, float mean,
                                                bool squared) {
    const int size_ilp = width / 16;
    const int ceil_log = size_ilp > 1 ? 32 - __clz(size_ilp - 1) : 0;
    const int level_power = max(4, ceil_log / 4);
    const int level_step = 1 << level_power;
    const int level_mask = level_step - 1;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    auto load = [&](int i) {
        float v = ty_to_f(row[16 * i + lane]);
        if (squared) {
            v = __fsub_rn(v, mean);
            v = __fmul_rn(v, v);
        }
        return v;
    };
    int i = 0;
    while (i + level_step <= size_ilp) {
        for (int j = 0; j < level_step; ++j)
            acc[0] = __fadd_rn(acc[0], load(i + j));
        i += level_step;
        for (int lev = 1; lev < 4; ++lev) {
            acc[lev] = __fadd_rn(acc[lev], acc[lev - 1]);
            acc[lev - 1] = 0.f;
            const int mask = level_mask << (lev * level_power);
            if ((i & mask) != 0) break;
        }
    }
    for (; i < size_ilp; ++i) acc[0] = __fadd_rn(acc[0], load(i));
    for (int lev = 1; lev < 4; ++lev) acc[0] = __fadd_rn(acc[0], acc[lev]);
    return acc[0];
}

// One warp per row, 16 lane accumulators matching PyTorch CPU's vectorised
// reduction cascade so the q_input LayerNorm rounds to the same bf16 values.
__global__ void k_nemo_layer_norm(const bf16 *__restrict__ x, const bf16 *__restrict__ w,
                                  const bf16 *__restrict__ b, bf16 *__restrict__ out,
                                  int rows, int width, float eps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;
    const bf16 *xr = x + (size_t)r * width;
    float sum = 0.f;
    if (lane < 16) sum = multi_sum_v4i4(xr, width, lane, 0.f, false);
    const float total = reduce_v4u4_lane(sum, lane);
    const float mean = __fdiv_rn(total, (float)width);
    float var = 0.f;
    if (lane < 16) var = multi_sum_v4i4(xr, width, lane, mean, true);
    const float vsum = reduce_v4u4_lane(var, lane);
    const float inv = __fdiv_rn(1.f, sqrtf(__fadd_rn(__fdiv_rn(vsum, (float)width), eps)));
    if (lane < 16) {
        bf16 *orow = out + (size_t)r * width;
        for (int base = 0; base < width; base += 16) {
            const int i = base + lane;
            const float d = __fsub_rn(ty_to_f(xr[i]), mean);
            const float y = __fadd_rn(__fmul_rn(__fmul_rn(d, inv), ty_to_f(w[i])), ty_to_f(b[i]));
            orow[i] = __float2bfloat16_rn(y);
        }
    }
}

__device__ __forceinline__ float e8m0_val(uint8_t e) {
    if (e == 0) return ldexpf(1.f, -127);
    return __uint_as_float((uint32_t)e << 23);
}

// The indexer query projection preserves ascending-K accumulation so BF16
// rounding keeps the FP8 query codes and the selection cutoff stable.
template <int MR, int NC, int Threads, int BK>
__global__ __launch_bounds__(Threads) void k_nemo_fp8_linear_serial(
    const uint8_t *__restrict__ xq, const uint8_t *__restrict__ xs,
    const uint8_t *__restrict__ wq, const uint8_t *__restrict__ ws,
    bf16 *__restrict__ out, int M, int N, int K) {
    constexpr int VChunks = BK / 16;
    constexpr int SChunks = BK / 32;
    static_assert(MR == 1 || BK == 64);
    // Pad each decode weight row by 16 bytes so the compute threads read
    // distinct shared-memory banks across NC; prefill uses the compact layout.
    constexpr int SWQ = BK + (MR == 1 ? 16 : 0);
    constexpr int SWS = SChunks + (MR == 1 ? 1 : 0);
    __shared__ __align__(16) uint8_t swq[NC][SWQ];
    __shared__ uint8_t sws[NC][SWS];
    __shared__ float sx[MR][BK];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.x * MR;
    const int n0 = blockIdx.y * NC;
    const int nr = min(MR, M - m0);
    const int nc = min(NC, N - n0);
    const int K32 = K >> 5;
    float sum[MR] = {};
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int ks0 = k0 >> 5;
        for (int idx = tid; idx < nc * VChunks; idx += Threads) {
            const int n = idx / VChunks, ch = idx % VChunks;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (k0 + ch * 16 < K)
                v = *reinterpret_cast<const uint4 *>(
                    wq + (size_t)(n0 + n) * K + k0 + ch * 16);
            *reinterpret_cast<uint4 *>(&swq[n][ch * 16]) = v;
        }
        for (int idx = tid; idx < nc * SChunks; idx += Threads) {
            const int n = idx / SChunks, b = idx % SChunks;
            sws[n][b] = ks0 + b < K32 ? ws[(size_t)(n0 + n) * K32 + ks0 + b] : 0;
        }
        for (int task = tid; task < MR * SChunks; task += Threads) {
            const int r = task / SChunks, b = task % SChunks;
            const int c0 = b * 32;
            if (r < nr && k0 + c0 < K) {
                const float sc = e8m0_val(xs[(size_t)(m0 + r) * K32 + ks0 + b]);
                const uint8_t *src = xq + (size_t)(m0 + r) * K + k0 + c0;
                const uint4 raw0 = *reinterpret_cast<const uint4 *>(src);
                const uint4 raw1 = *reinterpret_cast<const uint4 *>(src + 16);
                const uint16_t *p0 = reinterpret_cast<const uint16_t *>(&raw0);
                const uint16_t *p1 = reinterpret_cast<const uint16_t *>(&raw1);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 f = nemo::fp8x2_to_f32(p0[i]);
                    sx[r][c0 + 2 * i] = f.x * sc;
                    sx[r][c0 + 2 * i + 1] = f.y * sc;
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 f = nemo::fp8x2_to_f32(p1[i]);
                    sx[r][c0 + 16 + 2 * i] = f.x * sc;
                    sx[r][c0 + 16 + 2 * i + 1] = f.y * sc;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 32; ++i) sx[r][c0 + i] = 0.f;
            }
        }
        __syncthreads();
        if (tid < nc) {
            if constexpr (MR == 1) {
#pragma unroll 1
                for (int b = 0; b < SChunks; ++b) {
                    const float ws_ = e8m0_val(sws[tid][b]);
#pragma unroll
                    for (int c = 0; c < 32; c += 2) {
                        const int j = b * 32 + c;
                        const uint16_t raw =
                            *reinterpret_cast<const uint16_t *>(&swq[tid][j]);
                        const float2 fw = nemo::fp8x2_to_f32(raw);
                        const float w0 = fw.x * ws_, w1 = fw.y * ws_;
                        sum[0] = fmaf(sx[0][j], w0, sum[0]);
                        sum[0] = fmaf(sx[0][j + 1], w1, sum[0]);
                    }
                }
            } else {
                const float ws0 = e8m0_val(sws[tid][0]);
                const float ws1 = e8m0_val(sws[tid][1]);
#pragma unroll
                for (int c = 0; c < BK; c += 2) {
                    const float ws = c < 32 ? ws0 : ws1;
                    const uint16_t raw =
                        *reinterpret_cast<const uint16_t *>(&swq[tid][c]);
                    const float2 fw = nemo::fp8x2_to_f32(raw);
                    const float w0 = fw.x * ws, w1 = fw.y * ws;
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        if (r < nr) {
                            sum[r] = fmaf(sx[r][c], w0, sum[r]);
                            sum[r] = fmaf(sx[r][c + 1], w1, sum[r]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (tid < nc) {
        const int n = n0 + tid;
#pragma unroll
        for (int r = 0; r < MR; ++r)
            if (r < nr)
                out[(size_t)(m0 + r) * N + n] = __float2bfloat16_rn(sum[r]);
    }
}

// The indexer [wk; weights_proj] projection preserves ascending-K FMA order.
// Prefill shares each weight tile across 16 rows.
template <int MR, int NC, int Threads, int BK>
__global__ __launch_bounds__(Threads) void k_nemo_bf16_linear_serial(
    const bf16 *__restrict__ x, const bf16 *__restrict__ w, bf16 *__restrict__ out,
    int M, int N, int K) {
    // Stride 68 bf16 (136 B) keeps sw[tid][c] at two banks per row and 8-byte
    // aligned for vector stores; no 32-way bank conflict.
    constexpr int SW = BK + 4;
    __shared__ __align__(16) bf16 sx[MR][BK];
    __shared__ __align__(16) bf16 sw[NC][SW];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.x * MR, n0 = blockIdx.y * NC;
    const int nr = min(MR, M - m0), nc = min(NC, N - n0);
    float sum[MR] = {};
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int nk = min(BK, K - k0);
        if (nk == BK) {
            for (int idx = tid; idx < MR * (BK / 8); idx += Threads) {
                const int r = idx / (BK / 8), ch = idx % (BK / 8);
                const uint4 v = r < nr
                    ? *reinterpret_cast<const uint4 *>(x + (size_t)(m0 + r) * K + k0 + ch * 8)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4 *>(&sx[r][ch * 8]) = v;
            }
            for (int idx = tid; idx < nc * (BK / 8); idx += Threads) {
                const int n = idx / (BK / 8), ch = idx % (BK / 8);
                const uint4 v = *reinterpret_cast<const uint4 *>(
                    w + (size_t)(n0 + n) * K + k0 + ch * 8);
                uint2 *dst = reinterpret_cast<uint2 *>(&sw[n][ch * 8]);
                dst[0] = make_uint2(v.x, v.y);
                dst[1] = make_uint2(v.z, v.w);
            }
        } else {
            for (int e = tid; e < MR * BK; e += Threads) {
                const int r = e / BK, c = e % BK;
                sx[r][c] = r < nr && c < nk ? x[(size_t)(m0 + r) * K + k0 + c] : ty_to_b(0.f);
            }
            for (int e = tid; e < nc * BK; e += Threads) {
                const int n = e / BK, c = e % BK;
                sw[n][c] = c < nk ? w[(size_t)(n0 + n) * K + k0 + c] : ty_to_b(0.f);
            }
        }
        __syncthreads();
        if (tid < nc) {
            constexpr int Unroll = BK <= 64 ? BK : 8;
#pragma unroll Unroll
            for (int c = 0; c < BK; ++c) {
                const float wv = ty_to_f(sw[tid][c]);
#pragma unroll
                for (int r = 0; r < MR; ++r)
                    sum[r] = fmaf(ty_to_f(sx[r][c]), wv, sum[r]);
            }
        }
        __syncthreads();
    }
    if (tid < nc) {
        for (int r = 0; r < nr; ++r)
            out[(size_t)(m0 + r) * N + n0 + tid] = ty_to_b(sum[r]);
    }
}

// The k LayerNorm -> bf16 -> FP8 indexer row, done by one warp.
__device__ __forceinline__ void indexer_key_row(const bf16 *__restrict__ kw,
                                                const bf16 *__restrict__ k_norm_w,
                                                const bf16 *__restrict__ k_norm_b,
                                                uint8_t *__restrict__ row, int lane) {
    float vals[8];
    if (lane < 16) {
        for (int i = 0; i < 8; ++i) vals[i] = ty_to_f(kw[i * 16 + lane]);
    } else {
        for (int i = 0; i < 8; ++i) vals[i] = 0.f;
    }
    float sum = 0.f;
    if (lane < 16)
        for (int i = 0; i < 8; ++i) sum = __fadd_rn(sum, vals[i]);
    const float total = reduce_v4u4_lane(sum, lane);
    const float mean = __fdiv_rn(total, (float)IdxD);
    float var = 0.f;
    if (lane < 16) {
        for (int i = 0; i < 8; ++i) {
            const float d = __fsub_rn(vals[i], mean);
            var = __fadd_rn(var, __fmul_rn(d, d));
        }
    }
    const float vsum = reduce_v4u4_lane(var, lane);
    const float inv = __fdiv_rn(1.f, sqrtf(__fadd_rn(__fdiv_rn(vsum, (float)IdxD), 1e-6f)));
    float y[8];
    float amax = 0.f;
    if (lane < 16) {
        for (int i = 0; i < 8; ++i) {
            const int idx = i * 16 + lane;
            const float d = __fsub_rn(vals[i], mean);
            const float n = __fmul_rn(__fmul_rn(d, inv), ty_to_f(k_norm_w[idx]));
            y[i] = bf16_round(__fadd_rn(n, ty_to_f(k_norm_b[idx])));
            amax = fmaxf(amax, fabsf(y[i]));
        }
    }
    amax = warp_max(amax);
    const uint32_t sb = pow2_scale_bits(amax);
    const float invs = inv_scale_of(sb);
    if (lane < 16) {
        for (int i = 0; i < 8; ++i) {
            const int idx = i * 16 + lane;
            const float qv = fminf(fmaxf(y[i] * invs, -448.f), 448.f);
            row[idx] = (uint8_t)__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
        }
        if (lane == 0) *reinterpret_cast<float *>(row + IdxD) = __uint_as_float(sb);
    }
}

// One block per row: four warps quantise q per (row, head) and one warp does
// the k LayerNorm -> bf16 -> FP8 row.
__global__ __launch_bounds__(160) void k_nemo_indexer_prep(
    const bf16 *__restrict__ q_lin, const bf16 *__restrict__ kw_lin,
    const bf16 *__restrict__ k_norm_w, const bf16 *__restrict__ k_norm_b,
    uint8_t *__restrict__ q_fp8, float *__restrict__ scaled_w,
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
            const float wraw = ty_to_f(kw[IdxD + warp]);
            scaled_w[(size_t)r * IdxHeads + warp] = wraw * scale * WeightScale;
        }
    } else if (warp == IdxHeads) {
        indexer_key_row(kw, k_norm_w, k_norm_b, index_rows + (size_t)r * IndexRow, lane);
    }
}

// Fill-only: the k row of indexer_prep, for rows whose query never runs.
__global__ __launch_bounds__(32) void k_nemo_indexer_prep_k(
    const bf16 *__restrict__ kw_lin, const bf16 *__restrict__ k_norm_w,
    const bf16 *__restrict__ k_norm_b, uint8_t *__restrict__ index_rows) {
    const size_t r = blockIdx.x;
    indexer_key_row(kw_lin + r * 132, k_norm_w, k_norm_b, index_rows + r * IndexRow, threadIdx.x);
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

__device__ __forceinline__ int nemo_block_scan_fast(int v, int *sw, int tid, int nth, int &total) {
    const int lane = tid & 31, warp = tid >> 5;
    const int nw = nth >> 5;
    int x = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += y;
    }
    if (lane == 31) sw[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int t = (lane < nw) ? sw[lane] : 0;
        const int u = t;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, off);
            if (lane >= off) t += y;
        }
        if (lane < nw) sw[lane] = t - u;
        if (lane == nw - 1) sw[nw] = t;
    }
    __syncthreads();
    total = sw[nw];
    const int base = sw[warp];
    const int result = base + x - v;
    __syncthreads();
    return result;
}

constexpr int DecTilePos = 256;

__host__ __device__ __forceinline__ size_t score_decode_smem() {
    return (size_t)DecTilePos * IndexRow;
}

__global__ __launch_bounds__(256) void k_nemo_score_decode(
    const uint8_t *__restrict__ q_fp8, const float *__restrict__ scaled_w,
    const uint8_t *__restrict__ index_layer, long long index_slot_bytes,
    const int *__restrict__ slots, const int *__restrict__ positions,
    const int *__restrict__ tree_masks, int tree_base,
    float *__restrict__ scores, unsigned *__restrict__ tmax, int score_stride, int ntile_max,
    int rows, int topk) {
    const int my_row = blockIdx.y;
    if (my_row >= rows) return;
    const int my_vis = positions[my_row] + 1;
    if (my_vis <= topk) return;

    // Group up to 4 query rows sharing the same slot so one CTA loads each
    // 256-row IndexRow tile from DRAM once instead of up to 4 times.
    const int my_slot = slots[my_row];
    int prior = 0;
    for (int r = 0; r < my_row; ++r) {
        if (slots[r] == my_slot && (positions[r] + 1) > topk) ++prior;
    }
    if ((prior & 3) != 0) return;

    int g_rows[4];
    int g_vis[4];
    int g_tmask[4];
    int g_cnt = 1;
    g_rows[0] = my_row;
    g_vis[0] = my_vis;
    const bool tree_on = tree_masks != nullptr;
    g_tmask[0] = tree_on ? tree_masks[my_row] : 0;
    int max_vis = my_vis;
    for (int r = my_row + 1; r < rows && g_cnt < 4; ++r) {
        if (slots[r] == my_slot) {
            const int rv = positions[r] + 1;
            if (rv > topk) {
                g_rows[g_cnt] = r;
                g_vis[g_cnt] = rv;
                g_tmask[g_cnt] = tree_on ? tree_masks[r] : 0;
                if (rv > max_vis) max_vis = rv;
                ++g_cnt;
            }
        }
    }

    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int grp = lane >> 3, loc = lane & 7;
    const int pos0 = blockIdx.x * DecTilePos;
    if (pos0 >= max_vis) return;

    extern __shared__ __align__(16) unsigned char smem[];
    __align__(16) __shared__ uint8_t s_q[4][IdxHeads * IdxD];
    __shared__ float s_sw[4][IdxHeads];

    const uint8_t *slotbase = index_layer + (size_t)my_slot * (size_t)index_slot_bytes;
    const uint8_t *src = slotbase + (size_t)pos0 * IndexRow;
    const int npos = min(DecTilePos, max_vis - pos0);
    const int nbytes = npos * IndexRow;
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
        const int nvec = nbytes >> 4;
        const uint4 *s4 = reinterpret_cast<const uint4 *>(src);
        uint4 *d4 = reinterpret_cast<uint4 *>(smem);
        for (int c = tid; c < nvec; c += 256) d4[c] = __ldcs(s4 + c);
        const int done = nvec << 4;
        const int nw = (nbytes - done) >> 2;
        for (int w = tid; w < nw; w += 256)
            *reinterpret_cast<uint32_t *>(smem + done + w * 4) =
                __ldcs(reinterpret_cast<const uint32_t *>(src + done + w * 4));
    } else {
        const int nw = nbytes >> 2;
        for (int w = tid; w < nw; w += 256)
            *reinterpret_cast<uint32_t *>(smem + w * 4) =
                __ldcs(reinterpret_cast<const uint32_t *>(src + w * 4));
    }

    for (int m = 0; m < g_cnt; ++m) {
        const uint8_t *qrow = q_fp8 + (size_t)g_rows[m] * (IdxHeads * IdxD);
        if (tid < (IdxHeads * IdxD) / 4) {
            *reinterpret_cast<uint32_t *>(&s_q[m][tid * 4]) =
                *reinterpret_cast<const uint32_t *>(qrow + tid * 4);
        }
        if (tid < IdxHeads) {
            s_sw[m][tid] = scaled_w[(size_t)g_rows[m] * IdxHeads + tid];
        }
    }
    __syncthreads();

    const int base_local = warp * 32 + grp * 8;
    unsigned gmx[4] = {0u, 0u, 0u, 0u};
    for (int it = 0; it < 8; ++it) {
        const int pos = pos0 + base_local + it;
        const bool any_vis = pos < max_vis;
        const uint8_t *rp = smem + (base_local + it) * IndexRow;
        float kf[16];
        float ks = 0.f;
        if (any_vis && loc == 0) ks = *reinterpret_cast<const float *>(rp + IdxD);
        ks = __shfl_sync(0xffffffffu, ks, grp * 8);
        if (any_vis) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t raw =
                    *reinterpret_cast<const uint32_t *>(rp + loc * 4 + j * 32);
                fp8x4_to_f32(raw, kf[j * 4], kf[j * 4 + 1], kf[j * 4 + 2], kf[j * 4 + 3]);
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) kf[i] *= ks;
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) kf[i] = 0.f;
        }
        for (int m = 0; m < g_cnt; ++m) {
            const int vis = g_vis[m];
            const bool in_vis = pos < vis;
            const bool allowed = !tree_on || pos < tree_base ||
                                 ((pos - tree_base) < 16 &&
                                  ((g_tmask[m] >> (pos - tree_base)) & 1));
            const bool active = in_vis && allowed;
            float dot[IdxHeads];
#pragma unroll
            for (int h = 0; h < IdxHeads; ++h) {
                float d = 0.f;
                if (active) {
                    float qv[16];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t raw = *reinterpret_cast<const uint32_t *>(
                            &s_q[m][h * IdxD + loc * 4 + j * 32]);
                        fp8x4_to_f32(raw, qv[j * 4], qv[j * 4 + 1], qv[j * 4 + 2], qv[j * 4 + 3]);
                    }
#pragma unroll
                    for (int i = 0; i < 16; ++i) d = fmaf(qv[i], kf[i], d);
                }
                d += __shfl_xor_sync(0xffffffffu, d, 1);
                d += __shfl_xor_sync(0xffffffffu, d, 2);
                d += __shfl_xor_sync(0xffffffffu, d, 4);
                dot[h] = d;
            }
            if (active && loc == 0) {
                float score = 0.f;
#pragma unroll
                for (int h = 0; h < IdxHeads; ++h)
                    if (dot[h] > 0.f) score += s_sw[m][h] * dot[h];
                scores[(size_t)g_rows[m] * score_stride + pos] = score;
                gmx[m] = max(gmx[m], nemo::sortable_key(score));
            } else if (in_vis && !allowed && loc == 0 && tree_on) {
                scores[(size_t)g_rows[m] * score_stride + pos] = -CUDART_INF_F;
            }
        }
    }
    const int t8 = (pos0 >> 3) + warp * 4 + grp;
    for (int m = 0; m < g_cnt; ++m) {
        unsigned g = gmx[m];
#pragma unroll
        for (int off = 1; off <= 4; off <<= 1)
            g = max(g, __shfl_xor_sync(0xffffffffu, g, off));
        if (loc == 0 && t8 * 8 < g_vis[m])
            tmax[(size_t)g_rows[m] * ntile_max + t8] = g;
    }
}

constexpr int SelHistBins = 2048;

__host__ __device__ __forceinline__ int sel_next_pow2(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

__device__ __forceinline__ void sel_hist_add(int *hist, unsigned bin, bool active) {
    if (active) atomicAdd(&hist[bin], 1);
}

__device__ __forceinline__ void sel_hist_pick(int *hist, int *sw, int tid, int nth, int k_in,
                                              int *found_out, int *higher_out, int *equal_out) {
    const int lane = tid & 31, warp = tid >> 5, nwarps = nth >> 5;
    const int bper = SelHistBins / nth;
    int loc = 0;
    for (int i = 0; i < bper; ++i) loc += hist[tid * bper + i];
    int total;
    const int base = nemo_block_scan_fast(loc, sw, tid, nth, total);
    const int limit = total - k_in;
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
    const int found = block_max_int(my_found, sw, nwarps, tid, lane, warp);
    const int higher = block_sum_int(my_add, sw, nwarps, tid, lane, warp);
    __syncthreads();
    *found_out = found;
    *higher_out = higher;
    *equal_out = hist[found];
}

__device__ __forceinline__ void sel_bitonic_sort_simple(int *a, int n, int tid, int nth) {
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n; i += nth) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const int x = a[i], y = a[ixj];
                    const bool asc = (i & k) == 0;
                    if (asc ? (x > y) : (x < y)) {
                        a[i] = y;
                        a[ixj] = x;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Bitonic sort with warp-shuffle and register-local stages; shared-memory
// exchange only for the cross-warp j=32/64/128 stages.
__device__ __forceinline__ void sel_bitonic_sort(int *a, int n, int tid, int nth) {
    if ((nth & (nth - 1)) != 0 || nth < 32 || nth > 1024 || n < nth || n > nth * 8 ||
        n > 2048) {
        sel_bitonic_sort_simple(a, n, tid, nth);
        return;
    }
    const int E = n / nth;
    const int lane = tid & 31;
    int r[8];
    for (int e = 0; e < E; ++e) r[e] = a[e * nth + tid];
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (j < 32) {
                for (int e = 0; e < E; ++e) {
                    const int other = __shfl_xor_sync(0xffffffffu, r[e], j);
                    const int x = r[e], y = other;
                    const int mn = min(x, y), mx = max(x, y);
                    const bool low = (lane & j) == 0;
                    const bool asc = (((e * nth + tid) & k) == 0);
                    r[e] = (low == asc) ? mn : mx;
                }
            } else if (j < nth) {
                for (int e = 0; e < E; ++e) a[e * nth + tid] = r[e];
                __syncthreads();
                for (int e = 0; e < E; ++e) {
                    const int other = a[e * nth + (tid ^ j)];
                    const int x = r[e], y = other;
                    const int mn = min(x, y), mx = max(x, y);
                    const bool low = (tid & j) == 0;
                    const bool asc = (((e * nth + tid) & k) == 0);
                    r[e] = (low == asc) ? mn : mx;
                }
                __syncthreads();
            } else {
                const int je = j / nth;
                for (int e = 0; e < E; ++e) {
                    if ((e & je) == 0) {
                        const int p = e | je;
                        const int x = r[e], y = r[p];
                        const int mn = min(x, y), mx = max(x, y);
                        const bool asc = (((e * nth + tid) & k) == 0);
                        r[e] = asc ? mn : mx;
                        r[p] = asc ? mx : mn;
                    }
                }
            }
        }
    }
    for (int e = 0; e < E; ++e) a[e * nth + tid] = r[e];
    __syncthreads();
}

__host__ __device__ __forceinline__ size_t select_smem_bytes(int topk) {
    const int cap_sort = sel_next_pow2(topk);
    return (size_t)(SelHistBins + 32 + 8 + 2 * cap_sort) * sizeof(int);
}

// Runtime capacities need not be multiples of four, so some rows have
// unaligned starts. Keep the vector loads for aligned rows.
__device__ __forceinline__ uint4 sel_load_tile_keys(const unsigned *p) {
    if ((reinterpret_cast<uintptr_t>(p) & 15) == 0)
        return __ldg(reinterpret_cast<const uint4 *>(p));
    return make_uint4(p[0], p[1], p[2], p[3]);
}

__device__ __forceinline__ float4 sel_load_scores(const float *p, int count) {
    if (count >= 4 && (reinterpret_cast<uintptr_t>(p) & 15) == 0)
        return *reinterpret_cast<const float4 *>(p);
    return make_float4(p[0], count > 1 ? p[1] : 0.f, count > 2 ? p[2] : 0.f,
                       count > 3 ? p[3] : 0.f);
}

// Threshold selection over tile-maximum keys (already sortable uint32 keys).
__device__ __forceinline__ void sel_tile_threshold(const unsigned *__restrict__ trow, int n_tiles,
                                                   int topk, int *hist, int *sw, int tid, int nth,
                                                   unsigned &u_out, int &above_out, int &tie_out) {
    unsigned v = 0u, vmask = 0u;
    int above = 0;
    const int n4 = n_tiles >> 2;
    const int tail = n_tiles - (n4 << 2);
    const int groups = nth * 4;
    const int nsteps4 = (n4 + groups - 1) / groups;
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const int nb = pass == 2 ? 10 : 11;
        const unsigned bm = (1u << nb) - 1u;
        for (int b = tid; b < SelHistBins; b += nth) hist[b] = 0;
        __syncthreads();
        for (int it = 0; it < nsteps4; ++it) {
            const int base = it * groups + tid;
            uint4 vs[4];
            bool ok4[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int g = base + u * nth;
                ok4[u] = g < n4;
                vs[u] = ok4[u] ? sel_load_tile_keys(trow + 4 * g)
                               : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (!ok4[u]) continue;
                const unsigned ks[4] = {vs[u].x, vs[u].y, vs[u].z, vs[u].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const bool match = (ks[j] & vmask) == v;
                    sel_hist_add(hist, (ks[j] >> sh) & bm, match);
                }
            }
        }
        if (tid < tail) {
            const unsigned key = trow[(n4 << 2) + tid];
            const bool match = (key & vmask) == v;
            sel_hist_add(hist, (key >> sh) & bm, match);
        }
        __syncthreads();
        int found, higher, equal;
        sel_hist_pick(hist, sw, tid, nth, topk - above, &found, &higher, &equal);
        above += higher;
        v |= (unsigned)found << sh;
        vmask |= bm << sh;
        if (pass == 2) {
            u_out = v;
            above_out = above;
            tie_out = equal;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(512) void k_nemo_select_rows(
    const float *__restrict__ scores, const unsigned *__restrict__ tmax,
    const int *__restrict__ positions, int *__restrict__ out, int score_stride, int ntile_max,
    int topk, int idx_width, int tile) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int cap_sort = sel_next_pow2(topk);
    const int tile_shift = __ffs(tile) - 1;
    const int tile_mask = tile - 1;
    int *hist = reinterpret_cast<int *>(smem_raw);
    int *sw = hist + SelHistBins;
    int *meta = sw + 32;
    int *outb = meta + 8;
    int *surv = outb + cap_sort;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, nwarps = nth >> 5;
    const int vis = positions[row] + 1;
    int *orow = out + (size_t)row * idx_width;
    if (vis <= topk) {
        for (int e = tid; e < idx_width; e += nth) orow[e] = e < vis ? e : -1;
        return;
    }
    if (tid == 0) {
        meta[0] = 0;
        meta[1] = 0;
        meta[2] = 0;
    }
    const float *srow = scores + (size_t)row * score_stride;
    const unsigned *trow = tmax + (size_t)row * ntile_max;
    const int n_tiles = (vis + tile_mask) >> tile_shift;
    int S;
    if (n_tiles <= topk) {
        S = n_tiles;
        for (int e = tid; e < S; e += nth) surv[e] = e;
        __syncthreads();
    } else {
        unsigned U;
        int above_tiles, tie_tiles;
        sel_tile_threshold(trow, n_tiles, topk, hist, sw, tid, nth, U, above_tiles, tie_tiles);
        __syncthreads();
        const int need_tiles = topk - above_tiles;
        const int nsteps = (n_tiles + nth * 8 - 1) / (nth * 8);
        if (tie_tiles == need_tiles) {
            const int n4 = n_tiles >> 2;
            const int tail = n_tiles - (n4 << 2);
            const int groups = nth * 4;
            const int nsteps4 = (n4 + groups - 1) / groups;
            for (int it = 0; it < nsteps4; ++it) {
                const int base = it * groups + tid;
                uint4 vs[4];
                bool ok4[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int g = base + u * nth;
                    ok4[u] = g < n4;
                    vs[u] = ok4[u] ? sel_load_tile_keys(trow + 4 * g)
                                   : make_uint4(0u, 0u, 0u, 0u);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (!ok4[u]) continue;
                    const int g = base + u * nth;
                    const unsigned ks[4] = {vs[u].x, vs[u].y, vs[u].z, vs[u].w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (ks[j] >= U) {
                            const int slot = atomicAdd(&meta[0], 1);
                            surv[slot] = (g << 2) + j;
                        }
                    }
                }
            }
            if (tid < tail) {
                const int e = (n4 << 2) + tid;
                if (trow[e] >= U) {
                    const int slot = atomicAdd(&meta[0], 1);
                    surv[slot] = e;
                }
            }
            __syncthreads();
        } else if (tie_tiles <= SelHistBins) {
            if (tid == 0) meta[1] = 0;
            __syncthreads();
            for (int it = 0; it < nsteps; ++it) {
                const int base = it * nth * 8 + tid;
                unsigned ks[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int e = base + u * nth;
                    ks[u] = e < n_tiles ? trow[e] : 0u;
                }
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int e = base + u * nth;
                    if (e >= n_tiles) continue;
                    if (ks[u] > U) {
                        const int slot = atomicAdd(&meta[0], 1);
                        surv[slot] = e;
                    } else if (ks[u] == U) {
                        const int slot = atomicAdd(&meta[1], 1);
                        hist[slot] = e;
                    }
                }
            }
            __syncthreads();
            const int tc = meta[1];
            const int cap_t = sel_next_pow2(tc);
            for (int e = tc + tid; e < cap_t; e += nth) hist[e] = INT_MAX;
            __syncthreads();
            sel_bitonic_sort(hist, cap_t, tid, nth);
            for (int e = tid; e < need_tiles; e += nth) surv[above_tiles + e] = hist[e];
            __syncthreads();
        } else {
            const int seg = (n_tiles + nwarps - 1) / nwarps;
            const int wlo = warp * seg, whi = min(n_tiles, wlo + seg);
            int my_ties = 0;
            for (int base = wlo; base < whi; base += 32) {
                const int e = base + lane;
                if (e < whi) {
                    const unsigned key = trow[e];
                    if (key > U) {
                        const int slot = atomicAdd(&meta[0], 1);
                        surv[slot] = e;
                    } else if (key == U) {
                        ++my_ties;
                    }
                }
            }
            for (int off = 16; off > 0; off >>= 1)
                my_ties += __shfl_xor_sync(0xffffffffu, my_ties, off);
            if (lane == 0) sw[warp] = my_ties;
            __syncthreads();
            int warp_base = 0;
            for (int w = 0; w < warp; ++w) warp_base += sw[w];
            int tie_seen = warp_base;
            for (int base = wlo; base < whi; base += 32) {
                const int e = base + lane;
                const bool is_tie = e < whi && trow[e] == U;
                const unsigned mask = __ballot_sync(0xffffffffu, is_tie);
                if (is_tie) {
                    const int rank = __popc(mask & ((1u << lane) - 1u));
                    const int block_rank = tie_seen + rank;
                    if (block_rank < need_tiles) surv[above_tiles + block_rank] = e;
                }
                tie_seen += __popc(mask);
            }
            __syncthreads();
        }
        S = topk;
    }
    __syncthreads();
    const int C = S << tile_shift;
    auto cpos = [&](int e) -> int {
        return (surv[e >> tile_shift] << tile_shift) + (e & tile_mask);
    };
    // Radix selection over candidate scores in the surviving tiles.
    unsigned v = 0u, vmask = 0u;
    int above = 0;
    int tie_total = 0;
    const int nstepsC = (C + nth * 8 - 1) / (nth * 8);
    const int cpt = tile >> 2;
    const int cpt_shift = tile_shift - 2;
    const int cpt_mask = cpt - 1;
    const int nchunks = C >> 2;
    const int nsteps4 = (nchunks + nth * 4 - 1) / (nth * 4);
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const int nb = pass == 2 ? 10 : 11;
        const unsigned bm = (1u << nb) - 1u;
        for (int b = tid; b < SelHistBins; b += nth) hist[b] = 0;
        __syncthreads();
        for (int it = 0; it < nsteps4; ++it) {
            const int base = it * nth * 4 + tid;
            float4 vs[4];
            int p4[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int g = base + u * nth;
                const bool gok = g < nchunks;
                int pos4 = -1000000;
                if (gok) {
                    const int tileid = surv[g >> cpt_shift];
                    pos4 = (tileid << tile_shift) + ((g & cpt_mask) << 2);
                }
                p4[u] = pos4;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (gok && pos4 < vis) v = sel_load_scores(srow + pos4, vis - pos4);
                vs[u] = v;
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float vals[4] = {vs[u].x, vs[u].y, vs[u].z, vs[u].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int pos = p4[u] + j;
                    if (p4[u] >= 0 && pos < vis) {
                        const unsigned key = nemo::sortable_key(vals[j]);
                        const bool match = ((key & vmask) == v);
                        sel_hist_add(hist, (key >> sh) & bm, match);
                    }
                }
            }
        }
        __syncthreads();
        int found, higher, equal;
        sel_hist_pick(hist, sw, tid, nth, topk - above, &found, &higher, &equal);
        above += higher;
        v |= (unsigned)found << sh;
        vmask |= bm << sh;
        if (pass == 2) tie_total = equal;
        __syncthreads();
    }
    const int need = topk - above;
    if (tid == 0) {
        meta[1] = 0;
        meta[2] = 0;
    }
    __syncthreads();
    if (need == tie_total) {
        for (int it = 0; it < nsteps4; ++it) {
            const int base = it * nth * 4 + tid;
            float4 vs[4];
            int p4[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int g = base + u * nth;
                const bool gok = g < nchunks;
                int pos4 = -1000000;
                if (gok) {
                    const int tileid = surv[g >> cpt_shift];
                    pos4 = (tileid << tile_shift) + ((g & cpt_mask) << 2);
                }
                p4[u] = pos4;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (gok && pos4 < vis) v = sel_load_scores(srow + pos4, vis - pos4);
                vs[u] = v;
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float vals[4] = {vs[u].x, vs[u].y, vs[u].z, vs[u].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int pos = p4[u] + j;
                    if (p4[u] >= 0 && pos < vis && nemo::sortable_key(vals[j]) >= v) {
                        const int slot = atomicAdd(&meta[1], 1);
                        outb[slot] = pos;
                    }
                }
            }
        }
        __syncthreads();
    } else if (tie_total <= SelHistBins) {
        if (tid == 0) meta[2] = 0;
        __syncthreads();
        for (int it = 0; it < nsteps4; ++it) {
            const int base = it * nth * 4 + tid;
            float4 vs[4];
            int p4[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int g = base + u * nth;
                const bool gok = g < nchunks;
                int pos4 = -1000000;
                if (gok) {
                    const int tileid = surv[g >> cpt_shift];
                    pos4 = (tileid << tile_shift) + ((g & cpt_mask) << 2);
                }
                p4[u] = pos4;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (gok && pos4 < vis) v = sel_load_scores(srow + pos4, vis - pos4);
                vs[u] = v;
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float vals[4] = {vs[u].x, vs[u].y, vs[u].z, vs[u].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int pos = p4[u] + j;
                    if (p4[u] < 0 || pos >= vis) continue;
                    const unsigned key = nemo::sortable_key(vals[j]);
                    if (key > v) {
                        const int slot = atomicAdd(&meta[1], 1);
                        outb[slot] = pos;
                    } else if (key == v) {
                        const int slot = atomicAdd(&meta[2], 1);
                        hist[slot] = pos;
                    }
                }
            }
        }
        __syncthreads();
        const int tc = meta[2];
        const int cap_t = sel_next_pow2(tc);
        for (int e = tc + tid; e < cap_t; e += nth) hist[e] = INT_MAX;
        __syncthreads();
        sel_bitonic_sort(hist, cap_t, tid, nth);
        for (int e = tid; e < need; e += nth) outb[above + e] = hist[e];
        __syncthreads();
    } else {
        // Huge threshold ties: sort the surviving tile ids so candidate index
        // order is position order, then pick the first `need` ties by position.
        for (int e = S + tid; e < cap_sort; e += nth) surv[e] = INT_MAX;
        __syncthreads();
        sel_bitonic_sort(surv, cap_sort, tid, nth);
        __syncthreads();
        const int seg = (C + nwarps - 1) / nwarps;
        const int wlo = warp * seg, whi = min(C, wlo + seg);
        int my_ties = 0;
        for (int base = wlo; base < whi; base += 32) {
            const int e = base + lane;
            if (e < whi) {
                const int pos = cpos(e);
                if (pos < vis) {
                    const unsigned key = nemo::sortable_key(srow[pos]);
                    if (key > v) {
                        const int slot = atomicAdd(&meta[1], 1);
                        outb[slot] = pos;
                    } else if (key == v) {
                        ++my_ties;
                    }
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1)
            my_ties += __shfl_xor_sync(0xffffffffu, my_ties, off);
        if (lane == 0) sw[warp] = my_ties;
        __syncthreads();
        int warp_base = 0;
        for (int w = 0; w < warp; ++w) warp_base += sw[w];
        int tie_seen = warp_base;
        for (int base = wlo; base < whi; base += 32) {
            const int e = base + lane;
            bool is_tie = false;
            if (e < whi) {
                const int pos = cpos(e);
                if (pos < vis) is_tie = nemo::sortable_key(srow[pos]) == v;
            }
            const unsigned mask = __ballot_sync(0xffffffffu, is_tie);
            if (is_tie) {
                const int pos = cpos(e);
                const int rank = __popc(mask & ((1u << lane) - 1u));
                const int block_rank = tie_seen + rank;
                if (block_rank < need) outb[above + block_rank] = pos;
            }
            tie_seen += __popc(mask);
        }
        __syncthreads();
    }
    for (int e = topk + tid; e < cap_sort; e += nth) outb[e] = INT_MAX;
    __syncthreads();
    sel_bitonic_sort(outb, cap_sort, tid, nth);
    for (int e = tid; e < idx_width; e += nth) orow[e] = e < topk ? outb[e] : -1;
}

// Extracts the exact surviving 8-key tile IDs per row from tmax (identical
// tile-selection logic to k_nemo_select_rows) for union-MMA rescoring.
__global__ __launch_bounds__(512) void k_nemo_select_surv_tiles(
    const unsigned *__restrict__ tmax, const int *__restrict__ positions,
    int *__restrict__ surv_tiles, int *__restrict__ surv_cnt, int ntile_max, int topk, int tile) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int cap_sort = sel_next_pow2(topk);
    const int tile_shift = __ffs(tile) - 1;
    const int tile_mask = tile - 1;
    int *hist = reinterpret_cast<int *>(smem_raw);
    int *sw = hist + SelHistBins;
    int *meta = sw + 32;
    int *outb = meta + 8;
    int *surv = outb + cap_sort;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, nwarps = nth >> 5;
    const int vis = positions[row] + 1;
    if (vis <= topk) {
        if (tid == 0) surv_cnt[row] = 0;
        return;
    }
    if (tid == 0) {
        meta[0] = 0;
        meta[1] = 0;
    }
    const unsigned *trow = tmax + (size_t)row * ntile_max;
    const int n_tiles = (vis + tile_mask) >> tile_shift;
    int S;
    if (n_tiles <= topk) {
        S = n_tiles;
        for (int e = tid; e < S; e += nth) surv[e] = e;
        __syncthreads();
    } else {
        unsigned U;
        int above_tiles, tie_tiles;
        sel_tile_threshold(trow, n_tiles, topk, hist, sw, tid, nth, U, above_tiles, tie_tiles);
        __syncthreads();
        const int need_tiles = topk - above_tiles;
        const int nsteps = (n_tiles + nth * 8 - 1) / (nth * 8);
        if (tie_tiles == need_tiles) {
            const int n4 = n_tiles >> 2;
            const int tail = n_tiles - (n4 << 2);
            const int groups = nth * 4;
            const int nsteps4 = (n4 + groups - 1) / groups;
            for (int it = 0; it < nsteps4; ++it) {
                const int base = it * groups + tid;
                uint4 vs[4];
                bool ok4[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int g = base + u * nth;
                    ok4[u] = g < n4;
                    vs[u] = ok4[u] ? sel_load_tile_keys(trow + 4 * g)
                                   : make_uint4(0u, 0u, 0u, 0u);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (!ok4[u]) continue;
                    const int g = base + u * nth;
                    const unsigned ks[4] = {vs[u].x, vs[u].y, vs[u].z, vs[u].w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (ks[j] >= U) {
                            const int slot = atomicAdd(&meta[0], 1);
                            surv[slot] = (g << 2) + j;
                        }
                    }
                }
            }
            if (tid < tail) {
                const int e = (n4 << 2) + tid;
                if (trow[e] >= U) {
                    const int slot = atomicAdd(&meta[0], 1);
                    surv[slot] = e;
                }
            }
            __syncthreads();
        } else if (tie_tiles <= SelHistBins) {
            if (tid == 0) meta[1] = 0;
            __syncthreads();
            for (int it = 0; it < nsteps; ++it) {
                const int base = it * nth * 8 + tid;
                unsigned ks[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int e = base + u * nth;
                    ks[u] = e < n_tiles ? trow[e] : 0u;
                }
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int e = base + u * nth;
                    if (e >= n_tiles) continue;
                    if (ks[u] > U) {
                        const int slot = atomicAdd(&meta[0], 1);
                        surv[slot] = e;
                    } else if (ks[u] == U) {
                        const int slot = atomicAdd(&meta[1], 1);
                        hist[slot] = e;
                    }
                }
            }
            __syncthreads();
            const int tc = meta[1];
            const int cap_t = sel_next_pow2(tc);
            for (int e = tc + tid; e < cap_t; e += nth) hist[e] = INT_MAX;
            __syncthreads();
            sel_bitonic_sort(hist, cap_t, tid, nth);
            for (int e = tid; e < need_tiles; e += nth) surv[above_tiles + e] = hist[e];
            __syncthreads();
        } else {
            const int seg = (n_tiles + nwarps - 1) / nwarps;
            const int wlo = warp * seg, whi = min(n_tiles, wlo + seg);
            int my_ties = 0;
            for (int base = wlo; base < whi; base += 32) {
                const int e = base + lane;
                if (e < whi) {
                    const unsigned key = trow[e];
                    if (key > U) {
                        const int slot = atomicAdd(&meta[0], 1);
                        surv[slot] = e;
                    } else if (key == U) {
                        ++my_ties;
                    }
                }
            }
            for (int off = 16; off > 0; off >>= 1)
                my_ties += __shfl_xor_sync(0xffffffffu, my_ties, off);
            if (lane == 0) sw[warp] = my_ties;
            __syncthreads();
            int warp_base = 0;
            for (int w = 0; w < warp; ++w) warp_base += sw[w];
            int tie_seen = warp_base;
            for (int base = wlo; base < whi; base += 32) {
                const int e = base + lane;
                const bool is_tie = e < whi && trow[e] == U;
                const unsigned mask = __ballot_sync(0xffffffffu, is_tie);
                if (is_tie) {
                    const int rank = __popc(mask & ((1u << lane) - 1u));
                    const int block_rank = tie_seen + rank;
                    if (block_rank < need_tiles) surv[above_tiles + block_rank] = e;
                }
                tie_seen += __popc(mask);
            }
            __syncthreads();
        }
        S = topk;
    }
    int *dst = surv_tiles + (size_t)row * topk;
    for (int e = tid; e < S; e += nth) dst[e] = surv[e];
    if (tid == 0) surv_cnt[row] = S;
}

// Same score-selection pass as k_nemo_select_rows, but consumes pre-computed
// surv_tiles / surv_cnt so tmax is never scanned twice.
__global__ __launch_bounds__(512) void k_nemo_select_rows_from_surv(
    const float *__restrict__ scores, const int *__restrict__ surv_tiles,
    const int *__restrict__ surv_cnt, const int *__restrict__ positions, int *__restrict__ out,
    int score_stride, int topk, int idx_width, int tile) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int cap_sort = sel_next_pow2(topk);
    const int tile_shift = __ffs(tile) - 1;
    const int tile_mask = tile - 1;
    int *hist = reinterpret_cast<int *>(smem_raw);
    int *sw = hist + SelHistBins;
    int *meta = sw + 32;
    int *outb = meta + 8;
    int *surv = outb + cap_sort;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, nwarps = nth >> 5;
    const int vis = positions[row] + 1;
    int *orow = out + (size_t)row * idx_width;
    if (vis <= topk) {
        for (int e = tid; e < idx_width; e += nth) orow[e] = e < vis ? e : -1;
        return;
    }
    const int S = surv_cnt[row];
    const int *ssrc = surv_tiles + (size_t)row * topk;
    for (int e = tid; e < S; e += nth) surv[e] = ssrc[e];
    __syncthreads();

    const float *srow = scores + (size_t)row * score_stride;
    const int C = S << tile_shift;
    auto cpos = [&](int e) -> int {
        return (surv[e >> tile_shift] << tile_shift) + (e & tile_mask);
    };
    unsigned v = 0u, vmask = 0u;
    int above = 0;
    int tie_total = 0;
    const int cpt = tile >> 2;
    const int cpt_shift = tile_shift - 2;
    const int cpt_mask = cpt - 1;
    const int nchunks = C >> 2;
    const int nsteps4 = (nchunks + nth * 4 - 1) / (nth * 4);
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const int nb = pass == 2 ? 10 : 11;
        const unsigned bm = (1u << nb) - 1u;
        for (int b = tid; b < SelHistBins; b += nth) hist[b] = 0;
        __syncthreads();
        for (int it = 0; it < nsteps4; ++it) {
            const int base = it * nth * 4 + tid;
            float4 vs[4];
            int p4[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int g = base + u * nth;
                const bool gok = g < nchunks;
                int pos4 = -1000000;
                if (gok) {
                    const int tileid = surv[g >> cpt_shift];
                    pos4 = (tileid << tile_shift) + ((g & cpt_mask) << 2);
                }
                p4[u] = pos4;
                float4 val = make_float4(0.f, 0.f, 0.f, 0.f);
                if (gok && pos4 < vis) val = sel_load_scores(srow + pos4, vis - pos4);
                vs[u] = val;
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float vals[4] = {vs[u].x, vs[u].y, vs[u].z, vs[u].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int pos = p4[u] + j;
                    if (p4[u] >= 0 && pos < vis) {
                        const unsigned key = nemo::sortable_key(vals[j]);
                        const bool match = ((key & vmask) == v);
                        sel_hist_add(hist, (key >> sh) & bm, match);
                    }
                }
            }
        }
        __syncthreads();
        int found, higher, equal;
        sel_hist_pick(hist, sw, tid, nth, topk - above, &found, &higher, &equal);
        above += higher;
        v |= (unsigned)found << sh;
        vmask |= bm << sh;
        if (pass == 2) tie_total = equal;
        __syncthreads();
    }
    const int need = topk - above;
    if (tid == 0) {
        meta[1] = 0;
        meta[2] = 0;
    }
    __syncthreads();
    if (need == tie_total) {
        for (int it = 0; it < nsteps4; ++it) {
            const int base = it * nth * 4 + tid;
            float4 vs[4];
            int p4[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int g = base + u * nth;
                const bool gok = g < nchunks;
                int pos4 = -1000000;
                if (gok) {
                    const int tileid = surv[g >> cpt_shift];
                    pos4 = (tileid << tile_shift) + ((g & cpt_mask) << 2);
                }
                p4[u] = pos4;
                float4 val = make_float4(0.f, 0.f, 0.f, 0.f);
                if (gok && pos4 < vis) val = sel_load_scores(srow + pos4, vis - pos4);
                vs[u] = val;
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float vals[4] = {vs[u].x, vs[u].y, vs[u].z, vs[u].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int pos = p4[u] + j;
                    if (p4[u] >= 0 && pos < vis && nemo::sortable_key(vals[j]) >= v) {
                        const int slot = atomicAdd(&meta[1], 1);
                        outb[slot] = pos;
                    }
                }
            }
        }
        __syncthreads();
    } else if (tie_total <= SelHistBins) {
        if (tid == 0) meta[2] = 0;
        __syncthreads();
        for (int it = 0; it < nsteps4; ++it) {
            const int base = it * nth * 4 + tid;
            float4 vs[4];
            int p4[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int g = base + u * nth;
                const bool gok = g < nchunks;
                int pos4 = -1000000;
                if (gok) {
                    const int tileid = surv[g >> cpt_shift];
                    pos4 = (tileid << tile_shift) + ((g & cpt_mask) << 2);
                }
                p4[u] = pos4;
                float4 val = make_float4(0.f, 0.f, 0.f, 0.f);
                if (gok && pos4 < vis) val = sel_load_scores(srow + pos4, vis - pos4);
                vs[u] = val;
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float vals[4] = {vs[u].x, vs[u].y, vs[u].z, vs[u].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int pos = p4[u] + j;
                    if (p4[u] < 0 || pos >= vis) continue;
                    const unsigned key = nemo::sortable_key(vals[j]);
                    if (key > v) {
                        const int slot = atomicAdd(&meta[1], 1);
                        outb[slot] = pos;
                    } else if (key == v) {
                        const int slot = atomicAdd(&meta[2], 1);
                        hist[slot] = pos;
                    }
                }
            }
        }
        __syncthreads();
        const int tc = meta[2];
        const int cap_t = sel_next_pow2(tc);
        for (int e = tc + tid; e < cap_t; e += nth) hist[e] = INT_MAX;
        __syncthreads();
        sel_bitonic_sort(hist, cap_t, tid, nth);
        for (int e = tid; e < need; e += nth) outb[above + e] = hist[e];
        __syncthreads();
    } else {
        for (int e = S + tid; e < cap_sort; e += nth) surv[e] = INT_MAX;
        __syncthreads();
        sel_bitonic_sort(surv, cap_sort, tid, nth);
        __syncthreads();
        const int seg = (C + nwarps - 1) / nwarps;
        const int wlo = warp * seg, whi = min(C, wlo + seg);
        int my_ties = 0;
        for (int base = wlo; base < whi; base += 32) {
            const int e = base + lane;
            if (e < whi) {
                const int pos = cpos(e);
                if (pos < vis) {
                    const unsigned key = nemo::sortable_key(srow[pos]);
                    if (key > v) {
                        const int slot = atomicAdd(&meta[1], 1);
                        outb[slot] = pos;
                    } else if (key == v) {
                        ++my_ties;
                    }
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1)
            my_ties += __shfl_xor_sync(0xffffffffu, my_ties, off);
        if (lane == 0) sw[warp] = my_ties;
        __syncthreads();
        int warp_base = 0;
        for (int w = 0; w < warp; ++w) warp_base += sw[w];
        int tie_seen = warp_base;
        for (int base = wlo; base < whi; base += 32) {
            const int e = base + lane;
            bool is_tie = false;
            if (e < whi) {
                const int pos = cpos(e);
                if (pos < vis) is_tie = nemo::sortable_key(srow[pos]) == v;
            }
            const unsigned mask = __ballot_sync(0xffffffffu, is_tie);
            if (is_tie) {
                const int pos = cpos(e);
                const int rank = __popc(mask & ((1u << lane) - 1u));
                const int block_rank = tie_seen + rank;
                if (block_rank < need) outb[above + block_rank] = pos;
            }
            tie_seen += __popc(mask);
        }
        __syncthreads();
    }
    for (int e = topk + tid; e < cap_sort; e += nth) outb[e] = INT_MAX;
    __syncthreads();
    sel_bitonic_sort(outb, cap_sort, tid, nth);
    for (int e = tid; e < idx_width; e += nth) orow[e] = e < topk ? outb[e] : -1;
}

// Unions surviving 8-key tile IDs across each query block of qblock_rows (32 or 64)
// rows, writing the dense row bitmask union_masks[qb * n_tiles + t] and compacting
// non-zero tile IDs into union_tiles[qb * n_tiles + 0..union_cnt[qb]].
__global__ __launch_bounds__(512) void k_nemo_build_union_tiles(
    const int *__restrict__ surv_tiles, const int *__restrict__ surv_cnt,
    int *__restrict__ union_tiles, uint64_t *__restrict__ union_masks,
    int *__restrict__ union_cnt, int rows, int topk, int n_tiles, int qblock_rows) {
    __shared__ int s_cnt;
    const int qb = blockIdx.x;
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const int r0 = qb * qblock_rows;
    const int nr = min(qblock_rows, rows - r0);
    uint64_t *umasks = union_masks + (size_t)qb * n_tiles;
    int *utiles = union_tiles + (size_t)qb * n_tiles;

    for (int i = tid; i < n_tiles; i += nth) umasks[i] = 0ull;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    const int total_e = nr * topk;
    for (int idx = tid; idx < total_e; idx += nth) {
        const int r = idx / topk;
        const int e = idx - r * topk;
        if (e < surv_cnt[r0 + r]) {
            const int t = surv_tiles[(size_t)(r0 + r) * topk + e];
            atomicOr(reinterpret_cast<unsigned long long *>(&umasks[t]), 1ull << r);
        }
    }
    __syncthreads();

    const int lane = tid & 31;
    for (int base = 0; base < n_tiles; base += nth) {
        const int t = base + tid;
        const bool nz = (t < n_tiles) && (umasks[t] != 0ull);
        const unsigned m = __ballot_sync(0xffffffffu, nz);
        if (m) {
            int wbase = 0;
            if (lane == 0) wbase = atomicAdd(&s_cnt, __popc(m));
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (nz) {
                const int off = __popc(m & ((1u << lane) - 1u));
                utiles[wbase + off] = t;
            }
        }
    }
    __syncthreads();
    if (tid == 0) union_cnt[qb] = s_cnt;
}


} // namespace

extern "C" int ty_nemo_select_rows(const float *scores, const int *tmax,
                                   const int *positions, int *out, int rows, int score_stride,
                                   int ntile_max, int topk, int idx_width, int tile, void *stream) {
    if (rows <= 0) return 0;
    if (topk <= 0 || topk > 2048 || idx_width < topk) return -1;
    const size_t smem = select_smem_bytes(topk);
    // The limit must cover every top-k, not just the first call's.
    const size_t max_smem = select_smem_bytes(2048);
    static bool attr = false;
    if (!attr) {
        TY_CHECK(cudaFuncSetAttribute(k_nemo_select_rows,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      (int)max_smem));
        attr = true;
    }
    const int threads = (rows <= 8 || topk >= 512) ? 512 : 256;
    k_nemo_select_rows<<<rows, threads, smem, (cudaStream_t)stream>>>(
        scores, reinterpret_cast<const unsigned *>(tmax), positions, out, score_stride,
        ntile_max, topk, idx_width, tile);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_select_surv_tiles(const int *tmax, const int *positions, int *surv_tiles,
                                         int *surv_cnt, int rows, int ntile_max, int topk,
                                         int tile, void *stream) {
    if (rows <= 0) return 0;
    if (topk <= 0 || topk > 2048) return -1;
    const size_t smem = select_smem_bytes(topk);
    const size_t max_smem = select_smem_bytes(2048);
    static bool attr = false;
    if (!attr) {
        TY_CHECK(cudaFuncSetAttribute(k_nemo_select_surv_tiles,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      (int)max_smem));
        attr = true;
    }
    k_nemo_select_surv_tiles<<<rows, 512, smem, (cudaStream_t)stream>>>(
        reinterpret_cast<const unsigned *>(tmax), positions, surv_tiles, surv_cnt, ntile_max,
        topk, tile);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_select_rows_from_surv(const float *scores, const int *surv_tiles,
                                             const int *surv_cnt, const int *positions, int *out,
                                             int rows, int score_stride, int topk, int idx_width,
                                             int tile, void *stream) {
    if (rows <= 0) return 0;
    if (topk <= 0 || topk > 2048 || idx_width < topk) return -1;
    const size_t smem = select_smem_bytes(topk);
    const size_t max_smem = select_smem_bytes(2048);
    static bool attr = false;
    if (!attr) {
        TY_CHECK(cudaFuncSetAttribute(k_nemo_select_rows_from_surv,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      (int)max_smem));
        attr = true;
    }
    k_nemo_select_rows_from_surv<<<rows, 512, smem, (cudaStream_t)stream>>>(
        scores, surv_tiles, surv_cnt, positions, out, score_stride, topk, idx_width, tile);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_build_union_tiles(const int *surv_tiles, const int *surv_cnt,
                                         int *union_tiles, void *union_masks, int *union_cnt,
                                         int rows, int topk, int n_tiles, int qblock_rows,
                                         void *stream) {
    if (rows <= 0 || n_tiles <= 0) return 0;
    const int qblocks = (rows + qblock_rows - 1) / qblock_rows;
    k_nemo_build_union_tiles<<<qblocks, 512, 0, (cudaStream_t)stream>>>(
        surv_tiles, surv_cnt, union_tiles, reinterpret_cast<uint64_t *>(union_masks), union_cnt,
        rows, topk, n_tiles, qblock_rows);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_fp8_linear_serial(const void *xq, const void *xs, const void *wq,
                                         const void *ws, void *out, int M, int N, int K,
                                         void *stream) {
    if (M <= 0) return 0;
    if (N <= 0 || K <= 0 || (K % 64) != 0) return -1;
    const auto s = (cudaStream_t)stream;
    // Keep the ascending-K fma order; tile rows and output channels for reuse.
    if (M <= TY_ROW_INVARIANT_MAX_T) {
        k_nemo_fp8_linear_serial<1, 16, 128, 1024><<<dim3(M, (N + 15) / 16), 128, 0, s>>>(
            (const uint8_t *)xq, (const uint8_t *)xs, (const uint8_t *)wq,
            (const uint8_t *)ws, (bf16 *)out, M, N, K);
    } else {
        k_nemo_fp8_linear_serial<16, 256, 256, 64><<<dim3((M + 15) / 16, (N + 255) / 256), 256, 0, s>>>(
            (const uint8_t *)xq, (const uint8_t *)xs, (const uint8_t *)wq,
            (const uint8_t *)ws, (bf16 *)out, M, N, K);
    }
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_bf16_linear_serial(const void *x, const void *w, void *out, int M, int N,
                                         int K, void *stream) {
    if (M <= 0) return 0;
    if (N <= 0 || N > 136 || K <= 0) return -1;
    const auto s = (cudaStream_t)stream;
    // Decode splits output channels across SMs; prefill tiles 16 rows per
    // block (sum[16] stays in registers) and reads the 132-row weight matrix
    // from L2 each time.
    if (M <= TY_ROW_INVARIANT_MAX_T) {
        k_nemo_bf16_linear_serial<1, 16, 256, 1024><<<dim3(M, (N + 15) / 16), 256, 0, s>>>(
            (const bf16 *)x, (const bf16 *)w, (bf16 *)out, M, N, K);
    } else {
        k_nemo_bf16_linear_serial<16, 136, 160, 64><<<dim3((M + 15) / 16, 1), 160, 0, s>>>(
            (const bf16 *)x, (const bf16 *)w, (bf16 *)out, M, N, K);
    }
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_layer_norm(const void *x, const void *weight, const void *bias, void *out,
                                  int rows, int width, float eps, void *stream) {
    if (rows <= 0) return 0;
    if (width <= 0) return -1;
    k_nemo_layer_norm<<<(rows + 7) / 8, 256, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, (const bf16 *)weight, (const bf16 *)bias, (bf16 *)out, rows, width, eps);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_indexer_prep(const void *q_lin, const void *kw_lin, const void *k_norm_w,
                                    const void *k_norm_b, void *q_fp8,
                                    void *scaled_w, void *index_rows, int rows, void *stream) {
    if (rows <= 0) return 0;
    k_nemo_indexer_prep<<<rows, 160, 0, (cudaStream_t)stream>>>(
        (const bf16 *)q_lin, (const bf16 *)kw_lin, (const bf16 *)k_norm_w,
        (const bf16 *)k_norm_b, (uint8_t *)q_fp8, (float *)scaled_w,
        (uint8_t *)index_rows);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_indexer_prep_k(const void *kw_lin, const void *k_norm_w,
                                      const void *k_norm_b, void *index_rows, int rows,
                                      void *stream) {
    if (rows <= 0) return 0;
    k_nemo_indexer_prep_k<<<rows, 32, 0, (cudaStream_t)stream>>>(
        (const bf16 *)kw_lin, (const bf16 *)k_norm_w, (const bf16 *)k_norm_b,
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
                                    const int *slots, const int *positions,
                                    const int *tree_masks, int tree_base, float *scores,
                                    int *tmax, int score_stride, int ntile_max, int rows,
                                    int topk, int max_vis, void *stream) {
    if (rows <= 0) return 0;
    const int chunks = (max_vis + DecTilePos - 1) / DecTilePos;
    if (chunks <= 0) return 0;
    k_nemo_score_decode<<<dim3(chunks, rows), 256, score_decode_smem(), (cudaStream_t)stream>>>(
        (const uint8_t *)q_fp8, scaled_w, (const uint8_t *)index_layer, index_slot_bytes, slots,
        positions, tree_masks, tree_base, scores, reinterpret_cast<unsigned *>(tmax), score_stride,
        ntile_max, rows, topk);
    return (int)cudaGetLastError();
}

// Short-context tree verification selection: every row sees the contiguous
// committed prefix [0, base) and only the physical speculative rows in its
// ancestor mask, in ascending position order, padded with -1.
__global__ __launch_bounds__(256) void k_nemo_select_rows_tree(
    int *__restrict__ out, const int *__restrict__ masks, int rows, int base,
    int idx_width) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int mask = masks[r];
    int *orow = out + (size_t)r * idx_width;
    for (int e = threadIdx.x; e < idx_width; e += blockDim.x) {
        int val = -1;
        if (e < base) {
            val = e;
        } else {
            int want = e - base;
            unsigned m = (unsigned)mask;
            while (m) {
                const int j = __ffs(m) - 1;
                m &= m - 1u;
                if (want == 0) {
                    val = base + j;
                    break;
                }
                --want;
            }
        }
        orow[e] = val;
    }
}

extern "C" int ty_nemo_select_rows_tree(int *out, const int *masks, int rows, int base,
                                         int idx_width, void *stream) {
    if (rows <= 0 || rows > 16 || base < 0 || idx_width <= 0) return -1;
    k_nemo_select_rows_tree<<<rows, 256, 0, (cudaStream_t)stream>>>(out, masks, rows, base,
                                                                   idx_width);
    return (int)cudaGetLastError();
}
