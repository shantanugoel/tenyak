// ty-gencode: sm_121a
// NemoChonk sparse attention on sm_121a tensor cores: indexer prefill scoring
// and the bf16 MMA attention kernels over the FP8/BF16 KV cache.
#include "tenyak_api.h"
#include "ty_common.cuh"
#include "ty_mma.cuh"
#include "tenyak_nemochonk.cuh"
#include <cuda_fp8.h>
#include <math_constants.h>
#include <stdint.h>

namespace {
constexpr int IdxHeads = 4;
constexpr int IdxD = 128;
constexpr int TileKeys = 64;

// Prefill indexer scorer: a block owns SBM queries and a chunk of 64-key tiles.
// Q is (query, head) rows against key rows on MXFP8 tensor cores; q scale is
// folded into scaled_w, the k row's scale exponent is the B block scale.
constexpr int SBN = 64;
constexpr int SNT = 256;
constexpr int SROW = 144; // 128 bytes + 16 pad

__host__ __device__ __forceinline__ size_t score_prefill_smem(int sbm) {
    return (size_t)IdxHeads * sbm * SROW + (size_t)2 * SBN * SROW + (size_t)2 * SBN * 8 +
           (size_t)8 * sbm * sizeof(float);
}

template <int SBM, bool WriteScores>
__global__ __launch_bounds__(SNT) void k_nemo_score_prefill(
    const uint8_t *__restrict__ q_fp8, const float *__restrict__ scaled_w,
    const uint8_t *__restrict__ index_base, float *__restrict__ scores,
    unsigned *__restrict__ tmax, int nrows, int pos0, int max_vis, int ntiles, int chunk_tiles,
    int score_stride, int ntile_max) {
    constexpr int SNWM = SBM / 16;
    constexpr int SNWN = SNT / 32 / SNWM;
    constexpr int SWM = SBM / SNWM; // 16 -> MI 1
    constexpr int SWN = SBN / SNWN;
    constexpr int SNI = SWN / 8;
    const int chunk = blockIdx.y;
    const int tile_start = chunk * chunk_tiles;
    const int tile_end = min(ntiles, tile_start + chunk_tiles);
    if (tile_start >= tile_end) return;
    extern __shared__ __align__(16) unsigned char smem[];
    uint8_t *sQ = smem;
    uint8_t *sB = sQ + (size_t)IdxHeads * SBM * SROW;
    uint8_t *sBs = sB + (size_t)2 * SBN * SROW;
    float *sMax = (float *)(sBs + (size_t)2 * SBN * 8);
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
    const int wm = warp / SNWN, wn = warp % SNWN;
    const int qbase = blockIdx.x * SBM;

    // Load all four query heads once.
    for (int i = 0; i < IdxHeads * SBM * 8 / SNT; ++i) {
        const int idx = i * SNT + tid;
        const int q = idx >> 5;
        const int rem = idx & 31;
        const int h = rem >> 3;
        const int ch = rem & 7;
        const int qr = qbase + q;
        const bool ok = qr < nrows;
        const uint8_t *src = q_fp8 + (size_t)(ok ? qr : 0) * (IdxHeads * IdxD) + h * IdxD + ch * 16;
        ty_cp_async_16(&sQ[(size_t)(h * SBM + q) * SROW + ch * 16], src, ok);
    }
    ty_cp_async_commit();

    auto load_tile = [&](int tile, int buf) {
        uint8_t *dstB = sB + (size_t)buf * SBN * SROW;
        uint8_t *dstS = sBs + (size_t)buf * SBN * 8;
        for (int i = 0; i < SBN * 32 / SNT; ++i) {
            const int idx = i * SNT + tid;
            const int r = idx >> 5;
            const int ch = idx & 31;
            const int pos = tile * SBN + r;
            const bool ok = pos < max_vis;
            const int use = ok ? pos : 0;
            ty_cp_async_4(&dstB[(size_t)r * SROW + ch * 4], index_base + (size_t)use * 132 + ch * 4,
                          ok);
        }
        if (tid < SBN) {
            uint32_t code = 127u;
            const int pos = tile * SBN + tid;
            if (pos < max_vis) {
                const float ks = *reinterpret_cast<const float *>(index_base + (size_t)pos * 132 + 128);
                if (ks != 0.f) {
                    const uint32_t bits = __float_as_uint(ks);
                    const uint32_t e = (bits >> 23) & 0xffu;
                    if (e >= 1u && e <= 254u) code = e;
                }
            }
            const uint32_t packed = code | (code << 8) | (code << 16) | (code << 24);
            *reinterpret_cast<uint32_t *>(&dstS[tid * 8]) = packed;
        }
    };

    ty_cp_async_wait<0>();
    __syncthreads();
    load_tile(tile_start, 0);
    ty_cp_async_commit();
    ty_cp_async_wait<0>();
    __syncthreads();

    int buf = 0;
    for (int tile = tile_start; tile < tile_end; ++tile) {
        if (tile + 1 < tile_end) {
            load_tile(tile + 1, buf ^ 1);
            ty_cp_async_commit();
        }
        const uint8_t *Ab = sQ;
        const uint8_t *Bb = sB + (size_t)buf * SBN * SROW;
        const uint8_t *Bs = sBs + (size_t)buf * SBN * 8;
        const int m_lo = wm * SWM + gid;
        const int m_hi = m_lo + 8;
        const int qh_lo = qbase + m_lo;
        const int qh_hi = qbase + m_hi;
        float acc[IdxHeads][SNI][4];
#pragma unroll
        for (int h = 0; h < IdxHeads; ++h)
#pragma unroll
            for (int ni = 0; ni < SNI; ++ni)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[h][ni][q] = 0.f;
        const uint32_t sfa = 0x7f7f7f7fu;
        uint32_t sfb[SNI];
#pragma unroll
        for (int ni = 0; ni < SNI; ++ni) {
            const int c0 = wn * SWN + ni * 8 + gid;
            sfb[ni] = (tig == 0) ? *reinterpret_cast<const uint32_t *>(&Bs[c0 * 8]) : 0u;
        }
        auto run_kb = [&](int kb, auto bid_tag) {
            constexpr int BID = decltype(bid_tag)::value;
            uint32_t bf[SNI][2];
#pragma unroll
            for (int ni = 0; ni < SNI; ++ni) {
                const int c0 = wn * SWN + ni * 8 + gid;
                bf[ni][0] = *reinterpret_cast<const uint32_t *>(&Bb[(size_t)c0 * SROW + kb + tig * 4]);
                bf[ni][1] = *reinterpret_cast<const uint32_t *>(&Bb[(size_t)c0 * SROW + kb + 16 + tig * 4]);
            }
#pragma unroll
            for (int h = 0; h < IdxHeads; ++h) {
                uint32_t af[4];
                af[0] = *reinterpret_cast<const uint32_t *>(&Ab[(size_t)(h * SBM + m_lo) * SROW + kb + tig * 4]);
                af[1] = *reinterpret_cast<const uint32_t *>(&Ab[(size_t)(h * SBM + m_hi) * SROW + kb + tig * 4]);
                af[2] = *reinterpret_cast<const uint32_t *>(&Ab[(size_t)(h * SBM + m_lo) * SROW + kb + 16 + tig * 4]);
                af[3] = *reinterpret_cast<const uint32_t *>(&Ab[(size_t)(h * SBM + m_hi) * SROW + kb + 16 + tig * 4]);
#pragma unroll
                for (int ni = 0; ni < SNI; ++ni) {
                    const uint32_t bv[2] = {bf[ni][0], bf[ni][1]};
                    nemo::mma_m16n8k32_mxfp8<BID>(acc[h][ni], af, bv, sfa, sfb[ni]);
                }
            }
        };
        run_kb(0, std::integral_constant<int, 0>{});
        run_kb(32, std::integral_constant<int, 1>{});
        run_kb(64, std::integral_constant<int, 2>{});
        run_kb(96, std::integral_constant<int, 3>{});
        float score_acc[SNI][4];
#pragma unroll
        for (int ni = 0; ni < SNI; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) score_acc[ni][q] = 0.f;
#pragma unroll
        for (int h = 0; h < IdxHeads; ++h) {
            const float w_lo = qh_lo < nrows ? scaled_w[(size_t)qh_lo * IdxHeads + h] : 0.f;
            const float w_hi = qh_hi < nrows ? scaled_w[(size_t)qh_hi * IdxHeads + h] : 0.f;
#pragma unroll
            for (int ni = 0; ni < SNI; ++ni) {
                score_acc[ni][0] = fmaf(fmaxf(acc[h][ni][0], 0.f), w_lo, score_acc[ni][0]);
                score_acc[ni][1] = fmaf(fmaxf(acc[h][ni][1], 0.f), w_lo, score_acc[ni][1]);
                score_acc[ni][2] = fmaf(fmaxf(acc[h][ni][2], 0.f), w_hi, score_acc[ni][2]);
                score_acc[ni][3] = fmaf(fmaxf(acc[h][ni][3], 0.f), w_hi, score_acc[ni][3]);
            }
        }
        const int qrow_lo = qbase + m_lo;
        const int qrow_hi = qbase + m_hi;
        const int vis_lo = qrow_lo < nrows ? pos0 + qrow_lo + 1 : 0;
        const int vis_hi = qrow_hi < nrows ? pos0 + qrow_hi + 1 : 0;
#pragma unroll
        for (int ni = 0; ni < SNI; ++ni) {
            const int n_base = wn * SWN + ni * 8 + 2 * tig;
            const int pos0c = tile * SBN + n_base;
            float mlo = -CUDART_INF_F, mhi = -CUDART_INF_F;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int pos = pos0c + j;
                if (qrow_lo < nrows && pos < vis_lo) {
                    const float v = score_acc[ni][j];
                    if constexpr (WriteScores) scores[(size_t)qrow_lo * score_stride + pos] = v;
                    mlo = fmaxf(mlo, v);
                }
                if (qrow_hi < nrows && pos < vis_hi) {
                    const float v = score_acc[ni][2 + j];
                    if constexpr (WriteScores) scores[(size_t)qrow_hi * score_stride + pos] = v;
                    mhi = fmaxf(mhi, v);
                }
            }
            mlo = fmaxf(mlo, __shfl_xor_sync(0xffffffffu, mlo, 1));
            mlo = fmaxf(mlo, __shfl_xor_sync(0xffffffffu, mlo, 2));
            mhi = fmaxf(mhi, __shfl_xor_sync(0xffffffffu, mhi, 1));
            mhi = fmaxf(mhi, __shfl_xor_sync(0xffffffffu, mhi, 2));
            if (tig == 0) {
                const int st = wn * SNI + ni;
                sMax[st * SBM + m_lo] = mlo;
                sMax[st * SBM + m_hi] = mhi;
            }
        }
        __syncthreads();
        if (tid < SBM) {
            const int qr = qbase + tid;
            if (qr < nrows) {
                const int vis = pos0 + qr;
#pragma unroll
                for (int st = 0; st < 8; ++st) {
                    if (tile * SBN + st * 8 <= vis) {
                        const float mxl = sMax[st * SBM + tid];
                        tmax[(size_t)qr * ntile_max + tile * 8 + st] = nemo::sortable_key(mxl);
                    }
                }
            }
        }
        __syncthreads();
        if (tile + 1 < tile_end) {
            ty_cp_async_wait<0>();
            __syncthreads();
        }
        buf ^= 1;
    }
}

// Lossless union-tile rescorer: packs 8 surviving 8-key tiles (= 64 keys) per
// iteration for a query block of SBM rows and runs the identical MXFP8 MMA
// arithmetic as k_nemo_score_prefill, writing scores only for (row, tile) pairs
// whose bit is set in union_masks.
__host__ __device__ __forceinline__ size_t rescore_union_smem(int sbm) {
    return (size_t)IdxHeads * sbm * SROW + (size_t)2 * SBN * SROW + (size_t)2 * SBN * 8;
}

template <int SBM>
__global__ __launch_bounds__(SNT) void k_nemo_rescore_union(
    const uint8_t *__restrict__ q_fp8, const float *__restrict__ scaled_w,
    const uint8_t *__restrict__ index_base, const int *__restrict__ union_tiles,
    const uint64_t *__restrict__ union_masks, const int *__restrict__ union_cnt, int nrows,
    int pos0, int max_vis, int n_tiles, int chunks, float *__restrict__ scores, int score_stride) {
    constexpr int SNWM = SBM / 16;
    constexpr int SNWN = SNT / 32 / SNWM;
    constexpr int SWM = SBM / SNWM;
    constexpr int SWN = SBN / SNWN;
    constexpr int SNI = SWN / 8;
    const int qb = blockIdx.x;
    const int ucnt = union_cnt[qb];
    const int ugroups = (ucnt + 7) >> 3;
    if (ugroups <= 0) return;
    const int chunk = blockIdx.y;
    const int g_per = (ugroups + chunks - 1) / chunks;
    const int g_start = chunk * g_per;
    const int g_end = min(ugroups, g_start + g_per);
    if (g_start >= g_end) return;

    const int *utiles = union_tiles + (size_t)qb * n_tiles;
    const uint64_t *umasks = union_masks + (size_t)qb * n_tiles;

    extern __shared__ __align__(16) unsigned char smem[];
    uint8_t *sQ = smem;
    uint8_t *sB = sQ + (size_t)IdxHeads * SBM * SROW;
    uint8_t *sBs = sB + (size_t)2 * SBN * SROW;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
    const int wm = warp / SNWN, wn = warp % SNWN;
    const int qbase = qb * SBM;

    for (int i = 0; i < IdxHeads * SBM * 8 / SNT; ++i) {
        const int idx = i * SNT + tid;
        const int q = idx >> 5;
        const int rem = idx & 31;
        const int h = rem >> 3;
        const int ch = rem & 7;
        const int qr = qbase + q;
        const bool ok = qr < nrows;
        const uint8_t *src =
            q_fp8 + (size_t)(ok ? qr : 0) * (IdxHeads * IdxD) + h * IdxD + ch * 16;
        ty_cp_async_16(&sQ[(size_t)(h * SBM + q) * SROW + ch * 16], src, ok);
    }
    ty_cp_async_commit();

    auto load_group = [&](int g, int buf) {
        uint8_t *dstB = sB + (size_t)buf * SBN * SROW;
        uint8_t *dstS = sBs + (size_t)buf * SBN * 8;
        for (int i = 0; i < SBN * 32 / SNT; ++i) {
            const int idx = i * SNT + tid;
            const int r = idx >> 5;
            const int ch = idx & 31;
            const int ui = (g << 3) + (r >> 3);
            const int pos = ui < ucnt ? ((utiles[ui] << 3) + (r & 7)) : max_vis;
            const bool ok = pos < max_vis;
            const int use = ok ? pos : 0;
            ty_cp_async_4(&dstB[(size_t)r * SROW + ch * 4],
                          index_base + (size_t)use * 132 + ch * 4, ok);
        }
        if (tid < SBN) {
            uint32_t code = 127u;
            const int ui = (g << 3) + (tid >> 3);
            const int pos = ui < ucnt ? ((utiles[ui] << 3) + (tid & 7)) : max_vis;
            if (pos < max_vis) {
                const float ks =
                    *reinterpret_cast<const float *>(index_base + (size_t)pos * 132 + 128);
                if (ks != 0.f) {
                    const uint32_t bits = __float_as_uint(ks);
                    const uint32_t e = (bits >> 23) & 0xffu;
                    if (e >= 1u && e <= 254u) code = e;
                }
            }
            const uint32_t packed = code | (code << 8) | (code << 16) | (code << 24);
            *reinterpret_cast<uint32_t *>(&dstS[tid * 8]) = packed;
        }
    };

    ty_cp_async_wait<0>();
    __syncthreads();
    load_group(g_start, 0);
    ty_cp_async_commit();
    ty_cp_async_wait<0>();
    __syncthreads();

    const int m_lo = wm * SWM + gid;
    const int m_hi = m_lo + 8;
    const int qrow_lo = qbase + m_lo;
    const int qrow_hi = qbase + m_hi;
    const int vis_lo = qrow_lo < nrows ? pos0 + qrow_lo + 1 : 0;
    const int vis_hi = qrow_hi < nrows ? pos0 + qrow_hi + 1 : 0;
    const uint64_t bit_lo = 1ull << m_lo;
    const uint64_t bit_hi = 1ull << m_hi;

    int buf = 0;
    for (int g = g_start; g < g_end; ++g) {
        if (g + 1 < g_end) {
            load_group(g + 1, buf ^ 1);
            ty_cp_async_commit();
        }
        const uint8_t *Ab = sQ;
        const uint8_t *Bb = sB + (size_t)buf * SBN * SROW;
        const uint8_t *Bs = sBs + (size_t)buf * SBN * 8;
        float acc[IdxHeads][SNI][4];
#pragma unroll
        for (int h = 0; h < IdxHeads; ++h)
#pragma unroll
            for (int ni = 0; ni < SNI; ++ni)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[h][ni][q] = 0.f;
        const uint32_t sfa = 0x7f7f7f7fu;
        uint32_t sfb[SNI];
#pragma unroll
        for (int ni = 0; ni < SNI; ++ni) {
            const int c0 = wn * SWN + ni * 8 + gid;
            sfb[ni] = (tig == 0) ? *reinterpret_cast<const uint32_t *>(&Bs[c0 * 8]) : 0u;
        }
        auto run_kb = [&](int kb, auto bid_tag) {
            constexpr int BID = decltype(bid_tag)::value;
            uint32_t bf[SNI][2];
#pragma unroll
            for (int ni = 0; ni < SNI; ++ni) {
                const int c0 = wn * SWN + ni * 8 + gid;
                bf[ni][0] =
                    *reinterpret_cast<const uint32_t *>(&Bb[(size_t)c0 * SROW + kb + tig * 4]);
                bf[ni][1] =
                    *reinterpret_cast<const uint32_t *>(&Bb[(size_t)c0 * SROW + kb + 16 + tig * 4]);
            }
#pragma unroll
            for (int h = 0; h < IdxHeads; ++h) {
                uint32_t af[4];
                af[0] = *reinterpret_cast<const uint32_t *>(
                    &Ab[(size_t)(h * SBM + m_lo) * SROW + kb + tig * 4]);
                af[1] = *reinterpret_cast<const uint32_t *>(
                    &Ab[(size_t)(h * SBM + m_hi) * SROW + kb + tig * 4]);
                af[2] = *reinterpret_cast<const uint32_t *>(
                    &Ab[(size_t)(h * SBM + m_lo) * SROW + kb + 16 + tig * 4]);
                af[3] = *reinterpret_cast<const uint32_t *>(
                    &Ab[(size_t)(h * SBM + m_hi) * SROW + kb + 16 + tig * 4]);
#pragma unroll
                for (int ni = 0; ni < SNI; ++ni) {
                    const uint32_t bv[2] = {bf[ni][0], bf[ni][1]};
                    nemo::mma_m16n8k32_mxfp8<BID>(acc[h][ni], af, bv, sfa, sfb[ni]);
                }
            }
        };
        run_kb(0, std::integral_constant<int, 0>{});
        run_kb(32, std::integral_constant<int, 1>{});
        run_kb(64, std::integral_constant<int, 2>{});
        run_kb(96, std::integral_constant<int, 3>{});
        float score_acc[SNI][4];
#pragma unroll
        for (int ni = 0; ni < SNI; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) score_acc[ni][q] = 0.f;
#pragma unroll
        for (int h = 0; h < IdxHeads; ++h) {
            const float w_lo = qrow_lo < nrows ? scaled_w[(size_t)qrow_lo * IdxHeads + h] : 0.f;
            const float w_hi = qrow_hi < nrows ? scaled_w[(size_t)qrow_hi * IdxHeads + h] : 0.f;
#pragma unroll
            for (int ni = 0; ni < SNI; ++ni) {
                score_acc[ni][0] = fmaf(fmaxf(acc[h][ni][0], 0.f), w_lo, score_acc[ni][0]);
                score_acc[ni][1] = fmaf(fmaxf(acc[h][ni][1], 0.f), w_lo, score_acc[ni][1]);
                score_acc[ni][2] = fmaf(fmaxf(acc[h][ni][2], 0.f), w_hi, score_acc[ni][2]);
                score_acc[ni][3] = fmaf(fmaxf(acc[h][ni][3], 0.f), w_hi, score_acc[ni][3]);
            }
        }
#pragma unroll
        for (int ni = 0; ni < SNI; ++ni) {
            const int st = wn * SNI + ni;
            const int ui = (g << 3) + st;
            if (ui >= ucnt) continue;
            const int tid8 = utiles[ui];
            const uint64_t rmask = umasks[tid8];
            const int pos0c = (tid8 << 3) + 2 * tig;
            const bool need_lo = (qrow_lo < nrows) && ((rmask & bit_lo) != 0ull);
            const bool need_hi = (qrow_hi < nrows) && ((rmask & bit_hi) != 0ull);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int pos = pos0c + j;
                if (need_lo && pos < vis_lo)
                    scores[(size_t)qrow_lo * score_stride + pos] = score_acc[ni][j];
                if (need_hi && pos < vis_hi)
                    scores[(size_t)qrow_hi * score_stride + pos] = score_acc[ni][2 + j];
            }
        }
        if (g + 1 < g_end) {
            ty_cp_async_wait<0>();
            __syncthreads();
        }
        buf ^= 1;
    }
}

// Attention tile helpers: 16 query heads x TileKeys=64 keys, D=256.
constexpr int AttnD = 256;
constexpr int AttnQRow = AttnD + 8; // padded bf16 row (264)
constexpr int AttnKRow = AttnD + 8;
constexpr int AttnP = TileKeys + 8; // 72
constexpr int AttnNT = 128;         // 4 warps

__host__ __device__ __forceinline__ size_t attn_smem_bytes() {
    return (size_t)16 * AttnQRow * 2 + (size_t)TileKeys * AttnKRow * 2 * 2 +
           (size_t)16 * AttnP * 2 + (size_t)16 * TileKeys * 4 + (size_t)TileKeys * 4 +
           (size_t)16 * 4 * 5;
}

struct AttnSmem {
    bf16 *q;      // [16][AttnQRow]
    bf16 *k;      // [TileKeys][AttnKRow]
    bf16 *v;      // [TileKeys][AttnKRow]
    bf16 *p;      // [16][AttnP]
    float *scores; // [16][TileKeys]
    int *pos;     // [TileKeys]
    float *m;     // [16]
    float *l;     // [16]
    float *rescale; // [16]
};

__device__ __forceinline__ AttnSmem attn_smem(unsigned char *raw) {
    AttnSmem s;
    s.q = (bf16 *)raw;
    s.k = s.q + 16 * AttnQRow;
    s.v = s.k + TileKeys * AttnKRow;
    s.p = s.v + TileKeys * AttnKRow;
    s.scores = (float *)(s.p + 16 * AttnP);
    s.pos = (int *)(s.scores + 16 * TileKeys);
    s.m = (float *)(s.pos + TileKeys);
    s.l = s.m + 16;
    s.rescale = s.l + 16;
    return s;
}

__device__ __forceinline__ void load_kv_tile_fp8(const AttnSmem &s, const uint8_t *cache,
                                                 long long slot_bytes, int slot,
                                                 int nt) {
    const int tid = threadIdx.x;
    const int row = tid >> 1;
    const int half = tid & 1; // 0: K, 1: V
    const uint8_t *base = cache + (size_t)slot * (size_t)slot_bytes;
    bf16 *dstbase = (half == 0 ? s.k : s.v) + (size_t)row * AttnKRow;
    const int p = (row < nt) ? s.pos[row] : -1;
    const uint4 zero = make_uint4(0, 0, 0, 0);
    if (p < 0) {
        for (int c = 0; c < 32; ++c)
            *reinterpret_cast<uint4 *>(dstbase + c * 8) = zero;
        return;
    }
    const uint8_t *rp = base + (size_t)p * 528;
    const int row_off = half * 256;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const float scale =
            *reinterpret_cast<const float *>(rp + 512 + (half * 2 + g) * 4);
        const uint8_t *src = rp + row_off + g * 128;
        bf16 *dst = dstbase + g * 128;
#pragma unroll
        for (int ch = 0; ch < 8; ++ch) {
            const uint4 raw = *reinterpret_cast<const uint4 *>(src + ch * 16);
            const uint32_t wv[4] = {raw.x, raw.y, raw.z, raw.w};
            uint32_t outw[8];
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const float2 lo = nemo::fp8x2_to_f32((uint16_t)(wv[wi] & 0xffffu));
                const float2 hi = nemo::fp8x2_to_f32((uint16_t)(wv[wi] >> 16));
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(lo.x * scale, lo.y * scale);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(hi.x * scale, hi.y * scale);
                outw[2 * wi] = *reinterpret_cast<const uint32_t *>(&p0);
                outw[2 * wi + 1] = *reinterpret_cast<const uint32_t *>(&p1);
            }
            *reinterpret_cast<uint4 *>(dst + ch * 16) =
                *reinterpret_cast<const uint4 *>(outw);
            *reinterpret_cast<uint4 *>(dst + ch * 16 + 8) =
                *reinterpret_cast<const uint4 *>(outw + 4);
        }
    }
}

__device__ __forceinline__ void load_kv_tile_bf16(const AttnSmem &s, const bf16 *k_cache,
                                                  const bf16 *v_cache, long long slot_bytes,
                                                  int slot, int nt) {
    const int tid = threadIdx.x;
    const bf16 *kb = k_cache + ((size_t)slot * (size_t)slot_bytes) / 2;
    const bf16 *vb = v_cache + ((size_t)slot * (size_t)slot_bytes) / 2;
    // Each row is 256 bf16 = 512 B; copy in 16-byte chunks through 64 rows.
    // A -1 selection row (padding past the valid positions) must be zeroed, not
    // loaded: reading row -1 would walk before the slot's bank.
    for (int e = tid; e < TileKeys * 32; e += AttnNT) {
        const int row = e >> 5, ch = e & 31;
        const int p = s.pos[row];
        const bool ok = row < nt && p >= 0;
        const int src_row = ok ? p : 0;
        ty_cp_async_16(&s.k[(size_t)row * AttnKRow + ch * 8],
                       kb + (size_t)src_row * AttnD + ch * 8, ok);
        ty_cp_async_16(&s.v[(size_t)row * AttnKRow + ch * 8],
                       vb + (size_t)src_row * AttnD + ch * 8, ok);
    }
    ty_cp_async_commit();
    ty_cp_async_wait<0>();
}

__device__ __forceinline__ void attn_qk(const AttnSmem &s) {
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int key_base = warp * 16;
    float sc[2][4] = {};
    for (int kk = 0; kk < AttnD / 16; ++kk) {
        uint32_t af[4];
        ty_ldmatrix_x4(af[0], af[1], af[2], af[3],
                       s.q + (size_t)(lane & 15) * AttnQRow + kk * 16 + (lane >> 4) * 8);
        uint32_t bf[4];
        const int row = key_base + (lane & 7) + ((lane >> 4) << 3);
        const int col = kk * 16 + ((lane >> 3) & 1) * 8;
        ty_ldmatrix_x4(bf[0], bf[1], bf[2], bf[3], s.k + (size_t)row * AttnKRow + col);
        const uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        ty_mma_m16n8k16_bf16(sc[0], af, b0[0], b0[1]);
        ty_mma_m16n8k16_bf16(sc[1], af, b1[0], b1[1]);
    }
    const float scale_log2 = (1.f / 16.f) * 1.4426950408889634f;
    const int r0 = gid, r1 = gid + 8;
    for (int j = 0; j < 2; ++j) {
        const int kc = key_base + j * 8 + 2 * tig;
        for (int e = 0; e < 2; ++e) {
            const int key = kc + e;
            const bool ok = s.pos[key] >= 0;
            s.scores[r0 * TileKeys + key] = ok ? sc[j][e] * scale_log2 : -CUDART_INF_F;
            s.scores[r1 * TileKeys + key] = ok ? sc[j][2 + e] * scale_log2 : -CUDART_INF_F;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void attn_softmax_prefill(AttnSmem &s) {
    const int tid = threadIdx.x;
    if (tid < 16) {
        const int h = tid;
        float old_m = s.m[h], old_l = s.l[h];
        float mx = -CUDART_INF_F;
        for (int k = 0; k < TileKeys; ++k) {
            if (s.pos[k] >= 0) mx = fmaxf(mx, s.scores[h * TileKeys + k]);
        }
        if (mx == -CUDART_INF_F) {
            for (int k = 0; k < TileKeys; ++k) s.p[h * AttnP + k] = __float2bfloat16_rn(0.f);
            s.m[h] = old_m;
            s.l[h] = old_l;
            s.rescale[h] = 1.f;
        } else {
            const float mn = fmaxf(old_m, mx);
            const float resc = (old_m == -CUDART_INF_F) ? 0.f : exp2f(old_m - mn);
            float ls = 0.f;
            for (int k = 0; k < TileKeys; ++k) {
                const float sv = (s.pos[k] >= 0) ? s.scores[h * TileKeys + k] : -CUDART_INF_F;
                const float p = exp2f(sv - mn);
                s.p[h * AttnP + k] = __float2bfloat16_rn(p);
                if (s.pos[k] >= 0) ls += p;
            }
            s.m[h] = mn;
            s.l[h] = old_l * resc + ls;
            s.rescale[h] = resc;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void attn_pv(AttnSmem &s, float (&o)[8][4]) {
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const float f_lo = s.rescale[gid];
    const float f_hi = s.rescale[gid + 8];
    for (int t = 0; t < 8; ++t) {
        o[t][0] *= f_lo;
        o[t][1] *= f_lo;
        o[t][2] *= f_hi;
        o[t][3] *= f_hi;
    }
    const int mi = lane >> 3;
    for (int kk = 0; kk < TileKeys / 16; ++kk) {
        uint32_t pa[4];
        ty_ldmatrix_x4(pa[0], pa[1], pa[2], pa[3],
                       s.p + (size_t)(lane & 15) * AttnP + kk * 16 + (lane >> 4) * 8);
        for (int t = 0; t < 4; ++t) {
            uint32_t b0, b1, b2, b3;
            const int r = kk * 16 + (mi & 1) * 8 + (lane & 7);
            const int ch = warp * 8 + t * 2 + (mi >> 1);
            ty_ldmatrix_x4_trans(b0, b1, b2, b3, s.v + (size_t)r * AttnKRow + ch * 8);
            ty_mma_m16n8k16_bf16(o[2 * t], pa, b0, b1);
            ty_mma_m16n8k16_bf16(o[2 * t + 1], pa, b2, b3);
        }
    }
    __syncthreads();
}

// ---------------------------------------------------------------- prefill union

// A block owns UR adjacent query rows.  Neighbouring rows select mostly the
// same positions, so the block walks the union of their selections once in
// position order, 32 keys at a time, loading each key row once; each warp owns
// one token's 16 query heads and compacts that token's selected entries out of
// the union tile before QK/PV.  k_nemo_union_pos builds each group's sorted union
// from the sorted selections.
constexpr int UR = 8;
constexpr int UKT = 32;
constexpr int UD = AttnD;
constexpr int UThreads = UR * 32;

__device__ __forceinline__ int uoff(int row, int chunk) {
    return row * UD + ((chunk ^ (row & 7)) << 3);
}

__device__ __forceinline__ unsigned upack(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<unsigned *>(&v);
}

__global__ void k_nemo_union_pos(const int *__restrict__ selected, int rows, int idx_width,
                                 int *__restrict__ upos, int *__restrict__ ucount,
                                 int group_stride) {
    const int g = blockIdx.x;
    const int lane = threadIdx.x;
    const int r0 = g * UR;
    int idx = 0;
    int head = INT_MAX;
    if (lane < UR) {
        const int row = r0 + lane;
        if (row < rows) {
            const int v = selected[(size_t)row * idx_width];
            head = v >= 0 ? v : INT_MAX;
        }
    }
    int *out = upos + (size_t)g * group_stride;
    int n = 0;
    for (;;) {
        int mn = head;
        mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, 1));
        mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, 2));
        mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, 4));
        mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, 8));
        mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, 16));
        if (mn == INT_MAX) break;
        if (lane == 0) out[n] = mn;
        ++n;
        if (lane < UR && head == mn) {
            ++idx;
            const int row = r0 + lane;
            int v = -1;
            if (row < rows && idx < idx_width) {
                v = selected[(size_t)row * idx_width + idx];
            }
            head = v >= 0 ? v : INT_MAX;
        }
    }
    if (lane == 0) ucount[g] = n;
}

__host__ __device__ __forceinline__ size_t union_smem_bytes() {
    return ((size_t)2 * UKT * UD * sizeof(bf16) + (size_t)UKT * 4 + (size_t)UR * UKT * 4 + 255) &
           ~(size_t)15;
}

template <bool FP8>
__global__ __launch_bounds__(UThreads) void k_nemo_attn_union(
    const bf16 *__restrict__ q, const void *__restrict__ kv, const void *__restrict__ k_bank,
    const void *__restrict__ v_bank, long long slot_bytes, int slot,
    const int *__restrict__ selected, const int *__restrict__ upos,
    const int *__restrict__ ucount, int group_stride, bf16 *__restrict__ out, int rows,
    int idx_width) {
    extern __shared__ __align__(16) unsigned char smem[];
    bf16 *sK = (bf16 *)smem;
    bf16 *sV = sK + UKT * UD;
    int *sPos = (int *)(sV + UKT * UD);
    int *sLst = sPos + UKT;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid = lane >> 2;
    const int q4 = lane & 3;
    const int g = blockIdx.x;
    const int r0 = g * UR;
    const int row = r0 + warp;
    const bool active = row < rows;
    const int srow = active ? row : rows - 1;
    const int n = ucount[g];
    const int ntiles = (n + UKT - 1) / UKT;
    const int *up = upos + (size_t)g * group_stride;

    // Q fragments: 16 heads of this warp's token as m16 rows.
    const bf16 *qa = q + ((size_t)srow * 16 + gid) * UD;
    const bf16 *qb = q + ((size_t)srow * 16 + gid + 8) * UD;
    unsigned qf[16][4];
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        const int col = kk * 16 + 2 * q4;
        qf[kk][0] = *reinterpret_cast<const unsigned *>(qa + col);
        qf[kk][1] = *reinterpret_cast<const unsigned *>(qb + col);
        qf[kk][2] = *reinterpret_cast<const unsigned *>(qa + col + 8);
        qf[kk][3] = *reinterpret_cast<const unsigned *>(qb + col + 8);
    }

    float o[32][4];
#pragma unroll
    for (int d = 0; d < 32; ++d)
#pragma unroll
        for (int e = 0; e < 4; ++e) o[d][e] = 0.f;
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.f, l1 = 0.f;

    const uint8_t *kvslot = (const uint8_t *)kv + (size_t)slot * (size_t)slot_bytes;
    const bf16 *kb = (const bf16 *)k_bank + ((size_t)slot * (size_t)slot_bytes) / 2;
    const bf16 *vb = (const bf16 *)v_bank + ((size_t)slot * (size_t)slot_bytes) / 2;
    int sel_ptr = 0;
    const float scale_log2 = (1.f / 16.f) * 1.4426950408889634f;

    for (int tile = 0; tile < ntiles; ++tile) {
        if (tid < UKT) {
            const int e = tile * UKT + tid;
            sPos[tid] = e < n ? up[e] : -1;
        }
        __syncthreads();

        if constexpr (FP8) {
            for (int it = 0; it < UKT / UR; ++it) {
                const int r = warp * (UKT / UR) + it;
                const int p = sPos[r];
                const bool ok = p >= 0;
                const size_t roff = (size_t)(ok ? p : 0) * 528;
                const uint4 raw = ok ? *reinterpret_cast<const uint4 *>(kvslot + roff + lane * 16)
                                     : make_uint4(0, 0, 0, 0);
                const bool isv = lane >= 16;
                const int l = lane & 15;
                const int blk = l >> 3;
                const float sc = ok ? *reinterpret_cast<const float *>(
                                           kvslot + roff + 512 + (isv ? 8 : 0) + blk * 4)
                                    : 0.f;
                const uint32_t wv[4] = {raw.x, raw.y, raw.z, raw.w};
                uint32_t outw[8];
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const float2 lo = nemo::fp8x2_to_f32((uint16_t)(wv[wi] & 0xffffu));
                    const float2 hi = nemo::fp8x2_to_f32((uint16_t)(wv[wi] >> 16));
                    const __nv_bfloat162 p0 = __floats2bfloat162_rn(lo.x * sc, lo.y * sc);
                    const __nv_bfloat162 p1 = __floats2bfloat162_rn(hi.x * sc, hi.y * sc);
                    outw[2 * wi] = *reinterpret_cast<const uint32_t *>(&p0);
                    outw[2 * wi + 1] = *reinterpret_cast<const uint32_t *>(&p1);
                }
                bf16 *base = isv ? sV : sK;
                *reinterpret_cast<uint4 *>(base + uoff(r, 2 * l)) =
                    *reinterpret_cast<const uint4 *>(outw);
                *reinterpret_cast<uint4 *>(base + uoff(r, 2 * l + 1)) =
                    *reinterpret_cast<const uint4 *>(outw + 4);
            }
            __syncthreads();
        } else {
            for (int it = 0; it < UKT / UR; ++it) {
                const int r = warp * (UKT / UR) + it;
                const int p = sPos[r];
                const bool ok = p >= 0;
                const int sp = ok ? p : 0;
                ty_cp_async_16(sK + uoff(r, lane), kb + (size_t)sp * UD + lane * 8, ok);
                ty_cp_async_16(sV + uoff(r, lane), vb + (size_t)sp * UD + lane * 8, ok);
            }
            ty_cp_async_commit();
            ty_cp_async_wait<0>();
            __syncthreads();
        }

        if (active) {
            // Which entries of this union tile are in this row's selected list?
            const int u = sPos[lane];
            int selv = INT_MAX;
            if (sel_ptr + lane < idx_width) {
                const int sv = selected[(size_t)srow * idx_width + sel_ptr + lane];
                if (sv >= 0) selv = sv;
            }
            bool found = false;
            int lo = 0, hi = 32;
#pragma unroll
            for (int it = 0; it < 6; ++it) {
                int mid = (lo + hi) >> 1;
                if (mid > 31) mid = 31;
                const int val = __shfl_sync(0xffffffffu, selv, mid);
                if (lo < hi) {
                    if (u >= 0 && val < u) lo = mid + 1;
                    else hi = mid;
                }
            }
            {
                const int idx = lo < 32 ? lo : 0;
                const int val = __shfl_sync(0xffffffffu, selv, idx);
                if (u >= 0 && lo < 32) found = val == u;
            }
            const unsigned mask = __ballot_sync(0xffffffffu, found);
            const int c = __popc(mask);
            sel_ptr += c;
            int *lst = sLst + warp * UKT;
            const bool sel_l = (mask >> lane) & 1u;
            if (sel_l) lst[__popc(mask & ((1u << lane) - 1u))] = lane;
            __syncwarp();

            if (c > 0) {
                const int nj = (c + 7) >> 3;
                const int nk2 = (c + 15) >> 4;
                int krow[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int sl = 8 * j + (lane & 7);
                    krow[j] = sl < c ? lst[sl] : 0;
                }
                float sc[4][4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) sc[j][e] = 0.f;
#pragma unroll
                for (int kk2 = 0; kk2 < 8; ++kk2) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (j < nj) {
                            unsigned b0, b1, b2, b3;
                            const int ch = 4 * kk2 + (lane >> 3);
                            ty_ldmatrix_x4(b0, b1, b2, b3, sK + uoff(krow[j], ch));
                            ty_mma_m16n8k16_bf16(sc[j], qf[2 * kk2], b0, b1);
                            ty_mma_m16n8k16_bf16(sc[j], qf[2 * kk2 + 1], b2, b3);
                        }
                    }
                }
                float mx0 = -CUDART_INF_F, mx1 = -CUDART_INF_F;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int sl = 8 * j + 2 * q4 + e;
                        const bool ok = sl < c;
                        const float s0 = ok ? sc[j][e] * scale_log2 : -CUDART_INF_F;
                        const float s1 = ok ? sc[j][2 + e] * scale_log2 : -CUDART_INF_F;
                        sc[j][e] = s0;
                        sc[j][2 + e] = s1;
                        mx0 = fmaxf(mx0, s0);
                        mx1 = fmaxf(mx1, s1);
                    }
                }
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
                const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
                const float mu0 = (mn0 == -CUDART_INF_F) ? 0.f : mn0;
                const float mu1 = (mn1 == -CUDART_INF_F) ? 0.f : mn1;
                const float csc0 = exp2f(m0 - mu0), csc1 = exp2f(m1 - mu1);
                m0 = mn0;
                m1 = mn1;
                float ls0 = 0.f, ls1 = 0.f;
                unsigned pa[2][4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float p0 = exp2f(sc[j][0] - mu0);
                    const float p1 = exp2f(sc[j][1] - mu0);
                    const float p2 = exp2f(sc[j][2] - mu1);
                    const float p3 = exp2f(sc[j][3] - mu1);
                    ls0 += p0 + p1;
                    ls1 += p2 + p3;
                    const unsigned lo = upack(p0, p1);
                    const unsigned hi = upack(p2, p3);
                    pa[j >> 1][(j & 1) * 2 + 0] = lo;
                    pa[j >> 1][(j & 1) * 2 + 1] = hi;
                }
                l0 = l0 * csc0 + ls0;
                l1 = l1 * csc1 + ls1;
#pragma unroll
                for (int d = 0; d < 32; ++d) {
                    o[d][0] *= csc0;
                    o[d][1] *= csc0;
                    o[d][2] *= csc1;
                    o[d][3] *= csc1;
                }
#pragma unroll
                for (int j2 = 0; j2 < 2; ++j2) {
                    if (j2 < nk2) {
                        const int mi = lane >> 3;
                        const int sl = 16 * j2 + (mi & 1) * 8 + (lane & 7);
                        const int vrow = sl < c ? lst[sl] : 0;
#pragma unroll
                        for (int d = 0; d < 32; d += 2) {
                            unsigned b0, b1, b2, b3;
                            const int ch = d + (mi >> 1);
                            ty_ldmatrix_x4_trans(b0, b1, b2, b3, sV + uoff(vrow, ch));
                            ty_mma_m16n8k16_bf16(o[d], pa[j2], b0, b1);
                            ty_mma_m16n8k16_bf16(o[d + 1], pa[j2], b2, b3);
                        }
                    }
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    if (active) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
        l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
        const float i0 = l0 > 0.f ? 1.f / l0 : 0.f;
        const float i1 = l1 > 0.f ? 1.f / l1 : 0.f;
        bf16 *oa = out + ((size_t)srow * 16 + gid) * UD;
        bf16 *ob = out + ((size_t)srow * 16 + gid + 8) * UD;
#pragma unroll
        for (int d = 0; d < 32; ++d) {
            const __nv_bfloat162 v0 = __floats2bfloat162_rn(o[d][0] * i0, o[d][1] * i0);
            const __nv_bfloat162 v1 = __floats2bfloat162_rn(o[d][2] * i1, o[d][3] * i1);
            *reinterpret_cast<__nv_bfloat162 *>(oa + 8 * d + 2 * q4) = v0;
            *reinterpret_cast<__nv_bfloat162 *>(ob + 8 * d + 2 * q4) = v1;
        }
    }
}
__device__ __forceinline__ void attn_store_prefill(const AttnSmem &s, float (&o)[8][4],
                                                   bf16 *out, int row) {
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const float inv_lo = s.l[gid] > 0.f ? 1.f / s.l[gid] : 0.f;
    const float inv_hi = s.l[gid + 8] > 0.f ? 1.f / s.l[gid + 8] : 0.f;
    const int h_lo = gid, h_hi = gid + 8;
    for (int t = 0; t < 8; ++t) {
        const int dim = warp * 64 + t * 8 + 2 * tig;
        *reinterpret_cast<__nv_bfloat162 *>(out + ((size_t)row * 16 + h_lo) * AttnD + dim) =
            __floats2bfloat162_rn(o[t][0] * inv_lo, o[t][1] * inv_lo);
        *reinterpret_cast<__nv_bfloat162 *>(out + ((size_t)row * 16 + h_hi) * AttnD + dim) =
            __floats2bfloat162_rn(o[t][2] * inv_hi, o[t][3] * inv_hi);
    }
}
__global__ __launch_bounds__(AttnNT) void k_nemo_attn_prefill_row(
    const bf16 *__restrict__ q, const void *__restrict__ kv_cache,
    const void *__restrict__ k_cache, const void *__restrict__ v_cache, long long slot_bytes,
    const int *__restrict__ selected, bf16 *__restrict__ out, int rows, int idx_width, int fp8_kv,
    int slot) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ __align__(16) unsigned char raw[];
    AttnSmem s = attn_smem(raw);
    __shared__ int red[4];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bf16 *qrow = q + (size_t)row * 16 * AttnD;
    for (int e = tid; e < 16 * 32; e += AttnNT) {
        const int h = e >> 5, ch = e & 31;
        ty_cp_async_16(&s.q[(size_t)h * AttnQRow + ch * 8], qrow + (size_t)h * AttnD + ch * 8, true);
    }
    ty_cp_async_commit();
    ty_cp_async_wait<0>();
    if (tid < 16) {
        s.m[tid] = -CUDART_INF_F;
        s.l[tid] = 0.f;
    }
    int cnt = 0;
    for (int e = tid; e < idx_width; e += AttnNT)
        if (selected[(size_t)row * idx_width + e] >= 0) ++cnt;
    for (int o = 16; o > 0; o >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, o);
    if (lane == 0) red[warp] = cnt;
    __syncthreads();
    int nvalid = red[0] + red[1] + red[2] + red[3];
    float o[8][4];
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int d = 0; d < 4; ++d) o[t][d] = 0.f;
    for (int t0 = 0; t0 < nvalid; t0 += TileKeys) {
        if (tid < TileKeys) {
            const int e = t0 + tid;
            s.pos[tid] = e < nvalid ? selected[(size_t)row * idx_width + e] : -1;
        }
        __syncthreads();
        const int nt = min(TileKeys, nvalid - t0);
        if (fp8_kv)
            load_kv_tile_fp8(s, (const uint8_t *)kv_cache, slot_bytes, slot, nt);
        else
            load_kv_tile_bf16(s, (const bf16 *)k_cache, (const bf16 *)v_cache, slot_bytes, slot, nt);
        __syncthreads();
        attn_qk(s);
        attn_softmax_prefill(s);
        attn_pv(s, o);
    }
    attn_store_prefill(s, o, out, row);
}

} // namespace

template <int SBM, bool WriteScores>
static int launch_score_prefill(const uint8_t *q_fp8, const float *scaled_w,
                                const uint8_t *index_base, float *scores, int *tmax, int nrows,
                                int pos0, int max_vis, int ntiles, int score_stride,
                                int ntile_max, void *stream) {
    const int qblocks = (nrows + SBM - 1) / SBM;
    const int chunks = min((96 + qblocks - 1) / qblocks, ntiles);
    const int chunk_tiles = (ntiles + chunks - 1) / chunks;
    const size_t smem = score_prefill_smem(SBM);
    static bool attr = false;
    if (!attr) {
        TY_CHECK(cudaFuncSetAttribute(k_nemo_score_prefill<SBM, WriteScores>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr = true;
    }
    k_nemo_score_prefill<SBM, WriteScores><<<dim3(qblocks, chunks), SNT, smem, (cudaStream_t)stream>>>(
        q_fp8, scaled_w, index_base, scores, reinterpret_cast<unsigned *>(tmax), nrows, pos0,
        max_vis, ntiles, chunk_tiles, score_stride, ntile_max);
    return (int)cudaGetLastError();
}

template <int SBM>
static int launch_rescore_union(const uint8_t *q_fp8, const float *scaled_w,
                                const uint8_t *index_base, const int *union_tiles,
                                const uint64_t *union_masks, const int *union_cnt, int nrows,
                                int pos0, int max_vis, int n_tiles, float *scores,
                                int score_stride, void *stream) {
    const int qblocks = (nrows + SBM - 1) / SBM;
    const int chunks = max(1, (96 + qblocks - 1) / qblocks);
    const size_t smem = rescore_union_smem(SBM);
    static bool attr = false;
    if (!attr) {
        TY_CHECK(cudaFuncSetAttribute(k_nemo_rescore_union<SBM>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr = true;
    }
    k_nemo_rescore_union<SBM><<<dim3(qblocks, chunks), SNT, smem, (cudaStream_t)stream>>>(
        q_fp8, scaled_w, index_base, union_tiles, union_masks, union_cnt, nrows, pos0, max_vis,
        n_tiles, chunks, scores, score_stride);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_score_prefill(const void *q_fp8, const float *scaled_w,
                                     const void *index_layer, long long index_slot_bytes, int slot,
                                     int pos0, int nrows, int max_vis, int ntiles,
                                     float *scores, int *tmax, int score_stride, int ntile_max,
                                     void *stream) {
    if (nrows <= 0 || ntiles <= 0) return 0;
    const uint8_t *index_base =
        (const uint8_t *)index_layer + (size_t)slot * (size_t)index_slot_bytes;
    // Near 1M positions a score batch is under 32 rows: a 64-row query tile would be half empty.
    const auto launch =
        nrows <= 32 ? launch_score_prefill<32, true> : launch_score_prefill<64, true>;
    return launch((const uint8_t *)q_fp8, scaled_w, index_base, scores, tmax, nrows, pos0, max_vis,
                  ntiles, score_stride, ntile_max, stream);
}

extern "C" int ty_nemo_score_prefill_tmax(const void *q_fp8, const float *scaled_w,
                                          const void *index_layer, long long index_slot_bytes,
                                          int slot, int pos0, int nrows, int max_vis, int ntiles,
                                          int *tmax, int ntile_max, void *stream) {
    if (nrows <= 0 || ntiles <= 0) return 0;
    const uint8_t *index_base =
        (const uint8_t *)index_layer + (size_t)slot * (size_t)index_slot_bytes;
    const auto launch =
        nrows <= 32 ? launch_score_prefill<32, false> : launch_score_prefill<64, false>;
    return launch((const uint8_t *)q_fp8, scaled_w, index_base, nullptr, tmax, nrows, pos0,
                  max_vis, ntiles, 0, ntile_max, stream);
}

extern "C" int ty_nemo_rescore_union(const void *q_fp8, const float *scaled_w,
                                     const void *index_layer, long long index_slot_bytes, int slot,
                                     int pos0, int nrows, int max_vis, const int *union_tiles,
                                     const void *union_masks, const int *union_cnt, int n_tiles,
                                     float *scores, int score_stride, void *stream) {
    if (nrows <= 0 || n_tiles <= 0) return 0;
    const uint8_t *index_base =
        (const uint8_t *)index_layer + (size_t)slot * (size_t)index_slot_bytes;
    return launch_rescore_union<32>((const uint8_t *)q_fp8, scaled_w, index_base, union_tiles,
                                    reinterpret_cast<const uint64_t *>(union_masks), union_cnt,
                                    nrows, pos0, max_vis, n_tiles, scores, score_stride, stream);
}

__global__ __launch_bounds__(AttnNT) void k_nemo_attn_decode_part(
    const bf16 *__restrict__ q, const void *__restrict__ kv_cache,
    const void *__restrict__ k_cache, const void *__restrict__ v_cache, long long slot_bytes,
    const int *__restrict__ slots, const int *__restrict__ selected, int rows, int idx_width,
    int chunks_per_row, int fp8_kv, float *__restrict__ partial, float *__restrict__ ml) {
    const int row = blockIdx.y, chunk = blockIdx.x;
    if (row >= rows || chunk >= chunks_per_row) return;
    extern __shared__ __align__(16) unsigned char raw[];
    AttnSmem s = attn_smem(raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int slot = slots[row];
    const bf16 *qrow = q + (size_t)row * 16 * AttnD;
    for (int e = tid; e < 16 * 32; e += AttnNT) {
        const int h = e >> 5, ch = e & 31;
        ty_cp_async_16(&s.q[(size_t)h * AttnQRow + ch * 8], qrow + (size_t)h * AttnD + ch * 8, true);
    }
    ty_cp_async_commit();
    ty_cp_async_wait<0>();
    if (tid < 16) {
        s.m[tid] = -CUDART_INF_F;
        s.l[tid] = 0.f;
    }
    if (tid < TileKeys) {
        const int e = chunk * TileKeys + tid;
        s.pos[tid] = e < idx_width ? selected[(size_t)row * idx_width + e] : -1;
    }
    const int any = __syncthreads_or(tid < TileKeys && s.pos[tid] >= 0);
    const size_t base_part = ((size_t)row * chunks_per_row + chunk) * 16 * AttnD;
    const size_t base_ml = ((size_t)row * chunks_per_row + chunk) * 16 * 2;
    if (!any) {
        for (int e = tid; e < 16 * AttnD; e += AttnNT) partial[base_part + e] = 0.f;
        if (tid < 16) {
            ml[base_ml + tid * 2] = -CUDART_INF_F;
            ml[base_ml + tid * 2 + 1] = 0.f;
        }
        return;
    }
    if (fp8_kv)
        load_kv_tile_fp8(s, (const uint8_t *)kv_cache, slot_bytes, slot, TileKeys);
    else
        load_kv_tile_bf16(s, (const bf16 *)k_cache, (const bf16 *)v_cache, slot_bytes, slot,
                          TileKeys);
    __syncthreads();
    attn_qk(s);
    attn_softmax_prefill(s);
    float o[8][4];
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int d = 0; d < 4; ++d) o[t][d] = 0.f;
    attn_pv(s, o);
    const int gid = lane >> 2, tig = lane & 3;
    const int h_lo = gid, h_hi = gid + 8;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int dim = warp * 64 + t * 8 + 2 * tig;
        partial[base_part + (size_t)h_lo * AttnD + dim] = o[t][0];
        partial[base_part + (size_t)h_lo * AttnD + dim + 1] = o[t][1];
        partial[base_part + (size_t)h_hi * AttnD + dim] = o[t][2];
        partial[base_part + (size_t)h_hi * AttnD + dim + 1] = o[t][3];
    }
    if (tid < 16) {
        ml[base_ml + tid * 2] = s.m[tid];
        ml[base_ml + tid * 2 + 1] = s.l[tid];
    }
}

__global__ __launch_bounds__(512) void k_nemo_attn_decode_combine(
    const float *__restrict__ partial, const float *__restrict__ ml, bf16 *__restrict__ out,
    int rows, int chunks_per_row) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x, h = tid >> 5, lane = tid & 31;
    if (h >= 16) return;
    const float *mlrow = ml + (size_t)row * chunks_per_row * 16 * 2;
    const float *prow = partial + (size_t)row * chunks_per_row * 16 * AttnD;
    float mg = -CUDART_INF_F;
    for (int c = 0; c < chunks_per_row; ++c) {
        const float m = mlrow[(c * 16 + h) * 2];
        const float l = mlrow[(c * 16 + h) * 2 + 1];
        if (l > 0.f && m > mg) mg = m;
    }
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float ltot = 0.f;
    if (mg != -CUDART_INF_F) {
        for (int c = 0; c < chunks_per_row; ++c) {
            const float m = mlrow[(c * 16 + h) * 2];
            const float l = mlrow[(c * 16 + h) * 2 + 1];
            if (l <= 0.f || m == -CUDART_INF_F) continue;
            const float w = exp2f(m - mg);
            ltot += l * w;
            const float *orow = prow + ((size_t)c * 16 + h) * AttnD + lane * 8;
#pragma unroll
            for (int d = 0; d < 8; ++d) acc[d] = fmaf(orow[d], w, acc[d]);
        }
    }
    const float inv = ltot > 0.f ? 1.f / ltot : 0.f;
    bf16 *dst = out + ((size_t)row * 16 + h) * AttnD + lane * 8;
#pragma unroll
    for (int d = 0; d < 8; ++d) dst[d] = __float2bfloat16_rn(acc[d] * inv);
}

extern "C" int ty_nemo_attention_prefill(const void *q, const void *kv, const void *k_bank,
                                         const void *v_bank, long long kv_slot_bytes, int slot,
                                         const int *selected, int rows, int idx_width,
                                         int fp8_kv, void *union_ws, void *out, void *stream) {
    if (rows <= 0) return 0;
    if (idx_width <= 0 || union_ws == nullptr) return -1;
    cudaStream_t st = (cudaStream_t)stream;
    // The tiny reference rounds P to BF16 against the row's maximum. With a single 64-key
    // window the row kernel does the same, so its goldens match exactly; the union's running
    // maximum is as accurate but rounds differently.
    if (idx_width <= 64) {
        const size_t row_smem = attn_smem_bytes();
        static bool row_attr = false;
        if (!row_attr) {
            TY_CHECK(cudaFuncSetAttribute(k_nemo_attn_prefill_row,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          (int)row_smem));
            row_attr = true;
        }
        k_nemo_attn_prefill_row<<<rows, AttnNT, row_smem, st>>>(
            (const bf16 *)q, kv, k_bank, v_bank, kv_slot_bytes, selected, (bf16 *)out, rows,
            idx_width, fp8_kv, slot);
        return (int)cudaGetLastError();
    }
    const int groups = (rows + UR - 1) / UR;
    const int stride = UR * idx_width;
    int *upos = (int *)union_ws;
    int *ucount = upos + (size_t)groups * stride;
    const size_t smem = union_smem_bytes();
    static bool attr = false;
    if (!attr) {
        TY_CHECK(cudaFuncSetAttribute(k_nemo_attn_union<true>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        TY_CHECK(cudaFuncSetAttribute(k_nemo_attn_union<false>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr = true;
    }
    k_nemo_union_pos<<<groups, 32, 0, st>>>(selected, rows, idx_width, upos, ucount, stride);
    TY_CHECK(cudaGetLastError());
    if (fp8_kv)
        k_nemo_attn_union<true><<<groups, UThreads, smem, st>>>(
            (const bf16 *)q, kv, k_bank, v_bank, kv_slot_bytes, slot, selected, upos, ucount,
            stride, (bf16 *)out, rows, idx_width);
    else
        k_nemo_attn_union<false><<<groups, UThreads, smem, st>>>(
            (const bf16 *)q, kv, k_bank, v_bank, kv_slot_bytes, slot, selected, upos, ucount,
            stride, (bf16 *)out, rows, idx_width);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_attention_decode(const void *q, const void *kv, const void *k_bank,
                                        const void *v_bank, long long kv_slot_bytes,
                                        const int *slots, const int *selected, int rows,
                                        int idx_width, int topk, int fp8_kv, void *partial,
                                        void *ml, void *out, void *stream) {
    if (rows <= 0) return 0;
    const int chunks = (topk + TileKeys - 1) / TileKeys;
    if (chunks <= 0) return -1;
    const size_t smem = attn_smem_bytes();
    static bool attr = false;
    cudaStream_t st = (cudaStream_t)stream;
    if (!attr) {
        TY_CHECK(cudaFuncSetAttribute(k_nemo_attn_decode_part,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr = true;
    }
    k_nemo_attn_decode_part<<<dim3(chunks, rows), AttnNT, smem, st>>>(
        (const bf16 *)q, kv, k_bank, v_bank, kv_slot_bytes, slots, selected, rows, idx_width,
        chunks, fp8_kv, (float *)partial, (float *)ml);
    k_nemo_attn_decode_combine<<<rows, 512, 0, st>>>(
        (const float *)partial, (const float *)ml, (bf16 *)out, rows, chunks);
    return (int)cudaGetLastError();
}
