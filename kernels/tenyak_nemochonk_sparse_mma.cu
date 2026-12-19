// ty-gencode: sm_121a
// NemoChonk sparse attention on sm_121a tensor cores: indexer prefill scoring
// and the bf16 MMA attention kernels over the FP8/BF16 KV cache.
#include "tenyak_api.h"
#include "ty_common.cuh"
#include "ty_mma.cuh"
#include <cuda_fp8.h>
#include <math_constants.h>
#include <stdint.h>

namespace {
constexpr int IdxHeads = 4;
constexpr int IdxD = 128;
constexpr int TileKeys = 64;

template <int BID>
__device__ __forceinline__ void mma_m16n8k32_mxfp8(float *d, const uint32_t *a,
                                                   const uint32_t *b, uint32_t sfa,
                                                   uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, 0}, %11, {%12, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb),
          "n"(BID));
}

__device__ __forceinline__ float2 nemo_fp8x2(uint16_t raw) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2 *>(&h));
}

__device__ __forceinline__ unsigned sortable_key(float f) {
    const uint32_t b = __float_as_uint(f);
    if (f == 0.f) return 0x80000000u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Prefill indexer scorer: a block owns 64 queries and a chunk of 64-key tiles.
// Q is (query, head) rows against key rows on MXFP8 tensor cores; q scale is
// folded into scaled_w, the k row's scale exponent is the B block scale.
constexpr int SBM = 64;
constexpr int SBN = 64;
constexpr int SROW = 144; // 128 bytes + 16 pad
constexpr int SNWM = 4;
constexpr int SNWN = 2;
constexpr int SNT = 256;
constexpr int SWM = SBM / SNWM; // 16 -> MI 1
constexpr int SWN = SBN / SNWN; // 32 -> NI 4
constexpr int SNI = SWN / 8;

__host__ __device__ __forceinline__ size_t score_prefill_smem() {
    return (size_t)IdxHeads * SBM * SROW + (size_t)2 * SBN * SROW + (size_t)2 * SBN * 8 +
           (size_t)8 * SBM * sizeof(float);
}

__global__ __launch_bounds__(SNT) void k_nemo_score_prefill(
    const uint8_t *__restrict__ q_fp8, const float *__restrict__ scaled_w,
    const uint8_t *__restrict__ index_base, const float *__restrict__ scope_unused, float *__restrict__ scores,
    unsigned *__restrict__ tmax, int nrows, int pos0, int max_vis, int ntiles, int chunk_tiles,
    int score_stride, int ntile_max) {
    (void)scope_unused;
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
                    mma_m16n8k32_mxfp8<BID>(acc[h][ni], af, bv, sfa, sfb[ni]);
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
                    scores[(size_t)qrow_lo * score_stride + pos] = v;
                    mlo = fmaxf(mlo, v);
                }
                if (qrow_hi < nrows && pos < vis_hi) {
                    const float v = score_acc[ni][2 + j];
                    scores[(size_t)qrow_hi * score_stride + pos] = v;
                    mhi = fmaxf(mhi, v);
                }
            }
            mlo = fmaxf(mlo, __shfl_xor_sync(0xffffffffu, mlo, 1));
            mlo = fmaxf(mlo, __shfl_xor_sync(0xffffffffu, mlo, 2));
            mhi = fmaxf(mhi, __shfl_xor_sync(0xffffffffu, mhi, 1));
            mhi = fmaxf(mhi, __shfl_xor_sync(0xffffffffu, mhi, 2));
            if (tig == 0) {
                const int st = wn * 4 + ni;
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
                        tmax[(size_t)qr * ntile_max + tile * 8 + st] = sortable_key(mxl);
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
    unsigned *nvalid;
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
    s.nvalid = (unsigned *)(s.rescale + 16);
    return s;
}

constexpr int RowIdx = 0; // KV row bytes resolved at runtime

__device__ __forceinline__ void load_kv_tile_fp8(const AttnSmem &s, const uint8_t *cache,
                                                 long long slot_bytes, int slot, int tile_start,
                                                 int nt) {
    (void)tile_start;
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
                const float2 lo = nemo_fp8x2((uint16_t)(wv[wi] & 0xffffu));
                const float2 hi = nemo_fp8x2((uint16_t)(wv[wi] >> 16));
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

__device__ __forceinline__ void attn_softmax_prefill(AttnSmem &s, int head_base) {
    (void)head_base;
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

__device__ __forceinline__ void attn_store_prefill(const AttnSmem &s, float (&o)[8][4],
                                                   bf16 *out, int row, int valid_heads) {
    (void)valid_heads;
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
    (void)tid;
}
} // namespace

extern "C" int ty_nemo_score_prefill(const void *q_fp8, const float *scaled_w,
                                     const void *index_layer, long long index_slot_bytes, int slot,
                                     int pos0, int nrows, int max_vis, int ntiles, int chunk_tiles,
                                     float *scores, int *tmax, int score_stride, int ntile_max,
                                     void *stream) {
    if (nrows <= 0 || ntiles <= 0) return 0;
    if (chunk_tiles <= 0) return -1;
    const int qblocks = (nrows + SBM - 1) / SBM;
    const int chunks = (ntiles + chunk_tiles - 1) / chunk_tiles;
    const size_t smem = score_prefill_smem();
    static bool attr = false;
    if (!attr) {
        TY_CHECK(cudaFuncSetAttribute(k_nemo_score_prefill,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr = true;
    }
    const uint8_t *index_base =
        (const uint8_t *)index_layer + (size_t)slot * (size_t)index_slot_bytes;
    k_nemo_score_prefill<<<dim3(qblocks, chunks), SNT, smem, (cudaStream_t)stream>>>(
        (const uint8_t *)q_fp8, scaled_w, index_base, nullptr, scores,
        reinterpret_cast<unsigned *>(tmax), nrows, pos0, max_vis, ntiles, chunk_tiles, score_stride,
        ntile_max);
    return (int)cudaGetLastError();
}

__global__ __launch_bounds__(AttnNT) void k_nemo_attn_prefill(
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
            load_kv_tile_fp8(s, (const uint8_t *)kv_cache, slot_bytes, slot, t0, nt);
        else
            load_kv_tile_bf16(s, (const bf16 *)k_cache, (const bf16 *)v_cache, slot_bytes, slot, nt);
        __syncthreads();
        attn_qk(s);
        attn_softmax_prefill(s, 0);
        attn_pv(s, o);
    }
    attn_store_prefill(s, o, out, row, 16);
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
        load_kv_tile_fp8(s, (const uint8_t *)kv_cache, slot_bytes, slot, 0, TileKeys);
    else
        load_kv_tile_bf16(s, (const bf16 *)k_cache, (const bf16 *)v_cache, slot_bytes, slot,
                          TileKeys);
    __syncthreads();
    attn_qk(s);
    attn_softmax_prefill(s, 0);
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
                                         const int *selected, int rows, int idx_width, int topk,
                                         int fp8_kv, void *out, void *stream) {
    if (rows <= 0) return 0;
    (void)topk;
    const size_t smem = attn_smem_bytes();
    static bool attr = false;
    cudaStream_t st = (cudaStream_t)stream;
    if (!attr) {
        TY_CHECK(cudaFuncSetAttribute(k_nemo_attn_prefill,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr = true;
    }
    k_nemo_attn_prefill<<<rows, AttnNT, smem, st>>>(
        (const bf16 *)q, kv, k_bank, v_bank, kv_slot_bytes, selected, (bf16 *)out, rows, idx_width,
        fp8_kv, slot);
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
