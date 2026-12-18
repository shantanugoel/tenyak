// ty-gencode: sm_121a
// NemoChonk grouped expert prefill on sm_121a tensor cores. The published
// MXFP4 experts are expanded nibble-by-nibble to their exact E4M3 values in
// the kernel while streaming into shared memory; inputs are MXFP8.
#include "tenyak_api.h"
#include "ty_common.cuh"
#include "ty_mma.cuh"
#include "tenyak_nemochonk.cuh"
#include <cuda_fp8.h>
#include <stdint.h>

namespace {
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

__device__ __forceinline__ void expand_e2m1_16(const uint4 &packed, uint8_t out[32]) {
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t word = words[i >> 2];
        const uint8_t byte = (uint8_t)((word >> (8u * (uint32_t)(i & 3))) & 0xffu);
        out[2 * i] = nemo::e2m1_to_e4m3(byte & 0xfu);
        out[2 * i + 1] = nemo::e2m1_to_e4m3(byte >> 4);
    }
}

template <bool IsW1>
__global__ __launch_bounds__(128) void k_nemo_expert_mxfp4_gemm(
    const uint8_t *__restrict__ xq, const uint8_t *__restrict__ xs,
    const nemo::ExpertPtrs *__restrict__ table, const int *__restrict__ tile_expert,
    const int *__restrict__ tile_start, const int *__restrict__ tile_count,
    const int *__restrict__ pair_token, void *__restrict__ out1, void *__restrict__ out2,
    int N, int K) {
    constexpr int BKB = 128;
    constexpr int BKS = 4;
    constexpr int PADB = 16;
    constexpr int LDS = 8;
    constexpr int BM = 64, BN = 64, NWM = 2, NWN = 2;
    constexpr int WM = 32, WN = 32, MI = 2, NI = 4;
    constexpr int NTHREADS = 128;

    __shared__ __align__(16) uint8_t sA[2][BM][BKB + PADB];
    __shared__ __align__(16) uint8_t sB[2][BN][BKB + PADB];
    __shared__ __align__(4) uint8_t sAs[2][BM][LDS];
    __shared__ __align__(4) uint8_t sBs[2][BN][LDS];
    __shared__ int sRowIdx[BM];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int wm = warp / NWN;
    const int wn = warp % NWN;

    const int tile = blockIdx.y;
    const int n0 = blockIdx.x * BN;
    const int cnt = tile_count[tile];
    if (cnt <= 0) return;
    const int e = tile_expert[tile];
    const int p0 = tile_start[tile];
    const nemo::ExpertPtrs ep = table[e];
    const uint8_t *wq = IsW1 ? ep.w1_q : ep.w2_q;
    const uint8_t *ws = IsW1 ? ep.w1_s : ep.w2_s;

    for (int m = tid; m < BM; m += NTHREADS) {
        if (m < cnt) sRowIdx[m] = (IsW1 && pair_token) ? pair_token[p0 + m] : (p0 + m);
        else sRowIdx[m] = -1;
    }
    __syncthreads();

    const int K32 = K >> 5;
    auto load_stage = [&](int kt, int buf) {
        const int kb0 = kt * BKB;
        const int ks0 = kt * BKS;
        // A rows from the MXFP8 input; rows past cnt read row 0 then are ignored.
#pragma unroll
        for (int i = 0; i < (BM * (BKB / 16) + NTHREADS - 1) / NTHREADS; ++i) {
            const int idx = i * NTHREADS + tid;
            if (idx < BM * (BKB / 16)) {
                const int r = idx >> 3;
                const int ch = idx & 7;
                const int ridx = sRowIdx[r];
                const uint8_t *src =
                    xq + (size_t)(ridx >= 0 ? ridx : 0) * K + kb0 + ch * 16;
                ty_cp_async_16(&sA[buf][r][ch * 16], src, true);
            }
        }
        if (tid < BM) {
            const int ridx = sRowIdx[tid];
            ty_cp_async_4(&sAs[buf][tid][0],
                          xs + (size_t)(ridx >= 0 ? ridx : 0) * K32 + ks0, true);
        }
        // B rows from packed MXFP4, expanded to their exact E4M3 codes here.
#pragma unroll
        for (int i = 0; i < (BN * (BKB / 32) + NTHREADS - 1) / NTHREADS; ++i) {
            const int idx = i * NTHREADS + tid;
            if (idx < BN * (BKB / 32)) {
                const int r = idx >> 2;
                const int ch = idx & 3;
                const int g = n0 + r;
                uint4 packed = make_uint4(0, 0, 0, 0);
                if (g < N) {
                    packed = *reinterpret_cast<const uint4 *>(
                        wq + (size_t)g * (K >> 1) + (kb0 >> 1) + ch * 16);
                }
                uint8_t ex[32];
                expand_e2m1_16(packed, ex);
                *reinterpret_cast<uint4 *>(&sB[buf][r][ch * 32]) =
                    *reinterpret_cast<const uint4 *>(ex);
                *reinterpret_cast<uint4 *>(&sB[buf][r][ch * 32 + 16]) =
                    *reinterpret_cast<const uint4 *>(ex + 16);
            }
        }
        if (tid < BN) {
            const int g = n0 + tid;
            ty_cp_async_4(&sBs[buf][tid][0],
                          ws + (size_t)(g < N ? g : 0) * K32 + ks0, true);
        }
    };

    float acc[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.f;

    const int niter = K / BKB;
    load_stage(0, 0);
    ty_cp_async_commit();
    ty_cp_async_wait<0>();
    __syncthreads();

    for (int kt = 0; kt < niter; ++kt) {
        if (kt + 1 < niter) {
            load_stage(kt + 1, (kt + 1) & 1);
            ty_cp_async_commit();
        }
        const int buf = kt & 1;
        uint32_t sfa[MI], sfb[NI];
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            const int r0 = wm * WM + mi * 16 + gid;
            const int r1 = r0 + 8;
            sfa[mi] = 0u;
            if (tig == 0) sfa[mi] = *reinterpret_cast<const uint32_t *>(&sAs[buf][r0][0]);
            else if (tig == 1) sfa[mi] = *reinterpret_cast<const uint32_t *>(&sAs[buf][r1][0]);
        }
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            const int c0 = wn * WN + ni * 8 + gid;
            sfb[ni] = (tig == 0) ? *reinterpret_cast<const uint32_t *>(&sBs[buf][c0][0]) : 0u;
        }
        auto run_ks = [&](int kb, auto bid_tag) {
            constexpr int BID = decltype(bid_tag)::value;
            uint32_t af[MI][4], bf[NI][2];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int r0 = wm * WM + mi * 16 + gid;
                const int r1 = r0 + 8;
                af[mi][0] = *reinterpret_cast<const uint32_t *>(&sA[buf][r0][kb + tig * 4]);
                af[mi][1] = *reinterpret_cast<const uint32_t *>(&sA[buf][r1][kb + tig * 4]);
                af[mi][2] = *reinterpret_cast<const uint32_t *>(&sA[buf][r0][kb + 16 + tig * 4]);
                af[mi][3] = *reinterpret_cast<const uint32_t *>(&sA[buf][r1][kb + 16 + tig * 4]);
            }
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const int c0 = wn * WN + ni * 8 + gid;
                bf[ni][0] = *reinterpret_cast<const uint32_t *>(&sB[buf][c0][kb + tig * 4]);
                bf[ni][1] = *reinterpret_cast<const uint32_t *>(&sB[buf][c0][kb + 16 + tig * 4]);
            }
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < NI; ++ni)
                    mma_m16n8k32_mxfp8<BID>(acc[mi][ni], af[mi], bf[ni], sfa[mi], sfb[ni]);
        };
        run_ks(0, std::integral_constant<int, 0>{});
        run_ks(32, std::integral_constant<int, 1>{});
        run_ks(64, std::integral_constant<int, 2>{});
        run_ks(96, std::integral_constant<int, 3>{});
        if (kt + 1 < niter) {
            ty_cp_async_wait<0>();
            __syncthreads();
        }
    }

    if constexpr (IsW1) {
        // Reuse sA (18 KiB, idle now) as the [BM][BN] fp32 accumulator tile.
        __syncthreads();
        float *sC = reinterpret_cast<float *>(&sA[0][0][0]);
        static_assert(sizeof(sA) >= (size_t)BM * BN * sizeof(float), "sA must hold sC");
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            const int m_lo = wm * WM + mi * 16 + gid;
            const int m_hi = m_lo + 8;
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const int n_base = wn * WN + ni * 8 + 2 * tig;
                if (n_base < BN) {
                    if (m_lo < cnt) {
                        sC[m_lo * BN + n_base] = acc[mi][ni][0];
                        if (n_base + 1 < BN) sC[m_lo * BN + n_base + 1] = acc[mi][ni][1];
                    }
                    if (m_hi < cnt) {
                        sC[m_hi * BN + n_base] = acc[mi][ni][2];
                        if (n_base + 1 < BN) sC[m_hi * BN + n_base + 1] = acc[mi][ni][3];
                    }
                }
            }
        }
        __syncthreads();
        uint8_t *out_q = (uint8_t *)out1;
        uint8_t *out_s = (uint8_t *)out2;
        for (int task = tid; task < cnt * 2; task += NTHREADS) {
            const int m = task >> 1;
            const int sub = task & 1;
            const int col = n0 + sub * 32;
            if (col >= N) continue;
            float vals[32];
#pragma unroll
            for (int i = 0; i < 32; ++i)
                vals[i] = nemo::clamped_relu2(sC[m * BN + sub * 32 + i]);
            uint8_t q32[32];
            uint8_t e8;
            nemo::quantize_block32(vals, q32, e8);
            const size_t row = (size_t)(p0 + m);
            uint8_t *dst = out_q + row * N + col;
            *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(q32);
            *reinterpret_cast<uint4 *>(dst + 16) = *reinterpret_cast<const uint4 *>(q32 + 16);
            out_s[row * (N >> 5) + (col >> 5)] = e8;
        }
    } else {
        float *out = (float *)out1;
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            const int m_lo = wm * WM + mi * 16 + gid;
            const int m_hi = m_lo + 8;
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const int n_base = n0 + wn * WN + ni * 8 + 2 * tig;
                if (n_base >= N) continue;
                if (m_lo < cnt) {
                    out[(size_t)(p0 + m_lo) * N + n_base] = acc[mi][ni][0];
                    if (n_base + 1 < N) out[(size_t)(p0 + m_lo) * N + n_base + 1] = acc[mi][ni][1];
                }
                if (m_hi < cnt) {
                    out[(size_t)(p0 + m_hi) * N + n_base] = acc[mi][ni][2];
                    if (n_base + 1 < N) out[(size_t)(p0 + m_hi) * N + n_base + 1] = acc[mi][ni][3];
                }
            }
        }
    }
}

// Dense FP8 prefill GEMM (NemoChonk FFN): BM=256 rows per block so each weight
// column tile is loaded once for 4x the rows of the grouped BM=64 kernel; the
// 37.7 MB dense weights then stop thrashing L2 on every 64-row tile.
constexpr int DBM = 256;
constexpr int DBN = 64;
constexpr int DBK = 128;
constexpr int DNWM = 4;
constexpr int DNWN = 2;
constexpr int DNT = DNWM * DNWN * 32;
constexpr int DWM = DBM / DNWM;
constexpr int DWN = DBN / DNWN;
constexpr int DMI = DWM / 16;
constexpr int DNI = DWN / 8;
constexpr int DPAD = 16;
constexpr int DROW = DBK + DPAD;

__host__ __device__ __forceinline__ size_t dense_prefill_smem() {
    return (size_t)2 * DBM * DROW + (size_t)2 * DBN * DROW + (size_t)2 * DBM * 8 +
           (size_t)2 * DBN * 8;
}

__global__ __launch_bounds__(DNT) void k_nemo_fp8_prefill_gemm(
    const uint8_t *__restrict__ xq, const uint8_t *__restrict__ xs,
    const uint8_t *__restrict__ wq, const uint8_t *__restrict__ ws, bf16 *__restrict__ out,
    int M, int N, int K) {
    extern __shared__ __align__(16) unsigned char smem[];
    uint8_t *sA = smem;
    uint8_t *sB = sA + (size_t)2 * DBM * DROW;
    uint8_t *sAs = sB + (size_t)2 * DBN * DROW;
    uint8_t *sBs = sAs + (size_t)2 * DBM * 8;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int wm = warp / DNWN;
    const int wn = warp % DNWN;
    const int n0 = blockIdx.x * DBN;
    const int m0 = blockIdx.y * DBM;
    const int K32 = K >> 5;

    auto load_stage = [&](int kt, int buf) {
        const int kb0 = kt * DBK;
        const int ks0 = kt * (DBK / 32);
#pragma unroll
        for (int i = 0; i < DBM * (DBK / 16) / DNT; ++i) {
            const int idx = i * DNT + tid;
            const int r = idx >> 3;
            const int ch = idx & 7;
            const int row = m0 + r;
            const bool ok = row < M;
            const uint8_t *src = xq + (size_t)(ok ? row : 0) * K + kb0 + ch * 16;
            ty_cp_async_16(&sA[(size_t)buf * DBM * DROW + r * DROW + ch * 16], src, ok);
        }
#pragma unroll
        for (int i = 0; i < DBN * (DBK / 16) / DNT; ++i) {
            const int idx = i * DNT + tid;
            const int r = idx >> 3;
            const int ch = idx & 7;
            const int g = n0 + r;
            const bool ok = g < N;
            const uint8_t *src = wq + (size_t)(ok ? g : 0) * K + kb0 + ch * 16;
            ty_cp_async_16(&sB[(size_t)buf * DBN * DROW + r * DROW + ch * 16], src, ok);
        }
        if (tid < DBM) {
            const int row = m0 + tid;
            const bool ok = row < M;
            ty_cp_async_4(&sAs[(size_t)buf * DBM * 8 + tid * 8],
                          xs + (size_t)(ok ? row : 0) * K32 + ks0, ok);
        }
        if (tid < DBN) {
            const int g = n0 + tid;
            const bool ok = g < N;
            ty_cp_async_4(&sBs[(size_t)buf * DBN * 8 + tid * 8],
                          ws + (size_t)(ok ? g : 0) * K32 + ks0, ok);
        }
    };

    float acc[DMI][DNI][4];
#pragma unroll
    for (int mi = 0; mi < DMI; ++mi)
#pragma unroll
        for (int ni = 0; ni < DNI; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.f;

    const int niter = K / DBK;
    load_stage(0, 0);
    ty_cp_async_commit();
    ty_cp_async_wait<0>();
    __syncthreads();

    for (int kt = 0; kt < niter; ++kt) {
        if (kt + 1 < niter) {
            load_stage(kt + 1, (kt + 1) & 1);
            ty_cp_async_commit();
        }
        const int buf = kt & 1;
        const uint8_t *Ab = sA + (size_t)buf * DBM * DROW;
        const uint8_t *Bb = sB + (size_t)buf * DBN * DROW;
        const uint8_t *As = sAs + (size_t)buf * DBM * 8;
        const uint8_t *Bs = sBs + (size_t)buf * DBN * 8;
        uint32_t sfa[DMI], sfb[DNI];
#pragma unroll
        for (int mi = 0; mi < DMI; ++mi) {
            const int r0 = wm * DWM + mi * 16 + gid;
            const int r1 = r0 + 8;
            sfa[mi] = 0u;
            if (tig == 0) sfa[mi] = *reinterpret_cast<const uint32_t *>(&As[r0 * 8]);
            else if (tig == 1) sfa[mi] = *reinterpret_cast<const uint32_t *>(&As[r1 * 8]);
        }
#pragma unroll
        for (int ni = 0; ni < DNI; ++ni) {
            const int c0 = wn * DWN + ni * 8 + gid;
            sfb[ni] = (tig == 0) ? *reinterpret_cast<const uint32_t *>(&Bs[c0 * 8]) : 0u;
        }
        auto run_ks = [&](int kb, auto bid_tag) {
            constexpr int BID = decltype(bid_tag)::value;
            uint32_t af[DMI][4], bf[DNI][2];
#pragma unroll
            for (int mi = 0; mi < DMI; ++mi) {
                const int r0 = wm * DWM + mi * 16 + gid;
                const int r1 = r0 + 8;
                af[mi][0] = *reinterpret_cast<const uint32_t *>(&Ab[r0 * DROW + kb + tig * 4]);
                af[mi][1] = *reinterpret_cast<const uint32_t *>(&Ab[r1 * DROW + kb + tig * 4]);
                af[mi][2] = *reinterpret_cast<const uint32_t *>(&Ab[r0 * DROW + kb + 16 + tig * 4]);
                af[mi][3] = *reinterpret_cast<const uint32_t *>(&Ab[r1 * DROW + kb + 16 + tig * 4]);
            }
#pragma unroll
            for (int ni = 0; ni < DNI; ++ni) {
                const int c0 = wn * DWN + ni * 8 + gid;
                bf[ni][0] = *reinterpret_cast<const uint32_t *>(&Bb[c0 * DROW + kb + tig * 4]);
                bf[ni][1] = *reinterpret_cast<const uint32_t *>(&Bb[c0 * DROW + kb + 16 + tig * 4]);
            }
#pragma unroll
            for (int mi = 0; mi < DMI; ++mi)
#pragma unroll
                for (int ni = 0; ni < DNI; ++ni)
                    mma_m16n8k32_mxfp8<BID>(acc[mi][ni], af[mi], bf[ni], sfa[mi], sfb[ni]);
        };
        run_ks(0, std::integral_constant<int, 0>{});
        run_ks(32, std::integral_constant<int, 1>{});
        run_ks(64, std::integral_constant<int, 2>{});
        run_ks(96, std::integral_constant<int, 3>{});
        if (kt + 1 < niter) {
            ty_cp_async_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int mi = 0; mi < DMI; ++mi) {
        const int m_lo = m0 + wm * DWM + mi * 16 + gid;
        const int m_hi = m_lo + 8;
#pragma unroll
        for (int ni = 0; ni < DNI; ++ni) {
            const int n_base = n0 + wn * DWN + ni * 8 + 2 * tig;
            if (n_base >= N) continue;
            if (m_lo < M) {
                out[(size_t)m_lo * N + n_base] = ty_to_b(acc[mi][ni][0]);
                if (n_base + 1 < N) out[(size_t)m_lo * N + n_base + 1] = ty_to_b(acc[mi][ni][1]);
            }
            if (m_hi < M) {
                out[(size_t)m_hi * N + n_base] = ty_to_b(acc[mi][ni][2]);
                if (n_base + 1 < N) out[(size_t)m_hi * N + n_base + 1] = ty_to_b(acc[mi][ni][3]);
            }
        }
    }
}
} // namespace

extern "C" int ty_nemo_expert_w1_mxfp4(const void *xq, const void *xs, const void *table,
                                       const int *tile_expert, const int *tile_start,
                                       const int *tile_count, const int *pair_token, void *out_q,
                                       void *out_s, int N, int K, int max_tiles, void *stream) {
    if (max_tiles <= 0) return 0;
    if (N <= 0 || K <= 0 || (K % 128) != 0 || (N % 32) != 0) return -1;
    if ((((uintptr_t)xq | (uintptr_t)table) & 15) != 0) return -1;
    const dim3 g((N + 63) / 64, max_tiles);
    k_nemo_expert_mxfp4_gemm<true><<<g, 128, 0, (cudaStream_t)stream>>>(
        (const uint8_t *)xq, (const uint8_t *)xs, (const nemo::ExpertPtrs *)table, tile_expert,
        tile_start, tile_count, pair_token, out_q, out_s, N, K);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_expert_w2_mxfp4(const void *mid_q, const void *mid_s, const void *table,
                                       const int *tile_expert, const int *tile_start,
                                       const int *tile_count, float *out, int N, int K,
                                       int max_tiles, void *stream) {
    if (max_tiles <= 0) return 0;
    if (N <= 0 || K <= 0 || (K % 128) != 0 || (N % 32) != 0) return -1;
    if (((((uintptr_t)mid_q) | ((uintptr_t)table)) & 15) != 0) return -1;
    const dim3 g((N + 63) / 64, max_tiles);
    k_nemo_expert_mxfp4_gemm<false><<<g, 128, 0, (cudaStream_t)stream>>>(
        (const uint8_t *)mid_q, (const uint8_t *)mid_s, (const nemo::ExpertPtrs *)table,
        tile_expert, tile_start, tile_count, nullptr, out, nullptr, N, K);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_fp8_prefill_gemm(const void *xq, const void *xs, const void *wq,
                                        const void *ws, void *out, int M, int N, int K,
                                        void *stream) {
    if (M <= 0) return 0;
    if (N <= 0 || K <= 0 || (K % 128) != 0 || (N % 64) != 0) return -1;
    if ((((uintptr_t)xq | (uintptr_t)wq) & 15) != 0) return -1;
    const size_t smem = dense_prefill_smem();
    static bool attr = false;
    if (!attr) {
        TY_CHECK(cudaFuncSetAttribute(k_nemo_fp8_prefill_gemm,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr = true;
    }
    const dim3 grid((unsigned)((N + DBN - 1) / DBN), (unsigned)((M + DBM - 1) / DBM));
    k_nemo_fp8_prefill_gemm<<<grid, DNT, smem, (cudaStream_t)stream>>>(
        (const uint8_t *)xq, (const uint8_t *)xs, (const uint8_t *)wq, (const uint8_t *)ws,
        (bf16 *)out, M, N, K);
    return (int)cudaGetLastError();
}
