// ty-gencode: sm_121a
// NemoChonk MXFP4 expert and MXFP8 dense prefill on sm_121a tensor cores.
#include "tenyak_api.h"
#include "ty_common.cuh"
#include "ty_mma.cuh"
#include "tenyak_nemochonk.cuh"
#include <cuda_fp8.h>
#include <stdint.h>

namespace {
// Grouped MXFP4 expert prefill; one block takes one expert's routed rows and
// one tile of its weight rows.  The tile is transposed: weights are operand A
// (M), the MXFP8 activations operand B (N), so each weight fragment is expanded
// from E2M1 to its exact E4M3 codes once (512-byte shared table) and reused
// across all token-row tiles.  The native e2m1.e4m3 MMA is ~4% faster but does
// not round identically to decode's e4m3.e4m3.
__device__ __forceinline__ uint32_t expand16_e2m1(uint16_t x, const uint16_t *lut) {
    const uint32_t lo = lut[x & 0xffu];
    const uint32_t hi = lut[x >> 8];
    return lo | (hi << 16);
}

template <int WM, int RN, int STAGES, int THREADS>
struct ExpertCfg {
    static constexpr int BK = 128;
    static constexpr int NW = THREADS / 32;
    static_assert(WM == NW * 16, "one 16-row weight tile per warp");
    static constexpr int NTILES = RN / 8;
    static constexpr int WSTRIDE = BK / 2 + 16;
    static constexpr int ASTRIDE = BK + 16;
    static constexpr int SLDS = 8;
    static constexpr int EPI_CAP = WM <= 128 ? 128 : 64;
    static constexpr int EPI_ROWS = RN < EPI_CAP ? RN : EPI_CAP;
    static constexpr size_t stage_bytes =
        (size_t)STAGES * ((size_t)WM * WSTRIDE + (size_t)WM * SLDS +
                          (size_t)RN * ASTRIDE + (size_t)RN * SLDS);
    static constexpr size_t epi_bytes = (size_t)EPI_ROWS * WM * sizeof(float);
    static constexpr size_t smem_bytes = stage_bytes > epi_bytes ? stage_bytes : epi_bytes;
};

template <int WM, int RN, int STAGES, int THREADS, bool IsW1>
__global__ __launch_bounds__(THREADS) void k_nemo_expert_mxfp4_gemm(
    const uint8_t *__restrict__ xq, const uint8_t *__restrict__ xs,
    const nemo::ExpertPtrs *__restrict__ table, const int *__restrict__ expert_offset,
    const int *__restrict__ expert_count, const int *__restrict__ pair_token,
    void *__restrict__ out1, void *__restrict__ out2, int N, int K) {
    using Cfg = ExpertCfg<WM, RN, STAGES, THREADS>;
    constexpr int BK = Cfg::BK;
    static_assert(STAGES > 2);
    extern __shared__ __align__(16) unsigned char smem[];
    uint8_t *sW = smem;
    uint8_t *sWs = sW + (size_t)STAGES * WM * Cfg::WSTRIDE;
    uint8_t *sA = sWs + (size_t)STAGES * WM * Cfg::SLDS;
    uint8_t *sAs = sA + (size_t)STAGES * RN * Cfg::ASTRIDE;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int n0 = blockIdx.x * WM;
    const int e = blockIdx.y;
    const int total = expert_count[e];
    if (total <= 0) return;
    const int base = expert_offset[e];
    const nemo::ExpertPtrs ep = table[e];
    const uint8_t *wq = IsW1 ? ep.w1_q : ep.w2_q;
    const uint8_t *ws = IsW1 ? ep.w1_s : ep.w2_s;
    const int K32 = K >> 5;
    const int niter = K / BK;
    __shared__ int sRowIdx[RN];
    __shared__ uint16_t sLutE4[256];
    for (int i = tid; i < 256; i += THREADS)
        sLutE4[i] = (uint16_t)nemo::e2m1_to_e4m3((uint8_t)i & 0xfu) |
                    ((uint16_t)nemo::e2m1_to_e4m3((uint8_t)i >> 4) << 8);

    for (int c0 = 0; c0 < total; c0 += RN) {
        const int p0 = base + c0;
        const int cnt = min(RN, total - c0);
        for (int r = tid; r < RN; r += THREADS) {
            sRowIdx[r] = (r < cnt) ? ((IsW1 && pair_token) ? pair_token[p0 + r] : (p0 + r)) : -1;
        }
        __syncthreads();

        auto load_stage = [&](int kt, int buf) {
            const int kb0 = kt * BK;
            const int ks0 = kt * (BK / 32);
            uint8_t *Ab = sA + (size_t)buf * RN * Cfg::ASTRIDE;
            uint8_t *As = sAs + (size_t)buf * RN * Cfg::SLDS;
            uint8_t *Wb = sW + (size_t)buf * WM * Cfg::WSTRIDE;
            uint8_t *Wsb = sWs + (size_t)buf * WM * Cfg::SLDS;
            for (int i = 0; i < (RN * (BK / 16) + THREADS - 1) / THREADS; ++i) {
                const int idx = i * THREADS + tid;
                if (idx < RN * (BK / 16)) {
                    const int r = idx / (BK / 16);
                    const int ch = idx % (BK / 16);
                    const int ridx = sRowIdx[r];
                    const bool ok = ridx >= 0;
                    const uint8_t *src = xq + (size_t)(ok ? ridx : 0) * K + kb0 + ch * 16;
                    ty_cp_async_16(&Ab[(size_t)r * Cfg::ASTRIDE + ch * 16], src, ok);
                }
            }
            for (int i = 0; i < (WM * (BK / 32) + THREADS - 1) / THREADS; ++i) {
                const int idx = i * THREADS + tid;
                if (idx < WM * (BK / 32)) {
                    const int r = idx / (BK / 32);
                    const int ch = idx % (BK / 32);
                    const int g = n0 + r;
                    const bool ok = g < N;
                    const uint8_t *src =
                        wq + (size_t)(ok ? g : 0) * (K >> 1) + (kb0 >> 1) + ch * 16;
                    ty_cp_async_16(&Wb[(size_t)r * Cfg::WSTRIDE + ch * 16], src, ok);
                }
            }
            for (int r = tid; r < RN; r += THREADS) {
                const int ridx = sRowIdx[r];
                const bool ok = ridx >= 0;
                ty_cp_async_4(&As[(size_t)r * Cfg::SLDS],
                              xs + (size_t)(ok ? ridx : 0) * K32 + ks0, ok);
            }
            for (int r = tid; r < WM; r += THREADS) {
                const int g = n0 + r;
                const bool ok = g < N;
                ty_cp_async_4(&Wsb[(size_t)r * Cfg::SLDS],
                              ws + (size_t)(ok ? g : 0) * K32 + ks0, ok);
            }
        };

        float acc[Cfg::NTILES][4];
#pragma unroll
        for (int ni = 0; ni < Cfg::NTILES; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[ni][q] = 0.f;

        const int pre = STAGES - 1 < niter ? STAGES - 1 : niter;
        for (int s = 0; s < pre; ++s) {
            load_stage(s, s);
            ty_cp_async_commit();
        }
        for (int kt = 0; kt < niter; ++kt) {
            if (kt + STAGES - 2 < niter) ty_cp_async_wait<STAGES - 2>();
            else ty_cp_async_wait<0>();
            __syncthreads();
            const int buf = kt % STAGES;
            const uint8_t *Wb = sW + (size_t)buf * WM * Cfg::WSTRIDE;
            const uint8_t *Wsb = sWs + (size_t)buf * WM * Cfg::SLDS;
            const uint8_t *Ab = sA + (size_t)buf * RN * Cfg::ASTRIDE;
            const uint8_t *As = sAs + (size_t)buf * RN * Cfg::SLDS;
            const int row0 = warp * 16 + gid;
            const int row1 = row0 + 8;
            uint32_t sfa = 0u, sfb[Cfg::NTILES];
            if (tig == 0) sfa = *reinterpret_cast<const uint32_t *>(&Wsb[row0 * Cfg::SLDS]);
            else if (tig == 1) sfa = *reinterpret_cast<const uint32_t *>(&Wsb[row1 * Cfg::SLDS]);
#pragma unroll
            for (int ni = 0; ni < Cfg::NTILES; ++ni) {
                const int c0r = ni * 8 + gid;
                sfb[ni] = (tig == 0) ? *reinterpret_cast<const uint32_t *>(&As[c0r * Cfg::SLDS])
                                     : 0u;
            }
            auto run_ks = [&](int kb, auto bid_tag) {
                constexpr int BID = decltype(bid_tag)::value;
                const int pb = kb >> 1;
                const uint16_t a0 = *reinterpret_cast<const uint16_t *>(
                    &Wb[(size_t)row0 * Cfg::WSTRIDE + pb + tig * 2]);
                const uint16_t a1 = *reinterpret_cast<const uint16_t *>(
                    &Wb[(size_t)row1 * Cfg::WSTRIDE + pb + tig * 2]);
                const uint16_t a2 = *reinterpret_cast<const uint16_t *>(
                    &Wb[(size_t)row0 * Cfg::WSTRIDE + pb + 8 + tig * 2]);
                const uint16_t a3 = *reinterpret_cast<const uint16_t *>(
                    &Wb[(size_t)row1 * Cfg::WSTRIDE + pb + 8 + tig * 2]);
                const uint32_t af[4] = {expand16_e2m1(a0, sLutE4), expand16_e2m1(a1, sLutE4),
                                        expand16_e2m1(a2, sLutE4), expand16_e2m1(a3, sLutE4)};
#pragma unroll
                for (int ni = 0; ni < Cfg::NTILES; ++ni) {
                    const int c0r = ni * 8 + gid;
                    uint32_t bf[2];
                    bf[0] = *reinterpret_cast<const uint32_t *>(
                        &Ab[(size_t)c0r * Cfg::ASTRIDE + kb + tig * 4]);
                    bf[1] = *reinterpret_cast<const uint32_t *>(
                        &Ab[(size_t)c0r * Cfg::ASTRIDE + kb + 16 + tig * 4]);
                    nemo::mma_m16n8k32_mxfp8<BID>(acc[ni], af, bf, sfa, sfb[ni]);
                }
            };
            run_ks(0, std::integral_constant<int, 0>{});
            run_ks(32, std::integral_constant<int, 1>{});
            run_ks(64, std::integral_constant<int, 2>{});
            run_ks(96, std::integral_constant<int, 3>{});
            const int nxt = kt + STAGES - 1;
            if (nxt < niter) {
                load_stage(nxt, nxt % STAGES);
                ty_cp_async_commit();
            }
        }
        __syncthreads();

        if constexpr (IsW1) {
            float *sC = reinterpret_cast<float *>(smem);
            constexpr int HALF_TILES = Cfg::EPI_ROWS / 8;
            const int weight_col = warp * 16 + gid;
#pragma unroll
            for (int h = 0; h < RN / Cfg::EPI_ROWS; ++h) {
#pragma unroll
                for (int j = 0; j < HALF_TILES; ++j) {
                    const int ni = h * HALF_TILES + j;
                    const int t0 = j * 8 + 2 * tig;
                    sC[(size_t)t0 * WM + weight_col] = acc[ni][0];
                    sC[(size_t)(t0 + 1) * WM + weight_col] = acc[ni][1];
                    sC[(size_t)t0 * WM + weight_col + 8] = acc[ni][2];
                    sC[(size_t)(t0 + 1) * WM + weight_col + 8] = acc[ni][3];
                }
                __syncthreads();
                uint8_t *out_q = (uint8_t *)out1;
                uint8_t *out_s = (uint8_t *)out2;
                constexpr int WBLK = WM / 32;
                for (int task = tid; task < Cfg::EPI_ROWS * WBLK; task += THREADS) {
                    const int t = task / WBLK;
                    const int blk = task % WBLK;
                    const int trow = h * Cfg::EPI_ROWS + t;
                    const int col = n0 + blk * 32;
                    if (trow >= cnt || col >= N) continue;
                    float vals[32];
#pragma unroll
                    for (int i = 0; i < 32; ++i)
                        vals[i] = nemo::clamped_relu2(sC[(size_t)t * WM + blk * 32 + i]);
                    uint8_t q32[32];
                    uint8_t e8;
                    nemo::quantize_block32(vals, q32, e8);
                    const size_t row = (size_t)(p0 + trow);
                    uint8_t *dst = out_q + row * N + col;
                    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(q32);
                    *reinterpret_cast<uint4 *>(dst + 16) =
                        *reinterpret_cast<const uint4 *>(q32 + 16);
                    out_s[row * (N >> 5) + (col >> 5)] = e8;
                }
                __syncthreads();
            }
        } else {
            float *out = (float *)out1;
            const int weight_col = n0 + warp * 16 + gid;
#pragma unroll
            for (int ni = 0; ni < Cfg::NTILES; ++ni) {
                const int t0 = ni * 8 + 2 * tig;
                if (t0 < cnt) {
                    if (weight_col < N)
                        out[(size_t)(p0 + t0) * N + weight_col] = acc[ni][0];
                    if (weight_col + 8 < N)
                        out[(size_t)(p0 + t0) * N + weight_col + 8] = acc[ni][2];
                }
                if (t0 + 1 < cnt) {
                    if (weight_col < N)
                        out[(size_t)(p0 + t0 + 1) * N + weight_col] = acc[ni][1];
                    if (weight_col + 8 < N)
                        out[(size_t)(p0 + t0 + 1) * N + weight_col + 8] = acc[ni][3];
                }
            }
            __syncthreads();
        }
    }
}

// Dense MXFP8 prefill GEMM.  The square 128x128 tile wins on most shapes;
// a tall 256x64 tile can halve the repeated weight streams when N is large.
template <int BM, int BN, int NWM, int NWN>
__global__ __launch_bounds__(NWM * NWN * 32) void k_nemo_fp8_prefill_gemm(
    const uint8_t *__restrict__ xq, const uint8_t *__restrict__ xs,
    const uint8_t *__restrict__ wq, const uint8_t *__restrict__ ws, bf16 *__restrict__ out,
    int M, int N, int K) {
    constexpr int DBM = BM;
    constexpr int DBN = BN;
    constexpr int DBK = 128;
    constexpr int DNWM = NWM;
    constexpr int DNWN = NWN;
    constexpr int DNT = DNWM * DNWN * 32;
    constexpr int DWM = DBM / DNWM;
    constexpr int DWN = DBN / DNWN;
    constexpr int DMI = DWM / 16;
    constexpr int DNI = DWN / 8;
    constexpr int DROW = DBK + 16;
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
                    nemo::mma_m16n8k32_mxfp8<BID>(acc[mi][ni], af[mi], bf[ni], sfa[mi], sfb[ni]);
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

template <bool IsW1>
static int launch_expert(const uint8_t *xq, const uint8_t *xs, const nemo::ExpertPtrs *table,
                         const int *expert_offset, const int *expert_count,
                         const int *pair_token, void *out1, void *out2, int N, int K,
                         int experts, void *stream) {
    constexpr int WM = 128, RN = 128, ST = 3, TH = 256;
    using Cfg = ExpertCfg<WM, RN, ST, TH>;
    static bool attr = false;
    if (!attr) {
        TY_CHECK(cudaFuncSetAttribute(k_nemo_expert_mxfp4_gemm<WM, RN, ST, TH, IsW1>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      (int)Cfg::smem_bytes));
        attr = true;
    }
    const dim3 g((N + WM - 1) / WM, experts);
    k_nemo_expert_mxfp4_gemm<WM, RN, ST, TH, IsW1><<<g, TH, Cfg::smem_bytes,
                                                            (cudaStream_t)stream>>>(
        xq, xs, table, expert_offset, expert_count, pair_token, out1, out2, N, K);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_expert_w1_mxfp4(const void *xq, const void *xs, const void *table,
                                       const int *expert_offset, const int *expert_count,
                                       const int *pair_token, void *out_q, void *out_s, int N,
                                       int K, int experts, void *stream) {
    if (N <= 0 || K <= 0 || (K % 128) != 0 || (N % 32) != 0) return -1;
    if ((((uintptr_t)xq | (uintptr_t)table) & 15) != 0) return -1;
    return launch_expert<true>(
        (const uint8_t *)xq, (const uint8_t *)xs, (const nemo::ExpertPtrs *)table, expert_offset,
        expert_count, pair_token, out_q, out_s, N, K, experts, stream);
}

template <int WM, int RN, int STAGES, int THREADS, int SN>
__global__ __launch_bounds__(THREADS) void k_nemo_expert_w2_kmajor_gemm(
    const uint8_t *__restrict__ xq, const uint8_t *__restrict__ xs,
    const nemo::ExpertPtrs *__restrict__ table, const int *__restrict__ expert_offset,
    const int *__restrict__ expert_count, float *__restrict__ out, int N, int K) {
    constexpr int BK = 128;
    constexpr int NW = THREADS / 32;
    static_assert(WM == 128 && NW == 8);
    constexpr int NTILES = RN / 8;
    constexpr int HALF_WM = WM / 2; // 64 bytes per K-row
    constexpr int W_STAGE_BYTES = 4 * 32 * HALF_WM; // 8192 B
    constexpr int WS_STAGE_BYTES = 4 * WM; // 512 B
    constexpr int ASTRIDE = BK + 16;
    constexpr int SLDS = 8;
    constexpr size_t stage_bytes =
        (size_t)STAGES * (W_STAGE_BYTES + WS_STAGE_BYTES + (size_t)RN * ASTRIDE +
                          (size_t)RN * SLDS);
    extern __shared__ __align__(16) unsigned char smem[];
    uint8_t *sW = smem;
    uint8_t *sWs = sW + (size_t)STAGES * W_STAGE_BYTES;
    uint8_t *sA = sWs + (size_t)STAGES * WS_STAGE_BYTES;
    uint8_t *sAs = sA + (size_t)STAGES * RN * ASTRIDE;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int n0 = blockIdx.x * WM;
    const int e = blockIdx.y;
    const int total = expert_count[e];
    if (total <= 0) return;
    const int base = expert_offset[e];
    const nemo::ExpertPtrs ep = table[e];
    const uint8_t *wq = ep.w2_q;
    const uint8_t *ws = ep.w2_s;
    const int K32 = K >> 5;
    const int niter = K / BK;
    const int num_stripes = N / SN;
    const int st = n0 / SN;
    const int sub_off_s = n0 - st * SN;
    const int sub_off_b = sub_off_s >> 1;
    constexpr int HALF_SN = SN >> 1;

    __shared__ int sRowIdx[RN];
    constexpr uint64_t E2M1_TO_E4M3_LUT = 0x4c4844403c383000ULL;

    for (int c0 = 0; c0 < total; c0 += RN) {
        const int p0 = base + c0;
        const int cnt = min(RN, total - c0);
        for (int r = tid; r < RN; r += THREADS) {
            sRowIdx[r] = (r < cnt) ? (p0 + r) : -1;
        }
        __syncthreads();

        auto load_stage = [&](int kt, int buf) {
            const int kb0 = kt * BK;
            const int ks0 = kt * 4;
            uint8_t *Ab = sA + (size_t)buf * RN * ASTRIDE;
            uint8_t *As = sAs + (size_t)buf * RN * SLDS;
            uint8_t *Wb = sW + (size_t)buf * W_STAGE_BYTES;
            uint8_t *Wsb = sWs + (size_t)buf * WS_STAGE_BYTES;
            for (int i = 0; i < (RN * (BK / 16) + THREADS - 1) / THREADS; ++i) {
                const int idx = i * THREADS + tid;
                if (idx < RN * (BK / 16)) {
                    const int r = idx / (BK / 16);
                    const int ch = idx % (BK / 16);
                    const int ridx = sRowIdx[r];
                    const bool ok = ridx >= 0;
                    const uint8_t *src = xq + (size_t)(ok ? ridx : 0) * K + kb0 + ch * 16;
                    ty_cp_async_16(&Ab[(size_t)r * ASTRIDE + ch * 16], src, ok);
                }
            }
            // 4 blocks * 32 K-rows * 4 chunks of 16B = 512 chunks -> 2 per thread
            for (int i = 0; i < 2; ++i) {
                const int idx = i * THREADS + tid;
                const int s = idx >> 7;        // 0..3
                const int rem = idx & 127;
                const int k_in = rem >> 2;     // 0..31
                const int c16 = rem & 3;       // 0..3
                const int bk = ks0 + s;
                const size_t blk_idx = (size_t)bk * num_stripes + st;
                const uint8_t *src = wq + blk_idx * (size_t)(32 * HALF_SN) +
                                     (size_t)k_in * HALF_SN + sub_off_b + (c16 << 4);
                ty_cp_async_16(&Wb[(size_t)idx << 4], src, true);
            }
            for (int r = tid; r < RN; r += THREADS) {
                const int ridx = sRowIdx[r];
                const bool ok = ridx >= 0;
                ty_cp_async_4(&As[(size_t)r * SLDS],
                              xs + (size_t)(ok ? ridx : 0) * K32 + ks0, ok);
            }
            // 4 blocks * 128 B = 32 chunks of 16B
            if (tid < 32) {
                const int s = tid >> 3;
                const int c16 = tid & 7;
                const int bk = ks0 + s;
                const size_t blk_idx = (size_t)bk * num_stripes + st;
                const uint8_t *src = ws + blk_idx * (size_t)SN + sub_off_s + (c16 << 4);
                ty_cp_async_16(&Wsb[(size_t)tid << 4], src, true);
            }
        };

        float acc[NTILES][4];
#pragma unroll
        for (int ni = 0; ni < NTILES; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[ni][q] = 0.f;

        const int pre = STAGES - 1 < niter ? STAGES - 1 : niter;
        for (int s = 0; s < pre; ++s) {
            load_stage(s, s);
            ty_cp_async_commit();
        }
        const int row0 = warp * 16 + gid;
        const int row1 = row0 + 8;
        const int b0 = row0 >> 1;
        const int b1 = row1 >> 1;
        const int sh0 = (row0 & 1) ? 4 : 0;
        const int sh1 = (row1 & 1) ? 4 : 0;

        for (int kt = 0; kt < niter; ++kt) {
            if (kt + STAGES - 2 < niter) ty_cp_async_wait<STAGES - 2>();
            else ty_cp_async_wait<0>();
            __syncthreads();
            const int buf = kt % STAGES;
            const uint8_t *Wb = sW + (size_t)buf * W_STAGE_BYTES;
            const uint8_t *Wsb = sWs + (size_t)buf * WS_STAGE_BYTES;
            const uint8_t *Ab = sA + (size_t)buf * RN * ASTRIDE;
            const uint8_t *As = sAs + (size_t)buf * RN * SLDS;

            uint32_t sfa = 0u, sfb[NTILES];
            if (tig == 0) {
                sfa = (uint32_t)Wsb[0 * WM + row0] | ((uint32_t)Wsb[1 * WM + row0] << 8) |
                      ((uint32_t)Wsb[2 * WM + row0] << 16) | ((uint32_t)Wsb[3 * WM + row0] << 24);
            } else if (tig == 1) {
                sfa = (uint32_t)Wsb[0 * WM + row1] | ((uint32_t)Wsb[1 * WM + row1] << 8) |
                      ((uint32_t)Wsb[2 * WM + row1] << 16) | ((uint32_t)Wsb[3 * WM + row1] << 24);
            }
#pragma unroll
            for (int ni = 0; ni < NTILES; ++ni) {
                const int c0r = ni * 8 + gid;
                sfb[ni] = (tig == 0) ? *reinterpret_cast<const uint32_t *>(&As[c0r * SLDS]) : 0u;
            }

            auto e2m1_reg = [&](uint32_t c) -> uint32_t {
                const uint32_t mag = (uint32_t)((E2M1_TO_E4M3_LUT >> ((c & 7u) << 3)) & 0xffu);
                return mag | ((c & 8u) << 4);
            };
            auto pack4 = [&](const uint8_t *blk_w, int kbase, int bidx, int sh) -> uint32_t {
                const uint32_t e0 = e2m1_reg((blk_w[(kbase + 0) * HALF_WM + bidx] >> sh) & 0xfu);
                const uint32_t e1 = e2m1_reg((blk_w[(kbase + 1) * HALF_WM + bidx] >> sh) & 0xfu);
                const uint32_t e2 = e2m1_reg((blk_w[(kbase + 2) * HALF_WM + bidx] >> sh) & 0xfu);
                const uint32_t e3 = e2m1_reg((blk_w[(kbase + 3) * HALF_WM + bidx] >> sh) & 0xfu);
                return e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
            };

            auto run_ks = [&](int s, auto bid_tag) {
                constexpr int BID = decltype(bid_tag)::value;
                const int kb = s * 32;
                const uint8_t *blk_w = Wb + (size_t)s * (32 * HALF_WM);
                const uint32_t af[4] = {
                    pack4(blk_w, tig * 4, b0, sh0),
                    pack4(blk_w, tig * 4, b1, sh1),
                    pack4(blk_w, 16 + tig * 4, b0, sh0),
                    pack4(blk_w, 16 + tig * 4, b1, sh1),
                };
#pragma unroll
                for (int ni = 0; ni < NTILES; ++ni) {
                    const int c0r = ni * 8 + gid;
                    uint32_t bf[2];
                    bf[0] = *reinterpret_cast<const uint32_t *>(
                        &Ab[(size_t)c0r * ASTRIDE + kb + tig * 4]);
                    bf[1] = *reinterpret_cast<const uint32_t *>(
                        &Ab[(size_t)c0r * ASTRIDE + kb + 16 + tig * 4]);
                    nemo::mma_m16n8k32_mxfp8<BID>(acc[ni], af, bf, sfa, sfb[ni]);
                }
            };
            run_ks(0, std::integral_constant<int, 0>{});
            run_ks(1, std::integral_constant<int, 1>{});
            run_ks(2, std::integral_constant<int, 2>{});
            run_ks(3, std::integral_constant<int, 3>{});
            const int nxt = kt + STAGES - 1;
            if (nxt < niter) {
                load_stage(nxt, nxt % STAGES);
                ty_cp_async_commit();
            }
        }
        __syncthreads();

        const int weight_col = n0 + warp * 16 + gid;
#pragma unroll
        for (int ni = 0; ni < NTILES; ++ni) {
            const int t0 = ni * 8 + 2 * tig;
            if (t0 < cnt) {
                if (weight_col < N) out[(size_t)(p0 + t0) * N + weight_col] = acc[ni][0];
                if (weight_col + 8 < N) out[(size_t)(p0 + t0) * N + weight_col + 8] = acc[ni][2];
            }
            if (t0 + 1 < cnt) {
                if (weight_col < N) out[(size_t)(p0 + t0 + 1) * N + weight_col] = acc[ni][1];
                if (weight_col + 8 < N)
                    out[(size_t)(p0 + t0 + 1) * N + weight_col + 8] = acc[ni][3];
            }
        }
        __syncthreads();
    }
    (void)stage_bytes;
}

template <int SN>
static int launch_expert_w2_kmajor(const uint8_t *xq, const uint8_t *xs,
                                   const nemo::ExpertPtrs *table, const int *expert_offset,
                                   const int *expert_count, float *out, int N, int K, int experts,
                                   void *stream) {
    constexpr int WM = 128, RN = 128, ST = 3, TH = 256;
    constexpr size_t smem_bytes =
        (size_t)ST * (4 * 32 * (WM / 2) + 4 * WM + (size_t)RN * (128 + 16) + (size_t)RN * 8);
    static bool attr = false;
    if (!attr) {
        TY_CHECK(cudaFuncSetAttribute(k_nemo_expert_w2_kmajor_gemm<WM, RN, ST, TH, SN>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      (int)smem_bytes));
        attr = true;
    }
    const dim3 g((N + WM - 1) / WM, experts);
    k_nemo_expert_w2_kmajor_gemm<WM, RN, ST, TH, SN><<<g, TH, smem_bytes, (cudaStream_t)stream>>>(
        xq, xs, table, expert_offset, expert_count, out, N, K);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_expert_w2_mxfp4(const void *mid_q, const void *mid_s, const void *table,
                                       const int *expert_offset, const int *expert_count, float *out,
                                       int N, int K, int experts, void *stream) {
    if (N <= 0 || K <= 0 || (K % 128) != 0 || (N % 32) != 0) return -1;
    if (((((uintptr_t)mid_q) | ((uintptr_t)table)) & 15) != 0) return -1;
    return launch_expert<false>(
        (const uint8_t *)mid_q, (const uint8_t *)mid_s, (const nemo::ExpertPtrs *)table,
        expert_offset, expert_count, nullptr, out, nullptr, N, K, experts, stream);
}

extern "C" int ty_nemo_expert_w2_kmajor_mxfp4(const void *mid_q, const void *mid_s,
                                              const void *table, const int *expert_offset,
                                              const int *expert_count, float *out, int N, int K,
                                              int experts, void *stream) {
    if (N <= 0 || K <= 0 || (K % 128) != 0 || (N % 128) != 0) return -1;
    if (((((uintptr_t)mid_q) | ((uintptr_t)table)) & 15) != 0) return -1;
    if ((N % 256) == 0) {
        return launch_expert_w2_kmajor<256>((const uint8_t *)mid_q, (const uint8_t *)mid_s,
                                            (const nemo::ExpertPtrs *)table, expert_offset,
                                            expert_count, out, N, K, experts, stream);
    }
    return launch_expert_w2_kmajor<128>((const uint8_t *)mid_q, (const uint8_t *)mid_s,
                                        (const nemo::ExpertPtrs *)table, expert_offset,
                                        expert_count, out, N, K, experts, stream);
}

template <int BM, int BN, int NWM, int NWN>
static int launch_dense(const uint8_t *xq, const uint8_t *xs, const uint8_t *wq,
                        const uint8_t *ws, bf16 *out, int M, int N, int K, void *stream) {
    constexpr int DROW = 128 + 16;
    constexpr size_t smem = (size_t)2 * BM * DROW + (size_t)2 * BN * DROW +
                            (size_t)2 * BM * 8 + (size_t)2 * BN * 8;
    static bool attr = false;
    if (!attr) {
        TY_CHECK(cudaFuncSetAttribute(k_nemo_fp8_prefill_gemm<BM, BN, NWM, NWN>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr = true;
    }
    const dim3 grid((unsigned)((N + BN - 1) / BN), (unsigned)((M + BM - 1) / BM));
    k_nemo_fp8_prefill_gemm<BM, BN, NWM, NWN><<<grid, NWM * NWN * 32, smem,
                                               (cudaStream_t)stream>>>(xq, xs, wq, ws, out, M, N,
                                                                       K);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_fp8_prefill_gemm(const void *xq, const void *xs, const void *wq,
                                        const void *ws, void *out, int M, int N, int K,
                                        void *stream) {
    if (M <= 0) return 0;
    if (N <= 0 || K <= 0 || (K % 128) != 0 || (N % 64) != 0) return -1;
    if ((((uintptr_t)xq | (uintptr_t)wq) & 15) != 0) return -1;
    if (N >= 8192)
        return launch_dense<256, 64, 4, 2>((const uint8_t *)xq, (const uint8_t *)xs,
                                           (const uint8_t *)wq, (const uint8_t *)ws, (bf16 *)out,
                                           M, N, K, stream);
    return launch_dense<128, 128, 4, 4>((const uint8_t *)xq, (const uint8_t *)xs,
                                        (const uint8_t *)wq, (const uint8_t *)ws, (bf16 *)out,
                                        M, N, K, stream);
}
