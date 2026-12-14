// Fused hyper-connection mix for prefill-sized T.
//
// The unfused path (crates/tenyak-engine/src/hc.rs) is
//
//   normed = bf16((x * inv[t,c]) * (1 + w_norm))            [T, hc*h]   rmsnorm per stream
//   low    = bf16(silu(bf16(normed @ w_down^T) * 1/hc))     [T, low]
//   mix_w  = bf16(low @ w_up^T)                             [T, hc*h]
//   mixed  = bf16(sum_c bf16(bf16(sigmoid(mix_w)) * normed) / hc)   [T, h]
//   inj    = bf16(2 * bf16(sigmoid(bf16(bf16(normed @ w_inj^T) * 1/hc))))  [T, hc]
//
// and moves ~590 MB per call at T=4096: `normed` is written once and read three
// times, `mix_w` is written and read once.  Here neither is ever stored:
//
//   k_hc_down    reads x once, normalises each smem stage in place (so the
//                bf16 rounding of `normed` is exactly upstream's), runs the
//                down projection on mma.sync and accumulates the 4-wide inject
//                dot on CUDA cores from the same normalised smem stage;
//   k_hc_up_mix  runs the up projection per stream on mma.sync and, in the
//                epilogue, recomputes `normed` from x and folds the sigmoid,
//                the product and the stream mean into registers.
//
// The per-(row, stream) inverse RMS comes from k_hc_stats, or from
// k_hc_post_stats, which is hc_post (the residual update that writes x in the
// first place) also reducing the sum of squares of the values it stores.
//
// Every bf16 rounding point of the unfused path is kept; only fp32 summation
// orders differ (mma vs cuBLAS, and the RMS reduction).

#include <cstdint>
#include <cstdlib>

#define PDL_GROUP 64
#include "tenyak_api.h"
#include "tenyak_coded_dec.cuh"
#include "tenyak_coded_fmt.h"
#include "tenyak_pdl.cuh"
#include "ty_common.cuh"
#include "ty_mma.cuh"

namespace {

__device__ __forceinline__ float to_f(bf16 v) { return ty_to_f(v); }
__device__ __forceinline__ bf16 to_b(float v) { return ty_to_b(v); }

__device__ __forceinline__ void mma16816(float *d, const uint32_t *a, const uint32_t *b) {
    ty_mma_m16n8k16_bf16(d, a, b[0], b[1]);
}
__device__ __forceinline__ void ldsm_x4(uint32_t *r, const void *addr) {
    ty_ldmatrix_x4(r[0], r[1], r[2], r[3], addr);
}
__device__ __forceinline__ void cp16(void *dst, const void *src, bool valid) {
    ty_cp_async_16(dst, src, valid);
}
__device__ __forceinline__ void cp_commit() { ty_cp_async_commit(); }
template <int N> __device__ __forceinline__ void cp_wait() { ty_cp_async_wait<N>(); }
// [rows][64] bf16 tile: 8 chunks of 16 B per row, chunk ^= row & 7
__device__ __forceinline__ int sw(int row, int chunk) {
    return row * 64 + ((chunk ^ (row & 7)) << 3);
}

constexpr int HC_NT = 256; // 8 warps

// ------------------------------------------------------------------ stats

// inv[r, c] = rsqrt(mean(x[r, c, :]^2) + eps), one block per row.
__global__ __launch_bounds__(HC_NT) void k_hc_stats(const bf16 *__restrict__ x,
                                                    float *__restrict__ inv, int rows, int h,
                                                    int hc, float eps) {
    pdl_trigger();
    pdl_wait_launder(x, inv);
    const int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float red[4][HC_NT / 32];
    const bf16 *xr = x + (size_t)r * hc * h;
    for (int c = 0; c < hc; ++c) {
        float s = 0.f;
        for (int i = threadIdx.x * 8; i < h; i += HC_NT * 8) {
            const uint4 v = *reinterpret_cast<const uint4 *>(xr + (size_t)c * h + i);
            const bf16 *b = reinterpret_cast<const bf16 *>(&v);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const float f = to_f(b[q]);
                s += f * f;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        if ((threadIdx.x & 31) == 0) red[c][threadIdx.x >> 5] = s;
    }
    __syncthreads();
    if (threadIdx.x < hc) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < HC_NT / 32; ++w) s += red[threadIdx.x][w];
        inv[(size_t)r * hc + threadIdx.x] = rsqrtf(s / (float)h + eps);
    }
}

// out[r, c, :] = bf16(hyper[r, c, :] + bf16(block_out[r, :] * inj[r, c])), and the
// inverse RMS of each stored stream.  Exactly k_hc_post's arithmetic; in place
// (out == hyper) is fine because every element is read and written by the same
// thread.
//
// PS (per stream): grid (rows, hc), block (r, c) does stream c alone.  Each
// stream's reduction is the same sequence of operations as in the one-block-
// per-row form (the thread-to-chunk map, the q-order fp32 sum, the xor tree,
// then the warp partials added in warp order by one thread), so the outputs
// are bit-identical; at decode sizes (rows <= 16) it replaces a 4-stream serial
// loop on one block by four blocks that each run one pass.
template <bool PS>
__global__ __launch_bounds__(HC_NT) void k_hc_post_stats(
    const bf16 *__restrict__ hyper, const bf16 *__restrict__ block_out,
    const bf16 *__restrict__ inj, bf16 *__restrict__ out, float *__restrict__ inv, int rows,
    int h, int hc, float eps) {
    pdl_trigger();
    pdl_wait_launder(hyper, block_out, inj, out, inv);
    const int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float red[PS ? 1 : 4][HC_NT / 32];
    const bf16 *bo = block_out + (size_t)r * h;
    const int c0 = PS ? blockIdx.y : 0, c1 = PS ? blockIdx.y + 1 : hc;
    for (int c = c0; c < c1; ++c) {
        const float iv = to_f(inj[(size_t)r * hc + c]);
        const size_t base = (size_t)r * hc * h + (size_t)c * h;
        float s = 0.f;
        for (int i = threadIdx.x * 8; i < h; i += HC_NT * 8) {
            const uint4 hv = *reinterpret_cast<const uint4 *>(hyper + base + i);
            const uint4 bv = *reinterpret_cast<const uint4 *>(bo + i);
            const bf16 *hb = reinterpret_cast<const bf16 *>(&hv);
            const bf16 *bb = reinterpret_cast<const bf16 *>(&bv);
            uint4 ov;
            bf16 *ob = reinterpret_cast<bf16 *>(&ov);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const bf16 prod = to_b(to_f(bb[q]) * iv);
                ob[q] = to_b(to_f(hb[q]) + to_f(prod));
                const float f = to_f(ob[q]);
                s += f * f;
            }
            *reinterpret_cast<uint4 *>(out + base + i) = ov;
        }
        if (inv) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
            if ((threadIdx.x & 31) == 0) red[PS ? 0 : c][threadIdx.x >> 5] = s;
        }
    }
    if (!inv) return;
    __syncthreads();
    if constexpr (PS) {
        if (threadIdx.x == 0) {
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < HC_NT / 32; ++w) s += red[0][w];
            inv[(size_t)r * hc + blockIdx.y] = rsqrtf(s / (float)h + eps);
        }
    } else if (threadIdx.x < hc) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < HC_NT / 32; ++w) s += red[threadIdx.x][w];
        inv[(size_t)r * hc + threadIdx.x] = rsqrtf(s / (float)h + eps);
    }
}

// ------------------------------------------------------------------- down

// low[t, n] for n in [n0, n0+128), and (blockIdx.x == 0) inj[t, 0..3].
// 64 x 128 tile, BK 64, 8 warps as 2 (M) x 4 (N), each warp 32 x 32.
// Two blocks per SM (2 x 48 KB smem) so one block's normalise pass and
// barriers overlap the other's mma; at one block per SM with 3-4 stages the
// kernel was 15-20% slower.  On GB10 the L2 delivers only ~1.6 TB/s (~7x
// DRAM), so the weight re-reads per M tile are not free either.
#ifndef HD_STAGES
#define HD_STAGES 2
#endif
#ifndef HD_MINB
#define HD_MINB 2
#endif
constexpr int HD_BM = 64, HD_BN = 128, HD_ST = HD_STAGES;
constexpr int HD_SMEM = HD_ST * (HD_BM + HD_BN) * 64 * 2 + HD_BM * 4 * 4;

__global__ __launch_bounds__(HC_NT, HD_MINB) void k_hc_down(
    const bf16 *__restrict__ x, const float *__restrict__ inv, const bf16 *__restrict__ w_norm,
    const bf16 *__restrict__ w_down, const bf16 *__restrict__ w_inj, bf16 *__restrict__ low,
    bf16 *__restrict__ inj, int T, int h, int hc, int lowr, float inv_hc) {
    extern __shared__ __align__(16) unsigned char smem[];
    bf16 *sA = (bf16 *)smem;                  // [ST][BM][64]
    bf16 *sB = sA + HD_ST * HD_BM * 64;       // [ST][BN][64]
    float *sInv = (float *)(sB + HD_ST * HD_BN * 64); // [BM][4]

    const int K = hc * h;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int m0 = blockIdx.y * HD_BM, n0 = blockIdx.x * HD_BN;
    const bool do_inj = (w_inj != nullptr) && blockIdx.x == 0;

    for (int i = tid; i < HD_BM * 4; i += HC_NT) {
        const int r = i >> 2, c = i & 3;
        sInv[i] = (m0 + r < T && c < hc) ? inv[(size_t)(m0 + r) * hc + c] : 0.f;
    }

    auto load = [&](int kt, int st) {
        const int k0 = kt * 64;
        bf16 *a = sA + st * HD_BM * 64;
        bf16 *b = sB + st * HD_BN * 64;
#pragma unroll
        for (int i = 0; i < HD_BM * 8 / HC_NT; ++i) {
            const int cc = i * HC_NT + tid, row = cc >> 3, ch = cc & 7;
            const bool ok = m0 + row < T;
            cp16(a + sw(row, ch), x + (size_t)(ok ? m0 + row : 0) * K + k0 + ch * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < HD_BN * 8 / HC_NT; ++i) {
            const int cc = i * HC_NT + tid, row = cc >> 3, ch = cc & 7;
            cp16(b + sw(row, ch), w_down + (size_t)(n0 + row) * K + k0 + ch * 8, true);
        }
    };

    float ac[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b)
#pragma unroll
            for (int q = 0; q < 4; ++q) ac[a][b][q] = 0.f;
    float pinj[HD_BM * 8 / HC_NT][4];
#pragma unroll
    for (int i = 0; i < HD_BM * 8 / HC_NT; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) pinj[i][j] = 0.f;

    const int niter = K / 64;
#pragma unroll
    for (int s = 0; s < HD_ST - 1; ++s) {
        if (s < niter) load(s, s);
        cp_commit();
    }
    const int ch = tid & 7; // this thread's chunk column in the normalise pass
    // w_norm / w_inj for the normalise pass, fetched one iteration ahead so
    // the load latency hides behind the previous iteration's mma
    uint4 wnext = *reinterpret_cast<const uint4 *>(w_norm + ch * 8);
    uint4 inext[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        inext[j] = (do_inj && j < hc) ? *reinterpret_cast<const uint4 *>(w_inj + (size_t)j * K + ch * 8)
                                      : make_uint4(0, 0, 0, 0);
    for (int kt = 0; kt < niter; ++kt) {
        cp_wait<HD_ST - 2>();
        __syncthreads();
        {
            const int nk = kt + HD_ST - 1;
            if (nk < niter) load(nk, nk % HD_ST);
            cp_commit();
        }
        const int st = kt % HD_ST;
        bf16 *a = sA + st * HD_BM * 64;
        const bf16 *b = sB + st * HD_BN * 64;
        // normalise the A stage in place: bf16((x * inv) * (1 + w))
        {
            const int c = (kt * 64) / h;
            const uint4 wv = wnext;
            uint4 icur[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) icur[j] = inext[j];
            if (kt + 1 < niter) {
                const int k1 = (kt + 1) * 64 + ch * 8;
                wnext = *reinterpret_cast<const uint4 *>(w_norm + k1);
                if (do_inj) {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (j < hc) inext[j] = *reinterpret_cast<const uint4 *>(w_inj + (size_t)j * K + k1);
                }
            }
            const bf16 *wb = reinterpret_cast<const bf16 *>(&wv);
            float w1[8];
#pragma unroll
            for (int q = 0; q < 8; ++q) w1[q] = 1.f + to_f(wb[q]);
            float wi[4][8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bf16 *ib = reinterpret_cast<const bf16 *>(&icur[j]);
#pragma unroll
                for (int q = 0; q < 8; ++q) wi[j][q] = to_f(ib[q]);
            }
#pragma unroll
            for (int i = 0; i < HD_BM * 8 / HC_NT; ++i) {
                const int row = (i * HC_NT + tid) >> 3;
                const float rinv = sInv[row * 4 + c];
                uint4 *p = reinterpret_cast<uint4 *>(a + sw(row, ch));
                uint4 v = *p;
                bf16 *vb = reinterpret_cast<bf16 *>(&v);
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const float t = to_f(vb[q]) * rinv;
                    vb[q] = to_b(t * w1[q]);
                }
                *p = v;
                if (do_inj) {
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const float nv = to_f(vb[q]);
#pragma unroll
                        for (int j = 0; j < 4; ++j) pinj[i][j] += nv * wi[j][q];
                    }
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t af[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int row = wm * 32 + mi * 16 + (lane & 15);
                ldsm_x4(af[mi], a + sw(row, ks * 2 + (lane >> 4)));
            }
            uint32_t bfr[2][4];
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int row = wn * 32 + hh * 16 + (lane & 7) + ((lane >> 4) << 3);
                ldsm_x4(bfr[hh], b + sw(row, ks * 2 + ((lane >> 3) & 1)));
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint32_t bb[2] = {bfr[ni >> 1][2 * (ni & 1)], bfr[ni >> 1][2 * (ni & 1) + 1]};
                    mma16816(ac[mi][ni], af[mi], bb);
                }
        }
    }
    cp_wait<0>();

    // low = bf16(silu(bf16(acc) * inv_hc))
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int hq = 0; hq < 2; ++hq) {
                const int m = m0 + wm * 32 + mi * 16 + (lane >> 2) + hq * 8;
                const int n = n0 + wn * 32 + ni * 8 + 2 * (lane & 3);
                if (m >= T) continue;
                bf16 o[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float v = to_f(to_b(ac[mi][ni][hq * 2 + j])) * inv_hc;
                    o[j] = to_b(v / (1.f + expf(-v)));
                }
                *reinterpret_cast<__nv_bfloat162 *>(low + (size_t)m * lowr + n) =
                    __halves2bfloat162(o[0], o[1]);
            }

    if (do_inj) {
        // the 8 threads of a row are 8 consecutive lanes
#pragma unroll
        for (int i = 0; i < HD_BM * 8 / HC_NT; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = pinj[i][j];
                v += __shfl_xor_sync(0xffffffff, v, 1);
                v += __shfl_xor_sync(0xffffffff, v, 2);
                v += __shfl_xor_sync(0xffffffff, v, 4);
                pinj[i][j] = v;
            }
            const int row = (i * HC_NT + tid) >> 3;
            if (ch == 0 && m0 + row < T) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j >= hc) break;
                    const bf16 g = to_b(pinj[i][j]);
                    const bf16 sc = to_b(to_f(g) * inv_hc);
                    const bf16 sg = to_b(1.f / (1.f + expf(-to_f(sc))));
                    inj[(size_t)(m0 + row) * hc + j] = to_b(2.f * to_f(sg));
                }
            }
        }
    }
}

// ----------------------------------------------------------------- up+mix

// mixed[t, n] for 128 x 64 tiles: for each stream c the K=256 up projection
// on mma.sync, then the gate / product / mean in the epilogue.  A block owns
// one 128-row M tile and walks `ntb` N tiles, so `low` for its rows is loaded
// into smem once and the w_up pipeline (64 x 64 stages: N tile x stream x 4
// K-steps) runs without a break between tiles.  x for stream c is fetched into
// registers at the start of c, so the DRAM latency hides behind c's K-steps.
#ifndef HU_BMX
#define HU_BMX 64
#endif
#ifndef HU_STAGES
#define HU_STAGES 2
#endif
#ifndef HU_MINB
#define HU_MINB 2
#endif
constexpr int HU_BM = HU_BMX, HU_BN = 64, HU_ST = HU_STAGES, HU_K = 256;
constexpr int HU_WM = HU_BM / 4, HU_MI = HU_WM / 16;
constexpr int HU_SMEM = (HU_BM * HU_K + HU_ST * HU_BN * 64) * 2 + HU_BM * 4 * 4;

__global__ __launch_bounds__(HC_NT, HU_MINB) void k_hc_up_mix(
    const bf16 *__restrict__ low, const bf16 *__restrict__ w_up, const bf16 *__restrict__ x,
    const float *__restrict__ inv, const bf16 *__restrict__ w_norm, bf16 *__restrict__ mixed,
    int T, int h, int hc, int ntb) {
    extern __shared__ __align__(16) unsigned char smem[];
    bf16 *sA = (bf16 *)smem;                        // [4][BM][64]
    bf16 *sB = sA + HU_BM * HU_K;                   // [ST][BN][64]
    float *sInv = (float *)(sB + HU_ST * HU_BN * 64); // [BM][4]

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1; // 4 (M) x 2 (N), warp tile 32 x 32
    const int m0 = blockIdx.y * HU_BM;
    const int nbase = blockIdx.x * ntb * HU_BN;
    const int K = hc * h;

    for (int i = tid; i < HU_BM * 4; i += HC_NT) {
        const int r = i >> 2, c = i & 3;
        sInv[i] = (m0 + r < T && c < hc) ? inv[(size_t)(m0 + r) * hc + c] : 0.f;
    }
    // all of `low` for the tile, in the first commit group
#pragma unroll 4
    for (int i = 0; i < HU_BM * 32 / HC_NT; ++i) {
        const int cc = i * HC_NT + tid, row = cc >> 5, kc = cc & 31;
        const int kt = kc >> 3, chh = kc & 7;
        const bool ok = m0 + row < T;
        cp16(sA + kt * HU_BM * 64 + sw(row, chh),
             low + (size_t)(ok ? m0 + row : 0) * HU_K + kc * 8, ok);
    }
    const int per_tile = hc * 4;
    auto load = [&](int it, int st) {
        const int nt = it / per_tile, rem = it - nt * per_tile;
        const int c = rem >> 2, kt = rem & 3;
        const int n0 = nbase + nt * HU_BN;
        bf16 *b = sB + st * HU_BN * 64;
#pragma unroll
        for (int i = 0; i < HU_BN * 8 / HC_NT; ++i) {
            const int cc = i * HC_NT + tid, row = cc >> 3, chh = cc & 7;
            cp16(b + sw(row, chh), w_up + (size_t)(c * h + n0 + row) * HU_K + kt * 64 + chh * 8,
                 true);
        }
    };
    const int niter = per_tile * ntb;
#pragma unroll
    for (int s = 0; s < HU_ST - 1; ++s) {
        if (s < niter) load(s, s);
        cp_commit();
    }

    int it = 0;
    for (int nt = 0; nt < ntb; ++nt) {
        const int n0 = nbase + nt * HU_BN;
        float mac[HU_MI][4][4];
#pragma unroll
        for (int a = 0; a < HU_MI; ++a)
#pragma unroll
            for (int b = 0; b < 4; ++b)
#pragma unroll
                for (int q = 0; q < 4; ++q) mac[a][b][q] = 0.f;

        for (int c = 0; c < hc; ++c) {
            // prefetch x[m, c, n..n+1] and (1 + w_norm) for this stream
            uint32_t xr[HU_MI][4][2];
            float w1[4][2];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int n = n0 + wn * 32 + ni * 8 + 2 * (lane & 3);
                const __nv_bfloat162 wv =
                    *reinterpret_cast<const __nv_bfloat162 *>(w_norm + (size_t)c * h + n);
                w1[ni][0] = 1.f + __low2float(wv);
                w1[ni][1] = 1.f + __high2float(wv);
#pragma unroll
                for (int mi = 0; mi < HU_MI; ++mi)
#pragma unroll
                    for (int hq = 0; hq < 2; ++hq) {
                        const int m = m0 + wm * HU_WM + mi * 16 + (lane >> 2) + hq * 8;
                        xr[mi][ni][hq] = (m < T) ? __ldcs(reinterpret_cast<const unsigned int *>(
                                                       x + (size_t)m * K + (size_t)c * h + n))
                                                 : 0u;
                    }
            }
            float ac[HU_MI][4][4];
#pragma unroll
            for (int a = 0; a < HU_MI; ++a)
#pragma unroll
                for (int b = 0; b < 4; ++b)
#pragma unroll
                    for (int q = 0; q < 4; ++q) ac[a][b][q] = 0.f;

            for (int kt = 0; kt < 4; ++kt, ++it) {
                cp_wait<HU_ST - 2>();
                __syncthreads();
                {
                    const int nk = it + HU_ST - 1;
                    if (nk < niter) load(nk, nk % HU_ST);
                    cp_commit();
                }
                const bf16 *a = sA + kt * HU_BM * 64;
                const bf16 *b = sB + (it % HU_ST) * HU_BN * 64;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t af[HU_MI][4];
#pragma unroll
                    for (int mi = 0; mi < HU_MI; ++mi) {
                        const int row = wm * HU_WM + mi * 16 + (lane & 15);
                        ldsm_x4(af[mi], a + sw(row, ks * 2 + (lane >> 4)));
                    }
                    uint32_t bfr[2][4];
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                        const int row = wn * 32 + hh * 16 + (lane & 7) + ((lane >> 4) << 3);
                        ldsm_x4(bfr[hh], b + sw(row, ks * 2 + ((lane >> 3) & 1)));
                    }
#pragma unroll
                    for (int mi = 0; mi < HU_MI; ++mi)
#pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            const uint32_t bb[2] = {bfr[ni >> 1][2 * (ni & 1)],
                                                    bfr[ni >> 1][2 * (ni & 1) + 1]};
                            mma16816(ac[mi][ni], af[mi], bb);
                        }
                }
            }
            // epilogue for stream c
#pragma unroll
            for (int mi = 0; mi < HU_MI; ++mi)
#pragma unroll
                for (int hq = 0; hq < 2; ++hq) {
                    const int ml = wm * HU_WM + mi * 16 + (lane >> 2) + hq * 8;
                    const float rinv = sInv[ml * 4 + c];
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const uint32_t xv = xr[mi][ni][hq];
                        const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162 *>(&xv);
                        const float xs[2] = {__low2float(x2), __high2float(x2)};
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const bf16 mw = to_b(ac[mi][ni][hq * 2 + j]);
                            const bf16 gate = to_b(1.f / (1.f + expf(-to_f(mw))));
                            const float t = xs[j] * rinv;
                            const bf16 nv = to_b(t * w1[ni][j]);
                            const bf16 prod = to_b(to_f(gate) * to_f(nv));
                            mac[mi][ni][hq * 2 + j] += to_f(prod);
                        }
                    }
                }
        }
#pragma unroll
        for (int mi = 0; mi < HU_MI; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                for (int hq = 0; hq < 2; ++hq) {
                    const int m = m0 + wm * HU_WM + mi * 16 + (lane >> 2) + hq * 8;
                    const int n = n0 + wn * 32 + ni * 8 + 2 * (lane & 3);
                    if (m >= T) continue;
                    *reinterpret_cast<__nv_bfloat162 *>(mixed + (size_t)m * h + n) =
                        __halves2bfloat162(to_b(mac[mi][ni][hq * 2 + 0] / (float)hc),
                                           to_b(mac[mi][ni][hq * 2 + 1] / (float)hc));
                }
    }
    cp_wait<0>();
}

// ------------------------------------------------------------- small T
//
// Decode / MTP-verify sized calls (T <= 16).  The unfused path is eight launches
// per hyper-connection (80 per token) and several of them run 1-4 blocks; here
// it is two weight-streaming kernels.  Same rounding points as above.

constexpr int HS_TG = 4;     // tokens per pass (smem holds their normed rows)
#ifndef HS_RPB_DEF
#define HS_RPB_DEF 3
#endif
#ifndef HS_MINB
#define HS_MINB 2
#endif
constexpr int HS_RPB = HS_RPB_DEF; // down/inject rows per block
constexpr int HS_KIT = 4;
#ifndef HS_UP_NP
#define HS_UP_NP 1
#endif    // K <= HS_KIT * 2048

// low[t, r] (r < lowr) and inj[t, r - lowr] for this block's rows, from x and
// its per-stream inverse RMS `inv` [T, hc] (written by hc_post_stats or
// hc_stats, in the same order a block-wide reduction here would use).  One
// pass: a thread's 16-byte chunk i of a weight row lines up with chunk i of
// every token's row, so it normalises its own chunks of x in registers and
// dots them straight away -- no shared copy of the rows, nothing re-read, and
// the work per extra token is a handful of independent L2 loads.  Each
// (row, token) sum runs over the chunks in the same order whatever T is, so a
// row's outputs do not depend on how many rows share the call.
template <int TM>
__global__ __launch_bounds__(HC_NT, HS_MINB) void k_hcs_down(
    const bf16 *__restrict__ x, const float *__restrict__ inv, const bf16 *__restrict__ w_norm,
    const bf16 *__restrict__ w_down, const bf16 *__restrict__ w_inj, bf16 *__restrict__ low,
    bf16 *__restrict__ inj, int T, int h, int hc, int lowr, int nrows, float inv_hc) {
    __shared__ float part[HS_RPB][TM][HC_NT / 32];
    const int K = hc * h;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = blockIdx.x * HS_RPB;
    pdl_trigger();
    // This block's weight rows and the norm weight, issued before the PDL wait
    // so their DRAM latency overlaps the previous kernel (K <= HS_KIT * 2048,
    // checked by ty_hc_small_ok).
    uint4 wreg[HS_RPB][HS_KIT];
#pragma unroll
    for (int r = 0; r < HS_RPB; ++r) {
        const int row = r0 + r;
        const bf16 *wr = (row < lowr) ? w_down + (size_t)row * K
                                      : w_inj + (size_t)((row < nrows ? row : lowr) - lowr) * K;
#pragma unroll
        for (int it = 0; it < HS_KIT; ++it) {
            const int i = it * HC_NT * 8 + tid * 8;
            wreg[r][it] = (row < nrows && i < K) ? __ldcs(reinterpret_cast<const uint4 *>(wr + i))
                                                 : make_uint4(0, 0, 0, 0);
        }
    }
    pdl_wait_launder(x, inv, low, inj);

    // tokens in groups of G (4 x 16-byte loads in flight per token, and the
    // group's sums, fit the register budget next to the weights)
    constexpr int G = TM < 4 ? TM : 4;
#pragma unroll 1
    for (int g0 = 0; g0 < T; g0 += G) {
        float acc[HS_RPB][G];
#pragma unroll
        for (int r = 0; r < HS_RPB; ++r)
#pragma unroll
            for (int tt = 0; tt < G; ++tt) acc[r][tt] = 0.f;
#pragma unroll
        for (int tt = 0; tt < G; ++tt) {
            if (g0 + tt >= T) break;
            const bf16 *xr = x + (size_t)(g0 + tt) * K;
#pragma unroll
            for (int it = 0; it < HS_KIT; ++it) {
                const int i = it * HC_NT * 8 + tid * 8;
                if (i >= K) break;
                const uint4 v = *reinterpret_cast<const uint4 *>(xr + i);
                const float iv = inv[(size_t)(g0 + tt) * hc + i / h];
                const uint4 wnv = __ldg(reinterpret_cast<const uint4 *>(w_norm + i));
                const bf16 *b = reinterpret_cast<const bf16 *>(&v);
                const bf16 *wnb = reinterpret_cast<const bf16 *>(&wnv);
                float nf[8];
#pragma unroll
                for (int q = 0; q < 8; ++q) nf[q] = to_f(to_b((to_f(b[q]) * iv) * (1.f + to_f(wnb[q]))));
#pragma unroll
                for (int r = 0; r < HS_RPB; ++r) {
                    const bf16 *wb = reinterpret_cast<const bf16 *>(&wreg[r][it]);
#pragma unroll
                    for (int q = 0; q < 8; ++q) acc[r][tt] += nf[q] * to_f(wb[q]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < HS_RPB; ++r)
#pragma unroll
            for (int tt = 0; tt < G; ++tt) {
                if (g0 + tt >= T) break;
                float v = acc[r][tt];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
                if (lane == 0) part[r][g0 + tt][warp] = v;
            }
    }
    __syncthreads();
    if (tid < HS_RPB * T) {
        const int r = tid / T, t = tid % T;
        const int row = r0 + r;
        if (row < nrows) {
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < HC_NT / 32; ++w) v += part[r][t][w];
            if (row < lowr) {
                const float u = to_f(to_b(v)) * inv_hc;
                low[(size_t)t * lowr + row] = to_b(u / (1.f + expf(-u)));
            } else {
                const bf16 sc = to_b(to_f(to_b(v)) * inv_hc);
                const bf16 sg = to_b(1.f / (1.f + expf(-to_f(sc))));
                inj[(size_t)t * hc + (row - lowr)] = to_b(2.f * to_f(sg));
            }
        }
    }
}

// mixed[t, n]: NP consecutive n per warp (8 warps per block), the four stream
// dots of length lowr split over the lanes, then gate / product / mean.  TM
// bounds T, so the accumulators are sized to the call.  All of a warp's
// weight chunks are loaded before the PDL wait.
template <int TM, int NP>
__global__ __launch_bounds__(HC_NT) void k_hcs_up_mix(
    const bf16 *__restrict__ low, const bf16 *__restrict__ w_up, const bf16 *__restrict__ x,
    const float *__restrict__ inv, const bf16 *__restrict__ w_norm, bf16 *__restrict__ mixed,
    int T, int h, int hc, int lowr) {
    extern __shared__ __align__(16) unsigned char smem[];
    bf16 *sL = (bf16 *)smem; // [T][lowr]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int K = hc * h;
    const int nb = (blockIdx.x * (HC_NT / 32) + warp) * NP;
    pdl_trigger();
    uint4 wpre[NP][4];
#pragma unroll
    for (int j = 0; j < NP; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c)
            wpre[j][c] = (nb + j < h && c < hc && lane * 8 < lowr)
                             ? __ldcs(reinterpret_cast<const uint4 *>(w_up + (size_t)(c * h + nb + j) * lowr + lane * 8))
                             : make_uint4(0, 0, 0, 0);
    pdl_wait_launder(low, x, inv, mixed);
    // x, inv and the norm weight for every (token, stream) this warp needs,
    // one per lane (lane = 4 t + c), so the epilogue does not wait on them
    // (tokens 8..15, when TM > 8, in a second set: lane = 4 (t - 8) + c)
    constexpr int XS = TM > 8 ? 2 : 1;
    float xpre[XS][NP], ivpre[XS], w1pre[NP];
#pragma unroll
    for (int xs = 0; xs < XS; ++xs) {
        const int tt = (lane >> 2) + 8 * xs, cc = lane & 3;
        const bool ok = tt < T && cc < hc;
        ivpre[xs] = ok ? inv[(size_t)tt * hc + cc] : 0.f;
#pragma unroll
        for (int j = 0; j < NP; ++j) {
            const int n = nb + j;
            xpre[xs][j] = (ok && n < h) ? to_f(x[(size_t)tt * K + (size_t)cc * h + n]) : 0.f;
        }
    }
#pragma unroll
    for (int j = 0; j < NP; ++j) {
        const int n = nb + j;
        w1pre[j] = (lane < hc && n < h) ? 1.f + to_f(w_norm[(size_t)lane * h + n]) : 0.f;
    }
    for (int i = tid * 8; i < T * lowr; i += HC_NT * 8)
        *reinterpret_cast<uint4 *>(sL + i) = *reinterpret_cast<const uint4 *>(low + i);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NP; ++j) {
        const int n = nb + j;
        if (n >= h) break;
        float accm[TM];
#pragma unroll
        for (int t = 0; t < TM; ++t) accm[t] = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c >= hc) break;
            // each weight chunk is loaded once and dotted with every token's low
            const bf16 *wr = w_up + (size_t)(c * h + n) * lowr;
            float d[TM];
#pragma unroll
            for (int t = 0; t < TM; ++t) d[t] = 0.f;
            for (int k = lane * 8; k < lowr; k += 256) {
                const uint4 wv = (k == lane * 8) ? wpre[j][c] : *reinterpret_cast<const uint4 *>(wr + k);
                const bf16 *wb = reinterpret_cast<const bf16 *>(&wv);
                float wf[8];
#pragma unroll
                for (int q = 0; q < 8; ++q) wf[q] = to_f(wb[q]);
#pragma unroll
                for (int t = 0; t < TM; ++t) {
                    if (t >= T) break;
                    const uint4 lv = *reinterpret_cast<const uint4 *>(sL + (size_t)t * lowr + k);
                    const bf16 *lb = reinterpret_cast<const bf16 *>(&lv);
#pragma unroll
                    for (int q = 0; q < 8; ++q) d[t] += wf[q] * to_f(lb[q]);
                }
            }
            const float w1 = __shfl_sync(0xffffffffu, w1pre[j], c);
#pragma unroll
            for (int t = 0; t < TM; ++t) {
                if (t >= T) break;
                float v = d[t];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
                const bf16 mw = to_b(v);
                const bf16 gate = to_b(1.f / (1.f + expf(-to_f(mw))));
                const int xs = t >= 8 ? 1 : 0;
                const float xv = __shfl_sync(0xffffffffu, xpre[xs < XS ? xs : 0][j], (t & 7) * 4 + c);
                const float ivv = __shfl_sync(0xffffffffu, ivpre[xs < XS ? xs : 0], (t & 7) * 4 + c);
                const bf16 nv = to_b((xv * ivv) * w1);
                accm[t] += to_f(to_b(to_f(gate) * to_f(nv)));
            }
        }
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (t >= T) break;
            if (lane == 0) mixed[(size_t)t * h + n] = to_b(accm[t] / (float)hc);
        }
    }
}

// ------------------------------------------------------- small T, coded weights
//
// The two kernels above reading the down and up weights from their lossless
// 12-bit coded copy (#71; layout and codec: tenyak_coded_fmt.h, tenyak_coded_dec.cuh).
// A thread fetches exactly the 16-byte chunk the raw kernel fetches, decodes it
// to the same bf16 bit pattern, and from there runs the raw kernel's arithmetic
// unchanged (same fmaf chain, same shuffle tree, same cross-warp sum), so every
// output bit is the raw kernel's.  The copy is 0.758x the bytes of a matrix
// (plus its raw-block reserve in the slab).
//
// `cw` / `rawtab` / `base4` are one CodedMat of the pack; the blocks are 1,024
// weights of one row (KS = 1), `nblk` per row.

// A weight chunk (lane, t) of the coded block at `blk`, in registers.
__device__ __forceinline__ uint4 hc_coded_chunk(const uint8_t *blk, const uint4 *rawtab, uint32_t base4,
                                                int lane, int t) {
    using namespace ty_coded;
    const uint2 lo = __ldcs(reinterpret_cast<const uint2 *>(blk + (lane * 4 + t) * 8));
    const uint32_t nw = __ldcs(reinterpret_cast<const unsigned *>(blk + 1024 + (lane * 4 + t) * 4));
    const uint4 tr = __ldcs(reinterpret_cast<const uint4 *>(blk + TRAILER_OFF));
    uint4 wv = coded_decode8(lo.x, lo.y, nw, base4);
    const uint32_t cnt = tr.x;  // warp-uniform: every lane of a warp reads the same block
    if (cnt != 0u) {
        if (cnt == RAW_FLAG) {
            wv = __ldcs(rawtab + (size_t)tr.y * BLK_CHUNKS + lane * 4 + t);
        } else {
            coded_patch(wv, tr.y, lane, t);
            if (cnt > 1) coded_patch(wv, tr.z, lane, t);
            if (cnt > 2) coded_patch(wv, tr.w, lane, t);
        }
    }
    return wv;
}

// k_hcs_down with the down rows (row < lowr) from the coded copy; the inject
// rows stay raw, so the block holding rows 255..257 mixes the two.  Thread tid's
// chunk i = it * 256 + tid is block 2 * it + (tid >> 7) of the row, lane tid & 31,
// t = (tid >> 5) & 3.  Rows and blocks past the end are skipped as in the raw
// kernel (K is a multiple of 1,024, so i < K is exactly block < nblk).  The
// decode runs above the PDL wait with the loads: the weights are constants.
template <int TM>
__global__ __launch_bounds__(HC_NT, HS_MINB) void k_hcs_down_coded(
    const bf16 *__restrict__ x, const float *__restrict__ inv, const bf16 *__restrict__ w_norm,
    const uint8_t *__restrict__ cw, const uint4 *__restrict__ rawtab, uint32_t base4, int nblk,
    const bf16 *__restrict__ w_inj, bf16 *__restrict__ low, bf16 *__restrict__ inj, int T, int h,
    int hc, int lowr, int nrows, float inv_hc) {
    __shared__ float part[HS_RPB][TM][HC_NT / 32];
    const int K = hc * h;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = blockIdx.x * HS_RPB;
    pdl_trigger();
    uint4 wreg[HS_RPB][HS_KIT];
#pragma unroll
    for (int r = 0; r < HS_RPB; ++r) {
        const int row = r0 + r;
#pragma unroll
        for (int it = 0; it < HS_KIT; ++it) {
            const int i = it * HC_NT * 8 + tid * 8;
            uint4 wv = make_uint4(0, 0, 0, 0);
            if (row < lowr && i < K) {
                const uint8_t *blk = cw + ((size_t)row * nblk + 2 * it + (tid >> 7)) * ty_coded::BLK;
                wv = hc_coded_chunk(blk, rawtab, base4, lane, warp & 3);
            } else if (row >= lowr && row < nrows && i < K) {
                wv = __ldcs(reinterpret_cast<const uint4 *>(w_inj + (size_t)(row - lowr) * K + i));
            }
            wreg[r][it] = wv;
        }
    }
    pdl_wait_launder(x, inv, low, inj);

    // from here on k_hcs_down, unchanged
    constexpr int G = TM < 4 ? TM : 4;
#pragma unroll 1
    for (int g0 = 0; g0 < T; g0 += G) {
        float acc[HS_RPB][G];
#pragma unroll
        for (int r = 0; r < HS_RPB; ++r)
#pragma unroll
            for (int tt = 0; tt < G; ++tt) acc[r][tt] = 0.f;
#pragma unroll
        for (int tt = 0; tt < G; ++tt) {
            if (g0 + tt >= T) break;
            const bf16 *xr = x + (size_t)(g0 + tt) * K;
#pragma unroll
            for (int it = 0; it < HS_KIT; ++it) {
                const int i = it * HC_NT * 8 + tid * 8;
                if (i >= K) break;
                const uint4 v = *reinterpret_cast<const uint4 *>(xr + i);
                const float iv = inv[(size_t)(g0 + tt) * hc + i / h];
                const uint4 wnv = __ldg(reinterpret_cast<const uint4 *>(w_norm + i));
                const bf16 *b = reinterpret_cast<const bf16 *>(&v);
                const bf16 *wnb = reinterpret_cast<const bf16 *>(&wnv);
                float nf[8];
#pragma unroll
                for (int q = 0; q < 8; ++q) nf[q] = to_f(to_b((to_f(b[q]) * iv) * (1.f + to_f(wnb[q]))));
#pragma unroll
                for (int r = 0; r < HS_RPB; ++r) {
                    const bf16 *wb = reinterpret_cast<const bf16 *>(&wreg[r][it]);
#pragma unroll
                    for (int q = 0; q < 8; ++q) acc[r][tt] += nf[q] * to_f(wb[q]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < HS_RPB; ++r)
#pragma unroll
            for (int tt = 0; tt < G; ++tt) {
                if (g0 + tt >= T) break;
                float v = acc[r][tt];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
                if (lane == 0) part[r][g0 + tt][warp] = v;
            }
    }
    __syncthreads();
    if (tid < HS_RPB * T) {
        const int r = tid / T, t = tid % T;
        const int row = r0 + r;
        if (row < nrows) {
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < HC_NT / 32; ++w) v += part[r][t][w];
            if (row < lowr) {
                const float u = to_f(to_b(v)) * inv_hc;
                low[(size_t)t * lowr + row] = to_b(u / (1.f + expf(-u)));
            } else {
                const bf16 sc = to_b(to_f(to_b(v)) * inv_hc);
                const bf16 sg = to_b(1.f / (1.f + expf(-to_f(sc))));
                inj[(size_t)t * hc + (row - lowr)] = to_b(2.f * to_f(sg));
            }
        }
    }
}

// k_hcs_up_mix with w_up from the coded copy.  w_up [hc*h, 256] is contiguous,
// so it is also the matrix [hc*h/4, 1024]: flat row R holds the four consecutive
// columns n = 4m..4m+3 of one stream c (R = c * h/4 + m), and the raw kernel's
// lane l chunk of column 4m+j is that block's chunk (lane l, t = j).
// COLS = 4: a warp owns the four columns of one flat row; per stream it loads
// its lanes' 32 B of low bytes, 16 B of codes and the block's trailer (all
// coalesced) and decodes the four chunks above the PDL wait.
// COLS = 1: a warp owns one column, as in the raw kernel (NP = 1); the four
// warps of a flat row read t = 0..3 of the same block, which L1 serves.
// Either way the per-column body is the raw kernel's, unchanged.  NW warps per
// CTA.  Needs lowr == 256 (one trip of the raw kernel's k loop).
template <int TM, int NW, int COLS>
__global__ __launch_bounds__(NW * 32) void k_hcs_up_mix_coded(
    const bf16 *__restrict__ low, const uint8_t *__restrict__ cw, const uint4 *__restrict__ rawtab,
    uint32_t base4, const bf16 *__restrict__ x, const float *__restrict__ inv,
    const bf16 *__restrict__ w_norm, bf16 *__restrict__ mixed, int T, int h, int hc) {
    using namespace ty_coded;
    constexpr int lowr = 256;
    extern __shared__ __align__(16) unsigned char smem[];
    bf16 *sL = (bf16 *)smem; // [T][lowr]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int K = hc * h;
    const int nb = (blockIdx.x * NW + warp) * COLS; // first column of this warp
    pdl_trigger();
    uint4 wpre[COLS][4]; // [column nb + j][stream c]
    if constexpr (COLS == 4) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 lo0 = make_uint4(0, 0, 0, 0), lo1 = lo0, cd = lo0, tr = lo0;
            if (c < hc && nb < h) {
                const uint8_t *p = cw + ((size_t)c * (h >> 2) + (nb >> 2)) * BLK;
                lo0 = __ldcs(reinterpret_cast<const uint4 *>(p + lane * 32));
                lo1 = __ldcs(reinterpret_cast<const uint4 *>(p + lane * 32 + 16));
                cd = __ldcs(reinterpret_cast<const uint4 *>(p + 1024 + lane * 16));
                tr = __ldcs(reinterpret_cast<const uint4 *>(p + TRAILER_OFF));
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t l0 = j == 0 ? lo0.x : j == 1 ? lo0.z : j == 2 ? lo1.x : lo1.z;
                const uint32_t l1 = j == 0 ? lo0.y : j == 1 ? lo0.w : j == 2 ? lo1.y : lo1.w;
                const uint32_t nw = j == 0 ? cd.x : j == 1 ? cd.y : j == 2 ? cd.z : cd.w;
                uint4 wv = coded_decode8(l0, l1, nw, base4);
                const uint32_t cnt = tr.x; // warp-uniform: every lane loaded the same trailer
                if (cnt != 0u) {
                    if (cnt == RAW_FLAG) {
                        wv = __ldcs(rawtab + (size_t)tr.y * BLK_CHUNKS + lane * 4 + j);
                    } else {
                        coded_patch(wv, tr.y, lane, j);
                        if (cnt > 1) coded_patch(wv, tr.z, lane, j);
                        if (cnt > 2) coded_patch(wv, tr.w, lane, j);
                    }
                }
                wpre[j][c] = wv;
            }
        }
    } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 wv = make_uint4(0, 0, 0, 0);
            if (c < hc && nb < h) {
                const uint8_t *p = cw + ((size_t)c * (h >> 2) + (nb >> 2)) * BLK;
                wv = hc_coded_chunk(p, rawtab, base4, lane, nb & 3);
            }
            wpre[0][c] = wv;
        }
    }
    pdl_wait_launder(low, x, inv, mixed);
    // x, inv and the norm weight for every (token, stream) this warp needs, one
    // per lane, as in k_hcs_up_mix
    constexpr int XS = TM > 8 ? 2 : 1;
    float xpre[XS][COLS], ivpre[XS], w1pre[COLS];
#pragma unroll
    for (int xs = 0; xs < XS; ++xs) {
        const int tt = (lane >> 2) + 8 * xs, cc = lane & 3;
        const bool ok = tt < T && cc < hc;
        ivpre[xs] = ok ? inv[(size_t)tt * hc + cc] : 0.f;
#pragma unroll
        for (int j = 0; j < COLS; ++j) {
            const int n = nb + j;
            xpre[xs][j] = (ok && n < h) ? to_f(x[(size_t)tt * K + (size_t)cc * h + n]) : 0.f;
        }
    }
#pragma unroll
    for (int j = 0; j < COLS; ++j) {
        const int n = nb + j;
        w1pre[j] = (lane < hc && n < h) ? 1.f + to_f(w_norm[(size_t)lane * h + n]) : 0.f;
    }
    for (int i = tid * 8; i < T * lowr; i += NW * 32 * 8)
        *reinterpret_cast<uint4 *>(sL + i) = *reinterpret_cast<const uint4 *>(low + i);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < COLS; ++j) {
        const int n = nb + j;
        if (n >= h) break;
        float accm[TM];
#pragma unroll
        for (int t = 0; t < TM; ++t) accm[t] = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c >= hc) break;
            float d[TM];
#pragma unroll
            for (int t = 0; t < TM; ++t) d[t] = 0.f;
            {
                const uint4 wv = wpre[j][c];
                const bf16 *wb = reinterpret_cast<const bf16 *>(&wv);
                float wf[8];
#pragma unroll
                for (int q = 0; q < 8; ++q) wf[q] = to_f(wb[q]);
#pragma unroll
                for (int t = 0; t < TM; ++t) {
                    if (t >= T) break;
                    const uint4 lv = *reinterpret_cast<const uint4 *>(sL + (size_t)t * lowr + lane * 8);
                    const bf16 *lb = reinterpret_cast<const bf16 *>(&lv);
#pragma unroll
                    for (int q = 0; q < 8; ++q) d[t] += wf[q] * to_f(lb[q]);
                }
            }
            const float w1 = __shfl_sync(0xffffffffu, w1pre[j], c);
#pragma unroll
            for (int t = 0; t < TM; ++t) {
                if (t >= T) break;
                float v = d[t];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
                const bf16 mw = to_b(v);
                const bf16 gate = to_b(1.f / (1.f + expf(-to_f(mw))));
                const int xs = t >= 8 ? 1 : 0;
                const float xv = __shfl_sync(0xffffffffu, xpre[xs < XS ? xs : 0][j], (t & 7) * 4 + c);
                const float ivv = __shfl_sync(0xffffffffu, ivpre[xs < XS ? xs : 0], (t & 7) * 4 + c);
                const bf16 nv = to_b((xv * ivv) * w1);
                accm[t] += to_f(to_b(to_f(gate) * to_f(nv)));
            }
        }
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (t >= T) break;
            if (lane == 0) mixed[(size_t)t * h + n] = to_b(accm[t] / (float)hc);
        }
    }
}

} // namespace

// 16 is the small kernels' row capacity (k_hcs_down<16>, k_hcs_up_mix<16, ...>), which the
// exactness window must fit.
static_assert(TY_ROW_INVARIANT_MAX_T <= 16, "the HC small kernels are instantiated for T <= 16");

// Whether ty_hc_fused_small handles this call.
extern "C" int ty_hc_small_ok(int T, int h, int hc, int lowr) {
    return T >= 1 && T <= 16 && hc >= 1 && hc <= 4 && h % 8 == 0 && lowr % 256 == 0 &&
           hc * h <= HS_KIT * HC_NT * 8 &&
           (size_t)HS_TG * hc * h * 2 <= 96 * 1024;
}

// Whether the coded down / up kernels handle this shape (on top of ty_hc_small_ok): the up kernel
// reads w_up [hc*h, lowr] as the coded matrix [hc*h/4, 1024], which lines up with its lanes only for
// lowr == 256 and four columns per block; the down kernel walks whole 1,024-weight blocks.
extern "C" int ty_hc_small_coded_ok(int h, int hc, int lowr) {
    return hc >= 1 && hc <= 4 && lowr == 256 && h % 4 == 0 && (hc * h) % 1024 == 0 &&
           hc * h <= HS_KIT * HC_NT * 8;
}

namespace {

// One coded matrix's arguments, as ty_hc_fused_small gets them: cw / rawtab in 16-byte-aligned device
// memory, base the exponent window (0..120), nblk the blocks per row the pack used.
static bool hc_coded_args_ok(const void *cw, const void *rawtab, int base, int nblk, int want_nblk) {
    return cw && rawtab && ((uintptr_t)cw & 15) == 0 && ((uintptr_t)rawtab & 15) == 0 && base >= 0 &&
           base <= 120 && nblk == want_nblk;
}

// warps per CTA of k_hcs_up_mix_coded: 8, so the CTA is the raw kernel's (256 threads, one column
// per warp, 1,024 CTAs at h = 8,192)
#ifndef HS_UPC_WARPS
#define HS_UPC_WARPS 8
#endif
// columns per warp of k_hcs_up_mix_coded: 1 (the raw kernel's shape, four warps sharing a block in L1)
// or 4 (one flat row of the coded matrix per warp).  `hccheck --small-coded --bench` on the real
// matrices: 4 columns is 0.95x of raw at T = 1 but 1.40x at T = 8 and 1.32x at T = 16 (four times the
// weight registers per warp), 1 column is 0.83x at T = 1, 0.84x at T = 2, 0.75x at T = 4, 0.97x at
// T = 8 and 0.99x at T = 16.
#ifndef HS_UPC_COLS
#define HS_UPC_COLS 1
#endif

} // namespace

// T <= 16: low, mixed, inj (if w_inj) straight from x.  `inv` is fp32 [T, hc]:
// the per-stream inverse RMS of x when `inv_ready` (hc_post_stats wrote it),
// else scratch that hc_stats fills first.
//
// cdown_cw / cup_cw: the coded copy of w_down [lowr, hc*h] / of w_up viewed as [hc*h/4, 1024]
// (tenyak_coded_fmt.h, KS = 1), or NULL to read the raw matrix.  Each is chosen independently;
// coded or raw, the outputs are the same bits.  w_down / w_up are always valid.
extern "C" int ty_hc_fused_small(const void *x, const void *w_norm, const void *w_down,
                                 const void *w_up, const void *w_inj, const void *cdown_cw,
                                 const void *cdown_rawtab, int cdown_base, int cdown_nblk,
                                 const void *cup_cw, const void *cup_rawtab, int cup_base,
                                 int cup_nblk, void *low, void *mixed, void *inj, float *inv,
                                 int inv_ready, int T, int h, int hc, int lowr, float eps,
                                 void *stream) {
    if (!ty_hc_small_ok(T, h, hc, lowr)) return -1;
    if (cdown_cw || cup_cw) {
        if (!ty_hc_small_coded_ok(h, hc, lowr)) return -1;
        if (cdown_cw && !hc_coded_args_ok(cdown_cw, cdown_rawtab, cdown_base, cdown_nblk, hc * h / 1024)) return -1;
        if (cup_cw && !hc_coded_args_ok(cup_cw, cup_rawtab, cup_base, cup_nblk, 1)) return -1;
    }
    cudaStream_t st = (cudaStream_t)stream;
    if (!inv_ready) {
        const int r = ty_hc_stats(x, inv, T, h, hc, eps, stream);
        if (r) return r;
    }
    const int nrows = lowr + (w_inj ? hc : 0);
    if (cdown_cw) {
        auto down = T == 1 ? k_hcs_down_coded<1> : T == 2 ? k_hcs_down_coded<2> : T <= 4 ? k_hcs_down_coded<4> : T <= 8 ? k_hcs_down_coded<8> : k_hcs_down_coded<16>;
        TY_CHECK(launch_pdl(down, dim3((nrows + HS_RPB - 1) / HS_RPB), dim3(HC_NT), 0, st,
                            (const bf16 *)x, (const float *)inv, (const bf16 *)w_norm,
                            (const uint8_t *)cdown_cw, (const uint4 *)cdown_rawtab,
                            (uint32_t)cdown_base * 0x01010101u, cdown_nblk, (const bf16 *)w_inj,
                            (bf16 *)low, (bf16 *)inj, T, h, hc, lowr, nrows, 1.f / (float)hc));
    } else {
        auto down = T == 1 ? k_hcs_down<1> : T == 2 ? k_hcs_down<2> : T <= 4 ? k_hcs_down<4> : T <= 8 ? k_hcs_down<8> : k_hcs_down<16>;
        TY_CHECK(launch_pdl(down, dim3((nrows + HS_RPB - 1) / HS_RPB), dim3(HC_NT), 0, st,
                            (const bf16 *)x, (const float *)inv, (const bf16 *)w_norm,
                            (const bf16 *)w_down, (const bf16 *)w_inj, (bf16 *)low, (bf16 *)inj, T, h,
                            hc, lowr, nrows, 1.f / (float)hc));
    }
    const size_t sm2 = (size_t)T * lowr * sizeof(bf16);
    if (cup_cw) {
        constexpr int NW = HS_UPC_WARPS, COLS = HS_UPC_COLS;
        auto up = T == 1 ? k_hcs_up_mix_coded<1, NW, COLS> : T == 2 ? k_hcs_up_mix_coded<2, NW, COLS> : T <= 4 ? k_hcs_up_mix_coded<4, NW, COLS> : T <= 8 ? k_hcs_up_mix_coded<8, NW, COLS> : k_hcs_up_mix_coded<16, NW, COLS>;
        TY_CHECK(launch_pdl(up, dim3(((COLS == 4 ? h / 4 : h) + NW - 1) / NW), dim3(NW * 32), sm2, st,
                            (const bf16 *)low, (const uint8_t *)cup_cw, (const uint4 *)cup_rawtab,
                            (uint32_t)cup_base * 0x01010101u, (const bf16 *)x, (const float *)inv,
                            (const bf16 *)w_norm, (bf16 *)mixed, T, h, hc));
        return 0;
    }
    // accumulators sized to the call (the 8-token version's registers cost
    // ~0.3 ms per T = 1 forward); HS_UP_NP = 2 columns per warp (one wave of
    // 128 blocks) measured slower than 1
    constexpr int NP = HS_UP_NP;
    auto up = T == 1 ? k_hcs_up_mix<1, NP> : T == 2 ? k_hcs_up_mix<2, NP> : T <= 4 ? k_hcs_up_mix<4, NP> : T <= 8 ? k_hcs_up_mix<8, NP> : k_hcs_up_mix<16, NP>;
    const int cols = (HC_NT / 32) * NP;
    TY_CHECK(launch_pdl(up, dim3((h + cols - 1) / cols), dim3(HC_NT), sm2,
                        st, (const bf16 *)low, (const bf16 *)w_up, (const bf16 *)x,
                        (const float *)inv, (const bf16 *)w_norm, (bf16 *)mixed, T, h, hc, lowr));
    return 0;
}

extern "C" int ty_hc_stats(const void *x, float *inv, int rows, int h, int hc, float eps,
                           void *stream) {
    if (hc > 4 || h % 8) return -1;
    if (rows <= 0) return 0;
    TY_CHECK(launch_pdl(k_hc_stats, dim3(rows), dim3(HC_NT), 0, (cudaStream_t)stream,
                        (const bf16 *)x, inv, rows, h, hc, eps));
    return 0;
}

// `inv` may be null: then this is hc_post with vector loads and nothing else.
extern "C" int ty_hc_post_stats(const void *hyper, const void *block_out, const void *inj,
                                void *out, float *inv, int rows, int h, int hc, float eps,
                                void *stream) {
    if (hc > 4 || h % 8) return -1;
    if (rows <= 0) return 0;
    // decode-sized: one block per (row, stream), so the four streams' passes run side by side
    // instead of one after the other (bit-identical: see the kernel)
    if (rows <= 16) {
        TY_CHECK(launch_pdl(k_hc_post_stats<true>, dim3(rows, hc), dim3(HC_NT), 0, (cudaStream_t)stream,
                            (const bf16 *)hyper, (const bf16 *)block_out, (const bf16 *)inj,
                            (bf16 *)out, inv, rows, h, hc, eps));
        return 0;
    }
    TY_CHECK(launch_pdl(k_hc_post_stats<false>, dim3(rows), dim3(HC_NT), 0, (cudaStream_t)stream,
                        (const bf16 *)hyper, (const bf16 *)block_out, (const bf16 *)inj,
                        (bf16 *)out, inv, rows, h, hc, eps));
    return 0;
}

// Whether ty_hc_fused handles this shape.
extern "C" int ty_hc_fused_ok(int h, int hc, int lowr) {
    return hc >= 1 && hc <= 4 && h % 64 == 0 && lowr == HU_K && lowr % HD_BN == 0;
}

// low, mixed and (if w_inj) inj from x and its per-stream inverse RMS.
extern "C" int ty_hc_fused(const void *x, const float *inv, const void *w_norm,
                           const void *w_down, const void *w_up, const void *w_inj, void *low,
                           void *mixed, void *inj, int T, int h, int hc, int lowr,
                           void *stream) {
    if (!ty_hc_fused_ok(h, hc, lowr)) return -1;
    if (T <= 0) return 0;
    static bool attr = false;
    if (!attr) {
        TY_CHECK(cudaFuncSetAttribute(k_hc_down, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      HD_SMEM));
        TY_CHECK(cudaFuncSetAttribute(k_hc_up_mix, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      HU_SMEM));
        attr = true;
    }
    cudaStream_t st = (cudaStream_t)stream;
    const float inv_hc = 1.f / (float)hc;
    dim3 g1(lowr / HD_BN, (T + HD_BM - 1) / HD_BM);
    k_hc_down<<<g1, HC_NT, HD_SMEM, st>>>((const bf16 *)x, inv, (const bf16 *)w_norm,
                                          (const bf16 *)w_down, (const bf16 *)w_inj,
                                          (bf16 *)low, (bf16 *)inj, T, h, hc, lowr, inv_hc);
    TY_CHECK(cudaGetLastError());
    // N tiles per block (TENYAK_HC_NTB): more than one never measured faster
    const int ntiles = h / HU_BN, mtiles = (T + HU_BM - 1) / HU_BM;
    static int ntb_cfg = -1;
    if (ntb_cfg < 0) {
        const char *e = getenv("TENYAK_HC_NTB");
        ntb_cfg = e ? atoi(e) : 1;
    }
    int ntb = (ntb_cfg >= 1 && ntiles % ntb_cfg == 0) ? ntb_cfg : 1;
    dim3 g2(ntiles / ntb, mtiles);
    k_hc_up_mix<<<g2, HC_NT, HU_SMEM, st>>>((const bf16 *)low, (const bf16 *)w_up,
                                            (const bf16 *)x, inv, (const bf16 *)w_norm,
                                            (bf16 *)mixed, T, h, hc, ntb);
    TY_CHECK(cudaGetLastError());
    return 0;
}
