// #74 go/no-go microbench kernels: a tensor-core GEMM for M > 16 that reads the coded weight layout
// of tenyak_coded_fmt.h (#60), the matching decode-to-scratch kernel, and tooling access to the
// cuBLASLt candidates (to pin the algorithm the engine's timed pick chose).  Nothing in the engine
// calls any of this; `codedtc` (crates/tenyak-model/src/bin/codedtc.rs) is the only user.
//
//   C[m][n] = sum_k A[m][k] * W[n][k]     bf16 in, fp32 accumulate, rounded once to bf16
//
// Exactness: one mma.sync m16n8k16 chain per output over k16 steps in ascending K, no split-K, no
// atomics.  So every tiling variant and every M >= 17 produces the same bits for a row, and the coded
// variant -- which fills the *same* swizzled shared-memory slots from decoded registers instead of
// cp.async -- produces the raw variant's bits by construction.
//
// Block geometry is generalised over T (chunks per lane per block; 4 = the #60 layout, 3 = 768-weight
// blocks, 1 = 256-weight blocks): BLKB = 384 T + 16 bytes; low bytes at lane*8T + t*8; codes at
// 256T + lane*4T + t*4; trailer at 384T; a raw block is 512T bytes, [lane][t] uint4.  At T = 4 it is
// tenyak_coded_fmt.h byte for byte (static_asserts below).
#include "tenyak_api.h"
#include "ty_mma.cuh"
#include "tenyak_coded_fmt.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>

#include <mutex>
#include <vector>

namespace {

template <int T>
struct Geo {
    static constexpr int BLKB = 384 * T + 16;  // block bytes
    static constexpr int LO = 8 * T;           // low bytes per lane
    static constexpr int CD = 256 * T;         // code bytes start
    static constexpr int CDL = 4 * T;          // code bytes per lane
    static constexpr int TR = 384 * T;         // trailer
    static constexpr int CPB = 32 * T;         // 16-byte chunks per block
};
static_assert(Geo<4>::BLKB == ty_coded::BLK && Geo<4>::TR == ty_coded::TRAILER_OFF &&
                  Geo<4>::CPB == ty_coded::BLK_CHUNKS && 512 * 4 == ty_coded::RAW_BLK_BYTES &&
                  Geo<4>::CD == 1024 && Geo<4>::LO == 32 && Geo<4>::CDL == 16,
              "T = 4 must be the #60 layout");

// coded_decode8 / coded_patch: copies of the two helpers in tenyak_skinny_coded.cuh (kept out of
// that header's anonymous namespace so the skinny shards' machine code stays untouched).
// 8 weights from low bytes lw0 (weights 0..3) / lw1 (4..7) and the code word nw.
__device__ __forceinline__ uint4 decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4) {
    uint32_t ha = ((nw & 0x07070707u) + base4) | ((nw << 4) & 0x80808080u);
    uint32_t hb = (((nw >> 4) & 0x07070707u) + base4) | (nw & 0x80808080u);
    uint4 r;
    r.x = __byte_perm(lw0, ha, 0x5140);
    r.y = __byte_perm(lw0, ha, 0x7362);
    r.z = __byte_perm(lw1, hb, 0x5140);
    r.w = __byte_perm(lw1, hb, 0x7362);
    return r;
}

// Substitute one escape's exact high byte (sign + exponent bits 7..1).
__device__ __forceinline__ void patch(uint4 &v, uint32_t ent, int lane, int t) {
    uint32_t pos = ent >> 8;
    if ((int)(pos >> 5) == lane && (int)((pos >> 3) & 3) == t) {
        int e = pos & 7;
        int sh = (e & 1) ? 24 : 8;
        uint32_t m = ~(0xffu << sh), b = (ent & 0xffu) << sh;
        int wi = e >> 1;
        if (wi == 0) v.x = (v.x & m) | b;
        else if (wi == 1) v.y = (v.y & m) | b;
        else if (wi == 2) v.z = (v.z & m) | b;
        else v.w = (v.w & m) | b;
    }
}

// One 16-byte weight chunk (row, global K chunk c) as it sits in the coded layout.
struct CItem {
    uint2 lo;
    uint32_t cd;
    uint4 tr;
    int meta;  // valid << 16 | lane << 4 | t
};

// Global K chunk c -> slice s = c / per, local i = c % per, block i / (32 T), q = i / 32, t = q % T,
// lane = i % 32.  The trailer is keyed on the (s, b) of *this* chunk, so a K tile that straddles a
// block or slice boundary needs no special case.  `rowbase` = cw + row * ks * nblk * BLKB.
template <int T>
__device__ __forceinline__ void coded_fetch(CItem &d, const uint8_t *__restrict__ rowbase, int c, int chunks,
                                            int per, int nblk) {
    using G = Geo<T>;
    if (c >= chunks) {
        d.meta = 0;
        return;
    }
    const int s = (c >= per) + (c >= 2 * per) + (c >= 3 * per);  // ks <= 4
    const int i = c - s * per;
    const int q = i >> 5;
    const int b = q / T;
    const int t = q - b * T;
    const int lane = i & 31;
    const uint8_t *blk = rowbase + ((size_t)s * nblk + b) * G::BLKB;
    d.lo = __ldg(reinterpret_cast<const uint2 *>(blk + lane * G::LO + t * 8));
    d.cd = __ldg(reinterpret_cast<const uint32_t *>(blk + G::CD + lane * G::CDL + t * 4));
    d.tr = __ldg(reinterpret_cast<const uint4 *>(blk + G::TR));
    d.meta = (1 << 16) | (lane << 4) | t;
}

template <int T>
__device__ __forceinline__ uint4 coded_finish(const CItem &d, uint32_t base4, const uint4 *__restrict__ rawtab) {
    if ((d.meta >> 16) == 0) return make_uint4(0u, 0u, 0u, 0u);
    const int lane = (d.meta >> 4) & 31, t = d.meta & 15;
    uint4 v = decode8(d.lo.x, d.lo.y, d.cd, base4);
    const uint32_t cnt = d.tr.x;
    if (cnt != 0u) {
        if (cnt == ty_coded::RAW_FLAG) {
            v = __ldg(rawtab + (size_t)d.tr.y * Geo<T>::CPB + lane * T + t);
        } else {
            patch(v, d.tr.y, lane, t);
            if (cnt > 1) patch(v, d.tr.z, lane, t);
            if (cnt > 2) patch(v, d.tr.w, lane, t);
        }
    }
    return v;
}

// ---------------------------------------------------------------------------------------- GEMM

constexpr int GROUP_M = 8;  // M tiles per rasterisation group (L2 reuse of W at large M)

template <int CODED, int T, int BM, int BN, int BK, int WM, int WN, int STAGES>
__global__ void __launch_bounds__(WM *WN * 32)
k_tcg(const __nv_bfloat16 *__restrict__ A, const void *__restrict__ Wp, const uint4 *__restrict__ rawtab,
      uint32_t base4, int ks, int nblk, __nv_bfloat16 *__restrict__ C, int M, int N, int K, int grid_m,
      int grid_n) {
    constexpr int NT = WM * WN * 32;
    constexpr int CPT = BK / 8;  // 16-byte chunks per tile row
    constexpr int RB = BK * 2;   // smem bytes per tile row
    constexpr int SWD = 128 / RB;
    constexpr int WTM = BM / WM, WTN = BN / WN;
    constexpr int MI = WTM / 16, NI = WTN / 8;
    constexpr int L = STAGES - 1;
    constexpr int A_BYTES = BM * RB, W_BYTES = BN * RB;
    constexpr int A_ITERS = BM * CPT / NT, W_ITERS = BN * CPT / NT;
    static_assert(BM % (WM * 16) == 0 && BN % (WN * 16) == 0, "warp tile");
    static_assert(BM * CPT % NT == 0 && BN * CPT % NT == 0, "loader split");
    static_assert(BK == 32 || BK == 64, "BK");
    static_assert(STAGES >= 3, "stages");

    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t *sA = smem;
    uint8_t *sW = smem + STAGES * A_BYTES;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_n = warp % WN, warp_m = warp / WN;

    // grouped rasterisation: GROUP_M M tiles walk all N tiles before the next group
    const int pid = blockIdx.x;
    const int per_group = GROUP_M * grid_n;
    const int gid = pid / per_group;
    const int first_m = gid * GROUP_M;
    const int gsz = min(grid_m - first_m, GROUP_M);
    const int pid_m = first_m + (pid % per_group) % gsz;
    const int pid_n = (pid % per_group) / gsz;
    const int m0 = pid_m * BM, n0 = pid_n * BN;

    const int chunks = K >> 3;
    const int KT = (chunks + CPT - 1) / CPT;
    const int per = (chunks + ks - 1) / ks;

    auto swz = [](int r, int cl) { return cl ^ ((r / SWD) & (CPT - 1)); };

    auto load_A = [&](int stage, int kt) {
#pragma unroll
        for (int j = 0; j < A_ITERS; ++j) {
            const int idx = tid + j * NT;
            const int r = idx / CPT, cl = idx % CPT;
            const int row = m0 + r, c = kt * CPT + cl;
            const bool ok = row < M && c < chunks;
            const void *src = ok ? (const void *)(A + (size_t)row * K + c * 8) : (const void *)A;
            ty_cp_async_16(sA + stage * A_BYTES + r * RB + swz(r, cl) * 16, src, ok);
        }
    };

    float acc[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.f;

    // raw W: cp.async like A
    auto load_W_raw = [&](int stage, int kt) {
#pragma unroll
        for (int j = 0; j < W_ITERS; ++j) {
            const int idx = tid + j * NT;
            const int r = idx / CPT, cl = idx % CPT;
            const int row = n0 + r, c = kt * CPT + cl;
            const bool ok = row < N && c < chunks;
            const __nv_bfloat16 *W = reinterpret_cast<const __nv_bfloat16 *>(Wp);
            const void *src = ok ? (const void *)(W + (size_t)row * K + c * 8) : (const void *)W;
            ty_cp_async_16(sW + stage * W_BYTES + r * RB + swz(r, cl) * 16, src, ok);
        }
    };
    // coded W: fetch to registers, decode, store into the identical swizzled slot
    CItem cur[CODED ? W_ITERS : 1], nxt[CODED ? W_ITERS : 1];
    const uint8_t *cw = reinterpret_cast<const uint8_t *>(Wp);
    auto fetch_W = [&](CItem (&d)[CODED ? W_ITERS : 1], int kt) {
#pragma unroll
        for (int j = 0; j < (CODED ? W_ITERS : 1); ++j) {
            const int idx = tid + j * NT;
            const int r = idx / CPT, cl = idx % CPT;
            const int row = min(n0 + r, N - 1);
            coded_fetch<T>(d[j], cw + (size_t)row * ks * nblk * Geo<T>::BLKB, kt * CPT + cl, chunks, per, nblk);
        }
    };
    auto store_item = [&](const CItem &d, int j, int stage) {
        const int idx = tid + j * NT;
        const int r = idx / CPT, cl = idx % CPT;
        const uint4 v = coded_finish<T>(d, base4, rawtab);
        *reinterpret_cast<uint4 *>(sW + stage * W_BYTES + r * RB + swz(r, cl) * 16) = v;
    };
    auto store_W = [&](const CItem (&d)[CODED ? W_ITERS : 1], int stage) {
#pragma unroll
        for (int j = 0; j < (CODED ? W_ITERS : 1); ++j) store_item(d[j], j, stage);
    };

    // prologue: tiles 0 .. L-1
#pragma unroll
    for (int j = 0; j < L; ++j) {
        if (j < KT) {
            load_A(j, j);
            if constexpr (!CODED) load_W_raw(j, j);
            if constexpr (CODED) {
                fetch_W(cur, j);
                store_W(cur, j);
            }
        }
        ty_cp_async_commit();
    }
    if constexpr (CODED) {
        if (L < KT) fetch_W(cur, L);
    }

    for (int kt = 0; kt < KT; ++kt) {
        ty_cp_async_wait<STAGES - 2>();
        __syncthreads();
        const int nk = kt + L;
        if (nk < KT) {
            load_A(nk % STAGES, nk);
            if constexpr (!CODED) load_W_raw(nk % STAGES, nk);
        }
        ty_cp_async_commit();
        if constexpr (CODED) {
            if (nk + 1 < KT) fetch_W(nxt, nk + 1);
        }

        const uint8_t *tA = sA + (kt % STAGES) * A_BYTES;
        const uint8_t *tW = sW + (kt % STAGES) * W_BYTES;
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            uint32_t af[MI][4];
            uint32_t bf[NI][2];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int r = warp_m * WTM + mi * 16 + (lane & 15);
                const int cl = kk * 2 + (lane >> 4);
                ty_ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], tA + r * RB + swz(r, cl) * 16);
            }
#pragma unroll
            for (int np = 0; np < NI / 2; ++np) {
                const int r = warp_n * WTN + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int cl = kk * 2 + ((lane >> 3) & 1);
                ty_ldmatrix_x4(bf[2 * np][0], bf[2 * np][1], bf[2 * np + 1][0], bf[2 * np + 1][1],
                               tW + r * RB + swz(r, cl) * 16);
            }
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < NI; ++ni) ty_mma_m16n8k16_bf16(acc[mi][ni], af[mi], bf[ni][0], bf[ni][1]);
            // decode the prefetched tile between the MMA steps, so the ALU work overlaps the tensor pipe
            if constexpr (CODED) {
                if (nk < KT) {
#pragma unroll
                    for (int j = 0; j < W_ITERS; ++j)
                        if (j * (BK / 16) / W_ITERS == kk) store_item(cur[j], j, nk % STAGES);
                }
            }
        }

        if constexpr (CODED) {
#pragma unroll
            for (int j = 0; j < W_ITERS; ++j) cur[j] = nxt[j];
        }
    }

    // epilogue: round once, store
    const bool pair_ok = (N & 1) == 0;
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + warp_m * WTM + mi * 16 + (lane >> 2) + h * 8;
                const int col = n0 + warp_n * WTN + ni * 8 + (lane & 3) * 2;
                if (row >= M) continue;
                const __nv_bfloat16 v0 = __float2bfloat16_rn(acc[mi][ni][2 * h]);
                const __nv_bfloat16 v1 = __float2bfloat16_rn(acc[mi][ni][2 * h + 1]);
                if (pair_ok) {
                    if (col < N) *reinterpret_cast<__nv_bfloat162 *>(C + (size_t)row * N + col) = __halves2bfloat162(v0, v1);
                } else {
                    if (col < N) C[(size_t)row * N + col] = v0;
                    if (col + 1 < N) C[(size_t)row * N + col + 1] = v1;
                }
            }
}

struct Var {
    int bm, bn, bk, wm, wn, st;
};
// The tiling variants (an explicit argument, not an env var: the #107 pattern).
constexpr Var VARS[] = {
    {128, 128, 32, 2, 4, 4},  // 0: 256 thr, 64 KB
    {128, 64, 64, 2, 2, 3},   // 1: 128 thr, 72 KB
    {128, 128, 64, 2, 4, 3},  // 2: 256 thr, 96 KB
    {128, 256, 32, 2, 4, 4},  // 3: 256 thr, 96 KB (warp tile 64 x 64)
    {64, 64, 64, 2, 2, 4},    // 4: 128 thr, 64 KB
    {32, 32, 64, 1, 2, 4},    // 5: 64 thr, 32 KB (M <= 64: the coded sectors stay in L1 between the T K steps)
};
constexpr int NVAR = (int)(sizeof(VARS) / sizeof(VARS[0]));
constexpr int smem_of(const Var &v) { return v.st * (v.bm + v.bn) * v.bk * 2; }

static int max_optin_smem() {
    static int v = -1;
    if (v < 0) {
        int dev = 0, mx = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&mx, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        v = mx;
    }
    return v;
}

template <int CODED, int T, int V>
int run_tcg(const void *a, const void *w, const void *rawtab, int base, int ks, int nblk, void *c, int m,
            int n, int k, cudaStream_t s) {
    constexpr Var v = VARS[V];
    constexpr int smem = smem_of(v);
    static_assert(smem <= 101376, "variant exceeds the 99 KB opt-in");
    auto kern = k_tcg<CODED, T, v.bm, v.bn, v.bk, v.wm, v.wn, v.st>;
    static const bool attr_ok = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess;
    if (!attr_ok || smem > max_optin_smem()) {
        cudaGetLastError();
        return 1;  // this variant does not fit on this device: decline, never crash
    }
    const int gm = (m + v.bm - 1) / v.bm, gn = (n + v.bn - 1) / v.bn;
    kern<<<gm * gn, v.wm * v.wn * 32, smem, s>>>((const __nv_bfloat16 *)a, w, (const uint4 *)rawtab,
                                                  (uint32_t)base * 0x01010101u, ks, nblk, (__nv_bfloat16 *)c, m,
                                                  n, k, gm, gn);
    cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : -(int)e;
}

template <int CODED, int T>
int dispatch_tcg(int variant, const void *a, const void *w, const void *rawtab, int base, int ks, int nblk,
                 void *c, int m, int n, int k, cudaStream_t s) {
    switch (variant) {
#define TY_TCG_CASE(V) \
    case V: return run_tcg<CODED, T, V>(a, w, rawtab, base, ks, nblk, c, m, n, k, s);
        TY_TCG_CASE(0) TY_TCG_CASE(1) TY_TCG_CASE(2) TY_TCG_CASE(3) TY_TCG_CASE(4) TY_TCG_CASE(5)
#undef TY_TCG_CASE
        default: return 1;
    }
}
static_assert(NVAR == 6, "dispatch_tcg lists 6 variants");

// ------------------------------------------------------------------------------ decode to scratch

// One thread per (row, K slice, block, lane): T chunks, written coalesced (lane-consecutive 16 B).
template <int T>
__global__ void __launch_bounds__(128)
k_coded_unpack(const uint8_t *__restrict__ cw, const uint4 *__restrict__ rawtab, uint32_t base4, int ks,
               int nblk, uint4 *__restrict__ out, int n, int k) {
    using G = Geo<T>;
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)n * ks * nblk * 32;
    if (gid >= total) return;
    const int lane = (int)(gid & 31);
    const long long blkid = gid >> 5;  // (row * ks + s) * nblk + b
    const int b = (int)(blkid % nblk);
    const long long rs = blkid / nblk;
    const int s = (int)(rs % ks);
    const int row = (int)(rs / ks);
    const int chunks = k >> 3, per = (chunks + ks - 1) / ks;
    const uint8_t *blk = cw + (size_t)blkid * G::BLKB;
    const uint4 tr = __ldg(reinterpret_cast<const uint4 *>(blk + G::TR));
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const int i = (b * T + t) * 32 + lane;
        const int c = s * per + i;
        if (i >= per || c >= chunks) continue;
        const uint2 lo = __ldg(reinterpret_cast<const uint2 *>(blk + lane * G::LO + t * 8));
        const uint32_t cd = __ldg(reinterpret_cast<const uint32_t *>(blk + G::CD + lane * G::CDL + t * 4));
        uint4 v = decode8(lo.x, lo.y, cd, base4);
        if (tr.x != 0u) {
            if (tr.x == ty_coded::RAW_FLAG) {
                v = __ldg(rawtab + (size_t)tr.y * G::CPB + lane * T + t);
            } else {
                patch(v, tr.y, lane, t);
                if (tr.x > 1) patch(v, tr.z, lane, t);
                if (tr.x > 2) patch(v, tr.w, lane, t);
            }
        }
        out[(size_t)row * chunks + c] = v;
    }
}

static bool aligned16(const void *p) { return (((uintptr_t)p) & 15) == 0; }

// The common shape / layout checks.  0 = fine.
static int coded_shape_declined(int tch, int base, int ks, int nblk, int n, int k) {
    if (tch != 1 && tch != 3 && tch != 4) return 1;
    if (base < 0 || base > 120) return 1;
    if (ks < 1 || ks > 4) return 1;
    if (n < 1 || k < 8 || (k & 7) != 0) return 1;
    const int chunks = k >> 3, per = (chunks + ks - 1) / ks;
    if (nblk != (per + 32 * tch - 1) / (32 * tch)) return 1;
    return 0;
}

// ------------------------------------------------------------------------------------ cuBLASLt

constexpr int MAX_CAND = 8;
struct LtEntry {
    int m, n, k;
    size_t ws;
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t la, lb, lc;
    cublasLtMatmulHeuristicResult_t heur[MAX_CAND];
    int returned;
};
std::mutex g_lt_mu;
cublasLtHandle_t g_lt = nullptr;
std::vector<LtEntry *> g_lt_entries;

// Build (or find) the descriptors and the candidate list for one GEMM.  Called outside graph capture;
// ty_tcg_lt_run then only calls cublasLtMatmul.
// must match tenyak_shim.cu ty_lt_gemm_bf16 (slow path): COMPUTE_32F / R_32F, TRANSA = T, TRANSB = N,
// layouts (k, n, k) (k, m, k) (n, m, n) bf16, the caller's workspace, REDUCTION_SCHEME_MASK =
// COMPUTE_TYPE, 8 candidates.  codedtc proves the match bitwise against the engine path.
static int lt_entry(int m, int n, int k, size_t ws, LtEntry **out) {
    std::lock_guard<std::mutex> g(g_lt_mu);
    for (LtEntry *e : g_lt_entries)
        if (e->m == m && e->n == n && e->k == k && e->ws == ws) {
            *out = e;
            return 0;
        }
    if (!g_lt && cublasLtCreate(&g_lt) != CUBLAS_STATUS_SUCCESS) return -1;
    LtEntry *e = new LtEntry();
    e->m = m; e->n = n; e->k = k; e->ws = ws;
    e->op = nullptr; e->la = e->lb = e->lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    int status = 0;
    if (cublasLtMatmulDescCreate(&e->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        delete e;
        return -1;
    }
    cublasOperation_t transa = CUBLAS_OP_T, transb = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(e->op, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
    cublasLtMatmulDescSetAttribute(e->op, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));
    if (cublasLtMatrixLayoutCreate(&e->la, CUDA_R_16BF, k, n, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&e->lb, CUDA_R_16BF, k, m, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&e->lc, CUDA_R_16BF, n, m, n) != CUBLAS_STATUS_SUCCESS) {
        status = -2;
    } else if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        status = -3;
    } else {
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
        uint32_t mask = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask));
        int returned = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(g_lt, e->op, e->la, e->lb, e->lc, e->lc, pref, MAX_CAND,
                                                           e->heur, &returned);
        if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) status = -4;
        e->returned = returned;
    }
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (status != 0) {
        if (e->lc) cublasLtMatrixLayoutDestroy(e->lc);
        if (e->lb) cublasLtMatrixLayoutDestroy(e->lb);
        if (e->la) cublasLtMatrixLayoutDestroy(e->la);
        cublasLtMatmulDescDestroy(e->op);
        delete e;
        return status;
    }
    g_lt_entries.push_back(e);
    *out = e;
    return 0;
}

static LtEntry *lt_find(int m, int n, int k, size_t ws) {
    std::lock_guard<std::mutex> g(g_lt_mu);
    for (LtEntry *e : g_lt_entries)
        if (e->m == m && e->n == n && e->k == k && e->ws == ws) return e;
    return nullptr;
}

}  // namespace

// ----------------------------------------------------------------------------------------- C ABI

extern "C" int ty_tcg_variants(void) { return NVAR; }

extern "C" int ty_tcg_variant_info(int variant, int *info) {
    if (variant < 0 || variant >= NVAR || !info) return 1;
    const Var &v = VARS[variant];
    info[0] = v.bm;
    info[1] = v.bn;
    info[2] = v.bk;
    info[3] = v.wm * v.wn * 32;
    info[4] = v.st;
    info[5] = smem_of(v);
    info[6] = max_optin_smem();
    return 0;
}

extern "C" int ty_tcg_gemm(const void *a, const void *w, void *c, int m, int n, int k, int variant, void *stream) {
    if (m <= 16 || n < 1 || k < 8 || (k & 7) != 0 || variant < 0 || variant >= NVAR) return 1;
    if (!aligned16(a) || !aligned16(w) || !aligned16(c)) return 1;
    return dispatch_tcg<0, 4>(variant, a, w, nullptr, 0, 1, 0, c, m, n, k, (cudaStream_t)stream);
}

extern "C" int ty_tcg_gemm_coded(const void *a, const void *cw, const void *rawtab, int base, int ks, int nblk,
                                 int tch, void *c, int m, int n, int k, int variant, void *stream) {
    if (m <= 16 || variant < 0 || variant >= NVAR) return 1;
    if (coded_shape_declined(tch, base, ks, nblk, n, k)) return 1;
    if (!aligned16(a) || !aligned16(cw) || !aligned16(rawtab) || !aligned16(c)) return 1;
    cudaStream_t s = (cudaStream_t)stream;
    switch (tch) {
        case 4: return dispatch_tcg<1, 4>(variant, a, cw, rawtab, base, ks, nblk, c, m, n, k, s);
        case 3: return dispatch_tcg<1, 3>(variant, a, cw, rawtab, base, ks, nblk, c, m, n, k, s);
        default: return dispatch_tcg<1, 1>(variant, a, cw, rawtab, base, ks, nblk, c, m, n, k, s);
    }
}

extern "C" int ty_tcg_unpack(const void *cw, const void *rawtab, int base, int ks, int nblk, int tch, void *w_out,
                             int n, int k, void *stream) {
    if (coded_shape_declined(tch, base, ks, nblk, n, k)) return 1;
    if (!aligned16(cw) || !aligned16(rawtab) || !aligned16(w_out)) return 1;
    cudaStream_t s = (cudaStream_t)stream;
    const long long total = (long long)n * ks * nblk * 32;
    const int grid = (int)((total + 127) / 128);
    const uint32_t b4 = (uint32_t)base * 0x01010101u;
    switch (tch) {
        case 4: k_coded_unpack<4><<<grid, 128, 0, s>>>((const uint8_t *)cw, (const uint4 *)rawtab, b4, ks, nblk, (uint4 *)w_out, n, k); break;
        case 3: k_coded_unpack<3><<<grid, 128, 0, s>>>((const uint8_t *)cw, (const uint4 *)rawtab, b4, ks, nblk, (uint4 *)w_out, n, k); break;
        default: k_coded_unpack<1><<<grid, 128, 0, s>>>((const uint8_t *)cw, (const uint4 *)rawtab, b4, ks, nblk, (uint4 *)w_out, n, k); break;
    }
    cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : -(int)e;
}

extern "C" int ty_tcg_lt_candidates(int m, int n, int k, size_t ws_bytes, int *returned) {
    if (m < 1 || n < 1 || k < 1 || !returned) return 1;
    LtEntry *e = nullptr;
    int rc = lt_entry(m, n, k, ws_bytes, &e);
    if (rc != 0) return rc;
    *returned = e->returned;
    return 0;
}

extern "C" int ty_tcg_lt_run(const void *a, const void *w, void *c, int m, int n, int k, void *ws, size_t ws_bytes,
                             int idx, void *stream) {
    LtEntry *e = lt_find(m, n, k, ws_bytes);
    if (!e || idx < 0 || idx >= e->returned) return 1;  // candidates() first, outside graph capture
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(g_lt, e->op, &alpha, w, e->la, a, e->lb, &beta, c, e->lc, c, e->lc,
                                       &e->heur[idx].algo, ws, ws_bytes, (cudaStream_t)stream);
    return st == CUBLAS_STATUS_SUCCESS ? 0 : -(int)st - 1000;
}

extern "C" int ty_tcg_lt_describe(int m, int n, int k, size_t ws_bytes, int idx, char *buf, int len) {
    LtEntry *e = lt_find(m, n, k, ws_bytes);
    if (!e || idx < 0 || idx >= e->returned || !buf || len < 16) return 1;
    const cublasLtMatmulAlgo_t *al = &e->heur[idx].algo;
    auto get = [&](cublasLtMatmulAlgoConfigAttributes_t at) -> long long {
        uint32_t v = 0;
        size_t w = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(al, at, &v, sizeof(v), &w) != CUBLAS_STATUS_SUCCESS) return -1;
        return (long long)v;
    };
    snprintf(buf, (size_t)len,
             "idx=%d/%d algo=%lld tile=%lld stages=%lld splitk=%lld red=%lld swz=%lld custom=%lld inner=%lld "
             "cluster=%lld waves=%.2f ws=%zu lt=%zu",
             idx, e->returned, get(CUBLASLT_ALGO_CONFIG_ID), get(CUBLASLT_ALGO_CONFIG_TILE_ID),
             get(CUBLASLT_ALGO_CONFIG_STAGES_ID), get(CUBLASLT_ALGO_CONFIG_SPLITK_NUM),
             get(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME), get(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING),
             get(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION), get(CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID),
             get(CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID), (double)e->heur[idx].wavesCount,
             (size_t)e->heur[idx].workspaceSize, (size_t)cublasLtGetVersion());
    return 0;
}
