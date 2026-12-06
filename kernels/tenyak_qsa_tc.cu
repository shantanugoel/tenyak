// Tensor-core sparse attention for QSA prefill: "tile-union" flash attention.
//
// The FMA kernel in tenyak_qsa.cu gives every query its own block and gathers
// its own 2051 selected KV rows, so a 4096-query chunk reads 4096 x 2051 x 2 x
// 512 B = 8.6 GB of K/V per kv head per layer, and computes each score with a
// 256-wide FMA dot and a 5-step shuffle reduction.  It ran at ~2.7 TFLOP/s.
//
// Here a block owns R adjacent query tokens (R*8 query heads of one kv head)
// and walks the UNION of their selections once, in position order, 32 keys at
// a time: K and V tiles are gathered with cp.async into swizzled shared
// memory, QK^T and PV run on mma.sync.m16n8k16 (bf16 in, fp32 accumulate), and
// each query only sees the keys its own selection contains, via an R-bit mask
// per union entry.  Adjacent queries select nearly the same groups, so the
// union is barely larger than one selection and the K/V traffic drops ~R-fold.
//
// Numerics: scores are fp32 (exact products, mma accumulation order);
// softmax is the standard online (flash) form; P is rounded to bf16 before the
// PV product, as upstream's eager path rounds its softmax output to bf16
// before `attn_weights @ value_states`.
//
// Three kernels:
//   k_qsa_tc_tiles  -- one block: split rows into tiles of <= R rows, never
//                      crossing a sequence, aligned to position multiples of R
//   k_qsa_tc_union  -- per tile: bitmap of selected groups -> sorted union of
//                      positions + per-entry R-bit query mask
//   k_qsa_tc_attn   -- per (tile, kv head): the flash attention above

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "tenyak_kvq.cuh"

typedef __nv_bfloat16 bf16;

#define TY_CHECK(expr)                                                       \
    do {                                                                     \
        cudaError_t _e = (expr);                                             \
        if (_e != cudaSuccess) {                                             \
            fprintf(stderr, "[tenyak] CUDA error %s at %s:%d: %s\n",         \
                    #expr, __FILE__, __LINE__, cudaGetErrorString(_e));      \
            return (int)_e;                                                  \
        }                                                                    \
    } while (0)

#define QTC_D 256
#define QTC_NREP 8
#define QTC_KT 32

// ---------------------------------------------------------------- tiles

// tiles[2k] = first row, tiles[2k+1] = row count; *ntiles = count.
__global__ void k_qsa_tc_tiles(const int *__restrict__ slot, const int *__restrict__ pos, int T,
                               int R, int *__restrict__ tiles, int *__restrict__ ntiles) {
    __shared__ int sums[1024];
    const int tid = threadIdx.x, nt = blockDim.x;
    const int per = (T + nt - 1) / nt;
    const int a = tid * per, b = min(T, a + per);
    int cnt = 0;
    for (int r = a; r < b; ++r)
        cnt += (r == 0 || slot[r] != slot[r - 1] || (pos[r] % R) == 0) ? 1 : 0;
    sums[tid] = cnt;
    __syncthreads();
    for (int off = 1; off < nt; off <<= 1) {
        const int v = (tid >= off) ? sums[tid - off] : 0;
        __syncthreads();
        sums[tid] += v;
        __syncthreads();
    }
    int k = sums[tid] - cnt;
    const int total = sums[nt - 1];
    for (int r = a; r < b; ++r) {
        if (r == 0 || slot[r] != slot[r - 1] || (pos[r] % R) == 0) {
            tiles[2 * k] = r;
            ++k;
        }
    }
    __syncthreads();
    // lengths: next tile's start (or T) minus this one's
    for (int i = tid; i < total; i += nt) {
        const int st = tiles[2 * i];
        const int en = (i + 1 < total) ? tiles[2 * (i + 1)] : T;
        tiles[2 * i + 1] = en - st;
    }
    if (tid == 0) *ntiles = total;
}

// ---------------------------------------------------------------- union

// Dynamic smem: nw_max words of bitmap + nw_max ints of prefix.
__global__ void __launch_bounds__(256) k_qsa_tc_union(
    const int *__restrict__ idx, const int *__restrict__ pos, const int *__restrict__ tiles,
    const int *__restrict__ ntiles, int *__restrict__ upos, unsigned *__restrict__ umask,
    int *__restrict__ ucount, int W, int R, int nw_max) {
    extern __shared__ unsigned qtc_sm[];
    unsigned *bits = qtc_sm;
    int *pref = (int *)(qtc_sm + nw_max);
    __shared__ int warp_tot[8];
    const int tile = blockIdx.x;
    if (tile >= *ntiles) return;
    const int tid = threadIdx.x, nthr = blockDim.x;
    const int r0 = tiles[2 * tile], nr = tiles[2 * tile + 1];
    const int pmax = pos[r0 + nr - 1];
    int nw = ((pmax >> 2) >> 5) + 1;
    if (nw > nw_max) nw = nw_max;
    const size_t base = (size_t)tile * R * W;

    for (int i = tid; i < nw; i += nthr) bits[i] = 0u;
    __syncthreads();
    const int *irow = idx + (size_t)r0 * W;
    for (int e = tid; e < nr * W; e += nthr) {
        const int p = irow[e];
        if (p >= 0) atomicOr(&bits[p >> 7], 1u << ((p >> 2) & 31));
    }
    __syncthreads();

    // exclusive prefix of popcounts over the words, contiguous chunk per thread
    const int per = (nw + nthr - 1) / nthr;
    const int a = tid * per, b = min(nw, a + per);
    int c = 0;
    for (int i = a; i < b; ++i) c += __popc(bits[i]);
    // block scan of c
    const int lane = tid & 31, warp = tid >> 5;
    int incl = c;
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl, off);
        if (lane >= off) incl += v;
    }
    if (lane == 31) warp_tot[warp] = incl;
    __syncthreads();
    int woff = 0;
    for (int w = 0; w < warp; ++w) woff += warp_tot[w];
    int run = woff + incl - c;
    for (int i = a; i < b; ++i) {
        pref[i] = run;
        run += __popc(bits[i]);
    }
    int total = 0;
    for (int w = 0; w < (nthr >> 5); ++w) total += warp_tot[w];
    __syncthreads();

    // positions (4 per selected group) and zeroed masks
    for (int i = tid; i < nw; i += nthr) {
        unsigned wbits = bits[i];
        int rk = pref[i];
        while (wbits) {
            const int bpos = __ffs(wbits) - 1;
            wbits &= wbits - 1;
            const int g = i * 32 + bpos;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                upos[base + (size_t)rk * 4 + j] = g * 4 + j;
                umask[base + (size_t)rk * 4 + j] = 0u;
            }
            ++rk;
        }
    }
    __syncthreads();
    for (int e = tid; e < nr * W; e += nthr) {
        const int p = irow[e];
        if (p >= 0) {
            const int g = p >> 2;
            const unsigned wv = bits[g >> 5];
            const int rk = pref[g >> 5] + __popc(wv & ((1u << (g & 31)) - 1u));
            atomicOr(&umask[base + (size_t)rk * 4 + (p & 3)], 1u << (e / W));
        }
    }
    if (tid == 0) ucount[tile] = total * 4;
}

// ---------------------------------------------------------------- attention

__device__ __forceinline__ void qtc_cp16(void *dst, const void *src, bool valid) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    const int sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(sz));
}
__device__ __forceinline__ void qtc_cp4(void *dst, const void *src, bool valid) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(d), "l"(src),
                 "r"(valid ? 4 : 0));
}
__device__ __forceinline__ void qtc_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void qtc_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void qtc_ldsm4(unsigned &r0, unsigned &r1, unsigned &r2, unsigned &r3,
                                          const void *p) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void qtc_ldsm4t(unsigned &r0, unsigned &r1, unsigned &r2, unsigned &r3,
                                           const void *p) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void qtc_mma(float *c, const unsigned *a, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned qtc_pack(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<unsigned *>(&v);
}

// smem tile: [KT rows][32 chunks of 16 B], chunk index XOR (row & 7)
__device__ __forceinline__ int qtc_off(int row, int chunk) {
    return row * QTC_D + ((chunk ^ (row & 7)) << 3);
}

// A quantised cache (tenyak_kvq.cuh) is gathered raw into a double-buffered
// staging area with cp.async, one row of one kv head per (tile row, K|V):
//   [value bytes][nvfp4: 16 B block scales][fp32 row scale][pad]
// and dequantised into a single bf16 K/V tile in the layout the bf16 path
// gathers into, so the MMA code is unchanged.
template <int FMT> struct QtcStage {
    static constexpr int HB = FMT == KVQ_NVFP4 ? QTC_D / 2 : QTC_D;  // value bytes
    static constexpr int BS = FMT == KVQ_NVFP4 ? HB : -1;            // block scales
    static constexpr int RS = FMT == KVQ_NVFP4 ? HB + 16 : HB;       // row scale
    static constexpr int ROW = RS + 16;                              // staging row
    static constexpr int NCH = HB / 16 + (FMT == KVQ_NVFP4 ? 1 : 0) + 1;  // copies per row
};

template <int FMT>
__host__ __forceinline__ size_t qtc_smem_bytes(int R) {
    const size_t tail = 6 * QTC_KT * 4 + (size_t)(R / 2) * QTC_KT * 4;
    if (FMT == KVQ_BF16) return (size_t)2 * 2 * QTC_KT * QTC_D * sizeof(bf16) + tail;
    return (size_t)2 * QTC_KT * QTC_D * sizeof(bf16) + (size_t)2 * 2 * QTC_KT * QtcStage<FMT>::ROW + tail;
}

template <int R, int FMT>
__global__ void __launch_bounds__(R * 16) k_qsa_tc_attn(
    const bf16 *__restrict__ q, const void *__restrict__ k_cache, const void *__restrict__ v_cache,
    const int *__restrict__ slot, const int *__restrict__ tiles, const int *__restrict__ ntiles,
    const int *__restrict__ upos, const unsigned *__restrict__ umask,
    const int *__restrict__ ucount, bf16 *__restrict__ out, int Hq, int Hkv, int max_len, int W,
    float scale_log2, int compact, const bf16 *__restrict__ gate, int gate_ld,
    long long slot_bytes, int row_bytes) {
    constexpr int NT = R * 16;
    constexpr bool QUANT = FMT != KVQ_BF16;
    // bf16: K/V tiles double-buffered; quantised: one bf16 tile, staging x2
    constexpr int NBUF = QUANT ? 1 : 2;
    using SG = QtcStage<FMT == KVQ_BF16 ? KVQ_FP8 : FMT>;
    extern __shared__ __align__(16) unsigned char qtc_smem[];
    bf16 *Ks = (bf16 *)qtc_smem;                     // [NBUF][KT][D]
    bf16 *Vs = Ks + NBUF * QTC_KT * QTC_D;           // [NBUF][KT][D]
    uint8_t *Raw = (uint8_t *)(Vs + NBUF * QTC_KT * QTC_D);  // quantised: [2][K|V][KT][ROW]
    unsigned *Ms = (unsigned *)(Raw + (QUANT ? 2 * 2 * QTC_KT * SG::ROW : 0)); // [3][KT] masks, [3][KT] positions
    int *Ls = (int *)(Ms + 6 * QTC_KT);              // [R/2 warps][KT]

    const int tile = blockIdx.x;
    if (tile >= *ntiles) return;
    const int kvh = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = tiles[2 * tile], nr = tiles[2 * tile + 1];
    const int s = slot[r0];
    const int n = ucount[tile];
    const size_t ubase = (size_t)tile * R * W;
    const int g = lane >> 2, q4 = lane & 3;

    // ---- Q fragments for this warp's two tokens x 8 heads ----
    const int ta = 2 * warp, tb = 2 * warp + 1;
    const bool va = ta < nr, vb = tb < nr;
    const bf16 *qa = q + ((size_t)(r0 + (va ? ta : 0)) * Hq + kvh * QTC_NREP + g) * QTC_D;
    const bf16 *qb = q + ((size_t)(r0 + (vb ? tb : 0)) * Hq + kvh * QTC_NREP + g) * QTC_D;
    unsigned qf[16][4];
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        const int col = kk * 16 + 2 * q4;
        qf[kk][0] = va ? *reinterpret_cast<const unsigned *>(qa + col) : 0u;
        qf[kk][1] = vb ? *reinterpret_cast<const unsigned *>(qb + col) : 0u;
        qf[kk][2] = va ? *reinterpret_cast<const unsigned *>(qa + col + 8) : 0u;
        qf[kk][3] = vb ? *reinterpret_cast<const unsigned *>(qb + col + 8) : 0u;
    }

    float o[32][4];
#pragma unroll
    for (int d = 0; d < 32; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    const size_t row_stride = (size_t)Hkv * QTC_D;
    const bf16 *kb = (const bf16 *)k_cache + (size_t)s * max_len * row_stride + (size_t)kvh * QTC_D;
    const bf16 *vbp = (const bf16 *)v_cache + (size_t)s * max_len * row_stride + (size_t)kvh * QTC_D;
    // quantised: the slot's first token row, and where head kvh's pieces are
    const uint8_t *kq = (const uint8_t *)k_cache + (size_t)s * slot_bytes;
    const uint8_t *vq = (const uint8_t *)v_cache + (size_t)s * slot_bytes;
    const int q_val = kvh * SG::HB;
    const int q_bs = kvq_bs_off(FMT, Hkv, QTC_D) + kvh * (QTC_D / 16);
    const int q_rs = kvq_rs_off(FMT, Hkv, QTC_D) + kvh * 4;

    // The union entries (position, query mask) of tile kt+2 are staged into a
    // 3-slot ring with cp.async while tile kt+1's K/V rows are gathered using
    // tile kt+1's, already in shared memory.  Reading them from global inside
    // the gather put a dependent round trip in front of every tile.
    unsigned *Mr = Ms;                    // [3][KT] masks (0 past the union)
    int *Pr = (int *)(Ms + 3 * QTC_KT);   // [3][KT] positions
    auto load_idx = [&](int kt) {
        if (tid < 2 * QTC_KT) {
            const int sl = kt % 3, r = tid & (QTC_KT - 1);
            const int e = kt * QTC_KT + r;
            const bool ok = e < n;
            if (tid < QTC_KT) qtc_cp4(Mr + sl * QTC_KT + r, umask + ubase + (ok ? e : 0), ok);
            else qtc_cp4(Pr + sl * QTC_KT + r, upos + ubase + (ok ? e : 0), ok);
        }
    };
    auto load_kv = [&](int kt) {
        if constexpr (QUANT) {
            // raw rows into staging buffer kt & 1 (an invalid row is zero-filled:
            // its values and scales are 0, so it dequantises to 0 like bf16's)
            uint8_t *KR = Raw + (kt & 1) * 2 * QTC_KT * SG::ROW;
            uint8_t *VR = KR + QTC_KT * SG::ROW;
            const int sl = kt % 3;
            for (int c = tid; c < QTC_KT * SG::NCH; c += NT) {
                const int row = c / SG::NCH, ch = c - row * SG::NCH;
                const bool valid = Mr[sl * QTC_KT + row] != 0u;
                const int p = valid ? Pr[sl * QTC_KT + row] : 0;
                const uint8_t *ks = kq + (size_t)p * row_bytes, *vs = vq + (size_t)p * row_bytes;
                uint8_t *kd = KR + row * SG::ROW, *vd = VR + row * SG::ROW;
                if (ch < SG::HB / 16) {
                    qtc_cp16(kd + ch * 16, ks + q_val + ch * 16, valid);
                    qtc_cp16(vd + ch * 16, vs + q_val + ch * 16, valid);
                } else if (ch == SG::NCH - 1) {
                    qtc_cp4(kd + SG::RS, ks + q_rs, valid);
                    qtc_cp4(vd + SG::RS, vs + q_rs, valid);
                } else {
                    qtc_cp16(kd + SG::BS, ks + q_bs, valid);
                    qtc_cp16(vd + SG::BS, vs + q_bs, valid);
                }
            }
        } else {
            bf16 *K = Ks + (kt & 1) * QTC_KT * QTC_D;
            bf16 *V = Vs + (kt & 1) * QTC_KT * QTC_D;
            const int sl = kt % 3;
            for (int c = tid; c < QTC_KT * 32; c += NT) {
                const int row = c >> 5, ch = c & 31;
                const bool valid = Mr[sl * QTC_KT + row] != 0u;
                const int p = valid ? Pr[sl * QTC_KT + row] : 0;
                qtc_cp16(K + qtc_off(row, ch), kb + (size_t)p * row_stride + ch * 8, valid);
                qtc_cp16(V + qtc_off(row, ch), vbp + (size_t)p * row_stride + ch * 8, valid);
            }
        }
    };
    // quantised: staging buffer kt & 1 -> the bf16 tile, 8 elements a step
    auto dequant = [&](int kt) {
        const uint8_t *KR = Raw + (kt & 1) * 2 * QTC_KT * SG::ROW;
        for (int c = tid; c < 2 * QTC_KT * 32; c += NT) {
            const int kv = c / (QTC_KT * 32), r = c - kv * (QTC_KT * 32);
            const int row = r >> 5, ch = r & 31;
            const uint8_t *src = KR + (kv * QTC_KT + row) * SG::ROW;
            const float rs = *reinterpret_cast<const float *>(src + SG::RS);
            float f[8];
            if constexpr (FMT == KVQ_FP8) {
                const uint2 v = *reinterpret_cast<const uint2 *>(src + ch * 8);
                const uint16_t *w = reinterpret_cast<const uint16_t *>(&v);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 x = kvq_e4m3x2(w[j]);
                    f[2 * j] = x.x;
                    f[2 * j + 1] = x.y;
                }
            } else {
                const float sb = kvq_e4m3(src[SG::BS + ch / 2]);
                const uint32_t v = *reinterpret_cast<const uint32_t *>(src + ch * 4);
#pragma unroll
                for (int j = 0; j < 8; ++j) f[j] = kvq_e2m1((v >> (4 * j)) & 0xfu) * sb;
            }
            uint4 o;
            unsigned *ov = reinterpret_cast<unsigned *>(&o);
#pragma unroll
            for (int j = 0; j < 4; ++j) ov[j] = qtc_pack(f[2 * j] * rs, f[2 * j + 1] * rs);
            *reinterpret_cast<uint4 *>((kv ? Vs : Ks) + qtc_off(row, ch)) = o;
        }
    };

    const int nkt = (n + QTC_KT - 1) / QTC_KT;
    if (nkt > 0) {
        load_idx(0);
        if (nkt > 1) load_idx(1);
        qtc_commit();
        qtc_wait<0>();
        __syncthreads();
        load_kv(0);
        qtc_commit();
    }
    for (int kt = 0; kt < nkt; ++kt) {
        const int st = kt & 1;
        // the only group in flight is {K/V of kt, entries of kt+1}
        qtc_wait<0>();
        __syncthreads();  // also: every warp is done with tile kt-1's buffers
        if (kt + 2 < nkt) load_idx(kt + 2);
        if (kt + 1 < nkt) load_kv(kt + 1);
        qtc_commit();
        if constexpr (QUANT) {
            // staging kt landed at the wait; every warp is done with the tile
            dequant(kt);
            __syncthreads();
        }
        const bf16 *K = Ks + (QUANT ? 0 : st) * QTC_KT * QTC_D;
        const bf16 *V = Vs + (QUANT ? 0 : st) * QTC_KT * QTC_D;
        const unsigned *M = Mr + (kt % 3) * QTC_KT;

        // ---- this warp's entries of the tile ----
        // The union holds every key any of the block's R tokens selected,
        // ~2-4x one selection, and this warp's two tokens see only theirs.
        // ldmatrix takes a row address per lane, so the warp packs the
        // entries ta or tb selected (in tile order) and runs QK on ceil(c/8)
        // key columns and PV on ceil(c/16) key steps instead of 4 and 2.
        // Each token still meets its keys in the same 32-entry windows, so
        // the running max and P's bf16 rounding are unchanged.
        // compact == 0: the identity list, i.e. the unpacked kernel.
        int *lst = Ls + warp * QTC_KT;
        const unsigned mk_l = M[lane];
        const bool sel_l = !compact || (((mk_l >> ta) | (mk_l >> tb)) & 1u);
        const unsigned bits = __ballot_sync(0xffffffffu, sel_l);
        const int c = __popc(bits);
        if (sel_l) lst[__popc(bits & ((1u << lane) - 1u))] = lane;
        __syncwarp();
        if (c > 0) {
        const int nj = (c + 7) >> 3, nk2 = (c + 15) >> 4;

        // ---- S = Q K^T : 16 rows x (8 * nj) keys per warp ----
        int krow[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int sl = 8 * j + (lane & 7);
            krow[j] = sl < c ? lst[sl] : 0;
        }
        float sc[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
#pragma unroll
        for (int kk2 = 0; kk2 < 8; ++kk2) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < nj) {
                    unsigned b0, b1, b2, b3;
                    const int ch = 4 * kk2 + (lane >> 3);
                    qtc_ldsm4(b0, b1, b2, b3, K + qtc_off(krow[j], ch));
                    qtc_mma(sc[j], qf[2 * kk2], b0, b1);
                    qtc_mma(sc[j], qf[2 * kk2 + 1], b2, b3);
                }
            }
        }

        // ---- mask + online softmax (base 2) ----
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int sl = 8 * j + 2 * q4 + e;
                const unsigned mk = sl < c ? M[lst[sl]] : 0u;
                const float s0 = ((mk >> ta) & 1u) ? sc[j][e] * scale_log2 : -INFINITY;
                const float s1 = ((mk >> tb) & 1u) ? sc[j][2 + e] * scale_log2 : -INFINITY;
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
        const float mu0 = (mn0 == -INFINITY) ? 0.f : mn0;
        const float mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
        const float c0 = exp2f(m0 - mu0), c1 = exp2f(m1 - mu1);
        m0 = mn0;
        m1 = mn1;
        float ls0 = 0.f, ls1 = 0.f;
        unsigned pa[2][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p0 = exp2f(sc[j][0] - mu0), p1 = exp2f(sc[j][1] - mu0);
            const float p2 = exp2f(sc[j][2] - mu1), p3 = exp2f(sc[j][3] - mu1);
            // the sum uses the same bf16-rounded p the PV product sees
            const unsigned lo = qtc_pack(p0, p1), hi = qtc_pack(p2, p3);
            const __nv_bfloat162 blo = *reinterpret_cast<const __nv_bfloat162 *>(&lo);
            const __nv_bfloat162 bhi = *reinterpret_cast<const __nv_bfloat162 *>(&hi);
            ls0 += __low2float(blo) + __high2float(blo);
            ls1 += __low2float(bhi) + __high2float(bhi);
            pa[j >> 1][(j & 1) * 2 + 0] = lo;
            pa[j >> 1][(j & 1) * 2 + 1] = hi;
        }
        l0 = l0 * c0 + ls0;
        l1 = l1 * c1 + ls1;
#pragma unroll
        for (int d = 0; d < 32; ++d) {
            o[d][0] *= c0;
            o[d][1] *= c0;
            o[d][2] *= c1;
            o[d][3] *= c1;
        }

        // ---- O += P V ----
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
                    qtc_ldsm4t(b0, b1, b2, b3, V + qtc_off(vrow, ch));
                    qtc_mma(o[d], pa[j2], b0, b1);
                    qtc_mma(o[d + 1], pa[j2], b2, b3);
                }
            }
        }
        }  // c > 0
        __syncwarp();  // lst is rewritten next tile
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float i0 = (l0 > 0.f) ? 1.f / l0 : 0.f;
    const float i1 = (l1 > 0.f) ? 1.f / l1 : 0.f;
    // with `gate`: out = bf16(bf16(o / l) * bf16(sigmoid(gate))), the
    // k_sigmoid + k_mul pair the caller would otherwise run
    auto store = [&](int tok, float a0, float a1, int d) {
        const size_t row = (size_t)(r0 + tok) * Hq + kvh * QTC_NREP + g;
        __nv_bfloat162 v = __floats2bfloat162_rn(a0, a1);
        if (gate) {
            const bf16 *gr = gate + row * gate_ld + 8 * d + 2 * q4;
            const float g0 = __bfloat162float(__float2bfloat16(1.f / (1.f + expf(-__bfloat162float(gr[0])))));
            const float g1 = __bfloat162float(__float2bfloat16(1.f / (1.f + expf(-__bfloat162float(gr[1])))));
            v = __floats2bfloat162_rn(__low2float(v) * g0, __high2float(v) * g1);
        }
        *reinterpret_cast<__nv_bfloat162 *>(out + row * QTC_D + 8 * d + 2 * q4) = v;
    };
    if (va) {
#pragma unroll
        for (int d = 0; d < 32; ++d) store(ta, o[d][0] * i0, o[d][1] * i0, d);
    }
    if (vb) {
#pragma unroll
        for (int d = 0; d < 32; ++d) store(tb, o[d][2] * i1, o[d][3] * i1, d);
    }
}

// ---------------------------------------------------------------- launch

static void *g_qtc_ws = nullptr;
static size_t g_qtc_ws_bytes = 0;

static int qtc_r() {
    static int r = -1;
    if (r < 0) {
        const char *e = getenv("TENYAK_QSA_RQ");
        // 16 measured best at 64k: 160 ms/call vs 208 for 8 (real attention
        // 506 ms with the FMA kernel).  32 does not fit: Q lives in registers.
        r = e ? atoi(e) : 16;
        if (r != 8 && r != 16) r = 16;
    }
    return r;
}

// Returns 1 if the tensor-core path ran, 0 if the caller must use the FMA path.
// The KV cache must already hold this call's rows.
template <int R, int FMT>
static int qtc_launch(dim3 grid, size_t asmem, cudaStream_t st, const bf16 *q, const void *k_cache,
                      const void *v_cache, const int *slot, const int *tiles, const int *ntiles,
                      const int *upos, const unsigned *umask, const int *ucount, bf16 *out, int Hq,
                      int Hkv, int max_len, int W, float scale_log2, int compact,
                      const bf16 *gate, int gate_ld, long long slot_bytes, int row_bytes) {
    static bool attr = false;
    if (!attr) {
        TY_CHECK(cudaFuncSetAttribute(k_qsa_tc_attn<R, FMT>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)asmem));
        attr = true;
    }
    k_qsa_tc_attn<R, FMT><<<grid, R * 16, asmem, st>>>(q, k_cache, v_cache, slot, tiles, ntiles, upos,
                                                       umask, ucount, out, Hq, Hkv, max_len, W,
                                                       scale_log2, compact, gate, gate_ld,
                                                       slot_bytes, row_bytes);
    TY_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int ty_qsa_attention_tc_kv(const void *q, const int *out_idx, const void *k_cache,
                                      const void *v_cache, const int *slot, const int *pos,
                                      void *out, int T, int S, int max_len, int Hq, int Hkv,
                                      int D, int W, const void *gate, int gate_ld, int kv_fmt,
                                      long long slot_bytes, void *stream, int *ran);

extern "C" int ty_qsa_attention_tc(const void *q, const int *out_idx, const void *k_cache,
                                   const void *v_cache, const int *slot, const int *pos,
                                   void *out, int T, int S, int max_len, int Hq, int Hkv, int D,
                                   int W, const void *gate, int gate_ld, void *stream, int *ran) {
    return ty_qsa_attention_tc_kv(q, out_idx, k_cache, v_cache, slot, pos, out, T, S, max_len, Hq,
                                  Hkv, D, W, gate, gate_ld, KVQ_BF16, 0, stream, ran);
}

// `kv_fmt` / `slot_bytes`: the cache format and per-slot stride
// (tenyak_kvq.cuh; bf16 ignores slot_bytes).
extern "C" int ty_qsa_attention_tc_kv(const void *q, const int *out_idx, const void *k_cache,
                                      const void *v_cache, const int *slot, const int *pos,
                                      void *out, int T, int S, int max_len, int Hq, int Hkv,
                                      int D, int W, const void *gate, int gate_ld, int kv_fmt,
                                      long long slot_bytes, void *stream, int *ran) {
    *ran = 0;
    if (D != QTC_D || Hq != Hkv * QTC_NREP || T <= 0 || T > 65536) return 0;
    if (kv_fmt != KVQ_BF16 && kv_fmt != KVQ_FP8 && kv_fmt != KVQ_NVFP4) return 0;
    const int row_bytes = kvq_row_bytes(kv_fmt, Hkv, D);
    const int R = qtc_r();
    const int nw_max = (max_len >> 7) + 2;
    const size_t usmem = (size_t)nw_max * 8;
    if (usmem > 96 * 1024) return 0;
    const int maxt = T / R + 2 * S + 2;
    const size_t tiles_b = ((size_t)maxt * 2 + 4) * 4;
    const size_t cnt_b = (size_t)maxt * 4;
    const size_t ent = (size_t)maxt * R * W;
    const size_t need = tiles_b + cnt_b + ent * 8 + 256;
    if (need > g_qtc_ws_bytes) {
        if (g_qtc_ws) cudaFree(g_qtc_ws);
        g_qtc_ws = nullptr;
        g_qtc_ws_bytes = 0;
        if (cudaMalloc(&g_qtc_ws, need) != cudaSuccess) return 0;
        g_qtc_ws_bytes = need;
    }
    char *w = (char *)g_qtc_ws;
    int *tiles = (int *)w;
    int *ntiles = tiles + 2 * maxt;
    int *ucount = (int *)(w + tiles_b);
    int *upos = (int *)(w + tiles_b + cnt_b);
    unsigned *umask = (unsigned *)(upos + ent);

    cudaStream_t st = (cudaStream_t)stream;
    k_qsa_tc_tiles<<<1, 1024, 0, st>>>(slot, pos, T, R, tiles, ntiles);
    TY_CHECK(cudaGetLastError());
    static size_t attr_u = 0;
    if (usmem > attr_u) {
        TY_CHECK(cudaFuncSetAttribute(k_qsa_tc_union, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      (int)usmem));
        attr_u = usmem;
    }
    k_qsa_tc_union<<<maxt, 256, usmem, st>>>(out_idx, pos, tiles, ntiles, upos, umask, ucount, W,
                                             R, nw_max);
    TY_CHECK(cudaGetLastError());

    if (getenv("TENYAK_QSA_TC_STATS")) {
        int nt = 0;
        cudaStreamSynchronize(st);
        cudaMemcpy(&nt, ntiles, 4, cudaMemcpyDeviceToHost);
        int *uc = (int *)malloc((size_t)nt * 4);
        int *tl = (int *)malloc((size_t)nt * 8);
        cudaMemcpy(uc, ucount, (size_t)nt * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(tl, tiles, (size_t)nt * 8, cudaMemcpyDeviceToHost);
        double su = 0, sr = 0;
        for (int i = 0; i < nt; ++i) { su += uc[i]; sr += tl[2 * i + 1]; }
        fprintf(stderr, "[qsa-tc] T %d R %d tiles %d  mean union %.0f entries (%.2fx of W=%d), rows/tile %.1f\n",
                T, R, nt, su / nt, su / nt / W, W, sr / nt);
        free(uc); free(tl);
    }
    const size_t asmem = kv_fmt == KVQ_FP8     ? qtc_smem_bytes<KVQ_FP8>(R)
                         : kv_fmt == KVQ_NVFP4 ? qtc_smem_bytes<KVQ_NVFP4>(R)
                                               : qtc_smem_bytes<KVQ_BF16>(R);
    static int compact = -1;
    if (compact < 0) {
        const char *e = getenv("TENYAK_QSA_TC_COMPACT");
        compact = (e && e[0] == '0') ? 0 : 1;
    }
    const float scale_log2 = (1.0f / sqrtf((float)D)) * 1.4426950408889634f;
    dim3 grid(maxt, Hkv);
    // TENYAK_QSA_TC_SELFCHECK=N: for N calls, rerun with the identity entry
    // list (the unpacked kernel) and report how far the packed output is.
    // The engine runs this in place (out == q), so q is copied first.
    static int sc_left = -1;
    if (sc_left < 0) {
        const char *e = getenv("TENYAK_QSA_TC_SELFCHECK");
        sc_left = e ? atoi(e) : 0;
    }
    bf16 *qcopy = nullptr;
    const size_t nq_el = (size_t)T * Hq * QTC_D;
    if (sc_left > 0 && compact && R == 16 &&
        cudaMalloc((void **)&qcopy, nq_el * sizeof(bf16)) == cudaSuccess)
        TY_CHECK(cudaMemcpyAsync(qcopy, q, nq_el * sizeof(bf16), cudaMemcpyDeviceToDevice, st));
    {
#define QTC_GO(RR, F)                                                                              \
    qtc_launch<RR, F>(grid, asmem, st, (const bf16 *)q, k_cache, v_cache, slot, tiles, ntiles, upos, \
                      umask, ucount, (bf16 *)out, Hq, Hkv, max_len, W, scale_log2, compact,         \
                      (const bf16 *)gate, gate_ld, slot_bytes, row_bytes)
        int rc;
        if (kv_fmt == KVQ_FP8) rc = R == 8 ? QTC_GO(8, KVQ_FP8) : QTC_GO(16, KVQ_FP8);
        else if (kv_fmt == KVQ_NVFP4) rc = R == 8 ? QTC_GO(8, KVQ_NVFP4) : QTC_GO(16, KVQ_NVFP4);
        else rc = R == 8 ? QTC_GO(8, KVQ_BF16) : QTC_GO(16, KVQ_BF16);
        if (rc != 0) return rc;
    }
    if (qcopy) {
        --sc_left;
        const size_t n = nq_el;
        bf16 *ref = nullptr;
        if (cudaMalloc((void **)&ref, n * sizeof(bf16)) == cudaSuccess) {
            const int compact0 = 0;
            {
                const bf16 *q0 = qcopy;
                const int compact = compact0;
                auto launch16 = [&](auto fmt_tag) {
                    constexpr int F = decltype(fmt_tag)::value;
                    return qtc_launch<16, F>(grid, asmem, st, q0, k_cache, v_cache, slot, tiles,
                                             ntiles, upos, umask, ucount, ref, Hq, Hkv, max_len, W,
                                             scale_log2, compact, (const bf16 *)gate, gate_ld,
                                             slot_bytes, row_bytes);
                };
                int rc2;
                if (kv_fmt == KVQ_FP8) rc2 = launch16(std::integral_constant<int, KVQ_FP8>());
                else if (kv_fmt == KVQ_NVFP4) rc2 = launch16(std::integral_constant<int, KVQ_NVFP4>());
                else rc2 = launch16(std::integral_constant<int, KVQ_BF16>());
                if (rc2 != 0) return rc2;
            }
#undef QTC_GO
            TY_CHECK(cudaStreamSynchronize(st));
            bf16 *ha = (bf16 *)malloc(n * sizeof(bf16)), *hb = (bf16 *)malloc(n * sizeof(bf16));
            cudaMemcpy(ha, ref, n * sizeof(bf16), cudaMemcpyDeviceToHost);
            cudaMemcpy(hb, out, n * sizeof(bf16), cudaMemcpyDeviceToHost);
            size_t bad = 0;
            double worst = 0, worst_rel = 0, sa = 0;
            for (size_t i = 0; i < n; ++i) {
                const float a = __bfloat162float(ha[i]), b = __bfloat162float(hb[i]);
                sa += fabs(a);
                if (a != b) {
                    ++bad;
                    const double d = fabs((double)a - b);
                    if (d > worst) worst = d;
                    const double rl = d / (fabs(a) > 1e-3 ? fabs(a) : 1e-3);
                    if (rl > worst_rel) worst_rel = rl;
                }
            }
            fprintf(stderr,
                    "[qsa-tc] selfcheck T=%d: packed vs unpacked: %zu of %zu bf16 outputs differ, "
                    "max |d| %.3e, max rel %.3e, mean |out| %.3e\n",
                    T, bad, n, worst, worst_rel, sa / n);
            free(ha);
            free(hb);
            cudaFree(ref);
        }
        cudaFree(qcopy);
    }
    *ran = 1;
    return 0;
}
