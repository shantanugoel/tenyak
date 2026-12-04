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
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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

template <int R>
__global__ void __launch_bounds__(R * 16) k_qsa_tc_attn(
    const bf16 *__restrict__ q, const bf16 *__restrict__ k_cache, const bf16 *__restrict__ v_cache,
    const int *__restrict__ slot, const int *__restrict__ tiles, const int *__restrict__ ntiles,
    const int *__restrict__ upos, const unsigned *__restrict__ umask,
    const int *__restrict__ ucount, bf16 *__restrict__ out, int Hq, int Hkv, int max_len, int W,
    float scale_log2) {
    constexpr int NT = R * 16;
    extern __shared__ __align__(16) unsigned char qtc_smem[];
    bf16 *Ks = (bf16 *)qtc_smem;                     // [2][KT][D]
    bf16 *Vs = Ks + 2 * QTC_KT * QTC_D;              // [2][KT][D]
    unsigned *Ms = (unsigned *)(Vs + 2 * QTC_KT * QTC_D); // [2][KT]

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
    const bf16 *kb = k_cache + (size_t)s * max_len * row_stride + (size_t)kvh * QTC_D;
    const bf16 *vbp = v_cache + (size_t)s * max_len * row_stride + (size_t)kvh * QTC_D;

    auto load_tile = [&](int kt, int st) {
        bf16 *K = Ks + st * QTC_KT * QTC_D;
        bf16 *V = Vs + st * QTC_KT * QTC_D;
        for (int c = tid; c < QTC_KT * 32; c += NT) {
            const int row = c >> 5, ch = c & 31;
            const int e = kt * QTC_KT + row;
            bool valid = false;
            int p = 0;
            if (e < n) {
                valid = umask[ubase + e] != 0u;
                p = valid ? upos[ubase + e] : 0;
            }
            qtc_cp16(K + qtc_off(row, ch), kb + (size_t)p * row_stride + ch * 8, valid);
            qtc_cp16(V + qtc_off(row, ch), vbp + (size_t)p * row_stride + ch * 8, valid);
        }
        if (tid < QTC_KT) {
            const int e = kt * QTC_KT + tid;
            Ms[st * QTC_KT + tid] = (e < n) ? umask[ubase + e] : 0u;
        }
        qtc_commit();
    };

    const int nkt = (n + QTC_KT - 1) / QTC_KT;
    if (nkt > 0) load_tile(0, 0);
    for (int kt = 0; kt < nkt; ++kt) {
        const int st = kt & 1;
        if (kt + 1 < nkt) {
            load_tile(kt + 1, st ^ 1);
            qtc_wait<1>();
        } else {
            qtc_wait<0>();
        }
        __syncthreads();
        const bf16 *K = Ks + st * QTC_KT * QTC_D;
        const bf16 *V = Vs + st * QTC_KT * QTC_D;
        const unsigned *M = Ms + st * QTC_KT;

        // ---- S = Q K^T : 16 rows x 32 keys per warp ----
        float sc[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
#pragma unroll
        for (int kk2 = 0; kk2 < 8; ++kk2) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned b0, b1, b2, b3;
                const int row = 8 * j + (lane & 7);
                const int ch = 4 * kk2 + (lane >> 3);
                qtc_ldsm4(b0, b1, b2, b3, K + qtc_off(row, ch));
                qtc_mma(sc[j], qf[2 * kk2], b0, b1);
                qtc_mma(sc[j], qf[2 * kk2 + 1], b2, b3);
            }
        }

        // ---- mask + online softmax (base 2) ----
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const unsigned mk = M[8 * j + 2 * q4 + e];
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
#pragma unroll
            for (int d = 0; d < 32; d += 2) {
                unsigned b0, b1, b2, b3;
                const int mi = lane >> 3;
                const int row = 16 * j2 + (mi & 1) * 8 + (lane & 7);
                const int ch = d + (mi >> 1);
                qtc_ldsm4t(b0, b1, b2, b3, V + qtc_off(row, ch));
                qtc_mma(o[d], pa[j2], b0, b1);
                qtc_mma(o[d + 1], pa[j2], b2, b3);
            }
        }
        __syncthreads();
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float i0 = (l0 > 0.f) ? 1.f / l0 : 0.f;
    const float i1 = (l1 > 0.f) ? 1.f / l1 : 0.f;
    if (va) {
        bf16 *orow = out + ((size_t)(r0 + ta) * Hq + kvh * QTC_NREP + g) * QTC_D + 2 * q4;
#pragma unroll
        for (int d = 0; d < 32; ++d)
            *reinterpret_cast<__nv_bfloat162 *>(orow + 8 * d) =
                __floats2bfloat162_rn(o[d][0] * i0, o[d][1] * i0);
    }
    if (vb) {
        bf16 *orow = out + ((size_t)(r0 + tb) * Hq + kvh * QTC_NREP + g) * QTC_D + 2 * q4;
#pragma unroll
        for (int d = 0; d < 32; ++d)
            *reinterpret_cast<__nv_bfloat162 *>(orow + 8 * d) =
                __floats2bfloat162_rn(o[d][2] * i1, o[d][3] * i1);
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
extern "C" int ty_qsa_attention_tc(const void *q, const int *out_idx, const void *k_cache,
                                   const void *v_cache, const int *slot, const int *pos,
                                   void *out, int T, int S, int max_len, int Hq, int Hkv, int D,
                                   int W, void *stream, int *ran) {
    *ran = 0;
    if (D != QTC_D || Hq != Hkv * QTC_NREP || T <= 0 || T > 65536) return 0;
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
    const size_t asmem = (size_t)2 * 2 * QTC_KT * QTC_D * sizeof(bf16) + 2 * QTC_KT * 4;
    const float scale_log2 = (1.0f / sqrtf((float)D)) * 1.4426950408889634f;
    dim3 grid(maxt, Hkv);
    if (R == 8) {
        static bool a8 = false;
        if (!a8) {
            TY_CHECK(cudaFuncSetAttribute(k_qsa_tc_attn<8>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)asmem));
            a8 = true;
        }
        k_qsa_tc_attn<8><<<grid, 8 * 16, asmem, st>>>(
            (const bf16 *)q, (const bf16 *)k_cache, (const bf16 *)v_cache, slot, tiles, ntiles,
            upos, umask, ucount, (bf16 *)out, Hq, Hkv, max_len, W, scale_log2);
    } else {
        static bool a16 = false;
        if (!a16) {
            TY_CHECK(cudaFuncSetAttribute(k_qsa_tc_attn<16>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)asmem));
            a16 = true;
        }
        k_qsa_tc_attn<16><<<grid, 16 * 16, asmem, st>>>(
            (const bf16 *)q, (const bf16 *)k_cache, (const bf16 *)v_cache, slot, tiles, ntiles,
            upos, umask, ucount, (bf16 *)out, Hq, Hkv, max_len, W, scale_log2);
    }
    TY_CHECK(cudaGetLastError());
    *ran = 1;
    return 0;
}
