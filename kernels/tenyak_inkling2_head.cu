// Inkling-2-Mini MoE router, combine, LM head and logit softcap (sm_121).
// Shared helpers and conventions: tenyak_inkling2.cuh.

#define PDL_GROUP 256
#include "tenyak_api.h"
#include "tenyak_inkling2.cuh"
#include "ty_stream.cuh"
#include "tenyak_skinny_coded_blocks.cuh"
#include "tenyak_skinny_coded_launch.h"

namespace {

__device__ __forceinline__ unsigned long long warp_max64(unsigned long long v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        unsigned long long o = __shfl_xor_sync(0xffffffffu, v, off);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ unsigned long long block_max64(unsigned long long v,
                                                          unsigned long long *sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    v = warp_max64(v);
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        unsigned long long x = (lane < nw) ? sh[lane] : 0ull;
        x = warp_max64(x);
        if (lane == 0) sh[32] = x;
    }
    __syncthreads();
    unsigned long long r = sh[32];
    __syncthreads();
    return r;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ void ty_ldm2(uint32_t (&r)[2], const bf16 *p) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(a));
}

// ============================================================================
// 6. Inkling2 MoE Router & Combine
// ============================================================================

__global__ void k_router_topk(const float *__restrict__ logits, const float *__restrict__ bias,
                              float *__restrict__ weights, int *__restrict__ indices, int E,
                              int top_k, float route_scale) {
    pdl_trigger();
    pdl_wait_launder(logits, bias, weights, indices);

    extern __shared__ unsigned long long smem[];
    unsigned long long *mask = smem;               // ceil(E/64) words
    float *sv = (float *)(mask + ((E + 63) / 64)); // top_k floats
    int *si = (int *)(sv + top_k);                 // top_k ints
    __shared__ float red_f[33];
    __shared__ unsigned long long red_u[33];

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const float *lr = logits + (size_t)t * E;

    for (int i = tid; i < (E + 63) / 64; i += nth) mask[i] = 0ull;
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        unsigned long long best = 0ull;
        for (int e = tid; e < E; e += nth) {
            if (mask[e >> 6] & (1ull << (e & 63))) continue;
            const float s = 1.0f / (1.0f + expf(-lr[e]));
            const float sel_score = (bias != nullptr) ? (s + bias[e]) : s;
            unsigned long long key = ((unsigned long long)float_to_ordered_u32(sel_score) << 32) |
                                     (unsigned long long)(unsigned)(~e);
            if (key > best) best = key;
        }
        best = block_max64(best, red_u);
        if (tid == 0) {
            const int sel = ~(int)(unsigned)(best & 0xffffffffu);
            si[k] = sel;
            sv[k] = 1.0f / (1.0f + expf(-lr[sel]));
            mask[sel >> 6] |= (1ull << (sel & 63));
        }
        __syncthreads();
    }

    float ssum = 0.0f;
    for (int k = tid; k < top_k; k += nth) ssum += sv[k];
    ssum = block_sum(ssum, red_f);

    const float denom = ssum + 1e-20f;
    for (int k = tid; k < top_k; k += nth) {
        weights[(size_t)t * top_k + k] = route_scale * sv[k] / denom;
        indices[(size_t)t * top_k + k] = si[k];
    }
}

__global__ void k_moe_combine(const bf16 *__restrict__ expert_out,
                              const float *__restrict__ router_w, bf16 *__restrict__ out, int T,
                              int top_k, int H) {
    pdl_trigger();
    pdl_wait_launder(expert_out, router_w, out);

    const int t = blockIdx.x;
    if (t >= T) return;

    const float *wr = router_w + (size_t)t * top_k;
    const bf16 *er = expert_out + (size_t)t * top_k * H;
    bf16 *orow = out + (size_t)t * H;

    if ((H & 7) == 0 && ((((uintptr_t)er) | ((uintptr_t)orow)) & 15) == 0) {
        const int vecs = H >> 3;
        for (int vi = threadIdx.x; vi < vecs; vi += blockDim.x) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int k = 0; k < top_k; ++k) {
                const float w = wr[k];
                const uint4 xv = *reinterpret_cast<const uint4 *>(er + (size_t)k * H + (vi << 3));
                const bf16 *xb = reinterpret_cast<const bf16 *>(&xv);
#pragma unroll
                for (int q = 0; q < 8; ++q) acc[q] += w * to_f(xb[q]);
            }
            uint4 ov;
            bf16 *ob = reinterpret_cast<bf16 *>(&ov);
#pragma unroll
            for (int q = 0; q < 8; ++q) ob[q] = to_b(acc[q]);
            *reinterpret_cast<uint4 *>(orow + (vi << 3)) = ov;
        }
    } else {
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k) acc += wr[k] * to_f(er[(size_t)k * H + d]);
            orow[d] = to_b(acc);
        }
    }
}

// ============================================================================
// 7. FP32 LM-Head + Logit Softcap
// ============================================================================

template <int M, int R, int KS, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
k_lm_head_skinny(const bf16 *__restrict__ x, const bf16 *__restrict__ w,
                 float *__restrict__ out, int n, int k, float cap) {
    constexpr int U = 8 / R;
    constexpr int GROUPS = WARPS / KS;
    __shared__ float part[KS > 1 ? WARPS : 1][R * M];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int grp = warp / KS;
    const int ks = warp % KS;
    const int row0 = (blockIdx.x * GROUPS + grp) * R;
    const int chunks = k >> 3;
    const int per = (chunks + KS - 1) / KS;
    const int c0 = ks * per;
    const int c1 = min(chunks, c0 + per);

    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;

    pdl_trigger();
    if (row0 >= n) pdl_wait_launder(x, out);
    if (row0 < n) {
        const uint4 *wr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = min(row0 + r, n - 1);
            wr[r] = reinterpret_cast<const uint4 *>(w + (size_t)row * k);
        }
        uint4 wv0[U][R];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int r = 0; r < R; ++r)
                wv0[u][r] = ld_pre(wr[r] + min(c0 + lane + 32 * u, c1 - 1));
        pdl_wait_launder(x, out);

        const uint4 *xr = reinterpret_cast<const uint4 *>(x);
        auto body = [&](const uint4 (&wv)[U][R], int c) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                if (c + 32 * u < c1) {
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        uint4 xv = __ldg(xr + (size_t)m * chunks + c + 32 * u);
#pragma unroll
                        for (int r = 0; r < R; ++r) acc[r][m] = dot8(acc[r][m], wv[u][r], xv);
                    }
                }
            }
        };
        body(wv0, c0 + lane);
        for (int c = c0 + lane + 32 * U; c < c1; c += 32 * U) {
            uint4 wv[U][R];
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int r = 0; r < R; ++r)
                    if (c + 32 * u < c1) wv[u][r] = ld_stream(wr[r] + c + 32 * u);
            body(wv, c);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = warp_sum(acc[r][m]);

    auto apply_cap = [&](float v) -> float {
        return (cap > 0.0f) ? (cap * tanhf(v / cap)) : v;
    };

    if constexpr (KS == 1) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m)
                if (lane == r * M + m && row0 + r < n)
                    out[(size_t)m * n + row0 + r] = apply_cap(acc[r][m]);
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m)
                if (lane == r * M + m) part[warp][r * M + m] = acc[r][m];
        __syncthreads();
        if (ks == 0 && lane < R * M) {
            int r = lane / M;
            int m = lane % M;
            float v = part[warp][lane];
#pragma unroll
            for (int j = 1; j < KS; ++j) v += part[warp + j][lane];
            if (row0 + r < n) out[(size_t)m * n + row0 + r] = apply_cap(v);
        }
    }
}

template <int M, int R, int KS, int W>
cudaError_t launch_lm_skinny(const bf16 *x, const bf16 *w, float *out, int n, int k, float cap,
                             cudaStream_t s) {
    int rows_per_block = (W / KS) * R;
    int blocks = (n + rows_per_block - 1) / rows_per_block;
    return launch_pdl(k_lm_head_skinny<M, R, KS, W>, dim3(blocks), dim3(W * 32), 0, s, x, w, out,
                      n, k, cap);
}

template <int M>
cudaError_t launch_lm_m(const bf16 *x, const bf16 *w, float *out, int n, int k, float cap,
                        cudaStream_t s) {
    constexpr int RB = M > 8 ? 2 : 4;
    if (n >= 3072) return launch_lm_skinny<M, RB, 1, 4>(x, w, out, n, k, cap, s);
    return launch_lm_skinny<M, 2, 2, 4>(x, w, out, n, k, cap, s);
}

// General MMA GEMM + softcap epilogue for T > 16 when H % 32 == 0 and aligned.
__global__ void __launch_bounds__(128)
k_lm_head_mma(const bf16 *__restrict__ x, const bf16 *__restrict__ w, float *__restrict__ out,
              int T, int V, int H, float cap) {
    pdl_trigger();
    pdl_wait_launder(x, w, out);

    __shared__ __align__(16) bf16 As[16][40];
    __shared__ __align__(16) bf16 Bs[32][40];

    const int n0 = blockIdx.x * 32;
    const int m0 = blockIdx.y * 16;
    if (m0 >= T || n0 >= V) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int a_row = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int a_col = (lane >> 4) * 8;
    const int b_row = 8 * warp + (lane & 7);
    const int b_col = ((lane >> 3) & 1) * 8;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k < H; k += 32) {
        if (tid < 64) {
            int mr = tid >> 2;
            int g = tid & 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (m0 + mr < T) v = *reinterpret_cast<const uint4 *>(x + (size_t)(m0 + mr) * H + k + 8 * g);
            *reinterpret_cast<uint4 *>(&As[mr][8 * g]) = v;
        }
        {
            int nr = tid >> 2;
            int g = tid & 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (n0 + nr < V) v = *reinterpret_cast<const uint4 *>(w + (size_t)(n0 + nr) * H + k + 8 * g);
            *reinterpret_cast<uint4 *>(&Bs[nr][8 * g]) = v;
        }
        __syncthreads();

#pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            uint32_t af[4], bf[2];
            ty_ldm4(af, &As[a_row][16 * ki + a_col]);
            ty_ldm2(bf, &Bs[b_row][16 * ki + b_col]);
            ty_mma_m16n8k16_bf16(acc, af, bf[0], bf[1]);
        }
        __syncthreads();
    }

    const int r0 = m0 + (lane >> 2);
    const int r1 = r0 + 8;
    const int c0 = n0 + 8 * warp + 2 * (lane & 3);
    const int c1 = c0 + 1;
    auto write_val = [&](int r, int c, float v) {
        if (r < T && c < V) out[(size_t)r * V + c] = (cap > 0.0f) ? (cap * tanhf(v / cap)) : v;
    };
    write_val(r0, c0, acc[0]);
    write_val(r0, c1, acc[1]);
    write_val(r1, c0, acc[2]);
    write_val(r1, c1, acc[3]);
}

__global__ void k_lm_head_scalar(const bf16 *__restrict__ x, const bf16 *__restrict__ w,
                                 float *__restrict__ out, int T, int V, int H, float cap) {
    pdl_trigger();
    pdl_wait_launder(x, w, out);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int wpb = blockDim.x >> 5;
    const int col = blockIdx.x * wpb + warp;
    const int row = blockIdx.y;
    if (row >= T || col >= V) return;

    const bf16 *xr = x + (size_t)row * H;
    const bf16 *wr = w + (size_t)col * H;
    float acc = 0.0f;
    for (int i = lane; i < H; i += 32) acc += to_f(xr[i]) * to_f(wr[i]);
    acc = warp_sum(acc);
    if (lane == 0) out[(size_t)row * V + col] = (cap > 0.0f) ? (cap * tanhf(acc / cap)) : acc;
}

__global__ void k_softcap_f32(float *__restrict__ x, size_t n, float cap) {
    pdl_trigger();
    pdl_wait_launder(x);

    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && cap > 0.0f) x[idx] = cap * tanhf(x[idx] / cap);
}

}  // namespace

// ============================================================================
// C ABI Entry Points
// ============================================================================

extern "C" int ty_inkling_router_topk(const float *logits, const float *bias, float *weights,
                                      int *indices, int T, int E, int top_k, float route_scale,
                                      void *stream) {
    if (T <= 0) return 0;
    if (E <= 0 || top_k <= 0 || top_k > E) return -1;
    const int threads = 128;
    const size_t smem = ((size_t)((E + 63) / 64)) * sizeof(unsigned long long) +
                        (size_t)top_k * (sizeof(float) + sizeof(int));
    TY_CHECK(launch_pdl(k_router_topk, dim3(T), dim3(threads), smem, (cudaStream_t)stream, logits,
                        bias, weights, indices, E, top_k, route_scale));
    return 0;
}

extern "C" int ty_inkling_moe_combine(const void *expert_out, const float *router_w, void *out,
                                      int T, int top_k, int H, void *stream) {
    if (T <= 0) return 0;
    if (top_k <= 0 || H <= 0) return -1;
    const int threads = 256;
    TY_CHECK(launch_pdl(k_moe_combine, dim3(T), dim3(threads), 0, (cudaStream_t)stream,
                        (const bf16 *)expert_out, router_w, (bf16 *)out, T, top_k, H));
    return 0;
}

template <int M>
static cudaError_t launch_lm_coded(const void *x, const void *cw, const void *rawtab,
                                   int base, int ks, int nblk, float *out, int n, int k,
                                   float cap, cudaStream_t s) {
    constexpr int R = M > 8 ? 2 : 4;
    constexpr int small = ty_coded::chunks_per_lane(2304);
    if (ty_coded::chunks_per_lane(k) == 4) {
        if (ks == 1) return launch_coded_blocks<M, R, 1, 4, true>(x, cw, rawtab, base, out, n, k, nblk, cap, s);
        return launch_coded_blocks<M, 2, 2, 4, true>(x, cw, rawtab, base, out, n, k, nblk, cap, s);
    }
    if constexpr (M <= ty_skinny::coded_inkling_max_m(1)) {
        if (ks == 1) return launch_coded_blocks<M, R, 1, small, true>(x, cw, rawtab, base, out, n, k, nblk, cap, s);
    }
    if constexpr (M <= ty_skinny::coded_inkling_max_m(2)) {
        if (ks == 2) return launch_coded_blocks<M, 2, 2, small, true>(x, cw, rawtab, base, out, n, k, nblk, cap, s);
    }
    return cudaErrorInvalidValue;
}

extern "C" int ty_inkling_lm_head_f32_coded(const void *x, const void *cw, const void *rawtab,
                                            int base, int ks, int nblk, float *out, int m, int n,
                                            int k, float cap, void *stream) {
    if (m < 1 || m > TY_ROW_INVARIANT_MAX_T || n < 1 || k < 8 || (k & 7) != 0) return 1;
    if (ks != (n >= 3072 ? 1 : 2) || base < 0 || base > 120) return 1;
    if (ty_coded::chunks_per_lane(k) == 3 && m > ty_skinny::coded_inkling_max_m(ks)) {
        if (ks == 1 && k != 2304 && m <= TY_ROW_INVARIANT_MAX_T)
            return ty_nemo_lm_head_f32_coded_extra(x, cw, rawtab, base, ks, nblk, out, m, n, k, cap, stream);
        return 1;
    }
    if ((((uintptr_t)x) | ((uintptr_t)cw) | ((uintptr_t)rawtab)) & 15) return 1;
    int per = ((k >> 3) + ks - 1) / ks;
    int block_chunks = 32 * ty_coded::chunks_per_lane(k);
    if (nblk != (per + block_chunks - 1) / block_chunks) return 1;
    cudaStream_t s = (cudaStream_t)stream;
    cudaError_t err;
    switch (m) {
#define TY_CODED_HEAD_CASE(M) \
    case M: err = launch_lm_coded<M>(x, cw, rawtab, base, ks, nblk, out, n, k, cap, s); break;
        TY_CODED_HEAD_CASE(1) TY_CODED_HEAD_CASE(2) TY_CODED_HEAD_CASE(3) TY_CODED_HEAD_CASE(4)
        TY_CODED_HEAD_CASE(5) TY_CODED_HEAD_CASE(6) TY_CODED_HEAD_CASE(7) TY_CODED_HEAD_CASE(8)
        TY_CODED_HEAD_CASE(9) TY_CODED_HEAD_CASE(10) TY_CODED_HEAD_CASE(11) TY_CODED_HEAD_CASE(12)
        TY_CODED_HEAD_CASE(13) TY_CODED_HEAD_CASE(14) TY_CODED_HEAD_CASE(15)
        default: err = launch_lm_coded<16>(x, cw, rawtab, base, ks, nblk, out, n, k, cap, s); break;
#undef TY_CODED_HEAD_CASE
    }
    return err == cudaSuccess ? 0 : -(int)err;
}

extern "C" int ty_inkling_lm_head_f32_softcap(const void *x, const void *w, float *out, int T,
                                              int V_unpad, int H, float cap, void *stream) {
    if (T <= 0 || V_unpad <= 0) return 0;
    if (H <= 0) return -1;
    cudaStream_t s = (cudaStream_t)stream;
    const bf16 *xb = (const bf16 *)x;
    const bf16 *wb = (const bf16 *)w;
    const bool aligned16 = ((((uintptr_t)x) | ((uintptr_t)w)) & 15) == 0;

    // launch_lm_m has one instantiation per row count below: the window must fit them.
    static_assert(TY_ROW_INVARIANT_MAX_T <= 16, "ty_inkling_lm_head_f32_softcap has cases for T <= 16");
    if (T <= TY_ROW_INVARIANT_MAX_T && (H & 7) == 0 && H >= 8 && aligned16) {
        cudaError_t e;
        switch (T) {
            case 1: e = launch_lm_m<1>(xb, wb, out, V_unpad, H, cap, s); break;
            case 2: e = launch_lm_m<2>(xb, wb, out, V_unpad, H, cap, s); break;
            case 3: e = launch_lm_m<3>(xb, wb, out, V_unpad, H, cap, s); break;
            case 4: e = launch_lm_m<4>(xb, wb, out, V_unpad, H, cap, s); break;
            case 5: e = launch_lm_m<5>(xb, wb, out, V_unpad, H, cap, s); break;
            case 6: e = launch_lm_m<6>(xb, wb, out, V_unpad, H, cap, s); break;
            case 7: e = launch_lm_m<7>(xb, wb, out, V_unpad, H, cap, s); break;
            case 8: e = launch_lm_m<8>(xb, wb, out, V_unpad, H, cap, s); break;
            case 9: e = launch_lm_m<9>(xb, wb, out, V_unpad, H, cap, s); break;
            case 10: e = launch_lm_m<10>(xb, wb, out, V_unpad, H, cap, s); break;
            case 11: e = launch_lm_m<11>(xb, wb, out, V_unpad, H, cap, s); break;
            case 12: e = launch_lm_m<12>(xb, wb, out, V_unpad, H, cap, s); break;
            case 13: e = launch_lm_m<13>(xb, wb, out, V_unpad, H, cap, s); break;
            case 14: e = launch_lm_m<14>(xb, wb, out, V_unpad, H, cap, s); break;
            case 15: e = launch_lm_m<15>(xb, wb, out, V_unpad, H, cap, s); break;
            default: e = launch_lm_m<16>(xb, wb, out, V_unpad, H, cap, s); break;
        }
        TY_CHECK(e);
        return 0;
    }

    if ((H & 31) == 0 && aligned16) {
        dim3 grid((V_unpad + 31) / 32, (T + 15) / 16);
        TY_CHECK(launch_pdl(k_lm_head_mma, grid, dim3(128), 0, s, xb, wb, out, T, V_unpad, H, cap));
        return 0;
    }

    const int threads = 256;
    const int wpb = threads / 32;
    TY_CHECK(launch_pdl(k_lm_head_scalar, dim3((V_unpad + wpb - 1) / wpb, T), dim3(threads), 0, s,
                        xb, wb, out, T, V_unpad, H, cap));
    return 0;
}

extern "C" int ty_inkling_softcap_f32(float *x, size_t n, float cap, void *stream) {
    if (n == 0) return 0;
    const int threads = 256;
    TY_CHECK(launch_pdl(k_softcap_f32, dim3((unsigned int)((n + threads - 1) / threads)),
                        dim3(threads), 0, (cudaStream_t)stream, x, n, cap));
    return 0;
}
