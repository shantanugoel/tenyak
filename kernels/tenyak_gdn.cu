// tenyak Gated DeltaNet (GDN) linear-attention kernels.
//
// Matches HF transformers `Qwen4MoeTextGatedDeltaNet` /
// `torch_chunk_gated_delta_rule` / `torch_recurrent_gated_delta_rule`
// (see refdata/upstream/modeling_qwen4_moe.py) with `use_qk_l2norm_in_kernel=True`.
//
// Conventions (same as kernels/tenyak_ops.cu):
//   * activations and weights are row-major bf16, compute is fp32 and the
//     result is rounded once on store.
//   * there is NO batch dimension: rows are tokens (T).  Several sequences may
//     be packed into one call; `slot[t]` gives the recurrent-state slot of
//     row t.  Rows of one slot must be contiguous (a "segment"); a call may
//     contain any number of contiguous segments, in any order.
//   * every entry point returns 0 on success or a non-zero cudaError_t.
//
// Dims are runtime parameters (nothing is hardcoded):
//   Hk = number of key heads, Hv = number of value heads, Dk/Dv = head dims.
//   Hv == 2*Hk in Qwen4: value head hv reuses key head hv/(Hv/Hk), i.e. the
//   same `repeat_interleave(Hv//Hk, dim=2)` as upstream.
//
// Entry points (all return 0 on success, a cudaError_t on failure, or one of
// the negative codes below):
//   ty_gdn_chunk(...)        chunked prefill path, see below.
//   ty_gdn_recurrent(...)    sequential (decode) path.
//   ty_gdn_norm_gated(...)   the output RMSNormGated.
//   ty_gdn_workspace_bytes(T)  workspace size (bytes) needed by both paths.
//
// Workspace (passed in by the host, device memory):
//   4*(1+3*T) bytes: [nseg][seg_slot[T]][seg_start[T]][seg_count[T]].
//   The packed rows are split into contiguous runs of equal `slot` ("segments");
//   the rows of one segment are one sequence and are processed in row order.
//
// Deviations from upstream (deliberate, all numerically negligible):
//   * beta = sigmoid(b) and g = -exp(A_log)*softplus(a+dt_bias) are computed
//     in fp32 from the raw bf16 projections.  Upstream rounds beta to bf16
//     before the delta rule (b.sigmoid() on a bf16 tensor); fp32 is the more
//     accurate of the two and is what the task specifies.
//   * the pairwise decay uses the branch-free __expf (~2 ulp) instead of the
//     out-of-line expf call; the error is ~1e-7 relative, far below the bf16
//     rounding of the output.
//   * the norm keeps the whole computation in fp32 and rounds once, while
//     upstream rounds the normalised value to bf16 before applying the weight.
//   * the chunk solve uses the algebraic identity
//     v_new = A^-1 (beta*v - decayed_k_beta @ S) instead of materialising
//     k_cumdecay = A^-1 decayed_k_beta (identical result, one matmul less).

#include <cuda_runtime.h>
#define PDL_GROUP 4
#include "tenyak_pdl.cuh"
#include <cuda_bf16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define TY_CHECK(expr)                                                       \
    do {                                                                     \
        cudaError_t _e = (expr);                                             \
        if (_e != cudaSuccess) {                                             \
            fprintf(stderr, "[tenyak] CUDA error %s at %s:%d: %s\n",         \
                    #expr, __FILE__, __LINE__, cudaGetErrorString(_e));      \
            return (int)_e;                                                  \
        }                                                                    \
    } while (0)

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float to_f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 to_b(float v) { return __float2bfloat16(v); }

// sigmoid / softplus exactly as torch does (softplus threshold = 20).
__device__ __forceinline__ float sigmoid_f(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

#define GDN_BLK 256
#define GDN_L2_EPS 1e-6f
#define GDN_DV_BLK 32 // Dv columns per block
#ifndef GDN_INLINE_SEG_T
#define GDN_INLINE_SEG_T 64 // recurrent calls up to this many rows segment in-kernel
#endif
#define GDN_GROUPS (GDN_BLK / GDN_DV_BLK)

// ---------------------------------------------------------------------------
// GEMM helpers.  All of them use a tile-count thread mapping and 4-wide
// register tiles; operands live in shared memory.
//
//   gemm_tn_bf16 : C[m][n] = sum_k A[m][k] * B[n][k]     (both operands k-major)
//   gemm_nn_bf16 : C[m][n] = sum_k A[m][k]*scale[m]*B[k][n]
//   gemm_nn_f32  : C[m][n] += sum_k A[m][k]*B[k][n]
//   gemm_nt_bf16 : C[m][n] += sum_k A[k][m]*scale[k]*B[k][n]
// ---------------------------------------------------------------------------

// C[m][n] = sum_k A[m][k] * B[n][k];  A,B bf16 (row strides la, lb), C fp32.
__device__ __forceinline__ void gemm_tn_bf16(const bf16 *__restrict__ A, int la,
                                             const bf16 *__restrict__ B, int lb,
                                             float *__restrict__ C, int lc, int M, int N,
                                             int K) {
    const int mt = M >> 2, nt = N >> 2;
    for (int tile = threadIdx.x; tile < mt * nt; tile += blockDim.x) {
        const int ti = tile / nt, tj = tile - ti * nt;
        const int m0 = ti << 2, n0 = tj << 2;
        float acc[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;

        for (int k0 = 0; k0 < K; k0 += 4) {
            float a[4][4], b[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint2 raw = *(const uint2 *)(A + (size_t)(m0 + i) * la + k0);
                const bf16 *h = (const bf16 *)&raw;
                a[i][0] = to_f(h[0]); a[i][1] = to_f(h[1]);
                a[i][2] = to_f(h[2]); a[i][3] = to_f(h[3]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint2 raw = *(const uint2 *)(B + (size_t)(n0 + j) * lb + k0);
                const bf16 *h = (const bf16 *)&raw;
                b[j][0] = to_f(h[0]); b[j][1] = to_f(h[1]);
                b[j][2] = to_f(h[2]); b[j][3] = to_f(h[3]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += a[i][0] * b[j][0] + a[i][1] * b[j][1] +
                                 a[i][2] * b[j][2] + a[i][3] * b[j][3];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
            *(float4 *)(C + (size_t)(m0 + i) * lc + n0) =
                make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }
}

// C[m][n] = sum_k A[m][k]*scale[m]*B[k][n]; A bf16 (row stride la), B fp32.
template <int MT>
__device__ __forceinline__ void gemm_nn_bf16(const bf16 *__restrict__ A, int la,
                                             const float *__restrict__ scale,
                                             const float *__restrict__ B, int lb,
                                             float *__restrict__ C, int lc, int M, int N,
                                             int K) {
    const int nt = N >> 2, mt = M / MT;
    for (int tile = threadIdx.x; tile < mt * nt; tile += blockDim.x) {
        const int ti = tile / nt, tj = tile - ti * nt;
        const int m0 = ti * MT, n0 = tj << 2;
        float acc[MT][4];
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;

        for (int k0 = 0; k0 < K; k0 += 4) {
            float a[MT][4], b[4][4];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                uint2 raw = *(const uint2 *)(A + (size_t)(m0 + i) * la + k0);
                const bf16 *h = (const bf16 *)&raw;
                const float sc = scale[m0 + i];
                a[i][0] = to_f(h[0]) * sc; a[i][1] = to_f(h[1]) * sc;
                a[i][2] = to_f(h[2]) * sc; a[i][3] = to_f(h[3]) * sc;
            }
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                float4 v = *(const float4 *)(B + (size_t)(k0 + kk) * lb + n0);
                b[kk][0] = v.x; b[kk][1] = v.y; b[kk][2] = v.z; b[kk][3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += a[i][0] * b[0][j] + a[i][1] * b[1][j] +
                                 a[i][2] * b[2][j] + a[i][3] * b[3][j];
        }
#pragma unroll
        for (int i = 0; i < MT; ++i)
            *(float4 *)(C + (size_t)(m0 + i) * lc + n0) =
                make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }
}

// C[m][n] += sum_k A[m][k]*B[k][n]; A fp32 (row stride la), B fp32.
template <int MT>
__device__ __forceinline__ void gemm_nn_f32acc(const float *__restrict__ A, int la,
                                                const float *__restrict__ B, int lb,
                                                float *__restrict__ C, int lc, int M, int N,
                                                int K) {
    const int nt = N >> 2, mt = M / MT;
    for (int tile = threadIdx.x; tile < mt * nt; tile += blockDim.x) {
        const int ti = tile / nt, tj = tile - ti * nt;
        const int m0 = ti * MT, n0 = tj << 2;
        float acc[MT][4];
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;

        for (int k0 = 0; k0 < K; k0 += 4) {
            float a[MT][4], b[4][4];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                float4 v = *(const float4 *)(A + (size_t)(m0 + i) * la + k0);
                a[i][0] = v.x; a[i][1] = v.y; a[i][2] = v.z; a[i][3] = v.w;
            }
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                float4 v = *(const float4 *)(B + (size_t)(k0 + kk) * lb + n0);
                b[kk][0] = v.x; b[kk][1] = v.y; b[kk][2] = v.z; b[kk][3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += a[i][0] * b[0][j] + a[i][1] * b[1][j] +
                                 a[i][2] * b[2][j] + a[i][3] * b[3][j];
        }
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            float4 cur = *(float4 *)(C + (size_t)(m0 + i) * lc + n0);
            *(float4 *)(C + (size_t)(m0 + i) * lc + n0) =
                make_float4(cur.x + acc[i][0], cur.y + acc[i][1], cur.z + acc[i][2],
                            cur.w + acc[i][3]);
        }
    }
}

// C[m][n] += sum_k A[k][m]*scale[k]*B[k][n]; A bf16 (row stride la), B fp32.
template <int MT>
__device__ __forceinline__ void gemm_nt_bf16(const bf16 *__restrict__ A, int la,
                                             const float *__restrict__ scale,
                                             const float *__restrict__ B, int lb,
                                             float *__restrict__ C, int lc, int M, int N,
                                             int K) {
    const int nt = N >> 2, mt = M / MT;
    for (int tile = threadIdx.x; tile < mt * nt; tile += blockDim.x) {
        const int ti = tile / nt, tj = tile - ti * nt;
        const int m0 = ti * MT, n0 = tj << 2;
        float acc[MT][4];
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;

        for (int k0 = 0; k0 < K; k0 += 4) {
            float a[4][MT], b[4][4];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint2 raw = *(const uint2 *)(A + (size_t)(k0 + kk) * la + m0);
                const bf16 *h = (const bf16 *)&raw;
                const float sc = scale[k0 + kk];
                a[kk][0] = to_f(h[0]) * sc; a[kk][1] = to_f(h[1]) * sc;
                a[kk][2] = to_f(h[2]) * sc; a[kk][3] = to_f(h[3]) * sc;
            }
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                float4 v = *(const float4 *)(B + (size_t)(k0 + kk) * lb + n0);
                b[kk][0] = v.x; b[kk][1] = v.y; b[kk][2] = v.z; b[kk][3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += a[0][i] * b[0][j] + a[1][i] * b[1][j] +
                                 a[2][i] * b[2][j] + a[3][i] * b[3][j];
        }
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            float4 cur = *(float4 *)(C + (size_t)(m0 + i) * lc + n0);
            *(float4 *)(C + (size_t)(m0 + i) * lc + n0) =
                make_float4(cur.x + acc[i][0], cur.y + acc[i][1], cur.z + acc[i][2],
                            cur.w + acc[i][3]);
        }
    }
}

// ---------------------------------------------------------------------------
// segment table: split the packed rows into contiguous runs of equal slot.
// ---------------------------------------------------------------------------
// One block of 1024 threads: a row starts a segment when its slot differs from
// the previous row's; a block-wide prefix count numbers the starts.  The old
// single-thread walk took ~0.27 ms at T=4096 (x30 layers per call).
__global__ void __launch_bounds__(1024) k_gdn_scan_slots(const int *__restrict__ slot, int T,
                                                         int *__restrict__ nseg,
                                                         int *__restrict__ seg_slot,
                                                         int *__restrict__ seg_start,
                                                         int *__restrict__ seg_count) {
    pdl_trigger();
    pdl_wait_launder(slot, nseg, seg_slot, seg_start, seg_count);
    __shared__ int warp_tot[32];
    __shared__ int carry;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid == 0) carry = 0;
    __syncthreads();
    for (int base = 0; base < T; base += 1024) {
        const int r = base + tid;
        const int st = (r < T && (r == 0 || slot[r] != slot[r - 1])) ? 1 : 0;
        // inclusive warp scan
        int x = st;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffff, x, o);
            if (lane >= o) x += y;
        }
        if (lane == 31) warp_tot[warp] = x;
        __syncthreads();
        if (warp == 0) {
            int w = warp_tot[lane];
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffff, w, o);
                if (lane >= o) w += y;
            }
            warp_tot[lane] = w; // inclusive over warps
        }
        __syncthreads();
        const int idx = carry + (warp ? warp_tot[warp - 1] : 0) + x - 1; // this start's index
        if (st) {
            seg_slot[idx] = slot[r];
            seg_start[idx] = r;
        }
        __syncthreads();
        if (tid == 0) carry += warp_tot[31];
        __syncthreads();
    }
    const int n = carry;
    // counts from consecutive starts
    for (int i = tid; i < n; i += 1024)
        seg_count[i] = ((i + 1 < n) ? seg_start[i + 1] : T) - seg_start[i];
    if (tid == 0) *nseg = n;
}

// 16-byte global->shared copy that bypasses registers, so the gather can be in
// flight while the previous chunk's math runs.  A source size of 0 zero-fills
// the destination, which is how an out-of-range row is padded without a
// separate store.  docs/RESEARCH.md records cp.async vectorisation at 2.82x on
// sm_120 for this shape, against 1.37x for tiling alone.
__device__ __forceinline__ void gdn_cp_async16(void *smem_dst, const void *gmem_src,
                                               int src_bytes) {
    unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(d), "l"(gmem_src), "r"(src_bytes));
}
__device__ __forceinline__ void gdn_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void gdn_cp_async_wait() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

// T' = strict_lower((I + L)^-1) for a unit-lower C x C system, L given
// transposed (Lt[j*C + i] = L[i][j], zero for j >= i).  Column c of T is a
// forward substitution of its own; 256/C threads share a column, each holding
// the rows i == p (mod 256/C) in registers, and the solved x_j is broadcast by
// a shuffle inside the column's lane group, so there is no block barrier.
template <int C>
__device__ __forceinline__ void gdn_inverse_cols(const float *__restrict__ Lt,
                                                 float *__restrict__ dst, int tid, int lane) {
    constexpr int P = GDN_BLK / C;  // threads per column (4 or 8)
    constexpr int R = C / P;        // rows per thread
    const int c = tid / P, p = tid % P;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = (P * r + p == c) ? 1.f : 0.f;
#pragma unroll
    for (int j = 0; j < C; ++j) {
        const float xj = __shfl_sync(0xffffffff, acc[j / P], (lane & ~(P - 1)) | (j % P));
#pragma unroll
        for (int r = j / P; r < R; ++r) {
            const int i = P * r + p;
            if (i > j) acc[r] -= Lt[j * C + i] * xj;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int i = P * r + p;
        dst[i * C + c] = (i > c) ? acc[r] : 0.f;
    }
}

// Parallel phase of the chunked gated delta rule.
//
// Both UT matrices the chunk kernel needs are independent of the value-head
// block: `k.k^T` scaled (for P3's forward substitution) and `q.k^T` scaled (for
// P4's intra-chunk attention).  So are the ten per-row scales.  The chunk kernel
// runs ndv=4 value-head blocks per head and recomputed all of it four times.
//
// This computes it once per (chunk, head) into a workspace, which is the split
// upstream's own `chunk_gated_delta_rule` uses: a parallel phase over chunks,
// then the sequential state scan.  docs/ADVICE.md §2.2 has the estimate.
__global__ void __launch_bounds__(GDN_BLK) k_gdn_prepass(
    const bf16 *__restrict__ q_raw, const bf16 *__restrict__ k_raw,
    const bf16 *__restrict__ a_in, const bf16 *__restrict__ b_in,
    const float *__restrict__ A_log, const float *__restrict__ dt_bias,
    const int *__restrict__ nseg_ptr, const int *__restrict__ seg_slot,
    const int *__restrict__ seg_start, const int *__restrict__ seg_count,
    float *__restrict__ aux_out, float *__restrict__ utk_out, float *__restrict__ utq_out,
    int Hk, int Hv, int Dk, int C, int Hpk, int nchunks, int inv) {
    extern __shared__ char smem_raw[];
    // rows padded to DKP = Dk + 8 bf16: a 272-byte stride puts 8 consecutive
    // rows' 16-byte segments in different banks (a 256-byte stride put every
    // row of a tile in the same bank: up to 32-way conflicts in the GEMM)
    const int DKP = Dk + 8;
    float *sAux = (float *)smem_raw;              // 10 * C
    bf16 *sK = (bf16 *)(sAux + 10 * C);           // C * DKP, then sQ: [K;Q] rows
    bf16 *sQ = sK + (size_t)C * DKP;              // C * DKP

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int chunk_id = blockIdx.x;
    const int hv = blockIdx.y;
    const int hk = hv / Hpk;

    // Which segment and which rows this chunk covers.  One block per
    // (chunk, head), so the chunk index walks the segments' row ranges.
    const int nseg = *nseg_ptr;
    int seg = -1, c0 = 0;
    {
        int base = 0;
        for (int i = 0; i < nseg; ++i) {
            const int n = seg_count[i];
            const int nch = (n + C - 1) / C;
            if (chunk_id < base + nch) { seg = i; c0 = (chunk_id - base) * C; break; }
            base += nch;
        }
    }
    if (seg < 0) return;
    const int row0 = seg_start[seg] + c0;
    const int cn = min(C, seg_count[seg] - c0);

    const size_t qk_stride = (size_t)Hk * Dk;
    const bf16 *qp = q_raw + (size_t)row0 * qk_stride + (size_t)hk * Dk;
    const bf16 *kp = k_raw + (size_t)row0 * qk_stride + (size_t)hk * Dk;

    {
        const int nv = Dk >> 3;  // Dk % 8 == 0 (checked by the launcher)
        for (int i = tid; i < C * nv; i += GDN_BLK) {
            const int t = i / nv, c = i - t * nv;
            const int nb = (t < cn) ? 16 : 0;
            gdn_cp_async16(&sQ[(size_t)t * DKP + c * 8], qp + (size_t)t * qk_stride + c * 8, nb);
            gdn_cp_async16(&sK[(size_t)t * DKP + c * 8], kp + (size_t)t * qk_stride + c * 8, nb);
        }
        gdn_cp_async_commit();
        gdn_cp_async_wait();
    }
    __syncthreads();

    // ---- l2 norm scales, 4 lanes per row
    {
        const float negAlog = -expf(A_log[hv]);
        const float dtb = dt_bias[hv];
        const int t0 = tid >> 2, step = GDN_BLK >> 2;
        const int nit = (C + step - 1) / step;
        for (int it = 0; it < nit; ++it) {
            const int t = t0 + it * step;
            float sq = 0.f, sk = 0.f;
            if (t < C) {
                for (int dk = (tid & 3); dk < Dk; dk += 4) {
                    const float vq = to_f(sQ[(size_t)t * DKP + dk]);
                    const float vk = to_f(sK[(size_t)t * DKP + dk]);
                    sq += vq * vq;
                    sk += vk * vk;
                }
            }
            sq += __shfl_xor_sync(0xffffffff, sq, 1);
            sq += __shfl_xor_sync(0xffffffff, sq, 2);
            sk += __shfl_xor_sync(0xffffffff, sk, 1);
            sk += __shfl_xor_sync(0xffffffff, sk, 2);
            if ((tid & 3) == 0 && t < C) {
                const bool ok = (t < cn);
                const float bv = ok ? to_f(b_in[((size_t)row0 + t) * Hv + hv]) : 0.f;
                const float av = ok ? to_f(a_in[((size_t)row0 + t) * Hv + hv]) : 0.f;
                sAux[0 * C + t] = rsqrtf(sq + GDN_L2_EPS) * rsqrtf((float)Dk);
                sAux[1 * C + t] = rsqrtf(sk + GDN_L2_EPS);
                sAux[2 * C + t] = ok ? sigmoid_f(bv) : 0.f;
                sAux[3 * C + t] = ok ? negAlog * softplus_f(av + dtb) : 0.f;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.f;
        for (int t = 0; t < C; ++t) { acc += sAux[3 * C + t]; sAux[4 * C + t] = acc; }
        sAux[6 * C + 0] = expf(acc);
    }
    __syncthreads();
    for (int t = tid; t < C; t += GDN_BLK) {
        const float ec = expf(sAux[4 * C + t]);
        sAux[5 * C + t] = ec;
        sAux[7 * C + t] = sAux[0 * C + t] * ec;
        sAux[8 * C + t] = sAux[2 * C + t] * sAux[1 * C + t] * ec;
        const float cum_last = sAux[4 * C + (C - 1)];
        sAux[9 * C + t] = sAux[1 * C + t] * expf(cum_last - sAux[4 * C + t]);
    }
    __syncthreads();

    // ---- the two scaled UT matrices.
    //
    // Built with the same tiled GEMM the chunk kernel used, not a naive loop:
    // the naive version was the first thing tried and it made the stage 43%
    // slower, because a plain per-element dot over shared memory loses badly to
    // the tiled path.
    // One pass for both: [K;Q] (2C rows, contiguous) times K^T into
    // G[2C][C]; rows < C are k.k^T, rows >= C are q.k^T.  2x4 register tiles
    // (C*C/4 of them, 256 at C=32), each dot product summed over k in steps
    // of 4 exactly as gemm_tn_bf16 does, so the values are unchanged.
    float *sG = (float *)(sQ + (size_t)C * DKP);  // [2C][C]
    float *sUTk = sG;                             // k.k^T rows
    {
        const int nt = C >> 2;
        for (int tile = tid; tile < C * nt; tile += GDN_BLK) {
            const int m0 = (tile / nt) * 2, n0 = (tile % nt) * 4;
            float acc[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
            for (int k0 = 0; k0 < Dk; k0 += 8) {
                float a[2][8], b[4][8];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    uint4 raw = *(const uint4 *)(sK + (size_t)(m0 + i) * DKP + k0);
                    const bf16 *h = (const bf16 *)&raw;
#pragma unroll
                    for (int x = 0; x < 8; ++x) a[i][x] = to_f(h[x]);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint4 raw = *(const uint4 *)(sK + (size_t)(n0 + j) * DKP + k0);
                    const bf16 *h = (const bf16 *)&raw;
#pragma unroll
                    for (int x = 0; x < 8; ++x) b[j][x] = to_f(h[x]);
                }
#pragma unroll
                for (int hh = 0; hh < 8; hh += 4)
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] += a[i][hh] * b[j][hh] + a[i][hh + 1] * b[j][hh + 1] +
                                         a[i][hh + 2] * b[j][hh + 2] + a[i][hh + 3] * b[j][hh + 3];
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
                *(float4 *)(sG + (size_t)(m0 + i) * C + n0) =
                    make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        }
    }
    __syncthreads();
    for (int idx = tid; idx < C * C; idx += GDN_BLK) {
        const int t = idx / C, sq = idx - t * C;
        const float pd = (sq <= t) ? __expf(sAux[4 * C + t] - sAux[4 * C + sq]) : 0.f;
        utq_out[((size_t)chunk_id * Hv + hv) * C * C + idx] =
            sG[C * C + idx] * (sAux[0 * C + t] * sAux[1 * C + sq] * pd);
    }
    __syncthreads();
    float *utk_dst = utk_out + ((size_t)chunk_id * Hv + hv) * C * C;
    if (!inv) {
        for (int idx = tid; idx < C * C; idx += GDN_BLK) {
            const int t = idx / C, sq = idx - t * C;
            const float pd = (sq <= t) ? __expf(sAux[4 * C + t] - sAux[4 * C + sq]) : 0.f;
            const float ks = sAux[1 * C + t] * sAux[1 * C + sq];
            utk_dst[idx] = sUTk[idx] * (sAux[2 * C + t] * ks * pd);
        }
    } else {
        // T' = strict_lower((I + L)^-1) with L the strictly lower scaled k.k^T,
        // which is what upstream's row loop builds before `attn + eye`; the
        // chunk kernel then applies it as a GEMM (v_new = T @ rhs) instead of a
        // 64-step forward substitution inside the sequential chunk walk.
        // L is stored transposed (column j contiguous) in the dead sQ region so
        // the row-readers of a column hit different banks.  C is 32 or 64.
        float *Lt = (float *)sQ;
        for (int idx = tid; idx < C * C; idx += GDN_BLK) {
            const int t = idx / C, sq = idx - t * C;
            float v = 0.f;
            if (sq < t) {
                const float pd = __expf(sAux[4 * C + t] - sAux[4 * C + sq]);
                v = sUTk[idx] * (sAux[2 * C + t] * (sAux[1 * C + t] * sAux[1 * C + sq]) * pd);
            }
            Lt[sq * C + t] = v;
        }
        __syncthreads();
        if (C == 64) gdn_inverse_cols<64>(Lt, utk_dst, tid, lane);
        else if (C == 32) gdn_inverse_cols<32>(Lt, utk_dst, tid, lane);
        else gdn_inverse_cols<16>(Lt, utk_dst, tid, lane);
    }
    // ---- the scales, for the chunk kernel
    float *dst = aux_out + ((size_t)chunk_id * Hv + hv) * 10 * C;
    for (int i = tid; i < 10 * C; i += GDN_BLK) dst[i] = sAux[i];
    __syncthreads();
}

// ---------------------------------------------------------------------------
// chunked path
// ---------------------------------------------------------------------------
// One block owns (segment, value head, Dv block) and walks the chunks of the
// segment, carrying the fp32 recurrent state in shared memory.
//
// Shared layout (dynamic):
//   sK    bf16  [C][DKP]      raw key rows (padded)
//   sQ    bf16  [C][DKP]      raw query rows (padded)
//   sUT   fp32  [C][C]        UT matrix, later reused for the intra-chunk matrix
//   sST   fp32  [Dk][DV_BLK]  recurrent state tile
//   sVN   fp32  [C][DV_BLK]   rhs of the UT solve, later v_new
//   sOut  fp32  [C][DV_BLK]   chunk output
//   sV    bf16  [C][DV_BLK]   raw value rows
//   sAux  fp32  [10][C]       per row scalars
template <int DV_BLK>
__global__ void __launch_bounds__(GDN_BLK) k_gdn_chunk(
    const bf16 *__restrict__ q_raw, const bf16 *__restrict__ k_raw,
    const bf16 *__restrict__ v_raw, const bf16 *__restrict__ a_in,
    const bf16 *__restrict__ b_in, const float *__restrict__ A_log,
    const float *__restrict__ dt_bias, const int *__restrict__ nseg_ptr,
    const int *__restrict__ seg_slot, const int *__restrict__ seg_start,
    const int *__restrict__ seg_count, float *__restrict__ state, bf16 *__restrict__ out,
    int Hk, int Hv, int Dk, int Dv, int C, int ndv, int Hpk, int DKP,
    const float *__restrict__ aux_in, const float *__restrict__ utk_in,
    const float *__restrict__ utq_in, int inv, int cap) {
    extern __shared__ char smem_raw[];

    bf16 *sK = (bf16 *)smem_raw;
    bf16 *sQ = sK + (size_t)C * DKP;
    float *sUT = (float *)(sQ + (size_t)C * DKP);
    float *sST = sUT + (size_t)C * C;
    float *sVN = sST + (size_t)Dk * DV_BLK;
    float *sOut = sVN + (size_t)C * DV_BLK;
    bf16 *sV = (bf16 *)(sOut + (size_t)C * DV_BLK);
    float *sAux = (float *)(sV + (size_t)C * DV_BLK);
    // [GDN_GROUPS][DV_BLK] partials of the forward substitution.  sOut is idle
    // during P3, so it doubles as this area when it is big enough: the extra
    // 1 KiB was what kept a second block off each SM (2 x 51.4 KiB > 100 KiB).
    float *sPart = (C >= GDN_GROUPS) ? sOut : sAux + (size_t)10 * C;

    const int tid = threadIdx.x;
    const int num_segments = *nseg_ptr;
    const int nwork = Hv * ndv;

    for (int wi = blockIdx.x; wi < num_segments * nwork; wi += gridDim.x) {
        const int seg = wi / nwork;
        const int rem = wi - seg * nwork;
        const int hv = rem / ndv;
        const int dvb = rem - hv * ndv;
        const int hk = hv / Hpk;
        const int row0 = seg_start[seg];
        const int nrows = seg_count[seg];
        const int slotid = seg_slot[seg];
        const int dv0 = dvb * DV_BLK;
        // This block walks every chunk of its segment, so its chunk index within
        // the whole batch advances with c0 and must match what k_gdn_prepass
        // wrote.
        int chunk_base = 0;
        for (int i = 0; i < seg; ++i) chunk_base += (seg_count[i] + C - 1) / C;

        // ---- load the incoming state tile
        {
            const float *src = state + ((size_t)slotid * Hv + hv) * Dk * Dv + dv0;
            for (int idx = tid; idx < Dk * DV_BLK; idx += GDN_BLK) {
                const int dk = idx / DV_BLK, e = idx - dk * DV_BLK;
                sST[idx] = (dv0 + e < Dv) ? src[(size_t)dk * Dv + e] : 0.f;
            }
        }
        __syncthreads();

        const float negAlog = -expf(A_log[hv]);
        const float dtb = dt_bias[hv];
        const size_t qk_stride = (size_t)Hk * Dk;
        const size_t v_stride = (size_t)Hv * Dv;

        for (int c0 = 0; c0 < nrows; c0 += C) {
            const int cn = (nrows - c0 < C) ? (nrows - c0) : C;

            // ---------------- P0: gather q,k,v and per-row scalars
            {
                const bf16 *qp = q_raw + (size_t)(row0 + c0) * qk_stride + (size_t)hk * Dk;
                const bf16 *kp = k_raw + (size_t)(row0 + c0) * qk_stride + (size_t)hk * Dk;
                const bf16 *vp = v_raw + (size_t)(row0 + c0) * v_stride + (size_t)hv * Dv + dv0;
                // Vectorised gather: 8 bf16 (16 B) per thread instead of one.
                // The scalar form issued C*Dk = 8192 two-byte loads per array
                // over 256 threads, which is 32 dependent iterations of a
                // 2-byte transaction.  `cp.async` was measured at 2.82x on
                // sm_120 for this shape; plain 16-byte vectorisation gets most
                // of that without the pipeline plumbing.
                if ((Dk & 7) == 0) {
                    const int nv = Dk >> 3;
                    for (int i = tid; i < C * nv; i += GDN_BLK) {
                        const int t = i / nv, c = i - t * nv;
                        const bool ok = (t < cn);
                        gdn_cp_async16(&sQ[(size_t)t * DKP + (size_t)c * 8],
                                       qp + (size_t)t * qk_stride + (size_t)c * 8,
                                       ok ? 16 : 0);
                        gdn_cp_async16(&sK[(size_t)t * DKP + (size_t)c * 8],
                                       kp + (size_t)t * qk_stride + (size_t)c * 8,
                                       ok ? 16 : 0);
                    }
                    gdn_cp_async_commit();
                } else {
                    for (int i = tid; i < C * Dk; i += GDN_BLK) {
                        const int t = i / Dk, dk = i - t * Dk;
                        const bool ok = (t < cn);
                        sQ[(size_t)t * DKP + dk] = ok ? qp[(size_t)t * qk_stride + dk] : to_b(0.f);
                        sK[(size_t)t * DKP + dk] = ok ? kp[(size_t)t * qk_stride + dk] : to_b(0.f);
                    }
                }
                if ((DV_BLK & 7) == 0) {
                    const int nv = DV_BLK >> 3;
                    for (int i = tid; i < C * nv; i += GDN_BLK) {
                        const int t = i / nv, c = i - t * nv;
                        const bool ok = (t < cn) && (dv0 + c * 8 + 7 < Dv);
                        gdn_cp_async16(&sV[(size_t)t * DV_BLK + (size_t)c * 8],
                                       vp + (size_t)t * v_stride + (size_t)c * 8,
                                       ok ? 16 : 0);
                    }
                } else {
                    for (int i = tid; i < C * DV_BLK; i += GDN_BLK) {
                        const int t = i / DV_BLK, e = i - t * DV_BLK;
                        const bool ok = (t < cn) && (dv0 + e < Dv);
                        sV[(size_t)t * DV_BLK + e] = ok ? vp[(size_t)t * v_stride + e] : to_b(0.f);
                    }
                }
                const bf16 *ap = a_in + (size_t)(row0 + c0) * Hv + hv;
                const bf16 *bp = b_in + (size_t)(row0 + c0) * Hv + hv;
                for (int t = tid; t < C; t += GDN_BLK) {
                    const bool ok = (t < cn);
                    const float bv = ok ? to_f(bp[(size_t)t * Hv]) : 0.f;
                    const float av = ok ? to_f(ap[(size_t)t * Hv]) : 0.f;
                    sAux[2 * C + t] = ok ? sigmoid_f(bv) : 0.f;
                    sAux[3 * C + t] = ok ? negAlog * softplus_f(av + dtb) : 0.f;
                }
            }
            gdn_cp_async_wait();
            __syncthreads();

            // The ten per-row scales and both UT matrices are independent of the
            // value-head block, so k_gdn_prepass computed them once per
            // (chunk, head) rather than ndv=4 times here.
            // the launcher sized the pre-pass area for `cap` chunks
            const size_t ch = (size_t)min(chunk_base + c0 / C, cap - 1) * Hv + hv;
            {
                const float *src = aux_in + ch * 10 * C;
                for (int i = tid; i < 10 * C; i += GDN_BLK) sAux[i] = src[i];
            }
            // ---------------- P1: UT matrix for the forward substitution
            {
                const float *src = utk_in + ch * C * C;
                for (int idx = tid; idx < C * C; idx += GDN_BLK) sUT[idx] = src[idx];
            }
            __syncthreads();

            // ---------------- P2: rhs = beta*v - (decayed_k_beta @ S_old)
            gemm_nn_bf16<2>(sK, DKP, sAux + 8 * C, sST, DV_BLK, sVN, DV_BLK, C, DV_BLK, Dk);
            __syncthreads();
            for (int idx = tid; idx < C * DV_BLK; idx += GDN_BLK) {
                const int t = idx / DV_BLK, e = idx - t * DV_BLK;
                const float r = sAux[2 * C + t] * to_f(sV[(size_t)t * DV_BLK + e]) - sVN[idx];
                sVN[idx] = r;
                if (inv) sOut[idx] = r;
            }
            __syncthreads();
            // With `inv`, v_new = (I + T') @ rhs lands in sOut and the two
            // buffers swap roles for the rest of the chunk.
            float *vn = inv ? sOut : sVN;
            float *ob = inv ? sVN : sOut;
            if (inv) {
                gemm_nn_f32acc<2>(sUT, C, sVN, DV_BLK, sOut, DV_BLK, C, DV_BLK, C);
                __syncthreads();
            } else

            // ---------------- P3: forward substitution (I + strict_lower(ut)) X = rhs
            // The rows are strictly sequential, but the inner sum over j is split
            // over GDN_BLK/DV_BLK groups so that the dependency chain per row is
            // 8x shorter; the group partials are combined through shared memory.
            // (the `else` of the `inv` branch above)
            {
                const int e = tid & (DV_BLK - 1);
                const int g = tid / DV_BLK;
                for (int t = 0; t < C; ++t) {
                    const float *utrow = sUT + (size_t)t * C;
                    const int a = (t * g) / GDN_GROUPS;
                    const int b = (t * (g + 1)) / GDN_GROUPS;
                    float acc = 0.f;
                    for (int j = a; j < b; ++j) acc -= utrow[j] * sVN[(size_t)j * DV_BLK + e];
                    sPart[g * DV_BLK + e] = acc;
                    __syncthreads();
                    float tot = 0.f;
                    for (int gg = 0; gg < GDN_GROUPS; ++gg) tot += sPart[gg * DV_BLK + e];
                    if (g == 0) sVN[(size_t)t * DV_BLK + e] += tot;
                    __syncthreads();
                }
            }

            // ---------------- P4: out = q_mod @ S_old + intra @ v_new
            // sUT is dead now -> reload it with the intra-chunk attention matrix
            // the pre-pass computed, rather than rebuilding it here.
            {
                const float *src = utq_in + ch * C * C;
                for (int idx = tid; idx < C * C; idx += GDN_BLK) sUT[idx] = src[idx];
            }
            __syncthreads();
            gemm_nn_bf16<2>(sQ, DKP, sAux + 7 * C, sST, DV_BLK, ob, DV_BLK, C, DV_BLK, Dk);
            __syncthreads();
            gemm_nn_f32acc<2>(sUT, C, vn, DV_BLK, ob, DV_BLK, C, DV_BLK, C);
            __syncthreads();

            // store the chunk output
            for (int idx = tid; idx < C * DV_BLK; idx += GDN_BLK) {
                const int t = idx / DV_BLK, e = idx - t * DV_BLK;
                if (t < cn && dv0 + e < Dv)
                    out[(size_t)(row0 + c0 + t) * v_stride + (size_t)hv * Dv + dv0 + e] =
                        to_b(ob[idx]);
            }
            __syncthreads();

            // ---------------- P5: state = state*chunk_decay + k_mod^T @ v_new
            {
                const float cd = sAux[6 * C + 0];
                for (int idx = tid; idx < Dk * DV_BLK; idx += GDN_BLK) sST[idx] *= cd;
            }
            __syncthreads();
            gemm_nt_bf16<4>(sK, DKP, sAux + 9 * C, vn, DV_BLK, sST, DV_BLK, Dk, DV_BLK, C);
            __syncthreads();
        }

        // ---- store the final state tile
        {
            float *dst = state + ((size_t)slotid * Hv + hv) * Dk * Dv + dv0;
            for (int idx = tid; idx < Dk * DV_BLK; idx += GDN_BLK) {
                const int dk = idx / DV_BLK, e = idx - dk * DV_BLK;
                if (dv0 + e < Dv) dst[(size_t)dk * Dv + e] = sST[idx];
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// chunked path, pipelined form (the default whenever the pre-pass inverse is on)
// ---------------------------------------------------------------------------
// Same arithmetic as k_gdn_chunk with `inv`, element for element: every output
// and state value is built from the same products summed in the same order, so
// the two kernels agree bitwise.  What changes is the schedule:
//
//   * K'.S (the rhs) and Q'.S (the inter-chunk output) read the same S_old, so
//     they are one pass over 2C rows: 2x4 register tiles of [K';Q'] fill all 256
//     threads at C=32, where each half alone left 128 threads idle.
//   * Q'.S stays in the registers of the thread that made it; that thread adds
//     the intra-chunk term T_q.v_new and stores the bf16 output itself, so the
//     output never goes through shared memory.
//   * the state decay is the epilogue of the state update (cd*S + K''^T v_new,
//     the same two roundings as scaling first), not a pass and a barrier.
//   * the triangular C x C operands stop at the diagonal; the skipped products
//     are exact zeros.
//   * buffers are refilled as soon as their last reader is past a barrier:
//     next q, v and the scales after the rhs pass, next T_k after the solve, so
//     only k (needed by the state update) is loaded on the critical path.
//
// Shared layout (dynamic), C x DV_BLK = 32 x 32:
//   sK  bf16 [C][DKP] | sQ bf16 [C][DKP] | sUT fp32 [C][C] (T_k)
//   sST fp32 [Dk][DV_BLK] | sR fp32 [C][DV_BLK] (rhs) | sVN fp32 [C][DV_BLK]
//   sV bf16 [C][DV_BLK] | sAx fp32 [2][5][C] (scales 2,6,7,8,9, double buffered)
// 49,408 bytes at C=32, so two blocks share an SM.
#define GDN2_NAUX 5
__device__ __forceinline__ int gdn2_aux_row(int r) {  // compact row -> prepass row
    return r == 0 ? 2 : 5 + r;                          // 2, 6, 7, 8, 9
}

template <int C, int DV_BLK>
__global__ void __launch_bounds__(GDN_BLK) k_gdn_chunk2(
    const bf16 *__restrict__ q_raw, const bf16 *__restrict__ k_raw,
    const bf16 *__restrict__ v_raw, const float *__restrict__ A_log,
    const int *__restrict__ nseg_ptr, const int *__restrict__ seg_slot,
    const int *__restrict__ seg_start, const int *__restrict__ seg_count,
    float *__restrict__ state, bf16 *__restrict__ out, int Hk, int Hv, int Dk, int Dv,
    int ndv, int Hpk, int DKP, const float *__restrict__ aux_in,
    const float *__restrict__ utk_in, const float *__restrict__ utq_in, int cap) {
    extern __shared__ char smem_raw[];
    static_assert(DV_BLK == 32, "tile mapping assumes 8 column quads");
    static_assert(C % 4 == 0 && C <= 64, "chunk");
    constexpr int NQ = DV_BLK / 4;            // column quads
    constexpr int NKT = (C / 2) * NQ;         // 2x4 tiles per C x DV_BLK half
    static_assert(2 * NKT <= 2 * GDN_BLK, "at most two tiles per thread");

    bf16 *sK = (bf16 *)smem_raw;
    bf16 *sQ = sK + (size_t)C * DKP;
    float *sUT = (float *)(sQ + (size_t)C * DKP);
    float *sST = sUT + C * C;
    float *sR = sST + (size_t)Dk * DV_BLK;
    float *sVN = sR + C * DV_BLK;
    bf16 *sV = (bf16 *)(sVN + C * DV_BLK);
    float *sAx = (float *)(sV + C * DV_BLK);  // [2][GDN2_NAUX][C]

    const int tid = threadIdx.x;
    const int num_segments = *nseg_ptr;
    const int nwork = Hv * ndv;
    const size_t qk_stride = (size_t)Hk * Dk;
    const size_t v_stride = (size_t)Hv * Dv;
    const int nvk = Dk >> 3;

    for (int wi = blockIdx.x; wi < num_segments * nwork; wi += gridDim.x) {
        const int seg = wi / nwork;
        const int rem = wi - seg * nwork;
        const int hv = rem / ndv;
        const int dvb = rem - hv * ndv;
        const int hk = hv / Hpk;
        const int row0 = seg_start[seg];
        const int nrows = seg_count[seg];
        const int slotid = seg_slot[seg];
        const int dv0 = dvb * DV_BLK;
        int chunk_base = 0;
        for (int i = 0; i < seg; ++i) chunk_base += (seg_count[i] + C - 1) / C;
        auto chunk_of = [&](int c0) -> size_t {
            return (size_t)min(chunk_base + c0 / C, cap - 1) * Hv + hv;
        };
        // async loads of one chunk's operands (rows past the segment zero-fill)
        auto load_qv_aux = [&](int c0, float *ax) {
            const int cn = min(nrows - c0, C);
            const bf16 *qp = q_raw + (size_t)(row0 + c0) * qk_stride + (size_t)hk * Dk;
            for (int i = tid; i < C * nvk; i += GDN_BLK) {
                const int t = i / nvk, c = i - t * nvk;
                gdn_cp_async16(&sQ[(size_t)t * DKP + c * 8], qp + (size_t)t * qk_stride + c * 8,
                               t < cn ? 16 : 0);
            }
            const bf16 *vp = v_raw + (size_t)(row0 + c0) * v_stride + (size_t)hv * Dv + dv0;
            for (int i = tid; i < C * (DV_BLK / 8); i += GDN_BLK) {
                const int t = i / (DV_BLK / 8), c = i - t * (DV_BLK / 8);
                gdn_cp_async16(&sV[t * DV_BLK + c * 8], vp + (size_t)t * v_stride + c * 8,
                               t < cn ? 16 : 0);
            }
            const float *ap = aux_in + chunk_of(c0) * 10 * C;
            for (int i = tid; i < GDN2_NAUX * (C / 4); i += GDN_BLK) {
                const int r = i / (C / 4), c = i - r * (C / 4);
                gdn_cp_async16(&ax[r * C + c * 4], ap + gdn2_aux_row(r) * C + c * 4, 16);
            }
        };
        auto load_k = [&](int c0) {
            const int cn = min(nrows - c0, C);
            const bf16 *kp = k_raw + (size_t)(row0 + c0) * qk_stride + (size_t)hk * Dk;
            for (int i = tid; i < C * nvk; i += GDN_BLK) {
                const int t = i / nvk, c = i - t * nvk;
                gdn_cp_async16(&sK[(size_t)t * DKP + c * 8], kp + (size_t)t * qk_stride + c * 8,
                               t < cn ? 16 : 0);
            }
        };
        auto load_utk = [&](int c0) {
            const float *src = utk_in + chunk_of(c0) * C * C;
            for (int i = tid; i < C * C / 4; i += GDN_BLK)
                gdn_cp_async16(&sUT[i * 4], src + i * 4, 16);
        };

        // ---- incoming state tile and the first chunk's operands
        {
            const float *src = state + ((size_t)slotid * Hv + hv) * Dk * Dv + dv0;
            for (int idx = tid; idx < Dk * DV_BLK; idx += GDN_BLK) {
                const int dk = idx / DV_BLK, e = idx - dk * DV_BLK;
                sST[idx] = src[(size_t)dk * Dv + e];
            }
        }
        load_qv_aux(0, sAx);
        load_utk(0);
        gdn_cp_async_commit();

        // this thread's Q'.S tile, if it has one (tiles >= NKT are the Q rows)
        int my_qt = -1;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int tile = tid + s * GDN_BLK;
            if (tile >= NKT && tile < 2 * NKT) my_qt = tile - NKT;
        }

        int buf = 0;
        for (int c0 = 0; c0 < nrows; c0 += C, buf ^= 1) {
            const int cn = min(nrows - c0, C);
            const bool more = c0 + C < nrows;
            float *ax = sAx + buf * GDN2_NAUX * C;
            const float *beta = ax, *cdp = ax + C, *qsc = ax + 2 * C, *ksc = ax + 3 * C,
                        *ssc = ax + 4 * C;
            load_k(c0);
            gdn_cp_async_commit();
            // warm L1 with this thread's rows of T_q (read in phase D)
            const size_t ch = chunk_of(c0);
            const float *utq = utq_in + ch * C * C;
            if (my_qt >= 0) {
                const int m0 = (my_qt / NQ) * 2;
                asm volatile("prefetch.global.L1 [%0];" ::"l"(utq + m0 * C));
                asm volatile("prefetch.global.L1 [%0];" ::"l"(utq + (m0 + 1) * C));
            }
            gdn_cp_async_wait();
            __syncthreads();

            // ---------------- B: [K'; Q'] @ S_old, 2x4 tiles over 2C rows
            float qacc[2][4];
            int qm0 = -1, qn0 = 0;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int tile = tid + s * GDN_BLK;
                if (tile >= 2 * NKT) break;
                const bool isq = tile >= NKT;
                const int tt = isq ? tile - NKT : tile;
                const int m0 = (tt / NQ) * 2, n0 = (tt % NQ) * 4;
                const bf16 *A = isq ? sQ : sK;
                const float *sc = isq ? qsc : ksc;
                float acc[2][4];
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
#pragma unroll 4
                for (int k0 = 0; k0 < Dk; k0 += 4) {
                    float a[2][4], b[4][4];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        uint2 raw = *(const uint2 *)(A + (size_t)(m0 + i) * DKP + k0);
                        const bf16 *h = (const bf16 *)&raw;
                        const float scv = sc[m0 + i];
                        a[i][0] = to_f(h[0]) * scv; a[i][1] = to_f(h[1]) * scv;
                        a[i][2] = to_f(h[2]) * scv; a[i][3] = to_f(h[3]) * scv;
                    }
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        float4 v = *(const float4 *)(sST + (size_t)(k0 + kk) * DV_BLK + n0);
                        b[kk][0] = v.x; b[kk][1] = v.y; b[kk][2] = v.z; b[kk][3] = v.w;
                    }
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] += a[i][0] * b[0][j] + a[i][1] * b[1][j] +
                                         a[i][2] * b[2][j] + a[i][3] * b[3][j];
                }
                if (isq) {
                    qm0 = m0; qn0 = n0;
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j) qacc[i][j] = acc[i][j];
                } else {
                    // rhs = beta*v - K'.S ; v_new starts as rhs (+= T_k.rhs below)
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int t = m0 + i;
                        const float bt = beta[t];
                        uint2 raw = *(const uint2 *)(sV + t * DV_BLK + n0);
                        const bf16 *h = (const bf16 *)&raw;
                        float r[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) r[j] = bt * to_f(h[j]) - acc[i][j];
                        const float4 rv = make_float4(r[0], r[1], r[2], r[3]);
                        *(float4 *)(sR + t * DV_BLK + n0) = rv;
                        *(float4 *)(sVN + t * DV_BLK + n0) = rv;
                    }
                }
            }
            __syncthreads();
            // sQ, sV and the other scale buffer are free: start the next chunk's
            if (more) load_qv_aux(c0 + C, sAx + (buf ^ 1) * GDN2_NAUX * C);
            gdn_cp_async_commit();

            // ---------------- C: v_new = rhs + T_k @ rhs (T_k strictly lower)
            for (int tile = tid; tile < NKT; tile += GDN_BLK) {
                const int m0 = (tile / NQ) * 2, n0 = (tile % NQ) * 4;
                const int kend = (m0 + 1 + 3) & ~3;  // row m0+1 needs s <= m0
                float acc[2][4];
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
                for (int k0 = 0; k0 < kend; k0 += 4) {
                    float a[2][4], b[4][4];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        float4 v = *(const float4 *)(sUT + (m0 + i) * C + k0);
                        a[i][0] = v.x; a[i][1] = v.y; a[i][2] = v.z; a[i][3] = v.w;
                    }
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        float4 v = *(const float4 *)(sR + (k0 + kk) * DV_BLK + n0);
                        b[kk][0] = v.x; b[kk][1] = v.y; b[kk][2] = v.z; b[kk][3] = v.w;
                    }
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] += a[i][0] * b[0][j] + a[i][1] * b[1][j] +
                                         a[i][2] * b[2][j] + a[i][3] * b[3][j];
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float4 *p = (float4 *)(sVN + (m0 + i) * DV_BLK + n0);
                    const float4 cur = *p;
                    *p = make_float4(cur.x + acc[i][0], cur.y + acc[i][1], cur.z + acc[i][2],
                                     cur.w + acc[i][3]);
                }
            }
            __syncthreads();
            if (more) load_utk(c0 + C);
            gdn_cp_async_commit();

            // ---------------- D1: out = Q'.S_old + T_q @ v_new (T_q lower), by
            // the thread holding that Q'.S tile
            if (qm0 >= 0) {
                const int m0 = qm0, n0 = qn0;
                const int kend = (m0 + 2 + 3) & ~3;  // row m0+1 needs s <= m0+1
                float acc[2][4];
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
                for (int k0 = 0; k0 < kend; k0 += 4) {
                    float a[2][4], b[4][4];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        float4 v = __ldg((const float4 *)(utq + (m0 + i) * C + k0));
                        a[i][0] = v.x; a[i][1] = v.y; a[i][2] = v.z; a[i][3] = v.w;
                    }
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        float4 v = *(const float4 *)(sVN + (k0 + kk) * DV_BLK + n0);
                        b[kk][0] = v.x; b[kk][1] = v.y; b[kk][2] = v.z; b[kk][3] = v.w;
                    }
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] += a[i][0] * b[0][j] + a[i][1] * b[1][j] +
                                         a[i][2] * b[2][j] + a[i][3] * b[3][j];
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int t = m0 + i;
                    if (t < cn) {
                        __nv_bfloat162 lo = __floats2bfloat162_rn(qacc[i][0] + acc[i][0],
                                                                  qacc[i][1] + acc[i][1]);
                        __nv_bfloat162 hi = __floats2bfloat162_rn(qacc[i][2] + acc[i][2],
                                                                  qacc[i][3] + acc[i][3]);
                        uint2 o;
                        o.x = *(unsigned *)&lo;
                        o.y = *(unsigned *)&hi;
                        *(uint2 *)(out + (size_t)(row0 + c0 + t) * v_stride + (size_t)hv * Dv +
                                   dv0 + n0) = o;
                    }
                }
            }

            // ---------------- D2: S = cd*S_old + K''^T @ v_new, 4x4 tiles
            {
                const float cd = cdp[0];
                constexpr int MT = 4;
                const int mt = Dk / MT;
                for (int tile = tid; tile < mt * NQ; tile += GDN_BLK) {
                    const int m0 = (tile / NQ) * MT, n0 = (tile % NQ) * 4;
                    float acc[MT][4];
#pragma unroll
                    for (int i = 0; i < MT; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
#pragma unroll 2
                    for (int k0 = 0; k0 < C; k0 += 4) {
                        float a[4][MT], b[4][4];
#pragma unroll
                        for (int kk = 0; kk < 4; ++kk) {
                            uint2 raw = *(const uint2 *)(sK + (size_t)(k0 + kk) * DKP + m0);
                            const bf16 *h = (const bf16 *)&raw;
                            const float scv = ssc[k0 + kk];
                            a[kk][0] = to_f(h[0]) * scv; a[kk][1] = to_f(h[1]) * scv;
                            a[kk][2] = to_f(h[2]) * scv; a[kk][3] = to_f(h[3]) * scv;
                        }
#pragma unroll
                        for (int kk = 0; kk < 4; ++kk) {
                            float4 v = *(const float4 *)(sVN + (k0 + kk) * DV_BLK + n0);
                            b[kk][0] = v.x; b[kk][1] = v.y; b[kk][2] = v.z; b[kk][3] = v.w;
                        }
#pragma unroll
                        for (int i = 0; i < MT; ++i)
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[i][j] += a[0][i] * b[0][j] + a[1][i] * b[1][j] +
                                             a[2][i] * b[2][j] + a[3][i] * b[3][j];
                    }
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        float4 *p = (float4 *)(sST + (size_t)(m0 + i) * DV_BLK + n0);
                        const float4 cur = *p;
                        *p = make_float4(__fmul_rn(cur.x, cd) + acc[i][0],
                                         __fmul_rn(cur.y, cd) + acc[i][1],
                                         __fmul_rn(cur.z, cd) + acc[i][2],
                                         __fmul_rn(cur.w, cd) + acc[i][3]);
                    }
                }
            }
            __syncthreads();
        }

        // ---- store the final state tile
        {
            float *dst = state + ((size_t)slotid * Hv + hv) * Dk * Dv + dv0;
            for (int idx = tid; idx < Dk * DV_BLK; idx += GDN_BLK) {
                const int dk = idx / DV_BLK, e = idx - dk * DV_BLK;
                dst[(size_t)dk * Dv + e] = sST[idx];
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// recurrent (decode) path
// ---------------------------------------------------------------------------
// One block owns (segment, value head, Dv block): it loads that sequence's
// state tile, applies the delta-rule step of every row of the segment in row
// order and writes the tile back.  Only the state of the touched slot is read
// and written (2 MiB per sequence for the real Qwen4 shape).
template <int DV_BLK>
__global__ void __launch_bounds__(GDN_BLK) k_gdn_recurrent(
    const bf16 *__restrict__ q_raw, const bf16 *__restrict__ k_raw,
    const bf16 *__restrict__ v_raw, const bf16 *__restrict__ a_in,
    const bf16 *__restrict__ b_in, const float *__restrict__ A_log,
    const float *__restrict__ dt_bias, const int *__restrict__ nseg_ptr,
    const int *__restrict__ seg_slot, const int *__restrict__ seg_start,
    const int *__restrict__ seg_count, float *__restrict__ state, bf16 *__restrict__ out,
    float *__restrict__ snap, long long snap_stride, const int *__restrict__ row_slot, int T,
    int Hk, int Hv, int Dk, int Dv, int ndv, int Hpk) {
    pdl_trigger();
    extern __shared__ char smem_raw[];

    float *sST = (float *)smem_raw;          // [Dk][DV_BLK]
    float *sAux = sST + (size_t)Dk * DV_BLK; // [6]
    const int NGROUPS = GDN_BLK / DV_BLK;
    float *sPart = sAux + 6;                 // [2][NGROUPS][DV_BLK]

    const int tid = threadIdx.x;
    const int nwork = Hv * ndv;
    const int e = tid % DV_BLK;
    const int grp = tid / DV_BLK;

    // With `row_slot` (a short call) the segments are found here from the
    // per-row slot ids, which the host uploaded before the forward, instead
    // of by k_gdn_scan_slots: nothing this block needs before its first
    // tile is written by the kernels in front of it, so the tile (2 MiB per
    // layer in all) streams in before the PDL wait.  Only the rows' q/k/v/a/b
    // come from the previous kernel.
    int num_segments = 0;
    auto find_seg = [&](int seg, int &sl, int &r0, int &nr) {
        // the seg-th run of equal slot ids among the T rows
        int k = -1;
        sl = 0; r0 = 0; nr = 0;
        for (int r = 0; r < T; ++r) {
            const int sr = row_slot[r];
            if (r == 0 || sr != row_slot[r - 1]) {
                if (++k > seg) break;
                if (k == seg) { sl = sr; r0 = r; }
            }
            if (k == seg) ++nr;
        }
    };
    bool preloaded = false;
    if (row_slot) {
        for (int r = 0; r < T; ++r)
            if (r == 0 || row_slot[r] != row_slot[r - 1]) ++num_segments;
        const int wi = blockIdx.x;
        if (wi < num_segments * nwork) {
            const int seg = wi / nwork;
            const int rem = wi - seg * nwork;
            const int hv = rem / ndv;
            const int dv0 = (rem - hv * ndv) * DV_BLK;
            int sl, r0, nr;
            find_seg(seg, sl, r0, nr);
            const float *src = state + ((size_t)sl * Hv + hv) * Dk * Dv + dv0;
            for (int idx = tid; idx < Dk * DV_BLK; idx += GDN_BLK) {
                const int dk = idx / DV_BLK, ee = idx - dk * DV_BLK;
                const float v = (dv0 + ee < Dv) ? __ldcs(src + (size_t)dk * Dv + ee) : 0.f;
                ((float *)smem_raw)[idx] = v;
            }
            preloaded = true;
        }
    }
    pdl_wait_launder(q_raw, k_raw, v_raw, a_in, b_in, A_log, dt_bias, nseg_ptr, seg_slot, seg_start, seg_count, state, out, snap);
    if (!row_slot) num_segments = *nseg_ptr;

    for (int wi = blockIdx.x; wi < num_segments * nwork; wi += gridDim.x) {
        const int seg = wi / nwork;
        const int rem = wi - seg * nwork;
        const int hv = rem / ndv;
        const int dvb = rem - hv * ndv;
        const int hk = hv / Hpk;
        const int dv0 = dvb * DV_BLK;
        int slotid, row0, nrows;
        if (row_slot) {
            find_seg(seg, slotid, row0, nrows);
        } else {
            slotid = seg_slot[seg];
            row0 = seg_start[seg];
            nrows = seg_count[seg];
        }

        // load the state tile once; it is carried across the rows of the
        // segment.  With `snap` (a speculative verify) the state as it was
        // before this call is also saved there, segment `seg` at
        // `snap + seg * snap_stride`: the snapshot a rejected draft restores,
        // without a separate copy.
        if (preloaded && wi == (int)blockIdx.x) {
            // state tile was loaded into sST before the PDL wait; write any
            // global snapshot here, after pdl_wait_launder, to honour the PDL
            // contract (no global writes before pdl_wait).
            if (snap) {
                float *sv = snap + (size_t)seg * snap_stride + (size_t)hv * Dk * Dv + dv0;
                for (int idx = tid; idx < Dk * DV_BLK; idx += GDN_BLK) {
                    const int dk = idx / DV_BLK, ee = idx - dk * DV_BLK;
                    if (dv0 + ee < Dv) sv[(size_t)dk * Dv + ee] = sST[idx];
                }
            }
        } else {
            const float *src = state + ((size_t)slotid * Hv + hv) * Dk * Dv + dv0;
            float *sv = snap ? snap + (size_t)seg * snap_stride + (size_t)hv * Dk * Dv + dv0 : nullptr;
            for (int idx = tid; idx < Dk * DV_BLK; idx += GDN_BLK) {
                const int dk = idx / DV_BLK, ee = idx - dk * DV_BLK;
                const float v = (dv0 + ee < Dv) ? src[(size_t)dk * Dv + ee] : 0.f;
                sST[idx] = v;
                if (sv && dv0 + ee < Dv) sv[(size_t)dk * Dv + ee] = v;
            }
        }
        __syncthreads();

      for (int r = 0; r < nrows; ++r) {
        const int row = row0 + r;
        const bf16 *qp = q_raw + (size_t)row * Hk * Dk + (size_t)hk * Dk;
        const bf16 *kp = k_raw + (size_t)row * Hk * Dk + (size_t)hk * Dk;
        const bf16 *vp = v_raw + (size_t)row * Hv * Dv + (size_t)hv * Dv + dv0;

        // q/k l2 norm scales + beta + decay
        {
            float sq = 0.f, sk = 0.f;
            for (int dk = tid; dk < Dk; dk += GDN_BLK) {
                const float vq = to_f(qp[dk]);
                const float vk = to_f(kp[dk]);
                sq += vq * vq;
                sk += vk * vk;
            }
            __shared__ float red[2 * (GDN_BLK / 32)];  // [0..n) q sums, [n..2n) k sums
            for (int off = 16; off > 0; off >>= 1) {
                sq += __shfl_down_sync(0xffffffff, sq, off);
                sk += __shfl_down_sync(0xffffffff, sk, off);
            }
            if ((tid & 31) == 0) {
                red[tid >> 5] = sq;
                red[GDN_BLK / 32 + (tid >> 5)] = sk;
            }
            __syncthreads();
            if (tid < 32) {
                float a = 0.f, b = 0.f;
                for (int i = 0; i < GDN_BLK / 32; ++i) {
                    a += red[i];
                    b += red[GDN_BLK / 32 + i];
                }
                if (tid == 0) {
                    sAux[0] = rsqrtf(a + GDN_L2_EPS); // l2 norm scale for q
                    sAux[1] = rsqrtf(b + GDN_L2_EPS); // l2 norm scale for k
                    sAux[2] = sigmoid_f(to_f(b_in[(size_t)row * Hv + hv]));
                    sAux[3] = -expf(A_log[hv]) *
                              softplus_f(to_f(a_in[(size_t)row * Hv + hv]) + dt_bias[hv]);
                    sAux[4] = expf(sAux[3]);          // decay
                    sAux[5] = 1.f / sqrtf((float)Dk); // 1/sqrt(Dk) query scale
                }
            }
        }
        __syncthreads();

        const float qsc = sAux[0] * sAux[5];
        const float ksc = sAux[1];
        const float beta = sAux[2];
        const float decay = sAux[4];

        // decay the state first (upstream: state *= exp(g) before the update)
        for (int idx = tid; idx < Dk * DV_BLK; idx += GDN_BLK) sST[idx] *= decay;
        __syncthreads();

        // kv_mem[e] = sum_dk k[dk] * S[dk][e]
        {
            float kv = 0.f;
            for (int dk = grp; dk < Dk; dk += NGROUPS) {
                const float kd = to_f(kp[dk]) * ksc;
                kv += kd * sST[(size_t)dk * DV_BLK + e];
            }
            sPart[(size_t)grp * DV_BLK + e] = kv;
        }
        __syncthreads();
        float kvsum = 0.f;
        for (int g = 0; g < NGROUPS; ++g) kvsum += sPart[(size_t)g * DV_BLK + e];
        const float vv = (dv0 + e < Dv) ? to_f(vp[e]) : 0.f;
        const float delta = (vv - kvsum) * beta;

        // state update + output read (output uses the post-update state)
        float oacc = 0.f;
        for (int dk = grp; dk < Dk; dk += NGROUPS) {
            const float kd = to_f(kp[dk]) * ksc;
            const float qd = to_f(qp[dk]) * qsc;
            const float ns = sST[(size_t)dk * DV_BLK + e] + kd * delta;
            sST[(size_t)dk * DV_BLK + e] = ns;
            oacc += qd * ns;
        }
        __syncthreads();
        sPart[NGROUPS * DV_BLK + (size_t)grp * DV_BLK + e] = oacc;
        __syncthreads();
        if (grp == 0) {
            float o = 0.f;
            for (int g = 0; g < NGROUPS; ++g)
                o += sPart[NGROUPS * DV_BLK + (size_t)g * DV_BLK + e];
            if (dv0 + e < Dv)
                out[(size_t)row * Hv * Dv + (size_t)hv * Dv + dv0 + e] = to_b(o);
        }
        __syncthreads();
      } // end of the rows of this segment

        // store the final state tile
        {
            float *dst = state + ((size_t)slotid * Hv + hv) * Dk * Dv + dv0;
            for (int idx = tid; idx < Dk * DV_BLK; idx += GDN_BLK) {
                const int dk = idx / DV_BLK, ee = idx - dk * DV_BLK;
                if (dv0 + ee < Dv) dst[(size_t)dk * Dv + ee] = sST[idx];
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// output RMSNormGated:  out = x * rsqrt(mean(x^2)+eps) * w * silu(gate)
// NOTE: the weight is used directly (no "1 + w"), unlike Qwen4MoeTextRMSNorm.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_gdn_norm_gated(const bf16 *__restrict__ x,
                                                         const bf16 *__restrict__ w,
                                                         const bf16 *__restrict__ gate,
                                                         bf16 *__restrict__ out, int rows,
                                                         int dim, float eps) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const bf16 *xr = x + (size_t)r * dim;
    const bf16 *gr = gate + (size_t)r * dim;
    bf16 *orow = out + (size_t)r * dim;

    float sum = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = to_f(xr[i]);
        sum += v * v;
    }
    __shared__ float red[32];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = 0.f;
        for (int i = 0; i < (blockDim.x + 31) / 32; ++i) v += red[i];
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / (float)dim + eps);

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = to_f(xr[i]) * inv;
        const float gv = to_f(gr[i]);
        const float gsilu = gv / (1.f + expf(-gv));
        orow[i] = to_b(v * to_f(w[i]) * gsilu);
    }
}

// ---------------------------------------------------------------------------
// entry points
// ---------------------------------------------------------------------------

// workspace layout for ty_gdn_chunk (bytes): 4 * (1 + 3*T)
//   [0]          : number of segments (int)
//   [1 .. T]     : slot id per segment
//   [1+T .. 2T]  : first row of each segment
//   [1+2T .. 3T] : row count of each segment
extern "C" size_t ty_gdn_workspace_bytes(int T) {
    // rounded to 16 bytes: the pre-pass area after it is read with 16-byte
    // cp.async by k_gdn_chunk2
    return (sizeof(int) * (size_t)(1 + 3 * T) + 15) & ~(size_t)15;
}

// The chunk path also needs the pre-pass outputs: 10*C scales plus two C*C UT
// matrices, per (chunk, head).  `chunk_size` and `Hv` are needed to size it, so
// this is a separate entry point rather than a variant of the recurrent one.
extern "C" size_t ty_gdn_chunk_workspace_bytes(int T) {
    return ty_gdn_workspace_bytes(T);
}
extern "C" size_t ty_gdn_chunk_workspace_bytes_ex(int T, int Hv, int chunk_size) {
    const int C = chunk_size;
    const size_t nchunks = (size_t)((T + C - 1) / C);
    const size_t per = (size_t)10 * C + 2 * (size_t)C * C;
    return ty_gdn_workspace_bytes(T) + nchunks * (size_t)Hv * per * sizeof(float);
}

extern "C" int ty_gdn_chunk(const void *q_raw, const void *k_raw, const void *v_raw,
                             const void *a, const void *b, const float *A_log,
                             const float *dt_bias, const int *slot, float *state, void *out,
                             void *workspace, size_t workspace_bytes, int T, int Hk, int Hv,
                             int Dk, int Dv, int chunk_size, void *stream) {
    if (T <= 0) return 0;
    if (workspace == nullptr || workspace_bytes < ty_gdn_chunk_workspace_bytes(T)) return -2;
    if (chunk_size <= 0 || chunk_size % 4 != 0 || chunk_size > 64) return -3;
    if (Dk % 8 != 0 || Dv % 4 != 0 || Hk <= 0 || Hv % Hk != 0) return -3;

    const int C = chunk_size;
    const int DV_BLK = GDN_DV_BLK;
    const int ndv = (Dv + DV_BLK - 1) / DV_BLK;
    const int Hpk = Hv / Hk;
    // Pad to a multiple of 8 bf16 (16 bytes) so the gather below can use
    // 16-byte vector stores into shared memory.
    const int DKP = ((Dk + 7) / 8) * 8 + 8;

    int *ws = (int *)workspace;
    int *nseg = ws;
    int *seg_slot = ws + 1;
    int *seg_start = ws + 1 + T;
    int *seg_count = ws + 1 + 2 * T;

    const size_t smem = (size_t)C * DKP * 2 * sizeof(bf16) + (size_t)C * C * sizeof(float) +
                        (size_t)Dk * DV_BLK * sizeof(float) +
                        (size_t)C * DV_BLK * (2 * sizeof(float) + sizeof(bf16)) +
                        (size_t)10 * C * sizeof(float) +
                        (C >= GDN_GROUPS ? 0 : (size_t)GDN_GROUPS * DV_BLK * sizeof(float));

    static bool attr_set = false;
    if (!attr_set) {
        TY_CHECK(cudaFuncSetAttribute((const void *)k_gdn_chunk<GDN_DV_BLK>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr_set = true;
    }

    launch_pdl(k_gdn_scan_slots, dim3(1), dim3(1024), 0, (cudaStream_t)((cudaStream_t)stream), slot, T, nseg, seg_slot, seg_start,
                                                         seg_count);

    // Parallel phase: everything that does not depend on the value-head block.
    //
    // Chunks restart at every segment, so a call with several packed sequences
    // has up to ceil(T/C) + nseg - 1 chunks, not ceil(T/C).  The number of
    // segments is only known on the device, so the pre-pass area is sized by
    // what the workspace holds (`cap` chunks); blocks past the real chunk count
    // exit at once, and the kernels never index past `cap`.
    const size_t per = (size_t)10 * C + 2 * (size_t)C * C;
    const size_t base_bytes = ty_gdn_workspace_bytes(T);
    const int nchunks_min = (T + C - 1) / C;
    const size_t cap_sz = (workspace_bytes - base_bytes) / ((size_t)Hv * per * sizeof(float));
    if (cap_sz < (size_t)nchunks_min) return -2;
    const int nchunks = (int)(cap_sz > (size_t)(nchunks_min + T) ? (size_t)(nchunks_min + T) : cap_sz);
    float *aux = (float *)((char *)workspace + base_bytes);
    float *utk = aux + (size_t)nchunks * Hv * 10 * C;
    float *utq = utk + (size_t)nchunks * Hv * C * C;
    const size_t pre_smem = (size_t)10 * C * sizeof(float) +
                            (size_t)2 * C * (Dk + 8) * sizeof(bf16) +
                            (size_t)2 * C * C * sizeof(float);
    {
        static bool pre_attr = false;
        if (!pre_attr) {
            TY_CHECK(cudaFuncSetAttribute((const void *)k_gdn_prepass,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          (int)pre_smem));
            pre_attr = true;
        }
    }
    // TENYAK_GDN_INV=0 keeps the in-loop forward substitution
    const char *inv_e = getenv("TENYAK_GDN_INV"); // re-read per call (gdncheck A/Bs it)
    const int inv_env = (inv_e && inv_e[0] == '0') ? 0 : 1;
    const int inv = (inv_env && (C == 64 || C == 32 || C == 16) && C * C * (int)sizeof(float) <= C * Dk * (int)sizeof(bf16)) ? 1 : 0;
    dim3 pgrid((unsigned)nchunks, (unsigned)Hv);
    k_gdn_prepass<<<pgrid, GDN_BLK, pre_smem, (cudaStream_t)stream>>>(
        (const bf16 *)q_raw, (const bf16 *)k_raw, (const bf16 *)a, (const bf16 *)b, A_log,
        dt_bias, nseg, seg_slot, seg_start, seg_count, aux, utk, utq, Hk, Hv, Dk, C, Hpk,
        nchunks, inv);
    TY_CHECK(cudaGetLastError());
    (void)per;

    const long long total = (long long)T * Hv * ndv;
    int grid = (int)(total < 2048 ? total : 2048);
    if (grid < 1) grid = 1;
    // TENYAK_GDN_CHUNK2=0 keeps the unpipelined chunk kernel (same results)
    const char *c2_e = getenv("TENYAK_GDN_CHUNK2");
    const bool c2 = inv && !(c2_e && c2_e[0] == '0') && Dv % 32 == 0 && Dk % 8 == 0 &&
                    (C == 16 || C == 32 || C == 64);
    if (c2) {
        const size_t smem2 = (size_t)C * DKP * 2 * sizeof(bf16) + (size_t)C * C * sizeof(float) +
                             (size_t)Dk * 32 * sizeof(float) + (size_t)2 * C * 32 * sizeof(float) +
                             (size_t)C * 32 * sizeof(bf16) + (size_t)2 * GDN2_NAUX * C * sizeof(float);
        auto launch2 = [&](auto kern) -> int {
            TY_CHECK(cudaFuncSetAttribute((const void *)kern,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem2));
            kern<<<grid, GDN_BLK, smem2, (cudaStream_t)stream>>>(
                (const bf16 *)q_raw, (const bf16 *)k_raw, (const bf16 *)v_raw, A_log, nseg,
                seg_slot, seg_start, seg_count, (float *)state, (bf16 *)out, Hk, Hv, Dk, Dv,
                Dv / 32, Hpk, DKP, aux, utk, utq, nchunks);
            TY_CHECK(cudaGetLastError());
            return 0;
        };
        if (C == 16) return launch2(k_gdn_chunk2<16, 32>);
        if (C == 32) return launch2(k_gdn_chunk2<32, 32>);
        return launch2(k_gdn_chunk2<64, 32>);
    }
    k_gdn_chunk<GDN_DV_BLK><<<grid, GDN_BLK, smem, (cudaStream_t)stream>>>(
        (const bf16 *)q_raw, (const bf16 *)k_raw, (const bf16 *)v_raw, (const bf16 *)a,
        (const bf16 *)b, A_log, dt_bias, nseg, seg_slot, seg_start, seg_count, (float *)state,
        (bf16 *)out, Hk, Hv, Dk, Dv, C, ndv, Hpk, DKP, aux, utk, utq, inv, nchunks);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// `snap` (optional): receives each segment's state as it was before the call,
// [Hv, Dk, Dv] fp32, segment `i` (the i-th run of equal slot ids) at
// `snap + i * snap_stride` floats.
extern "C" int ty_gdn_recurrent_snap(const void *q_raw, const void *k_raw, const void *v_raw,
                                     const void *a, const void *b, const float *A_log,
                                     const float *dt_bias, const int *slot, float *state, void *out,
                                     float *snap, long long snap_stride, void *workspace, size_t workspace_bytes, int T,
                                     int Hk, int Hv, int Dk, int Dv, void *stream) {
    if (T <= 0) return 0;
    if (workspace == nullptr || workspace_bytes < ty_gdn_chunk_workspace_bytes(T)) return -2;
    if (Dk % 4 != 0 || Dv % 4 != 0 || Hk <= 0 || Hv % Hk != 0) return -3;

    const int DV_BLK = GDN_DV_BLK;
    const int ndv = (Dv + DV_BLK - 1) / DV_BLK;
    const int Hpk = Hv / Hk;
    const int NGROUPS = GDN_BLK / DV_BLK;
    const size_t smem = (size_t)Dk * DV_BLK * sizeof(float) + 6 * sizeof(float) +
                        (size_t)2 * NGROUPS * DV_BLK * sizeof(float);

    int *ws = (int *)workspace;
    int *nseg = ws;
    int *seg_slot = ws + 1;
    int *seg_start = ws + 1 + T;
    int *seg_count = ws + 1 + 2 * T;

    static bool attr_set = false;
    if (!attr_set) {
        TY_CHECK(cudaFuncSetAttribute((const void *)k_gdn_recurrent<GDN_DV_BLK>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr_set = true;
    }

    // Rows of one slot form a contiguous segment and must be applied in order.
    // A short call finds its segments inside the recurrent kernel (see there);
    // a long one gets the table from k_gdn_scan_slots.
    const bool inl = T <= GDN_INLINE_SEG_T;
    if (!inl)
        launch_pdl(k_gdn_scan_slots, dim3(1), dim3(1024), 0, (cudaStream_t)((cudaStream_t)stream), slot, T, nseg, seg_slot, seg_start,
                   seg_count);

    const long long total = (long long)T * Hv * ndv;
    int grid = (int)(total < 65535 ? total : 65535);
    if (grid < 1) grid = 1;
    launch_pdl(k_gdn_recurrent<GDN_DV_BLK>, dim3(grid), dim3(GDN_BLK), smem, (cudaStream_t)((cudaStream_t)stream), (const bf16 *)q_raw, (const bf16 *)k_raw, (const bf16 *)v_raw, (const bf16 *)a,
        (const bf16 *)b, A_log, dt_bias, nseg, seg_slot, seg_start, seg_count, (float *)state,
        (bf16 *)out, snap, snap_stride, inl ? slot : nullptr, T, Hk, Hv, Dk, Dv, ndv, Hpk);
    TY_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int ty_gdn_recurrent(const void *q_raw, const void *k_raw, const void *v_raw,
                                 const void *a, const void *b, const float *A_log,
                                 const float *dt_bias, const int *slot, float *state, void *out,
                                 void *workspace, size_t workspace_bytes, int T, int Hk, int Hv,
                                 int Dk, int Dv, void *stream) {
    return ty_gdn_recurrent_snap(q_raw, k_raw, v_raw, a, b, A_log, dt_bias, slot, state, out,
                                 nullptr, 0, workspace, workspace_bytes, T, Hk, Hv, Dk, Dv, stream);
}

extern "C" int ty_gdn_norm_gated(const void *x, const void *w, const void *gate, void *out,
                                 int rows, int dim, float eps, void *stream) {
    if (rows <= 0) return 0;
    int threads = dim < 256 ? ((dim + 31) / 32) * 32 : 256;
    if (threads < 32) threads = 32;
    k_gdn_norm_gated<<<rows, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, (const bf16 *)w, (const bf16 *)gate, (bf16 *)out, rows, dim, eps);
    TY_CHECK(cudaGetLastError());
    return 0;
}
