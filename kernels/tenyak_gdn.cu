// tenyak Gated DeltaNet (GDN) linear-attention kernels.
//
// Matches HF transformers `Qwen4MoeTextGatedDeltaNet` /
// `torch_chunk_gated_delta_rule` / `torch_recurrent_gated_delta_rule`
// (see tmp/modeling_qwen4_moe.py) with `use_qk_l2norm_in_kernel=True`.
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
    float *sAux = (float *)smem_raw;              // 10 * C
    bf16 *sK = (bf16 *)(sAux + 10 * C);           // C * Dk
    bf16 *sQ = sK + (size_t)C * Dk;               // C * Dk

    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int nwarps = GDN_BLK >> 5;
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

    for (int i = tid; i < C * Dk; i += GDN_BLK) {
        const int t = i / Dk, dk = i - t * Dk;
        const bool ok = (t < cn);
        sQ[(size_t)t * Dk + dk] = ok ? qp[(size_t)t * qk_stride + dk] : to_b(0.f);
        sK[(size_t)t * Dk + dk] = ok ? kp[(size_t)t * qk_stride + dk] : to_b(0.f);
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
                    const float vq = to_f(sQ[(size_t)t * Dk + dk]);
                    const float vk = to_f(sK[(size_t)t * Dk + dk]);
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
    float *sUTk = (float *)(sQ + (size_t)C * Dk);
    // q.k^T first: with `inv` the sQ region is reused for L^T afterwards
    gemm_tn_bf16(sQ, Dk, sK, Dk, sUTk, C, C, C, Dk);
    __syncthreads();
    for (int idx = tid; idx < C * C; idx += GDN_BLK) {
        const int t = idx / C, sq = idx - t * C;
        const float pd = (sq <= t) ? __expf(sAux[4 * C + t] - sAux[4 * C + sq]) : 0.f;
        utq_out[((size_t)chunk_id * Hv + hv) * C * C + idx] =
            sUTk[idx] * (sAux[0 * C + t] * sAux[1 * C + sq] * pd);
    }
    __syncthreads();
    gemm_tn_bf16(sK, Dk, sK, Dk, sUTk, C, C, C, Dk);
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
        else gdn_inverse_cols<32>(Lt, utk_dst, tid, lane);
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
    float *sPart = sAux + (size_t)10 * C;  // [GDN_GROUPS][DV_BLK]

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
    int Hk, int Hv, int Dk, int Dv, int ndv, int Hpk) {
    extern __shared__ char smem_raw[];

    float *sST = (float *)smem_raw;          // [Dk][DV_BLK]
    float *sAux = sST + (size_t)Dk * DV_BLK; // [6]
    const int NGROUPS = GDN_BLK / DV_BLK;
    float *sPart = sAux + 6;                 // [2][NGROUPS][DV_BLK]

    const int tid = threadIdx.x;
    const int nwork = Hv * ndv;
    const int e = tid % DV_BLK;
    const int grp = tid / DV_BLK;
    const int num_segments = *nseg_ptr;

    for (int wi = blockIdx.x; wi < num_segments * nwork; wi += gridDim.x) {
        const int seg = wi / nwork;
        const int rem = wi - seg * nwork;
        const int hv = rem / ndv;
        const int dvb = rem - hv * ndv;
        const int hk = hv / Hpk;
        const int dv0 = dvb * DV_BLK;
        const int slotid = seg_slot[seg];
        const int row0 = seg_start[seg];
        const int nrows = seg_count[seg];

        // load the state tile once; it is carried across the rows of the segment
        {
            const float *src = state + ((size_t)slotid * Hv + hv) * Dk * Dv + dv0;
            for (int idx = tid; idx < Dk * DV_BLK; idx += GDN_BLK) {
                const int dk = idx / DV_BLK, ee = idx - dk * DV_BLK;
                sST[idx] = (dv0 + ee < Dv) ? src[(size_t)dk * Dv + ee] : 0.f;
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
        const float delta = (to_f(vp[e]) - kvsum) * beta;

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
    return sizeof(int) * (size_t)(1 + 3 * T);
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
    if (Dk % 4 != 0 || Dv % 4 != 0 || Hk <= 0 || Hv % Hk != 0) return -3;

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
                        (size_t)GDN_GROUPS * DV_BLK * sizeof(float);

    static bool attr_set = false;
    if (!attr_set) {
        TY_CHECK(cudaFuncSetAttribute((const void *)k_gdn_chunk<GDN_DV_BLK>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr_set = true;
    }

    k_gdn_scan_slots<<<1, 1024, 0, (cudaStream_t)stream>>>(slot, T, nseg, seg_slot, seg_start,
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
                            (size_t)2 * C * Dk * sizeof(bf16) +
                            (size_t)C * C * sizeof(float);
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
    const int inv = (inv_env && (C == 64 || C == 32) && C * C * (int)sizeof(float) <= C * Dk * (int)sizeof(bf16)) ? 1 : 0;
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
    k_gdn_chunk<GDN_DV_BLK><<<grid, GDN_BLK, smem, (cudaStream_t)stream>>>(
        (const bf16 *)q_raw, (const bf16 *)k_raw, (const bf16 *)v_raw, (const bf16 *)a,
        (const bf16 *)b, A_log, dt_bias, nseg, seg_slot, seg_start, seg_count, (float *)state,
        (bf16 *)out, Hk, Hv, Dk, Dv, C, ndv, Hpk, DKP, aux, utk, utq, inv, nchunks);
    TY_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int ty_gdn_recurrent(const void *q_raw, const void *k_raw, const void *v_raw,
                                 const void *a, const void *b, const float *A_log,
                                 const float *dt_bias, const int *slot, float *state, void *out,
                                 void *workspace, size_t workspace_bytes, int T, int Hk, int Hv,
                                 int Dk, int Dv, void *stream) {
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

    // rows of one slot form a contiguous segment and must be applied in order
    k_gdn_scan_slots<<<1, 1024, 0, (cudaStream_t)stream>>>(slot, T, nseg, seg_slot, seg_start,
                                                         seg_count);

    const long long total = (long long)T * Hv * ndv;
    int grid = (int)(total < 65535 ? total : 65535);
    if (grid < 1) grid = 1;
    k_gdn_recurrent<GDN_DV_BLK><<<grid, GDN_BLK, smem, (cudaStream_t)stream>>>(
        (const bf16 *)q_raw, (const bf16 *)k_raw, (const bf16 *)v_raw, (const bf16 *)a,
        (const bf16 *)b, A_log, dt_bias, nseg, seg_slot, seg_start, seg_count, (float *)state,
        (bf16 *)out, Hk, Hv, Dk, Dv, ndv, Hpk);
    TY_CHECK(cudaGetLastError());
    return 0;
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
