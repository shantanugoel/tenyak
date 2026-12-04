// tenyak vision-tower kernels (the Qwen4-MoE vision encoder).
//
// Conventions (the same as the rest of tenyak):
//   * tensors are row-major;
//   * activations and weights are bf16, reductions are fp32;
//   * a "linear layer" is stored like torch: W[out, in], so the canonical GEMM
//     is C[m, n] = A[m, k] * W[n, k]^T.
//
// This file is self-contained on purpose: the vision tower owns a private
// cuBLASLt handle so it can use the **bias epilogue**.  Upstream's
// `F.linear` adds the bias to the fp32 accumulator and rounds to bf16 once;
// adding the bias in a separate kernel would round twice, which is a whole
// extra bf16 ulp of error on every projection.
//
// Layouts
//   * activations:  [tokens, hidden] bf16
//   * qkv output:   [tokens, 3 * num_heads * head_dim] bf16, i.e. upstream's
//     `reshape(seq, 3, num_heads, head_dim)` order: q at [0, H*D), k at
//     [H*D, 2*H*D), v at [2*H*D, 3*H*D).
//   * attention:    q/k/v are [tokens, heads, head_dim] bf16 (head-major
//     inside a token), the output is [tokens, heads * head_dim] bf16.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <cmath>
#include <cstdio>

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

// ---------------------------------------------------------------- cuBLASLt
//
// A private handle with a small per-shape cache: the tower issues the same
// handful of GEMM shapes for all 27 blocks, and re-running the cuBLASLt
// heuristic for every one of them costs more CPU time than the GPU work of a
// whole block.

struct TyVisionLt {
    cublasLtHandle_t handle;
    void *workspace;
    size_t workspace_bytes;

    struct Entry {
        int m, n, k;
        bool valid;
        cublasLtMatmulDesc_t op;
        cublasLtMatrixLayout_t la, lb, lc, lbias;
        cublasLtMatmulAlgo_t algo;
    };
    static const int CACHE = 16;
    Entry cache[CACHE];
    int next;
};

extern "C" TyVisionLt *ty_vision_lt_create(size_t workspace_mb) {
    TyVisionLt *lt = new TyVisionLt();
    if (cublasLtCreate(&lt->handle) != CUBLAS_STATUS_SUCCESS) {
        delete lt;
        return nullptr;
    }
    lt->workspace_bytes = workspace_mb * 1024ull * 1024ull;
    if (cudaMalloc(&lt->workspace, lt->workspace_bytes) != cudaSuccess) {
        cublasLtDestroy(lt->handle);
        delete lt;
        return nullptr;
    }
    for (int i = 0; i < TyVisionLt::CACHE; ++i) {
        lt->cache[i].valid = false;
        lt->cache[i].m = lt->cache[i].n = lt->cache[i].k = -1;
    }
    lt->next = 0;
    return lt;
}

extern "C" void ty_vision_lt_destroy(TyVisionLt *lt) {
    if (!lt) return;
    for (int i = 0; i < TyVisionLt::CACHE; ++i) {
        if (!lt->cache[i].valid) continue;
        cublasLtMatrixLayoutDestroy(lt->cache[i].lbias);
        cublasLtMatrixLayoutDestroy(lt->cache[i].lc);
        cublasLtMatrixLayoutDestroy(lt->cache[i].lb);
        cublasLtMatrixLayoutDestroy(lt->cache[i].la);
        cublasLtMatmulDescDestroy(lt->cache[i].op);
    }
    cudaFree(lt->workspace);
    cublasLtDestroy(lt->handle);
    delete lt;
}

// Build (or look up) the matmul plan for one (m, n, k) shape.
static void ty_vision_lt_free(cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t la,
                               cublasLtMatrixLayout_t lb, cublasLtMatrixLayout_t lc,
                               cublasLtMatrixLayout_t lbias) {
    if (lbias) cublasLtMatrixLayoutDestroy(lbias);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (op) cublasLtMatmulDescDestroy(op);
}

static int ty_vision_lt_plan(TyVisionLt *lt, int m, int n, int k,
                              cublasLtMatmulDesc_t *op_out,
                              cublasLtMatrixLayout_t *la_out,
                              cublasLtMatrixLayout_t *lb_out,
                              cublasLtMatrixLayout_t *lc_out,
                              cublasLtMatrixLayout_t *lbias_out,
                              cublasLtMatmulAlgo_t *algo_out) {
    for (int i = 0; i < TyVisionLt::CACHE; ++i) {
        TyVisionLt::Entry &e = lt->cache[i];
        if (e.valid && e.m == m && e.n == n && e.k == k) {
            *op_out = e.op;
            *la_out = e.la;
            *lb_out = e.lb;
            *lc_out = e.lc;
            *lbias_out = e.lbias;
            *algo_out = e.algo;
            return 0;
        }
    }

    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr, lbias = nullptr;
    cublasStatus_t st;

    st = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) return -1;

    cublasOperation_t transa = CUBLAS_OP_T, transb = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transa,
                                   sizeof(transa));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &transb,
                                   sizeof(transb));
    cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep,
                                   sizeof(ep));
    // With a 32F compute type the default bias type would be fp32; the
    // checkpoint's biases are bf16, so say so explicitly.
    cudaDataType_t bias_type = CUDA_R_16BF;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                                   &bias_type, sizeof(bias_type));

    // Column-major views of the row-major tensors.  The descriptor's first
    // operand is W (transposed) and the second is A, so the layouts are:
    //   la = W_cm  k x n (ld k)
    //   lb = A_cm  k x m (ld k)
    //   lc = C_cm  n x m (ld n)
    st = cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, k, n, k);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, k, m, k);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, n, m, n);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatrixLayoutCreate(&lbias, CUDA_R_16BF, n, 1, n);
    if (st != CUBLAS_STATUS_SUCCESS) {
        ty_vision_lt_free(op, la, lb, lc, lbias);
        return -1;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        ty_vision_lt_free(op, la, lb, lc, lbias);
        return -1;
    }
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt->workspace_bytes,
        sizeof(lt->workspace_bytes));
    cublasLtMatmulHeuristicResult_t heur[1];
    int returned = 0;
    cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
        lt->handle, op, la, lb, lc, lc, pref, 1, heur, &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
        fprintf(stderr,
                "[tenyak] vision Lt heuristic failed: status %d, algos %d "
                "(m %d n %d k %d)\n",
                (int)hs, returned, m, n, k);
        ty_vision_lt_free(op, la, lb, lc, lbias);
        return -1;
    }

    // Cache it (round robin; the tower has ~7 distinct shapes).
    TyVisionLt::Entry &e = lt->cache[lt->next];
    if (e.valid) {
        cublasLtMatrixLayoutDestroy(e.lbias);
        cublasLtMatrixLayoutDestroy(e.lc);
        cublasLtMatrixLayoutDestroy(e.lb);
        cublasLtMatrixLayoutDestroy(e.la);
        cublasLtMatmulDescDestroy(e.op);
    }
    e.m = m;
    e.n = n;
    e.k = k;
    e.valid = true;
    e.op = op;
    e.la = la;
    e.lb = lb;
    e.lc = lc;
    e.lbias = lbias;
    e.algo = heur[0].algo;
    lt->next = (lt->next + 1) % TyVisionLt::CACHE;

    *op_out = op;
    *la_out = la;
    *lb_out = lb;
    *lc_out = lc;
    *lbias_out = lbias;
    *algo_out = heur[0].algo;
    return 0;
}

// C[m, n] = A[m, k] * W[n, k]^T + bias[n], all row-major bf16, fp32 accumulate.
extern "C" int ty_vision_lt_linear(TyVisionLt *lt, void *stream, const void *A,
                                   const void *W, const void *bias, void *C,
                                   int m, int n, int k) {
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t la, lb, lc, lbias;
    cublasLtMatmulAlgo_t algo;
    if (ty_vision_lt_plan(lt, m, n, k, &op, &la, &lb, &lc, &lbias, &algo) != 0)
        return -1;

    if (bias) {
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                       &bias, sizeof(bias));
    }
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t ms = cublasLtMatmul(
        lt->handle, op, &alpha, W, la, A, lb, &beta, C, lc, C, lc, &algo,
        lt->workspace, lt->workspace_bytes, (cudaStream_t)stream);
    if (ms != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[tenyak] vision cublasLtMatmul failed: %d\n", (int)ms);
        return -1;
    }
    return 0;
}

// ---------------------------------------------------------------- LayerNorm
//
// out = (x - mean) * rsqrt(var + eps) * w + b.  Upstream's `nn.LayerNorm` on a
// bf16 tensor accumulates in fp32 and rounds once, so this does too.

__global__ void k_vision_layernorm(const bf16 *__restrict__ x,
                                    const bf16 *__restrict__ w,
                                    const bf16 *__restrict__ b,
                                    bf16 *__restrict__ out, int dim, float eps) {
    int r = blockIdx.x;
    const bf16 *xr = x + (size_t)r * dim;
    bf16 *orow = out + (size_t)r * dim;

    __shared__ float red[64];

    float sum = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += to_f(xr[i]);
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, off);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x + 31) / 32) ? red[threadIdx.x] : 0.f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    float mean = red[0] / (float)dim;

    __syncthreads();  // everybody has read `mean`; `red` is free again
    float var = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float d = to_f(xr[i]) - mean;
        var += d * d;
    }
    for (int off = 16; off > 0; off >>= 1)
        var += __shfl_down_sync(0xffffffff, var, off);
    if ((threadIdx.x & 31) == 0) red[32 + (threadIdx.x >> 5)] = var;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (blockDim.x + 31) / 32) ? red[32 + threadIdx.x] : 0.f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (threadIdx.x == 0) red[32] = v;
    }
    __syncthreads();
    float rstd = rsqrtf(red[32] / (float)dim + eps);

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = (to_f(xr[i]) - mean) * rstd;
        v = v * to_f(w[i]) + to_f(b[i]);
        orow[i] = to_b(v);
    }
}

extern "C" int ty_vision_layernorm(const void *x, const void *w, const void *b,
                                    void *out, int rows, int dim, float eps,
                                    void *stream) {
    int threads = dim < 1024 ? ((dim + 31) / 32) * 32 : 1024;
    if (threads < 32) threads = 32;
    k_vision_layernorm<<<rows, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, (const bf16 *)w, (const bf16 *)b, (bf16 *)out, dim, eps);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// --------------------------------------------------------------- GELU
//
// The tower uses *two different* GELUs: the MLP uses `gelu_pytorch_tanh`
// (upstream's `ACT2FN[hidden_act]`), the merger uses plain `nn.GELU()`, which
// is the exact erf form.  Both compute in fp32 and round once.

__global__ void k_vision_gelu_tanh(bf16 *x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = to_f(x[i]);
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    float inner = k * (v + 0.044715f * v * v * v);
    x[i] = to_b(0.5f * v * (1.0f + tanhf(inner)));
}

extern "C" int ty_vision_gelu_tanh(void *x, size_t n, void *stream) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    k_vision_gelu_tanh<<<blocks, threads, 0, (cudaStream_t)stream>>>((bf16 *)x, n);
    TY_CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_vision_gelu_erf(bf16 *x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = to_f(x[i]);
    x[i] = to_b(0.5f * v * (1.0f + erff(v * 0.7071067811865476f)));
}

extern "C" int ty_vision_gelu_erf(void *x, size_t n, void *stream) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    k_vision_gelu_erf<<<blocks, threads, 0, (cudaStream_t)stream>>>((bf16 *)x, n);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// SiLU, used only by visioncheck's negative control: it is a *genuinely* wrong
// activation for this tower, and the control needs something that is not merely
// a different-but-equivalent rounding of the right function.
__global__ void k_vision_silu(bf16 *x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = to_f(x[i]);
    x[i] = to_b(v / (1.0f + __expf(-v)));
}

extern "C" int ty_vision_silu(void *x, size_t n, void *stream) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    k_vision_silu<<<blocks, threads, 0, (cudaStream_t)stream>>>((bf16 *)x, n);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ------------------------------------------------- position-embed resample
//
// The learned position table is a 48x48 grid that upstream bilinearly
// resamples to each image's patch grid (align_corners=True) and then weights
// and sums over the four neighbours.  The host computes the four tap indices
// and their weights exactly like `get_vision_interpolation_indices_and_weights`
// and this kernel does the gather + weighted sum:
//
//   out[p, d] = sum_t w[p, t] * table[idx[p, t], d]
//
// in fp32, rounded once to bf16 (upstream casts the fp32 sum to bf16 before
// adding it to the patch embedding).

__global__ void k_vision_pos_embed(const bf16 *__restrict__ table,
                                    const int *__restrict__ idx,
                                    const float *__restrict__ w,
                                    bf16 *__restrict__ out, int dim) {
    int p = blockIdx.x;
    const float *wp = w + (size_t)p * 4;
    const int *ip = idx + (size_t)p * 4;
    bf16 *orow = out + (size_t)p * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float s = 0.f;
        for (int t = 0; t < 4; ++t) {
            s += wp[t] * to_f(table[(size_t)ip[t] * dim + d]);
        }
        orow[d] = to_b(s);
    }
}

extern "C" int ty_vision_pos_embed(const void *table, const void *indices,
                                    const void *weights, void *out, int patches,
                                    int dim, void *stream) {
    int threads = dim < 1024 ? dim : 1024;
    k_vision_pos_embed<<<patches, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)table, (const int *)indices, (const float *)weights,
        (bf16 *)out, dim);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ------------------------------------------------------------- axial RoPE
//
// Upstream's `apply_rotary_pos_emb_vision`: q and k are cast to fp32, rotated
// with the `rotate_half` convention against a per-token cos/sin of width
// head_dim (the frequency vector concatenated with itself), and cast back.
//
//   q'[d] = q[d] * cos[d] + rotate_half(q)[d] * sin[d]
//   rotate_half(q)[d] = -q[d + D/2]  for d <  D/2
//                     =  q[d - D/2]  for d >= D/2
//
// Out of place: a thread needs the partner element, so an in-place kernel
// would race with itself.

// `src` and `dst` are both strided: the element (token, head, dim) lives at
// `base[token * row + col + head * dim + dim]`.  The qkv buffer is
// [q | k | v] per token and the rope buffer is [q | k] per token, so the
// column offset differs between them.
__global__ void k_vision_rope_axial(const bf16 *__restrict__ src,
                                     bf16 *__restrict__ dst,
                                     const float *__restrict__ cos,
                                     const float *__restrict__ sin, int heads,
                                     int dim, int src_col, int src_row,
                                     int dst_col, int dst_row, size_t total) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += stride) {
        int d = (int)(i % (size_t)dim);
        size_t th = i / (size_t)dim;   // token * heads + head
        size_t t = th / (size_t)heads;
        size_t h = th - t * (size_t)heads;
        float c = cos[t * (size_t)dim + d];
        float s = sin[t * (size_t)dim + d];
        size_t so = t * (size_t)src_row + (size_t)src_col + h * (size_t)dim + d;
        float xh = to_f(src[so]);
        int partner = (d + dim / 2) % dim;
        float xp = to_f(src[so - (size_t)d + (size_t)partner]);
        float rot = (d < dim / 2) ? -xp : xp;
        size_t dof = t * (size_t)dst_row + (size_t)dst_col + h * (size_t)dim + d;
        dst[dof] = to_b(xh * c + rot * s);
    }
}

extern "C" int ty_vision_rope_axial(const void *src, void *dst, const void *cos,
                                     const void *sin, int tokens, int heads,
                                     int dim, int src_col, int src_row,
                                     int dst_col, int dst_row, void *stream) {
    size_t total = (size_t)tokens * (size_t)heads * (size_t)dim;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    if (blocks < 1) blocks = 1;
    if (blocks > 4096) blocks = 4096;
    k_vision_rope_axial<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)src, (bf16 *)dst, (const float *)cos, (const float *)sin,
        heads, dim, src_col, src_row, dst_col, dst_row, total);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ------------------------------------------------------------- attention
//
// Non-causal, full attention **within one temporal frame** (upstream's
// `cu_seqlens` = repeat_interleave(h*w, t), `merge_temporal=False`): every
// token of a frame attends to every other token of that frame, and frames never
// see each other.
//
// Flash-attention style: one block per (segment, head, query tile), an online
// softmax over the key tiles, so the memory is O(tile) and not O(len^2).
//
// The head dim is 72 for this model (1152 / 16 heads) and is a compile-time
// constant here, which keeps the register allocation static.

#define VHEAD_DIM 72
#define VLD 76        // padded shared-tile row stride
#define VBM 64      // queries per block
#define VBN 64      // keys per tile
#define VTHREADS 128
#define VROWS 4     // rows per thread in the score phase
#define VCOLS 8     // columns per thread in the score phase
#define VPROWS 4    // rows per thread in the P.V phase
#define VPDIMS 9    // dims per thread in the P.V phase

__global__ void k_vision_attn(const bf16 *__restrict__ q,
                               const bf16 *__restrict__ k,
                               const bf16 *__restrict__ v,
                               const int *__restrict__ cu_seqlens,
                               bf16 *__restrict__ out, int heads, int q_col,
                               int q_row, int k_col, int k_row, int v_col,
                               int v_row, float scale) {
    // The shared tiles are padded to VLD columns: the row stride then has a
    // different residue modulo 32 banks, which removes the 4-way conflict the
    // 72-column stride would have.
    __shared__ bf16 Qs[VBM][VLD];
    __shared__ bf16 Ks[VBN][VLD];
    __shared__ bf16 Vs[VBN][VLD];
    __shared__ float Ss[VBM][VBN];
    __shared__ float row_m[VBM];
    __shared__ float row_l[VBM];
    __shared__ float row_c[VBM];

    const int seg = blockIdx.z;
    const int head = blockIdx.y;
    const int qt = blockIdx.x;

    const int seg_start = cu_seqlens[seg];
    const int seg_end = cu_seqlens[seg + 1];
    const int q0 = seg_start + qt * VBM;
    if (q0 >= seg_end) return;
    const int nq = min(VBM, seg_end - q0);
    const int seg_len = seg_end - seg_start;
    const size_t hd = (size_t)heads * VHEAD_DIM;  // the output's row stride

    const int tid = threadIdx.x;

    // ---- P.V phase mapping: thread owns VPROWS rows x VPDIMS dims ----
    const int pd_row0 = (tid / 8) * VPROWS;   // 16 row groups
    const int pd_dim0 = (tid % 8) * VPDIMS;   // 8 dim groups (8 * 9 = 72)

    // ---- score phase mapping: thread owns VROWS rows x VCOLS cols ----
    const int sc_row0 = (tid / 8) * VROWS;    // 16 row groups
    const int sc_col0 = (tid % 8) * VCOLS;    // 8 column groups

    float acc[VPROWS][VPDIMS];
#pragma unroll
    for (int i = 0; i < VPROWS; ++i)
#pragma unroll
        for (int j = 0; j < VPDIMS; ++j) acc[i][j] = 0.f;

    if (tid < VBM) {
        row_m[tid] = -INFINITY;
        row_l[tid] = 0.f;
    }
    __syncthreads();

    // ---- load the query tile (rows past the segment are zeroed) ----
    for (int i = tid; i < VBM * VHEAD_DIM; i += VTHREADS) {
        int r = i / VHEAD_DIM, d = i - r * VHEAD_DIM;
        Qs[r][d] = (r < nq)
                       ? q[(size_t)(q0 + r) * q_row + q_col +
                          (size_t)head * VHEAD_DIM + d]
                       : (bf16)0;
    }
    __syncthreads();

    for (int kt = 0; kt < seg_len; kt += VBN) {
        const int kc = min(VBN, seg_len - kt);

        // ---- load the key / value tile ----
        for (int i = tid; i < VBN * VHEAD_DIM; i += VTHREADS) {
            int c = i / VHEAD_DIM, d = i - c * VHEAD_DIM;
            bf16 kv = (c < kc) ? k[(size_t)(seg_start + kt + c) * k_row + k_col +
                                 (size_t)head * VHEAD_DIM + d]
                               : (bf16)0;
            bf16 vv = (c < kc) ? v[(size_t)(seg_start + kt + c) * v_row + v_col +
                                 (size_t)head * VHEAD_DIM + d]
                               : (bf16)0;
            Ks[c][d] = kv;
            Vs[c][d] = vv;
        }
        __syncthreads();

        // ---- scores: S[r][c] = scale * q[r] . k[c] ----
        float s[VROWS][VCOLS];
#pragma unroll
        for (int i = 0; i < VROWS; ++i)
#pragma unroll
            for (int j = 0; j < VCOLS; ++j) s[i][j] = 0.f;

        // Two dims per shared load: the tiles are bf16, so a 4-byte load
        // brings in a pair.  VLD is even, so every row stays 4-byte aligned.
        for (int d2 = 0; d2 < VHEAD_DIM / 2; ++d2) {
            float2 qv[VROWS];
            float2 kv[VCOLS];
#pragma unroll
            for (int i = 0; i < VROWS; ++i) {
                __nv_bfloat162 q = *((const __nv_bfloat162 *)&Qs[sc_row0 + i][2 * d2]);
                qv[i] = __bfloat1622float2(q);
            }
#pragma unroll
            for (int j = 0; j < VCOLS; ++j) {
                __nv_bfloat162 k = *((const __nv_bfloat162 *)&Ks[sc_col0 + j][2 * d2]);
                kv[j] = __bfloat1622float2(k);
            }
#pragma unroll
            for (int i = 0; i < VROWS; ++i)
#pragma unroll
                for (int j = 0; j < VCOLS; ++j) {
                    s[i][j] += qv[i].x * kv[j].x;
                    s[i][j] += qv[i].y * kv[j].y;
                }
        }

        // ---- online softmax: row max over the tile ----
        float tmax[VROWS];
#pragma unroll
        for (int i = 0; i < VROWS; ++i) {
            float m = -INFINITY;
#pragma unroll
            for (int j = 0; j < VCOLS; ++j) {
                // columns past the end of the segment are -inf, not 0: a 0
                // would win the row max and could make every probability
                // underflow on a short frame.
                float x = (sc_col0 + j < kc) ? s[i][j] * scale : -INFINITY;
                s[i][j] = x;
                m = fmaxf(m, x);
            }
            tmax[i] = m;
        }
        // the 8 threads that share a row are 8 consecutive lanes
#pragma unroll
        for (int off = 1; off < 8; off <<= 1)
#pragma unroll
            for (int i = 0; i < VROWS; ++i)
                tmax[i] = fmaxf(tmax[i], __shfl_xor_sync(0xffffffff, tmax[i], off));

        float new_m[VROWS], corr[VROWS], tsum[VROWS];
#pragma unroll
        for (int i = 0; i < VROWS; ++i) {
            int r = sc_row0 + i;
            new_m[i] = fmaxf(row_m[r], tmax[i]);
            corr[i] = (row_m[r] == -INFINITY) ? 0.f : expf(row_m[r] - new_m[i]);
        }

        // ---- probabilities in place of the scores ----
#pragma unroll
        for (int i = 0; i < VROWS; ++i) {
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < VCOLS; ++j) {
                float p = (sc_col0 + j < kc) ? expf(s[i][j] - new_m[i]) : 0.f;
                s[i][j] = p;
                sum += p;
            }
            tsum[i] = sum;
        }
#pragma unroll
        for (int off = 1; off < 8; off <<= 1)
#pragma unroll
            for (int i = 0; i < VROWS; ++i)
                tsum[i] += __shfl_xor_sync(0xffffffff, tsum[i], off);

        if ((tid % 8) == 0) {
#pragma unroll
            for (int i = 0; i < VROWS; ++i) {
                int r = sc_row0 + i;
                row_c[r] = corr[i];
                row_m[r] = new_m[i];
                row_l[r] = row_l[r] * corr[i] + tsum[i];
            }
        }

        // ---- publish the probabilities ----
#pragma unroll
        for (int i = 0; i < VROWS; ++i)
#pragma unroll
            for (int j = 0; j < VCOLS; ++j)
                Ss[sc_row0 + i][sc_col0 + j] = s[i][j];
        __syncthreads();

        // ---- P.V ----
        for (int i = 0; i < VPROWS; ++i) {
            int r = pd_row0 + i;
            if (r >= nq) continue;
            float c = row_c[r];
#pragma unroll
            for (int j = 0; j < VPDIMS; ++j) acc[i][j] *= c;
        }
        for (int c = 0; c < kc; ++c) {
            float p[VPROWS];
            float vv[VPDIMS];
#pragma unroll
            for (int i = 0; i < VPROWS; ++i) {
                int r = pd_row0 + i;
                p[i] = (r < nq) ? Ss[r][c] : 0.f;
            }
#pragma unroll
            for (int j = 0; j < VPDIMS; ++j)
                vv[j] = to_f(Vs[c][pd_dim0 + j]);
#pragma unroll
            for (int i = 0; i < VPROWS; ++i)
#pragma unroll
                for (int j = 0; j < VPDIMS; ++j) acc[i][j] += p[i] * vv[j];
        }
        __syncthreads();
    }

    // ---- normalise and write ----
    for (int i = 0; i < VPROWS; ++i) {
        int r = pd_row0 + i;
        if (r >= nq) continue;
        float inv = 1.f / row_l[r];
        bf16 *orow = out + (size_t)(q0 + r) * hd + (size_t)head * VHEAD_DIM;
#pragma unroll
        for (int j = 0; j < VPDIMS; ++j) orow[pd_dim0 + j] = to_b(acc[i][j] * inv);
    }
}

extern "C" int ty_vision_attn(const void *q, const void *k, const void *v,
                               const void *cu_seqlens, void *out, int tokens,
                               int heads, int dim, int num_segments,
                               int max_seg_len, int q_col, int q_row,
                               int k_col, int k_row, int v_col, int v_row,
                               float scale, void *stream) {
    if (dim != VHEAD_DIM) {
        fprintf(stderr, "[tenyak] vision attn: head_dim %d != %d\n", dim,
                VHEAD_DIM);
        return -1;
    }
    if (num_segments <= 0 || tokens <= 0) return 0;
    // The grid's x extent is the longest segment; shorter segments exit early.
    // (The segment lengths are known on the host — `cu_seqlens` is device
    // memory and cannot be read here.)
    if (max_seg_len <= 0) max_seg_len = 1;
    dim3 grid((max_seg_len + VBM - 1) / VBM, heads, num_segments);
    k_vision_attn<<<grid, VTHREADS, 0, (cudaStream_t)stream>>>(
        (const bf16 *)q, (const bf16 *)k, (const bf16 *)v,
        (const int *)cu_seqlens, (bf16 *)out, heads, q_col, q_row, k_col, k_row,
        v_col, v_row, scale);
    TY_CHECK(cudaGetLastError());
    return 0;
}
