// tenyak CUDA shim: a thin C ABI over the CUDA runtime + cuBLASLt that the
// Rust host calls. Keeping the C++ here (instead of Rust bindings) means the
// host needs no CUDA headers and no external crates.
//
// Convention used throughout tenyak: tensors are ROW-MAJOR, and a "linear
// layer" is stored like torch: W[out, in]. So the canonical GEMM is
//     C[m, n] = A[m, k] * W[n, k]^T
// which we express to cuBLAS (column-major) as
//     Ct[n, m] = Wt[k, n]^T * At[k, m]
// with transa = T, transb = N, and lda = ldb = k, ldc = n.

#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstring>

#define TY_CHECK(expr)                                                       \
    do {                                                                     \
        cudaError_t _e = (expr);                                             \
        if (_e != cudaSuccess) {                                             \
            fprintf(stderr, "[tenyak] CUDA error %s at %s:%d: %s\n",         \
                    #expr, __FILE__, __LINE__, cudaGetErrorString(_e));      \
            return (int)_e;                                                  \
        }                                                                    \
    } while (0)

// ---------------------------------------------------------------- device info

extern "C" int ty_device_info(char *name, int name_len, int *cc_major,
                              int *cc_minor, size_t *total_mem,
                              int *sm_count) {
    int dev = 0;
    TY_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    TY_CHECK(cudaGetDeviceProperties(&prop, dev));
    snprintf(name, (size_t)name_len, "%s", prop.name);
    *cc_major = prop.major;
    *cc_minor = prop.minor;
    *total_mem = prop.totalGlobalMem;
    *sm_count = prop.multiProcessorCount;
    return 0;
}

extern "C" int ty_malloc(void **p, size_t bytes) {
    TY_CHECK(cudaMalloc(p, bytes));
    return 0;
}
extern "C" int ty_free(void *p) {
    TY_CHECK(cudaFree(p));
    return 0;
}

extern "C" int ty_host_to_device(void *dst, const void *src, size_t bytes) {
    TY_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    return 0;
}
extern "C" int ty_device_to_host(void *dst, const void *src, size_t bytes) {
    TY_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
    return 0;
}
extern "C" int ty_memset(void *dst, int value, size_t bytes) {
    TY_CHECK(cudaMemset(dst, value, bytes));
    return 0;
}

extern "C" int ty_stream_create(void **s) {
    // A *blocking* stream, not cudaStreamNonBlocking: the engine issues its
    // compute here but still uses plain `cudaMemcpy` / `cudaMemset` (the legacy
    // default stream) for host transfers and zeroing.  The legacy stream only
    // serialises against blocking streams, so a non-blocking stream let debug
    // captures read a buffer before the kernel that fills it had run.
    TY_CHECK(cudaStreamCreateWithFlags((cudaStream_t *)s, cudaStreamDefault));
    return 0;
}
extern "C" int ty_stream_destroy(void *s) {
    TY_CHECK(cudaStreamDestroy((cudaStream_t)s));
    return 0;
}
extern "C" int ty_stream_sync(void *s) {
    TY_CHECK(cudaStreamSynchronize((cudaStream_t)s));
    return 0;
}
extern "C" int ty_device_sync(void) { TY_CHECK(cudaDeviceSynchronize()); }

// ------------------------------------------------- zero-copy host mappings

// Page-lock an existing host range (e.g. an mmap'd safetensors shard) and make
// it addressable from the GPU. On GB10 the GPU shares the same LPDDR5x, so a
// registered mapping is true zero-copy: no staging buffer, no duplicate RAM.
// Returns 0 on success, else the CUDA error code.
extern "C" int ty_host_register(void *p, size_t bytes) {
    TY_CHECK(cudaHostRegister(p, bytes, cudaHostRegisterMapped));
    return 0;
}

extern "C" int ty_host_unregister(void *p) {
    TY_CHECK(cudaHostUnregister(p));
    return 0;
}

extern "C" int ty_host_device_ptr(void **dp, void *p) {
    TY_CHECK(cudaHostGetDevicePointer(dp, p, 0));
    return 0;
}

// Pinned staging buffer (for the n-gram rows we pread out of the page cache).
extern "C" int ty_malloc_host(void **p, size_t bytes) {
    TY_CHECK(cudaHostAlloc(p, bytes, cudaHostAllocMapped));
    return 0;
}

extern "C" int ty_free_host(void *p) {
    TY_CHECK(cudaFreeHost(p));
    return 0;
}

extern "C" int ty_memcpy_async(void *dst, const void *src, size_t bytes,
                               int kind, void *stream) {
    TY_CHECK(cudaMemcpyAsync(dst, src, bytes, (cudaMemcpyKind)kind, (cudaStream_t)stream));
    return 0;
}

// ------------------------------------------------------------------- kernels

// Grid-stride reduction used to measure achievable read bandwidth.
__global__ void k_sum_f32(const float *__restrict__ x, float *out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.f;
    for (; i < n; i += stride) acc += x[i];
    atomicAdd(out, acc);
}

extern "C" int ty_sum_f32(const float *x, float *out, size_t n, void *stream) {
    int threads = 256;
    int blocks = 1024;
    k_sum_f32<<<blocks, threads, 0, (cudaStream_t)stream>>>(x, out, n);
    TY_CHECK(cudaGetLastError());
    return 0;
}

__global__ void k_add_f32(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

extern "C" int ty_add_f32(const float *a, const float *b, float *c, int n,
                          void *stream) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    k_add_f32<<<blocks, threads, 0, (cudaStream_t)stream>>>(a, b, c, n);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ------------------------------------------------------------------ cuBLASLt

struct TyLt {
    cublasLtHandle_t handle;
    void *workspace;
    size_t workspace_bytes;
};

extern "C" TyLt *ty_lt_create(size_t workspace_mb) {
    TyLt *lt = new TyLt();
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
    return lt;
}

extern "C" void ty_lt_destroy(TyLt *lt) {
    if (!lt) return;
    cudaFree(lt->workspace);
    cublasLtDestroy(lt->handle);
    delete lt;
}

// C[m,n] = A[m,k] * W[n,k]^T, bf16 in / fp32 accumulate / bf16 out, row-major.
// One forward issues ~360 GEMMs, and the shapes repeat: 80 hyper-connections at
// the same three shapes, 30 DeltaNet in/out projections, 10 QSA blocks at six
// shapes.  Building the descriptor, the three layouts, the preference and
// running the heuristic on every call costs tens of microseconds each, which at
// decode is real: ~240 hyper-connection GEMMs alone are a measurable share of a
// 52 ms step.
//
// So cache the resolved plan per (m, n, k).  The layouts are part of the key
// because they encode m, n and k; the descriptor and preference never vary.
struct LtPlan {
    int m, n, k;
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t la, lb, lc;
    cublasLtMatmulAlgo_t algo;
    bool valid;
};

static constexpr int LT_PLAN_SLOTS = 64;
static LtPlan g_plans[LT_PLAN_SLOTS];
static int g_plan_count = 0;

static LtPlan *lt_find_plan(int m, int n, int k) {
    for (int i = 0; i < g_plan_count; ++i) {
        LtPlan *p = &g_plans[i];
        if (p->m == m && p->n == n && p->k == k) return p;
    }
    return nullptr;
}

extern "C" int ty_lt_gemm_bf16(TyLt *lt, void *stream, const void *A,
                               const void *W, void *C, int m, int n, int k) {
    int status = 0;
    LtPlan *plan = lt_find_plan(m, n, k);

    if (!plan) {
        if (g_plan_count >= LT_PLAN_SLOTS) {
            // More distinct shapes than slots: fall back to the uncached path
            // rather than evicting, which would thrash.
            plan = nullptr;
        } else {
            plan = &g_plans[g_plan_count];
            plan->m = m; plan->n = n; plan->k = k; plan->valid = false;
        }
    }

    if (plan && plan->valid) {
        const float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t ms = cublasLtMatmul(
            lt->handle, plan->op, &alpha, W, plan->la, A, plan->lb, &beta, C,
            plan->lc, C, plan->lc, &plan->algo, lt->workspace,
            lt->workspace_bytes, (cudaStream_t)stream);
        if (ms != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "[tenyak] cublasLtMatmul failed: %d\n", (int)ms);
            return -5;
        }
        return 0;
    }

    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
        CUBLAS_STATUS_SUCCESS)
        return -1;
    cublasOperation_t transa = CUBLAS_OP_T, transb = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transa,
                                   sizeof(transa));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &transb,
                                   sizeof(transb));

    // Column-major views: A_cm is k x m (ld k), W_cm is k x n (ld k),
    // C_cm is n x m (ld n). Result C_cm = W_cm^T * A_cm.
    if (cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, k, n, k) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, k, m, k) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, n, m, n) !=
            CUBLAS_STATUS_SUCCESS) {
        status = -2;
        goto cleanup;
    }
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        status = -3;
        goto cleanup;
    }
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &lt->workspace_bytes, sizeof(lt->workspace_bytes));

    {
        cublasLtMatmulHeuristicResult_t heur[1];
        int returned = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            lt->handle, op, la, lb, lc, lc, pref, 1, heur, &returned);
        if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
            status = -4;
            goto cleanup;
        }
        const float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t ms = cublasLtMatmul(
            lt->handle, op, &alpha, W, la, A, lb, &beta, C, lc, C, lc,
            &heur[0].algo, lt->workspace, lt->workspace_bytes,
            (cudaStream_t)stream);
        if (ms != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "[tenyak] cublasLtMatmul failed: %d\n", (int)ms);
            status = -5;
            goto cleanup;
        }
        if (plan) {
            // Keep the resolved plan; the caller never mutates these handles.
            plan->op = op; plan->la = la; plan->lb = lb; plan->lc = lc;
            plan->algo = heur[0].algo; plan->valid = true;
            ++g_plan_count;
            return 0;
        }
    }

cleanup:
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (op) cublasLtMatmulDescDestroy(op);
    return status;
}
