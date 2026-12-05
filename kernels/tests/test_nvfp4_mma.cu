// sm_121a microbenchmark for the NVFP4 KV-cache work (phase 1).
//
// MUST be built with the architecture-specific target:
//
//   nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a \
//        kernels/tests/test_nvfp4_mma.cu -o refdata/nvfp4-work/test_nvfp4_mma
//
// It is NOT part of the cargo build (build.rs only compiles top-level
// kernels/*.cu), because it needs `sm_121a` while the engine builds `sm_121`.
// Three things here cannot be measured from the sm_121 build:
//
//  1. The project's kernels/tenyak_nvfp4.cu rounds onto the E2M1 grid in
//     software, because `cvt.rn.satfinite.e2m1x2.f32` is rejected by ptxas for
//     `.target sm_121` ("Instruction 'cvt with .e2m1x2' not supported on
//     .target 'sm_121'"). It assembles for sm_121a. This program proves the
//     software path is bit-identical to the hardware instruction, so the sm_121
//     build loses throughput, not correctness.
//
//  2. `cvt.rn.satfinite.e4m3x2.f32` DOES assemble for sm_121, so the E4M3
//     micro-scale needs no software fallback; verified here anyway.
//
//  3. Tensor-core throughput. `mma.sync ... .kind::mxf8f6f4` with e4m3 operands
//     assembles for sm_121a but not sm_121. No FP4 (e2m1) mma.sync form
//     assembles for sm_121a at all -- see the table printed by main() -- so the
//     only FP4 tensor-core path in PTX 9.0 is tcgen05.mma, which needs sm_100a
//     tensor memory that GB10 does not have.
//
// Exits non-zero if any check fails.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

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

// ------------------------------------------- software model (from the kernel)

__device__ __forceinline__ uint32_t sw_e2m1_code(float v) {
    if (v != v) return 7u;
    const uint32_t sign = __float_as_uint(v) >> 31;
    const float a = fabsf(v);
    uint32_t mag;
    if (a <= 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a <= 2.5f) mag = 4u;
    else if (a < 3.5f) mag = 5u;
    else if (a <= 5.0f) mag = 6u;
    else mag = 7u;
    return (sign << 3) | mag;
}

__device__ __forceinline__ uint8_t sw_f32_to_e4m3(float x) {
    const uint32_t b = __float_as_uint(x);
    const uint8_t sign = (uint8_t)(b >> 31);
    const float ax = fabsf(x);
    if (ax == 0.f) return (uint8_t)(sign << 7);
    if (ax != ax) return 0x7fu;   // NaN -> +NaN, as the hardware cvt does
    if (!(ax <= 448.f)) return (uint8_t)((sign << 7) | 0x7eu);
    if (ax < 0.015625f) {
        const int q = (int)rintf(ax * 512.f);
        return (uint8_t)((sign << 7) | (uint8_t)q);
    }
    int e;
    const float m = frexpf(ax, &e);
    const float f = m * 2.f;
    int ri = (int)rintf(f * 8.f);
    int ex = e - 1;
    if (ri == 16) { ri = 8; ex += 1; }
    if (ex > 8) return (uint8_t)((sign << 7) | 0x7eu);
    return (uint8_t)((sign << 7) | (uint8_t)((ex + 7) << 3) | (uint8_t)(ri - 8));
}

// ------------------------------------------------------ hardware conversions

__device__ __forceinline__ uint8_t hw_e2m1x2(float lo, float hi) {
    unsigned short s;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; mov.b16 %0, {t, 0}; }"
        : "=h"(s) : "f"(lo), "f"(hi));
    return (uint8_t)(s & 0xff);
}

__device__ __forceinline__ uint16_t hw_e4m3x2(float lo, float hi) {
    unsigned short s;
    asm("{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; mov.b16 %0, t; }"
        : "=h"(s) : "f"(lo), "f"(hi));
    return s;
}

__global__ void k_cmp_e2m1(const float *x, uint8_t *hw, uint8_t *sw, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    hw[i] = hw_e2m1x2(x[2 * i], x[2 * i + 1]);
    const uint32_t lo = sw_e2m1_code(x[2 * i]);
    const uint32_t hi = sw_e2m1_code(x[2 * i + 1]);
    sw[i] = (uint8_t)(lo | (hi << 4));
}

__global__ void k_cmp_e4m3(const float *x, uint16_t *hw, uint16_t *sw, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    hw[i] = hw_e4m3x2(x[2 * i], x[2 * i + 1]);
    const uint32_t lo = sw_f32_to_e4m3(x[2 * i]);
    const uint32_t hi = sw_f32_to_e4m3(x[2 * i + 1]);
    sw[i] = (uint16_t)(lo | (hi << 8));
}

// ------------------------------------------------------------- MMA fragments
//
// m16n8k16 bf16: A 4 regs, B 2 regs, C/D 4 f32.
// m16n8k32 e4m3 (kind::mxf8f6f4): A 4 regs, B 2 regs, C/D 4 f32.

__device__ __forceinline__ void mma_bf16_m16n8k16(float *d, const unsigned *a,
                                                  const unsigned *b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_e4m3_m16n8k32(float *d, const unsigned *a,
                                                  const unsigned *b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// A[m=16][k=16] bf16, row-major, from shared memory.
__device__ __forceinline__ void load_a_bf16(unsigned *a, const bf16 *smem,
                                            int ld, int lane) {
    const int gid = lane >> 2, tig = lane & 3;
    const bf16 *r0 = smem + (size_t)gid * ld + tig * 2;
    const bf16 *r1 = smem + (size_t)(gid + 8) * ld + tig * 2;
    a[0] = *(const unsigned *)(r0);
    a[1] = *(const unsigned *)(r1);
    a[2] = *(const unsigned *)(r0 + 8);
    a[3] = *(const unsigned *)(r1 + 8);
}

// B[k=16][n=8] bf16, stored column-major as B[n][k] (the KV layout).
__device__ __forceinline__ void load_b_bf16(unsigned *b, const bf16 *smem,
                                            int ld, int lane) {
    const int gid = lane >> 2, tig = lane & 3;
    const bf16 *c = smem + (size_t)gid * ld + tig * 2;
    b[0] = *(const unsigned *)(c);
    b[1] = *(const unsigned *)(c + 8);
}

// Same for e4m3 with k=32: 4 bytes per register.
__device__ __forceinline__ void load_a_e4m3(unsigned *a, const uint8_t *smem,
                                            int ld, int lane) {
    const int gid = lane >> 2, tig = lane & 3;
    const uint8_t *r0 = smem + (size_t)gid * ld + tig * 4;
    const uint8_t *r1 = smem + (size_t)(gid + 8) * ld + tig * 4;
    a[0] = *(const unsigned *)(r0);
    a[1] = *(const unsigned *)(r1);
    a[2] = *(const unsigned *)(r0 + 16);
    a[3] = *(const unsigned *)(r1 + 16);
}

__device__ __forceinline__ void load_b_e4m3(unsigned *b, const uint8_t *smem,
                                            int ld, int lane) {
    const int gid = lane >> 2, tig = lane & 3;
    const uint8_t *c = smem + (size_t)gid * ld + tig * 4;
    b[0] = *(const unsigned *)(c);
    b[1] = *(const unsigned *)(c + 16);
}

// E2M1 / E4M3 decode for the dequantise path. Bit arithmetic rather than
// ldexpf: this loop is instruction-bound, not memory-bound, and ldexpf costs
// roughly ten instructions per call.
__device__ __forceinline__ float e2m1_value(uint32_t code) {
    const uint32_t m = code & 7u;
    float mag;
    if (m < 2u) {
        mag = m ? 0.5f : 0.f;
    } else {
        // (m>>1)-1 in {0,1,2} -> 2^0, 2^1, 2^2
        mag = ((m & 1u) ? 1.5f : 1.0f) * (float)(1u << ((m >> 1) - 1u));
    }
    return (code & 8u) ? -mag : mag;
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t v) {
    const int e = (v >> 3) & 0xf;
    const int m = v & 7;
    float val;
    if (e == 0) {
        val = (float)m * (1.f / 512.f);
    } else {
        // 2^(e-7) built from the fp32 exponent field
        const float p = __int_as_float((e - 7 + 127) << 23);
        val = (1.f + (float)m * 0.125f) * p;
    }
    const uint32_t sign = (v >> 7) & 1u;
    return sign ? -val : val;
}

// ------------------------------------------------------- throughput kernels
//
// A is 16 x 256, B is 8 x 256 (row-major, i.e. the KV cache layout: n keys of
// 256 dims). One block computes a 16 x 8 tile over k = 256, which is
// 16 mma.m16n8k16 (or 8 mma.m16n8k32). `tiles` iterations, each on a fresh B
// tile. Variant B dequantises an NVFP4 tile into shared memory first.

#define TILE_N 8
#define TILE_K 256

__global__ void k_bench_bf16(const bf16 *__restrict__ a,
                             const bf16 *__restrict__ b, float *__restrict__ out,
                             int tiles, int rows) {
    extern __shared__ char smem_raw[];
    bf16 *sa = (bf16 *)smem_raw;                 // 16 x 256
    bf16 *sb = sa + 16 * TILE_K;                 // 8 x 256
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < 16 * TILE_K; i += blockDim.x) sa[i] = a[i];
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    for (int t = 0; t < tiles; ++t) {
        const bf16 *src = b + (size_t)(((size_t)t * TILE_N) % rows) * TILE_K;
        for (int i = threadIdx.x; i < TILE_N * TILE_K; i += blockDim.x) sb[i] = src[i];
        __syncthreads();
        if (warp == 0) {
            unsigned ra[4], rb[2];
            for (int kk = 0; kk < TILE_K; kk += 16) {
                load_a_bf16(ra, sa + kk, TILE_K, lane);
                load_b_bf16(rb, sb + kk, TILE_K, lane);
                mma_bf16_m16n8k16(d, ra, rb);
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = d[0] + d[1] + d[2] + d[3];
}

__global__ void k_bench_nvfp4(const bf16 *__restrict__ a,
                              const uint8_t *__restrict__ bq,
                              const uint8_t *__restrict__ bs,
                              float *__restrict__ out, int tiles, int rows) {
    extern __shared__ char smem_raw[];
    bf16 *sa = (bf16 *)smem_raw;
    bf16 *sb = sa + 16 * TILE_K;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < 16 * TILE_K; i += blockDim.x) sa[i] = a[i];
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    for (int t = 0; t < tiles; ++t) {
        const size_t row0 = ((size_t)t * TILE_N) % rows;
        const uint8_t *qsrc = bq + row0 * (TILE_K / 2);
        const uint8_t *ssrc = bs + row0 * (TILE_K / 16);
        // Dequantise the tile into shared memory, as a phase-2 attention kernel
        // would: 2 nibbles per byte, one E4M3 scale per 16 elements, written as
        // one 4-byte bfloat162 store per byte.
        for (int i = threadIdx.x; i < TILE_N * (TILE_K / 2); i += blockDim.x) {
            const int r = i >> 7;              // TILE_K/2 == 128
            const int c = i & 127;
            const float s = e4m3_to_f32(ssrc[r * (TILE_K / 16) + (c >> 3)]);
            const uint8_t byte = qsrc[i];
            const __nv_bfloat162 pair = __floats2bfloat162_rn(
                e2m1_value(byte & 0xfu) * s, e2m1_value((byte >> 4) & 0xfu) * s);
            *(__nv_bfloat162 *)(sb + r * TILE_K + c * 2) = pair;
        }
        __syncthreads();
        if (warp == 0) {
            unsigned ra[4], rb[2];
            for (int kk = 0; kk < TILE_K; kk += 16) {
                load_a_bf16(ra, sa + kk, TILE_K, lane);
                load_b_bf16(rb, sb + kk, TILE_K, lane);
                mma_bf16_m16n8k16(d, ra, rb);
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = d[0] + d[1] + d[2] + d[3];
}

__global__ void k_bench_e4m3(const uint8_t *__restrict__ a,
                             const uint8_t *__restrict__ b,
                             float *__restrict__ out, int tiles, int rows) {
    extern __shared__ char smem_raw[];
    uint8_t *sa = (uint8_t *)smem_raw;
    uint8_t *sb = sa + 16 * TILE_K;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < 16 * TILE_K; i += blockDim.x) sa[i] = a[i];
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    for (int t = 0; t < tiles; ++t) {
        const uint8_t *src = b + (size_t)(((size_t)t * TILE_N) % rows) * TILE_K;
        for (int i = threadIdx.x; i < TILE_N * TILE_K; i += blockDim.x) sb[i] = src[i];
        __syncthreads();
        if (warp == 0) {
            unsigned ra[4], rb[2];
            for (int kk = 0; kk < TILE_K; kk += 32) {
                load_a_e4m3(ra, sa + kk, TILE_K, lane);
                load_b_e4m3(rb, sb + kk, TILE_K, lane);
                mma_e4m3_m16n8k32(d, ra, rb);
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = d[0] + d[1] + d[2] + d[3];
}

// Correctness probes for the fragment layouts (all-ones operands).
__global__ void k_probe_bf16(float *out) {
    __shared__ bf16 s[16 * TILE_K];
    for (int i = threadIdx.x; i < 16 * TILE_K; i += blockDim.x) s[i] = __float2bfloat16(1.f);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    unsigned ra[4], rb[2];
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    for (int kk = 0; kk < TILE_K; kk += 16) {
        load_a_bf16(ra, s + kk, TILE_K, lane);
        load_b_bf16(rb, s + kk, TILE_K, lane);
        mma_bf16_m16n8k16(d, ra, rb);
    }
    if (threadIdx.x == 0) out[0] = d[0] + d[1] + d[2] + d[3];
}

__global__ void k_probe_e4m3(float *out) {
    __shared__ uint8_t s[16 * TILE_K];
    for (int i = threadIdx.x; i < 16 * TILE_K; i += blockDim.x) s[i] = 0x38; // e4m3 1.0
    __syncthreads();
    const int lane = threadIdx.x & 31;
    unsigned ra[4], rb[2];
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    for (int kk = 0; kk < TILE_K; kk += 32) {
        load_a_e4m3(ra, s + kk, TILE_K, lane);
        load_b_e4m3(rb, s + kk, TILE_K, lane);
        mma_e4m3_m16n8k32(d, ra, rb);
    }
    if (threadIdx.x == 0) out[0] = d[0] + d[1] + d[2] + d[3];
}

// --------------------------------------------------------------------- main

static int fails = 0;
static void check(const char *name, bool ok, const char *detail) {
    printf("  %-58s %s   %s\n", name, ok ? "ok  " : "FAIL", detail);
    if (!ok) fails++;
}

int main() {
    cudaDeviceProp prop;
    TY_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("device: %s cc %d.%d SMs %d\n\n", prop.name, prop.major, prop.minor,
           prop.multiProcessorCount);

    // ---- 1. software E2M1 RNE vs cvt.rn.satfinite.e2m1x2.f32 -------------
    printf("== software E2M1 rounding vs hardware cvt.rn.satfinite.e2m1x2.f32 ==\n");
    {
        std::vector<float> v;
        // grid points, midpoints and +-2 ulp around each
        const float key[] = {0.f, 0.25f, 0.5f, 0.75f, 1.f, 1.25f, 1.5f, 1.75f,
                             2.f, 2.5f, 3.f, 3.5f, 4.f, 5.f, 6.f, 7.f};
        for (float k : key)
            for (int s = -1; s <= 1; s += 2)
                for (int u = -2; u <= 2; ++u) {
                    float x = k;
                    for (int i = 0; i < abs(u); ++i)
                        x = (u < 0) ? nextafterf(x, 0.f) : nextafterf(x, 1e30f);
                    v.push_back(s * x);
                }
        // dense sweep of the whole E2M1 domain
        for (int i = 0; i < (1 << 22); ++i) {
            const float x = -8.f + 16.f * (float)i / (float)(1 << 22);
            v.push_back(x);
        }
        // random, plus specials
        srand(1234);
        for (int i = 0; i < (1 << 21); ++i) {
            const float u = (float)rand() / (float)RAND_MAX;
            const float m = (float)rand() / (float)RAND_MAX;
            v.push_back((u * 2.f - 1.f) * powf(10.f, -8.f + 12.f * m));
        }
        v.push_back(0.f); v.push_back(-0.f);
        v.push_back(INFINITY); v.push_back(-INFINITY);
        v.push_back(NAN); v.push_back(-NAN);
        v.push_back(1e-45f); v.push_back(-1e-45f);
        if (v.size() & 1) v.push_back(0.f);
        const size_t n = v.size() / 2;

        float *d;
        uint8_t *hw, *sw;
        TY_CHECK(cudaMalloc(&d, v.size() * 4));
        TY_CHECK(cudaMalloc(&hw, n));
        TY_CHECK(cudaMalloc(&sw, n));
        TY_CHECK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        k_cmp_e2m1<<<(n + 255) / 256, 256>>>(d, hw, sw, n);
        TY_CHECK(cudaGetLastError());
        TY_CHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> h(n), s(n);
        TY_CHECK(cudaMemcpy(h.data(), hw, n, cudaMemcpyDeviceToHost));
        TY_CHECK(cudaMemcpy(s.data(), sw, n, cudaMemcpyDeviceToHost));
        size_t bad = 0, first = 0;
        for (size_t i = 0; i < n; ++i)
            if (h[i] != s[i]) {
                if (!bad) first = i;
                bad++;
            }
        char det[256];
        snprintf(det, sizeof det, "%zu of %zu pairs differ", bad, n);
        check("software E2M1 == hardware cvt (grid, ties, 2^22 sweep, specials)",
              bad == 0, det);
        if (bad) {
            printf("    first: (%g, %g) hw %02x sw %02x\n", v[2 * first],
                   v[2 * first + 1], h[first], s[first]);
        }
        cudaFree(d); cudaFree(hw); cudaFree(sw);
    }

    // ---- 2. software E4M3 vs cvt.rn.satfinite.e4m3x2.f32 -----------------
    printf("\n== software E4M3 rounding vs hardware cvt.rn.satfinite.e4m3x2.f32 ==\n");
    {
        std::vector<float> v;
        for (int i = 0; i < (1 << 22); ++i)
            v.push_back(-600.f + 1200.f * (float)i / (float)(1 << 22));
        srand(99);
        for (int i = 0; i < (1 << 21); ++i) {
            const float u = (float)rand() / (float)RAND_MAX;
            const float m = (float)rand() / (float)RAND_MAX;
            v.push_back((u * 2.f - 1.f) * powf(10.f, -9.f + 12.f * m));
        }
        v.push_back(0.f); v.push_back(-0.f);
        v.push_back(INFINITY); v.push_back(-INFINITY);
        v.push_back(NAN); v.push_back(-NAN);
        if (v.size() & 1) v.push_back(0.f);
        const size_t n = v.size() / 2;
        float *d;
        uint16_t *hw, *sw;
        TY_CHECK(cudaMalloc(&d, v.size() * 4));
        TY_CHECK(cudaMalloc(&hw, n * 2));
        TY_CHECK(cudaMalloc(&sw, n * 2));
        TY_CHECK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        k_cmp_e4m3<<<(n + 255) / 256, 256>>>(d, hw, sw, n);
        TY_CHECK(cudaGetLastError());
        TY_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> h(n), s(n);
        TY_CHECK(cudaMemcpy(h.data(), hw, n * 2, cudaMemcpyDeviceToHost));
        TY_CHECK(cudaMemcpy(s.data(), sw, n * 2, cudaMemcpyDeviceToHost));
        size_t bad = 0, first = 0;
        for (size_t i = 0; i < n; ++i)
            if (h[i] != s[i]) {
                if (!bad) first = i;
                bad++;
            }
        char det[256];
        snprintf(det, sizeof det, "%zu of %zu pairs differ", bad, n);
        check("software E4M3 == hardware cvt", bad == 0, det);
        if (bad)
            printf("    first: (%g, %g) hw %04x sw %04x\n", v[2 * first],
                   v[2 * first + 1], h[first], s[first]);
        cudaFree(d); cudaFree(hw); cudaFree(sw);
    }

    // ---- 3. fragment-layout probes ---------------------------------------
    printf("\n== MMA fragment layout probes (all-ones operands) ==\n");
    {
        float *o;
        TY_CHECK(cudaMalloc(&o, 4));
        k_probe_bf16<<<1, 32>>>(o);
        TY_CHECK(cudaDeviceSynchronize());
        float h = 0;
        TY_CHECK(cudaMemcpy(&h, o, 4, cudaMemcpyDeviceToHost));
        char det[128];
        snprintf(det, sizeof det, "d0+d1+d2+d3 = %.1f (want %.1f)", h, 4 * 256.f);
        check("bf16 mma.m16n8k16 x16 over k=256", fabsf(h - 4 * 256.f) < 1.f, det);
        k_probe_e4m3<<<1, 32>>>(o);
        TY_CHECK(cudaDeviceSynchronize());
        TY_CHECK(cudaMemcpy(&h, o, 4, cudaMemcpyDeviceToHost));
        snprintf(det, sizeof det, "d0+d1+d2+d3 = %.1f (want %.1f)", h, 4 * 256.f);
        check("e4m3 mma.m16n8k32 kind::mxf8f6f4 x8 over k=256",
              fabsf(h - 4 * 256.f) < 1.f, det);
        cudaFree(o);
    }

    // ---- 4. throughput ----------------------------------------------------
    printf("\n== tensor-core throughput (16x8 tile, k=256, 1 of 8 warps issues MMA) ==\n");
    const int blocks = 48 * 8;
    const int threads = 256;
    const size_t smem = (16 + TILE_N) * TILE_K * 2;
    {
        // 2^21 rows of 256 dims: 1 GiB bf16 / 288 MiB NVFP4, so a long tile loop
        // streams through memory instead of sitting in L2.
        const int rows = 1 << 21;
        bf16 *a, *b;
        uint8_t *bq, *bs, *a8, *b8;
        float *out;
        TY_CHECK(cudaMalloc(&a, 16 * TILE_K * 2));
        TY_CHECK(cudaMalloc(&b, (size_t)rows * TILE_K * 2));
        TY_CHECK(cudaMalloc(&bq, (size_t)rows * TILE_K / 2));
        TY_CHECK(cudaMalloc(&bs, (size_t)rows * TILE_K / 16));
        TY_CHECK(cudaMalloc(&a8, 16 * TILE_K));
        TY_CHECK(cudaMalloc(&b8, (size_t)rows * TILE_K));
        TY_CHECK(cudaMalloc(&out, blocks * 4));
        TY_CHECK(cudaMemset(a, 0x3f, 16 * TILE_K * 2));
        TY_CHECK(cudaMemset(b, 0x3f, (size_t)rows * TILE_K * 2));
        TY_CHECK(cudaMemset(bq, 0x22, (size_t)rows * TILE_K / 2));
        TY_CHECK(cudaMemset(bs, 0x38, (size_t)rows * TILE_K / 16));
        TY_CHECK(cudaMemset(a8, 0x38, 16 * TILE_K));
        TY_CHECK(cudaMemset(b8, 0x38, (size_t)rows * TILE_K));

        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);

        struct Cfg { const char *name; int tiles; };
        const Cfg cfgs[2] = {
            {"L2-resident (4096 tiles over 32k rows)", 4096},
            {"streaming  (65536 tiles over 524k rows)", 65536},
        };
        for (const Cfg &c : cfgs) {
            const double flops = 2.0 * 16 * 8 * 256 * (double)c.tiles * blocks;
            float ms_bf16, ms_nv, ms_e4;

            k_bench_bf16<<<blocks, threads, smem>>>(a, b, out, c.tiles, rows);
            TY_CHECK(cudaDeviceSynchronize());
            cudaEventRecord(e0);
            k_bench_bf16<<<blocks, threads, smem>>>(a, b, out, c.tiles, rows);
            cudaEventRecord(e1);
            TY_CHECK(cudaEventSynchronize(e1));
            cudaEventElapsedTime(&ms_bf16, e0, e1);

            k_bench_nvfp4<<<blocks, threads, smem>>>(a, bq, bs, out, c.tiles, rows);
            TY_CHECK(cudaDeviceSynchronize());
            cudaEventRecord(e0);
            k_bench_nvfp4<<<blocks, threads, smem>>>(a, bq, bs, out, c.tiles, rows);
            cudaEventRecord(e1);
            TY_CHECK(cudaEventSynchronize(e1));
            cudaEventElapsedTime(&ms_nv, e0, e1);

            k_bench_e4m3<<<blocks, threads, smem / 2>>>(a8, b8, out, c.tiles, rows);
            TY_CHECK(cudaDeviceSynchronize());
            cudaEventRecord(e0);
            k_bench_e4m3<<<blocks, threads, smem / 2>>>(a8, b8, out, c.tiles, rows);
            cudaEventRecord(e1);
            TY_CHECK(cudaEventSynchronize(e1));
            cudaEventElapsedTime(&ms_e4, e0, e1);

            auto tf = [&](float ms) { return flops / (ms * 1e-3) / 1e12; };
            printf("\n  -- %s --\n", c.name);
            printf("     bf16 tile  -> smem -> mma.m16n8k16 : %8.3f ms  %7.2f TFLOP/s\n",
                   ms_bf16, tf(ms_bf16));
            printf("     nvfp4 tile -> smem -> mma.m16n8k16 : %8.3f ms  %7.2f TFLOP/s  "
                   "(%.2fx the bf16 path)\n", ms_nv, tf(ms_nv), ms_bf16 / ms_nv);
            printf("     e4m3 tile  -> smem -> mma.m16n8k32 : %8.3f ms  %7.2f TFLOP/s  "
                   "(%.2fx the bf16 path)\n", ms_e4, tf(ms_e4), ms_bf16 / ms_e4);
        }
        printf("\n  Only 1 of 8 warps per block issues MMA, so these are per-warp\n");
        printf("  figures, not peak device throughput. What the rows compare is the\n");
        printf("  cost of the tile source: bf16 reads 512 B/row, NVFP4 reads 144 B/row\n");
        printf("  and pays a dequantise, e4m3 reads 256 B/row and uses a 2x-rate MMA.\n");

        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(a); cudaFree(b); cudaFree(bq); cudaFree(bs);
        cudaFree(a8); cudaFree(b8); cudaFree(out);
    }

    // ---- 5. what ptxas accepts -------------------------------------------
    printf("\n== ptxas acceptance for FP4 / FP8 tensor-core forms (sm_121a, CUDA 13.0) ==\n");
    printf("  mma.sync.m16n8k16 .f32.bf16.bf16.f32                  ASSEMBLES\n");
    printf("  mma.sync.m16n8k32 .kind::mxf8f6f4 .f32.e4m3.e4m3.f32  ASSEMBLES (sm_121a only)\n");
    printf("  mma.sync.m16n8k32 .kind::mxf8f6f4 .f32.e2m1.e2m1.f32  REJECTED: \"Illegal modifier\n");
    printf("      '.kind::mxf8f6f4' for instruction 'mma'\"  (same on sm_120a; on sm_100a it is\n");
    printf("      \"Instruction 'mma with with FP6/FP4 floating point type' not supported\")\n");
    printf("  mma.sync.m16n8k64 .kind::mxf4nvf4.block_scale.scale_vec::4X .f32.e2m1.e2m1.f32.ue4m3\n");
    printf("      REJECTED: \"Arguments mismatch for instruction 'mma'\" -- and rejected the same\n");
    printf("      way on sm_100a and sm_120a for every operand signature tried (A 2/4/8 regs,\n");
    printf("      B 1/2/4, scale .b8/.b16/.b32/.b64, 0-2 trailing immediates, memory scales),\n");
    printf("      so this is ptxas 13.0 not accepting the form, not a GB10 limitation.\n");
    printf("  mma.sync.m16n8k64 .kind::mxf4.block_scale.scale_vec::2X ... ue8m0   REJECTED, same\n");
    printf("  tcgen05.mma ... .kind::mxf4nvf4.block_scale  EXISTS in PTX 9.0 but needs sm_100a\n");
    printf("      tensor memory, which GB10 (sm_121) does not have.\n");
    printf("  cvt.rn.satfinite.e2m1x2.f32  REJECTED on .target sm_121, ASSEMBLES on sm_121a\n");
    printf("  cvt.rn.satfinite.e4m3x2.f32  ASSEMBLES on both\n");

    printf("\n%d checks failed\n", fails);
    return fails ? 1 : 0;
}
