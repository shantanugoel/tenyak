// Shared PTX tensor-core (m16n8k16 bf16), ldmatrix, and cp.async helpers.
#pragma once

#include <stdint.h>

static __device__ __forceinline__ void ty_mma_m16n8k16_bf16(float *d, const uint32_t *a,
                                                            uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void ty_ldmatrix_x4(uint32_t &r0, uint32_t &r1,
                                                      uint32_t &r2, uint32_t &r3,
                                                      const void *smem_ptr) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}

static __device__ __forceinline__ void ty_ldmatrix_x4_trans(uint32_t &r0, uint32_t &r1,
                                                            uint32_t &r2, uint32_t &r3,
                                                            const void *smem_ptr) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}

static __device__ __forceinline__ void ty_cp_async_16(void *smem_dst, const void *gmem_src,
                                                      bool valid) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(gmem_src),
                 "r"(valid ? 16 : 0));
}

static __device__ __forceinline__ void ty_cp_async_4(void *smem_dst, const void *gmem_src,
                                                     bool valid) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(d), "l"(gmem_src),
                 "r"(valid ? 4 : 0));
}

static __device__ __forceinline__ void ty_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
static __device__ __forceinline__ void ty_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
