// Inkling-2-Mini non-MMA (and attention/LM-head) CUDA kernels for sm_121.
//
// Conventions:
//   * Tensors are row-major; activations/weights are __nv_bfloat16 unless noted.
//   * Reductions and nonlinearities run in fp32 and round once on bf16 store.
//   * Multi-sequence batches pack contiguous sequence spans in [0, T) with
//     `seq_ids[t]` (slot index) and `positions[t]` (0-based token position).
//   * All `extern "C" int ty_inkling_*(..., void *stream)` entry points return 0
//     on success (or nonzero CUDA/validation error) and never synchronize.
//
// Shared device helpers and host constants for the five family translation units
// (tenyak_inkling2_{attnres,msggate,attn,head,misc}.cu): each defines PDL_GROUP,
// includes tenyak_api.h, then includes this header.

#pragma once

#include "tenyak_kvq.cuh"
#include "tenyak_pdl.cuh"
#include "ty_common.cuh"
#include "ty_mma.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

__device__ __forceinline__ float to_f(bf16 v) { return ty_to_f(v); }
__device__ __forceinline__ bf16 to_b(float v) { return ty_to_b(v); }

__device__ __forceinline__ float warp_sum(float v) { return ty_warp_sum(v); }

__device__ __forceinline__ float block_sum(float v, float *sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < nw) ? sh[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) sh[32] = x;
    }
    __syncthreads();
    float r = sh[32];
    __syncthreads();
    return r;
}

__device__ __forceinline__ void ty_ldm4(uint32_t (&r)[4], const bf16 *p) {
    ty_ldmatrix_x4(r[0], r[1], r[2], r[3], p);
}

constexpr int BSN_NW = 8;            // warps in the 256-thread blocks these kernels launch with
constexpr int BSN_LD = BSN_NW + 1;   // odd row stride of the per-warp partials: no bank conflicts

// Block-wide sum of N values at once: v[j] = block_sum(v[j]) for every j.  `sh` holds
// N * BSN_LD floats and `res` N floats, both used for this call only (a later call takes its own
// buffers, so no barrier separates a read of one call from the writes of the next).
template <int N, bool NEG>
__device__ __forceinline__ void block_sum_n(float (&v)[N], float *sh, float *res) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float x = warp_sum(v[j]);
        if (lane == 0) sh[j * BSN_LD + warp] = x;
    }
    __syncthreads();
    for (int j = warp; j < N; j += BSN_NW) {
        float x = 0.0f;
        // NEG: lanes 1 and 2 swap places.  (A reversed lane order would be the same tree: l -> 7 - l
        // is l ^ 7, and the xor butterfly maps onto itself.)
        if (lane < BSN_NW) x = sh[j * BSN_LD + (NEG ? (lane == 1 ? 2 : (lane == 2 ? 1 : lane)) : lane)];
        x = warp_sum(x);
        if (lane == 0) res[j] = x;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < N; ++j) v[j] = res[j];
}

// Elements per thread of the rows these kernels take (H <= 256 * RE); a longer row runs the _ref
// kernel, as does anything the templates do not cover.
constexpr int LOOPK_RE_LO = 9;    // H <= 2304: Inkling-2-Mini (H = 2304)
constexpr int LOOPK_RE_HI = 10;   // H <= 2560

constexpr int ATTN_DEC_WARPS = 4;
constexpr int ATTN_DEC_THREADS = ATTN_DEC_WARPS * 32;

}  // namespace

// The KV cache arguments every attention launcher takes: `kv_fmt` (0 bf16, 1 fp8: the
// Rust KvDtype::code) and `kv_slot_bytes`, the byte stride between slots (used only when
// ring_cap == 0).  Returns the stride in the kernels' storage unit (bf16 elements, fp8
// bytes) or -1 when the arguments are refused: an unknown format; fp8 on a ring (SWA
// never reads a quantised stride), with null cache pointers, with hd not a multiple of
// 32, or with a slot stride / pointers not 4-byte aligned (the row scale is a float);
// bf16 with an odd slot stride (it would silently truncate).
static inline int64_t kv_stride_units(int kv_fmt, int64_t kv_slot_bytes, int ring_cap, int hd,
                                      const void *kv_k, const void *kv_v) {
    if (ring_cap < 0) return -1;
    if (kv_fmt == KVQ_FP8) {
        if (ring_cap > 0 || kv_k == nullptr || kv_v == nullptr || hd % 32 != 0) return -1;
        if ((kv_slot_bytes & 3) != 0 || (((uintptr_t)kv_k | (uintptr_t)kv_v) & 3) != 0) return -1;
        return kv_slot_bytes;
    }
    if (kv_fmt != KVQ_BF16) return -1;
    if (ring_cap == 0 && (kv_slot_bytes & 1) != 0) return -1;
    return kv_slot_bytes / 2;
}

