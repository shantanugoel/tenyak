// Declaration of the skinny GEMM's per-M launcher, shared by the dispatcher
// (tenyak_skinny.cu) and the shard header (tenyak_skinny.cuh) so a signature
// drift between them is a compile or link error.  C++ only: it is not part of
// the extern "C" surface.
#pragma once
#include <cuda_runtime.h>

namespace ty_skinny {
// The tiling's K split for an (n, k) GEMM, given the TENYAK_SKINNY_BIG_N threshold: how many slices of K
// a block's warps sum in slice order.  launch_m (tenyak_skinny.cuh) and the coded GEMM's dispatcher
// (tenyak_skinny.cu) both use it, so a coded matrix is only served when it was packed for the split the
// raw kernel would use.
constexpr int SKINNY_KS2_MIN_N = 192 * 4;
constexpr int skinny_ks_for(int n, int k, int big_n) {
    return n >= big_n ? 1 : (n >= SKINNY_KS2_MIN_N || k < 1024) ? 2 : 4;
}

template <bool IsFp8, int M>
cudaError_t launch_m(const void *x, const void *w, float scale, void *y, int n, int k,
                     cudaStream_t s, int big_n, int big_w);
}  // namespace ty_skinny
