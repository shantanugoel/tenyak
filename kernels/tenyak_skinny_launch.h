// Declaration of the skinny GEMM's per-M launcher, shared by the dispatcher
// (tenyak_skinny.cu) and the shard header (tenyak_skinny.cuh) so a signature
// drift between them is a compile or link error.  C++ only: it is not part of
// the extern "C" surface.
#pragma once
#include <cuda_runtime.h>

namespace ty_skinny {
template <bool IsFp8, int M>
cudaError_t launch_m(const void *x, const void *w, float scale, void *y, int n, int k,
                     cudaStream_t s, int big_n, int big_w);
}  // namespace ty_skinny
