// Declaration of the coded skinny GEMM's per-M launcher, shared by the
// dispatcher (tenyak_skinny.cu) and the coded shards (tenyak_skinny_coded_s*.cu)
// so a signature drift is a compile or link error.  C++ only: not part of the
// extern "C" surface.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

namespace ty_skinny {
// y[m][n] = x[m][k] . W[n][k]^T with W in the coded layout of tenyak_coded_fmt.h.
// KS is 1 or 2 (the K split the raw kernel uses for this (n, k)); the caller has
// checked `ks` against the raw kernel's, `nblk`, alignment and max M for (M, ks).
template <int M>
cudaError_t launch_coded_m(const void *x, const void *cw, const void *rawtab, int base, int ks,
                           int nblk, void *y, int n, int k, cudaStream_t s);

// Largest M the coded kernel serves for a K split: KS 1 and 2 both pay to M = 16
// (#74, #140).  Above it the dispatcher returns 1 and the caller streams the raw
// copy.  Header-only so the dispatcher and the shards agree.
constexpr int coded_max_m(int /*ks*/) { return 16; }
// Benchmarked limits for the Inkling 768-weight format (#69).
constexpr int coded_inkling_max_m(int ks) { return ks == 1 ? 13 : 8; }
// PIPE (block b+1's loads issued before block b's math): wins at small M on
// the 8k-row shapes, loses badly (registers) above.  Measured: skinnycoded --bench.
constexpr int coded_pipe(int m, int ks) { return ks == 1 && m <= 3 ? 1 : 0; }
}  // namespace ty_skinny
