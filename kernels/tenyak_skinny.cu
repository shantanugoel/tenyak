// Skinny GEMM dispatcher: the extern "C" entry points (raw bf16, raw fp8, coded bf16).  The kernels live
// in tenyak_skinny.cuh and are compiled in 8 shards (tenyak_skinny_s0..s7.cu,
// M = i+1 and 16-i each) so a full rebuild is not one 35 s translation unit.
// See tenyak_skinny.cuh for what the kernel does.  The coded-weight GEMM (#60)
// lives in tenyak_skinny_coded.cuh, compiled in 4 shards (tenyak_skinny_coded_s*.cu).

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>

#include "tenyak_api.h"
#include "tenyak_coded_fmt.h"
#include "tenyak_skinny_coded_launch.h"
#include "tenyak_skinny_launch.h"

// The exactness window must fit the kernels' row capacity: dispatch_skinny's switch and
// launch_coded_m<1..16> below (a template capacity, not a crossover knob).
static_assert(TY_ROW_INVARIANT_MAX_T <= 16, "the skinny kernels are instantiated for M = 1..16");

namespace {

constexpr int SKINNY_BIG_N_DEFAULT = 3072;
// Warps per block on the large-n tiling; the coded kernel's layout has only this one (41234fa).
constexpr int SKINNY_BIG_W = 4;

// -1 is the production default; a positive integer is the threshold; anything else is invalid.
static int skinny_resolve_big_n(int big_n) {
    if (big_n == -1) return SKINNY_BIG_N_DEFAULT;
    return big_n >= 1 ? big_n : -1;
}

static int skinny_ks_ran_bit(int ks) {
    return ks == 1 ? TY_SKINNY_RAN_KS1 : ks == 2 ? TY_SKINNY_RAN_KS2 : TY_SKINNY_RAN_KS4;
}

template <bool IsFp8>
int dispatch_skinny(const void *x, const void *w, float scale, void *y, int m, int n, int k,
                    int big_n_opt, int *ran, void *stream) {
    if (ran) *ran = 0;
    const int big_n = skinny_resolve_big_n(big_n_opt);
    if (big_n < 0) return -2;
    if (m < 1 || m > 16 || n < 1 || k < 8 || (k & 7) != 0) return 1;
    if constexpr (!IsFp8) {
        if ((((uintptr_t)x) | ((uintptr_t)w)) & 15) return 1;
    } else {
        if ((((uintptr_t)x) & 15) || (((uintptr_t)w) & 7)) return 1;
    }
    cudaStream_t s = (cudaStream_t)stream;
    const int ks = ty_skinny::skinny_ks_for(n, k, big_n);
    cudaError_t e;
    switch (m) {
        case 1: e = ty_skinny::launch_m<IsFp8, 1>(x, w, scale, y, n, k, s, big_n, SKINNY_BIG_W); break;
        case 2: e = ty_skinny::launch_m<IsFp8, 2>(x, w, scale, y, n, k, s, big_n, SKINNY_BIG_W); break;
        case 3: e = ty_skinny::launch_m<IsFp8, 3>(x, w, scale, y, n, k, s, big_n, SKINNY_BIG_W); break;
        case 4: e = ty_skinny::launch_m<IsFp8, 4>(x, w, scale, y, n, k, s, big_n, SKINNY_BIG_W); break;
        case 5: e = ty_skinny::launch_m<IsFp8, 5>(x, w, scale, y, n, k, s, big_n, SKINNY_BIG_W); break;
        case 6: e = ty_skinny::launch_m<IsFp8, 6>(x, w, scale, y, n, k, s, big_n, SKINNY_BIG_W); break;
        case 7: e = ty_skinny::launch_m<IsFp8, 7>(x, w, scale, y, n, k, s, big_n, SKINNY_BIG_W); break;
        case 8: e = ty_skinny::launch_m<IsFp8, 8>(x, w, scale, y, n, k, s, big_n, SKINNY_BIG_W); break;
        case 9: e = ty_skinny::launch_m<IsFp8, 9>(x, w, scale, y, n, k, s, big_n, SKINNY_BIG_W); break;
        case 10: e = ty_skinny::launch_m<IsFp8, 10>(x, w, scale, y, n, k, s, big_n, SKINNY_BIG_W); break;
        case 11: e = ty_skinny::launch_m<IsFp8, 11>(x, w, scale, y, n, k, s, big_n, SKINNY_BIG_W); break;
        case 12: e = ty_skinny::launch_m<IsFp8, 12>(x, w, scale, y, n, k, s, big_n, SKINNY_BIG_W); break;
        case 13: e = ty_skinny::launch_m<IsFp8, 13>(x, w, scale, y, n, k, s, big_n, SKINNY_BIG_W); break;
        case 14: e = ty_skinny::launch_m<IsFp8, 14>(x, w, scale, y, n, k, s, big_n, SKINNY_BIG_W); break;
        case 15: e = ty_skinny::launch_m<IsFp8, 15>(x, w, scale, y, n, k, s, big_n, SKINNY_BIG_W); break;
        default: e = ty_skinny::launch_m<IsFp8, 16>(x, w, scale, y, n, k, s, big_n, SKINNY_BIG_W); break;
    }
    if (e != cudaSuccess) return -(int)e;
    if (ran) *ran = skinny_ks_ran_bit(ks);
    return 0;
}

// The K split the skinny GEMM picks for (n, k) at this threshold -- the order
// its accumulators are summed in.  launch_m reads the same big_n; a coded
// matrix is only served when the split it was packed for is the one the raw
// kernel would use now.
static int skinny_ks_for(int n, int k, int big_n) {
    return ty_skinny::skinny_ks_for(n, k, big_n);
}

}  // namespace

// Returns 0 on success, 1 when the shape is not handled here (the caller
// falls back), or a negative CUDA error.
extern "C" int ty_skinny_gemm_fp8_opts(const void *x, const void *w, float scale, void *y,
                                       int m, int n, int k, int big_n, int *ran, void *stream) {
    return dispatch_skinny<true>(x, w, scale, y, m, n, k, big_n, ran, stream);
}

extern "C" int ty_skinny_gemm_fp8(const void *x, const void *w, float scale, void *y,
                                  int m, int n, int k, void *stream) {
    return dispatch_skinny<true>(x, w, scale, y, m, n, k, -1, nullptr, stream);
}

extern "C" int ty_skinny_gemm_opts(const void *x, const void *w, void *y, int m, int n, int k,
                                   int big_n, int *ran, void *stream) {
    return dispatch_skinny<false>(x, w, 1.0f, y, m, n, k, big_n, ran, stream);
}

extern "C" int ty_skinny_gemm(const void *x, const void *w, void *y, int m, int n, int k,
                              void *stream) {
    return dispatch_skinny<false>(x, w, 1.0f, y, m, n, k, -1, nullptr, stream);
}

// Same contract as ty_skinny_gemm, with W in the coded layout (tenyak_coded_fmt.h).
// Bit-identical to ty_skinny_gemm on the raw weights.  Returns 1 (the caller
// streams the raw copy) unless every one of these holds: m in
// 1..TY_ROW_INVARIANT_MAX_T and <= the K split's measured limit; k a multiple of 8;
// `ks` is the split the raw kernel uses for (n, k) at the requested big_n and is 1 or 2;
// `nblk` matches (k, ks); pointers are 16-byte aligned.
extern "C" int ty_skinny_gemm_coded_opts(const void *x, const void *cw, const void *rawtab,
                                         int base, int ks, int nblk, void *y, int m, int n,
                                         int k, int big_n_opt, int *ran, void *stream) {
    if (ran) *ran = 0;
    const int big_n = skinny_resolve_big_n(big_n_opt);
    if (big_n < 0) return -2;
    if (m < 1 || m > TY_ROW_INVARIANT_MAX_T || n < 1 || k < 8 || (k & 7) != 0) return 1;
    if (ks < 1 || ks > 2 || ks != skinny_ks_for(n, k, big_n)) return 1;
    const bool small = ty_coded::chunks_per_lane(k) != 4;
    const int inkling_max = ty_skinny::coded_inkling_max_m(ks);
    const bool extra = small && ks == 1 && k != 2304 && m <= TY_ROW_INVARIANT_MAX_T;
    const int max_m = small ? (extra ? TY_ROW_INVARIANT_MAX_T : inkling_max)
                            : ty_skinny::coded_max_m(ks);
    if (m > max_m) return 1;
    if (base < 0 || base > 120) return 1;
    const int chunks = k >> 3, per = (chunks + ks - 1) / ks;
    const int block_chunks = 32 * ty_coded::chunks_per_lane(k);
    if (nblk != (per + block_chunks - 1) / block_chunks) return 1;
    if ((((uintptr_t)x) | ((uintptr_t)cw) | ((uintptr_t)rawtab)) & 15) return 1;
    if (small && m > inkling_max) {
        if (ran) *ran = skinny_ks_ran_bit(ks);
        return ty_skinny_gemm_coded_extra(x, cw, rawtab, base, ks, nblk, y, m, n, k, stream);
    }
    cudaStream_t s = (cudaStream_t)stream;
    cudaError_t e;
    switch (m) {
#define TY_CODED_CASE(M) \
    case M: e = ty_skinny::launch_coded_m<M>(x, cw, rawtab, base, ks, nblk, y, n, k, s); break;
        TY_CODED_CASE(1) TY_CODED_CASE(2) TY_CODED_CASE(3) TY_CODED_CASE(4)
        TY_CODED_CASE(5) TY_CODED_CASE(6) TY_CODED_CASE(7) TY_CODED_CASE(8)
        TY_CODED_CASE(9) TY_CODED_CASE(10) TY_CODED_CASE(11) TY_CODED_CASE(12)
        TY_CODED_CASE(13) TY_CODED_CASE(14) TY_CODED_CASE(15)
        default: e = ty_skinny::launch_coded_m<16>(x, cw, rawtab, base, ks, nblk, y, n, k, s); break;
#undef TY_CODED_CASE
    }
    if (e != cudaSuccess) return -(int)e;
    if (ran) *ran = skinny_ks_ran_bit(ks);
    return 0;
}

extern "C" int ty_skinny_gemm_coded(const void *x, const void *cw, const void *rawtab, int base,
                                    int ks, int nblk, void *y, int m, int n, int k, void *stream) {
    return ty_skinny_gemm_coded_opts(x, cw, rawtab, base, ks, nblk, y, m, n, k, -1, nullptr,
                                     stream);
}

extern "C" int ty_skinny_ks_opts(int n, int k, int big_n_opt) {
    const int big_n = skinny_resolve_big_n(big_n_opt);
    if (big_n < 0) return -1;
    return skinny_ks_for(n, k, big_n);
}

extern "C" int ty_skinny_ks(int n, int k) { return ty_skinny_ks_opts(n, k, -1); }
