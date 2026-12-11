// Skinny GEMM dispatcher: the two extern "C" entry points.  The kernels live
// in tenyak_skinny.cuh and are compiled in 8 shards (tenyak_skinny_s0..s7.cu,
// M = i+1 and 16-i each) so a full rebuild is not one 35 s translation unit.
// See tenyak_skinny.cuh for what the kernel does.

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>

#include "tenyak_api.h"
#include "tenyak_skinny_launch.h"

namespace {

static void skinny_big_params(int *out_n, int *out_w) {
    static int big_n = -1, big_w = 4;
    if (big_n < 0) {
        const char *e = getenv("TENYAK_SKINNY_BIG_N");
        big_n = e ? atoi(e) : 3072;
        e = getenv("TENYAK_SKINNY_BIG_W");
        big_w = e ? atoi(e) : 4;
    }
    *out_n = big_n;
    *out_w = big_w;
}

template <bool IsFp8>
int dispatch_skinny(const void *x, const void *w, float scale, void *y, int m, int n, int k,
                    void *stream) {
    if (m < 1 || m > 16 || n < 1 || k < 8 || (k & 7) != 0) return 1;
    if constexpr (!IsFp8) {
        if ((((uintptr_t)x) | ((uintptr_t)w)) & 15) return 1;
    } else {
        if ((((uintptr_t)x) & 15) || (((uintptr_t)w) & 7)) return 1;
    }
    cudaStream_t s = (cudaStream_t)stream;
    int big_n, big_w;
    skinny_big_params(&big_n, &big_w);
    cudaError_t e;
    switch (m) {
        case 1: e = ty_skinny::launch_m<IsFp8, 1>(x, w, scale, y, n, k, s, big_n, big_w); break;
        case 2: e = ty_skinny::launch_m<IsFp8, 2>(x, w, scale, y, n, k, s, big_n, big_w); break;
        case 3: e = ty_skinny::launch_m<IsFp8, 3>(x, w, scale, y, n, k, s, big_n, big_w); break;
        case 4: e = ty_skinny::launch_m<IsFp8, 4>(x, w, scale, y, n, k, s, big_n, big_w); break;
        case 5: e = ty_skinny::launch_m<IsFp8, 5>(x, w, scale, y, n, k, s, big_n, big_w); break;
        case 6: e = ty_skinny::launch_m<IsFp8, 6>(x, w, scale, y, n, k, s, big_n, big_w); break;
        case 7: e = ty_skinny::launch_m<IsFp8, 7>(x, w, scale, y, n, k, s, big_n, big_w); break;
        case 8: e = ty_skinny::launch_m<IsFp8, 8>(x, w, scale, y, n, k, s, big_n, big_w); break;
        case 9: e = ty_skinny::launch_m<IsFp8, 9>(x, w, scale, y, n, k, s, big_n, big_w); break;
        case 10: e = ty_skinny::launch_m<IsFp8, 10>(x, w, scale, y, n, k, s, big_n, big_w); break;
        case 11: e = ty_skinny::launch_m<IsFp8, 11>(x, w, scale, y, n, k, s, big_n, big_w); break;
        case 12: e = ty_skinny::launch_m<IsFp8, 12>(x, w, scale, y, n, k, s, big_n, big_w); break;
        case 13: e = ty_skinny::launch_m<IsFp8, 13>(x, w, scale, y, n, k, s, big_n, big_w); break;
        case 14: e = ty_skinny::launch_m<IsFp8, 14>(x, w, scale, y, n, k, s, big_n, big_w); break;
        case 15: e = ty_skinny::launch_m<IsFp8, 15>(x, w, scale, y, n, k, s, big_n, big_w); break;
        default: e = ty_skinny::launch_m<IsFp8, 16>(x, w, scale, y, n, k, s, big_n, big_w); break;
    }
    return e == cudaSuccess ? 0 : -(int)e;
}

}  // namespace

// Returns 0 on success, 1 when the shape is not handled here (the caller
// falls back), or a negative CUDA error.
extern "C" int ty_skinny_gemm_fp8(const void *x, const void *w, float scale, void *y,
                                  int m, int n, int k, void *stream) {
    return dispatch_skinny<true>(x, w, scale, y, m, n, k, stream);
}

extern "C" int ty_skinny_gemm(const void *x, const void *w, void *y, int m, int n, int k,
                              void *stream) {
    return dispatch_skinny<false>(x, w, 1.0f, y, m, n, k, stream);
}
