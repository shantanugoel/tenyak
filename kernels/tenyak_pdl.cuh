// Programmatic dependent launch (PDL) helpers.
//
// A kernel launched with launch_pdl() may start while the previous kernel in
// the stream is still running, once every block of that kernel has called
// pdl_trigger() (or exited).  It must call pdl_wait() -- in every thread,
// before it returns -- before it reads anything an earlier kernel wrote and
// before it writes anything.  What it may do before the wait is read constant
// data: the weight-streaming kernels issue their first weight loads there, so
// the DRAM pipe stays full across the kernel boundary.  Both calls are no-ops
// in a normally launched kernel.  `TENYAK_DEBUG=nopdl` (or `pdl=0`) launches
// everything normally.
#pragma once
#include <cuda_runtime.h>
#include <cstdlib>
#include <utility>

// the namespace lookup pdl_on() reads its keys through (#108); prototypes only, so the
// 12 skinny shards that include this header through tenyak_skinny.cuh are unaffected
#include "tenyak_api.h"

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
// griddepcontrol.wait is an asm with a memory clobber, but the compiler still
// hoists loads it can prove read-only (const __restrict__ -> LDG.CONSTANT)
// above it: k_gdn_recurrent read the previous call's segment count that way.
// Passing every pointer through an opaque asm *after* the wait gives each load
// a data dependency on it, so none can move above it.
template <typename P> __device__ __forceinline__ void pdl_launder(P &p) {
    static_assert(sizeof(P) == 8, "pdl_launder takes pointers");
    asm volatile("" : "+l"(p));
}
template <typename... P> __device__ __forceinline__ void pdl_wait_launder(P &...ps) {
    pdl_wait();
    (pdl_launder(ps), ...);
}
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;"); }

// Each kernel file sets its own bit, so `TENYAK_DEBUG=pdl=MASK` can be a mask
// (0 = off, 1 = all files, otherwise the OR of PDL_GROUP bits).
#ifndef PDL_GROUP
#define PDL_GROUP 1
#endif
static inline bool pdl_on() {
    static int v = -1;
    if (v < 0) {
        char b[32];  // the largest validated value is 10 characters (0x7fffffff / 2147483647)
        if (ty_ns_get("TENYAK_DEBUG", "nopdl", nullptr, 0)) v = 0;
        else if (ty_ns_get("TENYAK_DEBUG", "pdl", b, sizeof b)) v = (int)strtol(b, nullptr, 0);
        else {
            const char *e = getenv("TENYAK_PDL");  // deprecated alias, goes in 0.11.0 (#108)
            v = e ? (int)strtol(e, nullptr, 0) : 1;
        }
    }
    return v == 1 || (v & PDL_GROUP) != 0;
}

template <typename... KArgs, typename... Args>
static inline cudaError_t launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem,
                                     cudaStream_t stream, Args &&...args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = pdl_on() ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
}
