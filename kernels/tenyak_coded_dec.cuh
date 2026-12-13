// Device-side decode of the lossless 12-bit coded BF16 layout (tenyak_coded_fmt.h), shared by the coded
// skinny GEMM (tenyak_skinny_coded.cuh) and the coded hyper-connection kernels (tenyak_hc.cu).  Both yield
// the exact bf16 bit patterns of the raw weights, so each kernel's own arithmetic stays the raw kernel's.
//
// Include in a .cu with the CUDA headers already in (the skinny shards include tenyak_skinny.cuh first).
#pragma once
#include <cstdint>

namespace {

// 8 weights from low bytes lw0 (weights 0..3) / lw1 (4..7) and the code word nw
__device__ __forceinline__ uint4 coded_decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4) {
    uint32_t ha = ((nw & 0x07070707u) + base4) | ((nw << 4) & 0x80808080u);
    uint32_t hb = (((nw >> 4) & 0x07070707u) + base4) | (nw & 0x80808080u);
    uint4 r;
    r.x = __byte_perm(lw0, ha, 0x5140);
    r.y = __byte_perm(lw0, ha, 0x7362);
    r.z = __byte_perm(lw1, hb, 0x5140);
    r.w = __byte_perm(lw1, hb, 0x7362);
    return r;
}

// Substitute one escape's exact high byte (sign + exponent bits 7..1) before the multiply.
__device__ __forceinline__ void coded_patch(uint4 &v, uint32_t ent, int lane, int t) {
    uint32_t pos = ent >> 8;
    if ((int)(pos >> 5) == lane && (int)((pos >> 3) & 3) == t) {
        int e = pos & 7;
        int sh = (e & 1) ? 24 : 8;
        uint32_t m = ~(0xffu << sh), b = (ent & 0xffu) << sh;
        int wi = e >> 1;
        if (wi == 0) v.x = (v.x & m) | b;
        else if (wi == 1) v.y = (v.y & m) | b;
        else if (wi == 2) v.z = (v.z & m) | b;
        else v.w = (v.w & m) | b;
    }
}

}  // namespace
