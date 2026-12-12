// Coded skinny GEMM (#60): the weight stream of tenyak_skinny.cuh's k_skinny with
// the BF16 weights stored in the lossless 12-bit coded layout of
// tenyak_coded_fmt.h (0.758x the bytes).  Decode is 8 integer ops + 4 PRMT per
// 8 weights and yields the exact bf16 bit patterns k_skinny would have loaded, so
// the unchanged fmaf chain, butterfly and K-slice sum give bit-identical outputs.
//
// Include after tenyak_skinny.cuh (which must be the first include of the shard:
// it sets PDL_GROUP and defines ld_stream / ld_pre / dot8 in the anonymous
// namespace this file reuses).
//
// PDL: exactly one block (block 0: low bytes, codes, trailer for each of the R
// rows) is loaded above griddepcontrol.wait, with the coherent .cs loads ptxas
// keeps above it.  PIPE = 1 additionally issues block b+1's loads before block b's
// math (two blocks live, only block 0 above the wait).  Nothing else may move
// above the wait: rawtab and x are laundered with the wait.
#pragma once
#include "tenyak_coded_fmt.h"
#include "tenyak_skinny_coded_launch.h"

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

struct CodedBlk {
    uint4 lo0, lo1, cd, tr;
};

constexpr int CODED_W = 4;  // warps per block: the raw kernel's default tiling

template <int M, int R, int KS, int PIPE>
__global__ void __launch_bounds__(CODED_W * 32)
k_skinny_coded(const __nv_bfloat16 *__restrict__ x, const uint8_t *__restrict__ cw,
               const uint4 *__restrict__ rawtab, uint32_t base4, __nv_bfloat16 *__restrict__ y,
               int n, int k, int nblk) {
    using namespace ty_coded;
    constexpr int GROUPS = CODED_W / KS;
    __shared__ float part[KS > 1 ? CODED_W : 1][R * M];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int grp = warp / KS, ks = warp % KS;
    const int row0 = (blockIdx.x * GROUPS + grp) * R;
    const int chunks = k >> 3;
    const int per = (chunks + KS - 1) / KS;
    const int c0 = ks * per, c1 = min(chunks, c0 + per);

    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.f;

    pdl_trigger();
    if (row0 >= n) pdl_wait_launder(x, y);
    if (row0 < n) {
        const uint8_t *wr[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
            wr[r] = cw + ((size_t)min(row0 + r, n - 1) * KS + ks) * (size_t)nblk * BLK;
        auto load = [&](CodedBlk (&d)[R], int b, bool pre) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t *p = wr[r] + (size_t)b * BLK;
                if (pre) {
                    d[r].lo0 = ld_pre(p + lane * 32);
                    d[r].lo1 = ld_pre(p + lane * 32 + 16);
                    d[r].cd = ld_pre(p + 1024 + lane * 16);
                    d[r].tr = ld_pre(p + TRAILER_OFF);
                } else {
                    d[r].lo0 = ld_stream(p + lane * 32);
                    d[r].lo1 = ld_stream(p + lane * 32 + 16);
                    d[r].cd = ld_stream(p + 1024 + lane * 16);
                    d[r].tr = ld_stream(p + TRAILER_OFF);
                }
            }
        };
        const uint4 *xr;
        auto compute = [&](const CodedBlk (&d)[R], int b) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                int c = c0 + lane + 32 * (4 * b + t);
                if (c < c1) {
                    uint4 wv[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        uint32_t l0 = t == 0 ? d[r].lo0.x : t == 1 ? d[r].lo0.z : t == 2 ? d[r].lo1.x : d[r].lo1.z;
                        uint32_t l1 = t == 0 ? d[r].lo0.y : t == 1 ? d[r].lo0.w : t == 2 ? d[r].lo1.y : d[r].lo1.w;
                        uint32_t nw = t == 0 ? d[r].cd.x : t == 1 ? d[r].cd.y : t == 2 ? d[r].cd.z : d[r].cd.w;
                        wv[r] = coded_decode8(l0, l1, nw, base4);
                        uint32_t cnt = d[r].tr.x;  // warp-uniform: every lane loaded the same trailer
                        if (cnt != 0u) {
                            if (cnt == RAW_FLAG) {
                                wv[r] = rawtab[(size_t)d[r].tr.y * BLK_CHUNKS + lane * 4 + t];
                            } else {
                                coded_patch(wv[r], d[r].tr.y, lane, t);
                                if (cnt > 1) coded_patch(wv[r], d[r].tr.z, lane, t);
                                if (cnt > 2) coded_patch(wv[r], d[r].tr.w, lane, t);
                            }
                        }
                    }
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        uint4 xv = __ldg(xr + (size_t)m * chunks + c);
#pragma unroll
                        for (int r = 0; r < R; ++r) acc[r][m] = dot8(acc[r][m], wv[r], xv);
                    }
                }
            }
        };
        CodedBlk cur[R];
        load(cur, 0, true);
        pdl_wait_launder(x, y, rawtab);
        xr = reinterpret_cast<const uint4 *>(x);
        if constexpr (PIPE == 0) {
            compute(cur, 0);
            for (int b = 1; b < nblk; ++b) {
                load(cur, b, false);
                compute(cur, b);
            }
        } else {
            for (int b = 0; b < nblk; ++b) {
                CodedBlk nxt[R];
                if (b + 1 < nblk) load(nxt, b + 1, false);
                compute(cur, b);
                if (b + 1 < nblk) {
#pragma unroll
                    for (int r = 0; r < R; ++r) cur[r] = nxt[r];
                }
            }
        }
    }

    // butterfly, then the K slices in slice order: as k_skinny
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = acc[r][m];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            acc[r][m] = v;
        }
    if constexpr (KS == 1) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m)
                if (lane == r * M + m && row0 + r < n)
                    y[(size_t)m * n + row0 + r] = __float2bfloat16_rn(acc[r][m]);
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m)
                if (lane == r * M + m) part[warp][r * M + m] = acc[r][m];
        __syncthreads();
        if (ks == 0 && lane < R * M) {
            int r = lane / M, m = lane % M;
            float v = part[warp][lane];
#pragma unroll
            for (int j = 1; j < KS; ++j) v += part[warp + j][lane];
            if (row0 + r < n) y[(size_t)m * n + row0 + r] = __float2bfloat16_rn(v);
        }
    }
}

template <int M, int R, int KS>
cudaError_t launch_coded(const void *x, const void *cw, const void *rawtab, int base, void *y, int n,
                         int k, int nblk, cudaStream_t s) {
    constexpr int PIPE = ty_skinny::coded_pipe(M, KS);
    int rows_per_block = (CODED_W / KS) * R;
    int blocks = (n + rows_per_block - 1) / rows_per_block;
    return launch_pdl(k_skinny_coded<M, R, KS, PIPE>, dim3(blocks), dim3(CODED_W * 32), 0, s,
                      (const __nv_bfloat16 *)x, (const uint8_t *)cw, (const uint4 *)rawtab,
                      (uint32_t)base * 0x01010101u, (__nv_bfloat16 *)y, n, k, nblk);
}

}  // namespace

namespace ty_skinny {

template <int M>
cudaError_t launch_coded_m(const void *x, const void *cw, const void *rawtab, int base, int ks,
                           int nblk, void *y, int n, int k, cudaStream_t s) {
    constexpr int RB = M > 8 ? 2 : 4;  // the raw kernel's R at KS = 1; any R gives the same bits
    if (ks == 1) return ::launch_coded<M, RB, 1>(x, cw, rawtab, base, y, n, k, nblk, s);
    if constexpr (M <= coded_max_m(2)) {
        if (ks == 2) return ::launch_coded<M, 2, 2>(x, cw, rawtab, base, y, n, k, nblk, s);
    }
    return cudaErrorInvalidValue;  // the dispatcher never gets here
}

}  // namespace ty_skinny
