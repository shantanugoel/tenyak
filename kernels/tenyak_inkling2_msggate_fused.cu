// Inkling-2-Mini fused decode message-gate chain (sm_121), issue #70.
//
// One row (T = 1) of a loop-layer message gate in two launches instead of four, for one gate (the
// MLP gate) or a group of three (a q/k/v triplet, local or global).  Every other shape keeps the
// four-launch chain of tenyak_inkling2_msggate.cu (msg_gate_prep + the skinny GEMM +
// msg_gate_up_apply), which stays in the binary as the oracle.
//
//   launch 1  k_msg_gate_prep_down<MODE>   grid (rank / 2, G), 256 threads
//             k_msg_gate_prep_v2<LOOPK_RE_LO, false> for the row, recomputed in every CTA (the same
//             tree on the same 256 threads, so the value is the same everywhere and no grid
//             barrier is needed), then the down GEMV: k_skinny<false, 1, 1, 4, 4>'s body with x
//             read from shared memory instead of __ldg.  Two rows per CTA (warps 0-3 -> row 2bx,
//             warps 4-7 -> row 2bx+1, slice = warp % 4), so a gate is 32 CTAs of 8 warps instead
//             of 64 CTAs of 4.
//   launch 2  k_msg_gate_up_last<MODE>     grid (18, G), 256 threads
//             k_msg_gate_up_part's tile body for the row, then the last CTA to take its ticket
//             runs k_msg_gate_norm_write's epilogue (the #33 pattern: no spin, no float atomics).
//
// The arithmetic is copied character for character from those three kernels, so every value is
// bit-identical to the four-launch chain; inkattncheck compares them bit for bit.  MODE 0 is
// production; 1 (NegDown) and 2 (NegTile) are inkattncheck's negative controls, each a pure
// summation-order change of one reduction.

#define PDL_GROUP 256
#include "tenyak_api.h"
#include "tenyak_inkling2.cuh"

namespace {

// ---- helpers copied from their sources ------------------------------------

// tenyak_skinny.cuh: the first weight chunks, issued above griddepcontrol.wait
__device__ __forceinline__ uint4 ld_pre(const void *p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// tenyak_skinny.cuh
__device__ __forceinline__ uint4 ld_stream(const void *p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// tenyak_skinny.cuh
__device__ __forceinline__ float2 bf2(uint32_t u) {
    // bf16 -> fp32 is exact: the bits shift into the high half
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}

// tenyak_skinny.cuh: acc += dot(w[0..8), x[0..8)), in element order
__device__ __forceinline__ float dot8(float acc, const uint4 &w, const uint4 &x) {
    float2 a, b;
    a = bf2(w.x); b = bf2(x.x); acc = fmaf(a.x, b.x, acc); acc = fmaf(a.y, b.y, acc);
    a = bf2(w.y); b = bf2(x.y); acc = fmaf(a.x, b.x, acc); acc = fmaf(a.y, b.y, acc);
    a = bf2(w.z); b = bf2(x.z); acc = fmaf(a.x, b.x, acc); acc = fmaf(a.y, b.y, acc);
    a = bf2(w.w); b = bf2(x.w); acc = fmaf(a.x, b.x, acc); acc = fmaf(a.y, b.y, acc);
    return acc;
}

// tenyak_inkling2_msggate.cu
__device__ __forceinline__ float dot8_bf16_f32(const uint4 &w, const float *x) {
    const __nv_bfloat162 *wb = reinterpret_cast<const __nv_bfloat162 *>(&w);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(wb[i]);
        acc = fmaf(f.x, x[2 * i], acc);
        acc = fmaf(f.y, x[2 * i + 1], acc);
    }
    return acc;
}

// tenyak_inkling2.cuh's block_sum with sh[1] and sh[2] swapped in the second step (the swap
// block_sum_n<N, true> makes): a pure order change, and the NegTile control.
__device__ __forceinline__ float block_sum_neg(float v, float *sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < nw) ? sh[(lane == 1) ? 2 : ((lane == 2) ? 1 : lane)] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) sh[32] = x;
    }
    __syncthreads();
    float r = sh[32];
    __syncthreads();
    return r;
}

constexpr int MG_PART_ROWS = 128;  // tenyak_inkling2_msggate.cu
constexpr int MG_MAX_GATES = 3;
constexpr int MG_GATE_RANK = 64;   // the shape the chain is fused for
constexpr int MG_SPLIT_K = 4;      // k_skinny<false, 1, 1, 4, 4>
constexpr int MG_WARPS = 8;        // 2 rows x 4 slices per CTA
constexpr int MG_ROWS_PER_CTA = MG_WARPS / MG_SPLIT_K;
// k = 2H = 4608 -> 576 chunks -> 144 per slice -> ceil(144 / 32) = 5 chunks per lane.  k_skinny's
// U = 8 holds three chunks no lane of this shape ever reads; the body below only asks for 5.
constexpr int MG_PRELOAD = 5;
constexpr int MG_PREP_H = 256 * LOOPK_RE_LO;  // 2304, the only H the chain is fused for
constexpr int MG_PREP_ROW = 2 * MG_PREP_H;   // [RMSNorm_unw(h) || RMSNorm_unw(m)] in shared

// The per-gate pointers, read from the host array at enqueue and copied into the kernel's
// parameters (21 pointers, far below the 4 KB limit), so nothing is read through a device
// descriptor and a graph capture replays the same values.
struct MsgGatePack {
    const float *h[MG_MAX_GATES];
    const float *m[MG_MAX_GATES];
    const bf16 *down_w[MG_MAX_GATES];
    const bf16 *forget_w[MG_MAX_GATES];
    const bf16 *gain_w[MG_MAX_GATES];
    const bf16 *norm_w[MG_MAX_GATES];
    bf16 *out[MG_MAX_GATES];
};

// ============================================================================
// launch 1: prep (per CTA) + down GEMV
// ============================================================================

template <int MODE>
__global__ void __launch_bounds__(256)
k_msg_gate_prep_down(MsgGatePack pack, bf16 *__restrict__ low_all, unsigned *__restrict__ ticket_all,
                     int H, int rank, float eps) {
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int ks = warp % MG_SPLIT_K;
    const int row0 = blockIdx.x * MG_ROWS_PER_CTA + warp / MG_SPLIT_K;

    const float *h = pack.h[g];
    const float *m = pack.m[g];
    const bf16 *down_w = pack.down_w[g];
    bf16 *low = low_all + (size_t)g * rank;
    unsigned *ticket = ticket_all + g;

    const int k = 2 * H;
    const int chunks = k >> 3;  // 8 elements per chunk (16 B bf16)
    const int per = (chunks + MG_SPLIT_K - 1) / MG_SPLIT_K;
    const int c0 = ks * per, c1 = min(chunks, c0 + per);
    const uint4 *wr = reinterpret_cast<const uint4 *>(down_w + (size_t)row0 * k);

    pdl_trigger();
    // the weights never change: the first chunks go out above the wait, as k_skinny does
    uint4 wv0[MG_PRELOAD];
#pragma unroll
    for (int u = 0; u < MG_PRELOAD; ++u) wv0[u] = ld_pre(wr + min(c0 + lane + 32 * u, c1 - 1));
    pdl_wait_launder(h, m, down_w, low, ticket, wr);

    // The ticket is zeroed on every execution (graph replays included), after the wait: the
    // previous chain's launch 2 may still be taking tickets for the same scratch.
    if (blockIdx.x == 0 && tid == 0) *ticket = 0u;

    // ---- k_msg_gate_prep_v2<LOOPK_RE_LO, false> for the one row ----
    __shared__ __align__(16) bf16 sh_x[MG_PREP_ROW];
    __shared__ float sh1[2 * BSN_LD];
    __shared__ float r1[2];
    __shared__ float part[MG_WARPS];

    float hv[LOOPK_RE_LO], mv[LOOPK_RE_LO];
    float sq[2] = {0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < LOOPK_RE_LO; ++s) {
        const int i = tid + s * 256;
        hv[s] = 0.0f;
        mv[s] = 0.0f;
        if (i < H) {
            hv[s] = h[i];
            mv[s] = m[i];
            sq[0] += hv[s] * hv[s];
            sq[1] += mv[s] * mv[s];
        }
    }
    block_sum_n<2, false>(sq, sh1, r1);
    const float inv_h = rsqrtf(sq[0] / (float)H + eps);
    const float inv_m = rsqrtf(sq[1] / (float)H + eps);
#pragma unroll
    for (int s = 0; s < LOOPK_RE_LO; ++s) {
        const int i = tid + s * 256;
        if (i < H) {
            sh_x[i] = to_b(hv[s] * inv_h);
            sh_x[H + i] = to_b(mv[s] * inv_m);
        }
    }
    __syncthreads();

    // ---- k_skinny<false, 1, 1, 4, 4> for the row, x from shared memory ----
    float acc = 0.0f;
    const uint4 *xr = reinterpret_cast<const uint4 *>(sh_x);
    auto body = [&](const uint4 (&wv)[MG_PRELOAD], int c) {
#pragma unroll
        for (int u = 0; u < MG_PRELOAD; ++u) {
            if (c + 32 * u < c1) {
                const uint4 xv = xr[c + 32 * u];
                acc = dot8(acc, wv[u], xv);
            }
        }
    };
    body(wv0, c0 + lane);
    for (int c = c0 + lane + 32 * MG_PRELOAD; c < c1; c += 32 * MG_PRELOAD) {
        uint4 wv[MG_PRELOAD];
#pragma unroll
        for (int u = 0; u < MG_PRELOAD; ++u)
            if (c + 32 * u < c1) wv[u] = ld_stream(wr + c + 32 * u);
        body(wv, c);
    }

    // butterfly: every lane ends with the sum of this warp's slice
    float v = acc;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    // the K slices are summed in slice order
    if (ks == 0 && lane == 0) {
        float s = part[warp];
        if (MODE == 1) {
            // NegDown: the same four slices, folded as 0, 1, 3, 2
            s += part[warp + 1];
            s += part[warp + 3];
            s += part[warp + 2];
        } else {
#pragma unroll
            for (int j = 1; j < MG_SPLIT_K; ++j) s += part[warp + j];
        }
        if (row0 < rank) low[row0] = __float2bfloat16_rn(s);
    }
}

// ============================================================================
// launch 2: up_part tiles + the last CTA's norm_write epilogue
// ============================================================================

template <int MODE>
__global__ void __launch_bounds__(256)
k_msg_gate_up_last(MsgGatePack pack, const bf16 *__restrict__ low_all, float *__restrict__ vals_all,
                   float *__restrict__ sums_all, unsigned *__restrict__ ticket_all, int H,
                   int rank, float eps) {
    const int tile = blockIdx.x;
    const int g = blockIdx.y;
    const int n_tiles = (H + MG_PART_ROWS - 1) / MG_PART_ROWS;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_warp = lane >> 3;
    const int g_lane = lane & 7;

    const float *h = pack.h[g];
    const float *m = pack.m[g];
    const bf16 *forget_w = pack.forget_w[g];
    const bf16 *gain_w = pack.gain_w[g];
    const bf16 *norm_w = pack.norm_w[g];
    bf16 *out = pack.out[g];
    const bf16 *lr = low_all + (size_t)g * rank;
    float *tmp_val = vals_all + (size_t)g * H;
    float *tmp_sq = sums_all + (size_t)g * n_tiles;
    unsigned *ticket = ticket_all + g;

    pdl_trigger();
    pdl_wait_launder(h, m, lr, forget_w, gain_w, norm_w, out, tmp_val, tmp_sq, ticket);

    __shared__ float sh_low[256];
    __shared__ float sh_red[33];
    __shared__ float sh_inv;
    __shared__ int last;

    // ---- k_msg_gate_up_part for the one row (the vectorized branch: the predicate guarantees
    //      rank % 8 == 0 and 16-byte aligned forget_w / gain_w) ----
    for (int k = tid; k < rank; k += blockDim.x) sh_low[k] = to_f(lr[k]);
    __syncthreads();

    const int k8_lim = rank >> 3;
    const int base_i = tile * MG_PART_ROWS;

    float sq = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int row = base_i + (it * 8 + warp) * 4 + r_in_warp;
        float fg = 0.0f;
        float gg = 0.0f;
        if (row < H) {
            const uint4 *fwp = reinterpret_cast<const uint4 *>(forget_w + (size_t)row * rank);
            const uint4 *gwp = reinterpret_cast<const uint4 *>(gain_w + (size_t)row * rank);
            for (int k8 = g_lane; k8 < k8_lim; k8 += 8) {
                const uint4 fw = __ldg(fwp + k8);
                const uint4 gw = __ldg(gwp + k8);
                fg += dot8_bf16_f32(fw, &sh_low[k8 * 8]);
                gg += dot8_bf16_f32(gw, &sh_low[k8 * 8]);
            }
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            fg += __shfl_xor_sync(0xffffffffu, fg, off);
            gg += __shfl_xor_sync(0xffffffffu, gg, off);
        }
        if (row < H && g_lane == 0) {
            const size_t idx = (size_t)row;  // row 0: t == 0
            const float val = (1.0f - tanhf(fg)) * h[idx] + tanhf(gg) * m[idx];
            tmp_val[idx] = val;
            sq += val * val;
        }
    }

    const float tot = (MODE == 2) ? block_sum_neg(sq, sh_red) : block_sum(sq, sh_red);
    if (tid == 0) tmp_sq[tile] = tot;

    // ---- the last CTA of this gate runs k_msg_gate_norm_write's epilogue (#33's ticket) ----
    __threadfence();  // release: this block's sums and values are visible before its ticket
    __syncthreads();
    // an empty tile still takes its ticket; the acquire fence is on the thread that took it, and
    // the barrier carries it to the other threads of the (last) block
    if (tid == 0) {
        last = (atomicAdd(ticket, 1u) == (unsigned)(n_tiles - 1));
        if (last) __threadfence();
    }
    __syncthreads();
    if (!last) return;

    float sq_n = 0.0f;
    if (tid < n_tiles) sq_n += __ldcg(tmp_sq + tid);
    const float tot_n = block_sum(sq_n, sh_red);
    if (tid == 0) sh_inv = rsqrtf(tot_n / (float)H + eps);
    __syncthreads();

    const float inv = sh_inv;
    for (int i = tid; i < H; i += blockDim.x)
        out[i] = to_b(to_f(norm_w[i]) * (__ldcg(tmp_val + i) * inv));
}

// ============================================================================
// host side
// ============================================================================

// The one predicate the runner's choice and this launcher's refusal both read: the chain is
// fused only for the shape whose arithmetic the kernels above copy, with the pointers and
// scratch they assume.  Everything else returns false here and falls back to the four-launch
// chain, so a refusal can never differ from the runner's choice.
static bool msg_gate_decode_eligible(const void *const *gate_ptrs, int G, int T, int H, int rank,
                                     float eps, const void *low, size_t low_bytes, const float *tmp,
                                     size_t tmp_floats) {
    if (G != 1 && G != 3) return false;
    if (gate_ptrs == nullptr) return false;
    if (T != 1) return false;
    if (H != MG_PREP_H) return false;
    if (rank != MG_GATE_RANK) return false;
    if (!std::isfinite(eps)) return false;
    for (int g = 0; g < G; ++g)
        for (int p = 0; p < 7; ++p)
            if (gate_ptrs[g * 7 + p] == nullptr) return false;
    if (low == nullptr || tmp == nullptr) return false;
    for (int g = 0; g < G; ++g) {
        const uintptr_t hm = (uintptr_t)gate_ptrs[g * 7 + 0] | (uintptr_t)gate_ptrs[g * 7 + 1];
        if ((hm & 3) != 0) return false;                                    // h, m: float
        const uintptr_t no = (uintptr_t)gate_ptrs[g * 7 + 5] | (uintptr_t)gate_ptrs[g * 7 + 6];
        if ((no & 1) != 0) return false;                                    // norm_w, out: bf16
        const uintptr_t w = (uintptr_t)gate_ptrs[g * 7 + 2] | (uintptr_t)gate_ptrs[g * 7 + 3] |
                            (uintptr_t)gate_ptrs[g * 7 + 4];
        if ((w & 15) != 0) return false;                                    // down_w, forget_w, gain_w
    }
    if (((uintptr_t)tmp & 3) != 0) return false;
    if (((uintptr_t)low & 15) != 0) return false;
    // the old chain's down GEMV must be the kernel whose order was copied: the skinny GEMM with
    // the 4-way K split (TENYAK_SKINNY_MAX_M, TENYAK_SKINNY_BIG_N)
    if (ty_skinny_max_m() < 1) return false;
    if (ty_skinny_ks(MG_GATE_RANK, 2 * H) != MG_SPLIT_K) return false;
    if (low_bytes < (size_t)G * MG_GATE_RANK * 2) return false;
    const size_t n_tiles = (size_t)(H + MG_PART_ROWS - 1) / MG_PART_ROWS;
    if (tmp_floats < (size_t)G * H + n_tiles * G + G) return false;
    return true;
}

}  // namespace

extern "C" int ty_inkling_msg_gate_decode_ok(const void *const *gate_ptrs, int G, int T, int H,
                                             int rank, float eps, const void *low, size_t low_bytes,
                                             const float *tmp, size_t tmp_floats) {
    return msg_gate_decode_eligible(gate_ptrs, G, T, H, rank, eps, low, low_bytes, tmp, tmp_floats)
               ? 1
               : 0;
}

extern "C" int ty_inkling_msg_gate_decode(int mode, const void *const *gate_ptrs, int G, int T,
                                          int H, int rank, float eps, void *low, size_t low_bytes,
                                          float *tmp, size_t tmp_floats, void *stream) {
    if (!msg_gate_decode_eligible(gate_ptrs, G, T, H, rank, eps, low, low_bytes, tmp, tmp_floats))
        return -3;
    if (mode < 0 || mode > 2) return -3;

    MsgGatePack pack;
    for (int g = 0; g < MG_MAX_GATES; ++g) {
        pack.h[g] = nullptr;
        pack.m[g] = nullptr;
        pack.down_w[g] = nullptr;
        pack.forget_w[g] = nullptr;
        pack.gain_w[g] = nullptr;
        pack.norm_w[g] = nullptr;
        pack.out[g] = nullptr;
    }
    for (int g = 0; g < G; ++g) {
        pack.h[g] = (const float *)gate_ptrs[g * 7 + 0];
        pack.m[g] = (const float *)gate_ptrs[g * 7 + 1];
        pack.down_w[g] = (const bf16 *)gate_ptrs[g * 7 + 2];
        pack.forget_w[g] = (const bf16 *)gate_ptrs[g * 7 + 3];
        pack.gain_w[g] = (const bf16 *)gate_ptrs[g * 7 + 4];
        pack.norm_w[g] = (const bf16 *)gate_ptrs[g * 7 + 5];
        pack.out[g] = (bf16 *)gate_ptrs[g * 7 + 6];
    }

    // scratch: vals [G*H), then sums [n_tiles*G), then the ticket as unsigned[G]
    const int n_tiles = (H + MG_PART_ROWS - 1) / MG_PART_ROWS;
    float *vals = tmp;
    float *sums = tmp + (size_t)G * H;
    unsigned *ticket = (unsigned *)(tmp + (size_t)G * H + (size_t)n_tiles * G);

    const cudaStream_t st = (cudaStream_t)stream;
    const dim3 grid_down((unsigned)(rank / MG_ROWS_PER_CTA), (unsigned)G);
    const dim3 grid_up((unsigned)n_tiles, (unsigned)G);
    if (mode == 0) {
        TY_CHECK(launch_pdl(k_msg_gate_prep_down<0>, grid_down, dim3(256), 0, st, pack,
                            (bf16 *)low, ticket, H, rank, eps));
        TY_CHECK(launch_pdl(k_msg_gate_up_last<0>, grid_up, dim3(256), 0, st, pack,
                            (const bf16 *)low, vals, sums, ticket, H, rank, eps));
    } else if (mode == 1) {
        TY_CHECK(launch_pdl(k_msg_gate_prep_down<1>, grid_down, dim3(256), 0, st, pack,
                            (bf16 *)low, ticket, H, rank, eps));
        TY_CHECK(launch_pdl(k_msg_gate_up_last<1>, grid_up, dim3(256), 0, st, pack,
                            (const bf16 *)low, vals, sums, ticket, H, rank, eps));
    } else {
        TY_CHECK(launch_pdl(k_msg_gate_prep_down<2>, grid_down, dim3(256), 0, st, pack,
                            (bf16 *)low, ticket, H, rank, eps));
        TY_CHECK(launch_pdl(k_msg_gate_up_last<2>, grid_up, dim3(256), 0, st, pack,
                            (const bf16 *)low, vals, sums, ticket, H, rank, eps));
    }
    return 0;
}
