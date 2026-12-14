// Inkling-2-Mini decode and prefill attention and relative logits (sm_121).
// Shared helpers and conventions: tenyak_inkling2.cuh.

#define PDL_GROUP 256
#include "tenyak_api.h"
#include "tenyak_inkling2.cuh"

namespace {

__device__ __forceinline__ void ty_ldm4t(uint32_t (&r)[4], const bf16 *p) {
    ty_ldmatrix_x4_trans(r[0], r[1], r[2], r[3], p);
}

__device__ __forceinline__ void ty_mma16816(float (&d)[4], const uint32_t (&a)[4],
                                            const uint32_t (&b)[2]) {
    ty_mma_m16n8k16_bf16(d, a, b[0], b[1]);
}

__device__ __forceinline__ uint32_t ty_pack2(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t *>(&v);
}

// ============================================================================
// 5. Hybrid Dense Attention (Decode & Prefill)
// ============================================================================

constexpr int ATTN_DEC_SPLIT_KV = 256;
constexpr int ATTN_DEC_MAX_SPLITS_GQA = 128;  // workspace splits the grouped path may use

// Single-pass decode (used when max_splits <= 1 or workspace == nullptr), OR split-K part.
// FMT is the format of kv_k / kv_v (KVQ_BF16, or KVQ_FP8 for the global cache:
// ring_cap == 0, `kv_stride` in bytes, rows of kvq_row_bytes).  An fp8 element
// is read as f32(bf16(f32(e4m3) * rs)) (kvq_round), so the arithmetic after the
// load is the bf16 kernel's.
template <bool SplitK, int HD_SPEC, int FMT>
__global__ void k_attn_decode(const bf16 *__restrict__ q, const void *__restrict__ kv_k_raw,
                              const void *__restrict__ kv_v_raw, const void *__restrict__ rel_logits,
                              const bf16 *__restrict__ sink, const bf16 *__restrict__ gate_attn,
                              void *__restrict__ out_or_ws, const int *__restrict__ seq_ids,
                              const int *__restrict__ positions, int T, int nq, int nkv, int hd,
                              int rel_extent, int window, int ring_cap, int64_t kv_stride,
                              int rel_is_f32, int s_max) {
    pdl_trigger();
    pdl_wait_launder(q, kv_k_raw, kv_v_raw, rel_logits, sink, gate_attn, out_or_ws, seq_ids, positions);
    const bf16 *__restrict__ kv_k = static_cast<const bf16 *>(kv_k_raw);  // bf16 only
    const bf16 *__restrict__ kv_v = static_cast<const bf16 *>(kv_v_raw);

    const int h_q = blockIdx.x;
    const int t = blockIdx.y;
    const int sp = SplitK ? blockIdx.z : 0;
    if (h_q >= nq || t >= T) return;

    const int p_q = positions[t];
    const int k_start = (window > 0) ? max(0, p_q - window + 1) : 0;
    const int kv_len = p_q - k_start + 1;

    int k0 = k_start;
    int k1 = p_q + 1;
    int splits_for_row = 1;
    if constexpr (SplitK) {
        splits_for_row = min(s_max, (kv_len + ATTN_DEC_SPLIT_KV - 1) / ATTN_DEC_SPLIT_KV);
        if (splits_for_row < 1) splits_for_row = 1;
        if (sp >= splits_for_row) return;
        const int per = (kv_len + splits_for_row - 1) / splits_for_row;
        k0 = k_start + sp * per;
        k1 = min(p_q + 1, k0 + per);
    }

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_rep = nq / nkv;
    const int kv_h = h_q / n_rep;
    const int slot = seq_ids[t];
    const int H_DIM = (HD_SPEC > 0) ? HD_SPEC : hd;
    const int64_t slot_stride = (ring_cap > 0) ? ((int64_t)ring_cap * nkv * H_DIM) : kv_stride;
    const float scale = rsqrtf((float)H_DIM);

    const bf16 *qp = q + ((size_t)t * nq + h_q) * H_DIM;
    const bf16 *k_base = kv_k + (int64_t)slot * slot_stride + (int64_t)kv_h * H_DIM;
    const bf16 *v_base = kv_v + (int64_t)slot * slot_stride + (int64_t)kv_h * H_DIM;
    // fp8: this slot's rows, `row_bytes` apart; head kv_h's values start at kv_h * H_DIM
    const int fp8_row_bytes = (FMT == KVQ_FP8) ? kvq_row_bytes(KVQ_FP8, nkv, H_DIM) : 0;
    const uint8_t *k8 = static_cast<const uint8_t *>(kv_k_raw) + (int64_t)slot * kv_stride;
    const uint8_t *v8 = static_cast<const uint8_t *>(kv_v_raw) + (int64_t)slot * kv_stride;
    const void *rel_row =
        (rel_logits != nullptr && rel_extent > 0)
            ? (rel_is_f32
                   ? (const void *)(static_cast<const float *>(rel_logits) +
                                    ((size_t)t * nq + h_q) * rel_extent)
                   : (const void *)(static_cast<const bf16 *>(rel_logits) +
                                    ((size_t)t * nq + h_q) * rel_extent))
            : nullptr;

    constexpr int MAX_D_LANE = 8;  // hd <= 256
    float q_reg[MAX_D_LANE];
    float acc[MAX_D_LANE];
    if constexpr (HD_SPEC == 128) {
        const uint2 qv = *reinterpret_cast<const uint2 *>(qp + lane * 4);
        const __nv_bfloat162 *qb = reinterpret_cast<const __nv_bfloat162 *>(&qv);
        const float2 qf0 = __bfloat1622float2(qb[0]);
        const float2 qf1 = __bfloat1622float2(qb[1]);
        q_reg[0] = qf0.x;
        q_reg[1] = qf0.y;
        q_reg[2] = qf1.x;
        q_reg[3] = qf1.y;
        acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
    } else {
        int j = 0;
        for (int d = lane; d < H_DIM; d += 32, ++j) {
            q_reg[j] = to_f(qp[d]);
            acc[j] = 0.0f;
        }
    }

    float m_w = (!SplitK && warp == 0 && sink != nullptr) ? to_f(sink[(size_t)t * nq + h_q]) : -INFINITY;
    float l_w = (!SplitK && warp == 0 && sink != nullptr) ? 1.0f : 0.0f;

    for (int p_k = k0 + warp; p_k < k1; p_k += ATTN_DEC_WARPS) {
        const int phys = (ring_cap > 0) ? (p_k % ring_cap) : p_k;
        const bf16 *kp = k_base + (int64_t)phys * nkv * H_DIM;
        const bf16 *vp = v_base + (int64_t)phys * nkv * H_DIM;

        float dot = 0.0f;
        if constexpr (FMT == KVQ_FP8) {
            const uint8_t *krow = k8 + (int64_t)p_k * fp8_row_bytes;
            if constexpr (HD_SPEC == 128) {
                float kf[4];
                kvq_load<KVQ_FP8, 4>(kf, krow, kv_h, lane * 4, nkv, H_DIM);
                dot = fmaf(q_reg[0], kf[0], dot);
                dot = fmaf(q_reg[1], kf[1], dot);
                dot = fmaf(q_reg[2], kf[2], dot);
                dot = fmaf(q_reg[3], kf[3], dot);
            } else {
                const float rs = *reinterpret_cast<const float *>(krow + kvq_rs_off(KVQ_FP8, nkv, H_DIM) + kv_h * 4);
                int j = 0;
                for (int d = lane; d < H_DIM; d += 32, ++j)
                    dot += q_reg[j] * kvq_round(kvq_e4m3(krow[kv_h * H_DIM + d]), rs);
            }
        } else if constexpr (HD_SPEC == 128) {
            const uint2 kv = *reinterpret_cast<const uint2 *>(kp + lane * 4);
            const __nv_bfloat162 *kb = reinterpret_cast<const __nv_bfloat162 *>(&kv);
            const float2 kf0 = __bfloat1622float2(kb[0]);
            const float2 kf1 = __bfloat1622float2(kb[1]);
            dot = fmaf(q_reg[0], kf0.x, dot);
            dot = fmaf(q_reg[1], kf0.y, dot);
            dot = fmaf(q_reg[2], kf1.x, dot);
            dot = fmaf(q_reg[3], kf1.y, dot);
        } else {
            int j = 0;
            for (int d = lane; d < H_DIM; d += 32, ++j) dot += q_reg[j] * to_f(kp[d]);
        }
        dot = warp_sum(dot);

        float s = dot * scale;
        const int dist = p_q - p_k;
        if (rel_row != nullptr && dist >= 0 && dist < rel_extent) {
            s += rel_is_f32 ? static_cast<const float *>(rel_row)[dist]
                            : to_f(static_cast<const bf16 *>(rel_row)[dist]);
        }

        const float m_new = fmaxf(m_w, s);
        const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
        const float p = expf(s - m_new);
        l_w = l_w * alpha + p;
        if constexpr (FMT == KVQ_FP8) {
            const uint8_t *vrow = v8 + (int64_t)p_k * fp8_row_bytes;
            if constexpr (HD_SPEC == 128) {
                float vf[4];
                kvq_load<KVQ_FP8, 4>(vf, vrow, kv_h, lane * 4, nkv, H_DIM);
                acc[0] = fmaf(p, vf[0], acc[0] * alpha);
                acc[1] = fmaf(p, vf[1], acc[1] * alpha);
                acc[2] = fmaf(p, vf[2], acc[2] * alpha);
                acc[3] = fmaf(p, vf[3], acc[3] * alpha);
            } else {
                const float rs = *reinterpret_cast<const float *>(vrow + kvq_rs_off(KVQ_FP8, nkv, H_DIM) + kv_h * 4);
                int j = 0;
                for (int d = lane; d < H_DIM; d += 32, ++j)
                    acc[j] = acc[j] * alpha + p * kvq_round(kvq_e4m3(vrow[kv_h * H_DIM + d]), rs);
            }
        } else if constexpr (HD_SPEC == 128) {
            const uint2 vv = *reinterpret_cast<const uint2 *>(vp + lane * 4);
            const __nv_bfloat162 *vb = reinterpret_cast<const __nv_bfloat162 *>(&vv);
            const float2 vf0 = __bfloat1622float2(vb[0]);
            const float2 vf1 = __bfloat1622float2(vb[1]);
            acc[0] = fmaf(p, vf0.x, acc[0] * alpha);
            acc[1] = fmaf(p, vf0.y, acc[1] * alpha);
            acc[2] = fmaf(p, vf1.x, acc[2] * alpha);
            acc[3] = fmaf(p, vf1.y, acc[3] * alpha);
        } else {
            int j = 0;
            for (int d = lane; d < H_DIM; d += 32, ++j) acc[j] = acc[j] * alpha + p * to_f(vp[d]);
        }
        m_w = m_new;
    }

    __shared__ float sh_m[ATTN_DEC_WARPS];
    __shared__ float sh_l[ATTN_DEC_WARPS];
    __shared__ float sh_acc[ATTN_DEC_WARPS][256];  // supports hd <= 256

    if (lane == 0) {
        sh_m[warp] = m_w;
        sh_l[warp] = l_w;
    }
    if constexpr (HD_SPEC == 128) {
        sh_acc[warp][lane * 4 + 0] = acc[0];
        sh_acc[warp][lane * 4 + 1] = acc[1];
        sh_acc[warp][lane * 4 + 2] = acc[2];
        sh_acc[warp][lane * 4 + 3] = acc[3];
    } else {
        int j = 0;
        for (int d = lane; d < H_DIM; d += 32, ++j) sh_acc[warp][d] = acc[j];
    }
    __syncthreads();

    // Merge across the 4 warps in fixed warp order 0..3.
    const int part_stride = 2 + H_DIM;
    float *ws = static_cast<float *>(out_or_ws);
    bf16 *bout = static_cast<bf16 *>(out_or_ws);

    for (int d = tid; d < H_DIM; d += blockDim.x) {
        float m = sh_m[0];
        float l = sh_l[0];
        float a = sh_acc[0][d];
#pragma unroll
        for (int w = 1; w < ATTN_DEC_WARPS; ++w) {
            float mw = sh_m[w];
            float lw = sh_l[w];
            if (lw == 0.0f && mw == -INFINITY) continue;
            float m_new = fmaxf(m, mw);
            float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
            float beta = expf(mw - m_new);
            a = a * alpha + sh_acc[w][d] * beta;
            l = l * alpha + lw * beta;
            m = m_new;
        }
        if constexpr (SplitK) {
            float *dst = ws + (((size_t)t * nq + h_q) * s_max + sp) * part_stride;
            if (d == 0) {
                dst[0] = m;
                dst[1] = l;
            }
            dst[2 + d] = a;
        } else {
            const size_t oidx = ((size_t)t * nq + h_q) * H_DIM + d;
            const float g = (gate_attn != nullptr) ? (1.0f / (1.0f + expf(-to_f(gate_attn[oidx])))) : 1.0f;
            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            bout[oidx] = to_b((a * inv_l) * g);
        }
    }
}

__global__ void k_attn_decode_comb(const float *__restrict__ ws, const bf16 *__restrict__ sink,
                                   const bf16 *__restrict__ gate_attn, bf16 *__restrict__ out,
                                   const int *__restrict__ positions, int T, int nq, int hd,
                                   int window, int s_max) {
    pdl_trigger();
    pdl_wait_launder(ws, sink, gate_attn, out, positions);

    const int h_q = blockIdx.x;
    const int t = blockIdx.y;
    if (h_q >= nq || t >= T) return;

    const int p_q = positions[t];
    const int k_start = (window > 0) ? max(0, p_q - window + 1) : 0;
    const int kv_len = p_q - k_start + 1;
    int splits_for_row = min(s_max, (kv_len + ATTN_DEC_SPLIT_KV - 1) / ATTN_DEC_SPLIT_KV);
    if (splits_for_row < 1) splits_for_row = 1;

    const int part_stride = 2 + hd;
    const float *base = ws + ((size_t)t * nq + h_q) * s_max * part_stride;
    const float sink_val = (sink != nullptr) ? to_f(sink[(size_t)t * nq + h_q]) : -INFINITY;

    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float m = sink_val;
        float l = (sink != nullptr) ? 1.0f : 0.0f;
        float a = 0.0f;
        for (int sp = 0; sp < splits_for_row; ++sp) {
            const float *p = base + (size_t)sp * part_stride;
            const float ms = p[0];
            const float ls = p[1];
            if (ls == 0.0f && ms == -INFINITY) continue;
            const float m_new = fmaxf(m, ms);
            const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
            const float beta = expf(ms - m_new);
            a = a * alpha + p[2 + d] * beta;
            l = l * alpha + ls * beta;
            m = m_new;
        }
        const size_t oidx = ((size_t)t * nq + h_q) * hd + d;
        const float g = (gate_attn != nullptr) ? (1.0f / (1.0f + expf(-to_f(gate_attn[oidx])))) : 1.0f;
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        out[oidx] = to_b((a * inv_l) * g);
    }
}

// GQA-grouped split-K decode for hd == 128 (issue #52).  One block per
// (kv head, token row, split): each K/V row is read once for the NREP q heads
// that share it (the per-q-head kernel above reads it NREP times).  The warp
// is split into 4 groups of 8 lanes, one key per group, 16 dims per lane, so a
// dot product needs 3 shuffles instead of 5 and a warp has 4 keys (and with
// the 2-key unroll, 8 K and 8 V rows) in flight instead of one.  The 16
// groups of a block keep separate online-softmax states, merged in fixed order
// 0..15; the split count depends only on the row's kv_len and s_max, never on
// T, so a row's result does not depend on what it is batched with.
constexpr int ATTN_GQA_SPLIT_KV = 128;  // fewest keys per split
constexpr int ATTN_GQA_GROUPS = ATTN_DEC_THREADS / 8;  // 16 key groups per block
constexpr int ATTN_GQA_UNROLL = 2;
// keys in flight per group of the fp8 kernel (raw rows are 4 registers, not 16
// floats): each group still visits keys g, g+16, g+32, ... in the same order,
// so any value gives the same result
constexpr int ATTN_GQA_UNROLL_FP8 = 2;

__device__ __forceinline__ void load_bf16x16(const bf16 *p, float (&f)[16]) {
    const uint4 a = __ldg(reinterpret_cast<const uint4 *>(p));
    const uint4 b = __ldg(reinterpret_cast<const uint4 *>(p) + 1);
    const __nv_bfloat162 *ab = reinterpret_cast<const __nv_bfloat162 *>(&a);
    const __nv_bfloat162 *bb = reinterpret_cast<const __nv_bfloat162 *>(&b);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 x = __bfloat1622float2(ab[i]);
        const float2 y = __bfloat1622float2(bb[i]);
        f[2 * i] = x.x;
        f[2 * i + 1] = x.y;
        f[8 + 2 * i] = y.x;
        f[8 + 2 * i + 1] = y.y;
    }
}

// Sum over the 8 lanes of a key group.  The mask names only the group's own
// lanes: groups of one warp leave the key loop at different iterations.
__device__ __forceinline__ float group8_sum(float v) {
    const unsigned mask = 0xffu << (threadIdx.x & 24);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

// FMT: KVQ_BF16, or KVQ_FP8 (ring_cap == 0, `kv_stride` in bytes, rows of
// kvq_row_bytes(FP8, nkv, 128)).  A lane's 16 dims are 16 contiguous bytes of
// the fp8 row, one uint4; the 8 lanes of a key group read the head's 128 bytes
// and all the same fp32 row scale.
template <int NREP, int FMT>
__global__ void __launch_bounds__(ATTN_DEC_THREADS)
    k_attn_decode_gqa(const bf16 *__restrict__ q, const void *__restrict__ kv_k_raw,
                      const void *__restrict__ kv_v_raw, const void *__restrict__ rel_logits,
                      float *__restrict__ ws, const int *__restrict__ seq_ids,
                      const int *__restrict__ positions, int T, int nq, int nkv,
                      int rel_extent, int window, int ring_cap, int64_t kv_stride,
                      int rel_is_f32, int s_max) {
    constexpr int HD = 128;
    static_assert(ATTN_DEC_THREADS == HD, "the merge gives thread tid dim tid");
    constexpr int UNROLL = (FMT == KVQ_FP8) ? ATTN_GQA_UNROLL_FP8 : ATTN_GQA_UNROLL;
    pdl_trigger();
    pdl_wait_launder(q, kv_k_raw, kv_v_raw, rel_logits, ws, seq_ids, positions);
    const bf16 *__restrict__ kv_k = static_cast<const bf16 *>(kv_k_raw);  // bf16 only
    const bf16 *__restrict__ kv_v = static_cast<const bf16 *>(kv_v_raw);

    const int kv_h = blockIdx.x;
    const int t = blockIdx.y;
    const int sp = blockIdx.z;
    if (kv_h >= nkv || t >= T) return;

    const int p_q = positions[t];
    const int k_start = (window > 0) ? max(0, p_q - window + 1) : 0;
    const int kv_len = p_q - k_start + 1;
    int splits_for_row = min(s_max, (kv_len + ATTN_GQA_SPLIT_KV - 1) / ATTN_GQA_SPLIT_KV);
    if (splits_for_row < 1) splits_for_row = 1;
    if (sp >= splits_for_row) return;
    const int per = (kv_len + splits_for_row - 1) / splits_for_row;
    const int k0 = k_start + sp * per;
    const int k1 = min(p_q + 1, k0 + per);

    const int tid = threadIdx.x;
    const int g = tid >> 3;   // key group 0..15
    const int sub = tid & 7;  // 16-dim slice of the head
    const int slot = seq_ids[t];
    const int64_t slot_stride = (ring_cap > 0) ? ((int64_t)ring_cap * nkv * HD) : kv_stride;
    const int64_t row_stride = (int64_t)nkv * HD;
    const float scale = rsqrtf((float)HD);
    const bf16 *k_base = kv_k + (int64_t)slot * slot_stride + (int64_t)kv_h * HD + sub * 16;
    const bf16 *v_base = kv_v + (int64_t)slot * slot_stride + (int64_t)kv_h * HD + sub * 16;
    // fp8: byte row stride, this slot's start, the head's scale address within a row
    const int row_bytes8 = (FMT == KVQ_FP8) ? kvq_row_bytes(KVQ_FP8, nkv, HD) : 0;
    const uint8_t *k8 = static_cast<const uint8_t *>(kv_k_raw) + (int64_t)slot * kv_stride;
    const uint8_t *v8 = static_cast<const uint8_t *>(kv_v_raw) + (int64_t)slot * kv_stride;
    const int rs_off8 = kvq_rs_off(KVQ_FP8, nkv, HD) + kv_h * 4;

    float qr[NREP][16];
    float acc[NREP][16];
    float m[NREP], l[NREP];
#pragma unroll
    for (int r = 0; r < NREP; ++r) {
        load_bf16x16(q + ((size_t)t * nq + kv_h * NREP + r) * HD + sub * 16, qr[r]);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            qr[r][i] *= scale;
            acc[r][i] = 0.0f;
        }
        m[r] = -INFINITY;
        l[r] = 0.0f;
    }
    const size_t rel_row0 = ((size_t)t * nq + kv_h * NREP) * rel_extent;
    // keys at distance >= rel_extent get no relative logit: most splits of a
    // long global row have none at all
    const bool has_rel = rel_logits != nullptr && rel_extent > 0 && p_q - (k1 - 1) < rel_extent;

    for (int base = k0 + g; base < k1; base += ATTN_GQA_GROUPS * UNROLL) {
        float kf[UNROLL][16], vf[UNROLL][16];
        // fp8: the raw rows and their scales are loaded here, dequantised below
        uint4 kraw[UNROLL], vraw[UNROLL];
        float krs[UNROLL], vrs[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int p_k = base + u * ATTN_GQA_GROUPS;
            if (p_k < k1) {
                if constexpr (FMT == KVQ_FP8) {
                    const uint8_t *kr = k8 + (int64_t)p_k * row_bytes8;
                    const uint8_t *vr = v8 + (int64_t)p_k * row_bytes8;
                    kraw[u] = __ldg(reinterpret_cast<const uint4 *>(kr + kv_h * HD + sub * 16));
                    vraw[u] = __ldg(reinterpret_cast<const uint4 *>(vr + kv_h * HD + sub * 16));
                    krs[u] = __ldg(reinterpret_cast<const float *>(kr + rs_off8));
                    vrs[u] = __ldg(reinterpret_cast<const float *>(vr + rs_off8));
                } else {
                    const int phys = (ring_cap > 0) ? (p_k % ring_cap) : p_k;
                    load_bf16x16(k_base + (int64_t)phys * row_stride, kf[u]);
                    load_bf16x16(v_base + (int64_t)phys * row_stride, vf[u]);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int p_k = base + u * ATTN_GQA_GROUPS;
            if (p_k >= k1) break;  // uniform across the group's 8 lanes
            if constexpr (FMT == KVQ_FP8) {
                kvq_fp8x16(kraw[u], krs[u], kf[u]);
                kvq_fp8x16(vraw[u], vrs[u], vf[u]);
            }
            const int dist = p_q - p_k;
#pragma unroll
            for (int r = 0; r < NREP; ++r) {
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) dot = fmaf(qr[r][i], kf[u][i], dot);
                float s = group8_sum(dot);
                if (has_rel && dist < rel_extent) {
                    const size_t ri = rel_row0 + (size_t)r * rel_extent + dist;
                    s += rel_is_f32 ? static_cast<const float *>(rel_logits)[ri]
                                    : to_f(static_cast<const bf16 *>(rel_logits)[ri]);
                }
                const float m_new = fmaxf(m[r], s);
                const float alpha = (m[r] == -INFINITY) ? 0.0f : expf(m[r] - m_new);
                const float p = (m_new == -INFINITY) ? 0.0f : expf(s - m_new);
                l[r] = l[r] * alpha + p;
#pragma unroll
                for (int i = 0; i < 16; ++i) acc[r][i] = fmaf(p, vf[u][i], acc[r][i] * alpha);
                m[r] = m_new;
            }
        }
    }

    __shared__ float sh_m[ATTN_GQA_GROUPS][NREP];
    __shared__ float sh_l[ATTN_GQA_GROUPS][NREP];
    __shared__ float sh_acc[ATTN_GQA_GROUPS][NREP][HD];
#pragma unroll
    for (int r = 0; r < NREP; ++r) {
        if (sub == 0) {
            sh_m[g][r] = m[r];
            sh_l[g][r] = l[r];
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) sh_acc[g][r][sub * 16 + i] = acc[r][i];
    }
    __syncthreads();

    // merge the 16 groups in fixed order; thread tid owns dim tid of every head
    const int part_stride = 2 + HD;
    for (int r = 0; r < NREP; ++r) {
        const int d = tid;
        float mm = -INFINITY, ll = 0.0f, a = 0.0f;
#pragma unroll 4
        for (int w = 0; w < ATTN_GQA_GROUPS; ++w) {
            const float mw = sh_m[w][r];
            const float lw = sh_l[w][r];
            if (lw == 0.0f && mw == -INFINITY) continue;
            const float m_new = fmaxf(mm, mw);
            const float alpha = (mm == -INFINITY) ? 0.0f : expf(mm - m_new);
            const float beta = expf(mw - m_new);
            a = a * alpha + sh_acc[w][r][d] * beta;
            ll = ll * alpha + lw * beta;
            mm = m_new;
        }
        const int h_q = kv_h * NREP + r;
        float *dst = ws + (((size_t)t * nq + h_q) * s_max + sp) * part_stride;
        if (d == 0) {
            dst[0] = mm;
            dst[1] = ll;
        }
        dst[2 + d] = a;
    }
}

// Combine for k_attn_decode_gqa's partials: the weight of every split is
// computed once (max by tree reduction, then exp), so the per-dim sum over
// splits is a chain of independent loads, not of dependent exps.
__global__ void __launch_bounds__(ATTN_DEC_THREADS)
    k_attn_decode_gqa_comb(const float *__restrict__ ws, const bf16 *__restrict__ sink,
                           const bf16 *__restrict__ gate_attn, bf16 *__restrict__ out,
                           const int *__restrict__ positions, int T, int nq, int window,
                           int s_max) {
    constexpr int HD = 128;
    pdl_trigger();
    pdl_wait_launder(ws, sink, gate_attn, out, positions);

    const int h_q = blockIdx.x;
    const int t = blockIdx.y;
    if (h_q >= nq || t >= T) return;

    const int p_q = positions[t];
    const int k_start = (window > 0) ? max(0, p_q - window + 1) : 0;
    const int kv_len = p_q - k_start + 1;
    int splits = min(s_max, (kv_len + ATTN_GQA_SPLIT_KV - 1) / ATTN_GQA_SPLIT_KV);
    if (splits < 1) splits = 1;

    const int part_stride = 2 + HD;
    const float *base = ws + ((size_t)t * nq + h_q) * s_max * part_stride;
    const float sink_val = (sink != nullptr) ? to_f(sink[(size_t)t * nq + h_q]) : -INFINITY;

    __shared__ float sh_w[ATTN_DEC_MAX_SPLITS_GQA];  // the launcher caps s_max at this
    __shared__ float sh_red[ATTN_DEC_THREADS / 32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // M = max(sink, m_sp)
    float mx = sink_val;
    for (int sp = tid; sp < splits; sp += blockDim.x) {
        const float ms = base[(size_t)sp * part_stride];
        const float ls = base[(size_t)sp * part_stride + 1];
        if (!(ls == 0.0f && ms == -INFINITY)) mx = fmaxf(mx, ms);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) sh_red[warp] = mx;
    __syncthreads();
    float M = sh_red[0];
#pragma unroll
    for (int w = 1; w < ATTN_DEC_THREADS / 32; ++w) M = fmaxf(M, sh_red[w]);
    __syncthreads();

    // weights and L = exp(sink - M) + sum_sp l_sp * w_sp, summed in fixed order
    float lsum = 0.0f;
    for (int sp = tid; sp < splits; sp += blockDim.x) {
        const float ms = base[(size_t)sp * part_stride];
        const float ls = base[(size_t)sp * part_stride + 1];
        const float w = (ls == 0.0f && ms == -INFINITY) ? 0.0f : expf(ms - M);
        sh_w[sp] = w;
        lsum += ls * w;
    }
    lsum = warp_sum(lsum);
    if (lane == 0) sh_red[warp] = lsum;
    __syncthreads();
    float L = (sink != nullptr && M != -INFINITY) ? expf(sink_val - M) : 0.0f;
#pragma unroll
    for (int w = 0; w < ATTN_DEC_THREADS / 32; ++w) L += sh_red[w];

    for (int d = tid; d < HD; d += blockDim.x) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int sp = 0;
        for (; sp + 4 <= splits; sp += 4) {
            a0 = fmaf(base[(size_t)(sp + 0) * part_stride + 2 + d], sh_w[sp + 0], a0);
            a1 = fmaf(base[(size_t)(sp + 1) * part_stride + 2 + d], sh_w[sp + 1], a1);
            a2 = fmaf(base[(size_t)(sp + 2) * part_stride + 2 + d], sh_w[sp + 2], a2);
            a3 = fmaf(base[(size_t)(sp + 3) * part_stride + 2 + d], sh_w[sp + 3], a3);
        }
        for (; sp < splits; ++sp) a0 = fmaf(base[(size_t)sp * part_stride + 2 + d], sh_w[sp], a0);
        const float a = (a0 + a1) + (a2 + a3);
        const size_t oidx = ((size_t)t * nq + h_q) * HD + d;
        const float gt = (gate_attn != nullptr) ? (1.0f / (1.0f + expf(-to_f(gate_attn[oidx])))) : 1.0f;
        const float inv_l = (L > 0.0f) ? (1.0f / L) : 0.0f;
        out[oidx] = to_b((a * inv_l) * gt);
    }
}

// Prefill FlashAttention: MMA QK^T + MMA P@V (mma.m16n8k16) + on-the-fly d_rel bias + sinks + gate.
constexpr int PF_BQ = 64;
constexpr int PF_BK = 32;
constexpr int PF_NT = PF_BK / 8;
constexpr int PF_THREADS = 128;

__device__ __forceinline__ float dot8_bf16_pair(const uint4 &a, const uint4 &b) {
    const __nv_bfloat162 *ab = reinterpret_cast<const __nv_bfloat162 *>(&a);
    const __nv_bfloat162 *bb = reinterpret_cast<const __nv_bfloat162 *>(&b);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fa = __bfloat1622float2(ab[i]);
        const float2 fb = __bfloat1622float2(bb[i]);
        acc = fmaf(fa.x, fb.x, acc);
        acc = fmaf(fa.y, fb.y, acc);
    }
    return acc;
}

// Shared memory of k_attn_prefill_mma.  Q is staged once and held in registers; its
// smem is then reused for the K/V tiles.  bf16: two bf16 tiles, filled with cp.async one
// tile ahead (#52).  fp8: one bf16 tile that the dequant fills from two raw-byte staging
// buffers (+ their row scales), which cp.async fills one tile ahead: 34,304 B at HD 128,
// below bf16's 34,816, so the kernel's occupancy is unchanged.
template <int HD, int FMT>
union PfSmem;
template <int HD>
union PfSmem<HD, KVQ_BF16> {
    bf16 Qs[PF_BQ][HD + 8];
    struct {
        bf16 K[2][PF_BK][HD + 8];
        bf16 V[2][PF_BK][HD + 8];
    } kv;
};
template <int HD>
union PfSmem<HD, KVQ_FP8> {
    bf16 Qs[PF_BQ][HD + 8];
    struct {
        bf16 K[PF_BK][HD + 8];
        bf16 V[PF_BK][HD + 8];
        uint8_t Kr[2][PF_BK][HD];
        uint8_t Vr[2][PF_BK][HD];
        float Krs[2][PF_BK];
        float Vrs[2][PF_BK];
    } kv;
};

// FMT: KVQ_BF16, or KVQ_FP8 (ring_cap == 0, `kv_stride` in bytes, rows of
// kvq_row_bytes(FP8, nkv, HD)): the cache is read as f32(bf16(f32(e4m3) * rs)), staged
// raw and dequantised into the bf16 tile the (unchanged) MMA code reads.
template <int HD, int FMT>
__global__ void __launch_bounds__(PF_THREADS, 2)
k_attn_prefill_mma(const bf16 *__restrict__ q, const bf16 *__restrict__ r,
                   const bf16 *__restrict__ rel_proj, const bf16 *__restrict__ sink,
                   const bf16 *__restrict__ gate_attn, const void *__restrict__ kv_k_raw,
                   const void *__restrict__ kv_v_raw, const bf16 *__restrict__ ws_k,
                   const bf16 *__restrict__ ws_v, bf16 *__restrict__ out,
                   const int *__restrict__ seq_ids, const int *__restrict__ positions, int T,
                   int nq, int nkv, int d_rel, int rel_extent, int window, int ring_cap,
                   int64_t kv_stride, int rel_transposed) {
    static_assert(HD % 16 == 0, "HD must be a multiple of 16");
    pdl_trigger();
    pdl_wait_launder(q, r, rel_proj, sink, gate_attn, kv_k_raw, kv_v_raw, ws_k, ws_v, out, seq_ids,
                     positions);
    const bf16 *__restrict__ kv_k = static_cast<const bf16 *>(kv_k_raw);  // bf16 only
    const bf16 *__restrict__ kv_v = static_cast<const bf16 *>(kv_v_raw);

    constexpr int MMA_LD = HD + 8;  // 72 (HD=64) or 136 (HD=128): 0 ldmatrix bank conflicts
    constexpr int MMA_KT = HD / 16;
    constexpr int MMA_OT = HD / 8;

    static_assert(MMA_LD == HD + 8, "PfSmem's row width");
    __shared__ __align__(16) PfSmem<HD, FMT> qv_smem;
    __shared__ __align__(16) bf16 Rs[PF_BQ][32];
    __shared__ int sh_slot[PF_BQ];
    __shared__ int sh_pq[PF_BQ];
    __shared__ int sh_klo[PF_BQ];

    const int qt0 = blockIdx.x * PF_BQ;
    const int h_q = blockIdx.y;
    if (qt0 >= T || h_q >= nq) return;

    const int nr = min(PF_BQ, T - qt0);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int R = warp * 16;
    const int n_rep = nq / nkv;
    const int kv_h = h_q / n_rep;
    const float scale = rsqrtf((float)HD);
    const int64_t slot_stride = (ring_cap > 0) ? ((int64_t)ring_cap * nkv * HD) : kv_stride;
    constexpr float LOG2_E = 1.4426950408889634f;

    if (tid < PF_BQ) {
        if (tid < nr) {
            const int pq = positions[qt0 + tid];
            sh_slot[tid] = seq_ids[qt0 + tid];
            sh_pq[tid] = pq;
            sh_klo[tid] = (window > 0) ? max(0, pq - window + 1) : 0;
        } else {
            sh_slot[tid] = -1;
            sh_pq[tid] = -1;
            sh_klo[tid] = 0;
        }
    }

    {
        constexpr int PER_ROW = HD / 8;
        constexpr int TOTAL = PF_BQ * PER_ROW;
        for (int i = tid; i < TOTAL; i += PF_THREADS) {
            const int row = i / PER_ROW;
            const int g = i - row * PER_ROW;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (row < nr) {
                const bf16 *qp = q + ((size_t)(qt0 + row) * nq + h_q) * HD + 8 * g;
                v = *reinterpret_cast<const uint4 *>(qp);
            }
            *reinterpret_cast<uint4 *>(&qv_smem.Qs[row][8 * g]) = v;
        }
    }

    const bool use_r_smem = (r != nullptr && rel_proj != nullptr && d_rel > 0 && d_rel <= 32);
    if (use_r_smem) {
        for (int i = tid; i < nr * d_rel; i += PF_THREADS) {
            const int row = i / d_rel;
            const int u = i - row * d_rel;
            Rs[row][u] = r[((size_t)(qt0 + row) * nq + h_q) * d_rel + u];
        }
    }
    __syncthreads();

    const int ld_row = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ld_col = (lane >> 4) * 8;

    uint32_t qf[MMA_KT][4];
#pragma unroll
    for (int i = 0; i < MMA_KT; ++i) {
        ty_ldm4(qf[i], &qv_smem.Qs[R + ld_row][16 * i + ld_col]);
    }
    __syncthreads();  // all warps hold Q in registers before the K/V buffers overwrite Qs

    const int row0 = R + (lane >> 2);
    const int row1 = row0 + 8;
    const int mykey = 2 * (lane & 3);
    const bool rel_t_vec16 =
        rel_transposed && (d_rel == 16) && ((((uintptr_t)rel_proj) & 15) == 0);

    float m_i[2];
    float l_i[2];
    m_i[0] = (row0 < nr && sink != nullptr)
                 ? (to_f(sink[(size_t)(qt0 + row0) * nq + h_q]) * LOG2_E)
                 : -INFINITY;
    m_i[1] = (row1 < nr && sink != nullptr)
                 ? (to_f(sink[(size_t)(qt0 + row1) * nq + h_q]) * LOG2_E)
                 : -INFINITY;
    l_i[0] = (row0 < nr && sink != nullptr) ? 1.0f : 0.0f;
    l_i[1] = (row1 < nr && sink != nullptr) ? 1.0f : 0.0f;

    float acc[MMA_OT][4];
#pragma unroll
    for (int i = 0; i < MMA_OT; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[i][e] = 0.0f;

    int run_r0 = 0;
    while (run_r0 < nr) {
        const int run_slot = sh_slot[run_r0];
        int run_r1 = run_r0 + 1;
        while (run_r1 < nr && sh_slot[run_r1] == run_slot) ++run_r1;

        int run_kmin = sh_klo[run_r0];
        int run_kmax = sh_pq[run_r0];
        for (int rr = run_r0 + 1; rr < run_r1; ++rr) {
            if (sh_klo[rr] < run_kmin) run_kmin = sh_klo[rr];
            if (sh_pq[rr] > run_kmax) run_kmax = sh_pq[rr];
        }

        const int t_ref = qt0 + run_r0;
        const int p_ref = sh_pq[run_r0];
        const bf16 *k_slot_base = kv_k + (int64_t)run_slot * slot_stride + (int64_t)kv_h * HD;
        const bf16 *v_slot_base = kv_v + (int64_t)run_slot * slot_stride + (int64_t)kv_h * HD;
        // fp8: this slot's rows (`row_bytes` apart); the head's values start at kv_h * HD,
        // its row scale at rs_off
        const int row_bytes8 = (FMT == KVQ_FP8) ? kvq_row_bytes(KVQ_FP8, nkv, HD) : 0;
        const uint8_t *k_slot8 = static_cast<const uint8_t *>(kv_k_raw) + (int64_t)run_slot * kv_stride;
        const uint8_t *v_slot8 = static_cast<const uint8_t *>(kv_v_raw) + (int64_t)run_slot * kv_stride;
        const int rs_off8 = kvq_rs_off(KVQ_FP8, nkv, HD) + kv_h * 4;

        const bool active0 = (row0 >= run_r0 && row0 < run_r1);
        const bool active1 = (row1 >= run_r0 && row1 < run_r1);
        const int pq0 = active0 ? sh_pq[row0] : -1;
        const int klo0 = active0 ? sh_klo[row0] : 0;
        const int pq1 = active1 ? sh_pq[row1] : -1;
        const int klo1 = active1 ? sh_klo[row1] : 0;

        int wkmin = 0x7fffffff;
        int wkmax = -1;
        const int wr_lo = max(R, run_r0);
        const int wr_hi = min(R + 16, run_r1);
        for (int rr = wr_lo; rr < wr_hi; ++rr) {
            wkmin = min(wkmin, sh_klo[rr]);
            wkmax = max(wkmax, sh_pq[rr]);
        }

        // queue the cp.async copies of the tile starting at key kb into buffer buf
        auto issue = [&](int kb, int buf) {
            const int kc = min(PF_BK, run_kmax - kb + 1);
            if constexpr (FMT == KVQ_FP8) {
                // value bytes: HD / 16 sixteen-byte copies per row; one 4-byte copy of the
                // row scale per row.  An invalid row is zero-filled (codes and scale), so
                // it dequantises to 0 as bf16's zero fill is 0.
                constexpr int PER_ROW8 = HD / 16;
                constexpr int TOTAL8 = PF_BK * PER_ROW8;
                for (int i = tid; i < TOTAL8; i += PF_THREADS) {
                    const int krow = i / PER_ROW8;
                    const int g = i - krow * PER_ROW8;
                    const bool valid = krow < kc;
                    const int64_t off = valid ? (int64_t)(kb + krow) * row_bytes8 : 0;
                    ty_cp_async_16(&qv_smem.kv.Kr[buf][krow][16 * g], k_slot8 + off + kv_h * HD + 16 * g, valid);
                    ty_cp_async_16(&qv_smem.kv.Vr[buf][krow][16 * g], v_slot8 + off + kv_h * HD + 16 * g, valid);
                }
                for (int krow = tid; krow < PF_BK; krow += PF_THREADS) {
                    const bool valid = krow < kc;
                    const int64_t off = valid ? (int64_t)(kb + krow) * row_bytes8 : 0;
                    ty_cp_async_4(&qv_smem.kv.Krs[buf][krow], k_slot8 + off + rs_off8, valid);
                    ty_cp_async_4(&qv_smem.kv.Vrs[buf][krow], v_slot8 + off + rs_off8, valid);
                }
                ty_cp_async_commit();
                return;
            }
            constexpr int PER_ROW = HD / 8;
            constexpr int TOTAL = PF_BK * PER_ROW;
            for (int i = tid; i < TOTAL; i += PF_THREADS) {
                const int krow = i / PER_ROW;
                const int g = i - krow * PER_ROW;
                // zero-filled rows still need an aligned, mapped source address:
                // ws_k / ws_v are checked non-null for SWA, kv_k / kv_v may not be
                const bf16 *ks = (ring_cap > 0) ? ws_k : k_slot_base;
                const bf16 *vs = (ring_cap > 0) ? ws_v : v_slot_base;
                const bool valid = krow < kc;
                if (valid) {
                    const int pk = kb + krow;
                    if (ring_cap == 0) {
                        const int64_t off = (int64_t)pk * nkv * HD;
                        ks = k_slot_base + off;
                        vs = v_slot_base + off;
                    } else {
                        const int64_t ws_row = (int64_t)t_ref + (int64_t)(pk - p_ref);
                        const bool in_ws = (ws_row >= 0 && ws_row < T &&
                                            seq_ids[ws_row] == run_slot && positions[ws_row] == pk);
                        if (in_ws) {
                            const size_t off = ((size_t)ws_row * nkv + kv_h) * HD;
                            ks = ws_k + off;
                            vs = ws_v + off;
                        } else {
                            const int64_t off = (int64_t)(pk % ring_cap) * nkv * HD;
                            ks = k_slot_base + off;
                            vs = v_slot_base + off;
                        }
                    }
                }
                // invalid rows are zero-filled (src-size 0: nothing is read)
                if constexpr (FMT == KVQ_BF16) {
                    ty_cp_async_16(&qv_smem.kv.K[buf][krow][8 * g], ks + 8 * g, valid);
                    ty_cp_async_16(&qv_smem.kv.V[buf][krow][8 * g], vs + 8 * g, valid);
                }
            }
            ty_cp_async_commit();
        };

        // an empty key range (no valid position) queues nothing
        if (run_kmin <= run_kmax) issue(run_kmin, 0);
        int buf = 0;
        for (int kb = run_kmin; kb <= run_kmax; kb += PF_BK, buf ^= 1) {
            const int kc = min(PF_BK, run_kmax - kb + 1);
            if (kb + PF_BK <= run_kmax) {
                issue(kb + PF_BK, buf ^ 1);
                ty_cp_async_wait<1>();  // tile kb landed, kb + PF_BK may still be in flight
            } else {
                ty_cp_async_wait<0>();  // last tile: nothing left in flight
            }
            __syncthreads();
            if constexpr (FMT == KVQ_FP8) {
                // dequantise the staged raw tile into the one bf16 tile: 8 elements per item,
                // K items then V items.  This and the sync after it sit outside the
                // per-warp skip below: every thread takes part.
                constexpr int ITEMS = PF_BK * (HD / 8);
                for (int i = tid; i < 2 * ITEMS; i += PF_THREADS) {
                    const bool isv = i >= ITEMS;
                    const int rem = isv ? i - ITEMS : i;
                    const int krow = rem / (HD / 8);
                    const int g = rem - krow * (HD / 8);
                    const uint2 raw = *reinterpret_cast<const uint2 *>(isv ? &qv_smem.kv.Vr[buf][krow][8 * g]
                                                                           : &qv_smem.kv.Kr[buf][krow][8 * g]);
                    const float rs = isv ? qv_smem.kv.Vrs[buf][krow] : qv_smem.kv.Krs[buf][krow];
                    const uint32_t w[2] = {raw.x, raw.y};
                    uint32_t pk[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f = kvq_e4m3x2((uint16_t)((w[j >> 1] >> (16 * (j & 1))) & 0xffffu));
                        const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * rs, f.y * rs);
                        pk[j] = *reinterpret_cast<const uint32_t *>(&b);
                    }
                    *reinterpret_cast<uint4 *>(isv ? &qv_smem.kv.V[krow][8 * g] : &qv_smem.kv.K[krow][8 * g]) =
                        make_uint4(pk[0], pk[1], pk[2], pk[3]);
                }
                __syncthreads();
            }
            auto &Ks = [&]() -> auto & {
                if constexpr (FMT == KVQ_FP8) return qv_smem.kv.K;
                else return qv_smem.kv.K[buf];
            }();
            auto &Vs = [&]() -> auto & {
                if constexpr (FMT == KVQ_FP8) return qv_smem.kv.V;
                else return qv_smem.kv.V[buf];
            }();

            const bool warp_skip = (wkmax < kb) || (wkmin > kb + kc - 1);
            if (!warp_skip) {
                float s[PF_NT][4];
#pragma unroll
                for (int j = 0; j < PF_NT; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) s[j][e] = 0.0f;

#pragma unroll
                for (int i = 0; i < MMA_KT; ++i) {
#pragma unroll
                    for (int j2 = 0; j2 < PF_NT / 2; ++j2) {
                        uint32_t kf[4];
                        ty_ldm4(kf, &Ks[8 * (2 * j2) + ld_row][16 * i + ld_col]);
                        uint32_t kb0[2] = {kf[0], kf[2]};
                        uint32_t kb1[2] = {kf[1], kf[3]};
                        ty_mma16816(s[2 * j2], qf[i], kb0);
                        ty_mma16816(s[2 * j2 + 1], qf[i], kb1);
                    }
                }

                auto compute_bias = [&](int r_local, int dist) -> float {
                    if (rel_t_vec16 && use_r_smem) {
                        const uint4 r_a = *reinterpret_cast<const uint4 *>(&Rs[r_local][0]);
                        const uint4 r_b = *reinterpret_cast<const uint4 *>(&Rs[r_local][8]);
                        const uint4 *rp =
                            reinterpret_cast<const uint4 *>(rel_proj + (size_t)dist * 16);
                        const uint4 p_a = __ldg(rp);
                        const uint4 p_b = __ldg(rp + 1);
                        return dot8_bf16_pair(r_a, p_a) + dot8_bf16_pair(r_b, p_b);
                    }
                    float bias = 0.0f;
                    if (use_r_smem) {
                        if (rel_transposed) {
                            const bf16 *rp = rel_proj + (size_t)dist * d_rel;
                            for (int u = 0; u < d_rel; ++u) {
                                bias = fmaf(to_f(Rs[r_local][u]), to_f(__ldg(&rp[u])), bias);
                            }
                        } else {
                            for (int u = 0; u < d_rel; ++u) {
                                bias = fmaf(to_f(Rs[r_local][u]),
                                            to_f(__ldg(&rel_proj[(size_t)u * rel_extent + dist])),
                                            bias);
                            }
                        }
                    } else {
                        const bf16 *rr = r + ((size_t)(qt0 + r_local) * nq + h_q) * d_rel;
                        if (rel_transposed) {
                            const bf16 *rp = rel_proj + (size_t)dist * d_rel;
                            for (int u = 0; u < d_rel; ++u) {
                                bias = fmaf(to_f(rr[u]), to_f(__ldg(&rp[u])), bias);
                            }
                        } else {
                            for (int u = 0; u < d_rel; ++u) {
                                bias = fmaf(to_f(rr[u]),
                                            to_f(__ldg(&rel_proj[(size_t)u * rel_extent + dist])),
                                            bias);
                            }
                        }
                    }
                    return bias;
                };

                float tmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
                for (int j = 0; j < PF_NT; ++j) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int kcol = 8 * j + mykey + (e & 1);
                        const int pk = kb + kcol;
                        const bool is_r0 = (e < 2);
                        const int pq = is_r0 ? pq0 : pq1;
                        const int klo = is_r0 ? klo0 : klo1;
                        const bool ok = (is_r0 ? active0 : active1) && (kcol < kc) && (pk >= klo) &&
                                        (pk <= pq);
                        float sc = -INFINITY;
                        if (ok) {
                            sc = s[j][e] * scale;
                            const int dist = pq - pk;
                            if (rel_proj != nullptr && r != nullptr && dist >= 0 &&
                                dist < rel_extent) {
                                sc += compute_bias(is_r0 ? row0 : row1, dist);
                            }
                            sc *= LOG2_E;
                        }
                        s[j][e] = sc;
                        tmax[e >> 1] = fmaxf(tmax[e >> 1], sc);
                    }
                }
#pragma unroll
                for (int off = 1; off <= 2; off <<= 1) {
                    tmax[0] = fmaxf(tmax[0], __shfl_xor_sync(0xffffffffu, tmax[0], off));
                    tmax[1] = fmaxf(tmax[1], __shfl_xor_sync(0xffffffffu, tmax[1], off));
                }

                float corr[2];
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const float newm = fmaxf(m_i[rr], tmax[rr]);
                    corr[rr] = (m_i[rr] == -INFINITY) ? 0.0f : exp2f(m_i[rr] - newm);
                    m_i[rr] = newm;
                }

                float tsum[2] = {0.0f, 0.0f};
#pragma unroll
                for (int j = 0; j < PF_NT; ++j) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float p = (s[j][e] == -INFINITY) ? 0.0f : exp2f(s[j][e] - m_i[e >> 1]);
                        s[j][e] = p;
                        tsum[e >> 1] += p;
                    }
                }
#pragma unroll
                for (int off = 1; off <= 2; off <<= 1) {
                    tsum[0] += __shfl_xor_sync(0xffffffffu, tsum[0], off);
                    tsum[1] += __shfl_xor_sync(0xffffffffu, tsum[1], off);
                }
                l_i[0] = l_i[0] * corr[0] + tsum[0];
                l_i[1] = l_i[1] * corr[1] + tsum[1];

#pragma unroll
                for (int i = 0; i < MMA_OT; ++i) {
                    acc[i][0] *= corr[0];
                    acc[i][1] *= corr[0];
                    acc[i][2] *= corr[1];
                    acc[i][3] *= corr[1];
                }

#pragma unroll
                for (int m = 0; m < PF_BK / 16; ++m) {
                    uint32_t pf[4];
                    pf[0] = ty_pack2(s[2 * m][0], s[2 * m][1]);
                    pf[1] = ty_pack2(s[2 * m][2], s[2 * m][3]);
                    pf[2] = ty_pack2(s[2 * m + 1][0], s[2 * m + 1][1]);
                    pf[3] = ty_pack2(s[2 * m + 1][2], s[2 * m + 1][3]);
                    const int vrow = 16 * m + ld_row;
#pragma unroll
                    for (int d2 = 0; d2 < MMA_OT / 2; ++d2) {
                        uint32_t vf[4];
                        ty_ldm4t(vf, &Vs[vrow][16 * d2 + ld_col]);
                        uint32_t vb0[2] = {vf[0], vf[1]};
                        uint32_t vb1[2] = {vf[2], vf[3]};
                        ty_mma16816(acc[2 * d2], pf, vb0);
                        ty_mma16816(acc[2 * d2 + 1], pf, vb1);
                    }
                }
            }
            __syncthreads();
        }
        run_r0 = run_r1;
    }

    const float inv0 = (l_i[0] > 0.0f) ? (1.0f / l_i[0]) : 0.0f;
    const float inv1 = (l_i[1] > 0.0f) ? (1.0f / l_i[1]) : 0.0f;
    const int col0 = 2 * (lane & 3);
#pragma unroll
    for (int i = 0; i < MMA_OT; ++i) {
        const int c = 8 * i + col0;
        if (row0 < nr) {
            const size_t oidx = ((size_t)(qt0 + row0) * nq + h_q) * HD + c;
            float g0 = 1.0f, g1 = 1.0f;
            if (gate_attn != nullptr) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162 *>(gate_attn + oidx);
                const float2 gf = __bfloat1622float2(gv);
                g0 = 1.0f / (1.0f + expf(-gf.x));
                g1 = 1.0f / (1.0f + expf(-gf.y));
            }
            *reinterpret_cast<__nv_bfloat162 *>(out + oidx) =
                __floats2bfloat162_rn((acc[i][0] * inv0) * g0, (acc[i][1] * inv0) * g1);
        }
        if (row1 < nr) {
            const size_t oidx = ((size_t)(qt0 + row1) * nq + h_q) * HD + c;
            float g0 = 1.0f, g1 = 1.0f;
            if (gate_attn != nullptr) {
                const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162 *>(gate_attn + oidx);
                const float2 gf = __bfloat1622float2(gv);
                g0 = 1.0f / (1.0f + expf(-gf.x));
                g1 = 1.0f / (1.0f + expf(-gf.y));
            }
            *reinterpret_cast<__nv_bfloat162 *>(out + oidx) =
                __floats2bfloat162_rn((acc[i][2] * inv1) * g0, (acc[i][3] * inv1) * g1);
        }
    }
}

// Generic SIMT fallback for arbitrary head_dim (not 64 or 128).
// FMT as in k_attn_prefill_mma: KVQ_FP8 reads the global cache (ring_cap == 0, byte
// `kv_stride`) with kvq_round after each element's load.
template <int FMT>
__global__ void k_attn_prefill_simt(const bf16 *__restrict__ q, const bf16 *__restrict__ r,
                                    const bf16 *__restrict__ rel_proj,
                                    const bf16 *__restrict__ sink,
                                    const bf16 *__restrict__ gate_attn,
                                    const void *__restrict__ kv_k_raw, const void *__restrict__ kv_v_raw,
                                    const bf16 *__restrict__ ws_k, const bf16 *__restrict__ ws_v,
                                    bf16 *__restrict__ out, const int *__restrict__ seq_ids,
                                    const int *__restrict__ positions, int T, int nq, int nkv,
                                    int hd, int d_rel, int rel_extent, int window, int ring_cap,
                                    int64_t kv_stride, int rel_transposed) {
    pdl_trigger();
    pdl_wait_launder(q, r, rel_proj, sink, gate_attn, kv_k_raw, kv_v_raw, ws_k, ws_v, out, seq_ids,
                     positions);
    const bf16 *__restrict__ kv_k = static_cast<const bf16 *>(kv_k_raw);  // bf16 only
    const bf16 *__restrict__ kv_v = static_cast<const bf16 *>(kv_v_raw);

    const int t = blockIdx.x;
    const int h_q = blockIdx.y;
    if (t >= T || h_q >= nq) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_rep = nq / nkv;
    const int kv_h = h_q / n_rep;
    const int slot = seq_ids[t];
    const int p_q = positions[t];
    const int k_start = (window > 0) ? max(0, p_q - window + 1) : 0;
    const float scale = rsqrtf((float)hd);
    const int64_t slot_stride = (ring_cap > 0) ? ((int64_t)ring_cap * nkv * hd) : kv_stride;

    const bf16 *qp = q + ((size_t)t * nq + h_q) * hd;
    const bf16 *rp = (r != nullptr) ? (r + ((size_t)t * nq + h_q) * d_rel) : nullptr;
    const bf16 *k_slot_base = kv_k + (int64_t)slot * slot_stride + (int64_t)kv_h * hd;
    const bf16 *v_slot_base = kv_v + (int64_t)slot * slot_stride + (int64_t)kv_h * hd;

    constexpr int MAX_D_LANE = 8;
    float q_reg[MAX_D_LANE];
    float acc[MAX_D_LANE];
    int j = 0;
    for (int d = lane; d < hd; d += 32, ++j) {
        q_reg[j] = to_f(qp[d]);
        acc[j] = 0.0f;
    }

    float m_w = (warp == 0 && sink != nullptr) ? to_f(sink[(size_t)t * nq + h_q]) : -INFINITY;
    float l_w = (warp == 0 && sink != nullptr) ? 1.0f : 0.0f;

    for (int p_k = k_start + warp; p_k <= p_q; p_k += ATTN_DEC_WARPS) {
        const bf16 *kp;
        const bf16 *vp;
        if (ring_cap == 0) {
            kp = k_slot_base + (int64_t)p_k * nkv * hd;
            vp = v_slot_base + (int64_t)p_k * nkv * hd;
        } else {
            const int64_t ws_row = (int64_t)t - (int64_t)(p_q - p_k);
            const bool in_ws = (ws_row >= 0 && ws_row < T && seq_ids[ws_row] == slot &&
                                positions[ws_row] == p_k);
            if (in_ws) {
                const size_t off = ((size_t)ws_row * nkv + kv_h) * hd;
                kp = ws_k + off;
                vp = ws_v + off;
            } else {
                const int64_t off = (int64_t)(p_k % ring_cap) * nkv * hd;
                kp = k_slot_base + off;
                vp = v_slot_base + off;
            }
        }

        float dot = 0.0f;
        j = 0;
        if constexpr (FMT == KVQ_FP8) {
            const uint8_t *krow = static_cast<const uint8_t *>(kv_k_raw) + (int64_t)slot * kv_stride +
                                  (int64_t)p_k * kvq_row_bytes(KVQ_FP8, nkv, hd);
            const float rs = *reinterpret_cast<const float *>(krow + kvq_rs_off(KVQ_FP8, nkv, hd) + kv_h * 4);
            for (int d = lane; d < hd; d += 32, ++j) dot += q_reg[j] * kvq_round(kvq_e4m3(krow[kv_h * hd + d]), rs);
        } else {
            for (int d = lane; d < hd; d += 32, ++j) dot += q_reg[j] * to_f(kp[d]);
        }
        dot = warp_sum(dot);
        float s = dot * scale;
        const int dist = p_q - p_k;
        if (rel_proj != nullptr && rp != nullptr && dist >= 0 && dist < rel_extent) {
            float bias = 0.0f;
            if (rel_transposed) {
                const bf16 *rpp = rel_proj + (size_t)dist * d_rel;
                for (int u = 0; u < d_rel; ++u) {
                    bias += to_f(rp[u]) * to_f(__ldg(&rpp[u]));
                }
            } else {
                for (int u = 0; u < d_rel; ++u) {
                    bias += to_f(rp[u]) * to_f(__ldg(&rel_proj[(size_t)u * rel_extent + dist]));
                }
            }
            s += bias;
        }

        const float m_new = fmaxf(m_w, s);
        const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
        const float p = expf(s - m_new);
        l_w = l_w * alpha + p;
        j = 0;
        if constexpr (FMT == KVQ_FP8) {
            const uint8_t *vrow = static_cast<const uint8_t *>(kv_v_raw) + (int64_t)slot * kv_stride +
                                  (int64_t)p_k * kvq_row_bytes(KVQ_FP8, nkv, hd);
            const float rs = *reinterpret_cast<const float *>(vrow + kvq_rs_off(KVQ_FP8, nkv, hd) + kv_h * 4);
            for (int d = lane; d < hd; d += 32, ++j)
                acc[j] = acc[j] * alpha + p * kvq_round(kvq_e4m3(vrow[kv_h * hd + d]), rs);
        } else {
            for (int d = lane; d < hd; d += 32, ++j) acc[j] = acc[j] * alpha + p * to_f(vp[d]);
        }
        m_w = m_new;
    }

    __shared__ float sh_m[ATTN_DEC_WARPS];
    __shared__ float sh_l[ATTN_DEC_WARPS];
    __shared__ float sh_acc[ATTN_DEC_WARPS][256];
    if (lane == 0) {
        sh_m[warp] = m_w;
        sh_l[warp] = l_w;
    }
    j = 0;
    for (int d = lane; d < hd; d += 32, ++j) sh_acc[warp][d] = acc[j];
    __syncthreads();

    for (int d = tid; d < hd; d += blockDim.x) {
        float m = sh_m[0], l = sh_l[0], a = sh_acc[0][d];
#pragma unroll
        for (int w = 1; w < ATTN_DEC_WARPS; ++w) {
            if (sh_l[w] == 0.0f && sh_m[w] == -INFINITY) continue;
            float m_new = fmaxf(m, sh_m[w]);
            float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
            float beta = expf(sh_m[w] - m_new);
            a = a * alpha + sh_acc[w][d] * beta;
            l = l * alpha + sh_l[w] * beta;
            m = m_new;
        }
        const size_t oidx = ((size_t)t * nq + h_q) * hd + d;
        const float g = (gate_attn != nullptr) ? (1.0f / (1.0f + expf(-to_f(gate_attn[oidx])))) : 1.0f;
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        out[oidx] = to_b((a * inv_l) * g);
    }
}

__global__ void k_rel_logits(const bf16 *__restrict__ r, const bf16 *__restrict__ proj,
                             const int *__restrict__ positions, float *__restrict__ out, int T,
                             int nq, int d_rel, int rel_extent) {
    pdl_trigger();
    pdl_wait_launder(r, proj, positions, out);

    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    if (h >= nq || t >= T) return;

    const int max_d = (positions != nullptr) ? min(rel_extent - 1, positions[t]) : (rel_extent - 1);
    if ((int)(blockIdx.x * blockDim.x) > max_d) return;

    __shared__ float sh_r[64];
    const bf16 *rp = r + ((size_t)t * nq + h) * d_rel;

    if (d_rel <= 64) {
        if (threadIdx.x < d_rel) sh_r[threadIdx.x] = to_f(rp[threadIdx.x]);
        __syncthreads();
        if (d > max_d) return;
        float acc = 0.0f;
        for (int j = 0; j < d_rel; ++j) {
            acc = fmaf(sh_r[j], to_f(__ldg(&proj[(size_t)j * rel_extent + d])), acc);
        }
        out[((size_t)t * nq + h) * rel_extent + d] = acc;
    } else {
        if (d > max_d) return;
        float acc = 0.0f;
        for (int j = 0; j < d_rel; ++j) {
            acc = fmaf(to_f(rp[j]), to_f(__ldg(&proj[(size_t)j * rel_extent + d])), acc);
        }
        out[((size_t)t * nq + h) * rel_extent + d] = acc;
    }
}

}  // namespace

// ============================================================================
// C ABI Entry Points
// ============================================================================

extern "C" size_t ty_inkling_attn_decode_workspace_bytes(int max_T, int nq, int hd,
                                                         int max_splits) {
    if (max_T <= 0 || nq <= 0 || hd <= 0 || max_splits <= 1) return 0;
    return (size_t)max_T * nq * max_splits * (size_t)(2 + hd) * sizeof(float);
}

extern "C" int ty_inkling_attn_decode(const void *q, const void *kv_k, const void *kv_v,
                                      const void *rel_logits, const void *sink,
                                      const void *gate_attn, void *out, const int *seq_ids,
                                      const int *positions, void *workspace, size_t workspace_bytes,
                                      int T, int nq, int nkv, int hd, int rel_extent, int window,
                                      int ring_cap, int kv_fmt, int64_t kv_slot_bytes,
                                      int rel_is_f32, int max_splits, void *stream) {
    if (T <= 0) return 0;
    if (nq <= 0 || nkv <= 0 || (nq % nkv) != 0 || hd <= 0 || hd > 256) return -1;
    const int64_t kv_stride = kv_stride_units(kv_fmt, kv_slot_bytes, ring_cap, hd, kv_k, kv_v);
    if (kv_stride < 0) return -1;
    const bool fp8 = kv_fmt == KVQ_FP8;

    // grouped path (#52): hd 128, 16-byte aligned rows, up to 4 q heads per kv head
    // (kv_stride is in elements for bf16, bytes for fp8: 16 bytes either way)
    const int nrep = nq / nkv;
    const bool gqa =
        (hd == 128) && nrep >= 1 && nrep <= 4 && (ring_cap > 0 || (kv_stride & (fp8 ? 15 : 7)) == 0) &&
        (((((uintptr_t)q) | ((uintptr_t)kv_k) | ((uintptr_t)kv_v)) & 15) == 0);
    int g_max = std::min(max_splits, ATTN_DEC_MAX_SPLITS_GQA);
    if (window > 0) g_max = std::min(g_max, (window + ATTN_GQA_SPLIT_KV - 1) / ATTN_GQA_SPLIT_KV);
    if (workspace != nullptr && gqa && g_max > 1) {
        const int s_max = g_max;
        size_t need = ty_inkling_attn_decode_workspace_bytes(T, nq, hd, s_max);
        if (workspace_bytes < need) return -1;
        auto launch = [&](auto kern) {
            return launch_pdl(kern, dim3(nkv, T, s_max), dim3(ATTN_DEC_THREADS), 0,
                              (cudaStream_t)stream, (const bf16 *)q, kv_k, kv_v, rel_logits,
                              (float *)workspace, seq_ids, positions, T, nq, nkv, rel_extent,
                              window, ring_cap, kv_stride, rel_is_f32, s_max);
        };
        switch (nrep) {
            case 1: TY_CHECK(fp8 ? launch(k_attn_decode_gqa<1, KVQ_FP8>) : launch(k_attn_decode_gqa<1, KVQ_BF16>)); break;
            case 2: TY_CHECK(fp8 ? launch(k_attn_decode_gqa<2, KVQ_FP8>) : launch(k_attn_decode_gqa<2, KVQ_BF16>)); break;
            case 3: TY_CHECK(fp8 ? launch(k_attn_decode_gqa<3, KVQ_FP8>) : launch(k_attn_decode_gqa<3, KVQ_BF16>)); break;
            default: TY_CHECK(fp8 ? launch(k_attn_decode_gqa<4, KVQ_FP8>) : launch(k_attn_decode_gqa<4, KVQ_BF16>)); break;
        }
        TY_CHECK(launch_pdl(k_attn_decode_gqa_comb, dim3(nq, T), dim3(ATTN_DEC_THREADS), 0,
                            (cudaStream_t)stream, (const float *)workspace, (const bf16 *)sink,
                            (const bf16 *)gate_attn, (bf16 *)out, positions, T, nq, window,
                            s_max));
        return 0;
    }

    // the per-q-head kernel keeps its old cap of 8 splits of >= 256 keys
    int s_max = std::min(max_splits, 8);
    if (window > 0) {
        int win_splits = (window + ATTN_DEC_SPLIT_KV - 1) / ATTN_DEC_SPLIT_KV;
        if (win_splits < s_max) s_max = win_splits;
    }

    const bool hd128_vec =
        (hd == 128) && (ring_cap > 0 || (kv_stride & 3) == 0) &&
        (((((uintptr_t)q) | ((uintptr_t)kv_k) | ((uintptr_t)kv_v)) & 7) == 0);

    if (workspace != nullptr && s_max > 1) {
        size_t need = ty_inkling_attn_decode_workspace_bytes(T, nq, hd, s_max);
        if (workspace_bytes < need) return -1;
        auto launch = [&](auto kern) {
            return launch_pdl(kern, dim3(nq, T, s_max), dim3(ATTN_DEC_THREADS), 0,
                              (cudaStream_t)stream, (const bf16 *)q, kv_k, kv_v, rel_logits,
                              (const bf16 *)sink, (const bf16 *)gate_attn, workspace, seq_ids,
                              positions, T, nq, nkv, hd, rel_extent, window, ring_cap, kv_stride,
                              rel_is_f32, s_max);
        };
        if (hd128_vec) {
            TY_CHECK(fp8 ? launch(k_attn_decode<true, 128, KVQ_FP8>) : launch(k_attn_decode<true, 128, KVQ_BF16>));
        } else {
            TY_CHECK(fp8 ? launch(k_attn_decode<true, 0, KVQ_FP8>) : launch(k_attn_decode<true, 0, KVQ_BF16>));
        }
        TY_CHECK(launch_pdl(k_attn_decode_comb, dim3(nq, T), dim3(ATTN_DEC_THREADS), 0,
                            (cudaStream_t)stream, (const float *)workspace, (const bf16 *)sink,
                            (const bf16 *)gate_attn, (bf16 *)out, positions, T, nq, hd, window,
                            s_max));
        return 0;
    }

    auto launch1 = [&](auto kern) {
        return launch_pdl(kern, dim3(nq, T), dim3(ATTN_DEC_THREADS), 0, (cudaStream_t)stream,
                          (const bf16 *)q, kv_k, kv_v, rel_logits, (const bf16 *)sink,
                          (const bf16 *)gate_attn, out, seq_ids, positions, T, nq, nkv, hd,
                          rel_extent, window, ring_cap, kv_stride, rel_is_f32, 1);
    };
    if (hd128_vec) {
        TY_CHECK(fp8 ? launch1(k_attn_decode<false, 128, KVQ_FP8>) : launch1(k_attn_decode<false, 128, KVQ_BF16>));
    } else {
        TY_CHECK(fp8 ? launch1(k_attn_decode<false, 0, KVQ_FP8>) : launch1(k_attn_decode<false, 0, KVQ_BF16>));
    }
    return 0;
}

extern "C" int ty_inkling_attn_prefill(const void *q, const void *r, const void *rel_proj,
                                       const void *sink, const void *gate_attn, const void *kv_k,
                                       const void *kv_v, const void *ws_k, const void *ws_v,
                                       void *out, const int *seq_ids, const int *positions, int T,
                                       int nq, int nkv, int hd, int d_rel, int rel_extent,
                                       int window, int ring_cap, int kv_fmt,
                                       int64_t kv_slot_bytes, int rel_transposed, void *stream) {
    if (T <= 0) return 0;
    if (nq <= 0 || nkv <= 0 || (nq % nkv) != 0 || hd <= 0 || hd > 256) return -1;
    if (ring_cap > 0 && (ws_k == nullptr || ws_v == nullptr)) return -1;
    const int64_t kv_stride = kv_stride_units(kv_fmt, kv_slot_bytes, ring_cap, hd, kv_k, kv_v);
    if (kv_stride < 0) return -1;
    const bool fp8 = kv_fmt == KVQ_FP8;

    // (kv_stride is in elements for bf16, bytes for fp8: 16 bytes either way)
    const bool aligned16 =
        (ring_cap > 0 || (kv_stride & (fp8 ? 15 : 7)) == 0) &&
        ((((uintptr_t)q) | ((uintptr_t)gate_attn) | ((uintptr_t)kv_k) | ((uintptr_t)kv_v) |
          ((uintptr_t)ws_k) | ((uintptr_t)ws_v) | ((uintptr_t)out)) &
         15) == 0;
    auto launch_mma = [&](auto kern) {
        return launch_pdl(kern, dim3((T + PF_BQ - 1) / PF_BQ, nq), dim3(PF_THREADS), 0,
                          (cudaStream_t)stream, (const bf16 *)q, (const bf16 *)r,
                          (const bf16 *)rel_proj, (const bf16 *)sink, (const bf16 *)gate_attn,
                          kv_k, kv_v, (const bf16 *)ws_k, (const bf16 *)ws_v, (bf16 *)out,
                          seq_ids, positions, T, nq, nkv, d_rel, rel_extent, window, ring_cap,
                          kv_stride, rel_transposed);
    };
    if (aligned16 && hd == 128) {
        TY_CHECK(fp8 ? launch_mma(k_attn_prefill_mma<128, KVQ_FP8>) : launch_mma(k_attn_prefill_mma<128, KVQ_BF16>));
        return 0;
    }
    if (aligned16 && hd == 64) {
        TY_CHECK(fp8 ? launch_mma(k_attn_prefill_mma<64, KVQ_FP8>) : launch_mma(k_attn_prefill_mma<64, KVQ_BF16>));
        return 0;
    }
    auto launch_simt = [&](auto kern) {
        return launch_pdl(kern, dim3(T, nq), dim3(ATTN_DEC_THREADS), 0, (cudaStream_t)stream,
                          (const bf16 *)q, (const bf16 *)r, (const bf16 *)rel_proj,
                          (const bf16 *)sink, (const bf16 *)gate_attn, kv_k, kv_v,
                          (const bf16 *)ws_k, (const bf16 *)ws_v, (bf16 *)out, seq_ids, positions,
                          T, nq, nkv, hd, d_rel, rel_extent, window, ring_cap, kv_stride,
                          rel_transposed);
    };
    TY_CHECK(fp8 ? launch_simt(k_attn_prefill_simt<KVQ_FP8>) : launch_simt(k_attn_prefill_simt<KVQ_BF16>));
    return 0;
}

extern "C" int ty_inkling_rel_logits_pos(const void *r, const void *proj, const int *positions,
                                         float *out, int T, int nq, int d_rel, int rel_extent,
                                         void *stream) {
    if (T <= 0 || nq <= 0 || rel_extent <= 0) return 0;
    if (d_rel < 0) return -1;
    const int threads = 256;
    dim3 grid((unsigned)((rel_extent + threads - 1) / threads), (unsigned)nq, (unsigned)T);
    TY_CHECK(launch_pdl(k_rel_logits, grid, dim3(threads), 0, (cudaStream_t)stream,
                        (const bf16 *)r, (const bf16 *)proj, positions, out, T, nq, d_rel,
                        rel_extent));
    return 0;
}
