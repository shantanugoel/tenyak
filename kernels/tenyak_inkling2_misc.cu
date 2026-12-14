// Inkling-2-Mini Q/K/V/R split and prep, short convolutions and batched sconv state (sm_121).
// Shared helpers and conventions: tenyak_inkling2.cuh.

#define PDL_GROUP 256
#include "tenyak_api.h"
#include "tenyak_inkling2.cuh"

namespace {

__global__ __launch_bounds__(256) void k_split_qrg_sink(
    const bf16 *__restrict__ src, bf16 *__restrict__ q, bf16 *__restrict__ r,
    bf16 *__restrict__ gate, bf16 *__restrict__ sink, int T, int q_dim, int r_dim, int nq) {
    pdl_trigger();
    pdl_wait_launder(src, q, r, gate, sink);

    const int t = blockIdx.y;
    if (t >= T) return;
    const int total = 2 * q_dim + r_dim + nq;
    const bf16 *srow = src + (size_t)t * total;

    if (((q_dim | r_dim | nq) & 7) == 0 &&
        (((((uintptr_t)src) | ((uintptr_t)q) | ((uintptr_t)r) | ((uintptr_t)gate) |
           ((uintptr_t)sink)) &
          15) == 0)) {
        const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
        const int total8 = total >> 3;
        if (c8 >= total8) return;
        const int c = c8 << 3;
        const uint4 v = reinterpret_cast<const uint4 *>(srow)[c8];
        if (c < q_dim) {
            *reinterpret_cast<uint4 *>(q + (size_t)t * q_dim + c) = v;
        } else if (c < q_dim + r_dim) {
            *reinterpret_cast<uint4 *>(r + (size_t)t * r_dim + (c - q_dim)) = v;
        } else if (c < 2 * q_dim + r_dim) {
            *reinterpret_cast<uint4 *>(gate + (size_t)t * q_dim + (c - q_dim - r_dim)) = v;
        } else {
            *reinterpret_cast<uint4 *>(sink + (size_t)t * nq + (c - 2 * q_dim - r_dim)) = v;
        }
    } else {
        const int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c >= total) return;
        const bf16 v = srow[c];
        if (c < q_dim) {
            q[(size_t)t * q_dim + c] = v;
        } else if (c < q_dim + r_dim) {
            r[(size_t)t * r_dim + (c - q_dim)] = v;
        } else if (c < 2 * q_dim + r_dim) {
            gate[(size_t)t * q_dim + (c - q_dim - r_dim)] = v;
        } else {
            sink[(size_t)t * nq + (c - 2 * q_dim - r_dim)] = v;
        }
    }
}

__global__ __launch_bounds__(256) void k_split_kv(const bf16 *__restrict__ src,
                                                  bf16 *__restrict__ k, bf16 *__restrict__ v,
                                                  int T, int kv_dim) {
    pdl_trigger();
    pdl_wait_launder(src, k, v);

    const int t = blockIdx.y;
    if (t >= T) return;
    const int total = 2 * kv_dim;
    const bf16 *srow = src + (size_t)t * total;

    if ((kv_dim & 7) == 0 &&
        (((((uintptr_t)src) | ((uintptr_t)k) | ((uintptr_t)v)) & 15) == 0)) {
        const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
        const int total8 = total >> 3;
        if (c8 >= total8) return;
        const int c = c8 << 3;
        const uint4 val = reinterpret_cast<const uint4 *>(srow)[c8];
        if (c < kv_dim) {
            *reinterpret_cast<uint4 *>(k + (size_t)t * kv_dim + c) = val;
        } else {
            *reinterpret_cast<uint4 *>(v + (size_t)t * kv_dim + (c - kv_dim)) = val;
        }
    } else {
        const int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c >= total) return;
        const bf16 val = srow[c];
        if (c < kv_dim) {
            k[(size_t)t * kv_dim + c] = val;
        } else {
            v[(size_t)t * kv_dim + (c - kv_dim)] = val;
        }
    }
}

// ============================================================================
// 3. Static & Dynamic Causal Short Convolutions (k = 4)
// ============================================================================

__device__ __forceinline__ void write_sconv_out(void *out, const void *residual, size_t idx,
                                                float val, int out_mode) {
    if (out_mode == 0) {
        static_cast<bf16 *>(out)[idx] = to_b(val);
    } else {
        val = to_f(to_b(val));
        if (out_mode == 1) {
            static_cast<float *>(out)[idx] = val;
        } else if (out_mode == 2) {
            static_cast<float *>(out)[idx] = static_cast<const float *>(residual)[idx] + val;
        } else if (out_mode == 3) {
            static_cast<bf16 *>(out)[idx] =
                to_b(static_cast<const float *>(residual)[idx] + val);
        } else {
            static_cast<float *>(out)[idx] =
                to_f(static_cast<const bf16 *>(residual)[idx]) + val;
        }
    }
}

// Compute lags h[1..3] (lag=1,2,3) for row t, channel c from batch or conv_state (read-only).
__device__ __forceinline__ void sconv_load_lags(const bf16 *__restrict__ x,
                                                const float *__restrict__ conv_state,
                                                const int *__restrict__ seq_ids,
                                                const int *__restrict__ positions,
                                                int t, int c, int C, float (&h)[4]) {
    const int slot = seq_ids[t];
    const int pos = positions[t];
    h[0] = to_f(x[(size_t)t * C + c]);
    int local_avail = 0;
    for (int l = 1; l <= 3; ++l) {
        if (t >= l && seq_ids[t - l] == slot && positions[t - l] == pos - l) {
            local_avail = l;
            h[l] = to_f(x[(size_t)(t - l) * C + c]);
        } else {
            break;
        }
    }
    for (int l = local_avail + 1; l <= 3; ++l) {
        if (pos < l) {
            h[l] = 0.0f;
        } else {
            int state_idx = 3 - (l - local_avail);
            h[l] = conv_state[((size_t)slot * 3 + state_idx) * C + c];
        }
    }
}

// Small-T (T <= 64) single-pass sequential kernel: 1 thread per channel, zero state races.
template <bool IsDynamic>
__global__ void k_sconv_seq(const bf16 *__restrict__ x, const bf16 *__restrict__ w_static,
                            const bf16 *__restrict__ dyn_w, const void *__restrict__ residual,
                            void *__restrict__ out, float *__restrict__ conv_state,
                            const int *__restrict__ seq_ids, const int *__restrict__ positions,
                            int T, int C, int nkv, int hd, int out_mode) {
    pdl_trigger();
    pdl_wait_launder(x, w_static, dyn_w, residual, out, conv_state, seq_ids, positions);

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float w0, w1, w2, w3;
    const int kv_h = IsDynamic ? (c / hd) : 0;
    if constexpr (!IsDynamic) {
        // Static: w[c, 3]=lag0, w[c, 2]=lag1, w[c, 1]=lag2, w[c, 0]=lag3
        const bf16 *wc = w_static + (size_t)c * 4;
        w3 = to_f(wc[0]);
        w2 = to_f(wc[1]);
        w1 = to_f(wc[2]);
        w0 = to_f(wc[3]);
    } else {
        // Dynamic: static_w[lag, c] where lag 0..3 -> w0..w3
        w0 = to_f(w_static[(size_t)0 * C + c]);
        w1 = to_f(w_static[(size_t)1 * C + c]);
        w2 = to_f(w_static[(size_t)2 * C + c]);
        w3 = to_f(w_static[(size_t)3 * C + c]);
    }

    const float scale = IsDynamic ? (1.0f / 3.0f) : rsqrtf(5.0f);
    float h[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int cur_slot = -1;
    int cur_pos = -1;

    for (int t = 0; t < T; ++t) {
        const int slot = seq_ids[t];
        const int pos = positions[t];
        if (t == 0 || slot != cur_slot || pos != cur_pos + 1) {
            sconv_load_lags(x, conv_state, seq_ids, positions, t, c, C, h);
        } else {
            h[3] = h[2];
            h[2] = h[1];
            h[1] = h[0];
            h[0] = to_f(x[(size_t)t * C + c]);
        }
        cur_slot = slot;
        cur_pos = pos;

        float conv_sum;
        if constexpr (!IsDynamic) {
            conv_sum = w3 * h[3] + w2 * h[2] + w1 * h[1] + w0 * h[0];
        } else {
            const bf16 *dw = dyn_w + ((size_t)t * nkv + kv_h) * 4;
            float t0 = w0 + to_f(dw[0]);
            float t1 = w1 + to_f(dw[1]);
            float t2 = w2 + to_f(dw[2]);
            float t3 = w3 + to_f(dw[3]);
            conv_sum = t0 * h[0] + t1 * h[1] + t2 * h[2] + t3 * h[3];
        }
        const float conv_out = (h[0] + conv_sum) * scale;
        write_sconv_out(out, residual, (size_t)t * C + c, conv_out, out_mode);

        if (t + 1 == T || seq_ids[t + 1] != slot) {
            float *st = conv_state + (size_t)slot * 3 * C;
            st[0 * C + c] = h[2];
            st[1 * C + c] = h[1];
            st[2 * C + c] = h[0];
        }
    }
}

constexpr int SCONV_PREFILL_TT = 32;

// Large-T prefill compute kernel (read-only on conv_state).
template <bool IsDynamic>
__global__ void k_sconv_prefill(const bf16 *__restrict__ x, const bf16 *__restrict__ w_static,
                                const bf16 *__restrict__ dyn_w, const void *__restrict__ residual,
                                void *__restrict__ out, const float *__restrict__ conv_state,
                                const int *__restrict__ seq_ids, const int *__restrict__ positions,
                                int T, int C, int nkv, int hd, int out_mode) {
    pdl_trigger();
    pdl_wait_launder(x, w_static, dyn_w, residual, out, conv_state, seq_ids, positions);

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int ta = blockIdx.y * SCONV_PREFILL_TT;
    if (c >= C || ta >= T) return;
    const int tb = min(T, ta + SCONV_PREFILL_TT);

    float w0, w1, w2, w3;
    const int kv_h = IsDynamic ? (c / hd) : 0;
    if constexpr (!IsDynamic) {
        const bf16 *wc = w_static + (size_t)c * 4;
        w3 = to_f(wc[0]);
        w2 = to_f(wc[1]);
        w1 = to_f(wc[2]);
        w0 = to_f(wc[3]);
    } else {
        w0 = to_f(w_static[(size_t)0 * C + c]);
        w1 = to_f(w_static[(size_t)1 * C + c]);
        w2 = to_f(w_static[(size_t)2 * C + c]);
        w3 = to_f(w_static[(size_t)3 * C + c]);
    }

    const float scale = IsDynamic ? (1.0f / 3.0f) : rsqrtf(5.0f);
    float h[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int cur_slot = -1;
    int cur_pos = -1;

    for (int t = ta; t < tb; ++t) {
        const int slot = seq_ids[t];
        const int pos = positions[t];
        if (t == ta || slot != cur_slot || pos != cur_pos + 1) {
            sconv_load_lags(x, conv_state, seq_ids, positions, t, c, C, h);
        } else {
            h[3] = h[2];
            h[2] = h[1];
            h[1] = h[0];
            h[0] = to_f(x[(size_t)t * C + c]);
        }
        cur_slot = slot;
        cur_pos = pos;

        float conv_sum;
        if constexpr (!IsDynamic) {
            conv_sum = w3 * h[3] + w2 * h[2] + w1 * h[1] + w0 * h[0];
        } else {
            const bf16 *dw = dyn_w + ((size_t)t * nkv + kv_h) * 4;
            float t0 = w0 + to_f(dw[0]);
            float t1 = w1 + to_f(dw[1]);
            float t2 = w2 + to_f(dw[2]);
            float t3 = w3 + to_f(dw[3]);
            conv_sum = t0 * h[0] + t1 * h[1] + t2 * h[2] + t3 * h[3];
        }
        const float conv_out = (h[0] + conv_sum) * scale;
        write_sconv_out(out, residual, (size_t)t * C + c, conv_out, out_mode);
    }
}

// Large-T state update kernel: launched after k_sconv_prefill completes on stream.
__global__ void k_sconv_state_update(const bf16 *__restrict__ x, float *__restrict__ conv_state,
                                     const int *__restrict__ seq_ids,
                                     const int *__restrict__ positions, int T, int C) {
    const int tb = blockIdx.y * 64;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int tid = threadIdx.x;

    __shared__ int ends[64];
    __shared__ int n_ends;
    if (tid == 0) n_ends = 0;
    __syncthreads();

    if (tid < 64) {
        int t = tb + tid;
        if (t < T && (t + 1 == T || seq_ids[t + 1] != seq_ids[t])) {
            int idx = atomicAdd(&n_ends, 1);
            ends[idx] = t;
        }
    }
    __syncthreads();

    if (n_ends == 0 || c >= C) return;

    for (int e = 0; e < n_ends; ++e) {
        const int t_end = ends[e];
        const int slot = seq_ids[t_end];
        const int pos = positions[t_end];
        float *st = conv_state + (size_t)slot * 3 * C;

        const float old1 = st[1 * C + c];
        const float old2 = st[2 * C + c];

        float s2 = to_f(x[(size_t)t_end * C + c]);
        float s1 = 0.0f;
        float s0 = 0.0f;
        bool has_prev1 = (t_end >= 1 && seq_ids[t_end - 1] == slot && positions[t_end - 1] == pos - 1);
        if (pos >= 1) {
            s1 = has_prev1 ? to_f(x[(size_t)(t_end - 1) * C + c]) : old2;
        }
        if (pos >= 2) {
            bool has_prev2 = (has_prev1 && t_end >= 2 && seq_ids[t_end - 2] == slot &&
                              positions[t_end - 2] == pos - 2);
            if (has_prev2) {
                s0 = to_f(x[(size_t)(t_end - 2) * C + c]);
            } else if (has_prev1) {
                s0 = old2;
            } else {
                s0 = old1;
            }
        }
        st[0 * C + c] = s0;
        st[1 * C + c] = s1;
        st[2 * C + c] = s2;
    }
}

// ============================================================================
// 4. Q/K/V/R Post-Norm, L2-Clip, Log-Scale & KV Scatter + SWA Ring Commit
// ============================================================================

// FP8: one warp writes head `h` of token `phys_pos`'s row of the global cache
// (slot stride `kv_stride` in bytes) and, for head 0, zeroes the row's padding
// (the Qwen4 cache write does the same: prefix copies and kvqcheck compare bytes).
// `x` holds the head's bf16-rounded values lane-strided.
__device__ __forceinline__ void fp8_store_row(uint8_t *base, int slot, int phys_pos, int h,
                                              const float *x, int64_t kv_stride, int nkv, int hd,
                                              int lane) {
    const int row_bytes = kvq_row_bytes(KVQ_FP8, nkv, hd);
    uint8_t *row = base + (int64_t)slot * kv_stride + (int64_t)phys_pos * row_bytes;
    kvq_store_head_fp8_strided(x, row, h, nkv, hd, lane);
    if (h == 0) {
        for (int i = kvq_rs_off(KVQ_FP8, nkv, hd) + nkv * 4 + lane; i < row_bytes; i += 32) row[i] = 0;
    }
}

// FMT is the KV cache format (KVQ_BF16 / KVQ_FP8, tenyak_kvq.cuh).  `kv_k` / `kv_v`
// are the cache: bf16 `[slot][pos][nkv][hd]` or, for FP8, the global-visit cache's
// 1056-byte-class rows (kvq_row_bytes), written quantised here.  `kv_stride` is in
// the cache's storage unit: bf16 elements, or bytes for FP8.  FP8 needs ring_cap == 0,
// non-null kv_k / kv_v and hd % 32 == 0 (the launcher enforces all three).
template <int FMT>
__global__ void k_qkvr_prep(bf16 *__restrict__ q, bf16 *__restrict__ k, bf16 *__restrict__ v,
                            bf16 *__restrict__ r, const bf16 *__restrict__ q_scale,
                            const bf16 *__restrict__ rel_scale, void *__restrict__ kv_k_raw,
                            void *__restrict__ kv_v_raw, const int *__restrict__ seq_ids,
                            const int *__restrict__ positions, int T, int nq, int nkv, int hd,
                            int d_rel, int ring_cap, int64_t kv_stride, float qk_clip_thresh,
                            float rel_clip_thresh, int is_global, float log_n_floor,
                            float log_alpha, float eps) {
    pdl_trigger();
    pdl_wait_launder(q, k, v, r, q_scale, rel_scale, kv_k_raw, kv_v_raw, seq_ids, positions);
    bf16 *__restrict__ kv_k = static_cast<bf16 *>(kv_k_raw);  // the bf16 branches only
    bf16 *__restrict__ kv_v = static_cast<bf16 *>(kv_v_raw);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int wpb = blockDim.x >> 5;
    const int gidx = blockIdx.x * wpb + warp;

    const int q_cnt = T * nq;
    const int k_cnt = T * nkv;
    const int v_cnt = T * nkv;
    const int r_cnt = (r != nullptr && d_rel > 0) ? (T * nq) : 0;
    const int total = q_cnt + k_cnt + v_cnt + r_cnt;
    if (gidx >= total) return;

    const int64_t slot_stride = (ring_cap > 0) ? ((int64_t)ring_cap * nkv * hd) : kv_stride;

    if (gidx < q_cnt) {
        const int t = gidx / nq;
        const int h = gidx - t * nq;
        const int pos = positions[t];
        bf16 *qp = q + (size_t)gidx * hd;
        const bf16 *sp = q_scale + (size_t)h * hd;

        float vals[8];  // supports hd <= 256
        float sq = 0.0f;
        int j = 0;
        for (int d = lane; d < hd; d += 32, ++j) {
            float x = to_f(qp[d]) * to_f(sp[d]);
            vals[j] = x;
            sq += x * x;
        }
        const float norm = sqrtf(warp_sum(sq));
        const float s = fminf(1.0f, qk_clip_thresh / (norm + 1e-6f));
        const float tau =
            is_global ? (1.0f + log_alpha * logf(fmaxf(1.0f, (float)(pos + 1) / log_n_floor)))
                      : 1.0f;

        j = 0;
        for (int d = lane; d < hd; d += 32, ++j) {
            bf16 qc = to_b(vals[j] * s);
            if (is_global) qc = to_b(to_f(qc) * tau);
            qp[d] = qc;
        }
    } else if (gidx < q_cnt + k_cnt) {
        const int idx = gidx - q_cnt;
        const int t = idx / nkv;
        const int h = idx - t * nkv;
        const int slot = seq_ids[t];
        const int pos = positions[t];
        const int phys_pos = (ring_cap > 0) ? (pos % ring_cap) : pos;

        bf16 *kp = k + (size_t)idx * hd;
        bf16 *dst = (FMT == KVQ_BF16 && kv_k != nullptr)
                        ? (kv_k + (int64_t)slot * slot_stride + (int64_t)phys_pos * nkv * hd +
                           (int64_t)h * hd)
                        : kp;

        float vals[8];
        float sq = 0.0f;
        int j = 0;
        for (int d = lane; d < hd; d += 32, ++j) {
            float x = to_f(kp[d]);
            vals[j] = x;
            sq += x * x;
        }
        const float norm = sqrtf(warp_sum(sq));
        const float s = fminf(1.0f, qk_clip_thresh / (norm + 1e-6f));
        j = 0;
        if constexpr (FMT == KVQ_BF16) {
            for (int d = lane; d < hd; d += 32, ++j) dst[d] = to_b(vals[j] * s);
        } else {
            // quantise what the bf16 cache would hold: round to bf16 first
            for (int d = lane; d < hd; d += 32, ++j) vals[j] = to_f(to_b(vals[j] * s));
            fp8_store_row(static_cast<uint8_t *>(kv_k_raw), slot, phys_pos, h, vals, kv_stride, nkv, hd, lane);
        }
    } else if (gidx < q_cnt + k_cnt + v_cnt) {
        const int idx = gidx - q_cnt - k_cnt;
        const int t = idx / nkv;
        const int h = idx - t * nkv;
        const int slot = seq_ids[t];
        const int pos = positions[t];
        const int phys_pos = (ring_cap > 0) ? (pos % ring_cap) : pos;

        bf16 *vp = v + (size_t)idx * hd;
        bf16 *dst = (FMT == KVQ_BF16 && kv_v != nullptr)
                        ? (kv_v + (int64_t)slot * slot_stride + (int64_t)phys_pos * nkv * hd +
                           (int64_t)h * hd)
                        : vp;

        float vals[8];
        float sq = 0.0f;
        int j = 0;
        for (int d = lane; d < hd; d += 32, ++j) {
            float x = to_f(vp[d]);
            vals[j] = x;
            sq += x * x;
        }
        const float inv = rsqrtf(warp_sum(sq) / (float)hd + eps);
        j = 0;
        if constexpr (FMT == KVQ_BF16) {
            for (int d = lane; d < hd; d += 32, ++j) dst[d] = to_b(vals[j] * inv);
        } else {
            for (int d = lane; d < hd; d += 32, ++j) vals[j] = to_f(to_b(vals[j] * inv));
            fp8_store_row(static_cast<uint8_t *>(kv_v_raw), slot, phys_pos, h, vals, kv_stride, nkv, hd, lane);
        }
    } else {
        const int idx = gidx - q_cnt - k_cnt - v_cnt;
        const int t = idx / nq;
        const int h = idx - t * nq;
        const int pos = positions[t];
        bf16 *rp = r + (size_t)idx * d_rel;
        const bf16 *sp = rel_scale + (size_t)h * d_rel;

        float vals[8];
        float sq = 0.0f;
        int j = 0;
        for (int d = lane; d < d_rel; d += 32, ++j) {
            float x = to_f(rp[d]) * to_f(sp[d]);
            vals[j] = x;
            sq += x * x;
        }
        const float norm = sqrtf(warp_sum(sq));
        const float s = fminf(1.0f, rel_clip_thresh / (norm + 1e-6f));
        const float tau =
            is_global ? (1.0f + log_alpha * logf(fmaxf(1.0f, (float)(pos + 1) / log_n_floor)))
                      : 1.0f;

        j = 0;
        for (int d = lane; d < d_rel; d += 32, ++j) {
            bf16 rc = to_b(vals[j] * s);
            if (is_global) rc = to_b(to_f(rc) * tau);
            rp[d] = rc;
        }
    }
}

__global__ void k_swa_ring_commit(const bf16 *__restrict__ ws_k, const bf16 *__restrict__ ws_v,
                                  bf16 *__restrict__ kv_k, bf16 *__restrict__ kv_v,
                                  const int *__restrict__ seq_ids,
                                  const int *__restrict__ positions, int T, int row_elems,
                                  int ring_cap, int window) {
    pdl_trigger();
    pdl_wait_launder(ws_k, ws_v, kv_k, kv_v, seq_ids, positions);

    const int t = blockIdx.x;
    if (t >= T) return;
    const int slot = seq_ids[t];
    const int copy_win = min(window, ring_cap);
    if (t + copy_win < T && seq_ids[t + copy_win] == slot) return;

    const int phys_pos = positions[t] % ring_cap;
    const bf16 *sk = ws_k + (size_t)t * row_elems;
    const bf16 *sv = ws_v + (size_t)t * row_elems;
    bf16 *dk = kv_k + ((size_t)slot * ring_cap + phys_pos) * row_elems;
    bf16 *dv = kv_v + ((size_t)slot * ring_cap + phys_pos) * row_elems;

    if ((row_elems & 7) == 0 &&
        ((((uintptr_t)sk) | ((uintptr_t)sv) | ((uintptr_t)dk) | ((uintptr_t)dv)) & 15) == 0) {
        const int vecs = row_elems >> 3;
        const uint4 *sk4 = reinterpret_cast<const uint4 *>(sk);
        const uint4 *sv4 = reinterpret_cast<const uint4 *>(sv);
        uint4 *dk4 = reinterpret_cast<uint4 *>(dk);
        uint4 *dv4 = reinterpret_cast<uint4 *>(dv);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            dk4[i] = sk4[i];
            dv4[i] = sv4[i];
        }
    } else {
        for (int i = threadIdx.x; i < row_elems; i += blockDim.x) {
            dk[i] = sk[i];
            dv[i] = sv[i];
        }
    }
}

// ============================================================================
// 5. Hybrid Dense Attention (Decode & Prefill)
// ============================================================================

__global__ void k_add_bf16_to_f32(const bf16 *__restrict__ src, float *__restrict__ dst, size_t n) {
    pdl_trigger();
    pdl_wait_launder(src, dst);
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += to_f(src[i]);
}

struct SconvDesc {
    float *state_base;
    const bf16 *hist_base;
    uint64_t slot_stride_f32;
    uint32_t snap_off_f32;
    int32_t c;
};
// copied to the device as raw bytes from `SconvDesc` in crates/tenyak-cuda/src/inkling2.rs,
// which asserts the same layout
static_assert(sizeof(SconvDesc) == 32 && offsetof(SconvDesc, state_base) == 0 &&
                  offsetof(SconvDesc, hist_base) == 8 && offsetof(SconvDesc, slot_stride_f32) == 16 &&
                  offsetof(SconvDesc, snap_off_f32) == 24 && offsetof(SconvDesc, c) == 28,
              "SconvDesc layout is shared with Rust");

__global__ void k_sconv_snapshot_batched(const SconvDesc *__restrict__ descs, int n_convs,
                                         int slot, float *__restrict__ snap_out, int state_len) {
    const int idx_conv = blockIdx.y;
    if (idx_conv >= n_convs) return;
    const SconvDesc d = descs[idx_conv];
    const int n_elems = state_len * d.c;
    const float *src = d.state_base + (size_t)slot * d.slot_stride_f32;
    float *dst = snap_out + d.snap_off_f32;

    if (((n_elems & 3) == 0) && (((((uintptr_t)src) | ((uintptr_t)dst)) & 15) == 0)) {
        const int vecs = n_elems >> 2;
        const float4 *src4 = reinterpret_cast<const float4 *>(src);
        float4 *dst4 = reinterpret_cast<float4 *>(dst);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vecs; i += gridDim.x * blockDim.x) {
            dst4[i] = src4[i];
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_elems;
             i += gridDim.x * blockDim.x) {
            dst[i] = src[i];
        }
    }
}

__global__ void k_sconv_rollback_batched(const SconvDesc *__restrict__ descs, int n_convs,
                                         int slot, const float *__restrict__ pre_base,
                                         int row_off, int committed, int state_len) {
    const int idx_conv = blockIdx.y;
    if (idx_conv >= n_convs) return;
    const SconvDesc d = descs[idx_conv];
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d.c) return;

    const float *pre = pre_base + d.snap_off_f32;
    const bf16 *hist = d.hist_base;
    float *dst = d.state_base + (size_t)slot * d.slot_stride_f32;
    for (int j = 0; j < state_len; ++j) {
        const int idx = committed + j;
        float v;
        if (idx < state_len) {
            v = pre[(size_t)idx * d.c + c];
        } else {
            const int src_row = row_off + idx - state_len;
            v = to_f(hist[(size_t)src_row * d.c + c]);
        }
        dst[(size_t)j * d.c + c] = v;
    }
}

}  // namespace

// ============================================================================
// C ABI Entry Points
// ============================================================================

extern "C" int ty_inkling_split_qrg_sink(const void *src, void *q, void *r, void *gate, void *sink,
                                         int T, int q_dim, int r_dim, int nq, void *stream) {
    if (T <= 0) return 0;
    if (q_dim <= 0 || r_dim <= 0 || nq <= 0) return -1;
    const int total = 2 * q_dim + r_dim + nq;
    const bool vec8 = (((q_dim | r_dim | nq) & 7) == 0) &&
                      (((((uintptr_t)src) | ((uintptr_t)q) | ((uintptr_t)r) | ((uintptr_t)gate) |
                         ((uintptr_t)sink)) &
                        15) == 0);
    const int count = vec8 ? (total >> 3) : total;
    const int threads = 256;
    dim3 g((unsigned)((count + threads - 1) / threads), (unsigned)T);
    TY_CHECK(launch_pdl(k_split_qrg_sink, g, dim3(threads), 0, (cudaStream_t)stream,
                        (const bf16 *)src, (bf16 *)q, (bf16 *)r, (bf16 *)gate, (bf16 *)sink, T,
                        q_dim, r_dim, nq));
    return 0;
}

extern "C" int ty_inkling_split_kv(const void *src, void *k, void *v, int T, int kv_dim,
                                   void *stream) {
    if (T <= 0) return 0;
    if (kv_dim <= 0) return -1;
    const int total = 2 * kv_dim;
    const bool vec8 =
        ((kv_dim & 7) == 0) && (((((uintptr_t)src) | ((uintptr_t)k) | ((uintptr_t)v)) & 15) == 0);
    const int count = vec8 ? (total >> 3) : total;
    const int threads = 256;
    dim3 g((unsigned)((count + threads - 1) / threads), (unsigned)T);
    TY_CHECK(launch_pdl(k_split_kv, g, dim3(threads), 0, (cudaStream_t)stream, (const bf16 *)src,
                        (bf16 *)k, (bf16 *)v, T, kv_dim));
    return 0;
}

extern "C" int ty_inkling_sconv_static(const void *x, const void *w, const void *residual,
                                       void *out, float *conv_state, const int *seq_ids,
                                       const int *positions, int T, int C, int out_mode,
                                       void *stream) {
    if (T <= 0) return 0;
    if (C <= 0 || out_mode < 0 || out_mode > 4) return -1;
    if (out_mode >= 2 && residual == nullptr) return -1;
    const int threads = 128;
    const int c_blocks = (C + threads - 1) / threads;
    if (T <= 64) {
        TY_CHECK(launch_pdl(k_sconv_seq<false>, dim3(c_blocks), dim3(threads), 0,
                            (cudaStream_t)stream, (const bf16 *)x, (const bf16 *)w,
                            (const bf16 *)nullptr, residual, out, conv_state, seq_ids, positions,
                            T, C, 1, 1, out_mode));
        return 0;
    }
    const int t_blocks = (T + SCONV_PREFILL_TT - 1) / SCONV_PREFILL_TT;
    TY_CHECK(launch_pdl(k_sconv_prefill<false>, dim3(c_blocks, t_blocks), dim3(threads), 0,
                        (cudaStream_t)stream, (const bf16 *)x, (const bf16 *)w,
                        (const bf16 *)nullptr, residual, out, conv_state, seq_ids, positions, T, C,
                        1, 1, out_mode));
    // Launched without PDL so prefill reads finish before state writes begin.
    const int st_t_blocks = (T + 63) / 64;
    k_sconv_state_update<<<dim3(c_blocks, st_t_blocks), threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, conv_state, seq_ids, positions, T, C);
    TY_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int ty_inkling_sconv_dynamic(const void *x, const void *static_w, const void *dyn_w,
                                        const void *residual, void *out, float *conv_state,
                                        const int *seq_ids, const int *positions, int T, int C,
                                        int nkv, int out_mode, void *stream) {
    if (T <= 0) return 0;
    if (C <= 0 || nkv <= 0 || (C % nkv) != 0 || out_mode < 0 || out_mode > 4) return -1;
    if (out_mode >= 2 && residual == nullptr) return -1;
    const int hd = C / nkv;
    const int threads = 128;
    const int c_blocks = (C + threads - 1) / threads;
    if (T <= 64) {
        TY_CHECK(launch_pdl(k_sconv_seq<true>, dim3(c_blocks), dim3(threads), 0,
                            (cudaStream_t)stream, (const bf16 *)x, (const bf16 *)static_w,
                            (const bf16 *)dyn_w, residual, out, conv_state, seq_ids, positions, T,
                            C, nkv, hd, out_mode));
        return 0;
    }
    const int t_blocks = (T + SCONV_PREFILL_TT - 1) / SCONV_PREFILL_TT;
    TY_CHECK(launch_pdl(k_sconv_prefill<true>, dim3(c_blocks, t_blocks), dim3(threads), 0,
                        (cudaStream_t)stream, (const bf16 *)x, (const bf16 *)static_w,
                        (const bf16 *)dyn_w, residual, out, conv_state, seq_ids, positions, T, C,
                        nkv, hd, out_mode));
    const int st_t_blocks = (T + 63) / 64;
    k_sconv_state_update<<<dim3(c_blocks, st_t_blocks), threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, conv_state, seq_ids, positions, T, C);
    TY_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int ty_inkling_qkvr_prep(void *q, void *k, void *v, void *r, const void *q_scale,
                                    const void *rel_scale, void *kv_k, void *kv_v,
                                    const int *seq_ids, const int *positions, int T, int nq,
                                    int nkv, int hd, int d_rel, int ring_cap, int kv_fmt,
                                    int64_t kv_slot_bytes, float qk_clip_thresh,
                                    float rel_clip_thresh, int is_global, float log_n_floor,
                                    float log_alpha, float eps, void *stream) {
    if (T <= 0) return 0;
    if (nq <= 0 || nkv <= 0 || hd <= 0 || hd > 256 || d_rel > 256) return -1;
    const int64_t kv_stride = kv_stride_units(kv_fmt, kv_slot_bytes, ring_cap, hd, kv_k, kv_v);
    if (kv_stride < 0) return -1;
    const int r_cnt = (r != nullptr && d_rel > 0) ? (T * nq) : 0;
    const int total_warps = T * (nq + 2 * nkv) + r_cnt;
    const int threads = 256;
    const int wpb = threads / 32;
    const int blocks = (total_warps + wpb - 1) / wpb;
    TY_CHECK(launch_pdl(kv_fmt == KVQ_FP8 ? k_qkvr_prep<KVQ_FP8> : k_qkvr_prep<KVQ_BF16>,
                        dim3(blocks), dim3(threads), 0, (cudaStream_t)stream,
                        (bf16 *)q, (bf16 *)k, (bf16 *)v, (bf16 *)r, (const bf16 *)q_scale,
                        (const bf16 *)rel_scale, kv_k, kv_v, seq_ids, positions,
                        T, nq, nkv, hd, d_rel, ring_cap, kv_stride, qk_clip_thresh,
                        rel_clip_thresh, is_global, log_n_floor, log_alpha, eps));
    return 0;
}

extern "C" int ty_inkling_swa_ring_commit(const void *ws_k, const void *ws_v, void *kv_k,
                                          void *kv_v, const int *seq_ids, const int *positions,
                                          int T, int nkv, int hd, int ring_cap, int window,
                                          void *stream) {
    if (T <= 0 || window <= 0) return 0;
    if (ring_cap <= 0 || nkv <= 0 || hd <= 0) return -1;
    const int row_elems = nkv * hd;
    const int threads = 256;
    TY_CHECK(launch_pdl(k_swa_ring_commit, dim3(T), dim3(threads), 0, (cudaStream_t)stream,
                        (const bf16 *)ws_k, (const bf16 *)ws_v, (bf16 *)kv_k, (bf16 *)kv_v,
                        seq_ids, positions, T, row_elems, ring_cap, window));
    return 0;
}

extern "C" int ty_inkling_add_bf16_to_f32(const void *src, float *dst, size_t n, void *stream) {
    if (n == 0) return 0;
    const int threads = 256;
    TY_CHECK(launch_pdl(k_add_bf16_to_f32, dim3((unsigned int)((n + threads - 1) / threads)),
                        dim3(threads), 0, (cudaStream_t)stream, (const bf16 *)src, dst, n));
    return 0;
}

extern "C" int ty_inkling_sconv_snapshot_batched(const void *descs, int n_convs, int slot,
                                                 void *snap_out, int max_c, int state_len,
                                                 void *stream) {
    if (n_convs <= 0) return 0;
    if (descs == nullptr || snap_out == nullptr || max_c <= 0 || state_len <= 0 || slot < 0)
        return -1;
    const int threads = 256;
    const int max_elems = state_len * max_c;
    const int blocks_x = ((max_elems / 4) + threads - 1) / threads;
    dim3 g((unsigned)max(1, blocks_x), (unsigned)n_convs);
    k_sconv_snapshot_batched<<<g, threads, 0, (cudaStream_t)stream>>>(
        (const SconvDesc *)descs, n_convs, slot, (float *)snap_out, state_len);
    TY_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int ty_inkling_sconv_rollback_batched(const void *descs, int n_convs, int slot,
                                                 const void *pre_base, int max_c, int row_off,
                                                 int committed, int state_len, void *stream) {
    if (n_convs <= 0) return 0;
    if (descs == nullptr || pre_base == nullptr || max_c <= 0 || state_len <= 0 || slot < 0 ||
        row_off < 0 || committed < 0)
        return -1;
    const int threads = 128;
    const int blocks_x = (max_c + threads - 1) / threads;
    dim3 g((unsigned)blocks_x, (unsigned)n_convs);
    k_sconv_rollback_batched<<<g, threads, 0, (cudaStream_t)stream>>>(
        (const SconvDesc *)descs, n_convs, slot, (const float *)pre_base, row_off, committed,
        state_len);
    TY_CHECK(cudaGetLastError());
    return 0;
}
