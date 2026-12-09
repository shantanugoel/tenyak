// Self-contained test for the tenyak QSA kernels.
//
// The CPU reference is a direct transcription of the upstream implementation
// (refdata/upstream/modeling_qwen4_moe.py):
//   * select_topk_indices / prepare_compression_groups / select_compression_indices
//   * Qwen4MoeTextQSAIndexer.forward
//   * Qwen4MoeTextAttention.forward / repeat_kv / eager_attention_forward
//
// Build & run:
//   nvcc -std=c++17 -O3 -gencode arch=compute_121,code=sm_121 \
//        kernels/tenyak_qsa.cu kernels/tests/test_qsa.cu -o tmp/qsa/test_qsa
//   ./tmp/qsa/test_qsa

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

extern "C" int ty_qsa_norm_heads(const void *x, const void *w, void *out, int T, int H, int D,
                                 float eps, void *stream);
extern "C" int ty_qsa_rope_qk(const void *q, const void *k, const float *cos_tab,
                              const float *sin_tab, const int *pos, int T, int Hq, int Hkv, int D,
                              int rotary_dim, void *stream);
extern "C" int ty_qsa_indexer(const void *qk_raw, const void *q_norm_w, const void *k_norm_w,
                               const float *cos_tab, const float *sin_tab, const int *slot,
                               const int *pos, void *idx_k_cache, void *idx_tail_k,
                               int *idx_tail_pos, int *idx_tail_len, int *idx_ngroups,
                               int *out_idx, void *workspace, size_t workspace_bytes, int T, int S,
                               int max_groups, int Hq_idx, int Hkv_idx, int D_idx, int rotary_dim,
                               int budget, int compress_ratio, float eps, void *stream);
extern "C" int ty_qsa_attention(const void *q, const void *k, const void *v, const int *out_idx,
                                void *k_cache, void *v_cache, const int *slot, const int *pos,
                                int *kv_len, void *out, int T, int S, int max_len, int Hq, int Hkv,
                                int D, int W, void *workspace, size_t workspace_bytes,
                                void *stream);
extern "C" int ty_qsa_indexer_workspace(int T, int S, int max_groups, size_t *bytes);
extern "C" size_t ty_qsa_attention_workspace_bytes(int T, int S, int Hq, int Hkv, int D, int W);

typedef __nv_bfloat16 bf16;

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------

static int g_fail = 0;
static int g_checks = 0;

static void report_fail(const char *what) {
    printf("  FAIL: %s\n", what);
    g_fail = 1;
}

#define REQUIRE(cond, msg)                                                    \
    do {                                                                      \
        ++g_checks;                                                           \
        if (!(cond)) {                                                        \
            char _b[512];                                                     \
            snprintf(_b, sizeof(_b), "%s", msg);                              \
            report_fail(_b);                                                  \
        }                                                                     \
    } while (0)

// splitmix64
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    // uniform in [-1, 1)
    float uniform() {
        const int64_t v = (int64_t)(next() >> 11) - (int64_t)(1LL << 52);
        return (float)v / (float)(1LL << 52);
    }
    float normalish() {
        // cheap sum of uniforms -> approx normal
        float a = uniform(), b = uniform(), c = uniform(), d = uniform();
        return (a + b + c + d) * 0.5f;
    }
};

static inline float bf2f(bf16 v) { return __bfloat162float(v); }
static inline bf16 f2bf(float v) { return __float2bfloat16(v); }

// explicit round-to-nearest helpers: they stop the host compiler from
// contracting `a*b + c` into an FMA, so the reference matches the kernel's
// __fmul_rn/__fadd_rn/__fsub_rn arithmetic bit for bit.
static inline float mul_rn(float a, float b) { volatile float x = a * b; return x; }
static inline float add_rn(float a, float b) { volatile float x = a + b; return x; }
static inline float sub_rn(float a, float b) { volatile float x = a - b; return x; }

// ---------------------------------------------------------------------------
// CPU reference
// ---------------------------------------------------------------------------

static void cpu_norm_heads(const bf16 *x, const bf16 *w, bf16 *out, int T, int H, int D,
                            float eps) {
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            const bf16 *xr = x + (size_t)(t * H + h) * D;
            bf16 *o = out + (size_t)(t * H + h) * D;
            double acc = 0.0;
            for (int i = 0; i < D; ++i) {
                const double v = (double)bf2f(xr[i]);
                acc += v * v;
            }
            const float inv = (float)(1.0 / sqrt(acc / (double)D + (double)eps));
            for (int i = 0; i < D; ++i) {
                const float v = mul_rn(bf2f(xr[i]), inv);
                o[i] = f2bf(mul_rn(v, 1.0f + bf2f(w[i])));
            }
        }
    }
}

static void cpu_rope(const bf16 *x, bf16 *out, const float *cos_tab, const float *sin_tab,
                     const int *pos, int T, int H, int D, int rotary_dim) {
    const int half = rotary_dim >> 1;
    std::vector<float> tmp(D);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            const bf16 *xr = x + (size_t)(t * H + h) * D;
            bf16 *o = out + (size_t)(t * H + h) * D;
            const float *cs = cos_tab + (size_t)pos[t] * rotary_dim;
            const float *sn = sin_tab + (size_t)pos[t] * rotary_dim;
            for (int i = 0; i < D; ++i) {
                float v;
                if (i < half)
                    v = sub_rn(mul_rn(bf2f(xr[i]), cs[i]), mul_rn(bf2f(xr[i + half]), sn[i]));
                else if (i < rotary_dim)
                    v = add_rn(mul_rn(bf2f(xr[i]), cs[i]), mul_rn(bf2f(xr[i - half]), sn[i]));
                else
                    v = bf2f(xr[i]);
                tmp[i] = v;
            }
            for (int i = 0; i < D; ++i) o[i] = f2bf(tmp[i]);
        }
    }
}


// The kernel reduces a dot product as: lane l accumulates the dims
// [l*vd, l*vd+vd) with FMA, then an xor-butterfly over the 32 lanes.
// The reference must use the same order to compare bit for bit.
static float dot_kernel_order(const float *a, const float *b, int n) {
    const int vd = n / 32;
    float part[32];
    for (int l = 0; l < 32; ++l) {
        float acc = 0.f;
        for (int j = 0; j < vd; ++j) acc = std::fma(a[l * vd + j], b[l * vd + j], acc);
        part[l] = acc;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float tmp[32];
        for (int l = 0; l < 32; ++l) tmp[l] = part[l] + part[l ^ off];
        for (int l = 0; l < 32; ++l) part[l] = tmp[l];
    }
    return part[0];
}

// per-slot indexer state (mirrors the device-side caches)
struct CpuIndexer {
    int S = 0, max_groups = 0, D_idx = 0, Hq_idx = 0, Hkv_idx = 0;
    int cr = 0, budget = 0, group_budget = 0, rotary_dim = 0;
    float eps = 1e-6f;
    std::vector<float> kcache;  // [S][max_groups*D_idx]
    std::vector<float> tail_k;  // [S][cr*D_idx]
    std::vector<int> tail_pos;  // [S][cr]
    std::vector<int> tail_len, ngroups;

    void reset(int S_, int max_groups_) {
        S = S_;
        max_groups = max_groups_;
        kcache.assign((size_t)S * max_groups * D_idx, 0.f);
        tail_k.assign((size_t)S * cr * D_idx, 0.f);
        tail_pos.assign((size_t)S * cr, 0);
        tail_len.assign(S, 0);
        ngroups.assign(S, 0);
    }
};

// one indexer step; mirrors the device kernels exactly
static void cpu_indexer_step(CpuIndexer &st, const std::vector<bf16> &qk_raw,
                              const std::vector<bf16> &q_norm_w,
                              const std::vector<bf16> &k_norm_w, const float *cos_tab,
                              const float *sin_tab, const int *slot, const int *pos, int T,
                              std::vector<int> &out_idx, int idx_width) {
    const int D = st.D_idx;
    const int qkv_dim = (st.Hq_idx + st.Hkv_idx) * D;

    std::vector<int> row_begin(st.S, -1), row_len(st.S, 0);
    for (int t = 0; t < T; ++t) {
        if (row_begin[slot[t]] < 0) row_begin[slot[t]] = t;
        ++row_len[slot[t]];
    }

    // ---- pooling ----
    for (int s = 0; s < st.S; ++s) {
        if (row_len[s] == 0) continue;
        const int rb = row_begin[s];
        const int p_first = pos[rb];
        const int p_last = pos[rb + row_len[s] - 1];
        const int ng = st.ngroups[s];
        for (int g = ng; g <= p_last / st.cr; ++g) {
            // the group's raw keys: from the persistent tail and/or the incoming rows
            auto key_at = [&](int p, int d) -> float {
                if (p < p_first)
                    return st.tail_k[((size_t)s * st.cr + (p - ng * st.cr)) * D + d];
                const bf16 *src =
                    &qk_raw[(size_t)(rb + (p - p_first)) * qkv_dim + st.Hq_idx * D];
                return bf2f(src[d]);
            };
            std::vector<float> mean(D, 0.f);
            for (int i = 0; i < st.cr; ++i) {
                const int p = g * st.cr + i;
                if (p < p_first) {
                    for (int d = 0; d < D; ++d) mean[d] = add_rn(mean[d], key_at(p, d));
                } else if (p <= p_last) {
                    for (int d = 0; d < D; ++d) mean[d] = add_rn(mean[d], key_at(p, d));
                }
            }
            for (int d = 0; d < D; ++d) mean[d] = mul_rn(mean[d], 1.0f / (float)st.cr);

            std::vector<float> mb(D);
            for (int d = 0; d < D; ++d) mb[d] = bf2f(f2bf(mean[d]));

            double ss = 0.0;
            for (int d = 0; d < D; ++d) {
                const double v = (double)mb[d];
                ss += v * v;
            }
            const float inv = (float)(1.0 / sqrt(ss / (double)D + (double)st.eps));

            std::vector<float> nrm(D);
            for (int d = 0; d < D; ++d)
                nrm[d] = bf2f(f2bf(mul_rn(mul_rn(mb[d], inv), 1.0f + bf2f(k_norm_w[d]))));

            const int gpos = g * st.cr;
            const float *cs = cos_tab + (size_t)gpos * st.rotary_dim;
            const float *sn = sin_tab + (size_t)gpos * st.rotary_dim;
            const int half = st.rotary_dim >> 1;
            for (int d = 0; d < D; ++d) {
                float v;
                if (d < half)
                    v = sub_rn(mul_rn(nrm[d], cs[d]), mul_rn(nrm[d + half], sn[d]));
                else if (d < st.rotary_dim)
                    v = add_rn(mul_rn(nrm[d], cs[d]), mul_rn(nrm[d - half], sn[d]));
                else
                    v = nrm[d];
                st.kcache[((size_t)s * st.max_groups + g) * D + d] = bf2f(f2bf(v));
            }
        }
    }

    // ---- tail bookkeeping ----
    for (int s = 0; s < st.S; ++s) {
        if (row_len[s] == 0) continue;
        const int rb = row_begin[s];
        const int p_first = pos[rb];
        const int p_last = pos[rb + row_len[s] - 1];
        const int ng = st.ngroups[s];
        const int new_ng = (p_last + 1) / st.cr;
        const int new_len = (p_last + 1) - new_ng * st.cr;
        for (int j = 0; j < new_len; ++j) {
            const int p = new_ng * st.cr + j;
            for (int d = 0; d < D; ++d) {
                if (p < p_first) {
                    st.tail_k[((size_t)s * st.cr + j) * D + d] =
                        st.tail_k[((size_t)s * st.cr + (p - ng * st.cr)) * D + d];
                } else {
                    const bf16 *src =
                        &qk_raw[(size_t)(rb + (p - p_first)) * qkv_dim + st.Hq_idx * D];
                    st.tail_k[((size_t)s * st.cr + j) * D + d] = bf2f(src[d]);
                }
            }
            st.tail_pos[(size_t)s * st.cr + j] = p;
        }
        st.tail_len[s] = new_len;
        st.ngroups[s] = new_ng;
    }

    // ---- scoring + selection ----
    const float inv_sqrt_d = 1.0f / std::sqrt((float)D);
    for (int t = 0; t < T; ++t) {
        const int s = slot[t];
        const int p = pos[t];
        const int qcount = p + 1;
        int cg = qcount / st.cr;
        if (cg > st.max_groups) cg = st.max_groups;

        // normalised + roped indexer query
        std::vector<float> q((size_t)st.Hq_idx * D);
        for (int h = 0; h < st.Hq_idx; ++h) {
            const bf16 *xr = &qk_raw[(size_t)t * qkv_dim + h * D];
            double ss = 0.0;
            for (int d = 0; d < D; ++d) {
                const double v = (double)bf2f(xr[d]);
                ss += v * v;
            }
            const float inv = (float)(1.0 / sqrt(ss / (double)D + (double)st.eps));
            std::vector<float> nm(D);
            for (int d = 0; d < D; ++d)
                nm[d] = bf2f(f2bf(mul_rn(mul_rn(bf2f(xr[d]), inv), 1.0f + bf2f(q_norm_w[d]))));
            const float *cs = cos_tab + (size_t)p * st.rotary_dim;
            const float *sn = sin_tab + (size_t)p * st.rotary_dim;
            const int half = st.rotary_dim >> 1;
            for (int d = 0; d < D; ++d) {
                float v;
                if (d < half)
                    v = sub_rn(mul_rn(nm[d], cs[d]), mul_rn(nm[d + half], sn[d]));
                else if (d < st.rotary_dim)
                    v = add_rn(mul_rn(nm[d], cs[d]), mul_rn(nm[d - half], sn[d]));
                else
                    v = nm[d];
                q[(size_t)h * D + d] = bf2f(f2bf(v));
            }
        }

        std::vector<float> scores(cg);
        for (int g = 0; g < cg; ++g) {
            float acc = 0.f;
            for (int h = 0; h < st.Hq_idx; ++h) {
                const float a = dot_kernel_order(&q[(size_t)h * D],
                                                &st.kcache[((size_t)s * st.max_groups + g) * D], D);
                acc += (a > 0.f) ? a : 0.f;
            }
            scores[g] = mul_rn(acc, inv_sqrt_d);
        }

        // select_topk_indices(deterministic=True): descending score, stable
        std::vector<int> order(cg);
        for (int g = 0; g < cg; ++g) order[g] = g;
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return scores[a] > scores[b]; });
        const int k_sel = std::min(st.group_budget, cg);

        for (int e = 0; e < idx_width; ++e) {
            int v;
            if (e < k_sel * st.cr) {
                const int g = order[e / st.cr];
                v = g * st.cr + (e % st.cr);
            } else if (e < st.budget) {
                v = -1;
            } else {
                const int tp = cg * st.cr + (e - st.budget);
                v = (tp < qcount) ? tp : -1;
            }
            out_idx[(size_t)t * idx_width + e] = v;
        }
    }
}

// sparse GQA attention over the selected positions (upstream `eager_attention_forward`
// restricted to the top-k mask)
static void cpu_attention(const bf16 *q, const bf16 *k_cache, const bf16 *v_cache,
                           const int *out_idx, const int *slot, bf16 *out, int T, int Hq, int Hkv,
                           int D, int W, int max_len) {
    const int n_rep = Hq / Hkv;
    const float scale = 1.0f / std::sqrt((float)D);
    for (int t = 0; t < T; ++t) {
        const int s = slot[t];
        for (int h = 0; h < Hq; ++h) {
            const int kvh = h / n_rep;
            std::vector<float> sc;
            std::vector<int> ps;
            for (int e = 0; e < W; ++e) {
                const int p = out_idx[(size_t)t * W + e];
                if (p < 0) continue;
                const bf16 *kp = &k_cache[((size_t)s * max_len + p) * Hkv * D + kvh * D];
                float qq[D], kk[D];
                for (int d = 0; d < D; ++d) {
                    qq[d] = bf2f(q[((size_t)t * Hq + h) * D + d]);
                    kk[d] = bf2f(kp[d]);
                }
                const float a = dot_kernel_order(qq, kk, D);
                sc.push_back(mul_rn(a, scale));
                ps.push_back(p);
            }
            if (sc.empty()) {
                for (int d = 0; d < D; ++d) out[((size_t)t * Hq + h) * D + d] = f2bf(0.f);
                continue;
            }
            float mx = -INFINITY;
            for (float v : sc) mx = std::max(mx, v);
            std::vector<float> pp(sc.size());
            float sum = 0.f;
            for (size_t i = 0; i < sc.size(); ++i) {
                pp[i] = expf(sc[i] - mx);
                sum = add_rn(sum, pp[i]);
            }
            for (int d = 0; d < D; ++d) {
                float acc = 0.f;
                for (size_t i = 0; i < pp.size(); ++i) {
                    const bf16 *vp = &v_cache[((size_t)s * max_len + ps[i]) * Hkv * D + kvh * D];
                    acc = std::fma(pp[i], bf2f(vp[d]), acc);
                }
                out[((size_t)t * Hq + h) * D + d] = f2bf(acc / sum);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// device helpers
// ---------------------------------------------------------------------------

#define CUDA_OK(call)                                                         \
    do {                                                                      \
        cudaError_t _e = (call);                                              \
        if (_e != cudaSuccess) {                                              \
            printf("CUDA error %s at %s:%d\n", cudaGetErrorString(_e),        \
                   __FILE__, __LINE__);                                       \
            exit(2);                                                          \
        }                                                                     \
    } while (0)

static void *dev_alloc(size_t bytes) {
    void *p = nullptr;
    CUDA_OK(cudaMalloc(&p, bytes ? bytes : 16));
    CUDA_OK(cudaMemset(p, 0, bytes ? bytes : 16));
    return p;
}

// A deliberately poisoned allocation.  The engine hands the indexer an
// uninitialised workspace, so the kernel must never read a byte it has not
// written itself; filling the buffer with a pattern makes that checkable.
static void *dev_alloc_poisoned(size_t bytes) {
    void *p = nullptr;
    CUDA_OK(cudaMalloc(&p, bytes ? bytes : 16));
    CUDA_OK(cudaMemset(p, 0xCD, bytes ? bytes : 16));
    return p;
}

struct Rope {
    std::vector<float> cos, sin;
    int max_pos = 0, dim = 0;
    void build(int max_pos_, int dim_, float theta) {
        max_pos = max_pos_;
        dim = dim_;
        const int half = dim / 2;
        std::vector<float> inv(half);
        for (int j = 0; j < half; ++j)
            inv[j] = 1.0f / powf(theta, (float)(2 * j) / (float)dim);
        cos.assign((size_t)max_pos * dim, 0.f);
        sin.assign((size_t)max_pos * dim, 0.f);
        for (int p = 0; p < max_pos; ++p) {
            for (int j = 0; j < half; ++j) {
                const float f = (float)p * inv[j];
                const float c = cosf(f), s = sinf(f);
                cos[(size_t)p * dim + j] = c;
                sin[(size_t)p * dim + j] = s;
                cos[(size_t)p * dim + j + half] = c; // cat(f, f)
                sin[(size_t)p * dim + j + half] = s;
            }
        }
    }
};

// the full device-side state of one QSA layer
struct DevLayer {
    int T = 0, S = 1, max_groups = 0, max_len = 0;
    int Hq = 16, Hkv = 2, D = 256;
    int Hq_idx = 4, Hkv_idx = 1, D_idx = 128;
    int rotary_dim = 64, budget = 2048, cr = 4;
    float eps = 1e-6f;
    int idx_width = 0;
    size_t ws_bytes = 0;
    // when set, the workspace is allocated with a poison pattern instead of
    // zeros (the engine does not initialise it)
    bool poison_ws = false;

    bf16 *qk_raw = nullptr, *q_norm_w = nullptr, *k_norm_w = nullptr;
    bf16 *attn_q_norm_w = nullptr, *attn_k_norm_w = nullptr;
    float *cos_tab = nullptr, *sin_tab = nullptr;
    int *slot = nullptr, *pos = nullptr;
    bf16 *idx_k_cache = nullptr, *idx_tail_k = nullptr;
    int *idx_tail_pos = nullptr, *idx_tail_len = nullptr, *idx_ngroups = nullptr;
    int *out_idx = nullptr;
    void *ws = nullptr;
    bf16 *k_cache = nullptr, *v_cache = nullptr;
    int *kv_len = nullptr;
    bf16 *q = nullptr, *k = nullptr, *v = nullptr, *attn = nullptr, *gate = nullptr;

    void alloc(int T_, int S_, int max_groups_, int max_len_, const Rope &rope) {
        T = T_;
        S = S_;
        max_groups = max_groups_;
        max_len = max_len_;
        idx_width = budget + cr - 1;
        ty_qsa_indexer_workspace(T, S, max_groups, &ws_bytes);
        size_t attn_ws_bytes = ty_qsa_attention_workspace_bytes(T, S, Hq, Hkv, D, idx_width);
        if (attn_ws_bytes > ws_bytes) ws_bytes = attn_ws_bytes;
        qk_raw = (bf16 *)dev_alloc((size_t)T * (Hq_idx + Hkv_idx) * D_idx * sizeof(bf16));
        q_norm_w = (bf16 *)dev_alloc((size_t)D_idx * sizeof(bf16));
        k_norm_w = (bf16 *)dev_alloc((size_t)D_idx * sizeof(bf16));
        attn_q_norm_w = (bf16 *)dev_alloc((size_t)D * sizeof(bf16));
        attn_k_norm_w = (bf16 *)dev_alloc((size_t)D * sizeof(bf16));
        cos_tab = (float *)dev_alloc((size_t)rope.max_pos * rope.dim * sizeof(float));
        sin_tab = (float *)dev_alloc((size_t)rope.max_pos * rope.dim * sizeof(float));
        CUDA_OK(cudaMemcpy(cos_tab, rope.cos.data(), rope.cos.size() * sizeof(float),
                           cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(sin_tab, rope.sin.data(), rope.sin.size() * sizeof(float),
                           cudaMemcpyHostToDevice));
        slot = (int *)dev_alloc((size_t)T * sizeof(int));
        pos = (int *)dev_alloc((size_t)T * sizeof(int));
        idx_k_cache = (bf16 *)dev_alloc((size_t)S * max_groups * D_idx * sizeof(bf16));
        idx_tail_k = (bf16 *)dev_alloc((size_t)S * cr * D_idx * sizeof(bf16));
        idx_tail_pos = (int *)dev_alloc((size_t)S * cr * sizeof(int));
        idx_tail_len = (int *)dev_alloc((size_t)S * sizeof(int));
        idx_ngroups = (int *)dev_alloc((size_t)S * sizeof(int));
        out_idx = (int *)dev_alloc((size_t)T * idx_width * sizeof(int));
        ws = poison_ws ? dev_alloc_poisoned(ws_bytes) : dev_alloc(ws_bytes);
        k_cache = (bf16 *)dev_alloc((size_t)S * max_len * Hkv * D * sizeof(bf16));
        v_cache = (bf16 *)dev_alloc((size_t)S * max_len * Hkv * D * sizeof(bf16));
        kv_len = (int *)dev_alloc((size_t)S * sizeof(int));
        q = (bf16 *)dev_alloc((size_t)T * Hq * D * sizeof(bf16));
        k = (bf16 *)dev_alloc((size_t)T * Hkv * D * sizeof(bf16));
        v = (bf16 *)dev_alloc((size_t)T * Hkv * D * sizeof(bf16));
        attn = (bf16 *)dev_alloc((size_t)T * Hq * D * sizeof(bf16));
        gate = (bf16 *)dev_alloc((size_t)T * Hq * sizeof(bf16));
    }

    void free_all() {
        cudaFree(qk_raw); cudaFree(q_norm_w); cudaFree(k_norm_w); cudaFree(attn_q_norm_w);
        cudaFree(attn_k_norm_w); cudaFree(cos_tab);
        cudaFree(sin_tab); cudaFree(slot); cudaFree(pos); cudaFree(idx_k_cache);
        cudaFree(idx_tail_k); cudaFree(idx_tail_pos); cudaFree(idx_tail_len);
        cudaFree(idx_ngroups); cudaFree(out_idx); cudaFree(ws); cudaFree(k_cache);
        cudaFree(v_cache); cudaFree(kv_len); cudaFree(q); cudaFree(k); cudaFree(v);
        cudaFree(attn); cudaFree(gate);
    }

    // reset the persistent caches (a fresh sequence)
    void reset_caches() {
        CUDA_OK(cudaMemset(idx_k_cache, 0, (size_t)S * max_groups * D_idx * sizeof(bf16)));
        CUDA_OK(cudaMemset(idx_tail_k, 0, (size_t)S * cr * D_idx * sizeof(bf16)));
        CUDA_OK(cudaMemset(idx_tail_len, 0, (size_t)S * sizeof(int)));
        CUDA_OK(cudaMemset(idx_ngroups, 0, (size_t)S * sizeof(int)));
        CUDA_OK(cudaMemset(k_cache, 0, (size_t)S * max_len * Hkv * D * sizeof(bf16)));
        CUDA_OK(cudaMemset(v_cache, 0, (size_t)S * max_len * Hkv * D * sizeof(bf16)));
        CUDA_OK(cudaMemset(kv_len, 0, (size_t)S * sizeof(int)));
    }

    void upload_rows(const std::vector<bf16> &qk, const std::vector<int> &sl,
                     const std::vector<int> &ps, int rows) {
        CUDA_OK(cudaMemcpy(qk_raw, qk.data(), (size_t)rows * (Hq_idx + Hkv_idx) * D_idx * sizeof(bf16),
                           cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(slot, sl.data(), (size_t)rows * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(pos, ps.data(), (size_t)rows * sizeof(int), cudaMemcpyHostToDevice));
    }

    int run_indexer(int rows) {
        return ty_qsa_indexer(qk_raw, q_norm_w, k_norm_w, cos_tab, sin_tab, slot, pos,
                               idx_k_cache, idx_tail_k, idx_tail_pos, idx_tail_len, idx_ngroups,
                               out_idx, ws, ws_bytes, rows, S, max_groups, Hq_idx, Hkv_idx, D_idx,
                               rotary_dim, budget, cr, eps, nullptr);
    }
};

// ---------------------------------------------------------------------------
// test 1 + 2: indexer selection and attention vs. the CPU reference
// ---------------------------------------------------------------------------

static void test_basic() {
    printf("[test 1/2] indexer selection + attention vs. CPU reference (T=64, S=1)\n");
    const int T = 64;
    Rope rope;
    rope.build(256, 64, 1e7f);
    DevLayer L;
    L.alloc(T, 1, 32, 128, rope);

    // ---- inputs ----
    Rng rng(12345);
    std::vector<bf16> qk((size_t)T * (L.Hq_idx + L.Hkv_idx) * L.D_idx);
    for (auto &x : qk) x = f2bf(rng.normalish());
    std::vector<bf16> qn(L.D_idx), kn(L.D_idx);
    for (auto &x : qn) x = f2bf(rng.normalish() * 0.1f);
    for (auto &x : kn) x = f2bf(rng.normalish() * 0.1f);
    std::vector<bf16> aqn(L.D), akn(L.D);
    for (auto &x : aqn) x = f2bf(rng.normalish() * 0.1f);
    for (auto &x : akn) x = f2bf(rng.normalish() * 0.1f);
    std::vector<int> sl(T, 0), ps(T);
    for (int t = 0; t < T; ++t) ps[t] = t;

    std::vector<bf16> q((size_t)T * L.Hq * L.D), k((size_t)T * L.Hkv * L.D),
        v((size_t)T * L.Hkv * L.D);
    for (auto &x : q) x = f2bf(rng.normalish());
    for (auto &x : k) x = f2bf(rng.normalish());
    for (auto &x : v) x = f2bf(rng.normalish());

    // ---- device run ----
    L.upload_rows(qk, sl, ps, T);
    CUDA_OK(cudaMemcpy(L.q_norm_w, qn.data(), L.D_idx * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.k_norm_w, kn.data(), L.D_idx * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.attn_q_norm_w, aqn.data(), L.D * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.attn_k_norm_w, akn.data(), L.D * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.q, q.data(), q.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.k, k.data(), k.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.v, v.data(), v.size() * sizeof(bf16), cudaMemcpyHostToDevice));

    REQUIRE(L.run_indexer(T) == 0, "ty_qsa_indexer returned non-zero");
    REQUIRE(ty_qsa_norm_heads(L.q, L.attn_q_norm_w, L.q, T, L.Hq, L.D, L.eps, nullptr) == 0,
            "ty_qsa_norm_heads(q) failed");
    REQUIRE(ty_qsa_norm_heads(L.k, L.attn_k_norm_w, L.k, T, L.Hkv, L.D, L.eps, nullptr) == 0,
            "ty_qsa_norm_heads(k) failed");
    REQUIRE(ty_qsa_rope_qk(L.q, L.k, L.cos_tab, L.sin_tab, L.pos, T, L.Hq, L.Hkv, L.D,
                            L.rotary_dim, nullptr) == 0,
            "ty_qsa_rope_qk failed");
    REQUIRE(ty_qsa_attention(L.q, L.k, L.v, L.out_idx, L.k_cache, L.v_cache, L.slot, L.pos,
                             L.kv_len, L.attn, T, L.S, L.max_len, L.Hq, L.Hkv, L.D, L.idx_width,
                             L.ws, L.ws_bytes, nullptr) == 0,
            "ty_qsa_attention failed");
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<int> idx_dev((size_t)T * L.idx_width);
    CUDA_OK(cudaMemcpy(idx_dev.data(), L.out_idx, idx_dev.size() * sizeof(int),
                       cudaMemcpyDeviceToHost));
    std::vector<bf16> attn_dev((size_t)T * L.Hq * L.D);
    CUDA_OK(cudaMemcpy(attn_dev.data(), L.attn, attn_dev.size() * sizeof(bf16),
                       cudaMemcpyDeviceToHost));

    // ---- CPU reference ----
    CpuIndexer st;
    st.D_idx = L.D_idx; st.Hq_idx = L.Hq_idx; st.Hkv_idx = L.Hkv_idx; st.cr = L.cr;
    st.budget = L.budget; st.group_budget = L.budget / L.cr; st.rotary_dim = L.rotary_dim;
    st.eps = L.eps;
    st.reset(1, L.max_groups);
    std::vector<int> idx_cpu((size_t)T * L.idx_width, -2);
    cpu_indexer_step(st, qk, qn, kn, rope.cos.data(), rope.sin.data(), sl.data(), ps.data(), T,
                     idx_cpu, L.idx_width);

    int diff = 0, first_diff = -1;
    for (size_t i = 0; i < idx_cpu.size(); ++i) {
        if (idx_cpu[i] != idx_dev[i]) {
            if (first_diff < 0) first_diff = (int)i;
            ++diff;
        }
    }
    printf("  indexer: %d / %d selected positions differ (first at %d)\n", diff,
           (int)idx_cpu.size(), first_diff);
    REQUIRE(diff == 0, "indexer selection differs from the CPU reference");

    // attention
    std::vector<bf16> qn_out = q, kn_out = k;
    cpu_norm_heads(q.data(), aqn.data(), qn_out.data(), T, L.Hq, L.D, L.eps);
    cpu_norm_heads(k.data(), akn.data(), kn_out.data(), T, L.Hkv, L.D, L.eps);
    cpu_rope(qn_out.data(), qn_out.data(), rope.cos.data(), rope.sin.data(), ps.data(), T, L.Hq,
             L.D, L.rotary_dim);
    cpu_rope(kn_out.data(), kn_out.data(), rope.cos.data(), rope.sin.data(), ps.data(), T, L.Hkv,
             L.D, L.rotary_dim);

    // build the device-side KV cache the same way the kernel does
    std::vector<bf16> kc((size_t)L.max_len * L.Hkv * L.D, 0.f), vc = kc;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < L.Hkv; ++h)
            for (int d = 0; d < L.D; ++d) {
                kc[((size_t)ps[t] * L.Hkv + h) * L.D + d] = kn_out[((size_t)t * L.Hkv + h) * L.D + d];
                vc[((size_t)ps[t] * L.Hkv + h) * L.D + d] = v[((size_t)t * L.Hkv + h) * L.D + d];
            }
    std::vector<bf16> attn_cpu((size_t)T * L.Hq * L.D, 0.f);
    cpu_attention(qn_out.data(), kc.data(), vc.data(), idx_cpu.data(), sl.data(), attn_cpu.data(),
                   T, L.Hq, L.Hkv, L.D, L.idx_width, L.max_len);

    // diagnostic: recompute with the *device's* q (post norm+rope) and the device KV cache
    {
        std::vector<bf16> q_dev((size_t)T * L.Hq * L.D), k_dev((size_t)T * L.Hkv * L.D);
        CUDA_OK(cudaMemcpy(q_dev.data(), L.q, q_dev.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(k_dev.data(), L.k, k_dev.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
        std::vector<bf16> kc_dev((size_t)L.max_len * L.Hkv * L.D),
            vc_dev((size_t)L.max_len * L.Hkv * L.D);
        CUDA_OK(cudaMemcpy(kc_dev.data(), L.k_cache, kc_dev.size() * sizeof(bf16),
                           cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(vc_dev.data(), L.v_cache, vc_dev.size() * sizeof(bf16),
                           cudaMemcpyDeviceToHost));
        std::vector<bf16> attn_cpu2((size_t)T * L.Hq * L.D, 0.f);
        cpu_attention(q_dev.data(), kc_dev.data(), vc_dev.data(), idx_dev.data(), sl.data(),
                      attn_cpu2.data(), T, L.Hq, L.Hkv, L.D, L.idx_width, L.max_len);
        double e2 = 0.0;
        for (size_t i = 0; i < attn_cpu2.size(); ++i)
            e2 = std::max(e2, (double)std::fabs(bf2f(attn_cpu2[i]) - bf2f(attn_dev[i])));
        printf("  [diag] attention vs CPU using the device q/k/cache: max abs error %.6g\n", e2);
        // and the CPU's own q vs the device q
        double e3 = 0.0;
        for (size_t i = 0; i < q_dev.size(); ++i)
            e3 = std::max(e3, (double)std::fabs(bf2f(q_dev[i]) - bf2f(qn_out[i])));
        printf("  [diag] device q vs cpu q: max abs err %.6g\n", e3);
        double e4 = 0.0;
        for (size_t i = 0; i < k_dev.size(); ++i)
            e4 = std::max(e4, (double)std::fabs(bf2f(k_dev[i]) - bf2f(kn_out[i])));
        printf("  [diag] device k vs cpu k: max abs err %.6g\n", e4);
    }

    double max_err = 0.0;
    int ndiff = 0;
    for (size_t i = 0; i < attn_cpu.size(); ++i) {
        const double e = std::fabs((double)bf2f(attn_cpu[i]) - bf2f(attn_dev[i]));
        if (e > 0) ++ndiff;
        max_err = std::max(max_err, e);
    }
    printf("  attention: max abs error %.6g (%d / %d elements differ)\n", max_err, ndiff,
           (int)attn_cpu.size());
    if (ndiff) {
        int shown = 0;
        for (int t = 0; t < T && shown < 6; ++t)
            for (int h = 0; h < L.Hq && shown < 6; ++h)
                for (int d = 0; d < L.D && shown < 6; ++d) {
                    const size_t i = (size_t)(t * L.Hq + h) * L.D + d;
                    const float a = bf2f(attn_cpu[i]), b = bf2f(attn_dev[i]);
                    if (a != b) {
                        printf("    t=%d h=%d d=%d cpu=%.6f dev=%.6f\n", t, h, d, a, b);
                        ++shown;
                    }
                }
    }
    REQUIRE(max_err < 0.02, "attention output error too large");

    L.free_all();
}

// ---------------------------------------------------------------------------
// test 3: chunked prefill == single shot prefill
// ---------------------------------------------------------------------------

static void test_chunked_prefill() {
    printf("[test 3] chunked prefill (600 = 256+256+88) == single shot prefill\n");
    const int T = 600;
    // run 0: one shot of 600 tokens; run 1: 256 + 256 + 88
    const int chunk_sets[2][3] = {{600, 0, 0}, {256, 256, 88}};

    Rope rope;
    rope.build(1024, 64, 1e7f);
    DevLayer L;
    L.alloc(T, 1, T / L.cr + 2, T + 8, rope);

    Rng rng(777);
    std::vector<bf16> qk((size_t)T * (L.Hq_idx + L.Hkv_idx) * L.D_idx);
    for (auto &x : qk) x = f2bf(rng.normalish());
    std::vector<bf16> qn(L.D_idx), kn(L.D_idx);
    for (auto &x : qn) x = f2bf(rng.normalish() * 0.1f);
    for (auto &x : kn) x = f2bf(rng.normalish() * 0.1f);
    std::vector<bf16> aqn(L.D), akn(L.D);
    for (auto &x : aqn) x = f2bf(rng.normalish() * 0.1f);
    for (auto &x : akn) x = f2bf(rng.normalish() * 0.1f);
    std::vector<int> sl(T, 0), ps(T);
    for (int t = 0; t < T; ++t) ps[t] = t;
    std::vector<bf16> q((size_t)T * L.Hq * L.D), k((size_t)T * L.Hkv * L.D),
        v((size_t)T * L.Hkv * L.D);
    for (auto &x : q) x = f2bf(rng.normalish());
    for (auto &x : k) x = f2bf(rng.normalish());
    for (auto &x : v) x = f2bf(rng.normalish());

    CUDA_OK(cudaMemcpy(L.q_norm_w, qn.data(), L.D_idx * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.k_norm_w, kn.data(), L.D_idx * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.attn_q_norm_w, aqn.data(), L.D * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.attn_k_norm_w, akn.data(), L.D * sizeof(bf16), cudaMemcpyHostToDevice));

    std::vector<std::vector<int>> idx_runs(2);
    std::vector<std::vector<bf16>> attn_runs(2);

    for (int run = 0; run < 2; ++run) {
        L.reset_caches();
        int start = 0;
        for (int ci = 0; ci < 3; ++ci) {
            const int len = chunk_sets[run][ci];
            if (len == 0) break;

            // upload the rows of this chunk
            std::vector<bf16> qk_c(qk.begin() + (size_t)start * (L.Hq_idx + L.Hkv_idx) * L.D_idx,
                                   qk.begin() + (size_t)(start + len) * (L.Hq_idx + L.Hkv_idx) * L.D_idx);
            std::vector<int> sl_c(sl.begin() + start, sl.begin() + start + len);
            std::vector<int> ps_c(ps.begin() + start, ps.begin() + start + len);
            L.upload_rows(qk_c, sl_c, ps_c, len);
            REQUIRE(L.run_indexer(len) == 0, "indexer failed");

            // attention for this chunk
            CUDA_OK(cudaMemcpy(L.q, q.data() + (size_t)start * L.Hq * L.D,
                               (size_t)len * L.Hq * L.D * sizeof(bf16), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(L.k, k.data() + (size_t)start * L.Hkv * L.D,
                               (size_t)len * L.Hkv * L.D * sizeof(bf16), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(L.v, v.data() + (size_t)start * L.Hkv * L.D,
                               (size_t)len * L.Hkv * L.D * sizeof(bf16), cudaMemcpyHostToDevice));
            REQUIRE(ty_qsa_norm_heads(L.q, L.attn_q_norm_w, L.q, len, L.Hq, L.D, L.eps, nullptr) == 0,
                    "norm q");
            REQUIRE(ty_qsa_norm_heads(L.k, L.attn_k_norm_w, L.k, len, L.Hkv, L.D, L.eps, nullptr) == 0,
                    "norm k");
            REQUIRE(ty_qsa_rope_qk(L.q, L.k, L.cos_tab, L.sin_tab, L.pos, len, L.Hq, L.Hkv, L.D,
                                   L.rotary_dim, nullptr) == 0, "rope");
            REQUIRE(ty_qsa_attention(L.q, L.k, L.v, L.out_idx, L.k_cache, L.v_cache, L.slot,
                                     L.pos, L.kv_len, L.attn, len, L.S, L.max_len, L.Hq, L.Hkv,
                                     L.D, L.idx_width, L.ws, L.ws_bytes, nullptr) == 0,
                    "attention");
            CUDA_OK(cudaDeviceSynchronize());

            std::vector<int> idx((size_t)len * L.idx_width);
            CUDA_OK(cudaMemcpy(idx.data(), L.out_idx, idx.size() * sizeof(int),
                               cudaMemcpyDeviceToHost));
            std::vector<bf16> attn((size_t)len * L.Hq * L.D);
            CUDA_OK(cudaMemcpy(attn.data(), L.attn, attn.size() * sizeof(bf16),
                               cudaMemcpyDeviceToHost));
            idx_runs[run].insert(idx_runs[run].end(), idx.begin(), idx.end());
            attn_runs[run].insert(attn_runs[run].end(), attn.begin(), attn.end());
            start += len;
        }
    }

    // compare the chunked run against the single-shot run
    int idx_diff = 0, attn_diff = 0;
    double max_err = 0.0;
    for (size_t i = 0; i < idx_runs[1].size(); ++i)
        if (idx_runs[1][i] != idx_runs[0][i]) ++idx_diff;
    for (size_t i = 0; i < attn_runs[1].size(); ++i) {
        const float a = bf2f(attn_runs[1][i]);
        const float b = bf2f(attn_runs[0][i]);
        if (a != b) ++attn_diff;
        max_err = std::max(max_err, (double)std::fabs(a - b));
    }
    printf("  indices: %d differ; attention: %d elements differ, max abs err %.6g\n", idx_diff,
           attn_diff, max_err);
    REQUIRE(idx_diff == 0, "chunked prefill selected different indices");
    REQUIRE(max_err < 0.02, "chunked prefill attention differs too much");

    L.free_all();
}

// ---------------------------------------------------------------------------
// test 4: incremental decode == prefill
// ---------------------------------------------------------------------------

static void test_incremental_decode() {
    printf("[test 4] incremental decode (300 + 50 x 1) == 350-token prefill\n");
    const int P = 300, N = 50, T = P + N;

    Rope rope;
    rope.build(1024, 64, 1e7f);
    DevLayer L;
    L.alloc(T, 1, T / L.cr + 2, T + 8, rope);

    Rng rng(2024);
    std::vector<bf16> qk((size_t)T * (L.Hq_idx + L.Hkv_idx) * L.D_idx);
    for (auto &x : qk) x = f2bf(rng.normalish());
    std::vector<bf16> qn(L.D_idx), kn(L.D_idx);
    for (auto &x : qn) x = f2bf(rng.normalish() * 0.1f);
    for (auto &x : kn) x = f2bf(rng.normalish() * 0.1f);
    std::vector<bf16> aqn(L.D), akn(L.D);
    for (auto &x : aqn) x = f2bf(rng.normalish() * 0.1f);
    for (auto &x : akn) x = f2bf(rng.normalish() * 0.1f);
    std::vector<int> sl(T, 0), ps(T);
    for (int t = 0; t < T; ++t) ps[t] = t;
    std::vector<bf16> q((size_t)T * L.Hq * L.D), k((size_t)T * L.Hkv * L.D),
        v((size_t)T * L.Hkv * L.D);
    for (auto &x : q) x = f2bf(rng.normalish());
    for (auto &x : k) x = f2bf(rng.normalish());
    for (auto &x : v) x = f2bf(rng.normalish());

    CUDA_OK(cudaMemcpy(L.q_norm_w, qn.data(), L.D_idx * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.k_norm_w, kn.data(), L.D_idx * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.attn_q_norm_w, aqn.data(), L.D * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.attn_k_norm_w, akn.data(), L.D * sizeof(bf16), cudaMemcpyHostToDevice));

    // ---- full prefill of T tokens ----
    L.reset_caches();
    L.upload_rows(qk, sl, ps, T);
    REQUIRE(L.run_indexer(T) == 0, "indexer failed");
    CUDA_OK(cudaMemcpy(L.q, q.data(), q.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.k, k.data(), k.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.v, v.data(), v.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    REQUIRE(ty_qsa_norm_heads(L.q, L.attn_q_norm_w, L.q, T, L.Hq, L.D, L.eps, nullptr) == 0, "norm q");
    REQUIRE(ty_qsa_norm_heads(L.k, L.attn_k_norm_w, L.k, T, L.Hkv, L.D, L.eps, nullptr) == 0, "norm k");
    REQUIRE(ty_qsa_rope_qk(L.q, L.k, L.cos_tab, L.sin_tab, L.pos, T, L.Hq, L.Hkv, L.D,
                            L.rotary_dim, nullptr) == 0, "rope");
    REQUIRE(ty_qsa_attention(L.q, L.k, L.v, L.out_idx, L.k_cache, L.v_cache, L.slot, L.pos,
                             L.kv_len, L.attn, T, L.S, L.max_len, L.Hq, L.Hkv, L.D, L.idx_width,
                             L.ws, L.ws_bytes, nullptr) == 0, "attention");
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<bf16> prefill_attn((size_t)T * L.Hq * L.D);
    CUDA_OK(cudaMemcpy(prefill_attn.data(), L.attn, prefill_attn.size() * sizeof(bf16),
                       cudaMemcpyDeviceToHost));

    // ---- prefill P then decode N tokens one at a time ----
    L.reset_caches();
    std::vector<bf16> qk_p(qk.begin(), qk.begin() + (size_t)P * (L.Hq_idx + L.Hkv_idx) * L.D_idx);
    std::vector<int> sl_p(sl.begin(), sl.begin() + P), ps_p(ps.begin(), ps.begin() + P);
    L.upload_rows(qk_p, sl_p, ps_p, P);
    REQUIRE(L.run_indexer(P) == 0, "indexer (prefill) failed");
    CUDA_OK(cudaMemcpy(L.q, q.data(), (size_t)P * L.Hq * L.D * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.k, k.data(), (size_t)P * L.Hkv * L.D * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.v, v.data(), (size_t)P * L.Hkv * L.D * sizeof(bf16), cudaMemcpyHostToDevice));
    REQUIRE(ty_qsa_norm_heads(L.q, L.attn_q_norm_w, L.q, P, L.Hq, L.D, L.eps, nullptr) == 0, "norm q");
    REQUIRE(ty_qsa_norm_heads(L.k, L.attn_k_norm_w, L.k, P, L.Hkv, L.D, L.eps, nullptr) == 0, "norm k");
    REQUIRE(ty_qsa_rope_qk(L.q, L.k, L.cos_tab, L.sin_tab, L.pos, P, L.Hq, L.Hkv, L.D,
                            L.rotary_dim, nullptr) == 0, "rope");
    REQUIRE(ty_qsa_attention(L.q, L.k, L.v, L.out_idx, L.k_cache, L.v_cache, L.slot, L.pos,
                             L.kv_len, L.attn, P, L.S, L.max_len, L.Hq, L.Hkv, L.D, L.idx_width,
                             L.ws, L.ws_bytes, nullptr) == 0, "attention");
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<bf16> dec_attn((size_t)N * L.Hq * L.D);
    for (int i = 0; i < N; ++i) {
        const int t = P + i;
        std::vector<bf16> qk_1(qk.begin() + (size_t)t * (L.Hq_idx + L.Hkv_idx) * L.D_idx,
                               qk.begin() + (size_t)(t + 1) * (L.Hq_idx + L.Hkv_idx) * L.D_idx);
        std::vector<int> sl_1(1, 0), ps_1(1, t);
        L.upload_rows(qk_1, sl_1, ps_1, 1);
        REQUIRE(L.run_indexer(1) == 0, "indexer (decode) failed");
        CUDA_OK(cudaMemcpy(L.q, q.data() + (size_t)t * L.Hq * L.D, (size_t)L.Hq * L.D * sizeof(bf16),
                           cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(L.k, k.data() + (size_t)t * L.Hkv * L.D, (size_t)L.Hkv * L.D * sizeof(bf16),
                           cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(L.v, v.data() + (size_t)t * L.Hkv * L.D, (size_t)L.Hkv * L.D * sizeof(bf16),
                           cudaMemcpyHostToDevice));
        REQUIRE(ty_qsa_norm_heads(L.q, L.attn_q_norm_w, L.q, 1, L.Hq, L.D, L.eps, nullptr) == 0, "norm q");
        REQUIRE(ty_qsa_norm_heads(L.k, L.attn_k_norm_w, L.k, 1, L.Hkv, L.D, L.eps, nullptr) == 0, "norm k");
        REQUIRE(ty_qsa_rope_qk(L.q, L.k, L.cos_tab, L.sin_tab, L.pos, 1, L.Hq, L.Hkv, L.D,
                               L.rotary_dim, nullptr) == 0, "rope");
        REQUIRE(ty_qsa_attention(L.q, L.k, L.v, L.out_idx, L.k_cache, L.v_cache, L.slot, L.pos,
                                 L.kv_len, L.attn, 1, L.S, L.max_len, L.Hq, L.Hkv, L.D,
                                 L.idx_width, L.ws, L.ws_bytes, nullptr) == 0, "attention");
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(&dec_attn[(size_t)i * L.Hq * L.D], L.attn,
                           (size_t)L.Hq * L.D * sizeof(bf16), cudaMemcpyDeviceToHost));
    }

    double max_err = 0.0;
    int diff = 0;
    for (int i = 0; i < N; ++i)
        for (size_t j = 0; j < (size_t)L.Hq * L.D; ++j) {
            const float a = bf2f(dec_attn[(size_t)i * L.Hq * L.D + j]);
            const float b = bf2f(prefill_attn[(size_t)(P + i) * L.Hq * L.D + j]);
            if (a != b) ++diff;
            max_err = std::max(max_err, (double)std::fabs(a - b));
        }
    printf("  decode vs prefill: %d elements differ, max abs err %.6g\n", diff, max_err);
    REQUIRE(max_err < 0.02, "incremental decode differs from prefill");

    L.free_all();
}

// ---------------------------------------------------------------------------
// test 5: long context (budget actually binds)
// ---------------------------------------------------------------------------

static void test_long_context() {
    printf("[test 5] long context: %d positions, budget %d, compress ratio %d\n", 5000, 2048, 4);
    const int T = 5000;
    Rope rope;
    rope.build(T + 8, 64, 1e7f);
    DevLayer L;
    L.alloc(T, 1, T / L.cr + 2, T + 8, rope);

    Rng rng(31337);
    std::vector<bf16> qk((size_t)T * (L.Hq_idx + L.Hkv_idx) * L.D_idx);
    for (auto &x : qk) x = f2bf(rng.normalish());
    std::vector<bf16> qn(L.D_idx), kn(L.D_idx);
    for (auto &x : qn) x = f2bf(rng.normalish() * 0.1f);
    for (auto &x : kn) x = f2bf(rng.normalish() * 0.1f);
    std::vector<bf16> aqn(L.D), akn(L.D);
    for (auto &x : aqn) x = f2bf(rng.normalish() * 0.1f);
    for (auto &x : akn) x = f2bf(rng.normalish() * 0.1f);
    std::vector<int> sl(T, 0), ps(T);
    for (int t = 0; t < T; ++t) ps[t] = t;

    CUDA_OK(cudaMemcpy(L.q_norm_w, qn.data(), L.D_idx * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.k_norm_w, kn.data(), L.D_idx * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.attn_q_norm_w, aqn.data(), L.D * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.attn_k_norm_w, akn.data(), L.D * sizeof(bf16), cudaMemcpyHostToDevice));
    L.upload_rows(qk, sl, ps, T);
    REQUIRE(L.run_indexer(T) == 0, "indexer failed");
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<int> idx_dev((size_t)T * L.idx_width);
    CUDA_OK(cudaMemcpy(idx_dev.data(), L.out_idx, idx_dev.size() * sizeof(int),
                       cudaMemcpyDeviceToHost));

    CpuIndexer st;
    st.D_idx = L.D_idx; st.Hq_idx = L.Hq_idx; st.Hkv_idx = L.Hkv_idx; st.cr = L.cr;
    st.budget = L.budget; st.group_budget = L.budget / L.cr; st.rotary_dim = L.rotary_dim;
    st.eps = L.eps;
    st.reset(1, L.max_groups);
    std::vector<int> idx_cpu((size_t)T * L.idx_width, -2);
    cpu_indexer_step(st, qk, qn, kn, rope.cos.data(), rope.sin.data(), sl.data(), ps.data(), T,
                     idx_cpu, L.idx_width);

    int diff = 0;
    size_t first = (size_t)-1;
    for (size_t i = 0; i < idx_cpu.size(); ++i)
        if (idx_cpu[i] != idx_dev[i]) {
            if (first == (size_t)-1) first = i;
            ++diff;
        }
    printf("  indexer: %d / %d selected positions differ (first at %s)\n", diff,
           (int)idx_cpu.size(), first == (size_t)-1 ? "none" : "a later position");
    REQUIRE(diff == 0, "long-context indexer selection differs from the CPU reference");

    // the tail holds the tokens of the (incomplete) group the current token
    // belongs to: for row r it is non-empty iff (r+1) % compress_ratio != 0
    for (int row : {T - 2, T - 1}) {
        int nsel = 0, ntail = 0;
        for (int e = 0; e < L.idx_width; ++e)
            if (idx_dev[(size_t)row * L.idx_width + e] >= 0) ++nsel;
        for (int e = L.budget; e < L.idx_width; ++e)
            if (idx_dev[(size_t)row * L.idx_width + e] >= 0) ++ntail;
        const int expect_tail = ((row + 1) % L.cr == 0) ? 0 : L.cr - 1;
        printf("  row %d selected %d positions (%d in the tail, expected %d)\n", row, nsel, ntail,
               expect_tail);
        REQUIRE(nsel == L.budget + ntail, "unexpected number of selected positions");
        REQUIRE(ntail == expect_tail, "unexpected tail size");
    }

    L.free_all();
}

// ---------------------------------------------------------------------------
// test 6: timings
// ---------------------------------------------------------------------------

static float time_ms(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.f;
    CUDA_OK(cudaEventElapsedTime(&ms, a, b));
    return ms;
}

static void test_timings() {
    printf("[test 6] timings\n");
    Rope rope;
    rope.build(32768 + 8, 64, 1e7f);

    // ---- prefill T=2048 ----
    {
        const int T = 2048;
        DevLayer L;
        L.alloc(T, 1, 2048 / L.cr + 2, 4096, rope);
        Rng rng(5);
        std::vector<bf16> qk((size_t)T * (L.Hq_idx + L.Hkv_idx) * L.D_idx);
        for (auto &x : qk) x = f2bf(rng.normalish());
        std::vector<bf16> qn(L.D_idx), kn(L.D_idx);
        for (auto &x : qn) x = f2bf(rng.normalish() * 0.1f);
        for (auto &x : kn) x = f2bf(rng.normalish() * 0.1f);
        std::vector<bf16> aqn(L.D), akn(L.D);
        for (auto &x : aqn) x = f2bf(rng.normalish() * 0.1f);
        for (auto &x : akn) x = f2bf(rng.normalish() * 0.1f);
        std::vector<int> sl(T, 0), ps(T);
        for (int t = 0; t < T; ++t) ps[t] = t;
        std::vector<bf16> q((size_t)T * L.Hq * L.D), k((size_t)T * L.Hkv * L.D),
            v((size_t)T * L.Hkv * L.D);
        for (auto &x : q) x = f2bf(rng.normalish());
        for (auto &x : k) x = f2bf(rng.normalish());
        for (auto &x : v) x = f2bf(rng.normalish());
        CUDA_OK(cudaMemcpy(L.q_norm_w, qn.data(), L.D_idx * sizeof(bf16), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(L.k_norm_w, kn.data(), L.D_idx * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.attn_q_norm_w, aqn.data(), L.D * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.attn_k_norm_w, akn.data(), L.D * sizeof(bf16), cudaMemcpyHostToDevice));
        L.upload_rows(qk, sl, ps, T);
        CUDA_OK(cudaMemcpy(L.q, q.data(), q.size() * sizeof(bf16), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(L.k, k.data(), k.size() * sizeof(bf16), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(L.v, v.data(), v.size() * sizeof(bf16), cudaMemcpyHostToDevice));

        cudaEvent_t e0, e1;
        CUDA_OK(cudaEventCreate(&e0));
        CUDA_OK(cudaEventCreate(&e1));
        const int reps = 5;
        float idx_ms = 0.f, attn_ms = 0.f;
        for (int r = 0; r < reps; ++r) {
            L.reset_caches();
            CUDA_OK(cudaEventRecord(e0));
            REQUIRE(L.run_indexer(T) == 0, "indexer failed");
            CUDA_OK(cudaEventRecord(e1));
            CUDA_OK(cudaEventSynchronize(e1));
            idx_ms += time_ms(e0, e1);
            CUDA_OK(cudaEventRecord(e0));
            REQUIRE(ty_qsa_attention(L.q, L.k, L.v, L.out_idx, L.k_cache, L.v_cache, L.slot, L.pos,
                                     L.kv_len, L.attn, T, L.S, L.max_len, L.Hq, L.Hkv, L.D,
                                     L.idx_width, L.ws, L.ws_bytes, nullptr) == 0,
                    "attention failed");
            CUDA_OK(cudaEventRecord(e1));
            CUDA_OK(cudaEventSynchronize(e1));
            attn_ms += time_ms(e0, e1);
        }
        printf("  prefill T=2048: indexer %.3f ms, attention %.3f ms (per rep)\n", idx_ms / reps,
               attn_ms / reps);
        CUDA_OK(cudaEventDestroy(e0));
        CUDA_OK(cudaEventDestroy(e1));
        L.free_all();
    }

    // ---- decode T=1 and T=32 at a 32k context ----
    const int batches[2] = {1, 32};
    for (int bi = 0; bi < 2; ++bi) {
        const int batch = batches[bi];
        const int CTX = 32768;
        DevLayer L;
        L.alloc(batch, batch, CTX / L.cr + 2, CTX + 8, rope);
        Rng rng(9);
        std::vector<bf16> qk((size_t)batch * (L.Hq_idx + L.Hkv_idx) * L.D_idx);
        for (auto &x : qk) x = f2bf(rng.normalish());
        std::vector<bf16> qn(L.D_idx), kn(L.D_idx);
        for (auto &x : qn) x = f2bf(rng.normalish() * 0.1f);
        for (auto &x : kn) x = f2bf(rng.normalish() * 0.1f);
        std::vector<bf16> aqn(L.D), akn(L.D);
        for (auto &x : aqn) x = f2bf(rng.normalish() * 0.1f);
        for (auto &x : akn) x = f2bf(rng.normalish() * 0.1f);
        std::vector<int> sl(batch), ps(batch);
        for (int t = 0; t < batch; ++t) {
            sl[t] = t;
            ps[t] = CTX - 1;
        }
        std::vector<bf16> q((size_t)batch * L.Hq * L.D), k((size_t)batch * L.Hkv * L.D),
            v((size_t)batch * L.Hkv * L.D);
        for (auto &x : q) x = f2bf(rng.normalish());
        for (auto &x : k) x = f2bf(rng.normalish());
        for (auto &x : v) x = f2bf(rng.normalish());
        CUDA_OK(cudaMemcpy(L.q_norm_w, qn.data(), L.D_idx * sizeof(bf16), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(L.k_norm_w, kn.data(), L.D_idx * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.attn_q_norm_w, aqn.data(), L.D * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.attn_k_norm_w, akn.data(), L.D * sizeof(bf16), cudaMemcpyHostToDevice));
        L.upload_rows(qk, sl, ps, batch);

        // fill the caches so that the decode step sees a full 32k context
        std::vector<bf16> kc((size_t)batch * CTX * L.Hkv * L.D);
        for (auto &x : kc) x = f2bf(rng.normalish());
        CUDA_OK(cudaMemcpy(L.k_cache, kc.data(), kc.size() * sizeof(bf16), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(L.v_cache, kc.data(), kc.size() * sizeof(bf16), cudaMemcpyHostToDevice));
        std::vector<bf16> ic((size_t)batch * (CTX / L.cr + 2) * L.D_idx);
        for (auto &x : ic) x = f2bf(rng.normalish());
        CUDA_OK(cudaMemcpy(L.idx_k_cache, ic.data(), ic.size() * sizeof(bf16), cudaMemcpyHostToDevice));
        std::vector<int> ng(batch, CTX / L.cr);
        CUDA_OK(cudaMemcpy(L.idx_ngroups, ng.data(), ng.size() * sizeof(int), cudaMemcpyHostToDevice));
        std::vector<int> tl(batch, 0);
        CUDA_OK(cudaMemcpy(L.idx_tail_len, tl.data(), tl.size() * sizeof(int), cudaMemcpyHostToDevice));
        std::vector<int> kl(batch, CTX);
        CUDA_OK(cudaMemcpy(L.kv_len, kl.data(), kl.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(L.q, q.data(), q.size() * sizeof(bf16), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(L.k, k.data(), k.size() * sizeof(bf16), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(L.v, v.data(), v.size() * sizeof(bf16), cudaMemcpyHostToDevice));

        cudaEvent_t e0, e1;
        CUDA_OK(cudaEventCreate(&e0));
        CUDA_OK(cudaEventCreate(&e1));
        const int reps = 20;
        float idx_ms = 0.f, attn_ms = 0.f;
        for (int r = 0; r < reps; ++r) {
            CUDA_OK(cudaEventRecord(e0));
            REQUIRE(L.run_indexer(batch) == 0, "indexer failed");
            CUDA_OK(cudaEventRecord(e1));
            CUDA_OK(cudaEventSynchronize(e1));
            idx_ms += time_ms(e0, e1);
            CUDA_OK(cudaEventRecord(e0));
            REQUIRE(ty_qsa_attention(L.q, L.k, L.v, L.out_idx, L.k_cache, L.v_cache, L.slot, L.pos,
                                     L.kv_len, L.attn, batch, L.S, L.max_len, L.Hq, L.Hkv, L.D,
                                     L.idx_width, L.ws, L.ws_bytes, nullptr) == 0,
                    "attention failed");
            CUDA_OK(cudaEventRecord(e1));
            CUDA_OK(cudaEventSynchronize(e1));
            attn_ms += time_ms(e0, e1);
        }
        printf("  decode T=%d @32k: indexer %.3f ms, attention %.3f ms (per rep)\n", batch,
               idx_ms / reps, attn_ms / reps);
        CUDA_OK(cudaEventDestroy(e0));
        CUDA_OK(cudaEventDestroy(e1));
        L.free_all();
    }
}

// ---------------------------------------------------------------------------
// test 7: the tiny oracle model's exact dimensions
// ---------------------------------------------------------------------------
//
// The engine drives the QSA kernels with the tiny model's shapes:
//   T=48, S=1, max_groups=129, indexer 4 q heads / 1 kv head, head_dim 32,
//   budget 32, compress_ratio 4, attention 4 heads / 2 kv heads, head_dim 64.
// `cfg.rotary_dim()` is head_dim*partial_rotary_factor = 64*0.25 = 16 for that
// model; the bug report quoted 32, so both are exercised.  The workspace is
// poisoned on purpose: the indexer must not read anything it did not write.

static void test_tiny_dims(int rotary_dim) {
    printf("[test 7] tiny oracle dims (T=48, rotary_dim=%d, poisoned workspace)\n", rotary_dim);
    const int T = 48, S = 1, max_groups = 129, max_len = 512;
    const int Hq = 4, Hkv = 2, D = 64;
    const int Hq_idx = 4, Hkv_idx = 1, D_idx = 32, budget = 32, cr = 4;

    Rope rope;
    rope.build(max_len, rotary_dim, 1e7f);
    DevLayer L;
    L.Hq = Hq;
    L.Hkv = Hkv;
    L.D = D;
    L.Hq_idx = Hq_idx;
    L.Hkv_idx = Hkv_idx;
    L.D_idx = D_idx;
    L.rotary_dim = rotary_dim;
    L.budget = budget;
    L.cr = cr;
    L.poison_ws = true;
    L.alloc(T, S, max_groups, max_len, rope);

    Rng rng(0x7175a);
    std::vector<bf16> qk((size_t)T * (Hq_idx + Hkv_idx) * D_idx);
    for (auto &x : qk) x = f2bf(rng.normalish());
    std::vector<bf16> qn(D_idx), kn(D_idx);
    for (auto &x : qn) x = f2bf(rng.normalish() * 0.1f);
    for (auto &x : kn) x = f2bf(rng.normalish() * 0.1f);
    std::vector<bf16> aqn(D), akn(D);
    for (auto &x : aqn) x = f2bf(rng.normalish() * 0.1f);
    for (auto &x : akn) x = f2bf(rng.normalish() * 0.1f);
    std::vector<int> sl(T, 0), ps(T);
    for (int t = 0; t < T; ++t) ps[t] = t;

    std::vector<bf16> q((size_t)T * Hq * D), k((size_t)T * Hkv * D),
        v((size_t)T * Hkv * D);
    for (auto &x : q) x = f2bf(rng.normalish());
    for (auto &x : k) x = f2bf(rng.normalish());
    for (auto &x : v) x = f2bf(rng.normalish());

    L.upload_rows(qk, sl, ps, T);
    CUDA_OK(cudaMemcpy(L.q_norm_w, qn.data(), D_idx * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.k_norm_w, kn.data(), D_idx * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.attn_q_norm_w, aqn.data(), D * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.attn_k_norm_w, akn.data(), D * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.q, q.data(), q.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.k, k.data(), k.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.v, v.data(), v.size() * sizeof(bf16), cudaMemcpyHostToDevice));

    REQUIRE(L.run_indexer(T) == 0, "ty_qsa_indexer returned non-zero");
    REQUIRE(ty_qsa_norm_heads(L.q, L.attn_q_norm_w, L.q, T, Hq, D, L.eps, nullptr) == 0,
            "ty_qsa_norm_heads(q) failed");
    REQUIRE(ty_qsa_norm_heads(L.k, L.attn_k_norm_w, L.k, T, Hkv, D, L.eps, nullptr) == 0,
            "ty_qsa_norm_heads(k) failed");
    REQUIRE(ty_qsa_rope_qk(L.q, L.k, L.cos_tab, L.sin_tab, L.pos, T, Hq, Hkv, D, rotary_dim,
                            nullptr) == 0,
            "ty_qsa_rope_qk failed");
    REQUIRE(ty_qsa_attention(L.q, L.k, L.v, L.out_idx, L.k_cache, L.v_cache, L.slot, L.pos,
                             L.kv_len, L.attn, T, S, max_len, Hq, Hkv, D, L.idx_width, L.ws,
                             L.ws_bytes, nullptr) == 0,
            "ty_qsa_attention failed");
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<int> idx_dev((size_t)T * L.idx_width);
    CUDA_OK(cudaMemcpy(idx_dev.data(), L.out_idx, idx_dev.size() * sizeof(int),
                       cudaMemcpyDeviceToHost));
    std::vector<bf16> attn_dev((size_t)T * Hq * D);
    CUDA_OK(cudaMemcpy(attn_dev.data(), L.attn, attn_dev.size() * sizeof(bf16),
                       cudaMemcpyDeviceToHost));

    CpuIndexer st;
    st.D_idx = D_idx;
    st.Hq_idx = Hq_idx;
    st.Hkv_idx = Hkv_idx;
    st.cr = cr;
    st.budget = budget;
    st.group_budget = budget / cr;
    st.rotary_dim = rotary_dim;
    st.eps = L.eps;
    st.reset(S, max_groups);
    std::vector<int> idx_cpu((size_t)T * L.idx_width, -2);
    cpu_indexer_step(st, qk, qn, kn, rope.cos.data(), rope.sin.data(), sl.data(), ps.data(), T,
                     idx_cpu, L.idx_width);

    int diff = 0, first_diff = -1;
    for (size_t i = 0; i < idx_cpu.size(); ++i)
        if (idx_cpu[i] != idx_dev[i]) {
            if (first_diff < 0) first_diff = (int)i;
            ++diff;
        }
    printf("  indexer: %d / %d selected positions differ (first at %d)\n", diff,
           (int)idx_cpu.size(), first_diff);
    REQUIRE(diff == 0, "indexer selection differs from the CPU reference");

    std::vector<bf16> qn_out = q, kn_out = k;
    cpu_norm_heads(q.data(), aqn.data(), qn_out.data(), T, Hq, D, L.eps);
    cpu_norm_heads(k.data(), akn.data(), kn_out.data(), T, Hkv, D, L.eps);
    cpu_rope(qn_out.data(), qn_out.data(), rope.cos.data(), rope.sin.data(), ps.data(), T, Hq, D,
             rotary_dim);
    cpu_rope(kn_out.data(), kn_out.data(), rope.cos.data(), rope.sin.data(), ps.data(), T, Hkv, D,
             rotary_dim);

    std::vector<bf16> kc((size_t)max_len * Hkv * D, 0.f), vc = kc;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < Hkv; ++h)
            for (int d = 0; d < D; ++d) {
                kc[((size_t)ps[t] * Hkv + h) * D + d] = kn_out[((size_t)t * Hkv + h) * D + d];
                vc[((size_t)ps[t] * Hkv + h) * D + d] = v[((size_t)t * Hkv + h) * D + d];
            }
    std::vector<bf16> attn_cpu((size_t)T * Hq * D, 0.f);
    cpu_attention(qn_out.data(), kc.data(), vc.data(), idx_cpu.data(), sl.data(), attn_cpu.data(),
                  T, Hq, Hkv, D, L.idx_width, max_len);

    double max_err = 0.0;
    int ndiff = 0;
    for (size_t i = 0; i < attn_cpu.size(); ++i) {
        const double e = std::fabs((double)bf2f(attn_cpu[i]) - bf2f(attn_dev[i]));
        if (e > 0) ++ndiff;
        max_err = std::max(max_err, e);
    }
    printf("  attention: max abs error %.6g (%d / %d elements differ)\n", max_err, ndiff,
           (int)attn_cpu.size());
    REQUIRE(max_err < 0.02, "attention output error too large");

    L.free_all();
}

// ---------------------------------------------------------------------------
// test 8: a single-token decode step on top of a non-empty compression tail
// ---------------------------------------------------------------------------
//
// A 3-token prefill leaves no complete compression group (compress_ratio 4),
// so all three tokens live in the tail.  The next decode step completes the
// first group from the tail plus the new token, and the step after that
// starts a new tail.  This is the path the engine takes for every decode
// step, and the one where the tail bookkeeping matters.

static void test_decode_with_tail() {
    printf("[test 8] decode step on top of a non-empty compression tail\n");
    const int Tpre = 3; // 3 tokens -> tail of 3, no complete group
    const int cr = 4;
    const int T = Tpre + 2; // prefill + 2 decode steps
    const int S = 1, max_groups = 32, max_len = 128;
    const int Hq = 4, Hkv = 2, D = 64;
    const int Hq_idx = 4, Hkv_idx = 1, D_idx = 32, budget = 32, rotary_dim = 16;

    Rope rope;
    rope.build(max_len, rotary_dim, 1e7f);
    DevLayer L;
    L.Hq = Hq;
    L.Hkv = Hkv;
    L.D = D;
    L.Hq_idx = Hq_idx;
    L.Hkv_idx = Hkv_idx;
    L.D_idx = D_idx;
    L.rotary_dim = rotary_dim;
    L.budget = budget;
    L.cr = cr;
    L.poison_ws = true;
    L.alloc(T, S, max_groups, max_len, rope);

    Rng rng(0xdec0de);
    std::vector<bf16> qk((size_t)T * (Hq_idx + Hkv_idx) * D_idx);
    for (auto &x : qk) x = f2bf(rng.normalish());
    std::vector<bf16> qn(D_idx), kn(D_idx);
    for (auto &x : qn) x = f2bf(rng.normalish() * 0.1f);
    for (auto &x : kn) x = f2bf(rng.normalish() * 0.1f);
    std::vector<int> sl(T, 0), ps(T);
    for (int t = 0; t < T; ++t) ps[t] = t;

    CUDA_OK(cudaMemcpy(L.q_norm_w, qn.data(), D_idx * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(L.k_norm_w, kn.data(), D_idx * sizeof(bf16), cudaMemcpyHostToDevice));

    CpuIndexer st;
    st.D_idx = D_idx;
    st.Hq_idx = Hq_idx;
    st.Hkv_idx = Hkv_idx;
    st.cr = cr;
    st.budget = budget;
    st.group_budget = budget / cr;
    st.rotary_dim = rotary_dim;
    st.eps = L.eps;
    st.reset(S, max_groups);

    // step 0: the whole prefill at once; step 1/2: one token each
    const int steps[3] = {Tpre, 1, 1};
    const int qkv_dim = (Hq_idx + Hkv_idx) * D_idx;
    int base = 0;
    for (int s = 0; s < 3; ++s) {
        const int rows = steps[s];
        // the kernel sees the rows of this step as rows 0..rows-1
        std::vector<bf16> qk_step(qk.begin() + (size_t)base * qkv_dim,
                                  qk.begin() + (size_t)(base + rows) * qkv_dim);
        std::vector<int> sl_step(sl.begin() + base, sl.begin() + base + rows);
        std::vector<int> ps_step(ps.begin() + base, ps.begin() + base + rows);
        L.upload_rows(qk_step, sl_step, ps_step, rows);
        REQUIRE(L.run_indexer(rows) == 0, "ty_qsa_indexer returned non-zero");
        CUDA_OK(cudaDeviceSynchronize());

        std::vector<int> idx_dev((size_t)rows * L.idx_width);
        CUDA_OK(cudaMemcpy(idx_dev.data(), L.out_idx, idx_dev.size() * sizeof(int),
                           cudaMemcpyDeviceToHost));
        std::vector<int> idx_cpu((size_t)rows * L.idx_width, -2);
        cpu_indexer_step(st, qk_step, qn, kn, rope.cos.data(), rope.sin.data(), sl_step.data(),
                         ps_step.data(), rows, idx_cpu, L.idx_width);
        int diff = 0;
        for (size_t i = 0; i < idx_cpu.size(); ++i)
            if (idx_cpu[i] != idx_dev[i]) ++diff;
        printf("  step %d (%d row%s): %d / %d selected positions differ\n", s, rows,
               rows == 1 ? "" : "s", diff, (int)idx_cpu.size());
        REQUIRE(diff == 0, "indexer selection differs from the CPU reference");
        base += rows;
    }

    // the tail bookkeeping: 3 tokens -> tail of 3, then a complete group and an
    // empty tail, then a tail of 1
    std::vector<int> tail_len(S), ngroups(S);
    CUDA_OK(cudaMemcpy(tail_len.data(), L.idx_tail_len, S * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(ngroups.data(), L.idx_ngroups, S * sizeof(int), cudaMemcpyDeviceToHost));
    printf("  after 5 tokens: ngroups=%d tail_len=%d (expected 1 / 1)\n", ngroups[0], tail_len[0]);
    REQUIRE(ngroups[0] == 1, "wrong number of completed compression groups");
    REQUIRE(tail_len[0] == 1, "wrong compression tail length");

    L.free_all();
}

// ---------------------------------------------------------------------------
// test 9: the shapes the engine uses must not hang
// ---------------------------------------------------------------------------
//
// The indexer used to livelock on some shapes (an unsigned overflow in the
// binary search for the top-k threshold).  Every launch is therefore guarded
// by a deadline; a kernel that never finishes aborts the test instead of
// hanging the machine.

static bool run_indexer_with_deadline(DevLayer &L, int rows, double seconds) {
    cudaEvent_t ev;
    CUDA_OK(cudaEventCreate(&ev));
    CUDA_OK(cudaEventRecord(ev, 0));
    if (L.run_indexer(rows) != 0) {
        cudaEventDestroy(ev);
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        const cudaError_t q = cudaEventQuery(ev);
        if (q == cudaSuccess) break;
        if (q != cudaErrorNotReady) {
            fprintf(stderr, "cudaEventQuery failed: %s\n", cudaGetErrorString(q));
            cudaEventDestroy(ev);
            return false;
        }
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                              .count();
        if (el > seconds) {
            fprintf(stderr, "\n*** TIMEOUT: the indexer did not finish within %.1f s ***\n",
                    seconds);
            fflush(stderr);
            _exit(3); // tear the context down so the stuck kernel dies with us
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    cudaEventDestroy(ev);
    return true;
}

static void test_no_hang() {
    printf("[test 9] no hang for the engine's shapes\n");
    struct Case {
        int T, S, max_groups, max_len, rotary_dim;
    };
    const Case cases[] = {
        {1, 1, 129, 512, 16},   // a single decode step
        {48, 1, 129, 512, 16},  // the tiny oracle model's prefill
        {2048, 8, 2049, 8192, 64}, // a long prefill with 8 packed sequences
    };
    for (const Case &c : cases) {
        Rope rope;
        rope.build(c.max_len, c.rotary_dim, 1e7f);
        DevLayer L;
        L.Hq = 4;
        L.Hkv = 2;
        L.D = 64;
        L.Hq_idx = 4;
        L.Hkv_idx = 1;
        L.D_idx = 32;
        L.rotary_dim = c.rotary_dim;
        L.budget = 32;
        L.cr = 4;
        L.poison_ws = true;
        L.alloc(c.T, c.S, c.max_groups, c.max_len, rope);

        Rng rng(1234u + (unsigned)c.T);
        std::vector<bf16> qk((size_t)c.T * (L.Hq_idx + L.Hkv_idx) * L.D_idx);
        for (auto &x : qk) x = f2bf(rng.normalish());
        std::vector<bf16> qn(L.D_idx), kn(L.D_idx);
        for (auto &x : qn) x = f2bf(rng.normalish() * 0.1f);
        for (auto &x : kn) x = f2bf(rng.normalish() * 0.1f);
        std::vector<int> sl(c.T), ps(c.T);
        // pack `S` sequences of equal length
        const int per = c.T / c.S;
        for (int t = 0; t < c.T; ++t) {
            sl[t] = t / per;
            ps[t] = t % per;
        }
        L.upload_rows(qk, sl, ps, c.T);
        CUDA_OK(cudaMemcpy(L.q_norm_w, qn.data(), L.D_idx * sizeof(bf16),
                           cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(L.k_norm_w, kn.data(), L.D_idx * sizeof(bf16),
                           cudaMemcpyHostToDevice));

        const bool ok = run_indexer_with_deadline(L, c.T, 30.0);
        printf("  T=%-5d S=%-2d max_groups=%-5d rotary_dim=%-3d : %s\n", c.T, c.S, c.max_groups,
               c.rotary_dim, ok ? "completed" : "FAILED");
        REQUIRE(ok, "the indexer did not complete");

        // sanity: every selected position must be a valid rank of its sequence
        std::vector<int> idx((size_t)c.T * L.idx_width);
        CUDA_OK(cudaMemcpy(idx.data(), L.out_idx, idx.size() * sizeof(int),
                           cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int t = 0; t < c.T; ++t)
            for (int e = 0; e < L.idx_width; ++e) {
                const int p = idx[(size_t)t * L.idx_width + e];
                if (p < -1 || p > ps[t]) ++bad;
            }
        REQUIRE(bad == 0, "the indexer selected positions outside the sequence");
        L.free_all();
    }
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int dev = 0;
    CUDA_OK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CUDA_OK(cudaGetDeviceProperties(&prop, dev));
    printf("device: %s (sm_%d%d, %d SMs)\n\n", prop.name, prop.major, prop.minor,
           prop.multiProcessorCount);

    test_basic();
    test_chunked_prefill();
    test_incremental_decode();
    test_long_context();
    test_tiny_dims(16);
    test_tiny_dims(32);
    test_decode_with_tail();
    test_no_hang();
    test_timings();

    printf("\n%d checks, %s\n", g_checks, g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
