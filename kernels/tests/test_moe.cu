// tenyak MoE kernel tests: router + routed expert grouped GEMMs.
//
// Self-contained C++ main() with a CPU reference transcribed from
// refdata/upstream/modeling_qwen4_moe.py (Qwen4MoeTextTopKRouter.forward and
// Qwen4MoeTextExperts.forward).
//
//   ./test_moe            run everything
//   ./test_moe quick      correctness only, skip the slow CPU references
//
// Exits non-zero if any check fails.

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

extern "C" {
int ty_moe_route(const void *logits, float *weights, void *weights_bf16,
                 int *indices, int T, int E, int K, int norm_topk_prob,
                 void *stream);
int ty_moe_sort_pairs(const void *indices, const void *weights_bf16,
                      void *workspace, size_t workspace_bytes, int T, int E, int K,
                      void *stream);
int ty_moe_experts(const void *x, const void *weights_bf16, const int *indices,
                   const void *gate_up_proj, const void *down_proj, void *out,
                   void *workspace, size_t workspace_bytes, int T, int E, int K,
                   int H, int I, void *stream);
size_t ty_moe_workspace_bytes(int T, int E, int K, int H, int I);
}

// ------------------------------------------------------------------ helpers

static int g_fail = 0;
static int g_checks = 0;

#define CUDA_CHECK(expr)                                                      \
    do {                                                                      \
        cudaError_t e_ = (expr);                                              \
        if (e_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__,  \
                    __LINE__, cudaGetErrorString(e_));                        \
            exit(2);                                                          \
        }                                                                     \
    } while (0)

// splitmix64
static uint64_t g_rng_state = 0x243F6A8885A308D3ull;
static uint64_t splitmix64_next() {
    uint64_t z = (g_rng_state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static void rng_seed(uint64_t s) { g_rng_state = s; }
static float rng_uniform() {  // [-1, 1)
    // 53 random bits -> [0,1) -> [-1,1)
    return (float)((int64_t)(splitmix64_next() >> 11)) * (1.0f / 9007199254740992.0f) * 2.0f - 1.0f;
}
static float rng_normal() {  // N(0,1) via Box-Muller
    float u1 = rng_uniform() * 0.5f + 0.5f;
    float u2 = rng_uniform();
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.f * logf(u1)) * cosf(6.28318530718f * u2);
}

// host bf16 (round to nearest even), matching __float2bfloat16
static uint16_t f2bf(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu))  // NaN
        return (uint16_t)((u >> 16) | 0x0040u);
    uint16_t r;
    if (u & 0x80000000u) {  // negative: round the magnitude, keep the sign
        uint32_t m = u & 0x7fffffffu;
        m += 0x7fffu + ((m >> 16) & 1u);
        r = (uint16_t)((m >> 16) | 0x8000u);
    } else {
        uint32_t m = u;
        m += 0x7fffu + ((m >> 16) & 1u);
        r = (uint16_t)(m >> 16);
    }
    return r;
}
static float bf2f(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// ------------------------------------------------------------- CPU reference

// Qwen4MoeTextTopKRouter.forward
//   probs = softmax(logits.float(), dim=-1)
//   top_value, indices = topk(probs, K)
//   if norm_topk_prob: top_value /= top_value.sum(-1, keepdim=True)
//
// The GPU breaks ties by the smaller expert index (a descending sort with an
// index-ascending tiebreak), so the reference does the same.
static void ref_route(const std::vector<float> &logits, int T, int E, int K,
                      bool norm, std::vector<float> &w, std::vector<int> &idx) {
    w.assign((size_t)T * K, 0.f);
    idx.assign((size_t)T * K, 0);
    std::vector<std::pair<float, int>> v(E);
    for (int t = 0; t < T; ++t) {
        const float *lr = &logits[(size_t)t * E];
        float mx = lr[0];
        for (int e = 1; e < E; ++e) mx = std::max(mx, lr[e]);
        float s = 0.f;
        for (int e = 0; e < E; ++e) {
            float p = expf(lr[e] - mx);
            v[e] = {p, e};
            s += p;
        }
        for (int e = 0; e < E; ++e) v[e].first /= s;
        std::partial_sort(v.begin(), v.begin() + K, v.end(),
                          [](const std::pair<float, int> &a,
                             const std::pair<float, int> &b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        float ssum = 0.f;
        for (int k = 0; k < K; ++k) ssum += v[k].first;
        for (int k = 0; k < K; ++k) {
            float val = norm ? v[k].first / ssum : v[k].first;
            w[(size_t)t * K + k] = val;
            idx[(size_t)t * K + k] = v[k].second;
        }
    }
}

// Qwen4MoeTextExperts.forward
//   for each hit expert:
//       gate, up = linear(x[token_idx], gate_up_proj[e]).chunk(2, dim=-1)
//       h = silu(gate) * up
//       o = linear(h, down_proj[e])
//       o = o * top_k_weights[token_idx, top_k_pos]
//       final.index_add_(0, token_idx, o)
//
// ROUND_IN  : the inputs (x, gate_up_proj, down_proj, routing weights) are
//             rounded to bf16, exactly like the checkpoint / the GPU see them.
// ROUND_MID : upstream's dtype behaviour -- the linear outputs, the silu, the
//             silu*up product and the per-expert contribution are bf16, and
//             the per-expert contributions are summed in bf16 (index_add_ on a
//             bf16 tensor).
//
// The per-expert contributions are computed first (one thread per expert,
// every (row, slot) written by exactly one thread) and then summed per token
// in upstream's order: ascending expert id, then ascending slot.  (Summing
// them inside the expert loop would race when two experts of the same token
// are handled by different threads.)
template <bool ROUND_IN, bool ROUND_MID>
static void ref_experts(const std::vector<float> &xf,      // [T, H] master
                        const std::vector<float> &wgu_f,    // [E, 2I, H] master
                        const std::vector<float> &wd_f,     // [E, H, I] master
                        const std::vector<float> &wf,       // [T, K] master
                        const std::vector<int> &idx,        // [T, K]
                        const std::vector<int> &rows,       // tokens to compute
                        int T, int E, int K, int H, int I,
                        std::vector<float> &out) {          // [rows.size(), H]
    const size_t nrows = rows.size();
    out.assign(nrows * H, 0.f);
    if (nrows == 0) return;

    // contribution of every (row, slot) pair: contrib[(ri*K+k)*H + n]
    std::vector<float> contrib(nrows * K * H, 0.f);

    std::vector<std::vector<std::pair<int, int>>> byexpert(E);  // (row, slot)
    for (size_t ri = 0; ri < nrows; ++ri) {
        int t = rows[ri];
        for (int k = 0; k < K; ++k) {
            int e = idx[(size_t)t * K + k];
            if (e >= 0 && e < E) byexpert[e].push_back({(int)ri, k});
        }
    }

    // the activations the reference sees
    std::vector<float> xr(nrows * H);
    for (size_t ri = 0; ri < nrows; ++ri)
        for (int h = 0; h < H; ++h) {
            float v = xf[(size_t)rows[ri] * H + h];
            xr[ri * H + h] = ROUND_IN ? bf2f(f2bf(v)) : v;
        }

    const int nthreads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    std::atomic<int> next_e{0};
    auto worker = [&]() {
        std::vector<float> h(I), gu(2 * (size_t)I * H), dn((size_t)H * I);
        for (;;) {
            int e = next_e++;
            if (e >= E) break;
            const std::vector<std::pair<int, int>> &lst = byexpert[e];
            if (lst.empty()) continue;
            const float *gu_src = &wgu_f[(size_t)e * 2 * I * H];
            const float *dn_src = &wd_f[(size_t)e * H * I];
            if (ROUND_IN) {
                for (size_t i = 0; i < gu.size(); ++i) gu[i] = bf2f(f2bf(gu_src[i]));
                for (size_t i = 0; i < dn.size(); ++i) dn[i] = bf2f(f2bf(dn_src[i]));
            } else {
                std::copy(gu_src, gu_src + gu.size(), gu.begin());
                std::copy(dn_src, dn_src + dn.size(), dn.begin());
            }
            for (size_t pi = 0; pi < lst.size(); ++pi) {
                int ri = lst[pi].first, k = lst[pi].second;
                const float *xt = &xr[(size_t)ri * H];
                for (int j = 0; j < I; ++j) {
                    const float *wg = &gu[(size_t)j * H];
                    const float *wu = &gu[(size_t)(I + j) * H];
                    float g = 0.f, u = 0.f;
                    for (int i = 0; i < H; ++i) {
                        g += wg[i] * xt[i];
                        u += wu[i] * xt[i];
                    }
                    if (ROUND_MID) {
                        g = bf2f(f2bf(g));  // bf16 linear output
                        u = bf2f(f2bf(u));
                        float s = bf2f(f2bf(g / (1.f + expf(-g))));  // bf16 silu
                        h[j] = bf2f(f2bf(s * u));                    // bf16 product
                    } else {
                        h[j] = (g / (1.f + expf(-g))) * u;
                    }
                }
                float *oc = &contrib[((size_t)ri * K + k) * H];
                for (int n = 0; n < H; ++n) {
                    const float *wd = &dn[(size_t)n * I];
                    float acc = 0.f;
                    for (int j = 0; j < I; ++j) acc += wd[j] * h[j];
                    oc[n] = ROUND_MID ? bf2f(f2bf(acc)) : acc;  // bf16 linear output
                }
            }
        }
    };
    for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker);
    for (auto &th : pool) th.join();

    // sum the contributions per token in upstream's order
    for (size_t ri = 0; ri < nrows; ++ri) {
        int t = rows[ri];
        std::vector<std::pair<int, int>> ord;  // (expert, slot)
        for (int k = 0; k < K; ++k) ord.push_back({idx[(size_t)t * K + k], k});
        std::sort(ord.begin(), ord.end());
        for (auto &pr : ord) {
            int k = pr.second;
            float w0 = wf[(size_t)t * K + k];
            float wgt = ROUND_IN ? bf2f(f2bf(w0)) : w0;
            const float *oc = &contrib[((size_t)ri * K + k) * H];
            for (int n = 0; n < H; ++n) {
                if (ROUND_MID) {
                    float prod = bf2f(f2bf(oc[n] * wgt));                    // bf16 product
                    out[ri * H + n] = bf2f(f2bf(out[ri * H + n] + prod));   // bf16 index_add_
                } else {
                    out[ri * H + n] += oc[n] * wgt;
                }
            }
        }
    }
}

// ---------------------------------------------------------------- device buf

struct DevBuf {
    void *p = nullptr;
    size_t bytes = 0;
    // returns false if the allocation failed (e.g. the GPU is full because
    // another process is using it); the caller then skips the case
    bool alloc(size_t b) {
        bytes = b;
        cudaError_t e = cudaMalloc(&p, b ? b : 1);
        if (e != cudaSuccess) {
            p = nullptr;
            cudaGetLastError();
            return false;
        }
        return true;
    }
    void free_() {
        if (p) CUDA_CHECK(cudaFree(p));
        p = nullptr;
    }
    ~DevBuf() { free_(); }
};

// ------------------------------------------------------------------- checks

// =========================================================== router test

static void test_route(int T, int E, int K, bool norm, int mode, uint64_t seed) {
    char name[160];
    snprintf(name, sizeof(name), "route T=%d E=%d K=%d norm=%d mode=%d", T, E, K,
             (int)norm, mode);

    rng_seed(seed);
    std::vector<float> logits((size_t)T * E);
    for (int t = 0; t < T; ++t) {
        for (int e = 0; e < E; ++e) {
            float v;
            if (mode == 0) {
                v = rng_normal() * 2.0f;
            } else if (mode == 1) {  // all equal -> every probability ties
                v = 1.0f;
            } else if (mode == 2) {  // extreme magnitudes
                int k = (int)(splitmix64_next() % 4);
                v = (k == 0) ? 1e30f : (k == 1) ? -1e30f : (k == 2) ? 3e4f : -3e4f;
            } else {  // moderate extremes
                v = rng_normal() * 100.0f;
            }
            logits[(size_t)t * E + e] = v;
        }
    }
    // the GPU only sees bf16 logits
    std::vector<uint16_t> logits_bf(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) logits_bf[i] = f2bf(logits[i]);
    // the reference must use the same bf16-rounded logits
    for (size_t i = 0; i < logits.size(); ++i) logits[i] = bf2f(logits_bf[i]);

    std::vector<float> w_ref;
    std::vector<int> idx_ref;
    ref_route(logits, T, E, K, norm, w_ref, idx_ref);

    DevBuf d_logits, d_w, d_wb, d_idx;
    d_logits.alloc(logits_bf.size() * 2);
    d_w.alloc((size_t)T * K * sizeof(float));
    d_wb.alloc((size_t)T * K * 2);
    d_idx.alloc((size_t)T * K * sizeof(int));
    CUDA_CHECK(cudaMemcpy(d_logits.p, logits_bf.data(), logits_bf.size() * 2,
                           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_w.p, 0xff, d_w.bytes));
    CUDA_CHECK(cudaMemset(d_wb.p, 0xff, d_wb.bytes));
    CUDA_CHECK(cudaMemset(d_idx.p, 0xff, d_idx.bytes));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    int rc = ty_moe_route(d_logits.p, (float *)d_w.p, d_wb.p, (int *)d_idx.p, T, E, K,
                          norm ? 1 : 0, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (rc != 0) {
        printf("  [FAIL] %s: ty_moe_route returned %d\n", name, rc);
        ++g_fail;
        ++g_checks;
        CUDA_CHECK(cudaStreamDestroy(stream));
        return;
    }

    std::vector<int> idx((size_t)T * K);
    std::vector<float> w((size_t)T * K);
    std::vector<uint16_t> wb((size_t)T * K);
    CUDA_CHECK(cudaMemcpy(idx.data(), d_idx.p, idx.size() * sizeof(int),
                           cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(w.data(), d_w.p, w.size() * sizeof(float),
                           cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(wb.data(), d_wb.p, wb.size() * 2, cudaMemcpyDeviceToHost));

    int nbad = 0;
    double werr = 0.0, bferr = 0.0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (idx[i] != idx_ref[i]) ++nbad;
        if (!std::isfinite(w[i]) || !std::isfinite(w_ref[i])) { ++nbad; continue; }
        werr = std::max(werr, (double)fabsf(w[i] - w_ref[i]));
        bferr = std::max(bferr, (double)fabsf(bf2f(wb[i]) - w_ref[i]));
    }
    ++g_checks;
    if (nbad != 0) ++g_fail;
    printf("  [%s] %-46s index_mismatch=%d  w_err=%.3g  bf16_err=%.3g\n",
           nbad == 0 ? "PASS" : "FAIL", name, nbad, werr, bferr);
    if (nbad) {
        for (size_t i = 0; i < idx.size() && i < 8; ++i)
            printf("      pair %zu: gpu idx=%d ref idx=%d\n", i, idx[i], idx_ref[i]);
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

// ========================================================== experts test

struct ExpertCase {
    int T, E, K, H, I;
    bool duplicate;   // force duplicate expert selections
    bool hot;         // route every token to the same few experts (>1 M-tile)
    int max_rows;     // how many output rows to verify against the CPU
};

// The data of one experts call (host masters + the bf16 views the GPU sees).
struct ExpertData {
    int T, E, K, H, I;
    std::vector<float> xf, wguf, wdf, wf;       // fp32 masters
    std::vector<uint16_t> xb, wgub, wdb, wb;    // bf16 views
    std::vector<int> idx;                       // [T, K]
};

static ExpertData make_expert_data(int T, int E, int K, int H, int I, uint64_t seed,
                                   bool duplicate, bool hot) {
    ExpertData d;
    d.T = T; d.E = E; d.K = K; d.H = H; d.I = I;
    rng_seed(seed);
    d.xf.resize((size_t)T * H);
    for (auto &v : d.xf) v = rng_normal();
    d.wguf.resize((size_t)E * 2 * I * H);
    for (auto &v : d.wguf) v = rng_normal() * 0.02f;
    d.wdf.resize((size_t)E * H * I);
    for (auto &v : d.wdf) v = rng_normal() * 0.02f;
    d.xb.resize(d.xf.size());  d.wgub.resize(d.wguf.size());
    d.wdb.resize(d.wdf.size());
    for (size_t i = 0; i < d.xf.size(); ++i) d.xb[i] = f2bf(d.xf[i]);
    for (size_t i = 0; i < d.wguf.size(); ++i) d.wgub[i] = f2bf(d.wguf[i]);
    for (size_t i = 0; i < d.wdf.size(); ++i) d.wdb[i] = f2bf(d.wdf[i]);

    // routing: distinct experts per token (like top-k), plus the routing
    // weights (bf16, renormalised) that the router would produce
    d.idx.assign((size_t)T * K, 0);
    d.wf.assign((size_t)T * K, 0.f);
    d.wb.assign((size_t)T * K, 0);
    for (int t = 0; t < T; ++t) {
        std::vector<int> pick;
        if (hot) {
            // every token picks the same K experts -> one expert gets T pairs,
            // i.e. several M-tiles -> its weights are streamed more than once
            for (int k = 0; k < K; ++k) pick.push_back(k % E);
        } else if (duplicate) {
            // small E, large K: the same expert may be selected twice
            for (int k = 0; k < K; ++k) pick.push_back((int)(splitmix64_next() % E));
        } else {
            std::vector<int> perm(E);
            for (int e = 0; e < E; ++e) perm[e] = e;
            for (int e = E - 1; e > 0; --e)
                std::swap(perm[e], perm[(int)(splitmix64_next() % (e + 1))]);
            for (int k = 0; k < K && k < E; ++k) pick.push_back(perm[k]);
            while ((int)pick.size() < K) pick.push_back(pick.back());
        }
        float sum = 0.f;
        for (int k = 0; k < K; ++k) {
            float v = fabsf(rng_uniform()) + 1e-3f;
            d.wf[(size_t)t * K + k] = v;
            sum += v;
        }
        for (int k = 0; k < K; ++k) {
            d.idx[(size_t)t * K + k] = pick[k];
            d.wf[(size_t)t * K + k] /= sum;
            d.wb[(size_t)t * K + k] = f2bf(d.wf[(size_t)t * K + k]);
        }
    }
    return d;
}

// Runs one experts call into the given workspace and compares the result
// with the CPU references.  Prints one line, returns true on success.
static bool experts_run_check(const ExpertData &d, void *ws, size_t ws_bytes,
                               int max_rows, const char *label) {
    const int T = d.T, E = d.E, K = d.K, H = d.H, I = d.I;
    DevBuf d_x, d_w, d_idx, d_gu, d_dn, d_out;
    d_x.alloc(d.xb.size() * 2);
    d_w.alloc(d.wb.size() * 2);
    d_idx.alloc(d.idx.size() * sizeof(int));
    d_gu.alloc(d.wgub.size() * 2);
    d_dn.alloc(d.wdb.size() * 2);
    d_out.alloc((size_t)T * H * 2);
    CUDA_CHECK(cudaMemcpy(d_x.p, d.xb.data(), d.xb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w.p, d.wb.data(), d.wb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_idx.p, d.idx.data(), d.idx.size() * sizeof(int),
                           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gu.p, d.wgub.data(), d.wgub.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dn.p, d.wdb.data(), d.wdb.size() * 2, cudaMemcpyHostToDevice));
    // poison the output so that a partially written result is detected
    {
        std::vector<uint16_t> poison((size_t)T * H, 0xffff);  // NaN
        CUDA_CHECK(cudaMemcpy(d_out.p, poison.data(), poison.size() * 2,
                               cudaMemcpyHostToDevice));
    }

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    int rc = ty_moe_experts(d_x.p, d_w.p, (const int *)d_idx.p, d_gu.p, d_dn.p,
                            d_out.p, ws, ws_bytes, T, E, K, H, I, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (rc != 0) {
        printf("  [FAIL] %-44s ty_moe_experts returned %d\n", label, rc);
        ++g_fail;
        ++g_checks;
        CUDA_CHECK(cudaStreamDestroy(stream));
        return false;
    }
    std::vector<uint16_t> out((size_t)T * H);
    CUDA_CHECK(cudaMemcpy(out.data(), d_out.p, out.size() * 2, cudaMemcpyDeviceToHost));

    // ---- CPU references
    //   ref_up  : upstream exactly (bf16 inputs, bf16 intermediates, bf16 sum)
    //   ref_in  : bf16 inputs, fp32 math      -> isolates the input rounding
    //   ref_pure: pure fp32                   -> the exact answer
    std::vector<int> rows;
    int nrows = std::min(T, max_rows);
    rows.reserve(nrows);
    for (int i = 0; i < nrows; ++i) rows.push_back(i);  // first nrows tokens

    std::vector<float> ref_up, ref_in, ref_pure;
    ref_experts<true, true>(d.xf, d.wguf, d.wdf, d.wf, d.idx, rows, T, E, K, H, I, ref_up);
    ref_experts<true, false>(d.xf, d.wguf, d.wdf, d.wf, d.idx, rows, T, E, K, H, I, ref_in);
    ref_experts<false, false>(d.xf, d.wguf, d.wdf, d.wf, d.idx, rows, T, E, K, H, I, ref_pure);

    double e_up = 0.0, e_in = 0.0, e_pure = 0.0, scale = 0.0, e_round = 0.0;
    int nnan = 0;
    for (int ri = 0; ri < nrows; ++ri) {
        for (int n = 0; n < H; ++n) {
            float g = bf2f(out[(size_t)rows[ri] * H + n]);
            float ru_ = ref_up[(size_t)ri * H + n];
            float ri_ = ref_in[(size_t)ri * H + n];
            float rp_ = ref_pure[(size_t)ri * H + n];
            if (!std::isfinite(g) || !std::isfinite(ru_) || !std::isfinite(ri_) ||
                !std::isfinite(rp_)) {
                ++nnan;
                continue;
            }
            e_up = std::max(e_up, fabs((double)g - (double)ru_));
            e_in = std::max(e_in, fabs((double)g - (double)ri_));
            e_pure = std::max(e_pure, fabs((double)g - (double)rp_));
            e_round = std::max(e_round, fabs((double)rp_ - (double)ru_));
            scale = std::max(scale, (double)fabs(rp_));
        }
    }
    // Tolerance: the outputs are bf16, so the smallest possible difference
    // between two implementations is one bf16 ulp (2^-8 relative).  The GPU
    // accumulates the expert sum in fp32 where upstream accumulates in bf16
    // and the GEMM summation order differs, so a couple of ulps are expected.
    // 8 ulps still catches any real algorithmic error (which would be orders
    // of magnitude larger).
    double ulp = scale * 0.00390625;         // 2^-8
    double tol = std::max(8.0 * ulp, 1e-6);
    ++g_checks;
    bool ok = (e_up <= tol) && (e_in <= tol) && std::isfinite(e_up) && nnan == 0;
    if (!ok) ++g_fail;
    printf("  [%s] %-44s vs_upstream=%.3g (%.2f ulp)  vs_bf16in_fp32=%.3g (%.2f ulp)"
           "  vs_pure_fp32=%.3g  |pure-upstream|=%.3g (%.2f ulp)  scale=%.3g rows=%d nan=%d\n",
           ok ? "PASS" : "FAIL", label, e_up, e_up / std::max(ulp, 1e-30), e_in,
           e_in / std::max(ulp, 1e-30), e_pure, e_round, e_round / std::max(ulp, 1e-30),
           scale, nrows, nnan);
    if (!ok) {
        // locate the worst element
        int wi = 0, wn = 0;
        double wv = 0;
        for (int ri = 0; ri < nrows; ++ri)
            for (int n = 0; n < H; ++n) {
                double dd = fabs((double)bf2f(out[(size_t)rows[ri] * H + n]) -
                                 (double)ref_up[(size_t)ri * H + n]);
                if (dd > wv) { wv = dd; wi = ri; wn = n; }
            }
        printf("      worst: token %d dim %d gpu=%.6g upstream=%.6g bf16in_fp32=%.6g pure_fp32=%.6g\n",
               rows[wi], wn, bf2f(out[(size_t)rows[wi] * H + wn]),
               ref_up[(size_t)wi * H + wn], ref_in[(size_t)wi * H + wn],
               ref_pure[(size_t)wi * H + wn]);
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    return ok;
}

static void test_experts(const ExpertCase &c, uint64_t seed) {
    char name[200];
    snprintf(name, sizeof(name), "experts T=%d E=%d K=%d H=%d I=%d%s", c.T, c.E, c.K,
             c.H, c.I, c.duplicate ? " dup" : "");
    ExpertData d = make_expert_data(c.T, c.E, c.K, c.H, c.I, seed, c.duplicate, c.hot);
    DevBuf ws;
    size_t ws_bytes = ty_moe_workspace_bytes(c.T, c.E, c.K, c.H, c.I);
    ws.alloc(ws_bytes);
    experts_run_check(d, ws.p, ws_bytes, c.max_rows, name);
}

// ------------------------------------------------- workspace reuse regression
//
// The engine allocates one workspace and reuses it for every layer and every
// step, with a different T for prefill and decode and therefore a different
// internal layout.  The kernel must not depend on the workspace being zeroed:
// the workspace is deliberately filled with garbage here, and a T=48 call is
// followed by a T=1 and a T=7 call into the *same* buffer.
static void test_workspace_reuse(void) {
    const int E = 8, K = 2, H = 256, I = 64;
    size_t ws_bytes = ty_moe_workspace_bytes(48, E, K, H, I);
    DevBuf ws;
    ws.alloc(ws_bytes);
    // garbage: 0xFF bytes -> NaN floats, huge tile counts / offsets
    {
        std::vector<uint8_t> junk(ws_bytes, 0xff);
        CUDA_CHECK(cudaMemcpy(ws.p, junk.data(), ws_bytes, cudaMemcpyHostToDevice));
    }
    struct { int T; uint64_t seed; } steps[3] = {{48, 900}, {1, 901}, {7, 902}};
    for (auto &st : steps) {
        char label[120];
        snprintf(label, sizeof(label), "workspace reuse T=%d (after T=%d)", st.T,
                 steps[0].T);
        ExpertData d = make_expert_data(st.T, E, K, H, I, st.seed, false, false);
        experts_run_check(d, ws.p, ws_bytes, 8, label);
    }
}

// ================================================== zero-copy weights test

// The loader may keep the expert weights in mapped host memory; the kernels
// only need a valid device pointer.  Check that the result is identical to
// the device-memory case (the bandwidth is PCIe-bound, so this is a
// correctness test only).
static void test_mapped_host_weights(void) {
    const int T = 2, E = 8, K = 2, H = 256, I = 64;
    rng_seed(777);
    std::vector<float> xf((size_t)T * H), wguf((size_t)E * 2 * I * H),
        wdf((size_t)E * H * I), wf((size_t)T * K);
    for (auto &v : xf) v = rng_normal();
    for (auto &v : wguf) v = rng_normal() * 0.02f;
    for (auto &v : wdf) v = rng_normal() * 0.02f;
    for (auto &v : wf) v = 0.5f;
    std::vector<uint16_t> xb(xf.size()), wgub(wguf.size()), wdb(wdf.size()),
        wb(wf.size());
    for (size_t i = 0; i < xf.size(); ++i) xb[i] = f2bf(xf[i]);
    for (size_t i = 0; i < wguf.size(); ++i) wgub[i] = f2bf(wguf[i]);
    for (size_t i = 0; i < wdf.size(); ++i) wdb[i] = f2bf(wdf[i]);
    for (size_t i = 0; i < wf.size(); ++i) wb[i] = f2bf(wf[i]);
    std::vector<int> idx((size_t)T * K);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) idx[(size_t)t * K + k] = (t * K + k) % E;

    // device memory run
    DevBuf d_x, d_w, d_idx, d_gu, d_dn, d_out, d_ws;
    size_t ws_bytes = ty_moe_workspace_bytes(T, E, K, H, I);
    bool ok_mem = d_x.alloc(xb.size() * 2) && d_w.alloc(wb.size() * 2) &&
                  d_idx.alloc(idx.size() * sizeof(int)) &&
                  d_gu.alloc(wgub.size() * 2) && d_dn.alloc(wdb.size() * 2) &&
                  d_out.alloc((size_t)T * H * 2) && d_ws.alloc(ws_bytes);
    if (!ok_mem) {
        printf("  T=%-5d E=%-4d K=%-2d H=%-5d I=%-4d : skipped (out of GPU memory)\n",
               T, E, K, H, I);
        return;
    }
    CUDA_CHECK(cudaMemcpy(d_x.p, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w.p, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_idx.p, idx.data(), idx.size() * sizeof(int),
                           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gu.p, wgub.data(), wgub.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dn.p, wdb.data(), wdb.size() * 2, cudaMemcpyHostToDevice));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    int rc = ty_moe_experts(d_x.p, d_w.p, (const int *)d_idx.p, d_gu.p, d_dn.p,
                            d_out.p, d_ws.p, ws_bytes, T, E, K, H, I, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<uint16_t> out_dev((size_t)T * H);
    CUDA_CHECK(cudaMemcpy(out_dev.data(), d_out.p, out_dev.size() * 2,
                           cudaMemcpyDeviceToHost));

    // mapped host memory run
    void *hgu = nullptr, *hdn = nullptr;
    CUDA_CHECK(cudaHostAlloc(&hgu, wgub.size() * 2, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc(&hdn, wdb.size() * 2, cudaHostAllocMapped));
    memcpy(hgu, wgub.data(), wgub.size() * 2);
    memcpy(hdn, wdb.data(), wdb.size() * 2);
    DevBuf d_out2;
    d_out2.alloc((size_t)T * H * 2);
    rc = ty_moe_experts(d_x.p, d_w.p, (const int *)d_idx.p, hgu, hdn, d_out2.p,
                        d_ws.p, ws_bytes, T, E, K, H, I, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<uint16_t> out_host((size_t)T * H);
    CUDA_CHECK(cudaMemcpy(out_host.data(), d_out2.p, out_host.size() * 2,
                           cudaMemcpyDeviceToHost));

    size_t ndiff = 0;
    double maxd = 0.0;
    for (size_t i = 0; i < out_dev.size(); ++i) {
        if (out_dev[i] != out_host[i]) ++ndiff;
        maxd = std::max(maxd, (double)fabsf(bf2f(out_dev[i]) - bf2f(out_host[i])));
    }
    ++g_checks;
    bool ok = (rc == 0) && ndiff == 0;
    if (!ok) ++g_fail;
    printf("  [%s] %-44s differing elements=%zu  max_diff=%.3g\n",
           ok ? "PASS" : "FAIL", "experts with mapped host weights", ndiff, maxd);
    CUDA_CHECK(cudaFreeHost(hgu));
    CUDA_CHECK(cudaFreeHost(hdn));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

static void time_sort(int T, int E, int K, int iters) {
    rng_seed(0x50A7ull + T);
    std::vector<int> idx((size_t)T * K);
    std::vector<uint16_t> wb((size_t)T * K, f2bf(0.1f));
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)(i % E);
    DevBuf d_w, d_idx, d_ws;
    d_w.alloc(wb.size() * 2);
    d_idx.alloc(idx.size() * sizeof(int));
    size_t ws_bytes = ty_moe_workspace_bytes(T, E, K, 2048, 512);
    d_ws.alloc(ws_bytes);
    CUDA_CHECK(cudaMemcpy(d_w.p, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_idx.p, idx.data(), idx.size() * sizeof(int),
                           cudaMemcpyHostToDevice));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    for (int i = 0; i < 3; ++i)
        ty_moe_sort_pairs(d_idx.p, d_w.p, d_ws.p, ws_bytes, T, E, K, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i)
        ty_moe_sort_pairs(d_idx.p, d_w.p, d_ws.p, ws_bytes, T, E, K, stream);
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    ms /= (float)iters;
    printf("  sort   T=%-5d E=%-4d K=%-2d : %8.4f ms  (%.1f ns/token)\n", T, E, K,
           ms, ms * 1e6 / (double)T);
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

// ------------------------------------------------------------ route timing

static void time_route(int T, int E, int K, int iters) {
    rng_seed(0x5EEDull + T);
    std::vector<float> lg((size_t)T * E);
    std::vector<uint16_t> lb(lg.size());
    for (size_t i = 0; i < lg.size(); ++i) {
        lg[i] = rng_normal() * 2.0f;
        lb[i] = f2bf(lg[i]);
    }
    DevBuf d_lg, d_w, d_wb, d_idx;
    d_lg.alloc(lb.size() * 2);
    d_w.alloc((size_t)T * K * sizeof(float));
    d_wb.alloc((size_t)T * K * 2);
    d_idx.alloc((size_t)T * K * sizeof(int));
    CUDA_CHECK(cudaMemcpy(d_lg.p, lb.data(), lb.size() * 2, cudaMemcpyHostToDevice));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    for (int i = 0; i < 3; ++i)
        ty_moe_route(d_lg.p, (float *)d_w.p, d_wb.p, (int *)d_idx.p, T, E, K, 1,
                     stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i)
        ty_moe_route(d_lg.p, (float *)d_w.p, d_wb.p, (int *)d_idx.p, T, E, K, 1,
                     stream);
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    ms /= (float)iters;
    printf("  route  T=%-5d E=%-4d K=%-2d : %8.4f ms  (%.1f ns/token)\n", T, E, K,
           ms, ms * 1e6 / (double)T);
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

// ================================================================ timings

__global__ void k_bw_copy(const uint4 *__restrict__ src, uint4 *__restrict__ dst,
                          size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// read-only bandwidth (the MoE expert GEMMs are almost pure reads)
__global__ void k_bw_read(const uint4 *__restrict__ src, size_t n,
                          uint4 *__restrict__ sink) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (size_t j = i; j < n; j += (size_t)gridDim.x * blockDim.x) {
        uint4 v = src[j];
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if (acc.x == 0xdeadbeefu) *sink = acc;   // never true, keeps the loads alive
}

static void measure_bandwidth(double *out_gbs, double *out_read_gbs) {
    size_t bytes = 128ull << 20;
    size_t n = bytes / 16;
    uint4 *a = nullptr, *b = nullptr;
    if (cudaMalloc(&a, bytes) != cudaSuccess || cudaMalloc(&b, bytes) != cudaSuccess) {
        printf("  device bandwidth probe skipped (out of memory)\n");
        cudaGetLastError();
        if (out_gbs) *out_gbs = 0.0;
        if (out_read_gbs) *out_read_gbs = 0.0;
        return;
    }
    CUDA_CHECK(cudaMemset(a, 1, bytes));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < 3; ++i)
        k_bw_copy<<<(unsigned)(n / 256), 256>>>((const uint4 *)a, (uint4 *)b, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(e0));
    for (int i = 0; i < 20; ++i)
        k_bw_copy<<<(unsigned)(n / 256), 256>>>((const uint4 *)a, (uint4 *)b, n);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    double gbs = 2.0 * bytes * 20.0 / (ms * 1e-3) / 1e9;
    printf("  device copy bandwidth (512MB, r+w): %.1f GB/s\n", gbs);
    if (out_gbs) *out_gbs = gbs;

    // read-only
    unsigned blocks = 48 * 8;
    for (int i = 0; i < 3; ++i)
        k_bw_read<<<blocks, 256>>>((const uint4 *)a, n, (uint4 *)b);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(e0));
    for (int i = 0; i < 20; ++i)
        k_bw_read<<<blocks, 256>>>((const uint4 *)a, n, (uint4 *)b);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    double rgbs = (double)bytes * 20.0 / (ms * 1e-3) / 1e9;
    printf("  device read bandwidth (512MB, r only): %.1f GB/s\n", rgbs);
    if (out_read_gbs) *out_read_gbs = rgbs;
    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(b));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
}

struct TimingCase {
    int T, E, K, H, I;
};

static void time_experts(const TimingCase &c, int iters, double copy_gbs, double read_gbs) {
    const int T = c.T, E = c.E, K = c.K, H = c.H, I = c.I;
    rng_seed(0xC0FFEEull + T);
    std::vector<uint16_t> xb((size_t)T * H), wgub((size_t)E * 2 * I * H),
        wdb((size_t)E * H * I);
    for (size_t i = 0; i < xb.size(); ++i) xb[i] = f2bf(rng_normal());
    for (size_t i = 0; i < wgub.size(); ++i) wgub[i] = f2bf(rng_normal() * 0.02f);
    for (size_t i = 0; i < wdb.size(); ++i) wdb[i] = f2bf(rng_normal() * 0.02f);
    std::vector<int> idx((size_t)T * K);
    std::vector<uint16_t> wb((size_t)T * K);
    for (int t = 0; t < T; ++t) {
        std::vector<int> perm(E);
        for (int e = 0; e < E; ++e) perm[e] = e;
        for (int e = E - 1; e > 0; --e)
            std::swap(perm[e], perm[(int)(splitmix64_next() % (e + 1))]);
        for (int k = 0; k < K; ++k) {
            idx[(size_t)t * K + k] = perm[k % E];
            wb[(size_t)t * K + k] = f2bf(0.1f);
        }
    }

    DevBuf d_x, d_w, d_idx, d_gu, d_dn, d_out, d_ws;
    size_t ws_bytes = ty_moe_workspace_bytes(T, E, K, H, I);
    bool ok_mem = d_x.alloc(xb.size() * 2) && d_w.alloc(wb.size() * 2) &&
                  d_idx.alloc(idx.size() * sizeof(int)) &&
                  d_gu.alloc(wgub.size() * 2) && d_dn.alloc(wdb.size() * 2) &&
                  d_out.alloc((size_t)T * H * 2) && d_ws.alloc(ws_bytes);
    if (!ok_mem) {
        printf("  T=%-5d E=%-4d K=%-2d H=%-5d I=%-4d : skipped (out of GPU memory)\n",
               T, E, K, H, I);
        return;
    }
    CUDA_CHECK(cudaMemcpy(d_x.p, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w.p, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_idx.p, idx.data(), idx.size() * sizeof(int),
                           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gu.p, wgub.data(), wgub.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dn.p, wdb.data(), wdb.size() * 2, cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    // warmup
    for (int i = 0; i < 2; ++i)
        ty_moe_experts(d_x.p, d_w.p, (const int *)d_idx.p, d_gu.p, d_dn.p, d_out.p,
                       d_ws.p, ws_bytes, T, E, K, H, I, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i)
        ty_moe_experts(d_x.p, d_w.p, (const int *)d_idx.p, d_gu.p, d_dn.p, d_out.p,
                       d_ws.p, ws_bytes, T, E, K, H, I, stream);
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    ms /= (float)iters;

    // weight bytes actually touched: distinct experts * (2I*H + H*I) * 2
    std::vector<char> seen(E, 0);
    int ndist = 0;
    for (size_t p = 0; p < idx.size(); ++p)
        if (!seen[idx[p]]) { seen[idx[p]] = 1; ++ndist; }
    double wbytes = (double)ndist * (2.0 * I * H + (double)H * I) * 2.0;
    double flops = 2.0 * (double)T * K * (2.0 * I * H + (double)H * I);
    double gbs = wbytes / (ms * 1e-3) / 1e9;
    printf("  T=%-5d E=%-4d K=%-2d H=%-5d I=%-4d : %8.3f ms | weights %7.2f MB "
           "-> %6.1f GB/s (%3.0f%% of read bw %5.1f, %3.0f%% of copy bw %5.1f) | "
           "%6.2f TFLOP/s | experts %d/%d | ws %.2f MB\n",
           T, E, K, H, I, ms, wbytes / 1e6, gbs, 100.0 * gbs / read_gbs, read_gbs,
           100.0 * gbs / copy_gbs, copy_gbs,
           flops / (ms * 1e-3) / 1e12, ndist, E, ws_bytes / 1e6);
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

// ===================================================================== main

int main(int argc, char **argv) {
    bool quick = false, do_corr = true, do_time = true, only_t1 = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "quick")) quick = true;
        else if (!strcmp(argv[i], "corr")) do_time = false;
        else if (!strcmp(argv[i], "time")) do_corr = false;
        else if (!strcmp(argv[i], "time1")) { do_corr = false; only_t1 = true; }
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("device: %s  cc %d.%d  SMs %d  L2 %.0f MB\n", prop.name, prop.major,
           prop.minor, prop.multiProcessorCount, prop.l2CacheSize / 1048576.0);

    if (do_corr) {
    printf("\n== router ==\n");
    test_route(1, 8, 2, true, 0, 1);
    test_route(1, 8, 2, false, 0, 2);
    test_route(7, 64, 8, true, 0, 3);
    test_route(7, 64, 8, false, 0, 4);
    test_route(32, 256, 8, true, 0, 5);
    test_route(32, 256, 8, false, 0, 6);
    test_route(128, 256, 8, true, 0, 7);
    // ties: every logit equal -> the smallest expert ids must win
    test_route(16, 64, 8, true, 1, 8);
    test_route(16, 64, 8, false, 1, 9);
    // extreme magnitudes
    test_route(16, 256, 8, true, 2, 10);
    test_route(16, 256, 8, false, 2, 11);
    test_route(16, 256, 8, true, 3, 12);

    printf("\n== experts ==\n");
    // small shapes, full CPU reference
    test_experts({1, 8, 2, 256, 64, false, false, 1}, 100);
    test_experts({2, 8, 2, 256, 64, false, false, 2}, 101);
    test_experts({7, 8, 2, 256, 64, false, false, 7}, 102);
    test_experts({32, 64, 8, 256, 64, false, false, 32}, 103);
    test_experts({128, 64, 8, 256, 64, false, false, 128}, 104);
    test_experts({2048, 64, 8, 256, 64, false, false, 8}, 105);
    // duplicate expert selections
    test_experts({8, 4, 4, 256, 64, true, false, 8}, 106);
    test_experts({32, 8, 8, 256, 64, true, false, 32}, 107);
    // one expert receives more pairs than the M-tile -> several M-tiles
    test_experts({128, 8, 2, 256, 64, false, true, 8}, 114);
    test_experts({256, 4, 4, 256, 64, false, true, 8}, 115);
    // real shape (subset of rows verified against the CPU)
    test_experts({1, 256, 8, 2048, 512, false, false, 1}, 108);
    test_experts({2, 256, 8, 2048, 512, false, false, 2}, 109);
    test_experts({7, 256, 8, 2048, 512, false, false, 7}, 110);
    test_experts({32, 256, 8, 2048, 512, false, false, 4}, 111);
    test_experts({128, 256, 8, 2048, 512, false, false, 2}, 112);
    if (!quick) test_experts({2048, 256, 8, 2048, 512, false, false, 2}, 113);
    test_mapped_host_weights();
    test_workspace_reuse();
    }

    if (do_time) {
    printf("\n== timings ==\n");
    double copy_gbs = 0.0, read_gbs = 0.0;
    measure_bandwidth(&copy_gbs, &read_gbs);
    time_sort(1, 256, 8, 200);
    time_sort(2048, 256, 8, 50);
    time_route(1, 256, 8, 200);
    time_route(32, 256, 8, 200);
    time_route(2048, 256, 8, 50);
    time_experts({1, 256, 8, 2048, 512}, 50, copy_gbs, read_gbs);
    if (!only_t1) {
    time_experts({2, 256, 8, 2048, 512}, 50, copy_gbs, read_gbs);
    time_experts({32, 256, 8, 2048, 512}, 30, copy_gbs, read_gbs);
    time_experts({128, 256, 8, 2048, 512}, 20, copy_gbs, read_gbs);
    time_experts({2048, 256, 8, 2048, 512}, 5, copy_gbs, read_gbs);
    }
    }
    printf("\n%d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
