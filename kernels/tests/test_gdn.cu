// tenyak GDN kernel tests: CUDA kernels vs a CPU fp32 reference transcribed
// from refdata/upstream/modeling_qwen4_moe.py (Qwen4MoeTextGatedDeltaNet).
//
//   * ty_gdn_chunk     vs torch_chunk_gated_delta_rule
//   * ty_gdn_recurrent vs torch_recurrent_gated_delta_rule
//   * ty_gdn_norm_gated vs Qwen4MoeTextRMSNormGated
//
// Exits non-zero if any check fails.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <limits>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

extern "C" int ty_gdn_chunk(const void *q_raw, const void *k_raw, const void *v_raw,
                             const void *a, const void *b, const float *A_log,
                             const float *dt_bias, const int *slot, float *state, void *out,
                             void *workspace, size_t workspace_bytes, int T, int Hk, int Hv,
                             int Dk, int Dv, int chunk_size, void *stream);
extern "C" int ty_gdn_recurrent(const void *q_raw, const void *k_raw, const void *v_raw,
                                 const void *a, const void *b, const float *A_log,
                                 const float *dt_bias, const int *slot, float *state, void *out,
                                 void *workspace, size_t workspace_bytes, int T, int Hk, int Hv,
                                 int Dk, int Dv, void *stream);
extern "C" int ty_gdn_norm_gated(const void *x, const void *w, const void *gate, void *out,
                                 int rows, int dim, float eps, void *stream);
extern "C" size_t ty_gdn_chunk_workspace_bytes(int T);

#define CUDA_CHECK(x)                                                          \
    do {                                                                       \
        cudaError_t e = (x);                                                   \
        if (e != cudaSuccess) {                                                \
            printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, \
                   __LINE__);                                                  \
            std::exit(2);                                                      \
        }                                                                      \
    } while (0)

static int g_failures = 0;
static int g_checks = 0;

// ---------------------------------------------------------------- host bf16
static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    if (((x >> 23) & 0xff) == 0xff && (x & 0x7fffff)) return (uint16_t)((x >> 16) | 0x40); // nan
    uint32_t lsb = (x >> 16) & 1u;
    uint32_t rounded = x + 0x7fffu + lsb;
    return (uint16_t)(rounded >> 16);
}
static inline float bf16_to_f32(uint16_t h) {
    uint32_t x = ((uint32_t)h) << 16;
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

// ------------------------------------------------------------------- random
static inline uint64_t splitmix64(uint64_t &s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline float randn(uint64_t &s) {
    float u1 = (float)(splitmix64(s) >> 11) * 0x1.0p-53f;
    float u2 = (float)(splitmix64(s) >> 11) * 0x1.0p-53f;
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.f * logf(u1)) * cosf(6.28318530718f * u2);
}
static inline float randu(uint64_t &s, float lo, float hi) {
    float u = (float)(splitmix64(s) >> 11) * 0x1.0p-53f;
    return lo + (hi - lo) * u;
}

// --------------------------------------------------------- CPU reference impl
// l2norm(x) = x * rsqrt(sum(x^2) + eps)   (upstream `l2norm`)
static void l2norm_ref(const float *x, float *out, int D, float eps) {
    double s = 0.0;
    for (int d = 0; d < D; ++d) s += (double)x[d] * (double)x[d];
    float inv = 1.0f / sqrtf((float)s + eps);
    for (int d = 0; d < D; ++d) out[d] = x[d] * inv;
}


// torch_recurrent_gated_delta_rule (single sequence, no batch dim)
//   q,k : [T][Hk*Dk]  v : [T][Hv*Dv]  g,beta : [T][Hv]
//   state : [Hv][Dk][Dv] in/out, out : [T][Hv*Dv]
static void recurrent_ref(const float *q, const float *k, const float *v, const float *g,
                           const float *beta, int T, int Hk, int Hv, int Dk, int Dv,
                           float *state, float *out) {
    const int Hpk = Hv / Hk;
    std::vector<float> qn((size_t)T * Hk * Dk), kn((size_t)T * Hk * Dk);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < Hk; ++h) {
            l2norm_ref(q + ((size_t)t * Hk + h) * Dk, &qn[((size_t)t * Hk + h) * Dk], Dk, 1e-6f);
            l2norm_ref(k + ((size_t)t * Hk + h) * Dk, &kn[((size_t)t * Hk + h) * Dk], Dk, 1e-6f);
        }
    const float scale = 1.0f / sqrtf((float)Dk);
    for (int hv = 0; hv < Hv; ++hv) {
        const int hk = hv / Hpk;
        float *S = state + (size_t)hv * Dk * Dv;
        for (int t = 0; t < T; ++t) {
            const float decay_t = expf(g[(size_t)t * Hv + hv]);
            for (size_t i = 0; i < (size_t)Dk * Dv; ++i) S[i] *= decay_t;
            for (int dv = 0; dv < Dv; ++dv) {
                double mem = 0.0;
                for (int dk = 0; dk < Dk; ++dk)
                    mem += (double)kn[((size_t)t * Hk + hk) * Dk + dk] *
                           (double)S[(size_t)dk * Dv + dv];
                const float delta =
                    (v[((size_t)t * Hv + hv) * Dv + dv] - (float)mem) * beta[(size_t)t * Hv + hv];
                for (int dk = 0; dk < Dk; ++dk)
                    S[(size_t)dk * Dv + dv] += kn[((size_t)t * Hk + hk) * Dk + dk] * delta;
            }
            for (int dv = 0; dv < Dv; ++dv) {
                double o = 0.0;
                for (int dk = 0; dk < Dk; ++dk)
                    o += (double)qn[((size_t)t * Hk + hk) * Dk + dk] * scale *
                         (double)S[(size_t)dk * Dv + dv];
                out[((size_t)t * Hv + hv) * Dv + dv] = (float)o;
            }
        }
    }
}

// torch_chunk_gated_delta_rule (single sequence, chunked)
static void chunk_ref(const float *q, const float *k, const float *v, const float *g,
                       const float *beta, int T, int Hk, int Hv, int Dk, int Dv, int C,
                       float *state, float *out) {
    const int Hpk = Hv / Hk;
    std::vector<float> qn((size_t)T * Hk * Dk), kn((size_t)T * Hk * Dk);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < Hk; ++h) {
            l2norm_ref(q + ((size_t)t * Hk + h) * Dk, &qn[((size_t)t * Hk + h) * Dk], Dk, 1e-6f);
            l2norm_ref(k + ((size_t)t * Hk + h) * Dk, &kn[((size_t)t * Hk + h) * Dk], Dk, 1e-6f);
        }
    const float scale = 1.0f / sqrtf((float)Dk);
    const int pad = (C - T % C) % C;
    const int Tp = T + pad;
    const int nchunks = Tp / C;

    std::vector<float> qm((size_t)C * Dk), km((size_t)C * Dk), vm((size_t)C * Dv);
    std::vector<float> bb(C), dd(C), cum(C);
    std::vector<float> pd((size_t)C * C), ut((size_t)C * C), intra((size_t)C * C);
    std::vector<float> vbeta((size_t)C * Dv), kbeta((size_t)C * Dk), dkb((size_t)C * Dk);
    std::vector<float> newv((size_t)C * Dv), kcum((size_t)C * Dk), vnew((size_t)C * Dv);

    for (int hv = 0; hv < Hv; ++hv) {
        const int hk = hv / Hpk;
        float *S = state + (size_t)hv * Dk * Dv;
        for (int c = 0; c < nchunks; ++c) {
            const int t0 = c * C;
            for (int t = 0; t < C; ++t) {
                const int gt = t0 + t;
                const bool ok = gt < T;
                for (int d = 0; d < Dk; ++d) {
                    qm[(size_t)t * Dk + d] =
                        ok ? qn[((size_t)gt * Hk + hk) * Dk + d] * scale : 0.f;
                    km[(size_t)t * Dk + d] = ok ? kn[((size_t)gt * Hk + hk) * Dk + d] : 0.f;
                }
                for (int d = 0; d < Dv; ++d)
                    vm[(size_t)t * Dv + d] =
                        ok ? v[((size_t)gt * Hv + hv) * Dv + d] : 0.f;
                bb[t] = ok ? beta[(size_t)gt * Hv + hv] : 0.f;
                dd[t] = ok ? g[(size_t)gt * Hv + hv] : 0.f;
                for (int d = 0; d < Dk; ++d) {
                    kbeta[(size_t)t * Dk + d] = km[(size_t)t * Dk + d] * bb[t];
                    vbeta[(size_t)t * Dv + d] = vm[(size_t)t * Dv + d] * bb[t];
                }
            }
            // cumulative decay inside the chunk
            float acc = 0.f;
            for (int t = 0; t < C; ++t) {
                acc += dd[t];
                cum[t] = acc;
            }
            const float chunk_decay = expf(cum[C - 1]);
            // pairwise decay, UT system, intra-chunk attention
            for (int t = 0; t < C; ++t) {
                for (int s = 0; s < C; ++s) {
                    float p = 0.f;
                    if (s <= t) p = expf(cum[t] - cum[s]);
                    pd[(size_t)t * C + s] = p;
                    double ku = 0.0, qi = 0.0;
                    for (int d = 0; d < Dk; ++d) {
                        ku += (double)kbeta[(size_t)t * Dk + d] * (double)km[(size_t)s * Dk + d];
                        qi += (double)qm[(size_t)t * Dk + d] * (double)km[(size_t)s * Dk + d];
                    }
                    ut[(size_t)t * C + s] = (float)ku * p;
                    intra[(size_t)t * C + s] = (float)qi * p;
                }
                for (int d = 0; d < Dk; ++d)
                    dkb[(size_t)t * Dk + d] = kbeta[(size_t)t * Dk + d] * expf(cum[t]);
            }
            // forward substitution with the unit lower triangular system
            //   (I + strict_lower(ut)) X = B
            for (int t = 0; t < C; ++t) {
                for (int d = 0; d < Dv; ++d) {
                    double acc2 = vbeta[(size_t)t * Dv + d];
                    for (int j = 0; j < t; ++j)
                        acc2 -= (double)ut[(size_t)t * C + j] * (double)newv[(size_t)j * Dv + d];
                    newv[(size_t)t * Dv + d] = (float)acc2;
                }
                for (int d = 0; d < Dk; ++d) {
                    double acc2 = dkb[(size_t)t * Dk + d];
                    for (int j = 0; j < t; ++j)
                        acc2 -= (double)ut[(size_t)t * C + j] * (double)kcum[(size_t)j * Dk + d];
                    kcum[(size_t)t * Dk + d] = (float)acc2;
                }
            }
            // v_new = new_values - k_cumdecay @ state ; out = q_decayed @ state + intra @ v_new
            for (int t = 0; t < C; ++t) {
                for (int d = 0; d < Dv; ++d) {
                    double acc2 = newv[(size_t)t * Dv + d];
                    for (int dk = 0; dk < Dk; ++dk)
                        acc2 -= (double)kcum[(size_t)t * Dk + dk] * (double)S[(size_t)dk * Dv + d];
                    vnew[(size_t)t * Dv + d] = (float)acc2;
                }
                const int gt = t0 + t;
                if (gt < T) {
                    for (int d = 0; d < Dv; ++d) {
                        double o = 0.0;
                        for (int dk = 0; dk < Dk; ++dk)
                            o += (double)qm[(size_t)t * Dk + dk] * expf(cum[t]) *
                                 (double)S[(size_t)dk * Dv + d];
                        for (int s = 0; s <= t; ++s)
                            o += (double)intra[(size_t)t * C + s] * (double)vnew[(size_t)s * Dv + d];
                        out[((size_t)gt * Hv + hv) * Dv + d] = (float)o;
                    }
                }
            }
            // state = state * chunk_decay + k_decayed^T @ v_new
            std::vector<float> upd((size_t)Dk * Dv, 0.f);
            for (int t = 0; t < C; ++t) {
                const float w = expf(cum[C - 1] - cum[t]);
                for (int dk = 0; dk < Dk; ++dk) {
                    const float kd = km[(size_t)t * Dk + dk] * w;
                    for (int d = 0; d < Dv; ++d)
                        upd[(size_t)dk * Dv + d] += kd * vnew[(size_t)t * Dv + d];
                }
            }
            for (size_t i = 0; i < (size_t)Dk * Dv; ++i)
                S[i] = S[i] * chunk_decay + upd[i];
        }
    }
}

// Qwen4MoeTextRMSNormGated:  out = x * rsqrt(mean(x^2)+eps) * w * silu(gate)
static void norm_gated_ref(const float *x, const float *w, const float *gate, float *out,
                           int rows, int dim, float eps) {
    for (int r = 0; r < rows; ++r) {
        double s = 0.0;
        for (int i = 0; i < dim; ++i) s += (double)x[(size_t)r * dim + i] * (double)x[(size_t)r * dim + i];
        const float inv = 1.0f / sqrtf((float)(s / dim) + eps);
        for (int i = 0; i < dim; ++i) {
            const float gv = gate[(size_t)r * dim + i];
            const float gsilu = gv / (1.f + expf(-gv));
            out[(size_t)r * dim + i] = x[(size_t)r * dim + i] * inv * w[i] * gsilu;
        }
    }
}

// ------------------------------------------------------------------ helpers
struct DevBuf {
    void *p = nullptr;
    size_t bytes = 0;
    void alloc(size_t n) {
        bytes = n;
        CUDA_CHECK(cudaMalloc(&p, n ? n : 1));
    }
    void free_() { if (p) cudaFree(p); p = nullptr; }
    ~DevBuf() { free_(); }
};

static double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    double m = 0.0;
    const size_t n = a.size() < b.size() ? a.size() : b.size();
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i])) return std::numeric_limits<double>::infinity();
        const double d = std::fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}
static double max_abs(const std::vector<float> &a) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i])) return std::numeric_limits<double>::infinity();
        const double d = std::fabs((double)a[i]);
        if (d > m) m = d;
    }
    return m;
}

static bool report(const char *name, double err, double tol, double mag) {
    ++g_checks;
    const bool ok = (err == err) && (err <= tol);
    if (!ok) ++g_failures;
    printf("  %-58s max|err| = %10.3e  (tol %8.1e, |ref|max %6.2f)  %s\n", name, err, tol, mag,
           ok ? "OK" : "**FAIL**");
    return ok;
}

// --------------------------------------------------------- test data bundle
struct Seq {
    int T = 0, Hk = 0, Hv = 0, Dk = 0, Dv = 0;
    std::vector<float> q, k, v, a, b;     // fp32 "true" values
    std::vector<uint16_t> qb, kb, vb, ab, bb; // bf16 (device) values
    std::vector<float> A_log, dt_bias;
};

static void make_seq(Seq &s, int T, int Hk, int Hv, int Dk, int Dv, uint64_t seed) {
    s.T = T; s.Hk = Hk; s.Hv = Hv; s.Dk = Dk; s.Dv = Dv;
    uint64_t st = seed;
    s.q.resize((size_t)T * Hk * Dk);
    s.k.resize((size_t)T * Hk * Dk);
    s.v.resize((size_t)T * Hv * Dv);
    s.a.resize((size_t)T * Hv);
    s.b.resize((size_t)T * Hv);
    s.qb.resize(s.q.size()); s.kb.resize(s.k.size()); s.vb.resize(s.v.size());
    s.ab.resize(s.a.size()); s.bb.resize(s.b.size());
    for (size_t i = 0; i < s.q.size(); ++i) { s.q[i] = randn(st); s.qb[i] = f32_to_bf16_rne(s.q[i]); }
    for (size_t i = 0; i < s.k.size(); ++i) { s.k[i] = randn(st); s.kb[i] = f32_to_bf16_rne(s.k[i]); }
    for (size_t i = 0; i < s.v.size(); ++i) { s.v[i] = randn(st); s.vb[i] = f32_to_bf16_rne(s.v[i]); }
    for (size_t i = 0; i < s.a.size(); ++i) { s.a[i] = randn(st); s.ab[i] = f32_to_bf16_rne(s.a[i]); }
    for (size_t i = 0; i < s.b.size(); ++i) { s.b[i] = randn(st); s.bb[i] = f32_to_bf16_rne(s.b[i]); }
    s.A_log.resize(Hv);
    s.dt_bias.resize(Hv);
    for (int h = 0; h < Hv; ++h) {
        const float A = randu(st, 0.01f, 16.f);   // upstream init: A ~ U(0.01, 16)
        s.A_log[h] = logf(A);
        s.dt_bias[h] = 1.0f + randu(st, -0.2f, 0.2f);  // upstream init: dt_bias = 1
    }
}

// bf16-rounded fp32 view of the inputs (what the kernel actually sees)
static void to_f32(const std::vector<uint16_t> &src, std::vector<float> &dst) {
    dst.resize(src.size());
    for (size_t i = 0; i < src.size(); ++i) dst[i] = bf16_to_f32(src[i]);
}

// g = -exp(A_log) * softplus(a + dt_bias),  beta = sigmoid(b)   (upstream forward)
static void make_g_beta(const float *a, const float *b, int T, int Hv,
                         const std::vector<float> &A_log, const std::vector<float> &dt_bias,
                         std::vector<float> &g, std::vector<float> &beta) {
    g.resize((size_t)T * Hv);
    beta.resize((size_t)T * Hv);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < Hv; ++h) {
            const float av = a[(size_t)t * Hv + h];
            const float bv = b[(size_t)t * Hv + h];
            const float sp = av + dt_bias[h];
            g[(size_t)t * Hv + h] = -expf(A_log[h]) * (sp > 20.f ? sp : log1pf(expf(sp)));
            beta[(size_t)t * Hv + h] = 1.f / (1.f + expf(-bv));
        }
}

// ------------------------------------------------------------------- tests
static void test_chunk_vs_cpu(int T, int Hk, int Hv, int Dk, int Dv, int C, uint64_t seed,
                              bool compare_fp32_inputs) {
    const int S = 2; // state slots
    Seq s;
    make_seq(s, T, Hk, Hv, Dk, Dv, seed);
    printf("[chunk vs cpu] T=%d Hk=%d Hv=%d Dk=%d Dv=%d C=%d\n", T, Hk, Hv, Dk, Dv, C);

    std::vector<float> qf, kf, vf, af, bf, gref, bref;
    to_f32(s.qb, qf); to_f32(s.kb, kf); to_f32(s.vb, vf); to_f32(s.ab, af); to_f32(s.bb, bf);
    make_g_beta(af.data(), bf.data(), T, Hv, s.A_log, s.dt_bias, gref, bref);

    // CPU reference on the bf16-rounded inputs (must match the kernel closely)
    const size_t st_elems = (size_t)S * Hv * Dk * Dv;
    std::vector<float> st_cpu(st_elems, 0.f), out_cpu((size_t)T * Hv * Dv, 0.f);
    chunk_ref(qf.data(), kf.data(), vf.data(), gref.data(), bref.data(), T, Hk, Hv, Dk, Dv, C,
              st_cpu.data(), out_cpu.data());

    // device run
    DevBuf dq, dk, dv, da, db, dslot, dout, dstate, dws;
    dq.alloc(s.qb.size() * 2); dk.alloc(s.kb.size() * 2); dv.alloc(s.vb.size() * 2);
    da.alloc(s.ab.size() * 2); db.alloc(s.bb.size() * 2);
    dslot.alloc(sizeof(int) * T); dout.alloc((size_t)T * Hv * Dv * 2);
    dstate.alloc(st_elems * 4);
    const size_t wsb = ty_gdn_chunk_workspace_bytes(T);
    dws.alloc(wsb);
    CUDA_CHECK(cudaMemcpy(dq.p, s.qb.data(), s.qb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk.p, s.kb.data(), s.kb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv.p, s.vb.data(), s.vb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(da.p, s.ab.data(), s.ab.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db.p, s.bb.data(), s.bb.size() * 2, cudaMemcpyHostToDevice));
    std::vector<int> slot(T, 0);
    CUDA_CHECK(cudaMemcpy(dslot.p, slot.data(), sizeof(int) * T, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dstate.p, 0, st_elems * 4));
    CUDA_CHECK(cudaMemset(dout.p, 0, (size_t)T * Hv * Dv * 2));

    int rc = ty_gdn_chunk(dq.p, dk.p, dv.p, da.p, db.p, s.A_log.data(), s.dt_bias.data(),
                           (const int *)dslot.p, (float *)dstate.p, dout.p, dws.p, wsb, T, Hk, Hv,
                           Dk, Dv, C, 0);
    if (rc != 0) { printf("  ty_gdn_chunk returned %d\n", rc); ++g_failures; return; }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> out_h((size_t)T * Hv * Dv);
    std::vector<float> out_g(out_h.size()), st_g(st_elems);
    CUDA_CHECK(cudaMemcpy(out_h.data(), dout.p, out_h.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(st_g.data(), dstate.p, st_elems * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < out_g.size(); ++i) out_g[i] = bf16_to_f32(out_h[i]);

    const double mag = max_abs(out_cpu);
    // the kernel output is bf16: rounding alone is up to 2^-9 relative
    const double tol = 2e-2 * std::max(1.0, mag);
    report("output vs cpu chunk reference (bf16 inputs)", max_abs_diff(out_g, out_cpu), tol, mag);
    report("final state vs cpu chunk reference",
           max_abs_diff(st_g, st_cpu), 2e-2 * std::max(1.0, max_abs(st_cpu)),
           max_abs(st_cpu));

    if (compare_fp32_inputs) {
        // reference computed from the *unrounded* fp32 inputs: the difference to
        // the kernel is the bf16 input rounding, not an algorithmic difference.
        std::vector<float> st_f(st_elems, 0.f), out_f((size_t)T * Hv * Dv, 0.f);
        std::vector<float> g_f, b_f;
        make_g_beta(s.a.data(), s.b.data(), T, Hv, s.A_log, s.dt_bias, g_f, b_f);
        chunk_ref(s.q.data(), s.k.data(), s.v.data(), g_f.data(), b_f.data(), T, Hk, Hv, Dk, Dv, C,
                  st_f.data(), out_f.data());
        report("output vs cpu chunk reference (fp32 inputs) [bf16 input rounding]",
               max_abs_diff(out_g, out_f), 2e-2 * std::max(1.0, max_abs(out_f)),
               max_abs(out_f));
    }
}

static void test_chunk_vs_recurrent(int T, int Hk, int Hv, int Dk, int Dv, int C, uint64_t seed) {
    Seq s;
    make_seq(s, T, Hk, Hv, Dk, Dv, seed);
    printf("[chunk vs recurrent] T=%d Hk=%d Hv=%d Dk=%d Dv=%d C=%d\n", T, Hk, Hv, Dk, Dv, C);

    std::vector<float> qf, kf, vf, af, bf, gref, bref;
    to_f32(s.qb, qf); to_f32(s.kb, kf); to_f32(s.vb, vf); to_f32(s.ab, af); to_f32(s.bb, bf);
    make_g_beta(af.data(), bf.data(), T, Hv, s.A_log, s.dt_bias, gref, bref);

    const size_t st_elems = (size_t)Hv * Dk * Dv;
    std::vector<float> st_c((size_t)Hv * Dk * Dv, 0.f), out_c((size_t)T * Hv * Dv, 0.f);
    chunk_ref(qf.data(), kf.data(), vf.data(), gref.data(), bref.data(), T, Hk, Hv, Dk, Dv, C,
              st_c.data(), out_c.data());
    std::vector<float> st_r((size_t)Hv * Dk * Dv, 0.f), out_r((size_t)T * Hv * Dv, 0.f);
    recurrent_ref(qf.data(), kf.data(), vf.data(), gref.data(), bref.data(), T, Hk, Hv, Dk, Dv,
                  st_r.data(), out_r.data());

    const double om = max_abs(out_c);
    report("cpu chunk vs cpu recurrent: output", max_abs_diff(out_c, out_r), 5e-3 * std::max(1.0, om), om);
    report("cpu chunk vs cpu recurrent: state", max_abs_diff(st_c, st_r),
           5e-3 * std::max(1.0, max_abs(st_c)), max_abs(st_c));

    // device: chunk then recurrent on the same data
    DevBuf dq, dk, dv, da, db, dslot, dout, dstate, dws;
    dq.alloc(s.qb.size() * 2); dk.alloc(s.kb.size() * 2); dv.alloc(s.vb.size() * 2);
    da.alloc(s.ab.size() * 2); db.alloc(s.bb.size() * 2);
    dslot.alloc(sizeof(int) * T); dout.alloc((size_t)T * Hv * Dv * 2); dstate.alloc(st_elems * 4);
    const size_t wsb = ty_gdn_chunk_workspace_bytes(T);
    dws.alloc(wsb);
    CUDA_CHECK(cudaMemcpy(dq.p, s.qb.data(), s.qb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk.p, s.kb.data(), s.kb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv.p, s.vb.data(), s.vb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(da.p, s.ab.data(), s.ab.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db.p, s.bb.data(), s.bb.size() * 2, cudaMemcpyHostToDevice));
    std::vector<int> slot(T, 0);
    CUDA_CHECK(cudaMemcpy(dslot.p, slot.data(), sizeof(int) * T, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dstate.p, 0, st_elems * 4));
    CUDA_CHECK(cudaMemset(dout.p, 0, (size_t)T * Hv * Dv * 2));
    int rc = ty_gdn_chunk(dq.p, dk.p, dv.p, da.p, db.p, s.A_log.data(), s.dt_bias.data(),
                           (const int *)dslot.p, (float *)dstate.p, dout.p, dws.p, wsb, T, Hk, Hv,
                           Dk, Dv, C, 0);
    if (rc != 0) { printf("  ty_gdn_chunk returned %d\n", rc); ++g_failures; return; }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint16_t> out_h((size_t)T * Hv * Dv);
    std::vector<float> out_g(out_h.size()), st_g(st_elems);
    CUDA_CHECK(cudaMemcpy(out_h.data(), dout.p, out_h.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(st_g.data(), dstate.p, st_elems * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < out_g.size(); ++i) out_g[i] = bf16_to_f32(out_h[i]);
    report("gpu chunk vs cpu chunk: output", max_abs_diff(out_g, out_c),
           2e-2 * std::max(1.0, om), om);
    report("gpu chunk vs cpu chunk: state", max_abs_diff(st_g, st_c),
           2e-2 * std::max(1.0, max_abs(st_c)), max_abs(st_c));

    // recurrent on the device (same input data, zero initial state)
    CUDA_CHECK(cudaMemset(dstate.p, 0, st_elems * 4));
    CUDA_CHECK(cudaMemset(dout.p, 0, (size_t)T * Hv * Dv * 2));
    rc = ty_gdn_recurrent(dq.p, dk.p, dv.p, da.p, db.p, s.A_log.data(), s.dt_bias.data(),
                           (const int *)dslot.p, (float *)dstate.p, dout.p, dws.p, wsb, T, Hk, Hv,
                           Dk, Dv, 0);
    if (rc != 0) { printf("  ty_gdn_recurrent returned %d\n", rc); ++g_failures; return; }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> out_rg(out_h.size()), st_rg(st_elems);
    CUDA_CHECK(cudaMemcpy(out_h.data(), dout.p, out_h.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(st_rg.data(), dstate.p, st_elems * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < out_rg.size(); ++i) out_rg[i] = bf16_to_f32(out_h[i]);
    report("gpu recurrent vs cpu recurrent: output", max_abs_diff(out_rg, out_r),
           2e-2 * std::max(1.0, om), om);
    report("gpu recurrent vs cpu recurrent: state", max_abs_diff(st_rg, st_r),
           2e-2 * std::max(1.0, max_abs(st_r)), max_abs(st_r));
    // gpu prefill vs gpu decode must agree
    report("gpu chunk vs gpu recurrent: output", max_abs_diff(out_g, out_rg),
           2e-2 * std::max(1.0, om), om);
    report("gpu chunk vs gpu recurrent: state", max_abs_diff(st_g, st_rg),
           2e-2 * std::max(1.0, max_abs(st_c)), max_abs(st_c));
}

static void test_state_carryover(int T1, int T2, int Hk, int Hv, int Dk, int Dv, int C,
                                 uint64_t seed) {
    Seq s;
    make_seq(s, T1 + T2, Hk, Hv, Dk, Dv, seed);
    printf("[state carry-over] T1=%d T2=%d Hk=%d Hv=%d Dk=%d Dv=%d C=%d\n", T1, T2, Hk, Hv, Dk,
           Dv, C);

    std::vector<float> qf, kf, vf, af, bf, gref, bref;
    to_f32(s.qb, qf); to_f32(s.kb, kf); to_f32(s.vb, vf); to_f32(s.ab, af); to_f32(s.bb, bf);
    make_g_beta(af.data(), bf.data(), T1 + T2, Hv, s.A_log, s.dt_bias, gref, bref);

    const size_t st_elems = (size_t)Hv * Dk * Dv;
    std::vector<float> st_full(st_elems, 0.f), out_full((size_t)(T1 + T2) * Hv * Dv, 0.f);
    chunk_ref(qf.data(), kf.data(), vf.data(), gref.data(), bref.data(), T1 + T2, Hk, Hv, Dk,
              Dv, C, st_full.data(), out_full.data());

    DevBuf dq, dk, dv, da, db, dslot, dout, dstate, dws;
    dq.alloc(s.qb.size() * 2); dk.alloc(s.kb.size() * 2); dv.alloc(s.vb.size() * 2);
    da.alloc(s.ab.size() * 2); db.alloc(s.bb.size() * 2);
    dslot.alloc(sizeof(int) * (T1 + T2)); dout.alloc((size_t)(T1 + T2) * Hv * Dv * 2);
    dstate.alloc(st_elems * 4);
    const size_t wsb = ty_gdn_chunk_workspace_bytes(T1 + T2);
    dws.alloc(wsb);
    CUDA_CHECK(cudaMemcpy(dq.p, s.qb.data(), s.qb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk.p, s.kb.data(), s.kb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv.p, s.vb.data(), s.vb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(da.p, s.ab.data(), s.ab.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db.p, s.bb.data(), s.bb.size() * 2, cudaMemcpyHostToDevice));
    std::vector<int> slot(T1 + T2, 0);
    CUDA_CHECK(cudaMemcpy(dslot.p, slot.data(), sizeof(int) * (T1 + T2), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dstate.p, 0, st_elems * 4));
    CUDA_CHECK(cudaMemset(dout.p, 0, (size_t)(T1 + T2) * Hv * Dv * 2));

    // one call over T1+T2
    int rc = ty_gdn_chunk(dq.p, dk.p, dv.p, da.p, db.p, s.A_log.data(), s.dt_bias.data(),
                           (const int *)dslot.p, (float *)dstate.p, dout.p, dws.p, wsb, T1 + T2,
                           Hk, Hv, Dk, Dv, C, 0);
    if (rc != 0) { printf("  ty_gdn_chunk returned %d\n", rc); ++g_failures; return; }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint16_t> out_h((size_t)(T1 + T2) * Hv * Dv);
    std::vector<float> out_one(out_h.size()), st_one(st_elems);
    CUDA_CHECK(cudaMemcpy(out_h.data(), dout.p, out_h.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(st_one.data(), dstate.p, st_elems * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < out_one.size(); ++i) out_one[i] = bf16_to_f32(out_h[i]);

    // two calls: T1 then T2 (state carried in the same slot)
    CUDA_CHECK(cudaMemset(dstate.p, 0, st_elems * 4));
    CUDA_CHECK(cudaMemset(dout.p, 0, (size_t)(T1 + T2) * Hv * Dv * 2));
    std::vector<int> slot1(T1, 0), slot2(T2, 0);
    DevBuf dslot1, dslot2;
    dslot1.alloc(sizeof(int) * T1); dslot2.alloc(sizeof(int) * T2);
    CUDA_CHECK(cudaMemcpy(dslot1.p, slot1.data(), sizeof(int) * T1, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dslot2.p, slot2.data(), sizeof(int) * T2, cudaMemcpyHostToDevice));
    rc = ty_gdn_chunk(dq.p, dk.p, dv.p, da.p, db.p, s.A_log.data(), s.dt_bias.data(),
                       (const int *)dslot1.p, (float *)dstate.p, dout.p, dws.p, wsb, T1, Hk, Hv,
                       Dk, Dv, C, 0);
    if (rc != 0) { printf("  ty_gdn_chunk(T1) returned %d\n", rc); ++g_failures; return; }
    // the second call sees rows [T1, T1+T2): pass the sub-array pointers
    rc = ty_gdn_chunk((char *)dq.p + (size_t)T1 * Hk * Dk * 2,
                       (char *)dk.p + (size_t)T1 * Hk * Dk * 2,
                       (char *)dv.p + (size_t)T1 * Hv * Dv * 2,
                       (char *)da.p + (size_t)T1 * Hv * 2, (char *)db.p + (size_t)T1 * Hv * 2,
                       s.A_log.data(), s.dt_bias.data(), (const int *)dslot2.p,
                       (float *)dstate.p, (char *)dout.p + (size_t)T1 * Hv * Dv * 2, dws.p, wsb,
                       T2, Hk, Hv, Dk, Dv, C, 0);
    if (rc != 0) { printf("  ty_gdn_chunk(T2) returned %d\n", rc); ++g_failures; return; }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> out_two(out_h.size()), st_two(st_elems);
    CUDA_CHECK(cudaMemcpy(out_h.data(), dout.p, out_h.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(st_two.data(), dstate.p, st_elems * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < out_two.size(); ++i) out_two[i] = bf16_to_f32(out_h[i]);

    const double mag = max_abs(out_full);
    report("split call vs single call: output", max_abs_diff(out_two, out_one),
           2e-2 * std::max(1.0, mag), mag);
    report("split call vs single call: state", max_abs_diff(st_two, st_one),
           2e-2 * std::max(1.0, max_abs(st_full)), max_abs(st_full));
    report("gpu single call vs cpu: output", max_abs_diff(out_one, out_full),
           2e-2 * std::max(1.0, mag), mag);
}

static void test_multi_slot(int Hk, int Hv, int Dk, int Dv, int C, uint64_t seed) {
    const int nseq = 3;
    const int lens[3] = {37, 64, 129};
    printf("[multi slot] %d sequences Hk=%d Hv=%d Dk=%d Dv=%d C=%d\n", nseq, Hk, Hv, Dk, Dv, C);

    int Ttot = 0;
    for (int i = 0; i < nseq; ++i) Ttot += lens[i];
    Seq seqs[3];
    for (int i = 0; i < nseq; ++i) make_seq(seqs[i], lens[i], Hk, Hv, Dk, Dv, seed + 7919 * (i + 1));
    // one layer => one set of A_log / dt_bias for every sequence in the call
    for (int i = 1; i < nseq; ++i) {
        seqs[i].A_log = seqs[0].A_log;
        seqs[i].dt_bias = seqs[0].dt_bias;
    }

    // pack
    std::vector<uint16_t> qp, kp, vp, ap, bp;
    std::vector<int> slot(Ttot);
    int off = 0;
    for (int i = 0; i < nseq; ++i) {
        qp.insert(qp.end(), seqs[i].qb.begin(), seqs[i].qb.end());
        kp.insert(kp.end(), seqs[i].kb.begin(), seqs[i].kb.end());
        vp.insert(vp.end(), seqs[i].vb.begin(), seqs[i].vb.end());
        ap.insert(ap.end(), seqs[i].ab.begin(), seqs[i].ab.end());
        bp.insert(bp.end(), seqs[i].bb.begin(), seqs[i].bb.end());
        for (int t = 0; t < lens[i]; ++t) slot[off + t] = i;
        off += lens[i];
    }

    DevBuf dq, dk, dv, da, db, dslot, dout, dstate, dws;
    dq.alloc(qp.size() * 2); dk.alloc(kp.size() * 2); dv.alloc(vp.size() * 2);
    da.alloc(ap.size() * 2); db.alloc(bp.size() * 2);
    dslot.alloc(sizeof(int) * Ttot);
    dout.alloc((size_t)Ttot * Hv * Dv * 2);
    dstate.alloc((size_t)nseq * Hv * Dk * Dv * 4);
    const size_t wsb = ty_gdn_chunk_workspace_bytes(Ttot);
    dws.alloc(wsb);
    CUDA_CHECK(cudaMemcpy(dq.p, qp.data(), qp.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk.p, kp.data(), kp.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv.p, vp.data(), vp.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(da.p, ap.data(), ap.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db.p, bp.data(), bp.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dslot.p, slot.data(), sizeof(int) * Ttot, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dstate.p, 0, (size_t)nseq * Hv * Dk * Dv * 4));
    CUDA_CHECK(cudaMemset(dout.p, 0, (size_t)Ttot * Hv * Dv * 2));

    int rc = ty_gdn_chunk(dq.p, dk.p, dv.p, da.p, db.p, seqs[0].A_log.data(),
                           seqs[0].dt_bias.data(), (const int *)dslot.p, (float *)dstate.p,
                           dout.p, dws.p, wsb, Ttot, Hk, Hv, Dk, Dv, C, 0);
    if (rc != 0) { printf("  ty_gdn_chunk returned %d\n", rc); ++g_failures; return; }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> out_h((size_t)Ttot * Hv * Dv);
    std::vector<float> out_g(out_h.size()), st_g((size_t)nseq * Hv * Dk * Dv);
    CUDA_CHECK(cudaMemcpy(out_h.data(), dout.p, out_h.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(st_g.data(), dstate.p, st_g.size() * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < out_g.size(); ++i) out_g[i] = bf16_to_f32(out_h[i]);

    off = 0;
    for (int i = 0; i < nseq; ++i) {
        // reference: this sequence alone in its own slot
        std::vector<float> qf, kf, vf, af, bf, gref, bref;
        to_f32(seqs[i].qb, qf); to_f32(seqs[i].kb, kf); to_f32(seqs[i].vb, vf);
        to_f32(seqs[i].ab, af); to_f32(seqs[i].bb, bf);
        make_g_beta(af.data(), bf.data(), lens[i], Hv, seqs[i].A_log, seqs[i].dt_bias, gref, bref);
        std::vector<float> st_c((size_t)Hv * Dk * Dv, 0.f), out_c((size_t)lens[i] * Hv * Dv, 0.f);
        chunk_ref(qf.data(), kf.data(), vf.data(), gref.data(), bref.data(), lens[i], Hk, Hv, Dk,
                  Dv, C, st_c.data(), out_c.data());
        std::vector<float> got(out_c.size());
        for (size_t j = 0; j < out_c.size(); ++j) got[j] = out_g[(size_t)off * Hv * Dv + j];
        const double mag = max_abs(out_c);
        char nm[96];
        std::snprintf(nm, sizeof(nm), "seq %d (len %d): packed output vs single-seq reference",
                      i, lens[i]);
        report(nm, max_abs_diff(got, out_c), 2e-2 * std::max(1.0, mag), mag);
        std::vector<float> gotst((size_t)Hv * Dk * Dv);
        for (size_t j = 0; j < gotst.size(); ++j) gotst[j] = st_g[(size_t)i * Hv * Dk * Dv + j];
        std::snprintf(nm, sizeof(nm), "seq %d (len %d): packed state vs single-seq reference", i,
                      lens[i]);
        report(nm, max_abs_diff(gotst, st_c), 2e-2 * std::max(1.0, max_abs(st_c)),
               max_abs(st_c));
        off += lens[i];
    }
}

static void test_norm(int rows, int dim, uint64_t seed) {
    printf("[norm gated] rows=%d dim=%d\n", rows, dim);
    std::vector<float> x((size_t)rows * dim), gate((size_t)rows * dim), w(dim);
    std::vector<uint16_t> xb(x.size()), gb(gate.size()), wb(dim);
    uint64_t st = seed;
    for (size_t i = 0; i < x.size(); ++i) { x[i] = randn(st); xb[i] = f32_to_bf16_rne(x[i]); }
    for (size_t i = 0; i < gate.size(); ++i) { gate[i] = randn(st); gb[i] = f32_to_bf16_rne(gate[i]); }
    for (int i = 0; i < dim; ++i) { w[i] = randn(st); wb[i] = f32_to_bf16_rne(w[i]); }

    std::vector<float> ref((size_t)rows * dim);
    norm_gated_ref(x.data(), w.data(), gate.data(), ref.data(), rows, dim, 1e-6f);

    DevBuf dx, dw, dg, dout;
    dx.alloc(xb.size() * 2); dw.alloc(wb.size() * 2); dg.alloc(gb.size() * 2);
    dout.alloc(xb.size() * 2);
    CUDA_CHECK(cudaMemcpy(dx.p, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw.p, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dg.p, gb.data(), gb.size() * 2, cudaMemcpyHostToDevice));
    int rc = ty_gdn_norm_gated(dx.p, dw.p, dg.p, dout.p, rows, dim, 1e-6f, 0);
    if (rc != 0) { printf("  ty_gdn_norm_gated returned %d\n", rc); ++g_failures; return; }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint16_t> out_h(xb.size());
    std::vector<float> out_g(out_h.size());
    CUDA_CHECK(cudaMemcpy(out_h.data(), dout.p, out_h.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < out_g.size(); ++i) out_g[i] = bf16_to_f32(out_h[i]);
    const double mag = max_abs(ref);
    report("norm gated output vs cpu reference", max_abs_diff(out_g, ref),
           2e-2 * std::max(1.0, mag), mag);
}

// ------------------------------------------------------------------- timing
static void time_chunk(int T, int Hk, int Hv, int Dk, int Dv, int C, int iters) {
    const int S = 4;
    Seq s;
    make_seq(s, T, Hk, Hv, Dk, Dv, 12345);
    DevBuf dq, dk, dv, da, db, dslot, dout, dstate, dws;
    dq.alloc(s.qb.size() * 2); dk.alloc(s.kb.size() * 2); dv.alloc(s.vb.size() * 2);
    da.alloc(s.ab.size() * 2); db.alloc(s.bb.size() * 2);
    dslot.alloc(sizeof(int) * T); dout.alloc((size_t)T * Hv * Dv * 2);
    dstate.alloc((size_t)S * Hv * Dk * Dv * 4);
    const size_t wsb = ty_gdn_chunk_workspace_bytes(T);
    dws.alloc(wsb);
    CUDA_CHECK(cudaMemcpy(dq.p, s.qb.data(), s.qb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk.p, s.kb.data(), s.kb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv.p, s.vb.data(), s.vb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(da.p, s.ab.data(), s.ab.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db.p, s.bb.data(), s.bb.size() * 2, cudaMemcpyHostToDevice));
    std::vector<int> slot(T, 0);
    CUDA_CHECK(cudaMemcpy(dslot.p, slot.data(), sizeof(int) * T, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dstate.p, 0, (size_t)S * Hv * Dk * Dv * 4));
    CUDA_CHECK(cudaMemset(dout.p, 0, (size_t)T * Hv * Dv * 2));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < 3; ++i)
        ty_gdn_chunk(dq.p, dk.p, dv.p, da.p, db.p, s.A_log.data(), s.dt_bias.data(),
                     (const int *)dslot.p, (float *)dstate.p, dout.p, dws.p, wsb, T, Hk, Hv, Dk,
                     Dv, C, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(e0, 0));
    for (int i = 0; i < iters; ++i)
        ty_gdn_chunk(dq.p, dk.p, dv.p, da.p, db.p, s.A_log.data(), s.dt_bias.data(),
                     (const int *)dslot.p, (float *)dstate.p, dout.p, dws.p, wsb, T, Hk, Hv, Dk,
                     Dv, C, 0);
    CUDA_CHECK(cudaEventRecord(e1, 0));
    CUDA_CHECK(cudaDeviceSynchronize());
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    ms /= (float)iters;
    const double bytes = (double)T * (2.0 * Hk * Dk + Hv * Dv + 2.0 * Hv) * 2.0 +
                          (double)T * Hv * Dv * 2.0 + 2.0 * S * Hv * Dk * Dv * 4.0;
    printf("  chunk   T=%-5d Hk=%-2d Hv=%-2d Dk=%d Dv=%d : %8.3f ms  %7.2f GB/s\n", T, Hk, Hv,
           Dk, Dv, ms, bytes / (ms * 1e-3) / 1e9);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

static void time_recurrent(int T, int nseq, int Hk, int Hv, int Dk, int Dv, int iters) {
    const int S = nseq;
    Seq s;
    make_seq(s, T, Hk, Hv, Dk, Dv, 999);
    DevBuf dq, dk, dv, da, db, dslot, dout, dstate, dws;
    dq.alloc(s.qb.size() * 2); dk.alloc(s.kb.size() * 2); dv.alloc(s.vb.size() * 2);
    da.alloc(s.ab.size() * 2); db.alloc(s.bb.size() * 2);
    dslot.alloc(sizeof(int) * T); dout.alloc((size_t)T * Hv * Dv * 2);
    dstate.alloc((size_t)S * Hv * Dk * Dv * 4);
    const size_t wsb = ty_gdn_chunk_workspace_bytes(T);
    dws.alloc(wsb);
    CUDA_CHECK(cudaMemcpy(dq.p, s.qb.data(), s.qb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk.p, s.kb.data(), s.kb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv.p, s.vb.data(), s.vb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(da.p, s.ab.data(), s.ab.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db.p, s.bb.data(), s.bb.size() * 2, cudaMemcpyHostToDevice));
    std::vector<int> slot(T);
    for (int i = 0; i < T; ++i) slot[i] = i % nseq;
    CUDA_CHECK(cudaMemcpy(dslot.p, slot.data(), sizeof(int) * T, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dstate.p, 0, (size_t)S * Hv * Dk * Dv * 4));
    CUDA_CHECK(cudaMemset(dout.p, 0, (size_t)T * Hv * Dv * 2));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < 3; ++i)
        ty_gdn_recurrent(dq.p, dk.p, dv.p, da.p, db.p, s.A_log.data(), s.dt_bias.data(),
                         (const int *)dslot.p, (float *)dstate.p, dout.p, dws.p, wsb, T, Hk, Hv,
                         Dk, Dv, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(e0, 0));
    for (int i = 0; i < iters; ++i)
        ty_gdn_recurrent(dq.p, dk.p, dv.p, da.p, db.p, s.A_log.data(), s.dt_bias.data(),
                         (const int *)dslot.p, (float *)dstate.p, dout.p, dws.p, wsb, T, Hk, Hv,
                         Dk, Dv, 0);
    CUDA_CHECK(cudaEventRecord(e1, 0));
    CUDA_CHECK(cudaDeviceSynchronize());
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    ms /= (float)iters;
    const double bytes = (double)T * (2.0 * Hk * Dk + Hv * Dv + 2.0 * Hv) * 2.0 +
                          (double)T * Hv * Dv * 2.0 + 2.0 * S * Hv * Dk * Dv * 4.0;
    printf("  recurnt T=%-5d seqs=%-4d Hv=%-2d Dk=%d Dv=%d : %8.4f ms  %7.2f GB/s\n", T, nseq,
           Hv, Dk, Dv, ms, bytes / (ms * 1e-3) / 1e9);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

int main() {
    printf("tenyak GDN kernel tests\n");
    printf("=======================\n");

    // 1. chunk vs cpu reference, small shape
    test_chunk_vs_cpu(1, 4, 8, 128, 128, 64, 1, true);
    test_chunk_vs_cpu(7, 4, 8, 128, 128, 64, 2, true);
    test_chunk_vs_cpu(64, 4, 8, 128, 128, 64, 3, true);
    test_chunk_vs_cpu(65, 4, 8, 128, 128, 64, 4, true);
    test_chunk_vs_cpu(200, 4, 8, 128, 128, 64, 5, true);
    // real head count
    test_chunk_vs_cpu(64, 16, 32, 128, 128, 64, 6, true);
    test_chunk_vs_cpu(200, 16, 32, 128, 128, 64, 7, true);
    test_chunk_vs_cpu(1024, 16, 32, 128, 128, 64, 8, false);

    // 2. chunk vs recurrent (cpu and gpu)
    test_chunk_vs_recurrent(200, 4, 8, 128, 128, 64, 11);
    test_chunk_vs_recurrent(200, 16, 32, 128, 128, 64, 12);
    test_chunk_vs_recurrent(65, 16, 32, 128, 128, 64, 13);

    // 3. state carry-over
    test_state_carryover(100, 50, 4, 8, 128, 128, 64, 21);
    test_state_carryover(100, 50, 16, 32, 128, 128, 64, 22);

    // 4. multiple slots in one call
    test_multi_slot(4, 8, 128, 128, 64, 31);
    test_multi_slot(16, 32, 128, 128, 64, 32);

    // 5. norm
    test_norm(128, 128, 41);
    test_norm(7, 128, 42);

    // timings
    printf("\n[timings]\n");
    time_chunk(2048, 16, 32, 128, 128, 64, 20);
    time_chunk(512, 16, 32, 128, 128, 64, 20);
    time_chunk(64, 16, 32, 128, 128, 64, 50);
    // decode: one token per sequence (T rows, T sequences) and 4 tokens/sequence
    time_recurrent(1, 1, 16, 32, 128, 128, 50);
    time_recurrent(32, 32, 16, 32, 128, 128, 50);
    time_recurrent(128, 32, 16, 32, 128, 128, 50);

    printf("\n=======================\n");
    printf("%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures) {
        printf("FAILED\n");
        return 1;
    }
    printf("ALL TESTS PASSED\n");
    return 0;
}
