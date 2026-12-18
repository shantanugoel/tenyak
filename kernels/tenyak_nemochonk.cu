#include "tenyak_api.h"
#include "ty_common.cuh"
#include <math_constants.h>

namespace {
constexpr int Heads = 24;
constexpr int Dk = 128;
constexpr int Dv = 64;
constexpr int Updates = 3;
constexpr int Q = Heads * Dk;
constexpr int K = Heads * Updates * Dk;
constexpr int V = Heads * Updates * Dv;
constexpr int Conv = Q + K + V;
constexpr int Gate = Heads * Dv;
constexpr int Projection = Conv + Gate + Heads * (1 + Updates);

__device__ __forceinline__ float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}

__device__ __forceinline__ float log_decay(float a, bf16 a_log, bf16 dt_bias) {
    const float x = a + ty_to_f(dt_bias);
    return -expf(ty_to_f(a_log)) * (x > 20.f ? x : log1pf(expf(x)));
}

__device__ __forceinline__ bf16 conv_silu(const bf16 *w, bf16 lag3, bf16 lag2, bf16 lag1,
                                          bf16 raw) {
    float x = ty_to_f(w[0]) * ty_to_f(lag3);
    x = fmaf(ty_to_f(w[1]), ty_to_f(lag2), x);
    x = fmaf(ty_to_f(w[2]), ty_to_f(lag1), x);
    x = fmaf(ty_to_f(w[3]), ty_to_f(raw), x);
    return ty_to_b(x * sigmoid(x));
}

__global__ void gdp_decode_conv(const bf16 *projection, const bf16 *weight, const int *slots,
                                bf16 *conv_state, bf16 *qkv) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (c >= Conv) return;
    bf16 *history = conv_state + (size_t)slots[row] * 3 * Conv + c;
    const bf16 lag3 = history[0], lag2 = history[Conv], lag1 = history[2 * Conv];
    const bf16 raw = projection[(size_t)row * Projection + c];
    qkv[(size_t)row * Conv + c] = conv_silu(weight + 4 * c, lag3, lag2, lag1, raw);
    history[0] = lag2;
    history[Conv] = lag1;
    history[2 * Conv] = raw;
}

// Four warps own 16 value channels. Each lane carries four adjacent key
// coordinates of its channels in registers across all three updates.
constexpr int DecodeWarps = 4;
constexpr int ValuesPerWarp = 4;
constexpr int Tile = DecodeWarps * ValuesPerWarp;
constexpr int KeyPerLane = Dk / 32;
static_assert(KeyPerLane == 4 && Dv % Tile == 0);

__global__ void __launch_bounds__(32 * DecodeWarps) gdp_decode_state(
    const bf16 *projection, const bf16 *qkv, const bf16 *a_log, const bf16 *dt_bias,
    const int *slots, const float *state_in, float *state_out, bf16 *recurrent,
    float *g_capture, float *beta_capture) {
    const int hv = blockIdx.x;
    const int row = blockIdx.y;
    const int tile = blockIdx.z;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int d = lane * KeyPerLane;
    const int v0 = tile * Tile + warp * ValuesPerWarp;
    qkv += (size_t)row * Conv;
    projection += (size_t)row * Projection + Conv + Gate;
    const size_t state_base = (((size_t)slots[row] * Heads + hv) * Dv + v0) * Dk + d;

    __shared__ float directions[1 + Updates][Dk];
    __shared__ float beta[Updates], decay;
    const bf16 *direction = warp == 0 ? qkv + hv * Dk : qkv + Q + (hv * Updates + warp - 1) * Dk;
    float x[KeyPerLane], square = 0.f;
    #pragma unroll
    for (int i = 0; i < KeyPerLane; ++i) {
        x[i] = ty_to_f(direction[d + i]);
        square = fmaf(x[i], x[i], square);
    }
    float scale = rsqrtf(ty_warp_sum(square) + 1e-6f);
    if (warp == 0) scale *= rsqrtf((float)Dk);
    #pragma unroll
    for (int i = 0; i < KeyPerLane; ++i) directions[warp][d + i] = x[i] * scale;
    if (threadIdx.x == 0) {
        const float g = log_decay(ty_to_f(projection[hv]), a_log[hv], dt_bias[hv]);
        decay = expf(g);
        if (g_capture && tile == 0) g_capture[row * Heads + hv] = g;
    }
    if (threadIdx.x < Updates) {
        const int u = threadIdx.x;
        beta[u] = sigmoid(ty_to_f(projection[Heads + hv * Updates + u]));
        if (beta_capture && tile == 0) beta_capture[(row * Heads + hv) * Updates + u] = beta[u];
    }
    __syncthreads();

    float state[ValuesPerWarp][KeyPerLane];
    #pragma unroll
    for (int v = 0; v < ValuesPerWarp; ++v) {
        const float4 s = *reinterpret_cast<const float4 *>(state_in + state_base + v * Dk);
        state[v][0] = s.x * decay;
        state[v][1] = s.y * decay;
        state[v][2] = s.z * decay;
        state[v][3] = s.w * decay;
    }
    #pragma unroll
    for (int u = 0; u < Updates; ++u) {
        #pragma unroll
        for (int v = 0; v < ValuesPerWarp; ++v) {
            float accum = 0.f;
            #pragma unroll
            for (int i = 0; i < KeyPerLane; ++i) {
                accum = fmaf(state[v][i], directions[1 + u][d + i], accum);
            }
            const float pred = ty_warp_sum(accum);
            const float value = ty_to_f(qkv[Q + K + (hv * Updates + u) * Dv + v0 + v]);
            const float delta = (value - pred) * beta[u];
            #pragma unroll
            for (int i = 0; i < KeyPerLane; ++i) {
                state[v][i] = fmaf(delta, directions[1 + u][d + i], state[v][i]);
            }
        }
    }
    #pragma unroll
    for (int v = 0; v < ValuesPerWarp; ++v) {
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < KeyPerLane; ++i) dot = fmaf(state[v][i], directions[0][d + i], dot);
        dot = ty_warp_sum(dot);
        if (lane == 0) recurrent[(row * Heads + hv) * Dv + v0 + v] = ty_to_b(dot);
        *reinterpret_cast<float4 *>(state_out + state_base + v * Dk) =
            make_float4(state[v][0], state[v][1], state[v][2], state[v][3]);
    }
}

// Each lane owns two value coordinates and contributes to one head's RMS.
__global__ void gdp_gate_norm(const bf16 *projection, const bf16 *recurrent, const bf16 *weight,
                              bf16 *out, int updates) {
    const int row = blockIdx.y;
    const int i = blockIdx.x * Dv + threadIdx.x;
    const bf16 *gate = projection + (size_t)row * Projection + Conv;
    const bf16 *rec = recurrent + ((size_t)row * updates + updates - 1) * Gate;
    const float z0 = ty_to_f(gate[i]), z1 = ty_to_f(gate[i + 32]);
    const float y0 = ty_to_f(rec[i]) * (z0 * sigmoid(z0));
    const float y1 = ty_to_f(rec[i + 32]) * (z1 * sigmoid(z1));
    const float rms = rsqrtf(ty_warp_sum(y0 * y0 + y1 * y1) / Dv + 1e-5f);
    out[(size_t)row * Gate + i] = ty_to_b(y0 * rms * ty_to_f(weight[i]));
    out[(size_t)row * Gate + i + 32] = ty_to_b(y1 * rms * ty_to_f(weight[i + 32]));
}

__device__ __forceinline__ bf16 conv_input(const bf16 *projection, const bf16 *history,
                                            int row, int c) {
    return row < 0 ? history[(row + 3) * Conv + c] : projection[(size_t)row * Projection + c];
}

__global__ void gdp_expand_qkv(const bf16 *projection, const bf16 *conv_weight,
                               const bf16 *history, bf16 *q, bf16 *k, bf16 *v) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (c >= Conv) return;
    const bf16 x = conv_silu(conv_weight + 4 * c,
                           conv_input(projection, history, row - 3, c),
                           conv_input(projection, history, row - 2, c),
                           conv_input(projection, history, row - 1, c),
                           conv_input(projection, history, row, c));
    const size_t offset = (size_t)row * Updates;
    if (c < Q) {
        q[offset * Q + c] = ty_to_b(0.f);
        q[(offset + 1) * Q + c] = ty_to_b(0.f);
        q[(offset + 2) * Q + c] = x;
    } else if (c < Q + K) {
        const int j = c - Q;
        k[(offset + (j / Dk) % Updates) * Q + (j / (Updates * Dk)) * Dk + j % Dk] = x;
    } else {
        const int j = c - Q - K;
        v[(offset + (j / Dv) % Updates) * Gate + (j / (Updates * Dv)) * Dv + j % Dv] = x;
    }
}

__global__ void gdp_expand_scalars(const bf16 *projection, const bf16 *a_log, const bf16 *dt_bias,
                                  float *a_log_f32, float *dt_bias_f32, bf16 *a, bf16 *b,
                                  int *slot, int rows, float *g_capture, float *beta_capture) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int head = threadIdx.x;
    if (head >= Heads || row >= rows) return;
    const bf16 *p = projection + (size_t)row * Projection + Conv + Gate;
    if (row == 0) {
        a_log_f32[head] = ty_to_f(a_log[head]);
        dt_bias_f32[head] = ty_to_f(dt_bias[head]);
    }
    if (g_capture) g_capture[row * Heads + head] = log_decay(ty_to_f(p[head]), a_log[head], dt_bias[head]);
    // softplus(-inf) is zero, so there is no decay on update 1 or 2.
    const size_t base = (size_t)row * Updates * Heads;
    #pragma unroll
    for (int u = 0; u < Updates; ++u) {
        const bf16 beta_logit = p[Heads + head * Updates + u];
        a[base + u * Heads + head] = u == 0 ? p[head] : ty_to_b(-CUDART_INF_F);
        b[base + u * Heads + head] = beta_logit;
        if (head == 0) slot[row * Updates + u] = 0;
        if (beta_capture) beta_capture[(row * Heads + head) * Updates + u] = sigmoid(ty_to_f(beta_logit));
    }
}

__global__ void gdp_update_history(const bf16 *projection, bf16 *history, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= Conv) return;
    #pragma unroll
    for (int i = 0; i < 3; ++i) history[i * Conv + c] = conv_input(projection, history, rows - 3 + i, c);
}

// The chunk solver stores K first; decode keeps each value channel's keys
// adjacent for its vector loads. Convert once per chunk in each direction.
template <int Width, int Height>
__global__ void gdp_transpose_state(const float *src, float *dst) {
    constexpr int Side = 32;
    __shared__ float tile[Side][Side + 1];
    const size_t head = (size_t)blockIdx.z * Width * Height;
    const int x = threadIdx.x, y = threadIdx.y;
    const int x0 = blockIdx.x * Side, y0 = blockIdx.y * Side;
    #pragma unroll
    for (int r = y; r < Side; r += 8) tile[r][x] = src[head + (y0 + r) * Width + x0 + x];
    __syncthreads();
    #pragma unroll
    for (int r = y; r < Side; r += 8) dst[head + (x0 + r) * Height + y0 + x] = tile[x][r];
}
constexpr int Streams = 3;
constexpr int ResidualThreads = 256;

struct ResidualRead {
    const bf16 *logit, *weight;
    bf16 *out;
    float *mix;
};

__device__ __forceinline__ float residual_mix(const bf16 *x, const float (&read)[Streams], int h) {
    float value = 0.f;
    #pragma unroll
    for (int s = 0; s < Streams; ++s) value = __fadd_rn(value, __fmul_rn(read[s], ty_to_f(x[s * h])));
    return value;
}

// One row owns its three streams. Write first so both readers see the same
// bf16 residual, including when the next reads are mixer and MoE shortcut.
template <bool Write, bool Read2>
__global__ void nemo_residual(bf16 *streams, const bf16 *write_logit, const bf16 *retention_logit,
                             const bf16 *update, const bf16 *extra, ResidualRead first,
                             ResidualRead second, int h) {
    constexpr int Warps = ResidualThreads / 32;
    __shared__ float sums[2][Warps];
    const size_t row = (size_t)blockIdx.x * h;
    bf16 *x = streams + row * Streams;
    const int tid = threadIdx.x;
    float a[Streams], b[Streams], write[Streams], retain[Streams];
    #pragma unroll
    for (int s = 0; s < Streams; ++s) {
        a[s] = ty_to_f(ty_to_b(sigmoid(ty_to_f(first.logit[s]))));
        if constexpr (Read2) b[s] = ty_to_f(ty_to_b(sigmoid(ty_to_f(second.logit[s]))));
        if constexpr (Write) {
            write[s] = 2.f * sigmoid(ty_to_f(write_logit[s]));
            retain[s] = fmaf(sigmoid(-ty_to_f(retention_logit[s])), -.1f, 1.f);
        }
    }
    float sum_a = 0.f, sum_b = 0.f;
    for (int i = tid; i < h; i += ResidualThreads) {
        if constexpr (Write) {
            float u = ty_to_f(update[row + i]);
            if (extra) u += ty_to_f(extra[row + i]);
            #pragma unroll
            for (int s = 0; s < Streams; ++s) {
                bf16 &v = x[s * h + i];
                v = ty_to_b(fmaf(u, write[s], ty_to_f(v) * retain[s]));
            }
        }
        const float av = residual_mix(x + i, a, h);
        if (first.mix) first.mix[row + i] = av;
        const bf16 ar = ty_to_b(av);
        first.out[row + i] = ar;
        sum_a = fmaf(ty_to_f(ar), ty_to_f(ar), sum_a);
        if constexpr (Read2) {
            const float bv = residual_mix(x + i, b, h);
            if (second.mix) second.mix[row + i] = bv;
            const bf16 br = ty_to_b(bv);
            second.out[row + i] = br;
            sum_b = fmaf(ty_to_f(br), ty_to_f(br), sum_b);
        }
    }
    sum_a = ty_warp_sum(sum_a);
    if constexpr (Read2) sum_b = ty_warp_sum(sum_b);
    if (tid % 32 == 0) {
        sums[0][tid / 32] = sum_a;
        if constexpr (Read2) sums[1][tid / 32] = sum_b;
    }
    __syncthreads();
    // Mix is rounded at the RMS input boundary, as in the served reference.
    sum_a = 0.f;
    sum_b = 0.f;
    #pragma unroll
    for (int w = 0; w < Warps; ++w) {
        sum_a += sums[0][w];
        if constexpr (Read2) sum_b += sums[1][w];
    }
    const float ra = rsqrtf(sum_a / h + 1e-5f);
    const float rb = Read2 ? rsqrtf(sum_b / h + 1e-5f) : 0.f;
    for (int i = tid; i < h; i += ResidualThreads) {
        first.out[row + i] = ty_to_b(ty_to_f(first.out[row + i]) * ra * ty_to_f(first.weight[i]));
        if constexpr (Read2) {
            second.out[row + i] = ty_to_b(ty_to_f(second.out[row + i]) * rb * ty_to_f(second.weight[i]));
        }
    }
}

} // namespace

extern "C" int ty_nemo_gdp_decode(const void *projection, const void *conv_weight,
                                   const void *a_log, const void *dt_bias, const void *norm_weight,
                                   const int *slots, void *conv_state, const float *state_in,
                                   float *state_out, void *qkv, void *recurrent, void *out,
                                   float *g_capture, float *beta_capture, int rows, void *stream) {
    if (rows <= 0 || rows > TY_ROW_INVARIANT_MAX_T) return -1;
    const auto s = (cudaStream_t)stream;
    constexpr int Threads = 128;
    gdp_decode_conv<<<dim3((Conv + Threads - 1) / Threads, rows), Threads, 0, s>>>(
        (const bf16 *)projection, (const bf16 *)conv_weight, slots, (bf16 *)conv_state, (bf16 *)qkv);
    TY_CHECK(cudaGetLastError());
    gdp_decode_state<<<dim3(Heads, rows, Dv / Tile), 32 * DecodeWarps, 0, s>>>(
        (const bf16 *)projection, (const bf16 *)qkv, (const bf16 *)a_log, (const bf16 *)dt_bias,
        slots, state_in, state_out, (bf16 *)recurrent, g_capture, beta_capture);
    TY_CHECK(cudaGetLastError());
    gdp_gate_norm<<<dim3(Heads, rows), 32, 0, s>>>(
        (const bf16 *)projection, (const bf16 *)recurrent, (const bf16 *)norm_weight,
        (bf16 *)out, 1);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_gdp_prefill(const void *projection, const void *conv_weight,
                                    const void *a_log, const void *dt_bias, const void *norm_weight,
                                    void *conv_state, const float *state_in, float *state_out,
                                    void *expanded, float *state_work, void *workspace,
                                    size_t workspace_bytes, void *out, float *g_capture,
                                    float *beta_capture, int rows, void *stream) {
    if (rows <= 0 || rows > 65535) return -1;
    const auto s = (cudaStream_t)stream;
    const size_t steps = (size_t)rows * Updates;
    bf16 *q = (bf16 *)expanded;
    bf16 *k = q + steps * Q;
    bf16 *v = k + steps * Q;
    bf16 *a = v + steps * Gate;
    bf16 *b = a + steps * Heads;
    bf16 *rec = b + steps * Heads;
    float *a_log_f32 = (float *)(rec + steps * Gate);
    float *dt_bias_f32 = a_log_f32 + Heads;
    int *slot = (int *)(dt_bias_f32 + Heads);

    constexpr int Threads = 128, Tiles = (Conv + Threads - 1) / Threads;
    gdp_expand_qkv<<<dim3(Tiles, rows), Threads, 0, s>>>(
        (const bf16 *)projection, (const bf16 *)conv_weight, (const bf16 *)conv_state, q, k, v);
    TY_CHECK(cudaGetLastError());
    gdp_expand_scalars<<<(rows + 3) / 4, dim3(32, 4), 0, s>>>(
        (const bf16 *)projection, (const bf16 *)a_log, (const bf16 *)dt_bias, a_log_f32, dt_bias_f32,
        a, b, slot, rows, g_capture, beta_capture);
    TY_CHECK(cudaGetLastError());
    gdp_transpose_state<Dk, Dv><<<dim3(Dk / 32, Dv / 32, Heads), dim3(32, 8), 0, s>>>(
        state_in, state_work);
    TY_CHECK(cudaGetLastError());
    constexpr int Chunk = 32;
    const int rc = ty_gdn_chunk(q, k, v, a, b, a_log_f32, dt_bias_f32, slot, state_work, rec,
                                workspace, workspace_bytes, (int)steps, Heads, Heads, Dk, Dv,
                                Chunk, stream);
    if (rc != 0) return rc;
    gdp_gate_norm<<<dim3(Heads, rows), 32, 0, s>>>(
        (const bf16 *)projection, rec, (const bf16 *)norm_weight, (bf16 *)out, Updates);
    TY_CHECK(cudaGetLastError());
    gdp_transpose_state<Dv, Dk><<<dim3(Dv / 32, Dk / 32, Heads), dim3(32, 8), 0, s>>>(
        state_work, state_out);
    TY_CHECK(cudaGetLastError());
    gdp_update_history<<<Tiles, Threads, 0, s>>>((const bf16 *)projection, (bf16 *)conv_state, rows);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_residual(void *streams, const void *write_logit, const void *retention_logit,
                                 const void *update, const void *extra, const void *read_logit,
                                 const void *weight, void *out, float *mix, const void *read2_logit,
                                 const void *weight2, void *out2, float *mix2, int rows, int h,
                                 void *stream) {
    if (rows <= 0 || h <= 0) return -1;
    const ResidualRead first = {(const bf16 *)read_logit, (const bf16 *)weight, (bf16 *)out, mix};
    const ResidualRead second = {(const bf16 *)read2_logit, (const bf16 *)weight2, (bf16 *)out2, mix2};
    const auto s = (cudaStream_t)stream;
    auto launch = [&](auto kernel) {
        kernel<<<rows, ResidualThreads, 0, s>>>((bf16 *)streams, (const bf16 *)write_logit,
            (const bf16 *)retention_logit, (const bf16 *)update, (const bf16 *)extra, first, second, h);
    };
    if (update) {
        if (out2) launch(nemo_residual<true, true>);
        else launch(nemo_residual<true, false>);
    } else {
        if (out2) launch(nemo_residual<false, true>);
        else launch(nemo_residual<false, false>);
    }
    return (int)cudaGetLastError();
}
