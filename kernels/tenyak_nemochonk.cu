#include "tenyak_api.h"
#include "ty_common.cuh"
#include "tenyak_nemochonk.cuh"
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
    const int *slots, const int *positions, float *state_in, float *state_out, bf16 *recurrent,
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

    // Odd positions read the second bank, even positions read the first.
    if (positions && (positions[row] & 1)) {
        float *first = state_in;
        state_in = state_out;
        state_out = first;
    }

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
                               const bf16 *history, bf16 *q, bf16 *k, bf16 *v, int rows) {
    constexpr int RowsPerBlock = 64;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r0 = blockIdx.y * RowsPerBlock;
    if (c >= Conv || r0 >= rows) return;
    const int r1 = min(rows, r0 + RowsPerBlock);
    // One thread follows its channel across 64 rows so the 4-tap convolution
    // keeps its three lags in registers and reads projection once per row.
    bf16 lag3 = conv_input(projection, history, r0 - 3, c);
    bf16 lag2 = conv_input(projection, history, r0 - 2, c);
    bf16 lag1 = conv_input(projection, history, r0 - 1, c);
    for (int row = r0; row < r1; ++row) {
        const bf16 raw = projection[(size_t)row * Projection + c];
        const bf16 x = conv_silu(conv_weight + 4 * c, lag3, lag2, lag1, raw);
        lag3 = lag2;
        lag2 = lag1;
        lag1 = raw;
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
                                   const int *slots, const int *positions, void *conv_state, float *state_in,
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
        slots, positions, state_in, state_out, (bf16 *)recurrent, g_capture, beta_capture);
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

    constexpr int Threads = 256, RowsPerBlock = 64;
    constexpr int Tiles = (Conv + Threads - 1) / Threads;
    gdp_expand_qkv<<<dim3(Tiles, (rows + RowsPerBlock - 1) / RowsPerBlock), Threads, 0, s>>>(
        (const bf16 *)projection, (const bf16 *)conv_weight, (const bf16 *)conv_state, q, k, v,
        rows);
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

namespace {
using nemo::ExpertPtrs;

__global__ void k_nemo_mxfp8_quant(const bf16 *__restrict__ x, uint8_t *__restrict__ q,
                                   uint8_t *__restrict__ s, int rows, int k) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int nblk = k >> 5;
    const bf16 *xr = x + (size_t)r * k;
    uint8_t *qr = q + (size_t)r * k;
    uint8_t *sr = s + (size_t)r * nblk;
    for (int b = threadIdx.x; b < nblk; b += blockDim.x) {
        float vals[32];
        const bf16 *xb = xr + b * 32;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 v = *reinterpret_cast<const uint4 *>(xb + c * 8);
            const __nv_bfloat162 *p = reinterpret_cast<const __nv_bfloat162 *>(&v);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(p[i]);
                vals[c * 8 + 2 * i] = f.x;
                vals[c * 8 + 2 * i + 1] = f.y;
            }
        }
        uint8_t q32[32];
        uint8_t e;
        nemo::quantize_block32(vals, q32, e);
        *reinterpret_cast<uint4 *>(qr + b * 32) = *reinterpret_cast<const uint4 *>(q32);
        *reinterpret_cast<uint4 *>(qr + b * 32 + 16) =
            *reinterpret_cast<const uint4 *>(q32 + 16);
        sr[b] = e;
    }
}

template <bool InF32>
__global__ void k_nemo_act_quant(const void *__restrict__ h, uint8_t *__restrict__ q,
                                 uint8_t *__restrict__ s, int rows, int cols,
                                 int round_bf16) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int nblk = cols >> 5;
    uint8_t *qr = q + (size_t)r * cols;
    uint8_t *sr = s + (size_t)r * nblk;
    for (int b = threadIdx.x; b < nblk; b += blockDim.x) {
        float vals[32];
        if constexpr (InF32) {
            const float *src = (const float *)h + (size_t)r * cols + b * 32;
#pragma unroll
            for (int i = 0; i < 32; ++i) vals[i] = src[i];
        } else {
            const bf16 *src = (const bf16 *)h + (size_t)r * cols + b * 32;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 v = *reinterpret_cast<const uint4 *>(src + c * 8);
                const __nv_bfloat162 *p = reinterpret_cast<const __nv_bfloat162 *>(&v);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __bfloat1622float2(p[i]);
                    vals[c * 8 + 2 * i] = f.x;
                    vals[c * 8 + 2 * i + 1] = f.y;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            float a = nemo::clamped_relu2(vals[i]);
            if (round_bf16) a = ty_to_f(ty_to_b(a));
            vals[i] = a;
        }
        uint8_t q32[32];
        uint8_t e;
        nemo::quantize_block32(vals, q32, e);
        *reinterpret_cast<uint4 *>(qr + b * 32) = *reinterpret_cast<const uint4 *>(q32);
        *reinterpret_cast<uint4 *>(qr + b * 32 + 16) =
            *reinterpret_cast<const uint4 *>(q32 + 16);
        sr[b] = e;
    }
}

template <int M>
__global__ __launch_bounds__(256) void k_nemo_linear_decode(
    const uint8_t *__restrict__ xq, const uint8_t *__restrict__ xs,
    const uint8_t *__restrict__ wq, const uint8_t *__restrict__ ws, void *__restrict__ out,
    int n, int k, int out_f32) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= n) return;
    const int k32 = k >> 5;
    const uint8_t *wr = wq + (size_t)row * k;
    const uint8_t *sr = ws + (size_t)row * k32;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
    for (int c16 = lane * 16; c16 < k; c16 += 512) {
        const uint4 wv = *reinterpret_cast<const uint4 *>(wr + c16);
        const int blk = c16 >> 5;
        const uint8_t wsv = sr[blk];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 xv =
                *reinterpret_cast<const uint4 *>(xq + (size_t)m * k + c16);
            const uint8_t xsv = xs[(size_t)m * k32 + blk];
            const float d = nemo::dot16_fp8(xv, wv);
            const float sp = nemo::scale_product(xsv, wsv);
            acc[m] = fmaf(d, sp, acc[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float sum = ty_warp_sum(acc[m]);
        if (lane == 0) {
            if (out_f32) ((float *)out)[(size_t)m * n + row] = sum;
            else ((bf16 *)out)[(size_t)m * n + row] = ty_to_b(sum);
        }
    }
}

template <int M>
__global__ __launch_bounds__(256) void k_nemo_stacked_decode(
    const bf16 *__restrict__ x, const bf16 *__restrict__ w, float *__restrict__ router,
    bf16 *__restrict__ latent, int experts, int latent_n, int hidden) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 8 + warp;
    const int total = experts + latent_n;
    if (n >= total) return;
    const int chunks = hidden >> 3;
    const bf16 *wr = w + (size_t)n * hidden;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
    for (int c = lane; c < chunks; c += 32) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(wr + c * 8));
        const __nv_bfloat162 *wp = reinterpret_cast<const __nv_bfloat162 *>(&wv);
        float wf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(wp[i]);
            wf[2 * i] = f.x;
            wf[2 * i + 1] = f.y;
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 xv = *reinterpret_cast<const uint4 *>(
                x + (size_t)m * hidden + c * 8);
            const __nv_bfloat162 *xp = reinterpret_cast<const __nv_bfloat162 *>(&xv);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(xp[i]);
                acc[m] = fmaf(wf[2 * i], f.x, acc[m]);
                acc[m] = fmaf(wf[2 * i + 1], f.y, acc[m]);
            }
        }
    }
    if (n < experts) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float sum = ty_warp_sum(acc[m]);
            if (lane == 0) router[(size_t)m * experts + n] = sum;
        }
    } else {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float sum = ty_warp_sum(acc[m]);
            if (lane == 0)
                latent[(size_t)m * latent_n + (n - experts)] = ty_to_b(sum);
        }
    }
}

__global__ void k_nemo_stacked_split(const float *__restrict__ tmp, float *__restrict__ router,
                                     bf16 *__restrict__ latent, int rows, int experts,
                                     int latent_n) {
    const int total = experts + latent_n;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * total) return;
    const int r = (int)(idx / total);
    const int c = (int)(idx % total);
    const float v = tmp[idx];
    if (c < experts) router[(size_t)r * experts + c] = v;
    else latent[(size_t)r * latent_n + (c - experts)] = ty_to_b(v);
}

__global__ void k_nemo_gather_rows(const bf16 *__restrict__ src, const int *__restrict__ indices,
                                   bf16 *__restrict__ dst, int rows, int h) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int chunk = h >> 3;
    const bf16 *sr = src + (size_t)indices[r] * h;
    bf16 *dr = dst + (size_t)r * h;
    for (int c = threadIdx.x; c < chunk; c += blockDim.x) {
        *reinterpret_cast<uint4 *>(dr + c * 8) =
            *reinterpret_cast<const uint4 *>(sr + c * 8);
    }
}

__global__ void k_nemo_expert_list(const int *__restrict__ count,
                                   const int *__restrict__ offset, int *__restrict__ list,
                                   int *__restrict__ used_count, int experts) {
    if (threadIdx.x != 0) return;
    int u = 0;
    for (int e = 0; e < experts; ++e) {
        if (count[e] > 0) {
            list[3 * u] = e;
            list[3 * u + 1] = offset[e];
            list[3 * u + 2] = count[e];
            ++u;
        }
    }
    used_count[0] = u;
}

// Decode grouping for rows <= 16: expert -> (start, count) and pair -> sorted
// slot, in one block without tile metadata.
__global__ __launch_bounds__(256) void k_nemo_decode_group(
    const int *__restrict__ topk_ids, int *__restrict__ dst2src,
    int *__restrict__ pair_token, int *__restrict__ list, int *__restrict__ used_count,
    int p, int topk, int experts) {
    __shared__ int s_cnt[1024];
    __shared__ int s_off[1024];
    __shared__ int s_wsum[32];
    __shared__ int s_wuse[32];
    __shared__ int s_run[2];
    __shared__ int s_tot[2];
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nw = nth >> 5;
    for (int e = tid; e < experts; e += nth) s_cnt[e] = 0;
    __syncthreads();
    for (int i = tid; i < p; i += nth) {
        const int e = topk_ids[i];
        if (e >= 0 && e < experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        s_run[0] = 0;
        s_run[1] = 0;
    }
    __syncthreads();
    for (int base = 0; base < experts; base += nth) {
        const int e = base + tid;
        const int c = (e < experts) ? s_cnt[e] : 0;
        const int u = (c > 0) ? 1 : 0;
        int vc = c, vu = u;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int nc = __shfl_up_sync(0xffffffffu, vc, off);
            const int nu = __shfl_up_sync(0xffffffffu, vu, off);
            if (lane >= off) {
                vc += nc;
                vu += nu;
            }
        }
        if (lane == 31) {
            s_wsum[warp] = vc;
            s_wuse[warp] = vu;
        }
        __syncthreads();
        if (tid == 0) {
            int ac = 0, au = 0;
            for (int w = 0; w < nw; ++w) {
                const int tc = s_wsum[w], tu = s_wuse[w];
                s_wsum[w] = ac;
                s_wuse[w] = au;
                ac += tc;
                au += tu;
            }
            s_tot[0] = ac;
            s_tot[1] = au;
        }
        __syncthreads();
        const int exc = s_run[0] + s_wsum[warp] + vc - c;
        const int exu = s_run[1] + s_wuse[warp] + vu - u;
        if (e < experts) s_off[e] = exc;
        if (e < experts && c > 0) {
            list[3 * exu] = e;
            list[3 * exu + 1] = exc;
            list[3 * exu + 2] = c;
        }
        __syncthreads();
        if (tid == 0) {
            s_run[0] += s_tot[0];
            s_run[1] += s_tot[1];
        }
        __syncthreads();
    }
    if (tid == 0) {
        used_count[0] = s_run[1];
        for (int i = 0; i < p; ++i) {
            const int e = topk_ids[i];
            if (e < 0 || e >= experts) continue;
            const int slot = s_off[e]++;
            dst2src[slot] = i;
            pair_token[slot] = i / topk;
        }
    }
}

__device__ __forceinline__ void unpack_mxfp4_32(const uint4 &wpack, float wf[32]) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t word = (i < 4) ? wpack.x : (i < 8) ? wpack.y : (i < 12) ? wpack.z : wpack.w;
        const uint32_t byte = (word >> (8u * (uint32_t)(i & 3))) & 0xffu;
        wf[2 * i] = nemo::e2m1_value(byte & 0xfu);
        wf[2 * i + 1] = nemo::e2m1_value(byte >> 4);
    }
}

__device__ __forceinline__ float dot32_values(const uint4 &x0, const uint4 &x1,
                                             const float wf[32]) {
    const uint4 xa = x0, xb = x1;
    const uint16_t *xp = reinterpret_cast<const uint16_t *>(&xa);
    const uint16_t *xq = reinterpret_cast<const uint16_t *>(&xb);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float2 fx = nemo::fp8x2_to_f32(i < 8 ? xp[i] : xq[i - 8]);
        s = fmaf(fx.x, wf[2 * i], s);
        s = fmaf(fx.y, wf[2 * i + 1], s);
    }
    return s;
}

__device__ __forceinline__ void unpack_mxfp4_8(uint32_t wpack, float wf[8]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t byte = (wpack >> (8u * (uint32_t)i)) & 0xffu;
        wf[2 * i] = nemo::e2m1_value(byte & 0xfu);
        wf[2 * i + 1] = nemo::e2m1_value(byte >> 4);
    }
}

__device__ __forceinline__ float dot8_values(const uint2 &x, const float wf[8]) {
    const uint2 xv = x;
    const uint16_t *xp = reinterpret_cast<const uint16_t *>(&xv);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fx = nemo::fp8x2_to_f32(xp[i]);
        s = fmaf(fx.x, wf[2 * i], s);
        s = fmaf(fx.y, wf[2 * i + 1], s);
    }
    return s;
}

__global__ __launch_bounds__(512) void k_nemo_experts_decode_w1(
    const uint8_t *__restrict__ xq, const uint8_t *__restrict__ xs,
    const ExpertPtrs *__restrict__ table, const int *__restrict__ dst2src,
    const int *__restrict__ pair_token, const int *__restrict__ list,
    const int *__restrict__ used_count, uint8_t *__restrict__ out_q,
    uint8_t *__restrict__ out_s, int n, int k, int max_used) {
    const int j = blockIdx.y;
    if (j >= max_used || j >= used_count[0]) return;
    const int e = list[3 * j];
    const int start = list[3 * j + 1];
    const int cnt = list[3 * j + 2];
    if (cnt <= 0 || cnt > nemo::MaxDecodeRows) return;
    const int n0 = blockIdx.x * 64;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int k32 = k >> 5;
    const int chunks = k32;
    const int chunks8 = k >> 3;

    __shared__ float sY[64][nemo::MaxDecodeRows];
    __shared__ int s_pair[nemo::MaxDecodeRows];
    __shared__ int s_row[nemo::MaxDecodeRows];
    if (threadIdx.x < cnt) {
        const int s = start + threadIdx.x;
        const int p = dst2src[s];
        s_pair[threadIdx.x] = p;
        s_row[threadIdx.x] = pair_token[s];
    }
    __syncthreads();
    const ExpertPtrs ep = table[e];
    const uint8_t *wq = ep.w1_q;
    const uint8_t *ws = ep.w1_s;

    if (cnt == 1) {
        const int p = s_pair[0];
        const int xr = s_row[0];
        // 16 warps cover 64 rows: each warp owns 4 rows and reuses one x load
        // across them, keeping 4 weight loads in flight.
        const int rbase = warp;
        uint8_t rvalid = 0;
        const uint8_t *wrp[4];
        const uint8_t *srp[4];
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = rbase + s * nwarps;
            const int row = n0 + r;
            if (r < 64 && row < n) {
                rvalid |= (uint8_t)(1u << s);
                wrp[s] = wq + (size_t)row * (k >> 1);
                srp[s] = ws + (size_t)row * k32;
            } else {
                wrp[s] = wq;
                srp[s] = ws;
            }
        }
        for (int c = lane; c < chunks; c += 32) {
            const uint4 x0 = *reinterpret_cast<const uint4 *>(xq + (size_t)xr * k + c * 32);
            const uint4 x1 =
                *reinterpret_cast<const uint4 *>(xq + (size_t)xr * k + c * 32 + 16);
            const float xsv = xs[(size_t)xr * k32 + c];
            uint4 wv[4];
            uint8_t wsv[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (rvalid & (1u << s)) {
                    wv[s] = __ldcs(reinterpret_cast<const uint4 *>(wrp[s] + c * 16));
                    wsv[s] = srp[s][c];
                }
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (rvalid & (1u << s)) {
                    const float d = nemo::dot32_mxfp4_fp8(x0, x1, wv[s]);
                    const float sp = nemo::scale_product(xsv, wsv[s]);
                    acc[s] = fmaf(d, sp, acc[s]);
                }
            }
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (rvalid & (1u << s)) {
                const float sum = ty_warp_sum(acc[s]);
                if (lane == 0) sY[rbase + s * nwarps][0] = sum;
            }
        }
    } else {
    for (int r = warp; r < 64; r += nwarps) {
        const int row = n0 + r;
        if (row >= n) continue;
        const uint8_t *wr = wq + (size_t)row * (k >> 1);
        const uint8_t *sr = ws + (size_t)row * k32;
        {
            float acc[nemo::MaxDecodeRows];
#pragma unroll
            for (int p = 0; p < nemo::MaxDecodeRows; ++p) acc[p] = 0.f;
            if (chunks >= 32) {
                for (int c = lane; c < chunks; c += 32) {
                    const uint4 wv = __ldcs(reinterpret_cast<const uint4 *>(wr + c * 16));
                    float wf[32];
                    unpack_mxfp4_32(wv, wf);
                    const float wsv = sr[c];
                    for (int p = 0; p < cnt; ++p) {
                        const int xr = s_row[p];
                        const uint4 x0 =
                            *reinterpret_cast<const uint4 *>(xq + (size_t)xr * k + c * 32);
                        const uint4 x1 =
                            *reinterpret_cast<const uint4 *>(xq + (size_t)xr * k + c * 32 + 16);
                        const float d = dot32_values(x0, x1, wf);
                        const float sp =
                            nemo::scale_product(xs[(size_t)xr * k32 + c], wsv);
                        acc[p] = fmaf(d, sp, acc[p]);
                    }
                }
            } else {
                for (int c = lane; c < chunks8; c += 32) {
                    const uint32_t wv = *reinterpret_cast<const uint32_t *>(wr + c * 4);
                    float wf[8];
                    unpack_mxfp4_8(wv, wf);
                    const int blk = c >> 2;
                    const float wsv = sr[blk];
                    for (int p = 0; p < cnt; ++p) {
                        const int xr = s_row[p];
                        const uint2 xv =
                            *reinterpret_cast<const uint2 *>(xq + (size_t)xr * k + c * 8);
                        const float sp =
                            nemo::scale_product(xs[(size_t)xr * k32 + blk], wsv);
                        acc[p] = fmaf(dot8_values(xv, wf), sp, acc[p]);
                    }
                }
            }
            for (int p = 0; p < cnt; ++p) {
                const float sum = ty_warp_sum(acc[p]);
                if (lane == p) sY[r][p] = sum;
            }
        }
    }
    }
    __syncthreads();

    constexpr int Sub = 64 / 32;
    for (int task = threadIdx.x; task < cnt * Sub; task += blockDim.x) {
        const int p = task / Sub;
        const int sub = task % Sub;
        const int col = n0 + sub * 32;
        if (col >= n) continue;
        float vals[32];
#pragma unroll
        for (int i = 0; i < 32; ++i)
            vals[i] = nemo::clamped_relu2(sY[sub * 32 + i][p]);
        uint8_t q32[32];
        uint8_t e8;
        nemo::quantize_block32(vals, q32, e8);
        const int orig = s_pair[p];
        uint8_t *dst = out_q + (size_t)orig * n + col;
        *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(q32);
        *reinterpret_cast<uint4 *>(dst + 16) = *reinterpret_cast<const uint4 *>(q32 + 16);
        out_s[(size_t)orig * (n >> 5) + (col >> 5)] = e8;
    }
}

__global__ __launch_bounds__(512) void k_nemo_experts_decode_w2(
    const uint8_t *__restrict__ mid_q, const uint8_t *__restrict__ mid_s,
    const ExpertPtrs *__restrict__ table, const int *__restrict__ dst2src,
    const int *__restrict__ list, const int *__restrict__ used_count, float *__restrict__ out,
    int n, int k, int max_used) {
    const int j = blockIdx.y;
    if (j >= max_used || j >= used_count[0]) return;
    const int e = list[3 * j];
    const int start = list[3 * j + 1];
    const int cnt = list[3 * j + 2];
    if (cnt <= 0 || cnt > nemo::MaxDecodeRows) return;
    const int n0 = blockIdx.x * 64;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int k32 = k >> 5;
    const int chunks = k32;

    __shared__ int s_pair[nemo::MaxDecodeRows];
    if (threadIdx.x < cnt) s_pair[threadIdx.x] = dst2src[start + threadIdx.x];
    __syncthreads();
    const ExpertPtrs ep = table[e];
    const uint8_t *wq = ep.w2_q;
    const uint8_t *ws = ep.w2_s;

    if (cnt == 1) {
        const int p = s_pair[0];
        const int rbase = warp;
        uint8_t rvalid = 0;
        const uint8_t *wrp[4];
        const uint8_t *srp[4];
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = rbase + s * nwarps;
            const int row = n0 + r;
            if (r < 64 && row < n) {
                rvalid |= (uint8_t)(1u << s);
                wrp[s] = wq + (size_t)row * (k >> 1);
                srp[s] = ws + (size_t)row * k32;
            } else {
                wrp[s] = wq;
                srp[s] = ws;
            }
        }
        for (int c = lane; c < chunks; c += 32) {
            const uint4 x0 = *reinterpret_cast<const uint4 *>(mid_q + (size_t)p * k + c * 32);
            const uint4 x1 =
                *reinterpret_cast<const uint4 *>(mid_q + (size_t)p * k + c * 32 + 16);
            const float xsv = mid_s[(size_t)p * k32 + c];
            uint4 wv[4];
            uint8_t wsv[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (rvalid & (1u << s)) {
                    wv[s] = __ldcs(reinterpret_cast<const uint4 *>(wrp[s] + c * 16));
                    wsv[s] = srp[s][c];
                }
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (rvalid & (1u << s)) {
                    const float d = nemo::dot32_mxfp4_fp8(x0, x1, wv[s]);
                    const float sp = nemo::scale_product(xsv, wsv[s]);
                    acc[s] = fmaf(d, sp, acc[s]);
                }
            }
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (rvalid & (1u << s)) {
                const float sum = ty_warp_sum(acc[s]);
                if (lane == 0) out[(size_t)p * n + n0 + rbase + s * nwarps] = sum;
            }
        }
    } else {
    for (int r = warp; r < 64; r += nwarps) {
        const int row = n0 + r;
        if (row >= n) continue;
        const uint8_t *wr = wq + (size_t)row * (k >> 1);
        const uint8_t *sr = ws + (size_t)row * k32;
        {
            float acc[nemo::MaxDecodeRows];
#pragma unroll
            for (int p = 0; p < nemo::MaxDecodeRows; ++p) acc[p] = 0.f;
            for (int c = lane; c < chunks; c += 32) {
                const uint4 wv = __ldcs(reinterpret_cast<const uint4 *>(wr + c * 16));
                float wf[32];
                unpack_mxfp4_32(wv, wf);
                const float wsv = sr[c];
                for (int p = 0; p < cnt; ++p) {
                    const int pp = s_pair[p];
                    const uint4 x0 =
                        *reinterpret_cast<const uint4 *>(mid_q + (size_t)pp * k + c * 32);
                    const uint4 x1 =
                        *reinterpret_cast<const uint4 *>(mid_q + (size_t)pp * k + c * 32 + 16);
                    const float d = dot32_values(x0, x1, wf);
                    const float sp =
                        nemo::scale_product(mid_s[(size_t)pp * k32 + c], wsv);
                    acc[p] = fmaf(d, sp, acc[p]);
                }
            }
            for (int p = 0; p < cnt; ++p) {
                const float sum = ty_warp_sum(acc[p]);
                if (lane == p) out[(size_t)s_pair[p] * n + row] = sum;
            }
        }
    }
    }
}

__global__ __launch_bounds__(256) void k_nemo_moe_combine_norm(
    const float *__restrict__ y2, const int *__restrict__ src2dst,
    const float *__restrict__ topk_w, const bf16 *__restrict__ norm_w,
    float *__restrict__ latent_sum, bf16 *__restrict__ normed, int rows, int topk,
    int latent) {
    const int t = blockIdx.x;
    if (t >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float sumsq = 0.f;
    for (int n = tid; n < latent; n += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < topk; ++k) {
            const int p = t * topk + k;
            const int src = src2dst ? src2dst[p] : p;
            if (src < 0) continue;
            const float prod = __fmul_rn(topk_w[p], y2[(size_t)src * latent + n]);
            acc = __fadd_rn(acc, prod);
        }
        if (latent_sum) latent_sum[(size_t)t * latent + n] = acc;
        const bf16 xb = __float2bfloat16_rn(acc);
        normed[(size_t)t * latent + n] = xb;
        const float x = ty_to_f(xb);
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = ty_warp_sum(sumsq);
    __shared__ float red[8];
    if (lane == 0) red[warp] = sumsq;
    __syncthreads();
    float total = 0.f;
    const int nw = blockDim.x >> 5;
    for (int w = 0; w < nw; ++w) total += red[w];
    const float inv = rsqrtf(total / (float)latent + 1e-5f);
    for (int n = tid; n < latent; n += blockDim.x) {
        const float x = ty_to_f(normed[(size_t)t * latent + n]);
        const bf16 xnb = __float2bfloat16_rn(x * inv);
        const float y = ty_to_f(xnb) * ty_to_f(norm_w[n]);
        normed[(size_t)t * latent + n] = __float2bfloat16_rn(y);
    }
}
} // namespace

extern "C" int ty_nemo_mxfp8_quant(const void *x, void *q, void *s, int rows, int k,
                                   void *stream) {
    if (rows <= 0) return 0;
    if (k <= 0 || (k % 32) != 0) return -1;
    k_nemo_mxfp8_quant<<<rows, 128, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, (uint8_t *)q, (uint8_t *)s, rows, k);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_act_quant(const void *h, void *q, void *s, int rows, int cols,
                                 int in_f32, int round_bf16, void *stream) {
    if (rows <= 0) return 0;
    if (cols <= 0 || (cols % 32) != 0) return -1;
    const auto st = (cudaStream_t)stream;
    if (in_f32)
        k_nemo_act_quant<true><<<rows, 128, 0, st>>>(
            h, (uint8_t *)q, (uint8_t *)s, rows, cols, round_bf16);
    else
        k_nemo_act_quant<false><<<rows, 128, 0, st>>>(
            h, (uint8_t *)q, (uint8_t *)s, rows, cols, round_bf16);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_fp8_linear_decode(const void *xq, const void *xs, const void *wq,
                                         const void *ws, void *out, int rows, int n, int k,
                                         int out_f32, void *stream) {
    if (rows <= 0 || rows > TY_ROW_INVARIANT_MAX_T) return -1;
    if (n <= 0 || k <= 0 || (k % 32) != 0) return -1;
    const auto st = (cudaStream_t)stream;
    const dim3 grid((n + 7) / 8);
    switch (rows) {
#define TY_NEMO_LINEAR_CASE(M)                                                        \
    case M:                                                                           \
        k_nemo_linear_decode<M><<<grid, 256, 0, st>>>(                                \
            (const uint8_t *)xq, (const uint8_t *)xs, (const uint8_t *)wq,             \
            (const uint8_t *)ws, out, n, k, out_f32);                                  \
        break;
        TY_NEMO_LINEAR_CASE(1) TY_NEMO_LINEAR_CASE(2) TY_NEMO_LINEAR_CASE(3)
        TY_NEMO_LINEAR_CASE(4) TY_NEMO_LINEAR_CASE(5) TY_NEMO_LINEAR_CASE(6)
        TY_NEMO_LINEAR_CASE(7) TY_NEMO_LINEAR_CASE(8) TY_NEMO_LINEAR_CASE(9)
        TY_NEMO_LINEAR_CASE(10) TY_NEMO_LINEAR_CASE(11) TY_NEMO_LINEAR_CASE(12)
        TY_NEMO_LINEAR_CASE(13) TY_NEMO_LINEAR_CASE(14) TY_NEMO_LINEAR_CASE(15)
    default:
        k_nemo_linear_decode<16><<<grid, 256, 0, st>>>(
            (const uint8_t *)xq, (const uint8_t *)xs, (const uint8_t *)wq,
            (const uint8_t *)ws, out, n, k, out_f32);
        break;
#undef TY_NEMO_LINEAR_CASE
    }
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_stacked_decode(const void *x, const void *w, float *router, void *latent,
                                      int rows, int experts, int latent_n, int hidden,
                                      void *stream) {
    if (rows <= 0 || rows > TY_ROW_INVARIANT_MAX_T) return -1;
    if (experts <= 0 || latent_n <= 0 || hidden <= 0 || (hidden % 8) != 0) return -1;
    const auto st = (cudaStream_t)stream;
    const dim3 grid(((experts + latent_n) + 7) / 8);
    switch (rows) {
#define TY_NEMO_STACK_CASE(M)                                                         \
    case M:                                                                           \
        k_nemo_stacked_decode<M><<<grid, 256, 0, st>>>(                               \
            (const bf16 *)x, (const bf16 *)w, router, (bf16 *)latent, experts,         \
            latent_n, hidden);                                                        \
        break;
        TY_NEMO_STACK_CASE(1) TY_NEMO_STACK_CASE(2) TY_NEMO_STACK_CASE(3)
        TY_NEMO_STACK_CASE(4) TY_NEMO_STACK_CASE(5) TY_NEMO_STACK_CASE(6)
        TY_NEMO_STACK_CASE(7) TY_NEMO_STACK_CASE(8) TY_NEMO_STACK_CASE(9)
        TY_NEMO_STACK_CASE(10) TY_NEMO_STACK_CASE(11) TY_NEMO_STACK_CASE(12)
        TY_NEMO_STACK_CASE(13) TY_NEMO_STACK_CASE(14) TY_NEMO_STACK_CASE(15)
    default:
        k_nemo_stacked_decode<16><<<grid, 256, 0, st>>>(
            (const bf16 *)x, (const bf16 *)w, router, (bf16 *)latent, experts, latent_n,
            hidden);
        break;
#undef TY_NEMO_STACK_CASE
    }
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_stacked_split(const float *tmp, float *router, void *latent, int rows,
                                     int experts, int latent_n, void *stream) {
    if (rows <= 0) return 0;
    if (experts <= 0 || latent_n <= 0) return -1;
    const size_t total = (size_t)rows * (size_t)(experts + latent_n);
    const int threads = 256;
    const unsigned blocks = (unsigned)((total + threads - 1) / threads);
    k_nemo_stacked_split<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        tmp, router, (bf16 *)latent, rows, experts, latent_n);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_gather_rows(const void *src, const int *indices, void *dst, int rows,
                                   int h, void *stream) {
    if (rows <= 0) return 0;
    if (h <= 0 || (h % 8) != 0) return -1;
    k_nemo_gather_rows<<<rows, 256, 0, (cudaStream_t)stream>>>(
        (const bf16 *)src, indices, (bf16 *)dst, rows, h);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_expert_list(const int *expert_count, const int *expert_offset, int *list,
                                   int *used_count, int experts, void *stream) {
    if (experts <= 0) return -1;
    k_nemo_expert_list<<<1, 1, 0, (cudaStream_t)stream>>>(expert_count, expert_offset, list,
                                                         used_count, experts);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_experts_decode_w1(const void *xq, const void *xs, const void *table,
                                         const int *dst2src, const int *pair_token,
                                         const int *list, const int *used_count, void *out_q,
                                         void *out_s, int n, int k, int max_used, void *stream) {
    if (max_used <= 0 || n <= 0 || k <= 0 || (k % 32) != 0 || (n % 32) != 0) return -1;
    const dim3 grid((n + 63) / 64, max_used);
    k_nemo_experts_decode_w1<<<grid, 512, 0, (cudaStream_t)stream>>>(
        (const uint8_t *)xq, (const uint8_t *)xs, (const ExpertPtrs *)table, dst2src, pair_token,
        list, used_count, (uint8_t *)out_q, (uint8_t *)out_s, n, k, max_used);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_experts_decode_w2(const void *mid_q, const void *mid_s, const void *table,
                                         const int *dst2src, const int *list,
                                         const int *used_count, float *out, int n, int k,
                                         int max_used, void *stream) {
    if (max_used <= 0 || n <= 0 || k <= 0 || (k % 32) != 0 || (n % 32) != 0) return -1;
    const dim3 grid((n + 63) / 64, max_used);
    k_nemo_experts_decode_w2<<<grid, 512, 0, (cudaStream_t)stream>>>(
        (const uint8_t *)mid_q, (const uint8_t *)mid_s, (const ExpertPtrs *)table, dst2src, list,
        used_count, out, n, k, max_used);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_moe_combine_norm(const float *y2, const int *src2dst,
                                        const float *topk_w, const void *norm_w,
                                        float *latent_sum, void *normed, int rows, int topk,
                                        int latent, void *stream) {
    if (rows <= 0) return 0;
    if (topk <= 0 || latent <= 0) return -1;
    k_nemo_moe_combine_norm<<<rows, 256, 0, (cudaStream_t)stream>>>(
        y2, src2dst, topk_w, (const bf16 *)norm_w, latent_sum, (bf16 *)normed, rows, topk,
        latent);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_decode_group(const int *topk_ids, int *dst2src, int *pair_token,
                                    int *list, int *used_count, int rows, int topk,
                                    int experts, void *stream) {
    if (rows <= 0 || rows > TY_ROW_INVARIANT_MAX_T || topk <= 0 || experts <= 0 ||
        experts > 1024)
        return -1;
    k_nemo_decode_group<<<1, 256, 0, (cudaStream_t)stream>>>(
        topk_ids, dst2src, pair_token, list, used_count, rows * topk, topk, experts);
    return (int)cudaGetLastError();
}
