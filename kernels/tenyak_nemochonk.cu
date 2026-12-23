#include "tenyak_api.h"
#include "ty_common.cuh"
#include "tenyak_nemochonk.cuh"
#include "ty_stream.cuh"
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
                                const int *banks, const int *group_starts, void *conv_bank0,
                                void *conv_bank1, bf16 *qkv) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = blockIdx.y;
    if (c >= Conv) return;
    const int start = group_starts[g], end = group_starts[g + 1];
    if (start >= end) return;
    const int slot = slots[start];
    const int bank = banks[start];
    bf16 *in = (bf16 *)(bank ? conv_bank1 : conv_bank0) + (size_t)slot * 3 * Conv + c;
    bf16 *out = (bf16 *)(bank ? conv_bank0 : conv_bank1) + (size_t)slot * 3 * Conv + c;
    bf16 lag3 = in[0], lag2 = in[Conv], lag1 = in[2 * Conv];
    for (int row = start; row < end; ++row) {
        const bf16 raw = projection[(size_t)row * Projection + c];
        qkv[(size_t)row * Conv + c] = conv_silu(weight + 4 * c, lag3, lag2, lag1, raw);
        lag3 = lag2;
        lag2 = lag1;
        lag1 = raw;
    }
    out[0] = lag3;
    out[Conv] = lag2;
    out[2 * Conv] = lag1;
}

// Four warps own 16 value channels. Each lane carries four adjacent key
// coordinates of its channels in registers across all three updates.
constexpr int DecodeWarps = 4;
constexpr int ValuesPerWarp = 4;
constexpr int Tile = DecodeWarps * ValuesPerWarp;
constexpr int KeyPerLane = Dk / 32;
static_assert(KeyPerLane == 4 && Dv % Tile == 0);

__device__ __forceinline__ void gdp_state_step(
    const bf16 *qkv_row, const bf16 *proj_row, const bf16 *a_log, const bf16 *dt_bias,
    float state[ValuesPerWarp][KeyPerLane], float (*directions)[Dk], float &decay, float *beta,
    bf16 *recurrent, int hv, int warp, int lane, int d, int v0, float *g_capture,
    float *beta_capture, int row, int tile) {
    const bf16 *direction =
        warp == 0 ? qkv_row + hv * Dk : qkv_row + Q + (hv * Updates + warp - 1) * Dk;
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
        const float gv = log_decay(ty_to_f(proj_row[hv]), a_log[hv], dt_bias[hv]);
        decay = expf(gv);
        if (g_capture && tile == 0) g_capture[(size_t)row * Heads + hv] = gv;
    }
    if (threadIdx.x < Updates) {
        const int u = threadIdx.x;
        beta[u] = sigmoid(ty_to_f(proj_row[Heads + hv * Updates + u]));
        if (beta_capture && tile == 0)
            beta_capture[((size_t)row * Heads + hv) * Updates + u] = beta[u];
    }
    __syncthreads();
#pragma unroll
    for (int v = 0; v < ValuesPerWarp; ++v) {
#pragma unroll
        for (int i = 0; i < KeyPerLane; ++i) state[v][i] *= decay;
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
            const float value = ty_to_f(qkv_row[Q + K + (hv * Updates + u) * Dv + v0 + v]);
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
        for (int i = 0; i < KeyPerLane; ++i)
            dot = fmaf(state[v][i], directions[0][d + i], dot);
        dot = ty_warp_sum(dot);
        if (lane == 0)
            recurrent[((size_t)row * Heads + hv) * Dv + v0 + v] = ty_to_b(dot);
    }
    __syncthreads();
}

__global__ void __launch_bounds__(32 * DecodeWarps) gdp_decode_state(
    const bf16 *projection, const bf16 *qkv, const bf16 *a_log, const bf16 *dt_bias,
    const int *slots, const int *banks, const int *group_starts, float *state_bank0,
    float *state_bank1, bf16 *recurrent, float *g_capture, float *beta_capture) {
    const int hv = blockIdx.x;
    const int g = blockIdx.y;
    const int tile = blockIdx.z;
    const int start = group_starts[g], end = group_starts[g + 1];
    if (start >= end) return;
    const int slot = slots[start];
    const int bank = banks[start];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int d = lane * KeyPerLane;
    const int v0 = tile * Tile + warp * ValuesPerWarp;
    const size_t state_base = (((size_t)slot * Heads + hv) * Dv + v0) * Dk + d;
    float *state_in = (bank ? state_bank1 : state_bank0) + state_base;
    float *state_out = (bank ? state_bank0 : state_bank1) + state_base;

    __shared__ float directions[1 + Updates][Dk];
    __shared__ float beta[Updates], decay;
    float state[ValuesPerWarp][KeyPerLane];
    #pragma unroll
    for (int v = 0; v < ValuesPerWarp; ++v) {
        const float4 s = *reinterpret_cast<const float4 *>(state_in + v * Dk);
        state[v][0] = s.x;
        state[v][1] = s.y;
        state[v][2] = s.z;
        state[v][3] = s.w;
    }
    for (int row = start; row < end; ++row) {
        const bf16 *qkv_row = qkv + (size_t)row * Conv;
        const bf16 *proj_row = projection + (size_t)row * Projection + Conv + Gate;
        gdp_state_step(qkv_row, proj_row, a_log, dt_bias, state, directions, decay, beta,
                       recurrent, hv, warp, lane, d, v0, g_capture, beta_capture, row, tile);
    }
    #pragma unroll
    for (int v = 0; v < ValuesPerWarp; ++v) {
        *reinterpret_cast<float4 *>(state_out + v * Dk) =
            make_float4(state[v][0], state[v][1], state[v][2], state[v][3]);
    }
}

// Tree verification GDP: one root anchor (row 0), a contiguous primary chain
// rows 1..primary_len, and one root sibling at alt_row.  Both leaves start
// from the state/history after the root; replay settles the accepted path.
__global__ void gdp_decode_conv_tree(const bf16 *projection, const bf16 *weight,
                                     const int *slots, const int *banks, void *conv_bank0,
                                     void *conv_bank1, bf16 *qkv, int primary_len, int alt_row) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = blockIdx.y;
    if (c >= Conv || g != 0) return;
    const int slot = slots[0];
    const int bank = banks[0];
    bf16 *in = (bf16 *)(bank ? conv_bank1 : conv_bank0) + (size_t)slot * 3 * Conv + c;
    bf16 l3 = in[0], l2 = in[Conv], l1 = in[2 * Conv];
    auto step = [&](int row) {
        const bf16 raw = projection[(size_t)row * Projection + c];
        qkv[(size_t)row * Conv + c] = conv_silu(weight + 4 * c, l3, l2, l1, raw);
        l3 = l2;
        l2 = l1;
        l1 = raw;
    };
    step(0);
    const bf16 r3 = l3, r2 = l2, r1 = l1;
    for (int row = 1; row <= primary_len; ++row) step(row);
    l3 = r3;
    l2 = r2;
    l1 = r1;
    step(alt_row);
}

__global__ __launch_bounds__(32 * DecodeWarps) void gdp_decode_state_tree(
    const bf16 *projection, const bf16 *qkv, const bf16 *a_log, const bf16 *dt_bias,
    const int *slots, const int *banks, float *state_bank0, float *state_bank1, bf16 *recurrent,
    float *g_capture, float *beta_capture, int primary_len, int alt_row) {
    const int hv = blockIdx.x;
    const int tile = blockIdx.z;
    if (blockIdx.y != 0) return;
    const int slot = slots[0];
    const int bank = banks[0];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int d = lane * KeyPerLane;
    const int v0 = tile * Tile + warp * ValuesPerWarp;
    const size_t state_base = (((size_t)slot * Heads + hv) * Dv + v0) * Dk + d;
    float *state_in = (bank ? state_bank1 : state_bank0) + state_base;
    __shared__ float directions[1 + Updates][Dk];
    __shared__ float beta[Updates], decay;
    float state[ValuesPerWarp][KeyPerLane];
    float root_state[ValuesPerWarp][KeyPerLane];
#pragma unroll
    for (int v = 0; v < ValuesPerWarp; ++v) {
        const float4 s = *reinterpret_cast<const float4 *>(state_in + v * Dk);
        state[v][0] = s.x;
        state[v][1] = s.y;
        state[v][2] = s.z;
        state[v][3] = s.w;
    }
    auto step_row = [&](int row) {
        const bf16 *qkv_row = qkv + (size_t)row * Conv;
        const bf16 *proj_row = projection + (size_t)row * Projection + Conv + Gate;
        gdp_state_step(qkv_row, proj_row, a_log, dt_bias, state, directions, decay, beta,
                       recurrent, hv, warp, lane, d, v0, g_capture, beta_capture, row, tile);
    };
    step_row(0);
#pragma unroll
    for (int v = 0; v < ValuesPerWarp; ++v)
#pragma unroll
        for (int i = 0; i < KeyPerLane; ++i) root_state[v][i] = state[v][i];
    for (int row = 1; row <= primary_len; ++row) step_row(row);
#pragma unroll
    for (int v = 0; v < ValuesPerWarp; ++v)
#pragma unroll
        for (int i = 0; i < KeyPerLane; ++i) state[v][i] = root_state[v][i];
    step_row(alt_row);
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
        // Only the last update's query row is nonzero; the two unused rows
        // are zero-filled in shared memory by ty_gdn_chunk_pat, so no zero
        // stores are needed here.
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

__global__ void gdp_update_history(const bf16 *projection, const bf16 *history_in,
                                  bf16 *history_out, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= Conv) return;
    #pragma unroll
    for (int i = 0; i < 3; ++i)
        history_out[i * Conv + c] = conv_input(projection, history_in, rows - 3 + i, c);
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
template <bool Write, bool Read2, int H = 0>
__global__ void nemo_residual(bf16 *streams, const bf16 *write_logit, const bf16 *retention_logit,
                             const bf16 *update, const bf16 *extra, ResidualRead first,
                             ResidualRead second, int h) {
    static_assert(H == 0 || H % ResidualThreads == 0);
    constexpr int Warps = ResidualThreads / 32;
    __shared__ float sums[2][Warps];
    extern __shared__ __align__(16) unsigned char dyn[];
    bf16 *sa = (bf16 *)dyn;
    bf16 *sb = sa + h;
    const size_t row = (size_t)blockIdx.x * h;
    bf16 *x = streams + row * Streams;
    const int tid = threadIdx.x;
    __shared__ float s_a[Streams], s_b[Streams], s_write[Streams], s_retain[Streams];
    if (tid < Streams) {
        const int s = tid;
        s_a[s] = ty_to_f(ty_to_b(sigmoid(ty_to_f(first.logit[s]))));
        if constexpr (Read2) s_b[s] = ty_to_f(ty_to_b(sigmoid(ty_to_f(second.logit[s]))));
        if constexpr (Write) {
            s_write[s] = 2.f * sigmoid(ty_to_f(write_logit[s]));
            s_retain[s] = fmaf(sigmoid(-ty_to_f(retention_logit[s])), -.1f, 1.f);
        }
    }
    __syncthreads();
    float a[Streams], b[Streams], write[Streams], retain[Streams];
    #pragma unroll
    for (int s = 0; s < Streams; ++s) {
        a[s] = s_a[s];
        if constexpr (Read2) b[s] = s_b[s];
        if constexpr (Write) {
            write[s] = s_write[s];
            retain[s] = s_retain[s];
        }
    }
    float sum_a = 0.f, sum_b = 0.f;
    auto body = [&](int i) {
        bf16 xv[Streams];
#pragma unroll
        for (int s = 0; s < Streams; ++s) xv[s] = x[s * h + i];
        if constexpr (Write) {
            float u = ty_to_f(update[row + i]);
            if (extra) u += ty_to_f(extra[row + i]);
#pragma unroll
            for (int s = 0; s < Streams; ++s) {
                xv[s] = ty_to_b(fmaf(u, write[s], ty_to_f(xv[s]) * retain[s]));
                x[s * h + i] = xv[s];
            }
        }
        const float av = residual_mix(xv, a, 1);
        if (first.mix) first.mix[row + i] = av;
        const bf16 ar = ty_to_b(av);
        sa[i] = ar;
        sum_a = fmaf(ty_to_f(ar), ty_to_f(ar), sum_a);
        if constexpr (Read2) {
            const float bv = residual_mix(xv, b, 1);
            if (second.mix) second.mix[row + i] = bv;
            const bf16 br = ty_to_b(bv);
            sb[i] = br;
            sum_b = fmaf(ty_to_f(br), ty_to_f(br), sum_b);
        }
    };
    if constexpr (H > 0) {
#pragma unroll
        for (int i = 0; i < H; i += ResidualThreads) body(i + tid);
    } else {
        for (int i = tid; i < h; i += ResidualThreads) body(i);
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
    auto norm = [&](int i) {
        first.out[row + i] = ty_to_b(ty_to_f(sa[i]) * ra * ty_to_f(first.weight[i]));
        if constexpr (Read2)
            second.out[row + i] = ty_to_b(ty_to_f(sb[i]) * rb * ty_to_f(second.weight[i]));
    };
    if constexpr (H > 0) {
#pragma unroll
        for (int i = 0; i < H; i += ResidualThreads) norm(i + tid);
    } else {
        for (int i = tid; i < h; i += ResidualThreads) norm(i);
    }
}

} // namespace

extern "C" int ty_nemo_gdp_decode(const void *projection, const void *conv_weight,
                                   const void *a_log, const void *dt_bias, const void *norm_weight,
                                   const int *slots, const int *banks, const int *group_starts,
                                   int ngroups, void *conv_bank0, void *conv_bank1,
                                   float *state_bank0, float *state_bank1, void *qkv,
                                   void *recurrent, void *out, float *g_capture,
                                   float *beta_capture, int rows, void *stream) {
    if (rows <= 0 || rows > TY_ROW_INVARIANT_MAX_T || ngroups <= 0) return -1;
    const auto s = (cudaStream_t)stream;
    constexpr int Threads = 128;
    gdp_decode_conv<<<dim3((Conv + Threads - 1) / Threads, ngroups), Threads, 0, s>>>(
        (const bf16 *)projection, (const bf16 *)conv_weight, slots, banks, group_starts,
        conv_bank0, conv_bank1, (bf16 *)qkv);
    TY_CHECK(cudaGetLastError());
    gdp_decode_state<<<dim3(Heads, ngroups, Dv / Tile), 32 * DecodeWarps, 0, s>>>(
        (const bf16 *)projection, (const bf16 *)qkv, (const bf16 *)a_log, (const bf16 *)dt_bias,
        slots, banks, group_starts, state_bank0, state_bank1, (bf16 *)recurrent, g_capture,
        beta_capture);
    TY_CHECK(cudaGetLastError());
    gdp_gate_norm<<<dim3(Heads, rows), 32, 0, s>>>(
        (const bf16 *)projection, (const bf16 *)recurrent, (const bf16 *)norm_weight,
        (bf16 *)out, 1);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_gdp_decode_tree(const void *projection, const void *conv_weight,
                                        const void *a_log, const void *dt_bias, const void *norm_weight,
                                        const int *slots, const int *banks, void *conv_bank0,
                                        void *conv_bank1, float *state_bank0, float *state_bank1,
                                        void *qkv, void *recurrent, void *out, float *g_capture,
                                        float *beta_capture, int rows, int primary_len,
                                        int alt_row, void *stream) {
    if (rows <= 0 || rows > TY_ROW_INVARIANT_MAX_T || primary_len < 0 || alt_row <= primary_len ||
        alt_row >= rows)
        return -1;
    const auto s = (cudaStream_t)stream;
    constexpr int Threads = 128;
    gdp_decode_conv_tree<<<dim3((Conv + Threads - 1) / Threads, 1), Threads, 0, s>>>(
        (const bf16 *)projection, (const bf16 *)conv_weight, slots, banks, conv_bank0,
        conv_bank1, (bf16 *)qkv, primary_len, alt_row);
    TY_CHECK(cudaGetLastError());
    gdp_decode_state_tree<<<dim3(Heads, 1, Dv / Tile), 32 * DecodeWarps, 0, s>>>(
        (const bf16 *)projection, (const bf16 *)qkv, (const bf16 *)a_log,
        (const bf16 *)dt_bias, slots, banks, state_bank0, state_bank1, (bf16 *)recurrent,
        g_capture, beta_capture, primary_len, alt_row);
    TY_CHECK(cudaGetLastError());
    gdp_gate_norm<<<dim3(Heads, rows), 32, 0, s>>>(
        (const bf16 *)projection, (const bf16 *)recurrent, (const bf16 *)norm_weight,
        (bf16 *)out, 1);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_gdp_prefill(const void *projection, const void *conv_weight,
                                    const void *a_log, const void *dt_bias, const void *norm_weight,
                                    void *conv_in, void *conv_out, const float *state_in,
                                    float *state_out, void *expanded, float *state_work,
                                    void *workspace, size_t workspace_bytes, void *out,
                                    float *g_capture, float *beta_capture, int rows,
                                    void *stream) {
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
        (const bf16 *)projection, (const bf16 *)conv_weight, (const bf16 *)conv_in, q, k, v);
    TY_CHECK(cudaGetLastError());
    gdp_expand_scalars<<<(rows + 3) / 4, dim3(32, 4), 0, s>>>(
        (const bf16 *)projection, (const bf16 *)a_log, (const bf16 *)dt_bias, a_log_f32, dt_bias_f32,
        a, b, slot, rows, g_capture, beta_capture);
    TY_CHECK(cudaGetLastError());
    gdp_transpose_state<Dk, Dv><<<dim3(Dk / 32, Dv / 32, Heads), dim3(32, 8), 0, s>>>(
        state_in, state_work);
    TY_CHECK(cudaGetLastError());
    constexpr int Chunk = 32;
    const int rc = ty_gdn_chunk_pat(q, k, v, a, b, a_log_f32, dt_bias_f32, slot, state_work,
                                    rec, workspace, workspace_bytes, (int)steps, Heads, Heads, Dk,
                                    Dv, Chunk, Updates, Updates - 1, Updates, Updates - 1, stream);
    if (rc != 0) return rc;
    gdp_gate_norm<<<dim3(Heads, rows), 32, 0, s>>>(
        (const bf16 *)projection, rec, (const bf16 *)norm_weight, (bf16 *)out, Updates);
    TY_CHECK(cudaGetLastError());
    gdp_transpose_state<Dv, Dk><<<dim3(Dv / 32, Dk / 32, Heads), dim3(32, 8), 0, s>>>(
        state_work, state_out);
    TY_CHECK(cudaGetLastError());
    gdp_update_history<<<Tiles, Threads, 0, s>>>(
        (const bf16 *)projection, (const bf16 *)conv_in, (bf16 *)conv_out, rows);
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
    const size_t smem1 = (size_t)h * sizeof(bf16);
    auto go = [&](auto kernel) {
        kernel<<<rows, ResidualThreads, out2 ? 2 * smem1 : smem1, s>>>(
            (bf16 *)streams, (const bf16 *)write_logit, (const bf16 *)retention_logit,
            (const bf16 *)update, (const bf16 *)extra, first, second, h);
    };
    if (h == 3072) {
        if (update) {
            if (out2) go(nemo_residual<true, true, 3072>);
            else go(nemo_residual<true, false, 3072>);
        } else {
            if (out2) go(nemo_residual<false, true, 3072>);
            else go(nemo_residual<false, false, 3072>);
        }
    } else if (update) {
        if (out2) go(nemo_residual<true, true>);
        else go(nemo_residual<true, false>);
    } else {
        if (out2) go(nemo_residual<false, true>);
        else go(nemo_residual<false, false>);
    }
    return (int)cudaGetLastError();
}

namespace {
using nemo::ExpertPtrs;

template <bool Activate>
__global__ void k_nemo_quant(const bf16 *__restrict__ x, uint8_t *__restrict__ q,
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
        if constexpr (Activate) {
#pragma unroll
            for (int i = 0; i < 32; ++i)
                vals[i] = ty_to_f(ty_to_b(nemo::clamped_relu2(vals[i])));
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
    const uint8_t *__restrict__ wq, const uint8_t *__restrict__ ws, bf16 *__restrict__ out,
    int n, int k) {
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
        // Decode the weight chunk once and reuse it for every row; the per-row
        // product order is unchanged (dot16_fp8's ascending fmaf chain).
        const uint16_t *wp = reinterpret_cast<const uint16_t *>(&wv);
        float wf[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 fw = nemo::fp8x2_to_f32(wp[i]);
            wf[2 * i] = fw.x;
            wf[2 * i + 1] = fw.y;
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 xv =
                *reinterpret_cast<const uint4 *>(xq + (size_t)m * k + c16);
            const uint8_t xsv = xs[(size_t)m * k32 + blk];
            const uint16_t *xp = reinterpret_cast<const uint16_t *>(&xv);
            float d = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float2 fx = nemo::fp8x2_to_f32(xp[i]);
                d = fmaf(fx.x, wf[2 * i], d);
                d = fmaf(fx.y, wf[2 * i + 1], d);
            }
            const float sp = nemo::scale_product(xsv, wsv);
            acc[m] = fmaf(d, sp, acc[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float sum = ty_warp_sum(acc[m]);
        if (lane == 0) out[(size_t)m * n + row] = ty_to_b(sum);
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

// Decode grouping for rows <= 16: expert -> (start, count) and pair -> sorted
// slot, in one block.  Each of 256 threads owns two expert bins and scans the
// packed (count, unique-expert) prefix in one pass; scatter is parallel.  The
// order of slots within one expert is unspecified (atomic scatter); downstream
// decode kernels write each pair's result at its original pair index.
__device__ __forceinline__ unsigned nemo_warp_add_u32(unsigned v) {
    unsigned r;
    asm("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
}

__global__ __launch_bounds__(256) void k_nemo_decode_group(
    const int *__restrict__ topk_ids, int *__restrict__ dst2src,
    int *__restrict__ pair_token, int *__restrict__ list, int *__restrict__ used_count,
    int p, int topk, int experts) {
    __shared__ unsigned s_cnt[1024];
    __shared__ unsigned s_wsum[32];
    __shared__ unsigned s_run;
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int e = tid; e < experts; e += nth) s_cnt[e] = 0u;
    __syncthreads();
    for (int i = tid; i < p; i += nth) {
        const int e = topk_ids[i];
        if ((unsigned)e < (unsigned)experts) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();
    unsigned carry = 0u;
    for (int base = 0; base < experts; base += 512) {
        const int e0 = base + (tid << 1);
        const int e1 = e0 + 1;
        const unsigned c0 = (e0 < experts) ? s_cnt[e0] : 0u;
        const unsigned c1 = (e1 < experts) ? s_cnt[e1] : 0u;
        const unsigned inc0 = c0 ? (0x10000u + c0) : 0u;
        const unsigned inc1 = c1 ? (0x10000u + c1) : 0u;
        unsigned prefix = inc0 + inc1;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const unsigned t = __shfl_up_sync(0xffffffffu, prefix, off);
            if (lane >= off) prefix += t;
        }
        if (lane == 31) s_wsum[warp] = prefix;
        __syncthreads();
        const unsigned y = (lane < warp) ? s_wsum[lane] : 0u;
        prefix += nemo_warp_add_u32(y) + carry;
        unsigned run = prefix - inc0 - inc1;
        if (e0 < experts) s_cnt[e0] = run & 0xffffu;
        if (c0) {
            const unsigned u = run >> 16;
            list[3 * u] = e0;
            list[3 * u + 1] = (int)(run & 0xffffu);
            list[3 * u + 2] = (int)c0;
        }
        run += inc0;
        if (e1 < experts) s_cnt[e1] = run & 0xffffu;
        if (c1) {
            const unsigned u = run >> 16;
            list[3 * u] = e1;
            list[3 * u + 1] = (int)(run & 0xffffu);
            list[3 * u + 2] = (int)c1;
        }
        if (tid == 255) s_run = prefix;
        __syncthreads();
        carry = s_run;
    }
    if (tid == 0) used_count[0] = (int)(carry >> 16);
    for (int i = tid; i < p; i += nth) {
        const int e = topk_ids[i];
        if ((unsigned)e < (unsigned)experts) {
            const unsigned slot = atomicAdd(&s_cnt[e], 1u);
            dst2src[slot] = i;
            pair_token[slot] = i / topk;
        }
    }
}

// 32 E2M1 codes (16 packed bytes, even in the low nibble) expanded to floats,
// and the 32-value dot product with E4M3 inputs.  dot32_mxfp4_fp8 (the one-row
// path) adds in the same ascending order as dot32_values, so both paths give
// the same fp32 sum for every row.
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

template <bool Raw, int RPB>
__global__ __launch_bounds__(RPB * 8) void k_nemo_experts_decode_w1(
    const uint8_t *__restrict__ xq, const uint8_t *__restrict__ xs,
    const ExpertPtrs *__restrict__ table, const int *__restrict__ dst2src,
    const int *__restrict__ pair_token, const int *__restrict__ list,
    const int *__restrict__ used_count, uint8_t *__restrict__ out_q,
    uint8_t *__restrict__ out_s, uint32_t *__restrict__ act_mask, float *__restrict__ raw, int n,
    int k, int max_used) {
    const int j = blockIdx.y;
    if (j >= max_used || j >= used_count[0]) return;
    const int e = list[3 * j];
    const int start = list[3 * j + 1];
    const int cnt = list[3 * j + 2];
    if (cnt <= 0 || cnt > nemo::MaxDecodeRows) return;
    const int n0 = blockIdx.x * RPB;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int k32 = k >> 5;
    const int chunks = k32;

    __shared__ float sY[RPB][nemo::MaxDecodeRows];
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
            if (r < RPB && row < n) {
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
    for (int r = warp; r < RPB; r += nwarps) {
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
            for (int p = 0; p < cnt; ++p) {
                const float sum = ty_warp_sum(acc[p]);
                if (lane == p) sY[r][p] = sum;
            }
        }
    }
    }
    __syncthreads();

    constexpr int Sub = RPB / 32;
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
        if constexpr (Raw) {
#pragma unroll
            for (int i = 0; i < 32; ++i)
                raw[(size_t)orig * n + col + i] = sY[sub * 32 + i][p];
        }
        uint8_t *dst = out_q + (size_t)orig * n + col;
        *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(q32);
        *reinterpret_cast<uint4 *>(dst + 16) = *reinterpret_cast<const uint4 *>(q32 + 16);
        out_s[(size_t)orig * (n >> 5) + (col >> 5)] = e8;
        if (act_mask) {
            uint32_t mask = 0u;
            if (e8 != 0) {
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    if (q32[i] != 0) mask |= (1u << i);
                }
            }
            act_mask[(size_t)orig * (n >> 5) + (col >> 5)] = mask;
        }
    }
}

__device__ __forceinline__ void nemo_cp_async_16_l2(void *smem_dst, const void *gmem_src) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" ::"r"(d), "l"(gmem_src));
}

__device__ __forceinline__ void nemo_cp_async_16(void *smem_dst, const void *gmem_src) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(gmem_src));
}

__device__ __forceinline__ void nemo_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void nemo_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw(raw, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half *>(&h));
}

template <int SN>
__global__ __launch_bounds__(256) void k_nemo_repack_w2_q(const uint8_t *__restrict__ src,
                                                          uint8_t *__restrict__ dst, int n,
                                                          int k) {
    // Process 8 consecutive bk blocks (128 contiguous bytes per N-row) in 32-row
    // tiles so both global reads (128 B/row) and global writes (16 B/chunk) are
    // 100% coalesced through 4 KiB shared memory.
    const int num_stripes = n / SN;
    const int num_bk = k >> 5;
    const int bk8 = blockIdx.x / num_stripes;
    const int st = blockIdx.x - bk8 * num_stripes;
    const int e = blockIdx.y;
    const int tid = threadIdx.x;
    const int bk0 = bk8 << 3;
    constexpr int HALF_SN = SN >> 1;
    const uint8_t *src_e = src + (size_t)e * n * (k >> 1);
    uint8_t *dst_e = dst + (size_t)e * num_bk * num_stripes * (size_t)(32 * HALF_SN);

    __align__(16) __shared__ uint8_t s_in[32][128];

    for (int n_tile = 0; n_tile < SN; n_tile += 32) {
        const int r = tid >> 3;
        const int c16 = tid & 7;
        const int n_abs = st * SN + n_tile + r;
        *reinterpret_cast<uint4 *>(&s_in[r][c16 << 4]) = *reinterpret_cast<const uint4 *>(
            src_e + (size_t)n_abs * (k >> 1) + (size_t)(bk0 << 4) + (c16 << 4));
        __syncthreads();

        const int sub_bk = tid >> 5;
        const int k_in = tid & 31;
        const int col_b = (sub_bk << 4) + (k_in >> 1);
        const int k_odd = k_in & 1;
        __align__(16) uint8_t out16[16];
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            const uint8_t b0 = s_in[p << 1][col_b];
            const uint8_t b1 = s_in[(p << 1) + 1][col_b];
            const uint8_t nib0 = k_odd ? (b0 >> 4) : (b0 & 0xfu);
            const uint8_t nib1 = k_odd ? (b1 >> 4) : (b1 & 0xfu);
            out16[p] = (uint8_t)(nib0 | (nib1 << 4));
        }
        const int bk = bk0 + sub_bk;
        uint8_t *dst_blk =
            dst_e + ((size_t)bk * num_stripes + st) * (size_t)(32 * HALF_SN) +
            (size_t)k_in * HALF_SN + (n_tile >> 1);
        *reinterpret_cast<uint4 *>(dst_blk) = *reinterpret_cast<const uint4 *>(out16);
        __syncthreads();
    }
}

template <int SN>
__global__ __launch_bounds__(256) void k_nemo_repack_w2_s(const uint8_t *__restrict__ src,
                                                         uint8_t *__restrict__ dst, int n, int k) {
    const int num_stripes = n / SN;
    const int num_bk = k >> 5;
    const int st = blockIdx.x;
    const int e = blockIdx.y;
    const int tid = threadIdx.x;
    const uint8_t *src_e = src + (size_t)e * n * num_bk;
    uint8_t *dst_e = dst + (size_t)e * num_bk * num_stripes * (size_t)SN;

    __align__(16) __shared__ uint8_t s_in[32][128];
    for (int n_tile = 0; n_tile < SN; n_tile += 32) {
        for (int idx = tid; idx < 32 * num_bk; idx += 256) {
            const int r = idx / num_bk;
            const int bk = idx - r * num_bk;
            s_in[r][bk] = src_e[(size_t)(st * SN + n_tile + r) * num_bk + bk];
        }
        __syncthreads();
        for (int idx = tid; idx < num_bk * 32; idx += 256) {
            const int bk = idx >> 5;
            const int r = idx & 31;
            dst_e[((size_t)bk * num_stripes + st) * (size_t)SN + n_tile + r] = s_in[r][bk];
        }
        __syncthreads();
    }
}

// Activation-sparse K-major decode W2: skips dead K-rows (exact 0.0 outputs of
// clamped_relu2) with coalesced 16 B cp.async loads and deterministic split-K
// matching the exact warp-butterfly reduction order of the dense kernel.
// MIN_CNT..MAX_CNT filters each expert to the smallest register-footprint tier.
template <int SN, int MIN_CNT, int MAX_CNT>
__global__ __launch_bounds__(SN) void k_nemo_experts_decode_w2_sparse(
    const uint8_t *__restrict__ mid_q, const uint8_t *__restrict__ mid_s,
    const uint32_t *__restrict__ act_mask, const ExpertPtrs *__restrict__ table,
    const int *__restrict__ dst2src, const int *__restrict__ list,
    const int *__restrict__ used_count, float *__restrict__ out, int n, int k, int max_used,
    int split_k) {
    const int j = blockIdx.y;
    if (j >= max_used || j >= used_count[0]) return;
    const int e = list[3 * j];
    const int start = list[3 * j + 1];
    const int cnt = list[3 * j + 2];
    if (cnt < MIN_CNT || cnt > MAX_CNT) return;

    const int num_stripes = n / SN;
    const int sp = blockIdx.x / num_stripes;
    const int st = blockIdx.x - sp * num_stripes;
    const int tid = threadIdx.x;
    const int n_abs = st * SN + tid;
    const int num_bk = k >> 5;

    constexpr int HALF_SN = SN >> 1;
    constexpr int C16_SHIFT = (SN == 256) ? 3 : 2;
    constexpr int C16_MASK = (1 << C16_SHIFT) - 1;

    __shared__ int s_pair[MAX_CNT];
    __shared__ uint16_t s_live_bk[32];
    __shared__ uint32_t s_live_msk[32];
    __shared__ uint8_t s_live_lane[32];
    __shared__ int s_n_live;
    __align__(16) __shared__ uint8_t s_code[2][32][HALF_SN];
    __align__(16) __shared__ uint8_t s_scale[2][SN];
    __shared__ uint8_t s_x[2][MAX_CNT][32];
    __shared__ uint8_t s_xs[2][MAX_CNT];

    if (tid < cnt) s_pair[tid] = dst2src[start + tid];
    __syncthreads();

    __shared__ uint32_t s_jmask[32];
    __shared__ uint16_t s_cand_bk[32];
    __shared__ uint8_t s_cand_lane[32];
    if (tid < 32) {
        constexpr uint8_t kLaneOrd[8] = {0, 16, 8, 24, 4, 20, 12, 28};
        const int li_ord = tid >> 2;
        const int pass = tid & 3;
        const int lane_id = sp + (int)kLaneOrd[li_ord];
        const int bk = lane_id + (pass << 5);
        s_cand_bk[tid] = (uint16_t)bk;
        s_cand_lane[tid] = (uint8_t)li_ord;
        uint32_t msk = 0u;
        if (bk < num_bk) {
            for (int p = 0; p < cnt; ++p)
                msk |= __ldg(act_mask + (size_t)s_pair[p] * num_bk + bk);
        }
        s_jmask[tid] = msk;
    }
    __syncthreads();

    if (tid == 0) {
        int nl = 0;
        for (int i = 0; i < 32; ++i) {
            const uint32_t m = s_jmask[i];
            if (m != 0u) {
                s_live_bk[nl] = s_cand_bk[i];
                s_live_msk[nl] = m;
                s_live_lane[nl] = s_cand_lane[i];
                ++nl;
            }
        }
        s_n_live = nl;
    }
    __syncthreads();

    const int n_live = s_n_live;
    if (n_live == 0) {
        for (int p = 0; p < cnt; ++p) {
            out[((size_t)s_pair[p] * split_k + sp) * n + n_abs] = 0.f;
        }
        return;
    }

    const ExpertPtrs ep = table[e];
    const uint8_t *wq = ep.w2_q;
    const uint8_t *ws = ep.w2_s;

    auto issue_stage = [&](int buf, int bk, uint32_t live) {
        const size_t blk_idx = (size_t)bk * num_stripes + st;
        const uint8_t *wq_blk = wq + blk_idx * (size_t)(32 * HALF_SN);
        const uint8_t *ws_blk = ws + blk_idx * (size_t)SN;
        if (tid < (SN >> 4)) {
            nemo_cp_async_16(&s_scale[buf][tid << 4], ws_blk + (tid << 4));
        }
        const int k_in = tid >> C16_SHIFT;
        const int c16 = tid & C16_MASK;
        if ((live >> k_in) & 1u) {
            nemo_cp_async_16_l2(&s_code[buf][k_in][c16 << 4],
                                wq_blk + (size_t)k_in * HALF_SN + (c16 << 4));
        }
        nemo_cp_async_commit();
        for (int idx = tid; idx < cnt * 32; idx += SN) {
            const int p = idx >> 5;
            const int ki = idx & 31;
            s_x[buf][p][ki] = ((live >> ki) & 1u)
                                  ? __ldg(mid_q + (size_t)s_pair[p] * k + (bk << 5) + ki)
                                  : 0u;
        }
        if (tid < cnt) {
            s_xs[buf][tid] = __ldg(mid_s + (size_t)s_pair[tid] * num_bk + bk);
        }
    };

    issue_stage(0, s_live_bk[0], s_live_msk[0]);
    if (n_live > 1) issue_stage(1, s_live_bk[1], s_live_msk[1]);

    const int byte_idx = tid >> 1;
    const int is_hi = tid & 1;

    if constexpr (MAX_CNT == 1) {
        float lv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int li = 0; li < n_live; ++li) {
            if (li + 1 < n_live) nemo_cp_async_wait<1>();
            else nemo_cp_async_wait<0>();
            __syncthreads();

            const int buf = li & 1;
            uint32_t m = s_live_msk[li];
            const int lslot = (int)s_live_lane[li];
            const float sp_sc = nemo::scale_product(s_xs[buf][0], s_scale[buf][tid]);
            float blk_acc = 0.f;
            while (m != 0u) {
                const int k_in = __ffs(m) - 1;
                m &= (m - 1u);
                const uint8_t wb = s_code[buf][k_in][byte_idx];
                const float wv = nemo::e2m1_value(is_hi ? (wb >> 4) : (wb & 0xfu));
                const float xv = fp8_e4m3_to_f32(s_x[buf][0][k_in]);
                blk_acc = fmaf(xv, wv, blk_acc);
            }
            lv[lslot] = fmaf(blk_acc, sp_sc, lv[lslot]);

            __syncthreads();
            if (li + 2 < n_live) {
                issue_stage((li + 2) & 1, s_live_bk[li + 2], s_live_msk[li + 2]);
            }
        }
        const float s0 = lv[0] + lv[1];
        const float s1 = lv[2] + lv[3];
        const float s2 = lv[4] + lv[5];
        const float s3 = lv[6] + lv[7];
        out[((size_t)s_pair[0] * split_k + sp) * n + n_abs] = (s0 + s1) + (s2 + s3);
    } else {
        float lane_acc[MAX_CNT];
        float pair_acc[MAX_CNT];
        float quad_acc[MAX_CNT];
        float half_acc[MAX_CNT];
#pragma unroll
        for (int p = 0; p < MAX_CNT; ++p) {
            lane_acc[p] = 0.f;
            pair_acc[p] = 0.f;
            quad_acc[p] = 0.f;
            half_acc[p] = 0.f;
        }
        int cur_lane = 0;
        auto advance_lane = [&](int target_lane) {
            while (cur_lane < target_lane) {
                if ((cur_lane & 1) == 0) {
                    for (int p = 0; p < cnt; ++p) pair_acc[p] = lane_acc[p];
                } else {
                    const int pair_idx = cur_lane >> 1;
                    if ((pair_idx & 1) == 0) {
                        for (int p = 0; p < cnt; ++p) quad_acc[p] = pair_acc[p] + lane_acc[p];
                    } else if ((pair_idx >> 1) == 0) {
                        for (int p = 0; p < cnt; ++p)
                            half_acc[p] = quad_acc[p] + (pair_acc[p] + lane_acc[p]);
                    } else {
                        for (int p = 0; p < cnt; ++p)
                            half_acc[p] =
                                half_acc[p] + (quad_acc[p] + (pair_acc[p] + lane_acc[p]));
                    }
                }
                for (int p = 0; p < cnt; ++p) lane_acc[p] = 0.f;
                ++cur_lane;
            }
        };

        for (int li = 0; li < n_live; ++li) {
            if (li + 1 < n_live) nemo_cp_async_wait<1>();
            else nemo_cp_async_wait<0>();
            __syncthreads();

            const int buf = li & 1;
            const int lslot = (int)s_live_lane[li];
            if (lslot != cur_lane) advance_lane(lslot);

            uint32_t m = s_live_msk[li];
            const uint8_t wsv = s_scale[buf][tid];
            float blk_acc[MAX_CNT];
#pragma unroll
            for (int p = 0; p < MAX_CNT; ++p) blk_acc[p] = 0.f;
            while (m != 0u) {
                const int k_in = __ffs(m) - 1;
                m &= (m - 1u);
                const uint8_t wb = s_code[buf][k_in][byte_idx];
                const float wv = nemo::e2m1_value(is_hi ? (wb >> 4) : (wb & 0xfu));
                for (int p = 0; p < cnt; ++p) {
                    const uint8_t xc = s_x[buf][p][k_in];
                    if (xc != 0u) {
                        blk_acc[p] = fmaf(fp8_e4m3_to_f32(xc), wv, blk_acc[p]);
                    }
                }
            }
            for (int p = 0; p < cnt; ++p) {
                lane_acc[p] = fmaf(blk_acc[p], nemo::scale_product(s_xs[buf][p], wsv), lane_acc[p]);
            }

            __syncthreads();
            if (li + 2 < n_live) {
                issue_stage((li + 2) & 1, s_live_bk[li + 2], s_live_msk[li + 2]);
            }
        }
        advance_lane(8);
        for (int p = 0; p < cnt; ++p) {
            out[((size_t)s_pair[p] * split_k + sp) * n + n_abs] = half_acc[p];
        }
    }
}

template <int RPB>
__global__ __launch_bounds__(RPB * 8) void k_nemo_experts_decode_w2(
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
    const int n0 = blockIdx.x * RPB;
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
            if (r < RPB && row < n) {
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
    for (int r = warp; r < RPB; r += nwarps) {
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
    int latent, int split_k) {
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
            float val = 0.f;
            if (split_k == 1) {
                val = y2[(size_t)src * latent + n];
            } else if (split_k == 4) {
                const size_t base = (size_t)src * 4;
                const float y0 = y2[(base + 0) * latent + n];
                const float y1 = y2[(base + 1) * latent + n];
                const float y2v = y2[(base + 2) * latent + n];
                const float y3 = y2[(base + 3) * latent + n];
                val = __fadd_rn(__fadd_rn(y0, y2v), __fadd_rn(y1, y3));
            } else {
                for (int sp = 0; sp < split_k; ++sp) {
                    val = __fadd_rn(val, y2[((size_t)src * split_k + sp) * latent + n]);
                }
            }
            const float prod = __fmul_rn(topk_w[p], val);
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
// The MTP layer's RMSNorms use the served reference's rounding: normalize
// the input (or the unrounded float32 sum for the fused variants), round the
// normalized value to bf16, multiply by the bf16 weight, round again.
constexpr int MtpNormThreads = 256;

__global__ __launch_bounds__(MtpNormThreads) void k_nemo_mtp_norm(
    const bf16 *__restrict__ x, const bf16 *__restrict__ weight,
    bf16 *__restrict__ out, int h, float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const bf16 *xr = x + (size_t)row * h;
    bf16 *orow = out + (size_t)row * h;
    float sumsq = 0.f;
    for (int i = tid; i < h; i += MtpNormThreads) {
        const float v = ty_to_f(xr[i]);
        sumsq = fmaf(v, v, sumsq);
    }
    sumsq = ty_warp_sum(sumsq);
    __shared__ float red[MtpNormThreads / 32];
    if (lane == 0) red[warp] = sumsq;
    __syncthreads();
    float total = 0.f;
    for (int w = 0; w < MtpNormThreads / 32; ++w) total += red[w];
    const float inv = rsqrtf(total / (float)h + eps);
    for (int i = tid; i < h; i += MtpNormThreads) {
        const bf16 xn = ty_to_b(ty_to_f(xr[i]) * inv);
        orow[i] = ty_to_b(ty_to_f(xn) * ty_to_f(weight[i]));
    }
}

__global__ __launch_bounds__(MtpNormThreads) void k_nemo_mtp_add_norm(
    const bf16 *__restrict__ a, const bf16 *__restrict__ b,
    const bf16 *__restrict__ weight, bf16 *__restrict__ residual,
    bf16 *__restrict__ out, int h, float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const bf16 *ar = a + (size_t)row * h;
    const bf16 *br = b + (size_t)row * h;
    bf16 *outrow = out + (size_t)row * h;
    bf16 *resrow = residual + (size_t)row * h;
    float sumsq = 0.f;
    for (int i = tid; i < h; i += MtpNormThreads) {
        const float s = ty_to_f(ar[i]) + ty_to_f(br[i]);
        sumsq = fmaf(s, s, sumsq);
    }
    sumsq = ty_warp_sum(sumsq);
    __shared__ float red[MtpNormThreads / 32];
    if (lane == 0) red[warp] = sumsq;
    __syncthreads();
    float total = 0.f;
    for (int w = 0; w < MtpNormThreads / 32; ++w) total += red[w];
    const float inv = rsqrtf(total / (float)h + eps);
    for (int i = tid; i < h; i += MtpNormThreads) {
        const float s = ty_to_f(ar[i]) + ty_to_f(br[i]);
        resrow[i] = ty_to_b(s);
        const bf16 xn = ty_to_b(s * inv);
        outrow[i] = ty_to_b(ty_to_f(xn) * ty_to_f(weight[i]));
    }
}

__device__ __forceinline__ unsigned nemo_warp_max_u32(unsigned v) {
    unsigned r;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
}

__device__ __forceinline__ unsigned nemo_warp_min_u32(unsigned v) {
    unsigned r;
    asm("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
}

__global__ __launch_bounds__(128) void k_nemo_router_topk(
    const float *__restrict__ logits, const float *__restrict__ bias,
    float *__restrict__ weights, int *__restrict__ indices, int E, int top_k,
    float route_scale) {
    __shared__ float s_scores[512];
    __shared__ unsigned s_keys[512];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float *lr = logits + (size_t)t * E;
    for (int e = tid; e < E; e += 128) {
        const float sg = 1.0f / (1.0f + expf(-lr[e]));
        const float score = (bias != nullptr) ? (sg + bias[e]) : sg;
        s_scores[e] = sg;
        s_keys[e] = nemo::sortable_key(score);
    }
    __syncthreads();
    if (warp != 0) return;
    unsigned key[16];
    int id[16];
    const int n = (E + 31) >> 5;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int e = lane + (j << 5);
        if (j < n && e < E) {
            key[j] = s_keys[e];
            id[j] = e;
        } else {
            key[j] = 0u;
            id[j] = INT_MAX;
        }
    }
    float my_score = 0.f;
    for (int k = 0; k < top_k; ++k) {
        unsigned mkey[8];
        int mid[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned ka = key[2 * j], kb = key[2 * j + 1];
            const int ia = id[2 * j], ib = id[2 * j + 1];
            const bool take_a = (ka > kb) || (ka == kb && ia < ib);
            mkey[j] = take_a ? ka : kb;
            mid[j] = take_a ? ia : ib;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned ka = mkey[2 * j], kb = mkey[2 * j + 1];
            const int ia = mid[2 * j], ib = mid[2 * j + 1];
            const bool take_a = (ka > kb) || (ka == kb && ia < ib);
            mkey[j] = take_a ? ka : kb;
            mid[j] = take_a ? ia : ib;
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned ka = mkey[2 * j], kb = mkey[2 * j + 1];
            const int ia = mid[2 * j], ib = mid[2 * j + 1];
            const bool take_a = (ka > kb) || (ka == kb && ia < ib);
            mkey[j] = take_a ? ka : kb;
            mid[j] = take_a ? ia : ib;
        }
        const bool take_a = (mkey[0] > mkey[1]) ||
                            (mkey[0] == mkey[1] && mid[0] < mid[1]);
        const unsigned local_key = take_a ? mkey[0] : mkey[1];
        const int local_id = take_a ? mid[0] : mid[1];
        const unsigned best = nemo_warp_max_u32(local_key);
        int pick = (local_key == best) ? local_id : INT_MAX;
        pick = (int)nemo_warp_min_u32((unsigned)pick);
        const float score = s_scores[pick];
        if (lane == k) {
            my_score = score;
            indices[(size_t)t * top_k + k] = pick;
        }
        if (k + 1 < top_k) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (id[j] == pick) {
                    key[j] = 0u;
                    id[j] = INT_MAX;
                }
            }
        }
    }
    float ssum = ty_warp_sum(my_score);
    ssum = ty_warp_sum(lane == 0 ? ssum : 0.0f);
    const float denom = ssum + 1e-20f;
    if (lane < top_k) {
        weights[(size_t)t * top_k + lane] = route_scale * my_score / denom;
    }
}

} // namespace

extern "C" int ty_nemo_mtp_norm(const void *x, const void *weight, void *out, int rows,
                                int h, float eps, void *stream) {
    if (rows <= 0) return 0;
    if (h <= 0) return -1;
    k_nemo_mtp_norm<<<rows, MtpNormThreads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, (const bf16 *)weight, (bf16 *)out, h, eps);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_mtp_add_norm(const void *a, const void *b, const void *weight,
                                    void *residual, void *out, int rows, int h, float eps,
                                    void *stream) {
    if (rows <= 0) return 0;
    if (h <= 0) return -1;
    k_nemo_mtp_add_norm<<<rows, MtpNormThreads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)a, (const bf16 *)b, (const bf16 *)weight, (bf16 *)residual,
        (bf16 *)out, h, eps);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_mxfp8_quant(const void *x, void *q, void *s, int rows, int k,
                                   void *stream) {
    if (rows <= 0) return 0;
    if (k <= 0 || (k % 32) != 0) return -1;
    k_nemo_quant<false><<<rows, 128, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, (uint8_t *)q, (uint8_t *)s, rows, k);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_act_quant(const void *h, void *q, void *s, int rows, int cols,
                                 void *stream) {
    if (rows <= 0) return 0;
    if (cols <= 0 || (cols % 32) != 0) return -1;
    k_nemo_quant<true><<<rows, 128, 0, (cudaStream_t)stream>>>(
        (const bf16 *)h, (uint8_t *)q, (uint8_t *)s, rows, cols);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_fp8_linear_decode(const void *xq, const void *xs, const void *wq,
                                         const void *ws, void *out, int rows, int n, int k,
                                         void *stream) {
    if (rows <= 0 || rows > TY_ROW_INVARIANT_MAX_T) return -1;
    if (n <= 0 || k <= 0 || (k % 32) != 0) return -1;
    const auto st = (cudaStream_t)stream;
    const dim3 grid((n + 7) / 8);
    switch (rows) {
#define TY_NEMO_LINEAR_CASE(M)                                                        \
    case M:                                                                           \
        k_nemo_linear_decode<M><<<grid, 256, 0, st>>>(                                \
            (const uint8_t *)xq, (const uint8_t *)xs, (const uint8_t *)wq,             \
            (const uint8_t *)ws, (bf16 *)out, n, k);                                  \
        break;
        TY_NEMO_LINEAR_CASE(1) TY_NEMO_LINEAR_CASE(2) TY_NEMO_LINEAR_CASE(3)
        TY_NEMO_LINEAR_CASE(4) TY_NEMO_LINEAR_CASE(5) TY_NEMO_LINEAR_CASE(6)
        TY_NEMO_LINEAR_CASE(7) TY_NEMO_LINEAR_CASE(8) TY_NEMO_LINEAR_CASE(9)
        TY_NEMO_LINEAR_CASE(10) TY_NEMO_LINEAR_CASE(11) TY_NEMO_LINEAR_CASE(12)
        TY_NEMO_LINEAR_CASE(13) TY_NEMO_LINEAR_CASE(14) TY_NEMO_LINEAR_CASE(15)
    default:
        k_nemo_linear_decode<16><<<grid, 256, 0, st>>>(
            (const uint8_t *)xq, (const uint8_t *)xs, (const uint8_t *)wq,
            (const uint8_t *)ws, (bf16 *)out, n, k);
        break;
#undef TY_NEMO_LINEAR_CASE
    }
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_router_topk(const float *logits, const float *bias, float *weights,
                                   int *indices, int T, int E, int top_k, float route_scale,
                                   void *stream) {
    if (T <= 0) return 0;
    if (E <= 0 || E > 512 || top_k <= 0 || top_k > E || top_k > 32) return -1;
    k_nemo_router_topk<<<T, 128, 0, (cudaStream_t)stream>>>(logits, bias, weights, indices, E,
                                                            top_k, route_scale);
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

extern "C" int ty_nemo_repack_w2_q(const void *src, void *dst, int experts, int n, int k,
                                   void *stream) {
    if (experts <= 0 || n <= 0 || k <= 0 || (k % 256) != 0 || (n % 128) != 0) return -1;
    const int num_bk8 = k >> 8;
    if ((n % 256) == 0) {
        const dim3 grid(num_bk8 * (n / 256), experts);
        k_nemo_repack_w2_q<256><<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const uint8_t *)src, (uint8_t *)dst, n, k);
    } else {
        const dim3 grid(num_bk8 * (n / 128), experts);
        k_nemo_repack_w2_q<128><<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const uint8_t *)src, (uint8_t *)dst, n, k);
    }
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_repack_w2_s(const void *src, void *dst, int experts, int n, int k,
                                   void *stream) {
    if (experts <= 0 || n <= 0 || k <= 0 || (k % 32) != 0 || (k >> 5) > 128 || (n % 128) != 0)
        return -1;
    if ((n % 256) == 0) {
        const dim3 grid(n / 256, experts);
        k_nemo_repack_w2_s<256><<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const uint8_t *)src, (uint8_t *)dst, n, k);
    } else {
        const dim3 grid(n / 128, experts);
        k_nemo_repack_w2_s<128><<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const uint8_t *)src, (uint8_t *)dst, n, k);
    }
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_experts_decode_w1(const void *xq, const void *xs, const void *table,
                                         const int *dst2src, const int *pair_token,
                                         const int *list, const int *used_count, void *out_q,
                                         void *out_s, void *act_mask, float *raw, int n, int k,
                                         int max_used, void *stream) {
    if (max_used <= 0 || n <= 0 || k <= 0 || (k % 32) != 0 || (n % 32) != 0) return -1;
    constexpr int RPB = 32;
    const dim3 grid((n + RPB - 1) / RPB, max_used);
    if (raw)
        k_nemo_experts_decode_w1<true, RPB><<<grid, RPB * 8, 0, (cudaStream_t)stream>>>(
            (const uint8_t *)xq, (const uint8_t *)xs, (const ExpertPtrs *)table, dst2src,
            pair_token, list, used_count, (uint8_t *)out_q, (uint8_t *)out_s, (uint32_t *)act_mask,
            raw, n, k, max_used);
    else
        k_nemo_experts_decode_w1<false, RPB><<<grid, RPB * 8, 0, (cudaStream_t)stream>>>(
            (const uint8_t *)xq, (const uint8_t *)xs, (const ExpertPtrs *)table, dst2src,
            pair_token, list, used_count, (uint8_t *)out_q, (uint8_t *)out_s, (uint32_t *)act_mask,
            raw, n, k, max_used);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_experts_decode_w2(const void *mid_q, const void *mid_s,
                                         const void *act_mask, const void *table,
                                         const int *dst2src, const int *list,
                                         const int *used_count, float *out, int n, int k,
                                         int max_used, int max_cnt, int split_k, void *stream) {
    if (max_used <= 0 || n <= 0 || k <= 0 || (k % 32) != 0 || (n % 32) != 0 || split_k <= 0)
        return -1;
    if (act_mask && (n % 128) == 0 && (k >> 5) <= 128 && split_k == 4) {
        auto launch = [&](auto sn_tag) {
            constexpr int SN = decltype(sn_tag)::value;
            const dim3 grid((n / SN) * split_k, max_used);
            k_nemo_experts_decode_w2_sparse<SN, 1, 1><<<grid, SN, 0, (cudaStream_t)stream>>>(
                (const uint8_t *)mid_q, (const uint8_t *)mid_s, (const uint32_t *)act_mask,
                (const ExpertPtrs *)table, dst2src, list, used_count, out, n, k, max_used,
                split_k);
            if (max_cnt > 1) {
                k_nemo_experts_decode_w2_sparse<SN, 2, 4><<<grid, SN, 0, (cudaStream_t)stream>>>(
                    (const uint8_t *)mid_q, (const uint8_t *)mid_s, (const uint32_t *)act_mask,
                    (const ExpertPtrs *)table, dst2src, list, used_count, out, n, k, max_used,
                    split_k);
            }
            if (max_cnt > 4) {
                k_nemo_experts_decode_w2_sparse<SN, 5, nemo::MaxDecodeRows>
                    <<<grid, SN, 0, (cudaStream_t)stream>>>(
                        (const uint8_t *)mid_q, (const uint8_t *)mid_s,
                        (const uint32_t *)act_mask, (const ExpertPtrs *)table, dst2src, list,
                        used_count, out, n, k, max_used, split_k);
            }
        };
        if ((n % 256) == 0) launch(std::integral_constant<int, 256>{});
        else launch(std::integral_constant<int, 128>{});
        return (int)cudaGetLastError();
    }
    if (split_k != 1) return -1;
    constexpr int RPB = 32;
    const dim3 grid((n + RPB - 1) / RPB, max_used);
    k_nemo_experts_decode_w2<RPB><<<grid, RPB * 8, 0, (cudaStream_t)stream>>>(
        (const uint8_t *)mid_q, (const uint8_t *)mid_s, (const ExpertPtrs *)table, dst2src, list,
        used_count, out, n, k, max_used);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_moe_combine_norm(const float *y2, const int *src2dst,
                                        const float *topk_w, const void *norm_w,
                                        float *latent_sum, void *normed, int rows, int topk,
                                        int latent, int split_k, void *stream) {
    if (rows <= 0) return 0;
    if (topk <= 0 || latent <= 0 || split_k <= 0) return -1;
    k_nemo_moe_combine_norm<<<rows, 256, 0, (cudaStream_t)stream>>>(
        y2, src2dst, topk_w, (const bf16 *)norm_w, latent_sum, (bf16 *)normed, rows, topk,
        latent, split_k);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_decode_group(const int *topk_ids, int *dst2src, int *pair_token,
                                    int *list, int *used_count, int rows, int topk,
                                    int experts, void *stream) {
    if (rows <= 0 || rows > TY_ROW_INVARIANT_MAX_T || topk <= 0 || experts <= 0 ||
        experts > 1024 || (long long)rows * topk > 65535)
        return -1;
    k_nemo_decode_group<<<1, 256, 0, (cudaStream_t)stream>>>(
        topk_ids, dst2src, pair_token, list, used_count, rows * topk, topk, experts);
    return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Draft-only 4-bit copy of the BF16 output head, with GPU top-k, exact
// rescore of the candidates and confidence.  Each row's arithmetic is
// independent of how many rows are drafted together.
// ---------------------------------------------------------------------------
namespace {

constexpr int NemoHeadK = 64;
constexpr int NemoHeadChunks = 64;
constexpr int NemoHeadChunkMax = 4096;

__device__ __forceinline__ bool nemo_head_better(float v, int i, float bv, int bi) {
    if (i == INT_MAX) return false;
    if (bi == INT_MAX) return true;
    if (isnan(v)) return false;
    if (isnan(bv)) return true;
    return v > bv || (v == bv && i < bi);
}

// One block quantises 8 rows (one warp each) to signed 4-bit nibbles in
// blocks of 64 along K, with an fp32 scale per block.
__global__ __launch_bounds__(256)
void k_nemo_head_quantize(const bf16 *__restrict__ w, uint8_t *__restrict__ q,
                          float *__restrict__ s, int n, int k) {
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= n) return;
    int nb = k >> 6;
    const bf16 *wr = w + (size_t)row * k;
    uint8_t *qr = q + (size_t)row * (k >> 1);
    float *sr = s + (size_t)row * nb;
    for (int b = 0; b < nb; ++b) {
        int idx = b * 64 + 2 * lane;
        float v0 = ty_to_f(wr[idx]);
        float v1 = ty_to_f(wr[idx + 1]);
        float amax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float sc = amax / 7.0f;
        int q0 = sc > 0.f ? (int)rintf(v0 / sc) : 0;
        int q1 = sc > 0.f ? (int)rintf(v1 / sc) : 0;
        q0 = max(-7, min(7, q0));
        q1 = max(-7, min(7, q1));
        qr[b * 32 + lane] = (uint8_t)((q0 + 7) | ((q1 + 7) << 4));
        if (lane == 0) sr[b] = sc;
    }
}

template <int R>
__global__ __launch_bounds__(256)
void k_nemo_head_score(const bf16 *__restrict__ x, const uint8_t *__restrict__ q,
                       const float *__restrict__ s, float *__restrict__ logits, int cols,
                       int h) {
    extern __shared__ __align__(16) unsigned char smem[];
    bf16 *sh = (bf16 *)smem;
    int total = R * h;
    if ((((uintptr_t)x) & 15) == 0 && (total & 7) == 0) {
        const uint4 *src = (const uint4 *)x;
        uint4 *dst = (uint4 *)sh;
        int vecs = total >> 3;
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) dst[i] = src[i];
    } else {
        for (int i = threadIdx.x; i < total; i += blockDim.x) sh[i] = x[i];
    }
    __syncthreads();
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nb = h >> 6;
    int nchunks = (nb + 3) >> 2;
    int col = blockIdx.x * 8 + warp;
    if (col >= cols) return;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int ch = 0; ch < nchunks; ++ch) {
        int b0 = ch * 4;
        int active = min(4, nb - b0);
        bool active_lane = lane < active * 8;
        int hbase = ch * 256 + lane * 8;
        uint4 hv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (active_lane)
                hv[r] = *reinterpret_cast<const uint4 *>(sh + r * h + hbase);
            else
                hv[r] = make_uint4(0, 0, 0, 0);
        }
        int block_idx = b0 + (lane >> 3);
        int qoff = ch * 128 + lane * 4;
        const uint8_t *qr = q + (size_t)col * (h >> 1);
        const float *sr = s + (size_t)col * nb;
        uint32_t wp = 0;
        float sc = 0.f;
        if (active_lane) {
            wp = __ldg(reinterpret_cast<const uint32_t *>(qr + qoff));
            sc = __ldg(sr + block_idx);
        }
        float wv[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int by = (wp >> (8 * j)) & 255;
            wv[2 * j] = (float)((by & 15) - 7) * sc;
            wv[2 * j + 1] = (float)((by >> 4) - 7) * sc;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float2 h0 = bf2(hv[r].x);
            float2 h1 = bf2(hv[r].y);
            float2 h2 = bf2(hv[r].z);
            float2 h3 = bf2(hv[r].w);
            float a = acc[r];
            a = fmaf(wv[0], h0.x, a);
            a = fmaf(wv[1], h0.y, a);
            a = fmaf(wv[2], h1.x, a);
            a = fmaf(wv[3], h1.y, a);
            a = fmaf(wv[4], h2.x, a);
            a = fmaf(wv[5], h2.y, a);
            a = fmaf(wv[6], h3.x, a);
            a = fmaf(wv[7], h3.y, a);
            acc[r] = a;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) logits[(size_t)r * cols + col] = v;
    }
}

template <int R>
static int launch_head_score(const bf16 *x, const uint8_t *q, const float *s, float *logits,
                             int cols, int h, cudaStream_t st) {
    size_t smem = (size_t)R * (size_t)h * 2;
    if (smem > 48 * 1024) {
        cudaError_t e = cudaFuncSetAttribute(k_nemo_head_score<R>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             (int)smem);
        if (e != cudaSuccess) return (int)e;
    }
    int blocks = (cols + 7) / 8;
    k_nemo_head_score<R><<<blocks, 256, smem, st>>>(x, q, s, logits, cols, h);
    return (int)cudaGetLastError();
}

#define NEMO_SORT_DESC(A, B)                                                                 \
    if (nemo_head_better(lv[B], li[B], lv[A], li[A])) {                                       \
        float _tv = lv[A];                                                                     \
        int _ti = li[A];                                                                       \
        lv[A] = lv[B];                                                                         \
        li[A] = li[B];                                                                         \
        lv[B] = _tv;                                                                           \
        li[B] = _ti;                                                                           \
    }
#define NEMO_SORT_ASC(A, B)                                                                  \
    if (nemo_head_better(lv[A], li[A], lv[B], li[B])) {                                       \
        float _tv = lv[A];                                                                     \
        int _ti = li[A];                                                                       \
        lv[A] = lv[B];                                                                         \
        li[A] = li[B];                                                                         \
        lv[B] = _tv;                                                                           \
        li[B] = _ti;                                                                           \
    }

// The per-chunk parallel top-K: each thread sorts its (at most 16) chunk
// entries with a fixed bitonic network, then 64 rounds pick the chunk's
// descending top-64 from the 256 sorted heads.  Because the lists live
// transposed ([rank][thread]) a lane's dynamic head read is conflict-free.
__global__ __launch_bounds__(256)
void k_nemo_head_topk_part(const float *__restrict__ logits, float *__restrict__ part_v,
                           int *__restrict__ part_i, float *__restrict__ part_m,
                           float *__restrict__ part_s, int rows, int cols) {
    int row = blockIdx.y;
    int ch = blockIdx.x;
    if (row >= rows || ch >= NemoHeadChunks) return;
    int per = (cols + NemoHeadChunks - 1) / NemoHeadChunks;
    int c0 = ch * per;
    int c1 = min(cols, c0 + per);
    int n = max(0, c1 - c0);
    constexpr int L = 16;
    __shared__ float sv[L * 256];
    __shared__ int si[L * 256];
    __shared__ float rv[8];
    __shared__ float rs[8];
    __shared__ int ri[8];
    __shared__ int rt[8];
    __shared__ int winner_thread;
    const float *lr = logits + (size_t)row * cols;
    int tid = threadIdx.x;
    float lv[L];
    int li[L];
    float lm = -INFINITY;
    float ls = 0.f;
#pragma unroll
    for (int j = 0; j < L; ++j) {
        int t = tid + j * 256;
        float v = -INFINITY;
        int id = INT_MAX;
        if (t < n) {
            v = lr[c0 + t];
            id = c0 + t;
            if (!isnan(v)) {
                if (v > lm) {
                    ls = (lm == -INFINITY) ? 1.f : (ls * __expf(lm - v) + 1.f);
                    lm = v;
                } else if (v == lm) {
                    if (v > -INFINITY) ls += 1.f;
                } else if (v > -INFINITY) {
                    ls += __expf(v - lm);
                }
            }
        }
        lv[j] = v;
        li[j] = id;
    }
    NEMO_SORT_DESC(0, 1);
    NEMO_SORT_ASC(2, 3);
    NEMO_SORT_DESC(4, 5);
    NEMO_SORT_ASC(6, 7);
    NEMO_SORT_DESC(8, 9);
    NEMO_SORT_ASC(10, 11);
    NEMO_SORT_DESC(12, 13);
    NEMO_SORT_ASC(14, 15);
    NEMO_SORT_DESC(0, 2);
    NEMO_SORT_DESC(1, 3);
    NEMO_SORT_ASC(4, 6);
    NEMO_SORT_ASC(5, 7);
    NEMO_SORT_DESC(8, 10);
    NEMO_SORT_DESC(9, 11);
    NEMO_SORT_ASC(12, 14);
    NEMO_SORT_ASC(13, 15);
    NEMO_SORT_DESC(0, 1);
    NEMO_SORT_DESC(2, 3);
    NEMO_SORT_ASC(4, 5);
    NEMO_SORT_ASC(6, 7);
    NEMO_SORT_DESC(8, 9);
    NEMO_SORT_DESC(10, 11);
    NEMO_SORT_ASC(12, 13);
    NEMO_SORT_ASC(14, 15);
    NEMO_SORT_DESC(0, 4);
    NEMO_SORT_DESC(1, 5);
    NEMO_SORT_DESC(2, 6);
    NEMO_SORT_DESC(3, 7);
    NEMO_SORT_ASC(8, 12);
    NEMO_SORT_ASC(9, 13);
    NEMO_SORT_ASC(10, 14);
    NEMO_SORT_ASC(11, 15);
    NEMO_SORT_DESC(0, 2);
    NEMO_SORT_DESC(1, 3);
    NEMO_SORT_DESC(4, 6);
    NEMO_SORT_DESC(5, 7);
    NEMO_SORT_ASC(8, 10);
    NEMO_SORT_ASC(9, 11);
    NEMO_SORT_ASC(12, 14);
    NEMO_SORT_ASC(13, 15);
    NEMO_SORT_DESC(0, 1);
    NEMO_SORT_DESC(2, 3);
    NEMO_SORT_DESC(4, 5);
    NEMO_SORT_DESC(6, 7);
    NEMO_SORT_ASC(8, 9);
    NEMO_SORT_ASC(10, 11);
    NEMO_SORT_ASC(12, 13);
    NEMO_SORT_ASC(14, 15);
    NEMO_SORT_DESC(0, 8);
    NEMO_SORT_DESC(1, 9);
    NEMO_SORT_DESC(2, 10);
    NEMO_SORT_DESC(3, 11);
    NEMO_SORT_DESC(4, 12);
    NEMO_SORT_DESC(5, 13);
    NEMO_SORT_DESC(6, 14);
    NEMO_SORT_DESC(7, 15);
    NEMO_SORT_DESC(0, 4);
    NEMO_SORT_DESC(1, 5);
    NEMO_SORT_DESC(2, 6);
    NEMO_SORT_DESC(3, 7);
    NEMO_SORT_DESC(8, 12);
    NEMO_SORT_DESC(9, 13);
    NEMO_SORT_DESC(10, 14);
    NEMO_SORT_DESC(11, 15);
    NEMO_SORT_DESC(0, 2);
    NEMO_SORT_DESC(1, 3);
    NEMO_SORT_DESC(4, 6);
    NEMO_SORT_DESC(5, 7);
    NEMO_SORT_DESC(8, 10);
    NEMO_SORT_DESC(9, 11);
    NEMO_SORT_DESC(12, 14);
    NEMO_SORT_DESC(13, 15);
    NEMO_SORT_DESC(0, 1);
    NEMO_SORT_DESC(2, 3);
    NEMO_SORT_DESC(4, 5);
    NEMO_SORT_DESC(6, 7);
    NEMO_SORT_DESC(8, 9);
    NEMO_SORT_DESC(10, 11);
    NEMO_SORT_DESC(12, 13);
    NEMO_SORT_DESC(14, 15);
#pragma unroll
    for (int j = 0; j < L; ++j) {
        sv[j * 256 + tid] = lv[j];
        si[j * 256 + tid] = li[j];
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    float lm_local = lm;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, o));
    if (lane == 0) rv[warp] = lm;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? rv[lane] : -INFINITY;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) rv[0] = v;
    }
    __syncthreads();
    float gm = rv[0];
    if (gm > -INFINITY && lm_local > -INFINITY && gm != lm_local)
        ls *= __expf(lm_local - gm);
    else if (gm == -INFINITY || lm_local == -INFINITY)
        ls = 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o);
    if (lane == 0) rs[warp] = ls;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? rs[lane] : 0.f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) rs[0] = v;
    }
    __syncthreads();
    if (tid == 0) {
        size_t o = (size_t)row * NemoHeadChunks + ch;
        part_m[o] = gm;
        part_s[o] = (gm > -INFINITY) ? rs[0] : 0.f;
    }
    int ptr = 0;
    for (int k = 0; k < NemoHeadK; ++k) {
        float bv = -INFINITY;
        int bi = INT_MAX;
        int bt = -1;
        if (ptr < L) {
            bv = sv[ptr * 256 + tid];
            bi = si[ptr * 256 + tid];
            if (bi == INT_MAX) bv = -INFINITY;
            else bt = tid;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            int ot = __shfl_xor_sync(0xffffffffu, bt, o);
            if (nemo_head_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
                bt = ot;
            }
        }
        if (lane == 0) {
            rv[warp] = bv;
            ri[warp] = bi;
            rt[warp] = bt;
        }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? rv[lane] : -INFINITY;
            int i = (lane < 8) ? ri[lane] : INT_MAX;
            int t = (lane < 8) ? rt[lane] : -1;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, o);
                int oi = __shfl_xor_sync(0xffffffffu, i, o);
                int ot = __shfl_xor_sync(0xffffffffu, t, o);
                if (nemo_head_better(ov, oi, v, i)) {
                    v = ov;
                    i = oi;
                    t = ot;
                }
            }
            if (lane == 0) {
                size_t o = ((size_t)row * NemoHeadChunks + ch) * NemoHeadK + k;
                part_v[o] = (i == INT_MAX) ? -INFINITY : v;
                part_i[o] = (i == INT_MAX) ? -1 : i;
                winner_thread = (i == INT_MAX) ? -1 : t;
            }
        }
        __syncthreads();
        if (tid == winner_thread) ++ptr;
    }
}
#undef NEMO_SORT_DESC
#undef NEMO_SORT_ASC

__global__ __launch_bounds__(32)
void k_nemo_head_topk_final(const float *__restrict__ part_v, const int *__restrict__ part_i,
                            const float *__restrict__ part_m, const float *__restrict__ part_s,
                            int *__restrict__ cand_i, float *__restrict__ cand_v,
                            float *__restrict__ sm_m, float *__restrict__ sm_s, int rows,
                            int cols) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int lane = threadIdx.x;
    int kk = min(NemoHeadK, cols);
    int pos0 = 0, pos1 = 0;
#pragma unroll
    for (int k = 0; k < NemoHeadK; ++k) {
        float v0 = -INFINITY, v1 = -INFINITY;
        int i0 = -1, i1 = -1;
        if (k < kk && pos0 < NemoHeadK) {
            size_t o = ((size_t)row * NemoHeadChunks + lane) * NemoHeadK + pos0;
            if (part_i[o] >= 0) {
                v0 = part_v[o];
                i0 = part_i[o];
            }
        }
        if (k < kk && pos1 < NemoHeadK) {
            size_t o = ((size_t)row * NemoHeadChunks + lane + 32) * NemoHeadK + pos1;
            if (part_i[o] >= 0) {
                v1 = part_v[o];
                i1 = part_i[o];
            }
        }
        float bv = v0;
        int bi = i0;
        if (nemo_head_better(v1, i1, bv, bi)) {
            bv = v1;
            bi = i1;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (nemo_head_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        // Each lane has the same winner; find which lane/chunk owns it.
        int owner = -1;
        if (bi >= 0) {
            if (i0 == bi) owner = lane;
            if (i1 == bi) owner = lane + 32;
        }
        unsigned mask = __ballot_sync(0xffffffffu, owner >= 0);
        int winner_lane = mask ? (__ffs(mask) - 1) : 0;
        int winning_chunk = __shfl_sync(0xffffffffu, owner, winner_lane);
        if (lane == 0) {
            size_t o = (size_t)row * NemoHeadK + k;
            if (k < kk && bi >= 0) {
                cand_i[o] = bi;
                cand_v[o] = bv;
            } else {
                cand_i[o] = -1;
                cand_v[o] = -INFINITY;
            }
        }
        if (winning_chunk == lane)
            ++pos0;
        else if (winning_chunk == lane + 32)
            ++pos1;
    }
    // Combine the chunk online softmax stats.
    float m0 = part_m[(size_t)row * NemoHeadChunks + lane];
    float m1 = part_m[(size_t)row * NemoHeadChunks + lane + 32];
    float s0 = part_s[(size_t)row * NemoHeadChunks + lane];
    float s1 = part_s[(size_t)row * NemoHeadChunks + lane + 32];
    float gm = fmaxf(m0, m1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, o));
    double z = 0.0;
    if (gm > -INFINITY) {
        if (!isnan(m0) && m0 > -INFINITY) z += (double)s0 * exp((double)m0 - (double)gm);
        if (!isnan(m1) && m1 > -INFINITY) z += (double)s1 * exp((double)m1 - (double)gm);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        z += __shfl_xor_sync(0xffffffffu, z, o);
    if (lane == 0) {
        sm_m[row] = gm;
        sm_s[row] = (float)z;
    }
}

__device__ __forceinline__ float nemo_head_dot(const bf16 *x, const bf16 *w, int h, int lane,
                                               int ks) {
    if ((h & 7) == 0) {
        int chunks = h >> 3;
        const uint4 *xv = (const uint4 *)x;
        const uint4 *wv = (const uint4 *)w;
        if (ks <= 1) {
            float acc = 0.f;
            for (int c = lane; c < chunks; c += 32)
                acc = dot8(acc, __ldg(wv + c), __ldg(xv + c));
            return ty_warp_sum(acc);
        }
        int per = (chunks + 1) / 2;
        float a0 = 0.f, a1 = 0.f;
        for (int c = lane; c < per && c < chunks; c += 32)
            a0 = dot8(a0, __ldg(wv + c), __ldg(xv + c));
        for (int c = per + lane; c < chunks; c += 32)
            a1 = dot8(a1, __ldg(wv + c), __ldg(xv + c));
        return ty_warp_sum(a0) + ty_warp_sum(a1);
    }
    float acc = 0.f;
    for (int d = lane; d < h; d += 32) acc = fmaf(ty_to_f(x[d]), ty_to_f(w[d]), acc);
    return ty_warp_sum(acc);
}

__global__ __launch_bounds__(256)
void k_nemo_head_rescore(const bf16 *__restrict__ x, const bf16 *__restrict__ w,
                         const int *__restrict__ cand_i, float *__restrict__ cand_scores,
                         int rows, int cols, int h) {
    int row = blockIdx.y;
    int j = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows || j >= NemoHeadK) return;
    int id = cand_i[(size_t)row * NemoHeadK + j];
    float val = -INFINITY;
    if (id >= 0) {
        int ks = (cols >= 3072) ? 1 : 2;
        const bf16 *xr = x + (size_t)row * h;
        const bf16 *wr = w + (size_t)id * h;
        val = nemo_head_dot(xr, wr, h, lane, ks);
    }
    if (lane == 0) cand_scores[(size_t)row * NemoHeadK + j] = val;
}

__global__ __launch_bounds__(32)
void k_nemo_head_finalize(const int *__restrict__ cand_i, const float *__restrict__ cand_v,
                          const float *__restrict__ cand_scores, const float *__restrict__ sm_m,
                          const float *__restrict__ sm_s, int *__restrict__ out_tok,
                          float *__restrict__ out_prob, int *__restrict__ out_alt_tok,
                          float *__restrict__ out_alt_prob, int rows) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int lane = threadIdx.x;
    float best = -INFINITY;
    int best_id = -1;
    float ex0 = -INFINITY, ex1 = -INFINITY;
    int id0 = -1, id1 = -1;
    {
        int j = lane;
        id0 = cand_i[(size_t)row * NemoHeadK + j];
        if (id0 >= 0) {
            ex0 = cand_scores[(size_t)row * NemoHeadK + j];
            if (!isnan(ex0)) {
                best = ex0;
                best_id = id0;
            }
        }
        j = lane + 32;
        id1 = cand_i[(size_t)row * NemoHeadK + j];
        if (id1 >= 0) {
            ex1 = cand_scores[(size_t)row * NemoHeadK + j];
            if (!isnan(ex1)) {
                if (best_id < 0 || ex1 > best || (ex1 == best && id1 < best_id)) {
                    best = ex1;
                    best_id = id1;
                }
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best, o);
        int oi = __shfl_xor_sync(0xffffffffu, best_id, o);
        if (oi >= 0 && (best_id < 0 || ov > best || (ov == best && oi < best_id))) {
            best = ov;
            best_id = oi;
        }
    }
    if (best_id < 0) {
        if (lane == 0) {
            out_tok[row] = 0;
            out_prob[row] = 0.f;
            if (out_alt_tok) out_alt_tok[row] = -1;
            if (out_alt_prob) out_alt_prob[row] = 0.f;
        }
        return;
    }
    float sec = -INFINITY;
    int sec_id = -1;
    const bool want_alt = out_alt_tok != nullptr || out_alt_prob != nullptr;
    if (want_alt) {
        const int ids[2] = {id0, id1};
        const float vs[2] = {ex0, ex1};
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int id = ids[p];
            const float v = vs[p];
            if (id < 0 || id == best_id || isnan(v)) continue;
            if (sec_id < 0 || v > sec || (v == sec && id < sec_id)) {
                sec = v;
                sec_id = id;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, sec, o);
            const int oi = __shfl_xor_sync(0xffffffffu, sec_id, o);
            if (oi >= 0 && (sec_id < 0 || ov > sec || (ov == sec && oi < sec_id))) {
                sec = ov;
                sec_id = oi;
            }
        }
    }
    float ma = sm_m[row];
    float M = ma;
    if (id0 >= 0 && !isnan(ex0) && ex0 > M) M = ex0;
    if (id1 >= 0 && !isnan(ex1) && ex1 > M) M = ex1;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    double zlane = 0.0;
    if (lane == 0 && ma > -INFINITY && !isnan(ma))
        zlane += (double)sm_s[row] * exp((double)ma - (double)M);
    for (int p = 0; p < 2; ++p) {
        int j = lane + p * 32;
        int id = p == 0 ? id0 : id1;
        float v = p == 0 ? ex0 : ex1;
        if (id < 0) continue;
        if (!isnan(v)) zlane += exp((double)v - (double)M);
        float a = cand_v[(size_t)row * NemoHeadK + j];
        if (!isnan(a) && a > -INFINITY) zlane -= exp((double)a - (double)M);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        zlane += __shfl_xor_sync(0xffffffffu, zlane, o);
    if (lane == 0) {
        double p = 0.0;
        if (zlane > 0.0 && isfinite(zlane))
            p = exp((double)best - (double)M) / zlane;
        if (p < 0.0) p = 0.0;
        if (p > 1.0) p = 1.0;
        out_tok[row] = best_id;
        out_prob[row] = (float)p;
        if (out_alt_tok) out_alt_tok[row] = sec_id;
        if (out_alt_prob) {
            double p2 = 0.0;
            if (sec_id >= 0 && zlane > 0.0 && isfinite(zlane))
                p2 = exp((double)sec - (double)M) / zlane;
            if (p2 < 0.0) p2 = 0.0;
            if (p2 > 1.0) p2 = 1.0;
            out_alt_prob[row] = (float)p2;
        }
    }
}

} // namespace

extern "C" int ty_nemo_head_quantize(const void *w, void *q, void *s, int n, int k,
                                     void *stream) {
    if (n <= 0 || k <= 0 || (k % 64) != 0) return -1;
    int blocks = (n + 7) / 8;
    k_nemo_head_quantize<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (const bf16 *)w, (uint8_t *)q, (float *)s, n, k);
    return (int)cudaGetLastError();
}

__global__ __launch_bounds__(256)
void k_nemo_head_svd_quant_u(const float *__restrict__ u_f32, uint8_t *__restrict__ u_fp8,
                             float *__restrict__ u_scale, int rows, int rank) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const float *src = u_f32 + (size_t)row * rank;
    uint8_t *dst = u_fp8 + (size_t)row * rank;
    float amax = 0.f;
    for (int i = lane; i < rank; i += 32) amax = fmaxf(amax, fabsf(src[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc = fmaxf(amax * (1.f / 448.f), 1e-12f);
    const float inv = 1.f / sc;
    if (lane == 0) u_scale[row] = sc;
    for (int i = lane * 2; i < rank; i += 64) {
        const float a = fminf(fmaxf(src[i] * inv, -448.f), 448.f);
        const float b = fminf(fmaxf(src[i + 1] * inv, -448.f), 448.f);
        *reinterpret_cast<uint16_t *>(dst + i) = nemo::e4m3x2(a, b);
    }
}

__global__ __launch_bounds__(256)
void k_nemo_head_svd_project(const bf16 *__restrict__ x, const bf16 *__restrict__ v_r,
                             float *__restrict__ h_proj, int rows, int rank, int hidden) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    const int row = blockIdx.y;
    if (r >= rank || row >= rows) return;
    const uint4 *xv = reinterpret_cast<const uint4 *>(x + (size_t)row * hidden);
    const uint4 *vv = reinterpret_cast<const uint4 *>(v_r + (size_t)r * hidden);
    const int nvec = hidden >> 3;
    float acc = 0.f;
    for (int i = lane; i < nvec; i += 32) {
        const uint4 a = xv[i];
        const uint4 b = vv[i];
        const float2 a0 = bf2(a.x), b0 = bf2(b.x);
        const float2 a1 = bf2(a.y), b1 = bf2(b.y);
        const float2 a2 = bf2(a.z), b2 = bf2(b.z);
        const float2 a3 = bf2(a.w), b3 = bf2(b.w);
        acc = fmaf(a0.x, b0.x, acc);
        acc = fmaf(a0.y, b0.y, acc);
        acc = fmaf(a1.x, b1.x, acc);
        acc = fmaf(a1.y, b1.y, acc);
        acc = fmaf(a2.x, b2.x, acc);
        acc = fmaf(a2.y, b2.y, acc);
        acc = fmaf(a3.x, b3.x, acc);
        acc = fmaf(a3.y, b3.y, acc);
    }
    const float sum = ty_warp_sum(acc);
    if (lane == 0) h_proj[(size_t)row * rank + r] = sum;
}

template <int R>
__global__ __launch_bounds__(256)
void k_nemo_head_svd_score(const float *__restrict__ h_proj, const uint8_t *__restrict__ u_fp8,
                           const float *__restrict__ u_scale, float *__restrict__ logits,
                           int cols, int rank) {
    extern __shared__ __align__(16) float s_h[];
    const int total = R * rank;
    for (int i = threadIdx.x; i < total; i += blockDim.x) s_h[i] = h_proj[i];
    __syncthreads();

    // 16 threads per vocab row -> 16 rows per 256-thread block.
    // Each thread loads 16 B (16 FP8 weights) per iteration -> 256 B coalesced per half-warp.
    const int sub = threadIdx.x >> 4;   // 0..15
    const int slane = threadIdx.x & 15; // 0..15
    const int col = blockIdx.x * 16 + sub;
    if (col >= cols) return;

    const uint8_t *ur = u_fp8 + (size_t)col * rank;
    const float sc = __ldg(u_scale + col);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;

    for (int base = slane * 16; base < rank; base += 256) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(ur + base));
        const uint16_t *wp = reinterpret_cast<const uint16_t *>(&wv);
        float wf[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f2 = nemo::fp8x2_to_f32(wp[j]);
            wf[2 * j] = f2.x;
            wf[2 * j + 1] = f2.y;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float *hr = s_h + r * rank + base;
            float a = acc[r];
#pragma unroll
            for (int j = 0; j < 16; ++j) a = fmaf(wf[j], hr[j], a);
            acc[r] = a;
        }
    }

    const unsigned half_mask = (sub & 1) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(half_mask, v, o);
        if (slane == 0) logits[(size_t)r * cols + col] = v * sc;
    }
}

template <int R>
static int launch_head_svd_score(const float *h_proj, const uint8_t *u_fp8, const float *u_scale,
                                 float *logits, int cols, int rank, cudaStream_t st) {
    const size_t smem = (size_t)R * (size_t)rank * sizeof(float);
    const int blocks = (cols + 15) / 16;
    k_nemo_head_svd_score<R><<<blocks, 256, smem, st>>>(h_proj, u_fp8, u_scale, logits, cols, rank);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_head_svd_quant_u(const float *u_f32, void *u_fp8, float *u_scale, int rows,
                                        int rank, void *stream) {
    if (rows <= 0 || rank <= 0 || (rank & 15) != 0) return -1;
    const int blocks = (rows + 7) / 8;
    k_nemo_head_svd_quant_u<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        u_f32, (uint8_t *)u_fp8, u_scale, rows, rank);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_head_svd_project(const void *x, const void *v_r, float *h_proj, int rows,
                                        int rank, int hidden, void *stream) {
    if (rows <= 0 || rank <= 0 || hidden <= 0 || (hidden & 7) != 0) return -1;
    const dim3 grid((rank + 7) / 8, rows);
    k_nemo_head_svd_project<<<grid, 256, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, (const bf16 *)v_r, h_proj, rows, rank, hidden);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_head_svd_score(const float *h_proj, const void *u_fp8, const float *u_scale,
                                      float *logits, int rows, int cols, int rank, void *stream) {
    if (rows <= 0 || rows > 16 || cols <= 0 || rank <= 0 || (rank & 15) != 0) return -1;
    auto st = (cudaStream_t)stream;
    const uint8_t *up = (const uint8_t *)u_fp8;
    switch (rows) {
        case 1: return launch_head_svd_score<1>(h_proj, up, u_scale, logits, cols, rank, st);
        case 2: return launch_head_svd_score<2>(h_proj, up, u_scale, logits, cols, rank, st);
        case 3: return launch_head_svd_score<3>(h_proj, up, u_scale, logits, cols, rank, st);
        case 4: return launch_head_svd_score<4>(h_proj, up, u_scale, logits, cols, rank, st);
        case 5: return launch_head_svd_score<5>(h_proj, up, u_scale, logits, cols, rank, st);
        case 6: return launch_head_svd_score<6>(h_proj, up, u_scale, logits, cols, rank, st);
        case 7: return launch_head_svd_score<7>(h_proj, up, u_scale, logits, cols, rank, st);
        case 8: return launch_head_svd_score<8>(h_proj, up, u_scale, logits, cols, rank, st);
        case 9: return launch_head_svd_score<9>(h_proj, up, u_scale, logits, cols, rank, st);
        case 10: return launch_head_svd_score<10>(h_proj, up, u_scale, logits, cols, rank, st);
        case 11: return launch_head_svd_score<11>(h_proj, up, u_scale, logits, cols, rank, st);
        case 12: return launch_head_svd_score<12>(h_proj, up, u_scale, logits, cols, rank, st);
        case 13: return launch_head_svd_score<13>(h_proj, up, u_scale, logits, cols, rank, st);
        case 14: return launch_head_svd_score<14>(h_proj, up, u_scale, logits, cols, rank, st);
        case 15: return launch_head_svd_score<15>(h_proj, up, u_scale, logits, cols, rank, st);
        case 16: return launch_head_svd_score<16>(h_proj, up, u_scale, logits, cols, rank, st);
        default: return -1;
    }
}

extern "C" int ty_nemo_head_score(const void *x, const void *q, const void *s, float *logits,
                                  int rows, int cols, int k, void *stream) {
    if (rows <= 0 || rows > nemo::MaxDecodeRows || cols <= 0 || k <= 0 || (k % 64) != 0)
        return -1;
    cudaStream_t st = (cudaStream_t)stream;
#define TY_NEMO_SCORE_CASE(R)                                                                  \
    case R:                                                                                    \
        return launch_head_score<R>((const bf16 *)x, (const uint8_t *)q, (const float *)s,     \
                                    logits, cols, k, st);
    switch (rows) {
        TY_NEMO_SCORE_CASE(1)
        TY_NEMO_SCORE_CASE(2)
        TY_NEMO_SCORE_CASE(3)
        TY_NEMO_SCORE_CASE(4)
        TY_NEMO_SCORE_CASE(5)
        TY_NEMO_SCORE_CASE(6)
        TY_NEMO_SCORE_CASE(7)
        TY_NEMO_SCORE_CASE(8)
        TY_NEMO_SCORE_CASE(9)
        TY_NEMO_SCORE_CASE(10)
        TY_NEMO_SCORE_CASE(11)
        TY_NEMO_SCORE_CASE(12)
        TY_NEMO_SCORE_CASE(13)
        TY_NEMO_SCORE_CASE(14)
        TY_NEMO_SCORE_CASE(15)
        TY_NEMO_SCORE_CASE(16)
        default: return -1;
    }
#undef TY_NEMO_SCORE_CASE
}

extern "C" int ty_nemo_head_topk(const float *logits, float *part_v, int *part_i, float *part_m,
                                 float *part_s, int *cand_i, float *cand_v, float *sm_m,
                                 float *sm_s, int rows, int cols, void *stream) {
    if (rows <= 0 || rows > nemo::MaxDecodeRows || cols <= 0) return -1;
    int per = (cols + NemoHeadChunks - 1) / NemoHeadChunks;
    if (per > NemoHeadChunkMax) return -1;
    cudaStream_t st = (cudaStream_t)stream;
    dim3 grid(NemoHeadChunks, rows);
    k_nemo_head_topk_part<<<grid, 256, 0, st>>>(logits, part_v, part_i, part_m, part_s, rows, cols);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    k_nemo_head_topk_final<<<rows, 32, 0, st>>>(part_v, part_i, part_m, part_s, cand_i, cand_v,
                                                sm_m, sm_s, rows, cols);
    return (int)cudaGetLastError();
}

// Multi-block 11-bit (2048-bin) global histogram top-K shortlist:
//   Pass 1 (64 blocks/row): per-chunk softmax stats + 2048-bin global histogram of top 11 bits.
//   Pass 2 (1 block/row):   scan 2048 bins to find threshold bin where cumulative count >= k_short.
//   Pass 3 (64 blocks/row): gather all entries with bin > thresh (plus bin == thresh up to k_short).
constexpr int kSvdHistBins = 2048;
constexpr int kSvdHistStride = 2056; // 2048 bins + [thresh, wcnt, rem_eq, exact_flag]

__device__ __forceinline__ uint32_t svd_hist_bin(float v) {
    if (isnan(v)) return 0u;
    return nemo::sortable_key(v) >> 21; // top 11 bits: 0..2047
}

__global__ __launch_bounds__(256)
void k_nemo_svd_hist_zero(uint32_t *__restrict__ hist_buf, int rows) {
    const int row = blockIdx.x;
    uint32_t *h = hist_buf + (size_t)row * kSvdHistStride;
    for (int i = threadIdx.x; i < kSvdHistStride; i += 256) h[i] = 0u;
}

__global__ __launch_bounds__(256)
void k_nemo_svd_hist_pass1(const float *__restrict__ logits, uint32_t *__restrict__ hist_buf,
                           float *__restrict__ part_m, float *__restrict__ part_s, int cols) {
    const int chunk = blockIdx.x; // 0..63
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float *src = logits + (size_t)row * cols;
    const int c0 = (int)(((int64_t)chunk * cols) / 64);
    const int c1 = (int)(((int64_t)(chunk + 1) * cols) / 64);

    __shared__ uint32_t s_hist[kSvdHistBins];
    for (int i = tid; i < kSvdHistBins; i += 256) s_hist[i] = 0u;
    __syncthreads();

    float lmax = -INFINITY;
    float lsum = 0.f;
    for (int c = c0 + tid; c < c1; c += 256) {
        const float v = __ldg(src + c);
        if (!isnan(v)) {
            if (v > lmax) {
                lsum = (lmax > -INFINITY) ? (lsum * expf(lmax - v) + 1.f) : 1.f;
                lmax = v;
            } else if (v > -INFINITY) {
                lsum += expf(v - lmax);
            }
        }
        atomicAdd(&s_hist[svd_hist_bin(v)], 1u);
    }
    __syncthreads();

    uint32_t *gh = hist_buf + (size_t)row * kSvdHistStride;
    for (int i = tid; i < kSvdHistBins; i += 256) {
        const uint32_t cnt = s_hist[i];
        if (cnt != 0u) atomicAdd(&gh[i], cnt);
    }

    float wmax = lmax;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
    float wsum = (lmax > -INFINITY && wmax > -INFINITY) ? (lsum * expf(lmax - wmax)) : 0.f;
    wsum = ty_warp_sum(wsum);

    __shared__ float s_m[8];
    __shared__ float s_s[8];
    if (lane == 0) {
        s_m[warp] = wmax;
        s_s[warp] = wsum;
    }
    __syncthreads();
    if (tid == 0) {
        float bm = s_m[0];
        for (int w = 1; w < 8; ++w) bm = fmaxf(bm, s_m[w]);
        float bs = 0.f;
        if (bm > -INFINITY) {
            for (int w = 0; w < 8; ++w) {
                if (s_m[w] > -INFINITY) bs += s_s[w] * expf(s_m[w] - bm);
            }
        }
        part_m[(size_t)row * 64 + chunk] = bm;
        part_s[(size_t)row * 64 + chunk] = bs;
    }
}

__global__ __launch_bounds__(32)
void k_nemo_svd_hist_thresh(uint32_t *__restrict__ hist_buf, int k_short) {
    const int row = blockIdx.x;
    if (threadIdx.x != 0) return;
    uint32_t *gh = hist_buf + (size_t)row * kSvdHistStride;
    uint32_t cum = 0u;
    uint32_t thresh = 0u;
    for (int b = kSvdHistBins - 1; b >= 0; --b) {
        const uint32_t c = gh[b];
        if (cum + c >= (uint32_t)k_short) {
            thresh = (uint32_t)b;
            break;
        }
        cum += c;
    }
    gh[kSvdHistBins + 0] = thresh;
    gh[kSvdHistBins + 1] = 0u;                         // strict-above write cursor (0..cum)
    gh[kSvdHistBins + 2] = cum;                        // eq-bin write cursor (cum..k_short)
}

__global__ __launch_bounds__(256)
void k_nemo_svd_hist_gather(const float *__restrict__ logits, uint32_t *__restrict__ hist_buf,
                            int *__restrict__ cand_i, float *__restrict__ cand_v, int cols,
                            int k_short) {
    const int chunk = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const float *src = logits + (size_t)row * cols;
    int *dst_i = cand_i + (size_t)row * k_short;
    float *dst_v = cand_v + (size_t)row * k_short;

    if (cols <= k_short) {
        if (chunk == 0) {
            for (int c = tid; c < k_short; c += 256) {
                if (c < cols) {
                    dst_i[c] = c;
                    dst_v[c] = __ldg(src + c);
                } else {
                    dst_i[c] = -1;
                    dst_v[c] = -INFINITY;
                }
            }
        }
        return;
    }

    uint32_t *gh = hist_buf + (size_t)row * kSvdHistStride;
    const uint32_t thresh = gh[kSvdHistBins + 0];
    const int c0 = (int)(((int64_t)chunk * cols) / 64);
    const int c1 = (int)(((int64_t)(chunk + 1) * cols) / 64);

    for (int c = c0 + tid; c < c1; c += 256) {
        const float v = __ldg(src + c);
        const uint32_t b = svd_hist_bin(v);
        if (b > thresh) {
            const uint32_t pos = atomicAdd(&gh[kSvdHistBins + 1], 1u);
            if (pos < (uint32_t)k_short) {
                dst_i[pos] = c;
                dst_v[pos] = v;
            }
        } else if (b == thresh) {
            const uint32_t pos = atomicAdd(&gh[kSvdHistBins + 2], 1u);
            if (pos < (uint32_t)k_short) {
                dst_i[pos] = c;
                dst_v[pos] = v;
            }
        }
    }
}

__global__ __launch_bounds__(256)
void k_nemo_svd_rescore(const bf16 *__restrict__ x, const bf16 *__restrict__ w,
                        const int *__restrict__ cand_i, float *__restrict__ cand_scores, int rows,
                        int cols, int h, int k_short) {
    const int row = blockIdx.y;
    const int j = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows || j >= k_short) return;
    const int id = cand_i[(size_t)row * k_short + j];
    float val = -INFINITY;
    if (id >= 0) {
        const int ks = (cols >= 3072) ? 1 : 2;
        const bf16 *xr = x + (size_t)row * h;
        const bf16 *wr = w + (size_t)id * h;
        val = nemo_head_dot(xr, wr, h, lane, ks);
    }
    if (lane == 0) cand_scores[(size_t)row * k_short + j] = val;
}

__global__ __launch_bounds__(256)
void k_nemo_svd_finalize(const int *__restrict__ cand_i, const float *__restrict__ cand_v,
                         const float *__restrict__ cand_scores, const float *__restrict__ part_m,
                         const float *__restrict__ part_s, int *__restrict__ out_tok,
                         float *__restrict__ out_prob, int *__restrict__ out_alt_tok,
                         float *__restrict__ out_alt_prob, int k_short) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int *ci = cand_i + (size_t)row * k_short;
    const float *cv = cand_v + (size_t)row * k_short;
    const float *cs = cand_scores + (size_t)row * k_short;

    float best = -INFINITY;
    int best_id = -1;
    for (int j = tid; j < k_short; j += 256) {
        const int id = ci[j];
        if (id < 0) continue;
        const float v = cs[j];
        if (!isnan(v) && (best_id < 0 || v > best || (v == best && id < best_id))) {
            best = v;
            best_id = id;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, best_id, o);
        if (oi >= 0 && (best_id < 0 || ov > best || (ov == best && oi < best_id))) {
            best = ov;
            best_id = oi;
        }
    }
    __shared__ float s_v[8];
    __shared__ int s_i[8];
    __shared__ float s_best;
    __shared__ int s_best_id;
    __shared__ float s_ma;
    __shared__ float s_sa;
    if (lane == 0) {
        s_v[warp] = best;
        s_i[warp] = best_id;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = -INFINITY;
        int bi = -1;
        for (int w = 0; w < 8; ++w) {
            if (s_i[w] >= 0 && (bi < 0 || s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi))) {
                bv = s_v[w];
                bi = s_i[w];
            }
        }
        s_best = bv;
        s_best_id = bi;
        // Combine 64 chunk softmax stats into (s_ma, s_sa).
        float ma = -INFINITY;
        for (int ch = 0; ch < 64; ++ch) {
            const float m = part_m[(size_t)row * 64 + ch];
            if (m > ma) ma = m;
        }
        double sa = 0.0;
        if (ma > -INFINITY) {
            for (int ch = 0; ch < 64; ++ch) {
                const float m = part_m[(size_t)row * 64 + ch];
                if (m > -INFINITY) sa += (double)part_s[(size_t)row * 64 + ch] * exp((double)m - (double)ma);
            }
        }
        s_ma = ma;
        s_sa = (float)sa;
    }
    __syncthreads();

    const int top_id = s_best_id;
    const float top_v = s_best;
    if (top_id < 0) {
        if (tid == 0) {
            out_tok[row] = 0;
            out_prob[row] = 0.f;
            if (out_alt_tok) out_alt_tok[row] = -1;
            if (out_alt_prob) out_alt_prob[row] = 0.f;
        }
        return;
    }

    const bool want_alt = out_alt_tok != nullptr || out_alt_prob != nullptr;
    float sec = -INFINITY;
    int sec_id = -1;
    if (want_alt) {
        for (int j = tid; j < k_short; j += 256) {
            const int id = ci[j];
            if (id < 0 || id == top_id) continue;
            const float v = cs[j];
            if (!isnan(v) && (sec_id < 0 || v > sec || (v == sec && id < sec_id))) {
                sec = v;
                sec_id = id;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, sec, o);
            const int oi = __shfl_xor_sync(0xffffffffu, sec_id, o);
            if (oi >= 0 && (sec_id < 0 || ov > sec || (ov == sec && oi < sec_id))) {
                sec = ov;
                sec_id = oi;
            }
        }
        if (lane == 0) {
            s_v[warp] = sec;
            s_i[warp] = sec_id;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = -INFINITY;
            int bi = -1;
            for (int w = 0; w < 8; ++w) {
                if (s_i[w] >= 0 && (bi < 0 || s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi))) {
                    bv = s_v[w];
                    bi = s_i[w];
                }
            }
            s_v[0] = bv;
            s_i[0] = bi;
        }
        __syncthreads();
    }

    const float ma = s_ma;
    const float M = fmaxf(ma, top_v);
    if (!isfinite(M)) {
        if (tid == 0) {
            out_tok[row] = top_id;
            out_prob[row] = isfinite(top_v) ? 0.f : (top_v > 0.f ? 1.f : 0.f);
            if (out_alt_tok) out_alt_tok[row] = s_i[0];
            if (out_alt_prob) out_alt_prob[row] = 0.f;
        }
        return;
    }
    double zlane = 0.0;
    if (tid == 0 && ma > -INFINITY && !isnan(ma)) {
        zlane += (double)s_sa * exp((double)ma - (double)M);
    }
    for (int j = tid; j < k_short; j += 256) {
        const int id = ci[j];
        if (id < 0) continue;
        const float v = cs[j];
        if (!isnan(v) && v > -INFINITY) zlane += exp((double)v - (double)M);
        const float a = cv[j];
        if (!isnan(a) && a > -INFINITY) zlane -= exp((double)a - (double)M);
    }
    float zf = ty_warp_sum((float)zlane);
    __shared__ float s_z[8];
    if (lane == 0) s_z[warp] = zf;
    __syncthreads();
    if (tid == 0) {
        double Z = 0.0;
        for (int w = 0; w < 8; ++w) Z += (double)s_z[w];
        const double num = exp((double)top_v - (double)M);
        const double p = (Z > num) ? (num / Z) : 1.0;
        out_tok[row] = top_id;
        out_prob[row] = (float)fmin(fmax(p, 0.0), 1.0);
        if (out_alt_tok) out_alt_tok[row] = s_i[0];
        if (out_alt_prob) {
            if (s_i[0] >= 0) {
                const double a = exp((double)s_v[0] - (double)M);
                const double pa = (Z > a) ? (a / Z) : 1.0;
                out_alt_prob[row] = (float)fmin(fmax(pa, 0.0), 1.0);
            } else {
                out_alt_prob[row] = 0.f;
            }
        }
    }
}

extern "C" int ty_nemo_head_svd_select_rescore(const float *logits, const void *x, const void *w,
                                               int *hist_buf, int *cand_i, float *cand_v,
                                               float *cand_scores, float *sm_m, float *sm_s,
                                               int *out_tok, float *out_prob, int *out_alt_tok,
                                               float *out_alt_prob, int rows, int cols, int h,
                                               int k_short, void *stream) {
    if (rows <= 0 || cols <= 0 || h <= 0 || k_short <= 0) return -1;
    auto st = (cudaStream_t)stream;
    uint32_t *hb = reinterpret_cast<uint32_t *>(hist_buf);
    const dim3 sgrid(64, rows);
    k_nemo_svd_hist_zero<<<rows, 256, 0, st>>>(hb, rows);
    k_nemo_svd_hist_pass1<<<sgrid, 256, 0, st>>>(logits, hb, sm_m, sm_s, cols);
    k_nemo_svd_hist_thresh<<<rows, 32, 0, st>>>(hb, k_short);
    k_nemo_svd_hist_gather<<<sgrid, 256, 0, st>>>(logits, hb, cand_i, cand_v, cols, k_short);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    const dim3 rgrid((k_short + 7) / 8, rows);
    k_nemo_svd_rescore<<<rgrid, 256, 0, st>>>((const bf16 *)x, (const bf16 *)w, cand_i, cand_scores,
                                              rows, cols, h, k_short);
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    k_nemo_svd_finalize<<<rows, 256, 0, st>>>(cand_i, cand_v, cand_scores, sm_m, sm_s, out_tok,
                                              out_prob, out_alt_tok, out_alt_prob, k_short);
    return (int)cudaGetLastError();
}

extern "C" int ty_nemo_head_rescore(const void *x, const void *w, const int *cand_i,
                                    const float *cand_v, const float *sm_m, const float *sm_s,
                                    float *cand_scores, int *out_tok, float *out_prob,
                                    int *out_alt_tok, float *out_alt_prob, int rows, int cols,
                                    int h, void *stream) {
    if (rows <= 0 || rows > nemo::MaxDecodeRows || cols <= 0 || h <= 0) return -1;
    cudaStream_t st = (cudaStream_t)stream;
    dim3 grid(8, rows);
    k_nemo_head_rescore<<<grid, 256, 0, st>>>(
        (const bf16 *)x, (const bf16 *)w, cand_i, cand_scores, rows, cols, h);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    k_nemo_head_finalize<<<rows, 32, 0, st>>>(cand_i, cand_v, cand_scores, sm_m, sm_s,
                                              out_tok, out_prob, out_alt_tok, out_alt_prob, rows);
    return (int)cudaGetLastError();
}
