# Inkling-2-Mini

[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini),
as shipped:
- NVFP4 and MXFP8 MoE weights (128 experts, top-8), 18.8 GiB resident.
- A looped-core hybrid trunk: 24 physical layers visited 48 times. 40 visits
  use sliding-window attention (window 1,024) and 8 use global attention.
- A built-in DSpark MTP drafter.

Measured on the v0.8.1 tree (`970ab12` and `ba8b1b0`, released as `eb494ed`)
under `tools/gpu --exclusive`. Method and hardware: [README](README.md).

## Summary

| metric | value |
|---|---:|
| resident weights | 18.8 GiB |
| 1 stream, short prompt: plain / DSpark MTP | 31.5 / **42.0** tok/s (through `tenyak-serve`: 44.6–46.8) |
| 4 streams, short prompts: plain / DSpark MTP | 108.2 / **132.9** tok/s total |
| plain decode at 8k / 64k | **32.7 / 25.4** tok/s at `dd4561a51` (30.58 / 39.33 ms, gate baseline; 128k not re-measured: 18.3 tok/s at `c08b105`) |
| prefill at 8k / 64k / 128k | 3,467 / 2,773 tok/s at `dd4561a51` (gate baseline; 128k: 2,100 at v0.8.1) |
| next-turn TTFT, cached, 10k / 38k / 69k history | **0.30 / 0.35 / 0.47 s** (cold: 3.6 / 14.0 / 29.6 s) |
| boot: cold, every weight on the device / warm first token | 2.9 s / **0.94 s** (were 5.2–5.4 s / 2.3–3.3 s) |
| daily server: 4 × 393,216 context | 54.7 GiB KV, ready in 7.4 s, about 30 GiB left free |
| `--kv-cache-dtype fp8` (issue #62; opt-in), plain decode at 8k / 64k / 128k | 35.4 / 41.2 / 47.0 ms (bf16 35.9 / 44.5 / 53.9); 4 × 393,216 plans 57.7 GiB (bf16 81.0) |

## Decode

| | c=1 | c=4 |
|---|---:|---:|
| plain | 31.5 tok/s (31.8 ms/token) | 108.2 tok/s (37.0 ms/step) |
| DSpark MTP | **42.0 tok/s** (23.8 ms/token) | **132.9 tok/s** (61.7 ms/step) |

Measured with `multibench` on a 32-token prompt, decoding 128 tokens. At c=4,
a DSpark step is verify 47.6 ms + draft 13.4 ms + head sync 0.24 ms. Rollback
costs 0.00 ms: short-conv snapshots are batched, so nothing replays.

- DSpark is a 2-layer, block-8 drafter. It cuts its draft by calibrated
  confidence (`tau` 0.25).
- Four streams batch much better than on Qwen4 (3.4× one stream, against 2.1×):
  the experts are small, and decode is cheap per row.

**Plain decode by context** (`ctxbench --slots 1 --len L --decode 128
--repeat 2 --wait-resident`, pass 2, `--spec-k 0`):

| context | 8k | 64k | 128k |
|---|---:|---:|---:|
| ms/token | 36.0 | 44.8 | 54.6 |
| tok/s | 27.8 | 22.3 | 18.3 |
| ms/token before #52 | 38.6 | 54.3 | 72.7 |

Inkling packs lossless 768-weight blocks for `qrg_sink_w`, `wo_ud` and
`lm_head` after the weights become resident (#69). The K/V projection stays
raw. The coded matrices serve up to 13 rows with KS 1 and 8 with KS 2.
See [configuration](../CONFIG.md) for the memory guard.

**`--kv-cache-dtype fp8`** (issue #62, opt-in; the default stays bf16). The 8
global-attention visits read an E4M3 cache with one fp32 scale per (token, kv
head), the same format as Qwen4's: 1,056 B per token and layer instead of 2,048
(16.5 KiB per token across the 8 visits, not 32). The SWA rings stay BF16. DSpark also uses FP8 in its full-attention bank (#132). `ctxbench --slots 1 --len L --chunk C --decode 256
--repeat 2 --wait-resident`, pass 2, `--spec-k 0`, one bf16/fp8 pair after
the other under `tools/gpu --exclusive` (a second 8k pair reproduced the first
to 0.04 ms):

| context | short (64) | 8k | 64k | 128k | 384k |
|---|---:|---:|---:|---:|---:|
| bf16 ms/token | 34.19 | 35.86 | 44.53 | 53.90 | 90.65 |
| fp8 ms/token | 34.34 | 35.42 | 41.17 | 46.98 | 71.49 |
| saved | −0.15 | 0.44 | 3.36 | 6.92 | 19.16 |
| bytes model (L × 15,872 B at 235 GB/s) | 0 | 0.55 | 4.4 | 8.8 | 26.6 |
| fp8 tok/s | 29.1 | 28.2 | 24.3 | 21.3 | 14.0 |
| bf16 tok/s | 29.2 | 27.9 | 22.5 | 18.6 | 11.0 |

The kernel realises 76–80% of the bytes saving at 64k and 128k (and 80% at 8k),
72% at 384k; the rest is the dequantisation work in the kernel. At short
context fp8 costs 0.15 ms (0.4%), in the noise of the run. At 384k, where the
saving is largest, fp8 decodes 21% faster per token (14.0 against 11.0 tok/s;
`tools/gpu --exclusive ./target/release/ctxbench models/inkling-2-mini --slots 1
--len 393216 --chunk 16384 --decode 256 --repeat 2 --wait-resident --spec-k 0
--kv-cache-dtype {bf16,fp8}`, one bf16 run then one fp8 run,
pass 2; pass 1 agrees to 0.1%: 90.70 and 71.53 ms). The 384k state is 7.87 GiB
under fp8 against 13.68 GiB. The 384k prefill is 5% slower under fp8, from the
same tile dequantisation that costs 2.6% at 128k: 1,146 tok/s against 1,207
(344 s against 326 s for the 393,216 tokens, pass 2). The extra 17 s is paid back
by the 19.2 ms per decoded token after about 910 tokens.

Unlike Qwen4, Inkling's decode slows as context grows. Its 8 global-attention
visits read the full KV every token (32 KiB per token across them). Qwen4's QSA
caps what attention reads. That cost is now close to the memory roof: from 8k to
128k the step grows by 18.6 ms, and reading the extra 3.75 GiB of KV takes
16.7 ms at 235 GB/s. Issue #52 replaced the decode attention kernel with a
GQA-grouped split-K kernel: one block per (kv head, row, split), so each KV row
is read once for its 3 q heads, with up to 48 splits of at least 128 keys and 8
key rows in flight per warp (the old kernel had one). The summation order
changed, so greedy output differs from the old build after a few tokens. On
`essay.ids`, the 512 decoded positions match the old build's argmax 487 times,
with mean dNLL −4e-4 and mean KLD 9e-4. Changing the old build's prefill chunk
gives 478, +1.4e-2 and 1.0e-2, so the change is within the noise.

**Floor and where plain decode goes** (issue #66; decode kernels before = main `f509cae` with #60/#62, after = `0fe882a`;
`tools/prof/floor.py` for bytes, `tools/prof/decbreak` for the trace, `ctxbench
--decode 256 --repeat 2 --wait-resident`, pass 2, `--spec-k 0`, `tools/gpu --exclusive`):

A token reads 5.49 GB of weights (48 layer visits: 2.73 GB dense, 1.84 GB for 8
of 128 experts per visit, 0.92 GB `lm_head`), 23.4 ms at 235 GB/s, plus the KV
it attends over: 6 MB at 32 tokens, 436 MB at 8k (167.8 MB sliding window,
268.4 MB global).

| context | 32 tokens before | 32 tokens after | 8k before | 8k after |
|---|---:|---:|---:|---:|
| ms/token | 34.00 | **28.69** | 35.77 | **30.83** |
| floor (weights + KV) | 23.40 | 23.40 | 25.23 | 25.23 |
| ratio | 1.46× | **1.23×** | 1.42× | **1.22×** |

The 32-token "after" columns were re-measured with #70's fused decode message-gate chain (12 interleaved A/B runs,
`ctxbench --slots 1 --len 32 --chunk 32 --decode 256 --repeat 2`: 29.080 → 28.694 ms/token, Δ 0.386, A/A spread
0.011); the 8k columns are #66's and do not include it.

| bucket, ms per token (nsys, PDL on, marginal) | 32 before | 32 after | 8k before | 8k after |
|---|---:|---:|---:|---:|
| MoE (expert GEMMs, router, sort, quantise, SwiGLU, combine) | 12.37 | 10.62 | 12.46 | 10.62 |
| attention block (`k_attn_res`, decode attention, short conv, message gate) | 8.41 | 4.73 | 9.97 | 6.58 |
| dense GEMMs | 8.89 | 8.83 | 9.08 | 9.20 |
| `lm_head` | 3.93 | 3.95 | 3.95 | 3.97 |
| GPU span | 33.84 | 28.36 | 35.69 | 30.60 |
| host gap between steps | 0.91 | 0.80 | 0.93 | 0.99 |

Two changes made the difference (each measured alone with `ctxbench`, base and new alternated twice in one lease):

- **Loop-state kernels** (`k_attn_res`, `k_cross_pass_msgs_layer`, `k_msg_gate_prep`): the original ran up to 23
  block reductions one after another from one block, with 528 B of stack. The new kernels keep each row's state in
  registers and reduce several values per block pass, with the same tree per value, so the output is bit-identical
  (`inkattncheck`: 2,370 cases, 121.7 M output words, 0 differing, 7 negative controls caught; end to end `nllcheck`
  save files byte-identical, `rowinv` at T = 8 / 16 identical across all 48 visits, `bench/ref` reproduced exactly with
  `TENYAK_CHECK=moed-max-t=0`). `k_attn_res` goes 30.1 → 7.5 µs a call with PDL off (96 calls), `k_cross_pass_msgs_layer`
  13.8 → 6.9, `k_msg_gate_prep` 3.6 → 1.8. Step: −2.7 ms at 32 tokens, −2.4 at 64, −2.7 at 8k.
  The old serial kernels stay as `inkattncheck`'s bit reference.
- **Decode expert kernels** (`k_moed_*`, `TENYAK_CHECK=moed-max-t`, default 16): for T ≤ 16 rows the expert
  GEMMs are memory-bound GEMV-style kernels instead of the tensor-core GEMM, whose 36 × 129 grid at T = 1 has only 288
  live blocks, two stages and 69% of the bandwidth. They read the 1.58 GB of NVFP4 experts at 198 GB/s (84%; w13 114 µs
  for 23.9 MB = 209 GB/s, w2 67 µs for 11.9 MB = 178 GB/s, PDL off) against 162 GB/s before, and the 4 MXFP8 visits at
  221 / 204 GB/s. Step: −2.4 ms at 32 tokens (31.56 → 29.13 with Fix A in both), 4 streams plain 67.9 → 76.3 tok/s,
  DSpark 68.0 → 75.7. Not bit-identical to the GEMM (see Correctness): plain greedy output moves.

- `lm_head` runs at the floor (922 MB in 3.9 ms, 235 GB/s). The 5.3 ms still over the floor at 32 tokens (PDL off,
  per kernel, 1,095 kernels a step with #70's fused chain, 1,383 before): the expert kernels 1.4 ms over their bytes
  (7.98 + 1.22 ms for 1.84 GB, floor 7.83), the message gates 0.94 ms (`k_msg_gate_prep_down` 0.24 + 0.12 and
  `k_msg_gate_up_last` 0.34 + 0.25, the three-gate and the one-gate group) for 0.48 ms of bytes — 1.58 ms before
  (down GEMV 0.45, `k_msg_gate_up_part` 0.55, `k_msg_gate_norm_write` 0.42, prep 0.17), `k_router_topk` 0.37, short
  conv 0.6, decode attention + combine + `rel_logits` 0.96, and ~20 small kernels. PDL hides part of each.
- The KV is not where the gap is: from 32 tokens to 8k the step grows 1.6 ms
  and the floor 1.8 ms (`k_attn_decode_gqa` 15 → 51 µs a call). An FP8 KV cache can
  take at most half of that: 0.9 ms at 8k (30.83 → 30.44 measured). At 128k the KV floor is 19.0 ms of
  the 54.6 ms step (measured before #66), so it can pay there (up to ~9.5 ms). 64k now decodes in 39.6 ms.
- Issue #66 estimated 22.6 ms; it left out the expert block scales and the
  four MXFP8 layers (8-bit weights), which put the weight floor at 23.4 ms.
- #69 completed the coded dense weights follow-up (the dense 2.73 GB and `lm_head` already
  streamed at 231–235 GB/s). The residual in the decode expert kernels and the short-context
  attention fixed cost remain open.

## Prefill

| context (chunk) | 8k (8192) | 64k (16384) | 128k (16384) |
|---|---:|---:|---:|
| tok/s, overall | 3,203 | 2,597 | 2,100 |
| last chunk | 2.6 s | 7.4 s | 10.4 s |
| before #52: tok/s / last chunk | 3,238 / 2.5 s | 2,396 / 8.7 s | 1,755 / 13.6 s |

**fp8 KV prefill** (same runs as the decode table, pass 2):

| context (chunk) | 8k (8192) | 64k (16384) | 128k (16384) |
|---|---:|---:|---:|
| bf16 tok/s / last chunk | 3,224 / 2.54 s | 2,609 / 7.38 s | 2,114 / 10.31 s |
| fp8 tok/s / last chunk | 3,215 / 2.55 s | 2,574 / 7.55 s | 2,059 / 10.75 s |
| fp8 / bf16 | 0.997× | 0.987× | 0.974× |

Prefill attention is compute-bound (MMA), so the halved K/V bytes buy nothing,
and each K/V tile is dequantised before the MMA: fp8 is 0.3% slower at 8k and
2.6% slower at 128k. Quantise-on-write is fused into `k_qkvr_prep` and costs
nothing measurable. Prefill is where fp8 KV pays, not in speed but in the state:
the 128k run's KV is 2.74 GiB, against 4.68 GiB.

The per-chunk time grows with context for the same reason: global attention is
dense. Since #52 the MMA prefill attention loads each K/V tile with `cp.async`
one tile ahead (double-buffered), where it used to stall on a synchronous load
per 32-key tile. The global-attention part of a chunk is about 1.5× faster, and
the output is bitwise unchanged. At short context, the release gate measured 2,773 tok/s (len 1,024) and
2,925 tok/s (len 8,192, chunk 2,048).

## Serving: next-turn TTFT

These runs go through `tenyak-serve --slots 1 --max-len 131072` over HTTP. Each
pair sends a raw `/v1/completions` prompt with a 64-token reply. The next turn
is the prompt, the reply, and about 310 new tokens. TTFT is the server's
`timings.ttft_ms`.

| history | turn 1 (cold) | turn 2 (cached of prompt) |
|---|---:|---:|
| 9,820 | 3.64 s | **0.30 s** (9,883 of 10,195) |
| 38,339 | 13.99 s | **0.35 s** (38,402 of 38,714) |
| 69,000 | 29.61 s | **0.47 s** (69,063 of 69,374) |

- The cache saves 12× at 10k and 63× at 69k.

### `prefixbench`: in-slot reuse, the prefix store and shared system prompts

`prefixbench` now tokenizes its text with the model's own tokenizer
(`tenyak_engine::benchprompt`, issue #53). All runs use `tools/gpu --exclusive`
and MTP (DSpark) on. Times are TTFT.

| scenario | cold | cached |
|---|---:|---:|
| next turn, 1 slot, 8k / 32k / 64k history | 2.78 / 11.42 / 27.94 s | **0.32 / 0.33 / 0.39 s** |
| regenerate (same prompt again), 8k / 32k / 64k | 2.66 / 11.18 / 27.91 s | **0.06 / 0.08 / 0.09 s** |
| RAM prefix store (16 GiB), 6 convs on 4 slots, 4k / 8k / 32k / 64k | 1.38 / 2.62 / 11.44 / 27.56 s | **0.29 / 0.31 / 0.37 / 0.44 s** |
| `O_DIRECT` NVMe store, 0 GiB RAM, 4k / 8k / 32k / 64k | 1.38 / 2.65 / 11.53 / 27.85 s | **0.41 / 0.45 / 0.70 / 1.00 s** |
| shared system prompt copied across slots, 4k / 16k / 64k | 1.37 / 5.45 / 27.73 s | **0.28 / 0.31 / 0.41 s** |

- The store runs use `prefixbench --interleave 6 --slots 4 --turns 2 --history H`
  with `--store-gb 16`, or `--store-gb 0 --store-dir DIR`. Every turn-2
  request resumed from the store (6 of 6).
- The disk tier keeps 0 page-cache pages (`mincore`). At 64k a stored
  conversation is about 2.8 GiB (32 KiB/token), so a restore reads about 1 s
  from NVMe. The store is still 28× faster than a cold prefill.
- The shared-prompt runs use `prefixbench --shared S --reps 2`.

`TENYAK_DEBUG=spec-trace` logs each speculative verify's row count and measured
`verify_ms` for fitting the scheduler's cost model.

## Memory

| config | KV / state | notes |
|---|---|---|
| per sequence | 168.7 MiB fixed + 32.0 KiB/token | bf16 KV; only the 8 global visits grow |
| per sequence, `--kv-cache-dtype fp8` | 168.7 MiB fixed + 16.5 KiB/token | the 8 global visits only: 1,056 B per token and layer (1,024 E4M3 + 8 × fp32 scales, 0 B padding); see DSpark costs below |
| 4 × 393,216 | 48.7 GiB + 6.0 GiB drafter | the daily-server setting; `memplan`: 81.0 GiB planned, 31.3 GiB `MemAvailable` headroom |
| 4 × 512k | 64.7 GiB + 8.0 GiB drafter | `memplan`: 99.0 GiB planned, about 13 GiB headroom; a live server left 13.7 GiB `MemAvailable` |
| 4 × 1M | 128.7 GiB + 16.0 GiB drafter | `*** DOES NOT FIT ***` (over by 59 GiB) |
| 4 × 393,216, fp8 | 25.4 GiB + 3.09 GiB drafter | `memplan`: 57.0 GiB required peak |
| 4 × 512k, fp8 | 33.7 GiB + 4.13 GiB drafter | `memplan`: 66.3 GiB required peak |
| 4 × 1M, fp8 | 66.7 GiB + 8.25 GiB drafter | `memplan`: 103.4 GiB required peak with vision and no disk tier, 18.2 GiB below device total |

With FP8 KV a token costs 16.5 + 2.06 KiB across the trunk's global KV and the
drafter's full-attention KV. BF16 uses 32.0 + 4.0 KiB. `memplan` prints
the table for every format. The paged pool rounds each slot's slice up to a
whole page (at most 32 MiB per slot), so small contexts save a little less.

`memplan` plans Inkling arithmetically and allocates nothing, GPU-free like Qwen4 (no CUDA, no holder import).
It counts the DSpark drafter's state, its workspace and derived copies,
the vision tower, the workspace, the prefix-cache snapshot pool and rollback, and applies the same one plan as
Qwen4: the calibrated 3.5625 GiB (3648 MiB = 3,825,205,248 B, #114) startup allowance above the required peak,
and an 8 GiB optional floor (HC 9 GiB where applicable). Those printed minima include the calibrated reserve `U`; the
pack-time live check still tests `MemAvailable` directly, so actual runs can vary around `U` (measured Qwen4 live start
needs and the published refusal list are in [README.md](README.md#verified-maximum-context)). `tenyak-serve` (`Engine`) runs the same check before it allocates anything or starts
promoting weights. A configuration that does not fit fails at startup with its itemised rows instead of being
OOM-killed (`TENYAK_SKIP_MEMGUARD=1` skips the check). Up to v0.8.0, `memplan` left out the drafter's 8 GiB and
the snapshot pool. The current startup minimum at 4 × 1M with FP8 KV is 107.25 GiB
including vision and the disk tier. Use the measured maxima below for long-context serving.

### Verified maximum context (4 slots)

### #114 re-verification (2026-12-16)

Dated `tools/maxctx` long runs at the recommended contexts (1 × long prompt plus three short streams, with `--ledger`);
these rows are historical records.

| KV | `--max-len` | SHA | start (GiB) | min (GiB / phase) | `R_boot` (B) | coding | long prompt / s |
|---|---:|---|---:|---:|---:|---|---:|
| bf16 | 512k (524,288) | 501ee7e | 115.66 | **11.56** / long | 2,847,910,028 | n/a | 367,141 / 386 |
| fp8 | 896k (917,504) | 501ee7e | 115.55 | **11.90** / long | 2,643,007,628 | n/a | 646,291 / 973 |

### v0.11.0 release runs (2026-12-21)

Two `tools/maxctx` long runs on the release tree (`767864f4`, main after #263), 4 slots. Both were
recommended and above the 8 GiB floor; they started about 0.9 GiB lower than the v0.10.0 runs. The 1M fp8
minimum, 8.63 GiB, is the closest of any preset to the floor.

| KV | `--max-len` | SHA | start (GiB) | min (GiB / phase) | `R_boot` (B) | coding | prompt tokens / wall (s) |
|---|---:|---|---:|---:|---:|---|---:|
| bf16 | 512k (524,288) | 767864f4 | 116.56 | **10.83** / long | 3,025,356,940 | dense | 367,141 / 383 |
| fp8 | 1M (model max) | 767864f4 | 116.45 | **8.63** / long | 2,848,594,060 | dense | 740,902 / 1,215 |

### v0.10.0 release runs (2026-12-18/19)

Two `tools/maxctx` long runs on the release tree (`f209326c`, same tree as main `5a43f409`), 4 slots. Both
were recommended and above the 8 GiB floor. Since #69's coded weights, the 1M fp8 minimum is 9.56 GiB (was 11.13 GiB in
the #132 row below).

| KV | `--max-len` | SHA | start (GiB) | min (GiB / phase) | `R_boot` (B) | coding | prompt tokens / wall (s) |
|---|---:|---|---:|---:|---:|---|---:|
| bf16 | 512k (524,288) | f209326c | 117.45 | **11.88** / long | 2,847,692,940 | dense | 367,141 / 433 |
| fp8 | 1M (model max) | f209326c | 117.28 | **9.56** / long | 2,749,483,148 | dense | 740,902 / 1,265 |

Largest per-slot `--max-len` with `--slots 4` that ran on the real machine, 2026-12-13, binaries from `96bff14`, except the 1M row (#132, 2026-12-18).
Method: [`README.md`](README.md#verified-maximum-context). "Recommended" keeps at least 8 GiB of `MemAvailable` at the
minimum; "absolute max" ran with less.

```bash
tools/gpu --exclusive ./target/release/tenyak-serve --model models/inkling-2-mini --listen 127.0.0.1:8123 \
  --slots 4 --max-len L --prefix-store-dir DIR --prefix-store-gb 128 [--kv-cache-dtype fp8]
```

| KV | `--max-len` | `memplan` planned / headroom (GiB) | min `MemAvailable` (GiB) | result |
|---|---:|---:|---:|---|
| bf16 | 384k (393,216) | 81.0 / 40.7 | 31.18 | pass (memory); 364k-token prompt, 379 s |
| bf16 | 512k (524,288) | 99.0 / 22.7 | **12.94** | **recommended max**; 484k-token prompt, 610 s |
| bf16 | 576k | 108.0 / 13.7 | 5.94 | aborted by the 6 GiB watchdog while booting |
| fp8 | 768k | 88.5 / 33.2 | 23.49 | pass; 725k-token prompt, 1,254 s |
| fp8 | 896k (917,504) | 98.7 / 23.0 | **12.93** | pass; 840k-token prompt, 1,559 s |
| fp8 | 960k | 103.8 / 17.8 | 7.91 | passed with under 8 GiB free, with the old BF16 drafter KV; 897k-token prompt, 1,720 s (startup check passes from about 102.61 GiB since #132; not re-run) |
| fp8 | 1M (model max) | 103.7 / 18.0 | **11.13** | **recommended max**; #132 long run (2026-12-18, FP8 DSpark KV), 740,902-token prompt, 1,218 s; the old BF16-drafter KV run stopped by the boot watchdog |

Every passing run: four short chats correct, the long answer a correct one-sentence summary of the corpus, the three
streaming slots kept decoding during the long prefill, a short chat correct afterwards, `oom_kill` unchanged. (The first
384k run's long answer was empty: the 64-token cap ended inside Inkling's reasoning. The memory numbers stand; the re-run
at 512k and the fp8 runs allowed 1,500 tokens.) `memplan`'s headroom overstated the real minimum by 9.5–10.1 GiB in every run
that completed, so about 18 GiB of old plan headroom is what 8 GiB of real `MemAvailable` took. The rows before #132 are historical
and their `memplan` columns are the old plan's arithmetic, not a measurement; the #132 row is a measured long run with the
itemised plan:
[`README.md`](README.md#verified-maximum-context) describes the itemised plan and its calibrated allowances.

## Boot

| | now | `v0.8.0` |
|---|---:|---:|
| cold, first token (8-token prompt) | 2.86 s | 5.17–5.37 s |
| cold, every weight on the device | 2.90 s | 5.21–5.40 s |
| `tenyak-hold` load | 3.2 s (19.0 GiB) | 3.0 s |
| warm (holder running), process wall to first token, median of 3 | **0.94 s** | 2.3–3.3 s |

Commands: `tools/coldcache` then `ctxbench --len 8 --wait-resident`, run
inside one exclusive lease. Warm is `ctxbench --len 8` with the holder up.
These are the gate's `inkling_cold_*` and `inkling_warm_first_s` metrics.
After upgrading, restart `tenyak-hold`; a holder from an older build is ignored (cold load).

Where the time went (issue #54, `TENYAK_DEBUG=load-trace` prints the engine-load
stages):

- **The DSpark fold, 1.34 s.** The drafter folds the 200,058 × 2,304
  unembedding into its 2,304 × 256 hidden-out projection in FP64 on every
  start: about 118 G FP64 FMAs, and GB10's FP64 is slow. The result depends
  only on the checkpoint, so it is now cached on disk
  (`~/.cache/tenyak/dspark-fold-<key>.bin`, 98 MiB; see `foldcache.rs`). A
  cached load takes about 60 ms. The very first start computes and writes it,
  which adds about 1.4 s once.
- **Host-side repacks from an evicted mmap.** The repacked weights (the packed
  q/k/v norms, the drafter's `[q;k;v]`, `[k;v]` and `[gate;up]`) were
  concatenated on the host from the checkpoint's mmap. Once a holder or the
  warmer has promoted a weight, it drops the weight's file pages
  (`POSIX_FADV_DONTNEED`), so the first warm start re-read about 1 GB from
  NVMe. They are now packed with device-to-device copies from the resident
  weights. The attention projections (`qrg_sink_w`, `kv_w`) are fused in the
  store's logical layout instead, so they are promoted once with no repacked copy.
- What remains of a warm start is about 0.3 s to open the store and map the
  holder (CUDA context creation included), 0.07 s to build the runner, about
  0.35 s of process start and CUDA initialisation, and the 0.13 s first chunk.

The runner still promotes every weight before the first token. On-demand
expert promotion, as Qwen4 does it, would need Inkling's expert slices
(1.27 / 2.53 / 5.06 MiB) to be padded to the 2 MiB VMM granule, which means
MoE kernel changes. It is not worth it at a 2.9 s cold boot.

## Correctness (the `v0.8.0` gate)

- `forwardcheck` against the FP32+W4A4 oracle: 436/436 pass.
- `rowinv --t 8`: 0 of 200,058 logits differ across 48 visits.
- Image processor: 0 bit mismatches against HF. `visioncheck`: cos 0.99965.
- DSpark matches its oracle token for token. Speculative output equals plain
  output (`schedcheck`, `structcheck`, `mmcheck --spec`, `forkcheck`,
  `prefixcheck`).

For v0.8.1 (`eb494ed`), `tools/gate fast cpu` passed, and so did
`tools/gate inkling perf`: plain 1x and 4x equal the re-recorded references
(the decode summation order changed with #52), DSpark equals plain, and all
27 perf metrics are within tolerance. The `correct`, `exact` and `fp8` stages
were not re-run for that cut.

### `--kv-cache-dtype fp8` (issue #62)

Reference: the same build with bf16 KV. bf16 against the pre-change build
(same chunk): argmax 6,144/6,144, KLD −4.5e-12. The default path did not move:
`tools/sasscmp` finds the 21 other kernel objects identical, and all 73 bf16
instantiations of the Inkling kernels in the single sm_121 Inkling object at the
time compile to the same SASS as before. Plain bf16 4x equals
`bench/ref/inkling_multi-4x` again.

**Quality** (`nllcheck`, `refdata/prompts/essay.ids`, 6,144 positions, the last
256 decoded one token at a time, chunk 2,048). The floor is bf16 KV at chunk
1,024 against bf16 at chunk 2,048: what prefill chunking alone changes.

| | argmax agree | mean ΔNLL | mean \|ΔNLL\| | KLD mean / p99 | captured mass | decoded tail argmax |
|---|---:|---:|---:|---:|---:|---:|
| floor (bf16, chunk 1,024) | 95.17% | +1.70e-3 | 0.0905 | 1.0115e-2 / 7.85e-2 | 0.990 | 240/256 |
| fp8 KV | 94.45% | −3.84e-4 | 0.0947 | 1.0247e-2 / 7.36e-2 | 0.990 | 237/256 |

fp8's KLD is 1.01× the floor; its ΔNLL has the opposite sign and is smaller. The
`tools/gate inkling` rows apply the same bounds as Qwen4's (argmax ≥ floor − 3
points, \|ΔNLL\| ≤ max(2 × floor, 0.01), KLD ≤ 2 × floor, mass ≥ 0.95) and gate
the decoded tail too (the decode kernels).

**Longer contexts** (the floor is chunk 2,048 against chunk 4,096; the global
layers' `tau` scaling is active past 8,192):

| text | positions | floor: argmax / ΔNLL / KLD | fp8: argmax / ΔNLL / KLD | fp8 tail |
|---|---:|---:|---:|---:|
| essay | 17,456 | 95.1% / −2.25e-3 / 9.69e-3 | 95.3% / −1.89e-3 / 9.72e-3 | 247/256 |
| code (repository sources) | 56,681 | 98.9% / −6.9e-4 / 5.62e-3 | 98.8% / −1.22e-3 / 6.20e-3 | 249/256 |

On code, fp8's KLD is 1.10× the floor, still inside 2×.

- `kvqcheck`, Inkling arm (four shapes: 24 × 8 × 128, 40 × 8 × 128, 4 × 2 × 64,
  4 × 2 × 96): every byte of the quantised rows equals the host quantisation,
  padding included; decode (T = 1, 8), verify rows and prefill (T = 40, 128)
  are bitwise equal to a bf16 cache holding the dequantised rows; slot 0 stays
  untouched. 39 negative controls are caught (a round-toward-zero reference, a
  row scale ×64 on K and on V, and the launcher refusals); builds with
  `TENYAK_KVQ_FAULT=1` and `=2` fail the write rows.
- `rowinv` under fp8 (`--t 8` and `--t 16`, with and without `--nocap`): 0 of
  200,058 logits differ.
- DSpark equals plain under fp8 (`multibench` 4x, 256 tokens, all 4 streams).
  fp8 output differs from the bf16 references after 4 to 18 tokens (greedy
  decoding amplifies the quantisation noise): expected, and why the fp8 gate row
  compares fp8 with fp8.

### Decode expert kernels (issue #66)

`k_moed_*` replace the tensor-core expert GEMM for T ≤ 16 rows by default. They are row-invariant (each row is
summed in the same order whatever T) but not bit-identical to the GEMM, so plain greedy output moved and
`bench/ref/inkling_multi-{1x,4x}` were re-recorded: with `TENYAK_CHECK=moed-max-t=0` the old references are
reproduced bit for bit; with the default, 4x stream 0 diverges after 172 tokens and stream 3 after 92 (streams 1, 2
unchanged), 1x after 52. What vouches for the change:

- `inkmoedcheck`: all four kernels (w13 / w2 × NVFP4 / MXFP8) against a bit-exact f32 model of their order and a
  float64 model, T ∈ {1, 2, 4, 8, 16}, top_k ∈ {2, 3, 4, 6, 8, 9}, H = 2304 and 512, repeated and out-of-range router
  ids, zero amax, `w_denom` null and set, soft caps on and off, and cancelling data that makes any reordering of the
  reduction visible: 360 cases, 4.1 M output words, w2 bit-exact, w13 within one bf16 ulp of the host's libm (2 of 952,320
  words), a T-row call equal to T one-row calls; negative controls (dropped block scales, dropped last pass, two
  lanes swapped, a flipped bit) caught for both formats. Under `memcheck --padding 4096` and `racecheck` (`--quick`).
- `forwardcheck` against the FP32+W4A4 oracle with `TENYAK_CHECK=moed-max-t=32` so the 32-token goldens take the
  decode kernels on all 48 visits (NVFP4 and the 4 MXFP8): 436 / 436 checks pass.
- End to end, `nllcheck` on `essay.ids` (6,144 positions, the last 512 decoded one token at a time, every decoded
  position's KLD kept; `--kld-tail-stride 1`), old path at chunk 2,048 as the reference:

| | decoded tail argmax | mean ΔNLL | tail KLD mean / p99 |
|---|---:|---:|---:|
| floor: old path, chunk 1,024 | 476 / 512 (93.0%) | +2.8e-4 | 1.12e-2 / 7.2e-2 |
| decode kernels, chunk 2,048 | 510 / 512 (99.6%) | −5.3e-4 | **8.8e-5** / 1.07e-3 |
| negative control: NVFP4 block scales dropped | 73 / 512 | +3.5 | 3.6 / 8.7 |
| negative control: MXFP8 weight block scales dropped | 197 / 512 | +3.7 | 3.5 / 12.8 |

  (0.008× the floor; both controls fail the bar of 2× the floor by two orders of magnitude.) `tools/gate inkling`
  gates the same two rows.
- DSpark equals plain at 1x and 4x with the new default (`multibench`, and the gate's rows); `logprobcheck --spec-only`
  passes; `structcheck` passes every row after #97 (its sampled seed-7 row failed before, and not because of this
  change: the grammar let a thinking-off request reason past its token budget), and `tools/gate inkling` runs it.
