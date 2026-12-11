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
| plain decode at 8k / 64k / 128k | 27.8 / 22.3 / 18.3 tok/s (were 25.9 / 18.4 / 13.8) |
| prefill at 8k / 64k / 128k | 3,203 / 2,597 / 2,100 tok/s (were 3,238 / 2,396 / 1,755) |
| next-turn TTFT, cached, 10k / 38k / 69k history | **0.30 / 0.35 / 0.47 s** (cold: 3.6 / 14.0 / 29.6 s) |
| boot: cold, every weight on the device / warm first token | 2.9 s / **0.94 s** (were 5.2–5.4 s / 2.3–3.3 s) |
| daily server: 4 × 393,216 context | 54.7 GiB KV, ready in 7.4 s, about 30 GiB left free |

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
--repeat 2 --wait-resident`, pass 2, `TENYAK_SPEC_K=0`):

| context | 8k | 64k | 128k |
|---|---:|---:|---:|
| ms/token | 36.0 | 44.8 | 54.6 |
| tok/s | 27.8 | 22.3 | 18.3 |
| ms/token before #52 | 38.6 | 54.3 | 72.7 |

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

**Floor and where plain decode goes** (decode kernels as of `c08b105`;
`tools/prof/floor.py` for bytes, `tools/prof/decbreak` for the trace, `ctxbench
--decode 256 --repeat 2 --wait-resident`, pass 2, `TENYAK_SPEC_K=0`):

A token reads 5.49 GB of weights (48 layer visits: 2.73 GB dense, 1.84 GB for 8
of 128 experts per visit, 0.92 GB `lm_head`), 23.4 ms at 235 GB/s, plus the KV
it attends over: 6 MB at 32 tokens, 436 MB at 8k (167.8 MB sliding window,
268.4 MB global).

| context | 32 tokens | 8k |
|---|---:|---:|
| ms/token | 34.11 | 35.80 |
| floor (weights + KV) | 23.40 | 25.23 |
| ratio | 1.46× | 1.42× |

| bucket, ms per token (nsys, PDL on, marginal) | 32 tokens | 8k |
|---|---:|---:|
| MoE (expert GEMMs 11.2, router, sort, quantise, SwiGLU, combine) | 12.41 | 12.43 |
| attention block (`k_attn_res`, decode attention, short conv, message gate) | 8.40 | 9.94 |
| dense GEMMs | 8.87 | 9.04 |
| `lm_head` | 3.92 | 3.93 |
| drafter context write (outside the graph), other, idle gaps | 0.15, 0.02, 0.06 | 0.15, 0.01, 0.07 |
| GPU span | 33.83 | 35.58 |
| host gap between steps | 0.89 | 0.92 |

- `lm_head` runs at the floor (922 MB in 3.9 ms, 235 GB/s). The 10.5 ms over it
  is spread over fixed-cost kernels. MoE +4.6 ms: the NVFP4/MXFP8 expert GEMVs read
  their 1.84 GB at 164 GB/s (70%: 11.2 ms against 7.8) and the router, sort,
  quantise, SwiGLU and combine kernels add 1.2. Dense + attention block +5.7 ms:
  96 single-block `k_attn_res` launches cost 3.2 ms, and short conv, message
  gate, cross-pass and decode attention are small kernels that PDL does not fully
  hide.
- The KV is not where the gap is: from 32 tokens to 8k the step grows 1.7 ms
  and the floor 1.8 ms (`k_attn_decode_gqa` 1.76 → 3.07 ms). An FP8 KV cache can
  take at most half of that: 0.9 ms at 8k. At 128k the KV floor is 19.0 ms of
  the 54.6 ms step, so it can pay there (up to ~9.5 ms).
- Issue #66 estimated 22.6 ms; it left out the expert block scales and the
  four MXFP8 layers (8-bit weights), which put the weight floor at 23.4 ms.

## Prefill

| context (chunk) | 8k (8192) | 64k (16384) | 128k (16384) |
|---|---:|---:|---:|
| tok/s, overall | 3,203 | 2,597 | 2,100 |
| last chunk | 2.6 s | 7.4 s | 10.4 s |
| before #52: tok/s / last chunk | 3,238 / 2.5 s | 2,396 / 8.7 s | 1,755 / 13.6 s |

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

## Memory

| config | KV / state | notes |
|---|---|---|
| per sequence | 168.7 MiB fixed + 32.0 KiB/token | bf16 KV; only the 8 global visits grow |
| 4 × 393,216 | 48.7 GiB + 6.0 GiB drafter | the daily-server setting; `memplan`: 81.0 GiB planned, 31.3 GiB `MemAvailable` headroom |
| 4 × 512k | 64.7 GiB + 8.0 GiB drafter | `memplan`: 99.0 GiB planned, about 13 GiB headroom; a live server left 13.7 GiB `MemAvailable` |
| 4 × 1M | 128.7 GiB + 16.0 GiB drafter | `*** DOES NOT FIT ***` (over by 59 GiB) |

`memplan` plans Inkling arithmetically and allocates nothing. It counts the
DSpark drafter's state (one full-attention layer, 4 KiB/token), the workspace
and the prefix-cache snapshot pool, and it judges the plan against
`MemAvailable` less a 4 GiB margin as well as against the device total.
`tenyak-serve` (`Engine`) runs the same check before it allocates anything or
starts promoting weights. A configuration that does not fit fails at startup
with a message naming the parts, instead of being OOM-killed
(`TENYAK_SKIP_MEMGUARD=1` skips the check). Up to v0.8.0, `memplan` left out the
drafter's 8 GiB and the snapshot pool. That is why it showed 34 GiB of headroom
at 4 × 512k when about 12 GiB was really free.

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

Where the time went (issue #54, `TENYAK_LOAD_TRACE=1` prints the engine-load
stages):

- **The DSpark fold, 1.34 s.** The drafter folds the 200,058 × 2,304
  unembedding into its 2,304 × 256 hidden-out projection in FP64 on every
  start: about 118 G FP64 FMAs, and GB10's FP64 is slow. The result depends
  only on the checkpoint, so it is now cached on disk
  (`~/.cache/tenyak/dspark-fold-<key>.bin`, 98 MiB; see `foldcache.rs`). A
  cached load takes about 60 ms. The very first start computes and writes it,
  which adds about 1.4 s once.
- **Host-side repacks from an evicted mmap.** The fused weights (`qrg_sink_w`,
  `kv_w`, the packed q/k/v norms, the drafter's `[q;k;v]`, `[k;v]` and
  `[gate;up]`) were concatenated on the host from the checkpoint's mmap. Once a
  holder or the warmer has promoted a weight, it drops the weight's file pages
  (`POSIX_FADV_DONTNEED`), so the first warm start re-read about 1 GB from
  NVMe. They are now packed with device-to-device copies from the resident
  weights.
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
