# Inkling-2-Mini

[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini),
as shipped:
- NVFP4 and MXFP8 MoE weights (128 experts, top-8), 18.8 GiB resident.
- A looped-core hybrid trunk: 24 physical layers visited 48 times. 40 visits
  use sliding-window attention (window 1,024) and 8 use global attention.
- A built-in DSpark MTP drafter.

Measured on `v0.8.0` (`86ee6ed`) under `tools/gpu --exclusive`. Method and
hardware: [README](README.md).

## Summary

| metric | value |
|---|---:|
| resident weights | 18.8 GiB |
| 1 stream, short prompt: plain / DSpark MTP | 31.5 / **42.0** tok/s (through `tenyak-serve`: 44.6–46.8) |
| 4 streams, short prompts: plain / DSpark MTP | 108.2 / **132.9** tok/s total |
| plain decode at 8k / 64k / 128k | 25.9 / 18.4 / 13.8 tok/s |
| prefill at 8k / 64k / 128k | 3,238 / 2,396 / 1,755 tok/s |
| next-turn TTFT, cached, 10k / 38k / 69k history | **0.30 / 0.35 / 0.47 s** (cold: 3.6 / 14.0 / 29.6 s) |
| boot: cold, every weight on the device / warm first token | 5.2–5.4 s / 2.3–3.3 s |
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
| ms/token | 38.6 | 54.3 | 72.7 |
| tok/s | 25.9 | 18.4 | 13.8 |

Unlike Qwen4, Inkling's decode slows as context grows. Its 8 global-attention
visits read the full KV every token (32 KiB per token across them). Qwen4's QSA
caps what attention reads.

## Prefill

| context (chunk) | 8k (8192) | 64k (16384) | 128k (16384) |
|---|---:|---:|---:|
| tok/s, overall | 3,238 | 2,396 | 1,755 |
| last chunk | 2.5 s | 8.7 s | 13.6 s |

The per-chunk time grows with context for the same reason: global attention is
dense. At short context, the release gate measured 2,773 tok/s (len 1,024) and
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

| | time |
|---|---:|
| cold, engine load (all weights, eager) | 5.05–5.25 s |
| cold, first token (8-token prompt) | 5.17–5.37 s |
| cold, every weight on the device | 5.21–5.40 s |
| `tenyak-hold` load | 3.0 s (19.0 GiB) |
| warm (holder running), process wall to first token | 2.3–3.3 s |

Commands: `tools/coldcache` then `ctxbench --len 8 --wait-resident`, run
inside one exclusive lease. Inkling's runner promotes every weight up front,
so the first token arrives only once all weights are loaded. The holder saves
less here than on Qwen4.

## Correctness (the `v0.8.0` gate)

- `forwardcheck` against the FP32+W4A4 oracle: 436/436 pass.
- `rowinv --t 8`: 0 of 200,058 logits differ across 48 visits.
- Image processor: 0 bit mismatches against HF. `visioncheck`: cos 0.99965.
- DSpark matches its oracle token for token. Speculative output equals plain
  output (`schedcheck`, `structcheck`, `mmcheck --spec`, `forkcheck`,
  `prefixcheck`).
