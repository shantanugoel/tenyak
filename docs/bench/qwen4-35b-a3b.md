# Qwen4-35B-A3B (BF16 and FP8)

[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (BF16) and
[`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
(FP8 E4M3 routed experts and n-gram table, the rest BF16). Unless a section
says otherwise, numbers are from the `v0.7.0` sweep (`4c6784c`). The `v0.8.0`
perf gate reproduced them within tolerance (16/16 metrics). Method and
hardware: [README](README.md).

## Summary

| metric | BF16 | FP8 |
|---|---:|---:|
| resident weights (+ n-gram table in page cache) | 67.7 GiB (+38.2) | **37.0 GiB** (+19.1) |
| 1 stream, prose: plain / MTP k=2 / DFlash2 / DFlash2 with FP8 drafter (tok/s) | 31.9 / 43.7 / 47.2 / 48.5 | **36.8 / 56.7 / 64.4 / 67.3** |
| 1 stream, code: MTP best k / DFlash2 with FP8 drafter (tok/s) | 55.8 (k=3) / 66.2 | **72.3 (k=4) / 90.7** |
| 4 streams, chat: plain / MTP / DFlash2 (tok/s total) | 68.4 / 76.4 / 82.4 | **92.6 / 101.9 / 105.6** |
| 32 streams, 4k chats, `--kv-cache-gb 8` (tok/s total) | 108.1 | **133.9** |
| plain decode at 8k / 64k / 128k / 256k (tok/s) | 31.3 / 30.3 / 29.2 / 27.9 | **36.2 / 35.0 / 33.6 / 31.8** |
| prefill at 8k / 64k (tok/s) | 5,335 / 5,265 | 5,419 / 5,201 |
| boot: cold first token / cold fully resident / warm first token (s) | 2.48 / 8.19 / 0.84 | **2.45 / 5.26 / 0.67** |

Speculative output (MTP, DFlash2) is token-for-token identical to plain
decoding at 1, 2 and 4 streams (`multibench --cmp`, `tools/gate exact`).

Commands: `multibench --decode 256` (gate prompt sets), `ctxbench --len L
--chunk 8192|16384 --decode 256 --repeat 2 --wait-resident` (pass 2,
`TENYAK_SPEC_K=0`), and `tools/coldcache` followed by `ctxbench --len 8
--wait-resident` for boot.

## Decode

**One stream, plain, by context** (BF16, `d4f7821`):

| context | 8k | 32k | 64k | 128k |
|---|---:|---:|---:|---:|
| ms/token | 31.9 | 32.2 | 32.9 | 33.9 |

Decode runs at 1.13× its weight-read floor: 6.6 GB/token is 28.3 ms at
233 GB/s. QSA reads at most 2,051 KV positions per query, so decode stays
almost flat as context grows.

**Speculative, one stream, by prompt** (BF16, `schedbench`, 256 tokens, ms/token):

| prompt | plain | MTP k=1 | DFlash2 | DFlash2 vs plain |
|---|---:|---:|---:|---:|
| prose | 31.5 | 23.5 | 21.6 | 1.46× |
| code | 31.5 | 22.7 | 15.0 | 2.11× |
| math | 31.5 | 21.4 | 13.0 | 2.43× |
| Chinese | 31.6 | 24.8 | 20.5 | 1.54× |
| 7k-token document | 32.0 | 23.6 | 21.3 | 1.50× |
| **mean of 7** | 31.6 | 23.5 | **18.9** | **1.67×** |

- DFlash2 (`TENYAK_DFLASH=models/dflash2`, 0.74 GiB) drafts up to 7 tokens and
  cuts the draft where its confidence product falls below `TENYAK_DF_TAU` (0.3).
- Each verify row costs about 7.7 ms, because a distinct token reads distinct
  experts. That is why the draft length adapts.
- `TENYAK_DFLASH_FP8=1` makes the draft 8% faster with acceptance unchanged. It
  only pays at 1–2 streams.

**Several streams** (BF16, `multibench`, tok/s total):

| streams | plain | MTP | DFlash2 |
|---|---:|---:|---:|
| 2 (write, code) | 48.8 | 64.8 | 76.3 |
| 4 (write, code, explain, math) | 67.9 | 81.5 | 87.8 |
| 4 raw-text continuations at 7–8k | 69.3 | 76.3 | 74.0 |

A 4-stream step costs 49–56 ms, against 32 ms for one stream: the four tokens
route to mostly different experts.

## Prefill

| context | 8k | 32k | 64k | 128k |
|---|---:|---:|---:|---:|
| BF16 tok/s (chunk 16384) | 5,404 | 5,543 | 5,347 | 4,981 |

- 16,384 is the best chunk and the server's default `--row-budget`. 32,768 is
  slower again.
- Each 8,192-row chunk takes about 1.5 s: MoE about 450 ms (1.15× its floor),
  dense GEMMs 330 ms, hyper-connections 270 ms, GDN 180 ms, QSA 140 ms.
- FP8 halves the MoE time, but prefill is mostly BF16 GEMMs, so FP8 prefill
  matches BF16's.

## Long context

| run | prefill | decode | notes |
|---|---|---|---|
| FP8, 1 × 128k | 4,865 tok/s | 33.2 ms/token | BF16: 4,893 tok/s, 35.3 ms |
| FP8, 1 × 1M | 395 s (2,653 tok/s) | 43.9 ms/token | 82.7 of 121.7 GiB planned |
| FP8, 4 × 256k, DFlash2 | 251 s (4,175 tok/s) | 78.3 tok/s total | largest 4-slot config that fits with bf16 KV and BF16 weights |

- At 512k the QSA indexer is 30% of prefill, and at 1M it is 48%. It is
  traffic-bound and is the main long-context cost.
- Each sequence needs 61.6 MiB of fixed state plus 20.62 KiB per token
  (bf16 KV).
- With BF16 weights, 4 × 512k fits only with `--kv-cache-dtype fp8`. FP8
  weights fit 4 × 512k with bf16 KV (41.5 GiB of KV).

## Serving: prefix cache, store, fork

**TTFT of a chat's next turn.** Turn 2 is the full history plus the reply plus
256 new tokens. Times in seconds (`prefixbench`, `v0.7.0`):

| scenario | BF16 | FP8 | cold, no cache |
|---|---|---|---|
| in-slot, 8k / 32k / 64k history | 0.30 / 0.34 / 0.30 | **0.21 / 0.23 / 0.21** | 1.6 / 6.6 / 13.4 |
| RAM prefix store, 6 convs on 4 slots, 4k / 8k / 32k / 64k | 0.30 / 0.33 / 0.36 / 0.36 | **0.22 / 0.23 / 0.26 / 0.27** | 0.9 / 1.7 / 6.5 / 13.3 |
| `O_DIRECT` NVMe store, 0 GiB RAM, 4k / 8k / 32k / 64k | 0.36 / 0.40 / 0.52 / 0.69 | **0.28 / 0.31 / 0.42 / 0.59** | same (22.6× at 64k) |
| shared system prompt, copied across slots, 16k / 64k | 0.33 / 0.32 | **0.24 / 0.24** | 3.3 / 13.4 |
| `n: 4` fork, all 4 first tokens, 4k / 16k | 0.90 / 2.96 | 0.82 / 2.99 | 2.8 / 11.9 (4 requests) |

- Regenerating a turn resumes 4 tokens from the end and takes 51–54 ms.
- A miss pays one extra split, about 0.2–0.3 s. That is why a message boundary
  becomes a cache point only 2,048 tokens or more past the previous one
  (`--prefix-min-split`).
- The disk tier keeps 0 page-cache pages (`mincore`). Under spill/restore churn
  it costs nothing: 4-stream decode measured 92.5 tok/s against 88.3 for the
  RAM store. A concurrent `O_DIRECT` read costs decode 0.0–0.2%.
- Over HTTP (8 chats, 4 slots, `--prefix-cache-gb 4`), later turns take
  157–171 ms against 893 ms without the store.

**Decode next to a long prefill** (BF16 with DFlash2: a 600-token decode while
a 31k prompt prefills):

| `TENYAK_DECODE_STEPS` | decode alone | decode during the prefill | prefill rate |
|---|---:|---:|---:|
| 0 | 30.8 tok/s | 2.5 tok/s | 2,262 tok/s |
| **2 (default)** | 29.7 | **8.4** | 1,927 |
| 3 | 31.6 | 9.9 | 1,746 |

## Concurrency: pooled KV

| | dense, 4 × 128k | pooled, 32 × 128k, `--kv-cache-gb 8` |
|---|---|---|
| state allocated | 11.58 GiB | 9.92 GiB |
| backed at peak (32 × 4k prompts) | 11.58 GiB | **6.74 GiB** |
| decoding at once | 4 | **32** |
| decode, 32 requests (BF16, MTP) | 64.5 tok/s | **121.9 tok/s** (`v0.7.0`: 108.1 BF16, 133.9 FP8) |

- Pooled and dense run at the same speed when slots are few: within the
  run-to-run spread for 8k/64k prefill, decode, and 1- and 4-stream multibench.
- At 16 or more sequences, multi-sequence speculation turns off.

## Quantised KV cache (`--kv-cache-dtype`)

| | bf16 | fp8 | nvfp4 (experimental) |
|---|---|---|---|
| KiB/token (with MTP head) | 22.69 | 12.03 | 7.22 |
| streams at 128k / 512k / 1M | 12 / 3 / 1 | 33 / 8 / 4 | 54 / 14 / 7 |
| argmax agreement, essay / War and Peace 128k | 92.6% / 90.3% (floor) | 92.6% / 90.0% | 90.9% / 88.3% |
| decode 8k / 128k, ms/token | 32.17 / 34.08 | 32.04 / 33.81 | 32.05 / 33.84 |
| prefill 8k / 128k, tok/s | 5,388 / 4,956 | 5,406 / 4,917 | 5,326 / 4,793 |

- fp8 stays inside bf16's own chunk-size noise floor at every length.
- nvfp4 is about 2 points below that floor, with no drift over context.
- Both formats are about capacity. Speed matches bf16, because decode reads at
  most 2,051 positions.

## FP8 checkpoint quality and kernels

- `nllcheck` against BF16: 91.1% argmax agreement. BF16's own noise floor is
  92.7%.
- Mean NLL shift: −0.0066 for FP8, against −0.0052 for the floor.
- The FP8 expert kernels are bit-identical to the BF16 kernels run on the
  dequantised weights.
- `moe_decode` at T = 1 / 4 / 16: 0.143 / 0.462 / 1.444 ms. BF16 takes
  0.243 / 0.851 / 2.786 ms.

## Features: what they cost

| feature | cost |
|---|---|
| structured outputs, JSON schema (1 / 4 streams, MTP) | 43.6 → 42.7 / 89.2 → 87.3 tok/s; the any-text grammar costs within 1% |
| `prompt_logprobs` | +101–103 µs per prompt token (+37–39% prefill) |
| `logprobs` with `top_logprobs` 20 | +1.5% decode |
| `n: 4` | one prefill; the copies add about 2 ms |

## Boot

| | BF16 | FP8 |
|---|---:|---:|
| cold, first token (8-token prompt) | 2.48 s | 2.45 s |
| cold, every weight on the device | 8.19 s | 5.26 s |
| warm, first token (`tenyak-hold` running) | 0.84 s | 0.67 s |

- A cold boot is disk-bound: about 10.8 GB/s, a 6.7 s floor for BF16.
- A short prompt promotes only the experts it routes to. The background warmer
  streams the rest.
- There is no warm boot from the page cache: the store evicts each tensor's
  page-cache copy after promoting it, so a restart is cold. `tenyak-hold` is
  the warm path.

## Vision tower

| resolution | patches | encode (ms) |
|---|---:|---:|
| 640×480 | 1,200 | 27.2 |
| 1024×1024 | 4,096 | 150.1 |
| 2048×1152 | 9,216 | 672.5 |

- Hand-written bf16 MMA flash attention: 2.0–3.1× faster than the FMA kernel
  it replaced.
- The image processor is bit-exact against HF (0 of 1.84M values differ).

## Correctness

The recorded results of the last full gate: `git notes --ref=gate show HEAD`.
The numbers that say how close the engine is to upstream:

- `forwardcheck` real, 40 layers, un-injected: 653/653; tiny: 68/68.
  `mtpcheck` 23/23 on both.
- `mmcheck` against HF bf16, image prompt: `pixel_values` bit-identical,
  48/48 greedy tokens, mean |Δlogit| 0.50 (text prompts 0.19–0.22). Video
  prompt: |Δlogit| 0.46, greedy identical for 28/48 tokens, then a flip at a
  0.5-logit gap.
- `logprobcheck` against HF: max |Δlogprob| 2.41 / 1.81 (mean 0.45 / 0.35) on
  two real prompts, inside the 2·max|Δlogit| bound.
- `visioncheck` 92 stages, 7 negative controls rejected; `visionfwd` 300/300
  image rows bit-identical.
- `jpegcheck` 231/231 files bit-identical to Pillow; `videoproccheck` 11
  clips bit-identical to transformers.
- `decodecheck` 411/414: three known tiny-magnitude DeltaNet misses
  (`docs/DEVELOPING.md`).
- lm-eval-harness 0.4.13 `arc_easy --limit 200`: acc 0.815, acc_norm 0.795.
