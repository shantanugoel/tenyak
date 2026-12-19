# NemoChonk-Nano-95B-A7B

[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
as shipped: MXFP4 experts, MXFP8 attention and FFN, BF16 for the rest, 52.8 GiB
resident. Chat and text completions with plain decoding and its built-in MTP
drafter (depth 1-3), the prefix cache (snapshots, RAM and O_DIRECT stores,
reply snapshots, `n > 1` forks and pooled KV), and 1M context. The checkpoint
has a vision tower; it is not supported yet.

Measured 2026-12-19 at `2d23f686`, FP8 KV, under `tools/gpu --exclusive`. Method and
hardware: [README](README.md). These are not gate baselines yet. The
8k rows were re-measured at `f3167b3d` and stayed within 1%.

## Speed

`ctxbench --drafter off --chunk 8192 --decode 256 --repeat 2 --warm-first`, pass 2,
weights held by `tenyak-hold`:

| context per stream | 8k | 32k | 128k |
|---|---:|---:|---:|
| 1 stream, decode | 41.6 ms/token (24.1 tok/s) | 41.8 (23.9) | 42.6 (23.5) |
| 4 streams, decode, total | 69.6 tok/s | 68.5 | 66.3 |
| 1 stream, prefill | 3,009 tok/s | 2,924 | 2,767 |
| 4 streams, prefill | 3,021 tok/s | 2,925 | 2,771 |

The first prefill of a process is slower (2,729 tok/s at 8k), because the GPU
libraries load on first use.

The held-weight 1x8k and 4x8k rows were remeasured after adding the prefix
cache (`ctxbench --drafter off --len 8192 --chunk 8192 --decode 256 --repeat 2
--warm-first`, pass 2; before/after with the same `tenyak-hold`): 1 stream
prefill 2,987.0 vs 2,987.1 tok/s, decode 42.05 vs 42.25 ms/token; 4 streams
prefill 2,996.4 vs 3,001.8 tok/s (-0.18 %), decode 69.2 vs 69.1 tok/s aggregate
(14.44 vs 14.46 ms/token).  No row lost more than 1 %. After the MTP drafter
landed, the same plain `--drafter off` rerun measured 41.46 ms/token (24.1
tok/s), 70.3 tok/s at 4 streams, and 2,995 / 3,002 tok/s prefill (logs
`tmp/nemo-mtp/engine/ctxbench-off-rerun-*.log`); plain decode is unchanged.

### MTP drafter

One sparse-attention MoE layer (`mtp_layers.0`, its KV/indexer rows are the
ninth sparse slice), applied up to depth 3 with the shared target embedding and
head. The draft head scores the first 131,072 token ids (95.9% of tokens on a
measured English/code/Chinese/tool-JSON sample; `tmp/nemo-mtp/draft-prefix-share.log`);
when a sequence's recent share past that prefix is over 5% (25% with several
streams) the scheduler falls back to the full vocabulary. Norms match the
reference's two-round bf16 semantics (including the unrounded FP32 sums for
the fused post-attention and final norms). `--spec-k` sets a fixed depth for one
stream (default 2); several streams use the scheduler's shared MTP cap (2 at
≤ 2 streams, 1 above, `TENYAK_SPEC_MTP_K` overrides) with per-sequence adaptive
planning. Step cost is the measured verify time for 1/2/4/8/16 rows at 8k
(41.8/46.2/51.0/60.6/74.6 ms; `tmp/nemo-mtp/engine/verify-times-8k.log`).

`multibench`, FP8 KV, held weights, decode 256, pass 2. Primary prompt sets:
1x `write`; 2x `write,code`; 4x `analyze,zh,longdoc,write`. "fixed" holds the
requested depth with `TENYAK_SPEC_CALIB=1e6`; "adaptive" is `--spec-k 3` with
default calibration (the 1-stream path has no multi-stream planner and stays
at depth 3). Outputs were token-identical to plain in every row.

| streams | plain | default (2 / 2 / 1) | fixed k=1 | fixed k=2 | fixed k=3 | adaptive cap 3 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 24.93 | 32.39 | 32.62 | 33.78 | 32.54 | 32.57 |
| 2 | 44.26 | 53.40 | 53.78 | 53.92 | 49.44 | 53.00 |
| 4 | 72.52 | 76.52 | 77.34 | 71.96 | 65.25 | 73.39 |

Default per-spec-step split (verify / rollback / head sync / draft, ms) and
accepted draft tokens: 1 stream 48.62 / 0.84 / 0.79 / 8.87, 122 accepted over
133 steps; 2 streams 58.46 / 1.39 / 1.49 / 9.79, 246 accepted of 453 drafted;
4 streams 66.91 / 1.44 / 2.72 / 6.11, 370 accepted of 584 drafted. Fixed-depth
acceptance rates per drafted token were 1 stream 62.8 / 48.1 / 38.1% and
4 streams 59.2 / 42.2 / 32.5% for k=1/2/3 (`multibench-mtp-*.log`).

Two other prompt sets (agent chat prompts at 1-3k context and `ctx8k-a..d` at
7-8k, decode 128) confirm there is no single best depth: the agent set favoured
k=3 (1x 36.76, 2x 48.00) and k=2 at 4 streams (83.08) over the default
(34.83 / 46.64 / 78.04); `ctx8k` favoured k=1 (32.05 / 53.97 / 80.94) over the
default (30.62 / 51.56 / 80.94). The defaults above are kept until the cheaper
draft head changes the balance; `TENYAK_SPEC_MTP_K` and `--spec-k` remain the
existing knobs. Prefill with the drafter on adds only the MTP KV fill: on the
7-8k set pass-2 prefill+first-token times were 2,400.9 vs 2,403.5 ms (1x),
4,932.6 vs 4,915.1 ms (2x, +0.36%) and 9,815.3 vs 9,835.0 ms (4x).

## Serving: prefix cache and forks

`prefixbench --history 8192,32000,65536` (one slot, FP8 KV, one 64-token reply
and 256 new tokens in the next turn) measures TTFT:

| history | turn 1 (cold) | turn 2, cache off | turn 2, cached | regenerate, cached |
|---|---:|---:|---:|---:|
| 8,192 | 2.76 s | 2.86 s | **0.378 s** (8,255 of 8,512) | 0.074 s |
| 32,000 | 10.58 s | 10.70 s | **0.389 s** (32,063 of 32,320) | 0.077 s |
| 65,536 | 22.14 s | 22.49 s | **0.393 s** (65,599 of 65,856) | 0.076 s |

A snapshot is the live GDP bank and conv history of all 32 GDP layers, 28,409,856
bytes (27.09 MiB) per slot; `prefixbench --snapshot-copy 1000` measures the
production `Engine::copy_running` copy at **0.804 ms** per snapshot (35.4 GB/s
including the 64 piece launches).  The real checkpoint passes `prefixcheck`
(including the RAM store, the O_DIRECT disk tier, reply snapshots, copy from a
busy slot and negative controls) and `forkcheck` (`n = 4` at once and `n = 6`
on 4 slots, bit-identical to split requests); its mean NLL on 16,384 tokens at
chunk 8,192 is 2.164110 (unchanged after MTP).  `serve_e2e.py` on the real model
with the drafter on passes, including 204 draft tokens / 128 accepted and the
JSON whitespace-schema cases.  The tiny checkpoint runs the shared
prefix/fork/KV pool/scheduler/batch/row-invariance/determinism/graph/verify
checks at both FP8 and BF16 KV in the gate's `fast` stage; its MTP sections
keep the head in step after every cache hit and fork.

**1M context** (one slot of 1,048,576, through `tenyak-serve`): a 1,048,512-token
prompt took 579 s (1,811 tok/s), then 46.5 ms/token. The answer had all three
numbers hidden in the prompt.

## Memory

| | planned peak | measured |
|---|---:|---:|
| 4 × 256k, every slot filled, `ctxbench` with a 32,768-row budget, drafter on | 72.36 GiB | 72.41 GiB, 44.1 GiB still free |

`memplan` without the drafter plans 70.00 GiB (conv history has two banks per
slot, and the prefix cache pool is included); with the MTP drafter on it plans
72.36 GiB: +1.68 GiB MTP weights, +0.64 GiB state (the appended sparse
KV/indexer slice), and +0.04 GiB for the verify record, MTP workspace and
pending state (`tmp/nemo-mtp/engine/memplan-4x256k-{off,mtp}.log`,
`boot-4x256k-mtp.{log,json}`).  The 0.05 GiB difference is memory the plan
cannot itemise (CUDA context and libraries); the shared 3.56 GiB startup
allowance covers it.
At the server's default of 16,384 rows the same configuration plans 64.5 GiB.

## Correctness

Mistral's fork is not repeatable on this machine: the same greedy prompt gives
different text after 7 to 35 tokens on three of four prompts. So the comparison is
by layer and by likelihood, not by token.

| check | result |
|---|---|
| tiny random model against PyTorch (`forwardcheck`) | pass |
| real weights, layer by layer against captured values (`forwardcheck`) | pass |
| mean NLL on 16,384 tokens of text | 2.1641; the fork's two runs gave 2.1623 and 2.1613 |
| mean per-token difference from the fork | 0.093; between the fork's own two runs 0.084 |
| prefill in chunks of 1,024 or 8,192 | same NLL and same top token at all 16,384 positions |
| last 512 tokens decoded one by one | mean NLL 2.1643; same top token as prefill at 479 of 512 |
| prefix cache, store, snapshots, forks (`prefixcheck`, `forkcheck` on the real weights) | pass, bit-identical to cold/split references |
| tiny MTP goldens (`forwardcheck` on `tiny-mtp`: prefill/decode/partial, with deliberate fault) | pass; 48/48 draft tokens, 311/311 greedy tokens; KV, indexer, scores, top-k and scales bit-exact; worst rel L2 3.49e-2 (`shared_output`, bound 4.3e-2) and 6.84e-3 logits (bound 4.9e-2); verify rows == 1-row decoding and accept-1 rollback == plain state, bit-identical (oracle verify target greedy 3/4; the tiny random model amplifies one bf16 embedding ulp to 0.08-0.23 rel L2 logits) |
| MTP verify / scheduler / prefix / fork (`verifycheck`, `schedcheck`, `prefixcheck`, `forkcheck` tiny-mtp, both KV formats) | pass; speculative output token-identical to plain; every cache hit and fork keeps the MTP head in step |
| `serve_e2e.py` real model, drafter on | pass (204 draft tokens, 128 accepted; JSON schema whitespace cases) |

One known difference: we round the expert inputs to MXFP8, the precision the model
was trained at, while the fork keeps them in BF16 on this GPU.
