# NemoChonk-Nano-95B-A7B

[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
as shipped: MXFP4 experts, MXFP8 attention and FFN, BF16 for the rest, 52.8 GiB
resident. Chat and text completions with plain decoding, the prefix cache
(snapshots, RAM and O_DIRECT stores, reply snapshots, `n > 1` forks and pooled
KV); no MTP or images.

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

Batch 2 remeasured the held-weight 1x8k and 4x8k rows after adding the prefix
cache (`ctxbench --drafter off --len 8192 --chunk 8192 --decode 256 --repeat 2
--warm-first`, pass 2; before/after with the same `tenyak-hold`): 1 stream
prefill 2,987.0 vs 2,987.1 tok/s, decode 42.05 vs 42.25 ms/token; 4 streams
prefill 2,996.4 vs 3,001.8 tok/s (-0.18 %), decode 69.2 vs 69.1 tok/s aggregate
(14.44 vs 14.46 ms/token).  No row lost more than 1 %.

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
chunk 8,192 is 2.164110.  The tiny checkpoint runs the shared prefix/fork/KV
pool/scheduler/batch/row-invariance/determinism/graph checks at both FP8 and
BF16 KV in the gate's `fast` stage.

**1M context** (one slot of 1,048,576, through `tenyak-serve`): a 1,048,512-token
prompt took 579 s (1,811 tok/s), then 46.5 ms/token. The answer had all three
numbers hidden in the prompt.

## Memory

| | planned peak | measured |
|---|---:|---:|
| 4 × 256k, every slot filled, `ctxbench` with a 32,768-row budget | 69.5 GiB | 71.0 GiB, 45.9 GiB still free |

The difference is memory the plan cannot itemise (the CUDA context and libraries);
the shared 3.56 GiB startup allowance covers it.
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

One known difference: we round the expert inputs to MXFP8, the precision the model
was trained at, while the fork keeps them in BF16 on this GPU.
