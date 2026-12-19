# NemoChonk-Nano-95B-A7B

[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
as shipped: MXFP4 experts, MXFP8 attention and FFN, BF16 for the rest, 52.8 GiB
resident. Chat and text completions with plain decoding; no MTP, images or prefix cache yet.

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

One known difference: we round the expert inputs to MXFP8, the precision the model
was trained at, while the fork keeps them in BF16 on this GPU.
