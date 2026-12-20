# NemoChonk-Nano-95B-A7B

[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
as shipped: MXFP4 experts, MXFP8 attention and FFN, BF16 for the rest, 52.8 GiB
resident. Text and images, reasoning effort, tool calls, the prefix cache, 1M
context and the built-in MTP drafter. How it works: [DESIGN.md](../DESIGN.md#24-nemochonk-nano-95b-a7b).

Measured 2026-12-20 under `tools/gpu --exclusive`, with the default FP8 KV:
speculation at `bddc72ac`, the rest at `a25146e5` (same kernels). Method and
hardware: [README](README.md).

## Speed

Plain decode and prefill by context, real text (`ctxbench --drafter off --chunk 8192
--decode 256 --warm-first --prompt TEXT`):

| context per stream | 8k | 32k | 128k |
|---|---:|---:|---:|
| prefill, 1 stream | 3,956 tok/s | 3,778 | 3,477 |
| prefill, 4 streams | 3,971 tok/s | 3,781 | 3,490 |
| decode, 1 stream | 34.5 ms/token (29.0 tok/s) | 35.0 (28.6) | 35.1 (28.5) |
| decode, 4 streams, total | 78.2 tok/s | 77.9 | 74.4 |

The gate's `ctxbench` rows use synthetic tokens, which decode faster at 4 streams
(81.8 tok/s at 8k).

### Speculation

Both drafters are on by default and change no output token: the MTP head, and
prompt lookup, which proposes text that already occurred in the prompt or the reply.
`multibench`, 384 tokens (256 for several streams), total tok/s:

| prompt | plain | MTP only | default (MTP + lookup) |
|---|---:|---:|---:|
| prose | 28.9 | 43.3 | 43.1 |
| code | 29.0 | 42.1 | 42.4 |
| math | 28.4 | 52.0 | 51.9 |
| JSON | 29.0 | 50.1 | 49.9 |
| Chinese | 28.9 | 35.2 | 35.8 |
| agent: edit a file | 28.6 | 47.9 | 48.4 |
| agent: edit a Rust file | 28.5 | 51.4 | **65.9** |
| agent: write a diff | 28.6 | 46.4 | 47.1 |
| agent: write a file | 28.4 | 45.4 | 44.4 |
| 2 streams | 49.9 | 65.9 | 66.1 |
| 4 streams, mixed | 79.8 | 89.3 | 91.1 |
| 4 streams, agent edits | 73.4 | 95.0 | 97.0 |

- **MTP.** One layer applied up to three times. One stream plans each step's draft
  length from the head's own confidence (scaled by 0.6 to match what is accepted) and
  the measured cost of a verify: 36.3 / 40.8 / 45.7 / 56.2 / 72.8 ms for 1 / 2 / 4 / 8 / 16
  rows. Several streams share a cap of 2 (two streams) or 1 (more).
  `--spec-k` and `TENYAK_SPEC_MTP_K` still fix the length.
- **Draft head.** Drafts are scored with a 4-bit copy of the output head, built at
  load, and its best 64 candidates are rescored with the real one. It covers the first
  131,072 token ids, and all 262,144 when a text uses the rest.
- **Lookup.** `TENYAK_LOOKUP=0` turns it off.
- **Lossless packing.** The large BF16 matrices are read in a 24% smaller lossless form
  during decode (4.36 GiB extra memory, skipped when memory is short).

## Next-turn latency

`prefixbench --history 8192,32000,65536`, time to first token:

| history | cold | next turn, cached | regenerate, cached |
|---|---:|---:|---:|
| 8,192 | 2.17 s | **0.29 s** (8,255 of 8,512 tokens) | 0.05 s |
| 32,000 | 8.39 s | **0.31 s** (32,063 of 32,320) | 0.05 s |
| 65,536 | 17.70 s | **0.31 s** (65,599 of 65,856) | 0.05 s |

A snapshot of the running state is 27.1 MiB, whatever the context.

While three agents decode and a fourth client sends an uncached 64k prompt, the agents'
tokens arrive 296 ms apart on average (p99 588 ms) and the long prompt's first token
comes after 38.4 s ([method](README.md#mixed-load-latency-105)).

## Verified maximum context (4 slots)

`tools/maxctx` long runs ([method](README.md#verified-maximum-context)): one long
real-text prompt beside three streaming chats, drafter, vision and prefix store on. The v0.11.0 release runs
(2026-12-21, `767864f4`); the first runs on `44986445` gave 23.28 and 15.90 GiB.

| KV | `--max-len` | start (GiB) | min (GiB / phase) | coding | prompt tokens / wall (s) |
|---|---:|---:|---:|---|---:|
| fp8 (default) | 1M (model max) | 115.64 | **22.92** / long | dense | 728,083 / 537 |
| bf16 | 768k (786,432) | 116.42 | **16.01** / long | dense | 554,128 / 381 |

The vision weights load with the first image, so a server that has seen one has
about 3 GiB less than this table shows.

## Images

PNG and JPEG, up to 1,540 pixels a side (3,025 tokens); larger ones are scaled down.
A 640×480 photo with a short question takes about 0.45 s to the first token.

Against vLLM (`nightly-9192bb29`) on that photo and "Describe this image.":

| | result |
|---|---|
| prompt token ids | 451, identical |
| image embeddings, relative error against fp32 | 0.200; vLLM 0.199 |
| 128 tokens of vLLM's greedy answer, scored by us | same top token at 120; mean \|Δ logprob\| 0.052 (its own two runs: 0.027) |

## Correctness

Mistral's vLLM fork is not repeatable on this machine: the same greedy prompt gives
different text after 7 to 35 tokens on three of four prompts. So the comparison is by
layer and by likelihood, not by token. The gate's `nemochonk` stage runs all of it.

| check | result |
|---|---|
| tiny random model against PyTorch, trunk, drafter and vision | pass |
| real weights, layer by layer against captured values | pass |
| mean NLL on 16,384 tokens of text | 2.1614; the fork's two runs gave 2.1623 and 2.1613 |
| mean per-token difference from the fork | 0.094; between the fork's own two runs 0.084 |
| FP8 KV against BF16 KV, same text | same top token at 94.9%, mean NLL −0.003; one-by-one decoding differs from prefill by as much |
| speculation, prefix cache, snapshots, forks, real weights | bit-identical to plain, cold and split runs |

One known difference: we round the expert inputs to MXFP8, the precision the model
was trained at, while the fork keeps them in BF16 on this GPU.
