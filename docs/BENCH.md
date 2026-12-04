# Measured performance — tenyak-engine on Qwen4-35B-A3B

Hardware: NVIDIA GB10 (sm_121), 48 SMs, 24 MB L2, 121.7 GiB unified memory, no swap.
Copy bandwidth 223 GB/s, read bandwidth 235 GB/s (measured).
All numbers below are **warm** (second pass), single process, GPU uncontended.
A cold first forward streams 67.7 GiB of weights from disk at ~1.1 GB/s and costs
56–81 s; never compare a cold run against a warm one.

Reproduce:

```bash
export PATH=/usr/local/cuda-13.0/bin:$PATH
export TENYAK_KERNEL_DIR=$PWD/kernels
export TENYAK_KERNEL_FILES=tenyak_shim.cu,tenyak_ops.cu,tenyak_ple.cu,tenyak_gdn.cu,tenyak_qsa.cu,tenyak_moe.cu,tenyak_vision.cu
cargo build --release -p tenyak-cuda -p tenyak-engine
```

## Load

| | |
|---|---|
| engine construction (mmap + index + buffers) | 390–530 ms |
| first forward, cold (67.7 GiB of weights from disk) | 56–81 s |
| n-gram PLE table (38.1 GiB) | never copied; streamed per token |

Cold boot is **disk-bound, not engine-bound**: construction is sub-second, and the
67.7 GiB of resident weights (60.0 GiB routed experts + 4.2 GiB dense + 1.9 GiB
embed/lm_head + 1.6 GiB MTP) dominate. Warming only the dense path at boot
(6.1 GiB, ~5 s) and streaming experts lazily would cut time-to-first-token to
roughly 7 s at the cost of slower early tokens — not yet implemented.

## Prefill and decode, 1 stream

| context | prefill | decode |
|---|---|---|
| 1,024 | — | 50.9 ms/token (19.7 tok/s) |
| 16,384 | 17.27 s / 16,384 tok = **948.8 tok/s** (1.054 ms/token) | **79.3 ms/token** (12.6 tok/s) |
| 32,768 | 4.0–4.2 s per 2048-token chunk (~490–510 tok/s) | not measured |

Decode cost grows with context because the QSA indexer must score
`context / 4` groups to pick its 2048-group budget: 50.9 ms/token at 1k versus
79.3 ms/token at 16k.

## Many parallel streams (32 streams, context 1,024, 40 layers)

| | batched | sequential | speedup |
|---|---|---|---|
| prefill 32 × 128 tokens | 1.874 s (0.46 ms/token) | 5.574 s (1.36 ms/token) | **2.97×** |
| decode, 16 steps | 174.91 ms/step, **182.9 tok/s**, 5.47 ms/token | 1628.36 ms/step, 19.7 tok/s, 50.89 ms/token | **9.31×** |

Batching 32 streams costs only 3.4× the wall time of one stream for 32× the
tokens, which confirms the decode step is **weight-bandwidth-bound**: the MoE
experts and dense projections are read once for the whole batch.

## Memory plan and concurrent streams

State is 61.6 MiB fixed per sequence plus 20.62 KiB per token, dominated by the
10 full-attention layers' KV cache (2 KV heads × 256 head_dim × 2 bytes × 2 for
K and V × 10 layers = 20,480 B/token) plus 640 B/token of pooled indexer keys.
Weights resident 67.7 GiB, workspace 0.46 GiB at 2048 tokens, leaving ~53.5 GiB
for state. Verified by `memplan`, which really allocates:

| context | state per slot | concurrent streams |
|---|---|---|
| 1,048,576 | 20.69 GiB | **2** |
| 524,288 | 10.37 GiB | **5** |
| 262,144 | 5.22 GiB | 10 |
| 131,072 | 2.64 GiB | 20 |
| 32,768 | 0.70 GiB | 75 |

An NVFP4 KV cache would cut the 20,480 B/token to ~5,760 B/token (4-bit plus a
per-16-element scale), giving roughly 6.25 KiB/token overall and about **8 streams
at 1M** and **16 at 512k**. That is a projection; NVFP4 KV is not implemented.

## Vision tower

Measured with `visioncheck --bench-grid H,W --bench-iters 30`: idle GPU, warm
second pass, best of 30. Host input prep is 0.4 ms; the rest is device time.

| resolution | patches | merged tokens | ms/image |
|---|---|---|---|
| 640×480 | 1,200 | 300 | **55.2** |
| 1024×768 | 3,072 | 768 | 274.9 |
| 1024×1024 | 4,096 | 1,024 | 426.6 |
| 2048×1152 | 9,216 | 2,304 | 2,094.1 |

At 640×480 that is ~1.18 TFLOP in 54.7 ms of device time, or ~21.7 TFLOP/s
overall. **The attention kernel is the bottleneck and is not yet tuned:** 33–35 ms
of the 55 ms (60–64%), running at ~5 TFLOP/s against ~53 TFLOP/s for the
cuBLASLt GEMMs, because it uses FMA rather than tensor cores. It is O(P²), so it
reaches ~93% of the total at 2048×1152. Tensor-core attention is the obvious next
optimisation and has not been attempted.

## Not yet measured

- No comparison against vLLM, SGLang or TokenSpeed on this machine.
- No 512k or 1M context run (memory plan verified, throughput not).
- No MTP speculative decoding (in progress).
- No end-to-end image+text generation run: the vision tower is verified
  stage-by-stage and its embeddings splice into the embedding matrix correctly
  (`visionfwd`, 300/300 rows bit-identical), but no VQA prompt has been decoded.
