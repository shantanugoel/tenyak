# NemoChonk-Nano-95B-A7B

[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
as shipped: MXFP4 experts, MXFP8 attention and FFN, BF16 for the rest, 52.8 GiB
resident. Chat and text completions with plain decoding and its built-in MTP
drafter (depth 1-3), the prefix cache (snapshots, RAM and O_DIRECT stores,
reply snapshots, `n > 1` forks and pooled KV), 1M context and image input
through the checkpoint's Pixtral vision tower and patch merger.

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

One sparse-attention MoE layer (`mtp_layers.0`, with its own sparse KV/indexer
bank as an `AuxId::MtpKv` aux bank), applied up to depth 3 with the shared
target embedding and head. The draft head is a 4-bit copy of the BF16 output
head (blocks of 64, fp32 scales) built on the GPU at load when the drafter is
on, from the BF16 weights (no file on disk). Each depth scores the draft
columns with that copy, takes its approximate top 64, rescores those rows
exactly with the BF16 head, takes the argmax from the exact scores (ties to the
lowest id), and computes confidence as the softmax over the exact candidate
scores and the approximate scores for the rest, all on the GPU. A fixed-depth
single-stream round keeps the next token on the GPU across depths and reads
back once; multi-stream adaptive rounds read the small token/confidence pair
per depth.

The default draft columns remain the first 131,072 token ids (95.9% of tokens
on a measured English/code/Chinese/tool-JSON sample;
`tmp/nemo-mtp/draft-prefix-share.log`); when a sequence's recent share past
that prefix is over 5% (25% with several streams) the scheduler falls back to
all 262,144 ids, which the full copy supports. A 4-bit copy over the full
vocabulary was left in the fallback because scoring it costs about 2.2 ms
against about 0.9 ms for the prefix (the offline screen and the 2- versus
4-bit table are recorded in the draft notes). Norms match the reference's two-round
bf16 semantics (including the unrounded FP32 sums for the fused
post-attention and final norms). By default one stream plans each step's depth
with the shared confidence planner, using the 4-bit head confidence scaled by
0.6 to match observed acceptance; `--spec-k` sets a fixed depth. Several
streams use the same planner with the shared MTP cap (2 at ≤ 2 streams, 1
above, `TENYAK_SPEC_MTP_K` overrides). Step cost is the measured verify time
for 1/2/4/8/16 rows at 8k (36.3/40.8/45.7/56.2/72.8 ms;
`tmp/nemo-decode3/stepcost/verify-times-8k-before.log`), and the MTP cache
fill skips its unused query projections. Measured after the coded weights and
decode changes: plain 1x8k 35.11 ms/token (before 36.49), 4x8k 82.8 tok/s
aggregate (before 80.1), six prompts + agent-edit-rs at one stream all faster
than fixed k=2 (43.16/43.11/53.52/50.36/35.31/47.75/51.47 tok/s for
write/code/math/json/zh/agent-edit/agent-edit-rs before 39.82/40.19/49.28/45.88/32.96/45.35/48.17),
2 streams 66.17 (before 62.64), 4 streams 89.39 (before 84.58), prefill 1x8k
unchanged; logs `tmp/nemo-decode3/final/`.

`multibench`, FP8 KV, held weights, decode 256, pass 2. Primary prompt sets:
1x `write`; 2x `write,code`; 4x `analyze,zh,longdoc,write`. "fixed" holds the
requested depth with `TENYAK_SPEC_CALIB=1e6`; "adaptive" is `--spec-k 3` with
default calibration (the 1-stream path had no planner before the change
above). Outputs were token-identical to plain in every row
(`tmp/nemo-draft2/mbB/`).

| streams | plain | default (2 / 2 / 1) | fixed k=1 | fixed k=2 | fixed k=3 | adaptive cap 3 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 24.33 | 35.49 | 33.39 | 35.46 | 35.50 | 35.58 |
| 2 | 43.12 | 58.54 | 57.24 | 57.45 | 57.13 | 58.41 |
| 4 | 70.94 | 80.60 | 79.89 | 79.78 | 79.84 | 80.30 |

Default per-spec-step split (verify / rollback / head sync / draft, ms) and
accepted draft tokens: 1 stream 48.54 / 0.15 / 1.17 / 4.10, 122 accepted over
133 steps; 2 streams 58.04 / 0.45 / 1.94 / 4.45, 246 accepted of 453 drafted;
4 streams 66.75 / 0.54 / 3.09 / 2.86, 370 accepted of 584 drafted
(`tmp/nemo-draft2/mbB/{1x,2x,4x}.default.log`). Fixed-depth acceptance rates
per drafted token were 1 stream 62.8 / 48.1 / 38.1% and 4 streams
59.2 / 42.2 / 32.5% for k=1/2/3. The cheaper head leaves the defaults
unchanged: over the six text types (512 tokens, k=1/2/3 before/after,
`tmp/nemo-draft2/speed/`) k=2 still led single-stream tok/s (mean 37.8 against
37.2 for k=3), and at four streams the default cap 1 measured 80.60 tok/s
against 81.35 with `TENYAK_SPEC_MTP_K=2` (within noise, not adopted). A draft
depth now costs about 2.15 ms instead of ~4.6 ms: ~1.1 ms reading the 0.23 GB
4-bit copy, ~0.13 ms top-k and exact rescore, and ~0.9 ms for the MTP layer.

Two other prompt sets (agent chat prompts at 1-3k context and `ctx8k-a..d` at
7-8k, decode 128) confirmed no single best depth before the cheaper head; the
defaults are now the per-step planner above, and `TENYAK_SPEC_MTP_K` and
`--spec-k` remain the existing knobs. Prefill with the drafter on adds only the MTP KV fill: on the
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

## Image input

The vision tower, row-wise Mistral placeholders, scheduler spans, memory plan,
MTP drafter and server path are checked in the tiny-model gate rows and on the
real weights (`visioncheck`, `visionfwd`, `prefixcheck`, `serve_e2e.py` with the
drafter on and off: base64 one and several images, streaming, and an image then
follow-up turn resuming from the prefix cache).  End-to-end reference on the
deterministic `photo_640x480` case (640x480, grid 1x36x46, 1656 patches / 414
merged tokens) with prompt "Describe this image." against vLLM main
`nightly-9192bb291ca9f67c264152a46458a9dbf97daf48`, greedy, 128 generated
tokens, two runs (kept in `refdata/nemochonk/real-image/`):

| comparison | result |
|---|---|
| prompt token ids (Mistral v15 chat + image expansion) | 451 tokens, identical |
| projected image embeddings, rel L2 vs fp32 | vLLM 0.1990, engine 0.1998; floor (served oracle vs fp32) 0.1893, 2x bound 0.3786; vLLM vs engine 0.1178 (cos 0.9930) |
| logprobs on the reference's 128 greedy tokens | mean \|Δ logprob\| 0.0516, mean NLL 0.4902 (vLLM) vs 0.5133 (engine), shift -0.0232, top-1 agrees 120 of 128, engine rank 1 on 120 of 128, top-20 Jaccard 0.908 |
| reference repeatability | runs differ from token 55 on; on their 55-token common prefix mean \|Δ logprob\| 0.0269 |

The logprob difference is in the range of the text comparison (mean \|Δ logprob\|
0.023-0.070 on vLLM's own greedy tokens over code/write/math/zh, and 0.093 on
the 16k prompt NLL).  The vLLM run captures the reference's per-step top-20
logprobs and projected embeddings; the engine side is teacher-forced on the
reference tokens with the same processed image.

## Memory

| | planned peak | measured |
|---|---:|---:|
| 4 × 256k, every slot filled, `ctxbench` with a 32,768-row budget, drafter on | 72.78 GiB | not re-measured (72.41 GiB before the draft-head copy) |

`memplan` without the drafter plans 70.00 GiB (conv history has two banks per
slot, and the prefix cache pool is included); with the MTP drafter on it plans
72.78 GiB: +1.68 GiB MTP weights, +0.64 GiB state (its own sparse KV/indexer
bank, the same rows as before), +0.04 GiB for the verify record, MTP workspace
and pending state, and +0.42 GiB for the 4-bit draft-head copy and its top-k
scratch (`tmp/nemo-draft2/memplan-afterB-4x256k-{mtp,off}-32k.log`). The
0.05 GiB difference is memory the plan cannot itemise (CUDA context and
libraries); the shared 3.56 GiB startup allowance covers it.
At the server's default of 16,384 rows the same configuration plans 67.72 GiB.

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
| tiny MTP goldens (`forwardcheck` on `tiny-mtp`: prefill/decode/partial, with deliberate fault) | pass; 48/48 draft tokens, 311/311 greedy tokens; KV, indexer, scores, top-k and scales bit-exact; the 4-bit head path runs its exact-rescored candidate scores against the golden BF16 logits (worst rel L2 4.36e-3, bound 4.9e-2); worst layer rel L2 3.49e-2 (`shared_output`, bound 4.3e-2); verify rows == 1-row decoding and accept-1 rollback == plain state, bit-identical (oracle verify target greedy 3/4; the tiny random model amplifies one bf16 embedding ulp to 0.08-0.23 rel L2 logits); `nemoheadcheck` CPU reference covers quantise/score/top-k/rescore with a deliberate fault |
| MTP verify / scheduler / prefix / fork (`verifycheck`, `schedcheck`, `prefixcheck`, `forkcheck` tiny-mtp, both KV formats) | pass; speculative output token-identical to plain; every cache hit and fork keeps the MTP head in step |
| `serve_e2e.py` real model, drafter on and off | pass (with the drafter: 204 draft tokens, 128 accepted; JSON schema whitespace cases; base64 one and several images, streaming parity, image follow-up prefix-cache hit on both) |
| vision tower vs fp32 goldens (`visioncheck` on tiny and real, with deliberate faults) | pass; tiny 200 fields, real 1140 fields; worst photo_640x480 projected rel L2 0.1998 vs 2x bound 0.3786; faults caught |
| image-end-to-end reference (vLLM main, `photo_640x480`, "Describe this image.") | prompt ids identical (451); projected embeddings within the step-2 bound and 0.1178 from each other; reference-token logprobs mean \|Δ\| 0.0516 vs text 0.023-0.070 |

One known difference: we round the expert inputs to MXFP8, the precision the model
was trained at, while the fork keeps them in BF16 on this GPU.
