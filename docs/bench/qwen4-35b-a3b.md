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
| 1 stream, prose: plain / MTP k=2 / DFlash2 (tok/s) | 38.1 / 49.2 / 52.3 | **44.9 / 66.2 / 73.4** |
| 1 stream, code: MTP best k (tok/s) | 55.8 (k=3) | **72.3 (k=4)** |
| 4 streams, chat: plain / MTP / DFlash2 (tok/s total) | 73.7 / 81.0 / 87.6 | **103.2 / 110.8 / 115.4** |
| 32 streams, 4k chats, `--kv-cache-gb 8` (tok/s total) | 108.1 | **133.9** |
| plain decode at 8k / 128k (tok/s), coded dense weights (#60), `3b3d3a1` | 35.4 / 34.4 | **42.7 / 41.1** |
| prefill at 8k / 64k (tok/s) | 5,428 / 5,295 | 5,501 / 5,239 |
| boot: cold first token / cold fully resident / warm first token (s) | 2.42 / 8.20 / 0.84 | **2.38 / 5.21 / 0.67** |

The 1- and 4-stream, prefill and cold-boot cells are `bench/baseline.json` as re-recorded for #121 on
`dd4561a51` (per-metric median of three clean gate runs; runs in [bench/README.md](README.md)). The
code and 32-stream figures, the decode-by-context row and the warm-first-token column were
not re-measured in that baseline run.

Speculative output (MTP, DFlash2) is token-for-token identical to plain
decoding at 1, 2 and 4 streams (`multibench --cmp`, `tools/gate exact`).

Commands: `multibench --decode 256` (gate prompt sets), `ctxbench --len L
--chunk 8192|16384 --decode 256 --repeat 2 --wait-resident` (pass 2,
`--spec-k 0`), and `tools/coldcache` followed by `ctxbench --len 8
--wait-resident` for boot.

## Decode

**One stream, plain, by context** (BF16, decode kernels as of `3b3d3a1`, coded dense weights on):

| context | 8k | 128k |
|---|---:|---:|
| ms/token | 28.22 | 29.10 |

Before the coded copy (`d4f7821`) it was 31.9 / 32.2 / 32.9 / 33.9 ms at 8k / 32k / 64k / 128k, 1.13× the 28.3 ms
floor of 6.6 GB/token at 233 GB/s; the coded weights read 0.86 GB less, so the floor to hold it against is the
bytes-actually-read one (24.8 ms at 8k, 1.14×, below). QSA reads at most 2,051 KV positions per query, so decode
stays almost flat as context grows.

**Coded dense weights** (`TENYAK_CODED`, #60, `63f9bfb`..): the dense BF16 matrices a decode token reads
(`lm_head`, GDN `in_proj_qkv`/`in_proj_z`/`out_proj`, QSA `q_proj`/`o_proj`, PLE, the MTP head) are
also kept as a lossless 12-bit coded copy (1,552 B per 1,024 weights, 0.758× the bytes) that the skinny GEMV
decodes back to the exact BF16 bit patterns: every logit is bit-identical to the BF16 path. One stream, plain
(`--spec-k 0`), `ctxbench --slots 1 --len L --chunk L --decode 256 --repeat 2 --wait-resident`, pass 2,
`tools/gpu --exclusive`, `TENYAK_CODED=0` and `1` alternated twice:

| ms/token | FP8, 512 | FP8, 8k | BF16, 512 | BF16, 8k |
|---|---:|---:|---:|---:|
| `TENYAK_CODED=0` | 27.31 / 27.31 | 27.47 / 27.41 | 31.71 / 31.69 | 32.05 / 31.90 |
| `TENYAK_CODED=1` | 23.31 / 23.29 | 23.52 / 23.58 | 27.42 / 27.42 | 27.69 / 27.72 |
| saving | 4.0 | 3.9 | 4.3 | 4.3 |

113 of 115 candidate matrices are coded (two small matrices (2048×2048 and 2048×4096) exceed the 1 % raw-block rule and stay
raw); the slab is 2.80 GiB, packed in ≈0.2 s on a side stream after the first forward, and prefill (5.43k vs
5.40k tok/s at 8k) is unchanged because it reads the raw weights. Micro-benchmark (`skinnycoded --bench`, real
weights): coded/raw time at M = 1 is 0.74 on `lm_head` (3.23 vs 4.35 ms), 0.76-0.78 on the 8k-row projections and
0.77 on the KS = 2 `out_proj`/`o_proj` (KS = 2 was capped at M ≤ 8 until #140). (These are #60's numbers; the
hyper-connection matrices #71 adds on top are counted separately below.)

FP8 reads 5.64 GB/token (trunk 3.62, routed experts 1.01, `lm_head` 1.02) if every dense matrix is
streamed as stored: a **24.0 ms floor** at 235 GB/s. With the coded copy the dense and hyper-connection matrices a
decode token reads come to 4,222 MB raw but **3,207 MB read** (0.7597×: 271 of the 275 trunk matrices coded, 279 of
283 with the MTP head's eight, which plain decode does not read; the four kept raw are 2048×2048, 2048×4096 and
two hyper-connection matrices above their 4 % raw-block rule; each raw-flagged block counted at 1,552 + 2,048 B),
so what the hardware has to move is 4.63 GB, a **19.7 ms floor**. `tools/prof/floor.py MODEL --coded-log
CTXBENCH.log` prints both from the engine's `[coded] ... raw_replaced_bytes= coded_read_bytes=` line.

### Decode by context: where the time goes

Decode kernels as of `3b3d3a1` (main `f509cae`: G4's multi-block select, G6's coded weights). One stream, plain
(`--spec-k 0`), `ctxbench --chunk 16384 --decode 256 --repeat 2 --wait-resident`, pass 2 (512k:
`--repeat 1 --warm-first`, a second 2.5-minute prefill was not worth it), `tools/gpu --exclusive`. The floor is
the weights plus the DRAM context a token must read (`tools/prof/floor.py`: the 2,051 selected KV positions and
the pooled indexer keys of the 10 QSA layers). Two floors, both at 235 GB/s: the **raw** one charges every dense
matrix its stored bytes (the historical 1.12× / 1.35×), the **read** one what the coded kernel fetches. The ratio
that says how far from the hardware the step is the second.

| FP8, ms/token | 8k | 128k | 512k |
|---|---:|---:|---:|
| measured | 23.44 | 24.33 | 26.06 |
| raw-BF16 floor | 24.20 | 24.54 | 25.61 |
| ratio to the raw floor | 0.97× | 0.99× | 1.02× |
| **bytes-actually-read floor** | 20.56 | 20.89 | 21.96 |
| **ratio to the bytes-read floor** | **1.14×** | **1.16×** | **1.19×** |

(The gate's own `fp8_decode_8k_ms` method, `--chunk 8192`, gives 23.47 at 8k; its baseline was re-recorded
after the coded weights and was 23.567 at `96bff14`.) BF16 checkpoint, same method: 8k 28.22 ms (raw floor 28.49, bytes-read
floor 24.84, **1.14×**) and 128k 29.10 ms (28.82, 25.17, **1.16×**). Same coded copy, 3,550 → 2,694 MB.

**#71, the coded hyper-connection weights** (the table above is still the pre-#71 `3b3d3a1` trace, not re-traced;
`dad706b`, the A/B base below, carries the same Qwen4 decode kernels). The HC down / up matrices are read from the
coded copy by the decode-sized kernels at every T ≤ 16, which takes 158 MB/token off the bytes-read floor:
**20.56 → 19.89 ms at 8k, 20.89 → 20.22 ms at 128k, 21.96 → 21.29 ms at 512k** (`floor.py --coded-log`).
End to end, A/B against `dad706b` (`ctxbench --slots 1 --len L --chunk L --decode 256 --repeat 2`, pass 2,
`tools/gpu --exclusive`, 12 interleaved runs on a quiet box, one holder for the two 8k pairs and none for 128k,
which loads the checkpoint itself):
FP8 8k **23.588 → 22.605** ms/token (Δ 0.983, A/A spread 0.084), FP8 128k **24.265 → 23.335** (Δ 0.930, A/A
0.079) and BF16 8k **27.654 → 26.672** (Δ 0.981, A/A 0.068): every pair is ≥ 0.4 ms and more than 2× its own
A/A spread, and the outputs are bit-identical. BF16 4-stream DFlash2 is neutral (85.03 → 85.47 tok/s).

Where a step goes, in ms per token (nsys, last 32 graphed steps, PDL on; each kernel is charged only the time it
adds past the previous kernel's end; per-kernel rows are in the traces `tools/prof/decbreak` writes):

FP8:

| bucket | 8k | 128k | 512k |
|---|---:|---:|---:|
| dense GEMMs (`k_skinny_coded` for the coded matrices, raw `k_skinny` for the rest) | 8.50 | 8.61 | 8.67 |
| routed MoE + shared expert (`k_moed_*`, `k_moe_route`) | 6.57 | 6.76 | 6.88 |
| `lm_head` | 3.04 | 3.06 | 3.10 |
| hyper-connections (#71 at 8k; 128k / 512k not re-traced) | 2.42 | 2.52 | 2.58 |
| GDN | 1.00 | 0.94 | 0.96 |
| QSA select (`k_qsa_mb_*`, `k_qsa_select_tm`, `k_qsa_tmax_from_scores`) | 0.25 | 0.45 | 0.47 |
| QSA indexer pool + scoring | 0.19 | 0.52 | 1.69 |
| QSA attention | 0.83 | 0.92 | 0.87 |
| other (norms, PLE) | 0.03 | 0.04 | 0.04 |
| idle gaps | 0.00 | 0.00 | 0.00 |
| **GPU span** | 23.01 | 24.01 | 25.92 |
| host gap between steps | 0.75 | 0.78 | 0.77 |

BF16 (the routed experts are bf16: 2.01 GB, 8.6 ms of bytes):

| bucket | 8k | 128k |
|---|---:|---:|
| dense GEMMs (`k_skinny_coded` for the coded matrices, raw `k_skinny` for the rest) | 8.49 | 8.95 |
| routed MoE + shared expert (`k_moed_*`, `k_moe_route`) | 10.91 | 10.96 |
| `lm_head` | 3.02 | 3.06 |
| hyper-connections | 2.52 | 2.58 |
| GDN | 1.00 | 0.98 |
| QSA select (`k_qsa_mb_*`, `k_qsa_select_tm`, `k_qsa_tmax_from_scores`) | 0.25 | 0.45 |
| QSA indexer pool + scoring | 0.27 | 0.74 |
| QSA attention | 0.84 | 0.97 |
| other (norms, PLE) | 0.04 | 0.04 |
| idle gaps | 0.00 | 0.00 |
| **GPU span** | 27.35 | 28.72 |
| host gap between steps | 0.71 | 0.73 |

FP8, `TENYAK_DEBUG=nopdl` (the true kernel durations; the idle gap is the launch gap PDL hides):

| bucket | 8k | 128k |
|---|---:|---:|
| dense GEMMs (`k_skinny_coded` for the coded matrices, raw `k_skinny` for the rest) | 9.18 | 9.28 |
| routed MoE + shared expert (`k_moed_*`, `k_moe_route`) | 6.08 | 6.19 |
| `lm_head` | 3.04 | 3.07 |
| hyper-connections (#71 at 8k; 128k not re-traced) | 2.88 | 3.64 |
| GDN | 0.77 | 0.78 |
| QSA select (`k_qsa_mb_*`, `k_qsa_select_tm`, `k_qsa_tmax_from_scores`) | 0.25 | 0.47 |
| QSA indexer pool + scoring | 0.27 | 0.73 |
| QSA attention | 0.60 | 0.66 |
| other (norms, PLE) | 0.02 | 0.02 |
| idle gaps | 0.45 | 0.47 |
| **GPU span** | 24.26 | 25.29 |
| host gap between steps | 0.75 | 0.78 |

- **Weights are flat across context** (dense 8.5–8.7, routed MoE 6.6–6.9, `lm_head` 3.0–3.1, HC 2.42 at 8k with
  #71's coded weights and 2.52–2.58 at 128k / 512k, which were not re-traced). At
  `3b3d3a1` the whole 2.9 ms growth from 8k to 512k was the QSA indexer; after #130 pool + scoring is
  0.19 → 0.52 → **1.69**, select 0.25 → 0.45 → 0.47 (it was 4.98 ms at 512k before G4's multi-block select),
  attention 0.83 → 0.87. The pool + scoring cells are re-measured with #130, where the decode scorer
  `k_qsa_score_dec` replaces `k_qsa_score` (2.33 → 1.69 ms at 512k and 0.72 → 0.52 at 128k on the same base,
  `tools/prof/decbreak`, 32 steps, PDL on; the 8k cell, 0.19, is the branch's own run); every other row,
  besides #71's 8k hyper-connection cell, is still `3b3d3a1`.
- **`lm_head`** streams its coded 771 MB in 3.06 ms (252 GB/s): the head is as fast as the box reads.
- **Routed MoE + shared expert** is 6.6–6.9 ms with PDL on for 1,259 MB (1.01 GB routed FP8 + 0.25 GB bf16
  shared), 5.36 ms of bytes. The kernels themselves are near the floor: with `TENYAK_DEBUG=nopdl` `k_moed_up` takes 96 µs
  for 21.0 MB (219 GB/s) and `k_moed_down` 49 µs for 10.5 MB (215 GB/s), 6.08 ms for the bucket; PDL on adds the
  overlap of their weight loads with the previous kernel's tail back, not a slower kernel.
- **Hyper-connections** are 2.5 ms of small kernels (`k_hcs_up_mix` 81 launches × 20 µs and `k_hcs_down` 80 × 21 µs
  PDL-off, 3.6 ms in all, hidden to 2.5 by PDL), GDN 1.0 and QSA attention 0.8–0.9, and with the MoE they are the
  3.0 ms between the measured step and its bytes-read floor. They are **not** kernels with almost no bytes: each
  mix streams 8.4 MB of `down` + `up` weights, 686 MB/token in all, 2.92 ms at 235 GB/s — the bucket is byte-bound,
  which is why #71 codes those weights (0.76× the bytes, 528 MB/token) rather than fusing launches. With the coded
  weights, at FP8 8k the bucket's **busy** time falls 1.13 ms (7.92 → 6.78) but its PDL-on **marginal** only 0.10 ms
  (2.52 → 2.42): PDL already overlapped most of it, so the saving shows up in the neighbouring `dense_gemm` / `moe`
  marginals instead (span −1.06 ms); with `TENYAK_DEBUG=nopdl` marginal == busy and the row goes 3.60 → 2.88. **Only the
  hyper-connection cell at FP8 8k was re-traced** (both tables): every other cell, the span rows, the 128k and 512k
  columns and the BF16 table are the pre-#71 trace.
- At 512k scoring is 1.69 ms against a 1.43 ms floor for the pooled keys (1.18×), still the only bucket that
  grows with context; at 1M it is 3.19 ms (4.14 ms before #130, `tools/prof/decbreak`). At `3b3d3a1` (before
  #130), with `TENYAK_DEBUG=nopdl` the select and scoring rows did not move (0.47 / 0.73 at 128k; the PDL-off and
  BF16 tables above were not re-measured).

**Speculative, one stream, by prompt** (BF16, `schedbench`, 256 tokens, ms/token):

| prompt | plain | MTP k=1 | DFlash2 | DFlash2 vs plain |
|---|---:|---:|---:|---:|
| prose | 31.5 | 23.5 | 21.6 | 1.46× |
| code | 31.5 | 22.7 | 15.0 | 2.11× |
| math | 31.5 | 21.4 | 13.0 | 2.43× |
| Chinese | 31.6 | 24.8 | 20.5 | 1.54× |
| 7k-token document | 32.0 | 23.6 | 21.3 | 1.50× |
| **mean of 7** | 31.6 | 23.5 | **18.9** | **1.67×** |

- DFlash2 (`--drafter dflash2`, 0.74 GiB) drafts up to 7 tokens and
  cuts the draft where its confidence product falls below `TENYAK_DF_TAU` (0.3).
- Each verify row costs about 7.7 ms, because a distinct token reads distinct
  experts. That is why the draft length adapts.
- `TENYAK_DFLASH_FP8=1` is an opt-in FP8 copy of the drafter; see [CONFIG.md](../CONFIG.md#environment).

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
- FP8 cuts the MoE GEMM time by about a third (ncu at T = 4096: gate/up 5.84 →
  3.81 ms, down 3.42 → 2.40 ms), but prefill is mostly BF16 GEMMs, so FP8
  prefill matches BF16's.

## Long context

| run | prefill | decode (when measured) | notes |
|---|---|---|---|
| FP8, 1 × 128k | 4,865 tok/s | 33.2 ms/token | BF16: 4,893 tok/s, 35.3 ms |
| FP8, 1 × 1M | 395 s (2,653 tok/s) | 43.9 ms/token | 82.7 of 121.7 GiB planned when measured, before the row-batched indexer workspace (not re-run; at `dad706b` `memplan` plans 66.4 GiB for FP8 weights, bf16 KV, default drafter, with #60's 2.76 GiB coded decode copy; #71's hyper-connection part is not in that figure) |
| FP8, 4 × 256k, DFlash2 | 251 s (4,175 tok/s) | 78.3 tok/s total | largest 4-slot config measured with bf16 KV and BF16 weights (4 × 512k now plans 117.8 GiB, see below) |

- Decode in this table predates the coded dense weights (#60) and the multi-block select (#33). On `3b3d3a1`
  (plain, graphed, chunk 16384, pass 2) FP8 decodes 128k at 24.33 ms/token and 512k at 26.06 (BF16, 128k: 29.10);
  the breakdown is in "Decode by context" above.
- At 512k the QSA indexer is 30% of prefill, and at 1M it is 48%. It is
  traffic-bound and is the main long-context cost.
- Tile-max pruning and the row-batched workspace (#33, #66 part A), FP8,
  `ctxbench --chunk 16384`, **one sample per side** (not alternated; the box was
  shared): 512k prefill 155.6 → 128.6 s (last 16,384-row chunk 6714 → 4723 ms),
  128k prefill 26.14 → 25.60 s (8 chunks, −2.1%: close to run-to-run noise);
  decode (graphed, one slot) 128k 29.21 → 28.37 ms/token, 512k 34.83 → 29.79
  ms/token (the gate's 64k decode agrees: 33.13 → 32.36 ms). **Not measured:**
  1M prefill and decode, 4 × 512k, and the issue's ≥ 2 s/chunk estimate at 1M.
  The indexer workspace (`memplan`, BF16) is capped at ~0.51 GiB from 128k up
  (smaller at shorter contexts); it was 2.02 GiB at 128k and 16.02 GiB at 1M.
  `memplan` at the default drafter (DFlash2, which dropped the MTP head's
  buffers), **at `dad706b` with #60's 2.76 GiB coded decode copy** (`TENYAK_CODED=0` drops
  it): 1 × 1M plans 96.4 GiB (headroom 25.3; FP8 weights 66.4); 4 × 512k with
  BF16 weights and bf16 KV plans 117.8 GiB, headroom 3.9 (6.6 without the
  coded copy, which the engine then turns off), which on paper fits but leaves
  almost no page cache for the 38 GiB n-gram table (with fp8 KV: 98.4 GiB). Outputs are bit-identical (`qsaselcheck`, exactcheck at
  16k/128k/512k, `rowinv`, `schedbench`, `detcheck`). The 1M row above was not
  re-run. **#71 adds the hyper-connection part to that copy** (the 162 trunk down / up matrices, about 0.66 GiB
  at this drafter, 3.42 GiB in all); under the old plan projection `memplan` held it to 16.7 GiB of plan
  headroom and dropped it first and alone below that line, with the dense copy untouched. Every figure in
  this paragraph is `dad706b`'s; the old projection planned the four recommended rows at 104.0 / 91.2 / 102.9 /
  104.6 GiB. The itemised plan (#113) instead holds the coded copy to the 8 GiB optional floor of live
  `MemAvailable` (HC 9 GiB with its 1 GiB drift). At a 115 GiB boot-time sample its startup projection shows
  dense + HC for the recommended rows, but that is not a pack-time guarantee: the pack-time live check still tests
  `MemAvailable` directly. The measured live start `MemAvailable` needed to keep dense coding is in
  [README.md](README.md#verified-maximum-context). The
  `keep_dense`/`keep_hc` figures printed by `memplan`/startup are **plan-level** figures and include the calibrated
  reserve `U` (tightest published row:
  Qwen BF16, fp8 KV, 640k, dense ~116.38 GiB, HC ~118.04 GiB; recommended BF16/fp8 576k: ~113.61/~115.27 GiB).
  The BF16/fp8 640k config remains published and still boots, but it may run without coded weights below about 117 GiB free.
  FP8/bf16 is recommended at 640k, not 704k: see [#207](#207-re-verification-2026-12-18).
- Each sequence needs 61.6 MiB of fixed state plus 20.62 KiB per token
  (bf16 KV).
- With BF16 weights, 4 × 512k with bf16 KV plans 117.8 GiB of 121.7 (headroom
  3.9 GiB, 6.6 without the coded copy; no room for the n-gram table's page
  cache): use `--kv-cache-dtype fp8` (98.4 GiB). FP8 weights fit 4 × 512k with
  bf16 KV (41.5 GiB of KV, 87.8 GiB planned).

## Verified maximum context (4 slots)

### #114 re-verification (2026-12-16)

These dated `tools/maxctx` long runs at the recommended contexts (1 × long prompt plus three short streams), with
`--ledger` unless noted; the table below is the 2026-12-13 historical record. The 576k ledger-off control (same context
without `--ledger`) started at 115.55 GiB and reached a 9.74 GiB minimum (long, `dense+hc`, `R_boot` 2,660,954,440 B),
0.56 GiB above the 9.18 GiB ledger-on minimum from a 115.81 GiB start; both pass the 8 GiB floor. The 640k D2 boot
(`67ac5db`, start 115.66 GiB) reached 10.58 GiB (warm, `raw`, `R_boot` 2,566,263,624 B).

| checkpoint | KV | `--max-len` | SHA | start (GiB) | min (GiB / phase) | `R_boot` (B) | coding | long prompt / s |
|---|---|---:|---|---:|---:|---:|---|---:|
| FP8 | bf16 | 704k (720,896) | 501ee7e | 115.78 | **8.24** / long | 2,871,719,240 | dense | 505,110 / 277 |
| FP8 | fp8 | 1M (model max) | 501ee7e | 115.60 | **20.39** / long | 2,680,277,832 | dense+hc | 737,215 / 328 |
| BF16 | bf16 | 320k (327,680) | 67ac5db | 115.74 | **8.99** / settle | 3,242,138,952 | dense | 229,212 / 146 |
| BF16 | fp8 | 576k (589,824) | 67ac5db | 115.81 | **9.18** / long | 3,540,713,800 | dense+hc | 410,362 / 273 |

### #207 re-verification (2026-12-18)

`tools/maxctx` long run at the lowered FP8/bf16 recommendation (4 slots, vision and disk on, DFlash2, `--ledger`).
It moved from 704k because matched runs on main from 115.8 GiB free reached minima of 8.03 and 8.37 GiB at 704k, at
the 8 GiB floor (#110).

| checkpoint | KV | `--max-len` | SHA | start (GiB) | min (GiB / phase) | `R_boot` (B) | coding | long prompt / s |
|---|---|---:|---|---:|---:|---:|---|---:|
| FP8 | bf16 | 640k (655,360) | a32d9028 | 117.09 | **14.43** / long | 2,637,936,968 | dense+hc | 455,879 / 236 |

### v0.11.0 release runs (2026-12-21)

Four `tools/maxctx` long runs on the release tree (`767864f4`, main after #263), 4 slots, vision and disk on,
DFlash2. All four were recommended and above the 8 GiB floor. They started 0.8–1.1 GiB lower than the v0.10.0 runs,
which accounts for most of the lower minima. BF16/bf16 320k kept dense but not HC this time.

| checkpoint | KV | `--max-len` | SHA | start (GiB) | min (GiB / phase) | `R_boot` (B) | coding | prompt tokens / wall (s) |
|---|---|---:|---|---:|---:|---:|---|---:|
| FP8 | bf16 | 640k (655,360) | 767864f4 | 116.51 | **13.02** / long | 3,521,452,360 | dense+hc | 455,879 / 247 |
| FP8 | fp8 | 1M (model max) | 767864f4 | 116.56 | **20.91** / long | 3,289,923,912 | dense+hc | 737,215 / 325 |
| BF16 | bf16 | 320k (327,680) | 767864f4 | 116.34 | **9.56** / long | 3,413,754,696 | dense | 229,212 / 157 |
| BF16 | fp8 | 576k (589,824) | 767864f4 | 116.48 | **9.93** / long | 3,596,404,552 | dense+hc | 410,362 / 292 |

### v0.10.0 release runs (2026-12-18/19)

Four `tools/maxctx` long runs on the release tree (`f209326c`, same tree as main `5a43f409`), 4 slots, vision and disk on,
DFlash2. All four were recommended and above the 8 GiB floor. These are the current minima; the dated rows
above and below keep their numbers.

| checkpoint | KV | `--max-len` | SHA | start (GiB) | min (GiB / phase) | `R_boot` (B) | coding | prompt tokens / wall (s) |
|---|---|---:|---|---:|---:|---:|---|---:|
| FP8 | bf16 | 640k (655,360) | f209326c | 117.38 | **14.43** / settle | 2,940,578,120 | dense+hc | 455,879 / 291 |
| FP8 | fp8 | 1M (model max) | f209326c | 117.36 | **21.79** / short | 3,205,017,928 | dense+hc | 737,215 / 386 |
| BF16 | bf16 | 320k (327,680) | f209326c | 117.44 | **9.18** / long | 4,285,297,480 | dense+hc | 229,212 / 198 |
| BF16 | fp8 | 576k (589,824) | f209326c | 117.36 | **11.16** / long | 3,216,377,672 | dense+hc | 410,362 / 320 |

Largest per-slot `--max-len` with `--slots 4` that ran on the real machine, 2026-12-13, binaries from `96bff14`
(the commits since are docs and baselines). Method: [`README.md`](README.md#verified-maximum-context). "Recommended" keeps at
least 8 GiB of `MemAvailable` at the minimum; "absolute max" ran but with less, and the engine has too little page cache
left to count on it.

```bash
tools/gpu --exclusive ./target/release/tenyak-serve --model models/qwen4-35b-a3b[-fp8] \
  --drafter-dir models/dflash2 --listen 127.0.0.1:8123 --slots 4 --max-len L --prefix-store-dir DIR --prefix-store-gb 128 [--kv-cache-dtype fp8]
```

| checkpoint | KV | `--max-len` | `memplan` planned / headroom (GiB) | min `MemAvailable` (GiB) | result |
|---|---|---:|---:|---:|---|
| FP8 | bf16 | 640k (655,360) | 96.8 / 24.9 | **14.43** | **recommended max**; #207 long run from 117.09 GiB start, dense+hc; lowered from 704k (see above); 455,879-token prompt, 236 s |
| FP8 | bf16 | 704k (720,896) | 103.4 / 18.3 | **9.73** (warm 10.16) | published, still boots (starts near 116 GiB free have run both with and without coded weights; without them decode is about 15% slower); 592k-token prompt, 309 s |
| FP8 | bf16 | 768k | 108.5 / 13.1 | 5.08 | absolute max (an earlier run, with a 1.5 GiB watchdog; 499k-token prompt); not repeatable under the 6 GiB watchdog |
| FP8 | fp8 | 1M (model max) | 90.6 / 31.1 | **22.82** | **recommended max**; 658k-token prompt, 341 s |
| BF16 | bf16 | 320k (327,680) | 102.2 / 19.5 | **11.14** | **recommended max**; 283k-token prompt, 179 s |
| BF16 | bf16 | 384k | 107.4 / 14.3 | 5.74 | aborted by the 6 GiB watchdog during the long prefill (not an engine failure) |
| BF16 | bf16 | 512k | 117.8 / 3.9 | not run | past the 6 GiB line on paper (about −4 GiB real) |
| BF16 | fp8 | 512k | 98.4 / 23.3 | 14.8 | pass; 440k-token prompt |
| BF16 | fp8 | 576k (589,824) | 99.9 / 21.8 | **9.86** | **recommended max**; #113 long run, 412,876-token prompt, 267 s |
| BF16 | fp8 | 640k (655,360) | 103.9 / 17.7 | 9.19 | published, still boots; may run without coded weights below about 117 GiB free; 541k-token prompt, 360 s |
| BF16 | fp8 | 704k | 106.7 / 15.0 | 6.66 | absolute max, not recommended; 592k-token prompt, 427 s; may be planned dense at startup from about 115.7 GiB free, but keeping it needs about 119, so expect raw weights |
| BF16 | fp8 | 768k | 109.5 / 12.2 | 5.88 | aborted by the watchdog while the weights warmed |
| BF16 | fp8 | 1M | 117.8 / 3.9 | n/a | refused at start-up, before anything is allocated (historical guard needed 116.7 GiB + 4 GiB, `MemAvailable` was 115.7 GiB; the itemised plan now needs 119.2 GiB peak + 3.5625 GiB allowance = 122.73 GiB) |

The 576k row is the #113 re-measurement with the itemised plan; the 640k FP8/bf16 row is the #207 long run; the other
rows are the `96bff14` historical table. The BF16/fp8 640k row remains a published config and still boots.

Every passing run: four short chats correct, the long answer sensible (a one-sentence summary of the corpus), the
three streaming slots kept decoding through the long prefill, a short chat correct afterwards, `oom_kill` unchanged.

`memplan`'s headroom overstated the real minimum by 8.0–8.7 GiB in the nine Qwen4 configs that ran (12.2 − 5.88 = 6.32 GiB
in the 768k run that the watchdog stopped while the weights were still warming): 18.3 planned against 9.73, 13.1 against 5.08, 17.7
against 9.19. A plan headroom of about 17 GiB is what 8 GiB of real `MemAvailable` takes. The rows are historical and the
`memplan` columns are the plan's arithmetic, not a measurement: [`README.md`](README.md#verified-maximum-context) says
what the plan leaves out.

**Re-run with #71's coded hyper-connection weights.** Under the old plan projection `memplan` kept the 0.66 GiB slab on all four then-recommended
rows — 17.7 / 30.5 / 18.8 / 17.1 GiB of plan headroom, each above the old 16.7 GiB plan line — while
the engine at runtime holds it to 9 GiB of live `MemAvailable` (the 8 GiB floor plus 1 GiB of `HC_DRIFT`, against a
largest measured warm → min drop of 0.43 GiB, FP8 bf16 704k). The four rows were re-measured at their maxima with
the same server flags, but with short warm-up requests instead of the long real-text prompt of the method above
(one exclusive lease per row, nothing else resident), so the minima are not a like-for-like replacement for the
table: **9.30 / 21.87 / 9.82 / 8.78 GiB** (FP8 bf16 704k / FP8 fp8 1M / BF16 bf16 320k / then-recommended BF16 fp8 640k), all above
the 8 GiB floor; on the thinnest (then-recommended BF16 fp8 640k) the runtime check dropped the hyper-connection part and only that,
keeping the dense copy. The minima are 0.4–1.3 GiB below the table's rows, of which 0.66 GiB is the HC slab on the
three rows that kept it and the rest is this harness's extra warm-up requests.

`memplan` plans both models arithmetically and touches no GPU (no allocation, no CUDA context, no `tenyak-hold` import),
so it is safe next to a server or a holder. `tenyak-serve` (`Engine`) checks the same one plan before it allocates anything
or starts promoting weights and refuses a configuration whose itemised required peak plus the calibrated 3.5625 GiB
(3648 MiB = 3,825,205,248 B, #114) `STARTUP_UNMODELED` allowance exceeds `MemAvailable`; the coded copy and prefix RAM are
optional and drop on the 8 GiB floor (HC 9 GiB live) rather than refusing. Under
it, the configurations that need more than 115 GiB free and refuse at 115 GiB are listed in
[README.md](README.md#verified-maximum-context); for Qwen4 this includes the BF16/fp8 768k MTP rows and the bare
FP8/bf16 768k MTP row. The plan counts state, workspaces,
drafter (MTP head rows or DFlash2), the counted `--kv-cache-gb` budget (or all slots at `--max-len`, whichever is
smaller), vision, prefix snapshots and disk ring, staging, lazy growth, weights still to load and the selected optional
slab/RAM. The recommended DFlash2 row (BF16, fp8 KV, 576k, vision + disk) boots from 103.35 GiB with plan-level
dense/HC minima ~113.61/~115.27 GiB; FP8/bf16 640k boots from 100.35 GiB with plan-level ~110.61/~112.27 GiB.
Keeping dense live needs the measured start values in [README.md](README.md#verified-maximum-context) (the pack-time check
still tests live `MemAvailable` against the 8/9 GiB floors), and the BF16/fp8 640k config remains published, still boots, and may run without coded weights
below about 117 GiB free. The `memplan` report prints the boot/plan-level figures and every downgrade line. With MTP
instead of DFlash2 at 115 GiB the BF16/fp8 640k row runs raw (the published Q/fp8 640k MTP row), while FP8/bf16 640k
is planned dense+hc at startup, but keeping them needs about 115.9 / 117.5 GiB (plan-level). BF16/bf16 320k is
planned dense at startup, but keeping it needs about 118 GiB. The recommended Q/fp8 576k row keeps dense.
The Qwen 768k MTP rows above refuse at 115 GiB under the calibrated reserve.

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

**Long agent prompts: pool fairness and reply snapshots** (`prefixbench --agent a,b`, BF16
with MTP, 4 slots, 16 pool segments, EOS masked so replies reach their length). Phase A: four
conversations of 12k / 16k / 24k / 98k tokens behind a 6k system block (message boundaries every
4,096), three turns, the long one first to evict; the next turn re-renders the reply cut in half
(a stop overshoot or a re-tokenised reply), so it resumes from the conversation's prompt end if
that snapshot survived. Phase B: a 65,536-token prompt generating 1,536 tokens; its next turn is
sent after 1,024 of them and copies from the busy slot.

| phase A, turns 2-3 | plain LRU | tiered (default) |
|---|---:|---:|
| resumed short of the previous prompt's end | 5 of 8 (at the 6k system boundary) | 0 of 8 |
| cached tokens | 252,720 | 304,832 |
| TTFT, sum over the 8 turns | 15.27 s | 3.86 s (-75 %) |
| protected snapshots evicted / system block cached at the end | 3 / yes | 0 / yes |

| phase B, `--prefix-reply-every` | 0 | 64 |
|---|---:|---:|
| next turn resumes at | 65,536 (prompt end) | 66,515 (reply; 66,560 sent) |
| next turn TTFT | 1,177 ms | 924 ms (-21 %) |
| first turn's solo decode (tokens 1-1,024, mean of 2) | 56.72 tok/s | 56.97 tok/s |

An exact re-render resumes at the live end under both policies (same cached tokens per request,
TTFT within 3 %). A reply snapshot costs one 61.6 MiB device copy (~0.6 ms by bandwidth, not timed on its
own against ~18 ms a token here): the decode rate is unchanged within noise.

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
