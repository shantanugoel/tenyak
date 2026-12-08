# tenyak-engine — remaining work, ranked

Written to be handed to another agent one item at a time. Each item states the
goal, why it matters, where to start, and what "done" means as a measurement —
not as a claim.

Baseline this must not regress is in §0. Ground rules in §1 are not optional:
several of them exist because ignoring them cost hours. `docs/WORKING.md` is the
short version of §1 and is the thing to read first; `docs/BENCH.md` has every
number quoted here.

---

## Tier 0 — performance: where each number stands against its floor (2026-12-05)

`docs/BENCH.md` "Current numbers" has the measurements and methods. The
previous version of this tier (targets from 50.8 ms decode / 1465 tok/s
prefill / 19.9 s cold boot) is in git history; every target in it was met or
beaten.

| | measured | floor | gap | status |
|---|---|---|---|---|
| decode, 1 stream, 8k–128k | 31.9–33.9 ms/token | 28.3 ms (6.6 GB/token at 233 GB/s) | 1.13–1.20× | near floor |
| decode with MTP k=1 (prose) | 23.5–24.4 ms/token | — | 1.30–1.34× over plain decode | on by default |
| decode with DFlash2 (`TENYAK_DFLASH`), 7 chat prompts | 18.9 ms/token mean (13.0–21.6) | — | 1.67× plain, 1.24× MTP | opt-in, exact |
| prefill, 16384-row chunk, 8k–128k | 4,980–5,540 tok/s | ~1.0 s per 8192 rows (MoE + dense GEMMs at their roofs) | ~1.45× | see 0.1 |
| cold boot, 8-token prompt | 3.67 s process wall | disk | — | partial expert residency |
| cold boot, 2048-token prompt | 7.8 s first forward | 6.3 s (64 GB at 10.8 GB/s) | 1.24× | disk-bound |
| warm boot (holder), 8-token prompt | 1.61 s process wall | — | — | `tenyak-hold` |

**Not reachable without changing the weights:** decode faster than ~28 ms/token
without speculation on the BF16 checkpoint. The FP8 checkpoint
(`Qwen/Qwen4-35B-A3B-FP8`, `docs/DESIGN.md` §2.2) decodes at 27.6 ms/token
plain; its open items are in "FP8 follow-ups" below.

### FP8 follow-ups (2026-12-06)

| item | why | notes |
|---|---|---|
| FP8 decode kernel bandwidth | `k_moed_up_fp8` / `k_moed_down_fp8` read 8 bytes per lane per step (the BF16 kernels' element assignment, kept for bitwise identity) and reach ~160–200 GB/s standalone | wider loads change each lane's `fmaf` chain: then the check against BF16 becomes a tolerance, and row invariance must be re-proven with `rowinv` |
| W8A8 FP8-MMA expert GEMM for prefill | prefill is ~BF16's (5.5k tok/s at 8k); `mma.e4m3` doubles tensor throughput | quantises activations (upstream's own FP8 GEMMs do); opt-in, judged by `nllcheck` against the W8A16 path |
| `fp8_*` A/B in the gate | the A/B fallback for a suspect `fp8_*` metric builds the baseline commit, which must support FP8 | re-record `bench/baseline.json` (`tools/gate --update-baseline`) once this is committed |
| FP8 numbers at 128k–1M and 4×512k | only 8k/64k and the multibench sets were measured | the freed 30 GiB is room for state: `memplan` with the FP8 checkpoint |

### 0.1 Prefill: what is left, per 8192-row chunk (~1544 ms GPU-busy)

| item | estimated gain | notes |
|---|---|---|
| MoE grouped GEMM tuning | 60–70 ms | gate_up 6.97 vs ~5.8 ms/layer floor, down 4.34 vs ~4.3. An L2 prefetch of the down weights was tried in several forms and did not pay. |
| HC down / up-mix | ~55 ms | ~1.3× its floor |
| cuBLAS dense GEMMs | ~40 ms | 71–85 of 103 TFLOP/s; a hand-written mma GEMM would have to beat cuBLASLt's autotuned plans |
| GDN prepass | ~15 ms | the chunk recurrence itself is fp32 CUDA-core bound; bf16/TF32 MMA would change results, 3xTF32 measured no faster; 3 blocks/SM measured slower |
| MoE combine | ~20 ms | 61 ms/chunk |

*Update:* the chunk is now 16384 (+6.6%: MoE weights amortised over more
rows). Tried after that, all negative or too small to keep:

* **hc_post fused into the next mix's down projection** (`k_hc_post_down`:
  x formed in smem from the hyper / block_out stages, stored once, never
  re-read; per-stream partial sums scaled by the inverse RMS when a stream's
  K range ends).  Exact `out`, low/mixed within ~2 bf16 ulp, NLL at the noise
  floor (`nllcheck`), but 4.44 vs 2.70 + 1.92 ms at T=16384: no end-to-end
  gain.  BK 16/32/64, 2–8 stages, 256/512 threads, streaming stores all
  measured; the `out` stores alone cost ~1.7 ms in it, and without perf
  counters (`RmProfilingAdminOnly=1`, no passwordless sudo, so no `ncu`) the
  cause was not pinned down.  `createpolicy` L2 hints fault on sm_121.
* **HC tile sweep** (`HU_BMX=128`, `HU_STAGES=3`, `HD_STAGES=3/HD_MINB=1`,
  combinations): the defaults stay best (3.81 ms of kernels at T=16384, the
  variants 3.96–4.82).
* Why those kernels sit at ~150 GB/s of DRAM: they are L2-bound, not
  DRAM-bound.  A cp.async tile pipeline with a 32 KB weight tile per stage at
  one block per SM reaches only ~770 GB/s of L2 → SM traffic (plain loads with
  enough blocks reach ~1.6 TB/s), and the weight re-read per 64-row M tile is
  `T·N·K·2·(1/BM + 1/BN)` ≈ 1.6 GB per `k_hc_down` call at T=16384.  A win
  needs bigger M tiles *and* more bytes in flight than 99 KB of smem allows
  at 1–2 blocks/SM.

Clean negatives this round (do not retry without a new idea): 3-stage K/V
pipeline in the QSA TC attention (no gain over 2-stage), 8-row-per-warp TC
attention (R=8 14.8 ms vs R=16 9.45 ms), 64-group scorer key tiles (do not fit
in 99 KB smem), MoE down-weight L2 prefetch (all variants), GDN chunk2 at
3 blocks/SM.

### 0.2 Decode

At 1.13× of the weight-read floor. Under PDL, short kernels hide underneath
the next GEMV's prefetch, so fusing them gives nothing measurable: the
remaining gap is GEMV efficiency (skinny GEMM, MoE gather) and the few
serialising launches. The real decode lever is speculation (0.3).

### 0.3 Speculation: DFlash2 — done (opt-in), what is left

Integrated and exact: 18.9 ms/token mean over 7 chat prompts (1.67× plain,
1.24× MTP k=1); `docs/BENCH.md` has the table. Left, roughly in order of value:

* **Make it the default when the checkpoint is present.** It is opt-in only
  because it is a separate 0.74 GiB download; nothing measured argues for MTP
  over it.
* **Verify rows are the cost.** A step is ~32 ms + ~7.7 ms per extra verify
  row (expert reads; distinct tokens route to distinct experts) + ~3.8 ms
  draft. Ideas: a better stopping rule than the top-16 confidence product
  (it over-estimates the full-vocab probability), or a learned/empirical
  per-position acceptance model; cheaper extra MoE rows would help every
  speculative path.
* **Draft cost** (3.82 ms): measured, nothing left at BF16. nsys shows the
  draft GPU-busy for its whole wall time (102 kernels, 3.85 ms busy, no
  launch gaps), 3.47 ms of it `k_skinny` reading 0.79 GB (0.52 GB drafter +
  the 64k-column `lm_head` slice) at ~228 GB/s, the DRAM roof — so a CUDA
  graph has nothing to remove. A 32k draft vocabulary saves ~0.6 ms/step of
  head reads but loses as much acceptance (2.5–5% of prose/code tokens sit at
  ids 32k–64k): 20.38 vs 20.53 ms/token over write/code/analyze/explain, ±3%
  per prompt either way. The 64k prefix stays.
* **Sampling:** acceptance is "sampled token equals the draft" (exact but
  conservative). Rejection sampling against the drafter's distribution would
  accept more at temperature > 0.
* **Several streams: done** (MTP and DFlash2, exact; 4 chat streams 67.9 →
  81.5 / 87.8 tok/s, `docs/BENCH.md` "Speculative decoding with several
  streams"). Left there: the 16-row verify cap binds for DFlash2 on easy text
  (row invariance past 16 needs the skinny GEMM and the decode HC kernels at
  M = 32); a second MTP draft per stream pays at 2 streams but not at 4; the
  planner's acceptance estimates are uncalibrated (the top-16 confidence
  over-estimates, but scaling it down measured worse). The server's output
  still depends on arrival timing whenever a prefill shares a call with
  decode rows (plain batching too) — separating those calls would make
  concurrent output schedule-independent, at some prefill/decode overlap.
* **Speculate inside the call that carries prefill rows** (issue 16, the
  rest of it). A step with prefill rows costs ~0.3-0.4 s whatever it verifies,
  because it reads every expert, and a row is ~0.165 ms once they are read:
  verifying a decoder's whole draft block there would give it ~3 tokens a
  step instead of 1, with no prefill cost. `TENYAK_DECODE_STEPS` (decode-only
  steps between prefill steps) is the cheap half: it needs a mixed verify
  (snapshot, one forward with prefill groups and verify groups, rollback) and
  the rollback's replay must use the chunk DeltaNet kernel to stay
  bit-identical to plain decoding in such a call (`replay_multi` replays with
  the recurrent one, and a mixed call runs `gdn_chunk`); it also needs
  `logits_rows` above 16 for 4 decoders x 8 rows. Until then a step with
  prefill rows verifies nothing.
* **The draft vocabulary excludes the control tokens.** `DRAFT_PREFIX` (65536)
  keeps a draft off the special tokens (`</think>`, `<tool_call>`,
  `<|im_end|>`, all past 248044), and `Live::note_tokens` does not count them
  toward the share that widens it: every transition into or out of thinking or
  a tool call is a draft that cannot be accepted, which is most of a short
  agent turn. Adding them means a second, tiny `lm_head` GEMM over those
  columns and a merge into the top-16 candidates (device side, before
  `dk::select`).

### 0.3a Prefix cache under load (issue 14)

The mechanism is slot reuse: a conversation's deep state lives only in its
slot, and a slot another request takes keeps only what that request reuses
(`docs/DESIGN.md` 5.1). It is now reported (`/health` `prefix_cache.discards`
and `lost_tokens`, `tenyak:prefix_cache_discards_total`, the prefix log line)
and `--prefix-cache-gb` keeps it, including for an in-place resume at a
shallower point. Left:

* **The snapshot pool is one global LRU** of `checkpoints x slots` (16 by
  default). One 90k prompt takes ~10-12 snapshots (a message boundary every
  8k, the tail, the end), which evicts other slots' deeper checkpoints while
  the shared system boundary stays hot. Fairness per slot (or a floor per
  lineage) would keep a long prompt from wiping the pool; so would a pool
  sized by prompt length.
* **A busy slot offers only its snapshots**, not its live end, so a next turn
  that arrives while the previous one still generates can resume at the
  previous prompt's end but not at its live end. A copy of the live end into
  the pool at every `k` generated tokens would fix that at the cost of
  pool pressure.

### 0.4 Boot
Cold boot is now disk-bound for anything beyond a short prompt, and warm boot
is the holder. Remaining: a cold 2048-token first forward is 7.8 s against a
6.3 s read floor (overlap engine construction with the first reads), and the
first forward after the holder finished loading once took 7.2 s for 8192
tokens and did not reproduce — if it is seen again, profile it.

---

## 1. Verified state (the bar to keep)

| check | result |
|---|---|
| `opstest` | 20 checks, 0 failed |
| `pletest` | all PLE checks passed |
| `stagecheck` | passed |
| `batchcheck` (`TENYAK_MAX_LAYERS=3`) | PASS, 1664 tensors, 3 error paths rejected |
| `schedcheck` (`TENYAK_MAX_LAYERS=3`) | PASS, 7/7 requests |
| `forwardcheck` tiny, un-injected | **68/68** |
| `forwardcheck` real 40-layer, un-injected | **653/653** |
| `mtpcheck` tiny / real | **23/23** each |
| `visioncheck` real 640×480 | **92 stages, 0 skipped**, 7 negative controls rejected |
| `visionfwd` real | 300/300 image rows bit-identical, 0 text rows touched |
| `imgproccheck` | 169 checks, 0 failures, 41 negative controls rejected |
| `nvfp4test` | 82 checks |
| `decodecheck` | 414 checks, **3 known failures** (§9) |
| `cargo test -p tenyak-tokenizer` | 6/6 + 1 doc-test |

`tools/baseline [fast|real|all]` runs this under the GPU lease.

Measured performance: see Tier 0 and `docs/BENCH.md` "Current numbers".
Vision tower 640×480 **27.2 ms/image**. State: 61.6 MiB fixed per sequence +
20.62 KiB/token → 2 streams @1M, 5 @512k, 10 @256k, 20 @128k, 75 @32k.
`memplan --slots 4 --len 524288` plans **129.2 of 121.7 GiB — over budget by 7.5 GiB**
(the old plan said 111.0; #38 fixed the accounting).

---

## 2. Ground rules

**Constraints**

- Rust or Zig. Weight formats are whatever a supported checkpoint ships (BF16,
  FP8 block-128 so far), read from the checkpoint and refused at load when
  unsupported; adding one must not cost an existing checkpoint a feature or
  any performance. Streaming n-gram embeddings from disk
  is explicitly acceptable.
- Never use `/tmp` — it is a ramdisk and is lost on reboot. Use the gitignored
  `tmp/` inside the project.
- Correctness is measured against an engine the upstream model specifies. HF
  Transformers is done (the oracle in `tools/oracle/`). llama.cpp now also runs
  this architecture and is an available second cross-check (§4).

**Verification discipline**

- **Faithfulness beats accuracy** for bf16 kernels: where upstream rounds an
  intermediate to bf16, the engine rounds too.
- A tolerance may only come from the oracle's own bf16-vs-fp32 floor or from a
  direct two-run measurement. **Never fit a bound to make a check pass.** Always
  print the strict 2% verdict alongside the bound that was used.
- Every check needs a **negative control that actually fails**. Two controls
  that were tried and are invalid: `TENYAK_MOE_ZERO=force` (needs a prior shape
  or it leaves stale descriptors) and rolling the tiny model's indexer selection
  (its budget of 32 covers all 12 groups, so the set never changes).
- The two-run pattern used by `forwardcheck`, `mtpcheck` and `visioncheck`: run
  once replaying the goldens' discrete decisions, once choosing for itself, and
  bound the second by `drift + |own − injected|` — an exact triangle inequality,
  not a fitted constant. The injected run must separately stay inside `drift`,
  or a broken kernel can launder itself through a large flip term.

**Environment traps**

See `docs/WORKING.md` for the full list. The ones that cost the most: never edit
a running bash script (bash re-reads by byte offset); never install `torchvision`
into `refdata/venv-oracle` (it silently switches the vision goldens to a different
bicubic); `refdata/prompts/prompt-16k.txt` is token ids, not prose; `text_config.eos_token_id`
is 248044, not the chat terminator 248046; the `Engine` is `!Send`.

**Build and verify**

```bash
cd <repo root>
export PATH=/usr/local/cuda-13.0/bin:$PATH
export TENYAK_KERNEL_DIR=$PWD/kernels
export TENYAK_KERNEL_FILES=tenyak_shim.cu,tenyak_ops.cu,tenyak_ple.cu,tenyak_gdn.cu,tenyak_qsa.cu,tenyak_qsa_tc.cu,tenyak_hc.cu,tenyak_moe.cu,tenyak_vision.cu,tenyak_nvfp4.cu
cargo build --release --workspace
tools/baseline fast
```

**Measuring.** `TENYAK_PROFILE=1 TENYAK_GPUPROF=1` gives a per-stage profile with
real GPU time; `ctxbench` prints prefill and decode separately and you must read
**pass 2**. `tools/gpu --exclusive` for anything timed. `tools/coldcache` evicts
the weight page cache without root; `tools/coldboot` measures cold start and
deliberately evicts *inside* the lease.

---

## Tier 1 — gaps against the stated requirements

### 1. Cold boot: 27.0 s → target ~3 s for a first token — DONE (3.67 s process wall, 8-token prompt)

*Partial expert residency (per-expert VMM slices, commit 3393d1d) and staged O_DIRECT promotion landed. The text below is the original brief.*

**Why:** "superfast cold-boot load" was an explicit requirement. It is now 3.7×
better than the 100.1 s this started at, but it is still 27 s.

**What is already done:** promotion runs on 12 threads instead of one (a cold
H2D copy out of a file-backed mmap page-faults on the calling thread, so one
promoter read the NVMe at 0.89 GB/s while the disk does 10.78 GB/s across
threads), and prefault touches pages instead of issuing `MADV_WILLNEED`, which
the kernel throttles.

**The remaining structural problem.** Each layer's routed experts are **one**
safetensors tensor (`[256, 1024, 2048]` and `[256, 2048, 512]`), and
`ModelStore::device_ptr` promotes a whole tensor — so touching a *single* expert
promotes all 256. An 8-token prompt promoted **1344 tensors / 70.70 GiB, the
entire checkpoint**. Every first token therefore costs the whole weight set, and
the disk floor for that is ~6.3 s.

**Goal:** partial residency at expert granularity. The slices are contiguous
inside the existing tensor, so no new file format is needed: allocate the tensor
at full size, copy only the routed experts' slices, track a per-tensor slice
bitmap, and have the background warmer fill in the rest. A 1-token prompt would
then promote ~9 GiB instead of 70.

**Entry points:** `crates/tenyak-model/src/store.rs` (`device_ptr`,
`copy_to_device`, `drop_source_pages`, `spawn_warmer_with_prefetch`),
`crates/tenyak-engine/src/forward.rs` (`moe_block`, which already knows the
router's top-8 selection).

**Done when:** `tools/coldboot 8 "1"` reports ~3 s, warm steady-state decode is
unchanged within noise (50.8 ms/token at 64k), and `memplan` still reports
129.2 of 121.7 GiB — over budget by 7.5 GiB (was 111.0 before #38).

**Risk:** `device_ptr` is called from the forward thread and from 12 warmer
threads; a slice bitmap needs its own synchronisation. And `drop_source_pages`
must only drop the pages of slices actually copied, or a later promotion of a
different slice re-reads from disk.

### 2. Long-context throughput: measured at 1M and 4 × 512k

**Why:** the headline goals are 1 stream at 1M and 4 streams at 512k, and until
recently neither had ever been run — only the memory plan was verified.

**What is already done:** the indexer's O(chunk × context) term was the blocker.
It scored every pooled group per query with **each query reading the whole key
set for itself** — 137 GB per layer per chunk at 1M, for a key set that is only
67 MB and identical for every query in the chunk. Tiling the scoring over
queries flattened the slope: 1,949 → 1,257 ms/chunk at 16k, 3,110 → 1,535 at
131k, and a 1M prefill that projected to ~65 minutes now runs in ~19.

**Entry points:** `tools/longruns 1m 4x512k`; logs in `tmp/logs/long-*.log`.
`ctxbench` must allocate `len + decode` for the state pool.

**Done when:** warm prefill tok/s and decode ms/token are reported at 1M for
1 stream and at 512k for 4 streams, and the 4 × 512k run's memory behaviour is
stated (it plans 129.2 of 121.7 GiB — **over budget by 7.5 GiB**, not 111.0; the
accounting was fixed in #38. A 38 GiB
n-gram table that a 2M-token prefill touches essentially in full).

### 3. Usable: DONE

Sampler (temperature/top-p/top-k/repetition/presence/frequency penalty, seedable
RNG), a generate loop with EOS and stop strings, an OpenAI-compatible server
(`/v1/chat/completions` streaming and not, `/v1/completions`, `/v1/models`,
`/health`), and an image processor that is **bit-exact** against the oracle's
`pixel_values`. Sampler cost is 57 µs/token greedy, 260 µs for the OpenAI
default path. A request that omits a sampling parameter now gets the
checkpoint's own `generation_config.json` defaults (`temperature 1.0, top_k 20,
top_p 0.95`) rather than OpenAI's.

**Images end to end: DONE.** `tenyak-serve --vision` accepts PNG and JPEG
(`QwenImageProcessor`; the JPEG decoder is a libjpeg-turbo port, 223/223 files
bit-identical to Pillow, EXIF orientation applied). Image rows get M-RoPE
positions (they were plain positions before, which moved logits: mean |Δlogit|
vs HF bf16 0.63 → 0.50; text prompts sit at 0.19–0.22 and image prompts are
simply more sensitive — injecting HF's own vision stream does not lower it).
`mmcheck` checks the whole path against HF: `pixel_values` bit-identical,
rotary rows equal to `get_rope_index`, 48/48 greedy tokens identical. The MTP
head now stays synced across image calls (image rows go through the head; a row
whose next token is an image placeholder takes the spliced vision embedding),
so image requests get MTP and DFlash2 speculation, exactly (`mmcheck --spec`).

PNG `eXIf` orientation is applied too, and both decoders refuse an image over
Pillow's bomb limit (178,956,970 pixels) before allocating; the PNG inflater
also stops at the bytes the image needs (a zlib bomb). The server decodes one
image at a time.

**Video** is served too: `ffmpeg` decodes, frames are sampled and resized as
transformers' `Qwen3VLVideoProcessor` does (bicubic with antialias, ported from
PyTorch's separable uint8 kernel; qwen-vl-utils' per-frame cap on), and each
frame pair enters the prompt as a `(1, h, w)` image behind `<|video_pad|>`
with its `<t seconds>` text, which is how upstream splits `video_grid_thw`.
`videoproccheck` is bit-identical on 11 clips; `mmcheck` on a video prompt has
exact rotary rows and image-level logit drift (0.46), with greedy text
diverging at token 28 on a 0.5-logit tie. `http(s)` and local media URLs work
for images and video.

**Still open:** GIF/WebP images; video audio tracks (ignored); `do_sample_frames:
false`; videos are processed one at a time (a process-wide lock), each costing
up to ~300 MB of host memory (the 25M-pixel budget as f32); orientation kept only in a PNG "Raw profile
type exif" text chunk.

---

## Tier 2 — open measurements

### 4. llama.cpp GPU comparison

**Why:** only HF Transformers has been used as an oracle, and no reference
*inference engine* has been run on this box.

**State:** vLLM 0.34.0 and SGLang 1.0.0 both install on aarch64+cu130 but ship
only the pre-release `Qwen4Exp*` architecture names, not the released
`Qwen4MoeForConditionalGeneration` this checkpoint declares; vLLM's pinned torch
arch list also has no sm_121. **llama.cpp works unpatched** — master registers
the exact released arch and its CUDA CMakeLists already knows `121a-real`. A
single 105.84 GiB GGUF cannot be offloaded into 121.6 GiB, so the harness splits
it the way the engine streams its own n-gram table (`--no-ple`/`--ple-only` plus
`--shard`). Verified CPU-only: coherent output, which is independent evidence
that the PLE shard, QSA and hyper-connections are numerically right.

**Entry points:** `tools/refbench/` (README has the exact commands and the
fairness caveats). `tools/gpu --exclusive python3 tools/refbench/refbench.py
--ctx 65536 --decode 16 --repeat 2 --out tmp/refbench/llamacpp-64k.json`

**Done when:** llama.cpp's GPU prefill tok/s and decode ms/token at 64k are
compared against the engine's 1465 tok/s and 50.8 ms/token, sweeping `--ubatch`
and reporting its *best* rather than its default.

**Also worth doing:** llama.cpp is an independent implementation, so it can be a
*correctness* cross-check — run both on the same 16,384-token prompt with greedy
decoding and compare token ids. `docs/DESIGN.md` §6 lists this as the intended
third cross-check.

---

## Tier 3 — performance

### 5. Gated DeltaNet: now the largest decode headroom

*Update: done for decode (the recurrence is hidden under PDL; GDN's decode cost is its 2.02 GB of projections). Prefill GDN went 334.7 ms/2048-chunk → 178 ms per 8192-row chunk. The text below is the original brief.*

**Why:** after the QSA rewrites, DeltaNet is 27.4% of decode (13.9 of 50.8 ms)
and 23.9% of prefill (334.7 of 1398 ms). The decode floor is ~0.55 ms — 30
layers × 4 MiB of fp32 state read and written at 222 GB/s — so it is ~25× off.

**Entry points:** `kernels/tenyak_gdn.cu` (`k_gdn_recurrent`, `k_gdn_chunk`).
At decode the grid is `T × Hv × ndv` = 128 blocks of 256 threads, so occupancy is
not obviously the problem; the block loads a `[128][32]` fp32 state tile into
shared memory and reduces over `Dk` through it.

**Done when:** decode `deltanet` ms/token and prefill `deltanet` ms/chunk improve
at 64k with the full §0 suite passing, and the four `decodecheck` failures do not
change identity.

**Note:** `docs/DESIGN.md` §8 asks whether the state can be bf16 instead of fp32
(60 MiB/stream is a lot at high stream counts). That changes numerics and is a
separate question from speed.

### 6. Batched MTP: can speculation pay at many streams?

*Update: done for up to 4 streams (the default slot count): one verify per step carries every stream's drafts, 1.13–1.33× (MTP) and 1.19–1.56× (DFlash2) over plain batching; see `docs/BENCH.md`. Not measured at 32 streams, where the verify cap (16 rows) leaves no room for drafts — the planner then verifies plain rows only. The table below is the old batch-1 measurement.*

**Why:** MTP is correct but loses at batch size 1, and the engine's purpose is
many parallel streams. `speculative_step` takes a **single slot**, so the batch>1
case has never been measured.

| | ms/token | speedup | accept length |
|---|---|---|---|
| baseline | 78.73 | 1.000× | — |
| k=1 | 78.32 | 1.005× | 0.625 |
| k=2 | 93.10 | 0.846× | 0.882 |
| k=3 | 94.96 | 0.829× | 1.167 |
| k=4 | 104.20 | 0.756× | 1.167 |

Accept length saturates: the k=3 and k=4 histograms are identical, so the fourth
drafted token was never accepted. A rejection costs a whole extra trunk forward
(the DeltaNet recurrence has no inverse, so rollback restores a snapshot and
replays) — 37.5% of steps at k=1, 100% at k=4.

**Entry points:** `crates/tenyak-engine/src/mtp.rs` (`speculative_step`,
`MtpState` is already allocated `[slots, …]`), `crates/tenyak-engine/src/bin/mtpspeed.rs`
(hard-wired to `slots = 1`).

**Done when:** per-slot draft, batched verify via `forward_batch`, and per-slot
acceptance/rollback work, and aggregate tok/s at 32 streams is compared against
the 182.9 tok/s baseline.

**Honest expectation:** it may still not pay, because accept length ~1 means
little to amortise. Report the number either way; a clean negative result is a
deliverable.

### 7. Quantised KV cache: DONE (`--kv-cache-dtype fp8 | nvfp4`)

Integrated 2026-12-06 (`docs/DESIGN.md` §5.7, numbers in `docs/BENCH.md`
"Quantised KV cache"). fp8 (E4M3, a scale per row and head) is within bf16's
own chunk-size noise at 6k and 128k and holds 1.89× the tokens; nvfp4 (E2M1,
16-element blocks, E4M3 block scales + a row scale) holds 3.14× and is
shipped as experimental: about 2 points of argmax agreement below the floor.
Attention on the quantised cache is bit-identical to the bf16 kernels on the
dequantised values (`kvqcheck`), so speculation stays identical to plain.

Left: the indexer's pooled keys are still bf16 (640 B of a token's
10.9 / 6.6 KiB); quantising them would change which positions the indexer
selects and needs its own quality measurement.

### 8. Why is 32-stream prefill only 2.97× over sequential?

**Why:** 32-stream decode scales 9.31× but prefill only 2.97×. The leading
hypothesis is now measured rather than guessed: a 2048-token chunk touches all
256 experts per layer, so prefill MoE is at its bandwidth floor (60 GiB of expert
weights per chunk ≈ 290 ms at 222 GB/s, measured 298.8 ms). There is nothing left
to amortise across streams. Confirm that this explains the 2.97× and then either
fix it or document it with the number.

---

## Tier 4 — correctness hygiene

### 9. `decodecheck` 411/414

The three misses are all tiny-magnitude DeltaNet tensors at decode steps:
`step.7.deltanet.2.core`, `step.7.deltanet.2.norm_out`,
`step.7.deltanet.2.out`.  (`step.0.deltanet.2.norm_out` was the fourth until
cuBLASLt's split-K reduction was forced to fp32: its error fell 1.24e-3 ->
3.46e-4 and step.7's core error 2.93e-6 -> 2.08e-6.) `decodecheck` has no
two-run flip treatment, so it cannot distinguish a real kernel error from a
router/indexer tie-flip accumulated over steps.

**Entry points:** `crates/tenyak-engine/src/bin/decodecheck.rs`; copy the
injected/own structure from `forwardcheck.rs`.

**Done when:** either the four pass under a two-run bound with the strict verdict
printed, or they are shown to be inside the oracle's own bf16-vs-fp32 floor at
those magnitudes.

**Counting trap:** `grep -c FAIL` reports 5, because it also matches the
"SOME FAILED" summary line. Use `grep -E '^step.*FAIL' | wc -l`.

### 10. Strengthen MTP's `--verify` token comparison

`mtpspeed --verify` reports 55 of 64 committed tokens differing from greedy
decoding. That is **not** a bug: the first divergence is a row whose top-2 logit
gap is exactly 0.0 — a bf16 tie — and one flip makes every later token differ.
But it means the comparison is weak evidence on its own.

**Done when:** the check compares logits (or applies a tie-aware rule) so a real
divergence is distinguishable from a tie, and it still passes.

---

## Tier 5 — housekeeping

### 11. Clean `tmp/`: DONE

Cleaned 2026-12-05 (138 GB → under 1 GB). Reference data moved out of `tmp/`
so a cleanup cannot take it: small inputs are in git (`bench/prompts`,
`bench/ref`, `tools/oracle/goldens`, `tools/oracle/tiny-model-mtp`), the rest is
in the gitignored `refdata/` (see "Where data lives" in `docs/DEVELOPING.md`).
`tmp/` is scratch only. The llama.cpp GGUFs (`tmp/refbench/gguf`) are gone;
`tools/refbench/convert.sh` rebuilds them in ~5 min. The profiling scripts
moved to `tools/prof/`.

### 12. Retire the merged worktrees: DONE

Every `t3/*` branch and worktree is removed: all were merged into `main` or
superseded (partial expert residency landed as 3393d1d; the Gated DeltaNet
work is done, §5). The one research report that existed only in a worktree is
now `docs/RESEARCH-2.md`.

### 13. Documentation

- `README.md` now exists.
- `docs/DESIGN.md` still predates the vision and MTP integration and says
  "Status: research + design. Nothing here is implemented yet", which is years
  out of date. §5 (Architecture) and §8 (Open questions) need bringing up to
  date, and §3.1's three-tier loader description should mention that the
  "background warm" tier is implemented and that `MADV_DONTNEED` means a restart
  is always a cold load.
- `docs/MTP.md` and the old `docs/BENCH.md` line both call `refdata/prompts/prompt-16k.txt`
  "a real-text prompt (Paul Graham essays)". It is 16,384 token ids, one per
  line. `tools/refbench/detok.py` turns it back into prose.
