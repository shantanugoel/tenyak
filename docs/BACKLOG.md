# tenyak-engine — remaining work, ranked

Written to be handed to another agent one item at a time. Each item states the
goal, why it matters, where to start, and what "done" means as a measurement —
not as a claim.

Baseline this must not regress is in §0. Ground rules in §1 are not optional:
several of them exist because ignoring them cost hours. `docs/WORKING.md` is the
short version of §1 and is the thing to read first; `docs/BENCH.md` has every
number quoted here.

---

## Tier 0 — performance: what is physically reachable, and what is not

Derived from the checkpoint's own tensor shapes and this box's measured
bandwidths. **Read this before chasing a target, because one of the three
headline targets is not reachable.**

**Decode must read 6.70 GB of BF16 weights per token**: 3.368 GiB of dense
weights + 0.947 GiB of `lm_head` + 8/256 of 61.5 GiB of experts = 6.237 GiB.
At the measured 222 GB/s device read bandwidth that is **30.2 ms/token = 33.2
tok/s**. Measured today: **50.8 ms/token (19.7 tok/s)**. So there is **1.68×
available and the ceiling is ~33 tok/s**.

> **80 tok/s decode would need 2.77 GB/token — 2.41× less weight traffic than
> BF16 allows.** It is not reachable on this machine without quantising weights
> (forbidden by §1) or making speculative decoding actually pay (§6). Anyone
> posting 80 tok/s is running quantised weights, a smaller model, or a discrete
> GPU with several times GB10's 273 GB/s of memory bandwidth. The honest
> decode target here is **30–33 tok/s**, and the only route past it is MTP.

**Prefill must read 70.67 GB per 2048-token chunk** (a chunk routes to all 256
experts per layer, so all 61.5 GiB of experts plus 4.3 GiB of dense + lm_head).
At 222 GB/s that is **318 ms/chunk = 6434 tok/s**. Measured today at 64k:
**1398 ms/chunk (1465 tok/s)**. So there is **4.4× available**, and **3000+ tok/s
prefill is reachable**.

**Cold boot floor is 6.7 s**: 67.7 GiB at the measured 10.78 GB/s (16 threads).
Measured today: 19.9 s (8-token prompt), 27.0 s (2048-token). So **<10 s is
reachable**.

### 0.1 Prefill: 1398 ms/chunk → target ~450 ms (3000+ tok/s)

Warm pass 2 at 65,536 context, 1 stream, `TENYAK_GPUPROF=1`:

| stage | ms/chunk | share | floor | headroom |
|---|---|---|---|---|
| deltanet | 334.7 | 23.9% | — | ~1% of peak compute: **huge** |
| moe | 298.8 | 21.4% | ~290 | **at its bandwidth floor — no room** |
| qsa attention | 273.6 | 19.6% | — | ~2.5% of peak compute: **big** |
| other | 208.6 | 14.9% | ~15 | **14× off — investigate first, likely cheap** |
| PLE + n-gram | 194.1 | 13.9% | — | mislabelled; decompose it |
| qsa indexer | 88.5 | 6.3% | ~60 | ~1.5× |

Work these in order: **`other` first** (it is the furthest from its floor and
the cheapest to diagnose), then DeltaNet, then QSA attention.

**Done since this was written:** `other` was split into hyper-conn, hc-post and
lm_head, and cuBLASLt algorithm autotuning took decode from 49.2 to **44.86
ms/token (22.3 tok/s)** and prefill to **1751 tok/s**. Prefill hyper-conn moved
the wrong way under autotuning (128 -> 146 ms), so cuBLASLt cannot do better
than ~10.7 TFLOP/s on the `[T,8192]x[8192,256]` shape and a custom kernel is the
only route there.

**MoE tile height: tried, does not pay.** `TY_BM` 64 -> 128 (so one tile covers
an expert's ~128 tokens at chunk 4096, instead of streaming its weights twice)
needed `TY_BK` 64 -> 32 to fit shared memory (55.8 KB against a 48 KB limit).
Measured: MoE prefill 469.3 -> 479.1 ms and MoE decode 15.4 -> 16.7 ms, both
worse. The K-loop order is preserved so numerics were identical (forwardcheck
68/68), which means the loss is the shorter K tile, not a correctness change.
Reverted. The advisor's +7-13% estimate assumed `cp.async` would come with it;
without that, the shorter K tile costs more than the taller M tile gains.

**DeltaNet chunk size 32: tried, does not pay.** The chunk kernel uses ~88.5 KiB
of shared memory at C=64, which fits only one block per SM, so C=32 was tried to
halve the tile buffers and fit two. Measured: prefill deltanet 526.9 -> 567.6 ms
per call, decode 12.18 -> 12.05 ms (noise). The extra chunk iterations cost more
than the occupancy gains. The knob is kept as `TENYAK_GDN_CHUNK` (default 64) so
it can be re-tried cheaply.

**DFlash2 (RadixArk) — the first genuinely better drafter, but not yet.**
`docs/RESEARCH-DFLASH2.md` has the full analysis. It is **not** an MTP head: it
is a separate 395M-parameter block-diffusion draft model (0.736 GiB, 5 dense GQA
layers, no MoE/QSA/GDN, EAGLE-3-style taps from target layers 19/23/27/31/35, a
rank-256 candidate selector over the full 248k vocab) that proposes 7 tokens in
**one** draft forward. Its claimed 4.354 accept length is *output tokens per
verification step*, with no tok/s and no baseline, pooled over five math/code
datasets; **the only real-prose row, MT-Bench, is 2.785 (T=1.0) / 3.008
(greedy)**, and it was measured at concurrency 64 on GB300 against an NVFP4
target — not BF16, not batch 1, not this box. On our arithmetic it would pay at
block 4 with the rollback replay deleted (32.56 ms/token, 1.320x), and break-even
needs AL 2.59 without rollback or 3.24 with it. Block 8 is the wrong size for us
either way, because a marginal verify row costs 17.8% of a forward here.

**The prerequisite is deleting the rollback replay**, which is worth 1.1-1.25x on
our *existing* MTP head and is required before DFlash2 can pay at all.

**See `docs/RESEARCH.md` for a full survey.** Its most load-bearing findings:

* **Decode DeltaNet is not the target I thought.** `Stage::DeltaNet` brackets the
  whole `gdn_block`, which contains the `in_proj_qkv/z/b/a` and `out_proj` GEMMs:
  67.4 MB/layer x 30 = 2.02 GB = 9.1 ms of the measured 10.5 ms. The recurrent
  kernel's own floor is 0.55 ms. So DeltaNet decode is already *more* efficient
  than the step average, not 25x off it.
* **QSA attention prefill is memory-bound, so tensor cores will not give 5-10x.**
  A chunk reads 2048 queries x 2 KV heads x 2051 keys x 512 B x 2 = 86 GB of KV,
  which at 222 GB/s is 387 ms — *more* than the measured 253.6 ms, so L2 reuse is
  already happening. At 1M the measured 323 ms/chunk is 83% of the DRAM roofline.
  The real lever is the merged **vLLM PR #55430 tile-union**: adjacent rows'
  selections have Jaccard ~0.9, so merge a group of queries' selections and read
  the KV once. Measured 1.42-1.50x kernel, 1.45x in situ — worth ~80-120 ms, not
  ~200.
* **DeltaNet prefill is 7.5% of FMA peak with 1 CTA per SM** — 88.5 KiB of shared
  memory forces one block per SM, only 128 of the 2048-block grid does work, and
  `ndv=4` recomputes the `[64][64]` UT and intra matrices 4x. `cp.async`
  vectorisation alone is measured at 2.82x on sm_120, tiling only 1.37x. Worth
  ~190 ms.
* **Clean negatives:** CUDA graphs are worth ~0 on our decode (500 launches x
  ~2 us of Rust = 1 ms of CPU against a 45 ms step); L2 persistence is useless
  against a 6.70 GB/token working set; `cudaMemAdvise` does not close the managed
  memory gap on GB10 (165 vs 241 GB/s), so the existing loader design is right;
  sm_121 has no wgmma/tcgen05/TMEM, so warp-level `mma.sync` is the only option;
  `lm_head` is already at 239 GB/s.

**Where the research and my own measurement disagree:** it predicts the prefill
chunk optimum is T~8192 with a 3.5x MoE win. Measured, 4096 was best (1843
tok/s) and 8192 was worse (1801). At chunk 4096 the MoE stage is 468 ms per call
= 234 ms per 2048-token equivalent against 280.7 at chunk 2048, so the win is
1.2x, not 3.5x. Trust the measurement.

**The biggest single remaining prefill win is tensor cores in the QSA attention
kernel.** `k_qsa_attn_part` is FMA with a 5-step `__shfl_xor` reduction per
(query head, key) pair — **40 dependent shuffles per key**, which is what holds
it to 1.36 TFLOP/s on 344 GFLOP per chunk. `mma.sync.aligned.m16n8k16` appears
only in `tenyak_moe.cu` and `tenyak_vision.cu` today. The QK product is a
`[n_rep=8 queries, 256 dims] x [256 dims, nt keys]` GEMM and the PV product is
`[queries, keys] x [keys, 256]`, so both are mma-shaped. Converting them should
be worth 5-10x on 253.6 ms, i.e. ~200 ms of the 1149 ms prefill. This is a real
rewrite with fragment-layout work, not a tuning pass, and it changes the score
reduction order — so it needs the two-run drift bound checked, not assumed.

### 0.2 Decode: 50.8 ms/token → target ~32 ms (30+ tok/s)

| stage | ms/token | share | floor | headroom |
|---|---|---|---|---|
| other | 16.7 | 32.9% | ~13.5 | 1.2× |
| moe | 15.4 | 30.4% | ~10.1 | 1.5× |
| deltanet | 13.9 | 27.4% | ~0.55 | **25×** |
| qsa indexer | 2.0 | 4.0% | ~0.4 | 5× |
| ngram upload | 2.0 | 3.9% | ~0.2 | — |
| qsa attention | 0.7 | 1.4% | 0.19 | done |

**DeltaNet is the decode target**: 30 layers × 4 MiB of fp32 state read and
written is 120 MB, which is 0.55 ms at 222 GB/s, and it measures 13.9 ms.

### 0.3 Cold boot: 19.9 s → target <10 s

Instrumented split of a cold 67.7 GiB load (12 threads):
`cudaMalloc 203.0 s, H2D copy 98.7 s, MADV_DONTNEED 0.8 s` — **aggregate over
threads**, against a 19.9 s wall. `cudaMalloc` is the largest aggregate cost
because 1338 separate allocations contend on the CUDA allocator.

**Cold boot has ~2× run-to-run variance, which is the first thing to fix.**
Identical runs of `tools/coldboot 8 "1"` with unchanged code have measured
**19.9 s, 27.8 s, 36.7 s and 41.2 s**. Until that is understood, no cold-boot
change can be evaluated from a single sample — and the two experiments below
were each judged on one, so their verdicts are *inconclusive*, not settled.

Instrumented split of a cold 67.7 GiB load (12 threads):
`cudaMalloc 203.0 s, H2D copy 98.7 s, MADV_DONTNEED 0.8 s` — **aggregate over
threads**, against a 19.9 s wall. `cudaMalloc` is the largest aggregate cost
because 1338 separate allocations contend on the CUDA allocator.

* **Slab allocation (tried, reverted, verdict inconclusive).** Group file-adjacent
  tensors into runs capped at 256 MiB and promote a run as one `cudaMalloc` plus
  one `cudaMemcpy`, cutting 1338 allocations to ~270. One run measured 36.7 s
  against a 19.9 s baseline — but the baseline has since measured 41.2 s on
  unchanged code, so that comparison does not support a conclusion either way.
  Aggregate `cudaMalloc` did go *up* (203 s → 269 s), which is the one signal
  that survives: larger allocations may contend worse on the allocator, not
  better. Re-measure with repeats before judging. The implementation is in the
  history; the trap to avoid is a per-tensor offset inside a slab that is not
  16-byte aligned, which makes `cublasLtMatmul` return
  `CUBLAS_STATUS_NOT_SUPPORTED` (15) and presents as a mysterious GEMM failure in
  whatever layer first touches the tensor rather than as an alignment bug.
* **Caching cuBLASLt descriptors and the resolved algo per (m, n, k) (tried,
  reverted).** Decode 49.4 → 49.3 ms: noise. And it was actively harmful — the
  cache was a file-scope `static`, so a plan resolved against one `TyLt` handle
  was reused with another, and `cublasLtMatmul` rejected it. That verdict stands,
  because it was a correctness failure, not a timing comparison.

**What is left, unmeasured:**

* **Reduce allocation count without making allocations bigger.** The 1338
  tensors include many tiny ones (norm weights, biases, `A_log`, `dt_bias`).
  Merging only *small* tensors into shared buffers keeps the big expert
  allocations exactly as they are while removing the cheap-but-numerous ones.
  This is the opposite of the failed experiment and is worth a measurement.
* **Partial expert residency** would let a 1-token prompt promote ~9 GiB instead
  of 70. But a worker measured that **`cudaMalloc` on GB10 commits physical RAM
  eagerly** — a 32 GiB allocation that was never touched still dropped
  `MemAvailable` by 32.5 GiB and cost 8.9 s. So "allocate the whole tensor, copy
  only the routed slices" does **not** work; residency has to allocate per
  slice, not per tensor.
* **Zero-copy cold start** is the other route: `cudaHostRegister` the weight
  ranges and serve from mapped host memory (measured 162.8 GB/s vs 221.9 GB/s
  device), promoting to device in the background. Cold boot would then need only
  the pages the first token touches, at the cost of ~26% slower decode until the
  promotion finishes.
* **Engine construction itself is not free on a cold cache.** One cold run spent
  23.0 s in `Engine::new` against 0.3–3.4 s on others. That is probably the
  warmer racing ahead and starving `Engine::new`'s own allocations, since
  `release_warmer()` is called before `Weights::resolve` — but it is unverified,
  and it caps any warmer tuning: if construction is sometimes 23 s, no amount of
  warmer work gets cold boot under 10 s.

**The first thing to do here is make the measurement repeatable.** Run
`tools/coldboot 8 "1"` five times and report the distribution before changing
anything; a 2× spread means a single before/after pair proves nothing.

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
| `decodecheck` | 414 checks, **4 known failures** (§9) |
| `cargo test -p tenyak-tokenizer` | 6/6 + 1 doc-test |

`tools/baseline [fast|real|all]` runs this under the GPU lease.

Measured performance (warm, GPU uncontended, 1 stream, 40 layers):

- 1 stream @64k: prefill **1398 ms / 2048-token chunk (1465 tok/s)**, decode
  **50.8 ms/token (19.7 tok/s)**
- decode is now **context-independent** over 1k–64k: 50.9 ms at 1k, 50.8 at 64k
- cold start, 2048-token prompt **27.0 s**; 8-token prompt **19.9 s**
- vision tower 640×480 **27.2 ms/image** (was 55.2)
- state: 61.6 MiB fixed per sequence + 20.62 KiB/token → 2 streams @1M,
  5 @512k, 10 @256k, 20 @128k, 75 @32k. `memplan --slots 4 --len 524288
  --tokens 8192` plans **111.0 of 121.7 GiB**.

---

## 2. Ground rules

**Constraints**

- Rust or Zig; **no weight quantization**. Streaming n-gram embeddings from disk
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
into `tmp/venv-oracle` (it silently switches the vision goldens to a different
bicubic); `tmp/prompt-16k.txt` is token ids, not prose; `text_config.eos_token_id`
is 248044, not the chat terminator 248046; the `Engine` is `!Send`.

**Build and verify**

```bash
cd /home/shantanu/experiments/tenyak-engine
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

### 1. Cold boot: 27.0 s → target ~3 s for a first token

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
111.0 of 121.7 GiB.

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
stated (it plans 111.0 of 121.7 GiB, leaving ~10 GiB of page cache for a 38 GiB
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

**Still open:** no end-to-end VQA has been decoded on the real checkpoint. The
tower is verified stage by stage, the splice is verified (`visionfwd` 300/300),
the processor is bit-exact, and the server has the seam — but nothing has run an
image through all of it and produced text.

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

### 7. NVFP4 KV cache: measured, integration not started

**Why:** bf16 KV costs 20.62 KiB/token, which caps concurrency at 2 streams at
1M. The kernels are done and measured: **6.250 KiB/token** (3.30×), 20.4 dB SQNR
on real KV against the model's own 43.78 dB bf16 floor, quantize/dequantize at
224.6/219.8 GB/s (at the device read roofline).

**The case is capacity, not speed.** `indexer_budget = 2048` tokens at
`compress_ratio = 4`, so `k_qsa_attn` reads at most 2051 KV positions per query
however long the context is, while the indexer scores *every* pooled group. At
1M that is 42 MB of main KV against 671 MB of indexer keys per decode step, so
NVFP4 on the main KV cuts decode read traffic by **4.2%**, not 3.56×. What it
buys is 3.30× the streams and ~29 GiB of page cache back for the n-gram table at
4 × 512k.

**The numerics are marginal** and need their own end-to-end verification: on an
attention proxy 0.4% of argmax-P rows flip with `q = k` and 19% with a random
`q`. That is a measurement, not a gate.

**sm_121 has no usable FP4 tensor-core path.** `cvt.rn.satfinite.e2m1x2.f32` is
rejected for `.target sm_121` and accepted only for `sm_121a`; ptxas 13.0 rejects
every `mma.sync .kind::mxf4nvf4.block_scale` signature tried. Phase 2 must
dequantise to bf16 in shared memory (measured 0.88× a bf16 tile). **An e4m3 tile
is 1.50×** — so fp8 is the better candidate if quality matters more than the last
2× of capacity.

**Entry points:** `kernels/tenyak_nvfp4.cu`, `crates/tenyak-cuda/src/nvfp4.rs`,
`crates/tenyak-cuda/src/bin/nvfp4test.rs`, `crates/tenyak-engine/src/state.rs`.

**Done when:** a quantised KV path exists **with its own verification** — a
dequantise-and-compare check against the bf16 path plus a negative control — and
a measured tok/s and stream-count delta.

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

### 11. Clean `tmp/`

**Keep:** `tmp/venv-oracle` (the oracle needs it), `tmp/oracle/{tiny-*,real-*}`
goldens, `tmp/oracle/vision*`, and anything an item above needs to reproduce a
number.
**Safe to drop:** `tmp/oracle/*-old-dump`, `tmp/vcaps`, `tmp/mtp-work`,
`tmp/vision-work`, `tmp/parent-review`, `tmp/kernels-frozen` (stale),
`tmp/imgproc-work`, `tmp/nvfp4-work`, `tmp/venv-ref` (the unused vLLM install),
`tmp/venv-tok`, and `tmp/refbench/gguf` (106 GB, reproducible in ~5 min via
`tools/refbench/convert.sh`).

Re-run `tools/baseline fast` after cleaning to prove nothing needed the deleted
files.

### 12. Retire the merged worktrees and zombie task records

- Both older delegate branches are merged into master. The worktrees at
  `~/.t3/worktrees/tenyak-engine/t3-0235b218-…` and `…/t3-4fcb038d-…` can be
  removed with `git worktree remove` (the branches stay).
- Merged and safe to remove: `t3/implement-image-processor`,
  `t3/nvfp4-kv-kernels`, `t3/serve-sampler-http`,
  `t3/reference-engine-benchmark`, `t3/optimize-vision-attention`,
  `t3/qsa-flash-attention`, `t3/tile-qsa-indexer-scoring`.
- Four background-task records still report `running` and cannot be cancelled:
  `task_stop` answers `"Task is owned by another runtime"` because they belong to
  a runtime instance that died at an earlier T3 restart. They were proven inert
  (no process, no GPU work, no network, no writes). Only restarting T3 Code
  clears them.

### 13. Documentation

- `README.md` now exists.
- `docs/DESIGN.md` still predates the vision and MTP integration and says
  "Status: research + design. Nothing here is implemented yet", which is years
  out of date. §5 (Architecture) and §8 (Open questions) need bringing up to
  date, and §3.1's three-tier loader description should mention that the
  "background warm" tier is implemented and that `MADV_DONTNEED` means a restart
  is always a cold load.
- `docs/MTP.md` and the old `docs/BENCH.md` line both call `tmp/prompt-16k.txt`
  "a real-text prompt (Paul Graham essays)". It is 16,384 token ids, one per
  line. `tools/refbench/detok.py` turns it back into prose.
