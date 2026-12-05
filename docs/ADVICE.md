# Performance advice — what the roadmap is missing

Analysis only. **No GPU work was run and no engine code was changed.** Every
number is (a) quoted from `docs/BENCH.md` / `docs/BACKLOG.md` /
`docs/RESEARCH*.md`, (b) derived from checkpoint shapes with the arithmetic
shown, or (c) one read-only observation taken on this box for this report
(§1.3: page-cache residency via `mincore`, which reads no data and touches no
GPU). Anything that needs a GPU run to confirm is marked **unverified**.

`docs/RESEARCH.md` and `docs/RESEARCH-MTP.md` already cover a lot of ground. This
document does not repeat them. Where I disagree with them, I say so and give the
reason.

Baseline used: decode **44.7 ms/token** at 64k (stage split MoE 15.4,
DeltaNet 12.1, HC 6.8, lm_head 4.2, other 3.5, indexer 2.0, attention 0.7);
prefill **1915 tok/s** (see §1.2 for a caveat about which chunk size that is);
MTP on the current build from `docs/BENCH.md` (`ecbb92d`).

---

## 0. Ranked findings

| # | finding | gain on our numbers | cost | confidence |
|---|---|---|---|---|
| 1 | **MTP verify sends 30 GDN layers through the prefill chunk kernel.** That is about 5.5 ms of the 15 ms that one extra verify row costs. Together with per-row state checkpoints and a reduced-vocabulary draft head, MTP k=1 goes from 0.92× to about **1.3×**. | decode 43.2 → **~33 ms/token** at 16k (≈30 tok/s) | hours + 1–2 days + 1 day | high on the mechanism, medium on the size |
| 2 | **`MADV_DONTNEED` does not evict file pages.** The cold load fills the page cache with weights the GPU already holds, so later `cudaMalloc`s have to reclaim it. That plausibly explains both the 3.6 GiB/s "commit" rate and the 2× run-to-run variance. | cold boot 20–41 s → **maybe 8–12 s** if hypothesis H2 holds; variance collapses | 5 lines + one 2-minute test | high on the page-cache fact (observed), medium on the boot-time effect |
| 3 | **"Chunk 4096 is the optimum" and "MoE is at its floor" are both artefacts of `BM=64`.** At chunk 4096 MoE takes 468 ms against a 270 ms DRAM floor. | prefill **+7–13%** (70–130 ms per 2048 tokens) | 2–3 days; can be bit-exact | medium-high |
| 4 | **Keep weights alive across restarts** with a holder process and CUDA IPC. | process restart 20–40 s → **~2–3 s** (dev loop and server restarts) | 2–3 days | medium (unverified on GB10) |
| 5 | **DeltaNet prefill: adopt upstream's own two-phase structure** before attempting tensor cores. | 315 → **~210 ms** per chunk on existing FMA code, and it is *more* faithful to upstream | 3–4 days | medium |
| 6 | **Prefix/session caching is almost free on this architecture** (a 61.6 MiB snapshot already exists and is proven exact). | multi-turn TTFT: a 16k history costs 8.6 s → ~0 | 2–3 days | high on the mechanism; the gain depends on the workload |
| 7 | **Floors:** decode is 28.9 ms, not 30.2; prefill is ~5,400–5,900 tok/s and mostly compute, not bandwidth; cold boot through `cudaMalloc` may have a ~19.5 s floor, not 6.7 s. | re-targets the roadmap | — | see §1 |

---

## 1. Sanity-checking the floors (question 4)

### 1.1 Decode: 28.9 ms, not 30.2 ms

The 30.2 ms floor divides 6.70 GB by **222 GB/s**, which is the *copy*
bandwidth. `docs/BENCH.md` measures **235 GB/s read**, and our own `lm_head`
sustains **239 GB/s** (1.017 GB in 4.25 ms). A decode step is a pure read stream,
so the read rate is the right divisor:

```
weights     6.70 GB / 239 GB/s                                  = 28.0 ms
non-weight  GDN state r+w   30 × 4 MiB                = 126 MB
            QSA KV          10 × 2051 × 2 × 256 × 2 × 2 B = 42 MB
            indexer keys    10 × 16384 × 128 × 2 B (64k)  = 42 MB
                                                       210 MB  =  0.9 ms
floor                                                          = 28.9 ms  (34.6 tok/s)
```

So the gap is **1.55×, not 1.48×**, and the no-speculation ceiling is
**~35 tok/s, not 33**. This is a small correction, but it moves every
"we are N% off" statement in the backlog.

### 1.2 Prefill: the floor is mostly compute, and it is chunk-dependent

The 6,434 tok/s figure is 70.67 GB of weights per **2048-token** chunk. Two
problems:

1. **You run chunk 4096.** At 4096 the weight floor is 12,870 tok/s; at 8192
   it is 25,700. Weight bandwidth stops binding.
2. **What binds instead is ~6.2 GFLOP/token of GEMM-shaped work** that the floor
   never budgets:

| per token | GFLOP |
|---|---|
| GDN projections (33.6 M params × 30 × 2) | 2.01 |
| routed experts (8 × 3.15 M × 40 × 2) | 2.01 |
| HC down + up + inject (81 mixes) | 0.68 |
| QSA projections incl. indexer (28.6 M × 10 × 2) | 0.57 |
| QSA attention (688 GFLOP / 2048) | 0.34 |
| shared expert + router | 0.29 |
| GDN chunk core (306 GFLOP / 2048) | 0.15 |
| indexer scoring, 64k, averaged over the prefill | ~0.08 |
| **total** | **~6.1–6.2** |

A per-stage floor (GEMMs at the measured 45 TFLOP/s cuBLASLt rate, bytes at
239 GB/s, stages not overlapped across kernel boundaries), in ms per 2048
tokens:

| stage | chunk 4096 | chunk 8192 | binding term |
|---|---|---|---|
| MoE | 135 (bytes) | 103 (FLOPs) | weights at 4096, compute at 8192 |
| GDN (proj 92 + core 10–20) | ~108 | ~108 | compute |
| HC (31 GEMM + ~12 GB activation traffic) | ~50 | ~50 | activation traffic |
| indexer | ~30 | ~30 | — |
| QSA projections | 26 | 26 | compute |
| QSA attention (688 GF at the 34 TF the vision mma kernel achieves) | ≥20 | ≥20 | compute, if KV reuse is ideal |
| lm_head + other | ~10 | ~10 | — |
| **sum** | **~380 → 5,400 tok/s** | **~347 → 5,900 tok/s** | |

The headline number barely changes. Its **composition** changes completely:
~65% of the floor is non-MoE compute (GDN, HC, projections), and MoE is
*compute*-bound once the kernel is fixed (§3.2). The current gap is
**2.8–3.1×**, and it is closed by kernel efficiency, not by bandwidth.

**Inconsistency in the brief:** "1915 tok/s (1.15 s / 2048-token chunk)" does
not compute — 2048 / 1.15 = 1781. The stage split (sums to 1145 ms) is the
chunk-2048 profile. I take 1915 tok/s to be chunk 4096 (≈1.07 s per 2048-token
equivalent), with MoE at 234 ms per 2048 equivalent (`docs/BACKLOG.md`). Please
re-profile at the chunk size you actually run. Stage shares at 4096 differ from
the table above.

### 1.3 Cold boot: the 6.7 s floor ignores allocation, and the page cache is not being released

`docs/BENCH.md` has the two numbers that decide this:

* one promoter, 70.19 GiB: **`cudaMalloc` 19.47 s** → 3.6 GiB/s;
* "a 32 GiB allocation that was never touched … cost 8.9 s" → 3.6 GiB/s again;
* 12 promoters: **`cudaMalloc` 203 s aggregate in a 19.9 s wall**. That means
  ~10 threads sat inside `cudaMalloc` for the whole load, which is what a
  serialised allocator looks like.

**If** 3.6 GiB/s is the inherent commit rate (hypothesis H1), then the floor
through `cudaMalloc` is 67.7 GiB / 3.6 GiB/s ≈ **19 s**. The best measured
boot (19.9 s) is already at that floor, slab allocation could never have helped
(it does not reduce committed bytes), and the 6.7 s disk floor is unreachable on
this path.

**But there is a second explanation (H2), and I found evidence for it on the
box.** `ModelStore::drop_source_pages` (`crates/tenyak-model/src/store.rs:432`)
calls `madvise(MADV_DONTNEED)` on the file-backed mapping. On Linux that zaps
the process's PTEs. **It does not remove the pages from the page cache** —
`madvise(2)`: subsequent access "repopulat[es] the memory contents from the
up-to-date contents of the underlying mapped file", and the page stays cached.
Read-only `mincore` over the shards just now, with no engine process running:

```
experts  resident   38.1 GiB of 61.5 GiB
dense    resident    1.1 GiB of  5.3 GiB
ngram    resident    4.0 GiB of 38.1 GiB
```

(script: `incore2.py` in my scratchpad; it is `mmap` + `mincore` and reads no
data.) So a cold load keeps up to 67.7 GiB of page cache alongside 67.7 GiB of
device copies. Past ~50 GiB loaded, every `cudaMalloc` has to direct-reclaim
the pages that this same load just read. Reclaim at 4 KiB granularity inside
the allocator would show up exactly as "slow, serialised `cudaMalloc`". Its cost
would depend on how much *other* page cache was present at start (other agents'
builds, the 106 GB GGUF in `tmp/refbench`), which matches the
**19.9 / 27.8 / 36.7 / 41.2 s** spread on unchanged code. It also explains the
23 s `Engine::new` outlier.

**Decisive test (2 minutes, GPU lease needed):** run `tools/coldcache`, then
time `cudaMalloc(16 GiB)` once with `MemFree` high, and once after
`cat shards > /dev/null` has filled the cache. If the first is ≪ 4.4 s, H2 holds.

**Fix if H2 holds (5 lines):** in `drop_source_pages`, after the `madvise`, call
`posix_fadvise(fd, offset, len, POSIX_FADV_DONTNEED)` on the shard's fd — the
same call `tools/coldcache` already uses. Order matters: unmap first, because
`fadvise` skips pages that are still mapped. Also log `MemFree`/`Cached` at
boot start, so that boot-time variance can be correlated with them. The robust
version is to bypass the page cache entirely: `O_DIRECT` `pread` of 8–16 MiB
blocks on 12 threads into pinned bounce buffers, then `cudaMemcpyAsync`. With
nothing to reclaim, the floor goes back towards max(disk 6.7 s, commit rate on
free pages).

**Also wrong in `docs/BENCH.md`:** "a restart always re-reads everything" is
not true in the page-cache sense — 38 GiB of experts are cached right now. It is
only true because `tools/coldboot` evicts deliberately.

---

## 2. MTP (question 2): mostly (a) for α₁, partly (b) at depth, definitely (b) for speed

### 2.1 What I checked in `mtp.rs`, and agree is correct

These match `docs/RESEARCH-MTP.md` §7.3, which I re-derived independently:

* **Positions:** row `p` = (trunk hidden at `p`, token at `p+1`, RoPE position
  `p`). This is vLLM's drafter contract and matches upstream's own
  `torch_chunk`-style shift.
* **No verify off-by-one:** logits row `i` is compared against `drafts[i]`.
* **The bonus token is used** in both branches.
* **Draft temperature:** greedy on both sides. That is consistent for greedy,
  but wrong for the served temperature-1 default (RESEARCH-MTP §3.4).
* **"Conditioned on more than one step":** the head *is* conditioned on the full
  context. It is a real attention layer, and `mtp_sync` fills its KV for every
  prefill row (`mtpspeed.rs` calls it after every chunk). There is no
  single-step limitation to remove.

### 2.2 The α₁ evidence is weaker than the brief says

* **The reference is not independent.** `tmp/mtp-work/head_agreement.py` builds
  the head with `tools/oracle/mtp_ref.py` — the same wiring `mtpcheck` checks
  the engine against. `docs/MTP.md` §11.4 says so itself.
* **It runs on 47-token windows with no prefix.** The script slices
  `ids[offset : offset + tokens]` and runs the trunk on that slice alone. So
  "61.7% on tokens 1008–1055" is a 48-token context, not 1008 tokens of context.
  The 76.6% vs 61.7% "decline with position" is a different 48-token excerpt,
  and the gap is 1.6 standard errors (SE ≈ 0.094).
* **It scores human prose (teacher-forced on the prompt).** The engine scores
  the model's own greedy continuation. These are different distributions.
* **The engine numbers are 64–128 steps.** SE on α₁ ≈ 0.06.
* **The "4th draft never accepted" claim carries almost no information.** At
  k=4, 16k: ≈33 steps; P(≥3 accepted) ≈ 0.94 − 0.83 = 0.11. So only **~3.5 steps
  ever reached depth 4**. 0 of 3.5 bounds α₄ < ~0.57 at 95%. RESEARCH-MTP's
  "α₄ < 0.10" is wrong for the same reason.
* **External anchor (weak):** an AMD/ATOM run of Qwen3-Next-80B-A3B MTP at k=1
  logs per-position acceptance **0.906**, dataset unstated
  ([ROCm/ATOM#772](https://github.com/ROCm/ATOM/pull/772)). A study of MTP
  inference reports a 74.3% / 62.8% median for positions 1/2 on plain text
  ([arXiv 2609.35188](https://arxiv.org/pdf/2609.35188)). Our 0.684 sits inside
  that range. **Not enough to call α₁ a bug.**

**Verdict on α₁: (a), provisionally.** A bug is not demonstrated, and neither
is the absence of one. To settle it cheaply, run `head_agreement` **with the
full prefix** over ≥2,000 positions of the *model's own chat-templated output*
(serve-shaped: system prompt plus a task such as "summarise the essay above").
Raw essay continuation with no chat template is the highest-entropy regime an
instruct model can be put in. Report α₁ with its SE.

### 2.3 Depth ≥ 2: pollution matters more than RESEARCH-MTP concluded

RESEARCH-MTP §3.2 found the pollution (accepted draft rows keep KV built from the
head's own `multi_hidden`; `mtp_sync` refuses to rewrite them). It then called it
negligible because 35 rows are 1.7% of a 2048-token budget. **That counts keys,
not attention mass.** The polluted rows are always the *most recent* ones: at k=3
with ~0.94 accepted per step, roughly half of the last ~10–20 positions are
self-generated. For a head whose job is next-next-token prediction, recent-token
attention mass is plausibly dominant. So pollution can depress α₂/α₃ **in the
64-token runs that were measured**, not only in long generations.

**Fix (cheaper than RESEARCH-MTP §7.1 suggests):** in `speculative_step`, always
`load_snapshot(slot, l − 1)` and set `rows = l` before `mtp_sync`. Sync then
refills rows `l … l+accepted` from trunk hidden states, in one batched
`mtp_layer` call of `accepted + 1` rows. The snapshot ring already holds row
`l − 1` (`snap_rows ≥ k + 1`), and the indexer groups are rebuilt naturally
because rows are re-written in order from a rewound bookkeeping state. No
pooled-key surgery is needed. Cost ≈ head layer × (a+1) rows ≈ +0.5 ms/step.

**Measure per-depth conditional acceptance** (`P(accept d | accepted d−1)`)
with and without the fix, over ≥1,000 steps. Pooled accept length cannot
separate these effects.

### 2.4 The speed side has a definite (b): the verify forward uses the prefill DeltaNet kernel

`forward.rs:1227`: `if groups.len() == t { gdn_recurrent } else { gdn_chunk }`.
A verify forward is `k+1` rows from **one** slot, so `groups.len() = 1 ≠ t`, and
all 30 GDN layers run `k_gdn_chunk`. That kernel pads to a 64-token chunk and
does the full UT transform with 1 CTA/SM. The cost, from the prefill profile:

```
GDN core ≈ 227 ms per 2048 chunk = 7.6 ms/layer, 3 waves × 32 chunks
→ t_chunk ≈ 7.6 / 96 = 79 µs; a 1-chunk call = 3 waves × 79 µs = 0.24 ms/layer
→ 30 layers ≈ 7.1 ms, vs ~1.5 ms for the recurrent path at 2 rows
```

**Cross-check against measurement:** verify (2 rows) 58.22 ms − baseline 43.22
= **15.0 ms** for one extra row. The extra row's experts are 1.94 GB / 239 GB/s
= 8.1 ms. The unexplained **6.9 ms** matches the ~5.6 ms GDN difference plus
small-T overheads. So the "irreducible 2.0 GB per row" is 8 ms, and ~7 ms of the
15 ms marginal row is a dispatch choice.

`k_gdn_recurrent` already walks multi-row segments in row order (it takes
`seg_count`), so **the fix is to change the condition** to "max segment length
≤ 8". Bonus: verify rows then use the *same* kernel as plain decode, which makes
greedy speculation numerically closer to greedy decode (relevant to Tier 4 #10).
This is also exactly where vLLM's per-row state stores
(RESEARCH-MTP §4.1) go, so do the two together.

### 2.5 The draft's `lm_head` is 4.6 of its 4.9 ms — use a reduced draft vocabulary

Each draft token reads the full 248,320 × 2048 `lm_head` (1.02 GB). **FR-Spec**
([arXiv 2502.14856](https://arxiv.org/abs/2502.14856), ACL 2025, code at
`github.com/thunlp/FR-Spec`) restricts *only the draft's* LM head to the
top-N most frequent tokens. Verification keeps the full head, so the output is
unchanged; they report a 75% LM-head reduction and 1.12× over EAGLE-2, with no
retraining. EAGLE-3 does the same with a 32k draft vocabulary.

For us, take the top 32,768 rows by frequency over a tokenised mix of the
serving traffic and copy them into a contiguous `[32768, 2048]` buffer
(134 MB), plus an `i32` index map back to full ids. Draft `lm_head` 4.6 →
**0.56 ms**. The acceptance cost is the probability mass of trunk argmaxes outside
the subset — ~1–2% on English (**unverified for this tokenizer**; measure
coverage on a held-out corpus before building it).

### 2.6 What MTP k=1 is worth on the *current* build with these fixes

Current k=1 per step (BENCH `ecbb92d`, 16k): draft 4.94 + verify 58.22 +
rollback 13.98 (averaged per step) + sync 1.52 = 78.65 ms for 1.684 tokens
= 46.7 ms/token, **0.926×**.

| fixes applied | step (ms) | ms/token | vs 43.22 |
|---|---|---|---|
| none (today) | 78.65 | 46.7 | 0.93× |
| F1 GDN recurrent dispatch (verify −5.5) | 73.1 | 43.4 | 1.00× |
| F1 + F2 per-row state checkpoints (rollback → ~0.2) | 59.4 | 35.3 | 1.22× |
| F1 + F2 + F3 FR-Spec draft head (draft → ~0.9) | 55.3 | **32.8** | **1.32×** |

Break-even α₁ with F1–F3 is **0.28**. If the decode kernels also improve
(§3.3) the ratio holds: base 36 ms → step ≈ 0.9 + 44.4 + 0.2 + 1.5 = 47.0 ms →
**27.9 ms/token ≈ 36 tok/s**. That is past the "33 tok/s ceiling", because the
ceiling assumes the 4.7 GB of dense weights are read once per *token*, and
speculation reads them once per *step*.

**Stay at k=1** until §2.3's fix and the per-depth statistics are in. The k=2
estimate with F1–F3 is 64.6 / 1.833 = 35.2 ms, which is worse than k=1 at the
measured α₂.

**Still required:** rejection sampling for the temperature-1 serving default
(RESEARCH-MTP §3.4). The table above is greedy-only.

---

## 3. Techniques not in RESEARCH.md / BACKLOG.md (question 1)

### 3.1 Cold boot — §1.3 plus a weight-holder process

**Weight holder with CUDA IPC.** A tiny long-lived process does the 20–40 s load
once, holds the device allocations, and exports them: `cudaIpcGetMemHandle` per
allocation, or better, one `cuMemCreate` arena exported with
`CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR` and passed over a Unix socket with
`SCM_RIGHTS`. Engine processes import it (`cudaIpcOpenMemHandle` /
`cuMemImportFromShareableHandle` + `cuMemMap`) and point `ModelStore`'s
resident table at it.

* **Gain:** every engine start after the first — every `ctxbench`,
  `forwardcheck` and server restart — goes from 20–40 s to roughly CUDA context
  init plus import ≈ **2–3 s**. This also speeds up every agent's iteration loop
  on this box, which is probably the largest productivity win available.
* **Cost:** 2–3 days. The lease tooling must know the holder owns 67.7 GiB.
* **Unverified:** that legacy IPC or VMM POSIX-fd export works on GB10's
  integrated memory (it is the supported Linux path on discrete GPUs). Check
  with a 50-line probe before building.

**An alternative to test, with a low prior:** anonymous memory with
`madvise(MADV_HUGEPAGE)` (THP is in `madvise` mode on this box, so no root
needed), filled by `O_DIRECT` reads and then `cudaHostRegister`ed. The measured
135–163 GB/s for host memory came from 4 KiB-page allocations. If GPU TLB reach
is the reason, 2 MiB pages might approach device bandwidth and remove
`cudaMalloc` from boot altogether. **Unverified, maybe 30% likely**, but it is a
one-line change to `crates/tenyak-cuda/src/bin/tiers.rs`. `shmem_enabled` is
`never` and `nr_hugepages` is 0, so the hugetlbfs/memfd variants need root.

### 3.2 MoE prefill kernel: `BM=64` is why chunk 4096 "is the optimum"

RESEARCH.md §3.2 predicted chunk 8192 at a 3.5× MoE win and flagged that
`BM=64` would cap it. The backlog then measured 4096 > 8192 and concluded "trust
the measurement". **The measurement tested the kernel, not the chunk size.**

`k_moe_gemm_gate_up/down` (`kernels/tenyak_moe.cu:564/725`; `TY_BM 64, TY_BN 32,
TY_BK 64`, 128 threads, register-staged double buffer, no `cp.async`) streams
each expert's weights into SMs once **per M-tile**. Pairs per expert ~ Poisson
with mean 8T/256:

| chunk | mean pairs/expert | weight passes, BM=64 | weight passes, BM=256 |
|---|---|---|---|
| 2048 | 64 | ~1.5 | ~1.0 |
| 4096 | 128 | ~2.5 | ~1.0 |
| 8192 | 256 | ~4.5 | ~1.5 |

Measured MoE at chunk 4096: 468 ms per call, against a DRAM floor of
64.4 GB / 239 = 270 ms and a compute floor of 9.3 TFLOP / 45 = 206 ms. 468
≈ 270 + 206, which is what an un-overlapped, L2-re-reading kernel looks like.

**Do this:** BM 128 or 256 (8 warps, 4×2), BN 64, 16-byte `cp.async` with 2–3
stages and swizzled smem (RESEARCH.md §1.3 ladder: `cp.async` alone was 2.8× on
sm_120). Choose BM per call from the max per-expert count. Keep `BK=64` and the
K-loop order. **Each output element's fp32 accumulation order is then unchanged,
so `gate_up` can be verified bit-exact against the current kernel.** That is the
lowest-risk verification this project has available. `down` uses `atomicAdd`
and is already order-nondeterministic.

Also replace the scalar fp32 `atomicAdd` in `down`'s epilogue (T·8·2048 =
67 M atomics per layer at chunk 4096, 2.7 G per call) with
`red.global.add.v4.f32` (sm_90+), which cuts it to a quarter of the operations.
**Unverified size**; it could be 10–40 ms per 4096 call.

**Gain:** MoE per 2048-token equivalent 234 → ~135 (chunk 4096) or ~105–115
(chunk 8192, after bounding the indexer score buffer per RESEARCH.md §3.3), i.e.
**70–130 ms per 2048 tokens = +7–13% prefill**. Then re-sweep the chunk size.

**Decode MoE, a mechanism RESEARCH.md did not name:** at T=1 every expert's
M-tile is 64 rows with 1 live row. The padded `mma` work is
64 × (2048·1024 + 512·2048) × 2 × 8 × 40 ≈ **129 GFLOP per token ≈ 2.6 ms** of
tensor work, serialised with the loads in a 2-stage register pipeline. A
dedicated T ≤ 8 GEMV path (warp-per-output-rows, 16-byte loads, shared expert
folded in as a 9th expert, one kernel each for gate_up and down) is worth
**3–5 ms/token** (15.4 → ~11). RESEARCH.md §3.4's split-K is one way to get
there; a GEMV that does not issue padded `mma` is the cleaner one.

### 3.3 Decode: what is left after MoE

| item | gain (ms/token) | note |
|---|---|---|
| HC: 2 kernels per mix (RESEARCH.md §4.2) | ~3 | floor 680 MB / 239 = 2.8 ms; measured 6.8 |
| GDN decode: fold `in_proj_b/a` (N=32 each) into the `qkv` GEMV by concatenating weights at load; fuse conv1d + split + recurrent + norm_gated into one kernel per layer (vLLM's `fused_gdn_decode_post_conv`) | 1.5–2.5 | measured 12.1 vs 9.0 floor (2.02 GB / 239 + 0.55) — larger than RESEARCH.md's 0.9 ms estimate, which used the old 10.5 ms reading |
| Programmatic Dependent Launch (`cudaLaunchAttributeProgrammaticStreamSerialization` + `griddepcontrol.wait` after each kernel's weight prefetch) | 1–3 | hides the ramp/drain bubble at ~500–1500 kernel boundaries. **Unverified on sm_121** (documented for cc ≥ 9.0); cuBLASLt kernels will not participate |

Total realistic: 44.7 → **~35 ms** without MTP. RESEARCH.md says ~34; we agree
within noise.

### 3.4 DeltaNet prefill: upstream's two-phase form first, tensor cores second

Upstream's `torch_chunk_gated_delta_rule` (local `refdata/upstream/modeling_qwen4_moe.py:243`)
is explicitly two-phase:

* **Phase 1, parallel over all chunks:** `ut_system`, `intra_chunk_attn`, and two
  triangular solves giving `new_values` (u) and `k_cumdecay` (w).
* **Phase 2, sequential:** `v_new = u − w·S; out = q·S + intra·v_new;
  S = S·γ + kᵀ·v_new`.

`k_gdn_chunk` instead does the forward substitution *inside* the sequential loop,
against an S-dependent right-hand side (P2–P3). It also recomputes UT and intra
in each of the `ndv=4` blocks.

Split it the way upstream does:

* **Kernel A** — one block per (chunk, head): T/64 × 32 = 1024 blocks at 2048,
  2048 at 4096, so the GPU is full. It computes UT, intra, u and w using the
  existing `gemm_tn_bf16` and substitution device functions, about 1.57 M MACs
  each, and writes u, w (fp32 64×128) and intra (fp32 64×64), 80 KB per block.
* **Kernel B** — today's 128-block sequential walk, now only `w·S`, `q·S`,
  `intra·v_new` and `kᵀ·v_new`: **917 k MACs per block-chunk vs 2.03 M today**,
  with no redundancy and no latency-bound substitution.

Estimate per 2048 chunk: projections 88 + A ~8–10 + A↔B traffic
(80 MB × 2 × 30 = 4.8 GB → 20 ms) + B ≈ 227 × 0.45 ≈ 100 → **~215 ms vs 315**.
It reuses existing FMA code, needs **no scan machinery**, and is *more* faithful
to upstream: same algebra order, fp32 u/w as upstream keeps them. Then put
tensor cores and RESEARCH.md's P-way scan on kernel B alone (→ ~125 ms total).
**Unverified:** whether the current substitution order is what the drift bound
was fitted to. Re-derive the bound; do not refit it.

### 3.5 Prefix / session caching — the fixed 61.6 MiB state makes it nearly free

There is no prefix caching anywhere in `crates/` (grep for prefix/radix finds
nothing). On a pure-attention model a prefix cache is KV pages plus a radix tree.
Here, 30 of 40 layers are a fixed-size state, and `StateSnapshot`
(`state.rs:385`) already captures *everything* a forward mutates — GDN state,
conv histories, PLE conv, indexer bookkeeping — and `rollback_selftest` proves
it bit-exact.

* **Multi-turn chat on a retained slot:** keep the slot and its `ngram_ctx`
  between turns. The next turn prefills only the new tokens. A 16k-token history
  currently re-prefills in 16384 / 1915 = **8.6 s of TTFT**; with the slot kept,
  it costs ~0.
* **Shared system prompt / fork:** snapshot after the shared prefix (61.6 MiB)
  and copy its KV rows into the new slot (20.6 KiB/token: a 4k prompt is 84 MB,
  ≈0.4 ms at 220 GB/s).
* **Cost:** serve-layer session/prefix matching plus memory budgeting against
  `memplan`. **Gain:** does not move `ctxbench`; moves real TTFT by the
  history-to-new-token ratio.

### 3.6 The n-gram table at long context: use `io_uring`, not more `pread` threads

At 3 × 512k decode, "ngram upload" is **15.6 ms of a 92.7 ms step (16.8%)**; at
1M it is 4.7 ms; at 3 × 512k prefill, 477 ms per 6144 rows. With 10 GiB of page
cache against a 38 GiB table, these are cold 4 KiB random reads. Decode needs
3 × 16 = 48 per step, all known as soon as the tokens are sampled.

`io_uring` with `O_DIRECT`, registered buffers, and all 48 (decode) or
~100k (prefill chunk) reads submitted at once completes in about **one NVMe
latency (~0.1 ms)** for decode, and at NVMe random-read IOPS for prefill instead
of 8-thread synchronous faults. Expected: up to ~15 ms/step at 3 × 512k decode.
**Unverified** that the 15.6 ms is I/O rather than the queue-blocking artefact
RESEARCH.md §4.1 describes at 64k; one `strace -c` or `/proc/<pid>/io` sample
during a long run would tell. Irrelevant at 1 stream / 64k, where the table fits
in the page cache.

---

## 4. Re-ranking the remaining work (question 3)

Ordered by expected gain per unit of risk:

| order | item | gain | risk / cost |
|---|---|---|---|
| 1 | **§1.3 test + `posix_fadvise` fix** | cold boot maybe 2×, variance gone | trivial; no numerics |
| 2 | **MTP F1 (GDN dispatch)** | −5.5 ms per verify | hours; a host-side condition |
| 3 | **MTP F2 (per-row state checkpoints)**, then **F3 (FR-Spec draft head)** | decode → ~33 ms at k=1 | 1–2 days + 1 day; exact by construction (verification unchanged) |
| 4 | **MoE prefill kernel (BM↑, `cp.async`) + chunk re-sweep** | +7–13% prefill | 2–3 days; `gate_up` bit-exact-checkable |
| 5 | **Decode MoE T ≤ 8 GEMV path** | 3–5 ms/token; also cheapens verify | 1–2 days; self-contained |
| 6 | **HC fusion** (RESEARCH.md §4.2) | ~100 ms prefill, ~3 ms decode | 3–4 days; must preserve the bf16 rounding points |
| 7 | **Weight-holder IPC** | restarts 20–40 s → ~3 s | 2–3 days; probe first |
| 8 | **DeltaNet prefill, phase split (§3.4)**, then tensor cores | ~100 ms, then ~90 more | 3–4 days + a week; drift bound re-derived |
| 9 | **Prefix/session caching** | workload TTFT | 2–3 days |
| 10 | **QSA tile-union** | 80–120 ms | largest effort; **first** measure the adjacent-row union (RESEARCH.md §7) and do the cheap "hoist q" step |
| 11 | MTP §2.3 pollution fix + per-depth stats, then revisit k=2 | unknown | 1 day |

**Drop:**

* **Per-slice expert residency.** E_touched(T) = 256·(1 − (31/32)^T) is
  **251.3 at T=128**, so any prompt over ~128 tokens needs 98% of every layer's
  experts — and a chat request's template alone is near that. It only helps a
  sub-32-token first token, and `cudaMalloc`'s eager commit makes it expensive.
  §1.3 and §3.1 attack the real cost.
* **"Decode's systemic 1.48×" as a work item.** It is not one item. It is
  §3.2's GEMV path, HC fusion, GDN decode fusion and PDL, totalling ~10 ms. Track
  those individually.
* **Tree drafting, MTP k ≥ 2, NVFP4 KV as a speed lever** — already shown
  negative or capacity-only.

**Moved down:** QSA tile-union from first to tenth. It is the largest rewrite
with the least certain return, and its value depends on an overlap statistic
nobody has measured.

---

## 5. Clean negatives from this pass

* **lm_head exact-pruning for the trunk.** You cannot skip vocabulary rows
  exactly. Cauchy–Schwarz or ball-tree bounds in 2048-d are far looser than
  logit margins, and both greedy and top-k=20 need the exact top set. Pruning is
  valid **only** for the draft (§2.5).
* **L2 prefetch / persistence of next-layer weights.** Same reason as
  RESEARCH.md §5.2: effective L2 is 8–12 MB against a 67 MB GDN layer. PDL is the
  form of this that works.
* **Overlapping `in_proj_z` with the GDN core on a second stream.** The core
  holds 88.5 KiB of smem per SM, so GEMM CTAs cannot co-reside. At most the
  0.33-wave tail is recoverable: <15 ms per chunk. Not worth the stream
  bookkeeping before §3.4.
* **n-gram row prefetch at decode for the top-20 candidate tokens.** Warm
  gathers are 0.014 ms at 1 stream. It only matters at long context, where §3.6
  is the better fix.

---

## 6. What I could not verify

1. **H1 vs H2 for cold boot (§1.3).** The page-cache retention is observed; its
   effect on `cudaMalloc` is inferred. The 2-minute test decides it.
2. **The size of the GDN-dispatch saving (§2.4).** It is derived from the
   prefill profile's per-chunk time. A `forward(T=2)` with `TENYAK_GPUPROF=1`
   gives it directly.
3. **FR-Spec coverage for this 248k multilingual tokenizer (§2.5).**
4. **That CUDA IPC / VMM fd export and THP-registered host memory behave on GB10
   as on discrete GPUs (§3.1).**
5. **MoE weight passes (§3.2).** Derived from tile counts and a Poisson routing
   model; L2 may absorb some re-reads at 2048. An `ncu` DRAM-bytes read on one
   MoE call at chunk 4096 settles it.
6. **Whether α₁ = 0.68 is the head's true quality (§2.2).** Needs the full-prefix,
   chat-templated, ≥2,000-position measurement.
7. **The pollution effect size (§2.3).**
8. **PDL support and gain on sm_121 (§3.3).**
9. **Every per-stage prefill number at chunk 4096.** The provided split is at
   2048.

## 7. Sources

* Linux `madvise(2)` / `posix_fadvise(2)` semantics for file-backed
  `MADV_DONTNEED`.
* FR-Spec — [arXiv 2502.14856](https://arxiv.org/abs/2502.14856),
  [ACL 2025](https://aclanthology.org/2025.acl-long.198),
  `github.com/thunlp/FR-Spec`.
* Qwen3-Next MTP k=1 acceptance 0.906 (dataset unstated) —
  [ROCm/ATOM PR #772](https://github.com/ROCm/ATOM/pull/772).
* MTP per-position acceptance on plain text —
  [arXiv 2609.35188](https://arxiv.org/pdf/2609.35188); recursive-MTP decay —
  [Red Hat, FastMTP heads](https://developers.redhat.com/articles/2026/09/08/optimize-vllm-speculative-decoding-fastmtp-heads).
* Local: `crates/tenyak-engine/src/{mtp.rs,forward.rs,state.rs,bin/mtpspeed.rs}`,
  `crates/tenyak-model/src/store.rs`, `kernels/{tenyak_moe.cu,tenyak_gdn.cu}`,
  `crates/tenyak-cuda/src/bin/tiers.rs`, `tmp/mtp-work/head_agreement.py`,
  `refdata/upstream/modeling_qwen4_moe.py:243–372`, `/sys/kernel/mm/transparent_hugepage/*`,
  and `mincore` over the model shards.
