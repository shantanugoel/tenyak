# Research 2 — closing the gap to the floors

Research only. **No GPU work was run and no engine code was changed.** Every number
is either (a) quoted from `docs/BENCH.md` / `docs/BACKLOG.md` / the task brief,
(b) derived from the checkpoint's shapes and this box's measured bandwidths with
the arithmetic shown, (c) read off the source in this repo, or (d) cited from a
paper/repo with the URL. Anything that needs a GPU run is marked **unverified**.

`docs/RESEARCH.md`, `docs/RESEARCH-MTP.md`, `docs/RESEARCH-MTP-CLAIMS.md` and
`docs/ADVICE.md` already cover a lot. This document does not repeat them. Where I
disagree with them I say so and give the arithmetic. Three of the five questions in
the brief turn out to have answers that change the *ordering* of the roadmap, not
just add items to it.

Baseline (task brief, warm, 1 stream, 65,536 ctx, chunk 4096, per 2048-token
equivalent):

```
PREFILL 1013 ms                          DECODE 45.21 ms/token (floor 28.9)
  deltanet       262                       moe          15.4
  qsa attention  253                       deltanet     12.1
  moe            235                       hyper-conn    6.0
  hyper-conn     110                       lm_head       4.2
  qsa indexer     83                       other         3.5
  hc-post         32                       indexer       2.0
  other           29                       attention     0.7
  n-gram           7
  lm_head          2
```

---

## 0. Ranked findings

| # | finding | gain on our numbers | cost | confidence |
|---|---|---|---|---|
| 1 | **The QSA tile-union should use a logical tile of R=16 rows, not vLLM's R=2.** The register/smem constraint that forced R=2 in Triton disappears in CUDA if warps share the gathered K/V tile and own disjoint row subsets. R=16 is where the traffic and compute terms cross. | prefill `qsa attention` 253 → **~40–70 ms**; **−185…−210 ms/chunk = 18–21% of prefill** | 1–2 weeks (real rewrite + a union-build kernel) | high on the mechanism; **the union size must be measured first** |
| 2 | **Decode launches 1790 kernels per step, not ~500.** Derived from the source. At the 2–4 µs per-kernel GPU boundary cost that SGLang measured, that is 3.6–7.2 ms of pure idle — 8–16% of the step. This is the "systematic" gap. | reframes the decode gap as **1.35×, not 1.56×**; sets the achievable floor at ~33 ms | — (a count, not a change) | high (it is a source count) |
| 3 | **Two-stream intra-sequence overlap (ISO).** Split the prefill into two 4096-token sub-batches on two streams, offset by one layer. The only ordering constraint is that B's QSA layer *l* follows A's QSA layer *l*. This overlaps the DRAM-bound MoE/QSA with the compute-bound DeltaNet. **Prerequisite: DeltaNet chunk smem must drop below ~63 KiB (finding 4), or the kernels cannot co-reside on an SM.** | prefill 1013 → **~620 ms** with today's kernels; **~450 ms** after findings 1+4 | 3–5 days + 1.84 GiB workspace | medium-high; one 30-minute experiment decides it |
| 4 | **DeltaNet chunk size C=64 → 32 is a one-constant change that is strictly better.** −18% work, −46% workspace traffic, smem 89.5 → 49.25 KiB so 2 CTAs/SM fit, *and* it is what unlocks finding 3. | prefill `deltanet` 262 → **~150 ms**; **−110 ms/chunk** | one constant + a drift-bound re-derivation | high on the arithmetic, medium on the occupancy win |
| 5 | **Decode MoE: an 8-row tile instead of BM=64.** At T=1 the padded `mma` work is 128.8 GFLOP/token = 6.4 ms at a realistic 20 TFLOP/s, which accounts for the *entire* 5.8 ms gap between 15.4 ms and the 9.6 ms DRAM floor. SGLang's low-latency plugin does exactly this. | decode `moe` 15.4 → **~11 ms**; **−4.4 ms/token** | 2–3 days | high |
| 6 | **Cold boot: `cudaMalloc`'s cost is per byte, not per allocation.** A single 32 GiB allocation that was never touched cost 8.9 s = 3.6 GiB/s, the same rate as 1338 small ones. **The slab-allocation experiment is settled by arithmetic and should not be re-run.** The 19 s allocator floor is a commit rate. | closes a standing open item; re-targets cold boot | — | high |
| 7 | **Cold boot: the 163 GB/s "zero-copy penalty" is a 4 KiB page-table artifact.** `getconf PAGESIZE` = 4096; THP is in `madvise` mode so `MADV_HUGEPAGE` needs no root. The CUDA guide states that on hardware-coherent Grace systems the GPU uses whatever PTE the CPU created. Test a THP-backed `cudaHostRegister`'d region. | if it reads at ≥200 GB/s: cold boot **27.4 s → ~7 s** with *no* decode penalty and no `cudaMalloc` at all | 20 lines in `tiers.rs`; 10 minutes | high on the mechanism, **the measurement is unrun** |
| 8 | **Indexer: exact top-k pruning with per-bucket upper bounds.** `relu(q·k)` summed over 4 heads admits a Cauchy–Schwarz bound per bucket of 64 pooled groups, so you score 4096 bucket bounds instead of 262 144 groups and expand only the survivors. Exact by construction. | 64k: indexer 83 → ~35 ms with mma alone, ~20 ms with pruning. **1M: 1071 s → ~200 s of the 1780 s prefill** | 3–5 days | medium; **the survival rate is unmeasured** |

---

## 1. The floors, re-derived

This is the part of the brief I think is worth most, so it goes first. Two of the
three floors are mis-stated in a way that changes what to do.

### 1.1 Prefill: the floor is not one number, and the 5400–5900 tok/s figure is a *target*, not a floor

Per 2048-token equivalent at chunk 4096 (so T=4096 per call, halve the per-call
numbers):

**DRAM bytes**

| item | GB | ms @ 239 GB/s |
|---|---|---|
| weights (70.67 GB per 4096-token call) | 35.3 | 148 |
| QSA KV, at today's 42% L2 hit rate (86 GB nominal) | 49.9 | 209 |
| activations (≈1.6 GB/layer at T=4096 × 40) | 32.0 | 134 |
| indexer pooled keys (128 query tiles × 4.2 MB × 10 layers) | 2.7 | 11 |
| indexer score workspace (4096 × 16384 × 4 B, w+r) | 0.27 | 1 |
| **total** | **120** | **503** |

**Compute**: 6.2 GFLOP/token × 2048 = **12.7 TFLOP** → 282 ms at the measured
45 TFLOP/s cuBLASLt rate, 102 ms at the 125 TFLOP/s derived peak.

So there are three floors, not one:

| structure | ms / 2048 tok | tok/s |
|---|---|---|
| **no cross-stage overlap, per-row KV gather** (today's structure) | 503 + 282 = **827** | **2476** |
| **+ stage overlap** (finding 3) | max(503, 282) = **503** | **3758** |
| **+ QSA KV reuse at R=16** (finding 1; QSA DRAM 49.9 → 5.1 GB) | max(320, 282) = **320** | **6400** |

Measured today: 1013 ms. So:

```
1013 / 827  = 1.22x   kernel efficiency inside the current structure
 827 / 503  = 1.64x   stage overlap
 503 / 320  = 1.57x   KV reuse
             ------
             3.15x    total, against the stated 2.7-3.0x
```

**What this changes.** The backlog's framing ("2.7–3.0× off the floor") makes it
look like one big kernel-efficiency problem. It is not. Only **1.22×** of it is
kernel efficiency; the other 2.6× is structural and is unavailable without two
specific changes. And the three are not independent in the order you would want:
overlap is capped by the DRAM total, and the QSA KV read is 42% of that total, so
**doing the QSA union first makes overlap worth more, not less.** Doing overlap
first would leave you at 503 ms with the union still worth 183 ms on top.

`docs/ADVICE.md` §1.2's 380 ms / 5400 tok/s floor implicitly assumes near-ideal KV
reuse ("QSA attention ≥20 ms, compute, if KV reuse is ideal"). That assumption is
right, and finding 1 is how you satisfy it — but it should be stated as a
precondition, because without it the same table gives 380 + 190 = 570 ms.

### 1.2 Decode: 28.9 ms is arithmetically right but is not achievable at 1790 launches

```
weights   6.581 GB  (dense 3.552 + lm_head 1.017 + 8/256 x 64.4 GB experts 2.012)
state     0.126 GB  (30 layers x 32 x 128 x 128 x 4 B, read+written)
QSA KV    0.042 GB  (10 x 2051 x 2 x 256 x 2 B x 2)
indexer   0.042 GB  (10 x 16384 x 128 x 2 B)
          -------
          6.791 GB / 239 GB/s = 28.4 ms
```

28.4 ms is the floor and it agrees with the 28.9 ms in the brief. But 239 GB/s is
the rate `lm_head` achieves, and `lm_head` is a *single* `[1,2048] × [2048,248320]`
GEMM with ~1940 CTAs. Nothing else in the step looks like that. At the 2–4 µs
per-kernel GPU boundary cost SGLang measured on MI355X ("HIP graphs remove the
CPU's launch work, but each small kernel still costs 2–4 µs on the GPU"), 1790
launches cost **3.6–7.2 ms** of idle boundary. So:

| | ms/token | tok/s |
|---|---|---|
| absolute floor (one kernel) | 28.4 | 35.2 |
| achievable without PDL | ~33 | 30 |
| achievable with PDL | ~30 | 33 |
| measured | 45.21 | 22.1 |

**The real gap is 1.35×, not 1.56×.** That is not a small correction: it says the
decode roadmap should target ~33 ms and that ~11 ms of the 16.8 ms gap is
addressable, of which ~4 ms is pure launch boundary.

### 1.3 Cold boot: the 6.7 s floor is unreachable on the current path, and the 19 s floor is a per-byte commit rate

The brief's floor is 6.7 s of disk (67.7 GiB at 10.78 GB/s). The measured 3.6 GiB/s
`cudaMalloc` commit rate makes the allocator floor 67.7/3.6 = **18.8 s**, and the
best boot ever measured (19.9 s) is already at it.

The important new fact is that **the commit cost is per byte, not per
allocation**:

```
1338 allocations totalling 70.19 GiB   -> cudaMalloc 19.47 s   = 3.60 GiB/s
one 32 GiB allocation, never touched    -> 8.9 s               = 3.60 GiB/s
```

`docs/BACKLOG.md` §0.3 lists slab allocation as "tried, reverted, verdict
inconclusive" because of a 2× run-to-run variance. The single-32-GiB number
settles it: no allocation-count reduction can help, because a *single* allocation
costs the same per byte. **Close that item out; do not re-run it.** The
remaining question is not "how many allocations" but "why is committing a byte of
unified memory 3.6 GiB/s", and finding 7 attacks that.

### 1.4 Smaller corrections

* **"MoE prefill is at its bandwidth floor" is false at chunk 4096.** 235 ms per
  2048-token equivalent against 32.2 GB of expert weights = 135 ms. **1.74× off.**
  (`docs/ADVICE.md` §3.2 already made this point from the 468 ms per-call figure; I
  confirm it against the brief's per-2048 numbers.)
* **`Stage::DeltaNet` at decode is 1.36× off, not 25×.** 12.1 ms against
  2.02 GB of projections (8.4 ms) + 0.126 GB of state (0.53 ms) = 8.9 ms. The
  recurrent kernel's own floor is 0.53 ms, so the "25× off" figure in
  `docs/BENCH.md` / `docs/BACKLOG.md` §5 is a mis-attribution twice over.
  (`docs/RESEARCH.md` §0.1 already said so; the arithmetic is unchanged by the
  newer 12.1 ms reading.)
* **Prefill `other` (29 ms) is at its floor**: QSA projections 0.572 GB = 2.4 ms of
  bytes + 1.17 TFLOP = 26 ms of compute at 45 TFLOP/s. Nothing to win.
* **`lm_head` is the only decode stage at the roofline** (1.017 GB / 4.25 ms =
  239 GB/s), and it is also the only stage that is a single machine-filling kernel.
  That is diagnostic, not coincidental — see §3.

---

## 2. Prefill

### 2.1 QSA attention: the logical tile should be R=16, not R=2

**The gap in the existing plan.** `docs/RESEARCH.md` §2.5 and `docs/BACKLOG.md`
both adopt vLLM PR #55430's tile-union at **R = 2** and estimate 80–120 ms. R=2 is
vLLM's choice *for a Triton kernel*: they write "R=4 spills at M=64 on this part,
BN=128 exceeds the 99 KiB smem", and they run the dot at M=32. R=2 is a
register/smem constraint of the Triton block, not a property of the problem.

**The decoupling that removes the constraint.** `BFLA` (arXiv:2605.12193, §3.3)
states it explicitly: *"Let M be the maximum number of query vectors in a logical
tile… Larger tiles amortize selection and metadata costs over more rows, but
require more query vectors to share a selection. Thus M controls a
quality–efficiency trade-off… **it need not equal the physical compute-tile
size**"* and *"Physical compute tiles may subdivide a logical query tile without
changing its selected blocks."*

That is the whole trick, and it is exactly what a hand-written CUDA kernel can do
and a Triton block cannot: **one CTA gathers the union of R rows' selected groups
into shared memory once; then W warps inside the CTA each own a disjoint subset of
the rows and read the same shared K/V tile.** R (which sets the traffic reduction)
is decoupled from M (which sets the `mma.m16n8k16` fragment size).

Note the difference from BFLA: BFLA *shares one selection* across the tile and
bounds the resulting error. We must keep the **union + per-row membership mask**
form, because the engine verifies against the oracle and a shared selection
changes the math. The union form is exact — every row still attends exactly its
own selection. The execution structure is the same.

**The arithmetic.** With `W ≈ 2051` selected positions per query per KV head,
`head_dim = 256`, and adjacent rows having Jaccard `J ≈ 0.9` (vLLM's measurement
on Qwen3.8-Flash-Next at 8k), the union of R rows grows as
`U(R) ≈ n·(1 + (R−1)·(1−J)/(1+J))`. Per 2048-token chunk, 2 KV heads, 10 layers,
nominal traffic is `2048 × 2 × 2051 × 1024 B × 10 = 86.0 GB`, and compute is
688 GFLOP × U(R)/n:

| R | U(R)/n | KV traffic | ms @239 | compute | ms @30 TF | stage ms |
|---|---|---|---|---|---|---|
| 1 (today) | 1.00 | 86.0 GB | 360 | 0.69 TF | 23 | **253 measured** |
| 2 (vLLM) | 1.05 | 45.3 GB | 190 | 0.72 TF | 24 | ~190 |
| 4 | 1.11 | 23.8 GB | 99 | 0.76 TF | 25 | ~100 |
| 8 | 1.37 | 14.7 GB | 62 | 0.94 TF | 31 | ~62 |
| **16** | **1.63** | **8.8 GB** | **37** | **1.12 TF** | **37** | **~37–45** |
| 32 | 2.00 | 5.4 GB | 23 | 1.38 TF | 46 | ~46 |

**R=16 is where the traffic and compute terms cross**, at ~37–45 ms against 253 ms
measured. That is a **5–6× win on the stage and 190–210 ms per chunk (19–21% of
prefill)** — roughly 2× what the R=2 plan gives, for the same rewrite.

**Robustness to the unmeasured number.** If Jaccard decays with row distance and
`U(16) = 3n` instead of 1.63n, the stage still lands at ~70 ms (traffic 16.6 GB →
69 ms, compute 2.06 TF → 69 ms). The conclusion "R ≥ 8 beats R = 2 by 2–3×" holds
across the whole plausible range of `U(R)`.

**Concrete kernel shape** (`k_qsa_attn_part` replacement):

```
logical tile     R = 16 consecutive query rows of one slot, one KV head
union            sorted union of the 16 rows' 512 selected group ids (+ the tail
                 group); expected |U| ~ 820 groups ~ 3280 positions
CTA              8 warps (256 threads).  Warp w owns rows {2w, 2w+1} x 8 query
                 heads = 16 query vectors -> exactly one mma.m16n8k16 A-fragment
QK               mma.m16n8k16, A = q[16][256] bf16 (ldmatrix from smem, hoisted
                 into registers once per tile), B = K[256][BN] via ldmatrix
                 K is gathered into smem with cp.async 16 B/lane (FlashInfer:
                 "LDGSTS with a 128 B width"; TMA is unusable for a non-affine
                 gather)
key tile         BN = 16 union positions, 2-stage cp.async -> 2 x 16 x 256 x 2 B
                 x 2 (K and V) = 32 KiB smem
membership       uint16_t member[|U|]: bit r set iff row r selected that group.
                 820 groups x 2 B = 1.6 KiB.  Per key tile, load BN/4 masks and
                 apply -inf to non-members before the online softmax.
softmax          base-2 with the 1.4427 scale folded host-side (already a measured
                 1.27x win in our vision kernel)
PV               mma.m16n8k16, A = P[16][BN] fp16 (P <= 1, wider mantissa than
                 bf16 -- vLLM does the same), B = V[BN][256] via ldmatrix.trans.
                 Split head_dim 256 into 2 x 128 so the accumulator is
                 16 x 128 fp32 / 32 lanes = 64 registers instead of 128.
accumulator      64 fp32 + 16 score + ~30 operand/address registers ~ 110 regs
                 -> 8 warps x 32 x 110 = 28 160 regs -> 2 CTAs/SM
split-K          keep the existing flash-decoding split for the decode path only;
                 at prefill the CTA already has 2048/16 x 2 x 10 = 2560 blocks
valid counts     keep the per-row valid-count bound from vLLM #54873 (a fresh
                 2048-token prompt averages ~1024 valid of 2051 -> 2x on short
                 prompts, ~1.5% at 64k)
```

**Union build, without a sort.** A device radix sort of 16 × 512 = 8192 int32 keys
per tile × 2560 tiles = 21 M keys per chunk would cost ~20 ms and eat a third of
the win. Use a bitmap instead:

```
per tile: uint32_t bm[max_groups/32] in smem   (2 KiB at 64k, 32 KiB at 1M)
  8192 atomicOr's to set the 16 rows' groups
  a block-wide exclusive scan of per-word popcounts (512 words at 64k)
  each thread emits its set bits -> union_ids[] (sorted, for free)
  a second pass over the 16 rows' 512 ids sets member[u] |= (1 << r)
```

Cost: O(8192) per tile, ~1 ms per chunk. `max_groups/32` words is 512 at 64k and
8192 at 1M; at 1M the 32 KiB bitmap still fits in the 100 KiB budget alongside the
32 KiB K/V tile.

**Decisive pre-measurement, no GPU, ~1 hour.** `forwardcheck` already captures
`qsa.{l}.topk_indices` (an int32 `[T][width]` dump). Histogram `U(R)` for
R ∈ {2, 4, 8, 16, 32, 64} over a golden prompt. That single curve decides R, decides
whether this is a 190 ms win or a 400 ms win, and costs nothing on the GPU. **Do
this before writing any kernel.** It is the highest information-per-minute action
in this whole report.

**What I could not verify.** The Jaccard 0.9 figure is vLLM's, on
Qwen3.8-Flash-Next at 8k, for *adjacent* rows. Ours is Qwen4-35B-A3B at 64k, and
the useful quantity is the union over 16 rows, not the pairwise overlap. Also,
`relu(q·k)` summed over 4 indexer heads gives a score distribution whose top-512
boundary could be much noisier than a softmax attention score, which would lower
the Jaccard. The bitmap measurement above settles it.

### 2.2 DeltaNet: chunk size C=64 → 32 is a one-constant win

`crates/tenyak-engine/src/forward.rs:1271` passes a literal `64` to
`kernels::gdn_chunk`. `ty_gdn_chunk` (`kernels/tenyak_gdn.cu:902`) already accepts
any `C` with `C % 4 == 0 && C <= 64`, and `k_gdn_prepass` / `k_gdn_chunk` are
written in terms of `C`. Nothing else changes.

`C` sets three things at once, and all three improve:

| | C=64 | C=32 | C=16 |
|---|---|---|---|
| shared memory (`tenyak_gdn.cu:926`) | 91 648 B = **89.50 KiB** | 50 432 B = **49.25 KiB** | 32 896 B = 32.12 KiB |
| CTAs per SM (100 KiB/SM) | 1 | **2** | 3 |
| MACs / token / head | 77 824 | **63 488** (−18%) | 56 320 (−28%) |
| workspace bytes / token / block | 552 | **296** (−46%) | 168 |
| workspace traffic / 2048eq | 8.7 GB | **4.7 GB** | 2.6 GB |

The work reduction is only 18% because the `Dk·DV_BLK` terms (P2, P4b, P5) are
independent of `C`; only the two prepass `C·Dk` terms and P3/P4c scale with it. The
occupancy change is the bigger lever: today the grid is `1 segment × 32 heads × 4
DV blocks = 128` blocks at 1 CTA/SM = **2.67 waves** with 8 warps of a possible 48
per SM and no latency hiding. At 2 CTAs/SM it is 1.33 waves with 16 warps/SM.

**Estimated: 262 → 140–180 ms, saving 80–120 ms per chunk.** The 18% work
reduction and the 46% traffic reduction are arithmetic; the occupancy term is an
estimate.

**The register caveat, checkable without a GPU.** 2 CTAs/SM at 256 threads needs
≤ 128 registers/thread (2 × 256 × 128 = 65 536 = the whole register file).
`nvcc -arch=sm_121 -Xptxas -v` on `tenyak_gdn.cu` prints the count. If
`k_gdn_chunk` uses more than 128 registers, C=32 still helps (work + traffic) but
the occupancy win does not arrive, and finding 3's prerequisite needs a different
fix.

**It also unlocks finding 3.** `k_moe_gemm_gate_up` needs
`2·64·72·2 + 2·64·72·2 + 64·4 = 37 120 B = 36.25 KiB` of shared memory. At C=64,
89.50 + 36.25 = 125.75 KiB > 100 KiB, so a DeltaNet CTA and a MoE CTA **cannot
co-reside on an SM** — a two-stream pipeline would just interleave. At C=32,
49.25 + 36.25 = **85.5 KiB ≤ 100 KiB**, so they can. This is the single reason the
overlap idea is worth anything on this GPU, and it is one constant.

**Numerics.** C changes the block-matrix partition, so the reduction order changes
and the two-run drift bound in `forwardcheck` must be re-derived, not refitted. The
chunked delta rule is an exact block identity for any C, so this is a
floating-point-ordering question only. **Sweep C ∈ {16, 32, 48, 64} and measure;
the sweep is the deliverable, not any one value.**

### 2.3 Two-stream intra-sequence overlap (ISO)

**Within a layer, no.** The dependency chain is strict:
`hc(attn) → GDN/QSA → hc_post → hc(mlp) → MoE → hc_post → next layer`. Every stage
reads what the previous one wrote. The only intra-layer independence is the shared
expert (which depends on `mixed`, not on the router) and the hyper-connection's
`inj` coefficients — together ~0.25 GB of the 2.30 GB of MoE weight traffic, i.e.
~12%. Not worth a stream.

**Across layers, yes — but only along the token dimension.** Layer *l+1*'s input is
layer *l*'s output, so there is no layer-level pipelining. But a *sequence* can be
split, and two sub-batches can be at different layers simultaneously.

This is **ISO, Intra-Sequence Overlap** (arXiv:2409.11155), which does exactly
this on a single node: *"We split the request into two chunks, facilitating
computational and communicational overlap between them. It is essential to
maintain the order of computation for chunks within the attention section of the
same layer, allowing the second half of the sequence to initiate attention
calculations once the first half has completed writing to the kv cache."* Measured:
**35% prefill reduction on 4090, 15% on A800.** Their overlap is TP communication
against compute; ours is DRAM against compute, which is the same shape.

**The design.**

```
outer chunk      8192 tokens = two sub-batches of 4096
streams          A and B.  A runs layers 0..39; B runs layers 0..39, one layer
                 behind A, with an event per layer so B's layer l waits only on
                 B's layer l-1 and (for QSA layers) A's layer l.
ordering rule    B's QSA layer l may start once A's QSA layer l has written the
                 KV cache.  With A one layer ahead of B this always holds.
                 B's DeltaNet layers need nothing from A (own state).
                 B's PLE needs only B's own ngram context (own slot bookkeeping).
```

**Why 2 × 4096 and not 2 × 2048.** A 2048-token sub-batch already touches all 256
experts, so splitting 4096 into 2 × 2048 **doubles** the MoE weight traffic
(32.2 → 64.4 GB per 2048-token equivalent, +135 ms of DRAM). At 2 × 4096 the
traffic is unchanged (each sub-batch is exactly today's chunk-4096 MoE), and the
workspace doubles to 1.84 GiB.

**What overlaps.** Classifying today's stage split:

| DRAM-bound | ms | compute-bound | ms |
|---|---|---|---|
| moe | 235 | deltanet (core) | ~200 of 262 |
| qsa attention | 253 | hyper-conn (GEMM part) | ~50 of 110 |
| indexer (keys+scores) | ~40 of 83 | projections | ~30 |
| hc-post (activation traffic) | 32 | | |
| activation traffic inside HC/DeltaNet | ~110 | | |
| **total** | **~670** | | **~280** |

Overlapped: `max(670, 280)` plus the part of the compute that cannot be separated
from its own traffic, ≈ 670 + 0.3 × 280 ≈ **750 ms**. That is not the 1.63× the
naive model suggests. With findings 1 and 2 applied first (QSA 253 → 45, DeltaNet
262 → 160), the same arithmetic gives DRAM-bound ≈ 460 ms and compute-bound ≈ 210 ms
→ **~520 ms**. And with the MoE tile fix (§2.7) the DRAM side drops again.

**Honest estimate: 1013 → ~750 ms with today's kernels (1.35×); ~450–520 ms after
findings 1, 2 and 2.7 (1.95–2.25×).** The overlap is worth ~250 ms on its own and
more once the DRAM side is trimmed, because it converts a *sum* into a *max*.

**The gating experiment (30 minutes).** Launch `ty_moe_experts` and `ty_gdn_chunk`
on two streams with independent inputs and time the pair. If wall < sum, co-residency
works and the estimate above stands. If wall ≈ sum, the SM scheduler is not
interleaving them and the idea is dead on this GPU. Do this **after** the C=32
change, because at C=64 the answer is guaranteed to be "≈ sum".

**Alternative if co-residency fails: CUDA Green Contexts.** `GC-MoE`
(arXiv:2611.04222) splits the device at the driver level into a small
communication partition and a large compute partition, each with its own kernel,
resource budget and synchronisation domain, and launches them as concurrent roots
of a CUDA graph. Measured 1.19× at 1 token/rank on B300. On GB10 with 48 SMs a
24/24 split would halve the DeltaNet throughput, so this only pays if the two
kernels' SM demands are genuinely complementary. **Probably worse than
co-residency here; keep it as the fallback.**

### 2.4 Indexer: tensor cores, then exact bucket pruning

**Today, at 64k.** 83 ms per 2048-token equivalent against a floor of ~29 ms
(11 ms pooled keys + 1.1 ms score workspace + 17 ms compute). The scoring inner
loop (`k_qsa_score_tiled`, `kernels/tenyak_qsa.cu:750-780`) is, per (query, group,
head) pair, 4 FMAs followed by a 5-step `__shfl_xor` reduction — with `HQ = 4`
heads that is **20 dependent shuffles for 16 useful FMAs**. It is the same disease
`k_qsa_attn` had, and the same cure applies: the scoring is four GEMMs of
`[32 queries, 128] × [128, 32 groups]`, which is `mma.m16n8k16`-shaped (M=32 as two
16-tiles, N=32 as four 8-tiles, K=128 as eight 16-steps). **Estimated 83 → ~35 ms,
saving ~48 ms (4.7% of prefill).**

**At 1M it is 60% of prefill** (1071 s of 1780 s) and 6.9× off a ~154 s floor.
That makes it the largest single lever for the stated 1M goal, and it is why a
technique that only pays at long context is still worth building.

**Exact top-k pruning with per-bucket upper bounds (new).** The score is
`s(q,k) = Σ_h relu(q_h · k_h) / √128` over 4 indexer heads. Partition the pooled
groups into buckets of 64 *consecutive* groups. For bucket `B` store the centroid
`c_h` and the radius `ρ_h = max_{k∈B} ||k_h − c_h||` per head. Then for any query:

```
relu(q_h · k_h) = relu(q_h · c_h + q_h · (k_h − c_h))
              <= relu(q_h · c_h + ||q_h|| · ρ_h)          (Cauchy–Schwarz)
bound(q, B) = Σ_h relu(q_h · c_h + ||q_h|| · ρ_h) / √128
```

`bound(q, B)` is a **true upper bound** on every group's score in `B`, so you may
discard `B` whenever `bound(q,B) < (current 512th-best score)`. Exactness holds by
construction; no approximation, no change to the selected set.

```
at 1M:  262 144 groups -> 4096 buckets
        bounds:     4096 x 4 x 128 x 2 = 4.2 MFLOP
        expansion:  if 10% survive: 410 x 64 x 4 x 128 x 2 = 26.9 MFLOP
        total 31 MFLOP  vs  268 MFLOP for the full scan   = 8.6x less scoring
at 64k: 16 384 groups -> 256 buckets
        bounds      0.26 MFLOP
        expansion   if 30% survive: 4915 x 1024 = 5.0 MFLOP
        total 5.3 MFLOP  vs  16.8 MFLOP                     = 3.2x less
```

Metadata: 4096 buckets × (4 × 128 fp32 centroid + 4 fp32 radii) = 8.5 MB per layer
at 1M, 0.53 MB at 64k. Rebuilt incrementally as groups are appended (a bucket closes
every 64 tokens).

**The unverified number is the survival rate.** The bound is loose by
`||q_h||·ρ_h`, and `relu` is zero for negative `q_h·c_h`, so a bucket whose
centroid is orthogonal to the query gets a bound of `Σ_h ||q_h||ρ_h/√128`, which
may exceed many real scores. Consecutive pooled groups are 4 temporally adjacent
tokens averaged, then layernormed, then RoPE'd — so within-bucket variance should
be low, but I have not measured it. **Measure the survival rate on a golden score
dump before building it.** If it exceeds ~50% the win at 64k drops below 2× and is
not worth it there; at 1M it is worth it even at 50%.

**Also: bound the score workspace.** `ty_qsa_indexer_workspace_bytes = T ·
max_groups · 4 B` (`kernels/tenyak_qsa.cu:1120`) is **2.15 GB at 1M**. Writing and
reading it is 4.3 GB = 18 ms per chunk, and it is 2.15 GB of pool that could be KV
cache. `k_qsa_score_tiled` already tiles over queries internally, so bounding it is
a host-side loop over 2048-row blocks, not a kernel change (268 MB at 1M).
`docs/RESEARCH.md` §3.3 said this; it is still not done and it blocks T=8192.

### 2.5 Should the chunk be chosen per stage?

Yes, and it partly already is. Three different "chunk sizes" exist and they are
unrelated:

| level | current | should be |
|---|---|---|
| outer prefill chunk | 4096 | **8192 = 2 × 4096 on two streams** (§2.3) |
| GDN chunk `C` | 64 | **32**, sweep {16,32,48,64} (§2.2) |
| indexer query tile | 32 | 32 (fine); raise to 64 if the score-workspace bound is added |
| QSA logical selection tile `R` | 1 | **16** (§2.1) |
| QSA physical mma tile `M` | 8 (padded to 16) | 16, exact (§2.1) |

The outer chunk is the only one that is currently tuned, and `docs/BENCH.md`'s
sweep (512 → 8192) measured the *single-stream* structure, so its conclusion
("4096 is the optimum") is a statement about the current kernels, not about the
chunk size. At 8192 single-stream the MoE became compute-bound because BM=64
re-reads each expert's weights ~4.5× per call (`docs/ADVICE.md` §3.2). Two streams
of 4096 does not have that problem.

### 2.6 The n-gram gather is already overlapped; the remaining cost is at long context

`ple()` runs at layer 1, so layer 0's GDN work is already queued on the GPU when
`gather_ngram_rows` blocks the host. The 7 ms/chunk in the profile is measured
under `TENYAK_GPUPROF=1`, which synchronises at every stage boundary and therefore
*un-hides* it. With the two-stream pipeline, sub-batch B's gather overlaps with all
of sub-batch A. **So this is already handled at 64k; do not spend a day on it.**

At long context it is a different story: at 3 × 512k, `ngram upload` is 15.6 ms of
a 92.7 ms step (16.8%), because 10 GiB of page cache against a 38 GiB table makes
every gather a cold 4 KiB read. `docs/ADVICE.md` §3.6's `io_uring` + `O_DIRECT` +
registered-buffers proposal is the right fix and I have nothing to add to it.

### 2.7 MoE prefill: confirm the tile diagnosis

235 ms per 2048-token equivalent against 135 ms of weight traffic. The loss is that
`k_moe_gemm_gate_up/down` (`TY_BM 64, TY_BN 32, TY_BK 64`, 128 threads, 2-stage
register pipeline, no `cp.async`) streams each expert's weights once **per M-tile**.
At chunk 4096 the mean pairs-per-expert is 128, so ~2.5 weight passes per expert
against ~1.0 at BM=256. `docs/ADVICE.md` §3.2 has this; the numbers agree.

**Estimated 235 → ~150 ms with BM=128 or 256, BN=64, 16-byte `cp.async`, 2–3 stages
and swizzled smem.** The `gate_up` path can be verified **bit-exact** against the
current kernel, because raising BM does not change any output element's fp32
accumulation order — that makes it the lowest-risk verification available in the
project. `down` uses `atomicAdd` and is already order-nondeterministic.

### 2.8 Prefill composition

| step | stage | before | after | running total |
|---|---|---|---|---|
| — | measured | | | **1013** |
| 1 | QSA union R=16 (§2.1) | 253 | 45 | 805 |
| 2 | GDN C=32 (§2.2) | 262 | 160 | 703 |
| 3 | MoE BM↑ + cp.async (§2.7) | 235 | 150 | 618 |
| 4 | indexer mma + bucket prune (§2.4) | 83 | 30 | 565 |
| 5 | HC two kernels per mix (`RESEARCH.md` §4.2) | 110 | 45 | 500 |
| 6 | hc-post fused into the MoE/attention epilogue | 32 | 13 | 481 |
| 7 | other + n-gram + lm_head | 38 | 28 | **471** |
| | **no overlap** | | | **471 ms = 4350 tok/s** |
| 8 | two-stream overlap (§2.3) | | | **~400–450 ms = 4550–5100 tok/s** |
| | stated floor (§1.1, with union + overlap) | | | 320 ms = 6400 tok/s |

**2.2–2.6× on prefill, i.e. 1985 → 4400–5100 tok/s.** The three structural gaps in
§1.1 (1.22× efficiency, 1.64× overlap, 1.57× reuse) are each addressed by exactly
one of steps 1, 8 and the kernel work in 2–7.

---

## 3. Decode

### 3.1 The launch count is 1790, and that is the systematic gap

`docs/RESEARCH.md` §4.2 could not reconcile the brief's "roughly 500" with its own
~1560 upper bound from the source, and flagged it as unverified. **It is 1790.**
Counted from the call sites, no GPU:

| site | launches each | × | total |
|---|---|---|---|
| `hyper_connection` (`hc.rs`: rmsnorm, gemm down, silu_scale, gemm up, hc_mix_reduce_sigmoid, gemm inject, scale, sigmoid_scale) | 8 | 80 | **640** |
| `hc_post` | 1 | 80 | 80 |
| `gdn_block` (4 in_proj gemms, conv1d, split_cols3, scan_slots, recurrent, norm_gated, out_proj) | 10 | 30 | 300 |
| `qsa_block` (3 proj gemms, split_halves, 2 norm_heads, rope, index_qk gemm, 5 indexer, 3 attention, sigmoid, mul, o_proj) | 19 | 10 | 190 |
| `moe_block` (router gemm, route, sort, gate_up, down, cast, 4 shared gemms, silu_mul, sigmoid, mul_row_scalar, add) | 14 | 40 | 560 |
| embed, repeat, PLE, final mixer, row gather, lm_head | | | 20 |
| | | | **1790** |

**640 of them — 36% — are the hyper-connection**, for 6.0 ms of measured time and a
2.8 ms weight floor. SGLang's AMD monokernel write-up names the two costs
precisely: *"Launch overhead: HIP graphs remove the CPU's launch work, but each
small kernel still costs 2–4 µs on the GPU"* and *"Idle boundaries: Each kernel must
finish before the next starts, so compute units idle while one kernel drains and
the next ramps up, and weight loading pauses."* At 1790 × 2–4 µs that is **3.6–7.2 ms
of idle per step, 8–16% of 45.21 ms.**

**The grid-under-fill diagnosis, and why `lm_head` is the exception.** At T=1 every
GEMM is a GEMV, and the CTA count is `N / tile_N`:

| GEMM | N | CTAs at a 128-wide tile | weight MB |
|---|---|---|---|
| `lm_head` | 248 320 | ~1940 | 1017 |
| GDN `in_proj_qkv` | 8192 | 64 | 16.8 |
| GDN `in_proj_z` | 4096 | 32 | 16.8 |
| GDN `out_proj` | 2048 | 16 | 16.8 |
| GDN `in_proj_b` / `in_proj_a` | 32 | **1** | 0.13 |
| QSA `k_proj` / `v_proj` | 512 | **4** | 2.1 |
| QSA `index_qk_proj` | 640 | **5** | 2.6 |
| HC `down` | 256 | **2** | 4.2 |
| HC `inject` | 4 | **1** | 0.03 |
| MoE `router` | 256 | **2** | 1.05 |
| MoE shared gate/up | 512 | **4** | 2.1 |
| MoE shared expert gate | 1 | **1** | 0.004 |

About **1.87 GB of the 6.58 GB per token** runs in GEMMs whose grid is 1–32 CTAs on
a 48-SM GPU. `lm_head` is the only stage at 239 GB/s and the only one with a
machine-filling grid. That is the systematic gap, and it is a *shape* problem, not
an occupancy-tuning problem.

### 3.2 MoE decode: an 8-row tile, or a GEMV

At T=1, `k_moe_gemm_gate_up`/`down` run with `BM=64` and `cnt=1`: **63 of 64 rows are
padding.** The padded `mma` work is

```
2 x (64 x 2048 x 1024 + 64 x 512 x 2048) = 402.6 MFLOP per expert
x 8 experts x 40 layers                 = 128.8 GFLOP per token
at a realistic 20 TFLOP/s for a 2-stage register-pipelined 64x32 tile = 6.44 ms
```

The DRAM floor is 2.30 GB / 239 GB/s = 9.6 ms and the stage measures 15.4 ms. **The
5.8 ms gap is almost exactly the 6.44 ms of padded math.** This is not a coalescing
problem — each expert's weights are contiguous (4.19 MB of `gate_up` at
`e · 1024 · 2048 · 2 B`, 2.10 MB of `down`) — it is arithmetic the model does not
need.

SGLang's low-latency plugin does exactly the fix: *"With at most eight rows, each
expert's selected tokens fit in one eight-row tile. The plugin uses a bitmap and
population counts to place these tiles without scanning or sorting while preserving
SGLang's top-k selections… and skips an all-zero tile in the padded weights."*

Two options:

* **BM=8 with `mma.m16n8k16`** (M still pads to 16, so 16× instead of 64×):
  16.1 GFLOP/token = 0.81 ms at 20 TFLOP/s → stage ≈ **11.2 ms**. Smallest change;
  reuses the existing kernel with a template parameter.
* **A dedicated T ≤ 8 GEMV** with no `mma` at all: FMA with warp reductions, grid
  `(N/64, K/512)`, 16-byte loads, the shared expert folded in as a 9th expert, one
  kernel each for `gate_up` and `down`. 512 CTAs per layer for `gate_up`, each
  reading 64 KB. → stage ≈ **9.6–10.5 ms**. More work, better result, and it also
  cheapens the MTP verify row.

**Estimated saving 4.2–5.8 ms/token — the largest single decode item.**

### 3.3 Programmatic Dependent Launch

The cheapest way to attack the 3.6–7.2 ms of idle boundary. PDL
(`cudaLaunchAttributeProgrammaticStreamSerialization` +
`cudaGridDependencySynchronize()` / PTX `griddepcontrol.wait`) lets kernel *N+1*
start while *N* is still draining, do its preamble (set up descriptors, **prefetch
its weights**), then wait for *N*'s output. It is documented for compute capability
≥ 9.0, so sm_121 (12.1) qualifies; `docs/ADVICE.md` §3.3 flags it as unverified on
this part, which is a 20-line probe, not a research question.

SGLang already uses PDL as the *baseline* and their plugin improves on it by
*"mov[ing] dependency releases earlier so more of this preparation overlaps with
ongoing computation."* We use no PDL at all, so the whole ramp/drain is available.

**Estimated 2–5 ms/token.** Caveat: cuBLASLt kernels cannot carry the launch
attribute, so the ~30 cuBLASLt GEMMs per layer stay serialised. That is an argument
for §3.4, not against PDL.

### 3.4 Merge same-input GEMVs by concatenating weights at load

Four groups of GEMMs at decode read the *same* input vector and can be one GEMM
with a concatenated weight matrix:

| group | inputs | merged shape | CTAs | launches |
|---|---|---|---|---|
| GDN | `in_proj_qkv` [8192] + `in_proj_z` [4096] + `in_proj_b` [32] + `in_proj_a` [32], all × `mixed` | `[12352, 2048]` = 50.6 MB | 96 | 4 → 1 |
| QSA | `q_proj` [8192] + `k_proj` [512] + `v_proj` [512] + `index_qk_proj` [640], all × `mixed` | `[9856, 2048]` = 40.4 MB | 77 | 4 → 1 |
| MoE | `router` [256] + shared gate [512] + shared up [512] + shared gate scalar [1], all × `mixed` | `[1281, 2048]` = 5.2 MB | 10 | 4 → 1 |
| HC | `down` [256, 8192] + `inject` [4, 8192], both × `normed` | `[260, 8192]` | 3 | 2 → 1 |

That removes ~360 launches per step and turns six 1–5-CTA GEMMs into three
machine-filling ones. Every output element's K-reduction is over the same 2048 or
8192 elements, so a fused kernel with a plain sequential reduction is the natural
implementation — but it will not match cuBLASLt's blocking bit-for-bit, so the
two-run drift bound must be re-derived.

**Estimated 2–4 ms/token.** It also composes with §3.3: once these are custom
kernels they can carry the PDL attribute.

### 3.5 Hyper-connection: 8 launches per mix → 2

`docs/RESEARCH.md` §4.2 designed this (kernel A: rmsnorm + split-K `down` + silu +
`inject` as an epilogue; kernel B: `up` + sigmoid + mix-reduce). 640 → 160
launches, and 6.0 ms → ~3.2 ms against a 2.8 ms floor. **Estimated 2.8 ms/token.**
`docs/RESEARCH.md` said 3.35 ms; we agree within noise.

### 3.6 A persistent megakernel is the destination, not the first step

SGLang's low-latency mode ships both an NVIDIA megakernel and an AMD monokernel
plugin. Measured: **1.38× per-user decode at one session on 4×GB300** (671.2 →
928.4 tok/s), *"up to 44% faster single-user decode on GB300 and 75% on MI350X."*
Their AMD structure is directly transferable in shape:

> "Two persistent launches per layer. K1 handles the mHC update, query and KV
> projections and KV-cache writes. K2 handles attention, output projections, the
> remaining mHC update, MoE and both all-reduces… Weights that do not depend on
> routing load before their inputs arrive: K1's projection weights before the norm
> finishes, and in K2 the mHC mix weights and the shared expert's weights before
> the data they multiply. Routed-expert weights load once the router has chosen
> the experts."

That last sentence is the answer to the brief's question about overlapping the
DeltaNet layers' small kernels with the MoE weight reads: **in a fused kernel you
issue the next stage's weight loads before the current stage's inputs have
arrived**, so the DRAM pipeline never drains. The shared expert (0.252 GB/step) and
the HC mix weights (0.676 GB/step) — 0.93 GB of the 6.58 GB — are exactly the
weights that do not depend on routing and can be prefetched that way.

For our layer the split would be:

```
GDN layers (30):  one persistent kernel per layer
                  hc(attn) -> in_proj (fused 4-way GEMV) -> conv1d -> split ->
                  recurrent -> norm_gated -> out_proj -> hc_post
QSA layers (10):  K1  hc(attn) -> q/k/v/index_qk proj -> rope -> KV write
                  Ki  indexer pool + score + select        (needs a grid barrier)
                  K2  attention -> gate -> o_proj -> hc_post -> hc(mlp) -> MoE
```

**Estimated 45.2 → ~33 ms (30 tok/s).** But §3.2–3.5 already sum to ~11 ms, which
reaches the same place. **The megakernel is a 3–6 week project that mostly
subsumes four 2–5 day projects; do the four first, measure, and only then decide
whether the residual is worth a megakernel.**

### 3.7 Decode composition

| step | item | ms saved | running total |
|---|---|---|---|
| — | measured | | **45.21** |
| 1 | MoE 8-row tile or GEMV (§3.2) | 4.2–5.8 | 40.4 |
| 2 | PDL on every launch (§3.3) | 2–5 | 37.4 |
| 3 | HC two kernels per mix (§3.5) | 2.8 | 34.6 |
| 4 | same-input GEMV merge (§3.4) | 2–4 | 32.1 |
| 5 | indexer: bound the score workspace, mma scoring | ~1.0 | **31.1** |
| | | | **31–33 ms = 30–32 tok/s** |
| | stated absolute floor (§1.2) | | 28.4 ms = 35 tok/s |

**1.37–1.46× on decode, reaching the achievable floor.** The 28.4 ms absolute floor
needs PDL *and* a single-kernel step; 31–33 ms is the honest target.

---

## 4. Cold boot

### 4.1 `cudaMalloc`'s cost is per byte — the slab experiment is settled

See §1.3. One 32 GiB never-touched allocation costs the same 3.6 GiB/s as 1338 small
ones. No allocation-count reduction can help. **`docs/BACKLOG.md` §0.3's
"inconclusive" slab verdict can be closed with arithmetic.** The one surviving
signal from that experiment (aggregate `cudaMalloc` went *up* 203 s → 269 s with
256 MiB slabs) is consistent with per-byte cost plus worse concurrency, not with a
per-allocation cost.

### 4.2 The 163 GB/s "zero-copy penalty" is a 4 KiB page-table artifact

`crates/tenyak-cuda/src/bin/tiers.rs` measures mapped-host GPU reads at 162.8 GB/s
against 221.9 GB/s for device memory, and `docs/DESIGN.md` §3.0 concludes "mapped
host is the fast-start fallback", i.e. 26% slower forever.

But on this box `getconf PAGESIZE` = **4096**, and the CUDA Programming Guide
§4.1.1.2.1.2 says, for hardware-coherent systems (which GB10 is — `cudaHostRegister`
returns the *same* pointer, per `docs/DESIGN.md` §3.0):

> "In order to access system-allocated memory from the GPU, the GPU uses whichever
> page table entry was created by the CPU for the requested memory. **If that page
> table entry uses the default CPU page size of 4KiB or 64KiB, accesses to large
> virtual memory areas will cause significant TLB misses, thus significant
> slowdowns.**"

And its allocator table gives `cudaMalloc` → *"GPU page size: 2MB"* while
`cudaHostRegister` → *"Mapped by CPU: system page size"*. **So the 26% penalty is
very likely the 4 KiB CPU PTE, not the host access path.** THP is in `madvise` mode
(`/sys/kernel/mm/transparent_hugepage/enabled` = `always [madvise] never`, `defrag`
= `madvise`), so `madvise(MADV_HUGEPAGE)` works **without root**.

**The experiment (20 lines in `tiers.rs`, 10 minutes, no engine change):**

```rust
// 8 GiB anonymous THP region, registered and read by the GPU
let p = mmap(null, 8<<30, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
madvise(p, 8<<30, MADV_HUGEPAGE);
memset(p, ..);                       // fault it in; check AnonHugePages in /proc/meminfo
cudaHostRegister(p, 8<<30, cudaHostRegisterMapped);
// time a 8 GiB streaming read kernel; compare against the 4 KiB case (162.8 GB/s)
```

Measure three things: (a) GPU read bandwidth, (b) `cudaHostRegister` time per GiB,
(c) whether `AnonHugePages` stays high after registration (i.e. whether pinning
splits the huge pages).

**If (a) ≥ 200 GB/s and (b) is fast:** cold boot becomes purely disk-bound —
67.7 GiB at 10.78 GB/s = **6.3 s** — with no `cudaMalloc`, no device copy, and no
decode penalty. **27.4 s → ~7 s.** That also beats the 19 s allocator floor that
§1.3 shows is otherwise unreachable.

**If registration splits THP or is slow:** fall back to a THP region filled by
`O_DIRECT` reads on 12 threads, then `cudaMemcpy` into device memory. That keeps
the current design but removes the page-cache pressure entirely (nothing to
reclaim, so `cudaMalloc`'s 3.6 GiB/s is measured against free pages rather than
against a cache it has to evict), and is a ~30-line change to
`ModelStore::spawn_warmer_with_prefetch`.

**Unverified:** whether `cudaHostRegister` preserves THP. Historically it pins with
`pin_user_pages`, which can split huge pages if it needs to write. This is exactly
what (c) measures.

### 4.3 Separate the allocator from the readers (works on the current path)

Today each of the 12 promoter threads does `device_ptr(id)` = `cudaMalloc` then a
synchronous `cudaMemcpy` from a file-backed mmap (`store.rs:392`,
`spawn_warmer_with_prefetch` at `store.rs:595`). So the serialised allocator and
the disk reads are interleaved *inside* each thread: while a thread waits on the
allocator lock it is not reading, and while it reads it holds an allocation it has
already paid for.

Split them:

```
thread A (1-2 threads):  for id in warm_order { buf = cudaMalloc(n); publish(id, buf) }
threads B (12 threads):  for (id, buf) in queue { prefault(id); cudaMemcpy(buf, src, n) }
```

With the allocator never blocked on I/O and the readers never blocked on the
allocator, wall time → `max(18.8 s allocate, 6.3 s read)` ≈ **19 s**, i.e. the
stated allocator floor. **27.4 s → ~19–20 s for a ~50-line change**, no numerics
risk.

### 4.4 Variance

`tools/coldboot` evicts inside the lease, so the page cache is controlled, but
`/proc/meminfo` on this box right now reads `MemFree 76 GB, Cached 47 GB,
AnonHugePages 4 MB` with other agents running. Log `MemFree`, `Cached`,
`AnonHugePages` and `PageTables` at boot start so the 19.9 / 27.8 / 36.7 / 41.2 s
spread can be correlated with them. Five lines; do it before the next cold-boot
change.

---

## 5. Floors I believe are wrong, with the arithmetic

1. **"Prefill floor ~5400–5900 tok/s" is a target, not a floor.** Against today's
   structure — no cross-stage overlap, per-row KV gather — the floor is
   503 ms DRAM + 282 ms compute = **827 ms = 2476 tok/s**, and we are 1.22× off it.
   The stated 2.7–3.0× decomposes as 1.22× (kernel efficiency) × 1.64× (stage
   overlap) × 1.57× (KV reuse) = 3.15×. **This changes the ordering of the
   roadmap**: the QSA union must come first, because QSA is 42% of the DRAM total
   that overlap is capped by.
2. **"Decode floor 28.9 ms" is arithmetically right (6.791 GB / 239 GB/s = 28.4 ms)
   but is not achievable at 1790 launches.** At 2–4 µs of boundary cost each, the
   achievable floor without PDL is ~33 ms. **The real gap is 1.35×, not 1.56×.**
3. **"MoE prefill is at its bandwidth floor" is false at chunk 4096**: 235 ms
   against 135 ms of weight traffic, 1.74× off.
4. **"Decode DeltaNet is 25× off its floor" is wrong twice**: the stage is 12.1 ms
   against 8.9 ms (2.02 GB of projections + 0.126 GB of state), and the recurrent
   kernel's own floor is 0.53 ms, so it cannot be more than ~2.5× off.
5. **"Cold-boot floor 6.7 s" is unreachable through `cudaMalloc`** and the 19 s
   allocator floor is a per-byte commit rate (§1.3), so the only route under 19 s
   is to stop calling `cudaMalloc` (§4.2).
6. **`lm_head` at 239 GB/s is the only decode stage at the roofline, and the only
   one that is a single machine-filling kernel.** That is a diagnosis of the other
   stages, not a curiosity.

---

## 6. What I could not verify

1. **The union-size curve `U(R)` for our indexer** (§2.1). This is the single number
   that decides R and the size of the largest prefill win. Measurable with no GPU
   from the existing `qsa.{l}.topk_indices` captures in about an hour. **Everything
   in §2.1 is conditional on it, and it is the cheapest thing in this report.**
2. **Whether two concurrent kernels actually co-reside on a GB10 SM** (§2.3). The
   shared-memory arithmetic says they can at GDN C=32 (49.25 + 36.25 = 85.5 KiB),
   but the block scheduler's behaviour is not something I can derive. One 30-minute
   two-stream timing run decides a ~250 ms question.
3. **`k_gdn_chunk`'s register count** (§2.2). If it exceeds 128 registers/thread,
   C=32 gives the work and traffic wins but not the occupancy win, and §2.3's
   prerequisite fails. `nvcc -arch=sm_121 -Xptxas -v` settles it with no GPU.
4. **The bucket survival rate for indexer pruning** (§2.4). Needs a golden score
   dump. If it exceeds ~50%, the win at 64k drops below 2× (still worth it at 1M).
5. **THP + `cudaHostRegister`** (§4.2). Bandwidth, registration time, and whether
   pinning splits the huge pages. Twenty lines in `tiers.rs`.
6. **The 2–4 µs per-kernel GPU boundary cost on GB10** (§3.1). It is SGLang's
   measurement on MI355X. The 1790 launch count is exact from the source; the cost
   per launch is borrowed. An `nsys` trace of one decode step gives both the count
   and the gaps in one shot, and would also settle whether the 2.0 ms `ngram upload`
   is a full launch queue (`docs/RESEARCH.md` §4.1) or a staging-buffer
   contention bug.
7. **PDL support and gain on sm_121** (§3.3). Documented for cc ≥ 9.0 and sm_121 is
   12.1, so it should work; the gain is unmeasured.
8. **Whether 20 TFLOP/s is the right rate for the padded MoE decode `mma`** (§3.2).
   The 6.44 ms it implies matches the observed 5.8 ms gap almost exactly, which is
   good evidence, but it is a fit, not a measurement.
9. **Every per-stage prefill number at chunk 4096** is taken from the task brief.
   The chunk-4096 profile is not in `docs/BENCH.md` (which has chunk 2048), so the
   stage shares at 4096 are unverified against a logged run.
10. **The 6.2 GFLOP/token prefill compute total** is `docs/ADVICE.md` §1.2's
    figure, which I re-derived for the dominant terms (GDN projections 2.01,
    routed experts 2.01, HC 0.68, QSA projections 0.57) but did not re-derive
    end to end.

---

## 7. Sources

| # | what | where |
|---|---|---|
| 1 | **ISO: Intra-Sequence Overlap** — split a sequence into two chunks, overlap them, attention order is the only constraint; 35% prefill reduction on 4090, 15% on A800 | arXiv:2409.11155 |
| 2 | **BFLA query-tile sharing** — a logical selection tile *need not equal* the physical compute tile; physical tiles may subdivide a logical tile | arXiv:2605.12193 §3.3–3.4 |
| 3 | **TileWeave** — cross-query reuse, excess work `ΔW = Σ(4−c(b))`, larger query tiles 1.76× faster at fixed selected work | arXiv:2611.00408 |
| 4 | **SGLang Low-Latency Mode** — NVIDIA megakernel / AMD monokernel plugins; 1.38× per-user decode at 1 session on 4×GB300; "up to 44% faster single-user decode on GB300"; 2–4 µs per small kernel on the GPU; 8-row expert tiles at ≤8 rows; PDL with earlier dependency release; side stream for independent lookups | <https://www.lmsys.org/blog/2026-10-18-sglang-low-latency-mode/> |
| 5 | **SGLang v0.5.23 release notes** — megakernel/monokernel plugins, 44% GB300 / 75% MI350X | <https://github.com/sgl-project/sglang/releases/tag/v0.5.23> |
| 6 | **CUDA Programming Guide §4.1.1.2.1.2 and the allocator table** — on hardware-coherent Grace systems the GPU uses the CPU's PTE; 4 KiB PTEs cause "significant TLB misses, thus significant slowdowns"; `cudaMalloc` = 2 MB GPU pages, `cudaHostRegister` = system page size on the CPU side | <https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html> |
| 7 | **GB10 / GB200 unified-memory placement microbenchmarks** — GB10 shares one LPDDR5X pool so it "does not expose the same CPU-memory versus GPU-HBM placement distinction" | arXiv:2610.20354 |
| 8 | **Early Lessons from Characterizing Unified Memory** — DGX Spark GB10, 20-core Arm, integrated Blackwell, shared LPDDR5X, CUDA 13.0 | SC26 poster, `sc26.supercomputing.org/proceedings/posters/poster_files/rpost172s2-file3.pdf` |
| 9 | **GC-MoE** — CUDA Green Contexts to split the device into a communication and a compute partition, concurrent CUDA-graph roots; 1.19× at 1 token/rank on B300 | arXiv:2611.04222 |
| 10 | **Weave** — warp-granularity spatial/temporal scheduling inside an MoE megakernel; 1.30× geomean over MegaMoE | arXiv:2611.27765 |
| 11 | **Native Sparse Attention** — the kernel loads all query heads of a GQA group (which share a sparse block set) into SRAM; *does not* share across query positions | arXiv:2502.11089 §3.4, ACL 2025 |
| 12 | vLLM QSA tile-union PR #55430 — R=2, BN=32, 4 warps, Jaccard ≈ 0.9, 1.42–1.50× on sm_121 | <https://github.com/vllm-project/vllm/pull/55430> |
| 13 | THP for host buffers destined for device transfer | `NVIDIA/cudf-spark-jni#1366` |

Local files read for this report: `crates/tenyak-engine/src/{forward.rs,hc.rs}`,
`crates/tenyak-model/src/{store.rs,config.rs}`,
`kernels/{tenyak_gdn.cu,tenyak_moe.cu,tenyak_qsa.cu}`,
`crates/tenyak-cuda/src/bin/{tiers.rs,zerocopy.rs}`, `docs/DESIGN.md`,
`/proc/meminfo`, `/sys/kernel/mm/transparent_hugepage/*`, `getconf PAGESIZE`.
