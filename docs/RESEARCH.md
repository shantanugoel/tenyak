# Research: what the best engines do that tenyak-engine does not

Research-only report. **No GPU work was done and no engine code was changed.** Every
number below is either (a) measured by someone and cited, (b) measured by this repo
and quoted from `docs/BENCH.md`, or (c) derived arithmetically from the checkpoint's
shapes and this box's measured bandwidths. Derivations show their working so they can
be checked.

Baseline this report is written against (from the task, warm, 1 stream, 65,536 ctx):

```
PREFILL 1149 ms / 2048-token chunk      DECODE 44.86 ms/token (floor 30.2 ms)
  deltanet      314.8                     moe          15.4
  moe           280.7                     deltanet     10.5
  qsa attention 253.6                     hyper-conn    6.85
  hyper-conn    146.1                     lm_head       4.25
  qsa indexer    84.5                     other         3.3
  hc-post        31.4                     indexer       2.0
  other          28.3                     attention     0.73
  lm_head         4.6
```

Two things to know before reading. First, **the stage names do not mean what
`docs/BENCH.md` says they mean**; §0 fixes that, and it changes the answer to two of
the five questions. Second, several of the "obvious" wins in `docs/BACKLOG.md` do not
survive arithmetic on our actual shapes. Those negative results are §1.5, §2.4, §3.1
and §4.1, and they are the most valuable part of this document.

---

## 0. Stage attribution: two of the five questions are mis-posed

### 0.1 `Stage::DeltaNet` contains the projection GEMMs, not just the recurrence

`crates/tenyak-engine/src/forward.rs`:

```
line 888   gmark(Stage::HyperConn)        // ends the hyper-connection mix
line 900   gmark(Stage::Other)
line 901   self.gdn_block(...)            // <-- everything below is "DeltaNet"
line 902   gmark(Stage::DeltaNet)
```

and `gdn_block` (line 1153 onward) does, in order: `in_proj_qkv` GEMM,
`in_proj_z` GEMM, `in_proj_b` GEMM, `in_proj_a` GEMM, `causal_conv1d_slots`,
`split_cols3`, `gdn_recurrent`/`gdn_chunk`, `gdn_norm_gated`, `out_proj` GEMM.
`Stage::QsaAttention` is different: the QSA projections sit in `Stage::Other` because
`qsa_block` marks the indexer and attention internally (lines 1408, 1435).

Weight bytes inside the DeltaNet stage, per layer:

| tensor | shape | bytes |
|---|---|---|
| `in_proj_qkv` | `[8192, 2048]` | 33.55 MB |
| `in_proj_z` | `[4096, 2048]` | 16.78 MB |
| `in_proj_b` | `[32, 2048]` | 0.13 MB |
| `in_proj_a` | `[32, 2048]` | 0.13 MB |
| `conv` | `[8192, 1, 4]` | 0.07 MB |
| `norm` | `[4096]` | 0.01 MB |
| `out_proj` | `[2048, 4096]` | 16.78 MB |
| **per layer** | | **67.4 MB** |
| **× 30 layers** | | **2.02 GB** |

At 222 GB/s that is **9.1 ms of the measured 10.5 ms**. The recurrent kernel's own
floor is 30 layers × 4 MiB of fp32 state read+written = 120 MiB / 222 GB/s = **0.55 ms**.
So the recurrent kernel cannot account for more than ~1.4 ms, and it is at most 2.5×
off its floor — not the 25× that `docs/BACKLOG.md` §5 and `docs/BENCH.md` claim.

Cross-check: 2.02 GB is 30.1% of the 6.70 GB/token weight traffic, and the stage is
23.4% of the 44.86 ms step. The DeltaNet stage is *more* efficient than the average
stage, exactly as you would expect from 67 MB dense GEMMs. The 25× figure is a
mis-attribution.

**Consequence for question 1(b): there is no 1.4×, let alone 25×, to win on decode
DeltaNet. The realistic remaining headroom is ~0.9 ms of 44.86 ms (2%).** See §1.4.

### 0.2 Prefill DeltaNet is ~28% GEMM, ~72% UT-transform kernel

Same stage, prefill, T=2048:

```
in_proj_qkv   2·2048·2048·8192 = 68.7 GFLOP
in_proj_z     2·2048·2048·4096 = 34.4 GFLOP
out_proj      2·2048·4096·2048 = 34.4 GFLOP
                                  ---------
per layer                        137.5 GFLOP   × 30 = 4.13 TFLOP
```

`docs/BENCH.md` measures cuBLASLt at 45–53 TFLOP/s in the vision tower, so the
projections are 78–92 ms. That leaves **~227 ms for the chunked UT-transform kernel**,
which is the real target. §1.2 is about that 227 ms.

### 0.3 What the tensor-core peak on this box actually is

GB10 is a consumer-derived Blackwell die. Two independent sources agree it has
**no `wgmma`, no `tcgen05`, no tensor memory, no distributed shared memory** — only
warp-level `mma.sync`:

* `ryukijano/cuda-blackwell-labs` (measured on a DGX Spark): *"no TMEM, no WGMMA, no
  DSMEM … The tensor-core labs therefore use the warp-level `mma.sync` instructions
  that SM121 does have."*
* `zartbot.github.io/micro_arch/nvidia/sm_120/04_tensorcore_architecture.html`:
  *"SM_120 TensorCore operates exclusively through the classic `mma.sync` warp-level
  interface — no wgmma, tcgen05, or Tensor Memory is present."* HMMA.16816.F32
  (bf16 in, fp32 acc) = 4096 FLOP at 15.88 cyc/mma → **1024 FLOP/SM/clk**, and
  *"Accumulator width has no throughput impact: FP16 vs FP32 accumulation produces
  identical 15.88 cyc/mma (ratio 1.000)"* on the workstation GB202. The consumer
  RTX 5090 halves it; the RTX PRO 6000 does not
  (`waynehacking8/blackwell-tensorcore-kernels`, `src/mma_rate_probe.cu`).

GB10's marketing figure is 1 PFLOP FP4 *with sparsity* → 500 TFLOP/s FP4 dense →
250 FP8 → **125 TFLOP/s BF16 dense**, which at 48 SMs and 1024 FLOP/SM/clk needs
2.54 GHz. That is consistent, so I take **~125 TFLOP/s BF16 with fp32 accumulate** as
the working peak, and I flag it as *derived from marketing, not measured*. The
empirical anchors are much safer and are what I use for estimates:

| measured on this box | TFLOP/s |
|---|---|
| cuBLASLt GEMMs in the vision tower | 45–53 |
| hand-written `mma.m16n8k16` vision attention | 34.2 |
| cuBLASLt on the hyper-connection `[T,8192]×[8192,256]` | 10.7 |
| FP32 FMA peak (48 SM × 128 lanes × 2 × ~2.4 GHz) | ~29.5 |

---

## 1. Gated DeltaNet / linear attention

### 1.1 The chunked form: our kernel is 4.6% of FMA peak and 1 block per SM

`kernels/tenyak_gdn.cu`, `k_gdn_chunk<GDN_DV_BLK=32>`. One block owns
`(segment, value head, Dv block)` and walks every chunk of the segment, carrying the
fp32 state in shared memory. Per chunk, per block, the work is seven small GEMMs, all
of them **scalar FMA with 4×4 register tiles from shared memory** — no tensor cores:

| phase | GEMM | MACs |
|---|---|---|
| P1 | `gemm_tn_bf16(sK, sK)` → UT `[C][C]` | 64·64·128 = 524 288 |
| P2 | `gemm_nn_bf16(sK, sST)` → rhs | 64·32·128 = 262 144 |
| P3 | forward substitution (sequential in t) | ~64·64/2·32 = 65 536 |
| P4a | `gemm_tn_bf16(sQ, sK)` → intra `[C][C]` | 524 288 |
| P4b | `gemm_nn_bf16(sQ, sST)` → out | 262 144 |
| P4c | `gemm_nn_f32acc(sUT, sVN)` | 64·32·64 = 131 072 |
| P5 | `gemm_nt_bf16(sK, sVN)` → state | 128·32·64 = 262 144 |
| | **per block per chunk** | **2.03 M** |

Two structural problems:

**(a) 1.63× redundant work.** `ndv = Dv/DV_BLK = 128/32 = 4`, so each value head gets
four blocks, and each of those four recomputes the *whole* `[64][64]` UT matrix (P1)
and the `[64][64]` intra-chunk matrix (P4a). Useful work per chunk per head is
2·524 288 + 4·983 040 = 4.98 M MACs; issued is 4·2.03 M = 8.13 M. Redundancy 1.63×.

**(b) 88.5 KiB of shared memory → 1 block per SM, 8 warps of 48.**

```
smem = C·DKP·2·2  + C·C·4 + Dk·DV_BLK·4 + C·DV_BLK·(2·4+2) + 10·C·4 + 8·32·4
     = 33792 + 16384 + 16384 + 20480 + 2560 + 1024 = 90 624 B = 88.5 KiB
```

sm_121 allows ~100 KiB dynamic smem per block, so exactly one block per SM. Grid is
`min(T·Hv·ndv, 2048)` but the work loop is `wi < num_segments·Hv·ndv = 1·32·4 = 128`,
so **128 blocks do real work and the other 1920 exit immediately**. 128 blocks on 48
SMs is 2.67 waves, and each wave is a single 8-warp CTA per SM with no latency
hiding.

Throughput, from the measured 227 ms:

```
useful   = 30 layers · 32 heads · 32 chunks · 4.98 M MACs = 1.53e11 MACs = 306 GFLOP → 1.35 TFLOP/s
issued   = 30 · 32 · 32 · 8.13 M MACs                      = 2.50e11 MACs = 500 GFLOP → 2.20 TFLOP/s
                                                                              = 7.5% of FMA peak
```

### 1.2 What FLA does — and the trap in it

`fla-org/flash-linear-attention`, `fla/ops/common/chunk_delta_h.py`,
`chunk_gated_delta_rule_fwd_kernel_h_blockdim64`. This is the kernel vLLM and SGLang
both call for Qwen3-Next/Qwen3.8 GDN prefill.

* Grid: `cdiv(V, BV) · N · HV`, with `BV ∈ {16, 32, 64}`, `num_warps ∈ {2,4,8}`,
  `num_stages ∈ {2,3,4}`. For our shapes with N=1: `128/32 · 1 · 32 = 128` programs.
  **Identical parallelism to ours.** FLA does not solve the 128-block problem at
  batch 1 either.
* The state is held as `[64, BV]` fp32 accumulator tiles in registers (`b_h1..b_h4`
  for K=128 → two tiles), and every inner GEMM is `tl.dot` — i.e. tensor cores.
* Chunk size is 64, and FLA restricts it to {16, 32, 64}.

**The trap.** `chunk_gated_delta_rule_fwd` allocates and writes
`h = [B, NT, HV, K, V]` — the incoming state of every chunk — because the backward
pass needs it. That is `T/64 · 32 · 128 · 128 · 2 B` = **8.4 KiB per token**, i.e.
`T/64 · 1.05 MiB` per layer:

| T | NT | h per layer | h write+read, 30 layers |
|---|---|---|---|
| 2 048 | 32 | 33.6 MB | 2.0 GB |
| 8 192 | 128 | 134 MB | 8.1 GB |
| 1 048 576 | 16 384 | **17.2 GB** | **1.03 TB** |

At 222 GB/s the 2048 case costs 9 ms of the ~230 ms — acceptable. At 1M it is
catastrophic. **Do not port FLA's structure wholesale.** Our smem-resident state
(§1.1) has *zero* intermediate traffic, which is strictly better than FLA for
T ≤ 8192. Keep that property.

### 1.3 The fix: tensor cores plus a P-way chunk-split state scan

Two independent changes, and they compose.

**(a) Tensor cores.** Every one of the seven GEMMs is `mma.m16n8k16`-shaped:
P1/P4a are `M=N=64, K=128`; P2/P4b are `M=64, N=32, K=128`; P4c is `M=64, N=32, K=64`;
P5 is `M=128, N=32, K=64`. `mma.m16n8k16` with `ldmatrix` feeds A and B directly from
shared memory, which also removes the smem-bandwidth bound: the current `gemm_tn_bf16`
does 4 A-loads + 4 B-loads (64 B of smem) for 64 FMAs = 1 byte per MAC, which at
128 B/clk/SM of smem bandwidth caps the kernel at ~50% of FMA peak *before* any
latency stall. One `mma.m16n8k16` consumes 6 registers (24 B) for 2048 MACs.

Reference for the ladder on this architecture: `waynehacking8/blackwell-tensorcore-kernels`,
`results/mma_ablation.md`, sm_120, M=N=K=8192:

| step | TFLOP/s |
|---|---|
| raw `mma.sync` + `ldmatrix`, 128×128 CTA, 2×2 warp tiling, scalar loads | 47.4 |
| + XOR-swizzled smem | 58.7 |
| + 16 B vectorised `cp.async` | 165.3 |
| + 2-stage `cp.async` pipeline (2 > 3 > 4 on this card) | 178.0 |
| + 64×64 per-warp register tile, 4 warps/CTA, 196 reg/thread | **243.2** (106% of cuBLAS) |

The jump from 47 → 165 is `cp.async` vectorisation, not tiling. That matters here:
our GEMMs are small (64×64×128), so the smem→register path is the whole cost.

**(b) Parallelism: split the chunk walk across blocks.** The published technique is
the PyTorch fused-Mamba2 kernel,
<https://pytorch.org/blog/accelerating-mamba2-with-kernel-fusion/>:

> "the original State Passing kernel handled this by looping over chunks within
> threadblocks … To make fusion possible, we split the iterations of the State Passing
> loop across chunks into separate threadblocks so the threadblock grids match. We get
> correctness by ordering these threadblocks with atomics, a form of serialization
> that looks quite inefficient on the surface but can be mitigated by overlapping with
> the other two parts."

Measured: *"fewer than 3% of warp stalls are caused by the State Passing
synchronization"*; 1.50–2.51× over the unfused five-kernel version; and the optimal
chunk size moved from 256 (unfused) to 128 (fused). The same blog notes the fused
kernel is *"effectively L2-bound rather than DRAM-bound"* and that holding the state
in fp16 rather than fp32 gives ~16%.

The recurrence being scanned is affine and therefore associative:
`h[i+1] = γ_i · h[i] + B_i` composes as `(γ1,B1)∘(γ2,B2) = (γ1γ2, γ2·B1 + B2)`, so a
chained (decoupled-look-back style) scan over chunk states is exact and cheap. The
cost is that per-chunk states must round-trip through global memory.

**Sizing the split.** The state is 128·128·4 B = 64 KiB per head. With P segments
per (segment, head), the scratch is `P · 32 heads · 64 KiB = 2 MiB · P` per layer
(reused across layers). Parallelism becomes `128 · P` blocks:

| P | blocks | waves on 48 SMs | scratch | extra traffic (30 layers) |
|---|---|---|---|---|
| 1 (today) | 128 | 2.67 | 0 | 0 |
| 8 | 1 024 | 21.3 | 16 MiB | 1.0 GB = 4.5 ms |
| 16 | 2 048 | 42.7 | 32 MiB | 2.0 GB = 9.0 ms |
| 32 | 4 096 | 85.3 | 64 MiB | 4.0 GB = 18 ms |

P=16 is the sweet spot: 2048 blocks, 32 MiB of scratch, 9 ms of extra traffic against
a ~200 ms win. **Note the state round-trip is 64 KiB per chunk-boundary, so at 1M
context (16 384 chunks) a full P=32 materialisation is 32 GiB — never do that. The
segmented form keeps it bounded because only P states per head are live at once.**

### 1.4 Estimated gain

Prefill, the 227 ms UT-transform kernel:

```
issued work today            500 GFLOP at 2.20 TFLOP/s   = 227 ms
remove 1.63x redundancy      306 GFLOP                    (one block per head over full Dv=128,
                                                           or DV_BLK=64 for a 2x residual)
tensor cores at 15 TFLOP/s   306/15e12                    = 20.4 ms
+ P=16 state scan, 9 ms traffic, ~5 ms serialisation      = 34 ms
```

15 TFLOP/s is deliberately pessimistic — it is 12% of the 125 TFLOP/s peak, half what
the vision `mma` kernel achieves (34.2) on a similar smem-bound shape. **Estimated
prefill DeltaNet: 314.8 → ~125 ms (88 ms of projections + ~35 ms of kernel), a ~190 ms
win = 16.5% of the 1149 ms chunk.** This is the largest single prefill win available.

Costs: a full fragment-layout rewrite of seven GEMMs; the score-reduction order
changes, so the two-run drift bound in `forwardcheck` must be re-derived, not
re-fitted; and the P-way scan needs a new device-side dependency mechanism (atomic
flag + spin, or a two-kernel form with a tiny scan kernel in between — the two-kernel
form is simpler and costs one extra 3 µs launch per layer).

**Decode: ~0.9 ms at best (§0.1). Do not spend a rewrite here.**

### 1.5 Clean negative result: FLA's decode kernel is not better than ours

`fla/ops/gated_delta_rule/fused_recurrent.py`: `BK = next_power_of_2(K) = 128`,
`BV = min(8, next_power_of_2(V)) = 8` on non-Hopper, grid `NV · N · HV` =
`16 · 1 · 32 = 512` programs, state as a `[128, 8]` fp32 register tile. A hand-written
CUDA port of it (`tomasruizt/flashinfer-competition-codebase/CLAUDE.md`) uses
`BV=8`, one warp per block, 32 state registers per thread, `float4` state loads.

Ours: `DV_BLK = 32`, 256 threads (8 warps) per block, 128 blocks, state in shared
memory, `__syncthreads` reductions over `Dk`. Same bytes, 4× fewer blocks, 8× more
warps per block. Neither is obviously better; ours has better occupancy, FLA's has
more blocks. Since the whole stage is 9.1 ms of projection traffic + ≤1.4 ms of
everything else, **the ≤1.4 ms is not worth a rewrite.** If you do touch it, the one
concrete lever is `QwenLM/FlashQLA` PR #20: *"On the final-state path
`block_DV=128` coalesces the K-major transposed store (~2× at all batch sizes;
`block_DV<128` is uncoalesced)."* Our `DV_BLK=32` store writes 32 consecutive floats
= 128 B per warp, which is already 4 sectors and fine, so that particular 2× does not
apply to us.

Also from vLLM PR #61434, useful context for MTP rather than for plain decode:
*"the spec decode path … writes the full state (HV×V×K fp32) after every token … In a
c=64 profile this kernel took 18% of GPU time"* — and their fix is to defer the
per-token state stores and replay. Our 2 MiB/layer state means an MTP draft of k
tokens currently writes k × 2 MiB per layer that is mostly thrown away; that is a
real cost in our MTP path, and `docs/MTP.md`'s rollback cost (29.9 ms of 126.4 ms at
k=1) is consistent with it.

---

## 2. Sparse attention over a gathered key set

### 2.1 The arithmetic that decides everything: 86 GB of KV reads per chunk

Per query, per KV head: `W ≈ 2051` selected positions (budget 2048 tokens = 512 pooled
groups × `compress_ratio` 4, plus the incomplete tail), `head_dim = 256`, bf16:

```
per query per kv head:  2051 · 256 · 2 B · 2 (K and V)  = 2.10 MB
per query (2 kv heads):                                  4.20 MB
per chunk (2048 q):     8.60 GB
× 10 QSA layers:        86.0 GB
```

At the measured 222 GB/s device read that is **387 ms**. Measured: **253.6 ms**.
So the kernel is running at **339 GB/s aggregate — 1.53× DRAM bandwidth**, which
means L2 is serving at least 35% of it. At 1M context, where L2 (24 MB) can hold 1.1%
of a 2.1 GB/layer cache, the measured 165.5 s / 512 chunks = **323 ms/chunk = 266
GB/s = 83% of the DRAM roofline.**

**`k_qsa_attn` is memory-bound, not FMA-bound.** `docs/BACKLOG.md` §0.1 says
*"converting them should be worth 5-10x on 253.6 ms, i.e. ~200 ms of the 1149 ms
prefill."* That is wrong. Useful FLOPs are
`2 · 2 · 16 · 2051 · 256 · 2048 · 10 = 688 GFLOP` in 253.6 ms = 2.71 TFLOP/s — low, but
irrelevant, because the bytes are the constraint and `mma` does not change the bytes.

### 2.2 Why the FMA kernel is nonetheless 2.7 TFLOP/s: the shuffle chain and the M=8 problem

`k_qsa_attn_part` with `QD = D/32 = 8` and `NWB = 4` (so `VEC = 2`, 128 threads,
grid `(T, Hkv) = 4096` blocks at prefill):

* **QK phase.** Warp `w` takes keys `w, w+NWB, …`; each lane holds 8 dims of a key,
  does 8 FMAs, then 5 dependent `__shfl_xor_sync` rounds per query head. With
  `n_rep = 16/2 = 8` heads that is **40 dependent shuffles per key**, ~1000 cycles of
  latency for 2048 FMAs of useful work. `QSA_QK_UNROLL = 2` puts two keys in flight,
  halving it. This is genuinely bad and is why `NWB=4` (254 ms) beat `NWB=8` (404 ms)
  and `NWB=2` (309 ms) — 8 warps halves `VEC` to 1, which makes the PV load 64 B per
  warp instead of 128 B, doubling the request count.
* **The `q` reload.** `qsa_load_f<QD>(qf, sm.q + r·D + lane·QD)` sits *inside* the
  `r` loop, so q is re-read from shared memory 8 times per key: 8 · 16 B · 32 lanes =
  4 KiB of smem traffic per key per warp for 2048 FMAs. Hoisting q into 64 registers
  (8 heads × 8 dims) is free and removes it.
* **The M-dimension problem.** This is the structural one. The natural M of the QK
  GEMM is the GQA group, `n_rep = 8`. `mma.m16n8k16` needs M=16. **A naive tensor-core
  conversion of this kernel wastes exactly 50% of the tensor-core throughput.**

### 2.3 What vLLM does, and the tile-union trick measured on this exact chip

`vllm/models/qwen4_exp/nvidia/ops/qsa.py`, `_qsa_sparse_paged_gqa_splitk_kernel`.
Triton, `BLOCK_M = next_power_of_2(group_size)` = 16 for our group of 8 (so vLLM pays
the same M-padding), K loaded transposed (`dim_offsets[:, None]`) so `tl.dot(query,
keys)` is a straight GEMM, `exp2`-based online softmax with the `1.4427` scale folded
in on the host, split-K with fp32 partials merged by LSE, and V dequantised to
**fp16** rather than bf16 for the PV dot (*"P <= 1 so fp16 has the range, its wider
mantissa is more accurate, and the fp8→fp16 upcast with an fp16 PV dot is faster"*).
The base-2 softmax matches the 1.27× win already measured in our vision kernel.

Two vLLM PRs are directly applicable.

**PR #54873 (valid counts).** *"In the current code, sparse GQA always attend to the
full 2048+3 indices (with appropriate masking). This is wasteful when there is a lot
of padding."* They append a per-row valid count to the index table and bound the tile
loop by it. We already pad with `-1` and mask (`srow[r] = (p >= 0) ? a*scale : -inf`)
but still do the full work. For a fresh 2048-token prompt the average valid count is
~1024, so this is a **2× on QSA attention for short prompts** and ~1.5% at 64k (only
chunk 0 has padding). Cheap; do it.

**PR #55430 (tile-union), merged, tuned on GB10/sm_121.** This is the important one:

> "In prefill, consecutive query rows of Qwen3.8-Flash-Next select nearly the same
> compressed blocks (**Jaccard ~0.9 at 8k**), yet the split-K QSA kernel gathers every
> row's selection on its own and runs the GQA dot at M = one head group. This PR adds a
> **tile-union** prefill path: R consecutive rows of one request form a tile, the
> kernel iterates the union of the tile's selected blocks, gathers each block once,
> and applies a per-row membership mask inside the online softmax. Every row still
> attends exactly its own selection."

Measured on GB10 / DGX Spark, sm_121, against the same branch's split-K kernel:

| | tile-union | split-K | Δ |
|---|---|---|---|
| kernel, 8k chunk | — | — | **1.50×** |
| kernel, 7.5k context | — | — | **1.42×** |
| in situ (torch profiler) | 7.6 ms | 11.0 ms | 1.45× |
| TTFT, 7 503 tokens | 2.58 s | 2.65 s | −2.8% |
| TTFT, 29 263 tokens | 10.10 s | 10.28 s | −1.7% |

SM121 tile config, chosen by sweep: **`R = 2` rows, `BN = 32` (8 blocks × 4 tokens),
4 warps**, gated at ≥1024 rows and ≥64 rows per prefill request. *"R=4 spills at M=64
on this part, BN=128 exceeds the 99 KiB smem."* Note they run the dot at **M=32
instead of 16** — the union is what buys the M granularity, exactly the point in §2.2.

The mechanism, restated for our shapes: with `R = 2` and Jaccard 0.9, the union of two
adjacent rows' selections is ~1.05–1.15× a single selection rather than 2×. So KV
traffic per pair of rows drops by ~1.8×, and M goes from 8 (padded to 16) to 16
(exact). Both the memory bound and the tensor-core waste improve at once.

### 2.4 Clean negative result: L1 will not save us, and sawtooth reordering does not apply

`arXiv:2601.16032`, "Sawtooth Wavefront Reordering: Enhanced CuTile FlashAttention on
NVIDIA GB10" — measured on a DGX Spark. Their counters at 32K sequence length,
48 SMs: L1 sectors 107 478 656, **L1 hits 65 440 (0.06%)**. Conclusion: *"streaming
data effectively bypasses the benefits of L1 caching."* So the hope that the per-SM
L1 absorbs our scattered 512 B KV reads is dead; only L2 matters.

They also derive a closed form for L2 sector traffic, `M ≈ 8S(1 + S/T)` (non-causal),
validated to <1% MAPE, and show L2 hit rate correlates with the number of active SMs
because concurrent wavefronts reuse each other's tiles. Their fix — *"Sawtooth"
alternating scan pattern* — gives ≥50% fewer L2 misses and up to 60% more throughput
on GB10. **I could not retrieve the algorithm (§4 of the HTML did not come back from
the fetch), so treat the mechanism below as inference from the abstract, not as
verified.**

The reason it does not transfer: sawtooth reordering assumes every query tile streams
the *same* K/V sequence, so you can order CTAs so that concurrent wavefronts touch the
same tiles. Our queries each have their own gathered set, so there is no common
stream to align. The tile-union trick is the correct analogue: it manufactures a
shared key set *within* a tile, and neighbouring tiles' unions overlap ~90%, so
processing tiles in row order already gives most of the locality that sawtooth
reordering is trying to create. **Do not implement sawtooth; implement tile-union.**

### 2.5 Concrete plan for `k_qsa_attn`

```
tile            R = 2 consecutive query rows, same request (vLLM's SM121 choice;
                R=4 spills registers at M=64 on this part)
key tile        BN = 32 selected groups = 128 tokens (vLLM: 8 blocks × 4 tokens)
warps           4  (128 threads)  ->  M = R · n_rep = 16, exact for m16n8k16
QK              mma.m16n8k16, A = q[R·8][256] (bf16, ldmatrix), B = K[256][BN]
                gathered into smem with cp.async 16 B/lane (FlashInfer: "LDGSTS with a
                128B width"; TMA is not usable -- non-affine gather)
membership      int8 mask per (row, key) applied as -inf before the softmax
softmax         base-2, scale folded host-side (already a 1.27x win in the vision kernel)
PV              mma.m16n8k16, A = P[R·8][BN] (fp16, not bf16 -- P <= 1), B = V[BN][256]
                via ldmatrix.trans
accumulator     R·8·256 fp32 / 128 threads = 16 per thread
```

Memory per tile: union ≈ 2051·1.1 = 2256 positions → 2256 · 512 B · 2 · 2 = 4.6 MB
per pair of rows, vs 8.4 MB today. Traffic per chunk: 86 GB → ~47 GB.

**Estimated prefill QSA attention: 253.6 → ~130–175 ms.** The range brackets vLLM's
measured 1.42–1.50× (→ 175 ms) and the traffic-only bound (47 GB / 222 GB/s = 212 ms
if L2 behaves as today, or better with the improved locality). **Realistic saving
~80–120 ms = 7–10% of prefill.** That is a third of what the backlog claims.

Costs: a genuine fragment-layout rewrite; the union build needs a sort of the selected
group ids per tile (vLLM uses a fused pack kernel + `torch.sort` + a build kernel that
rewrites keys in place into physical token bases + int8 membership + count) — we would
need a device radix sort; and the score reduction order changes, so the two-run drift
bound must be re-derived.

**Two cheap things worth doing first, before the rewrite:** hoist `q` into registers
(removes 4 KiB of smem traffic per key per warp) and add the valid-count column
(2× on short prompts). Together those are maybe 10–20% of 253.6 ms for a day of work.

---

## 3. MoE grouped GEMM at prefill: is a smaller chunk better?

### 3.1 No. Smaller is strictly worse, and the closed form says so

The number of distinct experts a chunk of `T` tokens touches, top-`k` of `E`:

```
E_touched(T) = E · (1 − (1 − k/E)^T)      (exact, uniform routing)
             ≈ E · (1 − exp(−kT/E))        (Poisson, EPS-MoE arXiv:2410.12247 §3)
```

With E=256, k=8 (so `k/E = 1/32`):

| T | E_touched | expert weight traffic/chunk | ms/token of MoE |
|---|---|---|---|
| 1 | 8.0 | 2.0 GB | 28.4 |
| 8 | 57.3 | 14.4 GB | 10.5 |
| 16 | 102.0 | 25.7 GB | 8.43 |
| 32 | 161.9 | 40.7 GB | 6.34 |
| 64 | 221.4 | 55.7 GB | 4.22 |
| 128 | 251.3 | 63.2 GB | 2.38 |
| 256 | 255.9 | 64.4 GB | 1.21 |
| 1024 | 256.0 | 64.4 GB | 0.30 |
| 2048 | 256.0 | 64.4 GB | 0.151 |

Expert weights are 40 layers × 256 × 3.15 M params × 2 B = **64.4 GB**, and dense
weights add 4.3 GB. `time/token = (E_touched/256 · 64.4 GB + 4.3 GB) / 222 GB/s / T`
is **monotonically decreasing in T over the whole range**. The curve is flat above
T≈256 (because E_touched saturates) and gets steeply worse below. There is no
interior optimum to find: **the answer to "is a smaller chunk better?" is no, and the
mechanism the question proposes (fewer distinct experts) does not start to bite until
T < 128, by which point you are paying the traffic 16× over.**

### 3.2 The real optimum is *larger*, and it is T ≈ 8192

Once E_touched saturates, expert weight traffic is fixed at 64.4 GB per chunk while
the FLOPs grow linearly, so there is a crossover:

```
expert FLOPs/chunk = 40 · 256 · (T·8/256) · 3.15e6 · 2  = 2.016e9 · T  FLOP
t_MoE(T) = max( 64.4e9/222e9 , 2.016e9·T/50e12 )
         = max( 290 ms , 40.3 µs · T )
crossover at T = 7195
```

| T | t_MoE per chunk | t_MoE per 2048 tokens | vs today |
|---|---|---|---|
| 2048 (today) | 290 ms | **290 ms** | 1.00× |
| 4096 | 290 ms | 145 ms | 2.00× |
| **8192** | 330 ms | **82.5 ms** | **3.52×** |
| 16384 | 660 ms | 82.5 ms | 3.52× |

(The 50 TFLOP/s figure is our measured cuBLASLt rate; the MoE grouped GEMM may be
lower — its tile is `BM=64, BN=32, BK=64`, whose per-CTA arithmetic intensity is
`524288 FLOP / 16384 B = 32 FLOP/B` against a machine balance of
`59 TFLOP/s / 222 GB/s = 266 FLOP/B`. **Even at infinite tokens per expert that tile
cannot exceed ~12% of tensor-core peak**, because each CTA re-reads its B tile from
L2. Raising `BM` to 128 or 256 is the fix, and it is worth doing *before* raising T.)

This is confirmed independently by the layered-prefill paper (arXiv, §3.2, measured
on Qwen3-30B-A3B, 128 experts top-8): *"When the chunk size is 512, MoE runtime
accounts for over 50% of the prefill runtime … By 4096–8192 tokens, MoE load drops
below 100 GB and prefill runtime stabilizes near 200 ms, with MoE no longer dominating
execution."* Their cost is tail TBT: p99 TBT 48 ms at 512 → 129 ms at 2048.

**Estimated win: MoE 280.7 → 82.5 ms per 2048-token equivalent = ~198 ms = 17% of
prefill.** Larger than the QSA tensor-core rewrite and much cheaper to implement.

### 3.3 The blocker: the indexer's score workspace

`ty_qsa_indexer_workspace_bytes(T, S, max_groups) = T · max_groups · 4 B`
(`kernels/tenyak_qsa.cu:1120`) — one fp32 score per (query, pooled group).

| context | max_groups | T=2048 | T=8192 |
|---|---|---|---|
| 65 536 | 16 384 | 134 MB | 537 MB |
| 524 288 | 131 072 | 1.07 GB | 4.3 GB |
| 1 048 576 | 262 144 | **2.15 GB** | **8.6 GB** |

At 4 × 512k the memory plan has 10.7 GiB of headroom, so T=8192 does not fit without
change. Two things follow:

1. **The 2.15 GB score buffer at 1M is already a problem today**, independent of
   chunk size: writing and reading it is 4.3 GB of traffic per chunk = 19 ms, and it
   is 2.15 GB of the pool that could be KV cache. Bound it by tiling the indexer's
   *query* dimension into blocks of 2048 with an outer loop — the scoring kernel
   (`k_qsa_score_tiled`) already tiles over queries internally, so this is a
   host-side loop, not a kernel change.
2. Then T=8192 costs the same 2.15 GB as today.

Also note the indexer's total work is **independent of chunk size**:
`Σ_i T_chunk · (i·T_chunk) = N²/2` regardless of `T_chunk`. So a bigger chunk does not
penalise the indexer.

### 3.4 Decode MoE: 15.4 ms against a 10.2 ms floor

Traffic: 8 routed + 1 shared expert × 40 layers × 6.29 MB = **2.26 GB → 10.2 ms**.
Measured 15.4 ms = 147 GB/s = 66% of roofline.

The loss is CTA count. At T=1, `k_moe_gemm_gate_up` gives each expert one M-tile of
`BM=64` with `cnt=1`, so the grid is `8 · 1 · (512/32) = 128` CTAs per layer, each
reading 2·32·2048·2 B = 262 KB. 128 CTAs × 4 warps = 512 warps over 48 SMs = 10.7
warps/SM — not enough to cover DRAM latency, and 2.67 waves.

**Fix: split-K on the decode path.** Split `K=2048` into 4 → 512 CTAs per layer, then
reduce. Or write a dedicated M=1 GEMV with a grid of `(N/64, K/512)` and 16 B
vectorised loads. Expected 147 → ~190 GB/s = **15.4 → ~12 ms, saving 3.4 ms (7.6% of
decode)** — one of the largest decode wins available.

---

## 4. Op fusion and CUDA graphs

### 4.1 Clean negative result: CUDA graphs are worth ~0 on our decode

The case *for* graphs, on a comparable model, is strong. From
<https://theservingstack.com/decode-megakernels>, vLLM on Qwen3.6-35B-A3B FP8:

| graphs | step | kernels/step | idle share | median gap |
|---|---|---|---|---|
| `FULL_AND_PIECEWISE` | 21.3 ms | 1 370 | 0.6% | 0.13 µs |
| `NONE` | 36.5 ms | 1 370 | **38.2%** | 2.72 µs |

1.71×, because 1370 kernels × ~10 µs of *Python* dispatch per launch is 14 ms of GPU
starvation. And a B200/SGLang measurement on a GDN-heavy Qwen3.8-27B gives 52.33 →
10.06 ms TPOT (4.82×) at batch 1.

**None of that transfers.** The arithmetic:

```
our step:      500 launches, 44.86 ms of GPU time  →  ~90 µs of GPU work per launch
our CPU cost:  Rust, direct cudaLaunchKernel, no Python, no torch dispatch
               ~1–2 µs per launch → 0.5–1.0 ms of CPU per step
```

The CPU is ~45× ahead of the GPU, so the launch queue is always full and the gaps are
already hidden. There is direct evidence in our own profile: the decode
`ngram upload` stage reports **2.0 ms for a 4 KiB `cudaMemcpyAsync`**
(`forward.rs:1088`, an async copy on the stream, not a synchronous one). An async
4 KiB H2D from pinned memory is ~5 µs of host time. 2.0 ms means the host *blocked* —
which is what happens when CUDA's finite pending-launch queue (~1024 entries) fills
because the CPU has run ~2 steps ahead. That is the signature of a healthy,
GPU-bound pipeline, and it is the opposite of the vLLM `NONE` case.

**Recommendation: do not build CUDA graphs for decode.** Capture time and resident
graph memory are real costs (4.85 s and 0.098 GB for five decode buckets in the
SGLang measurement) and the win is ~0. If you want the 2.0 ms back, look at the
*gather*: `gather_ngram_rows` is a blocking 8-thread `pread` from the mmap on the
forward thread between GPU launches, and at a cold page it is 0.71 ms. Overlapping it
with the previous step's compute (issue the gather for step n+1 before launching step
n) would be worth more than graphs.

### 4.2 What a production engine fuses here — and where our 500 launches go

Per decode step, the launch count decomposes roughly as:

| site | per layer | × layers | launches |
|---|---|---|---|
| hyper-connection mix (`hc.rs`: 3 GEMMs + 6 elementwise) | 9 | 80 | 720 |
| hyper-connection post | ~2 | 80 | 160 |
| GDN block (4 in_proj + conv + split + recurrent + norm + out_proj) | ~9 | 30 | 270 |
| QSA block (projections + rope + cache write + indexer + attention + gate) | ~15 | 10 | 150 |
| MoE (route + sort + 2 GEMMs + cast) | ~6 | 40 | 240 |
| PLE, embed, lm_head, sampler | | | ~20 |

That totals ~1560, which does not match the task's "roughly 500". Either several of
these are already fused or the 500 is an undercount. **I could not verify the actual
launch count without running anything**, so treat the per-site numbers as upper
bounds read off the source. The *shape* of the conclusion is robust regardless: the
hyper-connection path is the largest single contributor and it is the one with the
most fusable work. Resolving the discrepancy is a five-minute `nsys` / counter check.

**Hyper-connections, prefill: 146.1 ms at 10.7 TFLOP/s.**

```
per mix:  down    [2048,8192]×[8192,256]   8.59 GFLOP
          up      [2048,256]×[256,8192]   8.59 GFLOP
          inject  [2048,8192]×[8192,4]    0.13 GFLOP
per chunk: 17.3 GFLOP × 80 mixes = 1.385 TFLOP
```

Weight traffic is only 8.4 MB/mix × 80 = 671 MB = 3.0 ms, so this is **compute-bound
and 8–12× off what the hardware can do**. The reason is tile count. With `N=256` and
a 128×128 cuBLASLt tile, the `down` GEMM gets `16 × 2 = 32` CTAs — 0.67 waves on 48
SMs, one CTA per SM, no latency hiding. The `inject` GEMM has `N=4`, which is worse
than useless as a GEMM shape. `up` has `K=256`, so 4 k-steps of 64 and an arithmetic
intensity of 116 FLOP/B against a 266 FLOP/B balance.

Fix, two kernels per mix instead of nine:

```
kernel A   rmsnorm_grouped  →  down GEMM with split-K (K=8192 in 8 slices → 256 CTAs)
                              →  silu/low  →  inject GEMM fused as a 4-column epilogue
           writes low[T,256], inj[T,4]
kernel B   up GEMM (M=2048, N=8192, K=256: 1024 CTAs, fine)  →  sigmoid
                              →  hc_mix_reduce
           writes mixed[T,2048]
```

**Estimated prefill hyper-conn: 146.1 → ~45 ms (1.385 TFLOP at ~30 TFLOP/s), saving
~100 ms = 8.7% of prefill.** Decode: 6.85 ms against a 3.0 ms weight floor; the gap is
80 mixes × 9 launches of dispatch plus the `N=4` GEMV, so the same two-kernel form
should give **6.85 → ~3.5 ms, saving 3.35 ms = 7.5% of decode.**

**The rest of the fusion menu, honestly:**

* *RMSNorm into a GEMM prologue* — real, and it is what kernel A above does. Note
  that our hyper-connection `rmsnorm_grouped` reads 4×2048×2 B and writes the same, so
  the traffic is 16 MB per mix × 80 = 1.3 GB = 5.8 ms at prefill. Worth ~5 ms.
* *Activation into a GEMM epilogue* — already done where it matters: the MoE
  `k_moe_gemm_gate_up` computes `silu(gate)*up` in registers with upstream's bf16
  roundings, and the DeltaNet `RMSNormGated` is a separate kernel only because it
  needs a full-row reduction. Fusing the DeltaNet norm into `out_proj`'s prologue is
  possible but the reduction is over 4096 elements, which does not fit an M-tile
  prologue cleanly. **Skip.**
* *MoE router + sort + cast chain* — `k_moe_route` then `ty_moe_sort_pairs` then
  `ty_moe_experts` (gate_up, down, cast). That is 4–6 launches per layer × 40 = 160–240
  per step. At 1–2 µs each that is 0.2–0.5 ms of CPU, already hidden by §4.1. The
  `k_moe_cast_out` epilogue kernel is the only one worth folding into the down GEMM's
  epilogue (it reads and writes `T·2048·4 B` of fp32, i.e. 8 KB at decode, 16 MB at
  prefill = 0.07 ms). **Low value; skip unless you are already in the file.**

---

## 5. This specific box

### 5.1 sm_121 has no wgmma, no tcgen05, no tensor memory

Confirmed by two independent sources (§0.3). Consequences:

* Every attention/GEMM kernel must use warp-level `mma.sync` + `ldmatrix`. CUTLASS 3.x
  / 4.x `sm_100` paths, FlashAttention-3's Hopper path, and any `tcgen05` design are
  unavailable. Our existing `mma_m16n8k16` + `ldmatrix` helpers in `tenyak_moe.cu` and
  `tenyak_vision.cu` are the right and only choice — **do not wait for a better
  instruction**.
* The best published `mma.sync` recipe on this architecture family
  (`waynehacking8/blackwell-tensorcore-kernels`, sm_120): 128×128 CTA, 2×2 warp tiling,
  **XOR-swizzled smem** (+24%), **16 B `cp.async`** (+2.82×), **2-stage pipeline**
  (2 > 3 > 4), **64×64 per-warp register tile** (+37%, 196 reg/thread). The single
  biggest step is `cp.async` vectorisation, not tiling.
* `mma.sync` throughput is 15.88 cyc/mma with 29-cycle latency → pipeline depth 1.83,
  so **ILP ≥ 2 independent accumulator chains per warp are required to saturate.**
  Our MoE GEMM has `MI·NI = 4` independent chains, which is fine.

### 5.2 The effective L2 is 8–12 MB, not 24 MB

`ryukijano/cuda-blackwell-labs`, measured on a DGX Spark, sweeping working-set size:

| working set | sequential read |
|---|---|
| 4 MB | 978 GB/s |
| 8 MB | 1 219 GB/s |
| 16 MB | 276 GB/s |
| 64 MB | 212 GB/s |
| 4 GB | 202 GB/s |

*"The drop arrives between 8 MB and 16 MB, well before the 24 MB that the spec sheet
gives for L2."* And: *"Random reads at a 256 MB working set managed 30.45 GB/s, under
a sixth of the sequential rate."* Their conclusion: *"treat the L2 as the real fast
memory, even though it runs out."*

**L2 persistence (`cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize)` +
`cudaStreamSetAttribute(cudaStreamAttributeAccessPolicyWindow)`) is useless for our
decode.** The per-token weight working set is 6.70 GB — 840× the usable 8 MB. Nothing
in a decode step is re-read within the step, so there is no persisting candidate. The
only structures small enough to pin are the per-layer GDN state (2 MiB, read once) and
the hyper-connection weights (8.4 MB/mix, read once). **Clean negative result.**

Where L2 *does* matter is §2: our QSA attention's 339 GB/s aggregate at 64k is
entirely an L2-hit-rate story, and the tile-union trick is an L2-reuse optimisation
wearing a tensor-core costume.

### 5.3 Unified memory: our loader design is right, and `cudaMemAdvise` does not help

Same source, measured on a DGX Spark:

| path | read bandwidth |
|---|---|
| `cudaMalloc` device memory | **241.5 GB/s** |
| managed, no hints | 164.9 GB/s |
| managed + `cudaMemAdvise` + `cudaMemPrefetchAsync` | 165.5 GB/s |

*"Adding `cudaMemAdvise` and prefetching brought it to 165.5 GB/s, so in that run the
hints did not close the gap. Allocation still matters on a unified machine."* This
independently confirms `docs/DESIGN.md` §3.0's decision (device 221.9 vs mapped-host
162.8 vs anonymous-pinned 135.1 GB/s) and rules out the "just use managed memory with
hints" alternative. `arXiv:2610.20354` (Grace-Blackwell unified-memory microbenchmarks)
reaches the same place from the other direction: on GB10 the explicit-allocation
baseline is 187 GB/s and managed variants land at 150–155 GB/s, *"within approximately
80–83% of the explicit baseline."*

Two traps from the same source worth recording in `docs/WORKING.md`:

* **`cudaMemGetInfo()` under-reports on this system.** Cross-check against
  `/proc/meminfo`. Relevant to `ModelStore`'s warm budget and to `memplan`.
* **`cudaMemPrefetchAsync` was 25× faster than an explicit `cudaMemcpy` in their
  measurement** (managed memory). Our cold-boot finding — *H2D copy 84.99 s because
  the synchronous `cudaMemcpy` out of a file-backed mmap page-faults on the calling
  thread* — is the same effect. Worth a test: `cudaMemPrefetchAsync` on the mmap'd
  range before the H2D copy.

### 5.4 GB10 hardware reference

From `arXiv:2601.16032` §2.1 and `ryukijano/cuda-blackwell-labs`, both measured on
this chip: 48 SMs, 6144 CUDA cores (128/SM), 3 nm TSMC, 256-bit LPDDR5X, 128 GB
unified, **~301 GB/s raw** (~600 GB/s aggregate CPU+GPU), **24 MiB L2**, 20 Arm v9.2
cores (10× X925 + 10× A725), CPU caches L1d/i 1.3 MiB, L2 25 MiB, L3 24 MiB. Note the
~301 GB/s raw figure is higher than the 273 GB/s our docs quote; the ~200–222 GB/s we
actually measure on large working sets is ~70% of that, consistent with the
4 GB → 202 GB/s point above.

---

## 6. Summary: estimated gains on our measured numbers

Prefill, 1149 ms per 2048-token chunk at 64k:

| stage | now | realistic | saving | mechanism | effort |
|---|---|---|---|---|---|
| deltanet | 314.8 | ~125 | **~190** | mma + ldmatrix in the 7 chunk GEMMs; P=16 chunk-split state scan | large |
| moe | 280.7 | ~83 | **~198** | raise prefill chunk 2048 → 8192 (§3.2); raise GEMM `BM` 64 → 128 | small |
| qsa attention | 253.6 | ~135–175 | **~80–120** | vLLM tile-union R=2 + mma; hoist `q`; valid-count column | large |
| hyper-conn | 146.1 | ~45 | **~100** | 2 fused kernels per mix; split-K on `down`; fuse the `N=4` inject | medium |
| indexer | 84.5 | ~60 | ~25 | bound the T×max_groups score buffer | small |
| hc-post | 31.4 | ~20 | ~11 | fuse with the MoE epilogue | small |
| other + lm_head | 32.9 | ~30 | ~3 | — | — |
| **total** | **1149** | **~500–540** | **~610–650** | | |

That is a **~2.1–2.3× prefill speedup**, against a hard floor of 318 ms. Getting from
~520 to ~400 needs the MoE GEMM tile raised to `BM=128/256` (arithmetic intensity 32 →
64–128 FLOP/B) so that T=8192 is genuinely compute-bound rather than L2-bound.

Decode, 44.86 ms/token against a 30.2 ms floor:

| stage | now | floor | realistic | saving | mechanism |
|---|---|---|---|---|---|
| moe | 15.4 | 10.2 | ~12.0 | **~3.4** | split-K on the M=1 grouped GEMV |
| hyper-conn | 6.85 | 3.0 | ~3.5 | **~3.35** | 2 fused kernels per mix |
| ngram upload | ~1.8 | 0.2 | ~0.3 | **~1.5** | overlap the gather with the previous step |
| indexer | 2.0 | 0.4 | ~1.0 | ~1.0 | bound the score buffer; tile over queries |
| deltanet | 10.5 | 9.1 | ~9.6 | ~0.9 | none worth a rewrite (§0.1) |
| attention | 0.73 | 0.19 | ~0.5 | ~0.2 | — |
| lm_head | 4.25 | 4.33 | 4.25 | 0 | **already at the roofline** (1.017 GB / 4.25 ms = 239 GB/s) |
| other | 3.3 | — | ~3.0 | ~0.3 | — |
| **total** | **44.86** | **30.2** | **~34.0** | **~10.8** | |

**~1.32× decode, not the 1.68× the docs imply**, and `lm_head` being at 239 GB/s means
there is no arithmetic left to squeeze out of the dense parts. The 34 ms target is
reachable; the 30.2 ms floor is not, without MTP or quantisation.

### What I would do, in order

1. **Fix the stage attribution and re-measure.** `Stage::DeltaNet` containing 2.02 GB
   of projection weights is the single most misleading thing in the current docs, and
   it is pointing the decode roadmap at a 0.9 ms target.
2. **Raise the prefill chunk to 8192** (after bounding the indexer score buffer). 198 ms
   for a host-side parameter change plus one host-side loop.
3. **Rewrite the DeltaNet chunk kernel on tensor cores** with a P=16 chunk-split state
   scan. 190 ms, and it is the only item that also helps at 1M.
4. **Hyper-connection fusion.** 100 ms prefill + 3.35 ms decode for two new kernels.
5. **QSA tile-union.** 80–120 ms, but it is the largest engineering effort and the
   smallest certain return — do the two cheap things (hoist `q`, valid-count) first and
   re-measure before committing.
6. **Split-K on the decode MoE GEMV.** 3.4 ms, small and self-contained.

---

## 7. What I could not verify

* **The 125 TFLOP/s BF16 peak on GB10.** Derived from the 1 PFLOP FP4-sparse marketing
  figure and the measured 1024 FLOP/SM/clk on workstation GB202. There is no public
  GB10 spec for fp32-accumulate rate and I did not run a rate probe. Every estimate in
  this report uses the *measured* 45–53 TFLOP/s cuBLASLt and 34.2 TFLOP/s hand-written
  `mma` figures instead, which are safe.
* **The 86 GB/chunk KV read volume for QSA attention.** Computed from
  `W=2051, head_dim=256, Hkv=2, 2 (K,V), T=2048, 10 layers`. The measured 253.6 ms
  implies 339 GB/s aggregate, i.e. ≥35% L2 hits, which requires adjacent queries'
  selections to overlap much more than uniform-random routing would predict. vLLM's
  Jaccard ≈ 0.9 at 8k supports that, but **I could not measure our indexer's actual
  overlap.** The union size for R=2/4/8 is the single number that decides whether the
  tile-union rewrite is worth 80 ms or 200 ms, and it is cheap to measure: histogram
  the union of adjacent rows' selected groups over a golden prompt, with no GPU work
  beyond one `ctxbench` run.
* **The exact launch count per decode step.** I read the call sites but did not run
  anything, so §4.2's per-site table is an upper bound from the source, not a count.
  The task's "roughly 500" and my ~1560 do not agree and one of them is wrong.
* **The Sawtooth reordering algorithm** (`arXiv:2601.16032` §4). Three fetches of the
  HTML returned content truncated before that section. The §2.4 claim that it does not
  apply to us is inference from the abstract's mechanism plus our different access
  pattern, not a verified result.
* **Whether the decode `ngram upload` 2.0 ms is a full launch queue.** The inference in
  §4.1 (a 4 KiB async copy taking 2.0 ms of host time means the host is blocked on a
  full queue) is consistent with everything I read but I did not confirm it with a
  trace. If instead it is contention on the shared pinned staging buffer between the
  8 gather threads and the copy, it is a 1.5 ms bug rather than a healthy pipeline.
* **Whether `Stage::DeltaNet` at prefill really splits 88 ms / 227 ms as I model it.**
  The 88 ms follows from 4.13 TFLOP at the measured 45–53 TFLOP/s cuBLASLt rate, and
  314.8 − 88 = 227 is consistent with the 2.20 TFLOP/s issued-FMA figure. A
  `TENYAK_GPUPROF=1` run with the in_proj GEMMs temporarily marked as their own stage
  would settle it in one shot and would also settle §0.1 for decode.
* **Every number from `docs/BENCH.md` and the task prompt is taken as given.** I did
  not re-run `ctxbench`, per the instruction to leave the GPU alone. Note that
  `docs/BENCH.md` reports decode 50.8 ms / DeltaNet 13.9 ms and the task reports
  44.86 / 10.5; the ~6 ms difference is attributed to cuBLASLt autotuning in
  `docs/BACKLOG.md` §0.1. The §0.1 conclusion holds for both (2.02 GB / 222 GB/s =
  9.1 ms is 87% of 10.5 and 65% of 13.9).

## 8. Sources

| # | what | where |
|---|---|---|
| 1 | chunked GDN state-passing kernel, `h` intermediate, autotune space | `fla-org/flash-linear-attention` `fla/ops/common/chunk_delta_h.py`, `fla/ops/gated_delta_rule/chunk.py` |
| 2 | fused recurrent GDN decode, `BK`/`BV`/grid | `fla-org/flash-linear-attention` `fla/ops/gated_delta_rule/fused_recurrent.py` |
| 3 | fused Mamba-2 SSD, atomic-ordered state passing, 1.50–2.51× | <https://pytorch.org/blog/accelerating-mamba2-with-kernel-fusion/> |
| 4 | SSD 4-step algorithm; "only step 3 requires a scan" | <https://tridao.me/blog/2024/mamba2-part3-algorithm/> |
| 5 | Mamba-2 SSD chunked in Mojo, m16n8k16, CHUNK=256 | <https://max.modular.com/api/mojo/state_space/mamba2_ssd_chunked/> |
| 6 | vLLM QSA Triton kernel: `BLOCK_M`, transposed K, exp2, split-K, fp16 PV | `vllm-project/vllm` `vllm/models/qwen4_exp/nvidia/ops/qsa.py` |
| 7 | vLLM valid-count bounded QSA (#54873) | <https://github.com/vllm-project/vllm/pull/54873> |
| 8 | **vLLM tile-union QSA prefill on SM121 (#55430)** — Jaccard 0.9, R=2/BN=32/4 warps, 1.42–1.50× | <https://github.com/vllm-project/vllm/pull/55430> |
| 9 | FlashInfer `qsa_sparse_paged_attention`, SM80–90 + b12x backend, NVFP4/FP8/BF16 | <https://docs.flashinfer.ai/api/sparse.html>, issue #6803 |
| 10 | FlashInfer sparse KV gather: LDGSTS 128 B, TMA not usable for non-affine, tile-size menu | MLSys 2025 FlashInfer paper, §3.2 |
| 11 | GDN decode on SM90, `block_DV=128` coalescing, 3.3× vs FLA | `QwenLM/FlashQLA` PR #20 |
| 12 | deferred GDN spec-decode state stores, 18% of GPU time at c=64 | `vllm-project/vllm` PR #61434 |
| 13 | E[activated experts] closed form | EPS-MoE, arXiv:2410.12247 §3 |
| 14 | chunk size vs MoE efficiency, Qwen3-30B-A3B, 512 → 8192 | layered-prefill paper, §3.2–3.3 |
| 15 | CUDA graphs: 35B-A3B 36.5 → 21.3 ms, 38.2% idle share | <https://theservingstack.com/decode-megakernels> |
| 16 | CUDA graphs: Qwen3.8-27B on B200, 52.33 → 10.06 ms | <https://simondong1.github.io/cuda-graphs.html> |
| 17 | CUDA graphs: llama.cpp, 1.2× best case on H100 | <https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs/> |
| 18 | **GB10 memory hierarchy: L2 cliff 8–16 MB, 30 GB/s random, managed 165 vs device 241 GB/s, `cudaMemGetInfo` under-reports** | `ryukijano/cuda-blackwell-labs` |
| 19 | **GB10 L1 useless for streaming attention (0.06% hit), L2 sector model, sawtooth** | arXiv:2601.16032 |
| 20 | sm_120 microarchitecture: no wgmma/tcgen05/TMEM, 15.88 cyc/mma, fp32-acc full rate | <https://zartbot.github.io/micro_arch/nvidia/sm_120/> |
| 21 | mma.sync ablation ladder on sm_120: swizzle, cp.async, 2-stage, 64×64 warp tile | `waynehacking8/blackwell-tensorcore-kernels` `results/mma_ablation.md` |
| 22 | GB10 / GH200 / GB200 unified-memory placement microbenchmarks | arXiv:2610.20354 |
| 23 | L2 persistence API, set-aside limit, hitRatio semantics | CUDA Programming Guide §4.15 |
