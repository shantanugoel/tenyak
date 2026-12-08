# Measured performance — tenyak-engine on Qwen4-35B-A3B

Hardware: NVIDIA GB10 (sm_121), 48 SMs, 24 MB L2, 121.6 GiB unified memory, no swap.
Copy bandwidth 223 GB/s, read bandwidth 235 GB/s (measured).
All numbers are **warm** (second pass), single process, GPU uncontended,
unless the row says otherwise. A cold first forward streams 67.7 GiB of weights
from disk; never compare a cold run against a warm one.

Reproduce:

```bash
export PATH=/usr/local/cuda-13.0/bin:$PATH
export TENYAK_KERNEL_DIR=$PWD/kernels
cargo build --release --workspace
```

Measurement tooling, all of which exists to keep a number honest:

* `tools/gpu [--exclusive] <cmd>` — the GPU lease. One GPU, one memory pool;
  two processes cannot both load the checkpoint, and a timing taken beside
  another process is worthless.
* `tools/coldcache` — evicts the weight page cache with `posix_fadvise(DONTNEED)`.
  Needs no root; this box has no passwordless sudo, so `drop_caches` is out.
* `tools/coldboot` — cold-start measurement, evicting *inside* the exclusive
  lease so nothing can warm the cache while it waits for the GPU.
* `TENYAK_PROFILE=1 TENYAK_GPUPROF=1` — stage profiler. `GPUPROF` synchronises
  the stream at each stage boundary, so it reports real GPU time. Without it a
  profile only sees host launch time, and the host returns from a forward long
  before the GPU has finished — which is how a 73 s prefill looked like 4 s.
* `tools/baseline [fast|real|all]` — the correctness suite, under the lease.

---

## Roadmap batch 0 measurements (2026-12-06, branch `roadmap/batch0-measure`)

Three measurements taken to settle open questions before kernel work. Issues
#37 and #42.

### FP8 decode GEMV bandwidth — `docs/BACKLOG.md`'s "160-200 GB/s" is not reproducible

`docs/BACKLOG.md` ("FP8 follow-ups") states `k_moed_up_fp8` / `k_moed_down_fp8`
*"reach ~160-200 GB/s standalone"*, which would make widening their 8-byte
`uint2` loads (#22) worth ~1.5-2 ms/token. `moefp8check` says otherwise.

`moefp8check` now reports achieved GB/s alongside the times. The read set is the
number of **distinct** experts in the first T rows of `idx_all`, counted
directly — `idx_all` comes from `Rng(5)` so it is deterministic, and the
expectation `E*(1-(1-k/E)^T)` would overstate the real read set by 1.8% at T=4
and 3.0% at T=16. Three runs, `tools/gpu`, exclusive:

| T | distinct experts | BF16 ms | BF16 GB/s | FP8 ms | FP8 GB/s |
|---|---|---|---|---|---|
| 1 | 8 | 0.242-0.254 | 223.4-234.2 | 0.143-0.152 | 206.8-220.8 |
| **4** | 30 | 0.836-0.857 | 227.7-233.3 | 0.450-0.469 | **214.5-223.8** |
| **16** | 99 | 2.746-2.759 | 228.0-229.1 | 1.425-1.448 | **219.4-222.9** |

`moefp8check` prints the distinct-expert count next to each row, so the column is
reproducible from the tool's own output.

**FP8 runs at 207-224 GB/s against BF16's 223-234 GB/s — a 3-6% gap, not
20-30%.** Read T=4 and T=16, not T=1: at T=1 the shared expert is 20% of FP8
bytes and this harness cannot observe whether it is DRAM- or L2-served. If it
is L2-served, T=1 FP8 routed-only is 25.166 MB / (0.143..0.152 ms) =
**165.6-176.0 GB/s**, which *is* inside BACKLOG's band.

These timings need no effort to make them cold: at T=1 the read set is 31.5 MB
(FP8) / 56.6 MB (BF16), both over the 24 MiB L2, and every weight load is
`__ldcs` (evict-first) — `ld_stream16` for bf16
(`kernels/tenyak_moe.cu:1299`) and `ld_stream8` for fp8 (`:1515`).

**#22's payoff:** the FP8 expert traffic is 1.0066 GB/token. At T=16's 220 GB/s
that is 4.58 ms against 4.32 ms at 233 GB/s — **0.26 ms/token**. At T=1's low
end (206.8 GB/s) it is 4.87 ms, so the gap is **up to 0.55 ms/token**. Either way
it is 0.8-1.7% of a 32 ms step, not the 1.5-2 ms the issue assumed. Note the
0.26 ms figure assumes widening the loads would bring FP8 to **parity** with
BF16's 233 GB/s; that is an assumption, not a measurement.

Two caveats on what this refutes. `docs/BACKLOG.md` says "**standalone**" and
`moefp8check` times the up/down **pair** fused, so this refutes the figure for
the pair, not per kernel; a 2/3-1/3 up/down split at 200/280 GB/s still averages
221. And `moedcheck` has no per-kernel timing, so the 160-200 figure has no
reproducible origin anywhere in the repo.

### Decode stage profiles at B=1 / 4 / 32 on real text

`TENYAK_PROFILE=1 TENYAK_GPUPROF=1 tools/gpu --exclusive ./target/release/ctxbench
models/qwen4-35b-a3b --slots N --len 4096 --chunk 4096 --decode 64 --repeat 2
--prompt refdata/prompts/prompt-16k.txt`, pass 2, **BF16 checkpoint**
(`models/qwen4-35b-a3b` has no `quantization_config` and `experts.gate_up_proj`
is `[256,1024,2048]` BF16), dense KV.

**`--prompt` is not optional.** Without it `ctxbench.rs:64-81` prefills every
slot with a synthetic id stream `((slot*7919 + step*31 + 5) % (vocab-1))`, whose
routing is not representative — an earlier run without it under-measured MoE by
14% (86.4 vs 100.9 ms/call at B=32).

`ms/call` is the profiler's label (`crates/tenyak-engine/src/profile.rs:171`) and
means **one decode step with all 40 layers summed**, not one kernel call.

| stage | B=1 | B=4 | B=32 |
|---|---|---|---|
| **moe** | **10.758 (32.1%)** | **29.387 (51.5%)** | **100.871 (57.9%)** |
| deltanet | 9.716 (29.0%) | 11.993 (21.0%) | 32.967 (18.9%) |
| hyper-conn | 3.698 (11.0%) | 4.970 (8.7%) | 7.233 (4.2%) |
| lm_head | 4.308 (12.9%) | 4.245 (7.4%) | 4.596 (2.6%) |
| other | 3.052 (9.1%) | 3.330 (5.8%) | 17.831 (10.2%) |
| qsa attention | 0.545 (1.6%) | 1.515 (2.7%) | 6.720 (3.9%) |
| qsa indexer | 0.543 (1.6%) | 0.695 (1.2%) | 2.735 (1.6%) |
| hc-post | 0.648 (1.9%) | 0.659 (1.2%) | 0.873 (0.5%) |
| ngram upload | 0.218 (0.7%) | 0.245 (0.4%) | 0.371 (0.2%) |
| unattributed | 0.000 | 0.000 | 0.000 |
| **WALL** | **33.486** | **57.039** | **174.196** |

Aggregate: B=1 29.6 tok/s, B=4 68.7 tok/s, B=32 174.1 tok/s. Those imply
33.78 / 58.22 / 183.8 ms steps against WALL 33.486 / 57.039 / 174.196 — a
constant **~0.30 ms/slot of unprofiled overhead** outside the stage profile
(host argmax over `slots x 248,320` f32 logits, `ctxbench.rs:173-186`). Do not
read 32 / 174.196 = 183.7 tok/s as a contradiction.

`other` is `Stage::Other` (`profile.rs:94`) — the QSA dense projections
(`q/k/v/index_qk`, `o_proj`), `final_hc`, `embed`, `ple_host`, and the logits
D2H + `bf16_to_f32`. `unattributed` is a *separate* bucket and is 0.000 here.

**MoE grows from 32% of a 1-stream step to 58% at B=32** — that is the target for
#31's narrow tile at T=17..255.

**Open discrepancy, unresolved — and there are two candidate explanations.** A
uniform router at T=32 touches `256*(1-(248/256)^32)` = **163.31** distinct
experts (note `k=8`, so the base is `248/256`, not `255/256`): 41.10 GB routed
+ 0.25 GB shared = 41.35 GB = **177.5 ms** at 233 GB/s. Measured is 100.871 ms,
i.e. **409.9 GB/s — 1.74x the 235 GB/s read roof**, so the real read set must be
smaller than uniform predicts.

**Resolved by #44** (`routercount`, below): the router touches **56.1 distinct
experts/layer** on `ctxbench`'s windows of one prompt and **64.0** on independent
prompts, not 163. That puts the stage at 14.1 GB / 100.871 ms = **140 GB/s, 60%
of the roof** — a legitimate inefficiency, not an impossibility. It is mostly
real router skew; the windows-of-one-prompt artifact accounts for ~14% of the
gap. `moefp8check` draws indices uniformly, so it *over*-states expert traffic
relative to real routing.

This profile is **not** evidence about #22's kernels: at `--slots 32` the MoE
stage runs the **grouped** kernel, while `k_moed_up_fp8`/`k_moed_down_fp8` are
the T<=16 decode path (`forward.rs:51-53`, `docs/DESIGN.md` §2.2).

### Narrow MoE tile for T=17..255 (issue #31)

The fused `moe_decode` path covers T <= 16 and the pipelined 128-row kernel
starts at T >= 256, so every call in 17..255 ran on the 64-row tile. At those
sizes each expert holds well under one routed pair, so the tile is almost
entirely padding. `TY_BM_NARROW_MAX_T` was 8, leaving 9..255 on the wide tile;
it is now 255, and `TENYAK_MOE_NARROW_MAX_T` A/Bs it.

`ctxbench --prompt refdata/prompts/prompt-16k.txt --len 4096 --decode 32
--repeat 2`, `TENYAK_PROFILE=1 TENYAK_GPUPROF=1`, pass 2:

| streams | BM=64 (old default) | BM=16 (new default) | |
|---|---|---|---|
| 32 | 177.7 tok/s | **191.1** | **+7.5%** |
| 64 | 249.7 tok/s | **252.1** | +1.0% |
| 128 | 273.9 tok/s | **326.6** | **+19.2%** |

MoE stage at B=32: 97.998 -> 95.835 ms/call; WALL 170.504 -> 157.864.

**The +7.5% is not attributable to the MoE stage alone.** MoE improved 2.2%
while WALL improved 7.4% — 10.5 of the 12.6 ms is outside the MoE stage, which
`profile.rs:34-35` defines as the router plus both grouped GEMMs. Treat the
headline as an end-to-end measurement of the tile change, not as a MoE-stage
figure.

The unpipelined narrow kernel (BM=16, the smallest height `mma.m16n8k16`
accepts) wins because the padding it removes costs more than the pipelining it
gives up.

**Bit-identical, and verified on the path that changed.** The accumulation order
over K is independent of BM/BN (all three kernels walk K ascending in 16-wide
steps inside BK=64 tiles with one fp32 accumulator per output and no split-K)
and `k_moe_combine` sums pairs in fixed `j` order. An earlier version of this
note cited `detcheck --t 400`, which is **vacuous**: at T=400 `pipe` is true
(`pipe_min_t` = 256) so both builds take the 128-row pipelined kernel. The real
checks are at the sizes that reach the narrow tile:

* `detcheck --t 200 --cmp` against a `TENYAK_MOE_NARROW_MAX_T=8` reference:
  `cross-process: identical`
* `detcheck --t 32 --cmp` (the B=32 case): `cross-process: identical`
* `moecheck --t 200`: PASS

**A latent bug this exposed:** `ty_moe_workspace_bytes` sized tiles with
`ty_moe_max_tiles` = `ceil(P/64)+E`, but a BM=16 call needs `ceil(P/16)+E`. For
E=256, K=8, T=129..255 that is one extra 256-byte slot per tile array (768 B),
so an exactly-sized workspace made `ty_moe_experts_ex` return -1 —
`moecheck --t 200` panicked. Fixed by sizing for the larger of the two.

**FP8 does not benefit.** `ty_moe_experts_fp8` hard-codes `BM = TP_BM` (128), so
the FP8 checkpoint keeps 128-row padding at T=17..255. That is a performance
asymmetry only — all paths are bit-identical on the dequantised weights and
nothing assumes the tiles match.

Note `ctxbench` sizes the workspace at `slots x chunk` (`ctxbench.rs:55`), so a
large `--slots` needs a small `--chunk` or the workspace alone OOMs the box.

### O_DIRECT for the n-gram table: frees nothing, costs 6.5% (#42 follow-up)

The premise: the 38.15 GiB table is `mmap`'d and the page cache holds whatever
rows were touched, so it looks like the box spends ~20 GiB caching rows it may
never read again. `TENYAK_NGRAM_DIRECT=1` reads the rows with `O_DIRECT` instead,
which populates no page cache at all. The read path is implemented and
**byte-identical** (0 mismatches over 2000 rows against the `mmap` path).

`O_DIRECT` needs a 512-byte aligned offset and length, and a 256-byte row can
start up to 511 bytes into a block, so each read takes two blocks. `ngdirect`
measures the floor with `io_uring` (the whole batch in flight, no thread spawn):

| | ms/call at 16 rows |
|---|---|
| `pread` + page cache, cold | 0.154 |
| `pread` + page cache, warm | 0.014 |
| `O_DIRECT` + `io_uring` qd=16 | **0.123** |

So `io_uring` is genuinely better than the thread fan-out on the cold path. But
end to end it does not matter, and the memory premise is wrong:

| | peak `Cached` | decode, 4 x 32k |
|---|---|---|
| page cache (default) | 18.7 GiB | **65.2 tok/s** |
| `TENYAK_NGRAM_DIRECT=1` | **18.5 GiB** | 61.1 tok/s |

**Peak page cache is essentially identical, and the reason is specific:** the
gather is not the only thing populating it. Prefill calls
`prefault_ngram_rows` (`MADV_WILLNEED`, `store.rs:1985`), which pulls the rows
into the page cache regardless of how the gather later reads them. So
`O_DIRECT` on the gather alone frees nothing.

An earlier version of this note tested `free(1)`'s **used**, which excludes
`buff/cache` by construction and therefore cannot distinguish "the kernel
reclaimed" from "the cache was never large" — a tautology. `/proc/meminfo`
`Cached` is the metric that answers the question, and it says the same thing for
a concrete reason rather than a definitional one.

The page cache is also reclaimable: `free(1)`'s "available" counts it, so it
never takes memory anything else needs. `O_DIRECT` costs **6.5%** of decode
throughput and buys nothing.

The mechanism is kept behind `TENYAK_NGRAM_DIRECT=1` (off by default) because it
is correct and a future box with a different memory hierarchy might behave
differently — but on GB10 it is a clean negative, and the hot-row cache in front
of it would not change the conclusion, since there is no memory to win back.

### The FP8 drafter only pays at 1-2 streams

At 4 streams the draft is `m * b` = 4 x 8 = **32 rows**, past `skinny_gemm_fp8`'s
M <= 8, so it falls back to bf16 — and at M=32 the GEMM is no longer
weight-bandwidth bound anyway, because the weights amortise over more rows.

`multibench` on 4 prompts (write/code/explain/math), `--decode 128`, pass 2:

| | tok/s total | draft ms |
|---|---|---|
| bf16 drafter | 95.46 / 95.70 (mean 95.58) | — |
| FP8 drafter | 95.34 / 95.37 (mean 95.36) | 4.44 |

**No benefit at 4 streams** — the 8.0% at 1 stream is the whole win. A wider FP8
GEMM (M <= 32) would be needed to carry it to 4 streams, and the arithmetic says
there is little to carry: at M=32 the drafter's 0.49 GiB of weights amortise to
~15 MB/row, so it is no longer bandwidth-bound.

### The 16-row verify cap does not bind at 4 slots (#26)

Same run: 57 steps, 363 drafts, 332 accepted. That is 332/57/4 = **1.46 accepted
per stream per step**, so rows = 4 x 2.46 = **9.8 against a cap of 16**.

#26's `k_skinny` redesign (`R*M` must fit in a warp, so M=32 at `RB=2` is 64 > 32
lanes) would therefore buy nothing at the shipped 4-slot configuration. It only
matters at 17-31 live sequences, where multi-sequence speculation is switched off
entirely.

### FP8 drafter wired: 3.1% faster, no acceptance loss

`TENYAK_DFLASH_FP8=1` quantises the drafter's GEMM projections to E4M3 at load
(one per-tensor scale each) and routes them through `skinny_gemm_fp8`. The norms,
the conv base kernels and the 242 MiB of selector codebooks stay bf16 — they are
read once or are not GEMMs.

`schedbench --prompt write.ids --len 4096 --decode 128`, DFlash2, three runs:

| | ms/token | accepted |
|---|---|---|
| bf16 drafter | 19.69 / 20.67 / 20.68 (mean 20.35) | 78 (1.625/step) |
| **FP8 drafter** | 19.74 / 19.73 / 19.68 (mean **19.72**) | **80 (1.739/step)** |

**3.1% faster with no acceptance loss** — acceptance actually moved up slightly,
which is draft-sampling noise rather than a real improvement, but it rules out
the failure mode that mattered. Token-identity holds: `schedbench --cmp` reports
`identical to tmp/d40_plain.txt over 64 tokens`, because the verify always
scores the full vocabulary with the target's own logits and a draft can only
lose acceptance, never change what is committed.

Quantising the **trunk's** 64k `lm_head` draft slice as well (0.268 GB of the
3.82 ms draft, built lazily on the first FP8 draft) completes it:

| | ms/token | accepted |
|---|---|---|
| bf16 drafter | 20.66 / 20.71 / 20.73 (mean 20.70) | 78 (1.625/step) |
| **FP8 drafter + head slice** | 19.08 / 19.03 / 19.06 (mean **19.06**) | **78 (1.625/step)** |

**8.0% faster with acceptance identical**, which is what a correct quantiser
should give. An earlier version reported 10.4% and acceptance *rising* to 80 —
that was an artifact of a broken `e4m3_rn` (subnormals decoded 2x high, the
smallest normals collapsed to zero), so the drafter was proposing different
tokens and the comparison was confounded. Token-identity holds either way:
`schedbench --cmp` reports `identical to tmp/d40_plain.txt over 64 tokens`.

### FP8 at 128k (#24)

`ctxbench --slots 1 --len 131072 --chunk 16384 --decode 8 --repeat 2
--prompt refdata/prompts/prompt-16k.txt`, pass 2:

| | prefill | decode |
|---|---|---|
| BF16 | 26.79 s (4,893 tok/s) | 35.28 ms/token |
| **FP8** | 26.94 s (4,865 tok/s) | **33.16 ms/token** |

**Decode is 6.0% faster; prefill is unchanged.** The prefill result looks wrong
next to the stage profile — FP8's MoE is **2.1x faster** (1010.4 ms/call against
BF16's 2156.3) — but the MoE is only 30.6% of a 3300 ms FP8 prefill chunk, and
the rest (dense GEMMs, GDN, QSA attention, hyper-connections) is BF16 in both
checkpoints. So halving the expert bytes does not move prefill at 128k; it moves
decode, where the expert traffic is a larger share.

The indexer is unchanged at 250.1 ms/call (it reads bf16 pooled keys in both).

### FP8 skinny GEMM: 1.88-1.93x at the drafter's shapes (#36)

The DFlash2 drafter runs at M <= 8, where its GEMMs go through `k_skinny` (not
cuBLASLt) and are weight-bandwidth bound: `docs/BACKLOG.md` §0.3 measures the
draft at 3.82 ms for 0.79 GB, i.e. 228 GB/s, the DRAM roof. So halving the
weight bytes is the whole win, and the activation side can stay bf16 because it
is tiny at M <= 8.

`k_skinny_fp8` reads E4M3 weights (8 B/lane) with a per-tensor scale instead of
bf16 (16 B/lane) and runs the same fmaf chain. The FP8 helpers moved to
`kernels/tenyak_fp8.cuh` so the MoE and skinny paths share one definition, and
the dequantisation rounds to bf16 first — `bf16(f32(q) * s)`, exactly what
transformers' `Fp8Dequantize` produces — which is what makes the path
bit-identical to the BF16 kernel on the dequantised weights.

`skinnyfp8` measures it (L2 is 24 MiB, so the large shapes are DRAM-bound):

| n x k | bf16 bytes | bf16 | fp8 | speedup |
|---|---|---|---|---|
| 6144 x 2048 | 24.0 MiB (L2-resident) | 0.0527 ms @ 478 GB/s | 0.0267 ms @ 471 GB/s | 1.97x |
| 24576 x 2048 | 96.0 MiB | 0.4285 ms @ **234.9** GB/s | 0.2222 ms @ 226.5 GB/s | **1.93x** |
| 65536 x 2048 | 256.0 MiB | 1.1427 ms @ **234.9** GB/s | 0.6090 ms @ 220.4 GB/s | **1.88x** |

Both hit the DRAM roof at the large shapes and the speedup is exactly the byte
ratio. **Bit-identical: 0 of 49152 outputs differ** against the BF16 kernel run
on the dequantised weights.

`n=65536, k=2048` is precisely the 64k `lm_head` draft slice, so quantising it
alone saves **0.53 ms** of the 3.82 ms draft. The drafter's five layers add
~0.49 GiB of GEMM weights, another ~1.0 ms. Together that is ~1.5 ms of an
11.78 ms DFlash2 step, **~13%**.

Not yet wired: the drafter still runs its GEMMs in bf16.

### Prefill MoE tile height: 128 is right (#29)

#29's re-scoped MoE item proposed that at T=16384 each expert holds ~512 routed
pairs, so a 128-row tile is 4 full tiles and the Poisson spread in the counts
leaves ~12.5% padded rows; a 64-row tile halves the padding but doubles the
tiles. `TENYAK_MOE_PIPE_BM` A/Bs it.

`ctxbench --slots 1 --len 32768 --chunk 16384 --decode 8 --repeat 2`, pass 2:

| pipe tile | prefill |
|---|---|
| **BM=128 (default)** | **5,469 tok/s** |
| BM=64 | 4,788 tok/s |

**BM=64 is 12.4% slower.** The padding it removes costs less than the extra
tiles cost: the pipelined kernel's cost is dominated by weight traffic, which
does not shrink with a narrower tile. The default stays at 128.

### The low-memory regime: the page cache still wins

The measurement above was at 82 GiB used with 39 GiB free, where the page cache
costs nothing because it sits in idle memory. The interesting regime is when KV
+ weights + workspace leave almost nothing. Constructed with a real KV pool
rather than a synthetic hog:

**8 slots x 128k** — KV 22.7 GiB + weights 67.7 + workspace 3.5 + prefix pool
1.1 + drafter 1.2 = 96.2 GiB, and the n-gram working set is **64 GiB** against
**14.4 GiB** available. The cache cannot hold a fifth of what is being read.

| | peak used | min available | decode |
|---|---|---|---|
| page cache (default) | 107.3 GiB | 14.4 GiB | **84.6 tok/s** |
| `TENYAK_NGRAM_DIRECT=1` | 107.4 GiB | 14.3 GiB | 81.9 tok/s |

**The unbounded page cache still wins, by 3.3%, with peak used identical.**

That is the whole answer. The kernel page cache *is* an adaptive hot-row cache:
it keeps whatever fits, LRU-evicts under pressure, and gets a partial hit rate
(here ~22%) for free. `O_DIRECT` gets 0% hits — every read is a full NVMe round
trip — so it is strictly worse unless the page cache is actively harmful. It is
not, on a single-process unified-memory box: peak used is identical because
`free(1)`'s "available" counts `buff/cache` as reclaimable and the kernel hands
it back on demand.

A **bounded user-space hot cache** would land between the two — the same ~22%
hit rate as the kernel's, but with a fixed budget. It would not beat the kernel
page cache here; it would only match it while adding a metadata structure and a
tuning knob.

### Draft-token n-gram prefetch: a net loss at this granularity

Every verify row's n-gram rows are known before the forward starts, so
`Engine::prefetch_ngram` (which exists and is used for prefill chunks) could ask
for those pages while the trunk computes, turning the gather's page faults into
waits on I/O already in flight.

Measured at a cold table, `schedbench --prompt write.ids --len 4096
--decode 128`, DFlash2, three runs each after `tools/coldcache`:

| | ms/token | mean |
|---|---|---|
| no prefetch | 20.41 / 19.66 / 19.70 | **19.92** |
| draft prefetch | 20.62 / 20.66 / 20.69 | **20.66** |

**3.7% worse.** `prefault_ngram_rows` spawns a `thread::scope` and allocates a
128-entry `shard_base` Vec per call, then issues one `madvise` per row. For a
speculative step that is ~144 syscalls to hide a **0.154 ms** gather — the
overhead is larger than the thing it hides.

Reverted. The idea is sound but needs a cheaper prefetch path (no spawn, no
allocation, one batched `madvise` over the page ranges) before it can pay. Note
the gather is already only 0.154 ms after #34's fan-out fix, so the headroom it
is competing for is small.

### CPU affinity and the CUDA sync policy (#39)

The engine thread sits at 100% of one core while the other 19 idle, which looks
like a bug. It is not: `cudaSetDeviceFlags` is never called, so the default
`cudaDeviceScheduleAuto` **spins**, and the thread is spinning on
`cudaStreamSynchronize` (`forward.rs:1422`). That is what keeps the launch queue
full.

**Blocking sync costs ~2%.** B=32, three runs each, no GPUPROF:

| policy | tok/s | mean |
|---|---|---|
| blocking sync | 190.2 / 191.2 / 188.0 | **189.8** |
| spin (default) | 193.1 / 193.8 / 193.8 | **193.6** |

So the policy is left alone; `TENYAK_CUDA_BLOCK=1` opts into the power saving.

**Affinity makes no difference.** The host is 10x Cortex-X925 (3.9 GHz, CPUs
5-9 and 15-19) + 10x Cortex-A725, and nothing in the repo sets `sched_setaffinity`.
Pinning the engine to the fast cores:

| affinity | tok/s |
|---|---|
| none | 193.8 / 193.3 |
| `taskset -c 5-9,15-19` | 193.9 / 193.8 |

The scheduler already places the thread well. Nothing to do.

### n-gram gather fan-out: a net loss when the table is warm (#34)

`gather_ngram_rows` fanned out with `ngram_gather_threads().min(rows.len() / 64).max(1)`,
so a decode token (16 rows) gathers on **one** thread.

**Three measurements, and the last one wins:**

1. The first report said 3.976 -> 0.154 ms/call (25.8x). That was an
   order-dependent artefact: the divisor was swept inside one process without
   evicting the page cache between settings, so the first setting paid whatever
   was still cold and the later ones did not.
2. Re-measured with `tools/coldcache` before **every** run, divisor 8 is 1.38x
   faster cold (3.687 -> 2.679 ms/call at 16 rows) and identical at 512 rows
   (both divisors clamp to 8 threads).
3. **But the table is warm in normal operation**, and there the fan-out is a
   net loss: at 1 stream, divisor 8 costs **2.5% of decode** (33.53 vs 32.65
   ms/token at 8k, 34.09 vs 33.19 at 64k), because spawning a `thread::scope`
   for 16 rows costs more than the reads.

A per-call coldness probe (time one row, fan out if it faulted) measured worse
than either fixed rule — 34.7 ms/token — so the simple rule wins.

**The divisor stays at 64.** `TENYAK_NGRAM_MIN_ROWS_PER_THREAD=8` is there for a
workload whose table genuinely does not fit in page cache; at 4 x 172032 the
working set is ~26.3 GiB against ~24.3 GiB of headroom, so that case is real,
but it is not the common one.

**Methodology note:** any cold-read measurement must evict the page cache before
*each* setting, not once before a sweep.

### CPU affinity and the CUDA sync policy (#39)

The engine thread sits at 100% of one core while the other 19 idle, which looks
like a bug. It is not: `cudaSetDeviceFlags` is never called, so the default
`cudaDeviceScheduleAuto` **spins**, and the thread is spinning on
`cudaStreamSynchronize` (`forward.rs:1422`). That is what keeps the launch queue
full.

**Blocking sync costs ~2%.** B=32, three runs each, no GPUPROF:

| policy | tok/s | mean |
|---|---|---|
| blocking sync | 190.2 / 191.2 / 188.0 | **189.8** |
| spin (default) | 193.1 / 193.8 / 193.8 | **193.6** |

So the policy is left alone; `TENYAK_CUDA_BLOCK=1` opts into the power saving.

**Affinity makes no difference.** The host is 10x Cortex-X925 (3.9 GHz, CPUs
5-9 and 15-19) + 10x Cortex-A725, and nothing in the repo sets `sched_setaffinity`.
Pinning the engine to the fast cores:

| affinity | tok/s |
|---|---|
| none | 193.8 / 193.3 |
| `taskset -c 5-9,15-19` | 193.9 / 193.8 |

The scheduler already places the thread well. Nothing to do.

### n-gram gather fan-out: 1.38x, not 25.8x (#34) — corrected

`gather_ngram_rows` fanned out with `ngram_gather_threads().min(rows.len() / 64).max(1)`,
so a decode token (16 rows) gathered on **one** thread. The divisor is now 8
(`TENYAK_NGRAM_MIN_ROWS_PER_THREAD` A/Bs it).

**The first measurement of this was wrong and is corrected here.** It reported
3.976 -> 0.154 ms/call (25.8x) at 16 rows and 22.994 -> 0.612 ms (37.6x) at 512
rows, by sweeping the divisor inside one process without evicting the page cache
between settings. That makes the result order-dependent: the first setting pays
whatever is still cold and the later ones do not.

Re-measured with `tools/coldcache` before **every** run:

| rows | divisor 64 (old) | divisor 8 (new) | |
|---|---|---|---|
| **16** (a decode token) | 3.684 / 3.680 / 3.697 (mean 3.687 ms) | 2.700 / 2.724 / 2.614 (mean **2.679**) | **1.38x** |
| 512 | 21.904 / 24.219 (mean 23.06 ms) | 23.359 / 23.491 (mean 23.43) | none |

At 16 rows the divisor takes the gather from 1 thread to 2, and the win is only
1.38x because the `thread::scope` spawn eats most of a 2x parallelism gain. At
512 rows **both divisors clamp to 8 threads** (`min(8, 512/64) = min(8, 512/8) = 8`),
so there is nothing to win and the 37.6x was pure measurement artefact.

The change is still correct and worth keeping — 1.38x on a cold decode-token
gather, bit-identical (`detcheck --t 200 --cmp` reports `cross-process:
identical`, it is a pure copy). But the headline number was inflated by ~19x.

**Methodology note for the next agent:** any measurement of a cold-read path must
evict the page cache before *each* setting, not once before a sweep.

### CPU affinity and the CUDA sync policy (#39)

The engine thread sits at 100% of one core while the other 19 idle, which looks
like a bug. It is not: `cudaSetDeviceFlags` is never called, so the default
`cudaDeviceScheduleAuto` **spins**, and the thread is spinning on
`cudaStreamSynchronize` (`forward.rs:1422`). That is what keeps the launch queue
full.

**Blocking sync costs ~2%.** B=32, three runs each, no GPUPROF:

| policy | tok/s | mean |
|---|---|---|
| blocking sync | 190.2 / 191.2 / 188.0 | **189.8** |
| spin (default) | 193.1 / 193.8 / 193.8 | **193.6** |

So the policy is left alone; `TENYAK_CUDA_BLOCK=1` opts into the power saving.

**Affinity makes no difference.** The host is 10x Cortex-X925 (3.9 GHz, CPUs
5-9 and 15-19) + 10x Cortex-A725, and nothing in the repo sets `sched_setaffinity`.
Pinning the engine to the fast cores:

| affinity | tok/s |
|---|---|
| none | 193.8 / 193.3 |
| `taskset -c 5-9,15-19` | 193.9 / 193.8 |

The scheduler already places the thread well. Nothing to do.

### n-gram gather fan-out: 25.8x on a cold table (#34)

`gather_ngram_rows` fanned out with `ngram_gather_threads().min(rows.len() / 64).max(1)`,
so a decode token (16 rows) gathered on **one** thread. `docs/DESIGN.md` §3.0
measured 3.93 ms/token there against 0.71 ms on eight.

**`ctxbench` cannot show this**: pass 1 re-warms every row pass 2 reads, so the
cold cost is invisible by construction. `crates/tenyak-model/src/bin/gathertiming.rs`
picks fresh random rows each iteration instead.

| case | divisor 64 (old) | divisor 8 (new) | |
|---|---|---|---|
| 16 rows, cold | 3.976 ms/call | **0.154** | **25.8x** |
| 16 rows, warm | 1.213 ms/call | **0.082** | 14.8x |
| 512 rows, cold | 22.994 ms/call | **0.612** | 37.6x |

8 is the best of 1/2/4/8/64: below it the `thread::scope` spawn starts to cost
more than the extra parallelism buys. `TENYAK_NGRAM_MIN_ROWS_PER_THREAD` A/Bs it.

This needs no persistent pool — the spawn cost is already absorbed at divisor 8.
It is a pure copy, so output is unchanged (`detcheck --t 200 --cmp` reports
`cross-process: identical`).

### Real prose touches 13.47 distinct n-gram rows per token, not 16 (#42)

`rowcount` runs the checkpoint's own `NgramHasher` over a real token stream and
counts the distinct row ids:

| text | tokens | row accesses | distinct rows | rows/token |
|---|---|---|---|---|
| `essay.ids` | 7,000 | 112,000 | 94,267 | **13.47** |
| `longdoc.ids` | 7,047 | 112,752 | 94,954 | **13.47** |

**16 rows/token is wrong by 1.19x** — real prose repeats n-grams, so ~16% of a
token's row accesses hit a row an earlier token already touched. That is the
token-level repetition the working-set model omitted.

It does not close the whole gap. The measured real-prose page footprint was 0.39
GiB for 13,879 tokens (102,236 pages), where 13.47 rows/token predicts
186,935 pages = 0.71 GiB — still **1.8x** off. So the occupancy model in
`docs/BENCH.md` over-predicts real-prose residency by ~1.8x even after
accounting for repetition, and the remainder is unexplained.

Practical consequence: the crossover table's "not binding below ~495k distinct
tokens" is **conservative** — real prose reaches the same footprint at a lower
token count than the model says, so the n-gram table is less of a constraint
than the table suggests.

### FP8 at 1M (#24)

`TENYAK_PROFILE=1 TENYAK_GPUPROF=1`, 64 chunks of 16384, prefill stage profile:

| stage | s | share | ms/call |
|---|---|---|---|
| **qsa indexer** | **188.871** | **47.6%** | **2951.1** |
| moe | 70.139 | 17.7% | 1095.9 |
| deltanet | 57.075 | 14.4% | 891.8 |
| qsa attention | 30.720 | 7.7% | 480.0 |
| hyper-conn | 20.058 | 5.1% | 313.4 |
| hc-post | 13.934 | 3.5% | 217.7 |
| other | 12.677 | 3.2% | 198.1 |
| ngram upload | 2.823 | 0.7% | 44.1 |
| **WALL** | **396.605** | 100% | 6197.0 |

**The indexer is 47.6% of prefill at 1M** — nearly half. At 512k it was 30.0%,
at 128k 9.5%. The cross-check: 1M mean chunk 395.3/64 = 6176.6 ms minus
2 x 1423.9 (avg visible groups double) = 3328.8 ms non-indexer, against 512k's
4751 - 1423.9 = 3327.1 ms — a 0.05% match from independent runs. (The first
chunk's non-indexer is 3032 - 44.5 = 2987 ms, so the non-indexer stages do drift
~11% with context; "the indexer is 51% of the context-dependent growth" is
accurate to about +-10%.)


`ctxbench --slots 1 --len 1048576 --chunk 16384 --decode 32 --repeat 2`, pass 2:

| | |
|---|---|
| prefill | 395.3 s (2,652.6 tok/s, 0.377 ms/token) |
| decode | **43.86 ms/token** (22.8 tok/s) |
| chunk growth | 3032 -> 9117 ms, **3.01x** over the context |
| memory | planned 82.7 GiB of 121.7, 39.0 GiB headroom |

Decode at 1M is 43.86 ms/token against 32.07 at 8k. **The cause is not
bandwidth.** `max_groups` at 1M is 262,145, so the indexer's key set is
67.1 MB/layer = 671 MB per decode step = **2.9 ms** at 233 GB/s — the doc
already records that as "~5x of headroom", i.e. not bandwidth-bound. The
structural cause is that `k_qsa_select` launches `dim3(T)` (`tenyak_qsa.cu:1742`),
so at decode that is **one block** for a 1.05 MB working set: a single SM doing
the work of 48.

The QSA attention itself is *not* context-dependent — `idx_width = 2048 + 3` is
fixed (`workspace.rs:114`), so the attention budget does not grow.

The memory plan leaves 39.0 GiB of headroom against a 19.07 GiB n-gram table, so
the table fits in page cache at 1M on the FP8 checkpoint — which the BF16
checkpoint cannot do (67.7 GiB of weights against a 38.15 GiB table).

### The QSA indexer is 30% of prefill at 512k — #33 was closed on the wrong context

FP8 at 512k, `TENYAK_GPUPROF=1`, 32 chunks of 16384:

| stage | ms/call | share |
|---|---|---|
| **qsa indexer** | **1423.9** | **30.0%** |
| moe | 1200.5 | 25.3% |
| deltanet | 896.5 | 18.9% |
| qsa attention | 440.8 | 9.3% |
| hyper-conn | 317.1 | 6.7% |
| hc-post | 219.9 | 4.6% |
| other | 203.5 | 4.3% |

**The indexer is the single largest prefill stage at 512k.** At 128k it was 9.5%,
which is what #33 was closed on — the 3.9 s/chunk figure the issue quoted was
right, and my 128k measurement was simply the wrong context to judge it at.

The 1M run confirms it from the outside: FP8 at 1M prefills 1,048,576 tokens in
395.3 s (2,652.6 tok/s), and **the chunk time grows 3032 -> 9117 ms, 3.01x over
the context**. The 1M stage profile measures the cause directly rather than
inferring it: **the indexer is 47.6% of prefill at 1M** (2951.1 ms/call),
against 30.0% at 512k and 9.5% at 128k. The cross-check: 1M mean chunk
395.3/64 = 6176.6 ms minus 2 x 1423.9 (avg visible groups double) = 3328.8 ms
non-indexer, against 512k's 4751 - 1423.9 = 3327.1 ms — a 0.05% match from
independent runs.

### The corrected attribution (6 passes, average visible groups)

The first version of this model was wrong in three ways, and the errors partly
cancelled: it used `max_groups` where the kernels only touch
`cg = (pos + 1) / compress_ratio` (`tenyak_qsa.cu:1184-1185` for the select,
`:1116` for the scorer's `g < c0`), it counted 4 passes where there are **6**
(1 write at `:1116`, 3 histogram passes at `:1199`, a tie-count read at `:1249`
and a collect read at `:1256`), and it mixed GiB with GB.

Corrected, at 512k over a 32-chunk run (mean visible groups 65,536, half of
131,073):

| term | GB/chunk |
|---|---|
| scores, 6 passes x avg_cg | 257.7 |
| pooled-key scan `(T/64 blocks) x cg x 256 B` = `T*cg*4` (`:916`, `:998`) | 42.9 |
| **total** | **300.6** |

That predicts 1,279 ms against a measured 1,423.9 ms. The **conclusion survives**
— the indexer is traffic-bound, not FLOP-bound — but "predicts the measurement to
within 4%" did not, and neither did the "explains it at both contexts" heading
(0.73 at 128k is a 37% over-prediction). With two data points and three free
parameters the original fit was unfalsifiable.

**The model's slope is also wrong.** It scales 4.00x from 128k to 512k where the
measurement scales **5.66x** (251.4 -> 1423.9 ms). The likeliest source of the
superlinearity is the pooled-key scan: at 128k the 8.4 MB key set fits the
24 MiB L2, at 512k's 33.5 MB it does not. That term is context-dependent and is
**not** removed by slab-streaming.

### The FLOP count was wrong by 4x

`16384 x 131073 x 4 x 128 x 2` is **2.199e12**, not 5.5e11 — so 21.3 ms at
103 TFLOP/s, i.e. the scorer runs at 15.4 TFLOP/s, **6.7x off peak** (13x at
avg_cg), not 26x. And 142 ms is the *whole* indexer, not the scorer's share, so
even that is an unfair denominator.

### What slab-streaming actually removes: ~42%

With the corrected model (6 passes + pooled keys, avg_cg):

| term | GB/chunk |
|---|---|
| current | 30.06 |
| slab-4096: scores written once + read once | 8.59 |
| + merge (running top-512 read+write per slab) | 4.43 |
| + pooled keys (unchanged) | 4.29 |
| **total** | **17.31** |

**42%, not the ~78% or ~50% earlier drafts claimed.** The pooled-key scan is
untouched, and the merge's own traffic is not free.

### The tie-break decides a selection for **0.01-0.02%** of rows, not every one (#33)

`k_qsa_select`'s tie-break is traversal-order (`(warp, lane, iteration)`), not
lowest-index. Whether that matters depends on how often more groups tie at the
threshold than the tie-break takes.

**The first measurement of this was wrong.** It counted `need > 0`, which is a
tautology: the radix search maintains `above < k_sel`, so `need = k_sel - above >= 1`
for every row with `k_sel > 0`, by construction. The counter therefore reported
100% for a quantity that cannot be anything else. The real metric is
`n_eq > need`, where `n_eq` is the block sum of the per-lane tie counts — more
groups sit at the threshold than the rule takes, so the rule decides which one
survives.

Measured with the corrected counter (`TENYAK_QSA_TIE_COUNT=1`):

| context | rows | `n_eq > need` | mean `n_eq` | mean `need` |
|---|---|---|---|---|
| 8,192 | 81,890 | **8 (0.0098%)** | 1.0002 | 1.0001 |
| 65,536 | 655,330 | **153 (0.0233%)** | 1.0005 | 1.0003 |

**Almost every row has exactly one group at the threshold and takes exactly
one** — the rule has nothing to decide. Only 0.01-0.02% of rows have a genuine
contest.

## So a lowest-index merge is *nearly* free, and exactly free with a fallback

`TENYAK_QSA_TIE_LOWEST=1` switches the collect phase to ascending group order.
`detcheck --t 200` under it is **cross-process identical** to the default — the
affected rows are too rare to show up at T=200, which is consistent with 0.01%.

The exact construction, which needs no re-baselining:

1. Merge per-slab top-512s (the merged 512th key *is* the global threshold) and
   accumulate `n_eq`.
2. For the ~0.02% of rows where `n_eq > need`, re-run today's traversal-order
   select for that row only.

That is **exact by construction** — the merge never decides a tie, and the rows
where a tie is decided get the existing rule. And it keeps the modelled traffic,
because the fallback runs on a handful of rows.

### And a constraint the earlier note got wrong: the tie-break is column-major

The tie set in `k_qsa_select` is chosen in `(warp, lane, iteration)` order
(`:1249-1262`), which is **column-major, not lowest-index** — with `need = 1`,
ties at `lo+1` and `lo+32` select `lo+32`. Scores are ReLU'd (`:1112`), so exact
`0.0` ties are common and a slab merge that assumed lowest-index would select a
**different set**, changing which 2048 positions attention sees. Any slab merge
must reproduce the existing traversal order exactly.

### FP8 at 1M (#24)

`ctxbench --slots 1 --len 1048576 --chunk 16384 --decode 32 --repeat 2`, pass 2:

| | |
|---|---|
| prefill | 395.3 s (2,652.6 tok/s, 0.377 ms/token) |
| decode | **43.86 ms/token** (22.8 tok/s) |
| chunk growth | 3032 -> 9117 ms, **3.01x** over the context |
| memory | planned 82.7 GiB of 121.7, 39.0 GiB headroom |

Decode at 1M is 43.86 ms/token against 32.07 at 8k — the growth is the QSA
attention over a 2048-token budget plus the indexer's pooled-key scan, both
context-dependent. The chunk growth is the indexer's O(chunk x context) scoring
term; see the #33 note above.

The memory plan leaves 39.0 GiB of headroom against a 19.07 GiB n-gram table, so
the table fits in page cache at 1M on the FP8 checkpoint — which the BF16
checkpoint cannot do (67.7 GiB of weights against a 38.15 GiB table).

### The QSA indexer is 30% of prefill at 512k — #33 was closed on the wrong context

FP8 at 512k, `TENYAK_GPUPROF=1`, 32 chunks of 16384:

| stage | ms/call | share |
|---|---|---|
| **qsa indexer** | **1423.9** | **30.0%** |
| moe | 1200.5 | 25.3% |
| deltanet | 896.5 | 18.9% |
| qsa attention | 440.8 | 9.3% |
| hyper-conn | 317.1 | 6.7% |
| hc-post | 219.9 | 4.6% |
| other | 203.5 | 4.3% |

**The indexer is the single largest prefill stage at 512k.** At 128k it was 9.5%,
which is what #33 was closed on — the 3.9 s/chunk figure the issue quoted was
right, and my 128k measurement was simply the wrong context to judge it at.

The 1M run confirms it from the outside: FP8 at 1M prefills 1,048,576 tokens in
395.3 s (2,652.6 tok/s), and **the chunk time grows 3032 -> 9117 ms, 3.01x over
the context**. If every chunk cost the first chunk's 3032 ms the prefill would be
194 s; the measured 395 s means **~51% of the 1M prefill is context-dependent
growth**, which is the indexer's O(chunk x context) term.

### And the scores workspace traffic explains it at both contexts

| context | groups | scores/layer | x4 traffic x10 layers | predicted | measured | ratio |
|---|---|---|---|---|---|---|
| 131,072 | 32,769 | 2.00 GiB | 80.0 GB | 343 ms | 251 ms | 0.73 |
| 524,288 | 131,073 | 8.00 GiB | 320.0 GB | 1,373 ms | 1,424 ms | **1.04** |

**The issue's original premise was right and my close was wrong on attribution as
well as context.** I had argued the indexer's cost was "dominated by the
scoring, not the workspace traffic" — but 16384 queries x 131073 groups x 4
heads x 128 dims x 2 is 5.5e11 FLOP per layer per chunk, which at 100 TFLOP/s is
5.5 ms against a measured 142 ms. The scoring is 26x off peak; the scores
workspace traffic predicts the measurement to within 4%.

So the fix is exactly what #33 said: stop materialising and re-reading
`scores[T][max_groups]`. The select reads the row in **3 histogram passes plus a
collect** (`QSA_HIST_PASSES 3`, `tenyak_qsa.cu:1160`, and the collect at the end
of `k_qsa_select`), so the current traffic is 1 write + 4 reads = 43.0 GB per
layer per chunk at 512k.

Slab-streaming (score a slab, fold it into a running per-query top-512, never
write the full matrix) makes each slab written once and read once by the merge,
plus a read+write of the running top-512 per slab:

| slab size | slabs | slab traffic | merge traffic | total | reduction |
|---|---|---|---|---|---|
| 2,048 | 65 | 17.2 GB | 8.7 GB | 25.9 GB | 39.7% |
| **4,096** | 33 | 17.2 GB | 4.4 GB | 21.6 GB | **49.7%** |
| 16,384 | 9 | 17.2 GB | 1.2 GB | 18.4 GB | 57.2% |

So slab-streaming removes **~50% of the indexer traffic, not the ~78% an earlier
draft of this note claimed** — the merge's own top-512 traffic is not free. At
512k that is the indexer 1423.9 -> ~710 ms and prefill 4751 -> ~4040 ms, so
**~15% of prefill**, and it removes the 8.00 GiB/layer workspace entirely.

#33 is reopened and is the highest-value item on the roadmap.

### #41's gating measurement passes: a concurrent O_DIRECT read costs nothing

The disk-backed prefix store's first question was whether a restore's NVMe reads
would degrade the streams decoding beside it. The bar the design set was "if
decode degrades more than ~2%, rate-limit the reader".

4 streams x 32k decoding, with a concurrent 2 GiB `O_DIRECT` read of a file in
`tmp/` on N threads:

| concurrent read | tok/s aggregate (3 runs) | mean | vs baseline |
|---|---|---|---|
| none | 65.9 / 65.8 / 65.8 | 65.83 | — |
| 2 threads | 65.9 / 65.9 / 65.7 | 65.83 | **0.0%** |
| 3 threads | 66.1 / 65.8 / 65.7 | 65.87 | **0.0%** |
| 8 threads | 65.7 / 65.7 / 65.8 | 65.73 | **-0.2%** |

**No degradation at any thread count**, so the reader does not need rate-limiting
and the "or the whole idea is capped at short conversations" escape hatch does
not apply.

The reason is that the two paths do not contend: the GPU reads weights and KV
from the unified LPDDR5x, while an `O_DIRECT` read goes NVMe -> memory. The
n-gram table's page cache and the resident weights are already there, so a
restore's disk traffic runs beside the decode rather than through it.

### W8A8 FP8-MMA would raise a ceiling the MoE prefill is not touching (#23)

`TENYAK_PROFILE=1 TENYAK_GPUPROF=1 ctxbench --len 32768 --chunk 16384`, pass 2,
MoE stage per call:

| checkpoint | ms/call | TFLOP/s (peak 103) | GB/s (roof 235) |
|---|---|---|---|
| BF16 | 11.070 | 15.3 | 29.9 |
| FP8 (W8A16, dequantise to bf16 smem) | 6.903 | 32.7 | 31.9 |

**Neither compute- nor bandwidth-bound in either case** — the stage is
pipeline/latency bound. W8A8 would double the mma ceiling to ~206 TFLOP/s, and
the kernel runs at 15-33, so there is no ceiling to raise.

The FP8 checkpoint already delivers the win W8A8 was meant to: **1.6x on the MoE
stage** (11.070 -> 6.903 ms), from halving the expert bytes alone, with the mma
still bf16. W8A8 would add activation quantisation — the only accuracy cost on
the roadmap — for a ceiling that is not binding.

### KLD's negative controls: catches a gross fault, misses subtle ones (#20)

`nllcheck` gained `--kld-save` / `--kld-cmp`. The negative controls are
deliberately-broken KV quantisers, injected at compile time with
`TENYAK_NVCC_FLAGS=-DTENYAK_KVQ_FAULT=n` (`kernels/tenyak_kvq.cuh`):

| build | mean KLD | p99 KLD |
|---|---|---|
| **floor** (clean fp8 KV) | **2.97e-2** | 2.96e-1 |
| fault 1: fp8 clipped at half range | 3.11e-2 | 3.29e-1 |
| fault 2: row scale stored 1.1x too large | 3.02e-2 | 2.95e-1 |
| fault 3: nvfp4 without block scales | **1.32e0** | **6.13e0** |

**KLD catches fault 3 decisively — 44x the floor — and misses faults 1 and 2.**
The half-range clip is only +5% over the floor and the 1.1x scale is inside
noise.

So KLD is a real improvement on argmax agreement plus a mean-NLL shift, but it
is **not** a substitute for `kvqcheck`'s bit-exact reference on a host
evaluation. Those two catch faults 1 and 2 exactly; KLD catches the class of
error that changes the output distribution grossly, which is what a lossy
*format* would do, not what a mis-scaled quantiser would.

That is the honest boundary: **KLD gates a format change, `kvqcheck` gates a
quantiser bug.** A W8A8 expert GEMM (#23) is a format change, so KLD is the right
gate for it; a scale bug in an existing format is `kvqcheck`'s job.

### KLD in `nllcheck` (#20)

Argmax agreement plus a mean-NLL shift is coarse enough that known-bad builds
pass it (half-range-clipped FP8 and block-scaleless NVFP4 both do), so anything
lossy needs a distribution-level metric. `nllcheck` now has
`--kld-save F` / `--kld-cmp F`.

Exact KLD needs both runs' full 248320-wide rows, so the reference file stores
the top-`--kld-k` (default 256) log-probabilities and the log-sum-exp of every
`--kld-stride`-th (default 8) position, and the comparison run evaluates **its
own** logits at the reference's saved indices. The candidate side is therefore
exact over that set; the truncation is only on the reference's tail, and the
captured mass is printed so it is visible rather than implied.

On `refdata/prompts/essay.ids`, 6144 positions, 768 sampled:

| comparison | mean KLD | p99 KLD |
|---|---|---|
| noise floor (same build, chunk 1024 vs 2048) | **2.75e-2** | **2.40e-1** |
| fast paths off vs on (a real path difference) | 2.86e-2 | 3.64e-1 |

Mean captured mass 0.987367 — **~1.3% of the probability mass lies outside the
top-256**, so the metric is a slight underestimate. Raise `--kld-k` for a tighter
bound at the cost of a larger reference file.

**The floor is ~2.8e-2 mean / 2.4e-1 p99.** A lossy format must sit inside that
to be accepted.

### Large-T fast paths sit inside the engine's own noise floor (#21)

`forwardcheck` on the real checkpoint opens only the 48-row golden, so the
large-T fast paths -- tensor-core QSA (T>=64), pipelined MoE grouped GEMM
(T>=256), fused hyper-connections (T>=512) and `TENYAK_GDN_CHUNK2` -- had no
measured agreement against anything. `docs/WORKING.md` records 84-91% argmax
agreement against HF on `essay.ids` against a 92.4% chunk-size floor, which
could not separate a real kernel bug from benign bf16 + router-tie noise.

The issue's original plan was an HF-vs-HF control, but its two proposed knobs do
not exist: the manifest pins `attn_implementation=sdpa` and
`experts_implementation=eager`, and HF does not chunk. The control that actually
isolates a large-T kernel is **tenyak-vs-tenyak with the fast paths off**, which
`nllcheck` already supports. All four at 6144 positions on
`refdata/prompts/essay.ids`:

| comparison | argmax agree | mean NLL shift | mean \|dNLL\| |
|---|---|---|---|
| fast paths ON vs all four OFF (chunk 2048) | 5672/6144 = **92.32%** | +3.93e-3 | 1.485e-1 |
| noise floor: same build, chunk 1024 vs 2048 | 5661/6144 = **92.14%** | -1.25e-3 | 1.494e-1 |

Reference (all four off): mean NLL 2.081954 (ppl 8.0201).

**The large-T fast paths are indistinguishable from the engine's own
chunk-size noise floor** -- 92.32% against 92.14%, and mean |dNLL| 1.485e-1
against 1.494e-1. No large-T discrepancy is hiding in a kernel.

This is what unblocks batch 3 (#29, #33), which change exactly those paths.

### ISO gating experiment — co-residency buys ~5%, not 10-20% (issue #32)

`docs/RESEARCH-2.md` §2.3 designs two-stream intra-sequence overlap for prefill
and specifies a 30-minute gating experiment that had never been run: launch the
MoE grouped GEMM and the GDN chunk kernel on two streams with independent inputs
and time the pair. Its stated prerequisite, `TENYAK_GDN_CHUNK=32` (49 KiB of
shared memory, so GDN can co-reside), has landed, so the question is live.
`crates/tenyak-cuda/src/bin/isogate.rs` runs it at the model's shapes (256
experts top-8, hidden 2048, intermediate 512; GDN 16/32 heads, 128/128 dims).

| T | chunk | MoE alone | GDN alone | both | sum | overlap |
|---|---|---|---|---|---|---|
| 16384 | **32** | 19.283 | 11.287 | 28.952 | 30.570 | **5.3%** |
| 16384 | 64 | 19.315 | 18.633 | 36.093 | 37.949 | 4.9% |
| 8192 | 32 | 12.324 | 5.778 | 17.189 | 18.102 | 5.0% |
| 32768 | 32 | 35.180 | 22.815 | 55.407 | 57.994 | 4.5% |

**4.5-5.3% across four configurations, not the 10-20% the design assumed.** The
prerequisite did matter — GDN at chunk 32 is 11.3 ms against 18.6 ms at chunk 64.

**But the diagnosis in the first write-up was wrong.** It said "the SM scheduler
is not interleaving the two kernels". In fact the two kernels **cannot co-reside
on one SM at all**: the pipelined MoE launch requests `tp_smem_bytes(128)` =
99,328 B of shared memory, GDN at C=32 takes 49 KiB, and the SM has 100 KiB —
146 KiB cannot fit. `docs/RESEARCH-2.md`'s prerequisite ("GDN < ~63 KiB or the
kernels cannot co-reside") was written against the old ~36 KiB grouped kernel
and is **not met** by today's pipelined one. So the 5% is inter-SM partitioning,
not scheduler interleaving.

That makes the negative *safer* (the measured overlap is an upper bound — the
harness allows cross-iteration overlap and syncs only outside the timed region)
but it means the experiment did not test what it was meant to. Dropping the MoE
kernel to 2 stages would cut its shared memory enough to make co-residency
possible, and would be the cheap way to re-test.

Recorded as a clean negative: ISO is not worth building at this overlap, and the
reason is shared-memory capacity, not scheduling.

### `cudaMalloc` allocation granularity (issue #43's second half)

Issue #43 proposed slab-allocating the 847 warmable tensors that are <= 2 MiB
(0.3397 GiB of real bytes, of 1338 warmable tensors totalling 67.694 GiB).
`crates/tenyak-cuda/src/bin/allocgran.rs` measures what `cudaMalloc` costs, via
`/proc/meminfo` MemAvailable (GB10 has one unified pool and tenyak-cuda has no
`cudaMemGetInfo` binding). It warms the CUDA context first and sweeps `n`, so
the fixed cost is separable from the marginal one.

**Read the "waste" column, not the "marginal" one.** The marginal figure is the
total cost of the extra allocations *including the bytes requested*, so reading
it as overhead is wrong — that mistake produced two opposite wrong answers in
a row ("~320 KiB/alloc" from an unwarmed context, then "roughly twice the
request" from the marginal column).

| bytes/alloc | n | ideal | measured | **waste** | per-alloc overhead |
|---|---|---|---|---|---|
| 512 KiB | 847 | 423.5 MiB | 432.9 MiB | **9.4 MiB** | **~11.6 KB** |
| 512 KiB | 8470 | 4235.0 MiB | 4365.6 MiB | 130.6 MiB | ~16.2 KB |
| 4 KiB | 847 | 3.3 MiB | 3.9 MiB | **0.6 MiB** | ~0.8 KB |
| 4 KiB | 8470 | 33.1 MiB | 37.3 MiB | 4.2 MiB | ~0.5 KB |

**The real per-allocation overhead is ~0.5-16 KB, so a slab would save ~9-13 MiB
— not 0.26 GiB, not 0.34 GiB, and not 1.3 GiB.** #43's slab half is not worth
its risk: it would touch the weight-promotion path every tensor goes through for
~13 MiB. Recorded so the next agent does not re-derive a wrong figure a third
time.

Caveat on the method: a 4 KiB marginal of 2,711 B is *below* the request, which
is impossible for a real allocator, so the fixed term varies with `n` and the
sweep does not separate fixed from marginal as cleanly as it should.

### n-gram page-cache residency (#42)

`tmp/incore_ngram.py`: `mmap` + `mincore` over the 128 n-gram shard tensors.
Reads no data, touches no GPU. The table is 160,003,584 rows x 256 B = 38.15 GiB
= 10,000,224 pages. A token reads 16 rows; each head owns a disjoint ~10M-row
range (`ngram.rs:68-84`), so a token touches **16.0 disjoint shards**, not 15.1.
And 0 of 128 shard tensors have 256-byte-aligned file offsets, so 1/16 of rows
straddle a page boundary — **~1.0625 pages/row, ~17.0 pages/token**.

Each point below was taken from a **cold** cache (`tools/coldcache`, which evicts
the n-gram shards too) with a freshly started engine, so they are independent:

| workload | tokens | measured | model (straddle-corrected) |
|---|---|---|---|
| 4 x 21.6k **synthetic** distinct prompts | 86,722 | **4.62 GiB** | 5.23 GiB (88.4%) |
| 4 x 3.4k **real prose** distinct prompts | 13,879 | **0.39 GiB** | 0.89 GiB (43.8%) |

**Model:** occupancy- and straddle-corrected,
`pages = 10,000,224 * (1 - exp(-16N*1.0625/10,000,224))`.

The synthetic corpus (`tmp/mkcorpus.py`, uniform over 1,436 words) has 98.1%
unique word bigrams; `essay.txt` has 83.9%. Since 8 of the 16 hash heads are
2-grams (`ple.rs:138-146`), real Zipfian text has a smaller working set than the
synthetic probe — 43.8% of the model, against 88.4% for synthetic. **Treat the
synthetic number as a per-token upper bound**; both saturate at the table size by
~437k tokens, so it is not an upper bound on the *saturated* working set.

**The real-prose shortfall is only partly explained — do not close #42 on this.**
The hash is over **token ids**, not words: `essay.ids` is 74.0% unique token
bigrams and 94.4% unique trigrams, so repetition accounts for only
`8*0.26 + 8*0.056` = ~2.5 of the 9.4-page shortfall (~27%). Measured is
0.39 GiB / 13,879 tokens = **7.6 pages/token against the model's 17.0**. A ~1.9x
gap remains unexplained and needs its own investigation.

**Crossover** (occupancy- and straddle-corrected, in GiB throughout):

| free page cache | crossover at |
|---|---|
| **21.7 GiB (this config)** | **~495k distinct tokens** |
| 20.0 GiB | ~437k distinct tokens |
| 11.8 GiB | ~218k distinct tokens |
| 5.0 GiB | ~83k distinct tokens |

At the shipped config the cache is **not binding below ~495k distinct tokens and
is binding at the configured maximum**: 4 streams at `--max-len 172032` = 688,128
tokens, which the model puts at **26.3 GiB of the 38.15 GiB table (69%)**.
Residency cannot exceed the table's own size, so it saturates rather than
exhausting it — but the working set is 1.21x the free cache, and the margin is
thin. The cost is bounded: LRU evicts random pages, so it asymptotes at the cold
3.93 ms/token rather than growing. Note 3.93 ms/token is the right figure for
1-4 stream plain decode because `store.rs:1861` sets
`threads = (rows/64).max(1)` — one thread at T<=4; prefill and speculative
verify run multi-threaded and see 0.71 ms/token.

This is the gate for #40, #43 and #41. **#38 is fixed** (commit on this branch):
`memplan` now itemises everything `forward.rs` allocates outside `Workspace`,
and its numbers reproduce the server's own startup log. In GiB throughout:

| item | GiB |
|---|---|
| weights (incl. vision 0.83 and the MTP head 1.60) | 67.69 |
| state (trunk KV + pooled indexer keys + recurrent) | 13.78 |
| **MTP head KV rows** (was omitted) | **1.35** |
| prefix store | 8.00 |
| workspace | 3.54 |
| **QSA indexer score workspace** (was omitted) | **2.64** |
| **MoE grouped-GEMM scratch** (was omitted) | **0.75** |
| **GDN chunk pre-pass** (was omitted) | **0.27** |
| **n-gram pinned staging** (was omitted) | **0.06** |
| prefix snapshot pool (16 x 71.9 MiB) | 1.12 |
| **DFlash2 drafter** (was omitted) | **0.74** |
| **total** | **100.0** |
| **free of 121.7 GiB** | **21.7** |

`13.78 + 1.35 = 15.13 GiB` of state, which is exactly what the server reports.
Before the fix `memplan` planned **94.1 GiB** and claimed **27.6 GiB** of
headroom; the true figures are 100.0 and 21.7.

`memplan --slots 4 --len 524288` now reports **127.8 GiB planned, 0.0 headroom**
(it used to report 111.0 / 10.7 under different flags). `--slots 2 --len 1048576`
reports 136.7 GiB, over by 15.1. Both now print `*** DOES NOT FIT ***` rather
than clamping to `headroom 0.0`. `4 x 262144` plans 102.4 GiB with 19.3 GiB free.

The remaining gap to a measured process total is the CUDA context, allocator
fragmentation and the cuBLASLt workspace — `memplan` now says so explicitly
rather than implying its total is the process total.

## FP8 checkpoint

`Qwen/Qwen4-35B-A3B-FP8` (2026-12-06, on top of 3112042). Measured by
`tools/gate` (`fp8` stage and the `fp8_*` perf metrics), next to the same
gate's BF16 numbers from the same build; the BF16 column is that build's full
gate run, every metric within tolerance of `bench/baseline.json`.

| | BF16 | FP8 | how |
|---|---|---|---|
| resident weights | 67.7 GiB | **37.0 GiB** | trunk routed experts in FP8 30.0 GiB, everything else 7.0 GiB |
| n-gram table (page cache) | 38.15 GiB | **19.07 GiB** | E4M3 rows, one per-tensor scale |
| decode 8k, ms/token | 32.15 | **27.61** | `ctxbench --len 8192 --chunk 8192 --decode 256 --repeat 2 --wait-resident`, pass 2, `TENYAK_SPEC_K=0` |
| decode 64k, ms/token | 33.04 | **28.58** | same, `--len 65536 --chunk 16384` |
| prefill 8k, tok/s | 5,385 | 5,512 | same run |
| prefill 64k, tok/s | 5,311 | 5,267 | same run |
| multibench 1x plain / MTP / DFlash2, tok/s | 31.6 / 42.7 / 46.7 | **36.8 / 51.9 / 64.0** | `multibench --decode 256`, gate sets |
| multibench 2x plain / MTP / DFlash2, tok/s total | 48.4 / 64.5 / 74.3 | **60.6 / 82.5 / 91.5** | |
| multibench 4x plain / MTP / DFlash2, tok/s total | 68.2 / 77.4 / 81.2 | **92.7 / 103.4 / 103.5** | |
| cold: first token / fully resident, s | 2.41 / 8.05 | **2.35 / 5.08** | `tools/coldcache` then `ctxbench --len 8 --wait-resident` |
| warm (holder) first token, s | 1.47 | **1.14** | `tenyak-hold` running |

Speculative output (MTP and DFlash2, 1/2/4 streams) is token-for-token
identical to plain FP8 output; plain FP8 output is pinned in
`bench/ref/fp8_multi-*`.

**Quality** (`nllcheck`, `refdata/prompts/essay.ids`, 6144 positions, against
BF16 with 2048-row chunks):

| | argmax agreement | mean NLL shift | mean \|ΔNLL\| |
|---|---|---|---|
| BF16, 1024-row chunks (the noise floor) | 92.7% | −0.0052 | 0.142 |
| FP8, 2048-row chunks | 91.1% | −0.0066 | 0.168 |

**Kernels** (`moefp8check`, real shapes, synthetic weights; bitwise equal to the
BF16 kernels on the dequantised weights at every size):

| | BF16 | FP8 |
|---|---|---|
| `moe_decode`, T = 1 / 4 / 16 | 0.243 / 0.851 / 2.786 ms | 0.143 / 0.462 / 1.444 ms |
| grouped experts T = 64 / 512 / 4096 | 6.20 / 7.45 / 9.67 ms | 3.42 / 4.08 / 6.94 ms |

At T = 4096 the gate_up / down passes are 5.60 / 3.12 ms (BF16) against
3.73 / 2.32 ms (FP8), so a 16384-row prefill chunk is still mostly bound by the
dense GEMMs and the BF16 tensor-core math: FP8 prefill is about BF16's.
Decode is where the halved expert bytes show (−4.5 ms/token, 40 layers).

## Quantised KV cache

`--kv-cache-dtype fp8 | nvfp4` (2026-12-06, on top of fd27c93; design in
`docs/DESIGN.md` §5.7). BF16 weights; the KV format is the only difference.

**Memory** (`memplan --slots 4 --len 524288 --tokens 8192 --kv-cache-dtype T`;
per token: the 10 QSA layers' K and V rows, the MTP head's, and 640 B of bf16
pooled indexer keys; 35.7 GiB for state after weights, workspaces and the prefix pool):

| | row (2 heads × 256) | KiB/token (trunk / + MTP head) | tokens/GiB | × bf16 | streams at 128k / 512k / 1M | 4 × 512k planned (of 121.7 GiB) |
|---|---|---|---|---|---|---|
| bf16 | 1024 B | 20.62 / 22.69 | 46,218 | 1.00× | 12 / 3 / 1 | **129.2 GiB, over by 7.5** |
| fp8 | 528 B | 10.94 / 12.03 | 87,154 | **1.89×** | 33 / 8 / 4 | 92.5 GiB, 29.1 headroom |
| nvfp4 | 304 B | 6.56 / 7.22 | 145,257 | **3.14×** | 54 / 14 / 7 | 83.8 GiB, 37.9 headroom |

The same ratio holds for `--kv-cache-gb`: the pool's pages are counted in
bytes of quantised rows.

**Quality** (`nllcheck --decode N`: the last N positions fed one token per
call, so the decode kernels are measured too; against bf16 KV with 2048-row
chunks, next to bf16 with 1024-row chunks, the noise floor):

| | essay, 6144 positions: argmax agreement / mean NLL shift / mean \|ΔNLL\| | its last 256, decoded: agreement | War and Peace, 131072 positions | its last 512, decoded |
|---|---|---|---|---|
| bf16, 1024-row chunks (floor) | 92.6% / −0.0045 / 0.142 | 241/256 | 90.3% / +0.0015 / 0.212 | 474/512 |
| fp8 | 92.6% / −0.0038 / 0.153 | 242/256 | 90.0% / +0.0023 / 0.218 | 480/512 |
| nvfp4 | 90.9% / −0.0008 / 0.175 | 239/256 | 88.3% / +0.0029 / 0.256 | 464/512 |

War and Peace (Gutenberg #2600, the first 131,072 tokens) by context
window, argmax agreement / mean \|ΔNLL\|:

| | 0–8k | 8k–32k | 32k–64k | 64k–128k | last 512, decoded |
|---|---|---|---|---|---|
| bf16, 1024-row chunks | 94.9% / 0.164 | 89.5% / 0.275 | 88.6% / 0.242 | 90.8% / 0.179 | 92.6% / 0.146 |
| fp8 | 94.1% / 0.180 | 89.3% / 0.282 | 88.5% / 0.247 | 90.6% / 0.184 | 93.8% / 0.144 |
| nvfp4 | 93.3% / 0.206 | 87.4% / 0.332 | 86.5% / 0.289 | 88.9% / 0.217 | 90.6% / 0.182 |

fp8 is inside the floor everywhere. nvfp4 is about 2 points of argmax
agreement below it at every length and adds about 0.04 to mean \|ΔNLL\|, with
no growth over the context; it passes the FP8 checkpoint's bar (3 points,
shift at most twice the floor's or 0.01) on both texts, by 1.0–1.3 points.
It is shipped as experimental. The bound is coarse: one-off builds with
fp8 row scales stored 1.1× too large, fp8 clipped at half its range, and nvfp4
without block scales still pass it (90.0%, 92.3%, 90.5% on the essay); 1.5×
scales fail it (76.8%, shift +0.100). Bugs of the first kind are `kvqcheck`'s
job (bit-exact against a host reference). SQNR (`kvqcheck`, random K/V of the real
shape): fp8 32.0 dB, nvfp4 20.0 dB (the phase-1 kernels measured 20.4 dB on
real K).

**Speed** (`TENYAK_SPEC_K=0 ctxbench --decode 256`, holder running; one
stream: `--repeat 2`, pass 2, chunk 8192 at 8k and 16384 beyond; 4 streams
at 64k / 128k: one pass):

| | bf16 | fp8 | nvfp4 |
|---|---|---|---|
| prefill 8k / 64k / 128k, tok/s | 5,388 / 5,296 / 4,956 | 5,406 / 5,285 / 4,917 | 5,326 / 5,157 / 4,793 |
| decode 8k / 64k / 128k, ms/token | 32.17 / 33.09 / 34.08 | 32.04 / 32.98 / 33.81 | 32.05 / 33.11 / 33.84 |
| 4 streams: prefill 8k, tok/s | 6,126 | 6,170 | 6,083 |
| 4 streams: decode 8k / 64k / 128k, ms/step | 55.41 / 56.60 / 55.55 | 52.56 / 53.59 / 55.53 | 53.16 / 54.42 / 57.61 |
| multibench 4x plain / MTP, tok/s total | 68.1 / 77.3 | 68.1 / 78.2 | 67.6 / 80.2 |
| multibench 1x MTP, tok/s | 43.1 | 43.4 | 42.0 |

Speed is bf16's within noise: decode reads at most 2051 KV positions per
query (the indexer budget), and the indexer, which scores every pooled
group, still reads bf16 keys. nvfp4's prefill is 1–3% slower (dequantising a
4-bit tile on CUDA cores in the tensor-core kernel). The case for both is
capacity. (4 streams × 64k / 128k prefill is left out: a single pass,
3–6× slower than the one-stream rate for every format, and faster the
smaller the KV, which is memory pressure, not the format's cost.)

Speculative output (MTP and DFlash2, `schedcheck --spec-only`, multibench 2x
and 4x) is token-for-token identical to plain output under each format, and
`prefixcheck`, `forkcheck` and `kvpoolcheck` pass under each on the real
checkpoint.

## Current numbers (2026-12-05, commit d4f7821+)

Everything after this section is **history**: it was measured on older builds and
is kept for the reasoning, not the figures. Where a later section contradicts
this one, this one is right.

All rows: BF16 weights and activations, 1 stream, warm, `tools/gpu --exclusive`,
no `GPUPROF` (headline numbers are not taken with stage syncs).

### Decode

| context | ms/token | tok/s | how |
|---|---|---|---|
| 8,192 | **31.9** | 31.4 | `ctxbench --len 8192 --chunk 8192 --decode 32 --repeat 2 --wait-resident`, pass 2 |
| 32,768 | **32.2** | 31.0 | same, `--len 32768 --chunk 16384` |
| 65,536 | **32.9** | 30.4 | same, `--len 65536 --chunk 16384` |
| 131,072 | **33.9** | 29.5 | same, `--len 131072 --chunk 16384` |

The floor is the weight read: routed experts 2.01 GB + GDN 2.02 + `lm_head`
1.02 + hyper-connections 0.69 + QSA 0.57 + shared expert 0.25 = **6.6 GB/token,
28.3 ms at 233 GB/s**. Decode is at **1.13× its floor**. Under PDL the small
kernels (norms, router, conv, GDN recurrence, combine) run underneath the next
GEMV's weight prefetch, which is why removing one no longer moves the number:
measure a decode change with `TENYAK_PDL=0` (`tools/prof/decprof`) to see its
standalone cost, and with PDL on to see whether it matters.

### Decode, 4 concurrent streams (plain)

| context | total tok/s | per stream | ms/step | prefill (4 × len) |
|---|---|---|---|---|
| 8,192 | **72.9** | 18.2 | 54.9 | 5,837 tok/s |
| 32,768 | **82.2** | 20.5 | 48.7 | 5,555 tok/s |
| 65,536 | **72.9** | 18.2 | 54.9 | 5,339 tok/s |
| 131,072 | **71.6** | 17.9 | 55.9 | 4,982 tok/s |

`ctxbench --slots 4 --len L --chunk 4096 --decode 32|64 --repeat 2
--wait-resident`, pass 2, weights held by `tenyak-hold`. A 4-stream step costs
49–56 ms against 32 ms for one stream: the 4 tokens route to mostly different
experts (up to 32 of 256 per layer instead of 8), so the step reads ~2× the
expert bytes. How much the streams' experts overlap depends on the text, which
is why 32k is faster than 8k here; both reproduce (54.9 / 48.7 / 55.0 ms on
reruns).

### Speculative decoding with several streams

`multibench` (new), the requests submitted together, 256 tokens each, total
decode tok/s from the step where every request has its first token, pass 2,
weights held. Every speculative run is **token-for-token identical** to the
plain run of the same batch (`--cmp`).

| streams (prompts) | plain | MTP | DFlash2 | vs plain |
|---|---|---|---|---|
| 2 (write, code) | 48.8 | **64.8** | **76.3** | 1.33× / 1.56× |
| 3 (explain, math, analyze) | 59.4 | **71.3** | **74.4** | 1.20× / 1.25× |
| 4 (write, code, explain, math) | 67.9 | **81.5** | **87.8** | 1.20× / 1.29× |
| 4 (analyze, zh, 7k doc, write) | 68.8 | **78.1** | **81.6** | 1.13× / 1.19× |
| 4 raw-text continuations at 7–8k context | 69.3 | **76.3** | **74.0** | 1.10× / 1.07× |

Through `tenyak-serve` (4 concurrent chat requests, 256 tokens each, wall
time including prefill and HTTP): plain 60.5, MTP 74.1, DFlash2 84.9 tok/s.

How a step works (`Scheduler::multi_spec_step`, `Engine::spec_verify_multi`):

* **Draft all streams at once.** MTP: one `lm_head` GEMM over every slot's
  last head state (plus, with two streams, a second draft: one head layer
  call for all of them). DFlash2: one drafter forward over `streams × 8`
  rows, each block attending only to its own slot's context ring.
* **Plan the rows.** Each stream's drafts come with cumulative acceptance
  estimates (the MTP head's softmax max; DFlash2's top-16 confidence
  product). A planner adds draft rows best-first while one more row raises
  expected tokens per millisecond under the cost model
  `22.9 + 1.08 × E[distinct experts](rows)` ms, up to 16 rows in all.
  Streams with unlikely drafts verify just their own token.
* **One verify** over every stream's rows. Rollback is per stream but done
  together: the recurrent kernel snapshots each stream's DeltaNet state as
  it loads it, and the replay of the accepted rows' stateful ops runs once
  for all rejected streams.
* **One head sync** for every MTP stream.

Exactness rests on row invariance up to 16 rows: the decode hyper-connection
kernels now take up to 16 rows (`TENYAK_HC_SMALL_MAX_T`, was 8) and the
skinny GEMM up to 16 (`TENYAK_SKINNY_MAX_M`, was 12); `rowinv --t 11/16` on
real text: every logits row bit-identical to a one-row step.

Per 4-stream step (write/code/explain/math): MTP 79.7 ms = verify 74.4 (7
rows) + head sync 2.2 + draft 1.6 + rollback 0.6, 6.5 tokens; DFlash2 89.4
ms = verify 82.5 (9.7 rows) + draft 4.6 + rollback 2.0, 7.8 tokens. The cap
binds for DFlash2 (math drafts 7 certain tokens most steps), and the planner
is not sensitive to its constants (`TENYAK_SPEC_COST` 22.9,0.6 / 0.8 / 1.3:
87.2–88.0 tok/s; scaling the estimates by 0.85 or 0.7: worse).

A multi-stream draft shares one `lm_head` GEMM, so one stream drafting over
the full vocabulary costs everyone (32 rows × 248k columns: 4.6 ms vs 1.2 ms
for the 64k prefix). Streams draft over the prefix unless a quarter of their
recent tokens lie past it (one stream alone: 5%), and chat-template tokens
no longer count toward that share. Single-stream speeds moved slightly up with
the latter (write MTP 23.46 → 22.99 ms/token, DFlash2 21.60 → 21.16).

Arrival timing still matters to the server's output: a request whose prompt
is prefilled in the same call as other streams' decode rows sees those rows
computed by the large-T kernels, which round differently. That is true of
plain batching too (two identical rounds of 4 concurrent requests, plain
decoding, differ at a near-tie in every request), so the guarantee is per
schedule: speculation never changes what that schedule would have produced.

### Speculative decoding (MTP head, k=1) — on by default when DFlash2 is not loaded

`schedbench`, 8k context, the request's own sampler picks each committed token
(output identical to plain decoding):

| prompt | k=1 ms/token | k=0 ms/token | speedup | drafts accepted |
|---|---|---|---|---|
| English prose | **24.17** | 31.95 | **1.32×** | 0.775 / step |
| code | **24.31** | 31.93 | **1.31×** | 0.789 / step |
| Chinese, 431 tokens | 27.71 | 31.69 | 1.14× | 0.595 / step |

A k=1 step costs ~42.6 ms (2-row verify ~38.3 ms + draft + overhead) for
1 + accept tokens. k ≥ 2 is slower on every prompt measured. What turned the
old 0.92× into 1.32×: the rollback is a replay of only the stateful ops on the
accepted rows (not a forward), the GDN state snapshot is taken in-kernel, the
skinny GEMM covers M ≤ 12 so a verify reads each weight once, the fused MoE
path covers T ≤ 16, the draft `lm_head` is restricted to a per-request draft
vocabulary, and the head's fill is off the TTFT path. `TENYAK_SPEC_K=0` turns
it off.

### Speculative decoding with the DFlash2 drafter — opt-in, 1.67× plain

`TENYAK_DFLASH=models/dflash2` (the `RadixArk/Qwen4-35B-A3B-Dflash2`
checkpoint, 0.74 GiB) replaces the MTP head as the drafter: one forward of a
5-layer dense model proposes up to 7 tokens from target hidden states tapped
at layers 20/24/28/32/36 (`docs/RESEARCH-DFLASH2.md`). `schedbench`, 256
generated tokens after a chat-templated prompt (`bench/prompts/*.ids`), greedy,
every run **token-for-token identical to plain decoding** (`--cmp`):

| prompt | plain | MTP k=1 | **DFlash2** (block 8, τ 0.3) | tokens / step | vs plain | vs MTP |
|---|---|---|---|---|---|---|
| write (prose) | 31.49 | 23.46 | **21.60** | 2.24 | 1.46× | 1.09× |
| explain | 31.52 | 24.37 | **21.38** | 2.52 | 1.47× | 1.14× |
| code | 31.52 | 22.71 | **14.97** | 3.75 | 2.11× | 1.52× |
| analyze | 31.54 | 24.32 | **19.77** | 2.52 | 1.60× | 1.23× |
| math | 31.52 | 21.36 | **12.96** | 4.70 | 2.43× | 1.65× |
| Chinese | 31.61 | 24.79 | **20.53** | 2.58 | 1.54× | 1.21× |
| 7k-token document | 31.98 | 23.61 | **21.33** | 2.52 | 1.50× | 1.11× |
| **mean** | 31.60 | 23.52 | **18.93** | | **1.67×** | **1.24×** |

(MTP k=1 for explain/code/analyze/zh/longdoc is from the run before the small
hyper-connection kernel was rewritten; plain moved by ≤ 0.2 ms with it.)

How the step is spent: the draft is ~3.8 ms (5 layers at M ≤ 8, the target
`lm_head` over a 65,536-column draft vocabulary, top-16 + the rank-256
candidate selector); the verify is ~32 ms + **~7.7 ms per extra row** on real
text — distinct tokens route to distinct experts, so a verify row costs most
of a MoE layer's expert reads (`specprobe`'s consecutive token ids share
experts and underestimate this by ~2×). That cost is why the drafter's own
confidence decides how much is verified: the draft is cut where the running
product of the chosen tokens' top-16 softmax probabilities drops below
`TENYAK_DF_TAU` (default 0.3). Untruncated, block 4–5 was best and prose lost
to MTP (write 26.4, analyze 30.0 ms/token); with τ 0.3 block 8 is best
everywhere. τ 0.15–0.5 are within ~1 ms of each other.

**Exactness needed one fix.** Before it, every DFlash run diverged from plain
decoding somewhere (token 3–214) — and so did MTP with k=3. The cause was the
hyper-connection mix: calls of 1–2 rows took the fused small kernels, 3+ rows
the unfused cuBLASLt path, which rounds differently, so a verify of ≥ 3 rows
could flip a near-tie (top-2 logit gaps of 0.125–0.375 at the flips). The
small kernels now take up to 8 rows (`TENYAK_HC_SMALL_MAX_T`, default 8) and
compute every row the same way whatever the row count; `rowinv` checks that
row i of a T-row forward is bit-identical to the i-th of T one-row forwards
(T = 3 and 8: every capture and every logit identical; with the old default
the first difference is `hc.2.mlp_mixed`). The small down kernel was rewritten
for this (one pass, the per-stream RMS taken from `hc_post_stats` instead of
recomputed, no shared copy of the rows — at T ≥ 4 that 64 KB copy had cut it
to one block per SM): T=8 0.097 → 0.051 ms, T=1 0.022 → 0.018 ms
(`hccheck --t N --bench 50`), and plain decoding is bit-identical to before.

### Serving under load: decode next to a prefill, reuse depth, acceptance (issues 14-17)

Measured 2026-12-06 on the BF16 checkpoint with DFlash2, `--slots 4
--max-len 131072` and the serving defaults, through `tenyak-serve` (two
clients: A, a 600-token decode; B, a 31k-token prompt submitted 3 s later).

**Decode next to a prefill.**  A step that carries prefill rows costs ~0.3-0.4 s
whatever it verifies (the call reads every expert), so a decoder in it
advances one token. `TENYAK_DECODE_STEPS=N` runs N steps of the decoders alone
between steps that carry prefill, and those prefill steps carry no decoder
rows: a decode-only step costs ~0.06-0.13 s and, with speculation, commits ~2
tokens each, and every token a decoder commits is then computed in a call of
at most 16 rows, the row-invariant range, whether or not speculation is on
(`schedcheck`, "speculation alongside a prefill"). A prefilling request's own
tokens can still differ between a plain and a speculative run: its chunks are
capped while a decoder is live, and a decoder that finishes sooner under
speculation raises that cap at another offset, which is the dependence on
arrival timing plain batching already has.

| `TENYAK_DECODE_STEPS` | A alone | A while B prefills | B's prefill |
|---|---|---|---|
| 0 (before) | 30.8 tok/s | **2.5 tok/s** (34 tokens in 13.8 s) | 2,262 tok/s |
| **2 (default)** | 29.7 tok/s | **8.4 tok/s** (137 tokens in 16.3 s) | 1,927 tok/s |
| 3 | 31.6 tok/s | **9.9 tok/s** (177 tokens in 17.9 s) | 1,746 tok/s |

The rest of the gap is in `docs/BACKLOG.md` 0.3: verifying a decoder's draft
inside the call that carries the prefill rows.

**Prefix reuse depth under load.**  6 conversations on 4 slots, 3 turns each,
a 12k-token system block shared by 5 of them: every turn resumed at exactly
the system-block boundary (12,360) and the sixth conversation reused nothing,
although each turn's prompt extends its own previous turn. A slot another
request takes keeps only what that request reuses (`docs/DESIGN.md` 5.1);
`/health` `prefix_cache.discards` / `lost_tokens` count it. With
`--prefix-cache-gb 4` the same run resumes at the previous turn's prompt end
every time and TTFT of later turns falls from 9-13 s to 1-2.5 s.

**Draft acceptance is per verified row.**  `draft_n_accepted / draft_n` is not
comparable between requests: a lone stream verifies the block its own
confidence allows (`TENYAK_DF_TAU`), several streams verify only the rows
`plan_rows` admits, and a step that carries prefill rows verifies none. Same
prompt, 400 tokens out, DFlash2:

| | acceptance | drafts / step |
|---|---|---|
| one stream | 52.9% | 2.09 |
| 2 streams | 64-70% | 1.2-1.4 |
| 4 streams | 69-74% | 1.1-1.4 |
| 2 streams + a 30k prefill in flight | 67-73% | 1.1-1.2 |

and by text, one stream, greedy: math 78.6%, code 72.3%, explain 67.0%, write
66.9%, analyze 57.4%, Chinese 57.0%. Context length does not matter: 50.2 /
59.8 / 60.3 / 56.8% at 4k / 30k / 60k / 95k. `timings.draft_rounds` (steps
that verified at least one draft) is what makes the ratio readable per
request.

### Prefill

| context | chunk | tok/s | per chunk |
|---|---|---|---|
| 8,192 | 8,192 | **5,404** (1.52 s) | |
| 32,768 | 16,384 | **5,543** (5.91 s) | |
| 65,536 | 16,384 | **5,347** (12.26 s) | was 4,973 at chunk 8192 |
| 131,072 | 16,384 | **4,981** (26.32 s) | was 4,672 at chunk 8192 |

(`ctxbench --len L --chunk C --decode 32 --repeat 2 --wait-resident`, pass 2,
weights held by `tenyak-hold`.)

**16384 is now the best chunk** and `tenyak-serve`'s default `--row-budget`:
per 8192 tokens the MoE grouped GEMM drops 447 → 362 ms (each expert's weights
are read once per chunk, so a bigger chunk amortises them) and the dense GEMMs
214 → 193 ms; QSA attention grows 103 → 123 ms (a longer causal span per
call). Net 1548 → 1476 ms per 8192 tokens (`TENYAK_PDL=0` profile), +6.6% at
32k (5,413 vs 5,078 tok/s). 32768 is slower again (5,087 vs 5,264 tok/s at
64k). The cost is 1.77 GiB more workspace (3.54 GiB) and ~0.1 s more engine
start; decode is unchanged (32.6 ms either way at 32k over 64 steps — a 4-step
run had suggested otherwise). The per-part table below is from the 8192-row
profile. Where a 8192-row chunk's ~1544 ms goes (`tools/prof/preprof`,
`TENYAK_PDL=0`, 8–16k context):

| part | ms/chunk | against its floor |
|---|---|---|
| MoE grouped GEMMs (gate_up 6.97 + down 4.34 ms/layer) | ~453 | gate_up floor ~5.8, down ~4.3 ms/layer: ~1.15× |
| cuBLAS dense GEMMs (q/k/v/o, GDN in/out, shared expert, `lm_head`) | ~330 | 71–85 TFLOP/s of a 103 TFLOP/s `mma.sync` peak |
| hyper-connections | ~273 | ~1.3× |
| GDN chunked recurrence + prepass | 140 + 38 | fp32 CUDA-core bound; bf16/TF32 tensor cores would lose accuracy, 3xTF32 does not pay |
| QSA (indexer + scorer + attention + prologue) | ~140 | was ~270 |
| MoE combine | 61 | |
| GDN gated norm | 30 | |
| conv, norms, router, rest | ~80 | |

What moved this session, per 8192-row chunk: QSA indexer scoring on tensor
cores (8.08 → 0.82 ms/layer), QSA attention on tensor cores with per-warp
selection compaction (18.0 → 9.45 ms/layer), MoE shared-expert gate and final
add folded into the combine (−28 ms), QSA q prologue and output gate fused
(−27 ms), 8-channel conv kernel (1.78 → 1.31 ms/layer, −14 ms). All
bit-identical except the two tensor-core QSA kernels, which were validated by
self-checks (see `TENYAK_QSA_*_SELFCHECK` in `docs/WORKING.md`): packed vs
unpacked attention differs by 1 ulp in 0.002–0.02% of outputs, and the mma
scorer's selections are no farther from an fp64 exact top-k than the FMA
scorer's (6 vs 8 groups off over ~4000 rows).

### Prefix cache: time to first token of a chat's next turn

| history | cache | turn 1 (cold) | turn 2: +reply +256 new | regenerate turn 2 |
|---|---|---|---|---|
| 8,192 | off | 1,561 ms | 1,595 ms | 1,606 ms |
| 8,192 | on | 1,674 ms | **301 ms** (8,255 of 8,512 cached) | **51 ms** (8,508 of 8,512) |
| 32,000 | off | 6,009 ms | 6,058 ms | 6,027 ms |
| 32,000 | on | 6,304 ms | **330 ms** (32,000 of 32,257) | **54 ms** (32,253 of 32,257) |
| 65,536 | off | 13,100 ms | 13,257 ms | 13,244 ms |
| 65,536 | on | 13,053 ms | **302 ms** (65,599 of 65,856) | **54 ms** (65,852 of 65,856) |

(`prefixbench --history 8192,32000,65536 --reps 2`, best of 2, one slot, row
budget 16384, MTP k=1, under `tools/gpu --exclusive`. The history is
`longdoc.ids` + `essay.ids` cycled, sent as raw tokens; turn 1 answers with
up to 64 tokens, turn 2 is turn 1's prompt + reply + 256 new tokens, then
turn 2 is sent again.) Turn 2 resumes at the live end (prompt + reply but its
last token); at 32,000 the model ended its reply after one token, so that row
resumes at the prompt end. The regenerate resumes 4 tokens before the end and
costs one 4-row call. Turn 2's ~300 ms is the 257 new rows plus the 4-row call
for its own `prompt_len - 4` point.

The cost on a miss is that `prompt_len - 4` point. A cold run with the cache
off whose prefill is split there (`split` in the output) took 1,688 / 6,214 /
13,047 ms against 1,561 / 6,009 / 13,100 ms unsplit: 0 to ~0.2 s, within the
run-to-run spread at 64k. It is more than the 4-row call itself (~60 ms at
32k) because the MTP head fill of the chunk before the split, which otherwise
runs after the first token, now runs before the 4-row call (a 4-row step right
after a 16,380-row chunk took 220 ms in a per-step trace at 32k).

### Prefix cache across slots: a second conversation with the same system prompt

| system prompt | cache | conversation 1 (cold) | conversation 2: same system prompt, another 256-token message |
|---|---|---|---|
| 4,096 | off | 930 ms | 930 ms |
| 4,096 | on | 1,153 ms | **318 ms** (4,096 of 4,352 cached) |
| 16,384 | off | 3,301 ms | 3,328 ms |
| 16,384 | on | 3,292 ms | **325 ms** (16,384 of 16,640) |
| 65,536 | off | 13,243 ms | 13,261 ms |
| 65,536 | on | 13,228 ms | **323 ms** (65,536 of 65,792) |

(`prefixbench --shared 4096,16384,65536 --reps 2`, best of 2, two slots, row
budget 16384, MTP k=1, BF16, under `tools/gpu --exclusive`. The system
prompt is `longdoc.ids` + `essay.ids` cycled, passed with its end as a
message boundary; conversation 2 lands in the empty slot and its system
prompt's rows are copied from conversation 1's slot, 1.35 GB at 64k.)
Conversation 2's ~320 ms is its 256 new rows plus the 4-row call of its own
`prompt_len - 4` point. Conversation 1 pays the boundary's split: 223 ms at
4,096, nothing at 16,384 and 65,536, where the boundary falls on the end of a
16,384-row chunk anyway.

What one split costs a cold prompt (`prefixbench --splitcost
1536,3072,8192,16384,32768 --reps 3`, best of 3, same setup):

| prompt | unsplit | split at 1,024 | split at the middle | split 4 before the end |
|---|---|---|---|---|
| 1,536 | 473 ms | +209 ms | +206 ms | +50 ms |
| 3,072 | 702 ms | +239 ms | +232 ms | +80 ms |
| 8,192 | 1,538 ms | +257 ms | +282 ms | +135 ms |
| 16,384 | 2,894 ms | +230 ms | +333 ms | +217 ms |
| 32,768 | 6,119 ms | +218 ms | **+4 ms** (16,384: a chunk end) | +222 ms |

A split that adds a prefill call costs ~0.2-0.3 s whatever the prompt
length: one more read of every expert, plus the MTP head fill of the call
before it, which now runs ahead of the first token. That is ~1,500 tokens of
prefill at the ~6.5k tokens/s these prompts prefill at, so a message
boundary is a cache point only 2,048+ tokens past the previous one
(`--prefix-min-split`): a hit there saves more than the split cost a miss.
The 4-row tail split is cheaper on short prompts (4 rows touch at most 32
of the 256 experts per layer, but the head fill still moves) and is skipped when a
boundary that is a cache point lies within 2,048 tokens of the end.

### Prefix store: 8 conversations on 4 slots

Engine level (`prefixbench --interleave 8 --slots S [--store-gb G] --history
4096`, under `tools/gpu --exclusive` with the weight holder, BF16, MTP k=1,
row budget 16384, prefill chunk 1024): 8 conversations take turns round
robin, turn 1 is 4,096 tokens of each one's own text, every later turn the
previous prompt, its reply (up to 64 tokens) and 256 new tokens. TTFT mean
(min-max) over the 8, and the prompt tokens reused:

| config | turn 1 | turn 2 (cached of prompt) | turn 3 (cached of prompt) | memory beyond the weights |
|---|---|---|---|---|
| `--slots 4` | 965 ms | 1,067 ms (0 of 35,228) | 1,140 ms (0 of 37,753) | state 700 MiB + snapshot pool 985 MiB |
| `--slots 4`, store 4 GiB | 994 ms | **298 ms** (276-334; 33,172 of 35,228, 8 of 8 from the store) | **293 ms** (35,713 of 37,769) | + store 4 GiB (2,316 MiB held: 8 entries, 24 points) |
| `--slots 4`, store 2 GiB | 963 ms | **295 ms** (8 of 8 from the store) | **290 ms** (8 of 8) | + store 2 GiB (13 entries evicted, none needed again) |
| `--slots 8` (dense) | 962 ms | 290 ms (272-328) | 284 ms | state 1,400 MiB + pool 1,970 MiB |
| `--slots 8`, `TENYAK_KV_CACHE_GB=8` | 978 ms | 291 ms | 286 ms | state 558 MiB + pool 1,970 MiB + KV peak 1,232 MiB |

At 32k (`--history 32768 --turns 2 --store-gb 8`): turn 1 6,371 ms, turn 2
**349 ms** (329-400; 262,431 of 264,487 tokens cached, 8 of 8 from the
store). Without the store turn 2 re-prefills
(~6.5 s). The cached count is each conversation's history up to its live end
(prompt + reply - 1); "dense" here means `max_len` 5k, where 8 dense slots
are cheap; at 128k each dense slot reserves 2.9 GiB.

What a store hit costs over a hit in the conversation's own slot: ~8 ms at
4k (298 vs 290 ms), copying the slot it lands in out (rows ~92 MB and three
61.6 MiB state copies) and the conversation in. Turn 1 pays the copy out
only (stores the slot it takes).

Over HTTP (`tools/gpu --exclusive tools/serve_e2e.py --store-bench`, holder
running, `--max-len 16384`): 8 chats, each turn 1 a ~3.2k-token document and
a question, later turns the chat so far (replies as returned) and a short
follow-up, `max_tokens` 64, thinking off; TTFT is the server's `queue_ms +
prompt_ms`:

| config | turn 1 | turn 2 (cached of prompt) | turn 3 (cached of prompt) |
|---|---|---|---|
| `--slots 4 --prefix-cache-gb 4` | 865 ms | **171 ms** (26,055 of 26,234) | **157 ms** (26,636 of 26,806) |
| `--slots 4` | 827 ms | 893 ms (0 of 26,234) | 896 ms (0 of 26,814) |
| `--slots 8` | 823 ms | 163 ms (26,055 of 26,234) | 151 ms (26,636 of 26,806) |

Every later turn reported `cached_tokens` at least its previous prompt
(here its whole history but the reply's last token: the replies
re-tokenised as sampled). The store's turn 1 was 976 ms in a first run and
865 ms in a second (min 819 ms both times; the first server after the
holder came up is the slowest, whichever it is): the copy out of the slot a
new conversation takes is a few ms. `/health` after the run: 16 store hits
with 52,691 tokens, 21 saves, 12 entries superseded by their next turn, 9
entries / 26 points holding 2.37 of 4 GiB.

### `n > 1`: one prefill, forked

| prompt | n=1 | n=4: first choice / all 4 | 4 requests of n=1 at once: first / all 4 |
|---|---|---|---|
| 4,096 | 901 ms | 871 / 873 ms | 2,719 / 2,719 ms |
| 16,384 | 2,894 ms | 2,913 / 2,916 ms | 2,906 / 11,624 ms |

(`forkcheck models/qwen4-35b-a3b --bench 4096,16384`, best of 3 after a
warm-up, time from submit to first token; tenyak-serve's defaults: row
budget 16384, prefill chunk 1024, MTP k=1, 4 slots; prefix cache off; BF16,
`tools/gpu --exclusive`. The prompt is `longdoc.ids` cycled.) `n: 4` costs
one prefill: the three copies (KV rows, pooled keys, head rows, running
state) and their first tokens, sampled from the prompt's last logits row,
add ~2 ms after the first choice's token, within the run-to-run spread of
the prefill itself. Four separate requests prefill four times: at 4,096 the
four prompts fit one step's row budget and finish together at 3× the time;
at 16,384 they prefill one after another.

### Structured outputs: decode under a grammar

| drafter | streams | no grammar | any text (`start: /(?s:.*)/`) | JSON schema |
|---|---|---|---|---|
| MTP | 1 | 43.6 tok/s (80% accepted) | 43.6 (identical tokens) | 42.7 (75%) |
| MTP | 4 | 89.2 (92%) | 89.0 (identical tokens) | 87.3 (90%) |
| DFlash2 | 1 | 47.0 (64%) | 47.0 (identical tokens) | 45.9 (64%) |
| DFlash2 | 4 | 97.5 (86%) | 96.9 (identical tokens) | 90.3 (78%) |

(`structbench --streams 1,4 --decode 256 --repeat 2`, second run, thinking
off, greedy, every request decoding exactly 256 tokens (`min_tokens`), decode
tok/s summed over the streams after the last prefill; BF16, under
`tools/gpu --exclusive`. The schema is an object holding a list of at least
40 `{name, description}` objects.) The any-text grammar writes the same
tokens as no grammar, so its column is the machinery alone: the helper
thread, a mask per token, applying it to the logits row: within 1%. The
schema column writes different (JSON) text, and part of its gap is the lower
draft acceptance on that text. Masks for this schema average 20-45 µs (5-11 ms
per 256-token request), almost all computed by the helper during the
forward; sampling spent 0.4-2.5 ms per request getting masks, mostly the
later rows of a verify computing their own. A first version that handed
every mask across threads spent 55-100 ms per request waiting on wake-ups
(MTP schema: 42.0 tok/s at 1 stream, 85.0 at 4).

### Logprobs: what asking for them costs

| | plain | with logprobs | extra |
|---|---|---|---|
| prefill 2048 tokens, `prompt_logprobs` 1 / 20 | 535 ms | 746 / 746 ms | +211 ms, 103 µs a prompt token (+39%) |
| prefill 8192 tokens, `prompt_logprobs` 1 / 20 | 2242 ms | 3072 / 3074 ms | +829 ms, 101 µs a prompt token (+37%) |
| decode, `logprobs` with `top_logprobs` 0 / 20 | 22.06 ms/token | 22.31 / 22.40 ms/token | +1.1% / +1.5% |

(`logprobcheck models/qwen4-35b-a3b --bench 2048,8192`, best of 2, BF16,
`tools/gpu --exclusive`. Prefill: one request, 2048-row calls, prefix cache
off. Decode: a 512-token prompt then 256 greedy tokens, default MTP
speculation.) Prompt logprobs are an lm_head GEMM per 256 prompt rows (1
GFLOP a row), a 0.5 MB bf16 row copied to the host, and a log-softmax over
248k entries on 16 host threads, none of it overlapped with the forward; the
top-k size hardly matters. Sampled-token logprobs are one more pass over the
row the sampler already has. Requests that ask for neither pay nothing: the
default path is unchanged.

### Pooled KV cache (`--kv-cache-gb`): 32 × 4k chats in the memory of 4 × 128k

| | dense, 4 slots × 131,072 | pooled, 32 slots × 131,072, `--kv-cache-gb 8` |
|---|---|---|
| state allocated (KV + recurrent, MTP head included) | 11.58 GiB | 1.92 GiB per-slot state + an 8.00 GiB budget = 9.92 GiB |
| backed at the peak, 32 × 4,096-token prompts + 256 tokens each | 11.58 GiB | **6.74 GiB** (4.81 GiB of KV pages + 1.92) |
| sequences decoding at once | 4 | **32** |
| decode, all 32 requests (pass 2) | 64.5 tok/s (8 waves of 4) | **121.9 tok/s** |

(`multibench models/qwen4-35b-a3b --synth 32:4096:refdata/prompts/prompt-16k.txt
--decode 256 --budget 4096`, with `--slots 4 --max-len 131072` and with
`--slots 32 --max-len 131072 --kv-cache-gb 8`; MTP k=1, BF16,
`tools/gpu --exclusive`; `memplan --slots 32 --len 131072 --kv-cache-gb 8 --seq 4352`
plans the same: 154.0 MiB of pages a sequence, 53 such at once.) A
4352-token sequence holds 154 MiB of 2 MiB pages against the 96 MiB its rows
take: the 10 layers' pooled indexer keys take a page each, and every buffer
keeps 128 rows of slack. No request waited for memory, none was preempted;
the pool made 47 growth steps in pass 1 (617 ms of mapping for 139,264 rows).
At 16+ sequences the multi-sequence speculative step is off (see
`docs/DESIGN.md` §5.6), so the 32 decode as plain batched steps.

**Through HTTP** (`tenyak-serve --slots 32 --max-len 131072 --kv-cache-gb 8
--prefix-checkpoints 1 --row-budget 4096`; a Python client sends 32
concurrent chat requests of ~3,800 prompt tokens, 256 tokens each, greedy,
thinking off): 32/32 done in 85.0 s, all 32 running at once, 4.81 GiB of the
budget backed at the peak, no preemption; afterwards `/health` shows the 32
idle slots' cached prefixes holding 4.81 GiB (`tenyak:kv_cache_cached_perc`
0.60, `vllm:kv_cache_usage_perc` 0). The snapshot pool is outside the
budget: 32 × 61.6 MiB at `--prefix-checkpoints 1`.

**Speed against the pre-change build** (pass 2; two rounds in opposite
order, base → this build dense → this build pooled, then reversed; `pool`
is `TENYAK_KV_CACHE_GB=4`; BF16, `tools/gpu --exclusive`):

| | pre-change | this build, dense | this build, pooled |
|---|---|---|---|
| ctxbench 8k: prefill tok/s (4 rounds) | 5384 / 5387 / 5386 / 5373 | 5389 / 5378 / 5359 / 5367 | 5355 / 5213 / 5375 / 5375 |
| ctxbench 8k: decode ms/token | 32.26 / 32.18 / 32.18 / 32.19 | 32.17 / 32.18 / 32.18 / 32.21 | 32.15 / 32.29 / 32.07 / 32.12 |
| ctxbench 64k (16k chunks): prefill tok/s | 5312 / 5311 | 5308 / 5308 | 5298 / 5300 |
| ctxbench 64k: decode ms/token | 33.04 / 33.07 | 33.13 / 33.07 | 33.08 / 33.16 |
| multibench 1 stream, plain: prefill + first ms | 166.6 / 166.7 | 167.7 / 166.5 | 169.1 / 169.8 |
| multibench 1 stream, plain: decode tok/s | 31.62 / 31.61 | 31.56 / 31.64 | 31.67 / 31.71 |
| multibench 4 streams, plain: prefill + first ms | 1386 / 1401 | 1388 / 1397 | 1397 / 1396 |
| multibench 4 streams, plain: decode tok/s | 68.10 / 68.07 | 68.07 / 68.09 | 68.08 / 68.08 |
| multibench 4 streams, MTP: prefill + first ms (4 rounds) | 1399 / 1394 / 1392 / 1390 | 1394 / 1397 / 1394 / 1400 | 1443 / 1400 / 1399 / 1395 |
| multibench 4 streams, MTP: decode tok/s | 77.34 / 77.20 / 77.39 / 77.42 | 77.49 / 77.27 / 77.36 / 77.25 | 75.82 / 77.00 / 77.11 / 77.33 |

(`ctxbench --len N --decode 256 --repeat 2 --wait-resident`, chunk 8192 /
16384, `TENYAK_SPEC_K=0`; `multibench --decode 256` on `write.ids` and on
`analyze, zh, longdoc, write`.) The dense layout runs at the pre-change
build's speed (its code path only gains an `if`), and its output is
unchanged (`tools/gate correct exact`). Pooled decode and prefill are
within the spread of the others, each column having one outlier round
(pooled 8k round 2, pooled 4-stream MTP round 1; dense 4-stream MTP once
at 75.9 tok/s in an earlier run), except one stream's first token on a
51-token prompt: +2-3 ms (1.5%) in both rounds, not traced (that pass maps
nothing). The cost to hide is the mapping: ~45 µs a MiB (`cuMemCreate`
~33 µs/MiB, `cuMemSetAccess` 7-20 µs/MiB, `cuMemMap` ~1 µs a call; GB10,
a standalone probe), ~1 µs a token of context. The first pooled build paid all of it: 64k prefill -0.8%,
8k -0.6%, 1 stream's first token +7-10 ms, 4 streams' +15-20 ms. Two changes
took it off the critical path: a prefill call maps the next call's pages
while its kernels run (mapping does not wait for the GPU: 33 × 16 MiB
mapped in 23 ms beside a running kernel, which kept running), and a free
slot keeps its first page of each buffer for the next request (a short
prompt then maps nothing). What is left is the first call of a prompt longer
than a page, mapped before it runs: at most ~1 µs a token of that call
(8k in one call: under 1%, inside the spread above).

### Boot

| | engine load | first forward | process wall |
|---|---|---|---|
| **cold**, 8-token prompt | 0.85 s | 1.57 s | **3.67 s** |
| **cold**, 2048-token prompt | 0.87 s | 7.82 s | 10.4 s |
| **warm (holder)**, 8-token prompt | 0.64 s | 0.11 s | **1.61 s** |
| **warm (holder)**, 2048-token prompt | 0.67 s | 0.70 s | 2.28 s |
| **warm (holder)**, 8192-token prompt + 16 decoded | 0.74 s | 1.75 s | 3.8 s |

`tmp/boot.sh` (cold: evicts with `tools/coldcache` inside the lease) and
`ctxbench --len N --chunk N` against a running holder.

**Cold process to fully loaded** (every one of the 67.7 GiB on the device):
**8.1–8.2 s after engine start, 9.6–9.7 s process wall** (`ctxbench --len 8
--chunk 8 --decode 1 --wait-resident` after `tools/coldcache`, two runs). The
first token is out at ~2.4 s; the background warmer streams the experts the
prompt did not route to. Floor: 72.7 GB at the measured 10.8 GB/s = 6.7 s.

* **Cold** is disk-bound. A short prompt promotes only the experts it routes to
  (per-expert VMM slices), so an 8-token first token reads a few GiB. A
  2048-token prompt touches all 256 experts per layer: ~64 GB at the measured
  10.8 GB/s is a 6.3 s floor against 7.8 s measured.
* **"Warm page cache" does not exist**: the store evicts each tensor's page
  cache after promoting it (on unified memory the copy plus its cache would
  double-count), so a second process start is a cold start.
* **Warm boot is the holder.** `tenyak-hold <model-dir>` loads the 67.7 GiB once
  (~10 s) into one device allocation and publishes a CUDA IPC handle in
  `/dev/shm`; every engine that opens the same model directory maps it instead
  of reading the disk. The first engine forward right after the holder finished
  loading once took 7.2 s for 8192 tokens; it did not reproduce in four later
  runs (1.74–1.75 s).

### Correctness gates after every change above

`forwardcheck` real 653/653, `mtpcheck` 23/23, `graphcheck`, `servecheck`,
`schedcheck --spec-only`, the tiny suite (`decodecheck` with its 3 known
failures), and a bit-exact logits comparison with `detcheck --t N --dump/--cmp`
against the previous build at T = 1, 20 and 400 (decode, mid and prefill
paths) for every change that claims to be bit-identical.

---

# History

## Load

| | |
|---|---|
| engine construction (mmap + index + buffers) | 0.3–3.4 s |
| first forward, cold, 2048-token prompt, promote-on-demand (`TENYAK_WARM=0`) | 100.1 s |
| first forward, cold, 2048-token prompt, unbounded prefault (`TENYAK_WARM=2`) | 95.8 s |
| first forward, cold, 2048-token prompt, bounded-window warmer (`TENYAK_WARM=1`) | **27.0 s** |
| first forward, cold, 8-token prompt, `TENYAK_WARM=1` | **19.9 s** |
| n-gram PLE table (38.1 GiB) | never copied; streamed per token |

Cold boot is **disk- and allocator-bound, not engine-bound**. Instrumenting the
promotion path split a cold 70 GiB load into its parts:

```
cudaMalloc 19.47 s,  H2D copy 84.99 s,  MADV_DONTNEED 0.39 s
```

The H2D copy is a synchronous `cudaMemcpy` out of a file-backed mmap, so the
cold page faults happen on the *calling* thread: one promoter reads the NVMe at
0.89 GB/s. **The same disk reads 8 GiB in 0.80 s with sixteen threads
(10.78 GB/s)** — promotion was 15× off what the hardware can do. Promoting on 12
threads and touching pages rather than issuing `MADV_WILLNEED` took the
2048-token first chunk from 100.1 s to 27.0 s.

Two things still bound it:

* `ModelStore::copy_to_device` calls `madvise(MADV_DONTNEED)` on the source
  pages after promoting a tensor, which is necessary — on unified memory a
  device copy plus its page-cache source would double-count against 121.6 GiB —
  but it means **a restart always re-reads everything**. There is no warm boot
  in the page-cache sense; every process start is a cold load.
  *(Still true of the page cache. Warm boot now exists as the weight holder,
  `tenyak-hold` — see "Current numbers → Boot".)*
* **A short prompt cannot be much faster than a long one.** Each layer's routed
  experts are *one* tensor of shape `[256, 1024, 2048]`, so touching a single
  expert promotes all 256 of them. An 8-token prompt promoted 1344 tensors /
  70.70 GiB — the entire checkpoint. Until the store can promote a sub-range of
  an expert tensor, every first token costs the whole weight set. The fix is
  partial residency (allocate the tensor, copy only the routed experts' slices,
  track a slice bitmap), which needs no new file format because the slices are
  contiguous inside the existing safetensors tensor. That would put a 1-token
  cold TTFT near 2–3 s instead of 19.9 s.

An **unbounded** prefault of all 67.7 GiB makes the load *slower* than a bounded
one: this box has one memory pool, so a prefaulted weight is a page-cache page
that the promoter's `cudaMalloc` then has to evict (95.8 s vs 27.0 s). A gate
that parks the warmer until the first forward returns is also worse (83.5 s for
the 8-token prompt), because the first forward then promotes serially.

---

## Prefill and decode, 1 stream

| context | prefill | decode |
|---|---|---|
| 1,024 | — | 50.9 ms/token (19.7 tok/s) |
| 16,384 | 1.21 s / 2048-token chunk (1691 tok/s) | 79.3 ms/token before the QSA rewrites |
| 65,536 | **1.011 s / 2048-token chunk (1985 tok/s)** | **45.21 ms/token (22.1 tok/s)** |
| 131,072 | 1.53 s / chunk | — |
| **1,048,576** | **1796.6 s total (29.9 min), 583.6 tok/s overall** | **69.86 ms/token (14.3 tok/s)** |

> **Superseded.** That 1M row is a BF16, single cold pass at a 2048-row chunk.
> The current measurement is FP8, warm, 16384-row chunks: **395.3 s prefill,
> 43.86 ms/token decode** (see "FP8 at 1M" above), with the indexer at 47.6% of
> prefill.

**1M context runs end to end.** The 1M row is a single cold pass, so it includes
a 61.4 s cold weight load; excluding that the prefill is 1735 s, or 604 tok/s.
Per-chunk cost grows from 1.21 s at 16k to 4.16 s at 1M, which is the indexer's
remaining O(chunk × context) term — see the stage profile below.

The 1M stage profile, single cold pass, 512 prefill calls + 32 decode steps:

```
PREFILL (1780 s)                       DECODE (69.6 ms/token)
       qsa indexer    1071.1 s  60.2%        other       17.9 ms  25.8%
    weight promote     481.6 s  27.1%  qsa indexer       16.3 ms  23.5%
               moe     186.2 s  10.5%         moe       15.7 ms  22.6%
          deltanet     172.6 s   9.7%    deltanet       13.9 ms  20.0%
     qsa attention     165.5 s   9.3%  ngram upload        4.7 ms   6.7%
             other     118.0 s   6.6%  qsa attention       1.0 ms   1.4%
      ngram upload      66.7 s   3.7%
```

So at 1M the indexer is still 60% of prefill and 23.5% of decode. It is
bandwidth-bound now rather than latency-bound: at 1M the pooled key set is
262,144 groups × 256 B = 67 MB per layer, 671 MB across the 10 full-attention
layers, which is ~3 ms at 222 GB/s — and decode measures 16.3 ms, so there is
still ~5× of headroom. Prefill re-reads that set once per query-block, and a
2048-query chunk at 1M is 2.09 s of indexer.

### Prefill chunk size: 4096 is the optimum, measured

A prefill chunk of `T` tokens touches roughly `256 * (1 - (1 - 8/256)^T)` distinct
experts, so per *token* the expert weight traffic falls as `1/T` until all 256 are
touched — which happens by `T ~ 128`. Bigger chunks are therefore better, until
the chunk becomes compute-bound instead. Measured, 65,536 context, warm, GPUPROF:

| chunk | prefill tok/s |
|---|---|
| 512 | 1447.2 |
| 1024 | 1679.0 |
| 2048 | 1762.7 |
| **4096** | **1843.4** |
| 8192 | 1801.4 |

4096 is the optimum and is +4.6% over the 2048 that was the default. At 8192 the
chunk goes compute-bound (64 TFLOP per chunk) and falls back. The cost is
workspace: 0.92 GiB at 4096 rows against 0.46 GiB at 2048.

### Prefill was I/O-bound on the n-gram table, not on compute

Each token gathers 16 rows of 128 bf16 = 256 B at uniformly random offsets
across the 38 GiB n-gram table, so every gather is a cold 4 KiB fault with no
locality, and the kernel's default readahead read a window around each one.

Measured on a 512k prefill before the fix: a 2048-token chunk needs
2048 × 16 × 256 B = **8.4 MB** of n-gram bytes but the process read **~1.7 GB**
to serve it — about 200× amplification — at 271 MB/s. That alone put prefill at
~6.3 s per chunk and made it *rise* with context as the page cache filled
(4.05 s at 59k, 6.5 s at 108k, 7.1 s at 133k).

Three changes fixed it:

* the n-gram ranges are marked `MADV_RANDOM`, so a fault reads exactly the page
  it needs (the other tensors in those shards are left alone — they are promoted
  in large sequential copies where readahead helps);
* the gather runs on 8 threads, because a cold gather is latency-bound and one
  thread keeps only one read in flight;
* the next chunk's rows are prefetched with `MADV_WILLNEED` while the current
  chunk computes, so the faults are minor instead of major.

Result at 65,536 context: **6.3 s → 2.06 s per 2048-token chunk**.

### Decode was bound by a single-block indexer scan

`k_qsa_index` launched `<<<T, threads>>>` and scanned every pooled group inside
one block per query. A decode step is `T = 1`, so **one block on a 48-SM GPU**
scored the whole group range. Decode cost ~0.58 µs per token of context:
50.9 ms at 1k, 79.3 at 16k, 113.5 at 64k, 139.8 at 128k.

Splitting the scan into a chunked scoring kernel with grid `(T, nchunks)` plus a
per-query selection kernel made decode at 64k **113.5 → 79.2 ms/token**.

### The QSA kernels were the real bottleneck, and both are now rewritten

With a GPU-synced stage profile the picture was unambiguous: QSA attention was
44.7% of prefill and 34.6% of decode, and the indexer's cost grew linearly with
context because **each query read the whole pooled key set for itself**. At 1M a
2048-query chunk read 137 GB of pooled keys per layer — 1.4 TB across the 10
full-attention layers — for a key set that is only 67 MB and identical for every
query in the chunk.

Two rewrites, both verified against the full baseline:

* **Attention** (`k_qsa_attn`) is now flash-decoding: the selected positions are
  split across blocks, each producing a partial `(max, sum, weighted-V)` with
  online softmax, and a combine pass merges them. At decode the grid was
  `(T, Hkv)` = **2 blocks**; it is now hundreds.
* **Indexer scoring** is tiled over **queries** as well as groups, so a block
  loads a chunk of pooled keys once and reuses them across every query in its
  block, and the selection uses a radix select instead of 32 binary-search
  passes over the key space.

Measured at 65,536 context, warm pass 2, 1 stream:

| stage | before | after |
|---|---|---|
| decode `qsa attention` | 26.54 ms | **0.72 ms** (37×) |
| decode `qsa indexer` | 6.66 ms | **2.01 ms** (3.3×) |
| **decode total** | **76.72 ms/token (13.0 tok/s)** | **50.81 ms/token (19.7 tok/s)** |
| prefill `qsa attention` | 923.1 ms/chunk | **273.6 ms** (3.4×) |
| prefill `qsa indexer` | 332.7 ms/chunk | **88.5 ms** (3.8×) |
| **prefill total** | **2064 ms/chunk (994 tok/s)** | **1398 ms/chunk (1465 tok/s)** |

**Decode at 64k is now faster than the 50.9 ms measured at 1k context**, so it is
context-independent over the range measured. Prefill at 64k now beats the
long-standing 16k figure of 948–1146 tok/s.

The indexer slope flattened with it. Per 2048-token chunk before → after:
1,949 → 1,257 ms at 16k, 2,459 → 1,310 ms at 64k, 3,110 → 1,535 ms at 131k. A 1M
prefill that projected to ~65 minutes now runs in ~19.

---

## Where the time goes

Warm pass, 65,536 context, 1 stream, 40 layers, `TENYAK_GPUPROF=1`.
`ctxbench` prints prefill and decode separately; these are pass 2, after both
QSA kernel rewrites.

```
PREFILL  (per 2048-token chunk, 1398 ms total)
          deltanet      334.7 ms   23.9%
               moe      298.8 ms   21.4%
     qsa attention      273.6 ms   19.6%
             other      208.6 ms   14.9%
      ngram upload      194.1 ms   13.9%
       qsa indexer       88.5 ms    6.3%

DECODE   (per token, 50.8 ms total)
             other       16.7 ms   32.9%
               moe       15.4 ms   30.4%
          deltanet       13.9 ms   27.4%
       qsa indexer        2.0 ms    4.0%
      ngram upload        2.0 ms    3.9%
     qsa attention        0.7 ms    1.4%
```

Reading these against their floors:

| stage | measured | floor | note |
|---|---|---|---|
| decode DeltaNet | 13.9 ms | ~0.5 ms | 30 layers × 4 MB of state read+write. 128 blocks, so occupancy is fine; the inner reduction is the cost. **Now the largest decode headroom.** |
| decode MoE | 15.4 ms | ~10.1 ms | 8 experts × 40 layers × 6.3 MB + shared expert. |
| decode other | 16.7 ms | ~13.5 ms | lm_head 1 GB, GDN in_proj 1 GB, QSA projections 0.3 GB, hyper-connections 0.16 GB. Near its floor. |
| prefill DeltaNet | 334.7 ms | — | 30 layers, chunked UT-transform. |
| prefill MoE | 298.8 ms | ~290 ms | 60 GiB of expert weights per chunk at 222 GB/s. At its floor. |

DeltaNet is now the largest remaining opportunity at decode, and MoE prefill is
at its bandwidth floor — a 2048-token chunk touches all 256 experts per layer,
so 60 GiB of expert weights must be read and there is nothing to amortise.

---

## Many parallel streams

### 3 streams at 524,288 context each — the long-context concurrency goal

This is the tightest memory case the project can run, and it works.

| | measured |
|---|---|
| state pool | 31.12 GiB (3 × 10.37) |
| workspace | 1.38 GiB |
| resident weights | 67.69 GiB |
| **prefill** | 3 × 524,288 = 1,572,864 tokens in **1606.0 s (26.8 min), 979.4 tok/s** |
| **decode** | 32 steps × 3 streams, **93.57 ms/step, 32.1 tok/s aggregate, 31.19 ms/token** |

Decode per token at 3 streams (31.19 ms) is **better than 1 stream at 64k**
(50.8 ms), because three streams amortise the weight reads. Prefill at 979 tok/s
also beats the single-stream 64k figure of 1465 tok/s per chunk only after
accounting for the 63.6 s cold load; the warm per-call rate is 3.16–3.34 s for
6144 rows (about 1900 tok/s) at short context, rising to ~7 s at 512k.

The 3 × 512k stage profile, single cold pass:

```
PREFILL (per 6144-row call, 6156 ms)     DECODE (per step, 92.7 ms)
       qsa indexer    2535.4 ms  41.2%          moe       28.0 ms  30.2%
    weight promote    1174.8 ms  19.1%        other       19.6 ms  21.1%
          deltanet     888.4 ms  14.4%  ngram upload       15.6 ms  16.8%
     qsa attention     858.8 ms  14.0%     deltanet       14.6 ms  15.8%
             other     748.3 ms  12.2%  qsa indexer       13.3 ms  14.3%
               moe     647.6 ms  10.5%  qsa attention       1.7 ms   1.8%
      ngram upload     477.5 ms   7.8%
```

**4 streams at 512k has not been run successfully.** `memplan` (fixed, #38) plans it at 129.2 GiB, **over budget by 7.5 GiB** — the old figure was 111.0
of 121.7 GiB, and an earlier attempt allocated its 41.49 GiB state pool and then
died with `cudaMalloc: out of memory` in the *background warmer*, which tried to
make all 67.7 GiB of weights resident with only ~10 GiB of slack. That is now
fixed — `ModelStore` has a warm budget derived from the device total minus the
state pool, workspace and an 8 GiB margin, and the warmer stops rather than
overspending — but 4 × 512k has not been re-run since. 3 × 512k leaves 21 GiB of
headroom instead of 10 and is the configuration measured above.

### 32 streams, context 1,024, 40 layers

| | batched | sequential | speedup |
|---|---|---|---|
| prefill 32 × 128 tokens | 1.874 s (0.46 ms/token) | 5.574 s (1.36 ms/token) | **2.97×** |
| decode, 16 steps | 174.91 ms/step, **182.9 tok/s**, 5.47 ms/token | 1628.36 ms/step, 19.7 tok/s, 50.89 ms/token | **9.31×** |

Batching 32 streams costs only 3.4× the wall time of one stream for 32× the
tokens, which confirms the decode step is **weight-bandwidth-bound**: the MoE
experts and dense projections are read once for the whole batch.

Why prefill scales only 2.97× while decode scales 9.31× is now explained by a
measurement rather than a guess: a 2048-token chunk touches all 256 experts per
layer, so prefill MoE is at its bandwidth floor (60 GiB of expert weights per
chunk ≈ 290 ms at 222 GB/s, measured 298.8 ms). There is nothing left to
amortise across streams.

---

## Memory plan and concurrent streams

State is 61.6 MiB fixed per sequence plus 20.62 KiB per token, dominated by the
10 full-attention layers' KV cache (2 KV heads × 256 head_dim × 2 bytes × 2 for
K and V × 10 layers = 20,480 B/token) plus 640 B/token of pooled indexer keys.
Weights resident 67.7 GiB. Verified by `memplan`, which really allocates:

| context | state per slot | concurrent streams |
|---|---|---|
| 1,048,576 | 20.69 GiB | **2** |
| 524,288 | 10.37 GiB | 5 |
| 262,144 | 5.22 GiB | 10 |
| 131,072 | 2.64 GiB | 20 |
| 32,768 | 0.70 GiB | 75 |

`memplan --slots 4 --len 524288` reports **129.2 GiB planned, over budget by 7.5 GiB** (it used to report 111.0 GiB planned of
121.7 GiB, 10.7 GiB headroom**. So 4 × 512k *fits*, but it leaves only ~10 GiB
of page cache for a 38 GiB n-gram table that a 2M-token prefill touches
essentially in full. That is the pressure the `MADV_RANDOM` fix above was
measured under, and it is why the long-context prefill numbers matter more than
the allocation succeeding.

### NVFP4 KV cache — measured, phase 1 only

(Superseded: both fp8 and nvfp4 are integrated now; see "Quantised KV cache" above.)

Implemented as standalone quantize/dequantize kernels (`kernels/tenyak_nvfp4.cu`,
`crates/tenyak-cuda/src/nvfp4.rs`, harness `nvfp4test`), **not** integrated into
the attention path. Block size 16 with an e4m3 micro-scale, two SoA planes.

| | measured |
|---|---|
| bytes/token | **5,760 B** of KV + 640 B of indexer keys = **6.250 KiB/token** (3.30× today's 21,120 B) |
| SQNR on real K | 20.37 dB |
| SQNR on real V | 20.50 dB |
| the model's own bf16-vs-fp32 floor | 43.78 dB |
| quantize / dequantize | 224.6 / 219.8 GB/s (at the 224 GB/s device read roofline) |

**The case for it is capacity, not speed.** `indexer_budget = 2048` tokens at
`compress_ratio = 4`, so `k_qsa_attn` reads at most 2051 KV positions per query
however long the context is, while the indexer scores *every* pooled group. At
1M that is 42 MB of main KV against 671 MB of indexer keys per decode step, so
NVFP4 on the main KV cuts decode read traffic by **4.2%**, not 3.56×. What it
buys is 3.30× the streams: 8 at 1M, 16 at 512k, and ~29 GiB of page cache back
for the n-gram table at 4 × 512k.

The numerics are marginal: 20.4 dB is 23.3 dB below the model's own bf16 floor,
and on an attention proxy 0.4% of argmax-P rows flip with `q = k` and 19% with a
random `q`. That is a measurement, not a gate. Integration needs its own
end-to-end logit verification.

sm_121 has **no usable FP4 tensor-core path**: `cvt.rn.satfinite.e2m1x2.f32` is
rejected for `.target sm_121` and accepted only for `sm_121a`, and ptxas 13.0
rejects every `mma.sync .kind::mxf4nvf4.block_scale` signature tried. Phase 2
must dequantise to bf16 in shared memory; measured at 0.88× a bf16 tile once
written with 4 B smem stores. An e4m3 tile is 1.50× — so **fp8 is the better
candidate if quality matters more than the last 2× of capacity.**

---

## Vision tower

Measured with `visioncheck --bench-grid H,W --bench-iters 30`: idle GPU, warm
second pass, best of 30, both attention variants timed in one process.

| resolution | patches | before (FMA) | after (MMA) | speedup | attention before | attention after |
|---|---|---|---|---|---|---|
| 640×480 | 1,200 | **55.2** | **27.2** | 2.03× | 33.2 ms (60%) | **5.2 ms (19%)** |
| 1024×768 | 3,072 | 274.4 | **94.9** | 2.89× | 217.0 ms (79%) | 40.1 ms (42%) |
| 1024×1024 | 4,096 | 426.9 | **150.1** | 2.84× | 349.0 ms (82%) | 77.9 ms (52%) |
| 2048×1152 | 9,216 | 2098.1 | **672.5** | 3.12× | 1702.9 ms (81%) | 282.6 ms (42%) |

Attention throughput went 5.4 → **34.2 TFLOP/s** at P=1200 and 38.5 at P=9216,
against ~45–53 for the cuBLASLt GEMMs in the same tower. The FMA column
reproduces the previous numbers to the digit, so the method is unchanged.

The kernel is a hand-written bf16 `mma.m16n8k16` flash attention: 4 warps per
block, each owning 16 query rows, so the score `C` fragment is already the `A`
fragment the P·V MMA wants and P never round-trips through shared memory.
`ldmatrix` feeds K directly and V through `ldmatrix.trans`; head dim 72 is padded
to 80 for the score MMA and exact on the output side. Two measured tuning wins
were base-2 softmax (1.27×) and 32-key tiles (1.47×). `TENYAK_VISION_ATTN=fma`
switches back to the old kernel, which is kept verbatim.

Semantics taken from the oracle, not guessed: `attention_mask=None`,
`is_causal=False`, `scaling = 72**-0.5`, and `cu_seqlens` splits q/k/v per
temporal frame — full bidirectional within a frame, frames never see each other,
no window attention.

`visioncheck … --neg-control` still passes **92 stages, 0 skipped, all 7
negative controls rejecting**; `visionfwd` still **300/300 image rows
bit-identical**. `compute-sanitizer` memcheck / racecheck / synccheck report
0 errors and 0 hazards in the new kernel.

`visioncheck` now opens a **prefixed store** (`ModelStore::open_prefixed`) and
maps 4 shards / 0.83 GiB instead of 33 shards / 105.84 GiB, so it cannot promote
a text tensor by accident. Note the premise that this would save a 60 s load was
wrong and was measured rather than assumed: `ModelStore::open` already promotes
lazily, and the tower only ever asks for `model.visual.*`, so `--full-store` and
prefixed both resident 333 tensors / 0.832 GiB with the same first-encode time.
The 60 s cold load belongs to binaries that construct an `Engine`.

The image processor exists and is **bit-exact** against the oracle's
`pixel_values` (1,843,200 values, 0 differing, plus 43 further reference images
covering upscale, 5000×4000 downscale, banker's-rounding edges, 150:1 aspect and
every PNG colour type / bit depth / `tRNS` / Adam7 / filter combination).
`imgproccheck` totals 169 checks, 0 failures, with 41 negative controls rejected.
Host cost is 6.1 ms for a 640×480 PNG, of which 5.5 ms is decode — about 11% of
the tower, not a bottleneck. PNG only; JPEG returns an explicit error.

---

## MTP speculative decoding

*(Superseded: k=1 now pays 1.32× on prose — see "Current numbers". This section is the measurement that motivated the rollback-replay and verify-cost work.)*

**On real text, MTP does not pay at any depth.** The table that used to be here
was measured before every QSA rewrite and before cuBLASLt autotuning, so its
78.73 ms baseline no longer exists. Re-measured on the current build at 16,384
context, real-text prompt (`refdata/prompts/prompt-16k.txt`, which is the token ids of Paul
Graham prose — see the trap below), warm second pass:

| | ms/token | speedup | accept length | tokens/step |
|---|---|---|---|---|
| baseline | **43.22** | 1.000× | — | 1.000 |
| k = 1 | 47.19 | 0.916× | 0.684 | 1.684 |
| k = 2 | 64.28 | 0.672× | 0.833 | 1.833 |
| k = 3 | 70.47 | 0.613× | 0.939 | 1.939 |
| k = 4 | 77.39 | 0.559× | 0.939 | 1.939 |

Per step at k=1: draft 4.94 ms, verify 58.22 ms, rollback 13.98 ms (31.6% of
steps), head sync 1.52 ms = 78.65 ms for 1.684 tokens. The accept length
saturates at 0.939 for k≥3, so the fourth drafted token was never accepted.

### The trap: a random-token prompt makes MTP look like a 1.64× win

Run **without** `--prompt`, the same binary reports k=3 at **26.60 ms/token, a
1.641× speedup, accept length 2.474**. That is not a result. `mtpspeed`'s own
comment says the default prompt is random token ids where "every prediction is
arbitrary and the accept length is noise". A synthetic prompt puts the model in a
repetitive regime where the head's drafts are trivially accepted. This is exactly
the failure mode that makes SGLang's published 3.30–3.49 tokens/step unusable as
a target — their own page says the benchmark is `--dataset-name random-ids` and
warns the prompts "often produced repetitive output".

**Any speculative-decoding number on this model must state its prompt.** The
honest comparator is vLLM's greedy Gemma-4 MTP on real text: 2.28 tokens/step at
k=2, against our 1.833.

### Why it cannot pay here, with the arithmetic

The per-row verify cost is the **MoE expert read** and it is irreducible: 8 of 256
experts per row × 251.6 MB per expert × 40 layers = 2.0 GB, which is 16% of the
current 6.70 GB/token. That caps MTP at 1.3–1.5× even with a perfect head, rather
than the 2–3× dense-model engines report.

Rollback is the one structural cost we could remove. vLLM avoids it entirely: its
GDN kernel reads the state of the last accepted token and **stores a state after
every speculative token** into `num_spec+1` slots, with the conv history sized
`K-1+num_spec` and a read offset of `accepted-1`. Zero extra forwards, zero conv
copies. But removing all 13.98 ms of rollback at k=1 gives 64.67 ms for 1.684
tokens = **38.4 ms/token, only 1.13×**, and at k=3 it gives 43.6 ms/token —
0.99×. **The accept length, not the rollback, is what kills it.**

A further correctness problem: the verify is greedy while the served default is
`temperature 1.0, top_k 20, top_p 0.95`, so the speculative path emits the wrong
distribution. `docs/RESEARCH-MTP.md` has the full analysis and seven things it
could not verify.

Rollback is exact: `mtpspeed --selftest` snapshots, advances 1–4 tokens, restores
and replays, and reports max |logit difference| 0.000e0 on all four trials.

## Reference engines

vLLM 0.34.0 and SGLang 1.0.0 both **install** on aarch64 + cu130 — the wheel gap
the backlog feared does not exist — but neither knows this checkpoint's
architecture. Both ship only the pre-release `Qwen4Exp*` names, and nothing maps
them to the released `Qwen4MoeForConditionalGeneration` / `model_type:
qwen4_moe` this checkpoint declares. vLLM's pinned torch arch list is
`['sm_80','sm_90','sm_100','sm_110','sm_120']`: no sm_121, no PTX. TokenSpeed has
no aarch64 wheel.

**llama.cpp works, unpatched.** Master registers the exact released architecture
and its CUDA CMakeLists already knows `121a-real`, so sm_121 built first try. A
single 105.84 GiB GGUF cannot be offloaded into a 121.6 GiB pool, so the harness
splits it the way the engine streams its own n-gram table — the converter's
`--no-ple`/`--ple-only` plus the runtime's `--shard`, putting 66.9 GiB on the GPU
and 38.2 GiB of PLE in host memory.

Verified CPU-only (`--ngl 0 --ctx 512`): load 51 s, prefill 6.60 tok/s, decode
1080 ms/token, coherent on-topic output — which is independent evidence that the
PLE shard, QSA and hyper-connections are numerically right. **These are CPU
numbers and must not be compared to the engine's GPU numbers.** The CUDA offload
path is unrun; `tools/refbench/README.md` has the command and the fairness
caveats.

---

## Not yet measured

- **4 concurrent streams at 512k.** The corrected memory plan (#38) says it does **not** fit: 129.2 of
  121.7 GiB; `tools/longruns 4x512k` runs it. It is the tightest memory case in
  the project: 41.49 GiB of state plus 67.7 GiB of weights plus 1.83 GiB of
  workspace leaves ~12 GiB of page cache for a 38 GiB n-gram table that a
  2M-token prefill touches essentially in full.
- **MTP at batch > 1.** `speculative_step` takes one slot, so every MTP number
  above is a batch-size-1 number.
- **A llama.cpp GPU comparison.** The install and harness exist; the numbers do
  not.
- **No end-to-end image+text generation on the real checkpoint.** The tower is
  verified stage by stage, its embeddings splice correctly (`visionfwd`, 300/300
  rows bit-identical), and the processor is bit-exact, but no VQA prompt has
  been decoded end to end.
- ~~**Warm (second-pass) numbers at 1M.**~~ **Done since**: FP8 at 1M with
  `--repeat 2` gives 395.3 s prefill and 43.86 ms/token decode, 39.0 GiB of
  headroom. See "FP8 at 1M" above.
