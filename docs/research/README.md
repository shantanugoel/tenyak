# Research log

What was tried or analysed, what came of it, and the number that decided it.
Read this before starting an optimisation: a **rejected** row is not retried
without a new idea that answers its reason.

**Keep it this way.** One row per idea, one line per cell: the idea in ≤ 10
words, the outcome with its deciding number, a pointer (commit, release,
bench section). No essays here — a long write-up goes in the commit message
or PR, and this file links to it. When an **open** row is settled, edit the
row; do not add a second one. Current numbers live in [`bench/`](../bench/README.md),
open work in [GitHub issues](https://github.com/shantanugoel/tenyak/issues).
An **open** row with no issue is a parked idea: not planned, but not ruled out.

Outcomes: **adopted** (in the engine), **rejected** (measured, or *analysis*
when not worth building), **superseded** (overtaken by something else),
**open** (not yet settled).
`old: FILE` in a pointer marks a removed override switch (#106):
`git show 5d471ea:FILE` reads the path it selected.

The original long reports (`RESEARCH.md`, `RESEARCH-2.md`, `ADVICE.md`,
`MTP.md`, `RESEARCH-MTP.md`, `RESEARCH-MTP-CLAIMS.md`, `RESEARCH-DFLASH2.md`)
and the pre-split `BENCH.md` with full methods and profiles are in git:
`git show v0.8.1:docs/RESEARCH.md`, `git show v0.8.0:docs/BENCH.md`.

## Decode

| idea | outcome | pointer |
|---|---|---|
| Certified INT8 `lm_head` screen + exact rescore (greedy) | **adopt after fixes**: greedy-only screen over 262k rows; plain 1x 35.53 → 34.10 ms/token, 4x 80.3 → 82.6 tok/s, MTP 1x 40.9 → 42.3 tok/s, 4x 90.4 → 92.5 tok/s; saved refs and forwardcheck PASS. Non-finite weights, NaN/inf inputs and FP32-overflow-risk bounds become uncertifiable (`[-inf,+inf]`) and are exact-rescored; fork parents owing a child keep full logits. Screen workspace is planner-optional (kept only when it does not refuse boot or downgrade coded/prefix choices; ordinary full head when omitted); `screen_l`/scatter removed (~0.77 GiB when kept) | `010fde0a` + fixes |
| Certified 6-bit `lm_head` screen (block 128) | **rejected** (measured): slower than INT8 on GB10 despite 25% fewer screen bytes (plain 1x 35.46 vs 34.10 ms) — 96-byte block staging/`__syncwarp` and larger rescue set cost more than the byte saving | this branch |
| Certified NVFP4 head screen | **rejected** (bound analysis + emulation): E2M1 block error `<= max/6` plus E4M3 scale error is >=20x the INT8 certified bound; widening the INT8 bound 20x (a conservative proxy) left **all 262,144** vocab rows surviving on every step (`counts=[262144]`), so the screen falls back to the full head (41.4 ms vs 34.1 ms/token). NVFP4 tensor cores do not help a bandwidth-bound GEMV screen | this branch |
| 2-bit draft-only head | **rejected** (measured): draft read halves but acceptance collapses (1x write: 125 accepted drafts/129 steps at 4-bit → 80/174 at 2-bit; 42.3 → 36.9 tok/s; output still exact) | this branch |
| Device-side MTP chain for the planned single-stream path | **rejected** (measured): removing per-depth host syncs loses early planner stops and runs the full depth (1x 42.3 → 41.6 tok/s); fixed-k device chain 41.1–41.3 tok/s | this branch |
| Certified single-stream tree verification (NemoChonk MTP top-2 root sibling) | **experimental opt-in** (`TENYAK_DEBUG=spec-tree`, default off): two-leaf root-sibling `DraftTree`, tree KV masks, tree-aware GDP conv/state, replay settlement, KV/hidden compaction and MTP sync; eligibility requires dense KV, workspace/logits row budgets, context and top-k boundaries; stopped steps settle when prefix caching requires it; `SpecTiming`/counters include tree steps. Exact refs and forwardcheck PASS; clippy clean. Perf (single-stream MTP, steady): write 42.20 → 42.49 tok/s (+0.7%), analyze 37.34 → 38.07 (+2.0%), zh ≈ −0.2%; prompt-lookup-only trees add ~0; MTP top-2 root branching is the only paying case | `7766bac9` + fixes |
| Multi-stream tree verification (batched mixed tree/linear verify, per-group GDP replay) | **rejected** (measured): exact 4x refs match, but 92.67 → 88.27 tok/s at p2≥0.2/0.5 (+11 accepted drafts over 177 steps did not cover +2.7 ms verify / +1.5 ms rollback); p2≥0.5 neutral 92.53. Reverted | `24c33e27` |
| Prompt lookup minimum match 6 → 4 | **rejected** (measured): more weak drafts; 1x write 42.3 → 42.0, agent-edit-rs 51.4 → 51.0, 4x 92.5 → 90.9 tok/s | this branch |
| QSA flash-decoding attention + query-tiled indexer scoring | **adopted**: decode at 64k 76.7 → 50.8 ms; attention 37×, indexer 3.3× faster | e79af84, cd25381 |
| Narrow (16-row) MoE decode tile instead of BM=64 | **adopted**: MoE 15.4 → 13.96 ms/token | 4f5b04e |
| Fused small-T MoE GEMV, shared expert folded in | **adopted**: 15 → 4 launches/layer, 39.2 → 36.3 ms at 8k | caa918c |
| Narrow MoE tile up to T=255 | **adopted**: +1.4% at 32 streams, bit-identical (the first +7.5% was a profiler artefact) | old: `kernels/tenyak_moe.cu` |
| Skinny GEMM for small M (grid under-fill) | **adopted**: dense projections 17.3 → 16.3 ms | 244b653 |
| CUDA graph replay for decode | **adopted**: kernel gap 2.2 → 0.9 µs (an analysis had predicted ~0) | bc48edc |
| Programmatic dependent launch | **adopted**: 33.90 → 32.97 ms at 8k; small kernels now hide under GEMV prefetch | b7e7e0d, 4d2db4b |
| Fused hyper-connection kernels for small T | **adopted**: 41.9 → 38.7 ms with graphs | bc48edc |
| Fuse the 244 hyper-connection launches / batch the three mixes of a block (#71's premise) | **rejected** (analysis): each mix streams 8.4 MB of `down` + `up` weights, so the bucket is byte-bound, not launch-bound — 3.60 ms with PDL off against 2.92 ms of bytes, and the 2.52 ms PDL hides is already under its own byte time. Fewer bytes was the only lever (#71's coded weights) | #71 |
| Lossless coded hyper-connection down/up weights, one column per warp in the coded up kernel; per-stream `hc_post_stats` (small T) | **adopted (GO)**: FP8 8k 23.588 → 22.605 ms/token (Δ 0.983, A/A spread 0.084), FP8 128k 24.265 → 23.335 (Δ 0.930), BF16 8k 27.654 → 26.672 (Δ 0.981) — A/B against `dad706b`, 12 interleaved runs, quiet box; bit-identical. HC bytes 686 → 528 MB/token, bytes-read floor 20.56 → 19.89 ms at 8k; +0.66 GiB resident (2.76 → 3.42 GiB slab at the DFlash2 default, 2.80 → 3.48 with the MTP head; the HC part auto-off first under the 8 GiB floor). The issue's "≥ 0.8 ms off the hyper-connection bucket at 8k" is met end to end (0.98 ms) but not on the bucket's own marginal with PDL on (−0.10 ms; busy −1.13 ms, PDL off −0.75 ms), because PDL overlap shifts the attribution into `dense_gemm` / `moe` — the re-scope the plan's §7 Q1 rule anticipated (ship on end-to-end ≥ 0.4 ms and the memory rows) | #71 |
| Merge same-input GEMVs / fuse small kernels further | **rejected** (analysis): under PDL they are already hidden | — |
| Rewrite GDN recurrent decode kernel (FLA-style) | **rejected** (analysis): ≤ 1.4 ms available; recurrence hidden under PDL | — |
| Persistent decode megakernel | **open**: not pursued; Qwen4 decode is at 1.14× its bytes-actually-read floor (FP8 8k: 23.44 vs 20.56 ms at `dad706b`; 1.137× with #71's coded HC weights, 22.61 vs 19.89 ms; hyper-connections 2.42 ms with PDL on and the MoE gap are what is left) | #66 |
| Qwen4 FP8 decode growth with context: single-block `k_qsa_select`, indexer scoring | **select adopted** (G4's multi-block select, #33): 512k select 4.98 → 0.47 ms, and 8k → 512k now adds 2.6 ms/token (23.44 → 26.06). **scoring adopted** (#130, decode scorer `k_qsa_score_dec`, bit-identical to `k_qsa_score`): 512k pool + scoring 2.33 → 1.69 ms/token (decbreak; ctxbench A/B within box noise), `k_qsa_score` 233 → 169 µs a call (floor ~143 µs), 128k 0.72 → 0.52, 1M 4.14 → 3.19 (415 → 320 µs a call); the synthetic microbench is 194 → 142 µs | #66, #33, #130 |
| Inkling `k_attn_res` and the loop-state kernels: 23 serial block reductions from one block | **adopted** (#66, `8e9a212`): batched reductions with each value's tree kept, register-resident state; bit-identical (`inkattncheck`, `nllcheck` save files, `rowinv`, `bench/ref`); `k_attn_res` 30.1 → 7.5 µs a call, −2.4…2.7 ms/token at 32 / 64 / 8k | #66; old: `crates/tenyak-cuda/src/inkling2.rs` |
| Inkling coded attention projections and LM head | **adopted** (768-weight blocks, 1,168 B, 0.760×, for `qrg_sink_w`, `wo_ud`, `lm_head`; `kv_w` raw): 32 tokens 28.9 → 26.1 ms/token, 8k 30.5 → 27.8; slab 1.47 GiB = 1.89 / 1.88 ms/token per GiB against the pre-registered 1.4 (#60's rate); bit-identical. The issue's ≥ 3 ms was not met and cannot be: the raw-bandwidth ceiling for these matrices is 3.12 ms. **256-weight blocks rejected**: 1.0 / 1.1 ms for 1.73 GiB; `kv_w` coded is 0.2–1.4 µs a call slower than raw at M ≤ 8. M caps: KS 1 13, KS 2 8 | #69 |
| Inkling expert GEMM at T ≤ 16: tensor-core GEMM with 288 live blocks at 162 GB/s | **adopted** (#66, `0fe882a`): the decode kernels `k_moed_*` by default for T ≤ 16 (198 GB/s on NVFP4); −2.4 ms/token at 32 tokens, 4 streams +12%; not bit-identical to the GEMM, so `bench/ref/inkling_multi-*` re-recorded; DSpark == plain. An exact alternative (a 3–4-stage MMA pipeline or BN = 32, bit-identical to the old path) was not built: it would have had to get within 0.5 ms of this from the same 288-block grid | #66 |
| Inkling decode w2 warp split | **rejected** (measured): 32 tokens 26.14 → 25.71 ms/token (+1.7%, gain 0.43 ms/token, below the 0.7 ms/token bar); `inkmoedcheck` PASS on the candidate (540 cases). 8k, 1x multibench and the #135 guard were not run. The w13 vector-load change (#72b) is dropped. | #72 |
| Fuse Inkling loop-layer message-gate chain (T=1) | **adopted** (partial win): 32 tokens 29.080 → 28.694 ms/token — Δ 0.386 against the issue's 0.600 target, 2 × A/A 0.021 (12 interleaved fresh-process runs + 8 null); 384 → 96 launches a token, PDL-on marginal 1.51 → 1.11 ms; bit-identical (`inkattncheck`, `detcheck --cmp`, `rowinv` T = 8, cross-process `nllcheck`, `bench/ref`); 8k not measured | #70, 7b92533 |
| Inkling decode attention: fuse rel logits into qkvr_prep (#73 step 1) | **rejected** (measured, NO-GO): on `05ab1e1`, 96 steps 28.305 → 28.280 ms/token (Δ 0.025, A/A 0.051, 24 + 24 runs), 256 steps 28.536 → 28.630 (Δ −0.094, A/A 0.036), 8k 30.120 → 31.504 (Δ −1.384, A/A 0.011); bit-identical, but the 24 r warps carry the relative-logit chain where `k_rel_logits` had 96 blocks. Not pursued: one r warp per 64-wide d slice would recompute r from the raw input, exit early on `positions[t]`, skip writing r at T ≤ 16 and need neither shared memory nor a graph-key change, but is worth at most ~0.08 ms/token. | #73 |
| Inkling decode attention: last split CTA runs the combine (#73 step 2) | **rejected** (measured, NO-GO): the knock-out probe gives Δ 0.0085 ms/token at 96 steps (1.3σ, 16 + 16 runs), 0.025 implied by the joint probe, under 1 × the pooled A/A 0.0238; it also carries the 8k/64k single-CTA combine risk and #73's dependency on #112 | #73 |
| Inkling decode attention: hoist a key round's rel-logit loads (#73 step 3a) | **rejected** (measured, NO-GO): Δ 0.0275 ms/token at 96 steps against 2 × A/A 0.065 (24 + 24 runs, base `54bc060`, before #70); it recovers 6% of the 0.454 ms/token the key loop costs | #73 |
| Inkling decode before #69 at 1.23× its 23.4 ms floor (28.7 ms at 32 tokens, 34.00 before #66) | **open**. The pre-#69 residual was ≈ 5.3 ms: expert kernels 1.4 ms over their bytes, message-gate chain 0.9 ms (fused, #70), router / short conv / attention fixed cost ≈ 2 ms. #69 measured 26.1 ms at 32 tokens with coded copies of dense weights and `lm_head`. The raw KS = 2 kernel reads `kv_w` at 155 GB/s at M = 16 against 227–240 at M ≤ 8 (60.9 µs against 41.5 µs a call). NPW = 4 in the decode kernels: slower (29.24 vs 29.04 ms). | #66 |
| MTP head KV holds its own draft rows at depth ≥ 2 (vLLM rebuilds them) | **open**: negligible at measured scale; unmeasured since k=2 | — |
| L2 prefetch / persistence of weights | **rejected**: slower in every form; `createpolicy` faults on sm_121 | b7e7e0d |
| Lossless 12-bit coded dense BF16 decode weights (`lm_head`, GDN, QSA, PLE, MTP / DFlash heads), 1,552 B per 1,024 weights, exact escapes | **adopted**: 27.3 → 23.3 ms/token (FP8) and 31.7 → 27.4 (BF16) at 512 and 8k, bit-identical (coded == raw on every logit, both checkpoints); +2.8 GiB resident | #60, `skinnycoded --bench` |
| `coded_max_m(2)` 8 → 16: the KS = 2 `out_proj`/`o_proj` coded at 9–16 rows too (#140) | **adopted** (GO): coded/raw 0.885–0.971 at M = 9–16, marginal at M = 16 (`skinnycoded --bench`, `out_proj` 2048 × 4096), bit-identical (`skinnycoded --selftest`; the only new kernels are the eight instantiations). End to end it is below noise: FP8 `multibench` 2× and 4× with MTP or DFlash2, −0.1% to +0.2% (noise 0.3–0.5%) | #140, 5f80922 |
| Exact `lm_head` pruning for the trunk | **rejected** (analysis): bounds looser than the logit margins | — |
| Certified screened `lm_head` (INT8 / 8-bit-plane screen, bound + exact rescore of survivors) | **marginal, not integrated**: the bound holds (100 % containment on 880-2,047 real decode rows per class, negative control breaks it), V2 survivors are tens to a few hundred rows, but a 1-byte/weight stream is 2.2 ms against the 3.23 ms coded head: ≈1.0 ms ceiling, ≈0.8-0.95 after selection and fallbacks | #65, `docs/research/screened-lm-head.md` |
| Certified 4-bit head screen with low-rank residual | **open** (parked): survivor count unmeasured. #65's offline harness is unavailable. Its 1-byte screen had a ≈1.0 ms saving ceiling against a 3.23 ms coded head | #65, #173 |
| Blocking CUDA sync; pinning to the fast cores | **rejected**: blocking −2%; affinity no change | `TENYAK_CUDA_BLOCK` |
| NemoChonk exact 100 tok/s 1-stream / 400 tok/s 4-stream | **rejected** (analysis): coded floor is 28.8 ms/token (plain 34.5 ms measured) and 4-stream is ≈9.7 GB/step ≈41 ms (≈97 tok/s ceiling); the targets need ~3×/4× less weight traffic or a much stronger/longer drafter, which the published MTP head (depth 3, ~2 tokens/step) cannot supply without lossy weights/activations | this branch, `refdata/nemochonk/SPEED.md` |
| NemoChonk grouped same-slot decode indexer scoring (up to 4 verify rows share one 256-row `IndexRow` tile load) | **adopted**: bit-identical (`memcheck` 0 errors, `rowinv` T=16 0/256, `forwardcheck` tiny PASS, 4x MTP 0 diffs vs `bench/ref`, 0 B extra VRAM); cuts multi-row verify indexer DRAM reads up to 4× at long context; 4x MTP 102.12 tok/s, 64k plain decode 31.43 ms/tok (baseline 34.68) | `feat/nemo-shared-prefix-dsa` |
| NemoChonk dual-stream shortcut MoE decode overlap (`moe_stream` ‖ mixer + shared FFN, CUDA-graph-captured) | **adopted**: bit-identical (0 diffs vs `bench/ref`, 0 graph capture failures, 0 B extra VRAM); 1x plain 31.25 → 33.19 (+6.2%), 1x MTP 43.45 → 46.85 (+7.8%), 4x plain 86.06 → 92.58 (+7.6%), 4x MTP 94.50 → 102.04 tok/s (+8.0%) | `feat/nemo-dual-stream-moe` |
| NemoChonk multi-stream MTP depth cap `k=2/3` at 4 streams & `step_cost` refit | **rejected** (measured): 4x `k=1` 94.78 vs `k=2` 93.12 / `k=3` 92.72 tok/s (eager depth-2+ draft adds +1.34 ms/step while `plan_rows` rejects most depth-2 drafts); refitted `step_cost` 1x 43.45 → 42.54, 4x 94.50 → 94.49 tok/s; existing `plan_rows` + `k=1` at 4 streams stays | `7eafcf24` |
| NemoChonk two-stage low-rank FP8 SVD draft LM head (rank 256, 64-block 2048-bin shortlist, exact BF16 rescore) | **adopted**: built on GPU at load (~100 ms, −384 MiB VRAM vs 4-bit copy); 1x MTP draft 5.08 → 2.93 ms/step, 42.11 → 43.45 tok/s (+3.2%); 4x MTP draft 2.71 → 2.03 ms/step, 94.50 tok/s (+2.2% vs baseline); 0 diffs vs `bench/ref` | `feat/nemo-pca-draft-head` |
| NemoChonk K-major activation-sparse clamped-ReLU² MoE W2 (0 B extra VRAM, exact warp-butterfly split-K=4) | **adopted**: bit-identical (`rowinv` T=16 0/256, `forwardcheck` tiny PASS, 1x/4x plain+MTP 0 diffs vs `bench/ref`); 1x plain 30.02 → 31.25 tok/s (+4.1%), 4x plain 82.16 → 86.06 (+4.7%), 4x MTP 92.43 → 95.33 (+3.1%), 8k decode 34.07 → 32.91 ms/tok (+3.5%), 8k prefill 3,900 tok/s (−0.8%); 3-tier `cnt` dispatch avoids register spills | `feat/nemo-sparse-w2` |
| NemoChonk decode expert RPB=32 grid balance, weight predecode in FP8 linear, exact GDN 3-update q/rec skip, 16-row indexer projection tile | **adopted** (small, bit-identical): 4-stream 90.4 → 90.4 tok/s, 1-stream 40.9 → 40.9, prefill 4,086 → 4,106 tok/s (q/rec skip −15 ms traffic; linear predecode and RPB32 neutral within noise) | this branch |
| NemoChonk decode router/grouping: single-warp select, packed-scan | **adopted**, outputs bit-identical: isolated router 8.4 → 4.1 µs/call (2.0×, full bit-pattern fuzz PASS incl. NaN/-0); grouping 3.4/6.0/16.9 → 1.8 µs at 1/4/16 rows (1.9–9.3×; within-expert scatter order differs, outputs unchanged because decode kernels write by original pair index). End to end 4x MTP +0.5% (6/6, noise 0.4%), 4x plain +0.1% (no difference); saved `bench/ref` IDENTICAL, `forwardcheck` tiny PASS, `rowinv` T=8/16, `detcheck` T=1/100, racecheck T=1 0 hazards, memcheck forwardcheck 0 errors | `005fd596` |
| NemoChonk prefill expert tile RN=32/64/256, tile-grid dispatch, tail-tile skip | **rejected** (measured): 8k prefill 4,086 → 3,020–4,064 tok/s; padded MMA and weight reloads are balanced near 86 TFLOP/s; smaller RN increases weight traffic, RN=256 loses occupancy/pipeline, runtime tail branches do not pay | this branch |
| NemoChonk prefill GDN chunk 32 → 64 | **rejected** (measured): 8k prefill 4,086 → 4,098 tok/s (noise), workspace grows ~2×; outputs matched the saved 1x reference | this branch |
| NemoChonk prefill sparse-attention union 8 → 16 query rows | **rejected** (measured): 8k prefill 4,086 → 2,508 tok/s; 512-thread block with 128-register output tile spills/occupancy drops | this branch |
| PHOTON hierarchical KV retrieval on NemoChonk | **rejected** (analysis): trained architecture (requires retraining, changes quality); exact inference-only coarse-to-fine indexer screening could only address the 1M-context indexer (0.6 ms at 8k/128k) and is not a lever on the weight-bound decode targets | ACL 2026 `2026.acl-long.1778`, `2512.20687` |

## n-gram table

| idea | outcome | pointer |
|---|---|---|
| `MADV_RANDOM`, 8-thread gather, next-chunk `WILLNEED` | **adopted**: prefill per 2k chunk at 64k 6.3 → 2.06 s (readahead read 200× the bytes) | 7106c9d |
| Overlap the gather with the previous step; mapped pinned rows | **adopted** | bc48edc, 827b8be |
| `O_DIRECT` / `io_uring` reads | **rejected**: −6.5% decode, frees no page cache (prefill's `WILLNEED` fills it anyway) | 03099ca; old: `crates/tenyak-model/src/ngram_table.rs` |
| …the same under memory pressure (8 × 128k) | **rejected**: page cache still +3.3%: a free hot-row cache (~22% hits) | c8a75d5 |
| Prefetch rows for draft tokens | **rejected**: −3.7% (~144 syscalls to hide a 0.154 ms gather) | f93ebc9 |
| Wider gather fan-out (rows/8) | **rejected**: −2.5% decode when warm; default stays rows/64 | — |
| Scheduler readahead of each prompt's next chunk | **adopted**: cold-table first token 28.0 → 17.3 s at 64k, 50.1 → 31.9 s at 128k (warm: 12.5, 26.3 s) | #67; old: `crates/tenyak-engine/src/scheduler/mod.rs` |
| Background prewarm of the whole table | **open**: readahead leaves 3.2 s at 8k, 4.8 s at 64k (first chunk), and decoding new text with the table cold costs +1.4 ms/token; the 20 GB FP8 table reads in 2.3 s on 16 threads | #67 |

## Prefill

| idea | outcome | pointer |
|---|---|---|
| Dense FP8 prefill tile 256×64 at N≥2048, or 128×128 at N=12288 | **rejected** (measured): 8k prefill 4,110 → 4,020 / 4,062 tok/s; the existing N≥8192 threshold is best | this branch |
| Tile-union tensor-core QSA attention, 16-row logical tile | **adopted**: 506 → 160 ms per 4096-row call; R=16 beats R=8 (9.45 vs 14.8 ms/layer) | ed8961e, 0e31e63; old: `kernels/tenyak_qsa_tc.cu` |
| TC attention: each warp packs the entries its tokens selected | **adopted**: 11.0 → 9.45 ms per layer per 8192-row chunk | 0e31e63; old: `kernels/tenyak_qsa_tc.cu` |
| FMA attention: half as many warps per block as D/32 | **adopted**: 254 ms per 2048-token chunk vs 404 (8 warps) and 309 (2 warps) at D=256 | e79af84; old: `kernels/tenyak_qsa.cu` |
| Vision tower attention on bf16 tensor cores | **adopted**: 33.2 → 9.8 ms attention at 640×480 (55.4 → 31.9 ms per image); the FMA kernel stays as `visioncheck`'s comparison | ec55e63; old: `crates/tenyak-cuda/src/vision.rs` |
| Tensor-core indexer scoring | **adopted**: 8.08 → 0.82 ms/layer at 8192 rows | c47f5c5; old: `kernels/tenyak_qsa.cu` |
| Indexer workspace slab-streaming | **rejected**: row-batched scores (R rows at a time) plus tile maxima shrink the workspace to 0.51 GiB with no re-scoring | #33 |
| Exact bucket-bound pruning in the indexer (tile-max: U = k-th largest 8-group max, keep tiles with max ≥ U) | **adopted**, bit-identical: 512k prefill 155.6 → 128.6 s (last 16,384-row chunk 6714 → 4723 ms; single samples); 1M indexer workspace 16.02 → 0.51 GiB | #33 |
| Re-score the surviving tiles instead of storing scores (lossless `tmax`-only + union-MMA rescore) | **adopted**, bit-identical (0 B extra VRAM): skips dense `scores` writes, unions surviving 8-key/8-group tiles per query block and rescores only the union on tensor cores (`max_vis > 196608` on NemoChonk, `max_groups >= 65536` on Qwen4). NemoChonk 256k `essay.txt` slope ~74 → ~40–50 ms per +16k (chunk 13 at 213k drops 5264 → 5230 ms, chunk 16 at 262k 5383 ms vs ~5560 ms dense; `memcheck` 0 errors, `racecheck` 0 hazards, 0 index diffs). Qwen4 FP8 256k `essay.txt` `qsa indexer` 5.084 → 4.652 s, chunk 16 3589.6 → 3487.5 ms (+2.9%, slope ~33.5 → ~23.9 ms/+16k; `qsa-exactcheck` `out_idx IDENTICAL` across 16,384 rows) | #33, `feat/dosa-indexer-prefill` |
| DoSA seed-threshold sparse writeback on NoPE NemoChonk (`arXiv:2610.13990`) | **rejected** (measured): 4,096-key local+sink seed has no recency bias on NoPE (`rope_head_dim=0`), so ~50% of keys pass `key >= tau` (`cnt` 15k–37k at 49k) and 3/8 layers overflow `cand_cap`; 128k `essay.txt` `qsa attention` 8.51 → 12.13 s | `feat/dosa-indexer-prefill` |
| DoSA++ 4-head → 1-head query folding (`alphaXiv:2612.dosa-plus-plus-sparse-attention`) | **rejected** (ceiling probe on GB10): with `H = 4` (vs 32/64 in GLM-5.2/DeepSeek-V3.2), `1h+tmax` saves only 5.6% over lossless `4h+tmax` on NemoChonk (1087 → 1027 ms/chunk at 512k) and 143–292 ms/chunk on Qwen4 (400 → 257 ms at 512k, 1153 → 861 ms at 1M) *before* probe, folding, and rerank overhead, while breaking bit-exactness | `feat/dosa-indexer-prefill` |
| Multi-block decode select (T ≤ 32, radix passes split over blocks) | **adopted**, bit-identical: 512k decode 34.83 → 29.79 ms/token, 128k 29.21 → 28.37 | #66 |
| GDN chunk 64 → 32 | **adopted**: smem ~90 → ~50 KiB, 2 blocks/SM | 9fb886f |
| GDN two-phase (parallel prepass + sequential scan, as upstream) | **adopted**: 566 → 523 ms/call | 032e3f0 |
| Time-parallel conv fused with the q/k/v split | **adopted**: 523 → 453 ms/call, bit-identical | 739fdd9 |
| GDN chunk math on tensor cores (bf16 / TF32 / 3xTF32) | **rejected**: bf16/TF32 change results; 3xTF32 no faster; 3 blocks/SM slower | — |
| Port FLA's chunk kernel (materialises h per chunk) | **rejected** (analysis): h would be 17 GB/layer at 1M | — |
| cp.async vectorised GDN gather | **adopted**: 604 → 564 ms per 4096-row call | 35b50d4 |
| Two-stream intra-sequence overlap (ISO), GDN ‖ MoE | **rejected**: 4.5–5.3%, not 10–20% — the kernels cannot share an SM (smem) | 929306b, `isogate` |
| Prefill chunk 2048 → 16384 | **adopted**: +6.6% at 32k over 8192; 32768 slower | c3324a7, fdf5d43 |
| Smaller chunk to touch fewer experts | **rejected**: 512 → 1447 vs 4096 → 1843 tok/s; 128 rows already hit ~98% of experts | fdf5d43 |
| MoE BM=128 + 3-stage cp.async + swizzle | **adopted**: 465 → 419 ms per 4096-row call (BM=128 alone was slower) | 9821aca |
| Deterministic per-pair MoE combine (no atomics) | **adopted** | 9821aca |
| MoE down-weight L2 prefetch | **rejected**: every variant | — |
| W8A8 FP8 MMA for MoE prefill | **rejected**: no ceiling to raise, the MoE runs at 15–33 of 103 TFLOP/s | #23 |
| Widen FP8 decode GEMV loads | **rejected**: FP8 already 207–224 GB/s; ≤ 0.26–0.55 ms/token for losing bitwise identity | #22 |
| Remaining prefill kernel headroom: MoE tile (true BM=64 needs a templated `TP_BM`), HC, combine, GDN prepass | **open**: ~1.45× above the GEMM roofs; estimated 15–70 ms per 8192-row chunk each | #29 |
| Sector-aware expert staging (FP8 MoE; Inkling NVFP4/MXFP8 block scales) | **rejected** (measured): loads are sector-exact; DRAM traffic 1.00–1.05× the bytes needed (FP8 gate/up 1.16×, from re-read activations: ≤ 2.5% of prefill); memory throughput 30–50% | #67 |
| Pin the cuBLASLt picks: the first process to tune a shape decided which algorithm ran (#141) | **adopted**: the cached picks of the gate workload's 30 live shapes are checked in per GPU and cuBLASLt version (9,143 rows, `tools/ltpins.py`), outputs unchanged on this host (`detcheck`, `nllcheck`, `bench/ref`); 15 rows moved to a candidate 1.03–1.65× faster on that GEMM in two runs with the same result bits (same split-K, ≥ 8 operand draws and ≥ 10⁶ outputs). One draw is too weak a test: it passed six picks that give other bits | #141, 9db81b8 |
| Take the faster cuBLASLt picks that change result bits (#141) | **rejected** (measured, NO-GO): seven rows 1.05–1.34× faster per GEMM (`ltcheck --tune`, two runs), but 16k prefill at chunk 8192 is unchanged (+0.0% to +0.2%, noise 0.3–0.4%; none of the rows runs at M = 8192). NLL within ±0.005 of the parent at chunks 32, 1024 and 2048 | #141, measured at 370741a, not merged |
| Fused hyper-connection prefill (2 kernels per mix) | **adopted**: 218 → 91 ms per 4096-row call | 3d1cc96 |
| `hc_post` fused into the next down projection | **rejected**: 4.44 vs 2.70 + 1.92 ms, no end-to-end gain | fccb1fe |
| HC tile sweep (BMX, stages) | **rejected**: defaults best (3.81 ms vs 3.96–4.82) | old: `kernels/tenyak_hc.cu` |
| QSA TC attention: 3-stage K/V pipeline; 64-group scorer tiles | **rejected**: no gain; does not fit 99 KB smem | — |
| Coded tensor-core GEMM for M > 16 (drop raw BF16) | **rejected** (measured, NO-GO; bar ≤ 1.02× cuBLASLt): the coded `mma.sync` GEMM takes 1.10–1.59× cuBLASLt's time at M=32 and 1.6–3.2× at M ≥ 128 on A in_proj_qkv / B in_proj_z / C out_proj (its raw twin is already 1.10–1.32× the best cuBLASLt candidate at M ≥ 1024; the T=1 layout is no faster: decode, not sectors); only `lm_head` wins, at M=32 (0.85×). Decode-to-scratch + cuBLASLt (bit-identical): +4–9% at M ≥ 8192 (prefill +1.37% at 8192, +0.66% at 16384), 1.4–1.7× at M=1024. Side result: `coded_max_m(2)` 8 → 16 pays (KS-2 coded / raw 0.87–0.94 at M=9–16; done in #140) | #74, 223a75d |
| Skip final-layer tail on unsampled prefill rows | **rejected** (profile + analysis): ≈22 ms after QSA, ≈31.5 ms including QSA per 1503 ms 8k chunk (1.5–2.1% ceiling). Compaction changes M and needs large-M matching kernels to preserve exactness | #173, `adef3532` |
| Fold prefill shared expert into routed MoE | **rejected** (profile + analysis): ≈40 ms per 8k chunk (1.0 ms/layer ×40, 2.7%). Proposed folds risk changing `sh_out` or router bits under the current output contract | #173, `adef3532` |

## Speculative decoding

| idea | outcome | pointer |
|---|---|---|
| MTP head, k=1, whole-forward rollback | **rejected**: 0.92× on real text; random-id prompts faked 1.64× | b729ba6 |
| On rejection, replay only the stateful ops | **adopted**: rollback 6.0 → 0.87 ms/step, bit-exact | 9e37917; old: `crates/tenyak-engine/src/spec.rs` |
| DeltaNet snapshot inside the kernel | **adopted**: prose k=1 26.58 → 23.48 ms/token | 827b8be |
| Per-row DeltaNet states (vLLM) / inverting the delta rule | **superseded** by stateful replay (inversion is unstable as β → 1) | — |
| Recurrent GDN for short verify segments | **adopted**: verify 58.22 → 54.56 ms/step | fb023fd |
| Global `pre_fc_norm_hidden` RMS (vLLM) vs per-stream (llama.cpp) | **adopted** global: k=3 accept 1.254 vs 0.816; k=1 inside noise | DESIGN §2.3; old: `crates/tenyak-engine/src/arch/qwen4/mtp.rs` |
| MTP k=2 default with the `1207` head | **adopted**: prose 31.9 → 43.7 tok/s BF16, 36.8 → 56.7 FP8 | f66f768 |
| Accept a draft iff the request's sampler picks it | **adopted**: exact for greedy and sampled (greedy match under T=1 had been a bug) | a30aa25 |
| True rejection sampling against the draft distribution | **rejected** (analysis): breaks token-exactness; zero gain for argmax MTP; DFlash2 has no `q` | #28 |
| Verify drafts inside prefill-carrying steps | **rejected** (analysis): breaks plain/spec schedule identity; ~8.4 → 15 tok/s trade, needs M=32 | #27 |
| Lift the 16-row verify cap (row invariance at M=32) | **rejected** (measured #147): cap does not bind at 4 streams (DFlash2 +41%, MTP +17%), 8 (+18/+13), 12 (+5.8/+2.3); 13–15 are net negative and ≥16 disables speculation. 16-row row-invariance is the exactness limit; DFlash2 plain 16/32 streams 114/186 tok/s | #26, #147 |
| Skip multi-sequence speculation below 4 spare rows | **adopted**: 15 streams DFlash2 103.2→110.9 tok/s (plain 110.9), 13/14/16 also recover; 4/8/12 unchanged; drain resumes at ≤12, exact plain match | #147 |
| Lazy MTP head sync when multi-speculation is disabled | **open** (measured #147): MTP with spec_k>0 pays ~5% at ≥16 streams even with zero spec steps (17 streams 113.6 vs 119.1 with spec-k 0); lazy sync needs recovery semantics and cache/fork care | #147 |
| Better DFlash2 stopping rule / calibrated planner acceptance | **open**: top-16 confidence over-estimates, but scaling it down measured worse | — |
| DFlash2 as the default drafter | **adopted**: `tenyak-serve --drafter auto` (default) picks `models/dflash2` when it sits next to the model, else the MTP head; `--drafter mtp\|off\|dflash2`, `--drafter-dir`. Greedy `/v1/chat/completions` identical under every choice (agent-edit, 611 tokens); plain 31.9 → 59.5 tok/s, MTP 56.0; at 1M context the plan drops the head (−2.9 GiB planned, weights 67.7 → 66.1 GiB). Multibench, agent prompts: DFlash2 vs MTP `write` 74.9 vs 57.2, `edit` 60.4 vs 55.4, `final` 52.8 vs 49.0, but `plan` 54.4 vs 56.4 and `short` 55.4 vs 57.5 (the MTP head with the control slice wins the shortest turns); `write.ids` 43.4 vs 42.3, `code.ids` 55.6 vs 48.8 | #57 |
| Tree drafting (EAGLE-2 / SpecInfer) | **rejected** (analysis): a node costs ~8.4 ms; needs top-2 coverage ≥ 0.78 | — |
| Published 2–3× MTP speedups on this model | **rejected** (analysis): tokens/step, random ids or a dense 27B; real wall-clock 1.05–1.35× | — |
| An acceptance bug in our head | **rejected**: α₁ 0.68, flat over context, matches published real-text figures | 315a0ba |
| Batched speculation, one verify for all streams | **adopted**: 4 chat streams 67.9 → 81.5 (MTP) / 87.8 (DFlash2) tok/s | 405e9f8 |
| Second MTP draft per stream in multi-stream steps | **adopted** at ≤ 2 streams: 63.8 → 64.8 tok/s; at 4, 81.5 → 80.7 | `TENYAK_SPEC_MTP_K` |
| Inkling speculative cost model refit | **rejected** (measured): after #69, DSpark is faster than plain at 4x (+0.9%) and 1x (+3.8%) but 10.7% slower at ctx8k4x (64.7 → 57.8 tok/s); the 428-sample verify trace fits A 15.64 ms, B 1.043 ms, which was no difference from 18.0,1.1 in all three cells (≤0.1%), and the committed fit still confirmed 10.5% slower at ctx8k4x; defaults stay 18.0,1.1. The `verify_ms` trace ships. | #135 |
| Draft over a per-request 64k-id prefix | **adopted**: reads a quarter of `lm_head`; widens for e.g. Chinese | 12008dd |
| Static 32k draft vocabulary | **rejected**: 20.38 vs 20.53 ms/token; acceptance loss offsets the read | fccb1fe |
| DFlash2 drafter over the control-token slice | **adopted** (fixed in 4861c73); measured on the agent prompts: +3.9% geomean, but +0.3–0.8% on the long `edit`/`write` turns and +13% on the 48-token `short` turn (`spec_steps` 19 → 16); chat prompts −0.5…−0.1% | 18af23b, #58; old: `crates/tenyak-engine/src/arch/qwen4/dflash.rs` |
| MTP head over the control-token slice | **adopted**: +6.3% geomean on the agent prompts (`plan` 16 → 13 steps, `short` 19 → 17), +0.6% on `edit`/`write`, −0.2% `final`; `write.ids` −0.49% (516 vs 514 steps), `code.ids` 0.0%; one more 276-column GEMM per draft | #58; old: `crates/tenyak-engine/src/arch/qwen4/mtp.rs` |
| DFlash2 suffix tail stitching (`TENYAK_LOOKUP_STITCH=1`) | **adopted, opt-in** (measured): search history for the tail of the DFlash2 proposal (+ recent context for short drafts), append the continuation; cumulative P(m+j)=P(m)·q^j, ambiguity declines, no periodic wrap. Qwen4 BF16 DFlash2 decode256 2 interleaved rounds, steady tok/s over ordinary lookup: Rust edit 53.56→55.20 (+3.1%), write 60.34→62.46 (+3.5%), diff 60.91→62.36 (+2.4%); Python edit 68.57→66.56 (−2.9%), code 69.60→69.33 (−0.4%), structured 73.73→73.80 (neutral), 2-stream 73.78→73.81 (neutral), 4-stream 100.70→99.39 (−1.3%). Saved plain-token comparisons identical (single prompts + 4-stream); `schedcheck --spec-only` passes with stitching enabled, though its synthetic prompts did not trigger a stitch event; default off | #146 |
| Prompt lookup inside the 16-row verify (`TENYAK_LOOKUP=1`) | **adopted, opt-in** (default off): token-identical to plain everywhere (`schedcheck --spec-only`, `rowinv --t 16`, `multibench --cmp`, gate sets). DFlash2, 1 stream, tok/s: Rust edit `agent-edit-rs` 64.95 → 75.35 (+16.0%, 176 → 139 steps), Python edit `agent-edit` 60.14 → 64.22 (+6.8%), `agent-write` +0.7%, unified diff `agent-diff` −4.4% (103 → 108 steps), copy-prompt geomean **+4.5%** (skipping the model's draft on a strong, proven match: +5.0%, within noise; that option is removed) (adopt default-on needed +8%, the issue's "edits ≥ 1.5×" is not met); controls `fresh` −0.1%, `final` +1.7%, `write.ids` −0.5%, `code.ids` 0.0%. 2 agent streams +4.0% (DFlash2) / +5.9% (MTP), 4 agent streams +0.2% / +4.9%, gate 2x +0.2% / +1.8%, 4x −1.1% / −0.2%. Grid (min 4/6/8 × k 7/15 × skip-draft) on `edit`+`write`: best min 6, k 15 (+4.0% geomean, skip-draft +0.2 pt, noise) | #61; old: `crates/tenyak-engine/src/scheduler/spec.rs` |
| Prompt lookup on Inkling (`TENYAK_LOOKUP=1`) | **rejected** (measured): DSpark agent1x 77.2 → 89.0 tok/s (+15.4%, B faster), agent4x 112.1 → 109.7 (−2.2%, B slower) against the rule that agent4x must not be slower; Qwen4 MTP control agent4x 124.5 → 125.8 (+1.1%), agent1x 72.9 → 71.4 (−2.0%, B slower). The capability stays off; the const assert and schedcheck generalisation stay. Negative control: an unclipped 32-draft lookup was refused (`sequence row count 33 exceeds SWA_RING_SLACK (32)`) and `schedcheck` failed; `verifycheck` TI and IN pass the SWA ring wrap. | #134 |
| HC small kernels up to 16 rows (row invariance) | **adopted**: required for exactness — 3+ row verifies had flipped near-ties | ec0b033, 405e9f8 |
| DFlash2 block-diffusion drafter | **adopted** (opt-in): 18.9 ms/token over 7 chat prompts, 1.67× plain, 1.24× MTP | 115e232 |
| DFlash2 tap = `hc.{L+1}.attn_mixed` | **adopted**: the only one of 7 candidates with sane acceptance | `dflash.rs` |
| DFlash2 card's 4.35 accept length | **rejected** (analysis): pooled math/code tokens/step; our chat prose 2.2–2.6 | — |
| Cut the DFlash2 draft at confidence product τ | **adopted**: τ = 0.3 (0.15–0.5 within ~1 ms); block 8 best with it | `TENYAK_DF_TAU` |
| FP8 DFlash2 drafter + FP8 skinny GEMM | **adopted**: −8.0% ms/token, acceptance unchanged; no gain at 4 streams | 807e606, v0.6.0 |
| DFlash2 FP8 drafter as the default | **rejected as default; kept as an opt-in** (`TENYAK_DFLASH_FP8=1`). 1× +3.9% FP8 / +2.2% BF16, agent 1× +2.2% / +1.9%, 2× and 4× neutral, exact. Failed the memory condition: +0.355 GiB, and FP8/bf16 4 × 704k from 115.8 GiB free kept dense weights above 8 GiB in 0 of 2 runs against 2 of 2. The earlier opt-in quantised with a scalar loop (about 8 s of start-up and a 3.4 s stall on the first draft); a 65,536-entry lookup at load removed both. One earlier unmatched run from 116.66 GiB dropped HC; its log was overwritten and the cause is not established. | #110 |
| CUDA graph for the DFlash2 draft | **rejected**: already GPU-busy at 228 GB/s, the DRAM roof | fccb1fe |
| Head-indexer top-k reuse across draft steps; last draft's `lm_head` merged into the verify | **open**: estimated ~3% and ~4.6 ms at k ≥ 2; never tried | — |

## Boot and memory

| idea | outcome | pointer |
|---|---|---|
| Parallel weight promotion (12 threads) | **adopted**: cold 2k-prompt first token 100 → 27 s | e9c9bdb |
| Per-expert partial residency (VMM slices) | **adopted**: cold first token ~2.4 s | 3393d1d |
| Staged `O_DIRECT` → pinned → DMA promotion | **adopted**: cold fully resident 8.19 s (BF16). `tools/coldboot-repeat` had set 12 threads and a 48-shard read-ahead window; it now runs the defaults, 16 and 24, and staged promotion never used the window | 7b9fb5b; old: `crates/tenyak-model/src/store.rs` |
| Fuse Inkling attention projections at load | **adopted**: +0.89 GiB headroom | #133 |
| Runtime memory ledger (plan vs driver vs host) | **adopted**: names planned and driver bytes; #208 attributed the steady residual within 0.5 GiB (no measured cross-process driver retention; double-count fix plus reclaimable counters) and kept the calibrated reserve | #114, #208 |
| Per-slot KV floor inside the pooled cache | **adopted**: `--kv-slot-floor N` keeps per-slot floors under a shared budget | #136 |
| Pooled KV live-memory growth guard | **adopted**: releases idle pages under 8 GiB, refuses growth under 1 GiB | #185 |
| `posix_fadvise` eviction of promoted source pages | **adopted**: memory accounting, not speed (`MADV_DONTNEED` keeps the page cache) | ec7b767 |
| Weight holder process + CUDA IPC | **adopted**: warm first token 0.84 s | `tenyak-hold` |
| Slab allocator | **rejected**: 19.9 → 36.7 s; for small tensors saves ~13 MiB | aae07f4, 8c9fd21 |
| THP-backed zero-copy mapping | **rejected**: 162.9 vs 157.8 GB/s; device memory 222 | 46c3d86 |
| Managed memory + `cudaMemAdvise` | **rejected** (analysis): ~165 vs 241 GB/s device | — |
| Prefix caching on the fixed-size recurrent state | **adopted**: 64k next-turn TTFT 13.4 → 0.30 s | 85fa1d9 |
| fp8 / nvfp4 KV cache | **adopted**: fp8 within bf16 noise at 1.89× tokens; nvfp4 3.14×, ~2 points lower agreement (experimental) | v0.6.0 |
| DSpark full-attention KV follows FP8 | **adopted**. Saves 7.75 GiB at 4 × 1M. The 740,902-token maxctx run kept 11.13 GiB free with zero errors. Greedy draft acceptance at 128k was 62.10% → 60.21% over 413 generated tokens per arm and at 512k was 51.71% → 51.88% over 274. | #132 |
| Quantised indexer pooled keys | **open**: 3% more tokens; changes selections | — |
| GDN state in bf16 | **open**: halves 61.6 MiB/stream; a numerics change | — |
| Prefix snapshot-pool fairness; live-end resume from a busy slot | **open** | #59 |
| Overlap engine construction with first cold reads | **open**: cold 2k first forward 7.8 s vs 6.3 s read floor | — |

## Serving

| idea | outcome | pointer |
|---|---|---|
| M-RoPE rotary rows for image tokens, separate from KV rows | **adopted**: against HF bf16 the rotary rows are exact, 48/48 greedy tokens match and the mean absolute logit difference is 0.50 (0.63 with image tokens at plain positions) | 5d24575; old: `crates/tenyak-engine/src/forward.rs` |
| Cache the token ids of chat segments | **adopted**: encoding a 64k-token history 20 ms → 0.75 ms on the next turn | #67 |
| Gate the latency a decoding agent feels while a 64k prompt is prefilled beside it | **adopted** (`multibench --mixed`, #105): three agent turns decode while an uncached 64k prompt arrives; per preset the agents' overlap ITL p99 526 / 390 / 602 ms (BF16 / FP8 / Inkling) against 158 / 122 / 127 ms alone, and the pasted prompt's TTFT 36.5 / 27.2 / 35.9 s. The agents' tokens equal the agents-only run, so the row cannot hide a correctness change. Feeds the latency-aware prefill/decode mix and async NVMe restore items | #105 |

## Corrections to earlier claims

| claim | measured |
|---|---|
| FP8 decode GEMV at 160–200 GB/s | 207–224 GB/s (BF16 223–234); widening loads is worth ≤ 0.26–0.55 ms/token |
| MoE BM=64 prefill tile 12% slower | void: the knob never changed the kernel. Untested |
| Uniform-router expert count at B=32 (163/layer) | real routing touches 56–64 experts/layer |
| 16 n-gram rows per token | 13.47 on real prose |
| The indexer is minor in prefill | 9.5% at 128k, 30% at 512k, 48% at 1M |
| 32-stream prefill only 2.97× over sequential is a scheduling bug | expected: a 2k chunk already reads all 256 experts (298.8 ms vs ~290 ms floor), nothing left to amortise |
| QSA tie-break decides many selections | only 0.01–0.02% of rows have a real tie |
| `memplan`: 4 × 512k fits with BF16 weights | it does not (129.2 of 121.7 GiB); it now counts the n-gram table and `MemAvailable` |
| "The 4th MTP draft is never accepted" | under-powered sample; the `1207` head gains to k=3–4 on code |
| Decode floor ~33 ms at 1790 launches | measured 31.9 ms at 8k, ~1350 launches |
| `refdata/prompts/prompt-16k.txt` is prose | it is 16,384 token ids, one per line |
| FP8 halves the MoE prefill time | ncu at T = 4096: gate/up 5.84 → 3.81 ms, down 3.42 → 2.40 ms (about −33%, base clock) |
| No `ncu`: perf counters need root | they work unprivileged (`RmProfilingAdminOnly: 0`); GB10 has no `dram__*` metrics |
| Next-turn TTFT 0.21 s at 64k | engine only (`prefixbench` submits ids); a server also encodes the history: 20 ms before the segment cache |

## Quality gates and their limits

| gate | floor | catches |
|---|---|---|
| `nllcheck` argmax + NLL shift | 92.1–92.7% agreement (chunk 1024 vs 2048) | gross errors; large-T fast paths sit inside the floor (92.32%) |
| `nllcheck` KLD | 2.8e-2 mean, 2.4e-1 p99 | format changes (nvfp4 without block scales: 44× the floor); misses a 1.1× scale bug |
| `kvqcheck` | bit-exact against a host reference | quantiser bugs that KLD misses |
