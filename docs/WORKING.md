# Working agreement — tenyak

Read this before touching anything. It is the shared context for every agent
working in this repo, including delegated ones. `docs/BACKLOG.md` has the
item list and the verified baseline; `docs/BENCH.md` has measured numbers;
`docs/DESIGN.md` has the model architecture.

## What this is

A Rust + CUDA inference engine for the NVIDIA DGX Spark: a single GB10
(Grace Blackwell, sm_121, CUDA 13.0, aarch64, 20 CPU cores, **121.6 GiB
unified memory, no swap**). It is meant to host more than one model; the
first is **Qwen/Qwen4-35B-A3B**, and most of the code and every number in
these docs is about it. It runs from two checkpoints: the BF16 release and
**Qwen/Qwen4-35B-A3B-FP8** (FP8 routed experts and n-gram table; see
"Weight formats" in `docs/DESIGN.md`). More models and quantisations will
follow, and **adding one must not cost an existing model a feature or any
performance**: `tools/gate` holds every checkpoint present to its correctness,
exactness and perf baseline. Streaming the n-gram table from disk is fine.

The goals for Qwen4-35B-A3B, in the user's words: best performance and quality for

* **1 stream at 1M context**, and
* **4 concurrent streams at 512k context each**,

across cold boot, warm boot, prefill and decode, with vision and MTP working.

## The machine has exactly one GPU and one memory pool

This is the constraint that shapes all parallel work.

* GPU allocations and host allocations come out of the same 121.6 GiB.
* The real checkpoint is 105.84 GiB on disk and **67.7 GiB resident** once
  warmed (60.0 GiB routed experts + 4.2 GiB dense + 1.9 GiB embed/lm_head +
  1.6 GiB MTP). The 38.15 GiB n-gram PLE table is never copied; it is streamed
  per token from the mmap and lives in the page cache.
* The FP8 checkpoint (`models/qwen4-35b-a3b-fp8`) is 54.6 GiB on disk and
  **37.0 GiB resident** (30.0 GiB FP8 routed experts); its n-gram table is
  19.07 GiB of E4M3 rows.
* **Two processes cannot both load the real checkpoint.** They will not fit.
* Any timing taken while another process is on the GPU is worthless.

So: **every command that touches the GPU runs through `tools/gpu`.**

```bash
tools/gpu ./target/release/opstest                      # short correctness run
tools/gpu --exclusive ./target/release/ctxbench ...     # benchmark: exclusive
```

`tools/gpu` takes two flock leases, always in the same order:

* `tmp/gpu.bench.lock` — benchmarks take it exclusive, short runs shared. A
  benchmark waits for running short runs to drain and blocks new ones for its
  whole duration.
* `tmp/gpu.lock` — exclusive for everyone, so no two GPU processes ever run at
  the same instant.

The leases are advisory. They only work because everyone uses them.

**Do not run a long benchmark unless the task explicitly asks for one.** The
parent thread owns the long-context benchmarks (512k / 1M) and holds the bench
lease for them. A delegated task should use short correctness runs only, and
should prefer the tiny oracle model (`tools/oracle/tiny-model-stacked`) over the
real checkpoint whenever the tiny model can answer the question — it loads in
milliseconds instead of a minute and costs almost no memory.

## Building

```bash
export PATH=/usr/local/cuda-13.0/bin:$PATH
export TENYAK_KERNEL_DIR=$PWD/kernels
cargo build --release --workspace
```

`build.rs` compiles every `.cu` in `kernels/`. `TENYAK_KERNEL_FILES=a.cu,b.cu`
pins a subset (for when a kernel elsewhere is half-written); a pinned list
that omits a file another one calls fails at link time.

**If you are working in a git worktree, use your own build directory:**

```bash
export CARGO_TARGET_DIR=$PWD/target
```

so concurrent agents do not serialise on one cargo lock or clobber each other's
binaries. And recreate the symlinks a worktree does not inherit:

```bash
ln -sfn <main checkout>/models models
ln -sfn <main checkout>/tmp tmp
```

## Environment traps that have already cost hours

* **Never use `/tmp`.** It is a ramdisk and is lost on reboot. Use the
  gitignored `tmp/` inside the project for scratch. Reference data (goldens,
  corpora, the oracle venv) lives in `refdata/`, never in `tmp/`: `tmp/` is
  wiped by cleanups, `refdata/` is not (see `docs/DEVELOPING.md`).
* `TENYAK_MAX_LAYERS` makes `forward` return empty logits — never set it for a
  check that needs logits.
* `ctxbench` must allocate `len + decode` for the state pool or decode panics
  with `"sequence length N exceeds max_len N-1"`.
* The safetensors numpy loader returns a `bfloat16` dtype numpy cannot use;
  load with `safe_open(path, 'pt')` and `.float()`.
* A long `python -c` heredoc containing the word "delete" is blocked by the
  permission gate. Write the script to `tmp/` and run it.
* Do not `git add -A` inside a worktree: `models` and `tmp` are symlinks to the
  parent checkout. Add explicit paths.
* **Never edit a running bash script.** Bash reads a script incrementally by
  byte offset, so rewriting one that is executing makes it run garbage from the
  new text. This silently corrupted a `tools/baseline` run. Write a new file, or
  wait for the run to finish.
* **Do not install `torchvision` into `refdata/venv-oracle`.** The checkpoint's
  `preprocessor_config.json` names `Qwen2VLImageProcessorFast`, but the oracle
  venv has no torchvision, so `AutoImageProcessor` resolves to the PIL backend
  — and that PIL path is what the committed vision goldens were produced with.
  The torchvision bicubic is *not* Pillow's, so adding torchvision would
  silently move every vision golden.
* **`refdata/prompts/prompt-16k.txt` is 16,384 token ids, one per line — not prose.**
  `docs/BENCH.md` and `docs/MTP.md` both call it "a real-text prompt (Paul
  Graham essays)"; it is not. `tools/refbench/detok.py` turns it back into text.
* **`text_config.eos_token_id` is 248044 (`<|endoftext|>`), not the chat
  terminator `<|im_end|>` (248046).** `generation_config.eos_token_id` is
  `[248046, 248044]`. A serve layer that stops on `Engine::eos()` alone runs
  past `<|im_end|>`; `tenyak-serve` stops on all three sources.
* **The `Engine` is `!Send`** — it holds raw CUDA handles. It must be
  constructed on the thread that uses it, which is why `tenyak-serve` builds it
  inside the worker thread rather than handing it over a channel.
* **The tiny oracle model cannot be given the real tokenizer's control tokens.**
  `CoreBpe::new` requires all 256 byte values as mergeable ranks and places the
  reserved slots at `[num_base, num_base+276)`, so a 256-wide model can never
  carry them. `tenyak-serve`'s `mktinytok` generates a byte-level tokenizer
  instead, and the chat template's delimiters come out as ordinary ASCII.

## Measuring

The stage profiler splits a forward into named stages. `TENYAK_PROFILE=1` is
host-side only and never synchronises, so it is safe inside a benchmark — but
the host returns from a forward long before the GPU has finished, which is how a
73 s prefill looks like 4 s of work. `TENYAK_GPUPROF=1` additionally syncs at
every stage boundary and reports real GPU time; it costs throughput, so use it
for attribution, not for headline numbers. `ctxbench` prints separate prefill
and decode profiles; read **pass 2**, since pass 1 includes the cold weight load.

`TENYAK_WARM` selects the cold-start strategy: `0` promote strictly on demand,
`1` bounded-window parallel prefetch + promote (default), `2` unbounded
prefault of everything. Mode 2 is the control and is expected to lose — see
`ModelStore::spawn_warmer_with_prefetch`. `TENYAK_NGRAM_THREADS` sets the gather
thread count (default 8).

`tools/coldcache` evicts the weight page cache with `posix_fadvise(DONTNEED)`,
which needs no root — this box has no passwordless sudo, so
`/proc/sys/vm/drop_caches` is not available. `tools/coldboot` measures cold
start, and deliberately evicts *inside* the exclusive lease: evicting first and
then waiting for the GPU lets another process warm the cache, which invalidated
one sweep before it was caught.

## Warm boot: the weight holder

```bash
tools/gpu ./target/release/tenyak-hold models/qwen4-35b-a3b &   # ~10 s, holds 67.7 GiB
./target/release/ctxbench models/qwen4-35b-a3b ...               # maps it in ~0.7 s
kill <holder pid>                                                # by PID, never pkill -f
```

The holder copies every weight except the n-gram table into one device
allocation and publishes its CUDA IPC handle in `/dev/shm/tenyak-hold-*`. Any
engine opening the same model directory imports it read-only. **While it runs,
67.7 GiB is taken**: an engine with `TENYAK_HOLD=0`, or a second checkpoint, or
a PyTorch reference, will not fit beside it. Stop it before a cold-boot
measurement or anything memory-hungry.

## Profiling under PDL

Decode kernels use programmatic dependent launch: each kernel loads its weights
before `griddepcontrol.wait`, so short kernels hide underneath the next GEMV's
prefetch. Consequences:

* A stage profile with PDL on attributes time to the wrong kernels. For each
  kernel's standalone duration profile with `TENYAK_PDL=0`
  (`tools/prof/decprof NAME [ENV]`, `tools/prof/preprof NAME LEN CHUNK [ENV]`;
  `tools/prof/marg.py` computes marginal costs).
* Deleting a small kernel often gives **zero** decode gain with PDL on. Judge a
  decode change with PDL on; judge where time goes with it off.

## Bit-exactness check for "should be identical" changes

```bash
git stash; cargo build --release ...
tools/gpu ./target/release/detcheck models/qwen4-35b-a3b --t 400 --runs 1 --nocap --dump tmp/det_400.bin
git stash pop; cargo build --release ...
tools/gpu ./target/release/detcheck models/qwen4-35b-a3b --t 400 --runs 1 --nocap --cmp tmp/det_400.bin
```

Use T = 1 (decode split), T = 20 (mid path) and T = 400 (pipelined MoE ≥ 256,
tensor-core QSA ≥ 64). `detcheck`'s engine has a 512-token context, so `--t`
must be ≤ 512. **`forwardcheck` does not reach the tensor-core QSA path**
(its prompts are shorter than 64 rows); the QSA self-checks below are how that
path is validated.

**Speculative decoding must stay bit-identical to plain decoding.** A verify
runs T rows in one forward; every kernel on that path must compute row i the
same way it would in a one-row forward, or a near-tie flips. Check with
`rowinv` (row i of a T-row forward vs the i-th of T one-row forwards, every
capture and the logits) and end to end with `schedbench --save` (k=0) then
`--cmp` (speculative), on chat prompts — `bench/prompts/*.ids`, scripts
`bench/prompts/sched2.sh`:

```bash
tools/gpu ./target/release/rowinv models/qwen4-35b-a3b --prompt bench/prompts/math.ids --cont bench/prompts/math.sched0 --skip 148 --t 8
TENYAK_SPEC_K=0 ./target/release/schedbench M --prompt P --len N --decode 256 --save ref.txt
TENYAK_DFLASH=models/dflash2 ./target/release/schedbench M --prompt P --len N --decode 256 --cmp ref.txt
```

**Changes that are allowed to round differently** (a moved bf16 rounding
point, a new reduction order) are judged at the logits, against the noise
floor of a change that is known to be harmless — a different prefill chunk:

```bash
TENYAK_HC_FUSED=0 ./target/release/nllcheck M --ids refdata/prompts/essay.ids --chunk 2048 --n 6144 --save ref.txt
./target/release/nllcheck M --ids refdata/prompts/essay.ids --chunk 2048 --n 6144 --cmp ref.txt          # the change
TENYAK_HC_FUSED=0 ./target/release/nllcheck M --ids refdata/prompts/essay.ids --chunk 1024 --n 6144 --cmp ref.txt  # noise floor
```

`refdata/prompts/essay.ids` is `refdata/prompts/essay.txt` encoded with `tenyak-tokenize encode
--ordinary` (7000 ids). On raw essay text (ppl ~8) the noise floor is 92.4% argmax agreement and
mean NLL within ±0.005; per-position |ΔNLL| ~0.14 is normal for this model
(MoE routing flips amplify bf16 noise — the HF reference and the engine agree
on the mean to 0.03 but on argmax only 84–91% of positions). `causalcheck`
diffs every capture of an n1-row prefill against the first n1 rows of an
n2-row one, to tell a causality leak (a jump) from that amplification
(steady growth from rel ~1e-5).

**Do not judge the model's quality on text inside a user turn.**
`<|im_start|>user\n` + an essay scores NLL ~4.4 in both the engine and the HF
reference, against ~2.0 for the same text raw or in an assistant turn: the
model is not trained to predict user text.

Do not measure acceptance on raw-text greedy continuations: they fall into
repetition loops that any drafter predicts, which is how DFlash2's first
accept lengths came out ~1 token/step too high.

## Knobs

| variable | default | effect |
|---|---|---|
| `TENYAK_SPEC_K` | 1 | MTP draft length in the scheduler; 0 = speculation off (MTP or DFlash2), max 7 |
| `TENYAK_DFLASH_FP8` | off | `1` quantises the DFlash2 drafter and its 64k `lm_head` draft slice to FP8 and routes them through `k_skinny_fp8`. Measured 20.70 → 19.06 ms/token (8.0%) at 1 stream, acceptance unchanged, **token-identical** — only proposal quality changes, target verification stays exact. Requires `TENYAK_DFLASH` |
| `TENYAK_MTP` | auto | force the MTP head on (`1`/`true`) or off (`0`/`false`). Unset, the head loads unless `TENYAK_DFLASH` is set, in which case it is skipped (3.5 GiB saved). Set it for A/B measurement |
| `TENYAK_CUDA_BLOCK` | off | `1` uses blocking stream sync instead of the default spin-wait. Measured ~2% slower, so the spin default stands |
| `TENYAK_NGRAM_DIRECT` | off | `1` reads the n-gram table with O_DIRECT instead of the page cache. Frees no usable RAM on GB10 and costs ~6.5%, so page cache is the default |
| `TENYAK_NGRAM_MIN_ROWS_PER_THREAD` | 64 | rows per thread before the n-gram gather fans out. 64 means a decode token's 16 rows gather on one thread; set 8 for a workload whose table genuinely does not fit in page cache |
| `TENYAK_MOE_NARROW_MAX_T` | 255 | largest T on the narrow (BM=16) MoE tile. Set 8 to restore the old behaviour for A/B. Measured **+1.4%** at B=32 |
| `TENYAK_LOGITS_THREADS` | 1 | threads used to widen the pinned bf16 logits staging to f32. Widening in parallel measured as noise, so 1 is the default |
| `TENYAK_QSA_TIE_COUNT` | off | `1` counts rows where more groups tie at the indexer threshold than the tie-break takes (`n_eq > need`). Diagnostic for #33; ~0.01–0.02% of rows |
| `TENYAK_KV_DTYPE` | bf16 | KV cache format for benches and checks: `bf16`, `fp8` or `nvfp4`. The server's equivalent is `--kv-cache-dtype` |
| `TENYAK_MTP_DRAFT_VOCAB` | per-request | force the draft `lm_head` column count |
| `TENYAK_DFLASH=<dir>` | off | load the DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`); speculative steps then draft with it instead of the MTP head |
| `TENYAK_DFLASH_BLOCK` | 8 | DFlash2 block length (drafts up to block − 1 tokens), 2..8 |
| `TENYAK_DF_TAU` | 0.3 | verify a DFlash2 draft only while the product of its tokens' confidences stays ≥ this; 0 verifies the whole block |
| `TENYAK_DECODE_STEPS` | 1 | decode-only steps run between steps that carry prefill rows, while both kinds of sequence are live (0: off; a step with prefill rows costs every decoder in it one token per ~0.3-0.4 s, a step of decoders alone ~0.06-0.13 s for ~2 tokens each). The choice of step does not depend on speculation, so plain and speculative runs batch alike |
| `TENYAK_SPEC_REPLAY` | replay | `forward` undoes a rejected draft with a full trunk forward (slow; control) |
| `TENYAK_PDL` | on | `0` launches without programmatic dependent launch |
| `TENYAK_GRAPH_MAX_T` | 64 | largest row count replayed as a CUDA graph |
| `TENYAK_SKINNY_MAX_M` | 12 | largest M served by the skinny (one-weight-stream) GEMM |
| `TENYAK_MOE_DECODE_MAX_T` | 16 | largest T on the fused small-T MoE path |
| `TENYAK_MOE_PIPE_MIN_T` | 256 | smallest T on the pipelined grouped MoE GEMM |
| `TENYAK_HC_FUSED_MIN_T` | 512 | smallest T on the fused hyper-connection kernels |
| `TENYAK_HC_SMALL_MAX_T` | 8 | largest T on the decode-sized hyper-connection kernels. Below 8 a speculative verify of more rows goes through the unfused path, rounds differently, and stops being bit-identical to plain decoding |
| `TENYAK_HOLD` | on | `0` ignores a running weight holder |
| `TENYAK_STAGED` | direct | weight promotion: `direct` (O_DIRECT → pinned → DMA), `buffered`, `0` (plain memcpy) |
| `TENYAK_SLICED` | on | `0` promotes stacked expert tensors whole instead of per expert |
| `TENYAK_WARM` | 1 | cold-start prefetch strategy (see "Measuring") |
| `TENYAK_LT_TUNE`, `TENYAK_LT_CACHE` | on | cuBLASLt algorithm autotuning and its plan cache |
| `TENYAK_QSA_SCORER` | mma | `tiled` / `old` select the CUDA-core indexer scorers |
| `TENYAK_QSA_MMA_CHUNK` | ~512 blocks | group-split of the tensor-core scorer |
| `TENYAK_QSA_TC_COMPACT` | on | `0` disables per-warp selection compaction in TC attention |
| `TENYAK_QSA_SELFCHECK=N` | off | compare indexer selections with the reference scorer; rows that differ get an fp64 exact top-k so you can see which side is right |
| `TENYAK_QSA_TC_SELFCHECK=N` | off | TC attention, compacted vs uncompacted |
| `TENYAK_QSA_ATTN_SELFCHECK=N` | off | TC attention vs the FMA `k_qsa_attn` |
| `TENYAK_GDN_CHUNK2` | on | `0` uses the older GDN chunk kernel |
| `TENYAK_GRAMMAR_TRACE` | off | `1`: `tenyak-serve` logs each constrained request's mask count (and how many the helper had ready), compute time, and the time sampling spent getting masks |
| `TENYAK_KV_CACHE_GB` | off | an engine built with `Engine::new` (benches, checks) pools its KV cache in this many GiB, backed on demand (`tenyak-serve --kv-cache-gb`; `docs/DESIGN.md` §5.6) |
| `TENYAK_KV_DTYPE` | `bf16` | an engine built with `Engine::new` stores its QSA KV cache as `fp8` or `nvfp4` (`tenyak-serve --kv-cache-dtype`; `docs/DESIGN.md` §5.7) |
| `TENYAK_RESET_POISON` | off | verification: a slot reset fills the KV rows and pooled indexer keys with NaN (`1`), or every state buffer (`all`, the control); output must not change with `1` |

The QSA attention writes its output over `q` (in place); any self-check that
re-runs it must copy `q` first.

## Model facts that are easy to get wrong

* 40 text layers = **30 `linear_attention` (Gated DeltaNet) + 10
  `full_attention` (QSA)**. The checkpoint has **no** `indexed_attention`
  layers. The QSA indexer runs on the 10 full-attention layers (3, 7, 11, …, 39).
* The indexer selection's index space is **token positions**, not compressed
  groups. Budget is 2048 groups of `compress_ratio = 4` tokens.
* `rope_theta` is 10000.0 and comes from `default_rope_type = "axial"`
  standardisation, **not** from `config.json`. Vision `head_dim` is absent
  (1152/16 = 72).
* PLE (the n-gram embedding) lives on `layers[1]`; `ple_layer_ids: [2]` is
  1-based. Each token reads 16 rows × 128 dims × 2 B = 4 KiB, spread over 16
  different shards.
* `Qwen4MoeTextRMSNorm` weights are stored **zero-centred** and applied as
  `x * rsqrt(mean(x²)+eps) * (1 + w)`, in fp32.
* Real checkpoint bytes: 105.84 GiB = routed experts 60.00 + PLE n-gram 38.15
  (never copied) + dense 4.20 + embed/lm_head 1.89 + MTP 1.60. Vision: 333
  tensors under `model.visual.`; MTP: 31 tensors under `mtp.`.
* The FP8 checkpoint stores routed experts **per expert**
  (`experts.{e}.{gate,up,down}_proj.weight` + `weight_scale_inv`, 64,361
  tensors in all); the store presents them as the stacked tensors the
  kernels use, without copying (`tenyak_model::layout`). Only routed experts
  (trunk and MTP) and the n-gram table are FP8; vision, shared experts,
  attention, GDN, HC, embeddings and lm_head are BF16. The n-gram table has one
  BF16 `weight_scale` and is dequantised in the gather.

## Verification discipline — not optional

* **Faithfulness beats accuracy.** Where upstream rounds an intermediate to
  bf16, the engine rounds too.
* A tolerance may only come from the oracle's own bf16-vs-fp32 floor or from a
  direct two-run measurement. **Never fit a bound to make a check pass.** Always
  print the strict verdict alongside the bound that was used.
* Every check needs a **negative control that actually fails.** Two controls
  that were tried and are invalid: `TENYAK_MOE_ZERO=force` (needs a prior shape
  or it leaves stale descriptors) and rolling the tiny model's indexer selection
  (its budget of 32 covers all 12 groups, so the set never changes).
* The two-run pattern used by `forwardcheck`, `mtpcheck` and `visioncheck`: run
  once replaying the goldens' discrete decisions, once choosing for itself, and
  bound the second by `drift + |own − injected|` — an exact triangle inequality,
  not a fitted constant. The injected run must separately stay inside `drift`,
  or a broken kernel can launder itself through a large flip term.
* The oracle is Hugging Face Transformers, in `tools/oracle/`, with its venv at
  `refdata/venv-oracle`. Goldens are in `refdata/oracle/`.

## Baseline that must not regress

| check | result |
|---|---|
| `opstest` | 20 checks, 0 failed |
| `pletest` | all PLE checks passed |
| `stagecheck` | passed |
| `batchcheck` (`TENYAK_MAX_LAYERS=3`) | PASS, 1664 tensors, 3 error paths rejected |
| `schedcheck` (`TENYAK_MAX_LAYERS=3`) | PASS, 7/7 requests |
| `TENYAK_DFLASH=models/dflash2 schedcheck <real> --spec-only` | PASS: MTP k=1/3/7 and DFlash2, greedy and sampled, identical to plain decoding |
| `prefixcheck` tiny-model-mtp / real (+ `TENYAK_DFLASH`) | PASS: prefix-cache hits (in place, copied between slots, and from the prefix store: 8 conversations on 4 slots) bit-identical to cold runs split alike, copies from decoding slots change nothing, negative controls caught, speculation after hits == plain |
| `kvpoolcheck` tiny-model-mtp / real | PASS: a pooled KV cache grown page by page bit-identical to the dense one (engine, and scheduler with MTP), every page past a free slot's first released, a zeroed page caught, a budget too small for all four preempts and completes them |
| `forkcheck` tiny-model-mtp / real (+ `TENYAK_DFLASH`) | PASS: every choice of `n = 4` / `n = 6` on 4 slots bit-identical to its own request split alike, negative controls caught, MTP and DFlash2 == plain |
| `kvqcheck`; `TENYAK_KV_DTYPE=fp8` / `nvfp4` on the tiny scheduler, prefix, fork and pool checks and real `schedcheck --spec-only`, `prefixcheck`, `forkcheck`, `kvpoolcheck` | PASS: quantised KV rows bit-exact and attention on them bit-identical to bf16 kernels on the dequantised cache (12 controls caught); every check above passes under each format |
| `forwardcheck` tiny, un-injected | 68/68 |
| `forwardcheck` real 40-layer, un-injected | 653/653 |
| `mtpcheck` tiny / real | 23/23 each |
| `visioncheck` real 640×480 | 92 stages, 0 skipped, 7 negative controls rejected |
| `visionfwd` real | 300/300 image rows bit-identical, 0 text rows touched |
| `decodecheck` | 414 checks, **3 known failures** (`step.7.deltanet.2.{core,norm_out,out}`) |
| `cargo test -p tenyak-tokenizer` | 13 unit + 7 crosscheck (against `refdata/tokenizer-ref`) + 1 doc-test |
| `forwardcheck` tiny per-expert (`tools/oracle/tiny-model`) | 68/68 |
| `moefp8check` | PASS: FP8 expert kernels bitwise equal to the BF16 ones on dequantised weights, T = 1..4096; 4 negative controls detected |
| `storecheck` FP8 / BF16 | PASS (fused tensors, FP8 n-gram rows) |
| `tools/gate fp8` | NLL vs BF16 inside the noise-floor bound; MTP/DFlash2 == plain; plain == `bench/ref/fp8_multi-*` |
| `grammarcheck` (CPU, real tokenizer) | PASS: every structured-output grammar accepts a valid response and rejects a corrupted one where it diverges; bad schemas refused |
| `structcheck` real (+ `TENYAK_DFLASH`) | PASS: grammar-constrained requests under MTP / DFlash2 token-identical to plain; stale-mask control caught |

`cargo build --release --workspace --all-targets` and `cargo clippy --release
--workspace --all-targets` are both warning-free; keep them that way. The
lint policy (four numeric-code lints allowed, with the reasons) is in the
workspace `Cargo.toml`.

`tools/gate fast cpu` (~2 min) runs the tiny suite, clippy, unit tests and the
image decoders; run at least that before you claim a change is safe. A branch
is merged to `main` only after a full `tools/gate` passes (correctness,
exactness of speculation, and performance against `bench/baseline.json`; see
`docs/DEVELOPING.md`). `tools/baseline [fast|real|all]` is the older runner.

## Reporting

When you finish, report: what you changed (file paths), what you measured
(numbers, with the method), what you did **not** verify and why, and anything
you found that contradicts the docs. A clean negative result is a deliverable —
say so plainly rather than hunting for a way to make a number look better.
