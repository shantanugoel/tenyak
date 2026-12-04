# Working agreement — tenyak-engine

Read this before touching anything. It is the shared context for every agent
working in this repo, including delegated ones. `docs/BACKLOG.md` has the
item list and the verified baseline; `docs/BENCH.md` has measured numbers;
`docs/DESIGN.md` has the model architecture.

## What this is

A custom Rust + CUDA inference engine for **Qwen/Qwen4-35B-A3B** on a single
NVIDIA GB10 (Grace Blackwell, sm_121, CUDA 13.0, aarch64, 20 CPU cores,
**121.6 GiB unified memory, no swap**). Weights are BF16 and stay BF16 — no
weight quantisation. Streaming the n-gram table from disk is fine.

The goals, in the user's words: best performance and quality for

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
export TENYAK_KERNEL_FILES=tenyak_shim.cu,tenyak_ops.cu,tenyak_ple.cu,tenyak_gdn.cu,tenyak_qsa.cu,tenyak_qsa_tc.cu,tenyak_hc.cu,tenyak_moe.cu,tenyak_vision.cu,tenyak_nvfp4.cu
cargo build --release --workspace
```

`TENYAK_KERNEL_FILES` is the list of `.cu` files `build.rs` compiles; add a new
kernel file to it. `tmp/kernels-frozen` is **stale** (predates `ty_vision_silu`)
— never point `TENYAK_KERNEL_DIR` at it.

**If you are working in a git worktree, use your own build directory:**

```bash
export CARGO_TARGET_DIR=$PWD/target
```

so concurrent agents do not serialise on one cargo lock or clobber each other's
binaries. And recreate the symlinks a worktree does not inherit:

```bash
ln -sfn /home/shantanu/experiments/tenyak-engine/models models
ln -sfn /home/shantanu/experiments/tenyak-engine/tmp tmp
```

## Environment traps that have already cost hours

* **Never use `/tmp`.** It is a ramdisk and is lost on reboot. Use the
  gitignored `tmp/` inside the project.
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
* **Do not install `torchvision` into `tmp/venv-oracle`.** The checkpoint's
  `preprocessor_config.json` names `Qwen2VLImageProcessorFast`, but the oracle
  venv has no torchvision, so `AutoImageProcessor` resolves to the PIL backend
  — and that PIL path is what the committed vision goldens were produced with.
  The torchvision bicubic is *not* Pillow's, so adding torchvision would
  silently move every vision golden.
* **`tmp/prompt-16k.txt` is 16,384 token ids, one per line — not prose.**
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
  `tmp/venv-oracle`. Goldens are in `tmp/oracle/`.

## Baseline that must not regress

| check | result |
|---|---|
| `opstest` | 20 checks, 0 failed |
| `pletest` | all PLE checks passed |
| `stagecheck` | passed |
| `batchcheck` (`TENYAK_MAX_LAYERS=3`) | PASS, 1664 tensors, 3 error paths rejected |
| `schedcheck` (`TENYAK_MAX_LAYERS=3`) | PASS, 7/7 requests |
| `forwardcheck` tiny, un-injected | 68/68 |
| `forwardcheck` real 40-layer, un-injected | 653/653 |
| `mtpcheck` tiny / real | 23/23 each |
| `visioncheck` real 640×480 | 92 stages, 0 skipped, 7 negative controls rejected |
| `visionfwd` real | 300/300 image rows bit-identical, 0 text rows touched |
| `decodecheck` | 414 checks, **4 known failures** |
| `cargo test -p tenyak-tokenizer` | 6/6 + 1 doc-test |

`tools/baseline [fast|real|all]` runs this suite under the GPU lease and logs to
`tmp/logs/`. Run at least the `fast` half before you claim a change is safe.

## Reporting

When you finish, report: what you changed (file paths), what you measured
(numbers, with the method), what you did **not** verify and why, and anything
you found that contradicts the docs. A clean negative result is a deliverable —
say so plainly rather than hunting for a way to make a number look better.
