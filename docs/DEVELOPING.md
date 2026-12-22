# Developing tenyak

Read this before touching anything. It is the shared context for every agent
working in this repo, including delegated ones: the machine rules, the traps
that have already cost hours, how to verify a change and how to measure one.

## What this is

A Rust + CUDA inference engine for the NVIDIA DGX Spark: one GB10 (sm_121,
CUDA 13.0, aarch64, 20 cores, **121.6 GiB unified memory, no swap**). It
hosts more than one model — Qwen4-35B-A3B (BF16 and FP8), Inkling-2-Mini and
NemoChonk-Nano-95B-A7B (built-in MTP drafter and image input) — and **adding a model or format must not cost an existing one a feature
or any performance**: `tools/gate` holds every checkpoint present to its
correctness, exactness and perf baseline.

Goals for Qwen4-35B-A3B: best performance and quality for **1 stream at 1M
context** and **4 streams at 512k each**, across cold boot, warm boot, prefill
and decode, with vision and speculative decoding working.

## Build

```bash
export PATH=/usr/local/cuda-13.0/bin:$PATH
export TENYAK_KERNEL_DIR=$PWD/kernels
tools/quiet cargo build --release --workspace
```

`tools/quiet` runs one foreground host job inside the machine's quiet window
(see "One GPU, one memory pool"), so a build or a CPU test does not land next
to somebody else's timing: wrap every heavy host command with it.

`build.rs` compiles every `.cu` in `kernels/` through a **content-addressed
object cache**, one nvcc per file, all cores at once. A file is recompiled only
if its bytes, any header it includes (`nvcc -MD` lists them, system headers
too), the nvcc arguments, or the nvcc / gcc versions changed; everything else is
a hard link. `cargo build -vv` (or `target/release/build/tenyak-cuda/*/output`)
prints `tenyak-cuda: N/M kernels from cache (compiled: …)`.

A source chooses its CUDA target with a leading directive: `// ty-gencode: sm_121a`
or `// ty-gencode: sm_121` (the default). It must be in the leading block of
blank and `//` comment lines, at most once; a malformed, repeated, unknown or
late (after any code line) directive fails the build with file and line. The
directive is part of the cache key. `kernels/tenyak_inkling2_mma.cu` selects
`sm_121a` this way; there is no file-name special case.

The five build variables (`TENYAK_KERNEL_DIR`, `TENYAK_KERNEL_FILES`,
`TENYAK_NVCC_FLAGS`, `TENYAK_NVCC_JOBS`, `TENYAK_NVCC_CACHE`) are rows of the
generated knob reference ([`CONFIG.md`](CONFIG.md), "Build and launcher
variables"), which owns their type, default, effect and expiry. The one detail
it does not carry: nvcc runs with `--compress-mode=size`, so the fatbins are
ZSTD-compressed and a binary is ~13 MB, not ~73 MB — the default only
compresses a cubin above ~8 MB, which none of the 8 skinny shards reaches.

`tenyak_inkling2*` in a `TENYAK_KERNEL_FILES` list covers all seven Inkling units:
the six `sm_121` families `tenyak_inkling2_attnres.cu`, `tenyak_inkling2_msggate.cu`,
`tenyak_inkling2_msggate_fused.cu` (the fused decode message-gate chain, #70),
`tenyak_inkling2_attn.cu` (decode and prefill attention), `tenyak_inkling2_head.cu` and
`tenyak_inkling2_misc.cu` (Q/K/V/R split and prep, short convolutions) plus the separate
`sm_121a` unit `tenyak_inkling2_mma.cu`. The six share `tenyak_inkling2.cuh`; pin the
prefix, since any one of them alone fails at link time.

`tenyak_skinny.cu` is the dispatcher; the kernels live in `tenyak_skinny.cuh` and
are compiled in 8 shards (`tenyak_skinny_s0..s7.cu`, M = i+1 and 16−i), so touching
a skinny file does not rebuild one 35 s unit. The lossless coded-weight GEMM (`tenyak_skinny_coded.cuh`, #60)
is compiled in 4 more shards (`tenyak_skinny_coded_s0..s3.cu`, ≈ 3 s each); they include `tenyak_skinny.cuh`
but leave the raw shards' machine code untouched (`tools/sasscmp` prints IDENTICAL for `tenyak_skinny_s*.o`). The coded decode helpers
(`coded_decode8`, `coded_patch`) live in `tenyak_coded_dec.cuh`, shared with the coded hyper-connection kernels in `tenyak_hc.cu` (#71). A kernel edit now costs the
build script ≈ 2–5 s (≈ 5 s for a skinny shard, 23 s for `tenyak_qsa.cu`, the
longest single file); under `release` the Rust bins then re-link for ~35 s
(thin LTO, one codegen unit) whatever the build script does.

**Kernel edit loop:** `cargo build --profile dev-release --workspace` (binaries
in `target/dev-release/`, no LTO, 16 codegen units, incremental: a one-line
`tenyak_ops.cu` edit is ~15 s end to end, 2.4 s of it nvcc, against ~40 s under
`release`) — or build only the bin you test, `cargo build --release -p tenyak-cuda
--bin opstest`. Never take perf numbers, baselines or a gate run from
`dev-release`: the gate and every example in this file use `target/release`.

`cargo build --all-targets` and `cargo clippy --release --workspace
--all-targets` are warning-free; keep them that way (lint policy: workspace
`Cargo.toml`).

**The C header.** Every `extern "C"` kernel entry point has a prototype in
`kernels/tenyak_api.h` (in the section of the `.cu` that defines it, with
parameter names; `TY_CUDA_ONLY` marks one with no Rust binding) and a `fn` in an
`extern "C"` block of `crates/tenyak-cuda/src/*.rs`. Add both, then the
definition. The two sides are held together at build time: every `.cu` that
defines an `extern "C"` function (all but the 8 raw and 4 coded skinny shards, which define
none) includes the header first, so nvcc rejects a definition whose parameter types,
constness, arity or return type differ; `build.rs` compares the header with
every Rust declaration (`crates/tenyak-cuda/build/ffi_check.rs`; fixtures in
`cargo test -p tenyak-cuda --test ffi_check`) and fails the build naming both
signatures. `-Xcompiler -Werror=missing-declarations` makes an `extern "C"`
definition with no prototype an error, and with it any non-`static` host helper
nothing declares first: make it `static`, put it in an anonymous namespace, or
declare it. Device structs copied as raw bytes (`SconvDesc`) are not in the
header; a `static_assert` in the `.cu` and a const assert in the `.rs` pin
their layout. `kernels/tests/*.cu` are hand-built and outside all of this.

**In a git worktree:** `export CARGO_TARGET_DIR=$PWD/target` (so agents do not
share a cargo lock or clobber binaries), keep a **real** `tmp/` and link only
the three GPU lease files to the main checkout's, so every tree takes the same
leases. `tools/quiet`, `tools/gpu` and `tools/gate` refuse a linked `tmp/`, a
missing link or a local regular lock file, and say which link is wrong:

```bash
export CARGO_TARGET_DIR=$PWD/target
ln -sfn <main checkout>/models models
ln -sfn <main checkout>/refdata refdata
mkdir -p tmp
for l in gpu.lock gpu.bench.lock gpu.mem.lock; do ln -sfn <main checkout>/tmp/$l tmp/$l; done
```

Never `git add -A` there (`models` and `refdata` are symlinks, `tmp` is
ignored): add explicit paths.

## One GPU, one memory pool

* GPU and host allocations come out of the same 121.6 GiB.
* Qwen4 BF16 is 105.84 GiB on disk and **67.7 GiB resident** (60.0 routed
  experts + 4.2 dense + 1.9 embed/lm_head + 1.6 MTP); its 38.15 GiB n-gram
  table is never copied, only streamed from the mmap through the page cache.
  The FP8 checkpoint is 54.6 GiB on disk, **37.0 GiB resident**, with a
  19.07 GiB n-gram table.
* On top of that the coded decode copy of the dense weights (`TENYAK_CODED`,
  default on) is **3.48 GiB** on both checkpoints (2.80 GiB of decode GEMM
  matrices and 0.68 GiB of hyper-connection down / up matrices, #71; ≈ 3.42 GiB
  with the DFlash2 drafter, which builds no MTP head), taken out
  of the expert warm budget and allocated once after the first forward when the
  weights are resident; `memplan` counts it (`TENYAK_CODED=0` drops it, and the
  hyper-connection part goes first when memory is short). `multibench` and
  `ctxbench` time every pass after the first behind a **steady-state barrier**
  (all weights resident, no warmer, `Engine::wait_coded()`:
  `benchstate::steady_barrier`), print a `state` line per pass (resident, coded
  phase and matrices, graphs; pass 1 says `cold`, later passes `steady`) and
  exit 2 if that state changes while they time. A run whose weights can never
  become resident (`TENYAK_WARM=0`, or a pooled KV cache that leaves the warm
  budget too small) therefore fails at pass 2: `--repeat 1` times the cold pass
  alone. Inkling's copy is 1.47 GiB (`qrg_sink_w`, `wo_ud`, `lm_head`).
* **Two processes cannot both load the BF16 checkpoint**, and any timing taken
  while another process is on the GPU is worthless.
* **A PR that adds memory resident through Steady** must add its rows to
  `MemoryPlan`, ship an auto-off on the 8 GiB optional floor unless the memory
  is required, and re-run its preset with `tools/maxctx` and record the minimum.

So **every command that touches the GPU runs through `tools/gpu`**:

```bash
tools/gpu ./target/release/opstest                   # short run: shared bench lease
tools/gpu --exclusive ./target/release/ctxbench ...  # benchmark: exclusive
```

It takes advisory flock leases in order: `tmp/gpu.mem.lock` (only with
`--needs-gib N`, which also waits for that much `MemAvailable`),
`tmp/gpu.bench.lock` (benchmarks exclusive, short runs shared — a benchmark
drains running short runs and blocks new ones) and `tmp/gpu.lock` (exclusive
for everyone). An exclusive run then takes the **host quiet window**
(`tmp/gpu.quiet.lock`, exclusive, via `tools/quiet_lock.py`). They only work
because everyone uses them.

The quiet window is the host side of the same idea: a timing taken beside
another agent's compiler is worthless (#150), so a measurement holds it
exclusively and heavy host work takes it shared through `tools/quiet`:

```bash
tools/quiet cargo build --release --workspace
tools/quiet cargo clippy --release --workspace --all-targets
tools/quiet cargo test --release -p tenyak-engine --lib
tools/quiet python3 tools/some_cpu_script.py
```

The full order is `mem → bench → gpu → turn → quiet`; a job waits up to 600 s
for an exclusive window and 3600 s for a shared one, and a writer that is
waiting keeps new arrivals out while a waiting reader keeps its place. It is
advisory like the GPU leases: an unwrapped job is simply not seen. **No
nesting**: `tools/quiet` refuses `tools/quiet`, `tools/gpu` and `tools/gate`
(which take the window themselves), and every entry refuses a descriptor
inherited from an outer lease — that is how a shell started under a quiet
window would otherwise wait for itself. The lock lives as long as the last
copy of its descriptor, so never wrap a daemon or an idle shell, and never
wait for the GPU while holding host access. Wrap the actual foreground job.
A test that signals a waiting job first proves the child is queued on the exact
resolved lock path (its `[quiet] waiting for the shared quiet window (<path>)`
line), never from a fixed sleep.

**Do not run a long benchmark unless the task asks for one.** The parent
thread owns the long-context runs (512k / 1M). Delegated tasks use short
correctness runs, and the tiny oracle model (`tools/oracle/tiny-model-stacked`,
loads in milliseconds) whenever it can answer the question.

**The weight holder** keeps weights resident between processes:

```bash
tools/gpu ./target/release/tenyak-hold models/qwen4-35b-a3b &   # ~10 s, holds 67.7 GiB
./target/release/ctxbench models/qwen4-35b-a3b ...               # maps it over CUDA IPC in ~0.7 s
kill <holder pid>                                                # by PID, never pkill -f
```

Its IPC handle is published in `/dev/shm/tenyak-hold-*`. While it runs 67.7 GiB is taken: an engine with `TENYAK_HOLD=0`, a second
checkpoint or a PyTorch reference will not fit beside it. Stop it before a
cold-boot measurement.

`tools/gate` starts and stops holders of its own (BF16, then FP8): while it
runs `/dev/shm/tenyak-hold-*` exists and up to ~68 GiB is held. A holder that
is already running makes it exit 2, and it ignores `TENYAK_HOLD` from the
environment.

## Traps that have already cost hours

* **Never use `/tmp`** (a ramdisk, lost on reboot). Scratch goes in the
  gitignored `tmp/`, which may be wiped at any time. Reference data goes in
  `refdata/`, which must not be (see "Where data lives").
* **Never edit a running bash script.** Bash reads it by byte offset, so the
  running copy executes garbage from the new text. Write a new file.
* **Never install `torchvision` into `refdata/venv-oracle`.** It switches
  `AutoImageProcessor` from the PIL backend to a different bicubic and
  silently moves every vision golden. Video and Inkling imageproc use
  `refdata/venv-video` (below).
* `TENYAK_CHECK=max-layers=N` makes `forward` return empty logits — never set it for a
  check that needs logits.
* `ctxbench` must allocate `len + decode` for the state pool, or decode panics
  with `"sequence length N exceeds max_len N-1"`.
* The safetensors numpy loader returns a `bfloat16` numpy cannot use; load
  with `safe_open(path, 'pt')` and `.float()`.
* A long `python -c` heredoc containing "delete" is blocked by the permission
  gate. Write the script to `tmp/` and run it.
* `refdata/prompts/prompt-16k.txt` is **16,384 token ids, one per line**, not
  prose (`tools/refbench/detok.py` turns it back into text).
* `text_config.eos_token_id` is 248044 (`<|endoftext|>`), not the chat
  terminator `<|im_end|>` (248046); `generation_config.eos_token_id` is both.
  `tenyak-serve` stops on all of them.
* The `Engine` is `!Send` (raw CUDA handles): build it on the thread that uses
  it, which is why `tenyak-serve` builds it inside its worker thread.
* The tiny oracle model cannot carry the real tokenizer's control tokens (a
  256-wide vocabulary has no room for them), so it is served with the
  byte-level `tools/oracle/tiny-qwen4-tokenizer`.
* The QSA attention writes its output over `q`; a self-check that re-runs it
  must copy `q` first.
* `ncu` works without root (`RmProfilingAdminOnly: 0`); run it under
  `tools/gpu --exclusive`. Model-free drivers (`moefp8check`, `moecheck`) are the
  easiest targets. **Pin the launch with `--launch-skip` and check its grid**:
  `moefp8check`'s first pipelined MoE launches are T = 17, not a prefill size.
  GB10 has no `dram__*` metrics; memory traffic is
  `lts__d_sectors_fill_sysmem.sum` × 32 B. Its durations are at base clock with
  cold caches, not kernel times.
* There is no passwordless sudo, so no `/proc/sys/vm/drop_caches`
  (`tools/coldcache` evicts with `posix_fadvise` instead).
* A decode profile taken while the background warmer runs is **eager** (no CUDA
  graphs): use `ctxbench --warm-first` (it runs the barrier before pass 1), or
  read pass 2 or later.

## Verify

Run the tiered plan, then the affected checks; the canonical change-class matrix, commands, approvals and
rerun rules are in [`docs/verification.md`](verification.md). `tools/gate full` is for maintainer request or
release only. Gate stage/sanitizer/knob technical reference: [`archive/developing/verification-reference.md`](archive/developing/verification-reference.md).

## Where data lives

| path | what | in git |
|---|---|---|
| `bench/prompts/` | the gate's and benchmarks' chat prompts (`.json` + tokenized `.ids`) | yes |
| `bench/models.toml` | the gate's models, fixtures, drafters, prompt sets, KV formats and per-preset floors | yes |
| `crates/tenyak-cuda/ltpicks/` | the cuBLASLt picks pinned per GPU and cuBLASLt version, so a commit fixes them; written by `tools/ltpins.py` (never by hand), read by `tenyak_cuda::lt::ensure_pins`, checked by `ltcheck --pins` | yes |
| `bench/baseline.json`, `bench/ref/` | the perf baseline and plain-decoding reference outputs (this machine's) | yes |
| `tools/oracle/tiny-model*`, `tools/oracle/tiny-inkling2`, `tools/oracle/goldens/` | tiny test models and their HF goldens | yes |
| `tools/oracle/requirements.lock` | the oracle venv's exact packages | yes |
| `refdata/` | third-party prompts (`prompts/`), real-checkpoint goldens (`oracle/`, `mm/`), image corpora, tokenizer references, upstream modeling code, the oracle venv | no (~6 GB) |
| `refdata/nemochonk/` | NemoChonk's tiny MTP model (`tiny-mtp/`), the vision-tower tiny model (`tiny-vision/`), their combined trunk+MTP+vision serving fixture with a byte-level tokenizer (`tiny-vision-mtp/`), and the values captured from Mistral's fork on the real weights (`real/`, `real2/`); made by [`tools/oracle/nemochonk`](../tools/oracle/nemochonk/README.md); the gate's `fast` stage needs `tiny-mtp/`, `tiny-vision/` and `tiny-vision-mtp/` | no |
| `refdata/imgproc-work/inkling2/` | Inkling image-processor goldens the `--lib` test compares bit for bit (see below) | no (~7.4 MB) |
| `tmp/` | scratch: logs, locks, gate runs, profiles | no |

Regenerating `refdata/` needs the checkpoint and the exact oracle venv, and HF
outputs from another torch/transformers build will not match bit for bit:
back it up rather than rebuild it.

`refdata/venv-video` (for `tools/oracle/video/refgen.py` and
`tools/oracle/imageproc/inkling2_refgen.py`) adds
`torchvision` and `torchcodec` on top of the oracle venv's packages:

```bash
python3 -m venv --system-site-packages refdata/venv-video
refdata/venv-oracle/bin/python -c 'import site; print(site.getsitepackages()[0])' \
    > refdata/venv-video/lib/python3.12/site-packages/oracle.pth
refdata/venv-video/bin/pip install --no-deps torchvision==0.29.1 torchcodec==1.0.0   # the +cu130 builds
```

`refdata/imgproc-work/inkling2/` is provisioned once, from the checkpoint and four images
in `refdata/`, with `refdata/venv-video/bin/python tools/oracle/imageproc/inkling2_refgen.py`;
[`tools/oracle/imageproc/README.md`](../tools/oracle/imageproc/README.md) owns the inputs,
the outputs and their recorded hashes.

## Measure

Method and headline numbers: [`bench/README.md`](bench/README.md).

* **Profiles.** `TENYAK_DEBUG=profile` is host-side only and never syncs — the
  host returns long before the GPU finishes, which is how a 73 s prefill looks
  like 4 s. `TENYAK_DEBUG=gpuprof` syncs at stage boundaries and reports real GPU
  time; use it for attribution, never for headline numbers. Read **pass 2** of
  a `--repeat 2` run (pass 1 includes the cold load; pass 2 starts behind the
  steady-state barrier).
* **PDL.** Decode kernels use programmatic dependent launch, so short kernels
  hide under the next GEMV's prefetch: a stage profile with PDL on blames the
  wrong kernels, and deleting a small kernel often gains nothing. Judge a
  decode change with PDL on; find where time goes with `TENYAK_DEBUG=nopdl`
  (`tools/prof/decprof NAME [ENV]`, `tools/prof/preprof NAME LEN CHUNK [ENV]`,
  `tools/prof/marg.py` for marginal costs). `tools/prof/decbreak MODEL LEN
  [TENYAK_DEBUG=nopdl]` gives the per-kernel decode breakdown at any context, and
  `tools/prof/floor.py MODEL` the bytes-per-token floor.
* **Cold boot.** `tools/coldboot` evicts the page cache (`tools/coldcache`)
  *inside* the exclusive lease: evicting first and then waiting lets another
  process re-warm the cache. `python3 tools/coldcache --report M` shows
  page-cache residency.
* **Decode over 256 steps.** 32-step runs read ~12% slow on this box, for
  every build alike.

```bash
# prefill + decode at a context, with per-stage attribution
TENYAK_DEBUG=profile,gpuprof tools/gpu --exclusive \
  ./target/release/ctxbench M --slots 1 --len 65536 --chunk 16384 --decode 256 --repeat 2

# concurrent requests through the scheduler; --save/--cmp check exactness
tools/gpu --exclusive ./target/release/multibench M --spec-k 0 --prompts bench/prompts/write.ids,bench/prompts/code.ids --decode 256 --save tmp/multi/plain
tools/gpu --exclusive ./target/release/multibench M --prompts bench/prompts/write.ids,bench/prompts/code.ids --decode 256 --cmp tmp/multi/plain

# what a decoding agent feels while a 64k uncached prompt is prefilled beside it (#105)
tools/gpu --exclusive ./target/release/multibench M --mixed \
  --prompts bench/prompts/agent-edit-rs.ids,bench/prompts/agent-write.ids,bench/prompts/agent-fresh.ids \
  --long refdata/prompts/essay.txt --long-len 65536 --long-after 16 --long-decode 32 --decode 896 --repeat 1
```

`ctxbench`, `multibench` and `nllcheck` take `--json PATH`: the run's provenance (commit, dirty state, model fingerprint, resolved knobs, the engine's spec without paths, coding state, memory, clocks) plus the metrics it already prints, written next to unchanged stdout. The README headline is rendered from `bench/baseline.json` and `bench/headlines.toml` (whose non-gate rows cite one unique source-line anchor each) by `tools/readme-numbers`; the `cpu` stage checks it with `--check`. The schema and its null rules live in `crates/tenyak-engine/src/provenance.rs`; `dirty` there covers the tracked build inputs only, unlike the gate's whole-tree flag. Read the file only after exit 0, use a fresh path per run, and compare steady passes. `kernel_id`, `numerics_epoch` and `lt_table_hash` are filled (the same values the prefix store's build identity uses; `lt_table_hash` is read at the end of the run). The gate still parses the text; `prefixbench`'s `--json` keeps its own array-of-arms format.

```bash
tools/gpu --exclusive ./target/release/ctxbench M --len 8192 --chunk 2048 --decode 256 --repeat 2 --json tmp/ctx.json
```

`--exclusive` also holds the host quiet window, so an A/B or ABBA sequence
runs under **one** lease from first to last: put the whole sequence in one
`tools/gpu --exclusive bash -c '...'` (or a script) rather than one lease per
run, which would let other work in between the arms.

**A/B measurements.** Perf claims in issues and `docs/research` come from
`tools/ab`: it takes one exclusive lease for the whole run (re-executing itself
through `tools/gpu --exclusive --needs-gib ...` when started without one, so
never share its window), starts a fresh process per arm per repeat in ABBA
order (`--repeat N` pairs; `--repeat 2 --json` inside each process), and reads
only the last steady pass of the `--json` file. Provenance must match within an
arm and across arms except for the declared difference (`--a`/`--b` knobs,
`--a-drafter`/`--b-drafter` on one binary with `--allow-change engine`, or
`--allow-change coded,engine,model_fingerprint,kv_dtype`), every `--expect-a`/
`--expect-b` commit is checked against the run's `git_sha`, and `dirty` needs
`--allow-dirty`. Both commits must take the engine flags (#121 or later), and
the gate builds no older A/B base. It reports `B faster`, `B slower`, `no difference` or
`inconclusive (noisy)`, with `result.json` and a paste-ready `summary.txt`
under `--out` (default `tmp/ab/<UTC>/`); `--null` must report `no difference`
(exit 0) or it exits 4, and "unchanged" may be claimed only on
`no difference`. `--set` names one of the model's prompt sets or one of
`[ab_prompt_sets]` in `bench/models.toml`; `--kv-cache-dtype` and `--budget`
(multibench's row budget, default: the prompts' length) go to both arms. Run
`--null` first on a new machine state:

```bash
H=$(git rev-parse HEAD)
tools/ab --bench multibench --model qwen_fp8 --set 1x --drafter plain --null --bin target/release --expect-a $H --expect-b $H
tools/ab --bench multibench --model qwen_fp8 --set 1x --drafter mtp --bin target/release --a 'TENYAK_WARM=0' --b '' --expect-a $H --expect-b $H
tools/ab --bench multibench --model qwen_fp8 --set 1x --drafter mtp --a-bin target-a/release --b-bin target-b/release --expect-a SHA_A --expect-b SHA_B
```

```bash
tools/coldboot 2048 "0 1 2"      # cold start
tools/longruns 1m 4x512k         # the headline long-context runs
tools/gpu --exclusive ./target/release/prefixbench M --history 8192,32000,65536   # next-turn TTFT
tools/gpu --exclusive ./target/release/prefixbench M --agent a,b --json tmp/agent.json   # #59: long agent prompts, pool fairness (A) and resume from a busy slot (B), ~10 min
#   also: --shared 4096,16384,65536 (copied system prompt), --splitcost 1536,3072,8192 (cache-point cost),
#         --interleave 8 --slots 4 --turns 3 --history 4096 --store-gb 4 (prefix store)
tools/gpu tools/serve_e2e.py                                                      # the server end to end, real checkpoint
tools/gpu --exclusive tools/serve_e2e.py --store-bench                            # prefix store TTFT
tools/gpu --exclusive ./target/release/structbench M --streams 1,4 --decode 256   # decode under a grammar
./target/release/memplan M --slots N --len L [--kv-cache-gb G] [--kv-cache-dtype T]
./target/release/memplan --help     # GPU-free for both models; invariant figures, live plan, forecast, minima
tools/gpu --exclusive python3 tools/maxctx run --model M --kv-cache-dtype T --max-len L --mode boot --ledger
```

Images and video end to end against HF (one 67 GB model at a time):

```bash
./target/release/tenyak-tokenize chat --model-dir M --chat refdata/mm/chat.json --ids-only > refdata/mm/chat.ids
refdata/venv-oracle/bin/python -m tools.oracle.mm_dump --image refdata/test-image.png \
    --ids refdata/mm/chat.ids --out refdata/mm/ref --last 40          # --text-only: control
tools/gpu ./target/release/mmcheck M refdata/mm/ref --image refdata/test-image.png [--spec 160]

refdata/venv-video/bin/python tools/oracle/video/refgen.py          # writes refdata/video/ref
./target/release/videoproccheck M refdata/video
./target/release/tenyak-tokenize chat --model-dir M --chat refdata/mm/video-chat.json --ids-only > refdata/mm/video-chat.ids
tools/gpu refdata/venv-oracle/bin/python -m tools.oracle.mm_video_dump --case refdata/video/ref/testsrc2-default \
    --ids refdata/mm/video-chat.ids --out refdata/mm/video-ref
tools/gpu ./target/release/mmcheck M refdata/mm/video-ref [--spec 96]

# JPEG decoder vs Pillow
refdata/venv-oracle/bin/python -m tools.oracle.imageproc.jpeg_corpus --out refdata/jpeg --extra ~/Pictures/*.jpg
./target/release/jpegcheck refdata/jpeg && (ulimit -v 8000000; ./target/release/jpegcheck refdata/jpeg --fuzz 1000)
```

`tools/sdk_e2e.py` (not in the gate; needs PyPI once) drives `/v1/messages`
and `/v1/responses` through the official `anthropic` and `openai` SDKs.

## Layout

| path | what |
|---|---|
| `crates/tenyak-cuda` | CUDA bindings, cuBLASLt wrapper, kernel launchers |
| `crates/tenyak-model` | config, the declared quantisation (checked against `ModelCaps`), safetensors index, layout adapters (per-expert → stacked), the weight store, n-gram hashing |
| `crates/tenyak-engine` | forward pass, state pool, scheduler, speculative decoding (MTP, DFlash2, DSpark), prefix cache, vision, profiler, most check and bench binaries |
| `crates/tenyak-engine/src/arch/` | model-specific code: `inkling2/` (runner with `run_visit`, vision tower, image processor, DSpark), `nemochonk/` (linear attention, sparse attention, experts, head, state, runner) and `qwen4/` (runner, MTP head, DFlash2); a new model's code goes in its own directory here. Each drafter implements `DrafterOps` beside its code. The shared runtime (`runner/`: `Runtime`, `ModelRunner`, and `graph.rs`, the CUDA-graph driver), scheduler, prefix cache and KV pool stay outside; Qwen4's `forward.rs`, `weights.rs`, `workspace.rs` and `state.rs` stay top-level; their Qwen4-only types carry the `Qwen4` prefix (`Qwen4Weights`, `Qwen4Workspace`, `Qwen4StatePool`), while unprefixed items there are shared |
| `crates/tenyak-tokenizer` | tiktoken BPE, special tokens, chat templates and their strict detection |
| `crates/tenyak-knobs` | the `TENYAK_*` registry: the startup banner, `resolved()` for provenance, and the generator of `docs/CONFIG.md`'s knob region and `tools/knob-policy.json` (std only, no CUDA) |
| `crates/tenyak-serve` | sampler, grammars, logprobs, the HTTP server ([README](../crates/tenyak-serve/README.md)) |
| `kernels/` | the CUDA kernels |
| `tools/gate`, `tools/gpu`, `tools/ab`, `tools/readme-numbers` | the merge gate, the GPU lease, the A/B runner (fresh processes, ABBA, provenance/verdicts), and the README headline renderer |
| `tools/gate_models.py` | `bench/models.toml`: the gate's model manifest, the report's model × check matrix and `engine_args` (a drafter entry's settings as flags) |
| `tools/quiet`, `tools/quiet_lock.py` | the host quiet window: `tools/quiet` wraps one foreground host job, the module is what `tools/gpu` and the gate share |
| `tools/maxctx`, `tools/test_maxctx.py` | the max-context verification harness (boot/warm/short/settle/long, memory sampling, ledger parse, calibration) and its unit tests |
| `tools/release` | the release report from a full gate run and the max-context runs |
| `tools/test_quiet.py`, `tools/test_gate_models.py`, `tools/test_knob_policy.py`, `tools/test_provenance.py`, `tools/test_numerics_epoch.py`, `tools/test_sasscmp.py`, `tools/test_ab.py`, `tools/test_readme_numbers.py`, `tools/test_release.py` | the quiet window's, the model manifest's, the knob registry's, the bench JSON's, the epoch drift rule's, `sasscmp`'s `KERNEL_ID`, `tools/ab`'s, `tools/readme-numbers`'s and the release report's tests (the gate's `unit` stage runs them; the last six are imported into `test_quiet.py`) |
| `tools/docrefs` | checks that every `*.rs` reference in the docs resolves to a tracked file (the gate's `unit` stage runs it) |
| `tools/oracle/` | the HF correctness oracle and golden dumpers |
| `tools/refbench/` | the llama.cpp reference harness |

## Reporting

When you finish, report what you changed (paths), what you measured (numbers
and method), what you did **not** verify and why, and anything that
contradicts the docs (then fix the docs). A perf claim carries its `--json`
file. A clean negative result is a
deliverable: say so plainly, and add a line to
[`research/README.md`](research/README.md).
