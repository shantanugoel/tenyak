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

**The merge gate is tiered; the canonical change-class -> evidence matrix, approvals and rerun rules are in
[`docs/verification.md`](verification.md).** PRs run build/unit/docs plus affected checks and targeted perf;
the **full gate runs only on maintainer request or at release** (no scheduled nightly full gate).

```bash
tools/gate plan --base main --diff   # required checks, reasons, estimate, budget/escalation
tools/gate pr --base main --diff     # run the PR plan (10-15 min normal; shared kernel up to ~30 min)
tools/gate full                      # complete gate (maintainer request or release)
tools/gate unit fast cpu             # focused CPU + tiny suite
tools/gate unit                      # seconds after the tree is built, no GPU lease
tools/gate fast --lanes 1            # the tiny checks one at a time (default: 3 lanes)
tools/gate fast --allow-env          # with TENYAK_* set: recorded, never a baseline
```

The stage list below is the technical reference for `tools/gate full` and stage slices; the policy lives
only in [`docs/verification.md`](verification.md).

After the cold-load checks, `correct` and `fp8` run each real-model check
(bar `storecheck`) against a weight holder; a step that was meant to and did not map it fails, as
does a cold-load step that did. Inkling, `perf` (bar its warm-boot timing's own short-lived holder) and BF16 `exact` never use one.
The report ends with the time of every step.

| stage | what it runs |
|---|---|
| `unit` | the CPU-only tests, no GPU lease: `cargo clippy --workspace --all-targets`, every crate's `--lib` tests, the FFI-check tests (`cargo test -p tenyak-cuda --test ffi_check`), the pick-table loader test (`--test lt_pins`), `sampler`, the tokenizer `crosscheck`, the doc tests, `tools/docrefs` (the docs' `*.rs` references resolve), `tools/test_quiet.py` (the quiet window's own tests, and with them `tools/test_gate_models.py`: the `bench/models.toml` schema, its tracked paths and the report's model × check matrix, `tools/test_provenance.py`: the bench `--json` schema and its agreement with the printed metrics, `tools/test_numerics_epoch.py`: the `NUMERICS_EPOCH` drift rule and the `--update-baseline` reference decision, `tools/test_sasscmp.py`: `tools/sasscmp`'s `KERNEL_ID` modes, `tools/test_ab.py`: `tools/ab`'s provenance rules, verdicts and lease refusals, `tools/test_readme_numbers.py`: the README headline renderer and source validator, and `tools/test_release.py`: the release report's verdicts and refusals; the row reports how many tests ran) and `tools/test_knob_policy.py` (the knob registry's projection: the preflight, the expiry refusal, redaction and the report) — all with `CUDA_VISIBLE_DEVICES=""`, so a test that reaches for the GPU fails here instead of waiting on the lease. The real checkpoints' configs, tokenizers, prompts and the Inkling image goldens are required (no weights are read): a missing one fails the stage and names the test that needs it, and a printed skip is rejected |
| `fast` | tiny-model suite (`qsaselcheck` (the QSA selects against a CPU reference and the decode scorer against `k_qsa_score`, bit for bit), `inkattncheck` (Inkling's loop-state kernels against the original ones, and the fused decode message-gate chain against the four-launch chain it replaces, bit for bit) and `inkmoedcheck` (Inkling's decode expert kernels `k_moed_*` against f32 and float64 host models, row-invariant, with negative controls), `forwardcheck`, `schedcheck`, `prefixcheck`, `forkcheck`, `kvpoolcheck` — the last four also under fp8 and nvfp4 KV — `verifycheck` (speculative verify forced through every rejection position, a stop, several sequences, a fork, the Inkling ring wrap and the MTP head rewind) and `prefixcheck --faults` on tiny Qwen MTP and tiny Inkling at default KV), `hccheck --small-coded` (the coded decode hyper-connection mixes against the raw kernels, bit for bit, T = 1..16, with a zero-trailer negative control that must fail; #71), `decodecheck` (capped: exactly 3 known DeltaNet failures; uncapped on the FP32 and BF16 fixtures: every QSA and router index proven, see below), `moefp8check`, the model-free kernel checks `ltcheck`, `moedcheck`, `qsatccheck`, `skinnyfp8` at the real shapes, and `ngramcheck` (n-gram row ids vs the oracle), `kvqcheck`, `logprobcheck`, `batchcheck` (tiny Qwen; tiny Inkling inside the 16-row window plus its bit-exact isolation phase, see below), the tiny-Inkling GPU tests (`cargo test --test gpu_inkling2` for `tenyak-engine` and `tenyak-cuda`: DSpark vs its oracle, decode wraparound, fp8 KV, sconv rollback, attn decode), `gpu_prefix_fingerprint` (the prefix-store fingerprint of the tiny Qwen4 and Inkling checkpoints, pinned byte for byte), `gpu_bufspec` (both models' core owners — Qwen4 workspace, state pool and rotary table, Inkling state pool and workspace — live buffers against the tables they allocated from, one test at a time), and `serve_e2e.py --tiny` (the HTTP surface of all four APIs, timings, `/metrics`, structured outputs, logprobs, queue/timeout/shutdown, `n > 1`, prefix store; each with a control), tiny Inkling's `forwardcheck`, `schedcheck` and its `--invariants`, `prefixcheck`, `forkcheck`, `kvpoolcheck`, `graphcheck` (permutation replay plus the architecture's group-boundary line), `rowinv`, `detcheck` at default and fp8 KV (`forwardcheck` at default KV only, #95), `inkdecodecheck` against the teacher-forced decode goldens, `logprobcheck` with the tiny tokenizer fixture, and the serve smoke row (`serve_e2e.py --smoke`: one streamed chat, `/metrics`, clean exit); tiny Qwen `graphcheck`, `rowinv` T=8/16 and `detcheck` T=1/32/400; tiny NemoChonk `visioncheck` and `visionfwd` against the tiny vision goldens, `prefixcheck` on the combined trunk+MTP+vision checkpoint (including the image and MTP-image lines) and the vision serve smoke with and without the drafter, plus `schedcheck` (and `--invariants`), `prefixcheck` (also pooled and `--faults`), `forkcheck` (also pooled), `kvpoolcheck`, `verifycheck`, `graphcheck`, `rowinv`, `detcheck` and `batchcheck` at both fp8 and bf16 KV (its MTP golden check runs in `forwardcheck`) || `sanitize` | `compute-sanitizer` over the tiny-model checks, one at a time: memcheck (`--padding 4096`) on 38 of them (with the coded-GEMM and coded-HC checks, Inkling's `inkattncheck` / `inkmoedcheck`, tiny Inkling's `forwardcheck` / `schedcheck` / `forkcheck` / `logprobcheck` / `inkdecodecheck` / `batchcheck` / pooled `prefixcheck` under fp8 KV, and tiny NemoChonk's `forwardcheck`, coded `forwardcheck`, `schedcheck` / `forkcheck` / `batchcheck` / pooled `prefixcheck` under fp8 KV, `prefixcheck` on `tiny-vision-mtp` under fp8 KV, `visioncheck` and `visionfwd`), racecheck on 17 (see "Sanitizer" below), about 20 min; 0 errors, 0 warnings, the check's own pass line || `cpu` | `imgproccheck`, `jpegcheck` (bit-identical to Pillow), decoder fuzz under an 8 GB cap, `videoproccheck`, `grammarcheck` (Qwen4; Inkling and NemoChonk too when present), and the README headline table (`python3 tools/readme-numbers --check`) |
| `correct` | real checkpoint: `forwardcheck`, `mtpcheck`, `graphcheck` (permutation replay and Qwen4's group-boundary split; also `graphcheck head off`), `servecheck`, `schedcheck --spec-only`, `structcheck`, `logprobcheck`, `prefixcheck`, `forkcheck`, `visioncheck`, `visionfwd`, `mmcheck` (+ `--spec`) against HF; MTP and DFlash2 everywhere speculation applies; `nllcheck` and 2-stream `multibench` per KV format; `qsa select exact` (`rowinv` over a 16.6k prefix with `TENYAK_CHECK=qsa-exactcheck=…`: tile-max and multi-block selects against the legacy kernel, bit for bit) |
| `exact` | `multibench` at 4, 2, 1 streams: MTP and DFlash2 output == plain output == the saved reference |
| `fp8` | FP8 checkpoint when present: `storecheck`, `nllcheck` against BF16 next to BF16's chunk-size noise floor, `multibench` exactness |
| `inkling` | Inkling-2-Mini when present: `multibench` at 4 and 1 streams, DSpark == plain == `bench/ref/inkling_multi-*`; the real-checkpoint correctness rows (`forwardcheck` against the fp32/bf16 oracles, `prefixcheck`, `forkcheck`, `visioncheck`, `logprobcheck`, `rowinv` T=8/16 across the SWA window, `detcheck` T=1/20/400 with `--runs 2`, `structcheck`, `graphcheck` (permutation replay and cross-boundary key reuse)); and the real-checkpoint GPU tests (`cargo test -p tenyak-engine --test gpu_inkling2_real`: DSpark and the vision tower against their oracles) |
| `nemochonk` | NemoChonk-Nano-95B-A7B: `multibench` at 4 and 1 streams, plain and MTP, output == plain == `bench/ref/nemochonk_multi-*`; the real-checkpoint correctness rows (`forwardcheck` against `refdata/nemochonk/real`, NLL on 16,384 tokens against the saved fork reference next to its two-run A/A floor, fp8 vs bf16 KV NLL next to the measured decode-vs-prefill noise floor, `prefixcheck`, `forkcheck`, `schedcheck --spec-only`, `rowinv` T=16, `detcheck` T=1/20/400, `visioncheck`/`visionfwd` with their faults, `serve_e2e` with images) |
| `perf` | prefill, decode (including NemoChonk's 4-stream 8k row), multibench, cold and warm boot per checkpoint, and the mixed-load latency row (three decoding agents beside a 64k uncached prompt: overlap ITL p99 / mean and the long prompt's TTFT, #105), against `bench/baseline.json` |

Real `prefixcheck --faults` stays off the gate (tiny Inkling gates all seven fault
sections; on a real checkpoint every store, pool and disk budget is sized from the
engine, and one engine is alive at a time, #221), and `logprobcheck`'s normal row
covers its speculation helper (`--spec-only`).

A test that cannot find its fixture fails; GPU tests live in `crates/*/tests/gpu_*.rs`,
never in `--lib`, so `cargo test --lib` (and `tools/gate unit`) needs no GPU. The two
that need checkpoint weights or an optional checkpoint — Inkling-2-Mini's store and
the FP8 config — are standalone targets in `crates/tenyak-model/tests/`, run at the
start of the `inkling` and `fp8` stages.

**The `--lib` floor comes from the main base's gate evidence, never a literal.**
`unit / unit tests` takes the merge-base of `HEAD` with the main ref
(`refs/remotes/tenyak/main`, else `origin/main`, a unique other remote main, else local
`main`) and reads `refs/notes/gate` on that base — or on its second parent, only when
the merge commit has the same tree. A usable note is a clean default-environment PASS
with every non-optional stage and exactly one `unit / unit tests / pass / N passed`
row; a branch's own note never lowers the floor. Publish and fetch notes after each
merge (`git push tenyak refs/notes/gate`, `git fetch tenyak
refs/notes/gate:refs/notes/gate`); without usable evidence the gate counts the base's
`--lib` tests in a private `git archive` copy (an extra base build — fetched notes
avoid it), and fails rather than fall back to zero. Never edit the floor to make a
count fit. A deliberate net test removal must be acknowledged exactly:
`tools/gate unit --ack-lib-removal COUNT ISSUE` (both positive decimals, given once,
only when the unit stage runs), e.g. `--ack-lib-removal 1 184` for 386 → 385. It is
refused when stale, larger or smaller than the actual loss, or when it would leave no
tests; a loss without it fails, and the next merged, tested main tree establishes the
new count. The report records the base, source, minimum and observed count outside
the check table (and in `report.json` as `unit_floor`).

**Engine settings are flags, not environment.** Every bench and check takes
`--kv-cache-dtype`, `--kv-cache-gb`, `--drafter mtp|off|dflash2` (default `mtp`, the
checkpoint's own drafter; not the server's `auto`), `--drafter-dir`, `--mtp-head` (keep
the MTP head beside DFlash2), `--spec-k` and `--print-options` (print the first engine's
spec as JSON and exit before any weight opens). `--slots` and `--max-len` are taken only
where the binary's sections are not pinned to a size. A new bench or check calls
`checkkit::init` and builds through `checkkit` (`crates/tenyak-engine/src/checkkit.rs`);
`tenyak-serve` and `memplan` have flags of their own.

The checkpoints, fixtures, drafters, prompt sets, KV formats and each preset's
published floors live in [`bench/models.toml`](../bench/models.toml), which
`tools/gate` loads with Python 3.11+'s `tomllib`: one `[models.<id>]` per real
checkpoint, one `[presets.<id>]` per daily preset. The step lists and commands are
unchanged; the manifest only says which checkpoint and fixture each recipe uses, and
`unit` checks the schema and that every path it references outside `models/` and
`refdata/` is tracked and on disk. The report's `## model × check` section gives
each model a PASS / FAIL / not run / not applicable per logical check, so a gap is
visible: `not run` also covers a check no stage runs yet, a re-seeded reference or
an allowed drift, and a metric that was filtered out or has no baseline, and a row
marked `(shared by arch)` is one tiny-fixture or kernel run standing in for every
checkpoint of that architecture, never the real weights. A cell marked `not applicable`
carries its reason in `bench/models.toml` (`[tiny.inkling.not_applicable]` /
`[tiny.qwen.not_applicable]`), footnoted below the matrix. The verified max contexts
and their headroom floor are data in the manifest, not something the gate schedules;
the method is [`bench/README.md`](bench/README.md) and #114 re-measures them.

A change to an allocation path is proved twice. `cargo test -p tenyak-engine --test
gpu_bufspec` (`fast`, under its lease, `--test-threads=1`) checks both models'
core owners' live buffers (Qwen4 workspace, state pool and rotary table; Inkling
state pool and workspace) against the tables they allocated from: the lengths,
the ownership, and that a view's pointer
really is inside its root; every other owner asserts the same against its table when
it is built, which the stage's engines and checks exercise. The parent's low-level
allocation trace — `(backing, bytes, vmm offset, borrowed)` for every successful
`DeviceBuf::new`, `DeviceBuf::borrowed`, `PinnedBuf::new`, `VmmRange::reserve`,
`VmmRange::map` and `Lt::new`, in call order — is captured with a temporary hook in
`tenyak-cuda` and compared with the candidate's trace, which must be byte-identical;
nothing is committed (the captured rows are evidence in the issue's notes), the hook
is removed before the clean build, and `tools/sasscmp` and `detcheck --cmp` then show
the kernels and the outputs did not move.

A perf metric outside its tolerance (prefill 2.5%, decode 2%, multibench 3%,
cold 12%, warm 15%: a few times run-to-run noise; mixed load per preset from
`bench/models.toml` `mixed_tol_pct`, set from the measured A/A spread) is not
failed on the spot:
the gate builds the base commit in `tmp/gate/base`, measures both builds
alternately twice each, and fails only if the new one is slower by more than
the tolerance. A metric **better** than its baseline by more than the tolerance
is marked `IMPROVED` and goes through the same A/B: a single unconfirmed
improvement warns and passes, while a confirmed one (both pairs better and the
mean gain above tolerance) fails as `IMPROVED (A/B)` with the exact
`tools/gate … perf --merge-baseline --metrics …` command to re-record it. A preset's three mixed metrics are re-measured as one group (one
run per arm, all three keys), because one mixed run produces all of them. A
change that legitimately moves numerics passes with `--allow-drift` once
`forwardcheck`/`mmcheck` vouch for it, and `--allow-drift` itself needs a
`NUMERICS_EPOCH` bump (see "Changes allowed to round differently").
`--update-baseline` compares before it overwrites: an identical reference is
kept (so a perf-only re-record needs neither flag) and a drifted one is refused
without `--allow-drift`. Record a new
baseline with `--update-baseline` (or `--merge-baseline --metrics ...` for a
subset) and commit `bench/baseline.json` with the change. The gate holds one
exclusive lease, writes to `tmp/gate/runs/<time>/`, and on a clean tree
attaches its report as a git note: `git notes --ref=gate show HEAD` is the
recorded bar.

Tests that construct a Gate must give it a private root under the checkout's
`tmp/` before construction and clean up only that root.

Every measurement the perf stage reads runs inside an exclusive **quiet
window**: the whole `perf` stage (fresh numbers, boot eviction, the base build
and each new/base/new/base re-measure, never released between arms) and, when
perf is still to come, the multibench group of `exact`, `fp8` and `inkling`
whose throughput perf compares against its baseline. The gate's own host work
(the build, cargo tests, the CPU-only stages) takes the window shared. The
report's `## time` section prints each window — `perf quiet waited 12.4 s,
held 324.1 s, load1 mean 2.10 max 4.30 (65 samples)` — the total exclusive
wait, and the A/B counts (suspect metrics, tagged steps, base steps, base
build seconds); the same fields are in `report.json` as `quiet_windows`,
`ab_metrics`, `ab_tagged_steps` and `base_steps`. A window that cannot be
taken (a timeout, an interrupt) fails the run instead of measuring next to
other work, and never records a baseline.

The gate refuses any `TENYAK_*` variable it does not set itself, because an
exported flag changes every step. Which names it accepts, drops and redacts is
read from the knob registry's projection (`tools/knob-policy.json`, "The knob
registry" below), never from a second hand-written list: its own
`TENYAK_GATE_INNER`, `TENYAK_GPU_LEASE` and `TENYAK_COLD_INNER`, plus
`TENYAK_KERNEL_DIR` when it is this checkout's `kernels/` as an absolute path;
`TENYAK_HOLD` is dropped. `--allow-env` runs anyway: the report and note list
the variables and mark the run non-default, so `--update-baseline` /
`--merge-baseline` refuse it and `exact` does not seed a missing reference. A
secret — a name the registry marks secret, or one containing `API_KEY`, `TOKEN`
or `SECRET` — never reaches the report, the note or stdout: it is shown as an
anonymous `secret=<redacted>`, and two of them stay two entries. The step
table's `env` column is each step's own overrides.

### The knob registry (#92)

Every `TENYAK_*` name is one row of `crates/tenyak-knobs/src/table.rs`: type,
default, the rule its reader compares by, class, scope, owner, expiry, whether
it changes arithmetic, and whether it is secret. The crate is std only, so the
tokenizer and the server link it without CUDA, and it is re-exported as
`tenyak_engine::knobs`.

* **Registration is forced.** `registry_complete` walks `crates/`, `kernels/`,
  `tools/` and `bench/models.toml` for `TENYAK_[A-Z0-9_]+` and fails on a name
  with no row (a typo included); the reverse test fails on a row nothing
  mentions any more. Both run in `--lib`, so `tools/gate unit` catches them.
* **The reference is generated.** `docs/CONFIG.md`'s knob region and
  `tools/knob-policy.json` come from the same rows:
  `cargo run --release -p tenyak-knobs --example knobgen -- --write`
  regenerates both, `--check` and `unit` fail when either is stale, and
  `--print-config-md` prints the region. Never hand-edit inside the markers.
* **Expiry is a release, not a date.** `expires` is `stable` or the first
  release in which the knob may not exist, compared numerically against
  `crates/tenyak-engine/Cargo.toml`. A row that is due needs an explicit
  disposition or a reviewed renewal — never an automatic extension — and the
  gate refuses a run whose rows have expired, before any build or lease.
* **A binary only observes.** `knobs::scan()` prints one `[knobs]` line on
  stderr listing the non-default runtime knobs the process started with
  (`[knobs] (defaults)` when there are none) and warns about a name nobody
  registered; it changes no reader, default or number, and `knobs::resolved()`
  is the same snapshot for #93's provenance. A secret is anonymous there too.
  Unknown names only warn here: turning that into an error is a separate
  decision once a week of runs shows no false positives.
* **The gate's refusal is separate** from that banner: a registered ordinary
  or build name, an unknown name and a name set to its own default are all
  stray at the gate, whatever the binary would print.

`decodecheck` has two contracts. The capped `fast` rows (`decodecheck` on the FP32 fixture, and `decodecheck coded`) run with `TENYAK_CHECK=max-layers=3`, which skips the QSA layer. The uncapped rows (`decodecheck uncapped` on FP32, `decodecheck uncapped bf16` on BF16) run every layer and prove every captured integer tensor: the 32 router `topk_indices` (I64, 2 entries) exactly, and the 8 QSA `topk_indices` (I32, 35 entries: 8 four-token groups, then a 3-entry tail, −1 padding) exactly, except that a row may list the same groups in another order where it selects every position the query can see (`golden::qsa_row`). There the order cannot change the output. BF16 uses that once, at step 0, where groups 2 and 5 score 0.9 % apart, and its gate row accepts it only there. Where the budget binds (steps 3–7), order is compared exactly.

The float failures are pinned by name, **exactly these and no more**: `step.7.deltanet.2.{core,norm_out,out}` on both fixtures, and `step.6.deltanet.0.core` on BF16. They are bf16 precision, not an accumulated error (#189). The bound is 2 % of a tensor's largest value, which for these tensors (`core` is about 1e-4) is three to five bf16 rounding steps. Upstream's own bf16 and fp32 runs differ by up to 2.96 % (`core`), 2.76 % (`norm_out`) and 2.38 % (`out`) of the largest value over the 24 layer-steps, and break the bound at step 6, layer 0; the engine's worst is 2.23 % against FP32 and 2.54 % against BF16. The carried `recurrent_state` is no worse where the failures are: after step 6 it is off by 0.43 % of its scale, inside the 0.41–1.14 % of steps 0–5. At step 7, layer 2 itself the references differ by less (0.93 %) than the engine does (2.23 %), so the bound is not widened and the names stay pinned. Eight steps do not rule out a slower drift. (Count with `grep -E '^step.*FAIL'`: `grep -c FAIL` also matches the summary line.)

`batchcheck` runs four sequences in batched calls and again one at a time, and compares every capture at 2 %. Inkling switches kernel family at 16 rows (`ROW_INVARIANT_MAX_T`: attention, the dense GEMMs and the experts). The prefill attention packs its probabilities to bf16 for the tensor-core product and the decode attention keeps them in f32, so across the window the experts' inputs differ by bf16 steps; the NVFP4 experts quantise each input row to 4 bits, which turns those into whole FP4 steps. Measured on the 18-row batch (#190): before the first `moe_out` every capture is within 0.77 %, except one router row where two experts' selection scores are 3.5e-4 apart and move by 8.7e-4, so the other one is selected. `moe_out` then differs by up to 0.94 of its scale, and exactly as much with both sides forced onto either expert family (`TENYAK_CHECK=moed-max-t=0` or `32`). So tiny Inkling is compared only where both sides take the same kernels: `batchcheck tiny Inkling` keeps the batch inside the window (`--lens 5,1,7,3`; bit-identical). `--isolation` proves slot separation across the window: the 18-row batch and its four decode steps are run again with each slot's tokens changed in turn, and the other slots stay bit-identical. Above the window no batched-vs-sequential bound is gated for Inkling: the prefill kernels are not row-count invariant (74 rows against 17 to 20: within 2 % through visit 3, worst rel 1.98 by the last visit; #242). Tiny Qwen (bf16 experts) keeps the 18-row batch at 2 %.

### Sanitizer

`tools/gate sanitize` runs the tiny-model checks under `compute-sanitizer`, in
the gate's single GPU lane (concurrent sanitizer processes contend in the
driver: three at once took 427 s against 299 s serial). A row passes only with a
sanitizer summary of **0 errors (racecheck: 0 errors and 0 warnings)**, the
check's own exit status 0 and its own pass line (`decodecheck`, which exits
non-zero by design: exactly its 3 known failures) — a crash or a run that did
nothing cannot pass. memcheck runs with `--padding 4096`, so a read just past a
`cudaMalloc` lands in a guard; it sees overruns only at `cudaMalloc`
granularity, not inside one arena or VMM pool, so "0 errors" is no more than that.
`decodecheck` must also run to its end (exit status 1 and its `N checks over …,
SOME FAILED` line), so a crash after the known failures cannot pass. Each row
runs with `--target-processes application-only --kill`; one that runs over
4 minutes (the slowest takes ~134 s) is killed, with every process of its session,
and fails, so a stall costs 4 minutes of the gate's GPU lease instead of hanging
it.

Not in the stage, run by hand when touching that code (all 0 errors when this
was set up):

```bash
tools/gpu compute-sanitizer --tool memcheck --padding 4096 target/release/kvpoolcheck tools/oracle/tiny-model-mtp   # 172 s
tools/gpu compute-sanitizer --tool racecheck target/release/gdncheck --t 320 --bench 0   # k_gdn_chunk2, the real model's GDN kernel (the tiny model's Dv = 16 never reaches it); ~30 s
```

`prefixcheck` at bf16 KV (the fp8 / nvfp4 runs take the same paths
and the quantised kernels), `kvpoolcheck` on tiny Inkling as well as tiny Qwen,
`serve_e2e` (a multi-process HTTP harness),
`storecheck --slice-fault` (fault injection) and racecheck of `moefp8check`
(> 8 min) are left out.

**A finding.** Re-run the one check with `--show-backtrace device
--print-limit 0 --save tmp/x.san` and `TENYAK_DEBUG=nopdl` to tell a PDL-overlap
artefact from a real bug. A real out-of-bounds, misaligned or uninitialised read
or shared-memory race is fixed in the kernel (one commit per fix, with the
check that reaches it and `tools/gate fast`). Only a benign case (an idempotent
racy write of identical values, a sanitizer limitation) is suppressed, and only
in `tools/sanitizer/suppressions.xml` (the gate passes `--suppressions` when
the file exists), as narrow as the format allows (kernel name and error kind),
under an XML comment giving the justification and the run that showed it. A
real bug that cannot be fixed on the spot gets an issue, a suppression that
points to it, and a line in the PR — never a silent one. There are none now.

### Verification discipline — not optional

* **Faithfulness beats accuracy.** Where upstream rounds an intermediate to
  bf16, the engine rounds too.
* A tolerance comes only from the oracle's own bf16-vs-fp32 floor or a direct
  two-run measurement. **Never fit a bound to make a check pass**, and print
  the strict verdict beside the bound used.
* Every check needs a **negative control that actually fails**. Two that are
  invalid: `TENYAK_CHECK=moe-zero` (leaves stale descriptors without a prior
  shape) and rolling the tiny model's indexer selection (its budget covers all
  12 groups, so the set never changes).
* Compare floats with `tenyak_cuda::testutil` (`diff`, `same_bits`, `worse`),
  not a hand-written fold: `f32::max` drops a NaN and `NaN > bound` is false, so
  a NaN passes. There one non-finite value on either side fails the comparison.
* The two-run pattern (`forwardcheck`, `mtpcheck`, `visioncheck`): one run
  replays the goldens' discrete decisions, one chooses for itself; bound the
  second by `drift + |own − injected|` (an exact triangle inequality). The
  injected run must stay inside `drift` on its own, or a broken kernel can
  launder itself through a large flip term.
* The oracle is HF Transformers (`tools/oracle/`, venv `refdata/venv-oracle`,
  goldens in `refdata/oracle/`), compared layer by layer, not only at the
  logits. llama.cpp (`tools/refbench/`) is an independent second check.

### "Should be identical" changes

For a refactor of kernel *files* (moving code between `.cu`s, a header change, a
flag that should not matter) the first proof is machine code, not behaviour:
`tools/sasscmp OLD NEW` compares `cuobjdump -sass` of two object sets (a
directory of `.o` or `--old A.o B.o --new C.o`; exit 0 = identical). Save the
objects before the change (`cp target/release/build/tenyak-cuda/<hash>/out/*.o
tmp/old-obj/`; pick the `out` whose `libtenyak_kernels.a` is newest) and
compare after. It ignores nothing but addresses and the anonymous-namespace
tag, so a moved kernel is still identical and a changed register is not.

The same canonicalisation gives the build's `KERNEL_ID`
(`tools/sasscmp --kernel-id DIR`, also printed as `kernel_id` on the
`tenyak-cuda:` build line): two builds have an equal `KERNEL_ID` exactly when
`sasscmp` reports IDENTICAL for their objects, so a comment-only edit or a
kernel that moved between `.cu` files keeps it and one changed encoding word
does not. Computing it needs `python3` and the toolkit's `cuobjdump` next to
`nvcc`. `cuobjdump` uses `nvdisasm` to disassemble the kernels. For a minimal
CUDA 13.0 installation on Ubuntu, install `cuda-cuobjdump-13-0` and
`cuda-nvdisasm-13-0`.

Then the end-to-end check:

```bash
git stash; cargo build --release ...
tools/gpu ./target/release/detcheck M --t 400 --runs 2 --nocap --dump tmp/det_400.bin
git stash pop; cargo build --release ...
tools/gpu ./target/release/detcheck M --t 400 --runs 2 --nocap --cmp tmp/det_400.bin
```

The evidence is the `cross-process: identical to …` line (`--runs 1` makes the
in-process verdict vacuous; `detcheck` always exits 0).

For the QSA indexer select, ties at the budget boundary are broken by the
legacy traversal order (chunk, warp, lane, iteration), **not** lowest index;
`out_idx` is a function of that set and decode attention is order-sensitive.
`detcheck` prompts (≤ 512 rows) never reach a binding budget, so they cannot
prove a select change. The oracle is `qsaselcheck` (`--quick` under sanitize)
plus `TENYAK_CHECK=qsa-exactcheck=N,qsa-exactcheck-min-pos=P`, which runs the
legacy select next to the new one on the real scores and compares `out_idx` and
the visible scores bit for bit; use it through `rowinv` with a prefix long enough
(16k+) that the budget binds (see the gate's `qsa select exact` item).
A *scorer* change is not proven by that (both sides use the production scorer): `qsaselcheck`'s scorer section
runs the decode scorer against `k_qsa_score` bit for bit, and `TENYAK_CHECK=qsa-selfcheck=N,graph-max-t=0`
does the same on real data at T < 32 (decode, verify).
`TENYAK_KERNEL_FILES=tenyak_qsa*` now covers the split select file too.

Use T = 1 (decode split), 20 (mid path) and 400 (pipelined MoE ≥ 256,
tensor-core QSA ≥ 64); `--t` ≤ 512. `forwardcheck` does not reach the
tensor-core QSA path (its prompts are under 64 rows): the `TENYAK_CHECK=qsa-*selfcheck`
keys (`docs/CONFIG.md`) validate it.

A change that touches the prefix-store fingerprint
(`crates/tenyak-engine/src/fingerprint.rs`, the runners' `prefix_fingerprint`)
must leave `crates/tenyak-engine/tests/gpu_prefix_fingerprint.rs` passing
unchanged: re-recording its digests invalidates every user's NVMe store, so
that is a behaviour change in a PR of its own.  Those goldens pin the **model**
digest only; the build identity is added after it by `with_build_identity`
(which has its own unit golden in `fingerprint.rs`) and never moves them.

**Speculative decoding must stay bit-identical to plain decoding.** Every
kernel on the verify path must compute row i of a T-row forward as a one-row
forward would, or a near-tie flips. The window is `ROW_INVARIANT_MAX_T` = 16
(`tenyak_engine::row_window`, mirrored as `TY_ROW_INVARIANT_MAX_T` in
`kernels/tenyak_api.h`); the skinny GEMM, the fused small-T MoE and the
decode-sized hyper-connection kernels all cross over at it, and no setting moves
it. Past 16 rows a row may round differently from a one-row call and MoE routing
amplifies it, so compare such calls with `nllcheck`'s noise floor, never bit for
bit. Check with `rowinv`, then end to end:

```bash
tools/gpu ./target/release/rowinv models/qwen4-35b-a3b-fp8 --prompt bench/prompts/math.ids --cont bench/prompts/agent-short.ids --skip 148 --t 8
./target/release/schedbench M --spec-k 0 --prompt P --len N --decode 256 --save ref.txt
./target/release/schedbench M --drafter dflash2 --drafter-dir models/dflash2 --prompt P --len N --decode 256 --cmp ref.txt
```

### Changes allowed to round differently

**Bump `NUMERICS_EPOCH`** (`crates/tenyak-engine/src/numerics_epoch.rs`) by
hand in any PR whose outputs drift for a reason the canonical SASS cannot see:
Rust or C++ host code that picks a split, chunk, order or format (launchers in
`kernels/*.cu` included), or a numerics knob's default.  `tools/gate
--allow-drift` refuses an unbumped epoch before it takes a lease or builds
anything: the working tree's epoch must exceed the epoch at every base — an
explicit `--base REF` (an unresolvable one is refused, never read as 0), else
`bench/baseline.json`'s `commit` (or `--baseline-file`'s, skipped with a note
when the clone cannot resolve it) and the main-line merge-bases (attached
`main` uses its upstream's, else `HEAD` itself; any other branch or a detached
HEAD uses the sorted `refs/remotes/*/main` refs plus `refs/heads/main`, which
is skipped only when it is HEAD's own commit and a remote main merged).  Zero
resolvable bases are refused.

Judge them at the logits against the noise floor of a known-harmless change,
a different prefill chunk. `PARENT` is a release build of the commit without
the change (its own checkout and `target/`):

```bash
PARENT/target/release/nllcheck M --ids refdata/prompts/essay.ids --chunk 2048 --n 6144 --save ref.txt
./target/release/nllcheck M --ids refdata/prompts/essay.ids --chunk 2048 --n 6144 --cmp ref.txt               # the change
PARENT/target/release/nllcheck M --ids refdata/prompts/essay.ids --chunk 1024 --n 6144 --cmp ref.txt          # noise floor
```

On raw essay text the floor is ~92.4% argmax agreement and mean NLL within
±0.005; per-position |ΔNLL| ~0.14 is normal (MoE routing flips amplify bf16
noise: HF and the engine agree on argmax at only 84–91% of positions).
`causalcheck` tells a causality leak (a jump) from that amplification (steady
growth from rel ~1e-5).

* **Do not judge quality on text inside a user turn**: the model is not
  trained to predict it (NLL ~4.4 vs ~2.0 raw, in HF too).
* **Do not measure acceptance on raw-text greedy continuations**: they fall
  into repetition loops any drafter predicts. Use the chat prompts in
  `bench/prompts/`.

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
