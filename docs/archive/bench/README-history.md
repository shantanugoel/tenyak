# Benchmarks

Current generated tables: [`current.md`](current.md) (per-model results from `bench/results.json`).
Coverage and explicit gaps: [`coverage.md`](coverage.md). Audit: [`audit.md`](audit.md).
Workload catalog: [`../bench/workloads.toml`](../../bench/workloads.toml). Sweep commands: [`sweeps.md`](sweeps.md).
Refresh with `tools/bench_workloads.py --write` after recording results; `tools/readme-numbers --write` updates the README headline.

| file | contents |
|---|---|
| [`qwen4-35b-a3b.md`](qwen4-35b-a3b.md) | Qwen4-35B-A3B, BF16 and FP8: decode, speculation, prefill, long context, prefix cache, pooled KV, KV quantisation, boot, vision |
| [`inkling-2-mini.md`](inkling-2-mini.md) | Inkling-2-Mini (NVFP4/MXFP8): decode, DSpark MTP, prefill, next-turn TTFT, memory, boot |
| [`nemochonk-nano-95b-a7b.md`](nemochonk-nano-95b-a7b.md) | NemoChonk-Nano-95B-A7B (MXFP4/MXFP8/BF16): prefill, decode, speculation, next-turn latency, 1M context, images, correctness |

## Headline: a daily multi-agent coding server

The generated headline table (gate metrics and sourced non-gate values, with
prompt-set labels) is in the [README](../../README.md#performance); this table
keeps the detail it does not render.

| | Qwen4-35B-A3B FP8 | Qwen4-35B-A3B BF16 | Inkling-2-Mini |
|---|---:|---:|---:|
| resident weights | 37.0 GiB | 67.7 GiB | 18.8 GiB |
| plain decode at 8k / 64k / 128k | 42.7 / 41.4 / 41.1 | 35.4 / 35.3 / 34.4 | 32.7 / 25.4 / 18.3 |
| next-turn TTFT, cached, about 8k / 32k / 64k | 0.21 / 0.23 / 0.21 s | 0.30 / 0.34 / 0.30 s | 0.30 / 0.35 / 0.47 s |
| same turn, cold | 1.7 / 6.5 / 13.3 s | 1.6 / 6.6 / 13.4 s | 3.6 / 14.0 / 29.6 s |
| agents' p99 inter-token latency while a 64k prompt is prefilled beside them / that prompt's TTFT | 388 ms / 27.1 s | 513 ms / 36.4 s | 601 ms / 35.9 s |

Updated 2026-12-16 (#121): all 52 metrics in `bench/baseline.json` were re-recorded on `dd4561a51`
as the per-metric median of three clean `tools/gate exact fp8 inkling perf --merge-baseline` runs
(`20261216-212820`, `20261216-220146`, `20261216-223551`), because the gate cannot build an A/B base
older than the engine flags. No median moved beyond its tolerance.
The mixed-load row (see [Mixed-load latency](#mixed-load-latency-105) for the method) and the Inkling
8k/64k plain-decode cells quote those medians.
The other rows are from the 2026-12-12 full gate run (`20261212-221803`, `96bff14`) and the #66
re-measure (`ctxbench --chunk 16384`, FP8 and BF16 8k/128k).
The `41.4` FP8 64k plain-decode cell is `tools/gate perf --merge-baseline` run `20261213-183939` on
`ca7f4a9` (#91).
Not re-measured since #60/#66: Inkling 128k decode, Inkling's short-prompt 1- and 4-stream rows,
and the TTFT rows.

The decode, prefill, boot and TTFT rows were measured at the earlier preset contexts (4 slots at FP8 512k,
BF16 128k, Inkling 384k), not at the maxima in the first rows; they were not re-measured.

Inkling's TTFT rows are at 10k / 38k / 69k of history. Its 4-stream decode is
on short prompts, like Qwen4's chat sets.

## Verified maximum context

The two max-context rows are the recommended `--max-len` (a multiple of 64k, `--slots 4`, daily-preset flags). Each ran on the real machine with **at least 8 GiB of `MemAvailable` left at the minimum**; a larger length that passed only narrowly may be published but not recommended. Configs that ran with less are
listed in each model's file as "absolute max, not recommended". A run is one `tools/maxctx` command under
`tools/gpu --exclusive`, with nothing else heavy on the box and `MemAvailable` back above the start threshold:

```bash
tools/gpu --exclusive python3 tools/maxctx run --model M --kv-cache-dtype T --max-len L --ledger
```

It starts one `tenyak-serve` with the published preset defaults, sends one probe chat, waits for
`[memory] warm_done` (and the slab line for Qwen when `state=resident`), runs four checked short chats, a 20 s
settle, three streaming slots plus the real-text prompt (the `v0.9.0` docs/source corpus, bisected to
`--prompt-frac × --max-len`), and a final checked chat; `--mode boot` stops after settle. It samples
`MemAvailable` and the full breakdown every 0.1 s, timestamps each log line, and kills only its own child below
`--kill-gib` (6.0 default; P3's runs use 8.0). Each run's `summary.json` records the start and minimum
`MemAvailable`, the phase at the minimum, `R_boot = draw − slab at the minimum − required_peak`, the coding,
the prompt tokens and the time.

The KV cache is allocated up front, so the minimum is reached during warm-up, the short chats or the long prefill and does
not depend much on how full the slot is. The memory plan is one itemised plan for both models
(`memplan::MemoryPlan`, [DESIGN.md](../DESIGN.md#3-memory-plan)). Its calibrated startup allowance is **3.5625 GiB
(3648 MiB = 3,825,205,248 B)** (`STARTUP_UNMODELED`, #114 decisions D2 and "U stop"): one constant for both models from `U =
max(3.25 GiB, ceil_64MiB(max R_boot over the counted runs) + 256 MiB)`. `tools/maxctx calibrate DIR...` counts a run
when it started at >= 115.5 GiB `MemAvailable`, is from #113 fix round 1 or later, completed (or ended only by
losing dense), and its pack was not empty; the counted runs and `R_boot` are the calibration table in issue #114's
implementation notes (largest counted `R_boot` 3,540,713,800 B, giving 3.5625 GiB; a value above 3.75 GiB is a stop
rule, and U is never lowered). The v0.10.0 release run of BF16/bf16 320k measured `R_boot` 4,285,297,480 B (3.99 GiB),
above the allowance; it still kept 9.18 GiB `MemAvailable`, the allowance is unchanged, and #208 tracks it. The runtime ledger is diagnostic only and never feeds `U`; its remaining unattributed
gap on long runs (0.75–1.8 GiB) is tracked in #208. Optional features (the dense/HC coded copy and the prefix store RAM) are held to an **8 GiB floor** of
live `MemAvailable` (HC to 9 GiB, its 1 GiB live drift). Qwen BF16/fp8 768k with MTP, and bare Qwen FP8/bf16 768k
with MTP, refuse at 115 GiB under this reserve. See [Inkling memory](inkling-2-mini.md#memory) for the 1M startup minimum. `memplan` and the server startup log print the minimum `MemAvailable` to boot, the **plan-level** figures to
keep dense and to keep HC (`T + U + floor`; the startup forecast `S − (T + U)` with `S` the snapshot's starting
`MemAvailable`, or `total − HOST_BASELINE` without a live sample, is informational and not a veto — the startup live
check and the pack-time re-check decide the effective choice), plus one line per automatic downgrade. Those printed
minima include the calibrated reserve `U`; the pack-time live check still tests `MemAvailable` directly, so actual
runs can vary around `U`. The plan-level keep-dense minima at
U = 3.5625 GiB are **114.66 GiB** for BF16/bf16 320k, **116.38 GiB** for BF16/fp8 640k and **110.61 GiB** for
FP8/bf16 640k; the measured live start `MemAvailable` needed to keep dense coding is **115.5–117.0 GiB** for
BF16/fp8 640k and **113.7–115.0 GiB** for BF16/bf16 320k (the measured ranges from the #113 runs; the dated #114
rows in the model docs record those long-run starts 115.66 / 115.74 / 115.81 GiB and minima). Boot runs record the startup residual
`R_boot = draw − allocated slab − required_peak` (the `effective_peak` residual is informational), check the
measured minimum and OOM count, and check coding. The recommended Qwen4 DFlash2 row (Qwen4 BF16, fp8 KV, 576k,
vision and disk on) boots from 103.35 GiB and its plan-level dense/HC minima are ~113.61/~115.27 GiB; its newest
long-run minimum `MemAvailable` is 9.93 GiB (116.48 GiB start, dense+hc). The BF16/fp8 640k config remains published and still boots, but it may run
without coded weights below about 117 GiB free. FP8/bf16 is recommended at 640k, not 704k ([why](qwen4-35b-a3b.md#207-re-verification-2026-12-18)); its newest long-run minimum `MemAvailable` is 13.02 GiB (116.51 GiB start, dense+hc). Both are from the 2026-12-21 v0.11.0 release runs on `767864f4`; all eight are recorded in the model files. The historical tables below
predate #112/#113; their old `memplan` columns
overstated the real minimum by 8–9 GiB for Qwen4 and 9.5–10 GiB for Inkling (CUDA context, allocator slack and
buffers the old plan left out), and are kept as dated observations, not as current guarantees. Both models plan
GPU-free now: `memplan` reads configs, weight headers and `/proc/meminfo`, never CUDA or weight payloads.
Commands, plans and raw minima are in [`qwen4-35b-a3b.md`](qwen4-35b-a3b.md#verified-maximum-context-4-slots) and [`inkling-2-mini.md`](inkling-2-mini.md#verified-maximum-context-4-slots).

## Release report

`tools/release report --version X.Y.Z --gate-run DIR [--maxctx DIR ...] [--prev vA.B.C] [--out DIR] [--write]`
renders the per-preset release report from one full gate run and the `tools/maxctx` runs on the same
tree. Exit 2 refuses an unusable input (dirty, incomplete, another tree, a bad summary); exit 1 names
every unmet criterion (quality, perf, max context, headline max context) under its preset or "gate".
Regressions against the previous release, headroom drift and `context_policy` mismatches are only
listed. `--write` replaces only the block between the `release-table` markers in
`docs/releases/vX.Y.Z.md`; the prose stays hand-written.

## One long context and short slots

`--kv-slot-floor N` gives every slot a floor of `N` rows inside a pooled KV
budget (`--kv-cache-gb`): 1 × 1M + 3 × 128k keeps a full-length slot beside
three short ones. `memplan MODEL --slots 4 --len 1048576 --kv-slot-floor 131072`
(the preset's vision and disk flags on) prints the exact needed budget and the
floor; the other three presets fit on paper from the same table:

| preset | per-slot floor (128k, GiB) | `--kv-cache-gb` (needed, 4 decimals) | boot / keep dense / keep HC (plan-level, GiB) |
|---|---:|---:|---|
| Qwen BF16, bf16 KV | 2.637 | 28.5547 | 107.47 / 117.73 / 119.39 |
| Qwen BF16, fp8 KV | 1.426 | 15.2344 | 94.15 / 104.41 / 106.07 |
| Qwen FP8, bf16 KV | 2.637 | 28.5547 | 77.48 / 87.74 / 89.40 |
| Qwen FP8, fp8 KV | 1.426 | 15.2344 | 64.16 / 74.42 / 76.08 |
| Inkling, bf16 KV | 4.535 | 49.6055 | 82.61 / n/a / n/a |
| Inkling, fp8 KV | 2.598 | 28.2930 | 61.30 / n/a / n/a |

The three measured harness runs (1 × 1M + 3 × 128k, `--short-prompt-tokens 98304`):

| preset | start (GiB) | min (GiB) | short-slot ITL p99 (ms) |
|---|---:|---:|---:|
| Qwen BF16, fp8 KV | 115.09 | 25.70 | 576.1 |
| Inkling, fp8 KV | 115.71 | 64.30 | 1,174.8 |
| Qwen BF16, bf16 KV | 115.73 | 16.61 | 583.2 |

Qwen BF16/bf16 runs without coded weights on this machine (about 15% slower decode).
The other three presets fit on paper, not run.

## Method

- **Hardware:** NVIDIA DGX Spark (GB10, sm_121), 48 SMs, 24 MB L2 (8–12 MB effective), 121.6 GiB
  unified memory, no swap. Measured read bandwidth: 235 GB/s.
- **Warm unless marked cold.** A number is pass 2 of `--repeat 2`, with the GPU
  uncontended (`tools/gpu --exclusive`). Never compare a cold run with a warm
  one. The bins mark each pass `cold` or `steady` in its `state` line, and
  `multibench` closes with a `decode tok/s:` line that keeps pass 1 apart from
  the steady passes (barrier and `state` line: [DEVELOPING.md](../DEVELOPING.md), coded copy).
- **Cold means evicted:** `tools/coldcache` (`posix_fadvise(DONTNEED)`) runs
  inside the same exclusive lease as the measurement.
- **Real text:** pass `--prompt refdata/prompts/prompt-16k.txt` or the
  `bench/prompts/*.ids` sets. Synthetic ids distort routing (MoE measured 14%
  low) and inflate speculation. A random-id prompt made MTP look 1.64× faster.
- **Profiles** use `TENYAK_DEBUG=profile,gpuprof`. They sync at stage
  boundaries, so headline numbers are never taken with them on.
- **Decode by kernel:** `tools/prof/decbreak MODEL LEN` traces one `ctxbench`
  run with nsys; `tools/prof/kbreak.py` charges each kernel its marginal time per
  decode step (marginal + idle gaps = the step), by kernel and by bucket, and
  `--diff A B` compares two traces. Attribution only: nsys inflates the totals.
- **Profile decode only after graph capture.** While the weight warmer runs no
  CUDA graph is captured and decode is eager (35.6 ms/step against 27.7 at 8k).
  Use pass 2 or later, or `ctxbench --warm-first` (both run behind the
  steady-state barrier); `kbreak.py` refuses eager steps. `multibench` and
  `ctxbench` print a `graphs:` line per pass with the same counts as `/metrics`
  `tenyak:graph_steps_total` (fields: `crates/tenyak-serve/README.md`): a pass
  that ran eagerly shows `eager_miss` where a graphed one shows `hit`.
- **Floors:** `tools/prof/floor.py MODEL` gives the bytes read per decode token
  from the checkpoint headers, and their time at 235 GB/s. For a checkpoint whose dense matrices
  are coded (#60, Qwen4 only) it prints two: the raw one, and the bytes the coded kernel actually fetches when
  given the engine's `[coded]` line (`--coded-log CTXBENCH.log`, or `--coded-raw R --coded-read C`;
  both count the matrices a plain decode token reads, MTP heads excluded).
- **Regression gate:** `tools/gate perf` compares against
  `bench/baseline.json`. Tolerances: prefill 2.5%, decode 2%, multibench 3%,
  mixed load per preset from `bench/models.toml` (`mixed_tol_pct`, set from the
  measured A/A spread).

```bash
export PATH=/usr/local/cuda-13.0/bin:$PATH TENYAK_KERNEL_DIR=$PWD/kernels
cargo build --release
tools/gpu --exclusive ./target/release/ctxbench <model> --slots 1 --len 65536 --chunk 16384 --decode 256 --repeat 2 --wait-resident
tools/gpu --exclusive ./target/release/multibench <model> --prompts bench/prompts/write.ids,bench/prompts/code.ids --decode 256
tools/gpu --exclusive ./target/release/prefixbench models/qwen4-35b-a3b --history 8192,32000,65536
tools/coldboot 2048 "0 1 2"
```

[`docs/DEVELOPING.md`](../DEVELOPING.md) has more benchmark and check commands.

## Agent-turn prompts

`bench/prompts/agent-*.json` (+ `.ids`) are the history of a coding agent just
before its next assistant turn, as `tenyak-tokenize chat` renders it for
Qwen4: a system prompt, a tool list, an earlier `read_file` call with its
result, and the user's request. They exist because the chat sets (`write`,
`code`, ...) are prose: an agent turn is mostly a tool call that *quotes a
file back*, wrapped in control tokens (`</think>`, `<tool_call>`,
`</tool_call>`, `<|im_end|>`), which is what the drafters and prompt lookup
([`research/README.md`](../research/README.md)) are measured on. The files
come from this repo (`bench/prompts/agent/src/`), `bench/prompts/agent/mk.py`
writes the `.json`, `bench/prompts/agent/ids.sh` tokenizes them.

`bench/prompts/ctx8k-{a,b,c,d}.json` (+ `.ids`, 7.6k–8.5k tokens on both
tokenizers) are the same form with a long `read_file` result and a request to
explain it section by section, for long-context A/Bs whose output is prose that
doesn't loop. `tools/ab` runs them as the `ctx8k1x`/`ctx8k4x` sets
(`[ab_prompt_sets]` in `bench/models.toml`, which also has `agent1x`/`agent4x`).

| prompt | tokens | what the model emits (plain greedy, BF16, `--decode 1024`) | used for |
|---|---:|---|---|
| `agent-plan` | 849 | a one-line thought, `</think>`, `read_file` call, `<|im_end|>` (38 tokens) | control slice |
| `agent-short` | 532 | a one-line thought, `</think>`, a `grep` call (48) | control slice |
| `agent-edit` | 2806 | ~400 tokens of thinking, `</think>`, two `str_replace` calls quoting `floor.py` (696) | slice, lookup (copy) |
| `agent-edit-rs` | 2949 | thinking, then `str_replace` calls quoting `hc.rs` with Rust doc comments (684) | lookup (copy, Rust) |
| `agent-write` | 1191 | a short thought, `write_file` with the whole rewritten script (957) | slice, lookup (copy) |
| `agent-diff` | 2702 | a short thought, one `apply_patch` unified diff (`+`/`-`/space-prefixed lines, 402) | lookup (copy, prefixed) |
| `agent-final` | 3260 | `</think>`, a short prose summary, `<|im_end|>` (91) | slice, lookup (control) |
| `agent-fresh` | 1164 | a new module from a spec, ten tools in the list, nothing in context to copy (1023, cut at `--decode`) | lookup (greenfield control) |
| `agent-edit-nothink` | 2761 | `enable_thinking: false`: the `str_replace` call at once (99) | a short-decode (256-token) lookup check; not in `tools/gate` while #61 is opt-in |

### Control-token slice (#58)

Greedy, `--decode 1024`, passes 2–4 of `multibench --repeat 4`, weight holder, tokens
identical to plain (`--cmp`).  `spec_steps` are exact, tok/s spread was ≤ 0.1.
`on` / `off` compares the control-token slice against a build without it
(both drafters; the override that selected it is removed).

| prompt | DFlash2 steps on/off | DFlash2 tok/s gain | MTP steps on/off | MTP tok/s gain |
|---|---:|---:|---:|---:|
| `agent-plan` (38 tok) | 13 / 14 | +3.7% | 13 / 16 | +18.9% |
| `agent-short` (48) | 16 / 19 | +13.3% | 17 / 19 | +12.7% |
| `agent-edit` (696) | 203 / 204 | +0.3% | 260 / 262 | +0.6% |
| `agent-write` (957) | 208 / 211 | +0.8% | 350 / 352 | +0.6% |
| `agent-final` (91) | 31 / 32 | +1.9% | 38 / 38 | −0.2% |
| agent-set geomean | | **+3.9%** | | **+6.3%** |
| control `write.ids` | 510 / 509 | −0.5% | 516 / 514 | −0.5% |
| control `code.ids` | 367 / 367 | −0.1% | 443 / 443 | 0.0% |

The geomean is carried by the short turns, where a control token is a large
share of the output; on the 400–1000-token turns the slice is worth under 1%.

### Prompt lookup (#61)

DFlash2, `--decode 1024`, passes 2–3, min match 6 and draft length 15, the model always drafting,
alternated with lookup off, 2 rounds, weight holder, tokens identical to plain.
The control rows were measured with a since-removed option that skipped the model's draft on a strong, proven
match (they hardly ever propose a lookup draft, so it makes no difference there); for the copy prompts it gave
+17.0% / +7.3% / +0.9% / −4.2% (geomean +5.0%), within noise of always drafting.

| prompt | steps off / on | tok/s off | tok/s on | gain |
|---|---:|---:|---:|---:|
| `agent-edit-rs` (copy, Rust) | 176 / 139 | 64.95 | 75.35 | +16.0% |
| `agent-edit` (copy, Python) | 203 / 180 | 60.14 | 64.22 | +6.8% |
| `agent-write` (rewrite) | 208 / 203 | 74.53 | 75.08 | +0.7% |
| `agent-diff` (`apply_patch`) | 103 / 108 | 64.12 | 61.32 | −4.4% |
| copy-prompt geomean | | | | **+4.5%** |
| `agent-fresh` (control) | 235 / 235 | 73.47 | 73.42 | −0.1% |
| `agent-final` (control) | 31 / 30 | 52.61 | 53.48 | +1.7% |
| `write.ids` (control) | 510 / 512 | 43.09 | 42.88 | −0.5% |
| `code.ids` (control) | 367 / 367 | 55.25 | 55.26 | 0.0% |

Streams (3 passes, tok/s lookup off → on): 2 agent streams (`edit`, `edit-rs`) DFlash2 82.06 → 85.35, MTP 75.89 → 80.35;
4 agent streams DFlash2 98.55 → 98.72, MTP 80.50 → 84.42; gate 2x DFlash2 77.34 → 77.48, MTP 69.40 → 70.67;
gate 4x DFlash2 83.06 → 82.14, MTP 77.84 → 77.69.

Every prompt was validated by one plain greedy run: the thought (if any)
closes with `</think>`, a `<tool_call>` closes, a turn ends with `<|im_end|>`
(and the scheduler's stop on `<|endoftext|>`). `agent-fresh` is the exception:
a whole module is longer than 1024 tokens. A model may think for a while or
not at all (`agent-edit` thinks, `agent-plan`'s thought is one line), and
`reasoning_effort` is part of each request, so regenerate the plain outputs
when the template, the model or the prompts change. Do not judge acceptance on
raw text (DEVELOPING): these are the prompts.

## Mixed-load latency (#105)

`multibench --mixed` measures what a decoding agent feels while someone pastes a
large uncached prompt. Three agents decode agent-style turns
(`bench/prompts/agent-edit-rs.ids`, `agent-write.ids`, `agent-fresh.ids`, 896
tokens each); once every agent has emitted 16 tokens a fourth request arrives
with a 64k-token prompt, cycled at token level from `refdata/prompts/essay.txt`,
and decodes 32 tokens. Everything goes through the scheduler exactly as `tenyak-serve` drives
it: 4 slots, row budget 16384, prefill chunk 1024, the drafter `--drafter auto`
would pick for the checkpoint (DFlash2 on Qwen4, DSpark on Inkling), and no
prefix cache, so the long prompt is uncached. The workload is declared once in
`bench/models.toml [mixed]`; the gate runs exactly that.

Passes, on one engine: load, then one steady-state barrier; the **agents-only**
pass (the identity reference and the "alone" latency); a **warm mini-mix**
(untimed, tokens unchecked: the same agents plus a one-period long prompt, the
source's token length + 16 and at most `--long-len`, so the n-gram rows and the
4-sequence decode and speculative graphs the timed pass needs are already warm);
then `--repeat` **timed mixed passes**, each bracketed by `BenchState::read` /
`check_steady`, whose samples are pooled.

```bash
tools/gpu --exclusive ./target/release/multibench M --mixed \
  --prompts bench/prompts/agent-edit-rs.ids,bench/prompts/agent-write.ids,bench/prompts/agent-fresh.ids \
  --long refdata/prompts/essay.txt --long-len 65536 --long-after 16 --long-decode 32 \
  --decode 896 --budget 16384 --prefill-chunk 1024 --repeat 2
tools/gpu --exclusive ./target/release/multibench M --trace bench/prompts/agent/trace-4agent.tsv   # 4 agents, wall-clock arrivals
```

`--json PATH` (#93) records the run's provenance and the same numbers as
`metrics.mixed` (overlap / alone / whole ITL percentiles, the agents' TTFT, the
long prompt's TTFT, the maximum queue time, the minimum `MemAvailable` and the
verdict); `--trace` writes `metrics.trace` (the pooled TTFT / ITL / queue
percentiles) instead.  The schema lives in `tenyak_engine::provenance`; stdout is
unchanged and the gate reads the text.

### What the numbers mean

- **Emission events.** A step that commits k tokens for a stream is one event at
  the instant `step()` returned — the stall a streaming client sees. Inter-token
  latency is the gap between a stream's consecutive events, so a k-token
  speculative event is one sample. TTFT is first event minus submit; queue time
  is admission minus submit.
- **Overlap window.** An agent interval `[t_prev, t_curr]` belongs to the overlap
  iff `t_curr > t_submit(long)` and `t_prev < t_long_first` (interval
  intersection, so the interval that carries the last prefill chunk is in).
- **Percentiles** are nearest rank, `sorted[ceil(q·n) − 1]`, always printed with
  `n`.
- **The distribution is bimodal, about 50/50.** While both kinds of sequence are
  live the scheduler runs `TENYAK_DECODE_STEPS` (default 2) decode-only steps and
  then one prefill-only step that carries no decoder, so every agent's intervals
  alternate between a fast decode step and a prefill stall. `p50` sits on that
  cliff: it is printed but **not gated**.
- **Gated per preset:** `{pre}mixed_itl_p99_ms` (overlap p99, the deepest-context
  chunks), `{pre}mixed_itl_mean_ms` (overlap mean, which moves with either mode)
  and `{pre}mixed_ttft_long_ms` (the time the person who pasted waits). Every
  other number goes to `report.json["mixed"]` and the report's `## mixed load`
  table.

### Tolerance method

The tolerances in `bench/models.toml` (`mixed_tol_pct`) come from a gate-identical
A/A series: 4 fresh processes per preset with `--repeat 3`, in one exclusive
lease, no `TENYAK_*` beyond the drafter's own. For each candidate metric and
each `m ∈ {1, 2, 3}` (the first `m` timed passes pooled) the across-process
spread is `(max − min) / median`; `S(m)` is the largest over the presets and the
gated metrics. The rule is the smallest `m` with `S(m) ≤ 5%`, and the tolerance
is `max(3.0, round_up_0.5(2 × spread at that m))`.

Measured: `S(1) = 5.81%` (Qwen4 BF16's overlap p99), `S(2) = 2.65%`,
`S(3) = 2.13%` — so `passes = 2`. At `m = 2` the overlap mean's worst preset
spread is 0.67% against p95's 1.63%, so the **mean** is the second gated key.
Overlap p50 is not gated: its spread stays at 8.04% at `m = 2` and 7.65% at
`m = 3`, because it sits on the 50/50 cliff.

A tolerance also has to survive a change of *lease*, not just of process: the
out-of-sample null check (3 fresh runs per preset in its own lease, against the
recorded baseline) plus both baseline recordings and the verify run give 9–10
observations per metric over five leases. The same rule applied to that wider
distribution leaves every tolerance at the 3.0% floor except Qwen4 BF16's
overlap p99, whose spread is 5.05% (515.2–541.4 ms) and whose tolerance is
therefore 10.5%. More passes would not help: the drift is between leases, and
within one lease the same metric already pools to 2.13% at `m = 3`.

The A/A series the tolerances come from (the 3-pass pool, median of the 4 runs; ms unless noted):

| preset | overlap p50 | p95 | p99 | mean | alone p50 | alone p99 | long TTFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 BF16 | 125.5 | 502.9 | 526.3 | 284.1 | 124.3 | 157.6 | 36 477 |
| Qwen4 FP8 | 86.0 | 381.1 | 389.5 | 210.6 | 85.0 | 122.0 | 27 242 |
| Inkling | 125.4 | 577.9 | 601.5 | 297.2 | 75.4 | 126.8 | 35 944 |

The overlap distribution is bimodal, as expected: about half the intervals are
decode steps (~85–125 ms) and half carry a 1024-row prefill chunk (~400–600 ms).
Inkling's agent turns are short (512 / 48 / 43 tokens), so all three finish
before the long prompt's first token; the row reports a `note:` for that and the
overlap window still covers every interval they emit during the prefill.

### Reading the report's `## mixed load` table

- **overlap** is the agents' inter-token latency while the long prompt is
  prefilled; **alone** is the same agents with no long prompt. The gap between
  the two columns is the prefill stall, and the gated keys are overlap p99 and
  overlap mean.
- **n** is the number of overlap intervals pooled over the `--repeat` timed
  passes (3 agents x intervals), so a preset whose turns are short has a small
  `n`.
- **long TTFT** is what the person who pasted waits, the median over the timed
  passes; **agent TTFT** is the agents' shared prefill, p50 / p95 / p99.
- **max queue** is ~0 ms here (4 slots, dense KV, no contention) and rises only
  when a request waits for a slot; **min MemAvailable** is the 100 ms host
  minimum over the timed passes.
- On Inkling the three turns end at EOS after 512 / 48 / 43 tokens, so they all
  stop before the long prompt's first token (the run prints a `note:` per
  agent): agent 0 covers most of the 64k prefill, the other two only its first
  chunks.

### Hard checks

`--mixed` exits 1, with the verdict as the last printed line, when the agents'
tokens differ from the agents-only run (including length), when pass k differs
from pass 1 (`--repeat` ≥ 2), when an agent contributes no interval to the
overlap window or the long prompt never produced a token (`raise --decode`),
when an agent hits `--decode` before the long prompt's first token (a hard exit
1: `raise --decode`), or when a pooled KV cache preempted or refused a request
(identity is not defined then; give more `--kv-cache-gb`). Only a turn that
ends at the model's EOS before that first token is a `note:`, not a failure: no
`--decode` can lengthen it (Inkling's agent turns end at about 512 tokens, well
inside a 64k prefill), and its intervals up to its last one still intersect the
overlap window. A
steady-state failure exits 2, as in every other bench. `--trace` replays a
scripted sequence of agent turns with **wall-clock** arrivals, so its
pass-to-pass comparison is a note, never a failure: identity is mixed mode's
job. `TENYAK_DECODE_STEPS=0` would mix prefill and decode rows in one call and
can legitimately break agent-vs-alone identity; the gate never sets it.
