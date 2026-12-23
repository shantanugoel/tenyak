# Benchmarks

| page | contents |
|---|---|
| [`current.md`](current.md) | generated current measured tables per model (regression + published, provenance/revision) |
| [`coverage.md`](coverage.md) | generated model × mode × workload × length × stream coverage, explicit gaps/historical/unsupported |
| [`audit.md`](audit.md) | every result mapped to workload, mode, status, revision and legacy source |
| [`sweeps.md`](sweeps.md) | executable regression and published sweep procedures |
| per-model | [`qwen4-35b-a3b.md`](qwen4-35b-a3b.md), [`inkling-2-mini.md`](inkling-2-mini.md), [`nemochonk-nano-95b-a7b.md`](nemochonk-nano-95b-a7b.md) |
| [`../archive/bench/`](../archive/bench/README.md) | historical measurements, dated profiles and earlier methods (preserved, not current) |

Sources of truth: [`bench/workloads.toml`](../../bench/workloads.toml) (workloads/coverage/suites),
[`bench/results.json`](../../bench/results.json) (measured values + provenance), [`bench/models.toml`](../../bench/models.toml)
(checkpoints/presets/floors). Generate/check current views with `tools/bench_workloads.py --write|--check`;
the README headline with `tools/readme-numbers --write|--check`. Do not hand-edit generated regions.

## Method

- **Hardware:** canonical NVIDIA DGX Spark (GB10, sm_121), 48 SMs, 121.6 GiB unified memory, CUDA 13; official
  numbers are measured there and record revision/kernel/hardware/flags; other machines are informational.
- **Modes, never mixed silently:** `regression` uses binary benches (`ctxbench`, `multibench`, `prefixbench`)
  on the small fixed gate suite; `published` uses `tenyak-serve` with published preset flags for user-facing
  headline/TTFT/mixed-load claims. Tables label the mode; historical/synthetic and unmeasured cells are explicit.
- **Warm unless marked cold:** pass 2 of `--repeat 2` behind the steady-state barrier (or `--warm-first`), under
  `tools/gpu --exclusive`. Cold means `tools/coldcache` inside the same lease. Record provenance with `--json`.
- **Real text and deterministic seeds:** repo-controlled prompts `bench/prompts/*` (short chat, prose, code,
  structured output, multi-turn agent, gate prompt sets); long contexts are built deterministically from
  committed token-id seeds (`bench/prompts/ctx8k-{a,b,c,d}.ids`) with no runtime downloads. Record actual
  tokenized input/output lengths, source hash, tokenizer, settings and revision.
- **Repeats:** published performance numbers are median of at least three clean quiet-window runs with
  spread/A/A noise; max-context capacity (`max_context`) is one clean quiet-window `tools/maxctx` run per
  preset/KV; regression gate metrics use the gate's ABBA/confirmation rules and measured A/A tolerances (never fitted).
- **Floors and tolerances:** `tools/prof/floor.py` gives bytes/token floors; tolerances are prefill 2.5%, decode
  2%, multibench 3%, cold 12%, warm 15%, mixed per preset from `bench/models.toml mixed_tol_pct`.
- **Drafters/KV:** headline names the recommended drafter; detailed tables compare plain and recommended on
  identical inputs with the same KV configuration; KV variants are checked against per-KV capacity.

## Verified maximum context

The recommended maxima are 4-slot configurations (`--slots 4`, daily preset flags) verified with
`tools/maxctx` under `tools/gpu --exclusive`, keeping at least **8 GiB** `MemAvailable` at the minimum.
The memory plan's calibrated startup allowance (`3.5625 GiB`, `STARTUP_UNMODELED`) and the 8 GiB optional
floor are documented in [`../DESIGN.md`](../DESIGN.md#3-memory-plan); current maxima/floors are data in
[`bench/models.toml`](../../bench/models.toml) and shown in [`current.md`](current.md). Commands:
`tools/gpu --exclusive python3 tools/maxctx run --model M --kv-cache-dtype T --max-len L --ledger`.
Dated verification runs and calibration tables are preserved in the
[archive](../archive/bench/README-history.md#verified-maximum-context) and model archives.

## Mixed-load latency (#105)

`multibench --mixed` measures decoding agents while a 64k uncached prompt is prefilled beside them: three
agents decode 896 tokens each; once all emit 16 tokens a 4th request of 65,536 tokens (`refdata/prompts/essay.txt`)
decodes 32 tokens; 4 slots, row budget 16,384, prefill chunk 1,024, recommended drafter, no prefix cache.
Gated metrics: overlap ITL p99, overlap ITL mean, long-prompt TTFT; the workload is declared in `bench/models.toml [mixed]`.
Detailed emission-window, tolerance and hard-check method is archived in
[`../archive/bench/README-history.md#mixed-load-latency-105`](../archive/bench/README-history.md#mixed-load-latency-105);
reproduce with the command in [`sweeps.md`](sweeps.md).

## Release report and refresh

`tools/release report --version X.Y.Z --gate-run DIR [--maxctx DIR ...] [--prev vA.B.C] [--out DIR] [--write]`
renders per-preset release tables from one full gate run and matching `tools/maxctx` runs; exit 2 refuses
unusable input (dirty/incomplete/partial plan/wrong tree), exit 1 names unmet criteria. `--write` replaces only
the `release-table` markers in `docs/releases/vX.Y.Z.md`.

Refresh procedure: record results with provenance in `bench/results.json` (regression via gate/`tools/ab`,
published via the 3-run server sweep in [`sweeps.md`](sweeps.md)), then run `tools/bench_workloads.py --write`,
`tools/readme-numbers --write`, and both `--check` commands. Gapless/historical rules: never invent a number;
mark `not measured`, `historical` (with reason) or `unsupported`. Long-context/published sweeps are on demand
and release-time, never part of every PR.
