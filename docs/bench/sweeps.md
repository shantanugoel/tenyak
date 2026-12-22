# Benchmark sweeps

Two modes, never mixed in one table: **regression** uses the gate's binary benches
(`ctxbench`, `multibench`, `prefixbench`); **published** uses `tenyak-serve` with the
published preset flags. Workload definitions, dimensions and coverage live in
[`bench/workloads.toml`](../../bench/workloads.toml); results and provenance in
[`bench/results.json`](../../bench/results.json). `tools/gate plan` reads the
regression suite dimensions from `workloads.toml` for PR perf selection.

## Routine and on-demand regression

The routine gate plans only the small fixed regression subset (`short`, `8k`,
`64k`, `1x`, `4x`, `mixed`, `boot`): `tools/gate plan --base main --diff` selects
it; `tools/gate full` runs the complete gate on maintainer request or release.
Long-context and extended sweeps are on demand, never part of every PR:

```bash
# deterministic real-text token ids (no runtime downloads), then pass them explicitly
python3 tools/bench_workloads.py --emit-long 65536 tmp/long64k.ids
tools/gpu --exclusive ./target/release/ctxbench models/qwen4-35b-a3b \
  --prompt tmp/long64k.ids --slots 1 --len 65536 --chunk 16384 --decode 256 \
  --repeat 2 --spec-k 0 --wait-resident

# concurrent streams on the gate prompt set from bench/models.toml
tools/gpu --exclusive ./target/release/multibench models/qwen4-35b-a3b \
  --prompts bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids \
  --decode 256 --repeat 2 --spec-k 0

# mixed load (the workload declared in bench/models.toml [mixed])
tools/gpu --exclusive ./target/release/multibench models/qwen4-35b-a3b --mixed \
  --prompts bench/prompts/agent-edit-rs.ids,bench/prompts/agent-write.ids,bench/prompts/agent-fresh.ids \
  --long refdata/prompts/essay.txt --long-len 65536 --long-after 16 --long-decode 32 \
  --decode 896 --budget 16384 --prefill-chunk 1024 --repeat 2
```

`tools/bench_workloads.py --sweep-plan regression` lists the suite entry points.
Capture provenance with `--json PATH` and compare candidate builds with `tools/ab`
(ABBA, fresh processes, one exclusive lease). Gate tolerances and ABBA rules are in
[`README.md`](README.md#method).

## Published server sweep (release or on demand)

Published throughput, TTFT and mixed-load claims use `tenyak-serve` with the
tested recipe flags from [`docs/recipes/`](../recipes/README.md), in one quiet
exclusive lease. Run **three clean runs** per cell (fresh server process, quiet
window, no other GPU or heavy host work). Record the revision, hardware, flags,
tokenizer, source hash, actual input/output token counts, every sample, the
**median**, and the sample range as `summary.spread` in `bench/results.json`
(`runs`, `provenance.samples`, `provenance.summary.median`,
`provenance.summary.spread`, `provenance.quiet_window: true`, `provenance.hardware`,
`provenance.source_hash`, `provenance.tokenizer`, `provenance.flags`). Other
machines are allowed but marked informational and never set baselines or floors.

```bash
# 1. Start the tested preset (same flags as docs/recipes; three runs total).
tools/gpu --exclusive ./target/release/tenyak-serve --model models/qwen4-35b-a3b-fp8 \
  --slots 4 --max-len 524288 --drafter auto --prefix-store-dir ~/.cache/tenyak/prefix-store

# 2. Short/prose/code/structured/agent prompts: send committed prompt messages.
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  --data-binary @bench/prompts/agent-edit-rs.json > tmp/published-run1.json
# read response timings.ttft_ms / predicted_ms and usage token counts; repeat twice

# 3. Long context: build deterministic ids, detokenize, then send that exact text.
python3 tools/bench_workloads.py --emit-long 65536 tmp/long64k.ids
refdata/venv-oracle/bin/python tools/refbench/detok.py --ids tmp/long64k.ids \
  --out tmp/long64k.txt --tokenizer models/qwen4-35b-a3b/tokenizer-compat
python3 - <<'PY'
import json
text = open("tmp/long64k.txt").read()
json.dump({"messages": [{"role": "user", "content": text}], "max_tokens": 32},
          open("tmp/long64k-req.json", "w"))
PY
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  --data-binary @tmp/long64k-req.json > tmp/published-long-run1.json
# repeat twice more; the request's prompt tokens are the actual tokenized input

# 4. Capacity is separate: tools/maxctx generates its own long real-text workload.
tools/gpu --exclusive python3 tools/maxctx run --model models/qwen4-35b-a3b \
  --kv-cache-dtype bf16 --max-len 327680 --ledger
```

Published mixed-load procedure: while the server is up, start the three agent
streams (`bench/prompts/agent-edit-rs.json`, `agent-write.json`, `agent-fresh.json`,
`stream: true`, `max_tokens: 896`) and 16 decoded tokens later send the long prompt
request above with `max_tokens: 32`; record each stream event timestamp and compute
overlap ITL p99/mean and long TTFT as in `docs/bench/README.md` mixed-load method,
three clean times. The server's `timings` and `/metrics` record queue/TTFT; do not
mix these published rows with `multibench --mixed` regression rows.

After the sweep, update [`bench/results.json`](../../bench/results.json) and regenerate:

```bash
python3 tools/bench_workloads.py --write
python3 tools/readme-numbers --write
python3 tools/bench_workloads.py --check
python3 tools/readme-numbers --check
```

Cells without a conforming measured record remain `not measured` or `historical`
with an explicit reason in [`coverage.md`](coverage.md).
