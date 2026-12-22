# Benchmark sweeps

Two modes, never mixed in one table: **regression** uses the gate's binary benches
(`ctxbench`, `multibench`, `prefixbench`); **published** uses `tenyak-serve` with the
published preset flags. Workload definitions, dimensions and coverage live in
[`bench/workloads.toml`](../../bench/workloads.toml); results and provenance in
[`bench/results.json`](../../bench/results.json).

## Routine and on-demand regression

The routine gate plans only the small fixed regression subset (`short`, `8k`,
`64k`, `1x`, `4x`, `mixed`, `boot`): `tools/gate plan --base main --diff` selects
it, and `tools/gate full` runs the complete gate on maintainer request or release.
Long-context and extended sweeps are on demand, never part of every PR:

```bash
# deterministic real-text token ids (no runtime downloads)
python3 tools/bench_workloads.py --emit-long 65536 tmp/long64k.ids

# long context via ctxbench (pass --prompt; --spec-k 0 is plain decode)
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

Use `tools/bench_workloads.py --sweep-plan regression` to list the suite entry
points. Capture provenance with `--json PATH` on the binary benches and compare
candidate builds with `tools/ab` (ABBA, fresh processes, one exclusive lease).
Gate tolerances and ABBA confirmation rules are in [`README.md`](README.md#method).

## Published server sweep (release or on demand)

Published throughput, TTFT and mixed-load claims use `tenyak-serve` with the
tested recipe flags from [`docs/recipes/`](../recipes/README.md), in one quiet
exclusive lease. Run **three clean runs** per cell (fresh server process, quiet
window, no other GPU or heavy host work), keep each result's revision, hardware,
flags, tokenizer, source hash and actual input/output token counts, and record
the **median** plus spread/A/A noise in `bench/results.json` with provenance
fields `runs`, `samples`, `summary.median`, `summary.spread`, `hardware`,
`source_hash`, `tokenizer` and `flags`. Other machines are allowed but marked
informational and never set baselines or official floors.

```bash
# short/agent/structured prompts: send the committed prompt messages
tools/gpu --exclusive ./target/release/tenyak-serve --model models/qwen4-35b-a3b-fp8 \
  --slots 4 --max-len 524288 --drafter auto --prefix-store-dir ~/.cache/tenyak/prefix-store
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  --data-binary @bench/prompts/agent-edit-rs.json > tmp/published-run1.json
# repeat twice more; read response timings.prompt_ms / predicted_ms / ttft_ms

# long contexts: materialize deterministic ids, detokenize for the server, then
# use tools/maxctx for capacity and the published long-context sweep (3 runs)
python3 tools/bench_workloads.py --emit-long 65536 tmp/long64k.ids
refdata/venv-oracle/bin/python tools/refbench/detok.py --ids tmp/long64k.ids \
  --out tmp/long64k.txt --tokenizer models/qwen4-35b-a3b/tokenizer-compat
tools/gpu --exclusive python3 tools/maxctx run --model models/qwen4-35b-a3b \
  --kv-cache-dtype bf16 --max-len 327680 --ledger
```

After the sweep, write the compact records to [`bench/results.json`](../../bench/results.json)
and regenerate the current tables and coverage:

```bash
python3 tools/bench_workloads.py --write
python3 tools/readme-numbers --write
python3 tools/bench_workloads.py --check
python3 tools/readme-numbers --check
```

Cells without a conforming measured record remain `not measured` or
`historical` with an explicit reason in [`coverage.md`](coverage.md).
