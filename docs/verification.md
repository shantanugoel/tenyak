# Verification contract

Canonical change-class -> evidence matrix, commands, approvals and rerun rules. One home per fact: other docs
link here. The merge gate is **tiered**: PR plans run build/unit/docs plus affected tests, correctness/exactness
and targeted perf; the **full gate** (`tools/gate full`) runs only on maintainer request or at release (no nightly
full gate). Maintainers may request the full gate for high-risk or shared-runtime/kernel changes.

## Budgets and planner

- Normal PR: target **10–15 minutes** (~900 s). Shared-kernel/shared-runtime PR: target up to **~30 minutes**
  (~1800 s), otherwise explicitly escalated to the full gate. Full/release may be longer and must report
  stage/step timings (`report.json` `stage_wall`, `check_times`, `tools/gate-costs`).
- Plan first: `tools/gate plan --base main --diff` prints selected check IDs, reasons, resources, estimate and
  whether approval/escalation is required. `tools/gate pr --base main --diff` runs the PR plan (refuses
  over-budget plans unless `--escalate` or a maintainer-approved narrower/full request). `tools/gate full` is the
  complete current gate; bare stage invocations (`tools/gate unit fast cpu`) remain available for focused work.
- Registry: [`bench/checks.toml`](../bench/checks.toml) (paths, tiers, controls, command notes); measured cost
  snapshot: `bench/check-costs.json`; complete row inventory: `bench/check-inventory.json`.
- Unknown ownership defaults to broad checks; shared kernel/runtime paths select all affected models plus the
  relevant sanitizer checks and may explicitly escalate over budget.

## Cost baseline and comparison

Reference full gate on `9db2373a` (verified full PASS, default environment, clean tree): **106.3 min**, 353 steps, 305 check rows; stage/step
costs and per-check totals are in `bench/check-costs.json` (regenerate only from a complete report with
`tools/gate-costs REPORT --write bench/check-costs.json`). `tools/gate plan` consumes those measured per-entry
costs for feasibility and refuses automatic over-budget PR execution; `tools/gate` reports stage, step and
per-registry-ID `check_times` timings in `report.json`. Compare before/after runs with
`tools/gate-costs NEW_REPORT --compare OLD_REPORT`. Full gate/sweep refreshes run only on maintainer request or
release; representative PR plan slices are checked against the budgets above (normal 900 s, shared-kernel
1800 s, full 7200 s) and never drop required evidence silently.

## Change-class matrix

| change class | required evidence | who verifies | notes |
|---|---|---|---|
| docs-only | `python3 tools/docrefs`; `python3 tools/readme-numbers --check` (also runs generated benchmark views) | author / reviewer | seconds, no GPU or cargo build |
| tests/tooling | `tools/gate pr --base main --diff` (build/unit/docs + affected harness tests) | author / reviewer | no GPU unless a runtime path changes |
| CPU/non-numerics bug | focused regression test + `tools/gate pr`; state if no GPU path changed | author / reviewer | exact command in PR |
| serving/runtime feature/fix | `tools/gate pr` (serve API correctness + targeted mixed-load perf) | author/reviewer; maintainer if perf claim | state tested revision |
| model-specific feature/fix | `tools/gate pr` (matching tiny/real correctness, exactness, targeted perf) | author / reviewer | list affected model/check IDs from plan |
| exactness-preserving kernel optimization | bit-exact proof (`rowinv`/`detcheck`/saved reference) + `tools/ab` A/B evidence + `tools/gate pr` | maintainer reviews evidence | no baseline edit by author |
| numerics-changing change | `NUMERICS_EPOCH` bump + `tools/gate ... --allow-drift` proof + `tools/gate pr`; maintainer-approved evidence | maintainer | see [`docs/archive/developing/verification-reference.md`](archive/developing/verification-reference.md#changes-allowed-to-round-differently) |
| baseline/reference/floor change | maintainer approval; command, revision, before/after result and reason; `tools/gate` full/relevant evidence | independent maintainer (author cannot self-approve) | protected files list in `bench/checks.toml` |

## Exact command entry points

```bash
# fast docs-only path (seconds)
python3 tools/docrefs
python3 tools/readme-numbers --check

# plan / PR / focused / full
tools/gate plan --base main --diff
tools/gate pr --base main --diff
tools/gate pr --base main --diff --escalate   # maintainer-approved over-budget plan
tools/gate unit fast cpu                      # focused CPU + tiny suite
tools/gate correct exact                      # selected stages
tools/gate full                               # complete gate (maintainer request or release)
tools/gate-costs tmp/gate/runs/<time>/report.json   # per-step/per-check timings

# benchmark/evidence workspaces
python3 tools/bench_workloads.py --check
python3 tools/bench_workloads.py --sweep-plan regression
python3 tools/bench_workloads.py --sweep-plan published
```

Evidence rules: include command, revision/SHA, result, and what was not run. Tolerances come from measured A/A
spreads or oracle floors, never fitted to pass. A change touching protected files requires evidence in the PR
and independent maintainer approval; maintainers may request the full gate for high-risk changes.

## External contributors without hardware (`needs-gpu`)

A contributor without a GPU supplies:
1. no-GPU checks they can run (docs/tooling/unit; for CPU-only changes the focused test);
2. the exact commands for hardware validation from this file or `docs/bench/sweeps.md`, and the change class row.

A maintainer applies the `needs-gpu` label, runs the targeted GPU checks on the exact reviewed head SHA (clean
tree, default environment), and posts the commands, revision and results in the PR. Contributors never claim
results they did not run. Unrun rows are stated explicitly in the PR.

## Rerun and review rules

- A review edit invalidates only the affected checks; replan (`tools/gate plan --base main --diff`) and rerun
  the affected evidence on the new reviewed head SHA, stating what was rerun and why other rows are unaffected.
  Full execution happens only on maintainer request, at release, or when the plan explicitly escalates.
- A performance/numerics claim carries its provenance: `--json` output and/or `tools/ab` `result.json`/`summary`
  plus the revision; a clean negative result is recorded in `docs/research/README.md`.
- A confirmed improvement updates `bench/baseline.json` in the same PR or a follow-up with maintainer approval;
  never adjust tolerances/floors to make a change pass.

## Walkthroughs (literal checklists)

**Docs-only correction**
- Class: `docs-only`. Run `tools/gate plan --base main --diff` -> docs checks only, no GPU.
- Commands: `python3 tools/docrefs`, `python3 tools/readme-numbers --check`. Add links/update generator with
  `tools/bench_workloads.py --write` / `tools/readme-numbers --write` when a generated view changes.
- Reviewer checks: diff touches docs/headline sources only; generated checks pass; no protected data changed.

**Bug fix without hardware**
- Class: `CPU/non-numerics bug` or `model-specific feature/fix` depending on path.
- Author runs no-GPU checks (`tools/gate unit` / focused test) and writes the exact hardware commands from the
  matrix row. Maintainer adds `needs-gpu`, runs those commands on the reviewed SHA, posts revision + results.
- Reviewer checks: regression test present; unrun GPU rows listed; no claims beyond observed output.

**CUDA optimization changing performance (and possibly numerics)**
- Exactness-preserving: `rowinv`/`detcheck` proof + `tools/ab` A/B with `--json` provenance + `tools/gate pr`;
  no baseline edit unless maintainer approves a confirmed improvement.
- Numerics-changing: bump `NUMERICS_EPOCH`, provide `--allow-drift` forwardcheck/mmcheck evidence and BF16/FP8
  NLL/KLD comparisons; maintainer approves baseline/reference change after reviewing before/after.
- Reviewer checks: same tokenized inputs, revision/SHA, A/A noise and ABBA verdict; protected files have
  independent maintainer approval.
