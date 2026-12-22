# Agent instructions

Read first: this file -> [`CONTRIBUTING.md`](CONTRIBUTING.md) -> [`docs/verification.md`](docs/verification.md) ->
[`docs/DEVELOPING.md`](docs/DEVELOPING.md) for build/GPU traps. One home per fact: process and evidence rules
live in `docs/verification.md`; do not restate them in code comments or other docs.

## Ask first

Ask the human before: pushing `main`; merging or closing a PR; rewriting history; editing
`bench/baseline.json`, `bench/ref/**`, `bench/models.toml`, `bench/headlines.toml`,
`bench/check-costs.json`, `bench/check-inventory.json`, goldens, floors or tolerances; expanding scope;
adding dependencies; changing accepted design; starting a long or expensive GPU run (>~10 min, full gate,
long-context or published sweeps). Branch, commit and open a PR for review without asking.

## Change class -> evidence quick table

| change | required evidence (commands in `docs/verification.md`) |
|---|---|
| docs-only | `python3 tools/docrefs` and `python3 tools/readme-numbers --check`; seconds, no GPU/build |
| tests/tooling | `tools/gate pr --base main --diff` (build/unit/docs + affected harness checks) |
| CPU/non-numerics bug | focused test command from the PR + `tools/gate pr`; no GPU unless runtime path |
| serving/runtime fix | `tools/gate pr` (serve checks + targeted mixed-load perf) |
| model-specific fix | `tools/gate pr` (matching tiny/real correctness, exactness, targeted perf) |
| exactness-preserving kernel optimization | exactness proof + `tools/ab` evidence + `tools/gate pr`; no baseline edit |
| numerics-changing change | `NUMERICS_EPOCH` bump + `tools/gate ... --allow-drift` proof + maintainer approval |
| baseline/reference/floor change | maintainer approval + command, revision, before/after evidence; never self-approve |

`tools/gate full` (complete gate, request/release only) is not the default for small changes. PR plans target
10–15 minutes; shared-kernel/runtime plans up to 30 minutes or explicitly escalate to the full gate.

## Boundaries and handoffs

- Stay on the assigned branch; never edit another agent's tree or unrelated files. Keep changes focused.
- All GPU work runs through `tools/gpu`; measurements run under `tools/gpu --exclusive` (quiet window), never
  beside another build, test or GPU process. See `docs/DEVELOPING.md` for the lease rules and traps.
- Do not change `bench/baseline.json` or `bench/ref/**` to make a check pass. A confirmed improvement records
  evidence and asks maintainers to approve the baseline update in the same PR or a follow-up.
- State what you ran, revision, result, and what you did **not** run; an unrun check is explicit, never implied.
- External contributor without hardware: supply no-GPU checks and exact GPU commands; maintainers run them on
  the reviewed head SHA with the `needs-gpu` label. Never claim a result you did not run.
- A review edit invalidates only affected checks; say what was rerun after the last edit. If blocked, stop and
  report the blocker; do not silently narrow scope.

Links: [`docs/verification.md`](docs/verification.md) (evidence matrix, commands, approvals) ·
[`CONTRIBUTING.md`](CONTRIBUTING.md) (PR/review/merge path) · [`docs/optimization.md`](docs/optimization.md) ·
[`docs/references.md`](docs/references.md) · [`docs/bench/README.md`](docs/bench/README.md).
