# Contributing

Tenyak targets NVIDIA DGX Spark (GB10, CUDA 13). Contributions are welcome from hardware owners and from
contributors without a GPU. Read [`AGENTS.md`](AGENTS.md) for agent rules and
[`docs/verification.md`](docs/verification.md) for the canonical evidence matrix and commands.

## 1. Issue or design first

Open a GitHub issue describing the problem, the change class, and the evidence you expect before writing a large
change. For accepted design changes or new dependencies, ask a maintainer first. Small docs, test and bug fixes
can go straight to a focused PR.

## 2. Fork and focused PR

- Fork `shantanugoel/tenyak`, branch from the current default branch (`main`), keep one logical change per PR.
- Follow [`docs/DEVELOPING.md`](docs/DEVELOPING.md) for build, GPU lease/quiet-window rules and traps.
- Do not commit weights, `refdata/`, `tmp/`, **or** change baselines/references/goldens/floors/tolerances unless
  a maintainer asked for that change and approved it explicitly.
- Open the PR with the template: state change class, tested revision/SHA, commands + results, what you did not
  run, docs impact, and any protected-file change.

## 3. Validation without a GPU

No-GPU contributors run the docs/tooling and unit checks that do not need a lease, and provide exact commands
for the hardware evidence. Maintainers add the `needs-gpu` label, run the targeted GPU checks on the exact
reviewed head SHA, and post the commands/results in the PR. See the "External contributors" section of
[`docs/verification.md`](docs/verification.md). Never claim a result you did not run; an unrun check is stated
explicitly.

## 4. Review, revisions and decline

Reviewers apply the same matrix (`docs/verification.md`) to equivalent changes, including docs-only,
no-hardware bug fixes, and CUDA optimizations. Fix findings in new commits; do not rewrite a reviewed branch
unless asked. After a review edit, rerun only the affected checks and say what was rerun and at which revision.
A PR may be declined for scope, design, missing evidence or maintainability; the reason is recorded in the PR
and, when useful, the issue.

## 5. Approval and merge

- **Approvals:** changes to `bench/baseline.json`, `bench/ref/**`, `bench/models.toml`, `bench/headlines.toml`,
  `bench/check-costs.json`, `bench/check-inventory.json`, goldens, floors or tolerances require a maintainer's
  approval; authors cannot self-approve. Evidence must include command, revision, before/after result and reason.
- **Tiers:** a normal PR runs the affected PR plan (`tools/gate pr --base main --diff`), targeting 10–15 minutes
  (shared kernel/runtime up to ~30 minutes or explicitly escalated). The **full gate** runs only on maintainer
  request or at release; there is no scheduled nightly full gate. Maintainers may request it for high-risk changes.
- **Merge:** a maintainer merges after required evidence is on the reviewed head SHA and checks pass. Agents must
  ask before pushing `main`, merging or rewriting history.

Links: [`docs/verification.md`](docs/verification.md) · [`docs/DEVELOPING.md`](docs/DEVELOPING.md) ·
[`docs/bench/sweeps.md`](docs/bench/sweeps.md) · [`docs/recipes/`](docs/recipes/README.md).
