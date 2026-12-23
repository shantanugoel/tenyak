# Docs

| file | read it for |
|---|---|
| [`../AGENTS.md`](../AGENTS.md) | agent read order, ask-first rules, change classes and next action |
| [`../CONTRIBUTING.md`](../CONTRIBUTING.md) | external contributor path, review/revision/decline, approvals and merge |
| [`verification.md`](verification.md) | canonical change-class -> evidence matrix, exact commands, budgets, reruns, `needs-gpu` |
| [`DEVELOPING.md`](DEVELOPING.md) | build, GPU lease/quiet-window rules, traps, data layout, technical stage reference |
| [`CONFIG.md`](CONFIG.md) | every server option and environment variable |
| [`recipes/`](recipes/README.md) | tested recommended configuration per supported model |
| [`DESIGN.md`](DESIGN.md) | architecture: the machine, models, memory plan, shared runtime |
| [`bench/`](bench/README.md) | generated current tables, coverage/gaps, method, workloads and sweep commands |
| [`references.md`](references.md) · [`optimization.md`](optimization.md) | curated prior-art shelf and optimization loop |
| [`research/`](research/README.md) | what was tried, kept or rejected, and why — read before optimising |
| [`archive/`](archive/bench/README.md) | historical benchmark/method detail moved out of current pages |
| [`releases/`](releases/) | release notes, including [v0.11.2](releases/v0.11.2.md), with generated release tables |

Rules that keep this folder small:

* One home per fact. Link to it instead of restating it.
* Current, historical and unmeasured/unsupported cases are explicit; generated tables are regenerated, not hand-edited.
* Open work is a [GitHub issue](https://github.com/shantanugoel/tenyak/issues), never a doc. Experiments get one row
  in `research/README.md`, not a new file; long write-ups go in the issue or commit message.
* A doc that contradicts the code is a bug: fix it in the same change.
* Size, link, generated-marker and docref checks are enforced by `tools/docrefs` in the `unit` stage.
