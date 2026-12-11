# Docs

| file | read it for |
|---|---|
| [`DEVELOPING.md`](DEVELOPING.md) | **start here** before changing code: build, the one-GPU rules, traps, the gate, verification discipline, measuring |
| [`CONFIG.md`](CONFIG.md) | every server option and environment variable |
| [`DESIGN.md`](DESIGN.md) | the machine, the Qwen4 model and its MTP head, weight formats, memory plan, architecture |
| [`bench/`](bench/README.md) | measured numbers per model, and how they were taken |
| [`research/`](research/README.md) | what was tried, what was kept or rejected, and why — read before optimising |
| [`releases/`](releases/) | release notes (used by the release workflow) |

Rules that keep this folder small:

* One home per fact. Link to it instead of restating it.
* Open work is a [GitHub issue](https://github.com/shantanugoel/tenyak/issues), never a doc. Experiments get one row
  in `research/README.md`, not a new file; long write-ups go in the issue or
  commit message.
* A doc that contradicts the code is a bug: fix it in the same change.
