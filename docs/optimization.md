# Optimization playbook

One fixed loop; keep entries short and link evidence.

1. **Define metric and floor.** Choose the workload/dimensions from `bench/workloads.toml` and the metric/floor
   (`tools/prof/floor.py`, oracle noise floor, measured A/A spread). Write the target and stopping rule before
   profiling.
2. **Record provenance.** Note revision/SHA, checkpoint, drafter/KV, workload, command and environment; use
   `--json PATH` and one `tools/gpu --exclusive` lease. Never edit baselines/references to show a win.
3. **Profile.** Attribute the cost (`tools/prof/decbreak`, `preproc`/`kbreak`, `TENYAK_DEBUG=gpuprof`, marginal
   costs) before changing code; identify whether the bucket is bytes-, launch-, sync- or occupancy-bound.
4. **Check prior art.** Read `docs/research/README.md` and [`lxe/inference-optimization`](https://github.com/lxe/inference-optimization)
   for the same idea and its failure modes; note what is different here.
5. **Run a minimal A/B.** Use `tools/ab` with the same tokenized inputs and ABBA order; run a null/A/A control
   first; require the effect to exceed measured noise and record spread.
6. **Prove exactness and quality.** Exactness-preserving changes need bit-identical proof (`rowinv`, `detcheck`,
   saved reference); numerics-changing changes need `NUMERICS_EPOCH` bump, BF16/FP8 NLL/KLD vs noise floor, and
   maintainer-approved baseline/reference update. Run `tools/gate pr --base main --diff` and state what ran.
7. **Write one research-log row.** Add or update exactly one row in `docs/research/README.md` (idea <=10 words,
   outcome with deciding number, pointer commit/issue). A clean negative result is a deliverable; rejected ideas
   are not retried without a new idea that answers their reason.

Example entry to cover: [`lxe/inference-optimization`](https://github.com/lxe/inference-optimization) — prior-art
corpus to consult before optimizing; feed its relevant idea into step 4 and verify locally in steps 5–6, then
record the result in the research log. Links: [`docs/references.md`](references.md), [`docs/verification.md`](verification.md).
