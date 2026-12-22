# References

Short curated source shelf for optimizing and reviewing tenyak. Check these **before** building a change;
record the takeaway in `docs/research/README.md` or the PR, not in a new long doc.

| source | what to check | when | local verification it feeds |
|---|---|---|---|
| [`lxe/inference-optimization`](https://github.com/lxe/inference-optimization) | prior-art optimization corpus and measurement discipline; check whether an idea is already documented or rejected | before designing a kernel/runtime optimization | design the minimal A/B in `tools/ab` and exactness proof (`rowinv`/`detcheck`) |
| [`docs/research/README.md`](research/README.md) | tenyak's own accepted/rejected/open ideas and deciding numbers | every optimization, to avoid retrying rejected ideas | add/update one research-log row |
| [`docs/bench/README.md`](bench/README.md), [`bench/workloads.toml`](../bench/workloads.toml) | workload definitions, method, coverage and provenance | before claiming or publishing a number | `tools/bench_workloads.py --check`; reproduce with the named command/revision |
| [`docs/DESIGN.md`](DESIGN.md) | machine limits, memory plan, architecture and shared runtime boundaries | changes to kernels, allocation, KV/state or schedulers | run affected gate plan (`tools/gate plan`) |
| upstream model implementations (HF Transformers / vendor code) and `tools/oracle/` | exact math, precision and tokenizer/processor behavior | model or numerics changes | `forwardcheck`/`mmcheck`/oracle tests; `NUMERICS_EPOCH` rule |
| [`docs/DEVELOPING.md`](DEVELOPING.md) | build, GPU lease/quiet window, sanitizer, profiling and data layout | before any build or GPU run | follow the traps and exact commands |

Spotting an idea elsewhere is a lead, not evidence: reproduce it on tenyak with the same workload, compare
with `tools/ab` (ABBA, fresh processes, one exclusive lease), and prove exactness/quality before claiming a win.
