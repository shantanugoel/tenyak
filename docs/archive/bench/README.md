# Benchmark archive

Historical benchmark pages, dated measurement tables and detailed earlier methods are preserved here for the
record. Current pages live in [`docs/bench/`](../../bench/README.md); current results/gaps are in
`bench/results.json` and `docs/bench/coverage.md`. Old revisions remain in git tags.

| file | moved from | contents |
|---|---|---|
| [`README-history.md`](README-history.md) | `docs/bench/README.md` (before #266) | dated headline, max-context verification history, prompt-lookup/control-slice experiments, mixed-load method detail |
| [`qwen4-35b-a3b.md`](qwen4-35b-a3b.md) | `docs/bench/qwen4-35b-a3b.md` | dated decode profiles, long-context/serving/quantisation/boot/vision detail and earlier sweeps |
| [`inkling-2-mini.md`](inkling-2-mini.md) | `docs/bench/inkling-2-mini.md` | dated decode/KV/memory/boot/correctness detail |
| [`nemochonk-nano-95b-a7b.md`](nemochonk-nano-95b-a7b.md) | `docs/bench/nemochonk-nano-95b-a7b.md` | dated speed/speculation/TTFT/max-context/images/correctness detail |
| [`../design/performance-model.md`](../design/performance-model.md) | `docs/DESIGN.md` §4 | dated performance floors/ratios |
| [`../developing/verification-reference.md`](../developing/verification-reference.md) | `docs/DEVELOPING.md` Verify | gate stage list, sanitizer/knob/numerics technical reference |

Archived snapshots are not current claims and their internal historical line numbers/links are not checked by
`tools/docrefs`; current docs link here only through the navigation above.
