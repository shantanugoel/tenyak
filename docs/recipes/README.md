# Model recipes

Tested **Recommended** configurations for one DGX Spark (GB10, CUDA 13). Each page has the intended workload,
downloads, a copyable launch command, drafter/slots/context/KV/prefix-cache trade-offs, memory/disk notes, a
quick check, and links to matching measured workloads. Shared install steps and every flag are in
[`../../docs/CONFIG.md`](../CONFIG.md); benchmark method/workloads are in [`../bench/README.md`](../bench/README.md).

| model | recipe | default workload |
|---|---|---|
| Qwen4-35B-A3B FP8 / BF16 | [`qwen4-35b-a3b.md`](qwen4-35b-a3b.md) | daily multi-agent coding server; solo fastest |
| Inkling-2-Mini | [`inkling-2-mini.md`](inkling-2-mini.md) | daily mixed chat/agent server with built-in DSpark |
| NemoChonk-Nano-95B-A7B | [`nemochonk-nano-95b-a7b.md`](nemochonk-nano-95b-a7b.md) | 1M-context text/image server with built-in MTP |

All recipes assume the repo is built (`cargo build --release`), models live under `models/`, and the GPU is
used exclusively (`tools/gpu --exclusive`). Official numbers are on the canonical DGX Spark; other machines are
informational. Current measured tables are generated in [`../bench/current.md`](../bench/current.md); gaps and
historical records are explicit in [`../bench/coverage.md`](../bench/coverage.md) and `bench/results.json`.
