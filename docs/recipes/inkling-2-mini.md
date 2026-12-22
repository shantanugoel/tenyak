# Inkling-2-Mini recipe

Intended workload: daily mixed chat and agent server on one DGX Spark; built-in DSpark MTP is the recommended
drafter. Measurements: [`../bench/inkling-2-mini.md`](../bench/inkling-2-mini.md) and
[`../bench/current.md`](../bench/current.md); workloads: `bench/workloads.toml`.

## Recommended

Why: Inkling-2-Mini ships NVFP4/MXFP8 weights (18.8 GiB resident, ~20 GB disk) and its DSpark drafter is on by
default with `--drafter auto`; 4 × 393,216 leaves ~29 GiB free for the prefix store and runtime.

Download:

```bash
pip install -U huggingface_hub
hf download thinkingmachines/Inkling-2-Mini --local-dir models/inkling-2-mini
```

Launch:

```bash
tools/gpu --exclusive ./target/release/tenyak-serve \
  --model models/inkling-2-mini \
  --slots 4 --max-len 393216 \
  --drafter auto \
  --prefix-store-dir ~/.cache/tenyak/prefix-store --prefix-store-gb 128 \
  --listen 127.0.0.1:8080
```

Trade-offs:

- **Context / KV:** verified maxima are 4 × 512k with bf16 KV and 4 × 1M with `--kv-cache-dtype fp8`. Inkling
  quantises only the 8 global-attention visits' KV under fp8 (SWA rings and DSpark full-attention follow the
  model's rule); bf16 is the default. Use fp8 for long-context memory savings; it is opt-in and `nvfp4` is refused.
- **Slots / drafter:** `--slots 4` fits four concurrent conversations; DSpark is built in and selected by
  `--drafter auto`; `--drafter off` disables speculation (output stays token-identical).
- **Prefix cache:** the NVMe store flags are the same as Qwen4. `--prefix-cache-gb` is optional RAM and drops
  to 0 below the 8 GiB free floor, keeping snapshots and disk; no persistent holder is used for Inkling.
- **Images:** supported; processed by the checkpoint's own image processor and counted in the memory plan.

## Quick check

```bash
./target/release/tenyak-serve --model models/inkling-2-mini --slots 4 --max-len 393216 \
  --drafter auto --prefix-store-dir ~/.cache/tenyak/prefix-store --prefix-store-gb 128 \
  --print-options
curl -s localhost:8080/health | python3 -m json.tool
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":8,"temperature":0}'
```

Tested 2026-12-22 on code at commit `9b9220ac` with the exact recommended flags (including `--prefix-store-gb 128`) on a DGX Spark (GB10, CUDA 13): the server became ready and a sample chat request returned HTTP 200. Published headline/TTFT sweeps remain explicit gaps
in `docs/bench/coverage.md`.
