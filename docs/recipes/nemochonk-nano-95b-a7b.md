# NemoChonk-Nano-95B-A7B recipe

Intended workload: one DGX Spark server for long-context (up to 1M) text and images, with the built-in MTP
drafter and prompt lookup. Measurements: [`../bench/nemochonk-nano-95b-a7b.md`](../bench/nemochonk-nano-95b-a7b.md)
and [`../bench/current.md`](../bench/current.md); workloads: `bench/workloads.toml`.

## Recommended

Why: 52.8 GiB resident (~65 GB disk), default FP8 KV, MTP + prompt lookup on by default; 4 × 1M is the model's
supported maximum and leaves ~20 GiB free with images in use.

Download:

```bash
pip install -U huggingface_hub
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir models/nemochonk-nano-95b-a7b
```

Launch:

```bash
tools/gpu --exclusive ./target/release/tenyak-serve \
  --model models/nemochonk-nano-95b-a7b \
  --slots 4 --max-len 1048576 \
  --drafter auto \
  --prefix-store-dir ~/.cache/tenyak/prefix-store --prefix-store-gb 128 \
  --listen 127.0.0.1:8080
```

Trade-offs:

- **Context / KV:** FP8 KV is the model's default and supports 4 × 1M (22.9 GiB free in the release run). With
  `--kv-cache-dtype bf16` the verified maximum is 4 × 768k (16.0 GiB free). A vision-using server has ~3 GiB
  less headroom after the first image.
- **Drafter:** its built-in MTP head plus prompt lookup are on by default; `--drafter off` disables them, and
  `TENYAK_LOOKUP=0` turns only lookup off. Speculation is exact (token-identical to plain).
- **Slots / prefix cache:** 4 slots is the published preset. The NVMe prefix store keeps long conversations
  warm across turns/restarts; snapshots are ~27.1 MiB at any context. Use an `O_DIRECT` directory, not `tmpfs`.
  Optional `--prefix-cache-gb` is RAM and auto-offs below the 8 GiB floor.
- **Images/video:** images are supported; larger images are scaled to fit `--vision-max-patches` (default
  12100 here). Video is not part of the default preset.

## Quick check

```bash
./target/release/tenyak-serve --model models/nemochonk-nano-95b-a7b --slots 4 --max-len 1048576 \
  --drafter auto --prefix-store-dir ~/.cache/tenyak/prefix-store --prefix-store-gb 128 \
  --print-options
curl -s localhost:8080/health | python3 -m json.tool
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":8,"temperature":0}'
```

Tested 2026-12-22 on code at commit `9b9220ac` with the exact recommended flags (including `--prefix-store-gb 128`) on a DGX Spark (GB10, CUDA 13): the server became ready and a sample chat request returned HTTP 200. Published headline/TTFT sweeps remain explicit gaps
in `docs/bench/coverage.md`.
