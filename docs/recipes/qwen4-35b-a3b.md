# Qwen4-35B-A3B recipe (BF16 and FP8)

Intended workload: a daily multi-agent coding server (4 slots, prefix cache, DFlash2 speculation), and solo
fastest decode. All measurements: [`../bench/qwen4-35b-a3b.md`](../bench/qwen4-35b-a3b.md) and
[`../bench/current.md`](../bench/current.md); workload definitions: `bench/workloads.toml`.

## Recommended: FP8 checkpoint + DFlash2

Why: FP8 resident weights are 37.0 GiB instead of 67.7 GiB, leaving room for long context and prefix caching;
DFlash2 is the fastest recommended drafter for Qwen4 (`--drafter auto` finds `models/dflash2` beside the model).

Downloads (disk: ~60 GB FP8, ~120 GB BF16; optional DFlash2 ~0.74 GiB):

```bash
pip install -U huggingface_hub
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir models/qwen4-35b-a3b-fp8   # Recommended FP8
# or for the BF16 variant:
# hf download Qwen/Qwen4-35B-A3B --local-dir models/qwen4-35b-a3b
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/dflash2
```

Launch:

```bash
tools/gpu --exclusive ./target/release/tenyak-serve \
  --model models/qwen4-35b-a3b-fp8 \
  --slots 4 --max-len 524288 \
  --drafter auto \
  --prefix-store-dir ~/.cache/tenyak/prefix-store --prefix-store-gb 128 \
  --listen 127.0.0.1:8080
```

Trade-offs:

- **Context / KV:** `--max-len 524288` with default bf16 KV is roomy and conservative; the verified maxima are
  4 × 640k with bf16 KV and 4 × 1M with `--kv-cache-dtype fp8` (both keep >=8 GiB `MemAvailable`). Use fp8 KV
  only when you need the extra context; it is within bf16 KV's measured noise.
- **Slots:** 4 covers parallel agent turns; for many short chats use `--slots 32 --kv-cache-gb 8
  --prefix-checkpoints 1` (documented in `docs/CONFIG.md` and benchmarked in `docs/bench/qwen4-35b-a3b.md`).
- **Prefix cache:** `--prefix-store-dir` uses NVMe (no RAM page-cache footprint), keeps a small pinned staging
  ring, survives restarts of the same build, and `--prefix-cache-gb` is optional RAM (auto-off below the 8 GiB
  free floor). The store directory must be on an `O_DIRECT` filesystem, not `tmpfs`.
- **Drafter:** `--drafter auto` selects DFlash2 when found; `--drafter mtp` keeps the built-in head, `--drafter
  off` disables speculation. Speculation is output-identical to plain decode.

## BF16 variant

Use when you need the unquantised checkpoint (67.7 GiB resident; same DFlash2 download optional):

```bash
hf download Qwen/Qwen4-35B-A3B --local-dir models/qwen4-35b-a3b
tools/gpu --exclusive ./target/release/tenyak-serve \
  --model models/qwen4-35b-a3b --slots 4 --max-len 327680 \
  --drafter auto --prefix-store-dir ~/.cache/tenyak/prefix-store --prefix-store-gb 128
```

Verified maxima: 4 × 320k with bf16 KV, or 4 × 576k with `--kv-cache-dtype fp8` (8 GiB free floor). See
[`../CONFIG.md`](../CONFIG.md) for every flag and the memory-floor details.

## Quick check

FP8 recommended configuration:

```bash
./target/release/tenyak-serve --model models/qwen4-35b-a3b-fp8 --slots 4 --max-len 524288 \
  --drafter auto --prefix-store-dir ~/.cache/tenyak/prefix-store --prefix-store-gb 128 \
  --print-options   # confirm slots/max_len/drafter/kv/prefix in the printed spec
curl -s localhost:8080/health | python3 -m json.tool
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":8,"temperature":0}'
```

BF16 variant:

```bash
./target/release/tenyak-serve --model models/qwen4-35b-a3b --slots 4 --max-len 327680 \
  --drafter auto --prefix-store-dir ~/.cache/tenyak/prefix-store --prefix-store-gb 128 \
  --print-options
```

Tested 2026-12-22 on code at commit `9b9220ac` with the exact recommended flags (including `--prefix-store-gb 128`) on a DGX Spark (GB10, CUDA 13): the server became ready and a sample chat request returned HTTP 200. Measured evidence is in `bench/results.json`;
published headline/TTFT sweeps are explicit gaps in `docs/bench/coverage.md` until re-measured.
