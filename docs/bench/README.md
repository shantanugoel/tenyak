# Benchmarks

| file | contents |
|---|---|
| [`qwen4-35b-a3b.md`](qwen4-35b-a3b.md) | Qwen4-35B-A3B, BF16 and FP8: decode, speculation, prefill, long context, prefix cache, pooled KV, KV quantisation, boot, vision |
| [`inkling-2-mini.md`](inkling-2-mini.md) | Inkling-2-Mini (NVFP4/MXFP8): decode, DSpark MTP, prefill, next-turn TTFT, memory, boot |

## Headline: a daily multi-agent coding server

| | Qwen4-35B-A3B FP8 | Qwen4-35B-A3B BF16 | Inkling-2-Mini |
|---|---:|---:|---:|
| context per slot (4 slots) | 512k | 128k (512k with fp8 KV) | 384k |
| resident weights | 37.0 GiB | 67.7 GiB | 18.8 GiB |
| cold boot, every weight on the device | 5.3 s | 8.2 s | 2.9 s |
| 1-stream decode, best drafter | 64.4 tok/s (DFlash2) | 47.2 tok/s (DFlash2) | 42.0 tok/s (DSpark) |
| 4-stream decode, best drafter | 105.6 tok/s | 82.4 tok/s | 132.9 tok/s |
| plain decode at 8k / 64k / 128k | 36.2 / 35.0 / 33.6 | 31.3 / 30.3 / 29.2 | 27.8 / 22.3 / 18.3 |
| prefill at 8k / 64k | 5,419 / 5,201 tok/s | 5,335 / 5,265 tok/s | 3,203 / 2,597 tok/s |
| next-turn TTFT, cached, about 8k / 32k / 64k | 0.21 / 0.23 / 0.21 s | 0.30 / 0.34 / 0.30 s | 0.30 / 0.35 / 0.47 s |
| same turn, cold | 1.7 / 6.5 / 13.3 s | 1.6 / 6.6 / 13.4 s | 3.6 / 14.0 / 29.6 s |

Inkling's TTFT rows are at 10k / 38k / 69k of history. Its 4-stream decode is
on short prompts, like Qwen4's chat sets.

## Method

- **Hardware:** NVIDIA DGX Spark (GB10, sm_121), 48 SMs, 24 MB L2 (8–12 MB effective), 121.6 GiB
  unified memory, no swap. Measured read bandwidth: 235 GB/s.
- **Warm unless marked cold.** A number is pass 2 of `--repeat 2`, with the GPU
  uncontended (`tools/gpu --exclusive`). Never compare a cold run with a warm
  one.
- **Cold means evicted:** `tools/coldcache` (`posix_fadvise(DONTNEED)`) runs
  inside the same exclusive lease as the measurement.
- **Real text:** pass `--prompt refdata/prompts/prompt-16k.txt` or the
  `bench/prompts/*.ids` sets. Synthetic ids distort routing (MoE measured 14%
  low) and inflate speculation. A random-id prompt made MTP look 1.64× faster.
- **Profiles** use `TENYAK_PROFILE=1 TENYAK_GPUPROF=1`. They sync at stage
  boundaries, so headline numbers are never taken with them on.
- **Decode by kernel:** `tools/prof/decbreak MODEL LEN` traces one `ctxbench`
  run with nsys; `tools/prof/kbreak.py` charges each kernel its marginal time per
  decode step (marginal + idle gaps = the step), by kernel and by bucket, and
  `--diff A B` compares two traces. Attribution only: nsys inflates the totals.
- **Profile decode only after graph capture.** While the weight warmer runs no
  CUDA graph is captured and decode is eager (35.6 ms/step against 27.7 at 8k).
  Use `ctxbench --warm-first` or pass 2; `kbreak.py` refuses eager steps.
- **Floors:** `tools/prof/floor.py MODEL` gives the bytes read per decode token
  from the checkpoint headers, and their time at 235 GB/s.
- **Regression gate:** `tools/gate perf` compares against
  `bench/baseline.json`. Tolerances: prefill 2.5%, decode 2%, multibench 3%.

```bash
export PATH=/usr/local/cuda-13.0/bin:$PATH TENYAK_KERNEL_DIR=$PWD/kernels
cargo build --release
tools/gpu --exclusive ./target/release/ctxbench <model> --slots 1 --len 65536 --chunk 16384 --decode 256 --repeat 2 --wait-resident
tools/gpu --exclusive ./target/release/multibench <model> --prompts bench/prompts/write.ids,bench/prompts/code.ids --decode 256
tools/gpu --exclusive ./target/release/prefixbench models/qwen4-35b-a3b --history 8192,32000,65536
tools/coldboot 2048 "0 1 2"
```

[`docs/DEVELOPING.md`](../DEVELOPING.md) has more benchmark and check commands.
