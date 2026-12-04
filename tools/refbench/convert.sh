#!/usr/bin/env bash
# Convert the Qwen4-35B-A3B HF checkpoint to GGUF for llama.cpp.
#
# Split into two files on purpose:
#   qwen4-35b-a3b-nople.gguf  66.9 GiB  trunk + vision + MTP, GPU-offloadable
#   qwen4-35b-a3b-ple.gguf    38.2 GiB  the n-gram PLE table, loaded with --shard
#
# 105.84 GiB in one file cannot be offloaded to the GPU on a 121.6 GiB box that
# also needs KV cache and compute buffers; the split keeps the trunk resident and
# leaves the PLE table to be mmap'd / kept on the host.
#
# CUDA_VISIBLE_DEVICES= so the conversion never touches the GPU (another agent
# holds it).  ionice -c3 / nice -n19 so it yields the NVMe to any benchmark.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
LLAMA=$ROOT/tmp/llama.cpp
MODEL=${MODEL:-/home/shantanu/experiments/tenyak-engine/models/qwen4-35b-a3b}
OUT=${OUT:-$ROOT/tmp/refbench/gguf}
PY=${PY:-/home/shantanu/experiments/tenyak-engine/tmp/venv-oracle/bin/python}

mkdir -p "$OUT"
cd "$LLAMA"

run() {
  echo "=== $* ==="
  PYTHONPATH=$LLAMA/gguf-py CUDA_VISIBLE_DEVICES= \
    ionice -c3 nice -n 19 "$PY" convert_hf_to_gguf.py "$MODEL" "$@"
}

run --outfile "$OUT/qwen4-35b-a3b-nople.gguf" --outtype bf16 --no-ple
run --outfile "$OUT/qwen4-35b-a3b-ple.gguf"   --outtype bf16 --ple-only

ls -la "$OUT"
echo "CONVERT DONE"
