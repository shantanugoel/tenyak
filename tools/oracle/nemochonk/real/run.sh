#!/usr/bin/env bash
# Run capture.py in the reference container. From the repository root:
#   REPO=$PWD OUT=real tools/gpu --needs-gib 70 tools/oracle/nemochonk/real/run.sh
# Prompts: refdata/nemochonk/$OUT/prompts.json, a list of {name, text|chat|ids, max, gen}.
# Stops the container if free memory falls under 8 GiB: the machine has no swap.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; repo="${REPO:?set REPO to the main checkout}"
name=tenyak-nemochonk-ref-run
docker run --rm --init --name $name --device nvidia.com/gpu=all --ipc host --network none \
  --user "$(id -u):$(id -g)" -e HOME=/cache -e XDG_CACHE_HOME=/cache -e HF_HUB_OFFLINE=1 -e VLLM_PLUGINS= \
  -e VLLM_NO_USAGE_STATS=1 \
  -v "$repo/models/nemochonk-nano-95b-a7b:/model:ro" -v "$here:/oracle:ro" \
  -v "$repo/refdata/nemochonk/cache:/cache" -v "$repo/refdata/nemochonk/${OUT:-real}:/out" \
  tenyak-nemochonk-ref python3 /oracle/capture.py /model /out/prompts.json /out &
pid=$!; low=999
while kill -0 $pid 2>/dev/null; do
  a=$(( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) / 1048576 )); (( a < low )) && low=$a
  if (( a < 8 )); then echo "stopping: ${a} GiB available" >&2; docker kill $name; fi
  sleep 1
done
wait $pid; rc=$?; echo "lowest MemAvailable ${low} GiB, exit $rc"; exit $rc
