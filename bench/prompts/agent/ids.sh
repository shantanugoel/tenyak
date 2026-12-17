#!/bin/sh
# Regenerate bench/prompts/{agent,ctx8k}-*.json and their .ids (one token id per line).
# Needs ./target/release/tenyak-tokenize and the Qwen4 tokenizer (models/qwen4-35b-a3b).
set -eu
cd "$(dirname "$0")/../../.."
M=${1:-models/qwen4-35b-a3b}
python3 bench/prompts/agent/mk.py
for j in bench/prompts/agent-*.json bench/prompts/ctx8k-*.json; do
  ./target/release/tenyak-tokenize chat --model-dir "$M" --chat "$j" --ids-only | tr ' ' '\n' | grep . > "${j%.json}.ids"
done
wc -l bench/prompts/agent-*.ids bench/prompts/ctx8k-*.ids
