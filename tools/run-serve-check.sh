#!/bin/bash
# The tenyak-serve HTTP surface against the tiny model, end to end.
#
# The checks themselves live in tools/serve_e2e.py --tiny, which `tools/gate
# fast` runs: the status of every endpoint and the ways each must fail,
# streaming, keep-alive, a client hanging up mid-stream, response timings and
# /metrics, structured outputs, logprobs, /tokenize and /detokenize,
# --max-queue (429), --request-timeout, graceful shutdown on SIGTERM (and a
# second signal), and CORS.  This is a shortcut to them under the GPU lease.
# Needs ./target/release/tenyak-serve and refdata/tiny-tokenizer (mktinytok).
set -eu
cd "$(dirname "$0")/.."
exec tools/gpu python3 tools/serve_e2e.py --tiny "$@"
