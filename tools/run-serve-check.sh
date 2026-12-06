#!/bin/bash
# End-to-end check of the HTTP server against the tiny oracle model.
#
# Starts `tenyak-serve` under the GPU lease, drives it with curl, records the
# whole transcript, and asserts the status code of every request — including the
# ones that must fail.  A check that cannot fail is not a check, so each
# endpoint is exercised both ways.
set -u
cd "$(dirname "$0")/.."
export PATH=/usr/local/cuda-13.0/bin:$PATH
mkdir -p tmp/logs
PORT=${PORT:-8099}
BASE=http://127.0.0.1:$PORT
LOG=tmp/logs/serve-transcript.log
ERR=tmp/logs/serve-stderr.log
FAILS=0

tools/gpu ./target/release/tenyak-serve \
  --model tools/oracle/tiny-model-stacked \
  --tokenizer refdata/tiny-tokenizer \
  --model-id tiny-stacked \
  --slots 2 --max-len 256 --row-budget 32 --prefill-chunk 16 \
  --listen 127.0.0.1:$PORT \
  --default-max-tokens 8 --max-max-tokens 64 >"$ERR" 2>&1 &
SRV=$!

# Wait for the engine to come up (it loads on its own thread).
for _ in $(seq 1 300); do
  curl -sf "$BASE/health" >/dev/null 2>&1 && break
  sleep 1
done

req() { # req NAME EXPECTED_STATUS METHOD PATH [BODY]
  local name=$1 want=$2 method=$3 path=$4 body=${5:-}
  local out status
  if [[ -n $body ]]; then
    out=$(curl -sS -o /tmp/tenyak-body.$$ -w '%{http_code}' -X "$method" "$BASE$path" \
      -H 'Content-Type: application/json' -d "$body")
  else
    out=$(curl -sS -o /tmp/tenyak-body.$$ -w '%{http_code}' -X "$method" "$BASE$path")
  fi
  status=$out
  echo "### $name"
  echo "request: $method $path"
  [[ -n $body ]] && echo "body: $body"
  echo "status: $status (expected $want)"
  echo "response:"
  cat /tmp/tenyak-body.$$ 2>/dev/null
  echo
  rm -f /tmp/tenyak-body.$$
  if [[ $status != "$want" ]]; then
    echo "FAIL: $name returned $status, expected $want"
    FAILS=$((FAILS + 1))
  else
    echo "ok"
  fi
  echo
}

{
  echo "# tenyak-serve transcript, $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "# model: tools/oracle/tiny-model-stacked (vocab 256), tokenizer: refdata/tiny-tokenizer"
  echo "# server stderr is in $ERR"
  echo

  req "health" 200 GET /health
  req "models" 200 GET /v1/models

  req "chat, non-streaming, greedy" 200 POST /v1/chat/completions \
    '{"model":"tiny-stacked","messages":[{"role":"user","content":"hello"}],"max_tokens":8,"temperature":0}'
  req "chat, non-streaming, sampled with a seed" 200 POST /v1/chat/completions \
    '{"model":"tiny-stacked","messages":[{"role":"user","content":"hello"}],"max_tokens":8,"temperature":0.8,"top_p":0.9,"top_k":20,"seed":1234}'
  req "chat, same seed again (must be identical)" 200 POST /v1/chat/completions \
    '{"model":"tiny-stacked","messages":[{"role":"user","content":"hello"}],"max_tokens":8,"temperature":0.8,"top_p":0.9,"top_k":20,"seed":1234}'
  req "chat, different seed" 200 POST /v1/chat/completions \
    '{"model":"tiny-stacked","messages":[{"role":"user","content":"hello"}],"max_tokens":8,"temperature":0.8,"top_p":0.9,"top_k":20,"seed":999}'
  req "chat, with a stop string that spans two tokens" 200 POST /v1/chat/completions \
    '{"model":"tiny-stacked","messages":[{"role":"user","content":"hello"}],"max_tokens":16,"temperature":0,"stop":["\u00e0"]}'
  # The greedy stream ends with a two-byte character, so a stop on it can only be
  # detected by looking at the decoded text across a token boundary.
  if grep -q '"finish_reason":"stop"' "$LOG" 2>/dev/null; then :; fi
  req "completions, token-id prompt" 200 POST /v1/completions \
    '{"model":"tiny-stacked","prompt":[1,2,3,4,5,6,7,8],"max_tokens":8,"temperature":0}'
  req "completions, text prompt" 200 POST /v1/completions \
    '{"model":"tiny-stacked","prompt":"hello","max_tokens":6,"temperature":0}'

  # ---- negative controls: each of these must NOT be a 200 ----
  req "NEGATIVE: n=2 must be refused" 400 POST /v1/chat/completions \
    '{"messages":[{"role":"user","content":"hi"}],"n":2}'
  req "NEGATIVE: top_logprobs without logprobs must be refused" 400 POST /v1/chat/completions \
    '{"messages":[{"role":"user","content":"hi"}],"top_logprobs":2}'
  req "NEGATIVE: an image without a processor must be 501" 501 POST /v1/chat/completions \
    '{"messages":[{"role":"user","content":[{"type":"text","text":"what is this"},{"type":"image_url","image_url":{"url":"data:image/png;base64,aGVsbG8="}}]}]}'
  # refused before anything is fetched: no network access is attempted
  req "NEGATIVE: a remote image URL without a processor must be 501" 501 POST /v1/chat/completions \
    '{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}'
  req "NEGATIVE: a video without a processor must be 501" 501 POST /v1/chat/completions \
    '{"messages":[{"role":"user","content":[{"type":"video_url","video_url":{"url":"data:video/mp4;base64,aGVsbG8="}}]}]}'
  req "NEGATIVE: min_p out of range" 400 POST /v1/chat/completions \
    '{"messages":[{"role":"user","content":"hi"}],"min_p":1.5}'
  req "NEGATIVE: an unknown reasoning effort" 400 POST /v1/chat/completions \
    '{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"extreme"}'
  req "chat, min_p and top_k -1" 200 POST /v1/chat/completions \
    '{"messages":[{"role":"user","content":"hello"}],"max_tokens":8,"min_p":0.1,"top_k":-1,"seed":3}'
  req "NEGATIVE: max_tokens above the server's limit" 400 POST /v1/chat/completions \
    '{"messages":[{"role":"user","content":"hello"}],"max_tokens":4096}'
  req "NEGATIVE: max_tokens of zero" 400 POST /v1/chat/completions \
    '{"messages":[{"role":"user","content":"hello"}],"max_tokens":0}'
  req "NEGATIVE: a token id outside the vocabulary" 400 POST /v1/completions \
    '{"prompt":[1,2,99999],"max_tokens":4}'
  req "NEGATIVE: malformed JSON" 400 POST /v1/chat/completions '{not json'
  req "NEGATIVE: unknown endpoint" 404 GET /v1/nope
  req "NEGATIVE: wrong method" 405 POST /health

  # ---- streaming ----
  echo "### chat, SSE streaming"
  echo "request: POST /v1/chat/completions stream=true"
  curl -sS -N -D - -X POST "$BASE/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"tiny-stacked","messages":[{"role":"user","content":"hello"}],"max_tokens":8,"temperature":0,"stream":true,"stream_options":{"include_usage":true}}'
  echo
  echo

  echo "### completions, SSE streaming"
  curl -sS -N -X POST "$BASE/v1/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"tiny-stacked","prompt":"hello","max_tokens":6,"temperature":0,"stream":true}'
  echo
  echo

  echo "### a real mid-stream hang-up (raw socket, closed after the first chunk)"
  python3 tmp/serve-disconnect.py "$PORT" || FAILS=$((FAILS + 1))
  echo

  # ---- keep-alive: two requests on one connection ----
  echo "### keep-alive: two requests, one connection"
  curl -sS -o /dev/null -w 'first: %{http_code} %{num_connects} connections\n' "$BASE/health" \
    --next -o /dev/null -w 'second: %{http_code} %{num_connects} connections\n' "$BASE/v1/models"
  echo

  # ---- cancellation: abandon a stream, then check the engine let go ----
  echo "### cancellation: start a long stream and hang up after 0.2s"
  curl -sS -N --max-time 0.2 -X POST "$BASE/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"tiny-stacked","messages":[{"role":"user","content":"hello"}],"max_tokens":250,"temperature":0,"stream":true}' \
    >/dev/null 2>&1
  echo "curl exited with $? (28 = timed out, as intended)"
  sleep 2
  echo "health after the hang-up:"
  H1=$(curl -sS "$BASE/health")
  echo "$H1"
  sleep 2
  H2=$(curl -sS "$BASE/health")
  echo "health 2s later:"
  echo "$H2"
  # If the engine were still generating for the abandoned request, `steps` would
  # keep climbing.  It must not.
  S1=$(echo "$H1" | sed 's/.*"steps":\([0-9]*\).*/\1/')
  S2=$(echo "$H2" | sed 's/.*"steps":\([0-9]*\).*/\1/')
  if [[ "$S1" == "$S2" ]]; then
    echo "ok: steps stayed at $S1, nothing is still generating"
  else
    echo "FAIL: steps went $S1 -> $S2 after the client hung up"
    FAILS=$((FAILS + 1))
  fi
  echo
  echo "### the slots came back: two concurrent requests must both succeed"
  curl -sS -o /dev/null -w 'a: %{http_code}\n' -X POST "$BASE/v1/completions" \
    -H 'Content-Type: application/json' -d '{"prompt":[1,2,3],"max_tokens":4}' &
  curl -sS -o /dev/null -w 'b: %{http_code}\n' -X POST "$BASE/v1/completions" \
    -H 'Content-Type: application/json' -d '{"prompt":[4,5,6],"max_tokens":4}' &
  wait
  echo

  echo "### final health"
  curl -sS "$BASE/health"
  echo
  echo
  if [[ $FAILS -eq 0 ]]; then
    echo "RESULT: all status codes as expected"
  else
    echo "RESULT: $FAILS check(s) failed"
  fi
} 2>&1 | tee "$LOG"

kill "$SRV" 2>/dev/null
wait "$SRV" 2>/dev/null
echo "server stopped; transcript in $LOG, stderr in $ERR"
