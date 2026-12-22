# tenyak-serve

Sampler, generate loop and an HTTP server for `tenyak-engine` that speaks
OpenAI's chat completions, completions and Responses APIs and Anthropic's
Messages API.

```text
crates/tenyak-serve
├── src/sampler.rs    one logits row in, one token id out
├── src/logprobs.rs   log-softmax, rank and top-k of a row; token text and offsets
├── src/images.rs     the seam an image processor drops into
├── src/video.rs      ffprobe/ffmpeg decoding + the checkpoint's video processor
├── src/media.rs      where media bytes come from (data URL, http(s), local file)
├── src/proc.rs       subprocess deadlines
├── src/stop.rs       incremental detokenisation + stop detection
├── src/generate.rs   one request's state, as scheduler hooks
├── src/worker.rs     the thread that owns the Scheduler
├── src/metrics.rs    what GET /metrics exports (Prometheus text)
├── src/signals.rs    SIGTERM/SIGINT via sigwait, for the graceful shutdown
├── src/http.rs       a hand-rolled HTTP/1.1 server (and CORS)
├── src/api/mod.rs          the API type: request parsing, validation, response shapes
├── src/api/chat.rs         /v1/chat/completions, and the chat path the other two share
├── src/api/completions.rs  /v1/completions
├── src/api/sse.rs          SSE framing and stream lifecycle, shared by every streaming endpoint
├── src/api/anthropic.rs    /v1/messages: Anthropic's shapes, translated to chat
├── src/api/responses.rs    /v1/responses: OpenAI's Responses shapes, translated to chat
└── src/bin/          tenyak-serve, samplerbench, mktinytok, servecheck, videoproccheck,
                      logprobcheck
```

## Build

```bash
export PATH=/usr/local/cuda-13.0/bin:$PATH
export TENYAK_KERNEL_DIR=$PWD/kernels
export TENYAK_KERNEL_FILES=tenyak_shim.cu,tenyak_ops.cu,tenyak_ple.cu,tenyak_gdn.cu,tenyak_qsa.cu,tenyak_qsa_tc.cu,tenyak_hc.cu,tenyak_moe.cu,tenyak_vision.cu,tenyak_nvfp4.cu
cargo build --release -p tenyak-serve
cargo test  --release -p tenyak-serve
```

## Run

```bash
./target/release/tenyak-serve --model models/qwen4-35b-a3b --listen 127.0.0.1:8080
```

| flag | default | meaning |
|---|---|---|
| `--model DIR` | required | checkpoint (weights + `config.json`) |
| `--tokenizer DIR` | `--model` | tokenizer files; their chat format must be the model's |
| `--listen ADDR` | `127.0.0.1:8080` | |
| `--model-id NAME` | the directory name | what `/v1/models` reports |
| `--api-key KEY` | `$TENYAK_API_KEY`, else none | require `Authorization: Bearer KEY` (or `x-api-key`); `/health` and `/metrics` stay open |
| `--slots N` | 4 | concurrent sequences |
| `--max-len N` | 131072 | context per sequence (61.6 MiB + 20.6 KiB per token per slot; 10.9 KiB with `--kv-cache-dtype fp8`, 6.6 KiB with `nvfp4`) |
| `--kv-cache-gb G` | off | one KV-cache budget of G GiB shared by the slots and backed on demand, instead of `slots × max-len` reserved up front (see "Pooled KV cache") |
| `--kv-slot-floor N` | off | with `--kv-cache-gb`: give every slot a floor of N rows (`0 < N < max-len`, computed as the bytes one fresh slot maps at N rows) inside the shared budget; admission reserves the other slots' floors and idle slots below their floor are kept (see "Pooled KV cache") |
| `--kv-cache-dtype T` | `bf16` | `bf16`, `fp8` or `nvfp4` (experimental): store the attention KV cache quantised (see "Quantised KV cache") |
| `--drafter D` | `auto` | the speculative drafter: `auto` (the DFlash2 drafter when its checkpoint is next to the model, else the MTP head), `dflash2`, `mtp` or `off`; the startup log says which runs and why (see `docs/CONFIG.md`, "Speculative decoding") |
| `--drafter-dir DIR` | found | the DFlash2 checkpoint (`<model>/dflash2` or `<model>/../dflash2` when omitted); implies `--drafter dflash2` unless `--drafter` says otherwise |
| `--spec-k N` | the drafter's own | draft length, 0..=7: the MTP head drafts 2, DFlash2 and DSpark their block; `0` turns speculation off |
| `--print-options` | | print the engine's spec as JSON and exit before any weight opens |
| `--row-budget N` | 16384 | rows one scheduler step may feed |
| `--prefill-chunk N` | 1024 | prompt tokens per sequence per step while other sequences are decoding; with none decoding a prompt gets the whole row budget (every call reads all experts, so bigger prefill calls amortise that) |
| `--default-max-tokens N` | the rest of the context | when a request does not say |
| `--max-max-tokens N` | none | above this a request is refused, not clamped |
| `--max-conns N` | 64 | concurrent connections |
| `--max-queue N` | none | at most N requests wait for a slot; more get 429 with `Retry-After: 1` (see "Queue, timeouts, shutdown") |
| `--request-timeout S` | none | end a request S seconds after slot admission (prefill + decode, excluding queue wait): a stream gets an error event, a non-streamed request a 504 |
| `--shutdown-grace S` | 30 | on SIGTERM/SIGINT, running requests get up to S seconds to finish before they are cancelled |
| `--cors-origin ORIGIN` | none | allow browser calls from `scheme://host[:port]`, or `*`; repeatable or comma-separated |
| `--responses-store N` | 64 | `/v1/responses` keeps the last N responses in memory for `previous_response_id`; 0 keeps none |
| `--no-prefix-cache` | | prefill every prompt from scratch (see "Prefix cache") |
| `--prefix-checkpoints N` | 4 | recurrent-state snapshots in the pool per slot (one pool of N × `--slots`), each the slot's 256-aligned state (~61.6 MiB on Qwen4, ~176.8 MiB on Inkling, +10.3 MiB with DFlash2); the pool is charged separately even with `--kv-cache-gb`, so one checkpoint on 32 slots is 32 × the aligned segment instead of 128 ×; 0 keeps only each slot's live end |
| `--prefix-min-split N` | 2048 | a chat message boundary is snapshotted only N+ tokens past the previous cache point (each costs a miss ~0.25 s of TTFT) |
| `--prefix-min-spacing N` | 8192 | message boundaries between the first and the last: only N+ tokens apart |
| `--prefix-reply-every N` | 64 | a request that is still generating snapshots its live end every N committed tokens (two kept per slot), so a next turn sent before the reply is done resumes near its end instead of at the previous prompt's end; 0 = off |
| `--prefix-cache-gb G` | off | a prefix store RAM arena of G GiB (whole 2 MiB blocks), allocated at startup: an idle slot about to lose its cached state is copied there at its actual length, and prompts resume from it too, so more conversations stay warm than there are slots (see "Prefix store"). It is optional: below the 8 GiB free floor the memory plan drops the whole request to 0 (never an intermediate size) with one `[memory] prefix RAM requested=... effective=0 reason=...` line, keeping snapshots and the disk tier; an explicit positive sub-block request is refused |
| `--prefix-store-dir DIR` | off | `O_DIRECT` disk spill tier for the prefix store (must live on an `O_DIRECT`-capable filesystem, e.g. NVMe): spills evicted/idle prefixes to disk with zero OS page-cache footprint, allocates a **4 × 64 MiB pinned staging ring** in RAM (4 × 4 MiB when the disk budget is below 512 MiB; `--prefix-cache-gb 0` is disk-only), and survives restarts of the same build (model/KV/drafter fingerprint **and** its numerics identity; see "Prefix store") |
| `--prefix-store-gb G` | 64 | byte budget in GiB for `--prefix-store-dir` (disk capacity is not RAM) |
| `--prefix-store-ttl S` | 604800 | TTL in seconds for disk prefix entries (7 days; 0 disables expiry) |
| `--prefix-store-trust-build` | off | development only: restore disk entries written by another kernel build or numerics epoch, and tag what this process writes so no normal run ever restores it; outputs can differ from a cold run. Needs `--prefix-store-dir` |
| `--prefix-store-prune` | | remove this model's disk entries from other builds and every entry of an older store layout, which are otherwise kept outside the budget; needs `--prefix-store-dir` and the directory to itself (refused while another tenyak process has it open) |
| `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, `--frequency-penalty`, `--repetition-penalty` | `generation_config.json` | sampling defaults for requests that omit them |
| `--reasoning-effort L` | the model's (`high`) | `xhigh`, `high`, `low` or `off`, for chat requests that do not say |
| `--no-preserve-thinking` | | drop earlier assistant turns' reasoning from the prompt |
| `--no-vision` / `--vision` | on when the checkpoint has a tower | build the vision tower |
| `--vision-max-patches N` | 4096 (NemoChonk: 12100, its largest image) | patches the tower allocates for; a larger image or frame pair is scaled down to fit |
| `--no-video` | | refuse video parts even with the tower built |
| `--video-fps X`, `--video-max-frames N`, `--video-frame-tokens N` | 2, 768, 768 | frame sampling and the per-frame-pair token cap |
| `--no-remote-media` | | do not fetch `http(s)` media URLs |
| `--allowed-local-media-path DIR` | none | serve `file://` URLs and absolute paths under `DIR` |
| `--media-max-mb N` | 1024 | largest media file accepted |
| `--logprobs-mode M` | `raw` | `raw` or `processed`: which distribution sampled-token logprobs describe (see "Logprobs") |

The engine is built **on its own thread**, so the process comes up only once the
weights are mapped; the first token also pays the cold weight stream.

### Endpoints

* `GET /health` — `{status, model, max_queue, active_requests,
  running_requests, waiting_requests, waiting_choices, steps, rows, failed_requests,
  kv_cache: {pooled, dtype, budget_bytes, used_bytes, running_bytes, preemptions,
  evictions, unfit}, prefix_cache: {enabled, hits, misses, cached_tokens,
  prompt_tokens, copies, copied_tokens, waits, store: {enabled, budget_bytes,
  used_bytes, entries, points, hits, hit_tokens, saves, evictions, superseded,
  skipped, disk: {enabled, budget_bytes, used_bytes, entries, points, writes,
  hits, hit_tokens, evictions, expired, corrupt, skipped}}}}` (`store`: the
  prefix store, `--prefix-cache-gb` / `--prefix-store-dir`; its hits and
  tokens are included in `hits` / `cached_tokens`, and `disk` tracks the
  `O_DIRECT` spill tier) (`kv_cache` counts only with
  `--kv-cache-gb`: bytes backed, of which by running requests;
  `unfit`: requests ended `length` because the budget cannot hold them) (`active` = running + waiting; `waiting_choices`:
  choices of `n > 1` requests waiting for a slot, not in `waiting_requests`;
  `copies`: hits whose
  state was copied from another slot, included in `hits`; `waits`: requests
  that waited for a running prefill to reach a cache point they share).
  `status` is `ok` (200), or `draining` with a 503 once a shutdown has begun
* `GET /metrics` — Prometheus text format, vLLM's metric names (see "Timings
  and metrics")
* `GET /v1/models`
* `POST /v1/chat/completions` — streaming (SSE) and non-streaming; image and
  video content parts (`image_url` / `video_url`, or HF's `image` / `video`)
  as base64 data URLs, `http(s)` URLs (fetched with `curl`) or allowed local
  files
* `POST /v1/completions` — a string prompt, an array of token ids, or a list
  of either (one choice per prompt, `index` in order; not with `stream`)
* `POST /tokenize`, `POST /detokenize` (also under `/v1/`) — vLLM's shapes
  (see "Tokenize")
* `POST /v1/messages`, `POST /v1/messages/count_tokens` — Anthropic's
  Messages API; `POST /v1/responses` — OpenAI's Responses API, stateless
  plus `previous_response_id` (see "Anthropic Messages and OpenAI Responses")

Honoured: `temperature`, `top_p`, `top_k` (`-1` or `0` = off), `min_p`,
`max_tokens` / `max_completion_tokens`, `min_tokens`, `stop` (string or
array; matched on the text, so it can fire inside a token, and the response
ends where it starts, streamed or not), `stop_token_ids`, `include_stop_str_in_output`, `seed`,
`presence_penalty`, `frequency_penalty`, `repetition_penalty` (or
`repeat_penalty`), `stream`, `stream_options.include_usage`, `tools`,
`tool_choice` (`none`, `auto`, `required`, a named function),
`parallel_tool_calls`, `response_format` (`text`, `json_object`,
`json_schema`; see "Structured outputs"), `logprobs`, `top_logprobs`,
`prompt_logprobs`, `echo`, `logit_bias` (see "Logprobs"), `n` (see
"Several choices"), `model`.  Filters apply in vLLM's order: penalties, temperature, then
`min_p` and `top_k`, then `top_p` over what is left.

Thinking: `reasoning_effort` (`xhigh`, `high`, `low`, `off`; `none`,
`minimal`, `medium` map to the nearest), `enable_thinking` and
`preserve_thinking`, either at the top level or in `chat_template_kwargs`
(which wins), or as `reasoning: {"effort": ...}`.  With thinking on the
response carries `reasoning_content`; with it off, everything is `content`.
Tool calls come back as `tool_calls` with `finish_reason: "tool_calls"`; a
stream holds back the text from `<tool_call>` on and sends the parsed calls as
one delta at the end.  Both OpenAI streaming endpoints send an SSE
`: keep-alive` comment after 10 s without output, including while a tool call
is held back or the prompt is still prefilling; `/v1/messages` sends its
`ping` and `/v1/responses` the same comment on the same 10 s schedule.

Video: `mm_processor_kwargs: {"fps": X}` or `{"num_frames": N}`, or the same
keys on the content part.  Frames are decoded with `ffmpeg`, sampled and resized
exactly as transformers' `Qwen3VLVideoProcessor` does (with qwen-vl-utils'
per-frame pixel cap), and each frame pair goes into the prompt as
`<t seconds><|vision_start|>…<|vision_end|>`, as the checkpoint's processor
writes it.  `videoproccheck` holds this to the checkpoint's own output, bit
for bit.

`usage` (and the streamed usage chunk with `stream_options.include_usage`)
carries `prompt_tokens_details.cached_tokens`: the prompt tokens the prefix
cache reused.  Every response also carries llama.cpp's `timings` (below).

Refused with a 400 rather than silently ignored, because they change the
output: `n` outside 1..16, `best_of` other than `n`, more than 20 logprobs, `top_logprobs` without `logprobs:
true`, a `logit_bias` id outside the vocabulary or bias outside [-100, 100],
`max_tokens: 0` without `echo` or `prompt_logprobs`, a
`response_format` type other than `text` / `json_object` / `json_schema`, a
schema the grammar compiler cannot handle, `suffix`, `ignore_eos:
true`, `mm_processor_kwargs.do_sample_frames: false`, a `max_tokens` above
`--max-max-tokens`, and a prompt that fills `--max-len` or leaves fewer than
64 tokens of room for an over-budget `max_tokens` (`context_length_exceeded`;
when at least 64 tokens remain, `max_tokens` is clamped to the remaining room
and finishes with `finish_reason: "length"`).  Their no-op values are accepted.

### Anthropic Messages and OpenAI Responses

Both are translated into a chat completions request and go through the same
path (`Api::submit_chat`): the chat template (and its prefix-cache
boundaries), the sampler, the grammar and the tool-call parser.  Only the
request and response shapes are new.  `--api-key` is accepted as
`x-api-key` or `Authorization: Bearer`; any `model` name is accepted (the
response reports `--model-id`).  `--max-queue`, `--request-timeout`, the
graceful shutdown, CORS, `/metrics` and `timings` apply as on the chat
endpoint, each answering in its API's own shape (below).

**`/v1/messages`** (and `/v1/messages/count_tokens`, which answers
`{"input_tokens": N}` for the prompt the same fields would build):

| Anthropic | mapped to |
|---|---|
| `system` (string or text blocks, joined with a blank line) | a system message |
| a `system` turn inside `messages` (Claude Code sends these) | a system message in place |
| `text`, `image` blocks (`base64` or `url` source) | text and `image_url` parts |
| assistant `thinking` blocks / `tool_use` blocks | the turn's reasoning / tool calls (`input` as arguments) |
| `tool_result` blocks (string, or text and image blocks) | tool messages, in order, before the rest of that user turn |
| `max_tokens` (required), `stop_sequences`, `temperature`, `top_p`, `top_k` | the same; the chat endpoint's extensions (`min_p`, `seed`, `min_tokens`, the penalties, `logit_bias`) are accepted too |
| `thinking: {"type": "disabled"}` | effort `off` |
| `thinking: {"type": "enabled", "budget_tokens": B}` | effort `low` (B < 4096), `high` (B < 16384), else `xhigh`; the budget itself is not a cap (`max_tokens` is) |
| `thinking: {"type": "adaptive"}` | thinking on at the server's level |
| `output_config.effort` (`low`, `medium`, `high`, `max`) | effort `low`, `high`, `high`, `xhigh` (wins over the budget) |
| no `thinking` | the server's default: **the model thinks** (Anthropic's API would not); send `disabled` to turn it off |
| custom tools (`name`, `description`, `input_schema`, `strict`) | function tools |
| a tool with `defer_loading: true`; a `tool_reference` block (tool search's result) | left out of the tool list; the deferred tool's definition as text in that turn |
| `tool_choice` `auto` / `any` / `tool` / `none`, `disable_parallel_tool_use` | `auto` / `required` / a named function / `none`, `parallel_tool_calls: false` (`any` and `tool` are enforced by the grammar) |
| `output_config.format` / `output_format` `json_schema` | `response_format` `json_schema` (enforced) |

The response is a `message` with `thinking` (signature `""`), `text` and
`tool_use` (`id` `toolu_…`) blocks; `stop_reason` is `end_turn`,
`max_tokens`, `stop_sequence` (with `stop_sequence` naming the string) or
`tool_use`.  `usage.input_tokens` excludes what the prefix cache reused,
which is `cache_read_input_tokens` (Anthropic's split; their sum is the
prompt); `cache_creation_input_tokens` is 0.  Streamed: `message_start`
(usage as known then), `ping`, per block `content_block_start`,
`content_block_delta` (`text_delta`, `thinking_delta`, then a
`signature_delta` with `""` before a thinking block closes; a tool call is one
`input_json_delta` with the whole arguments, sent when the call has been
parsed at the end), `content_block_stop`, then `message_delta` (stop reason,
final `usage`, `timings`) and `message_stop`.  A `ping` follows every 10 s of
silence (a long prefill).  Errors are `{"type": "error", "error": {"type",
"message"}}` with the type from the status (`invalid_request_error`,
`authentication_error`, `not_found_error`, `rate_limit_error` for the 429,
`overloaded_error` for a 503, `timeout_error` for the 504, `api_error`);
mid-stream, a timeout, a failure or a shutdown past the grace ends the stream
with an `error` event (`timeout_error`, `api_error`, `overloaded_error`)
instead of `message_stop`.  Refused (400): server and Anthropic-defined tools
(`web_search_…`, `bash_…`, …), `document` and other block types, a final
assistant message (prefill), `mcp_servers`.  Ignored: `metadata`,
`cache_control`, `service_tier`, `container`, `context_management`,
`thinking.display`, the signatures sent back.

**`/v1/responses`**:

| Responses | mapped to |
|---|---|
| `input` string, or `message` items (`input_text`, `output_text`, `input_image` by URL / data URL) | messages |
| `reasoning` items (`content` `reasoning_text`, else `summary` text) | the next assistant turn's reasoning |
| `function_call` / `function_call_output` items | the assistant turn's tool calls / tool messages |
| `instructions` | a system message (not carried over by `previous_response_id`, as OpenAI documents) |
| function tools (`strict` only when given), `namespace` groups of them (the model sees `namespace.name`; calls come back with `name` and `namespace` split, as OpenAI writes them), `tool_choice` (`auto`, `none`, `required`, `{"type": "function", "name"}`), `parallel_tool_calls` | the chat endpoint's, enforced the same way |
| `reasoning.effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`) | effort `off`, `low`, `low`, `high`, `high`, `xhigh` |
| `text.format` (`text`, `json_object`, `json_schema`) | `response_format` (enforced) |
| `max_output_tokens`, `temperature`, `top_p` | the same, plus the chat endpoint's extensions (`top_k`, `min_p`, `seed`, `min_tokens`, the penalties, `logit_bias`, `stop`) |
| `previous_response_id` | the stored conversation first: the last `--responses-store` responses (default 64; `store: false` keeps one out) are kept in memory as the messages that led to them plus their own turn; an unknown id (or one from before a restart) is a 400 |

The output items are `reasoning` (the reasoning as its `reasoning_text`
content, and also as its summary when `reasoning.summary` is set: the model
writes no separate summary; `encrypted_content` is null), `message`
(`output_text`) and `function_call` (`call_id` `call_…`).  `status` is
`completed`, or `incomplete` with `incomplete_details.reason:
"max_output_tokens"`.  `usage.input_tokens` includes the cached tokens
(`input_tokens_details.cached_tokens`, OpenAI's split);
`output_tokens_details.reasoning_tokens` counts the reasoning block.
Streamed (each event with `sequence_number`): `response.created`,
`response.in_progress`, per item `response.output_item.added`, then for a
message `response.content_part.added`, `response.output_text.delta`…,
`response.output_text.done`, `response.content_part.done`; for reasoning
the same with `response.reasoning_text.*` (or `response.reasoning_summary_part.*`
and `response.reasoning_summary_text.*` with a summary asked for); for a call
`response.function_call_arguments.delta` (the whole arguments) and `.done`;
then `response.output_item.done`, and `response.completed` (or
`response.incomplete`) with the whole response.  A timeout, a failure or a
shutdown past the grace ends it with `response.failed` (`error.code`
`server_error`, the reason in `message`).  An SSE comment keeps a silent
stream alive every 10 s.  Errors use OpenAI's shape.  Hosted tools
(`web_search*`, `file_search`, `code_interpreter`, `image_generation`,
`computer_use*`, `mcp`, `local_shell`, `tool_search`) are left out: no tool
runs here, so the model is not shown them (Codex sends `web_search`).
Refused (400): `custom` and unknown tool types, `input_file` and `file_id`
images, `item_reference`, `background`, `conversation`, `prompt`
templates.  Ignored: `include`, `metadata` (echoed), `truncation`, `user`,
`service_tier`, `prompt_cache_key`, `top_logprobs`.

`tools/sdk_e2e.py` (real checkpoint; `tools/gpu tools/sdk_e2e.py`) drives
both through the official `anthropic` and `openai` Python SDKs, installed
into `tmp/sdk-venv` on first use: text, two images (base64 and URL), thinking
on and off, tools (a call, its result, the answer; forced with `any` /
`required` / a named tool), each streamed (through the SDKs' own event
accumulators) and not, plus `count_tokens`, stop sequences, `responses.parse`
with a pydantic model and `previous_response_id`.  Last run: 41 checks pass
(anthropic 2.17.0, openai 3.65.0).

Coding agents, checked by hand (a function renamed across two files in a scratch git
repository): Claude Code 2.1.336 with
`ANTHROPIC_BASE_URL=http://host:port ANTHROPIC_AUTH_TOKEN=<key> claude -p … --model
tenyak` made the edits in 9 turns (40 s), and Codex CLI 0.173 with a
`model_providers.<name>` entry (`base_url = "http://host:port/v1"`,
`wire_api = "responses"`, `env_key`) made them, ran the test and reported it
passing (2 min).  Both send large prompts (Claude Code about 19k tokens of
tools and system prompt, Codex about 49k) and ask for `max_tokens` 32000: give
the server `--max-len` 131072 or so.

### Tokenize

`POST /tokenize` counts what a generation request would feed the engine:

* `{"prompt": "text"}` — the tokens `/v1/completions` makes of that text
  (control tokens written in the text stay text, as there).
* `{"messages": [...]}` — the tokens `/v1/chat/completions` makes of that
  conversation, with the same template options: `tools`, `tool_choice`
  (`none` hides the tools), `reasoning_effort`, `enable_thinking`,
  `preserve_thinking`, `chat_template_kwargs`, `reasoning`, and image and
  video parts (fetched, processed and expanded into their placeholder runs,
  so an image costs here what it costs there; `mm_processor_kwargs` too).
  Plus vLLM's `add_generation_prompt` (default `true`; `false` drops the
  assistant prompt). `continue_final_message` and a custom `chat_template`
  are refused (400), as the chat endpoint has neither.
* `add_special_tokens` is accepted and changes nothing: this tokenizer adds
  no BOS or EOS. `return_token_strs: true` adds `token_strs`, each token's
  text (`bytes:\xNN` for one that is not UTF-8 on its own).

The answer is `{"count", "max_model_len", "tokens", "token_strs"}`
(`token_strs` is `null` unless asked for).  `POST /detokenize` takes
`{"tokens": [ids]}` and answers `{"prompt": text}`, control tokens written
out; an id outside the vocabulary is a 400.  Both need the API key when one
is set.  (vLLM checks its key only under `/v1`, `/v2` and a few other
prefixes, so its `/tokenize` is open; here only `/health` and `/metrics` are
open, since a tokenize request can make the server fetch and decode media.)

### Queue, timeouts, shutdown

* **`--max-queue N`.** What is counted is requests waiting for a slot: those
  the engine thread has accepted that do not hold one yet, i.e. `/health`'s
  `waiting_requests` and `vllm:num_requests_waiting`.  A request is refused
  when, counting it, more than `N` would wait beyond the free slots, so with
  `--slots 4 --max-queue 2` the 7th concurrent request gets
  `429 {"error": {"type": "rate_limit_exceeded"}}` with `Retry-After: 1`,
  streamed or not (before any SSE starts).  Requests still being tokenised or
  having their media fetched are not counted.  Refusals are counted in
  `tenyak:request_rejected_total{reason="queue_full"}`; they never reached
  the engine, so they are not in `vllm:request_success_total`.
* **`--request-timeout S`** (fractions allowed) starts when the request is
  admitted to a slot, so prefill and decoding count against it while queue wait
  and media fetching (`--media-timeout`) do not.  A request that waits `W`
  seconds for a slot still gets the full `S` seconds of generation once
  admitted; admission wait is bounded by `--max-queue` (429) and reported via
  `timings.queue_ms` and `/health`'s `max_queue_ms`.  Note that a wall-clock
  timeout bounds a load-dependent number of tokens (fewer tokens per second
  when all slots are busy), whereas `max_tokens` is the load-independent token
  bound; size `--request-timeout` as a generous safety ceiling above
  legitimate multi-stream generations, and set any reverse proxy in front to
  `proxy_buffering off` with a read timeout above it (e.g. nginx's 60 s
  default kills long prefills).  The engine thread checks deadlines once per
  step, cancels the request and frees its slot.  A stream then ends with
  `data: {"error": {"type": "timeout_error", "code": "request_timeout",
  "message": "... (N tokens generated)"}}` and `data: [DONE]` (no trailing
  usage chunk); a non-streamed request gets a `504` with the same error.
  `/metrics` counts it as `vllm:request_success_total{finished_reason="timeout"}`,
  its own label (vLLM has no request timeout; dashboards that sum the counter
  count it).
* **Graceful shutdown.** On the first `SIGTERM` or `SIGINT` the server stops
  taking generation requests (they get `503` with `Retry-After: 5`, counted
  as `tenyak:request_rejected_total{reason="draining"}`), `/health` answers
  `503` with `status: "draining"` so load balancers take it out, and every
  response closes its connection.  The listener stays open so health checks
  get that answer; `/metrics`, `/v1/models` and `/tokenize` still work.
  Requests in flight get `--shutdown-grace` seconds to finish; whatever is
  left is then cancelled: a stream gets a final chunk with `finish_reason:
  "abort"`, `usage` and `timings`, then `[DONE]` (`/v1/messages`: an
  `error` event of type `overloaded_error`; `/v1/responses`:
  `response.failed`); a non-streamed request a `503`.  They count as `finished_reason="abort"`.  The process then exits
  0.  A second signal exits at once (128 + the signal: 130 for SIGINT, 143
  for SIGTERM) without finishing anything.  A signal while the engine is
  still loading exits at once.
* **CORS.** `--cors-origin` lists the origins allowed (`*` for any).  An
  `OPTIONS` preflight is answered `204` without an API key
  (`Access-Control-Allow-Methods: GET, POST, OPTIONS`, the asked-for
  `Access-Control-Allow-Headers`, `Max-Age 600`), or `403` for an origin not
  listed.  Every response to a listed origin, SSE streams and errors
  included, carries `Access-Control-Allow-Origin` (the origin itself, with
  `Vary: Origin`, or `*`) and `Access-Control-Expose-Headers: Retry-After`.
  Without the flag no CORS header is sent and `OPTIONS` is not answered.

### Several choices (`n`)

`n` (1 to 16) on `/v1/chat/completions` and `/v1/completions` prefills the
prompt once and copies the result into `n - 1` more slots: the KV rows, the
pooled indexer keys, the recurrent state, the MTP head's rows and the DFlash2
ring.  Each copy then decodes on its own, with its own sampler, stop
strings, grammar (`response_format`, strict tools), tool-call parsing,
logprobs and `finish_reason`.  With a `seed`, choice `i` samples with
`seed + i`, so it is the response an `n: 1` request with `seed + i` gets
(the same tokens: `forkcheck` holds every logits row to that, bit for bit,
when the prompt is split alike); without one each choice draws its own
random seed.  Greedy choices are identical.  `best_of` is accepted only
equal to `n`: ranking choices is not implemented.

* **Fewer free slots than `n`.** The choices that do not fit wait and start
  from the state at the end of the prompt, saved when it was prefilled, as
  slots free up (in a slot that still holds the prompt's rows, or with the
  rows copied from one that does); they go before other queued requests.
  `n` larger than `--slots` works.  The saved state is held by the request,
  not the prefix cache, so nothing evicts it.
* **Response.** `choices[0..n]`, each with its `index`.  A stream sends a
  role chunk per index, then each choice's deltas as they come, interleaved
  by `index`, and a finish chunk per choice; the last finish chunk carries
  `usage` and `timings`.  `/v1/completions` with a list of prompts gives
  `prompts × n` choices, choice `i` of prompt `p` at index `p * n + i`.
  `echo` and `prompt_logprobs` go on every choice, computed once.
* **Usage and timings.** `usage.prompt_tokens` counts the prompt once,
  `completion_tokens` sums the choices.  In `timings` the prompt fields are
  the prefill's, `predicted_n` and the draft counts are summed, and
  `predicted_ms` runs from the first choice's first token to the last
  token of any choice.
* **`/metrics`.** Each choice is a finished request: it counts in
  `vllm:request_success_total` (with its own `finished_reason`) and in the
  latency and `request_generation_tokens` histograms.  The prompt counts
  once: in `vllm:prompt_tokens_total`, `vllm:request_prompt_tokens` and the
  prefix-cache counters.  `vllm:num_requests_running` counts slots in use.
* **Queue, timeout, hang-up, shutdown.** `--max-queue` and
  `waiting_requests` / `vllm:num_requests_waiting` count the request once;
  its choices waiting for a slot are in `/health`'s `waiting_choices`.  The
  deadline, a client hang-up and a shutdown end every choice: a stream gets
  one timeout error event once all have ended (counting all their tokens),
  or an `abort` finish chunk per choice on shutdown.
* **Not forked.** A prompt with images or video is prefilled once per
  choice (the copy does not carry the image rows' positions).  The Anthropic
  and OpenAI Responses APIs have no `n`.

### Logprobs

* **Chat**: `logprobs: true` and `top_logprobs` (0..20).  The choice carries
  `logprobs: {"content": [{token, logprob, bytes, top_logprobs: [{token,
  logprob, bytes}]}], "refusal": null}`, one entry per generated token
  (reasoning, tool-call and stop tokens included); without the field it is
  `logprobs: null`.  Streamed, each chunk carries the entries of its tokens.
* **Completions**: `logprobs: N` (0..20) gives the legacy shape: `tokens`,
  `token_logprobs`, `top_logprobs` (a `{token: logprob}` dict per position
  holding the `N` most likely and the sampled token, so up to `N + 1`) and
  `text_offset` (characters).  `echo: true` puts the prompt in front of the
  text and, with `logprobs`, its positions in front of the entries (the first
  is `null`).  `max_tokens: 0` is allowed with `echo` or `prompt_logprobs` and
  scores the prompt only (`finish_reason: "length"`).
* **`prompt_logprobs: N`** (vLLM's, chat and completions): `[null, {"<id>":
  {logprob, rank, decoded_token}, ...}, ...]`, the prompt's own token first,
  then the `N` most likely.  Top level on chat, per choice on completions; a
  stream sends it in one chunk once the prompt is scored.
* A token that is not valid UTF-8 on its own is written `bytes:\xNN...`;
  `-inf` (a masked or banned token in processed mode) is written `-9999.0`.

Which distribution: `--logprobs-mode raw` (default, vLLM's `raw_logprobs`)
reports `log_softmax` of the model's logits, before `logit_bias`, penalties,
the grammar mask, the `min_tokens` ban and temperature.  `processed` reports
the distribution after all of those but before `top_k` / `top_p` / `min_p`
truncation.  Prompt logprobs are always raw.  With speculative decoding on,
tokens and logprobs are bit-identical to plain decoding (`logprobcheck`).

`logit_bias: {"<id>": bias}`, bias in [-100, 100], is added to the logits
before the penalties (vLLM's order).  -100 bans the token: it is never
emitted.  An id outside the vocabulary is a 400.

Prompt logprobs run the lm_head over every prompt row, 256 rows per GEMM,
only for requests that ask, and such a request never takes a prefix-cache
hit (the cached rows were never scored); its prompt is still cached for
others.  Cost on the real model: ~100 µs a prompt token, +37-39%
of prefill (`docs/bench/qwen4-35b-a3b.md`).  Sampled-token logprobs cost 1-1.5% of decode.

For lm-eval-harness, `local-completions` with `tokenized_requests=True` works
as is (it sends `{"prompt": [[ids]], "max_tokens": 1, "echo": true,
"logprobs": 1}`); a `prompt` may be a list of prompts (non-streamed), one
choice each.  Measured: `lm_eval --model local-completions --model_args
model=qwen4,base_url=http://127.0.0.1:8097/v1/completions,tokenizer=models/qwen4-35b-a3b,tokenized_requests=True,num_concurrent=4
--tasks arc_easy --limit 200` gives acc 0.815 ± 0.028 (acc_norm 0.795), 799
requests in 105 s.

### Structured outputs

Chat requests only.  A request that asks for one of these gets a grammar, and
every token it samples outside the reasoning block is masked to what the
grammar allows ([llguidance](https://github.com/guidance-ai/llguidance), with
its token tables built from this tokenizer, `src/grammar.rs`):

| request | what the output is held to |
|---|---|
| `response_format: {"type": "json_object"}` | a JSON object |
| `response_format: {"type": "json_schema", "json_schema": {"schema": S}}` | JSON valid against `S` (`strict` is accepted; the schema is enforced either way) |
| `tool_choice: "required"` | one or more tool calls (one with `parallel_tool_calls: false`), each to an offered tool, with arguments following its `parameters` schema |
| `tool_choice: {"type": "function", "function": {"name": N}}` | exactly one call to `N` |
| tools with `"strict": true`, `tool_choice` `auto` | free text and/or calls; a call to a strict tool follows its schema |
| `response_format` together with tools under `auto` | either the JSON content or tool calls |

* **Thinking.** With thinking on, reasoning is not constrained: Qwen4's
  grammar starts after `</think>`, Inkling's admits `<|content_thinking|>`
  messages before the constrained one.  With it off the response has none:
  Qwen4's template has already written `<think></think>`, and Inkling's grammar
  admits no thinking message (its effort-0 prompt alone does not stop it
  reasoning).  Reasoning that runs into `max_tokens` leaves no room for the
  answer (`finish_reason: "length"`), as it would without a grammar.
* **Tool calls** are the chat template's own format (`<tool_call>` /
  `<function=…>` / `<parameter=…>`), which the response parser reads back into
  `tool_calls`.  Parameters come in the schema's order, required ones always,
  optional ones possibly, no others.  A plain string parameter is raw text up
  to the template's `\n</parameter>` (an `enum`/`const` of strings: one of
  those strings); any other parameter, and a string with `pattern`, `format`
  or a length bound, is JSON under its own schema (`$defs` / `definitions` of
  the parameters schema travel with it).  The `parameters` schema itself must
  be an object schema (`anyOf` or `$ref` at its top is refused).  A string
  parameter of a constrained call is returned as the text written, so `42`
  stays `"42"`.
* **JSON schema support** is llguidance's: `type`, `properties`, `required`,
  `additionalProperties`, `enum`, `const`, `anyOf`, `allOf`, `oneOf` (when
  its branches are verifiably disjoint; otherwise a 400),
  in-document `$ref`, `items` / `prefixItems` / `minItems` / `maxItems`,
  numeric bounds, string `pattern` / `format` / length.  An invalid, dangling
  or unsatisfiable schema is a 400 when the request is submitted, never a
  failure mid-generation.  Whitespace between JSON tokens is the model's
  choice; `"x-guidance": {"whitespace_flexible": false}` in the schema forces
  compact JSON.  On Mistral (NemoChonk) a whitespace run between JSON tokens
  is bounded to 64 bytes so a greedy model that wants to continue prose after a
  key cannot stall on whitespace before the required colon; a schema's own
  `x-guidance` overrides this.
* **Speculative decoding** stays exact: the verify offers its rows to the
  sampler in order, and row `i` is only sampled once rows `0..i` committed
  their drafts, so each row is masked with the grammar state after the tokens
  actually committed before it (a draft the grammar forbids is simply
  rejected).  `structcheck` holds MTP and DFlash2 output under a grammar to
  plain decoding under the same grammar.
* **Cost.** The token tables (248k tokens) are built on the first constrained
  request (~0.6 s, once).  Compiling a grammar takes 1-4 ms at submit time.
  Each request with a grammar gets a helper thread that computes the next mask
  while the next forward runs; the rows after the first of a speculative
  verify compute theirs on the spot.  Masks take ~5-50 µs in JSON and ~2 ms
  on a token after a newline inside a raw-text tool parameter.  Decode
  throughput under a JSON schema is within ~2% of unconstrained at 1 and 4
  streams with MTP (`docs/bench/qwen4-35b-a3b.md`).  Requests without a grammar do not touch
  any of it.
  `TENYAK_DEBUG=grammar-trace` logs each constrained request's mask times.

`grammarcheck` (CPU only) feeds valid and corrupted responses through every
kind of grammar on the real tokenizer and checks they are accepted and
rejected where they go wrong.  `tools/serve_e2e.py` runs a schema suite
(nested objects, enums, arrays, `$ref`, `anyOf`; thinking off and on) and the
`tool_choice` forms through the real model and validates every output with
`jsonschema`; `serve_e2e.py --tiny` checks over HTTP that a random 256-token
model's outputs all validate with the mask and none do without it.

### Prefix cache

On by default.  A finished request's state stays in its slot; a request whose
prompt starts with what any slot was fed, idle or busy, resumes from that
state and prefills only the rest.  When the state is in another slot, its KV
rows are copied over (well under a millisecond for 8k tokens): different
conversations that share a system prompt and tool definitions prefill them
once.  A request resumes at

* an idle slot's live end (the next turn of a chat, when the previous reply
  re-tokenises to the ids the model sampled);
* the end of an earlier prompt (a next turn whose reply renders or
  tokenises differently);
* a chat message boundary: the end of the system + tools block, or the start
  of a user message (a regenerated or edited last message).  A boundary is
  kept only `--prefix-min-split` tokens past the previous cache point, since
  each one ends a prefill call (~0.25 s on a miss); ones between the first
  and the last also `--prefix-min-spacing` apart.  `/v1/completions` prompts
  have no boundaries;
* 4 tokens before the end of an earlier prompt of 2048+ tokens, when no
  boundary is that close to the end.

Matching stops at the first image or video placeholder.  The engine's model
is a hybrid whose recurrent state cannot be cut back, which is why only these
points are reusable; `docs/DESIGN.md` §5.1 has the details.  A hit in another
slot goes to the free slot that loses the fewest cached tokens, so a new
conversation is copied into an empty slot rather than over an idle one.  A
request that arrives while another one is still prefilling a prefix they
share waits for it to get there, then copies it.

Memory: the KV of a slot is the cache (no extra memory); the snapshots are
one pool of `--prefix-checkpoints` × `--slots` × the aligned snapshot segment
(~61.6 MiB on Qwen4, ~176.8 MiB on Inkling, +10.3 MiB with DFlash2), printed at
startup. It is charged outside `--kv-cache-gb` too, so lower `--prefix-checkpoints`
with many slots (one checkpoint on 32 slots is 32 segments, not 128).  A full pool evicts a slot's shallow
snapshots first, then ones several slots share (the system block), and only
then a slot's deepest (its prompt end): see `docs/DESIGN.md` §5.1.  With
`--prefix-reply-every` (64) a request that is still generating also keeps a
snapshot of its live end, the newest two per slot, for a next turn that
arrives before it is done.
Each admission logs one line:

```text
[tenyak] prefix: request 7 -> slot 1, prompt 33012 tokens, reused 32710 (live end)
[tenyak] prefix: request 34 -> slot 3, prompt 2695 tokens, reused 2681 (message boundary, copied from busy slot 0)
```

A hit computes exactly what a cold run computes when its prefill is split at
the same points, which is not bit-identical to a cold run of the whole
prompt in other chunks (the same class of difference as `--prefill-chunk`):
with a fixed `seed`, a prompt that resumes from a cached conversation can
sample differently than on a fresh server.

### Prefix store

The prefix cache keeps a conversation warm only while its slot is not taken,
so at most `--slots` conversations stay warm.  `--prefix-cache-gb G` adds a
store of G GiB (allocated at startup, one budget with everything else on this
box's unified memory): an idle slot about to lose its cached state (another
conversation takes it, a hit is copied into it, an `n > 1` choice starts in
it, or `--kv-cache-gb` evicts it) is first copied there, at its actual
length: its KV rows (in the cache's dtype), pooled indexer keys and MTP head
rows, plus a 61.6 MiB copy of the running state for its live end and for
each snapshot it holds (at most `--prefix-checkpoints`; +10.3 MiB each with
DFlash2).  A prompt matches
the store like a slot, and a hit copies the rows and the state back into a
free slot (a few ms for a few hundred MB), with the same exactness as a copy
between slots.  Entries are evicted least recently used first (one
restored at its live end, whose slot now carries it on, before any other).

```bash
tenyak-serve --model models/qwen4-35b-a3b --slots 4 --prefix-cache-gb 4
```

keeps 8 chats of ~4k tokens warm on 4 slots, each later turn reporting its
history as `cached_tokens` (`docs/bench/qwen4-35b-a3b.md`).  A stored 4k-token chat turn
takes ~280 MiB (rows ~92 MiB and three state copies: live end, prompt end,
prompt tail), a 32k one ~910 MiB; the startup log and `memplan
--prefix-cache-gb G` print the estimate.  A stored turn's older entry gives
up its points to it (message boundaries move over, an earlier turn's ends
are let go).  Raising `--slots` (with `--kv-cache-gb`, so slots are cheap) also
keeps more conversations warm, but each slot also takes its 61.6 MiB of
state and `--prefix-checkpoints` snapshots for good, and admits that many
requests at once; the store decouples the two (`docs/DESIGN.md` §5.8).
The RAM arena is not persisted across restarts and is held to the 8 GiB optional
floor: under pressure the plan drops the whole request to 0 with one `[memory]`
auto-off line while keeping snapshots and disk. Adding `--prefix-store-dir DIR`
(with `--prefix-store-gb G`, default 64 GiB, and `--prefix-store-ttl S`, default
7 days) enables an `O_DIRECT` NVMe spill tier behind it — either as write-behind
L2 under `--prefix-cache-gb G` or standalone with `--prefix-cache-gb 0` — and
allocates its 4 × 64 MiB pinned staging ring (4 × 4 MiB under a 512 MiB budget).
Files (`entry-<uid>.tpx`) are written and read strictly with `O_DIRECT` (probed
at startup; `tmpfs` is refused so the n-gram page cache is never evicted),
per-256 KiB chunk checksummed, and tagged with a SHA-256 fingerprint of the
checkpoint (`config.json` and `hf_quant_config.json`; each weight shard's name,
size, safetensors header and first and last 4 KiB), its weight and KV formats,
the store's range and snapshot geometry, and the drafter (MTP, DFlash2 or
DSpark), plus the build's numerics identity (its `KERNEL_ID`, `NUMERICS_EPOCH`,
numerics knobs and cuBLASLt version) and the cuBLASLt picks each entry was
computed with; on restart, matching entries are recovered automatically while
torn, corrupt, or expired files are dropped cleanly.  The tier therefore
survives a restart **of the same build**.  Entries of other builds (and of
older store layouts, whatever model wrote them) are kept on disk but never used, and
sit outside `--prefix-store-gb`; start once with `--prefix-store-prune`, with no
other tenyak process on the directory, to reclaim their space.  Each slot stored
logs a line:

```text
[tenyak] prefix store: slot 2 stored (4214 tokens, 3 resume points); 5 entries, 1104 of 4096 MiB
[tenyak] prefix: request 41 -> slot 2, prompt 4520 tokens, reused 4214 (live end, from the prefix store)
```

### Pooled KV cache

By default each slot reserves its KV for `--max-len` tokens up front (2.9 GiB
a slot at 128k, MTP head included).  `--kv-cache-gb G` instead gives all
slots one budget of G GiB, backed in 2 MiB pages as each sequence grows (the
kernels and CUDA graphs see the same addresses; `docs/DESIGN.md` §5.6).  A
slot then costs its 61.6 MiB of recurrent state plus the KV it uses, so
`--slots` can be far more than `slots × max-len` would fit:

```bash
tenyak-serve --model models/qwen4-35b-a3b --slots 32 --max-len 131072 --kv-cache-gb 8 --prefix-checkpoints 1
```

serves 32 concurrent 4k-token chats in less memory than 4 × 128k takes
dense (`docs/bench/qwen4-35b-a3b.md`).  What changes:

* a request is admitted when its prompt (and its first decode step) fits
  in the budget, counting what running prefills have reserved (idle slots'
  cached prefixes are released for it, least recently used first); until
  then it waits in the queue, slots free or not.  A prompt larger than the
  whole budget is refused (400);
* when running requests cannot all grow, the youngest is preempted: it goes
  back to the head of the queue, and when there is room it re-prefills its
  prompt and what it had generated and carries on (the stream just pauses;
  tokens after the resume are not bit-identical to an uninterrupted run).
  A request that cannot grow even alone ends with `length`;
* `max_len` is rounded up to a multiple of 2048;
* `--kv-slot-floor N` keeps a per-slot floor inside the pooled budget:
  every slot is accounted at least `kv_fresh(N)` bytes, admission needs
  `slot_cap = budget - (slots - 1) × floor` and idle slots below their floor
  are not evicted for budget growth; `memplan --kv-slot-floor N` prints the floor,
  cap and needed budget (`docs/DESIGN.md` §5.6).  The floor guarantees the KV
  **budget**, not live host memory;
* a live-memory guard reads `MemAvailable` once per step: growth that would
  leave under 8 GiB free releases idle slots' cached pages first (any idle
  slot, including one below its KV floor: unmapping returns its full pages to
  `MemAvailable`), and below 1 GiB it preempts the youngest eligible request
  or ends with `length` before mapping; map-ahead only maps above 8 GiB, and
  admission or a fork that would leave under 8 GiB waits and resumes when
  memory recovers (a `TENYAK_CHECK=kv-mem-available-kib` override is
  available for checks);
* the prefix-cache snapshot pool is still `--prefix-checkpoints` × `--slots`
  × the aligned segment (~61.6 MiB on Qwen4, ~176.8 MiB on Inkling, +10.3 MiB
  with DFlash2), outside the budget: lower `--prefix-checkpoints` with many
  slots (one checkpoint saves 3/4 of the pool);
* the budget must fit beside the weights at start-up: it is counted as the
  reachable maximum (`slots × one slot's KV at max_len`, including the MTP or
  DSpark draft bank), clamped to the configured cap, even though pages are
  mapped on demand (idle slots keep their cached prefixes until the room is
  needed, so a busy server fills it).  A budget that does not fit is refused,
  not over-committed; `memplan` prints the same static and live plan.

The startup log prints the budget and how many full-length sequences it
would hold; `/health`'s `kv_cache` and the metrics below show it in use.

### Quantised KV cache

`--kv-cache-dtype fp8` stores the 10 attention layers' K and V (and the MTP
head's) as E4M3 with one fp32 scale per row and head: 528 B per row of
2 heads × 256 instead of 1024, so a token costs 10.9 KiB instead of 20.6 KiB
(the indexer's bf16 keys included) and `--kv-cache-gb` or the reservation
holds 1.89× the tokens.  `--kv-cache-dtype nvfp4` stores them as E2M1 in
16-element blocks with an E4M3 block scale and an fp32 row scale (304 B a
row, 6.6 KiB a token, 3.14×); it is marked experimental because it moves the output more than
bf16's own noise (`docs/bench/qwen4-35b-a3b.md` "Quantised KV cache").  The indexer's
pooled keys stay bf16.  The values are rounded once, when written; prefix
cache hits, `n > 1` forks, the pool and speculative decoding all work on
the stored bytes, so speculation is token-identical to plain decoding under
each format, but output differs from a bf16-KV server's.  `/health` reports
the format as `kv_cache.dtype`.  `memplan --kv-cache-dtype T` plans it.

Inkling-2-Mini accepts `bf16` and `fp8` (it refuses `nvfp4`).  `fp8` quantises
the 8 global-attention visits' K and V (1,056 B a row of 8 heads × 128 instead
of 2,048: 16.5 KiB a token instead of 32) and DSpark's full-attention KV.
The sliding-window rings stay bf16.  See `docs/bench/inkling-2-mini.md`.

### Timings and metrics

**Per request.** Non-streamed responses carry `usage` and `timings`.  A
stream puts both on its last chunk, the one with `finish_reason`, whether or
not the client asked for usage (as llama.cpp does; OpenAI clients ignore the
extra fields); with `stream_options.include_usage` the separate empty-`choices`
usage chunk OpenAI specifies still follows it.  `timings` is llama.cpp's
object, which llama-swap's Activity view reads (input tokens =
`prompt_n + cache_n`, output = `predicted_n`, and the two rates):

| field | meaning |
|---|---|
| `cache_n` | prompt tokens reused from the prefix cache (= `usage.prompt_tokens_details.cached_tokens`) |
| `prompt_n` | prompt tokens prefilled (`usage.prompt_tokens - cache_n`) |
| `prompt_ms`, `prompt_per_token_ms`, `prompt_per_second` | from getting a slot to the first token, and `prompt_n` over it |
| `predicted_n` | generated tokens (= `usage.completion_tokens`) |
| `predicted_ms`, `predicted_per_token_ms`, `predicted_per_second` | from the first token to the last, and `predicted_n` over it (llama.cpp's definition: the first token is counted, its time is in `prompt_ms`) |
| `draft_n`, `draft_n_accepted` | draft tokens verified and accepted by speculative steps (MTP or DFlash2) |
| `draft_rounds` | speculative steps that verified at least one draft: `draft_n / draft_rounds` is what was verified per step, which is what makes `draft_n_accepted / draft_n` comparable between requests (tenyak's addition) |
| `queue_ms` | from the engine thread to a slot (tenyak's addition) |
| `intake_ms` | from the server receiving the request to the engine thread: tokenising, media decoding and waiting for the step in flight (tenyak's addition) |
| `ttft_ms` | from the server receiving the request to the first token (`intake_ms + queue_ms + prompt_ms`) |

`intake_ms + queue_ms + prompt_ms + predicted_ms` is the request's wall time
less the tail after its last token, so a proxy that records only token counts
and rates (llama-swap's Activity store reads `prompt_n`, `cache_n`,
`predicted_n`, the two rates, `prompt_ms + predicted_ms`, `draft_n`,
`draft_n_accepted` and `usage.completion_tokens_details.reasoning_tokens`)
shows the wait for a slot as unattributed time; `/health` has the queue depth
and `max_queue_ms`, the longest wait since start.

`usage` also carries `completion_tokens_details.reasoning_tokens`: the tokens
of the response inside its `<think>` block (`0` when it had none; present on
the non-streamed response, the finish chunk and the `include_usage` chunk, for
chat completions and completions alike).

The clock is read on the engine thread where it already waits for the GPU (a
token is sampled on the host from logits it copied back), so timing adds no
synchronisation.  Each finished request logs one line:

```text
[tenyak] request 25: prompt 3721 (cached 3170), generated 140, queue 0.4 ms, ttft 356.6 ms, prefill 1560 tok/s, decode 42.5 tok/s, drafts 60/79 accepted, stop
```

**Server-wide.** `GET /metrics` is always on and open (it carries no request
content).  Names are vLLM's, so Grafana dashboards and inference gateways
built for vLLM work unchanged; every sample has a `model_name` label (the
`--model-id`).

| metric | type | meaning |
|---|---|---|
| `vllm:num_requests_running`, `vllm:num_requests_waiting` | gauge | requests holding a slot (each choice of an `n > 1` request in its own); queued for one (an `n > 1` request once) |
| `vllm:kv_cache_usage_perc` | gauge | positions held by running requests over `slots × max_len` (0..1, as vLLM); with `--kv-cache-gb`, the budget's bytes held by running requests; an idle slot kept for the prefix cache counts as free |
| `tenyak:kv_cache_cached_perc` | gauge | with `--kv-cache-gb`: the budget's bytes held by idle slots' prefix-cache state, released when room is needed |
| `vllm:num_preemptions_total`, `tenyak:kv_cache_evictions_total` | counter | with `--kv-cache-gb`: running requests preempted (queued again, KV recomputed); idle slots whose pages were released |
| `tenyak:prefix_cache_snapshot_usage_perc` | gauge | prefix-cache snapshots held over `slots × --prefix-checkpoints` (0..1) |
| `tenyak:prefix_cache_copies_total` | counter | prefix-cache hits whose state was copied from another slot (requests; their tokens are in `vllm:prefix_cache_hits_total`) |
| `tenyak:prefix_cache_evictions_total` | counter | snapshots evicted from a full pool to make room for another (`/health` `prefix_cache.evictions`) |
| `tenyak:prefix_cache_reply_snapshots_total`, `tenyak:prefix_cache_reply_hits_total` | counter | reply snapshots taken (`--prefix-reply-every`), and hits (requests) that resumed from one |
| `tenyak:prefix_cache_discards_total`, `tenyak:prefix_cache_lost_tokens_total` | counter | admissions (and pooled-KV evictions) that discarded cached state a slot held for a shallower resume or a miss, which no prefix store kept, and the tokens that went with them |
| `tenyak:prefix_store_hits_total`, `tenyak:prefix_store_hit_tokens_total` | counter | with `--prefix-cache-gb` / `--prefix-store-dir`: hits resumed from the prefix store (RAM + disk, requests), and their tokens (included in `vllm:prefix_cache_hits_total`) |
| `tenyak:prefix_store_saves_total`, `tenyak:prefix_store_evictions_total` | counter | slots copied into the prefix store; RAM arena entries evicted to make room |
| `tenyak:prefix_store_usage_perc`, `tenyak:prefix_store_entries` | gauge | the RAM arena's bytes held over its size (0..1); RAM prefixes held |
| `tenyak:prefix_store_disk_hits_total`, `tenyak:prefix_store_disk_hit_tokens_total` | counter | with `--prefix-store-dir`: hits restored from the `O_DIRECT` disk tier (requests), and their tokens (included in `tenyak:prefix_store_hits_total`) |
| `tenyak:prefix_store_disk_writes_total`, `tenyak:prefix_store_disk_evictions_total`, `tenyak:prefix_store_disk_corrupt_total` | counter | entries written to the disk tier; evicted by `--prefix-store-gb`; dropped due to torn/corrupt checksum |
| `tenyak:prefix_store_disk_usage_perc`, `tenyak:prefix_store_disk_entries` | gauge | disk tier bytes held over `--prefix-store-gb` (0..1); entries on disk |
| `vllm:prompt_tokens_total` | counter | prompt tokens, cached ones included, counted when a request's prefill is done |
| `vllm:generation_tokens_total` | counter | generated tokens |
| `vllm:request_success_total{finished_reason}` | counter | finished requests: `stop`, `length`, `abort` (client went away, or cancelled by a shutdown), `error` (a step failed), `timeout` (`--request-timeout`) |
| `tenyak:request_rejected_total{reason}` | counter | requests turned away before the engine took them: `queue_full` (429), `draining` (503) |
| `vllm:spec_decode_num_drafts_total`, `..._num_draft_tokens_total`, `..._num_accepted_tokens_total` | counter | draft proposals (one per request per speculative step with a draft), draft tokens verified, accepted |
| `tenyak:graph_steps_total{outcome}` | counter | target-model device passes by how they ran: `hit` (a cached CUDA graph replayed), `capture` (captured, then replayed), `capture_failed` (capture failed, ran eagerly), `eager_miss` (graphable, not cached: first sighting, capture deferred until the weights are resident and the coded copy has packed, or a key whose capture failed), `ungraphable` (more rows than `TENYAK_CHECK=graph-max-t`, images, trace/profile modes). Speculative drafter passes are not counted |
| `tenyak:graph_cache_flushes_total`, `tenyak:graph_cache_evicted_total`, `tenyak:graph_cache_invalidated_total` | counter | whole-cache flushes at the 64-graph limit, and the graphs they dropped; graphs dropped because a buffer they address was reallocated (vision, image rotary pool, speculative record or snapshot buffers, a drafter change) |
| `tenyak:graph_cache_entries` | gauge | CUDA graphs held |
| `vllm:prefix_cache_queries_total`, `vllm:prefix_cache_hits_total` | counter | prompt tokens looked up in the prefix cache, and reused (tokens, as vLLM counts) |
| `vllm:time_to_first_token_seconds` | histogram | arrival to first token |
| `vllm:inter_token_latency_seconds` (also as `vllm:time_per_output_token_seconds`, vLLM's older name) | histogram | between a request's successive token-emitting steps; a speculative step's tokens arrive together, as in vLLM |
| `vllm:e2e_request_latency_seconds`, `vllm:request_queue_time_seconds`, `vllm:request_prefill_time_seconds`, `vllm:request_decode_time_seconds` | histogram | arrival to last token; waiting for a slot; slot to first token; first to last token |
| `vllm:request_prompt_tokens`, `vllm:request_generation_tokens` | histogram | per finished request (1-2-5 buckets up to `--max-len`) |

Buckets are vLLM's.  The text is written by hand (`src/metrics.rs`, atomics,
no dependency); `promtool check metrics` accepts it apart from its lint
against `:` in names, which vLLM's names carry.  `tools/serve_e2e.py` (real
checkpoint) and `tools/serve_e2e.py --tiny` (part of `tools/gate fast`) check
the exposition strictly, run `promtool` when it is on `PATH` or in
`tmp/promtool/`, and hold every counter's change to the sum over the
responses that caused it.

### Threading

One thread owns the `Scheduler`, the `Engine` and the GPU — it builds them, so
the CUDA context never crosses a thread boundary and the engine (which holds raw
pointers and is not `Send`) never has to.  HTTP threads tokenise, hand a request
over on an mpsc channel and read events back from that request's own channel;
they never touch the engine.  A streaming response polls its socket every 50 ms
while it waits, so a client that hangs up cancels its request instead of leaving
the GPU generating for nobody.

### Against the tiny oracle model

`tools/oracle/tiny-model-stacked` has no tokenizer of its own and a 256-wide
vocabulary that the real Qwen4 tokenizer's ids do not fit, so:

```bash
tools/gpu ./target/release/tenyak-serve \
  --model tools/oracle/tiny-model-stacked --tokenizer tools/oracle/tiny-qwen4-tokenizer \
  --slots 2 --max-len 256 --row-budget 32 --prefill-chunk 16 \
  --listen 127.0.0.1:8099 --default-max-tokens 8 --max-max-tokens 64
```

That tokenizer has no control tokens
([tools/oracle/README.md](../../tools/oracle/README.md) says why), so the chat
template's `<|im_start|>` and friends come out as ordinary ASCII, every id stays
inside the embedding table, and the control-token paths are covered instead by
`src/stop.rs`'s tests against the real tokenizer.

`tools/serve_e2e.py --tiny` (part of `tools/gate fast`; `tools/run-serve-check.sh`
runs it under the GPU lease) drives the whole surface over HTTP on
`tools/oracle/tiny-model-mtp`: every endpoint and the ways each must fail,
streaming, keep-alive, a client hanging up mid-stream (the engine stops
stepping), timings and `/metrics`, structured outputs and logprobs, `n > 1`
(each choice equal to the `n: 1` request with `seed + i`, one more choice
than slots, streams by index, usage and `/metrics` counting the prompt once,
a grammar per choice; on a server of its own a hang-up, the deadline and
`SIGTERM` ending every choice), then
servers of their own for `/tokenize` (counts equal to the chat and
completions endpoints' `prompt_tokens` under tools and thinking options),
`--max-queue` (a 429 while `/health` and `/metrics` show the queue full;
control: without it the same requests queue), `--request-timeout` (a stream
ends with the error event, a non-streamed request with a 504, the slot comes
back; a request queued longer than `--request-timeout` is not timed out in the
queue and gets its full generation budget once admitted; control:
without it the request runs on), `SIGTERM` with three requests in flight (one
finishes, a stream ends with `finish_reason: "abort"` and `[DONE]` at the
grace, a non-streamed one gets 503, new ones 503, `/health` draining, exit 0;
control: a second signal cuts the stream, exit 130), and CORS (preflights,
headers on SSE, 401, 404 and 429 answers, none for an unlisted origin or
without the flag).  `/v1/messages` and `/v1/responses` are checked there
too: their event sequences, `usage` against `count_tokens` / `/tokenize` and
the prefix cache, streamed text equal to non-streamed, stop sequences,
`previous_response_id`, `text.format`, refusals in each API's error shape,
and their 429, timeout and shutdown answers.  Every stream (all four APIs)
is checked to send the text the stop matcher held back when the response
ended (a stop-string prefix: `logit_bias` forces `A`s, `stop: ["AB"]`).

`servecheck` covers what a transcript cannot reach — the scheduler's own new API:

```bash
tools/gpu ./target/release/servecheck tools/oracle/tiny-model-stacked
```

It checks that a hook sampling greedily reproduces the scheduler's own greedy
tokens (and that a deliberately wrong hook does not), that `on_token` can stop a
request, that `cancel` reports `FinishReason::Cancelled` and frees the slot, that
a queued request can be cancelled before admission, that images without a vision
tower and over-long prompts are refused, that per-request draft counts
(`RequestHooks::on_spec`) add up to the scheduler's totals over single- and
multi-sequence speculative steps (with speculation off as the control; skipped
on a checkpoint without an MTP head), and that `schedcheck`/`batchcheck`
still pass alongside it.

## Sampler

Per-token cost on a `vocab_size = 248320` row, measured by
`./target/release/samplerbench` (single thread, no GPU):

| path | µs/token |
|---|---|
| greedy | 57 |
| `top_k = 50` | 113 |
| `top_k = 200` | 131 |
| `top_k = 1024` | 329 |
| `top_k = 0`, `top_p = 1` (the full softmax, no sort) | 260 |
| `top_k = 0`, `top_p = 0.9` (exact nucleus, no sort) | 930 |
| `top_k = 0`, `min_p = 0.05` (peaked row / flat row) | 860 / 1 200 |
| `top_k = 20`, `top_p = 0.95`, `min_p = 0.05` (the model card's `top_k`) | 114 |
| the three penalties, 4096 distinct tokens | 14 |
| reference: full sort of `(logit, index)` | 11 400 |

`temperature = 1, top_p = 1, top_k = 0` — the OpenAI default — is the 260 µs
path: one `max` pass, one vectorised `exp` pass that also fills a scratch
buffer and sums it in f64, then a two-level CDF walk.  Nothing is sorted.

The `top_p < 1, top_k = 0` path costs ~1 ms because an exact nucleus over 248k
candidates with no top-k bound fundamentally needs a pass in *value* space: it
bins the exponentiated row into 256 equal-width probability bins, takes every
bin below the boundary, and sorts only the boundary bin's members.  A full sort
would be 11.4 ms.  (A bare `sort_unstable` of the f32 column measures 3.4 ms;
the index tiebreak a correct nucleus needs is what makes the pair sort cost
11.4 ms.)

## The image seam

`src/images.rs` defines:

```rust
pub trait ImageProcessor: Send + Sync {
    fn process(&self, image: &ImageRequest) -> Result<ImageInput, ImageError>;
}
```

`ImageRequest` is the base64-decoded file bytes plus the media type from the
data URL; `ImageInput` is the engine's pre-processed `pixel_values` in
`(channel, temporal, patch_h, patch_w)` order plus the `(t, h, w)` patch grid.
With `--vision` the server picks the checkpoint's processor: `QwenImageProcessor`
(`preprocessor_config.json` pixel bounds, patch/merge sizes, mean/std),
`InklingImageProcessor` (`Inkling2ImageProcessor`), or `NemoChonkImageProcessor`
(Mistral Common's resize, CLIP normalisation and patch packing, with the
`vision_encoder` geometry from `params.json`). Servers sniff the
bytes rather than trusting the media type, decode PNG or JPEG
(`tenyak_engine::imageproc` / `tenyak_engine::jpeg`), apply EXIF orientation
(JPEG `APP1`, PNG `eXIf`),
refuse anything over Pillow's 178,956,970-pixel bomb limit before allocating
(and a PNG whose deflate stream inflates past what the image needs), decode one
image at a time, and resize and normalise exactly like upstream's processor: `pixel_values` are
bit-identical to HF's on Qwen4 and Inkling (the JPEG decoder is a port of
libjpeg-turbo, bit-exact against Pillow on 223 files including progressive,
restart-marker, grayscale, every chroma subsampling and every EXIF orientation)
and to Mistral Common's fixtures on NemoChonk. GIF, WebP and anything else are
refused with a 400. Without `--vision` it is `NoImageProcessor`, which answers
`ImageError::NotConfigured`; the server turns that into a 501.

Another processor can be plugged in by implementing the trait (or wrapping a
closure in `FnImageProcessor`) and passing it to `Api::new` in
`src/bin/tenyak-serve.rs`. Nothing else moves: the server decodes the data URL,
calls the processor, expands each image placeholder into its merged patch
tokens (for Mistral, row-wise `[IMG]` cells with `[IMG_BREAK]`/`[IMG_END]`
terminators), and hands the images to `Scheduler::submit_with` in prompt order.
The engine re-derives the merged token count and rejects a mismatch, so a wrong
grid fails loudly instead of mis-splicing.

## What is not here

* GIF and WebP images are refused.
* No `best_of` ranking (`best_of` must equal `n`); structured output on chat completions, `/v1/messages` and
  `/v1/responses` only (not `/v1/completions`), and no regex / Lark grammars or
  structural tags in requests.
* No chunked *request* bodies, no TLS, no HTTP/2 — this is a local server.
