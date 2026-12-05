# tenyak-serve

Sampler, generate loop and an OpenAI-compatible HTTP server for `tenyak-engine`.

```text
crates/tenyak-serve
├── src/sampler.rs    one logits row in, one token id out
├── src/images.rs     the seam an image processor drops into
├── src/stop.rs       incremental detokenisation + stop detection
├── src/generate.rs   one request's state, as scheduler hooks
├── src/worker.rs     the thread that owns the Scheduler
├── src/http.rs       a hand-rolled HTTP/1.1 server
├── src/api.rs        the OpenAI request/response shapes
└── src/bin/          tenyak-serve, samplerbench, mktinytok
```

## Build

```bash
export PATH=/usr/local/cuda-13.0/bin:$PATH
export TENYAK_KERNEL_DIR=$PWD/kernels
export TENYAK_KERNEL_FILES=tenyak_shim.cu,tenyak_ops.cu,tenyak_ple.cu,tenyak_gdn.cu,tenyak_qsa.cu,tenyak_qsa_tc.cu,tenyak_hc.cu,tenyak_moe.cu,tenyak_vision.cu,tenyak_nvfp4.cu
cargo build --release -p tenyak-serve
cargo test  --release -p tenyak-serve     # 14 unit + 14 sampler integration tests
```

## Run

```bash
./target/release/tenyak-serve --model models/qwen4-35b-a3b --listen 127.0.0.1:8080
```

| flag | default | meaning |
|---|---|---|
| `--model DIR` | required | checkpoint (weights + `config.json`) |
| `--tokenizer DIR` | `--model` | tokenizer files |
| `--listen ADDR` | `127.0.0.1:8080` | |
| `--model-id NAME` | the directory name | what `/v1/models` reports |
| `--slots N` | 4 | concurrent sequences |
| `--max-len N` | 8192 | context per sequence |
| `--row-budget N` | 8192 | rows one scheduler step may feed |
| `--prefill-chunk N` | 1024 | prompt tokens per sequence per step while other sequences are decoding; with none decoding a prompt gets the whole row budget (every call reads all experts, so bigger prefill calls amortise that) |
| `--vision` | off | build the vision tower and accept PNG/JPEG `image_url` parts |
| `--vision-max-patches N` | 4096 | patches the tower allocates for; a larger image is scaled down to fit |
| `--default-max-tokens N` | 512 | when a request does not say |
| `--max-max-tokens N` | 4096 | above this a request is refused, not clamped |
| `--max-conns N` | 64 | concurrent connections |

The engine is built **on its own thread**, so the process comes up only once the
weights are mapped; the first token also pays the cold weight stream.

### Endpoints

* `GET /health` — `{status, model, active_requests, steps, rows, failed_requests}`
* `GET /v1/models`
* `POST /v1/chat/completions` — streaming (SSE) and non-streaming; OpenAI
  `image_url` content parts with base64 data URLs (PNG or JPEG, with `--vision`)
* `POST /v1/completions` — a string prompt or an array of token ids

Honoured: `temperature`, `top_p`, `top_k`, `max_tokens` /
`max_completion_tokens`, `stop` (string or array), `stop_token_ids`,
`include_stop_str_in_output`, `seed`, `presence_penalty`, `frequency_penalty`,
`repetition_penalty`, `stream`, `stream_options.include_usage`, `tools`,
`reasoning_effort`, `enable_thinking`, `model`.

Refused with a 400 rather than silently ignored, because they change the
output: `n != 1`, `logprobs`, `top_logprobs`, `logit_bias`, `response_format`,
`echo`, `suffix`, and a `max_tokens` above the server's limit.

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
./target/release/mktinytok refdata/tiny-tokenizer
tools/gpu ./target/release/tenyak-serve \
  --model tools/oracle/tiny-model-stacked --tokenizer refdata/tiny-tokenizer \
  --slots 2 --max-len 256 --row-budget 32 --prefill-chunk 16 \
  --listen 127.0.0.1:8099 --default-max-tokens 8 --max-max-tokens 64
```

`mktinytok` writes 256 single-byte ranks and no named specials: `CoreBpe::new`
insists every byte value is a mergeable token and `build_special_tokens` always
puts the reserved slots at `[num_base, num_base + 276)`, so a 256-wide model can
never be given control tokens as single ids.  The chat template's
`<|im_start|>` and friends therefore come out as ordinary ASCII, every id stays
inside the embedding table, and the control-token paths are covered instead by
`src/stop.rs`'s tests against the real tokenizer.

`tools/run-serve-check.sh` drives the whole surface with curl and records the
transcript to `tmp/logs/serve-transcript.log`.

`servecheck` covers what a transcript cannot reach — the scheduler's own new API:

```bash
tools/gpu ./target/release/servecheck tools/oracle/tiny-model-stacked
```

It checks that a hook sampling greedily reproduces the scheduler's own greedy
tokens (and that a deliberately wrong hook does not), that `on_token` can stop a
request, that `cancel` reports `FinishReason::Cancelled` and frees the slot, that
a queued request can be cancelled before admission, that images without a vision
tower and over-long prompts are refused, and that `schedcheck`/`batchcheck`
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
With `--vision` the server uses `QwenImageProcessor`, which reads the
checkpoint's `preprocessor_config.json` (pixel bounds, patch/merge sizes,
mean/std) and caps the pixel budget at `--vision-max-patches`. It sniffs the
bytes rather than trusting the media type, decodes PNG or JPEG
(`tenyak_engine::imageproc` / `tenyak_engine::jpeg`), applies EXIF orientation
(JPEG `APP1`, PNG `eXIf`),
refuses anything over Pillow's 178,956,970-pixel bomb limit before allocating
(and a PNG whose deflate stream inflates past what the image needs), decodes one
image at a time, and resizes and normalises exactly like upstream's processor: `pixel_values` are
bit-identical to HF's (the JPEG decoder is a port of libjpeg-turbo, bit-exact
against Pillow on 223 files including progressive, restart-marker, grayscale,
every chroma subsampling and every EXIF orientation). GIF, WebP and anything
else are refused with a 400. Without `--vision` it is `NoImageProcessor`, which
answers `ImageError::NotConfigured`; the server turns that into a 501.

Another processor can be plugged in by implementing the trait (or wrapping a
closure in `FnImageProcessor`) and passing it to `Api::new` in
`src/bin/tenyak-serve.rs`. Nothing else moves: the server decodes the data URL,
calls the processor, expands the prompt's single `<|image_pad|>` placeholder into one
placeholder per merged patch token, and hands the images to
`Scheduler::submit_with` in prompt order.  The engine re-derives the merged
token count and rejects a mismatch, so a wrong grid fails loudly instead of
mis-splicing.

## What is not here

* No video, and images only as base64 data URLs (no `http(s)` fetching); GIF and
  WebP are refused.
* No `n > 1`, no logprobs, no logit bias, no structured output.
* No chunked *request* bodies, no TLS, no HTTP/2 — this is a local server.
