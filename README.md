<p align="center"><img src="assets/banner.jpg" alt="tenyak" width="880"></p>

An ultra fast inference engine for **NVIDIA DGX Spark** (GB10): Rust plus hand-written CUDA kernels, and an OpenAI-compatible server.

*tenyak = **ten**sor **yak**-shaving: building an entire inference engine just
to run models the way I want on my own machine.*

## Supported models

| model | weights | notes |
|---|---|---|
| [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | BF16, no quantisation | text, images, video; built-in MTP head; optional [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter |
| [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | FP8 E4M3 routed experts and n-gram table (128×128 block scales), the rest BF16 | everything the BF16 model has; 37.0 GiB resident instead of 67.7, decode 15–37% faster depending on drafter and concurrency |

More models will follow.

## Performance

Qwen4-35B-A3B on a DGX Spark (GB10), measured on `v0.7.0` under `tools/gpu --exclusive`
([`docs/BENCH.md`](docs/BENCH.md) has every command, spread, and long-context profile):

### Core throughput & footprint

| metric (config) | BF16 | FP8 |
|---|---|---|
| **1-stream decode** (prose, `plain → MTP k=2 → DFlash2`) | 31.9 → 43.7 → 47.2 tok/s *(48.5 w/ FP8 drafter)* | **36.8 → 56.7 → 64.4 tok/s** *(**67.3** w/ FP8 drafter)* |
| **1-stream code, built-in MTP** (`1207` head, `k=2` / best `k`) | 50.7 / **55.8** tok/s (`k=3`) | **67.9 / 72.3** tok/s (`k=4`) |
| **4-stream decode** (chat, `plain → MTP → DFlash2`) | 68.4 → 76.4 → 82.4 tok/s total | **92.6 → 101.9 → 105.6 tok/s** total |
| **Long-context 1-stream decode** (plain, `8k → 64k → 128k → 256k`) | 31.3 → 30.3 → 29.2 → 27.9 tok/s | **36.2 → 35.0 → 33.6 → 31.8 tok/s** |
| **32-stream pooled KV** (`--kv-cache-gb 8`, 4k chats, 6.74 GiB peak) | 108.1 tok/s total | **133.9 tok/s** total |
| **Prefill** (`8k / 64k` context) | 5,335 / 5,265 tok/s | **5,419** / 5,201 tok/s |
| **Resident weights** (+ page-cache n-gram table) | 67.7 GiB (+ 38.2 GiB) | **37.0 GiB** (+ 19.1 GiB) |
| **Boot** (cold fully resident / warm `tenyak-hold` first token) | 8.19 s / 0.84 s | **5.26 s / 0.67 s** |

### Real-world serving (prefix cache, `O_DIRECT` NVMe disk store & fork)

| serving scenario (TTFT incl. +256 new tokens on turn 2) | BF16 | FP8 | cold (no cache) |
|---|---|---|---|
| **Next chat turn, in-slot** (`8k / 32k / 64k`) | 0.30 / 0.34 / 0.30 s | **0.21 / 0.23 / 0.21 s** | 1.6 / 6.6 / 13.4 s |
| **Next turn, RAM prefix store** (`4k / 8k / 32k / 64k`, 6 convs / 4 slots) | 0.30 / 0.33 / 0.36 / 0.36 s | **0.22 / 0.23 / 0.26 / 0.27 s** | 0.9 / 1.7 / 6.5 / 13.3 s |
| **Next turn, `O_DIRECT` NVMe disk store** (0 GiB RAM, `4k / 8k / 32k / 64k`) | 0.36 / 0.40 / 0.52 / 0.69 s | **0.28 / 0.31 / 0.42 / 0.59 s** | 0.9 / 1.7 / 6.5 / 13.3 s (**22.6×** at 64k) |
| **Shared system prompt** (`16k / 64k`, copied across slots) | 0.33 / 0.32 s | **0.24 / 0.24 s** | 3.3 / 13.4 s |
| **`n: 4` fork** (`4k / 16k` prompt, all 4 first tokens) | 0.90 / 2.96 s | **0.82** / 2.99 s | 2.8 / 11.9 s (4 separate reqs) |
| **Decode alongside a 31k prefill** (`TENYAK_DECODE_STEPS=2`, default) | 8.4 tok/s *(2.5 in v0.4)* | — | — |

### Recommended presets

- **Solo interactive fastest (~67 tok/s prose, ~72 tok/s code):** FP8 checkpoint + `TENYAK_DFLASH=models/dflash2 TENYAK_DFLASH_FP8=1` (or built-in `1207` MTP head with `TENYAK_SPEC_K=4` for code, zero extra drafter).
- **Daily multi-agent / coding server (~106 tok/s @ 4 slots, 512k ctx on FP8, survives restarts):** FP8 checkpoint + `TENYAK_DFLASH=models/dflash2` + `--slots 4 --max-len 524288 --prefix-store-dir ~/.cache/tenyak/prefix-store --prefix-store-gb 128` (0 GiB RAM store arena; `mincore` 0 page-cache pages). *(BF16 fits 4×128k with BF16 KV, or 4×512k with `--kv-cache-dtype fp8`.)*
- **High-concurrency shared server (~134 tok/s @ 32 slots):** FP8 checkpoint + `--slots 32 --max-len 131072 --kv-cache-gb 8 --prefix-checkpoints 1`.
- **Unquantised reference:** BF16 checkpoint (`models/qwen4-35b-a3b`).

Speculative decoding (MTP, DFlash2) is exact: output is token-for-token
identical to plain decoding, for any number of concurrent requests. The FP8
checkpoint's expert kernels are bit-identical to the BF16 ones run on the
dequantised weights (and measure 1.23× BF16's own chunk-size noise floor on the
KLD gate).

## Run it

You need a DGX Spark (or another GB10 box) with CUDA 13, Rust ≥ 1.88
(`rustup`), and ~120 GB of free disk (~60 GB for the FP8 checkpoint).
Prebuilt binaries are on the [releases](https://github.com/shantanugoel/tenyak/releases) page.

```bash
git clone https://github.com/shantanugoel/tenyak && cd tenyak
cargo build --release

pip install -U huggingface_hub
hf download Qwen/Qwen4-35B-A3B --local-dir models/qwen4-35b-a3b    # or Qwen/Qwen4-35B-A3B-FP8

./target/release/tenyak-serve --model models/qwen4-35b-a3b --listen 127.0.0.1:8080
```

Then talk to it like any OpenAI endpoint:

```bash
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}]}'
```

**Faster decode (optional):** download the
[DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
(0.74 GiB) and set `TENYAK_DFLASH=models/dflash2`.

**Instant restarts (optional):** `./target/release/tenyak-hold models/qwen4-35b-a3b &`
keeps the weights resident (67.7 GiB, 37.0 for FP8); any server started
afterwards maps them in about a second.

## What it serves

- **APIs:** OpenAI Chat Completions, Completions and Responses, Anthropic
  Messages (Claude Code and Codex CLI work against it), `/v1/models`,
  `/tokenize`, `/health`, and Prometheus `/metrics` with vLLM's names.
- **Inputs:** text, images (PNG, JPEG) and video (via `ffmpeg`) as data URLs,
  `http(s)` URLs or allowed local files; processed bit-identically to the
  checkpoint's own processors.
- **Outputs:** streaming, tool calls, thinking controls, structured outputs
  (`response_format` JSON schema, enforced `tool_choice`), `logprobs` and
  prompt logprobs (lm-eval-harness works), `logit_bias`, `n > 1`, and
  llama.cpp-style per-request `timings` (plus `draft_rounds`, `intake_ms`,
  `queue_ms` and `ttft_ms`), with the reasoning tokens in
  `usage.completion_tokens_details.reasoning_tokens`.
- **Memory:** prefix caching across turns, conversations and slots, with an
  optional RAM store (`--prefix-cache-gb`) and strict `O_DIRECT` NVMe disk
  spill tier (`--prefix-store-dir`, zero page-cache footprint, survives
  restarts); shared KV budget (`--kv-cache-gb`) for many concurrent requests;
  fp8 / nvfp4 KV cache.
- **Operations:** API key, CORS, bounded queue, request timeouts, graceful
  shutdown.

A request that omits a sampling parameter gets the checkpoint's
`generation_config.json` (temperature 1.0, top_p 0.95, top_k 20), which suits
thinking mode; thinking is on by default
(`"chat_template_kwargs": {"enable_thinking": false}` turns it off).

**Options:** [`docs/CONFIG.md`](docs/CONFIG.md) lists them all, with recipes
for many users, long contexts and coding agents.

## More

- [`docs/CONFIG.md`](docs/CONFIG.md): every server option
- [`crates/tenyak-serve/README.md`](crates/tenyak-serve/README.md): the serving surface in depth
- [`docs/DEVELOPING.md`](docs/DEVELOPING.md): build details, the correctness suite, benchmarking, source layout
- [`docs/DESIGN.md`](docs/DESIGN.md): architecture
- [`docs/BENCH.md`](docs/BENCH.md): every measurement and how it was taken
- [`docs/BACKLOG.md`](docs/BACKLOG.md): what's left, and what didn't work

## License

MIT, see [`LICENSE`](LICENSE).
