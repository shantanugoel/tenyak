<p align="center"><img src="assets/banner.jpg" alt="tenyak" width="880"></p>

An ultra fast inference engine for **NVIDIA DGX Spark** (GB10): Rust plus hand-written CUDA kernels, and an OpenAI-compatible server.

*tenyak = **ten**sor **yak**-shaving: building an entire inference engine just
to run models the way I want on my own machine.*

## Supported models

| model | weights | notes |
|---|---|---|
| [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | BF16, no quantisation | text, images, video; built-in MTP head; optional [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter |
| [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | FP8 E4M3 routed experts and n-gram table (128×128 block scales), the rest BF16 | everything the BF16 model has; 37 GiB resident instead of 67.7, decode ~15% faster |

More models will follow.

## Performance

Qwen4-35B-A3B on a DGX Spark, one stream unless it says otherwise
([`docs/BENCH.md`](docs/BENCH.md) has every number and how it was taken):

| | BF16 | FP8 |
|---|---|---|
| decode, plain → MTP → DFlash2 (chat) | 31.6 → 42.7 → 46.7 tok/s | **36.8 → 51.9 → 64.0 tok/s** |
| 4 concurrent chat streams, plain → MTP → DFlash2 | 68.2 → 77.4 → 81.2 tok/s total | **92.7 → 103.4 → 103.5 tok/s** total |
| prefill, 8k context | 5,385 tok/s | 5,512 tok/s |
| resident weights | 67.7 GiB | **37.0 GiB** |
| cold start to fully resident / warm start (`tenyak-hold`) | 8.1 / 1.5 s | **5.1 / 1.1 s** |

| serving | |
|---|---|
| next chat turn (prefix cache), 8k / 32k / 64k of history | **0.30 / 0.33 / 0.30 s** to first token (1.6 / 6.0 / 13.1 s without) |
| new conversation sharing a 16k / 64k system prompt | **0.32 s** to first token (3.3 / 13.3 s without) |
| `n: 4` on a 16k prompt | **2.92 s** to all four first tokens (four requests: 11.6 s) |
| 32 concurrent 4k chats, `--kv-cache-gb 8` | **122 tok/s** total, 6.7 GiB of state at peak (4 slots × 128k reserve 11.6 GiB) |
| decode alongside a 31k prefill (`TENYAK_DECODE_STEPS=2`, the default) | **8.4 tok/s** (2.5 tok/s in v0.4.0) |

Speculative decoding (MTP, DFlash2) is exact: output is token-for-token
identical to plain decoding, for any number of concurrent requests. The FP8
checkpoint's expert kernels are bit-identical to the BF16 ones run on the
dequantised weights.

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
- **Memory:** prefix caching across turns, conversations and slots; an
  optional shared KV budget for many concurrent requests; fp8 / nvfp4 KV cache.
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
