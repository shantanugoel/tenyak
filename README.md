<p align="center"><img src="assets/banner.jpg" alt="tenyak" width="880"></p>

An ultra fast inference engine for **NVIDIA DGX Spark** (GB10): Rust plus hand-written CUDA kernels, and an OpenAI-compatible server.

*tenyak = **ten**sor **yak**-shaving: building an entire inference engine just
to run models the way I want on my own machine.*

## Supported models

| model | weights | notes |
|---|---|---|
| [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | BF16, no quantisation | text, images, video; built-in MTP head; optional [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter |
| [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | FP8 E4M3 routed experts and n-gram table, the rest BF16 | everything the BF16 model has, with 37.0 GiB resident instead of 67.7; the fastest Qwen4 option |
| [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | NVFP4 and MXFP8, as shipped (18.8 GiB) | text and images; looped-core hybrid trunk on native `sm_121a` block-scaled MMA kernels; built-in DSpark MTP drafter |

## Performance

These numbers are for a daily multi-agent coding server on one DGX Spark: 4
slots, with the prefix cache on. Every row was measured under
`tools/gpu --exclusive`.

| | Qwen4-35B-A3B FP8 | Qwen4-35B-A3B BF16 | Inkling-2-Mini |
|---|---:|---:|---:|
| max context per slot, 4 slots, bf16 KV | 704k | 320k | 512k |
| max context per slot, 4 slots, fp8 KV | 1M | 576k | 896k |
| memory headroom at that max (MemAvailable, minimum during the run), bf16 / fp8 KV | 9.7 / 22.8 GiB | 11.1 / 9.86 GiB | 12.9 / 12.9 GiB |
| cold boot, every weight on the device | 5.2 s | 8.1 s | 2.9 s |
| 1-stream decode, best drafter | **72.2 tok/s** | 51.5 tok/s | 42.0 tok/s |
| 4-stream decode, total | 110.8 tok/s | 84.9 tok/s | **132.9 tok/s** |
| prefill, 8k / 64k | 5,519 / 5,227 tok/s | 5,427 / 5,299 tok/s | 3,494 / 2,790 tok/s |
| next-turn TTFT, cached, about 64k history | **0.21 s** (cold: 13.3 s) | 0.30 s (cold: 13.4 s) | 0.47 s (cold: 29.6 s) |

The context rows are the largest multiple of 64k per slot that ran on the real machine with at least
8 GiB of `MemAvailable` to spare ([how it was verified](docs/bench/README.md#verified-maximum-context)). The decode and TTFT rows
were measured earlier, at the preset contexts below (FP8 512k, BF16 128k, Inkling 384k), and not re-measured at these maxima.

The best drafter is DFlash2 for Qwen4 and the built-in DSpark MTP head for
Inkling. On code (pre-#60, before coded dense weights), Qwen4 FP8 reaches 72
tok/s with its own MTP head and 91 tok/s with the FP8 DFlash2 drafter.

Speculative decoding is exact: every decoding request's output is
token-for-token identical to plain decoding, at any number of concurrent
requests. The one exception is a request that is still prefilling while others
decode: its prefill chunks are capped while a decoder is live, so a decoder
that finishes sooner under speculation lifts that cap at another offset and
the prefilling request's own output may differ — as it already may without
speculation, since the cap depends on arrival timing either way (the comment on
decode-only steps in [`scheduler/mod.rs`](crates/tenyak-engine/src/scheduler/mod.rs)).

[`docs/bench/`](docs/bench/README.md) has the per-model detail: long context,
32-stream pooled KV, the RAM and NVMe prefix store, KV quantisation, boot, and
how each number was taken.

### Recommended presets

- **Daily multi-agent coding server, Qwen4:** FP8 checkpoint with the DFlash2
  drafter in `models/dflash2` (found next to the model; or `--drafter-dir DIR`),
  plus `--slots 4 --max-len 524288 --prefix-store-dir ~/.cache/tenyak/prefix-store
  --prefix-store-gb 128`. The prefix store lives on NVMe (it keeps only a 4 × 64 MiB
  pinned staging ring in RAM, 4 × 4 MiB under a 512 MiB budget; disk capacity is not RAM)
  and survives restarts of the same build. `--prefix-cache-gb` is optional RAM: the memory
  plan drops it as a whole to 0 below the 8 GiB free floor, keeping snapshots and disk
  ([method](docs/bench/README.md#verified-maximum-context)). That leaves plenty of room: the FP8 checkpoint was verified up to
  4 × 704k with bf16 KV (9.7 GiB free at the minimum; full speed needs about 116 GiB free), or 4 × 1M with
  `--kv-cache-dtype fp8` (22.8 GiB free). The BF16 checkpoint fits 4 × 320k
  (11.1 GiB free), or 4 × 576k with `--kv-cache-dtype fp8` (9.86 GiB free). The 640k config remains
  published and still boots, but it may run without coded weights below about 117 GiB free.
- **Daily server, Inkling-2-Mini:** `--slots 4 --max-len 393216` with the same
  prefix-store flags. DSpark speculation is on by default. This leaves about
  31 GiB free. Verified maxima: 4 × 512k with bf16 KV (12.9 GiB free), or
  4 × 896k with `--kv-cache-dtype fp8` (12.9 GiB free). Past those the
  headroom is thin, and a configuration that does not fit is refused at startup (Qwen4 too;
  the one memory plan's provisional 3.25 GiB startup allowance and 8 GiB optional floor are in
  [docs/bench/README.md](docs/bench/README.md#verified-maximum-context)). Under the 3.25 GiB reserve,
  Inkling fp8 1M with the disk tier, vision, or both, Qwen BF16/fp8 768k with MTP, and bare
  Qwen FP8/bf16 768k with MTP need more than 115 GiB free and refuse there; the recommended
  contexts above still boot at 110 GiB.
- **Solo, fastest:** Qwen4 FP8 with the DFlash2 drafter and
  `TENYAK_DFLASH_FP8=1`, for about 67 tok/s on prose and 91 on code. Both
  numbers predate the coded weights (#60) and were not re-measured, so they do
  not compare with the 72.2 tok/s in the table above.
- **Many users:** Qwen4 FP8 with `--slots 32 --max-len 131072 --kv-cache-gb 8
  --prefix-checkpoints 1`, for about 134 tok/s in total. Snapshots are charged
  separately from the KV budget as slots × checkpoints × the aligned snapshot size
  (dropping from 4 to 1 checkpoint saves 3/4 of that pool).

## Run it

You need a DGX Spark (or another GB10 box) with CUDA 13, Rust ≥ 1.88
(`rustup`), `python3` (the build uses it with the toolkit's `cuobjdump` to
stamp the kernel identity), and free disk for the checkpoint: about 120 GB for
Qwen4 BF16, 60 GB for FP8, or 20 GB for Inkling-2-Mini.
Prebuilt binaries are on the [releases](https://github.com/shantanugoel/tenyak/releases) page.

```bash
git clone https://github.com/shantanugoel/tenyak && cd tenyak
cargo build --release

pip install -U huggingface_hub
hf download Qwen/Qwen4-35B-A3B --local-dir models/qwen4-35b-a3b    # or Qwen/Qwen4-35B-A3B-FP8
# or: hf download thinkingmachines/Inkling-2-Mini --local-dir models/inkling-2-mini

./target/release/tenyak-serve --model models/qwen4-35b-a3b --listen 127.0.0.1:8080
```

Then talk to it like any OpenAI endpoint:

```bash
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}]}'
```

**Faster Qwen4 decode (optional):** download the
[DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
(0.74 GiB) into `models/dflash2`
(`hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/dflash2`).
`tenyak-serve` finds a `dflash2` directory inside or next to `--model` by
itself, `--drafter-dir DIR` points somewhere else, and `--drafter off|mtp`
overrides; [`docs/CONFIG.md`](docs/CONFIG.md#speculative-decoding) has the
full search order.

**Instant restarts (optional):** `./target/release/tenyak-hold models/qwen4-35b-a3b &`
keeps the weights resident (67.7 GiB, 37.0 for FP8, 19.0 for Inkling-2-Mini).
Any server started afterwards maps them instead of reading the disk.

## What it serves

- **APIs:** OpenAI Chat Completions, Completions and Responses, Anthropic
  Messages (Claude Code and Codex CLI work against it), `/v1/models`,
  `/tokenize`, `/health`, and Prometheus `/metrics` with vLLM's names.
- **Inputs:** text, images (PNG, JPEG) and, on Qwen4, video (via `ffmpeg`) as data URLs,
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
  restarts of the same build); shared KV budget (`--kv-cache-gb`) for many
  concurrent requests;
  fp8 / nvfp4 KV cache.
- **Operations:** API key, CORS, bounded queue, request timeouts, graceful
  shutdown.

A request that omits a sampling parameter gets the checkpoint's
`generation_config.json`. For Qwen4 that is temperature 1.0, top_p 0.95 and
top_k 20, which suits thinking mode. Thinking is on by default;
`"chat_template_kwargs": {"enable_thinking": false}` turns it off.

**Options:** [`docs/CONFIG.md`](docs/CONFIG.md) lists them all, with recipes
for many users, long contexts and coding agents.

## More

- [`docs/CONFIG.md`](docs/CONFIG.md): every server option
- [`crates/tenyak-serve/README.md`](crates/tenyak-serve/README.md): the serving surface in depth
- [`docs/DEVELOPING.md`](docs/DEVELOPING.md): start here to contribute: build, GPU rules, the gate, benchmarking, source layout
- [`docs/DESIGN.md`](docs/DESIGN.md): architecture
- [`docs/bench/`](docs/bench/README.md): measurements per model, and how each was taken
- [GitHub issues](https://github.com/shantanugoel/tenyak/issues): what's left
- [`docs/research/`](docs/research/README.md): what was tried, and what didn't work

## License

MIT, see [`LICENSE`](LICENSE).
