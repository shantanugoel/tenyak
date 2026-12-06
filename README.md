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

Qwen4-35B-A3B, BF16, DGX Spark. Decode is one stream unless it says otherwise:

| | |
|---|---|
| decode (plain), 8k / 32k / 64k / 128k context | **31.3 / 31.1 / 30.4 / 29.5 tok/s** |
| decode, 4 concurrent streams, 8k / 32k / 64k / 128k context | **72.9 / 82.2 / 72.9 / 71.6 tok/s** total (18–20 tok/s per stream) |
| decode with the built-in MTP head (server default) | **42.6 tok/s** (mean over 7 chat prompts) |
| decode with the DFlash2 drafter (optional) | **52.8 tok/s** mean: prose ~46, code 67, math 77 |
| 2 / 4 concurrent chat streams: plain → MTP → DFlash2 | **48.8 → 64.8 → 76.3** / **67.9 → 81.5 → 87.8 tok/s** total |
| prefill, 8k / 32k / 64k / 128k context | **5,404 / 5,543 / 5,347 / 4,981 tok/s** |
| next chat turn, prefix cache (server default), 8k / 32k / 64k history | **0.30 / 0.33 / 0.30 s** to first token (1.6 / 6.0 / 13.1 s without) |
| a new conversation sharing a 4k / 16k / 64k system prompt with another slot's | **0.32 s** to first token (0.93 / 3.3 / 13.3 s without) |
| `n: 4` on a 16k prompt (one prefill, forked) | **2.92 s** to all four first tokens (n=1: 2.89 s; four requests: 11.6 s) |
| cold start to all 67.7 GiB of weights resident | **9.7 s** (first reply to a short prompt: 3.7 s) |
| warm start with `tenyak-hold` running | **1.6 s** |

**Qwen4-35B-A3B-FP8** on the same box (the gate's runs; [`docs/BENCH.md`](docs/BENCH.md#fp8-checkpoint)):

| | BF16 | FP8 |
|---|---|---|
| resident weights / n-gram table in page cache | 67.7 / 38.1 GiB | **37.0 / 19.1 GiB** |
| decode (plain), 8k / 64k context | 32.1 / 33.0 ms/token | **27.6 / 28.6 ms/token** (36.2 / 35.0 tok/s) |
| 1 stream, chat: plain → MTP → DFlash2 | 31.6 → 42.7 → 46.7 tok/s | **36.8 → 51.9 → 64.0 tok/s** |
| 4 concurrent chat streams: plain → MTP → DFlash2 | 68.2 → 77.4 → 81.2 tok/s total | **92.7 → 103.4 → 103.5 tok/s** total |
| prefill, 8k context | 5,385 tok/s | 5,512 tok/s |
| cold start to fully resident / warm start (holder) | 8.1 / 1.5 s | **5.1 / 1.1 s** |

FP8 weights are used as `bf16(q × scale)`, the value transformers'
`Fp8Dequantize` gives them, with BF16 activations: the FP8 expert kernels are
bit-identical to the BF16 kernels run on the dequantised weights. On raw text
the FP8 model's next-token argmax agrees with the BF16 model's at 91.1% of
positions and its mean NLL is within 0.007, next to 92.7% and 0.005 for BF16
against itself at a different prefill chunk size.

Speculative decoding (MTP, DFlash2) is exact: output is token-for-token
identical to plain decoding. It works with any number of concurrent requests:
each step verifies every stream's drafts in one batched forward, and a cost
model decides how many draft rows each stream gets.

## Run it

You need a DGX Spark (or another GB10 box) with CUDA 13, Rust ≥ 1.88
(`rustup`), and ~120 GB of free disk (~60 GB for the FP8 checkpoint).

```bash
git clone https://github.com/shantanugoel/tenyak && cd tenyak
cargo build --release

pip install -U huggingface_hub
hf download Qwen/Qwen4-35B-A3B --local-dir models/qwen4-35b-a3b

./target/release/tenyak-serve --model models/qwen4-35b-a3b --listen 127.0.0.1:8080
```

For the FP8 checkpoint (55 GiB to download, 37 GiB resident) download it and
point `--model` at it instead; the format is read from the checkpoint:

```bash
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir models/qwen4-35b-a3b-fp8
./target/release/tenyak-serve --model models/qwen4-35b-a3b-fp8 --listen 127.0.0.1:8080
```

Then talk to it like any OpenAI endpoint:

```bash
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"stream":false}'
```

It serves `/v1/chat/completions` (streaming and not), `/v1/completions`,
`/v1/models`, `/health` and a Prometheus `/metrics` with vLLM's metric names.

**Faster decode (optional).** Download the
[DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
(0.74 GiB) and point the server at it:

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/dflash2
TENYAK_DFLASH=models/dflash2 ./target/release/tenyak-serve --model models/qwen4-35b-a3b
```

**Instant restarts (optional).** Keep the weights resident in a holder process;
any server started afterwards maps them in under a second. The holder uses
67.7 GiB while it runs (37.0 GiB for the FP8 checkpoint).

```bash
./target/release/tenyak-hold models/qwen4-35b-a3b &
```

**Images and video.** The vision tower is built by default (`--no-vision`
skips it and saves ~1 GB). Send OpenAI `image_url` / `video_url` content parts
(or HF-style `{"type": "image" | "video", ...}`) as base64 data URLs, `http(s)`
URLs, or local files under `--allowed-local-media-path DIR`:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"}},
    {"type": "text", "text": "What happens in this video?"}]}]}'
```

Images are PNG or JPEG. Video is anything `ffmpeg` decodes (it must be on
`PATH`; without it video parts are refused and everything else works). Frames
are sampled at 2 fps (4 to 768 frames) and each frame pair costs at most 768
tokens; `mm_processor_kwargs: {"fps": 1}` or `{"num_frames": 16}` (also
accepted on the content part) changes the sampling, and `--video-fps`,
`--video-max-frames` and `--video-frame-tokens` change the defaults. Both
processors match the checkpoint's own (transformers) `pixel_values` bit for
bit, including frame decoding, sampling and the per-frame timestamps; M-RoPE
positions match HF's, and MTP / DFlash2 speculation keeps working after them.

**Sampling and thinking.** A request that omits a parameter gets the
checkpoint's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20),
which suits thinking mode. Supported: `temperature`, `top_p`, `top_k` (`-1` =
off), `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`
(or `repeat_penalty`), `seed`, `min_tokens`, `stop`, `stop_token_ids`,
`max_tokens`, `tools` (streamed tool calls too) and `tool_choice: "none"`.
Thinking is on by default; turn it off or change the effort with
`"chat_template_kwargs": {"enable_thinking": false}` or
`{"reasoning_effort": "xhigh" | "high" | "low" | "off"}` (also accepted at the
top level, and OpenAI's `none`/`minimal`/`medium`). Earlier turns' reasoning is
kept (`preserve_thinking`, default on). For non-thinking use the model card
suggests `temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5`; server
flags set any of these as the default, e.g.

```bash
./target/release/tenyak-serve --model models/qwen4-35b-a3b --reasoning-effort off \
    --temperature 0.7 --top-p 0.8 --presence-penalty 1.5
```

Useful flags: `--slots N` (concurrent requests, default 4), `--max-len N`
(context per request, default 131072; 2.6 GiB of state per slot at that
length; `--kv-cache-gb G` shares one G GiB KV budget between the slots
instead, e.g. 32 slots of 4k chats in 8 GiB), `--api-key KEY` (or
`TENYAK_API_KEY`). Without `max_tokens` a
response may run to the end of the context. `tenyak-serve --help` lists the
rest.

## More

- [`docs/DEVELOPING.md`](docs/DEVELOPING.md): build details, the correctness suite, benchmarking, source layout
- [`docs/DESIGN.md`](docs/DESIGN.md): architecture
- [`docs/BENCH.md`](docs/BENCH.md): every measurement and how it was taken
- [`docs/BACKLOG.md`](docs/BACKLOG.md): what's left, and what didn't work

## License

MIT, see [`LICENSE`](LICENSE).
