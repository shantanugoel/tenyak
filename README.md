<p align="center"><img src="assets/banner.jpg" alt="tenyak" width="880"></p>

An ultra fast inference engine for **NVIDIA DGX Spark** (GB10): Rust plus hand-written CUDA kernels, and an OpenAI-compatible server.

*tenyak = **ten**sor **yak**-shaving: building an entire inference engine just
to run models the way I want on my own machine.*

## Supported models

| model | weights | notes |
|---|---|---|
| [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | BF16, no quantisation | text; built-in MTP head; optional [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter |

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
| cold start to all 67.7 GiB of weights resident | **9.7 s** (first reply to a short prompt: 3.7 s) |
| warm start with `tenyak-hold` running | **1.6 s** |

Speculative decoding (MTP, DFlash2) is exact: output is token-for-token
identical to plain decoding. It works with any number of concurrent requests:
each step verifies every stream's drafts in one batched forward, and a cost
model decides how many draft rows each stream gets.

## Run it

You need a DGX Spark (or another GB10 box) with CUDA 13, Rust ≥ 1.88
(`rustup`), and ~120 GB of free disk.

```bash
git clone https://github.com/shantanugoel/tenyak && cd tenyak
cargo build --release

pip install -U huggingface_hub
hf download Qwen/Qwen4-35B-A3B --local-dir models/qwen4-35b-a3b

./target/release/tenyak-serve --model models/qwen4-35b-a3b --listen 127.0.0.1:8080
```

Then talk to it like any OpenAI endpoint:

```bash
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"stream":false}'
```

It serves `/v1/chat/completions` (streaming and not), `/v1/completions`,
`/v1/models` and `/health`.

**Faster decode (optional).** Download the
[DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
(0.74 GiB) and point the server at it:

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/dflash2
TENYAK_DFLASH=models/dflash2 ./target/release/tenyak-serve --model models/qwen4-35b-a3b
```

**Instant restarts (optional).** Keep the weights resident in a holder process;
any server started afterwards maps them in under a second. The holder uses
67.7 GiB while it runs.

```bash
./target/release/tenyak-hold models/qwen4-35b-a3b &
```

**Images (optional).** Add `--vision` and send PNG or JPEG images as OpenAI
`image_url` parts with base64 data URLs:

```bash
./target/release/tenyak-serve --model models/qwen4-35b-a3b --vision
```

The image processor matches upstream's `pixel_values` bit for bit, M-RoPE
positions match HF's, and MTP / DFlash2 speculation keeps working after an
image. Video is not supported.

Useful flags: `--slots N` (concurrent requests, default 4) and `--max-len N`
(context per request, default 8192). `tenyak-serve --help` lists the rest.

## More

- [`docs/DEVELOPING.md`](docs/DEVELOPING.md): build details, the correctness suite, benchmarking, source layout
- [`docs/DESIGN.md`](docs/DESIGN.md): architecture
- [`docs/BENCH.md`](docs/BENCH.md): every measurement and how it was taken
- [`docs/BACKLOG.md`](docs/BACKLOG.md): what's left, and what didn't work

## License

MIT, see [`LICENSE`](LICENSE).
