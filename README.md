# tenyak-engine

A custom inference engine for **Qwen/Qwen4-35B-A3B** on a single NVIDIA GB10
(Grace Blackwell, sm_121, CUDA 13.0, aarch64, 20 cores, 121.6 GiB unified
memory, no swap). Rust host + hand-written CUDA kernels, BF16 weights, no weight
quantisation. Correctness is checked against the upstream Hugging Face
implementation, stage by stage rather than only at the logits.

The model is not a conventional MoE transformer: 40 text layers of which 30 are
Gated DeltaNet and 10 are Qwen Sparse Attention with a pooled-key indexer, a
38 GiB hashed n-gram embedding table read 4 KiB per token, 4-stream
hyper-connections, and an MTP head the reference implementation ignores.
`docs/DESIGN.md` has the architecture; `docs/BENCH.md` has the measurements.

## Performance (1 stream, BF16, GB10)

| | |
|---|---|
| decode, 8k / 64k / 128k context | **31.9 / 32.9 / 33.9 ms/token** (floor ~28.3: 6.6 GB of weights per token) |
| decode with the MTP head, k=1 (default), 7 chat prompts | **23.5 ms/token** mean (1.34×) |
| decode with the DFlash2 drafter (`TENYAK_DFLASH`), 7 chat prompts | **18.9 ms/token** mean (1.67×): prose 21.4–21.6, code 15.0, math 13.0 |
| prefill, 16384-token chunks, 8k / 32k / 64k / 128k | **5,404 / 5,543 / 5,347 / 4,981 tok/s** |
| cold process to all 67.7 GiB resident | **9.6–9.7 s** wall (8.1–8.2 s after engine start; disk floor 6.7 s) |
| cold boot, 8-token prompt | **3.67 s** process wall |
| warm boot via `tenyak-hold`, 8-token / 8192-token prompt | **1.61 s / 3.8 s** process wall |

Methods and per-component breakdowns are in `docs/BENCH.md` "Current numbers".

## Build

```bash
export PATH=/usr/local/cuda-13.0/bin:$PATH
export TENYAK_KERNEL_DIR=$PWD/kernels
cargo build --release --workspace
```

`build.rs` compiles every `.cu` in `kernels/`. `TENYAK_KERNEL_FILES=a.cu,b.cu`
pins a subset (for when a kernel elsewhere is half-written); a pinned list
that omits a file another one calls fails at link time. Never point `TENYAK_KERNEL_DIR` at `tmp/kernels-frozen` — it
is stale and predates `ty_vision_silu`.

## Verify

```bash
tools/baseline fast     # tiny-model checks, ~1 min
tools/baseline real     # needs the 67.7 GiB checkpoint, ~3 min
tools/baseline all
```

The bar that must not regress:

| check | result |
|---|---|
| `opstest` | 20 checks, 0 failed |
| `pletest` | all PLE checks passed |
| `stagecheck` | passed |
| `batchcheck` (`TENYAK_MAX_LAYERS=3`) | PASS, 1664 tensors, 3 error paths rejected |
| `schedcheck` (`TENYAK_MAX_LAYERS=3`) | PASS, 7/7 requests |
| `forwardcheck` tiny, un-injected | 68/68 |
| `forwardcheck` real 40-layer, un-injected | 653/653 |
| `mtpcheck` tiny / real | 23/23 each |
| `visioncheck` real 640×480 | 92 stages, 0 skipped, 7 negative controls rejected |
| `visionfwd` real | 300/300 image rows bit-identical, 0 text rows touched |
| `imgproccheck` | 169 checks, 0 failures, 41 negative controls rejected |
| `nvfp4test` | 82 checks |
| `decodecheck` | 414 checks, **3 known failures** |
| `cargo test -p tenyak-tokenizer` | 6/6 + 1 doc-test |

`decodecheck`'s three failures are tiny-magnitude DeltaNet tensors at decode
steps, and it has no two-run flip treatment, so it cannot distinguish a real
kernel error from a router/indexer tie-flip accumulated over steps. They are
`step.7.deltanet.2.core`, `step.7.deltanet.2.norm_out`,
`step.7.deltanet.2.out` — **exactly these three and no more**.  (A fourth,
`step.0.deltanet.2.norm_out`, was cuBLASLt rounding small-m outputs twice; it
passed once the split-K reduction was forced to fp32 — see `ltcheck`.)

## Serve

```bash
tools/gpu ./target/release/tenyak-serve \
  --model models/qwen4-35b-a3b \
  --tokenizer models/qwen4-35b-a3b \
  --model-id qwen4-35b-a3b \
  --slots 4 --max-len 524288 --row-budget 16384 --prefill-chunk 2048 \
  --listen 127.0.0.1:8099
```

For fast restarts, keep the weights resident in a holder process; every engine
that opens the same model directory then maps them over CUDA IPC instead of
reading 67.7 GiB from disk (~0.7 s instead of a cold load):

```bash
tools/gpu ./target/release/tenyak-hold models/qwen4-35b-a3b &
```

The holder takes 67.7 GiB while it runs; kill it by PID to release it.
Speculative decoding with the checkpoint's MTP head is on by default for a
single live request (`TENYAK_SPEC_K=0` turns it off); every committed token is
still chosen by the request's own sampler, so the output is unchanged.
Faster: download `RadixArk/Qwen4-35B-A3B-Dflash2` (0.74 GiB) and set
`TENYAK_DFLASH=<its dir>` — the DFlash2 drafter then replaces the MTP head,
1.24× faster than it on average and still token-for-token identical to plain
decoding.

OpenAI-compatible: `/v1/chat/completions` (SSE streaming and non-streaming),
`/v1/completions`, `/v1/models`, `/health`. A request that omits a sampling
parameter gets the checkpoint's own `generation_config.json` defaults
(`temperature 1.0, top_k 20, top_p 0.95`), not OpenAI's — pure ancestral
sampling over a 248k vocabulary is measurably worse. Flags and the tiny-model
recipe are in `crates/tenyak-serve/README.md`.

The engine is `!Send` (it holds raw CUDA handles), so `tenyak-serve` builds it
inside the worker thread that owns it. The HTTP threads only tokenise and hand
requests over a channel.

## Measure

The box has **one GPU and one memory pool**, and the checkpoint is 67.7 GiB
resident, so two processes cannot both load it and any timing taken beside
another process is worthless. Every GPU command goes through the lease:

```bash
tools/gpu ./target/release/opstest                     # short correctness run
tools/gpu --exclusive ./target/release/ctxbench ...    # benchmark: exclusive
```

```bash
# prefill + decode at a given context, with per-stage attribution
TENYAK_PROFILE=1 TENYAK_GPUPROF=1 TENYAK_WARM=1 tools/gpu --exclusive \
  ./target/release/ctxbench models/qwen4-35b-a3b --slots 1 --len 65536 --chunk 2048 --decode 32 --repeat 2

tools/coldboot 2048 "0 1 2"     # cold start, evicting the page cache inside the lease
tools/longruns 1m 4x512k        # the headline long-context runs
python3 tools/coldcache --report models/qwen4-35b-a3b
```

Read **pass 2** of any `--repeat 2` run: pass 1 includes the cold weight load.
`TENYAK_GPUPROF` synchronises the stream at each stage boundary so the profile
is real GPU time; without it a profile only sees host launch time, and the host
returns from a forward long before the GPU has finished.

## Layout

| path | what |
|---|---|
| `crates/tenyak-cuda` | CUDA bindings, cuBLASLt wrapper, kernel launchers, `nvfp4test` |
| `crates/tenyak-model` | config, safetensors index, the three-tier weight store, n-gram hashing |
| `crates/tenyak-engine` | forward pass, state pool, scheduler, MTP, vision tower, image processor, profiler |
| `crates/tenyak-tokenizer` | tiktoken BPE, Qwen4 special tokens, chat template |
| `crates/tenyak-serve` | sampler, generate loop, OpenAI HTTP server |
| `kernels/` | the CUDA kernels |
| `tools/oracle/` | the Hugging Face correctness oracle and its golden dumpers |
| `tools/refbench/` | llama.cpp reference harness |
| `docs/` | `DESIGN.md` (architecture), `BENCH.md` (measurements), `WORKING.md` (working agreement), `MTP.md`, `BACKLOG.md` |

`docs/WORKING.md` is the thing to read before touching anything: it has the
build commands, the GPU lease rules, the environment traps that have already
cost hours, and the verification discipline.
