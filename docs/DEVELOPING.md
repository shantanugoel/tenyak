# Developing tenyak

Build details, the correctness suite, serving flags, measurement and the
source layout. Read `docs/WORKING.md` before changing kernels.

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
| `schedcheck` real `--spec-only` (+ `TENYAK_DFLASH`) | one- and multi-sequence speculation identical to plain decoding, greedy and sampled |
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

## Serve (all flags)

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
Speculative decoding with the checkpoint's MTP head is on by default, for one
request or several (`TENYAK_SPEC_K=0` turns it off, `TENYAK_SPEC_MULTI=0` keeps
it to one request); every committed token is still chosen by the request's own
sampler, so the output is unchanged. With several requests decoding, one verify
carries all of them: `TENYAK_SPEC_ROWS` caps its rows (default and maximum 16,
the row-invariant range), `TENYAK_SPEC_COST=A,B` sets the planner's step cost
model, `TENYAK_SPEC_MTP_K` the MTP drafts per stream, and `TENYAK_SPEC_TRACE=1`
logs every step's plan and acceptance.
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

# concurrent requests through the scheduler; --save/--cmp check exactness
TENYAK_SPEC_K=0 ./target/release/multibench models/qwen4-35b-a3b \
  --prompts tmp/chat/write.ids,tmp/chat/code.ids --decode 256 --save tmp/multi/plain
./target/release/multibench models/qwen4-35b-a3b \
  --prompts tmp/chat/write.ids,tmp/chat/code.ids --decode 256 --cmp tmp/multi/plain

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
