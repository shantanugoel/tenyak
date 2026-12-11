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
that omits a file another one calls fails at link time.

## Verify

**Before merging to `main`, run the gate** and merge only on `gate PASS`:

```bash
tools/gate                    # everything, ~42 min, exit 0 = pass
tools/gate fast cpu           # ~3 min while iterating
tools/gate correct exact      # any subset of: fast cpu correct exact perf
```

| stage | what must hold |
|---|---|
| `fast` | the tiny-model suite below (including `forwardcheck` on the per-expert `tools/oracle/tiny-model`, and `prefixcheck` and `forkcheck` on `tiny-model-mtp`), `decodecheck` with exactly its 3 known failures, `moefp8check` (FP8 expert kernels bitwise equal to the BF16 kernels on dequantised weights), `kvqcheck` (fp8 / nvfp4 KV rows written bit-exact, attention on them bit-identical to the bf16 kernels on the dequantised cache; controls), `schedcheck`, `prefixcheck` (plain and pooled), `forkcheck` (plain and pooled) and `kvpoolcheck` on `tiny-model-mtp` under `TENYAK_KV_DTYPE` fp8 and nvfp4, unit tests, `logprobcheck` on `tiny-model-mtp` (below), `serve_e2e.py --tiny` (response `timings` and `/metrics` over HTTP on `tiny-model-mtp`: strict format check, `promtool` when present, metric deltas equal the responses' sums; 4 chats sharing a system prompt sent at once, each after the first reporting it as cached; `json_schema` outputs of the random tiny model all validate, and without the mask none do; bad schemas refused; logprobs, echo, `prompt_logprobs`, an lm-eval-harness loglikelihood request and `logit_bias` over HTTP; the basic surface and its refusals, keep-alive, a mid-stream hang-up; `/tokenize` counts equal to the endpoints' `prompt_tokens`; `--max-queue` 429s, `--request-timeout` (stream error event, 504, queue wait excluded from generation budget), graceful `SIGTERM` with requests in flight (clean `abort` chunk + `[DONE]`, 503s, exit 0) and CORS, each with a control; `n > 1` (each choice equal to the `n: 1` request with `seed + i`, more choices than slots, streams by index, the prompt counted once in usage and `/metrics`; hang-up, deadline and `SIGTERM` end every choice); `/v1/messages` and `/v1/responses`: event sequences, usage against `count_tokens` / `/tokenize` and the prefix cache, stop sequences, `previous_response_id`, `text.format`, refusals, 429 / timeout / shutdown in each API's shape; every stream (all four APIs) sends the text the stop matcher held back at the end; the prefix store: 4 chats round robin on 2 slots with `--prefix-cache-gb`, every later turn cached at least to its previous prompt, `/health` and `/metrics` store counters agreeing, and the control without the store reusing nothing) |
| `cpu` | `imgproccheck`, `jpegcheck` (bit-identical to Pillow), a decoder fuzz under an 8 GB cap, `videoproccheck` (bit-identical to the checkpoint's video processor), `grammarcheck` (structured-output grammars on the real tokenizer: valid responses accepted, corrupted ones rejected at the token where they go wrong, invalid schemas refused) |
| `correct` | real checkpoint: `forwardcheck`, `mtpcheck`, `graphcheck`, `servecheck`, `schedcheck --spec-only` with MTP and DFlash2, `structcheck` with MTP and DFlash2 (requests under a grammar: speculative output == plain output, every output valid; control: verify rows masked from the step's starting state differ), `logprobcheck` with MTP (prompt logprobs against HF) and DFlash2 (`--spec-only`), `prefixcheck` (prefix-cache hits, in place and copied from another slot, bit-identical to cold runs split alike; copying from a decoding slot changes nothing; resumes from the prefix store likewise, 8 conversations on 4 slots; MTP and DFlash2 after hits == plain), `forkcheck` (`n > 1`: every choice bit-identical to its own request split alike, at once, after waiting for a slot and with copied rows; MTP and DFlash2 == plain; two negative controls), `visioncheck`, `visionfwd`, `mmcheck` against HF bf16 (greedy identical, mean \|Δlogit\| ≤ 0.55), `mmcheck --spec` with MTP and DFlash2; per KV format (fp8, nvfp4): `nllcheck` against bf16 KV (essay, 6144 positions, the last 256 decoded) with the `fp8` stage's bound against bf16's chunk-size floor, and `multibench` 2 streams MTP and DFlash2 == plain under that format |
| `exact` | `multibench` at 4, 2 and 1 streams: MTP and DFlash2 output identical to plain output of the same build, and plain output identical to the saved reference |
| `fp8` | the FP8 checkpoint `models/qwen4-35b-a3b-fp8` (in the default run when present, else skipped with a note): `storecheck`, `nllcheck` against BF16 next to BF16's chunk-size noise floor (argmax agreement at most 3 points below the floor's, mean-NLL shift at most twice the floor's or 0.01), `multibench` speculation == plain and plain == `bench/ref/fp8_multi-*` |
| `inkling` | Inkling-2-Mini `models/inkling-2-mini` (in the default run when present, else skipped with a note): `multibench` at 4 and 1 streams on prompts tokenized with Inkling's own tokenizer (`tenyak_engine::benchprompt`), DSpark output == plain and plain == `bench/ref/inkling_multi-*` |
| `perf` | 8k and 64k prefill tok/s and decode ms/token, multibench tok/s, cold first token, cold fully resident, warm (holder) first token, against `bench/baseline.json`; with the `fp8` stage also the `fp8_*` metrics (8k, multibench, cold, warm); with the `inkling` stage also the `inkling_*` metrics (8k and 64k, multibench plain / DSpark, cold, warm) |

A metric outside its tolerance (prefill 2.5%, decode 2%, multibench 3%, cold
12%, warm 15%, all a few times the measured run-to-run noise) is not failed on
the spot: the gate builds the base commit (`--base REF`, default the commit the
baseline was recorded at) in `tmp/gate/base` and measures both builds
alternately, twice each, and fails only if the new build is slower than the
base by more than the tolerance. Machine drift moves both builds alike. (Decode
is measured over 256 steps: 32-step runs read ~12% slow on this box, for every
build alike.)

A change that legitimately moves the numerics (plain output no longer equals
the reference) passes with `--allow-drift` once `forwardcheck`/`mmcheck` vouch
for it; a change that legitimately moves performance, or the drift, is then
recorded with `tools/gate --update-baseline` (commit `bench/baseline.json`
with the change). `--merge-baseline` records only the metrics a run measured
(for example `tools/gate inkling perf --merge-baseline --metrics inkling_...`)
and keeps the rest; each merged metric carries its own commit, which its A/B
re-measure builds as the base. The gate holds one `tools/gpu --exclusive` lease throughout,
runs real-model steps under `tools/memwatch`, writes logs and a report to
`tmp/gate/runs/<time>/`, and on a clean tree attaches the report to HEAD as a
git note (`git notes --ref=gate show`). It lists any reference data it
cannot find before starting (see "Where data lives" below).

### Where data lives

| path | what | in git |
|---|---|---|
| `bench/prompts/` | the chat prompts the gate and benchmarks feed (`.json` + tokenized `.ids`) | yes |
| `bench/baseline.json`, `bench/ref/` | the gate's performance baseline and plain-decoding reference outputs (this machine's) | yes |
| `tools/oracle/tiny-model*`, `tools/oracle/goldens/` | the tiny test models and their HF goldens (the fast suite runs on a fresh clone) | yes |
| `tools/oracle/requirements.lock` | the oracle venv's exact packages (transformers is a git build) | yes |
| `refdata/` | prompts built from third-party essays (`prompts/`: `longdoc`, `essay`, `prompt-16k.txt`), goldens from the real checkpoint (`oracle/`, `mm/`), image corpora (`imgproc-work/`, `jpeg/` — includes third-party photos), `nvfp4-work/`, `tokenizer-ref/`, `tiny-tokenizer/`, `test-image.png`, upstream `modeling_`/`configuration_qwen4_moe.py`, and the oracle venv | no (gitignored, ~6 GB) |
| `tmp/` | scratch only: logs, locks, gate runs, profiles, check outputs | no |

**`tmp/` may be wiped at any time; `refdata/` must not be.** Regenerating
`refdata/` needs the 67 GB checkpoint and the exact oracle venv, and HF
outputs from another torch/transformers build will not match bit for bit.
Back it up rather than rebuild it.

The bar that must not regress:

| check | result |
|---|---|
| `opstest` | 20 checks, 0 failed |
| `pletest` | all PLE checks passed |
| `stagecheck` | passed |
| `batchcheck` (`TENYAK_MAX_LAYERS=3`) | PASS, 1862 tensors, 3 error paths rejected |
| `schedcheck` (`TENYAK_MAX_LAYERS=3`) | PASS, 7/7 requests |
| `forwardcheck` tiny, un-injected | 68/68 |
| `forwardcheck` real 40-layer, un-injected | 653/653 |
| `mtpcheck` tiny / real | 23/23 each |
| `schedcheck` real `--spec-only` (+ `TENYAK_DFLASH`) | one- and multi-sequence speculation identical to plain decoding, greedy and sampled |
| `prefixcheck` tiny (`tiny-model-mtp`) / real (+ `TENYAK_DFLASH`) | every prefix-cache hit (same prompt twice, next turn, divergence mid-reply, after a cancel mid-prefill, two conversations on two slots, two images behind the same text, a second conversation copying a shared system prompt from another slot) bit-identical to its cold reference, and after the copy the slot's whole state too; 4 conversations submitted together reuse the first one's system prompt (control: without the encoder's boundary they do not); copying from a slot while it decodes (plain, MTP, DFlash2) leaves both outputs identical to copying from an idle slot; 6 negative controls (skipped, partial and wrong restore; a copy without the KV rows, the pooled indexer keys or the MTP head's rows) caught; the prefix store (`--prefix-cache-gb`): 8 conversations on 4 slots, every second turn resumed from the store at its live end and every third at a stored prompt end, logits rows and the slot's whole state at the end bit-identical to the cold run (MTP drafting), a budget of six of the eight (entries evicted, every later turn still a store hit), with `TENYAK_KV_CACHE_GB` the pool evicting idle slots into the store, 4 negative controls (a store resume without the running state, the KV rows, the pooled keys or the head's rows) caught; MTP k=1/3 and DFlash2 after hits identical to plain |
| `kvpoolcheck` tiny (`tiny-model-mtp`) / real | the pooled KV cache (`--kv-cache-gb`): a request whose slot grows across six 2 MiB pages (prefill in 512-row chunks, then decoding across another page), one growth step per page, gives every call's logits bit-identical to the dense layout and releases every page; control: the pages under its first and last prompt rows swapped for zeroed ones after the prefill change its logits; two requests through the scheduler with MTP as configured, every sampled row identical to dense; four requests in a budget that holds the growth of one: preempted and resumed, all end as an unconstrained run does, tokens before the first preemption equal its, nothing left backed (prefix cache on: idle slots evicted to admit) |
| `forkcheck` tiny (`tiny-model-mtp`) / real (+ `TENYAK_DFLASH`) | `n = 4` prefilled once and forked: every sampled logits row of every choice bit-identical to a request of its own with seed + i split alike, the copies' whole state equal at the fork, the batches feeding the prompt once; reproducible; greedy `n = 2` identical; `n = 6` on 4 slots (prefix cache on and off, rows in place or copied from a decoding slot) the same; a waiting choice cancelled; `max_new_tokens` 0; 2 negative controls (a fork without the running state, a waiting choice without the restore) caught; MTP k=1/3 and DFlash2 == plain. `--bench` times n=1 vs n=4 vs four requests |
| `visioncheck` real 640×480 | 92 stages, 0 skipped, 7 negative controls rejected |
| `visionfwd` real | 300/300 image rows bit-identical, 0 text rows touched |
| `imgproccheck` | 169 checks, 0 failures, 41 negative controls rejected |
| `jpegcheck refdata/jpeg` | 231/231 files (223 JPEGs, 8 PNG `eXIf` orientations) bit-identical to Pillow; `--fuzz 1000` (165k mutated files) no panics — run it under `ulimit -v 8000000` |
| `mmcheck` real, image prompt vs HF bf16 | `pixel_values` bit-identical, rotary rows equal HF's `position_ids`, 48/48 greedy tokens identical, mean \|Δlogit\| 0.50 (text-only prompts: 0.19–0.22) |
| `mmcheck --spec 160` real (+ `TENYAK_DFLASH`) | image requests alone and next to a text request: speculative output identical to plain, drafts accepted |
| `videoproccheck` | 11 cases (H.264, HEVC, VP9, MPEG-4; 4:2:0 and 4:4:4; 64×48 to 1080p; odd frame counts; a start offset): decoded frames, indices, `pixel_values_videos`, prompt text and ids bit-identical to transformers + the checkpoint's processor; 4/4 negative controls caught |
| `mmcheck` real, video prompt vs HF bf16 | 1100 video rows + 91 text rows: rotary rows equal HF's `position_ids`; mean \|Δlogit\| 0.46; greedy identical for 28/48 tokens, then a flip at a 0.5-logit gap; teacher-forced on HF's tokens, 18/19 later steps agree (the miss at a 0.25 gap). Control `TENYAK_MROPE=0`: 1099 rows off, \|Δlogit\| 0.64, diverges at token 0 |
| `mmcheck --spec 96` real, video (+ `TENYAK_DFLASH`) | speculative output identical to plain, drafts accepted |
| `tools/serve_e2e.py` real | the OpenAI surface: auth, thinking on/off (streamed and not), sampling parameters and seeds, `min_tokens`, refusals, tool calls (streamed and not), structured outputs (a `json_schema` suite of nested objects, enums, arrays, `$ref`, `anyOf`, thinking off and on, validated with `jsonschema`; `tool_choice` required / named / strict tools; bad schemas refused at submit), video by path / data URL / frame options, prefix-cache reuse (next turn; 4 chats sharing a system prompt at once), per-request `timings` and `/metrics` (deltas equal the responses' sums, a request in flight and abandoned), logprobs (chat and completions, streamed equal to non-streamed), echo and `prompt_logprobs` with `max_tokens` 0, lm-eval-harness's loglikelihood payload, prompt logprobs bypassing the prefix cache, `logit_bias` ±100, a stop string that fires inside a token cut from the non-streamed content as from the stream |
| `tools/sdk_e2e.py` real (not in the gate: needs PyPI once for `tmp/sdk-venv`) | `/v1/messages` and `/v1/responses` through the official `anthropic` and `openai` SDKs: text, images (base64 and URL), thinking on and off, tools (call, result, answer; `any` / `required` / named), streamed through the SDKs' accumulators and not; `count_tokens`, stop sequences, `responses.parse`, `previous_response_id`: 41 checks pass |
| `nvfp4test` | 82 checks |
| `kvqcheck` | PASS: fp8 / nvfp4 KV rows (16×2×256 and 4×2×64) written byte-equal to a host reference; decode, verify T = 8 / 40, FMA and tensor-core T = 128 on the quantised cache bitwise equal to the bf16 kernels on the dequantised cache, verify rows equal one-row calls; 12 negative controls (round-toward-zero reference, a row scale ×64) caught |
| `moefp8check` | PASS: decode (T 1..16) and grouped (T 17..4096) FP8 expert kernels bitwise equal to the BF16 kernels on `fp8_dequant` weights, `fp8_dequant` equal to a host `bf16(e4m3(q)·s)`, deterministic, 4 negative controls (one block scale ×1.01) detected |
| `storecheck models/qwen4-35b-a3b-fp8` | PASS: fused expert tensors and scales byte-equal to their pieces, 2-expert slices, FP8 n-gram rows equal `bf16(e4m3(q)·scale)` |
| `decodecheck` | 414 checks, **3 known failures** |
| `cargo test -p tenyak-tokenizer` | 13 unit + 7 crosscheck + 1 doc-test |
| `grammarcheck` | 8 grammars (JSON schemas, `json_object`, forced / named / strict tool calls) accept a valid response and reject a corrupted one where it diverges; 3 bad schemas refused |
| `structcheck` real (+ `TENYAK_DFLASH`) | 4 grammar-constrained requests (4 slots, started together): MTP default and k=3 / DFlash2 token-identical to plain, outputs valid; stale-mask control differs |
| `logprobcheck` tiny / real (+ `TENYAK_DFLASH --spec-only`) | prompt logprobs through the scheduler equal an f64 log-softmax of the engine's own logits (max \|Δ\| 1.1e-6, ranks and top-5 identical; one-row-off control fails) and HF's within 2·max\|Δlogit\| (real seq48 / seq301: max \|Δlogprob\| 2.41 / 1.81, mean 0.45 / 0.35); a prompt-logprobs request after a cached prefix misses and equals its cold run, `max_tokens` 0 too (control: allowed to hit, it skips rows); 4 requests (greedy, sampled, penalties + `logit_bias`) with MTP default / k=3 and DFlash2: tokens and logprobs bit-identical to plain; a -100 bias never emitted; processed mode differs (control) |
| lm-eval-harness 0.4.13 `local-completions` (not in the gate) | `arc_easy --limit 200`, tokenized requests: acc 0.815, acc_norm 0.795 |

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
`/v1/completions`, `/v1/responses` (stateless, plus `previous_response_id`
from an in-memory store), `/v1/models`, `/health`, `/metrics` (Prometheus,
vLLM's metric names) and vLLM's `/tokenize` / `/detokenize`; Anthropic's
`/v1/messages` and `/v1/messages/count_tokens` (Claude Code via
`ANTHROPIC_BASE_URL` and Codex via a `wire_api = "responses"` provider both
completed a small multi-file edit; see the serve README); responses carry
llama.cpp's `timings`.  `--max-queue N` (429 + `Retry-After`),
`--request-timeout S`, `--cors-origin`; SIGTERM/SIGINT drain gracefully
(`--shutdown-grace S`, default 30; a second signal exits at once).  Chat completions
enforce `response_format` (`json_object`, `json_schema`), `tool_choice`
`required` / a named function and `strict` tools with a token mask
(llguidance; `crates/tenyak-serve/src/grammar.rs`). Logprobs, `top_logprobs`,
`echo` / `prompt_logprobs` and `logit_bias` are honoured (`--logprobs-mode raw|processed`). The prefix cache is on
(`--no-prefix-cache`, `--prefix-checkpoints N`, `--prefix-min-split N`; `docs/DESIGN.md` §5.1). A request that omits a sampling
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
  --prompts bench/prompts/write.ids,bench/prompts/code.ids --decode 256 --save tmp/multi/plain
./target/release/multibench models/qwen4-35b-a3b \
  --prompts bench/prompts/write.ids,bench/prompts/code.ids --decode 256 --cmp tmp/multi/plain

tools/coldboot 2048 "0 1 2"     # cold start, evicting the page cache inside the lease
tools/longruns 1m 4x512k        # the headline long-context runs
python3 tools/coldcache --report models/qwen4-35b-a3b
```

Images, end to end against upstream (one 67 GB model at a time: the oracle runs
HF Transformers on the real checkpoint):

```bash
# the prompt as the server renders it, one <|image_pad|>
./target/release/tenyak-tokenize chat --model-dir models/qwen4-35b-a3b \
    --chat refdata/mm/chat.json --ids-only > refdata/mm/chat.ids
refdata/venv-oracle/bin/python -m tools.oracle.mm_dump --image refdata/test-image.png \
    --ids refdata/mm/chat.ids --out refdata/mm/ref --last 40          # --text-only: control run
tools/gpu ./target/release/mmcheck models/qwen4-35b-a3b refdata/mm/ref --image refdata/test-image.png
tools/gpu ./target/release/mmcheck models/qwen4-35b-a3b refdata/mm/ref --spec 160   # speculation after images

# Video: the processor vs transformers (needs refdata/venv-video, below), then the model vs HF
refdata/venv-video/bin/python tools/oracle/video/refgen.py      # encodes refdata/video/*, writes refdata/video/ref
./target/release/videoproccheck models/qwen4-35b-a3b refdata/video
./target/release/tenyak-tokenize chat --model-dir models/qwen4-35b-a3b \
    --chat refdata/mm/video-chat.json --ids-only > refdata/mm/video-chat.ids
tools/gpu refdata/venv-oracle/bin/python -m tools.oracle.mm_video_dump --case refdata/video/ref/testsrc2-default \
    --ids refdata/mm/video-chat.ids --out refdata/mm/video-ref
tools/gpu ./target/release/mmcheck models/qwen4-35b-a3b refdata/mm/video-ref [--spec 96]

# Time to first token of a chat's next turn, prefix cache off and on (8k/32k/64k of history)
tools/gpu --exclusive ./target/release/prefixbench models/qwen4-35b-a3b --history 8192,32000,65536
# ... of a second conversation sharing a system prompt (copied from the first one's slot)
tools/gpu --exclusive ./target/release/prefixbench models/qwen4-35b-a3b --shared 4096,16384,65536
# what one cache-point split costs a cold prompt
tools/gpu --exclusive ./target/release/prefixbench models/qwen4-35b-a3b --splitcost 1536,3072,8192,16384,32768
# 8 conversations round robin on 4 slots with a 4 GiB prefix store (drop --store-gb for the slots-only baseline)
tools/gpu --exclusive ./target/release/prefixbench models/qwen4-35b-a3b --interleave 8 --slots 4 --turns 3 --history 4096 --store-gb 4

# The server end to end on the real checkpoint (API key, thinking, sampling, tools, structured outputs, video, timings, /metrics)
tools/gpu tools/serve_e2e.py
tools/gpu tools/serve_e2e.py --tiny   # the tiny-model HTTP suite (part of `gate fast`); tools/run-serve-check.sh runs it
tools/gpu --exclusive tools/serve_e2e.py --store-bench   # TTFT of 8 chats on --slots 4 with and without --prefix-cache-gb, and on --slots 8

# Structured outputs: grammars on the real tokenizer (CPU), speculation under a grammar == plain, decode tok/s with one
./target/release/grammarcheck models/qwen4-35b-a3b
tools/gpu ./target/release/structcheck models/qwen4-35b-a3b                 # TENYAK_DFLASH=models/dflash2 for DFlash2
tools/gpu --exclusive ./target/release/structbench models/qwen4-35b-a3b --streams 1,4 --decode 256

# JPEG decoder vs Pillow: build a corpus (PIL + ImageMagick variants, --extra photos)
refdata/venv-oracle/bin/python -m tools.oracle.imageproc.jpeg_corpus --out refdata/jpeg --extra ~/Pictures/*.jpg
./target/release/jpegcheck refdata/jpeg && (ulimit -v 8000000; ./target/release/jpegcheck refdata/jpeg --fuzz 1000)
```

`TENYAK_MROPE=0` falls back to plain positions for image rows (for measuring
M-RoPE's effect; see `docs/DESIGN.md`). `TENYAK_MROPE_POOL=1` starts the image
rotary pool at one row so every image exercises its growth path (run `mmcheck
--spec` with it); `TENYAK_MROPE_TRACE=1` logs where each image's rows land.

Read **pass 2** of any `--repeat 2` run: pass 1 includes the cold weight load.
`TENYAK_GPUPROF` synchronises the stream at each stage boundary so the profile
is real GPU time; without it a profile only sees host launch time, and the host
returns from a forward long before the GPU has finished.

## Layout

| path | what |
|---|---|
| `crates/tenyak-cuda` | CUDA bindings, cuBLASLt wrapper, kernel launchers, `nvfp4test` |
| `crates/tenyak-model` | config (and `quantization_config` validation), safetensors index, checkpoint layout adapters (`layout.rs`: per-expert → stacked), the three-tier weight store, n-gram hashing |
| `crates/tenyak-engine` | forward pass, state pool, scheduler, MTP, vision tower, image processor, profiler |
| `crates/tenyak-tokenizer` | tiktoken BPE, Qwen4 special tokens, chat template |
| `crates/tenyak-serve` | sampler, generate loop, OpenAI HTTP server |
| `kernels/` | the CUDA kernels |
| `tools/oracle/` | the Hugging Face correctness oracle and its golden dumpers |
| `tools/refbench/` | llama.cpp reference harness |
| `docs/` | `DESIGN.md` (architecture), `bench/` (measurements per model), `WORKING.md` (working agreement), `MTP.md`, `BACKLOG.md` |

`docs/WORKING.md` is the thing to read before touching anything: it has the
build commands, the GPU lease rules, the environment traps that have already
cost hours, and the verification discipline.

### `refdata/venv-video`

transformers' video processor needs `torchvision` and `torchcodec`, which must
never go into `refdata/venv-oracle` (`torchvision` switches the *image*
processor to a different bicubic). `refdata/venv-video` is a separate venv that
sees the oracle venv's packages through a `.pth` file and adds only those two:

```bash
python3 -m venv --system-site-packages refdata/venv-video
refdata/venv-oracle/bin/python -c 'import site; print(site.getsitepackages()[0])' \
    > refdata/venv-video/lib/python3.12/site-packages/oracle.pth
refdata/venv-video/bin/pip install --no-deps torchvision==0.29.1 torchcodec==1.0.0   # the +cu130 builds
```

Use it only for `tools/oracle/video/refgen.py`.
