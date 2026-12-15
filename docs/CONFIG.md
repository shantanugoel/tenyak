# Configuring tenyak-serve

Every option, grouped by what you want to change. Defaults suit one user on
a DGX Spark with up to four concurrent requests; most people only need
`--model` and `--listen`. `tenyak-serve --help` prints the same list, and
[`crates/tenyak-serve/README.md`](../crates/tenyak-serve/README.md) explains
each feature in depth.

## Recipes

```bash
# Many short chats at once: 32 slots sharing one 8 GiB KV budget
tenyak-serve --model M --slots 32 --kv-cache-gb 8

# Long contexts: fp8 KV holds 1.89x the tokens per GiB (within bf16's own noise)
tenyak-serve --model M --slots 4 --max-len 524288 --kv-cache-dtype fp8

# Coding agents (Claude Code, Codex): more conversations stay warm than there are slots
tenyak-serve --model M --max-len 131072 --prefix-cache-gb 8 --api-key KEY

# Behind a load balancer or a browser UI
tenyak-serve --model M --max-queue 16 --request-timeout 600 --cors-origin https://ui.example

# Non-thinking defaults (the model card's)
tenyak-serve --model M --reasoning-effort off --temperature 0.7 --top-p 0.8 --presence-penalty 1.5
```

## Model and network

| option | default | what it does |
|---|---|---|
| `--model DIR` | required | checkpoint directory (BF16 or FP8; the format is read from it) |
| `--tokenizer DIR` | `--model` | tokenizer directory |
| `--model-id NAME` | directory name | the id `/v1/models` reports; any name is accepted in requests |
| `--listen ADDR` | `127.0.0.1:8080` | address to serve on |
| `--api-key KEY` | none | require `Authorization: Bearer KEY` or `x-api-key` (also `TENYAK_API_KEY`) |
| `--cors-origin ORIGIN` | none | allow browser calls from `ORIGIN` or `*`; repeatable |

## Memory and concurrency

| option | default | what it does |
|---|---|---|
| `--slots N` | 4 | concurrent sequences; each costs 61.6 MiB of recurrent state |
| `--max-len N` | 131072 | context per sequence |
| `--kv-cache-gb G` | off | one shared KV budget, backed on demand, instead of `slots × max-len` reserved up front; prompts wait until they fit, a request that cannot grow is preempted |
| `--kv-cache-dtype T` | `bf16` | `fp8` (1.89× tokens per GiB, quality within bf16's noise) or `nvfp4` (3.14×, experimental: ~2 points lower argmax agreement). Inkling-2-Mini takes `bf16` or `fp8` only: it quantises the 8 global-attention visits' KV (32 → 16.5 KiB per token; the SWA rings and the DSpark drafter's KV stay bf16) and refuses `nvfp4` |
| `--row-budget N` | 16384 | rows one scheduler step may feed |
| `--prefill-chunk N` | 1024 | prompt tokens per sequence per step while others decode |

With the defaults, KV costs 20.6 KiB per token per slot (2.6 GiB at 128k).
`./target/release/memplan M --slots N --len L [options]` prints the memory plan
for any combination (built with `cargo build --release --workspace`). It is
GPU-free for both Qwen4 and Inkling-2: it reads configs, weight headers and
`/proc/meminfo`, never CUDA or weight payloads. It accepts `--kv-cache-gb`,
`--kv-cache-dtype`, `--drafter`, `--drafter-dir`, `--prefix-checkpoints`,
`--no-prefix-cache`, `--prefix-cache-gb`, `--prefix-store-dir`,
`--prefix-store-gb`, `--vision`/`--no-vision` and `--vision-max-patches`.

## Prefix cache

On by default: a prompt that starts with what some slot already holds resumes
from that state instead of prefilling it again (the next chat turn at 64k
history: 0.3 s instead of 13 s).

| option | default | what it does |
|---|---|---|
| `--no-prefix-cache` | | prefill every prompt from scratch |
| `--prefix-checkpoints N` | 4 | recurrent-state snapshots per slot (~62 MiB each) |
| `--prefix-min-split N` | 2048 | snapshot a message boundary only N+ tokens past the previous one |
| `--prefix-min-spacing N` | 8192 | minimum spacing of boundaries in between |
| `--prefix-reply-every N` | 64 | a request that is still generating takes a snapshot of its live end every N committed tokens (the newest two per slot are kept, taken between steps, never for a request with images), so a next turn that arrives before the reply is done resumes within N tokens of it instead of at the previous prompt's end; 0 turns it off. A snapshot is one 61.6 MiB device copy (decode tok/s measured unchanged within 0.5 %) and takes at most 2 pool segments per decoding slot |
| `--prefix-cache-gb G` | none | a RAM store of G GiB for prefixes evicted from slots, so more conversations stay warm than there are slots; rounded down to whole 2 MiB blocks (a positive sub-block request is refused), and dropped as a whole to 0 under the 8 GiB live `MemAvailable` floor (keeping snapshots and disk) with one `[memory] prefix RAM requested=... effective=0 reason=...` line |
| `--prefix-store-dir DIR` | none | `O_DIRECT` disk spill tier for the prefix store (must be on an `O_DIRECT`-capable filesystem, not `tmpfs`); works with `--prefix-cache-gb G` (L2 write-behind) or `--prefix-cache-gb 0` (disk-only); its pinned staging ring is 4 × 64 MiB (4 × 4 MiB under a 512 MiB disk budget), charged in the memory plan, and snapshots and the ring are retained when the RAM store auto-offs |
| `--prefix-store-gb G` | 64 | byte budget in GiB for `--prefix-store-dir` |
| `--prefix-store-ttl S` | 604800 | TTL in seconds for disk prefix entries (7 days; 0 disables expiry) |
| `--prefix-store-trust-build` | | development only: restore disk entries written by another kernel build or numerics epoch, and tag what this process writes so no normal run ever restores it; outputs can differ from a cold run. Needs `--prefix-store-dir` |
| `--prefix-store-prune` | | remove this model's disk entries from other builds (they are otherwise kept, outside `--prefix-store-gb`); needs `--prefix-store-dir` and the directory to itself: refused while another tenyak process has it open |

A slot is the only place a conversation's cached state lives. When another
request takes the slot, it keeps only what that request reuses, so with more
conversations in flight than slots the reuse depth collapses to whatever
every request shares (the end of the system and tools block) and a
conversation with a different system block is cold on every turn. `/health`
`prefix_cache.discards` and `lost_tokens` (and `tenyak:prefix_cache_discards_total`
in `/metrics`) count what is thrown away that way; `--prefix-cache-gb` keeps
it in RAM (8 GiB holds 3-9 conversations of 30k-98k tokens; `memplan --prefix-cache-gb`
prints the plan), and `--prefix-store-dir` spills to NVMe via strict `O_DIRECT`
(0 page-cache footprint, survives restarts when the checkpoint/KV/drafter
fingerprint **and the build's numerics identity** match).  Entries from another
build (or written before the build identity existed) are kept on disk but never
used, outside the budget, until `--prefix-store-prune` reclaims them.

## Requests and limits

| option | default | what it does |
|---|---|---|
| `--default-max-tokens N` | rest of the context | `max_tokens` when a request omits it |
| `--max-max-tokens N` | none | upper bound on `max_tokens` |
| `--max-conns N` | 64 | concurrent connections |
| `--max-queue N` | unbounded | requests allowed to wait for a slot; more get 429 + `Retry-After` |
| `--request-timeout S` | none | end a request S s after slot admission, excluding queue wait (stream: error event; otherwise 504) |
| `--shutdown-grace S` | 30 | on SIGTERM/SIGINT, let running requests finish for S s, then cancel |
| `--responses-store N` | 64 | `/v1/responses` kept in memory for `previous_response_id` |
| `--logprobs-mode M` | `raw` | `raw`: the model's distribution; `processed`: after bias, penalties, grammar and temperature |

The queue is unbounded and untimed by default: a request that finds every
slot taken waits as long as it takes. Every response says where its time
went, in `timings`: `intake_ms` (arrival to the engine thread), `queue_ms`
(to a slot), `prompt_ms` (to the first token) and `predicted_ms` (to the
last); `/health` has the queue depth and `max_queue_ms`, the longest wait
since start. A proxy that records only token counts and rates (llama-swap's
Activity store) shows the wait as unattributed time; bound queue depth with
`--max-queue` (429) and per-slot generation time with `--request-timeout`
(which starts at slot admission, not arrival, and acts as a wall-clock ceiling
on a load-dependent token budget alongside `max_tokens`), and shorten waits
with more `--slots` or with faster decode under load (`TENYAK_DECODE_STEPS`).

## Sampling and thinking defaults

A request's own values win, then these flags, then the checkpoint's
`generation_config.json` (temperature 1.0, top_p 0.95, top_k 20).

`--temperature X`, `--top-p X`, `--top-k N`, `--min-p X`,
`--presence-penalty X`, `--frequency-penalty X`, `--repetition-penalty X`,
`--reasoning-effort xhigh|high|low|off` (default `high`),
`--no-preserve-thinking` (drop earlier turns' reasoning from the prompt).

## Speculative decoding

Greedy and sampled output is the same with any drafter or none (every draft
is verified against the model's own sampler); the drafter only decides how
many tokens a step commits.

| option | default | what it does |
|---|---|---|
| `--drafter D` | `auto` | `auto`: the DFlash2 drafter when its checkpoint is there, else the model's MTP head; `dflash2`: insist on DFlash2 (an error if it is not found); `mtp`: the MTP head; `off`: no speculation (and no MTP head in memory) |
| `--drafter-dir DIR` | found | the DFlash2 checkpoint; implies `--drafter dflash2` unless `--drafter` says otherwise |

`auto` looks at `--drafter-dir`, then `TENYAK_DFLASH`, then a `dflash2`
directory inside `--model` or next to it (`models/dflash2` beside
`models/qwen4-35b-a3b`), and uses it only if its `config.json` is a DFlash2
for this model. The server prints which drafter it runs and why
(`[tenyak] drafter: dflash2 (models/dflash2, block 8; found next to the model)`).
The MTP head's 1.6 GiB of weights and 2 GiB of KV are not loaded when DFlash2
runs (DFlash2 costs ~1.2 GiB with its context rings). Inkling-2 keeps its own
DSpark drafter, whatever `--drafter auto` says; `--drafter off` turns it off.
The prefix store's disk tier fingerprints the drafter, so switching drafters
(including to this default) misses the entries on disk once.
`TENYAK_MTP=0` turns the head (and, for Inkling-2, DSpark) off under `auto` when there is no
DFlash2; `TENYAK_MTP=1` never brings the head back beside DFlash2 (the engine drops it when it
enables DFlash2), and `--drafter-dir` always means DFlash2 under `auto`. An explicit
`--drafter` always wins over `TENYAK_MTP`.

```bash
# MTP instead of DFlash2 (e.g. to compare, or to keep the head's 3.5 GiB of KV and weights out of a tight plan: --drafter off)
tenyak-serve --model M --drafter mtp
```

## Images and video

| option | default | what it does |
|---|---|---|
| `--no-vision` | | skip the vision tower (saves ~1 GB); media parts are refused |
| `--vision-max-patches N` | 4096 | larger images and frames are scaled down to fit |
| `--no-video` | | refuse video parts |
| `--video-fps X` / `--video-max-frames N` | 2 / 768 | frame sampling |
| `--video-frame-tokens N` | 768 | tokens per frame pair, at most |
| `--no-remote-media` | | do not fetch `http(s)` media URLs |
| `--allowed-local-media-path DIR` | none | serve `file://` and absolute-path media under DIR |
| `--media-max-mb N` | 1024 | largest media file accepted |

Video needs `ffmpeg` on `PATH`.
<!-- knobgen:begin -->
## Environment

Generated from `crates/tenyak-knobs/src/table.rs`: run `cargo run --release -p tenyak-knobs --example knobgen -- --write` after changing a row, and `unit` fails when this region is stale. `type` is how the value is read, with its range; `default` is what an unset variable means; `scope / class` says where it applies and what its lifecycle is; `owner` is the lane that decides its disposition; `expires` is the first release in which the knob may not exist any more; `numerics` marks a knob that changes arithmetic. A row whose `expires` names an issue is that issue's to delete, merge or promote.

### Runtime settings

| variable | type | default | effect | scope / class | owner | expires | numerics |
|---|---|---|---|---|---|---|---|
| `TENYAK_API_KEY` | text (unset, or a non-empty key) | `<redacted>` | require `Authorization: Bearer KEY` (or `x-api-key`) on every request except `/health` and `/metrics`; `--api-key` wins over it, and an empty value is ignored (no key is the default) | engine / config | serve | stable | no |
| `TENYAK_CACHE_DIR` | path | $XDG_CACHE_HOME/tenyak, else ~/.cache/tenyak | where the DSpark drafter's folded head is cached on disk (`TENYAK_DSPARK_FOLD_CACHE=0` turns the cache off); it saves ~1.3 s of every Inkling start | engine / config | engine/inkling2 | stable | no |
| `TENYAK_CODED` | enum (0 \| off \| false \| 1 \| force \| zero-trailer) | 1 | lossless 12-bit coded copy of the dense BF16 decode weights (`lm_head`, GDN `in_proj_qkv`/`in_proj_z`/`out_proj`, QSA `q_proj`/`o_proj`, PLE key/value, MTP and DFlash heads) and of the hyper-connection `input_mix_weight_down` / `_up` of every layer and the final mixer (read by the decode-sized HC kernels, T ≤ 16; held to a 4 % raw-block rule instead of the 1 % of the GEMM matrices): `0` off; `1` pack after the first forward on a side stream and use it for decode GEMMs with M ≤ 16 (≤ 8 on the KS=2 shapes), and only for matrices whose coded rows are smaller than raw (K split × blocks × 1,552 B < 2K; a block holds 1,024 weights and the K split follows the row count, so e.g. K = 2,304 grows and stays raw). `force` and `zero-trailer` are deprecated spellings of `TENYAK_CHECK=coded-force` / `TENYAK_CHECK=coded-zero-trailer` until 0.11.0. Coding turns itself off, logged once as `[coded] off for this run: requested=... effective=raw reason=...`, when the slab would cut the expert warm budget below the weights or leave the itemised plan with less than the 8 GiB optional floor of live MemAvailable; its hyper-connection part goes first and alone, logged as `[coded] hc off for this run: requested=... effective=dense reason=...` with the dense copy still on, when it would leave less than the 9 GiB live HC floor (8 GiB plus 1 GiB drift for what still falls after the pack starts; the largest measured warm-to-min drop is 0.43 GiB); the late packing check rechecks the retained plan with the same floors and updates `[memory] effective_peak_bytes=N`; MTP-head weights the store does not warm (DFlash2, `TENYAK_MTP=0`) get no coded copy. The raw weights stay resident, prefill and M > 16 read them, and every output is bit-identical to the BF16 path. Costs about 0.76 × the dense bytes of extra resident memory (2.80 GiB dense + 0.68 GiB hyper-connection on Qwen4 with the MTP head, ≈ 2.76 + 0.66 GiB when the drafter is DFlash2; the slab is taken out of the expert warm budget) | engine / config | engine/mem | stable | yes |
| `TENYAK_CUDA_BLOCK` | switch (0 (spin, the default) or any non-zero integer) | off | blocking stream sync instead of spin: ~2% slower, and it must be set before the CUDA context exists | engine / config | cuda/shim | stable | no |
| `TENYAK_DECODE_STEPS` | integer (0..64) | 2 | steps of the decoding requests alone between steps that carry prefill rows, while both kinds are live; `0` puts the decoders back into the prefill steps (one token per ~0.4 s step). Higher favours decode over time to first token | engine / config | engine/scheduler | stable | no |
| `TENYAK_DFLASH` | path | found by `tenyak-serve`, unset in the check and bench binaries | the [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) checkpoint (faster than the MTP head, still exact). `tenyak-serve` finds `<model>/dflash2` or `<model>/../dflash2` by itself (see Speculative decoding); the check and bench binaries use DFlash2 only when this is set | engine / config | engine/qwen4 | stable | no |
| `TENYAK_DFLASH_FP8` | switch (1) | off | FP8 DFlash2 drafter and draft `lm_head` slice: 8.0% faster at 1 stream, acceptance unchanged, still exact | engine / config | engine/qwen4 | 0.10.0 ([#110](https://github.com/shantanugoel/tenyak/issues/110)) | no |
| `TENYAK_DSPARK_FOLD_CACHE` | switch (0 (off) or anything else (on)) | on | don't cache the DSpark drafter's folded head on disk (`$TENYAK_CACHE_DIR`, else `$XDG_CACHE_HOME/tenyak`, else `~/.cache/tenyak`); it saves ~1.3 s of every Inkling start | engine / config | engine/inkling2 | stable | no |
| `TENYAK_HOLD` | switch (0 (off) or anything else (on)) | on | ignore a running `tenyak-hold` (no weight-holder IPC) | engine / config | model/store | stable | no |
| `TENYAK_KV_CACHE_GB` | float (a positive number of GiB (0 or unset = the dense layout)) | off | `--kv-cache-gb` for benches and checks: one shared KV budget, backed on demand, instead of `slots × max-len` reserved up front; a value that is not a number is refused | engine / config | engine/mem | stable | no |
| `TENYAK_KV_DTYPE` | enum (bf16 \| auto \| fp8 \| fp8_e4m3 \| e4m3 \| nvfp4 \| fp4) | bf16 | `--kv-cache-dtype` for benches and checks: the KV rows' format. `fp8` holds 1.89× the tokens per GiB (quality within bf16's noise), `nvfp4` 3.14× (experimental: ~2 points lower argmax agreement); an unknown value is refused | engine / config | cuda/qsa | stable | yes |
| `TENYAK_LOOKUP` | switch (0 (off) or anything else (on)) | off | prompt lookup (#61): a per-request 4-gram index over the prompt and the output proposes up to `TENYAK_LOOKUP_K` tokens that the 16-row verify checks next to (or instead of) the drafter's. Exact: the request's own pick decides. Opt-in: +16% on a Rust edit, +7% on a Python edit, 0 to +1% on a file rewrite, −4% on a unified diff, ±0 on prose and code chat (see `docs/research/README.md`). Qwen4 only | engine / config | engine/scheduler | 0.10.0 ([#61](https://github.com/shantanugoel/tenyak/issues/61)) | no |
| `TENYAK_LT_CACHE` | path (off, or a path) | automatic (`$XDG_CACHE_HOME/tenyak`, else `~/.cache/tenyak`) | the cuBLASLt plan cache: `off` disables it, a path overrides where the persisted picks live (per GPU and cuBLASLt version), so results are reproducible on a machine | engine / numerics | cuda/shim | stable | yes |
| `TENYAK_LT_TUNE` | switch (a text starting with `0` (off) or anything else (on)) | on | cuBLASLt autotuning: `0` takes the heuristic's first candidate, because a timed pick can differ from process to process and with it the fp32 summation order | engine / numerics | cuda/shim | stable | yes |
| `TENYAK_MTP` | switch (1 \| true \| 0 \| false (anything else is `auto`)) | auto | force the MTP head on/off. Unset: the check and bench binaries load it unless `TENYAK_DFLASH` is set (3.5 GiB saved); `tenyak-serve` decides with `--drafter` and lets this override only under `auto`. `1` never brings the head back beside DFlash2 (the engine drops it when it enables DFlash2), and an explicit `--drafter` always wins over it | engine / config | engine/qwen4 | stable | no |
| `TENYAK_SKIP_MEMGUARD` | switch (1) | off | skip the live startup check that refuses a configuration (Qwen4 or Inkling) whose itemised required peak plus the fixed provisional 3.25 GiB (3328 MiB) startup allowance does not fit `MemAvailable`, and the live comparisons for a prefix cache's mandatory snapshots/ring and optional choices; structural validation and total/warmer constraints still apply | engine / config | engine/mem | stable | no |
| `TENYAK_SLICED` | switch (0 (off) or anything else (on)) | on | `0` promotes stacked expert tensors whole instead of per expert (needs staged promotion and the CUDA virtual memory API) | engine / config | model/store | stable | no |
| `TENYAK_SPEC_K` | integer (0..7 (clamped)) | 2 for the MTP head; DFlash2 and DSpark draft their own block length | single-stream draft length (max 7); `0` turns speculation off (MTP, DFlash2 or DSpark). Unset is not one number: the MTP head drafts 2, while DFlash2 and DSpark draft their own block length, so any value (2 included) is an override | engine / config | engine/scheduler | stable | no |
| `TENYAK_SPEC_MULTI` | switch (0 (off) or anything else (on)) | on | speculate only when one request is decoding | engine / config | engine/scheduler | stable | no |
| `TENYAK_TOKCACHE_MB` | integer (>= 0) | 64 | `tenyak-serve` keeps the token ids of chat segments already encoded (text plus ids, cleared when full), so a later turn encodes only what is new: ~20 ms → under 1 ms at 64k tokens; `0` turns it off | engine / config | serve | stable | no |
| `TENYAK_WARM` | integer (0 \| 1 \| 2 (anything else is `2`)) | 1 | cold start: `0` promote on demand, `1` bounded-window prefetch + promote, `2` prefault everything (a control, expected to lose) | engine / config | engine/mem | stable | no |


## Engine tuning and debugging

For benchmarks, checks and A/B measurements; the defaults are the measured
best. The `TENYAK_CHECK=qsa-*selfcheck` checks are how the tensor-core QSA path is
validated ([`DEVELOPING.md`](DEVELOPING.md)).

### Tuning, thresholds and selectors

| variable | type | default | effect | scope / class | owner | expires | numerics |
|---|---|---|---|---|---|---|---|
| `TENYAK_DFLASH_BLOCK` | integer (2..=8) | 8 | DFlash2 block length (drafts up to block − 1), 2..8; a value outside 2..=8, or above the engine's logits rows, is refused at start-up | engine / threshold | engine/qwen4 | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | no |
| `TENYAK_DFLASH_CTRL` | switch (0 (off) or anything else (on)) | on | drop the DFlash2 draft's control-token `lm_head` slice (ids 248044+: `</think>`, `<tool_call>`, `<\|im_end\|>`...), as before #25; a measurement knob | engine / delete | engine/qwen4 | 0.10.0 ([#106](https://github.com/shantanugoel/tenyak/issues/106)) | no |
| `TENYAK_DF_TAU` | float (0..1) | 0.3 | verify a DFlash2 draft while its confidence product stays ≥ this; 0 verifies the whole block | engine / swept | engine/scheduler | stable | no |
| `TENYAK_DSPARK_TAU` | float (0..1) | 0.25 | the same cut-off for Inkling-2-Mini's DSpark drafter | engine / swept | engine/scheduler | stable | no |
| `TENYAK_DSPARK_VOCAB` | integer (1..=the unpadded vocabulary) | unset (the whole vocabulary) | how many token ids the DSpark drafter's draft considers (an optional override; the verify still scores the full vocabulary) | engine / threshold | engine/inkling2 | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | no |
| `TENYAK_GDN_CHUNK` | integer (a multiple of 4, 4..=64) | 32 | rows per DeltaNet chunk; 64 → 32 adopted (`docs/research/README.md`), the workspace is still sized for 64, and anything that is not a multiple of 4 in 4..=64 reads as 32 | engine / threshold | cuda/gdn | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | yes |
| `TENYAK_GDN_CHUNK2` | switch (a text starting with `0` (off) or anything else (on)) | on | `0` uses the older GDN chunk kernel (same results) | check / selector | cuda/gdn | 0.10.0 ([#107](https://github.com/shantanugoel/tenyak/issues/107)) | no |
| `TENYAK_GDN_INV` | switch (a text starting with `0` (off) or anything else (on)) | on | `0` keeps the in-loop forward substitution (the reference path); re-read per call, so `gdncheck` A/Bs both in one process | check / selector | cuda/gdn | 0.10.0 ([#107](https://github.com/shantanugoel/tenyak/issues/107)) | yes |
| `TENYAK_GRAPH_MAX_T` | integer (0 (never replay a graph) .. any row count) | 64 | largest row count replayed as a CUDA graph; `0` also lets the QSA self-checks run, which are skipped under graph capture | check / selector | engine/core | 0.10.0 ([#107](https://github.com/shantanugoel/tenyak/issues/107)) | no |
| `TENYAK_HC_FUSED` | switch (0 (off) or anything else (on)) | on | `0` restores the unfused hyper-connection path (whose `normed` / `mix_w` captures are useful when bisecting against upstream); the unfused path rounds differently | engine / threshold | cuda/hc | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | yes |
| `TENYAK_HC_FUSED_MIN_T` | integer | 512 | smallest T on the fused hyper-connection kernels (`TENYAK_HC_FUSED=0` disables them) | engine / threshold | cuda/hc | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | yes |
| `TENYAK_HC_NTB` | integer (1, or any divisor of the tile count) | 1 | N tiles per block of the hyper-connection up-mix; more than one never measured faster, and a value that does not divide the tile count reads as 1 | engine / delete | cuda/hc | 0.10.0 ([#106](https://github.com/shantanugoel/tenyak/issues/106)) | no |
| `TENYAK_HC_SMALL_MAX_T` | integer (0, or >= 16) | 16 | largest T on the decode-sized HC kernels; `0` = the unfused hyper-connection path. 1..15, and 0 while speculating, are refused at start-up (they break speculative == plain), as is a value that is not a non-negative integer | engine / threshold | cuda/hc | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | yes |
| `TENYAK_INKLING_ATTN_RES` | enum (ref (reference kernels) or anything else (batched)) | batched | Inkling-2-Mini's loop-state kernels (`k_attn_res`, `k_cross_pass_msgs_layer`, `k_msg_gate_prep`) run the original serial-reduction kernels instead of the batched ones (#66). Both produce the same bits (`inkattncheck`); the switch exists for A/B runs and for the check | check / delete | engine/inkling2 | 0.10.0 ([#106](https://github.com/shantanugoel/tenyak/issues/106)) | no |
| `TENYAK_INKLING_MOED_MAX_T` | integer (0, or >= 16) | 16 | Inkling-2-Mini runs its expert GEMMs for up to N rows per forward with the memory-bound decode kernels (`k_moed_*`) instead of the tensor-core GEMM (#66). 16 = `SPEC_MAX_ROWS`, so plain decode and every speculative verify batch take the same kernels and speculation stays bit-identical to plain decoding. `0` restores the tensor-core path. Values 1..15 are refused at start-up (a verify batch would run on a different kernel than plain decode); any forward of up to N rows takes them, a short prompt or the last chunk of a prefill included; values above 16 are for checks (`forwardcheck` at 32). The two paths differ in rounding (the decode kernels sum in f32 per row; the GEMM accumulates in its MMA order), not in format: the gate's `decode experts` rows bound the end-to-end difference | check / selector | engine/inkling2 | 0.10.0 ([#107](https://github.com/shantanugoel/tenyak/issues/107)) | yes |
| `TENYAK_LOGITS_THREADS` | integer (>= 1) | 1 | threads widening the bf16 logits staging to f32 | engine / threshold | engine/core | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | no |
| `TENYAK_LOOKUP_K` | integer (1..15 (clamped)) | 15 | longest lookup draft (1..15; a draft wider than 7 needs the page of KV it would write: with `--kv-cache-gb` it is trimmed to 7 otherwise) | engine / threshold | engine/scheduler | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | no |
| `TENYAK_LOOKUP_MIN` | integer (>= 4 (clamped)) | 6 | shortest match (tokens) that may propose; never below the 4-gram floor | engine / threshold | engine/scheduler | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | no |
| `TENYAK_LOOKUP_SKIP_DRAFT` | switch (0 (off) or anything else (on)) | off | skip the model drafter when a strong lookup match (≥ 16 tokens) has been right (acceptance estimate ≥ 0.9): one forward fewer, no fallback; +0.4% in the measurements, within noise | engine / delete | engine/scheduler | 0.10.0 ([#106](https://github.com/shantanugoel/tenyak/issues/106)) | no |
| `TENYAK_MOE_DECODE_MAX_T` | integer (0, or >= 16) | 16 | largest T on the fused small-T MoE path; `0` = the grouped tensor-core GEMM. 1..15, and 0 while speculating, are refused at start-up (they break speculative == plain), as is a value that is not a non-negative integer | engine / threshold | cuda/moe | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | yes |
| `TENYAK_MOE_NARROW_MAX_T` | integer (>= 1) | 255 | largest T on the narrow (BM=16) MoE tile; it used to be capped at 8, which left 9..255 rows on the 64-row tile | engine / delete | cuda/moe | 0.10.0 ([#106](https://github.com/shantanugoel/tenyak/issues/106)) | yes |
| `TENYAK_MOE_PIPE` | switch (0 (off) or anything else (on)) | on | `0` disables the pipelined 128-row prefill MoE kernel; re-read per call, so `moecheck` A/Bs both in one process | check / selector | cuda/moe | 0.10.0 ([#107](https://github.com/shantanugoel/tenyak/issues/107)) | yes |
| `TENYAK_MOE_PIPE_MIN_T` | integer | 256 | smallest T on the pipelined grouped MoE GEMM | check / selector | cuda/moe | 0.10.0 ([#107](https://github.com/shantanugoel/tenyak/issues/107)) | yes |
| `TENYAK_MROPE` | switch (0 (off) or anything else (on)) | on | plain positions for image rows (measures M-RoPE's effect) | engine / delete | engine/core | 0.10.0 ([#106](https://github.com/shantanugoel/tenyak/issues/106)) | yes |
| `TENYAK_MTP_CTRL` | switch (0 (off) or anything else (on)) | on | drop the MTP head's control-token `lm_head` slice (ids 248044+) from its draft vocabulary; a measurement knob (the DFlash2 one is `TENYAK_DFLASH_CTRL`) | engine / delete | engine/qwen4 | 0.10.0 ([#106](https://github.com/shantanugoel/tenyak/issues/106)) | no |
| `TENYAK_MTP_DRAFT_VOCAB` | integer (1..=the vocabulary) | per request | force the draft `lm_head` column count (the scheduler picks it per request otherwise); the verify still scores the full vocabulary | engine / threshold | engine/qwen4 | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | no |
| `TENYAK_MTP_HIDDEN_NORM` | enum (stream) | global | `stream` normalises the MTP head's hidden state per stream instead of globally | engine / delete | engine/qwen4 | 0.10.0 ([#106](https://github.com/shantanugoel/tenyak/issues/106)) | no |
| `TENYAK_NGRAM_DIRECT` | switch (1 \| true) | off | O_DIRECT n-gram reads: frees no usable RAM, −6.5% | engine / delete | model/store | 0.10.0 ([#106](https://github.com/shantanugoel/tenyak/issues/106)) | no |
| `TENYAK_NGRAM_MIN_ROWS_PER_THREAD` | integer (>= 1) | 64 | rows per thread before the gather fans out (8 for a table that does not fit in page cache); never below 1 | engine / threshold | model/store | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | no |
| `TENYAK_NGRAM_PREFETCH` | switch (0 (off) or anything else (on)) | 1 | the scheduler queues readahead for each prompt's next chunk of n-gram rows while the GPU works on this one; `0` turns it off | engine / delete | engine/scheduler | 0.10.0 ([#106](https://github.com/shantanugoel/tenyak/issues/106)) | no |
| `TENYAK_NGRAM_THREADS` | integer (>= 1) | 8 | n-gram gather threads; a value below 1 reads as 8 | engine / threshold | model/store | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | no |
| `TENYAK_QSA_ATTN` | enum (fma \| legacy (anything else is the tensor-core path)) | tc | `fma` or `legacy` selects the original FMA attention instead of the tensor-core path (the `legacy` mode is cached, the per-call one is re-read, so `qsatccheck` and `kvqcheck` can A/B both) | check / selector | cuda/qsa | 0.10.0 ([#107](https://github.com/shantanugoel/tenyak/issues/107)) | yes |
| `TENYAK_QSA_COMB` | enum (online (anything else is the two-pass combine)) | unset | `online`: the serial online-softmax combine (re-read per call, for A/B checks) | check / selector | cuda/qsa | 0.10.0 ([#107](https://github.com/shantanugoel/tenyak/issues/107)) | yes |
| `TENYAK_QSA_MB_MIN_GROUPS` | integer (> 0) | 8192 | smallest `max_groups` (32k context) that takes the multi-block select; every setting except `bsearch` produces the same `out_idx` bit for bit | engine / threshold | cuda/qsa | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | no |
| `TENYAK_QSA_MB_SLICE` | integer (> 0) | 4096 | groups per multi-block slice; blocks per row = ceil(max_groups / slice), at most 64 and `256 / T` | engine / threshold | cuda/qsa | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | no |
| `TENYAK_QSA_MMA_CHUNK` | integer (> 0 (unset = automatic)) | ~512 blocks (auto) | group split of the tensor-core scorer; unset sizes it from the shape | engine / threshold | cuda/qsa | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | yes |
| `TENYAK_QSA_NWB` | integer (0, or a divisor of D/32) | 0 (automatic) | override the warps per block of the FMA QSA attention (0 = the computed value) | engine / delete | cuda/qsa | 0.10.0 ([#106](https://github.com/shantanugoel/tenyak/issues/106)) | yes |
| `TENYAK_QSA_RQ` | integer (8 \| 16) | 16 | rows per query tile of the tensor-core QSA attention: 16 measured best at 64k (160 ms/call vs 208 for 8); 32 does not fit, and anything but 8 or 16 reads as 16 | engine / delete | cuda/qsa | 0.10.0 ([#106](https://github.com/shantanugoel/tenyak/issues/106)) | yes |
| `TENYAK_QSA_SCORER` | enum (tiled \| old (anything else is the tensor-core scorer)) | mma | `tiled` / `old` select the CUDA-core indexer scorers; `old` also turns off the decode scorer (T < 32), so `k_qsa_score` serves every row count | engine / delete | cuda/qsa | 0.10.0 ([#106](https://github.com/shantanugoel/tenyak/issues/106)) | yes |
| `TENYAK_QSA_SCORE_GPB` | integer (> 0) | 64 | fewest groups per block of the legacy CUDA-core `k_qsa_score` launch: the fallback for shapes without a decode or tiled instance, `TENYAK_QSA_SCORER=old`, and the `TENYAK_CHECK=qsa-selfcheck` reference. The decode scorer (T < 32) sizes its grid from its own occupancy and ignores it; the tiled and tensor-core scorers chunk by themselves. It was 512, which at decode left a 2048-group (8k-token) scan on 5 of 48 SMs | engine / threshold | cuda/qsa | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | yes |
| `TENYAK_QSA_SCORE_WS_MIB` | integer (> 0) | 512 | the indexer scores T rows in batches that fit this many MiB of score (and tile-max) buffer, a multiple of 64 rows; `qsa_ws` is sized with it | check / selector | cuda/qsa | 0.10.0 ([#107](https://github.com/shantanugoel/tenyak/issues/107)) | yes |
| `TENYAK_QSA_SELECT` | enum | auto | `auto`: multi-block select for T <= 32 rows (decode, verify) from `TENYAK_QSA_MB_MIN_GROUPS` groups, tile-max select for T >= 64 rows (every setting row-batches T >= 64: see `TENYAK_QSA_SCORE_WS_MIB`) from `TENYAK_QSA_TM_MIN_GROUPS` groups, the one-block-per-row `k_qsa_select` otherwise; `legacy`: that kernel everywhere (the oracle); `force`: the new selects at any size (tests, the tiny model); `bsearch`: the 32-pass threshold search (lowest-index ties). Every setting except `bsearch` produces the same `out_idx` bit for bit | check / selector | cuda/qsa | 0.10.0 ([#107](https://github.com/shantanugoel/tenyak/issues/107)) | yes |
| `TENYAK_QSA_TC_COMPACT` | switch (a text starting with `0` (off) or anything else (on)) | on | `0` disables per-warp selection compaction in TC attention | engine / delete | cuda/qsa | 0.10.0 ([#106](https://github.com/shantanugoel/tenyak/issues/106)) | yes |
| `TENYAK_QSA_TM_MIN_GROUPS` | integer (> 0) | 8192 | smallest `max_groups` that takes the tile-max select; every setting except `bsearch` produces the same `out_idx` bit for bit | engine / threshold | cuda/qsa | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | no |
| `TENYAK_SKINNY_BIG_N` | integer (>= 1) | 3072 | the N at which the skinny GEMM splits K in two, which is the order its partial sums are added in; `skinnycoded` prints it and the gate A/Bs it | check / selector | cuda/skinny | 0.10.0 ([#107](https://github.com/shantanugoel/tenyak/issues/107)) | yes |
| `TENYAK_SKINNY_BIG_W` | integer (4) | 4 | the skinny GEMM's wide tiling; the coded kernel has one tiling and refuses any other value | engine / threshold | cuda/skinny | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | yes |
| `TENYAK_SKINNY_MAX_M` | integer (0, or >= 16) | 16 | largest M on the skinny (one-weight-stream) GEMM; `0` = cuBLASLt for every dense GEMM. 1..15, and 0 while speculating, are refused at start-up (they break speculative == plain), as is a value that is not a non-negative integer | engine / threshold | cuda/skinny | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | yes |
| `TENYAK_SPEC_CALIB` | float (>= 0) | 1 | scales a draft's predicted acceptance before the multi-stream planner weighs it | engine / swept | engine/scheduler | stable | no |
| `TENYAK_SPEC_COST` | pair (A,B) | 22.9,1.08 (Qwen4) / 18.0,1.1 (Inkling-2-Mini) | the multi-stream planner's step cost model in milliseconds, `A + B * E[distinct experts per layer]`; the default is per model, so a value is only the default when it equals that model's own pair | engine / swept | engine/scheduler | stable | no |
| `TENYAK_SPEC_MTP_K` | integer (1..7 (clamped)) | 2 at ≤ 2 streams, else 1 | MTP drafts per stream in a multi-stream step (the default depends on the stream count, so any value is an override) | engine / swept | engine/scheduler | stable | no |
| `TENYAK_SPEC_REPLAY` | enum (forward (anything else is the stateful replay)) | stateful | undo a rejected draft with a full trunk forward (slow control) instead of replaying the stateful ops on the accepted rows | engine / delete | engine/scheduler | 0.10.0 ([#106](https://github.com/shantanugoel/tenyak/issues/106)) | yes |
| `TENYAK_SPEC_ROWS` | integer (1..16) | 16 | cap on one multi-stream verify's rows (16 = `ROW_INVARIANT_MAX_T`, the row-invariant maximum); a larger value is clamped to 16 | engine / swept | engine/scheduler | stable | no |
| `TENYAK_STAGED` | enum (0 \| buffered (anything else is `direct`)) | direct | weight promotion: `direct` (O_DIRECT → pinned → DMA), `buffered`, `0` (plain memcpy) | engine / delete | model/store | 0.10.0 ([#106](https://github.com/shantanugoel/tenyak/issues/106)) | no |
| `TENYAK_VISION_ATTN` | enum (fma \| 0 (anything else is the tensor-core path)) | mma | `fma` (or `0`) selects the bf16 CUDA-core vision attention instead of the tensor-core path | engine / delete | cuda/vision | 0.10.0 ([#106](https://github.com/shantanugoel/tenyak/issues/106)) | yes |
| `TENYAK_WARM_THREADS` | integer (>= 1) | 16 | threads of the bounded-window weight warmer (`tools/coldboot-repeat` sweeps 12) | engine / threshold | engine/mem | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | no |
| `TENYAK_WARM_WINDOW` | integer (>= 1) | 24 | window of the bounded-window weight warmer (`tools/coldboot-repeat` sweeps 48) | engine / threshold | engine/mem | 0.10.0 ([#109](https://github.com/shantanugoel/tenyak/issues/109)) | no |

### Debug, trace and self-checks

Debug and check switches are entries of `TENYAK_DEBUG` / `TENYAK_CHECK` (tables below); the old variable names still work, warn, and go in 0.11.0.

| variable | type | default | effect | scope / class | owner | expires | numerics |
|---|---|---|---|---|---|---|---|
| `TENYAK_CAP_ONLY` | list (a comma separated list of capture names) | unset (every capture) | deprecated alias of `TENYAK_DEBUG=cap-only=a+b` (removed in 0.11.0) | check / debug | engine/core | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_CHECK` | list (key or key=value entries) | unset | self-checks and fault injection: comma-separated `key` / `key=value` entries (see *TENYAK_CHECK keys*); an unknown key, a bad value, a conflict or a key also set through its deprecated name stops the process at start-up | check / check | engine/core | stable | yes |
| `TENYAK_DEBUG` | list (key or key=value entries) | unset | debug, trace and profile switches: comma-separated `key` / `key=value` entries (see *TENYAK_DEBUG keys*); an unknown key, a bad value, a conflict or a key also set through its deprecated name stops the process at start-up | engine / debug | engine/core | stable | no |
| `TENYAK_DUMP_DIR` | path | unset | deprecated alias of `TENYAK_DEBUG=dump-dir=PATH` (removed in 0.11.0) | check / debug | engine/core | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_GPUPROF` | presence | off | deprecated alias of `TENYAK_DEBUG=gpuprof` (removed in 0.11.0) | engine / debug | engine/core | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_GRAMMAR_TRACE` | switch (1) | off | deprecated alias of `TENYAK_DEBUG=grammar-trace` (removed in 0.11.0) | engine / debug | serve | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_INV_TRACE` | presence | off | deprecated alias of `TENYAK_DEBUG=inv-trace` (removed in 0.11.0) | check / debug | engine/scheduler | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_LOAD_TRACE` | switch (1) | off | deprecated alias of `TENYAK_DEBUG=load-trace` (removed in 0.11.0) | engine / debug | engine/core | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_MAX_LAYERS` | integer (0..=the model's layer count) | all | deprecated alias of `TENYAK_CHECK=max-layers=N` (removed in 0.11.0) | check / check | engine/core | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | yes |
| `TENYAK_MOE_ZERO` | enum (force) | off | deprecated alias of `TENYAK_CHECK=moe-zero` (removed in 0.11.0) | check / check | engine/core | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | yes |
| `TENYAK_MROPE_POOL` | integer (>= 1) | unset (the pool is sized from the slots and patches) | deprecated alias of `TENYAK_CHECK=mrope-pool=N` (removed in 0.11.0) | check / check | engine/core | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_MROPE_TRACE` | presence | off | deprecated alias of `TENYAK_DEBUG=mrope-trace` (removed in 0.11.0) | engine / debug | engine/core | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_MTP_DEBUG` | presence | off | deprecated alias of `TENYAK_DEBUG=mtp-debug` (removed in 0.11.0) | check / debug | engine/qwen4 | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_PDL` | mask (0 \| 1 \| a mask of PDL_GROUP bits) | 1 | deprecated alias of `TENYAK_DEBUG=pdl=MASK` (removed in 0.11.0) | engine / debug | cuda/shim | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_POISON` | integer (0..255) | off | deprecated alias of `TENYAK_CHECK=poison=N` (removed in 0.11.0) | check / check | cuda/shim | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | yes |
| `TENYAK_PROFILE` | presence | off | deprecated alias of `TENYAK_DEBUG=profile` (removed in 0.11.0) | engine / debug | engine/core | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_QSA_ATTN_SELFCHECK` | integer (N >= 1) | off | deprecated alias of `TENYAK_CHECK=qsa-attn-selfcheck=N` (removed in 0.11.0) | check / check | cuda/qsa | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_QSA_EXACTCHECK` | integer (N >= 1) | off | deprecated alias of `TENYAK_CHECK=qsa-exactcheck=N` (removed in 0.11.0) | check / check | cuda/qsa | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_QSA_EXACTCHECK_MIN_POS` | integer (>= 0) | 0 | deprecated alias of `TENYAK_CHECK=qsa-exactcheck-min-pos=N` (removed in 0.11.0) | check / check | cuda/qsa | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_QSA_IDX` | path | unset | deprecated alias of `TENYAK_CHECK=qsa-idx=PATH` (removed in 0.11.0) | check / check | engine/qwen4 | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | yes |
| `TENYAK_QSA_IDX_DIR` | path | unset | deprecated alias of `TENYAK_CHECK=qsa-idx-dir=PATH` (removed in 0.11.0) | check / check | engine/qwen4 | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | yes |
| `TENYAK_QSA_SELFCHECK` | integer (N >= 1) | off | deprecated alias of `TENYAK_CHECK=qsa-selfcheck=N` (removed in 0.11.0) | check / check | cuda/qsa | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_QSA_TC_SELFCHECK` | integer (N >= 1) | off | deprecated alias of `TENYAK_CHECK=qsa-tc-selfcheck=N` (removed in 0.11.0) | check / check | cuda/qsa | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_QSA_TC_STATS` | presence | off | deprecated alias of `TENYAK_DEBUG=qsa-tc-stats` (removed in 0.11.0) | engine / debug | cuda/qsa | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_QSA_TIMING` | switch (> 0) | off | deprecated alias of `TENYAK_DEBUG=qsa-timing` (removed in 0.11.0) | engine / debug | cuda/qsa | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_RESET_POISON` | enum (1 \| all) | off | deprecated alias of `TENYAK_CHECK=reset-poison` (removed in 0.11.0) | check / check | engine/core | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | yes |
| `TENYAK_ROUTER_DIR` | path | unset | deprecated alias of `TENYAK_CHECK=router-dir=PATH` (removed in 0.11.0) | check / check | engine/core | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | yes |
| `TENYAK_SLICE_LOG` | presence | off | deprecated alias of `TENYAK_DEBUG=slice-log` (removed in 0.11.0) | engine / debug | model/store | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_SPEC_TRACE` | switch (1) | off | deprecated alias of `TENYAK_DEBUG=spec-trace` (removed in 0.11.0) | engine / debug | engine/scheduler | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_TOKCACHE_CHECK` | switch (1) | off | deprecated alias of `TENYAK_CHECK=tokcache-check` (removed in 0.11.0) | check / check | tokenizer | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |
| `TENYAK_TRACE` | presence | off | deprecated alias of `TENYAK_DEBUG=trace` (removed in 0.11.0) | engine / debug | engine/core | 0.11.0 ([#108](https://github.com/shantanugoel/tenyak/issues/108)) | no |

### TENYAK_DEBUG keys

| key | value | effect | owner | numerics | deprecated name |
|---|---|---|---|---|---|
| `cap-only` | `a+b` | capture mode only: keep just the named captures (`a+b`, exact names), so a long sequence can dump a few tensors without syncing and downloading every stage | engine/core | no | `TENYAK_CAP_ONLY` |
| `dump-dir` | path | `forwardcheck` and `visioncheck` write every capture as a raw little-endian file into this directory | engine/core | no | `TENYAK_DUMP_DIR` |
| `gpuprof` | flag | sync at stage boundaries and report real GPU time (attribution only, never headline numbers) | engine/core | no | `TENYAK_GPUPROF` |
| `grammar-trace` | flag | log each constrained request's mask counts and times | serve | no | `TENYAK_GRAMMAR_TRACE` |
| `inv-trace` | flag | `schedcheck` prints the scheduler's shape after every step | engine/scheduler | no | `TENYAK_INV_TRACE` |
| `load-trace` | flag | print the time of each engine-load stage (`[load]` lines; `tools/gate` reads them to tell a mapped weight holder from a cold load) | engine/core | no | `TENYAK_LOAD_TRACE` |
| `mrope-trace` | flag | log where image rows land | engine/core | no | `TENYAK_MROPE_TRACE` |
| `mtp-debug` | flag | `mtpcheck` prints the MTP head's per-row draft diagnostics | engine/qwen4 | no | `TENYAK_MTP_DEBUG` |
| `nopdl` | flag | launch every kernel normally, without programmatic dependent launch (the same as `pdl=0`) | cuda/shim | no | — |
| `pdl` | mask (`0x..` or decimal) | programmatic dependent launch (for attribution). A bit mask: `0` = off, `1` = every kernel file, otherwise the OR of the per-file `PDL_GROUP` bits | cuda/shim | no | `TENYAK_PDL` |
| `profile` | flag | host-side stage profile: it never syncs, so the host returns long before the GPU finishes | engine/core | no | `TENYAK_PROFILE` |
| `qsa-tc-stats` | flag | print the tensor-core attention's tile-union statistics per call | cuda/qsa | no | `TENYAK_QSA_TC_STATS` |
| `qsa-timing` | flag | cudaEvent split of the indexer into pool, score and select; it synchronises, so at decode it needs `TENYAK_GRAPH_MAX_T=0` | cuda/qsa | no | `TENYAK_QSA_TIMING` |
| `slice-log` | flag | log every sliced expert promotion | model/store | no | `TENYAK_SLICE_LOG` |
| `spec-trace` | flag | log every speculative step's plan and acceptance | engine/scheduler | no | `TENYAK_SPEC_TRACE` |
| `trace` | flag | capture and download a tensor at every stage of the forward (the trace path syncs; `TENYAK_DEBUG=profile` does not) | engine/core | no | `TENYAK_TRACE` |

### TENYAK_CHECK keys

| key | value | effect | owner | numerics | deprecated name |
|---|---|---|---|---|---|
| `coded-force` | flag | pack the coded weight copy synchronously right after the first forward and lift the shape and byte thresholds, so the tiny test models are coded (the escape and raw-block rule still applies; tests) | engine/mem | yes | `TENYAK_CODED=force` |
| `coded-zero-trailer` | flag | `coded-force` with the escape trailers zeroed (negative control: must diverge) | engine/mem | yes | `TENYAK_CODED=zero-trailer` |
| `max-layers` | integer >= 0 | run only N layers (forward then returns **empty logits**); `schedcheck` also takes its presence as a dry run | engine/core | yes | `TENYAK_MAX_LAYERS` |
| `moe-zero` | flag | roll the MoE's workspace descriptors without a prior shape (an invalid negative control: it leaves stale descriptors, so it is not a reference path) | engine/core | yes | `TENYAK_MOE_ZERO` |
| `mrope-pool` | integer >= 1 | start the image rotary pool at N rows (exercises growth) | engine/core | no | `TENYAK_MROPE_POOL` |
| `poison` | integer 0..=255 | fill every fresh device allocation with this byte (debug: an uninitialised read then shows up as a fixed pattern, e.g. 255 -> NaN) | cuda/shim | yes | `TENYAK_POISON` |
| `qsa-attn-selfcheck` | integer >= 1 | TC attention vs the FMA `k_qsa_attn`: for N calls, also run the FMA kernel on a copy of `q` (the call is in place) and report how far the tensor-core output is from it | cuda/qsa | no | `TENYAK_QSA_ATTN_SELFCHECK` |
| `qsa-exactcheck` | integer >= 1 | the first N indexer calls (whose largest position is `>= qsa-exactcheck-min-pos`, default 0) also run the pre-batching scorer launch and the legacy `k_qsa_select`, and compare `out_idx` byte for byte with what the production path wrote, plus the production scores (and tile maxima) of the last row batch. One line per call: `path=legacy\|multiblock\|tilemax batches=B: out_idx IDENTICAL, last-batch scores BIT-IDENTICAL (binding rows, n_eq>need rows, v==0 rows, ...)`. It synchronises and allocates `T x max_groups x 4 + T x idx_width x 4` B (a score matrix for the legacy scorer and an index matrix: the production path reuses `qsa_ws`): at 512k use `--chunk 4096`. Skipped under graph capture (`TENYAK_GRAPH_MAX_T=0`) | cuda/qsa | no | `TENYAK_QSA_EXACTCHECK` |
| `qsa-exactcheck-min-pos` | integer >= 0 | the smallest row position `qsa-exactcheck` checks | cuda/qsa | no | `TENYAK_QSA_EXACTCHECK_MIN_POS` |
| `qsa-idx` | path | inject this indexer-selection file into the run (a check's A/B of the QSA index) | engine/qwen4 | yes | `TENYAK_QSA_IDX` |
| `qsa-idx-dir` | path | inject the indexer-selection files of this directory into the run | engine/qwen4 | yes | `TENYAK_QSA_IDX_DIR` |
| `qsa-selfcheck` | integer >= 1 | indexer scores vs the legacy FMA scorer `k_qsa_score` (the tiled / mma scorers at T >= 32, the decode scorer at T < 32), and selections vs the **lowest-index** `bsearch` select (so rows with more ties at the threshold than slots to fill differ by design; differing rows get an fp64 exact top-k). Not a bit-exact oracle for the select: use `TENYAK_CHECK=qsa-exactcheck`. Skipped under graph capture, so set `TENYAK_GRAPH_MAX_T=0` for a decode | cuda/qsa | no | `TENYAK_QSA_SELFCHECK` |
| `qsa-tc-selfcheck` | integer >= 1 | TC attention, compacted vs uncompacted: for N calls, rerun with the identity entry list (the unpacked kernel) and report how far the packed output is | cuda/qsa | no | `TENYAK_QSA_TC_SELFCHECK` |
| `reset-poison` | all (or bare) | a slot reset fills KV rows and pooled keys (bare) or every state buffer (`all`) with NaN; output must not change with the bare key | engine/core | yes | `TENYAK_RESET_POISON` |
| `router-dir` | path | inject the router-weight files of this directory into the run (a check's A/B of the MoE router) | engine/core | yes | `TENYAK_ROUTER_DIR` |
| `tokcache-check` | flag | encode every chat segment again and compare with the token cache; a difference logs `token cache MISMATCH` and uses the fresh ids | tokenizer | no | `TENYAK_TOKCACHE_CHECK` |

### Build and launcher variables

| variable | type | default | effect | scope / class | owner | expires | numerics |
|---|---|---|---|---|---|---|---|
| `TENYAK_COLD_INNER` | switch (1) | 0 | `tools/coldboot` and `tools/coldboot-repeat` re-exec themselves under `tools/gpu --exclusive` with this set: it marks the inner run | launcher / internal | tools/gate | stable | no |
| `TENYAK_GATE_INNER` | switch (1) | 0 | set by `tools/gate` when it re-execs itself under `tools/gpu --exclusive`: the inner gate runs with the lease descriptors it was handed | launcher / internal | tools/gate | stable | no |
| `TENYAK_GPU_LEASE` | switch (0) | 1 | `tools/gpu` hands its lease descriptors to the gate; `0` bypasses the lease (debugging only) | launcher / internal | tools/gate | stable | no |
| `TENYAK_KERNEL_DIR` | path | this checkout's `kernels/` | read the kernels from another directory (a frozen snapshot) | build / build | cuda/build | stable | yes |
| `TENYAK_KERNEL_FILES` | list (a comma separated list of file names or prefixes) | every `.cu` in the kernel directory | pin a subset; an entry ending in `*` is a prefix (`tenyak_skinny*` = the dispatcher and its 8 shards; a list naming `tenyak_skinny.cu` alone fails at link time, as does one that omits a file another calls) | build / build | cuda/build | stable | yes |
| `TENYAK_NVCC_CACHE` | path | `target/tenyak-nvcc-cache` | cache directory for the content-addressed nvcc objects (shared by every profile of that target dir; `rm -rf` it to clear, a full kernel set is ~12 MB) | build / build | cuda/build | stable | no |
| `TENYAK_NVCC_FLAGS` | text | none | extra nvcc arguments (space separated), e.g. `-DSK_UNROLL=4` (part of the cache key) | build / build | cuda/build | stable | yes |
| `TENYAK_NVCC_JOBS` | integer (>= 1) | one per core | parallel nvcc runs | build / build | cuda/build | stable | no |

### Not environment variables

| variable | type | default | effect | scope / class | owner | expires | numerics |
|---|---|---|---|---|---|---|---|
| `TENYAK_KVQ_FAULT` | integer (0 (off), 1, 2, 3) | 0 | compile-time fault injection for the KV quantiser's end-to-end quality gate: build with `-DTENYAK_KVQ_FAULT=n` (`1`, `2` and `3` each corrupt the scale or the split differently); it is not an environment variable | build / build | cuda/build | stable | yes |
| `TENYAK_MOE_PIPE_BM` | integer (none: the reader was removed) | 128 | the pipelined MoE tile height this knob used to A/B (issue #29). `k_moe_gemm_pipe` hardcodes `#define TP_BM 128`, so a smaller tile only changed the sort and the tile count while the kernel still walked 128-row blocks; there is no way to honour a smaller tile without templating the kernel, so the knob is gone rather than left as a footgun. This also invalidates #29's "BM=64 is 12.4% slower": that A/B ran through this path | engine / internal | cuda/moe | stable | no |
<!-- knobgen:end -->
