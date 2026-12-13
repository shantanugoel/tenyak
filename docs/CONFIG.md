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
`./target/release/memplan M --slots N --len L [--kv-cache-gb G] [--kv-cache-dtype T]`
prints the memory plan for any combination (built with `cargo build --release --workspace`).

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
| `--prefix-cache-gb G` | none | a RAM store of G GiB for prefixes evicted from slots, so more conversations stay warm than there are slots |
| `--prefix-store-dir DIR` | none | `O_DIRECT` disk spill tier for the prefix store (must be on an `O_DIRECT`-capable filesystem, not `tmpfs`); works with `--prefix-cache-gb G` (L2 write-behind) or `--prefix-cache-gb 0` (disk-only) |
| `--prefix-store-gb G` | 64 | byte budget in GiB for `--prefix-store-dir` |
| `--prefix-store-ttl S` | 604800 | TTL in seconds for disk prefix entries (7 days; 0 disables expiry) |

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
fingerprint matches).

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

## Environment

| variable | default | what it does |
|---|---|---|
| `TENYAK_DFLASH=DIR` | found | the [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) checkpoint (faster than the MTP head, still exact). `tenyak-serve` finds `<model>/dflash2` or `<model>/../dflash2` by itself (see Speculative decoding); the check and bench binaries use DFlash2 only when this is set |
| `TENYAK_SPEC_K=N` | 2 | single-stream MTP draft length (max 7); `0` turns speculation off (MTP, DFlash2 or DSpark) |
| `TENYAK_SPEC_MULTI=0` | on | speculate only when one request is decoding |
| `TENYAK_DECODE_STEPS=N` | 2 | steps of the decoding requests alone between steps that carry prefill rows, while both kinds are live; `0` puts the decoders back into the prefill steps (one token per ~0.4 s step). Higher favours decode over time to first token |
| `TENYAK_HOLD=0` | on | ignore a running `tenyak-hold` |
| `TENYAK_TOKCACHE_MB=N` | 64 | `tenyak-serve` keeps the token ids of chat segments already encoded (text plus ids, cleared when full), so a later turn encodes only what is new: ~20 ms → under 1 ms at 64k tokens; `0` turns it off |
| `TENYAK_DSPARK_FOLD_CACHE=0` | on | don't cache the DSpark drafter's folded head on disk (`$TENYAK_CACHE_DIR`, else `$XDG_CACHE_HOME/tenyak`, else `~/.cache/tenyak`); it saves ~1.3 s of every Inkling start |
| `TENYAK_LOAD_TRACE=1` | off | print the time of each engine-load stage |
| `TENYAK_SKIP_MEMGUARD=1` | off | skip the startup check that refuses a configuration (Qwen4 or Inkling) or a prefix cache that does not fit `MemAvailable` |
| `TENYAK_INKLING_ATTN_RES=ref` | batched | Inkling-2-Mini's loop-state kernels (`k_attn_res`, `k_cross_pass_msgs_layer`, `k_msg_gate_prep`) run the original serial-reduction kernels instead of the batched ones (#66). Both produce the same bits (`inkattncheck`); the switch exists for A/B runs and for the check |
| `TENYAK_INKLING_MOED_MAX_T=N` | 16 | Inkling-2-Mini runs its expert GEMMs for up to N rows per forward with the memory-bound decode kernels (`k_moed_*`) instead of the tensor-core GEMM (#66). 16 = `SPEC_MAX_ROWS`, so plain decode and every speculative verify batch take the same kernels and speculation stays bit-identical to plain decoding. `0` restores the tensor-core path. Values 1..15 are refused at start-up (a verify batch would run on a different kernel than plain decode); any forward of up to N rows takes them, a short prompt or the last chunk of a prefill included; values above 16 are for checks (`forwardcheck` at 32). The two paths differ in rounding (the decode kernels sum in f32 per row; the GEMM accumulates in its MMA order), not in format: the gate's `decode experts` rows bound the end-to-end difference |

## Engine tuning and debugging

For benchmarks, checks and A/B measurements; the defaults are the measured
best. The `TENYAK_QSA_*SELFCHECK` checks are how the tensor-core QSA path is
validated ([`DEVELOPING.md`](DEVELOPING.md)).

| variable | default | effect |
|---|---|---|
| `TENYAK_MTP` | auto | force the MTP head on/off. Unset: the check and bench binaries load it unless `TENYAK_DFLASH` is set (3.5 GiB saved); `tenyak-serve` decides with `--drafter` and lets this override only under `auto` |
| `TENYAK_DFLASH_CTRL=0` | on | drop the DFlash2 draft's control-token `lm_head` slice (ids 248044+: `</think>`, `<tool_call>`, `<|im_end|>`...), as before #25; a measurement knob |
| `TENYAK_DFLASH_FP8=1` | off | FP8 DFlash2 drafter and draft `lm_head` slice: 8.0% faster at 1 stream, acceptance unchanged, still exact |
| `TENYAK_DFLASH_BLOCK` | 8 | DFlash2 block length (drafts up to block − 1), 2..8 |
| `TENYAK_DF_TAU` | 0.3 | verify a DFlash2 draft while its confidence product stays ≥ this; 0 verifies the whole block |
| `TENYAK_DSPARK_TAU` | 0.25 | the same cut-off for Inkling-2-Mini's DSpark drafter |
| `TENYAK_MTP_CTRL=0` | on | drop the MTP head's control-token `lm_head` slice (ids 248044+) from its draft vocabulary; a measurement knob (the DFlash2 one is `TENYAK_DFLASH_CTRL`) |
| `TENYAK_MTP_DRAFT_VOCAB` | per request | force the draft `lm_head` column count |
| `TENYAK_LOOKUP=1` | off | prompt lookup (#61): a per-request 4-gram index over the prompt and the output proposes up to `TENYAK_LOOKUP_K` tokens that the 16-row verify checks next to (or instead of) the drafter's. Exact: the request's own pick decides. Opt-in: +16% on a Rust edit, +7% on a Python edit, 0 to +1% on a file rewrite, −4% on a unified diff, ±0 on prose and code chat (see `docs/research/README.md`). Qwen4 only |
| `TENYAK_LOOKUP_MIN` | 6 | shortest match (tokens) that may propose |
| `TENYAK_LOOKUP_K` | 15 | longest lookup draft (1..15; a draft wider than 7 needs the page of KV it would write: with `--kv-cache-gb` it is trimmed to 7 otherwise) |
| `TENYAK_LOOKUP_SKIP_DRAFT=1` | off | skip the model drafter when a strong lookup match (≥ 16 tokens) has been right (acceptance estimate ≥ 0.9): one forward fewer, no fallback; +0.4% in the measurements, within noise |
| `TENYAK_SPEC_ROWS` | 16 | cap on one multi-stream verify's rows (16 = `ROW_INVARIANT_MAX_T`, the row-invariant maximum) |
| `TENYAK_SPEC_COST=A,B` | measured | the multi-stream planner's step cost model |
| `TENYAK_SPEC_MTP_K` | 2 at ≤ 2 streams, else 1 | MTP drafts per stream in a multi-stream step |
| `TENYAK_SPEC_TRACE=1` | off | log every speculative step's plan and acceptance |
| `TENYAK_SPEC_REPLAY=forward` | stateful | undo a rejected draft with a full trunk forward (slow control) |
| `TENYAK_KV_CACHE_GB` / `TENYAK_KV_DTYPE` | off / `bf16` | `--kv-cache-gb` / `--kv-cache-dtype` for benches and checks |
| `TENYAK_WARM` | 1 | cold start: `0` promote on demand, `1` bounded-window prefetch + promote, `2` prefault everything (a control, expected to lose) |
| `TENYAK_STAGED` | `direct` | weight promotion: `direct` (O_DIRECT → pinned → DMA), `buffered`, `0` (plain memcpy) |
| `TENYAK_SLICED` | on | `0` promotes stacked expert tensors whole instead of per expert |
| `TENYAK_NGRAM_THREADS` | 8 | n-gram gather threads |
| `TENYAK_NGRAM_PREFETCH` | 1 | the scheduler queues readahead for each prompt's next chunk of n-gram rows while the GPU works on this one; `0` turns it off |
| `TENYAK_NGRAM_MIN_ROWS_PER_THREAD` | 64 | rows per thread before the gather fans out (8 for a table that does not fit in page cache) |
| `TENYAK_NGRAM_DIRECT=1` | off | O_DIRECT n-gram reads: frees no usable RAM, −6.5% |
| `TENYAK_CUDA_BLOCK=1` | off | blocking stream sync instead of spin: ~2% slower |
| `TENYAK_LOGITS_THREADS` | 1 | threads widening the bf16 logits staging to f32 |
| `TENYAK_PDL=0` | on | launch without programmatic dependent launch (for attribution) |
| `TENYAK_GRAPH_MAX_T` | 64 | largest row count replayed as a CUDA graph |
| `TENYAK_SKINNY_MAX_M` | 16 | largest M on the skinny (one-weight-stream) GEMM; `0` = cuBLASLt for every dense GEMM. 1..15, and 0 while speculating, are refused at start-up (they break speculative == plain), as is a value that is not a non-negative integer |
| `TENYAK_CODED` | `1` | lossless 12-bit coded copy of the dense BF16 decode weights (`lm_head`, GDN `in_proj_qkv`/`in_proj_z`/`out_proj`, QSA `q_proj`/`o_proj`, PLE key/value, MTP and DFlash heads) and of the hyper-connection `input_mix_weight_down` / `_up` of every layer and the final mixer (read by the decode-sized HC kernels, T ≤ 16; held to a 4 % raw-block rule instead of the 1 % of the GEMM matrices): `0` off; `1` pack after the first forward on a side stream and use it for decode GEMMs with M ≤ 16 (≤ 8 on the KS=2 shapes), and only for matrices whose coded rows are smaller than raw (K split × blocks × 1,552 B < 2K; a block holds 1,024 weights and the K split follows the row count, so e.g. K = 2,304 grows and stays raw); `force` pack synchronously right after the first forward and lift the shape and byte thresholds, so the tiny test models are coded (the escape and raw-block rule still applies; tests); `zero-trailer` is `force` with the escape trailers zeroed (negative control: must diverge). Coding turns itself off, logged once as `[coded] off for this run: ...`, when the slab would cut the expert warm budget below the weights or leave less than the 4 GiB memory margin; its hyper-connection part goes first and alone, logged as `[coded] hc off for this run: ...` with the dense copy still on, when the box would keep less than the 8 GiB floor of the presets (plus 1 GiB for what still falls after the pack starts: provisional, the one measured warm-to-min drop is 0.43 GiB, pending the re-run of the max-context rows); MTP-head weights the store does not warm (DFlash2, `TENYAK_MTP=0`) get no coded copy. The raw weights stay resident, prefill and M > 16 read them, and every output is bit-identical to the BF16 path. Costs about 0.76 × the dense bytes of extra resident memory (2.80 GiB dense + 0.68 GiB hyper-connection on Qwen4 with the MTP head, ≈ 2.76 + 0.66 GiB when the drafter is DFlash2; the slab is taken out of the expert warm budget) |
| `TENYAK_MOE_DECODE_MAX_T` | 16 | largest T on the fused small-T MoE path; `0` = the grouped tensor-core GEMM. 1..15, and 0 while speculating, are refused at start-up (they break speculative == plain), as is a value that is not a non-negative integer |
| `TENYAK_MOE_NARROW_MAX_T` | 255 | largest T on the narrow (BM=16) MoE tile |
| `TENYAK_MOE_PIPE_MIN_T` | 256 | smallest T on the pipelined grouped MoE GEMM |
| `TENYAK_HC_FUSED_MIN_T` | 512 | smallest T on the fused hyper-connection kernels (`TENYAK_HC_FUSED=0` disables them) |
| `TENYAK_HC_SMALL_MAX_T` | 16 | largest T on the decode-sized HC kernels; `0` = the unfused hyper-connection path. 1..15, and 0 while speculating, are refused at start-up (they break speculative == plain), as is a value that is not a non-negative integer |
| `TENYAK_LT_TUNE`, `TENYAK_LT_CACHE` | on | cuBLASLt autotuning and its plan cache |
| `TENYAK_GDN_CHUNK2` | on | `0` uses the older GDN chunk kernel |
| `TENYAK_QSA_SCORER` | `mma` | `tiled` / `old` select the CUDA-core indexer scorers; `old` also turns off the decode scorer (T < 32), so `k_qsa_score` serves every row count |
| `TENYAK_QSA_MMA_CHUNK` | ~512 blocks | group split of the tensor-core scorer |
| `TENYAK_QSA_TC_COMPACT` | on | `0` disables per-warp selection compaction in TC attention |
| `TENYAK_QSA_SELFCHECK=N` | off | indexer scores vs the legacy FMA scorer `k_qsa_score` (the tiled / mma scorers at T >= 32, the decode scorer at T < 32), and selections vs the **lowest-index** `bsearch` select (so rows with more ties at the threshold than slots to fill differ by design; differing rows get an fp64 exact top-k). Not a bit-exact oracle for the select: use `TENYAK_QSA_EXACTCHECK`. Skipped under graph capture, so set `TENYAK_GRAPH_MAX_T=0` for a decode |
| `TENYAK_QSA_EXACTCHECK=N` | off | the first N indexer calls (whose largest position is `>= TENYAK_QSA_EXACTCHECK_MIN_POS`, default 0) also run the pre-batching scorer launch and the legacy `k_qsa_select`, and compare `out_idx` byte for byte with what the production path wrote, plus the production scores (and tile maxima) of the last row batch. One line per call: `path=legacy\|multiblock\|tilemax batches=B: out_idx IDENTICAL, last-batch scores BIT-IDENTICAL (binding rows, n_eq>need rows, v==0 rows, ...)`. It synchronises and allocates `T x max_groups x 4 + T x idx_width x 4` B (a score matrix for the legacy scorer and an index matrix: the production path reuses `qsa_ws`): at 512k use `--chunk 4096`. Skipped under graph capture (`TENYAK_GRAPH_MAX_T=0`) |
| `TENYAK_QSA_TC_SELFCHECK=N` | off | TC attention, compacted vs uncompacted |
| `TENYAK_QSA_ATTN_SELFCHECK=N` | off | TC attention vs the FMA `k_qsa_attn` |
| `TENYAK_QSA_SELECT` | `auto` | `auto`: multi-block select for T <= 32 rows (decode, verify) from `TENYAK_QSA_MB_MIN_GROUPS` groups, tile-max select for T >= 64 rows (every setting row-batches T >= 64: see `TENYAK_QSA_SCORE_WS_MIB`) from `TENYAK_QSA_TM_MIN_GROUPS` groups, the one-block-per-row `k_qsa_select` otherwise; `legacy`: that kernel everywhere (the oracle); `force`: the new selects at any size (tests, the tiny model); `bsearch`: the 32-pass threshold search (lowest-index ties). Every setting except `bsearch` produces the same `out_idx` bit for bit |
| `TENYAK_QSA_MB_MIN_GROUPS` | 8192 | smallest `max_groups` (32k context) that takes the multi-block select |
| `TENYAK_QSA_MB_SLICE` | 4096 | groups per multi-block slice; blocks per row = ceil(max_groups / slice), at most 64 and `256 / T` |
| `TENYAK_QSA_TM_MIN_GROUPS` | 8192 | smallest `max_groups` that takes the tile-max select |
| `TENYAK_QSA_SCORE_WS_MIB` | 512 | the indexer scores T rows in batches that fit this many MiB of score (and tile-max) buffer, a multiple of 64 rows; `qsa_ws` is sized with it |
| `TENYAK_QSA_SCORE_GPB` | 64 | fewest groups per block of the legacy CUDA-core `k_qsa_score` launch: the fallback for shapes without a decode or tiled instance, `TENYAK_QSA_SCORER=old`, and the `TENYAK_QSA_SELFCHECK` reference. The decode scorer (T < 32) sizes its grid from its own occupancy and ignores it; the tiled and tensor-core scorers chunk by themselves |
| `TENYAK_QSA_TIMING=1` | off | cudaEvent split of the indexer into pool, score and select; it synchronises, so at decode it needs `TENYAK_GRAPH_MAX_T=0` |
| `TENYAK_MROPE=0` | on | plain positions for image rows (measures M-RoPE's effect) |
| `TENYAK_MROPE_POOL=1`, `TENYAK_MROPE_TRACE=1` | off | start the image rotary pool at one row (exercises growth); log where image rows land |
| `TENYAK_TOKCACHE_CHECK=1` | off | encode every chat segment again and compare with the token cache; a difference logs `token cache MISMATCH` and uses the fresh ids |
| `TENYAK_GRAMMAR_TRACE=1` | off | log each constrained request's mask counts and times |
| `TENYAK_RESET_POISON` | off | a slot reset fills KV rows and pooled keys (`1`) or every state buffer (`all`) with NaN; output must not change with `1` |
| `TENYAK_MAX_LAYERS` | all | run only N layers (forward then returns **empty logits**) |
