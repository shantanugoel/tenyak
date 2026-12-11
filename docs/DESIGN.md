# tenyak — design notes

tenyak is an inference engine for the NVIDIA DGX Spark (GB10). This document
covers its first model, **Qwen/Qwen4-35B-A3B**, run with unquantized BF16
weights and checked against the upstream Hugging Face implementation, and its
FP8 release (§2.2); the machine facts in section 1 apply to every model.

Written before the implementation: the architecture analysis still holds, but
the plans and estimates are history. `docs/bench/qwen4-35b-a3b.md` has what was built and
measured.

---

## 1. The machine

Measured on this box (`lscpu`, `nvidia-smi`, `/proc/meminfo`):

| Thing | Value |
|---|---|
| GPU | NVIDIA GB10, compute capability **12.1** (sm_121), CUDA 13.0 |
| CPU | 20 cores: 10× Cortex-X925 + 10× Cortex-A725 (aarch64) |
| Memory | **121.6 GiB unified** LPDDR5x, shared CPU+GPU, **273 GB/s** nominal |
| Disk | 3.7 TB NVMe, 2.0 TB free |
| Swap | none |
| Toolchain | `nvcc` at `/usr/local/cuda-13.0/bin/nvcc`, rustc 1.100, zig 0.17.1 |

The GB10 has **no separate VRAM**. GPU allocations and CPU allocations come
out of the same 121.6 GiB pool, and both read it at the same ~273 GB/s. So
there is exactly one fast tier (DRAM) and one slow tier (NVMe).

Published calibration for this exact platform (arXiv 2611.20289, "Benchmarking
LLM Inference on Desktop-Scale NVIDIA Grace Blackwell Clusters"):

* Dense-model decode reaches **216–244 GB/s effective weight-read bandwidth**
  (1.12–1.27× the theoretical time to read weights once at 273 GB/s).
* A comparable 35B-A3B MoE in BF16 measures **34 ms inter-token latency at
  concurrency 1** (~29 tok/s) and **154 tok/s peak** at high concurrency.
* MoE checkpoints need only 0.11–0.52× of their full-weight read time,
  because only active experts are touched.

Those numbers are the bar. A custom engine should beat 34 ms/token at c=1 and
154 tok/s aggregate.

## 2. The model

`config.json` + `README.md` + upstream `modeling_qwen4_moe.py` (the correctness
spec). It is **not** a conventional MoE transformer.

```
Qwen4MoeForConditionalGeneration   56.8B params BF16 = 113.6 GB (33 shards)
├── visual            27-layer ViT, hidden 1152, patch 16, merge 2   (~0.4B)
└── language_model    40 layers = 10 × [3× GatedDeltaNet → MoE, 1× QSA → MoE]
    ├── embed_tokens   248320 × 2048                                  (0.51B)
    ├── lm_head        248320 × 2048, untied                          (0.51B)
    ├── PLE @ layer 2  n-gram hashed embedding, 16 heads × 128 dim   (20.5B)
    ├── GDN ×30        32 V heads / 16 QK heads, head_dim 128, conv k=4
    ├── QSA ×10        16 Q / 2 KV heads, head_dim 256, RoPE on 64 dims
    │                  indexer: 4 Q heads / 1 KV head, dim 128, budget 2048
    ├── MoE ×40        256 experts top-8 + 1 shared, intermediate 512
    ├── hyper-conn ×80 4 residual streams, rank-256 gate
    └── mtp            1 extra layer (transformers ignores it; vLLM uses it)
```

Verified against the checkpoint (`model.safetensors.index.json`, 1466 tensors,
all BF16):

| Tensor | Shape |
|---|---|
| `...layers.N.mlp.experts.gate_up_proj` | `[256, 1024, 2048]` |
| `...layers.N.mlp.experts.down_proj` | `[256, 2048, 512]` |
| `...layers.N.linear_attn.in_proj_qkv.weight` | `[8192, 2048]` (q 2048 + k 2048 + v 4096) |
| `...layers.N.self_attn.q_proj.weight` | `[8192, 2048]` (16 heads × 256 × **2**: query + gate) |
| `...layers.N.self_attn.indexer.index_qk_proj.weight` | `[640, 2048]` ((4+1) × 128) |
| `embed_tokens.weight`, `lm_head.weight` | `[248320, 2048]`, untied |
| `...layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` | `[1250028, 128]` each |
| `mtp.fc_embedding.weight`, `mtp.fc_hidden.weight` | `[2048, 2048]` |

The n-gram table is stored as **128 equal contiguous shards** of the padded
vocabulary: 128 × 1,250,028 = 160,003,584 rows (= 512 × 312,507, so already
divisible by `make_ngram_vocab_size_divisible_by`). Each token needs 16 rows of
128 dims, which land in 16 different shards — so a gather is 16 reads spread
across 16 shards, not one contiguous read. PLE lives on `layers[1]`
(`ple_layer_ids: [2]` is 1-based).

MTP is a full QSA layer (`mtp.layers.0.self_attn.*` incl. its own indexer, plus
`mtp.layers.0.mlp.*` with its own 256-expert MoE) with `pre_fc_norm_embedding` /
`pre_fc_norm_hidden` and `fc_embedding` / `fc_hidden` projections, and no
dedicated embeddings or LM head (`mtp_use_dedicated_embeddings: false`).

Parameter budget (BF16 bytes):

| Part | Params | Bytes |
|---|---|---|
| n-gram embedding table | 20.5B | **41 GB** |
| routed experts (40×256×3.15M) | 32.2B | **64.4 GB** |
| everything else (attn, GDN, HC, embeds, MTP, vision) | ~4.1B | ~8 GB |
| **total** | **56.8B** | **113.6 GB** |

Active per token: 8 routed experts × 40 layers = 1.01B, plus shared expert
0.13B, plus dense ~2.8B ≈ **3.9B params = 7.8 GB of weight traffic per token**.

### 2.1 The parts that are easy to get wrong

**Gated DeltaNet (30 of 40 layers).** `in_proj_qkv` → depthwise causal conv1d
(k=4, 8192 channels, SiLU) → split q/k/v → `beta = sigmoid(in_proj_b)`,
`g = -exp(A_log) * softplus(in_proj_a + dt_bias)` → gated delta rule with
**L2-normalized q and k** and q scaled by `head_dim^-0.5` → `RMSNormGated`
(output gate type is **sigmoid**, applied as `silu`-style norm-then-gate:
`norm(x) * w * sigmoid(z)`) → `out_proj`. Recurrent state is
`[32 v_heads, 128, 128]` **fp32**, i.e. **60 MiB per stream**, fixed size
regardless of context length. Prefill uses the chunked UT-transform form
(chunk 64); decode uses the per-token recurrent form. Both must agree.

**Qwen Sparse Attention (10 layers).** The indexer builds *pooled key blocks*
of `compress_ratio=4` tokens: mean of raw indexer keys → `k_layernorm` → RoPE
rotated to the **first member's** position. Query keys are scored
`relu(q·k).sum over 4 heads / sqrt(128)`, then the top `budget/group_size = 512`
blocks (2048 tokens) plus the incomplete tail block are selected. Main
attention then runs over just those. Note the attention also has a **gate**:
`q_proj` outputs `2 × head_dim` per head; the second half is a sigmoid gate
applied to the attention output before `o_proj`.

**mRoPE.** `partial_rotary_factor = 0.25` → 64 rotary dims of 256, θ=1e7,
`mrope_section = [11,11,10]`, **interleaved** recomposition (H and W
frequencies are strided into the T frequencies every 3rd slot). For text-only
input all three position rows are equal, so this collapses to plain RoPE and the
engine uses the plain table. An image's merged token `k` (grid `lh × lw`,
starting at rotary position `s`) gets `(s + k/(lh·lw), s + (k/lw) % lh, s + k % lw)`,
and the text after it continues at `s + max(lh, lw)`. The engine keeps a
per-row *rotary* row (`ws.rope_pos`) separate from the KV row (`positions`):
text rows map to the plain table at `row + delta`, image rows to a pool
after the plain table, filled by `plan_image_rope` when the image is prefilled.
The pool is shared by the slots, starts with room for one largest image per
slot (4 × 1024 rows = 2 MiB by default), takes first fit among the live
images' rows, and doubles (re-capturing graphs) only when more image tokens
are live at once; a sequence's rows are freed when its slot is reused. Attention, the QSA indexer (which also stores the
rotary row of each pooled group's start) and the MTP head all read the rotary
row. `TENYAK_MROPE=0` turns this off (plain positions for image rows), for
measuring what it buys: mean |Δlogit| against HF bf16 is 0.50 with it, 0.63
without.

**n-gram PLE at layer 2.** 16 hash heads. For n ∈ {2,3}:
`mixed = t0*m0 ^ t1*m1 [^ t2*m2]` in u64, then `row = mixed % prime_h + offset_h`,
where each head's modulus is the (h+1)-th prime above 10,000,000. Multipliers
come from a splitmix64 construction seeded by `config.seed + 10007*ple_layer_index`.
Tokens before a segment start (and after an EOS) read as EOS. Each token
touches **16 rows × 128 dims × 2 B = 4 KiB**. Then: `key_proj`/`value_proj`
(2048→8192 / 2048→2048), per-stream grouped RMSNorm, a signed-sqrt gate
(`sqrt(|s|.clamp_min(1e-6)) * sign(s)`), and a depthwise conv dilated by
`ngram_size=3` with kernel 4 (state length 9) plus SiLU.

**Hyper-connections.** The residual is 4 streams × 2048 wide. Each sublayer does
`hc_norm` (grouped RMSNorm, group = 2048) → `silu(down/4)` → `sigmoid(up)` →
mean over streams to get the block input; and `2*sigmoid(inject/4)` per stream
to write the block output back. There are two of these per layer (attention and
MoE), plus a final `use_combine=False` mixer.

**RMSNorm convention.** `Qwen4MoeTextRMSNorm` weights are stored **zero-centred**
and applied as `x * rsqrt(mean(x²)+eps) * (1 + w)`, computed in fp32.

**MTP.** `_keys_to_ignore_on_load_unexpected = [r"^mtp\."]` — the checkpoint
ships MTP weights that upstream transformers does not load. vLLM's day-0 blog
says the MTP layer "proposes 3 draft tokens per decode step". Semantics must be
taken from vLLM's implementation; treat as phase 2.

### 2.2 Weight formats (added with Qwen/Qwen4-35B-A3B-FP8)

A checkpoint's format is read from the checkpoint itself, at three levels, and
anything the engine does not implement is refused at load, never run:

1. **`config.json` `quantization_config`** (`QuantConfig::validate`): only
   `fp8` with E4M3 weights, fp32 `weight_scale_inv` and a `[128, 128]` block
   is accepted. Other methods, block sizes, per-tensor weight scales, UE8M0
   scales and static activation scales are errors.
2. **The store's layout adapters** (`tenyak_model::layout`). A checkpoint
   that stores routed experts per expert (`experts.{e}.gate_proj.weight`, …,
   as the FP8 release and the oracle's `tiny-model` do) is presented as the
   stacked tensors the kernels index (`experts.gate_up_proj [E, 2I, H]` =
   each expert's gate rows then up rows; `experts.down_proj [E, H, I]`), and
   their block scales as `experts.gate_up_proj_scale_inv [E, 2⌈I/128⌉,
   ⌈H/128⌉]` / `experts.down_proj_scale_inv [E, ⌈H/128⌉, ⌈I/128⌉]`. A fused
   tensor is a list of file byte ranges (`Piece`s); nothing is copied until
   promotion, which reads the pieces into one contiguous device allocation
   (small pieces, like the 256-byte scales, are packed into one staging DMA).
   Per-expert residency works as before; a slice is one expert when an
   expert is whole 2 MiB mapping granules and `per` experts when it is
   smaller (FP8 `down_proj` is 1 MiB: two experts per slice). The holder
   exports and imports fused tensors like any other.
3. **The weight registry** (`weights.rs`) checks every tensor's dtype as well
   as its shape. Routed experts are `ExpertFormat::Bf16` or
   `ExpertFormat::Fp8Block`; everything else must be BF16, so a future
   checkpoint that quantises, say, attention fails here until that path
   exists.

**FP8 numerics.** A weight is used as `bf16(f32(q) · s)` — exactly what
transformers' `Fp8Dequantize` produces — and multiplied with BF16
activations in the BF16 kernels' order: `k_moed_up_fp8` / `k_moed_down_fp8`
(decode and verify, T ≤ 16) give each lane the same 8 elements and the same
`fmaf` chain as `k_moed_up` / `k_moed_down`, and `k_moe_gemm_pipe_fp8` (every
larger T) streams E4M3 B tiles through `cp.async`, dequantises each stage
once into the BF16 tile layout of `k_moe_gemm_pipe`, and runs its mma loop
unchanged. They are therefore **bit-identical to the BF16 kernels on the
dequantised weights** (`moefp8check`), and everything proven of the BF16 path —
row invariance for speculative verification, determinism — carries over.
Upstream's FP8 GEMMs also quantise activations per token group (W8A8,
`activation_scheme: dynamic`); that is a speed device of those kernels, not
part of the model, and it is not reproduced. The n-gram table's E4M3 rows are
dequantised in the host gather through a 256-entry table of
`bf16(e4m3(q) · weight_scale)` (upstream's `FP8Embedding`), so the engine's
PLE path sees BF16 rows as before and the table costs half the page cache.

Why only the experts: they are 30 of the 37 resident GiB and the only weights
FP8 shrinks in this checkpoint. Decode reads 1.0 GB less per token
(−4.5 ms); a 16384-row prefill chunk stays bound by the dense GEMMs and BF16
tensor-core math, so prefill is about BF16's. A W8A8 FP8-MMA expert GEMM
would raise prefill further at the cost of activation rounding; it would have
to be opt-in and measured against this path.

## 3. Memory plan — the central decision

### 3.0 Measured memory hierarchy (this box)

`crates/tenyak-cuda/src/bin/{zerocopy,tiers}.rs` measure the real numbers:

| Path | Measured |
|---|---|
| NVMe cold `pread`, 1 thread | **1.26 GB/s** |
| NVMe cold `pread`, 8 threads | **2.78 GB/s** |
| page-cache warm `pread` | 28.7 GB/s |
| GPU read, `mmap` + `cudaHostRegister` (zero-copy) | **162.8 GB/s** |
| GPU read, anonymous pinned host | 135.1 GB/s |
| GPU read, device memory | **221.9 GB/s** |
| pinned host → device copy | 51.2 GB/s |
| cold n-gram gather (16 × 4 KiB random) | 3.93 ms/token (1 thread) → **0.71 ms** (8 threads) |
| warm n-gram gather | 0.014 ms/token |

Two conclusions that drive the design:

1. **Zero-copy works.** `cudaHostRegister` succeeds on file-backed `mmap`, and
   the host and device pointers are *identical* — the GPU reads the same
   physical pages, so there is no copy and no duplicate RAM. This is what makes
   `mmap`'d safetensors usable directly.
2. **Mapped host memory is ~26% slower than device memory** (163 vs 222 GB/s),
   and this is *not* about file-backed pages — anonymous pinned host is slower
   still (135 GB/s). It is the host access path. So weights should end up in
   device memory, and mapped host is the fast-start fallback.

The disk is the real limit: 1.3–2.8 GB/s means **113.6 GB cannot be loaded
quickly**, and a first token that touches 7.6 GB of weights costs 3–6 s cold.

### 3.1 Budget

113.6 GB of weights against 121.6 GiB of RAM. If everything is resident:

```
121.6 GiB total
-105.8 GiB weights
-  ~6   GiB OS + activations + CUDA context
=  ~10   GiB for KV cache and recurrent state
```

Cache cost per token, derived from the config:

| Structure | Bytes/token |
|---|---|
| QSA K+V (10 layers × 2 heads × 256 × 2 × 2 B) | 20 KiB |
| indexer pooled keys (10 layers × 128 × 2 B / 4) | 0.6 KiB |
| **total** | **~20.6 KiB/token** |

plus a **fixed 60 MiB fp32 GDN state + ~1.5 MB conv state per stream**.

So fully-resident weights leave room for ~0.5M tokens of KV: a handful of
streams at 32K, and *no* way to serve many streams at long context. That fails
the "many parallel streams with full context" requirement.

**The fix is the n-gram table.** It is 41 GB, it is accessed 4 KiB per token at
16 random places, and it is only read at one layer. Keep it `mmap`'d from NVMe
and never pin it:

```
121.6 GiB total
- 67.6 GiB resident weights (experts 60 + rest 7.6)
-  ~6   GiB OS + activations
= ~48   GiB for KV + state  →  ~2.3M tokens BF16 KV
                            →  ~6M tokens if KV is NVFP4
```

The n-gram table stays in the page cache, which the kernel evicts under
pressure, while resident weights are unswappable (swap is off). A cold gather
costs 0.71 ms/token with 8 reader threads — 2% of a 34 ms decode step — and
0.014 ms once those rows are cached.

**Loader policy (three tiers).**

1. **Boot:** `mmap` all 33 shards. Nothing is read or copied, so the process is
   serving immediately. `cudaHostRegister` the weight regions so they are
   GPU-addressable zero-copy.
2. **Background warm:** copy tensors page-cache → device memory at 51 GB/s
   (device memory is 26% faster to read), then `madvise(MADV_DONTNEED)` the
   source so the pages are not double-counted. Copy order: dense weights first
   (8.2 GB), then experts by layer. The copy is only as fast as the disk can
   supply uncached pages, so this runs at 1.3–2.8 GB/s on a cold boot and at
   51 GB/s once cached.
3. **n-gram table:** never copied. Per token, `pread` the 16 rows (8 threads or
   `io_uring`) into a pinned staging buffer and gather from there.

Reads prefer the device pointer when it exists and fall back to the mapped host
pointer otherwise, so a token is never blocked on the warmer.

**Cold boot, honestly.** Engine start is instant (mmap only). The *first token*
still needs its 7.6 GB of weights, which is 3–6 s from this NVMe. Prefill is
worse: a 2048-token chunk touches all 256 experts per layer, i.e. 64.4 GB, so
the first cold prefill is 23–50 s. Both are disk-bound, not engine-bound, and
both disappear on a warm start (weights already in page cache) — which is the
common case for a long-lived server, and the case we optimise for. Overlap
helps: prefetch layer *i+1*'s experts while computing layer *i*, so cold
prefill costs roughly the disk read time rather than read-then-compute.

**The model was trained for an NVFP4 KV cache.** vLLM's day-0 post says it
serves this model with NVFP4 KV on SM12x (which GB10 is) and that 1M context
then fits in 8 GiB. That is a cache format the model was trained with, not a
weight quantization, so it is the right way to get "many streams at full
context". Default plan: **BF16 weights, BF16 KV, NVFP4 KV as a later option.**
(Done as `--kv-cache-dtype fp8 | nvfp4`, §5.7; nvfp4 measured experimental.)

## 4. Performance model

Decode is bandwidth-bound. Traffic per token at BF16: dense ~5.6 GB (of which
`lm_head` alone is 1.0 GB) + active experts ~2.0 GB ≈ **7.6 GB**, which at the
measured 222 GB/s of device memory is **34 ms/token ≈ 29 tok/s** — matching the
published 34 ms for a comparable model. While weights are still only
zero-copy-mapped it is 7.6 GB / 163 GB/s = **47 ms/token**, so getting weights
into device memory is worth ~28% of decode speed. There is no way around the
7.6 GB without quantizing weights; the levers are:

1. **MTP speculative decoding.** 3 drafts + 1 bonus per step: dense weights are
   read once per step instead of 4×. Rough model: ~17 GB per step for ~3.4
   accepted tokens ≈ 5 GB/token vs 7.6 GB/token → **~1.5×**. Phase 2.
   Implemented for one stream and for several: with several, one verify per
   step carries every stream's drafts, so dense weights are still read once
   per step, and a planner spends verify rows where the drafts are likely to
   be accepted (each extra row costs ~5–8 ms of expert reads).
2. **Continuous batching.** Dense weights are read once per step regardless of
   batch size, and expert reads are shared across tokens. At B=32 the union of
   experts per layer is ~120 of 256, so per-token traffic falls to ~1.1 GB —
   **~5 ms/token aggregate, ~200 tok/s**. This is where parallel streams pay off.
3. **Cold boot.** Engine start is instant because nothing is parsed or copied.
   The first token's 7.6 GB comes off NVMe at 1.3–2.8 GB/s → **3–6 s**, and the
   first cold prefill chunk (all 256 experts per layer, 64.4 GB) is **23–50 s**.
   Both are disk-bound. Warm starts — page cache already populated, which is the
   normal case for a long-running server — skip this entirely.
4. **Prefill.** 3.9B active params × 2 FLOP ≈ 7.8 GFLOP/token, but a 2048-token
   chunk touches nearly all 256 experts per layer, so it is *also* bandwidth
   bound: 64.4 GB of experts per chunk ≈ 290 ms at 222 GB/s ≈ **7,000 tok/s**.
   Chunked prefill at ~1024–2048 tokens balances the two.

## 5. Architecture

**Rust host + CUDA C++ kernels**, built with `cargo` and a `build.rs` that
shells out to `nvcc -arch=sm_121`. Rust owns mmap, scheduling, batching,
tokenization and the server; CUDA owns the math. GEMMs go through cuBLASLt
(BF16 tensor cores); everything else is hand-written.

Kernel inventory (roughly in dependency order):

| Kernel | Notes |
|---|---|
| `rmsnorm` / `rmsnorm_grouped` | fp32 accumulate, `(1+w)` convention |
| `hc_mix` / `hc_post` | hyper-connection mix and per-stream injection |
| `embedding` + `ngram_gather` | 16 hashed rows/token; async `pread`/`io_uring` from mmap |
| `causal_conv1d` (+ update) | depthwise, k=4, with state |
| `gated_delta_rule_chunk` | prefill: UT-transform, chunk 64 |
| `gated_delta_rule_recurrent` | decode: single-token state update |
| `indexer_pool` / `indexer_score_topk` | block pooling, rope, relu-MQA scoring, top-512 |
| `sparse_attention` | attend to selected blocks + tail |
| `moe_router` / `moe_grouped_gemm` | top-8 of 256, shared expert, sigmoid gate |
| `lm_head` + sampling | 248320 vocab |

Memory layout: safetensors are already the right format — `mmap` them in place,
keep a tensor-name → (file, offset, shape, dtype) index, and hand device
pointers straight to cuBLAS. No conversion step, no cold-boot cost. Weights are
page-locked with `cudaHostRegister` so they are GPU-addressable zero-copy, and a
background warmer promotes them to device memory (see §3.1). A packed "tenyak"
format is only worth it later if we want experts laid out for gather-friendly
grouped GEMM.

### 5.1 Prefix cache (`crates/tenyak-engine/src/prefix.rs`)

A finished request's state stays in its slot, and a request whose prompt
starts with tokens some slot was fed resumes from that state instead of
prefilling them again: in that slot, or in another one the state is copied
to (`tenyak-serve` default; `--no-prefix-cache` turns it off; the
scheduler's library default is off, so benches and gate references are
unchanged).  Slots that lose their state can first be copied to a prefix
store (`--prefix-cache-gb`, §5.8).

The hybrid makes this more than "keep the KV":

| state | cut back to an earlier length? | size |
|---|---|---|
| QSA KV rows + pooled indexer keys (trunk and MTP head) | yes: rows are addressed by position and read only below `kv_len` / `ngroups`, so resetting the length is enough (speculative rollback relies on the same) | 20.6 KiB / token |
| DeltaNet recurrence + conv, PLE conv, indexer tail / group counters / `kv_len`, MTP head's last row, n-gram context | no: valid only at exactly the length it was computed at | 61.6 MiB per copy, any length |

So a state can be resumed at a slot's **live end** and at **snapshots**:
copies of the second row's state (10.3 MiB more each with the DFlash2 ring).
And since the per-slot layout is contiguous, another slot gets the same
state at `r` by copying the first kind's rows `[0, r)` (the 10 QSA layers'
KV rows, the pooled keys of the `r / 4` complete groups, the head's rows:
8k tokens are 165 MB, well under 1 ms) and restoring a snapshot taken at
`r` (`Engine::copy_prefix`; `Engine::copy_running` + `fork_sequence` copy a
live state, for `n > 1`).

**Matching.** A prompt resumes at `r = max cache point <= min(LCP,
prompt_len - 1, first image row)` over every slot, where LCP is against the
tokens that slot was fed. An idle slot offers its live end and the snapshots
it holds; a busy one (prefilling or decoding) only its snapshots: its rows
below its committed length do not change while it decodes (rollback only
rewinds rows past it), so they are copied between two of its steps. Image
and video placeholders end the match (different images share one id).

**What a slot loses when another request takes it.**  A slot is the only
place a conversation's state lives (without a store, §5.8), and a slot that
is taken keeps only what the new request reuses: an in-place resume at `r`
drops the snapshots past `r` and truncates the slot's tokens to `r`, and a
copy into the slot drops all of them.  So with more conversations in flight
than slots, the reuse depth collapses to whatever every request shares (the
end of the system and tools block, typically), and a conversation whose
system block is not shared is cold on every turn: measured with 6
conversations on 4 slots and a 12k-token system block, every turn resumed at
exactly the boundary and the sixth conversation reused nothing, although
each turn's prompt extended its own previous turn.  The engine reports what
goes: `Admission::lost` on the per-request prefix log line, and
`prefix_cache.discards` / `lost_tokens` in `/health` and
`tenyak:prefix_cache_discards_total` / `tenyak:prefix_cache_lost_tokens_total`
in `/metrics`.  `--prefix-cache-gb` is what keeps it (the same run then
resumes at the previous turn's prompt end, TTFT 9-13 s -> 1-2.5 s); an
in-place resume at a shallower point stores what the slot held past `r`
first, as a copy into it always did.

**Cache points.**

* the live end, free: the next turn of a chat (with `preserve_thinking`, the
  default) re-renders the previous reply, and when that re-tokenises to the
  ids the model sampled, the next prompt extends the slot. The model does
  sometimes sample a split the tokenizer would not produce; the match then
  ends there and the turn resumes at the prompt end (`tools/serve_e2e.py`:
  a 534-token reply diverged at its 270th token, so 3170 of 3721 tokens
  were reused);
* the end of the prompt, before the first decode step, free;
* message boundaries from the chat encoder
  (`Tokenizer::apply_chat_template_with_boundaries`, passed as
  `submit_with(.., cache_points, ..)`): where the system + tools block ends
  (shared by every conversation of an agent client) and where each user
  message starts (the last one is what a regenerated or edited message
  reuses). Each ends a prefill call, which costs a miss ~0.25 s of TTFT
  (`docs/bench/qwen4-35b-a3b.md`: an extra read of every expert, and the head fill of the
  call before it moving ahead of the first token) unless it happens to fall
  on a chunk boundary. So the first and the last boundary are cache points
  only when at least `--prefix-min-split` (2048) tokens past the previous
  cache point (a hit there then saves more than the split cost), the ones
  between them only when also `--prefix-min-spacing` (8192, llama.cpp's
  default) apart;
* `prompt_len - 4` for prompts of 2048+ tokens (its own 4-row call, 50 to
  ~200 ms on a miss), unless a boundary that is a cache point lies within
  `--prefix-min-split` of it.

**Snapshot pool.** One pool for all slots, `--prefix-checkpoints` per slot
(default 4, so 16 for 4 slots; shown at startup and by `memplan`), least
recently used (taken or restored) evicted first. A snapshot belongs to its
*holders*: the slots whose rows `[0, pos)` are the ones it was taken
against, i.e. the slot that took it and every slot those rows were copied
to. When a slot is overwritten from `p` on (a request resumes there at `p`;
a miss or a copy into it overwrites from 0) it stops holding its snapshots
past `p`, and a snapshot nobody holds is freed. Holding is tracked per slot
rather than by a hash of the tokens because two slots that prefilled the
same tokens in different calls hold different bits.

**Placement.** A live-end resume stays in its slot. A snapshot hit goes to
the free slot that loses the fewest cached tokens (a holder loses what it
holds past `r`, any other slot all it holds; ties: a holder, then the least
recently used), so a conversation's next turn stays in place and a new
conversation that shares only the system prompt with an idle one is copied
into an empty slot instead of overwriting that conversation. A miss takes an
empty slot, else the least recently used, and clears only the second row's
state (`TENYAK_RESET_POISON=1` fills the KV and pooled keys with NaN on
every reset, and plain, MTP and DFlash2 output on the 4-stream gate set
stayed identical to the reference).

**Requests that arrive together.** A queued request whose prompt shares a
cache point that a running prefill has not reached yet waits for it (until
the snapshot exists), then copies it, instead of prefilling the same tokens
in the same batches (`/health` `prefix_cache.waits`). Four chats sharing a
system prompt sent at once: one prefills it, three report it as cached.

**Exactness.** A hit resuming at `r` computes exactly what a cold run of the
same prompt computes when its calls end where the reused history's did up to
`r`, whether the state was resumed in place or copied (`prefixcheck`
compares every sampled logits row, and after a copy the slot's whole state,
bit for bit). It is not the same as a cold run in other chunks: chunking
already changes the rounding, the same class of difference as
`--prefill-chunk`. A consequence: a repeated long prompt with a fixed seed
is reproducible (both runs split at `prompt_len - 4`), but a prompt that
resumes from a cached history is not bit-identical to the same prompt sent
to a fresh server.

**Speculation.** To keep the live end exact, a speculative step that stops a
request (EOS, stop string, length) still rolls back to the committed rows and
syncs the MTP head, and the head fill owed by a finished request's last call
still runs (both only with the cache on; a few ms per request). The head's
row `r - 1` was computed from the token the old sequence had at `r`; if the
new prompt has another token there, that one head row is stale, which can
cost draft acceptance, never output (at a message boundary both have
`<|im_start|>`). The DFlash2 ring is part of a snapshot, so drafts after a
cut-back or a copy read the right context.

### 5.2 Structured outputs (`crates/tenyak-serve/src/grammar.rs`)

`response_format` (`json_object`, `json_schema`), `tool_choice` `required` /
a named function and `strict` tools become a Lark grammar (JSON schemas as
`%json`, tool calls in the chat template's `<tool_call>` / `<function=…>` /
`<parameter=…>` format) compiled by llguidance at submit time, against token
tables built from tenyak's own tokenizer (mergeable tokens' bytes; control
tokens as `0xFF` + name, so a grammar can produce one only by naming it).
The engine is untouched: sampling already happens per row on the host, in
the request's `RequestHooks::sample`, which sets every token the grammar does
not allow to `-inf` before the sampler runs, and `on_token` advances the
matcher over the committed token.

* **Thinking.** The mask applies only outside the reasoning block: with
  thinking on, the template ends in `<think>` and the grammar starts after
  `</think>`; with it off the template ends in `<think></think>` and the
  grammar applies from the first token.
* **Speculation.** A verify offers its rows to `pick` in order and row `i`
  only after rows `0..i` committed their drafts (`Engine::spec_verify`,
  `spec_verify_multi`), so the mask for row `i` is the matcher after the
  tokens committed before it: speculative output under a grammar is plain
  output under that grammar, and a rejected draft never reaches the matcher
  (nothing to roll back). A draft the grammar forbids is rejected like any
  other mismatch. `structcheck` holds this, with a control in which every row
  of a verify is masked from the step's starting state.
* **Overlap.** Each constrained request's matcher sits behind a lock shared
  with a helper thread. `on_token` queues the committed token and wakes the
  helper; whichever thread takes the lock first consumes the queue and
  computes the mask. Between steps the helper has the whole forward, so row
  0's mask is ready; the later rows of a verify are sampled right after their
  predecessor's commit, and `sample` computes their masks itself (a
  cross-thread hand-off there cost ~200 µs a token in wake-ups, against
  ~10-30 µs of work). Masks along a draft path are not precomputed: at ~5-50
  µs a mask in JSON it would save well under 1% of a step.
* **Raw-text tool parameters** ("anything up to `\n</parameter>`") are
  written as a plain regular expression for "does not contain
  `\n</parameter>`" rather than a lazy or `& ~` terminal, which llguidance
  cannot match against its precomputed token classes and would answer by
  walking all 248k tokens (~2 ms a mask, still the cost on the token right
  after a newline inside such a value).

### 5.3 Logprobs and `logit_bias` (`crates/tenyak-serve/src/logprobs.rs`)

* **Sampled tokens.** `RequestHooks::sample` already sees each committed
  token's logits row in f32 on the host, one row at a time even inside a
  verify, so a token's logprob is computed there: log-softmax of the row
  (max, `exp` summed per 64-element block in f32 and across blocks in f64,
  as the sampler does), its rank, and a bounded top-k (ties to the lower id).
  A verify row is the same row plain decoding sees, so speculation changes
  neither tokens nor logprobs (`logprobcheck`, bitwise). Raw mode (default)
  copies the row before the grammar mask, `logit_bias`, the `min_tokens` ban
  and penalties touch it; processed mode reads the modified row, scaled by
  1/T.
* **`logit_bias`** is added to the row before the sampler, which applies
  penalties after it (vLLM's order). A bias of -100 or less sets the token to
  `-inf` and is a ban: if the sampler still picked it (every token banned or
  masked), the hook falls back to the argmax of what is allowed.
* **Prompt logprobs.** The engine keeps only the rows sampling needs
  (`logits_rows`), so `Engine::logits_of_rows` gathers chosen rows of the last
  forward's final hidden states (`ws.mixed`, still on the device until the
  next forward) and runs the lm_head over them, 256 rows at a time, into a
  separate bf16 buffer allocated on first use (~127 MB). The scheduler calls
  it after every prefill call of a request that asked
  (`RequestHooks::wants_prompt_logits`), before sampling, and hands the rows
  to `on_prompt_logits`; the log-softmax runs on up to 16 host threads.
  Those rows are bf16 (the head's output type), as the sampled rows are.
  Requests that do not ask pay nothing.
* **Prefix cache.** Rows reused from the cache were never computed, so a
  request asking for prompt logprobs is admitted as a miss (and does not
  wait for a shared prefill); its own prompt is still cached for later
  requests. `logprobcheck` holds the miss bit-identical to a cold run, with
  a control that lets it hit and finds positions missing.
* **Precision.** The engine's logits differ from HF bf16's by up to ~7 on
  the real model where MoE routing flips (`forwardcheck`'s drift and flip
  terms); log-softmax is 2-Lipschitz in the max norm, so `logprobcheck`
  bounds |Δ logprob| per position by 2·max|Δ logit| of that row, and the
  largest by twice `forwardcheck`'s drift bound without its flip term.

### 5.4 Admission, timeouts and shutdown (`worker.rs`, `api.rs`, `signals.rs`)

* **Where.** The engine thread enforces `--max-queue` and
  `--request-timeout`, because only it knows the scheduler's queue and can
  cancel between steps. A submit is refused (429) when the requests queued
  for a slot, this one included, would exceed the free slots plus the limit;
  the count is `Scheduler::waiting()`, the same number `/health` and
  `vllm:num_requests_waiting` show. Deadlines (slot admission + the timeout,
  stamped once in `ServeHooks::on_admit` and shared across all `n` choices so
  queue wait does not consume the generation budget) are checked once per
  scheduler step; an expired request is cancelled, its hooks see the reason
  (`EndedBy`) when it is reaped and end it with `Finish::Timeout`, and any
  still-queued choice (or any queued request ended by shutdown) is answered on
  the spot.  Neither costs anything when its flag is unset.
* **Signals.** `main` blocks SIGTERM and SIGINT before any thread exists, so
  every thread inherits the mask, and one thread takes them with `sigwait`:
  no async-signal-safety constraints, and the shutdown is ordinary code.
  `Api::drain` flips a flag that turns generation requests into 503s and
  `/health` into a 503 `draining` (the listener stays open so load balancers
  can see it), waits for the in-flight count to reach zero or the grace to
  run out, then sends the engine thread `AbortAll` (cancel everything with
  `Finish::Shutdown`, refuse later submits). Streams end with
  `finish_reason: "abort"` and `[DONE]`; then the accept loop stops and the
  process exits 0. A second signal `_exit`s: an `exit` would run the CUDA
  runtime's `atexit` teardown under a stepping engine thread.

### 5.5 `n > 1`: one prefill, forked (`scheduler.rs`, `prefix.rs`)

* **Fork.** `Scheduler::submit_n` queues the first choice as an ordinary
  request and the others in a group behind it. The call that ends its
  prompt keeps the last logits row; right after it, each other choice that
  finds a free slot gets `Engine::fork_sequence` (the KV rows and pooled
  indexer keys `[0, len)`, the MTP head's rows, and the running state: the
  DeltaNet and conv states, PLE conv, indexer tails, the head's bookkeeping,
  the DFlash2 ring, the n-gram context) and samples its first token from a
  copy of that row with its own hooks. No forward runs for it. Each copy
  owes its own MTP head fill (the head reads the call's hidden rows with
  the copy's first token), queued like the first choice's.
* **Waiting choices.** If slots run out, the running state at the end of the
  prompt is saved (after that call's head fill) into a buffer the group
  owns (61.6 MiB, 10.3 MiB more with DFlash2), not the prefix cache's pool,
  so it cannot be evicted; it is freed when the last waiting choice starts. The prompt's
  rows stay in the slots the group's choices hold. A waiting choice goes
  before queued requests: it takes one of those slots when it frees (or
  another, with the rows copied from one of them), the saved state is
  restored, and it samples from the kept row. Should no slot still hold the
  rows (not expected: the group's own slots are the ones it waits for), the
  waiting choices fall back to prefilling the prompt themselves, logged.
* **Exactness.** A choice computes what a request of its own with the same
  seed computes when its prefill calls end where the first choice's did
  (`forkcheck`: every sampled logits row bit-identical, at once and after
  waiting, the rows in place or copied from a slot that is decoding, MTP and
  DFlash2 == plain; controls: a fork without the running state, a waiting
  choice without the restore). Decoding them side by side is exact because
  a decode call of up to 16 rows computes each row as a one-row call does.
* **Prefix cache.** The copies become holders of the first choice's
  snapshots up to the prompt end and owe nothing new; no lookups or hits
  are counted for them, so the cache's counters see the prompt once.
* **Images.** `fork_sequence` refuses a slot with image rows (their rotary
  positions live in the slot's spans), so a prompt with images or video is
  submitted as `n` requests.

### 5.6 Pooled KV cache (`kvpool.rs`, `state.rs`, `scheduler.rs`)

`--kv-cache-gb G` (`Engine::with_kv_cache`; `TENYAK_KV_CACHE_GB` for
benches and checks) replaces the `slots x max_len` reservation with one
budget of G GiB for the trunk's QSA KV rows and pooled indexer keys and the
MTP head's, backed as the slots use it.  Without it nothing changes: the
same `cudaMalloc` layout, allocated up front.

* **Layout: virtual, not paged.**  vLLM and SGLang page the KV and give the
  kernels a block table.  Here each `(buffer, layer, slot)` slice keeps its
  place in one reserved address range (`cuMemAddressReserve`), at the dense
  layout's offsets (`base(layer) + slot * per`), and only its first rows are
  backed by physical memory (`cuMemCreate` + `cuMemMap`, the entry points
  the expert store already looks up by version).  So `k_qsa_attn`, the
  indexer scorer and top-k, the KV and pooled-key writes, the MTP head and
  every captured CUDA graph address exactly the pointers they did; the
  kernels are untouched.  The only layout change: `max_len` is rounded up to
  whole 2 MiB pages of KV rows (2048 rows) and `max_groups` (the pooled keys'
  per-slot stride and the indexer scores' row width) to whole pages of keys
  (8192 groups), so each slice starts on a page.  At 128k that is
  32769 -> 40960 groups: the indexer's score workspace grows by 64 MiB at a
  2048-row budget.
* **Growth.**  Before a forward is queued (`forward_impl_inner`, on the
  host, outside any capture or replay) each slot in the call is backed up to
  the rows the call writes plus `KV_PAD` (128) rows, rounded up to a page:
  one new mapping per buffer and layer (33 for trunk + head), only when the
  slot crosses a page.  The slack covers everything a step writes past its
  rows: a verify's `k + 1` rows and the MTP head's draft rows (the head's
  layer refuses a row that is not backed rather than fault).  Graph replays
  stay valid because the addresses never move; a page mapped later under a
  captured pointer is simply there when the replay reads it.  Copies between
  slots (prefix-cache hits, `n > 1` forks) back the destination first.
* **Mapping ahead.**  Mapping costs ~45 µs per MiB on the host
  (`cuMemCreate` ~33, `cuMemSetAccess` 7-20; measured on GB10), ~1 µs per
  token of context, which on a prefill is 0.5-1% (64k: -0.8% in a first
  A/B).  It does not wait for the GPU, so after an eager pass (every
  prefill chunk; never beside a graph replay) the call maps the pages of a
  next call of its own size while its kernels run, within what the slot
  may take (`Engine::set_kv_ahead`: the scheduler allows a prefill its
  reserved prompt, a decoder nothing).  Only the first chunk's pages are
  mapped on the critical path.
* **Release.**  A mapping is released whole (`cuMemUnmap` cannot split
  one), and only after the engine's stream and the legacy default stream
  (where slot resets' `cudaMemset` run) are idle: nothing queued may touch
  the page.  A slot's first page in each buffer and layer is a mapping of
  its own, the rest one mapping per growth step.  A slot's pages go when
  its request ends without the prefix cache (all but that first page,
  which the free slot keeps for its next request until the room is needed:
  a short request then maps nothing), when an idle slot is evicted, when a
  request is preempted, and, at admission, the mappings wholly past what the
  new prompt needs.
* **Cost.**  See `docs/bench/qwen4-35b-a3b.md` "Pooled KV cache" for the A/B.  Pages are 2 MiB
  per buffer and layer, so the smallest sequence holds 33 pages (66 MiB: the
  10 layers' pooled keys alone take a page each for the first 32k tokens);
  a 4k-token chat with 256 generated tokens holds 3 KV pages per buffer
  and layer, 154 MiB against the 96 MiB its rows take.
* **What stays per slot.**  The DeltaNet recurrence and conv states, PLE
  conv, indexer tails and counters, the head's bookkeeping (61.6 MiB a slot)
  are allocated for every slot, so slots are cheap but not free: 32 slots
  are 1.9 GiB.

Policy (the scheduler; module docs "The pooled KV cache"):

* **Admission by budget.**  A request is admitted when its whole prompt
  and its first decode step fit, counting what earlier prefills reserved
  and have not mapped yet, after releasing idle slots' cached state (least
  recently used first, the slots its own prompt could resume from last);
  otherwise it waits at the head of the queue.  Without the first step a
  resumed request was admitted only to be preempted again at its next step
  (18 preemptions instead of 3 in `kvpoolcheck`'s budget phase).  A prompt larger than the whole budget is refused
  at submit (a 400 from `tenyak-serve`).
* **Growth before admission.**  Every step first backs what the decoding
  sequences may write in it (their next `SPEC_MAX_K + 1` rows), keeping the
  prefills' reservations.  When that does not fit after evicting idle
  slots, the youngest running request is **preempted** and queued again at
  the head of the queue: its pages are released and, when it fits again, it
  prefills its prompt plus the tokens it had generated (vLLM's recompute
  preemption) and decodes on from its last token, its hooks (sampler,
  grammar, stream) none the wiser.  Recompute was chosen over saving a
  snapshot and the KV: the snapshot would be another 61.6 MiB to keep, and
  the KV rows are the memory being reclaimed.  The cost is that output after
  a resume is computed from prefilled rows and is not bit-identical to an
  uninterrupted run (the `--prefill-chunk` class of difference).  A request
  with images is never preempted (its embeddings are not kept), and a lone
  request that cannot grow ends with `length`.
* **The prefix cache lives in the free pages.**  An idle slot keeps its pages
  as cached state (`--kv-cache-gb` counts them) until admission or growth
  needs them; evicting a slot drops its live end and the snapshots no other
  slot holds (with a prefix store, §5.8, it is stored first).  Choices of an `n > 1` request still waiting for their fork
  keep the rows of the slots they need until last.
* **Visible.**  The startup log prints the budget and how many full-length
  slots it would hold; `/health` has `kv_cache` (budget, used, running,
  preemptions, evictions, unfit); `vllm:kv_cache_usage_perc` is the budget's
  share held by running requests, `tenyak:kv_cache_cached_perc` the share
  held by idle cached slots, and `vllm:num_preemptions_total` and
  `tenyak:kv_cache_evictions_total` count; `memplan --kv-cache-gb G` plans it.

**Not the default.**  The speed is the same within noise (`docs/bench/qwen4-35b-a3b.md`;
one stream's first token on a short prompt +2-3 ms), but the behaviour is
not: a
request can wait for memory with slots free, can be preempted, `max_len` is
rounded to a page, and the budget is a decision only the operator can make
(how much of the box KV gets versus slots).  Without the flag the reservation
keeps its old guarantee: every admitted request can reach `max_len`.

**Exactness.**  `kvpoolcheck` holds a sequence grown page by page (one
growth step per page, prefill in 512-row chunks then decode) bit-identical,
every call's logits, to the same sequence on the dense layout, with a
control that swaps a live page for a zeroed one; then two requests through
the scheduler with MTP speculation, every sampled row; then a budget that
forces preemption and eviction.  The scheduler checks
(`prefixcheck`, `forkcheck`, `schedcheck`) also pass with
`TENYAK_KV_CACHE_GB` set.

Also changed with this: a multi-sequence speculative step runs only while
there are fewer sequences than its row cap (16).  At 16+ every row went to
the sequences' own tokens, so the step drafted nothing yet still snapshotted
every sequence (61.6 MiB each in `snap_buf`, 2 GiB at 32); those steps are
now plain decode steps, which compute the same rows.

### 5.7 Quantised KV cache (`tenyak_kvq.cuh`, `state.rs`)

`--kv-cache-dtype fp8 | nvfp4` (`Engine::with_kv_options`;
`TENYAK_KV_DTYPE` for benches and checks) stores the QSA layers' K and V
rows quantised; bf16 stays the default and its path is the old code.

* **What is quantised.**  The trunk's 10 QSA layers and the MTP head's
  layer (same kernels, same state code).  The indexer's pooled keys stay
  bf16: they are 640 B of the 20.6 KiB a token costs, and they decide which
  2048 positions attention sees, a discrete choice a rounding can flip.
  Quantising them would buy 3% more tokens; not measured.
* **Formats.**  A row is one position's K (or V) for all KV heads, stored
  self-contained: `[codes][block scales][one fp32 scale per head][pad to 16 B]`.
  - fp8: E4M3 codes, scale `amax/448` per (position, head): 528 B for
    2 × 256 (bf16: 1024).  A scale per row rather than per block or per
    tensor: rows are written once, by position, in chunks of any size, so a
    per-tensor scale would need calibration or rescaling, and per-row keeps
    the write deterministic per row whatever the chunking (the row
    invariance the prefix cache and speculation rely on).  It measures
    32.0 dB SQNR on real-shaped K/V (`kvqcheck`), 12 dB above nvfp4; per
    32-element blocks would cost 30 B more a row for a format already
    within bf16's own noise (`docs/bench/qwen4-35b-a3b.md`).
  - nvfp4: E2M1 codes in 16-element blocks, an E4M3 block scale
    `amax_block/(6·s)` and an fp32 per-(position, head) scale
    `s = amax/(6·448)` (NVIDIA's two-level layout, the tensor scale made
    per row for the same reason): 304 B a row, 20.0 dB SQNR.
  The scales live in the row, so everything that moves rows (prefix-cache
  row copies, `n > 1` forks, pool pages, `slot_digest`) moves them
  unchanged; the write zeroes the padding so copies compare bytewise.
* **Layout.**  Slots are addressed by a byte stride (`QsaState::kv_slot`)
  rather than `max_len × row`; with the pool each slot's slice is rounded
  up to whole 2 MiB pages, and `max_len` keeps bf16's page rounding.
  The pool's page budget counts the smaller rows, so `--kv-cache-gb` holds
  1.89× (fp8) or 3.14× (nvfp4) the tokens.
* **Kernels.**  Quantise on write: `k_qsa_cache_write_q`, one warp per
  (K or V, head) row, scales from warp shuffles.  Dequantise on read, on
  CUDA cores (sm_121 has no usable FP4 MMA; `docs/bench/qwen4-35b-a3b.md`): the FMA
  `k_qsa_attn` / `k_qsa_attn_part` (decode, verify, short prefill) load
  codes and scales in place of bf16 vectors; the tensor-core
  `k_qsa_tc_attn` copies raw rows into shared memory with `cp.async`
  (double-buffered) and dequantises them into its bf16 tile, so the MMA
  code is unchanged.  Every reader computes an element as
  `bf16(float(code) · scale)` (nvfp4: `bf16(float(e2m1 · e4m3) · s)`), so
  attention over a quantised cache is bit-identical to attention over a
  bf16 cache holding those values, on every path; that is what keeps
  speculative decoding token-identical to plain decoding under each format.
* **Verification.**  `kvqcheck` (gate `fast`): the written bytes equal a
  host reference bit for bit; decode, verify (T = 8, 40), FMA and
  tensor-core prefill on the quantised cache equal the bf16 kernels on the
  dequantised cache bit for bit, and every verify row its own one-row call;
  controls: a round-toward-zero reference and a corrupted row scale are
  caught.  The tiny-model scheduler, prefix, fork and pool checks run under
  each format (`fast`); on the real checkpoint `nllcheck` against bf16 KV
  next to bf16's chunk-size floor and speculation == plain (`correct`).

### 5.8 Prefix store (`prefixstore.rs`, `prefix.rs`)

Phase 3 of the prefix cache (issue #12): `--prefix-cache-gb G` keeps cached
prefixes beyond the slots, so more conversations stay warm than there are
slots.  Off by default; without it nothing changes.

**Why still, after the pooled KV cache.**  With `--kv-cache-gb` a slot is
cheap, so raising `--slots` also keeps more conversations warm: 8
conversations on 8 slots (pooled, 8 GiB) all resume from their slot, with
the same TTFT as the store gives on 4 (`docs/bench/qwen4-35b-a3b.md`, "Prefix store"; ~290
vs ~295 ms a turn at 4k).  For the issue's literal case, `--slots 4`, it
does nothing, and it ties two things the store keeps apart:

* `--slots` is also the concurrency: 8 slots admit 8 requests at once,
  which a latency-minded deployment may not want, and every slot keeps its
  61.6 MiB of running state and `--prefix-checkpoints` snapshots (308 MiB at
  the default 4) whether or not it is warm;
* the default (dense) layout reserves `--max-len` of KV per slot (2.9 GiB at
  128k), so more slots are not cheap there; the store holds a conversation
  at its actual length (~92 MiB of rows at 4k, ~730 MiB at 32k, plus the
  state copies);
* under `--kv-cache-gb`, idle slots' pages are the first thing released when
  running requests need room; the store is its own budget, so warm
  conversations survive a burst of load (and an evicted idle slot is stored
  on the way out).

So both are supported: many slots with a pooled cache when concurrency is
wanted anyway, the store when it is not.  A stored conversation costs more
than its KV pages in a slot (the state copies), and a store hit pays a copy
in (and the slot it lands in a copy out): ~5-15 ms of TTFT at 4k.

* **What is stored.**  When an idle slot is about to lose what it holds (a
  request that reuses none of it takes it from position 0, a hit is copied
  into it, an in-place resume at a shallower point cuts it back, an `n > 1`
  choice starts in it, or the pooled KV cache evicts it), and only then: its
  positional rows `[0, len)` (the QSA KV
  rows in the cache's dtype with their scales, the pooled indexer keys of
  the complete groups, the MTP head's rows and keys; `Engine::store_ranges`,
  the same ranges a copy between slots moves) and its resume points, each a
  copy of the running state (the snapshot pieces): the live end, and the
  pool snapshots the slot holds, at most `--prefix-checkpoints` of them, the
  most recently used.  A slot cut back in place (a regenerate, a next turn
  that re-tokenised differently) is not stored: the conversation goes on in
  that slot, and the abandoned branch is what the client let go.
* **Matching.**  The store's entries are matched like slots (`r` = the
  deepest point at or below the common prefix, the first image row and
  `prompt_len - 1`); a slot wins a tie.  A hit goes to an empty free slot,
  else the least recently used (stored first), and copies the rows `[0, r)`
  and the point's running state in: `Admission::store`, counted in the
  prefix cache's hits and `cached_tokens` as any hit.  With a store on, a
  copied snapshot hit also takes the least recently used non-holder rather
  than the one holding the fewest tokens (nothing is lost by taking it).
* **Superseding.**  A slot restored from entry E at `r` remembers it
  (`origin`, capped as the slot is cut back or overwritten).  When that slot
  is stored, its rows `[0, r)` are E's bit for bit, so E's points up to `r`
  are taken out of E: its message boundaries move into the new entry
  without a copy, its earlier live end, prompt end and tail are let go, and
  E is dropped once empty.  A conversation's turns then replace each other
  instead of piling up.  An entry restored at its live end is evicted
  before any other (its slot carries all of it on); otherwise least
  recently used (saved or hit) first.
* **Memory.**  One `cudaMalloc` of G at startup (it is one budget with
  everything else on the unified memory: the startup log and `memplan
  --prefix-cache-gb` print it with an estimate of conversations held),
  cut into 2 MiB blocks; an entry's rows and each point take a run of
  blocks, contiguous when the arena allows, else scattered (more copies,
  nothing else).  A save evicts entries until it fits, then drops its
  oldest points, then gives up (`skipped`).  All copies go on the engine
  stream, so a block freed and reused is ordered with every read of it.
  Copies run at device bandwidth: a 4k conversation (rows + three state
  copies, ~280 MB) is a few ms each way.
* **Exactness.**  A store hit is the same copy as a hit copied from another
  slot, so the same rule holds: bit-identical to a cold run split where the
  history's calls ended.  `prefixcheck` runs 8 conversations on 4 slots
  (every second turn resumes from the store at its live end, every third
  at the stored prompt end of a diverging reply), compares the logits rows
  and the slot's whole state at the end with the cold run's, with MTP
  drafting; then a budget that holds six of the eight (entries evicted,
  every later turn still a store hit), the pooled KV cache evicting idle
  slots into the store, and four negative controls (a resume without the
  point's running state, without the KV rows, the pooled keys or the head's
  rows) caught.
* **Visible.**  `/health` `prefix_cache.store` (budget, used, entries,
  points, hits, hit tokens, saves, evictions, superseded, skipped);
  `/metrics` `tenyak:prefix_store_{hits,hit_tokens,saves,evictions}_total`,
  `tenyak:prefix_store_usage_perc`, `tenyak:prefix_store_entries`.
* **Not done.**  Persistence across restarts (llama.cpp's slot save /
  restore): it would need a format keyed by model, dtype and engine version
  and a disk budget, and a restart is rare next to the conversations a
  store already keeps; the arena could be written out as it stands.

## 6. Correctness oracle

The upstream `transformers` implementation *is* the spec, so:

1. Build a harness that runs `Qwen4MoeForConditionalGeneration` in torch on
   this box and dumps, for a fixed token sequence: final logits, per-layer
   hidden states, and per-layer router selections.
2. Compare our engine against it layer by layer, not just at the logits. A
   wrong GDN state or a wrong indexer selection can still produce plausible
   text, so intermediate taps are essential.
3. Second cross-check: llama.cpp's `qwen4exp` implementation, which is
   independent and already supports this architecture.

Tolerance: BF16 with fp32 accumulation should agree to ~1e-2 relative on
logits; require identical argmax over a few hundred positions.

## 7. Build order

1. Oracle harness + golden dumps.
2. Rust scaffold: mmap safetensors index, tensor registry, CUDA context,
   cuBLASLt smoke test.
3. Tokenizer (tiktoken BPE + Qwen4 special tokens + chat template).
4. Text-only forward pass, layer by layer, verified against golden taps.
5. Decode loop with GDN state + QSA KV cache; verify against incremental
   oracle runs (prefill-then-decode must equal one-shot).
6. Scheduler: continuous batching, chunked prefill, paged KV.
7. MTP speculative decoding; NVFP4 KV option.
8. Benchmarks: cold boot, TTFT, prefill tok/s, decode tok/s at c=1..64,
   compared against vLLM/llama.cpp on the same box.

## 8. Open questions

* Exact MTP weight names and semantics (transformers drops them).
* Whether the indexer needs raw keys retained for all tokens, or only the
  tail — llama.cpp stores both, but the reference only needs the tail.
* Whether GDN state can be stored in BF16 instead of fp32 without measurable
  quality loss (60 MiB/stream is a lot at high stream counts).
* Whether the indexer's pooled keys can be quantised too (§5.7 keeps them
  bf16; 3% more tokens at stake).
