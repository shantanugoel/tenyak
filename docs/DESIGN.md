# tenyak — design

tenyak is an inference engine for the NVIDIA DGX Spark (GB10). This document
covers the machine (§1, every model), the first model, **Qwen/Qwen4-35B-A3B**,
in BF16 and FP8 (§2), what NemoChonk does differently (§2.4), the memory plan (§3) and the engine's architecture
(§4–5). Measured numbers are in [`bench/`](bench/README.md); what was tried
and dropped is in [`research/`](research/README.md).

---

## 1. The machine

| | |
|---|---|
| GPU | NVIDIA GB10, sm_121, 48 SMs, CUDA 13.0 |
| CPU | 20 cores: 10× Cortex-X925 + 10× Cortex-A725 (aarch64) |
| Memory | **121.6 GiB unified** LPDDR5x shared by CPU and GPU, 273 GB/s nominal, no swap |
| Disk | 3.7 TB NVMe |
| Toolchain | `nvcc` at `/usr/local/cuda-13.0/bin`, Rust |

There is no separate VRAM: GPU and CPU allocations come out of one pool, so
there is one fast tier (DRAM) and one slow tier (NVMe). Measured
(`crates/tenyak-cuda/src/bin/{zerocopy,tiers}.rs` and kernel benchmarks):

| path | measured |
|---|---|
| GPU read, device memory | 222–239 GB/s (decode floors use 233) |
| GPU read, mapped host (`cudaHostRegister`, file-backed or anonymous, THP or not) | 135–163 GB/s |
| pinned host → device copy | 51 GB/s |
| NVMe, many threads / 1 thread | 10.8 GB/s / ~1 GB/s cold `pread` |
| L2 → SM | ~1.6 TB/s with enough blocks; ~770 GB/s from a cp.async pipeline at 1 block/SM |
| cuBLASLt BF16 GEMM | 71–85 of 103 TFLOP/s |

Facts about sm_121 that shape every kernel:

* **No wgmma, tcgen05, TMEM or DSMEM**: tensor cores only through warp-level
  `mma.sync` (BF16 m16n8k16) with `ldmatrix`. Block-scaled NVFP4/MXFP8
  `mma.sync` exists only for `sm_121a` (`kernels/tenyak_inkling2_mma.cu`,
  used by Inkling-2-Mini); the Qwen4 kernels target plain `sm_121`.
* **`cudaMemGetInfo()` under-reports** on this unified-memory box: memory
  plans and guards read `/proc/meminfo` `MemAvailable` instead.
* **Effective L2 is 8–12 MB**, not 24 MB: sequential reads fall from
  1,219 GB/s at 8 MB to 276 GB/s at 16 MB. L1 does nothing for streaming
  attention (0.06% hit rate).
* ~99 KB of shared memory per block; it decides which kernels can co-reside.
* `createpolicy` L2 hints fault; no form of L2 prefetch or persistence has paid.
* Each `cudaMalloc` costs ~320 KiB of overhead; a slab for small tensors saves MiB, not GiB.
* 4 KiB pages, THP in `madvise` mode. `MADV_DONTNEED` on a file mapping does
  not evict the page cache; `posix_fadvise(DONTNEED)` does.

## 2. The model

The spec is upstream `modeling_qwen4_moe.py` (HF Transformers, the oracle). It
is **not** a conventional MoE transformer:

```
Qwen4MoeForConditionalGeneration   56.8B params, 113.6 GB BF16 (33 shards)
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
    └── mtp            1 extra layer (§2.3; transformers ignores it)
```

| tensor | shape |
|---|---|
| `...layers.N.mlp.experts.gate_up_proj` | `[256, 1024, 2048]` |
| `...layers.N.mlp.experts.down_proj` | `[256, 2048, 512]` |
| `...layers.N.linear_attn.in_proj_qkv.weight` | `[8192, 2048]` (q 2048 + k 2048 + v 4096) |
| `...layers.N.self_attn.q_proj.weight` | `[8192, 2048]` (16 heads × 256 × 2: query + gate) |
| `...layers.N.self_attn.indexer.index_qk_proj.weight` | `[640, 2048]` ((4+1) × 128) |
| `...layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` | `[1250028, 128]` each |

Bytes (BF16 checkpoint, 105.84 GiB): routed experts 60.00 GiB, n-gram table
38.15, dense 4.20, embed/lm_head 1.89, MTP 1.60; 333 vision tensors under
`model.visual.`, 31 MTP tensors under `mtp.`. Per decoded token the engine
reads ~6.6 GB of weights (8 of 256 experts per layer plus everything dense).

### 2.1 The parts that are easy to get wrong

* **Layers.** 30 `linear_attention` (Gated DeltaNet) + 10 `full_attention`
  (QSA) at layers 3, 7, 11, …, 39. There are **no** `indexed_attention` layers;
  the QSA indexer runs on the 10 full-attention layers.
* **RMSNorm.** `Qwen4MoeTextRMSNorm` weights are stored **zero-centred** and
  applied as `x * rsqrt(mean(x²)+eps) * (1 + w)`, in fp32.
* **Gated DeltaNet.** `in_proj_qkv` → depthwise causal conv1d (k=4, 8192
  channels, SiLU) → split q/k/v → `beta = sigmoid(in_proj_b)`,
  `g = -exp(A_log) * softplus(in_proj_a + dt_bias)` → gated delta rule with
  **L2-normalised q and k**, q scaled by `head_dim^-0.5` → `RMSNormGated`
  (`norm(x) * w * sigmoid(z)`) → `out_proj`. The recurrent state is
  `[32, 128, 128]` **fp32 per layer, fixed size** whatever the context.
  Prefill uses the chunked form, decode the recurrent one; they must agree.
* **QSA.** The indexer pools `compress_ratio = 4` tokens per key block (mean
  of raw indexer keys → `k_layernorm` → RoPE at the **first member's**
  position), scores `relu(q·k)` summed over 4 heads / sqrt(128), and selects
  the top 512 blocks (2048 tokens) plus the incomplete tail block. The
  selection's index space is **token positions**, not groups. `q_proj`
  outputs `2 × head_dim` per head: the second half is a sigmoid gate on the
  attention output before `o_proj`.
* **RoPE / M-RoPE.** `partial_rotary_factor = 0.25` → 64 of 256 dims,
  θ = 1e7, `mrope_section = [11,11,10]`, interleaved. For text all three
  position rows are equal, so it is plain RoPE. An image's
  merged token `k` (grid `lh × lw`, starting at rotary position `s`) gets
  `(s + k/(lh·lw), s + (k/lw) % lh, s + k % lw)`, and text after it continues
  at `s + max(lh, lw)`. The engine keeps a per-row *rotary* row separate from
  the KV row: text rows map into the plain table, image rows into a shared
  pool after it (first fit, doubles when needed, freed with the slot).
  Attention, the indexer and the MTP head all read the rotary row. Without
  it, mean |Δlogit| against HF on an image prompt is 0.63 instead of 0.50.
* **Vision.** `head_dim` is absent from the config (1152/16 = 72), and so is
  its RoPE: upstream standardises it to `{"rope_theta": 10000.0, "rope_type":
  "axial"}`.
* **n-gram PLE.** Lives on `layers[1]` (`ple_layer_ids: [2]` is 1-based).
  16 hash heads; for n ∈ {2,3}: `mixed = t0*m0 ^ t1*m1 [^ t2*m2]` in u64,
  `row = mixed % prime_h + offset_h` (each head's modulus the (h+1)-th prime
  above 10,000,000; multipliers from splitmix64 seeded by
  `config.seed + 10007*ple_layer_index`). Tokens before a segment start (and
  after an EOS) read as EOS. The table is 128 equal contiguous shards, and a
  token's 16 rows × 128 dims × 2 B land in 16 different shards (13.5 distinct
  rows on average on real prose). Then `key_proj`/`value_proj`, per-stream
  grouped RMSNorm, a signed-sqrt gate (`sqrt(|s|.clamp_min(1e-6)) * sign(s)`),
  and a depthwise conv dilated by 3 with kernel 4 (state length 9) plus SiLU.
* **Hyper-connections.** The residual is 4 streams × 2048. Each sublayer:
  `hc_norm` (grouped RMSNorm) → `silu(down/4)` → `sigmoid(up)` → mean over
  streams for the block input; `2*sigmoid(inject/4)` per stream to write the
  output back. Two per layer (attention and MoE) plus a final mixer.
* **EOS.** `text_config.eos_token_id` is 248044 (`<|endoftext|>`); the chat
  terminator `<|im_end|>` is 248046. Stop on both.

### 2.2 Weight formats (added with Qwen/Qwen4-35B-A3B-FP8)

A checkpoint's format is read from the checkpoint itself, at three levels, and
anything the engine does not implement is refused at load, never run:

1. **The declared method**, from `hf_quant_config.json` (`quant_method`, or
   ModelOpt's `quantization.quant_algo`) or `config.json`
   `quantization_config`; beside that file, the latter may only be ModelOpt's
   pointer to it. The method must be in the architecture's
   `ModelCaps::quant_methods` (Qwen4 `fp8`, described in `config.json`;
   Inkling2 `inkling2`, described in `hf_quant_config.json`). Anything else, or
   two disagreeing declarations, is refused at config read, before any weight
   opens. `fp8` is accepted only (`QuantConfig::validate`) with E4M3 weights,
   fp32 `weight_scale_inv` and a `[128, 128]` block: other block sizes,
   per-tensor weight scales, UE8M0 scales and static activation scales are
   errors.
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
   as its shape. Every store-backed weight matrix is a `WeightMatrix` handle
   carrying its `QuantFormat`. Routed experts (trunk and MTP head) are a
   validated pair of `QuantFormat::Bf16` or `QuantFormat::Fp8Block128 { scale }`;
   the remaining matrices are BF16 (or F32 for Inkling2's query vectors), so a
   future checkpoint that quantises, say, attention fails here until that path
   exists. (The n-gram table is the one other FP8 tensor; vision, shared
   experts, attention, GDN, HC, embeddings and `lm_head` stay BF16.)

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

Why only the routed experts (plus the n-gram table): they are 30 of the 37 resident GiB and the only weights
FP8 shrinks in this checkpoint. Decode reads 1.0 GB less per token
(−4.5 ms); a 16384-row prefill chunk stays bound by the dense GEMMs and BF16
tensor-core math, so prefill is about BF16's. (A W8A8 FP8-MMA expert GEMM
would not help: the prefill MoE runs at 15–33 of 103 TFLOP/s, latency-bound.)

### 2.3 The MTP head

`mtp.*` is one extra decoder layer that drafts tokens for speculative
decoding. transformers drops it, so the wiring follows vLLM and SGLang; the
code is `crates/tenyak-engine/src/arch/qwen4/mtp.rs` (head, draft, sync),
`arch/qwen4/verify.rs` (rollback) and `spec.rs` (verify), the reference `tools/oracle/mtp_ref.py` (upstream modules,
this wiring). `mtpcheck` passes 23/23 on the tiny and real checkpoints,
internals included — but a wiring error shared by `mtp.rs` and `mtp_ref.py`
would pass it too.

**Tensors.** 31 tensors, 858.6 M params, 1.60 GiB BF16: `fc_embedding`,
`fc_hidden` `[2048, 2048]`; `pre_fc_norm_embedding` `[2048]`,
`pre_fc_norm_hidden` `[8192]`; one full-attention (QSA) layer `mtp.layers.0`
with its own indexer, MoE (256 experts top-8 + shared) and hyper-connections;
a final `hyper_connection_mixer` (mix only, no inject). No own embedding or LM
head: it uses `embed_tokens` and the trunk's `lm_head`. `mtp.rope_theta` is the
trunk's 1e7. `hybrid`, `mtp_use_hidden_state_from_layer: null` and
`mtp_use_dedicated_embeddings: false` are read by no engine.

**Norms.** `x̃ = RMS(embed(t); pre_fc_norm_embedding)` over 2048, and
`S̃ = RMS(S; pre_fc_norm_hidden)` as **one** reduction over all 8192
hc-wide elements (vLLM, SGLang). llama.cpp reduces per 2048-wide stream;
global measured better at depth ([research log](research/README.md)).

**Fusion** is an **addition** broadcast over the 4 streams — not a concat, not
a gate: `S'_j = fc_hidden(S̃_j) + fc_embedding(x̃)`, with one shared
`fc_hidden`. An image token's embedding is the trunk's spliced vision row.

**Decoder layer.** A trunk full-attention layer with its own weights:
hyper-connection mix → gated QSA over the head's own KV (indexer budget 2048,
partial RoPE at the row's position) → inject; mix → MoE + gated shared expert
→ inject.

**Outputs.** The final mixer gives `sample_hidden = mean_j(G_j ⊙ N_j)`
`[T, 2048]` → `lm_head` → draft logits, and `multi_hidden = S'''`
`[T, 8192]`, the `S` of the next draft step.

**Draft loop.** Head row p pairs the trunk's pre-final-mixer hc-wide state at
p with the token at p+1, at RoPE position p, and predicts p+2. After every
trunk call the head is synced from the trunk's states (chunks of up to 2048
rows, run at the start of the next step so it stays off the time to first
token). Draft 0 reuses the synced row (`lm_head` only); draft i ≥ 1 runs the
layer on `multi_hidden` and the previous draft. The draft is an argmax over
the first 65,536 ids, unless the request's recent share of ids past them is
≥ 5% (one stream) or ≥ 25% (several). Depth: `--spec-k` (default 2) for
one stream; with several, 2 drafts each at ≤ 2 streams else 1, deeper only
while the product of the head's softmax maxima is ≥ 0.3, and a planner adds
verify rows under a cost model up to 16 rows. Off at 16+ sequences.

**Acceptance.** One trunk forward verifies `[token, d1..dk]` for every stream;
the request's own sampler picks each row, draft i is accepted iff that pick
equals d_i, stopping at the first mismatch, whose pick is the bonus token.
Output is identical to plain decoding, greedy and sampled (row invariance up
to 16 rows). It is not rejection sampling, so it accepts less at T > 0.

**Rollback.** Trunk: snapshot the slot before the verify (the DeltaNet state
is saved inside the kernel), record the inputs of every stateful op (DeltaNet
conv and recurrence, PLE conv, indexer groups); on rejection restore and
replay only those ops on the accepted rows (~0.9 ms; bit-exact,
`mtpspeed --selftest`). The head keeps a per-row snapshot ring of its indexer
bookkeeping and rewinds to the last accepted row. Accepted rows the head wrote
from `multi_hidden` are not rebuilt from trunk states (vLLM rebuilds them).

**Measured** (details in [`bench/qwen4-35b-a3b.md`](bench/qwen4-35b-a3b.md)):
k=2 prose 31.9 → 43.7 tok/s BF16 (1.37×), 36.8 → 56.7 FP8 (1.54×); code peaks
at k=3–4. A verify costs ~32 ms + ~7.7 ms per extra row (each distinct token
reads ~8 fresh experts), so the ceiling is ~1.3–1.5×, not the 2–3× published
for other setups (those are tokens/step, random-id prompts or dense models).

### 2.4 NemoChonk-Nano-95B-A7B

The reference is Mistral's vLLM fork; `tools/oracle/nemochonk/tiny.py` is its
math in plain PyTorch. 40 blocks: 32 with linear attention (GDP), 8 with sparse
attention, 28 with a MoE and 4 with a dense FFN; the block before each sparse one
has no FFN. There is no position encoding. What differs from Qwen4:

* **Residual.** Three streams of 3,072. A MoE block reads them twice at its start:
  the router and the routed experts take that early read, from *before* the mixer,
  and only the shared expert sees the mixer's output.
* **GDP.** 24 heads and three delta-rule updates per token, with one decay. The
  state is `[24, 64, 128]` fp32 per layer plus three conv inputs, whatever the context.
* **Sparse attention.** 16 query heads share one K/V head. Each sparse layer's
  indexer scores every earlier position (no pooling) and keeps the best 2,048; a
  tie goes to the lowest position.
* **Weights.** Routed experts stay in the published MXFP4 and take MXFP8 inputs,
  in decode and prefill. Matrices with a `qscale_weight` sibling (sparse attention,
  dense and shared FFN) are rounded to MXFP8 at load, the rest is BF16. Scales are
  powers of two, one per 32 values.
* **KV.** The default is the model's own FP8 format with a power-of-two scale per
  128 values: 528 B of K/V and 132 B of indexer key per token and sparse layer,
  5.2 KiB per token in all. `--kv-cache-dtype bf16` works too.
* **Prefill attention.** Eight neighbouring rows mostly pick the same keys, so a tile
  walks the union of their picks once and masks each key per row.
* **Drafter.** One sparse-attention MoE layer with its own K/V, applied up to three
  times; it shares the embedding and the output head. A verify writes GDP state
  and conv history to a second bank, so no snapshot is copied; after a partial
  acceptance the recorded projections of the accepted rows are replayed from the first.
* **Images.** A 30-layer tower (patch 14, 2×2 merge, 2-D rotary positions); each image is
  written as rows of `[IMG]` with a `[IMG_BREAK]` after each row and `[IMG_END]` after the last.
* **Text prompts** start with `<s>`, as on Mistral's server, unless the request
  sets `add_special_tokens: false`.

Matrices that read the same input are stored as one (the six GDP projections; the
router and the experts' down projection), so each needs one GEMM.

## 3. Memory plan

Everything resident would be 105.8 GiB of 121.6 and leave ~10 GiB for KV and
state. **The n-gram table is the fix**: 38 GiB, read 16 random rows per token
at one layer, so it stays `mmap`'d and is never copied or pinned. It lives in
the page cache, which the kernel evicts under pressure and which doubles as a
free adaptive hot-row cache (~22% hits). Inkling-2's six per-layer attention
projections are fused at load into one resident `qrg_sink_w`/`kv_w` copy
(saving 0.89 GiB over a repacked copy).

| | BF16 | FP8 |
|---|---:|---:|
| resident weights | 67.7 GiB | 37.0 GiB |
| n-gram table (page cache) | 38.2 GiB | 19.1 GiB |

Per sequence, on top:

| state | size |
|---|---|
| QSA K+V (10 layers × 2 heads × 256 × 2 × 2 B) + pooled indexer keys (640 B) | 20.6 KiB/token bf16; fp8 / nvfp4 KV hold 1.89× / 3.14× the tokens (§5.7) |
| DeltaNet + conv + PLE conv + indexer tails + MTP head bookkeeping | **61.6 MiB fixed**, any length |

With BF16 weights and bf16 KV: 2 streams at 1M, 5 at 512k, 20 at 128k. The
measured max-context rows, the drafter each was taken with and the headroom the
plan still overstates are in [`docs/bench/qwen4-35b-a3b.md`](bench/qwen4-35b-a3b.md).
`memplan` prints the plan for any configuration, counting the n-gram table and
`MemAvailable`, and the engine refuses one that does not fit before it
allocates anything.

Every allocation the engine makes is a row of a CPU-only layout table
(`crates/tenyak-cuda/src/bufspec.rs`): a `BufSpec { name, bytes, alias_of }`,
the `BufBacking` its bytes are made of — `Device`, `Pinned`, `Reserve` (address
space only), `Map` (memory committed inside a reservation) or `External`
(already resident in another process) — and the instance `index` that tells
repeated names apart (a layer, a slot, a visit, a tensor id, a mapping
ordinal). The allocator consumes the rows in order and allocates exactly the
bytes they carry, so a plan and an allocation cannot drift; each owner then
checks its live buffers against the table it allocated from. A row with
`alias_of` is a view (`DeviceBuf::borrowed`): it has the view's length and its
root's backing, and adds nothing to a total. `Device` plus live `Map` is the
local committed payload; `Pinned` is host staging and `External` is counted
where it already lives.

One pure `memplan::MemoryPlan` (issue #113) assembles those tables and the
model-specific metadata into a single row ledger (device, pinned, mapped and
real host storage; reserves and views cost nothing beyond their roots), four
phases — **Boot**, **Warm**, **Steady**, **LongPrefill** — and their simultaneous
substeps. A phase's peak is the largest substep, never a sum; replacement
substeps charge the new and predecessor roots while both are live, and packing
charges the selected slab plus scratch while background loader staging is gone
(the foreground staging pair persists). `Engine::build`, `memplan` and
`tenyak-serve` all project this object; the old `Qwen4Plan`/`dflash_bytes` and
ad-hoc coded/prefix guards are gone. `memguard::MarginPolicy` owns the one
calibrated startup allowance `STARTUP_UNMODELED = 3648 MiB` (3.5625 GiB =
3,825,205,248 B; #114 D2 and "U stop": `U = max(3.25 GiB, ceil_64MiB(max R_boot over the
counted runs) + 256 MiB)`, one constant for both models, max counted `R_boot`
3,540,713,800 B; stop above 3.75 GiB, never lowered), the 8 GiB optional floor and HC's 1 GiB live drift (9 GiB). Under this reserve some published
configurations need more than 115 GiB free and refuse there; the list is in
[the benchmark notes](bench/README.md#verified-maximum-context). The README's
recommended contexts still boot at 110 GiB. Static capacity uses `total`: `required peak + U`. Optional
candidates also carry an **informational** forecast `S - (T + U)` against the
8 GiB floor (9 GiB for HC), where `T` is the candidate's whole peak and `S`
is the snapshot's starting `MemAvailable` or, without a live sample,
`total - HOST_BASELINE` (the median of `total - start` over the counted
calibration runs). The forecast feeds the `memplan` static column and the
printed keep-dense / keep-HC minima (`T + U + floor`) and is **not a veto**:
the startup live check and the pack-time re-check decide the effective
choice. Live admission uses the fresh `MemAvailable`: the required check,
then optional dense/RAM at `whole peak + 8 GiB` and HC at `whole peak + 9
GiB`; the forecast is printed under live admission with its `S` and its own
reason. Missing values or `TENYAK_SKIP_MEMGUARD=1` follow the existing guard
semantics, while structural validation and total/warmer checks remain. Late checks reuse the same plan
with the updated outstanding rows (pending weights, remaining pooled pages,
pending slab/scratch, lazy growth); they only downgrade still-unallocated
choices. `memplan` and the startup log print the minimum `MemAvailable` to
boot, the **plan-level** figures to keep dense and keep HC, the required peak,
the four phase peaks (Boot/Warm/Steady/LongPrefill), one line per automatic
downgrade (requested, effective, failed comparison), and
`[memory] effective_peak_bytes=N`. The plan-level figures are not live safety
floors: the pack-time live check also sees the unmodeled draw; the measured
live start `MemAvailable` needed to keep dense coding is in
[the benchmark notes](bench/README.md#verified-maximum-context). Boot smokes
record the startup residual `R_boot = draw −
allocated slab − required_peak` (with `effective_peak` residual informational)
and the memory/RSS breakdown.

### 3.1 Loader

`crates/tenyak-model/src/store.rs`:

1. **Boot** `mmap`s every shard and parses the headers; nothing is read. The
   shards are not `cudaHostRegister`ed: that would pin the n-gram rows the
   page cache should be free to evict.
2. **Promotion.** A tensor is copied to device memory the first time it is
   needed, at **expert granularity**: a layer's stacked expert tensor is
   reserved whole (VMM) and only the routed experts' slices are copied, so a short
   prompt reads only the experts it routes to. Copies are staged `O_DIRECT` reads into
   pinned buffers and async DMA on 16 threads; a background warmer fills in
   the rest (`TENYAK_WARM`). Page-cache source pages are released with
   `posix_fadvise(DONTNEED)` once copied, so a restart is a cold load unless
   a holder runs.
3. **n-gram table**: `MADV_RANDOM` (default readahead read ~200× the bytes
   needed), gathered by 8 threads straight from the page cache, the next
   chunk's rows prefetched with `WILLNEED` during prefill. FP8 rows are
   dequantised in the gather.
4. **`tenyak-hold`** keeps every resident weight in one device allocation and
   exports it over CUDA IPC: a new engine maps it in ~0.7 s.

## 4. Performance model

* **Decode** is weight-bandwidth bound: ~6.6 GB/token as stored at 233 GB/s is a
  28.3 ms floor (BF16). The coded dense weights (#60) read 0.86 GB less, so the floor
  to hold a token against is the bytes-actually-read one (24.84 ms BF16 / 20.56 ms FP8 at 8k at
  `dad706b`, `tools/prof/floor.py --coded-log`), and the engine runs at 1.14× of it (28.22 / 23.44 ms,
  the same commit). #71's coded hyper-connection weights take another 0.16 GB off that floor (19.89 ms
  FP8 at 8k), where the step measures 22.61 ms — 1.137× of the new floor. Kernels use
  programmatic dependent launch, so small kernels hide under the next GEMV's
  weight prefetch, and decode graphs are replayed up to 64 rows: a pass is captured
  on its key's second sighting, once the weights are resident and the coded copy
  has settled, and the cache holds 64 graphs and is flushed whole when
  full (`tenyak:graph_*` in `crates/tenyak-serve/README.md` measures this policy).
  One driver, `Runtime::graph_pass` (`runner/graph.rs`), does this for every model:
  a runner supplies its key, its exclusions and `capture_ready`.
  The graph key is `(t, ngroups, gdn_chunked, nrows, rec, mrope)`: per-group
  lengths reach kernels as device data, so batches with the same row count, group
  count and DeltaNet branch reuse one graph.
* **Speculative decoding** reads dense weights once per step for several
  tokens, but each extra verify row costs ~5–8 ms of distinct expert reads,
  which caps the gain at ~1.3× (MTP) to ~1.7× (DFlash2) at one stream. Every
  verify-path kernel computes row i exactly as a one-row forward would, so
  speculative output is **bit-identical** to plain decoding.  The accept and
  settle loop exists once, in `spec.rs`; a model supplies the precheck,
  snapshot, rollback and sync hooks (`arch/qwen4/verify.rs`,
  `arch/inkling2/verify.rs`).
* **Batching** shares dense reads and overlapping expert reads: 32 real
  streams touch 56–64 of 256 experts per layer.
* **Prefill** touches every expert per chunk (a 128-token chunk already hits
  ~98%), so larger chunks amortise the 60 GiB of experts: the default chunk
  is 16384 rows, ~5,300 tok/s, ~1.45× above the GEMM roofs. At long context
  the indexer grows: 9.5% of prefill at 128k, 30% at 512k, 48% at 1M.
* **Cold boot** is disk-bound: 67.7 GiB (72.7 GB) at 10.8 GB/s is ~6.7 s.

## 5. Architecture

**Rust host + CUDA C++ kernels**, built with `cargo` and a `build.rs` that
runs `nvcc` for `sm_121` (`sm_121a` for the block-scaled FP4/FP8 MMA kernels). Model capabilities (chat format, quantisation methods, prompt lookup, coded weights, QSA indexer, drafters, vision/video/mrope, KV formats, the decode expert crossover) are one pure table in `tenyak_model::ModelArch::caps`; add a model's row there instead of comparing `ModelArch` at feature sites. A tokenizer's chat format is decided from its control tokens or an explicit `tenyak_chat_format`, and must be the model's (`ModelConfig::load_tokenizer`). A drafter plugs in through `DrafterOps` (its per-slot state) and `DraftDriver` (drafting with engine access) in `spec.rs`: each runner holds one `ActiveDrafter`, and a new drafter implements both and is constructed into it. Model-specific types carry the model's prefix; an unprefixed engine type is shared. Rust owns mmap, scheduling, batching, tokenization
and the server; CUDA owns the math. Dense GEMMs go through cuBLASLt
(autotuned, plans cached); everything else is hand-written in `kernels/`:
the MoE (fused small-T GEMV path for decode and verify, a pipelined grouped
mma GEMM for prefill), Gated DeltaNet (recurrent for decode, a parallel
prepass + chunk scan for prefill), QSA (tensor-core indexer scoring, a
tile-union tensor-core attention for prefill and a flash-decoding split for
decode), hyper-connections, PLE and vision. A model is driven by its runner
under `crates/tenyak-engine/src/arch/`, on the shared runtime in `runner/`; the
scheduler does continuous batching with chunked prefill over a fixed number of
slots.

**One way to build an engine.** `EngineOptions` (what the caller chose: the
model directory, sizes, KV format and pool, `DrafterPlan`, draft length,
start-up attachments) resolves against the checkpoint's config and
`ModelArch::caps` into an `EngineSpec`, which also holds the check and warm-up
knobs, read from the environment once. Everything that can be refused without
opening a weight is refused there. `Engine::build` takes only the spec,
`EngineSpec::plan_request` is the memory plan's request (`memplan` calls it
too), `--print-options` prints the spec, and the bench `--json` files carry it
as `engine`, without paths.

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

One lifecycle driver (`slots.rs`) owns which slots are free, live or kept
(released with their state, as a finished request's is); the model's state pool
and the drafter implement `SlotState` to claim, reset and free their part.

**Matching.** A prompt resumes at `r = max cache point <= min(LCP,
prompt_len - 1, first image row)` over every slot, where LCP is against the
tokens that slot was fed. An idle slot offers its live end and the snapshots
it holds; a busy one (prefilling or decoding) only its snapshots: its rows
below its committed length do not change while it decodes (rollback only
rewinds rows past it), so they are copied between two of its steps. A
decoding request keeps a snapshot of its own live end, every
`--prefix-reply-every` tokens (the *reply* cache point below), so a next turn
that arrives while the reply is still generating resumes within that many
tokens of what the client has seen, instead of at the previous prompt's end.
Image and video placeholders end the match (different images share one id).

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
  `--prefix-min-split` of it;
* a reply snapshot: a request that is still decoding takes a snapshot of its
  committed length every `--prefix-reply-every` tokens (default 64; 0: off;
  the library default is 0).  It costs one device-to-device copy of the
  running state (~0.6 ms by bandwidth; a 65k-token reply decoded at 56.97
  tok/s with it against 56.72 without, so it is lost in the noise), a slot keeps its
  newest two (the older one is dropped when a new one is taken, so the pool
  cost is at most 2 segments per decoding slot whatever the reply length),
  and none is taken for a request with images or once a placeholder is in
  its reply (`resume_limit` stops every match there).  It is taken between
  steps (`Scheduler::flush_sync`), where every decoding sequence's drafter
  state is settled: a speculative step's rows past the committed length are
  rolled back and the head fill the last call owed has run, so it holds the
  state a finished request's live end would.  A slot that is released keeps
  its replies, which is what a next turn resumes from when a stop string or a
  cancel left the engine having fed tokens the client never kept.

**Snapshot pool.** One pool for all slots, `--prefix-checkpoints` per slot
(default 4, so 16 for 4 slots; shown at startup and by `memplan`). A full pool
evicts in tiers, least recently used (taken or restored) first within a tier:
tier 0 is a snapshot one slot holds (its shallow boundaries and tails, and a
slot's older reply snapshot), tier 1 a snapshot two or more slots hold (the
system + tools block every conversation of an agent client copied), tier 2 the
protected ones, each slot's deepest snapshot and its deepest that is not a
reply (its prompt end).  Plain LRU was the policy before (`EvictPolicy::Lru`,
kept for the benches and `prefixcheck`'s control): one 90k-token prompt owes
~10-13 snapshots in a prefill, all newer than anything the other slots hold,
so it evicted their prompt ends, and a next turn that does not extend a slot's
live end exactly (a re-render that tokenises the reply differently, a stop
string, an edit) then resumed at the shared system block instead
(`prefixbench --agent`, `docs/bench/qwen4-35b-a3b.md`).  Tier 2 holds at most
two snapshots per slot, so it is reached only when `--prefix-checkpoints` is
2 or less.  A pool sized by prompt length was rejected: a segment is a fixed
61.6 MiB whatever the length, the pool is preallocated and memguarded, and an
elastic pool would take runtime allocations from the memory the KV budget
shares, with the same eviction problem at the new size; so was a hard per-slot
quota (a shared snapshot has several holders, and dropping one frees
nothing).  A snapshot belongs to its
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
state (`TENYAK_CHECK=reset-poison` fills the KV and pooled keys with NaN on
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
`<|im_start|>`). After a reply-snapshot hit under MTP with more than one
draft row, the head rows of the reply span were written from the draft's own
hidden states rather than rebuilt from the trunk's, so they may differ from a
cold prefill's (§2, "Rollback"): the same cost, acceptance and not output
(`prefixcheck` asserts the trunk's rows and tokens bit-identical in every
speculation mode, and the whole end state (trunk, MTP head and DFlash2 ring
or DSpark state) after a reply hit for plain decoding, MTP k=1, DFlash2 and
DSpark; not for MTP k >= 2).  The end-state digest hashes the MTP head's
indexer tail over its live entries only: `k_qsa_tail_update` writes just the
first `idx_tail_len` of the `compress_ratio` slots, so the others hold bytes
from earlier calls that nothing reads, and they differ between a request
that stepped by 2 over a group edge and a cold one that stepped by 1.
The DFlash2 ring is part of a snapshot, so drafts after a cut-back or a copy
read the right context.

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

* **Thinking.** Qwen4: the mask applies only outside the reasoning block: with
  thinking on, the template ends in `<think>` and the grammar starts after
  `</think>`; with it off the template ends in `<think></think>` and the
  grammar applies from the first token.  Inkling has no block to close: its
  grammar applies from token 0 and itself admits `<|content_thinking|>`
  messages only when thinking is on (`build_lark`'s `thinking`, from
  `Thinking::opened`).  Effort 0 is just a line in the system message and does
  not stop it reasoning: until #97 the grammar admitted thinking regardless,
  and a thinking-off request spent 177 of its 200 tokens reasoning and ran out
  of budget inside the JSON.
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

### 5.4 Admission, timeouts and shutdown (`worker.rs`, `api/mod.rs`, `signals.rs`)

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

### 5.5 `n > 1`: one prefill, forked (`scheduler/mod.rs`, `prefix.rs`)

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

### 5.6 Pooled KV cache (`kvpool.rs`, `state.rs`, `scheduler/mod.rs`)

`--kv-cache-gb G` (`EngineOptions::kv_pool`) replaces the
`slots x max_len` reservation with one budget of G GiB for the trunk's QSA KV rows and pooled indexer keys and the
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
* **Cost.**  See `docs/bench/qwen4-35b-a3b.md` "Concurrency: pooled KV" for the A/B.  Pages are 2 MiB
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
* **Per-slot floor (`--kv-slot-floor N`, #136).**  With `--kv-cache-gb` a
  slot may be given a floor of `N` rows (`0 < N < max-len`): within the same
  budget every slot keeps at least `kv_fresh(N)` bytes, like the dense
  layout's per-slot reservation but counted in the shared budget.  An idle
  slot below that floor is not evicted for another slot's growth, and
  admission needs room for the other slots' floors (`slot_cap = budget -
  (slots - 1) × floor`); an `n > 1` fork credits the destination slot's
  unfilled floor and protects the source and destination slots.  The floor
  bytes are what one fresh slot maps at `N` rows; `memplan --kv-slot-floor N`
  prints the floor, slot cap and the budget `needed` to admit one slot at
  `max-len` while the others hold their floors.  The floor is a guarantee on
  the KV **budget**, not on live host memory: `--kv-cache-gb` and the floor
  can promise budget that host `MemAvailable` no longer has, so the live
  checks below still govern startup and runtime growth and may release any
  idle slot's physical pages, including a slot below its floor.
* **Live memory guard (#185).**  Pooled growth reads `MemAvailable` once per
  step (a registered `TENYAK_CHECK=kv-mem-available-kib` override treats it
  as `N` KiB for checks).  Growth that would leave under 8 GiB free first
  releases idle slots' cached pages (LRU), including below-floor idle slots
  because unmapping returns their full pages to `MemAvailable`; below 1 GiB it refuses before
  mapping anything, preempting the youngest eligible request or ending with
  `Length` instead of failing the step.  Map-ahead maps only above 8 GiB.
  Admission and forks that would leave under 8 GiB wait (the worker backs
  off on its command channel rather than spinning) and resume when memory
  recovers, so a waiting fork choice or queued request is not dropped.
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

**Exactness.**  `kvpoolcheck` holds a sequence grown page by page
bit-identical to the dense layout (control: a live page swapped for a zeroed
one), and the scheduler checks pass with `--kv-cache-gb`. A
multi-sequence speculative step runs only below its 16-row cap: at 16+
sequences it would draft nothing yet snapshot every sequence.

### 5.7 Quantised KV cache (`tenyak_kvq.cuh`, `state.rs`)

`--kv-cache-dtype fp8 | nvfp4` (`EngineOptions::kv_dtype`) stores the QSA
layers' K and V rows quantised; bf16 stays the default and its path is the old code.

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
  CUDA cores (the QSA kernels target plain `sm_121`, which has no FP4 MMA): the FMA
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
* **Inkling-2-Mini (issue #62).**  The same row format and read contract
  (`kvq_row_bytes(FP8, 8, 128)` = 1,056 B, 1.94× fewer), for the **global**
  visits' K and V and DSpark's full-attention KV. The sliding-window rings
  stay bf16. The trunk's fp8 write is fused into `k_qkvr_prep<FP8>` (a warp holds its head
  lane-strided; `kvq_store_head_fp8_strided` takes the same amax, scale and
  codes as the Qwen4 writer, from bf16-rounded values); the read is
  `k_attn_decode_gqa<NREP, FP8>` (a lane's 16 dims are one `uint4`; raw rows
  are prefetched and dequantised in the compute loop), the other decode
  kernels, and `k_attn_prefill_mma<HD, FP8>` (raw rows staged with `cp.async`,
  dequantised into one bf16 tile; 34,304 B for the Q/K/V union against bf16's 34,816, 40,192 B against 40,704 B of total static smem).  The C ABI
  carries `kv_fmt` and the slot stride in **bytes**; each kernel converts to
  its storage unit, so the bf16 instantiations are the old code (SASS
  identical).  `kvqcheck`'s Inkling arm holds every instantiation to the same
  bit-for-bit contract; NVFP4 is refused for Inkling.

### 5.8 Prefix store (`prefixstore.rs`, `prefix.rs`)

`--prefix-cache-gb G` keeps cached
prefixes beyond the slots, so more conversations stay warm than there are
slots.  Off by default; without it nothing changes.

**Why still, after the pooled KV cache.**  With `--kv-cache-gb` a slot is
cheap, so raising `--slots` also keeps more conversations warm: 8
conversations on 8 slots (pooled, 8 GiB) all resume from their slot, with
the same TTFT as the store gives on 4 (~290 vs ~295 ms a turn at 4k).  For the issue's literal case, `--slots 4`, it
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
  the complete groups, and each drafter's aux banks
  (`DrafterOps::prefix_banks`: the MTP head's KV rows and keys, DSpark's KV);
  `Engine::store_ranges`, the same ranges a copy between slots moves) and its resume points, each a
  copy of the running state (the snapshot pieces): the live end, and the
  pool snapshots the slot holds, at most `--prefix-checkpoints` of them, the
  most recently used.  A slot cut back in place stores what it held past
  the resume point first (§5.1).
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
  cut into 2 MiB blocks.  The RAM arena is optional and whole-block: an
  explicit positive sub-block request is refused, and under memory pressure
  the plan drops the whole request to 0 (never an intermediate size) with one
  `[memory] prefix RAM requested=... effective=0 reason=...` line while
  retaining snapshots and the configured disk tier.  The disk tier's pinned
  staging ring is 4 × 64 MiB (4 × 4 MiB under a 512 MiB disk budget);
  snapshots and the ring are charged in the plan even for pooled KV, separately
  from the budget. An entry's rows and each point take a run of
  blocks, contiguous when the arena allows, else scattered (more copies,
  nothing else).  A save evicts entries until it fits, then drops its
  oldest points, then gives up (`skipped`).  All copies go on the engine
  stream, so a block freed and reused is ordered with every read of it.
  Copies run at device bandwidth: a 4k conversation (rows + three state
  copies, ~280 MB) is a few ms each way.
* **Exactness.**  A store hit is the same copy as a hit copied from another
  slot, so the same rule holds: bit-identical to a cold run split where the
  history's calls ended (`prefixcheck`, with four negative controls).
* **Visible.**  `/health` `prefix_cache.store` (budget, used, entries,
  points, hits, hit tokens, saves, evictions, superseded, skipped);
  `/metrics` `tenyak:prefix_store_{hits,hit_tokens,saves,evictions}_total`,
  `tenyak:prefix_store_usage_perc`, `tenyak:prefix_store_entries`.
* **Disk tier.**  `--prefix-store-dir DIR` adds an `O_DIRECT` NVMe tier
  (write-behind under `--prefix-cache-gb`, or alone with `0`): no page-cache
  footprint, per-chunk checksums, and entries tagged with a fingerprint of
  the weights, config, KV dtype and drafter (built in
  `crates/tenyak-engine/src/fingerprint.rs`, shared by both runners), so they
  survive a restart when it and the build's numerics identity match
  (`crates/tenyak-serve/README.md`, "Prefix store").
  An entry's identity is that model digest plus the **build identity** — the
  `KERNEL_ID` of its canonical SASS, `NUMERICS_EPOCH`, the registry's
  `affects_numerics` knobs and the cuBLASLt version — plus the cuBLASLt picks
  it was computed with.  Another model's entries are kept.  This model's
  entries from another build, and every entry of an older store layout (the
  current one, v4, frames the aux banks by id; of an older header only the
  magic and version are read), are **kept on disk, skipped and never
  restored**, outside `--prefix-store-gb`, and reported at open with their GiB;
  `--prefix-store-prune` removes them under an exclusive lock on
  `DIR/.tenyak-prefix-store.lock` that every open tier holds shared.  `flock`
  coordinates processes on one host, so `--prefix-store-dir` is meant for local
  NVMe, not an NFS `nolock` mount.  Two concurrent writers on one directory
  stay unsupported.  `--prefix-store-trust-build` (development only) restores
  another build's entries and tags what it writes so no normal run ever
  restores it.
