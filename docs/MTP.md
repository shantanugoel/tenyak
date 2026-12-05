# MTP head in `Qwen/Qwen4-35B-A3B` — exact semantics

Status: **implemented and verified** in `crates/tenyak-engine/src/mtp.rs`.
`mtpcheck` passes 23/23 on the tiny oracle model and on the real checkpoint;
`mtpspeed` measures the accept length and the decode speedup.  §11 records what
the measurements showed, including where this document's expectations did not
hold.

Every claim below is tagged **[V]** (verified in a source I read, URL given) or
**[I]** (inferred / cross-engine agreement without a single authoritative
source). Open questions are in §9.

---

## 0. TL;DR

The checkpoint ships a **1-layer MTP head** (`mtp.*`, ~31 tensors). It is a
*hyper-connection* (HC) block with **4 parallel residual streams of width 2048**
(`hc_count = 4`), one full-attention **QSA** layer, and its own 256-expert MoE.

The head is **not** a plain "next-token MLP". Its input is a **pair**:

* the **embedding of the token whose successor we predict** (`embed_tokens`,
  shared with the trunk — there is no dedicated MTP embedding table), and
* the **hc-wide (4×2048 = 8192) multi-stream hidden state** produced by the
  previous step, taken **before** the trunk's final hyper-connection mixer.

Those two are fused by **element-wise addition** (the embedding projection is
broadcast to all 4 streams) — *not* by concatenation and *not* by a gate.

The single MTP layer is **re-used recursively** to produce further draft
tokens; there is only one set of MTP weights. The draft tokens are produced by
the **main model's `lm_head`** (shared; there is no MTP-specific head).

vLLM's official recipe runs it with `num_speculative_tokens = 3`; SGLang's
cookbook reports an accept length of **3.30–3.49 tokens/step**.

---

## 1. What the checkpoint actually contains

### 1.1 Config (local `models/qwen4-35b-a3b/config.json`) **[V]**

```
text_config.hc_count                       = 4
text_config.hc_lowrank                     = 256
text_config.hidden_size                    = 2048
text_config.num_hidden_layers              = 40
text_config.num_experts                    = 256
text_config.num_experts_per_tok            = 8
text_config.moe_intermediate_size          = 512
text_config.shared_expert_intermediate_size= 512
text_config.num_attention_heads            = 16
text_config.num_key_value_heads            = 2
text_config.head_dim                       = 256
text_config.vocab_size                     = 248320
text_config.rms_norm_eps                   = 1e-6
text_config.tie_word_embeddings            = false
text_config.full_attention_interval        = 4

text_config.mtp = {"hybrid": true,
                   "layer_types": ["full_attention"],
                   "mtp_use_hidden_state_from_layer": null,
                   "num_hidden_layers": 1,
                   "rope_theta": 10000000}
text_config.mtp_num_hidden_layers          = 1
text_config.mtp_use_dedicated_embeddings   = false
```

Note `text_config` has **no** `rope_parameters` / `rope_theta` key of its own
(transformers v5 uses `rope_parameters`, default `None`) — see §9.4.

### 1.2 The 31 `mtp.*` tensors, with **verified** shapes

Shapes were read directly from the safetensors **headers** of shards 31–33 of 33
(HTTP range request on
`https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/model-000{31,32,33}-of-00033.safetensors`),
cross-checked against the local `models/qwen4-35b-a3b/model.safetensors.index.json`. **[V]**

> ⚠️ The task briefing said `mtp.pre_fc_norm_hidden.weight` is `[2048]`.
> **It is `[8192]`.** That is `hc_count(4) × hidden_size(2048)`, i.e. one
> gamma per element of the *hc-wide* hidden state, not per element of a single
> 2048-wide stream.

| tensor | shape | role |
|---|---|---|
| `mtp.fc_embedding.weight` | `[2048, 2048]` | projects the (normed) token embedding → `Z` |
| `mtp.fc_hidden.weight` | `[2048, 2048]` | projects the (normed) hidden state, **shared across the 4 streams** → `F` |
| `mtp.pre_fc_norm_embedding.weight` | `[2048]` | Gemma-style RMSNorm gamma for the embedding branch |
| `mtp.pre_fc_norm_hidden.weight` | `[8192]` | Gemma-style RMSNorm gamma for the hc-wide hidden branch |
| `mtp.hyper_connection_mixer.hc_norm.weight` | `[8192]` | grouped RMSNorm gamma of the **final** mixer |
| `mtp.hyper_connection_mixer.input_mix_weight_down.weight` | `[256, 8192]` | low-rank down-proj of the final mixer |
| `mtp.hyper_connection_mixer.input_mix_weight_up.weight` | `[8192, 256]` | low-rank up-proj of the final mixer |
| `mtp.layers.0.attn_hyper_connection.hc_norm.weight` | `[8192]` | grouped RMSNorm gamma (attn HC) |
| `mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight` | `[256, 8192]` | attn HC down-proj |
| `mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight` | `[8192, 256]` | attn HC up-proj |
| `mtp.layers.0.attn_hyper_connection.block_inject_weight.weight` | `[4, 8192]` | per-stream injection logits (attn HC) |
| `mtp.layers.0.mlp_hyper_connection.hc_norm.weight` | `[8192]` | grouped RMSNorm gamma (mlp HC) |
| `mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight` | `[256, 8192]` | mlp HC down-proj |
| `mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight` | `[8192, 256]` | mlp HC up-proj |
| `mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight` | `[4, 8192]` | per-stream injection logits (mlp HC) |
| `mtp.layers.0.self_attn.q_proj.weight` | `[8192, 2048]` | 16 heads × (256 `q` + 256 `gate`), interleaved per head |
| `mtp.layers.0.self_attn.k_proj.weight` | `[512, 2048]` | 2 KV heads × 256 |
| `mtp.layers.0.self_attn.v_proj.weight` | `[512, 2048]` | 2 KV heads × 256 |
| `mtp.layers.0.self_attn.o_proj.weight` | `[2048, 4096]` | 16 heads × 256 → 2048 |
| `mtp.layers.0.self_attn.q_norm.weight` | `[256]` | RMSNorm over head_dim |
| `mtp.layers.0.self_attn.k_norm.weight` | `[256]` | RMSNorm over head_dim |
| `mtp.layers.0.self_attn.indexer.index_qk_proj.weight` | `[640, 2048]` | `(indexer_n_heads 4 + indexer_kv_heads 1) × indexer_head_dim 128` |
| `mtp.layers.0.self_attn.indexer.q_layernorm.weight` | `[128]` | indexer query RMSNorm |
| `mtp.layers.0.self_attn.indexer.k_layernorm.weight` | `[128]` | indexer key RMSNorm |
| `mtp.layers.0.mlp.gate.weight` | `[256, 2048]` | MoE router |
| `mtp.layers.0.mlp.experts.gate_up_proj` | `[256, 1024, 2048]` | 256 routed experts, fused gate+up |
| `mtp.layers.0.mlp.experts.down_proj` | `[256, 2048, 512]` | 256 routed experts, down |
| `mtp.layers.0.mlp.shared_expert.gate_proj.weight` | `[512, 2048]` | shared expert |
| `mtp.layers.0.mlp.shared_expert.up_proj.weight` | `[512, 2048]` | shared expert |
| `mtp.layers.0.mlp.shared_expert.down_proj.weight` | `[2048, 512]` | shared expert |
| `mtp.layers.0.mlp.shared_expert_gate.weight` | `[1, 2048]` | sigmoid gate on the shared expert |

**Absent** (verified): `mtp.embed_tokens.*`, `mtp.lm_head.*`,
`mtp.shared_head.head.*`, any `mtp.*` attention/output norm other than the
three listed. The only LM head in the checkpoint is the top-level
`lm_head.weight`, and the only embedding table is
`model.language_model.embed_tokens.weight`. **[V]**

---

## 2. Notation

* `H = 2048` hidden size, `HC = 4` streams, `L = 256` low-rank, `E = 256` experts.
* A "hc-wide" state is `S ∈ R^{T × HC·H} = R^{T × 8192}`.
  **Layout is HC-outer / HS-inner** (checkpoint-native):
  `S[:, j, :]` is stream `j ∈ {0..3}`. **[V]**
* `RMS(x; w)` = Gemma-style RMSNorm: `w ⊙ x / sqrt(mean(x²) + eps)` computed
  in fp32, with **`w` scaled as `(1 + w)`**. **[V]**
* `GroupedRMS(x; w, g=H)` = same, but the mean-square is taken **per group of
  `g = 2048` elements**, then the (hc-wide) gamma is applied element-wise.

---

## 3. The forward computation

### 3.1 Inputs to one MTP step

| symbol | shape | source |
|---|---|---|
| `t` | `[T]` | token ids (previous token(s)) |
| `x = embed_tokens(t)` | `[T, 2048]` | **shared trunk embedding** (no dedicated MTP embedding) |
| `S` | `[T, 8192]` | hc-wide hidden state from the previous step (see §4) |

`S` is the **pre-final-mixer** multi-stream state, i.e. the residual stream
*after* the last trunk layer's combine but *before*
`hyper_connection_mixer`. **[V]**

### 3.2 The two pre-FC norms

```
x̃ = RMS(x ; mtp.pre_fc_norm_embedding.weight)          # reduction over H = 2048
S̃ = RMS(S ; mtp.pre_fc_norm_hidden.weight)             # reduction over HC*H = 8192   ⚠ see §9.1
```

Both use the `(1 + w)` convention and fp32 accumulation. **[V]**

> ⚠️ **Discrepancy**: vLLM and SGLang compute **one** RMS over all 8192
> elements; llama.cpp computes **one RMS per 2048-wide stream**. See §9.1.

### 3.3 The two projections

```
Z   = fc_embedding(x̃)            # W_e = mtp.fc_embedding.weight  [out=2048, in=2048]
F_j = fc_hidden(S̃[:, j, :])       # W_h = mtp.fc_hidden.weight     [out=2048, in=2048]
```

`fc_hidden` is applied **per stream** but the **same weight matrix is shared by
all 4 streams** (the weight is `[2048, 2048]`, i.e. it does not carry a stream
axis). `F ∈ R^{T × 4 × 2048}`. **[V]**

### 3.4 Fusion — **addition**, broadcast over streams

```
S'[:, j, :] = F[:, j, :] + Z            for j = 0..3
```

* **Not** concatenation. (vLLM's docstring explicitly contrasts this "fusion"
  with "the `Linear(2H, H)` + repeat used by other MTP variants".) **[V]**
* **Not** gated. **[V]**
* llama.cpp implements the same thing by *merging* the two 2048×2048 matrices
  into one `[4096, 2048]` GGUF tensor `nextn.eh_proj` and multiplying against
  `concat(e_norm, h_norm)`; algebraically identical. **[V]**

### 3.5 The MTP decoder layer (one layer, `mtp.layers.0`)

Structurally identical to a trunk `full_attention` layer, but with the MTP's
own weights.

**a) attn hyper-connection — mix**

```
n   = GroupedRMS(S' ; attn_hyper_connection.hc_norm.weight, g = 2048)   # [T, 8192]
u   = silu( input_mix_weight_down(n) / HC )                            # [T, 256]
g   = sigmoid( input_mix_weight_up(u) )                                 # [T, 8192]
m   = mean_j ( g[:, j, :] ⊙ n[:, j, :] )                                # [T, 2048]  ← block input
```

**b) QSA self-attention on `m`**

```
q, gate = per-head split of q_proj(m)      # q_proj.weight [8192, 2048] = 16 × (256 q | 256 gate)
q       = RMS(q ; q_norm.weight)            # over head_dim = 256
k       = RMS(k_proj(m) ; k_norm.weight)    # [512, 2048] → 2 KV heads × 256
v       = v_proj(m)                         # [512, 2048]
q, k    = RoPE(q, k)                        # partial_rotary_factor = 0.25
o       = attention(q, k, v) ⊙ sigmoid(gate)         # QSA top-k selection via the indexer
a       = o_proj(o)                         # o_proj.weight [2048, 4096] → [T, 2048]
```

The QSA indexer (`index_qk_proj.weight [640, 2048]`,
`(4 + 1) × 128`) produces the sparse top-k selection over compressed KV
cells; `indexer_compress_ratio = 4`, `indexer_budget = 2048`. **[V]**

**c) attn hyper-connection — combine**

```
ι   = 2 · sigmoid( attn_hyper_connection.block_inject_weight(n) / HC )   # [T, 4]
S''[:, j, :] = S'[:, j, :] + ι[:, j] · a
```

**d) mlp hyper-connection — mix** — same algebra as (a) with
`mlp_hyper_connection.*` weights → block input `m2 ∈ R^{T × 2048}`.

**e) MoE on `m2`**

```
router = mlp.gate(m2)                      # [256]
top-8 of 256 experts, gate_up_proj [256, 1024, 2048], down_proj [256, 2048, 512]
shared expert: shared_expert.{gate_proj,up_proj} [512, 2048], down_proj [2048, 512]
                gated by sigmoid(shared_expert_gate.weight [1, 2048])
b ∈ R^{T × 2048}
```

**f) mlp hyper-connection — combine**

```
S'''[:, j, :] = S''[:, j, :] + ι'[:, j] · b        # ι' from mlp_hyper_connection
```

> vLLM's NVIDIA HC implementation *delays* each combine to the next HC
> module's mix boundary ("combine_and_mix"); the fused form is algebraically
> identical to the eager HF formulation
> `hidden = hyper_input + (block_out ⊗ injection_weights).flatten(-2)`. **[V]**

### 3.6 The final mixer — **two outputs**

`mtp.hyper_connection_mixer` is the *mix-only* variant (no
`block_inject_weight` in the checkpoint — matching `use_combine=False`). **[V]**

```
N   = GroupedRMS(S''' ; hyper_connection_mixer.hc_norm.weight, g = 2048)  # [T, 8192]
U   = silu( input_mix_weight_down(N) / HC )                               # [T, 256]
G   = sigmoid( input_mix_weight_up(U) )                                   # [T, 8192]

sample_hidden = mean_j ( G[:, j, :] ⊙ N[:, j, :] )     # [T, 2048]  → lm_head
multi_hidden  = S'''                                   # [T, 8192]  → next draft step
```

**Two tensors leave the MTP head:**

* `sample_hidden` — single stream, feeds the **shared** `lm_head` → draft logits.
* `multi_hidden` — the hc-wide pre-final-mixer state, feeds the **next**
  draft step.

vLLM names this "**scheme A**". **[V]**

---

## 4. The draft-token loop

### 4.1 Where the MTP's `S` comes from

The trunk model, on its last layer, holds the hc-wide residual `S_target`
(`[T, 8192]`, post-combine, pre-final-mixer). The trunk's final mixer then
produces `sample_hidden_target` for the LM head.

* **Step 0** of drafting uses `S = S_target` — the trunk's **last layer**
  output. (This is what `mtp_use_hidden_state_from_layer: null` resolves to
  in every engine I read: *no layer specified ⇒ the last one*.) **[I]**
* **Steps 1..K-1** use `S = multi_hidden` produced by the previous MTP step.

vLLM captures the trunk's `multi_hidden` into a dedicated buffer
(`_mtp_hidden_buffer`) **only** when `speculative_config.method == "mtp"` —
"zero extra compute, just kept". **[V]**

### 4.2 The loop

```
target forward  ──►  sample_hidden_target ──► lm_head ──► t_1        (target's own token)
                 └─►  S_target  (multi_hidden)  ──┐
                                                    ▼
  for k = 0 .. K-1:                       (same MTP layer, every time)
      x_k     = embed_tokens(t_k)          # t_0 = t_1 from the target
      (x̃_k, S̃_k) = pre-FC norms
      Z_k     = fc_embedding(x̃_k)
      F_k,j   = fc_hidden(S̃_k[:, j, :])
      S'_k    = F_k + Z_k (broadcast)
      (sample_hidden_k, multi_hidden_k) = MTP_layer(S'_k)
      t_{k+1} ~ sample( lm_head(sample_hidden_k) )
      S_{k+1} = multi_hidden_k
```

Key points:

* **The MTP layer index is `spec_step_idx % num_mtp_layers` = 0 always.**
  There is exactly **one** MTP layer and it is **re-used recursively**.
  vLLM explicitly warns: *"Enabling num_speculative_tokens > 1 will run
  multiple times of forward on same MTP layer, which may result in lower
  acceptance rate"*. **[V]**
* **The draft LM head is the trunk's `lm_head`** (the draft model either
  reuses the target module object or a quantized copy of it). **[V]**
* **The draft embedding is the trunk's `embed_tokens`.** **[V]**
* The drafter **reads one position ahead of the target**. **[V]**

### 4.3 How many draft tokens

* vLLM's official recipe for this exact model:
  `--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'`
  → **3 draft tokens**. **[V]**
* SGLang's cookbook: `--speculative-algorithm NEXTN` with
  "**3 steps / top-k 1 / 4 draft tokens**" (3 MTP-proposed + 1 bonus). **[V]**
* Measured accept length **3.30 – 3.49 tokens/step** (RTX PRO 6000 / RTX 5090). **[V]**

---

## 5. Verification and rollback

### 5.1 The acceptance rule

The target model runs a forward over the drafted tokens; the resulting target
distribution is compared against the draft distribution position by position.
vLLM implements this in `rejection_sampler.py` → `rejection_sample` (Triton
kernel in `rejection_sampler_utils.py`).

```
for i = 1 .. K:
    u_i ~ U(0, 1)
    accept t_i  iff  log p_target(t_i) > log u_i + log q_draft(t_i)
                 ( ⇔ u_i < p_target(t_i) / q_draft(t_i) )
    stop at the first rejection
```

* The kernel literally tests `target_logprob > tl.log(u) + draft_logprob`
  ("Probability ratio test: p(x) > u * q(x)"). **[V]**
* At the **first rejected** position, a token is drawn from the residual
  distribution `norm(max(0, p_target - q_draft))`; under greedy decoding it is
  `argmax p_target`. This is the "bonus" token. **[I]** (standard
  speculative-decoding semantics; vLLM's kernel computes the residual mass
  explicitly — `_compute_local_residual_mass_kernel` — but I did not read the
  final residual-sampling path line by line.)
* All draft tokens after the first rejection are **discarded**. **[I]**
* vLLM also has a `block_verification` / "FLy window" variant that can defer
  rejection; it is an optimisation layer on top of the same rule. **[V]**

### 5.2 Rollback

* The MTP layer is a **real attention layer**, so it owns a **KV cache that is
  separate from the trunk's**. In vLLM V1 the drafter is instantiated as a
  separate model (`get_model(...)` with the draft config) and the KV
  coordinator allocates **separate attention groups for "target and draft"**. **[V]**
* Therefore, on rejection, the KV entries written for the rejected positions
  must be discarded (drafter group *and* trunk group), and the next
  verification round re-drafts from the accepted prefix. **[I]** (this is the
  standard vLLM V1 behaviour of rolling `num_computed_tokens` back and freeing
  the corresponding blocks; I did not read the exact rollback call site.)
* vLLM notes the drafter must run **before** the target overwrites the draft
  tokens being verified. **[V]**

---

## 6. `hybrid: true` and `mtp_use_hidden_state_from_layer: null`

* **`mtp_use_hidden_state_from_layer: null`** — I found **no** reference to
  this key in the transformers config/model code, in vLLM's
  `vllm/models/qwen4_exp/**`, or in SGLang's `qwen4_exp*.py`. Every engine
  I read feeds the MTP the **last layer's pre-final-mixer multi-stream**.
  Read it as "unspecified ⇒ last layer". **[V]** (absence of references in
  the files I read) / **[I]** (semantics).

* **`hybrid: true`** — also **not referenced** by any of those files. The MTP
  block is configured via `mtp.layer_types = ["full_attention"]`
  (transformers maps `"full_attention" → "indexed_attention"`, i.e. QSA), and
  `mtp.num_hidden_layers = 1`. Most plausible reading: the MTP block reuses
  the *hybrid* (GDN + QSA) trunk architecture family, but for this checkpoint
  the single MTP layer is full-attention only. **[I]**

* **`mtp_use_dedicated_embeddings: false`** — consistent with the observed
  absence of `mtp.embed_tokens.*`; the key itself is not read by the engines
  I checked. **[I]**

* **`mtp.rope_theta: 10000000`** — a per-MTP-block RoPE theta. The trunk's
  own `rope_parameters` is absent from `config.json`, so I could **not**
  confirm the trunk's effective theta nor whether the MTP's differs. **[V]**
  (that the key is there and the trunk key is absent) / open question §9.4.

---

## 7. Engine support matrix

| engine | MTP forward | speculative loop | notes |
|---|---|---|---|
| **transformers** | ❌ **none** | ❌ | `modeling_qwen4_moe.py` sets `_keys_to_ignore_on_load_unexpected = [r"^mtp\."]` — the `mtp.*` weights are **silently dropped**. `configuration_qwen4_moe.py` only reads `mtp_num_hidden_layers` and `mtp.layer_types`. **[V]** |
| **vLLM** | ✅ `vllm/models/qwen4_exp/nvidia/mtp.py` (+ `common/hyperconnection.py`, `nvidia/hyperconnection.py`, `nvidia/model.py`) | ✅ `vllm/v1/worker/gpu/spec_decode/mtp/` | method `"mtp"`; `num_speculative_tokens=3` in the official recipe. **[V]** |
| **SGLang** | ✅ `python/sglang/srt/models/qwen4_exp_mtp.py` | ✅ `--speculative-algorithm NEXTN` | `_fuse_residual_linear_shared` is the clearest statement of the fusion algebra. **[V]** |
| **llama.cpp** | ✅ `src/models/qwen4exp.cpp` → `llama_model_qwen4exp::graph_mtp` (plus `LLAMA_CONTEXT_TYPE_MTP` → `LLM_GRAPH_TYPE_DECODER_MTP`) | ⚠️ **no end-to-end MTP speculative loop found** | the *graph* exists and `nextn.eh_proj/enorm/hnorm/hc_head_*` GGUF tensors exist, but neither `tools/server/server.cpp` nor `examples/speculative/speculative.cpp` references MTP; the GGUF converter has `--mtp/--no-nextn` flags. **[V]** |

So: **the only working references are vLLM, SGLang and llama.cpp's graph**;
transformers has no MTP support at all.

---

## 8. Verified vs inferred — sources actually read

### 8.1 vLLM (`vllm-project/vllm`, branch `main`)

| # | URL | what it established |
|---|---|---|
| V1 | `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/qwen4_exp/nvidia/mtp.py` | the whole MTP forward: `fused_pre_fc_norms_split` → `fc_embedding` → `fc_hidden` (per branch) → `flatten` → decoder layer with `prev_block_output`; "scheme A" two-output contract; `current_step_idx = spec_step_idx % num_mtp_layers`; `pre_fc_norm_hidden = GemmaRMSNorm(hidden_size * hc_count)` |
| V2 | `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/qwen4_exp/common/hyperconnection.py` | `GatedResidual.mix/combine` algebra, `GroupedGemmaRMSNorm` (`1 + w`, group_size), `hc_per_branch_norm` |
| V3 | `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/qwen4_exp/nvidia/hyperconnection.py` | `combine_and_mix` ("a missing injection applies the block output to every stream with unit weight") — this is where the `fc_embedding` residual enters |
| V4 | `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/qwen4_exp/nvidia/model.py` | trunk forward; `_mtp_hidden_buffer` capture of the pre-final-mixer multi-stream; `final_mixer.combine_and_mix` → `(multi_hidden, sample_hidden_states)` |
| V5 | `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/worker/gpu/spec_decode/mtp/speculator.py` | `MTPSpeculator` = thin subclass of `TargetDependentARSpeculator`; `index_share_for_mtp_iteration` |
| V6 | `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/worker/gpu/spec_decode/mtp/config.py` | "Enabling num_speculative_tokens > 1 will run multiple times of forward on same MTP layer, which may result in lower acceptance rate" |
| V7 | `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py` | the propose / prefill / multi-step decode loop; `sample_draft`; `update_draft_inputs` |
| V8 | `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py` | `_verify` → `rejection_sample` |
| V9 | `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` | the acceptance test `target_logprob > log(u) + draft_logprob`, residual-mass computation, accepted-length bookkeeping |
| V10 | `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/worker/gpu/spec_decode/eagle/utils.py` | drafter is a separate model instance; shares the target's `embed_tokens` and `lm_head` |
| V11 | `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/worker/gpu/spec_decode/speculator.py` | drafter attention metadata / KV-cache config plumbing |
| V12 | `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/core/kv_cache_coordinator.py` | separate "target and draft" full-attention KV groups |
| V13 | `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/layers/layernorm.py` | `GemmaRMSNorm` = `x * (1 + w)`, fp32 accumulation |
| V14 | `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/kernels/triton/fused_pre_fc_norms.py` | `fused_pre_fc_norms_split`: one RMS over the **whole** 8192-wide hidden |
| V15 | `https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/worker/gpu/model_runner.py` | "The EAGLE/MTP drafter reads one position ahead of the target" |
| V16 | `https://raw.githubusercontent.com/vllm-project/vllm/main/docs/features/speculative_decoding/mtp.md` | vLLM's generic MTP docs |
| V17 | `https://raw.githubusercontent.com/vllm-project/vllm/main/recipes/models/Qwen/Qwen4-35B-A3B.yaml` | the official recipe: `num_speculative_tokens=3`; "2B MTP" in the model description |
| V18 | `https://api.github.com/repos/vllm-project/vllm/git/trees/main?recursive=1` | file discovery (`vllm/models/qwen4_exp/**`, `vllm/v1/worker/gpu/spec_decode/**`) |

### 8.2 SGLang (`sgl-project/sglang`, branch `main`)

| # | URL | what it established |
|---|---|---|
| V19 | `https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/models/qwen4_exp_mtp.py` | `_fuse_residual_linear_shared`: `fc_embedding(norm(e))` **added** (broadcast) to `fc_hidden(norm(h))` per branch; `pre_fc_norm_hidden = GemmaRMSNorm(hc_count * hidden_size)` (global RMS) |
| V20 | `https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/models/qwen4_exp.py` | trunk model; HC hidden states relayed to the MTP drafter |
| V21 | `https://raw.githubusercontent.com/sgl-project/sglang/main/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` | `--speculative-algorithm NEXTN` "3 steps / top-k 1 / 4 draft tokens"; accept length 3.30–3.49 tok/step |

### 8.3 llama.cpp (`ggml-org/llama.cpp`, branch `master`)

| # | URL | what it established |
|---|---|---|
| V22 | `https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/qwen4exp.cpp` | `graph_mtp`: merged `nextn.eh_proj` `[4096, 2048]`, `nextn.enorm`, `nextn.hnorm [2048, 4]`, `nextn.hc_head_{norm,down,up}`; the MTP block's own attn/mlp HC modules; "the MTP head reads the hc-wide residual, before the final mixer" |
| V23 | `https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-arch.cpp` | GGUF tensor names `blk.N.nextn.*` |
| V24 | `https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-context.cpp` | `LLAMA_CONTEXT_TYPE_MTP` → `LLM_GRAPH_TYPE_DECODER_MTP`; "MTP uses the embd input for the hidden state" |

### 8.4 transformers (HF, `main`) — read locally

| # | URL | what it established |
|---|---|---|
| V25 | `https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py` | **no MTP support**: `_keys_to_ignore_on_load_unexpected = [r"^mtp\."]`; the eager HC algebra `Qwen4MoeTextGatedResidual` / `Qwen4MoeTextDecoderLayer`; the indexer projection shape `(index_n_heads + index_kv_heads) * index_head_dim` |
| V26 | `https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py` | `num_mtp_layers` ← `mtp_num_hidden_layers`; `mtp_layer_types` ← `mtp.layer_types`; `"full_attention" → "indexed_attention"`; `hc_count > 1` enforced |
| V27 | local `refdata/upstream/modeling_qwen4_moe.py` (identical to V25 — same file, same line numbers) | `Qwen4MoeTextRMSNorm(hc_hidden_size, group_size=hidden_size)`; `hidden_states.repeat(1, 1, hc_count)`; `hyper_connection_mixer` = `use_combine=False` |
| V28 | local `models/qwen4-35b-a3b/config.json` | §1.1 |
| V29 | local `models/qwen4-35b-a3b/model.safetensors.index.json` + safetensors headers of shards 31–33 | §1.2 shapes |

### 8.5 Inferred (not directly read in a source)

* **[I1]** `mtp_use_hidden_state_from_layer: null` ⇒ "the last layer's hidden
  state". Every engine I read does exactly that, but none of them reads the key.
* **[I2]** `hybrid: true` ⇒ "the MTP block belongs to the hybrid-architecture
  family"; only `layer_types` actually selects the attention type.
* **[I3]** The residual (bonus) token at the first rejected position is drawn
  from `norm(max(0, p_target − q_draft))` — standard speculative-decoding
  semantics; vLLM's kernel computes the residual mass but I did not read the
  final sampling path.
* **[I4]** KV rollback on rejection: the drafter's and trunk's KV entries for
  rejected positions are discarded. (The *existence* of a separate drafter KV
  group is verified; the exact rollback call site was not read.)
* **[I5]** The **additive** fusion of §3.4 is stated in vLLM/SGLang comments
  and implemented in both, but the two engines express it differently
  (vLLM: `prev_block_output` with unit-weight combine; SGLang: explicit
  broadcast add). Both are read directly from source, so this is **verified**,
  but I did not find a *training-time* reference implementation to confirm it
  is the original semantics.

---

## 9. Open questions / unverified

1. **⚠️ `pre_fc_norm_hidden` reduction — the one real ambiguity.**
   * vLLM (`fused_pre_fc_norms_split`) and SGLang (`GemmaRMSNorm(8192)`) both
     take **one** RMS over all 8192 elements.
   * llama.cpp reshapes to `[2048, 4]` and takes **one RMS per 2048 stream**.
   These are numerically different. Two of three engines agree, so I would
   implement the **global (8192) RMS**, but this should be settled numerically:
   run the MTP head both ways on the real checkpoint and compare the draft
   logits. (The checkpoint's `[8192]` gamma is consistent with *both* readings,
   since the gamma is element-wise either way — only the *reduction* differs.)

2. **`hybrid: true`** — semantics unknown; not referenced anywhere I read.
   Does it change attention-type selection, the RoPE, or anything else?

3. **`mtp_use_hidden_state_from_layer: null`** — confirmed *behaviourally*
   (last layer) but the key itself is never parsed. If it can be non-null, it
   would presumably select an intermediate trunk layer, which would change the
   MTP input.

4. **`mtp.rope_theta: 10000000`** — the trunk's own RoPE theta is **not** in
   `config.json` (transformers v5 uses `rope_parameters`, default `None`), so
   I could not determine the trunk's effective theta, nor whether the MTP
   layer's RoPE must differ from it. `partial_rotary_factor = 0.25` applies.

5. **`mtp_use_dedicated_embeddings: false`** — behaviourally confirmed (no
   `mtp.embed_tokens`), but the key is not parsed by any engine I read.

6. **Draft depth** — `num_speculative_tokens = 3` is the vLLM recipe default
   and SGLang's "3 steps"; vLLM warns that deeper reuse of the single MTP
   layer lowers the acceptance rate. The optimum for this checkpoint is
   unmeasured (the SGLang 3.30–3.49 accept length was measured with 3 steps).

7. **Rollback call site** — the exact vLLM code that frees the drafter's KV
   blocks for rejected positions was not read.

8. **llama.cpp end-to-end** — the MTP *graph* is implemented, but I found no
   MTP-driven speculative loop in `tools/server` or `examples/speculative`.
   llama.cpp's MTP path may be usable only via a dedicated context type.

9. **Training-time reference** — no HF/official PyTorch implementation of the
   MTP head was found (transformers drops `mtp.*`). The spec above is
   reconstructed from three independent inference engines, two of which
   (vLLM, SGLang) agree on every equation. It has **not** been validated
   numerically against the checkpoint.

10. **The `mtp.*` tensors are 858.6 M params** (805.3 M of it in the routed
    experts) = **1.60 GiB** in BF16 — the vLLM recipe rounds this to "2B MTP".
    Worth reconciling if the exact figure matters for memory budgeting.
    (Counted from the verified shapes in §1.2.)

---

## 10. Sources (complete list actually fetched)

```
https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/qwen4_exp/nvidia/mtp.py
https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/qwen4_exp/common/hyperconnection.py
https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/qwen4_exp/nvidia/hyperconnection.py
https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/qwen4_exp/nvidia/model.py
https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/worker/gpu/spec_decode/mtp/speculator.py
https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/worker/gpu/spec_decode/mtp/config.py
https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py
https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py
https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py
https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/worker/gpu/spec_decode/eagle/utils.py
https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/worker/gpu/spec_decode/speculator.py
https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/core/kv_cache_coordinator.py
https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/worker/gpu/model_runner.py
https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/layers/layernorm.py
https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/kernels/triton/fused_pre_fc_norms.py
https://raw.githubusercontent.com/vllm-project/vllm/main/docs/features/speculative_decoding/mtp.md
https://raw.githubusercontent.com/vllm-project/vllm/main/recipes/models/Qwen/Qwen4-35B-A3B.yaml
https://api.github.com/repos/vllm-project/vllm/git/trees/main?recursive=1
https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/models/qwen4_exp_mtp.py
https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/models/qwen4_exp.py
https://raw.githubusercontent.com/sgl-project/sglang/main/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx
https://api.github.com/repos/sgl-project/sglang/git/trees/main?recursive=1
https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/qwen4exp.cpp
https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-arch.cpp
https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-context.cpp
https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py
https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py
https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/model-00031-of-00033.safetensors   (header only, HTTP Range)
https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/model-00032-of-00033.safetensors   (header only, HTTP Range)
https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/model-00033-of-00033.safetensors   (header only, HTTP Range)
```

Local files read: `refdata/upstream/modeling_qwen4_moe.py`, `refdata/upstream/configuration_qwen4_moe.py`,
`models/qwen4-35b-a3b/model.safetensors.index.json`, `models/qwen4-35b-a3b/config.json`.

---

## 11. What the implementation and the measurements showed

Added after `mtp.rs` was finished and verified.  Everything here is measured on
this machine (NVIDIA GB10, sm_121), on the real checkpoint, one stream, warm
(second) pass, GPU uncontended.

### 11.1 Verification

`mtpcheck` runs the head twice — once replaying the goldens' router and indexer
decisions, once choosing for itself — and bounds the second run by
`drift + |own - injected|`, the same exact triangle inequality `forwardcheck`
uses.  **23/23 checks pass on both the tiny oracle model and the real
checkpoint.**  The goldens come from `tools/oracle/mtp_ref.py`, which assembles
the head from upstream's own modules; the dump also carries the head's
`attn_mixed`, `attn_block`, `after_attn`, `mlp_mixed` and `mlp_block`, so a
wrong `o_proj` or a wrong hyper-connection inside the layer cannot hide in the
residual's 2 % drift budget.

### 11.2 The accept length is real, and much lower than §4.3 suggested

§4.3 quotes SGLang's **3.30–3.49 tokens/step**.  Measured here, warm, real
prompt (Paul Graham essays, `refdata/prompts/prompt-16k.txt`):

| context | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|
| 512 | 0.662 | 1.000 | 1.254 | 1.272 |
| 16,384 | 0.675 | 0.939 | 1.000 | 1.000 |

The accept length **saturates at ~1.0**: at 16k the fourth drafted token was
never accepted once in 64 steps, and the k=3 and k=4 histograms are identical.
That is a property of the head, not of this engine: the reference
implementation's own top-1 agreement with the trunk, measured independently in
`tmp/mtp-work/head_agreement.py`, is **36/47 = 76.6 %** on the first 48 tokens
and **29/47 = 61.7 %** on tokens 1008–1055 — the same ~0.65–0.77 band the
engine's k=1 accept length lands in.

### 11.3 MTP does not pay for itself at batch size 1

Warm, context 16,384, 128 decode tokens, 1 stream:

| | ms/token | speedup | accept length | tokens/step |
|---|---|---|---|---|
| baseline (trunk alone) | 79.27 | 1.000× | — | 1.000 |
| k = 1 | 77.39 | **1.024×** | 0.675 | 1.675 |
| k = 2 | 91.12 | 0.870× | 0.939 | 1.939 |
| k = 3 | 105.40 | 0.752× | 1.000 | 2.000 |
| k = 4 | 113.37 | 0.699× | 1.000 | 2.000 |

The per-step breakdown at k=1 explains it: draft 6.1 ms, verify 90.8 ms,
rollback 27.1 ms (32.5 % of steps rolled back), head sync 4.8 ms — 128.8 ms for
1.675 tokens.  Two structural costs dominate:

1. **The rollback replay is a whole extra trunk forward.** The DeltaNet
   recurrence and the conv histories have no inverse, so a rejected draft is
   undone by restoring a snapshot and re-running the accepted tokens. That
   costs one trunk forward whenever the head is not fully accepted — 32.5 % of
   steps at k=1, 100 % at k=4.
2. **The verify forward is not free at T = k+1.** 90.8 ms for 2 tokens against
   79.3 ms for 1, and 98.0 ms for 5. The decode step is *not* purely
   weight-bandwidth-bound (only 8 of 256 experts are read per token, so a step
   reads ~8 GiB, not 67.7 GiB), so extra rows cost real time.

So the head's own arithmetic is cheap (6 ms for one draft) and the accept
length is honest — the loss is the two trunk forwards per step.  Speculative
decoding would need either an accept length near `k` or a batch large enough
that the extra rows are free.

**The second half of that sentence is not yet measurable.**  `speculative_step`
takes one slot: it drafts, verifies and rolls back a single sequence, so
`mtpspeed` can only measure one stream.  The head's state is allocated per slot
(`[slots, …]`), but a batched draft/verify with per-slot acceptance and per-slot
rollback is not implemented.  Until it is, every number in this section is a
batch-size-1 number, and MTP should be treated as off by default for the
many-stream case this engine is built for.

### 11.4 Corrections to this document

* **§4.3 / §0** — "accept length 3.30–3.49 tokens/step" is SGLang's number for
  their configuration; it does not reproduce here.  Measured accept length is
  1.0–1.3 tokens/step at k=3–4.
* **§9.1 (`pre_fc_norm_hidden` reduction)** — **settled in favour of the single
  8192-wide RMS** (vLLM/SGLang), by measured accept length.  `mtp.rs` implements
  it and `TENYAK_MTP_HIDDEN_NORM=stream` selects llama.cpp's per-stream
  reading.  Real checkpoint, context 512, 256 decode tokens, warm:

  | k | global 8192 RMS | per-stream 2048 RMS |
  |---|---|---|
  | 1 | 0.662 | 0.702 |
  | 2 | **1.000** | 0.890 |
  | 3 | **1.254** | 0.816 |
  | 4 | **1.272** | 0.849 |

  The k=1 difference is inside the noise of ~150 steps (SE ≈ 0.04), but the
  k=3 and k=4 gaps are ~4 standard errors and grow with depth, which is what a
  wrong reduction would do — the error compounds along the draft chain.  A
  first 32-token A/B was inconclusive; the 256-token one is not.
* **§9.4 (`mtp.rope_theta`)** — resolved: `config.json`'s
  `text_config.rope_parameters.rope_theta` is **10000000**, the same as
  `mtp.rope_theta`.  The trunk's theta *is* in the config; this document was
  looking for a top-level `rope_theta` key.
* **§9.9** — "no HF/official PyTorch implementation … has not been validated
  numerically" is still true of the *wiring*.  `mtpcheck` validates the engine
  against `mtp_ref.py`, and both share the same wiring, so an error in the
  wiring would pass both.  The independent evidence is the accept length in
  §11.2, which the reference reproduces on its own.
* **§5.2 (rollback)** — the head's KV cache and indexer side-tables are
  rewound from a per-row snapshot ring (`snap_rows`), which is why a rejection
  can restore the head's compression-group bookkeeping exactly.  The trunk's
  rollback is verified bit-exactly by `mtpspeed --selftest`.
