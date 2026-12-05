# `RadixArk/Qwen4-35B-A3B-Dflash2` — what it is, whether the 4.x claim survives, and whether we should use it

Status: **integrated (opt-in, `TENYAK_DFLASH`); see the update at the top of §0.** The rest of this document is the original pre-measurement research and is kept for its reasoning — its cost model and projections are superseded.
Every claim below is tagged **[V]** (read in a primary source, URL given) or
**[I]** (inferred). Numbers computed here are marked **[C]**.

---

## 0. Verdict

> **Update 2026-12-05 (2) — integrated, measured end to end. Supersedes the
> first update and §0.3, §3 and §6.1/6.4.** `TENYAK_DFLASH=models/dflash2`
> turns it on (`crates/tenyak-engine/src/dflash.rs`, `kernels/tenyak_dflash.cu`).
> Through the scheduler, 256 greedy tokens after chat-templated prompts, every
> output identical to plain decoding: **18.93 ms/token mean over 7 prompts,
> against 31.60 plain and 23.52 for MTP k=1 — 1.67× plain, 1.24× MTP**; prose
> 21.4–21.6, Chinese 20.5, code 15.0, math 13.0. Table and method in
> `docs/BENCH.md` "Speculative decoding with the DFlash2 drafter".
>
> **The tap** is the hyper-connection pre-mixed attention input of layer L+1
> (`hc.{L+1}.attn_mixed`) for L in 19/23/27/31/35 — SGLang's "capture the
> input of layer id+1" convention applied after the HC pre-mix. Found
> empirically (of seven candidates only this one gives a sane acceptance) and
> confirmed by SGLang PR #55182. The CUDA drafter matches the Python reference
> (`tmp/dflash/al.py`) token for token on the first anchors and in mean
> acceptance over 64 anchors.
>
> **Corrections to the first update.** Its accept lengths (prose 3.27, code
> 3.51 at block 8) were inflated: greedy raw-text continuations fall into
> repetition loops that any drafter predicts perfectly — the first 256 anchors
> of the "prose" run accepted ~1.1–1.2 tokens. On chat prompts, block 5–8
> give 2.2–2.6 tokens/step on prose and 3.3–5.0 on code/math. Its
> verify costs (from `specprobe`, consecutive token ids) were ~2× too
> optimistic per row: on real text each extra verify row costs ~7.7 ms
> because distinct tokens read distinct experts. Untruncated, DFlash2 lost to
> MTP k=1 on prose.
>
> **What made it win:** (1) verify only the confident prefix — the draft is
> cut where the running product of the chosen tokens' top-16 softmax
> probabilities drops below `TENYAK_DF_TAU` (default 0.3), so a step verifies
> ~3 rows on prose and ~5–8 on code/math; (2) the scheduler path (logits
> sampled per row, no 8 MB logits copy back per step). **Exactness** needed the
> hyper-connection small kernels to cover verifies of up to 8 rows (they used
> to stop at 2, and the unfused 3+-row path flipped near-ties); see BENCH.
> Draft ~3.8 ms; rollback replay ~1.4 ms; τ in 0.15–0.5 is flat.
>
> Not done: sampling-time acceptance is the trunk sampler's own (a draft is
> kept only if the sampled token equals it), which is exact but accepts less
> than rejection sampling against the drafter's distribution would; the
> drafter runs only for a single live sequence, like MTP.

**1. It is not an MTP head. It is a separate 395 M-parameter block-diffusion draft
model.** `DFlash2DraftModel`: 5 dense causal GQA layers + grouped dynamic
convolutions + a rank-256 candidate selector, 0.736 GiB in BF16, 81 tensors. It
has no MoE, no QSA indexer, no hyper-connections, no GDN, no embedding and no LM
head of its own — it borrows the target's `embed_tokens`, `lm_head`, tokenizer
and chat template, and it taps the target's hidden states at layers
**19, 23, 27, 31, 35**. It is architecturally unrelated to `mtp.*` and cannot be
dropped into `MtpHead`.

**2. The 4.x accept length is real, honestly labelled, and not a synthetic-prompt
artifact — but it is a tokens/step figure, not a speedup, and on real prose it is
2.79–3.01, not 4.x.**

The primary source is the model card's own table. It uses **real** benchmarks
(GSM8K, MATH-500, AIME 2026, HumanEval, MBPP, MT-Bench), **not** the
`--dataset-name random-ids` synthetic prompts that produced SGLang's 3.30–3.49
MTP figure. That is a genuine improvement in the quality of the evidence.
But:

* The metric is `AL = output tokens / verification steps`. With block size 8 the
  **maximum is 8**. It is not a wall-clock speedup, and **no baseline and no
  tok/s figure appears anywhere in the card.**
* The 4.354 pooled figure is five math/code datasets plus one chat dataset.
  **MT-Bench — the only real-prose row — is 2.785 (T=1.0) / 3.008 (greedy).**
  That is the number that applies to us.
* It was measured at **concurrency 64**, on **GB300**, against an **NVFP4**
  target — not BF16, not batch 1, not our box.

**3. On our box it is a modest win at best, and only after we delete the rollback
replay.** With Δ = 17.8 % of a forward per extra verify row (the task's number),
a DFlash2 step at block 8 costs **~139 ms with rollback, ~111 ms without**, so
the break-even accept length is **3.24 / 2.59**. MT-Bench greedy AL 3.008 clears
the second bar and misses the first. Arithmetic in §3:

| | block | AL | ms/token | speedup |
|---|---|---|---|---|
| our MTP today, best row | k=1 | 1.813 | **38.33** | **1.121×** |
| DFlash2, rollback in place (R=31) | 8 | 3.008 | 47.03 | 0.914× |
| DFlash2, rollback in place (R=31) | 4 | 2.476 | 40.78 | 1.054× |
| DFlash2, rollback deleted | 8 | 3.008 | 37.06 | 1.160× |
| DFlash2, rollback deleted | 4 | 2.476 | **32.56** | **1.320×** |

So: **DFlash2 is a genuinely better drafter than our MTP head, and if we also
delete the rollback replay it beats our current best by ~15 %.** It is not a
2–4× story. The 4.x figure, if it were real on our text, would be 1.68× — but it
is not real on our text.

**4. Integration is a new subsystem, not a head swap, and the reference
implementation of the piece we would most need is not public.** The Qwen4 DFlash
tap capture **does not exist in mainline SGLang** (§4.3): `qwen4_exp.py` passes
`captured_last_layer_outputs=` into its decoder layers, but nothing ever sets
`_is_layer_to_capture` on a Qwen4 layer and the Qwen4 decoder layers take
`**kwargs` and never read the argument. The fork the card names
(`radixark/sglang-day0-qwen4` @ `e5465283`) returns **404** from the GitHub API.
`mtpcheck`'s oracle would not apply at all.

**Recommendation: do not integrate now.** It is the most promising drafter we
have seen for this checkpoint, but (a) it needs the rollback-replay deletion to
pay at all, (b) it needs a BF16-target AL measurement that nobody has published,
and (c) it needs us to reconstruct the Qwen4 tap capture from a private fork.
Sequence it *after* the rollback fix, and measure AL on our own prose first —
which is cheap, because the draft is a standalone 0.736 GiB model.

---

## 1. What DFlash2 actually is

### 1.1 The checkpoint **[V]**

`https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2` — 4 files, one weight file.

| file | bytes |
|---|---|
| `model.safetensors` | 790,326,352 (**0.736 GiB**) |
| `config.json` | 2,072 |
| `README.md` | 3,901 |
| `.gitattributes` | 1,519 |

**395,158,784 parameters across 81 BF16 tensors** — counted from the safetensors
header (HTTP range read of the first 2 MB), and matching the card's
"395,158,784 across 81 BF16 tensors" exactly. **[V]**

`config.json` essentials: **[V]**

```
architectures            ["DFlash2DraftModel"]
model_type               "qwen3"
hidden_size              2048
num_hidden_layers        5
intermediate_size        6144          (dense SwiGLU, no MoE)
num_attention_heads      16
num_key_value_heads      2
head_dim                 128
layer_types              5 x "sliding_attention"
sliding_window           2048
rope_theta               10000000
tie_word_embeddings      false
has_embed_tokens         false         <-- no embedding of its own
vocab_size               248320        <-- the target's vocab
block_size               8
dflash_config:
  block_size             8             (1 anchor + 7 proposals)
  target_layer_ids       [19, 23, 27, 31, 35]
  mask_token_id          248077  ("<|MASK|>")
  attention_mode         "gqa"
  conv_kernel_size       2
  conv_group_size        16
  selector_rank          256
  selector_top_k         16
  output_multiplier      1.0
  final_logit_softcapping null
torch_dtype              bfloat16
```

### 1.2 The 81 tensors, grouped **[V]**

Shapes read from the safetensors header.

| group | tensors | params | share |
|---|---|---|---|
| 5 × decoder layer attn+MLP+norms | `q_proj [2048,2048]`, `k_proj [256,2048]`, `v_proj [256,2048]`, `o_proj [2048,2048]`, `q_norm [128]`, `k_norm [128]`, `gate_proj/up_proj/down_proj [6144,2048]`, `input_layernorm [2048]`, `post_attention_layernorm [2048]` | 235,951,360 | 59.7 % |
| 5 × 2 grouped dynamic convs | `attention_conv`/`mlp_conv` `.base_kernel [2,2,2048]` + `.kernel_projection [512,2048]` | 10,567,680 | 2.7 % |
| **candidate selector codebooks** | `candidate_selector.predecessor_codebook [248320,256]`, `.successor_codebook [248320,256]` | **127,139,840** | **32.2 %** |
| selector hidden projection | `candidate_selector.hidden_projection [256,2048]` | 524,288 | 0.1 % |
| target-feature fusion | `fc.weight [2048, 10240]` (= 5 taps × 2048) | 20,971,520 | 5.3 % |
| top-level norms | `hidden_norm [2048]`, `norm [2048]` | 4,096 | — |
| **total** | **81** | **395,158,784** | 100 % |

Note where the parameters are: **a third of the model is two rank-256 codebooks
over the full 248,320-token vocabulary.** They are not run as GEMMs — they are
gathered 16 rows at a time per position — so they cost almost nothing in
bandwidth but they dominate the file size.

### 1.3 The algorithm **[V]**

From the card, the SpecForge concept doc, the Inco AI blog, and
`python/sglang/srt/models/dflash.py`:

1. **Block diffusion, not autoregressive drafting.** The draft input is one
   anchor token plus 7 `<|MASK|>` positions. **All 7 proposals are produced in a
   single draft forward pass.** This is the single most important difference from
   our MTP head, which needs *k* sequential draft steps for *k* proposals.
2. **EAGLE-3-style target feature taps.** `fc.weight [2048, 10240]` projects the
   concatenation of the target's hidden states at layers 19, 23, 27, 31, 35 into
   one 2048-wide context vector per position. (The DFlash paper: "target hidden
   features are extracted from 5 layers uniformly selected between the second
   layer and the third-to-last layer".)
3. **Grouped dynamic depthwise convolutions** (kernel 2, group 16) before *and*
   after each attention and MLP sublayer: `y_t = k_{t,0} ⊙ x_t + k_{t,1} ⊙ x_{t-1}`,
   with the coefficients a learned base kernel plus a small correction from the
   current hidden state. This is DFlash2's fix for "suffix decay" — later block
   positions predict farther from the anchor. The first position reads the last
   verified token's representation.
4. **Candidate selector.** The target's `lm_head` produces a full-vocab
   distribution at every proposal position; the **top 16** are kept; every
   adjacent pair `(a, b)` is scored in one shot as
   `S_t(a,b) = U_t(b) + ⟨A(a) ⊙ H(h_t), B(b)⟩`
   (`A` = predecessor codebook, `B` = successor codebook, `H` = hidden
   projection, `U` = the drafter's own unary logit); then a short greedy walk
   from the last verified token picks one coherent path. The blog's evidence for
   this: on Qwen3-4B/GSM8K, DFlash's top-1 recall at position 0 is 85.4 % but its
   **top-16 recall is 99.5 %**, so an oracle selector would lift AL from 4.27 to
   6.79. The selector recovers 0.34 of that at T=0 for +2.0 M params and +0.6 %
   latency on the 4B model.
5. **No embedding, no LM head.** `has_embed_tokens: false`. In SGLang,
   `DFlash2DraftModel.compute_candidates` asserts `self.lm_head is not None` and
   the worker points it at the **target's** `lm_head`; `DFlashDraftModel.forward`
   raises unless `input_embeds` is supplied ("use the target embedding"). The
   card says the same: "Serving also requires the target model, which provides
   the embedding, output head, tokenizer, and chat template."

**So it is EAGLE-3-style feature tapping + a diffusion/parallel proposal head +
a pairwise path selector.** Not Medusa (no per-position independent heads on the
trunk's final state), not a fine-tune of `mtp.*`, and not a replacement MTP head.

### 1.4 Memory: it fits, trivially **[C]**

```
base weights we already hold        67.7 GiB
DFlash2 weights                      0.736 GiB
draft KV cache  5120 B/token x 2048-token sliding window x N slots
                = 10 MiB per slot
                                          ----
                                    ~68.4 GiB + 10 MiB/slot
```

against a 121.6 GiB pool. The card's own number — 5,120 bytes per token at BF16
— checks out: `5 layers × 2 KV heads × 128 dim × 2 (k,v) × 2 bytes = 5120`. The
draft also needs the target's `embed_tokens` and `lm_head`, which we already have
resident. **Memory is a non-issue.** The one real memory cost is that the draft
must be run in BF16 KV (`--speculative-draft-kv-cache-dtype bf16`); the card
warns that "with the target's default FP4 KV cache, the draft fails during CUDA
graph capture". We run BF16 KV anyway.

---

## 2. Is the 4.x accept-length claim real?

### 2.1 The primary source, verbatim **[V]**

`https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/raw/main/README.md`:

> `AL` is the number of output tokens divided by the number of verification
> steps, summed over all calls of a dataset. The pooled row applies the same
> ratio to all 2,430 calls.

| Dataset | Calls | AL, T=1.0 | AL, greedy |
| --- | ---: | ---: | ---: |
| GSM8K | 1,319 | 5.535 | 5.800 |
| MATH-500 | 500 | 5.017 | 5.385 |
| AIME 2026 | 30 | 3.982 | 4.329 |
| HumanEval | 164 | 4.519 | 4.933 |
| MBPP | 257 | 4.521 | 4.817 |
| **MT-Bench** | **160 turns (80 conversations)** | **2.785** | **3.008** |
| **All 6 pooled** | **2,430** | **4.354** | **4.664** |

Conditions, quoted:

> Measured with thinking on and the default chat template. The T=1.0 column used
> `temperature=1.0`, `top_p=0.95`, and `top_k=20`. The evaluation used TP1 on
> GB300, the NVFP4 target `RadixArk/Qwen4-35B-A3B-NVFP4` at revision `7d83fac3`,
> block verification (`--speculative-use-block-verification`), a BF16 draft with
> BF16 KV cache, a 40,960-token serving context, and concurrency 64. DFLASH
> verified 8 tokens per step. No request failed.

> On 80 SPEED-Bench coding prompts (`temperature=1.0`, `top_p=0.95`, 4,096-token
> output cap, concurrency 64, same target and block verification), the AL was
> 3.91 on average over 5 runs, ranging from 3.88 to 3.94.

> The evaluations below used a 40,960-token serving context. They do not
> establish acceptance quality at the full configured context length.

> Acceptance length measures decoding behavior, rather than answer quality or
> throughput.

That last sentence is the card disclaiming the speedup reading itself.

### 2.2 What survives and what does not

**Survives:**

* **The prompts are real.** GSM8K / MATH-500 / AIME / HumanEval / MBPP /
  MT-Bench / SPEED-Bench-coding, rendered with the chat template and sent to
  `/generate` by SpecForge's `benchmark` harness (commit `9d585d67`). This is
  *not* the `--dataset-name random-ids` artifact that produced SGLang's
  3.30–3.49 MTP number, and the card does not carry SGLang's "synthetic prompts
  often produced repetitive output" caveat because it does not need to. **This is
  a materially better claim than the one in `docs/RESEARCH-MTP-CLAIMS.md` §3.1.**
* **The metric is defined.** `AL = output tokens / verification steps`, stated
  explicitly, and the block size (8) bounds it at 8.
* **The per-dataset spread is published**, which is what lets us reject the 4.x
  reading for prose.
* The card is unusually careful: it names the target revision, the harness
  commit, the concurrency, the context, and warns that other harnesses "use
  other prompt wordings and sampling settings, which give different AL for the
  same checkpoint".

**Does not survive:**

1. **It is tokens/step, not speedup.** No tok/s, no baseline, no wall-clock
   number appears anywhere in the card. This is the same conflation
   `docs/RESEARCH-MTP-CLAIMS.md` §2 documents for C1/C4/C11/C16. The Inco AI
   blog's own 2.7–3.4× claim is for **Qwen3.8-27B (dense)** and Muse Glimmer
   (dense) — the blog never mentions Qwen4-35B-A3B at all.
2. **The 4.x is a math/code-pooled figure.** Five of six datasets are
   structured reasoning or code, where a drafter's job is far easier. The one
   chat/prose row is **2.785 / 3.008**. For our workload (real prose, 16k
   context) MT-Bench is the only applicable row, and 2.785–3.008 is not 4.x.
3. **Concurrency 64, GB300, NVFP4 target.** AL is mostly a property of head and
   text rather than of batch, so this is a smaller problem than it looks — but it
   is not a batch-1 BF16 number and we have no reason to assume it transfers
   unchanged. In particular **nobody has published an AL for this draft against
   the BF16 target**, and the draft taps five intermediate layers whose
   distributions differ between BF16 and NVFP4.
4. **`--speculative-use-block-verification` is on.** That is a different
   acceptance rule from the sequential prefix rejection our engine implements. I
   did not establish its exact semantics (§6.3); it is a caveat on the AL
   comparison, not a refutation.
5. **40,960-token context, thinking on.** Our measurement is 16,384 tokens,
   thinking off, greedy. `docs/RESEARCH-MTP-CLAIMS.md` §3.7 found our α₁ flat in
   context (0.662 at 512 vs 0.675 at 16,384), so this is probably minor.

### 2.3 The comparison that actually matters

AL is only comparable at matched depth, matched rule, matched text. Our MTP
numbers are at k=1/2/3, so `AL = 1 + accept length`:

| source | drafter | text | rule | AL |
|---|---|---|---|---|
| ours, measured | `mtp.*` 1 layer | Paul Graham prose, 16k | greedy match | 1.813 / 2.146 / 2.455 (k=1/2/3) |
| vLLM day-0 blog | `mtp.*` 1 layer | SPEED-Bench qualitative | rejection, T=1.0 | 2.25 (DL=3) |
| **this card** | **DFlash2, block 8** | **MT-Bench** | **greedy** | **3.008** |
| **this card** | **DFlash2, block 8** | **MT-Bench** | **T=1.0** | **2.785** |
| this card | DFlash2, block 8 | SPEED-Bench coding | T=1.0 | 3.91 |
| this card | DFlash2, block 8 | 6 datasets pooled | greedy | 4.664 |

**DFlash2 at 3.008 is ~22 % above our k=3 AL of 2.455, and it gets there with
ONE draft forward instead of three.** That is a real and meaningful improvement
in drafter quality — the first one we have found. It is not 4.x, and it is not a
speedup.

A useful sanity check on the 3.008: fitting `AL(8) = 1 + Σ_{i=1..7} Π_{j≤i} α_j`
with a *flat* per-position rate gives **α ≈ 0.685** — within 0.001 of our own
MTP head's measured α₁ = 0.684. Two unrelated drafters landing on the same
per-position agreement rate on chat text is a plausible coincidence, but it is
also what you would expect if ~0.68 is simply the entropy ceiling of this
checkpoint's prose distribution at batch 1. **[C]**

---

## 3. Would it help us? The arithmetic

### 3.1 The cost model

```
step(B) = verify(B) + draft(B) + R·P(reject) + S
verify(B) = F + (B−1)·Δ
```

* **F = 42.98 ms** — our baseline forward, 16,384 ctx, batch 1, warm (task table).
* **Δ = 17.8 % of F = 7.65 ms per extra verify row** — the task's number, from
  `docs/RESEARCH-MTP-CLAIMS.md` §5.3: 8 fresh experts × 251.6 MB × 40 layers =
  2.0 GB of MoE weight traffic per row. Irreducible.
  *Sensitivity:* `docs/MTP.md` §11.3 measured 79.3 ms for 1 row vs 98.0 ms for 5
  rows, i.e. **4.7 ms/row = 10.9 % of F**. Both are used below; the truth is
  probably between them and the 5→8 row extrapolation is unmeasured either way.
* **draft(B) ≈ 8.0 ms, essentially flat in B.** This is DFlash2's structural
  advantage. Weight traffic per draft step: **[C]**

  | | bytes | ms @ 273 GB/s |
  |---|---|---|
  | 5-layer attn + MLP | 471.9 MB | 1.73 |
  | 10 grouped convs | 21.1 MB | 0.08 |
  | `fc` (5 taps × 2048 → 2048) | 41.9 MB | 0.15 |
  | selector `hidden_projection` | 1.0 MB | 0.00 |
  | **target `lm_head` [248320, 2048]** | **1017.1 MB** | **3.73** |
  | **total** | **1553.1 MB** | **5.69** |
  | codebooks, if read whole (they are gathered, ~0.1 MB) | 254.3 MB | 0.93 |

  The `lm_head` read is B-independent and dominates — SGLang's own comment in
  `dflash.py` is *"The selector's largest single cost: it reads the whole logits
  tensor."* Adding launch overhead for ~50 small kernels and the `[8, 248320]`
  fp32 logits write + top-k read (16 MB), **8.0 ms ± 1.5** is defensible.
  Cross-check: our own MTP draft at k=1 is measured at **6.1 ms**, of which the
  shared `lm_head`'s 1.0 GB read is 4.6 ms. DFlash2 reads the same `lm_head`
  plus 0.53 GB of its own backbone. Same order, as expected.
* **R** — the rollback replay. DeltaNet recurrence and conv histories have no
  inverse, so a rejected draft is undone by restoring a snapshot and re-running
  the accepted tokens. `docs/RESEARCH-MTP-CLAIMS.md` §5.1 fits R = 46.0 ms;
  fitting the task's own table gives R ≈ 31 ms. Both used.
  `P(reject) = 1 − α^(B−1)` with α = 0.685 — at B=8 that is 0.93, so rollback is
  effectively every step.
* **S = 6.0 ms** — head-state sync / draft-KV commit. Our `mtp_sync` is 8.1 ms;
  DFlash2's commit is a 5-layer sliding-window KV write plus conv state, so
  comparable. Call it 5–8 ms.

### 3.2 Block-size sweep **[C]**

AL(B) from the flat-α = 0.685 fit (which reproduces the card's MT-Bench greedy
AL(8) = 3.008 as 3.021). `AL_breakeven` is the AL needed to tie the 42.98 ms
baseline.

**Δ = 17.8 %, rollback R = 31 ms** (the pessimistic-but-realistic case):

| B | verify | step | AL | ms/token | speedup | AL_breakeven |
|---|---|---|---|---|---|---|
| 2 | 50.6 | 74.4 | 1.685 | 44.15 | 0.973× | 1.73 |
| 3 | 58.3 | 88.7 | 2.154 | 41.19 | 1.043× | 2.07 |
| **4** | 65.9 | 101.0 | 2.476 | **40.78** | **1.054×** | 2.35 |
| 5 | 73.6 | 111.8 | 2.696 | 41.46 | 1.037× | 2.60 |
| 6 | 81.2 | 121.6 | 2.847 | 42.70 | 1.007× | 2.83 |
| 7 | 88.9 | 130.7 | 2.950 | 44.30 | 0.970× | 3.04 |
| 8 | 96.5 | 139.3 | 3.021 | 46.13 | 0.932× | 3.24 |

**Δ = 17.8 %, rollback deleted (R → 1 ms, per-row GDN/conv-window checkpoints):**

| B | step | AL | ms/token | speedup |
|---|---|---|---|---|
| 2 | 64.9 | 1.685 | 38.54 | 1.115× |
| 3 | 72.8 | 2.154 | 33.80 | 1.272× |
| **4** | 80.6 | 2.476 | **32.56** | **1.320×** |
| 5 | 88.4 | 2.696 | 32.78 | 1.311× |
| 6 | 96.1 | 2.847 | 33.75 | 1.273× |
| 8 | 111.5 | 3.021 | 36.90 | 1.165× |

**Δ = 10.9 %, rollback deleted** (the `docs/MTP.md` 1→5-row measurement):

| B | step | AL | ms/token | speedup |
|---|---|---|---|---|
| 4 | 71.7 | 2.476 | 28.97 | **1.484×** |
| **5** | 76.5 | 2.696 | **28.38** | **1.515×** |
| 8 | 90.7 | 3.021 | 30.03 | 1.431× |

Two things fall out of this:

* **Block 8 is the wrong block size for us.** The card evaluated at block 8 on a
  GB300 with an NVFP4 target; on a box where a marginal verify row costs 17.8 %
  of a forward, **block 4–5 is strictly better**. `--speculative-dflash-block-size`
  is a runtime flag. Anyone porting this should not copy the card's 8.
* **The rollback replay is the difference between a loss and a win.** With it,
  every block size is between 0.93× and 1.05×. Without it, block 4–5 is 1.31–1.52×.

### 3.3 The break-even accept lengths, stated plainly **[C]**

At block 8, Δ = 17.8 %:

| | step | AL to tie baseline (42.98) | AL to tie our best (38.33) |
|---|---|---|---|
| rollback R = 31 ms | 139.3 ms | **3.24** | 3.64 |
| rollback R = 46 ms | 153.3 ms | **3.57** | 4.00 |
| rollback deleted | 111.5 ms | **2.59** | 2.91 |

**MT-Bench greedy AL 3.008 clears the "rollback deleted" bar (2.59) and misses the
"rollback in place" bar (3.24).** That is the whole verdict in one line.

### 3.4 What if the 4.x were real on our text? **[C]**

Block 8, Δ = 17.8 %, rollback deleted (111.5 ms/step):

| AL | source | ms/token | speedup | with rollback R=31 |
|---|---|---|---|---|
| 2.785 | MT-Bench, T=1.0 | 40.02 | 1.074× | 0.846× |
| 3.008 | MT-Bench, greedy | 37.06 | 1.160× | 0.914× |
| 3.910 | SPEED-Bench coding | 28.51 | 1.508× | 1.188× |
| **4.354** | **pooled, T=1.0** | **25.60** | **1.679×** | 1.323× |
| 4.664 | pooled, greedy | 23.90 | 1.798× | 1.417× |
| 5.800 | GSM8K, greedy | 19.22 | 2.236× | 1.762× |

**So yes: if 4.354 were real on our prose, DFlash2 would give ~1.68× and would be
unambiguously worth integrating.** The problem is that the only real-prose row in
the table is 3.008, which gives 1.16× — and only after the rollback fix.

### 3.5 What DFlash2 does *not* fix

* **Δ is irreducible.** 7 verify rows still cost 7 × 7.65 ms = 53.6 ms of MoE
  expert reads. That is 57 % of the 96.5 ms verify at block 8. No drafter
  changes it; a better drafter only means we need fewer rows for the same AL.
* **The rollback replay is orthogonal.** It is a property of the trunk's GDN +
  conv state, not of the drafter. It costs the same whether the draft came from
  `mtp.*` or from DFlash2.
* **The batch-1 regime is unchanged.** `docs/RESEARCH-MTP-CLAIMS.md` §5.5 already
  shows batch > 1 is not a rescue here, and DFlash2 does not change the MoE
  saturation arithmetic.

---

## 4. Integration cost

### 4.1 Our `MtpHead` abstraction does not fit

`crates/tenyak-engine/src/mtp.rs` is built around a head that:

* owns a **QSA layer with its own indexer** (`MtpState` / `qsa_state()`,
  `indexer_compress_ratio`, `snapshots` for indexer rewind);
* owns its own **256-expert MoE** (`mlp.gate`, `experts.gate_up_proj/down_proj`,
  shared expert + gate);
* implements **hyper-connections** (`hc_count = 4`, `hdim = hc × h = 8192`,
  `attn_hyper_connection` / `mlp_hyper_connection` / `hyper_connection_mixer`,
  `last_multi` / `last_sample` for the "scheme A" two-output contract);
* is **re-used recursively**, one layer for all k, feeding its own
  `multi_hidden` back in (`mtp_draft`'s `i ≥ 1` branch);
* reads the trunk's **hc-wide 8192** pre-final-mixer state (`self.ws.hidden`);
* drafts with the **shared `lm_head`** on `sample_hidden`.

DFlash2 shares **only** the last of those. It has no indexer, no MoE, no
hyper-connections, no recursion, and it reads **five 2048-wide intermediate
states**, not one 8192-wide final one. Its forward is a plain 5-layer GQA
transformer with sliding-window attention, two grouped dynamic convs per layer,
and a codebook selector on top.

**Verdict: this is a new `Dflash2Draft` type with its own state, weights, forward
and rollback, plus a new tap-capture path in the trunk. It is not a swap of
`MtpWeights` or a second implementation of `MtpHead`.** The parts of `mtp.rs` that
would be reused are the *speculative driver* (`speculative_step`, the verify-row
selection in `forward_with_images`, the rollback/snapshot discipline), not the
head.

### 4.2 What would have to be built

1. **Trunk taps at layers 19, 23, 27, 31, 35.** Our `forward.rs` currently
   exposes per-layer state only through the debug capture path
   (`self.cap(&format!("layer.{l}.hidden_in"), self.ws.hidden.as_ptr(), t * hdim)`
   with `hdim = hc * h = 8192`), which syncs the stream on every capture and is
   not usable in production. We would need a persistent
   `[slots, rows, 5, 2048]` tap buffer written in-place at five layer boundaries
   — and we need to know **which** 2048-wide tensor to tap, given that Qwen4's
   per-layer state is 4-stream/8192-wide and the hyper-connection mix produces a
   2048-wide block input. See §4.3 — this is the blocker.
2. **The draft model**: weights loader for the 81 tensors, 5 GQA layers with
   sliding-window 2048 attention and its own KV cache (5,120 B/token), RoPE
   θ=1e7, RMSNorm, SwiGLU, 10 grouped dynamic convs (kernel 2, group 16,
   `base_kernel` + `kernel_projection`, block-local and stateless),
   `fc` + `hidden_norm`, `norm`.
3. **The candidate path**: full-vocab logits through the **target's `lm_head`**
   for all B positions, top-16 per position, pairwise score
   `U_t(b) + ⟨A(a) ⊙ H(h_t), B(b)⟩` over the two `[248320, 256]` codebooks, then
   the greedy walk from the last verified token. Needs a top-16 kernel over a
   248k vocab (we have no such kernel today) and a small lattice walk.
4. **Mask handling**: 7 `<|MASK|>` (id 248077) positions per block; the anchor
   reads the last verified token's representation (which the conv's `x_{t−1}`
   path also needs).
5. **Verification with block semantics**, including whatever
   `--speculative-use-block-verification` means (§6.3), plus rollback of the
   trunk and of the draft's own KV.
6. **A block-size knob** defaulting to 4–5, not 8 (§3.2).

### 4.3 The blocker: the Qwen4 tap capture is not public **[V]**

* Mainline SGLang `python/sglang/srt/models/qwen4_exp.py` **does** import
  `AuxHiddenStateList` and **does** pass
  `captured_last_layer_outputs=(aux_hidden_states if getattr(layer, "_is_layer_to_capture", False) else None)`
  into each layer (line 2412).
* But **`grep -rn "_is_layer_to_capture" python/sglang/srt` finds no code that
  ever sets it on a Qwen4 layer**, and `qwen4_exp.py` has no
  `set_dflash_layers_to_capture` / `set_eagle3_layers_to_capture` method —
  whereas `qwen3_next.py`, `qwen3_5.py`, `qwen3_moe.py`, `qwen2_moe.py`,
  `lfm2_moe.py` and `minimax_m3.py` all do.
* And the Qwen4 decoder layers
  (`Qwen4ExpLinearDecoderLayer.forward` at line 2029,
  `Qwen4ExpAttentionDecoderLayer.forward` at line 2237) take `**kwargs` and
  **never read `captured_last_layer_outputs`** — the identifier appears exactly
  once in the whole file, at the call site.
* The SGLang cookbook's own note says the same:
  *"DFlash2 needs the Qwen4 DFlash hidden-state capture change, which is not yet
  in the published qwen4 image."*
* The fork the card names — `radixark/sglang-day0-qwen4` at `e5465283` —
  **returns 404 from the GitHub API** (private or deleted). Its tree is not
  readable.

So the reference implementation of *which* 2048-wide tensor is tapped at each of
layers 19/23/27/31/35, and how the 4-stream hyper-connection state is reduced to
2048 for the tap, **is not publicly available**. We would have to guess it and
then validate by measured accept length — which is exactly the kind of
silent-wiring-error risk that `docs/MTP.md` §11.4 already flags for `mtp.rs`
(`mtpcheck` and `mtp_ref.py` share a spec). Here we would not even have a
reference to share it with.

### 4.4 `mtpcheck` would not apply

`mtpcheck` compares `mtp.rs` against `tools/oracle/mtp_ref.py`, which assembles
the head from upstream's own modules against the **base checkpoint's** `mtp.*`
goldens. DFlash2 is a different artefact with no oracle, no goldens, and no
upstream PyTorch module in `transformers` (which drops `mtp.*` anyway). The
validation route would be:

1. **Accept length on our own prose** — the only real end-to-end check, and the
   one that matters. It is also the cheapest experiment in this document: the
   draft is a standalone 0.736 GiB model, so a PyTorch reference forward of
   `DFlash2DraftModel` on our trunk's tapped hidden states is feasible on CPU or
   on the GPU once it is free, without touching engine code.
2. **Top-1 / top-16 recall per position** against the trunk's own next tokens
   (the blog's Table 1 methodology) — a much cheaper proxy that predicts AL.
3. A from-scratch oracle would have to be written by us, and would share our
   wiring assumptions, so it proves arithmetic, not semantics.

---

## 5. Sources

**Primary — the artefact**
```
https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2                      model card (AL table, conditions, serving command)
https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/raw/main/README.md   same, raw
https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/raw/main/config.json
https://huggingface.co/api/models/RadixArk/Qwen4-35B-A3B-Dflash2/tree/main?recursive=true   file list + sizes
https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/model.safetensors       first 2 MB (header), all 81 tensor shapes
https://huggingface.co/api/models?author=RadixArk&limit=100                sibling artefacts
```

**Primary — the target and its quantisation**
```
https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json            mtp.* config, hc_count, layer_types
https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B/tree/main?recursive=true   105.87 GiB / 33 shards
https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/raw/main/README.md    46.9 GB, 1,258 tensors unchanged, MTP kept BF16
```

**Primary — the method**
```
https://inco.ai/blog/dflash2/                        DFlash 2: Keep drafting parallel (Inco AI, 2026-08-18)
                                                     selector maths, suffix decay, conv, Tables 1-5
https://arxiv.org/abs/2602.06036                     DFlash: Block Diffusion for Flash Speculative Decoding
https://arxiv.org/html/2602.06036v1                  Tables 1-4; Qwen3-Coder-30B-A3B (MoE) 3.5x @ c=1 on B200
https://raw.githubusercontent.com/sgl-project/SpecForge/main/docs/sections/concepts/DFlash2.md
https://raw.githubusercontent.com/sgl-project/SpecForge/main/README.md   DFlash2 = "grouped dynamic convolution
                                                     and top-k path selection"; other drafters (DMTP, DSpark, Domino)
```

**Primary — the engine**
```
https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/models/dflash.py
      DFlashDraftModel / DFlash2DraftModel / CandidateSelector / DFlashGroupedConv;
      fc = K*hidden -> hidden; no embed_tokens; lm_head is the target's;
      "The selector's largest single cost: it reads the whole logits tensor"
https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/models/qwen4_exp.py
      aux_hidden_states / captured_last_layer_outputs call site (line 2412); NO setter for _is_layer_to_capture
https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/layers/aux_hidden_states.py
https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/speculative/dflash_worker_v2.py
      _need_mamba_verify_commit, block_verification plumbing
https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/models/qwen3_next.py
      set_dflash_layers_to_capture — present here, absent for Qwen4
https://raw.githubusercontent.com/sgl-project/sglang/main/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx
      §2.2 DGX Spark recipes; §2.5 DFlash2 320.3 / 1167.8 / 1757.2 tok/s at c=1/8/32 (ShareGPT, NVFP4, no baseline);
      §2.7 the random-ids MTP table and its "repetitive output" caveat
https://raw.githubusercontent.com/sgl-project/sglang/main/docs/src/snippets/configs/Qwen/qwen4.jsx
      "DFlash2 needs the Qwen4 DFlash hidden-state capture change, which is not yet
       in the published qwen4 image"; DFlash2 offered for FP8/NVFP4 on dgx-spark, not BF16
https://api.github.com/repos/radixark/sglang-day0-qwen4         404
sparse clone of sgl-project/sglang @ main, grep -rn "_is_layer_to_capture" python/sglang/srt
```

**Local**
```
docs/MTP.md                    §1.2 mtp.* tensors, §11 measurements, §11.4 corrections
docs/RESEARCH-MTP-CLAIMS.md    §2 tokens/step != speedup, §5.1 cost model, §5.3 Delta = 17.8 %, §5.5
crates/tenyak-engine/src/mtp.rs            MtpHead / MtpState / mtp_draft / mtp_sync / speculative_step
crates/tenyak-engine/src/forward.rs        ws.hidden is hc-wide; per-layer debug capture only
```

---

## 6. Open questions

1. **AL of this draft against the BF16 target.** Every published number uses the
   NVFP4 build. The draft taps five intermediate layers; NVFP4 quantises only the
   routed experts and the PLE table (1,258 tensors, including all attention,
   hyper-connections, norms, embeddings and `lm_head`, are byte-for-byte BF16 per
   the NVFP4 card), so the tapped activations are probably close — but "probably"
   is not a measurement. **This is the single most important unknown.**
2. **AL at batch 1, 16k context, thinking off, greedy, on our prose.** The card's
   MT-Bench number is concurrency 64, 40,960 context, thinking on. Our α₁ is flat
   in context, so I expect this to transfer, but it is unverified.
3. **What `--speculative-use-block-verification` does.** It is on in every
   published DFlash2 measurement and is not the sequential prefix-rejection rule
   our engine implements. `dflash_sparse_verify.py` takes a `block_verification`
   flag and `eagle_utils.py:1068` passes `block_verification=True` into the
   sampling fn, but I did not establish the semantics. If it can accept a token
   past a rejected position, it inflates AL relative to our rule.
4. **Which 2048-wide tensor is tapped** at layers 19/23/27/31/35, and how the
   4-stream hyper-connection state is reduced to 2048 for the tap. Not public
   (§4.3). Same class of risk as `pre_fc_norm_hidden` in
   `docs/RESEARCH-MTP-CLAIMS.md` §4.6 — and there we still do not have a clean
   answer after two attempts.
5. **Δ at 5–8 verify rows.** Both published Δ estimates come from 1→5 rows. The
   block-8 verify extrapolates 7 rows. If Δ grows superlinearly (more rows → more
   distinct experts → less cache reuse), block 8 is worse than modelled; if it
   saturates, better. Cheap to measure with `mtpspeed` once the GPU is free, and
   it decides the block size.
6. **Whether the 0.685 flat-α fit is right.** The card reports only AL(8); the
   per-position conditional rates are not published for this checkpoint. If the
   real decay is steeper at the tail, the optimal block is smaller than 4–5.
7. **Whether a 3.5× on an MoE A3B target is achievable at all.** The DFlash paper
   reports 3.5× at c=1 for **Qwen3-Coder-30B-A3B** on a **B200** (AL 8.09, block
   16, HumanEval). That is an MoE with ~3 B active parameters, like ours, on
   hardware with ~29× our bandwidth. It is the closest published analogue and it
   is much more optimistic than our model — worth understanding why before
   writing DFlash2 off. My suspicion is that on B200 the 30B-A3B forward is
   compute- rather than bandwidth-bound, so a marginal verify row is close to
   free; on GB10 at 273 GB/s with 8-of-256 expert reads it is not.

---

## 7. One-paragraph conclusion

DFlash2 is not an MTP head — it is a separate 0.736 GiB, 395 M-parameter
block-diffusion draft model (5 dense GQA layers + grouped dynamic convolutions +
a rank-256 pairwise candidate selector) that taps the target's hidden states at
layers 19/23/27/31/35 and borrows the target's embedding and `lm_head`. It
proposes 7 tokens in **one** draft forward, which is its real structural
advantage over our recursively-reused single MTP layer. The 4.x accept-length
claim is real and honestly labelled — real benchmarks, not the `random-ids`
synthetic prompts that produced SGLang's 3.49 — but it is a **tokens/step**
figure with no baseline and no wall-clock number, measured at concurrency 64 on
a GB300 against an NVFP4 target, and it is a **pooled** figure over five
math/code datasets plus one chat dataset. The only real-prose row, MT-Bench, is
**2.785 at T=1.0 and 3.008 greedy** — about 22 % above our k=3 AL of 2.455, and
the first genuinely better drafter we have found for this checkpoint. On our box
that is worth **1.16× at block 8 and 1.32× at block 4** — but only after we
delete the rollback replay, because with it the break-even AL at block 8 is 3.24
and MT-Bench's 3.008 misses it. The 4.x, if it were real on our prose, would be
1.68×; it is not. Integration is a new subsystem, not a head swap: `MtpHead` is
built around a QSA indexer, a 256-expert MoE, 4-stream hyper-connections and a
recursive single layer, and DFlash2 has none of those; our trunk exposes only
hc-wide (8192) per-layer state through a debug capture path; `mtpcheck`'s oracle
does not apply; and the Qwen4 tap capture that the reference implementation uses
**is not in mainline SGLang and the fork that has it returns 404**. So: do not
integrate now. Delete the rollback replay first (that is worth 1.1–1.25× on our
existing MTP head and is a prerequisite for DFlash2 to pay at all), then measure
this draft's accept length against the **BF16** target on our own prose — which
needs no engine code, because the draft is a standalone model.
