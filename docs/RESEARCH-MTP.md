# Speculative decoding on `tenyak-engine` — what pays, what cannot, and why

Research report. No GPU work was done and no engine code was changed; every
number below is either measured (quoted from `docs/BENCH.md` / `docs/MTP.md`,
with the commit it came from) or derived arithmetically from those numbers,
with the derivation shown. Sources are listed in §9.

**Read §1 first.** The MTP benchmark table that this report is built on was
measured *before* the QSA kernel rewrites and the cuBLASLt autotune, against a
78.73 ms/token baseline that no longer exists. Every ratio in the table changes
when it is re-measured, and one of them changes sign.

---

## 0. Ranked view

| # | change | ms/token at B=1 (16k ctx) | vs baseline | cost / risk |
|---|---|---|---|---|
| 1 | **Per-row DeltaNet state checkpoints — delete the rollback replay** | 78.3 → **59.5** | **1.32×** | ~1–2 days, exact, low risk |
| 2 | **Rejection sampling with the checkpoint's top-k/top-p mask** instead of greedy argmax comparison | 59.5 → **53.8** (est.) | **1.46×** | 1 day; also a *correctness* fix (§7.2) |
| 3 | **Re-measure the MTP table on the current build** | — | decides 1–2 | 1 hour |
| 4 | **Rewrite the head's rows for accepted positions from the trunk's hidden states** | no effect at 64 tokens; large for long generations | — | 1–2 days |
| 5 | **Three cheap diagnostics** (rank of the trunk argmax in the head's logits; head agreement vs context; `forward(T)` sweep) | decides 7 and 8 | — | 1 hour |
| 6 | *Not MTP:* **DeltaNet decode rewrite** | 44.86 → ~34 at 65k | **1.29×** | independent, larger than MTP's win |
| 7 | **Tree drafting** | no gain | ~1.00× | negative ROI at Δ = 7.1 ms/row (§5) |
| 8 | **Batch > 1** | pays only for B ≲ 11 (k=1, α₁=0.625) | 0.91× at B=32 | needs a batched spec loop |

**The plain answer to the question asked:** MTP cannot pay on this model at
batch size 1 as implemented, and the reason is only half the accept length. The
other half is that **every extra verify row costs 7.1 ms here** — 9 % of a trunk
forward, 16 % of the current one — because a row routes to 8 fresh experts and
an expert is 251.6 MB of weights across 40 layers. On a dense model the marginal
row is nearly free, which is why vLLM and SGLang report 2–3×; on this MoE it is
not, and the ceiling for MTP here is **~1.3–1.5×**, not 2–3×.

---

## 1. The measurement basis is stale, and it matters

`git log` says the MTP sweep (`730ddca`, "docs/BENCH.md: measured MTP
speculative decoding") predates all three of:

* `f9f1906` — tile the indexer scoring over queries (65k decode 76.7 → 50.8 ms)
* `fc876bb` — flash-decoding rewrite of `k_qsa_attn` (26.5 → 0.7 ms at 65k)
* `4402611` — cuBLASLt per-shape autotune (50.8 → 44.86 ms at 65k)

`git merge-base --is-ancestor` confirms none of them is an ancestor of `730ddca`,
and no commit has touched `mtp.rs` or `mtpspeed.rs` since. So the MTP table
(baseline **78.73 ms/token at 16,384 context**) was taken against the
pre-rewrite decode path, whose 16k figure BENCH.md records as 79.3 ms/token
"before the QSA rewrites". The current build measures **44.86 ms/token at 65k**
and is context-independent over 1k–65k.

Two consequences:

1. **The k=1 "1.005× parity" is an artefact of the slow baseline.** Re-running
   the same code on the current build is predicted to make k=1 a **0.92×
   regression**, not parity (§2.3). MTP is not "marginally unprofitable" — on
   the current engine it is a loss, and a bigger loss than the docs say.
2. **Every "speedup" in this report is quoted against 78.73 ms/token**, because
   that is the baseline the accept lengths and the per-stage timings were
   measured with. Ratios against the current 44.86 ms baseline are given
   alongside where they differ.

**Do this first:** `mtpspeed <model> --len 16384 --decode 512 --k 1,2,3,4
--prompt refdata/prompts/prompt-16k.txt --repeat 2`. Also raise `--decode` from 64: at
k=4 the harness commits 64 tokens in ~30 steps, so the accept-length
standard error is ≈ 0.09 on α₁ and the "4th draft never accepted in 64 steps"
claim only bounds α₄ < 0.10 at 95 %. 64 steps is not enough to measure an
accept length.

---

## 2. A cost model that reproduces the measured table

Define, per speculative step at batch 1:

| symbol | meaning | measured value |
|---|---|---|
| `F` | one 1-row trunk forward | 78.73 ms |
| `Δ` | marginal cost of one extra row in a forward | **7.1 ms** (1→2 rows), 4.8 ms/row (2→5) |
| `D` | one draft token (head layer + shared `lm_head`) | 6.2 ms |
| `S` | `mtp_sync` after the step | 4.6 ms |
| `R` | one rollback event (state restore + replay forward) | 79.7 ms (29.9 / 0.375) |
| `A(k)` | accepted drafts per step | 0.625 / 0.882 / 1.167 / 1.167 |

```
step(k) = k·D + F + Δ·k + P(reject)·R + S
tokens  = 1 + A(k)
```

Reproducing the four measured rows (substituting the measured per-step
rollback average directly, so the model does not have to guess the replay cost):

| k | step model | ms/token model | ms/token measured | error |
|---|---|---|---|---|
| 1 | 126.5 | 77.9 | 78.32 | −0.5 % |
| 2 | 169.2 | 89.9 | 93.10 | −3.4 % |
| 3 | 180.2 | 83.2 | 94.96 | −12 % |
| 4 | 216.2 | 99.8 | 104.20 | −4.2 % |

The model is accurate at k=1 (where the decisions are) and optimistic at k=3,
where the reject fraction is least well pinned down. Good enough to extrapolate
the *direction* and the *break-even* of each intervention; not good enough to
quote a k=3 number to two decimals.

### 2.1 `Δ = 7.1 ms` is the MoE expert read, and it is irreducible

`num_experts = 256`, `num_experts_per_tok = 8`. Per expert per layer:
`gate_up_proj` 1024×2048 + `down_proj` 2048×512 = 3.15 M params = 6.29 MB;
× 40 layers = **251.6 MB per expert**. A `T`-row forward touches
`256·(1 − (1 − 8/256)^T)` distinct experts:

| T | distinct experts | expert traffic | at 222 GB/s |
|---|---|---|---|
| 1 | 8.0 | 2.01 GB | 9.1 ms |
| 2 | 15.8 | 3.96 GB | 17.8 ms |
| 5 | 37.6 | 9.45 GB | 42.6 ms |
| 8 | 57.4 | 14.45 GB | 65.1 ms |

Extra traffic over T=1: 1.94 GB at T=2 (8.7 ms), 7.45 GB at T=5 (33.6 ms).
Measured: 7.1 ms and 19.3 ms. The difference is the T=1 MoE's latency slack —
BENCH.md's stage profile gives decode MoE 15.4 ms against a 10.1 ms floor, so
5.3 ms of the first extra row is absorbed by slack and the rest is real traffic.
The marginal row is then ~7 ms of *expert weight reads*, and no kernel work
changes that: it is a property of the routing.

**This is the single most important number in the report.** It is 9.0 % of the
78.73 ms forward the table was measured against and **15.8 % of the current
44.86 ms forward**. Speculation pays when an extra row is cheap relative to a
forward; here it is not, and it is getting worse as the forward gets faster.

### 2.2 What the draft costs

`D = 6.2 ms` decomposes roughly as: shared `lm_head` 248320×2048 bf16 = 1.016 GB
→ **4.6 ms**; the head's own layer (one QSA layer + 8 of 256 experts ≈ 0.15 GB)
→ ~0.7 ms; the head's indexer at 16k → ~2.0 ms. The `lm_head` read dominates,
so **each draft token costs a 1 GB weight read**. Over a step at depth k that
is `k+1` `lm_head` reads (k drafts + 1 verify) instead of 1.

### 2.3 Break-even, stated exactly

At k=1 the step is profitable iff

```
6.2 + 78.73 + 7.1 + P(rej)·79.7 + 4.6  <  78.73·(1 + α₁)
```

* **With the replay rollback** (today): needs **α₁ > 0.607**. Measured 0.625.
  That is the whole story of the "1.005× parity" result — the head clears the
  bar by 3 %.
* **With per-row state checkpoints** (§4): `R → 0.6 ms`, needs **α₁ > 0.229**.
  The margin widens 2.7×, and the intervention is worth 1.32× at the *current*
  accept length.

---

## 3. Area 1 — why the accept length is 0.6–1.2

### 3.1 What a well-trained single-layer MTP head achieves

| source | head | k | tokens/step | conditions |
|---|---|---|---|---|
| DeepSeek-V3 tech report §5.4.3 | 1 in-checkpoint MTP module | 1 | 1.8× TPS; **"acceptance rate of the second token prediction ranges between 85 % and 90 %"** | their eval, sampling not stated |
| vLLM `tests/.../acceptance_rates/mtp_other/test_mtp.py` | Gemma-4-E4B MTP | 2 | **2.28** mt-bench, **2.68** humaneval, **2.60** gsm8k | `temperature=0`, real datasets, 2048 max tokens |
| SGLang cookbook, Qwen4-35B-A3B `NEXTN` | this checkpoint | 3 (+1) | **3.30–3.49** | `--dataset-name random-ids`, 8192 in / 1024 out |
| **this engine** | this checkpoint | 1 / 2 / 3 / 4 | **1.625 / 1.882 / 2.167 / 2.167** | Paul Graham essays, 16k ctx, greedy |

All four use the same definition (`1 + accepted_drafts/drafts`; vLLM's
`compute_acceptance_len` is literally `1 + n_accepted_toks/n_drafts`, and
SGLang's "Accept length … including the target token").

**The 3.30–3.49 figure is not a target.** The SGLang page states its own
benchmark command (`--dataset-name random-ids --tokenize-prompt
--random-input-len 8192`) and then warns: *"The synthetic prompts often produced
repetitive output, which can affect speculative decoding speed."* Random token-id
prompts drive the model into repetition loops, which are trivially predictable.
That is a degenerate-input measurement, not a property of the head.

**The honest comparator is vLLM's Gemma-4 row**: a single-layer MTP head, greedy,
real text, k=2 → 2.28 tokens/step on MT-Bench. That is `α₁ + α₂ = 1.28`. Ours is
`0.882`. The gap is real but it is ~30 %, not the 2× the SGLang number implies.

### 3.2 The engine's α₁ is clean; the depth collapse is partly our fault

`mtp.rs`'s `mtp_draft` at **k=1 writes no head row at all** — `written == p + 1`
for `p = l − 1`, so it reuses the row `mtp_sync` already filled from the trunk's
hidden state. The head therefore sees only true trunk hidden states in its KV
cache, and α₁ = 0.625 is an uncontaminated measurement. It also agrees with the
independent teacher-forced reference (`head_agreement.py`: 76.6 % on tokens
0–47, 61.7 % on tokens 1008–1055 — `docs/MTP.md` §11.2). So **α₁ ≈ 0.62–0.77 is
a property of the checkpoint's head on this text, not of the engine.**

At **k ≥ 2** it is different. `mtp_draft` writes row `l` from the head's *own*
`multi_hidden`, and `mtp_sync` refuses to rewrite it:

> *"The fill starts at the head's current row, not at `a`: a draft step has
> already written rows past `a`, and those rows must not be rewritten."*

vLLM does the opposite. `TargetDependentARSpeculator.propose` runs a **draft
prefill** over the just-accepted tokens with the *target's* hidden states
(`self.hidden_states[:n].copy_(last_hidden_states)`), so the drafter's KV rows
for every committed position are always built from true trunk states; the
self-generated rows exist only inside one draft loop and are overwritten next
round.

Quantified: at k=2 one polluted row survives per step. Over the measured run
(~35 steps, 16,384-token context) that is 35/16,384 rows, ~1.7 % of the head's
2048-token attention budget — **negligible for the reported numbers**. But
context grows ~2 tokens/step while pollution grows 1 row/step, so the fraction
of the recent window that is self-generated converges to **~50 %** for a long
generation. Any k ≥ 2 accept length measured over 64 tokens is therefore not
comparable to a clean implementation, and a long-generation measurement would
look worse. See §7.1 for the fix.

### 3.3 Is the head being fed the right inputs?

Checked against `docs/MTP.md` §3 and against vLLM/SGLang source:

* `ws.hidden` after the trunk's final `hyper_connection` is the **pre-final-mixer
  hc-wide state** — the final mixer writes `ws.mixed`, not `ws.hidden`
  (`forward.rs:978-988`). Correct: that is what the head wants.
* Fusion is an **addition broadcast over the 4 streams** (`repeat_streams` +
  `add`), not a concatenation. Matches vLLM and SGLang.
* `pre_fc_norm_hidden` takes **one RMS over all 8192 elements**. Settled by
  measurement in `docs/MTP.md` §11.4 (global 1.254 vs per-stream 0.816 at k=3,
  a ~4 SE gap). The one genuine ambiguity, and it went the right way.
* `pre_fc_norm_embedding` reduces over H=2048 with the `(1+w)` Gemma
  convention. Matches `GemmaRMSNorm`.
* `mtp_sync` is called after **every** prefill chunk (`mtpspeed.rs:72`), so the
  head's KV cache is filled for the whole 16k context, not just the last chunk.
* RoPE/indexer/HC algebra inside the head reuse the trunk's `qsa_block` and
  `hyper_connection`, so a bug there would show up in the trunk too.

**Nothing found that would depress α₁.** The residual candidates, in order of
plausibility, are (a) the text and the model — Paul Graham essays at 16k with a
3B-active model is high-entropy, and the reference's own agreement falls from
76.6 % to 61.7 % between positions 47 and 1055; (b) bf16 logit ties (§7.4,
worth ~1 %); (c) a wiring error shared by `mtp.rs` and `tools/oracle/mtp_ref.py`
— `docs/MTP.md` §11.4 already flags that `mtpcheck` cannot catch this because
both share the wiring.

### 3.4 Greedy-vs-sampling is costing us, and it is also a correctness bug

`speculative_step` drafts with `argmax` over the head's logits and verifies with
`argmax` over the trunk's logits (`mtp.rs:960-967`). That is exact *greedy*
speculative decoding, and its accept rate is exactly the top-1 agreement rate.

But the checkpoint's `generation_config.json` is:

```json
{ "do_sample": true, "temperature": 1.0, "top_k": 20, "top_p": 0.95 }
```

and `crates/tenyak-serve/src/api.rs:48-51` deliberately defaults to it. So on
the default serving path the speculative loop emits the **greedy** token where
the sampler would emit a **temperature-1.0 top-k-20 sample** — a distribution
shift, not just a speed question.

Under rejection sampling the accept rate is
`Σ_x min(p̃(x), q̃(x)) = 1 − TV(p̃, q̃)` over the top-k/top-p-truncated,
temperature-scaled distributions, which is a *much* weaker requirement than
"argmax agrees" — two distributions can disagree on the argmax and still have
TV = 0.2. DeepSeek-V3's 85–90 % is almost certainly this quantity, not a greedy
top-1 agreement, which is why it is not comparable to our 0.625.

**I could not verify the size of the gain** — it needs the actual `p̃` and `q̃`,
which means reading both logit rows on the host (they are already there) and
computing `Σ min(p̃, q̃)` over the top-20 support. That is a 20-line change to
`mtpspeed` and it is the highest-value measurement in this report. My estimate
is α₁: 0.625 → **0.75–0.85**; at 0.80 that is 59.5 → 53.8 ms/token (1.46×).

SGLang supports exactly this (`--speculative-...` stochastic verification) but
**requires a chain draft (`--speculative-eagle-topk 1`)** — tree drafting and
stochastic verification are mutually exclusive there. Note also that
stochastic verification costs a few hundred microseconds of host work per step
at 248k vocab; negligible against 97 ms.

---

## 4. Area 2 — the rollback, and how vLLM avoids the replay

### 4.1 vLLM does not replay. It keeps a state slot per verify row.

Verified in vLLM `main`, three files:

**(a) The GDN recurrent kernel writes a state after *every* token.**
`vllm/third_party/flash_linear_attention/ops/fused_gdn_decode_post_conv_mtp.py`,
docstring: *"the gated delta-rule update over each request's tokens … **start
from the state of the last accepted token, store the state after every token**,
slot index <= 0 means no state."* In the kernel body:

```python
accepted = tl.load(num_accepted_tokens + i_n)
p_src = state_indices + i_n * stride_indices_row + accepted - 1   # read: last accepted
...
for t in range(num_tokens):
    ... delta rule update on b_h ...
    dst = tl.load(state_indices + i_n * stride_indices_row + t)  # write: this row
    if dst > 0: tl.store(state + dst * stride_state_slot + p_state, b_h)
```

**(b) The state pool has `num_spec + 1` slots per sequence.**
`vllm/v1/attention/backends/gdn_attn.py`: `spec_state_indices_tensor` has shape
`[batch, num_spec + 1]`; `get_mamba_num_speculative_blocks()` returns
`num_speculative_tokens`.

**(c) The conv history is rolled back by a *window shift*, not a copy.**
`MambaStateShapeCalculator.gated_delta_net_state_shape` sizes the conv state
`[conv_dim, conv_kernel_size − 1 + num_spec]` — i.e. `num_spec` extra columns.
`causal_conv1d_update` then reads at offset `num_accepted_tokens − 1`:

```
# Before forward, the conv_state is:  [h1, h2, ..., hM]
# After forward, it becomes:          [h2, ..., hM, d1, d2, ..., dN]
# After acceptance it becomes:  accept 1 → [h2..hM, d1] ; accept 2 → [h3..hM, d1, d2]
conv_state_token_offset = tl.load(num_accepted_tokens_ptr + idx_seq) - 1
```

So a rejection costs **zero** extra forwards and **zero** state copies for the
conv: the buffer is longer than `K−1` and the read offset moves.

### 4.2 What that costs on this engine

Our snapshot is **61.6 MiB per sequence** (`docs/BENCH.md` memory plan),
composed of 30 GDN layers × 2.0 MiB fp32 recurrence
(`linear_num_value_heads 32 × linear_key_head_dim 128 × linear_value_head_dim 128 × 4 B`)
+ 30 × 48 KiB conv history + 147 KiB PLE conv + a few hundred bytes of indexer
bookkeeping.

`k_gdn_recurrent` (`kernels/tenyak_gdn.cu:553`) already *"applies the delta-rule
step of every row of the segment in row order"* — the recurrence is already
row-sequential inside one launch. So the change is:

1. Give `k_gdn_recurrent` an optional `state_out_slot[T]` so it stores the tile
   after row `t` to slot `t` (or equivalently: launch it once per row with a
   `cudaMemcpyAsync` of the state in between — bit-identical, since the same
   kernel runs with a different loop trip count).
2. Extend the GDN and PLE conv histories to `K−1 + num_spec` columns and read at
   offset `accepted − 1` on the next forward (vLLM's trick), or just snapshot
   them per row — the conv state is 1.5 MiB total, so a copy is 14 µs.
3. Snapshot the trunk's indexer bookkeeping per row (`idx_tail`, `idx_tail_pos`,
   `idx_tail_len`, `idx_ngroups`, `kv_len` — a few hundred bytes per QSA layer).
   The head already does this (`MtpState::save_snapshot`).
4. On rejection, restore slot `accepted` instead of the pre-forward snapshot,
   and **do not call `forward` again**. The replay disappears.

Cost: `T` state stores instead of 1 → `k × 60 MiB` of extra writes
= **0.29 ms per extra row** at 222 GB/s, plus one 61.6 MiB restore (read+write,
**0.58 ms**) when a rejection happens. Memory: `k × 61.6 MiB` of scratch
(1.9 GiB at 32 slots for k=1; 7.9 GiB at k=4 — flag this against the state-pool
budget, or store the checkpoints in bf16 at 30 MiB each and accept a
non-bit-exact restore).

**Exactness is testable.** The existing `rollback_selftest` already proves that
"restore snapshot + replay" is bit-exact. The new invariant is
"state after row `a` of a `T`-row forward" == "state after a `(a+1)`-row
forward", which the same harness can check by comparing a restored checkpoint
against a fresh short forward. Expect 0.000e0; if not, the row-sequential
kernel is not actually row-independent and the per-row-launch variant is the
fallback.

### 4.3 Alternative: invert the delta rule instead

The DeltaNet update is `S ← decay·(S + β(v − S k)kᵀ) = decay·(S(I − βkkᵀ) + βvkᵀ)`.
With `|k| = 1` (the kernel L2-normalises `b_k`) and `β ∈ (0,1)`,
`(I − βkkᵀ)⁻¹ = I + (β/(1−β))kkᵀ` exists, so **the recurrence is invertible in
closed form**: `S_prev = (S_next/decay − βvkᵀ)(I + (β/(1−β))kkᵀ)`, a rank-1
correction needing only `(k, v, β, decay)` per row per head (a few KB). Undoing
`k − a` rows then costs `k − a` state passes (~0.3 ms each) with **no extra
storage**. It is numerically delicate as `β → 1` (the correction amplifies by
`1/(1−β)`), so I would not make it the primary path — but it removes the memory
cost entirely, which matters for the 32-slot case.

### 4.4 What it buys

| k | step now | step with checkpoints | ms/token | speedup vs 78.73 |
|---|---|---|---|---|
| 1 | 126.5 | **96.7** | 78.3 → **59.5** | **1.32×** |
| 2 | 175.2 | 110.3 | 93.1 → **58.6** | 1.34× |
| 3 | 205.8 | 123.6 | 95.0 → **57.1** | 1.38× |
| 4 | 223.5 | 137.1 | 104.2 → **63.3** | 1.24× |

k=1..3 are within noise of each other; k=1 is the robust choice and the one to
ship. Note the *shape* of the result: killing the rollback makes the accept
length's saturation irrelevant, because the cost of a rejection is no longer a
whole forward.

---

## 5. Area 3 — tree drafting: the arithmetic says no

### 5.1 The standard shapes

* **SpecInfer** (Miao et al., arXiv 2305.09781) — a token tree from a small
  draft model, verified in one tree-parallel forward.
* **Medusa** — a fixed 64-candidate tree over 5 heads.
* **EAGLE-1** — a fixed ~64-node tree.
* **EAGLE-2** (arXiv 2406.16858) — a *dynamic* tree: expand the top-k children
  of the node with the highest cumulative draft probability until a node budget
  is reached; relies on the draft model's confidence being a calibrated
  estimate of the acceptance rate. 20–40 % faster than EAGLE-1.
* **Sequoia** (arXiv 2402.12374) — DP-optimal tree topology for a given
  hardware cost model, plus a hardware-aware tree-size/depth optimiser.
* **SGLang** exposes this for `NEXTN` as `--speculative-eagle-topk` (branching
  factor) and `--speculative-num-draft-tokens` (verification width; "if topk=1
  it is adjusted to num_steps+1"). Its docs say topk "improves candidate
  diversity and acceptance rate, but increases memory/compute consumption."

### 5.2 Why it does not pay here

The cost of a tree node is **two** linear terms, not one:

* **verify**: `Δ = 7.1 ms` per node (§2.1 — MoE expert reads; irreducible);
* **draft**: the head's layer for the node's row. If the children of a node are
  produced in one batched head call, the 1 GB `lm_head` read is shared, so the
  marginal draft row is ~0.7 ms (the head's own 0.15 GB of weights + 8 experts).

So a tree node costs **~7.8 ms ≈ 9.9 % of a trunk forward**.

The value of a node is the expected extra accepted tokens it buys, times the
cost of a token (~59 ms at k=1 with the rollback fixed):

| node | marginal value | cost | ROI |
|---|---|---|---|
| a chain link at depth 2 (α₂ ≈ 0.26–0.41) | 0.26–0.41 tok = 15–24 ms | 7.8 ms | **1.9–3.1×** |
| a *second child* at depth 1, if the head's top-2 covers 0.78 | 0.155 + 0.062 = 0.217 tok = 12.8 ms | 7.8 ms | 1.6× |
| the same, if top-2 covers only 0.70 | 0.075 + 0.030 = 0.105 tok = 6.2 ms | 7.8 ms | **0.8×** |
| the same, if top-2 covers 0.68 | 0.055 + 0.022 = 0.077 tok = 4.5 ms | 7.8 ms | **0.6×** |

Concretely, a 3-node tree (root + 2 children at depth 1) with the rollback fixed:

```
draft  6.2 + 2×0.7      =  7.6
verify 78.73 + 2×7.1    = 92.9
sync                     =  4.6
rollback (fixed)         =  0.6
                        = 105.7 ms for (1 + top2_coverage) tokens
```

At coverage 0.78 → 1.78 tokens → **59.4 ms/token**, against 58.6 ms/token for
the 2-row *chain*. **No gain.** A 5-node tree is worse still.

**The one measurement that decides this:** for every accepted position, the rank
of the trunk's argmax in the head's logits. Both logit rows are already on the
host in `speculative_step`; histogram them. If the rank-1 coverage is 0.625 and
rank-2 is ≥ 0.78, tree drafting has a ~1.6× ROI on the first extra node and
should be tried; at ≤ 0.70 it is negative and should be dropped. **I could not
verify the coverage**, so this is a coin flip until it is measured — but the
prior is bad, because a head with only 0.625 top-1 agreement on high-entropy
prose usually has a flat top-3.

Two structural notes: EAGLE-2's premise is that the draft model's confidence is
calibrated; with a greedy argmax drafter we throw that information away, so
EAGLE-2's tree would be built from a signal we do not currently use. And SGLang's
stochastic verification **requires `topk=1`**, so tree drafting and §3.4's
rejection sampling are mutually exclusive — you would have to choose.

---

## 6. Area 4 — batch > 1

### 6.1 What is measured

`docs/BENCH.md`: 1 stream at 1k context = 50.89 ms/step; 32 streams at 1k
context = **174.91 ms/step, 5.47 ms/token**. So batching 32 streams costs 3.44×
the wall time for 32× the tokens. The two-point fit is

```
F(B) = 46.9 + 4.0·B     (ms per step, 1k context)
```

so the **marginal row costs 4.0 ms at B=32** against an *average* row cost of
5.47 ms. The marginal row is 73 % of the average row — there is almost nothing
left to amortise. That is the opposite of the dense-model regime, where the
marginal row is ~0 because the weights are read once for the whole batch.

(For the record, an independent-routing expert-read model predicts the B=32 MoE
alone at 41 GB ≈ 185 ms, which exceeds the measured *total* step of 174.91 ms.
So either the batched MoE kernel is beating the 222 GB/s streaming figure, or
routing is correlated across streams. This discrepancy is unresolved and it is
exactly the number that decides §6.2 — a `forward(T)` sweep at B = 8/16/32 is
the missing measurement.)

### 6.2 Break-even batch size

With the rollback fixed (§4), k=1, and the linear fit:

```
step_spec(B) = F(2B) + draft(B) + sync(B) ≈ 46.9 + 8B + (6.2 + 0.12B) + (4.6 + 0.02B)
baseline(B)  = F(B)                      ≈ 46.9 + 4B
profitable iff  step_spec < (1 + α₁)·baseline
```

| α₁ | break-even B (k=1) | break-even B (k=2) |
|---|---|---|
| 0.625 (measured) | **B ≲ 11** | B ≲ 6 |
| 0.80 (§3.4 estimate) | **B ≲ 28** | B ≲ 16 |

At B=32, k=1: 46.9 + 256 + 10 + 5 = 318 ms for 32 × 1.625 = 52 tokens =
**6.12 ms/token vs 5.47 → 0.89×**. A loss.

The accept length per stream does *not* fall with batch (same head, same text),
so the only thing that improves with batch is the amortisation of the draft's
fixed weights — which is already 6.2 ms at B=1 and cannot get much better. The
dominant term is `Δ_B · B · k`, and `Δ_B` falls too slowly.

### 6.3 What the reference engines do

vLLM's `docs/features/speculative_decoding/dynamic_speculative_decoding.md`
states the same thing and ships the remedy:

> *"As BS increases, the effective BS becomes BS\*K which increases the compute
> requirement during verification. When this BS\*K goes beyond a critical BS
> then SD negatively impacts the decode speed (TPOT). DSD helps by tuning the K
> to an optimal value."*

The shipped schedules (`num_speculative_tokens_per_batch_size`, entries
`[start_bs, end_bs, K]`):

| method / model | K by batch size |
|---|---|
| EAGLE, Llama-3.1-8B | 3 for BS 1–64, 1 for 65–128, **0 for 129+** |
| EAGLE-3, Llama-3.1-8B | 5 / 4 / 3 / 1 / 0 at BS 1–16 / 17–32 / 33–64 / 65–128 / 129+ |

Note the critical batch is **129** for a dense 8B, against **~11** for this
engine. That 12× gap is the MoE marginal row cost. SGLang has the same idea
("Adaptive speculative decoding", currently for EAGLE with `topk=1`).

**Recommendation for this engine:** implement the batched speculative loop with
a `num_speculative_tokens_per_batch_size`-style schedule, defaulting to
`k = 1` for B ≤ 8 and `k = 0` above. Do not ship speculation as a global default.

### 6.4 The regime where it *would* pay: long context

MagicDec (arXiv 2408.11049) argues that speculation pays at high batch *and*
long context, because then the KV read dominates and extra rows within a stream
share it. This engine has exactly that structure at 1M context: the QSA
indexer's 671 MB pooled-key set is read once per query-block and reused across
queries, and `docs/BENCH.md` records it at 16.3 ms of a 69.86 ms step. Extra
verify rows in the same stream should therefore cost almost nothing *on the
indexer*, leaving only the MoE's ~7 ms. That makes 1M context the best case for
MTP — but the best case is still bounded by §2.1, so expect ~1.2×, not 2.5×.
Unverified: whether `k_qsa_index`'s query tiling actually shares the pooled-key
load across rows of one stream at T = k+1.

---

## 7. Area 5 — implementation audit of `mtp.rs`

### 7.1 The head's KV cache is polluted with self-generated hidden states at k ≥ 2

Described and quantified in §3.2. The fix is to let `mtp_sync` rewrite rows from
`a` (the forward's start) rather than from the head's current row, for the rows
the draft wrote. The stated obstacle is real: the head's indexer pools positions
into groups of `indexer_compress_ratio = 4`, so rewriting a row inside a
completed group requires recomputing that group's pooled key and the tail
buffer. That is at most `⌈(q−p+1)/4⌉ + 1` groups of 128-dim keys — a handful of
tiny kernels, and `MtpState::save_snapshot`/`load_snapshot` already carry the
bookkeeping. The engine's own comment says a rewrite "would corrupt its
bookkeeping"; it would corrupt it only if the pooled key is not recomputed.

**Effect at the measured scale: none.** Effect for a 1k+ token generation:
possibly large. Fix it before trusting any k ≥ 2 number.

### 7.2 The verify is greedy, but the default sampling is temperature 1.0

`mtp.rs:960-967` compares `argmax(head logits)` with `argmax(trunk logits)`.
With `generation_config.json`'s `do_sample: true, temperature: 1.0, top_k: 20,
top_p: 0.95` — which `tenyak-serve` deliberately adopts — this emits the wrong
distribution. See §3.4. This is the only finding in the audit that is a
correctness bug rather than a speed issue.

### 7.3 Everything else checks out

* **Off-by-one in the verify rows: none.** `toks = [token, drafts…]` covers
  positions `[l, l+k]`; logits row `i` (position `l+i`) predicts position
  `l+i+1`, compared against `drafts[i]`. Correct.
* **The bonus token: correct in both branches.** Full accept → `argmax` of the
  verify's last row (position `l+k`). Rejection → `argmax` of the replay's last
  row (position `l+accepted`), which is exactly the target's own token at the
  rejected position. Both are `logits[logits.len()-v..]`.
* **`mtp_draft`'s position bookkeeping: correct.** Row `p = l−1+i` consumes
  (hidden at `p`, token at `p+1`); `i=0` uses the trunk's last row, `i>0` uses
  the head's `last_multi`. Matches the "one position ahead of the target"
  contract.
* **Rollback consistency: correct.** `load_snapshot(l+accepted−1)` then
  `rows = l+accepted`, and `mtp_sync` then fills row `l+accepted` from the
  replay's last hidden state, which also overwrites the stale
  `last_sample`/`last_multi`. Verified by tracing all four (k, accepted)
  combinations.
* **Draft sampling temperature: none (argmax).** Consistent with greedy
  verification; see §7.2.
* **A small accept-rate leak: bf16 logit ties.** Both the head's and the trunk's
  logits are rounded to bf16 before the host argmax, and `argmax` breaks ties by
  lowest index. A top-2 gap below one bf16 ulp (~0.4 % relative) over a 248k
  vocab is not rare, and a tie can flip the comparison. `docs/BENCH.md` already
  records a run where the first divergence was exactly such a tie. Worth ~1 % of
  α; fix by keeping the top-2 in fp32 or doing the argmax on the GPU.

### 7.4 Two draft-cost optimisations the reference engines use

* **`index_share_for_mtp_iteration`.** vLLM's official recipe for this exact
  model sets it, and `MTPSpeculator` implements it by computing the indexer's
  top-k on draft step 0 and reusing it for steps ≥ 1 (`set_skip_topk(True)`
  around the multi-step loop). At 16k the head's indexer is ~2.0 ms, so at k=3
  this saves ~4 ms of a 124 ms step (3 %). It may cost a little acceptance;
  unmeasured here.
* **Batch the last draft's `lm_head` with the verify's.** Both read the same
  1 GB weight. The `k`-th draft's logits are only needed *after* the verify
  starts, so at k ≥ 2 one 1 GB read can be saved (4.6 ms, ~4 %). No effect at
  k=1, where the draft's logits are needed to build the verify batch.

---

## 8. What I could not verify, and why

1. **The size of the rejection-sampling accept-rate gain (§3.4).** It needs
   `Σ min(p̃, q̃)` over the top-20 support for real rows. Both logit vectors are
   already on the host in `speculative_step`; I could not run it (no GPU). This
   is the single highest-value measurement outstanding, and it decides whether
   the ceiling is 1.32× or 1.46×.
2. **The head's top-2/top-3 coverage (§5.2).** Decides tree drafting. Same
   measurement as (1), different statistic — histogram the rank of the trunk's
   argmax in the head's logits.
3. **Every current-build number.** `F`, `Δ`, `D`, `S` on the current build are
   extrapolated, not measured (§1). In particular `Δ` is assumed unchanged at
   7.1 ms because the QSA rewrites did not touch the MoE or DeltaNet; if the
   rewrites changed the MoE's occupancy profile, `Δ` could be anything from
   5 to 11 ms, and every ratio in §4.4 moves with it. A `forward(T)` sweep at
   T = 1..8 (a prefill-shaped call does it) settles it in one run.
4. **Whether `mtp_ref.py` and `mtp.rs` share a wiring error.** `mtpcheck` is
   23/23 but both sides share the wiring (`docs/MTP.md` §11.4). The only
   independent evidence is the accept length agreeing with a teacher-forced
   reference, which is weak. A genuinely independent check would be to run
   vLLM's `Qwen3.5`/`Qwen4Exp` MTP path on this checkpoint and compare its
   accept length on the same prompt — `docs/BENCH.md` records that vLLM 0.34.0
   does not yet map this checkpoint's architecture, so that is blocked.
5. **The B=32 MoE discrepancy (§6.1).** An independent-routing expert model
   predicts 185 ms of MoE in a 174.91 ms step. Unresolved; it decides the
   batch break-even.
6. **Whether the QSA indexer shares its pooled-key load across rows of one
   stream (§6.4).** Would decide whether long context is a better regime for MTP.
7. **The 85–90 % DeepSeek-V3 figure's sampling regime.** The report does not say
   whether it is greedy or sampled; I have assumed sampled. If it is greedy, our
   0.625 is a much bigger gap than §3.1 suggests and there is an unexplained
   0.25 of accept length somewhere.

---

## 9. Sources actually read

**vLLM (`vllm-project/vllm`, `main`)**
```
vllm/third_party/flash_linear_attention/ops/fused_gdn_decode_post_conv_mtp.py
vllm/v1/attention/backends/gdn_attn.py
vllm/model_executor/layers/mamba/ops/causal_conv1d.py
vllm/model_executor/layers/mamba/mamba_utils.py
vllm/model_executor/layers/mamba/abstract.py
vllm/v1/worker/gpu/model_states/mamba_hybrid.py
vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py
vllm/v1/worker/gpu/spec_decode/mtp/speculator.py
vllm/config/speculative.py
docs/features/speculative_decoding/dynamic_speculative_decoding.md
docs/features/speculative_decoding/acceptance_metrics.md
docs/features/speculative_decoding/fly.md
tests/v1/e2e/spec_decode/acceptance_rates/mtp_other/test_mtp.py
tests/v1/e2e/spec_decode/acceptance_rates/utils.py
tests/v1/e2e/spec_decode/utils.py
```

**SGLang**
```
https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B      (accept length 3.30–3.49, benchmark command, repetitive-output caveat)
https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3-Next.md
https://docs.sglang.io/docs/advanced_features/speculative_decoding.md  (topk / num_draft_tokens / stochastic verification requires topk=1)
```

**Papers**
```
DeepSeek-V3 Technical Report, arXiv 2412.19437 §5.4.3 — MTP acceptance rate 85–90 %, 1.8× TPS
MagicDec, arXiv 2408.11049 — speculative decoding at large batch and long context
EAGLE-2, arXiv 2406.16858 — dynamic draft trees
SpecInfer, arXiv 2305.09781 — tree-based speculative inference and verification
Sequoia, arXiv 2402.12374 — hardware-aware tree optimisation
TurboSpec, arXiv 2406.14066 — closed-loop speculation control for goodput
FLy, arXiv 2511.22972 — lossy deferred verification (validated with MTP; 1.04–1.12× over standard SD at K=3)
```

**Checkpoint**
```
https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/generation_config.json
https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json
```

**Local**
```
crates/tenyak-engine/src/mtp.rs, crates/tenyak-engine/src/forward.rs,
crates/tenyak-engine/src/state.rs, crates/tenyak-engine/src/bin/mtpspeed.rs,
kernels/tenyak_gdn.cu, crates/tenyak-model/src/config.rs,
crates/tenyak-serve/src/api.rs, docs/BENCH.md, docs/MTP.md,
git log / git merge-base for the staleness argument in §1
```

---

## 10. The one-paragraph conclusion

MTP on `Qwen4-35B-A3B` at batch size 1 is worth **1.3–1.5×**, not the 2–3× the
reference engines report, and the difference is structural: an extra verify row
here costs 7.1 ms of MoE expert reads — 9 % of the forward it was measured
against, 16 % of the current one — where on a dense model it is nearly free.
The head itself is fine: α₁ = 0.625 is clean and matches an independent
teacher-forced reference, and vLLM's own greedy MTP reference on real text
(Gemma-4, k=2, 2.28 tokens/step) is only ~30 % better than ours. The reason MTP
does not pay today is the rollback replay, which is a whole trunk forward per
rejection and which vLLM avoids entirely with a per-row state cache and a
conv-window shift — a mechanism this report documents down to the kernel lines.
Delete the replay and MTP becomes a 1.32× win at k=1 and pays for any α₁ above
0.23; add rejection sampling at the checkpoint's default temperature and it
approaches 1.46× while also fixing a distribution-shift bug. Beyond that the
ceiling is set by the head, and the head is not ours to change. Meanwhile the
DeltaNet decode stage — 13.9 ms against a 0.5 ms floor on a 44.86 ms step — is a
larger and more certain win than any of this.
