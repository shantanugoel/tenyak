# Are the published MTP speedups on Qwen4-35B-A3B real, and why do they not transfer?

Research report. **No GPU work, no engine code changed.** Every number below is
either (a) quoted from a primary source with its URL, (b) quoted from our own
`docs/BENCH.md` / `docs/MTP.md` / the task's measurement table, or (c) derived
arithmetically from (a)/(b) with the derivation shown.

Read §0 first. The short answer is that **nobody is getting a 2–3× wall-clock
speedup from MTP on this model family on real text**, and the two claims that
look like they do are (i) a tokens/step number measured on random token ids and
(ii) an absolute-throughput number with no baseline. The one 2.2–2.4× that
exists on our exact box is on a **dense** model.

---

## 0. Verdict

**1. The published numbers are not wrong. They are mostly not speedups.**

Of the eleven credible MTP claims I found for this model family (§1), only
**five** are wall-clock speedups, and their values are:

| claim | model | conditions | speedup |
|---|---|---|---|
| Unsloth / llama.cpp | Qwen4-35B-A3B Q4 | **GB10 (our box)**, greedy, real prose, n-max 1 | **1.20×** |
| Unsloth / llama.cpp | Qwen4-35B-A3B Q4 | **GB10 (our box)**, greedy, real prose, n-max 3 | **1.05×** |
| Unsloth / llama.cpp | Qwen4-35B-A3B Q4 | RTX 5090 / M5 Max, greedy, code, n-max 3 | 1.27–1.30× |
| Qwen team / llama.cpp | Qwen4-35B-A3B Q4_K_M | Apple M5, 3 draft tokens | **1.22×** |
| SPEED-Bench (NVIDIA) | Qwen3-Next-80B-A3B | 8×B200, **BS=32**, 11 real domains, temp 0 | **1.20×** |

Unsloth's own summary sentence is *"We found MTP to allow 1.3x faster
decoding"*, and their recommendation is *"Draft depth 2 is the recommended
default… Depth 3 and 4 were slower than depth 2."*

The 2.2–2.4× figures that circulate come from a **dense 27B Qwen on a DGX
Spark** (zolotukhin.ai, llama.cpp PR 22673) — the regime where the marginal
verify row is nearly free. The 1.69–1.87× figures come from SGLang's
Qwen3-Next PRs, measured at **TP=4 on 4× H100** with `sglang.test.send_one`
(one short prompt) on an 80B model.

**2. Our accept length is *already* the published real-text number for this
checkpoint. The head is not the problem, and neither is the acceptance rule.**

vLLM's day-0 blog reports, for **this exact checkpoint**, on **real SPEED-Bench
prompts**, at **batch 1**, with **rejection sampling at temperature 1.0**:
*"MTP proposes 3 tokens per step; at 1 request, 2.25 tokens are accepted per
step on average"*, with P50 TPOT 1.91 ms and *"the main model verifies 4
positions and the MTP layer drafts 3 tokens in about 4 ms"*.

Those three numbers pin the metric down. `2.25 × 1.91 ms = 4.30 ms`, which
matches the blog's "about 4 ms"; the alternative reading ("2.25 *drafts*
accepted", i.e. AL 3.25) would need a 6.21 ms step and contradicts it. So
**vLLM's real-text AL at DL=3 on this checkpoint is 2.25**, i.e.
`α₁ + α₁α₂ + α₁α₂α₃ = 1.25`. Inverting that with the decay shape that
Qwen3-Next's *measured* per-position rates exhibit (C17: 0.873 / 0.778 / 0.675,
so `α₂/α₁ = 0.891`, `α₃/α₂ = 0.868`) gives

```
α₁ ≈ 0.654      α₂ ≈ 0.582      α₃ ≈ 0.567        (sum 1.250, AL 2.250)
```

**Our greedy-match α₁ = 0.684 is 1.8 % *above* that.** vLLM uses rejection
sampling at temperature 1.0 and gets α₁ ≈ 0.65; we use exact greedy match and
get 0.684. **The acceptance rule is therefore *not* the explanation** — my first
pass through the evidence suggested it was, and the step-time cross-check
refuted it. There is nothing to win there.

**3. So the entire gap is: they quote tokens/step at DL=3, we measure at DL=1;
they quote tokens/step, not speedup; and our step cost grows too fast with
depth.**

Our `t_sd/t_ar` at k=1 is **1.84** — *better* than NVIDIA's own 2.34 for
Qwen3-Next MTP at BS=32 on 8× B200 (§2). What kills us is depth: 1.84 → 2.73 →
3.16 → 3.47, while the accept length does not grow. That is (a) the rollback
replay (a whole trunk forward per rejection) and (b) Δ = 7.7 ms per extra verify
row = 17.8 % of a 43.22 ms forward, in MoE expert reads.

**4. No acceptance bug found in our loop** — but there is one *unexplained
shortfall* at k ≥ 2 that is worth chasing (§0.5, §4.5). The three things
`mtpcheck` does not cover are in §4.5; the one wiring question still open is the
`pre_fc_norm_hidden` reduction (§4.6).

**5. There is a real, unexplained 24–34 % shortfall in our depth-≥2 accept
length.**

If our head decayed like Qwen3-Next's does, our measured α₁ = 0.684 would give
accept lengths of **1.101 / 1.321 / 1.423** at k = 2 / 3 / 4. We measure
**0.833 / 0.939 / 0.939** — short by 24 %, 29 %, 34 %, and growing with depth.
At ~30 steps the SE on accept length is ≈ 0.09, so the k=2 gap is ~3 SE: not
noise. **The recursion path (`mtp_draft`'s `i ≥ 1` branch, where the head runs on
its own `multi_hidden`) is the one code path in `mtp.rs` that no check exercises
at all.** That is where I would look, and a 512-token re-measurement is needed
before believing either the shortfall or its cause (§6.1).

**6. The honest ceiling on this box is ~1.10–1.25×, and it requires deleting the
rollback replay *and* amortising the head sync.** Not 2–3×. Arithmetic in §5.2.
Even at vLLM's own measured accept length for this checkpoint, and even with
every fix we control, a marginal verify row costs 17.8 % of a forward and that
is irreducible.

---

## 1. Every published claim, with its conditions

"AL" = acceptance length = tokens advanced per verification step *including* the
free target token. "ARᵢ" = conditional acceptance rate at draft position *i*.
SPEED-Bench's definition: `AL = 1 + Σᵢ Π_{j≤i} AR_j`.

| # | source | model | hardware | batch | prompt distribution | sampling | metric | value |
|---|---|---|---|---|---|---|---|---|
| **C1** | [SGLang cookbook, Qwen4-35B-A3B §2.7](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B) | Qwen4-35B-A3B **NVFP4** | RTX PRO 6000 96 GB / RTX 5090 32 GB, TP1 | **1** | **`--dataset-name random-ids --tokenize-prompt --random-input-len 8192 --random-output-len 1024 --random-range-ratio 1 --num-prompts 10 --max-concurrency 1 --seed 42`** | not stated | **AL (tokens/step)**, from cumulative server counters *including warmup* | **3.49 / 3.37 / 3.30** |
| C2 | same page | same | same | 1 | same random-ids | same | wall clock | 204.17 / 199.75 / 248.74 tok/s end-to-end; 400.91 / 381.53 median decode |
| C3 | same page §2.5 | Qwen4-35B-A3B NVFP4 + **DFlash2** (not MTP) | RTX PRO 6000 | 1 / 8 / 32 | ShareGPT, temp 0.6 | temp 0.6 | tok/s | 320.3 / 1167.8 / 1757.2 |
| **C4** | [vLLM day-0 blog, 2026-12-04](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b) | Qwen4-35B-A3B **FP8** | **1× B300**, NVFP4 KV, FP8 indexer | **1** and 4 | **SPEED-Bench qualitative** (real text) | **temp 1.0, top-p 0.95, top-k 20** | tok/s, P50 TPOT, **AL (tokens/step)** — see §2.1 for why the metric is AL | 514 tok/s @c=1, TPOT **1.91 ms**; **AL 2.25** @c=1 |
| C5 | same blog | same | — | — | — | — | architecture statement | *"One MTP layer, trained for multiple steps, proposes 3 draft tokens per decode step for the main model to verify."* |
| C6 | same blog | same | B300 | 1 | — | — | step time | *"the main model verifies 4 positions and the MTP layer drafts 3 tokens in about 4 ms"* |
| C7 | [HF blog, Qwen team, 2026-12-04](https://huggingface.co/blog/qwen4) | Qwen4-35B-A3B **BF16** | 1× H200 141 GB | 1 and 64 | not stated | not stated | tok/s — **absolute, no baseline given** | vLLM ~330 tok/s @1, ~2660 @64; SGLang ~260 @1, ~2180 @64 |
| **C8** | same blog | Qwen4-35B-A3B **Q4_K_M GGUF** | Apple M5 | 1 | not stated | not stated | **wall-clock speedup** | **+22 %** (1.22×) with 3 draft tokens, llama.cpp |
| C9 | [Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) | — | — | — | — | — | **no MTP speed claim at all** | *"MTP: 1 layer, trained with multi-steps"*; *"35B with 3B activated, plus 20B n-gram embedding and 2B MTP"* |
| **C10** | [Unsloth Qwen4 docs](https://unsloth.ai/docs/models/qwen4) | Qwen4-35B-A3B **UD-Q4_K_XL** | **"RTX Spark (128 GB)" = DGX Spark = GB10, our box**; also RTX 5090, M5 Max, A100 | 1 | **code / prose, split** | **greedy**, thinking off | **wall-clock tok/s** | Spark 62.8 base → **81.3 (1.29×)** n-max1 code, **75.1 (1.20×)** n-max1 prose, **84.9 (1.35×)** n-max3 code, **65.8 (1.05×)** n-max3 prose |
| C11 | same page | same | — | 1 | not stated | **not stated** (their MTP command leaves `--temp 1.0 --top-p 0.95 --top-k 20` in place) | acceptance rate | **0.89 @ n-max 1, 0.68 @ 2, 0.48–0.51 @ 3** |
| C12 | same page | same | — | — | — | — | recommendation | *"Draft depth 2 is the recommended default… Depth 3 and 4 were slower than depth 2."* |
| **C13** | [SPEED-Bench, arXiv 2604.09557](https://arxiv.org/html/2604.09557v1), Table 1 | **Qwen3-Next-80B-A3B**, native MTP | **8× B200**, SGLang, TP8 | **32** | **real, 11 semantic domains** | **temp 0** | AL **and** wall-clock speedup | **AL 2.81, speedup 1.20×** |
| C14 | same | same | same | 32 | same | temp 1 | AL, speedup | AL 2.68, 1.18× |
| C15 | same (per domain, temp 0) | same | same | 32 | Coding 3.34 … Roleplay 2.09, **Writing 2.46** | temp 0 | AL | 2.09 – 3.34 |
| C16 | [SGLang PR #10233](https://github.com/sgl-project/sglang/pull/10233), [#10335](https://github.com/sgl-project/sglang/pull/10335) | Qwen3-Next-80B-A3B | **4× H100, TP4** | **1** | **`sglang.test.send_one` — one short prompt** | not stated | tok/s + AL | 180.2 → **304.6 (1.69×)** AL 3.32; → **336.8 (1.87×)** AL 3.41 |
| **C17** | [`inference-optimization/Qwen3-Next-80B-A3B-Instruct-GSM8K-MTP-finetuned`](https://huggingface.co/inference-optimization/Qwen3-Next-80B-A3B-Instruct-GSM8K-MTP-finetuned) | **Qwen3-Next-80B-A3B, base (unmodified) MTP head** | vLLM TP4 | — | `RedHatAI/speculator_benchmarks:math_reasoning.jsonl` | temp 0.6, top-p 0.95 | **per-position conditional AR** | **Pos0 0.873, Pos1 0.778, Pos2 0.675**; mean accepted tokens 2.01 |
| **C18** | [Red Lite dev45](https://redlite.alfonsodaniello.it/docs/REDLITE_DEV45_MTP.html) | Qwen3-Next-80B-A3B IQ2/IQ3 GGUF | Apple M4 Max 48 GB | **1** | **6 real prompts** | **greedy, exact match — same rule as ours** | tok/s + acceptance | **+8.5 % … +30 %**; acceptance **0.578 – 0.841** (mean 0.735) |
| **C19** | [zolotukhin.ai](https://zolotukhin.ai/blog/2026-05-08-why-mtp-heads-are-the-speculative-decode-draft-qwen3-a3b-deserves/) / llama.cpp PR 22673 | **Qwen3 27B — DENSE**, Q8 | **DGX Spark (GB10)** | 1 | 9 prompt categories | not stated | tok/s | 7.0 → **15.7 (2.24×)** γ=2 acc 0.83; **16.8 (2.40×)** γ=3 acc 0.72 |
| C20 | [OpenZeka](https://whitepapers.openzeka.com/llm-inference-benchmarks/qwen4-35b-a3b/1x-dgx-spark/fp16-sglang-tp1-spec3/) | Qwen4-35B-A3B BF16 | **1× DGX Spark** | 1…8 | not stated | not stated | tok/s — **absolute, no baseline** | 25.89 tok/s @ c=1 with MTP k=3 |
| C21 | [Qwen3-Next model card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) | Qwen3-Next-80B-A3B | — | — | — | — | caveat | *"The efficiency or throughput improvement depends highly on the implementation."* |
| C22 | [Alibaba Cloud Qwen3-Next blog](https://www.alibabacloud.com/blog/602580) | Qwen3-Next | — | — | — | — | **qualitative only** | *"yields an MTP module with a high acceptance rate for Speculative Decoding"* — **no number** |
| C23 | DeepSeek-V3 Technical Report §5.4.3 (arXiv 2412.19437) | DeepSeek-V3 | — | — | their eval | not stated | 1.8× TPS; *"acceptance rate of the second token prediction ranges between 85 % and 90 %"* | — |

**Note on C9 and C22.** Neither the Qwen4-35B-A3B model card nor the Qwen3-Next
architecture blog states an MTP speedup figure. The model card lists MTP as an
architecture feature only. There is no "Qwen3-Next paper" with MTP numbers —
the Alibaba Cloud blog post is the primary source and it is deliberately
qualitative. **The 2–3× figure attributed to "the model card and various
engines" does not exist in the model card.**

---

## 2. The one number that reconciles everything: `tokens/step` is not speedup

SPEED-Bench defines the identity explicitly:

```
speedup = AL · t_ar / t_sd        ⇒        t_sd / t_ar = AL / speedup
```

`AL` is a property of the **head and the text**. `t_sd/t_ar` is a property of the
**target architecture and the batch size**. Every published claim is one or the
other, and they get conflated. Inverting the identity over SPEED-Bench Table 1
(temp 0, BS=32, DL=3) gives the cost of a speculative step relative to a plain
decode step, per target:

| target | drafter | AL | speedup | **t_sd / t_ar** |
|---|---|---|---|---|
| Llama 3.3 70B | EAGLE3 | 2.44 | 1.90× | **1.28** |
| Llama 3.3 70B | Vanilla 1B | 2.44 | 1.60× | 1.53 |
| Qwen3 235B | EAGLE3 | 2.22 | 1.33× | 1.67 |
| GPT-OSS 120B | EAGLE3 | 2.25 | 1.34× | 1.68 |
| DeepSeek R1 | **MTP** | 2.55 | 1.45× | 1.76 |
| Qwen3 235B | Vanilla 0.6B | 2.43 | 1.17× | 2.08 |
| **Qwen3-Next** | EAGLE3 | 2.36 | 1.06× | **2.23** |
| **Qwen3-Next** | **MTP** | 2.81 | 1.20× | **2.34** |

**Qwen3-Next is the most expensive target in the whole table, and the drafter
does not matter** — MTP (2.34) and EAGLE3 (2.23) land in the same place on the
same target. So a speculative step on this architecture costs ~2.2–2.3 plain
decode steps even on 8× B200 at batch 32. With the best AL in the table (2.81)
that is 1.20×, and that is the *ceiling* the architecture allows at that batch
size.

**Our engine, same quantity, from the task's table** (baseline `F` = 43.22 ms):

| k | ms/token | AL (= 1 + accept len) | step = ms/token × AL | **t_sd / t_ar** |
|---|---|---|---|---|
| 1 | 47.19 | 1.684 | 79.5 ms | **1.84** |
| 2 | 64.28 | 1.833 | 117.8 ms | 2.73 |
| 3 | 70.47 | 1.939 | 136.6 ms | 3.16 |
| 4 | 77.39 | 1.939 | 150.1 ms | 3.47 |

**At k=1 our step overhead (1.84) is *better* than the published Qwen3-Next
figure (2.34).** So the claim "our verify is unusually expensive" is not
supported — our speculative step is cheaper relative to a decode step than
NVIDIA's own measurement on the sibling model. **Our problem is that the ratio
grows with depth while AL does not.**

### 2.1 vLLM's 2.25 is AL, not accepted drafts — and it pins down this checkpoint's real-text accept length

The vLLM day-0 blog gives three numbers for one configuration (Qwen4-35B-A3B
**FP8**, 1× B300, batch 1, SPEED-Bench qualitative prompts, temperature 1.0 /
top-p 0.95 / top-k 20, MTP-3):

* 514 output tok/s, P50 TPOT **1.91 ms**
* *"at 1 request, 2.25 tokens are accepted per step on average"*
* *"the main model verifies 4 positions and the MTP layer drafts 3 tokens in
  about 4 ms"*

`TPOT = step / AL`, so `step = AL × 1.91 ms`. Only one reading of "2.25 tokens
are accepted per step" is consistent with the blog's own "about 4 ms":

| reading | AL | implied step | vs "about 4 ms" |
|---|---|---|---|
| 2.25 = tokens advanced per step **including** the free target token | 2.25 | **4.30 ms** | **consistent** |
| 2.25 = accepted *drafts* (⇒ AL 3.25) | 3.25 | 6.21 ms | inconsistent (55 % over) |

So **vLLM's real-text AL at DL=3 on this exact checkpoint is 2.25**, i.e.
`α₁ + α₁α₂ + α₁α₂α₃ = 1.25`. Inverting with Qwen3-Next's measured decay shape
(C17, `α₂/α₁ = 0.891`, `α₃/α₂ = 0.868`):

```
α₁ ≈ 0.654      α₂ ≈ 0.582      α₃ ≈ 0.567        sum 1.250   AL@DL3 2.250
```

**That implies AL@DL=1 of 1.654. We measure 1.684.** Our head, on our text, with
the strictest possible acceptance rule, is **1.8 % better** than vLLM's own
number for the same checkpoint on real text with rejection sampling at
temperature 1.0. The head is not the problem, and neither is our acceptance
rule.

And the AL comparison, at *matched depth*: at DL=1, `AL = 1 + α₁`.

| source | head | text | rule | AL @ DL=1 |
|---|---|---|---|---|
| ours | Qwen4-35B-A3B | Paul Graham essays, 16k | greedy match | **1.684** |
| C18 Red Lite | Qwen3-Next | 6 real prompts | greedy match (same rule) | 1.578 – 1.841, mean 1.735 |
| C17 | Qwen3-Next base head | math reasoning | temp 0.6 | 1.873 |
| C15 implied | Qwen3-Next | SPEED-Bench *Writing* (AL 2.46 @ DL3 ⇒ α₁ ≈ 0.75–0.78) | temp 0 | ≈ 1.76 |

**At matched depth, matched rule and matched prompt class, our accept length is
within 3–10 % of the published real-text numbers.** The "3.49 vs 1.684" gap is
three separate things stacked:

1. **depth** — SGLang drafts 3 (+1 free), we measure 1;
2. **prompt** — random token ids vs prose (§3.1);
3. **metric** — tokens/step is not speedup (§2, above).

---

## 3. The seven candidate explanations, tested against the evidence

### 3.1 "They used a synthetic prompt where the model is repetitive" — **CONFIRMED for the headline number, and it is the only claim it applies to**

C1 is unambiguous. SGLang's own page states the command and then warns:

> *"The synthetic prompts often produced repetitive output, which can affect
> speculative decoding speed."*

and adds a second caveat about the metric itself:

> *"Accept length is the stock SGLang benchmark's `Accept length` field… It uses
> the server's cumulative reported counters, **which can include warmup**."*

and the benchmark also ran *"its default 32-output-token warmup before timing"*.
We reproduce the failure exactly: on random token ids our own binary reports
k=3 at 26.60 ms/token, **1.641×**, accept length 2.474; on prose it reports
0.613×. **This explanation fully accounts for C1 and for nothing else.**

It does **not** account for C4 (vLLM, SPEED-Bench qualitative prompts, real
text), C10 (Unsloth, real code/prose), C13 (SPEED-Bench, 11 real domains), C16
(one short real prompt), C18 (6 real prompts) or C19 (9 real prompt
categories). All of those use real text.

### 3.2 "They measured on a dense model where per-row verify cost is small" — **CONFIRMED, and it is the only source of a >2× number on our box**

C19 is the only 2.2–2.4× figure, and it is on a **dense 27B Qwen at Q8 on a DGX
Spark** — our exact box, different model class. The author's own explanation is
the same one we derive:

> *"On the 27B dense Qwen checkpoint at Q8 the verifier reads about 27 GB of
> weights per step and the head reads roughly 0.43 GB, putting `c` near 0.016… On
> Qwen3-Next-80B-A3B with one MTP layer the same arithmetic puts active `c` near
> 0.13, four times better than the 0.8B-draft case."*

and, on the MoE targets:

> *"On Qwen3.6 35B-A3B and Qwen3-Next-80B-A3B the cross-family draft is still
> expected to lose because the MoE pulls verifier active weights down to 3 GB
> and the draft cost ratio cannot follow."*

This is exactly our Δ = 7.1 ms/row = 16 % of a forward. On the dense 27B a
marginal row is a few percent of a forward, so `t_sd/t_ar` stays near 1.3 and
AL 2.8 becomes 2.2×.

**But note the refinement §2 forces:** the dense/MoE distinction is *not* the
whole story, because SPEED-Bench measures `t_sd/t_ar = 2.34` for Qwen3-Next on
8× B200 at BS=32. On this architecture the step is expensive for a
well-optimised production engine too. Our 1.84 at k=1 is *better* than that.

### 3.3 "They measured at high batch size where the verify amortises" — **PARTLY CONFIRMED, and it cuts the other way**

C13 is BS=32 — and it yields **1.20×**, not 2–3×. C7's 64-concurrency throughput
numbers are absolute, with no baseline, so no speedup can be derived from them.

The MoE-saturation argument explains *why* BS=32 helps: 32 streams × 4 verify
rows = 128 rows × 8 experts ≈ 1024 expert-slots against 256 experts, so nearly
every expert is loaded anyway and the marginal row is close to free. Our
`docs/RESEARCH-MTP.md` §6.1 measured the opposite regime: `F(B) = 46.9 + 4.0·B`
ms/step at 1k context, so the marginal row at B=32 is 73 % of the average row —
almost nothing left to amortise. That is the batch-1 unsaturated regime.

**So this explanation is real but it does not rescue us:** even fully saturated,
NVIDIA measures 1.20× on this architecture. Batch is not where a 2× lives.

### 3.4 "They used a much better MTP head" — **RULED OUT**

Every claim above is the *shipped* head:
`mtp.*`, 1 layer, 858.6 M params, "trained with multi-steps" (model card, C9).
C17 is explicit: it publishes the **base (original)** Qwen3-Next MTP head's
per-position ARs — 0.873 / 0.778 / 0.675 — as the *baseline* it improves on.
vLLM's recipe uses `method: "mtp"` with no external draft model. SGLang's
`NEXTN` uses the in-checkpoint head. llama.cpp loads `nextn.*` from the same
GGUF. Nobody is using a better head.

(C17's *finetuned* head, 0.934 / 0.891 / 0.838, is a different artefact and is
not what any of the speed claims use. It is, however, a useful existence proof:
+22.5 % mean accepted tokens from one epoch of GSM8K fine-tuning. That is a
route we cannot take — we do not train — but it tells us the head has headroom.)

### 3.5 "They measured tokens/step and called it speedup" — **CONFIRMED for C1, C4, C11, C16; the honest sources do not make this mistake**

C1, C4, C11 and C16 all report accept length / accepted-drafts-per-step. C4 is
the clearest: vLLM states 514 tok/s, TPOT 1.91 ms, and "2.25 tokens are accepted
per step" — **and never states a baseline.** The blog's architecture line (C5,
"proposes 3 draft tokens per decode step") is a description of the mechanism, not
a performance claim. Nobody at vLLM or SGLang claims a speedup for this
checkpoint; the 2–3× is a reader's inference from a tokens/step number.

The sources that *do* measure wall clock (C8, C10, C13, C18, C19) all land in
**1.05–1.35×** on this model family, except C19's dense 27B.

### 3.6 "They used rejection sampling rather than greedy match" — **RULED OUT as the explanation (it is still a correctness bug)**

Our loop (`mtp.rs:960-967` and `argmax` at `mtp.rs:339-347`) drafts with
`argmax(head logits)` and verifies with `argmax(trunk logits)` — exact greedy
speculative decoding, whose accept rate *is* the top-1 agreement rate. vLLM's
rejection sampler tests `target_logprob > log(u) + draft_logprob`, i.e.
`u < p(x)/q(x)`, whose accept rate is `Σ min(p̃, q̃) = 1 − TV(p̃, q̃)` over the
**top-k-20 / top-p-0.95-truncated, temperature-1.0** distributions. The vLLM
blog says so in as many words:

> *"Qwen4 samples with top-k 20 and top-p 0.95, and MTP verification must apply
> both masks exactly before rejection sampling."*

llama.cpp's rule is selected by the target temperature
(`server-context.cpp:596-598`):

```cpp
bool use_spec_rejection() const {
    return task && task->params.sampling.temp > 0.0f;
}
```

with `temp == 0` → `common_sampler_sample_and_accept_n` (exact match, identical
to ours) and `temp > 0` → `common_sampler_sample_and_accept_n_rejection` with
the draft's top-10 distribution as `q`.

**The two rules are genuinely different quantities, and on high-entropy prose
they can differ a lot** — two distributions can disagree on the argmax and still
have TV = 0.05. So this looked like the explanation. It is not, for two
independent reasons:

1. **vLLM uses rejection sampling on this checkpoint and still gets α₁ ≈ 0.654**
   (§2.1). We use greedy match and get 0.684. The stricter rule is not costing
   us anything measurable.
2. **SPEED-Bench measures both regimes on the same target**: AL 2.81 at
   temperature 0 vs 2.68 at temperature 1. Rejection sampling is ~5 % *worse*,
   not better.

The remaining published accept numbers are consistent with ours, not above it:

* **C18 (Red Lite, greedy exact match — our rule — Qwen3-Next, 6 real prompts):
  0.578–0.841, mean 0.735.** Our 0.684 sits inside that range, between its
  Italian short story (0.578) and its transformer explanation (0.716).
* **C17 (Qwen3-Next base head, math reasoning, temp 0.6): 0.873.** A larger
  model on a much lower-entropy domain.
* **C11 (Unsloth, this checkpoint): 0.89 at n-max 1.** Their speed table is
  labelled *greedy*, but their MTP example command leaves
  `--temp 1.0 --top-p 0.95 --top-k 20` in place, so the acceptance sentence
  cannot be assumed to come from the greedy run; and llama.cpp's MTP draft
  sampler is `top_k = 10` with the target's temperature applied only in
  rejection mode, so it is a different drafter from ours as well. **This is the
  one number I cannot reconcile with anything, and I do not think it is
  comparable to our 0.684.**

**It is still a correctness bug.**
`crates/tenyak-serve/src/api.rs:48-51` deliberately defaults to the checkpoint's
`generation_config.json` (`do_sample: true, temperature: 1.0, top_k: 20,
top_p: 0.95`). On that path our speculative loop emits the **greedy** token
where the sampler would emit a temperature-1.0 top-k-20 sample — a distribution
shift, independent of speed. (Already flagged as `docs/RESEARCH-MTP.md` §7.2;
re-confirmed from source.) Fix it for correctness; do not expect it to pay.

### 3.7 "Our implementation has a bug that depresses acceptance" — **NOT SUPPORTED, with three specific gaps named in §4**

The evidence against a bug:

* α₁ is measured from a head row that is written by `mtp_sync` from **true trunk
  hidden states**, never from the head's own output — so it is uncontaminated
  (`mtp_draft`, `written == p + 1` branch). ✓
* It agrees with an independent PyTorch reference: `head_agreement.py` gives
  76.6 % top-1 agreement on tokens 0–47 and 61.7 % on tokens 1008–1055.
  0.684 sits inside that band.
* It agrees with the only published greedy measurement of a sibling head
  (C18: 0.578–0.841).
* It is **flat in context**: 0.662 at 512 tokens (one `mtp_sync` chunk) vs 0.675
  at 16,384 (eight chunks). That rules out a bug in the chunked KV fill, in the
  cross-chunk indexer tail bookkeeping, and in the QSA top-512-block selection
  (which only activates above ~2k tokens).

**But one thing is not explained, and it is at depth ≥ 2.** If our head decayed
like Qwen3-Next's does (`α₂/α₁ = 0.891`, `α₃/α₂ = 0.868`, from C17's measured
per-position rates), our α₁ = 0.684 would give accept lengths of
**1.101 / 1.321 / 1.423** at k = 2 / 3 / 4. We measure **0.833 / 0.939 / 0.939** —
short by 24 %, 29 %, 34 %, and growing. At ~30 steps the SE on accept length is
≈ 0.09, so the k=2 gap is ~3 SE. That is not noise, and it is not the head (the
head's α₁ is fine). **The recursion path is the only code path in `mtp.rs` that
no check exercises** (§4.5.1), so a defect there would be invisible to
`mtpcheck`, to `mtp_ref.py`, and to every number in `docs/MTP.md` §11.2.

The gaps that remain are in §4.5 and §4.6.

---

## 4. Implementation audit of `crates/tenyak-engine/src/mtp.rs`

I read `mtp.rs` (1064 lines), `forward.rs` (the trunk forward, `last_rows`,
`forward_with_images`' row selection, `qsa_block`/`moe_block` signatures),
`bin/mtpspeed.rs`, `tools/oracle/mtp_dump.py`, and llama.cpp's
`common/speculative.cpp` + `tools/server/server-context.cpp` for cross-checks.

### 4.1 Off-by-one in the verify rows — **none**

`toks = [token, drafts…]` covers positions `[l, l+k]`. `forward_with_images`
returns the last `logits_rows = kmax+1` rows, so `logits[i*v..(i+1)*v]` is
position `l+i`, predicting `l+i+1`. `drafts[i]` is the head's prediction for
`l+i+1` (head row `p` consumes `(hidden_p, token_{p+1})` and predicts `p+2`, so
head row `l-1+i` ≡ trunk position `l+i`). ✓ The "one position ahead" contract
holds exactly.

### 4.2 The bonus token — **correct in both branches**

* Full accept (`accepted == k`): no rollback, `logits` has `k+1` rows, the last
  is position `l+k` predicting `l+k+1`. `out = drafts[..k] + [bonus]` = `k+1`
  tokens at `l+1 … l+k+1`; `seq_len` ends at `l+k+1`. ✓
* Partial accept: `kept = toks[..=accepted]` (`accepted+1` tokens, positions
  `l … l+accepted`); the replay's last row is position `l+accepted`, predicting
  `l+accepted+1`; the rejected draft `drafts[accepted]` sat at exactly
  `l+accepted+1` and is replaced by `bonus`. ✓
* `mtp_sync(slot, &kept, bonus)` then fills head row `l+accepted` from
  `(trunk hidden at l+accepted, token at l+accepted+1 = bonus)`, and
  `last_sample` is that row, which is the row the next step's `i=0` reuses. ✓

I traced all four `(k, accepted)` combinations.

### 4.3 Draft sampling temperature — **none (argmax), and that is the finding**

`argmax` is a plain host-side f32 argmax over bf16-rounded logits, used for both
the head and the trunk. Consistent with a greedy verify, so it is not an
*internal* inconsistency — but see §3.6: it is a distribution-shift bug against
the checkpoint's own default sampling. It is **not** a speed lever: vLLM uses
rejection sampling at temperature 1.0 on this checkpoint and still gets
α₁ ≈ 0.654, below our greedy 0.684.

### 4.4 Workspace aliasing, state, rollback — **correct**

* `mtp_layer` writes only `mtp.ws`; `moe_block`/`qsa_block` take `ws` explicitly
  and never touch `self.ws`. So `mtp_sync` reading `self.ws.hidden` (the trunk's
  pre-final-mixer hc-wide state, `forward.rs:978-988`) while calling
  `mtp_layer` is safe.
* `forward.rs:788` sets `last_rows[slot] = g.len` before the forward, and
  `mtp_draft`'s `i == 0` branch reads `self.ws.hidden + (rows-1)*hdim*2` — the
  trunk's last row. ✓
* The rollback restores `snap_buf` (taken before the verify), rewinds
  `seq_len` and `ngram_ctx`, replays `kept`, and rewinds the head's indexer
  bookkeeping with `load_snapshot(l+accepted-1)` + `rows = l+accepted`. ✓
  `mtpspeed --selftest` proves the restore is bit-exact.

### 4.5 Three things `mtpcheck` does **not** validate

`mtpcheck` runs `mtp_layer` once over `t` rows from a **fresh, empty** head
cache, at positions `0..t-1`, against goldens from `tools/oracle/mtp_dump.py`.
That is a real and strong check (23/23, including the head's internal
`attn_mixed` / `attn_block` / `mlp_mixed` / `mlp_block`, so a wrong `o_proj` or
hyper-connection cannot hide in the residual). It does **not** cover:

1. **The recursion.** The head is never run on its **own** `multi_hidden`.
   `mtp_draft`'s `i ≥ 1` path (`hidden = mtp.last_multi`) is completely
   unexercised by any check. This is exactly where a bug would live if the
   depth-≥2 numbers are wrong. I traced it and it is correct as written — the
   head's `ws.hidden` after the final `hyper_connection(mixer)` call is the
   post-combine, pre-final-mixer hc-wide state, which is the right "scheme A"
   input — but *traced*, not *tested*.
2. **The head at long context with a chunk-filled cache.** Covered indirectly by
   the ctx-512-vs-16k flatness of α₁ (§3.7), which is good evidence, but there
   is no golden for it.
3. **A shared wiring error.** `mtpcheck` compares `mtp.rs` against
   `mtp_ref.py`; both were written from the same spec. `docs/MTP.md` §11.4
   already flags this. The independent evidence is the accept length agreeing
   with the PyTorch reference and with C18 — weak but real.

### 4.6 The one wiring question still open: `pre_fc_norm_hidden`

`docs/MTP.md` §9.1 documents a genuine three-way split:

* **vLLM** (`fused_pre_fc_norms_split`) and **SGLang** (`GemmaRMSNorm(8192)`):
  **one** RMS over all `hc_count × hidden = 8192` elements. Our `mtp.rs`
  implements this.
* **llama.cpp** (`qwen4exp.cpp:642`,
  `build_norm(ggml_reshape_3d(h, n_embd, hc, n_tokens), nextn.hnorm, …, LLM_NORM_RMS)`):
  the reshape to `[2048, 4]` means `build_norm` reduces over `ne[0] = 2048` —
  **one RMS per stream**.

`docs/MTP.md` §11.4 settled this by measured accept length, in favour of the
global reading. **But look at the k=1 row of that very table:**

| k | global 8192 RMS | per-stream 2048 RMS |
|---|---|---|
| **1** | 0.662 | **0.702** |
| 2 | **1.000** | 0.890 |
| 3 | **1.254** | 0.816 |
| 4 | **1.272** | 0.849 |

**At k=1 — the depth that matters, the one that is uncontaminated by the
recursion and the one every published comparison is anchored on — the per-stream
reading was *better*, and the doc discarded it as "inside the noise of ~150
steps (SE ≈ 0.04)".** The k≥2 preference for global may be an artefact of the
recursion's error compounding in a way that flatters one reading, or of the
pollution in §4.7. And **llama.cpp — the only engine in §1 that gets a real
wall-clock win on this exact model on our exact box (C10) — uses the per-stream
reading.**

This is not a claim that the per-stream reading is right. It is a claim that
**the k=1 A/B is the one measurement that has not been done properly**, and it
is cheap: `TENYAK_MTP_HIDDEN_NORM=stream` already exists as a switch, and it
needs 512+ decode tokens at k=1 rather than 256 across a k-sweep whose deeper
rows are the under-powered ones. If per-stream lifts α₁ from 0.684 to ~0.72,
that is a free 5 % of accept length.

### 4.7 The head's KV cache is polluted with self-generated rows at k ≥ 2 — **real, confirmed against vLLM, negligible at the measured scale**

`mtp_sync` starts its fill at the head's *current* row, not at the forward's
start, with the stated reason that a draft has already written rows past `a` and
rewriting them "would corrupt its bookkeeping". So at k ≥ 2 the rows the draft
wrote from its own `multi_hidden` survive into the next round and are never
rewritten.

vLLM does the opposite, and I verified it in
`vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py`: `propose()`
copies the target's hidden states into the drafter's buffer
(`self.hidden_states[:num_tokens_padded].copy_(hidden_states)`) and then runs a
**draft prefill** over the whole padded batch before the multi-step loop. So the
drafter's KV rows for every committed position are always rebuilt from true
trunk states.

Effect at the measured scale (64 decode tokens, 16k context, ~35 steps): ~35
polluted rows out of the head's 2048-token attention budget = **1.7 %**. For a
1k+ token generation the polluted fraction of the recent window converges to
**~50 %**. Fix it before trusting any long-generation k ≥ 2 number, but it is
not the cause of the current loss (which is present at k=1, where there is no
pollution at all).

### 4.8 bf16 logit ties — **~1 %**

Both logit rows are bf16-rounded before a host-side argmax that breaks ties by
lowest index. At a 248k vocab with logits of magnitude ~20–30, one bf16 ulp is
~0.07–0.1, and top-2 gaps below that are not rare. `docs/BENCH.md` records a run
whose first divergence was exactly such a tie. Worth ~1 % of α₁; fix by keeping
the top-2 in fp32 or doing the argmax on the GPU.

### 4.9 Summary of the audit

**No acceptance bug found.** The verify rows, the bonus token, the position
bookkeeping, the rollback and the head's input wiring are all correct as
written. The findings are, in order of value:

| # | finding | severity |
|---|---|---|
| 1 | greedy verify vs the checkpoint's temp-1.0 / top-k-20 / top-p-0.95 default | **correctness bug**; not a speed lever (§3.6) |
| 2 | the k≥2 accept length falls 24–34 % short of what α₁ and Qwen3-Next's decay shape predict | **unexplained; ~3 SE at k=2, grows with depth** |
| 3 | the k=1 global-vs-per-stream `pre_fc_norm_hidden` A/B is under-powered and was decided against the k=1 evidence | open, cheap, ~5 % of α₁ |
| 4 | head KV pollution at k ≥ 2 (diverges from vLLM's draft prefill) | real; negligible now, ~50 % of window on long generations |
| 5 | bf16 logit ties | ~1 % of α₁ |
| 6 | the recursion path (`i ≥ 1`) has no test at all | coverage gap; candidate site for finding #2 |

---

## 5. What would actually pay, with the arithmetic

### 5.1 A cost model that reproduces the measured table

From the task's table (baseline `F` = 43.22 ms/token), fit
`step(k) = F + (D+Δ)·k + P(reject_k)·R + S`:

```
D + Δ = 13.7 ms      (one draft ≈ 6 ms of which the shared lm_head's 1.0 GB read
                      is 4.6 ms; one extra verify row Δ ≈ 7.7 ms = 17.8 % of F)
R     = 46.0 ms      (state restore + a replay trunk forward)
S     =  8.1 ms      (mtp_sync after the step)
P(reject_k) = 1 − Π_{j≤k} α_j  =  0.316 / 0.851 / 0.894 / 0.90
```

| k | model step | model ms/token | measured | error |
|---|---|---|---|---|
| 1 | 79.5 | 47.2 | 47.19 | +0.0 % |
| 2 | 117.9 | 64.3 | 64.28 | +0.0 % |
| 3 | 133.6 | 68.9 | 70.47 | −2.2 % |
| 4 | 148.5 | 76.6 | 77.39 | −1.0 % |

Good enough to extrapolate directions and break-evens; not to quote two decimals.
Sanity check: setting `R → 0.6` at k=1 gives 65.1 ms / 1.684 = **38.7 ms/token**,
matching the task's stated 38.4 ms/token (1.13×) for the no-replay variant.

### 5.2 The ceiling, using the *measured* accept rates for this checkpoint

Do **not** assume better accept rates than we have. §2.1 shows vLLM's own
real-text AL at DL=3 on this checkpoint is 2.25, implying
`α ≈ 0.654 / 0.582 / 0.567`. Our greedy α₁ = 0.684 with Qwen3-Next's measured
decay shape (`α₂/α₁ = 0.891`, `α₃/α₂ = 0.868`) gives `α ≈ 0.684 / 0.610 / 0.529`
and `AL = 1.684 / 2.101 / 2.321`. Both are used below; they agree to within
0.02 tokens/step.

**Case A — nothing changed except deleting the rollback replay (`R: 46.0 → 0.6`,
per-row DeltaNet + conv-window state checkpoints as in
`docs/RESEARCH-MTP.md` §4):**

| k | ARs used | AL | P(reject) | step | ms/token | speedup |
|---|---|---|---|---|---|---|
| 1 | ours 0.684 | 1.684 | 0.316 | 65.2 | 38.7 | **1.12×** |
| 2 | ours 0.684/0.610 | 2.101 | 0.583 | 79.1 | 37.6 | **1.15×** |
| 3 | ours 0.684/0.610/0.529 | 2.321 | 0.779 | 92.9 | 40.0 | **1.08×** |
| 1 | vLLM 0.654 | 1.654 | 0.346 | 65.2 | 39.4 | **1.10×** |
| 2 | vLLM 0.654/0.582 | 2.034 | 0.619 | 79.1 | 38.9 | **1.11×** |
| 3 | vLLM 0.654/0.582/0.567 | 2.250 | 0.784 | 92.9 | 41.3 | **1.05×** |

**Case B — plus amortising `mtp_sync` (`S: 8.1 → 2.0`, e.g. by folding the head
row fill into the verify launch or skipping it when the row is already written):**

| k | ARs used | step | ms/token | speedup |
|---|---|---|---|---|
| 1 | ours | 59.1 | 35.1 | **1.23×** |
| 2 | ours | 73.0 | 34.7 | **1.24×** |
| 3 | ours | 86.8 | 37.4 | **1.16×** |

**Case C — if the depth-≥2 shortfall in §0.5 is a defect and we fix it, so the
measured k≥2 accept lengths reach the shape-predicted 1.101 / 1.321:** this does
not help, because at k≥2 the step cost (`F + 2(D+Δ) + S = 78.7 ms`) is already
`1.82×` a decode step and `Δ` is irreducible. At AL 2.10 that is 1.15×; at
AL 2.32 it is 1.08×. **Fixing the depth path buys correctness of measurement,
not speed.**

**Sensitivity.** The conclusion is insensitive to the accept rate over the whole
plausible band: at α₁ = 0.80, Case A k=1 is 1.19× and k=2 is 1.30×; at α₁ = 0.65
it is 1.10× / 1.11×. **The ceiling is ~1.1–1.25×, and it needs two changes, not
one.** Rejection sampling adds nothing (§3.6).

### 5.3 The structural reason the ceiling is ~1.2× and not 2–3×

With the rollback deleted, the residual step cost at k=2 is
`F + 2(D+Δ) + S = 43.22 + 27.4 + 8.1 = 78.7 ms`, i.e. `t_sd/t_ar = 1.82`; with
`S` amortised, 1.65. For a 2× at AL 2.10 we would need `t_sd/t_ar ≤ 1.05`; at
AL 2.32, `≤ 1.16`. The best number anywhere in SPEED-Bench's table is 1.28
(Llama-3.3-70B + EAGLE3), and the *same architecture* measures 2.23–2.34. **A
marginal verify row here costs 7.7 ms of MoE expert reads — 17.8 % of a 43.22 ms
forward — and no kernel work changes that**: it is 8 fresh experts × 251.6 MB ×
40 layers = 2.0 GB of weight traffic per extra row.

Put differently: **the verify step on this architecture costs 1.65–1.82× a decode
step even after every fix we control, and NVIDIA's own measurement of the
sibling model at BS=32 on 8× B200 is 2.34×.** 1.1–1.25× is what this
architecture gives at batch 1. The only reason the dense 27B on the same box
gets 2.24–2.40× (C19) is that its marginal row is a few percent of a forward
instead of 18 %.

### 5.4 The two measurements that are still worth running

Both are host-side arithmetic on tensors `speculative_step` already has (the
head's logits from `mtp_logits_slot`, the trunk's from `forward`). Neither needs
a kernel.

1. **A 512-token accept-length sweep at k=1,2,3,4.** The current table is 64
   tokens ≈ 30 steps, so the SE on accept length is ≈ 0.09 and `α₂`/`α₃` come
   from single-digit step counts. This decides whether the 24–34 % depth
   shortfall in §0.5 is real, and it is a prerequisite for believing *any* k ≥ 2
   number in this report or in `docs/MTP.md` §11.2.
2. **A 512-token k=1 A/B of `TENYAK_MTP_HIDDEN_NORM=stream`** (§4.6). The
   existing 256-token A/B's k=1 row favoured the per-stream reading (0.702 vs
   0.662) and was discarded as noise; llama.cpp, the only engine with a real win
   on this box, uses per-stream. Worth ~5 % of α₁ if it holds, and it is a
   one-flag change.

Two lower-priority ones, for completeness: the head's top-2/top-3 coverage
(decides tree drafting; prior is bad, and at Δ = 7.7 ms/node the ROI needs
coverage ≥ 0.78 to break even), and `Σ min(p̃, q̃)` over the top-20 support — now
mainly a *correctness* check rather than a speed one, since §3.6 shows the rule
is not costing us accept length.

### 5.5 What does *not* pay

* **Tree drafting** — a node costs `Δ + ~0.7 = 8.4 ms` ≈ 19 % of a forward;
  at the measured head's flat top-3 it is negative ROI. Re-check only after
  measuring top-2 coverage.
* **Batch > 1 as a rescue** — the measured fit `F(B) = 46.9 + 4.0·B` puts the
  break-even at B ≲ 11 at α₁ = 0.625 and B ≲ 28 at α₁ = 0.80. At B=32 it is a
  loss. And SPEED-Bench shows the saturated regime is only worth 1.20× anyway.
* **Deeper drafting as configured** — k=2..4 are all losses today, and Unsloth
  independently found "Depth 3 and 4 were slower than depth 2" on this model.
  The k≥2 numbers we have are also under-powered (see §6.1).

---

## 6. What I could not verify, and why

1. **The depth-≥2 accept lengths are not measured well enough to reason about.**
   At 64 decode tokens the harness commits them in ~30 steps, so the SE on
   accept length is ≈ 0.09 and `α₂`/`α₃` come from single-digit step counts. The
   implied per-position rates from the task's table are **not monotone**
   (0.684 → 0.218 → 0.71), which is a symptom of noise, not of the head. Every
   k≥2 conclusion in this report is conditional on a 512-token re-measurement
   (§5.4.1). **Do not conclude "the depth collapses" from the current table** —
   but do note that the shortfall against the shape prediction (§0.5) is ~3 SE
   at k=2 and grows with depth, which is what a real defect would look like.
2. **The reading of vLLM's "2.25 tokens are accepted per step".** §2.1 argues it
   is AL (2.25), because that gives a 4.30 ms step matching the blog's "about
   4 ms", whereas the "2.25 accepted drafts" reading needs 6.21 ms. If I have
   this backwards, vLLM's implied α₁ for this checkpoint is ~0.90 rather than
   ~0.65, and §3.6's refutation of the acceptance-rule explanation weakens
   considerably. **This is the single most load-bearing inference in the report**
   and it rests on one rounded figure ("about 4 ms") in a blog post. A direct
   check would be to run vLLM's MTP path on this checkpoint and read its
   `spec_decode` acceptance-length counter on our own prompt — blocked today
   because vLLM does not yet map this architecture's QSA indexer on our box, and
   in any case needs a GPU we do not have.
3. **Unsloth's 0.89 at n-max 1 (C11).** The one published accept number on this
   checkpoint that I cannot reconcile with our 0.684 or with vLLM's implied
   0.654. Their speed table is labelled *greedy*, but their MTP example command
   leaves `--temp 1.0 --top-p 0.95 --top-k 20` in place, and llama.cpp's MTP
   draft sampler is `top_k = 10` with the target temperature applied only in
   rejection mode — so the drafter itself may differ. I could not determine which
   configuration produced the 0.89.
3. **Whether `pre_fc_norm_hidden` should be per-stream.** §4.6. The k=1 A/B
   favoured per-stream; k≥2 favoured global; the doc chose global. llama.cpp —
   the only engine with a real win on this box — uses per-stream. Unresolved.
4. **Which QSA indexer grouping the MTP layer was trained with.** Our head row
   for the pair `(hidden_p, token_{p+1})` sits at RoPE position `p` (matching
   `mtp_dump.py`'s `position_ids = arange(t)` and the HF/vLLM convention);
   llama.cpp places the same pair at position `p+1`
   (`common/speculative.cpp:1947`, *"pair (h_p, x_{p+1}) at MTP pos p+1"*, and
   `batch.add(dp.id_last, dp.pos0, …)` with `pending_h` at `pos0-1`). RoPE is
   relative, so attention scores are identical under a uniform shift — but the
   indexer pools **absolute** positions into 4-token blocks, so the block
   boundaries are offset by one between the two engines. Which matches training
   is unknown, and `mtpcheck` cannot settle it because the oracle shares our
   convention. I expect the effect to be small, but it is unverified.
5. **vLLM's baseline on this checkpoint.** C4 gives 514 tok/s and 1.91 ms TPOT
   with MTP-3 on, and "about 4 ms" per step, but no no-MTP number.
   **vLLM has not published a speedup for this checkpoint**, so no `t_ar` can be
   derived and §2's ratio table cannot be extended to it.
6. **SGLang's `send_one` prompt.** C16's 1.69–1.87× is at TP=4 on 4× H100 with
   one short prompt; I did not confirm the prompt's length or content. It is
   not a real-text number in any case.
7. **OpenZeka's DGX Spark no-MTP baseline** (C20 is spec-only). 25.89 tok/s at
   c=1 with MTP k=3 on our box vs our 14.2 tok/s at k=3 and 22.4 tok/s baseline
   — but their prompt and context are unstated, so this is not a comparison.
8. **Qwen3-Next has no MTP numbers in a paper.** C22 is the primary source and
   is qualitative; C21's model card explicitly defers to the implementation.
   The "Qwen3-Next paper" in the task brief does not exist as a separate
   artefact with MTP figures.

---

## 7. Sources actually read

**Primary — vendor / model**
```
https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b                     (C4, C5, C6)
https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-12-04-qwen4-35b-a3b.md  (same, raw)
https://huggingface.co/blog/qwen4                                  (C7, C8)
https://huggingface.co/Qwen/Qwen4-35B-A3B                         (C9)
https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct            (C21)
https://www.alibabacloud.com/blog/602580                           (C22)
```

**Primary — engines**
```
https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B  (C1, C2, C3)
https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3-Next     (§5.1 ShareGPT benchmark, no-MTP)
https://github.com/sgl-project/sglang/pull/10233                   (C16)
https://github.com/sgl-project/sglang/pull/10335                   (C16)
https://github.com/sgl-project/sglang/pull/55185                   (Qwen4 cookbook PR: GSM8K None vs MTP accuracy)
https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py  (draft prefill, §4.7)
local tmp/llama.cpp-checkout/common/speculative.cpp               (MTP driver, positions, draft sampler, p_min, §4.6)
local tmp/llama.cpp-checkout/tools/server/server-context.cpp      (use_spec_rejection, accept rule, per-pos stats)
local tmp/llama.cpp-checkout/src/models/qwen4exp.cpp               (graph_mtp, hnorm per-stream, §4.6)
local tmp/llama.cpp-checkout/common/sampling.cpp                  (sample_and_accept_n vs _n_rejection)
local tmp/llama.cpp-checkout/docs/speculative.md
```

**Independent measurements**
```
https://arxiv.org/html/2604.09557v1          SPEED-Bench (NVIDIA), Table 1, §2, §8.1, §8.4   (C13–C15)
https://huggingface.co/inference-optimization/Qwen3-Next-80B-A3B-Instruct-GSM8K-MTP-finetuned  (C17)
https://redlite.alfonsodaniello.it/docs/REDLITE_DEV45_MTP.html   (C18)
https://unsloth.ai/docs/models/qwen4                            (C10–C12)
https://zolotukhin.ai/blog/2026-05-08-why-mtp-heads-are-the-speculative-decode-draft-qwen3-a3b-deserves/  (C19)
https://whitepapers.openzeka.com/llm-inference-benchmarks/qwen4-35b-a3b/1x-dgx-spark/fp16-sglang-tp1-spec3/  (C20)
arXiv 2412.19437 §5.4.3                       DeepSeek-V3 MTP acceptance 85–90 %  (C23)
```

**Local**
```
crates/tenyak-engine/src/mtp.rs               (full read)
crates/tenyak-engine/src/forward.rs           (forward_with_images row selection, last_rows,
                                              final mixer / ws.hidden, qsa_block + moe_block signatures)
crates/tenyak-engine/src/bin/mtpspeed.rs      (prefill + mtp_sync + the sweep)
crates/tenyak-engine/src/bin/mtpcheck.rs      (what the oracle covers — §4.5)
tools/oracle/mtp_dump.py                      (shift, position_ids = arange(t), fresh DynamicCache)
tools/oracle/mtp_prompt.py                    (Paul Graham corpus)
docs/MTP.md, docs/RESEARCH-MTP.md, docs/BENCH.md
```

---

## 8. One-paragraph conclusion

Nobody is getting a 2–3× wall-clock speedup from MTP on Qwen4-35B-A3B on real
text. The credible published wall-clock speedups on this model family are
**1.05–1.35×**, and on our exact box (GB10) Unsloth measures 1.20× on prose at
depth 1 and 1.05× at depth 3 — a loss at depth 3, the same shape we measure.
NVIDIA's own SPEED-Bench puts the sibling Qwen3-Next MTP head at **1.20×** at
batch 32 on 8× B200 across eleven real domains. The 3.30–3.49 tokens/step figure
is SGLang's own `--dataset-name random-ids` benchmark, which the same page warns
"often produced repetitive output", and it is a tokens/step number, not a
speedup; the vLLM day-0 post's "3 draft tokens per decode step" is an
architecture sentence and its 514 tok/s has no published baseline. The only
2.2–2.4× on our box is on a **dense** 27B. So the other engines are not wrong —
they are reporting a different quantity. And here is the part that surprised me:
**our accept length is already the published real-text number for this
checkpoint.** vLLM's own day-0 figure (2.25 tokens/step at DL=3, real
SPEED-Bench prompts, batch 1, rejection sampling at temperature 1.0, with a
4.30 ms step that matches the blog's own "about 4 ms") implies α₁ ≈ 0.654; we
measure 0.684 with the strictest possible rule. The head is fine, and switching
to rejection sampling would buy nothing — it is a correctness fix, not a speed
one. **I found no acceptance bug in `mtp.rs`.** The real story is that our
speculative step is *cheaper* relative to a decode step (1.84×) than NVIDIA's
measurement of the same architecture (2.34×), so the step cost at k=1 is not the
problem either; the problem is that the ratio grows to 3.16× at k=3 while the
accept length does not grow. That is the rollback replay plus Δ = 7.7 ms per
extra verify row, and Δ is irreducible. The honest ceiling after deleting the
replay and amortising the head sync is **1.1–1.25×**, not 2–3×. The one thing I
would still chase is the **24–34 % shortfall in our k≥2 accept lengths** against
what the head's own α₁ and Qwen3-Next's measured decay shape predict: it is ~3 SE
at k=2, it grows with depth, and it lives in the only code path in `mtp.rs` that
no check exercises — the recursion where the head runs on its own
`multi_hidden`. Two cheap measurements decide it: a 512-token accept-length sweep
(§5.4.1) and a 512-token k=1 A/B of `TENYAK_MTP_HIDDEN_NORM=stream` (§4.6).
