# Screened `lm_head` (#65)

Question: can decode skip most of the 1.02 GB `lm_head` read (248,320 × 2,048 BF16) by scoring every
vocabulary row with a cheap, *certified* approximation, then rescoring only the rows that could still be
in the top-k, and keep the result **bit-identical** to the full GEMV?

This note has the bound (it is the part that has to be right), the ceiling arithmetic, and the measured
result with the decision. Method and verdict are the deliverable whichever way it falls.

## 1. The bound

Notation: `x ∈ bf16^K` is the final-normed hidden row (`K = 2048`), `w_r` is head row `r`, `u = 2⁻²⁴`,
`γ_h = h·u / (1 − h·u)`. All arithmetic is IEEE fp32 and the kernels are built without fast-math or FTZ
(`crates/tenyak-cuda/build.rs` passes `-O3` and the arch only; if FTZ is ever turned on, `η` below becomes
`K·2⁻¹²⁶`).

1. **What the full head produces.** `k_skinny` forms `v_r`, an fp32 sum of the `K` exact products
   `x_j w_j` (a bf16 × bf16 product fits in 16 bits, so every product is exact inside `fmaf`), through a fixed
   tree: per-lane `fmaf` chains, a 5-level butterfly, `KS − 1` slice adds. Every term passes through at most
   `K` roundings whatever the tiling, so with `s_r = Σ_j x_j w_j` exact
   `|v_r − s_r| ≤ γ_K · Σ_j |x_j||w_j| + η`, `η = K·2⁻¹⁴⁹` (gradual underflow).
   The logit is `ℓ_r = rn_bf16(v_r)`; the host selects under the total order (value desc, index asc).
2. **Screen weights.** Each row has a screen value `ŵ_j` and a certified half-width `Δ_j ≥ |w_j − ŵ_j|`.
   * *V2, INT8 per row* (or per 128-column group, *V2g*): `s_r = absmax_r/127`, `q_j = rn(w_j/s_r)`,
     `ŵ_j = s_r q_j` taken as the real product; `Δ = max_j |w_j − s_r q_j|` computed in fp64 at pack time and
     rounded up.
   * *V1, 8-bit plane of a planar coded head*: sign, full exponent, top 3 mantissa bits. The dropped 4 bits
     make the error one-sided, so `ŵ` is the midpoint and `Δ_j = 7.5/128 · 2^(e−127)` (`7.5/128 · 2^(−126)` for a subnormal, `e = 0`). Escaped weights are
     patched from the block trailer first (the clamped code does not bound them); raw-overflow blocks use
     `ŵ = w, Δ = 0`.
3. **Screen output.** `c_r = fl(Σ x_j ŵ_j)` with height `h'` (`h'+1` for V2's scale multiply),
   `M_r = Σ |x_j| Δ_j`, `A_r = Σ |x_j| (|ŵ_j| + Δ_j) ≥ Σ |x_j||w_j|`, both with round-up arithmetic. Then
   `|v_r − c_r| ≤ M_r + (γ_K + γ_{h'+1}) A_r + 2η =: m_r`, and with directed rounding
   `L_r = ▽(c_r − m_r)`, `U_r = △(c_r + m_r)`.
4. **bf16 rounding is monotone**, so `rn(L_r) ≤ ℓ_r ≤ rn(U_r)`.
5. **Unscreenable rows** (full GEMV fallback for that step): any of `c_r, m_r, L_r, U_r` non-finite, `A_r > 2¹²⁶`
   (rules out fp32 overflow in `k_skinny` and bf16 overflow of `ℓ_r`), or a non-finite `x`.
6. **Threshold.** `T` = the k-th largest `rn(L_j)` over any k distinct rows (any choice is sound; the global
   k-th is tightest, per-CTA maxima over *strided* rows are what a kernel would do). At least k rows have
   `ℓ ≥ T`, so every true top-k row has `rn(U_r) ≥ ℓ_r ≥ T`. Survivors `S = { r : rn(U_r) ≥ T }`, ties kept.
7. **Exact rescore.** Each survivor is recomputed in `k_skinny`'s exact order, so its value is bit-identical to
   the full GEMV's; sort candidates by index and run the unchanged selection code. If `topk(V) ⊆ S ⊆ V` then
   `topk(S) = topk(V)`: greedy picks, the top-k set, values, order and the RNG stream are all identical.

## 2. The ceiling, before any measurement

The screen must read *something* for all 248,320 rows. The cheapest certified screen that keeps a usable
interval is one byte per weight (V1 or V2): 0.509 GB, which is **2.18 ms at the measured 233 GB/s**. The
baseline it competes with is not the 4.3 ms BF16 head any more: with the lossless coded weights (#60) the head
at M = 1 is **3.23 ms** (`skinnycoded --bench`, 0.743× of 4.346 ms). So

    saving ≤ 3.23 − 2.18 = 1.05 ms   (before the threshold, collect, rescore, D2H and launch costs)

and the plan's GO bar is ≥ 1.2 ms/token (§4.3 of the plan), the "marginal" band [0.8, 1.2) ms. A 4-bit screen
(V3, the code plane alone) would read 0.25 GB / 1.09 ms but its interval is a factor 2 wide per weight, so its
survivors are not a few hundred rows. The decision therefore cannot be a clear GO on this hardware: the most a
perfect 1-byte screen can reach is the marginal band, and only if the survivor set is tiny.

## 3. Measured result

**Method.** Real hidden states: the final-normed rows feeding `lm_head` from the BF16 checkpoint, plain greedy
decode (`TENYAK_SPEC_K=0`), one prompt per class from `bench/prompts` (analyze, code, explain, math, write, zh),
up to 2,048 decode rows per class (math stopped at EOS after 880 rows, write after 1,367; the prompts are
49-86 tokens, so the continuations are the model's own text, not a long real document). The first 256 rows of
each class also carry the engine's own bf16 logits, and the containment test runs against those bits (the
rest against the fp64 dot rounded to bf16). The dump is a throwaway patch (`screen/dump-head-in.patch`,
never merged). `screen/analyze.py` implements the bound of section 1 for V1, V2 and V2g, k in {1, 20, 64}, with a
global k-th threshold and with the per-CTA rule on strided rows (grid 144 and 192).
Sampled decoding (top_k 20, T 0.7) was not dumped: the screen only sees the hidden row, and greedy rows are the
same kind of hidden state; the decision below does not depend on it.

**Containment: 100.000 % of rows for every class, variant and k** (0 rows fail, 880-2,047 rows per class; none
unscreenable). The negative control (`--no-margin`, `m = 0`, V2, 256 rows per class) breaks it as it must:
99.6 % at k = 1, 90-96 % at k = 20, 73-80 % at k = 64.

**Survivors** (global k-th threshold; the per-CTA rule is 5-20 % larger at k = 20):

| class | V2 k=1 p50 / p99 / max | V2 k=20 p50 / p99 / max | V2g k=20 p50 / p99 / max | V1 k=20 p99 |
|---|---|---|---|---|
| analyze | 2 / 17 / 39 | 93 / 265 / 668 | 58 / 122 / 254 | 3,225 |
| code | 1 / 11 / 37 | 61 / 166 / 312 | 44 / 89 / 143 | 1,230 |
| explain | 1 / 9 / 16 | 72 / 209 / 450 | 47 / 104 / 191 | 1,410 |
| math | 1 / 7 / 11 | 81 / 213 / 393 | 49 / 100 / 156 | 1,970 |
| write | 1 / 11 / 29 | 82 / 232 / 512 | 53 / 116 / 190 | 2,401 |
| zh | 1 / 8 / 18 | 75 / 206 / 441 | 50 / 104 / 194 | 2,078 |

V2 (INT8 per row, 1.002 B/weight) and V2g (per 128-column group, 1.031 B/weight) screen well: tens to a few
hundred rows survive out of 248,320, and nothing exceeds `CAND_MAX = 1024` at k <= 20. V2's k = 20 p99 on the
`analyze` class (265, 287 with the per-CTA rule) is just above the plan's 256 bar; V2g is well inside it. V1
(the 8-bit plane of a planar coded head) is too loose: its 4 dropped mantissa bits leave thousands of survivors
at k = 20 and it never reaches the bar. At k = 64 only V2g stays below 1024. The bound is not the problem.

**Time.** `screen/screen.cu`, one CUDA graph, 1,184 CTAs, under `tools/gpu --exclusive`, V2 at M = 1:

| path | time |
|---|---|
| `k_screen` (stream 0.509 GB of int8, fp32 dot, `A_r`, directed-rounding `L`/`U`, global max of `rn(L)`) | 2,213 us (229.8 GB/s) |
| + `k_collect` + `k_rescore` (415 synthetic candidates, a worst case) | 2,222 us |
| coded head, M = 1 (`skinnycoded --bench`, 355 raw blocks) | 3,230 us |
| raw BF16 head, M = 1 | 4,346 us |

The screen is bandwidth-bound: 148 / 296 / 592 CTAs give 2,405 / 2,280 / 2,225 us, so 2.2 ms is the floor of a
one-byte-per-weight stream on this machine. Saving over the coded head is **3.23 - 2.22 = 1.0 ms at M = 1**,
before what the real thing adds: a k-th largest selection at k = 20 (a radix select over 248k values or a
per-CTA top-k), the fallback steps (unscreenable rows, more than `CAND_MAX` survivors, k = 64 sampling) which pay
screen plus full head, and the V2g 3 % byte overhead. Those take it to roughly 0.8-0.95 ms. The MTP verify step
(M = 2-4) streams the same bytes once, so it has the same ceiling.

## 4. Decision: marginal, not integrated

The bar set before measuring was >= 1.2 ms/token at M = 1 and >= 0.8 ms at the MTP verify M, on the coded-head
baseline. The ceiling is 1.05 ms with free overheads (section 2) and the measured path is 1.0 ms before the
selection and fallback costs, so the saving lands in the plan's "marginal, not integrated" band of [0.8, 1.2) ms.
It also costs +0.5 GB resident for the INT8 copy and a second `lm_head` code path on every sampling route
(greedy, top-k, MTP, DFlash), all to buy about 3 % of a 27 ms step. Not integrated; the bound, the analysis
script, the dump patch and the timing harness are kept for reference.

What would change this: a screen that reads fewer than a byte per weight and still leaves a few hundred
survivors. A 4-bit screen (the code plane alone, "V3") would stream 0.25 GB (about 1.1 ms) but its interval is a
factor of two per weight, and V1's 8-bit result above (thousands of survivors at k = 20 with a 1/16-mantissa
interval) says a coarser one is far looser; it was not built. A faster HBM-class machine would not change the
ratio, only the absolute numbers.

Files: `tmp/orch/g6-decode-bytes/screen/` (`analyze.py`, `screen.cu`, `dump-head-in.patch`, `screen-timing.txt`).

