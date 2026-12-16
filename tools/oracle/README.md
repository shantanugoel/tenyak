# `tools/oracle` — Qwen4-MoE correctness oracle

Golden reference tensors produced by the **upstream Hugging Face implementation**
of `Qwen4MoeForConditionalGeneration`, so that the Rust+CUDA engine in this repo
can be diffed against it layer by layer.

Everything here is a *developer tool*: nothing in `tools/` is imported by the
engine, and no engine source file depends on this package.

---

## 0. Environment

The oracle needs `transformers` from **GitHub main** (the `qwen4_moe`
architecture is days old and is not in any release), plus `torch`.

```bash
cd <repo root>

python3 -m venv --system-site-packages refdata/venv-oracle      # sees the system torch
refdata/venv-oracle/bin/pip install \
    "git+https://github.com/huggingface/transformers.git" --no-deps \
    huggingface_hub regex tokenizers safetensors tqdm numpy
```

Versions used for the committed goldens:

| component | version |
|---|---|
| transformers | `5.27.0.dev0` @ `c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c` |
| torch | `2.14.1+cu130` (aarch64, CUDA 13.0, sm_121) |
| GPU | NVIDIA GB10, 121.6 GiB unified memory |

`transformers` `5.27.0.dev0` is byte-identical to the upstream spec files that
shipped with this task (`refdata/upstream/modeling_qwen4_moe.py`,
`refdata/upstream/configuration_qwen4_moe.py`).

Two upstream switches are pinned by the dumper so that the goldens come from the
**reference PyTorch implementation** and not from optional accelerators:

* `use_kernels=False` — keeps `torch_chunk_gated_delta_rule`,
  `torch_recurrent_gated_delta_rule` and `causal_conv1d_fn` (the Hub `fla` /
  `causal_conv1d` kernels are accelerators with their own numerics).
* `_experts_implementation="eager"` — keeps the reference per-expert MoE loop
  instead of a device-specific grouped-GEMM kernel.

---

## 1. The tiny model

```bash
refdata/venv-oracle/bin/python -m tools.oracle.tiny_model \
    --out tools/oracle/tiny-model \
    --stacked-out tools/oracle/tiny-model-stacked
```

This writes two Hugging Face checkpoints (HF layout: `config.json` +
`model.safetensors`) plus `tensors.txt` / `tensors.json`, the full
name/shape/dtype listing of every saved tensor.

| | `tools/oracle/tiny-model` | `tools/oracle/tiny-model-stacked` |
|---|---|---|
| produced by | `save_pretrained` | rewritten by the oracle |
| routed experts | one tensor per expert (`mlp.experts.{i}.gate_proj.weight`, …) | stacked (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`) |
| n-gram table | 4 shards (`…ngram_embedding.shard_{0..3}.weight`) | 4 shards |
| tensor count | 235 | 147 |

**Why two layouts?**  `save_pretrained` reverses the
`MergeModulelist`/`Concatenate` conversion op that upstream uses when *loading*
per-expert checkpoints, so it writes one tensor per expert.  The released
`Qwen/Qwen4-35B-A3B` checkpoint stores the experts **stacked** instead:

```
mlp.experts.gate_up_proj  [num_experts, 2 * moe_intermediate_size, hidden_size]
mlp.experts.down_proj    [num_experts, hidden_size, moe_intermediate_size]
```

where rows `[0 : moe_intermediate_size]` of `gate_up_proj` are the gate
projection and the rest the up projection.  The Rust loader must support the
stacked layout, so both are provided.  Everything else (names, dtypes, shapes)
is identical between the two.

### Tiny config

4 decoder layers, `layer_types = [linear_attention, linear_attention,
linear_attention, full_attention]` (upstream rewrites `"full_attention"` to
`"indexed_attention"` in `__post_init__`, exactly like for the real
`config.json`).  PLE lives on the **1-indexed** layer 2 (0-indexed layer 1,
a `linear_attention` layer).

| knob | tiny | real (Qwen4-35B-A3B) |
|---|---|---|
| `hidden_size` / `hc_count` / `hc_lowrank` | 128 / 4 / 32 | 2048 / 4 / 256 |
| `vocab_size` | 256 | 248320 |
| attention heads / kv heads / `head_dim` | 4 / 2 / 64 | 16 / 2 / 256 |
| `partial_rotary_factor` / `rope_theta` / `mrope_section` | 0.25 / 1e7 / `[11,11,10]` | same |
| DeltaNet v/k heads, head dim, conv kernel | 4 / 2, 16, 4 | 32 / 16, 128, 4 |
| DeltaNet recurrent state | `[1,4,16,16]` fp32 | `[1,32,128,128]` fp32 |
| indexer q/kv heads, head dim | 4 / 1, 32 | 4 / 1, 128 |
| `indexer_budget` / `indexer_compress_ratio` | 32 / 4 | 2048 / 4 |
| experts / top-k / moe intermediate | 8 / 2 / 32 | 256 / 8 / 512 |
| `ple_layer_ids` / `ngram_size` / `heads_per_ngram` | `[2]` / 3 / 8 | `[2]` / 3 / 8 |
| `ngram_vocab_size_base` / `split_ngram_parts` | 64 / 4 | 10000000 / 128 |
| n-gram runtime table | `[1664, 8]` | `[160003584, 128]` |

The n-gram vocabulary sizes are the **primes strictly greater than
`ngram_vocab_size_base - 1`**: for the tiny model
`[67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139]`
(total 1626, padded to 1664 = 13 × 128).  The real model uses
`[10000019, 10000079, …]` (total 160003086, padded to 160003584 = 1250032 × 128).

The tiny model is built with a fixed seed (`1234`) and a fixed `save_pretrained`
call, so it is byte-reproducible.  The builder verifies a full round trip
(reload → identical weights → identical logits) and also verifies that the
n-gram shards concatenate back to the runtime embedding.

---

## 2. The golden dumper

```bash
refdata/venv-oracle/bin/python -m tools.oracle.dump \
    --model tools/oracle/tiny-model \
    --out   tools/oracle/goldens/tiny-bf16 \
    --dtype bfloat16 \
    --device cuda
```

Full CLI:

```
python -m tools.oracle.dump --model <dir> --out <dir>
                            [--dtype bf16|fp32]        # bfloat16 | float32
                            [--seq-len N]              # repeatable; default 48, 300 and 301
                            [--decode-steps N]         # default 8
                            [--prefill-len N]          # default 32
                            [--device cuda|cpu]        # compute device
                            [--device-map auto|cpu|...]# accelerate device map for from_pretrained
                            [--attn-impl eager|sdpa]
                            [--experts-impl eager]
                            [--seed N]
                            [--max-memory 100GiB]      # accelerate budget for the real checkpoint
                            [--preflight-only]         # report checkpoint completeness and exit
```

`--preflight-only` prints whether the checkpoint is complete (all shards plus
`model.safetensors.index.json`) and exits with status 1 if it is not, e.g.

```bash
refdata/venv-oracle/bin/python -m tools.oracle.dump --model models/qwen4-35b-a3b \
    --out refdata/oracle/real --preflight-only
```

### Output layout

```
<out>/manifest.json                 run metadata: versions, full text_config, input ids, self-checks
<out>/forward_seq{48,300,301}.safetensors
<out>/forward_seq{48,300,301}.json  per-tensor manifest for the matching safetensors file
<out>/decode.safetensors
<out>/decode.json
```

All float tensors are stored as **float32** (bfloat16 → float32 is lossless, so
the bf16 goldens keep their exact bits) and all index tensors as **int64**
(except the QSA indexer selection, which upstream produces as int32 and is kept
as int32).  Each manifest entry records the *upstream* dtype as well:

```json
"logits": {"dtype": "float32", "shape": [1, 48, 256], "upstream_dtype": "bfloat16",
           "description": "Final LM-head logits [batch, seq_len, vocab_size]"}
```

### `forward_seq{N}.safetensors`

| tensor | shape | notes |
|---|---|---|
| `input_ids` | `[1, N]` | int64 |
| `logits` | `[1, N, V]` | LM head output |
| `final_hidden_state` | `[1, N, hidden]` | text-model output *after* `hyper_connection_mixer` |
| `embed_tokens.out` | `[1, N, hidden]` | embeddings before the `hc_count` repeat |
| `rope.position_ids` | `[3, 1, N]` | the position ids upstream handed to the rotary embedding (all three mRoPE rows are identical for text) |
| `rope.cos` / `rope.sin` | `[1, N, rope_dim]` | mRoPE-recomposed RoPE |
| `layer.{i}.hidden_in` / `layer.{i}.hidden_out` | `[1, N, hc_count*hidden]` | the **wide** hyper-connection residual stream (512 wide in the tiny model) |
| `router.{i}.logits` | `[N, num_experts]` | router logits |
| `router.{i}.probs` | `[N, num_experts]` | router softmax (fp32) |
| `router.{i}.topk_indices` | `[N, top_k]` | selected experts |
| `router.{i}.topk_weights` | `[N, top_k]` | **normalised** routing weights |
| `deltanet.{i}.recurrent_state` | `[1, v_heads, k_dim, v_dim]` | fp32 |
| `deltanet.{i}.conv_state` | `[1, conv_dim, 4]` | last 4 projected tokens |
| `qsa.{i}.keys` / `qsa.{i}.values` | `[1, kv_heads, kv_len, head_dim]` | KV cache |
| `qsa.{i}.topk_indices` | `[1, N, budget+ratio-1]` | physical KV indices per query, `-1` = not selected |
| `qsa.{i}.selected_groups` | `[1, N, budget//ratio]` | the same selection as compression-group indices |
| `qsa.{i}.compressed_states` | `[1, num_groups, index_head_dim]` | pooled indexer key per group |
| `qsa.{i}.compression_tail` | `[1, ratio, index_head_dim + 2*rope_dim]` | unfinished group, stored as `key | cos | sin` |
| `ple.ngram_ids.layer{L}` | `[1, N, 16]` | the **actual** embedding row ids that were gathered |
| `ple.ngram_embeddings.layer{L}` | `[1, N, ple_embed_dim]` | flattened n-gram embeddings |
| `ple.conv_state` | `[1, hc_count*hidden, 9]` | PLE dilated conv state, `(k-1)*dilation` wide |
| `ple.ngram_context` | `[1, 2]` | the previous `ngram_size-1` token ids |

### `decode.safetensors`

Prefill of `--prefill-len` tokens followed by `--decode-steps` single-token
decodes (the next token is the arg-max of the previous step, so the run is
deterministic).

```
prefill.input_ids / prefill.logits
prefill.deltanet.{i}.recurrent_state / .conv_state
prefill.qsa.{i}.keys / .values / .compressed_states / .compression_tail
prefill.ple.conv_state / .ngram_context
step.{t}.input_ids / step.{t}.logits
step.{t}.layer.{i}.hidden_out
step.{t}.router.{i}.topk_indices / .topk_weights
step.{t}.qsa.{i}.topk_indices / .keys / .values / .compressed_states / .compression_tail
step.{t}.deltanet.{i}.recurrent_state / .conv_state
step.{t}.ple.conv_state / .ngram_context / .ple.ngram_ids.layer{L}
decode.input_ids
```

`manifest.json` additionally records the self-check
`prefill_decode_vs_single_shot` (max/mean abs difference between the decode
logits and a single-shot forward of the same token sequence).

### Reproducing everything

```bash
cd <repo root>
refdata/venv-oracle/bin/python -m tools.oracle.tiny_model --out tools/oracle/tiny-model \
    --stacked-out tools/oracle/tiny-model-stacked
refdata/venv-oracle/bin/python -m tools.oracle.dump --model tools/oracle/tiny-model \
    --out tools/oracle/goldens/tiny-bf16 --dtype bfloat16 --device cuda
refdata/venv-oracle/bin/python -m tools.oracle.dump --model tools/oracle/tiny-model \
    --out tools/oracle/goldens/tiny-fp32 --dtype float32  --device cuda
```

The default sequence lengths are **48**, **300** and **301**.  48 and 300 are the
lengths the task asks for; 301 is not a multiple of the indexer compression
ratio (4), so it additionally covers the *incomplete group* / non-zero
compression-tail path of a single-shot forward (76 pooled groups are stored,
75 of them selectable).

The dumps are **bit-for-bit deterministic**: running the same command twice
produces byte-identical `.safetensors` files.

### Reference noise floor

The same fp32 model run on CUDA and on CPU (same command with `--device cpu`)
differs only by floating-point reduction order:

| tensor | fp32 CUDA vs CPU |
|---|---|
| `logits` | `max|Δ| = 3.3e-7` |
| `final_hidden_state` | `max|Δ| = 8.3e-7` |
| `deltanet.*.recurrent_state` | `max|Δ| = 8.9e-10` |
| `qsa.*.compressed_states` | `max|Δ| = 2.4e-6` |
| `qsa.*.topk_indices` | **identical** (0 / 1680 entries differ) |
| `ple.ngram_ids.*` | **identical** |

So an engine that reproduces the fp32 reference within ~1e-5 is at the noise
floor; anything above that is a real mismatch.

### The tiny DSpark golden

`tools/oracle/goldens/tiny-dspark/dspark_ref.safetensors` is the reference the
tiny Inkling-2 checkpoint's DSpark drafter is checked against
(`crates/tenyak-engine/tests/gpu_inkling2.rs`): the target taps, anchor and
draft tokens of `tools/oracle/dspark_ref.py`.  It is tracked, so a missing
fixture fails that test.  Regenerating it needs the Inkling dumper and the oracle
venv, and another torch build will not match bit for bit: back it up rather than
rebuild it.

```bash
refdata/venv-oracle/bin/python -m tools.oracle.inkling2_dump \
    --model tools/oracle/tiny-inkling2 --mode fp32-w4a4 --device cpu \
    --seq-len 48 --decode 2 --out <scratch>                  # the golden it reads
refdata/venv-oracle/bin/python tools/oracle/dspark_ref.py \
    --model tools/oracle/tiny-inkling2 --golden <scratch> \
    --out tools/oracle/goldens/tiny-dspark --device cpu
# commit only dspark_ref.safetensors; delete the dspark_ref.json beside it (local absolute paths)
```

### The tiny Inkling forward goldens

`tools/oracle/goldens/tiny-inkling2-fp32-w4a4/` and
`tools/oracle/goldens/tiny-inkling2-bf16-w4a4/` are the two references
`forwardcheck` reads on the tiny Inkling-2 checkpoint (`bench/models.toml`
`[tiny.inkling].goldens`): the fp32 one is the reference, the bf16 one its
empirical floor.  Each directory holds only `forward.safetensors` and
`manifest.json` (the `model_dir` / `out_dir` in the manifest are rewritten to
repo-relative paths; the dumper writes them absolute), and the `.bin` files and
`forward.json` it also writes are duplicates that are not committed.

```bash
for m in fp32-w4a4 bf16-w4a4; do
  refdata/venv-oracle/bin/python -m tools.oracle.inkling2_dump \
      --model tools/oracle/tiny-inkling2 --mode $m --device cpu --seq-len 48 \
      --out tools/oracle/goldens/tiny-inkling2-$m
done
```

The run is CPU-only in the oracle venv and deterministic (a re-run gives a
byte-identical `forward.safetensors`), but another torch build will not match bit
for bit: back the files up rather than rebuild them.

### The tiny Inkling decode goldens, and the tiny tokenizers

`tools/oracle/goldens/tiny-inkling2-fp32-w4a4-decode/` and
`tools/oracle/goldens/tiny-inkling2-bf16-w4a4-decode/` are the teacher-forced
decode references `inkdecodecheck` reads (`bench/models.toml`
`[tiny.inkling].goldens` `decode_fp32` / `decode_bf16`).  Each directory holds
only `decode.safetensors` and `manifest.json`; the forward prompt ids come from
the existing forward goldens.  `--decode-ids PATH` feeds each step from that
file instead of the previous argmax; `--relative-paths ROOT` writes repo-relative
paths and omits the uncommitted `.bin` `file` keys from the manifests.  Regenerate
from the repo root with the oracle venv:

```bash
P=refdata/venv-oracle/bin/python
G=tools/oracle/goldens
$P -m tools.oracle.inkling2_dump --model tools/oracle/tiny-inkling2 --mode fp32-w4a4 --device cpu --seq-len 48 \
   --decode 8 --relative-paths . --out $G/tiny-inkling2-fp32-w4a4-decode
$P -m tools.oracle.inkling2_dump --model tools/oracle/tiny-inkling2 --mode bf16-w4a4 --device cpu --seq-len 48 \
   --decode 8 --relative-paths . --out $G/tiny-inkling2-bf16-w4a4-decode \
   --decode-ids $G/tiny-inkling2-fp32-w4a4-decode/decode.safetensors
for d in $G/tiny-inkling2-{fp32,bf16}-w4a4-decode; do
  find "$d" -maxdepth 1 -type f ! -name decode.safetensors ! -name manifest.json -delete
done
```

Tiny Inkling-2 has no tokenizer in its checkpoint (320 unpadded tokens, image
310, eos 318).  Its fixture `tools/oracle/tiny-inkling2-tokenizer/` (256 byte
ranks plus the named Inkling specials) is generated without reading `models/` by
`cargo run --release --bin mktinytok -- --inkling tools/oracle/tiny-inkling2-tokenizer`;
`crates/tenyak-serve/src/tinytok.rs` writes the same bytes and a lib test
compares them with the tracked files.

`tools/oracle/tiny-qwen4-tokenizer/` serves the tiny Qwen4 models the same way
(`mktinytok tools/oracle/tiny-qwen4-tokenizer`).  Their embedding table is 256
rows, all taken by the byte ranks, and the reserved special slots start above
it, so no control token can be a single id: its `tokenizer_config.json` declares
`"tenyak_chat_format": "qwen4"` instead.

How much the row proves: a random model amplifies tiny differences through the
NVFP4 activation fake-quant, so the floor-derived bounds exceed `max|ref|` from
`v1.moe_out` onwards.  The row is strict for `embed_out`, all of `v0` (router
indices must match exactly) and `v1` attention; past that it is a smoke test --
every capture lines up with a golden and is finite.  The two oracles agree on
the argmax in only 14 of the 48 rows, so on the last row `forwardcheck` grounds
the engine's greedy flip in the oracles' own disagreement there (its shortfall
must be inside twice their spread on that row); on the real checkpoint, where
the oracles are expected to agree, the rule is the plain one.

---

## 3. Real-checkpoint mode

```bash
refdata/venv-oracle/bin/python -m tools.oracle.dump \
    --model models/qwen4-35b-a3b \
    --out   refdata/oracle/real-bf16 \
    --dtype bfloat16 \
    --device cpu --device-map auto \
    --seq-len 48
```

* The checkpoint is loaded with `low_cpu_mem_usage=True` and
  `device_map="auto"`, so accelerate keeps the weights **mmap-backed** and
  materialises them lazily; the 41 GiB n-gram table is *not* placed on the
  accelerator because upstream marks it `_no_placement_params`, so it stays on
  the host and the PLE gather runs on the CPU.
* The checkpoint is ~114 GiB and the machine has 121.6 GiB of unified memory
  with **no swap**: use `--device cpu --device-map auto` (or `cpu`) for a
  35 B model, and expect the forward to be slow.
* `mtp.*` weights are present in the checkpoint but ignored by upstream
  (`_keys_to_ignore_on_load_unexpected = [r"^mtp\."]`); the oracle does not try
  to run MTP.
* The real `config.json` stores `layer_types` with the string `"full_attention"`;
  upstream rewrites it to `"indexed_attention"` when the config is loaded, so
  both spellings must be accepted by the Rust loader.

---

## 4. Upstream behaviours the engine must match

These were found while building the oracle; they are the ones most likely to
produce silent mismatches.

1. **RoPE `inv_freq` must stay fp32.**  `Qwen4MoeTextRotaryEmbedding` keeps
   `inv_freq` / `original_inv_freq` as *non-persistent* buffers, so
   `from_pretrained(dtype="bfloat16")` leaves them in fp32.  Calling
   `model.to(torch.bfloat16)` on a model you built in memory instead rounds the
   inverse frequencies to bf16 and **changes every logit** (measured: the
   indexer scores move by ~0.5 %, which changes the QSA block selection).
2. **`lm_head.weight` stays fp32 in a freshly constructed bf16 model.**
   `post_init()` does not cast it, so `lm_head(hidden_states)` raises
   `expected m1 and m2 to have the same dtype`.  `save_pretrained` casts it to
   the config dtype, so the on-disk checkpoint is bf16.
3. **Two expert layouts exist.**  See §1.
4. **The QSA indexer's scores are `relu`-ed**, so many blocks score exactly
   `0.0` and `torch.topk` breaks the tie in an implementation-defined order.
   When there are more complete groups than `indexer_budget // compress_ratio`
   (which already happens at query 35 of the 48-token tiny sequence: 12 groups
   compete for 8 slots), the *set* of selected blocks depends on that tie
   break.  The engine has to reproduce torch's `topk` tie order, or it will
   select different blocks and the attention output will differ.
5. **Pre-fill + decode is not bit-identical to a single-shot forward.**  The
   prefill uses the chunked DeltaNet kernel (chunk size 64) while a decode step
   uses the recurrent kernel, so the reduction order differs: measured
   `max|Δlogits| = 2.4e-4` in bf16 and `1.3e-7` in fp32 on the tiny model.
6. **The compression tail is `key | cos | sin`**, not just the key: it is
   `[batch, compress_ratio, index_head_dim + 2 * rope_dim]`.
7. **The pooled key of the *incomplete* group is stored** in
   `compressed_states` but is never selectable — `select_compression_indices`
   masks every candidate `>= complete_groups` to `-inf`.
8. **The DeltaNet conv state in the cache is `linear_conv_kernel_dim` wide**
   (4 tokens), not `kernel-1`.  The PLE conv state is
   `(ple_conv_kernel_size - 1) * ngram_size` wide (9 for the tiny model).
   The PLE n-gram context (token ids) lives in a *third* conv state,
   `conv_states[2]`.
9. **Padding is zeroed before the DeltaNet conv.**  `apply_mask_to_padding_states`
   multiplies the hidden states by the 2-D padding mask before the conv, so
   padded positions enter the conv as zeros; PLE additionally replaces padded
   token ids with `eos_token_id` before hashing.  `create_recurrent_attention_mask`
   returns `None` (i.e. no masking at all) for single-token decode steps and
   for an all-ones mask.
10. **Position ids for text-only input** are built inside
    `Qwen4MoeTextModel.forward`:
    `arange(seq_len) + cache.get_seq_length()`, expanded to `(4, B, S)` and then
    sliced to `(3, B, S)` — the three mRoPE rows (T/H/W) are **identical** for
    text.  `cache.get_seq_length()` returns the *linear-attention* token counter
    (a 0-dim tensor), not the KV length.
11. **mRoPE recomposition** overwrites frequency slots `1, 4, 7, …` with the H
    row and `2, 5, 8, …` with the W row of `mrope_section = [11, 11, 10]`, then
    concatenates the result with itself, so the RoPE width is
    `2 * (head_dim * partial_rotary_factor / 2)`.
12. **Zero-centred RMSNorm**: `Qwen4MoeTextRMSNorm` computes
    `x * rsqrt(mean(x²) + eps) * (1 + w)` in fp32, and the checkpoint stores
    `w ≈ 0`.
13. **The router's top-k weights are normalised** (`norm_topk_prob=True`) and
    then cast back to the router's dtype, so in bf16 they do **not** sum to
    exactly 1.0.
14. **A sequence shorter than the indexer budget** selects every available
    group; the result is padded with `-1` to the fixed width
    `budget + compress_ratio - 1`, and the *last* `compress_ratio - 1` entries
    always hold the unfinished group's tokens.
15. **QSA attention is not guaranteed to be causal.**  A query's own token is
    always visible while it belongs to the *unfinished* group (the tail).  But
    when `(position + 1) % compress_ratio == 0` the token is the last token of a
    *complete* group, and once more than `indexer_budget // compress_ratio`
    groups are complete the top-k selection may **drop the block that contains
    the query itself** — 52 of the 75 such queries in the 300-token tiny
    golden lose their own token.  The engine must reproduce this; a "always
    attend to yourself" shortcut would diverge as soon as the budget is
    exceeded.

---

## 5. Validating the goldens

```bash
refdata/venv-oracle/bin/python -m tools.oracle.validate --goldens tools/oracle/goldens/tiny-bf16
```

`tools/oracle/validate.py` re-derives the upstream PLE n-gram hashing with a
*second, independent* implementation and checks the QSA indexer invariants
(selected groups are complete groups only, the tail holds the unfinished group,
the query sees itself while the budget allows), the router weight normalisation
and the width of the hyper-connection residual stream.  It exits non-zero if
any check fails.
