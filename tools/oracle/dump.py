"""Golden-tensor dumper for the Qwen4-MoE correctness oracle.

Usage::

    python -m tools.oracle.dump --model tools/oracle/tiny-model --out refdata/oracle/tiny
    python -m tools.oracle.dump --model models/qwen4-35b-a3b --out refdata/oracle/real --dtype bf16

For every requested sequence length the dumper runs a *single-shot* forward and
records every intermediate we care about; it then runs a *prefill + N single-token
decode* sequence and records the per-step logits and cache states.

Output layout (all under ``--out``)::

    manifest.json                 run-level metadata (versions, config, checks)
    forward_seq{len}.safetensors  single-shot goldens
    forward_seq{len}.json         per-tensor manifest for the file above
    decode.safetensors            prefill + decode goldens
    decode.json                   per-tensor manifest for the file above

Every float tensor is stored as **float32** (bfloat16 -> float32 is lossless, so
the bf16 goldens keep their exact bits); integer tensors keep their upstream
dtype (int64 for the router / PLE ids, int32 for the QSA indexer selection).
The per-tensor manifest records the *native* dtype of the upstream tensor as well.

The dumper is observation-only: it never patches upstream behaviour, it only
reads the values that upstream already computed (see ``tools/oracle/probe.py``).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from typing import Any

import torch
from safetensors.torch import save_file

from tools.oracle.probe import OracleProbe, selected_group_indices

# 48 and 300 are the required lengths; 301 is not a multiple of the indexer
# compression ratio (4), so it additionally covers the *incomplete* group /
# non-zero compression tail path of a single-shot forward.
DEFAULT_SEQ_LENS = (48, 300, 301)
DEFAULT_DECODE_STEPS = 8
DEFAULT_PREFILL_LEN = 32


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


def _to_storage(tensor: torch.Tensor) -> tuple[torch.Tensor, str]:
    """Return the tensor to store plus its *native* dtype name.

    The result must not alias the input: ``safetensors`` refuses to write a file
    whose tensors share storage, and upstream hands out the very same tensor
    object for several logical quantities.
    """
    native = _dtype_name(tensor.dtype)
    if tensor.is_floating_point():
        stored = tensor.detach().to(torch.float32)
    else:
        stored = tensor.detach()
    stored = stored.contiguous()
    if stored.data_ptr() == tensor.data_ptr():
        stored = stored.clone()
    return stored.cpu(), native


def make_input_ids(vocab_size: int, seq_len: int, seed: int, eos_token_id: int | None) -> torch.Tensor:
    """Deterministic token ids, with EOS tokens sprinkled in.

    EOS matters: upstream's PLE n-gram hashing resets its context at every EOS
    token (``_shift_right_ignore_eos``), so a sequence without EOS would never
    exercise that branch.
    """
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab_size, (1, seq_len), generator=generator, dtype=torch.long)
    if eos_token_id is not None and 0 <= eos_token_id < vocab_size:
        ids[0, ::17] = eos_token_id
    return ids


def check_checkpoint(model_dir: str) -> dict:
    """Report whether ``model_dir`` is a complete, loadable HF checkpoint.

    For the real ``Qwen/Qwen4-35B-A3B`` snapshot this answers "are all 33 shards
    plus ``model.safetensors.index.json`` there yet?".
    """
    import glob

    report: dict[str, Any] = {"model_dir": os.path.abspath(model_dir), "complete": False}
    config_path = os.path.join(model_dir, "config.json")
    report["config_present"] = os.path.exists(config_path)

    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    report["index_present"] = os.path.exists(index_path)

    shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    report["shards_present"] = len(shards)
    report["shard_files"] = [os.path.basename(s) for s in shards]
    report["bytes_on_disk"] = sum(os.path.getsize(s) for s in shards)

    if os.path.exists(index_path):
        with open(index_path) as fh:
            index = json.load(fh)
        expected = sorted(set(index["weight_map"].values()))
        report["shards_expected"] = len(expected)
        report["missing_shards"] = [s for s in expected if not os.path.exists(os.path.join(model_dir, s))]
        report["complete"] = not report["missing_shards"]
        report["num_tensors"] = len(index["weight_map"])
    else:
        # Without an index we can only tell that a *single-file* checkpoint is
        # complete; a sharded one is missing its manifest.
        report["missing_shards"] = None
        report["complete"] = report["config_present"] and len(shards) == 1
    return report


# ---------------------------------------------------------------------------
# model loading
# ---------------------------------------------------------------------------
def load_model(
    model_dir: str,
    dtype: str = "bfloat16",
    device_map: str | None = None,
    attn_impl: str | None = None,
    experts_impl: str = "eager",
    compute_device: str = "cuda",
    max_memory: str | None = None,
):
    """Load a Qwen4-MoE checkpoint with the reference (pure PyTorch) kernels."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration

    kwargs: dict[str, Any] = {
        "dtype": dtype,
        "low_cpu_mem_usage": True,
        # Keep the reference PyTorch implementations (`torch_chunk_gated_delta_rule`,
        # `causal_conv1d_fn`, ...).  The optional Hub kernels are accelerators with
        # their own numerics; the engine reimplements the reference math.
        "use_kernels": False,
    }
    if device_map is not None:
        kwargs["device_map"] = device_map
        if max_memory is not None:
            kwargs["max_memory"] = max_memory
    if attn_impl is not None:
        kwargs["attn_implementation"] = attn_impl

    model = Qwen4MoeForConditionalGeneration.from_pretrained(model_dir, **kwargs)
    model.eval()

    # Pin the MoE expert implementation to the reference loop so the goldens do
    # not depend on a device-specific grouped-GEMM kernel.
    for module in model.modules():
        cfg = getattr(module, "config", None)
        if cfg is not None and hasattr(cfg, "_experts_implementation"):
            cfg._experts_implementation = experts_impl

    if device_map is None:
        model.to(compute_device)
    return model


def model_device(model) -> torch.device:
    for param in model.parameters():
        return param.device
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# cache introspection
# ---------------------------------------------------------------------------
def collect_cache_tensors(
    model,
    cache,
    prefix: str,
    out: dict[str, torch.Tensor],
    desc: dict[str, str],
    layer_types: list[str],
) -> None:
    """Dump the per-layer cache state of a ``DynamicCache``.

    Everything is **cloned**: upstream updates the cache tensors in place
    (``conv_states[i].copy_(...)``, ``recurrent_states[i].copy_(...)``,
    ``compressed[batch, group] = states``), so a reference captured during the
    prefill would otherwise show the *final* value of the last decode step.
    """
    text_config = model.model.language_model.config

    for idx, layer_type in enumerate(layer_types):
        cache_layer = cache.layers[idx]
        if layer_type == "linear_attention":
            recurrent = cache.get_recurrent_state(idx, state_idx=0)
            if recurrent is not None:
                out[f"{prefix}deltanet.{idx}.recurrent_state"] = recurrent.detach().clone()
                desc[f"{prefix}deltanet.{idx}.recurrent_state"] = (
                    "Gated DeltaNet recurrent state S [batch, num_v_heads, head_k_dim, head_v_dim], fp32"
                )
            conv = cache.get_conv_state(idx, state_idx=0)
            if conv is not None:
                out[f"{prefix}deltanet.{idx}.conv_state"] = conv.detach().clone()
                desc[f"{prefix}deltanet.{idx}.conv_state"] = (
                    "Gated DeltaNet causal conv1d state: the last `linear_conv_kernel_dim` "
                    "projected tokens [batch, conv_dim, kernel]"
                )
        elif layer_type == "indexed_attention":
            keys = getattr(cache_layer, "keys", None)
            values = getattr(cache_layer, "values", None)
            if keys is not None and keys.numel():
                out[f"{prefix}qsa.{idx}.keys"] = keys.detach().clone()
                desc[f"{prefix}qsa.{idx}.keys"] = "QSA key cache [batch, num_kv_heads, kv_len, head_dim]"
                out[f"{prefix}qsa.{idx}.values"] = values.detach().clone()
                desc[f"{prefix}qsa.{idx}.values"] = "QSA value cache [batch, num_kv_heads, kv_len, head_dim]"
            compressed = getattr(cache_layer, "compressed_states", {}).get("indexer")
            if compressed is not None:
                out[f"{prefix}qsa.{idx}.compressed_states"] = compressed.detach().clone()
                desc[f"{prefix}qsa.{idx}.compressed_states"] = (
                    "QSA indexer pooled key per compression group [batch, num_groups, index_head_dim]"
                )
            tail = getattr(cache_layer, "compression_tails", {}).get("indexer")
            if tail is not None:
                out[f"{prefix}qsa.{idx}.compression_tail"] = tail.detach().clone()
                desc[f"{prefix}qsa.{idx}.compression_tail"] = (
                    "QSA indexer compression tail: [key | cos | sin] of the unfinished group "
                    "[batch, compress_ratio, index_head_dim + 2*rope_dim]"
                )

    # PLE keeps two extra conv states on the layer that owns the PLE module:
    #   state_idx=1 -> the dilated depthwise conv state
    #   state_idx=2 -> the previous `ngram_size - 1` token ids (n-gram context)
    for layer_id in text_config.ple_layer_ids:
        idx = layer_id - 1
        conv = cache.get_conv_state(idx, state_idx=1)
        if conv is not None:
            out[f"{prefix}ple.conv_state"] = conv.detach().clone()
            desc[f"{prefix}ple.conv_state"] = (
                "PLE dilated depthwise conv state [batch, hc_count*hidden_size, (k-1)*dilation]"
            )
        ctx = cache.get_conv_state(idx, state_idx=2)
        if ctx is not None:
            out[f"{prefix}ple.ngram_context"] = ctx.detach().clone()
            desc[f"{prefix}ple.ngram_context"] = "PLE n-gram context: the previous token ids [batch, ngram_size-1]"


def collect_moe_tensors(
    probe: OracleProbe,
    prefix: str,
    out: dict[str, torch.Tensor],
    desc: dict[str, str],
) -> None:
    """Dump the routed-expert sum and the un-gated shared-expert output."""
    descriptions = {
        "experts": "Sum of the routed experts, weighted and renormalised [tokens, hidden_size]",
        "shared_expert": "Shared expert output, before the sigmoid gate [tokens, hidden_size]",
    }
    for idx, entry in probe.moe_parts.items():
        for key, value in entry.items():
            name = f"{prefix}moe.{idx}.{key}"
            out[name] = value
            desc[name] = descriptions.get(key, key)


def collect_gdn_tensors(
    probe: OracleProbe,
    prefix: str,
    out: dict[str, torch.Tensor],
    desc: dict[str, str],
) -> None:
    """Dump the Gated DeltaNet internals the probe read off the submodules."""
    descriptions = {
        "qkv": "DeltaNet in_proj_qkv output (pre-conv) [batch, seq_len, 2*key_dim + value_dim]",
        "z": "DeltaNet in_proj_z output (the gate) [batch, seq_len, value_dim]",
        "b": "DeltaNet in_proj_b output [batch, seq_len, num_v_heads]",
        "a": "DeltaNet in_proj_a output [batch, seq_len, num_v_heads]",
        "conv": "DeltaNet depthwise conv1d output, before SiLU [batch, conv_dim, seq_len]",
        "core": "DeltaNet gated-delta-rule output, before the gated RMSNorm [batch, seq_len, num_v_heads, head_v_dim]",
        "gate": "DeltaNet gated-RMSNorm gate (z, reshaped) [batch, seq_len, num_v_heads, head_v_dim]",
        "norm_out": "DeltaNet gated RMSNorm output [batch, seq_len, num_v_heads, head_v_dim]",
        "out": "DeltaNet out_proj output [batch, seq_len, hidden_size]",
    }
    for idx, entry in probe.gdn.items():
        for key, value in entry.items():
            name = f"{prefix}deltanet.{idx}.{key}"
            out[name] = value
            desc[name] = descriptions.get(key, key)


# ---------------------------------------------------------------------------
# single-shot forward
# ---------------------------------------------------------------------------
def run_forward(model, probe: OracleProbe, input_ids: torch.Tensor) -> tuple[dict, dict]:
    """Run one forward and return ``(tensors, descriptions)``."""
    probe.reset()
    out: dict[str, torch.Tensor] = {}
    desc: dict[str, str] = {}

    text_model = model.model.language_model
    text_config = text_model.config
    layer_types = list(text_config.layer_types)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, use_cache=True)

    cache = outputs.cache

    out["input_ids"] = input_ids
    desc["input_ids"] = "Token ids fed to the model [batch, seq_len]"
    out["logits"] = outputs.logits
    desc["logits"] = "Final LM-head logits [batch, seq_len, vocab_size]"
    if probe.final_hidden is not None:
        out["final_hidden_state"] = probe.final_hidden
        desc["final_hidden_state"] = (
            "Text-model output after `hyper_connection_mixer` [batch, seq_len, hidden_size]"
        )

    # Embedding lookup before the hyper-connection repeat.
    with torch.no_grad():
        embeddings = text_model.embed_tokens(input_ids)
    out["embed_tokens.out"] = embeddings
    desc["embed_tokens.out"] = "Token embeddings [batch, seq_len, hidden_size]"

    # Rotary embeddings actually used by this forward (captured, not re-derived).
    if probe.position_ids is not None:
        out["rope.position_ids"] = probe.position_ids
        desc["rope.position_ids"] = (
            "Position ids handed to the rotary embedding [3, batch, seq_len] "
            "(the three mRoPE rows are identical for text-only input)"
        )
    if probe.rope_cos is not None:
        out["rope.cos"] = probe.rope_cos
        desc["rope.cos"] = "RoPE cos, already recomposed for mRoPE [batch, seq_len, rope_dim]"
        out["rope.sin"] = probe.rope_sin
        desc["rope.sin"] = "RoPE sin, already recomposed for mRoPE [batch, seq_len, rope_dim]"

    for idx in range(len(layer_types)):
        if idx in probe.layer_in:
            out[f"layer.{idx}.hidden_in"] = probe.layer_in[idx]
            desc[f"layer.{idx}.hidden_in"] = (
                "Decoder layer input (the hc_count-wide residual stream) [batch, seq_len, hc_count*hidden_size]"
            )
        if idx in probe.layer_out:
            out[f"layer.{idx}.hidden_out"] = probe.layer_out[idx]
            desc[f"layer.{idx}.hidden_out"] = (
                "Decoder layer output (the hc_count-wide residual stream) [batch, seq_len, hc_count*hidden_size]"
            )

        if idx in probe.mlp_out:
            out[f"layer.{idx}.mlp_out"] = probe.mlp_out[idx]
            desc[f"layer.{idx}.mlp_out"] = (
                "MoE block output (shared expert + routed experts, before the "
                "hyper-connection injection) [batch, seq_len, hidden_size]"
            )

        if idx in probe.router:
            for key, value in probe.router[idx].items():
                name = f"router.{idx}.{key}"
                out[name] = value
                desc[name] = {
                    "logits": "MoE router logits [tokens, num_experts]",
                    "probs": "MoE router softmax probabilities (fp32) [tokens, num_experts]",
                    "topk_indices": "MoE router top-k expert indices [tokens, num_experts_per_tok]",
                    "topk_weights": "MoE router top-k weights, normalised [tokens, num_experts_per_tok]",
                }[key]

        if idx in probe.indexer:
            out[f"qsa.{idx}.topk_indices"] = probe.indexer[idx]
            desc[f"qsa.{idx}.topk_indices"] = (
                "QSA indexer selection: physical KV indices per query, "
                "[batch, queries, indexer_budget + indexer_compress_ratio - 1]; -1 == not selected"
            )
            groups = selected_group_indices(
                probe.indexer[idx], text_config.indexer_budget, text_config.indexer_compress_ratio
            )
            out[f"qsa.{idx}.selected_groups"] = groups
            desc[f"qsa.{idx}.selected_groups"] = (
                "QSA indexer selection expressed as compression-group indices "
                "[batch, queries, indexer_budget // indexer_compress_ratio]"
            )

    for idx, ids in probe.ngram_ids.items():
        out[f"ple.ngram_ids.layer{idx}"] = ids
        desc[f"ple.ngram_ids.layer{idx}"] = (
            "PLE n-gram embedding row ids actually gathered [batch, seq_len, (ngram_size-1)*heads_per_ngram]"
        )
    for idx, emb in probe.ngram_embed.items():
        out[f"ple.ngram_embeddings.layer{idx}"] = emb
        desc[f"ple.ngram_embeddings.layer{idx}"] = (
            "PLE n-gram embeddings [batch, seq_len, ple_embed_dim]"
        )

    collect_cache_tensors(model, cache, "", out, desc, layer_types)
    collect_gdn_tensors(probe, "", out, desc)
    collect_moe_tensors(probe, "", out, desc)
    return out, desc


# ---------------------------------------------------------------------------
# incremental decode
# ---------------------------------------------------------------------------
def run_decode(
    model,
    probe: OracleProbe,
    prefill_ids: torch.Tensor,
    num_steps: int,
) -> tuple[dict, dict, dict]:
    """Prefill, then run ``num_steps`` single-token decodes.

    Returns ``(tensors, descriptions, checks)`` where ``checks`` holds the
    prefill-then-decode vs. single-shot comparison.
    """
    probe.reset()
    out: dict[str, torch.Tensor] = {}
    desc: dict[str, str] = {}

    text_model = model.model.language_model
    text_config = text_model.config
    layer_types = list(text_config.layer_types)

    out["prefill.input_ids"] = prefill_ids
    desc["prefill.input_ids"] = "Prefill token ids [batch, prefill_len]"

    with torch.no_grad():
        prefill = model(input_ids=prefill_ids, use_cache=True)
    out["prefill.logits"] = prefill.logits
    desc["prefill.logits"] = "Prefill logits [batch, prefill_len, vocab_size]"

    cache = prefill.cache
    collect_cache_tensors(model, cache, "prefill.", out, desc, layer_types)
    collect_gdn_tensors(probe, "prefill.", out, desc)

    next_id = prefill.logits[:, -1:].argmax(dim=-1)
    generated: list[torch.Tensor] = []
    step_logits: list[torch.Tensor] = []

    for step in range(num_steps):
        probe.reset()
        with torch.no_grad():
            outputs = model(input_ids=next_id, cache=cache, use_cache=True)
        cache = outputs.cache
        step_logits.append(outputs.logits)

        prefix = f"step.{step}."
        out[f"{prefix}input_ids"] = next_id
        desc[f"{prefix}input_ids"] = "Token fed to this decode step [batch, 1]"
        out[f"{prefix}logits"] = outputs.logits
        desc[f"{prefix}logits"] = "Decode-step logits [batch, 1, vocab_size]"

        for idx in range(len(layer_types)):
            if idx in probe.layer_out:
                out[f"{prefix}layer.{idx}.hidden_out"] = probe.layer_out[idx]
                desc[f"{prefix}layer.{idx}.hidden_out"] = (
                    "Decoder layer output [batch, 1, hc_count*hidden_size]"
                )
            if idx in probe.mlp_out:
                out[f"{prefix}layer.{idx}.mlp_out"] = probe.mlp_out[idx]
                desc[f"{prefix}layer.{idx}.mlp_out"] = (
                    "MoE block output [batch, 1, hidden_size]"
                )
            if idx in probe.router:
                out[f"{prefix}router.{idx}.topk_indices"] = probe.router[idx]["topk_indices"]
                desc[f"{prefix}router.{idx}.topk_indices"] = "MoE router top-k expert indices [batch, top_k]"
                out[f"{prefix}router.{idx}.topk_weights"] = probe.router[idx]["topk_weights"]
                desc[f"{prefix}router.{idx}.topk_weights"] = "MoE router top-k weights [batch, top_k]"
            if idx in probe.indexer:
                out[f"{prefix}qsa.{idx}.topk_indices"] = probe.indexer[idx]
                desc[f"{prefix}qsa.{idx}.topk_indices"] = (
                    "QSA indexer selection [batch, 1, indexer_budget + indexer_compress_ratio - 1]"
                )
        for idx, ids in probe.ngram_ids.items():
            out[f"{prefix}ple.ngram_ids.layer{idx}"] = ids
            desc[f"{prefix}ple.ngram_ids.layer{idx}"] = "PLE n-gram row ids [batch, 1, ngram_heads]"

        collect_cache_tensors(model, cache, prefix, out, desc, layer_types)
        collect_gdn_tensors(probe, prefix, out, desc)
        collect_moe_tensors(probe, prefix, out, desc)

        generated.append(next_id)
        next_id = outputs.logits[:, -1:].argmax(dim=-1)

    out["decode.input_ids"] = torch.cat(generated, dim=1)
    desc["decode.input_ids"] = "All decode-step input tokens, in order [batch, num_steps]"

    # Self-check: prefill + decode must equal a single-shot forward of the same
    # token sequence.  The decode steps produce the logits for sequence positions
    # `prefill_len .. prefill_len + num_steps - 1`.
    checks: dict[str, Any] = {}
    full_ids = torch.cat([prefill_ids, out["decode.input_ids"]], dim=1)
    probe.reset()
    with torch.no_grad():
        single = model(input_ids=full_ids, use_cache=True)
    ref_logits = single.logits[:, prefill_ids.shape[1] :, :]
    dec_logits = torch.cat(step_logits, dim=1)
    diff = (ref_logits.float() - dec_logits.float()).abs()
    checks["prefill_decode_vs_single_shot"] = {
        "tokens_compared": int(diff.shape[1]),
        "max_abs_diff": float(diff.max().item()),
        "mean_abs_diff": float(diff.mean().item()),
        "bitwise_equal": bool(torch.equal(ref_logits, dec_logits)),
    }
    return out, desc, checks


# ---------------------------------------------------------------------------
# artifact writing
# ---------------------------------------------------------------------------
def write_artifact(out_dir: str, stem: str, tensors: dict, desc: dict) -> dict:
    """Write ``<stem>.safetensors`` + ``<stem>.json`` and return the manifest."""
    storage: dict[str, torch.Tensor] = {}
    manifest: dict[str, Any] = {}
    for name, tensor in tensors.items():
        stored, native = _to_storage(tensor)
        storage[name] = stored
        manifest[name] = {
            "dtype": _dtype_name(stored.dtype),
            "shape": list(stored.shape),
            "upstream_dtype": native,
            "description": desc.get(name, ""),
        }
    save_file(storage, os.path.join(out_dir, f"{stem}.safetensors"))
    with open(os.path.join(out_dir, f"{stem}.json"), "w") as fh:
        json.dump({"tensors": manifest}, fh, indent=2)
    return manifest


def _versions() -> dict:
    import transformers

    info = {
        "transformers_version": transformers.__version__,
        "transformers_path": os.path.dirname(transformers.__file__),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    try:
        from transformers.utils import import_utils

        commit = getattr(import_utils, "_transformers_commit", None)
        if commit:
            info["transformers_commit"] = commit
    except Exception:  # pragma: no cover - best effort only
        pass
    return info


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="checkpoint directory (HF layout)")
    parser.add_argument("--out", required=True, help="output directory for the golden tensors")
    parser.add_argument("--dtype", default="bfloat16",
                        choices=["bfloat16", "float32", "bf16", "fp32"],
                        help="checkpoint/compute dtype ('bf16' == 'bfloat16', 'fp32' == 'float32')")
    parser.add_argument("--seq-len", type=int, action="append", default=None,
                        help="sequence length(s) to run; repeatable (default: 48 and 300)")
    parser.add_argument("--decode-steps", type=int, default=DEFAULT_DECODE_STEPS)
    parser.add_argument("--prefill-len", type=int, default=DEFAULT_PREFILL_LEN)
    parser.add_argument("--device", default="cuda", help="compute device for the model ('cuda' or 'cpu')")
    parser.add_argument("--device-map", default=None,
                        help="accelerate device map for from_pretrained (e.g. 'auto', 'cpu'); "
                             "default: load on --device")
    parser.add_argument("--attn-impl", default=None, help="attn_implementation override (eager/sdpa)")
    parser.add_argument("--experts-impl", default="eager",
                        help="MoE experts implementation (default: eager = reference loop)")
    parser.add_argument("--seed", type=int, default=1234, help="seed for the synthetic token ids")
    parser.add_argument("--max-memory", default=None,
                        help="accelerate max_memory budget, e.g. '100GiB' (needed for the 114 GiB real checkpoint)")
    parser.add_argument("--preflight-only", action="store_true",
                        help="only report whether the checkpoint is complete, then exit")
    args = parser.parse_args(argv)

    preflight = check_checkpoint(args.model)
    print(f"[oracle] checkpoint: {json.dumps(preflight, indent=2)}")
    if args.preflight_only:
        return 0 if preflight["complete"] else 1

    args.dtype = {"bf16": "bfloat16", "fp32": "float32"}.get(args.dtype, args.dtype)
    seq_lens = args.seq_len if args.seq_len else list(DEFAULT_SEQ_LENS)
    os.makedirs(args.out, exist_ok=True)

    print(f"[oracle] loading {args.model} (dtype={args.dtype}) ...", flush=True)
    t0 = time.time()
    model = load_model(
        args.model,
        dtype=args.dtype,
        device_map=args.device_map,
        attn_impl=args.attn_impl,
        experts_impl=args.experts_impl,
        compute_device=args.device,
        max_memory=args.max_memory,
    )
    text_config = model.model.language_model.config
    device = model_device(model)
    print(f"[oracle] loaded in {time.time() - t0:.1f}s on {device}", flush=True)

    vocab_size = text_config.vocab_size
    eos_token_id = text_config.eos_token_id
    eos_token_id = eos_token_id[0] if isinstance(eos_token_id, list) else eos_token_id

    probe = OracleProbe(model)
    probe.install()

    run_manifest: dict[str, Any] = {
        "model_dir": os.path.abspath(args.model),
        "out_dir": os.path.abspath(args.out),
        "dtype": args.dtype,
        "compute_device": str(device),
        "device_map": args.device_map,
        "max_memory": args.max_memory,
        "checkpoint_preflight": preflight,
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "experts_implementation": args.experts_impl,
        "seq_lens": seq_lens,
        "decode_steps": args.decode_steps,
        "prefill_len": args.prefill_len,
        "seed": args.seed,
        "text_config": json.loads(text_config.to_json_string()),
        "versions": _versions(),
        "artifacts": {},
        "checks": {},
    }

    for seq_len in seq_lens:
        input_ids = make_input_ids(vocab_size, seq_len, args.seed, eos_token_id).to(device)
        print(f"[oracle] forward seq_len={seq_len} ...", flush=True)
        tensors, desc = run_forward(model, probe, input_ids)
        stem = f"forward_seq{seq_len}"
        manifest = write_artifact(args.out, stem, tensors, desc)
        run_manifest["artifacts"][stem] = {
            "safetensors": f"{stem}.safetensors",
            "json": f"{stem}.json",
            "num_tensors": len(manifest),
            "input_ids": input_ids[0].tolist(),
        }
        print(f"[oracle]   wrote {stem}.safetensors ({len(manifest)} tensors)", flush=True)

    # Incremental decode goldens.
    prefill_len = min(args.prefill_len, max(seq_lens))
    prefill_ids = make_input_ids(vocab_size, prefill_len, args.seed + 1, eos_token_id).to(device)
    print(f"[oracle] decode prefill_len={prefill_len} steps={args.decode_steps} ...", flush=True)
    tensors, desc, checks = run_decode(model, probe, prefill_ids, args.decode_steps)
    manifest = write_artifact(args.out, "decode", tensors, desc)
    run_manifest["artifacts"]["decode"] = {
        "safetensors": "decode.safetensors",
        "json": "decode.json",
        "num_tensors": len(manifest),
        "prefill_input_ids": prefill_ids[0].tolist(),
    }
    run_manifest["checks"]["decode"] = checks
    print(f"[oracle]   wrote decode.safetensors ({len(manifest)} tensors)", flush=True)
    print(f"[oracle]   prefill+decode vs single-shot: {checks['prefill_decode_vs_single_shot']}")

    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(run_manifest, fh, indent=2)
    print(f"[oracle] wrote {os.path.join(args.out, 'manifest.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
