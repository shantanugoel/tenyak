"""Build the tiny, randomly-initialised Qwen4-MoE checkpoint used by the oracle.

Usage::

    python -m tools.oracle.tiny_model --out tools/oracle/tiny-model

The saved directory is a plain Hugging Face checkpoint (``config.json`` +
``model.safetensors``), so the Rust loader can read it with exactly the same code
path it uses for the real 35B checkpoint.

Two layout details matter for the engine and are reproduced here on purpose:

* The PLE n-gram table is stored **sharded** as
  ``model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight``
  (``split_ngram_parts`` shards).  Upstream transformers writes this layout by
  reversing the ``Concatenate`` conversion op that it uses when *loading* the
  checkpoint, so ``save_pretrained`` produces the same names the real checkpoint has.
* ``config.json`` stores ``layer_types`` with ``"full_attention"`` for the indexed
  layers only if the config was written by hand; ``save_pretrained`` stores the
  post-processed spelling ``"indexed_attention"``.  Both must be accepted by the
  Rust loader.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import torch

from tools.oracle.config import TINY_SEED, TINY_VOCAB_SIZE, tiny_config


def build_tiny_model(dtype: str = "bfloat16"):
    """Instantiate the tiny model with a fixed seed (deterministic weights).

    Two upstream details are handled here, both of which change the numbers:

    1. ``post_init()`` does **not** cast every parameter to the config dtype --
       ``lm_head.weight`` stays fp32 -- which makes ``lm_head(hidden_states)``
       raise a dtype mismatch at forward time for a bf16 model.  The saved
       checkpoint has the same fp32 -> bf16 cast applied by ``save_pretrained``.

    2. ``nn.Module.to(dtype)`` casts *buffers* as well as parameters.  The rotary
       embedding keeps ``inv_freq`` / ``original_inv_freq`` as **non-persistent
       fp32 buffers**, so ``model.to(torch.bfloat16)`` would round the RoPE
       inverse frequencies to bf16 and silently change every logit.
       ``from_pretrained(..., dtype="bfloat16")`` never touches non-persistent
       buffers, so the reference model must only cast its *parameters* to match
       what the engine will read from the checkpoint.
    """
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration

    config = tiny_config(dtype=dtype)
    torch.manual_seed(TINY_SEED)
    model = Qwen4MoeForConditionalGeneration(config)
    torch_dtype = getattr(torch, dtype)
    with torch.no_grad():
        for param in model.parameters():
            if param.is_floating_point() and param.dtype != torch_dtype:
                param.data = param.data.to(torch_dtype)
    return model


def describe_checkpoint(model_dir: str) -> list[dict]:
    """Return ``[{name, shape, dtype, bytes}, ...]`` for every tensor in ``model_dir``."""
    from safetensors import safe_open

    entries: list[dict] = []
    for filename in sorted(os.listdir(model_dir)):
        if not filename.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(model_dir, filename), framework="pt") as f:
            for name in f.keys():
                slice_ = f.get_slice(name)
                shape = list(slice_.get_shape())
                dtype = slice_.get_dtype()
                numel = 1
                for dim in shape:
                    numel *= dim
                itemsize = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}.get(dtype, 4)
                entries.append(
                    {
                        "name": name,
                        "shape": shape,
                        "dtype": dtype,
                        "numel": numel,
                        "bytes": numel * itemsize,
                        "file": filename,
                    }
                )
    entries.sort(key=lambda e: e["name"])
    return entries


def save_tiny_model(out_dir: str, dtype: str = "bfloat16", verify: bool = True) -> list[dict]:
    """Build, save and (optionally) round-trip verify the tiny checkpoint."""
    os.makedirs(out_dir, exist_ok=True)
    model = build_tiny_model(dtype=dtype)
    model.save_pretrained(out_dir, safe_serialization=True)

    entries = describe_checkpoint(out_dir)
    with open(os.path.join(out_dir, "tensors.txt"), "w") as fh:
        for entry in entries:
            fh.write(
                f"{entry['name']}\tshape={entry['shape']}\tdtype={entry['dtype']}\t"
                f"numel={entry['numel']}\tbytes={entry['bytes']}\n"
            )
    with open(os.path.join(out_dir, "tensors.json"), "w") as fh:
        json.dump(entries, fh, indent=2)

    # The repository's root .gitignore excludes `*.safetensors`; re-include the
    # tiny checkpoint so it stays tracked next to its config.
    with open(os.path.join(out_dir, ".gitignore"), "w") as fh:
        fh.write("!*.safetensors\n")

    if verify:
        _verify_roundtrip(out_dir, dtype=dtype)
    return entries


def _verify_roundtrip(out_dir: str, dtype: str = "bfloat16") -> None:
    """Reload the saved checkpoint and assert it reproduces the reference model.

    Note on dtypes: ``lm_head.weight`` stays **fp32** in the freshly constructed
    model (``post_init`` does not cast it), but ``save_pretrained`` writes it in the
    config dtype (bf16).  The on-disk checkpoint is the source of truth for the
    engine, so the comparison is done in the checkpoint dtype and the logits of the
    reference and the reloaded model are compared bit-for-bit.
    """
    from safetensors.torch import load_file

    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration

    torch.manual_seed(TINY_SEED)
    reference = build_tiny_model(dtype=dtype)
    reference_state = reference.state_dict()

    reloaded = Qwen4MoeForConditionalGeneration.from_pretrained(
        out_dir, dtype=dtype, low_cpu_mem_usage=True, use_kernels=False
    )
    reloaded_state = reloaded.state_dict()

    if set(reference_state) != set(reloaded_state):
        only_ref = sorted(set(reference_state) - set(reloaded_state))
        only_new = sorted(set(reloaded_state) - set(reference_state))
        raise AssertionError(f"state_dict mismatch: only_reference={only_ref[:5]} only_reloaded={only_new[:5]}")

    torch_dtype = getattr(torch, dtype)
    for name, ref in reference_state.items():
        got = reloaded_state[name]
        if not torch.equal(ref.to(torch_dtype), got.to(torch_dtype)):
            raise AssertionError(f"tensor mismatch after round-trip: {name}")

    # The n-gram table is stored sharded; make sure the shards concatenate back to
    # exactly the runtime embedding.
    shard_names = sorted(n for n in reloaded_state if "ngram_embedding.shard_" in n)
    if shard_names:
        shards = [reloaded_state[n] for n in shard_names]
        joined = torch.cat(shards, dim=0)
        runtime = reloaded_state["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"]
        if not torch.equal(joined, runtime):
            raise AssertionError("ngram shard concatenation does not match the runtime embedding")
        print(f"[tiny_model] ngram shards: {len(shards)} -> {list(joined.shape)}")

    # Sanity: the raw file on disk must contain the shard names.
    on_disk = load_file(os.path.join(out_dir, "model.safetensors"))
    assert any("ngram_embedding.shard_" in n for n in on_disk), "expected sharded n-gram layout on disk"

    # End-to-end: the reloaded checkpoint must reproduce the reference logits exactly.
    ids = torch.arange(0, 48).unsqueeze(0) % TINY_VOCAB_SIZE
    reference.eval()
    reloaded.eval()
    with torch.no_grad():
        ref_logits = reference(input_ids=ids).logits
        new_logits = reloaded(input_ids=ids).logits
    if not torch.equal(ref_logits, new_logits):
        raise AssertionError(
            f"logits differ after round-trip: max|diff|={(ref_logits - new_logits).abs().max().item():.3e}"
        )
    print(f"[tiny_model] round-trip OK ({len(on_disk)} tensors on disk, logits identical)")


def write_stacked_expert_variant(src_dir: str, dst_dir: str) -> list[dict]:
    """Rewrite a ``save_pretrained`` checkpoint with the *real* checkpoint's expert layout.

    ``save_pretrained`` writes the routed experts as one tensor per expert
    (``mlp.experts.{i}.gate_proj.weight`` ...) because it reverses the
    ``MergeModulelist``/``Concatenate`` conversion op that upstream uses when
    *loading* per-expert checkpoints.  The released ``Qwen/Qwen4-35B-A3B``
    checkpoint instead stores them **stacked**:

    * ``mlp.experts.gate_up_proj`` -> ``[num_experts, 2 * moe_intermediate_size, hidden_size]``
      (rows ``[0:moe_intermediate_size]`` are the gate projection, the rest the up projection)
    * ``mlp.experts.down_proj``   -> ``[num_experts, hidden_size, moe_intermediate_size]``

    The Rust loader must support the stacked layout (that is what the real
    checkpoint uses), so we emit this variant as well.
    """
    import re

    from safetensors.torch import load_file, save_file

    os.makedirs(dst_dir, exist_ok=True)
    tensors = load_file(os.path.join(src_dir, "model.safetensors"))

    pattern = re.compile(r"^(?P<prefix>.*\.mlp\.experts)\.(?P<idx>\d+)\.(?P<part>gate_proj|up_proj|down_proj)\.weight$")
    per_layer: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
    passthrough: dict[str, torch.Tensor] = {}

    for name, tensor in tensors.items():
        match = pattern.match(name)
        if match is None:
            passthrough[name] = tensor
            continue
        layer = match.group("prefix")
        idx = int(match.group("idx"))
        per_layer.setdefault(layer, {}).setdefault(idx, {})[match.group("part")] = tensor

    for layer, experts in per_layer.items():
        order = sorted(experts)
        gate_up = torch.stack([torch.cat([experts[i]["gate_proj"], experts[i]["up_proj"]], dim=0) for i in order])
        down = torch.stack([experts[i]["down_proj"] for i in order])
        passthrough[f"{layer}.gate_up_proj"] = gate_up.contiguous()
        passthrough[f"{layer}.down_proj"] = down.contiguous()

    save_file(passthrough, os.path.join(dst_dir, "model.safetensors"))
    for name in ("config.json", "generation_config.json"):
        src = os.path.join(src_dir, name)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(dst_dir, name))

    entries = describe_checkpoint(dst_dir)
    with open(os.path.join(dst_dir, "tensors.txt"), "w") as fh:
        for entry in entries:
            fh.write(
                f"{entry['name']}\tshape={entry['shape']}\tdtype={entry['dtype']}\t"
                f"numel={entry['numel']}\tbytes={entry['bytes']}\n"
            )
    with open(os.path.join(dst_dir, "tensors.json"), "w") as fh:
        json.dump(entries, fh, indent=2)
    with open(os.path.join(dst_dir, ".gitignore"), "w") as fh:
        fh.write("!*.safetensors\n")
    return entries


def _verify_stacked_variant(src_dir: str, dst_dir: str) -> None:
    """The stacked variant must load back to exactly the same weights."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration

    a = Qwen4MoeForConditionalGeneration.from_pretrained(
        src_dir, dtype="bfloat16", low_cpu_mem_usage=True, use_kernels=False
    ).state_dict()
    b = Qwen4MoeForConditionalGeneration.from_pretrained(
        dst_dir, dtype="bfloat16", low_cpu_mem_usage=True, use_kernels=False
    ).state_dict()
    if set(a) != set(b):
        raise AssertionError(f"stacked variant key mismatch: {sorted(set(a) ^ set(b))[:5]}")
    for name in a:
        if not torch.equal(a[name].to(torch.bfloat16), b[name].to(torch.bfloat16)):
            raise AssertionError(f"stacked variant value mismatch: {name}")
    print("[tiny_model] stacked-expert variant matches the save_pretrained checkpoint")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="tools/oracle/tiny-model", help="output directory")
    parser.add_argument("--stacked-out", default="tools/oracle/tiny-model-stacked",
                        help="second output directory using the real checkpoint's stacked expert layout")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--no-verify", action="store_true", help="skip the reload round-trip check")
    args = parser.parse_args(argv)

    entries = save_tiny_model(args.out, dtype=args.dtype, verify=not args.no_verify)

    total_bytes = sum(e["bytes"] for e in entries)
    print(f"[tiny_model] wrote {len(entries)} tensors ({total_bytes / 1024**2:.2f} MiB) to {args.out}")
    width = max(len(e["name"]) for e in entries)
    for entry in entries:
        print(f"  {entry['name']:<{width}}  {str(entry['shape']):<22} {entry['dtype']}")

    if args.stacked_out:
        stacked = write_stacked_expert_variant(args.out, args.stacked_out)
        print(f"[tiny_model] wrote {len(stacked)} tensors to {args.stacked_out} (stacked expert layout)")
        if not args.no_verify:
            _verify_stacked_variant(args.out, args.stacked_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
