#!/usr/bin/env python3
"""Write PyTorch reference bytes for storecheck (all tiny tensors or a real sample)."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import re

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tiny import quantize_weight_mxfp8


def reference(model: Path, sample: bool) -> dict[str, torch.Tensor]:
    index = json.loads((model / "consolidated.safetensors.index.json").read_text())["weight_map"]
    result = {}
    with ExitStack() as stack:
        files = {f: stack.enter_context(safe_open(model / f, framework="pt")) for f in set(index.values())}

        def read(name, rows=None):
            file = files[index[name]]
            return file.get_tensor(name) if rows is None else file.get_slice(name)[:rows]

        stacks = {
            "attention.input": ["attention." + s for s in ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta")],
            "attention.conv1d": [f"attention.{q}_conv1d" for q in "qkv"],
            "moe_input": ["gate", "routed_expert_down_proj"],
            "attention.indexer.wk_weights": ["attention.indexer.wk", "attention.indexer.weights_proj"],
        }
        stack_parts = set()
        for dst, parts in stacks.items():
            suffix = parts[0] + ".weight"
            prefixes = sorted({
                n.removesuffix(suffix) for n in index
                if n.startswith("layers.") and n.endswith(suffix)
                and all(n.removesuffix(suffix) + p + ".weight" in index for p in parts)
            })
            for i, prefix in enumerate(prefixes):
                names = [prefix + part + ".weight" for part in parts]
                stack_parts.update(names)
                if not sample or i == 0:
                    result[prefix + dst + ".weight"] = torch.cat([read(n) for n in names])

        experts = {}
        for name in sorted(index):
            hit = re.fullmatch(r"(layers\.\d+\.experts)\.(\d+)\.(w[12]\.weight(?:_scale)?)", name)
            if hit:
                prefix, expert, part = hit.groups()
                experts.setdefault((prefix, part), {})[int(expert)] = name
        first_experts = min(prefix for prefix, _ in experts)
        for (prefix, part), tensors in experts.items():
            if sample and prefix != first_experts:
                continue
            ids = sorted(tensors)[:11] if sample else sorted(tensors)
            result[f"{prefix}.{part}"] = torch.stack([read(tensors[e]) for e in ids])

        sampled = set()
        for name in sorted(index):
            if not name.startswith(("layers.", "tok_embeddings.", "output.", "norm.", "wide_residual_readout.")):
                continue
            if name in stack_parts or ".experts." in name or name.endswith(".qscale_weight"):
                continue
            # One of each projection, norm, bias, or connection role.
            kind = re.sub(r"^layers\.\d+\.", "", name)
            if sample and kind in sampled:
                continue
            sampled.add(kind)
            scale = name.removesuffix(".weight") + ".qscale_weight"
            if scale in index:
                w, s = read(name), read(scale)
                q, _ = quantize_weight_mxfp8(w, s)
                result[name] = q.reshape(w.shape)
                result[name + "_scale"] = ((s.view(torch.int32) >> 23) & 255).to(torch.uint8)
            else:
                rows = 8 if sample and name in ("tok_embeddings.weight", "output.weight") else None
                result[name] = read(name, rows).clone()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    tensors = reference(args.model, args.sample)
    args.output.mkdir(exist_ok=True, parents=True)
    save_file(tensors, args.output / "model.safetensors")
    print(f"Wrote {len(tensors)} PyTorch reference tensors to {args.output}.")


if __name__ == "__main__":
    main()
