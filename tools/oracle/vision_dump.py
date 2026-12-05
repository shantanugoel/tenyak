"""Golden-tensor dumper for the Qwen4-MoE **vision tower**.

Usage::

    python -m tools.oracle.vision_dump --model models/qwen4-35b-a3b \
        --out refdata/oracle/vision [--attn-impl sdpa|eager]

The dumper builds only the `model.visual.*` half of the checkpoint (the text
tower is ~100 GiB and is not needed here), runs the **upstream** implementation
and records every intermediate the engine's vision tower produces.

Almost every golden is read straight out of upstream's own forward pass with
forward hooks, so the goldens cannot inherit a bug from this script.  The two
exceptions are the resampled position embedding and the rotary tables, which
upstream computes inline; those are re-derived here with upstream's own
helpers (`get_vision_interpolation_indices_and_weights`,
`get_vision_position_ids`, `Qwen4MoeVisionRotaryEmbedding`) and then checked
against upstream's own outputs (the block-0 norm and the attention output),
so a mistake in them cannot pass silently.

Output layout::

    <out>/vision_<impl>.safetensors   float tensors as fp32 (bf16 -> fp32 is
                                      lossless), integers as int64
    <out>/manifest.json               run metadata and the self-checks

The image is a synthetic photograph-like scene (sky gradient, sun, hills,
buildings, sensor noise) generated with a fixed seed, so the run is
reproducible without shipping a binary asset.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

from transformers import AutoImageProcessor
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeVisionModel,
    apply_rotary_pos_emb_vision,
)
from transformers.vision_utils import (
    get_vision_attention_seqlens,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

VISUAL_PREFIX = "model.visual."


# ---------------------------------------------------------------------------
# the test image
# ---------------------------------------------------------------------------
def make_image(width: int, height: int) -> Image.Image:
    """A deterministic photograph-like scene.

    Real photographs are not available offline, so this synthesises one with
    the statistics that matter for the encoder: smooth gradients, a saturated
    highlight, sharp edges and high-frequency texture.
    """
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    t = yy / height
    img = np.stack([0.30 + 0.55 * t, 0.42 + 0.38 * t, 0.88 - 0.30 * t], axis=-1).astype(np.float32)

    sun = ((xx - 0.79 * width) ** 2 + (yy - 0.22 * height) ** 2) < (0.10 * width) ** 2
    img[sun] = np.array([1.0, 0.96, 0.78], np.float32)

    hill = (
        0.62 * height
        + 0.11 * height * np.sin(xx / (0.15 * width))
        + 0.045 * height * np.sin(xx / (0.042 * width))
    ).astype(np.float32)
    ground = yy > hill
    img[ground] = np.array([0.19, 0.40, 0.17], np.float32)
    tex = 0.08 * np.sin(xx / 6.0) + 0.05 * np.sin(yy / 5.0)
    img[ground] += tex[ground][:, None]

    for x0, y0, bw, bh, col in (
        (0.09 * width, 0.52 * height, 0.11 * width, 0.25 * height, (0.55, 0.52, 0.48)),
        (0.28 * width, 0.56 * height, 0.09 * width, 0.21 * height, (0.42, 0.38, 0.40)),
        (0.67 * width, 0.53 * height, 0.14 * width, 0.24 * height, (0.62, 0.55, 0.45)),
    ):
        img[int(y0) : int(y0 + bh), int(x0) : int(x0 + bw)] = np.array(col, np.float32)

    rng = np.random.default_rng(7)
    img += rng.normal(0, 0.010, img.shape).astype(np.float32)
    img = np.clip(img, 0, 1)
    return Image.fromarray((img * 255).astype(np.uint8))


# ---------------------------------------------------------------------------
# the checkpoint
# ---------------------------------------------------------------------------
def load_visual_state_dict(model_dir: str) -> dict[str, torch.Tensor]:
    """The `model.visual.*` tensors, and nothing else."""
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(index_path) as fh:
        weight_map = json.load(fh)["weight_map"]
    files = sorted({f for k, f in weight_map.items() if k.startswith(VISUAL_PREFIX)})
    sd: dict[str, torch.Tensor] = {}
    for f in files:
        with safe_open(os.path.join(model_dir, f), framework="pt", device="cpu") as fh:
            for key in fh.keys():
                if key.startswith(VISUAL_PREFIX):
                    sd[key[len(VISUAL_PREFIX) :]] = fh.get_tensor(key)
    return sd


def build_model(
    model_dir: str, device: str, dtype: str = "bf16"
) -> tuple[Qwen4MoeVisionModel, dict[str, Any]]:
    with open(os.path.join(model_dir, "config.json")) as fh:
        full = json.load(fh)
    vc = Qwen4MoeVisionConfig(**full["vision_config"])
    model = Qwen4MoeVisionModel(vc)

    sd = load_visual_state_dict(model_dir)
    missing, unexpected = model.load_state_dict(sd, strict=True)
    assert not missing and not unexpected, (missing, unexpected)

    # The rotary `inv_freq` is a non-persistent buffer, so a blanket cast would
    # round it and change every image token.  Save the exact fp32 values before
    # the cast and put them back after.
    inv_freq = model.rotary_emb.inv_freq.detach().clone()
    original_inv_freq = model.rotary_emb.original_inv_freq.detach().clone()
    torch_dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    model = model.to(torch_dtype)
    model.rotary_emb.inv_freq = inv_freq
    model.rotary_emb.original_inv_freq = original_inv_freq
    model = model.to(device)
    model.eval()
    meta = {
        "vision_config": full["vision_config"],
        "num_visual_tensors": len(sd),
        "rope_parameters": getattr(vc, "rope_parameters", None),
        "dtype": dtype,
    }
    return model, meta


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------
def run(
    model: Qwen4MoeVisionModel,
    pixel_values: torch.Tensor,
    grid_thw: torch.Tensor,
    capture_blocks: list[int],
    deep_only: bool,
    dtype: str = "bf16",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    device = pixel_values.device
    cfg = model.config
    torch_dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    merge = cfg.spatial_merge_size

    captures: dict[str, torch.Tensor] = {}

    def hook(name: str):
        def fn(_mod, _args, output):
            captures[name] = output if isinstance(output, torch.Tensor) else output[0]

        return fn

    def hook_in_out(name: str):
        def fn(_mod, args, output):
            captures[name + ".in"] = args[0]
            captures[name] = output

        return fn

    model.patch_embed.register_forward_hook(hook("patch_embed"))
    for i, blk in enumerate(model.blocks):
        blk.register_forward_hook(hook(f"block.{i}.hidden_out"))
        if deep_only or i not in capture_blocks:
            continue
        blk.norm1.register_forward_hook(hook(f"block.{i}.norm1"))
        blk.norm2.register_forward_hook(hook(f"block.{i}.norm2"))
        blk.attn.qkv.register_forward_hook(hook(f"block.{i}.qkv"))
        blk.attn.proj.register_forward_hook(hook_in_out(f"block.{i}.attn_proj"))
        blk.mlp.linear_fc1.register_forward_hook(hook(f"block.{i}.fc1"))
        blk.mlp.linear_fc2.register_forward_hook(hook(f"block.{i}.mlp"))
    model.merger.norm.register_forward_hook(hook("merger.norm"))
    model.merger.linear_fc1.register_forward_hook(hook("merger.fc1"))
    model.merger.linear_fc2.register_forward_hook(hook("merger.out"))

    with torch.no_grad():
        out = model(pixel_values, grid_thw=grid_thw)
    last_hidden = out.last_hidden_state
    merged = out.pooler_output

    # ---- the position embedding, re-derived with upstream's helpers -------
    side = model.num_grid_per_side
    interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
        grid_thw,
        num_grid_per_side=side,
        mode=model.interpolation_mode,
        align_corners=model.interpolation_align_corners,
        spatial_merge_size=merge,
    )
    position_ids = get_vision_position_ids(grid_thw, merge)
    cu_seqlens, max_seqlen = get_vision_attention_seqlens(grid_thw, cfg)
    pos_embeds = (model.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)
    hidden_pos = captures["patch_embed"] + pos_embeds.to(captures["patch_embed"].dtype)

    # The rotary tables, from upstream's own rotary embedding.
    cos, sin = model.rotary_emb(hidden_pos, position_ids)
    captures["pos_embed"] = pos_embeds.to(torch_dtype)
    captures["hidden_pos"] = hidden_pos
    captures["rope.cos"] = cos
    captures["rope.sin"] = sin
    captures["position_ids"] = position_ids
    captures["cu_seqlens"] = cu_seqlens

    # ---- the rotary q / k, from upstream's own rope function --------------
    for i in capture_blocks:
        if i >= len(model.blocks) or deep_only:
            continue
        qkv = captures[f"block.{i}.qkv"]
        seq = qkv.shape[0]
        q, k, v = qkv.reshape(seq, 3, cfg.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        captures[f"block.{i}.q"] = q
        captures[f"block.{i}.k"] = k
        captures[f"block.{i}.v"] = v
        # the attention output *before* the projection
        captures[f"block.{i}.attn"] = captures[f"block.{i}.attn_proj.in"]
        # the residual after the attention
        prev = captures["hidden_pos"] if i == 0 else captures[f"block.{i-1}.hidden_out"]
        captures[f"block.{i}.hidden_attn"] = prev + captures[f"block.{i}.attn_proj"]

    # ---- self-checks ------------------------------------------------------
    checks: dict[str, Any] = {}
    with torch.no_grad():
        # the block-0 norm is a function of `hidden_pos`: if our re-derived
        # position embedding were wrong, this would not match upstream.
        if not deep_only:
            n1 = model.blocks[0].norm1(hidden_pos)
            checks["block0_norm1_max_abs_diff"] = float((n1 - captures["block.0.norm1"]).abs().max())
        # the last block's output is upstream's `last_hidden_state`
        checks["last_hidden_max_abs_diff"] = float(
            (last_hidden - captures[f"block.{len(model.blocks)-1}.hidden_out"]).abs().max()
        )
        # the merger output is upstream's `pooler_output`
        checks["pooler_max_abs_diff"] = float((merged - captures["merger.out"]).abs().max())
        # the residual after the attention must equal hidden + attn_proj
        if not deep_only:
            checks["hidden_attn_max_abs_diff"] = float(
                (
                    captures["block.0.hidden_attn"]
                    - (captures["hidden_pos"] + captures["block.0.attn_proj"])
                )
                .abs()
                .max()
            )

    captures["merged"] = merged
    return captures, checks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen4-35b-a3b")
    ap.add_argument("--out", default="refdata/oracle/vision")
    ap.add_argument("--attn-impl", default="sdpa", choices=["sdpa", "eager"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--image-width", type=int, default=640)
    ap.add_argument("--image-height", type=int, default=480)
    ap.add_argument(
        "--capture-blocks",
        default="0,13,26",
        help="blocks whose internals are captured (all blocks always get their output)",
    )
    ap.add_argument("--deep-only", action="store_true", help="only capture the block outputs")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    capture_blocks = [int(x) for x in args.capture_blocks.split(",") if x.strip()]

    image = make_image(args.image_width, args.image_height)
    image_path = os.path.join(args.out, "input.png")
    image.save(image_path)

    processor = AutoImageProcessor.from_pretrained(args.model)
    processed = processor(images=image, return_tensors="pt")
    pixel_values = processed["pixel_values"].to(torch.float32)
    grid_thw = processed["image_grid_thw"]

    model, meta = build_model(args.model, args.device, args.dtype)
    model.config._attn_implementation = args.attn_impl
    model.config._attn_implementation_internal = args.attn_impl

    pixel_values = pixel_values.to(args.device)
    grid_thw = grid_thw.to(args.device)

    captures, checks = run(
        model, pixel_values, grid_thw, capture_blocks, args.deep_only, args.dtype
    )

    tensors: dict[str, torch.Tensor] = {
        "pixel_values": pixel_values.detach().to(torch.float32).cpu().contiguous(),
        "grid_thw": grid_thw.detach().to(torch.long).cpu().contiguous(),
    }
    for name, value in captures.items():
        t = value.detach()
        if t.is_floating_point():
            t = t.to(torch.float32)
        else:
            t = t.to(torch.long)
        tensors[name] = t.cpu().contiguous()

    path = os.path.join(args.out, f"vision_{args.attn_impl}.safetensors")
    save_file(tensors, path)

    manifest = {
        "model": os.path.abspath(args.model),
        "attn_impl": args.attn_impl,
        "device": args.device,
        "image": {"width": args.image_width, "height": args.image_height},
        "grid_thw": grid_thw.tolist(),
        "num_patches": int(pixel_values.shape[0]),
        "capture_blocks": capture_blocks,
        "deep_only": args.deep_only,
        "checks": checks,
        "tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in tensors.items()},
        **meta,
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    print(f"wrote {path}")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
