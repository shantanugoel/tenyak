#!/usr/bin/env python3
"""PyTorch reference for NemoChonk's Pixtral image encoder and projector.

Usage::

    refdata/venv-oracle/bin/python -P tools/oracle/nemochonk/vision.py \
        --out refdata/nemochonk/tiny-vision

    refdata/venv-oracle/bin/python -P tools/oracle/nemochonk/vision.py --real \
        --model models/nemochonk-nano-95b-a7b \
        --fixtures crates/tenyak-engine/tests/fixtures/nemochonk_imgproc \
        --out refdata/nemochonk/real-vision

The tiny fixture writes a random BF16 encoder with the published consolidated
tensor names and structure and goldens for five image cases (square, non-square,
batch of two, and a 2x110 max-width grid) in both modes:

* ``fp32``: every computation in float32; no activation rounding.
* ``served``: BF16 weights and activations; every linear accumulates in fp32
  and rounds once to bf16; RMSNorm casts the normalised value to bf16 before
  multiplying by the bf16 weight; RoPE computes in fp32 and rounds to bf16;
  softmax is fp32 and P is rounded to bf16 before P*V; SiLU and GELU compute
  in fp32 and round once to bf16.

The real mode runs the published vision weights (only the 276 vision/
projector tensors are read from shard 3) on three images of the committed
preprocessing fixture, using the same two modes and the same golden fields.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

torch.set_num_threads(min(8, torch.get_num_threads()))

ROOT = Path(__file__).resolve().parents[3]
TINY_SEED = 20261219

# Tiny encoder geometry (the tensor names and topology match the real
# checkpoint; weights are random BF16).  image_size is the real 1540 so the
# 110x110 RoPE table and the 2x110 max-width case are exercised.
TINY_HIDDEN = 128
TINY_INTER = 256
TINY_LAYERS = 2
TINY_HEADS = 4
TINY_PATCH = 14
TINY_MERGE = 2
TINY_CHANNELS = 3
TINY_IMAGE_SIZE = 1540
TINY_TEXT_HIDDEN = 128

PHOTO_CASE = "photo_640x480"
REAL_DEFAULT_IMAGES = ("small_5x3", "odd_37x23", "very_wide_120x1", PHOTO_CASE)


def _load_tiny():
    path = Path(__file__).with_name("tiny.py")
    spec = importlib.util.spec_from_file_location("nemochonk_tiny_helpers", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load_tiny()


# ---------------------------------------------------------------------------
# Configuration / tensor layout
# ---------------------------------------------------------------------------

def _vision_config(params: dict[str, Any]) -> dict[str, Any]:
    vc = params["vision_encoder"]
    assert vc.get("mm_projector_id", "") == "patch_merge", "only patch_merge is supported"
    assert bool(vc.get("add_pre_mm_projector_layer_norm", False))
    assert not bool(vc.get("adapter_bias", False))
    assert bool(vc.get("projector_gelu_tanh_approximate", False))
    assert int(vc["num_channels"]) == 3
    return {
        "hidden": int(vc["hidden_size"]),
        "inter": int(vc["intermediate_size"]),
        "layers": int(vc["num_hidden_layers"]),
        "heads": int(vc["num_attention_heads"]),
        "patch": int(vc["patch_size"]),
        "merge": int(vc["spatial_merge_size"]),
        "channels": int(vc["num_channels"]),
        "image_size": int(vc["image_size"]),
        "max_image_size": int(vc["max_image_size"]),
        "rope_theta": float(vc["rope_theta"]),
        "text_hidden": int(params["dim"]),
        "eps": 1e-5,
    }


def _expected_shapes(cfg: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    h = cfg["hidden"]
    inter = cfg["inter"]
    p = cfg["patch"]
    c = cfg["channels"]
    m = cfg["merge"]
    txt = cfg["text_hidden"]
    shapes: dict[str, tuple[int, ...]] = {
        "vision_encoder.patch_conv.weight": (h, c, p, p),
        "vision_encoder.ln_pre.weight": (h,),
        "pre_mm_projector_norm.weight": (h,),
        "patch_merger.merging_layer.weight": (h, h * m * m),
        "vision_language_adapter.w_in.weight": (txt, h),
        "vision_language_adapter.w_out.weight": (txt, txt),
    }
    for i in range(cfg["layers"]):
        lp = f"vision_encoder.transformer.layers.{i}."
        shapes[lp + "attention.wq.weight"] = (h, h)
        shapes[lp + "attention.wk.weight"] = (h, h)
        shapes[lp + "attention.wv.weight"] = (h, h)
        shapes[lp + "attention.wo.weight"] = (h, h)
        shapes[lp + "attention_norm.weight"] = (h,)
        shapes[lp + "feed_forward.w1.weight"] = (inter, h)
        shapes[lp + "feed_forward.w2.weight"] = (h, inter)
        shapes[lp + "feed_forward.w3.weight"] = (inter, h)
        shapes[lp + "ffn_norm.weight"] = (h,)
    return shapes


def build_tiny_params() -> dict[str, Any]:
    params = T.build_tiny_params()
    vc = params["vision_encoder"]
    vc.update(
        {
            "intermediate_size": TINY_INTER,
            "num_hidden_layers": TINY_LAYERS,
            "num_attention_heads": TINY_HEADS,
            "mm_projector_id": "patch_merge",
            "spatial_merge_size": TINY_MERGE,
            "hidden_size": TINY_HIDDEN,
            "num_channels": TINY_CHANNELS,
            "image_size": TINY_IMAGE_SIZE,
            "max_image_size": TINY_IMAGE_SIZE,
            "patch_size": TINY_PATCH,
            "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": True,
            "adapter_bias": False,
            "projector_gelu_tanh_approximate": True,
        }
    )
    params["dim"] = TINY_TEXT_HIDDEN
    params["norm_eps"] = 1e-5
    return params


def build_tiny_vision_tensors(seed: int = TINY_SEED) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    sd: dict[str, torch.Tensor] = {}

    def r_bf16(shape: tuple[int, ...], std: float = 0.05) -> torch.Tensor:
        return (torch.randn(*shape, generator=g) * std).to(torch.bfloat16)

    def norm_bf16(n: int, mean: float = 1.0, std: float = 0.05) -> torch.Tensor:
        return (mean + torch.randn(n, generator=g) * std).to(torch.bfloat16)

    h = TINY_HIDDEN
    inter = TINY_INTER
    p = TINY_PATCH
    m = TINY_MERGE
    txt = TINY_TEXT_HIDDEN
    sd["vision_encoder.patch_conv.weight"] = r_bf16((h, TINY_CHANNELS, p, p), 0.05)
    sd["vision_encoder.ln_pre.weight"] = norm_bf16(h)
    for i in range(TINY_LAYERS):
        lp = f"vision_encoder.transformer.layers.{i}."
        sd[lp + "attention.wq.weight"] = r_bf16((h, h))
        sd[lp + "attention.wk.weight"] = r_bf16((h, h))
        sd[lp + "attention.wv.weight"] = r_bf16((h, h))
        sd[lp + "attention.wo.weight"] = r_bf16((h, h))
        sd[lp + "attention_norm.weight"] = norm_bf16(h)
        sd[lp + "feed_forward.w1.weight"] = r_bf16((inter, h))
        sd[lp + "feed_forward.w2.weight"] = r_bf16((h, inter))
        sd[lp + "feed_forward.w3.weight"] = r_bf16((inter, h))
        sd[lp + "ffn_norm.weight"] = norm_bf16(h)
    sd["pre_mm_projector_norm.weight"] = norm_bf16(h)
    sd["patch_merger.merging_layer.weight"] = r_bf16((h, h * m * m))
    sd["vision_language_adapter.w_in.weight"] = r_bf16((txt, h))
    sd["vision_language_adapter.w_out.weight"] = r_bf16((txt, txt))
    return sd


# ---------------------------------------------------------------------------
# Pure-PyTorch reference math
# ---------------------------------------------------------------------------

def precompute_freqs_cis_2d(
    dim: int,
    height: int,
    width: int,
    theta: float,
) -> torch.Tensor:
    """Reference `precompute_freqs_cis_2d` (pixtral.py:964-988), fp32."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    h = torch.arange(height)
    w = torch.arange(width)
    freqs_h = torch.outer(h, freqs[::2]).float()
    freqs_w = torch.outer(w, freqs[1::2]).float()
    freqs_2d = torch.cat(
        [
            freqs_h[:, None, :].repeat(1, width, 1),
            freqs_w[None, :, :].repeat(height, 1, 1),
        ],
        dim=-1,
    )
    return torch.polar(torch.ones_like(freqs_2d), freqs_2d)


def _apply_rotary_emb_vit(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference eager complex RoPE (pixtral.py:991-1001, 1023-1044)."""
    freqs = torch.view_as_complex(freqs_cis)[None, :, None, :]
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    xq_out = torch.view_as_real(xq_ * freqs).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


def pack_image_patches(
    images: list[torch.Tensor],
    patch_size: int,
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Reference `pack_image_patches` (pixtral.py:1824-1860)."""
    ch = images[0].shape[0]
    grid_sizes = []
    for image in images:
        assert image.ndim == 3 and image.shape[0] == ch
        _, h, w = image.shape
        assert h % patch_size == 0 and w % patch_size == 0, (h, w, patch_size)
        grid_sizes.append((h // patch_size, w // patch_size))
    counts = [r * c for r, c in grid_sizes]
    packed = torch.empty(
        (sum(counts), ch * patch_size * patch_size),
        dtype=images[0].dtype,
        device=images[0].device,
    )
    off = 0
    for image, (rows, cols), count in zip(images, grid_sizes, counts):
        source = (
            image[:, : rows * patch_size, : cols * patch_size]
            .reshape(ch, rows, patch_size, cols, patch_size)
            .permute(1, 3, 0, 2, 4)
        )
        packed[off : off + count].view(rows, cols, ch, patch_size, patch_size).copy_(source)
        off += count
    return packed, grid_sizes


def unpack_image_patches(
    patches: torch.Tensor,
    grids: list[tuple[int, int]],
    patch_size: int,
    channels: int,
) -> list[torch.Tensor]:
    """Inverse of pack_image_patches for fixture images."""
    images: list[torch.Tensor] = []
    off = 0
    for rows, cols in grids:
        count = rows * cols
        img = torch.empty(
            (channels, rows * patch_size, cols * patch_size), dtype=patches.dtype
        )
        img_view = (
            img.reshape(channels, rows, patch_size, cols, patch_size)
            .permute(1, 3, 0, 2, 4)
        )
        img_view.copy_(
            patches[off : off + count].reshape(rows, cols, channels, patch_size, patch_size)
        )
        images.append(img)
        off += count
    return images


class VisionOracleModel:
    """Reference math for one mode.  Weights in `tensors` are the stored BF16
    checkpoint values; fp32 mode casts them on first use."""

    def __init__(self, tensors: dict[str, torch.Tensor], params: dict[str, Any], mode: str):
        assert mode in ("fp32", "served"), mode
        self.mode = mode
        self.served = mode == "served"
        self.cfg = _vision_config(params)
        self.act_dtype = torch.bfloat16 if self.served else torch.float32
        self.t = tensors
        self._f32_cache: dict[str, torch.Tensor] = {}

        shapes = _expected_shapes(self.cfg)
        missing = sorted(set(shapes) - set(tensors))
        extra = sorted(set(tensors) - set(shapes))
        if missing or extra:
            raise SystemExit(
                f"vision tensor mismatch: missing {missing[:8]} extra {extra[:8]}"
            )
        for name, shape in shapes.items():
            if tuple(tensors[name].shape) != shape:
                raise SystemExit(
                    f"{name}: shape {tuple(tensors[name].shape)} != {shape}"
                )

        self.hidden = self.cfg["hidden"]
        self.inter = self.cfg["inter"]
        self.num_layers = self.cfg["layers"]
        self.num_heads = self.cfg["heads"]
        self.head_dim = self.hidden // self.num_heads
        self.patch = self.cfg["patch"]
        self.merge = self.cfg["merge"]
        self.channels = self.cfg["channels"]
        self.eps = self.cfg["eps"]
        self.patch_elems = self.channels * self.patch * self.patch
        self.max_patches = self.cfg["image_size"] // self.patch
        self.freqs_real = torch.view_as_real(
            precompute_freqs_cis_2d(
                self.head_dim,
                self.max_patches,
                self.max_patches,
                self.cfg["rope_theta"],
            )
        )

    # ---- basic ops -----------------------------------------------------

    def _w(self, name: str) -> torch.Tensor:
        w = self.t[name]
        if self.served:
            return w
        if w.dtype == torch.float32:
            return w
        cached = self._f32_cache.get(name)
        if cached is None:
            cached = w.to(torch.float32)
            self._f32_cache[name] = cached
        return cached

    def _linear_weight(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if self.served:
            y = x.to(torch.float32) @ w.to(torch.float32).T
            return y.to(torch.bfloat16)
        return x.to(torch.float32) @ w.to(torch.float32).T

    def _linear(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return self._linear_weight(x, self._w(name))

    def _rms_norm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        w = self._w(name)
        xf = x.to(torch.float32)
        variance = xf.pow(2).mean(dim=-1, keepdim=True)
        xn = xf * torch.rsqrt(variance + self.eps)
        if self.served:
            # vllm/ir/ops/layernorm.py:10-21: xn.to(weight.dtype) * weight,
            # then back to the input dtype.
            return (xn.to(torch.bfloat16) * w.to(torch.bfloat16)).to(torch.bfloat16)
        return xn * w.to(torch.float32)

    def _gelu_tanh(self, x: torch.Tensor) -> torch.Tensor:
        if self.served:
            return F.gelu(x.to(torch.float32), approximate="tanh").to(torch.bfloat16)
        return F.gelu(x.to(torch.float32), approximate="tanh")

    def _silu_mul(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if self.served:
            s = F.silu(gate.to(torch.float32)).to(torch.bfloat16)
            return (s.to(torch.float32) * up.to(torch.float32)).to(torch.bfloat16)
        return F.silu(gate.to(torch.float32)) * up.to(torch.float32)

    def _add(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self.served:
            return (a.to(torch.float32) + b.to(torch.float32)).to(torch.bfloat16)
        return a.to(torch.float32) + b.to(torch.float32)

    def _cast_act(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(self.act_dtype)

    def _rope(
        self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        freqs_cis = self.freqs_real[
            positions[:, 0].to(torch.long), positions[:, 1].to(torch.long)
        ]
        return _apply_rotary_emb_vit(q.unsqueeze(0), k.unsqueeze(0), freqs_cis)

    def _attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        patch_counts: list[int],
    ) -> torch.Tensor:
        """Full non-causal attention within each image, no cross-image mixing."""
        scale = 1.0 / math.sqrt(self.head_dim)
        outs = []
        off = 0
        for n in patch_counts:
            end = off + n
            qs = q[off:end].permute(1, 0, 2).to(torch.float32)  # [H, n, D]
            ks = k[off:end].permute(1, 0, 2).to(torch.float32)
            vs = v[off:end].permute(1, 0, 2).to(torch.float32)
            scores = (qs @ ks.transpose(-1, -2)) * scale
            p = torch.softmax(scores, dim=-1)
            if self.served:
                # FlashAttention/SDPA use a bf16 probability matrix for P*V;
                # accumulation is fp32 and the output is bf16 once.
                p = p.to(torch.bfloat16).to(torch.float32)
                o = (p @ vs).to(torch.bfloat16)
            else:
                o = p @ vs
            outs.append(o.permute(1, 0, 2))
            off = end
        assert off == q.shape[0]
        return torch.cat(outs, dim=0)

    def _merger_input(self, x: torch.Tensor, grids: list[tuple[int, int]]) -> torch.Tensor:
        """Reference PatchMerger.permute/get_sub_grids on patch features: each
        spatial_merge_size^2 block becomes one row in F.unfold order (feature
        dimension outer, block patch raster inner), not patch-major."""
        m = self.merge
        out = []
        off = 0
        for rows, cols in grids:
            n = rows * cols
            assert rows % m == 0 and cols % m == 0
            img = x[off : off + n].reshape(rows, cols, self.hidden)
            blocks = (
                img.reshape(rows // m, m, cols // m, m, self.hidden)
                .permute(0, 2, 1, 3, 4)
                .reshape((rows // m) * (cols // m), m * m, self.hidden)
                .permute(0, 2, 1)
                .reshape((rows // m) * (cols // m), self.hidden * m * m)
            )
            out.append(blocks)
            off += n
        assert off == x.shape[0]
        return torch.cat(out, dim=0)

    # ---- forward --------------------------------------------------------

    def forward_case(
        self,
        patches: torch.Tensor,
        grids: list[tuple[int, int]],
        dump: dict[str, torch.Tensor],
        prefix: str,
    ) -> dict[str, torch.Tensor]:
        """Run the tower/projector on packed patch rows [N, C*P*P] and record
        every requested value into `dump` under `prefix`."""
        patch_counts = [r * c for r, c in grids]
        merged_counts = [(r // self.merge) * (c // self.merge) for r, c in grids]
        n_patches = int(sum(patch_counts))
        assert patches.shape == (n_patches, self.patch_elems), (
            patches.shape,
            n_patches,
            self.patch_elems,
        )
        positions = torch.tensor(
            [
                [row, col]
                for rows, cols in grids
                for row in range(rows)
                for col in range(cols)
            ],
            dtype=torch.int64,
        )

        def put(name: str, value: torch.Tensor) -> None:
            dump[f"{prefix}.{name}"] = value.detach().clone()

        put("inputs.patches", patches.to(torch.float32))
        put("inputs.positions", positions)
        put("inputs.grids", torch.tensor(grids, dtype=torch.int64))
        put("inputs.patch_counts", torch.tensor(patch_counts, dtype=torch.int64))
        put("inputs.merged_counts", torch.tensor(merged_counts, dtype=torch.int64))

        # Patch embedding: F.linear(patches.to(weight.dtype), weight.reshape(H,-1)).
        x = self._cast_act(patches)
        patch_w = self._w("vision_encoder.patch_conv.weight").reshape(self.hidden, -1)
        patch_linear = self._linear_weight(x, patch_w)
        put("patch_linear", patch_linear)
        x = self._rms_norm(patch_linear, "vision_encoder.ln_pre.weight")
        put("patch_embeds", x)

        for i in range(self.num_layers):
            lp = f"vision_encoder.transformer.layers.{i}."
            # attention_norm -> qkv -> RoPE -> attention -> o_proj -> residual
            an = self._rms_norm(x, lp + "attention_norm.weight")
            put(f"layer.{i}.attention_norm", an)
            qkv_w = torch.cat(
                [
                    self._w(lp + "attention.wq.weight"),
                    self._w(lp + "attention.wk.weight"),
                    self._w(lp + "attention.wv.weight"),
                ],
                dim=0,
            )
            qkv = self._linear_weight(an, qkv_w)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.reshape(n_patches, self.num_heads, self.head_dim)
            k = k.reshape(n_patches, self.num_heads, self.head_dim)
            v = v.reshape(n_patches, self.num_heads, self.head_dim)
            q_rope, k_rope = self._rope(q, k, positions)
            q_rope = q_rope.squeeze(0)
            k_rope = k_rope.squeeze(0)
            put(f"layer.{i}.q_rope", q_rope)
            put(f"layer.{i}.k_rope", k_rope)
            put(f"layer.{i}.v", v)
            attn = self._attention(q_rope, k_rope, v, patch_counts)
            attn = attn.reshape(n_patches, self.hidden)
            attn_out = self._linear(attn, lp + "attention.wo.weight")
            put(f"layer.{i}.attn_out", attn_out)
            h = self._add(x, attn_out)
            put(f"layer.{i}.h", h)

            # ffn_norm -> gate_up (w1 gate, w3 up) -> silu(gate)*up -> down -> residual
            fn = self._rms_norm(h, lp + "ffn_norm.weight")
            put(f"layer.{i}.ffn_norm", fn)
            w13 = torch.cat(
                [
                    self._w(lp + "feed_forward.w1.weight"),
                    self._w(lp + "feed_forward.w3.weight"),
                ],
                dim=0,
            )
            gate_up = self._linear_weight(fn, w13)
            gate, up = gate_up.chunk(2, dim=-1)
            act = self._silu_mul(gate, up)
            ffn_out = self._linear(act, lp + "feed_forward.w2.weight")
            put(f"layer.{i}.ffn_out", ffn_out)
            x = self._add(h, ffn_out)
            put(f"layer.{i}.out", x)

        final = x
        put("final", final)

        pre = self._rms_norm(final, "pre_mm_projector_norm.weight")
        put("pre_projector_norm", pre)

        merger_in = self._merger_input(pre, grids)
        put("merger_input", merger_in)
        merged = self._linear(merger_in, "patch_merger.merging_layer.weight")
        put("merged", merged)

        adapter_in = self._linear(merged, "vision_language_adapter.w_in.weight")
        adapter_gelu = self._gelu_tanh(adapter_in)
        put("adapter_gelu", adapter_gelu)
        projected = self._linear(adapter_gelu, "vision_language_adapter.w_out.weight")
        put("projected", projected)

        # Per-image views of final patch features and merged embeddings.
        off = 0
        for j, n in enumerate(patch_counts):
            put(f"final.image.{j}", final[off : off + n])
            off += n
        off = 0
        for j, n in enumerate(merged_counts):
            put(f"projected.image.{j}", projected[off : off + n])
            off += n
        return dump


# ---------------------------------------------------------------------------
# Tiny fixture
# ---------------------------------------------------------------------------

def _tiny_cases() -> list[dict[str, Any]]:
    return [
        {"name": "square_28x28", "images": [(3, 28, 28)]},
        {"name": "wide_56x28", "images": [(3, 28, 56)]},
        {"name": "tall_28x56", "images": [(3, 56, 28)]},
        {"name": "square_56x56", "images": [(3, 56, 56)]},
        {
            "name": "batch_pair",
            "images": [(3, 28, 56), (3, 56, 28)],
        },
        {"name": "max_wide_1600x29", "images": [(3, 28, 1540)]},
    ]


def _make_tiny_inputs(seed: int) -> dict[str, dict[str, Any]]:
    g = torch.Generator().manual_seed(seed + 9001)
    out: dict[str, dict[str, Any]] = {}
    for case in _tiny_cases():
        images = [
            torch.randn(c, h, w, generator=g, dtype=torch.float32) * 0.8
            for c, h, w in case["images"]
        ]
        patches, grids = pack_image_patches(images, TINY_PATCH)
        out[case["name"]] = {
            "patches": patches.contiguous(),
            "grids": grids,
            "widths_heights": [(w, h) for _, h, w in case["images"]],
        }
    return out


def write_tiny(out_dir: Path, seed: int = TINY_SEED) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = build_tiny_vision_tensors(seed)
    params = build_tiny_params()
    ckpt = T.save_checkpoint(str(out_dir), tensors, params)
    # Reload from disk so goldens are computed from the exact stored bytes.
    loaded, loaded_params = T.load_checkpoint(str(out_dir))
    assert set(loaded) == set(tensors)
    for k in tensors:
        assert loaded[k].dtype == tensors[k].dtype and loaded[k].shape == tensors[k].shape, k

    inputs = _make_tiny_inputs(seed)
    cfg = _vision_config(loaded_params)
    manifest_cases = []
    for case in _tiny_cases():
        inp = inputs[case["name"]]
        grids = inp["grids"]
        manifest_cases.append(
            {
                "name": case["name"],
                "kind": "tiny_random_normalised_pixels",
                "width_height": inp["widths_heights"],
                "patches_per_image": [r * c for r, c in grids],
                "merged_per_image": [(r // cfg["merge"]) * (c // cfg["merge"]) for r, c in grids],
                "grids_t_r_c": [[1, r, c] for r, c in grids],
                "total_patches": int(sum(r * c for r, c in grids)),
                "total_merged": int(
                    sum((r // cfg["merge"]) * (c // cfg["merge"]) for r, c in grids)
                ),
            }
        )

    gold_dir = out_dir / "goldens"
    summary: dict[str, Any] = {"goldens_dir": str(gold_dir), "modes": {}}
    for mode in ("fp32", "served"):
        mdir = gold_dir / mode
        mdir.mkdir(parents=True, exist_ok=True)
        model = VisionOracleModel(loaded, loaded_params, mode)
        dump: dict[str, torch.Tensor] = {}
        for case in _tiny_cases():
            inp = inputs[case["name"]]
            model.forward_case(inp["patches"], inp["grids"], dump, case["name"])
        meta = T._save_golden_file(str(mdir / "vision.safetensors"), dump)
        manifest = {
            "mode": mode,
            "seed": seed,
            "float_storage": "all floating golden tensors are float32 (BF16 values lossless)",
            "cases": manifest_cases,
            "tensor_file": meta,
            "conventions": {
                "shapes": (
                    "N = total patches in the case, M = total merged tokens; "
                    "<case>.inputs.patches is [N, C*P*P] float32 in raster patch order; "
                    "<case>.inputs.positions is [N, 2] int64 raster (row, col); "
                    "<case>.inputs.grids is [num_images, 2] int64 (rows, cols); "
                    "<case>.inputs.patch_counts / merged_counts are per image"
                ),
                "tower": (
                    "patch_linear = patch_conv(x); patch_embeds = ln_pre(patch_linear) "
                    "(the tensor entering layer 0). layer.i.<field> is that layer's "
                    "attention_norm, q_rope/k_rope (after the 2D RoPE), v, attn_out "
                    "(o_proj), h (x + attn_out), ffn_norm, ffn_out (w2), out (layer "
                    "output). final is the last layer output; final.image.j splits it "
                    "per image"
                ),
                "projector": (
                    "pre_projector_norm = RMSNorm(final) before merging; merger_input is "
                    "the F.unfold/channel-major [M, H*merge^2] input to the patch-merger "
                    "linear; merged = patch_merger(merger_input); adapter_gelu = "
                    "GELU_tanh(w_in(merged)); projected = w_out(adapter_gelu), the "
                    "[M, text_hidden] embeddings replacing the [IMG] token rows; "
                    "projected.image.j splits per image"
                ),
                "rounding": (
                    "served: BF16 weights/activations, fp32 accumulation in every "
                    "matmul/softmax/reduction and one BF16 rounding on store; RMSNorm "
                    "rounds the normalised value to bf16 before the bf16 weight multiply; "
                    "RoPE in fp32 then bf16; softmax fp32 with P rounded to bf16 before "
                    "P*V; GELU/SiLU fp32 then bf16. fp32: no rounding anywhere."
                ),
            },
            "files": {"vision.safetensors": meta},
        }
        with open(mdir / "manifest.json", "w") as fh:
            json.dump(manifest, fh, indent=2)
        summary["modes"][mode] = {"vision": meta, "dir": str(mdir)}

    manifest = {
        "kind": "nemochonk-tiny-vision",
        "seed": seed,
        "geometry": {
            "hidden_size": TINY_HIDDEN,
            "intermediate_size": TINY_INTER,
            "num_hidden_layers": TINY_LAYERS,
            "num_attention_heads": TINY_HEADS,
            "head_dim": TINY_HIDDEN // TINY_HEADS,
            "patch_size": TINY_PATCH,
            "spatial_merge_size": TINY_MERGE,
            "image_size": TINY_IMAGE_SIZE,
            "max_image_size": TINY_IMAGE_SIZE,
            "text_hidden_size": TINY_TEXT_HIDDEN,
        },
        "checkpoint": ckpt,
        "goldens": summary,
        "notes": [
            "Vision-only checkpoint: it contains the 24 published vision/projector tensor names and params.json from tiny.py with the vision_encoder geometry above (2 layers, hidden 128, image_size 1540 so the 110x110 RoPE table and the 2x110 max-width case are exercised).",
            "All floating goldens are stored as float32; served-mode BF16 values are lossless.",
            "The normalized input pixels are deterministic random float32 values in [-3,3], not decoded RGB images; patches are packed exactly like mistral-common/vLLM pack_image_patches (raster patch order, each patch flattened (channel, ph, pw)).",
        ],
    }
    with open(out_dir / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    return {"checkpoint": ckpt, "goldens": summary, "cases": manifest_cases}


# ---------------------------------------------------------------------------
# Real-weight fixture
# ---------------------------------------------------------------------------

def _read_pv_png(path: Path, patch_elems: int) -> torch.Tensor:
    with Image.open(path) as im:
        im = im.convert("RGB")
        raw = im.tobytes()
    arr = np.frombuffer(raw, dtype="<f4").copy()
    if arr.size % patch_elems:
        raise SystemExit(f"{path}: {arr.size} floats is not a multiple of {patch_elems}")
    return torch.from_numpy(arr.reshape(-1, patch_elems))


def _load_real_vision(model_dir: Path, params: dict[str, Any]) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    from safetensors import safe_open

    index = json.loads(
        (model_dir / "consolidated.safetensors.index.json").read_text()
    )["weight_map"]
    shapes = _expected_shapes(_vision_config(params))
    missing = sorted(set(shapes) - set(index))
    if missing:
        raise SystemExit(f"checkpoint is missing vision tensors: {missing[:8]}")
    files = sorted({index[k] for k in shapes})
    tensors: dict[str, torch.Tensor] = {}
    for f in files:
        with safe_open(str(model_dir / f), framework="pt", device="cpu") as fh:
            for name in sorted(shapes):
                if index[name] == f:
                    t = fh.get_tensor(name)
                    if t.dtype != torch.bfloat16:
                        raise SystemExit(f"{name}: expected BF16, got {t.dtype}")
                    tensors[name] = t
    total_bytes = sum(int(t.numel() * t.element_size()) for t in tensors.values())
    meta = {
        "model_dir": str(model_dir.resolve()),
        "shards": files,
        "num_tensors": len(tensors),
        "total_bytes": total_bytes,
        "total_gib": total_bytes / 2**30,
        "dtype": "bfloat16",
        "all_expected_vision_tensors_loaded": True,
    }
    return tensors, meta


def _mem_available_gib() -> float:
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return 0.0


def _require_memory(min_gib: float = 60.0) -> None:
    avail = _mem_available_gib()
    print(f"[vision] MemAvailable before load: {avail:.1f} GiB (required >= {min_gib:.0f} GiB)", flush=True)
    if avail < min_gib:
        raise SystemExit(
            f"MemAvailable {avail:.1f} GiB is below the required {min_gib:.0f} GiB; "
            "refusing to load real service weights"
        )


def _load_real_fixture_cases(
    fixtures_dir: Path, names: list[str], patch_size: int, channels: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest_path = fixtures_dir / "manifest.json"
    fixture = json.loads(manifest_path.read_text())
    by_name = {c["name"]: c for c in fixture["cases"]}
    cases = []
    patch_elems = channels * patch_size * patch_size
    for name in names:
        if name not in by_name:
            raise SystemExit(f"unknown fixture image {name!r}; have {sorted(by_name)}")
        c = by_name[name]
        grid = c["grid"]
        if grid[0] != 1:
            raise SystemExit(f"{name}: grid {grid} is not single-frame")
        rows, cols = int(grid[1]), int(grid[2])
        patches = _read_pv_png(fixtures_dir / c["pv_png"], patch_elems)
        expect = rows * cols
        if patches.shape[0] != expect:
            raise SystemExit(
                f"{name}: {patches.shape[0]} patches, grid {grid} expects {expect}"
            )
        cases.append(
            {
                "name": name,
                "png": c["png"],
                "pv_png": c["pv_png"],
                "width": c["width"],
                "height": c["height"],
                "mode": c["mode"],
                "grid": [1, rows, cols],
                "grids_t_r_c": [[rows, cols]],
                "patches": patches.contiguous(),
            }
        )
    return cases, fixture


def _synthetic_photo_case(
    patch: int, merge: int, max_image_size: int, width: int, height: int
) -> dict[str, Any]:
    """A deterministic 640x480 synthetic photo, already run through the
    reference's size rule and normalisation (no OpenCV dependency).

    The normalized pixel rows are generated at the resized (cell-rounded)
    resolution with the same CLIP mean/std as preprocessing, then packed in
    raster patch order exactly like `pack_image_patches`.
    """
    cell = patch * merge
    ratio = max(height / max_image_size, width / max_image_size)
    if ratio > 1.0:
        # Python's round-half-even, as in `_image_to_num_tokens`.
        w = max(round(width / ratio), 1)
        h = max(round(height / ratio), 1)
    else:
        w, h = width, height
    wt = (w - 1) // cell + 1
    ht = (h - 1) // cell + 1
    rw, rh = wt * cell, ht * cell
    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    x = xx / max(rw - 1, 1)
    y = yy / max(rh - 1, 1)
    tau = 2.0 * math.pi
    r = 125.0 + 65.0 * np.sin(tau * (1.3 * x + 0.2 * y)) + 35.0 * np.cos(tau * (0.7 * x - 1.1 * y))
    g = 105.0 + 55.0 * np.cos(tau * (0.9 * x - 0.6 * y)) + 30.0 * np.sin(tau * (1.7 * y + 0.1))
    b = 90.0 + 60.0 * np.sin(tau * (0.4 * x + 1.5 * y + 0.3)) - 25.0 * np.cos(tau * 2.1 * x)
    bx = (np.arange(rw) // max(1, rw // 7)) % 2 == 0
    by = (np.arange(rh) // max(1, rh // 5)) % 2 == 0
    r = r + 18.0 * bx[None, :] - 10.0 * by[:, None]
    g = g - 16.0 * by[:, None] + 12.0 * bx[None, :]
    b = b + 10.0 * bx[None, :]
    rgb = np.clip(np.rint(np.stack([r, g, b], axis=-1)), 0, 255).astype(np.float32)
    mean = np.asarray([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    std = np.asarray([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    chw = ((rgb / 255.0 - mean) / std).transpose(2, 0, 1).astype(np.float32)
    patches, grids = pack_image_patches([torch.from_numpy(chw)], patch)
    (rows, cols) = grids[0]
    assert (rows, cols) == (ht * merge, wt * merge)
    return {
        "name": PHOTO_CASE,
        "kind": "deterministic_synthetic_photo",
        "png": None,
        "pv_png": None,
        "width": width,
        "height": height,
        "mode": "RGB",
        "grid": [1, rows, cols],
        "grids_t_r_c": [[rows, cols]],
        "patches": patches.contiguous(),
    }


def write_real(
    model_dir: Path,
    fixtures_dir: Path,
    out_dir: Path,
    image_names: list[str],
) -> dict[str, Any]:
    _require_memory(60.0)
    params = json.loads((model_dir / "params.json").read_text())
    cfg = _vision_config(params)
    tensors, ckpt_meta = _load_real_vision(model_dir, params)
    print(
        f"[vision] loaded {ckpt_meta['num_tensors']} vision tensors from "
        f"{ckpt_meta['shards']} ({ckpt_meta['total_gib']:.4f} GiB)",
        flush=True,
    )
    avail_after = _mem_available_gib()
    print(f"[vision] MemAvailable after load: {avail_after:.1f} GiB", flush=True)
    if avail_after < 60.0:
        raise SystemExit(
            f"MemAvailable {avail_after:.1f} GiB dropped below 60 GiB after loading vision weights"
        )

    fixture_names = [n for n in image_names if n != PHOTO_CASE]
    cases, fixture = _load_real_fixture_cases(
        fixtures_dir, fixture_names, cfg["patch"], cfg["channels"]
    )
    if PHOTO_CASE in image_names:
        cases.append(_synthetic_photo_case(cfg["patch"], cfg["merge"], cfg["max_image_size"], 640, 480))
        order = {n: i for i, n in enumerate(image_names)}
        cases.sort(key=lambda c: order[c["name"]])
    manifest_cases = []
    for c in cases:
        rows, cols = c["grids_t_r_c"][0]
        entry = {
            "name": c["name"],
            "kind": c.get("kind", "preprocessing_fixture_pv"),
            "width_height": [c["width"], c["height"]],
            "mode": c["mode"],
            "grid_t_r_c": c["grid"],
            "patches_per_image": [rows * cols],
            "merged_per_image": [
                (rows // cfg["merge"]) * (cols // cfg["merge"])
            ],
            "total_patches": rows * cols,
            "total_merged": (rows // cfg["merge"]) * (cols // cfg["merge"]),
        }
        if c.get("png") is not None:
            entry["source_png"] = c["png"]
        if c.get("pv_png") is not None:
            entry["pv_png"] = c["pv_png"]
        manifest_cases.append(entry)

    out_dir.mkdir(parents=True, exist_ok=True)
    gold_dir = out_dir / "goldens"
    summary: dict[str, Any] = {"goldens_dir": str(gold_dir), "modes": {}}

    for mode in ("served", "fp32"):
        if mode == "fp32":
            # Convert in place once so only one copy of the weights is held.
            for name in list(tensors):
                if tensors[name].dtype != torch.float32:
                    tensors[name] = tensors[name].to(torch.float32)
            gc.collect()
            print(
                f"[vision] MemAvailable after fp32 weight conversion: "
                f"{_mem_available_gib():.1f} GiB",
                flush=True,
            )
        mdir = gold_dir / mode
        mdir.mkdir(parents=True, exist_ok=True)
        model = VisionOracleModel(tensors, params, mode)
        dump: dict[str, torch.Tensor] = {}
        for c in cases:
            rows, cols = c["grids_t_r_c"][0]
            print(
                f"[vision] {mode} {c['name']}: grid 1x{rows}x{cols} "
                f"({rows * cols} patches -> {(rows // cfg['merge']) * (cols // cfg['merge'])} tokens)",
                flush=True,
            )
            model.forward_case(c["patches"], [(rows, cols)], dump, c["name"])
        del model
        gc.collect()
        meta = T._save_golden_file(str(mdir / "vision.safetensors"), dump)
        manifest = {
            "mode": mode,
            "float_storage": "all floating golden tensors are float32 (BF16 values lossless)",
            "cases": manifest_cases,
            "tensor_file": meta,
            "conventions": {
                "shapes": (
                    "N = total patches in the case, M = total merged tokens; "
                    "<case>.inputs.patches is [N, C*P*P] float32 exactly as read from "
                    "the fixture pv PNG; <case>.inputs.positions is [N, 2] int64 raster "
                    "(row, col); <case>.inputs.grids is [num_images, 2] int64 (rows, cols)"
                ),
                "tower": (
                    "patch_linear = patch_conv(x); patch_embeds = ln_pre(patch_linear); "
                    "layer.i.<field> is attention_norm, q_rope/k_rope, v, attn_out, h, "
                    "ffn_norm, ffn_out, out; final is the last layer output; "
                    "final.image.j splits per image"
                ),
                "projector": (
                    "pre_projector_norm = RMSNorm(final); merger_input is the "
                    "F.unfold/channel-major [M, H*merge^2] input to the patch-merger "
                    "linear; merged = merging_layer(merger_input); adapter_gelu = "
                    "GELU_tanh(w_in(merged)); projected = w_out(adapter_gelu) "
                    "[M, 3072] embeddings replacing [IMG] token rows; projected.image.j "
                    "splits per image"
                ),
                "rounding": (
                    "served: BF16 weights/activations, fp32 accumulation in matmuls/"
                    "softmax/reductions and one BF16 rounding on store; RMSNorm follows "
                    "the native ir.ops.rms_norm expression (normalised value rounded to "
                    "bf16 before the bf16 weight multiply; the CUDA eager vllm_c kernel "
                    "rounds once instead, at most 1 ulp apart); RoPE fp32 then bf16; "
                    "softmax fp32 with P rounded to bf16 before P*V; GELU/SiLU fp32 then "
                    "bf16. fp32: weights and every operation fp32."
                ),
            },
            "files": {"vision.safetensors": meta},
        }
        with open(mdir / "manifest.json", "w") as fh:
            json.dump(manifest, fh, indent=2)
        summary["modes"][mode] = {"vision": meta, "dir": str(mdir)}
        print(
            f"[vision] wrote {mode} goldens: {len(meta['tensors'])} tensors "
            f"({os.path.getsize(mdir / 'vision.safetensors') / 1024**2:.2f} MiB); "
            f"MemAvailable {_mem_available_gib():.1f} GiB",
            flush=True,
        )

    manifest = {
        "kind": "nemochonk-real-vision",
        "checkpoint": ckpt_meta,
        "vision_config": params["vision_encoder"],
        "text_hidden_size": int(params["dim"]),
        "fixture_manifest": str((fixtures_dir / "manifest.json").resolve()),
        "fixture_reference": fixture.get("reference"),
        "goldens": summary,
        "cases": manifest_cases,
        "notes": [
            "Only the 276 vision/projector tensors are read from the consolidated shard; the text/MTP tensors are never loaded.",
            "Served RMSNorm uses the native ir.ops.rms_norm two-step expression; the fork's eager CUDA vllm_c kernel uses a one-round expression (<=1 BF16 ulp). See refdata/nemochonk/SPEC-vision.md.",
            "Cases small_5x3, odd_37x23 and very_wide_120x1 use the exact packed normalized pixel_values of the committed preprocessing fixtures (read from the pv PNGs); photo_640x480 is a deterministic synthetic 640x480 RGB photo normalized and packed the same way.",
            "All floating goldens are stored as float32; served-mode BF16 values are lossless.",
        ],
    }
    with open(out_dir / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--real", action="store_true", help="run the published real vision weights")
    parser.add_argument("--out", default=None, help="output directory")
    parser.add_argument("--seed", type=int, default=TINY_SEED)
    parser.add_argument("--model", default=str(ROOT / "models" / "nemochonk-nano-95b-a7b"))
    parser.add_argument(
        "--fixtures",
        default=str(ROOT / "crates" / "tenyak-engine" / "tests" / "fixtures" / "nemochonk_imgproc"),
    )
    parser.add_argument(
        "--images",
        default=",".join(REAL_DEFAULT_IMAGES),
        help="comma-separated fixture image names for --real",
    )
    args = parser.parse_args(argv)

    if args.real:
        out = Path(args.out) if args.out else ROOT / "refdata" / "nemochonk" / "real-vision"
        names = [x.strip() for x in args.images.split(",") if x.strip()]
        manifest = write_real(Path(args.model), Path(args.fixtures), out, names)
        print(
            f"[vision] wrote real-vision ({manifest['checkpoint']['num_tensors']} vision tensors, "
            f"{len(manifest['cases'])} cases) to {out}",
            flush=True,
        )
    else:
        out = Path(args.out) if args.out else ROOT / "refdata" / "nemochonk" / "tiny-vision"
        summary = write_tiny(out, args.seed)
        ckpt = summary["checkpoint"]
        print(
            f"[vision] wrote tiny-vision: {ckpt['num_tensors']} tensors "
            f"({ckpt['total_size'] / 1024**2:.2f} MiB), {len(summary['cases'])} cases, "
            f"goldens in {out}",
            flush=True,
        )
        for mode, m in summary["goldens"]["modes"].items():
            p = Path(m["dir"]) / "vision.safetensors"
            print(
                f"[vision] {mode}: {len(m['vision']['tensors'])} golden tensors "
                f"({p.stat().st_size / 1024**2:.2f} MiB)",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
