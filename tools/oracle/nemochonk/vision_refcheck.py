#!/usr/bin/env python3
"""Independent CPU check of vision.py against Mistral's own Pixtral classes.

The fork's `vllm` package cannot be imported here (its import chain needs zmq
and the compiled `vllm._C` extension), so this script lifts the reference
model definitions verbatim from
`refdata/nemochonk/reference/vllm/model_executor/models/pixtral.py` (AST source
slices, with minimal stand-ins for the vLLM linear/norm/attention wrappers) and
runs them on the CPU with the same checkpoint weights and the same pixels as
the goldens.  The stand-ins reproduce the reference forward functions:
`ir.ops.rms_norm` semantics, `F.linear` on the checkpoint dtype, `SiluAndMul`,
`nn.GELU(approximate="tanh")` and the CPU `vit_torch_sdpa_wrapper` path
(`F.scaled_dot_product_attention` split by `cu_seqlens`).

Usage::

    refdata/venv-oracle/bin/python -P tools/oracle/nemochonk/vision_refcheck.py \
        --model models/nemochonk-nano-95b-a7b \
        --golden refdata/nemochonk/real-vision

    refdata/venv-oracle/bin/python -P tools/oracle/nemochonk/vision_refcheck.py \
        --model refdata/nemochonk/tiny-vision \
        --golden refdata/nemochonk/tiny-vision

It prints one `REFCHECK` line per compared tensor (max abs difference, relative
L2, exact fraction) and a summary per mode; the log is kept under
tmp/nemo-vision/.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

torch.set_num_threads(min(8, torch.get_num_threads()))


def _load_vision():
    path = Path(__file__).with_name("vision.py")
    spec = importlib.util.spec_from_file_location("nemochonk_vision_oracle", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


V = _load_vision()

DEFINITIONS = [
    "_patch_grid_sizes",
    "_patch_grid_positions",
    "_make_packed_sequence_metadata",
    "_make_merge_indices",
    "_merge_patches_by_index",
    "VisionEncoderArgs",
    "precompute_freqs_cis_2d",
    "_apply_rotary_emb_vit_complex",
    "_apply_rotary_emb_vit_real",
    "apply_rotary_emb_vit",
    "FeedForward",
    "Attention",
    "TransformerBlock",
    "Transformer",
    "VisionTransformer",
    "VisionLanguageAdapter",
    "PatchMerger",
    "get_sub_grids",
    "pack_image_patches",
]


# ---------------------------------------------------------------------------
# Minimal stand-ins for the vLLM layer wrappers (CPU, no compilation)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """vllm/ir/ops/layernorm.py:10-21 + layers/layernorm.py:76-96."""

    def __init__(self, hidden_size, eps=1e-6, var_hidden_size=None, has_weight=True, dtype=None):
        super().__init__()
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        self.variance_size_override = None if var_hidden_size == hidden_size else var_hidden_size
        self.has_weight = has_weight
        self.weight = nn.Parameter(
            torch.ones(hidden_size, dtype=dtype or torch.get_default_dtype())
        )

    def forward(self, x, residual=None):
        if residual is not None:
            raise NotImplementedError("vision RMSNorm has no residual")
        orig_dtype = x.dtype
        xf = x.to(torch.float32)
        variance = xf.pow(2).mean(dim=-1, keepdim=True)
        xf = xf * torch.rsqrt(variance + self.variance_epsilon)
        # ir.ops.rms_norm: x.to(weight.dtype) * weight, then back to orig.
        xf = xf.to(self.weight.dtype) * self.weight
        return xf.to(orig_dtype)


class Conv2dLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 bias=True, params_dtype=None):
        super().__init__()
        dtype = params_dtype or torch.get_default_dtype()
        k = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, *k, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels, dtype=dtype))
        else:
            self.register_parameter("bias", None)


class _LinearStub(nn.Module):
    def __init__(self, in_features, out_features, bias=False, tuple_out=False, return_bias=True):
        super().__init__()
        dtype = torch.get_default_dtype()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype))
        self.bias = nn.Parameter(torch.empty(out_features, dtype=dtype)) if bias else None
        self.tuple_out = tuple_out
        self.return_bias = return_bias

    def forward(self, x):
        y = F.linear(x, self.weight, self.bias)
        if self.tuple_out or self.return_bias:
            return y, None
        return y


class QKVParallelLinear(_LinearStub):
    def __init__(self, hidden_size, head_size, total_num_heads, bias=False, quant_config=None,
                 prefix="", disable_tp=False):
        super().__init__(hidden_size, 3 * total_num_heads * head_size, bias=bias, tuple_out=True)


class MergedColumnParallelLinear(_LinearStub):
    def __init__(self, input_size, output_sizes, bias=False, quant_config=None,
                 disable_tp=False, prefix=""):
        super().__init__(input_size, sum(output_sizes), bias=bias, tuple_out=True)


class RowParallelLinear(_LinearStub):
    def __init__(self, input_size, output_size, bias=False, quant_config=None,
                 reduce_results=True, disable_tp=False, prefix=""):
        super().__init__(input_size, output_size, bias=bias, tuple_out=True)


class ReplicatedLinear(_LinearStub):
    def __init__(self, input_size, output_size, bias=False, return_bias=False,
                 quant_config=None, prefix=""):
        super().__init__(input_size, output_size, bias=bias, tuple_out=False,
                         return_bias=return_bias)


class SiluAndMul(nn.Module):
    def forward(self, x):
        d = x.shape[-1] // 2
        return F.silu(x[..., :d]) * x[..., d:]


class MMEncoderAttention(nn.Module):
    """CPU path of vllm/model_executor/layers/attention/mm_encoder_attention.py
    and vllm/v1/attention/ops/vit_attn_wrappers.py (TORCH_SDPA)."""

    attn_backend = "TORCH_SDPA"

    def __init__(self, num_heads, head_size, scale=None, num_kv_heads=None, prefix=""):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = 1.0 / (head_size ** 0.5) if scale is None else scale
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

    @classmethod
    def maybe_compute_seq_lens(cls, attn_backend, cu_seqlens, device):
        return None

    @classmethod
    def compute_max_seqlen(cls, attn_backend, cu_seqlens):
        return 0

    @classmethod
    def maybe_recompute_cu_seqlens(cls, attn_backend, cu_seqlens, hidden_size, tp_size,
                                   device, fp8_padded_hidden_size=None):
        return torch.as_tensor(cu_seqlens, dtype=torch.int32, device=device)

    def _sdpa(self, q, k, v):
        # apply_sdpa in vit_attn_wrappers.py: arrange b s h d -> b h s d.
        qh = q.permute(0, 2, 1, 3)
        kh = k.permute(0, 2, 1, 3)
        vh = v.permute(0, 2, 1, 3)
        out = F.scaled_dot_product_attention(
            qh, kh, vh, dropout_p=0.0, scale=self.scale,
            enable_gqa=self.num_heads > self.num_kv_heads,
        )
        return out.permute(0, 2, 1, 3).contiguous()

    def forward(self, query, key, value, cu_seqlens=None, max_seqlen=None,
                sequence_lengths=None):
        bsz, q_len = query.size()[:2]
        kv_len = key.size(1)
        is_reshaped = query.dim() != 4
        query = query.view(bsz, q_len, self.num_heads, self.head_size)
        key = key.view(bsz, kv_len, self.num_kv_heads, self.head_size)
        value = value.view(bsz, kv_len, self.num_kv_heads, self.head_size)
        if cu_seqlens is None:
            out = self._sdpa(query, key, value)
        else:
            lens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
            q_chunks = torch.split(query, lens, dim=1)
            k_chunks = torch.split(key, lens, dim=1)
            v_chunks = torch.split(value, lens, dim=1)
            out = torch.cat(
                [self._sdpa(qi, ki, vi) for qi, ki, vi in zip(q_chunks, k_chunks, v_chunks)],
                dim=1,
            )
        if is_reshaped:
            out = out.reshape(bsz, q_len, -1)
        return out


def support_torch_compile(*args, **kwargs):
    return lambda cls: cls


def maybe_fused_act_quant(act_fn, x, linear):
    return act_fn(x)


def as_tensor_h2d(t, device=None, dtype=None):
    return torch.as_tensor(t, dtype=dtype).to(device)


def is_vit_use_data_parallel(*args, **kwargs):
    return False


def get_fp8_padded_hidden_size(*args, **kwargs):
    return None


def get_tensor_model_parallel_world_size():
    return 1


def divide(a, b):
    return a // b


# ---------------------------------------------------------------------------
# Lift the reference definitions from pixtral.py
# ---------------------------------------------------------------------------

def lift_reference(reference_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    source = reference_path.read_text()
    tree = ast.parse(source)
    by_name = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    lines = source.splitlines()
    chunks = []
    line_spans = {}
    for name in DEFINITIONS:
        node = by_name[name]
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        end = node.end_lineno
        line_spans[name] = [start, end]
        chunks.append("\n".join(lines[start - 1 : end]))
    module_src = (
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "from typing import cast\n"
        "import math\n"
        "import numpy as np\n"
        "import torch\n"
        "import torch.nn as nn\n"
        "import torch.nn.functional as F\n\n"
        + "\n\n".join(chunks)
        + "\n"
    )
    mod = types.ModuleType("nemochonk_lifted_pixtral")
    sys.modules[mod.__name__] = mod
    ns: dict[str, Any] = {
        "__name__": "nemochonk_lifted_pixtral",
        "nn": nn,
        "torch": torch,
        "F": F,
        "np": np,
        "dataclass": __import__("dataclasses").dataclass,
        "Conv2dLayer": Conv2dLayer,
        "RMSNorm": RMSNorm,
        "QKVParallelLinear": QKVParallelLinear,
        "MergedColumnParallelLinear": MergedColumnParallelLinear,
        "RowParallelLinear": RowParallelLinear,
        "ReplicatedLinear": ReplicatedLinear,
        "SiluAndMul": SiluAndMul,
        "MMEncoderAttention": MMEncoderAttention,
        "support_torch_compile": support_torch_compile,
        "maybe_fused_act_quant": maybe_fused_act_quant,
        "async_tensor_h2d": as_tensor_h2d,
        "is_vit_use_data_parallel": is_vit_use_data_parallel,
        "get_fp8_padded_hidden_size": get_fp8_padded_hidden_size,
        "get_tensor_model_parallel_world_size": get_tensor_model_parallel_world_size,
        "divide": divide,
        "should_torch_compile_mm_encoder": False,
        "cast": __import__("typing").cast,
    }
    ns.update(mod.__dict__)
    mod.__dict__.update(ns)
    exec(compile(module_src, str(reference_path) + "[lifted]", "exec"), mod.__dict__)
    ns = mod.__dict__
    meta = {
        "reference_py": str(reference_path),
        "sha256": hashlib.sha256(source.encode()).hexdigest(),
        "definitions": line_spans,
        "stubs": [
            "RMSNorm: ir.ops.rms_norm semantics",
            "Conv2dLayer: weight only",
            "QKVParallelLinear/MergedColumnParallelLinear/RowParallelLinear/ReplicatedLinear: F.linear on checkpoint dtype",
            "SiluAndMul: F.silu(x[:d])*x[d:]",
            "MMEncoderAttention: CPU TORCH_SDPA path, F.scaled_dot_product_attention split by cu_seqlens",
            "support_torch_compile: identity decorator",
        ],
    }
    return ns, meta


# ---------------------------------------------------------------------------
# Reference model construction / forward with hooks
# ---------------------------------------------------------------------------

def load_vision_tensors(model_dir: Path, params: dict[str, Any], dtype: torch.dtype) -> dict[str, torch.Tensor]:
    cfg = V._vision_config(params)
    shapes = V._expected_shapes(cfg)
    index = json.loads((model_dir / "consolidated.safetensors.index.json").read_text())["weight_map"]
    missing = sorted(set(shapes) - set(index))
    if missing:
        raise SystemExit(f"missing vision tensors: {missing[:8]}")
    files = sorted({index[k] for k in shapes})
    out: dict[str, torch.Tensor] = {}
    for f in files:
        with safe_open(str(model_dir / f), framework="pt", device="cpu") as fh:
            for name in sorted(shapes):
                if index[name] != f:
                    continue
                t = fh.get_tensor(name)
                if t.dtype != torch.bfloat16:
                    raise SystemExit(f"{name}: expected BF16, got {t.dtype}")
                out[name] = t.to(dtype)
    total = sum(int(t.numel() * t.element_size()) for t in out.values())
    print(
        f"[refcheck] loaded {len(out)} vision tensors from {files} "
        f"({total / 2**30:.4f} GiB as {str(dtype).replace('torch.', '')})",
        flush=True,
    )
    return out


def build_reference(ns: dict[str, Any], tensors: dict[str, torch.Tensor],
                    params: dict[str, Any], dtype: torch.dtype):
    cfg = V._vision_config(params)
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        args = ns["VisionEncoderArgs"](
            hidden_size=cfg["hidden"],
            num_channels=cfg["channels"],
            image_size=cfg["image_size"],
            patch_size=cfg["patch"],
            intermediate_size=cfg["inter"],
            num_hidden_layers=cfg["layers"],
            num_attention_heads=cfg["heads"],
            rope_theta=cfg["rope_theta"],
            image_token_id=10,
            adapter_bias=False,
            spatial_merge_size=cfg["merge"],
            add_pre_mm_projector_layer_norm=True,
            mm_projector_id="patch_merge",
        )
        vt = ns["VisionTransformer"](args)
        pre_norm = ns["RMSNorm"](cfg["hidden"], eps=cfg["eps"])
        merger = ns["PatchMerger"](
            vision_encoder_dim=cfg["hidden"],
            spatial_merge_size=cfg["merge"],
            use_mlp_bias=False,
        )
        adapter = ns["VisionLanguageAdapter"](args, dim=cfg["text_hidden"])
        adapter.gelu.approximate = "tanh"
    finally:
        torch.set_default_dtype(old)

    def copy_(param: nn.Parameter, name: str) -> None:
        with torch.no_grad():
            param.copy_(tensors[name].to(dtype=param.dtype))

    copy_(vt.patch_conv.weight, "vision_encoder.patch_conv.weight")
    copy_(vt.ln_pre.weight, "vision_encoder.ln_pre.weight")
    for i, layer in enumerate(vt.transformer.layers):
        lp = f"vision_encoder.transformer.layers.{i}."
        with torch.no_grad():
            layer.attention.qkv_proj.weight.copy_(
                torch.cat(
                    [
                        tensors[lp + "attention.wq.weight"],
                        tensors[lp + "attention.wk.weight"],
                        tensors[lp + "attention.wv.weight"],
                    ],
                    dim=0,
                ).to(dtype=layer.attention.qkv_proj.weight.dtype)
            )
            layer.feed_forward.gate_up_proj.weight.copy_(
                torch.cat(
                    [
                        tensors[lp + "feed_forward.w1.weight"],
                        tensors[lp + "feed_forward.w3.weight"],
                    ],
                    dim=0,
                ).to(dtype=layer.feed_forward.gate_up_proj.weight.dtype)
            )
        copy_(layer.attention.o_proj.weight, lp + "attention.wo.weight")
        copy_(layer.feed_forward.down_proj.weight, lp + "feed_forward.w2.weight")
        copy_(layer.attention_norm.weight, lp + "attention_norm.weight")
        copy_(layer.ffn_norm.weight, lp + "ffn_norm.weight")
    copy_(pre_norm.weight, "pre_mm_projector_norm.weight")
    copy_(merger.merging_layer.weight, "patch_merger.merging_layer.weight")
    copy_(adapter.w_in.weight, "vision_language_adapter.w_in.weight")
    copy_(adapter.w_out.weight, "vision_language_adapter.w_out.weight")
    return vt, pre_norm, merger, adapter


def run_reference(ns, vt, pre_norm, merger, adapter, patches: torch.Tensor,
                  grids: list[tuple[int, int]], patch_size: int, channels: int,
                  merge: int) -> dict[str, torch.Tensor]:
    images = V.unpack_image_patches(patches, grids, patch_size, channels)
    repacked, ref_grids = ns["pack_image_patches"](images, (patch_size, patch_size))
    assert ref_grids == grids, (ref_grids, grids)
    assert torch.equal(repacked, patches), "reconstructed image does not repack to fixture patches"
    cap: dict[str, torch.Tensor] = {}

    def squeeze0(t):
        return t.squeeze(0).detach().clone() if t.dim() > 0 and t.shape[0] == 1 and t.dim() != 3 else t.detach().clone()

    def squeeze_seq(t):
        # [1, N, ...] -> [N, ...]
        return t[0].detach().clone() if t.dim() >= 3 and t.shape[0] == 1 else t.detach().clone()

    vt.ln_pre.register_forward_pre_hook(
        lambda m, args: cap.__setitem__("patch_linear", squeeze_seq(args[0]))
    )
    vt.ln_pre.register_forward_hook(
        lambda m, args, out: cap.__setitem__("patch_embeds", squeeze_seq(out))
    )
    for i, layer in enumerate(vt.transformer.layers):
        layer.attention_norm.register_forward_hook(
            lambda m, args, out, i=i: cap.__setitem__(
                f"layer.{i}.attention_norm", squeeze_seq(out)
            )
        )
        def attn_pre_hook(m, args, i=i):
            cap[f"layer.{i}.q_rope"] = squeeze_seq(args[0])
            cap[f"layer.{i}.k_rope"] = squeeze_seq(args[1])
            cap[f"layer.{i}.v"] = squeeze_seq(args[2])

        layer.attention.attn.register_forward_pre_hook(attn_pre_hook)
        layer.attention.o_proj.register_forward_hook(
            lambda m, args, out, i=i: cap.__setitem__(
                f"layer.{i}.attn_out", squeeze_seq(out[0] if isinstance(out, tuple) else out)
            )
        )
        layer.ffn_norm.register_forward_pre_hook(
            lambda m, args, i=i: cap.__setitem__(f"layer.{i}.h", squeeze_seq(args[0]))
        )
        layer.ffn_norm.register_forward_hook(
            lambda m, args, out, i=i: cap.__setitem__(
                f"layer.{i}.ffn_norm", squeeze_seq(out)
            )
        )
        layer.feed_forward.down_proj.register_forward_hook(
            lambda m, args, out, i=i: cap.__setitem__(
                f"layer.{i}.ffn_out", squeeze_seq(out[0] if isinstance(out, tuple) else out)
            )
        )
        layer.register_forward_hook(
            lambda m, args, out, i=i: cap.__setitem__(f"layer.{i}.out", squeeze_seq(out))
        )

    def pre_norm_hook(m, args, out):
        cap["pre_projector_norm"] = out.detach().clone()

    pre_norm.register_forward_hook(pre_norm_hook)
    merger.merging_layer.register_forward_pre_hook(
        lambda m, args: cap.__setitem__("merger_input", args[0].detach().clone())
    )
    merger.merging_layer.register_forward_hook(
        lambda m, args, out: cap.__setitem__(
            "merged", (out[0] if isinstance(out, tuple) else out).detach().clone()
        )
    )
    adapter.w_in.register_forward_hook(
        lambda m, args, out: cap.__setitem__(
            "adapter_in", (out[0] if isinstance(out, tuple) else out).detach().clone()
        )
    )
    adapter.gelu.register_forward_hook(
        lambda m, args, out: cap.__setitem__("adapter_gelu", out.detach().clone())
    )
    adapter.w_out.register_forward_hook(
        lambda m, args, out: cap.__setitem__(
            "projected", (out[0] if isinstance(out, tuple) else out).detach().clone()
        )
    )

    with torch.no_grad():
        # PixtralForConditionalGeneration._process_image_input (pixtral.py:711-737)
        image_features = vt(images)
        feature_sizes = [x.shape[0] for x in image_features]
        image_features = torch.cat(image_features)
        cap["final"] = image_features.detach().clone()
        off = 0
        for j, n in enumerate(feature_sizes):
            cap[f"final.image.{j}"] = image_features[off : off + n].detach().clone()
            off += n
        image_features = pre_norm(image_features)
        sp = merge * merge
        img_patch_dims = [(img.shape[1] // patch_size, img.shape[2] // patch_size) for img in images]
        feature_sizes = [n // sp for n in feature_sizes]
        image_features = merger(image_features, image_sizes=img_patch_dims)
        image_embeds = adapter(image_features)
        splits = torch.split(image_embeds, feature_sizes)
        for j, s in enumerate(splits):
            cap[f"projected.image.{j}"] = s.detach().clone()
    cap["inputs.patches"] = patches.detach().clone()
    return cap


# ---------------------------------------------------------------------------
# Comparison / CLI
# ---------------------------------------------------------------------------

def compare_tensor(name: str, ours: torch.Tensor, ref: torch.Tensor) -> dict[str, Any]:
    if tuple(ours.shape) != tuple(ref.shape):
        return {"name": name, "shape_mismatch": [tuple(ours.shape), tuple(ref.shape)]}
    if not ours.is_floating_point():
        same = bool(torch.equal(ours.to(torch.int64), ref.to(torch.int64)))
        diff = float((ours.to(torch.int64) - ref.to(torch.int64)).abs().max()) if not same else 0.0
        return {"name": name, "exact": 1.0 if same else 0.0, "max_abs": diff, "rel_l2": 0.0}
    a = ours.to(torch.float32)
    b = ref.to(torch.float32)
    both_finite = bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())
    if not both_finite:
        return {"name": name, "nonfinite": True}
    d = a - b
    max_abs = float(d.abs().max()) if d.numel() else 0.0
    norm_b = float(b.norm())
    rel_l2 = float(d.norm()) / max(norm_b, 1e-30)
    exact = float((a == b).to(torch.float32).mean()) if a.numel() else 1.0
    return {"name": name, "max_abs": max_abs, "rel_l2": rel_l2, "exact": exact}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=str(V.ROOT / "models" / "nemochonk-nano-95b-a7b"))
    parser.add_argument("--golden", default=str(V.ROOT / "refdata" / "nemochonk" / "real-vision"))
    parser.add_argument("--reference", default=str(V.ROOT / "refdata" / "nemochonk" / "reference" / "vllm" / "model_executor" / "models" / "pixtral.py"))
    parser.add_argument("--modes", default="served,fp32")
    parser.add_argument("--cases", default="", help="comma-separated case names (default all in golden manifest)")
    parser.add_argument("--min-avail-gib", type=float, default=60.0)
    args = parser.parse_args(argv)

    model_dir = Path(args.model)
    golden_dir = Path(args.golden)
    avail = V._mem_available_gib()
    print(f"[refcheck] MemAvailable before load: {avail:.1f} GiB (required >= {args.min_avail_gib:.0f} GiB)", flush=True)
    if avail < args.min_avail_gib:
        raise SystemExit(f"MemAvailable {avail:.1f} GiB < {args.min_avail_gib:.0f} GiB")

    params = json.loads((model_dir / "params.json").read_text())
    wanted = {x.strip() for x in args.cases.split(",") if x.strip()}
    cfg = V._vision_config(params)

    ns, lift_meta = lift_reference(Path(args.reference))
    print(
        f"[refcheck] lifted {len(lift_meta['definitions'])} definitions from "
        f"{lift_meta['reference_py']} sha256={lift_meta['sha256']}",
        flush=True,
    )

    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    for mode in modes:
        if mode not in ("served", "fp32"):
            raise SystemExit(f"unknown mode {mode}")
        dtype = torch.bfloat16 if mode == "served" else torch.float32
        golden_file = golden_dir / "goldens" / mode / "vision.safetensors"
        mode_manifest = json.loads((golden_dir / "goldens" / mode / "manifest.json").read_text())
        cases = mode_manifest["cases"]
        if wanted:
            cases = [c for c in cases if c["name"] in wanted]
            if not cases:
                raise SystemExit("no selected cases")
        ours_all = load_file(str(golden_file))
        tensors = load_vision_tensors(model_dir, params, dtype)
        vt, pre_norm, merger, adapter = build_reference(ns, tensors, params, dtype)

        for case in cases:
            name = case["name"]
            patches = ours_all[f"{name}.inputs.patches"].to(torch.float32)
            grids = [(int(r[0]), int(r[1])) for r in ours_all[f"{name}.inputs.grids"].tolist()]
            cap = run_reference(
                ns, vt, pre_norm, merger, adapter, patches,
                grids, cfg["patch"], cfg["channels"], cfg["merge"],
            )
            # Compare all overlapping fields; also compare per-image projections.
            fields = sorted(k for k in cap if f"{name}.{k}" in ours_all)
            rows_out = []
            for field in fields:
                cmp = compare_tensor(field, ours_all[f"{name}.{field}"], cap[field])
                rows_out.append(cmp)
                if "shape_mismatch" in cmp:
                    print(
                        f"REFCHECK {mode} {name} {field} SHAPE_MISMATCH "
                        f"ours={cmp['shape_mismatch'][0]} ref={cmp['shape_mismatch'][1]}",
                        flush=True,
                    )
                elif cmp.get("nonfinite"):
                    print(f"REFCHECK {mode} {name} {field} NONFINITE", flush=True)
                else:
                    print(
                        f"REFCHECK {mode} {name} {field} "
                        f"max_abs={cmp['max_abs']:.6e} rel_l2={cmp['rel_l2']:.6e} "
                        f"exact={cmp['exact']:.6f}",
                        flush=True,
                    )
            # Summary for this case
            layer_outs = [r for r in rows_out if r["name"].startswith("layer.") and r["name"].endswith(".out")]
            proj = next(r for r in rows_out if r["name"] == "projected")
            worst = max(rows_out, key=lambda r: r.get("rel_l2", 0.0))
            print(
                f"REFCHECK-SUMMARY {mode} {name} fields={len(rows_out)} "
                f"worst={worst['name']} worst_rel_l2={worst.get('rel_l2', 0.0):.6e} "
                f"worst_max_abs={worst.get('max_abs', 0.0):.6e} "
                f"projected_rel_l2={proj.get('rel_l2', 0.0):.6e} "
                f"projected_exact={proj.get('exact', 0.0):.6f} "
                f"layer_out_max_rel_l2={max((r.get('rel_l2', 0.0) for r in layer_outs), default=0.0):.6e}",
                flush=True,
            )
        del vt, pre_norm, merger, adapter, tensors
        del ours_all
    return 0


if __name__ == "__main__":
    sys.exit(main())
