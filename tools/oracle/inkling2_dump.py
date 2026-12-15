"""Golden-tensor dumper for the Inkling-2-Mini correctness oracle.

Usage::

    refdata/venv-oracle/bin/python -m tools.oracle.inkling2_dump \
        --model tools/oracle/tiny-inkling2 \
        --out refdata/oracle/tiny-inkling2-fp32-w4a4 \
        --mode fp32-w4a4

    refdata/venv-oracle/bin/python -m tools.oracle.inkling2_dump \
        --model tools/oracle/tiny-inkling2 \
        --out refdata/oracle/tiny-inkling2-hf-stock \
        --mode hf-stock --decode 4 --image refdata/test-image.png

Modes:

* ``fp32-w4a4`` (default, primary upstream-accurate reference):
  1. Patches attention score computation (``q @ k^T * scale + pos_bias + mask``,
     sinks, softmax, ``attn_weights @ v``) to run in FP32.
  2. Applies exact SGLang ``required_activation_quantization`` before expert
     GEMMs: ``fouroversix_mae`` per-token NVFP4 fake-quantization for NVFP4
     layers and block-32 UE8M0 E4M3 fake-quantization for MXFP8 layers (both
     before ``w13`` and after softcapped SwiGLU before ``w2``), accumulating GEMMs
     in FP32.
  3. Computes ``lm_head`` (``unembed``) with FP32 output before applying
     ``final_logit_softcapping * tanh(logits / final_logit_softcapping)``.
* ``hf-stock``:
  Runs stock HF ``Inkling2LoopForConditionalGeneration`` unmodified.

Output layout (all under ``--out``):

* ``manifest.json``          run metadata, tensor index, versions, self-checks
* ``<tensor_name>.bin``      raw little-endian tensor payloads (fp32 / int32 / int64)
* ``forward.safetensors``    all forward tensors in safetensors format
* ``forward.json``           per-tensor safetensors manifest
* ``decode.safetensors`` / ``decode.json`` (when ``--decode > 0``)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import platform
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file, save_file

_FLT_MAX = 3.4028234663852886e38


# ---------------------------------------------------------------------------
# Activation fake-quantization (SGLang upstream-exact reference)
# ---------------------------------------------------------------------------
def _e2m1_round_torch(x: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch emulation of ``cvt.rn.satfinite.e2m1x2.f32``."""
    a = x.abs()
    r = torch.where(
        a <= 0.25,
        0.0,
        torch.where(
            a < 0.75,
            0.5,
            torch.where(
                a <= 1.25,
                1.0,
                torch.where(
                    a < 1.75,
                    1.5,
                    torch.where(
                        a <= 2.5,
                        2.0,
                        torch.where(a < 3.5, 3.0, torch.where(a <= 5.0, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )
    return torch.where(x < 0, -r, r)


def fake_quantize_nvfp4_fouroversix(x: torch.Tensor) -> torch.Tensor:
    """Exact ``fouroversix_mae`` per-token amax NVFP4 fake-quantization.

    Matches ``inkling2_experts_sm90.py`` lines 115-136 (``outer_scale = amax / 1536``,
    trying ``/ 6`` vs ``/ 4`` E4M3 block scales and picking minimum block-16 MAE).
    """
    rows, width = x.shape
    if rows == 0:
        return x
    assert width % 16 == 0, f"NVFP4 width must be a multiple of 16, got {width}"

    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)  # [rows, 1]
    nonzero = amax > 0
    safe_amax = torch.where(nonzero, amax, torch.ones_like(amax))

    encoder_scale = torch.clamp(1536.0 / safe_amax, max=_FLT_MAX)
    decoder_scale = 1.0 / encoder_scale
    outer_scale = safe_amax * (1.0 / 1536.0)

    x_blk = xf.reshape(rows, width // 16, 16)
    block_max = x_blk.abs().amax(dim=-1)  # [rows, width // 16]

    scale6 = torch.clamp(block_max * (encoder_scale * (1.0 / 6.0)), max=448.0).to(torch.float8_e4m3fn).float()
    scale4 = torch.clamp(block_max * (encoder_scale * 0.25), max=448.0).to(torch.float8_e4m3fn).float()

    denom6 = scale6 * decoder_scale
    denom4 = scale4 * decoder_scale
    inv6 = torch.where(denom6 > 0, torch.clamp(1.0 / denom6.clamp(min=1e-38), max=_FLT_MAX), torch.zeros_like(denom6))
    inv4 = torch.where(denom4 > 0, torch.clamp(1.0 / denom4.clamp(min=1e-38), max=_FLT_MAX), torch.zeros_like(denom4))

    rec6 = _e2m1_round_torch(x_blk * inv6.unsqueeze(-1)) * scale6.unsqueeze(-1) * outer_scale.unsqueeze(-1)
    rec4 = _e2m1_round_torch(x_blk * inv4.unsqueeze(-1)) * scale4.unsqueeze(-1) * outer_scale.unsqueeze(-1)

    err6 = (rec6 - x_blk).abs().sum(dim=-1)
    err4 = (rec4 - x_blk).abs().sum(dim=-1)
    choose4 = (err4 < err6).unsqueeze(-1)

    y = torch.where(choose4, rec4, rec6).reshape(rows, width)
    return torch.where(nonzero, y, torch.zeros_like(y))


def fake_quantize_mxfp8(x: torch.Tensor) -> torch.Tensor:
    """Exact block-32 UE8M0 E4M3 activation fake-quantization."""
    rows, width = x.shape
    if rows == 0:
        return x
    assert width % 32 == 0, f"MXFP8 width must be a multiple of 32, got {width}"

    x_blk = x.float().reshape(rows, width // 32, 32)
    block_max = x_blk.abs().amax(dim=-1)
    nonzero = block_max > 0
    safe_max = torch.where(nonzero, block_max, torch.ones_like(block_max))

    unbiased_exp = torch.ceil(torch.log2(safe_max / 448.0)).to(torch.int32)
    biased_exp = torch.where(nonzero, (unbiased_exp + 127).clamp(0, 254), torch.zeros_like(unbiased_exp))
    scale = torch.exp2((biased_exp - 127).float())

    q = (x_blk / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    y = torch.where(nonzero.unsqueeze(-1), q * scale.unsqueeze(-1), torch.zeros_like(x_blk))
    return y.reshape(rows, width)


# ---------------------------------------------------------------------------
# Pure PIL/PyTorch Inkling2 image preprocessing (no torchvision dependency)
# ---------------------------------------------------------------------------
def preprocess_inkling2_image(image_path: str, model_dir: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Reproduce ``Inkling2ImageProcessor`` exactly without requiring ``torchvision``."""
    proc_path = os.path.join(model_dir, "processor_config.json")
    cfg_path = os.path.join(model_dir, "config.json")

    if os.path.exists(proc_path):
        with open(proc_path) as fh:
            ip = json.load(fh).get("image_processor", {})
    else:
        ip = {}

    with open(cfg_path) as fh:
        vc = json.load(fh)["vision_config"]
    default_size = vc["native_patch_size"] * vc["adapter_merge_size"]

    size_cfg = ip.get("size", {"height": default_size, "width": default_size})
    size_h = int(size_cfg["height"])
    size_w = int(size_cfg["width"])
    do_convert_rgb = ip.get("do_convert_rgb", True)
    do_rescale = ip.get("do_rescale", True)
    rescale_factor = float(ip.get("rescale_factor", 1.0 / 255.0))
    do_normalize = ip.get("do_normalize", True)
    image_mean = ip.get("image_mean", [0.5, 0.5, 0.5])
    image_std = ip.get("image_std", [0.5, 0.5, 0.5])

    pil_img = ImageOps.exif_transpose(Image.open(image_path))
    if do_convert_rgb:
        mode = "RGBA" if pil_img.has_transparency_data else "RGB"
        pil_img = pil_img.convert(mode)
    arr = np.asarray(pil_img, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    img = torch.from_numpy(arr.copy()).permute(2, 0, 1)  # [C, H, W]

    if img.shape[0] == 4:
        height, width = img.shape[1], img.shape[2]
        r_idx = torch.arange(height)[:, None] // 8
        c_idx = torch.arange(width)[None, :] // 8
        background = torch.where((r_idx + c_idx) % 2 == 0, 204, 153)
        rgba = img.to(torch.int32)
        alpha = rgba[3:4]
        img = ((rgba[:3] * alpha + background * (255 - alpha) + 127) // 255).to(torch.uint8)

    channels, height, width = img.shape
    rows = math.ceil(height / size_h)
    cols = math.ceil(width / size_w)
    pad_h = rows * size_h - height
    pad_w = cols * size_w - width

    img_f = F.pad(img.float(), (0, pad_w, 0, pad_h), value=-1.0)
    if do_rescale and do_normalize:
        inv_scale = 1.0 / rescale_factor
        mean_t = torch.tensor(image_mean, dtype=torch.float32)[:, None, None] * inv_scale
        std_t = torch.tensor(image_std, dtype=torch.float32)[:, None, None] * inv_scale
        img_f = (img_f - mean_t) / std_t
    elif do_normalize:
        mean_t = torch.tensor(image_mean, dtype=torch.float32)[:, None, None]
        std_t = torch.tensor(image_std, dtype=torch.float32)[:, None, None]
        img_f = (img_f - mean_t) / std_t
    elif do_rescale:
        img_f = img_f * rescale_factor

    patches = img_f.reshape(channels, rows, size_h, cols, size_w).permute(1, 3, 2, 4, 0)
    pixel_values = patches.flatten(0, 1).contiguous()
    image_grid_thw = torch.tensor([[1, rows, cols]], dtype=torch.long)
    return pixel_values, image_grid_thw


# ---------------------------------------------------------------------------
# Mode patches for fp32-w4a4
# ---------------------------------------------------------------------------
def _load_layer_quant_kinds(model_dir: str) -> dict[int, str]:
    """Read ``hf_quant_config.json`` and map decoder layer index -> ``'nvfp4'`` | ``'mxfp8'``."""
    qpath = os.path.join(model_dir, "hf_quant_config.json")
    if not os.path.exists(qpath):
        return {}
    with open(qpath) as fh:
        qcfg = json.load(fh)
    kinds: dict[int, str] = {}
    for group in qcfg.get("model", {}).get("parameter_groups", []):
        compute = group.get("compute_dtype")
        if compute not in ("nvfp4", "mxfp8"):
            continue
        for tname in group.get("tensors", []):
            parts = tname.split(".")
            # model.llm.layers.{idx}.mlp.experts.w13_weight
            if len(parts) >= 4 and parts[0] == "model" and parts[1] == "llm" and parts[2] == "layers":
                kinds[int(parts[3])] = compute
    return kinds


def _fp32_eager_attention_forward(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    **kwargs,
):
    from transformers.models.inkling2_loop.modeling_inkling2_loop import repeat_kv

    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query.float(), key_states.float().transpose(2, 3)) * scaling
    if position_bias is not None:
        attn_weights = attn_weights + position_bias.float()
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask.float()

    if sinks is not None:
        combined_logits = torch.cat([attn_weights, sinks.float()], dim=-1)
        attn_probs = F.softmax(combined_logits, dim=-1)[..., :-1]
    else:
        attn_probs = F.softmax(attn_weights, dim=-1, dtype=torch.float32)

    attn_probs = F.dropout(attn_probs, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_probs, value_states.float())
    attn_output = attn_output.transpose(1, 2).contiguous().to(query.dtype)
    return attn_output, attn_probs


_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


class _CheckpointTensorReader:
    """Lazy reader for raw checkpoint safetensors without dtype truncation."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self._handles: dict[str, Any] = {}
        index_path = os.path.join(model_dir, "model.safetensors.index.json")
        single_path = os.path.join(model_dir, "model.safetensors")
        if os.path.exists(index_path):
            with open(index_path) as fh:
                self._weight_map = json.load(fh)["weight_map"]
        elif os.path.exists(single_path):
            self._weight_map = {k: "model.safetensors" for k in self._open(single_path).keys()}
        else:
            raise FileNotFoundError(f"No model.safetensors(.index.json) in {model_dir}")

    def _open(self, path: str):
        if path not in self._handles:
            self._handles[path] = safe_open(path, framework="pt", device="cpu")
        return self._handles[path]

    def get(self, key: str, device: torch.device) -> torch.Tensor:
        shard = self._weight_map[key]
        return self._open(os.path.join(self.model_dir, shard)).get_tensor(key).to(device)

    def close(self) -> None:
        self._handles.clear()


def _deinterleave_dim1_2d(w: torch.Tensor) -> torch.Tensor:
    """Apply ``Interleave(dim=1)`` equivalent to a single expert ``[2 * inter, cols]`` matrix."""
    rows, cols = w.shape
    return w.reshape(rows // 2, 2, cols).transpose(0, 1).reshape(rows, cols).contiguous()


def _make_expert_weight_getter(
    reader: _CheckpointTensorReader,
    prefix: str,
    proj: str,
    qkind: str,
    device: torch.device,
    byte_to_values: torch.Tensor | None,
    interleave: bool,
):
    weight = reader.get(f"{prefix}{proj}_weight", device)
    scale = reader.get(f"{prefix}{proj}_weight_scale", device)
    if qkind == "nvfp4":
        amax = reader.get(f"{prefix}{proj}_weight_amax", device).float()
        denom = reader.get(f"{prefix}{proj}_weight_outer_scale_denominator", device).float()
        expert_factor = amax / denom

        def get_nvfp4(e_idx: int) -> torch.Tensor:
            codes = weight[e_idx].to(torch.uint8).long()
            blk_scale = scale[e_idx].float()
            vals = byte_to_values[codes].view(*blk_scale.shape, 16) * blk_scale[..., None]
            vals = vals * expert_factor[e_idx]
            out = vals.reshape(weight.shape[1], weight.shape[2] * 2)
            return _deinterleave_dim1_2d(out) if interleave else out

        return get_nvfp4

    def get_mxfp8(e_idx: int) -> torch.Tensor:
        blk_scale = scale[e_idx].float()
        vals = weight[e_idx].float().view(*blk_scale.shape, 32) * torch.exp2(blk_scale - 127.0)[..., None]
        out = vals.reshape(weight.shape[1], weight.shape[2])
        return _deinterleave_dim1_2d(out) if interleave else out

    return get_mxfp8


@contextlib.contextmanager
def apply_fp32_w4a4_patches(model, model_dir: str, patch_attn_and_head: bool = True):
    """Apply FP32 attention, exact FP32 dequantized experts, SGLang activation fake-quant, and FP32 lm_head patches."""
    from transformers.models.inkling2_loop import modeling_inkling2_loop

    orig_eager_attn = modeling_inkling2_loop.eager_attention_forward
    if patch_attn_and_head:
        modeling_inkling2_loop.eager_attention_forward = _fp32_eager_attention_forward

    layer_quant = _load_layer_quant_kinds(model_dir)
    reader = _CheckpointTensorReader(model_dir) if layer_quant else None
    byte_lut_cache: dict[torch.device, torch.Tensor] = {}
    orig_expert_forwards: list[tuple[Any, Any]] = []
    try:
        for idx, layer in enumerate(model.model.language_model.layers):
            qkind = layer_quant.get(idx)
            if qkind is None:
                continue
            quant_fn = fake_quantize_nvfp4_fouroversix if qkind == "nvfp4" else fake_quantize_mxfp8
            experts = layer.mlp.experts
            exp_dev = experts.gate_up_proj.device
            if qkind == "nvfp4" and exp_dev not in byte_lut_cache:
                e2m1 = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=exp_dev)
                byte = torch.arange(256, device=exp_dev)
                byte_lut_cache[exp_dev] = torch.stack((e2m1[byte & 0xF], e2m1[byte >> 4]), dim=-1)
            prefix = f"model.llm.layers.{idx}.mlp.experts."
            get_w13 = _make_expert_weight_getter(
                reader, prefix, "w13", qkind, exp_dev, byte_lut_cache.get(exp_dev), interleave=True
            )
            get_w2 = _make_expert_weight_getter(
                reader, prefix, "w2", qkind, exp_dev, byte_lut_cache.get(exp_dev), interleave=False
            )
            orig_expert_forwards.append((experts, experts.forward))

            def make_forward(exp_mod, qf, w13_fn, w2_fn):
                def patched_forward(hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
                    final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
                    with torch.no_grad():
                        expert_mask = F.one_hot(top_k_index, num_classes=exp_mod.num_experts + 1).permute(2, 1, 0)
                        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

                    x_q = qf(hidden_states.float())
                    for expert_idx in expert_hit:
                        e_idx = int(expert_idx[0].item())
                        if e_idx == exp_mod.num_experts:
                            continue
                        top_k_pos, token_idx = torch.where(expert_mask[e_idx])
                        q_in = x_q[token_idx]
                        gate_up = F.linear(q_in, w13_fn(e_idx)).to(torch.bfloat16)
                        activated = exp_mod._apply_gate(gate_up).to(torch.bfloat16)
                        q_act = qf(activated.float())
                        w2_out = F.linear(q_act, w2_fn(e_idx)).to(torch.bfloat16)
                        w_e = top_k_weights[token_idx, top_k_pos, None].float()
                        final_hidden_states.index_add_(0, token_idx, w2_out.float() * w_e)

                    return final_hidden_states.to(hidden_states.dtype)

                return patched_forward

            experts.forward = make_forward(experts, quant_fn, get_w13, get_w2)
    finally:
        if reader is not None:
            reader.close()

    lm_head = model.lm_head
    orig_lm_head_forward = lm_head.forward

    def fp32_lm_head_forward(hidden_states: torch.Tensor) -> torch.Tensor:
        bias = lm_head.bias.float() if lm_head.bias is not None else None
        return F.linear(hidden_states.float(), lm_head.weight.float(), bias)

    if patch_attn_and_head:
        lm_head.forward = fp32_lm_head_forward

    try:
        yield
    finally:
        modeling_inkling2_loop.eager_attention_forward = orig_eager_attn
        for exp_mod, orig_fwd in orig_expert_forwards:
            exp_mod.forward = orig_fwd
        lm_head.forward = orig_lm_head_forward


# ---------------------------------------------------------------------------
# Probe hooks for Inkling2LoopForConditionalGeneration
# ---------------------------------------------------------------------------
class Inkling2Probe:
    """Captures every Inkling-2-Mini intermediate per visit ``v0..v{V-1}``."""

    def __init__(self, model):
        self.model = model
        self.text_model = model.model.language_model
        self.vision_tower = model.model.vision_tower
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self.reset()

    def reset(self) -> None:
        self.embed_out: torch.Tensor | None = None
        self.vision_out: torch.Tensor | None = None
        self.final_norm: torch.Tensor | None = None
        self.visits: list[dict[str, torch.Tensor]] = []
        self._active_visit: int = -1

    def install(self) -> "Inkling2Probe":
        def text_pre_hook(_mod, _args, kwargs):
            if "inputs_embeds" in kwargs and kwargs["inputs_embeds"] is not None:
                self.embed_out = kwargs["inputs_embeds"].detach().clone()

        def embed_hook(_mod, _args, output):
            if self.embed_out is None and isinstance(output, torch.Tensor):
                self.embed_out = output.detach().clone()

        def norm_hook(_mod, _args, output):
            if isinstance(output, torch.Tensor):
                self.final_norm = output.detach().clone()

        def vision_hook(_mod, _args, output):
            pooler = getattr(output, "pooler_output", None)
            if isinstance(pooler, torch.Tensor):
                self.vision_out = pooler.detach().clone()

        self._handles.append(self.text_model.register_forward_pre_hook(text_pre_hook, with_kwargs=True))
        self._handles.append(self.text_model.embed_tokens.register_forward_hook(embed_hook))
        self._handles.append(self.text_model.norm.register_forward_hook(norm_hook))
        if self.vision_tower is not None:
            self._handles.append(self.vision_tower.register_forward_hook(vision_hook))

        for layer in self.text_model.layers:
            def layer_pre_hook(_mod, _args, _kwargs):
                self._active_visit = len(self.visits)
                self.visits.append({})

            def layer_hook(_mod, _args, output):
                t = output[0] if isinstance(output, tuple) else output
                self.visits[self._active_visit]["layer_out"] = t.detach().clone()

            def attn_pre_hook(_mod, args, kwargs):
                hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                self.visits[self._active_visit]["attn_in"] = hs.detach().clone()

            def attn_hook(_mod, _args, output):
                t = output[0] if isinstance(output, tuple) else output
                self.visits[self._active_visit]["attn_out"] = t.detach().clone()

            def post_attn_sconv_hook(_mod, _args, output):
                self.visits[self._active_visit]["post_attn_sconv"] = output.detach().clone()

            def mlp_pre_hook(_mod, args):
                self.visits[self._active_visit]["mlp_in"] = args[0].detach().clone()

            def gate_hook(_mod, _args, output):
                logits, weights, indices = output
                self.visits[self._active_visit]["router_logits"] = logits.detach().to(torch.float32).clone()
                self.visits[self._active_visit]["router_indices"] = indices.detach().to(torch.int32).clone()
                self.visits[self._active_visit]["router_weights"] = weights.detach().to(torch.float32).clone()

            def mlp_hook(_mod, _args, output):
                self.visits[self._active_visit]["moe_out"] = output.detach().clone()

            self._handles.append(layer.register_forward_pre_hook(layer_pre_hook, with_kwargs=True))
            self._handles.append(layer.register_forward_hook(layer_hook))
            self._handles.append(layer.self_attn.register_forward_pre_hook(attn_pre_hook, with_kwargs=True))
            self._handles.append(layer.self_attn.register_forward_hook(attn_hook))
            self._handles.append(layer.post_attention_convolution.register_forward_hook(post_attn_sconv_hook))
            self._handles.append(layer.mlp.register_forward_pre_hook(mlp_pre_hook, with_kwargs=False))
            self._handles.append(layer.mlp.gate.register_forward_hook(gate_hook))
            self._handles.append(layer.mlp.register_forward_hook(mlp_hook))

        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


# ---------------------------------------------------------------------------
# Input & artifact helpers
# ---------------------------------------------------------------------------
def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


def _to_storage(tensor: torch.Tensor) -> tuple[torch.Tensor, str]:
    native = _dtype_name(tensor.dtype)
    if tensor.is_floating_point():
        stored = tensor.detach().to(torch.float32)
    else:
        stored = tensor.detach()
    stored = stored.contiguous()
    if stored.data_ptr() == tensor.data_ptr():
        stored = stored.clone()
    return stored.cpu(), native


def _tensor_to_bytes(tensor: torch.Tensor) -> bytes:
    if tensor.dtype == torch.float32:
        return tensor.numpy().astype("<f4", copy=False).tobytes()
    if tensor.dtype == torch.int32:
        return tensor.numpy().astype("<i4", copy=False).tobytes()
    if tensor.dtype == torch.int64:
        return tensor.numpy().astype("<i8", copy=False).tobytes()
    raise TypeError(f"Unsupported storage dtype for raw .bin: {tensor.dtype}")


def parse_ids_arg(ids_arg: str | None, vocab_limit: int, seq_len: int, seed: int, eos_token_id: int | None) -> list[int]:
    if ids_arg is None:
        g = torch.Generator().manual_seed(seed)
        ids = torch.randint(0, vocab_limit, (seq_len,), generator=g, dtype=torch.long)
        if eos_token_id is not None and 0 <= eos_token_id < vocab_limit and seq_len > 17:
            ids[::17] = eos_token_id
        return ids.tolist()
    if os.path.isfile(ids_arg):
        with open(ids_arg) as fh:
            raw = fh.read().replace(",", " ").split()
        return [int(x) for x in raw]
    return [int(x.strip()) for x in ids_arg.split(",") if x.strip()]


def build_input_ids(
    ids_arg: str | None,
    vocab_limit: int,
    seq_len: int,
    seed: int,
    eos_token_id: int | None,
    image_token_id: int,
    image_grid_thw: torch.Tensor | None,
) -> torch.Tensor:
    ids = parse_ids_arg(ids_arg, vocab_limit, seq_len, seed, eos_token_id)
    if image_grid_thw is not None:
        n_img = int(image_grid_thw.prod().item())
        count = ids.count(image_token_id)
        if count == 1:
            pos = ids.index(image_token_id)
            ids = ids[:pos] + [image_token_id] * n_img + ids[pos + 1 :]
        elif count == n_img:
            pass
        else:
            ids = [image_token_id] * n_img + [tid for tid in ids if tid != image_token_id]
    return torch.tensor([ids], dtype=torch.long)


def write_artifacts(
    out_dir: str,
    stem: str,
    tensors: dict[str, torch.Tensor],
    desc: dict[str, str],
    write_bins: bool = True,
) -> dict[str, Any]:
    storage: dict[str, torch.Tensor] = {}
    manifest: dict[str, Any] = {}
    for name, tensor in tensors.items():
        stored, native = _to_storage(tensor)
        storage[name] = stored
        entry: dict[str, Any] = {
            "dtype": _dtype_name(stored.dtype),
            "shape": list(stored.shape),
            "upstream_dtype": native,
            "description": desc.get(name, ""),
        }
        if write_bins:
            bin_name = f"{name}.bin"
            with open(os.path.join(out_dir, bin_name), "wb") as bf:
                bf.write(_tensor_to_bytes(stored))
            entry["file"] = bin_name
        manifest[name] = entry

    save_file(storage, os.path.join(out_dir, f"{stem}.safetensors"))
    with open(os.path.join(out_dir, f"{stem}.json"), "w") as fh:
        json.dump({"tensors": manifest}, fh, indent=2)
    return manifest


def _collect_visit_tensors(
    probe: Inkling2Probe,
    prefix: str,
    out: dict[str, torch.Tensor],
    desc: dict[str, str],
) -> None:
    visit_descs = {
        "attn_in": "Input hidden states to self_attn [batch, seq_len, hidden_size]",
        "attn_out": "Output of self_attn (after o_proj) [batch, seq_len, hidden_size]",
        "post_attn_sconv": "Output of post_attention_convolution [batch, seq_len, hidden_size]",
        "mlp_in": "Input hidden states to mlp (post_attention_layernorm) [batch, seq_len, hidden_size]",
        "router_logits": "MoE router logits [tokens, num_experts] (float32)",
        "router_indices": "MoE router top-k expert indices [tokens, top_k] (int32)",
        "router_weights": "MoE router top-k normalized weights [tokens, top_k] (float32)",
        "moe_out": "MoE block output [batch, seq_len, hidden_size]",
        "layer_out": "Decoder layer output [batch, seq_len, hidden_size]",
    }
    for v_idx, v_dict in enumerate(probe.visits):
        for key, label in visit_descs.items():
            if key in v_dict:
                name = f"{prefix}v{v_idx}.{key}"
                out[name] = v_dict[key]
                desc[name] = label


def _default_device(model_dir: str) -> str:
    with open(os.path.join(model_dir, "config.json")) as fh:
        cfg = json.load(fh)
    tc = cfg.get("text_config", cfg)
    if tc.get("num_hidden_layers", 24) <= 8 or "tiny" in os.path.basename(os.path.abspath(model_dir)).lower():
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _manifest_path(p: str | None, root: str | None) -> str | None:
    if p is None:
        return None
    if root is None:
        return os.path.abspath(p)
    return os.path.relpath(os.path.abspath(p), os.path.abspath(root))


def _versions() -> dict[str, Any]:
    import transformers

    return {
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="checkpoint directory")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--ids", default=None, help="comma-separated token ids or path to ids file")
    parser.add_argument("--seq-len", type=int, default=48, help="synthetic sequence length when --ids is omitted")
    parser.add_argument("--seed", type=int, default=1234, help="RNG seed for synthetic --ids")
    parser.add_argument("--mode", default="fp32-w4a4", choices=["fp32-w4a4", "bf16-w4a4", "hf-stock"], help="oracle reference mode")
    parser.add_argument("--decode", type=int, default=0, help="optional autoregressive decode steps")
    parser.add_argument("--decode-ids", default=None,
                        help="teacher-force decode steps from this decode.safetensors's decode.input_ids")
    parser.add_argument("--relative-paths", default=None, metavar="ROOT",
                        help="write manifest paths relative to ROOT and omit .bin file entries")
    parser.add_argument("--image", default=None, help="optional image path for vision + multimodal dump")
    parser.add_argument("--device", default=None, choices=["cpu", "cuda"], help="compute device (default: cpu for tiny, cuda for real)")
    parser.add_argument("--device-map", default=None, help="optional accelerate device_map")
    args = parser.parse_args(argv)

    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopForConditionalGeneration,
    )

    device = args.device or _default_device(args.model)
    os.makedirs(args.out, exist_ok=True)

    load_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "use_kernels": False,
        "attn_implementation": "eager",
    }
    if args.device_map is not None:
        load_kwargs["device_map"] = args.device_map

    print(f"[inkling2_dump] loading {args.model} (mode={args.mode}, device={device}) ...", flush=True)
    t0 = time.time()
    model = Inkling2LoopForConditionalGeneration.from_pretrained(args.model, **load_kwargs)
    model.eval()
    if args.device_map is None:
        model.to(device)
    print(f"[inkling2_dump] loaded in {time.time() - t0:.2f}s", flush=True)

    tc = model.model.language_model.config
    eos_token_id = tc.eos_token_id[0] if isinstance(tc.eos_token_id, list) else tc.eos_token_id
    vocab_limit = int(tc.unpadded_vocab_size)
    image_token_id = int(model.config.image_token_id)

    pixel_values = None
    image_grid_thw = None
    if args.image is not None:
        pixel_values, image_grid_thw = preprocess_inkling2_image(args.image, args.model)
        print(
            f"[inkling2_dump] preprocessed image {args.image}: "
            f"pixel_values={tuple(pixel_values.shape)}, grid={image_grid_thw.tolist()}",
            flush=True,
        )

    input_ids = build_input_ids(
        args.ids,
        vocab_limit=vocab_limit,
        seq_len=args.seq_len,
        seed=args.seed,
        eos_token_id=eos_token_id,
        image_token_id=image_token_id,
        image_grid_thw=image_grid_thw,
    )

    run_dev = next(model.parameters()).device
    input_ids_dev = input_ids.to(run_dev)
    pv_dev = pixel_values.to(run_dev) if pixel_values is not None else None
    grid_dev = image_grid_thw.to(run_dev) if image_grid_thw is not None else None

    probe = Inkling2Probe(model).install()
    if args.mode == "fp32-w4a4":
        ctx = apply_fp32_w4a4_patches(model, args.model, patch_attn_and_head=True)
    elif args.mode == "bf16-w4a4":
        ctx = apply_fp32_w4a4_patches(model, args.model, patch_attn_and_head=False)
    else:
        ctx = contextlib.nullcontext()

    tensors: dict[str, torch.Tensor] = {}
    desc: dict[str, str] = {}
    checks: dict[str, Any] = {}

    with ctx:
        probe.reset()
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids_dev,
                pixel_values=pv_dev,
                image_grid_thw=grid_dev,
                use_cache=args.decode > 0,
            )

        assert probe.embed_out is not None
        assert probe.final_norm is not None
        assert len(probe.visits) == tc.total_num_hidden_layers, (
            f"expected {tc.total_num_hidden_layers} visits, captured {len(probe.visits)}"
        )

        tensors["input_ids"] = input_ids
        desc["input_ids"] = "Prompt token IDs [batch, seq_len]"
        tensors["embed_out"] = probe.embed_out
        desc["embed_out"] = "Input embeddings entering language_model [batch, seq_len, hidden_size]"
        _collect_visit_tensors(probe, "", tensors, desc)
        tensors["final_norm"] = probe.final_norm
        desc["final_norm"] = "Final RMSNorm output before lm_head [batch, seq_len, hidden_size]"
        tensors["logits"] = outputs.logits
        desc["logits"] = "Softcapped LM-head logits [batch, seq_len, unpadded_vocab_size]"

        if pixel_values is not None and image_grid_thw is not None:
            assert probe.vision_out is not None
            tensors["pixel_values"] = pixel_values
            desc["pixel_values"] = "Preprocessed image patches [num_image_tokens, H, W, 3]"
            tensors["image_grid_thw"] = image_grid_thw
            desc["image_grid_thw"] = "Image grid [num_images, 3] (T, H_tokens, W_tokens)"
            tensors["vision_out"] = probe.vision_out
            desc["vision_out"] = "Vision merger pooler output [num_image_tokens, hidden_size]"

        # Verify finiteness
        for name, t in tensors.items():
            if t.is_floating_point() and not torch.isfinite(t).all():
                raise RuntimeError(f"Non-finite values in {name}")

        fwd_manifest = write_artifacts(args.out, "forward", tensors, desc, write_bins=args.relative_paths is None)
        print(f"[inkling2_dump] wrote {len(fwd_manifest)} forward tensors + .bin files to {args.out}", flush=True)

        decode_manifest: dict[str, Any] | None = None
        if args.decode > 0:
            dec_tensors: dict[str, torch.Tensor] = {}
            dec_desc: dict[str, str] = {}
            cache = outputs.cache
            teacher_ids = None
            if args.decode_ids is not None:
                teacher_ids = load_file(args.decode_ids)["decode.input_ids"].to(dtype=torch.long)
                if teacher_ids.ndim != 2 or teacher_ids.shape[0] != 1:
                    raise SystemExit(f"--decode-ids {args.decode_ids}: decode.input_ids must be [1, steps]")
                if teacher_ids.shape[1] < args.decode:
                    raise SystemExit(
                        f"--decode-ids {args.decode_ids}: {teacher_ids.shape[1]} steps, need {args.decode}")
                next_id = teacher_ids[:, 0:1].to(run_dev)
            else:
                next_id = outputs.logits[:, -1:].argmax(dim=-1)
            generated: list[torch.Tensor] = []
            step_logits: list[torch.Tensor] = []

            for step in range(args.decode):
                probe.reset()
                with torch.no_grad():
                    step_out = model(input_ids=next_id, cache=cache, use_cache=True)
                cache = step_out.cache
                step_logits.append(step_out.logits)
                prefix = f"step.{step}."
                dec_tensors[f"{prefix}input_ids"] = next_id
                dec_desc[f"{prefix}input_ids"] = "Decode input token [batch, 1]"
                dec_tensors[f"{prefix}embed_out"] = probe.embed_out
                dec_desc[f"{prefix}embed_out"] = "Decode step embedding [batch, 1, hidden_size]"
                _collect_visit_tensors(probe, prefix, dec_tensors, dec_desc)
                dec_tensors[f"{prefix}final_norm"] = probe.final_norm
                dec_desc[f"{prefix}final_norm"] = "Decode step final RMSNorm [batch, 1, hidden_size]"
                dec_tensors[f"{prefix}logits"] = step_out.logits
                dec_desc[f"{prefix}logits"] = "Decode step logits [batch, 1, unpadded_vocab_size]"

                generated.append(next_id)
                if teacher_ids is not None:
                    next_id = teacher_ids[:, step + 1:step + 2].to(run_dev)
                else:
                    next_id = step_out.logits[:, -1:].argmax(dim=-1)

            dec_ids = torch.cat(generated, dim=1)
            dec_tensors["decode.input_ids"] = dec_ids
            dec_desc["decode.input_ids"] = "Generated decode token IDs [batch, steps]"

            # Self-check against single-shot forward
            full_ids = torch.cat([input_ids_dev, dec_ids], dim=1)
            probe.reset()
            with torch.no_grad():
                single_out = model(
                    input_ids=full_ids,
                    pixel_values=pv_dev,
                    image_grid_thw=grid_dev,
                    use_cache=False,
                )
            ref_logits = single_out.logits[:, input_ids_dev.shape[1] :, :]
            got_logits = torch.cat(step_logits, dim=1)
            diff = (ref_logits.float() - got_logits.float()).abs()
            checks["prefill_decode_vs_single_shot"] = {
                "steps": args.decode,
                "max_abs_diff": float(diff.max().item()),
                "mean_abs_diff": float(diff.mean().item()),
                "bitwise_equal": bool(torch.equal(ref_logits, got_logits)),
            }

            decode_manifest = write_artifacts(args.out, "decode", dec_tensors, dec_desc, write_bins=args.relative_paths is None)
            print(
                f"[inkling2_dump] wrote {len(decode_manifest)} decode tensors "
                f"(max|diff|={checks['prefill_decode_vs_single_shot']['max_abs_diff']:.3e})",
                flush=True,
            )

    probe.remove()

    run_manifest: dict[str, Any] = {
        "model_dir": _manifest_path(args.model, args.relative_paths),
        "out_dir": _manifest_path(args.out, args.relative_paths),
        "mode": args.mode,
        "device": str(run_dev),
        "visits": tc.total_num_hidden_layers,
        "seq_len": int(input_ids.shape[1]),
        "decode_steps": args.decode,
        "decode_ids_from": _manifest_path(args.decode_ids, args.relative_paths),
        "image": _manifest_path(args.image, args.relative_paths) if args.image is not None else None,
        "input_ids": input_ids[0].tolist(),
        "tensors": fwd_manifest,
        "decode_tensors": decode_manifest,
        "checks": checks,
        "text_config": json.loads(tc.to_json_string()),
        "versions": _versions(),
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(run_manifest, fh, indent=2)
    print(f"[inkling2_dump] wrote {os.path.join(args.out, 'manifest.json')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
