"""Tiny random-weight NemoChonk checkpoint and reference goldens for tenyak.

Usage::

    refdata/venv-oracle/bin/python -m tools.oracle.nemochonk.tiny --out refdata/nemochonk/tiny
    refdata/venv-oracle/bin/python -m tools.oracle.nemochonk.tiny --check

The checkpoint mimics the published Mistral consolidated layout (``params.json``
and one safetensors shard): BF16 weights, FP32 power-of-two ``qscale_weight``
block scales for the MXFP8 matrices, packed MXFP4 routed experts, the embedding,
head and MTP layer.

The goldens come in two modes:

* ``fp32``: every computation in float32; FP8/MXFP4 weights are the dequantised
  values after their checkpoint rounding; no activation rounding.
* ``served``: BF16 streams and activations, MXFP8 activation rounding, FP8 KV
  rows (including the MTP layer: the fork defaults the whole engine to
  ``fp8_ds_mla`` and the draft inherits it; ``mtp.dsa.fp8_kv_cache`` is not
  read), and BF16 rounding in the same places as the fork's fused kernels.
  Routed experts take MXFP8 inputs (both w1 and w2), as requested for this
  model's served mode.

All floating golden tensors are stored as float32 (BF16 values are lossless in
float32); raw KV/indexer rows are uint8 bytes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

# Keep the CPU test load modest; the environment asks for at most 6 threads.
torch.set_num_threads(min(6, torch.get_num_threads()))

TINY_SEED = 20261219
TINY_PATTERN = "M-M*EME*E"
PUBLISHED_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)

# Fixed architecture widths (kept where a kernel is specialised).
NUM_GDP_HEADS = 24
GDP_QK_DIM = 128
GDP_V_DIM = 64
GDP_UPDATES = 3
GDP_CONV_K = 4
GDP_GATE_DIM = NUM_GDP_HEADS * GDP_V_DIM  # 1536
NUM_SPARSE_HEADS = 16
SPARSE_HEAD_DIM = 256
NUM_KV_HEADS = 1
INDEXER_HEADS = 4
INDEXER_DIM = 128
INDEX_TOPK = 64
MOE_EXPERTS = 32
MOE_TOPK = 10
ROUTED_SCALE = 3.16
NUM_STREAMS = 3
MAX_FORGET = 0.1
NORM_EPS = 1e-5
INDEXER_NORM_EPS = 1e-6
CLAMP_SCALE = 16.0

# Shrunk sizes.
HIDDEN_SIZE = 128
VOCAB_SIZE = 256
DENSE_INTER = 256
EXPERT_INTER = 256
EXPERT_LATENT = 128
NUM_SHARED_EXPERTS = 1

# Golden shapes.
PREFILL_LEN = 256
DECODE_STEPS = 16
MTP_DEPTH = 3
CHECK_SEQ_LEN = 72

# MXFP4 E2M1 code -> value (mxfp4_utils.py:_E2M1_VALUES).
_E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


# ---------------------------------------------------------------------------
# Layer pattern parser (mirrors vllm/models/mistral/common/layer_pattern.py)
# ---------------------------------------------------------------------------

_HYBRID_MIXER_SYMBOLS = {"M": "linear_attention", "*": "full_attention"}
_HYBRID_FFN_SYMBOLS = {"-": "dense", "E": "moe"}


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str]]:
    mixers: list[str] = []
    ffns: list[str] = []
    for index, symbol in enumerate(pattern):
        if symbol in _HYBRID_MIXER_SYMBOLS:
            mixers.append(_HYBRID_MIXER_SYMBOLS[symbol])
            ffns.append("none")
        elif symbol in _HYBRID_FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = _HYBRID_FFN_SYMBOLS[symbol]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {index} of hybrid_layer_pattern {pattern!r}"
            )
    return mixers, ffns


def blocks_of_sublayers(pattern: str) -> list[int]:
    blocks: list[int] = []
    block = -1
    for symbol in pattern:
        if symbol in _HYBRID_MIXER_SYMBOLS:
            block += 1
        blocks.append(block)
    return blocks


@dataclass(frozen=True)
class BlockSpec:
    index: int
    mixer_sublayer: int
    mixer_char: str  # "M" or "*"
    ffn_sublayer: int | None
    ffn_char: str | None  # None, "-", "E"
    # Checkpoint layer index of the mixer weights (equals mixer_sublayer).
    mixer_layer: int
    # Checkpoint layer index under which the FFN weights live.  Dense FFN uses
    # its own sublayer index; MoE FFN is merged into the mixer's layer index in
    # the published headers (layers.5 holds both attention and the MoE for E at
    # sublayer 6 of the 72-char pattern).
    ffn_layer: int | None

    @property
    def mixer_type(self) -> str:
        return "gdp" if self.mixer_char == "M" else "sparse"

    @property
    def ffn_type(self) -> str:
        if self.ffn_char is None:
            return "none"
        return "dense" if self.ffn_char == "-" else "moe"


def build_block_specs(pattern: str) -> list[BlockSpec]:
    mixers, ffns = parse_hybrid_layer_pattern(pattern)
    specs: list[BlockSpec] = []
    sub = 0
    for block_idx, (mixer_type, ffn_type) in enumerate(zip(mixers, ffns)):
        while pattern[sub] not in "M*":
            raise AssertionError(f"parser/block mismatch at sublayer {sub}")
        mixer_sublayer = sub
        mixer_char = pattern[mixer_sublayer]
        ffn_sublayer = None
        ffn_char = None
        ffn_layer = None
        sub += 1
        if ffn_type != "none":
            ffn_sublayer = sub
            ffn_char = pattern[ffn_sublayer]
            ffn_layer = ffn_sublayer if ffn_char == "-" else mixer_sublayer
            sub += 1
        specs.append(
            BlockSpec(
                index=block_idx,
                mixer_sublayer=mixer_sublayer,
                mixer_char=mixer_char,
                ffn_sublayer=ffn_sublayer,
                ffn_char=ffn_char,
                mixer_layer=mixer_sublayer,
                ffn_layer=ffn_layer,
            )
        )
    if sub != len(pattern):
        raise AssertionError(f"pattern has trailing sublayers: {pattern[sub:]!r}")
    return specs


def build_tiny_blocks() -> list[BlockSpec]:
    return build_block_specs(TINY_PATTERN)


# ---------------------------------------------------------------------------
# Bit-level quantization helpers
# ---------------------------------------------------------------------------

def _f32_to_i32(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float32).contiguous().view(torch.int32)


def _i32_to_f32(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.int32).contiguous().view(torch.float32)


def round_up_pow2_from_bits(raw: torch.Tensor) -> torch.Tensor:
    """(bits + 0x7FFFFF) & 0x7F800000, exactly as the fork's scale helpers."""
    bits = _f32_to_i32(raw)
    return _i32_to_f32((bits.to(torch.int64) + 0x7FFFFF) & 0x7F800000)


def indexer_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row power-of-two FP8 quantization used by indexer q/k and FP8 KV.

    Mirrors ``_ue8m0_scale_from_amax`` and ``_write_fp8_rows_kernel``:
    ``scale = amax / 448`` rounded up to a power of two on the bits; scale 0
    gives quant_scale 0 (so a zero row quantizes to zero).
    """
    x = x.to(torch.float32)
    amax = x.abs().amax(dim=-1)
    raw = amax / 448.0
    scale = round_up_pow2_from_bits(raw)
    quant_scale = torch.where(scale == 0.0, torch.zeros_like(scale), 1.0 / scale)
    q = torch.clamp(x * quant_scale.unsqueeze(-1), -448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale


def mxfp8_quantize_wide(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MXFP8 blocks of 32 using the fused kernel's QUANTIZE bit rule.

    Returns ``(q_fp8, scale_f32, e8m0_u8)``.  ``x`` has shape [..., K] with
    ``K % 32 == 0``; scale shapes are ``[*x.shape[:-1], K // 32]``.
    """
    x = x.to(torch.float32)
    orig = x.shape
    assert orig[-1] % 32 == 0, orig
    blocks = x.reshape(*orig[:-1], orig[-1] // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    raw = amax * (1.0 / 448.0)
    bits = _f32_to_i32(raw)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = torch.clamp(exponent + round_up.to(torch.int32), max=254)
    inv_bits = ((254 - e8m0) << 23).to(torch.int32)
    inv_scale = _i32_to_f32(inv_bits)
    inv_scale = torch.where(e8m0 == 0, torch.zeros_like(inv_scale), inv_scale)
    q = torch.clamp(blocks * inv_scale.unsqueeze(-1), -448.0, 448.0).to(torch.float8_e4m3fn)
    scale = torch.where(
        e8m0 == 0,
        torch.zeros_like(amax),
        torch.exp2((e8m0 - 127).to(torch.float32)),
    )
    return (
        q.reshape(orig),
        scale.reshape(*orig[:-1], orig[-1] // 32),
        e8m0.to(torch.uint8).reshape(*orig[:-1], orig[-1] // 32),
    )


def mxfp8_dequant(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize block-32 (or last-dim group) FP8 to float32."""
    qf = q.to(torch.float32)
    if scale.shape == q.shape[:-1]:
        return qf * scale.unsqueeze(-1)
    blocks = q.shape[-1] // 32
    s = scale.reshape(*q.shape[:-1], blocks)
    return (qf.reshape(*q.shape[:-1], blocks, 32) * s.unsqueeze(-1)).reshape(q.shape)


def mxfp8_round_activation(x: torch.Tensor) -> torch.Tensor:
    q, s, _ = mxfp8_quantize_wide(x)
    return mxfp8_dequant(q, s)


def make_weight_qscale(weight: torch.Tensor) -> torch.Tensor:
    """Power-of-two FP32 block scales [N, K//32] for an MXFP8 checkpoint weight."""
    w = weight.to(torch.float32)
    assert w.ndim == 2 and w.shape[1] % 32 == 0, w.shape
    n, k = w.shape
    blocks = w.reshape(n, k // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    raw = amax / 448.0
    scale = round_up_pow2_from_bits(raw)
    bits = _f32_to_i32(scale)
    exp = (bits >> 23) & 0xFF
    # Random weights are never zero blocks, but keep the scale in the normal
    # E8M0 range that model.py asserts on load.
    scale = torch.where((scale == 0.0) | (exp == 0) | (exp == 255), torch.ones_like(scale), scale)
    return scale.to(torch.float32)


def quantize_weight_mxfp8(weight: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """quantize_weight_to_mxfp8: BF16 weight + F32 block scale -> FP8 + FP32 dequant."""
    w = weight.to(torch.float32)
    assert scale.dtype == torch.float32 and scale.ndim == 2
    n, nblocks = scale.shape
    assert w.shape == (n, nblocks * 32), (w.shape, scale.shape)
    s = scale.unsqueeze(-1)
    wb = w.reshape(n, nblocks, 32)
    q = torch.clamp(wb / s, -448.0, 448.0).to(torch.float8_e4m3fn)
    dq = (q.to(torch.float32) * s).reshape(n, nblocks * 32)
    return q, dq


def mxfp4_encode(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """MXFP4 E2M1 encode matching mxfp4_utils._compute_quant_and_scale.

    ``x`` is BF16/float shape [..., K] with K divisible by 32.  Returns packed
    uint8 [..., K//2] (even element in the low nibble, odd in the high nibble)
    and E8M0 uint8 scales [..., K//32].
    """
    orig = x.shape
    assert orig[-1] % 32 == 0, orig
    xf = x.to(torch.float32)
    blocks = xf.reshape(*orig[:-1], orig[-1] // 32, 32)
    absmax = blocks.abs().amax(dim=-1)
    # Round-to-nearest block scale on the bits (OCP MX E2M1 has max 6 = 0.75*8).
    max_bits = _f32_to_i32(absmax).to(torch.int64)
    max_rounded = _i32_to_f32(((max_bits + 0x200000) & 0x7F800000).to(torch.int32))
    eps = torch.where(
        max_rounded == 0.0,
        torch.full_like(max_rounded, 2.0 ** -126),
        torch.zeros_like(max_rounded),
    )
    scale_unbiased = (torch.log2(max_rounded + eps).floor() - 2.0).clamp(-127.0, 127.0)
    dequant_scale = torch.exp2(scale_unbiased)
    scale_bits = _f32_to_i32(dequant_scale)
    scale_u8 = ((scale_bits.to(torch.int64) >> 23) & 0xFF).to(torch.uint8)
    quant_scale = torch.where(
        dequant_scale == 0.0, torch.zeros_like(dequant_scale), 1.0 / dequant_scale
    )
    qt = blocks * quant_scale.unsqueeze(-1)

    bits = _f32_to_i32(qt).to(torch.int64) & 0xFFFFFFFF
    signs = (bits >> 31) & 1
    exponents = (bits >> 23) & 0xFF
    mantissas = bits & 0x7FFFFF
    adjusted = 127 - (exponents + 1)
    adj_clamped = adjusted.clamp(min=0, max=63)
    folded = 0x400000 | (mantissas >> 1)
    denormal = folded >> adj_clamped
    shifted_back = torch.where(
        adj_clamped <= 40, denormal << adj_clamped, torch.zeros_like(denormal)
    )
    denormal = denormal | (shifted_back != folded).to(torch.int64)
    mant = torch.where(exponents < 127, denormal, mantissas)
    exp2 = torch.clamp(exponents, min=126) - 126
    rounding_bias = ((mant >> 22) & 1) + 0x1FFFFF
    rounded_mantissa = (mant + rounding_bias) >> 22
    e2m1_tmp = torch.minimum((exp2 << 1) + rounded_mantissa, torch.tensor(7, dtype=torch.int64))
    e2m1 = ((signs << 3) | e2m1_tmp).to(torch.uint8)
    pairs = e2m1.reshape(*orig[:-1], orig[-1] // 2, 2)
    packed = (pairs[..., 0] | (pairs[..., 1] << 4)).to(torch.uint8)
    return packed, scale_u8


def mxfp4_decode(packed: torch.Tensor, scales: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize packed MXFP4 (even element low nibble, mxfp4_utils.py:260,264,398)."""
    raw = packed.to(torch.uint8)
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32)
    lo = (raw & 0x0F).to(torch.int64)
    hi = ((raw >> 4) & 0x0F).to(torch.int64)
    codes = torch.stack((lo, hi), dim=-1).reshape(*raw.shape[:-1], raw.shape[-1] * 2)
    vals = lut[codes]
    s = torch.exp2(scales.to(torch.float32) - 127.0)
    vals = (vals.reshape(*vals.shape[:-1], vals.shape[-1] // 32, 32) * s.unsqueeze(-1)).reshape(vals.shape)
    return vals.to(out_dtype)


# ---------------------------------------------------------------------------
# Fixed tiny config / checkpoint builder
# ---------------------------------------------------------------------------

def tiny_geometry() -> dict[str, int]:
    return {
        "hidden_size": HIDDEN_SIZE,
        "vocab_size": VOCAB_SIZE,
        "dense_inter": DENSE_INTER,
        "expert_inter": EXPERT_INTER,
        "expert_latent": EXPERT_LATENT,
        "num_experts": MOE_EXPERTS,
        "topk": MOE_TOPK,
        "num_blocks": len(build_tiny_blocks()),
        "gdp_q_dim": NUM_GDP_HEADS * GDP_QK_DIM,
        "gdp_k_dim": NUM_GDP_HEADS * GDP_UPDATES * GDP_QK_DIM,
        "gdp_v_dim": NUM_GDP_HEADS * GDP_UPDATES * GDP_V_DIM,
        "gdp_conv_dim": NUM_GDP_HEADS * GDP_QK_DIM
        + NUM_GDP_HEADS * GDP_UPDATES * GDP_QK_DIM
        + NUM_GDP_HEADS * GDP_UPDATES * GDP_V_DIM,
        "gdp_gate_dim": GDP_GATE_DIM,
        "sparse_q_dim": NUM_SPARSE_HEADS * SPARSE_HEAD_DIM,
        "sparse_kv_dim": NUM_KV_HEADS * SPARSE_HEAD_DIM,
    }


def build_tiny_params() -> dict[str, Any]:
    """params.json with the published key set and tiny values."""
    sharing = ",".join(
        "full" if ch == "*" else "off" for ch in TINY_PATTERN
    )
    return {
        "dim": HIDDEN_SIZE,
        "n_layers": len(TINY_PATTERN),
        "head_dim": SPARSE_HEAD_DIM,
        "hidden_dim": DENSE_INTER,
        "n_heads": NUM_SPARSE_HEADS,
        "n_kv_heads": NUM_KV_HEADS,
        "rope_theta": 10000.0,
        "norm_eps": NORM_EPS,
        "vocab_size": VOCAB_SIZE,
        "tied_embeddings": False,
        "max_position_embeddings": 1048576,
        "ragged_attention": None,
        "nope": "nope",
        "softmax_tanh_gating": None,
        "llama_4_scaling": None,
        "q_lora_rank": None,
        "qk_rope_head_dim": None,
        "qk_nope_head_dim": None,
        "kv_lora_rank": None,
        "v_head_dim": None,
        "ssmax_scaling": False,
        "lerope": False,
        "dsa": {
            "topk": INDEX_TOPK,
            "n_heads": INDEXER_HEADS,
            "head_dim": INDEXER_DIM,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": INDEXER_NORM_EPS,
            "sharing": sharing,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "yarn": None,
        "kv_sharing": None,
        "moe": {
            "expert_parallel": 1,
            "expert_model_parallel": 1,
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": MOE_EXPERTS,
            "num_experts_per_tok": MOE_TOPK,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": ROUTED_SCALE,
            "expert_hidden_dim": EXPERT_INTER,
            "num_shared_experts": NUM_SHARED_EXPERTS,
            "expert_latent_dim": EXPERT_LATENT,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
        },
        "vision_encoder": {
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "mm_projector_id": "patch_merge",
            "spatial_merge_size": 2,
            "hidden_size": 128,
            "num_channels": 3,
            "image_size": 28,
            "max_image_size": 28,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": True,
            "adapter_bias": False,
            "projector_gelu_tanh_approximate": True,
        },
        "mtp": {
            "n_layers": 1,
            "depth": MTP_DEPTH,
            "ragged_attention": None,
            "target_activation_layers": "-1",
            "norm_strategy": "megatron",
            "dspark": None,
            "is_moe": True,
            "nope": "nope",
            "shortcut_moe": True,
            "dsa": {
                "topk": INDEX_TOPK,
                "n_heads": INDEXER_HEADS,
                "head_dim": INDEXER_DIM,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": INDEXER_NORM_EPS,
                "sharing": None,
                "fp8_indexer": True,
                "fp8_kv_cache": False,
            },
        },
        "hybrid_layer_pattern": TINY_PATTERN,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": CLAMP_SCALE,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": NUM_GDP_HEADS,
            "n_v_heads": NUM_GDP_HEADS,
            "qk_head_dim": GDP_QK_DIM,
            "v_head_dim": GDP_V_DIM,
            "conv_kernel_size": GDP_CONV_K,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": GDP_UPDATES,
        },
        "residual": {
            "residual_discount": None,
            "wide_residual": {
                "num_residuals": NUM_STREAMS,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": MAX_FORGET},
            },
        },
        "quantization": {
            "qscheme_act": "BLOCK",
            "qformat_weight": "fp8_e4m3",
            "qdynamic_act": True,
            "qscheme_weight": "BLOCK",
            "use_ue8m0_for_qscales": True,
            "block_size_out": 1,
            "block_size_in": 32,
            "quantize_kv_a": False,
            "qformat_act": "fp8_e4m3",
            "quantize_attn_projections": True,
            "quantize_indexer_q_projection": True,
        },
        "converted": {"PackMxfp4RoutedExperts": True},
    }


def build_checkpoint_tensors(seed: int = TINY_SEED) -> dict[str, torch.Tensor]:
    """Generate every text/MTP tensor in the published consolidated naming."""
    g = torch.Generator().manual_seed(seed)
    sd: dict[str, torch.Tensor] = {}
    h = HIDDEN_SIZE
    q_dim = NUM_GDP_HEADS * GDP_QK_DIM
    k_dim = NUM_GDP_HEADS * GDP_UPDATES * GDP_QK_DIM
    v_dim = NUM_GDP_HEADS * GDP_UPDATES * GDP_V_DIM
    gate_dim = GDP_GATE_DIM
    sq_dim = NUM_SPARSE_HEADS * SPARSE_HEAD_DIM
    skv_dim = NUM_KV_HEADS * SPARSE_HEAD_DIM

    def r_bf16(shape: tuple[int, ...], std: float = 0.05) -> torch.Tensor:
        return (torch.randn(*shape, generator=g) * std).to(torch.bfloat16)

    def norm_bf16(n: int, mean: float = 1.0, std: float = 0.05) -> torch.Tensor:
        return (mean + torch.randn(n, generator=g) * std).to(torch.bfloat16)

    def rand_u(size: int) -> torch.Tensor:
        return torch.randn(size, generator=g).to(torch.bfloat16)

    def conn_logits() -> torch.Tensor:
        return (torch.randn(NUM_STREAMS, generator=g) * 0.5).to(torch.bfloat16)

    def add_fp8(prefix: str, out_dim: int, in_dim: int, std: float = 0.05) -> None:
        w = r_bf16((out_dim, in_dim), std)
        sd[f"{prefix}.weight"] = w
        sd[f"{prefix}.qscale_weight"] = make_weight_qscale(w)

    def add_norm(name: str, n: int, mean: float = 1.0, std: float = 0.05) -> None:
        sd[name] = norm_bf16(n, mean, std)

    def add_connection(prefix: str) -> None:
        # prefix ends with a dot, e.g. "layers.0.attention_connection."
        sd[f"{prefix}reader.read_logit"] = conn_logits()
        sd[f"{prefix}writer.write_logit"] = conn_logits()
        sd[f"{prefix}writer.discount.retention_logit"] = conn_logits()

    def add_indexer(prefix: str) -> None:
        p = prefix + "attention.indexer."
        add_norm(p + "q_input_norm.weight", h, 1.0, 0.04)
        sd[p + "q_input_norm.bias"] = r_bf16((h,), 0.02)
        add_norm(p + "k_norm.weight", INDEXER_DIM, 1.0, 0.04)
        sd[p + "k_norm.bias"] = r_bf16((INDEXER_DIM,), 0.02)
        sd[p + "wk.weight"] = r_bf16((INDEXER_DIM, h), 0.06)
        sd[p + "weights_proj.weight"] = r_bf16((INDEXER_HEADS, h), 0.08)
        add_fp8(p + "wq_b", INDEXER_HEADS * INDEXER_DIM, h, 0.06)

    def add_mixer(prefix: str, kind: str, wide_connections: bool) -> None:
        if wide_connections:
            add_connection(prefix + "attention_connection.")
        add_norm(prefix + "attention_norm.weight", h)
        p = prefix + "attention."
        if kind == "M":
            sd[p + "wq.weight"] = r_bf16((q_dim, h))
            sd[p + "wk.weight"] = r_bf16((k_dim, h))
            sd[p + "wv.weight"] = r_bf16((v_dim, h))
            sd[p + "wo_gate.weight"] = r_bf16((gate_dim, h))
            sd[p + "wo.weight"] = r_bf16((h, gate_dim))
            sd[p + "w_decay.weight"] = r_bf16((NUM_GDP_HEADS, h))
            sd[p + "w_beta.weight"] = r_bf16((NUM_GDP_HEADS * GDP_UPDATES, h))
            sd[p + "q_conv1d.weight"] = r_bf16((q_dim, GDP_CONV_K), 0.25)
            sd[p + "k_conv1d.weight"] = r_bf16((k_dim, GDP_CONV_K), 0.25)
            sd[p + "v_conv1d.weight"] = r_bf16((v_dim, GDP_CONV_K), 0.25)
            add_norm(p + "o_norm.weight", gate_dim)
            sd[p + "decay.A_log"] = (-2.0 + torch.randn(NUM_GDP_HEADS, generator=g) * 0.2).to(torch.bfloat16)
            sd[p + "decay.dt_bias"] = (0.5 + torch.randn(NUM_GDP_HEADS, generator=g) * 0.2).to(torch.bfloat16)
        else:
            add_fp8(p + "wq", sq_dim, h, 0.06)
            add_fp8(p + "wk", skv_dim, h, 0.06)
            add_fp8(p + "wv", skv_dim, h, 0.06)
            add_fp8(p + "wo", h, sq_dim, 0.06)
            add_indexer(prefix)

    def add_ffn(prefix: str, ffn_layer_prefix: str, ffn_type: str,
                wide_connections: bool, shortcut_wide: bool) -> None:
        # ffn_norm / connection live at the checkpoint FFN layer prefix.
        add_norm(ffn_layer_prefix + "ffn_norm.weight", h)
        if wide_connections:
            add_connection(ffn_layer_prefix + "ffn_connection.")
        if ffn_type == "dense":
            add_fp8(ffn_layer_prefix + "ffn.ffn.w1", DENSE_INTER, h, 0.05)
            add_fp8(ffn_layer_prefix + "ffn.ffn.w2", h, DENSE_INTER, 0.05)
            return
        # MoE weights live at ffn_layer_prefix (checkpoint convention).
        p = ffn_layer_prefix
        if shortcut_wide:
            sd[p + "shortcut_moe_reader.read_logit"] = conn_logits()
        add_norm(p + "shortcut_moe_pre_norm.weight", h)
        sd[p + "gate.weight"] = r_bf16((MOE_EXPERTS, h), 0.10)
        sd[p + "router_biases"] = (torch.randn(MOE_EXPERTS, generator=g) * 0.10).to(torch.float32)
        sd[p + "routed_expert_down_proj.weight"] = r_bf16((EXPERT_LATENT, h), 0.06)
        add_norm(p + "routed_expert_norm.weight", EXPERT_LATENT)
        sd[p + "routed_expert_up_proj.weight"] = r_bf16((h, EXPERT_LATENT), 0.06)
        add_fp8(p + "shared_experts.w1", EXPERT_INTER, h, 0.05)
        add_fp8(p + "shared_experts.w2", h, EXPERT_INTER, 0.05)
        for e in range(MOE_EXPERTS):
            w1 = r_bf16((EXPERT_INTER, EXPERT_LATENT), 0.05)
            w2 = r_bf16((EXPERT_LATENT, EXPERT_INTER), 0.05)
            w1q, w1s = mxfp4_encode(w1)
            w2q, w2s = mxfp4_encode(w2)
            ep = p + f"experts.{e}."
            sd[ep + "w1.weight"] = w1q
            sd[ep + "w1.weight_scale"] = w1s
            sd[ep + "w2.weight"] = w2q
            sd[ep + "w2.weight_scale"] = w2s

    # Global tensors.
    sd["tok_embeddings.weight"] = r_bf16((VOCAB_SIZE, HIDDEN_SIZE), 0.05)
    sd["output.weight"] = r_bf16((VOCAB_SIZE, HIDDEN_SIZE), 0.05)
    add_norm("norm.weight", h)
    sd["wide_residual_readout.read_logit"] = conn_logits()

    # Trunk blocks in sublayer/header naming.
    for spec in build_tiny_blocks():
        # Mixer weights live at layers.<mixer_sublayer>.
        add_mixer(f"layers.{spec.mixer_sublayer}.", spec.mixer_char, True)
        if spec.ffn_char is not None:
            if spec.ffn_char == "-":
                ffn_pref = f"layers.{spec.ffn_sublayer}."
                add_ffn(
                    f"layers.{spec.mixer_sublayer}.",
                    ffn_pref,
                    "dense",
                    True,
                    False,
                )
            else:
                # MoE shares the mixer's checkpoint layer index in headers.json.
                ffn_pref = f"layers.{spec.mixer_sublayer}."
                add_ffn(
                    f"layers.{spec.mixer_sublayer}.",
                    ffn_pref,
                    "moe",
                    True,
                    True,
                )

    # MTP layer.
    sd["mtp_linear.weight"] = r_bf16((HIDDEN_SIZE, 2 * HIDDEN_SIZE), 0.06)
    sd["mtp_linear.qscale_weight"] = make_weight_qscale(sd["mtp_linear.weight"])
    add_norm("mtp_norm.weight", h)
    add_norm("mtp_norm_e.weight", h)
    add_norm("mtp_norm_h.weight", h)
    mtp_prefix = "mtp_layers.0."
    add_mixer(mtp_prefix, "*", False)
    add_ffn(mtp_prefix, mtp_prefix, "moe", False, False)

    return sd


def save_checkpoint(out_dir: str, tensors: dict[str, torch.Tensor], params: dict[str, Any]) -> dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    shard = "consolidated-00001-of-00001.safetensors"
    ordered = {k: tensors[k].contiguous() for k in sorted(tensors)}
    save_file(ordered, os.path.join(out_dir, shard))
    total_size = sum(int(t.numel() * t.element_size()) for t in ordered.values())
    index = {
        "metadata": {"total_size": total_size},
        "weight_map": {k: shard for k in ordered},
    }
    with open(os.path.join(out_dir, "consolidated.safetensors.index.json"), "w") as fh:
        json.dump(index, fh, indent=2)
    with open(os.path.join(out_dir, "params.json"), "w") as fh:
        json.dump(params, fh, indent=2)
    return {"shard": shard, "num_tensors": len(ordered), "total_size": total_size}


def load_checkpoint(out_dir: str) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    with open(os.path.join(out_dir, "params.json")) as fh:
        params = json.load(fh)
    tensors = load_file(os.path.join(out_dir, "consolidated-00001-of-00001.safetensors"))
    return tensors, params


# ---------------------------------------------------------------------------
# Oracle model
# ---------------------------------------------------------------------------

def _clamped_relu2_f32(x: torch.Tensor) -> torch.Tensor:
    """relu(CLAMP_SCALE * tanh(x / CLAMP_SCALE))^2 in float32."""
    x = x.to(torch.float32)
    c = CLAMP_SCALE * torch.tanh(x / CLAMP_SCALE)
    r = torch.relu(c)
    return r * r


def _l2_normalize_rows(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.to(torch.float32)
    return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps)


class TinyOracleModel:
    """Reference forward for the tiny NemoChonk checkpoint in one mode."""

    def __init__(self, tensors: dict[str, torch.Tensor], params: dict[str, Any], mode: str):
        assert mode in ("fp32", "served"), mode
        self.t = {k: v for k, v in tensors.items()}
        self.params = params
        self.mode = mode
        self.served = mode == "served"
        self.act_dtype = torch.bfloat16 if self.served else torch.float32
        self.blocks = build_tiny_blocks()
        self.h = HIDDEN_SIZE
        self.vocab = VOCAB_SIZE
        self.q_dim = NUM_GDP_HEADS * GDP_QK_DIM
        self.k_dim = NUM_GDP_HEADS * GDP_UPDATES * GDP_QK_DIM
        self.v_dim = NUM_GDP_HEADS * GDP_UPDATES * GDP_V_DIM
        self.qkv_dim = self.q_dim + self.k_dim + self.v_dim
        self.sparse_q_dim = NUM_SPARSE_HEADS * SPARSE_HEAD_DIM
        self.sparse_kv_dim = NUM_KV_HEADS * SPARSE_HEAD_DIM

        # FP8 weights dequantized after the checkpoint's MXFP8 rounding.
        self.fp8_dq: dict[str, torch.Tensor] = {}
        for name in sorted(self.t):
            if name.endswith(".weight"):
                scale_name = name[: -len(".weight")] + ".qscale_weight"
                if scale_name in self.t:
                    _, dq = quantize_weight_mxfp8(self.t[name], self.t[scale_name])
                    self.fp8_dq[name] = dq

        # MXFP4 routed experts dequantized once per MoE layer.
        self.experts_dq: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for prefix in sorted({self._moe_prefix(spec) for spec in self.blocks if spec.ffn_type == "moe"} | {"mtp_layers.0."}):
            w1s, w2s = [], []
            for e in range(MOE_EXPERTS):
                ep = prefix + f"experts.{e}."
                w1s.append(mxfp4_decode(self.t[ep + "w1.weight"], self.t[ep + "w1.weight_scale"]))
                w2s.append(mxfp4_decode(self.t[ep + "w2.weight"], self.t[ep + "w2.weight_scale"]))
            self.experts_dq[prefix] = (torch.stack(w1s, 0), torch.stack(w2s, 0))

        # Stacked weights for merged checkpoint projections.
        self._stack_cache: dict[str, torch.Tensor] = {}

    def _moe_prefix(self, spec: BlockSpec) -> str:
        assert spec.ffn_type == "moe"
        return f"layers.{spec.ffn_layer}."

    def _stacked_bf16(self, key: str, names: list[str]) -> torch.Tensor:
        if key not in self._stack_cache:
            self._stack_cache[key] = torch.cat([self.t[n].to(torch.float32) for n in names], dim=0)
        return self._stack_cache[key]

    # ---- basic ops in the two modes -------------------------------------

    def _act_from_f32(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(self.act_dtype) if self.served else x.to(torch.float32)

    def _act_f32(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(torch.float32)

    def _linear_bf16(self, x_act: torch.Tensor, weight_name: str, out_f32: bool = False) -> torch.Tensor:
        x = x_act.to(torch.float32)
        w = self.t[weight_name].to(torch.float32)
        y = x @ w.T
        if out_f32 or not self.served:
            return y
        return y.to(torch.bfloat16)

    def _linear_bf16_weight(self, x_act: torch.Tensor, w_f32: torch.Tensor, out_f32: bool = False) -> torch.Tensor:
        x = x_act.to(torch.float32)
        y = x @ w_f32.T
        if out_f32 or not self.served:
            return y
        return y.to(torch.bfloat16)

    def _linear_fp8(self, x_act: torch.Tensor, weight_name: str) -> torch.Tensor:
        w = self.fp8_dq[weight_name]
        if self.served:
            x_dq = mxfp8_round_activation(x_act.to(torch.float32))
            y = x_dq @ w.T
            return y.to(torch.bfloat16)
        y = x_act.to(torch.float32) @ w.T
        return y

    def _head_logits(self, hidden_act: torch.Tensor) -> torch.Tensor:
        # unemb_logits_in_fp32: head_dtype=float32 -> BF16xBF16->FP32 GEMM.
        x = hidden_act.to(torch.float32)
        return x @ self.t["output.weight"].to(torch.float32).T

    def _rms_norm_ir(self, x_act: torch.Tensor, weight_name: str, eps: float = NORM_EPS) -> torch.Tensor:
        """RMSNorm module / ir.ops.rms_norm semantics."""
        w = self.t[weight_name]
        if self.served:
            x = x_act.to(torch.float32)
            variance = x.pow(2).mean(dim=-1, keepdim=True)
            xn = x * torch.rsqrt(variance + eps)
            # ir.ops.rms_norm: x.to(weight.dtype) * weight, then to x dtype.
            return (xn.to(torch.bfloat16) * w.to(torch.bfloat16)).to(torch.bfloat16)
        x = x_act.to(torch.float32)
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(variance + eps) * w.to(torch.float32)

    def _rms_norm_from_f32(self, x: torch.Tensor, weight_name: str, eps: float = NORM_EPS) -> torch.Tensor:
        """Normalize an already-summed float32 residual (fused_add_rms_norm)."""
        w = self.t[weight_name]
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        xn = x * torch.rsqrt(variance + eps)
        if self.served:
            return (xn.to(torch.bfloat16) * w.to(torch.bfloat16)).to(torch.bfloat16)
        return xn * w.to(torch.float32)

    def _layer_norm(self, x: torch.Tensor, weight_name: str, bias_name: str, eps: float = INDEXER_NORM_EPS) -> torch.Tensor:
        """F.layer_norm on BF16/FP32 (float32 reductions, cast to input dtype)."""
        x = x.to(torch.float32)
        mean = x.mean(dim=-1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=-1, keepdim=True)
        y = (x - mean) * torch.rsqrt(var + eps)
        y = y * self.t[weight_name].to(torch.float32) + self.t[bias_name].to(torch.float32)
        if self.served:
            return y.to(torch.bfloat16)
        return y

    # ---- wide residual ---------------------------------------------------

    def _read_factors(self, read_logit_bf16: torch.Tensor) -> torch.Tensor:
        logit = read_logit_bf16.to(torch.float32)
        factor = 1.0 / (1.0 + torch.exp(-logit))
        if self.served:
            # fused kernel: factor.to(x.dtype).to(float32)
            factor = factor.to(torch.bfloat16).to(torch.float32)
        return factor

    def _wide_read(
        self,
        streams: torch.Tensor,
        read_logit_name: str,
        norm_weight_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (mix float32 accumulation, normed activation [T,H])."""
        factors = self._read_factors(self.t[read_logit_name])
        mix = torch.zeros(streams.shape[0], self.h, dtype=torch.float32)
        for s in range(NUM_STREAMS):
            mix = mix + factors[s] * streams[:, s, :].to(torch.float32)
        # _rms_norm_store: x = mix.to(w.dtype).to(float32); variance; out rounded once.
        x = mix.to(torch.bfloat16).to(torch.float32) if self.served else mix
        variance = (x * x).mean(dim=-1, keepdim=True)
        w = self.t[norm_weight_name].to(torch.float32)
        out = (x * torch.rsqrt(variance + NORM_EPS) * w)
        if self.served:
            out = out.to(torch.bfloat16)
        return mix, out

    def _wide_write(
        self,
        streams: torch.Tensor,
        update: torch.Tensor,
        extra_update: torch.Tensor | None,
        write_logit_name: str,
        retention_logit_name: str,
    ) -> torch.Tensor:
        write_logit = self.t[write_logit_name].to(torch.float32)
        retention_logit = self.t[retention_logit_name].to(torch.float32)
        u = update.to(torch.float32)
        if extra_update is not None:
            u = u + extra_update.to(torch.float32)
        new_streams = []
        for s in range(NUM_STREAMS):
            write = 2.0 * torch.sigmoid(write_logit[s])
            retention = 1.0 - MAX_FORGET * torch.sigmoid(-retention_logit[s])
            x = streams[:, s, :].to(torch.float32)
            y = x * retention + u * write
            if self.served:
                y = y.to(torch.bfloat16)
            new_streams.append(y)
        return torch.stack(new_streams, dim=1)

    # ---- router ----------------------------------------------------------

    def _route(self, logits: torch.Tensor, prefix: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bias = self.t[prefix + "router_biases"].to(torch.float32)
        scores = torch.sigmoid(logits)
        keys = scores + bias
        # Deterministic tie break: lowest expert id wins.
        ids = torch.argsort(-keys, dim=-1, stable=True)[:, :MOE_TOPK].to(torch.int32)
        weights = torch.gather(scores, 1, ids.long())
        weights = weights / weights.sum(dim=-1, keepdim=True) * ROUTED_SCALE
        return keys, ids, weights.to(torch.float32)

    # ---- expert path -----------------------------------------------------

    def _experts_forward(
        self,
        prefix: str,
        routed_input_act: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w1_all, w2_all = self.experts_dq[prefix]
        x_act = routed_input_act
        if self.served:
            x_dq = mxfp8_round_activation(x_act.to(torch.float32))
        else:
            x_dq = x_act.to(torch.float32)
        t_count = x_dq.shape[0]
        contributions = torch.zeros(
            t_count, MOE_TOPK, EXPERT_LATENT, dtype=torch.float32
        )
        flat_ids = topk_ids.to(torch.int64)
        for e in torch.unique(flat_ids).tolist():
            rows, slots = torch.where(flat_ids == e)
            x_e = x_dq[rows]
            y1 = x_e @ w1_all[e].T  # float32 FC1 accumulator
            # FlashInfer CuTe-DSL ClampedRelu2 epilogue: float32 activation.
            a = _clamped_relu2_f32(y1)
            if self.served:
                a_dq = mxfp8_round_activation(a)
            else:
                a_dq = a
            y2 = a_dq @ w2_all[e].T
            contributions[rows, slots, :] = y2 * topk_weights[rows, slots].to(torch.float32).unsqueeze(-1)
        latent_sum = contributions.sum(dim=1)
        if self.served:
            latent_act = latent_sum.to(torch.bfloat16)
        else:
            latent_act = latent_sum
        routed_normed = self._rms_norm_ir(latent_act, prefix + "routed_expert_norm.weight")
        routed_out = self._linear_bf16(routed_normed, prefix + "routed_expert_up_proj.weight")
        return latent_sum, routed_out

    # ---- dense / shared FFN ---------------------------------------------

    def _clamped_ffn(self, ffn_input_act: torch.Tensor, prefix: str, inter: int) -> torch.Tensor:
        h1 = self._linear_fp8(ffn_input_act, prefix + "w1.weight")
        if self.served:
            act = _clamped_relu2_f32(h1.to(torch.float32)).to(torch.bfloat16)
        else:
            act = _clamped_relu2_f32(h1)
        return self._linear_fp8(act, prefix + "w2.weight")

    # ---- GDP mixer -------------------------------------------------------

    def _gdp_forward(
        self,
        spec: BlockSpec,
        normed_act: torch.Tensor,
        state: dict[str, Any],
        dump: dict[str, torch.Tensor] | None,
        prefix: str,
    ) -> torch.Tensor:
        ms = spec.mixer_layer
        p = f"layers.{ms}.attention."
        t_count = normed_act.shape[0]
        wqkv = self._stacked_bf16(
            f"gdp_wqkv_{ms}",
            [p + "wq.weight", p + "wk.weight", p + "wv.weight", p + "wo_gate.weight"],
        )
        qkv_gate = self._linear_bf16_weight(normed_act, wqkv)  # BF16 served / F32 fp32
        mixed_raw = qkv_gate[:, : self.qkv_dim].to(self.act_dtype)
        gate_act = qkv_gate[:, self.qkv_dim :].to(self.act_dtype)

        wdec = self._stacked_bf16(
            f"gdp_wdec_{ms}", [p + "w_decay.weight", p + "w_beta.weight"]
        )
        decay_beta = self._linear_bf16_weight(normed_act, wdec)
        decay = decay_beta[:, :NUM_GDP_HEADS].to(torch.float32)
        beta_logits = decay_beta[:, NUM_GDP_HEADS:].to(torch.float32).reshape(
            t_count, NUM_GDP_HEADS, GDP_UPDATES
        )
        a_log = self.t[p + "decay.A_log"].to(torch.float32)
        dt_bias = self.t[p + "decay.dt_bias"].to(torch.float32)
        g = -torch.exp(a_log) * F.softplus(decay + dt_bias)  # [T,24] f32
        beta = torch.sigmoid(beta_logits)  # [T,24,3] f32

        # Causal depthwise conv (kernel 4) + SiLU.
        conv_state = state["conv"]  # [3, conv_dim] in act dtype
        wconv = self._stacked_bf16(
            f"gdp_conv_{ms}",
            [p + "q_conv1d.weight", p + "k_conv1d.weight", p + "v_conv1d.weight"],
        )  # [conv_dim, 4] float32 of BF16 weights
        seq_ext = torch.cat([conv_state.to(torch.float32), mixed_raw.to(torch.float32)], dim=0)
        acc = torch.zeros(t_count, self.qkv_dim, dtype=torch.float32)
        for k in range(GDP_CONV_K):
            acc = acc + seq_ext[k : k + t_count, :] * wconv[:, k].unsqueeze(0)
        conv_f32 = acc / (1.0 + torch.exp(-acc))
        conv_act = conv_f32.to(self.act_dtype) if self.served else conv_f32
        if t_count >= GDP_CONV_K - 1:
            new_conv = mixed_raw[-3:, :]
        else:
            new_conv = torch.cat([conv_state, mixed_raw], dim=0)[-3:, :]
        state["conv"] = new_conv.to(self.act_dtype)

        q = conv_act[:, : self.q_dim].reshape(t_count, NUM_GDP_HEADS, GDP_QK_DIM)
        k = conv_act[:, self.q_dim : self.q_dim + self.k_dim].reshape(
            t_count, NUM_GDP_HEADS, GDP_UPDATES, GDP_QK_DIM
        )
        v = conv_act[:, self.q_dim + self.k_dim :].reshape(
            t_count, NUM_GDP_HEADS, GDP_UPDATES, GDP_V_DIM
        )

        hstate = state["state"]  # [24,64,128] f32
        scale = GDP_QK_DIM ** -0.5
        outputs = []
        for t in range(t_count):
            qt = q[t].to(torch.float32)
            qn = _l2_normalize_rows(qt, 1e-6) * scale  # [24,128]
            kt = k[t].to(torch.float32)
            kn = _l2_normalize_rows(kt, 1e-6)  # [24,3,128]
            vt = v[t].to(torch.float32)
            hstate = hstate * torch.exp(g[t]).unsqueeze(-1).unsqueeze(-1)
            for u in range(GDP_UPDATES):
                ku = kn[:, u, :]
                vu = vt[:, u, :]
                bu = beta[t, :, u]
                pred = torch.einsum("hdk,hk->hd", hstate, ku)
                vnew = (vu - pred) * bu.unsqueeze(-1)
                hstate = hstate + vnew.unsqueeze(-1) * ku.unsqueeze(1)
            o = torch.einsum("hdk,hk->hd", hstate, qn)
            if self.served:
                o = o.to(torch.bfloat16)
            outputs.append(o)
        state["state"] = hstate
        rec_out_act = torch.stack(outputs, dim=0).reshape(t_count, GDP_GATE_DIM)

        # RMSNormGated: y = x * silu(gate), per-head RMS norm, weight, no gate after.
        onorm_w = self.t[p + "o_norm.weight"].to(torch.float32)
        if self.served:
            x = rec_out_act.to(torch.float32)
            z = gate_act.to(torch.float32)
            x = x * (z * torch.sigmoid(z))
        else:
            x = rec_out_act.to(torch.float32)
            z = gate_act.to(torch.float32)
            x = x * F.silu(z)
        xg = x.reshape(t_count, NUM_GDP_HEADS, GDP_V_DIM)
        variance = xg.pow(2).mean(dim=-1, keepdim=True)
        xn = xg * torch.rsqrt(variance + NORM_EPS)
        y = (xn.reshape(t_count, GDP_GATE_DIM) * onorm_w)
        if self.served:
            y = y.to(torch.bfloat16)
        out = self._linear_bf16(y, p + "wo.weight")

        if dump is not None:
            dump[f"{prefix}block.{spec.index}.gdp_g"] = g
            dump[f"{prefix}block.{spec.index}.gdp_beta"] = beta
            dump[f"{prefix}block.{spec.index}.gdp_state"] = hstate
            dump[f"{prefix}block.{spec.index}.gdp_conv_state"] = state["conv"].to(torch.float32)
        return out

    # ---- sparse attention + indexer -------------------------------------

    def _indexer_forward_and_cache(
        self,
        attn_prefix: str,
        dump_base: str,
        normed_act: torch.Tensor,
        state: dict[str, Any],
        dump: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the indexer cache for new tokens and return causal scores."""
        ip = attn_prefix + "indexer."
        t_new = normed_act.shape[0]
        q_in = self._layer_norm(
            normed_act, ip + "q_input_norm.weight", ip + "q_input_norm.bias"
        )
        q_lin = self._linear_fp8(q_in, ip + "wq_b.weight")  # act [T,512]
        q_heads = q_lin.to(torch.float32).reshape(t_new, INDEXER_HEADS, INDEXER_DIM)
        # Merged wk_weights_proj BF16 linear: [wk (128) | weights_proj (4)].
        w_kw = self._stacked_bf16(
            f"idx_kw_{attn_prefix}",
            [ip + "wk.weight", ip + "weights_proj.weight"],
        )
        kw = self._linear_bf16_weight(normed_act, w_kw)  # act [T,132]
        k_raw = kw[:, :INDEXER_DIM]
        w_raw = kw[:, INDEXER_DIM:].to(torch.float32)
        weights_scale = (INDEXER_DIM ** -0.5) * (INDEXER_HEADS ** -0.5)

        # k = LayerNorm(wk(x)), rounded to bf16, then FP8 per token.
        k_norm_w = self.t[ip + "k_norm.weight"].to(torch.float32)
        k_norm_b = self.t[ip + "k_norm.bias"].to(torch.float32)
        kf = k_raw.to(torch.float32)
        mean = kf.mean(dim=-1, keepdim=True)
        var = (kf - mean).pow(2).mean(dim=-1, keepdim=True)
        kn = (kf - mean) * torch.rsqrt(var + INDEXER_NORM_EPS)
        kn = kn * k_norm_w + k_norm_b
        if self.served:
            kn = kn.to(torch.bfloat16).to(torch.float32)
            k_fp8, k_scale = indexer_quantize(kn)
            k_rows = self._pack_indexer_rows(k_fp8, k_scale)
            # q is FP8 per (token, head); its scale is folded into the weights.
            q_fp8, q_scale = indexer_quantize(q_heads)
            scaled_weights = w_raw * q_scale * weights_scale
            q_dq = mxfp8_dequant(q_fp8, q_scale)
            k_dq = mxfp8_dequant(k_fp8, k_scale)
        else:
            scaled_weights = w_raw * weights_scale
            q_dq = q_heads
            k_dq = kn
            k_rows = None

        if self.served:
            if "idx_rows" in state:
                state["idx_rows"] = torch.cat([state["idx_rows"], k_rows], dim=0)
            else:
                state["idx_rows"] = k_rows
            idx_rows_all = state["idx_rows"]
            n_all = idx_rows_all.shape[0]
            k_all_fp8 = idx_rows_all[:, :INDEXER_DIM].contiguous().view(torch.float8_e4m3fn)
            k_all_scale = (
                idx_rows_all[:, INDEXER_DIM : INDEXER_DIM + 4]
                .contiguous()
                .view(torch.float32)
                .reshape(n_all)
            )
            # Dequantized k rows (fp8 * per-token scale).
            k_all = k_all_fp8.to(torch.float32) * k_all_scale.unsqueeze(-1)
        else:
            if "idx_k" in state:
                state["idx_k"] = torch.cat([state["idx_k"], k_dq], dim=0)
            else:
                state["idx_k"] = k_dq
            k_all = state["idx_k"]

        offset = k_all.shape[0] - t_new
        cache_len = k_all.shape[0]
        scores = torch.full((t_new, cache_len), float("-inf"), dtype=torch.float32)
        if self.served:
            for i in range(t_new):
                p = offset + i
                vis = p + 1
                qh = q_fp8[i].to(torch.float32)  # raw fp8 values
                # k_all has the per-token k scale folded in (positive scale).
                dots = torch.relu(qh @ k_all[:vis].T)
                sc = (dots * scaled_weights[i].unsqueeze(-1)).sum(dim=0)
                scores[i, :vis] = sc
        else:
            for i in range(t_new):
                p = offset + i
                vis = p + 1
                qh = q_dq[i].to(torch.float32)
                dots = torch.relu(qh @ k_all[:vis].T)
                sc = (dots * scaled_weights[i].unsqueeze(-1)).sum(dim=0)
                scores[i, :vis] = sc

        if dump is not None:
            b = dump_base
            dump[f"{b}.indexer_scores"] = scores
            dump[f"{b}.indexer_weights"] = w_raw
            dump[f"{b}.indexer_q"] = q_dq
            dump[f"{b}.indexer_k"] = k_dq
            if self.served:
                dump[f"{b}.indexer_scaled_weights"] = scaled_weights
                dump[f"{b}.indexer_q_scales"] = q_scale
                dump[f"{b}.indexer_k_scales"] = k_scale
                dump[f"{b}.indexer_rows"] = k_rows
        return scores, k_all

    @staticmethod
    def _pack_indexer_rows(k_fp8: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        t = k_fp8.shape[0]
        qb = k_fp8.view(torch.uint8).contiguous()
        sb = scales.to(torch.float32).contiguous().view(torch.uint8).reshape(t, 4)
        return torch.cat([qb, sb], dim=1).to(torch.uint8)

    @staticmethod
    def _select_topk(scores: torch.Tensor, offset: int, k: int) -> torch.Tensor:
        """Return [T_new, k] int32: sorted ascending valid positions, -1 padded."""
        t_new = scores.shape[0]
        out = torch.full((t_new, k), -1, dtype=torch.int32)
        for i in range(t_new):
            p = offset + i
            vis = p + 1
            if vis <= k:
                out[i, :vis] = torch.arange(vis, dtype=torch.int32)
            else:
                s = scores[i, :vis]
                order = torch.argsort(-s, stable=True)[:k]
                out[i, :k] = torch.sort(order.to(torch.int32)).values
        return out

    def _sparse_forward(
        self,
        spec: BlockSpec | None,
        normed_act: torch.Tensor,
        state: dict[str, Any],
        dump: dict[str, torch.Tensor] | None,
        prefix: str,
        tag: str,
        use_fp8_kv: bool,
        is_prefill: bool,
    ) -> torch.Tensor:
        """Sparse MQA layer.  spec is None for the MTP layer."""
        if spec is None:
            mp = "mtp_layers.0."
            a_prefix = mp + "attention."
            layer_tag = "attention"
        else:
            mp = f"layers.{spec.mixer_layer}."
            a_prefix = mp + "attention."
            layer_tag = f"block.{spec.index}"
        t_new = normed_act.shape[0]
        # qkv_proj: merged FP8 linear [q|k|v] built from separate weights.
        # Activation is quantized once for the merged projection in the fork.
        qkv_w = torch.cat(
            [self.fp8_dq[a_prefix + "wq.weight"], self.fp8_dq[a_prefix + "wk.weight"], self.fp8_dq[a_prefix + "wv.weight"]],
            dim=0,
        )
        if self.served:
            x_dq = mxfp8_round_activation(normed_act.to(torch.float32))
            qkv = (x_dq @ qkv_w.T).to(torch.bfloat16)
        else:
            qkv = normed_act.to(torch.float32) @ qkv_w.T
        q, key, value = qkv.split(
            [self.sparse_q_dim, self.sparse_kv_dim, self.sparse_kv_dim], dim=-1
        )
        q = q.reshape(t_new, NUM_SPARSE_HEADS, SPARSE_HEAD_DIM)
        key = key.reshape(t_new, self.sparse_kv_dim)
        value = value.reshape(t_new, self.sparse_kv_dim)

        # Indexer (always FP8 cache in served, even for MTP whose KV is BF16).
        dump_base = f"{prefix}{layer_tag}"
        scores, _ = self._indexer_forward_and_cache(
            a_prefix, dump_base, normed_act, state, dump
        )
        # Append KV cache rows.
        if self.served and use_fp8_kv:
            new_rows = self._pack_kv_fp8_rows(key, value)
            if "kv_rows" in state:
                state["kv_rows"] = torch.cat([state["kv_rows"], new_rows], dim=0)
            else:
                state["kv_rows"] = new_rows
            rows = state["kv_rows"]
            cache_len = rows.shape[0]
            offset = cache_len - t_new
            # Save raw + dequantized new rows.
            k_dq, v_dq = self._decode_kv_rows_fp8(rows)
            new_k_dq = k_dq[-t_new:]
            new_v_dq = v_dq[-t_new:]
            if dump is not None:
                b = dump_base
                dump[f"{b}.kv_rows"] = new_rows
                dump[f"{b}.kv"] = torch.stack([new_k_dq, new_v_dq], dim=1)
            k_fp8_all, k_scales_all, v_fp8_all, v_scales_all = self._parse_kv_rows_fp8(rows)
        elif self.served:
            # MTP: BF16 KV cache (dsa_fp8_kv_cache false).
            new_kv = torch.stack([key.to(torch.bfloat16), value.to(torch.bfloat16)], dim=1)  # [T,2,256]
            if "kv_bf16" in state:
                state["kv_bf16"] = torch.cat([state["kv_bf16"], new_kv], dim=0)
            else:
                state["kv_bf16"] = new_kv
            rows = state["kv_bf16"]
            cache_len = rows.shape[0]
            offset = cache_len - t_new
            k_dq = rows[:, 0, :]
            v_dq = rows[:, 1, :]
            if dump is not None:
                b = dump_base
                dump[f"{b}.kv"] = new_kv.to(torch.float32)
        else:
            new_kv = torch.stack([key.to(torch.float32), value.to(torch.float32)], dim=1)
            if "kv_f32" in state:
                state["kv_f32"] = torch.cat([state["kv_f32"], new_kv], dim=0)
            else:
                state["kv_f32"] = new_kv
            rows = state["kv_f32"]
            cache_len = rows.shape[0]
            offset = cache_len - t_new
            k_dq = rows[:, 0, :]
            v_dq = rows[:, 1, :]
            if dump is not None:
                b = dump_base
                dump[f"{b}.kv"] = new_kv

        selected = self._select_topk(scores, offset, INDEX_TOPK)
        if dump is not None:
            dump[f"{dump_base}.selected_positions"] = selected
        # Attention per new token.
        attn_out = torch.zeros(t_new, NUM_SPARSE_HEADS, SPARSE_HEAD_DIM, dtype=torch.float32)
        sm_scale = SPARSE_HEAD_DIM ** -0.5
        log2e = math.log2(math.e)
        sm_scale_log2 = sm_scale * log2e
        for i in range(t_new):
            p = offset + i
            sel = selected[i]
            valid = sel[sel >= 0].to(torch.int64)
            q_i = q[i].to(torch.float32)
            if not self.served:
                k_sel = k_dq[valid]
                v_sel = v_dq[valid]
                logits = (q_i @ k_sel.T) * sm_scale
                probs = torch.softmax(logits, dim=-1)
                attn_out[i] = probs @ v_sel
            elif use_fp8_kv and not is_prefill:
                # decode FP8 Triton kernel: fp8 k/v cast bf16, scales applied
                # around dot / before p bf16 cast.
                k0 = k_fp8_all[valid, 0]
                k1 = k_fp8_all[valid, 1]
                v0 = v_fp8_all[valid, 0]
                v1 = v_fp8_all[valid, 1]
                sk0 = k_scales_all[valid, 0]
                sk1 = k_scales_all[valid, 1]
                sv0 = v_scales_all[valid, 0]
                sv1 = v_scales_all[valid, 1]
                for h in range(NUM_SPARSE_HEADS):
                    qh = q_i[h]
                    q0 = qh[:128]
                    q1 = qh[128:]
                    d0 = (q0.unsqueeze(0) @ k0.T).squeeze(0) * sk0
                    d1 = (q1.unsqueeze(0) @ k1.T).squeeze(0) * sk1
                    qk_log2 = (d0 + d1) * sm_scale_log2
                    m = qk_log2.max()
                    p_exp = torch.exp2(qk_log2 - m)
                    e_sum = p_exp.sum()
                    p0 = (p_exp * sv0).to(torch.bfloat16).to(torch.float32)
                    p1 = (p_exp * sv1).to(torch.bfloat16).to(torch.float32)
                    acc0 = p0 @ v0
                    acc1 = p1 @ v1
                    out_h = torch.cat([acc0, acc1]) / e_sum
                    attn_out[i, h] = out_h
                attn_out[i] = attn_out[i].to(torch.bfloat16).to(torch.float32)
            else:
                # BF16 kernel (prefill workspace dequant, or MTP BF16 cache).
                k_sel = k_dq[valid].to(torch.float32)
                v_sel = v_dq[valid].to(torch.float32)
                for h in range(NUM_SPARSE_HEADS):
                    qh = q_i[h]
                    qk_log2 = (qh.unsqueeze(0) @ k_sel.T).squeeze(0) * sm_scale_log2
                    m = qk_log2.max()
                    p_exp = torch.exp2(qk_log2 - m)
                    e_sum = p_exp.sum()
                    p_bf16 = p_exp.to(torch.bfloat16).to(torch.float32)
                    out_h = (p_bf16 @ v_sel) / e_sum
                    attn_out[i, h] = out_h
                attn_out[i] = attn_out[i].to(torch.bfloat16).to(torch.float32)
        if self.served:
            attn_act = attn_out.reshape(t_new, self.sparse_q_dim).to(torch.bfloat16)
        else:
            attn_act = attn_out.reshape(t_new, self.sparse_q_dim)
        mixer_out = self._linear_fp8(attn_act, a_prefix + "wo.weight")
        if dump is not None:
            dump[f"{dump_base}.attn_out"] = attn_act
        return mixer_out

    @staticmethod
    def _pack_kv_fp8_rows(key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """write_fp8_rows: 528-byte rows [K fp8 | V fp8 | K0,K1,V0,V1 f32]."""
        t = key.shape[0]
        rows = torch.zeros(t, 528, dtype=torch.uint8)
        scales_all = torch.zeros(t, 4, dtype=torch.float32)
        for part, src in enumerate((key, value)):
            x = src.to(torch.float32).reshape(t, 2, 128)
            q, scale = indexer_quantize(x)  # scale 2D [t,2] would be wrong axis
            # indexer_quantize reduces last dim only; x [t,2,128] -> [t,2]
            qb = q.reshape(t, 256).contiguous().view(torch.uint8)
            rows[:, part * 256 : (part + 1) * 256] = qb
            scales_all[:, part * 2 : part * 2 + 2] = scale
        sb = scales_all.contiguous().view(torch.uint8).reshape(t, 16)
        rows[:, 512:528] = sb
        return rows

    @staticmethod
    def _parse_kv_rows_fp8(rows: torch.Tensor):
        n = rows.shape[0]
        k_bytes = rows[:, :256].contiguous().view(torch.float8_e4m3fn).to(torch.float32)
        v_bytes = rows[:, 256:512].contiguous().view(torch.float8_e4m3fn).to(torch.float32)
        scales = rows[:, 512:528].contiguous().view(torch.float32).reshape(n, 4)
        k = k_bytes.reshape(n, 2, 128)
        v = v_bytes.reshape(n, 2, 128)
        k0, k1 = k[:, 0, :], k[:, 1, :]
        v0, v1 = v[:, 0, :], v[:, 1, :]
        return (k[:, :, :], scales[:, :2], v[:, :, :], scales[:, 2:4])

    @staticmethod
    def _decode_kv_rows_fp8(rows: torch.Tensor):
        n = rows.shape[0]
        kb = rows[:, :256].contiguous().view(torch.float8_e4m3fn).to(torch.float32).reshape(n, 2, 128)
        vb = rows[:, 256:512].contiguous().view(torch.float8_e4m3fn).to(torch.float32).reshape(n, 2, 128)
        scales = rows[:, 512:528].contiguous().view(torch.float32).reshape(n, 4)
        kd = torch.cat([kb[:, 0, :] * scales[:, 0:1], kb[:, 1, :] * scales[:, 1:2]], dim=-1)
        vd = torch.cat([vb[:, 0, :] * scales[:, 2:3], vb[:, 1, :] * scales[:, 3:4]], dim=-1)
        return kd, vd

    # ---- state -----------------------------------------------------------

    def init_trunk_caches(self) -> dict[int, dict[str, Any]]:
        state: dict[int, dict[str, Any]] = {}
        for spec in self.blocks:
            st: dict[str, Any] = {}
            if spec.mixer_type == "gdp":
                st["state"] = torch.zeros(
                    NUM_GDP_HEADS, GDP_V_DIM, GDP_QK_DIM, dtype=torch.float32
                )
                st["conv"] = torch.zeros(
                    GDP_CONV_K - 1, self.qkv_dim, dtype=self.act_dtype
                )
            else:
                # Trunk sparse layers use FP8 KV rows in served, full arrays in fp32.
                pass
            state[spec.index] = st
        return state

    def init_mtp_cache(self) -> dict[str, Any]:
        return {}

    @staticmethod
    def _mtp_cache_len(state: dict[str, Any]) -> int:
        for key in ("kv_rows", "kv_f32"):
            if key in state:
                return int(state[key].shape[0])
        for key in ("idx_rows", "idx_k"):
            if key in state:
                return int(state[key].shape[0])
        return 0

    @staticmethod
    def _mtp_idx_len(state: dict[str, Any]) -> int:
        for key in ("idx_rows", "idx_k"):
            if key in state:
                return int(state[key].shape[0])
        return 0

    @staticmethod
    def truncate_mtp_cache(state: dict[str, Any], length: int) -> None:
        """Roll the MTP KV and indexer caches back to ``length`` rows.

        The fork keeps paged drafter caches addressed by sequence position: a
        rejection leaves stale rows past the accepted prefix, which the next
        drafter prefill overwrites.  A dense oracle models that by slicing the
        cache to the prefix the next prefill starts from.
        """
        for key in ("kv_rows", "kv_f32", "idx_rows", "idx_k"):
            if key in state:
                assert state[key].shape[0] >= length, (
                    key,
                    tuple(state[key].shape),
                    length,
                )
                state[key] = state[key][:length].contiguous()
        assert TinyOracleModel._mtp_cache_len(state) == length

    @staticmethod
    def clone_mtp_cache(state: dict[str, Any]) -> dict[str, Any]:
        return {k: v.detach().clone() for k, v in state.items()}

    # ---- full trunk forward ---------------------------------------------

    def run_trunk(
        self,
        input_ids: torch.Tensor,
        state: dict[int, dict[str, Any]],
        dump: dict[str, torch.Tensor] | None,
        prefix: str = "",
        is_prefill: bool = False,
        write_dump: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids = input_ids.to(torch.int64)
        t_count = ids.shape[0]
        emb = self.t["tok_embeddings.weight"][ids]  # BF16
        emb_act = emb.to(self.act_dtype) if self.served else emb.to(torch.float32)
        streams = emb_act.unsqueeze(1).repeat(1, NUM_STREAMS, 1).to(self.act_dtype)
        d = dump if (dump is not None and write_dump) else None
        if d is not None:
            d[f"{prefix}embedding"] = emb_act

        for spec in self.blocks:
            attn_layer = spec.mixer_layer
            ap = f"layers.{attn_layer}."
            b = f"{prefix}block.{spec.index}"
            # Block entry reads: mixer read, and shortcut read for MoE blocks.
            mix, normed = self._wide_read(
                streams, ap + "attention_connection.reader.read_logit", ap + "attention_norm.weight"
            )
            if d is not None:
                d[f"{b}.entry.mixer_mix"] = mix
                d[f"{b}.entry.mixer_normed"] = normed
            shortcut_normed = None
            if spec.ffn_type == "moe":
                sc_mix, sc_normed = self._wide_read(
                    streams,
                    ap + "shortcut_moe_reader.read_logit",
                    ap + "shortcut_moe_pre_norm.weight",
                )
                shortcut_normed = sc_normed
                if d is not None:
                    d[f"{b}.entry.shortcut_mix"] = sc_mix
                    d[f"{b}.entry.shortcut_normed"] = sc_normed
            # Mixer.
            if spec.mixer_type == "gdp":
                mixer_out = self._gdp_forward(spec, normed, state[spec.index], d, prefix)
            else:
                mixer_out = self._sparse_forward(
                    spec,
                    normed,
                    state[spec.index],
                    d,
                    prefix,
                    f"block.{spec.index}",
                    True,
                    is_prefill,
                )
            if d is not None:
                d[f"{b}.mixer_out"] = mixer_out
            # Attention connection write.
            streams = self._wide_write(
                streams,
                mixer_out,
                None,
                ap + "attention_connection.writer.write_logit",
                ap + "attention_connection.writer.discount.retention_logit",
            )
            if d is not None:
                d[f"{b}.streams_after_mixer"] = streams
            if spec.ffn_type != "none":
                fp = f"layers.{spec.ffn_layer}."
                ffn_mix, ffn_input = self._wide_read(
                    streams, fp + "ffn_connection.reader.read_logit", fp + "ffn_norm.weight"
                )
                if d is not None:
                    d[f"{b}.ffn_mix"] = ffn_mix
                    d[f"{b}.ffn_input"] = ffn_input
                update = None
                extra = None
                if spec.ffn_type == "dense":
                    update = self._clamped_ffn(
                        ffn_input, fp + "ffn.ffn.", DENSE_INTER
                    )
                    if d is not None:
                        d[f"{b}.mlp_output"] = update
                else:
                    mp = fp  # MoE prefix
                    router_logits = self._linear_bf16(
                        shortcut_normed, mp + "gate.weight", out_f32=True
                    )
                    keys, topk_ids, topk_weights = self._route(router_logits, mp)
                    routed_input = self._linear_bf16(
                        shortcut_normed, mp + "routed_expert_down_proj.weight"
                    )
                    routed_weighted, routed_out = self._experts_forward(
                        mp, routed_input, topk_ids, topk_weights
                    )
                    shared_out = self._clamped_ffn(
                        ffn_input, mp + "shared_experts.", EXPERT_INTER
                    )
                    if d is not None:
                        d[f"{b}.router_logits"] = router_logits
                        d[f"{b}.router_keys"] = keys
                        d[f"{b}.topk_ids"] = topk_ids
                        d[f"{b}.topk_weights"] = topk_weights
                        d[f"{b}.routed_input"] = routed_input
                        d[f"{b}.routed_weighted"] = routed_weighted
                        d[f"{b}.routed_output"] = routed_out
                        d[f"{b}.shared_output"] = shared_out
                    update, extra = shared_out, routed_out
                streams = self._wide_write(
                    streams,
                    update,
                    extra,
                    fp + "ffn_connection.writer.write_logit",
                    fp + "ffn_connection.writer.discount.retention_logit",
                )
                if d is not None:
                    d[f"{b}.streams_after_ffn"] = streams

        final_mix, final_hidden = self._wide_read(
            streams, "wide_residual_readout.read_logit", "norm.weight"
        )
        logits = self._head_logits(final_hidden)
        greedy = logits.argmax(dim=-1).to(torch.int64)
        if d is not None:
            d[f"{prefix}final_mix"] = final_mix
            d[f"{prefix}final_hidden"] = final_hidden
            d[f"{prefix}final_norm"] = final_hidden
            d[f"{prefix}logits"] = logits
            d[f"{prefix}greedy_tokens"] = greedy
        return logits, final_hidden, greedy

    # ---- MTP layer -------------------------------------------------------

    def mtp_forward_batch(
        self,
        state: dict[str, Any],
        hidden_in_act: torch.Tensor,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        dump: dict[str, torch.Tensor] | None,
        prefix: str,
        is_prefill: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the single shared MTP layer over a batch of teacher-forced rows.

        ``hidden_in_act`` is the trunk's final (post-norm) hidden state at each
        row's target position, ``token_ids`` is the token at the next position
        (the fork's one-position-ahead shift), and ``positions`` are the
        absolute draft cache positions the rows are written to.  The MTP KV and
        indexer caches are extended in place.
        """
        mp = "mtp_layers.0."
        token_ids = token_ids.to(torch.int64)
        positions = positions.to(torch.int64)
        t_count = int(token_ids.shape[0])
        assert hidden_in_act.shape[0] == t_count and positions.shape[0] == t_count
        cache_len = self._mtp_cache_len(state)
        assert positions.tolist() == list(range(cache_len, cache_len + t_count)), (
            positions.tolist(),
            cache_len,
            t_count,
        )
        embed = self.t["tok_embeddings.weight"][token_ids]  # BF16
        embed_act = embed.to(self.act_dtype) if self.served else embed.to(torch.float32)
        hidden_in = (
            hidden_in_act.to(torch.bfloat16)
            if self.served
            else hidden_in_act.to(torch.float32)
        )
        norm_e = self._rms_norm_ir(embed_act, "mtp_norm_e.weight")
        norm_h = self._rms_norm_ir(hidden_in, "mtp_norm_h.weight")
        # Megatron norm strategy concatenates [norm_e(embed), norm_h(hidden)].
        eagle_in = torch.cat([norm_e.to(torch.float32), norm_h.to(torch.float32)], dim=-1)
        if self.served:
            eagle_in = eagle_in.to(torch.bfloat16)
        x = self._linear_fp8(eagle_in, "mtp_linear.weight")

        normed_attn = self._rms_norm_ir(x, mp + "attention_norm.weight")
        residual_pre_attn = x
        mixer_out = self._sparse_forward(
            None,
            normed_attn,
            state,
            dump,
            prefix,
            "attention",
            use_fp8_kv=True,
            is_prefill=is_prefill,
        )
        assert self._mtp_cache_len(state) == cache_len + t_count
        assert self._mtp_idx_len(state) == cache_len + t_count
        # post_attention_layernorm(attn_out, residual) = fused_add_rms_norm.
        sum_f32 = mixer_out.to(torch.float32) + residual_pre_attn.to(torch.float32)
        if self.served:
            residual_act = sum_f32.to(torch.bfloat16)
        else:
            residual_act = sum_f32
        normed_ffn = self._rms_norm_from_f32(sum_f32, mp + "ffn_norm.weight")

        # Shortcut MoE: routed side reads shortcut_norm(x before attention).
        routed_in = self._rms_norm_ir(residual_pre_attn, mp + "shortcut_moe_pre_norm.weight")
        router_logits = self._linear_bf16(routed_in, mp + "gate.weight", out_f32=True)
        keys, topk_ids, topk_weights = self._route(router_logits, mp)
        routed_input = self._linear_bf16(routed_in, mp + "routed_expert_down_proj.weight")
        routed_weighted, routed_out = self._experts_forward(
            mp, routed_input, topk_ids, topk_weights
        )
        shared_out = self._clamped_ffn(normed_ffn, mp + "shared_experts.", EXPERT_INTER)
        if self.served:
            ffn_out = (routed_out.to(torch.float32) + shared_out.to(torch.float32)).to(torch.bfloat16)
        else:
            ffn_out = routed_out + shared_out
        # Final mtp_norm(x=ffn_out, residual=residual_act) fused add + rms norm.
        final_sum = ffn_out.to(torch.float32) + residual_act.to(torch.float32)
        final_hidden = self._rms_norm_from_f32(final_sum, "mtp_norm.weight")
        logits = self._head_logits(final_hidden)
        greedy = logits.argmax(dim=-1).to(torch.int64)
        if dump is not None:
            d = dump
            d[f"{prefix}input_hidden"] = hidden_in
            d[f"{prefix}input_token"] = token_ids
            d[f"{prefix}input_position"] = positions
            d[f"{prefix}embedding"] = embed_act
            d[f"{prefix}norm_e_embed"] = norm_e
            d[f"{prefix}norm_h_hidden"] = norm_h
            d[f"{prefix}eagle_input"] = eagle_in
            d[f"{prefix}eagle_out"] = x
            d[f"{prefix}attention_normed"] = normed_attn
            d[f"{prefix}attention_out"] = mixer_out
            d[f"{prefix}residual_before_ffn"] = residual_act
            d[f"{prefix}ffn_input"] = normed_ffn
            d[f"{prefix}shortcut_input"] = routed_in
            d[f"{prefix}router_logits"] = router_logits
            d[f"{prefix}router_keys"] = keys
            d[f"{prefix}topk_ids"] = topk_ids
            d[f"{prefix}topk_weights"] = topk_weights
            d[f"{prefix}routed_input"] = routed_input
            d[f"{prefix}routed_weighted"] = routed_weighted
            d[f"{prefix}routed_output"] = routed_out
            d[f"{prefix}shared_output"] = shared_out
            d[f"{prefix}ffn_out"] = ffn_out
            d[f"{prefix}final_hidden"] = final_hidden
            d[f"{prefix}logits"] = logits
            d[f"{prefix}greedy_token"] = greedy
        return final_hidden, logits, greedy

    def run_mtp_step(
        self,
        state: dict[str, Any],
        hidden_in_act: torch.Tensor,
        token_id: int,
        dump: dict[str, torch.Tensor] | None,
        prefix: str,
        position: int | None = None,
        is_prefill: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if hidden_in_act.dim() == 1:
            hidden_in_act = hidden_in_act.unsqueeze(0)
        if position is None:
            position = self._mtp_cache_len(state)
        tok = torch.tensor([int(token_id)], dtype=torch.int64)
        pos = torch.tensor([int(position)], dtype=torch.int64)
        hidden, logits, greedy = self.mtp_forward_batch(
            state,
            hidden_in_act,
            tok,
            pos,
            dump,
            prefix,
            is_prefill=is_prefill,
        )
        return hidden, logits, greedy


# ---------------------------------------------------------------------------
# Golden writing
# ---------------------------------------------------------------------------

def _golden_tensor(v: torch.Tensor) -> torch.Tensor:
    v = v.detach().cpu().clone()
    if v.dtype in (torch.bfloat16, torch.float16, torch.float64):
        v = v.to(torch.float32)
    return v.contiguous()


def _save_golden_file(path: str, dump: dict[str, torch.Tensor]) -> dict[str, Any]:
    tensors = {k: _golden_tensor(v) for k, v in sorted(dump.items())}
    save_file(tensors, path)
    meta = {
        k: {"shape": list(v.shape), "dtype": str(v.dtype).removeprefix("torch.")}
        for k, v in tensors.items()
    }
    return {"path": os.path.basename(path), "tensors": meta}


def make_prompt_ids(seed: int, length: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed + 101)
    return torch.randint(0, VOCAB_SIZE, (length,), generator=g, dtype=torch.int64)


def _clone_state_value(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, dict):
        return {k: _clone_state_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_state_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone_state_value(v) for v in value)
    return value


def _mtp_cache_snapshot(state: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {
        key: state[key].detach().clone()
        for key in ("kv_rows", "kv_f32", "idx_rows", "idx_k")
        if key in state
    }


def _dump_mtp_cache(
    dump: dict[str, torch.Tensor],
    prefix: str,
    model: TinyOracleModel,
    state: dict[str, Any],
) -> None:
    dump[f"{prefix}kv_len"] = torch.tensor([model._mtp_cache_len(state)], dtype=torch.int64)
    dump[f"{prefix}idx_len"] = torch.tensor([model._mtp_idx_len(state)], dtype=torch.int64)
    for key, value in _mtp_cache_snapshot(state).items():
        dump[f"{prefix}{key}"] = value


def build_mtp_goldens(
    model: TinyOracleModel,
    prompt: torch.Tensor,
    prefill_hidden: torch.Tensor,
    prefill_greedy: torch.Tensor,
    decode_hidden: list[torch.Tensor],
    decode_greedy: list[torch.Tensor],
    prefill_trunk_state: dict[int, dict[str, Any]],
) -> dict[str, torch.Tensor]:
    """Golden trace of the shared MTP layer: prefill, 3-step rounds, rollback."""
    out: dict[str, torch.Tensor] = {}
    prompt = prompt.to(torch.int64)
    length = int(prompt.shape[0])
    next_prompt_token = int(prefill_greedy[-1].item())
    out["init_hidden"] = prefill_hidden[-1:].clone()
    out["init_token"] = torch.tensor([next_prompt_token], dtype=torch.int64)

    # 1. Drafter prefill over the prompt: row p pairs trunk hidden h_p with the
    # token at p+1, and the last row gets the trunk's next sampled token.
    shifted_tokens = torch.cat(
        [prompt[1:], torch.tensor([next_prompt_token], dtype=torch.int64)], dim=0
    )
    positions = torch.arange(length, dtype=torch.int64)
    mtp_state = model.init_mtp_cache()
    prefill_dump: dict[str, torch.Tensor] = {}
    mtp_prefill_hidden, _, mtp_prefill_greedy = model.mtp_forward_batch(
        mtp_state,
        prefill_hidden,
        shifted_tokens,
        positions,
        prefill_dump,
        "prefill.",
        is_prefill=True,
    )
    out.update(prefill_dump)
    _dump_mtp_cache(out, "prefill.cache.", model, mtp_state)
    prompt_cache = model.clone_mtp_cache(mtp_state)

    # 2. One 3-step draft round per trunk decode position.  The round's step 0
    # is the teacher-forced row at target position p = PREFILL_LEN + d, pairing
    # the trunk's post-norm hidden h_p with its next greedy token t_{p+1};
    # steps 1 and 2 chain the drafter's own final hidden and greedy token.
    # Before each round the cache is rolled back to the accepted prefix length p.
    for d, (hidden_d, greedy_d) in enumerate(zip(decode_hidden, decode_greedy)):
        p = length + d
        model.truncate_mtp_cache(mtp_state, p)
        hidden_in = hidden_d[-1:].clone()
        token_in = int(greedy_d[-1].item())
        draft_tokens: list[int] = []
        for s in range(MTP_DEPTH):
            prefix = f"decode.{d}.step.{s}."
            step_hidden, _, step_greedy = model.mtp_forward_batch(
                mtp_state,
                hidden_in,
                torch.tensor([token_in], dtype=torch.int64),
                torch.tensor([p + s], dtype=torch.int64),
                out,
                prefix,
                is_prefill=False,
            )
            _dump_mtp_cache(out, f"{prefix}cache.", model, mtp_state)
            token_in = int(step_greedy[0].item())
            draft_tokens.append(token_in)
            hidden_in = step_hidden
        out[f"decode.{d}.draft_tokens"] = torch.tensor(draft_tokens, dtype=torch.int64)

    # 3. Partial acceptance: after the prompt prefill round (3 drafts),
    # accept 1 of 3, reject 2, run the next round, and dump the cache state
    # after rollback and after the next round.
    partial_state = model.clone_mtp_cache(prompt_cache)
    # Round 0 step 0 is the prompt prefill's last row (position length-1).
    for key, value in prefill_dump.items():
        rest = key[len("prefill."):]
        if value.ndim > 0 and value.shape[0] == length:
            out[f"partial.round0.step.0.{rest}"] = value[length - 1 : length].clone()
        else:
            out[f"partial.round0.step.0.{rest}"] = value.clone()
    _dump_mtp_cache(out, "partial.round0.step.0.cache.", model, prompt_cache)
    draft0 = int(mtp_prefill_greedy[-1].item())
    round0_drafts = [draft0]
    hidden_in = mtp_prefill_hidden[-1:].clone()
    token_in = draft0
    for s in (1, 2):
        prefix = f"partial.round0.step.{s}."
        pos = length - 1 + s  # length, length+1
        step_hidden, _, step_greedy = model.mtp_forward_batch(
            partial_state,
            hidden_in,
            torch.tensor([token_in], dtype=torch.int64),
            torch.tensor([pos], dtype=torch.int64),
            out,
            prefix,
            is_prefill=False,
        )
        _dump_mtp_cache(out, f"{prefix}cache.", model, partial_state)
        token_in = int(step_greedy[0].item())
        round0_drafts.append(token_in)
        hidden_in = step_hidden
    out["partial.round0.draft_tokens"] = torch.tensor(round0_drafts, dtype=torch.int64)
    _dump_mtp_cache(out, "partial.before_rollback.", model, partial_state)

    # Target verification of [t_{L}, draft0, draft1, draft2] at positions
    # L..L+3 from the trunk's post-prefill state.  One draft is scripted
    # accepted; the correction token is the trunk's greedy token at row 1.
    verify_tokens = torch.tensor(
        [next_prompt_token, *round0_drafts], dtype=torch.int64
    )
    verify_positions = torch.arange(length, length + 4, dtype=torch.int64)
    verify_state = _clone_state_value(prefill_trunk_state)
    verify_logits, verify_hidden, verify_greedy = model.run_trunk(
        verify_tokens, verify_state, None, prefix="", is_prefill=True
    )
    correction = int(verify_greedy[1].item())
    out["partial.verify.target_input_tokens"] = verify_tokens.clone()
    out["partial.verify.target_positions"] = verify_positions.clone()
    out["partial.verify.target_hidden"] = verify_hidden.clone()
    out["partial.verify.target_logits"] = verify_logits.clone()
    out["partial.verify.target_greedy_token"] = verify_greedy.clone()
    out["partial.verify.accepted_draft_tokens"] = torch.tensor(
        [round0_drafts[0]], dtype=torch.int64
    )
    out["partial.verify.accepted"] = torch.tensor([1], dtype=torch.int64)
    out["partial.verify.rejected"] = torch.tensor([2], dtype=torch.int64)
    out["partial.verify.next_token"] = torch.tensor([correction], dtype=torch.int64)

    # Roll back the speculative draft rows (positions >= the pre-verify
    # computed length L), then run the next drafter prefill over the 2 accepted
    # target rows: hidden h_L,h_{L+1} with shifted tokens [draft0, correction].
    model.truncate_mtp_cache(partial_state, length)
    _dump_mtp_cache(out, "partial.after_rollback.", model, partial_state)
    accepted_hidden = verify_hidden[:2].clone()
    accepted_tokens = torch.tensor([round0_drafts[0], correction], dtype=torch.int64)
    accepted_positions = torch.arange(length, length + 2, dtype=torch.int64)
    next_dump_prefix = "partial.next_round.prefill."
    next_prefill_dump: dict[str, torch.Tensor] = {}
    next_hidden, _, next_greedy = model.mtp_forward_batch(
        partial_state,
        accepted_hidden,
        accepted_tokens,
        accepted_positions,
        next_prefill_dump,
        next_dump_prefix,
        is_prefill=True,
    )
    out.update(next_prefill_dump)
    _dump_mtp_cache(out, f"{next_dump_prefix}cache.", model, partial_state)
    next_drafts = [int(next_greedy[-1].item())]
    hidden_in = next_hidden[-1:].clone()
    token_in = next_drafts[0]
    for s in (1, 2):
        prefix = f"partial.next_round.step.{s}."
        pos = length + 1 + s  # length+2, length+3
        step_hidden, _, step_greedy = model.mtp_forward_batch(
            partial_state,
            hidden_in,
            torch.tensor([token_in], dtype=torch.int64),
            torch.tensor([pos], dtype=torch.int64),
            out,
            prefix,
            is_prefill=False,
        )
        _dump_mtp_cache(out, f"{prefix}cache.", model, partial_state)
        token_in = int(step_greedy[0].item())
        next_drafts.append(token_in)
        hidden_in = step_hidden
    out["partial.next_round.draft_tokens"] = torch.tensor(next_drafts, dtype=torch.int64)
    _dump_mtp_cache(out, "partial.after_next_round.", model, partial_state)
    return out


def write_goldens(
    out_dir: str,
    tensors: dict[str, torch.Tensor],
    params: dict[str, Any],
    seed: int = TINY_SEED,
) -> dict[str, Any]:
    gold_dir = os.path.join(out_dir, "goldens")
    prompt = make_prompt_ids(seed, PREFILL_LEN)
    summary: dict[str, Any] = {"goldens_dir": gold_dir, "modes": {}}
    for mode in ("fp32", "served"):
        mdir = os.path.join(gold_dir, mode)
        os.makedirs(mdir, exist_ok=True)
        model = TinyOracleModel(tensors, params, mode)
        # Prefill.
        state = model.init_trunk_caches()
        forward_dump: dict[str, torch.Tensor] = {"input_ids": prompt.clone()}
        _, final_hidden, greedy = model.run_trunk(
            prompt, state, forward_dump, prefix="", is_prefill=True
        )
        trunk_prefill_state = _clone_state_value(state)
        # Decode 16 steps carrying state.
        decode_dump: dict[str, torch.Tensor] = {}
        cur = int(greedy[-1].item())
        for step in range(DECODE_STEPS):
            tok = torch.tensor([cur], dtype=torch.int64)
            decode_dump[f"step.{step}.input_token"] = tok
            logits_s, _, greedy_s = model.run_trunk(
                tok, state, decode_dump, prefix=f"step.{step}.", is_prefill=False
            )
            cur = int(greedy_s[0].item())
        decode_hidden = [
            decode_dump[f"step.{step}.final_hidden"] for step in range(DECODE_STEPS)
        ]
        decode_greedy = [
            decode_dump[f"step.{step}.greedy_tokens"] for step in range(DECODE_STEPS)
        ]
        mtp_dump = build_mtp_goldens(
            model,
            prompt,
            final_hidden,
            greedy,
            decode_hidden,
            decode_greedy,
            trunk_prefill_state,
        )

        f_meta = _save_golden_file(os.path.join(mdir, "forward.safetensors"), forward_dump)
        d_meta = _save_golden_file(os.path.join(mdir, "decode.safetensors"), decode_dump)
        m_meta = _save_golden_file(os.path.join(mdir, "mtp.safetensors"), mtp_dump)
        manifest = {
            "mode": mode,
            "seed": seed,
            "prefill_len": PREFILL_LEN,
            "decode_steps": DECODE_STEPS,
            "mtp_depth": MTP_DEPTH,
            "prompt_ids": prompt.tolist(),
            "float_storage": "all floating golden tensors are float32 (BF16 values lossless)",
            "conventions": {
                "streams": "streams_after_* are [tokens, 3, hidden], stream-major per token",
                "block_entry_reads": "entry.mixer_* and entry.shortcut_* are the two block-entry wide-residual reads (mix before norm cast, normed after RMSNorm)",
                "gdp": "gdp_state is [24,64,128] float32; gdp_conv_state is [3, 16896] last 3 raw inputs; gdp_beta is [tokens,24,3] fp32 sigmoid; gdp_g [tokens,24] fp32",
                "indexer": "indexer_scores [tokens, cache_len] lower-causal fp32, -inf above the diagonal; selected_positions [tokens,64] int32 sorted ascending valid positions then -1; ties at the cut go to the lowest position; indexer_weights are raw weights_proj outputs; indexer_q/indexer_k are dequantized values; indexer_scales are the power-of-two scales",
                "kv": (
                    "served trunk and MTP: kv_rows are raw 528-byte rows (K fp8[256] | V fp8[256] | 4 fp32 scales), kv is the dequantized [tokens,2,256] view; indexer_rows are raw 132-byte rows (k fp8[128] | fp32 scale). The fork defaults the engine to fp8_ds_mla so the MTP layer also uses FP8 KV by default (params.json mtp.dsa.fp8_kv_cache=false is not read). fp32: kv is [tokens,2,256] full-precision K,V; indexer_k [tokens,128] and indexer_q [tokens,4,128] full precision; no FP8 rounding."
                    if mode == "served"
                    else "fp32: kv is [tokens,2,256] full-precision K,V; indexer_k [tokens,128] and indexer_q [tokens,4,128] full precision; no FP8 rounding; MTP cache uses kv_f32/idx_k."
                ),
                "decode": "forward.safetensors holds the prefill over prompt_ids; decode.safetensors holds steps 0..15 with state carried over; per-step kv/kv_rows/indexer_rows are the newly written row(s), indexer_scores is the new row(s) over the full visible cache",
                "mtp": "mtp.safetensors: prefill.* is the shared MTP layer over the prompt rows 0..255 (final hidden from trunk prefill, shifted tokens prompt[1:]+trunk last greedy token, positions 0..255, KV/indexer rows filled for all 256 positions). decode.D.step.S.* are three sequential draft-layer applications for each trunk decode position D=0..15 at positions 256+D, 257+D, 258+D: step 0 pairs the trunk decode step D final hidden with its greedy token, steps 1 and 2 chain the previous step final hidden and greedy token; the cache is rolled back to the accepted prefix before each round. init_hidden/init_token are the trunk prefill last hidden and greedy token. Every row records input_hidden/input_token/input_position, embedding, norm_e_embed, norm_h_hidden, eagle_input, eagle_out (mtp_linear projection), attention_normed, attention_out (o_proj), attention.* (indexer scores/q/k/weights/scales, selected_positions, raw kv rows/kv, attn_out before o_proj), residual_before_ffn, ffn_input (post-attention norm), shortcut_input (shortcut_moe_pre_norm of eagle_out), router_logits/keys, topk_ids/weights, routed_input/weighted/output, shared_output, ffn_out, final_hidden (mtp_norm of ffn_out+residual), logits and greedy_token. cache.* records the KV/indexer cache length and raw cache rows at that step.",
                "mtp_partial": "partial.* is the partial-acceptance case: round0 runs the 3 drafts from the prompt prefill (step 0 is the last prefill row, steps 1..2 append positions 256,257); partial.verify.* is the trunk forward over [last_trunk_greedy_token, draft0, draft1, draft2] with 1 of 3 drafts scripted accepted and next_token = trunk greedy at row 1; partial.before_rollback.* and partial.after_rollback.* show the cache before and after truncating the two speculative rows (to length 256); partial.next_round.prefill.* is the next drafter prefill over the 2 accepted target rows (positions 256,257, shifted tokens [draft0, next_token]) and partial.next_round.step.1/2.* its two draft decode steps at positions 258,259, followed by partial.after_next_round.* cache state. cache.* names are kv_rows/idx_rows for served and kv_f32/idx_k for fp32.",
                "routed_experts": (
                    "served: both w1 (latent) and w2 (intermediate, after float32 ClampedRelu2 activation) inputs are rounded to MXFP8 blocks of 32 with the wide_residual bit rule; expert GEMMs accumulate fp32; weighted sum fp32 then cast bf16 before routed_expert_norm"
                    if mode == "served"
                    else "fp32: routed expert inputs and outputs stay float32; weights are dequantized MXFP4"
                ),
                "final": "final_mix is the wide-residual readout mix before norm cast; final_hidden and final_norm are the post-norm hidden state; logits are fp32; greedy_tokens is argmax per position (int64).",
                "block_fields": "block.i.entry.mixer_* / shortcut_*, mixer_out, streams_after_mixer, ffn_mix/ffn_input, router_logits/keys, topk_ids/topk_weights, routed_input/routed_weighted/routed_output/shared_output or mlp_output, streams_after_ffn; no-FFN blocks have no ffn/router/FFN-write keys; MTP uses step.s.attention.* for its sparse/indexer/KV trace and step.s.<field> for the rest.",
                "mtp_kv": "MTP attention.kv_rows and attention.indexer_rows (served) are the newly written rows at each step; the draft KV/indexer cache is carried across steps and rolled back between rounds as documented above.",
            },
            "files": {
                "forward.safetensors": f_meta,
                "decode.safetensors": d_meta,
                "mtp.safetensors": m_meta,
            },
        }
        with open(os.path.join(mdir, "manifest.json"), "w") as fh:
            json.dump(manifest, fh, indent=2)
        summary["modes"][mode] = {
            "forward": f_meta,
            "decode": d_meta,
            "mtp": m_meta,
            "dir": mdir,
        }
    return summary


# ---------------------------------------------------------------------------
# --check
# ---------------------------------------------------------------------------

def _check(name: str, cond: bool, detail: str = "") -> None:
    if not cond:
        raise AssertionError(f"{name} failed{': ' + detail if detail else ''}")
    print(f"ok  {name}" + (f"  [{detail}]" if detail else ""))


def run_check() -> None:
    # 1. Pattern parser against the published model.
    mixers, ffns = parse_hybrid_layer_pattern(PUBLISHED_PATTERN)
    blocks = blocks_of_sublayers(PUBLISHED_PATTERN)
    _check("published pattern length", len(PUBLISHED_PATTERN) == 72, str(len(PUBLISHED_PATTERN)))
    _check("published pattern blocks", len(mixers) == 40, f"{len(mixers)} blocks")
    _check(
        "published block counts",
        mixers.count("linear_attention") == 32
        and mixers.count("full_attention") == 8
        and ffns.count("moe") == 28
        and ffns.count("dense") == 4
        and ffns.count("none") == 8,
        f"linear={mixers.count('linear_attention')} full={mixers.count('full_attention')} "
        f"moe={ffns.count('moe')} dense={ffns.count('dense')} none={ffns.count('none')}",
    )
    _check(
        "published sublayer->block map",
        len(blocks) == 72
        and max(blocks) == 39
        and blocks[5] == blocks[6]
        and blocks[0] == blocks[1] == 0,
        "sublayers 5 and 6 map to block 3; 0/1 to block 0",
    )
    tiny_specs = build_tiny_blocks()
    _check(
        "tiny pattern block types",
        len(tiny_specs) == 5
        and any(s.mixer_type == "gdp" and s.ffn_type == "dense" for s in tiny_specs)
        and any(s.mixer_type == "gdp" and s.ffn_type == "none" for s in tiny_specs)
        and any(s.mixer_type == "gdp" and s.ffn_type == "moe" for s in tiny_specs)
        and any(s.mixer_type == "sparse" and s.ffn_type == "moe" for s in tiny_specs)
        and any(s.ffn_type == "none" for s in tiny_specs)
        and any(s.mixer_char == "*" and s.ffn_char == "E" for s in tiny_specs),
        f"pattern={TINY_PATTERN}",
    )

    # 2. FP8 weight encoder/decoder round-trip and 'not already on the grid'.
    g = torch.Generator().manual_seed(7)
    w = (torch.randn(64, 128, generator=g) * 0.05).to(torch.bfloat16)
    scale = make_weight_qscale(w)
    sbits = _f32_to_i32(scale)
    sexp = (sbits >> 23) & 0xFF
    _check(
        "weight qscale power-of-two in E8M0 range",
        bool(((sbits & 0x807FFFFF) == 0).all()) and bool(((sexp >= 1) & (sexp <= 254)).all()),
        f"e8m0=[{int(sexp.min())},{int(sexp.max())}]",
    )
    qw, dq = quantize_weight_mxfp8(w, scale)
    qw2, dq2 = quantize_weight_mxfp8(dq.to(torch.bfloat16), scale)
    _check("FP8 weight round-trip", torch.equal(qw, qw2) and torch.equal(dq, dq2))
    changed = (dq != w.to(torch.float32)).float().mean().item()
    _check("BF16 weights not already on FP8 grid", 0.5 < changed < 0.999, f"changed={changed:.4f}")

    # MXFP8 activation / KV bit-rule zero cases and round-trip.
    x = torch.tensor([[0.0] * 32, [448.0] + [0.0] * 31, [224.0] + [0.0] * 31], dtype=torch.float32)
    qa, sa, ea = mxfp8_quantize_wide(x)
    _check(
        "MXFP8 activation bit rule (zero / max / pow2)",
        int(ea[0]) == 0 and int(ea[1]) == 127 and int(ea[2]) == 126
        and float(sa[0]) == 0.0 and float(sa[1]) == 1.0 and float(sa[2]) == 0.5
        and qa[0].float().abs().max().item() == 0.0,
        f"e8m0={ea.tolist()}",
    )
    tests = torch.randn(6, 128, generator=g) * 0.7
    q, sc = indexer_quantize(tests)
    deq = mxfp8_dequant(q, sc)
    q_read = torch.clamp(
        deq / torch.where(sc == 0.0, torch.ones_like(sc), sc).unsqueeze(-1),
        -448.0,
        448.0,
    ).to(torch.float8_e4m3fn)
    sb = _f32_to_i32(sc)
    _check(
        "FP8 indexer/KV quantize-dequantize round-trip",
        torch.equal(q, q_read)
        and bool(((sb & 0x807FFFFF) == 0).all())
        and bool(torch.isfinite(deq).all()),
        f"rows={tests.shape[0]}",
    )
    # KV row encoder/decoder round-trip in the exact 528-byte published format.
    key = (torch.randn(4, 256, generator=g) * 0.5).to(torch.bfloat16)
    val = (torch.randn(4, 256, generator=g) * 0.5).to(torch.bfloat16)
    rows = TinyOracleModel._pack_kv_fp8_rows(key, val)
    kd, vd = TinyOracleModel._decode_kv_rows_fp8(rows)
    parsed = TinyOracleModel._parse_kv_rows_fp8(rows)
    _check(
        "FP8 KV row 528-byte round-trip",
        rows.shape == (4, 528)
        and rows.dtype == torch.uint8
        and torch.allclose(kd, torch.cat([key[:, :128].float(), key[:, 128:].float()], dim=-1), atol=0.1)
        and torch.isfinite(kd).all()
        and parsed[0].shape == (4, 2, 128),
    )
    # FP8 value codec round-trip on every representable E4M3 value.
    all_codes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn)
    finite_codes = all_codes.float()
    finite_codes = finite_codes[torch.isfinite(finite_codes)]
    rt = finite_codes.to(torch.float8_e4m3fn).float()
    _check("FP8 E4M3 value codec round-trip", torch.equal(finite_codes, rt))
    zq, zs = indexer_quantize(torch.zeros(2, 128))
    _check(
        "FP8 zero case scale 0 and q 0",
        float(zs.abs().max()) == 0.0 and float(zq.float().abs().max()) == 0.0,
    )

    # MXFP4 nibble order and round-trip.
    packed = torch.zeros(1, 1, 16, dtype=torch.uint8)
    packed[0, 0, 0] = 0x21  # low=1 (0.5), high=2 (1.0)
    dec = mxfp4_decode(packed, torch.tensor([[[127]]], dtype=torch.uint8))
    _check(
        "MXFP4 low nibble is even element",
        dec.shape == (1, 1, 32) and dec[0, 0, 0].item() == 0.5 and dec[0, 0, 1].item() == 1.0,
        f"first2={dec[0,0,:2].tolist()}",
    )
    ex = (torch.randn(4, 2, 128, generator=g) * 0.1).to(torch.bfloat16)
    ep, es = mxfp4_encode(ex)
    ed = mxfp4_decode(ep, es).to(torch.bfloat16)
    ep2, es2 = mxfp4_encode(ed)
    _check(
        "MXFP4 encode/decode/encode round-trip",
        torch.equal(ep, ep2) and torch.equal(es, es2),
        f"packed={tuple(ep.shape)} scales={tuple(es.shape)}",
    )
    # Zero block in MXFP4.
    zp, zs2 = mxfp4_encode(torch.zeros(1, 32))
    zd = mxfp4_decode(zp, zs2)
    _check(
        "MXFP4 zero block",
        float(zp.float().abs().max()) == 0.0 and float(zd.abs().max()) == 0.0,
        f"scale={int(zs2[0,0])}",
    )

    # 3. Decode token by token == prefill in one go (fp32, tight tolerance).
    tensors = build_checkpoint_tensors(TINY_SEED)
    # Copying off disk would be slower; use the generated dict directly.
    params = build_tiny_params()
    model = TinyOracleModel(tensors, params, "fp32")
    ids = make_prompt_ids(TINY_SEED + 7, CHECK_SEQ_LEN)
    st_prefill = model.init_trunk_caches()
    logits_full, hidden_full, _ = model.run_trunk(ids, st_prefill, None, is_prefill=True)
    st_decode = model.init_trunk_caches()
    ys = []
    for i in range(CHECK_SEQ_LEN):
        li, hi, _ = model.run_trunk(ids[i : i + 1], st_decode, None, is_prefill=False)
        ys.append(li)
    logits_step = torch.cat(ys, dim=0)
    max_diff = (logits_full - logits_step).abs().max().item()
    _check(
        "fp32 decode token-by-token equals prefill",
        torch.allclose(logits_full, logits_step, atol=2e-4, rtol=2e-4),
        f"seq={CHECK_SEQ_LEN} max_abs_diff={max_diff:.3e}",
    )
    # Same check on the final GDP state of each GDP layer.
    state_diffs = []
    for spec in model.blocks:
        if spec.mixer_type == "gdp":
            state_diffs.append(
                (st_prefill[spec.index]["state"] - st_decode[spec.index]["state"]).abs().max().item()
            )
    _check(
        "fp32 GDP final states match",
        max(state_diffs) < 1e-4,
        f"max_abs_diff={max(state_diffs):.3e}",
    )

    # 4. Served smoke: prefill + decode + MTP with MXFP8/MXFP4 rounding paths.
    sm = TinyOracleModel(tensors, params, "served")
    st_s = sm.init_trunk_caches()
    logs, _, gr = sm.run_trunk(ids[:8], st_s, None, is_prefill=True)
    _check(
        "served smoke prefill finite",
        bool(torch.isfinite(logs).all()) and logs.shape == (8, VOCAB_SIZE),
        f"logits={tuple(logs.shape)} greedy0={int(gr[0])}",
    )
    tok = torch.tensor([int(gr[-1])], dtype=torch.int64)
    logs_d, hidden_d, gr_d = sm.run_trunk(tok, st_s, None, is_prefill=False)
    _check(
        "served smoke decode finite",
        bool(torch.isfinite(logs_d).all()) and logs_d.shape == (1, VOCAB_SIZE),
        f"greedy={int(gr_d[0])}",
    )
    mstate = sm.init_mtp_cache()
    mh = hidden_d[-1:].clone()
    mt = int(gr_d[0])
    mtp_ok = True
    mtp_last = None
    for _ in range(MTP_DEPTH):
        mh, ml, mg = sm.run_mtp_step(mstate, mh, mt, None, f"step.{_}.temp.")
        mtp_ok = mtp_ok and bool(torch.isfinite(ml).all()) and ml.shape == (1, VOCAB_SIZE)
        mt = int(mg[0])
        mtp_last = mt
    _check("served smoke MTP 3 steps finite", mtp_ok, f"last_greedy={mtp_last}")

    # 5. MTP batch prefill fills the FP8 caches; rollback truncates them.
    st_mtp = sm.init_trunk_caches()
    _, hidden_m, greedy_m = sm.run_trunk(ids[:8], st_mtp, None, is_prefill=True)
    mcache = sm.init_mtp_cache()
    mtok = torch.cat([ids[1:8], greedy_m[-1:]], dim=0)
    mp_dump: dict[str, torch.Tensor] = {}
    _, ml8, _ = sm.mtp_forward_batch(
        mcache,
        hidden_m,
        mtok,
        torch.arange(8, dtype=torch.int64),
        mp_dump,
        "prefill.",
        is_prefill=True,
    )
    _check(
        "served MTP prefill fills FP8 KV and indexer caches",
        "kv_rows" in mcache
        and "idx_rows" in mcache
        and tuple(mcache["kv_rows"].shape) == (8, 528)
        and tuple(mcache["idx_rows"].shape) == (8, 132)
        and ml8.shape == (8, VOCAB_SIZE)
        and bool(torch.isfinite(ml8).all())
        and "prefill.attention.selected_positions" in mp_dump,
        f"kv={tuple(mcache['kv_rows'].shape)} idx={tuple(mcache['idx_rows'].shape)}",
    )
    sm.truncate_mtp_cache(mcache, 5)
    _, ml1, _ = sm.mtp_forward_batch(
        mcache,
        hidden_m[-1:],
        greedy_m[-1:],
        torch.tensor([5], dtype=torch.int64),
        None,
        "",
        is_prefill=False,
    )
    _check(
        "MTP rollback truncates caches and reappends at the rolled-back position",
        tuple(mcache["kv_rows"].shape) == (6, 528)
        and tuple(mcache["idx_rows"].shape) == (6, 132)
        and ml1.shape == (1, VOCAB_SIZE)
        and bool(torch.isfinite(ml1).all()),
        f"kv={tuple(mcache['kv_rows'].shape)} idx={tuple(mcache['idx_rows'].shape)}",
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="refdata/nemochonk/tiny", help="output checkpoint/golden directory")
    parser.add_argument("--seed", type=int, default=TINY_SEED)
    parser.add_argument("--check", action="store_true", help="run self-checks and exit")
    args = parser.parse_args(argv)
    if args.check:
        run_check()
        print("all checks passed")
        return 0
    os.makedirs(args.out, exist_ok=True)
    tensors = build_checkpoint_tensors(args.seed)
    params = build_tiny_params()
    ckpt = save_checkpoint(args.out, tensors, params)
    # Reload from disk so goldens are computed from the exact stored bytes.
    loaded, loaded_params = load_checkpoint(args.out)
    assert set(loaded) == set(tensors)
    for k in tensors:
        assert loaded[k].dtype == tensors[k].dtype and loaded[k].shape == tensors[k].shape, k
    goldens = write_goldens(args.out, loaded, loaded_params, args.seed)
    manifest = {
        "kind": "nemochonk-tiny",
        "seed": args.seed,
        "pattern": TINY_PATTERN,
        "published_pattern_blocks": 40,
        "geometry": tiny_geometry(),
        "checkpoint": ckpt,
        "goldens": goldens,
        "notes": [
            "Checkpoint tensor names follow the published consolidated headers, including its numbering quirk: dense FFN weights live at the '-' sublayer's layers.N index, while MoE weights are stored under the preceding mixer sublayer's layers.N index (e.g. published layers.5 holds both attention and MoE; layers.6 is absent).",
            "Vision tensors are omitted; params.json keeps the published vision_encoder key set with tiny values.",
            "MXFP4 nibble order: even element in the low nibble (mxfp4_utils.py:260: 'two E2M1 values per byte, the even element in the low nibble'), unpack line 264, pack line 398 'out_tensor = evens | (odds << 4)'.",
            "Routed experts in served mode take MXFP8 inputs for both w1 and w2 (per orchestrator update), overriding the SM90 BF16 route for experts only.",
            "MTP goldens: served mode uses the fork's engine-wide FP8 528-byte KV rows for the MTP layer as well (the engine defaults cache_dtype to fp8_ds_mla; mtp.dsa.fp8_kv_cache=false in params.json is not read by sparse_mqa.py). fp32 mode keeps full-precision arrays. See goldens/<mode>/manifest.json for the prefill/decode/partial field map.",
        ],
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    total = 0
    for root, _, files in os.walk(args.out):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    print(
        f"[nemochonk_tiny] wrote {ckpt['num_tensors']} tensors "
        f"({ckpt['total_size'] / 1024**2:.2f} MiB) and goldens in {args.out} "
        f"(total {total / 1024**2:.2f} MiB)"
    )
    for mode in ("fp32", "served"):
        m = goldens["modes"][mode]
        sizes = {
            name: os.path.getsize(os.path.join(goldens["goldens_dir"], mode, name))
            for name in ("forward.safetensors", "decode.safetensors", "mtp.safetensors")
        }
        print(
            f"[nemochonk_tiny] {mode}: "
            + ", ".join(f"{k}={v / 1024**2:.2f}MiB" for k, v in sizes.items())
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
