"""Build a tiny, feature-complete synthetic Inkling-2-Mini checkpoint for the oracle.

Usage::

    refdata/venv-oracle/bin/python -m tools.oracle.inkling2_tiny
    refdata/venv-oracle/bin/python -m tools.oracle.inkling2_tiny --out tools/oracle/tiny-inkling2

The saved directory reproduces the exact checkpoint layout of
``models/inkling-2-mini/``:

* ``config.json`` (``inkling2_loop`` with prelude/loop/coda, vision, and MTP configs)
* ``hf_quant_config.json`` (``float32``, ``bfloat16``, ``nvfp4``, ``mxfp8``, ``unembed``, ``mtp``)
* ``generation_config.json`` and ``processor_config.json``
* ``model.safetensors.index.json`` + ``model-00001-of-00001.safetensors``
  (layers ``0..4`` experts packed as real NVFP4; layers ``4..6`` experts packed
  as real MXFP8; ``w13_weight`` in interleaved ``(gate, up)`` row order)
* ``mtp.safetensors`` (2-layer BF16 Markov MTP head)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import torch
from safetensors.torch import save_file

TINY_SEED = 20261210

# Text geometry
HIDDEN_SIZE = 256
NUM_HIDDEN_LAYERS = 6
N_LAYERS_PER_ATTN_RES_BLOCK = 2
CORE_START = 2
CORE_END = 4
NUM_PASSES = 3
GATE_RANK = 32
LOCAL_LAYER_IDS = [0, 2, 4]
LAYER_TYPES = [
    "hybrid_sliding" if i in LOCAL_LAYER_IDS else "hybrid"
    for i in range(NUM_HIDDEN_LAYERS)
]

NUM_ATTENTION_HEADS = 4
NUM_KEY_VALUE_HEADS = 2
HEAD_DIM = 64
D_REL = 16
REL_EXTENT = 32
SLIDING_WINDOW_SIZE = 32
LOG_SCALING_N_FLOOR = 16
LOG_SCALING_ALPHA = 0.1
QK_L2_CLIP_THRESHOLD = 22.627416997969522
REL_L2_CLIP_THRESHOLD = 8.0
RMS_NORM_EPS = 1e-6
SCONV_KERNEL_SIZE = 4

N_ROUTED_EXPERTS = 8
NUM_EXPERTS_PER_TOK = 2
INTERMEDIATE_SIZE = 128
VOCAB_SIZE = 384
UNPADDED_VOCAB_SIZE = 320
FINAL_LOGIT_SOFTCAPPING = 30.0
MLP_GATE_SOFTCAP = 4.0
MLP_UP_SOFTCAP = 25.0
ROUTE_SCALE = 8.0

NVFP4_LAYERS = [0, 1, 2, 3]
MXFP8_LAYERS = [4, 5]
NVFP4_OUTER_SCALE_DENOMINATOR = 2688.0

EOS_TOKEN_ID = 318
PAD_TOKEN_ID = 317
IMAGE_TOKEN_ID = 310

# Vision geometry
VISION_HIDDEN_SIZE = 128
VISION_NUM_LAYERS = 2
VISION_NUM_HEADS = 4
VISION_NATIVE_PATCH_SIZE = 20
VISION_ADAPTER_MERGE_SIZE = 2
VISION_PROJECTION_HIDDEN_DIM = 256
VISION_POSEMB_GRID_SIZE = 4
VISION_LAYER_NORM_EPS = 1e-5
VISION_MLP_RATIO = 4.0
VISION_LAYER_SCALE_INIT = 0.1

# MTP geometry
MTP_NUM_LAYERS = 2
MTP_LOCAL_LAYER_IDS = [0]
MTP_SLIDING_WINDOW_SIZE = 32
MTP_INTERMEDIATE_SIZE = 512
MTP_BLOCK_SIZE = 4
MTP_MARKOV_RANK = 32
MTP_TARGET_LAYER_IDS = [1, 5, 7, 10]


def quantize_nvfp4_weights(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ``[E, R, C]`` float weights into checkpoint NVFP4 tensors.

    Returns ``(w_u8, scale_e4m3, amax_f32, outer_scale_denominator_f32)``
    matching ``Inkling2LoopDequantizeExperts``.
    """
    assert weight.ndim == 3 and weight.shape[2] % 16 == 0
    num_experts, rows, cols = weight.shape
    w = weight.float()

    amax = w.abs().amax(dim=(1, 2)).clamp(min=1e-12)
    denom = torch.tensor([NVFP4_OUTER_SCALE_DENOMINATOR], dtype=torch.float32)
    expert_factor = amax / denom[0]  # [E]

    blocks = w.view(num_experts, rows, cols // 16, 16)
    block_max = blocks.abs().amax(dim=-1)  # [E, R, C // 16]
    # block_scale * 6.0 * (amax / 2688.0) == block_max -> block_scale = block_max * 448.0 / amax
    raw_scale = (block_max * 448.0 / amax[:, None, None]).clamp(max=448.0)
    scale_e4m3 = raw_scale.to(torch.float8_e4m3fn)
    eff_scale = scale_e4m3.float() * expert_factor[:, None, None]  # [E, R, C // 16]

    scaled = torch.where(
        eff_scale[..., None] > 0,
        blocks / eff_scale[..., None].clamp(min=1e-30),
        torch.zeros_like(blocks),
    )
    abs_scaled = scaled.abs()
    # Nearest-even tie-breaking onto E2M1 magnitudes (matching _e2m1_round)
    codes = torch.zeros_like(abs_scaled, dtype=torch.uint8)
    codes = torch.where(abs_scaled > 0.25, torch.tensor(1, dtype=torch.uint8), codes)
    codes = torch.where(abs_scaled >= 0.75, torch.tensor(2, dtype=torch.uint8), codes)
    codes = torch.where(abs_scaled > 1.25, torch.tensor(3, dtype=torch.uint8), codes)
    codes = torch.where(abs_scaled >= 1.75, torch.tensor(4, dtype=torch.uint8), codes)
    codes = torch.where(abs_scaled > 2.5, torch.tensor(5, dtype=torch.uint8), codes)
    codes = torch.where(abs_scaled >= 3.5, torch.tensor(6, dtype=torch.uint8), codes)
    codes = torch.where(abs_scaled > 5.0, torch.tensor(7, dtype=torch.uint8), codes)
    codes = torch.where(scaled < 0, codes | torch.tensor(8, dtype=torch.uint8), codes)

    codes_pairs = codes.reshape(num_experts, rows, cols // 2, 2)
    packed = codes_pairs[..., 0] | (codes_pairs[..., 1] << 4)
    return packed.contiguous(), scale_e4m3.contiguous(), amax.contiguous(), denom


def quantize_mxfp8_weights(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``[E, R, C]`` float weights into checkpoint MXFP8 tensors.

    Returns ``(w_e4m3, scale_ue8m0_u8)`` with block size 32 along ``C``.
    """
    assert weight.ndim == 3 and weight.shape[2] % 32 == 0
    num_experts, rows, cols = weight.shape
    blocks = weight.float().view(num_experts, rows, cols // 32, 32)
    block_max = blocks.abs().amax(dim=-1)

    nonzero = block_max > 0
    safe_max = torch.where(nonzero, block_max, torch.ones_like(block_max))
    unbiased_exp = torch.ceil(torch.log2(safe_max / 448.0)).to(torch.int32)
    biased_exp = torch.where(nonzero, (unbiased_exp + 127).clamp(0, 254), torch.zeros_like(unbiased_exp))
    scale = torch.exp2((biased_exp - 127).float())

    w_e4m3 = (blocks / scale[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return w_e4m3.reshape(num_experts, rows, cols).contiguous(), biased_exp.to(torch.uint8).contiguous()


def build_config_dict() -> dict[str, Any]:
    """Return the exact ``config.json`` payload for the tiny Inkling-2-Mini model."""
    return {
        "dtype": "bfloat16",
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "eos_token_id": EOS_TOKEN_ID,
        "image_token_id": IMAGE_TOKEN_ID,
        "text_config": {
            "model_type": "inkling2_loop_text",
            "model_max_length": 4096,
            "torch_dtype": "bfloat16",
            "hidden_size": HIDDEN_SIZE,
            "num_hidden_layers": NUM_HIDDEN_LAYERS,
            "vocab_size": VOCAB_SIZE,
            "unpadded_vocab_size": UNPADDED_VOCAB_SIZE,
            "eos_token_id": EOS_TOKEN_ID,
            "num_attention_heads": NUM_ATTENTION_HEADS,
            "num_key_value_heads": NUM_KEY_VALUE_HEADS,
            "head_dim": HEAD_DIM,
            "d_rel": D_REL,
            "rel_extent": REL_EXTENT,
            "q_bias": False,
            "o_bias": False,
            "log_scaling_n_floor": LOG_SCALING_N_FLOOR,
            "log_scaling_alpha": LOG_SCALING_ALPHA,
            "rms_norm_eps": RMS_NORM_EPS,
            "use_value_norm_no_gamma": True,
            "qk_l2_clip_threshold": QK_L2_CLIP_THRESHOLD,
            "rel_l2_clip_threshold": REL_L2_CLIP_THRESHOLD,
            "local_layer_ids": list(LOCAL_LAYER_IDS),
            "layer_types": list(LAYER_TYPES),
            "sconv_kernel_size": SCONV_KERNEL_SIZE,
            "final_logit_softcapping": FINAL_LOGIT_SOFTCAPPING,
            "swa_head_dim": HEAD_DIM,
            "swa_num_attention_heads": NUM_ATTENTION_HEADS,
            "swa_num_key_value_heads": NUM_KEY_VALUE_HEADS,
            "sliding_window_size": SLIDING_WINDOW_SIZE,
            "n_layers_per_attn_res_block": N_LAYERS_PER_ATTN_RES_BLOCK,
            "attn_res_normalize_values": True,
            "n_routed_experts": N_ROUTED_EXPERTS,
            "num_experts_per_tok": NUM_EXPERTS_PER_TOK,
            "n_shared_experts": 0,
            "intermediate_size": INTERMEDIATE_SIZE,
            "mlp_gate_softcap": MLP_GATE_SOFTCAP,
            "mlp_up_softcap": MLP_UP_SOFTCAP,
            "route_scale": ROUTE_SCALE,
            "use_gate_bias": True,
            "loop_config": {
                "core_start": CORE_START,
                "core_end": CORE_END,
                "num_passes": NUM_PASSES,
                "gate_rank": GATE_RANK,
                "is_varloop": False,
            },
        },
        "vision_config": {
            "model_type": "inkling2_vision",
            "text_hidden_size": HIDDEN_SIZE,
            "temporal_patch_size": 2,
            "native_patch_size": VISION_NATIVE_PATCH_SIZE,
            "adapter_merge_size": VISION_ADAPTER_MERGE_SIZE,
            "projection_hidden_dim": VISION_PROJECTION_HIDDEN_DIM,
            "projector_bias": False,
            "hidden_size": VISION_HIDDEN_SIZE,
            "num_hidden_layers": VISION_NUM_LAYERS,
            "num_attention_heads": VISION_NUM_HEADS,
            "mlp_ratio": VISION_MLP_RATIO,
            "posemb_grid_size": VISION_POSEMB_GRID_SIZE,
            "layer_norm_eps": VISION_LAYER_NORM_EPS,
        },
        "mtp_config": {
            "hidden_size": HIDDEN_SIZE,
            "num_hidden_layers": MTP_NUM_LAYERS,
            "num_attention_heads": NUM_ATTENTION_HEADS,
            "num_key_value_heads": NUM_KEY_VALUE_HEADS,
            "head_dim": HEAD_DIM,
            "intermediate_size": MTP_INTERMEDIATE_SIZE,
            "max_position_embeddings": 4096,
            "torch_dtype": "bfloat16",
            "q_bias": False,
            "o_bias": False,
            "rms_norm_eps": RMS_NORM_EPS,
            "rope_theta": 1000000.0,
            "local_layer_ids": list(MTP_LOCAL_LAYER_IDS),
            "sliding_window_size": MTP_SLIDING_WINDOW_SIZE,
            "block_size": MTP_BLOCK_SIZE,
            "markov_rank": MTP_MARKOV_RANK,
            "markov_head_type": "rnn_hidden",
            "target_layer_ids": list(MTP_TARGET_LAYER_IDS),
        },
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
        },
    }


def build_generation_config_dict() -> dict[str, Any]:
    return {
        "do_sample": True,
        "temperature": 1.0,
        "eos_token_id": EOS_TOKEN_ID,
        "pad_token_id": PAD_TOKEN_ID,
    }


def build_processor_config_dict() -> dict[str, Any]:
    patch_merged = VISION_NATIVE_PATCH_SIZE * VISION_ADAPTER_MERGE_SIZE
    return {
        "image_processor": {
            "do_convert_rgb": True,
            "do_normalize": True,
            "do_rescale": True,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "image_processor_type": "Inkling2ImageProcessor",
            "rescale_factor": 0.00392156862745098,
            "size": {"height": patch_merged, "width": patch_merged},
        },
        "image_token": f"<|unused_{IMAGE_TOKEN_ID}|>",
        "processor_class": "Inkling2Processor",
    }


def build_hf_quant_config_dict(main_tensors: dict[str, torch.Tensor], mtp_tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    f32_tensors = sorted(k for k, v in main_tensors.items() if v.dtype == torch.float32 and ".experts." not in k)
    nvfp4_tensors = sorted(
        f"model.llm.layers.{l}.mlp.experts.{w}"
        for l in NVFP4_LAYERS
        for w in ("w13_weight", "w2_weight")
    )
    mxfp8_tensors = sorted(
        f"model.llm.layers.{l}.mlp.experts.{w}"
        for l in MXFP8_LAYERS
        for w in ("w13_weight", "w2_weight")
    )
    unembed_tensors = ["model.llm.unembed.weight"]
    excluded = set(f32_tensors) | set(nvfp4_tensors) | set(mxfp8_tensors) | set(unembed_tensors)
    bf16_tensors = sorted(
        k for k, v in main_tensors.items()
        if k not in excluded and v.dtype == torch.bfloat16
    )

    return {
        "model": {
            "parameter_groups": [
                {
                    "compute_dtype": "float32",
                    "output_dtype": "float32",
                    "required_activation_quantization": None,
                    "tensors": f32_tensors,
                    "weight_block_shape": [],
                    "weight_transform": "cast",
                },
                {
                    "compute_dtype": "bfloat16",
                    "output_dtype": "bfloat16",
                    "required_activation_quantization": None,
                    "tensors": bf16_tensors,
                    "weight_block_shape": [],
                    "weight_transform": "cast",
                },
                {
                    "compute_dtype": "nvfp4",
                    "output_dtype": "uint8",
                    "required_activation_quantization": {
                        "amax_type": "per_token",
                        "block_size": 16,
                        "format": "nvfp4_e2m1",
                        "rounding": "nearest",
                        "scale_dtype": "float8_e4m3fn",
                        "scale_selection_rule": "fouroversix_mae",
                    },
                    "tensors": nvfp4_tensors,
                    "weight_block_shape": [1, 16],
                    "weight_scale_format": "amax_denominator",
                    "weight_transform": "nvfp4_nearest",
                },
                {
                    "compute_dtype": "mxfp8",
                    "output_dtype": "float8_e4m3fn",
                    "required_activation_quantization": {
                        "block_size": 32,
                        "format": "mxfp8_e4m3",
                        "rounding": "nearest",
                        "scale_dtype": "ue8m0",
                    },
                    "tensors": mxfp8_tensors,
                    "weight_block_shape": [32, 32],
                    "weight_transform": "mxfp8_nearest",
                },
                {
                    "compute_dtype": "bfloat16",
                    "fwd_output_dtype": "float32",
                    "output_dtype": "bfloat16",
                    "required_activation_quantization": None,
                    "tensors": unembed_tensors,
                    "weight_block_shape": [],
                    "weight_transform": "cast",
                },
            ]
        },
        "mtp": {
            "parameter_groups": [
                {
                    "compute_dtype": "bfloat16",
                    "output_dtype": "bfloat16",
                    "required_activation_quantization": None,
                    "tensors": sorted(mtp_tensors.keys()),
                    "weight_block_shape": [],
                    "weight_transform": "cast",
                }
            ]
        },
        "quant_method": "inkling2",
    }


def build_main_weights(seed: int = TINY_SEED) -> dict[str, torch.Tensor]:
    """Generate all ``model.llm.*`` and ``model.visual.*`` tensors in exact checkpoint layout."""
    g = torch.Generator().manual_seed(seed)

    def r_bf16(*shape: int, std: float = 0.04) -> torch.Tensor:
        return (torch.randn(*shape, generator=g) * std).to(torch.bfloat16)

    def r_f32(*shape: int, std: float = 0.2) -> torch.Tensor:
        return torch.randn(*shape, generator=g) * std

    def norm_bf16(*shape: int, mean: float = 1.0, std: float = 0.08) -> torch.Tensor:
        return (mean + torch.randn(*shape, generator=g) * std).to(torch.bfloat16)

    h = HIDDEN_SIZE
    nh = NUM_ATTENTION_HEADS
    nkv = NUM_KEY_VALUE_HEADS
    hd = HEAD_DIM
    q_dim = nh * hd
    kv_dim = nkv * hd
    r_dim = nh * D_REL
    e = N_ROUTED_EXPERTS
    inter = INTERMEDIATE_SIZE
    num_loop_layers = CORE_END - CORE_START

    sd: dict[str, torch.Tensor] = {}

    # Embeddings & unembedding (unembed padded from UNPADDED_VOCAB_SIZE to VOCAB_SIZE)
    sd["model.llm.embed.weight"] = r_bf16(VOCAB_SIZE, h, std=0.05)
    unembed = torch.zeros(VOCAB_SIZE, h, dtype=torch.bfloat16)
    unembed[:UNPADDED_VOCAB_SIZE] = r_bf16(UNPADDED_VOCAB_SIZE, h, std=0.05)
    sd["model.llm.unembed.weight"] = unembed
    sd["model.llm.embed_norm.weight"] = norm_bf16(h)
    sd["model.llm.norm.weight"] = norm_bf16(h)

    # Attention residuals & cross-pass message queries (F32)
    for idx in range(NUM_HIDDEN_LAYERS - 1):
        target_layer = idx + 1
        if target_layer in LOCAL_LAYER_IDS:
            sd[f"model.llm.attn_res.attn_queries.{idx}"] = r_f32(h)
        else:
            sd[f"model.llm.attn_res.attn_queries.{idx}"] = r_f32(3, h)
    for idx in range(NUM_HIDDEN_LAYERS):
        sd[f"model.llm.attn_res.mlp_queries.{idx}"] = r_f32(h)
    sd["model.llm.attn_res.output_query"] = r_f32(h)
    sd["model.llm.middle_cycle_cross_pass_queries"] = r_f32(2 * num_loop_layers, h)
    sd["model.llm.middle_cycle_cross_pass_kv_queries"] = r_f32(2 * num_loop_layers, h)

    # Decoder layers
    for l in range(NUM_HIDDEN_LAYERS):
        p = f"model.llm.layers.{l}."
        is_local = l in LOCAL_LAYER_IDS
        is_loop = CORE_START <= l < CORE_END

        # Attention projections
        sd[p + "attn.wq_du.weight"] = r_bf16(q_dim, h)
        sd[p + "attn.wk_dv.weight"] = r_bf16(kv_dim, h)
        sd[p + "attn.wv_dv.weight"] = r_bf16(kv_dim, h)
        sd[p + "attn.wo_ud.weight"] = r_bf16(h, q_dim)
        sd[p + "attn.gate_attn.weight"] = r_bf16(q_dim, h)
        sd[p + "attn.attn_sink_proj.weight"] = r_bf16(nh, h)
        sd[p + "attn.wr_du.weight"] = r_bf16(r_dim, h)
        sd[p + "attn.q_l2_clip.scale"] = norm_bf16(nh, hd)
        sd[p + "attn.rel_l2_clip.scale"] = norm_bf16(nh, D_REL)
        sd[p + "attn.rel_logits_proj.proj"] = r_bf16(D_REL, REL_EXTENT, std=0.1)

        if is_local:
            sd[p + "attn.k_sconv.weight"] = r_bf16(kv_dim, 1, SCONV_KERNEL_SIZE, std=0.25)
            sd[p + "attn.v_sconv.weight"] = r_bf16(kv_dim, 1, SCONV_KERNEL_SIZE, std=0.25)
            sd[p + "attn_norm.weight"] = norm_bf16(h)
        else:
            sd[p + "attn.k_sconv.static_w"] = r_bf16(SCONV_KERNEL_SIZE, kv_dim, std=0.25)
            sd[p + "attn.k_sconv.weight_proj"] = r_bf16(nkv * SCONV_KERNEL_SIZE, h, std=0.05)
            sd[p + "attn.v_sconv.static_w"] = r_bf16(SCONV_KERNEL_SIZE, kv_dim, std=0.25)
            sd[p + "attn.v_sconv.weight_proj"] = r_bf16(nkv * SCONV_KERNEL_SIZE, h, std=0.05)
            sd[p + "q_input_norm.weight"] = norm_bf16(h)
            sd[p + "k_input_norm.weight"] = norm_bf16(h)
            sd[p + "v_input_norm.weight"] = norm_bf16(h)

        sd[p + "attn_sconv.weight"] = r_bf16(h, 1, SCONV_KERNEL_SIZE, std=0.25)
        sd[p + "mlp_sconv.weight"] = r_bf16(h, 1, SCONV_KERNEL_SIZE, std=0.25)
        sd[p + "mlp_norm.weight"] = norm_bf16(h)

        if is_loop:
            for ctrl in ("attn", "k", "v", "mlp"):
                cp = p + f"controllers.{ctrl}."
                sd[cp + "down_weight"] = r_bf16(GATE_RANK, 2 * h)
                sd[cp + "forget_weight"] = r_bf16(h, GATE_RANK)
                sd[cp + "gain_weight"] = r_bf16(h, GATE_RANK)

        # Router
        sd[p + "mlp.gate.weight"] = r_bf16(e, h, std=0.05)
        sd[p + "mlp.gate.bias"] = r_f32(e, std=0.02)

        # Experts: w13 is stored in interleaved (gate, up) row order [E, 2*inter, h]
        gate_w = torch.randn(e, inter, h, generator=g) * 0.05
        up_w = torch.randn(e, inter, h, generator=g) * 0.05
        w13 = torch.stack([gate_w, up_w], dim=2).reshape(e, 2 * inter, h)
        w2 = torch.randn(e, h, inter, generator=g) * 0.05

        if l in NVFP4_LAYERS:
            w13_q, w13_s, w13_amax, w13_den = quantize_nvfp4_weights(w13)
            w2_q, w2_s, w2_amax, w2_den = quantize_nvfp4_weights(w2)
            sd[p + "mlp.experts.w13_weight"] = w13_q
            sd[p + "mlp.experts.w13_weight_scale"] = w13_s
            sd[p + "mlp.experts.w13_weight_amax"] = w13_amax
            sd[p + "mlp.experts.w13_weight_outer_scale_denominator"] = w13_den
            sd[p + "mlp.experts.w2_weight"] = w2_q
            sd[p + "mlp.experts.w2_weight_scale"] = w2_s
            sd[p + "mlp.experts.w2_weight_amax"] = w2_amax
            sd[p + "mlp.experts.w2_weight_outer_scale_denominator"] = w2_den
        else:
            w13_q, w13_s = quantize_mxfp8_weights(w13)
            w2_q, w2_s = quantize_mxfp8_weights(w2)
            sd[p + "mlp.experts.w13_weight"] = w13_q
            sd[p + "mlp.experts.w13_weight_scale"] = w13_s
            sd[p + "mlp.experts.w2_weight"] = w2_q
            sd[p + "mlp.experts.w2_weight_scale"] = w2_s

    # Vision backbone + merger
    vh = VISION_HIDDEN_SIZE
    vinter = int(vh * VISION_MLP_RATIO)
    patch_in = 3 * VISION_NATIVE_PATCH_SIZE * VISION_NATIVE_PATCH_SIZE
    merged_in = (VISION_ADAPTER_MERGE_SIZE ** 2) * vh

    vp = "model.visual."
    sd[vp + "backbone.embeddings.class_embedding"] = r_bf16(vh)
    sd[vp + "backbone.embeddings.cls_position_embedding"] = r_bf16(vh)
    sd[vp + "backbone.embeddings.patch_embedding.weight"] = r_bf16(vh, patch_in)
    sd[vp + "backbone.embeddings.position_embedding"] = r_bf16(VISION_POSEMB_GRID_SIZE ** 2, vh)
    sd[vp + "backbone.ln_pre.weight"] = norm_bf16(vh)
    sd[vp + "backbone.ln_pre.bias"] = r_bf16(vh, std=0.02)

    for vl in range(VISION_NUM_LAYERS):
        lp = vp + f"backbone.layers.{vl}."
        sd[lp + "ln_1.weight"] = norm_bf16(vh)
        sd[lp + "ln_1.bias"] = r_bf16(vh, std=0.02)
        sd[lp + "ln_2.weight"] = norm_bf16(vh)
        sd[lp + "ln_2.bias"] = r_bf16(vh, std=0.02)
        sd[lp + "ls_1.gamma"] = norm_bf16(vh, mean=VISION_LAYER_SCALE_INIT, std=0.01)
        sd[lp + "ls_2.gamma"] = norm_bf16(vh, mean=VISION_LAYER_SCALE_INIT, std=0.01)
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            sd[lp + f"self_attn.{proj}.weight"] = r_bf16(vh, vh)
            sd[lp + f"self_attn.{proj}.bias"] = r_bf16(vh, std=0.02)
        sd[lp + "mlp.c_fc.weight"] = r_bf16(vinter, vh)
        sd[lp + "mlp.c_fc.bias"] = r_bf16(vinter, std=0.02)
        sd[lp + "mlp.c_proj.weight"] = r_bf16(vh, vinter)
        sd[lp + "mlp.c_proj.bias"] = r_bf16(vh, std=0.02)

    sd[vp + "proj_in.weight"] = r_bf16(VISION_PROJECTION_HIDDEN_DIM, merged_in)
    sd[vp + "proj_out.weight"] = r_bf16(h, VISION_PROJECTION_HIDDEN_DIM)

    return sd


def build_mtp_weights(seed: int = TINY_SEED + 1) -> dict[str, torch.Tensor]:
    """Generate all BF16 tensors for ``mtp.safetensors``."""
    g = torch.Generator().manual_seed(seed)

    def r_bf16(*shape: int, std: float = 0.04) -> torch.Tensor:
        return (torch.randn(*shape, generator=g) * std).to(torch.bfloat16)

    def norm_bf16(*shape: int) -> torch.Tensor:
        return (1.0 + torch.randn(*shape, generator=g) * 0.08).to(torch.bfloat16)

    h = HIDDEN_SIZE
    inter = MTP_INTERMEDIATE_SIZE
    q_dim = NUM_ATTENTION_HEADS * HEAD_DIM
    kv_dim = NUM_KEY_VALUE_HEADS * HEAD_DIM
    rank = MTP_MARKOV_RANK

    mtp: dict[str, torch.Tensor] = {
        "fuse_weight": r_bf16(MTP_NUM_LAYERS + 1, len(MTP_TARGET_LAYER_IDS), std=0.25),
        "markov_head.dflare_norm.weight": norm_bf16(h),
        "markov_head.hidden_out.bias": r_bf16(h, std=0.02),
        "markov_head.hidden_out.weight": r_bf16(h, rank),
        "markov_head.markov_w1.weight": r_bf16(VOCAB_SIZE, rank),
        "markov_head.rnn_proj.bias": r_bf16(3 * rank, std=0.02),
        "markov_head.rnn_proj.weight": r_bf16(3 * rank, 2 * rank + 2 * h),
        "mask_embed": r_bf16(h),
        "norm.weight": norm_bf16(h),
    }

    for l in range(MTP_NUM_LAYERS):
        lp = f"layers.{l}."
        mtp[lp + "dflare_norm.weight"] = norm_bf16(h)
        mtp[lp + "input_layernorm.weight"] = norm_bf16(h)
        mtp[lp + "post_attention_layernorm.weight"] = norm_bf16(h)
        mtp[lp + "mlp.gate_proj.weight"] = r_bf16(inter, h)
        mtp[lp + "mlp.up_proj.weight"] = r_bf16(inter, h)
        mtp[lp + "mlp.down_proj.weight"] = r_bf16(h, inter)
        mtp[lp + "self_attn.q_proj.weight"] = r_bf16(q_dim, h)
        mtp[lp + "self_attn.k_proj.weight"] = r_bf16(kv_dim, h)
        mtp[lp + "self_attn.v_proj.weight"] = r_bf16(kv_dim, h)
        mtp[lp + "self_attn.k_proj_ctx.weight"] = r_bf16(kv_dim, h)
        mtp[lp + "self_attn.v_proj_ctx.weight"] = r_bf16(kv_dim, h)
        mtp[lp + "self_attn.o_proj.weight"] = r_bf16(h, q_dim)
        mtp[lp + "self_attn.q_norm.weight"] = norm_bf16(HEAD_DIM)
        mtp[lp + "self_attn.k_norm.weight"] = norm_bf16(HEAD_DIM)
        mtp[lp + "self_attn.k_norm_ctx.weight"] = norm_bf16(HEAD_DIM)

    return mtp


def save_tiny_inkling2(out_dir: str, seed: int = TINY_SEED, verify: bool = True) -> dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)

    main_tensors = build_main_weights(seed=seed)
    mtp_tensors = build_mtp_weights(seed=seed + 1)

    shard_name = "model-00001-of-00001.safetensors"
    save_file(main_tensors, os.path.join(out_dir, shard_name))
    save_file(mtp_tensors, os.path.join(out_dir, "mtp.safetensors"))

    total_size = sum(t.numel() * t.element_size() for t in main_tensors.values())
    index = {
        "metadata": {"total_size": int(total_size)},
        "weight_map": {k: shard_name for k in sorted(main_tensors.keys())},
    }

    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as fh:
        json.dump(index, fh, indent=2)
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(build_config_dict(), fh, indent=2)
    with open(os.path.join(out_dir, "hf_quant_config.json"), "w") as fh:
        json.dump(build_hf_quant_config_dict(main_tensors, mtp_tensors), fh, indent=2)
    with open(os.path.join(out_dir, "generation_config.json"), "w") as fh:
        json.dump(build_generation_config_dict(), fh, indent=2)
    with open(os.path.join(out_dir, "processor_config.json"), "w") as fh:
        json.dump(build_processor_config_dict(), fh, indent=2)
    with open(os.path.join(out_dir, ".gitignore"), "w") as fh:
        fh.write("!*.safetensors\n")

    summary = {
        "out_dir": os.path.abspath(out_dir),
        "main_tensors": len(main_tensors),
        "main_bytes": int(total_size),
        "mtp_tensors": len(mtp_tensors),
        "mtp_bytes": int(sum(t.numel() * t.element_size() for t in mtp_tensors.values())),
    }

    if verify:
        verify_load(out_dir)

    return summary


def verify_load(model_dir: str) -> None:
    """Verify the generated checkpoint loads cleanly into HF ``Inkling2LoopForConditionalGeneration``."""
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopForConditionalGeneration,
    )

    model, loading_info = Inkling2LoopForConditionalGeneration.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_kernels=False,
        output_loading_info=True,
    )
    missing = loading_info.get("missing_keys", [])
    unexpected = loading_info.get("unexpected_keys", [])
    mismatched = loading_info.get("mismatched_keys", [])
    assert not missing and not unexpected and not mismatched, (
        f"load mismatch: missing={missing} unexpected={unexpected} mismatched={mismatched}"
    )
    model.eval()

    tc = model.model.language_model.config
    assert tc.hidden_size == HIDDEN_SIZE
    assert tc.num_hidden_layers == NUM_HIDDEN_LAYERS
    assert tc.total_num_hidden_layers == 10, f"expected 10 visits, got {tc.total_num_hidden_layers}"
    assert tc.layer_types == LAYER_TYPES, f"layer_types mismatch: {tc.layer_types}"

    ids = torch.arange(0, 24, dtype=torch.long).unsqueeze(0) % UNPADDED_VOCAB_SIZE
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
    logits = out.logits
    assert logits.shape == (1, 24, UNPADDED_VOCAB_SIZE), logits.shape
    assert torch.isfinite(logits).all(), "non-finite logits on tiny load check"
    print(
        f"[inkling2_tiny] HF load + forward OK: visits={tc.total_num_hidden_layers}, "
        f"logits={tuple(logits.shape)}, range=[{logits.min().item():.4f}, {logits.max().item():.4f}]"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="tools/oracle/tiny-inkling2", help="output checkpoint directory")
    parser.add_argument("--seed", type=int, default=TINY_SEED, help="deterministic RNG seed")
    parser.add_argument("--no-verify", action="store_true", help="skip HF from_pretrained verification")
    args = parser.parse_args(argv)

    summary = save_tiny_inkling2(args.out, seed=args.seed, verify=not args.no_verify)
    print(
        f"[inkling2_tiny] wrote {summary['main_tensors']} main tensors "
        f"({summary['main_bytes'] / 1024**2:.2f} MiB) + "
        f"{summary['mtp_tensors']} MTP tensors "
        f"({summary['mtp_bytes'] / 1024**2:.2f} MiB) to {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
