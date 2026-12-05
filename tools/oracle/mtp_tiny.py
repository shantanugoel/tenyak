"""Build a tiny checkpoint **with** an MTP head, for the oracle's MTP check.

`transformers` drops the checkpoint's `mtp.*` tensors, and the oracle's tiny
model has none, so this script writes a copy of ``tiny-model-stacked`` with a
synthetic one-layer MTP head added.

The copy is written next to them (``tools/oracle/tiny-model-mtp``, committed)
and the other checkpoints are left untouched — the trunk's weights are copied verbatim, so the goldens the
oracle already dumped for the tiny model stay valid.

Usage::

    python -m tools.oracle.mtp_tiny --out tools/oracle/tiny-model-mtp
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file

from tools.oracle.config import (
    TINY_HC_COUNT,
    TINY_HC_LOWRANK,
    TINY_HEAD_DIM,
    TINY_HIDDEN_SIZE,
    TINY_INDEXER_HEAD_DIM,
    TINY_INDEXER_KV_HEADS,
    TINY_INDEXER_N_HEADS,
    TINY_MOE_INTERMEDIATE_SIZE,
    TINY_NUM_ATTENTION_HEADS,
    TINY_NUM_EXPERTS,
    TINY_NUM_KV_HEADS,
    TINY_SHARED_EXPERT_INTERMEDIATE_SIZE,
)

MTP_SEED = 20241204
INIT_RANGE = 0.02


def _norm(rows: int, dtype: torch.dtype) -> torch.Tensor:
    # the checkpoint's norm weights are bf16, like every other tensor
    return torch.ones(rows, dtype=dtype)


def build_mtp_weights(dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """A deterministic one-layer MTP head for the tiny model."""
    g = torch.Generator().manual_seed(MTP_SEED)

    def r(*shape: int) -> torch.Tensor:
        return (torch.randn(*shape, generator=g) * INIT_RANGE).to(dtype)

    h = TINY_HIDDEN_SIZE
    hc = TINY_HC_COUNT
    hdim = hc * h
    low = TINY_HC_LOWRANK
    e = TINY_NUM_EXPERTS
    i = TINY_MOE_INTERMEDIATE_SIZE
    si = TINY_SHARED_EXPERT_INTERMEDIATE_SIZE
    nh = TINY_NUM_ATTENTION_HEADS
    nkv = TINY_NUM_KV_HEADS
    hd = TINY_HEAD_DIM
    idx_h = TINY_INDEXER_N_HEADS
    idx_kv = TINY_INDEXER_KV_HEADS
    idx_d = TINY_INDEXER_HEAD_DIM

    w: dict[str, torch.Tensor] = {
        "mtp.fc_embedding.weight": r(h, h),
        "mtp.fc_hidden.weight": r(h, h),
        "mtp.pre_fc_norm_embedding.weight": _norm(h, dtype),
        "mtp.pre_fc_norm_hidden.weight": _norm(hdim, dtype),
        "mtp.hyper_connection_mixer.hc_norm.weight": _norm(hdim, dtype),
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight": r(low, hdim),
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight": r(hdim, low),
    }
    for which in ("attn", "mlp"):
        p = f"mtp.layers.0.{which}_hyper_connection."
        w[p + "hc_norm.weight"] = _norm(hdim, dtype)
        w[p + "input_mix_weight_down.weight"] = r(low, hdim)
        w[p + "input_mix_weight_up.weight"] = r(hdim, low)
        w[p + "block_inject_weight.weight"] = r(hc, hdim)
    sa = "mtp.layers.0.self_attn."
    w[sa + "q_proj.weight"] = r(nh * hd * 2, h)
    w[sa + "k_proj.weight"] = r(nkv * hd, h)
    w[sa + "v_proj.weight"] = r(nkv * hd, h)
    w[sa + "o_proj.weight"] = r(h, nh * hd)
    w[sa + "q_norm.weight"] = _norm(hd, dtype)
    w[sa + "k_norm.weight"] = _norm(hd, dtype)
    w[sa + "indexer.index_qk_proj.weight"] = r((idx_h + idx_kv) * idx_d, h)
    w[sa + "indexer.q_layernorm.weight"] = _norm(idx_d, dtype)
    w[sa + "indexer.k_layernorm.weight"] = _norm(idx_d, dtype)
    m = "mtp.layers.0.mlp."
    w[m + "gate.weight"] = r(e, h)
    # the stacked expert layout, as the checkpoint and the reference use
    w[m + "experts.gate_up_proj"] = r(e, 2 * i, h)
    w[m + "experts.down_proj"] = r(e, h, i)
    w[m + "shared_expert.gate_proj.weight"] = r(si, h)
    w[m + "shared_expert.up_proj.weight"] = r(si, h)
    w[m + "shared_expert.down_proj.weight"] = r(h, si)
    w[m + "shared_expert_gate.weight"] = r(1, h)
    return w


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="tools/oracle/tiny-model-stacked")
    ap.add_argument("--out", default="tools/oracle/tiny-model-mtp")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args(argv)

    dtype = getattr(torch, args.dtype)
    os.makedirs(args.out, exist_ok=True)
    tensors = load_file(os.path.join(args.src, "model.safetensors"))
    mtp = build_mtp_weights(dtype)
    overlap = set(tensors) & set(mtp)
    if overlap:
        raise SystemExit(f"the source checkpoint already has {sorted(overlap)}")
    tensors.update(mtp)
    save_file(tensors, os.path.join(args.out, "model.safetensors"))
    for name in ("config.json", "generation_config.json"):
        src = os.path.join(args.src, name)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(args.out, name))
    with open(os.path.join(args.out, "mtp.json"), "w") as fh:
        json.dump({k: list(v.shape) for k, v in sorted(mtp.items())}, fh, indent=2)
    print(f"[mtp_tiny] wrote {len(mtp)} MTP tensors into {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
