#!/usr/bin/env python3
"""Combine NemoChonk's tiny MTP and tiny vision checkpoints for the server tests.

The two committed generators keep their outputs separate:

* ``tiny-mtp`` has the trunk and MTP layers but no vision/projector tensors;
* ``tiny-vision`` has the 24 vision/projector tensors with the 2-layer encoder
  geometry (``image_size`` 1540) but no trunk.

The serve checks need one checkpoint with both, plus a tokenizer whose special
token ids match the model (``[IMG]`` 10, ``[IMG_BREAK]`` 12, ``[IMG_END]`` 13,
``</s>`` 2).  This script merges the two shards, takes the vision parameters
from ``tiny-vision``, pads the embedding and LM head from 256 to 294 rows, and
writes a 294-token Tekken vocabulary: the real tokenizer's first 38 special
tokens and all 256 single-byte mergeable tokens (ids 38..293).  The BPE loader
requires every byte token to exist, which is why the vocabulary (and the two
vocab-sized weight tensors) grows by 38 rows; text still encodes through the
byte tokens, so the server's chat template and image path can be exercised
without the 131k vocabulary.

Usage::

    refdata/venv-oracle/bin/python -P tools/oracle/nemochonk/make_tiny_vision_mtp.py \
        --out refdata/nemochonk/tiny-vision-mtp
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[3]
TINY_MTP = ROOT / "refdata/nemochonk/tiny-mtp"
TINY_VISION = ROOT / "refdata/nemochonk/tiny-vision"
REAL_TEKKEN = ROOT / "refdata/nemochonk/hf/tekken.json"
SHARD = "consolidated-00001-of-00001.safetensors"
SPECIAL_COUNT = 38
# 38 special tokens + the 256 single-byte tokens the Tekken BPE loader requires.
VOCAB_SIZE = SPECIAL_COUNT + 256
PAD_SEED = 20261220


def build_tekken(real_tekken: Path) -> dict:
    real = json.loads(real_tekken.read_text())
    specials = real["special_tokens"][:SPECIAL_COUNT]
    assert len(specials) == SPECIAL_COUNT, "real tekken.json has too few special tokens"
    assert [s["rank"] for s in specials] == list(range(SPECIAL_COUNT))
    by_name = {s["token_str"]: s["rank"] for s in specials}
    for name, rank in {"[IMG]": 10, "[IMG_BREAK]": 12, "[IMG_END]": 13, "</s>": 2}.items():
        assert by_name.get(name) == rank, f"{name} must be token {rank}"
    vocab = []
    for rank in range(256):
        b = bytes([rank])
        token_str = chr(rank) if 32 <= rank < 127 else f"<byte_{rank:02x}>"
        vocab.append({"rank": rank, "token_bytes": base64.b64encode(b).decode(), "token_str": token_str})
    return {
        "config": {
            "pattern": real["config"]["pattern"],
            "num_vocab_tokens": VOCAB_SIZE,
            "default_vocab_size": VOCAB_SIZE,
            "default_num_special_tokens": SPECIAL_COUNT,
            "version": "v15",
        },
        "special_tokens": specials,
        "vocab": vocab,
    }


def pad_vocab_tensors(tensors: dict[str, torch.Tensor], old_vocab: int, new_vocab: int) -> None:
    """Extend the two vocab-sized weights from old_vocab to new_vocab rows."""
    g = torch.Generator().manual_seed(PAD_SEED)
    for name in ("tok_embeddings.weight", "output.weight"):
        t = tensors[name]
        assert t.shape[0] == old_vocab, f"{name}: expected {old_vocab} rows, got {tuple(t.shape)}"
        pad = (torch.randn(new_vocab - old_vocab, t.shape[1], generator=g) * 0.05).to(t.dtype)
        tensors[name] = torch.cat([t, pad], dim=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mtp", default=str(TINY_MTP), help="tiny MTP checkpoint directory")
    ap.add_argument("--vision", default=str(TINY_VISION), help="tiny vision checkpoint directory")
    ap.add_argument("--real-tekken", default=str(REAL_TEKKEN), help="the real model's tekken.json")
    ap.add_argument("--out", default=str(ROOT / "refdata/nemochonk/tiny-vision-mtp"), help="output directory")
    args = ap.parse_args()

    mtp_dir, vision_dir, out_dir = Path(args.mtp), Path(args.vision), Path(args.out)
    mtp = load_file(str(mtp_dir / SHARD))
    vision = load_file(str(vision_dir / SHARD))
    overlap = sorted(set(mtp) & set(vision))
    assert not overlap, f"shards share tensors: {overlap[:4]}"
    tensors = {**mtp, **vision}

    params = json.loads((vision_dir / "params.json").read_text())
    mtp_params = json.loads((mtp_dir / "params.json").read_text())
    # Everything but the vision geometry must match: both come from tiny.py.
    for k in sorted(set(params) | set(mtp_params)):
        if k == "vision_encoder":
            continue
        assert params.get(k) == mtp_params.get(k), f"params.json differs at {k}"
    old_vocab = int(params["vocab_size"])
    assert not (set(mtp) & set(vision)), "shards share tensors"
    pad_vocab_tensors(tensors, old_vocab, VOCAB_SIZE)
    params["vocab_size"] = VOCAB_SIZE
    # Wider than one 64-key window, so the server checks run the real model's attention kernel.
    for layers in (params, params["mtp"]):
        layers["dsa"]["topk"] = 96

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: tensors[k].contiguous() for k in sorted(tensors)}, str(out_dir / SHARD))
    total = sum(int(t.numel() * t.element_size()) for t in tensors.values())
    index = {
        "metadata": {"total_size": total},
        "weight_map": {k: SHARD for k in sorted(tensors)},
    }
    (out_dir / "consolidated.safetensors.index.json").write_text(json.dumps(index, indent=1) + "\n")
    (out_dir / "params.json").write_text(json.dumps(params, indent=2) + "\n")
    tekken = build_tekken(Path(args.real_tekken))
    (out_dir / "tekken.json").write_text(json.dumps(tekken, indent=1) + "\n")
    print(
        f"wrote {out_dir}: {len(tensors)} tensors ({len(mtp)} trunk/MTP + {len(vision)} vision), "
        f"vocab {old_vocab} -> {VOCAB_SIZE}, vision {params['vision_encoder']['num_hidden_layers']} layer(s), "
        f"tekken {VOCAB_SIZE} tokens ({SPECIAL_COUNT} special + 256 byte)"
    )


if __name__ == "__main__":
    main()
