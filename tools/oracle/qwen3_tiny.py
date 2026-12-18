"""Build the tiny Qwen3 dense checkpoint for the model #3 trial (issue #127).

Usage::

    refdata/venv-oracle/bin/python -m tools.oracle.qwen3_tiny --out tools/oracle/tiny-qwen3
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

SEED = 0
HIDDEN = 256
LAYERS = 4
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 128
INTERMEDIATE = 512
VOCAB = 512
PROMPT_IDS = 64


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tools/oracle/tiny-qwen3")
    args = ap.parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)
    cfg = Qwen3Config(
        hidden_size=HIDDEN,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        intermediate_size=INTERMEDIATE,
        vocab_size=VOCAB,
        tie_word_embeddings=True,
        rope_theta=1e6,
        max_position_embeddings=32768,
    )
    torch.manual_seed(SEED)
    model = Qwen3ForCausalLM(cfg)
    with torch.no_grad():
        for p in model.parameters():
            if p.is_floating_point():
                p.data = p.data.to(torch.bfloat16)
    model.save_pretrained(out, safe_serialization=True)

    # Tiny byte-level tokenizer: no special markers, so tokenizer_config.json
    # declares the format explicitly (B1).
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "tiny-qwen4-tokenizer", "tiktoken.model")
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(out, "tiktoken.model"))
    with open(os.path.join(out, "tokenizer_config.json"), "w") as f:
        f.write('{\n  "tenyak_chat_format": "qwen3"\n}\n')
    with open(os.path.join(out, ".gitignore"), "w") as f:
        f.write("!*.safetensors\n")
    gen = torch.Generator().manual_seed(SEED + 127)
    ids = torch.randint(0, VOCAB, (PROMPT_IDS,), generator=gen, dtype=torch.long)
    with open(os.path.join(out, "prompt.ids"), "w") as f:
        f.write(" ".join(str(int(x)) for x in ids) + "\n")
    print(f"wrote {out}: {LAYERS} layers, hidden {HIDDEN}, vocab {VOCAB}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
