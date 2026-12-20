#!/usr/bin/env python3
"""Save tiny.py's CPU indexer selection for the real2 text6000 block3 input.

Usage: reference-venv/bin/python tools/oracle/nemochonk/real/selection.py \
    tools/oracle/nemochonk/tiny.py models/nemochonk-nano-95b-a7b \
    refdata/nemochonk/real2 refdata/nemochonk/real2/text6000_block3_ref.safetensors
"""
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from refmodel import load_real

TINY, MODEL, CAP, OUT = sys.argv[1:5]
T, m, raw = load_real(TINY, MODEL)

spec = m.blocks[3]
assert spec.mixer_char == "*"
L = spec.mixer_layer
prefix = f"layers.{L}.attention."
cap = safe_open(f"{CAP}/text6000.safetensors", "pt")
x_all = cap.get_tensor("call0.block3.mixer.in.normed_hidden_states")
assert x_all.shape == (6000, 3072) and x_all.dtype == torch.bfloat16
state = {}
selected_all = torch.empty(6000, T.INDEX_TOPK, dtype=torch.int32)
cut_all = torch.zeros(6000, dtype=torch.float32)
step = 512
for start in range(0, 6000, step):
    end = min(6000, start + step)
    x = x_all[start:end]
    scores, _ = m._indexer_forward_and_cache(prefix, "block3", x, state, None)
    selected = m._select_topk(scores, start, T.INDEX_TOPK)
    selected_all[start:end] = selected
    for i in range(end - start):
        t = start + i
        if t + 1 > T.INDEX_TOPK:
            s = scores[i, : t + 1]
            cut_all[t] = torch.topk(s, T.INDEX_TOPK).values[-1]
    print(f"selection {end}/6000", flush=True)
out = {"selected_positions": selected_all, "cut_scores": cut_all}
save_file(out, OUT)
print(f"wrote {OUT}: selected_positions {tuple(selected_all.shape)}", flush=True)
