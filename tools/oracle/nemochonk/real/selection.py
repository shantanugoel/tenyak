#!/usr/bin/env python3
"""Save tiny.py's CPU indexer selection for the real2 text6000 block3 input.

Usage: reference-venv/bin/python tools/oracle/nemochonk/real/selection.py \
    tools/oracle/nemochonk/tiny.py models/nemochonk-nano-95b-a7b \
    refdata/nemochonk/real2 refdata/nemochonk/real2/text6000_block3_ref.safetensors
"""
import importlib.util
import json
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

torch.set_num_threads(min(8, torch.get_num_threads()))
torch.set_grad_enabled(False)

TINY, MODEL, CAP, OUT = sys.argv[1:5]
sp = importlib.util.spec_from_file_location("tiny", TINY)
T = importlib.util.module_from_spec(sp)
sys.modules["tiny"] = T
sp.loader.exec_module(T)

par = json.load(open(f"{MODEL}/params.json"))
T.HIDDEN_SIZE, T.VOCAB_SIZE, T.INDEX_TOPK, T.MOE_EXPERTS = 3072, 262144, 2048, 512
T.DENSE_INTER, T.EXPERT_INTER, T.EXPERT_LATENT = 12288, 4096, 768
idx = json.load(open(f"{MODEL}/consolidated.safetensors.index.json"))["weight_map"]
files = {}


def raw(n):
    f = idx[n]
    files.setdefault(f, safe_open(f"{MODEL}/{f}", "pt"))
    return files[f].get_tensor(n)


class W(dict):
    def __missing__(s, k):
        s[k] = raw(k)
        return s[k]

    def __contains__(s, k):
        return k in idx


class Dq(dict):
    def __init__(s, t):
        s.t = t

    def __missing__(s, k):
        s[k] = T.quantize_weight_mxfp8(s.t[k], s.t[k.replace(".weight", ".qscale_weight")])[1]
        return s[k]


m = object.__new__(T.TinyOracleModel)
m.t = W()
m.params = par
m.mode = "served"
m.served = True
m.act_dtype = torch.bfloat16
pat = next(v for v in [par.get("hybrid_layer_pattern")] + [x.get("hybrid_layer_pattern") for x in par.values() if isinstance(x, dict)] if v)
m.blocks = T.build_block_specs(pat)
m.h = 3072
m.vocab = 262144
m.q_dim, m.k_dim, m.v_dim = 3072, 9216, 4608
m.qkv_dim = 16896
m.sparse_q_dim, m.sparse_kv_dim = 4096, 256
m.fp8_dq = Dq(m.t)
m._stack_cache = {}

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
