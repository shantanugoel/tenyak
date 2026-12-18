#!/usr/bin/env python3
"""CPU reference for tiny.py's routed experts with MXFP8 inputs on real captures.

  refdata/venv-oracle/bin/python tools/oracle/nemochonk/real/fp8_experts.py \
      tools/oracle/nemochonk/tiny.py models/nemochonk-nano-95b-a7b \
      refdata/nemochonk/real refdata/nemochonk/real/fp8_experts.safetensors

Blocks 3 (sparse MoE, layer 5) and 4 (GDP MoE, layer 7) of prompt text600,
call0 (prefill, 600 rows) and call1 (decode, 1 row).  Every float is saved as
float32 (BF16 values are lossless); MXFP8 input codes/scales are uint8.
"""
import importlib.util
import json
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

torch.set_num_threads(8)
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
        s[k] = T.quantize_weight_mxfp8(
            s.t[k], s.t[k.replace(".weight", ".qscale_weight")]
        )[1]
        return s[k]


class Ex:
    def __init__(s, t, p, w):
        s.t, s.p, s.w = t, p, w

    def __getitem__(s, e):
        n = f"{s.p}experts.{e}.{s.w}.weight"
        return T.mxfp4_decode(raw(n), raw(n + "_scale"))


class Exs(dict):
    def __init__(s, t):
        s.t = t

    def __missing__(s, p):
        s[p] = (Ex(s.t, p, "w1"), Ex(s.t, p, "w2"))
        return s[p]


m = object.__new__(T.TinyOracleModel)
m.t = W()
m.params = par
m.mode = "served"
m.served = True
m.act_dtype = torch.bfloat16
pat = next(
    v
    for v in [par.get("hybrid_layer_pattern")]
    + [x.get("hybrid_layer_pattern") for x in par.values() if isinstance(x, dict)]
    if v
)
m.blocks = T.build_block_specs(pat)
m.h = 3072
m.vocab = 262144
m.q_dim, m.k_dim, m.v_dim = 3072, 9216, 4608
m.qkv_dim = 16896
m.sparse_q_dim, m.sparse_kv_dim = 4096, 256
m.fp8_dq = Dq(m.t)
m.experts_dq = Exs(m.t)
m._stack_cache = {}

CAPTURE = safe_open(f"{CAP}/text600.safetensors", "pt")
out = {}
for block, layer in ((3, 5), (4, 7)):
    p = f"layers.{layer}."
    bias = raw(p + "router_biases").float()
    for call in (0, 1):
        key = f"call{call}.block{block}"
        ci = CAPTURE.get_tensor(f"{key}.experts.in.0").to(torch.bfloat16)
        lg = CAPTURE.get_tensor(f"{key}.gate.out.0").float()
        keys = torch.sigmoid(lg) + bias
        ids = torch.argsort(-keys, dim=-1, stable=True)[:, : T.MOE_TOPK].to(torch.int32)
        scores = torch.gather(torch.sigmoid(lg), 1, ids.long())
        wts = (scores / scores.sum(dim=-1, keepdim=True) * T.ROUTED_SCALE).float()
        with torch.no_grad():
            latent_sum, routed_out = m._experts_forward(p, ci, ids, wts)
        latent_act = latent_sum.to(torch.bfloat16)
        normed = m._rms_norm_ir(latent_act, p + "routed_expert_norm.weight")
        q, scale, e8m0 = T.mxfp8_quantize_wide(ci.float())
        pre = f"call{call}.block{block}"
        out[f"{pre}.route_ids"] = ids.contiguous()
        out[f"{pre}.route_weights"] = wts.contiguous()
        out[f"{pre}.latent_sum"] = latent_sum.float().contiguous()
        out[f"{pre}.routed_normed"] = normed.float().contiguous()
        out[f"{pre}.routed_output"] = routed_out.float().contiguous()
        out[f"{pre}.input_q"] = q.view(torch.uint8).contiguous()
        out[f"{pre}.input_s"] = e8m0.contiguous()
        print(pre, tuple(ci.shape), "saved", flush=True)
    m.fp8_dq.clear()

save_file(out, OUT)
print("wrote", OUT, len(out), "tensors", flush=True)
