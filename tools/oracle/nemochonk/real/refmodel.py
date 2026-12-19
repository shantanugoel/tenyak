"""Shared real-weights setup for the NemoChonk oracle scripts.

Loads `tools/oracle/nemochonk/tiny.py` with the published checkpoint's geometry
and builds a served-mode oracle model backed by the consolidated shards.
"""

import importlib.util
import json
import sys

import torch
from safetensors import safe_open

HIDDEN_SIZE = 3072
VOCAB_SIZE = 262144
INDEX_TOPK = 2048
MOE_EXPERTS = 512
DENSE_INTER = 12288
EXPERT_INTER = 4096
EXPERT_LATENT = 768


def _load_tiny(path):
    spec = importlib.util.spec_from_file_location("tiny", path)
    T = importlib.util.module_from_spec(spec)
    sys.modules["tiny"] = T
    spec.loader.exec_module(T)
    T.HIDDEN_SIZE, T.VOCAB_SIZE, T.INDEX_TOPK, T.MOE_EXPERTS = (
        HIDDEN_SIZE,
        VOCAB_SIZE,
        INDEX_TOPK,
        MOE_EXPERTS,
    )
    T.DENSE_INTER, T.EXPERT_INTER, T.EXPERT_LATENT = DENSE_INTER, EXPERT_INTER, EXPERT_LATENT
    return T


def load_real(tiny_path, model_dir):
    """Return `(T, m, raw)`: tiny.py's module, the real-weight oracle model and
    the raw-tensor reader."""
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    T = _load_tiny(tiny_path)
    par = json.load(open(f"{model_dir}/params.json"))
    idx = json.load(open(f"{model_dir}/consolidated.safetensors.index.json"))["weight_map"]
    files = {}

    def raw(name):
        f = idx[name]
        files.setdefault(f, safe_open(f"{model_dir}/{f}", "pt"))
        return files[f].get_tensor(name)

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
    m.h = HIDDEN_SIZE
    m.vocab = VOCAB_SIZE
    m.q_dim, m.k_dim, m.v_dim = 3072, 9216, 4608
    m.qkv_dim = 16896
    m.sparse_q_dim, m.sparse_kv_dim = 4096, 256
    m.fp8_dq = Dq(m.t)
    m.experts_dq = Exs(m.t)
    m._stack_cache = {}
    return T, m, raw
