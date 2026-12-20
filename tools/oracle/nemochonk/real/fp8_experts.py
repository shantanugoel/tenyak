#!/usr/bin/env python3
"""CPU reference for tiny.py's routed experts with MXFP8 inputs on real captures.

  refdata/venv-oracle/bin/python tools/oracle/nemochonk/real/fp8_experts.py \
      tools/oracle/nemochonk/tiny.py models/nemochonk-nano-95b-a7b \
      refdata/nemochonk/real refdata/nemochonk/real/fp8_experts.safetensors

Blocks 3 (sparse MoE, layer 5) and 4 (GDP MoE, layer 7) of prompt text600,
call0 (prefill, 600 rows) and call1 (decode, 1 row).  Every float is saved as
float32 (BF16 values are lossless); MXFP8 input codes/scales are uint8.
"""
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from refmodel import load_real

TINY, MODEL, CAP, OUT = sys.argv[1:5]
T, m, raw = load_real(TINY, MODEL)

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
