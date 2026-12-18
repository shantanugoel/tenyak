"""Golden-tensor dumper for Qwen3 dense (model #3 trial, issue #127).

Usage::

    refdata/venv-oracle/bin/python -m tools.oracle.qwen3_dump \
        --model tools/oracle/tiny-qwen3 --dtype bf16 \
        --ids tools/oracle/tiny-qwen3/prompt.ids --out tools/oracle/goldens/tiny-qwen3-bf16
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys

import torch
from safetensors.torch import save_file


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", choices=("bf16", "fp32"), required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    device = args.device if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        use_kernels=False,
    )
    model.to(device)
    model.eval()
    ids_list = [int(x) for x in open(args.ids).read().split()]
    ids = torch.tensor([ids_list], dtype=torch.long, device=device)
    t = ids.shape[1]

    import transformers.models.qwen3.modeling_qwen3 as q3
    caps: dict[str, torch.Tensor] = {}
    rope_qk: list[tuple[torch.Tensor, torch.Tensor]] = []
    orig_apply = q3.apply_rotary_pos_emb

    def apply_wrap(q, k, cos, sin, unsqueeze_dim=1):
        out = orig_apply(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
        rope_qk.append((out[0].detach(), out[1].detach()))
        return out

    q3.apply_rotary_pos_emb = apply_wrap
    try:
        layers = model.model.layers
        hooks = []

        def save_name(name, tensor):
            x = tensor.detach().to(torch.float32)
            if x.dim() >= 3 and x.shape[0] == 1 and x.shape[1] != x.shape[0]:
                # [1, T, ...] -> [T, ...] or [1, H, T, D] -> handled by caller
                x = x.squeeze(0)
            caps[name] = x.contiguous().cpu().clone()

        def hook(name):
            def fn(_mod, _inp, out):
                save_name(name, out[0] if isinstance(out, tuple) else out)
            return fn

        hooks.append(model.model.embed_tokens.register_forward_hook(hook("embed_tokens")))
        o_proj_inputs = {}
        for l, layer in enumerate(layers):
            hooks.append(layer.input_layernorm.register_forward_hook(hook(f"layer.{l}.input_layernorm")))
            hooks.append(layer.post_attention_layernorm.register_forward_hook(hook(f"layer.{l}.post_attention_layernorm")))
            hooks.append(layer.mlp.register_forward_hook(hook(f"layer.{l}.mlp_out")))
            hooks.append(layer.register_forward_hook(hook(f"layer.{l}.hidden_out")))

            def pre(li):
                def fn(_mod, inp):
                    o_proj_inputs[li] = inp[0].detach().clone()
                return fn

            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(pre(l)))
        hooks.append(model.model.norm.register_forward_hook(hook("final_norm")))

        with torch.no_grad():
            out = model(input_ids=ids, use_cache=False, output_hidden_states=False)
        logits = out.logits[0].to(torch.float32).contiguous().cpu().clone()
        caps["logits"] = logits
        for l in range(len(layers)):
            if l < len(rope_qk):
                q, k = rope_qk[l]
                # q: [1, H, T, D] -> [T, H*D]; k: [1, Hkv, T, D] -> [T, Hkv*D]
                caps[f"layer.{l}.self_attn.q_norm_rope"] = q[0].transpose(0, 1).reshape(t, -1).to(torch.float32).contiguous().cpu().clone()
                caps[f"layer.{l}.self_attn.k_norm_rope"] = k[0].transpose(0, 1).reshape(t, -1).to(torch.float32).contiguous().cpu().clone()
            if l in o_proj_inputs:
                a = o_proj_inputs[l]
                if a.dim() == 3 and a.shape[0] == 1:
                    a = a[0]
                caps[f"layer.{l}.self_attn.attn_out"] = a.to(torch.float32).contiguous().cpu().clone()
        for h in hooks:
            h.remove()
    finally:
        q3.apply_rotary_pos_emb = orig_apply

    # The engine names the final norm output final_norm; keep logits/tensor layout.
    caps["input_ids"] = torch.tensor([ids_list], dtype=torch.int64)
    save_file({k: v for k, v in caps.items()}, os.path.join(args.out, "forward.safetensors"))
    tensors = {
        k: {"dtype": str(v.dtype).replace("torch.", ""), "shape": list(v.shape)}
        for k, v in caps.items()
    }
    manifest = {
        "model_dir": args.model,
        "out_dir": args.out,
        "mode": args.dtype,
        "seq_len": t,
        "input_ids": ids_list,
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "python": platform.python_version(),
        "tensors": tensors,
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {args.out}: {len(caps)} tensors, T={t}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
