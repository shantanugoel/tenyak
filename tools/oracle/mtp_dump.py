"""Dump golden tensors for the MTP head.

Usage::

    python -m tools.oracle.mtp_dump --model tools/oracle/tiny-model-stacked \\
        --out tools/oracle/goldens/tiny-mtp
    python -m tools.oracle.mtp_dump --model models/qwen4-35b-a3b \\
        --out refdata/oracle/real-mtp --dtype bfloat16 --seq-len 48

The dump contains the head's own intermediates, computed by the reference
implementation in :mod:`tools.oracle.mtp_ref` (which is built on upstream's
modules), for the MTP's rows ``0 .. seq_len-1``:

* row ``p`` fuses the trunk's hidden state at position ``p`` with the
  embedding of the token at position ``p + 1`` — the "one position ahead"
  shift — so the input tokens are ``x_1 .. x_{T-1}`` followed by the token
  the trunk samples at position ``T``.

The discrete decisions (the router's top-k and the indexer's selection) are
dumped too, so the engine can replay them and be compared exactly.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import torch
from safetensors.torch import save_file

from tools.oracle.dump import load_model, make_input_ids


def _mtp_weights(model_dir: str) -> dict[str, torch.Tensor]:
    """Read the checkpoint's `mtp.*` tensors (transformers drops them)."""
    from safetensors import safe_open

    weights: dict[str, torch.Tensor] = {}
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    files: list[str] = []
    if os.path.exists(index_path):
        with open(index_path) as fh:
            index = json.load(fh)
        wanted = {n for n in index["weight_map"] if n.startswith("mtp.")}
        files = sorted({index["weight_map"][n] for n in wanted})
    else:
        files = ["model.safetensors"]
    for name in files:
        path = os.path.join(model_dir, name)
        if not os.path.exists(path):
            continue
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                if key.startswith("mtp."):
                    weights[key] = f.get_tensor(key)
    if not weights:
        raise SystemExit(f"no mtp.* tensors in {model_dir}")
    return weights


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="checkpoint directory")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--seq-len", type=int, default=48)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    from transformers import DynamicCache

    from tools.oracle.mtp_ref import build_mtp_head

    os.makedirs(args.out, exist_ok=True)
    model = load_model(args.model, dtype=args.dtype, compute_device=args.device)
    text = model.model.language_model
    tc = text.config

    vocab = tc.vocab_size
    eos = tc.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    ids = make_input_ids(vocab, args.seq_len, args.seed, eos).to(args.device)
    t = ids.shape[1]

    # the trunk's pre-final-mixer hc-wide state (the decoder layers' output)
    captured: dict[str, torch.Tensor] = {}

    def hook(_mod, _inp, out):
        captured["hidden"] = out.detach()

    handle = text.layers[-1].register_forward_hook(hook)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
    handle.remove()
    hidden = captured["hidden"]
    assert hidden.shape[-1] == tc.hc_count * tc.hidden_size, hidden.shape

    # the "one position ahead" shift: row p uses the token at position p+1
    with torch.no_grad():
        next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
    shift = torch.cat([ids[:, 1:], next_token], dim=1)

    # the head runs on its own one-layer cache
    head_cfg = copy.deepcopy(tc)
    head_cfg.num_hidden_layers = 1
    # The checkpoint's own MTP layer type.  `Qwen4MoeTextConfig.__init__`
    # normalises `"full_attention"` to `"indexed_attention"` for both
    # `layer_types` and `mtp_layer_types`, but assigning the attribute directly
    # on a deep copy skips that, and `DynamicCache` then builds a plain
    # `DynamicLayer` whose `get_compression_tail` raises.  So normalise here,
    # exactly as the config class does.
    mtp_cfg = getattr(tc, "mtp", None) or {}
    raw = list(mtp_cfg.get("layer_types") or ["indexed_attention"])
    head_cfg.layer_types = [
        "indexed_attention" if layer == "full_attention" else layer for layer in raw
    ]
    head_cfg.ple_layer_ids = []
    cache = DynamicCache(config=head_cfg)

    dtype = next(model.parameters()).dtype
    head = build_mtp_head(head_cfg, text.embed_tokens, _mtp_weights(args.model))
    head = head.to(device=args.device, dtype=dtype)
    head.eval()

    # the discrete decisions, for the engine to replay
    router: dict[str, torch.Tensor] = {}
    indexer: dict[str, torch.Tensor] = {}

    def router_hook(_mod, _inp, res):
        router["logits"], router["weights"], router["indices"] = (x.detach() for x in res)

    def indexer_hook(_mod, _inp, res):
        indexer["indices"] = res.detach()

    parts: dict[str, torch.Tensor] = {}

    def experts_hook(_mod, _inp, res):
        parts["experts"] = res.detach()

    def shared_hook(_mod, _inp, res):
        parts["shared_expert"] = res.detach()

    h1 = head.mlp.gate.register_forward_hook(router_hook)
    h2 = head.self_attn.indexer.register_forward_hook(indexer_hook)
    h3 = head.mlp.experts.register_forward_hook(experts_hook)
    h4 = head.mlp.shared_expert.register_forward_hook(shared_hook)

    position_ids = torch.arange(t, device=args.device).view(1, 1, -1)
    stages: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        sample, multi = head(shift, hidden, position_ids, cache, text.rotary_emb, stages)
        logits = model.lm_head(sample)
    h1.remove()
    h2.remove()
    h3.remove()
    h4.remove()

    tensors: dict[str, torch.Tensor] = {
        "input_ids": ids[0].cpu(),
        "mtp.shift_ids": shift[0].cpu(),
        "mtp.logits": logits[0].detach().float().cpu(),
        # the trunk's own logits, so the head's agreement with the trunk can
        # be measured offline: the head's row p predicts the token at p + 2,
        # the trunk's row p + 1 predicts the same token
        "trunk.logits": out.logits[0].detach().float().cpu(),
        "mtp.sample_hidden": sample[0].detach().float().cpu(),
        "mtp.multi_hidden": multi[0].detach().float().cpu(),
        "router.mtp.logits": router["logits"].detach().float().cpu(),
        "router.mtp.topk_weights": router["weights"].detach().float().cpu(),
        "router.mtp.topk_indices": router["indices"].detach().cpu(),
        "qsa.mtp.topk_indices": indexer["indices"][0].detach().cpu(),
        "moe.mtp.experts": parts["experts"].reshape(t, -1).detach().float().cpu(),
        "moe.mtp.shared_expert": parts["shared_expert"].reshape(t, -1).detach().float().cpu(),
    }
    # The head's own stage tensors.  Without these the check only sees the
    # head's two outputs, and a wrong `o_proj` or a wrong hyper-connection
    # inside the layer can hide inside the residual's 2% drift budget.
    for name, value in stages.items():
        tensors[f"mtp.{name}"] = value.reshape(t, -1).detach().float().cpu()
    # the fused input, for a stage-by-stage diff
    with torch.no_grad():
        fused = head.fuse(shift, hidden)
    tensors["mtp.fused"] = fused[0].detach().float().cpu()
    # the trunk's pre-final-mixer state the head consumed, so the engine can
    # be checked on the head's own arithmetic
    tensors["mtp.trunk_hidden"] = hidden[0].detach().float().cpu()
    # the fusion's stages, for a stage-by-stage diff
    with torch.no_grad():
        x = head.pre_fc_norm_embedding(head.embed_tokens(shift))
        sn = head.pre_fc_norm_hidden(hidden)
        z = head.fc_embedding(x)
        f = head.fc_hidden(sn.reshape(t, head.config.hc_count, head.config.hidden_size))
    tensors["mtp.emb_raw"] = head.embed_tokens(shift)[0].detach().float().cpu()
    tensors["mtp.w_emb"] = head.pre_fc_norm_embedding.weight.detach().float().cpu()
    tensors["mtp.normed_emb"] = x[0].detach().float().cpu()
    tensors["mtp.normed_hidden"] = sn[0].detach().float().cpu()
    tensors["mtp.z"] = z[0].detach().float().cpu()
    tensors["mtp.f"] = f.reshape(t, -1).detach().float().cpu()

    path = os.path.join(args.out, "mtp.safetensors")
    save_file(tensors, path)
    with open(os.path.join(args.out, "mtp.json"), "w") as fh:
        json.dump({k: list(v.shape) for k, v in tensors.items()}, fh, indent=2)
    print(f"[mtp_dump] wrote {len(tensors)} tensors to {path}")
    for k, v in tensors.items():
        print(f"  {k:<28} {tuple(v.shape)} {v.dtype}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
