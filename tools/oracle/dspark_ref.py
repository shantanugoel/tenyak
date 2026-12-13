"""Standalone PyTorch reference oracle for Inkling-2-Mini DSpark MTP drafter.

Implements the exact math of SGLang's ``Inkling2ForConditionalGenerationMTP``
(``sglang/inkling2_mtp.py`` + ``sglang/kernels_spec/inkling2_mtp.py``) with
zero dependency on ``sglang``.

Usage::

    refdata/venv-oracle/bin/python tools/oracle/dspark_ref.py \
        --model tools/oracle/tiny-inkling2 \
        --golden <inkling2_dump fp32-w4a4 output> \
        --out tools/oracle/goldens/tiny-dspark \
        --device cpu

    ./tools/gpu refdata/venv-oracle/bin/python tools/oracle/dspark_ref.py \
        --model models/inkling-2-mini \
        --golden refdata/oracle/inkling2/real-fp32-w4a4 \
        --out refdata/oracle/inkling2/dspark-real \
        --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file


def _default_device(model_dir: str) -> str:
    with open(os.path.join(model_dir, "config.json")) as fh:
        cfg = json.load(fh)
    tc = cfg.get("text_config", cfg)
    if tc.get("num_hidden_layers", 24) <= 8 or "tiny" in os.path.basename(os.path.abspath(model_dir)).lower():
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


class _CheckpointReader:
    """Lazy reader for target model safetensors (single or sharded)."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self._handles: dict[str, Any] = {}
        index_path = os.path.join(model_dir, "model.safetensors.index.json")
        single_path = os.path.join(model_dir, "model.safetensors")
        if os.path.exists(index_path):
            with open(index_path) as fh:
                self._weight_map = json.load(fh)["weight_map"]
        elif os.path.exists(single_path):
            self._weight_map = {k: "model.safetensors" for k in self._open(single_path).keys()}
        else:
            raise FileNotFoundError(f"No model.safetensors(.index.json) in {model_dir}")

    def _open(self, path: str):
        if path not in self._handles:
            self._handles[path] = safe_open(path, framework="pt", device="cpu")
        return self._handles[path]

    def get(self, key: str, device: torch.device) -> torch.Tensor:
        shard = self._weight_map[key]
        return self._open(os.path.join(self.model_dir, shard)).get_tensor(key).to(device)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * weight.float()).to(x.dtype)


def mix_rmsnorm(
    taps: torch.Tensor, alpha: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """Exact match to ``sglang/kernels_spec/inkling2_mtp.py:mix_rmsnorm``."""
    # taps: [rows, ntaps, H] bf16, alpha: [ntaps] bf16, weight: [H] bf16
    mixed = torch.zeros((taps.shape[0], taps.shape[2]), dtype=torch.float32, device=taps.device)
    for t in range(taps.shape[1]):
        mixed = mixed + taps[:, t, :].float() * alpha[t].float()
    inv = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (mixed * inv * weight.float()).to(taps.dtype)


def rope_neox(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """Full-head NeoX RoPE matching ``tenyak_dflash.cu`` / SGLang ``RotaryEmbedding``."""
    hd = x.shape[-1]
    half = hd // 2
    idx = torch.arange(0, hd, 2, dtype=torch.float32, device=x.device)
    inv_freq = 1.0 / torch.pow(torch.tensor(theta, dtype=torch.float32, device=x.device), idx / hd)
    ang = positions.float()[:, None] * inv_freq[None, :]
    cos = torch.cos(ang)[:, None, :]
    sin = torch.sin(ang)[:, None, :]
    x1 = x[..., :half].float()
    x2 = x[..., half:].float()
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat([out1, out2], dim=-1).to(x.dtype)


def load_mtp_weights(model_dir: str, device: torch.device) -> dict[str, torch.Tensor]:
    mtp_path = os.path.join(model_dir, "mtp.safetensors")
    if not os.path.exists(mtp_path):
        raise FileNotFoundError(f"Missing {mtp_path}")
    weights: dict[str, torch.Tensor] = {}
    with safe_open(mtp_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if t.dtype != torch.bfloat16:
                raise ValueError(f"{k}: expected bfloat16, got {t.dtype}")
            weights[k] = t.to(device)
    return weights


def _loop_pass_boundaries(tc: dict[str, Any]) -> set[int]:
    lc = tc.get("loop_config") or {}
    core_start = int(lc.get("core_start", tc.get("loop_layer_index_start", 0)))
    core_end = int(lc.get("core_end", tc.get("loop_layer_index_end", 0)))
    num_passes = int(lc.get("num_passes", tc.get("loop_num_passes", 1)))
    core_len = max(0, core_end - core_start)
    if num_passes <= 1 or core_len == 0:
        return set()
    return {core_start + p * core_len for p in range(1, num_passes)}


def load_taps_from_golden(
    golden_dir: str,
    target_layer_ids: list[int],
    total_visits: int,
    device: torch.device,
    loop_boundaries: set[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Load input_ids, taps [S, ntaps, H] bf16, anchor_token, anchor_pos from inkling2_dump."""
    fwd_path = os.path.join(golden_dir, "forward.safetensors")
    with safe_open(fwd_path, framework="pt", device="cpu") as f:
        input_ids = f.get_tensor("input_ids")  # [1, S]
        logits = f.get_tensor("logits")  # [1, S, V_unpad]
        tap_list: list[torch.Tensor] = []
        for tid in target_layer_ids:
            if tid == total_visits:
                t = f.get_tensor("final_norm")[0].to(torch.bfloat16)
            else:
                if tid <= 0 or (loop_boundaries and tid in loop_boundaries):
                    raise ValueError(
                        f"target_layer_id {tid} cannot be read via v{{tid-1}}.layer_out in "
                        f"{fwd_path} (must be > 0 and not on a loop pass >= 1 core_start "
                        f"boundary); re-run with --from-model"
                    )
                key = f"v{tid - 1}.layer_out"
                if key not in f.keys():
                    raise KeyError(f"{key} not found in {fwd_path}")
                t = f.get_tensor(key)[0].to(torch.bfloat16)
            tap_list.append(t)
    taps = torch.stack(tap_list, dim=1).to(device)  # [S, ntaps, H]
    anchor_token = int(logits[0, -1].argmax().item())
    anchor_pos = int(input_ids.shape[1])
    return input_ids.to(device), taps, anchor_token, anchor_pos


def capture_from_model(
    model_dir: str,
    input_ids: torch.Tensor,
    target_layer_ids: list[int],
    total_visits: int,
    device: torch.device,
) -> tuple[torch.Tensor, int, int]:
    """Run HF Inkling2LoopForConditionalGeneration with hooks to capture state.partial before target_layer_ids."""
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopForConditionalGeneration,
    )

    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_kernels=False,
        attn_implementation="eager",
    )
    model.eval().to(device)

    lm = model.model.language_model
    captured_inputs: dict[int, torch.Tensor] = {}
    visit_counter = [0]
    handles = []

    def make_pre_hook():
        def pre_hook(_mod, args):
            v = visit_counter[0]
            visit_counter[0] += 1
            if v in target_layer_ids[:-1]:
                captured_inputs[v] = args[0][0].detach().to(torch.bfloat16).clone()

        return pre_hook

    for layer in lm.layers:
        handles.append(layer.register_forward_pre_hook(make_pre_hook()))

    final_norm_out: list[torch.Tensor] = []

    def norm_hook(_mod, _args, output):
        final_norm_out.append(output[0].detach().to(torch.bfloat16).clone())

    handles.append(lm.norm.register_forward_hook(norm_hook))

    with torch.no_grad():
        outputs = model(input_ids=input_ids.to(device), use_cache=False)

    for h in handles:
        h.remove()

    assert visit_counter[0] == total_visits, f"expected {total_visits} visits, got {visit_counter[0]}"
    assert len(final_norm_out) == 1
    tap_list = []
    for tid in target_layer_ids:
        if tid == total_visits:
            tap_list.append(final_norm_out[0])
        else:
            tap_list.append(captured_inputs[tid])
    taps = torch.stack(tap_list, dim=1)
    anchor_token = int(outputs.logits[0, -1].argmax().item())
    anchor_pos = int(input_ids.shape[1])
    return taps, anchor_token, anchor_pos


def total_visits_from_cfg(tc: dict[str, Any]) -> int:
    num_layers = int(tc["num_hidden_layers"])
    lc = tc.get("loop_config") or {}
    core_start = int(lc.get("core_start", tc.get("loop_layer_index_start", 0)))
    core_end = int(lc.get("core_end", tc.get("loop_layer_index_end", 0)))
    num_passes = int(lc.get("num_passes", tc.get("loop_num_passes", 1)))
    return num_layers + max(0, num_passes - 1) * max(0, core_end - core_start)


def run_dspark_ref(
    *,
    model_dir: str,
    taps: torch.Tensor,
    anchor_token: int,
    anchor_pos: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    with open(os.path.join(model_dir, "config.json")) as fh:
        cfg = json.load(fh)
    tc = cfg.get("text_config", cfg)
    mc = cfg["mtp_config"]

    h = int(mc["hidden_size"])
    nl = int(mc["num_hidden_layers"])
    nq = int(mc["num_attention_heads"])
    nkv = int(mc["num_key_value_heads"])
    hd = int(mc["head_dim"])
    eps = float(mc.get("rms_norm_eps", 1e-6))
    theta = float(mc.get("rope_theta", 1_000_000.0))
    local_ids = set(int(i) for i in mc.get("local_layer_ids", []))
    window = int(mc.get("sliding_window_size", 1024))
    block_size = int(mc["block_size"])
    gamma = block_size - 1
    rank = int(mc["markov_rank"])
    vocab_unpadded = int(tc.get("unpadded_vocab_size", tc["vocab_size"]))
    softcap = float(tc.get("final_logit_softcapping", 30.0))

    reader = _CheckpointReader(model_dir)
    embed = reader.get("model.llm.embed.weight", device).to(torch.bfloat16)
    embed_norm_w = reader.get("model.llm.embed_norm.weight", device).to(torch.bfloat16)
    unembed = reader.get("model.llm.unembed.weight", device).to(torch.bfloat16)

    mtp = load_mtp_weights(model_dir, device)
    alpha = torch.softmax(mtp["fuse_weight"].float(), dim=-1).to(torch.bfloat16)

    # Pre-fold in FP64 -> BF16
    hidden_out_w = mtp["markov_head.hidden_out.weight"]
    hidden_out_b = mtp["markov_head.hidden_out.bias"]
    proj_f64 = hidden_out_w.double()
    bias_f64 = hidden_out_b.double()
    fold_weight = torch.empty((vocab_unpadded, rank), dtype=torch.bfloat16, device=device)
    fold_bias = torch.empty((vocab_unpadded,), dtype=torch.bfloat16, device=device)
    for start in range(0, vocab_unpadded, 4096):
        end = min(start + 4096, vocab_unpadded)
        head_f64 = unembed[start:end].double()
        fold_weight[start:end].copy_((head_f64 @ proj_f64).to(torch.bfloat16))
        fold_bias[start:end].copy_((head_f64 @ bias_f64).to(torch.bfloat16))

    seq_len = taps.shape[0]
    ctx_pos = torch.arange(seq_len, dtype=torch.long, device=device)
    k_ctx_cache: list[torch.Tensor] = []
    v_ctx_cache: list[torch.Tensor] = []
    for l in range(nl):
        p = f"layers.{l}"
        ctx = mix_rmsnorm(taps, alpha[l], mtp[f"{p}.dflare_norm.weight"], eps)
        kc = F.linear(ctx, mtp[f"{p}.self_attn.k_proj_ctx.weight"]).view(seq_len, nkv, hd)
        vc = F.linear(ctx, mtp[f"{p}.self_attn.v_proj_ctx.weight"]).view(seq_len, nkv, hd)
        kc = rmsnorm(kc, mtp[f"{p}.self_attn.k_norm_ctx.weight"], eps)
        kc = rope_neox(kc, ctx_pos, theta)
        k_ctx_cache.append(kc)
        v_ctx_cache.append(vc)

    f_rnn = mix_rmsnorm(taps[-1:], alpha[nl], mtp["markov_head.dflare_norm.weight"], eps)  # [1, H]

    # Block embeddings
    anchor_emb = rmsnorm(embed[anchor_token : anchor_token + 1], embed_norm_w, eps)
    mask_rows = mtp["mask_embed"][None, :].expand(block_size - 1, -1)
    hidden = torch.cat([anchor_emb, mask_rows], dim=0)  # [block_size, H]
    blk_pos = torch.arange(anchor_pos, anchor_pos + block_size, dtype=torch.long, device=device)
    group = nq // nkv
    scale = 1.0 / math.sqrt(hd)

    for l in range(nl):
        p = f"layers.{l}"
        h_norm = rmsnorm(hidden, mtp[f"{p}.input_layernorm.weight"], eps)
        q = F.linear(h_norm, mtp[f"{p}.self_attn.q_proj.weight"]).view(block_size, nq, hd)
        k = F.linear(h_norm, mtp[f"{p}.self_attn.k_proj.weight"]).view(block_size, nkv, hd)
        v = F.linear(h_norm, mtp[f"{p}.self_attn.v_proj.weight"]).view(block_size, nkv, hd)
        q = rope_neox(rmsnorm(q, mtp[f"{p}.self_attn.q_norm.weight"], eps), blk_pos, theta)
        k = rope_neox(rmsnorm(k, mtp[f"{p}.self_attn.k_norm.weight"], eps), blk_pos, theta)

        lo = max(0, anchor_pos - window + 1) if l in local_ids else 0
        k_all = torch.cat([k_ctx_cache[l][lo:anchor_pos], k], dim=0)  # [nkey, nkv, hd]
        v_all = torch.cat([v_ctx_cache[l][lo:anchor_pos], v], dim=0)
        k_rep = k_all.repeat_interleave(group, dim=1)  # [nkey, nq, hd]
        v_rep = v_all.repeat_interleave(group, dim=1)

        scores = torch.matmul(q.float().transpose(0, 1), k_rep.float().permute(1, 2, 0)) * scale
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v_rep.float().transpose(0, 1))
        attn_out = attn_out.transpose(0, 1).contiguous().view(block_size, nq * hd).to(torch.bfloat16)
        hidden = (hidden.float() + F.linear(attn_out, mtp[f"{p}.self_attn.o_proj.weight"]).float()).to(
            torch.bfloat16
        )

        h_norm = rmsnorm(hidden, mtp[f"{p}.post_attention_layernorm.weight"], eps)
        gate = F.linear(h_norm, mtp[f"{p}.mlp.gate_proj.weight"])
        up = F.linear(h_norm, mtp[f"{p}.mlp.up_proj.weight"])
        act = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
        mlp_out = F.linear(act, mtp[f"{p}.mlp.down_proj.weight"])
        hidden = (hidden.float() + mlp_out.float()).to(torch.bfloat16)

    hidden = rmsnorm(hidden, mtp["norm.weight"], eps)
    draft_hidden = hidden[1:]  # [gamma, H]
    base_logits = F.linear(draft_hidden, unembed[:vocab_unpadded])  # [gamma, V_unpad] bf16

    # Markov RNN loop
    markov_w1 = mtp["markov_head.markov_w1.weight"]
    rnn_proj_w = mtp["markov_head.rnn_proj.weight"]
    rnn_proj_b = mtp["markov_head.rnn_proj.bias"]

    state = torch.zeros((1, rank), dtype=torch.bfloat16, device=device)
    prev_tok = anchor_token
    draft_tokens: list[int] = []
    step_logits_list: list[torch.Tensor] = []

    for s in range(gamma):
        w1_prev = markov_w1[prev_tok : prev_tok + 1]
        inputs = torch.cat([state, w1_prev, draft_hidden[s : s + 1], f_rnn], dim=-1)
        proj = F.linear(inputs, rnn_proj_w, rnn_proj_b)
        gate_raw, cand_raw, out_raw = proj.split(rank, dim=-1)

        gate = torch.sigmoid(gate_raw.float()).to(torch.bfloat16)
        one_minus = (1.0 - gate.float()).to(torch.bfloat16)
        cand = torch.tanh(cand_raw.float()).to(torch.bfloat16)
        kept = (gate.float() * state.float()).to(torch.bfloat16)
        blend = (one_minus.float() * cand.float()).to(torch.bfloat16)
        state = (kept.float() + blend.float()).to(torch.bfloat16)
        latent = torch.tanh(out_raw.float()).to(torch.bfloat16)

        bias = fold_bias.float() + (latent.float() @ fold_weight.float().T).squeeze(0)
        raw_logits = base_logits[s].float() + bias
        tok = int(raw_logits.argmax().item())
        capped = softcap * torch.tanh(raw_logits / softcap) if softcap > 0 else raw_logits
        draft_tokens.append(tok)
        step_logits_list.append(capped)
        prev_tok = tok

    return {
        "taps": taps.float().cpu(),
        "f_rnn": f_rnn.float().cpu(),
        "draft_hidden": draft_hidden.float().cpu(),
        "base_logits": base_logits.float().cpu(),
        "step_logits": torch.stack(step_logits_list, dim=0).float().cpu(),
        "draft_tokens": torch.tensor(draft_tokens, dtype=torch.int64),
    }


def _try_decode_tokens(model_dir: str, tokens: list[int]) -> list[str] | None:
    tok_path = os.path.join(model_dir, "tokenizer.json")
    if not os.path.exists(tok_path):
        return None
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(tok_path)
        return [tok.decode([t]) for t in tokens]
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="checkpoint directory")
    parser.add_argument("--golden", default=None, help="inkling2_dump output directory")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--device", default=None, choices=["cpu", "cuda"])
    parser.add_argument(
        "--from-model",
        action="store_true",
        help="run target HF model with hooks to capture state.partial (and verify golden if given)",
    )
    parser.add_argument("--ids", default=None, help="comma-separated ids when --golden omitted")
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    if args.golden is None and not args.from_model:
        parser.error("either --golden or --from-model must be provided")

    device = torch.device(args.device or _default_device(args.model))
    os.makedirs(args.out, exist_ok=True)

    with open(os.path.join(args.model, "config.json")) as fh:
        cfg = json.load(fh)
    tc = cfg.get("text_config", cfg)
    mc = cfg["mtp_config"]
    target_layer_ids = [int(i) for i in mc["target_layer_ids"]]
    total_visits = total_visits_from_cfg(tc)

    if args.golden is not None:
        loop_boundaries = _loop_pass_boundaries(tc)
        input_ids, taps, anchor_token, anchor_pos = load_taps_from_golden(
            args.golden,
            target_layer_ids,
            total_visits,
            device,
            loop_boundaries=loop_boundaries,
        )
        if args.from_model:
            taps_m, anchor_m, pos_m = capture_from_model(
                args.model, input_ids, target_layer_ids, total_visits, device
            )
            diff = (taps.float() - taps_m.float()).abs()
            max_diff = float(diff.max().item())
            print(
                f"[dspark_ref] --from-model check vs golden: max|taps diff|={max_diff:.3e}, "
                f"anchor={anchor_token} vs {anchor_m}, pos={anchor_pos} vs {pos_m}",
                flush=True,
            )
            assert anchor_m == anchor_token and pos_m == anchor_pos
            assert max_diff < 1e-2, f"taps mismatch: {max_diff}"
    else:
        if args.ids is not None:
            ids = [int(x.strip()) for x in args.ids.split(",") if x.strip()]
        else:
            vocab_limit = int(tc.get("unpadded_vocab_size", tc["vocab_size"]))
            g = torch.Generator().manual_seed(args.seed)
            ids = torch.randint(0, vocab_limit, (args.seq_len,), generator=g, dtype=torch.long).tolist()
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        taps, anchor_token, anchor_pos = capture_from_model(
            args.model, input_ids, target_layer_ids, total_visits, device
        )

    res = run_dspark_ref(
        model_dir=args.model,
        taps=taps,
        anchor_token=anchor_token,
        anchor_pos=anchor_pos,
        device=device,
    )

    tensors = {
        "input_ids": input_ids.to(torch.int64).cpu(),
        "taps": res["taps"],
        "anchor_token": torch.tensor([anchor_token], dtype=torch.int64),
        "anchor_pos": torch.tensor([anchor_pos], dtype=torch.int64),
        "f_rnn": res["f_rnn"],
        "draft_hidden": res["draft_hidden"],
        "base_logits": res["base_logits"],
        "step_logits": res["step_logits"],
        "draft_tokens": res["draft_tokens"],
    }
    for name, t in tensors.items():
        if t.is_floating_point() and not torch.isfinite(t).all():
            raise RuntimeError(f"Non-finite values in {name}")

    sf_path = os.path.join(args.out, "dspark_ref.safetensors")
    save_file(tensors, sf_path)

    draft_list = res["draft_tokens"].tolist()
    decoded_pieces = _try_decode_tokens(args.model, [anchor_token, *draft_list])
    summary = {
        "model_dir": os.path.abspath(args.model),
        "golden_dir": os.path.abspath(args.golden) if args.golden else None,
        "device": str(device),
        "target_layer_ids": target_layer_ids,
        "total_visits": total_visits,
        "input_ids": input_ids[0].tolist(),
        "anchor_token": anchor_token,
        "anchor_pos": anchor_pos,
        "draft_tokens": draft_list,
        "decoded_anchor": decoded_pieces[0] if decoded_pieces else None,
        "decoded_draft": decoded_pieces[1:] if decoded_pieces else None,
        "tensors": {
            k: {"dtype": str(v.dtype).replace("torch.", ""), "shape": list(v.shape)}
            for k, v in tensors.items()
        },
    }
    json_path = os.path.join(args.out, "dspark_ref.json")
    with open(json_path, "w") as fh:
        json.dump(summary, fh, indent=2)

    print(
        f"[dspark_ref] wrote {sf_path} and {json_path} "
        f"(anchor={anchor_token}@{anchor_pos}, draft_tokens={draft_list})",
        flush=True,
    )
    if decoded_pieces is not None:
        print(
            f"[dspark_ref] decoded: anchor={decoded_pieces[0]!r}, "
            f"draft={decoded_pieces[1:]!r} -> {''.join(decoded_pieces[1:])!r}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
