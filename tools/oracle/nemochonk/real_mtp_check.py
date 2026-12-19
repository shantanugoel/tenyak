#!/usr/bin/env python3
"""CPU-only check of the real NemoChonk MTP tensors against the oracle loader.

Validates the published checkpoint's `mtp_*` tensor names, shapes, dtypes and
scale encodings against the layout expected by the NemoChonk oracle (the same
layout the tiny checkpoint has), and reports checkpoint/served bytes per format
and per draft step.

Usage::

    refdata/venv-oracle/bin/python -P tools/oracle/nemochonk/real_mtp_check.py \
        --model models/nemochonk-nano-95b-a7b \
        --tiny refdata/nemochonk/tiny-mtp
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass

import torch
from safetensors import safe_open


@dataclass(frozen=True)
class MtpSpec:
    dtype: torch.dtype
    shape: tuple[int, ...]
    role: str


def expected_mtp_specs(params: dict) -> dict[str, MtpSpec]:
    """Names, shapes and dtypes the oracle loader expects for an MTP head."""
    h = int(params["dim"])
    n_heads = int(params["n_heads"])
    head_dim = int(params["head_dim"])
    n_kv_heads = int(params["n_kv_heads"])
    moe = params["moe"]
    num_experts = int(moe["num_experts"])
    inter = int(moe["expert_hidden_dim"])
    latent = int(moe["expert_latent_dim"])
    assert int(moe.get("num_shared_experts", 1)) == 1
    mtp = params["mtp"]
    assert int(mtp["n_layers"]) == 1
    dsa = mtp["dsa"]
    idx_heads = int(dsa["n_heads"])
    idx_dim = int(dsa["head_dim"])
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    idx_q_dim = idx_heads * idx_dim

    specs: dict[str, MtpSpec] = {}

    def bf16(name: str, shape: tuple[int, ...], role: str = "bf16") -> None:
        specs[name] = MtpSpec(torch.bfloat16, shape, role)

    def f32(name: str, shape: tuple[int, ...], role: str = "f32") -> None:
        specs[name] = MtpSpec(torch.float32, shape, role)

    def fp8_pair(prefix: str, out_dim: int, in_dim: int, role: str = "mxfp8_weight") -> None:
        assert in_dim % 32 == 0, (prefix, in_dim)
        bf16(prefix + ".weight", (out_dim, in_dim), role)
        f32(prefix + ".qscale_weight", (out_dim, in_dim // 32), "qscale")

    bf16("mtp_norm_e.weight", (h,), "norm")
    bf16("mtp_norm_h.weight", (h,), "norm")
    bf16("mtp_norm.weight", (h,), "norm")
    fp8_pair("mtp_linear", h, 2 * h)

    layer = "mtp_layers.0."
    bf16(layer + "attention_norm.weight", (h,), "norm")
    bf16(layer + "ffn_norm.weight", (h,), "norm")
    bf16(layer + "shortcut_moe_pre_norm.weight", (h,), "norm")
    fp8_pair(layer + "attention.wq", q_dim, h)
    fp8_pair(layer + "attention.wk", kv_dim, h)
    fp8_pair(layer + "attention.wv", kv_dim, h)
    fp8_pair(layer + "attention.wo", h, q_dim)

    ip = layer + "attention.indexer."
    bf16(ip + "q_input_norm.weight", (h,), "norm")
    bf16(ip + "q_input_norm.bias", (h,), "bias")
    bf16(ip + "k_norm.weight", (idx_dim,), "norm")
    bf16(ip + "k_norm.bias", (idx_dim,), "bias")
    bf16(ip + "wk.weight", (idx_dim, h), "indexer_bf16")
    bf16(ip + "weights_proj.weight", (idx_heads, h), "indexer_bf16")
    fp8_pair(ip + "wq_b", idx_q_dim, h)

    bf16(layer + "gate.weight", (num_experts, h), "router_gate")
    f32(layer + "router_biases", (num_experts,), "router_bias")
    bf16(layer + "routed_expert_down_proj.weight", (latent, h), "latent_down")
    bf16(layer + "routed_expert_norm.weight", (latent,), "norm")
    bf16(layer + "routed_expert_up_proj.weight", (h, latent), "latent_up")
    fp8_pair(layer + "shared_experts.w1", inter, h)
    fp8_pair(layer + "shared_experts.w2", h, inter)

    assert latent % 32 == 0 and inter % 32 == 0
    for e in range(num_experts):
        ep = layer + f"experts.{e}."
        specs[ep + "w1.weight"] = MtpSpec(torch.uint8, (inter, latent // 2), "expert_packed")
        specs[ep + "w1.weight_scale"] = MtpSpec(
            torch.uint8, (inter, latent // 32), "expert_scale"
        )
        specs[ep + "w2.weight"] = MtpSpec(
            torch.uint8, (latent, inter // 2), "expert_packed"
        )
        specs[ep + "w2.weight_scale"] = MtpSpec(
            torch.uint8, (latent, inter // 32), "expert_scale"
        )
    return specs


def check_payload(name: str, spec: MtpSpec, tensor: torch.Tensor) -> dict:
    info: dict = {}
    if spec.role == "qscale":
        bits = tensor.contiguous().view(torch.int32)
        bad = int(((bits & 0x807FFFFF) != 0).sum().item())
        exp = (bits >> 23) & 0xFF
        emin, emax = int(exp.min().item()), int(exp.max().item())
        assert bad == 0, f"{name}: {bad} non-power-of-two scales"
        assert emin >= 1 and emax <= 254, (name, emin, emax)
        info["qscale_count"] = tensor.numel()
        info["qscale_exp"] = (emin, emax)
        info["qscale_min_max"] = (float(tensor.min()), float(tensor.max()))
    elif spec.role == "router_bias":
        f = tensor.float()
        assert bool(torch.isfinite(f).all()), name
        info["min_max"] = (float(f.min()), float(f.max()))
    elif spec.role == "expert_scale":
        mn, mx = int(tensor.min().item()), int(tensor.max().item())
        zeros = int((tensor == 0).sum().item())
        assert mx <= 254, (name, mx)
        info["min_max"] = (mn, mx)
        info["zeros"] = zeros
    elif spec.role == "expert_packed":
        assert bool(torch.any(tensor)), f"{name}: all-zero packed weights"
    elif spec.dtype == torch.bfloat16 and tensor.numel() <= 20_000_000:
        f = tensor.float()
        assert bool(torch.isfinite(f).all()), name
        info["min_max"] = (float(f.min()), float(f.max()))
    elif spec.dtype == torch.float32:
        assert bool(torch.isfinite(tensor).all()), name
    return info


def validate_checkpoint(
    ckpt_dir: str,
    label: str,
    *,
    verbose: bool = True,
) -> dict:
    with open(os.path.join(ckpt_dir, "params.json")) as fh:
        params = json.load(fh)
    specs = expected_mtp_specs(params)
    index_path = os.path.join(ckpt_dir, "consolidated.safetensors.index.json")
    with open(index_path) as fh:
        index = json.load(fh)
    weight_map = index["weight_map"]
    actual = {k for k in weight_map if k.startswith("mtp_")}
    expected = set(specs)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    assert not missing and not extra, (label, "missing", missing[:8], "extra", extra[:8])

    files = sorted({weight_map[k] for k in actual})
    handles = {f: safe_open(os.path.join(ckpt_dir, f), "pt") for f in files}
    try:
        bytes_by_role: dict[str, int] = {}
        bytes_by_dtype: dict[str, int] = {}
        qscale_exp = [999, 0]
        qscale_count = 0
        ex_scale_min, ex_scale_max, ex_scale_zeros, ex_scale_count = 999, -1, 0, 0
        roles_count: dict[str, int] = {}
        for name in sorted(expected):
            spec = specs[name]
            t = handles[weight_map[name]].get_tensor(name)
            if t.dtype != spec.dtype or tuple(t.shape) != spec.shape:
                raise AssertionError(
                    f"{label}:{name}: got {t.dtype}{tuple(t.shape)}, "
                    f"expected {spec.dtype}{spec.shape}"
                )
            info = check_payload(name, spec, t)
            nbytes = t.numel() * t.element_size()
            bytes_by_role[spec.role] = bytes_by_role.get(spec.role, 0) + nbytes
            dname = str(t.dtype).removeprefix("torch.")
            bytes_by_dtype[dname] = bytes_by_dtype.get(dname, 0) + nbytes
            roles_count[spec.role] = roles_count.get(spec.role, 0) + 1
            if spec.role == "qscale":
                qscale_count += info["qscale_count"]
                qscale_exp[0] = min(qscale_exp[0], info["qscale_exp"][0])
                qscale_exp[1] = max(qscale_exp[1], info["qscale_exp"][1])
            if spec.role == "expert_scale":
                ex_scale_min = min(ex_scale_min, info["min_max"][0])
                ex_scale_max = max(ex_scale_max, info["min_max"][1])
                ex_scale_zeros += info["zeros"]
                ex_scale_count += t.numel()
            num_experts = int(params["moe"]["num_experts"])
            sample_experts = (0, num_experts // 2, num_experts - 1)
            show_expert = ".experts." in name and any(
                f".experts.{e}." in name for e in sample_experts
            )
            if verbose and (".experts." not in name or show_expert):
                extra = ""
                if spec.role == "qscale":
                    extra = f" scale_exp={info['qscale_exp']} qscale_bits_pow2=ok"
                elif spec.role == "expert_scale":
                    extra = f" scale_minmax={info['min_max']} zeros={info['zeros']}"
                elif spec.role == "router_bias":
                    extra = f" min_max={info['min_max']}"
                print(
                    f"[{label}] {name:58s} {str(t.dtype).removeprefix('torch.'):8s} "
                    f"{str(tuple(t.shape)):18s} role={spec.role}{extra}"
                )
        print(
            f"[{label}] names={len(actual)} expected={len(expected)} "
            f"roles={dict(sorted(roles_count.items()))}"
        )
        print(
            f"[{label}] qscale tensors checked: count={qscale_count} "
            f"all positive powers of two in E8M0 range; exp range={qscale_exp}"
        )
        print(
            f"[{label}] expert scales checked: count={ex_scale_count} "
            f"min={ex_scale_min} max={ex_scale_max} zeros={ex_scale_zeros} (<=254 ok)"
        )
        return {
            "params": params,
            "bytes_by_role": bytes_by_role,
            "bytes_by_dtype": bytes_by_dtype,
            "num_names": len(actual),
        }
    finally:
        for f in handles.values():
            f.__exit__(None, None, None)


def report_real_bytes(result: dict) -> None:
    params = result["params"]
    h = int(params["dim"])
    moe = params["moe"]
    num_experts = int(moe["num_experts"])
    inter = int(moe["expert_hidden_dim"])
    latent = int(moe["expert_latent_dim"])
    topk = int(moe["num_experts_per_tok"])
    dsa = params["mtp"]["dsa"]
    topk_index = int(dsa["topk"])

    print("\n== bytes per format ==")
    print("element formats: BF16=2 B/elem, F32=4 B/elem, FP8 e4m3=1 B/elem,")
    print("  MXFP4 packed E2M1=0.5 B/elem + 1 B E8M0 scale per 32 elems = 0.53125 B/weight")
    print("  served MXFP8 weight=1 B FP8 + 1 B E8M0 scale per 32 = 1.03125 B/weight")
    print("KV row formats: fp8_ds_mla=528 B/token (K 256 fp8 + V 256 fp8 + 4 F32 scales),")
    print("  bfloat16=1024 B/token (K 256 bf16 + V 256 bf16)")
    print("Indexer row formats: fp8=132 B/token (128 fp8 + 1 F32 scale), bf16=256 B/token")
    print("\nreal MTP checkpoint bytes by dtype:")
    for k, v in sorted(result["bytes_by_dtype"].items()):
        print(f"  {k:8s} {v:12d} B ({v / 1024**2:.2f} MiB)")
    print(f"  total    {sum(result['bytes_by_dtype'].values()):12d} B "
          f"({sum(result['bytes_by_dtype'].values()) / 1024**3:.3f} GiB)")
    print("real MTP checkpoint bytes by role:")
    for k, v in sorted(result["bytes_by_role"].items()):
        print(f"  {k:16s} {v:12d} B ({v / 1024**2:.2f} MiB)")

    # Served format bytes for one draft step (all MTP layer weights read once;
    # the top-k routed experts are active; other 502 experts are not read).
    def mxfp8_bytes(numel: int) -> int:
        return numel + numel // 32

    q_dim = int(params["n_heads"]) * int(params["head_dim"])
    kv_dim = int(params["n_kv_heads"]) * int(params["head_dim"])
    idx_heads = int(dsa["n_heads"])
    idx_dim = int(dsa["head_dim"])
    idx_q_dim = idx_heads * idx_dim
    blocks = {
        "mtp_linear (MXFP8)": mxfp8_bytes(h * 2 * h),
        "attention wq/wk/wv/wo (MXFP8)": (
            mxfp8_bytes(q_dim * h)
            + mxfp8_bytes(kv_dim * h)
            + mxfp8_bytes(kv_dim * h)
            + mxfp8_bytes(h * q_dim)
        ),
        "indexer wq_b (MXFP8)": mxfp8_bytes(idx_q_dim * h),
        "indexer wk+weights_proj (BF16)": 2 * (idx_dim * h + idx_heads * h),
        "shared_experts w1+w2 (MXFP8)": mxfp8_bytes(inter * h) + mxfp8_bytes(h * inter),
        "gate (BF16)": 2 * (num_experts * h),
        "routed_expert_down/up (BF16)": 2 * (latent * h + h * latent),
        "router_biases (F32)": 4 * num_experts,
        "norms+bias (BF16)": 2 * (
            h * 3 + h * 3 + h * 2 + idx_dim * 2 + latent
        ),
        f"routed experts top-{topk} (MXFP4 packed+scale)": topk * (
            (inter * (latent // 2)) + (inter * (latent // 32))
            + (latent * (inter // 2)) + (latent * (inter // 32))
        ),
    }
    weight_total = sum(blocks.values())
    print("\n== served bytes one draft step reads (MTP weights only) ==")
    for k, v in blocks.items():
        print(f"  {k:52s} {v:12d} B ({v / 1024**2:.2f} MiB)")
    print(f"  {'total weights per draft step':52s} {weight_total:12d} B "
          f"({weight_total / 1024**2:.2f} MiB)")
    all_experts_one_each = (inter * (latent // 2)) + (inter * (latent // 32)) + (
        latent * (inter // 2)
    ) + (latent * (inter // 32))
    print(f"  one expert MXFP4 (w1+w2 packed+scales): {all_experts_one_each} B; "
          f"all {num_experts} experts checkpoint bytes: "
          f"{result['bytes_by_role']['expert_packed'] + result['bytes_by_role']['expert_scale']} B")

    idx_row = 132
    kv_row = 528
    print("\n== cache bytes per draft step (default fp8_ds_mla KV, fp8 indexer) ==")
    print(f"  new KV row write/read: {kv_row} B; new indexer row write: {idx_row} B")
    print(f"  sparse attention selected rows: topk={topk_index} x {kv_row} B = "
          f"{topk_index * kv_row} B (at context >= topk)")
    print(f"  indexer cache scan: {idx_row} B x visible_context_len (e.g. "
          f"256 -> {idx_row * 256} B, 2048 -> {idx_row * 2048} B, "
          f"1048576 -> {idx_row * 1048576} B)")
    fixed = weight_total + kv_row + idx_row + topk_index * kv_row
    print(f"  weights + fixed cache traffic (at context >= topk, excluding indexer scan): "
          f"{fixed} B ({fixed / 1024**2:.2f} MiB)")
    for ctx in (256, 2048, 1048576):
        total = fixed + idx_row * ctx
        print(f"  at context {ctx:7d}: weights + cache read/write = {total} B "
              f"({total / 1024**2:.2f} MiB)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="models/nemochonk-nano-95b-a7b")
    ap.add_argument("--tiny", default="refdata/nemochonk/tiny-mtp")
    ap.add_argument("--skip-tiny", action="store_true")
    args = ap.parse_args(argv)

    print(f"checking real MTP checkpoint: {args.model}")
    real = validate_checkpoint(args.model, "real", verbose=True)
    if not args.skip_tiny:
        print(f"\nchecking tiny oracle MTP checkpoint: {args.tiny}")
        tiny = validate_checkpoint(args.tiny, "tiny", verbose=False)
        print("[tiny] same MTP tensor roles/names as real; only shrunken expert "
              f"count ({tiny['params']['moe']['num_experts']} vs "
              f"{real['params']['moe']['num_experts']}) and hidden/latent widths differ")
    report_real_bytes(real)
    return 0


if __name__ == "__main__":
    sys.exit(main())
