#!/usr/bin/env python3
"""Bytes read per plain decode token, and the memory floor they imply.

    python3 tools/prof/floor.py MODEL [--ctx L ...] [--bw 235]
                                [--coded-log CTXBENCH.log | --coded-raw R --coded-read C]

Reads only `config.json` and the safetensors JSON headers.  Units are decimal:
ms = bytes / 1e9 / bw_GB_per_s * 1e3; 235 GB/s is the measured read bandwidth
(docs/bench/README.md).

Two weight floors are printed for a Qwen4 checkpoint when the coded decode copy of
the dense weights (#60, `TENYAK_CODED`) is given: the **raw-BF16 floor** (every dense
matrix at its checkpoint bytes, the historical one) and the **bytes-actually-read
floor**, where each coded matrix is charged what the coded kernel fetches.  The saving
is exact, not a ratio: `R - C`, where `R` (`raw_replaced_bytes`) and `C`
(`coded_read_bytes`) come from the `[coded] ...` line the engine prints once the copy is
packed (`--coded-log` parses a ctxbench log). For Qwen4, `C` is `blocks * 1552 + raw_blocks * 2048`
over the accepted matrices: the slab size is not it (2 MiB-aligned items plus a raw-table
reserve), a rejected matrix stays raw, and the MTP head's matrices are left out (plain
decode never reads them). Inkling's `[coded]` line counts each looped matrix once.
`--coded-*` is supported for Qwen4 only.

The floor is weights read once per visit plus the context the attention must
fetch from DRAM.  It leaves out writes, activations, recurrent state and
anything resident in the L2, so a measured time above it is not all waste.
"""
import argparse
import glob
import json
import os
import re
import struct


def headers(model):
    tensors = {}
    for path in sorted(glob.glob(os.path.join(model, "*.safetensors"))):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        for name, info in header.items():
            if name != "__metadata__":
                begin, end = info["data_offsets"]
                tensors[name] = (info["shape"], end - begin)
    return tensors


def ms(b, bw):
    return b / 1e9 / bw * 1e3


def line(label, b, bw, note=""):
    print(f"  {label:<46} {b / 1e6:10.1f} MB {ms(b, bw):8.2f} ms  {note}")


def qwen4(tensors, cfg, ctxs, bw, coded=None):
    t = cfg["text_config"]
    layers, per_tok, experts = t["num_hidden_layers"], t["num_experts_per_tok"], t["num_experts"]
    lang = "model.language_model."
    expert = re.compile(re.escape(lang) + r"layers\.\d+\.mlp\.experts\.")
    trunk = sum(b for n, (_, b) in tensors.items()
                if n.startswith(lang) and not expert.match(n)
                and "ngram_embedding" not in n and "embed_tokens" not in n)
    routed = sum(b for n, (_, b) in tensors.items() if expert.match(n)) * per_tok / experts
    lm_head = tensors["lm_head.weight"][1]
    rows = [shape for n, (shape, _) in tensors.items() if re.search(r"ngram_embedding\.shard_0\.weight", n)]
    ngram = 16 * rows[0][1] if rows else 0
    weights = trunk + routed + lm_head + ngram
    print("weights read per token (once each):")
    line("attention, GDN, HC, router, shared expert, norms", trunk, bw)
    line(f"{per_tok} of {experts} routed experts x {layers} layers", routed, bw)
    line("lm_head", lm_head, bw)
    line("n-gram rows", ngram, bw)
    line("weights floor (raw BF16 dense)", weights, bw)
    saved = 0
    if coded and coded[0] > 0:
        raw_replaced, coded_read = coded
        saved = raw_replaced - coded_read
        line(f"coded dense copy: {raw_replaced / 1e6:.1f} MB raw -> {coded_read / 1e6:.1f} MB read",
             -saved, bw, f"{coded_read / raw_replaced:.4f} of raw")
        line("weights floor (bytes actually read)", weights - saved, bw)

    qsa = sum(1 for k in t["layer_types"] if k == "full_attention")
    kv_pos = t["num_key_value_heads"] * t["head_dim"] * 2 * 2          # bf16 K and V
    key = t["indexer_head_dim"] * 2                                    # one pooled bf16 key
    ratio, budget = t["indexer_compress_ratio"], t["indexer_budget"]
    for ctx in ctxs:
        selected = min(ctx, budget + ratio - 1)
        groups = (ctx + 1) // ratio
        kv = qsa * selected * kv_pos
        idx = qsa * groups * key
        score = qsa * groups * 4
        print(f"\ncontext {ctx}: {qsa} QSA layers, bf16 KV")
        line(f"KV of {selected} selected positions", kv, bw)
        line(f"pooled indexer keys, {groups} groups", idx, bw)
        line("DRAM context floor", kv + idx, bw)
        line("weights + DRAM context floor (raw BF16 dense)", weights + kv + idx, bw)
        if coded:
            line("weights + DRAM context floor (bytes read)", weights - saved + kv + idx, bw)
        line("score row (L2-resident, not in the floor)", score, bw,
             f"{4 * groups / 1024:.0f} KiB/layer; written by k_qsa_score, read 5x by k_qsa_select")


def inkling(tensors, cfg, ctxs, bw):
    t = cfg["text_config"]
    loop = t["loop_config"]
    start, end, passes = loop["core_start"], loop["core_end"], loop["num_passes"]
    layers, per_tok, experts = t["num_hidden_layers"], t["num_experts_per_tok"], t["n_routed_experts"]
    visits = {l: passes if start <= l < end else 1 for l in range(layers)}
    dense, routed, ctrl = {}, {}, {}
    for name, (_, b) in tensors.items():
        m = re.match(r"model\.llm\.layers\.(\d+)\.(.*)", name)
        if not m:
            continue
        l, rest = int(m.group(1)), m.group(2)
        if rest.startswith("mlp.experts."):
            routed[l] = routed.get(l, 0) + b * per_tok / experts
        elif rest.startswith("controllers."):
            # read only on the passes that have a previous pass to read from
            ctrl[l] = ctrl.get(l, 0) + b
        else:
            dense[l] = dense.get(l, 0) + b
    n_visits = sum(visits.values())
    d = sum(dense[l] * v for l, v in visits.items())
    d += sum(ctrl[l] * max(0, visits[l] - 1) for l in ctrl)
    e = sum(routed[l] * v for l, v in visits.items())
    unembed_rows = tensors["model.llm.unembed.weight"][0]
    lm_head = t["unpadded_vocab_size"] * unembed_rows[1] * 2
    weights = d + e + lm_head
    print(f"weights read per token: {layers} layers, {n_visits} layer visits")
    line(f"dense per layer visit x {n_visits} (mean {d / n_visits / 1e6:.1f} MB)", d, bw)
    line(f"{per_tok} of {experts} experts per visit (NVFP4/MXFP8)", e, bw)
    line(f"lm_head ({t['unpadded_vocab_size']} rows read)", lm_head, bw)
    line("weights floor", weights, bw)

    local = set(t["local_layer_ids"])
    glob_visits = sum(v for l, v in visits.items() if l not in local)
    local_visits = n_visits - glob_visits
    kv_pos = t["num_key_value_heads"] * t["head_dim"] * 2 * 2
    window = t["sliding_window_size"]
    for ctx in ctxs:
        swa = local_visits * min(ctx, window) * kv_pos
        full = glob_visits * ctx * kv_pos
        print(f"\ncontext {ctx}: bf16 KV, {kv_pos} B/position")
        line(f"sliding window: {local_visits} visits x {min(ctx, window)} positions", swa, bw)
        line(f"global: {glob_visits} visits x {ctx} positions", full, bw)
        line("DRAM context floor", swa + full, bw)
        line("weights + DRAM context floor", weights + swa + full, bw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--ctx", type=int, nargs="*", default=[8192, 131072, 524288])
    ap.add_argument("--bw", type=float, default=235.0, help="GB/s (decimal)")
    ap.add_argument("--coded-log", help="ctxbench log holding the engine's `[coded] ...` line")
    ap.add_argument("--coded-raw", type=int, help="raw_replaced_bytes of the `[coded]` line")
    ap.add_argument("--coded-read", type=int, help="coded_read_bytes of the `[coded]` line")
    args = ap.parse_args()
    coded = None
    if args.coded_log:
        found = re.findall(r"^\[coded\] .*raw_replaced_bytes=(\d+) coded_read_bytes=(\d+)", open(args.coded_log).read(), re.M)
        if not found:
            ap.error(f"{args.coded_log}: no `[coded] ... raw_replaced_bytes=R coded_read_bytes=C` line "
                     "(coding off, or a build from before it was printed)")
        coded = (int(found[-1][0]), int(found[-1][1]))
    elif (args.coded_raw is None) != (args.coded_read is None):
        ap.error("--coded-raw and --coded-read go together")
    elif args.coded_raw is not None:
        coded = (args.coded_raw, args.coded_read)
    cfg = json.load(open(os.path.join(args.model, "config.json")))
    tensors = headers(args.model)
    print(f"{args.model}: floor at {args.bw:.0f} GB/s")
    if cfg["model_type"].startswith("inkling"):
        if coded:
            print("note: Inkling's [coded] line counts each looped matrix once; --coded-* ignored")
        inkling(tensors, cfg, args.ctx, args.bw)
    else:
        qwen4(tensors, cfg, args.ctx, args.bw, coded)


if __name__ == "__main__":
    main()
