#!/usr/bin/env python3
"""Generate a tiny synthetic Qwen4 checkpoint for loader/engine tests.

This is NOT a real model: weights are deterministic filler. It exists so the
Rust loader, the n-gram table logic and the residency machinery can be tested
without the 113.6 GB download. Shapes and names match the real checkpoint, and
the n-gram constants are produced with the same construction the upstream
implementation uses, so `inspect` can verify them.

    python3 tools/mkmini.py tmp/mini-model
"""
import json
import math
import os
import struct
import sys

MASK64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
M1 = 0xBF58476D1CE4E5B9
M2 = 0x94D049BB133111EB
PRIME_1 = 10007


def splitmix64(v):
    v = (v + GAMMA) & MASK64
    v = ((v ^ (v >> 30)) * M1) & MASK64
    v = ((v ^ (v >> 27)) * M2) & MASK64
    return (v ^ (v >> 31)) & MASK64


def layer_multipliers(unigram_vocab, ngram_size, ple_layer_index, seed):
    max_long = (1 << 63) - 1
    mult_max = max_long // max(unigram_vocab, 1)
    half = max(1, mult_max // 2)
    base = seed + PRIME_1 * ple_layer_index
    out = []
    for i in range(ngram_size):
        v = (base + GAMMA * (i + 1)) & MASK64
        out.append(2 * (splitmix64(v) % half) + 1)
    return out


def is_prime(v):
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    d = 3
    while d * d <= v:
        if v % d == 0:
            return False
        d += 2
    return True


def nth_prime_after(start, count):
    p = start
    for _ in range(count):
        p += 1
        while not is_prime(p):
            p += 1
    return p


def main(outdir):
    os.makedirs(outdir, exist_ok=True)

    # ---- config -------------------------------------------------------
    ngram_size, heads_per_ngram = 3, 2
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    ple_embed_dim = 64
    head_dim = ple_embed_dim // ngram_heads  # 16
    base = 1000
    div = 8
    split_parts = 4
    sizes = [nth_prime_after(base - 1, h + 1) for h in range(ngram_heads)]
    offsets, tot = [], 0
    for s in sizes:
        offsets.append(tot)
        tot += s
    padded = math.ceil(tot / div) * div
    rows_per_shard = padded // split_parts
    vocab = 512
    seed = 1234

    layer_types = ["linear_attention", "full_attention"]
    text = {
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "layer_types": layer_types,
        "head_dim": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "attention_bias": False,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "hc_count": 4,
        "hc_lowrank": 8,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "output_gate_type": "sigmoid",
        "vocab_size": vocab,
        "tie_word_embeddings": False,
        "rope_parameters": {
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
            "rope_type": "default",
        },
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 16,
        "indexer_budget": 8,
        "indexer_compress_ratio": 4,
        "ple_layer_ids": [2],
        "ple_embed_dim": ple_embed_dim,
        "ple_conv_kernel_size": 4,
        "ngram_size": ngram_size,
        "heads_per_ngram": heads_per_ngram,
        "ngram_vocab_size_base": base,
        "make_ngram_vocab_size_divisible_by": div,
        "split_ngram_parts": split_parts,
        "seed": seed,
        "max_position_embeddings": 4096,
        "eos_token_id": 248044,
        "bos_token_id": 248044,
        "dtype": "bfloat16",
        "model_type": "qwen4_moe_text",
    }
    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": text,
        "tie_word_embeddings": False,
    }
    with open(os.path.join(outdir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    # ---- tensors ------------------------------------------------------
    H = text["hidden_size"]
    tensors = {}  # name -> (dtype, shape, filler_seed)

    def t(name, dtype, shape, sd):
        tensors[name] = (dtype, shape, sd)

    t("model.language_model.embed_tokens.weight", "BF16", [vocab, H], 1)
    t("lm_head.weight", "BF16", [vocab, H], 2)
    for il in range(2):
        p = f"model.language_model.layers.{il}"
        for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
            t(f"{p}.{hc}.hc_norm.weight", "BF16", [H * 4], 3)
            t(f"{p}.{hc}.input_mix_weight_down.weight", "BF16", [8, H * 4], 4)
            t(f"{p}.{hc}.input_mix_weight_up.weight", "BF16", [H * 4, 8], 5)
            t(f"{p}.{hc}.block_inject_weight.weight", "BF16", [4, H * 4], 6)
        t(f"{p}.mlp.experts.gate_up_proj", "BF16", [4, 64, H], 7)
        t(f"{p}.mlp.experts.down_proj", "BF16", [4, H, 32], 8)
        t(f"{p}.mlp.gate.weight", "BF16", [4, H], 9)
        t(f"{p}.mlp.shared_expert.gate_proj.weight", "BF16", [32, H], 10)
        t(f"{p}.mlp.shared_expert.up_proj.weight", "BF16", [32, H], 11)
        t(f"{p}.mlp.shared_expert.down_proj.weight", "BF16", [H, 32], 12)
        t(f"{p}.mlp.shared_expert_gate.weight", "BF16", [1, H], 13)
        if layer_types[il] == "linear_attention":
            kd = text["linear_key_head_dim"] * text["linear_num_key_heads"]
            vd = text["linear_value_head_dim"] * text["linear_num_value_heads"]
            t(f"{p}.linear_attn.in_proj_qkv.weight", "BF16", [kd * 2 + vd, H], 14)
            t(f"{p}.linear_attn.in_proj_z.weight", "BF16", [vd, H], 15)
            t(f"{p}.linear_attn.in_proj_b.weight", "BF16", [4, H], 16)
            t(f"{p}.linear_attn.in_proj_a.weight", "BF16", [4, H], 17)
            t(f"{p}.linear_attn.conv1d.weight", "BF16", [kd * 2 + vd, 1, 4], 18)
            t(f"{p}.linear_attn.dt_bias", "BF16", [4], 19)
            t(f"{p}.linear_attn.A_log", "BF16", [4], 20)
            t(f"{p}.linear_attn.norm.weight", "BF16", [16], 21)
            t(f"{p}.linear_attn.out_proj.weight", "BF16", [H, vd], 22)
        else:
            t(f"{p}.self_attn.q_proj.weight", "BF16", [4 * 32 * 2, H], 23)
            t(f"{p}.self_attn.k_proj.weight", "BF16", [2 * 32, H], 24)
            t(f"{p}.self_attn.v_proj.weight", "BF16", [2 * 32, H], 25)
            t(f"{p}.self_attn.o_proj.weight", "BF16", [H, 4 * 32], 26)
            t(f"{p}.self_attn.q_norm.weight", "BF16", [32], 27)
            t(f"{p}.self_attn.k_norm.weight", "BF16", [32], 28)
            t(f"{p}.self_attn.indexer.index_qk_proj.weight", "BF16", [(4 + 1) * 16, H], 29)
            t(f"{p}.self_attn.indexer.q_layernorm.weight", "BF16", [16], 30)
            t(f"{p}.self_attn.indexer.k_layernorm.weight", "BF16", [16], 31)

    # PLE on layer index 1 (ple_layer_ids is 1-based)
    p = "model.language_model.layers.1.ple"
    t(f"{p}.key_proj.weight", "BF16", [H * 4, ple_embed_dim], 40)
    t(f"{p}.value_proj.weight", "BF16", [H, ple_embed_dim], 41)
    t(f"{p}.norm_key.weight", "BF16", [H * 4], 42)
    t(f"{p}.norm_query.weight", "BF16", [H * 4], 43)
    t(f"{p}.norm_conv.weight", "BF16", [H * 4], 44)
    t(f"{p}.conv1d.weight", "BF16", [H * 4, 1, 4], 45)

    # n-gram table shards + reference constants
    for i in range(split_parts):
        t(f"{p}.ple_embedding.ngram_embedding.shard_{i}.weight", "BF16",
          [rows_per_shard, head_dim], 50 + i)
    mult = layer_multipliers(vocab, ngram_size, 0, seed)
    tensors[f"{p}.ple_embedding.layer_multipliers"] = ("I64", [ngram_size], mult)
    tensors[f"{p}.ple_embedding.ngram_heads_vocab_sizes"] = ("I64", [ngram_heads], sizes)
    tensors[f"{p}.ple_embedding.ngram_heads_offsets"] = ("I64", [ngram_heads], offsets)

    # ---- write two shards --------------------------------------------
    names = sorted(tensors)
    half = len(names) // 2
    groups = [names[:half], names[half:]]
    weight_map = {}
    for si, group in enumerate(groups):
        fname = f"model-0000{si + 1}-of-00002.safetensors"
        header = {}
        blobs = []
        off = 0
        for name in group:
            dtype, shape, fill = tensors[name]
            n = 1
            for s in shape:
                n *= s
            if dtype == "BF16":
                raw = bytearray()
                for i in range(n):
                    v = ((fill * 7919 + i * 104729) % 65536) - 32768
                    raw += struct.pack("<H", v & 0xFFFF)
            elif dtype == "I64":
                raw = b"".join(struct.pack("<q", int(v)) for v in fill)
            else:
                raise SystemExit(f"unhandled dtype {dtype}")
            header[name] = {
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [off, off + len(raw)],
            }
            blobs.append(bytes(raw))
            off += len(raw)
        hj = json.dumps(header).encode()
        pad = (-(8 + len(hj))) % 8
        hj += b" " * pad
        with open(os.path.join(outdir, fname), "wb") as f:
            f.write(struct.pack("<Q", len(hj)))
            f.write(hj)
            for b in blobs:
                f.write(b)
        for name in group:
            weight_map[name] = fname

    total = sum(
        (math.prod(tensors[n][1]) * (2 if tensors[n][0] == "BF16" else 8)) for n in names
    )
    with open(os.path.join(outdir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2)

    print(f"wrote {len(names)} tensors, {total/1e6:.2f} MB to {outdir}")
    print(f"n-gram: {split_parts} shards x {rows_per_shard} rows x {head_dim} dims "
          f"(padded vocab {padded}, raw {tot})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tmp/mini-model")
