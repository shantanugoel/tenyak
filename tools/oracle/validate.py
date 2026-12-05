"""Self-check for the golden tensors.

Usage::

    python -m tools.oracle.validate --goldens tools/oracle/goldens/tiny-bf16

The checks re-derive the upstream algorithms *independently* (a second
implementation of the PLE n-gram hashing, and the invariants the QSA indexer
must satisfy) and compare them against what the dumper recorded.  If these pass,
the goldens really are the upstream semantics and not just "whatever the hook
happened to see".

Exit status is 0 when every check passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from safetensors.torch import load_file

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB


# ---------------------------------------------------------------------------
# independent re-implementation of the upstream PLE hashing
# ---------------------------------------------------------------------------
def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def build_layer_multipliers(unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int) -> list[int]:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + 10007 * ple_layer_index
    out = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        out.append(2 * (_splitmix64(value) % half_bound) + 1)
    return out


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    divisor = 3
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 2
    return True


def nth_primes_after(start: int, count: int) -> list[int]:
    prime = start
    out = []
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
        out.append(prime)
    return out


def shift_right_ignore_eos(ids: torch.Tensor, shift: int, eos_token_id: int) -> torch.Tensor:
    """Mirror of upstream's ``Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos``."""
    length = ids.shape[1]
    positions = torch.arange(length)
    eos_positions = torch.where(ids == eos_token_id, positions, torch.full_like(positions, -1))
    inclusive = torch.cummax(eos_positions, dim=1).values
    previous_eos = torch.cat([eos_positions.new_full((ids.shape[0], 1), -1), inclusive[:, :-1]], dim=1)
    segment_start = previous_eos + 1
    position_in_segment = positions.unsqueeze(0) - segment_start
    source_positions = positions - shift
    gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(ids.shape[0], -1)
    shifted = ids.gather(1, gather_positions)
    valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
    return torch.where(valid, shifted, ids.new_full((), eos_token_id))


def expected_ngram_ids(
    input_ids: torch.Tensor,
    eos_token_id: int,
    multipliers: list[int],
    vocab_sizes: list[int],
    offsets: list[int],
    ngram_size: int,
    heads_per_ngram: int,
) -> torch.Tensor:
    """Second, independent implementation of the PLE n-gram id computation."""
    context_len = ngram_size - 1
    history = torch.cat(
        [input_ids.new_full((input_ids.shape[0], context_len), eos_token_id), input_ids], dim=1
    )
    shifted = [shift_right_ignore_eos(history, s, eos_token_id) for s in range(ngram_size)]
    blocks = []
    for ngram in range(2, ngram_size + 1):
        start = (ngram - 2) * heads_per_ngram
        end = start + heads_per_ngram
        mixed = shifted[0] * multipliers[0]
        for position in range(1, ngram):
            mixed = torch.bitwise_xor(mixed, shifted[position] * multipliers[position])
        sizes = torch.tensor(vocab_sizes[start:end])
        offs = torch.tensor(offsets[start:end])
        ids = torch.remainder(mixed.unsqueeze(-1), sizes.view(1, 1, -1))
        blocks.append(ids + offs.view(1, 1, -1))
    return torch.cat(blocks, dim=-1)[:, -input_ids.shape[1] :]


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------
def check_forward(path: str, config: dict) -> list[tuple[str, bool, str]]:
    text_config = config["text_config"]
    results: list[tuple[str, bool, str]] = []

    tensors = load_file(path)
    input_ids = tensors["input_ids"]

    # 1. PLE n-gram ids --------------------------------------------------
    eos = text_config["eos_token_id"]
    eos = eos[0] if isinstance(eos, list) else eos
    ngram_size = text_config["ngram_size"]
    heads_per_ngram = text_config["heads_per_ngram"]
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    vocab_sizes = nth_primes_after(text_config["ngram_vocab_size_base"] - 1, ngram_heads)
    offsets = []
    total = 0
    for size in vocab_sizes:
        offsets.append(total)
        total += size
    multipliers = build_layer_multipliers(
        text_config["vocab_size"], ngram_size, 0, text_config.get("seed", 1234)
    )
    for name, tensor in tensors.items():
        if not name.startswith("ple.ngram_ids."):
            continue
        expected = expected_ngram_ids(
            input_ids, eos, multipliers, vocab_sizes, offsets, ngram_size, heads_per_ngram
        )
        results.append(
            (
                f"{name}: matches an independent re-derivation of the upstream hashing",
                bool(torch.equal(tensor, expected)),
                f"{int((tensor != expected).sum())} mismatching entries",
            )
        )

    # 2. QSA indexer invariants -----------------------------------------
    budget = text_config["indexer_budget"]
    ratio = text_config["indexer_compress_ratio"]
    group_budget = budget // ratio
    for name, tensor in tensors.items():
        if not name.startswith("qsa.") or not name.endswith(".topk_indices"):
            continue
        ok_range, ok_tail, ok_self = True, True, True
        self_missing = 0
        num_queries = tensor.shape[1]
        for q in range(num_queries):
            complete = (q + 1) // ratio
            head = tensor[0, q, : group_budget * ratio].reshape(group_budget, ratio)
            groups = head[:, 0] // ratio
            selected = groups[groups >= 0]
            if selected.numel() and int(selected.max()) >= complete:
                ok_range = False
            tail = tensor[0, q, group_budget * ratio :]
            expected_tail = [
                complete * ratio + j if complete * ratio + j <= q else -1 for j in range(ratio - 1)
            ]
            if tail.tolist() != expected_tail:
                ok_tail = False
            # A query always sees its own token *as long as the budget is not
            # exceeded*: once more than `group_budget` groups are complete, the
            # group that contains the query's own token may be dropped by the
            # top-k selection.  That is upstream behaviour, not a bug.
            visible = {int(v) for v in tensor[0, q].tolist() if v >= 0}
            if q not in visible:
                self_missing += 1
                if complete <= group_budget:
                    ok_self = False
        results.append((f"{name}: selected groups are complete groups only", ok_range, ""))
        results.append((f"{name}: tail holds the unfinished group", ok_tail, ""))
        results.append(
            (
                f"{name}: every query sees itself while the budget is not exceeded",
                ok_self,
                f"{self_missing} queries lost their own block to the budget (expected upstream behaviour)",
            )
        )

    # 3. router weights ---------------------------------------------------
    for name, tensor in tensors.items():
        if not name.endswith(".topk_weights"):
            continue
        sums = tensor.sum(dim=-1)
        exact = torch.equal(sums, torch.ones_like(sums))
        results.append(
            (
                f"{name}: routing weights sum to 1",
                bool(torch.allclose(sums, torch.ones_like(sums), atol=1e-2)),
                "exact" if exact else f"max deviation {float((sums - 1).abs().max()):.2e} (bf16 rounding)",
            )
        )

    # 4. shapes -----------------------------------------------------------
    hc = text_config["hc_count"] * text_config["hidden_size"]
    ok = all(t.shape[-1] == hc for n, t in tensors.items() if ".hidden_" in n)
    results.append((f"layer hidden states are {hc}-wide (hc_count * hidden_size)", ok, ""))
    return results


def check_decode(path: str, config: dict) -> list[tuple[str, bool, str]]:
    text_config = config["text_config"]
    results: list[tuple[str, bool, str]] = []
    tensors = load_file(path)

    steps = sorted(
        {int(k.split(".")[1]) for k in tensors if k.startswith("step.") and k.endswith(".logits")}
    )
    results.append((f"decode produced {len(steps)} steps", len(steps) >= 8, ""))

    # The PLE n-gram context must shift by one token per step.
    context_names = sorted(k for k in tensors if k.startswith("step.") and k.endswith("ple.ngram_context"))
    for name in context_names:
        step = int(name.split(".")[1])
        prev_name = f"step.{step - 1}.ple.ngram_context"
        if prev_name not in tensors:
            continue
        prev = tensors[prev_name]
        cur = tensors[name]
        token = tensors[f"step.{step}.input_ids"]
        ok = bool(torch.equal(cur[:, :-1], prev[:, 1:]) and torch.equal(cur[:, -1:], token))
        results.append((f"step {step}: ple.ngram_context shifts by one token", ok, ""))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--goldens", required=True, help="directory produced by tools.oracle.dump")
    args = parser.parse_args(argv)

    with open(os.path.join(args.goldens, "manifest.json")) as fh:
        manifest = json.load(fh)

    failures = 0
    for stem, artifact in manifest["artifacts"].items():
        path = os.path.join(args.goldens, artifact["safetensors"])
        print(f"--- {stem} ---")
        if stem == "decode":
            results = check_decode(path, manifest)
        else:
            results = check_forward(path, manifest)
        for name, ok, note in results:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({note})" if note else ""))
            failures += 0 if ok else 1

    checks = manifest.get("checks", {}).get("decode")
    if checks:
        info = checks["prefill_decode_vs_single_shot"]
        print("--- prefill + decode vs single-shot forward ---")
        print(
            f"  tokens={info['tokens_compared']} max|diff|={info['max_abs_diff']:.3e} "
            f"mean|diff|={info['mean_abs_diff']:.3e} bitwise_equal={info['bitwise_equal']}"
        )

    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else f'{failures} CHECK(S) FAILED'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
