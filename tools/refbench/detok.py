#!/usr/bin/env python3
"""Detokenize `refdata/prompts/prompt-16k.txt` into real text for llama.cpp.

`refdata/prompts/prompt-16k.txt` is **not** text: it is 16,384 token ids, one per line,
written by `tools/oracle/mtp_prompt.py` so the engine's harness can replay
exactly the same prompt. llama.cpp takes text (`-f`), so the ids have to be
turned back into prose first.

The Qwen4 tokenizer round-trips exactly (`encode(decode(ids)) == ids`), so the
text this writes re-tokenizes to the identical 16,384 ids in llama.cpp — the
reference engine sees the same prompt the engine does, not a similar one.

Usage:
    python3 tools/refbench/detok.py \
        --ids refdata/prompts/prompt-16k.txt --out tmp/refbench/prompt-16k-text.txt
"""
from __future__ import annotations

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

DEFAULT_IDS = ROOT / "tmp" / "prompt-16k.txt"
DEFAULT_OUT = ROOT / "tmp" / "refbench" / "prompt-16k-text.txt"
DEFAULT_TOK = ROOT / "models" / "qwen4-35b-a3b" / "tokenizer-compat"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=Path, default=DEFAULT_IDS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOK)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.tokenizer))
    ids = [int(x) for x in args.ids.read_text().split()]
    text = tok.decode(ids)
    back = tok.encode(text, add_special_tokens=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"{len(ids)} ids -> {len(text)} chars -> {args.out}")
    print(f"round-trip exact: {back == ids}")
    if back != ids:
        print(f"  first difference at index "
              f"{next((i for i, (a, b) in enumerate(zip(ids, back)) if a != b), None)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
