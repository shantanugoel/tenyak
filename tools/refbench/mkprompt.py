#!/usr/bin/env python3
"""Build a prompt file that llama.cpp will tokenize to (almost exactly) N tokens.

The engine's `ctxbench` takes `--len N` in tokens, so a reference measurement has
to be given a prompt of the same token length, not the same character length.
This builds one by repeating a base text (`tmp/refbench/prompt-16k-text.txt`,
the prose that `refdata/prompts/prompt-16k.txt`'s 16,384 token ids detokenize to — the same
prompt `mtpspeed` uses; run detok.py first) and trimming the tail, using
`llama-tokenize --show-count` as the counting oracle so the number is what
llama.cpp itself will see, not what some other tokenizer says.

Tokenisation is near-linear in characters locally, so a couple of fixed-point
iterations on the tail length converge to within a few tokens.

Usage:
    mkprompt.py --target 16384 --out tmp/refbench/prompt-16384.txt
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

DEFAULT_BASE = ROOT / "tmp" / "refbench" / "prompt-16k-text.txt"
DEFAULT_TOKENIZE = ROOT / "tmp" / "llama.cpp" / "build-cuda" / "bin" / "llama-tokenize"
DEFAULT_MODEL = ROOT / "tmp" / "refbench" / "gguf" / "qwen4-35b-a3b-nople.gguf"

COUNT_RE = re.compile(r"Total number of tokens:\s*(\d+)")


def token_count(tokenize: Path, model: Path, text: str, workdir: Path) -> int:
    """Token count as llama.cpp sees it, via --stdin --show-count."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    proc = subprocess.run(
        [str(tokenize), "-m", str(model), "--stdin", "--show-count"],
        input=text.encode(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=str(workdir),
    )
    out = proc.stdout.decode(errors="replace")
    counts = COUNT_RE.findall(out)
    if not counts:
        sys.stderr.write(proc.stderr.decode(errors="replace")[-2000:])
        raise RuntimeError("could not parse token count from llama-tokenize")
    return int(counts[-1])


def build(base: str, tail_chars: int, repeats: int) -> str:
    body = base * repeats
    return body + base[:tail_chars]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, required=True, help="prompt length in tokens")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--tokenize", type=Path, default=DEFAULT_TOKENIZE)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--tolerance", type=int, default=8,
                    help="stop once within this many tokens below the target")
    ap.add_argument("--max-iters", type=int, default=12)
    args = ap.parse_args()

    if not args.base.is_file():
        print(f"base text missing: {args.base}", file=sys.stderr)
        return 2
    base = args.base.read_text()
    workdir = args.out.parent
    workdir.mkdir(parents=True, exist_ok=True)

    base_tokens = token_count(args.tokenize, args.model, base, workdir)
    chars_per_token = len(base) / max(base_tokens, 1)
    print(f"base: {len(base)} chars -> {base_tokens} tokens "
          f"({chars_per_token:.3f} chars/token)", file=sys.stderr)

    repeats = max(0, args.target // max(base_tokens, 1))
    tail = int(round((args.target - repeats * base_tokens) * chars_per_token))
    tail = max(0, min(tail, len(base)))

    best = None
    for it in range(args.max_iters):
        text = build(base, tail, repeats)
        n = token_count(args.tokenize, args.model, text, workdir)
        print(f"  iter {it}: repeats={repeats} tail_chars={tail} -> {n} tokens", file=sys.stderr)
        if n <= args.target and (best is None or n > best[0]):
            best = (n, text)
        if n <= args.target and args.target - n <= args.tolerance:
            break
        if n > args.target:
            # too long: drop characters, proportionally to the overshoot
            drop = int((n - args.target) * chars_per_token) + 1
            tail -= drop
            while tail < 0 and repeats > 0:
                repeats -= 1
                tail += len(base)
            tail = max(0, tail)
        else:
            add = int((args.target - n) * chars_per_token) + 1
            tail += add
            while tail > len(base):
                repeats += 1
                tail -= len(base)

    if best is None:
        print("failed to build a prompt at or below the target", file=sys.stderr)
        return 1

    n, text = best
    args.out.write_text(text)
    print(f"wrote {args.out}: {len(text)} chars, {n} tokens "
          f"(target {args.target}, short by {args.target - n})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
