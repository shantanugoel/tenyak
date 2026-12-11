"""Build a real-text prompt for the MTP measurements.

The accept length of a speculative decoder is only meaningful on text the
model can actually predict: on random token ids every prediction is
arbitrary and the accept length collapses to noise.  This script tokenizes a
real corpus and writes the ids out, so the engine's harness can replay the
same prompt.

The corpus is the Paul Graham essays that the machine already has cached
(HuggingFace's `baber/paul_graham_essays`); the dataset's arrow file is read
directly, because the venv has no `datasets` package.  If the cache is not
there, the repository's own `docs/` are used instead — real prose either way.

Usage::

    python -m tools.oracle.mtp_prompt --model models/qwen4-35b-a3b \\
        --out refdata/prompts/prompt-16k.txt --tokens 16384
"""

from __future__ import annotations

import argparse
import glob
import os
import re


def corpus_text() -> str:
    """The essays, or the repository's docs when the cache is missing."""
    pat = os.path.expanduser(
        "~/.cache/huggingface/datasets/baber___paul_graham_essays/default/*/*/*.arrow"
    )
    for path in sorted(glob.glob(pat)):
        raw = open(path, "rb").read()
        # the arrow IPC buffer holds the strings contiguously
        runs = re.findall(rb"[\x09\x0a\x0d\x20-\x7e\xc2-\xf4\x80-\xbf]{200,}", raw)
        runs.sort(key=len, reverse=True)
        for run in runs:
            try:
                text = run.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if len(text) > 100_000:
                print(f"[mtp_prompt] {len(text)} characters from {path}")
                return text
    print("[mtp_prompt] the essay cache is not there; using the repository's docs")
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    parts = []
    for name in ("MTP.md", "DESIGN.md", "bench/qwen4-35b-a3b.md"):
        path = os.path.join(here, "docs", name)
        if os.path.exists(path):
            parts.append(open(path, encoding="utf-8").read())
    return "\n\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="the checkpoint (for the tokenizer)")
    ap.add_argument("--out", required=True, help="where to write the token ids")
    ap.add_argument("--tokens", type=int, default=16384, help="how many ids to write")
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer

    # the checkpoint's own tokenizer needs `tiktoken`; the `tokenizer-compat`
    # directory next to it is the same vocabulary as a fast tokenizer
    tok = None
    for path in (args.model, os.path.join(args.model, "tokenizer-compat")):
        if not os.path.isdir(path):
            continue
        try:
            tok = AutoTokenizer.from_pretrained(path)
            break
        except Exception as e:  # noqa: BLE001 - fall through to the next path
            print(f"[mtp_prompt] {path}: {e}")
    if tok is None:
        raise SystemExit(f"no usable tokenizer in {args.model}")
    text = corpus_text()
    ids = tok(text, return_tensors="np")["input_ids"][0].tolist()
    print(f"[mtp_prompt] {len(ids)} tokens in the corpus; writing the first {args.tokens}")
    ids = ids[: args.tokens]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write("\n".join(str(i) for i in ids))
        fh.write("\n")
    print(f"[mtp_prompt] wrote {len(ids)} ids to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
