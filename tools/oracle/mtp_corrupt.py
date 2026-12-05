"""Corrupt a set of MTP goldens, for the negative control.

A bound that never fails is worthless, so the check is run once more against
deliberately damaged goldens: the engine's (correct) numbers must then fall
*outside* the bound and the check must fail.

Usage::

    python -m tools.oracle.mtp_corrupt --src tools/oracle/goldens/tiny-mtp \\
        --dst tools/oracle/goldens/tiny-mtp-bad --scale 1e-2

``--scale`` is the relative perturbation applied to the chosen tensors:

* ``hidden`` — the trunk's hidden state the head consumes.  This ripples
  through the whole head, so it is the strongest control: if the head were
  ignored entirely, this would still pass, so a pass here would mean the
  check is not looking at the head at all.
* ``fused`` — the head's fused input.
* ``sample`` — the head's ``sample_hidden`` output only.
"""

from __future__ import annotations

import argparse
import os

import torch
from safetensors.torch import load_file, save_file


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="the golden directory")
    ap.add_argument("--dst", required=True, help="where to write the corrupted copy")
    ap.add_argument("--scale", type=float, default=1e-2, help="relative perturbation")
    ap.add_argument(
        "--target",
        default="hidden",
        choices=["hidden", "fused", "sample"],
        help="which tensor to damage",
    )
    args = ap.parse_args(argv)

    name = {"hidden": "mtp.trunk_hidden", "fused": "mtp.fused", "sample": "mtp.sample_hidden"}[
        args.target
    ]
    src = os.path.join(args.src, "mtp.safetensors")
    tensors = load_file(src)

    if name not in tensors:
        raise SystemExit(f"{src} has no {name}")
    t = tensors[name]
    gen = torch.Generator().manual_seed(20241205)
    noise = torch.randn(t.shape, generator=gen, dtype=torch.float32)
    scale = t.abs().max() * args.scale
    tensors[name] = (t + noise * scale).to(t.dtype)
    # the golden's own scale changes, so keep the corrupted value in range
    print(f"[mtp_corrupt] {name}: perturbed by {scale:.3e} ({args.scale} of max |x|)")

    os.makedirs(args.dst, exist_ok=True)
    save_file(tensors, os.path.join(args.dst, "mtp.safetensors"))
    print(f"[mtp_corrupt] wrote {args.dst}/mtp.safetensors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
