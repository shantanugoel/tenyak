#!/usr/bin/env python3
"""Generate the checked-in cuBLASLt pick table (#141).

The engine tunes a shape once and appends `m n k ws_mb index` to a per-host
cache file.  `crates/tenyak-cuda/ltpicks/<GPU>-<cuBLASLt version>.txt` pins
those picks so a commit fixes the outputs.  This writes it: every cached row of
a *live* shape, a shape `(n, k, ws_mb)` that appears in a census file (a cache
the current engine filled from an empty one).

    tools/ltpins.py --from CACHE --shapes CENSUS... [--swap SWAPS] --out TABLE [--check]

`--from` takes a copy of the cache, not the live file every agent's binaries
append to.  SWAPS holds `m n k ws_mb index` rows that replace the cached pick
(measured with `ltcheck --tune`); the table's header records each one.
`--check` regenerates and compares with TABLE byte for byte.
"""

import argparse
import hashlib
import os
import re
import sys


def read_rows(path):
    with open(path, encoding="ascii") as f:
        data = f.read()
    rows = []
    for n, line in enumerate(data.splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        fields = line.split(" ")
        if len(fields) != 5 or not all(x.isdigit() for x in fields):
            raise SystemExit(f"{path}:{n}: want 'm n k ws_mb index', not {line!r}")
        rows.append(tuple(int(x) for x in fields))
    return rows


def generate(source, census, swaps, key):
    """(table text, the census shapes with no cached row)."""
    m = re.fullmatch(r"(.+)-(\d+)", key)
    if not m:
        raise SystemExit(f"--out must be named <GPU>-<cuBLASLt version>.txt, not {key!r}")
    live = {(n, k, ws) for path in census for _, n, k, ws, _ in read_rows(path)}
    picks = {}
    for row in read_rows(source):
        picks.setdefault(row[:4], row[4])  # the engine takes the first row of a key
    notes = []
    swapped = set()
    for row in (r for path in swaps for r in read_rows(path)):
        mm, n, k, ws, idx = row
        if (n, k, ws) not in live or row[:4] not in picks:
            raise SystemExit(f"ltpins: swap {row} has no pinned row to replace")
        if row[:4] in swapped:
            raise SystemExit(f"ltpins: swap {row} repeats a swapped shape")
        if picks[row[:4]] == idx:
            raise SystemExit(f"ltpins: swap {row} is already the cached pick")
        swapped.add(row[:4])
        notes.append(f"# swapped {mm} {n} {k} {ws}: index {idx}, the cache had {picks[row[:4]]}\n")
        picks[row[:4]] = idx
    rows = sorted((n, k, ws, mm, idx) for (mm, n, k, ws), idx in picks.items() if (n, k, ws) in live)
    missing = sorted(live - {(n, k, ws) for n, k, ws, _, _ in rows})
    with open(source, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    text = f"# cublasLt {m.group(2)} GPU {m.group(1)} source {digest}\n"
    text += "".join(notes) + "".join(f"{mm} {n} {k} {ws} {idx}\n" for n, k, ws, mm, idx in rows)
    return text, missing


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from", dest="source", required=True)
    p.add_argument("--shapes", nargs="+", action="extend", required=True)
    p.add_argument("--swap", nargs="+", action="extend", default=[])
    p.add_argument("--out", required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args(argv)
    text, missing = generate(a.source, a.shapes, a.swap, os.path.basename(a.out).removesuffix(".txt"))
    for n, k, ws in missing:
        print(f"ltpins: live shape n={n} k={k} ws={ws} has no cached row: left to the tuner", file=sys.stderr)
    lines = sum(not line.startswith("#") for line in text.splitlines())
    if a.check:
        with open(a.out, "rb") as f:
            same = f.read() == text.encode("ascii")
        print(f"ltpins: {a.out} {'matches' if same else 'DIFFERS'} ({lines} rows)")
        return 0 if same else 1
    with open(a.out, "w", encoding="ascii", newline="\n") as f:
        f.write(text)
    print(f"ltpins: wrote {a.out} ({lines} rows, {len(text)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
