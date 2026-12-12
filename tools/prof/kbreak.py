#!/usr/bin/env python3
"""Per-kernel breakdown of decode steps from an nsys sqlite export.

    python3 tools/prof/kbreak.py TRACE.sqlite [--steps 32] [--csv OUT.csv] [--log CTXBENCH.log]
    python3 tools/prof/kbreak.py --diff A.sqlite B.sqlite [--steps 32]

A step ends at the lm_head launch, plus whatever a graphed step then launches
outside its graph without a host gap (Inkling's drafter appends its context
there: bucket `after_head`).  Otherwise only graph-replayed steps are accepted
(`--allow-eager` overrides): a decode traced while the weight warmer runs is
eager and slower.  Each kernel is charged its *marginal* time (what it adds
past the latest end before it, so PDL overlap is not counted twice); idle time
inside a step is `gap`, so marginal + gap == the step's span.  `busy` is the
kernel's own duration.  Trace with `tools/prof/decbreak`.
"""
import argparse
import collections
import csv
import re
import sqlite3
import sys

# First match wins.  Matched against the kernel's short name (lm_head: below).
BUCKETS = [
    ("lm_head", r"k_argmax|k_softcap"),
    # G4's multi-block select: k_qsa_mb_{init,hist,collect}, the tile-max select k_qsa_select_tm and
    # k_qsa_tmax_from_scores (all in kernels/tenyak_qsa_select.cu; the last is part of the select)
    ("qsa_select", r"k_qsa_select|k_qsa_mb_|k_qsa_tmax_from_scores"),
    ("qsa_index_score", r"k_qsa_(slot_map|pool|tail_update|score|score_tiled|prep_q|score_mma)"),
    ("qsa_attn", r"k_qsa_(attn|attn_part|attn_comb|attn_comb2|cache_write|cache_write_q|norm_heads|rope|q_prep|gate_strided|tc_)"),
    ("moe", r"k_moe_|k_moed_|k_fp8_dequant|k_inkling_moe|k_router_topk|k_swiglu_|k_lm_head|k_quant_"),
    ("gdn", r"gdn|k_conv1d|k_causal_conv1d|k_norm_gated"),
    ("hc", r"k_hc"),
    ("inkling_attn", r"k_attn_decode|k_split_|k_qkvr|k_rel_logits|k_swa_ring|k_attn_res|k_sconv|k_msg_gate|k_cross_pass"),
    ("ple", r"k_ple|k_gather_rows"),
    ("drafter", r"k_df_|k_dspark"),
    ("dense_gemm", r"k_skinny|gemv|gemm|xmma|nvjet|cutlass|[Kk]ernel"),
    ("norm_misc", r"k_rmsnorm|k_add|k_mul|k_silu|k_sigmoid|k_scale|k_rope|k_repeat_streams|bf16_to_f32|f32_to_bf16"),
]


def tidy(demangled):
    s = re.sub(r"^void ", "", demangled).replace("<unnamed>::", "")
    s = re.sub(r"\((?:bool|int)\)", "", s)
    return s.split("(")[0][:80]


class Kernel:
    __slots__ = ("start", "end", "short", "name", "gx", "gy", "graph", "tail")

    def __init__(self, row):
        self.start, self.end, self.short, demangled, self.gx, self.gy, node = row
        self.name = tidy(demangled)
        self.graph = node is not None
        self.tail = False

    def is_head(self):
        # Qwen4's lm_head shares its instantiation with the wide dense
        # projections (gridX 15520 vs <= 1024), and Inkling's with its MoE
        # router (12504 vs 32): only the grid tells them apart.  With the coded
        # dense weights (#60) Qwen4's head is k_skinny_coded, same rule.
        return (self.short.startswith("k_lm_head") or self.short in ("k_skinny", "k_skinny_coded")) and self.gx >= 8000

    def bucket(self):
        if self.tail:
            return "after_head"
        if self.is_head():
            return "lm_head"
        for bucket, pattern in BUCKETS:
            if re.search(pattern, self.short):
                return bucket
        return "other"


EAGER_TAIL = r"k_dspark|k_df_|k_skinny"


def load(path):
    db = sqlite3.connect(path)
    return [Kernel(r) for r in db.execute(
        "select k.start, k.end, s.value, d.value, k.gridX, k.gridY, k.graphNodeId "
        "from CUPTI_ACTIVITY_KIND_KERNEL k "
        "join StringIds s on s.id = k.shortName join StringIds d on d.id = k.demangledName "
        "order by k.start")]


def split_steps(kernels, marker, gap_us):
    """Steps ending at each marker, each with its tail: the eager kernels that
    follow a graphed marker without a host gap.  The kernels before the first
    marker and after the last are not steps."""
    steps, cur, seen, tail_end, tail_named = [], [], False, None, False
    for k in kernels:
        if (tail_end is not None and not k.graph and k.start - tail_end <= gap_us * 1000
                and (not tail_named or re.search(EAGER_TAIL, k.name))):
            k.tail = True
            k.name += " (after head)"   # its own row, apart from the same kernel in the graph
            if steps and not cur:
                steps[-1].append(k)
            tail_end = max(tail_end, k.end)
            continue
        tail_end = None
        cur.append(k)
        if k.is_head() if marker is None else re.search(marker, k.name):
            if seen:
                steps.append(cur)
            cur, seen = [], True
            # An eager marker (--allow-eager) takes only the drafter kernels
            # that follow it, not the next step's own eager kernels.
            tail_end, tail_named = k.end, not k.graph
    return steps


def analyse(path, args):
    kernels = load(path)
    steps = split_steps(kernels, args.marker, args.gap_us)
    if len(steps) < args.steps + 1:
        sys.exit(f"{path}: only {len(steps)} steps between markers, need {args.steps + 1}")
    chosen = steps[-args.steps:]
    prev = steps[-args.steps - 1:-1]

    eager = sum(1 for s in chosen if not all(k.graph or k.tail for k in s))
    if eager:
        if not args.allow_eager:
            sys.exit(f"{path}: {eager} of the last {args.steps} steps hold eager (non-graph) kernels; "
                     "profile after graph capture (ctxbench --warm-first, or pass 2)")
        print(f"WARNING: {eager} eager steps included (--allow-eager)")

    counts = collections.Counter(len(s) for s in chosen)
    if len(counts) != 1:
        sys.exit(f"{path}: kernels per step differ across the selected steps: {dict(counts)}")
    count = next(iter(counts))

    # Cross-check the delimiter: nothing right after a marker, and splitting at
    # host gaps gives the same boundaries.
    for p, s in zip(prev, chosen):
        head_end = p[-1].end
        close = [k.name for k in s if 0 <= k.start - head_end < 50_000]
        if close:
            print(f"WARNING: kernels start within 50 us after a marker: {close[:3]}")
            break
    flat = [k for s in [prev[0]] + chosen for k in s]
    starts, pe = [], flat[0].end
    for k in flat[1:]:
        if k.start - pe > args.gap_us * 1000:
            starts.append(k.start)
        pe = max(pe, k.end)
    want = [s[0].start for s in chosen]
    if starts != want:
        sys.exit(f"{path}: splitting at {args.gap_us} us gaps does not give the same step boundaries "
                 f"({len(starts)} gaps, {len(want)} steps); check --marker / --gap-us")

    kern = {}   # (name, gx, gy) -> [count, marginal_ns, busy_ns, bucket]
    gap = span = host = 0
    for p, s in zip(prev, chosen):
        first = s[0].start
        pe = first
        for k in s:
            e = kern.setdefault((k.name, k.gx, k.gy), [0, 0, 0, k.bucket()])
            gap += max(0, k.start - pe)
            e[0] += 1
            e[1] += max(0, k.end - max(k.start, pe))
            e[2] += k.end - k.start
            pe = max(pe, k.end)
        span += pe - first
        host += max(0, first - max(k.end for k in p))
    assert sum(e[1] for e in kern.values()) + gap == span, "marginal + gap != span"

    n = len(chosen)
    ms = lambda ns: ns / 1e6 / n
    buckets = collections.defaultdict(lambda: [0, 0, 0])
    for e in kern.values():
        b = buckets[e[3]]
        b[0] += e[0]
        b[1] += e[1]
        b[2] += e[2]
    return {
        "path": path, "steps": n, "count": count, "span": ms(span), "gap": ms(gap), "host": ms(host),
        "kernels": {key: (e[0] / n, ms(e[1]), ms(e[2]), e[3]) for key, e in kern.items()},
        "buckets": {name: (b[0] / n, ms(b[1]), ms(b[2])) for name, b in buckets.items()},
    }


def log_ms(path):
    found = re.findall(r"^decode .*? ([0-9.]+) ms/step", open(path).read(), re.M)
    return float(found[-1]) if found else None


def report(r, args):
    total = r["span"] + r["host"]
    print(f"{r['path']}: {r['steps']} steps, {r['count']} kernels/step")
    print(f"  per step: span {r['span']:.3f} ms (of it idle gaps {r['gap']:.3f}) + host gap {r['host']:.3f} "
          f"= {total:.3f} ms")
    if args.log:
        seen = log_ms(args.log)
        if seen is not None:
            off = total / seen - 1
            print(f"  ctxbench: {seen:.2f} ms/step ({off:+.1%} against the trace)"
                  + ("  WARNING: differs by more than 5%" if abs(off) > 0.05 else ""))
    print(f"\n  {'bucket':<18} {'n/step':>7} {'marginal':>9} {'busy':>9} {'% span':>7}")
    for name, (c, m, b) in sorted(r["buckets"].items(), key=lambda x: -x[1][1]):
        print(f"  {name:<18} {c:7.1f} {m:9.3f} {b:9.3f} {m / r['span']:7.1%}")
    print(f"  {'(gaps)':<18} {'':>7} {r['gap']:9.3f} {'':>9} {r['gap'] / r['span']:7.1%}")
    print(f"\n  {'marginal':>9} {'busy':>8} {'n/step':>7} {'us each':>8}  bucket           kernel [gridX x gridY]")
    top = sorted(r["kernels"].items(), key=lambda x: -x[1][1])[:args.top]
    for (name, gx, gy), (c, m, b, bucket) in top:
        print(f"  {m:9.3f} {b:8.3f} {c:7.1f} {b / c * 1e3:8.1f}  {bucket:<16} {name} [{gx}x{gy}]")
    other = sorted({name for (name, _, _), e in r["kernels"].items() if e[3] == "other"})
    if other:
        print(f"\n  unbucketed ('other'): {other}")


def write_csv(r, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "name", "gridX", "gridY", "bucket", "count_per_step",
                    "marginal_ms_per_step", "busy_ms_per_step"])
        for key, v in (("span", r["span"]), ("gap", r["gap"]), ("host_gap", r["host"])):
            w.writerow(["total", key, "", "", "", "", f"{v:.4f}", ""])
        for name, (c, m, b) in sorted(r["buckets"].items(), key=lambda x: -x[1][1]):
            w.writerow(["bucket", name, "", "", name, f"{c:.2f}", f"{m:.4f}", f"{b:.4f}"])
        for (name, gx, gy), (c, m, b, bucket) in sorted(r["kernels"].items(), key=lambda x: -x[1][1]):
            w.writerow(["kernel", name, gx, gy, bucket, f"{c:.2f}", f"{m:.4f}", f"{b:.4f}"])


def diff(a, b):
    print(f"A = {a['path']}\nB = {b['path']}")
    print(f"\n  {'':<18} {'A marg':>8} {'B marg':>8} {'delta':>8} {'delta busy':>10}")
    for key in ("span", "gap", "host"):
        print(f"  {key:<18} {a[key]:8.3f} {b[key]:8.3f} {b[key] - a[key]:+8.3f}")
    zero = (0, 0, 0)
    names = set(a["buckets"]) | set(b["buckets"])
    for name in sorted(names, key=lambda k: -abs(b["buckets"].get(k, zero)[1] - a["buckets"].get(k, zero)[1])):
        x, y = a["buckets"].get(name, zero), b["buckets"].get(name, zero)
        print(f"  {name:<18} {x[1]:8.3f} {y[1]:8.3f} {y[1] - x[1]:+8.3f} {y[2] - x[2]:+10.3f}")
    # Kernels by name: a grid that scales with context would otherwise appear
    # as one kernel vanishing and another appearing.
    def by_name(r):
        out = collections.defaultdict(lambda: [0.0, 0.0])
        for (name, _, _), (_, m, busy, _) in r["kernels"].items():
            out[name][0] += m
            out[name][1] += busy
        return out
    ka, kb = by_name(a), by_name(b)
    print(f"\n  top 15 kernels by |delta marginal|\n  {'A':>8} {'B':>8} {'delta':>8} {'delta busy':>10}")
    for name in sorted(set(ka) | set(kb), key=lambda k: -abs(kb[k][0] - ka[k][0]))[:15]:
        print(f"  {ka[name][0]:8.3f} {kb[name][0]:8.3f} {kb[name][0] - ka[name][0]:+8.3f} "
              f"{kb[name][1] - ka[name][1]:+10.3f}  {name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", nargs="*")
    ap.add_argument("--diff", action="store_true", help="compare two traces")
    ap.add_argument("--steps", type=int, default=32, help="analyse the last N steps")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--csv")
    ap.add_argument("--log", help="ctxbench stdout, for the ms/step cross-check")
    ap.add_argument("--marker", help="regex on kernel names that ends a step (default: the lm_head launch)")
    ap.add_argument("--gap-us", type=float, default=150.0)
    ap.add_argument("--allow-eager", action="store_true")
    args = ap.parse_args()
    if len(args.trace) != (2 if args.diff else 1):
        ap.error("give one trace, or two with --diff")
    if args.diff:
        diff(analyse(args.trace[0], args), analyse(args.trace[1], args))
        return
    r = analyse(args.trace[0], args)
    report(r, args)
    if args.csv:
        write_csv(r, args.csv)


if __name__ == "__main__":
    main()
