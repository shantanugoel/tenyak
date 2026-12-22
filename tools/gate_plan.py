#!/usr/bin/env python3
"""Impact-based gate planning over the executable check registry (issues #267, #265).

The registry is `bench/checks.toml`; this module only validates it, maps changed
paths to its entries and returns a deterministic plan.  Execution stays in
`tools/gate`, which filters its existing recipes by the plan's row patterns.
"""
import fnmatch
import json
import os
import re
import subprocess
import sys
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGISTRY = "bench/checks.toml"
TIERS = ("pr", "full", "release", "manual", "retired")
DOC_PATHS = ("README.md", "AGENTS.md", "CONTRIBUTING.md", "LICENSE", "docs/**", ".github/**")
DEFAULT_BASE = "main"


class PlanError(Exception):
    pass


def _rel(path):
    return path.replace(os.sep, "/")


def load_registry(root=ROOT):
    path = os.path.join(root, REGISTRY)
    try:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as x:
        raise PlanError(f"{REGISTRY}: {x}") from None
    if raw.get("version") != 1:
        raise PlanError(f"{REGISTRY}: version must be 1")
    checks = raw.get("check")
    if not isinstance(checks, list) or not checks:
        raise PlanError(f"{REGISTRY}: [[check]] entries are required")
    out, ids = [], set()
    for i, c in enumerate(checks):
        key = f"[[check]][{i}]"
        if not isinstance(c, dict):
            raise PlanError(f"{REGISTRY}: {key} must be a table")
        cid = c.get("id")
        if not isinstance(cid, str) or not cid:
            raise PlanError(f"{REGISTRY}: {key}.id is required")
        if cid in ids:
            raise PlanError(f"{REGISTRY}: duplicate check id {cid!r}")
        ids.add(cid)
        for f in ("title", "stage", "tier"):
            if not isinstance(c.get(f), str) or not c[f]:
                raise PlanError(f"{REGISTRY}: {cid}.{f} is required")
        if c["tier"] not in TIERS:
            raise PlanError(f"{REGISTRY}: {cid}.tier must be one of {TIERS}")
        for field in ("match", "metrics", "owns"):
            vals = c.get(field, [])
            if not isinstance(vals, list) or not all(isinstance(v, str) and v for v in vals):
                raise PlanError(f"{REGISTRY}: {cid}.{field} must be a string array")
        for field in ("match", "metrics"):
            for p in c.get(field, []):
                try:
                    re.compile(p)
                except re.error as x:
                    raise PlanError(f"{REGISTRY}: {cid}.{field} {p!r}: {x}") from None
        for f in ("estimate_s", "mem_gib"):
            v = c.get(f, 0)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0:
                raise PlanError(f"{REGISTRY}: {cid}.{f} must be a non-negative number")
        if not isinstance(c.get("gpu", False), bool):
            raise PlanError(f"{REGISTRY}: {cid}.gpu must be a boolean")
        if c["tier"] in ("manual", "retired") and not c.get("disposition"):
            raise PlanError(f"{REGISTRY}: {cid}.disposition is required for tier {c['tier']}")
        out.append({
            "id": cid, "title": c["title"], "stage": c["stage"], "tier": c["tier"],
            "match": list(c.get("match", [])), "metrics": list(c.get("metrics", [])),
            "owns": list(c.get("owns", [])), "docs_only": bool(c.get("docs_only", False)),
            "surfaces": list(c.get("surfaces", [])), "models": list(c.get("models", [])),
            "gpu": bool(c.get("gpu", False)), "mem_gib": c.get("mem_gib", 0),
            "estimate_s": c.get("estimate_s", 0), "prereqs": list(c.get("prereqs", [])),
            "command": c.get("command", ""), "negative_control": c.get("negative_control", ""),
            "disposition": c.get("disposition", ""),
        })
    policy = raw.get("policy", {})
    return {
        "checks": out,
        "policy": {
            "protected": list(policy.get("protected", [])),
            "budgets_s": dict(policy.get("budgets_s", {})),
            "shared_paths": list(policy.get("shared_paths", [])),
        },
        "reference_revision": raw.get("reference_revision", ""),
        "costs_file": raw.get("costs_file", ""),
    }


def _git(root, *args):
    p = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True)
    return p.returncode, p.stdout.strip()


def changed_paths(root, base=None, diff=True):
    """Changed paths from merge-base(base, HEAD) through the working tree, including
    untracked files and both sides of a rename.  Returns sorted repo-relative paths."""
    if not diff:
        return []
    base = base or DEFAULT_BASE
    rc, _ = _git(root, "rev-parse", "--verify", base + "^{commit}")
    if rc != 0:
        raise PlanError(f"base {base!r} is not a commit in this checkout")
    rc, merge = _git(root, "merge-base", base, "HEAD")
    if rc != 0 or not merge:
        raise PlanError(f"base {base!r} has no merge base with HEAD")
    rc, out = _git(root, "diff", "--name-only", "--no-renames", "--diff-filter=ACDMRTUXB", "-z", merge)
    if rc != 0:
        raise PlanError(f"git diff against {base!r} failed")
    paths = {p for p in out.split("\0") if p}
    # `git diff <merge>` compares the merge base to the working tree, so staged and
    # unstaged edits are already included; add untracked files explicitly.
    rc, out = _git(root, "ls-files", "--others", "--exclude-standard", "-z")
    if rc == 0:
        paths.update(p for p in out.split("\0") if p)
    return sorted(paths)


def _match_any(path, patterns):
    return any(fnmatch.fnmatchcase(path, pat) for pat in patterns)


def is_docs_only(paths):
    return bool(paths) and all(_match_any(p, DOC_PATHS) for p in paths)


def _entry_selected_for_paths(entry, paths):
    return [p for p in paths if _match_any(p, entry["owns"])]


def _metric_keys(root, entry, plan_tier="pr"):
    """Concrete baseline metric keys matched by this entry's metric patterns.

    For a PR plan the selection is intersected with the regression suite and its
    gate dimensions in bench/workloads.toml, so the routine plan runs only the
    declared 1x/4x/length subset; a full plan keeps every matched key.
    """
    try:
        with open(os.path.join(root, "bench", "baseline.json"), encoding="utf-8") as f:
            metrics = json.load(f).get("metrics", {})
    except (OSError, ValueError):
        metrics = {}
    keys = [k for k in sorted(metrics) if any(re.fullmatch(p, k) for p in entry["metrics"])]
    if entry.get("stage") != "perf" or plan_tier != "pr":
        return keys
    try:
        with open(os.path.join(root, "bench", "results.json"), encoding="utf-8") as f:
            results = json.load(f).get("results", {})
        with open(os.path.join(root, "bench", "workloads.toml"), "rb") as f:
            suites = tomllib.load(f)["suites"]["regression"]
    except (OSError, ValueError, KeyError, tomllib.TOMLDecodeError):
        return keys
    out = []
    for k in keys:
        r = results.get(f"baseline.{k}", {})
        if (r.get("workload") in suites.get("workloads", [])
                and r.get("length") in suites.get("lengths", [])
                and r.get("streams") in suites.get("streams", [])):
            out.append(k)
    return out


def build_plan(root=ROOT, paths=(), base=None, tier="pr", registry=None, diff=False):
    if tier not in ("pr", "full"):
        raise PlanError("plan tier must be pr or full (release runs use the full/release path)")
    reg = registry or load_registry(root)
    entries = reg["checks"]
    paths = sorted({_rel(p) for p in paths})
    all_entries = [e for e in entries if e["tier"] not in ("manual", "retired")]
    docs_only = is_docs_only(paths)
    selected, reasons, unknown = [], {}, []

    if tier == "full":
        chosen = all_entries
        for e in chosen:
            reasons[e["id"]] = "full gate requested (all current checks)"
    elif not paths:
        chosen = [e for e in all_entries if e["docs_only"]]
        for e in chosen:
            reasons[e["id"]] = "no changed paths: cheap docs checks"
    elif docs_only:
        chosen = [e for e in all_entries if e["docs_only"]]
        for e in chosen:
            hit = _entry_selected_for_paths(e, paths)
            reasons[e["id"]] = "docs-only change: " + (", ".join(hit[:3]) or "all docs")
    else:
        chosen = []
        for e in all_entries:
            if e["tier"] not in ("pr", "full"):
                continue
            if e["tier"] == "full" and e["id"] != "correct.qwen.kvpool":
                continue
            hit = _entry_selected_for_paths(e, paths)
            if hit:
                chosen.append(e)
                shown = ", ".join(hit[:3]) + (" …" if len(hit) > 3 else "")
                reasons[e["id"]] = f"changed path matches owns: {shown}"
        # A path owned only by the broad catch-all build/unit entries is unknown:
        # fail broad, never silently skip.
        for p in paths:
            specific = any(e["tier"] == "pr" and e["owns"] != ["**"] and _match_any(p, e["owns"])
                           for e in all_entries)
            if not specific:
                unknown.append(p)
        if unknown:
            chosen = [e for e in all_entries if e["tier"] in ("pr", "full")]
            reasons = {e["id"]: "unknown path triggers broad checks: " + ", ".join(unknown[:3])
                       for e in chosen}
        # Shared runtime/kernel paths affect every architecture: make the cross-model
        # tiny and scheduler sanitizer coverage explicit even if a path's owners are narrow.
        shared_hits = sorted({p for p in paths for pat in reg["policy"].get("shared_paths", [])
                              if fnmatch.fnmatchcase(p, pat)})
        if shared_hits and not unknown:
            chosen_ids = {e["id"] for e in chosen}
            extra_ids = (
                "fast.shared", "fast.qwen", "fast.inkling", "fast.nemochonk",
                "sanitize.pr_smoke", "sanitize.sched",
                "correct.qwen.arch", "correct.qwen.kv", "correct.qwen.kvpool", "serve.correct", "serve.perf",
                "inkling.correct", "nemochonk.correct",
                "exact.qwen", "inkling.exact", "nemochonk.exact", "fp8.checkpoint",
                "perf.qwen_bf16", "perf.qwen_fp8", "perf.inkling", "perf.nemochonk",
            )
            for e in all_entries:
                if (e["id"] in extra_ids and e["id"] not in chosen_ids and
                        (e["tier"] == "pr" or e["id"] == "correct.qwen.kvpool")):
                    chosen.append(e)
                    reasons[e["id"]] = "shared runtime/kernel escalation: " + ", ".join(shared_hits[:3])

    # Deduplicate and order deterministically by registry order.
    chosen_ids = {e["id"] for e in chosen}
    chosen = [e for e in entries if e["id"] in chosen_ids]
    selected_rows, selected_metrics, selected_metric_patterns = {}, [], []
    metric_keys_by_id = {}
    for e in chosen:
        if e["match"]:
            selected_rows.setdefault(e["stage"], []).extend(e["match"])
        if e["metrics"]:
            keys = _metric_keys(root, e, tier)
            metric_keys_by_id[e["id"]] = keys
            selected_metric_patterns.extend(e["metrics"])
            selected_metrics.extend(keys)
    for st in selected_rows:
        # dedupe, keep order
        selected_rows[st] = list(dict.fromkeys(selected_rows[st]))
    selected_metrics = sorted(set(selected_metrics))

    measured = {}
    if reg.get("costs_file"):
        try:
            with open(os.path.join(root, reg["costs_file"]), encoding="utf-8") as f:
                costs = json.load(f)
            measured = costs.get("entry_times_s", {})
        except (OSError, ValueError):
            measured = {}
    affected_models = sorted({m for e in chosen for m in e["models"]})
    gpu = any(e["gpu"] for e in chosen)
    mem_gib = max([e["mem_gib"] for e in chosen] or [0])
    # `fast` runs its items in parallel lanes, so its slice estimate is the slowest
    # lane; the other stages run their selected entries serially.
    stage_estimates = {}
    estimates = {}
    perf_parts = [x for x in entries if x["stage"] == "perf" and x["id"] != "perf.shared"]
    for e in chosen:
        m = measured.get(e["id"])
        st = e["stage"]
        # `fast` step totals overlap across parallel lanes; use its calibrated lane
        # estimate for feasibility while still reporting measured_s.
        v = float(m) if m is not None and st != "fast" else float(e["estimate_s"])
        if e["id"] == "perf.shared" and m is None:
            v = sum(float(measured.get(x["id"])) if measured.get(x["id"]) is not None
                    else float(x["estimate_s"]) for x in perf_parts)
        estimates[e["id"]] = v
        if st == "fast":
            stage_estimates[st] = max(stage_estimates.get(st, 0.0), v)
        elif st != "perf":
            stage_estimates[st] = stage_estimates.get(st, 0.0) + v
    perf_chosen = [e for e in chosen if e["stage"] == "perf"]
    if perf_chosen:
        if any(e["id"] == "perf.shared" for e in perf_chosen):
            perf_est = estimates.get("perf.shared", 0.0)
        else:
            perf_est = sum(estimates.get(e["id"], 0.0) for e in perf_chosen)
        stage_estimates["perf"] = perf_est
    estimate_s = sum(stage_estimates.values())
    protected = sorted({p for pat in reg["policy"]["protected"] for p in paths
                        if fnmatch.fnmatchcase(p, pat)})
    shared_hits = sorted({p for p in paths for pat in reg["policy"].get("shared_paths", [])
                          if fnmatch.fnmatchcase(p, pat)})
    shared = bool(shared_hits) or any(e["tier"] == "full" and e["gpu"] for e in chosen)
    budgets = reg["policy"]["budgets_s"]
    budget = budgets.get("full" if tier == "full" else ("shared_kernel" if shared else "pr"), 900)
    complete = tier == "full"
    return {
        "base": base,
        "tier": tier,
        "paths": paths,
        "doc_only": docs_only,
        "unknown_paths": unknown,
        "checks": [{
            "id": e["id"], "title": e["title"], "stage": e["stage"], "tier": e["tier"],
            "gpu": e["gpu"], "mem_gib": e["mem_gib"],
            "estimate_s": round(estimates.get(e["id"], e["estimate_s"]), 1),
            "registry_estimate_s": e["estimate_s"],
            "measured_s": measured.get(e["id"]),
            "models": e["models"], "rows": e["match"], "metrics": e["metrics"],
            "selected_metric_keys": metric_keys_by_id.get(e["id"]),
            "prereqs": e["prereqs"], "reason": reasons.get(e["id"], ""),
            "command": e["command"], "negative_control": e["negative_control"],
        } for e in chosen],
        "selected_rows": selected_rows,
        "selected_metric_patterns": list(dict.fromkeys(selected_metric_patterns)),
        "selected_metrics": selected_metrics,
        "affected_models": affected_models,
        "gpu": gpu,
        "mem_gib": mem_gib,
        "estimate_s": round(estimate_s, 1),
        "stage_estimates_s": {k: round(v, 1) for k, v in stage_estimates.items()},
        "budget_s": budget,
        "within_budget": estimate_s <= budget,
        "requires_full_request": estimate_s > budget,
        "escalated": shared,
        "shared_paths": shared_hits,
        "approval_required": protected,
        "complete": complete,
        "reference_revision": reg["reference_revision"],
    }


def render_plan(plan):
    head = (f"plan: tier {plan['tier']}, {len(plan['checks'])} check(s), "
            f"estimate {plan['estimate_s']:.0f} s / budget {plan['budget_s']} s "
            f"({'ok' if plan['within_budget'] else 'OVER'}), "
            f"gpu {'yes' if plan['gpu'] else 'no'}, "
            f"complete {'yes' if plan['complete'] else 'no'}")
    if plan.get("base"):
        head += f", base {plan['base']}"
    lines = [head]
    if plan["paths"]:
        lines.append("changed: " + (", ".join(plan["paths"][:8]) + (" …" if len(plan["paths"]) > 8 else "")))
    if plan["doc_only"]:
        lines.append("scope: docs-only (no GPU, no cargo build)")
    if plan.get("requires_full_request"):
        lines.append("escalation: plan exceeds the routine budget; request the full gate or a maintainer-approved slice")
    if plan.get("shared_paths"):
        lines.append("escalation: shared runtime/kernel paths -> shared-kernel budget: " + ", ".join(plan["shared_paths"][:5]))
    if plan["unknown_paths"]:
        lines.append("escalation: unknown path ownership -> broad checks: " + ", ".join(plan["unknown_paths"][:5]))
    if plan["approval_required"]:
        lines.append("approval: maintainer required for " + ", ".join(plan["approval_required"]))
    lines += ["", "| check | stage | tier | gpu | s | reason |", "|---|---|---|---|---:|---|"]
    for c in plan["checks"]:
        lines.append(f"| {c['id']} | {c['stage']} | {c['tier']} | {'yes' if c['gpu'] else 'no'} | "
                     f"{c['estimate_s']:.0f} | {c['reason']} |")
    return "\n".join(lines)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="tools/gate plan")
    p.add_argument("--base", default=DEFAULT_BASE)
    p.add_argument("--diff", action="store_true", help="plan from git diff against --base")
    p.add_argument("--paths", nargs="*", default=[], help="explicit changed repo-relative paths")
    p.add_argument("--tier", choices=("pr", "full"), default="pr")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    try:
        paths = changed_paths(ROOT, a.base, diff=a.diff) if a.diff else a.paths
        plan = build_plan(ROOT, paths, base=a.base if a.diff else None, tier=a.tier, diff=a.diff)
    except PlanError as x:
        print(f"gate plan: {x}", file=sys.stderr)
        return 2
    print(json.dumps(plan, indent=2, sort_keys=True) if a.json else render_plan(plan))
    return 0 if plan["within_budget"] else 1


if __name__ == "__main__":
    sys.exit(main())
