#!/usr/bin/env python3
"""Tests for the check registry, impact planner and the gate's plan slice (#267, #265)."""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REAL_ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import gate_plan as gp  # noqa: E402
import gate_models as gm  # noqa: E402


class GatePlanTest(unittest.TestCase):
    def setUp(self):
        tmp = os.path.join(REAL_ROOT, "tmp")
        os.makedirs(tmp, exist_ok=True)
        self.tmp = self.enterContext(tempfile.TemporaryDirectory(dir=tmp, prefix="gate-plan-tests-"))
        self.reg = gp.load_registry(REAL_ROOT)

    def plans(self, paths, **kw):
        return gp.build_plan(REAL_ROOT, paths, registry=self.reg, **kw)

    def test_registry_schema_and_dispositions(self):
        entries = self.reg["checks"]
        ids = [e["id"] for e in entries]
        self.assertEqual(len(ids), len(set(ids)))
        for e in entries:
            for f in ("stage", "title", "tier", "estimate_s", "gpu", "command", "negative_control"):
                self.assertIn(f, e)
            if e["tier"] in ("manual", "retired"):
                self.assertTrue(e["disposition"], e["id"])
        self.assertTrue(any(e["tier"] == "full" for e in entries))
        self.assertTrue(any(e["tier"] == "manual" for e in entries))
        self.assertEqual(self.reg["reference_revision"], "39b3285b101bc30659747d0a1a3ffe8ff58fb2d8")

    def test_every_current_row_and_metric_is_covered(self):
        """No silent coverage gap: every row the gate builders produce and every
        baseline metric matches a registry entry."""
        import test_gate_models as tg
        mod = tg.gate_module()
        g = mod.Gate.__new__(mod.Gate)
        g.dir = "<run>"
        rows = {("fast", lbl) for _, lbl, _ in g.tiny_items() + g.gpu_test_items()}
        rows |= {("cpu", lbl) for _, lbl, _ in g.cpu_items()}
        rows |= {("unit", lbl) for _, lbl, _ in g.unit_items()}
        rows |= {("sanitize", f"memcheck {n}") for n in mod.SANITIZE_MEMCHECK}
        rows |= {("sanitize", f"racecheck {n}") for n in mod.SANITIZE_RACECHECK}
        rows.add(("build", "cargo build --release"))
        rows |= {tuple(r) for r in tg.EXPECTED_ROWS}
        rows.add(("perf", "all metrics"))
        for r in gm.matrix_rows(gm.load_models(REAL_ROOT)):
            for spec in r["cells"].values():
                for e in spec["evidence"]:
                    if e[0] in ("check", "ref"):
                        rows.add((e[1], e[2]))
        missing = [(st, name) for st, name in sorted(rows)
                   if not any(e["stage"] == st and any(__import__("re").fullmatch(p, name) for p in e["match"])
                              for e in self.reg["checks"])]
        self.assertEqual(missing, [])
        metrics = json.load(open(os.path.join(REAL_ROOT, "bench/baseline.json")))["metrics"]
        for k in metrics:
            self.assertTrue(any(e["stage"] == "perf" and
                                any(__import__("re").fullmatch(p, k) for p in e["metrics"])
                                for e in self.reg["checks"]), k)

    def test_docs_only_plan_is_cheap_and_deterministic(self):
        p = self.plans(["docs/bench/README.md", "README.md"])
        self.assertTrue(p["doc_only"])
        self.assertFalse(p["gpu"])
        self.assertEqual([c["id"] for c in p["checks"]], ["docs.references", "docs.headline"])
        self.assertFalse(p["complete"])
        self.assertLess(p["estimate_s"], 10)
        self.assertEqual(p, self.plans(["README.md", "docs/bench/README.md"]))
        self.assertEqual(json.dumps(p, sort_keys=True), json.dumps(self.plans(["README.md", "docs/bench/README.md"]), sort_keys=True))

    def test_model_local_plan_selects_only_affected_model(self):
        p = self.plans(["crates/tenyak-engine/src/arch/qwen4/runner.rs"])
        ids = [c["id"] for c in p["checks"]]
        for want in ("build.cargo", "unit.core", "fast.qwen", "correct.qwen.arch", "exact.qwen", "perf.qwen_bf16"):
            self.assertIn(want, ids)
        for forbidden in ("fast.inkling", "fast.nemochonk", "correct.qwen.vision", "perf.inkling", "perf.nemochonk"):
            self.assertNotIn(forbidden, ids)
        self.assertFalse(p["escalated"])
        self.assertEqual(p["budget_s"], 900)
        self.assertTrue(p["within_budget"])
        self.assertTrue(all(c["reason"] for c in p["checks"]))

    def test_golden_ownership_follows_model(self):
        p = self.plans(["tools/oracle/goldens/tiny-inkling2-bf16-w4a4/forward.safetensors"])
        ids = {c["id"] for c in p["checks"]}
        self.assertIn("fast.inkling", ids)
        self.assertNotIn("fast.qwen", ids)
        p2 = self.plans(["tools/oracle/goldens/tiny-bf16/forward.safetensors"])
        self.assertIn("fast.qwen", {c["id"] for c in p2["checks"]})
        self.assertNotIn("fast.inkling", {c["id"] for c in p2["checks"]})

    def test_tooling_plan_selects_build_and_measured_costs_feed_feasibility(self):
        p = self.plans(["tools/release"])
        self.assertIn("build.cargo", {c["id"] for c in p["checks"]})
        q = self.plans(["crates/tenyak-engine/src/arch/qwen4/runner.rs"])
        perf = next(c for c in q["checks"] if c["id"] == "perf.qwen_bf16")
        self.assertIsNotNone(perf["measured_s"])
        self.assertEqual(perf["estimate_s"], perf["measured_s"])
        self.assertTrue(q["within_budget"])
        self.assertIn("multi_4x_dflash_tps", q["selected_metrics"])
        self.assertTrue(any(k.startswith("multi_1x_") for k in q["selected_metrics"]))
        self.assertFalse(any(k.startswith("multi_2x_") for k in q["selected_metrics"]))

    def test_over_budget_pr_refuses_before_running(self):
        cmd = [sys.executable, os.path.join(REAL_ROOT, "tools", "gate"), "pr",
               "--paths", "kernels/ty_common.cuh", "--run"]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=REAL_ROOT)
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("refusing to execute", r.stderr)

    def test_kvpool_change_includes_pool_check(self):
        p = self.plans(["crates/tenyak-engine/src/kvpool.rs"])
        self.assertIn("correct.qwen.kvpool", {c["id"] for c in p["checks"]})

    def test_benchmark_change_escalates_over_budget(self):
        p = self.plans(["bench/baseline.json"])
        self.assertTrue(p["requires_full_request"])
        self.assertFalse(p["within_budget"])
        shared = next(c for c in p["checks"] if c["id"] == "perf.shared")
        self.assertGreater(shared["estimate_s"], 900)

    def test_shared_kernel_plan_escalates_all_models_and_sanitizer(self):
        p = self.plans(["crates/tenyak-engine/src/scheduler/mod.rs"])
        ids = [c["id"] for c in p["checks"]]
        self.assertTrue(p["escalated"])
        self.assertEqual(p["budget_s"], 1800)
        for want in ("fast.qwen", "fast.inkling", "fast.nemochonk", "sanitize.sched",
                     "correct.qwen.spec", "inkling.correct", "nemochonk.correct",
                     "perf.qwen_bf16", "perf.inkling", "perf.nemochonk"):
            self.assertIn(want, ids)
        # when the broad shared slice exceeds 30 min it must say so explicitly
        if not p["within_budget"]:
            self.assertTrue(p["requires_full_request"])
            self.assertIn("exceeds the routine budget", gp.render_plan(p))
        self.assertIn("shared runtime/kernel", gp.render_plan(p))

    def test_shared_kernel_common_has_real_correctness_exactness_perf(self):
        p = self.plans(["kernels/ty_common.cuh"])
        ids = {c["id"] for c in p["checks"]}
        for want in ("fast.qwen", "fast.inkling", "fast.nemochonk", "correct.qwen.arch",
                     "inkling.correct", "nemochonk.correct", "exact.qwen",
                     "inkling.exact", "nemochonk.exact", "perf.qwen_bf16",
                     "perf.inkling", "perf.nemochonk"):
            self.assertIn(want, ids)
        self.assertTrue(any(c["stage"] == "perf" for c in p["checks"]))

    def test_serving_plan_selects_serve_and_mixed_perf(self):
        p = self.plans(["crates/tenyak-serve/src/http.rs"])
        ids = {c["id"] for c in p["checks"]}
        for want in ("build.cargo", "unit.core", "fast.shared", "serve.correct", "serve.perf"):
            self.assertIn(want, ids)
        self.assertTrue(any(c["stage"] == "perf" for c in p["checks"]))

    def test_protected_reference_selects_model_exactness(self):
        p = self.plans(["bench/ref/inkling_multi-1x/0.out"])
        ids = {c["id"] for c in p["checks"]}
        self.assertIn("inkling.exact", ids)
        self.assertIn("bench/ref/inkling_multi-1x/0.out", p["approval_required"])

    def test_semantic_architecture_ownership(self):
        def ids_for(stage, name):
            return {e["id"] for e in self.reg["checks"] if e["stage"] == stage and
                    any(__import__("re").fullmatch(p, name) for p in e["match"])}
        self.assertEqual(ids_for("fast", "inkattncheck"), {"fast.inkling"})
        self.assertEqual(ids_for("fast", "inkmoedcheck"), {"fast.inkling"})
        self.assertEqual(ids_for("fast", "inkling GPU tests (engine)"), {"fast.inkling"})
        self.assertEqual(ids_for("fast", "forwardcheck tiny Inkling"), {"fast.inkling"})
        self.assertEqual(ids_for("fast", "forwardcheck tiny NemoChonk"), {"fast.nemochonk"})
        self.assertNotIn("fast.qwen", ids_for("fast", "inkattncheck"))
        self.assertEqual(ids_for("sanitize", "memcheck inkattncheck"), {"sanitize.inkling"})
        self.assertEqual(ids_for("sanitize", "memcheck forwardcheck tiny NemoChonk"), {"sanitize.nemochonk"})
        self.assertEqual(ids_for("fast", "serve_e2e tiny"), {"fast.shared"})

    def test_unknown_path_fails_broad(self):
        p = self.plans(["some/new/unknown.file"])
        self.assertEqual(p["unknown_paths"], ["some/new/unknown.file"])
        ids = {c["id"] for c in p["checks"]}
        self.assertIn("fast.qwen", ids)
        self.assertIn("fast.inkling", ids)
        self.assertIn("fast.nemochonk", ids)
        self.assertTrue(p["escalated"])

    def test_protected_paths_need_approval(self):
        p = self.plans(["bench/baseline.json"])
        self.assertIn("bench/baseline.json", p["approval_required"])
        self.assertIn("approval: maintainer required", gp.render_plan(p))

    def test_full_plan_is_complete(self):
        p = self.plans([], tier="full")
        self.assertTrue(p["complete"])
        self.assertEqual(p["budget_s"], 7200)
        self.assertIn("prereqs", p["checks"][0])
        ids = {c["id"] for c in p["checks"]}
        self.assertNotIn("manual.real-prefix-faults", ids)
        self.assertIn("sanitize.shared", ids)
        self.assertIn("correct.qwen.prefix", ids)
        self.assertIn("nemochonk.long", ids)

    def test_changed_paths_includes_untracked_and_both_rename_sides(self):
        root = os.path.join(self.tmp, "repo")
        os.makedirs(root)
        git = lambda *a: subprocess.run(["git", "-C", root, *a], capture_output=True, text=True, check=True,
                                        env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                                             "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"})
        git("init", "-q", "-b", "main")
        os.makedirs(os.path.join(root, "docs"))
        open(os.path.join(root, "docs", "a.md"), "w").write("a\n")
        git("add", "docs/a.md")
        git("commit", "-q", "-m", "base")
        git("checkout", "-q", "-b", "topic")
        git("mv", "docs/a.md", "docs/b.md")
        open(os.path.join(root, "docs", "new.md"), "w").write("new\n")
        git("add", "docs/b.md")
        git("commit", "-q", "-m", "rename")
        open(os.path.join(root, "docs", "untracked.md"), "w").write("u\n")
        paths = gp.changed_paths(root, "main", diff=True)
        self.assertEqual(set(paths), {"docs/a.md", "docs/b.md", "docs/new.md", "docs/untracked.md"})
        with self.assertRaises(gp.PlanError):
            gp.changed_paths(root, "nope", diff=True)

    def test_cli_json_and_no_side_effects(self):
        cmd = [sys.executable, os.path.join(REAL_ROOT, "tools", "gate_plan.py"),
               "--paths", "docs/bench/README.md", "--json"]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=REAL_ROOT)
        self.assertEqual(r.returncode, 0, r.stderr)
        p = json.loads(r.stdout)
        self.assertFalse(p["gpu"])
        self.assertEqual([c["id"] for c in p["checks"]], ["docs.references", "docs.headline"])

    def test_plan_slice_filters_gate_rows_and_perf_metrics(self):
        """The gate's wants() filters rows; a perf plan selects only requested metrics."""
        import test_gate_models as tg
        mod = tg.gate_module()
        args = types.SimpleNamespace(stages=["unit"], update_baseline=False, merge_baseline=False,
                                     allow_drift=False, base=None, no_build=True, lanes=1, metrics=None,
                                     baseline_file=None, allow_env=False,
                                     selected_rows={"unit": ["doc references resolve"]})
        g = mod.Gate(args)
        self.assertTrue(g.wants("unit", "doc references resolve"))
        self.assertFalse(g.wants("unit", "clippy warning-free"))
        self.assertTrue(g.wants("perf", "all metrics") is False)
        args.selected_rows = {"perf": ["all metrics"]}
        g2 = mod.Gate(args)
        self.assertTrue(g2.wants("perf", "decode_8k_ms"))
        self.assertTrue(g2.wants("perf", "all metrics"))

    def test_failed_unselected_row_is_kept_and_missing_plan_evidence_fails(self):
        import test_gate_models as tg
        mod = tg.gate_module()
        args = types.SimpleNamespace(stages=["unit"], update_baseline=False, merge_baseline=False,
                                     allow_drift=False, base=None, no_build=True, lanes=1, metrics=None,
                                     baseline_file=None, allow_env=False,
                                     selected_rows={"unit": ["doc references resolve"]})
        g = mod.Gate(args)
        g.check("unit", "quiet window", False, "failed")
        g.check("unit", "clippy warning-free", True, "ok")
        self.assertIn(("unit", "quiet window", False, "failed"), g.checks)
        self.assertFalse(any(n == "clippy warning-free" for _, n, _, _ in g.checks))
        # a plan entry with no produced evidence becomes a failed row at finish
        g.plan_meta = {"checks": [{"id": "docs.references", "stage": "unit", "rows": ["doc references resolve"],
                                   "metrics": []}], "complete": False}
        g.selected_rows = None
        g.dir = os.path.join(self.tmp, "run")
        os.makedirs(os.path.join(g.dir, "logs"), exist_ok=True)
        g.stages, g.stage_wall, g.steps, g.metrics, g.metric_rows = ["unit"], {"unit": 1.0}, [], {}, []
        with contextlib.redirect_stdout(io.StringIO()):
            rc = g.finish("a" * 40, True, 0)
        self.assertEqual(rc, 1)
        self.assertTrue(any("plan evidence missing: docs.references" in n and not ok for _, n, ok, _ in g.checks))

    def test_costs_summarizer(self):
        report = os.path.join(self.tmp, "report.json")
        data = {"head": "a" * 40, "stage_wall": {"unit": 60.0},
                "checks": [["unit", "x", True, "ok"]],
                "steps": [{"stage": "unit", "name": "x", "secs": 60.0},
                          {"stage": "fast", "name": "x", "secs": 30.0}]}
        with open(report, "w") as f:
            json.dump(data, f)
        r = subprocess.run([sys.executable, os.path.join(REAL_ROOT, "tools", "gate-costs"), report, "--json"],
                           capture_output=True, text=True, cwd=REAL_ROOT)
        self.assertEqual(r.returncode, 0, r.stderr)
        s = json.loads(r.stdout)["current"]
        self.assertEqual(s["total_min"], 1.0)
        self.assertEqual(s["duplicate_names_across_stages"][0]["name"], "x")
        self.assertEqual(s["top_steps"][0]["secs"], 60.0)
        # --write refuses a partial report inventory
        out = os.path.join(self.tmp, "costs.json")
        w = subprocess.run([sys.executable, os.path.join(REAL_ROOT, "tools", "gate-costs"),
                            report, "--write", out], capture_output=True, text=True, cwd=REAL_ROOT)
        self.assertEqual(w.returncode, 2)
        self.assertIn("incomplete report", w.stderr)
        self.assertFalse(os.path.exists(out))


if __name__ == "__main__":
    unittest.main(verbosity=2)
