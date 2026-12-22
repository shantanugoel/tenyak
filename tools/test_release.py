#!/usr/bin/env python3
"""Tests for `tools/release` (issue #129).

CPU only, no GPU, no lease, no network: every case runs against a disposable
Git root under `tmp/` holding copies of the manifest, baseline and headlines
plus synthetic gate `report.json` and maxctx `summary.json` fixtures.
"""

import contextlib
import copy
import importlib.machinery
import importlib.util
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REAL_ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import gate_models as gm  # noqa: E402

_LOADER = importlib.machinery.SourceFileLoader("release_under_test", os.path.join(REAL_ROOT, "tools", "release"))
_SPEC = importlib.util.spec_from_loader("release_under_test", _LOADER)
REL = importlib.util.module_from_spec(_SPEC)
_LOADER.exec_module(REL)


class ReleaseTest(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        tmp = os.path.join(REAL_ROOT, "tmp")
        os.makedirs(tmp, exist_ok=True)
        self.tmp = self.enterContext(tempfile.TemporaryDirectory(dir=tmp, prefix="release-tests-"))
        self.catalog = gm.load_models(REAL_ROOT)
        self.report = self.make_report()
        self.summaries = {}

    def git(self, root, *args):
        env = {**os.environ, "GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test@test",
               "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "test@test"}
        p = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, env=env)
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout.strip()

    def make_tree(self, name="root"):
        root = os.path.join(self.tmp, name)
        for rel in ("bench/models.toml", "bench/baseline.json", "bench/headlines.toml", "bench/checks.toml",
                    "bench/check-costs.json", "bench/check-inventory.json", "bench/results.json"):
            os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
            shutil.copy2(os.path.join(REAL_ROOT, rel), os.path.join(root, rel))
        os.makedirs(os.path.join(root, "tools"), exist_ok=True)
        with open(os.path.join(root, "tools", "readme-numbers"), "w") as f:
            f.write("import sys\nprint('readme-numbers: README headline matches')\nsys.exit(0)\n")
        os.makedirs(os.path.join(root, "docs", "releases"), exist_ok=True)
        with open(os.path.join(root, "docs", "releases", "v0.10.0.md"), "w") as f:
            f.write("intro\n" + REL.START + "\nold table\n" + REL.END + "\noutro\n")
        self.git(root, "init", "-q")
        # v0.9.0: only the speed baseline, as the real v0.9.0 tag has no bench/models.toml
        self.git(root, "add", "bench/baseline.json")
        self.git(root, "commit", "-q", "-m", "prev")
        self.git(root, "tag", "v0.9.0")
        self.git(root, "add", ".")
        self.git(root, "commit", "-q", "-m", "head")
        return root

    def head(self, root):
        return self.git(root, "rev-parse", "HEAD")

    def make_checks(self):
        details = {}
        rows = {r["id"]: r for r in gm.matrix_rows(self.catalog)}
        for pid in self.catalog["model_order"]:
            if pid not in self.catalog["presets"]:
                continue
            for q in self.catalog["presets"][pid]["quality"]:
                for e in rows[q]["cells"][pid]["evidence"]:
                    if e[0] == "ref":
                        details.setdefault((e[1], e[2]), "identical tokens")
                    elif e[0] == "check":
                        details.setdefault((e[1], e[2]), "ok")
        checks = [[st, nm, True, detail] for (st, nm), detail in details.items()]
        checks.append(["perf", "all metrics", True, "68 within tolerance"])
        return checks

    def make_mixed(self):
        one = {
            "overlap": {"p50": 123.3, "p95": 497.7, "p99": 509.3, "mean": 281.6, "n": 774},
            "alone": {"p50": 123.5, "p95": 153.0, "p99": 161.0, "mean": 119.0, "n": 682},
            "agents_ttft": {"p50": 1068.8, "p95": 1083.7, "p99": 1083.7, "n": 6},
            "long_ttft_ms": 36158.3,
            "queue_max_ms": 0.0,
            "min_avail_gib": 29.35,
        }
        return {"": copy.deepcopy(one), "fp8_": copy.deepcopy(one), "inkling_": copy.deepcopy(one),
                "nemochonk_": copy.deepcopy(one)}

    def make_report(self):
        with open(os.path.join(REAL_ROOT, "bench/baseline.json")) as f:
            baseline = json.load(f)
        checks = self.make_checks()
        metrics = {k: v["value"] for k, v in baseline["metrics"].items()}
        matrix = gm.coverage(self.catalog, [tuple(c) for c in checks], [])
        return {
            "head": "0" * 40,
            "dirty": False,
            "ok": True,
            "checks": checks,
            "metrics": metrics,
            "steps": [],
            "stage_wall": {"unit": 1.0, "fast+cpu": 2.0, "sanitize": 3.0, "correct": 4.0,
                           "exact": 5.0, "fp8": 6.0, "inkling": 7.0, "nemochonk": 7.5, "perf": 8.0},
            "model_check_matrix": matrix,
            "env": {"nondefault": False, "accepted": {}, "internal": {}},
            "mixed": self.make_mixed(),
        }

    def make_summaries(self, root, head):
        with open(os.path.join(root, "bench", "results.json"), encoding="utf-8") as f:
            res = json.load(f)["results"]
        dirs = {}
        for pid in self.catalog["model_order"]:
            if "perf" not in self.catalog["models"][pid]["stages"] or pid not in self.catalog["presets"]:
                continue
            preset = self.catalog["presets"][pid]
            model = self.catalog["models"][pid]["path"]
            for kv, max_len in preset["max_context_tokens"].items():
                d = f"maxctx-{pid}-{kv}"
                os.makedirs(os.path.join(root, "runs", d), exist_ok=True)
                coding = "dense+hc" if pid == "qwen_fp8" else "dense"
                headline = res.get(f"nongate.headroom_{pid}_{kv}")
                min_gib = float(headline["value"]) if headline else 8.0
                s = {
                    "model": model, "kv_cache_dtype": kv, "max_len": max_len, "mode": "long", "slots": 4,
                    "build_commit": head, "min_gib": min_gib, "recommended": True,
                    "coding": coding, "coded_off": False, "slab_unreliable": False, "start_gib": 115.5,
                }
                path = os.path.join(root, "runs", d, "summary.json")
                with open(path, "w") as f:
                    json.dump(s, f)
                dirs[(pid, kv)] = os.path.join("runs", d)
        return dirs

    def cli(self, root, report=None, summaries=None, extra=None, maxctx="all", write=False,
            version="0.10.0", out="out"):
        r = copy.deepcopy(self.report if report is None else report)
        if report is None or report.get("head") == "0" * 40:
            r["head"] = self.head(root)
        gate_dir = os.path.join(root, "gate")
        os.makedirs(gate_dir, exist_ok=True)
        with open(os.path.join(gate_dir, "report.json"), "w") as f:
            json.dump(r, f)
        if summaries is None and maxctx == "all":
            if not self.summaries:
                self.summaries = self.make_summaries(root, self.head(root))
            summaries = self.summaries
        summaries = summaries or {}
        argv = ["report", "--version", version, "--gate-run", gate_dir]
        if out is not None:
            argv += ["--out", out]
        if maxctx == "all":
            argv += ["--maxctx"] + [d for d in summaries.values()]
        elif maxctx:
            argv += ["--maxctx"] + list(maxctx)
        if write:
            argv.append("--write")
        if extra:
            argv += extra
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = REL.main(argv, root=root)
        return rc, out.getvalue(), err.getvalue()

    def out_md(self, root):
        with open(os.path.join(root, "out", "report.md")) as f:
            return f.read()

    def out_json(self, root):
        with open(os.path.join(root, "out", "report.json")) as f:
            return json.load(f)

    def out_json_default(self, root):
        with open(os.path.join(root, "tmp", "release", "v0.10.0", "report.json")) as f:
            return json.load(f)

    def mutate_summary(self, root, pid, kv, **delta):
        path = os.path.join(root, self.summaries[(pid, kv)], "summary.json")
        with open(path) as f:
            s = json.load(f)
        s.update(delta)
        with open(path, "w") as f:
            json.dump(s, f)

    # ---- pass / refusal / failure split ----------------------------------
    def test_pass_exit_0(self):
        root = self.make_tree()
        rc, out, err = self.cli(root)
        self.assertEqual(rc, 0, err)
        self.assertIn("## Verdict: PASS", out)
        self.assertTrue(os.path.isfile(os.path.join(root, "out", "report.md")))
        self.assertTrue(os.path.isfile(os.path.join(root, "out", "report.json")))

    def test_trial_model_without_preset_is_skipped(self):
        """A marked no_preset trial validates through release's catalog load and is
        skipped by the preset/performance report instead of crashing on presets[pid]."""
        root = self.make_tree("trial")
        path = os.path.join(root, "bench", "models.toml")
        text = pathlib.Path(path).read_text()
        text = text.replace('model_order = ["qwen_bf16", "qwen_fp8", "inkling", "nemochonk"]',
                            'model_order = ["qwen_bf16", "qwen_trial", "qwen_fp8", "inkling", "nemochonk"]')
        text = text.replace('perf_order = ["qwen_bf16", "inkling", "qwen_fp8", "nemochonk"]',
                            'perf_order = ["qwen_bf16", "qwen_trial", "inkling", "qwen_fp8", "nemochonk"]')
        text += """

[models.qwen_trial]
label = "Qwen4 trial"
path = "models/qwen4-35b-a3b-trial"
arch = "qwen4"
tiny = "qwen"
oracles = "qwen"
prefix = "trial_"
primary = false
optional = false
quantized = false
no_preset = true
stages = ["fast", "sanitize"]
sets = ["1x"]
prompt_source = "ids"
drafters = ["plain"]
kv_dtypes = ["bf16"]
kv_rows = []
holder = { gib = 0, tag = "", exact = false }
"""
        pathlib.Path(path).write_text(text)
        self.git(root, "add", "bench/models.toml")
        self.git(root, "commit", "-q", "-m", "trial model")
        self.summaries = self.make_summaries(root, self.head(root))
        rc, out, err = self.cli(root)
        self.assertEqual(rc, 0, err)
        self.assertIn("skipping models with no preset or no perf stage: qwen_trial", out)
        self.assertNotIn("qwen_trial", self.out_json(root)["presets"])

    def test_version_with_v_prefix_normalized(self):
        root = self.make_tree("version_v")
        rc, out, err = self.cli(root, version="v0.10.0", write=True, out=None)
        self.assertEqual(rc, 0, err)
        self.assertIn("# Release report 0.10.0", out)
        self.assertEqual(self.out_json_default(root)["version"], "0.10.0")
        self.assertTrue(os.path.isfile(os.path.join(root, "tmp", "release", "v0.10.0", "report.md")))
        self.assertFalse(os.path.exists(os.path.join(root, "tmp", "release", "vv0.10.0")))
        path = os.path.join(root, "docs", "releases", "v0.10.0.md")
        table = pathlib.Path(path).read_text()
        self.assertIn("## Measured GB10 performance (v0.9.0 → v0.10.0)", table)
        self.assertFalse(os.path.exists(os.path.join(root, "docs", "releases", "vv0.10.0.md")))

    def test_symlinked_model_path_matches(self):
        root = self.make_tree("symlink")
        os.makedirs(os.path.join(root, "models", "qwen4-35b-a3b"), exist_ok=True)
        os.symlink("models", os.path.join(root, "models-link"))
        self.summaries = self.make_summaries(root, self.head(root))
        self.mutate_summary(root, "qwen_bf16", "bf16",
                            model=os.path.join("models-link", "qwen4-35b-a3b"))
        rc, out, err = self.cli(root)
        self.assertEqual(rc, 0, err)

    def test_refusals_exit_2_and_render_nothing(self):
        cases = []

        def dirty(r):
            r["dirty"] = True

        def nondefault(r):
            r["env"]["nondefault"] = True

        def missing_stage(r):
            del r["stage_wall"]["inkling"]

        def missing_metric(r):
            del r["metrics"]["multi_4x_plain_tps"]

        def no_perf_verdict(r):
            r["checks"] = [c for c in r["checks"] if c[0] != "perf"]

        def partial_plan(r):
            r["scope"] = {"tier": "pr", "complete": False, "checks": ["fast.qwen"]}

        def incomplete_plan_ids(r):
            r["scope"] = {"tier": "full", "complete": True, "completed": ["fast.qwen"]}

        def incomplete_plan_evidence(r):
            with open(os.path.join(REAL_ROOT, "bench/checks.toml"), "rb") as f:
                checks = tomllib.load(f).get("check", [])
            ids = [c["id"] for c in checks if c.get("tier") not in ("manual", "retired")]
            r["scope"] = {"tier": "full", "complete": True, "completed": ids}

        cases.append(("dirty run", dirty, "dirty"))
        cases.append(("non-default env", nondefault, "nondefault"))
        cases.append(("missing stage", missing_stage, "missing stage"))
        cases.append(("preset metric missing", missing_metric, "multi_4x_plain_tps"))
        cases.append(("no perf verdict", no_perf_verdict, "perf, all metrics"))
        cases.append(("partial plan", partial_plan, "partial planned run"))
        cases.append(("incomplete planned ids", incomplete_plan_ids, "missing completed check id"))
        cases.append(("incomplete planned evidence", incomplete_plan_evidence, "missing evidence"))
        for name, mutate, needle in cases:
            with self.subTest(name):
                root = self.make_tree(name.replace(" ", "_"))
                r = copy.deepcopy(self.report)
                mutate(r)
                rc, out, err = self.cli(root, report=r)
                self.assertEqual(rc, 2, err)
                self.assertIn(needle, err)
                self.assertFalse(os.path.exists(os.path.join(root, "out")))

    def test_wrong_head_and_tree_refused(self):
        root = self.make_tree("wrong_head")
        old = self.git(root, "rev-parse", "HEAD~1")
        r = copy.deepcopy(self.report)
        r["head"] = old
        rc, out, err = self.cli(root, report=r)
        self.assertEqual(rc, 2, err)
        self.assertIn("differs from HEAD", err)
        self.assertFalse(os.path.exists(os.path.join(root, "out")))

    def test_refuses_bad_summaries(self):
        with self.subTest("mode"):
            root = self.make_tree("mode")
            self.summaries = self.make_summaries(root, self.head(root))
            self.mutate_summary(root, "qwen_bf16", "bf16", mode="boot")
            rc, out, err = self.cli(root)
            self.assertEqual(rc, 2)
            self.assertIn("mode", err)
        with self.subTest("slots"):
            root = self.make_tree("slots")
            self.summaries = self.make_summaries(root, self.head(root))
            self.mutate_summary(root, "qwen_bf16", "bf16", slots=2)
            rc, out, err = self.cli(root)
            self.assertEqual(rc, 2)
            self.assertIn("slots", err)
        with self.subTest("max_len"):
            root = self.make_tree("maxlen")
            self.summaries = self.make_summaries(root, self.head(root))
            self.mutate_summary(root, "qwen_bf16", "bf16", max_len=1)
            rc, out, err = self.cli(root)
            self.assertEqual(rc, 2)
            self.assertIn("max_len", err)
        with self.subTest("another tree"):
            root = self.make_tree("tree")
            self.summaries = self.make_summaries(root, self.head(root))
            old = self.git(root, "rev-parse", "HEAD~1")
            self.mutate_summary(root, "qwen_bf16", "bf16", build_commit=old)
            rc, out, err = self.cli(root)
            self.assertEqual(rc, 2)
            self.assertIn("differs from HEAD tree", err)
        with self.subTest("min_gib not a number"):
            root = self.make_tree("min_gib_type")
            self.summaries = self.make_summaries(root, self.head(root))
            self.mutate_summary(root, "qwen_bf16", "bf16", min_gib="8.5")
            rc, out, err = self.cli(root)
            self.assertEqual(rc, 2)
            self.assertIn("min_gib", err)
            self.assertFalse(os.path.exists(os.path.join(root, "out")))
        with self.subTest("start_gib not a number"):
            root = self.make_tree("start_gib_type")
            self.summaries = self.make_summaries(root, self.head(root))
            self.mutate_summary(root, "qwen_bf16", "bf16", start_gib=True)
            rc, out, err = self.cli(root)
            self.assertEqual(rc, 2)
            self.assertIn("start_gib", err)
            self.assertFalse(os.path.exists(os.path.join(root, "out")))
        with self.subTest("duplicate"):
            root = self.make_tree("dup")
            self.summaries = self.make_summaries(root, self.head(root))
            d = self.summaries[("qwen_bf16", "bf16")]
            rc, out, err = self.cli(root, maxctx=[d, d])
            self.assertEqual(rc, 2)
            self.assertIn("duplicate", err)

    def test_write_without_markers_refused(self):
        root = self.make_tree()
        path = os.path.join(root, "docs", "releases", "v0.10.0.md")
        text = pathlib.Path(path).read_text().replace(REL.END, "", 1)
        pathlib.Path(path).write_text(text)
        rc, out, err = self.cli(root, write=True)
        self.assertEqual(rc, 2)
        self.assertIn("markers", err)
        self.assertEqual(pathlib.Path(path).read_text(), text)
        self.assertFalse(os.path.exists(os.path.join(root, "out")))

    # ---- failures exit 1, named preset or gate ---------------------------
    def test_failures_exit_1(self):
        def quality_fail(r):
            row = next(x for x in r["model_check_matrix"]["rows"] if x["id"] == "real.forward")
            row["cells"]["qwen_bf16"] = "FAIL"

        def perf_metric_fail(r):
            r["checks"].append(["perf", "fp8_decode_8k_ms", False, "outside tolerance"])

        def boot_metric_fail(r):
            r["checks"].append(["perf", "fp8_cold_resident_s", False, "outside tolerance"])

        def rerecord(r):
            r["checks"].append(["perf", "re-record the baseline", False, "IMPROVED (A/B): cmd"])

        def gate_check_fail(r):
            r["checks"].append(["fast", "some tiny check", False, "boom"])

        def holder(r):
            r["holder_failed"] = [["prefill", "timeout"]]

        cases = [
            ("quality cell FAIL", quality_fail, "qwen_bf16", "real.forward"),
            ("failing perf metric", perf_metric_fail, "qwen_fp8", "fp8_decode_8k_ms"),
            ("failing boot metric", boot_metric_fail, "qwen_fp8", "fp8_cold_resident_s"),
            ("re-record the baseline", rerecord, "gate", "re-record the baseline"),
            ("failing non-preset check", gate_check_fail, "gate", "some tiny check"),
            ("holder_failed", holder, "gate", "holder_failed"),
        ]
        for name, mutate, owner, needle in cases:
            with self.subTest(name):
                root = self.make_tree(name.replace(" ", "_"))
                self.summaries = self.make_summaries(root, self.head(root))
                r = copy.deepcopy(self.report)
                mutate(r)
                rc, out, err = self.cli(root, report=r)
                self.assertEqual(rc, 1, err)
                self.assertIn(needle, out)
                data = self.out_json(root)
                self.assertTrue(any(f["owner"] == owner and needle in f["reason"] for f in data["failures"]),
                                data["failures"])

    def test_maxctx_failures(self):
        with self.subTest("min_gib below floor"):
            root = self.make_tree("floor")
            self.summaries = self.make_summaries(root, self.head(root))
            self.mutate_summary(root, "qwen_fp8", "bf16", min_gib=7.9)
            rc, out, err = self.cli(root)
            self.assertEqual(rc, 1)
            self.assertTrue(any(f["owner"] == "qwen_fp8" and "below" in f["reason"]
                                for f in self.out_json(root)["failures"]))
        with self.subTest("recommended false"):
            root = self.make_tree("rec")
            self.summaries = self.make_summaries(root, self.head(root))
            self.mutate_summary(root, "qwen_fp8", "fp8", recommended=False)
            rc, out, err = self.cli(root)
            self.assertEqual(rc, 1)
            self.assertTrue(any(f["owner"] == "qwen_fp8" and "not recommended" in f["reason"]
                                for f in self.out_json(root)["failures"]))
        with self.subTest("missing all runs"):
            root = self.make_tree("missing")
            rc, out, err = self.cli(root, maxctx=None)
            self.assertEqual(rc, 1)
            data = self.out_json(root)
            missing = [f for f in data["failures"] if "max context: not verified" in f["reason"]]
            self.assertEqual(len(missing), 8)
            self.assertTrue(all(f["owner"] in self.catalog["presets"] for f in missing))
        with self.subTest("one missing run"):
            root = self.make_tree("missing1")
            self.summaries = self.make_summaries(root, self.head(root))
            dirs = [d for key, d in self.summaries.items() if key != ("inkling", "fp8")]
            rc, out, err = self.cli(root, maxctx=dirs)
            self.assertEqual(rc, 1)
            missing = [f for f in self.out_json(root)["failures"] if "max context: not verified" in f["reason"]]
            self.assertEqual(len(missing), 1)
            self.assertEqual(missing[0]["owner"], "inkling")
            self.assertIn("fp8", missing[0]["reason"])
        with self.subTest("headline max_context mismatch"):
            root = self.make_tree("headline")
            self.summaries = self.make_summaries(root, self.head(root))
            rp = os.path.join(root, "bench", "results.json")
            data = json.loads(pathlib.Path(rp).read_text())
            data["results"]["nongate.max_context_qwen_bf16_bf16"]["value"] = 720896
            pathlib.Path(rp).write_text(json.dumps(data))
            rc, out, err = self.cli(root)
            self.assertEqual(rc, 1)
            data = self.out_json(root)
            self.assertTrue(any(f["owner"] == "qwen_bf16" and "max_context_qwen_bf16_bf16" in f["reason"]
                                for f in data["failures"]))

    def test_named_exit_0(self):
        with self.subTest("policy mismatch"):
            root = self.make_tree("policy")
            self.summaries = self.make_summaries(root, self.head(root))
            self.mutate_summary(root, "qwen_fp8", "bf16", coding="raw", coded_off=True)
            rc, out, err = self.cli(root)
            self.assertEqual(rc, 0, out)
            self.assertIn("## Policy mismatches", out)
            self.assertIn("qwen_fp8 [bf16]", out)
        with self.subTest("headroom drift"):
            root = self.make_tree("drift")
            self.summaries = self.make_summaries(root, self.head(root))
            self.mutate_summary(root, "qwen_bf16", "bf16", min_gib=9.00)
            rc, out, err = self.cli(root)
            self.assertEqual(rc, 0, out)
            self.assertIn("## Headline drift", out)
            self.assertIn("headroom_qwen_bf16_bf16", out)
        with self.subTest("regression vs prev"):
            root = self.make_tree("regression")
            self.summaries = self.make_summaries(root, self.head(root))
            r = copy.deepcopy(self.report)
            r["metrics"]["decode_8k_ms"] = 30.0
            rc, out, err = self.cli(root, report=r)
            self.assertEqual(rc, 0, out)
            self.assertIn("## Regressions vs v0.9.0", out)
            base = self.report["metrics"]["decode_8k_ms"]
            self.assertIn(f"decode_8k_ms: 30 vs v0.9.0 {REL.fmt(base)} (", out)
        with self.subTest("throughput drop regression"):
            root = self.make_tree("regression_tps")
            self.summaries = self.make_summaries(root, self.head(root))
            r = copy.deepcopy(self.report)
            r["metrics"]["prefill_8k_tps"] = 4000.0
            rc, out, err = self.cli(root, report=r)
            self.assertEqual(rc, 0, out)
            base = self.report["metrics"]["prefill_8k_tps"]
            self.assertIn(f"prefill_8k_tps: 4000 vs v0.9.0 {REL.fmt(base)} (", out)

    def test_table_delta_sign_follows_raw_change(self):
        root = self.make_tree("delta")
        r = copy.deepcopy(self.report)
        r["metrics"]["decode_8k_ms"] = 26.0       # lower is better, improved -> negative
        r["metrics"]["decode_64k_ms"] = 30.0      # lower is better, worse -> positive
        r["metrics"]["prefill_8k_tps"] = 6000.0   # higher is better, improved -> positive
        r["metrics"]["prefill_64k_tps"] = 5000.0  # higher is better, worse -> negative
        rc, out, err = self.cli(root, report=r, write=True)
        self.assertEqual(rc, 0, err)
        table = pathlib.Path(root, "docs", "releases", "v0.10.0.md").read_text()

        def row(metric):
            return next(line for line in table.splitlines()
                        if line.startswith(f"| qwen_bf16 · {metric} |"))

        for metric in ("decode_8k_ms", "decode_64k_ms", "prefill_8k_tps", "prefill_64k_tps"):
            pct = row(metric).rsplit("|", 2)[1].strip()
            if metric in ("decode_64k_ms", "prefill_8k_tps"):
                self.assertTrue(pct.startswith("+"), row(metric))
            else:
                self.assertTrue(pct.startswith("-"), row(metric))

    def test_table_missing_maxctx_cell(self):
        root = self.make_tree("missing_table")
        rc, out, err = self.cli(root, maxctx=None, write=True)
        self.assertEqual(rc, 1)
        table = pathlib.Path(root, "docs", "releases", "v0.10.0.md").read_text()
        self.assertIn("| qwen_bf16 · max context bf16 | — (see `docs/releases/v0.9.0.md`) | — | — |", table)
        self.assertNotIn("— (—)", table)

    def test_write_and_golden_table(self):
        root = self.make_tree()
        rc, out, err = self.cli(root, write=True)
        self.assertEqual(rc, 0, err)
        path = os.path.join(root, "docs", "releases", "v0.10.0.md")
        before = pathlib.Path(path).read_text()
        self.assertTrue(before.startswith("intro\n" + REL.START + "\n"))
        self.assertTrue(before.endswith("\n" + REL.END + "\noutro\n"))
        table = before.split(REL.START + "\n", 1)[1].split("\n" + REL.END, 1)[0]
        self.assertIn("## Measured GB10 performance (v0.9.0 → v0.10.0)", table)
        baseline = json.load(open(os.path.join(REAL_ROOT, "bench/baseline.json")))["metrics"]
        for key, m in baseline.items():
            if "nemochonk_decode_4x8k_ms" in key or "nemochonk_prefill_4x8k_tps" in key:
                continue  # ctxbench extra rows are not in the release throughput/prefill table
            val = REL.fmt(m["value"])
            self.assertIn(f"| {val} | {val} | +0.0% |", table, key)
        self.assertIn("| qwen_bf16 · decode_8k_ms |", table)
        self.assertIn("| nemochonk · max context fp8 | — (see `docs/releases/v0.9.0.md`) | 1048576 (1M) | — |", table)
        rc2, out2, err2 = self.cli(root, write=True)
        self.assertEqual(rc2, 0, err2)
        self.assertEqual(pathlib.Path(path).read_text(), before)

    def test_inkling_2x_and_ttft_label(self):
        root = self.make_tree()
        rc, out, err = self.cli(root)
        self.assertEqual(rc, 0, err)
        self.assertIn("not measured by the gate", out)
        self.assertIn("n = 6: 3 agents × 2 passes, so p95 and p99 are the maximum", out)
        ink = out.split("## Preset inkling", 1)[1]
        self.assertIn("| 2x | not measured by the gate | not measured by the gate |", ink)

    def test_prev_falls_back_without_models_toml(self):
        root = self.make_tree()
        rc, out, err = self.cli(root)
        self.assertEqual(rc, 0, err)
        self.assertIn("— (see `docs/releases/v0.9.0.md`)", out)

    def test_secret_never_reaches_report(self):
        root = self.make_tree()
        r = copy.deepcopy(self.report)
        r["env"]["TENYAK_API_KEY"] = "sk-secret-value-123"
        r["steps"] = [{"argv": ["--api-key", "sk-secret-value-123"], "log": "token sk-secret-value-123"}]
        rc, out, err = self.cli(root, report=r)
        self.assertEqual(rc, 0, err)
        md = self.out_md(root)
        js = pathlib.Path(root, "out", "report.json").read_text()
        for text in (md, js):
            self.assertNotIn("TENYAK_API_KEY", text)
            self.assertNotIn("sk-secret-value-123", text)


EXPECTED_TABLE = '## Measured GB10 performance (v0.9.0 → v0.10.0)\n\n| metric | v0.9.0 | v0.10.0 | delta |\n|---|---:|---:|---:|\n| qwen_bf16 · decode_8k_ms | 26.895 | 26.895 | +0.0% |\n| qwen_bf16 · decode_64k_ms | 27.265 | 27.265 | +0.0% |\n| qwen_bf16 · prefill_8k_tps | 5427.5 | 5427.5 | +0.0% |\n| qwen_bf16 · prefill_64k_tps | 5295.4 | 5295.4 | +0.0% |\n| qwen_bf16 · multi_4x_plain_tps | 73.73 | 73.73 | +0.0% |\n| qwen_bf16 · multi_4x_mtp_tps | 81 | 81 | +0.0% |\n| qwen_bf16 · multi_4x_dflash_tps | 87.55 | 87.55 | +0.0% |\n| qwen_bf16 · multi_2x_plain_tps | 55.27 | 55.27 | +0.0% |\n| qwen_bf16 · multi_2x_mtp_tps | 73.86 | 73.86 | +0.0% |\n| qwen_bf16 · multi_2x_dflash_tps | 81.42 | 81.42 | +0.0% |\n| qwen_bf16 · multi_1x_plain_tps | 38.08 | 38.08 | +0.0% |\n| qwen_bf16 · multi_1x_mtp_tps | 49.21 | 49.21 | +0.0% |\n| qwen_bf16 · multi_1x_dflash_tps | 52.28 | 52.28 | +0.0% |\n| qwen_bf16 · mixed_itl_p99_ms | 513.4 | 513.4 | +0.0% |\n| qwen_bf16 · mixed_itl_mean_ms | 284 | 284 | +0.0% |\n| qwen_bf16 · mixed_ttft_long_ms | 36398 | 36398 | +0.0% |\n| qwen_bf16 · cold_first_s | 2.4244 | 2.4244 | +0.0% |\n| qwen_bf16 · cold_resident_s | 8.2 | 8.2 | +0.0% |\n| qwen_bf16 · warm_first_s | 1.6452 | 1.6452 | +0.0% |\n| qwen_bf16 · max context bf16 | — (see `docs/releases/v0.9.0.md`) | 327680 (320k) | — |\n| qwen_bf16 · max context fp8 | — (see `docs/releases/v0.9.0.md`) | 589824 (576k) | — |\n| qwen_fp8 · fp8_decode_8k_ms | 22.737 | 22.737 | +0.0% |\n| qwen_fp8 · fp8_decode_64k_ms | 23.097 | 23.097 | +0.0% |\n| qwen_fp8 · fp8_prefill_8k_tps | 5500.8 | 5500.8 | +0.0% |\n| qwen_fp8 · fp8_prefill_64k_tps | 5239.4 | 5239.4 | +0.0% |\n| qwen_fp8 · fp8_multi_4x_plain_tps | 103.21 | 103.21 | +0.0% |\n| qwen_fp8 · fp8_multi_4x_mtp_tps | 110.75 | 110.75 | +0.0% |\n| qwen_fp8 · fp8_multi_4x_dflash_tps | 115.44 | 115.44 | +0.0% |\n| qwen_fp8 · fp8_multi_2x_plain_tps | 72.19 | 72.19 | +0.0% |\n| qwen_fp8 · fp8_multi_2x_mtp_tps | 98.55 | 98.55 | +0.0% |\n| qwen_fp8 · fp8_multi_2x_dflash_tps | 102.59 | 102.59 | +0.0% |\n| qwen_fp8 · fp8_multi_1x_plain_tps | 44.9 | 44.9 | +0.0% |\n| qwen_fp8 · fp8_multi_1x_mtp_tps | 66.2 | 66.2 | +0.0% |\n| qwen_fp8 · fp8_multi_1x_dflash_tps | 73.42 | 73.42 | +0.0% |\n| qwen_fp8 · fp8_mixed_itl_p99_ms | 388.1 | 388.1 | +0.0% |\n| qwen_fp8 · fp8_mixed_itl_mean_ms | 209.3 | 209.3 | +0.0% |\n| qwen_fp8 · fp8_mixed_ttft_long_ms | 27064.8 | 27064.8 | +0.0% |\n| qwen_fp8 · fp8_cold_first_s | 2.3809 | 2.3809 | +0.0% |\n| qwen_fp8 · fp8_cold_resident_s | 5.21 | 5.21 | +0.0% |\n| qwen_fp8 · fp8_warm_first_s | 1.3409 | 1.3409 | +0.0% |\n| qwen_fp8 · max context bf16 | — (see `docs/releases/v0.9.0.md`) | 655360 (640k) | — |\n| qwen_fp8 · max context fp8 | — (see `docs/releases/v0.9.0.md`) | 1048576 (1M) | — |\n| inkling · inkling_decode_8k_ms | 27.851 | 27.851 | +0.0% |\n| inkling · inkling_decode_64k_ms | 36.48 | 36.48 | +0.0% |\n| inkling · inkling_prefill_8k_tps | 3466.5 | 3466.5 | +0.0% |\n| inkling · inkling_prefill_64k_tps | 2772.9 | 2772.9 | +0.0% |\n| inkling · inkling_multi_4x_plain_tps | 79.92 | 79.92 | +0.0% |\n| inkling · inkling_multi_4x_dspark_tps | 80.7 | 80.7 | +0.0% |\n| inkling · inkling_multi_1x_plain_tps | 38.49 | 38.49 | +0.0% |\n| inkling · inkling_multi_1x_dspark_tps | 39.85 | 39.85 | +0.0% |\n| inkling · inkling_mixed_itl_p99_ms | 600 | 600 | +0.0% |\n| inkling · inkling_mixed_itl_mean_ms | 293.1 | 293.1 | +0.0% |\n| inkling · inkling_mixed_ttft_long_ms | 35662.8 | 35662.8 | +0.0% |\n| inkling · inkling_cold_first_s | 2.8666 | 2.8666 | +0.0% |\n| inkling · inkling_cold_resident_s | 2.9 | 2.9 | +0.0% |\n| inkling · inkling_warm_first_s | 0.8655 | 0.8655 | +0.0% |\n| inkling · max context bf16 | — (see `docs/releases/v0.9.0.md`) | 524288 (512k) | — |\n| inkling · max context fp8 | — (see `docs/releases/v0.9.0.md`) | 1048576 (1M) | — |\n| nemochonk · nemochonk_decode_8k_ms | 33.894 | 33.894 | +0.0% |\n| nemochonk · nemochonk_decode_64k_ms | 34.327 | 34.327 | +0.0% |\n| nemochonk · nemochonk_prefill_8k_tps | 3921.7 | 3921.7 | +0.0% |\n| nemochonk · nemochonk_prefill_64k_tps | 3710.1 | 3710.1 | +0.0% |\n| nemochonk · nemochonk_multi_4x_plain_tps | 82.33 | 82.33 | +0.0% |\n| nemochonk · nemochonk_multi_4x_mtp_tps | 90.35 | 90.35 | +0.0% |\n| nemochonk · nemochonk_multi_1x_plain_tps | 30.11 | 30.11 | +0.0% |\n| nemochonk · nemochonk_multi_1x_mtp_tps | 42.17 | 42.17 | +0.0% |\n| nemochonk · nemochonk_mixed_itl_p99_ms | 587.7 | 587.7 | +0.0% |\n| nemochonk · nemochonk_mixed_itl_mean_ms | 296.1 | 296.1 | +0.0% |\n| nemochonk · nemochonk_mixed_ttft_long_ms | 38398.6 | 38398.6 | +0.0% |\n| nemochonk · nemochonk_cold_first_s | 8.6507 | 8.6507 | +0.0% |\n| nemochonk · nemochonk_cold_resident_s | 8.7 | 8.7 | +0.0% |\n| nemochonk · nemochonk_warm_first_s | 1.6875 | 1.6875 | +0.0% |\n| nemochonk · max context bf16 | — (see `docs/releases/v0.9.0.md`) | 786432 (768k) | — |\n| nemochonk · max context fp8 | — (see `docs/releases/v0.9.0.md`) | 1048576 (1M) | — |'


if __name__ == "__main__":
    unittest.main(verbosity=2)
