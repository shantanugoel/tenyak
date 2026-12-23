#!/usr/bin/env python3
"""Tests for the benchmark workload catalog, results schema and generated views (#145)."""
import contextlib
import copy
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REAL_ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import bench_workloads as bw  # noqa: E402
import gate_models as gm  # noqa: E402


class BenchWorkloadsTest(unittest.TestCase):
    def setUp(self):
        tmp = os.path.join(REAL_ROOT, "tmp")
        os.makedirs(tmp, exist_ok=True)
        self.tmp = self.enterContext(tempfile.TemporaryDirectory(dir=tmp, prefix="bench-workload-tests-"))

    def test_current_tree_validates_and_views_match(self):
        self.assertEqual(bw.check(REAL_ROOT), 0)
        cov = json.load(open(os.path.join(REAL_ROOT, "bench/coverage.json")))
        cells = cov["cells"]
        self.assertEqual(cells["qwen_bf16|published|max_context|max|4"]["status"], "measured")
        self.assertEqual(cells["qwen_bf16|regression|long_context|1m|1"]["status"], "unsupported")
        self.assertEqual(cells["qwen_bf16|published|short_chat|short|1"]["status"], "not measured")
        self.assertIn("3-run", cells["qwen_bf16|published|short_chat|short|1"]["reason"])
        self.assertEqual(cells["inkling|regression|mixed_load|64k|4"]["status"], "measured")
        self.assertEqual(cells["inkling|regression|long_context|64k|4"]["status"], "not measured")
        self.assertEqual(cells["inkling|pooled|32"]["status"], "not measured")
        c = cells["qwen_bf16|regression|gate_prompt_set|short|1"]
        self.assertEqual(c["status"], "measured")
        self.assertEqual(c["required_drafters"], ["plain", "mtp", "dflash"])
        self.assertEqual(c["missing_drafters"], [])
        catalog = gm.load_models(REAL_ROOT)
        self.assertEqual(bw.expected_kvs(catalog, "qwen_bf16", "long_context", "512k"), ["fp8"])
        self.assertEqual(bw.unsupported_kvs(catalog, "qwen_bf16", "long_context", "512k"), ["bf16"])
        self.assertEqual(bw.expected_kvs(catalog, "qwen_bf16", "long_context", "max"), ["bf16", "fp8"])

    def test_results_trace_to_workloads_and_modes(self):
        res = json.load(open(os.path.join(REAL_ROOT, "bench/results.json")))["results"]
        self.assertEqual(len(res), 94)
        base = json.load(open(os.path.join(REAL_ROOT, "bench/baseline.json")))["metrics"]
        for k in base:
            self.assertIn(f"baseline.{k}", res)
        for rid, r in res.items():
            self.assertIn(r["mode"], ("regression", "published"))
            self.assertTrue(r["revision"])
            self.assertTrue(r["command"])
            self.assertTrue(r["provenance"])
            self.assertIn(r["workload"], {w["id"] for w in bw.load_toml(REAL_ROOT, "bench/workloads.toml")["workload"]})
            if r["mode"] == "published":
                self.assertGreater(r["input_tokens"], 0, rid)
        # published rows do not silently claim server mode for binary bench rows
        self.assertEqual(res["baseline.decode_8k_ms"]["mode"], "regression")
        self.assertEqual(res["nongate.max_context_qwen_fp8_fp8"]["mode"], "published")
        self.assertEqual(res["baseline.multi_4x_dflash_tps"]["mode"], "regression")
        self.assertEqual(res["baseline.decode_8k_ms"]["workload"], "long_context")
        self.assertEqual(res["baseline.decode_8k_ms"]["status"], "measured")
        self.assertEqual(res["nongate.max_context_qwen_fp8_fp8"]["status"], "measured")
        self.assertNotIn("<", res["baseline.multi_4x_dflash_tps"]["command"])
        self.assertIn("--drafter dflash2", res["baseline.multi_4x_dflash_tps"]["command"])
        self.assertIn("--spec-k 0", res["baseline.multi_4x_plain_tps"]["command"])
        self.assertIn("--slots 4", res["baseline.nemochonk_decode_4x8k_ms"]["command"])
        self.assertIn("--prompts", res["baseline.mixed_itl_p99_ms"]["command"])

    def test_published_measured_requires_full_provenance(self):
        w = bw.load_toml(REAL_ROOT, "bench/workloads.toml")
        catalog = gm.load_models(REAL_ROOT)
        baseline = bw.load_json(REAL_ROOT, "bench/baseline.json")
        headlines = bw.load_toml(REAL_ROOT, "bench/headlines.toml")
        doc = bw.load_json(REAL_ROOT, "bench/results.json")
        r = doc["results"]["nongate.max_context_qwen_fp8_fp8"]
        # use a throughput workload for the 3-run rule; capacity (max_context) is one run
        r["workload"] = "short_chat"
        r["length"] = "short"
        r["status"] = "measured"
        r["value"] = 1048576
        r["runs"] = 1
        r["provenance"] = {"note": "test"}
        workloads = bw.validate_workloads(REAL_ROOT, w, catalog)
        with self.assertRaises(bw.BenchError) as x:
            bw.validate_results(REAL_ROOT, doc, workloads, catalog, baseline, headlines, w)
        self.assertIn("at least 3 clean runs", str(x.exception))
        r["runs"] = 3
        r["provenance"] = {"hardware": w["modes"]["published"]["hardware"], "quiet_window": True}
        with self.assertRaises(bw.BenchError) as x:
            bw.validate_results(REAL_ROOT, doc, workloads, catalog, baseline, headlines, w)
        self.assertIn("source_hash", str(x.exception))
        # samples must be real numbers and match the claimed median/spread/value
        r["revision"] = "rev1"
        r["command"] = "tenyak-serve ..."
        r["provenance"] = {"hardware": w["modes"]["published"]["hardware"], "quiet_window": True,
                           "source_hash": "a" * 64, "tokenizer": "tok", "flags": {"slots": 4},
                           "samples": [None, None, None], "summary": {"median": None, "spread": None}}
        with self.assertRaises(bw.BenchError) as x:
            bw.validate_results(REAL_ROOT, doc, workloads, catalog, baseline, headlines, w)
        self.assertIn("finite number", str(x.exception))
        r["provenance"].update({"samples": [1.0, 2.0, 3.0], "summary": {"median": 2.0, "spread": 2.0}})
        r["value"] = 99.0
        with self.assertRaises(bw.BenchError) as x:
            bw.validate_results(REAL_ROOT, doc, workloads, catalog, baseline, headlines, w)
        self.assertIn("!= samples median", str(x.exception))
        r["provenance"].update({"samples": [float("nan"), 2.0, 3.0],
                                "summary": {"median": 2.0, "spread": 3.0}})
        r["value"] = 2.0
        with self.assertRaises(bw.BenchError) as x:
            bw.validate_results(REAL_ROOT, doc, workloads, catalog, baseline, headlines, w)
        self.assertIn("finite number", str(x.exception))

    def test_regression_suite_covers_baseline_workloads(self):
        w = bw.load_toml(REAL_ROOT, "bench/workloads.toml")
        res = bw.load_json(REAL_ROOT, "bench/results.json")["results"]
        reg = set(w["suites"]["regression"]["workloads"])
        for rid, r in res.items():
            if rid.startswith("baseline."):
                self.assertIn(r["workload"], reg, rid)
        self.assertIn("short", w["coverage"]["gate_subset"])
        self.assertTrue(pathlib.Path(REAL_ROOT, "docs/bench/sweeps.md").is_file())

    def test_materialize_long_is_deterministic(self):
        a = bw.materialize_long(REAL_ROOT, 500)
        b = bw.materialize_long(REAL_ROOT, 500)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 500)
        seeds = []
        for p in bw.load_toml(REAL_ROOT, "bench/workloads.toml")["corpus"]["long_seeds"]:
            with open(os.path.join(REAL_ROOT, p)) as f:
                seeds += f.read().split()
        self.assertTrue(set(a) <= set(seeds))
        out1 = os.path.join(self.tmp, "long1.ids")
        out2 = os.path.join(self.tmp, "long2.ids")
        bw.materialize_long(REAL_ROOT, 64)
        cmd = [sys.executable, os.path.join(REAL_ROOT, "tools/bench_workloads.py"), "--emit-long", "64"]
        r1 = subprocess.run(cmd + [out1], capture_output=True, text=True, cwd=REAL_ROOT)
        r2 = subprocess.run(cmd + [out2], capture_output=True, text=True, cwd=REAL_ROOT)
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertEqual(pathlib.Path(out1).read_text(), pathlib.Path(out2).read_text())

    def test_stale_generated_view_fails_and_write_repairs(self):
        root = os.path.join(self.tmp, "tree")
        files = ("bench/workloads.toml", "bench/results.json", "bench/baseline.json",
                 "bench/models.toml", "bench/headlines.toml", "bench/coverage.json",
                 "docs/bench/current.md", "docs/bench/coverage.md", "docs/bench/audit.md",
                 "docs/bench/qwen4-35b-a3b.md", "docs/bench/inkling-2-mini.md",
                 "docs/bench/nemochonk-nano-95b-a7b.md",
                 "docs/archive/bench/qwen4-35b-a3b.md", "docs/archive/bench/inkling-2-mini.md",
                 "docs/archive/bench/nemochonk-nano-95b-a7b.md")
        for rel in files:
            dst = os.path.join(root, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(os.path.join(REAL_ROOT, rel), dst)
        os.symlink(os.path.join(REAL_ROOT, "bench", "prompts"), os.path.join(root, "bench", "prompts"))
        os.symlink(os.path.join(REAL_ROOT, "refdata"), os.path.join(root, "refdata"))
        self.assertEqual(bw.check(root), 0)
        cur = os.path.join(root, "docs/bench/current.md")
        text = pathlib.Path(cur).read_text()
        pathlib.Path(cur).write_text(text.replace("Qwen4 BF16", "Qwen4 BF16 edited", 1))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(bw.check(root), 1)
        self.assertEqual(bw.write(root), 0)
        self.assertEqual(bw.check(root), 0)
        self.assertEqual(pathlib.Path(cur).read_text(), text)

    def test_generated_views_have_markers_and_links(self):
        cur = pathlib.Path(REAL_ROOT, "docs/bench/current.md").read_text()
        self.assertTrue(cur.startswith(bw.GENERATED_HEADER))
        for label in ("Qwen4 BF16", "Qwen4 FP8", "Inkling", "NemoChonk"):
            self.assertIn(label, cur)
        for doc in bw.MODEL_DOCS.values():
            text = pathlib.Path(REAL_ROOT, doc).read_text()
            self.assertEqual(text.count(bw.START), 1)
            self.assertEqual(text.count(bw.END), 1)
            self.assertIn("Generated from `bench/results.json`", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
