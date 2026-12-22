#!/usr/bin/env python3
"""Tests for the benchmark workload catalog, results schema and generated views (#145)."""
import contextlib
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


class BenchWorkloadsTest(unittest.TestCase):
    def setUp(self):
        tmp = os.path.join(REAL_ROOT, "tmp")
        os.makedirs(tmp, exist_ok=True)
        self.tmp = self.enterContext(tempfile.TemporaryDirectory(dir=tmp, prefix="bench-workload-tests-"))

    def test_current_tree_validates_and_views_match(self):
        self.assertEqual(bw.check(REAL_ROOT), 0)
        cov = json.load(open(os.path.join(REAL_ROOT, "bench/coverage.json")))
        cells = cov["cells"]
        self.assertEqual(cells["qwen_bf16|published|max|4"]["status"], "measured")
        self.assertEqual(cells["qwen_bf16|regression|1m|1"]["status"], "unsupported")
        self.assertEqual(cells["qwen_bf16|published|short|1"]["status"], "not measured")
        self.assertIn("3-run", cells["qwen_bf16|published|short|1"]["reason"])
        self.assertEqual(cells["inkling|pooled|32|32"]["status"], "not measured")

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
                 "docs/bench/nemochonk-nano-95b-a7b.md")
        for rel in files:
            dst = os.path.join(root, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(os.path.join(REAL_ROOT, rel), dst)
        os.symlink(os.path.join(REAL_ROOT, "bench", "prompts"), os.path.join(root, "bench", "prompts"))
        os.symlink(os.path.join(REAL_ROOT, "refdata"), os.path.join(root, "refdata"))
        self.assertEqual(bw.check(root), 0)
        cur = os.path.join(root, "docs/bench/current.md")
        text = pathlib.Path(cur).read_text()
        pathlib.Path(cur).write_text(text.replace("qwen_bf16", "qwen_bf16_edited", 1))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(bw.check(root), 1)
        self.assertEqual(bw.write(root), 0)
        self.assertEqual(bw.check(root), 0)
        self.assertEqual(pathlib.Path(cur).read_text(), text)

    def test_generated_views_have_markers_and_links(self):
        cur = pathlib.Path(REAL_ROOT, "docs/bench/current.md").read_text()
        self.assertTrue(cur.startswith(bw.GENERATED_HEADER))
        for mid in bw.MODEL_ORDER:
            self.assertIn(mid, cur)
        for doc in bw.MODEL_DOCS.values():
            text = pathlib.Path(REAL_ROOT, doc).read_text()
            self.assertEqual(text.count(bw.START), 1)
            self.assertEqual(text.count(bw.END), 1)
            self.assertIn("Generated from `bench/results.json`", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
