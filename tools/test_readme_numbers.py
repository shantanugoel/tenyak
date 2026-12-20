#!/usr/bin/env python3
"""Tests for `tools/readme-numbers` and `bench/headlines.toml` (issue #104).

CPU only: no GPU, no lease, no build.  The current tree's rendering must
reproduce README.md; a doctored baseline changes exactly the expected cell;
every source-anchor, rounding, collision and generated-region rule fails clearly;
and `--check`/`--write` round-trip on a disposable root under tmp/.
"""

import contextlib
import copy
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REAL_ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import importlib.machinery
import importlib.util

_LOADER = importlib.machinery.SourceFileLoader("readme_numbers_under_test",
                                               os.path.join(REAL_ROOT, "tools", "readme-numbers"))
_SPEC = importlib.util.spec_from_loader("readme_numbers_under_test", _LOADER)
RN = importlib.util.module_from_spec(_SPEC)
_LOADER.exec_module(RN)


class ReadmeNumbersTest(unittest.TestCase):
    def setUp(self):
        tmp = os.path.join(REAL_ROOT, "tmp")
        os.makedirs(tmp, exist_ok=True)
        self.tmp = self.enterContext(tempfile.TemporaryDirectory(dir=tmp, prefix="readme-numbers-tests-"))

    def tree(self, name="root"):
        """A disposable copy of the files the renderer reads."""
        root = os.path.join(self.tmp, name)
        for rel in ("README.md", "bench/headlines.toml", "bench/baseline.json",
                    "docs/bench/qwen4-35b-a3b.md", "docs/bench/inkling-2-mini.md",
                    "docs/bench/nemochonk-nano-95b-a7b.md"):
            os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
            shutil.copy2(os.path.join(REAL_ROOT, rel), os.path.join(root, rel))
        return root

    def read(self, root, rel):
        with open(os.path.join(root, rel), encoding="utf-8") as f:
            return f.read()

    def write(self, root, rel, text):
        with open(os.path.join(root, rel), "w", encoding="utf-8") as f:
            f.write(text)

    # ---- current tree -----------------------------------------------------
    def test_current_tree_renders_readme(self):
        cfg, baseline = RN.load(REAL_ROOT)
        RN.validate(REAL_ROOT, cfg, baseline)
        readme = self.read(REAL_ROOT, "README.md")
        self.assertEqual(RN.expected_readme(REAL_ROOT, cfg, baseline, readme), readme)
        self.assertEqual(readme.count(RN.START), 1)
        self.assertEqual(readme.count(RN.END), 1)
        # 14 gate cells, 18 baseline metrics (4 cold + 3 + 3 decode + 8 prefill)
        cols = [c["id"] for c in cfg["columns"]]
        gate_cells = metrics = 0
        for rid, row in cfg["rows"].items():
            for cid in cols:
                cell = row["cells"][cid]
                if "metric" in cell:
                    gate_cells += 1
                    metrics += 1
                elif "metrics" in cell:
                    gate_cells += 1
                    metrics += len(cell["metrics"])
        self.assertEqual((gate_cells, metrics), (14, 18))
        self.assertIn("5,428", readme)
        # labels and the bold move: 4-stream bold is the gate set's FP8 value, not Inkling's short chat
        self.assertIn("**73.4 tok/s** (gate 1x)", readme)
        self.assertIn("52.3 tok/s (gate 1x)", readme)
        self.assertIn("42.0 tok/s (32-token chat, v0.8.1)", readme)
        self.assertIn("**115.4 tok/s** (gate 4x)", readme)
        self.assertIn("132.9 tok/s (32-token chat, v0.8.1)", readme)
        self.assertNotIn("**132.9 tok/s**", readme)
        # every non-gate display is rendered
        for name, e in cfg["nongate"].items():
            self.assertIn(e["display"], readme, name)
        self.assertIn("13.0 / 20.9 GiB", readme)
        self.assertIn("9.6 / 9.9 GiB", readme)
        self.assertIn("**0.21 s** (cold: 13.3 s)", readme)
        recorded = json.load(open(os.path.join(REAL_ROOT, "bench/baseline.json")))["recorded"].split("T")[0]
        self.assertIn(f"_Baseline `96bff14af` recorded {recorded}; per-metric commits:", readme)

    def test_rounding_is_half_up(self):
        self.assertEqual(RN.fmt_num(5426.5, 0, True), "5,427")
        self.assertEqual(RN.fmt_num(9.19, 1), "9.2")
        self.assertEqual(RN.fmt_num(9.86, 2), "9.86")
        self.assertEqual(RN.fmt_num(110.78, 1), "110.8")

    def test_doctored_baseline_changes_exactly_one_cell(self):
        cfg, baseline = RN.load(REAL_ROOT)
        before = RN.render(REAL_ROOT, cfg, baseline).splitlines()
        base2 = copy.deepcopy(baseline)
        base2["metrics"]["fp8_multi_1x_dflash_tps"]["value"] = 80.04
        after = RN.render(REAL_ROOT, cfg, base2).splitlines()
        diff = [(a, b) for a, b in zip(before, after) if a != b]
        self.assertEqual(len(diff), 1)
        self.assertIn("| 1-stream decode", diff[0][0])
        self.assertIn("**80.0 tok/s** (gate 1x)", diff[0][1])
        self.assertIn("**73.4 tok/s** (gate 1x)", diff[0][0])

    # ---- validation failures ---------------------------------------------
    def test_anchor_and_value_failures(self):
        cases = []
        # missing anchor
        r = self.tree("missing")
        t = self.read(r, "bench/headlines.toml").replace(
            'anchor = "| FP8 | bf16 | 640k (655,360) | 767864f4 | 116.51 | **13.02**"', 'anchor = "| NOPE | 640k |"', 1)
        self.write(r, "bench/headlines.toml", t)
        cases.append(("missing anchor", r, "not found"))
        # duplicated anchor
        r = self.tree("duplicate")
        t = self.read(r, "bench/headlines.toml").replace(
            'anchor = "| FP8 | bf16 | 640k (655,360) | 767864f4 | 116.51 | **13.02**"', 'anchor = "**recommended max**"', 1)
        self.write(r, "bench/headlines.toml", t)
        cases.append(("duplicated anchor", r, "occurs"))
        # value absent from the anchored line
        r = self.tree("absent")
        t = self.read(r, "bench/headlines.toml").replace(
            '[nongate.headroom_qwen_fp8_bf16]\nvalue = "13.02"\ndisplay = "13.0"',
            '[nongate.headroom_qwen_fp8_bf16]\nvalue = "99.99"\ndisplay = "100.0"', 1)
        self.write(r, "bench/headlines.toml", t)
        cases.append(("value absent", r, "absent from the anchored line"))
        # value does not round to display
        r = self.tree("rounding")
        t = self.read(r, "bench/headlines.toml").replace(
            '[nongate.headroom_qwen_fp8_bf16]\nvalue = "13.02"\ndisplay = "13.0"',
            '[nongate.headroom_qwen_fp8_bf16]\nvalue = "13.02"\ndisplay = "13.1"', 1)
        self.write(r, "bench/headlines.toml", t)
        cases.append(("wrong display", r, "rounds to"))
        # non-gate name collides with a baseline key
        r = self.tree("collision")
        t = self.read(r, "bench/headlines.toml") + '''
[nongate.fp8_decode_8k_ms]
value = "1.0"
display = "1.0"
source = { path = "docs/bench/inkling-2-mini.md", anchor = "| DSpark MTP | **42.0 tok/s** (23.8 ms/token) | **132.9 tok/s** (61.7 ms/step) |" }
measured = "x"
'''
        self.write(r, "bench/headlines.toml", t)
        cases.append(("collision", r, "collides with a baseline metric key"))
        for name, root, needle in cases:
            with self.subTest(name):
                cfg, baseline = RN.load(root)
                with self.assertRaises(RN.ReadmeError) as x:
                    RN.validate(root, cfg, baseline)
                self.assertIn(needle, str(x.exception))

    def test_anchor_inside_generated_region_fails(self):
        root = self.tree()
        path = "docs/bench/qwen4-35b-a3b.md"
        text = self.read(root, path)
        anchor = "| FP8 | bf16 | 640k (655,360) | 767864f4 | 116.51 | **13.02**"
        line = next(l for l in text.splitlines() if anchor in l)
        self.write(root, path, text.replace(line, f"{RN.START}\n{line}\n{RN.END}", 1))
        cfg, baseline = RN.load(root)
        with self.assertRaises(RN.ReadmeError) as x:
            RN.validate(root, cfg, baseline)
        self.assertIn("inside a generated region", str(x.exception))

    def test_hand_edit_in_generated_region_fails_check(self):
        root = self.tree()
        readme = self.read(root, "README.md")
        bad = readme.replace("5,428", "5,429", 1)
        self.assertNotEqual(bad, readme)
        self.write(root, "README.md", bad)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = RN.check(root)
        self.assertEqual(rc, 1)
        diff = out.getvalue()
        self.assertIn("-", diff)
        self.assertIn("+", diff)
        self.assertIn("5,429", diff)
        self.assertIn("5,428", diff)

    def test_check_write_round_trip(self):
        root = self.tree()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(RN.check(root), 0)
        self.assertIn("readme-numbers: README headline matches", out.getvalue())
        # blank the generated region and round-trip through --write
        readme = self.read(root, "README.md")
        a = readme.index(RN.START) + len(RN.START)
        b = readme.index(RN.END)
        self.write(root, "README.md", readme[:a] + "\n" + readme[b:])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(RN.check(root), 1)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(RN.write(root), 0)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(RN.check(root), 0)
        self.assertEqual(self.read(root, "README.md"), readme)

    def test_missing_markers_fails(self):
        root = self.tree()
        self.write(root, "README.md", self.read(root, "README.md").replace(RN.START, "", 1))
        with self.assertRaises(RN.ReadmeError) as x:
            RN.expected_readme(root)
        self.assertIn("markers", str(x.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
