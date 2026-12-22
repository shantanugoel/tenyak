#!/usr/bin/env python3
"""Tests for `tools/readme-numbers` and `bench/headlines.toml` (issue #104/#145).

CPU only: no GPU, no lease, no build.  The current tree's rendering must
reproduce README.md; a doctored baseline changes exactly the expected cell;
every result-source, rounding and generated-region rule fails clearly; and
`--check`/`--write` round-trip on a disposable root under tmp/.
"""
import contextlib
import copy
import io
import json
import os
import pathlib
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
        root = os.path.join(self.tmp, name)
        for rel in ("README.md", "bench/headlines.toml", "bench/baseline.json", "bench/results.json",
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

    def test_current_tree_renders_readme(self):
        cfg, baseline, results = RN.load(REAL_ROOT)
        RN.validate(REAL_ROOT, cfg, baseline, results)
        readme = self.read(REAL_ROOT, "README.md")
        self.assertEqual(RN.expected_readme(REAL_ROOT, cfg, baseline, readme, results), readme)
        self.assertEqual(readme.count(RN.START), 1)
        self.assertEqual(readme.count(RN.END), 1)
        self.assertIn("**Regression gate (binary benches", readme)
        self.assertIn("**Published presets (`tenyak-serve`", readme)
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
        b = baseline["metrics"]
        def f(k, nd=1, th=False):
            return RN.fmt_num(b[k]["value"], nd, th)
        self.assertIn(f("prefill_8k_tps", 0, True), readme)
        self.assertIn(f"**{f('fp8_multi_1x_dflash_tps')} tok/s** (gate 1x)", readme)
        self.assertIn(f"{f('multi_1x_dflash_tps')} tok/s (gate 1x)", readme)
        self.assertIn("42.0 tok/s (32-token chat, v0.8.1) (historical)", readme)
        self.assertIn(f"**{f('fp8_multi_4x_dflash_tps')} tok/s** (gate 4x)", readme)
        self.assertIn("132.9 tok/s (32-token chat, v0.8.1) (historical)", readme)
        self.assertNotIn("**132.9 tok/s**", readme)
        for name, e in cfg["nongate"].items():
            self.assertIn(e["display"], readme, name)
        self.assertIn("13.0 / 20.9 GiB", readme)
        self.assertIn("9.6 / 9.9 GiB", readme)
        self.assertIn("**0.21 s** (cold: 13.3 s) (historical)", readme)
        recorded = baseline["recorded"].split("T")[0]
        self.assertIn(f"_Baseline `{baseline['commit'][:9]}` recorded {recorded}; per-metric commits:", readme)

    def test_rounding_is_half_up(self):
        self.assertEqual(RN.fmt_num(5426.5, 0, True), "5,427")
        self.assertEqual(RN.fmt_num(9.19, 1), "9.2")
        self.assertEqual(RN.fmt_num(9.86, 2), "9.86")
        self.assertEqual(RN.fmt_num(110.78, 1), "110.8")

    def test_doctored_baseline_changes_exactly_one_cell(self):
        cfg, baseline, results = RN.load(REAL_ROOT)
        before = RN.render(REAL_ROOT, cfg, baseline, results).splitlines()
        base2 = copy.deepcopy(baseline)
        base2["metrics"]["fp8_multi_1x_dflash_tps"]["value"] = 80.04
        after = RN.render(REAL_ROOT, cfg, base2, results).splitlines()
        diff = [(a, b) for a, b in zip(before, after) if a != b]
        self.assertEqual(len(diff), 1)
        self.assertIn("| Qwen4-35B-A3B FP8 |", diff[0][0])
        self.assertIn("**80.0 tok/s** (gate 1x)", diff[0][1])
        old = RN.fmt_num(baseline["metrics"]["fp8_multi_1x_dflash_tps"]["value"], 1)
        self.assertIn(f"**{old} tok/s** (gate 1x)", diff[0][0])

    def test_result_source_and_display_failures(self):
        cases = []
        r = self.tree("missing_result")
        rp = os.path.join(r, "bench/results.json")
        data = json.loads(pathlib.Path(rp).read_text())
        del data["results"]["nongate.headroom_qwen_fp8_bf16"]
        pathlib.Path(rp).write_text(json.dumps(data))
        cases.append(("missing result", r, "not found in bench/results.json"))

        r = self.tree("status")
        rp = os.path.join(r, "bench/results.json")
        data = json.loads(pathlib.Path(rp).read_text())
        data["results"]["nongate.headroom_qwen_fp8_bf16"]["status"] = "not measured"
        pathlib.Path(rp).write_text(json.dumps(data))
        cases.append(("not measured status", r, "not measured"))

        r = self.tree("rounding")
        t = self.read(r, "bench/headlines.toml").replace('display = "13.0"', 'display = "13.1"', 1)
        self.write(r, "bench/headlines.toml", t)
        cases.append(("wrong display", r, "rounds to"))

        r = self.tree("tokens")
        t = self.read(r, "bench/headlines.toml").replace('display = "320k"', 'display = "384k"', 1)
        self.write(r, "bench/headlines.toml", t)
        cases.append(("token display", r, "!= token value"))

        r = self.tree("duplicate")
        t = self.read(r, "bench/headlines.toml") + '\n[nongate.fp8_decode_8k_ms]\nresult = "nongate.fp8_decode_8k_ms"\ndisplay = "1.0"\nvalue = "1.0"\nsource = { path = "docs/bench/qwen4-35b-a3b.md", anchor = "x" }\n'
        self.write(r, "bench/headlines.toml", t)
        cases.append(("collision", r, "collides with a baseline metric key"))

        r = self.tree("baseline_result")
        rp = os.path.join(r, "bench/results.json")
        data = json.loads(pathlib.Path(rp).read_text())
        del data["results"]["baseline.prefill_8k_tps"]
        pathlib.Path(rp).write_text(json.dumps(data))
        cases.append(("baseline result missing", r, "has no bench/results.json entry"))

        r = self.tree("duplicate_field")
        t = self.read(r, "bench/headlines.toml").replace(
            '[nongate.headroom_qwen_fp8_bf16]\nresult = "nongate.headroom_qwen_fp8_bf16"\ndisplay = "13.0"',
            '[nongate.headroom_qwen_fp8_bf16]\nresult = "nongate.headroom_qwen_fp8_bf16"\ndisplay = "13.0"\nvalue = "13.02"', 1)
        self.write(r, "bench/headlines.toml", t)
        cases.append(("duplicated value", r, "must not duplicate"))
        for name, root, needle in cases:
            with self.subTest(name):
                cfg, baseline, results = RN.load(root)
                with self.assertRaises(RN.ReadmeError) as x:
                    RN.validate(root, cfg, baseline, results)
                self.assertIn(needle, str(x.exception))

    def test_hand_edit_in_generated_region_fails_check(self):
        root = self.tree()
        readme = self.read(root, "README.md")
        b = json.load(open(os.path.join(REAL_ROOT, "bench/baseline.json")))["metrics"]
        old = RN.fmt_num(b["prefill_8k_tps"]["value"], 0, True)
        new = RN.fmt_num(b["prefill_8k_tps"]["value"] + 1, 0, True)
        bad = readme.replace(old, new, 1)
        self.assertNotEqual(bad, readme)
        self.write(root, "README.md", bad)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = RN.check(root)
        self.assertEqual(rc, 1)
        diff = out.getvalue()
        self.assertIn("-", diff)
        self.assertIn("+", diff)
        self.assertIn(new, diff)
        self.assertIn(old, diff)

    def test_check_write_round_trip(self):
        root = self.tree()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(RN.check(root), 0)
        self.assertIn("readme-numbers: README headline matches", out.getvalue())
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
