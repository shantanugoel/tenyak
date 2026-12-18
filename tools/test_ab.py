#!/usr/bin/env python3
"""Tests for `tools/ab` (issue #103): CLI modes, ABBA fresh processes, lease
refusal, provenance rules, verdicts, result JSON and the summary line.

CPU only, no lease, no GPU, no model load: every test injects a fake runner
that returns canned JSON, and a fake quiet-lock module that reports the three
descriptors as held.  Every fake `TENYAK_*` name is assembled from fragments,
so the knob registry's completeness scan never sees an unregistered name.
"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
REAL_ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import importlib.machinery
import importlib.util

_LOADER = importlib.machinery.SourceFileLoader("ab_under_test", os.path.join(REAL_ROOT, "tools", "ab"))
_SPEC = importlib.util.spec_from_loader("ab_under_test", _LOADER)
AB = importlib.util.module_from_spec(_SPEC)
_LOADER.exec_module(AB)

# assembled from fragments (see tools/test_provenance.py)
SPEC_K = "TENYAK_" + "SPEC_K"
FAKE_X = "TENYAK_" + "AB_X"
FAKE_OTHER = "TENYAK_" + "AB_OTHER"
SECRET_NAME = "TENYAK_" + "AB_API_" + "KEY"
STRAY_NAME = "TENYAK_" + "AB_STRAY"


HEAD = "a" * 40
PREV = "b" * 40


def fake_git(argv, **kwargs):
    if argv[:3] == ["git", "rev-parse", "--verify"]:
        for sha in (HEAD, PREV):
            if argv[3] == f"{sha}^{{commit}}":
                return subprocess.CompletedProcess(argv, 0, stdout=sha + "\n")
    return subprocess.CompletedProcess(argv, 1, stdout="")


class FakeQuiet:
    class QuietLockError(Exception):
        pass

    def __init__(self, held=("gpu", "bench", "quiet")):
        self.held = set(held)
        self.reject_calls = []

    def held_fd(self, kind, root=None):
        return 99 if kind in self.held else None

    def reject_inherited(self, kinds, who, root=None):
        self.reject_calls.append((tuple(kinds), who))
        found = [k for k in kinds if k in self.held]
        if found:
            raise FakeQuiet.QuietLockError(
                f"{who} inherited a held {'/'.join(sorted(found))} lock (fd 7): "
                "a lease inside a lease deadlocks -- run the job directly, or unwrap the outer one")


def make_prov(sha=HEAD, **kw):
    p = {
        "git_sha": sha, "dirty": False, "kernel_id": "1" * 64, "numerics_epoch": 1,
        "lt_table_hash": "2" * 64, "model_fingerprint": "3" * 64, "knobs": {},
        "coded": {"phase": "ready", "matrices": 279, "ready_s": 0.25},
        "mem_available_start_gib": 100.0, "mem_available_min_gib": 90.0,
        "gpu_clock_mhz": 2000, "mem_clock_mhz": None, "cublaslt_version": 130101,
        "kv_dtype": "bf16", "holder_mapped": False,
    }
    p.update(kw)
    return p


def make_doc(tool, metric, value, prov, steady=True, passes=2):
    key, _, _ = AB.UNITS[(tool, metric)]
    ps = [{"pass": i + 1, "steady": steady if i == passes - 1 else False, key: value * (0.9 if i < passes - 1 else 1.0)}
          for i in range(passes)]
    if not steady and len(ps) > 1:
        ps[0]["steady"] = True
    return {"schema_version": 1, "tool": tool, "started_unix_s": 1, "provenance": prov,
            "metrics": {"passes": ps}}


def arms_order(repeat):
    return ["A" if i % 4 in (0, 3) else "B" for i in range(2 * repeat)]


def script_docs(a_docs, b_docs, repeat=2):
    counts = {"A": 0, "B": 0}
    out = []
    for arm in arms_order(repeat):
        src = a_docs if arm == "A" else b_docs
        out.append(src[counts[arm]])
        counts[arm] += 1
    return out


class FakeRunner:
    def __init__(self, docs):
        self.docs = list(docs)
        self.calls = []
        self.n = 0

    def __call__(self, argv, env):
        self.calls.append((list(argv), dict(env)))
        doc = self.docs[self.n]
        self.n += 1
        if callable(doc):
            doc = doc(argv, env, self.n - 1)
        if isinstance(doc, tuple):
            if len(doc) == 2:
                return AB.ProcResult(doc[0], doc[1], "")
            return AB.ProcResult(*doc)
        return AB.ProcResult(0, doc, "")


class AbTest(unittest.TestCase):
    def setUp(self):
        self._env = dict(os.environ)
        for k in [k for k in os.environ if k.startswith("TENYAK_")]:
            del os.environ[k]
        tmp = os.path.join(REAL_ROOT, "tmp")
        os.makedirs(tmp, exist_ok=True)
        self.tmp = self.enterContext(tempfile.TemporaryDirectory(dir=tmp, prefix="ab-tests-"))
        self.enterContext(mock.patch.object(AB, "subprocess", mock.Mock(run=fake_git)))
        self.enterContext(mock.patch.object(AB.load_gate(REAL_ROOT).gate_models, "takes_engine_flags",
                                            return_value=True))

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env)

    def argv(self, mode="commits", **over):
        a = ["--bench", "multibench", "--model", "qwen_fp8", "--set", "1x", "--drafter", "mtp",
             "--repeat", "2", "--expect-a", HEAD, "--expect-b", HEAD]
        if mode == "null":
            a += ["--null", "--bin", "target/release"]
        elif mode == "knobs":
            a += ["--bin", "target/release", "--a", f"{SPEC_K}=0", "--b", ""]
        else:
            a += ["--a-bin", "target/release-a", "--b-bin", "target/release-b"]
        a += ["--out", os.path.join(self.tmp, over.pop("out_name", "out"))]
        for k, v in over.items():
            if v is False:
                continue
            if v is True:
                a.append("--" + k.replace("_", "-"))
            else:
                a += ["--" + k.replace("_", "-"), str(v)]
        return a

    def run_ab(self, argv, docs, quiet=None, runner=None, **kw):
        quiet = quiet if quiet is not None else FakeQuiet()
        runner = runner if runner is not None else FakeRunner(docs)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = AB.run(argv, runner=runner, quiet=quiet, root=REAL_ROOT,
                              environ=dict(os.environ), **kw)
            except AB.UsageError as x:
                print(f"ab: {x}", file=err)
                code = 2
            except AB.Refusal as x:
                print(f"ab: refusal: {x}", file=err)
                code = 3
            except AB.RunFailure as x:
                print(f"ab: run failed: {x}", file=err)
                code = 1
        return code, runner, quiet, out.getvalue(), err.getvalue()

    def out_dir(self, name="out"):
        return os.path.join(self.tmp, name)

    def read_result(self, name="out"):
        with open(os.path.join(self.out_dir(name), "result.json"), encoding="utf-8") as f:
            return json.load(f)

    def read_summary(self, name="out"):
        with open(os.path.join(self.out_dir(name), "summary.txt"), encoding="utf-8") as f:
            return f.read().strip()

    def docs(self, a_vals, b_vals, prov_a=None, prov_b=None, tool="multibench", metric="decode", **kw):
        pa = [prov_a] * len(a_vals) if isinstance(prov_a, dict) or prov_a is None else prov_a
        pb = [prov_b] * len(b_vals) if isinstance(prov_b, dict) or prov_b is None else prov_b
        a_docs = [make_doc(tool, metric, v, (pa[i] or make_prov()), **kw) for i, v in enumerate(a_vals)]
        b_docs = [make_doc(tool, metric, v, (pb[i] or make_prov()), **kw) for i, v in enumerate(b_vals)]
        return script_docs(a_docs, b_docs, repeat=len(a_vals))

    # ---- CLI, order and process count -------------------------------------
    def test_abba_order_and_fresh_processes(self):
        argv = self.argv(mode="null") + ["--repeat", "4"]
        # --repeat appears twice; argparse takes the last one (4)
        docs = self.docs([100.0] * 4, [100.0] * 4)
        code, runner, _, out, _ = self.run_ab(argv, docs)
        self.assertEqual(code, 0)
        self.assertEqual(len(runner.calls), 8)
        arms = []
        for i, (cargv, _env) in enumerate(runner.calls):
            jp = cargv[cargv.index("--json") + 1]
            arms.append(os.path.basename(jp).split("-")[1].split(".")[0])
        self.assertEqual(arms, ["A", "B", "B", "A", "A", "B", "B", "A"])
        # every process has its own json path and a fresh call
        self.assertEqual(len({c[0][c[0].index("--json") + 1] for c in runner.calls}), 8)
        # the bench argv is the one builder's shape
        arg = runner.calls[0][0]
        self.assertEqual(arg[0], "target/release/multibench")
        self.assertIn("--repeat", arg)
        self.assertEqual(arg[arg.index("--repeat") + 1], "2")
        self.assertIn("--json", arg)
        self.assertEqual(self.read_summary(), out.strip())

    def test_repeat_one_refused_before_any_run(self):
        argv = self.argv(mode="null") + ["--repeat", "1"]
        docs = self.docs([100.0], [100.0])
        code, runner, _, _, err = self.run_ab(argv, docs)
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])
        self.assertIn("--repeat", err)

    # ---- verdicts ---------------------------------------------------------
    def test_nonpositive_metric_refused(self):
        # zero/negative arm inputs are refused before any division, not ZeroDivisionError
        for a, b in [
            ([0.0, 10.0], [10.0, 10.0]),
            ([10.0, 10.0], [0.0, 10.0]),
            ([-1.0, 10.0], [10.0, 10.0]),
            ([10.0, 10.0], [10.0, -2.0]),
        ]:
            with self.subTest(a=a, b=b):
                with self.assertRaises(AB.Refusal):
                    AB.verdict_of({"A": a, "B": b}, True, 1.0)

    def test_b_faster(self):
        docs = self.docs([100.0, 100.0], [110.0, 111.0])
        code, _, _, _, _ = self.run_ab(self.argv(), docs)
        self.assertEqual(code, 0)
        self.assertEqual(self.read_result()["verdict"], "B faster")
        self.assertIn("paired +", self.read_summary())

    def test_b_slower(self):
        docs = self.docs([100.0, 100.0], [80.0, 81.0])
        code, _, _, _, _ = self.run_ab(self.argv(), docs)
        self.assertEqual(code, 0)
        self.assertEqual(self.read_result()["verdict"], "B slower")

    def test_no_difference_and_null_exit_codes(self):
        # low noise, no direction
        docs = self.docs([100.0, 100.1], [100.05, 100.0])
        code, _, _, _, _ = self.run_ab(self.argv(mode="null"), docs)
        self.assertEqual(code, 0)
        self.assertEqual(self.read_result()["verdict"], "no difference")
        # null with high noise is exit 4
        docs = self.docs([100.0, 130.0], [101.0, 102.0])
        code, _, _, _, _ = self.run_ab(self.argv(mode="null", out_name="out2"), docs)
        self.assertEqual(code, 4)
        self.assertEqual(self.read_result("out2")["verdict"], "inconclusive (noisy)")
        # null with a directional result is also exit 4
        docs = self.docs([100.0, 100.0], [110.0, 111.0])
        code, _, _, _, _ = self.run_ab(self.argv(mode="null", out_name="out3"), docs)
        self.assertEqual(code, 4)
        self.assertEqual(self.read_result("out3")["verdict"], "B faster")

    def test_inconclusive_and_mixed_signs_and_noise_above_mean(self):
        # mixed signs, high spread -> inconclusive exit 4
        docs = self.docs([100.0, 110.0], [105.0, 105.0])
        code, _, _, _, _ = self.run_ab(self.argv(out_name="mixed"), docs)
        self.assertEqual(code, 4)
        self.assertEqual(self.read_result("mixed")["verdict"], "inconclusive (noisy)")
        # mean gain but noise above it -> not B faster
        docs = self.docs([100.0, 100.0], [101.0, 112.0])
        code, _, _, _, _ = self.run_ab(self.argv(out_name="noisy"), docs)
        self.assertNotEqual(self.read_result("noisy")["verdict"], "B faster")
        self.assertEqual(code, 4)
        # mixed signs with low noise: no difference (mean inside the bar)
        docs = self.docs([100.0, 100.2], [100.1, 100.1])
        code, _, _, _, _ = self.run_ab(self.argv(out_name="lowmix"), docs)
        self.assertEqual(self.read_result("lowmix")["verdict"], "no difference")
        self.assertEqual(code, 0)

    def test_ctxbench_metric_and_run_failures(self):
        argv = ["--bench", "ctxbench", "--model", "qwen_fp8", "--len", "8192", "--chunk", "8192",
                "--repeat", "2", "--expect-a", HEAD, "--expect-b", HEAD, "--a-bin", "target/release-a",
                "--b-bin", "target/release-b", "--out", self.out_dir("ctx")]
        # decode ms: smaller is better -> 24 vs 26 is B faster
        docs = self.docs([26.0, 26.0], [24.0, 24.0], tool="ctxbench", metric="decode")
        code, runner, _, _, _ = self.run_ab(argv, docs)
        self.assertEqual(code, 0)
        self.assertEqual(self.read_result("ctx")["verdict"], "B faster")
        self.assertIn("ms/token", self.read_summary("ctx"))
        self.assertIn("--wait-resident", runner.calls[0][0])
        self.assertNotIn("--metric", runner.calls[0][0])
        # prefill tps: higher is better
        docs = self.docs([1000.0, 1000.0], [1200.0, 1200.0], tool="ctxbench", metric="prefill")
        argv2 = argv + ["--metric", "prefill", "--out", self.out_dir("prefill")]
        code, _, _, _, _ = self.run_ab(argv2, docs)
        self.assertEqual(code, 0)
        self.assertEqual(self.read_result("prefill")["verdict"], "B faster")
        # a non-steady last pass is a run failure
        docs = self.docs([26.0, 26.0], [24.0, 24.0], tool="ctxbench", metric="decode", steady=False)
        code, _, _, _, err = self.run_ab(argv + ["--out", self.out_dir("unsteady")], docs)
        self.assertEqual(code, 1)
        self.assertIn("not steady", err)
        # a single pass is a run failure
        docs = self.docs([26.0, 26.0], [24.0, 24.0], tool="ctxbench", metric="decode", passes=1)
        code, _, _, _, err = self.run_ab(argv + ["--out", self.out_dir("onepass")], docs)
        self.assertEqual(code, 1)
        self.assertIn("at least 2", err)
        # a non-finite metric is a run failure
        docs = self.docs([26.0, float("nan")], [24.0, 24.0], tool="ctxbench", metric="decode")
        code, _, _, _, err = self.run_ab(argv + ["--out", self.out_dir("nan")], docs)
        self.assertEqual(code, 1)
        self.assertIn("not finite", err)

    # ---- provenance rules -------------------------------------------------
    def test_coded_phase_rules(self):
        for phase in ("none", "off"):
            docs = self.docs([100.0, 100.0], [100.0, 100.0],
                             prov_a=make_prov(coded={"phase": phase, "matrices": 0, "ready_s": None}),
                             prov_b=make_prov(coded={"phase": phase, "matrices": 0, "ready_s": None}))
            code, _, _, _, err = self.run_ab(self.argv(out_name=phase), docs)
            self.assertEqual(code, 0, err)
        for phase in ("packing", "pending"):
            docs = self.docs([100.0, 100.0], [100.0, 100.0],
                             prov_a=make_prov(coded={"phase": phase, "matrices": 0, "ready_s": None}),
                             prov_b=make_prov(coded={"phase": phase, "matrices": 0, "ready_s": None}))
            code, _, _, _, err = self.run_ab(self.argv(out_name=phase), docs)
            self.assertEqual(code, 3)
            self.assertIn("not settled", err)
        # a coded matrices change is refused unless --allow-change coded
        docs = self.docs([100.0, 100.0], [100.0, 100.0],
                         prov_a=make_prov(coded={"phase": "ready", "matrices": 1, "ready_s": 0.2}),
                         prov_b=make_prov(coded={"phase": "ready", "matrices": 2, "ready_s": 0.3}))
        code, _, _, _, err = self.run_ab(self.argv(out_name="coded"), docs)
        self.assertEqual(code, 3)
        self.assertIn("coded", err)
        code, _, _, _, _ = self.run_ab(self.argv(out_name="codedok", allow_change="coded"), docs)
        self.assertEqual(code, 0)

    def test_fingerprint_and_kv_change_allowlist(self):
        pa = make_prov(model_fingerprint="a" * 64)
        pb = make_prov(model_fingerprint="b" * 64)
        docs = self.docs([100.0, 100.0], [100.0, 100.0], prov_a=pa, prov_b=pb)
        code, _, _, _, err = self.run_ab(self.argv(out_name="fp"), docs)
        self.assertEqual(code, 3)
        self.assertIn("model_fingerprint", err)
        code, _, _, _, _ = self.run_ab(self.argv(out_name="fpok", allow_change="model_fingerprint"), docs)
        self.assertEqual(code, 0)
        pa = make_prov(kv_dtype="fp8")
        pb = make_prov(kv_dtype="bf16")
        docs = self.docs([100.0, 100.0], [100.0, 100.0], prov_a=pa, prov_b=pb)
        code, _, _, _, err = self.run_ab(self.argv(out_name="kv"), docs)
        self.assertEqual(code, 3)
        self.assertIn("kv_dtype", err)
        code, _, _, _, _ = self.run_ab(self.argv(out_name="kvok", allow_change="kv_dtype"), docs)
        self.assertEqual(code, 0)
        # allow-change is a strict allowlist, and a usage error with --null
        for field in ("kernel_id", "foo"):
            code, runner, _, _, err = self.run_ab(self.argv(allow_change=field), self.docs([100.0, 100.0], [100.0, 100.0]))
            self.assertEqual(code, 2)
            self.assertIn("coded", err)
            self.assertEqual(runner.calls, [])
        code, runner, _, _, _ = self.run_ab(self.argv(mode="null", allow_change="coded"),
                                            self.docs([100.0, 100.0], [100.0, 100.0]))
        self.assertEqual(code, 2)
        self.assertEqual(runner.calls, [])

    def test_same_knobs_and_empty_knobs_are_usage_errors_before_runs(self):
        for a, b in ((f"{FAKE_X}=1", f"{FAKE_X}=1"), ("", "")):
            argv = ["--bench", "multibench", "--model", "qwen_fp8", "--set", "1x", "--drafter", "mtp",
                    "--repeat", "2", "--expect-a", HEAD, "--expect-b", HEAD, "--bin", "target/release",
                    "--a", a, "--b", b, "--out", self.out_dir("same")]
            code, runner, _, _, err = self.run_ab(argv, self.docs([100.0, 100.0], [100.0, 100.0]))
            self.assertEqual(code, 2)
            self.assertEqual(runner.calls, [])
            self.assertIn("declare the same knobs", err)

    def test_a_drafters_engine_settings_go_as_flags(self):
        argv = self.argv(out_name="plain")
        argv[argv.index("--drafter") + 1] = "plain"
        code, runner, _, _, err = self.run_ab(argv, self.docs([100.0, 100.0], [100.0, 100.0]))
        self.assertEqual(code, 0, err)
        for got_argv, _ in runner.calls:
            self.assertEqual(got_argv[-2:], ["--spec-k", "0"])

    def drafter_argv(self, out_name="drafters", a="mtp", b="dflash", allow="engine", bench="multibench"):
        argv = ["--bench", bench, "--model", "qwen_fp8", "--set", "1x", "--repeat", "2",
                "--expect-a", HEAD, "--expect-b", HEAD, "--bin", "target/release",
                "--a-drafter", a, "--b-drafter", b, "--out", self.out_dir(out_name)]
        return argv + (["--allow-change", allow] if allow else [])

    def test_drafter_mode_runs_one_binary_with_each_arms_engine_flags(self):
        code, runner, _, out, err = self.run_ab(self.drafter_argv(a="plain"),
                                                self.docs([100.0, 100.0], [100.0, 100.0]))
        self.assertEqual(code, 0, err)
        gm = AB.load_gate(REAL_ROOT).gate_models
        catalog = gm.load_models(REAL_ROOT)
        want = {name: gm.engine_args(catalog["drafters"][name]["engine"]) for name in ("plain", "dflash")}
        self.assertNotEqual(want["plain"], want["dflash"])
        for (got_argv, _), arm in zip(runner.calls, arms_order(2)):
            flags = want["plain" if arm == "A" else "dflash"]
            self.assertEqual(got_argv[-len(flags):], flags)
        self.assertEqual(len({got_argv[0] for got_argv, _ in runner.calls}), 1)
        res = self.read_result("drafters")
        self.assertIn('"a_drafter": "plain"', json.dumps(res))
        self.assertIn('"b_drafter": "dflash"', json.dumps(res))
        self.assertIn("multibench qwen_fp8 1x plain->dflash", self.read_summary("drafters"))

    def test_drafter_mode_refusals_come_before_any_run(self):
        base = self.drafter_argv("refused")
        other = list(base)
        other[other.index("--expect-b") + 1] = PREV
        cases = [
            (self.drafter_argv("refused", allow=None), "--allow-change engine"),
            (self.drafter_argv("refused", allow="kv_dtype"), "--allow-change engine"),
            (self.drafter_argv("refused", b="mtp"), "same drafter"),
            (self.drafter_argv("refused", bench="ctxbench"), "only for --bench multibench"),
            (base + ["--drafter", "mtp"], "--drafter cannot be combined"),
            (base + ["--a", f"{FAKE_X}=1", "--b", ""], "choose exactly one mode"),
            (base + ["--a-bin", "x", "--b-bin", "y"], "choose exactly one mode"),
            (self.drafter_argv("refused", b="dspark"), "has no drafter 'dspark'"),
            (other, "must name the same commit"),
        ]
        for argv, needle in cases:
            code, runner, _, _, err = self.run_ab(argv, [])
            self.assertEqual((code, runner.calls), (2, []), needle)
            self.assertIn(needle, err)

    def test_ab_prompt_sets_resolve_and_unknown_sets_are_refused(self):
        argv = self.argv(out_name="agent")
        argv[argv.index("--set") + 1] = "agent4x"
        code, runner, _, _, err = self.run_ab(argv, self.docs([100.0, 100.0], [100.0, 100.0]))
        self.assertEqual(code, 0, err)
        want = AB.load_gate(REAL_ROOT).gate_models.load_models(REAL_ROOT)["ab_prompt_sets"]["agent4x"]
        got = runner.calls[0][0]
        self.assertEqual(got[got.index("--prompts") + 1], ",".join(want))
        argv = self.argv(out_name="nope")
        argv[argv.index("--set") + 1] = "agent8x"
        code, runner, _, _, err = self.run_ab(argv, [])
        self.assertEqual((code, runner.calls), (2, []))
        self.assertIn("has no prompt set 'agent8x'", err)
        self.assertIn("ctx8k1x", err)

    def test_kv_cache_dtype_and_budget_go_to_both_arms(self):
        argv = self.argv(out_name="kv", kv_cache_dtype="nvfp4", budget=16384)
        code, runner, _, _, err = self.run_ab(argv, self.docs([100.0, 100.0], [100.0, 100.0]))
        self.assertEqual(code, 0, err)
        self.assertEqual(len(runner.calls), 4)
        for got_argv, _ in runner.calls:
            self.assertEqual(got_argv[got_argv.index("--kv-cache-dtype") + 1], "nvfp4")
            self.assertEqual(got_argv[got_argv.index("--budget") + 1], "16384")
        summary = self.read_summary("kv")
        self.assertIn("budget 16384", summary)
        self.assertIn("kv nvfp4", summary)
        argv = ["--bench", "ctxbench", "--model", "qwen_fp8", "--len", "8192", "--chunk", "8192",
                "--repeat", "2", "--expect-a", HEAD, "--expect-b", HEAD, "--a-bin", "target/release-a",
                "--b-bin", "target/release-b", "--kv-cache-dtype", "nvfp4", "--out", self.out_dir("kvctx")]
        docs = self.docs([26.0, 26.0], [26.0, 26.0], tool="ctxbench", metric="decode")
        code, runner, _, _, err = self.run_ab(argv, docs)
        self.assertEqual(code, 0, err)
        self.assertEqual(len(runner.calls), 4)
        for got_argv, _ in runner.calls:
            self.assertEqual(got_argv[got_argv.index("--kv-cache-dtype") + 1], "nvfp4")
        for over, needle in (({"kv_cache_dtype": "int4"}, "has no KV format 'int4'"),
                             ({"budget": 0}, "--budget must be positive")):
            code, runner, _, _, err = self.run_ab(self.argv(out_name="bad", **over), [])
            self.assertEqual((code, runner.calls), (2, []), needle)
            self.assertIn(needle, err)
        argv = ["--bench", "ctxbench", "--model", "qwen_fp8", "--repeat", "2", "--expect-a", HEAD,
                "--expect-b", HEAD, "--null", "--bin", "target/release", "--budget", "64",
                "--out", self.out_dir("bad")]
        code, runner, _, _, err = self.run_ab(argv, [])
        self.assertEqual((code, runner.calls), (2, []))
        self.assertIn("--budget is only for --bench multibench", err)

    def test_a_commit_older_than_the_engine_flags_is_refused(self):
        gm = AB.load_gate(REAL_ROOT).gate_models
        with mock.patch.object(gm, "takes_engine_flags", return_value=False):
            code, runner, _, _, err = self.run_ab(self.argv(out_name="old"),
                                                  self.docs([100.0, 100.0], [100.0, 100.0]))
        self.assertEqual(code, 3, err)
        self.assertEqual(runner.calls, [])
        self.assertIn("predates the engine flags", err)

    def test_differing_engine_provenance_is_refused(self):
        a, b = make_prov(engine={"spec_k": 2}), make_prov(engine={"spec_k": 1})
        docs = self.docs([100.0, 100.0], [100.0, 100.0], prov_a=a, prov_b=b)
        code, _, _, _, err = self.run_ab(self.argv(out_name="engine"), docs)
        self.assertEqual(code, 3)
        self.assertIn("engine differs", err)
        docs = self.docs([100.0, 100.0], [100.0, 100.0], prov_a=a, prov_b=b)
        code, _, _, _, err = self.run_ab(self.argv(out_name="allowed", allow_change="engine"), docs)
        self.assertEqual(code, 0, err)

    def test_within_arm_drift_and_ready_s_clocks_memory_excluded(self):
        pa = [make_prov(coded={"phase": "ready", "matrices": 279, "ready_s": 0.1},
                        gpu_clock_mhz=2000, mem_available_min_gib=80.0, started_unix_s=1),
              make_prov(coded={"phase": "ready", "matrices": 279, "ready_s": 0.9},
                        gpu_clock_mhz=2100, mem_available_min_gib=70.0, started_unix_s=9)]
        pb = [make_prov(coded={"phase": "ready", "matrices": 279, "ready_s": 0.2}),
              make_prov(coded={"phase": "ready", "matrices": 279, "ready_s": 0.8})]
        docs = self.docs([100.0, 100.0], [100.0, 100.0], prov_a=pa, prov_b=pb)
        code, _, _, _, err = self.run_ab(self.argv(out_name="ready_s"), docs)
        self.assertEqual(code, 0, err)
        # differing coded.matrices within an arm is refused
        pa2 = [pa[0], make_prov(coded={"phase": "ready", "matrices": 280, "ready_s": 0.9})]
        docs = self.docs([100.0, 100.0], [100.0, 100.0], prov_a=pa2, prov_b=pb)
        code, _, _, _, err = self.run_ab(self.argv(out_name="matrices"), docs)
        self.assertEqual(code, 3)
        self.assertIn("coded.matrices", err)
        # within-arm kernel drift too
        pa3 = [pa[0], make_prov(kernel_id="9" * 64)]
        docs = self.docs([100.0, 100.0], [100.0, 100.0], prov_a=pa3, prov_b=pb)
        code, _, _, _, err = self.run_ab(self.argv(out_name="kerneldrift"), docs)
        self.assertEqual(code, 3)
        self.assertIn("kernel_id", err)

    def test_knob_rule(self):
        # K=1 vs K=0 where 0 is the default: B omits it from provenance
        pa = make_prov(knobs={FAKE_X: "1"})
        pb = make_prov(knobs={})
        a_argv = ["--bench", "multibench", "--model", "qwen_fp8", "--set", "1x", "--drafter", "mtp",
                  "--repeat", "2", "--expect-a", HEAD, "--expect-b", HEAD, "--bin", "target/release",
                  "--a", f"{FAKE_X}=1", "--b", f"{FAKE_X}=0", "--out", self.out_dir("knobdef")]
        code, _, _, _, err = self.run_ab(a_argv, self.docs([100.0, 100.0], [100.0, 100.0], prov_a=pa, prov_b=pb))
        self.assertEqual(code, 0, err)
        # undeclared knob present in one arm
        pa = make_prov(knobs={FAKE_X: "1", FAKE_OTHER: "2"})
        docs = self.docs([100.0, 100.0], [100.0, 100.0], prov_a=pa, prov_b=pb)
        code, _, _, _, err = self.run_ab(a_argv, docs)
        self.assertEqual(code, 3)
        self.assertIn("undeclared", err)
        # unread knob: declared difference absent from both arms
        pa = make_prov(knobs={})
        docs = self.docs([100.0, 100.0], [100.0, 100.0], prov_a=pa, prov_b=pb)
        code, _, _, _, err = self.run_ab(a_argv, docs)
        self.assertEqual(code, 3)
        self.assertIn("never reached the engine", err)
        # wrong value
        pa = make_prov(knobs={FAKE_X: "2"})
        docs = self.docs([100.0, 100.0], [100.0, 100.0], prov_a=pa, prov_b=pb)
        code, _, _, _, err = self.run_ab(a_argv, docs)
        self.assertEqual(code, 3)
        self.assertIn("declared", err)

    def test_holder_state(self):
        pa = make_prov(holder_mapped=True)
        pb = make_prov(holder_mapped=False)
        docs = self.docs([100.0, 100.0], [100.0, 100.0], prov_a=pa, prov_b=pb)
        code, _, _, _, err = self.run_ab(self.argv(out_name="holder"), docs)
        self.assertEqual(code, 3)
        self.assertIn("holder_mapped", err)

    def test_sha_mismatch_dirty_and_allow_dirty(self):
        pa = make_prov(git_sha=HEAD)
        pb = make_prov(git_sha=HEAD)
        argv = ["--bench", "multibench", "--model", "qwen_fp8", "--set", "1x", "--drafter", "mtp",
                "--repeat", "2", "--expect-a", PREV, "--expect-b", PREV, "--bin", "target/release",
                "--a", f"{FAKE_X}=1", "--b", f"{FAKE_X}=0", "--out", self.out_dir("sha2")]
        code, _, _, _, err = self.run_ab(argv, self.docs([100.0, 100.0], [100.0, 100.0], prov_a=pa, prov_b=pb))
        self.assertEqual(code, 3)
        self.assertIn(f"git_sha {HEAD} does not equal --expect-a {PREV}", err)
        # dirty tree refused without --allow-dirty, accepted and reported with it
        pa = make_prov(dirty=True)
        pb = make_prov(dirty=True)
        a_argv = ["--bench", "multibench", "--model", "qwen_fp8", "--set", "1x", "--drafter", "mtp",
                  "--repeat", "2", "--expect-a", HEAD, "--expect-b", HEAD, "--bin", "target/release",
                  "--a", f"{FAKE_X}=1", "--b", f"{FAKE_X}=0", "--out", self.out_dir("dirty")]
        dirty_argv = [x for x in a_argv]
        dirty_argv = ["--bench", "multibench", "--model", "qwen_fp8", "--set", "1x", "--drafter", "mtp",
                      "--repeat", "2", "--expect-a", HEAD, "--expect-b", HEAD, "--a-bin", "target/release-a",
                      "--b-bin", "target/release-b", "--out", self.out_dir("dirty")]
        docs = self.docs([100.0, 100.0], [100.0, 100.0], prov_a=pa, prov_b=pb)
        code, _, _, _, err = self.run_ab(dirty_argv, docs)
        self.assertEqual(code, 3)
        self.assertIn("dirty", err)
        code, _, _, _, _ = self.run_ab(dirty_argv + ["--allow-dirty", "--out", self.out_dir("dirtyok")], docs)
        self.assertEqual(code, 0)
        self.assertIn("dirty", self.read_summary("dirtyok"))
        res = self.read_result("dirtyok")
        self.assertTrue(res["provenance"]["A"]["dirty"])

    def test_secret_refused_and_absent_everywhere(self):
        argv = ["--bench", "multibench", "--model", "qwen_fp8", "--set", "1x", "--drafter", "mtp",
                "--repeat", "2", "--expect-a", HEAD, "--expect-b", HEAD, "--bin", "target/release",
                "--a", f"{SECRET_NAME}=s3cret-value", "--b", "", "--out", self.out_dir("secret")]
        docs = self.docs([100.0, 100.0], [100.0, 100.0])
        code, runner, _, out, err = self.run_ab(argv, docs)
        self.assertEqual(code, 3)
        self.assertEqual(runner.calls, [])
        self.assertNotIn(SECRET_NAME, out + err)
        self.assertNotIn("s3cret-value", out + err)
        self.assertFalse(os.path.exists(self.out_dir("secret")))
        # inherited environment: secret hidden, ordinary name refused
        env_argv = self.argv(mode="null", out_name="env")
        os.environ[SECRET_NAME] = "s3cret-value"
        code, runner, _, out, err = self.run_ab(env_argv, docs)
        self.assertEqual(code, 3)
        self.assertEqual(runner.calls, [])
        self.assertNotIn(SECRET_NAME, out + err)
        self.assertNotIn("s3cret-value", out + err)
        del os.environ[SECRET_NAME]
        os.environ[FAKE_X] = "1"
        code, runner, _, out, err = self.run_ab(env_argv, docs)
        self.assertEqual(code, 3)
        self.assertEqual(runner.calls, [])
        self.assertIn(FAKE_X, err)
        del os.environ[FAKE_X]

    def test_partial_lease_and_leased_without_lease_refused(self):
        # a partial inherited set (e.g. a short tools/gpu lease) is refused before any run
        quiet = FakeQuiet(("gpu", "bench"))
        code, runner, _, out, err = self.run_ab(self.argv(mode="null", out_name="partial"),
                                                self.docs([100.0, 100.0], [100.0, 100.0]), quiet=quiet)
        self.assertEqual(code, 3)
        self.assertEqual(runner.calls, [])
        self.assertIn("inherited a held", err)
        self.assertTrue(quiet.reject_calls)
        # --leased without all three is refused, never re-executed
        quiet = FakeQuiet(())
        # with --leased and no held descriptors:
        argv = self.argv(mode="null", out_name="leased") + ["--leased"]
        code, runner, _, _, err = self.run_ab(argv, self.docs([100.0, 100.0], [100.0, 100.0]), quiet=quiet)
        self.assertEqual(code, 3)
        self.assertEqual(runner.calls, [])
        self.assertIn("--leased", err)
        # no held descriptors, not --leased: re-exec path is built for tools/gpu --exclusive
        seen = []

        def fake_exec(cmd):
            seen.append(cmd)
            return 0

        code, runner, _, _, _ = self.run_ab(self.argv(mode="null", out_name="reexec"),
                                            self.docs([100.0, 100.0], [100.0, 100.0]), quiet=FakeQuiet(()),
                                            exec_fn=fake_exec)
        self.assertEqual(code, 0)
        self.assertTrue(seen and "tools/gpu" in seen[0][0] and "--exclusive" in seen[0])
        self.assertIn("--needs-gib", seen[0])
        self.assertEqual(runner.calls, [])

    def test_inherited_env_option_and_unknown_provenance_field(self):
        os.environ[STRAY_NAME] = "1"
        code, runner, _, out, err = self.run_ab(self.argv(mode="null"),
                                                self.docs([100.0, 100.0], [100.0, 100.0]))
        self.assertEqual(code, 3)
        self.assertEqual(runner.calls, [])
        self.assertIn(STRAY_NAME, err)
        del os.environ[STRAY_NAME]
        p = make_prov()
        p["future_field"] = 42
        docs = self.docs([100.0, 100.0], [100.0, 100.0], prov_a=p, prov_b=make_prov())
        code, _, _, _, err = self.run_ab(self.argv(mode="null", out_name="unknown"), docs)
        self.assertEqual(code, 0)
        self.assertEqual(err.count("unknown provenance field future_field: reported, not compared"), 1)
        self.assertNotIn("future_field", json.dumps(self.read_result("unknown")))

    def test_results_schema_and_summary(self):
        docs = self.docs([100.0, 100.0], [110.0, 118.0])
        code, _, _, stdout, _ = self.run_ab(self.argv(mode="null", out_name="schema"), docs)
        # null with B faster is exit 4
        self.assertEqual(code, 4)
        res = self.read_result("schema")
        self.assertEqual(sorted(res), sorted([
            "argv", "declared", "provenance", "runs", "values", "means", "pairs", "diffs_pct",
            "noise_pct", "mean_delta_pct", "verdict", "exit_code", "duration_s", "gpu_clock_mhz",
            "mem_clock_mhz", "min_mem_available_gib", "merge_base_main"]))
        self.assertEqual(res["verdict"], "B faster")
        self.assertEqual(res["values"]["A"], [100.0, 100.0])
        self.assertEqual(res["values"]["B"], [110.0, 118.0])
        self.assertEqual(len(res["runs"]), 4)
        self.assertEqual(len(res["pairs"]), 2)
        self.assertEqual(res["provenance"]["A"]["git_sha"], HEAD)
        self.assertIsNone(res["provenance"]["A"]["mem_clock_mhz"])
        self.assertNotIn(self.tmp, json.dumps(res))
        self.assertNotIn(REAL_ROOT, json.dumps(res))
        self.assertIn("<path>", res["argv"])  # path values are sanitised, not leaked
        summary = self.read_summary("schema")
        self.assertTrue(summary.startswith("ab: B faster — "))
        self.assertEqual(stdout.strip(), summary)
        line = summary.splitlines()
        self.assertEqual(len(line), 1)
        self.assertIn("A=B=" + HEAD[:9], summary)
        self.assertIn("paired", summary)
        self.assertIn("noise", summary)
        self.assertIn("A ", summary)
        self.assertIn("| B ", summary)

    def test_summary_inconclusive_says_repeat(self):
        docs = self.docs([100.0, 130.0], [101.0, 102.0])
        code, _, _, _, _ = self.run_ab(self.argv(mode="null", out_name="incon"), docs)
        self.assertEqual(code, 4)
        self.assertIn("repeat, or check machine state", self.read_summary("incon"))

    def test_declared_knob_summary(self):
        docs = self.docs([100.0, 100.0], [120.0, 121.0],
                         prov_a=make_prov(knobs={FAKE_X: "1"}), prov_b=make_prov(knobs={}))
        argv = ["--bench", "multibench", "--model", "qwen_fp8", "--set", "1x", "--drafter", "mtp",
                "--repeat", "2", "--expect-a", HEAD, "--expect-b", HEAD, "--bin", "target/release",
                "--a", f"{FAKE_X}=1", "--b", f"{FAKE_X}=0", "--out", self.out_dir("knobsum")]
        code, _, _, _, err = self.run_ab(argv, docs)
        self.assertEqual(code, 0, err)
        s = self.read_summary("knobsum")
        self.assertIn(f"A {FAKE_X}=1 | B {FAKE_X}=0", s)
        self.assertNotIn("| B -", s)


if __name__ == "__main__":
    unittest.main(verbosity=2)
