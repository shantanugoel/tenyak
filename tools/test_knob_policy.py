#!/usr/bin/env python3
"""Tests for the knob registry's gate projection (issue #92): `tools/knob-policy.json`,
the gate's preflight and expiry refusal, its redaction, and the report controls.

Everything runs against disposable roots under this checkout's `tmp/` with fake
leases: no real lock, GPU, run directory, git note or nested gate, and a gate is
only ever spawned far enough to be refused.  The environment is scrubbed of
`TENYAK_*` exactly as `QuietTest` does, so a variable the gate itself exports
(its own `TENYAK_KERNEL_DIR`, `TENYAK_HOLD=0`) cannot change a result.
"""

import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REAL_ROOT = os.path.dirname(HERE)
TOOLS = ("gate", "gate_models.py", "quiet_lock.py")
LOCKS = ("gpu.lock", "gpu.bench.lock", "gpu.mem.lock")
SENTINEL = "registry92-sentinel"
# every synthetic name is assembled from fragments: this file is itself scanned by
# the registry-completeness test, so it must not hold an unregistered literal
EXTRA = "TENYAK_" + "EXTRA_TOKEN"
MIXED = "TENYAK_" + "Api_Key"
SECRET = "TENYAK_" + "API_KEY"          # assembled, so this file is not itself evidence
UNKNOWN = "TENYAK_" + "NOT_REGISTERED"

if HERE not in sys.path:
    sys.path.insert(0, HERE)


def scrub_env(extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("TENYAK_")}
    env.setdefault("PATH", "/usr/bin:/bin")
    env.update(extra or {})
    return env


def git(root, *args):
    return subprocess.run(["git", "-C", root, "-c", "user.email=t@example.invalid", "-c", "user.name=t",
                           "-c", "commit.gpgsign=false", *args], capture_output=True, text=True, check=True)


def gate_module(root=REAL_ROOT):
    """`root`'s `tools/gate` as a fresh module (its ROOT is that root)."""
    path = os.path.join(root, "tools", "gate")
    tag = "knob_policy_test_gate_" + re.sub(r"\W+", "_", path)
    loader = importlib.machinery.SourceFileLoader(tag, path)
    spec = importlib.util.spec_from_loader(tag, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


class KnobPolicyTest(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        self._env, self._cwd = dict(os.environ), os.getcwd()
        self._modules = dict(sys.modules)
        self._path = list(sys.path)
        for k in [k for k in os.environ if k.startswith("TENYAK_")]:
            del os.environ[k]
        # a private root for every Gate this test builds (#168): `tools/gate unit` runs
        # this suite inside its own run, and a Gate built on the real root could share --
        # and then delete -- that run's directory.  The context removes only this tree.
        tmp = os.path.join(REAL_ROOT, "tmp")
        os.makedirs(tmp, exist_ok=True)
        self.base = self.enterContext(tempfile.TemporaryDirectory(dir=tmp, prefix="knob-policy-tests-"))

    def tearDown(self):
        os.chdir(self._cwd)
        os.environ.clear()
        os.environ.update(self._env)
        sys.modules.clear()
        sys.modules.update(self._modules)
        sys.path[:] = self._path

    # ---- disposable roots -----------------------------------------------
    def root(self, policy=None, engine_version="0.9.0", name="root"):
        """A disposable main checkout with the tools, the manifest and a policy."""
        root = os.path.join(self.base, name)
        os.makedirs(os.path.join(root, "tools"), exist_ok=True)
        os.makedirs(os.path.join(root, "tmp"), exist_ok=True)
        os.makedirs(os.path.join(root, "bench"), exist_ok=True)
        os.makedirs(os.path.join(root, "crates/tenyak-engine"), exist_ok=True)
        for f in TOOLS:
            shutil.copy2(os.path.join(REAL_ROOT, "tools", f), os.path.join(root, "tools", f))
        shutil.copy2(os.path.join(REAL_ROOT, "bench", "models.toml"), os.path.join(root, "bench", "models.toml"))
        if policy is None:
            shutil.copy2(os.path.join(REAL_ROOT, "tools", "knob-policy.json"),
                         os.path.join(root, "tools", "knob-policy.json"))
        else:
            pathlib.Path(root, "tools", "knob-policy.json").write_text(policy)
        pathlib.Path(root, "crates", "tenyak-engine", "Cargo.toml").write_text(
            f'[package]\nname = "tenyak-engine"\nversion = "{engine_version}"\nedition = "2021"\n')
        for lock in LOCKS:
            open(os.path.join(root, "tmp", lock), "w").close()
        git(root, "init", "-q", "-b", "main")
        git(root, "add", "-A")
        git(root, "commit", "-qm", "tools")
        return root

    def run_gate(self, root, argv, env=None):
        p = subprocess.run([sys.executable, os.path.join(root, "tools", "gate"), *argv], cwd=root,
                           env=scrub_env(env), capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    def args(self, **kw):
        base = dict(stages=["unit"], update_baseline=False, merge_baseline=False, allow_drift=False, base=None,
                    no_build=True, lanes=1, metrics=None, baseline_file=None, allow_env=False)
        base.update(kw)
        return types.SimpleNamespace(**base)

    # ---- the projection --------------------------------------------------
    def test_policy_loads_and_is_minimal(self):
        mod = gate_module()
        p = mod.load_knob_policy(REAL_ROOT)
        self.assertEqual(sorted(p["launcher"]), ["TENYAK_COLD_INNER", "TENYAK_GATE_INNER", "TENYAK_GPU_LEASE"])
        self.assertEqual(p["own_kernels"], "TENYAK_KERNEL_DIR")
        self.assertEqual(sorted(p["dropped"]), ["TENYAK_HOLD"])
        self.assertEqual(sorted(p["secret"]), [SECRET])
        # no row expires any more (TENYAK_LOOKUP is permanent)
        self.assertIsNone(p["earliest"])
        # the file is a projection, not a second inventory
        raw = json.loads(pathlib.Path(REAL_ROOT, "tools", "knob-policy.json").read_text())
        self.assertEqual(sorted(raw), ["dropped", "earliest_expiry", "launcher", "own_kernels", "schema", "secret"])
        self.assertIsNone(raw["earliest_expiry"])

    def test_policy_fails_closed(self):
        mod = gate_module()
        good = json.loads(pathlib.Path(REAL_ROOT, "tools", "knob-policy.json").read_text())
        earliest = {"release": [0, 10, 0], "name": "TENYAK_LOOKUP", "owner": "engine/scheduler", "count": 1}

        def with_earliest(**changes):
            return lambda p: p.update(earliest_expiry={**earliest, **changes})

        for name, mutate in [
            ("not json", None),
            ("wrong schema", lambda p: p.update(schema=2)),            ("empty launcher", lambda p: p.update(launcher=[])),
            ("a name that is not TENYAK_*", lambda p: p.update(dropped=["HOLD"])),
            ("overlapping sets", lambda p: p.update(dropped=p["launcher"])),
            ("no own kernel directory", lambda p: p.update(own_kernels="")),
            ("a malformed release", with_earliest(release=[0, 10])),
            ("a non-integer release", with_earliest(release=["0", 10, 0])),
            ("no representative name", with_earliest(name="nope")),
            ("no count", with_earliest(count=0)),
            ("a non-object expiry", lambda p: p.update(earliest_expiry="soon")),
        ]:
            with self.subTest(name):
                root = os.path.join(self.base, re.sub(r"\W+", "-", name))
                os.makedirs(os.path.join(root, "tools"), exist_ok=True)
                if mutate is None:
                    pathlib.Path(root, "tools", "knob-policy.json").write_text("{")
                else:
                    bad = json.loads(json.dumps(good))
                    mutate(bad)
                    pathlib.Path(root, "tools", "knob-policy.json").write_text(json.dumps(bad))
                with self.assertRaises(mod.KnobPolicyError) as x:
                    mod.load_knob_policy(root)
                self.assertIn("knob-policy.json", str(x.exception))
                self.assertIn("knobgen", str(x.exception))
        # a missing file is the same refusal, never a default
        with self.assertRaises(mod.KnobPolicyError):
            mod.load_knob_policy(os.path.join(self.base, "nowhere"))
        # valid JSON that is not an object is refused too, not an AttributeError
        for text in ("[]", "null", "3"):
            with self.subTest(text):
                root = os.path.join(self.base, "not-an-object-" + re.sub(r"\W+", "", text))
                os.makedirs(os.path.join(root, "tools"), exist_ok=True)
                pathlib.Path(root, "tools", "knob-policy.json").write_text(text)
                with self.assertRaises(mod.KnobPolicyError) as x:
                    mod.load_knob_policy(root)
                self.assertIn("knob-policy.json", str(x.exception))

    def test_expiry_is_numeric(self):
        mod = gate_module()
        # the real policy has no finite expiry: null means nothing to refuse at any version
        p = mod.load_knob_policy(REAL_ROOT)
        self.assertIsNone(p["earliest"])
        for v in ((0, 9, 0), (0, 9, 99), (0, 10, 0), (1, 0, 0), (9, 9, 9)):
            self.assertIsNone(mod.check_knob_expiry(p, v), v)
        # a finite expiry is still refused from its release onward
        p = {**p, "earliest": {"release": [0, 10, 0], "name": "TENYAK_LOOKUP",
                               "owner": "engine/scheduler", "count": 1}}
        self.assertIsNone(mod.check_knob_expiry(p, (0, 9, 0)))
        self.assertIsNone(mod.check_knob_expiry(p, (0, 9, 99)))
        why = mod.check_knob_expiry(p, (0, 10, 0))
        self.assertIn("expired at 0.10.0", why)
        self.assertIn("1 knob(s)", why)
        self.assertIn("TENYAK_LOOKUP", why)
        self.assertIn("owner", why)
        self.assertIsNotNone(mod.check_knob_expiry(p, (1, 0, 0)))

    def test_engine_version_is_the_authority(self):
        mod = gate_module()
        self.assertEqual(mod.engine_version(REAL_ROOT), (0, 11, 0))
        root = self.root(engine_version="0.10.0", name="v010")
        self.assertEqual(mod.engine_version(root), (0, 10, 0))
        # a version that is not x.y.z is an error, never a silently truncated tuple
        for v in ("0.10", "0.10.0.1", "0.10.x"):
            with self.subTest(v):
                bad = self.root(engine_version=v, name="v" + re.sub(r"\W+", "", v))
                with self.assertRaises(ValueError):
                    mod.engine_version(bad)

    # ---- env_check --------------------------------------------------------
    def test_kernel_directory_paths(self):
        mod = gate_module()
        p = mod.load_knob_policy(REAL_ROOT)
        kdir = os.path.join(REAL_ROOT, "kernels")
        own_link = os.path.join(self.base, "kernels-link")
        os.symlink(kdir, own_link)
        foreign = os.path.join(self.base, "foreign")
        os.makedirs(foreign, exist_ok=True)
        foreign_link = os.path.join(self.base, "foreign-link")
        os.symlink(foreign, foreign_link)
        for value, internal in [(kdir, True), (own_link, True), ("kernels", False), (foreign, False),
                                (foreign_link, False), ("", False)]:
            with self.subTest(value):
                got, stray = mod.env_check({"TENYAK_KERNEL_DIR": value}, p)
                self.assertEqual(bool(got), internal)
                self.assertEqual(bool(stray), not internal)

    def test_internal_ordinary_unknown_and_dropped(self):
        mod = gate_module()
        p = mod.load_knob_policy(REAL_ROOT)
        internal, stray = mod.env_check({
            "TENYAK_GATE_INNER": "1", "TENYAK_GPU_LEASE": "0", "TENYAK_COLD_INNER": "1",
            "TENYAK_HOLD": "0",                     # dropped: the gate decides where holders are used
            "TENYAK_CODED": "0",                    # a registered ordinary name, even at its default
            "TENYAK_NVCC_JOBS": "4",                # a build name
            UNKNOWN: "1",                           # unregistered
            "PATH": "/bin",
        }, p)
        self.assertEqual(sorted(internal), ["TENYAK_COLD_INNER", "TENYAK_GATE_INNER", "TENYAK_GPU_LEASE"])
        self.assertEqual(sorted(stray), sorted([UNKNOWN, "TENYAK_CODED", "TENYAK_NVCC_JOBS"]))
        # a registered name set to its own default is still stray
        _, stray = mod.env_check({"TENYAK_WARM": "1"}, p)
        self.assertEqual(sorted(stray), ["TENYAK_WARM"])

    def test_secret_only_run_is_non_default_and_anonymous(self):
        mod = gate_module()
        p = mod.load_knob_policy(REAL_ROOT)
        _, stray = mod.env_check({SECRET: SENTINEL}, p)
        self.assertEqual(list(stray), [SECRET])
        self.assertEqual(mod.safe_names(stray, p), ["1 secret-named variable"])
        self.assertEqual(mod.safe_env(stray, p), {"secret": "<redacted>"})
        self.assertEqual(mod.env_str(mod.safe_env(stray, p)), "secret=<redacted>")
        # two secrets stay two anonymous entries, in a deterministic order
        two = {SECRET: SENTINEL, EXTRA: "other"}
        self.assertEqual(sorted(mod.safe_env(two, p)), ["secret", "secret#2"])
        self.assertEqual(mod.safe_env(dict(reversed(list(two.items()))), p), mod.safe_env(two, p))
        self.assertEqual(mod.safe_names(two, p), ["2 secret-named variables"])
        # the mixed-case fallback of #84 still applies to a name the registry does not know
        self.assertEqual(mod.safe_env({MIXED: SENTINEL}, p), {"secret": "<redacted>"})
        self.assertEqual(mod.safe_env({"TENYAK_CODED": "0"}, p), {"TENYAK_CODED": "0"})
        for text in (mod.env_str(mod.safe_env(two, p)), " ".join(mod.safe_names(two, p))):
            self.assertNotIn(SENTINEL, text)
            self.assertNotIn(SECRET, text)

    # ---- the preflight, as a process ---------------------------------------
    def test_missing_policy_refuses_before_anything_else(self):
        root = self.root(policy="", name="no-policy")
        os.remove(os.path.join(root, "tools", "knob-policy.json"))
        rc, out = self.run_gate(root, ["unit"])
        self.assertEqual(rc, 1)
        self.assertIn("knob-policy.json", out)
        self.assertIn("knobgen", out)
        self.assertFalse(os.path.isdir(os.path.join(root, "tmp", "gate")))
        # --help still works: the policy is read after the arguments parse
        rc, out = self.run_gate(root, ["--help"])
        self.assertEqual(rc, 0)
        self.assertIn("usage:", out)

    def test_expired_release_refuses(self):
        raw = json.loads(pathlib.Path(REAL_ROOT, "tools", "knob-policy.json").read_text())
        raw["earliest_expiry"] = {"release": [0, 10, 0], "name": "TENYAK_LOOKUP",
                                  "owner": "engine/scheduler", "count": 1}
        root = self.root(policy=json.dumps(raw), engine_version="0.10.0", name="expired")
        rc, out = self.run_gate(root, ["unit"])
        self.assertEqual(rc, 1)
        self.assertIn("refusing to run", out)
        self.assertIn("expired at 0.10.0", out)
        self.assertFalse(os.path.isdir(os.path.join(root, "tmp", "gate")))

    def test_null_expiry_does_not_refuse(self):
        root = self.root(engine_version="0.10.0", name="no-expiry")
        rc, out = self.run_gate(root, ["unit"])
        # the preflight passes and the run stops only for this root's missing reference data
        self.assertEqual(rc, 2)
        self.assertIn("missing reference data", out)
        self.assertNotIn("expired", out)

    def test_stray_environment_refuses_before_the_run_directory(self):
        root = self.root(name="stray")
        rc, out = self.run_gate(root, ["exact"], env={"TENYAK_CODED": "0"})
        self.assertEqual(rc, 1)
        self.assertIn("refusing to run", out)
        self.assertIn("TENYAK_CODED", out)
        self.assertFalse(os.path.isdir(os.path.join(root, "tmp", "gate")))
        # a secret-named stray is refused too, without its name or value
        rc, out = self.run_gate(root, ["exact"], env={SECRET: SENTINEL})
        self.assertEqual(rc, 1)
        self.assertIn("refusing to run", out)
        self.assertNotIn(SENTINEL, out)
        self.assertNotIn(SECRET, out)
        self.assertFalse(os.path.isdir(os.path.join(root, "tmp", "gate")))

    def test_allow_env_cannot_record_a_baseline(self):
        root = self.root(name="baseline")
        for mode in ("--update-baseline", "--merge-baseline"):
            rc, out = self.run_gate(root, ["unit", "--allow-env", mode], env={"TENYAK_CODED": "0"})
            self.assertEqual(rc, 2)
            self.assertIn("cannot record a baseline", out)

    def test_absent_reference_data_is_reported(self):
        root = self.root(name="refs")
        rc, out = self.run_gate(root, ["unit"])
        self.assertEqual(rc, 2)
        self.assertIn("missing reference data", out)

    # ---- the report --------------------------------------------------------
    def test_report_never_shows_a_secret(self):
        mod = gate_module(self.root())
        os.environ[SECRET] = SENTINEL
        os.environ["TENYAK_CODED"] = "0"
        g = mod.Gate(self.args(stages=["unit"], allow_env=True))
        # every stage a default run needs, so finish() takes the git-note branch
        g.stages, g.cur_stage = [s for s in mod.STAGES if s not in mod.OPTIONAL], "unit"
        g.checks = [("unit", "unit tests", True, "300 passed")]
        # a step whose own overrides carry a secret
        g.record("a step", time.time(), 1.0, 0, env={SECRET: SENTINEL, "TENYAK_CHECK": "max-layers=3"})
        note = {}
        real_run = mod.subprocess.run

        def fake_run(cmd, *a, **k):
            if cmd[:2] == ["git", "notes"]:
                note["text"] = pathlib.Path(cmd[cmd.index("-F") + 1]).read_text()
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")
            return real_run(cmd, *a, **k)

        mod.subprocess.run = fake_run
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                rc = g.finish("abc123456", False, time.time() - 60)
        finally:
            mod.subprocess.run = real_run
        self.assertEqual(rc, 0)
        report = pathlib.Path(g.dir, "report.md").read_text()
        data = pathlib.Path(g.dir, "report.json").read_text()
        self.assertIn("non-default", report)
        self.assertIn("TENYAK_CODED=0", report)
        self.assertIn("secret=<redacted>", report)
        self.assertIn("TENYAK_CHECK=max-layers=3", report)  # an ordinary step override survives
        self.assertIn("text", note)
        for text in (report, data, note["text"]):
            self.assertNotIn(SENTINEL, text)
            self.assertNotIn(SECRET, text)
        # and the step table's env column keeps the two entries apart
        self.assertEqual(sorted(g.steps[0]["env"]), ["TENYAK_CHECK", "secret"])

    # ---- the namespace-aware env merge (#108) ------------------------------
    def test_merge_env_joins_namespace_entries(self):
        mod = gate_module(self.root())
        ns = "TENYAK_" + "CHECK"
        dbg = "TENYAK_" + "DEBUG"
        L3 = {ns: "max-layers=3"}
        CF = {ns: "coded-force"}
        self.assertEqual(mod.merge_env(L3, CF), {ns: "max-layers=3,coded-force"})
        self.assertEqual(mod.merge_env(CF, L3), {ns: "coded-force,max-layers=3"})
        # an identical entry is kept once; an empty string contributes nothing
        self.assertEqual(mod.merge_env(L3, {ns: "max-layers=3"}), L3)
        self.assertEqual(mod.merge_env({ns: ""}, CF), CF)
        self.assertEqual(mod.merge_env({dbg: "trace"}, {dbg: ""}), {dbg: "trace"})
        # different values, and bare vs valued, both refuse -- naming the variable and the key only
        for a, b in [("max-layers=3", "max-layers=4"), ("reset-poison", "reset-poison=all")]:
            with self.assertRaises(ValueError) as x:
                mod.merge_env({ns: a}, {ns: b})
            self.assertIn(ns, str(x.exception))
            self.assertIn(a.split("=")[0], str(x.exception))
            for value in (a, b):
                self.assertNotIn(value, str(x.exception).replace(a.split("=")[0], ""))
        # a secret-looking key is never echoed
        with self.assertRaises(ValueError) as x:
            mod.merge_env({dbg: "api_key=1"}, {dbg: "api_key=2"})
        self.assertNotIn("api_key", str(x.exception))
        # a malformed entry is never repaired: it must reach knobs::scan(), which refuses it
        self.assertEqual(mod.merge_env({ns: "max-layers=3,max-layers=4"}, {}), {ns: "max-layers=3,max-layers=4"})
        self.assertEqual(mod.merge_env({dbg: "trace,,profile"}, {dbg: "load-trace"}), {dbg: "trace,,profile,load-trace"})
        self.assertEqual(mod.merge_env({dbg: "trace,trace"}, {dbg: "load-trace"}), {dbg: "trace,trace,load-trace"})
        self.assertEqual(mod.merge_env({dbg: "trace"}, {dbg: "load-trace,,"}), {dbg: "trace,load-trace,,"})
        # ordinary keys still merge as a dict
        self.assertEqual(mod.merge_env({"TENYAK_WARM": "1"}, {"TENYAK_WARM": "2", "PATH": "/bin"}),
                         {"TENYAK_WARM": "2", "PATH": "/bin"})
        # the gate's own constants and every tiny step's env merge without a conflict
        with contextlib.redirect_stdout(io.StringIO()):
            g = mod.Gate(self.args(stages=["unit"]))
        g.tiny_items()
        for name, (cmd, env, pattern) in g.tiny_specs.items():
            mod.merge_env(g.env, env or {})
        mod.merge_env(mod.CPU_ENV, mod.DFLASH_FP8_ENV)

    def test_run_conflict_fails_the_step(self):
        mod = gate_module(self.root())
        ns = "TENYAK_" + "CHECK"
        os.environ[ns] = "max-layers=4"
        with contextlib.redirect_stdout(io.StringIO()):
            g = mod.Gate(self.args(stages=["unit"], allow_env=True))
        started = []
        real_popen = mod.subprocess.Popen

        def fake_popen(*a, **k):
            started.append(a)
            raise AssertionError("no process may start on an env conflict")

        mod.subprocess.Popen = fake_popen
        try:
            rc, out = g._run("a step", ["python3", "-c", "pass"], env={ns: "max-layers=3"})
        finally:
            mod.subprocess.Popen = real_popen
        self.assertEqual(rc, 97)
        self.assertTrue(out.startswith("env conflict: "), out)
        self.assertIn("max-layers", out)
        self.assertEqual(started, [])
        self.assertEqual(len(g.steps), 1)
        self.assertEqual(g.steps[0]["rc"], 97)
        self.assertIn("max-layers", g.steps[0]["env"][ns])
        # a step that does not conflict still runs (a CPU command: this suite never touches the GPU)
        g.env.pop(ns)
        rc, out = g._run("another step", ["python3", "-c", "print('ran')"], env={ns: "max-layers=3"})
        self.assertEqual(rc, 0)
        self.assertIn("ran", out)

    def test_stray_namespace_is_refused(self):
        root = self.root(name="stray-ns")
        rc, out = self.run_gate(root, ["exact"], env={"TENYAK_" + "DEBUG": "trace"})
        self.assertEqual(rc, 1)
        self.assertIn("refusing to run", out)
        self.assertFalse(os.path.isdir(os.path.join(root, "tmp", "gate")))

    def test_gate_ignores_the_dropped_name(self):
        mod = gate_module(self.root())
        os.environ["TENYAK_HOLD"] = "0"
        with contextlib.redirect_stdout(io.StringIO()) as out:
            g = mod.Gate(self.args())
        self.assertNotIn("TENYAK_HOLD", g.env)
        self.assertIn("ignoring TENYAK_HOLD", out.getvalue())
        self.assertFalse(g.env_nondefault)


if __name__ == "__main__":
    unittest.main(verbosity=2)
