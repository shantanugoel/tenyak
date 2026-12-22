#!/usr/bin/env python3
"""Tests for the host quiet window (issue #150): `tools/quiet_lock.py`,
`tools/quiet`, `tools/gpu` and the gate's side of it.

Everything runs against disposable Git roots under this checkout's `tmp/`, with
fake leases and stub payloads: no real lock, GPU, service or shared Git ref is
touched, and no live `kache` process is started or stopped.  Every child starts
from an environment with no inherited `TENYAK_*` variable, only the descriptors
a test means to pass, and bounded waits; a child this file starts is the only
process it ever signals, and only by PID.

`GateModelsTest` (tools/test_gate_models.py, issue #94) is imported at module
scope and runs here too, so `tools/gate unit` covers the model manifest with the
same CPU-only Python test command.  `ProvenanceTest` (tools/test_provenance.py,
issue #93) is imported the same way: the bench `--json` schema and its
agreement with the printed metrics.  So are `NumericsEpochTest`
(tools/test_numerics_epoch.py, issue #99: the gate's NUMERICS_EPOCH drift rule
and its `--update-baseline` reference decision) and `SasscmpTest`
(tools/test_sasscmp.py, issue #99: the KERNEL_ID modes of `tools/sasscmp`).
`AbTest` (tools/test_ab.py, issue #103) is imported the same way: the A/B
tool's provenance rules, verdicts, lease refusals and results schema.
`ReadmeNumbersTest` (tools/test_readme_numbers.py, issue #104) is imported the
same way: the README headline renderer, source anchors and check/write modes.
`ReleaseTest` (tools/test_release.py, issue #129) is imported the same way: the
release report's verdicts, refusals and table writer.
"""

import contextlib
import datetime
import fcntl
import importlib.machinery
import importlib.util
import io
import json
import os
import pathlib
import re
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

REAL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = ("quiet", "quiet_lock.py", "gpu", "gate", "gate_models.py")
LOCKS = ("gpu.lock", "gpu.bench.lock", "gpu.mem.lock")

if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_gate_models import GateModelsTest  # noqa: E402,F401  the shared runner's second suite
from test_provenance import ProvenanceTest  # noqa: E402,F401  the bench --json suite (issue #93)
from test_numerics_epoch import NumericsEpochTest  # noqa: E402,F401  the gate's epoch drift rule (#99)
from test_sasscmp import SasscmpTest  # noqa: E402,F401  sasscmp's KERNEL_ID modes (#99)
from test_ab import AbTest  # noqa: E402,F401  tools/ab's provenance and verdict tests (#103)
from test_readme_numbers import ReadmeNumbersTest  # noqa: E402,F401  README headline tests (#104)
from test_release import ReleaseTest  # noqa: E402,F401  the release report suite (#129)
from test_gate_plan import GatePlanTest  # noqa: E402,F401  the check registry/planner suite (#267)
from test_bench_workloads import BenchWorkloadsTest  # noqa: E402,F401  benchmark workload catalog/results suite (#145)
from test_docrefs import DocrefsTest  # noqa: E402,F401  docs links/markers/budget checks (#266)

# a holder: opens and locks one file, then waits for its stdin to close
HOLDER = r"""
import fcntl, os, sys
fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o666)
fcntl.flock(fd, fcntl.LOCK_EX if sys.argv[2] == "ex" else fcntl.LOCK_SH)
sys.stdout.write("held\n"); sys.stdout.flush()
sys.stdin.readline()
"""

# the same, then hands the locked descriptor to a command (a shell under a quiet window)
INHERIT = r"""
import fcntl, os, sys
fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o666)
fcntl.flock(fd, fcntl.LOCK_EX if sys.argv[2] == "ex" else fcntl.LOCK_SH)
os.set_inheritable(fd, True)
os.execvp(sys.argv[3], sys.argv[3:])
"""

# takes the window through the module and logs what happened, with a monotonic stamp
WORKER = r"""
import os, sys, time
sys.path.insert(0, sys.argv[1])
import quiet_lock
tools, mode, label, hold, timeout, log = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
def ev(what):
    with open(log, "a") as f:
        f.write(f"{time.monotonic():.3f} {label} {what}\n")
try:
    held = quiet_lock.acquire(mode, timeout=timeout, what=label)
except quiet_lock.QuietLockError as x:
    ev(f"failed {type(x).__name__}")
    sys.exit(1)
ev("acquired")
time.sleep(hold)
held.release()
ev("released")
"""

# is the lock file held by somebody?  (an exclusive probe conflicts with any holder)
PROBE = r"""
import fcntl, os, sys
try:
    fd = os.open(sys.argv[1], os.O_RDONLY)
except FileNotFoundError:
    print("free"); sys.exit(0)  # nobody has ever taken this window
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print("free")
except BlockingIOError:
    print("held")
"""


WAITING_RE = re.compile(r"^\[quiet\] waiting for the (?:shared|exclusive) quiet window \(([^)]*)\)(?: for .*)?$")


def scrub_env(extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("TENYAK_")}
    env.setdefault("PATH", "/usr/bin:/bin")
    env.update(extra or {})
    return env


def git(root, *args, check=True):
    return subprocess.run(["git", "-C", root, "-c", "user.email=t@example.invalid", "-c", "user.name=t",
                           "-c", "commit.gpgsign=false", *args], capture_output=True, text=True, check=check)


class Roots:
    """A disposable main checkout and one linked worktree, both with a copy of the tools."""

    def __init__(self, name):
        # a unique directory of its own, straight under tmp/ (#168): a PID-named base
        # can be adopted by a later run, and an empty parent is left behind
        tmp = os.path.join(REAL_ROOT, "tmp")
        os.makedirs(tmp, exist_ok=True)
        self.base = tempfile.mkdtemp(dir=tmp, prefix=f"quiet-tests-{re.sub(r'\W+', '-', name)}-")
        self.main = os.path.join(self.base, "main")
        self.wt = os.path.join(self.base, "wt")
        os.makedirs(os.path.join(self.main, "tools"))
        os.makedirs(os.path.join(self.main, "tmp"))
        for f in TOOLS:
            shutil.copy2(os.path.join(REAL_ROOT, "tools", f), os.path.join(self.main, "tools", f))
        open(os.path.join(self.main, "tools", "coldcache"), "w").close()  # a NEEDS entry, never run
        # the gate loads its model manifest at import: the disposable root needs its own copy
        os.makedirs(os.path.join(self.main, "bench"), exist_ok=True)
        shutil.copy2(os.path.join(REAL_ROOT, "bench", "models.toml"), os.path.join(self.main, "bench", "models.toml"))
        # and the knob registry's projection and the engine's version, which its preflight reads
        # (issue #92).  Both are copied before the commit, so the linked worktree inherits them.
        shutil.copy2(os.path.join(REAL_ROOT, "tools", "knob-policy.json"),
                     os.path.join(self.main, "tools", "knob-policy.json"))
        os.makedirs(os.path.join(self.main, "crates", "tenyak-engine"), exist_ok=True)
        shutil.copy2(os.path.join(REAL_ROOT, "crates", "tenyak-engine", "Cargo.toml"),
                     os.path.join(self.main, "crates", "tenyak-engine", "Cargo.toml"))
        for lock in LOCKS:
            open(os.path.join(self.main, "tmp", lock), "w").close()
        git(self.main, "init", "-q", "-b", "main")
        git(self.main, "add", "-A")
        git(self.main, "commit", "-qm", "tools")
        git(self.main, "worktree", "add", "-q", "--detach", self.wt, "HEAD")
        os.makedirs(os.path.join(self.wt, "tmp"), exist_ok=True)
        self.link_locks()
        self.log = os.path.join(self.base, "events.log")
        for name, src in (("holder.py", HOLDER), ("inherit.py", INHERIT), ("worker.py", WORKER), ("probe.py", PROBE)):
            with open(os.path.join(self.base, name), "w") as f:
                f.write(src)

    def link_locks(self, names=LOCKS, relative=False):
        for name in names:
            link = os.path.join(self.wt, "tmp", name)
            if os.path.lexists(link):
                os.remove(link)
            target = os.path.join(self.main, "tmp", name)
            os.symlink(os.path.relpath(target, os.path.join(self.wt, "tmp")) if relative else target, link)

    def script(self, name):
        return os.path.join(self.base, name)

    def quiet(self, root, name):
        return os.path.join(root, "tmp", name)

    def module(self, root, name="quiet_lock"):
        """`root`'s own copy of a tool as a fresh module (its ROOT is that root)."""
        path = os.path.join(root, "tools", "quiet_lock.py" if name == "quiet_lock" else name)
        tag = re.sub(r"\W+", "_", path)
        loader = importlib.machinery.SourceFileLoader(tag, path)
        spec = importlib.util.spec_from_loader(tag, loader)
        mod = importlib.util.module_from_spec(spec)
        if name == "quiet_lock":
            sys.modules["quiet_lock"] = mod  # the gate's `import quiet_lock` must find this root's copy
        spec.loader.exec_module(mod)
        return mod

    def destroy(self):
        shutil.rmtree(self.base, ignore_errors=True)


class QuietTest(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        self.roots = Roots(self.id().rsplit(".", 1)[-1])
        self.main, self.wt = self.roots.main, self.roots.wt
        self.owned = set()
        self._pending = {}  # pid -> every stdout byte read by wait_blocked (for finish)
        self._wait_next = {}  # pid -> complete lines already examined
        self._env, self._cwd = dict(os.environ), os.getcwd()
        self._sigs = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGALRM)}
        self._itimer = signal.getitimer(signal.ITIMER_REAL)
        self._modules = dict(sys.modules)
        self._path = list(sys.path)
        for k in [k for k in os.environ if k.startswith("TENYAK_")]:
            del os.environ[k]

    def tearDown(self):
        os.chdir(self._cwd)
        os.environ.clear()
        os.environ.update(self._env)
        sys.modules.clear()
        sys.modules.update(self._modules)
        sys.path[:] = self._path
        for sig, handler in self._sigs.items():
            with contextlib.suppress(ValueError, OSError, TypeError):
                signal.signal(sig, handler)
        with contextlib.suppress(ValueError, OSError):
            signal.setitimer(signal.ITIMER_REAL, *self._itimer)
        for pid in list(self.owned):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        self.owned.clear()
        self.roots.destroy()

    # ---- children --------------------------------------------------------
    def spawn(self, argv, cwd=None, env=None, pass_fds=(), stdin=subprocess.DEVNULL):
        p = subprocess.Popen([sys.executable, *argv] if argv[0].endswith(".py") else argv, cwd=cwd or self.main,
                             env=env or scrub_env(), stdin=stdin, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, pass_fds=pass_fds)
        self.owned.add(p.pid)
        return p

    def spawn_signalled(self, argv, sighup=signal.SIG_DFL, sigterm=signal.SIG_DFL, **kw):
        """A child whose SIGHUP/SIGTERM disposition is set explicitly, whatever this
        process inherited.  A runner under `nohup` (or a T3 subshell) passes SIG_IGN
        down and `tools/quiet` keeps an ignored signal ignored on purpose, so a test
        that signals a child has to say what it wants."""
        code = ("import os, signal, sys\n"
                f"signal.signal(signal.SIGHUP, {int(sighup)})\n"
                f"signal.signal(signal.SIGTERM, {int(sigterm)})\n"
                "signal.signal(signal.SIGINT, signal.SIG_DFL)\n"
                "os.execvp(sys.argv[1], sys.argv[1:])\n")
        return self.spawn([sys.executable, "-c", code, *argv], **kw)

    def finish(self, p, timeout=30):
        pre = self._pending.pop(p.pid, b"").decode("utf-8", "replace")
        self._wait_next.pop(p.pid, None)
        out = p.communicate(timeout=timeout)[0] or ""
        self.owned.discard(p.pid)
        return p.returncode, pre + out

    def run_tool(self, argv, **kw):
        return self.finish(self.spawn(argv, **kw))

    def holder(self, path, mode="ex"):
        p = self.spawn([self.roots.script("holder.py"), path, mode], stdin=subprocess.PIPE)
        self.assertEqual(p.stdout.readline().strip(), "held")
        return p

    def release(self, p, timeout=30):
        with contextlib.suppress(OSError, ValueError):
            p.stdin.close()
        out = p.stdout.read()
        p.wait(timeout=timeout)
        p.stdout.close()
        self.owned.discard(p.pid)
        return out

    def worker(self, root, mode, label, hold=0.0, timeout=30.0):
        return self.spawn([self.roots.script("worker.py"), os.path.join(root, "tools"), mode, label, str(hold),
                           str(timeout), self.roots.log])

    def events(self):
        try:
            with open(self.roots.log) as f:
                return [line.split(None, 2) for line in f.read().splitlines()]
        except FileNotFoundError:
            return []

    def wait_event(self, label, what, timeout=20.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for t, lab, ev in self.events():
                if lab == label and ev.startswith(what):
                    return float(t)
            time.sleep(0.02)
        self.fail(f"no {label} {what} in {self.events()}")

    def _wait_fail(self, p, path, want, why):
        raw = self._pending.get(p.pid, b"")
        captured = raw.decode("utf-8", "replace").splitlines()
        self.fail(f"wait_blocked for {os.path.realpath(path)} (pid {p.pid}, status {p.poll()}): {why}; "
                  f"expected {want!r}; captured lines: {captured[-20:]}")

    def wait_blocked(self, p, path, timeout=20.0):
        """Wait for `p` to print `[quiet] waiting for the shared quiet window (<path>)`
        for this exact resolved path.  One bounded os.read per selector readiness event;
        every byte read from this child is kept per PID for finish() and for a second
        wait (`r` waits on turn, then on quiet) without touching the blocking fd."""
        want = f"[quiet] waiting for the shared quiet window ({os.path.realpath(path)})"
        fd = p.stdout.fileno()
        deadline = time.monotonic() + timeout
        checked = self._wait_next.get(p.pid, 0)
        with selectors.DefaultSelector() as sel:
            sel.register(fd, selectors.EVENT_READ)
            while True:
                raw = self._pending.get(p.pid, b"")
                complete = raw.split(b"\n")[:-1]
                while checked < len(complete):
                    line = complete[checked].decode("utf-8", "replace").rstrip("\r")
                    checked += 1
                    self._wait_next[p.pid] = checked
                    if line == want or line.startswith(want + " for "):
                        return line
                    m = WAITING_RE.fullmatch(line)
                    if m:
                        self._wait_fail(p, path, want, f"message names another path {m.group(1)!r}")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._wait_fail(p, path, want, f"timed out after {timeout:.1f} s")
                if not sel.select(timeout=remaining):
                    self._wait_fail(p, path, want, f"timed out after {timeout:.1f} s")
                chunk = os.read(fd, 65536)
                if not chunk:
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        p.wait(timeout=0.5)
                    self._wait_fail(p, path, want, "child closed its output before the message")
                self._pending[p.pid] = raw + chunk

    def reap(self, *procs):
        """Exceptional cleanup: kill still-live owned test children, reap any already
        exited one, and forget their buffers (only PIDs this test spawned)."""
        for p in procs:
            if p is None:
                continue
            if p.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(p.pid, signal.SIGKILL)
            with contextlib.suppress(Exception):
                p.wait(timeout=10)
            with contextlib.suppress(Exception):
                p.stdout.close()
            self._pending.pop(p.pid, None)
            self._wait_next.pop(p.pid, None)
            self.owned.discard(p.pid)

    def probe(self, path):
        rc, out = self.run_tool([self.roots.script("probe.py"), path])
        self.assertEqual(rc, 0, out)
        return out.strip()

    def assert_refused(self, rc, out, needle):
        self.assertNotEqual(rc, 0, out)
        self.assertIn(needle, out)

    # ---- the linked-worktree guard --------------------------------------
    def test_linked_worktree_needs_links_to_main(self):
        """missing / regular / local / wrong / linked-tmp are refused; a correct relative link is not."""
        tmp, main_tmp = os.path.join(self.wt, "tmp"), os.path.join(self.main, "tmp")
        quiet, gpu, gate = (os.path.join(self.wt, "tools", n) for n in ("quiet", "gpu", "gate"))

        def refused(needle):
            for argv, who in ((["python3", quiet, "true"], "quiet"), (["bash", gpu, "true"], "gpu"),
                              (["python3", gate, "unit"], "gate")):
                rc, out = self.run_tool(argv, cwd=self.wt)
                self.assert_refused(rc, out, needle)
                self.assertFalse(os.path.exists(os.path.join(tmp, "gpu.quiet.lock")), f"{who} created a local lock")
                self.assertFalse(os.path.isdir(os.path.join(self.wt, "tmp", "gate")), f"{who} started a run")

        # missing
        os.remove(os.path.join(tmp, "gpu.lock"))
        refused("missing")
        # a regular file left by an earlier run
        open(os.path.join(tmp, "gpu.lock"), "w").close()
        refused("a regular file")
        # a link into this worktree's own tmp
        open(os.path.join(tmp, "local.lock"), "w").close()
        os.remove(os.path.join(tmp, "gpu.lock"))
        os.symlink("local.lock", os.path.join(tmp, "gpu.lock"))
        refused("own")
        # the wrong file in the main checkout
        open(os.path.join(main_tmp, "other.lock"), "w").close()
        os.remove(os.path.join(tmp, "gpu.lock"))
        os.symlink(os.path.join(main_tmp, "other.lock"), os.path.join(tmp, "gpu.lock"))
        refused("wrong file")
        # an unrelated destination with the right name
        os.makedirs(os.path.join(self.roots.base, "elsewhere"))
        open(os.path.join(self.roots.base, "elsewhere", "gpu.lock"), "w").close()
        os.remove(os.path.join(tmp, "gpu.lock"))
        os.symlink(os.path.join(self.roots.base, "elsewhere", "gpu.lock"), os.path.join(tmp, "gpu.lock"))
        refused("unrelated")
        # a symlink loop
        os.remove(os.path.join(tmp, "gpu.lock"))
        os.symlink("gpu.lock", os.path.join(tmp, "gpu.lock"))
        refused("unresolvable")
        # a linked tmp/
        self.roots.link_locks()
        shutil.rmtree(tmp)
        os.symlink(main_tmp, tmp)
        refused("symlink")
        # and the recipe itself: a real tmp/ with relative links to main
        os.remove(tmp)
        os.makedirs(tmp)
        self.roots.link_locks(relative=True)
        rc, out = self.run_tool(["python3", quiet, "true"], cwd=self.wt)
        self.assertEqual(rc, 0, out)
        self.assertTrue(os.path.exists(os.path.join(main_tmp, "gpu.quiet.lock")), "the window must be the main checkout's")
        # a link to a file the main checkout has not created yet is the correct destination
        os.remove(os.path.join(main_tmp, "gpu.lock"))
        rc, out = self.run_tool(["python3", quiet, "true"], cwd=self.wt)
        self.assertEqual(rc, 0, out)
        self.assertTrue(os.path.exists(os.path.join(main_tmp, "gpu.quiet.lock")))
        self.assertFalse(os.path.exists(os.path.join(tmp, "gpu.quiet.lock")), "never a local window")

    def test_gpu_entry_checks_all_three_links(self):
        for name in LOCKS:
            self.roots.link_locks()
            os.remove(os.path.join(self.wt, "tmp", name))
            rc, out = self.run_tool(["bash", os.path.join(self.wt, "tools", "gpu"), "true"], cwd=self.wt)
            self.assert_refused(rc, out, name)
        self.roots.link_locks()
        rc, out = self.run_tool(["bash", os.path.join(self.wt, "tools", "gpu"), "true"], cwd=self.wt)
        self.assertEqual(rc, 0, out)

    def test_first_use_and_unusable_paths(self):
        """main creates its own lock files on first use; an unwritable or unusable path fails closed."""
        mod = self.roots.module(self.main)
        for name in ("gpu.quiet.lock", "gpu.quiet.turn.lock"):
            self.assertFalse(os.path.exists(mod.lock_path("quiet" if "quiet." in name and "turn" not in name else "turn")))
        with mod.shared(timeout=5) as held:
            self.assertTrue(os.path.exists(held.path))
            self.assertEqual(self.probe(held.path), "held")
        self.assertEqual(self.probe(mod.lock_path("quiet")), "free")
        # the main checkout creates the directory itself on first use
        shutil.rmtree(os.path.join(self.main, "tmp"))
        with mod.shared(timeout=5) as held:
            self.assertTrue(os.path.isdir(os.path.dirname(held.path)))
        os.makedirs(os.path.join(self.main, "tmp"), exist_ok=True)
        # a directory where the lock file belongs: nothing is taken, nothing runs
        os.remove(mod.lock_path("quiet"))
        os.mkdir(mod.lock_path("quiet"))
        with self.assertRaises(mod.QuietLockError):
            mod.acquire("shared", timeout=2)
        os.rmdir(mod.lock_path("quiet"))
        # an unwritable lock directory
        os.chmod(os.path.join(self.main, "tmp"), 0o555)
        try:
            with self.assertRaises(mod.QuietLockError):
                mod.acquire("shared", timeout=2)
        finally:
            os.chmod(os.path.join(self.main, "tmp"), 0o755)

    # ---- admission -------------------------------------------------------
    def test_readers_overlap_and_a_writer_drains_them(self):
        quiet = self.roots.quiet(self.main, "gpu.quiet.lock")
        r1 = self.worker(self.wt, "shared", "r1", hold=1.0)
        self.wait_event("r1", "acquired")
        r2 = self.worker(self.main, "shared", "r2", hold=0.1)
        self.wait_event("r2", "acquired")  # a second reader, from another root, joins the first
        w1 = self.worker(self.main, "exclusive", "w1", hold=0.3)
        time.sleep(0.2)
        r3 = self.worker(self.wt, "shared", "r3", hold=0.1)
        time.sleep(0.2)
        self.assertEqual(self.probe(quiet), "held")
        for p in (r1, r2, w1, r3):
            self.finish(p)
        ev = {lab: float(t) for t, lab, what in self.events() if what == "acquired"}
        rel = {lab: float(t) for t, lab, what in self.events() if what == "released"}
        self.assertLess(ev["r2"], ev["r1"] + 1.0, "the second reader joined the first")
        self.assertGreater(ev["w1"], ev["r1"], "the writer waited for the readers")
        self.assertGreater(ev["r3"], ev["w1"], "a reader queued behind the writer must not barge")
        # acquisition order alone does not prove exclusion: the releases must not overlap
        self.assertGreaterEqual(ev["w1"], max(rel["r1"], rel["r2"]), "the writer entered while a reader still held it")
        self.assertGreaterEqual(ev["r3"], rel["w1"], "a queued reader entered while the writer still held it")
        self.assertEqual(self.probe(quiet), "free")

    def test_a_waiting_reader_keeps_its_place(self):
        for attempt in range(2):
            with self.subTest(attempt=attempt):
                self._reader_keeps_its_place()

    def _reader_keeps_its_place(self):
        r1 = self.worker(self.main, "shared", "r1", hold=0.8)
        self.wait_event("r1", "acquired")
        w1 = self.worker(self.main, "exclusive", "w1", hold=0.6)
        time.sleep(0.3)
        r2 = self.worker(self.main, "shared", "r2", hold=0.05)
        time.sleep(0.6)
        w2 = self.worker(self.main, "exclusive", "w2", hold=0.05)
        for p in (r1, w1, r2, w2):
            self.finish(p)
        ev = {lab: float(t) for t, lab, what in self.events() if what == "acquired"}
        self.assertLess(ev["r2"], ev["w2"], f"the waiting reader must enter before the next writer: {self.events()}")

    def test_unwrapped_jobs_overlap(self):
        """the control: without the wrapper two host jobs simply run together."""
        p1 = self.spawn(["python3", "-c", "import time; time.sleep(0.6)"])
        p2 = self.spawn(["python3", "-c", "import time; time.sleep(0.6)"])
        t0 = time.monotonic()
        for p in (p1, p2):
            self.finish(p)
        self.assertLess(time.monotonic() - t0, 1.2)

    def test_timeout_and_cancellation(self):
        mod = self.roots.module(self.main)
        h = self.holder(mod.lock_path("quiet"), "ex")
        try:
            t0 = time.monotonic()
            with self.assertRaises(mod.QuietLockError) as x:
                mod.acquire("shared", timeout=0.3, what="deadline")
            self.assertIn("timed out", str(x.exception))
            self.assertLess(time.monotonic() - t0, 5)
            # cancellation is noticed within one poll, and nothing is left held
            flag = []
            import threading
            box = []

            def wait():
                try:
                    box.append(mod.acquire("exclusive", timeout=30, cancel=lambda: bool(flag)))
                except mod.QuietLockError as e:
                    box.append(e)
            th = threading.Thread(target=wait)
            th.start()
            time.sleep(0.3)
            flag.append(1)
            th.join(10)
            self.assertFalse(th.is_alive(), "cancellation did not unblock the waiter")
            self.assertIsInstance(box[0], mod.QuietLockError)
            self.assertEqual(self.probe(mod.lock_path("turn")), "free")
        finally:
            self.release(h)

    def test_signals_release_both_locks(self):
        """a waiter at the turn and one at the quiet lock: TERM, HUP, INT and KILL
        unwind without leaking either lock, and the next arrival is admitted."""
        quiet = self.roots.quiet(self.main, "gpu.quiet.lock")
        turn = self.roots.quiet(self.main, "gpu.quiet.turn.lock")
        wrapper = os.path.join(self.main, "tools", "quiet")
        with self.subTest(signal="SIGTERM"):
            h = self.holder(quiet, "ex")  # exclusive: even a shared job has to wait
            w = r = None
            try:
                # the dispositions are set explicitly: under `nohup` the child would inherit
                # SIG_IGN for SIGHUP and the signal below would do nothing at all
                w = self.spawn_signalled(["python3", wrapper, "sleep", "30"])
                self.wait_blocked(w, quiet)  # admission is queued, handlers installed
                r = self.worker(self.main, "shared", "r-term", hold=0.05, timeout=60)
                self.wait_blocked(r, turn)  # behind w's turn, not merely "held"
                self.assertEqual(self.probe(turn), "held")
                w.send_signal(signal.SIGTERM)
                rc, out = self.finish(w)
                self.assertEqual(rc, 128 + signal.SIGTERM,
                                 f"admission must unwind as SystemExit(128+signum): {out}")
                self.wait_blocked(r, quiet)  # the reader now waits behind h, not a sleep
                self.release(h)
                h = None
                rc, out = self.finish(r)
                self.assertEqual(rc, 0, out)
                ev = [what for t, lab, what in self.events() if lab == "r-term"]
                self.assertIn("acquired", ev)
                self.assertIn("released", ev)
                self.assertEqual(self.probe(quiet), "free")
                self.assertEqual(self.probe(turn), "free")
                rc, out = self.run_tool(["python3", wrapper, "true"])
                self.assertEqual(rc, 0, out)
            finally:
                self.reap(w, r)
                if h is not None:
                    self.release(h)
        for sig, code in ((signal.SIGHUP, 128 + signal.SIGHUP), (signal.SIGINT, -signal.SIGINT),
                          (signal.SIGKILL, -signal.SIGKILL)):
            with self.subTest(signal=sig.name):
                h = self.holder(quiet, "ex")
                w = None
                try:
                    w = self.spawn_signalled(["python3", wrapper, "sleep", "30"])
                    self.wait_blocked(w, quiet)
                    w.send_signal(sig)
                    rc, out = self.finish(w)
                    self.assertEqual(rc, code, f"{sig.name}: {out}")
                finally:
                    self.reap(w)
                    if h.poll() is None:
                        self.release(h)
                    else:
                        self.owned.discard(h.pid)
                self.assertEqual(self.probe(quiet), "free")
                self.assertEqual(self.probe(turn), "free")
                rc, out = self.run_tool(["python3", wrapper, "true"])
                self.assertEqual(rc, 0, out)

    def test_wait_blocked_failures(self):
        """EOF/no marker, a wrong path and a partial line without a newline fail
        with a bounded diagnostic naming the path, PID, status and captured lines."""
        quiet = self.roots.quiet(self.main, "gpu.quiet.lock")
        p = self.spawn(["python3", "-c", "import sys; print('bye'); sys.exit(7)"])
        t0 = time.monotonic()
        with self.assertRaises(AssertionError) as x:
            self.wait_blocked(p, quiet, timeout=5)
        self.assertLess(time.monotonic() - t0, 3)
        msg = str(x.exception)
        for needle in (os.path.realpath(quiet), str(p.pid), "status 7", "bye"):
            self.assertIn(needle, msg)
        self.reap(p)
        other = os.path.join(self.roots.base, "other.quiet.lock")
        p = self.spawn(["python3", "-c",
                        "import time; print('[quiet] waiting for the shared quiet window "
                        f"({other}) for x', flush=True); time.sleep(30)"])
        t0 = time.monotonic()
        with self.assertRaises(AssertionError) as x:
            self.wait_blocked(p, quiet, timeout=5)
        self.assertLess(time.monotonic() - t0, 2)
        msg = str(x.exception)
        for needle in (os.path.realpath(quiet), str(p.pid), other):
            self.assertIn(needle, msg)
        self.reap(p)
        p = self.spawn(["python3", "-c",
                        "import sys, time; sys.stdout.write('[quiet] waiting for the shared'); "
                        "sys.stdout.flush(); time.sleep(30)"])
        t0 = time.monotonic()
        with self.assertRaises(AssertionError) as x:
            self.wait_blocked(p, quiet, timeout=0.3)
        self.assertLess(time.monotonic() - t0, 2)
        msg = str(x.exception)
        self.assertIn("timed out", msg)
        self.assertIn(str(p.pid), msg)
        self.assertIn("waiting for the shared", msg)
        self.assertIn("captured lines", msg)
        self.reap(p)
        # two waiting lines read in one chunk satisfy two consecutive waits and
        # both lines are preserved in finish()'s returned output
        turn = self.roots.quiet(self.main, "gpu.quiet.turn.lock")
        lines = (f"[quiet] waiting for the shared quiet window ({os.path.realpath(turn)}) for a\n"
                 f"[quiet] waiting for the shared quiet window ({os.path.realpath(quiet)}) for b\n")
        p = self.spawn(["python3", "-c",
                        "import sys, time; sys.stdout.write(" + repr(lines) + "); "
                        "sys.stdout.flush(); time.sleep(30)"])
        self.assertIn("for a", self.wait_blocked(p, turn, timeout=5))
        self.assertIn("for b", self.wait_blocked(p, quiet, timeout=5))
        p.kill()
        rc, out = self.finish(p)
        self.assertIn(f"[quiet] waiting for the shared quiet window ({os.path.realpath(turn)}) for a", out)
        self.assertIn(f"[quiet] waiting for the shared quiet window ({os.path.realpath(quiet)}) for b", out)

    def test_ignored_hup_stays_ignored(self):
        """`tools/quiet` honours an inherited SIG_IGN for SIGHUP -- `nohup tools/quiet
        cargo build` must survive a hangup -- so the job keeps waiting and then runs."""
        quiet = self.roots.quiet(self.main, "gpu.quiet.lock")
        wrapper = os.path.join(self.main, "tools", "quiet")
        h = self.holder(quiet, "ex")
        w = self.spawn_signalled(["python3", wrapper, "true"], sighup=signal.SIG_IGN)
        try:
            time.sleep(0.5)
            w.send_signal(signal.SIGHUP)
            time.sleep(0.4)
            self.assertIsNone(w.poll(), "an ignored SIGHUP must stay ignored")
        finally:
            if h.poll() is None:
                self.release(h)
        rc, out = self.finish(w)
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.probe(quiet), "free")
        # and install_handlers() itself must not overwrite it
        mod = self.roots.module(self.main)
        before = signal.signal(signal.SIGHUP, signal.SIG_IGN)
        installed = {}
        try:
            installed = mod.install_handlers()
            self.assertNotIn(signal.SIGHUP, installed, "an ignored SIGHUP must not be caught")
            self.assertEqual(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)
        finally:
            mod.restore_handlers(installed)
            signal.signal(signal.SIGHUP, before)

    # ---- tools/gpu --exclusive -------------------------------------------
    def test_gpu_exclusive_benchmark_takes_the_window(self):
        """cli_benchmark: an exclusive run holds the quiet window exclusively, on a
        descriptor above the low fds, and the banner never echoes the command line."""
        gpu = os.path.join(self.wt, "tools", "gpu")
        quiet = self.roots.quiet(self.main, "gpu.quiet.lock")
        probe = ("import fcntl, os, sys\n"
                 "for fd in (3, 4):\n"
                 "    try: os.close(fd)\n"
                 "    except OSError: pass\n"
                 "target = os.path.realpath(sys.argv[1])\n"
                 "fds = [int(n) for n in os.listdir('/proc/self/fd')\n"
                 "       if os.path.exists(f'/proc/self/fd/{n}') and os.readlink(f'/proc/self/fd/{n}') == target]\n"
                 "print('FD', min(fds) if fds else -1)\n"
                 "print('ARGV', sys.argv[2])\n"
                 "f = os.open(sys.argv[1], os.O_RDONLY)\n"
                 "try:\n"
                 "    fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB); print('SHARED')\n"
                 "except BlockingIOError: print('EXCLUSIVE')\n")
        rc, out = self.run_tool(["bash", gpu, "--exclusive", "python3", "-c", probe, quiet, "s3cret-argv"],
                                cwd=self.wt)
        self.assertEqual(rc, 0, out)
        self.assertIn("bench lease: exclusive", out)
        self.assertIn("EXCLUSIVE", out, f"the benchmark must hold the window exclusively: {out}")
        self.assertGreaterEqual(int(re.search(r"FD (-?\d+)", out).group(1)), 10,
                                f"the window must survive closing fds 3 and 4: {out}")
        self.assertEqual(out.count("s3cret-argv"), 1, f"the banner must not echo the command line: {out}")
        self.assertEqual(self.probe(quiet), "free")

    def test_gpu_exclusive_queues_the_gpu_before_the_window(self):
        """a benchmark queued behind a GPU holder takes no quiet window until it owns
        the GPU, so host work keeps being admitted meanwhile."""
        gpu = os.path.join(self.wt, "tools", "gpu")
        quiet = self.roots.quiet(self.main, "gpu.quiet.lock")
        h = self.holder(os.path.join(self.main, "tmp", "gpu.lock"), "ex")
        try:
            b = self.spawn(["bash", gpu, "--exclusive", "sh", "-c", "echo benchmark ran"], cwd=self.wt)
            time.sleep(0.8)
            self.assertIsNone(b.poll(), "the benchmark must wait for the GPU lease")
            self.assertEqual(self.probe(quiet), "free", "no quiet window while queued for the GPU")
            rc, out = self.run_tool(["python3", os.path.join(self.main, "tools", "quiet"), "true"])
            self.assertEqual(rc, 0, f"host work must still be admitted while the benchmark queues: {out}")
        finally:
            if h.poll() is None:
                self.release(h)
        rc, out = self.finish(b)
        self.assertEqual(rc, 0, out)
        self.assertIn("benchmark ran", out)
        self.assertEqual(self.probe(quiet), "free")

    def test_benchmark_mode_needs_both_lease_descriptors(self):
        """the module's benchmark mode refuses without the gpu and bench descriptors
        tools/gpu hands over, and with only one of them."""
        module = os.path.join(self.main, "tools", "quiet_lock.py")
        gpu = os.path.join(self.main, "tmp", "gpu.lock")
        rc, out = self.run_tool([module, "benchmark", "--", "true"])
        self.assert_refused(rc, out, "handed over no gpu and bench lease descriptor")
        code = ("import fcntl, os, sys\n"
                f"fd = os.open({gpu!r}, os.O_RDWR); fcntl.flock(fd, fcntl.LOCK_EX); os.set_inheritable(fd, True)\n"
                f"os.execv(sys.executable, [sys.executable, {module!r}, 'benchmark', '--', 'true'])\n")
        rc, out = self.run_tool(["python3", "-c", code])
        self.assert_refused(rc, out, "handed over no bench lease descriptor")
        self.assertEqual(self.probe(self.roots.quiet(self.main, "gpu.quiet.lock")), "free")

    def test_quiet_shell_gate_unit_refused_while_a_writer_holds_turn(self):
        """tools/quiet -> sh -> tools/gate unit: the gate inherits the window through a
        real wrapper exec and must refuse at once, even with a writer on turn."""
        quiet = self.roots.quiet(self.main, "gpu.quiet.lock")
        turn = self.roots.quiet(self.main, "gpu.quiet.turn.lock")
        tools = os.path.join(self.main, "tools")
        gate = os.path.join(tools, "gate")
        r = self.holder(quiet, "sh")  # a reader holds the window ...
        try:
            w = self.worker(self.main, "exclusive", "w", hold=0.3, timeout=60)  # ... so the writer sits on turn
            deadline = time.monotonic() + 10
            while self.probe(turn) != "held" and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(self.probe(turn), "held", "the writer must own turn")
            q = self.spawn(["python3", os.path.join(tools, "quiet"), "sh", "-c", f"python3 {gate} unit"])
            time.sleep(0.5)
            self.assertIsNone(q.poll(), "the outer wrapper must be queued behind the writer's turn")
        finally:
            if r.poll() is None:
                self.release(r)
        rc, out = self.finish(q)
        self.assert_refused(rc, out, "inherited a held quiet")
        self.finish(w)
        self.assertEqual(self.probe(quiet), "free")
        self.assertEqual(self.probe(turn), "free")

    # ---- inherited descriptors and nesting -------------------------------
    def test_inherited_locks_are_refused_everywhere(self):
        """a shell under a quiet window cannot start a wrapper, and an outer gate cannot
        inherit a GPU lease; the inner gate must hold one."""
        quiet = self.roots.quiet(self.main, "gpu.quiet.lock")
        turn = self.roots.quiet(self.main, "gpu.quiet.turn.lock")
        gpu = os.path.join(self.main, "tmp", "gpu.lock")
        bench = os.path.join(self.main, "tmp", "gpu.bench.lock")
        tools = os.path.join(self.main, "tools")
        inh = self.roots.script("inherit.py")
        for lock, mode, argv, needle in (
                (quiet, "sh", ["python3", os.path.join(tools, "quiet"), "true"], "inherited a held quiet"),
                (turn, "ex", ["python3", os.path.join(tools, "quiet"), "true"], "inherited a held turn"),
                (quiet, "sh", ["bash", os.path.join(tools, "gpu"), "true"], "inherited a held quiet"),
                (quiet, "sh", ["python3", os.path.join(tools, "gate"), "unit"], "inherited a held quiet"),
                (gpu, "ex", ["python3", os.path.join(tools, "gate"), "unit"], "inherited a held gpu"),
        ):
            rc, out = self.run_tool([inh, lock, mode, *argv])
            self.assert_refused(rc, out, needle)
        # the module itself refuses an inherited quiet or turn before it tries either
        mod = self.roots.module(self.main)
        for kind, mode in (("quiet", "sh"), ("turn", "ex")):
            rc, out = self.run_tool([inh, mod.lock_path(kind), mode, "python3", "-c",
                                     f"import sys; sys.path.insert(0, {tools!r}); import quiet_lock;"
                                     f"quiet_lock.acquire('shared', timeout=2)"])
            self.assert_refused(rc, out, "inherited a held")

    def test_inner_gate_handoff(self):
        """the inner gate needs the GPU and bench descriptors tools/gpu hands over; the
        debug bypass is the only way in without them; a stray variable is refused first."""
        tools = os.path.join(self.main, "tools")
        gpu, bench = os.path.join(self.main, "tmp", "gpu.lock"), os.path.join(self.main, "tmp", "gpu.bench.lock")
        gate = os.path.join(tools, "gate")
        inner = scrub_env({"TENYAK_GATE_INNER": "1"})

        def inner_gate(fds, env=inner, stages=("exact",)):
            code = ("import fcntl, os, sys\n"
                    "fds = []\n"
                    f"for path, mode in {[(p, m) for p, m in fds]!r}:\n"
                    "    fd = os.open(path, os.O_RDWR); fcntl.flock(fd, fcntl.LOCK_EX); os.set_inheritable(fd, True); fds.append(fd)\n"
                    f"os.execv(sys.executable, [sys.executable, {gate!r}, *{list(stages)!r}])")
            return self.run_tool(["python3", "-c", code], env=env)

        rc, out = inner_gate([])  # nothing handed over
        self.assert_refused(rc, out, "without the gpu and bench lease descriptor")
        rc, out = inner_gate([(gpu, "ex")])  # mismatched: one of the two
        self.assert_refused(rc, out, "bench lease descriptor")
        rc, out = inner_gate([(gpu, "ex"), (bench, "ex")])
        self.assertNotIn("lease descriptor", out)
        self.assertIn("missing reference data", out)  # got past the entry check and into the run
        rc, out = inner_gate([], env=scrub_env({"TENYAK_GATE_INNER": "1", "TENYAK_GPU_LEASE": "0"}))
        self.assertNotIn("lease descriptor", out)
        # a stray TENYAK_* is refused before the lease, the run directory or any lock
        runs = os.path.join(self.main, "tmp", "gate", "runs")
        before = set(os.listdir(runs)) if os.path.isdir(runs) else set()
        rc, out = self.run_tool(["python3", gate, "exact"], env=scrub_env({"TENYAK_API_KEY": "s3cret"}))
        self.assert_refused(rc, out, "refusing to run")
        self.assertNotIn("s3cret", out)
        self.assertNotIn("TENYAK_API_KEY", out)  # a secret's name is anonymous in the refusal too
        self.assertEqual(set(os.listdir(runs)) if os.path.isdir(runs) else set(), before)
        self.assertFalse(os.path.exists(os.path.join(self.main, "tmp", "gpu.quiet.lock")))

    def test_direct_nesting(self):
        tools, wtools = os.path.join(self.main, "tools"), os.path.join(self.wt, "tools")
        quiet = os.path.join(tools, "quiet")
        for argv, needle in (
                (["python3", quiet, "python3", quiet, "true"], "must not wrap tools/quiet"),
                (["python3", quiet, "bash", os.path.join(tools, "gpu"), "true"], "must not wrap tools/gpu"),
                (["python3", quiet, "bash", os.path.join(wtools, "gpu"), "true"], "must not wrap tools/gpu"),
                (["python3", quiet, "python3", os.path.join(wtools, "gate"), "unit"], "must not wrap tools/gate"),
                (["python3", quiet, os.path.join(wtools, "gate"), "unit"], "must not wrap tools/gate"),
                (["bash", os.path.join(tools, "gpu"), "--exclusive", "python3", os.path.join(tools, "gate")],
                 "must not run tools/gate directly"),
                (["bash", os.path.join(tools, "gpu"), "python3", os.path.join(tools, "gate")],
                 "must not run tools/gate directly"),
        ):
            rc, out = self.run_tool(argv)
            self.assert_refused(rc, out, needle)
        # the one permitted shape: an exclusive run of this checkout's own gate, inner flag set
        rc, out = self.run_tool(["bash", os.path.join(tools, "gpu"), "--exclusive", "python3", os.path.join(tools, "gate"),
                                 "exact"], env=scrub_env({"TENYAK_GATE_INNER": "1"}))
        self.assertNotIn("must not run", out)
        self.assertIn("missing reference data", out)
        # a command string is never parsed: only a real script operand counts
        mod = self.roots.module(self.main)
        self.assertIsNone(mod.nested_wrapper(["bash", "-c", f"{quiet} true"], os.environ))
        self.assertEqual(mod.nested_wrapper(["bash", quiet], os.environ), "quiet")
        self.assertEqual(mod.nested_wrapper(["python3", os.path.join(wtools, "gpu")], os.environ), "gpu")

    # ---- exec ------------------------------------------------------------
    def test_exec_keeps_the_lock_above_the_low_fds(self):
        quiet = self.roots.quiet(self.main, "gpu.quiet.lock")
        probe = ("import fcntl, os, sys\n"
                 "for fd in (3, 4):\n"
                 "    try: os.close(fd)\n"
                 "    except OSError: pass\n"
                 "f = os.open(sys.argv[1], os.O_RDONLY)\n"
                 "try:\n"
                 "    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); print('NOT HELD')\n"
                 "except BlockingIOError: print('HELD')\n")
        rc, out = self.run_tool(["python3", os.path.join(self.main, "tools", "quiet"), "python3", "-c", probe, quiet])
        self.assertEqual((rc, out.strip()), (0, "HELD"))
        # ... and a child that closes every high descriptor takes the lock with it
        rc, out = self.run_tool(["python3", os.path.join(self.main, "tools", "quiet"), "python3", "-c",
                                 "import os\nfor fd in range(3, 200):\n try: os.close(fd)\n except OSError: pass\nprint('closed')"])
        self.assertEqual((rc, out.strip()), (0, "closed"))
        self.assertEqual(self.probe(quiet), "free")

    def test_exec_details(self):
        quiet = os.path.join(self.main, "tools", "quiet")
        cwd = os.path.join(self.roots.base, "elsewhere")
        os.makedirs(cwd, exist_ok=True)
        rc, out = self.run_tool(["python3", quiet, "pwd"], cwd=cwd)
        self.assertEqual((rc, out.strip()), (0, os.path.realpath(cwd)))  # the caller's cwd is preserved
        rc, out = self.run_tool(["python3", quiet, "--", "sh", "-c", 'printf "%s|" "$1" "$2"', "x", "a b", "c"])
        self.assertEqual((rc, out), (0, "a b|c|"))
        rc, out = self.run_tool(["python3", quiet, "sh", "-c", "exit 7"])
        self.assertEqual(rc, 7)
        rc, out = self.run_tool(["python3", quiet, "no-such-command-xyz"])
        self.assertEqual(rc, 127)
        rc, out = self.run_tool(["python3", quiet])
        self.assertEqual(rc, 2)
        open(os.path.join(self.roots.base, "not-executable"), "w").close()
        os.chmod(os.path.join(self.roots.base, "not-executable"), 0o644)
        rc, out = self.run_tool(["python3", quiet, os.path.join(self.roots.base, "not-executable")])
        self.assertEqual(rc, 126, out)
        self.assertEqual(self.probe(self.roots.quiet(self.main, "gpu.quiet.lock")), "free")

    def test_relocate_falls_back_and_fails_closed(self):
        import resource
        mod = self.roots.module(self.main)
        fd = os.open(mod.lock_path("quiet"), os.O_RDWR | os.O_CREAT, 0o666)
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (12, hard))
            new = mod.relocate(fd)  # no slot at 100: the bounded fallback
            self.assertGreaterEqual(new, 10)
            self.assertLess(new, 12)
            os.close(new)
            resource.setrlimit(resource.RLIMIT_NOFILE, (8, hard))
            with self.assertRaises(mod.QuietLockError):
                mod.relocate(fd)
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
            os.close(fd)

    def test_a_detached_child_does_not_hold_the_window(self):
        """close_fds=True: the lock dies with the job.  The negative control keeps it
        until the last copy closes."""
        quiet = self.roots.quiet(self.main, "gpu.quiet.lock")
        pidfile = os.path.join(self.roots.base, "detached.pid")
        rc, out = self.run_tool(["python3", os.path.join(self.main, "tools", "quiet"), "python3", "-c",
                                 "import subprocess, sys, time\n"
                                 f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], close_fds=True,\n"
                                 "                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)\n"
                                 f"open({pidfile!r}, 'w').write(str(p.pid))\n"])
        self.assertEqual(rc, 0, out)
        pid = int(pathlib.Path(pidfile).read_text())
        self.owned.add(pid)
        self.assertEqual(self.probe(quiet), "free")
        os.kill(pid, signal.SIGKILL)
        self.owned.discard(pid)
        # the negative control: the child inherits the descriptor on purpose
        code = ("import os, subprocess, sys, time\n"
                f"target = os.path.realpath({quiet!r})\n"
                "fd = next(int(n) for n in os.listdir('/proc/self/fd')\n"
                "          if os.path.exists(f'/proc/self/fd/{n}') and os.readlink(f'/proc/self/fd/{n}') == target)\n"
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], pass_fds=[fd],\n"
                "                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)\n"
                f"open({pidfile!r}, 'w').write(str(p.pid))\n")
        holder = self.spawn(["python3", os.path.join(self.main, "tools", "quiet"), "python3", "-c", code])
        self.finish(holder)
        pid = int(pathlib.Path(pidfile).read_text())
        self.owned.add(pid)
        self.assertEqual(self.probe(quiet), "held", "an inheriting child keeps the lock until its last copy closes")
        os.kill(pid, signal.SIGKILL)
        self.owned.discard(pid)
        time.sleep(0.3)
        self.assertEqual(self.probe(quiet), "free")

    # ---- the gate --------------------------------------------------------
    def gate(self, root, stages=("unit",), **over):
        self.roots.module(root)  # this root's quiet_lock, the one the gate imports
        mod = self.roots.module(root, "gate")
        args = types.SimpleNamespace(stages=list(stages), update_baseline=False, merge_baseline=False,
                                    allow_drift=False, base=None, no_build=True, lanes=1, metrics=None,
                                    baseline_file=None, allow_env=False)
        for k, v in over.items():
            setattr(args, k, v)
        g = mod.Gate(args)
        g.stages, g.stage_at = list(stages), 0
        g.baseline = {"commit": "x", "metrics": {}}
        return g, mod

    def test_unit_preserves_outer_run(self):
        """#168: the two suites `tools/gate unit` runs build Gates of their own, in the
        same second as the gate that started them.  Each must build them under a root of
        its own and clean up only that root: the outer run directory, its logs and both
        reports have to survive the row."""
        import test_gate_models
        import test_knob_policy
        marker_bytes = b"the outer gate's own run directory\n"
        # the suites run in full against the disposable outer checkout, so it needs what
        # `cpu_items()` and `env_check()` read from their ROOT
        for model in ("inkling-2-mini", "nemochonk-nano-95b-a7b"):
            if os.path.isdir(os.path.join(REAL_ROOT, "models", model)):
                os.makedirs(os.path.join(self.main, "models", model), exist_ok=True)
        os.symlink(os.path.join(REAL_ROOT, "kernels"), os.path.join(self.main, "kernels"))
        cases = (("quiet lock tests", test_gate_models, test_gate_models.GateModelsTest, 11),
                 ("knob policy tests", test_knob_policy, test_knob_policy.KnobPolicyTest, 23))
        for label, suite, cls, second in cases:
            with self.subTest(label):
                # a real value, built before `datetime.datetime` is patched
                stamp = datetime.datetime(2026, 1, 2, 3, 4, second)
                inner = {}
                with mock.patch("datetime.datetime") as clock:
                    clock.now.return_value = stamp  # the outer gate and every inner Gate share this second
                    outer, mod = self.gate(self.main)
                    outer.cur_stage = "unit"
                    marker = os.path.join(outer.dir, "logs", "outer.marker")
                    with open(marker, "wb") as f:
                        f.write(marker_bytes)
                    # the suite's own loader, redirected to the disposable outer checkout for a
                    # no-argument import (an explicit fixture root still works), and recording
                    # the root every Gate is built on
                    loader, built_on = suite.gate_module, []

                    def gate_module(root=None, _loader=loader):
                        m = _loader(self.main if root is None else root)
                        real_init = m.Gate.__init__

                        def init(gate, args):
                            built_on.append(os.path.realpath(m.ROOT))
                            return real_init(gate, args)

                        m.Gate.__init__ = init
                        return m

                    rows = [i for i in outer.unit_items() if i[1] == label]
                    self.assertEqual(len(rows), 1, f"{label}: exactly one unit row")
                    outer.unit_items = lambda _rows=rows: _rows

                    def run(name, cmd, env=None, **_):
                        # the row's own suite, in process: real setUp, tearDown and cleanups
                        tests = unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                        buf = io.StringIO()
                        res = unittest.TextTestRunner(stream=buf).run(tests)
                        inner.update(want=tests.countTestCases(), ran=res.testsRun, out=buf.getvalue(),
                                     bad=(len(res.failures), len(res.errors), len(res.skipped)))
                        outer.log_step(name, cmd, inner["out"], 0, outer.t0, None, env)
                        return 0, inner["out"]

                    outer.run = run
                    with mock.patch.object(suite, "gate_module", gate_module):
                        with contextlib.redirect_stdout(io.StringIO()):
                            outer.stage_unit()
                # the outer run directory is the outer gate's: check the marker first, so a
                # suite that deleted it fails here rather than inside `finish`
                self.assertTrue(os.path.exists(marker), "the row's suite deleted the outer gate's run directory")
                with open(marker, "rb") as f:
                    self.assertEqual(f.read(), marker_bytes)
                self.assertEqual(inner["ran"], inner["want"], inner["out"])
                self.assertEqual(inner["bad"], (0, 0, 0), inner["out"])
                self.assertEqual([(s, n, o) for s, n, o, _ in outer.checks], [("unit", label, True)], outer.checks)
                log = os.path.join(outer.dir, "logs", re.sub(r"[^A-Za-z0-9_.-]+", "_", label) + ".log")
                self.assertTrue(os.path.exists(log), log)
                # and no Gate was built on a root the suite does not own
                self.assertTrue(built_on, "the suites must build at least one Gate")
                self.assertNotIn(os.path.realpath(self.main), built_on,
                                 "a Gate was built on the outer checkout's root")
                self.assertNotIn(os.path.realpath(REAL_ROOT), built_on,
                                 "a Gate was built on the real checkout's root")
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = outer.finish("abc123456", True, outer.t0)
                self.assertEqual(rc, 0)
                report = pathlib.Path(outer.dir, "report.md").read_text()
                self.assertTrue(report.startswith("# gate PASS"), report[:120])
                self.assertTrue(os.path.exists(os.path.join(outer.dir, "report.json")))

    def test_gate_dispatch_takes_the_window_only_for_host_work(self):
        g, mod = self.gate(self.main)
        seen = []
        g._run = lambda *a, **k: (seen.append(quiet_held()), (0, ""))[1]
        quiet_held = lambda: mod.quiet_lock.held_fd("quiet") is not None
        g.cur_stage = "correct"
        g.run("gpu step", ["./target/release/opstest"])
        self.assertFalse(seen.pop())
        g.run("cargo step", ["cargo", "test"])
        self.assertTrue(seen.pop())
        g.cur_stage = "cpu"
        g.run("cpu step", ["./target/release/jpegcheck"])
        self.assertTrue(seen.pop())
        # inside the gate's own exclusive window nothing takes a second lock
        g.in_quiet_window = True
        g.cur_stage = "perf"
        g.run("build base", ["cargo", "build"])
        self.assertFalse(seen.pop())
        g.in_quiet_window = False
        # a cancelled admission raises before anything is spawned
        g.aborting = True
        with self.assertRaises(mod.quiet_lock.QuietLockError):
            g.run("cargo step", ["cargo", "build"])
        self.assertEqual(seen, [])

    def test_quiet_window_records_wait_hold_and_load(self):
        g, mod = self.gate(self.main)
        with g.quiet_window("perf") as rec:
            self.assertTrue(g.in_quiet_window)
            self.assertEqual(self.probe(mod.quiet_lock.lock_path("quiet")), "held")
            time.sleep(0.2)
        self.assertFalse(g.in_quiet_window)
        self.assertEqual(rec["outcome"], "acquired")
        self.assertEqual(rec["stage"], "perf")
        self.assertGreaterEqual(rec["wait_s"], 0.0)
        self.assertGreaterEqual(rec["held_s"], 0.19)
        self.assertGreaterEqual(rec["samples"], 2)
        self.assertIsNotNone(rec["load1_mean"])
        self.assertIn("perf quiet waited", g.quiet_summary(rec))
        self.assertEqual(self.probe(mod.quiet_lock.lock_path("quiet")), "free")
        # a failed admission is recorded too, with no samples
        mod.quiet_lock.WRITER_TIMEOUT = 0.4
        h = self.holder(mod.quiet_lock.lock_path("quiet"), "ex")
        try:
            with self.assertRaises(mod.quiet_lock.QuietLockError):
                with g.quiet_window("perf"):
                    self.fail("the body must not run")
        finally:
            self.release(h)
            mod.quiet_lock.WRITER_TIMEOUT = 600.0
        failed = g.quiet_windows[-1]
        self.assertNotEqual(failed["outcome"], "acquired")
        self.assertEqual(failed["samples"], 0)
        self.assertIsNone(failed["load1_mean"])
        self.assertIn("unavailable", g.quiet_summary(failed))
        # a read that throws is skipped, not fatal
        real = os.getloadavg
        os.getloadavg = lambda: (_ for _ in ()).throw(OSError("no /proc/loadavg"))
        try:
            with g.quiet_window("exact") as rec:
                pass
        finally:
            os.getloadavg = real
        self.assertEqual(rec["samples"], 0)
        self.assertIn("unavailable", g.quiet_summary(rec))

    def test_load_sampler_leaves_an_existing_timer_alone(self):
        g, mod = self.gate(self.main)
        fired = []
        mine = lambda s, f: fired.append(1)
        signal.signal(signal.SIGALRM, mine)
        signal.setitimer(signal.ITIMER_REAL, 0.1, 0.1)
        try:
            samples = []
            with g._load_sampler(samples):
                self.assertAlmostEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0.1, places=3)
            self.assertAlmostEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0.1, places=3,
                                   msg="a running timer must be left alone")
            self.assertIs(signal.getsignal(signal.SIGALRM), mine, "the handler must be left alone too")
            self.assertEqual(len(samples), 2, "endpoint samples only")
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

    def test_protect_multi(self):
        g, mod = self.gate(self.main, stages=("exact", "perf"))
        self.assertTrue(g._protect_multi(""))
        g.args.metrics = "decode_8k_ms"
        self.assertFalse(g._protect_multi(""))
        g.args.metrics = "multi_2x_mtp_tps"
        self.assertTrue(g._protect_multi(""))
        self.assertFalse(g._protect_multi("fp8_"))
        g.args.metrics = "fp8_multi_2x_mtp_tps"
        self.assertTrue(g._protect_multi("fp8_"))
        g.args.metrics = None
        g.stage_at = 1  # perf is running: the group before it is done
        self.assertFalse(g._protect_multi(""))
        g.stage_at = 0
        g.stages = ["exact"]
        self.assertFalse(g._protect_multi(""))

    def test_stage_exact_drains_the_holder_before_it_waits(self):
        g, mod = self.gate(self.main, stages=("exact", "perf"))
        order = []

        @contextlib.contextmanager
        def window(stage):
            order.append(f"window {stage}")
            yield

        g.holders.ensure = lambda want: order.append(f"ensure {want}")
        g._exact_group = lambda *a: order.append("group")
        g.quiet_window = window
        g.stage_exact("exact", mod.MODEL, "", hold=None)
        self.assertEqual(order, ["ensure None", "window exact", "group"])
        # a held model needs no drain, and a group perf will not read takes no window
        order.clear()
        g.stage_exact("fp8", mod.FP8_MODEL, "fp8_", hold=mod.FP8_MODEL)
        self.assertEqual(order, ["window fp8", "group"])
        order.clear()
        g.stages, g.stage_at = ["exact"], 0
        g.stage_exact("exact", mod.MODEL, "", hold=None)
        self.assertEqual(order, ["group"])

    def test_perf_window_covers_every_arm(self):
        g, mod = self.gate(self.main, stages=("exact", "perf"))
        g.baseline = {"commit": "x", "metrics": {"decode_8k_ms": {"value": 10.0, "higher_is_better": False, "tol_pct": 2.0}}}
        probes = []
        g.measure = lambda bin_dir, tag, which=None: (probes.append((bin_dir, tag, tuple(which or ()),
                                                                      mod.quiet_lock.held_fd("quiet") is not None)), {"decode_8k_ms": 11.0})[1]
        g.base_bins = lambda metric=None: ("/base/release", "abc123456")
        rows = []
        g.check = lambda stage, name, ok, detail: rows.append((stage, name, ok, detail))
        g.stage_perf()
        self.assertEqual(g.ab_metrics, ["decode_8k_ms"])
        self.assertEqual([p[3] for p in probes], [True] * 5, "fresh, both arms twice: all inside the window")
        self.assertEqual([p[1] for p in probes], ["new", "ab-new", "ab-base-abc123456", "ab-new", "ab-base-abc123456"])
        self.assertEqual(g.quiet_windows[0]["stage"], "perf")
        self.assertEqual(self.probe(mod.quiet_lock.lock_path("quiet")), "free")
        # a slower candidate is a REGRESSION and fails the run
        g2, _ = self.gate(self.main, stages=("exact", "perf"))
        g2.baseline = g.baseline
        g2.measure = lambda bin_dir, tag, which=None: {"decode_8k_ms": 10.0 if bin_dir == "/base/release" else 20.0}
        g2.base_bins = lambda metric=None: ("/base/release", "abc123456")
        rows2 = []
        g2.check = lambda stage, name, ok, detail: rows2.append((stage, name, ok, detail))
        g2.stage_perf()
        self.assertEqual([r[1] for r in rows2], ["decode_8k_ms"])
        self.assertFalse(rows2[0][2])
        self.assertIn("REGRESSION", g2.metric_rows[0][5])

    def test_run_items_stops_siblings_on_a_lock_error(self):
        g, mod = self.gate(self.main, stages=("unit",))
        started = []

        def slow():
            started.append("slow")
            time.sleep(0.4)

        def boom():
            deadline = time.monotonic() + 10
            while "slow" not in started and time.monotonic() < deadline:
                time.sleep(0.01)
            raise mod.quiet_lock.QuietLockError("no window")

        with self.assertRaises(mod.quiet_lock.QuietLockError):
            g.run_items([("unit", "slow", slow), ("unit", "boom", boom), ("unit", "after", slow)], lanes=2)
        self.assertTrue(g.aborting, "a lock error must abort the run")
        self.assertEqual(started, ["slow"], "queued work must not start after the abort")

    def test_run_items_keeps_the_rows_it_already_produced(self):
        """a QuietLockError unwinding run_items must not drop the buffered rows: a run
        that stops early still reports what it did."""
        g, mod = self.gate(self.main, stages=("unit",))

        def ok():
            g.check("unit", "first", True, "done")

        def boom():
            raise mod.quiet_lock.QuietLockError("no window")

        with self.assertRaises(mod.quiet_lock.QuietLockError):
            g.run_items([("unit", "one", ok), ("unit", "two", boom), ("unit", "three", ok)], lanes=1)
        self.assertTrue(g.aborting)
        self.assertIn(("unit", "first", True, "done"), g.checks,
                      f"the row buffered before the lock error must survive: {g.checks}")

    def test_main_reports_a_lock_error_and_writes_no_baseline(self):
        for mode in ("update_baseline", "merge_baseline"):
            root = os.path.join(self.roots.base, f"run-{mode}")
            shutil.copytree(self.main, root, symlinks=True)
            os.makedirs(os.path.join(root, "bench"), exist_ok=True)
            baseline = os.path.join(root, "bench", "baseline.json")
            with open(baseline, "w") as f:
                json.dump({"commit": "old", "metrics": {"decode_8k_ms": {"value": 1.0, "higher_is_better": False,
                                                                       "tol_pct": 2.0}}}, f)
            before = pathlib.Path(baseline).read_bytes()
            g, mod = self.gate(root, stages=[] if mode == "update_baseline" else ["perf"], **{mode: True})
            mod.NEEDS = {s: [] for s in mod.STAGES}
            g.metrics = {"decode_8k_ms": 2.0}
            ran = []
            for s in mod.STAGES:
                setattr(g, f"stage_{s}", (lambda s=s: ran.append(s)))
            g.stage_perf = lambda: (_ for _ in ()).throw(mod.quiet_lock.QuietLockError("window not taken"))
            g.args.no_build = True
            try:
                rc = g.main()
            finally:
                import atexit
                atexit.unregister(g.holders.stop_all)
            self.assertEqual(rc, 1, f"{mode}: a lock error must fail the run")
            self.assertEqual(ran, [s for s in g.stages if s != "perf"], f"{mode}: dispatch must stop at the failure")
            self.assertTrue(any(c[1] == "quiet window" and not c[2] for c in g.checks))
            self.assertEqual(pathlib.Path(baseline).read_bytes(), before, f"{mode}: no baseline after a lock error")
            # the control: a clean run does write it (normal cleanup aborts too, and must not suppress it)
            g2, mod2 = self.gate(root, stages=[] if mode == "update_baseline" else ["perf"], **{mode: True})
            mod2.NEEDS = {s: [] for s in mod2.STAGES}
            g2.metrics = {"decode_8k_ms": 2.0}
            for s in mod2.STAGES:
                setattr(g2, f"stage_{s}", (lambda s=s: None))
            g2.args.no_build = True
            try:
                rc = g2.main()
            finally:
                atexit.unregister(g2.holders.stop_all)
            self.assertEqual(rc, 0)
            self.assertNotEqual(pathlib.Path(baseline).read_bytes(), before, f"{mode}: a clean run records its baseline")

    def test_report_fields(self):
        g, mod = self.gate(self.main, stages=("perf",))
        g.cur_stage = "perf"
        with g.quiet_window("perf"):
            g.record("build base", time.time(), 36.2, 0)
            g.record("ctxbench 8k ab-new", time.time(), 1.0, 0)
            g.record("ctxbench 8k ab-base-abc123456", time.time(), 1.0, 0)
            g.record("ctxbench 8k new", time.time(), 1.0, 0)
        g.ab_metrics = ["decode_8k_ms"]
        g.ab_suspect = ["decode_8k_ms"]
        g.check("perf", "all metrics", True, "1 within tolerance")
        lines = "\n".join(g.time_report(time.time() - 60))
        self.assertIn("perf quiet waited", lines)
        self.assertIn("total exclusive wait", lines)
        self.assertIn("A/B: 1 metric(s) outside tolerance (suspect decode_8k_ms; improved none); 2 tagged steps; 2 base steps", lines)
        self.assertIn("base build 36.2 s", lines)
        rc = g.finish("abc123456", False, time.time() - 60)
        self.assertEqual(rc, 0)
        data = json.loads(pathlib.Path(os.path.join(g.dir, "report.json")).read_text())
        self.assertEqual(data["ab_metrics"], ["decode_8k_ms"])
        self.assertEqual((data["ab_tagged_steps"], data["base_steps"]), (2, 2))
        self.assertEqual(data["quiet_windows"][0]["stage"], "perf")
        report = pathlib.Path(os.path.join(g.dir, "report.md")).read_text()
        self.assertIn("perf quiet waited", report)
        # no perf stage, no perf summary
        g2, _ = self.gate(self.main, stages=("unit",))
        g2.check("unit", "x", True, "ok")
        self.assertNotIn("A/B:", "\n".join(g2.time_report(time.time())))


class IsolatedTimerTest(unittest.TestCase):
    """The real SIGALRM sampler, in a child of its own: a short interval is the only
    way to see it fire, and a timer must never be left running in this process."""

    def test_real_timer_fires_and_is_disarmed_first(self):
        roots = Roots("timer")
        code = ("import signal, sys, time\n"
                f"sys.path.insert(0, {os.path.join(roots.main, 'tools')!r})\n"
                "import quiet_lock, types\n"
                "sys.argv = ['gate']\n"
                "import importlib.machinery, importlib.util\n"
                f"loader = importlib.machinery.SourceFileLoader('gate_x', {os.path.join(roots.main, 'tools', 'gate')!r})\n"
                "mod = importlib.util.module_from_spec(importlib.util.spec_from_loader('gate_x', loader))\n"
                "loader.exec_module(mod)\n"
                "args = types.SimpleNamespace(stages=['unit'], update_baseline=False, merge_baseline=False,\n"
                "    allow_drift=False, base=None, no_build=True, lanes=1, metrics=None, baseline_file=None, allow_env=False)\n"
                "g = mod.Gate(args)\n"
                "prev = signal.getsignal(signal.SIGALRM)\n"
                "calls = []\n"
                "real = signal.setitimer\n"
                "def fake(which, first, interval=0):\n"
                "    calls.append((first, interval))\n"
                "    return real(which, first / 40 if first else first, interval / 40 if interval else interval)\n"
                "signal.setitimer = fake\n"
                "samples = []\n"
                "with g._load_sampler(samples):\n"
                "    time.sleep(0.6)\n"
                "print('samples', len(samples))\n"
                "print('disarmed', signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0))\n"
                "print('restored', signal.getsignal(signal.SIGALRM) is prev)\n"
                "print('armed', calls)\n")
        try:
            out = subprocess.run([sys.executable, "-c", code], cwd=roots.main, env=scrub_env(), capture_output=True,
                                 text=True, timeout=60).stdout
        finally:
            roots.destroy()
        self.assertGreaterEqual(int(re.search(r"samples (\d+)", out).group(1)), 4, out)  # immediate, ticks, endpoint
        self.assertIn("disarmed True", out)
        self.assertIn("restored True", out)
        self.assertIn("armed [(5.0, 5.0), (0, 0)]", out, "the disarm must be the last timer call")


if __name__ == "__main__":
    unittest.main(verbosity=2)
