#!/usr/bin/env python3
"""Tests for the gate's NUMERICS_EPOCH drift rule (issue #99): `epoch_bases`,
`epoch_at`, `check_epoch_bump`, `numerics_epoch` and `reference_action`.

Everything runs against disposable Git roots under this checkout's `tmp/`: no
real repository, no lease, no build, no GPU.  A fixture repo carries only
`crates/tenyak-engine/src/numerics_epoch.rs`, and its remote-tracking refs are
made with `git update-ref`, so no network and no shared Git ref is touched.
"""

import importlib.machinery
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REAL_ROOT = os.path.dirname(HERE)
BASE = os.path.join(REAL_ROOT, "tmp", f"numerics-epoch-tests-{os.getpid()}")
EPOCH_FILE = "crates/tenyak-engine/src/numerics_epoch.rs"

if HERE not in sys.path:
    sys.path.insert(0, HERE)


def gate_module():
    """`tools/gate` as a fresh module (it has no .py extension)."""
    path = os.path.join(HERE, "gate")
    loader = importlib.machinery.SourceFileLoader("numerics_epoch_test_gate", path)
    spec = importlib.util.spec_from_loader("numerics_epoch_test_gate", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def git(root, *args):
    return subprocess.run(["git", "-C", root, "-c", "user.email=t@example.invalid", "-c", "user.name=t",
                           "-c", "commit.gpgsign=false", *args], capture_output=True, text=True, check=True)


def epoch_text(n):
    return f"//! doc\npub const NUMERICS_EPOCH: u32 = {n};\n"


class NumericsEpochTest(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        self.mod = gate_module()
        self.base = os.path.join(BASE, re.sub(r"\W+", "-", self.id().rsplit(".", 1)[-1]))
        os.makedirs(self.base, exist_ok=True)
        self.root = os.path.join(self.base, "repo")
        os.makedirs(os.path.join(self.root, "crates/tenyak-engine/src"), exist_ok=True)
        git(self.root, "init", "-q", "-b", "main")

    def tearDown(self):
        shutil.rmtree(self.base, ignore_errors=True)

    # ---- fixtures --------------------------------------------------------

    def write(self, n):
        with open(os.path.join(self.root, EPOCH_FILE), "w") as f:
            f.write(epoch_text(n))

    def commit(self, msg="c"):
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "--allow-empty", "-m", msg)
        return git(self.root, "rev-parse", "HEAD").stdout.strip()

    def remote(self, sha, name="origin"):
        """`refs/remotes/<name>/main` at `sha`, with a remote git will resolve `@{upstream}` from."""
        r = git(self.root, "remote").stdout.split()
        if name not in r:
            git(self.root, "remote", "add", name, os.path.join(self.base, "no-such-remote"))
        git(self.root, "update-ref", f"refs/remotes/{name}/main", sha)

    def head(self):
        return git(self.root, "rev-parse", "HEAD").stdout.strip()

    def bases(self, explicit=None, baseline=None):
        return self.mod.epoch_bases(self.root, explicit, baseline)

    def check(self, explicit=None, baseline=None):
        b, notes = self.bases(explicit, baseline)
        return self.mod.check_epoch_bump(self.root, b), b, notes

    # ---- the parser ------------------------------------------------------

    def test_numerics_epoch_needs_exactly_one_line(self):
        self.assertEqual(self.mod.numerics_epoch(epoch_text(4)), 4)
        self.assertEqual(self.mod.numerics_epoch("pub const NUMERICS_EPOCH: u32 = 0;"), 0)
        for bad in ["", "pub const NUMERICS_EPOCH: u32 = 4; // trailing\n",
                    "pub const NUMERICS_EPOCH: u32 = 4;\npub const NUMERICS_EPOCH: u32 = 5;\n",
                    "pub const NUMERICS_EPOCH: u64 = 4;\n", "const NUMERICS_EPOCH: u32 = 4;\n"]:
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.mod.numerics_epoch(bad)

    # ---- the bump rule on one base --------------------------------------

    def test_bumped_passes_and_unchanged_or_decreased_is_refused(self):
        self.write(1)
        base = self.commit()
        # unchanged
        why, _, _ = self.check(explicit=base)
        self.assertIn("the working tree has 1", why)
        self.assertIn(f"--base {base[:9]} has 1", why)
        # decreased
        self.write(0)
        why, _, _ = self.check(explicit=base)
        self.assertIn("the working tree has 0", why)
        # bumped
        self.write(2)
        self.assertIsNone(self.check(explicit=base)[0])

    def test_a_base_without_the_file_needs_at_least_one(self):
        # the base commit is made before the file exists, so `git ls-tree` is
        # empty for it: that is the only path that reads the epoch as 0
        base = self.commit()
        self.assertEqual(git(self.root, "ls-tree", base, "--", EPOCH_FILE).stdout.strip(), "")
        self.assertEqual(self.mod.epoch_at(self.root, base), 0)
        # 0 there, so a working tree of 0 is refused
        self.write(0)
        why, _, _ = self.check(explicit=base)
        self.assertIn("has 0", why)
        self.write(1)
        self.assertIsNone(self.check(explicit=base)[0])
        # and once the file is committed the same commit is no longer a 0 base
        later = self.commit()
        self.assertNotEqual(git(self.root, "ls-tree", later, "--", EPOCH_FILE).stdout.strip(), "")
        self.assertEqual(self.mod.epoch_at(self.root, later), 1)

    def test_a_bad_sha_is_an_error_never_zero(self):
        """A git failure must raise, never read as "the file is absent there"."""
        self.write(1)
        self.commit()
        for bad in ("0" * 40, "not-a-commit"):
            with self.assertRaises(ValueError, msg=bad):
                self.mod.epoch_at(self.root, bad)
        # and a resolvable commit whose tree cannot be read is not silently 0 either
        with self.assertRaises(ValueError):
            self.mod.epoch_at(self.root, "")

    def test_a_dirty_tree_is_read_from_the_worktree(self):
        self.write(1)
        base = self.commit()
        self.write(2)  # uncommitted
        self.assertIsNone(self.check(explicit=base)[0])
        self.assertEqual(self.mod.epoch_at(self.root, base), 1)

    def test_a_malformed_or_missing_working_tree_file_is_refused(self):
        self.write(1)
        base = self.commit()
        with open(os.path.join(self.root, EPOCH_FILE), "w") as f:
            f.write("pub const NUMERICS_EPOCH: u32 = 1;\npub const NUMERICS_EPOCH: u32 = 2;\n")
        self.assertIn("expected exactly one", self.check(explicit=base)[0])
        os.remove(os.path.join(self.root, EPOCH_FILE))
        self.assertIn(EPOCH_FILE, self.check(explicit=base)[0])

    def test_an_unresolvable_explicit_base_is_refused_never_read_as_zero(self):
        self.write(1)
        self.commit()
        with self.assertRaises(self.mod.EpochRefusal) as x:
            self.bases(explicit="nonexistent-ref")
        self.assertIn("is not a commit", str(x.exception))

    def test_zero_resolvable_bases_are_refused(self):
        self.write(1)
        self.commit()
        git(self.root, "checkout", "-q", "--detach", "HEAD")
        git(self.root, "branch", "-q", "-D", "main")
        why, b, _ = self.check(baseline="0" * 40)
        self.assertEqual(b, [])
        self.assertIn("no epoch base", why)

    def test_the_baseline_file_is_honoured(self):
        # the baseline commit is only a base when it resolves in this clone
        self.write(1)
        first = self.commit()
        self.write(2)
        second = self.commit()
        b, notes = self.bases(explicit=None, baseline=first)
        self.assertIn(("baseline", first), b)
        self.assertEqual(notes, [])
        b, notes = self.bases(explicit=None, baseline="0" * 40)
        self.assertNotIn("baseline", [l for l, _ in b])
        self.assertEqual(len(notes), 1)
        self.assertIn("is not in this clone", notes[0])
        # and the gate reads it from --baseline-file (its main() does the json load)
        self.assertNotEqual(first, second)

    # ---- the base set ----------------------------------------------------

    def test_a_baseline_at_zero_binds_when_main_is_at_one(self):
        """(a) the baseline still points at epoch 0 while main is at 1."""
        self.write(0)
        base = self.commit()
        self.write(1)
        main = self.commit()
        self.remote(main)
        git(self.root, "checkout", "-q", "-b", "feature")
        # epoch 1 is refused: main's merge-base already has 1, the baseline's 0 does not help
        self.write(1)
        why, b, _ = self.check(baseline=base)
        self.assertIsNotNone(why)
        self.assertIn("has 1", why)
        self.assertIn(("baseline", base), b)
        # epoch 2 passes
        self.write(2)
        self.assertIsNone(self.check(baseline=base)[0])

    def test_a_drift_branch_stacked_on_a_drift_branch_uses_mains_merge_base(self):
        """(b) B is stacked on A, which is stacked on main: the base is main's, not A's."""
        self.write(1)
        main = self.commit()
        self.remote(main)
        git(self.root, "checkout", "-q", "-b", "a")
        self.write(2)
        a = self.commit()
        git(self.root, "checkout", "-q", "-b", "b")
        self.write(2)
        b_sha = self.commit()
        bases, _ = self.bases(baseline=None)
        self.assertNotIn(a, [s for _, s in bases], "a stacked drift branch is not a base")
        self.assertIn(main, [s for _, s in bases])
        self.assertEqual(b_sha, self.head())
        # no bump on B: main is at 1, the working tree at 2 -> passes
        self.assertIsNone(self.check(baseline=None)[0])
        self.write(1)
        self.assertIsNotNone(self.check(baseline=None)[0])

    def test_an_explicit_base_head_is_refused_without_a_bump(self):
        """(c)"""
        self.write(1)
        self.commit()
        why, b, _ = self.check(explicit="HEAD")
        self.assertEqual([l for l, _ in b], ["--base"])
        self.assertIsNotNone(why)
        self.write(2)
        self.assertIsNone(self.check(explicit="HEAD")[0])

    def test_attached_main_with_an_upstream(self):
        """(d)"""
        self.write(1)
        self.commit()
        self.remote(self.head())
        git(self.root, "config", "branch.main.remote", "origin")
        git(self.root, "config", "branch.main.merge", "refs/heads/main")
        b, _ = self.bases(baseline=None)
        self.assertEqual([l for l, _ in b], ["upstream"])
        self.assertIsNotNone(self.check(baseline=None)[0])
        self.write(2)
        self.assertIsNone(self.check(baseline=None)[0])

    def test_a_ci_detached_head_with_only_a_remote_main(self):
        """(e) no local main, and a baseline commit the clone does not have."""
        self.write(1)
        self.commit()
        self.remote(self.head())
        git(self.root, "checkout", "-q", "--detach", "HEAD")
        git(self.root, "branch", "-q", "-D", "main")
        b, notes = self.bases(baseline="0" * 40)
        self.assertEqual([l for l, _ in b], ["refs/remotes/origin/main"])
        self.assertEqual(len(notes), 1)
        self.assertIn("is not in this clone", notes[0])
        why, _, _ = self.check(baseline="0" * 40)
        self.assertIsNotNone(why)
        self.write(2)
        self.assertIsNone(self.check(baseline="0" * 40)[0])

    def test_a_local_main_behind_the_remote_binds_the_newer_epoch(self):
        """(f) the branch descends from origin/main, which is ahead of the local main."""
        self.write(1)
        local = self.commit()
        git(self.root, "checkout", "-q", "-b", "tmp")
        self.write(2)
        remote = self.commit()
        self.remote(remote)
        git(self.root, "checkout", "-q", "main")
        git(self.root, "branch", "-q", "-D", "tmp")
        git(self.root, "checkout", "-q", "-b", "feature", remote)
        self.write(2)  # the working tree's 2 does not exceed the remote's 2
        self.assertNotEqual(local, remote)
        b, _ = self.bases(baseline=None)
        self.assertIn(("refs/remotes/origin/main", remote), b)
        self.assertEqual(self.mod.epoch_at(self.root, remote), 2)
        self.assertEqual(self.mod.epoch_at(self.root, local), 1)
        why = self.check(baseline=None)[0]
        self.assertIn("refs/remotes/origin/main", why)
        self.write(3)
        self.assertIsNone(self.check(baseline=None)[0])

    def test_a_detached_head_at_a_bumped_local_main_behaves_like_attached_main(self):
        """(g) local main at epoch 2, remote main at 1, detached HEAD at the local commit."""
        self.write(1)
        remote = self.commit()
        self.remote(remote)
        self.write(2)
        local = self.commit()
        git(self.root, "checkout", "-q", "--detach", local)
        b, _ = self.bases(baseline=None)
        # local main is HEAD's own commit and a remote main merged: it is not compared with itself
        self.assertNotIn("refs/heads/main", [l for l, _ in b])
        self.assertEqual([l for l, _ in b], ["refs/remotes/origin/main"])
        self.assertIsNone(self.check(baseline=None)[0])
        # the same commit attached to main, with the same upstream, agrees
        git(self.root, "checkout", "-q", "main")
        git(self.root, "config", "branch.main.remote", "origin")
        git(self.root, "config", "branch.main.merge", "refs/heads/main")
        self.assertIsNone(self.check(baseline=None)[0])

    def test_a_local_only_main_with_uncommitted_drift_is_refused(self):
        """(h) no upstream: the base is HEAD itself, so uncommitted drift must still bump."""
        self.write(1)
        self.commit()
        self.write(1)  # uncommitted drift, no bump
        b, _ = self.bases(baseline=None)
        self.assertEqual([l for l, _ in b], ["HEAD"])
        self.assertIsNotNone(self.check(baseline=None)[0])
        self.write(2)
        self.assertIsNone(self.check(baseline=None)[0])

    # ---- the reference decision -----------------------------------------

    def test_reference_action_every_combination(self):
        m = self.mod
        self.assertEqual(m.reference_action(False, False, False, False), (True, True, "reference (re)recorded"))
        self.assertEqual(m.reference_action(False, True, True, True), (True, True, "reference (re)recorded"))
        # an existing identical reference: never overwritten, and no flag needed
        for update in (False, True):
            for drift in (False, True):
                ok, overwrite, detail = m.reference_action(True, True, update, drift)
                self.assertTrue(ok)
                self.assertFalse(overwrite)
                self.assertIn("identical tokens", detail)
        # a drifted reference without --allow-drift fails and is not overwritten
        for update in (False, True):
            ok, overwrite, detail = m.reference_action(True, False, update, False)
            self.assertFalse(ok)
            self.assertFalse(overwrite)
            self.assertIn("DRIFTED", detail)
        self.assertIn("NUMERICS_EPOCH bump", m.reference_action(True, False, True, False)[2])
        # with --allow-drift: kept when not updating, re-recorded when updating
        self.assertEqual(m.reference_action(True, False, False, True)[:2], (True, False))
        self.assertEqual(m.reference_action(True, False, True, True)[:2], (True, True))
        self.assertIn("drift allowed", m.reference_action(True, False, True, True)[2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
