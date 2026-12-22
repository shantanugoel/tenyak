#!/usr/bin/env python3
"""Tests for tools/docrefs docs integrity checks (#266)."""
import contextlib
import importlib.machinery
import importlib.util
import io
import os
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
_LOADER = importlib.machinery.SourceFileLoader("docrefs_under_test", os.path.join(HERE, "docrefs"))
_SPEC = importlib.util.spec_from_loader("docrefs_under_test", _LOADER)
DOC = importlib.util.module_from_spec(_SPEC)
_LOADER.exec_module(DOC)


class DocrefsTest(unittest.TestCase):
    def setUp(self):
        tmp = os.path.join(ROOT, "tmp")
        os.makedirs(tmp, exist_ok=True)
        self.tmp = self.enterContext(tempfile.TemporaryDirectory(dir=tmp, prefix="docrefs-tests-"))

    def repo(self, files):
        root = os.path.join(self.tmp, "repo")
        os.makedirs(root, exist_ok=True)
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
        subprocess.run(["git", "init", "-q"], cwd=root, check=True, env=env)
        for rel, text in files.items():
            full = os.path.join(root, rel)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w") as f:
                f.write(text)
        subprocess.run(["git", "add", "."], cwd=root, check=True, env=env)
        return root

    def run_docrefs(self, root, **kw):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = DOC.main([], root=root, run_generators=False, **kw)
        return rc, out.getvalue()

    def test_current_tree_passes(self):
        self.assertEqual(DOC.main([]), 0)

    def test_broken_rust_ref_link_and_fragment(self):
        root = self.repo({
            "docs/a.md": "[ok](b.md#section) [bad](missing.md) [frag](b.md#nope) `[fake](nope.md)` See src/dead.rs\n",
            "docs/b.md": "# B\n\n## Section\n\nSee `src/live.rs`.\n",
            "src/live.rs": "fn main() {}\n",
            "docs/bench/current.md": DOC.GENERATED_HEADER + "\n",
            "docs/bench/coverage.md": DOC.GENERATED_HEADER + "\n",
            "docs/bench/audit.md": DOC.GENERATED_HEADER + "\n",
        })
        rc, out = self.run_docrefs(root, budgets={}, markers={})
        self.assertEqual(rc, 1)
        self.assertIn("no such tracked file docs/missing.md", out)
        self.assertIn("missing heading #nope", out)
        self.assertIn("src/dead.rs -> no such tracked file", out)
        self.assertNotIn("nope.md", out)  # markdown link inside inline code is ignored

    def test_missing_marker_and_budget(self):
        root = self.repo({
            "README.md": "hi\n",
            "docs/bench/current.md": "no generated header\n",
            "docs/bench/coverage.md": DOC.GENERATED_HEADER + "\n",
            "docs/bench/audit.md": DOC.GENERATED_HEADER + "\n",
            "docs/long.md": "\n".join(["x"] * 10) + "\n",
        })
        rc, out = self.run_docrefs(
            root, budgets={"docs/long.md": 5},
            markers={"README.md": [(DOC.HEADLINE_START, DOC.HEADLINE_END, 1)]})
        self.assertEqual(rc, 1)
        self.assertIn("generated markers", out)
        self.assertIn("docs/bench/current.md: missing generated header", out)
        self.assertIn("docs/long.md: 10 lines > budget 5", out)

    def test_archive_is_excluded_from_current_refs_but_incoming_links_resolve(self):
        root = self.repo({
            "docs/current.md": "see [archive](archive/old.md)\n",
            "docs/archive/old.md": "old `deleted/path.rs` and [broken](nope.md)\n",
            "docs/bench/current.md": DOC.GENERATED_HEADER + "\n",
            "docs/bench/coverage.md": DOC.GENERATED_HEADER + "\n",
            "docs/bench/audit.md": DOC.GENERATED_HEADER + "\n",
        })
        rc, out = self.run_docrefs(root, budgets={}, markers={})
        self.assertEqual(rc, 0, out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
