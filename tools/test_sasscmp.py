#!/usr/bin/env python3
"""Tests for `tools/sasscmp`'s KERNEL_ID modes (issue #99): `--kernel-lines`,
`--combine` and `--kernel-id`, and that the comparison mode is untouched.

Everything runs against disposable object files under this checkout's `tmp/`
and a fake `cuobjdump` that prints the object's own bytes, so no CUDA toolkit,
no real object and no GPU is touched.  The canonicalisation itself
(`one_object`, `anon`, `add`) is the one the comparison mode already used: the
ID must not move for an address-only or anonymous-tag-only difference, nor for
a kernel that moved between `.cu` files, and it must move for one encoding word
or for `sm_121` -> `sm_121a`.
"""

import hashlib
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
BASE = os.path.join(REAL_ROOT, "tmp", f"sasscmp-tests-{os.getpid()}")
SASSCMP = os.path.join(HERE, "sasscmp")

# a fake disassembler: `cuobjdump -sass OBJ` prints the object's own bytes
FAKE_CUOBJDUMP = "#!/bin/sh\ncat -- \"$2\"\n"


def sasscmp_module():
    """`tools/sasscmp` as a module (it has no .py extension)."""
    loader = importlib.machinery.SourceFileLoader("sasscmp_under_test", SASSCMP)
    spec = importlib.util.spec_from_loader("sasscmp_under_test", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def ins(addr, text, enc, enc2):
    """One SASS instruction: an address, its text and both 64-bit encoding words."""
    return [f"        /*{addr:04x}*/                   {text} ;        /* {enc} */",
            f"        /* {enc2} */"]


def sass(arch, kernels):
    """`cuobjdump -sass` output for `kernels` (`[(name, [instruction, ...])]`)."""
    out = [f"\tcode for {arch}"]
    for name, instructions in kernels:
        out.append(f"\t\tFunction : {name}")
        for lines in instructions:
            out += lines
    return "\n".join(out) + "\n"


# a kernel name whose anonymous-namespace component differs between two
# translation units: `<len>_GLOBAL__N__<hash>_<n>_<stem>_cu_<hash>`, both sides
# 37 characters after the length, both ending in the same character
ANON_A = "37_GLOBAL__N__0123abcd_1_foo_cu_89abcdeF"
ANON_B = "37_GLOBAL__N__fedcba98_1_bar_cu_1234567F"

K_FOO = [ins(0x0000, "MOV R1, c[0x0][0x28]", "0x00000a00ff017624", "0x000fd00000000f00"),
         ins(0x0010, "IMAD.MOV.U32 R2, RZ, RZ, 0x3f800000", "0x000ff000038000ff", "0x000fd00000000f00")]
K_BAR = [ins(0x0000, "LDG.E.128 R4, [R2.64]", "0x00008000ff047624", "0x000ea00000000f00")]


class SasscmpTest(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        self.base = os.path.join(BASE, re.sub(r"\W+", "-", self.id().rsplit(".", 1)[-1]))
        os.makedirs(self.base, exist_ok=True)
        self.cuobjdump = os.path.join(self.base, "fake-cuobjdump")
        with open(self.cuobjdump, "w") as f:
            f.write(FAKE_CUOBJDUMP)
        os.chmod(self.cuobjdump, 0o755)
        self.mod = sasscmp_module()

    def tearDown(self):
        shutil.rmtree(self.base, ignore_errors=True)

    # ---- helpers ---------------------------------------------------------

    def obj(self, name, text):
        path = os.path.join(self.base, name)
        with open(path, "w") as f:
            f.write(text)
        return path

    def run_sasscmp(self, *args):
        return subprocess.run([sys.executable, SASSCMP, *args], capture_output=True, text=True, timeout=120)

    def kernel_id(self, *objs):
        r = self.run_sasscmp("--kernel-id", "--cuobjdump", self.cuobjdump, *objs)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertRegex(r.stdout.strip(), r"^[0-9a-f]{64}$", r.stdout)
        return r.stdout.strip()

    def kernel_lines(self, *objs):
        r = self.run_sasscmp("--kernel-lines", "--cuobjdump", self.cuobjdump, *objs)
        self.assertEqual(r.returncode, 0, r.stderr)
        blocks, cur = {}, None
        for line in r.stdout.splitlines():
            if line.startswith("== "):
                cur = line[3:]
                self.assertNotIn(cur, blocks, f"{cur} printed twice")
                blocks[cur] = []
            else:
                self.assertIsNotNone(cur, f"a line before any `== <path>`: {line!r}")
                blocks[cur].append(line)
        return blocks

    # ---- the ID is stable under what the comparison mode ignores ---------

    def test_addresses_and_anon_tags_do_not_move_the_id(self):
        a = self.obj("a.o", sass("sm_121", [(ANON_A, K_FOO), ("k_bar", K_BAR)]))
        # every address shifted, and the anonymous tag is another translation unit's
        moved = [ins(i * 0x40 + 0x1000, t, e, e2) for i, (t, e, e2) in enumerate(
            [("MOV R1, c[0x0][0x28]", "0x00000a00ff017624", "0x000fd00000000f00"),
             ("IMAD.MOV.U32 R2, RZ, RZ, 0x3f800000", "0x000ff000038000ff", "0x000fd00000000f00")])]
        b = self.obj("b.o", sass("sm_121", [(ANON_B, moved), ("k_bar", K_BAR)]))
        self.assertEqual(self.mod.anon(ANON_A), self.mod.anon(ANON_B))
        self.assertEqual(self.kernel_id(a), self.kernel_id(b))
        # ... and the comparison mode agrees
        r = self.run_sasscmp("--old", a, "--new", b, "--cuobjdump", self.cuobjdump)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("IDENTICAL", r.stdout)

    def test_a_kernel_moving_between_objects_does_not_move_the_id(self):
        a1 = self.obj("a1.o", sass("sm_121", [("k_foo", K_FOO), ("k_bar", K_BAR)]))
        a2 = self.obj("a2.o", sass("sm_121", [("k_baz", [ins(0, "NOP", "0x0000000000007918", "0x000fd00000000f00")])]))
        b1 = self.obj("b1.o", sass("sm_121", [("k_bar", K_BAR)]))
        b2 = self.obj("b2.o", sass("sm_121", [("k_foo", K_FOO),
                                             ("k_baz", [ins(0, "NOP", "0x0000000000007918", "0x000fd00000000f00")])]))
        self.assertEqual(self.kernel_id(a1, a2), self.kernel_id(b1, b2))
        self.assertEqual(self.run_sasscmp("--old", a1, a2, "--new", b1, b2,
                                              "--cuobjdump", self.cuobjdump).returncode, 0)

    # ---- and it moves for what the comparison mode catches ---------------

    def test_one_encoding_word_moves_the_id(self):
        a = self.obj("a.o", sass("sm_121", [("k_foo", K_FOO)]))
        flipped = [ins(0x0000, "MOV R1, c[0x0][0x28]", "0x00000a00ff017625", "0x000fd00000000f00"),
                   ins(0x0010, "IMAD.MOV.U32 R2, RZ, RZ, 0x3f800000", "0x000ff000038000ff", "0x000fd00000000f00")]
        b = self.obj("b.o", sass("sm_121", [("k_foo", flipped)]))
        self.assertNotEqual(self.kernel_id(a), self.kernel_id(b))
        self.assertEqual(self.run_sasscmp("--old", a, "--new", b, "--cuobjdump", self.cuobjdump).returncode, 1)

    def test_the_arch_moves_the_id(self):
        a = self.obj("a.o", sass("sm_121", [("k_foo", K_FOO)]))
        b = self.obj("b.o", sass("sm_121a", [("k_foo", K_FOO)]))
        self.assertNotEqual(self.kernel_id(a), self.kernel_id(b))
        self.assertEqual(self.run_sasscmp("--old", a, "--new", b, "--cuobjdump", self.cuobjdump).returncode, 1)

    def test_a_kernel_name_moves_the_id(self):
        a = self.obj("a.o", sass("sm_121", [("k_foo", K_FOO)]))
        b = self.obj("b.o", sass("sm_121", [("k_foo2", K_FOO)]))
        self.assertNotEqual(self.kernel_id(a), self.kernel_id(b))

    # ---- per-object blocks and the combine formula -----------------------

    def test_host_only_object_gives_an_empty_block_and_is_accepted(self):
        host = self.obj("host.o", "\tcode for sm_121\n")
        dev = self.obj("dev.o", sass("sm_121", [("k_foo", K_FOO)]))
        blocks = self.kernel_lines(host, dev)
        self.assertEqual(sorted(blocks), sorted([host, dev]))
        self.assertEqual(blocks[host], [])
        self.assertEqual(len(blocks[dev]), 1)
        self.assertRegex(blocks[dev][0], r"^k_foo\t[0-9a-f]{40}$")
        # an empty block is fine next to a real one
        self.assertEqual(self.kernel_id(host, dev), self.kernel_id(dev))

    def test_every_object_appears_exactly_once(self):
        a = self.obj("a.o", sass("sm_121", [("k_foo", K_FOO)]))
        b = self.obj("b.o", sass("sm_121", [("k_bar", K_BAR)]))
        blocks = self.kernel_lines(a, b)
        self.assertEqual(sorted(blocks), sorted([a, b]))
        self.assertEqual([len(v) for v in blocks.values()], [1, 1])

    def test_duplicates_are_kept(self):
        a = self.obj("a.o", sass("sm_121", [("k_foo", K_FOO)]))
        b = self.obj("b.o", sass("sm_121", [("k_foo", K_FOO)]))
        self.assertEqual(len(self.kernel_lines(a, b)[a]), 1)
        self.assertEqual(len(self.kernel_lines(a, b)[b]), 1)
        # two objects defining the same kernel: two lines, so a different ID
        self.assertNotEqual(self.kernel_id(a, b), self.kernel_id(a))

    def test_combine_matches_kernel_id_and_the_pinned_formula(self):
        a = self.obj("a.o", sass("sm_121", [("k_foo", K_FOO), ("k_bar", K_BAR)]))
        b = self.obj("b.o", sass("sm_121", [("k_baz", K_BAR)]))
        blocks = self.kernel_lines(a, b)
        lines = sorted(l for v in blocks.values() for l in v)
        files = []
        for i, v in enumerate(blocks.values()):
            p = os.path.join(self.base, f"side{i}.kid")
            with open(p, "w") as f:
                f.write("".join(l + "\n" for l in v))
            files.append(p)
        r = self.run_sasscmp("--combine", *files)
        self.assertEqual(r.returncode, 0, r.stderr)
        want = hashlib.sha256(("tenyak-kernel-id-v1\n" + "\n".join(lines)).encode()).hexdigest()
        self.assertEqual(r.stdout.strip(), want)
        self.assertEqual(self.kernel_id(a, b), want)

    def test_an_all_empty_set_is_refused(self):
        host = self.obj("host.o", "\tcode for sm_121\n")
        # --kernel-lines itself succeeds: an empty block is legal
        self.assertEqual(self.kernel_lines(host), {host: []})
        # only the combine step refuses an empty total
        r = self.run_sasscmp("--kernel-id", "--cuobjdump", self.cuobjdump, host)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("no kernels found", r.stderr)
        empty = os.path.join(self.base, "empty.kid")
        open(empty, "w").close()
        r = self.run_sasscmp("--combine", empty)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("no kernels found", r.stderr)

    def test_combine_refuses_a_malformed_line(self):
        good = "k_foo\t" + "0" * 40
        for bad in ["k_foo  " + "0" * 40,           # no tab
                    "k_foo\t" + "0" * 39,           # 39 hex digits
                    "k_foo\t" + "0" * 39 + "G",     # not hex
                    "\t" + "0" * 40,                # no name
                    "k_foo\t" + "0" * 40 + "x",     # trailing junk
                    "k_foo\t" + "A" * 40]:          # uppercase hex
            p = os.path.join(self.base, "bad.kid")
            with open(p, "w") as f:
                f.write(good + "\n" + bad + "\n")
            r = self.run_sasscmp("--combine", p)
            self.assertEqual(r.returncode, 2, f"{bad!r}: {r.stdout}{r.stderr}")
            self.assertIn("not a `<name>\\t<40 hex>` line", r.stderr)

    def test_a_missing_object_is_refused(self):
        r = self.run_sasscmp("--kernel-id", "--cuobjdump", self.cuobjdump, os.path.join(self.base, "nope.o"))
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)

    def test_modes_are_mutually_exclusive(self):
        a = self.obj("a.o", sass("sm_121", [("k_foo", K_FOO)]))
        r = self.run_sasscmp("--kernel-id", "--kernel-lines", "--cuobjdump", self.cuobjdump, a)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)

    def test_comparison_mode_needs_both_sides(self):
        r = self.run_sasscmp("--cuobjdump", self.cuobjdump)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("need an old and a new side", r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
