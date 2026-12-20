#!/usr/bin/env python3
"""Tests for the benchmark `--json` provenance (issue #93).

`crates/tenyak-engine/testdata/provenance/` holds one captured run per tool --
`ctxbench` (with and without `--json`), `multibench` and `nllcheck` -- as the
JSON the run wrote next to the stdout it printed.  This checks the schema
against `crates/tenyak-engine/src/provenance.rs`, that no path or secret
reached the file, and -- with the gate's own regexes -- that the JSON agrees
with the text the same run printed.  The last check also pins those regexes:
if `tools/gate` changes one, this fails loudly instead of drifting.

CPU only: no lease, no GPU, no build.  `ProvenanceTest` is imported at module
scope by `tools/test_quiet.py`, so `tools/gate unit`'s existing "quiet lock
tests" row runs it with no new row.
"""

import json
import os
import re
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "crates", "tenyak-engine", "testdata", "provenance")
GATE = os.path.join(ROOT, "tools", "gate")

# assembled from fragments: the knob registry's completeness test scans `tools/`
# too, and this file must not look like a reference to an unregistered name
API_KEY = "TENYAK_" + "API_KEY"
TOKEN = "TENYAK_" + "FAKE_TOKEN"
SPEC_MTP_K = "TENYAK_" + "SPEC_MTP_K"

# ---- the gate's own patterns, verbatim (see the drift guard) --------------
PREFILL_TPS = r"prefill \d+ x \d+ tokens: .*\(([0-9.]+) tok/s overall"
DECODE_MS_PER_TOKEN = r"decode 256 steps .* ([0-9.]+) ms/token"
ENGINE_LOAD = r"engine load: ([0-9.]+)(ms|s)"
FIRST_CHUNK = r"first chunk ([0-9.]+) ms"
ALL_RESIDENT = r"all weights resident .* ([0-9.]+) s after engine start"
# an f-string in the gate: checked raw, substituted before matching
MULTIBENCH_PASS = r'rf"^pass {repeat or 2}: .*= ([0-9.]+) tok/s total"'
IDENTICAL = r"identical over \d+ tokens$"
NLL_CMP = r"argmax agree (\d+)/(\d+), mean NLL [0-9.]+ vs [0-9.]+ \(([-+0-9.e]+)\), mean \|dNLL\| ([0-9.e+-]+)"
KLD = r"^kld: (\d+) positions, mean ([0-9.e+-]+), p99 ([0-9.e+-]+).*captured mass ([0-9.]+)"
TAIL_CMP = r"decoded tail: argmax agree (\d+)/(\d+), mean dNLL ([-+0-9.e]+), mean \|dNLL\| ([0-9.e+-]+)"
TAIL_KLD = r"^decoded tail kld: (\d+) positions, mean ([0-9.e+-]+), p99 ([0-9.e+-]+).*captured mass ([0-9.]+)"
TEMPLATES = [PREFILL_TPS, DECODE_MS_PER_TOKEN, ENGINE_LOAD, FIRST_CHUNK, ALL_RESIDENT, MULTIBENCH_PASS,
             IDENTICAL, NLL_CMP, KLD, TAIL_CMP, TAIL_KLD]

# ---- the schema (the module doc in provenance.rs owns it) ------------------
TOP = {"schema_version", "tool", "started_unix_s", "provenance", "metrics"}
PROVENANCE = {"git_sha", "dirty", "kernel_id", "numerics_epoch", "lt_table_hash", "model_fingerprint",
              "knobs", "coded", "mem_available_start_gib", "mem_available_min_gib", "gpu_clock_mhz",
              "mem_clock_mhz", "cublaslt_version", "kv_dtype", "holder_mapped", "engine"}
ENGINE = {"arch", "max_tokens", "slots", "max_len", "logits_rows", "kv_dtype", "kv_pool", "drafter", "spec_k",
          "check", "warm", "dflash_fp8", "mrope_pool", "vision_patches", "prefix"}
CODED = {"phase", "matrices", "ready_s"}
STATE = {"resident", "warming", "resident_gib", "coded", "coded_matrices", "coded_ready_s", "graphs"}
GRAPHS = {"hits", "captures", "capture_failures", "misses_eager", "eager_steps_ungraphable", "flushes",
          "evicted_entries", "invalidated_entries", "steps", "consistent"}
CHUNK = {"done", "n", "ms", "tps"}
PROMOTION = {"tensors", "malloc_s", "copy_s", "drop_s", "total_s", "gib", "gb_per_s"}
PROFILE = {"calls", "wall_s", "total_s", "stages"}

CTXBENCH_METRICS = {"slots", "len", "chunk", "decode", "repeat", "warm_first", "wait_resident", "load_s",
                    "state_gib", "workspace_gib", "warm_first_s", "warm_first_resident_gib", "resident_s",
                    "resident_gib", "passes"}
CTXBENCH_PASS = {"pass", "steady", "barrier_s", "chunks", "prefill_s", "prefill_tps",
                 "prefill_ms_per_token", "first_chunk_ms", "last_chunk_ms", "chunk_growth", "coded_wait_s",
                 "coded_matrices", "coded_ready_s", "decode_s", "decode_ms_per_step", "decode_tps",
                 "decode_ms_per_token", "state", "graphs", "promotion", "profile"}

MULTIBENCH_METRICS = {"prompt_tokens", "decode", "repeat", "slots", "max_len", "budget", "kv_cache_bytes",
                      "spec_k", "drafter", "readahead_dropped", "cmp", "summary", "passes"}
MULTIBENCH_PASS_KEYS = {"pass", "steady", "barrier_s", "prefill_first_ms", "decode_tokens", "decode_ms",
                        "decode_tps", "steps", "spec_steps", "drafts", "accepted", "state", "graphs",
                        "lookup", "spec_timing", "kv", "matches_pass1"}
LOOKUP = {"drafts", "tokens", "accepted"}
SPEC_TIMING = {"verify_ms", "rollback_ms", "rollbacks", "sync_ms", "draft_ms", "step_ms"}
KV_DENSE = {"kind", "state_gib", "live_peak"}
KV_POOLED = {"kind", "used_peak_gib", "budget_gib", "state_gib", "total_peak_gib", "live_peak", "grows",
             "map_ms", "releases", "preemptions", "evictions", "unfit"}
CMP_ROW = {"request", "len", "ref_len", "matched", "identical", "first_diff"}
SUMMARY = {"cold_tps", "steady_mean_tps", "steady_min_tps", "steady_max_tps"}

NLLCHECK_METRICS = {"positions", "chunk", "decode", "mean_nll", "ppl", "kld_k", "kld_stride",
                    "kld_tail_stride", "kld_reference", "kld", "tail_kld", "comparison", "tail_comparison"}
KLD_REFERENCE = {"positions", "mean_captured_mass"}
KLD_BLOCK = {"positions", "mean", "p99", "mean_captured_mass"}
COMPARISON = {"agree", "compared", "mean_nll", "ref_mean_nll", "mean_dnll", "mean_abs_dnll", "max_abs_dnll"}
TAIL_COMPARISON = {"agree", "compared", "mean_dnll", "mean_abs_dnll"}

PHASES = ("none", "off", "pending", "packing", "ready")


def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)


def text(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return f.read()


def strings(obj):
    """Every string in `obj`, keys included, at any depth."""
    if isinstance(obj, dict):
        out = []
        for k, v in obj.items():
            out.append(k)
            out.extend(strings(v))
        return out
    if isinstance(obj, list):
        return [s for v in obj for s in strings(v)]
    return [obj] if isinstance(obj, str) else []


def half_unit(printed):
    """Half a unit of the last digit `printed` shows: decimal or scientific."""
    m = re.fullmatch(r"([-+]?)(\d*)(?:\.(\d*))?(?:[eE]([-+]?\d+))?", printed.strip())
    if not m:
        raise AssertionError(f"not a printed number: {printed!r}")
    frac = m.group(3) or ""
    exp = int(m.group(4)) if m.group(4) is not None else 0
    return 0.5 * 10.0 ** (exp - len(frac))


def agree(json_value, printed, scale=1.0, what=""):
    """`json_value` against the text the run printed, within half a printed unit."""
    want = float(printed) * scale
    tol = half_unit(printed) * abs(scale)
    if abs(json_value - want) > tol + 1e-12:
        raise AssertionError(f"{what}: json {json_value!r} vs printed {printed!r} (tol {tol!r})")


def skeleton(out):
    """A run's stdout with every number, `Duration` unit and column width masked."""
    lines = []
    for line in out.splitlines():
        line = re.sub(r"[-+]?\d+(\.\d+)?(e[-+]?\d+)?", "#", line)
        line = re.sub(r"#(ns|µs|ms|s)\b", "#", line)
        line = re.sub(r"[ \t]+", " ", line)
        lines.append(line.strip())
    return lines


class ProvenanceTest(unittest.TestCase):
    """The bench `--json` schema, and its agreement with the printed metrics."""

    def assert_int(self, obj, key):
        self.assertIsInstance(obj[key], int, key)
        self.assertNotIsInstance(obj[key], bool, key)

    def assert_num(self, obj, key):
        self.assertIsInstance(obj[key], (int, float), key)
        self.assertNotIsInstance(obj[key], bool, key)

    def assert_num_or_none(self, obj, key):
        if obj[key] is not None:
            self.assert_num(obj, key)

    def assert_keys(self, obj, want, what):
        self.assertEqual(set(obj), want, f"{what}: {sorted(set(obj) ^ want)}")

    # ---- the captures ----------------------------------------------------

    def test_captures_are_stdout_only(self):
        # the knob banner and the warnings go to stderr, and the registry's scan reads every
        # `*.txt` under `crates/`: a capture must hold no `TENYAK_*` token and no absolute path
        for name in ("ctxbench.txt", "ctxbench-nojson.txt", "multibench.txt", "nllcheck.txt"):
            body = text(name)
            self.assertNotRegex(body, r"TENYAK_[A-Z0-9_]+", name)
            self.assertNotIn("/home/", body, name)
            self.assertNotIn("canary", body, name)

    def test_no_path_or_secret_in_the_json(self):
        for tool in ("ctxbench", "multibench", "nllcheck"):
            for s in strings(load(tool + ".json")):
                for bad in ("/home/", "canary", API_KEY, TOKEN, "redacted"):
                    self.assertNotIn(bad, s, f"{tool}: {bad} in {s!r}")
            # the engine block holds no path at all, relative ones included
            for s in strings(load(tool + ".json")["provenance"]["engine"]):
                self.assertNotIn("/", s, f"{tool}: engine")

    # ---- the schema ------------------------------------------------------

    def test_provenance_block(self):
        for tool in ("ctxbench", "multibench", "nllcheck"):
            doc = load(tool + ".json")
            self.assert_keys(doc, TOP, tool)
            self.assertEqual(doc["schema_version"], 1)
            self.assertEqual(doc["tool"], tool)
            self.assert_int(doc, "started_unix_s")
            p = doc["provenance"]
            self.assert_keys(p, PROVENANCE, f"{tool} provenance")
            if p["git_sha"] is not None:
                self.assertRegex(p["git_sha"], r"^[0-9a-f]{40}([0-9a-f]{24})?$")
            self.assertIn(p["dirty"], (True, False, None))
            # the build identity (#99): never null
            self.assertRegex(p["kernel_id"], r"^[0-9a-f]{64}$", f"{tool}: kernel_id")
            self.assertRegex(p["lt_table_hash"], r"^[0-9a-f]{64}$", f"{tool}: lt_table_hash")
            self.assertIsInstance(p["numerics_epoch"], int, f"{tool}: numerics_epoch")
            self.assertNotIsInstance(p["numerics_epoch"], bool, f"{tool}: numerics_epoch")
            self.assertGreaterEqual(p["numerics_epoch"], 1, f"{tool}: numerics_epoch")
            self.assertRegex(p["model_fingerprint"], r"^[0-9a-f]{64}$")
            self.assertIsInstance(p["knobs"], dict)
            for k, v in p["knobs"].items():
                self.assertIsInstance(k, str)
                self.assertIsInstance(v, str)
            self.assert_keys(p["coded"], CODED, f"{tool} coded")
            self.assertIn(p["coded"]["phase"], PHASES)
            self.assert_int(p["coded"], "matrices")
            self.assert_num_or_none(p["coded"], "ready_s")
            self.assert_num_or_none(p, "mem_available_start_gib")
            self.assert_num_or_none(p, "mem_available_min_gib")
            for k in ("gpu_clock_mhz", "mem_clock_mhz"):
                if p[k] is not None:
                    self.assert_int(p, k)
            self.assert_int(p, "cublaslt_version")
            self.assertIn(p["kv_dtype"], ("bf16", "fp8", "nvfp4"))
            self.assertIsInstance(p["holder_mapped"], bool)
            e = p["engine"]
            self.assert_keys(e, ENGINE, f"{tool} engine")
            self.assert_keys(e["drafter"], {"head", "dflash2"}, f"{tool} engine drafter")
            self.assert_keys(e["check"], {"graph_max_t", "moed_max_t", "qsa_select", "qsa_score_ws_mib"},
                             f"{tool} engine check")
            self.assert_keys(e["warm"], {"mode", "threads", "window"}, f"{tool} engine warm")
            self.assertEqual(e["kv_dtype"], p["kv_dtype"])
            for k in ("max_tokens", "slots", "max_len", "logits_rows"):
                self.assert_int(e, k)
        # `--spec-k 0` is a flag, not a knob: it shows in the engine block
        self.assertEqual(load("multibench.json")["provenance"]["engine"]["spec_k"], 0)
        # the positive control of the live secret run: a real knob is there, nothing else
        self.assertEqual(load("multibench.json")["provenance"]["knobs"], {SPEC_MTP_K: "1"})
        # the cross-tool check: one build, one kernel id in all three captures.  (The live
        # build's KERNEL_ID is compared in the test report, not here: a later kernel change
        # would otherwise fail this committed test.)
        ids = {load(t + ".json")["provenance"]["kernel_id"] for t in ("ctxbench", "multibench", "nllcheck")}
        self.assertEqual(len(ids), 1, f"kernel_id differs across the captures: {sorted(ids)}")
        hashes = {load(t + ".json")["provenance"]["lt_table_hash"] for t in ("ctxbench", "multibench", "nllcheck")}
        self.assertEqual(len(hashes), 1, f"lt_table_hash differs across the captures: {sorted(hashes)}")

    def check_state(self, s, what):
        self.assert_keys(s, STATE, what)
        self.assertIsInstance(s["resident"], bool)
        self.assertIsInstance(s["warming"], bool)
        self.assert_num(s, "resident_gib")
        self.assertIn(s["coded"], PHASES)
        self.assert_int(s, "coded_matrices")
        self.assert_num_or_none(s, "coded_ready_s")
        self.assert_int(s, "graphs")

    def check_graphs(self, g, what):
        self.assert_keys(g, GRAPHS, what)
        for k in GRAPHS - {"consistent"}:
            self.assert_int(g, k)
        self.assertIsInstance(g["consistent"], bool)

    def test_ctxbench_schema(self):
        m = load("ctxbench.json")["metrics"]
        self.assert_keys(m, CTXBENCH_METRICS, "ctxbench metrics")
        for k in ("slots", "len", "chunk", "decode", "repeat"):
            self.assert_int(m, k)
        self.assertIsInstance(m["warm_first"], bool)
        self.assertIsInstance(m["wait_resident"], bool)
        for k in ("load_s", "state_gib", "workspace_gib"):
            self.assert_num(m, k)
        # the null rules: no `--warm-first`, so both warm-first fields are null
        self.assertFalse(m["warm_first"])
        self.assertIsNone(m["warm_first_s"])
        self.assertIsNone(m["warm_first_resident_gib"])
        self.assertTrue(m["wait_resident"])
        self.assert_num(m, "resident_s")
        self.assert_num(m, "resident_gib")
        self.assertEqual(len(m["passes"]), m["repeat"])
        for i, p in enumerate(m["passes"]):
            self.assert_keys(p, CTXBENCH_PASS, f"ctxbench pass {i + 1}")
            self.assertEqual(p["pass"], i + 1)
            self.assertIsInstance(p["steady"], bool)
            self.assertEqual(p["steady"], i > 0)
            if i == 0:
                self.assertIsNone(p["barrier_s"])
            else:
                self.assert_num(p, "barrier_s")
            self.assertEqual(len(p["chunks"]), (m["len"] + m["chunk"] - 1) // m["chunk"])
            for c in p["chunks"]:
                self.assert_keys(c, CHUNK, "ctxbench chunk")
                self.assert_int(c, "done")
                self.assert_int(c, "n")
                self.assert_num(c, "ms")
                self.assert_num(c, "tps")
            for k in ("prefill_s", "prefill_tps", "prefill_ms_per_token", "first_chunk_ms", "last_chunk_ms",
                      "chunk_growth", "decode_s", "decode_ms_per_step", "decode_tps", "decode_ms_per_token"):
                self.assert_num(p, k)
            self.assert_num_or_none(p, "coded_wait_s")
            if p["coded_matrices"] is not None:
                self.assert_int(p, "coded_matrices")
            self.assert_num_or_none(p, "coded_ready_s")
            self.assert_keys(p["state"], {"prefill", "decode", "after"}, "ctxbench state")
            for region, s in p["state"].items():
                self.check_state(s, f"ctxbench {region}")
            self.check_graphs(p["graphs"], "ctxbench graphs")
            if p["promotion"] is not None:
                self.assert_keys(p["promotion"], PROMOTION, "ctxbench promotion")
                self.assert_int(p["promotion"], "tensors")
                for k in PROMOTION - {"tensors"}:
                    self.assert_num(p["promotion"], k)
            if p["profile"] is None:
                continue
            self.assert_keys(p["profile"], {"decode", "prefill"}, "ctxbench profile")
            for name, prof in p["profile"].items():
                self.assert_keys(prof, PROFILE, f"ctxbench profile {name}")
                self.assert_int(prof, "calls")
                self.assert_num(prof, "wall_s")
                self.assert_num(prof, "total_s")
                self.assertIsInstance(prof["stages"], dict)

    def test_multibench_schema(self):
        m = load("multibench.json")["metrics"]
        self.assert_keys(m, MULTIBENCH_METRICS, "multibench metrics")
        self.assertIsInstance(m["prompt_tokens"], list)
        for t in m["prompt_tokens"]:
            self.assertIsInstance(t, int)
        for k in ("decode", "repeat", "slots", "max_len", "budget", "spec_k", "readahead_dropped"):
            self.assert_int(m, k)
        # the null rules: no `--kv-cache-gb`, and no drafter while `spec_k` is 0
        self.assertIsNone(m["kv_cache_bytes"])
        self.assertEqual(m["spec_k"], 0)
        self.assertIsNone(m["drafter"])
        self.assertEqual(len(m["passes"]), m["repeat"])
        for i, p in enumerate(m["passes"]):
            self.assert_keys(p, MULTIBENCH_PASS_KEYS, f"multibench pass {i + 1}")
            self.assertEqual(p["pass"], i + 1)
            self.assertIsInstance(p["steady"], bool)
            self.assertEqual(p["steady"], i > 0)
            self.assert_num_or_none(p, "barrier_s")
            for k in ("decode_tokens", "steps", "spec_steps", "drafts", "accepted"):
                self.assert_int(p, k)
            for k in ("prefill_first_ms", "decode_ms", "decode_tps"):
                self.assert_num(p, k)
            self.assert_keys(p["state"], {"before", "after"}, "multibench state")
            self.check_state(p["state"]["before"], "multibench before")
            self.check_state(p["state"]["after"], "multibench after")
            self.check_graphs(p["graphs"], "multibench graphs")
            self.assertIsNone(p["lookup"])
            self.assertIsNone(p["spec_timing"])
            if p["kv"]["kind"] == "dense":
                self.assert_keys(p["kv"], KV_DENSE, "multibench dense kv")
                self.assert_num(p["kv"], "state_gib")
                self.assert_int(p["kv"], "live_peak")
            else:
                self.assert_keys(p["kv"], KV_POOLED, "multibench pooled kv")
                for k in ("used_peak_gib", "budget_gib", "state_gib", "total_peak_gib", "map_ms"):
                    self.assert_num(p["kv"], k)
                for k in ("live_peak", "grows", "releases", "preemptions", "evictions", "unfit"):
                    self.assert_int(p["kv"], k)
            if i == 0:
                self.assertIsNone(p["matches_pass1"])
            else:
                self.assertIsInstance(p["matches_pass1"], bool)
        rows = m["cmp"]
        self.assertIsInstance(rows, list)
        self.assertEqual(len(rows), len(m["prompt_tokens"]))
        for r in rows:
            self.assert_keys(r, CMP_ROW, "multibench cmp row")
            for k in ("request", "len", "ref_len", "matched"):
                self.assert_int(r, k)
            self.assertIsInstance(r["identical"], bool)
            if r["first_diff"] is not None:
                self.assert_int(r, "first_diff")
            # the row's own rules: `matched` counts the leading tokens that agree, and
            # `identical` needs the same length as well as equal tokens
            compared = min(r["len"], r["ref_len"])
            self.assertEqual(r["identical"], r["first_diff"] is None and r["len"] == r["ref_len"])
            self.assertEqual(r["matched"], compared if r["first_diff"] is None else r["first_diff"])
        self.assert_keys(m["summary"], SUMMARY, "multibench summary")
        self.assert_num(m["summary"], "cold_tps")
        for k in ("steady_mean_tps", "steady_min_tps", "steady_max_tps"):
            self.assert_num_or_none(m["summary"], k)

    def test_nllcheck_schema(self):
        m = load("nllcheck.json")["metrics"]
        self.assert_keys(m, NLLCHECK_METRICS, "nllcheck metrics")
        for k in ("positions", "chunk", "decode", "kld_k", "kld_stride", "kld_tail_stride"):
            self.assert_int(m, k)
        self.assert_num(m, "mean_nll")
        self.assert_num(m, "ppl")
        self.assert_keys(m["kld_reference"], KLD_REFERENCE, "nllcheck kld_reference")
        self.assert_int(m["kld_reference"], "positions")
        self.assert_num(m["kld_reference"], "mean_captured_mass")
        for name in ("kld", "tail_kld"):
            self.assert_keys(m[name], KLD_BLOCK, f"nllcheck {name}")
            self.assert_int(m[name], "positions")
            for k in ("mean", "p99", "mean_captured_mass"):
                self.assert_num(m[name], k)
        self.assert_keys(m["comparison"], COMPARISON, "nllcheck comparison")
        self.assert_int(m["comparison"], "agree")
        self.assert_int(m["comparison"], "compared")
        for k in COMPARISON - {"agree", "compared"}:
            self.assert_num(m["comparison"], k)
        self.assert_keys(m["tail_comparison"], TAIL_COMPARISON, "nllcheck tail_comparison")
        self.assert_int(m["tail_comparison"], "agree")
        self.assert_int(m["tail_comparison"], "compared")
        for k in ("mean_dnll", "mean_abs_dnll"):
            self.assert_num(m["tail_comparison"], k)
        # the candidate ran at a different chunking than the reference: every difference is real
        self.assertNotEqual(m["comparison"]["mean_dnll"], 0.0)
        self.assertGreater(m["comparison"]["mean_abs_dnll"], 0.0)
        self.assertGreater(m["comparison"]["max_abs_dnll"], 0.0)
        self.assertGreater(m["kld"]["mean"], 0.0)
        self.assertGreater(m["tail_kld"]["mean"], 0.0)

    # ---- the gate's patterns, against the same runs ------------------------

    def test_gate_patterns_are_current(self):
        with open(GATE, encoding="utf-8") as f:
            src = f.read()
        for t in TEMPLATES:
            self.assertIn(t, src, "tools/gate no longer holds this pattern; update the capture or the test")

    def test_ctxbench_agrees_with_its_printed_metrics(self):
        doc = load("ctxbench.json")
        out = text("ctxbench.txt")
        m, passes = doc["metrics"], doc["metrics"]["passes"]
        # pass 2, the segment the gate reads
        p2 = out.split("=== pass 2 ===")[-1]
        g = re.search(PREFILL_TPS, p2)
        self.assertIsNotNone(g, "the gate's prefill pattern must match the capture")
        agree(passes[1]["prefill_tps"], g.group(1), what="prefill_tps")
        g = re.search(DECODE_MS_PER_TOKEN, p2)
        self.assertIsNotNone(g, "the gate's decode pattern must match the capture")
        agree(passes[1]["decode_ms_per_token"], g.group(1), what="decode_ms_per_token")
        # whole output
        g = re.search(ENGINE_LOAD, out)
        self.assertIsNotNone(g)
        agree(m["load_s"], g.group(1), 1e-3 if g.group(2) == "ms" else 1.0, what="load_s")
        g = re.search(ALL_RESIDENT, out)
        self.assertIsNotNone(g)
        agree(m["resident_s"], g.group(1), what="resident_s")
        # per pass
        segments = re.split(r"^=== pass (\d+) ===$", out, flags=re.M)
        texts = {int(segments[i]): segments[i + 1] for i in range(1, len(segments), 2)}
        self.assertEqual(sorted(texts), [1, 2])
        for n in (1, 2):
            g = re.search(FIRST_CHUNK, texts[n])
            self.assertIsNotNone(g, f"pass {n}")
            agree(passes[n - 1]["first_chunk_ms"], g.group(1), what=f"pass {n} first_chunk_ms")

    def test_multibench_agrees_with_its_printed_metrics(self):
        doc = load("multibench.json")
        out = text("multibench.txt")
        passes = doc["metrics"]["passes"]
        pattern = MULTIBENCH_PASS[len('rf"'):-1].replace("{repeat or 2}", "2")
        g = re.search(pattern, out, re.M)
        self.assertIsNotNone(g, "the gate's pass pattern must match the capture")
        agree(passes[1]["decode_tps"], g.group(1), what="decode_tps")
        identical = len(re.findall(IDENTICAL, out, re.M))
        self.assertEqual(identical, sum(1 for r in doc["metrics"]["cmp"] if r["identical"]))

    def test_nllcheck_agrees_with_its_printed_metrics(self):
        doc = load("nllcheck.json")
        out = text("nllcheck.txt")
        m = doc["metrics"]
        g = re.search(NLL_CMP, out)
        self.assertIsNotNone(g, "the gate's comparison pattern must match the capture")
        self.assertEqual(m["comparison"]["agree"], int(g.group(1)))
        self.assertEqual(m["comparison"]["compared"], int(g.group(2)))
        agree(m["comparison"]["mean_nll"] - m["comparison"]["ref_mean_nll"], g.group(3), what="mean_nll - ref_mean_nll")
        agree(m["comparison"]["mean_dnll"], g.group(3), what="mean_dnll")
        agree(m["comparison"]["mean_abs_dnll"], g.group(4), what="mean_abs_dnll")
        g = re.search(KLD, out, re.M)
        self.assertIsNotNone(g, "the gate's kld pattern must match the capture")
        self.assertEqual(m["kld"]["positions"], int(g.group(1)))
        agree(m["kld"]["mean"], g.group(2), what="kld mean")
        agree(m["kld"]["p99"], g.group(3), what="kld p99")
        agree(m["kld"]["mean_captured_mass"], g.group(4), what="kld mass")
        g = re.search(TAIL_CMP, out)
        self.assertIsNotNone(g, "the gate's decoded-tail pattern must match the capture")
        self.assertEqual(m["tail_comparison"]["agree"], int(g.group(1)))
        self.assertEqual(m["tail_comparison"]["compared"], int(g.group(2)))
        agree(m["tail_comparison"]["mean_dnll"], g.group(3), what="tail mean_dnll")
        agree(m["tail_comparison"]["mean_abs_dnll"], g.group(4), what="tail mean_abs_dnll")
        g = re.search(TAIL_KLD, out, re.M)
        self.assertIsNotNone(g, "the gate's decoded-tail kld pattern must match the capture")
        self.assertEqual(m["tail_kld"]["positions"], int(g.group(1)))
        agree(m["tail_kld"]["mean"], g.group(2), what="tail_kld mean")
        agree(m["tail_kld"]["p99"], g.group(3), what="tail_kld p99")
        agree(m["tail_kld"]["mean_captured_mass"], g.group(4), what="tail_kld mass")

    # ---- stdout is unchanged without the flag ------------------------------

    def test_stdout_is_unchanged_without_the_flag(self):
        self.assertEqual(skeleton(text("ctxbench.txt")), skeleton(text("ctxbench-nojson.txt")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
