#!/usr/bin/env python3
"""Unit tests for tools/maxctx (issue #114).  No GPU, no real checkpoint."""

import importlib.machinery
import importlib.util
import io
import json
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout

ROOT = pathlib.Path(__file__).resolve().parent.parent
MAXCTX_PATH = ROOT / "tools" / "maxctx"
loader = importlib.machinery.SourceFileLoader("maxctx", str(MAXCTX_PATH))
spec = importlib.util.spec_from_loader("maxctx", loader)
maxctx = importlib.util.module_from_spec(spec)
loader.exec_module(maxctx)

GIB = 1 << 30
MIB = 1 << 20

FAKE_SERVER = r'''#!/usr/bin/env python3
import json, os, re, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

addr = "127.0.0.1:0"
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "--listen" and i + 1 < len(args):
        addr = args[i + 1]
host, port = addr.rsplit(":", 1)
lock = threading.Lock()
sent_after_chat = False

def emit(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a):
        pass
    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        if self.path == "/health":
            self._json({"ok": True})
        else:
            self._json({"error": "not found"}, 404)
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n) or b"{}")
        msgs = body.get("messages") or []
        text = " ".join(str(m.get("content", "")) for m in msgs)
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            obj = {"choices": [{"delta": {"content": "x"}, "finish_reason": None}]}
            self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
            self.wfile.flush()
            time.sleep(0.05)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            maybe_emit_warm()
            return
        m = re.search(r"What is (\d+) \* 23", text)
        ans = str(int(m.group(1)) * 23) if m else "ok"
        resp = {
            "choices": [{"message": {"content": ans}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 17, "completion_tokens": 1},
        }
        self._json(resp)
        maybe_emit_warm()

def maybe_emit_warm():
    global sent_after_chat
    with lock:
        if sent_after_chat:
            return
        sent_after_chat = True
    state = os.environ.get("FAKE_WARM_STATE")
    if state:
        emit(f"[memory] warm_done resident_bytes=4242 state={state}")
    slab = os.environ.get("FAKE_SLAB")
    if slab:
        since = os.environ.get("FAKE_SLAB_SINCE_MS", "0")
        emit(f"[memory] coded_slab_bytes={slab} since_ms={since}")

srv = ThreadingHTTPServer((host, int(port)), H)
emit("listening on http://" + addr + " as model \"fake\"")
if os.environ.get("FAKE_NO_REQUIRED") != "1":
    emit(f"[memory] required_peak_bytes={os.environ.get('FAKE_REQUIRED', '1000')}")
emit(f"[memory] effective_peak_bytes={os.environ.get('FAKE_EFFECTIVE', '1200')}")
srv.serve_forever()
'''


def write_fake_server(dirpath):
    p = pathlib.Path(dirpath) / "fake_serve.py"
    p.write_text(FAKE_SERVER)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


def run_fake(env_overrides=None, mode="boot", model_name="qwen4-fake", extra_args=None, **kw):
    old_env = {}
    updates = {"FAKE_WARM_STATE": "resident", "FAKE_SLAB": "0", "FAKE_REQUIRED": "1000", "FAKE_EFFECTIVE": "1200"}
    updates.update(env_overrides or {})
    for k, v in updates.items():
        old_env[k] = os.environ.get(k)
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = str(v)
    old = {
        "WARM_TIMEOUT_S": maxctx.WARM_TIMEOUT_S,
        "WARM_PROBE_INTERVAL_S": maxctx.WARM_PROBE_INTERVAL_S,
        "SETTLE_MIN_S": maxctx.SETTLE_MIN_S,
        "SETTLE_MAX_DRIFT": maxctx.SETTLE_MAX_DRIFT,
        "LOG_POLL_S": maxctx.LOG_POLL_S,
    }
    maxctx.WARM_TIMEOUT_S = kw.get("warm_timeout", 0.35)
    maxctx.WARM_PROBE_INTERVAL_S = 0.05
    maxctx.SETTLE_MIN_S = 0.02
    maxctx.SETTLE_MAX_DRIFT = 100 * GIB
    maxctx.LOG_POLL_S = 0.02
    tmp = tempfile.mkdtemp(prefix="maxctx-test-")
    model_dir = pathlib.Path(tmp) / model_name
    model_dir.mkdir()
    out = pathlib.Path(tmp) / "out"
    args = maxctx.build_run_parser().parse_args([
        "--model", str(model_dir),
        "--kv-cache-dtype", "bf16",
        "--max-len", "256",
        "--mode", mode,
        "--slots", "4",
        "--sample-s", "0.01",
        "--kill-gib", "1",
        "--floor-gib", "1",
        "--min-start-gib", "1",
        "--out", str(out),
    ] + list(extra_args or []))
    args.server_args = []
    try:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = maxctx.run_cmd(args, server_bin=write_fake_server(tmp))
    finally:
        for k, v in old.items():
            setattr(maxctx, k, v)
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").is_file() else None
    return rc, summary, buf.getvalue(), tmp


class TestParsing(unittest.TestCase):
    def test_log_and_slab_parsing(self):
        lines = [
            (10.0, "[memory] warm_done resident_bytes=1234 state=resident"),
            (10.1, "[memory] coded_slab_bytes=5000 since_ms=400"),
            (10.2, "[memory] required_peak_bytes=777"),
            (10.3, "[memory] effective_peak_bytes=888"),
        ]
        wd = maxctx.find_warm_done(lines)
        self.assertEqual(wd["state"], "resident")
        self.assertEqual(wd["resident_bytes"], 1234)
        slab = maxctx.find_coded_slab(lines)
        self.assertEqual(slab["bytes"], 5000)
        self.assertEqual(slab["since_ms"], 400)
        self.assertEqual(maxctx.find_int(lines, maxctx.REQ_RE), 777)
        self.assertEqual(maxctx.find_int(lines, maxctx.EFF_RE), 888)
        for state in ("resident", "halted", "no_warmer"):
            w = maxctx.find_warm_done([(1.0, f"[memory] warm_done resident_bytes=9 state={state}")])
            self.assertEqual(w["state"], state)
        self.assertIsNone(maxctx.find_warm_done([(1.0, "[memory] other")]))
        self.assertIsNone(maxctx.find_coded_slab([(1.0, "[memory] other")]))
        # slab at minimum: arrival 10.1, since 400 ms => allocated at 9.7; 0.2 s poll
        self.assertEqual(maxctx.slab_at_minimum(9.5, slab, poll_s=0.2), 5000)
        self.assertEqual(maxctx.slab_at_minimum(9.49, slab, poll_s=0.2), 0)
        self.assertEqual(maxctx.slab_at_minimum(10.0, None), 0)

    def test_ledger_parsing_stage_and_signed_bytes(self):
        lines = [
            (1.0, "[memledger] stage=steady component=slack/qwen4 state bytes=-496640 source=driver"),
            (1.1, "[memledger] stage=steady component=plan_total bytes=1234 source=plan"),
            (1.2, "[memledger] stage=shutdown component=unattributed bytes=-7 source=derived"),
            (1.3, "[memledger] component=old bytes=1 source=plan"),
        ]
        rows = maxctx.parse_ledger(lines)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["stage"], "steady")
        self.assertEqual(rows[0]["component"], "slack/qwen4 state")
        self.assertEqual(rows[0]["bytes"], -496640)
        self.assertEqual(rows[0]["source"], "driver")
        self.assertEqual(rows[1]["bytes"], 1234)
        self.assertEqual(rows[2]["stage"], "shutdown")
        self.assertEqual(rows[2]["bytes"], -7)

    def test_coding_parsing(self):
        q = maxctx.parse_coding([(1.0, "[coded] 12/20 matrices coded (hc 3/4), slab 1.0 GiB")])
        self.assertEqual(q["coding"], "dense+hc")
        self.assertFalse(q["pack_unreliable"])
        q = maxctx.parse_coding([(1.0, "[coded] 12/20 matrices coded, slab 1.0 GiB")])
        self.assertEqual(q["coding"], "dense")
        q = maxctx.parse_coding([(1.0, "[coded] 0/20 matrices coded")])
        self.assertEqual(q["coding"], "raw")
        self.assertTrue(q["pack_unreliable"])
        q = maxctx.parse_coding([(1.0, "[coded] off: some failure")])
        self.assertEqual(q["coding"], "raw")
        self.assertTrue(q["pack_unreliable"])
        q = maxctx.parse_coding([(1.0, "[coded] off for this run: requested=dense")])
        self.assertEqual(q["coding"], "raw")
        self.assertFalse(q["pack_unreliable"])
        inkling = maxctx.parse_coding([(1.0, "[coded] 5/5 matrices coded")])
        self.assertEqual(inkling["coding"], "dense")


class TestWarm(unittest.TestCase):
    def test_qwen_no_warmer_ends_without_slab(self):
        rc, s, _out, tmp = run_fake({"FAKE_WARM_STATE": "no_warmer", "FAKE_SLAB": None})
        self.assertEqual(rc, 0)
        self.assertEqual(s["warm_state"], "no_warmer")
        self.assertIsNone(s["abort"])
        self.assertEqual(s["slab_at_min_bytes"], 0)
        self.assertEqual(s["slab_bytes"], 0)

    def test_qwen_halted_ends_without_slab(self):
        rc, s, _out, tmp = run_fake({"FAKE_WARM_STATE": "halted", "FAKE_SLAB": None})
        self.assertEqual(rc, 0)
        self.assertEqual(s["warm_state"], "halted")
        self.assertIsNone(s["abort"])
        self.assertEqual(s["slab_at_min_bytes"], 0)

    def test_qwen_resident_without_slab_times_out(self):
        rc, s, _out, tmp = run_fake({"FAKE_WARM_STATE": "resident", "FAKE_SLAB": None})
        self.assertEqual(rc, 1)
        self.assertEqual(s["abort"], "warm_timeout")

    def test_qwen_resident_with_slab_completes(self):
        rc, s, _out, tmp = run_fake({"FAKE_WARM_STATE": "resident", "FAKE_SLAB": "2048"})
        self.assertEqual(rc, 0)
        self.assertEqual(s["warm_state"], "resident")
        self.assertEqual(s["slab_bytes"], 2048)
        self.assertIsNone(s["abort"])

    def test_inkling_resident_waits_for_coding(self):
        rc, s, _out, _tmp = run_fake(
            {"FAKE_WARM_STATE": "resident", "FAKE_SLAB": None}, model_name="inkling-fake"
        )
        self.assertEqual(rc, 1)
        self.assertEqual(s["abort"], "warm_timeout")

    def test_inkling_resident_with_slab_completes(self):
        rc, s, _out, _tmp = run_fake(
            {"FAKE_WARM_STATE": "resident", "FAKE_SLAB": "2048"}, model_name="inkling-fake"
        )
        self.assertEqual(rc, 0)
        self.assertIsNone(s["abort"])
        self.assertEqual(s["slab_bytes"], 2048)

    def test_explicit_coded_off_settles(self):
        self.assertTrue(maxctx.coding_settled([(1.0, "[coded] off for this run: requested=dense")]))

    def test_fake_warm_timeout_is_reported(self):
        maxctx.WARM_TIMEOUT_S = 0.001
        try:
            rc, s, _out, tmp = run_fake({"FAKE_WARM_STATE": None, "FAKE_SLAB": None}, warm_timeout=0.25)
        finally:
            pass
        self.assertEqual(rc, 1)
        self.assertEqual(s["abort"], "warm_timeout")


class TestRunBoundaries(unittest.TestCase):
    def test_start_low_returns_3_without_output_dir(self):
        tmp = tempfile.mkdtemp(prefix="maxctx-low-")
        out = pathlib.Path(tmp) / "never"
        args = maxctx.build_run_parser().parse_args([
            "--model", str(pathlib.Path(tmp) / "qwen4-fake"),
            "--kv-cache-dtype", "bf16", "--max-len", "256",
            "--min-start-gib", "100000", "--out", str(out),
        ])
        args.server_args = []
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = maxctx.run_cmd(args)
        self.assertEqual(rc, 3)
        self.assertIn("MAXCTX: START_LOW start=", buf.getvalue())
        self.assertFalse(out.exists())
        self.assertTrue(maxctx.start_is_low(10 * GIB, 11))
        self.assertFalse(maxctx.start_is_low(11 * GIB, 11))

    def test_kill_boundaries(self):
        self.assertTrue(maxctx.kill_exceeded(5 * GIB, 6.0))
        self.assertFalse(maxctx.kill_exceeded(6 * GIB, 6.0))
        rc, s, _out, tmp = run_fake({}, extra_args=["--kill-gib", "100000"])
        self.assertEqual(rc, 1)
        self.assertIn("sample below", s["abort"])

    def test_missing_required_peak_fails(self):
        rc, s, _out, tmp = run_fake({"FAKE_NO_REQUIRED": "1", "FAKE_SLAB": None})
        self.assertEqual(rc, 1)
        self.assertIsNone(s["required_peak_bytes"])
        self.assertFalse(s["recommended"])
        lines = [(0.0, "[memory] effective_peak_bytes=1")]
        self.assertIsNone(maxctx.find_int(lines, maxctx.REQ_RE))

    def test_r_boot_and_phase_and_percentile(self):
        self.assertEqual(maxctx.r_boot(100, 30, 10, 40), 20)
        ph = maxctx.PhaseTracker()
        ph.enter("boot", 1.0)
        ph.enter("warm", 2.0)
        ph.enter("long", 5.0)
        self.assertEqual(ph.phase_at(0.5), "boot")
        self.assertEqual(ph.phase_at(1.0), "boot")
        self.assertEqual(ph.phase_at(2.0), "warm")
        self.assertEqual(ph.phase_at(6.0), "long")
        self.assertEqual(maxctx.percentile([], 50), None)
        self.assertEqual(maxctx.percentile([4.0], 99), 4.0)
        self.assertAlmostEqual(maxctx.percentile([1, 2, 3, 4], 50), 2.5)
        self.assertAlmostEqual(maxctx.percentile([1, 2, 3, 4], 99), 3.97)


class TestCorpusAndBisection(unittest.TestCase):
    def test_corpus_determinism(self):
        a = maxctx.build_corpus()
        b = maxctx.build_corpus()
        self.assertEqual(a["files"], 263)
        self.assertEqual(a["source_bytes"], 5798363)
        self.assertEqual(a["sha256"], b["sha256"])
        self.assertEqual(a["rendered_bytes"], b["rendered_bytes"])

    def test_bisection_against_fake_tokenizer(self):
        text = " ".join(f"w{i}" for i in range(5000))

        def fake_encode(texts):
            return [len(t.split()) for t in texts]

        t, n = maxctx.bisect_prefix(text, 1000, fake_encode, tol=0.01)
        self.assertGreaterEqual(n, 990)
        self.assertLessEqual(n, 1010)
        short, n2 = maxctx.bisect_prefix("one two", 1000, fake_encode)
        self.assertEqual(short, "one two")
        self.assertEqual(n2, 2)


class TestCalibrate(unittest.TestCase):
    def _summary(self, **kw):
        s = {
            "harness": "tools/maxctx",
            "model": "qwen4-35b-a3b",
            "coding": "dense+hc",
            "start_bytes": int(116 * GIB),
            "min_bytes": int(10 * GIB),
            "required_peak_bytes": int(102 * GIB),
            "slab_at_min_bytes": 3_670_016_000,
            "abort": None,
        }
        s.update(kw)
        return s

    def test_filters(self):
        cutoff = 1000.0
        s = self._summary()
        ok, why, rb = maxctx.calibration_check(s, "", 2000.0, cutoff)
        self.assertTrue(ok)
        self.assertEqual(rb, 116 * GIB - 10 * GIB - 3_670_016_000 - 102 * GIB)
        ok, _, _ = maxctx.calibration_check(self._summary(start_bytes=int(115.4 * GIB)), "", 2000.0, cutoff)
        self.assertFalse(ok)
        ok, _, _ = maxctx.calibration_check(self._summary(abort="sample below 8.0 GiB"), "", 2000.0, cutoff)
        self.assertFalse(ok)
        ok, _, _ = maxctx.calibration_check(self._summary(abort="Qwen preset lost dense coding"), "", 2000.0, cutoff)
        self.assertTrue(ok)
        ok, _, _ = maxctx.calibration_check(self._summary(), "[coded] off: boom", 2000.0, cutoff)
        self.assertFalse(ok)
        ok, _, _ = maxctx.calibration_check(self._summary(), "[coded] 0/12 matrices coded", 2000.0, cutoff)
        self.assertFalse(ok)
        old113 = {
            "model": "qwen4-35b-a3b-fp8", "coding": "dense+hc",
            "start_bytes": int(116 * GIB), "min_bytes": int(10 * GIB),
            "required_peak_bytes": int(102 * GIB), "abort": None,
        }
        ok, _, rb = maxctx.calibration_check(old113, "", 999.0, cutoff)
        self.assertFalse(ok)
        ok, _, rb = maxctx.calibration_check(old113, "", 1001.0, cutoff)
        self.assertTrue(ok)
        self.assertEqual(rb, 116 * GIB - 10 * GIB - maxctx.SLAB_HC - 102 * GIB)
        old113_raw = dict(old113, coding="raw")
        ok, _, rb = maxctx.calibration_check(old113_raw, "", 1001.0, cutoff)
        self.assertTrue(ok)
        self.assertEqual(rb, 116 * GIB - 10 * GIB - 0 - 102 * GIB)

    def test_reserve_rule(self):
        self.assertEqual(maxctx.derive_reserve([100]), maxctx.CALIBRATION_MIN_RESERVE)
        b = int(3.4375 * GIB)
        self.assertEqual(
            maxctx.derive_reserve([b - 10 * MIB]),
            maxctx.ceil_64mib(b - 10 * MIB) + 256 * MIB,
        )
        big = int(3.5 * GIB)
        want = maxctx.ceil_64mib(big) + 256 * MIB
        self.assertEqual(maxctx.derive_reserve([big]), want)
        self.assertEqual(maxctx.derive_reserve([3_540_713_800]), 3_825_205_248)

    def test_calibrate_cli_reads_dirs(self):
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="maxctx-cal-"))
        d = tmp / "run1"
        d.mkdir()
        s = self._summary(coding="dense", slab_at_min_bytes=0)
        (d / "summary.json").write_text(json.dumps(s))
        (d / "server.log").write_text("")
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = maxctx.calibrate_cmd(type("A", (), {"dirs": [str(d)]})())
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("COUNT", out)
        self.assertIn("reserve=", out)


if __name__ == "__main__":
    unittest.main(verbosity=1)
