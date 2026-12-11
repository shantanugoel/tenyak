#!/usr/bin/env python3
"""Reference-engine benchmark harness for tenyak-engine.

Runs llama.cpp (the only reference inference engine that installs on this box —
see README.md) on Qwen4-35B-A3B and reports the same quantities `docs/bench/qwen4-35b-a3b.md`
reports for the engine, so the two are directly comparable:

    TTFT, prefill tok/s, decode ms/token, peak GPU memory

Method, matching `docs/bench/qwen4-35b-a3b.md`:

* fixed prompt of a fixed token length (built by mkprompt.py, counted by
  llama.cpp's own tokenizer),
* fixed decode length,
* `-c` is set to `ctx + decode`, exactly as `ctxbench` allocates `len + decode`,
* `--repeat N` separate processes; the report is **pass 2**, never pass 1, so a
  cold page-cache load is never compared against a warm one,
* peak GPU memory sampled from `nvidia-smi` while the process runs.

Run it under the GPU lease:

    tools/gpu --exclusive python3 tools/refbench/refbench.py --ctx 16384 --decode 16

This harness does not touch the engine. It reports numbers; it does not judge
them.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

DEFAULT_BIN = ROOT / "tmp" / "llama.cpp" / "build-cuda" / "bin" / "llama-completion"
DEFAULT_MODEL = ROOT / "tmp" / "refbench" / "gguf" / "qwen4-35b-a3b-nople.gguf"
DEFAULT_SHARD = ROOT / "tmp" / "refbench" / "gguf" / "qwen4-35b-a3b-ple.gguf"

# llama_perf_context_print lines, e.g.
#   prompt eval time =   1234.56 ms /  16384 tokens (    0.08 ms per token, 13268.34 tokens per second)
RE_PROMPT = re.compile(
    r"prompt eval time\s*=\s*([\d.]+) ms\s*/\s*(\d+) tokens"
    r"(?:\s*\(\s*([\d.]+) ms per token,\s*([\d.]+) tokens per second\))?"
)
RE_EVAL = re.compile(
    r"eval time\s*=\s*([\d.]+) ms\s*/\s*(\d+) runs"
    r"(?:\s*\(\s*([\d.]+) ms per token,\s*([\d.]+) tokens per second\))?"
)
RE_LOAD = re.compile(r"load time\s*=\s*([\d.]+) ms")
RE_TOTAL = re.compile(r"total time\s*=\s*([\d.]+) ms")


class GpuMemSampler(threading.Thread):
    """Poll nvidia-smi for this process's used GPU memory; keep the maximum."""

    def __init__(self, pid: int, interval: float = 0.25) -> None:
        super().__init__(daemon=True)
        self.pid = pid
        self.interval = interval
        self.peak_mib = 0
        self._stop = threading.Event()

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=pid,used_memory",
                     "--format=csv,noheader,nounits"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10,
                ).stdout.decode()
                for line in out.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == self.pid:
                        self.peak_mib = max(self.peak_mib, int(float(parts[1])))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()


def parse_perf(stderr: str) -> dict:
    out: dict = {}
    m = RE_PROMPT.search(stderr)
    if m:
        out["prompt_eval_ms"] = float(m.group(1))
        out["prompt_tokens"] = int(m.group(2))
    m = RE_EVAL.search(stderr)
    if m:
        out["eval_ms"] = float(m.group(1))
        out["eval_runs"] = int(m.group(2))
    m = RE_LOAD.search(stderr)
    if m:
        out["load_ms"] = float(m.group(1))
    m = RE_TOTAL.search(stderr)
    if m:
        out["total_ms"] = float(m.group(1))
    if "prompt_eval_ms" in out and out.get("prompt_tokens"):
        out["prefill_tok_s"] = out["prompt_tokens"] / (out["prompt_eval_ms"] / 1000.0)
        out["prefill_ms_per_tok"] = out["prompt_eval_ms"] / out["prompt_tokens"]
    if "eval_ms" in out and out.get("eval_runs"):
        out["decode_ms_per_tok"] = out["eval_ms"] / out["eval_runs"]
        out["decode_tok_s"] = out["eval_runs"] / (out["eval_ms"] / 1000.0)
    if "load_ms" in out and "prompt_eval_ms" in out:
        out["ttft_ms"] = out["load_ms"] + out["prompt_eval_ms"]
    return out


def one_pass(cmd: list[str], log: Path, env: dict) -> dict:
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    sampler = GpuMemSampler(proc.pid)
    sampler.start()
    stdout, stderr = proc.communicate()
    sampler.stop()
    wall = time.time() - t0
    text = stderr.decode(errors="replace")
    log.write_text(text + "\n----- STDOUT -----\n" + stdout.decode(errors="replace"))
    res = parse_perf(text)
    res["returncode"] = proc.returncode
    res["wall_s"] = wall
    res["peak_gpu_mib"] = sampler.peak_mib
    res["log"] = str(log)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, required=True, help="prompt length in tokens")
    ap.add_argument("--decode", type=int, default=16, help="tokens to generate")
    ap.add_argument("--repeat", type=int, default=2, help="passes; the last one is reported")
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--shard", type=Path, default=DEFAULT_SHARD,
                    help="PLE n-gram table GGUF; pass --no-shard if the trunk carries it")
    ap.add_argument("--no-shard", action="store_true")
    ap.add_argument("--prompt-file", type=Path, default=None,
                    help="default: tmp/refbench/prompt-<ctx>.txt (built by mkprompt.py)")
    ap.add_argument("--ngl", type=int, default=99, help="layers to offload to the GPU")
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--batch", type=int, default=2048, help="logical batch (-b)")
    ap.add_argument("--ubatch", type=int, default=2048,
                    help="physical batch (-ub); the engine's ctxbench uses --chunk 2048")
    ap.add_argument("--flash-attn", default="auto", choices=["on", "off", "auto"])
    ap.add_argument("--cache-type-k", default="f16")
    ap.add_argument("--cache-type-v", default="f16")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="extra args passed through to llama-cli (after --)")
    ap.add_argument("--out", type=Path, default=None, help="write a JSON report here")
    ap.add_argument("--cpu-only", action="store_true",
                    help="set CUDA_VISIBLE_DEVICES= so llama.cpp never touches the GPU; "
                         "for smoke tests while another agent holds the bench lease")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    if not args.bin.is_file():
        print(f"reference binary not found: {args.bin}", file=sys.stderr)
        return 2
    if not args.model.is_file():
        print(f"model not found: {args.model}", file=sys.stderr)
        return 2

    prompt = args.prompt_file or (ROOT / "tmp" / "refbench" / f"prompt-{args.ctx}.txt")
    if not prompt.is_file():
        print(f"prompt file missing: {prompt}\n"
              f"build it first:  python3 tools/refbench/mkprompt.py "
              f"--target {args.ctx} --out {prompt}", file=sys.stderr)
        return 2

    # ctxbench allocates len + decode for the state pool; do the same.
    ctx_size = args.ctx + args.decode

    cmd = [
        str(args.bin),
        "-m", str(args.model),
        "-f", str(prompt),
        "-c", str(ctx_size),
        "-n", str(args.decode),
        "-ngl", str(args.ngl),
        "-t", str(args.threads),
        "-b", str(args.batch),
        "-ub", str(args.ubatch),
        "-fa", args.flash_attn,
        "-ctk", args.cache_type_k,
        "-ctv", args.cache_type_v,
        "--temp", "0",
        "--no-display-prompt",
        # raw completion: no chat template, no interactive mode. Without this the
        # new llama-cli wraps the prompt in the model's chat template (which would
        # change the token count) and then waits on stdin.
        "-no-cnv",
    ]
    if not args.no_shard:
        if not args.shard.is_file():
            print(f"PLE shard not found: {args.shard} (use --no-shard if the trunk has it)",
                  file=sys.stderr)
            return 2
        cmd += ["--shard", str(args.shard)]
    cmd += args.extra

    env = dict(os.environ)
    if args.cpu_only:
        env["CUDA_VISIBLE_DEVICES"] = ""
    print("command:", " ".join(cmd), flush=True)
    print(f"ctx={args.ctx} decode={args.decode} ctx_size={ctx_size} repeat={args.repeat}",
          flush=True)

    passes = []
    tag = args.tag or f"{args.ctx}x{args.decode}"
    for i in range(1, args.repeat + 1):
        log = ROOT / "tmp" / "refbench" / f"llamacpp-{tag}-pass{i}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        res = one_pass(cmd, log, env)
        res["pass"] = i
        passes.append(res)
        print(f"  pass {i}: rc={res['returncode']} wall={res['wall_s']:.1f}s "
              f"peak_gpu={res['peak_gpu_mib']} MiB "
              f"prefill={res.get('prefill_tok_s', float('nan')):.1f} tok/s "
              f"decode={res.get('decode_ms_per_tok', float('nan')):.2f} ms/tok",
              flush=True)
        if res["returncode"] != 0:
            print(f"  pass {i} failed; see {res['log']}", file=sys.stderr)

    report = {"args": {k: str(v) for k, v in vars(args).items()}, "passes": passes}
    last = passes[-1]
    print("\n=== reported pass (pass %d, warm) ===" % last["pass"])
    for k in ("load_ms", "prompt_tokens", "prompt_eval_ms", "prefill_tok_s",
              "prefill_ms_per_tok", "eval_runs", "eval_ms", "decode_ms_per_tok",
              "decode_tok_s", "ttft_ms", "peak_gpu_mib", "wall_s"):
        if k in last:
            print(f"  {k:20s} {last[k]}")
    if args.out:
        args.out.write_text(json.dumps(report, indent=2))
        print(f"\nwrote {args.out}")
    return 0 if last["returncode"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
