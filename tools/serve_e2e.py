#!/usr/bin/env python3
"""The OpenAI surface end to end, against the real checkpoint.

    tools/gpu tools/serve_e2e.py [--model models/qwen4-35b-a3b] [--port 8098]
    tools/gpu tools/serve_e2e.py --tiny     # timings, /metrics, a shared system prompt, grammar masks, logprobs,
                                            # the basic surface, /tokenize, --max-queue, --request-timeout,
                                            # graceful shutdown, CORS, the prefix store; tiny MTP model
    tools/gpu --exclusive tools/serve_e2e.py --store-bench   # 8 chats round robin on 4 slots: the prefix
                                            # store against no store and against 8 slots (TTFT, cached tokens)

Starts `tenyak-serve` (API key, local media under refdata/video), then drives
it the way local-model clients do and asserts on every answer.  Each feature
is checked both ways where it can be: the thing working, and the
neighbouring request that must come out differently (or be refused).
`/metrics` is checked with `promtool check metrics` when it is on PATH or in
tmp/promtool/, and always with the strict reader below.  Structured outputs
are validated with the `jsonschema` package when it is importable, else with
the small validator below.  Otherwise standard library only.
"""

import argparse
import base64
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import threading
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KEY = "e2e-key"
VIDEO = os.path.join(ROOT, "refdata/video/testsrc2-640x360-24fps-5s.mp4")
FAILS = []

# What each real checkpoint's chat surface supports.  The tests below read
# these instead of assuming Qwen4's switches: Qwen4 can turn thinking off,
# NemoChonk's Mistral v15 template always thinks (off folds onto low), Inkling
# has its own phases, and a checkpoint without a vision tower or drafter has
# no video parts or speculative drafts to expect.
MODEL_TABLE = {
    "qwen4-35b-a3b": {
        "key": "qwen4",
        "can_disable_thinking": True,
        "vision": True,
        "video": True,
        "speculative": True,
        "max_len": 16384,
        "think_off": {"chat_template_kwargs": {"enable_thinking": False}},
        "think_low": {"reasoning_effort": "low"},
        "think_high": {"reasoning_effort": "high"},
    },
    "qwen4-35b-a3b-fp8": {
        "key": "qwen4",
        "can_disable_thinking": True,
        "vision": True,
        "video": True,
        "speculative": True,
        "max_len": 16384,
        "think_off": {"chat_template_kwargs": {"enable_thinking": False}},
        "think_low": {"reasoning_effort": "low"},
        "think_high": {"reasoning_effort": "high"},
    },
    "inkling-2-mini": {
        "key": "inkling",
        "can_disable_thinking": False,
        "vision": True,
        "video": False,
        "speculative": True,
        "max_len": 16384,
        "think_off": {"reasoning_effort": "low"},
        "think_low": {"reasoning_effort": "low"},
        "think_high": {"reasoning_effort": "high"},
    },
    "nemochonk-nano-95b-a7b": {
        "key": "nemochonk",
        "can_disable_thinking": False,
        "vision": True,
        "video": False,
        "speculative": True,
        "max_len": 16384,
        "think_off": {"reasoning_effort": "low"},
        "think_low": {"reasoning_effort": "low"},
        "think_high": {"reasoning_effort": "high"},
    },
}


def model_profile(model):
    """The model table row for --model (the default is Qwen4 BF16)."""
    path = (model or "models/qwen4-35b-a3b").rstrip("/")
    base = os.path.basename(path)
    if base in MODEL_TABLE:
        return MODEL_TABLE[base]
    for name, row in MODEL_TABLE.items():
        if name in path:
            return row
    return MODEL_TABLE["qwen4-35b-a3b"]


def call(base, path, body=None, key=KEY, stream=False, timeout=900):
    req = urllib.request.Request(base + path, method="POST" if body is not None else "GET")
    if body is not None:
        req.data = json.dumps(body).encode()
        req.add_header("Content-Type", "application/json")
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            status = r.status
    except urllib.error.HTTPError as e:
        raw, status = e.read().decode(), e.code
    if stream and status == 200:
        # Split SSE frames on "\n" only.  `str.splitlines()` also breaks on the
        # Unicode line separators U+0085 (NEL), U+2028 and U+2029, which a
        # token stream may legitimately contain inside a `delta.content`
        # string: that cut a `data: {...}` frame in half and raised
        # `JSONDecodeError: Unterminated string starting at ... column 151`
        # (tools/serve_e2e.py, the `timeout` scenario, 2026-12-08 and
        # 2026-12-09).  `Stream._read` below reads with `readline()`, which
        # only splits on "\n", as the SSE spec requires.
        lines = raw.replace("\r\n", "\n").split("\n")
        chunks = [json.loads(l[6:]) for l in lines if l.startswith("data: ") and l != "data: [DONE]"]
        assert raw.rstrip().endswith("data: [DONE]"), "stream did not end with [DONE]"
        return status, chunks
    try:
        return status, json.loads(raw)
    except json.JSONDecodeError:
        return status, raw


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)
    if not ok:
        FAILS.append(name)


def joined(chunks, field):
    return "".join(c["choices"][0]["delta"].get(field) or "" for c in chunks if c.get("choices"))


def user(text, *parts):
    return [{"role": "user", "content": list(parts) + [{"type": "text", "text": text}] if parts else text}]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def smoke(args):
    """Tiny Inkling serve smoke (issue #167): start, one streamed chat, GET
    /metrics, clean SIGTERM.  No latency assertions."""
    if not args.model or not args.tokenizer:
        check("smoke: model and tokenizer are given", False, "--smoke needs --model DIR --tokenizer DIR")
        print("serve_e2e smoke: FAIL")
        return 1
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    os.makedirs("tmp/logs", exist_ok=True)
    log_path = "tmp/logs/serve-smoke-stderr.log"
    log = open(log_path, "w")
    want_len = 1024 if args.vision else 512
    cmd = [args.server, "--model", args.model, "--tokenizer", args.tokenizer,
           *([] if args.vision else ["--no-vision"]), "--slots", "1",
           "--max-len", str(want_len), "--row-budget", "1024" if args.vision else "32",
           "--prefill-chunk", "16", "--max-max-tokens", "64", "--listen", f"127.0.0.1:{port}"]
    if args.drafter:
        cmd += ["--drafter", args.drafter]
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    code = None
    try:
        t0 = time.time()
        ready = False
        while time.time() - t0 < 60:
            if srv.poll() is not None:
                break
            try:
                if call(base, "/health", key=None, timeout=2)[0] == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        detail = f"after {time.time() - t0:.1f}s"
        if not ready:
            tail = open(log_path, errors="replace").read().strip().splitlines()
            detail = f"server did not come up: {(tail[-1] if tail else f'rc={srv.poll()}')}"
        check("smoke: tenyak-serve ready", ready, detail)
        if ready:
            s, models = call(base, "/v1/models", key=None)
            check("smoke: /v1/models reports the model and max_model_len",
                  s == 200 and models["data"][0].get("id") and models["data"][0].get("max_model_len") == want_len,
                  f"status {s}, {json.dumps(models)[:160] if isinstance(models, dict) else str(models)[:160]}")
            body = {"messages": [{"role": "user", "content": "Say hello."}], "temperature": 0,
                    "max_tokens": 8, "stream": True}
            chunks = None
            try:
                status, chunks = call(base, "/v1/chat/completions", body, key=None, stream=True)
                chat_ok = status == 200 and isinstance(chunks, list) and len(chunks) >= 1
            except Exception as x:
                status, chat_ok = 0, False
                chunks = []
                check("smoke: streamed chat [DONE]", False, str(x)[:120])
            else:
                check("smoke: streamed chat [DONE]", True, f"{len(chunks)} chunks")
            finishes = [c["choices"][0].get("finish_reason") for c in chunks
                        if isinstance(c, dict) and c.get("choices")]
            finished = any(f in ("stop", "length") for f in finishes)
            check("smoke: streamed chat has chunks and a finish_reason", chat_ok and finished,
                  f"status {status}, finish_reasons {finishes}")
            usages = [c.get("usage") for c in chunks
                      if isinstance(c, dict) and isinstance(c.get("usage"), dict)]
            comp = max((u.get("completion_tokens", 0) for u in usages), default=0)
            check("smoke: usage.completion_tokens >= 1", comp >= 1, f"completion_tokens {comp}")
            try:
                s, ctype, text = scrape(base)
                m = parse_metrics(text)
                n = val(m, "vllm:request_success_total")
                check("smoke: /metrics parses strictly and counts the request",
                      s == 200 and "version=0.0.4" in ctype and n == 1,
                      f"status {s}, requests {n:g}, {len(m)} samples")
            except Exception as x:
                check("smoke: /metrics parses strictly and counts the request", False, str(x)[:120])
            if args.vision:
                b64 = base64.b64encode(open(os.path.join(ROOT, "refdata/test-image.png"), "rb").read()).decode()
                part = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}
                messages = [{"role": "user", "content": [part, {"type": "text", "text": "Describe this image."}]}]
                try:
                    s, r = call(base, "/v1/chat/completions",
                                {"messages": messages, "temperature": 0, "max_tokens": 8}, key=None)
                    u = r.get("usage", {}) if isinstance(r, dict) else {}
                    ok = (s == 200 and u.get("prompt_tokens", 0) > 400 and u.get("completion_tokens", 0) >= 1
                          and r["choices"][0].get("finish_reason") in ("stop", "length"))
                    check("smoke: image chat accepted", ok,
                          f"status {s}, prompt_tokens {u.get('prompt_tokens')}, "
                          f"completion_tokens {u.get('completion_tokens')}")
                except Exception as x:
                    check("smoke: image chat accepted", False, str(x)[:120])
                try:
                    s, chunks = call(base, "/v1/chat/completions",
                                     {"messages": messages, "temperature": 0, "max_tokens": 8, "stream": True},
                                     key=None, stream=True)
                    fins = [c["choices"][0].get("finish_reason") for c in chunks
                            if isinstance(c, dict) and c.get("choices") and c["choices"][0].get("finish_reason")]
                    usages = [c.get("usage") for c in chunks
                              if isinstance(c, dict) and isinstance(c.get("usage"), dict)]
                    comp = max((u.get("completion_tokens", 0) for u in usages), default=0)
                    check("smoke: streamed image chat [DONE]",
                          s == 200 and isinstance(chunks, list) and len(chunks) >= 1
                          and any(f in ("stop", "length") for f in fins) and comp >= 1,
                          f"status {s}, {len(chunks) if isinstance(chunks, list) else '?'} chunks, "
                          f"finish_reasons {fins}, completion_tokens {comp}")
                except Exception as x:
                    check("smoke: streamed image chat [DONE]", False, str(x)[:120])
        try:
            srv.terminate()
            code = srv.wait(60)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait()
            code = -9
        check("smoke: SIGTERM exits 0", code == 0, f"exit {code}")
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(5)
            except subprocess.TimeoutExpired:
                srv.kill()
                srv.wait()
        log.close()
    if FAILS:
        print("serve_e2e smoke: FAIL: " + ", ".join(FAILS))
        return 1
    print("serve_e2e smoke: PASS")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--server", default="./target/release/tenyak-serve")
    ap.add_argument("--tokenizer", default=None, help="tokenizer directory (the Inkling smoke row)")
    ap.add_argument("--smoke", action="store_true", help="tiny serve smoke: one streamed chat, /metrics, clean exit")
    ap.add_argument("--vision", action="store_true", help="with --smoke: leave the vision tower on and send an image chat")
    ap.add_argument("--drafter", default=None, help="value passed to tenyak-serve's --drafter (e.g. off)")
    ap.add_argument("--tiny", action="store_true", help="against tools/oracle/tiny-model-mtp: timings, /metrics, the grammar mask")
    ap.add_argument("--store-bench", action="store_true",
                    help="real checkpoint: 8 chats round robin, --slots 4 with and without --prefix-cache-gb, and --slots 8")
    ap.add_argument("--store-gb", default="4")
    args = ap.parse_args()
    if args.smoke:
        return smoke(args)
    if args.store_bench:
        return store_bench(args)
    port = args.port or (free_port() if args.tiny else 8098)
    base = f"http://127.0.0.1:{port}"
    os.makedirs("tmp/logs", exist_ok=True)
    log = open("tmp/logs/serve-e2e-stderr.log", "w")
    model = args.model or ("tools/oracle/tiny-model-mtp" if args.tiny else "models/qwen4-35b-a3b")
    profile = model_profile(model)
    if args.drafter == "off":
        profile = {**profile, "speculative": False}
    if args.tiny:
        cmd = [args.server, "--model", model, "--tokenizer", "tools/oracle/tiny-qwen4-tokenizer",
               "--no-vision", "--slots", "2", "--max-len", "512", "--row-budget", "32", "--prefill-chunk", "16",
               "--prefix-min-split", "96",
               "--max-max-tokens", "64", "--listen", f"127.0.0.1:{port}", "--api-key", KEY]
    else:
        cmd = [args.server, "--model", model, "--listen", f"127.0.0.1:{port}",
               "--max-len", str(profile["max_len"]), "--api-key", KEY, "--allowed-local-media-path", os.path.join(ROOT, "refdata/video"),
               "--no-remote-media"]
        if args.drafter:
            cmd += ["--drafter", args.drafter]
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        while True:
            try:
                if call(base, "/health", key=None, timeout=2)[0] == 200:
                    break
            except Exception:
                pass
            if srv.poll() is not None or time.time() - t0 > 900:
                print("the server did not come up; see tmp/logs/serve-e2e-stderr.log")
                return 1
            time.sleep(1)
        print(f"server up in {time.time() - t0:.0f}s")
        if not args.tiny:
            run(base, profile)
            if profile["key"] == "nemochonk":
                run_nemochonk(base, profile)
            else:
                run_stop_scoping(base, profile)
        run_metrics(base, args.tiny, profile)
        run_shared_system(base, args.tiny, profile)
        # after the metrics checks, which want histograms with empty buckets
        run_structured(base, args.tiny, profile)
        run_logprobs(base, args.tiny, profile)
        if args.tiny:
            run_basics_tiny(base)
            run_cors_off(base)
            run_stream_tail(base)
            run_messages_tiny(base)
            run_responses_tiny(base)
            run_n_tiny(base)
        else:
            run_n(base, profile)
    finally:
        srv.terminate()
        code = srv.wait(30)
    check("SIGTERM with nothing in flight: the server exits 0", code == 0, f"exit {code}")
    if args.tiny:
        run_robustness(args)
    print(f"serve_e2e: {'PASS' if not FAILS else 'FAIL: ' + ', '.join(FAILS)}")
    return 1 if FAILS else 0


def run(base, profile):
    # ---- auth -------------------------------------------------------------
    s, _ = call(base, "/v1/models", key=None)
    check("no API key is 401", s == 401, str(s))
    s, _ = call(base, "/v1/models", key="wrong")
    check("a wrong API key is 401", s == 401, str(s))
    s, m = call(base, "/v1/models")
    check("/v1/models with the key", s == 200 and m["data"][0].get("max_model_len") == profile["max_len"], json.dumps(m)[:200])

    # ---- thinking ---------------------------------------------------------
    q = user("What is 17 * 23? Answer with just the number.")
    s, r = call(base, "/v1/chat/completions", {"messages": q, "max_tokens": 2048, "temperature": 0})
    msg = r["choices"][0]["message"] if s == 200 else {}
    check("thinking on by default: reasoning_content, then the answer",
          s == 200 and len(msg.get("reasoning_content") or "") > 0 and "391" in (msg.get("content") or ""),
          f"{s} content={msg.get('content')!r} reasoning={len(msg.get('reasoning_content') or '')} chars")

    if profile["can_disable_thinking"]:
        for how, extra in [("chat_template_kwargs.enable_thinking=false", {"chat_template_kwargs": {"enable_thinking": False}}),
                           ("reasoning_effort=none", {"reasoning_effort": "none"}),
                           ("chat_template_kwargs.reasoning_effort=off", {"chat_template_kwargs": {"reasoning_effort": "off"}})]:
            s, ch = call(base, "/v1/chat/completions",
                         {"messages": q, "max_tokens": 64, "temperature": 0, "stream": True, **extra}, stream=True)
            content, reasoning = (joined(ch, "content"), joined(ch, "reasoning_content")) if s == 200 else ("", "x")
            check(f"thinking off ({how}), streamed: answer in content, no reasoning",
                  s == 200 and "391" in content and reasoning == "", f"content={content!r} reasoning={reasoning!r}")

        # A stop string that fires inside a token ("5" in " 5"): the non-streamed
        # response re-parses the whole tokens, and must cut it as the stream does.
        # Control: without the stop the count goes on past 5.
        body = {"messages": user("Count from 1 to 10, separated by spaces."), "max_tokens": 64, "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False}}
        s, r = call(base, "/v1/chat/completions", {**body, "stop": ["5"]})
        plain = r["choices"][0]["message"]["content"] if s == 200 else None
        s, ch = call(base, "/v1/chat/completions", {**body, "stop": ["5"], "stream": True}, stream=True)
        streamed = joined(ch, "content") if s == 200 else None
        s, r = call(base, "/v1/chat/completions", body)
        free = r["choices"][0]["message"]["content"] if s == 200 else ""
        check("a stop string inside a token is cut from the non-streamed content as from the stream (control: without it, 5 follows)",
              plain is not None and plain == streamed and "4" in plain and "5" not in plain and "5" in free,
              f"non-streamed {plain!r}, streamed {streamed!r}, no stop {free!r}")
    else:
        print("thinking off: this model's chat template always reasons (off folds onto low); checked below")

    s, r = call(base, "/v1/chat/completions",
                {"messages": q, "max_tokens": 2048, "temperature": 0, "reasoning_effort": "low"})
    low = len(r["choices"][0]["message"].get("reasoning_content") or "") if s == 200 else -1
    check("reasoning_effort=low still thinks", s == 200 and low > 0, f"{low} chars of reasoning")

    s, ch = call(base, "/v1/chat/completions",
                 {"messages": q, "max_tokens": 2048, "temperature": 0, "stream": True}, stream=True)
    check("thinking on, streamed: reasoning deltas then content deltas",
          s == 200 and joined(ch, "reasoning_content") and "391" in joined(ch, "content"))

    # ---- sampling parameters ---------------------------------------------
    poem = user("Write one sentence about the sea.")
    base_req = {"messages": poem, "max_tokens": 40 if profile["can_disable_thinking"] else 96, **profile["think_off"]}
    outs = {}
    msg_text = lambda m: ((m.get("reasoning_content") or "") + (m.get("content") or "")) if not profile["can_disable_thinking"] else (m.get("content") or "")
    for name, p in [("seed 7 a", {"seed": 7}), ("seed 7 b", {"seed": 7}), ("seed 8", {"seed": 8}),
                    ("min_p", {"seed": 7, "min_p": 0.1, "top_k": -1, "top_p": 1.0}),
                    ("min_p again", {"seed": 7, "min_p": 0.1, "top_k": -1, "top_p": 1.0}),
                    ("penalties", {"seed": 7, "presence_penalty": 1.5, "repetition_penalty": 1.1,
                                   "frequency_penalty": 0.5, "temperature": 0.7, "top_p": 0.8, "top_k": 20}),
                    ("llama.cpp names", {"seed": 7, "repeat_penalty": 1.1})]:
        s, r = call(base, "/v1/chat/completions", {**base_req, **p})
        outs[name] = msg_text(r["choices"][0]["message"]) if s == 200 else None
        check(f"sampling: {name}", s == 200, repr(outs[name])[:100])
    check("the same seed gives the same text", outs["seed 7 a"] == outs["seed 7 b"] is not None and outs["seed 7 a"] != "")
    check("another seed gives other text", outs["seed 7 a"] != outs["seed 8"])
    check("min_p with a seed is reproducible", outs["min_p"] == outs["min_p again"] is not None)

    hold = 30 if profile["can_disable_thinking"] else 64
    s, r = call(base, "/v1/chat/completions", {**base_req, "temperature": 0, "min_tokens": hold, "max_tokens": hold,
                                               "messages": user("Reply with only the word OK.")})
    check("min_tokens holds the end-of-turn back",
          s == 200 and r["usage"]["completion_tokens"] == hold, json.dumps(r.get("usage")))
    s, r = call(base, "/v1/chat/completions", {**base_req, "temperature": 0, "max_tokens": hold,
                                               "messages": user("Reply with only the word OK.")})
    check("... and without it the reply is short", s == 200 and r["usage"]["completion_tokens"] < hold,
          json.dumps(r.get("usage")))

    for name, body in [("min_p out of range", {"min_p": 2}), ("top_k -2", {"top_k": -2}),
                       ("unknown reasoning effort", {"reasoning_effort": "extreme"}),
                       ("enable_thinking false + effort high", {"enable_thinking": False, "reasoning_effort": "high"}),
                       ("top_logprobs without logprobs", {"top_logprobs": 2}), ("ignore_eos", {"ignore_eos": True}),
                       ("min_tokens > max_tokens", {"min_tokens": 50, "max_tokens": 10})]:
        s, _ = call(base, "/v1/chat/completions", {"messages": poem, **body})
        check(f"refused: {name}", s == 400, str(s))
    s, _ = call(base, "/v1/chat/completions", {**base_req, "logprobs": False, "top_logprobs": 0, "n": 1,
                                               "response_format": {"type": "text"}, "max_tokens": 4})
    check("no-op values of unsupported fields are accepted", s == 200, str(s))

    # ---- tools --------------------------------------------------------------
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    tq = user("What's the weather in Paris right now? Use the tool.")
    for stream in (False, True):
        s, r = call(base, "/v1/chat/completions", {"messages": tq, "tools": tools, "temperature": 0,
                                                   "max_tokens": 2048, "stream": stream}, stream=stream)
        if s != 200:
            check(f"tool call ({'streamed' if stream else 'whole'})", False, str(r)[:200])
            continue
        if stream:
            calls = [tc for c in r if c.get("choices") for tc in c["choices"][0]["delta"].get("tool_calls") or []]
            finish = [c["choices"][0]["finish_reason"] for c in r if c.get("choices") and c["choices"][0]["finish_reason"]]
            content = joined(r, "content")
        else:
            m = r["choices"][0]["message"]
            calls, finish, content = m.get("tool_calls") or [], [r["choices"][0]["finish_reason"]], m.get("content") or ""
        ok = (len(calls) == 1 and calls[0]["function"]["name"] == "get_weather"
              and "paris" in json.loads(calls[0]["function"]["arguments"]).get("city", "").lower()
              and finish == ["tool_calls"] and "<tool_call>" not in content)
        check(f"tool call ({'streamed' if stream else 'whole'}): one get_weather(Paris), finish tool_calls, no raw markup",
              ok, json.dumps(calls)[:200] + f" finish={finish} content={content[:80]!r}")
    s, r = call(base, "/v1/chat/completions", {"messages": tq, "tools": tools, "tool_choice": "none", "temperature": 0,
                                               "max_tokens": 1024, **profile["think_off"]})
    check("tool_choice none: no tool call", s == 200 and not r["choices"][0]["message"].get("tool_calls"))

    # ---- video ------------------------------------------------------------
    if profile["video"]:
        vq = "This is a test pattern video. What number does the counter show at the start, and at the end?"
        no_think = {"chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, "max_tokens": 200}
        s, r = call(base, "/v1/chat/completions", {
            "messages": user(vq, {"type": "video_url", "video_url": {"url": "file://" + VIDEO}}), **no_think})
        text = r["choices"][0]["message"]["content"] if s == 200 else str(r)
        check("video by file:// path: answered", s == 200 and r["usage"]["prompt_tokens"] > 1100, text[:300])
        by_path = text

        b64 = base64.b64encode(open(VIDEO, "rb").read()).decode()
        s, r = call(base, "/v1/chat/completions", {
            "messages": user(vq, {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + b64}}), **no_think})
        check("video by data URL: the same answer as by path",
              s == 200 and r["choices"][0]["message"]["content"] == by_path, (r["choices"][0]["message"]["content"] if s == 200 else str(r))[:200])

        s, r1 = call(base, "/v1/chat/completions", {
            "messages": user(vq, {"type": "video", "video": VIDEO}), "mm_processor_kwargs": {"fps": 1}, **no_think})
        s2, r2 = call(base, "/v1/chat/completions", {
            "messages": user(vq, {"type": "video", "video": VIDEO, "num_frames": 4}), **no_think})
        check("fewer frames, fewer prompt tokens (mm_processor_kwargs fps / part num_frames)",
              s == 200 and s2 == 200 and r2["usage"]["prompt_tokens"] < r1["usage"]["prompt_tokens"] < 1100 + 200,
              f"fps1 {r1.get('usage', {}).get('prompt_tokens')} nf4 {r2.get('usage', {}).get('prompt_tokens')}")

        s, ch = call(base, "/v1/chat/completions", {
            "messages": user("Describe the video in one sentence.", {"type": "video_url", "video_url": {"url": VIDEO}}),
            "stream": True, "max_tokens": 1024, "temperature": 0}, stream=True)
        check("video with thinking on, streamed", s == 200 and joined(ch, "content"), joined(ch, "content")[:200])

        s, r = call(base, "/v1/chat/completions", {
            "messages": user("x", {"type": "video_url", "video_url": {"url": "file:///etc/hostname"}}), **no_think})
        check("refused: a video outside the allowed directory", s == 400, str(r)[:150])
        s, r = call(base, "/v1/chat/completions", {
            "messages": user("x", {"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}}), **no_think})
        check("refused: a remote URL with --no-remote-media", s == 400, str(r)[:150])
        s, r = call(base, "/v1/chat/completions", {
            "messages": user("x", {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,aGVsbG8="}}), **no_think})
        check("refused: a data URL that is not a video", s == 400, str(r)[:150])
    else:
        print("video inputs: this checkpoint has no vision/video tower, skipped")

    # ---- prefix cache --------------------------------------------------------
    # turn 2 of a chat (the previous turn sent back as the client got it)
    # resumes from turn 1's slot: at least the whole turn-1 prompt is reused
    doc = open(os.path.join(ROOT, "refdata/prompts/essay.txt")).read()[:14000]
    t1 = [{"role": "user", "content": doc + "\n\nIn one sentence, what is this essay about?"}]
    s, r1 = call(base, "/v1/chat/completions", {"messages": t1, "max_tokens": 1024, "temperature": 0})
    u1 = r1.get("usage", {}) if s == 200 else {}
    check("usage.prompt_tokens_details.cached_tokens is reported",
          s == 200 and "cached_tokens" in u1.get("prompt_tokens_details", {}), json.dumps(u1))
    m1 = r1["choices"][0]["message"] if s == 200 else {}
    t2 = t1 + [{"role": "assistant", "content": m1.get("content"), "reasoning_content": m1.get("reasoning_content")},
               {"role": "user", "content": "Now say it in five words."}]
    s, ch = call(base, "/v1/chat/completions", {"messages": t2, "max_tokens": 1024, "temperature": 0, "stream": True,
                                                "stream_options": {"include_usage": True}}, stream=True)
    u2 = ([c["usage"] for c in ch if c.get("usage")] or [{}])[-1] if s == 200 else {}
    cached = u2.get("prompt_tokens_details", {}).get("cached_tokens", -1)
    check("the next turn resumes at least at the end of the previous prompt (streamed usage)",
          s == 200 and cached >= u1.get("prompt_tokens", 1 << 30) and cached < u2.get("prompt_tokens", 0),
          f"turn 1: {u1.get('prompt_tokens')} prompt + {u1.get('completion_tokens')} completion tokens; "
          f"turn 2: {cached} of {u2.get('prompt_tokens')} cached")
    # another document shares no cache point with anything sent before
    other = open(os.path.join(ROOT, "refdata/prompts/essay.txt")).read()[20000:24000]
    s, r = call(base, "/v1/completions", {"prompt": other, "max_tokens": 4, "temperature": 0})
    c3 = r.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", -1) if s == 200 else -1
    check("an unrelated prompt reuses nothing (completions usage)", s == 200 and c3 == 0, json.dumps(r.get("usage")))
    s, h = call(base, "/health", key=None)
    pc = h.get("prefix_cache", {}) if s == 200 else {}
    check("/health counts prefix-cache hits and misses",
          pc.get("enabled") is True and pc.get("hits", 0) >= 1 and pc.get("misses", 0) >= 1
          and pc.get("cached_tokens", 0) >= cached, json.dumps(pc))

    # ---- reasoning tokens ---------------------------------------------------------
    # what llama-swap's readOpenAIUsage reads: completion_tokens_details.reasoning_tokens
    # (issue 18: it was missing, so every row of its Activity store said -1)
    s, r = call(base, "/v1/chat/completions", {"messages": user("What is 17 times 23? Think it through, then answer."),
                                               "max_tokens": 256, "temperature": 0})
    u = r.get("usage", {}) if s == 200 else {}
    rt = u.get("completion_tokens_details", {}).get("reasoning_tokens", -1)
    check("usage.completion_tokens_details.reasoning_tokens is reported",
          s == 200 and isinstance(rt, int) and 0 <= rt <= u.get("completion_tokens", -1), json.dumps(u))
    # (`run` is the real-checkpoint path: `tiny` was a leftover name here that raised a NameError)
    check("... and counts the thinking block when thinking is on", rt > 0, json.dumps(u))
    if profile["can_disable_thinking"]:
        s, r = call(base, "/v1/chat/completions", {"messages": user("What is 17 times 23?"), "max_tokens": 32, "temperature": 0,
                                                   "chat_template_kwargs": {"enable_thinking": False}})
        u = r.get("usage", {}) if s == 200 else {}
        check("... and is 0 when thinking is off",
              s == 200 and u.get("completion_tokens_details", {}).get("reasoning_tokens", -1) == 0, json.dumps(u))
    else:
        s, r = call(base, "/v1/chat/completions", {"messages": user("What is 17 times 23?"), "max_tokens": 32, "temperature": 0,
                                                   "reasoning_effort": "low"})
        u = r.get("usage", {}) if s == 200 else {}
        rtl = u.get("completion_tokens_details", {}).get("reasoning_tokens", -1)
        check("... and still counts the reasoning at low effort (this model cannot turn it off)",
              s == 200 and isinstance(rtl, int) and 0 < rtl <= u.get("completion_tokens", -1), json.dumps(u))
    s, r = call(base, "/v1/completions", {"prompt": "2 + 2 =", "max_tokens": 8, "temperature": 0})
    u = r.get("usage", {}) if s == 200 else {}
    check("... and is 0 for a raw completion (present, not absent)",
          s == 200 and u.get("completion_tokens_details", {}).get("reasoning_tokens", -1) == 0, json.dumps(u))
    # n > 1: the choices' reasoning tokens add up
    s, r = call(base, "/v1/chat/completions", {"messages": user("Say one word."), "max_tokens": 24, "temperature": 0, "n": 2})
    u = r.get("usage", {}) if s == 200 else {}
    check("n=2: reasoning_tokens is at most the completion tokens of both choices",
          s == 200 and isinstance(u.get("completion_tokens_details", {}).get("reasoning_tokens"), int)
          and 0 <= u["completion_tokens_details"]["reasoning_tokens"] <= u.get("completion_tokens", -1),
          json.dumps(u))

    # the prefix cache reports what a slot lost when another request took it
    # (issue 14); with no store on this run, a next turn that is not in the
    # slot any more shows up here
    s, h = call(base, "/health", key=None)
    pc = h.get("prefix_cache", {}) if s == 200 else {}
    check("/health counts prefix-cache discards and the tokens lost",
          isinstance(pc.get("discards"), int) and isinstance(pc.get("lost_tokens"), int)
          and pc["lost_tokens"] >= 0 and (pc["discards"] == 0 or pc["lost_tokens"] > 0),
          json.dumps({k: pc.get(k) for k in ("discards", "lost_tokens", "hits", "misses")}))
    check("/health reports the longest wait for a slot",
          isinstance(h.get("max_queue_ms"), (int, float)) and h["max_queue_ms"] >= 0, json.dumps(h)[:200])

    s, h = call(base, "/health", key=None)
    check("health after everything", s == 200 and h.get("failed_requests") == 0, json.dumps(h))


# ---- NemoChonk: Mistral v15 chat on the real model --------------------------------

def message_text(m):
    return (m.get("content") or "") if isinstance(m.get("content"), str) else ""


def run_stop_scoping(base, profile):
    """Stop strings are dormant inside reasoning and cut visible content,
    streamed and whole, for the non-Mistral real formats (Mistral has its
    own checks in run_nemochonk)."""
    q = user("What is 17 * 23? Answer with just the number.")
    high = profile["think_high"]
    s, r = call(base, "/v1/chat/completions", {"messages": q, "max_tokens": 512, "temperature": 0, **high})
    if s != 200:
        check(f"stops ({profile['key']}): baseline high request", False, str(r)[:200])
        return
    m = r["choices"][0]["message"]
    reason = m.get("reasoning_content") or ""
    answer = message_text(m)
    _, tok = call(base, "/tokenize", {"prompt": reason, "return_token_strs": True})
    strs = tok.get("token_strs") or []
    stop = next((x for x in strs[:max(1, len(strs) // 2)]
                 if x and len(x.strip()) >= 2 and x in reason and x not in answer and not x.isspace()), None)
    check(f"stops ({profile['key']}): found a token-aligned reasoning-only stop string",
          stop is not None and answer != "", repr(reason[:120]))
    if stop is None or not answer:
        return
    for stream in (False, True):
        s2, r2 = call(base, "/v1/chat/completions",
                      {"messages": q, "max_tokens": 512, "temperature": 0, "stop": [stop],
                       "stream": stream, **high}, stream=stream)
        if stream:
            content = joined(r2, "content") if s2 == 200 else None
            reasoning = joined(r2, "reasoning_content") if s2 == 200 else None
            fins = [c["choices"][0].get("finish_reason") for c in r2
                    if s2 == 200 and c.get("choices") and c["choices"][0].get("finish_reason")]
            ok = s2 == 200 and content == answer and reasoning == reason and fins == ["stop"]
            detail = f"{s2} finish={fins} content={content!r} vs {answer!r} reasoning_eq={reasoning == reason}"
        else:
            m2 = r2["choices"][0]["message"] if s2 == 200 else {}
            content = message_text(m2)
            reasoning = m2.get("reasoning_content") or ""
            fin = r2["choices"][0].get("finish_reason") if s2 == 200 else None
            ok = s2 == 200 and content == answer and reasoning == reason and fin == "stop"
            detail = f"{s2} finish={fin} content={content!r} vs {answer!r} reasoning_eq={reasoning == reason}"
        check(f"stops ({profile['key']}, {'streamed' if stream else 'whole'}): "
              "a reasoning-only stop does not fire and the full answer matches", ok, detail)
    # The complete answer is a token-aligned content stop: it cuts at the end.
    for stream in (False, True):
        s2, r2 = call(base, "/v1/chat/completions",
                      {"messages": q, "max_tokens": 512, "temperature": 0, "stop": [answer],
                       "stream": stream, **high}, stream=stream)
        if stream:
            content = joined(r2, "content") if s2 == 200 else None
            reasoning = joined(r2, "reasoning_content") if s2 == 200 else None
            fins = [c["choices"][0].get("finish_reason") for c in r2
                    if s2 == 200 and c.get("choices") and c["choices"][0].get("finish_reason")]
            ok = s2 == 200 and content == "" and reasoning == reason and fins == ["stop"]
            detail = f"{s2} finish={fins} content={content!r} reasoning_eq={reasoning == reason}"
        else:
            m2 = r2["choices"][0]["message"] if s2 == 200 else {}
            content = message_text(m2)
            reasoning = m2.get("reasoning_content") or ""
            fin = r2["choices"][0].get("finish_reason") if s2 == 200 else None
            ok = s2 == 200 and content == "" and reasoning == reason and fin == "stop"
            detail = f"{s2} finish={fin} content={content!r} reasoning_eq={reasoning == reason}"
        check(f"stops ({profile['key']}, {'streamed' if stream else 'whole'}): "
              "a stop in content still cuts and keeps reasoning", ok, detail)


def run_nemochonk(base, profile):
    """The NemoChonk real-checkpoint protocol checks: low/high/max reasoning,
    stream parity, earlier-turn reasoning against the mistral-common reference,
    tool calls and their follow-up, schema output, Responses and Messages, and
    stop/max_tokens inside the reasoning block."""
    low, high, max_eff = profile["think_low"], profile["think_high"], {"reasoning_effort": "max"}
    q = user("What is 17 * 23? Answer with just the number.")

    # ---- plain chat at low, high and max ------------------------------------
    base_high = None
    for name, extra in [("low", low), ("high", high), ("max", max_eff)]:
        s, r = call(base, "/v1/chat/completions",
                    {"messages": q, "max_tokens": 512, "temperature": 0, **extra})
        cc = r["choices"][0] if s == 200 else {}
        m = cc.get("message", {})
        u = r.get("usage", {}) if s == 200 else {}
        rt = u.get("completion_tokens_details", {}).get("reasoning_tokens", -1)
        ok = (s == 200 and "391" in message_text(m) and len(m.get("reasoning_content") or "") > 0
              and cc.get("finish_reason") == "stop" and isinstance(rt, int) and 0 < rt <= u.get("completion_tokens", -1))
        if name == "high" and s == 200:
            base_high = (r, m, u)
        check(f"nemo chat reasoning_effort={name}: reasoning block, answer 391, finish stop, reasoning_tokens counted",
              ok, f"{s} finish={cc.get('finish_reason')} content={message_text(m)!r} "
                  f"reasoning={len(m.get('reasoning_content') or '')} chars usage={u}")

    # ---- streaming equals non-streaming -------------------------------------
    s, r = call(base, "/v1/chat/completions", {"messages": q, "max_tokens": 256, "temperature": 0, **high})
    m = r["choices"][0]["message"] if s == 200 else {}
    fin = r["choices"][0].get("finish_reason") if s == 200 else None
    s2, ch = call(base, "/v1/chat/completions",
                  {"messages": q, "max_tokens": 256, "temperature": 0, "stream": True, **high}, stream=True)
    sc = joined(ch, "content") if s2 == 200 else None
    sr = joined(ch, "reasoning_content") if s2 == 200 else None
    sfin = [c["choices"][0].get("finish_reason") for c in ch
            if s2 == 200 and c.get("choices") and c["choices"][0].get("finish_reason")]
    check("nemo chat streaming equals non-streaming (content, reasoning, finish_reason)",
          s == s2 == 200 and sc == (m.get("content") or "") and sr == (m.get("reasoning_content") or "")
          and sfin == [fin], f"content {sc!r} vs {m.get('content')!r}; reasoning {len(sr or '')} vs "
          f"{len(m.get('reasoning_content') or '')}; finish {sfin} vs {fin}")

    # ---- earlier-turn reasoning as mistral-common renders it ----------------
    fixture = json.load(open(os.path.join(ROOT, "crates/tenyak-tokenizer/tests/fixtures/mistral_chat_reference.json")))
    by_name = {c["name"]: c for c in fixture["chats"]}
    ref_ok = 0
    ref_names = ["multi_turn", "reasoning_tool_call_and_result", "tools_declared_max",
                 "multiple_tool_calls_and_result_order", "assistant_thinking_chunks",
                 "thinking_off_maps_low", "preserve_thinking_false", "consecutive_messages_aggregate"]
    for name in ref_names:
        case = by_name[name]
        body = {"messages": case["messages"]}
        for k in ("tools", "reasoning_effort", "enable_thinking", "preserve_thinking"):
            if case.get(k) is not None:
                body[k] = case[k]
        s, t = call(base, "/tokenize", body)
        if s == 200 and t.get("tokens") == case["ids"]:
            ref_ok += 1
        else:
            check(f"nemo /tokenize vs mistral-common reference {name}", False,
                  f"{s} tokens={str(t.get('tokens'))[:160] if s == 200 else str(t)[:160]} want={str(case['ids'])[:160]}")
    check(f"nemo /tokenize matches the mistral-common reference on {len(ref_names)} multi-turn/tool/reasoning chats",
          ref_ok == len(ref_names), f"{ref_ok}/{len(ref_names)}")

    if base_high:
        r, m, u = base_high
        msgs = q + [{"role": "assistant", "content": m.get("content"),
                     "reasoning_content": m.get("reasoning_content")},
                    {"role": "user", "content": "Now add 1 to that."}]
        s, r2 = call(base, "/v1/chat/completions", {"messages": msgs, "max_tokens": 256, "temperature": 0, **low})
        m2 = r2["choices"][0]["message"] if s == 200 else {}
        s3, tok = call(base, "/tokenize", {"messages": msgs, **low})
        s4, tok_alias = call(base, "/tokenize", {"messages": q + [
            {"role": "assistant", "content": m.get("content"), "reasoning": m.get("reasoning_content")},
            {"role": "user", "content": "Now add 1 to that."}], **low})
        s5, tok_drop = call(base, "/tokenize", {"messages": msgs, **low, "preserve_thinking": False})
        check("nemo multi-turn: earlier reasoning is in the prompt (matches /tokenize, alias agrees, preserve_thinking=false drops it), answer 392",
              s == 200 and "392" in message_text(m2)
              and s3 == 200 and u.get("prompt_tokens", -1) < tok.get("count", -1)
              and r2.get("usage", {}).get("prompt_tokens") == tok.get("count")
              and s4 == 200 and tok_alias.get("tokens") == tok.get("tokens")
              and s5 == 200 and tok_drop.get("count", 1 << 30) < tok.get("count", -1),
              f"{s} content={message_text(m2)!r} prompt={r2.get('usage', {}).get('prompt_tokens') if s == 200 else '?'} "
              f"tok={tok.get('count')} alias={tok_alias.get('count')} drop={tok_drop.get('count')}")

    # ---- tool calls: one and several tools, auto/required/named, follow-up ----
    weather = {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    clock = {"type": "function", "function": {
        "name": "get_time", "description": "Local time in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}

    def tool_calls(r, stream):
        if stream:
            return [tc for c in r if c.get("choices")
                    for tc in (c["choices"][0].get("delta", {}).get("tool_calls") or [])]
        return r["choices"][0]["message"].get("tool_calls") or []

    def finish_of(r, stream):
        if stream:
            fs = [c["choices"][0].get("finish_reason") for c in r
                  if c.get("choices") and c["choices"][0].get("finish_reason")]
            return fs[-1] if fs else None
        return r["choices"][0].get("finish_reason")

    def args_of(c):
        try:
            return json.loads(c["function"]["arguments"])
        except Exception:
            return {}

    s, r = call(base, "/v1/chat/completions", {
        "messages": user("What's the weather in Paris? Use the tool."), "tools": [weather],
        "max_tokens": 256, "temperature": 0, **low})
    calls = tool_calls(r, False) if s == 200 else []
    check("nemo tool call, one tool, auto: one get_weather(Paris), finish tool_calls",
          s == 200 and len(calls) == 1 and calls[0]["function"]["name"] == "get_weather"
          and "paris" in str(args_of(calls[0]).get("city", "")).lower() and finish_of(r, False) == "tool_calls",
          f"{s} {json.dumps(calls)[:240]}")

    s, r = call(base, "/v1/chat/completions", {
        "messages": user("What's the weather in Paris and the local time in Oslo? Use the tools."),
        "tools": [weather, clock], "max_tokens": 256, "temperature": 0, **low})
    calls = tool_calls(r, False) if s == 200 else []
    names = sorted(c["function"]["name"] for c in calls)
    check("nemo tool call, several tools, auto: parallel get_weather and get_time calls",
          s == 200 and names == ["get_time", "get_weather"] and finish_of(r, False) == "tool_calls"
          and any("paris" in str(args_of(c).get("city", "")).lower() for c in calls if c["function"]["name"] == "get_weather")
          and any("oslo" in str(args_of(c).get("city", "")).lower() for c in calls if c["function"]["name"] == "get_time"),
          f"{s} {json.dumps(calls)[:300]}")

    s, r = call(base, "/v1/chat/completions", {
        "messages": user("Hi! How are you today?"), "tools": [weather, clock], "tool_choice": "required",
        "max_tokens": 256, "temperature": 0, **low})
    calls = tool_calls(r, False) if s == 200 else []
    check("nemo tool_choice required on a greeting: a valid forced call",
          s == 200 and len(calls) >= 1 and all(c["function"]["name"] in ("get_weather", "get_time") for c in calls)
          and finish_of(r, False) == "tool_calls", f"{s} {json.dumps(calls)[:240]}")

    s, r = call(base, "/v1/chat/completions", {
        "messages": user("What's the weather in Paris for the next three days?"),
        "tools": [weather, clock], "tool_choice": {"type": "function", "function": {"name": "get_time"}},
        "max_tokens": 256, "temperature": 0, **low})
    calls = tool_calls(r, False) if s == 200 else []
    check("nemo tool_choice named get_time on a weather question: exactly one get_time call",
          s == 200 and len(calls) == 1 and calls[0]["function"]["name"] == "get_time"
          and finish_of(r, False) == "tool_calls", f"{s} {json.dumps(calls)[:240]}")

    # follow-up with the tool results
    s, r = call(base, "/v1/chat/completions", {
        "messages": user("What's the weather in Paris and the local time in Oslo? Use the tools."),
        "tools": [weather, clock], "max_tokens": 256, "temperature": 0, **low})
    cc = r["choices"][0] if s == 200 else {}
    calls = cc.get("message", {}).get("tool_calls") or []
    follow = [{"role": "user", "content": "What's the weather in Paris and the local time in Oslo? Use the tools."},
              {"role": "assistant", "content": None,
               "reasoning_content": cc.get("message", {}).get("reasoning_content"), "tool_calls": calls}]
    for c in calls:
        follow.append({"role": "tool", "tool_call_id": c.get("id"),
                       "content": "Paris: sunny, 20 C" if c["function"]["name"] == "get_weather" else "Oslo: 12:00"})
    follow.append({"role": "user", "content": "Summarise those results in one sentence."})
    s2, tok = call(base, "/tokenize", {"messages": follow, "tools": [weather, clock], **low})
    s2, rf = call(base, "/v1/chat/completions", {"messages": follow, "tools": [weather, clock],
                                                  "max_tokens": 256, "temperature": 0, **low})
    mf = rf["choices"][0] if s2 == 200 else {}
    text = message_text(mf.get("message", {}))
    check("nemo tool follow-up: the result turns render (/tokenize matches) and the model answers from them",
          s2 == 200 and len(calls) == 2 and rf.get("usage", {}).get("prompt_tokens") == tok.get("count")
          and mf.get("finish_reason") == "stop" and ("20" in text or "12:00" in text or "12" in text),
          f"{s2} prompt={rf.get('usage', {}).get('prompt_tokens') if s2 == 200 else '?'} tok={tok.get('count')} "
          f"finish={mf.get('finish_reason')} content={text!r}")

    # ---- JSON-schema output -------------------------------------------------
    schema = {"type": "object", "properties": {"answer": {"type": "integer"}, "even": {"type": "boolean"}},
              "required": ["answer", "even"], "additionalProperties": False}
    s, r = call(base, "/v1/chat/completions", {
        "messages": user("What is 6 * 7? Answer in JSON."), "max_tokens": 256, "temperature": 0,
        "response_format": json_schema_format("answer", schema), **low})
    m = r["choices"][0]["message"] if s == 200 else {}
    err = parses_and_validates(m.get("content"), schema) if s == 200 else str(r)[:200]
    check("nemo json_schema: the output parses, validates and holds the answer",
          s == 200 and err is None and r["choices"][0].get("finish_reason") == "stop"
          and json.loads(m.get("content")).get("answer") == 42,
          f"{err or ''} {message_text(m)[:160]!r}")

    # ---- /v1/responses and Anthropic /v1/messages ---------------------------
    resp_body = {"input": "What is 12 * 12? Answer briefly.", "max_output_tokens": 256,
                 "temperature": 0, "reasoning": {"effort": "low"}}
    s, r = call(base, "/v1/responses", resp_body)
    items = r.get("output", []) if s == 200 else []
    msg = next((o for o in items if o.get("type") == "message"), None)
    text = (msg or {}).get("content", [{}])[0].get("text", "") if msg else ""
    check("nemo /v1/responses: completed response with a reasoning item and a message containing 144",
          s == 200 and r.get("status") == "completed" and any(o.get("type") == "reasoning" for o in items)
          and msg is not None and "144" in text,
          f"{s} status={r.get('status') if s == 200 else str(r)[:160]} items={[o.get('type') for o in items]} text={text!r}")
    st = Stream(base, "/v1/responses", resp_body)
    st.ended.wait(120)
    kinds = [d.get("type") for _, d in st.named]
    final = st.named[-1][1].get("response", {}) if st.named else {}
    fmsg = next((o for o in final.get("output", []) if o.get("type") == "message"), None)
    ftext = (fmsg or {}).get("content", [{}])[0].get("text", "") if fmsg else ""
    check("nemo /v1/responses streamed: completed, the same message text as non-streamed",
          st.status == 200 and kinds and kinds[-1] == "response.completed" and responses_text(st.named) == text
          and ftext == text and final.get("status") == "completed",
          f"{st.status} kinds={kinds[:3]}...{kinds[-2:]} text={responses_text(st.named)!r} vs {text!r}")

    msg_body = {"model": "claude-any-name", "max_tokens": 256, "temperature": 0,
                "reasoning": {"effort": "low"}, "system": "You are terse.", "messages": user("What is 12 * 12? Answer briefly.")}
    s, _, r = anth(base, "/v1/messages", msg_body)
    blocks = r.get("content", []) if isinstance(r, dict) else []
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    s_tok, _, cnt = anth(base, "/v1/messages/count_tokens",
                         {"model": "x", "system": "You are terse.",
                          "messages": user("What is 12 * 12? Answer briefly.")})
    u = r.get("usage", {}) if isinstance(r, dict) else {}
    check("nemo /v1/messages: thinking + text blocks, stop end_turn, count_tokens matches the prompt",
          s == 200 and r.get("stop_reason") == "end_turn"
          and any(b.get("type") == "thinking" and b.get("thinking") for b in blocks)
          and "144" in text and s_tok == 200 and cnt.get("input_tokens") == u.get("input_tokens", -1) + u.get("cache_read_input_tokens", 0),
          f"{s} stop={r.get('stop_reason') if s == 200 else str(r)[:160]} blocks={[b.get('type') for b in blocks]} "
          f"text={text!r} count={cnt} usage={u}")
    st = Stream(base, "/v1/messages", msg_body, key=None, headers={"x-api-key": KEY})
    st.ended.wait(120)
    kinds = [d.get("type") for _, d in st.named]
    check("nemo /v1/messages streamed: the same text as non-streamed, message_stop with end_turn",
          st.status == 200 and kinds and kinds[-1] == "message_stop" and messages_text(st.named) == text,
          f"{st.status} kinds={kinds[:3]}...{kinds[-2:]} text={messages_text(st.named)!r} vs {text!r}")

    # ---- max_tokens and stop inside reasoning --------------------------------
    s, r = call(base, "/v1/chat/completions", {"messages": q, "max_tokens": 8, "temperature": 0, **high})
    m = r["choices"][0]["message"] if s == 200 else {}
    fin = r["choices"][0].get("finish_reason") if s == 200 else None
    s2, ch = call(base, "/v1/chat/completions",
                  {"messages": q, "max_tokens": 8, "temperature": 0, "stream": True, **high}, stream=True)
    sc = joined(ch, "content") if s2 == 200 else None
    sr = joined(ch, "reasoning_content") if s2 == 200 else None
    sfin = [c["choices"][0].get("finish_reason") for c in ch
            if s2 == 200 and c.get("choices") and c["choices"][0].get("finish_reason")]
    check("nemo max_tokens inside reasoning: finish length, reasoning non-empty, content empty, streaming matches",
          s == s2 == 200 and fin == "length" and sfin == ["length"]
          and len(m.get("reasoning_content") or "") > 0 and sr == m.get("reasoning_content")
          and (m.get("content") or "") == "" and (sc or "") == "",
          f"{s}/{s2} finish={fin}/{sfin} reasoning={len(m.get('reasoning_content') or '')}/{len(sr or '')} "
          f"content={m.get('content')!r}/{sc!r}")

    if base_high:
        _, mh, _ = base_high
        reason = mh.get("reasoning_content") or ""
        baseline_content = message_text(mh)
        _, tok = call(base, "/tokenize", {"prompt": reason, "return_token_strs": True})
        strs = tok.get("token_strs") or []
        stop = next((x for x in strs[:max(1, len(strs) // 2)]
                     if x and len(x.strip()) >= 2 and x in reason and x not in baseline_content and not x.isspace()), None)
        check("nemo stop inside reasoning: found a token-aligned reasoning-only stop string",
              stop is not None and baseline_content != "", repr(reason[:120]))
        if stop is not None and baseline_content:
            s, r = call(base, "/v1/chat/completions",
                        {"messages": q, "max_tokens": 512, "temperature": 0, "stop": [stop], **high})
            ms = r["choices"][0]["message"] if s == 200 else {}
            fin = r["choices"][0].get("finish_reason") if s == 200 else None
            s2, ch = call(base, "/v1/chat/completions",
                          {"messages": q, "max_tokens": 512, "temperature": 0, "stop": [stop], "stream": True, **high},
                          stream=True)
            sc = joined(ch, "content") if s2 == 200 else None
            sr = joined(ch, "reasoning_content") if s2 == 200 else None
            sfin = [c["choices"][0].get("finish_reason") for c in ch
                    if s2 == 200 and c.get("choices") and c["choices"][0].get("finish_reason")]
            rtext = ms.get("reasoning_content") or ""
            check("nemo stop inside reasoning: does not fire, full reasoning and answer returned, streaming matches",
                  s == s2 == 200 and fin == "stop" and sfin == ["stop"]
                  and rtext == reason and (ms.get("content") or "") == baseline_content
                  and sc == baseline_content and sr == reason,
                  f"{s}/{s2} stop={stop!r} finish={fin}/{sfin} reasoning_len={len(rtext)}=={len(reason)} "
                  f"content={ms.get('content')!r} vs {baseline_content!r} stream_eq={sc == baseline_content and sr == reason}")

            # Anthropic stop_sequences must use the same scoping, streamed and whole.
            anth_body = {"model": "claude-any-name", "max_tokens": 512, "temperature": 0,
                         "output_config": {"effort": "high"}, "messages": q}
            s3, _, r3 = anth(base, "/v1/messages", {**anth_body, "stop_sequences": [stop]})
            blocks = r3.get("content", []) if isinstance(r3, dict) else []
            text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            thinking = "".join(b.get("thinking", "") for b in blocks if b.get("type") == "thinking")
            st = Stream(base, "/v1/messages", {**anth_body, "stop_sequences": [stop]}, key=None,
                        headers={"x-api-key": KEY})
            st.ended.wait(120)
            md = next((d for _, d in st.named if d.get("type") == "message_delta"), {})
            sthinking = "".join(d.get("delta", {}).get("thinking", "") for _, d in st.named
                                if d.get("type") == "content_block_delta")
            kinds = [d.get("type") for _, d in st.named]
            check("nemo /v1/messages stop_sequences inside reasoning: full answer, end_turn, null stop_sequence, streamed matches",
                  s3 == st.status == 200 and r3.get("stop_reason") == "end_turn"
                  and isinstance(r3, dict) and "stop_sequence" in r3 and r3["stop_sequence"] is None
                  and text == baseline_content and thinking == reason
                  and kinds and kinds[-1] == "message_stop" and messages_text(st.named) == baseline_content
                  and sthinking == reason and md.get("delta", {}).get("stop_reason") == "end_turn"
                  and "stop_sequence" in md.get("delta", {})
                  and md["delta"]["stop_sequence"] is None,
                  f"{s3}/{st.status} stop_reason={r3.get('stop_reason') if isinstance(r3, dict) else r3} "
                  f"stop_sequence={r3.get('stop_sequence') if isinstance(r3, dict) else None} text={text!r} "
                  f"stream_text={messages_text(st.named)!r} thinking_eq={thinking == reason}/{sthinking == reason}")

            s4, _, r4 = anth(base, "/v1/messages", {**anth_body, "stop_sequences": [baseline_content]})
            blocks = r4.get("content", []) if isinstance(r4, dict) else []
            text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            thinking4 = "".join(b.get("thinking", "") for b in blocks if b.get("type") == "thinking")
            st2 = Stream(base, "/v1/messages", {**anth_body, "stop_sequences": [baseline_content]},
                         key=None, headers={"x-api-key": KEY})
            st2.ended.wait(120)
            md2 = next((d for _, d in st2.named if d.get("type") == "message_delta"), {})
            sthinking2 = "".join(d.get("delta", {}).get("thinking", "") for _, d in st2.named
                                 if d.get("type") == "content_block_delta")
            kinds2 = [d.get("type") for _, d in st2.named]
            check("nemo /v1/messages stop_sequences in content: stop_sequence names the match, cuts text, keeps thinking, streamed matches",
                  s4 == st2.status == 200 and r4.get("stop_reason") == "stop_sequence"
                  and r4.get("stop_sequence") == baseline_content and text == "" and thinking4 == reason
                  and kinds2 and kinds2[-1] == "message_stop" and messages_text(st2.named) == ""
                  and sthinking2 == reason and md2.get("delta", {}).get("stop_reason") == "stop_sequence"
                  and md2.get("delta", {}).get("stop_sequence") == baseline_content,
                  f"{s4}/{st2.status} stop_reason={r4.get('stop_reason') if isinstance(r4, dict) else r4} "
                  f"stop_sequence={r4.get('stop_sequence') if isinstance(r4, dict) else None} text={text!r} "
                  f"stream_text={messages_text(st2.named)!r} thinking_eq={thinking4 == reason}/{sthinking2 == reason}")

    # ---- image input: base64, one and several, streaming, follow-up -------------
    if profile["vision"]:
        b64 = base64.b64encode(open(os.path.join(ROOT, "refdata/test-image.png"), "rb").read()).decode()
        part = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}
        def image_msgs(parts, text):
            return [{"role": "user", "content": list(parts) + [{"type": "text", "text": text}]}]
        def answer_len(r, s):
            if s != 200:
                return 0
            m = r["choices"][0]["message"]
            return len(m.get("reasoning_content") or "") + len(m.get("content") or "")
        one = image_msgs([part], "Describe this image in one sentence.")
        s, r = call(base, "/v1/chat/completions",
                    {"messages": one, "max_tokens": 64, "temperature": 0, **low})
        m = r["choices"][0]["message"] if s == 200 else {}
        u = r.get("usage", {}) if s == 200 else {}
        s_tok, tok = call(base, "/tokenize", {"messages": one, **low})
        one_ok = (s == 200 and s_tok == 200 and answer_len(r, s) > 0
                  and u.get("prompt_tokens") == tok.get("count") and u.get("prompt_tokens", 0) > 400)
        check("nemo image chat, base64 one image: answered, prompt tokens match /tokenize (image rows expanded)",
              one_ok, f"{s}/{s_tok} prompt {u.get('prompt_tokens')} vs tokenize {tok.get('count')} "
              f"answer {answer_len(r, s)} chars finish {r['choices'][0].get('finish_reason') if s == 200 else '?'}")
        s2, ch = call(base, "/v1/chat/completions",
                      {"messages": one, "max_tokens": 64, "temperature": 0, "stream": True, **low}, stream=True)
        sc = joined(ch, "content") if s2 == 200 else None
        sr = joined(ch, "reasoning_content") if s2 == 200 else None
        sfin = [c["choices"][0].get("finish_reason") for c in ch
                if s2 == 200 and c.get("choices") and c["choices"][0].get("finish_reason")]
        check("nemo image chat streaming equals non-streaming (content, reasoning, finish_reason)",
              s == s2 == 200 and sc == (m.get("content") or "") and sr == (m.get("reasoning_content") or "")
              and sfin == [r["choices"][0].get("finish_reason")],
              f"{s}/{s2} content {len(sc or '')} vs {len(m.get('content') or '')}; "
              f"reasoning {len(sr or '')} vs {len(m.get('reasoning_content') or '')}; finish {sfin}")

        two = image_msgs([part, part], "Compare the two images.")
        s3, r3 = call(base, "/v1/chat/completions",
                      {"messages": two, "max_tokens": 64, "temperature": 0, **low})
        u3 = r3.get("usage", {}) if s3 == 200 else {}
        s_tok3, tok3 = call(base, "/tokenize", {"messages": two, **low})
        check("nemo image chat, several images: answered, prompt tokens match /tokenize (both images expanded)",
              s3 == 200 and s_tok3 == 200 and answer_len(r3, s3) > 0
              and u3.get("prompt_tokens") == tok3.get("count")
              and u3.get("prompt_tokens", 0) > 2 * 400 and u3.get("prompt_tokens", 0) > u.get("prompt_tokens", 0),
              f"{s3}/{s_tok3} prompt {u3.get('prompt_tokens')} vs tokenize {tok3.get('count')} "
              f"(one image {u.get('prompt_tokens')}) answer {answer_len(r3, s3)} chars")
        s4, ch4 = call(base, "/v1/chat/completions",
                       {"messages": two, "max_tokens": 64, "temperature": 0, "stream": True, **low}, stream=True)
        sc4 = joined(ch4, "content") if s4 == 200 else None
        sr4 = joined(ch4, "reasoning_content") if s4 == 200 else None
        sfin4 = [c["choices"][0].get("finish_reason") for c in ch4
                 if s4 == 200 and c.get("choices") and c["choices"][0].get("finish_reason")]
        m3 = r3["choices"][0]["message"] if s3 == 200 else {}
        check("nemo several-images chat streaming equals non-streaming",
              s3 == s4 == 200 and sc4 == (m3.get("content") or "") and sr4 == (m3.get("reasoning_content") or "")
              and sfin4 == [r3["choices"][0].get("finish_reason")],
              f"{s3}/{s4} content {len(sc4 or '')} vs {len(m3.get('content') or '')}; "
              f"reasoning {len(sr4 or '')} vs {len(m3.get('reasoning_content') or '')}; finish {sfin4}")

        if one_ok:
            # The default --prefix-min-split (2048) only snapshots a message boundary
            # that far into the prompt; a system prompt past it puts a cache point
            # before the image span, so the follow-up turn must hit there.
            sys_text = open(os.path.join(ROOT, "refdata/prompts/essay.txt")).read()[:14000]
            first = [{"role": "system", "content": sys_text}] + one
            s0, r0 = call(base, "/v1/chat/completions",
                          {"messages": first, "max_tokens": 32, "temperature": 0, **low})
            m0 = r0["choices"][0]["message"] if s0 == 200 else {}
            s_tok0, tok0 = call(base, "/tokenize", {"messages": first, **low})
            follow = first + [{"role": "assistant", "content": m0.get("content") or "",
                               "reasoning_content": m0.get("reasoning_content")},
                              {"role": "user", "content": "What colours are in it?"}]
            s5, r5 = call(base, "/v1/chat/completions",
                          {"messages": follow, "max_tokens": 32, "temperature": 0, **low})
            u5 = r5.get("usage", {}) if s5 == 200 else {}
            cached5 = u5.get("prompt_tokens_details", {}).get("cached_tokens", -1)
            check("nemo image follow-up turn: prefix-cache hit at the boundary before the image span, answered",
                  s0 == 200 and s5 == 200 and s_tok0 == 200
                  and r0.get("usage", {}).get("prompt_tokens") == tok0.get("count")
                  and tok0.get("count", 0) > 2048
                  and cached5 > 0 and cached5 < u5.get("prompt_tokens", 0) and answer_len(r5, s5) > 0,
                  f"{s0}/{s5} prompt {r0.get('usage', {}).get('prompt_tokens') if s0 == 200 else '?'} "
                  f"(tokenize {tok0.get('count')}), follow-up {u5.get('prompt_tokens')} cached {cached5} "
                  f"answer {answer_len(r5, s5)} chars")


# ---- structured outputs -----------------------------------------------------------
try:
    import jsonschema as _jsonschema
except ImportError:
    _jsonschema = None


def mini_validate(v, s, root):
    """The subset of JSON Schema the suite uses; returns an error string or None."""
    if "$ref" in s:
        node = root
        for part in s["$ref"].lstrip("#/").split("/"):
            node = node[part]
        return mini_validate(v, node, root)
    if "anyOf" in s:
        return None if any(mini_validate(v, a, root) is None for a in s["anyOf"]) else f"{v!r} matches no anyOf branch"
    if "enum" in s and v not in s["enum"]:
        return f"{v!r} not in {s['enum']}"
    t = s.get("type")
    types = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}
    if t == "integer" and not (isinstance(v, int) and not isinstance(v, bool)):
        return f"{v!r} is not an integer"
    if t == "number" and not (isinstance(v, (int, float)) and not isinstance(v, bool)):
        return f"{v!r} is not a number"
    if t in types and not isinstance(v, types[t]):
        return f"{v!r} is not {t}"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if "minimum" in s and v < s["minimum"] or "maximum" in s and v > s["maximum"]:
            return f"{v} out of range"
    if isinstance(v, str) and "pattern" in s and not re.search(s["pattern"], v):
        return f"{v!r} does not match {s['pattern']}"
    if isinstance(v, list):
        if len(v) < s.get("minItems", 0) or len(v) > s.get("maxItems", 1 << 30):
            return f"{len(v)} items"
        for x in v:
            e = mini_validate(x, s.get("items", {}), root)
            if e:
                return e
    if isinstance(v, dict):
        for k in s.get("required", []):
            if k not in v:
                return f"missing {k}"
        props = s.get("properties", {})
        for k, x in v.items():
            if k in props:
                e = mini_validate(x, props[k], root)
                if e:
                    return e
            elif s.get("additionalProperties") is False:
                return f"unexpected key {k}"
    return None


def validate(value, schema):
    if _jsonschema is not None:
        try:
            _jsonschema.validate(value, schema)
            return None
        except _jsonschema.ValidationError as e:
            return e.message
    return mini_validate(value, schema, schema)


def parses_and_validates(text, schema):
    try:
        v = json.loads(text)
    except (json.JSONDecodeError, TypeError) as e:
        return f"not JSON: {e}"
    return validate(v, schema)


SCHEMAS = {
    "nested objects": {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "author": {"type": "object", "properties": {
                "name": {"type": "string"},
                "born": {"type": "object", "properties": {"year": {"type": "integer"}, "city": {"type": "string"}},
                         "required": ["year", "city"], "additionalProperties": False}},
                "required": ["name", "born"], "additionalProperties": False}},
        "required": ["title", "author"], "additionalProperties": False},
    "enums": {
        "type": "object",
        "properties": {"sentiment": {"type": "string", "enum": ["positive", "negative", "neutral"]},
                       "confidence": {"enum": ["low", "medium", "high"]},
                       "score": {"type": "integer", "minimum": 1, "maximum": 5}},
        "required": ["sentiment", "confidence", "score"], "additionalProperties": False},
    "arrays": {
        "type": "object",
        "properties": {"steps": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 5},
                       "matrix": {"type": "array", "items": {"type": "array", "items": {"type": "integer"},
                                                             "minItems": 2, "maxItems": 2}, "minItems": 2, "maxItems": 2}},
        "required": ["steps", "matrix"], "additionalProperties": False},
    "$ref": {
        "type": "object",
        "$defs": {"point": {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                            "required": ["x", "y"], "additionalProperties": False}},
        "properties": {"start": {"$ref": "#/$defs/point"}, "end": {"$ref": "#/$defs/point"},
                       "waypoints": {"type": "array", "items": {"$ref": "#/$defs/point"}, "maxItems": 3}},
        "required": ["start", "end", "waypoints"], "additionalProperties": False},
    "anyOf": {
        "type": "object",
        "properties": {"result": {"anyOf": [
            {"type": "object", "properties": {"ok": {"const": True}, "value": {"type": "integer"}},
             "required": ["ok", "value"], "additionalProperties": False},
            {"type": "object", "properties": {"ok": {"const": False}, "error": {"type": "string"}},
             "required": ["ok", "error"], "additionalProperties": False}]},
            "note": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
        "required": ["result", "note"], "additionalProperties": False},
}
PROMPTS = {
    "nested objects": "Describe the novel Moby-Dick: its title and its author (name, birth year and birth city).",
    "enums": "Classify the sentiment of this review: 'The battery died after two days and support never replied.'",
    "arrays": "Give the steps to boil an egg, and the 2x2 identity matrix.",
    "$ref": "Plan a short walk on a grid from (0, 0) to (3, 4) with one or two waypoints.",
    "anyOf": "Compute 6 * 7 and report the result; add a short note or null.",
}


def json_schema_format(name, schema):
    return {"type": "json_schema", "json_schema": {"name": name.replace(" ", "_").replace("$", "ref"),
                                                   "schema": schema, "strict": True}}


def run_structured(base, tiny, profile):
    if tiny:
        return run_structured_tiny(base)
    print(f"structured outputs: validating with {'jsonschema' if _jsonschema else 'the built-in validator'}")
    # ---- the schema suite, thinking off and on ----------------------------------
    for name, schema in SCHEMAS.items():
        for think in (False, True):
            extra = profile["think_high"] if think and not profile["can_disable_thinking"] else (
                {"reasoning_effort": "low"} if think else profile["think_off"])
            s, r = call(base, "/v1/chat/completions", {
                "messages": user(PROMPTS[name] + " Answer in JSON."), "temperature": 0, "max_tokens": 4096,
                "response_format": json_schema_format(name, schema), **extra})
            m = r["choices"][0]["message"] if s == 200 else {}
            err = parses_and_validates(m.get("content"), schema) if s == 200 else str(r)[:200]
            reasoned = bool(m.get("reasoning_content"))
            want_reasoned = think if profile["can_disable_thinking"] else True
            check(f"json_schema {name}, thinking {'on' if think else 'off'}: the output parses and validates"
                  + (", after a reasoning block" if think else ""),
                  s == 200 and err is None and reasoned == want_reasoned and r["choices"][0]["finish_reason"] == "stop",
                  f"{err or ''} {(m.get('content') or '')[:160]!r} reasoning {len(m.get('reasoning_content') or '')} chars")

    schema = SCHEMAS["enums"]
    s, ch = call(base, "/v1/chat/completions", {
        "messages": user(PROMPTS["enums"]), "temperature": 0.7, "seed": 3, "max_tokens": 2048, "stream": True,
        "response_format": json_schema_format("enums", schema)}, stream=True)
    text = joined(ch, "content") if s == 200 else ""
    err = parses_and_validates(text, schema) if s == 200 else str(ch)[:200]
    check("json_schema, streamed and sampled: the concatenated deltas validate", s == 200 and err is None,
          f"{err or ''} {text[:160]!r}")

    # the mask does the work: prose asked for, JSON delivered; control: without
    # response_format the same request is prose
    haiku = user("Write a haiku about autumn leaves.")
    no_think = {**profile["think_off"], "temperature": 0, "max_tokens": 400}
    s, r = call(base, "/v1/chat/completions", {"messages": haiku, "response_format": {"type": "json_object"}, **no_think})
    c = r["choices"][0]["message"]["content"] if s == 200 else ""
    err = parses_and_validates(c, {"type": "object"})
    check("json_object on a prose request: a JSON object anyway", s == 200 and err is None, f"{err or ''} {c[:160]!r}")
    s, r = call(base, "/v1/chat/completions", {"messages": haiku, **no_think})
    c = r["choices"][0]["message"]["content"] if s == 200 else ""
    check("CONTROL: the same request without response_format is not JSON",
          s == 200 and parses_and_validates(c, {"type": "object"}) is not None, repr(c[:120]))

    # ---- tool_choice -------------------------------------------------------------
    weather = {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city", "strict": True,
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            "days": {"type": "integer", "minimum": 1, "maximum": 7}},
            "required": ["city", "unit", "days"], "additionalProperties": False}}}
    clock = {"type": "function", "function": {
        "name": "get_time", "description": "Local time in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                        "zone": {"$ref": "#/$defs/zone"}},
                       "$defs": {"zone": {"type": "object", "properties": {"utc_offset": {"type": "integer"}},
                                          "required": ["utc_offset"], "additionalProperties": False}},
                       "required": ["city"], "additionalProperties": False}}}
    params = {"get_weather": weather["function"]["parameters"], "get_time": clock["function"]["parameters"]}

    def calls_of(s, r, stream):
        if s != 200:
            return None, None
        if stream:
            calls = [tc for c in r if c.get("choices") for tc in c["choices"][0]["delta"].get("tool_calls") or []]
            fin = [c["choices"][0]["finish_reason"] for c in r if c.get("choices") and c["choices"][0]["finish_reason"]]
            return calls, fin[-1] if fin else None
        return r["choices"][0]["message"].get("tool_calls") or [], r["choices"][0]["finish_reason"]

    def calls_ok(calls, names):
        if not calls:
            return "no tool calls"
        for c in calls:
            n = c["function"]["name"]
            if n not in names:
                return f"called {n}"
            try:
                args = json.loads(c["function"]["arguments"])
            except json.JSONDecodeError as e:
                return f"arguments not JSON: {e}"
            e = validate(args, params[n])
            if e:
                return f"{n}: {e}"
        return None

    hello = user("Hi! How are you today?")
    for think in (False, True):
        extra = profile["think_high"] if think and not profile["can_disable_thinking"] else (
            {"reasoning_effort": "low"} if think else profile["think_off"])
        for stream in (False, True):
            s, r = call(base, "/v1/chat/completions", {"messages": hello, "tools": [weather, clock], "tool_choice": "required",
                                                       "temperature": 0, "max_tokens": 4096, "stream": stream, **extra},
                        stream=stream)
            calls, fin = calls_of(s, r, stream)
            err = calls_ok(calls, params) if calls is not None else str(r)[:200]
            check(f"tool_choice required on a greeting, thinking {'on' if think else 'off'}"
                  f"{', streamed' if stream else ''}: a valid call anyway",
                  err is None and fin == "tool_calls", f"{err or ''} {json.dumps(calls)[:200]} finish={fin}")
    s, r = call(base, "/v1/chat/completions", {"messages": hello, "tools": [weather, clock], "temperature": 0,
                                               "max_tokens": 1024, **profile["think_off"]})
    check("CONTROL: the same greeting with tool_choice auto calls nothing",
          s == 200 and not r["choices"][0]["message"].get("tool_calls"), str(r)[:160])

    tq = user("What's the weather in Paris for the next three days?")
    s, r = call(base, "/v1/chat/completions", {
        "messages": tq, "tools": [weather, clock], "temperature": 0, "max_tokens": 2048,
        "tool_choice": {"type": "function", "function": {"name": "get_time"}},
        **profile["think_off"]})
    calls, fin = calls_of(s, r, False)
    err = calls_ok(calls, ["get_time"]) if calls is not None else str(r)[:200]
    check("tool_choice naming get_time on a weather question: exactly one get_time call",
          err is None and len(calls) == 1 and fin == "tool_calls", f"{err or ''} {json.dumps(calls)[:200]}")
    s, r = call(base, "/v1/chat/completions", {
        "messages": user("What's the weather in Paris and in Oslo for the next two days, in fahrenheit?"),
        "tools": [weather, clock], "temperature": 0, "max_tokens": 4096})
    calls, fin = calls_of(s, r, False)
    err = calls_ok(calls, ["get_weather"]) if calls is not None else str(r)[:200]
    check("a strict tool under tool_choice auto: its calls validate",
          err is None and fin == "tool_calls", f"{err or ''} {json.dumps(calls)[:240]}")
    s, r = call(base, "/v1/chat/completions", {
        "messages": user("Weather in Paris and in Oslo, one day, celsius."), "tools": [weather, clock],
        "tool_choice": "required", "parallel_tool_calls": False, "temperature": 0, "max_tokens": 2048,
        **profile["think_off"]})
    calls, fin = calls_of(s, r, False)
    check("parallel_tool_calls false: one call", s == 200 and calls is not None and len(calls) == 1,
          json.dumps(calls)[:200])

    # ---- refused at submit time ----------------------------------------------------
    refuse_structured(base)


def refuse_structured(base, tiny=False):
    q = user("Hello")
    # (what, request fields, a phrase the error message must contain)
    bad = [("an invalid schema", {"response_format": json_schema_format("x", {"type": "objekt"})}, "objekt"),
           ("a dangling $ref", {"response_format": json_schema_format("x", {"$ref": "#/$defs/missing"})}, "missing"),
           ("an unsatisfiable schema", {"response_format": json_schema_format(
               "x", {"type": "integer", "minimum": 5, "maximum": 1})}, "nsatisfiable"),
           ("response_format regex", {"response_format": {"type": "regex", "regex": "a+"}}, "regex"),
           ("json_schema without json_schema", {"response_format": {"type": "json_schema"}}, "json_schema"),
           ("tool_choice required without tools", {"tool_choice": "required"}, "requires tools"),
           ("tool_choice naming an unknown tool", {"tools": [{"type": "function", "function": {"name": "f"}}],
                                                   "tool_choice": {"type": "function", "function": {"name": "g"}}},
            "not among the tools"),
           ("tool_choice always", {"tool_choice": "always"}, "always")]
    if tiny:
        bad.append(("a forced tool call without <tool_call> control tokens",
                    {"tools": [{"type": "function", "function": {"name": "f"}}], "tool_choice": "required"},
                    "control tokens"))
    for what, body, phrase in bad:
        s, r = call(base, "/v1/chat/completions", {"messages": q, "max_tokens": 8, **body})
        msg = r.get("error", {}).get("message", "") if isinstance(r, dict) else str(r)
        check(f"refused at submit: {what}", s == 400 and phrase in msg, f"{s} {msg[:160]}")


def run_structured_tiny(base):
    # A random 256-token model writes valid JSON only if the mask makes it.
    # Compact JSON (llguidance's `x-guidance`) keeps the output inside the
    # tiny server's 64-token limit.
    schema = {"type": "object", "x-guidance": {"whitespace_flexible": False},
              "properties": {"a": {"enum": ["x", "yy"]}, "b": {"type": "boolean"},
                             "c": {"type": "integer", "minimum": 0, "maximum": 9},
                             "d": {"type": "array", "items": {"enum": [1, 2]}, "minItems": 1, "maxItems": 2}},
              "required": ["a", "b", "c", "d"], "additionalProperties": False}
    plain = {k: v for k, v in schema.items() if k != "x-guidance"}
    rf = json_schema_format("t", schema)
    q = user("JSON please")
    good, outs = 0, []
    for seed in range(6):
        s, r = call(base, "/v1/chat/completions", {"messages": q, "max_tokens": 64, "temperature": 1.0, "top_k": -1,
                                                   "top_p": 1.0, "seed": seed, "response_format": rf})
        c = r["choices"][0]["message"]["content"] if s == 200 else str(r)
        err = parses_and_validates(c, plain) if s == 200 else c
        good += err is None and r["choices"][0]["finish_reason"] == "stop"
        outs.append(c)
    check("tiny model, json_schema, 6 seeds: every output parses, validates and ends", good == 6, " | ".join(outs)[:300])
    check("... and the seeds give different outputs", len(set(outs)) > 1, f"{len(set(outs))} distinct")
    s, ch = call(base, "/v1/chat/completions", {"messages": q, "max_tokens": 64, "temperature": 1.0, "seed": 11,
                                                "stream": True, "response_format": rf}, stream=True)
    text = joined(ch, "content") if s == 200 else ""
    err = parses_and_validates(text, plain)
    check("tiny model, json_schema streamed: the deltas validate", s == 200 and err is None, f"{err or ''} {text!r}")
    bad = 0
    for seed in range(6):
        s, r = call(base, "/v1/chat/completions", {"messages": q, "max_tokens": 64, "temperature": 1.0, "top_k": -1,
                                                   "top_p": 1.0, "seed": seed})
        bad += s == 200 and parses_and_validates(r["choices"][0]["message"]["content"], plain) is not None
    check("CONTROL: without response_format the same requests are not valid JSON", bad == 6, f"{bad} of 6 invalid")
    refuse_structured(base, tiny=True)


# ---- logprobs, prompt logprobs, logit_bias --------------------------------------------
def chat_lp(r):
    return (r["choices"][0].get("logprobs") or {}).get("content") or []


def stream_chat_lp(chunks):
    return [e for c in chunks if c.get("choices") for e in ((c["choices"][0].get("logprobs") or {}).get("content") or [])]


def stream_legacy_lp(chunks):
    out = {"tokens": [], "token_logprobs": [], "top_logprobs": [], "text_offset": []}
    for c in chunks:
        lp = c["choices"][0].get("logprobs") if c.get("choices") else None
        for k in out:
            out[k] += (lp or {}).get(k) or []
    return out


def legacy_ok(lp, n, k):
    """completions' logprobs object: n entries, each top dict <= k + 1 and holding the token"""
    keys = ("tokens", "token_logprobs", "top_logprobs", "text_offset")
    if not lp or any(len(lp.get(x) or []) != n for x in keys):
        return False
    offs = lp["text_offset"]
    for t, x, top in zip(lp["tokens"], lp["token_logprobs"], lp["top_logprobs"]):
        if x is None:
            continue
        if not (x <= 0 and isinstance(top, dict) and len(top) <= k + 1 and t in top and abs(top[t] - x) < 1e-6
                and max(top.values()) >= x):
            return False
    return all(a <= b for a, b in zip(offs, offs[1:]))


def lmeval_loglikelihood(choice, ctxlen):
    """lm-eval-harness's parse_logprobs for one choice (local-completions, max_tokens 1)"""
    lps = choice["logprobs"]["token_logprobs"][ctxlen:-1]
    tops = choice["logprobs"]["top_logprobs"][ctxlen:-1]
    return sum(lps), all(x == max(t.values()) for x, t in zip(lps, tops))


def run_logprobs(base, tiny, profile):
    no_think = {} if tiny else profile["think_off"]
    n = 16 if tiny else 32
    q = user("Name three colours and three animals.")
    # ---- chat ------------------------------------------------------------------------
    body = {"messages": q, "max_tokens": n, "temperature": 0, "logprobs": True, "top_logprobs": 3, **no_think}
    s, r = call(base, "/v1/chat/completions", body)
    lp = chat_lp(r) if s == 200 else []
    ntok = r["usage"]["completion_tokens"] if s == 200 else -1
    shape = (len(lp) == ntok > 0 and all(
        set(e) == {"token", "logprob", "bytes", "top_logprobs"} and len(e["top_logprobs"]) == 3 and e["logprob"] <= 0
        and all(set(t) == {"token", "logprob", "bytes"} for t in e["top_logprobs"])
        and [t["logprob"] for t in e["top_logprobs"]] == sorted((t["logprob"] for t in e["top_logprobs"]), reverse=True)
        for e in lp))
    greedy = all(e["token"] == e["top_logprobs"][0]["token"] and e["logprob"] == e["top_logprobs"][0]["logprob"] for e in lp)
    check("chat logprobs + top_logprobs 3: one entry per token, OpenAI's shape, greedy picks the top-1",
          s == 200 and shape and greedy, f"{len(lp)} entries for {ntok} tokens: {json.dumps(lp[:1])[:200]}")
    s2, ch = call(base, "/v1/chat/completions", {**body, "stream": True}, stream=True)
    slp = stream_chat_lp(ch) if s2 == 200 else None
    check("chat logprobs streamed: the chunks' entries are the non-streamed ones", slp == lp, f"{len(slp or [])} entries")
    s3, r3 = call(base, "/v1/chat/completions", {"messages": q, "max_tokens": 4, "temperature": 0, **no_think})
    check("without logprobs a chat choice says logprobs: null", s3 == 200 and r3["choices"][0].get("logprobs", 1) is None)

    # ---- completions -------------------------------------------------------------------
    prompt = "The quick brown fox jumps over the lazy dog. The quick brown"
    cb = {"prompt": prompt, "max_tokens": n, "temperature": 0, "logprobs": 2}
    s, r = call(base, "/v1/completions", cb)
    clp = r["choices"][0]["logprobs"] if s == 200 else None
    ntok = r["usage"]["completion_tokens"] if s == 200 else -1
    check("completions logprobs 2: tokens, token_logprobs, top_logprobs (<= 3, with the token), text_offset",
          s == 200 and legacy_ok(clp, ntok, 2) and clp["text_offset"][0] == 0, json.dumps(clp)[:200])
    s2, ch = call(base, "/v1/completions", {**cb, "stream": True}, stream=True)
    check("completions logprobs streamed: the chunks' entries are the non-streamed ones",
          s2 == 200 and stream_legacy_lp(ch) == clp, json.dumps(stream_legacy_lp(ch) if s2 == 200 else ch)[:200])

    # ---- echo, prompt logprobs, max_tokens 0 -------------------------------------------------
    s, ids = 0, None
    s, r = call(base, "/v1/completions", {"prompt": prompt, "max_tokens": 0, "echo": True, "logprobs": 1,
                                          "prompt_logprobs": 2})
    if s == 200:
        c = r["choices"][0]
        lp, plp = c["logprobs"], c.get("prompt_logprobs")
        npr = r["usage"]["prompt_tokens"]
        same = plp is not None and len(plp) == npr and plp[0] is None and all(
            x is not None and 1 <= len(x) <= 3 and all(e["rank"] >= 1 for e in x.values()) for x in plp[1:])
        agree = plp is not None and all(
            any(abs(e["logprob"] - lp["token_logprobs"][i]) == 0 and e["decoded_token"] == lp["tokens"][i] for e in plp[i].values())
            for i in range(1, npr))
        check("echo + logprobs 1 + max_tokens 0: the prompt's text and logprobs, no token, finish length",
              c["text"] == prompt and r["usage"]["completion_tokens"] == 0 and c["finish_reason"] == "length"
              and legacy_ok(lp, npr, 1) and lp["token_logprobs"][0] is None and lp["top_logprobs"][0] is None,
              json.dumps(lp)[:200])
        check("prompt_logprobs (vLLM's shape): null first, then the token and its rank; equal to echo's token_logprobs",
              same and agree, json.dumps(plp[:3] if plp else r)[:200])
    else:
        check("echo + logprobs + max_tokens 0", False, str(r)[:200])
    s, r = call(base, "/v1/completions", {"prompt": prompt, "max_tokens": 0})
    check("max_tokens 0 without echo or prompt_logprobs is refused", s == 400, str(r)[:150])
    s, r = call(base, "/v1/completions", {"prompt": prompt, "max_tokens": 3, "echo": True, "temperature": 0})
    s2, r2 = call(base, "/v1/completions", {"prompt": prompt, "max_tokens": 3, "temperature": 0})
    check("echo without logprobs: the prompt, then the completion",
          s == 200 and s2 == 200 and r["choices"][0]["text"] == prompt + r2["choices"][0]["text"])

    # ---- lm-eval-harness's loglikelihood request (local-completions, tokenized) --------------
    # payload exactly as lm_eval/models/openai_completions.py sends it; the
    # context is the prompt's tokens, the continuation a few more
    # token ids: the prompt's own, read back from prompt_logprobs (the first
    # key of each entry is the token itself; the first token has no entry)
    s0, r0 = call(base, "/v1/completions", {"prompt": prompt, "max_tokens": 0, "prompt_logprobs": 0})
    ctx_ids = [int(next(iter(x))) for x in r0["choices"][0]["prompt_logprobs"][1:]] if s0 == 200 else []
    if len(ctx_ids) > 6:
        ctxlen = len(ctx_ids) - 4

        def payload(toks):
            return {"model": "m", "prompt": toks, "temperature": 0, "max_tokens": 1, "logprobs": 1, "seed": 1234,
                    "echo": True}
        s, one = call(base, "/v1/completions", payload([ctx_ids]))
        s2, two = call(base, "/v1/completions", payload([ctx_ids, ctx_ids[:ctxlen + 2]]))
        s3, zero = call(base, "/v1/completions", {"prompt": ctx_ids, "max_tokens": 0, "echo": True, "logprobs": 1})
        ok = s == s2 == s3 == 200 and len(one["choices"]) == 1 and len(two["choices"]) == 2
        ll = greedy = ll0 = None
        if ok:
            c = one["choices"][0]
            ll, greedy = lmeval_loglikelihood(c, ctxlen)
            ll0 = sum(zero["choices"][0]["logprobs"]["token_logprobs"][ctxlen:])
            ok = (len(c["logprobs"]["token_logprobs"]) == len(ctx_ids) + 1 and ll < 0 and ll == ll0
                  and [x["index"] for x in two["choices"]] == [0, 1]
                  and len(two["choices"][1]["logprobs"]["token_logprobs"]) == ctxlen + 3
                  and two["usage"]["prompt_tokens"] == 2 * ctxlen + 6)
        check("lm-eval-harness loglikelihood payload ([[ids]], echo, logprobs 1, max_tokens 1; a batch of 2; "
              "the same sum with max_tokens 0)", ok,
              f"loglikelihood {ll} (max_tokens 0: {ll0}), is_greedy {greedy}" if ok else str(one)[:200])
    else:
        check("lm-eval-harness loglikelihood payload", False, str(r0)[:200])

    # ---- prompt logprobs never reuse the prefix cache ---------------------------------------
    long = ("Prompt logprobs must see every row of the prompt. " * (6 if tiny else 40)).strip()
    call(base, "/v1/completions", {"prompt": long, "max_tokens": 2, "temperature": 0})
    s, warm = call(base, "/v1/completions", {"prompt": long + " More.", "max_tokens": 0, "echo": True, "logprobs": 1})
    s2, again = call(base, "/v1/completions", {"prompt": long + " More.", "max_tokens": 0, "echo": True, "logprobs": 1})
    # the slot it leaves is reusable: a prompt that extends it resumes there
    s3, plain = call(base, "/v1/completions", {"prompt": long + " More. Again.", "max_tokens": 2, "temperature": 0})
    cached = lambda r: r["usage"]["prompt_tokens_details"]["cached_tokens"]
    check("prompt logprobs after a request whose prompt they extend: no prefix-cache hit, every position scored, "
          "and the same request again gives the same logprobs",
          s == s2 == s3 == 200 and cached(warm) == 0 and cached(again) == 0
          and all(x is not None for x in warm["choices"][0]["logprobs"]["token_logprobs"][1:])
          and warm["choices"][0]["logprobs"] == again["choices"][0]["logprobs"] and cached(plain) > 0,
          f"cached_tokens {cached(warm) if s == 200 else '?'}, {cached(again) if s2 == 200 else '?'}; "
          f"a request extending it without logprobs then: {cached(plain) if s3 == 200 else '?'}")

    # ---- logit_bias ------------------------------------------------------------------------
    gb = {"prompt": prompt, "max_tokens": n, "temperature": 0, "logprobs": 0}
    s, r = call(base, "/v1/completions", gb)
    toks = r["choices"][0]["logprobs"]["tokens"] if s == 200 else []
    # a token of the greedy output that reads as text, and its id (the
    # prompt_logprobs key when it is appended to the prompt)
    top_tok = tid = None
    for t in [t for t in toks if t.isprintable() and t.strip() and not t.startswith("bytes:")][:6]:
        s0, r0 = call(base, "/v1/completions", {"prompt": prompt + t, "max_tokens": 0, "prompt_logprobs": 0})
        last = r0["choices"][0]["prompt_logprobs"][-1] if s0 == 200 else {}
        k = next(iter(last), None)
        if k is not None and last[k]["decoded_token"] == t:
            top_tok, tid = t, k
            break
    if tid is not None:
        s1, r1 = call(base, "/v1/completions", {**gb, "logit_bias": {tid: -100}})
        t1 = r1["choices"][0]["logprobs"]["tokens"] if s1 == 200 else None
        check("logit_bias -100 on a token of the greedy output: it never appears, and the output changes",
              t1 is not None and top_tok not in t1 and t1 != toks, f"{top_tok!r} x{toks.count(top_tok)} before; after: {''.join(t1 or [])!r}"[:200])
        s2, r2 = call(base, "/v1/completions", {**gb, "logit_bias": {tid: 100}})
        t2 = r2["choices"][0]["logprobs"]["tokens"] if s2 == 200 else None
        check("logit_bias +100: the token is chosen every time", t2 is not None and set(t2) == {top_tok}, f"{t2}"[:150])
        s3, r3 = call(base, "/v1/chat/completions", {"messages": q, "max_tokens": n, "temperature": 1.0, "seed": 5,
                                                     "logit_bias": {tid: -100}, "logprobs": True, **no_think})
        t3 = [e["token"] for e in chat_lp(r3)] if s3 == 200 else None
        check("logit_bias -100 on chat, sampled: never emitted", t3 is not None and top_tok not in t3, f"{len(t3 or [])} tokens")
    else:
        check("logit_bias", False, str(r)[:200])

    # ---- refusals --------------------------------------------------------------------------
    for what, ep, b in [
        ("logit_bias id outside the vocabulary", "/v1/completions", {"prompt": prompt, "logit_bias": {"99999999": 1}}),
        ("logit_bias above 100", "/v1/completions", {"prompt": prompt, "logit_bias": {"5": 101}}),
        ("logit_bias key not an id", "/v1/completions", {"prompt": prompt, "logit_bias": {"abc": 1}}),
        ("completions logprobs 21", "/v1/completions", {"prompt": prompt, "logprobs": 21}),
        ("a streamed completion of two prompts", "/v1/completions", {"prompt": ["a", "b"], "stream": True}),
        ("top_logprobs 21", "/v1/chat/completions", {"messages": q, "logprobs": True, "top_logprobs": 21}),
        ("top_logprobs without logprobs", "/v1/chat/completions", {"messages": q, "top_logprobs": 2}),
    ]:
        s, r = call(base, ep, {"max_tokens": 2, **b})
        check(f"refused with a 400: {what}", s == 400, str(r)[:120])


# ---- conversations sharing a system prompt -------------------------------------
def run_shared_system(base, tiny, profile):
    # four chats with one system prompt and different questions, sent at
    # once: the first prefills the system prompt (its end is a cache point),
    # the others reuse it, copied from its slot (cached_tokens past the
    # --prefix-min-split boundary rule), whatever order they arrive in
    if tiny:
        sys_prompt = "You answer in short sentences. " * 7
        qs = [f"Question {i}: what is {i} plus {i}?" for i in range(4)]
        body = {"max_tokens": 4, "temperature": 0}
        least = 96
    else:
        sys_prompt = open(os.path.join(ROOT, "refdata/prompts/essay.txt")).read()[2000:14000]
        qs = ["Who wrote this?", "Summarise the first paragraph.", "Name one claim it makes.", "Is it persuasive?"]
        body = {"max_tokens": 16, "temperature": 0, **profile["think_off"]}
        least = 2048
    s, h0 = call(base, "/health", key=None)
    pc0 = h0.get("prefix_cache", {}) if s == 200 else {}
    out = [None] * 4

    def one(i):
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": qs[i]}]
        out[i] = call(base, "/v1/chat/completions", {"messages": msgs, **body})

    ts = [threading.Thread(target=one, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    cached = [(r[1].get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", -1)
               if r and r[0] == 200 else -1) for r in out]
    cache_n = [(r[1].get("timings", {}).get("cache_n", -1) if r and r[0] == 200 else -1) for r in out]
    hit = sorted(c for c in cached if c > 0)
    s, h1 = call(base, "/health", key=None)
    pc1 = h1.get("prefix_cache", {}) if s == 200 else {}
    copies = pc1.get("copies", 0) - pc0.get("copies", 0)
    waits = pc1.get("waits", 0) - pc0.get("waits", 0)
    check("4 chats sharing a system prompt, sent at once: each after the first reports the system prompt as cached",
          sorted(cached).count(0) == 1 and len(hit) == 3 and hit[0] == hit[-1] and hit[0] >= least and cache_n == cached
          and copies >= 1,
          f"cached_tokens {cached} (timings.cache_n {cache_n}); {copies} copied from another slot, {waits} waited")


# ---- timings and /metrics ------------------------------------------------------

NAME = r"[a-zA-Z_:][a-zA-Z0-9_:]*"
SAMPLE = re.compile(rf"^({NAME})\{{(.*)\}} (\S+)$")
LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"(,|$)')


def parse_metrics(text):
    """Strict reader of the Prometheus text format as tenyak writes it: HELP
    then TYPE before each family's samples, every sample in the family just
    declared and labelled with model_name, values that parse, histogram
    buckets cumulative in increasing `le` with +Inf == _count.  Returns
    {(name, ((label, value), ...)): value}; raises ValueError."""
    if not text.endswith("\n"):
        raise ValueError("no trailing newline")
    out, fam, kind, helped, declared, buckets = {}, None, None, None, set(), []
    for line in text.split("\n")[:-1]:
        if line.startswith("# HELP "):
            helped = line.split(" ")[2]
            if not re.fullmatch(NAME, helped) or helped in declared:
                raise ValueError(f"bad or repeated HELP: {line}")
            declared.add(helped)
            continue
        if line.startswith("# TYPE "):
            parts = line.split(" ")
            if len(parts) != 4 or parts[2] != helped or parts[3] not in ("counter", "gauge", "histogram"):
                raise ValueError(f"TYPE without its HELP, or unknown type: {line}")
            fam, kind, buckets = parts[2], parts[3], []
            continue
        m = SAMPLE.match(line)
        if not m or fam is None:
            raise ValueError(f"not a sample (or before any TYPE): {line!r}")
        name, labels_s, value_s = m.groups()
        allowed = {fam + s for s in ("_bucket", "_sum", "_count")} if kind == "histogram" else {fam}
        if name not in allowed:
            raise ValueError(f"sample {name} outside its family {fam}")
        labels, pos = [], 0
        while pos < len(labels_s):
            lm = LABEL.match(labels_s, pos)
            if not lm:
                raise ValueError(f"bad labels: {line}")
            labels.append((lm.group(1), lm.group(2)))
            pos = lm.end()
        ld = dict(labels)
        if "model_name" not in ld or len(ld) != len(labels):
            raise ValueError(f"no model_name label, or a repeated label: {line}")
        value = float("inf") if value_s == "+Inf" else float(value_s)
        if name.endswith("_bucket") and kind == "histogram":
            le = float("inf") if ld.get("le") == "+Inf" else float(ld["le"])
            if buckets and (le <= buckets[-1][0] or value < buckets[-1][1]):
                raise ValueError(f"buckets not increasing: {line}")
            buckets.append((le, value))
        if name.endswith("_count") and kind == "histogram":
            if not buckets or buckets[-1][0] != float("inf") or buckets[-1][1] != value:
                raise ValueError(f"{name} {value} is not the +Inf bucket")
        key = (name, tuple(sorted(labels)))
        if key in out:
            raise ValueError(f"duplicate sample: {line}")
        out[key] = value
    return out


def promtool():
    p = shutil.which("promtool") or os.path.join(ROOT, "tmp/promtool/promtool")
    return p if os.access(p, os.X_OK) else None


def promtool_check(text):
    """(ok, detail) from `promtool check metrics`.  Its only lint about vLLM's
    names ("should not contain ':'") is expected and ignored; anything else
    fails."""
    r = subprocess.run([promtool(), "check", "metrics"], input=text, capture_output=True, text=True)
    other = [l for l in (r.stdout + r.stderr).splitlines() if l.strip() and "should not contain ':'" not in l]
    return not other, "; ".join(other[:3]) or f"clean apart from {len((r.stdout + r.stderr).splitlines())} ':' lints"


def scrape(base):
    req = urllib.request.Request(base + "/metrics")  # no key: public, like /health
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, r.headers.get("Content-Type", ""), r.read().decode()


def val(m, name, **labels):
    """Sum of the samples of `name` whose labels include `labels`."""
    want = set(labels.items())
    return sum(v for (n, ls), v in m.items() if n == name and want <= set(ls))


def check_timings(what, usage, t):
    ok = (isinstance(t, dict) and isinstance(usage, dict)
          and t.get("predicted_n") == usage.get("completion_tokens")
          and t.get("cache_n") == usage.get("prompt_tokens_details", {}).get("cached_tokens")
          and t.get("prompt_n", -1) + t.get("cache_n", 0) == usage.get("prompt_tokens")
          and t.get("prompt_ms", 0) > 0 and t.get("prompt_per_second", 0) > 0
          and (t["predicted_n"] < 2 or (t.get("predicted_ms", 0) > 0 and t.get("predicted_per_second", 0) > 0))
          and abs(t.get("predicted_per_second", 0) - (t["predicted_n"] * 1e3 / t["predicted_ms"] if t.get("predicted_ms") else 0))
          <= 1e-9 * max(1.0, t.get("predicted_per_second", 0))
          and 0 <= t.get("draft_n_accepted", -1) <= t.get("draft_n", -1)
          # every round verifies at least one draft, and a request that
          # verified any has had at least one round
          and 0 <= t.get("draft_rounds", -1) <= t.get("draft_n", -1)
          and (t.get("draft_n", 0) == 0 or t.get("draft_rounds", 0) >= 1)
          # the four phases: intake (arrival to the engine thread), queue (to a
          # slot), prompt (to the first token), predicted (to the last)
          and t.get("intake_ms", -1) >= 0 and t.get("queue_ms", -1) >= 0
          and t.get("ttft_ms", 0) >= t.get("prompt_ms", 0) + t.get("queue_ms", 0) + t.get("intake_ms", 0) - 1e-6)
    # what llama-swap's applyTimings reads: input = prompt_n + cache_n, output
    # = predicted_n, the two rates; and its readOpenAIUsage:
    # completion_tokens_details.reasoning_tokens
    rt = usage.get("completion_tokens_details", {}).get("reasoning_tokens", -1) if isinstance(usage, dict) else -1
    ok = ok and isinstance(rt, int) and 0 <= rt <= usage.get("completion_tokens", -1)
    check(f"timings: {what}", ok, json.dumps({"usage": usage, "timings": t})[:400])
    return t if ok else {}


def finish_chunks(ch):
    return [c for c in ch if c.get("choices") and c["choices"][0].get("finish_reason")]


def run_metrics(base, tiny, profile):
    # ---- the exposition itself -----------------------------------------------------
    s, ctype, text = scrape(base)
    check("/metrics is open without the API key, as text/plain 0.0.4", s == 200 and "version=0.0.4" in ctype, ctype)
    try:
        before = parse_metrics(text)
        check("/metrics parses strictly", True, f"{len(before)} samples")
    except ValueError as e:
        check("/metrics parses strictly", False, str(e))
        return
    names = {n for n, _ in before}
    want = ["vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc",
            "vllm:prompt_tokens_total", "vllm:generation_tokens_total", "vllm:request_success_total",
            "vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_draft_tokens_total",
            "vllm:spec_decode_num_accepted_tokens_total", "vllm:prefix_cache_queries_total",
            "vllm:prefix_cache_hits_total", "tenyak:graph_steps_total", "tenyak:graph_cache_flushes_total",
            "tenyak:graph_cache_evicted_total", "tenyak:graph_cache_invalidated_total",
            "tenyak:graph_cache_entries"] + [f"vllm:{h}_count" for h in (
                "time_to_first_token_seconds", "inter_token_latency_seconds", "time_per_output_token_seconds",
                "e2e_request_latency_seconds", "request_queue_time_seconds", "request_prompt_tokens",
                "request_generation_tokens")]
    missing = [w for w in want if w not in names]
    check("/metrics has every metric of the issue", not missing, f"missing {missing}" if missing else f"{len(names)} names")
    # negative controls for the reader: each broken exposition must be refused
    mutants = {"non-cumulative bucket": re.sub(r'(le="0.01"\}) 0', r"\1 9", text, count=1),
               "no model_name": text.replace('{model_name="', '{model="', 1),
               "sample without TYPE": text.replace("# TYPE vllm:num_requests_waiting gauge\n", "", 1)}
    for what, bad in mutants.items():
        try:
            parse_metrics(bad)
            refused = False
        except ValueError:
            refused = bad != text
        check(f"NEGATIVE: the reader refuses an exposition with a {what}", refused)
    if promtool():
        ok, detail = promtool_check(text)
        check("promtool check metrics", ok, detail)
        ok, detail = promtool_check(text.replace("vllm:generation_tokens_total{", "vllm:generation_tokens_total {"
                                                  , 1).replace(" 0\n", " zero\n", 1))
        check("NEGATIVE: promtool refuses a broken exposition", not ok, detail)
    else:
        print("promtool not found (PATH, tmp/promtool/): checked with the strict reader only")

    # ---- per-request timings -----------------------------------------------------------
    no_think = {} if tiny else profile["think_off"]
    n_tok = 12 if tiny else 48
    q = user("Count from one to twenty in words, separated by commas.")
    got = []  # (usage, timings) of every request in the window

    s, r = call(base, "/v1/chat/completions", {"messages": q, "max_tokens": n_tok, "temperature": 0, **no_think})
    if s == 200:
        got.append((r["usage"], check_timings("chat, non-streamed", r.get("usage"), r.get("timings"))))
    else:
        check("timings: chat, non-streamed", False, str(r)[:200])
    if tiny and s == 200:
        # the same request ended by a stop token mid-generation, while
        # speculation runs: the last step's drafts must still be in its
        # timings (the real model's chat replies end on <|im_end|> anyway).
        # The tiny tokenizer is byte-level: a character below 128 is its id.
        text = r["choices"][0]["message"]["content"]
        at = next((i for i, c in enumerate(text) if i >= 3 and ord(c) < 128 and c not in text[:i]), None)
        s2, r2 = call(base, "/v1/chat/completions", {"messages": q, "max_tokens": n_tok, "temperature": 0,
                                                     "stop_token_ids": [ord(text[at])] if at else []})
        stopped = s2 == 200 and r2["choices"][0]["finish_reason"] == "stop" and r2["usage"]["completion_tokens"] == at + 1
        check("a request ended by a stop token mid-generation", stopped, f"stop at character {at}: {str(r2)[:150]}")
        if stopped:
            got.append((r2["usage"], check_timings("chat ended by a stop token", r2["usage"], r2.get("timings"))))

    s, ch = call(base, "/v1/chat/completions", {"messages": q, "max_tokens": n_tok, "temperature": 0, "stream": True,
                                                **no_think}, stream=True)
    fin = finish_chunks(ch) if s == 200 else []
    with_usage = [c for c in ch if c.get("usage")] if s == 200 else []
    check("stream without include_usage: usage and timings ride on the finish chunk, and only there",
          len(fin) == 1 and with_usage == fin and "timings" in fin[0] and not any(c.get("choices") == [] for c in ch),
          f"{len(ch)} chunks, {len(fin)} with a finish reason, {len(with_usage)} with usage")
    if fin and fin[0].get("usage"):
        got.append((fin[0]["usage"], check_timings("chat, streamed", fin[0]["usage"], fin[0].get("timings"))))

    s, ch = call(base, "/v1/chat/completions", {"messages": q, "max_tokens": n_tok, "temperature": 0, "stream": True,
                                                "stream_options": {"include_usage": True}, **no_think}, stream=True)
    fin = finish_chunks(ch) if s == 200 else []
    last = ch[-1] if s == 200 and ch else {}
    check("stream with include_usage: the finish chunk has usage and timings, then OpenAI's empty-choices usage chunk",
          len(fin) == 1 and "timings" in fin[0] and last.get("choices") == [] and last.get("usage") == fin[0].get("usage")
          and last.get("timings") == fin[0].get("timings"),
          json.dumps(last)[:200])
    if fin and fin[0].get("usage"):
        got.append((fin[0]["usage"], check_timings("chat, streamed with include_usage", fin[0]["usage"], fin[0].get("timings"))))

    # completions: a prompt, then the same prompt extended, which resumes at the
    # first one's end (a prefix-cache cache point): cache_n must say so
    if tiny:
        p1 = [(i * 37 + 11) % 200 + 20 for i in range(40)]
        p2 = p1 + [7, 8, 9, 10]
    else:
        p1 = open(os.path.join(ROOT, "refdata/prompts/essay.txt")).read()[30000:33000]
        p2 = p1 + "\n\nThe end."
    s, r = call(base, "/v1/completions", {"prompt": p1, "max_tokens": n_tok, "temperature": 0})
    if s == 200:
        got.append((r["usage"], check_timings("completions, non-streamed", r.get("usage"), r.get("timings"))))
    s, ch = call(base, "/v1/completions", {"prompt": p2, "max_tokens": n_tok, "temperature": 0, "stream": True}, stream=True)
    fin = finish_chunks(ch) if s == 200 else []
    if fin and fin[0].get("usage"):
        u = fin[0]["usage"]
        t = check_timings("completions, streamed (no include_usage)", u, fin[0].get("timings"))
        got.append((u, t))
        check("a resumed prompt: timings.cache_n is the reused prefix, prompt_n the rest",
              t.get("cache_n", 0) > 0 and t.get("prompt_n", 0) + t.get("cache_n", 0) == u["prompt_tokens"]
              and t["cache_n"] == u["prompt_tokens_details"]["cached_tokens"],
              f"cache_n {t.get('cache_n')} prompt_n {t.get('prompt_n')} of {u['prompt_tokens']}")
    else:
        check("timings: completions, streamed (no include_usage)", False, f"{s}, {len(fin)} finish chunks")

    # control: a refused request is not a request the metrics count
    s, _ = call(base, "/v1/chat/completions", {"messages": q, "max_tokens": 0})
    check("a refused request (max_tokens 0) is a 400", s == 400, str(s))

    # ---- /metrics moved by exactly what the responses said -----------------------
    time.sleep(0.3)  # the engine thread publishes after the step that ended the last request
    after = parse_metrics(scrape(base)[2])
    d = lambda name, **kw: val(after, name, **kw) - val(before, name, **kw)
    n = len(got)
    sp = sum(u["prompt_tokens"] for u, _ in got)
    sc = sum(u["completion_tokens"] for u, _ in got)
    sh = sum(u["prompt_tokens_details"]["cached_tokens"] for u, _ in got)
    sd = sum(t.get("draft_n", 0) for _, t in got)
    sa = sum(t.get("draft_n_accepted", 0) for _, t in got)
    reasons = {r: d("vllm:request_success_total", finished_reason=r) for r in ("stop", "length", "abort", "error")}
    pairs = [
        ("finished requests", d("vllm:request_success_total"), n),
        ("e2e latency count", d("vllm:e2e_request_latency_seconds_count"), n),
        ("ttft count", d("vllm:time_to_first_token_seconds_count"), n),
        ("prompt tokens", d("vllm:prompt_tokens_total"), sp),
        ("request_prompt_tokens sum", d("vllm:request_prompt_tokens_sum"), sp),
        ("generation tokens", d("vllm:generation_tokens_total"), sc),
        ("request_generation_tokens sum", d("vllm:request_generation_tokens_sum"), sc),
        ("prefix-cache queries", d("vllm:prefix_cache_queries_total"), sp),
        ("prefix-cache hits", d("vllm:prefix_cache_hits_total"), sh),
        ("draft tokens", d("vllm:spec_decode_num_draft_tokens_total"), sd),
        ("accepted tokens", d("vllm:spec_decode_num_accepted_tokens_total"), sa),
    ]
    bad = [f"{w}: metrics {a:g}, responses {b:g}" for w, a, b in pairs if a != b]
    check("/metrics deltas equal the sums over the responses (the refused request not counted)",
          not bad and n == (6 if tiny else 5),
          "; ".join(bad) or f"{n} requests, {sp} prompt / {sc} generated / {sh} cached tokens, {sa} of {sd} drafts accepted, "
          f"reasons {reasons}")
    itl = d("vllm:inter_token_latency_seconds_count")
    check("inter-token latency: one observation per later token-emitting step",
          0 < itl <= sc - n and d("vllm:time_per_output_token_seconds_count") == itl,
          f"{itl:g} observations for {sc} tokens over {n} requests")
    nd = d("vllm:spec_decode_num_drafts_total")
    if tiny:
        check("draft proposals are consistent with draft tokens", nd <= sd, f"{nd:g} proposals, {sd} draft tokens, {sa} accepted")
    elif profile["speculative"]:
        check("speculative drafts were counted", sd > 0 and 0 < nd <= sd,
              f"{nd:g} proposals, {sd} draft tokens, {sa} accepted")
    else:
        check("no speculative drafts counted for a plain model", nd == 0 and sd == 0 and sa == 0,
              f"{nd:g} proposals, {sd} draft tokens, {sa} accepted")
    idle = [(k, val(after, k)) for k in ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc")]
    check("idle: nothing running or waiting, no KV in use", all(v == 0 for _, v in idle), str(idle))

    # ---- the CUDA-graph cache: passes counted, and the cache's own accounting ------
    # `after` is the idle scrape, so the gauge and the counters were published together.
    outcomes = ("hit", "capture", "capture_failed", "eager_miss", "ungraphable")
    labelled = all(any(n == "tenyak:graph_steps_total" and ("outcome", o) in ls for n, ls in after) for o in outcomes)
    steps = d("tenyak:graph_steps_total")
    held, captured = val(after, "tenyak:graph_cache_entries"), val(after, "tenyak:graph_steps_total", outcome="capture")
    evicted, invalidated = val(after, "tenyak:graph_cache_evicted_total"), val(after, "tenyak:graph_cache_invalidated_total")
    flushes = val(after, "tenyak:graph_cache_flushes_total")
    check("graph cache: passes counted, cache accounting consistent",
          steps > 0 and labelled and 0 <= held <= 64
          # graphs held = captured - evicted - invalidated (the counters are never reset)
          and held == captured - evicted - invalidated
          # the flush is whole-cache at exactly 64: #111 / #115 own changing that policy
          and evicted == 64 * flushes
          and (tiny or d("tenyak:graph_steps_total", outcome="hit") > 0),
          f"{steps:g} passes, held {held:g} = {captured:g} captured - {evicted:g} evicted - {invalidated:g} invalidated; "
          f"{flushes:g} flushes; hits {d('tenyak:graph_steps_total', outcome='hit'):g}")

    # ---- a request in flight, then abandoned (real model: long enough to catch) ----
    if tiny:
        return
    before = after
    body = json.dumps({"messages": user("Write a long story about a lighthouse."), "max_tokens": 4000, "stream": True,
                       "temperature": 0, **no_think}).encode()
    sock = socket.create_connection(("127.0.0.1", int(base.rsplit(":", 1)[1])), timeout=300)
    sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                 + f"Authorization: Bearer {KEY}\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
    buf = b""
    while buf.count(b"data: ") < 4:  # the role chunk and a few tokens
        buf += sock.recv(65536)
    mid = parse_metrics(scrape(base)[2])
    check("in flight: one request running, KV in use",
          val(mid, "vllm:num_requests_running") == 1 and val(mid, "vllm:kv_cache_usage_perc") > 0,
          f"running {val(mid, 'vllm:num_requests_running'):g}, kv {val(mid, 'vllm:kv_cache_usage_perc'):g}")
    sock.close()
    for _ in range(100):
        time.sleep(0.1)
        after = parse_metrics(scrape(base)[2])
        if val(after, "vllm:num_requests_running") == 0:
            break
    check("abandoned: counted as finished_reason=abort, nothing running",
          d("vllm:request_success_total", finished_reason="abort") == 1 and d("vllm:request_success_total") == 1
          and val(after, "vllm:num_requests_running") == 0,
          f"abort +{d('vllm:request_success_total', finished_reason='abort'):g}, all +{d('vllm:request_success_total'):g}")

# ---------------------------------------------------------------- the basic surface (tiny)

def raw(base, method, path, body=None, key=KEY, headers=None, timeout=120):
    """One request on its own connection: (status, lower-cased headers, JSON or text)."""
    host, port = base[len("http://"):].rsplit(":", 1)
    c = http.client.HTTPConnection(host, int(port), timeout=timeout)
    h = dict(headers or {})
    data = None
    if body is not None:
        h["Content-Type"] = "application/json"
        data = body if isinstance(body, str) else json.dumps(body)
    if key:
        h["Authorization"] = f"Bearer {key}"
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    text = r.read().decode()
    hd = {k.lower(): v for k, v in r.getheaders()}
    c.close()
    try:
        return r.status, hd, json.loads(text)
    except json.JSONDecodeError:
        return r.status, hd, text


class Stream:
    """A streamed request read on a thread: `events` (parsed `data:` lines),
    `named` (`(event name or None, data)`), `done` (saw `data: [DONE]`),
    `ended` (the response or the connection ended), `close()` hangs up."""

    def __init__(self, base, path, body, key=KEY, headers=None):
        host, port = base[len("http://"):].rsplit(":", 1)
        self.conn = http.client.HTTPConnection(host, int(port), timeout=120)
        h = {"Content-Type": "application/json", **(headers or {})}
        if key:
            h["Authorization"] = f"Bearer {key}"
        self.t0 = time.time()
        self.conn.request("POST", path, body=json.dumps({**body, "stream": True}), headers=h)
        self.sock = self.conn.sock
        self.resp = self.conn.getresponse()
        self.status = self.resp.status
        self.headers = {k.lower(): v for k, v in self.resp.getheaders()}
        self.events, self.named, self.done, self.end_time = [], [], False, None
        self.ended = threading.Event()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        name = None
        try:
            while True:
                line = self.resp.readline()
                if not line:
                    break
                line = line.decode().rstrip("\r\n")
                if line == "data: [DONE]":
                    self.done = True
                elif line.startswith("event: "):
                    name = line[7:]
                elif line.startswith("data: "):
                    self.events.append(json.loads(line[6:]))
                    self.named.append((name, self.events[-1]))
                elif not line:
                    name = None
        except Exception:
            pass
        self.end_time = time.time()
        self.ended.set()

    def close(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.conn.close()

    def finish_reasons(self):
        return [c["choices"][0]["finish_reason"] for c in self.events if c.get("choices") and c["choices"][0].get("finish_reason")]

    def errors(self):
        return [c["error"] for c in self.events if "error" in c]


def wait_until(fn, timeout=10.0, step=0.05):
    end = time.time() + timeout
    while time.time() < end:
        if fn():
            return True
        time.sleep(step)
    return fn()


def health(base):
    return call(base, "/health", key=None, timeout=10)


def metric(base, name, **labels):
    return val(parse_metrics(scrape(base)[2]), name, **labels)


def running(base, n, timeout=10):
    """Wait until `n` requests hold a slot.  (Not by watching a stream's
    events: the random tiny model's bytes seldom form UTF-8, so text, and
    with it a completions stream's chunks, can be long in coming.)"""
    return wait_until(lambda: health(base)[1].get("running_requests") == n, timeout)


def generated(err):
    m = re.search(r"\((\d+) tokens generated\)", err.get("message", ""))
    return int(m.group(1)) if m else -1


def run_basics_tiny(base):
    """What tools/run-serve-check.sh used to drive with curl: the status of
    every endpoint, the ways each must fail, streaming, keep-alive."""
    hi = user("hello")
    s, h = health(base)
    check("basics: /health", s == 200 and h.get("status") == "ok", str(s))
    s, m = call(base, "/v1/models")
    check("basics: /v1/models", s == 200 and m["data"][0]["id"], str(s))
    s, r = call(base, "/v1/chat/completions", {"messages": hi, "max_tokens": 8, "temperature": 0})
    check("basics: chat, greedy", s == 200 and r["usage"]["completion_tokens"] >= 1, str(s))
    outs = []
    for seed in (1234, 1234, 999):
        s, r = call(base, "/v1/chat/completions", {"messages": hi, "max_tokens": 16, "min_tokens": 16, "temperature": 0.8,
                                                   "top_p": 0.9, "top_k": 20, "seed": seed})
        outs.append(r["choices"][0]["message"]["content"] if s == 200 else None)
    check("basics: the same seed twice gives the same text, another seed other text",
          outs[0] is not None and outs[0] == outs[1] and outs[0] != outs[2], repr(outs)[:200])
    s, r = call(base, "/v1/chat/completions", {"messages": hi, "max_tokens": 16, "temperature": 0, "stop": ["à"]})
    check("basics: chat with a stop string", s == 200, str(s))
    s, r = call(base, "/v1/completions", {"prompt": [1, 2, 3, 4, 5, 6, 7, 8], "max_tokens": 8, "temperature": 0})
    check("basics: completions, token-id prompt", s == 200 and r["usage"]["prompt_tokens"] == 8, str(s))
    s, r = call(base, "/v1/completions", {"prompt": "hello", "max_tokens": 6, "temperature": 0})
    check("basics: completions, text prompt", s == 200 and r["usage"]["prompt_tokens"] == 5, str(s))
    png = {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}}
    for name, want, path, body in [
        ("n=17 (above the cap of 16)", 400, "/v1/chat/completions", {"messages": hi, "n": 17}),
        ("n=0", 400, "/v1/chat/completions", {"messages": hi, "n": 0}),
        ("best_of other than n", 400, "/v1/completions", {"prompt": "hi", "n": 2, "best_of": 3}),
        ("top_logprobs without logprobs", 400, "/v1/chat/completions", {"messages": hi, "top_logprobs": 2}),
        ("an image without a vision tower", 501, "/v1/chat/completions", {"messages": user("what is this", png)}),
        ("a remote image without a vision tower (nothing fetched)", 501, "/v1/chat/completions",
         {"messages": user("x", {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}})}),
        ("a video without a vision tower", 501, "/v1/chat/completions",
         {"messages": user("x", {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,aGVsbG8="}})}),
        ("min_p out of range", 400, "/v1/chat/completions", {"messages": hi, "min_p": 1.5}),
        ("an unknown reasoning effort", 400, "/v1/chat/completions", {"messages": hi, "reasoning_effort": "extreme"}),
        ("max_tokens above the server's limit", 400, "/v1/chat/completions", {"messages": hi, "max_tokens": 4096}),
        ("max_tokens 0", 400, "/v1/chat/completions", {"messages": hi, "max_tokens": 0}),
        ("a token id outside the vocabulary", 400, "/v1/completions", {"prompt": [1, 2, 99999], "max_tokens": 4}),
        ("malformed JSON", 400, "/v1/chat/completions", "{not json"),
    ]:
        s, _, _ = raw(base, "POST", path, body)
        check(f"basics: refused: {name}", s == want, f"{s}, expected {want}")
    s, _, _ = raw(base, "GET", "/v1/nope")
    check("basics: an unknown endpoint is 404", s == 404, str(s))
    s, _, _ = raw(base, "POST", "/health", {})
    check("basics: a wrong method is 405", s == 405, str(s))
    s, ch = call(base, "/v1/chat/completions", {"messages": hi, "max_tokens": 8, "temperature": 0, "stream": True,
                                                "stream_options": {"include_usage": True}}, stream=True)
    check("basics: chat stream: role, finish, usage chunk, [DONE]",
          s == 200 and ch[0]["choices"][0]["delta"].get("role") == "assistant" and len(finish_chunks(ch)) == 1
          and ch[-1]["choices"] == [] and ch[-1]["usage"]["completion_tokens"] >= 1, str(s))
    s, ch = call(base, "/v1/completions", {"prompt": "hello", "max_tokens": 6, "temperature": 0, "stream": True}, stream=True)
    check("basics: completions stream", s == 200 and len(finish_chunks(ch)) == 1, str(s))
    # keep-alive: two requests on one connection
    host, port = base[len("http://"):].rsplit(":", 1)
    c = http.client.HTTPConnection(host, int(port), timeout=30)
    c.request("GET", "/health")
    r1 = c.getresponse()
    r1.read()
    sock1 = c.sock
    c.request("GET", "/v1/models", headers={"Authorization": f"Bearer {KEY}"})
    r2 = c.getresponse()
    r2.read()
    check("basics: keep-alive: two requests on one connection", r1.status == 200 and r2.status == 200 and c.sock is sock1)
    c.close()
    # both slots at once
    res = [None, None]

    def one(i):
        res[i] = call(base, "/v1/completions", {"prompt": [1 + i, 2, 3], "max_tokens": 4})[0]
    ts = [threading.Thread(target=one, args=(i,)) for i in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    check("basics: two concurrent requests", res == [200, 200], str(res))


def run_cors_off(base):
    s, hd, _ = raw(base, "GET", "/v1/models", headers={"Origin": "http://ok.example"})
    check("CORS off (no --cors-origin): no Access-Control-Allow-Origin", s == 200 and "access-control-allow-origin" not in hd,
          json.dumps(hd))
    s, hd, _ = raw(base, "OPTIONS", "/v1/chat/completions", key=None,
                   headers={"Origin": "http://ok.example", "Access-Control-Request-Method": "POST"})
    check("CORS off: a preflight is not answered", s in (401, 405) and "access-control-allow-origin" not in hd, str(s))


# ---------------------------------------------------------------- held-back text at the end of a stream

FORCE_A = {"logit_bias": {"65": 100}, "temperature": 0}  # the tiny tokenizer is byte-level: 65 is "A"


def messages_text(named):
    return "".join(d["delta"].get("text", "") for _, d in named if d.get("type") == "content_block_delta")


def responses_text(named):
    return "".join(d["delta"] for _, d in named if d.get("type") == "response.output_text.delta")


def run_stream_tail(base):
    """A stream must send what the stop matcher held back when the response
    ended.  logit_bias forces "A" every token, and the stop string "AB"
    makes the last "A" a possible stop prefix: it is held back, never
    becomes a stop, and the response ends at max_tokens.  The non-streamed
    response has all 8; a stream that drops the held-back tail has 7."""
    want = "A" * 8
    stop = ["AB"]
    cases = [
        ("chat", "/v1/chat/completions", {"messages": user("hi"), "max_tokens": 8, "stop": stop},
         lambda r: r["choices"][0]["message"]["content"], lambda st: joined(st.events, "content")),
        ("completions", "/v1/completions", {"prompt": "hi", "max_tokens": 8, "stop": stop},
         lambda r: r["choices"][0]["text"], lambda st: "".join(c["choices"][0]["text"] for c in st.events if c.get("choices"))),
        ("messages", "/v1/messages", {"messages": user("hi"), "max_tokens": 8, "stop_sequences": stop},
         lambda r: "".join(b.get("text", "") for b in r["content"]), lambda st: messages_text(st.named)),
        ("responses", "/v1/responses", {"input": "hi", "max_output_tokens": 8},
         lambda r: r["output"][0]["content"][0]["text"], lambda st: responses_text(st.named)),
    ]
    for name, path, body, plain_text, stream_text in cases:
        body = {**body, **FORCE_A}
        if name == "responses":
            body["stop"] = stop  # the chat endpoint's extension, passed through
        s, r = call(base, path, body)
        whole = plain_text(r) if s == 200 else f"{s} {r}"
        st = Stream(base, path, body)
        st.ended.wait(30)
        streamed = stream_text(st) if st.status == 200 else f"{st.status}"
        check(f"stream tail, {name}: a stop-string prefix held back at the end is streamed (control: non-streamed has it)",
              whole == want and streamed == want, f"non-streamed {whole!r}, streamed {streamed!r}")


# ---------------------------------------------------------------- Anthropic Messages (tiny)

def anth(base, path, body, key=KEY, headers=None):
    return raw(base, "POST", path, body, key=None, headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                                                          **(headers or {})} if key else headers)


def anth_error(r, kind):
    return isinstance(r, dict) and r.get("type") == "error" and r.get("error", {}).get("type") == kind


def run_messages_tiny(base):
    hi = [{"role": "user", "content": [{"type": "text", "text": "hello there, how are you today?"}]}]
    body = {"model": "claude-any-name", "max_tokens": 12, "messages": hi, "system": "You are terse.", "temperature": 0}
    s, _, n = anth(base, "/v1/messages/count_tokens", {"messages": hi, "system": "You are terse.", "model": "x"})
    s1, _, r1 = anth(base, "/v1/messages", body)
    s2, _, r2 = anth(base, "/v1/messages", body)
    ok = s == 200 and s1 == 200 and s2 == 200
    check("messages: x-api-key accepted, any model name, a message with a text block",
          ok and r1["type"] == "message" and r1["role"] == "assistant" and r1["content"][0]["type"] == "text"
          and r1["stop_reason"] in ("end_turn", "max_tokens") and r1["id"].startswith("msg_"), f"{s1} {str(r1)[:300]}")
    if not ok:
        return
    u1, u2 = r1["usage"], r2["usage"]
    check("messages: usage: input_tokens + cache_read_input_tokens = count_tokens; the repeat reads the cache",
          u1["input_tokens"] + u1["cache_read_input_tokens"] == n["input_tokens"]
          and u2["input_tokens"] + u2["cache_read_input_tokens"] == n["input_tokens"]
          and u2["cache_read_input_tokens"] > 0 and u1["output_tokens"] >= 1
          and (r1["stop_reason"] == "max_tokens") == (u1["output_tokens"] == 12)
          and r2["content"] == r1["content"], f"count {n}, usage {u1} then {u2}")
    s, _, t = raw(base, "POST", "/tokenize", {"messages": [{"role": "system", "content": "You are terse."}] + hi})
    check("messages: count_tokens equals /tokenize of the same chat", s == 200 and t["count"] == n["input_tokens"],
          f"{t.get('count') if s == 200 else s} vs {n['input_tokens']}")
    # streamed: Anthropic's exact event sequence, the same text
    st = Stream(base, "/v1/messages", body, key=None, headers={"x-api-key": KEY})
    st.ended.wait(30)
    kinds = [d.get("type") for _, d in st.named]
    names_ok = all(n == d.get("type") for n, d in st.named)
    expect_head = ["message_start", "ping", "content_block_start"]
    deltas = [k for k in kinds[3:-3] if k != "ping"]
    check("messages stream: message_start, ping, content_block_start, text deltas, content_block_stop, message_delta, "
          "message_stop; every event named after its type",
          st.status == 200 and names_ok and kinds[:3] == expect_head and set(deltas) <= {"content_block_delta"}
          and kinds[-3:] == ["content_block_stop", "message_delta", "message_stop"]
          and st.headers.get("content-type") == "text/event-stream", " ".join(kinds)[:400])
    md = st.named[-2][1] if len(st.named) >= 2 else {}
    check("messages stream: the same text as non-streamed, message_delta carries stop_reason and usage",
          messages_text(st.named) == r1["content"][0]["text"] and md.get("delta", {}).get("stop_reason") == r1["stop_reason"]
          and md.get("usage", {}).get("output_tokens") == u1["output_tokens"]
          and md["usage"]["input_tokens"] + md["usage"]["cache_read_input_tokens"] == n["input_tokens"],
          f"{messages_text(st.named)!r} vs {r1['content'][0]['text']!r}; {md}")
    # stop_sequences: stop_reason stop_sequence, and which one
    s, _, r = anth(base, "/v1/messages", {**body, **FORCE_A, "max_tokens": 8, "stop_sequences": ["zz", "AAA"]})
    check("messages: stop_sequences: stop_reason stop_sequence, stop_sequence names it, the text stops before it",
          s == 200 and r["stop_reason"] == "stop_sequence" and r["stop_sequence"] == "AAA" and r["content"][0]["text"] == "",
          str(r)[:300])
    s, _, r = anth(base, "/v1/messages", {**body, **FORCE_A, "max_tokens": 8, "stop_sequences": ["zz"]})
    check("CONTROL: a stop sequence that never comes: max_tokens, stop_sequence null",
          s == 200 and r["stop_reason"] == "max_tokens" and r["stop_sequence"] is None and r["content"][0]["text"] == "A" * 8,
          str(r)[:300])
    # errors in Anthropic's shape
    for name, want, kind, body2, key in [
        ("max_tokens missing", 400, "invalid_request_error", {"messages": hi}, KEY),
        ("a server tool", 400, "invalid_request_error", {**body, "tools": [{"type": "web_search_20250305", "name": "web_search"}]}, KEY),
        ("a document block", 400, "invalid_request_error",
         {**body, "messages": [{"role": "user", "content": [{"type": "document", "source": {"type": "text", "data": "x"}}]}]}, KEY),
        ("an image without a vision tower", 501, "api_error",
         {**body, "messages": [{"role": "user", "content": [{"type": "image", "source": {
             "type": "base64", "media_type": "image/png", "data": "aGVsbG8="}}]}]}, KEY),
        ("max_tokens above the server's limit", 400, "invalid_request_error", {**body, "max_tokens": 4096}, KEY),
        ("a wrong x-api-key", 401, "authentication_error", body, "wrong"),
    ]:
        s, _, r = anth(base, "/v1/messages", body2, key=key)
        check(f"messages: refused in Anthropic's error shape: {name}", s == want and anth_error(r, kind), f"{s} {r}")
    s, _, r = raw(base, "POST", "/v1/messages", body, key=None)
    check("messages: no key at all is a 401 in Anthropic's shape", s == 401 and anth_error(r, "authentication_error"), f"{s} {r}")


# ---------------------------------------------------------------- OpenAI Responses (tiny)

def run_responses_tiny(base):
    sys_prompt = "You answer in short sentences. " * 7
    body = {"model": "any", "instructions": sys_prompt, "input": "hello there", "max_output_tokens": 8, "temperature": 0}
    s1, r1 = call(base, "/v1/responses", body)
    s2, r2 = call(base, "/v1/responses", body)
    if not (s1 == 200 and s2 == 200):
        check("responses: a plain request", False, f"{s1} {r1}")
        return
    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "hello there"}]
    _, t = call(base, "/tokenize", {"messages": msgs})
    out = r1["output"]
    text = out[0]["content"][0]["text"]
    check("responses: a response object with one message item, usage against /tokenize, the repeat reads the cache",
          r1["object"] == "response" and r1["status"] in ("completed", "incomplete") and len(out) == 1
          and out[0]["type"] == "message" and out[0]["content"][0]["type"] == "output_text"
          and r1["usage"]["input_tokens"] == t["count"] and r2["usage"]["input_tokens_details"]["cached_tokens"] > 0
          and r1["usage"]["total_tokens"] == r1["usage"]["input_tokens"] + r1["usage"]["output_tokens"]
          and (r1["status"] == "incomplete") == (r1["usage"]["output_tokens"] == 8)
          and (r1["incomplete_details"] or {}).get("reason", "max_output_tokens") == "max_output_tokens"
          and r1["instructions"] == sys_prompt, json.dumps(r1)[:400])
    # streamed: the event sequence, sequence numbers, the same text
    st = Stream(base, "/v1/responses", body)
    st.ended.wait(30)
    kinds = [d.get("type") for _, d in st.named]
    seq = [d.get("sequence_number") for _, d in st.named]
    final = st.named[-1][1].get("response", {}) if st.named else {}
    head = ["response.created", "response.in_progress", "response.output_item.added", "response.content_part.added"]
    tail = ["response.output_text.done", "response.content_part.done", "response.output_item.done", f"response.{r1['status']}"]
    check("responses stream: created, in_progress, item added, part added, text deltas, text done, part done, item done, "
          "completed; sequence numbers 0, 1, 2, ...; every event named after its type",
          st.status == 200 and kinds[:4] == head and kinds[-4:] == tail
          and set(kinds[4:-4]) <= {"response.output_text.delta"} and seq == list(range(len(seq)))
          and all(n == d.get("type") for n, d in st.named), " ".join(kinds)[:400])
    done_text = next((d["text"] for _, d in st.named if d.get("type") == "response.output_text.done"), None)
    check("responses stream: the deltas, output_text.done and the final response all hold the non-streamed text",
          responses_text(st.named) == text and done_text == text
          and final.get("output", [{}])[0].get("content", [{}])[0].get("text") == text
          and final["usage"]["output_tokens"] == r1["usage"]["output_tokens"], f"{responses_text(st.named)!r} vs {text!r}")
    # previous_response_id: the stored conversation comes first (instructions do not carry over)
    s3, r3 = call(base, "/v1/responses", {"input": "and then?", "previous_response_id": r1["id"], "max_output_tokens": 4,
                                          "temperature": 0})
    _, t3 = call(base, "/tokenize", {"messages": msgs[1:] + [{"role": "assistant", "content": text},
                                                            {"role": "user", "content": "and then?"}]})
    s4, r4 = call(base, "/v1/responses", {"input": "and then?", "max_output_tokens": 4, "temperature": 0})
    _, t4 = call(base, "/tokenize", {"messages": [{"role": "user", "content": "and then?"}]})
    check("responses: previous_response_id prepends the stored conversation (prompt = /tokenize of it; control: without, "
          "only the new input)",
          s3 == 200 and s4 == 200 and r3["usage"]["input_tokens"] == t3["count"] and r4["usage"]["input_tokens"] == t4["count"]
          and t3["count"] > t4["count"] and r3["previous_response_id"] == r1["id"],
          f"{r3.get('usage') if s3 == 200 else r3} vs {t3.get('count')}; control {t4.get('count')}")
    # text.format json_schema: enforced like response_format
    schema = {"type": "object", "x-guidance": {"whitespace_flexible": False},
              "properties": {"a": {"enum": ["x", "yy"]}, "b": {"type": "boolean"}},
              "required": ["a", "b"], "additionalProperties": False}
    plain = {k: v for k, v in schema.items() if k != "x-guidance"}
    good = 0
    for seed in range(3):
        s, r = call(base, "/v1/responses", {"input": "JSON please", "max_output_tokens": 40, "temperature": 1.0, "seed": seed,
                                            "text": {"format": {"type": "json_schema", "name": "t", "schema": schema}}})
        good += s == 200 and parses_and_validates(r["output"][0]["content"][0]["text"], plain) is None
    check("responses: text.format json_schema: 3 seeds, every output validates", good == 3, f"{good} of 3")
    for name, b in [("an unknown previous_response_id", {"input": "x", "previous_response_id": "resp_nope"}),
                    ("a hosted tool", {"input": "x", "tools": [{"type": "web_search"}]}),
                    ("an input_file", {"input": [{"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}]}),
                    ("background", {"input": "x", "background": True}),
                    ("no input", {"model": "m"})]:
        s, r = call(base, "/v1/responses", b)
        check(f"responses: refused: {name}", s == 400 and r.get("error", {}).get("type") == "invalid_request_error", f"{s} {r}")


# ---------------------------------------------------------------- /tokenize

def run_tokenize(base, max_len):
    text = "hello world"
    s, r = call(base, "/tokenize", {"prompt": text})
    s2, c = call(base, "/v1/completions", {"prompt": text, "max_tokens": 1})
    check("tokenize: a prompt counts what /v1/completions feeds the engine",
          s == 200 and s2 == 200 and r["count"] == len(r["tokens"]) == c["usage"]["prompt_tokens"]
          and r["max_model_len"] == max_len and r["token_strs"] is None, json.dumps(r)[:200])
    s, d = call(base, "/detokenize", {"tokens": r.get("tokens", [])})
    check("detokenize: back to the text", s == 200 and d.get("prompt") == text, json.dumps(d)[:200])
    s, r2 = call(base, "/tokenize", {"prompt": text, "add_special_tokens": False, "return_token_strs": True})
    check("tokenize: add_special_tokens changes nothing here (no BOS); token_strs spell the text",
          s == 200 and r2["tokens"] == r["tokens"] and "".join(r2["token_strs"]) == text, json.dumps(r2)[:200])
    s, r3 = call(base, "/v1/tokenize", {"prompt": text})
    check("tokenize: also under /v1/", s == 200 and r3 == r, str(s))

    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What's the weather in Paris?"}]
    tool = {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
                                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                           "required": ["city"]}}}
    counts = {}
    for name, extra in [("plain", {}), ("tools", {"tools": [tool]}),
                        ("tools, tool_choice none", {"tools": [tool], "tool_choice": "none"}),
                        ("thinking off", {"chat_template_kwargs": {"enable_thinking": False}}),
                        ("reasoning_effort low", {"reasoning_effort": "low"})]:
        s, t = call(base, "/tokenize", {"messages": msgs, **extra})
        s2, c = call(base, "/v1/chat/completions", {"messages": msgs, "max_tokens": 1, **extra})
        counts[name] = t.get("count") if s == 200 else None
        check(f"tokenize: messages ({name}) count what /v1/chat/completions feeds the engine",
              s == 200 and s2 == 200 and t["count"] == c["usage"]["prompt_tokens"],
              f"{s} {s2} tokenize {t.get('count') if s == 200 else t} chat {c['usage']['prompt_tokens'] if s2 == 200 else c}")
    check("tokenize: the template options change the count (tools, tool_choice none, thinking)",
          len({counts["plain"], counts["tools"], counts["thinking off"], counts["reasoning_effort low"]}) == 4
          and counts["tools, tool_choice none"] == counts["plain"], json.dumps(counts))
    s, full = call(base, "/tokenize", {"messages": msgs})
    s2, bare = call(base, "/tokenize", {"messages": msgs, "add_generation_prompt": False})
    check("tokenize: add_generation_prompt false drops the assistant prompt (a strict prefix)",
          s == s2 == 200 and bare["count"] < full["count"] and full["tokens"][:bare["count"]] == bare["tokens"],
          f"{bare.get('count')} vs {full.get('count')}")
    for name, path, body, want in [
        ("prompt and messages", "/tokenize", {"prompt": "x", "messages": msgs}, 400),
        ("neither", "/tokenize", {}, 400),
        ("a token-id prompt", "/tokenize", {"prompt": [1, 2]}, 400),
        ("continue_final_message", "/tokenize", {"messages": msgs, "continue_final_message": True,
                                                 "add_generation_prompt": False}, 400),
        ("a custom chat_template", "/tokenize", {"messages": msgs, "chat_template": "{{ messages }}"}, 400),
        ("a token outside the vocabulary", "/detokenize", {"tokens": [1, 99999]}, 400),
        ("tokens not a list", "/detokenize", {"tokens": "abc"}, 400),
    ]:
        s, _, _ = raw(base, "POST", path, body)
        check(f"tokenize: refused: {name}", s == want, f"{s}, expected {want}")
    for path in ("/tokenize", "/detokenize"):
        s, _, _ = raw(base, "POST", path, {"prompt": "x", "tokens": [1]}, key=None)
        check(f"{path} needs the API key when one is set", s == 401, str(s))


# ---- n > 1 -----------------------------------------------------------------------

def choice_tokens(c):
    return [e["token"] for e in (c.get("logprobs") or {}).get("content") or []]


def by_index(chunks):
    """A chat stream's chunks per choice index: {index: [choice, ...]}"""
    out = {}
    for c in chunks:
        for ch in c.get("choices") or []:
            out.setdefault(ch["index"], []).append(ch)
    return out


def run_n_tiny(base):
    """n > 1 on the tiny server (2 slots, so a third choice waits): one
    prefill, n choices, each the same as an n=1 request with seed + i."""
    q = user("tell me something")
    body = {"messages": q, "max_tokens": 12, "temperature": 1.0, "top_k": -1, "top_p": 1.0, "logprobs": True}
    m0 = parse_metrics(scrape(base)[2])
    s, r = call(base, "/v1/chat/completions", {**body, "n": 3, "seed": 40})
    m1 = parse_metrics(scrape(base)[2])
    ch = r.get("choices", []) if s == 200 else []
    toks = [choice_tokens(c) for c in ch]
    u = r.get("usage", {}) if s == 200 else {}
    check("n=3: three choices, indices 0..2, each with its own finish_reason and logprobs",
          [c["index"] for c in ch] == [0, 1, 2] and all(c["finish_reason"] == "length" and len(t) == 12 for c, t in zip(ch, toks)),
          json.dumps(r)[:300])
    check("n=3: usage counts the prompt once and sums the completions",
          u.get("completion_tokens") == sum(map(len, toks)) and u.get("total_tokens") == u.get("prompt_tokens", 0) + 36,
          json.dumps(u))
    t = r.get("timings", {})
    check("n=3: timings: one prompt, predicted_n summed",
          t.get("prompt_n", -1) + t.get("cache_n", 0) == u.get("prompt_tokens") and t.get("predicted_n") == 36
          and t.get("predicted_ms", 0) > 0, json.dumps(t))
    d = lambda name, **kw: val(m1, name, **kw) - val(m0, name, **kw)
    check("n=3: /metrics: 3 finished requests, 3 TTFTs, the prompt counted once, 36 generated tokens",
          d("vllm:request_success_total", finished_reason="length") == 3
          and d("vllm:time_to_first_token_seconds_count") == 3 and d("vllm:e2e_request_latency_seconds_count") == 3
          and d("vllm:request_generation_tokens_count") == 3 and d("vllm:request_prompt_tokens_count") == 1
          and d("vllm:prompt_tokens_total") == u.get("prompt_tokens") and d("vllm:generation_tokens_total") == 36,
          f"success +{d('vllm:request_success_total'):g}, ttft +{d('vllm:time_to_first_token_seconds_count'):g}, "
          f"prompt tokens +{d('vllm:prompt_tokens_total'):g}, request_prompt_tokens +{d('vllm:request_prompt_tokens_count'):g}, "
          f"generated +{d('vllm:generation_tokens_total'):g}")
    check("n=3: the choices differ (seeds 40, 41, 42)", len({tuple(x) for x in toks}) == 3, str(toks)[:300])
    refs = []
    for i in range(3):
        s2, r2 = call(base, "/v1/chat/completions", {**body, "seed": 40 + i})
        refs.append(choice_tokens(r2["choices"][0]) if s2 == 200 else None)
    check("n=3: choice i is token for token the n=1 request with seed 40 + i (choice 2 waited for a slot)",
          toks == refs, f"{toks} vs {refs}"[:400])
    s, r2 = call(base, "/v1/chat/completions", {**body, "n": 3, "seed": 40})
    check("n=3 with a seed is reproducible", s == 200 and [choice_tokens(c) for c in r2["choices"]] == toks)
    s, r2 = call(base, "/v1/chat/completions", {**body, "n": 3})
    un = [choice_tokens(c) for c in r2.get("choices", [])] if s == 200 else []
    check("n=3 without a seed: three different choices", len(un) == 3 and len({tuple(x) for x in un}) == 3, str(un)[:200])
    s, r2 = call(base, "/v1/chat/completions", {**body, "n": 2, "temperature": 0})
    g = [choice_tokens(c) for c in r2.get("choices", [])] if s == 200 else []
    check("greedy n=2: two identical choices", len(g) == 2 and g[0] == g[1] and len(g[0]) == 12, str(g)[:200])

    # ---- streamed ----
    s, chunks = call(base, "/v1/chat/completions", {**body, "n": 3, "seed": 40, "stream": True,
                                                    "stream_options": {"include_usage": True}}, stream=True)
    per = by_index(chunks) if s == 200 else {}
    fins = finish_chunks(chunks) if s == 200 else []
    streamed = [[e["token"] for x in per.get(i, []) for e in ((x.get("logprobs") or {}).get("content") or [])] for i in range(3)]
    check("n=3 streamed: a role chunk per index, interleaved deltas, a finish chunk per index, the same tokens",
          sorted(per) == [0, 1, 2] and all(per[i][0]["delta"].get("role") == "assistant" for i in range(3))
          and sorted(f["choices"][0]["index"] for f in fins) == [0, 1, 2] and streamed == toks,
          f"{s} indices {sorted(per)}, finishes {[f['choices'][0]['index'] for f in fins]}")
    check("n=3 streamed: usage and timings only on the last finish chunk, then the usage chunk",
          len(fins) == 3 and "usage" in fins[-1] and all("usage" not in f for f in fins[:-1])
          and fins[-1]["usage"]["completion_tokens"] == 36 and chunks[-1]["choices"] == []
          and chunks[-1]["usage"]["completion_tokens"] == 36,
          json.dumps([f.get("usage") for f in fins]))

    # ---- completions ----
    s, r = call(base, "/v1/completions", {"prompt": [[5, 6], [7, 8, 9]], "n": 2, "max_tokens": 5, "seed": 3,
                                          "logprobs": 0})
    ch = r.get("choices", []) if s == 200 else []
    check("completions, two prompts x n=2: four choices indexed prompt * n + i, prompts counted once each",
          [c["index"] for c in ch] == [0, 1, 2, 3] and r["usage"]["completion_tokens"] == 20
          and r["usage"]["prompt_tokens"] == 2 + 3 and ch[0]["text"] != ch[1]["text"], json.dumps(r.get("usage")))
    s, r1 = call(base, "/v1/completions", {"prompt": [7, 8, 9], "max_tokens": 5, "seed": 4, "logprobs": 0})
    check("completions: choice 3 (prompt 1, i 1) is the n=1 request with seed 3 + 1",
          s == 200 and r1["choices"][0]["logprobs"]["tokens"] == ch[3]["logprobs"]["tokens"],
          f"{r1['choices'][0]['logprobs']['tokens']} vs {ch[3]['logprobs']['tokens']}" if s == 200 and ch else str(s))
    s, r = call(base, "/v1/completions", {"prompt": "one two", "n": 2, "max_tokens": 5, "seed": 3, "echo": True})
    want = [c["text"] for c in r.get("choices", [])] if s == 200 else []
    s, chunks = call(base, "/v1/completions", {"prompt": "one two", "n": 2, "max_tokens": 5, "seed": 3, "echo": True,
                                               "stream": True}, stream=True)
    texts = {}
    for c in chunks if s == 200 else []:
        for x in c.get("choices") or []:
            texts[x["index"]] = texts.get(x["index"], "") + x["text"]
    check("completions n=2 streamed with echo: each index starts with the prompt and matches the non-streamed text",
          sorted(texts) == [0, 1] and [texts[0], texts[1]] == want and texts[0].startswith("one two") and want[0] != want[1],
          f"{texts} vs {want}")
    s, r = call(base, "/v1/completions", {"prompt": "one two", "n": 2, "max_tokens": 0, "echo": True, "logprobs": 1,
                                          "prompt_logprobs": 1})
    ch = r.get("choices", []) if s == 200 else []
    check("completions n=2, max_tokens 0, echo and prompt_logprobs: both choices carry the same prompt logprobs",
          len(ch) == 2 and ch[0]["logprobs"] == ch[1]["logprobs"] and ch[0].get("prompt_logprobs") == ch[1].get("prompt_logprobs")
          and ch[0].get("prompt_logprobs") and r["usage"]["completion_tokens"] == 0, json.dumps(r)[:300])

    # ---- more choices than slots, and a grammar per choice ----
    s, r = call(base, "/v1/chat/completions", {**body, "n": 5, "seed": 7})
    toks5 = [choice_tokens(c) for c in r.get("choices", [])] if s == 200 else []
    ref4 = call(base, "/v1/chat/completions", {**body, "seed": 11})[1]
    check("n=5 on 2 slots: all five complete; choice 4 is the n=1 request with seed 11",
          len(toks5) == 5 and all(len(x) == 12 for x in toks5) and toks5[4] == choice_tokens(ref4["choices"][0]),
          f"{s} {len(toks5)} choices")
    schema = {"type": "object", "x-guidance": {"whitespace_flexible": False},
              "properties": {"a": {"enum": ["x", "yy"]}, "c": {"type": "integer", "minimum": 0, "maximum": 9}},
              "required": ["a", "c"], "additionalProperties": False}
    plain = {k: v for k, v in schema.items() if k != "x-guidance"}
    s, r = call(base, "/v1/chat/completions", {"messages": user("JSON please"), "max_tokens": 64, "temperature": 1.0,
                                               "top_k": -1, "n": 3, "seed": 5, "response_format": json_schema_format("t", schema)})
    outs = [c["message"]["content"] for c in r.get("choices", [])] if s == 200 else []
    errs = [parses_and_validates(o, plain) for o in outs]
    check("json_schema n=3: each choice has its own grammar state; all three validate",
          len(outs) == 3 and errs == [None] * 3 and all(c["finish_reason"] == "stop" for c in r["choices"]), str(outs))


def run_n(base, profile):
    """n > 1 on the real model."""
    q = user("Write one sentence about the sea.")
    body = {"messages": q, "max_tokens": 40 if profile["can_disable_thinking"] else 96, **profile["think_off"]}
    text_of = lambda m: (m.get("content") or "") if profile["can_disable_thinking"] else ((m.get("reasoning_content") or "") + (m.get("content") or ""))
    s, r = call(base, "/v1/chat/completions", {**body, "n": 4, "seed": 21})
    a = [text_of(c["message"]) for c in r.get("choices", [])] if s == 200 else []
    s, r2 = call(base, "/v1/chat/completions", {**body, "n": 4, "seed": 21})
    b = [text_of(c["message"]) for c in r2.get("choices", [])] if s == 200 else []
    check("n=4 with a seed: four choices, reproducible, not all the same",
          len(a) == 4 and a == b and len(set(a)) > 1, f"{len(set(a))} distinct: {a}"[:400])
    u, t = r.get("usage", {}), r.get("timings", {})
    check("n=4: usage counts the prompt once; timings agree",
          u.get("completion_tokens") == t.get("predicted_n") and t.get("prompt_n", -1) + t.get("cache_n", 0) == u.get("prompt_tokens")
          and u.get("total_tokens") == u.get("prompt_tokens", 0) + u.get("completion_tokens", 0), json.dumps({"usage": u, "timings": t}))
    s, ch = call(base, "/v1/chat/completions", {**body, "n": 4, "seed": 21, "stream": True}, stream=True)
    per = by_index(ch) if s == 200 else {}
    st = ["".join((x["delta"].get("reasoning_content") or "") + (x["delta"].get("content") or "")
                  for x in per.get(i, [])) for i in range(4)] if not profile["can_disable_thinking"] else [
        "".join(x["delta"].get("content") or "" for x in per.get(i, [])) for i in range(4)]
    check("n=4 streamed: the same four texts, by index", st == a, str(st)[:300])
    s, r = call(base, "/v1/chat/completions", {**body, "n": 2, "temperature": 0})
    g = [text_of(c["message"]) for c in r.get("choices", [])] if s == 200 else []
    check("greedy n=2: two identical choices", len(g) == 2 and g[0] == g[1] and g[0], str(g)[:200])
    schema = SCHEMAS["enums"]
    s, r = call(base, "/v1/chat/completions", {"messages": user(PROMPTS["enums"]), "max_tokens": 200, "n": 3, "seed": 2,
                                               **profile["think_off"],
                                               "response_format": json_schema_format("enums", schema)})
    outs = [c["message"]["content"] for c in r.get("choices", [])] if s == 200 else []
    check("json_schema n=3: every choice validates", len(outs) == 3 and all(parses_and_validates(o, schema) is None for o in outs),
          str(outs)[:300])


# ---------------------------------------------------------------- robustness

LONG = {"prompt": "hi", "max_tokens": 30000, "min_tokens": 30000}  # ~20 s on the tiny model


def start_server(args, extra, label):
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    log = open(f"tmp/logs/serve-e2e-{label}.log", "w")
    cmd = [args.server, "--model", args.model or "tools/oracle/tiny-model-mtp", "--tokenizer", "tools/oracle/tiny-qwen4-tokenizer",
           "--no-vision", "--max-len", "32768", "--row-budget", "32", "--prefill-chunk", "16",
           "--listen", f"127.0.0.1:{port}", "--api-key", KEY] + extra
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    ok = wait_until(lambda: proc.poll() is not None or _up(base), 120, 0.1)
    if not ok or proc.poll() is not None:
        check(f"{label}: the server came up", False, f"see tmp/logs/serve-e2e-{label}.log")
        return proc, None
    return proc, base


def _up(base):
    try:
        return health(base)[0] == 200
    except Exception:
        return False


def kill_server(proc):
    if proc.poll() is None:
        proc.kill()
    proc.wait(30)


def run_robustness(args):
    disk_dir = os.path.join(ROOT, f"tmp/serve-e2e-disk-{os.getpid()}")
    shutil.rmtree(disk_dir, ignore_errors=True)
    for label, fn in [("queue", run_queue), ("queue-control", run_queue_control), ("timeout", run_timeout),
                      ("timeout-queue-wait", run_timeout_queue_wait), ("shutdown", run_shutdown),
                      ("shutdown-twice", run_shutdown_twice), ("cors-any", run_cors_any), ("n", run_n_robust),
                      ("clamp", run_clamp), ("store", run_store), ("store-disk", run_store_disk), ("store-off", run_store_off)]:
        extra = {"queue": ["--slots", "1", "--max-queue", "1",
                           "--cors-origin", "http://ok.example,http://two.example", "--cors-origin", "http://three.example"],
                 "queue-control": ["--slots", "1"],
                 "timeout": ["--slots", "1", "--request-timeout", "2"],
                 "timeout-queue-wait": ["--slots", "1", "--request-timeout", "2"],
                 "shutdown": ["--slots", "5", "--shutdown-grace", "5"],
                 "shutdown-twice": ["--slots", "1", "--shutdown-grace", "30"],
                 "cors-any": ["--slots", "1", "--cors-origin", "*"],
                 "n": ["--slots", "2", "--request-timeout", "4", "--shutdown-grace", "1"],
                 "clamp": ["--slots", "1", "--max-len", "512"],
                 "store": ["--slots", "2", "--prefix-cache-gb", "0.25"],
                 "store-disk": ["--slots", "2", "--prefix-store-dir", disk_dir, "--prefix-store-gb", "0.25"],
                 "store-off": ["--slots", "2"]}[label]
        proc, base = start_server(args, extra, label)
        if base is None:
            kill_server(proc)
            continue
        try:
            fn(base, proc)
        except Exception as e:  # a crash in one scenario must not hide the others
            check(f"{label}: ran to the end", False, repr(e))
        finally:
            kill_server(proc)
    shutil.rmtree(disk_dir, ignore_errors=True)


# ---- the prefix store (--prefix-cache-gb): more chats than slots ----------------

def store_round_robin(base, docs, turns, body, follow):
    """len(docs) chats taking turns round robin, `turns` turns each: turn 1 is
    the doc, every later turn the conversation so far (each reply sent back
    as the client got it) and a follow-up.  Returns, per turn, one
    (cached_tokens, prompt_tokens, the previous turn's prompt_tokens,
    TTFT ms = timings.queue_ms + prompt_ms) per chat."""
    convs = [[{"role": "user", "content": d}] for d in docs]
    prev = [0] * len(docs)
    out = []
    for t in range(turns):
        row = []
        for i, msgs in enumerate(convs):
            s, r = call(base, "/v1/chat/completions", {"messages": msgs, **body})
            if s != 200:
                row.append((-1, 0, prev[i], 0.0))
                continue
            u, tm = r.get("usage", {}), r.get("timings", {})
            c = u.get("prompt_tokens_details", {}).get("cached_tokens", -1)
            row.append((c, u.get("prompt_tokens", 0), prev[i], tm.get("queue_ms", 0.0) + tm.get("prompt_ms", 0.0)))
            prev[i] = u.get("prompt_tokens", 0)
            m = r["choices"][0]["message"]
            msgs.append({"role": "assistant", "content": m.get("content"), "reasoning_content": m.get("reasoning_content")})
            msgs.append({"role": "user", "content": follow[(t + i) % len(follow)]})
        out.append(row)
    return out


def store_tiny_docs():
    return [f"Chat {i}: " + "".join(chr(97 + (i * 7 + k * k) % 26) for k in range(160)) for i in range(4)]


def run_store(base, proc):
    """--slots 2 --prefix-cache-gb 0.25: 4 chats round robin, 3 turns.  Each
    chat's slot is taken by another before its next turn, so every later turn
    resumes from the store, at least at the end of its previous prompt."""
    s, h0 = health(base)
    st0 = h0.get("prefix_cache", {}).get("store", {})
    m0 = parse_metrics(scrape(base)[2])
    res = store_round_robin(base, store_tiny_docs(), 3, {"max_tokens": 8, "temperature": 0},
                            ["Go on.", "And then?", "Why?"])
    later = [x for row in res[1:] for x in row]
    ok = all(p0 <= c < p for c, p, p0, _ in later)
    check("prefix store: 4 chats on 2 slots, round robin: every later turn resumes at least at its previous prompt's end",
          ok, f"(cached, prompt, previous prompt): {[x[:3] for x in later]}")
    s, h1 = health(base)
    st = h1.get("prefix_cache", {}).get("store", {})
    hits = st.get("hits", 0) - st0.get("hits", 0)
    check("prefix store: /health counts a store hit for each later turn, saves, bytes within its size",
          st.get("enabled") is True and hits == len(later) and st.get("saves", 0) >= len(later)
          and 0 < st.get("used_bytes", 0) <= st.get("budget_bytes", 0) == 1 << 28, json.dumps(st))
    m1 = parse_metrics(scrape(base)[2])
    d = lambda n: val(m1, n) - val(m0, n)  # noqa: E731
    cached = sum(x[0] for row in res for x in row)
    check("prefix store: /metrics store hits and tokens equal /health's, prefix-cache hit tokens equal the responses' sum",
          d("tenyak:prefix_store_hits_total") == hits and d("tenyak:prefix_store_hit_tokens_total") == st.get("hit_tokens", -1)
          - st0.get("hit_tokens", 0) and d("vllm:prefix_cache_hits_total") == cached
          and d("tenyak:prefix_store_saves_total") == st.get("saves", 0) - st0.get("saves", 0)
          and 0 < val(m1, "tenyak:prefix_store_usage_perc") <= 1,
          f"store hits {d('tenyak:prefix_store_hits_total')}, tokens {d('tenyak:prefix_store_hit_tokens_total')}, "
          f"prefix hits {d('vllm:prefix_cache_hits_total')} vs {cached}")


def run_store_disk(base, proc):
    """--slots 2 --prefix-store-dir ... --prefix-store-gb 0.25 (0 RAM arena):
    4 chats round robin, 3 turns — spills directly to O_DIRECT disk and
    restores from disk on later turns."""
    s, h0 = health(base)
    m0 = parse_metrics(scrape(base)[2])
    res = store_round_robin(base, store_tiny_docs(), 3, {"max_tokens": 8, "temperature": 0},
                            ["Go on.", "And then?", "Why?"])
    later = [x for row in res[1:] for x in row]
    ok = all(p0 <= c < p for c, p, p0, _ in later)
    check("prefix store disk: 4 chats on 2 slots (0 RAM arena): every later turn resumes at least at its previous prompt's end",
          ok, f"(cached, prompt, previous prompt): {[x[:3] for x in later]}")
    wait_until(lambda: health(base)[1].get("prefix_cache", {}).get("store", {}).get("disk", {}).get("writes", 0) >= len(later), 5)
    s, h1 = health(base)
    st = h1.get("prefix_cache", {}).get("store", {})
    dk = st.get("disk", {})
    m1 = parse_metrics(scrape(base)[2])
    d = lambda n: val(m1, n) - val(m0, n)  # noqa: E731
    check("prefix store disk: /health and /metrics report O_DIRECT disk writes, hits, zero corruptions",
          st.get("enabled") is True and st.get("budget_bytes") == 0 and dk.get("enabled") is True
          and dk.get("hits", 0) == len(later) and dk.get("writes", 0) >= len(later)
          and dk.get("corrupt", 1) == 0 and 0 < dk.get("used_bytes", 0) <= dk.get("budget_bytes", 0)
          and d("tenyak:prefix_store_disk_hits_total") == dk.get("hits", -1)
          and d("tenyak:prefix_store_disk_writes_total") == dk.get("writes", -1),
          f"health {json.dumps(dk)}, metrics hits={d('tenyak:prefix_store_disk_hits_total')}, writes={d('tenyak:prefix_store_disk_writes_total')}")


def run_store_off(base, proc):
    """The control: the same chats without the store reuse nothing after their
    first turn (each one's slot went to another chat)."""
    res = store_round_robin(base, store_tiny_docs(), 3, {"max_tokens": 8, "temperature": 0},
                            ["Go on.", "And then?", "Why?"])
    later = [x[0] for row in res[1:] for x in row]
    s, h = health(base)
    st = h.get("prefix_cache", {}).get("store", {})
    check("prefix store control: without it, the same chats on 2 slots reuse nothing after their first turn",
          later and all(c == 0 for c in later) and st.get("enabled") is False, f"cached {later}; store {json.dumps(st)}")


def store_bench(args):
    """8 chats on the real checkpoint, round robin, 3 turns, each turn 1 a
    ~3.5k-token document: --slots 4 with the prefix store, without it, and
    --slots 8 without it.  Prints each turn's TTFT and cached tokens."""
    essay = open(os.path.join(ROOT, "refdata/prompts/essay.txt")).read()
    docs = []
    for i in range(8):
        off = i * 3700
        rot = essay[off:] + "\n\n" + essay[:off]
        docs.append(f"Document {i + 1}.\n\n" + rot[:14000] + "\n\nWhat is this document about, in two sentences?")
    follow = ["Which claim in it is the weakest, and why?", "Summarise your previous answer in one line.",
              "Name one example it gives."]
    body = {"max_tokens": 64, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    configs = [(f"--slots 4 --prefix-cache-gb {args.store_gb}", ["--slots", "4", "--prefix-cache-gb", args.store_gb]),
               ("--slots 4", ["--slots", "4"]),
               ("--slots 8", ["--slots", "8"])]
    for label, extra in configs:
        port = free_port()
        base = f"http://127.0.0.1:{port}"
        logf = f"tmp/logs/serve-store-bench-{len(extra)}-{extra[1]}.log"
        cmd = [args.server, "--model", args.model or "models/qwen4-35b-a3b", "--listen", f"127.0.0.1:{port}",
               "--max-len", "16384", "--api-key", KEY] + extra
        proc = subprocess.Popen(cmd, stdout=open(logf, "w"), stderr=subprocess.STDOUT)
        try:
            if not wait_until(lambda: proc.poll() is not None or _up(base), 900, 1.0) or proc.poll() is not None:
                check(f"store bench {label}: the server came up", False, logf)
                continue
            # warm-up: the first prefill pays the weight promotion
            call(base, "/v1/completions", {"prompt": essay[:8000], "max_tokens": 2, "temperature": 0})
            res = store_round_robin(base, docs, 3, body, follow)
            s, h = health(base)
            print(f"\n{label}")
            print("turn  TTFT mean   min     max     cached of prompt   resumed at >= the previous prompt's end")
            for t, row in enumerate(res):
                tt = [x[3] for x in row]
                good = sum(1 for c, p, p0, _ in row if t > 0 and c >= p0)
                print(f"{t + 1:>4}  {sum(tt) / len(tt):>7.0f} ms {min(tt):>5.0f}  {max(tt):>6.0f}  "
                      f"{sum(x[0] for x in row):>7} of {sum(x[1] for x in row):>6}   {good if t else '-'} of {len(row)}")
            print("prefix cache:", json.dumps(h.get("prefix_cache", {})))
            if "--prefix-cache-gb" in extra:
                later = [x for row in res[1:] for x in row]
                check(f"store bench {label}: every later turn resumes at least at its previous prompt's end",
                      all(p0 <= c < p for c, p, p0, _ in later), f"{[x[:3] for x in later]}")
        finally:
            proc.terminate()
            proc.wait(60)
    print(f"serve_e2e: {'PASS' if not FAILS else 'FAIL: ' + ', '.join(FAILS)}")
    return 1 if FAILS else 0


def run_queue(base, proc):
    """--slots 1 --max-queue 1: one running, one waiting, the third is a 429.
    A asks for n=2: its second choice waits for the slot too, but the queue
    counts requests, not choices."""
    ok_origin = {"Origin": "http://ok.example"}
    a = Stream(base, "/v1/completions", {**LONG, "n": 2}, headers=ok_origin)
    check("queue: A streams (holds the only slot)", a.status == 200 and running(base, 1), str(a.status))
    check("CORS: an SSE response carries Access-Control-Allow-Origin",
          a.headers.get("access-control-allow-origin") == "http://ok.example" and a.headers.get("vary") == "Origin",
          json.dumps(a.headers))
    b = Stream(base, "/v1/completions", LONG)
    waiting = wait_until(lambda: health(base)[1].get("waiting_requests") == 1, 10)
    check("queue: B waits for the slot (/health waiting_requests 1)", b.status == 200 and waiting, json.dumps(health(base)[1])[:300])
    t0 = time.time()
    s, hd, r = raw(base, "POST", "/v1/completions", LONG, headers=ok_origin)
    check("queue: C is refused at once with 429 and Retry-After",
          s == 429 and hd.get("retry-after") == "1" and time.time() - t0 < 2
          and isinstance(r, dict) and r["error"]["type"] == "rate_limit_exceeded", f"{s} {json.dumps(hd)} {r}")
    check("CORS: a 429 carries Access-Control-Allow-Origin", hd.get("access-control-allow-origin") == "http://ok.example",
          json.dumps(hd))
    s, hd, _ = raw(base, "POST", "/v1/chat/completions", {"messages": user("hi"), "stream": True, "max_tokens": 4})
    check("queue: a streamed request is refused the same way (429, not a stream)",
          s == 429 and "text/event-stream" not in hd.get("content-type", ""), str(s))
    h = health(base)[1]
    m = parse_metrics(scrape(base)[2])
    check("queue: /health and /metrics agree: 1 running, 1 waiting (and A's second choice), 2 rejected",
          h["running_requests"] == 1 and h["waiting_requests"] == 1 and h["waiting_choices"] == 1 and h["max_queue"] == 1
          and val(m, "vllm:num_requests_waiting") == 1 and val(m, "vllm:num_requests_running") == 1
          and val(m, "tenyak:request_rejected_total", reason="queue_full") == 2,
          f"health {h['running_requests']}/{h['waiting_requests']}, metrics {val(m, 'vllm:num_requests_running'):g}/"
          f"{val(m, 'vllm:num_requests_waiting'):g}, rejected {val(m, 'tenyak:request_rejected_total', reason='queue_full'):g}")
    s, hd, r = anth(base, "/v1/messages", {"messages": user("hi"), "max_tokens": 4, "stream": True})
    check("queue: /v1/messages gets the 429 in Anthropic's shape (rate_limit_error), with Retry-After",
          s == 429 and hd.get("retry-after") == "1" and anth_error(r, "rate_limit_error"), f"{s} {r}")
    s, hd, r = raw(base, "POST", "/v1/responses", {"input": "hi", "max_output_tokens": 4})
    check("queue: /v1/responses gets the 429 in OpenAI's shape",
          s == 429 and hd.get("retry-after") == "1" and r["error"]["type"] == "rate_limit_exceeded", f"{s} {r}")
    a.close()
    b.close()
    idle = wait_until(lambda: health(base)[1].get("active_requests") == 0, 10)
    s, r = call(base, "/v1/completions", {"prompt": "hi", "max_tokens": 4})
    check("queue: once they hang up the slot and the queue are free again", idle and s == 200, str(s))

    # ---- CORS, on the same server ----
    for origin in ("http://ok.example", "http://two.example", "http://THREE.example"):
        s, hd, _ = raw(base, "OPTIONS", "/v1/chat/completions", key=None,
                       headers={"Origin": origin, "Access-Control-Request-Method": "POST",
                                "Access-Control-Request-Headers": "authorization, content-type"})
        check(f"CORS: preflight from {origin}: 204, no API key needed",
              s == 204 and hd.get("access-control-allow-origin") == origin
              and "POST" in hd.get("access-control-allow-methods", "")
              and hd.get("access-control-allow-headers") == "authorization, content-type", f"{s} {json.dumps(hd)}")
    s, hd, _ = raw(base, "OPTIONS", "/v1/chat/completions", key=None,
                   headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
    check("CORS: preflight from another origin is 403, without the header",
          s == 403 and "access-control-allow-origin" not in hd, f"{s} {json.dumps(hd)}")
    s, hd, _ = raw(base, "GET", "/v1/models", headers={"Origin": "http://evil.example"})
    check("CORS: a response to another origin has no Access-Control-Allow-Origin (Vary: Origin)",
          s == 200 and "access-control-allow-origin" not in hd and hd.get("vary") == "Origin", json.dumps(hd))
    for name, method, path, key, want in [("401", "GET", "/v1/models", None, 401), ("404", "GET", "/nope", KEY, 404),
                                          ("200", "POST", "/tokenize", KEY, 200)]:
        s, hd, _ = raw(base, method, path, {"prompt": "x"} if method == "POST" else None, key=key,
                       headers={"Origin": "http://two.example"})
        check(f"CORS: a {name} carries Access-Control-Allow-Origin",
              s == want and hd.get("access-control-allow-origin") == "http://two.example", f"{s} {json.dumps(hd)}")


def run_queue_control(base, proc):
    """No --max-queue: the same three requests all get in, and nothing
    times out.  Then a client hanging up mid-stream frees its slot."""
    a = Stream(base, "/v1/completions", LONG)
    running(base, 1)
    b = Stream(base, "/v1/completions", LONG)
    c = Stream(base, "/v1/completions", LONG)
    waiting = wait_until(lambda: health(base)[1].get("waiting_requests") == 2, 10)
    check("control (no --max-queue): the third request queues too (no 429)",
          [a.status, b.status, c.status] == [200, 200, 200] and waiting, str([a.status, b.status, c.status]))
    time.sleep(max(0.0, 3.0 - (time.time() - a.t0)))
    n = metric(base, "vllm:generation_tokens_total")
    time.sleep(0.3)
    more = metric(base, "vllm:generation_tokens_total") - n
    check("control (no --request-timeout): A still generates after 3 s, no error",
          not a.ended.is_set() and more > 0 and not a.errors() and health(base)[1]["running_requests"] == 1,
          f"+{more:g} tokens in 0.3 s")
    before = parse_metrics(scrape(base)[2])
    for s in (a, b, c):
        s.close()
    idle = wait_until(lambda: health(base)[1].get("active_requests") == 0, 10)
    steps = health(base)[1]["steps"]
    time.sleep(1.0)
    after = parse_metrics(scrape(base)[2])
    check("hang-up: three clients hung up: nothing runs or waits, the engine stops stepping",
          idle and health(base)[1]["steps"] == steps
          and val(after, "vllm:request_success_total", finished_reason="abort")
          - val(before, "vllm:request_success_total", finished_reason="abort") == 3,
          f"steps {steps} -> {health(base)[1]['steps']}")


def run_timeout(base, proc):
    """--request-timeout 2: a stream ends with an error event, a non-streamed
    request is a 504, the slot comes back, /metrics counts timeouts."""
    s = Stream(base, "/v1/completions", LONG)
    s.ended.wait(15)
    took = (s.end_time or time.time()) - s.t0
    errs = s.errors()
    check("timeout: the stream generated, then ended with an error event (code request_timeout) and [DONE]",
          s.status == 200 and len(errs) == 1 and errs[0].get("code") == "request_timeout" and generated(errs[0]) > 100
          and "error" in s.events[-1] and s.done and not s.finish_reasons() and 2.0 <= took < 4.0,
          f"errors {errs}, done {s.done}, {took:.2f} s")
    t0 = time.time()
    st, hd, r = raw(base, "POST", "/v1/chat/completions", {"messages": user("hi"), "max_tokens": 30000, "min_tokens": 30000})
    took = time.time() - t0
    check("timeout: a non-streamed request is a 504 with code request_timeout",
          st == 504 and isinstance(r, dict) and r["error"]["code"] == "request_timeout" and 2.0 <= took < 4.0,
          f"{st} {r} {took:.2f} s")
    idle = wait_until(lambda: health(base)[1].get("active_requests") == 0, 5)
    st, r = call(base, "/v1/completions", {"prompt": "hi", "max_tokens": 4})
    m = parse_metrics(scrape(base)[2])
    check("timeout: the slot came back; /metrics counts both as finished_reason=timeout",
          idle and st == 200 and val(m, "vllm:request_success_total", finished_reason="timeout") == 2
          and val(m, "vllm:request_success_total", finished_reason="abort") == 0,
          f"timeout {val(m, 'vllm:request_success_total', finished_reason='timeout'):g}")
    # the other APIs, each in its own shape
    for path, body, want in [
        ("/v1/messages", {"messages": user("hi"), "max_tokens": 30000, "min_tokens": 30000}, "error"),
        ("/v1/responses", {"input": "hi", "max_output_tokens": 30000, "min_tokens": 30000}, "response.failed"),
    ]:
        st = Stream(base, path, body)
        st.ended.wait(15)
        kinds = [n for n, _ in st.named]
        last = st.named[-1][1] if st.named else {}
        if want == "error":
            ok = anth_error(last, "timeout_error") and "message_stop" not in kinds and kinds[0] == "message_start"
            msg = last.get("error", {}).get("message", "")
        else:
            ok = last.get("response", {}).get("status") == "failed" and "response.completed" not in kinds
            msg = last.get("response", {}).get("error", {}).get("message", "")
        check(f"timeout: a {path} stream ends with {want} ({'timeout_error' if want == 'error' else 'status failed'})",
              st.status == 200 and kinds and kinds[-1] == want and ok and "--request-timeout" in msg and generated({"message": msg}) > 100,
              f"{kinds[:3]}...{kinds[-2:]} {last}"[:400])
    st, _, r = anth(base, "/v1/messages", {"messages": user("hi"), "max_tokens": 30000, "min_tokens": 30000})
    check("timeout: a non-streamed /v1/messages request is a 504 timeout_error", st == 504 and anth_error(r, "timeout_error"),
          f"{st} {r}")
    # a stream that asked for include_usage gets no usage chunk after its
    # error event: the usage and timings of a failed stream mean nothing
    st, ch = call(base, "/v1/chat/completions", {"messages": user("hi"), "max_tokens": 30000, "min_tokens": 30000,
                                                 "stream": True, "stream_options": {"include_usage": True}}, stream=True)
    err_at = next((i for i, c in enumerate(ch) if isinstance(c, dict) and "error" in c), None)
    usage_after = [c for c in ch[err_at + 1:] if isinstance(c, dict) and c.get("usage")] if err_at is not None else []
    check("timeout: no usage chunk after the error event of a stream that asked for include_usage",
          st == 200 and err_at is not None and not usage_after, f"{len(ch)} chunks, error at {err_at}")


def run_timeout_queue_wait(base, proc):
    """Issue #47: --request-timeout 2 starts at slot admission, not arrival.
    Two 2 s blockers keep the single slot busy for ~4 s (> timeout): a short
    request queued behind them still finishes 200, and a long stream queued
    behind them still gets the full 2 s generation budget once admitted."""
    a1 = Stream(base, "/v1/completions", LONG)
    check("timeout queue-wait: first blocker holds the slot", a1.status == 200 and running(base, 1), str(a1.status))
    a2 = Stream(base, "/v1/completions", LONG)
    wait_until(lambda: health(base)[1].get("waiting_requests") == 1, 10)
    short_res = {}
    t_short = time.time()
    t = threading.Thread(target=lambda: short_res.update(
        r=call(base, "/v1/completions", {"prompt": "hi", "max_tokens": 4, **FORCE_A}),
        done=time.time(),
    ))
    t.start()
    wait_until(lambda: health(base)[1].get("waiting_requests") == 2, 10)
    long_q = Stream(base, "/v1/completions", LONG)
    wait_until(lambda: health(base)[1].get("waiting_requests") == 3, 10)
    t.join(20)
    a1.ended.wait(10)
    a2.ended.wait(10)
    long_q.ended.wait(15)
    st_s, r_s = short_res.get("r", (0, {}))
    short_done = short_res.get("done", t_short)
    short_wall = short_done - t_short
    short_q_ms = r_s.get("timings", {}).get("queue_ms", 0.0) if isinstance(r_s, dict) else 0.0
    check("timeout queue-wait: a request queued longer than --request-timeout still succeeds once admitted",
          st_s == 200 and r_s["usage"]["completion_tokens"] == 4 and short_q_ms >= 3000.0 and short_wall >= 3.0,
          f"status {st_s}, queue_ms {short_q_ms:.0f}, wall {short_wall:.2f} s")
    long_end = long_q.end_time or time.time()
    long_wall = long_end - long_q.t0
    long_post_admit = long_end - short_done
    long_errs = long_q.errors()
    # long_q waited ~4 s behind a1+a2+short, then got its full 2 s generation budget (~6 s total)
    check("timeout queue-wait: a long stream queued behind blockers gets the full 2 s generation budget",
          long_q.status == 200 and len(long_errs) == 1 and long_errs[0].get("code") == "request_timeout"
          and generated(long_errs[0]) > 100 and long_q.done and long_wall >= 5.0 and long_post_admit >= 1.8,
          f"errors {long_errs}, done {long_q.done}, wall {long_wall:.2f} s, post_admit {long_post_admit:.2f} s")


def run_shutdown(base, proc):
    """--shutdown-grace 5, three requests in flight at SIGTERM: a short stream
    finishes normally, a long stream ends with finish_reason abort and
    [DONE] after the grace, a long non-streamed request gets a 503; new
    requests get 503, /health says draining; the process exits 0."""
    short = Stream(base, "/v1/completions", {"prompt": "hi", "max_tokens": 3000, "min_tokens": 3000})
    long = Stream(base, "/v1/chat/completions", {"messages": user("hi"), "max_tokens": 30000, "min_tokens": 30000,
                                                 "stream_options": {"include_usage": True}})
    msg = Stream(base, "/v1/messages", {"messages": user("hi"), "max_tokens": 30000, "min_tokens": 30000})
    resp = Stream(base, "/v1/responses", {"input": "hi", "max_output_tokens": 30000, "min_tokens": 30000})
    plain = {}
    t = threading.Thread(target=lambda: plain.update(r=raw(base, "POST", "/v1/completions", LONG)))
    t.start()
    started = running(base, 5)
    t_sig = time.time()
    proc.send_signal(signal.SIGTERM)
    draining = wait_until(lambda: health(base)[0] == 503, 2)
    s, h = health(base)
    check("shutdown: /health answers 503, status draining", started and draining and h.get("status") == "draining",
          f"{s} {json.dumps(h)[:200]}")
    s, hd, r = raw(base, "POST", "/v1/chat/completions", {"messages": user("hi"), "max_tokens": 4})
    check("shutdown: a new request gets 503 with Retry-After", s == 503 and "retry-after" in hd, f"{s} {r}")
    s, _, _ = raw(base, "POST", "/tokenize", {"prompt": "x"})
    check("shutdown: /metrics and /tokenize still answer while draining",
          s == 200 and metric(base, "tenyak:request_rejected_total", reason="draining") == 1, str(s))
    s, hd, r = anth(base, "/v1/messages", {"messages": user("hi"), "max_tokens": 4})
    check("shutdown: a new /v1/messages request gets 503 in Anthropic's shape (overloaded_error)",
          s == 503 and "retry-after" in hd and anth_error(r, "overloaded_error"), f"{s} {r}")
    short.ended.wait(10)
    check("shutdown: a request that finishes within the grace ends normally (finish_reason length, [DONE])",
          short.end_time and short.end_time > t_sig and short.end_time < t_sig + 5 and short.finish_reasons() == ["length"]
          and short.done, f"{short.finish_reasons()} done {short.done}")
    long.ended.wait(15)
    took = (long.end_time or time.time()) - t_sig
    fin = finish_chunks(long.events)
    check("shutdown: a stream still running after the grace ends cleanly: finish_reason abort, usage, [DONE]",
          len(fin) == 1 and fin[0]["choices"][0]["finish_reason"] == "abort" and fin[0]["usage"]["completion_tokens"] > 0
          and long.events[-1]["choices"] == [] and long.done and not long.errors() and 4.5 <= took < 8,
          f"{[f['choices'][0]['finish_reason'] for f in fin]} done {long.done} errors {long.errors()} at {took:.2f} s")
    for st, path, want in [(msg, "/v1/messages", "error"), (resp, "/v1/responses", "response.failed")]:
        st.ended.wait(5)
        kinds = [n for n, _ in st.named]
        last = st.named[-1][1] if st.named else {}
        text = (last.get("error", {}) if want == "error" else last.get("response", {}).get("error") or {}).get("message", "")
        took = (st.end_time or time.time()) - t_sig
        check(f"shutdown: a {path} stream still running after the grace ends with {want} "
              f"({'overloaded_error' if want == 'error' else 'status failed'}), after its deltas",
              kinds and kinds[-1] == want and "shutting down" in text and len(kinds) > 4 and 4.5 <= took < 8
              and (anth_error(last, "overloaded_error") if want == "error" else last["response"]["status"] == "failed"),
              f"{kinds[:3]}...{kinds[-2:]} at {took:.2f} s: {text}")
    t.join(15)
    s, hd, r = plain.get("r", (None, {}, None))
    check("shutdown: a non-streamed request still running after the grace gets 503", s == 503 and "retry-after" in hd, f"{s} {r}")
    try:
        code = proc.wait(10)
    except subprocess.TimeoutExpired:
        code = None
    check("shutdown: the process then exits 0", code == 0, f"exit {code}, {time.time() - t_sig:.2f} s after SIGTERM")


def run_shutdown_twice(base, proc):
    """--shutdown-grace 30: a second signal exits at once, cutting the stream
    (the control for the clean end above: no [DONE])."""
    s = Stream(base, "/v1/completions", LONG)
    running(base, 1)
    t_sig = time.time()
    proc.send_signal(signal.SIGTERM)
    time.sleep(0.3)
    proc.send_signal(signal.SIGINT)
    try:
        code = proc.wait(5)
    except subprocess.TimeoutExpired:
        code = None
    s.ended.wait(5)
    check("shutdown: a second signal exits at once (130), the stream is cut without [DONE]",
          code == 130 and time.time() - t_sig < 3 and not s.done and not s.finish_reasons(),
          f"exit {code}, done {s.done}, {time.time() - t_sig:.2f} s")


def run_cors_any(base, proc):
    s, hd, _ = raw(base, "GET", "/health", key=None)
    check("CORS *: Access-Control-Allow-Origin * on every response", s == 200 and hd.get("access-control-allow-origin") == "*",
          json.dumps(hd))
    s, hd, _ = raw(base, "OPTIONS", "/tokenize", key=None, headers={"Origin": "http://any.example",
                                                                    "Access-Control-Request-Method": "POST"})
    check("CORS *: any origin's preflight is 204", s == 204 and hd.get("access-control-allow-origin") == "*", str(s))
    s, hd, _ = raw(base, "POST", "/v1/completions", "{not json", headers={"Origin": "http://any.example"})
    check("CORS *: an error carries it too", s == 400 and hd.get("access-control-allow-origin") == "*", str(s))
    run_tokenize(base, 32768)


def run_n_robust(base, proc):
    """--slots 2 --request-timeout 4 --shutdown-grace 1, with n=3 (one choice
    waits for a slot): a hang-up ends all three, the deadline ends all three,
    shutdown ends both choices of an n=2 stream cleanly."""
    s = Stream(base, "/v1/completions", {**LONG, "n": 3})
    started = running(base, 2) and wait_until(lambda: health(base)[1].get("waiting_choices") == 1, 5)
    h = health(base)[1]
    check("n: n=3 on 2 slots: 2 running, the third choice waiting (waiting_requests 0)",
          s.status == 200 and started and h["waiting_requests"] == 0, json.dumps(h)[:300])
    before = metric(base, "vllm:request_success_total", finished_reason="abort")
    s.close()
    idle = wait_until(lambda: health(base)[1].get("active_requests") == 0, 10)
    steps = health(base)[1]["steps"]
    time.sleep(1.0)
    ab = metric(base, "vllm:request_success_total", finished_reason="abort") - before
    check("n: a hang-up ends all three choices (abort +3, the waiting one included); the engine stops stepping",
          idle and ab == 3 and health(base)[1]["steps"] == steps and health(base)[1]["waiting_choices"] == 0,
          f"abort +{ab:g}, steps {steps} -> {health(base)[1]['steps']}")
    s = Stream(base, "/v1/completions", {**LONG, "n": 3})
    s.ended.wait(15)
    took = (s.end_time or time.time()) - s.t0
    errs = s.errors()
    idle = wait_until(lambda: health(base)[1].get("active_requests") == 0, 5)
    to = metric(base, "vllm:request_success_total", finished_reason="timeout")
    check("n: the deadline ends all three choices: one error event (request_timeout), [DONE], timeout +3",
          len(errs) == 1 and errs[0].get("code") == "request_timeout" and generated(errs[0]) > 100 and s.done
          and 4.0 <= took < 6.0 and idle and to == 3,
          f"errors {errs}, done {s.done}, {took:.2f} s, timeout {to:g}")
    st = Stream(base, "/v1/chat/completions", {"messages": user("hi"), "max_tokens": 30000, "min_tokens": 30000, "n": 2})
    running(base, 2)
    t_sig = time.time()
    proc.send_signal(signal.SIGTERM)
    st.ended.wait(10)
    fin = finish_chunks(st.events)
    check("n: shutdown: both choices of an n=2 stream end with finish_reason abort, then usage and [DONE]",
          sorted((f["choices"][0]["index"], f["choices"][0]["finish_reason"]) for f in fin) == [(0, "abort"), (1, "abort")]
          and "usage" in fin[-1] and st.done and not st.errors(),
          f"{[(f['choices'][0]['index'], f['choices'][0]['finish_reason']) for f in fin]} done {st.done}")
    try:
        code = proc.wait(10)
    except subprocess.TimeoutExpired:
        code = None
    check("n: shutdown: the process exits 0", code == 0, f"exit {code}, {time.time() - t_sig:.2f} s after SIGTERM")


def run_clamp(base, _proc):
    """Issue #46: prompt + max_tokens > --max-len clamps when room >= 64,
    refuses with context_length_exceeded when room < 64 or prompt fills context."""
    _, tok = call(base, "/tokenize", {"prompt": "a"})
    max_len = tok["max_model_len"]
    # 1. room >= 64: clamp to room, return 200 with finish_reason "length"
    room = 72
    s, r = call(base, "/v1/completions", {"prompt": [65] * (max_len - room), "max_tokens": 200, **FORCE_A})
    check("clamp: completions with prompt + max_tokens > max_len and room >= 64 returns 200, room tokens, finish length",
          s == 200 and r["usage"]["completion_tokens"] == room and r["choices"][0]["finish_reason"] == "length",
          f"{s} {r if s != 200 else (r['usage'], r['choices'][0]['finish_reason'])}")
    # Same on /v1/chat/completions (byte-level tiny tokenizer: 1 ASCII byte = 1 token)
    _, base_chat = call(base, "/tokenize", {"messages": user("")})
    pad = max_len - room - base_chat["count"]
    s, r = call(base, "/v1/chat/completions", {"messages": user("a" * pad), "max_tokens": 200, **FORCE_A})
    check("clamp: chat with prompt + max_tokens > max_len and room >= 64 returns 200, room tokens, finish length",
          s == 200 and r["usage"]["completion_tokens"] == room and r["choices"][0]["finish_reason"] == "length",
          f"{s} {r if s != 200 else (r['usage'], r['choices'][0]['finish_reason'])}")
    # 2. room < 64 and over-budget: 400 with context_length_exceeded
    s, _, r = raw(base, "POST", "/v1/completions", {"prompt": [65] * (max_len - 32), "max_tokens": 200})
    check("clamp: room < 64 with over-budget max_tokens returns 400 context_length_exceeded",
          s == 400 and isinstance(r, dict) and r["error"]["code"] == "context_length_exceeded"
          and "exceeds the context window" in r["error"]["message"], f"{s} {r}")
    # Anthropic /v1/messages strips code; message itself must remain classifiable
    pad_small = max_len - 32 - base_chat["count"]
    s, _, r = anth(base, "/v1/messages", {"messages": user("a" * pad_small), "max_tokens": 200})
    check("clamp: /v1/messages refusal carries an overflow phrase in error.message",
          s == 400 and anth_error(r, "invalid_request_error")
          and "exceeds the context window" in r["error"]["message"], f"{s} {r}")
    # 3. room < 64 but asked <= room: fits, returns 200
    s, r = call(base, "/v1/completions", {"prompt": [65] * (max_len - 32), "max_tokens": 4, **FORCE_A})
    check("clamp: room < 64 with max_tokens <= room still succeeds",
          s == 200 and r["usage"]["completion_tokens"] == 4, f"{s} {r}")
    # 4. prompt fills context: 400 with existing message + context_length_exceeded
    s, _, r = raw(base, "POST", "/v1/completions", {"prompt": [65] * max_len, "max_tokens": 1})
    check("clamp: prompt filling context returns 400 with context_length_exceeded and overflow phrase",
          s == 400 and isinstance(r, dict) and r["error"]["code"] == "context_length_exceeded"
          and "fills this server's context" in r["error"]["message"]
          and "exceeds the context window" in r["error"]["message"], f"{s} {r}")


if __name__ == "__main__":
    sys.exit(main())
