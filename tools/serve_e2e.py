#!/usr/bin/env python3
"""The OpenAI surface end to end, against the real checkpoint.

    tools/gpu tools/serve_e2e.py [--model models/qwen4-35b-a3b] [--port 8098]

Starts `tenyak-serve` (API key, local media under refdata/video), then drives
it the way local-model clients do and asserts on every answer.  Each feature
is checked both ways where it can be: the thing working, and the
neighbouring request that must come out differently (or be refused).
Standard library only.
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KEY = "e2e-key"
VIDEO = os.path.join(ROOT, "refdata/video/testsrc2-640x360-24fps-5s.mp4")
FAILS = []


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
        chunks = [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen4-35b-a3b")
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--server", default="./target/release/tenyak-serve")
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    os.makedirs("tmp/logs", exist_ok=True)
    log = open("tmp/logs/serve-e2e-stderr.log", "w")
    srv = subprocess.Popen(
        [args.server, "--model", args.model, "--listen", f"127.0.0.1:{args.port}", "--max-len", "16384",
         "--api-key", KEY, "--allowed-local-media-path", os.path.join(ROOT, "refdata/video"), "--no-remote-media"],
        stdout=log, stderr=subprocess.STDOUT)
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
        run(base)
    finally:
        srv.terminate()
        srv.wait(30)
    print(f"serve_e2e: {'PASS' if not FAILS else 'FAIL: ' + ', '.join(FAILS)}")
    return 1 if FAILS else 0


def run(base):
    # ---- auth -------------------------------------------------------------
    s, _ = call(base, "/v1/models", key=None)
    check("no API key is 401", s == 401, str(s))
    s, _ = call(base, "/v1/models", key="wrong")
    check("a wrong API key is 401", s == 401, str(s))
    s, m = call(base, "/v1/models")
    check("/v1/models with the key", s == 200 and m["data"][0].get("max_model_len") == 16384, json.dumps(m)[:200])

    # ---- thinking ---------------------------------------------------------
    q = user("What is 17 * 23? Answer with just the number.")
    s, r = call(base, "/v1/chat/completions", {"messages": q, "max_tokens": 2048, "temperature": 0})
    msg = r["choices"][0]["message"] if s == 200 else {}
    check("thinking on by default: reasoning_content, then the answer",
          s == 200 and len(msg.get("reasoning_content") or "") > 0 and "391" in (msg.get("content") or ""),
          f"{s} content={msg.get('content')!r} reasoning={len(msg.get('reasoning_content') or '')} chars")

    for how, extra in [("chat_template_kwargs.enable_thinking=false", {"chat_template_kwargs": {"enable_thinking": False}}),
                       ("reasoning_effort=none", {"reasoning_effort": "none"}),
                       ("chat_template_kwargs.reasoning_effort=off", {"chat_template_kwargs": {"reasoning_effort": "off"}})]:
        s, ch = call(base, "/v1/chat/completions",
                     {"messages": q, "max_tokens": 64, "temperature": 0, "stream": True, **extra}, stream=True)
        content, reasoning = (joined(ch, "content"), joined(ch, "reasoning_content")) if s == 200 else ("", "x")
        check(f"thinking off ({how}), streamed: answer in content, no reasoning",
              s == 200 and "391" in content and reasoning == "", f"content={content!r} reasoning={reasoning!r}")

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
    base_req = {"messages": poem, "max_tokens": 40, "chat_template_kwargs": {"enable_thinking": False}}
    outs = {}
    for name, p in [("seed 7 a", {"seed": 7}), ("seed 7 b", {"seed": 7}), ("seed 8", {"seed": 8}),
                    ("min_p", {"seed": 7, "min_p": 0.1, "top_k": -1, "top_p": 1.0}),
                    ("min_p again", {"seed": 7, "min_p": 0.1, "top_k": -1, "top_p": 1.0}),
                    ("penalties", {"seed": 7, "presence_penalty": 1.5, "repetition_penalty": 1.1,
                                   "frequency_penalty": 0.5, "temperature": 0.7, "top_p": 0.8, "top_k": 20}),
                    ("llama.cpp names", {"seed": 7, "repeat_penalty": 1.1})]:
        s, r = call(base, "/v1/chat/completions", {**base_req, **p})
        outs[name] = r["choices"][0]["message"]["content"] if s == 200 else None
        check(f"sampling: {name}", s == 200, repr(outs[name])[:100])
    check("the same seed gives the same text", outs["seed 7 a"] == outs["seed 7 b"] is not None)
    check("another seed gives other text", outs["seed 7 a"] != outs["seed 8"])
    check("min_p with a seed is reproducible", outs["min_p"] == outs["min_p again"] is not None)

    s, r = call(base, "/v1/chat/completions", {**base_req, "temperature": 0, "min_tokens": 30, "max_tokens": 30,
                                               "messages": user("Reply with only the word OK.")})
    check("min_tokens holds the end-of-turn back",
          s == 200 and r["usage"]["completion_tokens"] == 30, json.dumps(r.get("usage")))
    s, r = call(base, "/v1/chat/completions", {**base_req, "temperature": 0, "messages": user("Reply with only the word OK.")})
    check("... and without it the reply is short", s == 200 and r["usage"]["completion_tokens"] < 30,
          json.dumps(r.get("usage")))

    for name, body in [("min_p out of range", {"min_p": 2}), ("top_k -2", {"top_k": -2}),
                       ("unknown reasoning effort", {"reasoning_effort": "extreme"}),
                       ("enable_thinking false + effort high", {"enable_thinking": False, "reasoning_effort": "high"}),
                       ("response_format json_object", {"response_format": {"type": "json_object"}}),
                       ("logprobs true", {"logprobs": True}), ("ignore_eos", {"ignore_eos": True}),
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
                                               "max_tokens": 1024, "chat_template_kwargs": {"enable_thinking": False}})
    check("tool_choice none: no tool call", s == 200 and not r["choices"][0]["message"].get("tool_calls"))

    # ---- video ------------------------------------------------------------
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

    s, h = call(base, "/health", key=None)
    check("health after everything", s == 200 and h.get("failed_requests") == 0, json.dumps(h))


if __name__ == "__main__":
    sys.exit(main())
