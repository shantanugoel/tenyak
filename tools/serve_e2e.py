#!/usr/bin/env python3
"""The OpenAI surface end to end, against the real checkpoint.

    tools/gpu tools/serve_e2e.py [--model models/qwen4-35b-a3b] [--port 8098]
    tools/gpu tools/serve_e2e.py --tiny     # timings, /metrics, a shared system prompt, grammar masks, logprobs; tiny MTP model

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
import json
import os
import re
import shutil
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


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--server", default="./target/release/tenyak-serve")
    ap.add_argument("--tiny", action="store_true", help="against tools/oracle/tiny-model-mtp: timings, /metrics, the grammar mask")
    args = ap.parse_args()
    port = args.port or (free_port() if args.tiny else 8098)
    base = f"http://127.0.0.1:{port}"
    os.makedirs("tmp/logs", exist_ok=True)
    log = open("tmp/logs/serve-e2e-stderr.log", "w")
    if args.tiny:
        cmd = [args.server, "--model", args.model or "tools/oracle/tiny-model-mtp", "--tokenizer", "refdata/tiny-tokenizer",
               "--no-vision", "--slots", "2", "--max-len", "512", "--row-budget", "32", "--prefill-chunk", "16",
               "--prefix-min-split", "96",
               "--max-max-tokens", "64", "--listen", f"127.0.0.1:{port}", "--api-key", KEY]
    else:
        cmd = [args.server, "--model", args.model or "models/qwen4-35b-a3b", "--listen", f"127.0.0.1:{port}",
               "--max-len", "16384", "--api-key", KEY, "--allowed-local-media-path", os.path.join(ROOT, "refdata/video"),
               "--no-remote-media"]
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
            run(base)
        run_metrics(base, args.tiny)
        run_shared_system(base, args.tiny)
        # after the metrics checks, which want histograms with empty buckets
        run_structured(base, args.tiny)
        run_logprobs(base, args.tiny)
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


def run_structured(base, tiny):
    if tiny:
        return run_structured_tiny(base)
    print(f"structured outputs: validating with {'jsonschema' if _jsonschema else 'the built-in validator'}")
    # ---- the schema suite, thinking off and on ----------------------------------
    for name, schema in SCHEMAS.items():
        for think in (False, True):
            extra = {"reasoning_effort": "low"} if think else {"chat_template_kwargs": {"enable_thinking": False}}
            s, r = call(base, "/v1/chat/completions", {
                "messages": user(PROMPTS[name] + " Answer in JSON."), "temperature": 0, "max_tokens": 4096,
                "response_format": json_schema_format(name, schema), **extra})
            m = r["choices"][0]["message"] if s == 200 else {}
            err = parses_and_validates(m.get("content"), schema) if s == 200 else str(r)[:200]
            reasoned = bool(m.get("reasoning_content"))
            check(f"json_schema {name}, thinking {'on' if think else 'off'}: the output parses and validates"
                  + (", after a reasoning block" if think else ""),
                  s == 200 and err is None and reasoned == think and r["choices"][0]["finish_reason"] == "stop",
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
    no_think = {"chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, "max_tokens": 400}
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
        extra = {"reasoning_effort": "low"} if think else {"chat_template_kwargs": {"enable_thinking": False}}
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
                                               "max_tokens": 1024, "chat_template_kwargs": {"enable_thinking": False}})
    check("CONTROL: the same greeting with tool_choice auto calls nothing",
          s == 200 and not r["choices"][0]["message"].get("tool_calls"), str(r)[:160])

    tq = user("What's the weather in Paris for the next three days?")
    s, r = call(base, "/v1/chat/completions", {
        "messages": tq, "tools": [weather, clock], "temperature": 0, "max_tokens": 2048,
        "tool_choice": {"type": "function", "function": {"name": "get_time"}},
        "chat_template_kwargs": {"enable_thinking": False}})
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
        "chat_template_kwargs": {"enable_thinking": False}})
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


def run_logprobs(base, tiny):
    no_think = {} if tiny else {"chat_template_kwargs": {"enable_thinking": False}}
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
def run_shared_system(base, tiny):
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
        body = {"max_tokens": 16, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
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
          and t.get("queue_ms", -1) >= 0 and t.get("ttft_ms", 0) >= t.get("prompt_ms", 0))
    # what llama-swap's applyTimings reads: input = prompt_n + cache_n, output
    # = predicted_n, the two rates
    check(f"timings: {what}", ok, json.dumps({"usage": usage, "timings": t})[:400])
    return t if ok else {}


def finish_chunks(ch):
    return [c for c in ch if c.get("choices") and c["choices"][0].get("finish_reason")]


def run_metrics(base, tiny):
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
            "vllm:prefix_cache_hits_total"] + [f"vllm:{h}_count" for h in (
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
    no_think = {} if tiny else {"chat_template_kwargs": {"enable_thinking": False}}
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
          len(fin) == 1 and "timings" in fin[0] and last.get("choices") == [] and last.get("usage") == fin[0].get("usage"),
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
    check("speculative drafts were counted" if not tiny else "draft proposals are consistent with draft tokens",
          (sd > 0 and 0 < nd <= sd) if not tiny else nd <= sd, f"{nd:g} proposals, {sd} draft tokens, {sa} accepted")
    idle = [(k, val(after, k)) for k in ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc")]
    check("idle: nothing running or waiting, no KV in use", all(v == 0 for _, v in idle), str(idle))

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


if __name__ == "__main__":
    sys.exit(main())
