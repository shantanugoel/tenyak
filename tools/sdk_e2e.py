#!/usr/bin/env python3
"""/v1/messages and /v1/responses through the official `anthropic` and
`openai` Python SDKs, against the real checkpoint.

    tools/gpu tools/sdk_e2e.py [--model models/qwen4-35b-a3b] [--port 8097]
    tools/sdk_e2e.py --base http://127.0.0.1:8099 --key KEY   # a server already running

Run with any python3: the SDKs live in tmp/sdk-venv (created with pip on
first use; PyPI must be reachable then), and the script re-runs itself
there.  Starts `tenyak-serve` (unless --base), then round-trips text,
images (base64 and URL, the URL from a local HTTP server), thinking
(on and off) and tools (a call, its result, the answer; forced with
`any` / `required` / a named tool), each streamed and not, plus
count_tokens, stop sequences, structured output and `previous_response_id`.
Every request goes through the SDK's own parsing (and, streamed, its event
accumulator), which is the point: a shape the SDK rejects fails here.
"""

import argparse
import base64
import http.server
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
import zlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VENV = os.path.join(ROOT, "tmp/sdk-venv")
KEY = "sdk-e2e-key"
FAILS = []


def ensure_venv():
    try:
        import anthropic  # noqa: F401
        import openai  # noqa: F401
        return
    except ImportError:
        pass
    py = os.path.join(VENV, "bin/python")
    # (the venv's python is a symlink to the system one: compare prefixes)
    if os.path.realpath(sys.prefix) == os.path.realpath(VENV):
        sys.exit("tmp/sdk-venv has no anthropic / openai; pip install them there")
    if not os.path.exists(py):
        subprocess.check_call([sys.executable, "-m", "venv", VENV])
        subprocess.check_call([py, "-m", "pip", "install", "-q", "anthropic", "openai"])
    os.execv(py, [py] + sys.argv)


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)
    if not ok:
        FAILS.append(name)


def png(rgb, size=64):
    """A solid-colour PNG, written without any imaging library."""
    row = b"\x00" + bytes(rgb) * size
    raw = row * size

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


RED, BLUE = png((220, 20, 20)), png((20, 40, 220))


def serve_png():
    """A local HTTP server with /blue.png, for an image given by URL."""
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(BLUE)))
            self.end_headers()
            self.wfile.write(BLUE)

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}/blue.png"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    ensure_venv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen4-35b-a3b")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--server", default="./target/release/tenyak-serve")
    ap.add_argument("--base", default=None, help="a server already running (then --key is its API key)")
    ap.add_argument("--key", default=KEY)
    args = ap.parse_args()
    srv = None
    if args.base:
        base = args.base.rstrip("/")
    else:
        port = args.port or free_port()
        base = f"http://127.0.0.1:{port}"
        os.makedirs(os.path.join(ROOT, "tmp/logs"), exist_ok=True)
        log = open(os.path.join(ROOT, "tmp/logs/sdk-e2e-stderr.log"), "w")
        srv = subprocess.Popen([args.server, "--model", args.model, "--listen", f"127.0.0.1:{port}", "--max-len", "32768",
                                "--api-key", args.key], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    import urllib.request
    t0 = time.time()
    while True:
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:
            pass
        if (srv and srv.poll() is not None) or time.time() - t0 > 900:
            print("the server did not come up; see tmp/logs/sdk-e2e-stderr.log")
            return 1
        time.sleep(1)
    print(f"server up in {time.time() - t0:.0f}s")
    try:
        import anthropic
        import openai
        print(f"anthropic {anthropic.__version__}, openai {openai.__version__}")
        url = serve_png()
        run_anthropic(anthropic.Anthropic(base_url=base, api_key=args.key, max_retries=0, timeout=600), url)
        run_openai(openai.OpenAI(base_url=base + "/v1", api_key=args.key, max_retries=0, timeout=600), url)
    finally:
        if srv:
            srv.terminate()
            srv.wait(60)
    print(f"sdk_e2e: {'PASS' if not FAILS else 'FAIL: ' + ', '.join(FAILS)}")
    return 1 if FAILS else 0


# ---------------------------------------------------------------- Anthropic

WEATHER = {
    "name": "get_weather",
    "description": "Current weather for a city.",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}},
                     "required": ["city"]},
}
OFF = {"type": "disabled"}
LOW = {"type": "enabled", "budget_tokens": 1024}  # -> effort low


def a_text(m):
    return "".join(b.text for b in m.content if b.type == "text")


KINDS = []


def a_create(client, stream, **kw):
    """One request, non-streamed or through the SDK's stream helper (its
    accumulator builds the message from the events).  Records the event
    types the helper yielded in KINDS."""
    KINDS.clear()
    if not stream:
        return client.messages.create(**kw)
    with client.messages.stream(**kw) as s:
        KINDS.extend(e.type for e in s)
        return s.get_final_message()


def run_anthropic(client, url):
    model = "claude-sonnet-4-5"  # any name is accepted
    for stream in (False, True):
        tag = "anthropic " + ("stream" if stream else "create")
        # ---- text, thinking off
        m = a_create(client, stream, model=model, max_tokens=64, thinking=OFF, system="Answer in one word.",
                     messages=[{"role": "user", "content": "What is the capital of France?"}])
        check(f"{tag}: text, thinking off: one text block, end_turn",
              "paris" in a_text(m).lower() and [b.type for b in m.content] == ["text"] and m.stop_reason == "end_turn"
              and m.usage.input_tokens > 0 and m.usage.output_tokens > 0, f"{a_text(m)!r} {m.stop_reason} {m.usage}")
        # ---- thinking on
        m = a_create(client, stream, model=model, max_tokens=4096, thinking=LOW,
                     messages=[{"role": "user", "content": "What is 17 * 23? Give just the number."}])
        kinds = [b.type for b in m.content]
        think = "".join(b.thinking for b in m.content if b.type == "thinking")
        check(f"{tag}: thinking: a thinking block then a text block",
              kinds == ["thinking", "text"] and len(think) > 0 and "391" in a_text(m) and m.content[0].signature == "",
              f"{kinds} thinking {len(think)} chars, text {a_text(m)!r}")
        if stream:
            check(f"{tag}: the SDK saw thinking and text deltas, signature_delta, message_stop",
                  {"thinking", "text", "signature", "message_stop", "content_block_stop"} <= set(KINDS), str(sorted(set(KINDS))))
        # ---- images: base64 and URL
        b64 = base64.b64encode(RED).decode()
        m = a_create(client, stream, model=model, max_tokens=32, thinking=OFF, messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
            {"type": "image", "source": {"type": "url", "url": url}},
            {"type": "text", "text": "Name the colour of the first image, then of the second, as two lowercase words."}]}])
        t = a_text(m).lower()
        check(f"{tag}: two images (base64 and URL)", "red" in t and "blue" in t and t.index("red") < t.index("blue"), repr(t))
        # ---- tools: call, result, answer
        q = [{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}]
        m = a_create(client, stream, model=model, max_tokens=2048, thinking=LOW, tools=[WEATHER], messages=q)
        uses = [b for b in m.content if b.type == "tool_use"]
        check(f"{tag}: tools: the model calls get_weather(city=Paris), stop_reason tool_use",
              m.stop_reason == "tool_use" and len(uses) >= 1 and uses[0].name == "get_weather"
              and "paris" in str(uses[0].input.get("city", "")).lower() and uses[0].id.startswith("toolu_"),
              f"{m.stop_reason} {[(u.name, u.input) for u in uses]}")
        if uses:
            turn2 = q + [{"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in m.content]},
                         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": u.id,
                                                       "content": "17 degrees Celsius, light rain"} for u in uses]}]
            m2 = a_create(client, stream, model=model, max_tokens=2048, thinking=LOW, tools=[WEATHER], messages=turn2)
            check(f"{tag}: tools: the tool result comes back as the answer; the next turn reads the cache",
                  m2.stop_reason == "end_turn" and "17" in a_text(m2) and (m2.usage.cache_read_input_tokens or 0) > 0,
                  f"{a_text(m2)[:200]!r} usage {m2.usage}")
        # ---- tool_choice any / tool
        for choice in ({"type": "any"}, {"type": "tool", "name": "get_weather"}):
            m = a_create(client, stream, model=model, max_tokens=512, thinking=OFF, tools=[WEATHER], tool_choice=choice,
                         messages=[{"role": "user", "content": "Say hello."}])
            uses = [b for b in m.content if b.type == "tool_use"]
            check(f"{tag}: tool_choice {choice['type']}: a call even for 'Say hello.'",
                  m.stop_reason == "tool_use" and len(uses) >= 1 and uses[0].name == "get_weather"
                  and isinstance(uses[0].input.get("city"), str), f"{m.stop_reason} {[(u.name, u.input) for u in uses]}")
        # ---- stop sequences
        m = a_create(client, stream, model=model, max_tokens=64, thinking=OFF, stop_sequences=["5"],
                     messages=[{"role": "user", "content": "Count from 1 to 10, separated by spaces."}])
        check(f"{tag}: stop_sequences", m.stop_reason == "stop_sequence" and m.stop_sequence == "5" and "5" not in a_text(m)
              and "4" in a_text(m), f"{a_text(m)!r} {m.stop_reason} {m.stop_sequence}")
    n = client.messages.count_tokens(model=model, tools=[WEATHER],
                                     messages=[{"role": "user", "content": "What's the weather in Paris?"}])
    m = client.messages.create(model=model, max_tokens=1, tools=[WEATHER], thinking={"type": "adaptive"},
                               messages=[{"role": "user", "content": "What's the weather in Paris?"}])
    check("anthropic: count_tokens = input_tokens + cache_read_input_tokens of the same request",
          n.input_tokens == m.usage.input_tokens + (m.usage.cache_read_input_tokens or 0) and m.stop_reason == "max_tokens",
          f"{n.input_tokens} vs {m.usage}")
    # the raw event sequence, as the SDK parses it
    kinds = [e.type for e in client.messages.create(model=model, max_tokens=16, thinking=OFF, stream=True,
                                                    messages=[{"role": "user", "content": "Hi"}])]
    check("anthropic raw stream: message_start ... message_delta, message_stop",
          kinds[0] == "message_start" and kinds[-2:] == ["message_delta", "message_stop"]
          and "content_block_start" in kinds and "content_block_delta" in kinds, " ".join(kinds)[:200])
    try:
        client.messages.create(model=model, max_tokens=10, messages=[{"role": "user", "content": [
            {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "x"}}]}])
        check("anthropic: a refusal raises BadRequestError with Anthropic's error type", False, "no error")
    except Exception as e:
        check("anthropic: a refusal raises BadRequestError with Anthropic's error type",
              type(e).__name__ == "BadRequestError" and getattr(e, "body", {}).get("error", {}).get("type") == "invalid_request_error",
              f"{type(e).__name__}: {e}"[:200])


# ---------------------------------------------------------------- OpenAI Responses

FN = {"type": "function", "name": "get_weather", "description": "Current weather for a city.",
      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}


def o_create(client, stream, **kw):
    KINDS.clear()
    if not stream:
        return client.responses.create(**kw)
    with client.responses.stream(**kw) as s:
        KINDS.extend(e.type for e in s)
        return s.get_final_response()


def run_openai(client, url):
    model = "gpt-whatever"
    for stream in (False, True):
        tag = "openai responses " + ("stream" if stream else "create")
        r = o_create(client, stream, model=model, instructions="Answer in one word.", input="What is the capital of France?",
                     reasoning={"effort": "none"}, max_output_tokens=64)
        check(f"{tag}: text, reasoning none: one message item", "paris" in r.output_text.lower()
              and [o.type for o in r.output] == ["message"] and r.status == "completed" and r.usage.input_tokens > 0,
              f"{r.output_text!r} {[o.type for o in r.output]} {r.status}")
        r = o_create(client, stream, model=model, input="What is 17 * 23? Give just the number.",
                     reasoning={"effort": "low"}, max_output_tokens=4096)
        kinds = [o.type for o in r.output]
        rs = [o for o in r.output if o.type == "reasoning"]
        check(f"{tag}: reasoning: a reasoning item (reasoning_text content) then the message",
              kinds == ["reasoning", "message"] and rs[0].content and len(rs[0].content[0].text) > 0 and "391" in r.output_text
              and r.usage.output_tokens_details.reasoning_tokens > 0, f"{kinds} {r.output_text!r} {r.usage}")
        if stream:
            check(f"{tag}: the SDK saw reasoning_text and output_text deltas, response.completed",
                  {"response.reasoning_text.delta", "response.output_text.delta", "response.completed"} <= set(KINDS),
                  str(sorted(set(KINDS))))
        r = o_create(client, stream, model=model, input="What is 17 * 23? Give just the number.",
                     reasoning={"effort": "low", "summary": "auto"}, max_output_tokens=4096)
        rs = [o for o in r.output if o.type == "reasoning"]
        check(f"{tag}: reasoning.summary auto: the reasoning comes as the summary too",
              rs and rs[0].summary and len(rs[0].summary[0].text) > 0 and "391" in r.output_text
              and (not stream or "response.reasoning_summary_text.delta" in KINDS), f"{r.output_text!r}")
        # ---- images
        b64 = base64.b64encode(RED).decode()
        r = o_create(client, stream, model=model, reasoning={"effort": "none"}, max_output_tokens=32, input=[
            {"role": "user", "content": [
                {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"},
                {"type": "input_image", "image_url": url},
                {"type": "input_text", "text": "Name the colour of the first image, then of the second, as two lowercase words."}]}])
        t = r.output_text.lower()
        check(f"{tag}: two images (data URL and URL)", "red" in t and "blue" in t and t.index("red") < t.index("blue"), repr(t))
        # ---- tools: call, output, answer (stateless: the items are sent back)
        q = [{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}]
        r = o_create(client, stream, model=model, input=q, tools=[FN], reasoning={"effort": "low"}, max_output_tokens=2048)
        calls = [o for o in r.output if o.type == "function_call"]
        check(f"{tag}: tools: a function_call get_weather(city=Paris)",
              len(calls) >= 1 and calls[0].name == "get_weather" and "paris" in json.loads(calls[0].arguments).get("city", "").lower(),
              f"{[(c.name, c.arguments) for c in calls]}")
        if calls:
            inp = q + [o.model_dump(exclude_none=True) for o in r.output] + [
                {"type": "function_call_output", "call_id": c.call_id, "output": "17 degrees Celsius, light rain"} for c in calls]
            r2 = o_create(client, stream, model=model, input=inp, tools=[FN], reasoning={"effort": "low"}, max_output_tokens=2048)
            check(f"{tag}: tools: the output comes back as the answer; the next turn reads the cache",
                  "17" in r2.output_text and r2.usage.input_tokens_details.cached_tokens > 0,
                  f"{r2.output_text[:200]!r} {r2.usage}")
            # the same through previous_response_id
            r3 = o_create(client, stream, model=model, previous_response_id=r.id, tools=[FN], reasoning={"effort": "low"},
                          max_output_tokens=2048, input=[{"type": "function_call_output", "call_id": c.call_id,
                                                          "output": "17 degrees Celsius, light rain"} for c in calls])
            check(f"{tag}: previous_response_id: the stored conversation continues", "17" in r3.output_text
                  and r3.usage.input_tokens == r2.usage.input_tokens, f"{r3.output_text[:200]!r} {r3.usage} vs {r2.usage}")
        for choice in ("required", {"type": "function", "name": "get_weather"}):
            r = o_create(client, stream, model=model, input="Say hello.", tools=[FN], tool_choice=choice,
                         reasoning={"effort": "none"}, max_output_tokens=512)
            calls = [o for o in r.output if o.type == "function_call"]
            check(f"{tag}: tool_choice {choice if isinstance(choice, str) else 'named'}: a call even for 'Say hello.'",
                  len(calls) >= 1 and calls[0].name == "get_weather", f"{[o.type for o in r.output]}")
    # ---- structured output through the SDK's parse helper
    try:
        from pydantic import BaseModel

        class City(BaseModel):
            name: str
            country: str
            population_millions: float
        r = client.responses.parse(model=model, input="The city of Paris: give its name, its country and its population in millions.", text_format=City, reasoning={"effort": "none"},
                                   max_output_tokens=256)
        p = r.output_parsed
        check("openai responses.parse: text_format (json_schema) parses into the model",
              p is not None and "paris" in p.name.lower() and "france" in p.country.lower(), repr(p))
    except Exception as e:
        check("openai responses.parse: text_format (json_schema) parses into the model", False, f"{type(e).__name__}: {e}"[:300])
    try:
        client.responses.create(model=model, input="x", previous_response_id="resp_nope")
        check("openai: an unknown previous_response_id raises BadRequestError", False, "no error")
    except Exception as e:
        check("openai: an unknown previous_response_id raises BadRequestError", type(e).__name__ == "BadRequestError", str(e)[:200])


if __name__ == "__main__":
    sys.exit(main())
