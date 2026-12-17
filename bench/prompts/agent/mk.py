#!/usr/bin/env python3
"""Generate the agent-turn chat prompts in bench/prompts/ (std-lib only).

    python3 bench/prompts/agent/mk.py            # writes bench/prompts/{agent,ctx8k}-*.json
    ./target/release/tenyak-tokenize chat --model-dir models/qwen4-35b-a3b \
        --chat bench/prompts/agent-edit.json --ids-only | tr ' ' '\\n' > bench/prompts/agent-edit.ids
    # (bench/prompts/agent/ids.sh does that for every prompt)

Each prompt is the history of a coding agent just before its next assistant
turn: a system prompt, a tool list, an earlier read_file call with its result
(files from this repo, in src/) and the user's request.  What the model emits
next is a tool call that quotes the file (the copy prompts), a plan (agent-plan),
prose (agent-final) or new code (agent-fresh).  The ctx8k-{a..d} prompts are
the long-context set: one read_file result of about 8k tokens (frozen copies of
repo docs in src/ctx-*.txt, with chat control tokens broken up) and a request
for a prose walk through it, so the output is neither a raw-text continuation
nor a repetition of the file.  See docs/bench/README.md.
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent
SRC = HERE / "src"


def fn(name, desc, props, required):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required}}}


S = {"type": "string"}
READ = fn("read_file", "Read a file from the workspace and return its content.", {"path": S}, ["path"])
LIST = fn("list_dir", "List the entries of a directory.", {"path": S}, ["path"])
GREP = fn("grep", "Search the workspace for a regular expression; returns file:line matches.",
          {"pattern": S, "path": S}, ["pattern"])
REPLACE = fn("str_replace", "Replace exactly one occurrence of old_str with new_str in a file. "
             "old_str must match the file byte for byte, including indentation.",
             {"path": S, "old_str": S, "new_str": S}, ["path", "old_str", "new_str"])
WRITE = fn("write_file", "Write the whole content of a file, replacing it if it exists.",
           {"path": S, "content": S}, ["path", "content"])
PATCH = fn("apply_patch", "Apply a unified diff (as produced by `diff -u`, with ---/+++ headers and @@ hunks) "
           "to the workspace.", {"patch": S}, ["patch"])
TESTS = fn("run_tests", "Run the test suite or a single test command and return its output.",
           {"command": S}, ["command"])
SHELL = fn("run_command", "Run a shell command in the workspace and return stdout, stderr and the exit code.",
           {"command": S}, ["command"])
CREATE = fn("create_dir", "Create a directory (and its parents).", {"path": S}, ["path"])
DELETE = fn("remove_file", "Remove a file from the workspace.", {"path": S}, ["path"])

SYSTEM = """You are a coding agent working inside a software repository. You can read and edit files and run commands through the tools you are given.

Guidelines:
- Look at a file before you change it. Do not guess at its content.
- Make the smallest change that fully solves the task. Keep the existing style, naming and comments.
- When you edit, quote the surrounding code exactly; edits that do not match the file are rejected.
- Call one tool at a time and wait for its result before the next step.
- When the task is done, answer with a short summary of what you changed. Do not paste the code again."""

SYSTEM_LONG = SYSTEM + """
- Prefer the standard library. Add a dependency only when the task asks for it.
- Every public function gets a docstring with its arguments and return value, and a type hint on each parameter.
- New modules come with tests next to them (tests/test_<module>.py, pytest style); run them before you finish.
- Never write to files outside the repository. Never run commands that need network access."""


def call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": name, "arguments": args}}]}


def thought(text, *calls):
    m = call(*calls[0][:1], **calls[0][1])
    m["reasoning_content"] = text
    return m


def src(name):
    return (SRC / name).read_text()


def dump_as(fname, req):
    (OUT / f"{fname}.json").write_text(json.dumps(req, indent=1) + "\n")


def dump(name, req):
    dump_as(f"agent-{name}", req)


FLOOR = src("floor.py")
MARG = src("marg.py")
HC = src("hc.rs.txt")

# --- agent-plan: no file in context; a diagnosis that needs thinking before the first call ---
dump("plan", {"messages": [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "A colleague says `python3 tools/prof/floor.py models/qwen4-35b-a3b --ctx 131072 524288` "
     "prints a DRAM context floor for 524288 that is not much larger than the one for 131072, and that "
     "the 8-row speculative verify floor they computed by hand (weights once, KV and indexer reads per "
     "row) disagrees with what the script says for one row. I do not have the file in front of me. "
     "Think about what in a bytes-per-token floor could cause both symptoms (a clamp on the selected "
     "positions, a per-group term, rows sharing one weight read), say which you suspect most and why, "
     "and then read the file to check it."},
], "tools": [READ, LIST, GREP, REPLACE, WRITE, TESTS], "reasoning_effort": "high"})

# --- agent-short: one question, one lookup ----------------------------------
dump("short", {"messages": [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "What is the default draft length (`TENYAK_SPEC_K`) in this repository, "
     "and which file sets it? Find out before you answer."},
], "tools": [READ, LIST, GREP, TESTS], "reasoning_effort": "high"})

# --- agent-edit: python source, rename + feature, str_replace edits ---------
HIST_FLOOR = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "In tools/prof/floor.py, rename the helper `ms` to `to_ms` everywhere it is "
     "used, and give `line` a `unit` keyword (default \"ms\") so that it can print microseconds when "
     "`unit=\"us\"`. Nothing else in the repository imports this script, so there is nothing to search "
     "for: make the edits now, with str_replace, one per call site."},
    thought("I should read the file first.", ("read_file", {"path": "tools/prof/floor.py"})),
    {"role": "tool", "content": FLOOR},
]
EDIT_TOOLS = [READ, LIST, GREP, REPLACE, WRITE, TESTS]
dump("edit", {"messages": HIST_FLOOR, "tools": EDIT_TOOLS})

# --- agent-edit-nothink: the gate-sized variant (tool call in the first 256 tokens) ---
dump("edit-nothink", {"messages": HIST_FLOOR[:1] + [
    {"role": "user", "content": "In tools/prof/floor.py, rename the helper `ms` to `to_ms` in its "
     "definition and in `line`. Use str_replace edits, one per call site."}] + HIST_FLOOR[2:],
    "tools": EDIT_TOOLS, "enable_thinking": False})

# --- agent-edit-rs: the same, for a Rust file -------------------------------
dump("edit-rs", {"messages": [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "In crates/tenyak-engine/src/hc.rs rename `small` to `decode_sized` (it is "
     "used inside `post` and `hyper_connection`) and make the default of `TENYAK_HC_SMALL_MAX_T` 8 "
     "instead of 16, updating its doc comment. The other callers are already updated, so there is "
     "nothing to search for: make the edits now, with str_replace."},
    thought("I should read the file first.", ("read_file", {"path": "crates/tenyak-engine/src/hc.rs"})),
    {"role": "tool", "content": HC},
], "tools": EDIT_TOOLS})

# --- agent-write: whole-file rewrite of a short script ----------------------
dump("write", {"messages": [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "Rewrite tools/prof/marg.py so that the work is split into small functions "
     "(`load_steps`, `charge`, `report`), the script takes `--top N` and `--steps N` through argparse "
     "instead of positional arguments, and the numbers are also written as JSON when `--json PATH` is "
     "given. Use write_file with the complete new file."},
    thought("I should read the file first.", ("read_file", {"path": "tools/prof/marg.py"})),
    {"role": "tool", "content": MARG},
], "tools": EDIT_TOOLS})

# --- agent-diff: the same edit as agent-edit, but the tool takes a unified diff ---
dump("diff", {"messages": [
    HIST_FLOOR[0],
    {"role": "user", "content": "In tools/prof/floor.py, rename the helper `ms` to `to_ms` everywhere it is "
     "used, and give `line` a `unit` keyword (default \"ms\") so that it can print microseconds when "
     "`unit=\"us\"`. Nothing else in the repository imports this script, so there is nothing to search "
     "for: make the change now with one apply_patch call holding a unified diff."},
    HIST_FLOOR[2], HIST_FLOOR[3],
], "tools": [READ, LIST, GREP, PATCH, TESTS], "reasoning_effort": "low"})

# --- agent-final: the edits went through and the check passed; the model summarises ---
FINAL_ASK = ("In tools/prof/floor.py, rename the helper `ms` to `to_ms` everywhere it is used, and give "
             "`line` a `unit` keyword (default \"ms\") so that it can print microseconds when `unit=\"us\"`. "
             "Use str_replace edits, one per call site, then check the file still compiles with "
             "`python3 -m py_compile tools/prof/floor.py`. When that passes you are done: answer with a "
             "short summary.")
dump("final", {"messages": [
    HIST_FLOOR[0],
    {"role": "user", "content": FINAL_ASK},
    thought("I should read the file first.", ("read_file", {"path": "tools/prof/floor.py"})),
    {"role": "tool", "content": FLOOR},
    thought("The helper `ms` is defined once and used in `line`. I will rename both.",
            ("str_replace", {"path": "tools/prof/floor.py",
                             "old_str": "def ms(b, bw):\n    return b / 1e9 / bw * 1e3",
                             "new_str": "def to_ms(b, bw):\n    return b / 1e9 / bw * 1e3"})),
    {"role": "tool", "content": "OK: replaced 1 occurrence in tools/prof/floor.py"},
    thought("Now the call inside `line`, with the new unit keyword.",
            ("str_replace", {"path": "tools/prof/floor.py",
                             "old_str": "def line(label, b, bw, note=\"\"):\n"
                                        "    print(f\"  {label:<46} {b / 1e6:10.1f} MB {ms(b, bw):8.2f} ms  {note}\")",
                             "new_str": "def line(label, b, bw, note=\"\", unit=\"ms\"):\n"
                                        "    t = to_ms(b, bw) * (1e3 if unit == \"us\" else 1.0)\n"
                                        "    print(f\"  {label:<46} {b / 1e6:10.1f} MB {t:8.2f} {unit}  {note}\")"})),
    {"role": "tool", "content": "OK: replaced 1 occurrence in tools/prof/floor.py"},
    thought("Both edits are in. Compile-check the file as asked.",
            ("run_tests", {"command": "python3 -m py_compile tools/prof/floor.py"})),
    {"role": "tool", "content": "exit code 0 (no output)"},
], "tools": EDIT_TOOLS})

# --- agent-fresh: a new module from a spec, long tool list, nothing to copy ---
dump("fresh", {"messages": [
    {"role": "system", "content": SYSTEM_LONG},
    {"role": "user", "content": "Create `ratelimit.py`: a token-bucket rate limiter with a monotonic clock "
     "that can be replaced in tests. `TokenBucket(rate, burst, clock=time.monotonic)` has `try_acquire(n=1)` "
     "(returns bool, never blocks), `acquire(n=1, timeout=None)` (blocks with a condition variable until "
     "the tokens are there or the timeout passes, returns bool) and `available()`; it is thread-safe. "
     "Add `KeyedLimiter`, which keeps one bucket per key (LRU-evicted past `max_keys`) and exposes "
     "`try_acquire(key, n=1)`. Write it with write_file."},
], "tools": [READ, LIST, GREP, REPLACE, WRITE, PATCH, TESTS, SHELL, CREATE, DELETE], "reasoning_effort": "low"})

# --- ctx8k-{a..d}: about 8k tokens of one document, then prose about it ------
for name, path, frozen in (("a", "docs/DESIGN.md", "ctx-design.md.txt"),
                           ("b", "docs/DEVELOPING.md", "ctx-developing.md.txt"),
                           ("c", "crates/tenyak-serve/README.md", "ctx-serve.md.txt"),
                           ("d", "docs/bench/qwen4-35b-a3b.md", "ctx-bench.md.txt")):
    dump_as(f"ctx8k-{name}", {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Read {path} and explain what this file covers, section by section."},
        thought("I should read the file first.", ("read_file", {"path": path})),
        {"role": "tool", "content": src(frozen)},
    ], "tools": [READ, LIST, GREP], "reasoning_effort": "high"})
