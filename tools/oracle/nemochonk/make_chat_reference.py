#!/usr/bin/env python3
"""Generate the Mistral v15 chat and response fixture for tenyak-tokenizer.

Runs `mistral-common==2.0.0rc1` (the version in refdata/nemochonk/venv-tok,
with its OpenCV extra for the image chats) against the model's `tekken.json`:

    refdata/nemochonk/venv-tok/bin/python tools/oracle/nemochonk/make_chat_reference.py
    refdata/nemochonk/venv-tok/bin/python tools/oracle/nemochonk/make_chat_reference.py --full tmp/mistral_full_reference.json

Writes `crates/tenyak-tokenizer/tests/fixtures/mistral_chat_reference.json`
including `image_chats` (image-then-text, text-then-image reordering,
multi-image and row breaks).
"""

from __future__ import annotations

import argparse
import base64
import copy
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

ROOT = Path(__file__).resolve().parents[3]
TEKKEN = ROOT / "refdata" / "nemochonk" / "hf" / "tekken.json"
FIXTURE = ROOT / "crates" / "tenyak-tokenizer" / "tests" / "fixtures" / "mistral_chat_reference.json"

EFFORT_MAP = {
    "xhigh": "max",
    "max": "max",
    "high": "high",
    "medium": "high",
    "low": "low",
    "minimal": "low",
    "off": "low",
    "none": "low",
}


def effective_effort(reasoning_effort, enable_thinking):
    if reasoning_effort is not None:
        return EFFORT_MAP[reasoning_effort]
    if enable_thinking is False:
        return "low"
    return "high"


def prepare_messages(messages, preserve_thinking=True):
    """Mirror tenyak's shared normalization before the Mistral request."""
    out = copy.deepcopy(messages)
    seq = 0
    pending = []
    last_user = -1
    for i, m in enumerate(out):
        if m.get("role") == "user":
            last_user = i
    for i, m in enumerate(out):
        role = m.get("role")
        if role == "assistant":
            # tenyak moves the `reasoning` alias onto reasoning_content first.
            if "reasoning_content" not in m and "reasoning" in m:
                m["reasoning_content"] = m.pop("reasoning")
            if not preserve_thinking and i < last_user:
                m.pop("reasoning_content", None)
                m.pop("reasoning", None)
            calls = m.get("tool_calls") or []
            pending = []
            for tc in calls:
                if not isinstance(tc, dict):
                    continue
                cid = tc.get("id")
                if not cid or cid == "null":
                    cid = f"call{seq:05d}"
                    seq += 1
                    tc["id"] = cid
                pending.append(cid)
        elif role == "tool":
            cid = m.get("tool_call_id")
            if not cid or cid == "null":
                if pending:
                    m["tool_call_id"] = pending.pop(0)
                else:
                    m["tool_call_id"] = f"call{seq:05d}"
                    seq += 1
            elif cid in pending:
                pending.remove(cid)
        else:
            pending = []
    return out


def encode_chat(case, tok, tk):
    preserve = case.get("preserve_thinking")
    messages = prepare_messages(
        case["messages"], True if preserve is None else preserve
    )
    kwargs = {
        "messages": messages,
        "reasoning_effort": effective_effort(
            case.get("reasoning_effort"), case.get("enable_thinking")
        ),
    }
    if case.get("tools") is not None:
        kwargs["tools"] = case["tools"]
    req = ChatCompletionRequest.from_openai(**kwargs)
    tokenized = tok.encode_chat_completion(req)
    ids = list(tokenized.tokens)
    rendered = tk.decode(ids, SpecialTokenPolicy.KEEP)
    return ids, rendered


def encode_marked(text, tk, markers):
    ids = []
    remaining = text
    while remaining:
        best = None
        best_marker = None
        for marker in markers:
            idx = remaining.find(marker)
            if idx != -1 and (best is None or idx < best):
                best = idx
                best_marker = marker
        if best_marker is None:
            ids += tk.encode(remaining, bos=False, eos=False)
            break
        if best > 0:
            ids += tk.encode(remaining[:best], bos=False, eos=False)
        ids.append(markers[best_marker])
        remaining = remaining[best + len(best_marker) :]
    return ids


def response_case(name, text, expected, tk, markers, literal=False):
    if literal:
        ids = tk.encode(text, bos=False, eos=False)
    else:
        ids = encode_marked(text, tk, markers)
    assert tk.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP) == text
    out = {"name": name, "ids": ids}
    out.update(expected)
    return out


def fixture_chats():
    return [
        {
            "name": "simple_user",
            "messages": [{"role": "user", "content": "Hello, world!"}],
            "tools": None,
            "add_generation_prompt": True,
            "enable_thinking": None,
            "reasoning_effort": None,
            "preserve_thinking": None,
        },
        {
            "name": "system_user_low",
            "messages": [
                {"role": "system", "content": "You are concise."},
                {"role": "user", "content": "hi"},
            ],
            "tools": None,
            "add_generation_prompt": True,
            "enable_thinking": None,
            "reasoning_effort": "low",
            "preserve_thinking": None,
        },
        {
            "name": "multi_turn",
            "messages": [
                {"role": "system", "content": "You are a careful assistant."},
                {"role": "user", "content": "First question?"},
                {"role": "assistant", "content": "First answer."},
                {"role": "user", "content": "Second question?"},
            ],
            "tools": None,
            "add_generation_prompt": True,
            "enable_thinking": None,
            "reasoning_effort": "high",
            "preserve_thinking": None,
        },
        {
            "name": "reasoning_tool_call_and_result",
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "reasoning_content": "Need weather.",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "abc123XYZ",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": {"city": "Paris", "unit": "celsius"},
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "abc123XYZ",
                    "name": "get_weather",
                    "content": "sunny",
                },
                {"role": "user", "content": "thanks"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "add_generation_prompt": True,
            "enable_thinking": None,
            "reasoning_effort": "high",
            "preserve_thinking": None,
        },
        {
            "name": "tools_declared_max",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "strict_tool",
                        "strict": True,
                        "description": "Strict tool",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "description": "naïve → value"}
                            },
                            "required": ["name"],
                            "additionalProperties": False,
                        },
                        "extra": "ignored",
                    },
                    "ignored": True,
                },
                {"type": "function", "function": {"name": "bare_tool"}},
            ],
            "add_generation_prompt": True,
            "enable_thinking": None,
            "reasoning_effort": "max",
            "preserve_thinking": None,
        },
        {
            "name": "multiple_tool_calls_and_result_order",
            "messages": [
                {"role": "user", "content": "Run both"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "abc123XYZ",
                            "type": "function",
                            "function": {"name": "fn_a", "arguments": {"b": 2, "a": 1}},
                        },
                        {
                            "id": "def456UVW",
                            "type": "function",
                            "function": {"name": "fn_b", "arguments": {}},
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "def456UVW", "content": "res_b"},
                {"role": "tool", "tool_call_id": "abc123XYZ", "content": "res_a"},
            ],
            "tools": None,
            "add_generation_prompt": True,
            "enable_thinking": None,
            "reasoning_effort": "medium",
            "preserve_thinking": None,
        },
        {
            "name": "assistant_thinking_chunks",
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "t1", "closed": False},
                        {"type": "thinking", "thinking": "t2"},
                        {"type": "text", "text": "answer"},
                    ],
                },
                {"role": "user", "content": "q"},
            ],
            "tools": None,
            "add_generation_prompt": True,
            "enable_thinking": None,
            "reasoning_effort": "minimal",
            "preserve_thinking": None,
        },
        {
            "name": "consecutive_messages_aggregate",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "a"},
                        {"type": "text", "text": "b"},
                    ],
                },
                {"role": "user", "content": "c"},
                {"role": "assistant", "content": "answer one"},
                {"role": "assistant", "content": "answer two"},
                {"role": "user", "content": "end"},
            ],
            "tools": None,
            "add_generation_prompt": True,
            "enable_thinking": None,
            "reasoning_effort": None,
            "preserve_thinking": None,
        },
        {
            "name": "control_token_literals_stay_text",
            "messages": [
                {
                    "role": "user",
                    "content": "[INST] <s> [/INST] [THINK] x [/THINK] [TOOL_CALLS] [ARGS]",
                }
            ],
            "tools": None,
            "add_generation_prompt": True,
            "enable_thinking": None,
            "reasoning_effort": None,
            "preserve_thinking": None,
        },
        {
            "name": "thinking_off_maps_low",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": None,
            "add_generation_prompt": True,
            "enable_thinking": False,
            "reasoning_effort": None,
            "preserve_thinking": None,
        },
        {
            "name": "preserve_thinking_false",
            "messages": [
                {"role": "user", "content": "first"},
                {
                    "role": "assistant",
                    "reasoning_content": "hidden reasoning",
                    "content": "visible answer",
                },
                {"role": "user", "content": "second"},
            ],
            "tools": None,
            "add_generation_prompt": True,
            "enable_thinking": None,
            "reasoning_effort": None,
            "preserve_thinking": False,
        },
        {
            "name": "assistant_content_and_tool_call",
            "messages": [
                {"role": "user", "content": "do it"},
                {
                    "role": "assistant",
                    "reasoning_content": "hmm",
                    "content": "Calling now.",
                    "tool_calls": [
                        {
                            "id": "call00001",
                            "type": "function",
                            "function": {"name": "f", "arguments": '{"x": 1}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call00001", "content": '{"ok": true}'},
            ],
            "tools": None,
            "add_generation_prompt": True,
            "enable_thinking": None,
            "reasoning_effort": "high",
            "preserve_thinking": None,
        },
        {
            "name": "multiple_system_messages",
            "messages": [
                {"role": "system", "content": "one"},
                {"role": "system", "content": "two"},
                {"role": "user", "content": "hi"},
            ],
            "tools": None,
            "add_generation_prompt": False,
            "enable_thinking": None,
            "reasoning_effort": None,
            "preserve_thinking": None,
        },
    ]


def tiny_image_data_url(width, height, seed):
    """A deterministic, tiny PNG data URL for the image chat cases."""
    yy, xx = np.mgrid[0:height, 0:width]
    arr = np.stack(
        [
            (xx * 255 // max(width - 1, 1) + seed * 23) % 256,
            (yy * 255 // max(height - 1, 1) + seed * 41) % 256,
            ((xx + yy) * 17 + seed * 7) % 256,
        ],
        axis=-1,
    ).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG", compress_level=9)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def fixture_image_chats(tok):
    """Image chats: text/image order, multi-image and row breaks."""
    img_a = tiny_image_data_url(28, 28, 1)
    img_b = tiny_image_data_url(28, 56, 2)
    img_c = tiny_image_data_url(56, 28, 3)
    enc = tok.instruct_tokenizer.image_encoder

    def grid_of(url):
        raw = base64.b64decode(url.split(",", 1)[1])
        im = Image.open(io.BytesIO(raw))
        w_tokens, h_tokens = enc._image_to_num_tokens(im)
        merge = enc.image_config.spatial_merge_size
        return [1, h_tokens * merge, w_tokens * merge]

    def part(url):
        return {"type": "image_url", "image_url": {"url": url}}

    base = {
        "tools": None,
        "add_generation_prompt": True,
        "enable_thinking": None,
        "reasoning_effort": None,
        "preserve_thinking": None,
    }
    specs = [
        (
            "image_then_text",
            [{"role": "user", "content": [part(img_a), {"type": "text", "text": "describe"}]}],
            [img_a],
        ),
        (
            "text_then_image_reorders",
            [{"role": "user", "content": [{"type": "text", "text": "describe"}, part(img_b)]}],
            [img_b],
        ),
        (
            "multi_image_then_text",
            [
                {
                    "role": "user",
                    "content": [part(img_a), part(img_c), {"type": "text", "text": "both"}],
                }
            ],
            [img_a, img_c],
        ),
        (
            "multi_image_mixed_text",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "first"},
                        part(img_b),
                        {"type": "text", "text": "then"},
                        part(img_c),
                    ],
                }
            ],
            [img_b, img_c],
        ),
        (
            "multi_image_text_then_two",
            [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "compare"}, part(img_a), part(img_b)],
                }
            ],
            [img_a, img_b],
        ),
    ]
    cases = []
    for name, messages, urls in specs:
        grids = [grid_of(url) for url in urls]
        cases.append({**base, "name": name, "messages": messages, "images": grids})
    return cases


def fixture_responses(tk):
    markers = {
        m: tk.get_special_token(m)
        for m in ["<s>", "</s>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"]
    }
    cases = [
        response_case(
            "think_and_content",
            "[THINK]Let me think.[/THINK]The answer is 4.",
            {
                "reasoning_content": "Let me think.",
                "content": "The answer is 4.",
                "tool_calls": [],
            },
            tk,
            markers,
        ),
        response_case(
            "content_only",
            "Hello, world!",
            {"reasoning_content": None, "content": "Hello, world!", "tool_calls": []},
            tk,
            markers,
        ),
        response_case(
            "leading_content_and_think",
            "Before\n[THINK]r[/THINK]\nAfter",
            {"reasoning_content": "r", "content": "Before\n\nAfter", "tool_calls": []},
            tk,
            markers,
        ),
        response_case(
            "unclosed_think",
            "[THINK]still thinking",
            {"reasoning_content": "still thinking", "content": None, "tool_calls": []},
            tk,
            markers,
        ),
        response_case(
            "stray_think_end",
            "[/THINK]This is the rest",
            {"reasoning_content": None, "content": "This is the rest", "tool_calls": []},
            tk,
            markers,
        ),
        response_case(
            "think_then_tool_call",
            '[THINK]Need weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}',
            {
                "reasoning_content": "Need weather.",
                "content": None,
                "tool_calls": [
                    {
                        "id": None,
                        "name": "get_weather",
                        "arguments": {"city": "Paris"},
                    }
                ],
            },
            tk,
            markers,
        ),
        response_case(
            "tool_call_with_id",
            '[TOOL_CALLS]get_weather[CALL_ID]abc123XYZ[ARGS]{"city":"Paris"}',
            {
                "reasoning_content": None,
                "content": None,
                "tool_calls": [
                    {
                        "id": "abc123XYZ",
                        "name": "get_weather",
                        "arguments": {"city": "Paris"},
                    }
                ],
            },
            tk,
            markers,
        ),
        response_case(
            "multiple_tool_calls",
            '[TOOL_CALLS]add[ARGS]{"a": 1, "b": 2}[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}',
            {
                "reasoning_content": None,
                "content": None,
                "tool_calls": [
                    {"id": None, "name": "add", "arguments": {"a": 1, "b": 2}},
                    {
                        "id": None,
                        "name": "get_weather",
                        "arguments": {"city": "Paris"},
                    },
                ],
            },
            tk,
            markers,
        ),
        response_case(
            "multiple_think_blocks",
            "[THINK]one[/THINK]mid[THINK]two[/THINK]end",
            {"reasoning_content": "onetwo", "content": "midend", "tool_calls": []},
            tk,
            markers,
        ),
        response_case(
            "tool_call_without_args_token",
            '[TOOL_CALLS]get_weather{"city":"Paris"}',
            {
                "reasoning_content": None,
                "content": None,
                "tool_calls": [
                    {
                        "id": None,
                        "name": "get_weather",
                        "arguments": {"city": "Paris"},
                    }
                ],
            },
            tk,
            markers,
        ),
        response_case(
            "content_then_tool_call",
            'Checking.[TOOL_CALLS]add[ARGS]{"a":1}',
            {
                "reasoning_content": None,
                "content": "Checking.",
                "tool_calls": [{"id": None, "name": "add", "arguments": {"a": 1}}],
            },
            tk,
            markers,
        ),
        response_case(
            "stop_token_truncates",
            "[THINK]r[/THINK]done</s>after stop",
            {"reasoning_content": "r", "content": "done", "tool_calls": []},
            tk,
            markers,
        ),
        response_case(
            "literal_markers_stay_text",
            "[THINK]literal[/THINK] [TOOL_CALLS]x[ARGS]{}",
            {
                "reasoning_content": None,
                "content": "[THINK]literal[/THINK] [TOOL_CALLS]x[ARGS]{}",
                "tool_calls": [],
            },
            tk,
            markers,
            literal=True,
        ),
        response_case(
            "truncated_tool_call",
            '[TOOL_CALLS]get_weather[ARGS]{"city": "Par',
            # the server keeps the raw text of a call it cannot parse
            {"parse_error": True, "reasoning_content": None, "content": None, "tool_calls": []},
            tk,
            markers,
        ),
    ]
    return cases


def bench_cases():
    cases = []
    for path in sorted((ROOT / "bench" / "prompts").glob("*.json")):
        data = json.loads(path.read_text())
        cases.append(
            {
                "name": path.name,
                "messages": data["messages"],
                "tools": data.get("tools"),
                "add_generation_prompt": True,
                "enable_thinking": data.get("enable_thinking"),
                "reasoning_effort": data.get("reasoning_effort"),
                "preserve_thinking": data.get("preserve_thinking"),
            }
        )
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tekken", type=Path, default=TEKKEN)
    ap.add_argument("--out", type=Path, default=FIXTURE)
    ap.add_argument("--full", type=Path, default=None)
    args = ap.parse_args()

    tok = MistralTokenizer.from_file(args.tekken)
    tk = Tekkenizer.from_file(args.tekken)
    assert tok.version.value == "v15"

    meta = {
        "reference": "mistral-common==2.0.0rc1 MistralTokenizer.from_file(tekken.json)",
        "tekken_version": "v15",
        "vocab_size": tk.n_words,
        "num_base_tokens": tk.n_words - tk.num_special_tokens,
        "num_special_tokens": tk.num_special_tokens,
        "special_ids": {
            name: tk.get_special_token(name)
            for name in [
                "<s>",
                "</s>",
                "[INST]",
                "[/INST]",
                "[SYSTEM_PROMPT]",
                "[TOOL_CALLS]",
                "[ARGS]",
                "[CALL_ID]",
                "[THINK]",
                "[/THINK]",
                "[MODEL_SETTINGS]",
            ]
        },
    }

    chats = []
    for case in fixture_chats():
        ids, rendered = encode_chat(case, tok, tk)
        case = dict(case)
        case["ids"] = ids
        case["rendered"] = rendered
        chats.append(case)
    image_chats = []
    for case in fixture_image_chats(tok):
        ids, rendered = encode_chat(case, tok, tk)
        case = dict(case)
        case["ids"] = ids
        case["rendered"] = rendered
        image_chats.append(case)
    responses = fixture_responses(tk)
    fixture = {"meta": meta, "chats": chats, "image_chats": image_chats, "responses": responses}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fixture, ensure_ascii=False, indent=1) + "\n")
    size = args.out.stat().st_size
    print(
        f"fixture: {len(chats)} chats "
        f"({sum(len(c['ids']) for c in chats)} ids), "
        f"{len(image_chats)} image chats "
        f"({sum(len(c['ids']) for c in image_chats)} ids), "
        f"{len(responses)} responses, {size} bytes"
    )

    if args.full is not None:
        full_chats = []
        for case in bench_cases():
            ids, rendered = encode_chat(case, tok, tk)
            case = dict(case)
            case["ids"] = ids
            case["rendered"] = rendered
            full_chats.append(case)
            print(f"  {case['name']}: {len(ids)} ids")
        args.full.parent.mkdir(parents=True, exist_ok=True)
        args.full.write_text(
            json.dumps({"meta": meta, "chats": full_chats}, ensure_ascii=False)
        )
        print(
            f"full: {len(full_chats)} chats "
            f"({sum(len(c['ids']) for c in full_chats)} ids), "
            f"{args.full.stat().st_size} bytes"
        )


if __name__ == "__main__":
    main()
