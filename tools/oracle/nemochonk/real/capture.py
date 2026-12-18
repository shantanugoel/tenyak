#!/usr/bin/env python3
"""Reference outputs from Mistral's vLLM fork on the real weights (runs inside the container).

Plain greedy decoding, one request at a time, eager mode. Writes per prompt:
  <name>.json         prompt ids, generated ids, top-20 logprobs
  <name>.safetensors  call<i>.<tensor>: i = 0 is the prefill, then one call per decoded token.
                      Long prefills keep only their last KEEP rows.
"""
import json
import os
import sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch
from safetensors.torch import save_file
from vllm import LLM, SamplingParams

MODEL, PROMPTS, OUT = sys.argv[1:4]
KEEP, ALL_ROWS = 64, 640
store, state = {}, {"on": False, "call": -1, "calls": 8}


def put(name, value):
    if isinstance(value, (tuple, list)):
        for i, v in enumerate(value):
            put(f"{name}.{i}", v)
    elif isinstance(value, torch.Tensor) and value.dim() > 0:
        v = value.detach()
        # one sparse layer keeps every row, so its position choice can be checked
        if v.shape[0] > ALL_ROWS and not name.startswith("block3.mixer"):
            v = v[-KEEP:]
        store[f"call{state['call']}.{name}"] = v.to("cpu", copy=True).contiguous()


def active():
    return state["on"] and state["call"] < state["calls"]


def install(model):
    inner = model.language_model if hasattr(model, "language_model") else model
    trunk = inner.model

    def begin(_m, _a, _k):
        if state["on"]:
            state["call"] += 1

    # vLLM's compile wrapper calls the trunk's forward directly, past its hooks
    trunk.layers[0].register_forward_pre_hook(begin, with_kwargs=True)
    kinds = []
    for i, layer in enumerate(trunk.layers):
        def hook(name, inputs):
            def f(_m, args, kwargs, out):
                if active():
                    if inputs:
                        put(f"{name}.in", args)
                        for k, v in kwargs.items():
                            put(f"{name}.in.{k}", v)
                    put(f"{name}.out", out)
            return f
        layer.register_forward_hook(hook(f"block{i}", False), with_kwargs=True)
        layer.self_attn.register_forward_hook(hook(f"block{i}.mixer", True), with_kwargs=True)
        if getattr(layer.self_attn, "indexer", None) is not None:
            layer.self_attn.indexer.register_forward_hook(hook(f"block{i}.indexer", False), with_kwargs=True)
        if layer.mlp is not None:
            layer.mlp.register_forward_hook(hook(f"block{i}.ffn", True), with_kwargs=True)
            for sub in ("gate", "experts", "shared_experts", "routed_expert_down_proj", "routed_expert_up_proj"):
                if getattr(layer.mlp, sub, None) is not None:
                    getattr(layer.mlp, sub).register_forward_hook(
                        hook(f"block{i}.{sub}", sub == "experts"), with_kwargs=True)
        kinds.append((i, type(layer.self_attn).__name__, type(layer.mlp).__name__,
                      layer.routed_moe_overlap is not None))
    compute = inner.compute_logits

    def logits(hidden):
        out = compute(hidden)
        if state["on"]:
            put("final_hidden", hidden)
            put("logits", out.float())
        return out

    inner.compute_logits = logits
    if inner is not model:
        model.compute_logits = logits
    return kinds


llm = LLM(
    model=MODEL, tokenizer_mode="mistral", config_format="mistral", load_format="mistral",
    language_model_only=True, enforce_eager=True, enable_prefix_caching=False,
    max_model_len=8192, max_num_seqs=1, max_num_batched_tokens=8192,
    gpu_memory_utilization=0.70, kv_cache_memory_bytes=4 << 30,
)
print("layers:", llm.apply_model(install)[0], flush=True)
tok = llm.get_tokenizer()
for p in json.load(open(PROMPTS)):
    if "chat" in p:
        conv = [{"role": "user", "content": p["chat"]}]
        run = lambda sp: llm.chat(conv, sp, use_tqdm=False)
    else:
        ids = p.get("ids") or tok.encode(p["text"])
        run = lambda sp: llm.generate({"prompt_token_ids": ids[: p.get("max", len(ids))]}, sp, use_tqdm=False)
    store.clear()
    state.update(on=True, call=-1)
    o = run(SamplingParams(temperature=0.0, max_tokens=p.get("gen", 64), logprobs=20, ignore_eos=True))[0]
    state["on"] = False
    c = o.outputs[0]
    json.dump({"prompt_ids": list(o.prompt_token_ids), "out_ids": list(c.token_ids), "text": c.text,
               "top": [{str(t): l.logprob for t, l in d.items()} for d in c.logprobs]},
              open(f"{OUT}/{p['name']}.json", "w"))
    assert "call1.block39.out.0" in store and "call0.logits" in store, sorted(store)[:20]
    save_file(store, f"{OUT}/{p['name']}.safetensors")
    print(p["name"], "prompt", len(o.prompt_token_ids), "tensors", len(store), repr(c.text[:300]), flush=True)
