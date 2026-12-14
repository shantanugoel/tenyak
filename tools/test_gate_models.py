#!/usr/bin/env python3
"""Tests for `bench/models.toml` and the report's model x check matrix (issue #94).

Everything here is host work against the real checkout: the manifest's schema, the
tracked-path rule, the matrix's four states on synthetic check tuples, the report
writer with a disposable run directory, and a stubbed replay of the real-model
stages that pins their rows, argv, env, holder and timeout.  No GPU, no lease, no
checkpoint, no weight holder, no write outside this checkout's `tmp/`.

`GateModelsTest` is also imported by `tools/test_quiet.py`, so `tools/gate unit`
runs it inside the existing CPU-only Python test command; it scrubs `TENYAK_*`
from the environment and restores `os.environ`, `sys.modules` and `sys.path`
exactly as `QuietTest` does, so a stray variable inherited from the gate (its own
`TENYAK_KERNEL_DIR`, `TENYAK_HOLD=0`) cannot change a result.
"""

import contextlib
import copy
import importlib.machinery
import importlib.util
import io
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time
import tomllib
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REAL_ROOT = os.path.dirname(HERE)

if HERE not in sys.path:
    sys.path.insert(0, HERE)
import gate_models as gm  # noqa: E402

# The real-model stages' rows, in report order, and every step they request
# (name, argv, env overrides, real, holder, timeout) with the run directory
# normalised: frozen from `tools/gate` at c1846ce, so a recipe that moves fails
# here instead of quietly changing what the gate measures.
EXPECTED_ROWS = [
    ("correct", "forwardcheck"),
    ("correct", "mtpcheck"),
    ("correct", "graphcheck"),
    ("correct", "moecheck T=32 (narrow MoE tile)"),
    ("correct", "moecheck T=128 (narrow MoE tile)"),
    ("correct", "detcheck T=200 (narrow MoE tile)"),
    ("correct", "servecheck"),
    ("correct", "qsa select exact (rowinv, 16.6k prefix)"),
    ("correct", "schedcheck spec MTP"),
    ("correct", "structcheck MTP"),
    ("correct", "logprobcheck MTP"),
    ("correct", "schedcheck spec DFlash2"),
    ("correct", "schedcheck spec DFlash2 FP8 drafter"),
    ("correct", "structcheck DFlash2"),
    ("correct", "logprobcheck DFlash2"),
    ("correct", "prefixcheck"),
    ("correct", "forkcheck"),
    ("correct", "graphcheck head off"),
    ("correct", "kvpoolcheck"),
    ("correct", "visioncheck"),
    ("correct", "visionfwd"),
    ("correct", "mmcheck vs HF"),
    ("correct", "mmcheck logit drift"),
    ("correct", "mmcheck --spec MTP"),
    ("correct", "mmcheck --spec DFlash2"),
    ("correct", "mmcheck video rotary rows"),
    ("correct", "mmcheck video logit drift"),
    ("correct", "mmcheck video --spec MTP"),
    ("correct", "mmcheck video --spec DFlash2"),
    ("correct", "fp8 KV: NLL vs bf16 KV"),
    ("correct", "fp8 KV: mtp 2x == plain"),
    ("correct", "fp8 KV: dflash 2x == plain"),
    ("correct", "nvfp4 KV: NLL vs bf16 KV"),
    ("correct", "nvfp4 KV: mtp 2x == plain"),
    ("correct", "nvfp4 KV: dflash 2x == plain"),
    ("exact", "plain 4x vs reference"),
    ("exact", "mtp 4x == plain"),
    ("exact", "dflash 4x == plain"),
    ("exact", "plain 2x vs reference"),
    ("exact", "mtp 2x == plain"),
    ("exact", "dflash 2x == plain"),
    ("exact", "plain 1x vs reference"),
    ("exact", "mtp 1x == plain"),
    ("exact", "dflash 1x == plain"),
    ("fp8", "qwen4 fp8 config test"),
    ("fp8", "storecheck"),
    ("fp8", "NLL vs bf16"),
    ("fp8", "KLD vs bf16"),
    ("fp8", "plain 4x vs reference"),
    ("fp8", "mtp 4x == plain"),
    ("fp8", "dflash 4x == plain"),
    ("fp8", "plain 2x vs reference"),
    ("fp8", "mtp 2x == plain"),
    ("fp8", "dflash 2x == plain"),
    ("fp8", "plain 1x vs reference"),
    ("fp8", "mtp 1x == plain"),
    ("fp8", "dflash 1x == plain"),
    ("inkling", "inkling store test (real checkpoint)"),
    ("inkling", "plain 4x vs reference"),
    ("inkling", "dspark 4x == plain"),
    ("inkling", "plain 1x vs reference"),
    ("inkling", "dspark 1x == plain"),
    ("inkling", "structcheck DSpark"),
    ("inkling", "fp8 KV: NLL vs bf16 KV"),
    ("inkling", "fp8 KV: KLD vs bf16 KV"),
    ("inkling", "fp8 KV: decoded tail vs bf16 KV"),
    ("inkling", "fp8 KV: dspark 4x == plain"),
    ("inkling", "decode experts: decoded tail vs tensor-core experts"),
    ("inkling", "decode experts: decoded-tail KLD vs tensor-core experts"),
    ("inkling", "inkling GPU tests (real checkpoint)"),
    ("perf", "all metrics"),
]
EXPECTED_CALLS = [
    ("forwardcheck",
     ["./target/release/forwardcheck", "models/qwen4-35b-a3b", "refdata/oracle/real-bf16"],
     [], True, None, 3600),
    ("mtpcheck",
     ["./target/release/mtpcheck", "models/qwen4-35b-a3b", "refdata/oracle/real-mtp"],
     [], True, None, 3600),
    ("graphcheck",
     ["./target/release/graphcheck", "models/qwen4-35b-a3b"],
     [], True, None, 3600),
    ("graphcheck head off",
     ["./target/release/graphcheck", "models/qwen4-35b-a3b"],
     [("TENYAK_DFLASH", "models/dflash2")], True, None, 3600),
    ("visioncheck",
     ["./target/release/visioncheck", "models/qwen4-35b-a3b", "refdata/oracle/vision", "--fp32", "refdata/oracle/vision-fp32", "--capture-blocks", "0,6,13,20,26", "--neg-control"],
     [], True, None, 3600),
    ("visionfwd",
     ["./target/release/visionfwd", "models/qwen4-35b-a3b", "refdata/oracle/vision"],
     [], True, None, 3600),
    ("moecheck T=32 (narrow MoE tile)",
     ["./target/release/moecheck", "models/qwen4-35b-a3b", "--t", "32", "--bench", "1"],
     [], True, 'any', 3600),
    ("moecheck T=128 (narrow MoE tile)",
     ["./target/release/moecheck", "models/qwen4-35b-a3b", "--t", "128", "--bench", "1"],
     [], True, 'any', 3600),
    ("detcheck T=200 (narrow MoE tile)",
     ["./target/release/detcheck", "models/qwen4-35b-a3b", "--t", "200", "--runs", "2", "--nocap"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("servecheck",
     ["./target/release/servecheck", "models/qwen4-35b-a3b"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("qsa select exact (rowinv, 16.6k prefix)",
     ["./target/release/rowinv", "models/qwen4-35b-a3b", "--prompt", "refdata/prompts/prompt-16k.txt", "--cont", "refdata/prompts/longdoc.ids", "--skip", "256", "--t", "8"],
     [("TENYAK_GRAPH_MAX_T", "0"), ("TENYAK_QSA_EXACTCHECK", "120"), ("TENYAK_QSA_EXACTCHECK_MIN_POS", "16384"), ("TENYAK_QSA_SCORE_WS_MIB", "1"), ("TENYAK_QSA_SELECT", "force")], True, 'models/qwen4-35b-a3b', 3600),
    ("schedcheck spec MTP",
     ["./target/release/schedcheck", "models/qwen4-35b-a3b", "--spec-only"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("structcheck MTP",
     ["./target/release/structcheck", "models/qwen4-35b-a3b"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("logprobcheck MTP",
     ["./target/release/logprobcheck", "models/qwen4-35b-a3b", "--golden", "refdata/oracle/real-bf16"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("schedcheck spec DFlash2",
     ["./target/release/schedcheck", "models/qwen4-35b-a3b", "--spec-only"],
     [("TENYAK_DFLASH", "models/dflash2")], True, 'models/qwen4-35b-a3b', 3600),
    ("schedcheck spec DFlash2 FP8 drafter",
     ["./target/release/schedcheck", "models/qwen4-35b-a3b", "--spec-only"],
     [("TENYAK_DFLASH", "models/dflash2"), ("TENYAK_DFLASH_FP8", "1")], True, 'models/qwen4-35b-a3b', 3600),
    ("structcheck DFlash2",
     ["./target/release/structcheck", "models/qwen4-35b-a3b"],
     [("TENYAK_DFLASH", "models/dflash2")], True, 'models/qwen4-35b-a3b', 3600),
    ("logprobcheck DFlash2",
     ["./target/release/logprobcheck", "models/qwen4-35b-a3b", "--spec-only"],
     [("TENYAK_DFLASH", "models/dflash2")], True, 'models/qwen4-35b-a3b', 3600),
    ("prefixcheck",
     ["./target/release/prefixcheck", "models/qwen4-35b-a3b"],
     [("TENYAK_DFLASH", "models/dflash2"), ("TENYAK_MTP", "1")], True, 'models/qwen4-35b-a3b', 3600),
    ("forkcheck",
     ["./target/release/forkcheck", "models/qwen4-35b-a3b"],
     [("TENYAK_DFLASH", "models/dflash2"), ("TENYAK_MTP", "1")], True, 'models/qwen4-35b-a3b', 3600),
    ("kvpoolcheck",
     ["./target/release/kvpoolcheck", "models/qwen4-35b-a3b"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("mmcheck vs HF",
     ["./target/release/mmcheck", "models/qwen4-35b-a3b", "refdata/mm/ref", "--image", "refdata/test-image.png"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("mmcheck --spec MTP",
     ["./target/release/mmcheck", "models/qwen4-35b-a3b", "refdata/mm/ref", "--spec", "96"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("mmcheck --spec DFlash2",
     ["./target/release/mmcheck", "models/qwen4-35b-a3b", "refdata/mm/ref", "--spec", "96"],
     [("TENYAK_DFLASH", "models/dflash2")], True, 'models/qwen4-35b-a3b', 3600),
    ("mmcheck video",
     ["./target/release/mmcheck", "models/qwen4-35b-a3b", "refdata/mm/video-ref"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("mmcheck video --spec MTP",
     ["./target/release/mmcheck", "models/qwen4-35b-a3b", "refdata/mm/video-ref", "--spec", "96"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("mmcheck video --spec DFlash2",
     ["./target/release/mmcheck", "models/qwen4-35b-a3b", "refdata/mm/video-ref", "--spec", "96"],
     [("TENYAK_DFLASH", "models/dflash2")], True, 'models/qwen4-35b-a3b', 3600),
    ("nllcheck kv bf16 2048",
     ["./target/release/nllcheck", "models/qwen4-35b-a3b", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "2048", "--save", "<run>/run/nll-kv-bf16-2048.txt", "--decode", "256"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("nllcheck kv bf16 1024 (floor)",
     ["./target/release/nllcheck", "models/qwen4-35b-a3b", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "1024", "--cmp", "<run>/run/nll-kv-bf16-2048.txt", "--decode", "256"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("nllcheck kv fp8 2048",
     ["./target/release/nllcheck", "models/qwen4-35b-a3b", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "2048", "--cmp", "<run>/run/nll-kv-bf16-2048.txt", "--decode", "256"],
     [("TENYAK_KV_DTYPE", "fp8")], True, 'models/qwen4-35b-a3b', 3600),
    ("multibench kv fp8 2x-plain",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--save", "<run>/run/kv-fp8-2x-plain", "--repeat", "1"],
     [("TENYAK_KV_DTYPE", "fp8"), ("TENYAK_SPEC_K", "0")], True, 'models/qwen4-35b-a3b', 3600),
    ("multibench kv fp8 2x-mtp",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--cmp", "<run>/run/kv-fp8-2x-plain", "--repeat", "1"],
     [("TENYAK_KV_DTYPE", "fp8")], True, 'models/qwen4-35b-a3b', 3600),
    ("multibench kv fp8 2x-dflash",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--cmp", "<run>/run/kv-fp8-2x-plain", "--repeat", "1"],
     [("TENYAK_DFLASH", "models/dflash2"), ("TENYAK_KV_DTYPE", "fp8")], True, 'models/qwen4-35b-a3b', 3600),
    ("nllcheck kv nvfp4 2048",
     ["./target/release/nllcheck", "models/qwen4-35b-a3b", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "2048", "--cmp", "<run>/run/nll-kv-bf16-2048.txt", "--decode", "256"],
     [("TENYAK_KV_DTYPE", "nvfp4")], True, 'models/qwen4-35b-a3b', 3600),
    ("multibench kv nvfp4 2x-plain",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--save", "<run>/run/kv-nvfp4-2x-plain", "--repeat", "1"],
     [("TENYAK_KV_DTYPE", "nvfp4"), ("TENYAK_SPEC_K", "0")], True, 'models/qwen4-35b-a3b', 3600),
    ("multibench kv nvfp4 2x-mtp",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--cmp", "<run>/run/kv-nvfp4-2x-plain", "--repeat", "1"],
     [("TENYAK_KV_DTYPE", "nvfp4")], True, 'models/qwen4-35b-a3b', 3600),
    ("multibench kv nvfp4 2x-dflash",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--cmp", "<run>/run/kv-nvfp4-2x-plain", "--repeat", "1"],
     [("TENYAK_DFLASH", "models/dflash2"), ("TENYAK_KV_DTYPE", "nvfp4")], True, 'models/qwen4-35b-a3b', 3600),
    ("multibench 4x-plain",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--save", "<run>/run/multi/4x-plain"],
     [("TENYAK_SPEC_K", "0")], True, None, 3600),
    ("multibench 4x-mtp",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/multi/4x-plain"],
     [], True, None, 3600),
    ("multibench 4x-dflash",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/multi/4x-plain"],
     [("TENYAK_DFLASH", "models/dflash2")], True, None, 3600),
    ("multibench 2x-plain",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--save", "<run>/run/multi/2x-plain"],
     [("TENYAK_SPEC_K", "0")], True, None, 3600),
    ("multibench 2x-mtp",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--cmp", "<run>/run/multi/2x-plain"],
     [], True, None, 3600),
    ("multibench 2x-dflash",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--cmp", "<run>/run/multi/2x-plain"],
     [("TENYAK_DFLASH", "models/dflash2")], True, None, 3600),
    ("multibench 1x-plain",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids", "--decode", "256", "--save", "<run>/run/multi/1x-plain"],
     [("TENYAK_SPEC_K", "0")], True, None, 3600),
    ("multibench 1x-mtp",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/multi/1x-plain"],
     [], True, None, 3600),
    ("multibench 1x-dflash",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/multi/1x-plain"],
     [("TENYAK_DFLASH", "models/dflash2")], True, None, 3600),
    ("qwen4 fp8 config test",
     ["cargo", "test", "--release", "-q", "-p", "tenyak-model", "--test", "qwen4_fp8_config", "--", "--nocapture"],
     [("CUDA_VISIBLE_DEVICES", ""), ("TENYAK_HOLD", "0")], False, 'default', 3600),
    ("nllcheck bf16 2048",
     ["./target/release/nllcheck", "models/qwen4-35b-a3b", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "2048", "--save", "<run>/run/nll-bf16-2048.txt", "--kld-save", "<run>/run/kld-bf16-2048.txt"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("nllcheck bf16 1024 (floor)",
     ["./target/release/nllcheck", "models/qwen4-35b-a3b", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "1024", "--cmp", "<run>/run/nll-bf16-2048.txt", "--kld-cmp", "<run>/run/kld-bf16-2048.txt"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("storecheck",
     ["./target/release/storecheck", "models/qwen4-35b-a3b-fp8"],
     [], True, 'default', 3600),
    ("nllcheck fp8 2048",
     ["./target/release/nllcheck", "models/qwen4-35b-a3b-fp8", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "2048", "--cmp", "<run>/run/nll-bf16-2048.txt", "--kld-cmp", "<run>/run/kld-bf16-2048.txt"],
     [], True, 'models/qwen4-35b-a3b-fp8', 3600),
    ("multibench fp8_4x-plain",
     ["./target/release/multibench", "models/qwen4-35b-a3b-fp8", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--save", "<run>/run/fp8_multi/4x-plain"],
     [("TENYAK_SPEC_K", "0")], True, 'models/qwen4-35b-a3b-fp8', 3600),
    ("multibench fp8_4x-mtp",
     ["./target/release/multibench", "models/qwen4-35b-a3b-fp8", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/fp8_multi/4x-plain"],
     [], True, 'models/qwen4-35b-a3b-fp8', 3600),
    ("multibench fp8_4x-dflash",
     ["./target/release/multibench", "models/qwen4-35b-a3b-fp8", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/fp8_multi/4x-plain"],
     [("TENYAK_DFLASH", "models/dflash2")], True, 'models/qwen4-35b-a3b-fp8', 3600),
    ("multibench fp8_2x-plain",
     ["./target/release/multibench", "models/qwen4-35b-a3b-fp8", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--save", "<run>/run/fp8_multi/2x-plain"],
     [("TENYAK_SPEC_K", "0")], True, 'models/qwen4-35b-a3b-fp8', 3600),
    ("multibench fp8_2x-mtp",
     ["./target/release/multibench", "models/qwen4-35b-a3b-fp8", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--cmp", "<run>/run/fp8_multi/2x-plain"],
     [], True, 'models/qwen4-35b-a3b-fp8', 3600),
    ("multibench fp8_2x-dflash",
     ["./target/release/multibench", "models/qwen4-35b-a3b-fp8", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--cmp", "<run>/run/fp8_multi/2x-plain"],
     [("TENYAK_DFLASH", "models/dflash2")], True, 'models/qwen4-35b-a3b-fp8', 3600),
    ("multibench fp8_1x-plain",
     ["./target/release/multibench", "models/qwen4-35b-a3b-fp8", "--prompts", "bench/prompts/write.ids", "--decode", "256", "--save", "<run>/run/fp8_multi/1x-plain"],
     [("TENYAK_SPEC_K", "0")], True, 'models/qwen4-35b-a3b-fp8', 3600),
    ("multibench fp8_1x-mtp",
     ["./target/release/multibench", "models/qwen4-35b-a3b-fp8", "--prompts", "bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/fp8_multi/1x-plain"],
     [], True, 'models/qwen4-35b-a3b-fp8', 3600),
    ("multibench fp8_1x-dflash",
     ["./target/release/multibench", "models/qwen4-35b-a3b-fp8", "--prompts", "bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/fp8_multi/1x-plain"],
     [("TENYAK_DFLASH", "models/dflash2")], True, 'models/qwen4-35b-a3b-fp8', 3600),
    ("inkling store test (real checkpoint)",
     ["cargo", "test", "--release", "-q", "-p", "tenyak-model", "--test", "inkling2_store", "--", "--nocapture"],
     [("CUDA_VISIBLE_DEVICES", ""), ("TENYAK_HOLD", "0")], False, 'default', 3600),
    ("multibench inkling_4x-plain",
     ["./target/release/multibench", "models/inkling-2-mini", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--save", "<run>/run/inkling_multi/4x-plain"],
     [("TENYAK_SPEC_K", "0")], True, None, 3600),
    ("multibench inkling_4x-dspark",
     ["./target/release/multibench", "models/inkling-2-mini", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/inkling_multi/4x-plain"],
     [], True, None, 3600),
    ("multibench inkling_1x-plain",
     ["./target/release/multibench", "models/inkling-2-mini", "--prompts", "bench/prompts/write.ids", "--decode", "256", "--save", "<run>/run/inkling_multi/1x-plain"],
     [("TENYAK_SPEC_K", "0")], True, None, 3600),
    ("multibench inkling_1x-dspark",
     ["./target/release/multibench", "models/inkling-2-mini", "--prompts", "bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/inkling_multi/1x-plain"],
     [], True, None, 3600),
    ("structcheck DSpark",
     ["./target/release/structcheck", "models/inkling-2-mini"],
     [], True, None, 3600),
    ("nllcheck inkling kv bf16 2048",
     ["./target/release/nllcheck", "models/inkling-2-mini", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "2048", "--save", "<run>/run/ink-nll-kv-bf16.txt", "--kld-save", "<run>/run/ink-kld-kv-bf16.txt", "--decode", "256"],
     [], True, None, 3600),
    ("nllcheck inkling kv bf16 1024 (floor)",
     ["./target/release/nllcheck", "models/inkling-2-mini", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "1024", "--cmp", "<run>/run/ink-nll-kv-bf16.txt", "--kld-cmp", "<run>/run/ink-kld-kv-bf16.txt", "--decode", "256"],
     [], True, None, 3600),
    ("nllcheck inkling kv fp8 2048",
     ["./target/release/nllcheck", "models/inkling-2-mini", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "2048", "--cmp", "<run>/run/ink-nll-kv-bf16.txt", "--kld-cmp", "<run>/run/ink-kld-kv-bf16.txt", "--decode", "256"],
     [("TENYAK_KV_DTYPE", "fp8")], True, None, 3600),
    ("multibench inkling kv fp8 4x-plain",
     ["./target/release/multibench", "models/inkling-2-mini", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--save", "<run>/run/ink-kv-fp8-4x-plain", "--repeat", "1"],
     [("TENYAK_KV_DTYPE", "fp8"), ("TENYAK_SPEC_K", "0")], True, None, 3600),
    ("multibench inkling kv fp8 4x-dspark",
     ["./target/release/multibench", "models/inkling-2-mini", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/ink-kv-fp8-4x-plain", "--repeat", "1"],
     [("TENYAK_KV_DTYPE", "fp8")], True, None, 3600),
    ("nllcheck inkling moed off 2048",
     ["./target/release/nllcheck", "models/inkling-2-mini", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "2048", "--save", "<run>/run/ink-nll-moed0-2048.txt", "--kld-save", "<run>/run/ink-kld-moed0-2048.txt", "--decode", "512", "--kld-tail-stride", "1"],
     [("TENYAK_INKLING_MOED_MAX_T", "0")], True, None, 3600),
    ("nllcheck inkling moed off 1024 (floor)",
     ["./target/release/nllcheck", "models/inkling-2-mini", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "1024", "--cmp", "<run>/run/ink-nll-moed0-2048.txt", "--kld-cmp", "<run>/run/ink-kld-moed0-2048.txt", "--decode", "512", "--kld-tail-stride", "1"],
     [("TENYAK_INKLING_MOED_MAX_T", "0")], True, None, 3600),
    ("nllcheck inkling moed on 2048",
     ["./target/release/nllcheck", "models/inkling-2-mini", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "2048", "--cmp", "<run>/run/ink-nll-moed0-2048.txt", "--kld-cmp", "<run>/run/ink-kld-moed0-2048.txt", "--decode", "512", "--kld-tail-stride", "1"],
     [], True, None, 3600),
    ("inkling GPU tests (real checkpoint)",
     ["cargo", "test", "--release", "-q", "-p", "tenyak-engine", "--test", "gpu_inkling2_real", "--", "--nocapture"],
     [], False, 'default', 3600),
]


def gate_module(root=REAL_ROOT):
    """`root`'s `tools/gate` as a fresh module (its ROOT is that root)."""
    path = os.path.join(root, "tools", "gate")
    loader = importlib.machinery.SourceFileLoader("gate_models_test_gate", path)
    spec = importlib.util.spec_from_loader("gate_models_test_gate", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


class GateModelsTest(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        self._env, self._cwd = dict(os.environ), os.getcwd()
        self._modules = dict(sys.modules)
        self._path = list(sys.path)
        for k in [k for k in os.environ if k.startswith("TENYAK_")]:
            del os.environ[k]
        # a private root for every Gate this test builds (#168): `tools/gate unit` runs
        # this suite inside its own run, and a Gate built on the real root could share --
        # and then delete -- that run's directory.  The context removes only this tree.
        tmp = os.path.join(REAL_ROOT, "tmp")
        os.makedirs(tmp, exist_ok=True)
        self.base = self.enterContext(tempfile.TemporaryDirectory(dir=tmp, prefix="gate-models-tests-"))

    def tearDown(self):
        os.chdir(self._cwd)
        os.environ.clear()
        os.environ.update(self._env)
        sys.modules.clear()
        sys.modules.update(self._modules)
        sys.path[:] = self._path

    # ---- helpers ---------------------------------------------------------
    def make_gate(self, mod, args):
        """`mod`'s Gate with ROOT inside this test's own disposable directory: the run
        directory it creates and the knob policy it reads both stay there."""
        mod.ROOT = self.base
        os.makedirs(os.path.join(self.base, "tools"), exist_ok=True)
        shutil.copy2(os.path.join(REAL_ROOT, mod.KNOB_POLICY), os.path.join(self.base, mod.KNOB_POLICY))
        return mod.Gate(args)

    def catalog(self):
        return gm.load_models(REAL_ROOT)

    def manifest_text(self):
        return pathlib.Path(REAL_ROOT, gm.MANIFEST).read_text()

    def raw(self):
        return tomllib.loads(self.manifest_text())

    def scratch(self, text):
        """A disposable root whose only content is this manifest text."""
        root = os.path.join(self.base, "root")
        os.makedirs(os.path.join(root, "bench"), exist_ok=True)
        pathlib.Path(root, gm.MANIFEST).write_text(text)
        return root

    def assert_rejected(self, raw, needle):
        with self.assertRaises(gm.ManifestError) as x:
            gm._validate(raw)
        self.assertIn(gm.MANIFEST, str(x.exception))
        self.assertIn(needle, str(x.exception))

    def cells(self, checks, metric_rows=()):
        m = gm.coverage(self.catalog(), checks, metric_rows)
        return {r["id"]: r for r in m["rows"]}, m

    # ---- the manifest ----------------------------------------------------
    def test_manifest_loads_and_projects(self):
        c = self.catalog()
        self.assertEqual(c["model_order"], ["qwen_bf16", "qwen_fp8", "inkling"])
        self.assertEqual(c["perf_order"], ["qwen_bf16", "inkling", "qwen_fp8"])
        mod = gate_module()
        self.assertEqual((mod.MODEL, mod.FP8_MODEL, mod.INK_MODEL), ("models/qwen4-35b-a3b",
                                                                     "models/qwen4-35b-a3b-fp8",
                                                                     "models/inkling-2-mini"))
        self.assertEqual(mod.DFLASH, "models/dflash2")
        self.assertEqual(mod.CHAT, "bench/prompts")
        self.assertEqual(mod.OPTIONAL, {"fp8": "models/qwen4-35b-a3b-fp8", "inkling": "models/inkling-2-mini"})
        self.assertEqual(list(mod.SETS), ["4x", "2x", "1x"])
        self.assertEqual(list(mod.INK_SETS), ["4x", "1x"])
        self.assertEqual(list(mod.DRAFTERS), ["plain", "mtp", "dflash"])
        self.assertEqual(list(mod.INK_DRAFTERS), ["plain", "dspark"])
        self.assertEqual(list(mod.MODELS), ["", "fp8_", "inkling_"])
        self.assertEqual(mod.DFLASH_ENV, {"TENYAK_DFLASH": "models/dflash2"})
        self.assertEqual(mod.DFLASH_MTP_ENV, {"TENYAK_DFLASH": "models/dflash2", "TENYAK_MTP": "1"})
        self.assertEqual(mod.DFLASH_FP8_ENV, {"TENYAK_DFLASH_FP8": "1"})
        self.assertEqual(mod.KV_DTYPES, ["fp8", "nvfp4"])
        self.assertEqual(mod.INK_KV_DTYPES, ["fp8"])
        self.assertEqual(mod.HOLDER_GIB, {mod.MODEL: 68, mod.FP8_MODEL: 37})
        self.assertEqual(mod.HOLDER_TAG, {mod.MODEL: "bf16", mod.FP8_MODEL: "fp8"})
        self.assertEqual(mod.EXACT_HELD, {mod.MODEL: False, mod.FP8_MODEL: True})
        self.assertEqual(mod.TINY_MODELS, ["tools/oracle/tiny-model-stacked", "tools/oracle/tiny-model-mtp",
                                           "tools/oracle/tiny-model"])
        self.assertEqual(mod.TINY_INKLING, "tools/oracle/tiny-inkling2")
        # the preflight's fixtures and the builders' item counts are unchanged
        self.assertEqual([len(mod.NEEDS[s]) for s in mod.STAGES], [30, 11, 4, 11, 11, 7, 10, 14, 10])
        self.assertEqual(sorted(mod.NEEDS["perf"]), sorted([
            "models/qwen4-35b-a3b", "tools/coldcache", "models/dflash2", "refdata/prompts/essay.txt",
            "bench/prompts/agent-edit-rs.ids", "bench/prompts/agent-write.ids", "bench/prompts/agent-fresh.ids",
            "bench/prompts/agent-edit-rs.json", "bench/prompts/agent-write.json", "bench/prompts/agent-fresh.json"]))
        self.assertEqual(sorted(mod.NEEDS["fast"]), sorted([
            "tools/oracle/tiny-model-stacked", "tools/oracle/goldens/tiny-bf16", "tools/oracle/goldens/tiny-fp32",
            "tools/oracle/tiny-model-mtp", "tools/oracle/goldens/tiny-mtp", "refdata/tiny-tokenizer",
            "refdata/prompts/prompt-16k.txt", "tools/oracle/tiny-inkling2",
            "tools/oracle/goldens/tiny-dspark/dspark_ref.safetensors",
            "tools/oracle/goldens/tiny-inkling2-fp32-w4a4", "tools/oracle/goldens/tiny-inkling2-bf16-w4a4"]))
        g = mod.Gate.__new__(mod.Gate)
        g.dir = "<run>"
        # #71 (c1846ce) added the two `hccheck small-coded` rows to `tiny_items` and one
        # `hccheck small-coded quick` row to each sanitizer list; #92 added the knob registry's
        # own Python tests to `unit_items`; #126 gated ltcheck, moedcheck, qsatccheck, skinnyfp8
        # and ngramcheck; #95 added tiny Inkling's 23 rows
        self.assertEqual([len(g.unit_items()), len(g.tiny_items()), len(g.gpu_test_items()), len(g.cpu_items())],
                         [9, 70, 3, 6])
        self.assertEqual((len(mod.SANITIZE_MEMCHECK), len(mod.SANITIZE_RACECHECK)), (26, 13))
        self.assertEqual(len(mod.MULTI_KEYS), 22)
        # the mixed-load workload (#105), its gated keys, their tolerances and drafter env
        self.assertEqual(mod.MIXED, c["mixed"])
        self.assertEqual(mod.MIXED["long_len"], 65536)
        self.assertEqual(sorted(mod.MIXED_KEYS), sorted(k for p in c["presets"].values() for k in p["mixed"]))
        self.assertEqual(mod.MIXED_TOL, gm.mixed_tol(c))
        self.assertEqual(mod.MIXED_ENV, {"": {"TENYAK_DFLASH": "models/dflash2"},
                                         "fp8_": {"TENYAK_DFLASH": "models/dflash2"}, "inkling_": {}})

    def test_pinned_models_presets_and_published_floors(self):
        """The three daily presets and the six published maxima: deleting both sides
        of a pair, or lowering a floor, cannot pass unnoticed."""
        c = self.catalog()
        self.assertEqual(sorted(c["models"]), ["inkling", "qwen_bf16", "qwen_fp8"])
        self.assertEqual(sorted(c["presets"]), ["inkling", "qwen_bf16", "qwen_fp8"])
        published = {"qwen_bf16": (327680, 655360), "qwen_fp8": (720896, 1048576), "inkling": (524288, 917504)}
        for mid, (bf16, fp8) in published.items():
            p = c["presets"][mid]
            self.assertEqual(p["model"], mid)
            self.assertEqual(p["slots"], 4)
            self.assertEqual(p["min_mem_available_gib"], 8)
            self.assertEqual(p["max_context_tokens"], {"bf16": bf16, "fp8": fp8})

    def test_manifest_metrics_are_exactly_the_baseline_keys(self):
        """43 declared speed metrics plus the 9 boot metrics perf measures: the whole
        of bench/baseline.json, with nothing orphaned and nothing missing."""
        c = self.catalog()
        with open(os.path.join(REAL_ROOT, "bench/baseline.json")) as f:
            baseline = set(json.load(f)["metrics"])
        speed = {k for mid in c["model_order"] for k in gm.speed_keys(c, mid)}
        boot = {k for mid in c["model_order"] for k in gm.boot_keys(c, mid)}
        self.assertEqual((len(speed), len(boot)), (43, 9))
        self.assertEqual(speed | boot, baseline)

    def test_mixed_tolerances_are_the_manifests(self):
        """Thresholds live only in bench/models.toml: every mixed key in the recorded
        baseline carries exactly the manifest's `mixed_tol_pct`."""
        c = self.catalog()
        tol = gm.mixed_tol(c)
        with open(os.path.join(REAL_ROOT, "bench/baseline.json")) as f:
            metrics = json.load(f)["metrics"]
        self.assertEqual(len(tol), 9)
        for k, v in tol.items():
            self.assertIn(k, metrics, k)
            self.assertEqual(metrics[k]["tol_pct"], v, k)
            self.assertFalse(metrics[k]["higher_is_better"], k)

    def test_mixed_schema(self):
        """The one `[mixed]` workload, and per preset the exact gated metrics, a drafter
        the checkpoint has, and one finite tolerance in (0, 50] per gated metric."""
        c = self.catalog()
        mx = c["mixed"]
        self.assertEqual(sorted(mx), sorted(["agents", "long", "long_len", "long_after", "long_decode", "decode",
                                             "row_budget", "prefill_chunk", "passes"]))
        self.assertEqual((mx["long_len"], mx["long_after"], mx["long_decode"], mx["decode"]), (65536, 16, 32, 896))
        self.assertEqual((mx["row_budget"], mx["prefill_chunk"]), (16384, 1024))
        self.assertEqual(len(mx["agents"]), 3)
        for mid, p in c["presets"].items():
            pre = c["models"][mid]["prefix"]
            self.assertEqual(p["mixed"], [f"{pre}mixed_itl_p99_ms", f"{pre}mixed_itl_mean_ms",
                                          f"{pre}mixed_ttft_long_ms"])
            self.assertIn(p["mixed_drafter"], c["models"][mid]["drafters"])
            self.assertEqual(sorted(p["mixed_tol_pct"]), ["itl_mean", "itl_p99", "ttft_long"])
        # an integer tolerance is a number: normalized to a float
        raw = self.raw()
        raw["presets"]["qwen_bf16"]["mixed_tol_pct"] = {"itl_p99": 5, "itl_mean": 3, "ttft_long": 5}
        got = gm._validate(raw)["presets"]["qwen_bf16"]["mixed_tol_pct"]
        self.assertEqual(got, {"itl_p99": 5.0, "itl_mean": 3.0, "ttft_long": 5.0})
        # the A/A rule may gate p95 instead of the mean
        raw = self.raw()
        raw["presets"]["qwen_bf16"]["mixed"] = ["mixed_itl_p99_ms", "mixed_itl_p95_ms", "mixed_ttft_long_ms"]
        raw["presets"]["qwen_bf16"]["mixed_tol_pct"] = {"itl_p99": 5.0, "itl_p95": 4.0, "ttft_long": 5.0}
        self.assertEqual(gm._validate(raw)["presets"]["qwen_bf16"]["mixed"], raw["presets"]["qwen_bf16"]["mixed"])

        def no_mixed(r):
            del r["mixed"]

        def wrong_name(r):
            r["presets"]["qwen_bf16"]["mixed"][2] = "mixed_itl_p50_ms"

        def wrong_prefix(r):
            r["presets"]["qwen_bf16"]["mixed"][0] = "fp8_mixed_itl_p99_ms"

        def both_summaries(r):
            r["presets"]["qwen_bf16"]["mixed"].append("mixed_itl_p95_ms")
            r["presets"]["qwen_bf16"]["mixed_tol_pct"]["itl_p95"] = 4.0

        def no_p99(r):
            r["presets"]["qwen_bf16"]["mixed"][0] = "mixed_itl_p95_ms"
            r["presets"]["qwen_bf16"]["mixed_tol_pct"] = {"itl_p95": 4.0, "itl_mean": 3.0, "ttft_long": 5.0}

        def bad_drafter(r):
            r["presets"]["qwen_bf16"]["mixed_drafter"] = "dspark"

        def tol(v):
            def f(r):
                r["presets"]["qwen_bf16"]["mixed_tol_pct"]["itl_p99"] = v
            return f

        def missing_tol(r):
            del r["presets"]["qwen_bf16"]["mixed_tol_pct"]["itl_mean"]

        def big_chunk(r):
            r["mixed"]["prefill_chunk"] = 32768

        def zero_passes(r):
            r["mixed"]["passes"] = 0

        cases = [
            ("no [mixed] table", no_mixed, "mixed"),
            ("a metric that is not gated", wrong_name, "presets.qwen_bf16.mixed[2]"),
            ("another checkpoint's prefix", wrong_prefix, "presets.qwen_bf16.mixed[0]"),
            ("both the mean and p95", both_summaries, "presets.qwen_bf16.mixed"),
            ("no p99", no_p99, "presets.qwen_bf16.mixed"),
            ("a drafter the checkpoint does not have", bad_drafter, "presets.qwen_bf16.mixed_drafter"),
            ("a zero tolerance", tol(0), "presets.qwen_bf16.mixed_tol_pct.itl_p99"),
            ("a tolerance above 50%", tol(51), "presets.qwen_bf16.mixed_tol_pct.itl_p99"),
            ("a boolean tolerance", tol(True), "presets.qwen_bf16.mixed_tol_pct.itl_p99"),
            ("a NaN tolerance", tol(float("nan")), "presets.qwen_bf16.mixed_tol_pct.itl_p99"),
            ("a missing tolerance", missing_tol, "presets.qwen_bf16.mixed_tol_pct"),
            ("a prefill chunk above the row budget", big_chunk, "mixed.prefill_chunk"),
            ("no timed pass", zero_passes, "mixed.passes"),
        ]
        for name, mutate, needle in cases:
            with self.subTest(name):
                raw = self.raw()
                mutate(raw)
                self.assert_rejected(raw, needle)

    def test_mixed_agent_paths_must_be_tracked(self):
        """An agent prompt outside `refdata/` has to be in the Git index and on disk."""
        c = self.catalog()
        bad = copy.deepcopy(c)
        bad["mixed"]["agents"][0] = "bench/prompts/agent-vanished.ids"
        with self.assertRaises(gm.ManifestError) as x:
            gm.validate_tracked(REAL_ROOT, bad)
        self.assertIn("bench/prompts/agent-vanished.ids", str(x.exception))
        # the real ones are: the .ids and, for a json-source checkpoint, the .json sibling
        paths = gm.required_paths(c)
        for p in c["mixed"]["agents"]:
            self.assertIn(p, paths)
            self.assertIn(p.removesuffix(".ids") + ".json", paths)
        self.assertIn(c["mixed"]["long"], paths)

    def test_tracked_paths(self):
        c = self.catalog()
        gm.validate_tracked(REAL_ROOT, c)  # every referenced path is in the index and on disk
        idx = gm.git_index(REAL_ROOT)
        for p in gm.required_paths(c):
            if p.startswith(gm.EXTERNAL):
                continue
            self.assertTrue(p in idx or any(t.startswith(p + "/") for t in idx), p)

    def test_missing_tracked_fixture(self):
        """A file that is in the index but not on disk (inside a still-present tiny
        directory, and as a required file), and a misspelled untracked path, are all
        rejected by name."""
        c = self.catalog()
        idx = gm.git_index(REAL_ROOT)
        vanished = "tools/oracle/tiny-inkling2/vanished.json"
        self.assertFalse(os.path.exists(os.path.join(REAL_ROOT, vanished)))
        with self.assertRaises(gm.ManifestError) as x:
            gm.validate_tracked(REAL_ROOT, c, index=idx | {vanished})
        self.assertIn(vanished, str(x.exception))
        self.assertIn("under tools/oracle/tiny-inkling2", str(x.exception))
        self.assertIn(gm.MANIFEST, str(x.exception))
        bad = copy.deepcopy(c)
        bad["fixtures"]["essay_txt"] = "bench/prompts/vanished.txt"
        with self.assertRaises(gm.ManifestError) as x:
            gm.validate_tracked(REAL_ROOT, bad, index=idx | {"bench/prompts/vanished.txt"})
        self.assertIn("bench/prompts/vanished.txt", str(x.exception))
        bad = copy.deepcopy(c)
        bad["tiny"]["qwen"]["paths"]["stacked"] = "tools/oracle/tiny-model-stackedd"
        with self.assertRaises(gm.ManifestError) as x:
            gm.validate_tracked(REAL_ROOT, bad)
        self.assertIn("tools/oracle/tiny-model-stackedd", str(x.exception))

    def test_removed_model(self):
        """A broken cross-reference and a clean removal from every section: the first
        is a manifest error, the second is caught by the gate's projection (exit 2,
        never a KeyError) and by the pinned pairs."""
        text = self.manifest_text()
        root = self.scratch(text.replace("[models.inkling]", "[models.removed]"))
        with self.assertRaises(gm.ManifestError) as x:
            gm.load_models(root)
        self.assertIn(gm.MANIFEST, str(x.exception))
        self.assertIn("inkling", str(x.exception))
        raw = self.raw()
        del raw["models"]["inkling"], raw["presets"]["inkling"]
        raw["model_order"].remove("inkling")
        raw["perf_order"].remove("inkling")
        c = gm._validate(raw)  # generic validation is happy: nothing refers to it any more
        self.assertNotIn("inkling", c["models"])
        self.assertNotEqual(sorted(c["presets"]), ["inkling", "qwen_bf16", "qwen_fp8"])
        mod = gate_module()
        with self.assertRaises(gm.ManifestError) as x:
            mod._project(c)
        self.assertIn(gm.MANIFEST, str(x.exception))
        self.assertIn("models.inkling", str(x.exception))

    def test_schema_rejects(self):
        """Every one of these is a manifest error that names the offending key."""
        def mtp_env(r):
            r["drafters"]["mtp"]["env"] = {"TENYAK_API_KEY": "s3cret"}

        def unknown_metric(r):
            r["presets"]["qwen_bf16"]["decode"] = ["decode_16k_ms", "decode_64k_ms"]

        def bad_kv(r):
            r["models"]["inkling"]["kv_dtypes"] = ["bf16", "int4"]

        def low_floor(r):
            r["presets"]["qwen_bf16"]["min_mem_available_gib"] = 7

        def bad_quality(r):
            r["presets"]["inkling"]["quality"].append("real.nope")

        def bad_stage(r):
            r["models"]["inkling"]["stages"].append("nope")

        def stages_out_of_order(r):
            r["models"]["qwen_bf16"]["stages"] = ["fast", "unit", "cpu", "sanitize", "correct", "exact", "perf"]

        def not_plain_first(r):
            r["models"]["inkling"]["drafters"] = ["dspark", "plain"]

        def wrong_stream_count(r):
            r["prompt_sets"]["4x"] = r["prompt_sets"]["4x"][:3]

        def traversal(r):
            r["models"]["inkling"]["path"] = "models/../inkling-2-mini"

        def missing_from_order(r):
            r["model_order"].remove("inkling")

        def no_primary(r):
            r["models"]["qwen_bf16"]["primary"] = False

        def duplicate_prefix(r):
            r["models"]["qwen_fp8"]["prefix"] = "inkling_"

        def unknown_key(r):
            r["models"]["inkling"]["nope"] = 1

        def shared_path(r):
            r["models"]["inkling"]["path"] = "models/qwen4-35b-a3b"

        def swap_preset_models(r):
            a, b = r["presets"]["qwen_fp8"], r["presets"]["inkling"]
            a["model"], b["model"] = b["model"], a["model"]

        def no_drafter_env(r):
            del r["drafters"]["mtp"]["env"]

        def list_tiny(r):
            r["models"]["inkling"]["tiny"] = ["qwen"]

        def list_oracles(r):
            r["models"]["inkling"]["oracles"] = ["inkling"]

        def list_tag(r):
            r["models"]["inkling"]["holder"]["tag"] = []

        def held_without_holder(r):
            r["models"]["inkling"]["holder"]["exact"] = True

        def bad_version(r):
            r["version"] = 2

        cases = [
            ("perf_order is not a permutation of model_order",
             lambda r: r.__setitem__("perf_order", ["qwen_bf16", "inkling"]), "perf_order"),
            ("a secret-named drafter override", mtp_env, "drafters.mtp.env.TENYAK_API_KEY"),
            ("an unknown speed metric", unknown_metric, "presets.qwen_bf16.decode"),
            ("an unsupported KV dtype", bad_kv, "models.inkling.kv_dtypes"),
            ("a 7 GiB memory floor", low_floor, "presets.qwen_bf16.min_mem_available_gib"),
            ("a quality ID that is not a matrix row", bad_quality, "presets.inkling.quality"),
            ("an unknown stage", bad_stage, "models.inkling.stages"),
            ("stages out of order", stages_out_of_order, "models.qwen_bf16.stages"),
            ("drafters that do not start with plain", not_plain_first, "models.inkling.drafters"),
            ("a set whose name is not its stream count", wrong_stream_count, "prompt_sets.4x"),
            ("a path with traversal", traversal, "models.inkling.path"),
            ("a model missing from model_order", missing_from_order, "model_order"),
            ("no primary checkpoint", no_primary, "models"),
            ("two checkpoints with one metric prefix", duplicate_prefix, "is already used by qwen_fp8"),
            ("an unknown key", unknown_key, "models.inkling.nope"),
            ("two checkpoints with one path", shared_path, "models.inkling.path"),
            ("a preset that is not named for its checkpoint", swap_preset_models, "presets.qwen_fp8.model"),
            ("a drafter without env", no_drafter_env, "drafters.mtp.env"),
            ("a tiny reference that is not a string", list_tiny, "models.inkling.tiny"),
            ("an oracles reference that is not a string", list_oracles, "models.inkling.oracles"),
            ("a holder tag that is not a string", list_tag, "models.inkling.holder.tag"),
            ("held exactness without a holder", held_without_holder, "models.inkling.holder.exact"),
            ("another manifest version", bad_version, "version"),
        ]
        for name, mutate, needle in cases:
            with self.subTest(name):
                raw = self.raw()
                mutate(raw)
                self.assert_rejected(raw, needle)

    def test_unreadable_manifest(self):
        root = os.path.join(self.base, "empty")
        os.makedirs(root)
        with self.assertRaises(gm.ManifestError) as x:
            gm.load_models(root)
        self.assertIn(gm.MANIFEST, str(x.exception))
        with self.assertRaises(gm.ManifestError) as x:
            gm.load_models(self.scratch("version = = 1\n"))
        self.assertIn("not valid TOML", str(x.exception))

    # ---- the matrix ------------------------------------------------------
    def test_matrix_states(self):
        """PASS, FAIL, not run and not applicable, from synthetic tuples only."""
        fwd = [("fast", n, True, "ok") for n in ("forwardcheck tiny", "forwardcheck tiny, coded",
                                                 "forwardcheck tiny per-expert")]
        cells, m = self.cells(fwd)
        self.assertEqual(m["models"], ["qwen_bf16", "qwen_fp8", "inkling"])
        # a shared-by-arch row lights both Qwen checkpoints from one fixture run
        self.assertEqual(cells["fast.tiny_forward"]["cells"]["qwen_bf16"], gm.PASS)
        self.assertEqual(cells["fast.tiny_forward"]["cells"]["qwen_fp8"], gm.PASS)
        self.assertEqual(cells["fast.tiny_forward"]["cells"]["inkling"], gm.NOT_RUN)
        self.assertIn("(shared by arch)", cells["fast.tiny_forward"]["label"])
        # a check no fixture runs yet is a visible gap, not a silent one
        self.assertEqual(cells["fast.tiny_graph"]["cells"]["qwen_bf16"], gm.NOT_RUN)
        # structural exclusions, with a reason
        self.assertEqual(cells["kv.nvfp4.nll"]["cells"]["inkling"], gm.NA)
        self.assertIn("nvfp4", cells["kv.nvfp4.nll"]["na"]["inkling"])
        self.assertEqual(cells["fast.qsa_selects"]["cells"]["inkling"], gm.NA)
        self.assertEqual(cells["fast.inkling_kernels"]["cells"]["qwen_bf16"], gm.NA)
        # a failure wins, duplicates included
        cells, _ = self.cells(fwd + [("fast", "forwardcheck tiny", False, "rc=1")])
        self.assertEqual(cells["fast.tiny_forward"]["cells"]["qwen_bf16"], gm.FAIL)
        # a partial group is not a pass
        cells, _ = self.cells(fwd[:2])
        self.assertEqual(cells["fast.tiny_forward"]["cells"]["qwen_bf16"], gm.NOT_RUN)
        # the same label in another stage is another row's evidence
        cells, _ = self.cells([("correct", "fp8 KV: NLL vs bf16 KV", True, "ok")])
        self.assertEqual(cells["kv.fp8.nll"]["cells"]["qwen_bf16"], gm.PASS)
        self.assertEqual(cells["kv.fp8.nll"]["cells"]["inkling"], gm.NOT_RUN)
        cells, _ = self.cells([("inkling", "fp8 KV: NLL vs bf16 KV", True, "ok")])
        self.assertEqual(cells["kv.fp8.nll"]["cells"]["inkling"], gm.PASS)
        self.assertEqual(cells["kv.fp8.nll"]["cells"]["qwen_bf16"], gm.NOT_RUN)
        # --faults alone: only Inkling's own row ran
        cells, _ = self.cells([("fast", "prefixcheck tiny Inkling faults", True, "faults: all 6 sections passed")])
        self.assertEqual(cells["fast.tiny_prefix_faults"]["cells"]["inkling"], gm.PASS)
        self.assertEqual(cells["fast.tiny_prefix_faults"]["cells"]["qwen_bf16"], gm.NOT_RUN)

    def test_matrix_tiny_inkling(self):
        """Tiny Inkling's rows (#95): every cell they fill is PASS, the Qwen cells of
        the same rows are unchanged, and a missing row leaves a visible gap."""
        ink = [("fast", n, True, "ok") for n in (
            "forwardcheck tiny Inkling", "schedcheck tiny Inkling", "schedcheck tiny Inkling invariants",
            "prefixcheck tiny Inkling", "prefixcheck tiny Inkling pooled KV",
            "forkcheck tiny Inkling", "forkcheck tiny Inkling pooled KV", "kvpoolcheck tiny Inkling",
            "graphcheck tiny Inkling", "graphcheck tiny Inkling, fp8 KV",
            "rowinv tiny Inkling T=8", "rowinv tiny Inkling T=16", "rowinv tiny Inkling T=16, fp8 KV",
            "detcheck tiny Inkling T=1", "detcheck tiny Inkling T=8", "detcheck tiny Inkling T=16",
            "detcheck tiny Inkling T=20", "detcheck tiny Inkling T=400", "detcheck tiny Inkling T=400, fp8 KV",
            "schedcheck tiny Inkling, fp8 KV", "prefixcheck tiny Inkling pooled, fp8 KV",
            "forkcheck tiny Inkling, fp8 KV", "kvpoolcheck tiny Inkling, fp8 KV")]
        ink += [("sanitize", n, True, "0 errors") for n in (
            "memcheck forwardcheck tiny Inkling", "memcheck schedcheck tiny Inkling",
            "memcheck forkcheck tiny Inkling", "memcheck prefixcheck tiny Inkling pooled, fp8 KV",
            "racecheck forwardcheck tiny Inkling")]
        cells, _ = self.cells(ink)
        for rid in ("fast.tiny_forward", "fast.tiny_sched", "fast.tiny_prefix", "fast.tiny_fork",
                    "fast.tiny_pool", "fast.tiny_graph", "fast.tiny_rowinv", "fast.tiny_detcheck",
                    "fast.tiny_kv.fp8", "sanitize.memcheck_forward", "sanitize.memcheck_sched",
                    "sanitize.memcheck_fork", "sanitize.memcheck_prefix.fp8", "sanitize.racecheck_forward"):
            self.assertEqual(cells[rid]["cells"]["inkling"], gm.PASS, rid)
        # the Qwen cells of the same rows are untouched by the Inkling evidence
        for rid in ("fast.tiny_forward", "fast.tiny_sched", "fast.tiny_prefix", "fast.tiny_fork",
                    "fast.tiny_pool", "fast.tiny_graph", "fast.tiny_rowinv", "fast.tiny_detcheck",
                    "fast.tiny_kv.fp8"):
            self.assertEqual(cells[rid]["cells"]["qwen_bf16"], gm.NOT_RUN, rid)
        # one detcheck T missing leaves the whole row a gap rather than a pass
        cells, _ = self.cells([c for c in ink if c[1] != "detcheck tiny Inkling T=20"])
        self.assertEqual(cells["fast.tiny_detcheck"]["cells"]["inkling"], gm.NOT_RUN)
        # nvfp4 is not a published KV format of Inkling
        self.assertEqual(cells["fast.tiny_kv.nvfp4"]["cells"]["inkling"], gm.NA)
        self.assertIn("nvfp4", cells["fast.tiny_kv.nvfp4"]["na"]["inkling"])
        # the MTP rows are Qwen4's drafter only: NA for Inkling, still applicable for Qwen
        for rid in ("fast.tiny_mtp", "sanitize.memcheck_mtp", "sanitize.racecheck_mtp"):
            self.assertEqual(cells[rid]["cells"]["inkling"], gm.NA, rid)
            self.assertIn("mtp is not a drafter", cells[rid]["na"]["inkling"], rid)
            self.assertIsNone(cells[rid]["na"].get("qwen_bf16"), rid)
            self.assertIsNone(cells[rid]["na"].get("qwen_fp8"), rid)
        self.assertEqual(cells["fast.tiny_mtp"]["cells"]["qwen_bf16"], gm.NOT_RUN)  # nothing ran it

    def test_matrix_exact_and_reference_proof(self):
        """A re-seeded reference or an allowed drift proves nothing; a failure-only
        plain label still fails the cell but is never required for a pass."""
        drafters = [("exact", f"{d} 4x == plain", True, "4 streams identical") for d in ("mtp", "dflash")]
        cells, _ = self.cells([("exact", "plain 4x vs reference", True, "identical tokens")] + drafters)
        self.assertEqual(cells["exact.4x"]["cells"]["qwen_bf16"], gm.PASS)
        self.assertEqual(cells["exact.4x"]["cells"]["inkling"], gm.NOT_RUN)  # its own stage did not run
        for detail in ("reference (re)recorded", "plain output DRIFTED from the reference (allowed)"):
            cells, _ = self.cells([("exact", "plain 4x vs reference", True, detail)] + drafters)
            self.assertEqual(cells["exact.4x"]["cells"]["qwen_bf16"], gm.NOT_RUN, detail)
        cells, _ = self.cells([("exact", "plain 4x vs reference", True, "identical tokens")] + drafters
                              + [("exact", "multibench 4x plain", False, "rc=1: cold load")])
        self.assertEqual(cells["exact.4x"]["cells"]["qwen_bf16"], gm.FAIL)
        cells, _ = self.cells([("exact", "plain 4x vs reference", True, "identical tokens"),
                               ("exact", "mtp 4x == plain", True, "ok")])
        self.assertEqual(cells["exact.4x"]["cells"]["qwen_bf16"], gm.NOT_RUN)  # dflash is missing
        cells, _ = self.cells([("correct", "fp8 KV: multibench 2x plain", False, "rc=1"),
                               ("correct", "fp8 KV: mtp 2x == plain", True, "ok"),
                               ("correct", "fp8 KV: dflash 2x == plain", True, "ok")])
        self.assertEqual(cells["kv.fp8.spec"]["cells"]["qwen_bf16"], gm.FAIL)

    def test_matrix_perf_rows(self):
        """Only ok and ok (A/B) pass; a filtered, new or unmeasured metric stays unverified."""
        def row(name, status):
            return (name, 1.0, 1.0, 0.0, 2.0, status, "")

        cells, _ = self.cells([], [row("decode_8k_ms", "ok")])
        self.assertEqual(cells["perf.decode_8k"]["cells"]["qwen_bf16"], gm.PASS)
        self.assertEqual(cells["perf.decode_8k"]["cells"]["qwen_fp8"], gm.NOT_RUN)
        cells, _ = self.cells([], [row("decode_8k_ms", "ok (A/B)")])
        self.assertEqual(cells["perf.decode_8k"]["cells"]["qwen_bf16"], gm.PASS)
        for status in ("new", "SUSPECT"):
            cells, _ = self.cells([], [row("decode_8k_ms", status)])
            self.assertEqual(cells["perf.decode_8k"]["cells"]["qwen_bf16"], gm.NOT_RUN, status)
        for status in ("FAIL", "REGRESSION"):
            cells, _ = self.cells([], [row("decode_8k_ms", status)])
            self.assertEqual(cells["perf.decode_8k"]["cells"]["qwen_bf16"], gm.FAIL, status)
        cells, _ = self.cells([], [])
        self.assertEqual(cells["perf.decode_8k"]["cells"]["qwen_bf16"], gm.NOT_RUN)
        # an exact-only run cannot turn perf green
        cells, _ = self.cells([("exact", "plain 4x vs reference", True, "identical tokens")])
        self.assertEqual(cells["perf.multi.4x"]["cells"]["qwen_bf16"], gm.NOT_RUN)
        # one multi row needs every drafter's metric
        cells, _ = self.cells([], [row("multi_4x_plain_tps", "ok"), row("multi_4x_mtp_tps", "ok")])
        self.assertEqual(cells["perf.multi.4x"]["cells"]["qwen_bf16"], gm.NOT_RUN)
        # the mixed-load row needs all three of a preset's gated metrics
        mixed = ("mixed_itl_p99_ms", "mixed_itl_mean_ms", "mixed_ttft_long_ms")
        cells, _ = self.cells([], [row(k, "ok") for k in mixed])
        self.assertEqual(cells["perf.mixed"]["cells"]["qwen_bf16"], gm.PASS)
        self.assertEqual(cells["perf.mixed"]["cells"]["inkling"], gm.NOT_RUN)
        cells, _ = self.cells([], [row(k, "ok") for k in mixed[:2]])
        self.assertEqual(cells["perf.mixed"]["cells"]["qwen_bf16"], gm.NOT_RUN)
        cells, _ = self.cells([], [row(k, "ok") for k in mixed[:2]] + [row(mixed[2], "REGRESSION")])
        self.assertEqual(cells["perf.mixed"]["cells"]["qwen_bf16"], gm.FAIL)
        self.assertIn("ITL p99", cells["perf.mixed"]["label"])

    def test_matrix_ids_match_the_presets(self):
        c = self.catalog()
        ids = {r["id"] for r in gm.matrix_rows(c)}
        for pid, p in c["presets"].items():
            for q in p["quality"]:
                self.assertIn(q, ids, f"{pid}: {q}")
        # every quality ID is a row some model can produce evidence for
        rows = {r["id"]: r for r in gm.matrix_rows(c)}
        for pid, p in c["presets"].items():
            for q in p["quality"]:
                self.assertTrue(rows[q]["cells"][p["model"]]["evidence"], f"{pid}: {q} has no evidence")

    # ---- the report ------------------------------------------------------
    def test_report_writer(self):
        """The matrix lands before `## time`, the legacy fields are untouched, and a
        secret never reaches the report."""
        c = self.catalog()
        os.environ["TENYAK_API_KEY"] = "s3cret-value"
        args = types.SimpleNamespace(stages=["fast"], update_baseline=False, merge_baseline=False,
                                    allow_drift=False, base=None, no_build=True, lanes=1, metrics=None,
                                    baseline_file=None, allow_env=True)
        g = self.make_gate(gate_module(), args)
        g.stages, g.cur_stage = ["fast"], "fast"
        g.checks = [("fast", "forwardcheck tiny", True, "12 checks, all passed"),
                    ("fast", "forwardcheck tiny, coded", True, "12 checks, all passed"),
                    ("fast", "forwardcheck tiny per-expert", True, "12 checks, all passed"),
                    ("fast", "prefixcheck tiny Inkling faults", True, "faults: all 6 sections passed")]
        g.metric_rows = [("decode_8k_ms", 1.0, 1.0, 0.0, 2.0, "ok", "")]
        with contextlib.redirect_stdout(io.StringIO()):
            rc = g.finish("abc123456", True, time.time() - 60)
        self.assertEqual(rc, 0)
        report = pathlib.Path(g.dir, "report.md").read_text()
        self.assertIn("## model × check", report)
        self.assertLess(report.index("## model × check"), report.index("## time"))
        self.assertIn("| fast · tiny forwardcheck (shared by arch) | PASS | PASS | not run |", report)
        self.assertNotIn("s3cret-value", report)
        # a secret is anonymous in the report (#92): the registry's projection decides, not #84's
        # regex alone, and the name itself never reaches the report
        self.assertNotIn("TENYAK_API_KEY", report)
        self.assertIn("secret=<redacted>", report)
        data = json.loads(pathlib.Path(g.dir, "report.json").read_text())
        self.assertEqual(sorted(data), sorted(["head", "dirty", "ok", "checks", "metrics", "steps", "stage_wall",
                                               "quiet_windows", "ab_metrics", "ab_tagged_steps", "base_steps",
                                               "env", "model_check_matrix"]))
        self.assertEqual((data["head"], data["dirty"], data["ok"]), ("abc123456", True, True))
        matrix = data["model_check_matrix"]
        self.assertEqual(matrix["models"], c["model_order"])
        self.assertEqual({r["id"] for r in matrix["rows"]}, {r["id"] for r in gm.matrix_rows(c)})
        cells = {r["id"]: r["cells"] for r in matrix["rows"]}
        self.assertEqual(cells["fast.tiny_forward"], {"qwen_bf16": "PASS", "qwen_fp8": "PASS", "inkling": "not run"})
        self.assertEqual(cells["perf.decode_8k"]["qwen_bf16"], "PASS")
        self.assertNotIn("s3cret-value", json.dumps(data))
        # a run without a mixed measurement keeps today's key set and sections ...
        self.assertNotIn("mixed", data)
        self.assertNotIn("## mixed load", report)
        # ... and one with it adds both
        g.mixed_detail = {"": {"overlap": {"p50": 100.0, "p95": 450.0, "p99": 500.0, "mean": 250.0, "n": 390},
                               "alone": {"p50": 70.0, "p95": 90.0, "p99": 100.0, "mean": 71.0, "n": 1536},
                               "whole": {"p50": 90.0, "p95": 400.0, "p99": 480.0, "mean": 200.0, "n": 1500},
                               "agents_ttft": {"p50": 300.0, "p95": 310.0, "p99": 320.0, "n": 3},
                               "long_ttft_ms": 21000.0, "queue_max_ms": 1.0, "min_avail_gib": 30.12}}
        with contextlib.redirect_stdout(io.StringIO()):
            g.finish("abc123456", True, time.time() - 60)
        data2 = json.loads(pathlib.Path(g.dir, "report.json").read_text())
        self.assertIn("mixed", data2)
        self.assertEqual(data2["mixed"][""]["overlap"]["p99"], 500.0)
        report2 = pathlib.Path(g.dir, "report.md").read_text()
        self.assertIn("## mixed load", report2)
        self.assertIn("| Qwen4 BF16 | 100.0 | 450.0 | 500.0 | 250.0 | 390 | 70.0 | 100.0 | 21000.0 |", report2)

    # ---- the mixed-load row (#105) --------------------------------------
    MIXED_KEYS_BF16 = ("mixed_itl_p99_ms", "mixed_itl_mean_ms", "mixed_ttft_long_ms")
    MIXED_OUT = (
        "mixed: 3 agents (2806/2949/2702 tokens) decode 512 each\n"
        "  pass 1: overlap itl p50 100.0 p95 450.0 p99 500.0 mean 250.0 ms (n=390)\n"
        "mixed alone: itl p50 70.0 p95 90.0 p99 100.0 mean 71.0 ms (n=1536)\n"
        "mixed overlap: itl p50 100.0 p95 450.0 p99 500.0 mean 250.0 ms (n=390)\n"
        "mixed whole: itl p50 90.0 p95 400.0 p99 480.0 mean 200.0 ms (n=1500)\n"
        "mixed agents ttft: p50 300.0 p95 310.0 p99 320.0 ms (n=3)\n"
        "mixed queue: max 1.0 p50 0.5 p95 0.9 p99 1.0 ms (n=4)\n"
        "mixed long: ttft 21000.0 ms (p50 21000.0 p95 21000.0 p99 21000.0 ms (n=1)); tpot 12.0 ms; 2.6 tok/s\n"
        "mixed min avail: 30.12 GiB (n=1234 samples)\n"
        "mixed: agents identical to the agents-only run (3 streams, 512/512/512 tokens)\n")

    def _gate(self, mod, stages=("perf",)):
        """A Gate for this test, built on a **private root** (#168): its run directory and
        the knob policy it reads both stay inside this test's own tree, so nothing here can
        touch -- or later delete -- an outer gate's run directory.  The module is a fresh
        one per call, so pointing its ROOT at the disposable tree is safe."""
        args = types.SimpleNamespace(stages=list(stages), update_baseline=False, merge_baseline=False,
                                     allow_drift=False, base=None, no_build=True, lanes=1, metrics=None,
                                     baseline_file=None, allow_env=False)
        mod.ROOT = self.base
        os.makedirs(os.path.join(self.base, "tools"), exist_ok=True)
        shutil.copy2(os.path.join(REAL_ROOT, mod.KNOB_POLICY), os.path.join(self.base, mod.KNOB_POLICY))
        g = mod.Gate(args)
        g.dir = os.path.join(self.base, "run")
        os.makedirs(os.path.join(g.dir, "logs"), exist_ok=True)
        g.stages, g.stage_at, g.cur_stage = list(stages), 0, stages[-1]
        return g

    def test_gate_mixed_reads_the_gated_metrics(self):
        """`Gate.mixed` parses the pooled overlap line and the long line, requires the
        verdict line, and only the fresh measurement fills the report's numbers."""
        mod = gate_module()
        g = self._gate(mod)
        names = []

        def run(name, cmd, env=None, real=False, timeout=3600, cwd=mod.ROOT, hold="default"):
            names.append(name)
            self.assertIn("--mixed", cmd)
            self.assertIn("--repeat", cmd)
            self.assertEqual(env, mod.MIXED_ENV[""])
            return 0, self.MIXED_OUT

        g.run = run
        self.assertEqual(g.mixed("./target/release", "new", "qwen_bf16"),
                         {"mixed_itl_p99_ms": 500.0, "mixed_itl_mean_ms": 250.0, "mixed_ttft_long_ms": 21000.0})
        self.assertEqual(names, ["mixed new"])
        d = g.mixed_detail[""]
        self.assertEqual((d["overlap"]["n"], d["overlap"]["p99"], d["overlap"]["mean"]), (390, 500.0, 250.0))
        self.assertEqual((d["alone"]["p50"], d["alone"]["p99"]), (70.0, 100.0))
        self.assertEqual((d["long_ttft_ms"], d["queue_max_ms"], d["min_avail_gib"]), (21000.0, 1.0, 30.12))
        # an A/B arm carries the tag in its step name and never overwrites the report's numbers
        g.mixed_detail = {}
        self.assertEqual(g.mixed("./target/release", "ab-base-abc123456", "qwen_bf16")["mixed_itl_p99_ms"], 500.0)
        self.assertEqual(names[-1], "mixed ab-base-abc123456")
        self.assertEqual(g.mixed_detail, {})

    def test_gate_mixed_failure_is_the_row_detail(self):
        """A hard-check failure leaves all three metrics unmeasured and puts the run's own
        verdict in the row -- never `not measured`."""
        mod = gate_module()
        verdict = "rc=1: mixed: agent 0 (x) DIFFERS at token 5 of 512: 1 vs 2"
        g = self._gate(mod)
        g.run = lambda name, cmd, env=None, real=False, timeout=3600, cwd=mod.ROOT, hold="default": (
            1, "mixed: 3 agents\nmixed: agent 0 (x) DIFFERS at token 5 of 512: 1 vs 2")
        self.assertEqual(g.mixed("./target/release", "new", "qwen_bf16"), {k: None for k in self.MIXED_KEYS_BF16})
        self.assertEqual(set(g.metric_fail.values()), {verdict})
        self.assertEqual(g.mixed_detail, {})
        # an A/B arm records its verdict in the A/B map instead
        g.mixed("./target/release", "ab-base-abc", "qwen_bf16")
        self.assertEqual(set(g.metric_fail_ab.values()), {verdict})
        self.assertEqual(set(g.metric_fail.values()), {verdict})
        # rc 0 without the verdict line is a failure too
        g2 = self._gate(mod)
        g2.run = lambda *a, **k: (0, self.MIXED_OUT.replace("mixed: agents identical", "mixed: something else"))
        self.assertEqual(g2.mixed("./target/release", "new", "qwen_bf16"), {k: None for k in self.MIXED_KEYS_BF16})
        # ... and so is a run that printed no summary at all (an old base binary)
        g3 = self._gate(mod)
        g3.run = lambda *a, **k: (0, "pass 1: x = 1.0 tok/s total\n")
        self.assertEqual(g3.mixed("./target/release", "new", "qwen_bf16"), {k: None for k in self.MIXED_KEYS_BF16})

    def test_unmeasured_mixed_row_shows_the_verdict(self):
        mod = gate_module()
        g = self._gate(mod, stages=("exact", "perf"))
        verdict = "rc=1: mixed: agent 0 (x) DIFFERS at token 5 of 512: 1 vs 2"
        g.baseline = {"commit": "base000", "metrics": {k: {"value": 100.0, "higher_is_better": False,
                                                          "tol_pct": 5.0} for k in self.MIXED_KEYS_BF16}}
        g.metrics = {k: None for k in self.MIXED_KEYS_BF16}
        g.metric_fail = {k: verdict for k in self.MIXED_KEYS_BF16}
        g.measure = lambda bin_dir, tag, which=None: {k: None for k in (which or list(g.metrics))}
        with contextlib.redirect_stdout(io.StringIO()):
            g._perf_body()
        rows = {r[0]: r for r in g.metric_rows}
        self.assertEqual([rows[k][5] for k in self.MIXED_KEYS_BF16], ["FAIL"] * 3)
        self.assertEqual([rows[k][6] for k in self.MIXED_KEYS_BF16], [verdict] * 3)
        self.assertEqual(g.ab_metrics, [])  # an unmeasured metric is not re-measured A/B

    def test_ab_groups_a_presets_mixed_metrics(self):
        """Three suspect mixed metrics of one preset are re-measured as one group: two new
        and two base runs, each carrying all three.  A single decode metric keeps its own."""
        mod = gate_module()
        g = self._gate(mod, stages=("exact", "perf"))
        keys = self.MIXED_KEYS_BF16 + ("decode_8k_ms",)
        g.baseline = {"commit": "base000", "metrics": {k: {"value": 100.0, "higher_is_better": False,
                                                          "tol_pct": 5.0, "commit": "base000"} for k in keys}}
        g.metrics = {k: 130.0 for k in keys}  # every metric reads 30% worse
        calls = []

        def measure(bin_dir, tag, which=None):
            calls.append((bin_dir, tag, tuple(which) if which is not None else None))
            return {k: 130.0 for k in (which if which is not None else keys)}

        g.measure = measure
        g.base_bins = lambda metric=None: ("<base bins>", "base000")
        with contextlib.redirect_stdout(io.StringIO()):
            g._perf_body()
        grouped = [c for c in calls if c[2] and len(c[2]) == 3]
        self.assertEqual(len(grouped), 4)
        self.assertEqual([c[1] for c in grouped], ["ab-new", "ab-base-base000"] * 2)
        self.assertEqual(set(grouped[0][2]), set(self.MIXED_KEYS_BF16))
        single = [c for c in calls if c[2] == ("decode_8k_ms",)]
        self.assertEqual(len(single), 4)
        self.assertEqual([c[1] for c in single], ["ab-new", "ab-base-base000"] * 2)
        rows = {r[0]: r for r in g.metric_rows}
        self.assertEqual([rows[k][5] for k in keys], ["ok (A/B)"] * 4)

    def test_ab_failure_note_carries_the_arms_verdict(self):
        """A failed A/B arm's row says so and quotes the arm's own verdict; a failure with
        no verdict has no trailing `: `."""
        mod = gate_module()
        g = self._gate(mod, stages=("exact", "perf"))
        keys = self.MIXED_KEYS_BF16 + ("decode_8k_ms",)
        g.baseline = {"commit": "base000", "metrics": {k: {"value": 100.0, "higher_is_better": False,
                                                          "tol_pct": 5.0, "commit": "base000"} for k in keys}}
        g.metrics = {k: 130.0 for k in keys}

        def measure(bin_dir, tag, which=None):
            ks = which if which is not None else keys
            if tag.startswith("ab-base"):
                for k in ks:
                    if k in mod.MIXED_KEYS:
                        g.metric_fail_ab[k] = "rc=1: mixed: agent 0 (x) DIFFERS at token 5 of 512: 1 vs 2"
                return {k: None for k in ks}
            return {k: 130.0 for k in ks}

        g.measure = measure
        g.base_bins = lambda metric=None: ("<base bins>", "base000")
        with contextlib.redirect_stdout(io.StringIO()):
            g._perf_body()
        rows = {r[0]: r for r in g.metric_rows}
        self.assertEqual(rows["mixed_itl_p99_ms"][5], "FAIL")
        self.assertEqual(rows["mixed_itl_p99_ms"][6],
                         "A/B run failed: rc=1: mixed: agent 0 (x) DIFFERS at token 5 of 512: 1 vs 2")
        self.assertEqual(rows["decode_8k_ms"][6], "A/B run failed")

    def test_write_baseline_uses_the_manifest_tolerance(self):
        """A mixed metric's recorded tolerance comes from bench/models.toml, not from the
        gate's per-kind table, and `--merge-baseline` stamps it with this commit."""
        mod = gate_module()
        g = self._gate(mod)
        g.env_nondefault = False
        g.baseline = {"metrics": {}}
        g.metrics = {"mixed_itl_p99_ms": 500.0, "decode_8k_ms": 12.0}
        base = mod.BASELINE
        mod.BASELINE = "baseline.json"  # the private root, never bench/baseline.json
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                g.write_baseline("abc123456", False, merge=True)
            data = json.loads(pathlib.Path(self.base, "baseline.json").read_text())
        finally:
            mod.BASELINE = base
        tol = gm.mixed_tol(self.catalog())
        self.assertEqual(data["metrics"]["mixed_itl_p99_ms"]["tol_pct"], tol["mixed_itl_p99_ms"])
        self.assertEqual(data["metrics"]["mixed_itl_p99_ms"]["commit"], "abc123456")
        self.assertEqual(data["metrics"]["decode_8k_ms"]["tol_pct"], 2.0)

    # ---- a synthetic fourth checkpoint -----------------------------------
    def probe_catalog(self):
        """A fourth checkpoint that reuses Qwen's recipes: not optional, and it owns no
        exactness stage of its own (Deviation 1), with its own metric prefix.
        (Nothing here touches bench/models.toml.)"""
        raw = self.raw()
        mid = "qwen_probe"
        probe = dict(raw["models"]["qwen_bf16"])
        for k in ("exact_stage", "kv_stage", "kv_spec_set"):
            probe.pop(k)
        probe.update(label="Qwen4 probe", path="models/qwen4-35b-a3b-probe", prefix="probe_", primary=False,
                     optional=False, quantized=False, stages=["fast", "sanitize", "perf"], kv_rows=[],
                     holder={"gib": 0, "tag": "", "exact": False})
        raw["models"][mid] = probe
        preset = dict(raw["presets"]["qwen_bf16"], model=mid, quality=["fast.tiny_forward"])
        preset["decode"] = ["probe_decode_8k_ms", "probe_decode_64k_ms"]
        preset["prefill"] = ["probe_prefill_8k_tps", "probe_prefill_64k_tps"]
        preset["multibench"] = [f"probe_multi_{s}_{d}_tps" for s in ("4x", "2x", "1x")
                                for d in ("plain", "mtp", "dflash")]
        preset["mixed"] = ["probe_mixed_itl_p99_ms", "probe_mixed_itl_mean_ms", "probe_mixed_ttft_long_ms"]
        raw["presets"][mid] = preset
        raw["model_order"].insert(1, mid)
        raw["perf_order"].insert(1, mid)
        return gm._validate(raw), mid

    def test_synthetic_model_reuses_a_recipe(self):
        """A new checkpoint that reuses an existing recipe needs no new row: it is
        discovered, gets its own metric prefix, keeps the prompt order and appears in
        the report's column order.  (Nothing here touches bench/models.toml.)"""
        c, mid = self.probe_catalog()
        self.assertEqual(c["model_order"], ["qwen_bf16", "qwen_probe", "qwen_fp8", "inkling"])
        projected = gate_module()._project(c)
        self.assertEqual(list(projected["MODELS"]), ["", "probe_", "fp8_", "inkling_"])
        self.assertIn("probe_multi_4x_plain_tps", projected["MULTI_KEYS"])
        self.assertEqual(projected["MULTI_KEYS"]["probe_multi_2x_mtp_tps"], ("probe_", "2x", "mtp"))
        self.assertEqual(list(projected["SETS"]), ["4x", "2x", "1x"])
        m = gm.coverage(c, [("fast", "forwardcheck tiny", True, "ok"),
                            ("fast", "forwardcheck tiny, coded", True, "ok"),
                            ("fast", "forwardcheck tiny per-expert", True, "ok")], [])
        self.assertEqual(m["models"], ["qwen_bf16", "qwen_probe", "qwen_fp8", "inkling"])
        cells = {r["id"]: r["cells"] for r in m["rows"]}
        self.assertEqual(cells["fast.tiny_forward"]["qwen_probe"], "PASS")
        self.assertEqual(cells["exact.4x"]["qwen_probe"], "not run")  # it owns no exactness stage
        # the production manifest is untouched: same rows, no probe column
        self.assertEqual({r["id"] for r in gm.matrix_rows(self.catalog())}, {r["id"] for r in gm.matrix_rows(c)})
        self.assertNotIn("qwen_probe", gm.load_models(REAL_ROOT)["models"])

    def test_projection_requires_the_sets_the_recipes_index(self):
        """`kv_dtypes` runs a 2-stream multibench of the primary checkpoint and
        `inkling_kv_fp8` a 4-stream one of Inkling: a manifest that drops either set is
        refused by the projection, not by a KeyError mid-stage.  (The catalog is edited
        after validation: dropping a set trips the kv_spec_set rule first.)"""
        mod = gate_module()
        for mid, drop in (("qwen_bf16", "2x"), ("inkling", "4x")):
            with self.subTest(mid):
                c = gm._validate(self.raw())
                c["models"][mid]["sets"] = [s for s in c["models"][mid]["sets"] if s != drop]
                with self.assertRaises(gm.ManifestError) as x:
                    mod._project(c)
                self.assertIn(f"models.{mid}.sets", str(x.exception))

    def test_measure_measures_a_non_optional_checkpoint(self):
        """Deviation 1 in `measure`: only an optional checkpoint is skipped for a stage
        this run does not have.  A checkpoint that is neither optional nor the primary
        owns no `exact_stage`, and perf measures it like any other (no KeyError)."""
        mod = gate_module()
        c, _ = self.probe_catalog()
        mod.CATALOG = c
        args = types.SimpleNamespace(stages=["perf"], update_baseline=False, merge_baseline=False,
                                    allow_drift=False, base=None, no_build=True, lanes=1, metrics=None,
                                    baseline_file=None, allow_env=False)
        g = self.make_gate(mod, args)
        g.stages, g.stage_at, g.cur_stage = ["perf"], 0, "perf"
        seen = []

        def ctxbench(bin_dir, length, chunk, tag, model=None):
            seen.append(("ctx", tag, model))
            return 1.0, 2.0

        def boot(bin_dir, tag, model=None):
            seen.append(("boot", tag, model))
            return 3.0, 4.0, 5.0

        g.ctxbench, g.boot = ctxbench, boot

        def mixed(bin_dir, tag, mid):
            seen.append(("mixed", tag, mod.CATALOG["models"][mid]["path"]))
            return {k: 7.0 for k in mod.CATALOG["presets"][mid]["mixed"]}

        g.mixed = mixed
        got = g.measure("./target/release", "new")
        self.assertEqual([s[1] for s in seen if s[0] == "ctx"],
                         ["8k new", "64k new", "probe 8k new", "probe 64k new"])
        self.assertEqual([s[1] for s in seen if s[0] == "boot"], ["new", "probe new"])
        # ctx 8k, ctx 64k, mixed, boot -- and mixed runs before boot()'s coldcache
        self.assertEqual([s[0] for s in seen], ["ctx", "ctx", "mixed", "boot"] * 2)
        self.assertEqual([s[2] for s in seen], ["models/qwen4-35b-a3b"] * 4 + ["models/qwen4-35b-a3b-probe"] * 4)
        self.assertEqual(len(got), 20)  # the primary's 10 and the probe's 10
        self.assertEqual(got["probe_decode_8k_ms"], 2.0)
        self.assertEqual(got["probe_mixed_itl_p99_ms"], 7.0)
        self.assertNotIn("inkling_decode_8k_ms", got)  # the optional stages are not in this run
        self.assertNotIn("fp8_decode_8k_ms", got)

    # ---- the real-model recipes ------------------------------------------
    def _replay(self, mod):
        """Run the real-model stages with every step stubbed: the rows they report and
        the argv / env / holder / timeout they ask for."""
        ref = os.path.join(self.base, "ref")
        os.makedirs(ref, exist_ok=True)
        mod.GATE_REF = ref
        stages = ["correct", "exact", "fp8", "inkling", "perf"]
        args = types.SimpleNamespace(stages=stages, update_baseline=False, merge_baseline=False,
                                    allow_drift=False, base=None, no_build=True, lanes=1, metrics=None,
                                    baseline_file=None, allow_env=False)
        g = self.make_gate(mod, args)
        g.dir = os.path.join(self.base, "run")
        os.makedirs(os.path.join(g.dir, "logs"), exist_ok=True)
        g.stages, g.stage_at, g.cur_stage = stages, 0, None
        with open(os.path.join(REAL_ROOT, "bench/baseline.json")) as f:
            g.baseline = json.load(f)
        calls = []

        class Holders:
            def ensure(self, want):
                return None

            def stop(self, *a, **k):
                pass

        g.holders = Holders()
        g.quiet_window = lambda stage: contextlib.nullcontext()

        def run(name, cmd, env=None, real=False, timeout=3600, cwd=REAL_ROOT, hold="default"):
            calls.append((name, tuple(cmd), tuple(sorted((env or {}).items())), real, hold, timeout))
            if "--save" in cmd:
                target = cmd[cmd.index("--save") + 1]
                if target.endswith((".txt", ".json")):
                    pathlib.Path(target).touch()
                else:
                    os.makedirs(target, exist_ok=True)
                    pathlib.Path(target, "out.txt").write_text("tokens\n")
            prog = " ".join(cmd)
            if "multibench" in prog:
                return 0, ("pass 1: x = 1.0 tok/s total\npass 2: x = 2.0 tok/s total\n"
                           + "identical over 300 tokens\n" * 8)
            if "nllcheck" in prog:
                return 0, ("argmax agree 6000/6144, mean NLL 1.0 vs 1.1 (+0.0010), mean |dNLL| 0.010\n"
                           "kld: 768 positions, mean 1.0e-2, p99 1.0e-1, captured mass 0.990000\n"
                           "decoded tail: argmax agree 250/256, mean dNLL +0.0010, mean |dNLL| 0.010\n"
                           "decoded tail kld: 256 positions, mean 1.0e-2, p99 1.0e-1, captured mass 0.990000\n")
            if cmd[0] == "cargo":
                return 0, "test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n"
            return 0, ""

        g.run = run
        measured = []

        def measure(bin_dir, tag, which=None):
            measured.append((bin_dir, tag, None if which is None else tuple(which)))
            keys = set(g.baseline["metrics"]) if which is None else set(which)
            return {k: g.baseline["metrics"][k]["value"] for k in keys if k in g.baseline["metrics"]}

        g.measure = measure
        with contextlib.redirect_stdout(io.StringIO()):
            g.stage_correct()
            g.cur_stage, g.stage_at = "exact", 1
            g.stage_exact()
            g.cur_stage, g.stage_at = "fp8", 2
            g.stage_fp8()
            g.cur_stage, g.stage_at = "inkling", 3
            g.stage_inkling()
            g.metrics = {k: v["value"] for k, v in g.baseline["metrics"].items()}
            g.cur_stage, g.stage_at = "perf", 4
            g.stage_perf()
        return [(s, n) for s, n, _, _ in g.checks], calls, measured

    def test_real_model_recipes_are_unchanged(self):
        """The real-model stages' rows, order, argv, env overrides, holder and timeout
        are exactly what main ran (frozen at c1846ce), and every (stage, check) the
        matrix expects is a row the gate really produces."""
        rows, calls, measured = self._replay(gate_module())
        self.assertEqual(rows, [tuple(r) for r in EXPECTED_ROWS])
        norm = [(n, tuple(c.replace(self.base, "<run>") for c in cmd), env, real, hold, timeout)
                for n, cmd, env, real, hold, timeout in calls]
        self.assertEqual(norm, [(n, tuple(c), tuple(e), r, h, t) for n, c, e, r, h, t in EXPECTED_CALLS])
        self.assertEqual(measured[0][1], "new")
        produced = set(rows)
        replayed = {"correct", "exact", "fp8", "inkling", "perf"}
        for r in gm.matrix_rows(self.catalog()):
            for mid, spec in r["cells"].items():
                for e in spec["evidence"]:
                    if e[0] in ("check", "ref") and e[1] in replayed:
                        self.assertIn((e[1], e[2]), produced, f"{r['id']} / {mid}: {e[1]} {e[2]}")

    def test_matrix_labels_match_the_gate_builders(self):
        """The replay cross-checks the matrix's real-model evidence against the rows the
        gate produces; this does the same for `fast`, `cpu` and `sanitize`, against the
        builders and the two sanitizer lists."""
        mod = gate_module()
        g = mod.Gate.__new__(mod.Gate)
        g.dir = "<run>"
        produced = {("fast", lbl) for _, lbl, _ in g.tiny_items() + g.gpu_test_items()}
        produced |= {("cpu", lbl) for _, lbl, _ in g.cpu_items()}
        produced |= {("sanitize", f"memcheck {n}") for n in mod.SANITIZE_MEMCHECK}
        produced |= {("sanitize", f"racecheck {n}") for n in mod.SANITIZE_RACECHECK}
        checked = set()
        for r in gm.matrix_rows(self.catalog()):
            for mid, spec in r["cells"].items():
                for e in spec["evidence"]:
                    if e[0] != "metric" and e[1] in ("fast", "cpu", "sanitize"):
                        self.assertIn((e[1], e[2]), produced, f"{r['id']} / {mid}: {e[1]} {e[2]}")
                        checked.add((e[1], e[2]))
        self.assertGreater(len(checked), 80)  # not vacuous: 87 distinct labels today

    def test_measure_walks_the_perf_order(self):
        """perf measures the manifest's perf_order, the primary first, and skips an
        optional checkpoint whose stage is not in the run."""
        mod = gate_module()
        args = types.SimpleNamespace(stages=["exact", "perf"], update_baseline=False, merge_baseline=False,
                                    allow_drift=False, base=None, no_build=True, lanes=1, metrics=None,
                                    baseline_file=None, allow_env=False)
        g = self.make_gate(mod, args)
        g.stages, g.stage_at, g.cur_stage = ["exact", "perf"], 0, "perf"
        seen = []

        def ctxbench(bin_dir, length, chunk, tag, model=None):
            seen.append(("ctx", tag, model))
            return 1.0, 2.0

        def boot(bin_dir, tag, model=None):
            seen.append(("boot", tag, model))
            return 3.0, 4.0, 5.0

        def multibench(key, files, env, extra, model=None, bin_dir=None, hold="default", repeat=None):
            seen.append(("multi", key, model))
            return 0, "", 6.0

        g.ctxbench, g.boot, g.multibench = ctxbench, boot, multibench

        def mixed(bin_dir, tag, mid):
            seen.append(("mixed", tag, mod.CATALOG["models"][mid]["path"]))
            return {k: 8.0 for k in mod.CATALOG["presets"][mid]["mixed"]}

        g.mixed = mixed
        g.stages = ["exact", "fp8", "inkling", "perf"]
        got = g.measure("./target/release", "new")
        self.assertEqual([s[1] for s in seen if s[0] == "ctx"],
                         ["8k new", "64k new", "inkling 8k new", "inkling 64k new",
                          "fp8 8k new", "fp8 64k new"])
        self.assertEqual([s[1] for s in seen if s[0] == "boot"], ["new", "inkling new", "fp8 new"])
        self.assertEqual([s[0] for s in seen], ["ctx", "ctx", "mixed", "boot"] * 3)
        self.assertEqual([s[2] for s in seen if s[0] == "ctx"],
                         ["models/qwen4-35b-a3b", "models/qwen4-35b-a3b", "models/inkling-2-mini",
                          "models/inkling-2-mini", "models/qwen4-35b-a3b-fp8", "models/qwen4-35b-a3b-fp8"])
        self.assertEqual(len(got), 30)  # 12 ctxbench, 9 boot and 9 mixed metrics, no multibench
        self.assertEqual(got["inkling_decode_8k_ms"], 2.0)
        self.assertEqual(got["fp8_warm_first_s"], 5.0)
        # a run without the optional stages measures the primary alone, unfiltered
        seen.clear()
        g.stages = ["exact", "perf"]
        got = g.measure("./target/release", "new")
        self.assertEqual([s[0] for s in seen], ["ctx", "ctx", "mixed", "boot"])
        self.assertEqual(sorted(got), sorted(["prefill_8k_tps", "decode_8k_ms", "prefill_64k_tps", "decode_64k_ms",
                                              "cold_first_s", "cold_resident_s", "warm_first_s",
                                              "mixed_itl_p99_ms", "mixed_itl_mean_ms", "mixed_ttft_long_ms"]))
        self.assertEqual(got["decode_8k_ms"], 2.0)
        # a named metric of an optional checkpoint is measured on its own
        seen.clear()
        g.stages = ["exact", "perf"]
        g.measure("./target/release", "new", ["inkling_decode_8k_ms"])
        self.assertEqual([s[1] for s in seen], ["inkling 8k new"])
        seen.clear()
        g.stages = ["perf"]
        got = g.measure("./target/release", "new", ["fp8_multi_2x_mtp_tps"])
        self.assertEqual([s[1] for s in seen], ["fp8_2x-mtp new"])
        self.assertEqual(got, {"fp8_multi_2x_mtp_tps": 6.0})


if __name__ == "__main__":
    unittest.main(verbosity=2)
