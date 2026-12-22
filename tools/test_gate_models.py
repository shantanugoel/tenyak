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
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import types
import unittest
from unittest import mock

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
    ("inkling", "graphcheck Inkling"),
    ("inkling", "forwardcheck Inkling"),
    ("inkling", "prefixcheck Inkling"),
    ("inkling", "forkcheck Inkling"),
    ("inkling", "visioncheck Inkling"),
    ("inkling", "logprobcheck Inkling"),
    ("inkling", "rowinv Inkling T=8"),
    ("inkling", "rowinv Inkling T=16"),
    ("inkling", "detcheck Inkling T=1"),
    ("inkling", "detcheck Inkling T=20"),
    ("inkling", "detcheck Inkling T=400"),
    ("inkling", "fp8 KV: NLL vs bf16 KV"),
    ("inkling", "fp8 KV: KLD vs bf16 KV"),
    ("inkling", "fp8 KV: decoded tail vs bf16 KV"),
    ("inkling", "fp8 KV: dspark 4x == plain"),
    ("inkling", "decode experts: decoded tail vs tensor-core experts"),
    ("inkling", "decode experts: decoded-tail KLD vs tensor-core experts"),
    ("inkling", "inkling GPU tests (real checkpoint)"),
    ("nemochonk", "plain 4x vs reference"),
    ("nemochonk", "mtp 4x == plain"),
    ("nemochonk", "plain 1x vs reference"),
    ("nemochonk", "mtp 1x == plain"),
    ("nemochonk", "forwardcheck NemoChonk"),
    ("nemochonk", "NLL vs saved reference"),
    ("nemochonk", "fp8 KV: NLL vs bf16 KV"),
    ("nemochonk", "fp8 KV: mtp 4x == plain"),
    ("nemochonk", "prefixcheck NemoChonk"),
    ("nemochonk", "forkcheck NemoChonk"),
    ("nemochonk", "schedcheck spec NemoChonk"),
    ("nemochonk", "rowinv NemoChonk T=16"),
    ("nemochonk", "detcheck NemoChonk T=1"),
    ("nemochonk", "detcheck NemoChonk T=20"),
    ("nemochonk", "detcheck NemoChonk T=400"),
    ("nemochonk", "visioncheck NemoChonk"),
    ("nemochonk", "visionfwd NemoChonk"),
    ("nemochonk", "serve_e2e NemoChonk"),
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
     ["./target/release/graphcheck", "models/qwen4-35b-a3b", "--drafter", "dflash2", "--drafter-dir", "models/dflash2"],
     [], True, None, 3600),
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
     [("TENYAK_CHECK", "qsa-select=force,graph-max-t=0,qsa-score-ws-mib=1,qsa-exactcheck=120,qsa-exactcheck-min-pos=16384")], True, 'models/qwen4-35b-a3b', 3600),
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
     ["./target/release/schedcheck", "models/qwen4-35b-a3b", "--spec-only", "--drafter", "dflash2", "--drafter-dir", "models/dflash2"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("schedcheck spec DFlash2 FP8 drafter",
     ["./target/release/schedcheck", "models/qwen4-35b-a3b", "--spec-only", "--drafter", "dflash2", "--drafter-dir", "models/dflash2"],
     [("TENYAK_DFLASH_FP8", "1")], True, 'models/qwen4-35b-a3b', 3600),
    ("structcheck DFlash2",
     ["./target/release/structcheck", "models/qwen4-35b-a3b", "--drafter", "dflash2", "--drafter-dir", "models/dflash2"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("logprobcheck DFlash2",
     ["./target/release/logprobcheck", "models/qwen4-35b-a3b", "--spec-only", "--drafter", "dflash2", "--drafter-dir", "models/dflash2"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("prefixcheck",
     ["./target/release/prefixcheck", "models/qwen4-35b-a3b", "--drafter", "dflash2", "--drafter-dir", "models/dflash2", "--mtp-head"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("forkcheck",
     ["./target/release/forkcheck", "models/qwen4-35b-a3b", "--drafter", "dflash2", "--drafter-dir", "models/dflash2", "--mtp-head"],
     [], True, 'models/qwen4-35b-a3b', 3600),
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
     ["./target/release/mmcheck", "models/qwen4-35b-a3b", "refdata/mm/ref", "--spec", "96", "--drafter", "dflash2", "--drafter-dir", "models/dflash2"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("mmcheck video",
     ["./target/release/mmcheck", "models/qwen4-35b-a3b", "refdata/mm/video-ref"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("mmcheck video --spec MTP",
     ["./target/release/mmcheck", "models/qwen4-35b-a3b", "refdata/mm/video-ref", "--spec", "96"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("mmcheck video --spec DFlash2",
     ["./target/release/mmcheck", "models/qwen4-35b-a3b", "refdata/mm/video-ref", "--spec", "96", "--drafter", "dflash2", "--drafter-dir", "models/dflash2"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("nllcheck kv bf16 2048",
     ["./target/release/nllcheck", "models/qwen4-35b-a3b", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "2048", "--save", "<run>/run/nll-kv-bf16-2048.txt", "--decode", "256"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("nllcheck kv bf16 1024 (floor)",
     ["./target/release/nllcheck", "models/qwen4-35b-a3b", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "1024", "--cmp", "<run>/run/nll-kv-bf16-2048.txt", "--decode", "256"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("nllcheck kv fp8 2048",
     ["./target/release/nllcheck", "models/qwen4-35b-a3b", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "2048", "--cmp", "<run>/run/nll-kv-bf16-2048.txt", "--decode", "256", "--kv-cache-dtype", "fp8"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("multibench kv fp8 2x-plain",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--save", "<run>/run/kv-fp8-2x-plain", "--repeat", "1", "--spec-k", "0", "--kv-cache-dtype", "fp8"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("multibench kv fp8 2x-mtp",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--cmp", "<run>/run/kv-fp8-2x-plain", "--repeat", "1", "--kv-cache-dtype", "fp8"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("multibench kv fp8 2x-dflash",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--cmp", "<run>/run/kv-fp8-2x-plain", "--repeat", "1", "--drafter", "dflash2", "--drafter-dir", "models/dflash2", "--kv-cache-dtype", "fp8"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("nllcheck kv nvfp4 2048",
     ["./target/release/nllcheck", "models/qwen4-35b-a3b", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "2048", "--cmp", "<run>/run/nll-kv-bf16-2048.txt", "--decode", "256", "--kv-cache-dtype", "nvfp4"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("multibench kv nvfp4 2x-plain",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--save", "<run>/run/kv-nvfp4-2x-plain", "--repeat", "1", "--spec-k", "0", "--kv-cache-dtype", "nvfp4"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("multibench kv nvfp4 2x-mtp",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--cmp", "<run>/run/kv-nvfp4-2x-plain", "--repeat", "1", "--kv-cache-dtype", "nvfp4"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("multibench kv nvfp4 2x-dflash",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--cmp", "<run>/run/kv-nvfp4-2x-plain", "--repeat", "1", "--drafter", "dflash2", "--drafter-dir", "models/dflash2", "--kv-cache-dtype", "nvfp4"],
     [], True, 'models/qwen4-35b-a3b', 3600),
    ("multibench 4x-plain",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--save", "<run>/run/multi/4x-plain", "--spec-k", "0"],
     [], True, None, 3600),
    ("multibench 4x-mtp",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/multi/4x-plain"],
     [], True, None, 3600),
    ("multibench 4x-dflash",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/multi/4x-plain", "--drafter", "dflash2", "--drafter-dir", "models/dflash2"],
     [], True, None, 3600),
    ("multibench 2x-plain",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--save", "<run>/run/multi/2x-plain", "--spec-k", "0"],
     [], True, None, 3600),
    ("multibench 2x-mtp",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--cmp", "<run>/run/multi/2x-plain"],
     [], True, None, 3600),
    ("multibench 2x-dflash",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--cmp", "<run>/run/multi/2x-plain", "--drafter", "dflash2", "--drafter-dir", "models/dflash2"],
     [], True, None, 3600),
    ("multibench 1x-plain",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids", "--decode", "256", "--save", "<run>/run/multi/1x-plain", "--spec-k", "0"],
     [], True, None, 3600),
    ("multibench 1x-mtp",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/multi/1x-plain"],
     [], True, None, 3600),
    ("multibench 1x-dflash",
     ["./target/release/multibench", "models/qwen4-35b-a3b", "--prompts", "bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/multi/1x-plain", "--drafter", "dflash2", "--drafter-dir", "models/dflash2"],
     [], True, None, 3600),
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
     ["./target/release/multibench", "models/qwen4-35b-a3b-fp8", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--save", "<run>/run/fp8_multi/4x-plain", "--spec-k", "0"],
     [], True, 'models/qwen4-35b-a3b-fp8', 3600),
    ("multibench fp8_4x-mtp",
     ["./target/release/multibench", "models/qwen4-35b-a3b-fp8", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/fp8_multi/4x-plain"],
     [], True, 'models/qwen4-35b-a3b-fp8', 3600),
    ("multibench fp8_4x-dflash",
     ["./target/release/multibench", "models/qwen4-35b-a3b-fp8", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/fp8_multi/4x-plain", "--drafter", "dflash2", "--drafter-dir", "models/dflash2"],
     [], True, 'models/qwen4-35b-a3b-fp8', 3600),
    ("multibench fp8_2x-plain",
     ["./target/release/multibench", "models/qwen4-35b-a3b-fp8", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--save", "<run>/run/fp8_multi/2x-plain", "--spec-k", "0"],
     [], True, 'models/qwen4-35b-a3b-fp8', 3600),
    ("multibench fp8_2x-mtp",
     ["./target/release/multibench", "models/qwen4-35b-a3b-fp8", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--cmp", "<run>/run/fp8_multi/2x-plain"],
     [], True, 'models/qwen4-35b-a3b-fp8', 3600),
    ("multibench fp8_2x-dflash",
     ["./target/release/multibench", "models/qwen4-35b-a3b-fp8", "--prompts", "bench/prompts/write.ids,bench/prompts/code.ids", "--decode", "256", "--cmp", "<run>/run/fp8_multi/2x-plain", "--drafter", "dflash2", "--drafter-dir", "models/dflash2"],
     [], True, 'models/qwen4-35b-a3b-fp8', 3600),
    ("multibench fp8_1x-plain",
     ["./target/release/multibench", "models/qwen4-35b-a3b-fp8", "--prompts", "bench/prompts/write.ids", "--decode", "256", "--save", "<run>/run/fp8_multi/1x-plain", "--spec-k", "0"],
     [], True, 'models/qwen4-35b-a3b-fp8', 3600),
    ("multibench fp8_1x-mtp",
     ["./target/release/multibench", "models/qwen4-35b-a3b-fp8", "--prompts", "bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/fp8_multi/1x-plain"],
     [], True, 'models/qwen4-35b-a3b-fp8', 3600),
    ("multibench fp8_1x-dflash",
     ["./target/release/multibench", "models/qwen4-35b-a3b-fp8", "--prompts", "bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/fp8_multi/1x-plain", "--drafter", "dflash2", "--drafter-dir", "models/dflash2"],
     [], True, 'models/qwen4-35b-a3b-fp8', 3600),
    ("inkling store test (real checkpoint)",
     ["cargo", "test", "--release", "-q", "-p", "tenyak-model", "--test", "inkling2_store", "--", "--nocapture"],
     [("CUDA_VISIBLE_DEVICES", ""), ("TENYAK_HOLD", "0")], False, 'default', 3600),
    ("multibench inkling_4x-plain",
     ["./target/release/multibench", "models/inkling-2-mini", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--save", "<run>/run/inkling_multi/4x-plain", "--spec-k", "0"],
     [], True, None, 3600),
    ("multibench inkling_4x-dspark",
     ["./target/release/multibench", "models/inkling-2-mini", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/inkling_multi/4x-plain"],
     [], True, None, 3600),
    ("multibench inkling_1x-plain",
     ["./target/release/multibench", "models/inkling-2-mini", "--prompts", "bench/prompts/write.ids", "--decode", "256", "--save", "<run>/run/inkling_multi/1x-plain", "--spec-k", "0"],
     [], True, None, 3600),
    ("multibench inkling_1x-dspark",
     ["./target/release/multibench", "models/inkling-2-mini", "--prompts", "bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/inkling_multi/1x-plain"],
     [], True, None, 3600),
    ("structcheck DSpark",
     ["./target/release/structcheck", "models/inkling-2-mini"],
     [], True, None, 3600),
    ("graphcheck Inkling",
     ["./target/release/graphcheck", "models/inkling-2-mini"],
     [], True, None, 3600),
    ("forwardcheck Inkling",
     ["./target/release/forwardcheck", "models/inkling-2-mini", "refdata/oracle/inkling2/real-fp32-w4a4", "refdata/oracle/inkling2/real-bf16-w4a4", "<run>/run/forwardcheck-inject-real-inkling"],
     [], True, None, 3600),
    ("prefixcheck Inkling",
     ["./target/release/prefixcheck", "models/inkling-2-mini"],
     [], True, None, 3600),
    ("forkcheck Inkling",
     ["./target/release/forkcheck", "models/inkling-2-mini"],
     [], True, None, 3600),
    ("visioncheck Inkling",
     ["./target/release/visioncheck", "models/inkling-2-mini", "refdata/oracle/inkling2/real-mm-fp32-w4a4", "--neg-control"],
     [], True, None, 3600),
    ("logprobcheck Inkling",
     ["./target/release/logprobcheck", "models/inkling-2-mini", "--golden", "refdata/oracle/inkling2/real-fp32-w4a4", "--ink-floor", "refdata/oracle/inkling2/real-bf16-w4a4"],
     [], True, None, 3600),
    ("rowinv Inkling T=8",
     ["./target/release/rowinv", "models/inkling-2-mini", "--prompt", "<run>/run/ink-swa.ids", "--t", "8", "--control"],
     [], True, None, 3600),
    ("rowinv Inkling T=16",
     ["./target/release/rowinv", "models/inkling-2-mini", "--prompt", "<run>/run/ink-swa.ids", "--t", "16", "--control"],
     [], True, None, 3600),
    ("detcheck Inkling T=1",
     ["./target/release/detcheck", "models/inkling-2-mini", "--t", "1", "--runs", "2", "--control"],
     [], True, None, 3600),
    ("detcheck Inkling T=20",
     ["./target/release/detcheck", "models/inkling-2-mini", "--t", "20", "--runs", "2", "--control"],
     [], True, None, 3600),
    ("detcheck Inkling T=400",
     ["./target/release/detcheck", "models/inkling-2-mini", "--t", "400", "--runs", "2", "--control", "--nocap"],
     [], True, None, 3600),
    ("nllcheck inkling kv bf16 2048",
     ["./target/release/nllcheck", "models/inkling-2-mini", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "2048", "--save", "<run>/run/ink-nll-kv-bf16.txt", "--kld-save", "<run>/run/ink-kld-kv-bf16.txt", "--decode", "256"],
     [], True, None, 3600),
    ("nllcheck inkling kv bf16 1024 (floor)",
     ["./target/release/nllcheck", "models/inkling-2-mini", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "1024", "--cmp", "<run>/run/ink-nll-kv-bf16.txt", "--kld-cmp", "<run>/run/ink-kld-kv-bf16.txt", "--decode", "256"],
     [], True, None, 3600),
    ("nllcheck inkling kv fp8 2048",
     ["./target/release/nllcheck", "models/inkling-2-mini", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "2048", "--cmp", "<run>/run/ink-nll-kv-bf16.txt", "--kld-cmp", "<run>/run/ink-kld-kv-bf16.txt", "--decode", "256", "--kv-cache-dtype", "fp8"],
     [], True, None, 3600),
    ("multibench inkling kv fp8 4x-plain",
     ["./target/release/multibench", "models/inkling-2-mini", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--save", "<run>/run/ink-kv-fp8-4x-plain", "--repeat", "1", "--spec-k", "0", "--kv-cache-dtype", "fp8"],
     [], True, None, 3600),
    ("multibench inkling kv fp8 4x-dspark",
     ["./target/release/multibench", "models/inkling-2-mini", "--prompts", "bench/prompts/analyze.ids,bench/prompts/zh.ids,refdata/prompts/longdoc.ids,bench/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/ink-kv-fp8-4x-plain", "--repeat", "1", "--kv-cache-dtype", "fp8"],
     [], True, None, 3600),
    ("nllcheck inkling moed off 2048",
     ["./target/release/nllcheck", "models/inkling-2-mini", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "2048", "--save", "<run>/run/ink-nll-moed0-2048.txt", "--kld-save", "<run>/run/ink-kld-moed0-2048.txt", "--decode", "512", "--kld-tail-stride", "1"],
     [("TENYAK_CHECK", "moed-max-t=0")], True, None, 3600),
    ("nllcheck inkling moed off 1024 (floor)",
     ["./target/release/nllcheck", "models/inkling-2-mini", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "1024", "--cmp", "<run>/run/ink-nll-moed0-2048.txt", "--kld-cmp", "<run>/run/ink-kld-moed0-2048.txt", "--decode", "512", "--kld-tail-stride", "1"],
     [("TENYAK_CHECK", "moed-max-t=0")], True, None, 3600),
    ("nllcheck inkling moed on 2048",
     ["./target/release/nllcheck", "models/inkling-2-mini", "--ids", "refdata/prompts/essay.ids", "--n", "6144", "--chunk", "2048", "--cmp", "<run>/run/ink-nll-moed0-2048.txt", "--kld-cmp", "<run>/run/ink-kld-moed0-2048.txt", "--decode", "512", "--kld-tail-stride", "1"],
     [], True, None, 3600),
    ("inkling GPU tests (real checkpoint)",
     ["cargo", "test", "--release", "-q", "-p", "tenyak-engine", "--test", "gpu_inkling2_real", "--", "--nocapture"],
     [], False, 'default', 3600),
    ("multibench nemochonk_4x-plain",
     ["./target/release/multibench", "models/nemochonk-nano-95b-a7b", "--prompts", "refdata/nemochonk/prompts/analyze.ids,refdata/nemochonk/prompts/zh.ids,refdata/nemochonk/prompts/longdoc.ids,refdata/nemochonk/prompts/write.ids", "--decode", "256", "--save", "<run>/run/nemochonk_multi/4x-plain", "--spec-k", "0"],
     [], True, None, 3600),
    ("multibench nemochonk_4x-mtp",
     ["./target/release/multibench", "models/nemochonk-nano-95b-a7b", "--prompts", "refdata/nemochonk/prompts/analyze.ids,refdata/nemochonk/prompts/zh.ids,refdata/nemochonk/prompts/longdoc.ids,refdata/nemochonk/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/nemochonk_multi/4x-plain"],
     [], True, None, 3600),
    ("multibench nemochonk_1x-plain",
     ["./target/release/multibench", "models/nemochonk-nano-95b-a7b", "--prompts", "refdata/nemochonk/prompts/write.ids", "--decode", "256", "--save", "<run>/run/nemochonk_multi/1x-plain", "--spec-k", "0"],
     [], True, None, 3600),
    ("multibench nemochonk_1x-mtp",
     ["./target/release/multibench", "models/nemochonk-nano-95b-a7b", "--prompts", "refdata/nemochonk/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/nemochonk_multi/1x-plain"],
     [], True, None, 3600),
    ("forwardcheck NemoChonk",
     ["./target/release/forwardcheck", "models/nemochonk-nano-95b-a7b", "refdata/nemochonk/real"],
     [], True, None, 3600),
    ("nllcheck NemoChonk 16384 vs saved reference",
     ["./target/release/nllcheck", "models/nemochonk-nano-95b-a7b", "--ids", "refdata/nemochonk/nll/ids.txt", "--n", "16384", "--chunk", "8192", "--save", "<run>/run/nemo-nll-16384.txt"],
     [], True, None, 3600),
    ("nllcheck nemochonk kv bf16 8192",
     ["./target/release/nllcheck", "models/nemochonk-nano-95b-a7b", "--ids", "refdata/nemochonk/nll/ids.txt", "--n", "16384", "--chunk", "8192", "--save", "<run>/run/nemochonk_nll-kv-bf16-8192.txt", "--kv-cache-dtype", "bf16"],
     [], True, None, 3600),
    ("nllcheck nemochonk kv bf16 512 decode tail (floor)",
     ["./target/release/nllcheck", "models/nemochonk-nano-95b-a7b", "--ids", "refdata/nemochonk/nll/ids.txt", "--n", "16384", "--chunk", "8192", "--cmp", "<run>/run/nemochonk_nll-kv-bf16-8192.txt", "--decode", "512", "--kv-cache-dtype", "bf16"],
     [], True, None, 3600),
    ("nllcheck nemochonk kv fp8 8192",
     ["./target/release/nllcheck", "models/nemochonk-nano-95b-a7b", "--ids", "refdata/nemochonk/nll/ids.txt", "--n", "16384", "--chunk", "8192", "--cmp", "<run>/run/nemochonk_nll-kv-bf16-8192.txt", "--kv-cache-dtype", "fp8"],
     [], True, None, 3600),
    ("multibench nemochonk kv fp8 4x-plain",
     ["./target/release/multibench", "models/nemochonk-nano-95b-a7b", "--prompts", "refdata/nemochonk/prompts/analyze.ids,refdata/nemochonk/prompts/zh.ids,refdata/nemochonk/prompts/longdoc.ids,refdata/nemochonk/prompts/write.ids", "--decode", "256", "--save", "<run>/run/nemochonk_kv-fp8-4x-plain", "--repeat", "1", "--spec-k", "0", "--kv-cache-dtype", "fp8"],
     [], True, None, 3600),
    ("multibench nemochonk kv fp8 4x-mtp",
     ["./target/release/multibench", "models/nemochonk-nano-95b-a7b", "--prompts", "refdata/nemochonk/prompts/analyze.ids,refdata/nemochonk/prompts/zh.ids,refdata/nemochonk/prompts/longdoc.ids,refdata/nemochonk/prompts/write.ids", "--decode", "256", "--cmp", "<run>/run/nemochonk_kv-fp8-4x-plain", "--repeat", "1", "--kv-cache-dtype", "fp8"],
     [], True, None, 3600),
    ("prefixcheck NemoChonk",
     ["./target/release/prefixcheck", "models/nemochonk-nano-95b-a7b"],
     [], True, None, 3600),
    ("forkcheck NemoChonk",
     ["./target/release/forkcheck", "models/nemochonk-nano-95b-a7b"],
     [], True, None, 3600),
    ("schedcheck spec NemoChonk",
     ["./target/release/schedcheck", "models/nemochonk-nano-95b-a7b", "--spec-only"],
     [], True, None, 3600),
    ("rowinv NemoChonk T=16",
     ["./target/release/rowinv", "models/nemochonk-nano-95b-a7b", "--prompt", "refdata/nemochonk/prompts/longdoc.ids", "--t", "16", "--control"],
     [], True, None, 3600),
    ("detcheck NemoChonk T=1",
     ["./target/release/detcheck", "models/nemochonk-nano-95b-a7b", "--t", "1", "--runs", "2", "--control"],
     [], True, None, 3600),
    ("detcheck NemoChonk T=20",
     ["./target/release/detcheck", "models/nemochonk-nano-95b-a7b", "--t", "20", "--runs", "2", "--control"],
     [], True, None, 3600),
    ("detcheck NemoChonk T=400",
     ["./target/release/detcheck", "models/nemochonk-nano-95b-a7b", "--t", "400", "--runs", "2", "--control", "--nocap"],
     [], True, None, 3600),
    ("visioncheck NemoChonk",
     ["./target/release/visioncheck", "models/nemochonk-nano-95b-a7b", "refdata/nemochonk/real-vision", "--neg-control"],
     [], True, None, 3600),
    ("visionfwd NemoChonk",
     ["./target/release/visionfwd", "models/nemochonk-nano-95b-a7b", "refdata/nemochonk/real-vision", "--case", "photo_640x480", "--max-image"],
     [], True, None, 3600),
    ("serve_e2e NemoChonk",
     ["python3", "tools/serve_e2e.py", "--model", "models/nemochonk-nano-95b-a7b", "--server", "./target/release/tenyak-serve"],
     [], True, None, 3600),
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
        self.assertEqual(c["model_order"], ["qwen_bf16", "qwen_fp8", "inkling", "nemochonk"])
        self.assertEqual(c["perf_order"], ["qwen_bf16", "inkling", "qwen_fp8", "nemochonk"])
        mod = gate_module()
        self.assertEqual((mod.MODEL, mod.FP8_MODEL, mod.INK_MODEL), ("models/qwen4-35b-a3b",
                                                                     "models/qwen4-35b-a3b-fp8",
                                                                     "models/inkling-2-mini"))
        self.assertEqual(mod.DFLASH, "models/dflash2")
        self.assertEqual(mod.CHAT, "bench/prompts")
        self.assertEqual(mod.OPTIONAL, {"fp8": "models/qwen4-35b-a3b-fp8", "inkling": "models/inkling-2-mini",
                                        "nemochonk": "models/nemochonk-nano-95b-a7b"})
        self.assertEqual(list(mod.SETS), ["4x", "2x", "1x"])
        self.assertEqual(list(mod.INK_SETS), ["4x", "1x"])
        self.assertEqual(list(mod.DRAFTERS), ["plain", "mtp", "dflash"])
        self.assertEqual(list(mod.INK_DRAFTERS), ["plain", "dspark"])
        self.assertEqual(list(mod.MODELS), ["", "fp8_", "inkling_", "nemochonk_"])
        dflash = {"drafter": "dflash2", "drafter_dir": "models/dflash2"}
        self.assertEqual(mod.DFLASH_ENGINE, dflash)
        self.assertEqual(mod.DFLASH_MTP_ENGINE, {**dflash, "mtp_head": True})
        # plain keeps the checkpoint's drafter loaded with speculation off: not `drafter = "off"`
        self.assertEqual(mod.PLAIN_ENGINE, {"spec_k": 0})
        self.assertEqual(mod.DRAFTERS["plain"], {"spec_k": 0})
        self.assertEqual(mod.DFLASH_FP8_ENV, {"TENYAK_DFLASH_FP8": "1"})
        self.assertEqual(mod.KV_DTYPES, ["fp8", "nvfp4"])
        self.assertEqual(mod.INK_KV_DTYPES, ["fp8"])
        self.assertEqual(mod.HOLDER_GIB, {mod.MODEL: 68, mod.FP8_MODEL: 37})
        self.assertEqual(mod.HOLDER_TAG, {mod.MODEL: "bf16", mod.FP8_MODEL: "fp8"})
        self.assertEqual(mod.EXACT_HELD, {mod.MODEL: False, mod.FP8_MODEL: True})
        self.assertEqual(mod.TINY_MODELS, ["tools/oracle/tiny-model-stacked", "tools/oracle/tiny-model-mtp",
                                           "tools/oracle/tiny-model"])
        self.assertEqual(mod.TINY_INKLING, "tools/oracle/tiny-inkling2")
        self.assertEqual(c["oracles"]["inkling"]["forward_fp32"], "refdata/oracle/inkling2/real-fp32-w4a4")
        self.assertEqual(c["oracles"]["inkling"]["forward_bf16"], "refdata/oracle/inkling2/real-bf16-w4a4")
        self.assertEqual(mod.OI["forward_fp32"], "refdata/oracle/inkling2/real-fp32-w4a4")
        self.assertEqual(mod.OI["forward_bf16"], "refdata/oracle/inkling2/real-bf16-w4a4")
        for p in ("refdata/oracle/inkling2/real-fp32-w4a4/forward.safetensors",
                  "refdata/oracle/inkling2/real-bf16-w4a4/manifest.json",
                  "refdata/prompts/longdoc.ids", "refdata/prompts/prompt-16k.txt"):
            self.assertIn(p, mod.NEEDS["inkling"])
            if p.startswith("refdata/oracle/"):
                self.assertEqual(mod.FILE_TEST["inkling"][p], "forwardcheck Inkling")
        # the preflight's fixtures and the builders' item counts are pinned
        self.assertEqual([len(mod.NEEDS[s]) for s in mod.STAGES], [33, 20, 4, 20, 11, 7, 10, 22, 11, 13])
        # a required stage must not need an optional checkpoint
        for s in set(mod.STAGES) - set(mod.OPTIONAL):
            self.assertFalse(set(mod.NEEDS[s]) & set(mod.OPTIONAL.values()), s)
        self.assertEqual(sorted(mod.NEEDS["perf"]), sorted([
            "models/qwen4-35b-a3b", "tools/coldcache", "models/dflash2", "refdata/prompts/essay.txt",
            "bench/prompts/agent-edit-rs.ids", "bench/prompts/agent-write.ids", "bench/prompts/agent-fresh.ids",
            "bench/prompts/agent-edit-rs.json", "bench/prompts/agent-write.json", "bench/prompts/agent-fresh.json",
            "refdata/nemochonk/prompts/agent-diff.ids", "refdata/nemochonk/prompts/agent-edit-rs.ids",
            "refdata/nemochonk/prompts/agent-write.ids"]))
        self.assertEqual(sorted(mod.NEEDS["fast"]), sorted([
            "tools/oracle/tiny-model-stacked", "tools/oracle/goldens/tiny-bf16", "tools/oracle/goldens/tiny-fp32",
            "tools/oracle/tiny-model-mtp", "tools/oracle/goldens/tiny-mtp", "tools/oracle/tiny-qwen4-tokenizer",
            "refdata/prompts/prompt-16k.txt", "tools/oracle/tiny-inkling2",
            "tools/oracle/goldens/tiny-dspark/dspark_ref.safetensors",
            "tools/oracle/goldens/tiny-inkling2-fp32-w4a4", "tools/oracle/goldens/tiny-inkling2-bf16-w4a4",
            "tools/oracle/tiny-inkling2-tokenizer",
            "tools/oracle/goldens/tiny-inkling2-fp32-w4a4-decode",
            "tools/oracle/goldens/tiny-inkling2-bf16-w4a4-decode",
            "refdata/nemochonk/tiny-mtp", "refdata/nemochonk/tiny-mtp/goldens/served",
            "refdata/nemochonk/tiny-vision-mtp", "refdata/nemochonk/tiny-vision",
            "refdata/nemochonk/tiny-vision/goldens", "refdata/nemochonk/tiny-vision/goldens/fp32"]))
        g = mod.Gate.__new__(mod.Gate)
        g.dir = "<run>"
        # #71 (c1846ce) added the two `hccheck small-coded` rows to `tiny_items` and one
        # `hccheck small-coded quick` row to each sanitizer list; #92 added the knob registry's
        # own Python tests to `unit_items`; #126 gated ltcheck, moedcheck, qsatccheck, skinnyfp8
        # own Python tests to `unit_items`; #126 gated ltcheck, moedcheck, qsatccheck, skinnyfp8
        # and ngramcheck; #95 added tiny Inkling's 23 rows; #112 added the `bufspec tables` row
        # to `gpu_test_items`; #170 added the `decodecheck uncapped` row to `tiny_items`;
        # #114 added the `maxctx tests` row to `unit_items`; #141 the `lt_pins tests` row;
        # #117 added the two tiny verifycheck rows; #189 the `decodecheck uncapped bf16` row;
        # #190 the tiny Inkling batchcheck row; batch 2 added the tiny NemoChonk rows
        # (sched, prefix incl. pooled/faults, fork, kvpool, graph, rowinv, detcheck, batch
        # at fp8 and bf16 KV), forwardcheck coded with its zero-trailer negative control,
        # and nemoheadcheck; the vision batch added visioncheck/visionfwd, the tiny
        # combined-model vision prefixcheck rows and the two tiny vision serve smokes
        self.assertEqual([len(g.unit_items()), len(g.tiny_items()), len(g.gpu_test_items()), len(g.cpu_items())],
                         [11, 126, 4, 8])
        self.assertEqual(len(mod.MULTI_KEYS), 26)
        # the mixed-load workload (#105), its gated keys, their tolerances and drafter env
        self.assertEqual(mod.MIXED, c["mixed"])
        self.assertEqual(mod.MIXED["long_len"], 65536)
        self.assertEqual(sorted(mod.MIXED_KEYS), sorted(k for p in c["presets"].values() for k in p["mixed"]))
        self.assertEqual(mod.MIXED_TOL, gm.mixed_tol(c))
        self.assertEqual(mod.MIXED_ENGINE, {"": dflash, "fp8_": dflash, "inkling_": {}, "nemochonk_": {}})

    # ---- engine settings (#121) -------------------------------------------
    def gate_settings(self):
        """Every settings combination a gate row asks for."""
        mod = gate_module()
        drafters = [*mod.DRAFTERS.values(), *mod.INK_DRAFTERS.values(), *mod.MIXED_ENGINE.values(),
                    mod.DFLASH_ENGINE, mod.DFLASH_MTP_ENGINE, mod.PLAIN_ENGINE]
        kv = [{}, mod.POOLED]
        for dt in (*mod.KV_DTYPES, mod.INK_KV):
            kv += [{"kv_dtype": dt}, {"kv_dtype": dt, **mod.POOLED}]
        return [{**d, **k} for d in drafters for k in kv]

    def test_engine_args_round_trip_every_gate_combination(self):
        flags = {v: k for k, v in gm.ENGINE_FLAGS.items()}
        for settings in self.gate_settings():
            got, it = {}, iter(gm.engine_args(settings))
            for a in it:
                got[flags[a]] = "True" if flags[a] == "mtp_head" else next(it)
            self.assertEqual(got, {k: str(v) for k, v in settings.items()}, settings)
        self.assertEqual(gm.engine_args(None), [])
        self.assertEqual(gm.engine_args({"drafter": "mtp", "mtp_head": False}), ["--drafter", "mtp"])
        with self.assertRaises(ValueError):
            gm.engine_args({"slots": 4})

    def test_takes_engine_flags_reads_the_commit(self):
        root = os.path.join(self.base, "tree")
        os.makedirs(root)
        for args in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "before the flags"]):
            subprocess.run(["git", "-C", root, "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                            "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)
        self.assertFalse(gm.takes_engine_flags(root, "HEAD"))
        self.assertTrue(gm.takes_engine_flags(REAL_ROOT, "HEAD"))

    def test_a_base_older_than_the_engine_flags_is_not_built(self):
        mod = gate_module()
        g = types.SimpleNamespace(base_commit=lambda metric: "HEAD", base_cache={})
        with mock.patch.object(mod.gate_models, "takes_engine_flags", return_value=False), \
                mock.patch.object(mod.subprocess, "run", wraps=subprocess.run) as run, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            bins, _ = mod.Gate.base_bins(g)
        self.assertIsNone(bins)
        self.assertNotIn("worktree", [a for c in run.call_args_list for a in c.args[0]])
        self.assertIn("predates the engine flags", out.getvalue())

    def test_pinned_models_presets_and_published_floors(self):
        """The three daily presets and the six published maxima: deleting both sides
        of a pair, or lowering a floor, cannot pass unnoticed."""
        c = self.catalog()
        self.assertEqual(sorted(c["models"]), ["inkling", "nemochonk", "qwen_bf16", "qwen_fp8"])
        self.assertEqual(sorted(c["presets"]), ["inkling", "nemochonk", "qwen_bf16", "qwen_fp8"])
        # D4: the user decided in #113 that Qwen BF16/fp8 uses 576k (589824) as
        # its recommended maximum; 640k stays published and may run raw.  #207
        # lowered Qwen FP8/bf16 from 704k to 640k, off the 8 GiB floor.
        # #132 measured 4 x 1M Inkling with FP8 KV at 11.13 GiB minimum, so the
        # recommended fp8 maximum is the model maximum.
        published = {"qwen_bf16": (327680, 589824), "qwen_fp8": (655360, 1048576), "inkling": (524288, 1048576),
                     "nemochonk": (786432, 1048576)}
        for mid, (bf16, fp8) in published.items():
            p = c["presets"][mid]
            self.assertEqual(p["model"], mid)
            self.assertEqual(p["slots"], 4)
            self.assertEqual(p["min_mem_available_gib"], 8)
            self.assertEqual(p["max_context_tokens"], {"bf16": bf16, "fp8": fp8})
        self.assertEqual(c["presets"]["qwen_bf16"]["context_policy"], {"bf16": "coded", "fp8": "coded"})
        self.assertEqual(c["presets"]["qwen_fp8"]["context_policy"], {"bf16": "coded", "fp8": "coded"})
        self.assertEqual(c["presets"]["inkling"]["context_policy"], {"bf16": "coded", "fp8": "coded"})

    def test_manifest_metrics_are_exactly_the_baseline_keys(self):
        """43 declared speed metrics plus the 9 boot metrics perf measures: the whole
        of bench/baseline.json, with nothing orphaned and nothing missing."""
        c = self.catalog()
        with open(os.path.join(REAL_ROOT, "bench/baseline.json")) as f:
            baseline = set(json.load(f)["metrics"])
        perf_models = [mid for mid in c["model_order"] if "perf" in c["models"][mid]["stages"]]
        speed = {k for mid in perf_models for k in gm.speed_keys(c, mid)}
        boot = {k for mid in perf_models for k in gm.boot_keys(c, mid)}
        self.assertEqual((len(speed), len(boot)), (56, 12))
        self.assertEqual(speed | boot, baseline)

    def test_mixed_tolerances_are_the_manifests(self):
        """Thresholds live only in bench/models.toml: every mixed key in the recorded
        baseline carries exactly the manifest's `mixed_tol_pct`."""
        c = self.catalog()
        tol = gm.mixed_tol(c)
        with open(os.path.join(REAL_ROOT, "bench/baseline.json")) as f:
            metrics = json.load(f)["metrics"]
        perf_prefixes = [c["models"][mid]["prefix"] for mid in c["model_order"]
                         if "perf" in c["models"][mid]["stages"]]
        tol = {k: v for k, v in tol.items() if any(k.startswith(p + "mixed_") for p in perf_prefixes)}
        self.assertEqual(len(tol), 12)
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

    def test_ab_prompt_sets(self):
        """`tools/ab`'s own sets: optional, never a model's, and both the .ids and
        its .json source are paths the manifest requires."""
        c = self.catalog()
        self.assertEqual(sorted(c["ab_prompt_sets"]), ["agent1x", "agent4x", "ctx8k1x", "ctx8k4x"])
        self.assertEqual(sorted(c["prompt_sets"]), ["1x", "2x", "4x"])
        paths = gm.required_paths(c)
        for files in c["ab_prompt_sets"].values():
            for ids in files:
                self.assertIn(ids, paths)
                self.assertIn(ids.removesuffix(".ids") + ".json", paths)
        raw = self.raw()
        del raw["ab_prompt_sets"]
        self.assertEqual(gm._validate(raw)["ab_prompt_sets"], {})
        bad = copy.deepcopy(c)
        bad["ab_prompt_sets"]["ctx8k1x"] = ["bench/prompts/vanished.ids"]
        with self.assertRaises(gm.ManifestError) as x:
            gm.validate_tracked(REAL_ROOT, bad)
        self.assertIn("bench/prompts/vanished.ids", str(x.exception))
        sibling = "bench/prompts/ctx8k-a.json"  # an .ids whose .json source is not tracked
        with self.assertRaises(gm.ManifestError) as x:
            gm.validate_tracked(REAL_ROOT, c, index=set(gm.git_index(REAL_ROOT)) - {sibling})
        self.assertIn(sibling, str(x.exception))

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
        self.assertEqual(sorted(c["presets"]), ["nemochonk", "qwen_bf16", "qwen_fp8"])
        mod = gate_module()
        with self.assertRaises(gm.ManifestError) as x:
            mod._project(c)
        self.assertIn(gm.MANIFEST, str(x.exception))
        self.assertIn("models.inkling", str(x.exception))

    def test_schema_rejects(self):
        """Every one of these is a manifest error that names the offending key."""
        def mtp_env(r):
            r["drafters"]["dflash"]["fp8_drafter"] = {"TENYAK_API_KEY": "s3cret"}

        def engine(**settings):
            return lambda r: r["drafters"]["mtp"].__setitem__("engine", settings)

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
            del r["drafters"]["mtp"]["engine"]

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

        def no_context_policy(r):
            del r["presets"]["qwen_bf16"]["context_policy"]

        def bad_context_policy(r):
            r["presets"]["qwen_bf16"]["context_policy"]["bf16"] = "kept"

        def context_policy_dtypes(r):
            r["presets"]["qwen_bf16"]["context_policy"] = {"bf16": "coded"}

        def ab_set(name, files):
            return lambda r: r["ab_prompt_sets"].__setitem__(name, files)

        ids = ["bench/prompts/ctx8k-a.ids"]

        cases = [
            ("an ab set named without a stream count", ab_set("agent", ids), "ab_prompt_sets.agent"),
            ("an ab set label that starts with a digit", ab_set("8k1x", ids), "ab_prompt_sets.8k1x"),
            ("a digit before the count is read as part of it", ab_set("ctx81x", ids), "named for 81 streams"),
            ("an ab set whose name is not its stream count", ab_set("agent2x", ids), "ab_prompt_sets.agent2x"),
            ("an ab set named like a gate set", ab_set("4x", ids * 4), "ab_prompt_sets.4x"),
            ("an ab prompt that is not token ids", ab_set("agent1x", ["bench/prompts/ctx8k-a.json"]),
             "ab_prompt_sets.agent1x[0]"),
            ("an ab prompt path with traversal", ab_set("agent1x", ["bench/../a.ids"]), "ab_prompt_sets.agent1x[0]"),
            ("perf_order is not a permutation of model_order",
             lambda r: r.__setitem__("perf_order", ["qwen_bf16", "inkling"]), "perf_order"),
            ("a secret-named drafter override", mtp_env, "drafters.dflash.fp8_drafter.TENYAK_API_KEY"),
            ("an unknown engine setting", engine(slots=4), "drafters.mtp.engine.slots"),
            ("an unknown drafter", engine(drafter="auto"), "drafters.mtp.engine.drafter"),
            ("a draft length over 7", engine(spec_k=8), "drafters.mtp.engine.spec_k"),
            ("a draft length that is a string", engine(spec_k="0"), "drafters.mtp.engine.spec_k"),
            ("a zero KV pool", engine(kv_cache_gb=0), "drafters.mtp.engine.kv_cache_gb"),
            ("an unknown KV format", engine(kv_dtype="int4"), "drafters.mtp.engine.kv_dtype"),
            ("a drafter directory without DFlash2", engine(drafter_dir="models/dflash2"),
             "drafters.mtp.engine.drafter_dir"),
            ("a head kept beside nothing", engine(mtp_head=True), "drafters.mtp.engine.mtp_head"),
            ("a drafter path that is not the directory run",
             lambda r: r["drafters"]["dflash"].__setitem__("path", "models/other"), "drafters.dflash.path"),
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
            ("a drafter without engine settings", no_drafter_env, "drafters.mtp.engine"),
            ("a tiny reference that is not a string", list_tiny, "models.inkling.tiny"),
            ("an oracles reference that is not a string", list_oracles, "models.inkling.oracles"),
            ("a holder tag that is not a string", list_tag, "models.inkling.holder.tag"),
            ("held exactness without a holder", held_without_holder, "models.inkling.holder.exact"),
            ("another manifest version", bad_version, "version"),
            ("a missing context policy", no_context_policy, "presets.qwen_bf16.context_policy"),
            ("an unknown context policy", bad_context_policy, "presets.qwen_bf16.context_policy.bf16"),
            ("context policy dtype keys that differ from max_context_tokens", context_policy_dtypes,
             "presets.qwen_bf16.context_policy"),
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
        self.assertEqual(m["models"], ["qwen_bf16", "qwen_fp8", "inkling", "nemochonk"])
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
        # fast.tiny_decode needs both uncapped rows too: without either one it is incomplete
        capped = [("fast", "decodecheck", True, "exactly the 3 known failures"),
                  ("fast", "decodecheck coded", True, "exactly the 3 known failures")]
        cells, _ = self.cells(capped)
        self.assertEqual(cells["fast.tiny_decode"]["cells"]["qwen_bf16"], gm.NOT_RUN)
        fp32 = ("fast", "decodecheck uncapped", True, "ok")
        cells, _ = self.cells(capped + [fp32])
        self.assertEqual(cells["fast.tiny_decode"]["cells"]["qwen_bf16"], gm.NOT_RUN)
        cells, _ = self.cells(capped + [fp32, ("fast", "decodecheck uncapped bf16", True, "ok")])
        self.assertEqual(cells["fast.tiny_decode"]["cells"]["qwen_bf16"], gm.PASS)
        cells, _ = self.cells(capped + [("fast", "decodecheck uncapped", False, "rc=101")])
        self.assertEqual(cells["fast.tiny_decode"]["cells"]["qwen_bf16"], gm.FAIL)

    def test_matrix_tiny_inkling(self):
        """Tiny Inkling's rows (#95): every cell they fill is PASS, the Qwen cells of
        the same rows are unchanged, and a missing row leaves a visible gap."""
        ink = [("fast", n, True, "ok") for n in (
            "forwardcheck tiny Inkling", "schedcheck tiny Inkling", "schedcheck tiny Inkling invariants",
            "prefixcheck tiny Inkling", "prefixcheck tiny Inkling pooled KV",
            "forkcheck tiny Inkling", "forkcheck tiny Inkling pooled KV", "kvpoolcheck tiny Inkling",
            "verifycheck tiny Inkling", "graphcheck tiny Inkling", "graphcheck tiny Inkling, fp8 KV",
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
        for rid in ("fast.tiny_forward", "fast.tiny_sched", "fast.tiny_prefix", "fast.tiny_fork", "fast.tiny_verify",
                    "fast.tiny_pool", "fast.tiny_graph", "fast.tiny_rowinv", "fast.tiny_detcheck",
                    "fast.tiny_kv.fp8", "sanitize.memcheck_forward", "sanitize.memcheck_sched",
                    "sanitize.memcheck_fork", "sanitize.memcheck_prefix.fp8", "sanitize.racecheck_forward"):
            self.assertEqual(cells[rid]["cells"]["inkling"], gm.PASS, rid)
        # the Qwen cells of the same rows are untouched by the Inkling evidence
        for rid in ("fast.tiny_forward", "fast.tiny_sched", "fast.tiny_prefix", "fast.tiny_fork", "fast.tiny_verify",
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
        for status in ("FAIL", "REGRESSION", "IMPROVED (A/B)"):
            cells, _ = self.cells([], [row("decode_8k_ms", status)])
            self.assertEqual(cells["perf.decode_8k"]["cells"]["qwen_bf16"], gm.FAIL, status)
        cells, _ = self.cells([], [row("decode_8k_ms", "ok (improved, unconfirmed)")])
        self.assertEqual(cells["perf.decode_8k"]["cells"]["qwen_bf16"], gm.PASS)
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
                                               "env", "model_check_matrix", "check_times"]))
        self.assertEqual((data["head"], data["dirty"], data["ok"]), ("abc123456", True, True))
        matrix = data["model_check_matrix"]
        self.assertEqual(matrix["models"], c["model_order"])
        self.assertEqual({r["id"] for r in matrix["rows"]}, {r["id"] for r in gm.matrix_rows(c)})
        cells = {r["id"]: r["cells"] for r in matrix["rows"]}
        self.assertEqual(cells["fast.tiny_forward"], {"qwen_bf16": "PASS", "qwen_fp8": "PASS", "inkling": "not run", "nemochonk": "not run"})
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
        """A Gate for this test on the suite's private root (#168): `make_gate` puts ROOT,
        the run directory and the knob policy inside this test's own tree, and nothing
        outside it is ever removed."""
        args = types.SimpleNamespace(stages=list(stages), update_baseline=False, merge_baseline=False,
                                     allow_drift=False, base=None, no_build=True, lanes=1, metrics=None,
                                     baseline_file=None, allow_env=False)
        g = self.make_gate(mod, args)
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
            self.assertEqual(cmd[-4:], ["--drafter", "dflash2", "--drafter-dir", "models/dflash2"])
            self.assertIsNone(env)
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

    # ---- #104: the perf ratchet ------------------------------------------
    def ratchet(self, baseline, fresh, news, bases, base_shas=None, stages=("exact", "perf")):
        """Run `_perf_body` with a stubbed measure/base_bins; return (gate, measure calls, base_bins calls)."""
        mod = gate_module()
        g = self._gate(mod, stages=stages)
        g.baseline = {"commit": "base000", "metrics": baseline}
        g.metrics = dict(fresh)
        calls, bins_calls = [], []
        news = {k: list(v) for k, v in news.items()}
        bases = {k: list(v) for k, v in bases.items()}

        def measure(bin_dir, tag, which=None):
            keys = list(which) if which is not None else []
            calls.append((bin_dir, tag, tuple(keys)))
            if tag == "new":
                return {}
            src = news if tag == "ab-new" else bases
            out = {}
            for k in keys:
                if k in src:
                    out[k] = src[k].pop(0) if src[k] else None
                else:
                    out[k] = fresh.get(k)
            return out

        def base_bins(metric=None):
            sha = (base_shas or {}).get(metric) or "base000"
            bins_calls.append((metric, sha))
            return (f"<bins {sha}>", sha)

        g.measure, g.base_bins = measure, base_bins
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            g._perf_body()
        return g, calls, bins_calls, out.getvalue()

    @staticmethod
    def bm(value, higher, tol=2.0, commit=None):
        d = {"value": value, "higher_is_better": higher, "tol_pct": tol}
        if commit:
            d["commit"] = commit
        return d

    def test_ratchet_unconfirmed_and_one_pair_better(self):
        # IMPROVED fresh (80 ms vs 100 ms baseline), A/B pairs disagree -> unconfirmed, pass with warning
        g, calls, _, out = self.ratchet({"decode_8k_ms": self.bm(100.0, False)},
                                        {"decode_8k_ms": 80.0},
                                        {"decode_8k_ms": [80.0, 84.0]},
                                        {"decode_8k_ms": [82.0, 83.0]})
        rows = {r[0]: r for r in g.metric_rows}
        self.assertEqual(rows["decode_8k_ms"][5], "ok (improved, unconfirmed)")
        self.assertTrue(any(ok and n == "all metrics" for _, n, ok, _ in g.checks))
        self.assertFalse(any(n == "decode_8k_ms" for _, n, ok, _ in g.checks if not ok))
        self.assertIn("warning", out)
        # matrix cell for the unconfirmed row passes
        cells, _ = self.cells([], g.metric_rows)
        self.assertEqual(cells["perf.decode_8k"]["cells"]["qwen_bf16"], gm.PASS)
        # one pair better, one not is also unconfirmed even when the mean gain exceeds tolerance
        g, _, _, _ = self.ratchet({"decode_8k_ms": self.bm(100.0, False)},
                                  {"decode_8k_ms": 70.0},
                                  {"decode_8k_ms": [60.0, 84.0]},
                                  {"decode_8k_ms": [80.0, 80.0]})
        self.assertEqual({r[0]: r for r in g.metric_rows}["decode_8k_ms"][5], "ok (improved, unconfirmed)")

    def test_ratchet_confirmed_in_both_pairs_and_record_command(self):
        g, calls, _, _ = self.ratchet({"decode_8k_ms": self.bm(100.0, False)},
                                      {"decode_8k_ms": 80.0},
                                      {"decode_8k_ms": [80.0, 80.5]},
                                      {"decode_8k_ms": [84.0, 84.5]})
        row = {r[0]: r for r in g.metric_rows}["decode_8k_ms"]
        self.assertEqual(row[5], "IMPROVED (A/B)")
        self.assertIn("(-", row[6])  # raw signed delta: a faster ms metric is negative
        fails = [(n, d) for st, n, ok, d in g.checks if not ok]
        self.assertTrue(any(n == "decode_8k_ms" for n, _ in fails))
        rerecord = [d for n, d in fails if n == "re-record the baseline"]
        self.assertEqual(rerecord, ["tools/gate perf --merge-baseline --metrics decode_8k_ms"])
        # the matrix cell shows FAIL for IMPROVED (A/B)
        cells, _ = self.cells([], g.metric_rows)
        self.assertEqual(cells["perf.decode_8k"]["cells"]["qwen_bf16"], gm.FAIL)
        # an improved multibench metric names the exact stage; a mixed group lists every key
        g2, _, _, _ = self.ratchet({"multi_4x_dflash_tps": self.bm(100.0, True, tol=3.0, commit="base000")},
                                   {"multi_4x_dflash_tps": 120.0},
                                   {"multi_4x_dflash_tps": [118.0, 119.0]},
                                   {"multi_4x_dflash_tps": [110.0, 110.0]})
        cmd = [d for _, n, ok, d in g2.checks if not ok and n == "re-record the baseline"]
        self.assertEqual(cmd, ["tools/gate exact perf --merge-baseline --metrics multi_4x_dflash_tps"])
        mixed = ("mixed_itl_p99_ms", "mixed_itl_mean_ms", "mixed_ttft_long_ms")
        g3, calls3, _, _ = self.ratchet(
            {k: self.bm(100.0, False, tol=5.0) for k in mixed},
            {k: 80.0 for k in mixed},
            {k: [80.0, 80.0] for k in mixed},
            {k: [90.0, 90.0] for k in mixed})
        cmd = [d for _, n, ok, d in g3.checks if not ok and n == "re-record the baseline"]
        self.assertEqual(cmd, ["tools/gate perf --merge-baseline --metrics " + ",".join(sorted(mixed))])
        # the mixed keys were A/B'd as one group of three keys on both arms
        ab = [keys for _, tag, keys in calls3 if tag in ("ab-new",) or tag.startswith("ab-base")]
        self.assertEqual(len(ab), 4)
        self.assertTrue(all(set(k) == set(mixed) for k in ab))

    def test_ratchet_rerecord_stage_hint_only_for_multibench_prefixes(self):
        # non-multibench FP8/Inkling metrics are produced by perf alone; only
        # *_multi_* metrics need their holder stage in the hint.
        for key, higher, tol, stages in [
            ("fp8_decode_8k_ms", False, 2.0, "perf"),
            ("inkling_decode_8k_ms", False, 2.0, "perf"),
            ("fp8_multi_1x_mtp_tps", True, 3.0, "fp8 perf"),
            ("inkling_multi_1x_plain_tps", True, 3.0, "inkling perf"),
        ]:
            with self.subTest(key=key):
                fresh, ab_new, ab_base = (120.0, [118.0, 119.0], [110.0, 110.0]) if higher else \
                                         (80.0, [80.0, 80.5], [84.0, 84.5])
                g, _, _, _ = self.ratchet(
                    {key: self.bm(100.0, higher, tol=tol)},
                    {key: fresh},
                    {key: ab_new},
                    {key: ab_base})
                cmd = [d for _, n, ok, d in g.checks if not ok and n == "re-record the baseline"]
                self.assertEqual(cmd, [f"tools/gate {stages} --merge-baseline --metrics {key}"])

    def test_ratchet_improved_to_regression(self):
        g, _, _, _ = self.ratchet({"decode_8k_ms": self.bm(100.0, False)},
                                  {"decode_8k_ms": 80.0},
                                  {"decode_8k_ms": [110.0, 111.0]},
                                  {"decode_8k_ms": [100.0, 100.0]})
        row = {r[0]: r for r in g.metric_rows}["decode_8k_ms"]
        self.assertEqual(row[5], "REGRESSION")
        self.assertTrue(any(n == "decode_8k_ms" and not ok for _, n, ok, _ in g.checks))
        self.assertFalse(any(n == "re-record the baseline" for _, n, _, _ in g.checks))
        cells, _ = self.cells([], g.metric_rows)
        self.assertEqual(cells["perf.decode_8k"]["cells"]["qwen_bf16"], gm.FAIL)

    def test_ratchet_new_metric_passes_stage_and_shows_not_run(self):
        g, _, _, _ = self.ratchet({"decode_8k_ms": self.bm(100.0, False)},
                                  {"decode_8k_ms": 100.0, "decode_64k_ms": 50.0},
                                  {}, {})
        rows = {r[0]: r for r in g.metric_rows}
        self.assertEqual(rows["decode_64k_ms"][5], "new")
        self.assertTrue(all(ok for _, _, ok, _ in g.checks))
        cells, _ = self.cells([], g.metric_rows)
        self.assertEqual(cells["perf.decode_64k"]["cells"]["qwen_bf16"], gm.NOT_RUN)
        self.assertEqual(cells["perf.decode_8k"]["cells"]["qwen_bf16"], gm.PASS)

    def test_ratchet_groups_sorted_by_base_sha(self):
        base = {"decode_8k_ms": self.bm(100.0, False, commit="bbbb"),
                "decode_64k_ms": self.bm(100.0, False, commit="aaaa")}
        fresh = {"decode_8k_ms": 80.0, "decode_64k_ms": 80.0}
        news = {k: [80.0, 80.0] for k in fresh}
        bases = {k: [90.0, 90.0] for k in fresh}
        g, calls, bins_calls, _ = self.ratchet(base, fresh, news, bases,
                                               base_shas={"decode_8k_ms": "bbbb", "decode_64k_ms": "aaaa"})
        # the A/B pairs are measured in sorted base-SHA order: aaaa then bbbb, each new/base/new/base
        order = [(bin_dir, tag) for bin_dir, tag, keys in calls if tag != "new"]
        self.assertEqual([x[1] for x in order],
                         ["ab-new", "ab-base-aaaa", "ab-new", "ab-base-aaaa",
                          "ab-new", "ab-base-bbbb", "ab-new", "ab-base-bbbb"])
        self.assertEqual(order[1][0], "<bins aaaa>")
        self.assertEqual(order[5][0], "<bins bbbb>")
        self.assertEqual([c[1] for c in bins_calls], ["aaaa", "bbbb"])
        # reporting names both buckets
        report = "\n".join(g.time_report(time.time() - 1))
        self.assertIn("A/B: 2 metric(s) outside tolerance (suspect none; improved decode_64k_ms, decode_8k_ms)", report)

    def test_ratchet_improved_stage_reporting(self):
        g, _, _, _ = self.ratchet({"decode_8k_ms": self.bm(100.0, False)},
                                  {"decode_8k_ms": 80.0},
                                  {"decode_8k_ms": [80.0, 80.0]},
                                  {"decode_8k_ms": [84.0, 84.0]})
        self.assertEqual(g.ab_metrics, ["decode_8k_ms"])
        self.assertEqual(g.ab_improved, ["decode_8k_ms"])
        self.assertEqual(g.ab_suspect, [])
        report = "\n".join(g.time_report(time.time() - 1))
        self.assertIn("A/B: 1 metric(s) outside tolerance (suspect none; improved decode_8k_ms)", report)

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

    def trial_catalog(self, prompt_source="ids", prefix="trial_"):
        """A marked trial checkpoint: no preset, no perf stage, reusing Qwen's recipes."""
        raw = self.raw()
        mid = "qwen_trial"
        trial = dict(raw["models"]["qwen_bf16"])
        for k in ("exact_stage", "kv_stage", "kv_spec_set"):
            trial.pop(k, None)
        trial.update(label="Qwen4 trial", path="models/qwen4-35b-a3b-trial", prefix=prefix,
                     primary=False, optional=False, quantized=False, no_preset=True,
                     stages=["fast", "sanitize"], kv_rows=[], holder={"gib": 0, "tag": "", "exact": False},
                     prompt_source=prompt_source)
        if prompt_source == "json":
            trial.update(sets=["1x"], drafters=["plain"],
                         prompt_files={"1x": ["bench/prompts/write.ids"]})
        raw["models"][mid] = trial
        raw["model_order"].insert(1, mid)
        raw["perf_order"].insert(1, mid)
        return gm._validate(raw), mid

    def test_marked_trial_model_needs_no_preset(self):
        """A `no_preset = true` trial entry validates without floors, projects safely,
        keeps every existing row/evidence cell unchanged, and marks its performance
        cells not applicable."""
        base = self.catalog()
        base_rows = {r["id"]: r for r in gm.matrix_rows(base)}
        c, mid = self.trial_catalog()
        self.assertTrue(c["models"][mid]["no_preset"])
        self.assertNotIn(mid, c["presets"])
        self.assertEqual(c["model_order"], ["qwen_bf16", mid, "qwen_fp8", "inkling", "nemochonk"])
        self.assertEqual(c["perf_order"], ["qwen_bf16", mid, "inkling", "qwen_fp8", "nemochonk"])
        self.assertEqual(gm.speed_keys(c, mid), [])
        self.assertEqual(gm.boot_keys(c, mid), [])
        with self.assertRaises(KeyError):
            gm.speed_keys(c, "not_a_model")
        rows = {r["id"]: r for r in gm.matrix_rows(c)}
        self.assertEqual(sorted(rows), sorted(base_rows))
        for rid, before in base_rows.items():
            self.assertEqual(rows[rid]["label"], before["label"], rid)
            for old_mid in base["model_order"]:
                self.assertEqual(rows[rid]["cells"][old_mid], before["cells"][old_mid], f"{rid}/{old_mid}")
        for rid in ("perf.decode_8k", "perf.multi.1x", "perf.mixed"):
            self.assertEqual(rows[rid]["cells"][mid], {"evidence": [], "na": "no preset"}, rid)
        projected = gate_module()._project(c)
        self.assertIn("trial_", projected["MODELS"])
        self.assertFalse([k for k in projected["MULTI_KEYS"] if k.startswith("trial_")])
        self.assertFalse([k for k in projected["MIXED_KEYS"] if k.startswith("trial_")])
        self.assertNotIn("trial_", projected["MIXED_AGENTS"])
        self.assertIn(c["models"][mid]["path"], gm.required_paths(c))
        gm.validate_tracked(REAL_ROOT, c)
        cov = gm.coverage(c, [], [])
        self.assertEqual(cov["models"], c["model_order"])
        perf_mixed = next(r for r in cov["rows"] if r["id"] == "perf.mixed")
        self.assertEqual(perf_mixed["cells"][mid], gm.NA)
        self.assertEqual(perf_mixed["na"][mid], "no preset")

    def test_trial_kv_formats_and_prefixes_do_not_leak_into_published_data(self):
        """A presetless Inkling trial declaring nvfp4 adds no tiny evidence rows, and
        a trial metric prefix never enters baseline tolerance classification."""
        base = self.catalog()
        base_rows = {r["id"]: r for r in gm.matrix_rows(base)}
        raw = self.raw()
        mid = "inkling_trial"
        trial = dict(raw["models"]["inkling"])
        for k in ("exact_stage", "kv_stage", "kv_spec_set"):
            trial.pop(k, None)
        trial.update(label="Inkling trial", path="models/inkling-2-mini-trial", prefix="inkling_trial_",
                     primary=False, optional=False, quantized=False, no_preset=True,
                     stages=["fast", "sanitize"], kv_dtypes=["bf16", "fp8", "nvfp4"], kv_rows=[],
                     holder={"gib": 0, "tag": "", "exact": False}, prompt_source="ids",
                     drafters=["plain"])
        raw["models"][mid] = trial
        raw["model_order"].insert(1, mid)
        raw["perf_order"].insert(1, mid)
        c = gm._validate(raw)
        rows = {r["id"]: r for r in gm.matrix_rows(c)}
        for rid in ("fast.tiny_graph", "fast.tiny_rowinv", "fast.tiny_detcheck"):
            self.assertEqual(rows[rid]["cells"]["inkling"], base_rows[rid]["cells"]["inkling"], rid)
        self.assertEqual(sorted(rows), sorted(base_rows))

        c, mid = self.trial_catalog(prefix="decode_")
        projected = gate_module()._project(c)
        self.assertNotIn("decode_", projected["PREFIXES"])
        self.assertIn("decode_", projected["MODELS"])
        k = "decode_8k_ms"
        kind = next((k[len(p):] for p in projected["PREFIXES"] if k.startswith(p)), k).split("_")[0]
        self.assertEqual(kind, "decode")

        # A trial-only prompt set adds no published matrix rows or release rows.
        raw = self.raw()
        raw["prompt_sets"]["3x"] = ["bench/prompts/write.ids", "bench/prompts/code.ids",
                                      "bench/prompts/analyze.ids"]
        trial = dict(raw["models"]["qwen_bf16"])
        for k in ("exact_stage", "kv_stage", "kv_spec_set"):
            trial.pop(k, None)
        mid = "qwen_trial"
        trial.update(label="Qwen4 trial", path="models/qwen4-35b-a3b-trial", prefix="trial_",
                     primary=False, optional=False, quantized=False, no_preset=True,
                     stages=["fast", "sanitize"], sets=["3x"], drafters=["plain"],
                     kv_dtypes=["bf16"], kv_rows=[], holder={"gib": 0, "tag": "", "exact": False})
        raw["models"][mid] = trial
        raw["model_order"].insert(1, mid)
        raw["perf_order"].insert(1, mid)
        c = gm._validate(raw)
        self.assertEqual(gm.set_names(c), gm.set_names(base))
        self.assertNotIn("3x", gm.set_names(c))
        self.assertEqual(sorted(r["id"] for r in gm.matrix_rows(c)), sorted(base_rows))

    def test_trial_json_prompt_preflight_loads(self):
        """A JSON-source trial (no preset, no mixed row) must not break gate's import-time
        JSON prompt preflight, which indexes MIXED_AGENTS."""
        c, mid = self.trial_catalog("json")
        projected = gate_module()._project(c)
        self.assertNotIn("trial_", projected["MIXED_AGENTS"])
        with open(os.path.join(REAL_ROOT, gm.MANIFEST), encoding="utf-8") as f:
            text = f.read()
        text = text.replace('model_order = ["qwen_bf16", "qwen_fp8", "inkling", "nemochonk"]',
                            'model_order = ["qwen_bf16", "qwen_trial", "qwen_fp8", "inkling", "nemochonk"]')
        text = text.replace('perf_order = ["qwen_bf16", "inkling", "qwen_fp8", "nemochonk"]',
                            'perf_order = ["qwen_bf16", "qwen_trial", "inkling", "qwen_fp8", "nemochonk"]')
        text += """

[models.qwen_trial]
label = "Qwen4 trial"
path = "models/qwen4-35b-a3b-trial"
arch = "qwen4"
tiny = "qwen"
oracles = "qwen"
prefix = "trial_"
primary = false
optional = false
quantized = false
no_preset = true
stages = ["fast", "sanitize"]
sets = ["1x"]
prompt_source = "json"
prompt_files = { 1x = ["bench/prompts/write.ids"] }
drafters = ["plain"]
kv_dtypes = ["bf16"]
kv_rows = []
holder = { gib = 0, tag = "", exact = false }
"""
        root = os.path.join(self.base, "trial-root")
        os.makedirs(os.path.join(root, "bench"), exist_ok=True)
        os.makedirs(os.path.join(root, "tools"), exist_ok=True)
        pathlib.Path(root, gm.MANIFEST).write_text(text)
        for name in ("gate", "gate_models.py", "quiet_lock.py", "knob-policy.json"):
            shutil.copy2(os.path.join(REAL_ROOT, "tools", name), os.path.join(root, "tools", name))
        mod = gate_module(root)
        self.assertEqual(mod.CATALOG["models"][mid]["no_preset"], True)
        self.assertIn("trial_", mod._P["MODELS"])

    def test_no_preset_marker_rejects_missing_conflicting_and_published(self):
        raw = self.raw()
        del raw["presets"]["inkling"]
        self.assert_rejected(raw, "no_preset = true")

        raw = self.raw()
        raw["models"]["inkling"]["no_preset"] = "yes"
        self.assert_rejected(raw, "models.inkling.no_preset")

        raw = self.raw()
        raw["models"]["qwen_bf16"]["no_preset"] = True
        self.assert_rejected(raw, "models.qwen_bf16.no_preset")

        raw = self.raw()
        raw["models"]["inkling"]["no_preset"] = True
        self.assert_rejected(raw, "models.inkling.no_preset")

        # A marked trial that also carries a preset is contradictory.
        raw = self.raw()
        trial = dict(raw["models"]["qwen_bf16"])
        for k in ("exact_stage", "kv_stage", "kv_spec_set"):
            trial.pop(k, None)
        mid = "qwen_trial"
        trial.update(label="Qwen4 trial", path="models/qwen4-35b-a3b-trial", prefix="trial_",
                     primary=False, optional=False, quantized=False, no_preset=True,
                     stages=["fast", "sanitize"], kv_rows=[], holder={"gib": 0, "tag": "", "exact": False})
        raw["models"][mid] = trial
        raw["model_order"].insert(1, mid)
        raw["perf_order"].insert(1, mid)
        preset = dict(raw["presets"]["qwen_bf16"], model=mid, quality=["fast.tiny_forward"])
        preset["decode"] = ["trial_decode_8k_ms", "trial_decode_64k_ms"]
        preset["prefill"] = ["trial_prefill_8k_tps", "trial_prefill_64k_tps"]
        preset["multibench"] = [f"trial_multi_{s}_{d}_tps" for s in ("4x", "2x", "1x")
                                for d in ("plain", "mtp", "dflash")]
        preset["mixed"] = ["trial_mixed_itl_p99_ms", "trial_mixed_itl_mean_ms", "trial_mixed_ttft_long_ms"]
        raw["presets"][mid] = preset
        self.assert_rejected(raw, "marked no_preset")

    def test_synthetic_model_reuses_a_recipe(self):
        """A new checkpoint that reuses an existing recipe needs no new row: it is
        discovered, gets its own metric prefix, keeps the prompt order and appears in
        the report's column order.  (Nothing here touches bench/models.toml.)"""
        c, mid = self.probe_catalog()
        self.assertEqual(c["model_order"], ["qwen_bf16", "qwen_probe", "qwen_fp8", "inkling", "nemochonk"])
        projected = gate_module()._project(c)
        self.assertEqual(list(projected["MODELS"]), ["", "probe_", "fp8_", "inkling_", "nemochonk_"])
        self.assertIn("probe_multi_4x_plain_tps", projected["MULTI_KEYS"])
        self.assertEqual(projected["MULTI_KEYS"]["probe_multi_2x_mtp_tps"], ("probe_", "2x", "mtp"))
        self.assertEqual(list(projected["SETS"]), ["4x", "2x", "1x"])
        m = gm.coverage(c, [("fast", "forwardcheck tiny", True, "ok"),
                            ("fast", "forwardcheck tiny, coded", True, "ok"),
                            ("fast", "forwardcheck tiny per-expert", True, "ok")], [])
        self.assertEqual(m["models"], ["qwen_bf16", "qwen_probe", "qwen_fp8", "inkling", "nemochonk"])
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

        def ctxbench(bin_dir, length, chunk, tag, model=None, slots=1):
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
        # `inkling_correct` reads the prompt ids from ROOT; the replay's ROOT is a temp dir
        prompt = self.raw()["fixtures"]["prompt_16k"]
        os.makedirs(os.path.dirname(os.path.join(self.base, prompt)), exist_ok=True)
        shutil.copy2(os.path.join(REAL_ROOT, prompt), os.path.join(self.base, prompt))
        mod.GATE_REF = ref
        stages = ["correct", "exact", "fp8", "inkling", "nemochonk", "perf"]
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
            g.cur_stage, g.stage_at = "nemochonk", 4
            g.stage_nemochonk()
            g.metrics = {k: v["value"] for k, v in g.baseline["metrics"].items()}
            g.cur_stage, g.stage_at = "perf", 5
            g.stage_perf()
        return [(s, n) for s, n, _, _ in g.checks], calls, measured

    def test_graphcheck_requirement_is_per_architecture(self):
        """Each architecture's graphcheck pattern accepts its own group-boundary
        line and rejects the other's; output missing the boundary line fails."""
        mod = gate_module()
        pat = mod.INK_REQUIRE["graphcheck"]

        def canned(arch, boundary):
            lines = [
                "negative control: call 4: 1 differ -> detected",
                "graph counters: eager hit 0, capture 0, capture_failed 0, eager_miss 12, ungraphable 0 (12 passes); flushes 0 (evicted 0), invalidated 0; graphed (1) hit 0, capture 3, capture_failed 0, eager_miss 0, ungraphable 2 (5 passes); flushes 0 (evicted 0), invalidated 0; graphed (2) hit 33, capture 0, capture_failed 0, eager_miss 0, ungraphable 2 (35 passes); flushes 0 (evicted 0), invalidated 0: consistent",
                "permutation replay: 11 traces, 90 calls bit-identical to eager",
            ]
            if boundary is not None:
                lines.append(f"group boundary ({arch}): {boundary}")
            lines.append("graphcheck: PASS")
            return "\n".join(lines) + "\n"

        qwen = canned("qwen4", "new key at 16->17 rows and 4->2 groups, as expected")
        inkling = canned("inkling2", "one key across both, as expected")
        for arch, own, other in (("qwen4", qwen, inkling), ("inkling2", inkling, qwen)):
            with self.subTest(arch=arch):
                self.assertIsNotNone(re.search(pat(arch), own, re.M))
                self.assertIsNone(re.search(pat(arch), other, re.M))
                self.assertIsNone(re.search(pat(arch), canned(arch, None), re.M))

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
        replayed = {"correct", "exact", "fp8", "inkling", "nemochonk", "perf"}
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
        self.assertGreater(len(checked), 80)  # not vacuous: 106 distinct labels today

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

        def ctxbench(bin_dir, length, chunk, tag, model=None, slots=1):
            seen.append(("ctx", tag, model))
            return 1.0, 2.0

        def boot(bin_dir, tag, model=None):
            seen.append(("boot", tag, model))
            return 3.0, 4.0, 5.0

        def multibench(key, files, engine, extra, model=None, bin_dir=None, hold="default", repeat=None):
            seen.append(("multi", key, model))
            return 0, "", 6.0

        g.ctxbench, g.boot, g.multibench = ctxbench, boot, multibench

        def mixed(bin_dir, tag, mid):
            seen.append(("mixed", tag, mod.CATALOG["models"][mid]["path"]))
            return {k: 8.0 for k in mod.CATALOG["presets"][mid]["mixed"]}

        g.mixed = mixed
        g.stages = ["exact", "fp8", "inkling", "nemochonk", "perf"]
        got = g.measure("./target/release", "new")
        self.assertEqual([s[1] for s in seen if s[0] == "ctx"],
                         ["8k new", "64k new", "inkling 8k new", "inkling 64k new",
                          "fp8 8k new", "fp8 64k new", "nemochonk 8k new", "nemochonk 64k new",
                          "nemochonk 4x8k new"])
        self.assertEqual([s[1] for s in seen if s[0] == "boot"],
                         ["new", "inkling new", "fp8 new", "nemochonk new"])
        self.assertEqual([s[0] for s in seen], ["ctx", "ctx", "mixed", "boot"] * 3 + ["ctx", "ctx", "ctx", "mixed", "boot"])
        self.assertEqual([s[2] for s in seen if s[0] == "ctx"],
                         ["models/qwen4-35b-a3b", "models/qwen4-35b-a3b", "models/inkling-2-mini",
                          "models/inkling-2-mini", "models/qwen4-35b-a3b-fp8", "models/qwen4-35b-a3b-fp8",
                          "models/nemochonk-nano-95b-a7b", "models/nemochonk-nano-95b-a7b",
                          "models/nemochonk-nano-95b-a7b"])
        self.assertEqual(len(got), 42)  # 18 ctxbench, 12 boot and 12 mixed metrics, no multibench
        self.assertEqual(got["inkling_decode_8k_ms"], 2.0)
        self.assertEqual(got["fp8_warm_first_s"], 5.0)
        self.assertEqual(got["nemochonk_decode_4x8k_ms"], 2.0)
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



    # ---- the --lib floor (#184) ------------------------------------------
    PKGS = ["-p", "tenyak-tokenizer", "-p", "tenyak-serve", "-p", "tenyak-engine",
            "-p", "tenyak-model", "-p", "tenyak-cuda", "-p", "tenyak-knobs"]

    def _git(self, root, *args, input=None, check=True):
        r = subprocess.run(["git", "-C", root, "-c", "user.email=t@example.invalid",
                            "-c", "user.name=t", "-c", "commit.gpgsign=false", *args],
                           capture_output=True, text=True, input=input)
        if check and r.returncode != 0:
            raise AssertionError(f"git {' '.join(args)}: {r.stdout}{r.stderr}")
        return r

    def _repo(self, name, files=None):
        root = os.path.join(self.base, name)
        os.makedirs(root)
        self._git(root, "init", "-q", "-b", "main")
        os.makedirs(os.path.join(root, "tools"), exist_ok=True)
        shutil.copy2(os.path.join(REAL_ROOT, "tools", "knob-policy.json"),
                     os.path.join(root, "tools", "knob-policy.json"))
        with open(os.path.join(root, ".gitignore"), "w") as f:
            f.write("tmp/\n")
        for path, text in (files or {}).items():
            full = os.path.join(root, path)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w") as f:
                f.write(text)
        self._commit(root, "base")
        return root

    def _commit(self, root, msg="c"):
        self._git(root, "add", "-A")
        self._git(root, "commit", "-q", "--allow-empty", "-m", msg)
        return self._head(root)

    def _head(self, root):
        return self._git(root, "rev-parse", "HEAD").stdout.strip()

    @staticmethod
    def _count_tests(root):
        n = 0
        base = os.path.join(root, "crates")
        for here, _, files in os.walk(base):
            for name in files:
                if name.endswith(".rs"):
                    with open(os.path.join(here, name)) as f:
                        n += f.read().count("#[test]")
        return n

    def _report(self, sha, count=386, *, stages=None, envline=None, header=None,
                rows=None, detail=None):
        stages = stages if stages is not None else "unit fast cpu sanitize correct exact nemochonk perf"
        lines = [header if header is not None else f"# gate PASS: {sha[:9]}",
                 f"2026-01-02T03:04:05, 56.0 min, stages: {stages}",
                 envline if envline is not None else "environment: default; gate-internal: none",
                 "",
                 "| stage | check | result | detail |",
                 "|---|---|---|---|"]
        if rows is None:
            rows = [("build", "cargo build --release", "pass", "ok"),
                    ("unit", "unit tests", "pass", detail if detail is not None else f"{count} passed")]
        lines += [f"| {s} | {n} | {r} | {d} |" for s, n, r, d in rows]
        lines += ["", "## time", "", "x"]
        return "\n".join(lines) + "\n"

    def _note(self, root, sha, count=386, **kw):
        self._git(root, "notes", "--ref=gate", "add", "-f", "-F", "-", sha,
                  input=self._report(sha, count, **kw))

    def _list_out(self, n, *, summaries=6, benchmarks=0, lines=None, extra=""):
        body = lines if lines is not None else [f"crate::t{i}: test" for i in range(n)]
        out = "\n".join(body) + ("\n" if body else "")
        for i in range(summaries):
            c = n if i == 0 else 0
            b = benchmarks if i == 0 else 0
            out += (f"{c} {'test' if c == 1 else 'tests'}, "
                    f"{b} {'benchmark' if b == 1 else 'benchmarks'}\n")
        return out + extra

    def _six(self, passed, *, summaries=6, ignored=0, filtered=0, failed=0,
             status="ok", skip=False, extra=""):
        rows = []
        for i in range(summaries):
            if i == 0:
                rows.append(f"test result: {status}. {passed} passed; {failed} failed; {ignored} ignored; "
                            f"0 measured; {filtered} filtered out; finished in 0.01s")
            else:
                rows.append("test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; "
                            "0 filtered out; finished in 0.01s")
        out = "\n".join(rows) + "\n"
        if skip:
            out += "some test ... ok\nskipping: no fixture\n"
        return out + extra

    def _floor_gate(self, root, out_fn, *, ack=None, list_out_fn=None, list_rc=0, test_rc=0):
        mod = gate_module()
        mod.ROOT = root
        args = types.SimpleNamespace(stages=["unit"], update_baseline=False, merge_baseline=False,
                                     allow_drift=False, base=None, no_build=True, lanes=1, metrics=None,
                                     baseline_file=None, allow_env=False)
        if ack is not None:
            args.ack_lib_removal = ack
        g = mod.Gate(args)
        g.stages, g.stage_at, g.cur_stage = ["unit"], 0, "unit"
        calls = []

        def run(name, cmd, env=None, real=False, timeout=3600, cwd=None, hold="default"):
            calls.append({"name": name, "cmd": list(cmd), "env": dict(env or {}), "cwd": cwd,
                          "real": real, "timeout": timeout, "hold": hold})
            if "--list" in cmd:
                out = list_out_fn(cwd) if list_out_fn else self._list_out(self._count_tests(cwd))
                return list_rc, out
            return test_rc, out_fn(root)

        g.run = run
        return g, mod, calls

    def _floor(self, root, out_fn, *, ack=None, list_out_fn=None, list_rc=0, test_rc=0):
        g, mod, calls = self._floor_gate(root, out_fn, ack=ack, list_out_fn=list_out_fn,
                                         list_rc=list_rc, test_rc=test_rc)
        with contextlib.redirect_stdout(io.StringIO()):
            g.unit_floor_row(self.PKGS)
        return g, mod, calls

    def test_unit_floor_merge_orders(self):
        """Real merges in both orders: the base evidence moves N -> N+1 -> N+2 with no
        gate edit, a stale smaller/different-tree/unrelated note never applies, and
        the old count is rejected once both additions are in."""
        root = self._repo("merges", {
            "tools/gate": "the gate file\n",
            "crates/tests/base.rs": "#[test]\nfn t_base() {}\n#[test]\nfn t_base2() {}\n",
        })
        base = self._head(root)
        N = self._count_tests(root)
        self.assertEqual(N, 2)
        self._note(root, base, N)
        # branch A adds one test in a disjoint file; its candidate PASS note is N+1
        self._git(root, "checkout", "-q", "-b", "branch-a", base)
        with open(os.path.join(root, "crates/tests/a.rs"), "w") as f:
            f.write("#[test]\nfn t_a() {}\n")
        a = self._commit(root, "add A")
        self._note(root, a, N + 1)
        # its own note cannot change its floor: the merge base is still base
        g, mod, _ = self._floor_gate(root, lambda r: self._six(self._count_tests(r)))
        with contextlib.redirect_stdout(io.StringIO()):
            g.unit_floor_row(self.PKGS)
        self.assertTrue(g.checks[-1][2], g.checks[-1])
        self.assertEqual(g.unit_floor["base"], base)
        self.assertEqual(g.unit_floor["minimum"], N)
        self.assertEqual(g.unit_floor["source"], f"note {base}")
        # branch B adds one test in another disjoint file; note N+1
        self._git(root, "checkout", "-q", "-b", "branch-b", base)
        with open(os.path.join(root, "crates/tests/b.rs"), "w") as f:
            f.write("#[test]\nfn t_b() {}\n")
        b = self._commit(root, "add B")
        self._note(root, b, N + 1)
        # an unrelated branch with a much higher note must never apply
        self._git(root, "checkout", "-q", "-b", "unrelated", base)
        with open(os.path.join(root, "crates/tests/u.rs"), "w") as f:
            f.write("#[test]\nfn t_u1() {}\n#[test]\nfn t_u2() {}\n#[test]\nfn t_u3() {}\n")
        u = self._commit(root, "unrelated")
        self._note(root, u, 99)

        trees, first_merges = [], []
        for i, (first, second) in enumerate(((a, b), (b, a))):
            with self.subTest(order="A then B" if first == a else "B then A"):
                self._git(root, "checkout", "-q", "-f", "main")
                self._git(root, "reset", "-q", "--hard", base)
                self._git(root, "merge", "--no-ff", "-q", "--no-edit", first)
                m1 = self._head(root)
                first_merges.append(m1)
                # an unnoted same-tree merge: its parent #2 carries the note
                g, mod, _ = self._floor_gate(root, lambda r: self._six(self._count_tests(r)))
                with contextlib.redirect_stdout(io.StringIO()):
                    g.unit_floor_row(self.PKGS)
                self.assertTrue(g.checks[-1][2], g.checks[-1])
                self.assertEqual(g.unit_floor["base"], m1)
                self.assertEqual(g.unit_floor["minimum"], N + 1)
                self.assertEqual(g.unit_floor["source"], f"note {first}")
                self._git(root, "merge", "--no-ff", "-q", "--no-edit", second)
                m2 = self._head(root)
                trees.append(self._git(root, "rev-parse", f"{m2}^{{tree}}").stdout.strip())
                # the second merge's parent #2 has a different tree: its N+1 note is stale
                self.assertEqual(mod.unit_floor_evidence(root, m2), (None, None, []))
                # local main itself is the candidate without independent evidence: refused
                g0, mod0, calls0 = self._floor_gate(root, lambda r: self._six(self._count_tests(r)))
                with contextlib.redirect_stdout(io.StringIO()):
                    g0.unit_floor_row(self.PKGS)
                self.assertFalse(g0.checks[-1][2])
                self.assertIn("candidate", g0.checks[-1][3])
                self.assertEqual([c for c in calls0 if "--list" in c["cmd"]], [])
                # a topic tip on top of m2 resolves the base to m2 and counts N+2 privately
                self._git(root, "checkout", "-q", "-b", f"topic-{i}", m2)
                with open(os.path.join(root, "README"), "w") as f:
                    f.write("no test change\n")
                tip = self._commit(root, "topic tip")
                g, mod, calls = self._floor_gate(root, lambda r: self._six(self._count_tests(r)))
                with contextlib.redirect_stdout(io.StringIO()):
                    g.unit_floor_row(self.PKGS)
                self.assertTrue(g.checks[-1][2], g.checks[-1])
                self.assertEqual(mod.unit_base(root), m2)
                self.assertEqual(g.unit_floor["base"], m2)
                self.assertEqual(g.unit_floor["minimum"], N + 2)
                self.assertEqual(g.unit_floor["source"], "generated base list")
                self.assertEqual(g.checks[-1][3], f"{N + 2} passed")
                self.assertTrue(any(c["name"] == "unit tests base list" for c in calls))
                # the old count N+1 is rejected after both additions
                g, mod, _ = self._floor_gate(root, lambda r: self._six(N + 1))
                with contextlib.redirect_stdout(io.StringIO()):
                    g.unit_floor_row(self.PKGS)
                self.assertFalse(g.checks[-1][2])
                self.assertIn(f"{N + 1} passed < min {N + 2}", g.checks[-1][3])
                # detached HEAD on the same tip: base is still m2, floor N+2
                self._git(root, "checkout", "-q", "--detach", tip)
                g, mod, _ = self._floor_gate(root, lambda r: self._six(N + 2))
                with contextlib.redirect_stdout(io.StringIO()):
                    g.unit_floor_row(self.PKGS)
                self.assertTrue(g.checks[-1][2], g.checks[-1])
                self.assertEqual(g.unit_floor["minimum"], N + 2)
                # main advancing beyond a fork: the fork's floor is its merge base m1
                self._git(root, "checkout", "-q", "-b", f"fork-{i}", m1)
                with open(os.path.join(root, "FORK"), "w") as f:
                    f.write("fork\n")
                self._commit(root, "fork tip")
                g, mod, _ = self._floor_gate(root, lambda r: self._six(N + 1))
                with contextlib.redirect_stdout(io.StringIO()):
                    g.unit_floor_row(self.PKGS)
                self.assertEqual(mod.unit_base(root), m1)
                self.assertTrue(g.checks[-1][2], g.checks[-1])
                self.assertEqual(g.unit_floor["minimum"], N + 1)
                self.assertEqual(g.unit_floor["source"], f"note {first}")
                # a stale smaller note on parent #1 (m1) must not apply to m2's candidate
                self._note(root, m1, 1)
                self._git(root, "checkout", "-q", "-f", f"topic-{i}")
                g, mod, _ = self._floor_gate(root, lambda r: self._six(N + 2))
                with contextlib.redirect_stdout(io.StringIO()):
                    g.unit_floor_row(self.PKGS)
                self.assertTrue(g.checks[-1][2], g.checks[-1])
                self.assertEqual(g.unit_floor["minimum"], N + 2)
                self.assertEqual(g.unit_floor["source"], "generated base list")
        self.assertEqual(len(set(trees)), 1)
        for m in first_merges + [self._git(root, "rev-parse", "main").stdout.strip()]:
            self.assertEqual(self._git(root, "diff", "--exit-code", base, m, "--", "tools/gate").returncode, 0)
        self.assertEqual(self._git(root, "diff", "--exit-code", base, "main", "--", "tools/gate").returncode, 0)

    def test_unit_floor_bootstrap(self):
        """The real legacy Markdown shape and a #113-style larger count; every
        unusable note kind falls back to the committed base's private `--list` count;
        no main, partial/failed listings, cleanup and exact base cwd/env/argv."""
        root = self._repo("boot", {
            "tools/gate": "gate\n",
            "crates/tests/a.rs": "#[test]\nfn t1() {}\n",
        })
        base = self._head(root)
        mod = gate_module()
        legacy = (
            f"# gate PASS: {base[:9]}\n"
            "2026-12-16T01:07:25, 64.5 min, stages: unit fast cpu sanitize correct exact fp8 inkling nemochonk perf\n"
            "environment: default; gate-internal: TENYAK_GATE_INNER=1 TENYAK_GPU_LEASE=0\n"
            "\n| stage | check | result | detail |\n|---|---|---|---|\n"
            "| build | cargo build --release | pass | ok |\n"
            "| unit | clippy warning-free | pass | no warnings |\n"
            "| unit | unit tests | pass | 371 passed |\n"
            "| fast | opstest | pass | 20 checks, 0 failed |\n"
            "\n## model × check\n\n| check | Qwen4 BF16 |\n|---|---|\n")
        self.assertEqual(mod.unit_note_count(legacy, base), 371)
        self.assertEqual(mod.unit_note_count(legacy.replace("371 passed", "386 passed"), base), 386)
        good = self._report(base, 386)
        self.assertEqual(mod.unit_note_count(good, base), 386)
        bads = {
            "wrong sha": self._report(base, 386, header="# gate PASS: deadbeef0"),
            "dirty tree": self._report(base, 386, header=f"# gate PASS: {base[:9]} (dirty tree)"),
            "non-default env": self._report(
                base, 386, envline="environment: **non-default** (--allow-env): x; gate-internal: none; not usable as a baseline"),
            "non-default clean header": self._report(base, 386, envline="environment: non-default; gate-internal: none"),
            "partial stages": self._report(base, 386, stages="unit fast cpu"),
            "duplicate row": self._report(base, 386, rows=[("unit", "unit tests", "pass", "386 passed"),
                                                            ("unit", "unit tests", "pass", "386 passed")]),
            "failed row": self._report(base, 386, rows=[("unit", "unit tests", "**FAIL**", "386 passed")]),
            "malformed detail": self._report(base, 386, detail="386 tests"),
            "zero count": self._report(base, 386, detail="0 passed"),
            "leading zero": self._report(base, 386, detail="0386 passed"),
            "other target": self._report(base, 386, rows=[("fast", "unit tests", "pass", "386 passed")]),
            "step only": self._report(base, 386, rows=[("build", "cargo build --release", "pass", "ok")])
                         + '{"name": "unit tests", "detail": "386 passed"}\n',
            "malformed row": good.replace("| unit | unit tests | pass | 386 passed |", "| unit | unit tests | pass |"),
            "missing table": good.replace("| stage | check | result | detail |", "| stage | check | result |"),
            "no env line": good.replace("environment: default; gate-internal: none\n", ""),
        }
        for name, text in bads.items():
            with self.subTest(note=name):
                self.assertIsNone(mod.unit_note_count(text, base))

        # candidate topic branch on top of the base commit (main holds the base)
        self._git(root, "checkout", "-q", "-b", "topic", base)
        with open(os.path.join(root, "crates/tests/b.rs"), "w") as f:
            f.write("#[test]\nfn t2() {}\n")
        tip = self._commit(root, "tip")
        self.assertEqual(self._count_tests(root), 2)

        # no notes: the private base listing sets the floor; candidate 385 < base 386 fails on run one
        g, mod, calls = self._floor(root, lambda r: self._six(385),
                                    list_out_fn=lambda cwd: self._list_out(386))
        self.assertFalse(g.checks[-1][2])
        self.assertIn("385 passed < min 386", g.checks[-1][3])
        self.assertEqual(g.unit_floor["base"], base)
        self.assertEqual(g.unit_floor["minimum"], 386)
        self.assertEqual(g.unit_floor["source"], "generated base list")
        # every unusable note kind is a diagnosed miss and uses the same discovery path
        for name, text in bads.items():
            with self.subTest(fallback=name):
                self._git(root, "notes", "--ref=gate", "add", "-f", "-F", "-", base, input=text)
                g, mod, calls = self._floor(root, lambda r: self._six(386),
                                            list_out_fn=lambda cwd: self._list_out(386))
                self.assertTrue(g.checks[-1][2], g.checks[-1])
                self.assertEqual(g.unit_floor["minimum"], 386)
                self.assertEqual(g.unit_floor["source"], "generated base list")
        self._git(root, "notes", "--ref=gate", "remove", base)

        # exact base cwd, env and argv; archive holds the base tree, not the candidate's
        seen = {}

        def snapshot(cwd):
            seen["cwd"] = cwd
            seen["files"] = sorted(os.listdir(os.path.join(cwd, "crates/tests")))
            with open(os.path.join(cwd, "crates/tests/a.rs")) as f:
                seen["a"] = f.read()
            return self._list_out(self._count_tests(cwd))

        g, mod, calls = self._floor(root, lambda r: self._six(2), list_out_fn=snapshot)
        self.assertTrue(g.checks[-1][2], g.checks[-1])
        self.assertEqual(g.unit_floor["minimum"], 1)
        self.assertEqual(g.checks[-1][3], "2 passed")
        discovery = [c for c in calls if "--list" in c["cmd"]]
        self.assertEqual(len(discovery), 1)
        d = discovery[0]
        self.assertEqual(d["cmd"], ["cargo", "test", "--release", "--locked", *self.PKGS, "--lib", "--", "--list"])
        self.assertEqual(d["name"], "unit tests base list")
        self.assertTrue(d["cwd"].startswith(g.dir + os.sep), d["cwd"])
        parent = os.path.dirname(d["cwd"])
        self.assertTrue(os.path.basename(parent).startswith("unit-floor-"), parent)
        self.assertEqual(seen["cwd"], d["cwd"])
        self.assertEqual(seen["files"], ["a.rs"])
        self.assertIn("fn t1()", seen["a"])
        self.assertNotIn("fn t2()", seen["a"])
        self.assertEqual(d["env"], {
            "CUDA_VISIBLE_DEVICES": "", "TENYAK_HOLD": "0",
            "CARGO_TARGET_DIR": os.path.join(parent, "target"),
            "TENYAK_KERNEL_DIR": os.path.join(d["cwd"], "kernels"),
        })
        self.assertEqual(d["real"], False)
        candidate = [c for c in calls if "--list" not in c["cmd"]]
        self.assertEqual(len(candidate), 1)
        self.assertEqual(candidate[0]["cmd"],
                         ["cargo", "test", "--release", "-q", *self.PKGS, "--lib", "--", "--nocapture"])
        self.assertEqual(candidate[0]["env"], mod.CPU_ENV)
        self.assertFalse([x for x in os.listdir(g.dir) if x.startswith("unit-floor-")])

        # partial, failed, zero and malformed base listings fail; never fall back to zero
        cases = [
            ("rc", dict(list_rc=1, list_out_fn=lambda c: "error: could not compile `x`\n"), "cannot build/list"),
            ("partial", dict(list_out_fn=lambda c: self._list_out(386, summaries=5)), "5 libtest summaries"),
            ("zero", dict(list_out_fn=lambda c: self._list_out(0)), "no lib tests"),
            ("benchmarks", dict(list_out_fn=lambda c: self._list_out(1, benchmarks=1)), "benchmarks"),
            ("mismatch", dict(list_out_fn=lambda c: self._list_out(3, lines=[f"crate::t{i}: test" for i in range(4)])),
             "4 test lines, summaries say 3"),
        ]
        for name, kw, needle in cases:
            with self.subTest(listing=name):
                g, mod, _ = self._floor(root, lambda r: self._six(1), **kw)
                self.assertFalse(g.checks[-1][2], g.checks[-1])
                self.assertIn(base[:9], g.checks[-1][3])
                self.assertIn(needle, g.checks[-1][3])
                self.assertIsNone(g.unit_floor["minimum"])
                self.assertFalse([x for x in os.listdir(g.dir) if x.startswith("unit-floor-")])

        # no main at all is refused with a fetch hint, without running cargo
        nomain = self._repo("nomain", {"crates/tests/a.rs": "#[test]\nfn t() {}\n"})
        self._git(nomain, "branch", "-m", "main", "topic")
        g, mod, calls = self._floor_gate(nomain, lambda r: self._six(1))
        with contextlib.redirect_stdout(io.StringIO()):
            g.unit_floor_row(self.PKGS)
        self.assertFalse(g.checks[-1][2])
        self.assertIn("fetch", g.checks[-1][3])
        self.assertEqual(calls, [])

        # a local-only main that is the candidate without note evidence requires a fetched main
        lon = self._repo("localmain", {"crates/tests/a.rs": "#[test]\nfn t() {}\n"})
        g, mod, calls = self._floor_gate(lon, lambda r: self._six(1))
        with contextlib.redirect_stdout(io.StringIO()):
            g.unit_floor_row(self.PKGS)
        self.assertFalse(g.checks[-1][2])
        self.assertIn("local-only main candidate", g.checks[-1][3])
        self.assertEqual(calls, [])
        # ... while independent note evidence on that commit is accepted
        lsha = self._head(lon)
        self._note(lon, lsha, 1)
        g, mod, calls = self._floor_gate(lon, lambda r: self._six(1))
        with contextlib.redirect_stdout(io.StringIO()):
            g.unit_floor_row(self.PKGS)
        self.assertTrue(g.checks[-1][2], g.checks[-1])
        self.assertEqual(g.unit_floor["minimum"], 1)
        self.assertEqual(g.unit_floor["source"], f"note {lsha}")

        # HEAD == refs/remotes/tenyak/main without a note is a fetched base, not a
        # local-only candidate: private discovery counts it (pass N, fail N-1)
        rh = self._repo("remotehead", {"crates/tests/a.rs": "#[test]\nfn t() {}\n"})
        rh_sha = self._head(rh)
        self._git(rh, "update-ref", "refs/remotes/tenyak/main", rh_sha)
        g, mod, calls = self._floor_gate(rh, lambda r: self._six(5),
                                         list_out_fn=lambda cwd: self._list_out(5))
        with contextlib.redirect_stdout(io.StringIO()):
            g.unit_floor_row(self.PKGS)
        self.assertTrue(g.checks[-1][2], g.checks[-1])
        self.assertEqual(g.unit_floor["base"], rh_sha)
        self.assertEqual(g.unit_floor["minimum"], 5)
        self.assertEqual(g.unit_floor["source"], "generated base list")
        self.assertTrue(any(c["name"] == "unit tests base list" for c in calls))
        g, mod, calls = self._floor_gate(rh, lambda r: self._six(4),
                                         list_out_fn=lambda cwd: self._list_out(5))
        with contextlib.redirect_stdout(io.StringIO()):
            g.unit_floor_row(self.PKGS)
        self.assertFalse(g.checks[-1][2])
        self.assertIn("4 passed < min 5", g.checks[-1][3])

        # the remote main is preferred over a local main that moved ahead of it
        rem = self._repo("remotes", {"crates/tests/a.rs": "#[test]\nfn t0() {}\n"})
        rb = self._head(rem)
        self._git(rem, "checkout", "-q", "-b", "topic", rb)
        with open(os.path.join(rem, "TOPIC"), "w") as f:
            f.write("t\n")
        self._commit(rem, "topic")
        self._git(rem, "checkout", "-q", "main")
        with open(os.path.join(rem, "MAIN"), "w") as f:
            f.write("m\n")
        self._commit(rem, "local main ahead")
        self._git(rem, "update-ref", "refs/remotes/tenyak/main", rb)
        self._git(rem, "checkout", "-q", "topic")
        self.assertEqual(mod.unit_base(rem), rb)
        # origin/main is next, then one unique other remote main; two others are ambiguous
        self._git(rem, "update-ref", "-d", "refs/remotes/tenyak/main")
        self._git(rem, "update-ref", "refs/remotes/origin/main", rb)
        self.assertEqual(mod.unit_base(rem), rb)
        self._git(rem, "update-ref", "-d", "refs/remotes/origin/main")
        self._git(rem, "update-ref", "refs/remotes/upstream/main", rb)
        self.assertEqual(mod.unit_base(rem), rb)
        self._git(rem, "update-ref", "refs/remotes/other/main", rb)
        with self.assertRaises(mod.UnitFloorError) as x:
            mod.unit_base(rem)
        self.assertIn("multiple remote main refs", str(x.exception))
        self._git(rem, "update-ref", "-d", "refs/remotes/upstream/main")
        self._git(rem, "update-ref", "-d", "refs/remotes/other/main")
        # a criss-cross history has two merge bases: refused, never silently one
        cc = self._repo("crisscross", {"crates/tests/a.rs": "#[test]\nfn t0() {}\n"})
        r0 = self._head(cc)
        self._git(cc, "checkout", "-q", "-b", "left", r0)
        with open(os.path.join(cc, "L"), "w") as f:
            f.write("l\n")
        left = self._commit(cc, "left")
        self._git(cc, "checkout", "-q", "-b", "right", r0)
        with open(os.path.join(cc, "R"), "w") as f:
            f.write("r\n")
        right = self._commit(cc, "right")
        self._git(cc, "checkout", "-q", "left")
        self._git(cc, "merge", "--no-ff", "-q", "--no-edit", right)
        m1 = self._head(cc)
        self._git(cc, "checkout", "-q", "right")
        self._git(cc, "merge", "--no-ff", "-q", "--no-edit", left)
        m2 = self._head(cc)
        self._git(cc, "update-ref", "refs/heads/main", m2)
        self._git(cc, "checkout", "-q", "left")
        with self.assertRaises(mod.UnitFloorError) as x:
            mod.unit_base(cc)
        self.assertIn("ambiguous history", str(x.exception))

    def test_unit_floor_removal(self):
        """The real unit callback with synthetic six-summary cargo output: growth,
        loss, exact/stale/wrong/invalid acknowledgements, report round trip, the
        #87/#137 refusals, and the other four CPU targets' unchanged thresholds."""
        root = self._repo("removal", {
            "tools/gate": "gate\n",
            "crates/tests/a.rs": "#[test]\nfn t1() {}\n",
        })
        base = self._head(root)
        self._note(root, base, 100)
        self._git(root, "checkout", "-q", "-b", "topic", base)
        with open(os.path.join(root, "TIP"), "w") as f:
            f.write("tip\n")
        tip = self._commit(root, "tip")

        def emitted(g, sha):
            g.stages = ["unit", "fast", "cpu", "sanitize", "correct", "exact", "nemochonk", "perf"]
            with contextlib.redirect_stdout(io.StringIO()):
                rc = g.finish(sha, False, time.time() - 60)
            self.assertEqual(rc, 0)
            data = json.loads(pathlib.Path(g.dir, "report.json").read_text())
            report = pathlib.Path(g.dir, "report.md").read_text()
            return data, report

        # growth: 101 >= 100; row text stays exactly "N passed"
        g, mod, _ = self._floor(root, lambda r: self._six(101))
        self.assertTrue(g.checks[-1][2], g.checks[-1])
        self.assertEqual(g.checks[-1][3], "101 passed")
        self.assertEqual(g.unit_floor, {"base": base, "source": f"note {base}", "minimum": 100,
                                         "observed": 101, "acknowledged": None})
        data, report = emitted(g, tip)
        self.assertEqual(data["unit_floor"], g.unit_floor)
        self.assertIn(f"unit floor: base {base}, source note {base}, minimum 100, observed 101", report)
        self.assertEqual(mod.unit_note_count(report, tip), 101)
        note_text = self._git(root, "notes", "--ref=gate", "show", tip).stdout
        self.assertIn("# gate PASS: " + tip[:9], note_text)
        self.assertIn("unit floor:", note_text)
        self.assertEqual(mod.unit_note_count(note_text, tip), 101)

        # loss fails without an acknowledgement
        g, _, _ = self._floor(root, lambda r: self._six(99))
        self.assertFalse(g.checks[-1][2])
        self.assertIn("99 passed < min 100", g.checks[-1][3])
        self.assertEqual(g.unit_floor["observed"], 99)

        # exact acknowledgement passes, keeps row text, is recorded outside the table,
        # and the emitted PASS feeds back to the note reader as the new count
        g, mod, _ = self._floor(root, lambda r: self._six(99), ack=[["1", "184"]])
        self.assertTrue(g.checks[-1][2], g.checks[-1])
        self.assertEqual(g.checks[-1][3], "99 passed")
        self.assertEqual(g.unit_floor["acknowledged"], {"delta": 1, "issue": 184})
        data, report = emitted(g, tip)
        self.assertEqual(data["unit_floor"]["acknowledged"], {"delta": 1, "issue": 184})
        self.assertIn("acknowledged delta 1 (#184)", report)
        self.assertEqual(mod.unit_note_count(report, tip), 99)

        # stale and wrong acknowledgements: no loss, larger loss, smaller loss, zero remaining
        for out, ack in ((100, [["1", "184"]]), (98, [["1", "184"]]), (99, [["2", "184"]]),
                         (100, [["100", "184"]])):
            with self.subTest(out=out, ack=ack):
                g, _, _ = self._floor(root, lambda r, n=out: self._six(n), ack=ack)
                self.assertFalse(g.checks[-1][2], g.checks[-1])
                self.assertEqual(g.unit_floor["observed"], None if ack[0][0] == "100" else out)

        # invalid acknowledgements: zero, leading zero, plus, underscore, non-ASCII digit, duplicate
        for raw in ([["0", "184"]], [["1", "0"]], [["+1", "184"]], [["01", "184"]], [["1_0", "184"]],
                    [["１", "184"]], [["1", "184"], ["1", "185"]]):
            with self.subTest(bad_ack=raw):
                g, _, _ = self._floor(root, lambda r: self._six(99), ack=raw)
                self.assertFalse(g.checks[-1][2], g.checks[-1])
        # the CLI refuses invalid/repeated/unit-less acknowledgements before any run directory
        for argv in (["fast", "--ack-lib-removal", "1", "184"],
                     ["unit", "--ack-lib-removal", "1", "184", "--ack-lib-removal", "2", "185"],
                     ["unit", "--ack-lib-removal", "+1", "184"],
                     ["unit", "--ack-lib-removal", "0", "184"],
                     ["unit", "--ack-lib-removal", "1", "01"]):
            with self.subTest(argv=argv):
                cli = gate_module()
                old = sys.argv
                sys.argv = ["tools/gate", *argv]
                try:
                    with contextlib.redirect_stderr(io.StringIO()) as err:
                        with self.assertRaises(SystemExit) as x:
                            cli.main()
                    self.assertEqual(x.exception.code, 2, err.getvalue())
                    self.assertIn("--ack-lib-removal", err.getvalue())
                finally:
                    sys.argv = old

        # every #87/#137 refusal stays, with ample passing tests and with a valid ack
        refusals = [
            ("missing summaries", self._six(100, summaries=5), None, 0, "summaries"),
            ("ignored", self._six(100, ignored=2), None, 0, "ignored"),
            ("filtered", self._six(100, filtered=1), None, 0, "filtered out"),
            ("failed field", self._six(100, failed=1), None, 0, "failed fields"),
            ("failed summary", self._six(100, failed=1, status="FAILED"), None, 0, "FAILED"),
            ("rc nonzero", self._six(100), None, 1, "rc=1"),
            ("printed skip", self._six(100, skip=True), None, 0, "forbidden output"),
            ("skip with valid ack", self._six(99, skip=True), [["1", "184"]], 0, "forbidden output"),
        ]
        for name, out, ack, rc, needle in refusals:
            with self.subTest(refusal=name):
                g, _, _ = self._floor(root, lambda r, o=out: o, ack=ack, test_rc=rc)
                self.assertFalse(g.checks[-1][2], g.checks[-1])
                self.assertIn(needle, g.checks[-1][3])

        # the other CPU targets keep their hand-set thresholds and forbid markers
        g, mod, _ = self._floor_gate(root, lambda r: self._six(100))
        captured = {}

        def fake_cargo_test(stage, name, cmd, min_passed, forbid=None, env=None, **kw):
            captured[name] = (min_passed, forbid)

        g.cargo_test = fake_cargo_test
        for stage, name, fn in g.unit_items():
            if name in ("ffi_check tests", "lt_pins tests", "sampler tests", "tokenizer crosscheck", "doc tests"):
                fn()
        self.assertEqual(captured, {
            "ffi_check tests": (18, None),
            "lt_pins tests": (1, None),
            "sampler tests": (16, None),
            "tokenizer crosscheck": (10, "skipping: no vocabulary"),
            "doc tests": (2, None),
        })

    # ---- #170: the uncapped FP32 decodecheck row -------------------------
    def _dc_good(self, checks=204, *, failures=(), status="all passed"):
        lines = []
        for i in range(8):
            lines.append(f"{f'step.{i}.qsa.3.topk_indices':<40} ok (0 of 35 entries differ)")
            for j in range(4):
                n = f"step.{i}.router.{j}.topk_indices"
                lines.append(f"{n:<40} ok (0 of 2 entries differ)")
        for name in failures:
            lines.append(f"{name:<40} FAIL (max abs 0.5 > 0.02)")
        lines += ["", f"{checks} checks over 32 prefill tokens + 8 decode steps, {status}"]
        return "\n".join(lines) + "\n"

    def test_decodecheck_uncapped_callback_and_verdict(self):
        """The new fast row's actual callback: exact argv/env (FP32 golden), and the
        uncapped verdict accepts only a completed proof of all 8 QSA (I32, 35) and all
        32 router (I64, 2) integer tensors with only the pinned floats failing."""
        mod = gate_module()
        known = ("step.7.deltanet.2.core", "step.7.deltanet.2.norm_out", "step.7.deltanet.2.out")
        good = self._dc_good()
        fp32 = self._dc_good(488, failures=known, status="SOME FAILED")
        g = self._gate(mod, stages=("fast",))
        items = g.tiny_items()
        rows = [i for i in items if i[1] == "decodecheck uncapped"]
        self.assertEqual(len(rows), 1)
        self.assertEqual([i[1] for i in items].index("decodecheck uncapped"),
                         [i[1] for i in items].index("decodecheck coded") + 1)
        calls = []

        def run(name, cmd, env=None, real=False, timeout=3600, cwd=None, hold="default"):
            calls.append((name, list(cmd), env))
            return 1, fp32

        g.run = run
        rows[0][2]()
        self.assertEqual(calls, [(
            "decodecheck uncapped",
            [f"{mod.T}/decodecheck", mod.TINY_MODELS[0], mod.TINY_QWEN["goldens"]["fp32"]],
            None)])
        self.assertEqual(g.checks[-1][:3], ("fast", "decodecheck uncapped", True))
        v = mod.decodecheck_uncapped_verdict
        self.assertTrue(v(0, good)[0])
        self.assertTrue(v(1, fp32)[0])
        self.assertTrue(v(1, "lease chatter\n" + fp32 + "\ntrailing\n")[0])
        qsa_line = lambda i: f"{f'step.{i}.qsa.3.topk_indices':<40} ok (0 of 35 entries differ)"
        router_line = lambda i, j: (f"{f'step.{i}.router.{j}.topk_indices':<40} "
                                    f"ok (0 of 2 entries differ)")
        bads = {
            "panic despite matching prefix": (101, fp32 + "thread 'main' panicked\n"),
            "rc 1 clean": (1, good),
            "rc 0 pinned floats": (0, fp32),
            "pinned floats with all-passed summary": (1, fp32.replace("SOME FAILED", "all passed")),
            "empty zip": (0, ""),
            "capped run": (0, "\n".join(router_line(i, j) for i in range(8) for j in range(4))
                           + "\n8 checks over 32 prefill tokens + 8 decode steps, all passed\n"),
            "missing QSA step": (1, fp32.replace(qsa_line(4) + "\n", "")),
            "duplicate QSA step": (1, fp32 + qsa_line(4) + "\n"),
            "wrong QSA length": (1, fp32.replace(
                qsa_line(2),
                f"{'step.2.qsa.3.topk_indices':<40} FAIL (length: engine 34, golden 35)")),
            "one I32 difference": (1, fp32.replace(
                qsa_line(0),
                f"{'step.0.qsa.3.topk_indices':<40} FAIL (1 of 35 entries differ)")),
            "one I32 difference with pinned floats": (1, fp32.replace(
                qsa_line(3),
                f"{'step.3.qsa.3.topk_indices':<40} FAIL (1 of 35 entries differ)")),
            "missing router": (1, fp32.replace(router_line(5, 2) + "\n", "")),
            "duplicate router": (1, fp32 + router_line(1, 0) + "\n"),
            "router difference": (1, fp32.replace(
                router_line(3, 1),
                f"{'step.3.router.1.topk_indices':<40} FAIL (1 of 2 entries differ)")),
            "missing pinned float": (1, fp32.replace(
                f"{known[2]:<40} FAIL (max abs 0.5 > 0.02)\n", "")),
            "unexpected float failure": (1, fp32.replace(
                "\n\n", f"\n{'step.6.deltanet.0.core':<40} FAIL (max abs 0.5 > 0.02)\n\n", 1)),
            "prefill failure": (1, fp32.replace(
                "\n\n", f"\n{'prefill.foo':<40} FAIL (length: engine 1, golden 2)\n\n", 1)),
            "missing summary": (1, fp32.replace(
                "\n488 checks over 32 prefill tokens + 8 decode steps, SOME FAILED\n", "")),
            "duplicate summary": (1, fp32 + "488 checks over 32 prefill tokens + 8 decode steps, SOME FAILED\n"),
            "wrong step count in summary": (1, fp32.replace("8 decode steps", "7 decode steps")),
            "zero checks summary": (1, fp32.replace("488 checks", "0 checks")),
            "SOME FAILED without failures": (1, good.replace("all passed", "SOME FAILED")),
            "trailing summary text": (1, fp32.replace("SOME FAILED", "SOME FAILED extra")),
        }
        for name, (rc, out) in bads.items():
            with self.subTest(bad=name):
                ok, why = v(rc, out)
                self.assertFalse(ok, f"{name}: {why}")
                self.assertTrue(why)
        # the callback itself marks a bad log as a failed row
        g.run = lambda name, cmd, **kw: (0, "")
        rows[0][2]()
        self.assertFalse(g.checks[-1][2])

    def test_decodecheck_uncapped_bf16_callback_and_verdict(self):
        """The BF16 row (#189): exact argv, and a verdict that takes exactly the measured outcome:
        step 0 order-only, steps 1-7 exact, the FP32 row's three floats and one more."""
        mod = gate_module()
        self.assertEqual(mod.DECODECHECK_KNOWN_BF16, [
            "step.6.deltanet.0.core", "step.7.deltanet.2.core", "step.7.deltanet.2.norm_out",
            "step.7.deltanet.2.out"])
        exact = lambda i: f"{f'step.{i}.qsa.3.topk_indices':<40} ok (0 of 35 entries differ)"
        order = lambda i, n=8: (f"{f'step.{i}.qsa.3.topk_indices':<40} ok (immaterial: {n} of 35 entries differ "
                                f"in order only, every causal position selected)")
        all_exact = self._dc_good(488, failures=mod.DECODECHECK_KNOWN_BF16, status="SOME FAILED")
        good = all_exact.replace(exact(0), order(0))
        g = self._gate(mod, stages=("fast",))
        items = g.tiny_items()
        names = [i[1] for i in items]
        self.assertEqual(names.count("decodecheck uncapped bf16"), 1)
        at = names.index("decodecheck uncapped bf16")
        self.assertEqual(at, names.index("decodecheck uncapped") + 1)
        calls = []

        def run(name, cmd, env=None, real=False, timeout=3600, cwd=None, hold="default"):
            calls.append((name, list(cmd), env))
            return 1, good

        g.run = run
        items[at][2]()
        self.assertEqual(calls, [(
            "decodecheck uncapped bf16",
            [f"{mod.T}/decodecheck", mod.TINY_MODELS[0], mod.TINY_QWEN["goldens"]["bf16"]],
            None)])
        self.assertEqual(g.checks[-1][:3], ("fast", "decodecheck uncapped bf16", True))
        v = mod.decodecheck_uncapped_verdict
        self.assertEqual(v(1, good, "bf16"), (
            True, "488 checks; 8 QSA (step 0 order-only) + 32 router integer tensors proven; pinned floats only"))
        fp32_only = self._dc_good(488, failures=mod.DECODECHECK_KNOWN, status="SOME FAILED")
        bads = {
            "all exact": all_exact,
            "the FP32 row's three floats only": fp32_only.replace(exact(0), order(0)),
            "order-only at step 1": good.replace(exact(1), order(1)),
            "4 of 35 at step 0": good.replace(order(0), order(0, 4)),
            "0 of 35 order-only at step 0": good.replace(order(0), order(0, 0)),
            "a QSA FAIL": good.replace(exact(3), f"{'step.3.qsa.3.topk_indices':<40} FAIL (8 of 35 entries differ; "
                                       "row 0: the budget binds: order is compared exactly)"),
            "step 0 twice": good + order(0) + "\n",
            "step 0 missing": good.replace(order(0) + "\n", ""),
            "a fifth float": good.replace(
                "\n\n", f"\n{'step.6.deltanet.0.norm_out':<40} FAIL (max abs 0.5 > 0.02)\n\n", 1),
        }
        for name, out in bads.items():
            with self.subTest(bad=name):
                self.assertNotEqual(out, good)
                self.assertFalse(v(1, out, "bf16")[0], name)
        self.assertFalse(v(0, good, "bf16")[0])
        # the FP32 row stays exact, and an unknown golden is an error, not a default
        self.assertFalse(v(1, fp32_only.replace(exact(0), order(0)))[0])
        self.assertFalse(v(1, good, "fp32")[0])
        with self.assertRaises(ValueError):
            v(1, good, "bf-16")
        g.run = lambda name, cmd, **kw: (0, "")
        items[at][2]()
        self.assertFalse(g.checks[-1][2])

    def test_mmcheck_video_rejects_non_finite_logits(self):
        """#243: the row accepts exit 1 for its known greedy tie, but not for a non-finite logit."""
        mod = gate_module()
        tie = ("rotary rows: 40 text rows, 0 off upstream's position; 60 image rows, 0 whose cos/sin differ\n"
               "last 8 rows: mean |dlogit| 0.1000, mean of row max |dlogit| 0.500, argmax agree 8/8\n"
               "greedy: DIFFERS at token 3 of 8: ours 1 HF 2 (our logit for ours - for HF's: 0.0100)\n")
        for out, want in ((tie, True), ("FAIL: decode step 2: 1 non-finite logits\n" + tie, False)):
            g, items = self._gate(mod, stages=("correct",)), []
            g.run_items = lambda its, **kw: items.extend(its)
            g.stage_correct()
            g.run = lambda name, cmd, **kw: (1, out)
            next(fn for _, label, fn in items if label == "mmcheck video rotary rows")()
            self.assertEqual([c[2] for c in g.checks], [want, want], out)

    def test_batchcheck_tiny_inkling_row(self):
        """#190: the row's exact argv, and a pattern that needs the control, all four isolation lines
        and the PASS line, and no FAIL line."""
        mod = gate_module()
        g = self._gate(mod, stages=("fast",))
        g.tiny_items()
        rows = g.tiny_specs
        argv, env, pattern = rows["batchcheck tiny Inkling"]
        self.assertEqual(argv, [f"{mod.T}/batchcheck", mod.TINY_INKLING, "--lens", "5,1,7,3", "--control", "--isolation"])
        self.assertIsNone(env)
        self.assertEqual(rows["batchcheck"][0], [f"{mod.T}/batchcheck", mod.TINY_MODELS[0]])
        control = "negative control: slot 1 token changed: 26 tensors differ -> detected"
        iso = [f"isolation: slot {p} changed: the other slots bit-identical (900 tensors over 5 calls); "
               f"slot {p} differs in 60 tensors -> detected" for p in range(4)]
        worst = "batchcheck: 2068 tensors compared over 4 slots x 6 calls, worst rel 0.000e0 (abs 0.000e0 at )"
        passed = "batchcheck: PASS (2068 tensors, 3 error paths rejected)"
        good = "\n".join([control, *iso, worst, passed]) + "\n"
        self.assertIsNotNone(re.search(pattern, good, re.M))
        bads = {
            "an isolation line missing": good.replace(iso[2] + "\n", ""),
            "not detected": good.replace(iso[3], iso[3].replace("-> detected", "-> NOT DETECTED")),
            "an isolation failure": good.replace(
                iso[1], "FAIL isolation v0.attn_out call 1 slot 2 (slot 1 changed): max_abs 1.000e0\n" + iso[1]),
            "the control missing": good.replace(control + "\n", ""),
            "FAIL": good.replace(passed, "batchcheck: FAIL"),
            "a worst rel above 0": good.replace("worst rel 0.000e0", "worst rel 1.000e-3"),
        }
        for name, out in bads.items():
            with self.subTest(bad=name):
                self.assertNotEqual(out, good)
                self.assertIsNone(re.search(pattern, out, re.M), name)

    # ---- #96: the real Inkling checkpoint's correctness rows -------------
    FWD = (
        "negative control                         ok (rejected) (corrupted v0.moe_out 1.807e1 vs 1.095e0; logits 8.807e0 vs 1.118e1)\n"
        "greedy next token                        ok (engine 200001 vs oracle 200001, top-1/top-2 margin 16.8150)\n"
        "\n436 checks, all passed\n"
    )
    PREFIX_OK = (
        "NEGATIVE CONTROL SkipRestore: 2 of 2 snapshot resumes differ from their cold reference (ok)\n"
        "NEGATIVE CONTROL SkipRecurrent: 2 of 2 snapshot resumes differ from their cold reference (ok)\n"
        "NEGATIVE CONTROL WrongSnapshot: 2 of 2 snapshot resumes differ from their cold reference (ok)\n"
        "NEGATIVE CONTROL SkipKvRows: copied state differs in [\"trunk kv\", \"running\"], logits rows differ too (ok)\n"
        "NEGATIVE CONTROL SkipAuxRows: copied state differs in [\"aux kv dspark\"], logits rows identical (ok)\n"
        "image A: common prefix 600 of 816, resumed at 600 (first placeholder at 600), bit-identical to the cold run\n"
        "NEGATIVE CONTROL SkipRecurrent (reply): B differs from its cold reference: yes (ok)\n"
        "NEGATIVE CONTROL WrongSnapshot (reply): B differs from its cold reference: yes (ok)\n"
        "pool pressure: tiny model only (host-side policy)\n"
        "NEGATIVE CONTROL SkipStoreState (store): logits rows differ; state at the end differs in [\"trunk kv\", \"running\"] (ok)\n"
        "NEGATIVE CONTROL SkipKvRows (store): logits rows differ; state at the end differs in [\"trunk kv\", \"running\"] (ok)\n"
        "NEGATIVE CONTROL SkipAuxRows (store): logits rows identical; state at the end differs in [\"aux kv dspark\"] (ok)\n"
        "disk tier (two-tier): 8 disk hits (8/8 bit-identical rows+state), 3 L1 evictions, 12 disk writes, mincore 0/1182634 pages cached\n"
        "disk tier (0-RAM + restart): saved 1 entries, recovered 1, restored 723 tokens (from_disk=true), bit-identical=true, mincore 0 pages\n"
        "DSpark: 5 of 5 requests (after hits) identical to plain decoding (86 speculative steps, 27 drafts accepted)\n"
        "DSpark sampled: 5 of 5 requests (after hits) identical to plain decoding (97 speculative steps, 15 drafts accepted)\n"
        "8 hits checked against cold references\n"
        "prefixcheck: PASS\n"
    )
    FORK_OK = (
        "DSpark: n=4 token-identical to plain, n=6 on 4 slots token-identical to plain (12 + 12 speculative steps)\n"
        "NEGATIVE CONTROL fork without the running state: 3 of 3 copies differ from their references, state differs in [\"running\"] (ok)\n"
        "NEGATIVE CONTROL waiting choice started without the saved state: 2 of 2 differ, the others unchanged: true (ok)\n"
        "forkcheck: PASS\n"
    )
    VISION_OK = (
        "inkling2 vision tower: 2 blocks, hidden 128, heads 4, patch 20, merge 2, grid [1, 4, 4] -> 16 tokens\n"
        "encode complete in 12.3 ms\n"
        "vision_out vs oracle: cos=1.000000, rel_l2=0.000000, max_abs_diff=0.000000\n"
        "NEGATIVE CONTROL (SiLU instead of GELU): cos=0.950000, rel_l2=0.200000, max_abs_diff=0.100000 -> CAUGHT (ok)\n"
        "visioncheck (inkling2): PASS\n"
    )
    LOGPROB_OK = (
        "ok   forward: golden and floor input_ids: 32 tokens, identical: true (floor 32 tokens)\n"
        "ok   forward: logits shape and finiteness: 32 x 200058: shapes true true, finite true\n"
        "ok   forward: logits_of_rows equals the forward's own logits rows, bit for bit: 31 rows in 64-row calls (0 bits differ)\n"
        "ok   forward: prompt logprobs, one per position but the first: 31 entries for 32 tokens\n"
        "ok   forward: logprob, rank and top-5 of every position equal an f64 log-softmax of the engine's own row: max |Δ| 1.23e-7 (bound 1e-5), ranks true, top-5 ids true\n"
        "ok   forward: CONTROL: the same comparison one row off fails: max |Δ| 1.234\n"
        "ok   forward: vs HF log_softmax: |Δ logprob| <= 2 max|Δ logit| of its row at every position: max |Δ logit| 0.500\n"
        "ok   forward: vs HF log_softmax: within twice forwardcheck's logit drift bound: max |Δ logprob| 0.0123, mean 0.0045 over 31 positions, top-1 agrees 31/31 [bound 1.000 = 2 x (1.5 x floor 0.200 + 0.02 x max|logit| 20.00); strict 2% of max|logit|: over]\n"
        "ok   prefix cache: after a request it extends, a prompt-logprobs request is admitted as a miss: cached 0 of 228 (cache hits so far 0)\n"
        "ok   prefix cache: its prompt and sampled logprobs and tokens are bit-identical to a fresh cache's: 227 prompt positions, 3 tokens\n"
        "ok   max_tokens 0: the prompt's logprobs and no token: 0 tokens, prompt logprobs equal true\n"
        "ok   CONTROL: allowed to take the hit, it resumes and the reused rows have no logprobs: cached 24, 13 positions without logprobs\n"
        "ok   plain: one logprobs entry per token, with the alternatives asked for: tokens [96, 32, 32, 32]\n"
        "ok   plain, greedy: every token is its row's top-1 (rank 1, logprob = top[0]): 96 tokens\n"
        "ok   plain: logit_bias -100 bans the token: token 220 (\" the\") appears 0 times; +2 on 247 appears 1 times\n"
        "ok   dspark (default k): tokens and logprobs bit-identical to plain decoding: identical [true, true, true, true]; 88 draft tokens, 27 accepted\n"
        "ok   CONTROL: processed mode samples the same tokens, and its logprobs (temperature 0.7, bias, penalties) differ: tokens identical true, logprobs differ true\n"
        "ok   processed mode: a banned token's logprob is -inf: \n"
        "logprobcheck: PASS\n"
    )
    ROWINV_OK = (
        "logits row 0: 0 of 151936 differ\n"
        "logits row 1: 0 of 151936 differ\n"
        "logits row 2: 0 of 151936 differ\n"
        "logits row 3: 0 of 151936 differ\n"
        "logits row 4: 0 of 151936 differ\n"
        "logits row 5: 0 of 151936 differ\n"
        "logits row 6: 0 of 151936 differ\n"
        "logits row 7: 0 of 151936 differ\n"
        "T=8: first differing capture: none\n"
        "T=8: 42 captures compared\n"
        "negative control: token 0 changed: logits row 0: 4 of 151936 differ -> detected\n"
        "rowinv: PASS\n"
    )
    DET_OK = (
        "run 1: logits 0 differ; 0 float captures differ; first: -; first int: -\n"
        "negative control: token 5 changed: logits 7 differ -> detected\n"
        "detcheck: DETERMINISTIC\n"
    )
    STRUCT_OK = (
        "ok   plain, json_schema, greedy: output valid, no reasoning and ended by <|content_model_end_sampling|>: 79 tokens\n"
        "ok   plain, json_schema, sampled (seed 7): output valid, no reasoning and ended by <|content_model_end_sampling|>: 74 tokens\n"
        "ok   plain, tool_choice required, two tools: output valid, no reasoning and ended by <|content_model_end_sampling|>: 79 tokens\n"
        "ok   plain, json_object after reasoning: output valid and ended by <|content_model_end_sampling|>: 77 tokens\n"
        "ok   dspark (default k): every request token-identical to plain decoding under its grammar: identical [true, true, true, true]\n"
        "ok   dspark (default k): drafts verified, some accepted, some rejected: 88 proposals, 308 draft tokens, 207 accepted\n"
        "ok   CONTROL: rows of a verify masked from the step's starting state differ from plain decoding: 4 of 4 requests differ (9 drafts accepted)\n"
        "ok   CONTROL: the same hooks without speculation (one token a step) change nothing: identical true\n"
        "structcheck: PASS (dspark)\n"
    )

    def test_inkling_real_patterns(self):
        """The real Inkling rows (#96): each pattern passes a real log excerpt,
        every required line is load-bearing, forbids stay on one line, and the
        source lint finds no `.*` outside the helpers' prefixes."""
        mod = gate_module()
        rows = {
            "forwardcheck": (mod.INK_REAL["forwardcheck"], self.FWD, [
                "negative control                         ok (rejected) (corrupted v0.moe_out 1.807e1 vs 1.095e0; logits 8.807e0 vs 1.118e1)",
                "greedy next token                        ok (engine 200001 vs oracle 200001, top-1/top-2 margin 16.8150)",
                "436 checks, all passed",
            ]),
            "prefixcheck": (mod.INK_REAL["prefixcheck"], self.PREFIX_OK, self.PREFIX_OK.strip().splitlines()),
            "forkcheck": (mod.INK_REAL["forkcheck"], self.FORK_OK, self.FORK_OK.strip().splitlines()),
            "visioncheck": (mod.INK_REAL["visioncheck"], self.VISION_OK, [
                "inkling2 vision tower: 2 blocks, hidden 128, heads 4, patch 20, merge 2, grid [1, 4, 4] -> 16 tokens",
                "vision_out vs oracle: cos=1.000000, rel_l2=0.000000, max_abs_diff=0.000000",
                "NEGATIVE CONTROL (SiLU instead of GELU): cos=0.950000, rel_l2=0.200000, max_abs_diff=0.100000 -> CAUGHT (ok)",
                "visioncheck (inkling2): PASS",
            ]),
            "logprobcheck": (mod.INK_REAL["logprobcheck"], self.LOGPROB_OK, [
                "ok   forward: vs HF log_softmax: within twice forwardcheck's logit drift bound: max |Δ logprob| 0.0123, mean 0.0045 over 31 positions, top-1 agrees 31/31 [bound 1.000 = 2 x (1.5 x floor 0.200 + 0.02 x max|logit| 20.00); strict 2% of max|logit|: over]",
                "ok   forward: logits_of_rows equals the forward's own logits rows, bit for bit: 31 rows in 64-row calls (0 bits differ)",
                "ok   forward: CONTROL: the same comparison one row off fails: max |Δ| 1.234",
                "ok   prefix cache: after a request it extends, a prompt-logprobs request is admitted as a miss: cached 0 of 228 (cache hits so far 0)",
                "ok   CONTROL: allowed to take the hit, it resumes and the reused rows have no logprobs: cached 24, 13 positions without logprobs",
                "ok   plain: one logprobs entry per token, with the alternatives asked for: tokens [96, 32, 32, 32]",
                "ok   plain, greedy: every token is its row's top-1 (rank 1, logprob = top[0]): 96 tokens",
                "ok   plain: logit_bias -100 bans the token: token 220 (\" the\") appears 0 times; +2 on 247 appears 1 times",
                "ok   dspark (default k): tokens and logprobs bit-identical to plain decoding: identical [true, true, true, true]; 88 draft tokens, 27 accepted",
                "ok   CONTROL: processed mode samples the same tokens, and its logprobs (temperature 0.7, bias, penalties) differ: tokens identical true, logprobs differ true",
                "ok   processed mode: a banned token's logprob is -inf: ",
                "logprobcheck: PASS",
            ]),
            "rowinv": (mod.INK_REAL["rowinv"](8), self.ROWINV_OK, self.ROWINV_OK.strip().splitlines()),
            "detcheck": (mod.INK_REAL["detcheck"], self.DET_OK, self.DET_OK.strip().splitlines()),
            "structcheck": (mod.INK_REAL["structcheck"], self.STRUCT_OK, self.STRUCT_OK.strip().splitlines()),
        }
        for name, (pat, out, required) in rows.items():
            with self.subTest(row=name):
                self.assertIsNotNone(re.search(pat, out, re.M), f"{name}: good excerpt did not match")
                for line in required:
                    missing = "\n".join(l for l in out.splitlines() if l != line)
                    self.assertIsNone(re.search(pat, missing, re.M), f"{name}: passed without {line!r}")

        self.assertTrue(re.findall(mod.INK_REAL_DETAIL["logprobcheck"], self.LOGPROB_OK, re.M),
                        "the logprobcheck detail regex must match the real ok line")
        # zero drafts / --runs 1 / skip / FAIL beside PASS
        self.assertIsNone(re.search(mod.INK_REAL["logprobcheck"],
                                    self.LOGPROB_OK.replace("88 draft tokens, 27 accepted", "0 draft tokens, 0 accepted"), re.M))
        self.assertIsNone(re.search(mod.INK_REAL["detcheck"],
                                    self.DET_OK.replace("run 1: logits 0 differ; 0 float captures differ; first: -; first int: -\n", ""), re.M))
        self.assertIsNone(re.search(mod.INK_REAL["forwardcheck"],
                                    self.FWD.replace("436 checks, all passed", "435 checks (early stop, logits not compared)"), re.M))
        self.assertIsNone(re.search(mod.INK_REAL["logprobcheck"],
                                    "\n".join(l for l in self.LOGPROB_OK.splitlines()
                                              if "dspark (default k)" not in l and "plain:" not in l
                                              and "plain, greedy" not in l and "CONTROL: processed" not in l
                                              and "processed mode:" not in l), re.M))
        self.assertIsNone(re.search(mod.INK_REAL["forwardcheck"],
                                    self.FWD.replace("436 checks, all passed",
                                                     "v0.attn_out                              FAIL (1 of 256 entries differ)\n436 checks, all passed"), re.M))
        self.assertIsNone(re.search(mod.INK_REAL["logprobcheck"], self.LOGPROB_OK + "FAIL something\n", re.M))
        # a control line with a nonzero differ still passes detcheck
        self.assertIsNotNone(re.search(mod.INK_REAL["detcheck"],
                                       self.DET_OK.replace("logits 7 differ", "logits 7 differ; logits row 3: 3 of 151936 differ"), re.M))

        # detcheck forbids are scoped to run lines
        self.assertIsNone(re.search(mod.INK_REAL["detcheck"],
                                    self.DET_OK.replace("run 1: logits 0 differ; 0 float captures differ; first: -; first int: -",
                                                        "run 1: logits 3 differ; 0 float captures differ; first: -; first int: -"), re.M))
        self.assertIsNotNone(re.search(mod.INK_REAL["detcheck"], self.DET_OK + "unrelated first: x\n", re.M))
        self.assertIsNotNone(re.search(mod.INK_REAL["detcheck"], self.DET_OK + "first int: -\n", re.M))

        # rowinv exact-T rows
        good = self.ROWINV_OK
        self.assertIsNone(re.search(mod.INK_REAL["rowinv"](8),
                                    "\n".join(l for l in good.splitlines() if l != "logits row 7: 0 of 151936 differ"), re.M))
        self.assertIsNone(re.search(mod.INK_REAL["rowinv"](8),
                                    good.replace("logits row 7: 0 of 151936 differ",
                                                 "logits row 7: 0 of 151936 differ\nlogits row 8: 0 of 151936 differ"), re.M))
        self.assertIsNone(re.search(mod.INK_REAL["rowinv"](8),
                                    good.replace("logits row 3: 0 of 151936 differ",
                                                 "logits row 3: 3 of 151936 differ"), re.M))
        self.assertIsNone(re.search(mod.INK_REAL["rowinv"](8),
                                    good.replace("logits row 3: 0 of 151936 differ",
                                                 "logits row 3: 0 of 0 differ"), re.M))

        # prefixcheck cross-line failure: a failed control followed by an (ok) line
        bad = self.PREFIX_OK.replace(
            "NEGATIVE CONTROL SkipRestore: 2 of 2 snapshot resumes differ from their cold reference (ok)",
            "NEGATIVE CONTROL SkipRestore: FAILED\nNEGATIVE CONTROL SkipKvRows: copied state differs in [\"trunk kv\"] (ok)")
        self.assertIsNone(re.search(mod.INK_REAL["prefixcheck"], bad, re.M))

        # nonzero rc fails the row even when the output matches
        g = self._gate(mod, stages=("inkling",))
        g.run = lambda name, cmd, env=None, real=False, timeout=3600, cwd=mod.ROOT, hold="default": (1, self.FWD)
        with contextlib.redirect_stdout(io.StringIO()):
            g.expect("inkling", "forwardcheck Inkling", ["x"], mod.INK_REAL["forwardcheck"], real=True, hold=None)
        self.assertFalse(g.checks[-1][2])

        # the lint: no `.*` outside the helpers' own lookahead prefixes
        for table in ("INK_REAL", "INK_REQUIRE"):
            for key, val in getattr(mod, table).items():
                if callable(val):
                    pats = ([val("qwen4"), val("inkling2")] if key == "graphcheck" else [val(8)])
                else:
                    pats = [val]
                for pat in pats:
                    stripped = pat.replace("(?=.*^", "").replace("(?!.*^", "")
                    self.assertNotIn(".*", stripped, f"{table}[{key!r}] contains `.*`")

    def test_inkling_real_matrix(self):
        """The #96 matrix families: all evidence passes, one missing leaves the
        cell not run, one failed fails it; T is required and not duplicated."""
        rows = {r["id"]: r for r in gm.matrix_rows(self.catalog())}
        families = ["real.forward", "real.prefix", "real.fork", "real.vision", "real.logprob",
                    "real.rowinv", "real.detcheck", "real.structcheck"]
        for rid in families:
            with self.subTest(row=rid):
                ev = rows[rid]["cells"]["inkling"]["evidence"]
                self.assertTrue(ev, rid)
                names = [e[2] for e in ev if e[0] == "check"]
                self.assertTrue(names, rid)
                passed = [("inkling", n, True, "ok") for n in names]
                cells, _ = self.cells(passed)
                self.assertEqual(cells[rid]["cells"]["inkling"], gm.PASS, rid)
                cells, _ = self.cells(passed[1:])
                self.assertEqual(cells[rid]["cells"]["inkling"], gm.NOT_RUN, rid)
                failed = [("inkling", names[0], False, "rc=1: FAIL")] + passed[1:]
                cells, _ = self.cells(failed)
                self.assertEqual(cells[rid]["cells"]["inkling"], gm.FAIL, rid)
        # a missing or duplicated T is not a pass
        rowinv = [("inkling", n, True, "ok") for n in ("rowinv Inkling T=8", "rowinv Inkling T=16")]
        cells, _ = self.cells(rowinv[:1])
        self.assertEqual(cells["real.rowinv"]["cells"]["inkling"], gm.NOT_RUN)
        cells, _ = self.cells(rowinv[:1] * 2)
        self.assertEqual(cells["real.rowinv"]["cells"]["inkling"], gm.NOT_RUN)
        cells, _ = self.cells(rowinv)
        self.assertEqual(cells["real.rowinv"]["cells"]["inkling"], gm.PASS)
        det = [("inkling", f"detcheck Inkling T={t}", True, "ok") for t in (1, 20, 400)]
        cells, _ = self.cells(det[:2])
        self.assertEqual(cells["real.detcheck"]["cells"]["inkling"], gm.NOT_RUN)
        cells, _ = self.cells([det[0], det[0], det[2]])
        self.assertEqual(cells["real.detcheck"]["cells"]["inkling"], gm.NOT_RUN)
        cells, _ = self.cells(det)
        self.assertEqual(cells["real.detcheck"]["cells"]["inkling"], gm.PASS)
        # Inkling's quality list now names these rows
        q = self.catalog()["presets"]["inkling"]["quality"]
        for rid in families:
            self.assertIn(rid, q)

    def test_inkling_stage_preflight(self):
        """An absent Inkling checkpoint skips the stage in a default run; an
        explicit `inkling` without it fails the preflight."""
        mod = gate_module()
        root = os.path.join(self.base, "preflight-root")
        os.makedirs(os.path.join(root, "tools"), exist_ok=True)
        os.makedirs(os.path.join(root, "tmp"), exist_ok=True)
        shutil.copy2(os.path.join(REAL_ROOT, mod.KNOB_POLICY), os.path.join(root, mod.KNOB_POLICY))
        args = types.SimpleNamespace(stages=[], update_baseline=False, merge_baseline=False,
                                     allow_drift=False, base=None, no_build=True, lanes=1, metrics=None,
                                     baseline_file=None, allow_env=False)

        def make(mod):
            old = mod.ROOT
            mod.ROOT = root
            self.addCleanup(setattr, mod, "ROOT", old)
            return mod.Gate(args)

        with mock.patch.object(mod, "STAGES", ["unit", "inkling"]), \
             mock.patch.object(mod, "OPTIONAL", {"inkling": "models/inkling-2-mini"}), \
             mock.patch.object(mod, "CPU_ONLY_STAGES", {"unit"}), \
             mock.patch.object(mod, "NEEDS", {"unit": [], "inkling": ["models/inkling-2-mini"]}), \
             mock.patch.object(mod, "FILE_TEST", {"unit": {}, "inkling": {}}):
            g = make(mod)
            g.stage_unit = lambda: None
            g.finish = lambda *a: 0
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = g.main()
            self.assertEqual(rc, 0)
            self.assertIn("gate: skipping inkling", out.getvalue())
            self.assertEqual(g.stages, ["unit"])
            # explicit `inkling` needs its checkpoint (and oracle dirs): the missing preflight refuses
            args.stages = ["inkling"]
            g2 = make(mod)
            out = io.StringIO()
            with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as x:
                g2.main()
            self.assertEqual(x.exception.code, 2)
            self.assertIn("missing reference data", out.getvalue())
            self.assertIn("models/inkling-2-mini", out.getvalue())


    # ---- #167: tiny recipes, N/A reasons and the new gate patterns -------
    def test_tiny_not_applicable_validation_and_footnotes(self):
        """The manifest N/A table needs a real row id, no evidence for that
        family and a non-empty reason; the matrix footnotes each manifest N/A."""
        def add_na(r, fam, rid, why):
            r["tiny"].setdefault(fam, {}).setdefault("not_applicable", {})[rid] = why

        for name, mutate, needle in [
            ("unknown id", lambda r: add_na(r, "inkling", "no.such.row", "why"), "not a model x check matrix ID"),
            ("evidence plus N/A", lambda r: add_na(r, "qwen", "fast.tiny_forward", "why"), "already has evidence"),
            ("empty reason", lambda r: r["tiny"]["inkling"]["not_applicable"].__setitem__("fast.tiny_stage", "   "), "non-empty reason"),
        ]:
            with self.subTest(name):
                raw = self.raw()
                mutate(raw)
                self.assert_rejected(raw, needle)
        cells, m = self.cells([], [])
        self.assertEqual(cells["fast.tiny_stage"]["cells"]["inkling"], gm.NA)
        self.assertEqual(cells["sanitize.memcheck_stage"]["cells"]["qwen_bf16"], gm.NOT_RUN)
        self.assertEqual(cells["sanitize.racecheck_stage"]["cells"]["inkling"], gm.NA)
        notes = m["manifest_na"]
        self.assertEqual(len(notes), 12)
        md = "\n".join(gm.matrix_markdown(m))
        self.assertIn("not applicable (bench/models.toml): fast · tiny stagecheck (shared by arch) / Inkling:", md)
        self.assertIn("not applicable (bench/models.toml): sanitize · memcheck tiny stagecheck (shared by arch) / Inkling:", md)
        self.assertIn("not applicable (bench/models.toml): sanitize · racecheck tiny stage checks (shared by arch) / Inkling:", md)
        self.assertIn("not applicable (bench/models.toml): fast · tiny stagecheck (shared by arch) / NemoChonk Nano 95B A7B:", md)
        self.assertIn("not applicable (bench/models.toml): fast · tiny decodecheck (shared by arch) / NemoChonk Nano 95B A7B:", md)
        # structural N/A is not footnoted as a manifest N/A
        self.assertNotIn("not applicable (bench/models.toml): fast · tiny mtpcheck", md)

    def test_tiny_new_patterns(self):
        """Each #167 gate pattern passes a real excerpt and every required line
        is load-bearing."""
        mod = gate_module()
        decode_excerpt = (
            "ok   input_ids: forward fp32/bf16 and both decode manifests agree (48 prompt tokens)\n"
            "ok   decode.input_ids: fp32 and bf16 agree (8 decode steps)\n"
            + "".join(f"ok   step.{i}: 94 checks, 0 failed\n" for i in range(8))
            + "ok   shifted-step negative control: step N against step N+1 rejected for 7 of 7 adjacent pairs\n"
            "inkdecodecheck: 755 checks, all passed\n")
        decode_req = decode_excerpt.strip().splitlines()
        for line in decode_req:
            self.assertIsNone(re.search(mod.INK_DECODE_PATTERN,
                                        "\n".join(l for l in decode_excerpt.splitlines() if l != line), re.M),
                              f"inkdecodecheck passed without {line!r}")
        self.assertIsNotNone(re.search(mod.INK_DECODE_PATTERN, decode_excerpt, re.M))
        self.assertIsNone(re.search(mod.INK_DECODE_PATTERN, decode_excerpt + "FAIL something\n", re.M))
        logprob_excerpt = (
            "ok   forward: vs HF log_softmax: within twice forwardcheck's logit drift bound: max |Δ logprob| 1.4152, mean 0.4480 over 47 positions, top-1 agrees 15/47 [bound 8.129]\n"
            "ok   forward: logits_of_rows equals the forward's own logits rows, bit for bit: 47 rows in 64-row calls (0 bits differ)\n"
            "ok   forward: CONTROL: the same comparison one row off fails: max |Δ| 3.395\n"
            "ok   prefix cache: after a request it extends, a prompt-logprobs request is admitted as a miss: cached 0 of 330 (cache hits so far 0)\n"
            "ok   CONTROL: allowed to take the hit, it resumes and the reused rows have no logprobs: cached 322, 322 positions without logprobs\n"
            "logprobcheck: PASS\n")
        for line in logprob_excerpt.strip().splitlines():
            self.assertIsNone(re.search(mod.INK_TINY_LOGPROB_PATTERN,
                                        "\n".join(l for l in logprob_excerpt.splitlines() if l != line), re.M),
                              f"tiny logprob passed without {line!r}")
        self.assertIsNotNone(re.search(mod.INK_TINY_LOGPROB_PATTERN, logprob_excerpt, re.M))
        smoke_excerpt = (
            "ok   smoke: tenyak-serve ready: after 1.0s\n"
            "ok   smoke: /v1/models reports the model and max_model_len: status 200, {\"data\": [{\"max_model_len\": 512}]}\n"
            "ok   smoke: streamed chat [DONE]: 5 chunks\n"
            "ok   smoke: streamed chat has chunks and a finish_reason: status 200, finish_reasons [None, 'length']\n"
            "ok   smoke: usage.completion_tokens >= 1: completion_tokens 8\n"
            "ok   smoke: /metrics parses strictly and counts the request: status 200, requests 1, 238 samples\n"
            "ok   smoke: SIGTERM exits 0: exit 0\n"
            "serve_e2e smoke: PASS\n")
        for line in smoke_excerpt.strip().splitlines():
            self.assertIsNone(re.search(mod.SERVE_SMOKE_PATTERN,
                                        "\n".join(l for l in smoke_excerpt.splitlines() if l != line), re.M),
                              f"serve smoke passed without {line!r}")
        self.assertIsNotNone(re.search(mod.SERVE_SMOKE_PATTERN, smoke_excerpt, re.M))
        self.assertIsNone(re.search(mod.SERVE_SMOKE_PATTERN, smoke_excerpt.replace("serve_e2e smoke: PASS", "serve_e2e smoke: FAIL"), re.M))

    def test_tiny_dimensions_are_labelled(self):
        """The manifest's tiny tokenizer/decode golden paths are pinned."""
        c = self.catalog()
        ti = c["tiny"]["inkling"]
        self.assertEqual(ti["tokenizer"], "tools/oracle/tiny-inkling2-tokenizer")
        self.assertEqual(ti["goldens"]["decode_fp32"], "tools/oracle/goldens/tiny-inkling2-fp32-w4a4-decode")
        self.assertEqual(ti["goldens"]["decode_bf16"], "tools/oracle/goldens/tiny-inkling2-bf16-w4a4-decode")
        self.assertEqual(sorted(ti["not_applicable"]), ["fast.tiny_stage", "sanitize.memcheck_stage", "sanitize.racecheck_stage"])
        tn = c["tiny"]["nemochonk"]
        self.assertEqual(sorted(tn["not_applicable"]), sorted([
            "fast.tiny_stage", "sanitize.memcheck_stage", "sanitize.racecheck_stage",
            "fast.tiny_decode", "fast.tiny_logprob",
            "sanitize.memcheck_decode", "sanitize.racecheck_decode", "sanitize.memcheck_logprob",
            "sanitize.racecheck_forward"]))
        self.assertEqual(tn["paths"]["vision"], "refdata/nemochonk/tiny-vision-mtp")
        self.assertEqual(tn["paths"]["vision_tower"], "refdata/nemochonk/tiny-vision")
        self.assertEqual(tn["tokenizer"], "refdata/nemochonk/tiny-vision-mtp")

    def test_synthetic_all_pass_covers_the_167_cells(self):
        """With synthetic PASS evidence for every row the matrix covers, the
        #167 cells are PASS or the manifest N/A."""
        c = self.catalog()
        rows = gm.matrix_rows(c)
        checks, metrics = [], {}
        for r in rows:
            for mid in c["model_order"]:
                spec = r["cells"][mid]
                if spec["na"]:
                    continue
                for e in spec["evidence"]:
                    if e[0] == "metric":
                        metrics[e[1]] = (e[1], 1.0, 1.0, 0.0, 1.0, "ok", "")
                    elif e[0] in ("check", "ref"):
                        checks.append((e[1], e[2], True, "identical tokens" if e[0] == "ref" else "ok"))
        cells, _ = self.cells(checks, metrics.values())
        listed = [
            ("fast.tiny_stage", "inkling"), ("fast.tiny_batch", "inkling"), ("fast.tiny_decode", "inkling"),
            ("fast.tiny_logprob", "inkling"), ("fast.tiny_serve", "inkling"),
            ("sanitize.memcheck_stage", "inkling"), ("sanitize.memcheck_batch", "inkling"),
            ("sanitize.memcheck_decode", "inkling"), ("sanitize.memcheck_logprob", "inkling"),
            ("sanitize.racecheck_stage", "inkling"), ("sanitize.racecheck_decode", "inkling"),
            ("fast.tiny_graph", "qwen_bf16"), ("fast.tiny_rowinv", "qwen_bf16"), ("fast.tiny_detcheck", "qwen_bf16"),
        ]
        statuses = {key: cells[key[0]]["cells"][key[1]] for key in listed}
        self.assertEqual(statuses[("fast.tiny_stage", "inkling")], gm.NA)
        self.assertEqual(statuses[("sanitize.memcheck_stage", "inkling")], gm.NA)
        self.assertEqual(statuses[("sanitize.racecheck_stage", "inkling")], gm.NA)
        for key, status in statuses.items():
            self.assertIn(status, (gm.PASS, gm.NA), f"{key}: {status}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
