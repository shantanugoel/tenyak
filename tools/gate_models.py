#!/usr/bin/env python3
"""`bench/models.toml`: the gate's model manifest (issue #94).

Stdlib only, and independent of `tools/gate` and of the weight-holder IPC: the
gate calls `load_models(ROOT)` once at its constants block and projects its
compatibility names from the result, and `tools/test_gate_models.py` runs
`validate_tracked()` and the report matrix against the real checkout.

Three groups of entry points:

* `load_models(root)` -- parse and validate; every problem raises `ManifestError`
  naming the file and the offending key, before any work is done.  No cwd
  dependency, no ambient override, no fallback default, no filesystem or Git
  probe.
* `validate_tracked(root, catalog)` -- every path the manifest references that is
  not under `models/` or `refdata/` (external by policy) must be in the Git index
  and on disk; a directory must have tracked descendants, all present.
* `matrix_rows(catalog)` / `coverage(catalog, checks, metric_rows)` /
  `matrix_markdown(matrix)` -- the report's `model x check` table.  A row is a
  logical check with stable ID; a cell is PASS / FAIL / not run / not applicable,
  computed from the finalized check tuples and perf metric rows only.
"""

import math
import os
import re
import subprocess

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    tomllib = None

MANIFEST = "bench/models.toml"
VERSION = 1
# the gate's stages, in run order (tools/gate asserts it has exactly these)
STAGES = ("unit", "fast", "cpu", "sanitize", "correct", "exact", "fp8", "inkling", "nemochonk", "perf")
KV_DTYPES = ("bf16", "fp8", "nvfp4")
# what a drafter or a gate row may ask of the engine (#121), in command-line order; checkkit
# parses these flags in every bench and check
ENGINE_SETTINGS = ("drafter", "drafter_dir", "mtp_head", "spec_k", "kv_dtype", "kv_cache_gb")
ENGINE_FLAGS = {"drafter": "--drafter", "drafter_dir": "--drafter-dir", "mtp_head": "--mtp-head",
                "spec_k": "--spec-k", "kv_dtype": "--kv-cache-dtype", "kv_cache_gb": "--kv-cache-gb"}
ENGINE_DRAFTERS = ("mtp", "off", "dflash2")
SPEC_MAX_K = 7
PROMPT_SOURCES = ("ids", "json")
KV_ROWS = ("nll", "kld", "tail", "spec")
# not in the index and not ours: only these prefixes are exempt from validate_tracked
EXTERNAL = ("models/", "refdata/")
SECRET_RE = re.compile(r"API_KEY|TOKEN|SECRET", re.I)
PREFIX_RE = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*_$")
SET_RE = re.compile(r"^([1-9]\d*)x$")
# `[ab_prompt_sets]`: a label ending in a letter, then the stream count (never a `[prompt_sets]` name)
AB_SET_RE = re.compile(r"^[a-z][a-z0-9]*[a-z]([1-9]\d*)x$")
# a plain-vs-reference row only proves identity when the gate compared the tokens
REF_PROOF = ("identical tokens",)

PASS, FAIL, NOT_RUN, NA = "PASS", "FAIL", "not run", "not applicable"
PERF_PASS = ("ok", "ok (A/B)", "ok (improved, unconfirmed)")
PERF_FAIL = ("FAIL", "REGRESSION", "IMPROVED (A/B)")

_TOP = {"version", "model_order", "perf_order", "prompt_sets", "ab_prompt_sets", "fixtures", "drafters", "tiny",
        "oracles", "models", "presets", "mixed"}
_MODEL_KEYS = {"label", "path", "arch", "tiny", "oracles", "prefix", "primary", "optional", "quantized",
               "no_preset", "stages", "exact_stage", "sets", "prompt_source", "prompt_files", "mixed_agents",
               "drafters", "kv_dtypes", "kv_rows",
               "kv_stage", "kv_spec_set", "holder", "variant_of", "path_suffix"}
_MODEL_REQUIRED = ("label", "path", "arch", "tiny", "oracles", "prefix", "primary", "optional", "quantized",
                   "stages", "sets", "prompt_source", "drafters", "kv_dtypes", "kv_rows", "holder")
_PRESET_KEYS = {"model", "slots", "min_mem_available_gib", "max_context_tokens", "context_policy",
                "decode", "prefill", "ctxbench_extra", "multibench", "quality", "mixed", "mixed_drafter",
                "mixed_tol_pct"}
_PRESET_REQUIRED = _PRESET_KEYS - {"ctxbench_extra"}
_CTXBENCH_EXTRA_KEYS = {"name", "slots", "len", "chunk"}
CONTEXT_POLICIES = ("coded", "raw", "none")
_DRAFTER_KEYS = {"path", "engine", "with_head", "fp8_drafter"}
_TINY_KEYS = {"paths", "goldens", "tokenizer", "not_applicable"}
# the mixed-load workload (#105): one table for every preset, and per preset the
# metrics it gates, the drafter the server's `--drafter auto` would run, and
# their tolerances (set from the measured A/A spread)
_MIXED_KEYS = {"agents", "long", "long_len", "long_after", "long_decode", "decode", "row_budget",
               "prefill_chunk", "passes"}
# a gated mixed metric is `{prefix}mixed_<one of these>_ms`; a preset gates the two
# tail order statistics of the overlap (p99, and the mean or p95 -- the A/A spread
# picks one) and the long prompt's time to first token
MIXED_METRICS = ("itl_p99", "itl_mean", "itl_p95", "ttft_long")
MIXED_REQUIRED = ("itl_p99", "ttft_long")
MIXED_EITHER = ("itl_mean", "itl_p95")
MIXED_LABELS = {"itl_p99": "ITL p99", "itl_mean": "ITL mean", "itl_p95": "ITL p95", "ttft_long": "long TTFT"}


class ManifestError(Exception):
    """`bench/models.toml` is missing, unreadable or does not validate."""


def _err(key, problem):
    raise ManifestError(f"{MANIFEST}: {key}: {problem}")


# ---- engine settings -----------------------------------------------------
def engine_args(settings):
    """The flags asking a bench or check binary for `settings`; the only place a
    setting becomes a command line."""
    settings = settings or {}
    unknown = sorted(set(settings) - set(ENGINE_SETTINGS))
    if unknown:
        raise ValueError(f"unknown engine setting(s): {', '.join(unknown)}")
    argv = []
    for k in ENGINE_SETTINGS:
        if k not in settings:
            continue
        if k != "mtp_head":
            argv += [ENGINE_FLAGS[k], str(settings[k])]
        elif settings[k]:
            argv.append(ENGINE_FLAGS[k])
    return argv


def takes_engine_flags(root, sha):
    """Whether the benches built from commit `sha` take the engine flags (#121).  An older
    ctxbench ignores them and would be measured with the wrong engine, so such a build is
    not compared."""
    return subprocess.run(["git", "cat-file", "-e", f"{sha}:crates/tenyak-engine/src/checkkit.rs"],
                          cwd=root, capture_output=True).returncode == 0


def _engine(table, key):
    """Validate one settings table's values (not how they combine)."""
    _table(table, key, "a table of engine settings")
    for k, v in table.items():
        at = f"{key}.{k}"
        if k not in ENGINE_SETTINGS:
            _err(at, f"is not an engine setting ({', '.join(ENGINE_SETTINGS)})")
        if k == "drafter" and v not in ENGINE_DRAFTERS:
            _err(at, f"must be one of {', '.join(ENGINE_DRAFTERS)}, not {v!r}")
        elif k == "drafter_dir":
            _relpath(v, at)
        elif k == "mtp_head" and v is not True:
            _err(at, f"must be true or absent, not {v!r}")
        elif k == "spec_k" and not 0 <= _int(v, at) <= SPEC_MAX_K:
            _err(at, f"must be 0..={SPEC_MAX_K}, not {v}")
        elif k == "kv_dtype" and v not in KV_DTYPES:
            _err(at, f"must be one of {', '.join(KV_DTYPES)}, not {v!r}")
        elif k == "kv_cache_gb" and not (isinstance(v, (int, float)) and not isinstance(v, bool)
                                         and math.isfinite(v) and v > 0):
            _err(at, f"must be a positive number, not {v!r}")


def _engine_combines(settings, key):
    for k in ("drafter_dir", "mtp_head"):
        if k in settings and settings.get("drafter") != "dflash2":
            _err(f"{key}.{k}", 'needs drafter = "dflash2"')


# ---- parsing -------------------------------------------------------------
def load_models(root):
    """Parse and validate `<root>/bench/models.toml`; return the normalized catalog."""
    if tomllib is None:
        raise ManifestError(f"{MANIFEST}: Python 3.11+ is required (tomllib is missing from this interpreter)")
    path = os.path.join(root, MANIFEST)
    try:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
    except FileNotFoundError:
        raise ManifestError(f"{MANIFEST}: not found under {root}") from None
    except OSError as x:
        raise ManifestError(f"{MANIFEST}: cannot read {path}: {x.strerror or x}") from None
    except tomllib.TOMLDecodeError as x:
        raise ManifestError(f"{MANIFEST}: not valid TOML: {x}") from None
    return _validate(raw)


def _table(value, key, what="a table"):
    if not isinstance(value, dict):
        _err(key, f"must be {what}, not {type(value).__name__}")
    return value


def _str(value, key):
    if not isinstance(value, str) or not value:
        _err(key, f"must be a non-empty string, not {value!r}")
    return value


def _int(value, key):
    if not isinstance(value, int) or isinstance(value, bool):
        _err(key, f"must be an integer, not {value!r}")
    return value


def _bool(value, key):
    if not isinstance(value, bool):
        _err(key, f"must be true or false, not {value!r}")
    return value


def _strlist(value, key, unique=True, nonempty=True):
    if not isinstance(value, list) or (nonempty and not value):
        _err(key, "must be a non-empty array of strings" if nonempty else "must be an array of strings")
    for i, v in enumerate(value):
        _str(v, f"{key}[{i}]")
    if unique and len(set(value)) != len(value):
        _err(key, f"repeats an entry: {value}")
    return list(value)


def _relpath(value, key):
    """A relative path without traversal; worktree symlinks are fine (nothing is resolved)."""
    _str(value, key)
    if value.startswith("/") or "\\" in value or value != value.strip():
        _err(key, f"must be a relative path, not {value!r}")
    parts = value.split("/")
    if any(p in ("", ".", "..") for p in parts):
        _err(key, f"must not contain empty, '.' or '..' components: {value!r}")
    return value


def _known(mapping, key, allowed):
    for k in mapping:
        if k not in allowed:
            _err(f"{key}.{k}" if key else k, f"unknown key (expected one of {', '.join(sorted(allowed))})")


def _validate(raw):
    _known(raw, "", _TOP)
    if _int(raw.get("version"), "version") != VERSION:
        _err("version", f"must be {VERSION}")
    order = _strlist(raw.get("model_order"), "model_order")
    perf_order = _strlist(raw.get("perf_order"), "perf_order")
    if sorted(order) != sorted(perf_order):
        _err("perf_order", f"must be a permutation of model_order {order}, not {perf_order}")

    prompt_sets = _table(raw.get("prompt_sets"), "prompt_sets")
    for name, files in prompt_sets.items():
        m = SET_RE.match(name)
        if not m:
            _err(f"prompt_sets.{name}", "a set name is its stream count followed by 'x' (4x, 2x, 1x)")
        files = _strlist(files, f"prompt_sets.{name}")
        if len(files) != int(m.group(1)):
            _err(f"prompt_sets.{name}", f"is named for {m.group(1)} streams but lists {len(files)} prompt files")
        for i, p in enumerate(files):
            _relpath(p, f"prompt_sets.{name}[{i}]")

    ab_sets = _ab_prompt_sets(raw.get("ab_prompt_sets", {}))

    fixtures = _table(raw.get("fixtures"), "fixtures")
    for k, v in fixtures.items():
        _relpath(v, f"fixtures.{k}")

    drafters = _table(raw.get("drafters"), "drafters")
    for name, d in drafters.items():
        key = f"drafters.{name}"
        _table(d, key)
        _known(d, key, _DRAFTER_KEYS)
        if "engine" not in d:
            _err(f"{key}.engine", "is required (a drafter with no engine overrides declares an empty table)")
        _engine(d["engine"], f"{key}.engine")
        _engine_combines(d["engine"], f"{key}.engine")
        if "with_head" in d:
            _engine(d["with_head"], f"{key}.with_head")
            _engine_combines({**d["engine"], **d["with_head"]}, f"{key}.with_head")
        if "fp8_drafter" in d:  # not a flag: the FP8 drafter is still a knob
            _table(d["fp8_drafter"], f"{key}.fp8_drafter", "a table of string values")
            for k, v in d["fp8_drafter"].items():
                if not k.startswith("TENYAK_"):
                    _err(f"{key}.fp8_drafter.{k}", "a drafter override must be a TENYAK_* engine variable")
                if SECRET_RE.search(k):
                    _err(f"{key}.fp8_drafter.{k}", "a secret-named variable cannot be a drafter override")
                _str(v, f"{key}.fp8_drafter.{k}")
        if "path" in d:
            _relpath(d["path"], f"{key}.path")
            if d["engine"].get("drafter_dir") not in (None, d["path"]):
                _err(f"{key}.path", f"must be engine.drafter_dir ({d['engine']['drafter_dir']})")

    tiny = _table(raw.get("tiny"), "tiny")
    for name, t in tiny.items():
        key = f"tiny.{name}"
        _table(t, key)
        _known(t, key, _TINY_KEYS)
        for field in ("paths", "goldens"):
            _table(t.get(field), f"{key}.{field}")
            if not t[field]:
                _err(f"{key}.{field}", "must not be empty")
            for k, v in t[field].items():
                _relpath(v, f"{key}.{field}.{k}")
        if "tokenizer" in t:
            _relpath(t["tokenizer"], f"{key}.tokenizer")
        if "not_applicable" in t:
            na = _table(t["not_applicable"], f"{key}.not_applicable")
            for rid, why in na.items():
                _str(rid, f"{key}.not_applicable.{rid}")
                if not isinstance(why, str) or not why.strip():
                    _err(f"{key}.not_applicable.{rid}", "must be a non-empty reason")

    oracles = _table(raw.get("oracles"), "oracles")
    for name, o in oracles.items():
        _table(o, f"oracles.{name}")
        for k, v in o.items():
            _relpath(v, f"oracles.{name}.{k}")

    models = _table(raw.get("models"), "models")
    for mid in order:
        if mid not in models:
            _err(f"model_order", f"names {mid}, which has no [models.{mid}] table")
    for mid in models:
        if mid not in order:
            _err(f"models.{mid}", f"is not in model_order {order}")
    catalog = {"version": VERSION, "model_order": list(order), "perf_order": list(perf_order),
               "prompt_sets": {k: list(v) for k, v in prompt_sets.items()},
               "ab_prompt_sets": ab_sets,
               "fixtures": dict(fixtures), "drafters": {k: dict(v) for k, v in drafters.items()},
               "tiny": {k: {**v, "not_applicable": dict(v.get("not_applicable", {}))} for k, v in tiny.items()},
               "oracles": {k: dict(v) for k, v in oracles.items()},
               "mixed": _mixed(raw.get("mixed")), "models": {}, "presets": {}}
    for mid in order:
        catalog["models"][mid] = _model(mid, models[mid], catalog)

    _cross(catalog)
    ids = {r["id"] for r in matrix_rows(catalog)}
    # not-applicable reasons: a real row id, no evidence for that tiny family,
    # and a non-empty reason (already checked in the tiny loop above).
    for fam, t in catalog["tiny"].items():
        na = t.get("not_applicable", {})
        if not na:
            continue
        saved = {f: catalog["tiny"][f].get("not_applicable", {}) for f in catalog["tiny"]}
        for f in catalog["tiny"]:
            catalog["tiny"][f]["not_applicable"] = {}
        base_rows = {r["id"]: r for r in matrix_rows(catalog)}
        for f in catalog["tiny"]:
            catalog["tiny"][f]["not_applicable"] = saved[f]
        fam_models = [mid for mid in order if catalog["models"][mid]["tiny"] == fam]
        for rid, why in na.items():
            if not isinstance(why, str) or not why.strip():
                _err(f"tiny.{fam}.not_applicable.{rid}", "must be a non-empty reason")
            if rid not in ids:
                _err(f"tiny.{fam}.not_applicable.{rid}", f"{rid!r} is not a model x check matrix ID")
            for mid in fam_models:
                if base_rows[rid]["cells"][mid]["evidence"]:
                    _err(f"tiny.{fam}.not_applicable.{rid}",
                         f"{rid!r} already has evidence for {mid} and cannot be not applicable")
    presets = _table(raw.get("presets"), "presets")
    for pid, p in presets.items():
        catalog["presets"][pid] = _preset(pid, p, catalog, ids)
    no_preset = {mid for mid in order if catalog["models"][mid]["no_preset"]}
    conflict = sorted(no_preset & set(catalog["presets"]))
    if conflict:
        _err(f"presets.{conflict[0]}",
             f"{conflict[0]} is marked no_preset and must not have a preset")
    expected = sorted(set(order) - no_preset)
    if sorted(catalog["presets"]) != expected:
        _err("presets", "every model needs exactly one preset unless it is marked no_preset = true: "
             f"{expected} vs {sorted(catalog['presets'])}")
    seen = {}
    for mid in order:
        if catalog["models"][mid]["no_preset"]:
            continue
        for k in speed_keys(catalog, mid) + boot_keys(catalog, mid):
            if k in seen:
                _err(f"models.{mid}", f"metric {k} is already owned by {seen[k]}")
            seen[k] = mid
    return catalog


def _ab_prompt_sets(sets):
    """The optional `[ab_prompt_sets]` table, `tools/ab`'s own sets (never the gate's)."""
    _table(sets, "ab_prompt_sets")
    out = {}
    for name, files in sets.items():
        key = f"ab_prompt_sets.{name}"
        m = AB_SET_RE.match(name)
        if not m:
            _err(key, "a set name is a lower-case label ending in a letter, then its stream count and 'x' (agent4x)")
        files = _strlist(files, key)
        if len(files) != int(m.group(1)):
            _err(key, f"is named for {m.group(1)} streams but lists {len(files)} prompt files")
        for i, p in enumerate(files):
            _relpath(p, f"{key}[{i}]")
            if not p.endswith(".ids"):
                _err(f"{key}[{i}]", f"must be a .ids file (its .json source sits beside it), not {p!r}")
        out[name] = list(files)
    return out


def _mixed(m):
    """The `[mixed]` table: the one workload every preset's mixed-load row runs."""
    key = "mixed"
    _table(m, key)
    _known(m, key, _MIXED_KEYS)
    for f in _MIXED_KEYS:
        if f not in m:
            _err(f"{key}.{f}", "is required")
    agents = _strlist(m["agents"], f"{key}.agents")
    for i, p in enumerate(agents):
        _relpath(p, f"{key}.agents[{i}]")
    out = {"agents": agents, "long": _relpath(m["long"], f"{key}.long")}
    for f in ("long_len", "long_after", "long_decode", "decode", "row_budget", "prefill_chunk", "passes"):
        v = _int(m[f], f"{key}.{f}")
        if v <= 0:
            _err(f"{key}.{f}", f"must be a positive integer, not {v}")
        out[f] = v
    if out["prefill_chunk"] > out["row_budget"]:
        _err(f"{key}.prefill_chunk", f"must not exceed row_budget {out['row_budget']}, not {out['prefill_chunk']}")
    return out


def _model(mid, m, catalog):
    key = f"models.{mid}"
    _table(m, key)
    _known(m, key, _MODEL_KEYS)
    for f in _MODEL_REQUIRED:
        if f not in m:
            _err(f"{key}.{f}", "is required")
    out = {"label": _str(m["label"], f"{key}.label"),
           "path": _relpath(m["path"], f"{key}.path"),
           "arch": _str(m["arch"], f"{key}.arch"),
           "prefix": _str(m["prefix"], f"{key}.prefix") if m["prefix"] != "" else "",
           "primary": _bool(m["primary"], f"{key}.primary"),
           "optional": _bool(m["optional"], f"{key}.optional"),
           "quantized": _bool(m["quantized"], f"{key}.quantized"),
           "no_preset": _bool(m.get("no_preset", False), f"{key}.no_preset"),
           "prompt_source": _str(m["prompt_source"], f"{key}.prompt_source"),
           "kv_rows": _strlist(m["kv_rows"], f"{key}.kv_rows", nonempty=False)}
    if out["prefix"] and not PREFIX_RE.match(out["prefix"]):
        _err(f"{key}.prefix", f"must be lower-case words joined by '_' and end with '_', not {out['prefix']!r}")
    if out["prompt_source"] not in PROMPT_SOURCES:
        _err(f"{key}.prompt_source", f"must be one of {', '.join(PROMPT_SOURCES)}")
    for f, table in (("tiny", "tiny"), ("oracles", "oracles")):
        out[f] = _str(m[f], f"{key}.{f}")
        if out[f] not in catalog[table]:
            _err(f"{key}.{f}", f"{out[f]!r} has no [{table}.{out[f]}] table")
    stages = _strlist(m["stages"], f"{key}.stages")
    for s in stages:
        if s not in STAGES:
            _err(f"{key}.stages", f"unknown stage {s!r} (stages are {' '.join(STAGES)})")
    if stages != [s for s in STAGES if s in stages]:
        _err(f"{key}.stages", f"must be declared in stage order ({' '.join(STAGES)})")
    out["stages"] = stages
    if "exact_stage" in m:
        out["exact_stage"] = _str(m["exact_stage"], f"{key}.exact_stage")
        if out["exact_stage"] not in stages:
            _err(f"{key}.exact_stage", f"{out['exact_stage']!r} is not one of this model's stages {stages}")
    elif out["optional"]:
        _err(f"{key}.exact_stage", "an optional checkpoint needs the stage its exactness recipe runs in")
    sets = _strlist(m["sets"], f"{key}.sets")
    for s in sets:
        if s not in catalog["prompt_sets"]:
            _err(f"{key}.sets", f"{s!r} has no [prompt_sets.{s}] entry")
    counts = [int(SET_RE.match(s).group(1)) for s in sets]
    if counts != sorted(counts, reverse=True):
        _err(f"{key}.sets", f"must run from the most streams to the fewest, not {sets}")
    out["sets"] = sets
    if "prompt_files" in m:
        pf = _table(m["prompt_files"], f"{key}.prompt_files")
        out["prompt_files"] = {}
        for sname, files in pf.items():
            fk = f"{key}.prompt_files.{sname}"
            if sname not in sets:
                _err(fk, f"is not one of this model's sets {sets}")
            files = _strlist(files, fk)
            want = int(SET_RE.match(sname).group(1))
            if len(files) != want:
                _err(fk, f"is named for {want} streams but lists {len(files)} prompt files")
            for i, p in enumerate(files):
                _relpath(p, f"{fk}[{i}]")
            out["prompt_files"][sname] = files
    if "mixed_agents" in m:
        agents = _strlist(m["mixed_agents"], f"{key}.mixed_agents")
        for i, p in enumerate(agents):
            _relpath(p, f"{key}.mixed_agents[{i}]")
        out["mixed_agents"] = agents
    drafters = _strlist(m["drafters"], f"{key}.drafters")
    if drafters[0] != "plain":
        _err(f"{key}.drafters", f"must start with plain (the reference every drafter is compared with), not {drafters}")
    for d in drafters:
        if d not in catalog["drafters"]:
            _err(f"{key}.drafters", f"{d!r} has no [drafters.{d}] table")
    out["drafters"] = drafters
    kvs = _strlist(m["kv_dtypes"], f"{key}.kv_dtypes")
    if kvs[0] != "bf16":
        _err(f"{key}.kv_dtypes", f"must start with bf16, not {kvs}")
    for dt in kvs:
        if dt not in KV_DTYPES:
            _err(f"{key}.kv_dtypes", f"unsupported KV dtype {dt!r} (known: {', '.join(KV_DTYPES)})")
    out["kv_dtypes"] = kvs
    for r in out["kv_rows"]:
        if r not in KV_ROWS:
            _err(f"{key}.kv_rows", f"unknown KV row {r!r} (known: {', '.join(KV_ROWS)})")
    if out["kv_rows"]:
        if "kv_stage" not in m:
            _err(f"{key}.kv_stage", "is required when kv_rows is not empty")
        out["kv_stage"] = _str(m["kv_stage"], f"{key}.kv_stage")
        if out["kv_stage"] not in stages:
            _err(f"{key}.kv_stage", f"{out['kv_stage']!r} is not one of this model's stages {stages}")
        if "spec" in out["kv_rows"]:
            if "kv_spec_set" not in m:
                _err(f"{key}.kv_spec_set", "is required when kv_rows contains spec")
            out["kv_spec_set"] = _str(m["kv_spec_set"], f"{key}.kv_spec_set")
            if out["kv_spec_set"] not in sets:
                _err(f"{key}.kv_spec_set", f"{out['kv_spec_set']!r} is not one of this model's sets {sets}")
    elif "kv_stage" in m or "kv_spec_set" in m:
        _err(key, "kv_stage / kv_spec_set need kv_rows")
    holder = _table(m["holder"], f"{key}.holder")
    _known(holder, f"{key}.holder", {"gib", "tag", "exact"})
    gib = _int(holder.get("gib"), f"{key}.holder.gib")
    if gib < 0:
        _err(f"{key}.holder.gib", f"must not be negative, not {gib}")
    tag = holder.get("tag", "")
    if not isinstance(tag, str):
        _err(f"{key}.holder.tag", f"must be a string, not {tag!r}")
    if gib and not tag:
        _err(f"{key}.holder.tag", "a checkpoint with a holder size needs a tag")
    if not gib and tag:
        _err(f"{key}.holder.tag", "a zero-size holder takes no tag")
    exact = _bool(holder.get("exact"), f"{key}.holder.exact")
    if exact and not gib:
        _err(f"{key}.holder.exact", "a checkpoint with no holder is never held, so it cannot record held exactness")
    out["holder"] = {"gib": gib, "tag": tag, "exact": exact}
    if "variant_of" in m or "path_suffix" in m:
        if "variant_of" not in m or "path_suffix" not in m:
            _err(key, "variant_of and path_suffix go together")
        out["variant_of"] = _str(m["variant_of"], f"{key}.variant_of")
        out["path_suffix"] = _str(m["path_suffix"], f"{key}.path_suffix")
    return out


def _cross(catalog):
    """Checks that need every model parsed."""
    models, order = catalog["models"], catalog["model_order"]
    primary = [mid for mid in order if models[mid]["primary"]]
    if len(primary) != 1:
        _err("models", f"exactly one model must be primary, not {primary or 'none'}")
    p = primary[0]
    if order[0] != p:
        _err("model_order", f"the primary checkpoint {p} comes first, not {order[0]}")
    if catalog["perf_order"][0] != p:
        _err("perf_order", f"the primary checkpoint {p} is measured first, not {catalog['perf_order'][0]}")
    if models[p]["optional"]:
        _err(f"models.{p}.optional", "the primary checkpoint cannot be optional")
    if models[p]["no_preset"]:
        _err(f"models.{p}.no_preset", "the primary checkpoint needs a preset")
    if models[p]["prefix"]:
        _err(f"models.{p}.prefix", f"the primary checkpoint's metrics are unprefixed, not {models[p]['prefix']!r}")
    if not [dt for dt in models[p]["kv_dtypes"] if dt != "bf16"]:
        _err(f"models.{p}.kv_dtypes", "the primary checkpoint needs at least one quantised KV format "
             "(the tiny and real KV rows run over them)")
    prefixes, tags, exact_stages, paths = {}, {}, {}, {}
    for mid in order:
        m = models[mid]
        key = f"models.{mid}"
        if m["path"] in paths:
            _err(f"{key}.path", f"{m['path']!r} is already the path of {paths[m['path']]}")
        paths[m["path"]] = mid
        if mid != p and not m["prefix"]:
            _err(f"{key}.prefix", "only the primary checkpoint may have an empty metric prefix")
        if m["quantized"] and not m["prefix"]:
            _err(f"{key}.quantized", "a weight-quantised checkpoint needs its own metric prefix")
        if m["prefix"] in prefixes:
            _err(f"{key}.prefix", f"{m['prefix']!r} is already used by {prefixes[m['prefix']]}")
        prefixes[m["prefix"]] = mid
        if m["no_preset"] and "perf" in m["stages"]:
            _err(f"{key}.no_preset", "a model without a preset cannot declare the perf stage")
        if m["optional"]:
            if m["exact_stage"] in exact_stages:
                _err(f"{key}.exact_stage", f"stage {m['exact_stage']!r} is already the optional stage of "
                     f"{exact_stages[m['exact_stage']]}")
            exact_stages[m["exact_stage"]] = mid
        if m["holder"]["gib"]:
            if m["holder"]["tag"] in tags:
                _err(f"{key}.holder.tag", f"{m['holder']['tag']!r} is already used by {tags[m['holder']['tag']]}")
            tags[m["holder"]["tag"]] = mid
        if "variant_of" in m:
            base = m["variant_of"]
            if base not in models:
                _err(f"{key}.variant_of", f"{base!r} has no [models.{base}] table")
            if base == mid:
                _err(f"{key}.variant_of", "a model cannot be a variant of itself")
            b = models[base]
            if "variant_of" in b:
                _err(f"{key}.variant_of", f"{base} is itself a variant")
            if m["path"] != b["path"] + m["path_suffix"]:
                _err(f"{key}.path", f"must be {b['path']}{m['path_suffix']} (variant_of {base}), not {m['path']}")
            for f in ("arch", "tiny", "oracles"):
                if m[f] != b[f]:
                    _err(f"{key}.{f}", f"a variant of {base} shares its {f} ({b[f]!r}), not {m[f]!r}")


def _preset(pid, p, catalog, ids):
    key = f"presets.{pid}"
    _table(p, key)
    _known(p, key, _PRESET_KEYS)
    for f in _PRESET_REQUIRED:
        if f not in p:
            _err(f"{key}.{f}", "is required")
    mid = _str(p["model"], f"{key}.model")
    if mid not in catalog["models"]:
        _err(f"{key}.model", f"{mid!r} has no [models.{mid}] table")
    if mid != pid:
        _err(f"{key}.model", f"a preset is named for its checkpoint (its speed metrics are looked up by ID): "
             f"[presets.{pid}] must declare model = {pid!r}, not {mid!r}")
    m = catalog["models"][mid]
    slots = _int(p["slots"], f"{key}.slots")
    if slots != 4:
        _err(f"{key}.slots", f"the published maxima are four-slot, not {slots}")
    floor = _int(p["min_mem_available_gib"], f"{key}.min_mem_available_gib")
    if floor < 8:
        _err(f"{key}.min_mem_available_gib", f"the published floor is 8 GiB of measured MemAvailable, not {floor}")
    ctx = _table(p["max_context_tokens"], f"{key}.max_context_tokens")
    for dt, n in ctx.items():
        if dt not in m["kv_dtypes"]:
            _err(f"{key}.max_context_tokens.{dt}", f"{dt} is not a KV dtype of {mid} ({m['kv_dtypes']})")
        if _int(n, f"{key}.max_context_tokens.{dt}") <= 0:
            _err(f"{key}.max_context_tokens.{dt}", f"must be a positive token count, not {n}")
    for dt in ("bf16", "fp8"):
        if dt not in ctx:
            _err(f"{key}.max_context_tokens", f"the published {dt} KV maximum is required")
    policy = _table(p["context_policy"], f"{key}.context_policy")
    if sorted(policy) != sorted(ctx):
        _err(f"{key}.context_policy", "must have the same KV dtype keys as max_context_tokens "
             f"({sorted(ctx)}), not {sorted(policy)}")
    norm_policy = {}
    for dt, v in policy.items():
        if v not in CONTEXT_POLICIES:
            _err(f"{key}.context_policy.{dt}", f"must be one of {', '.join(CONTEXT_POLICIES)}, not {v!r}")
        norm_policy[dt] = v
    out = {"model": mid, "slots": slots, "min_mem_available_gib": floor,
           "max_context_tokens": {k: int(v) for k, v in ctx.items()}, "context_policy": norm_policy}
    pre = m["prefix"]
    for field, want in (("decode", [f"{pre}decode_8k_ms", f"{pre}decode_64k_ms"]),
                        ("prefill", [f"{pre}prefill_8k_tps", f"{pre}prefill_64k_tps"]),
                        ("multibench", [f"{pre}multi_{s}_{d}_tps" for s in m["sets"] for d in m["drafters"]])):
        got = _strlist(p[field], f"{key}.{field}")
        if got != want:
            _err(f"{key}.{field}", f"must be exactly {want}, not {got}")
        out[field] = got
    extra = []
    if "ctxbench_extra" in p:
        raw_extra = p["ctxbench_extra"]
        if not isinstance(raw_extra, list):
            _err(f"{key}.ctxbench_extra", "must be an array of tables")
        names = set()
        for i, spec in enumerate(raw_extra):
            ek = f"{key}.ctxbench_extra[{i}]"
            _table(spec, ek)
            _known(spec, ek, _CTXBENCH_EXTRA_KEYS)
            for f in _CTXBENCH_EXTRA_KEYS:
                if f not in spec:
                    _err(f"{ek}.{f}", "is required")
            name = _str(spec["name"], f"{ek}.name")
            if not re.match(r"^[a-z0-9]+$", name):
                _err(f"{ek}.name", f"must be lower-case letters and digits, not {name!r}")
            if name in names:
                _err(f"{ek}.name", f"repeats {name!r}")
            names.add(name)
            entry = {"name": name, "slots": _int(spec["slots"], f"{ek}.slots"),
                     "len": _int(spec["len"], f"{ek}.len"), "chunk": _int(spec["chunk"], f"{ek}.chunk")}
            for f in ("slots", "len", "chunk"):
                if entry[f] <= 0:
                    _err(f"{ek}.{f}", f"must be positive, not {entry[f]}")
            entry["decode"] = f"{pre}decode_{name}_ms"
            entry["prefill"] = f"{pre}prefill_{name}_tps"
            extra.append(entry)
        got = [e["decode"] for e in extra] + [e["prefill"] for e in extra]
        have = set(out["decode"] + out["prefill"] + out["multibench"])
        for k in got:
            if k in have:
                _err(f"{key}.ctxbench_extra", f"metric {k!r} collides with another speed metric")
        out["ctxbench_extra"] = extra
    else:
        out["ctxbench_extra"] = []
    quality = _strlist(p["quality"], f"{key}.quality")
    for q in quality:
        if q not in ids:
            _err(f"{key}.quality", f"{q!r} is not a model x check matrix ID")
    out["quality"] = quality
    # the mixed-load row (#105): the exact metric names, the drafter, the tolerances
    mixed = _strlist(p["mixed"], f"{key}.mixed")
    if len(mixed) != 3:
        _err(f"{key}.mixed", f"must gate exactly 3 metrics, not {len(mixed)}: {mixed}")
    suffixes = []
    for i, name in enumerate(mixed):
        if not name.startswith(f"{pre}mixed_") or not name.endswith("_ms"):
            _err(f"{key}.mixed[{i}]", f"must be {pre}mixed_<metric>_ms, not {name!r}")
        s = name[len(pre) + len("mixed_"):-len("_ms")]
        if s not in MIXED_METRICS:
            _err(f"{key}.mixed[{i}]", f"{s!r} is not a gated mixed metric ({', '.join(MIXED_METRICS)})")
        suffixes.append(s)
    if len(set(suffixes)) != len(suffixes):
        _err(f"{key}.mixed", f"repeats a metric: {mixed}")
    missing = [s for s in MIXED_REQUIRED if s not in suffixes]
    if missing:
        _err(f"{key}.mixed", f"must gate {' and '.join(MIXED_REQUIRED)}: {mixed}")
    if not any(s in suffixes for s in MIXED_EITHER):
        _err(f"{key}.mixed", f"must gate one of {' / '.join(MIXED_EITHER)}: {mixed}")
    out["mixed"] = mixed
    drafter = _str(p["mixed_drafter"], f"{key}.mixed_drafter")
    if drafter not in m["drafters"]:
        _err(f"{key}.mixed_drafter", f"{drafter!r} is not a drafter of {mid} ({m['drafters']})")
    out["mixed_drafter"] = drafter
    tol = _table(p["mixed_tol_pct"], f"{key}.mixed_tol_pct")
    if sorted(tol) != sorted(suffixes):
        _err(f"{key}.mixed_tol_pct", f"must hold exactly the gated metrics {sorted(suffixes)}, not {sorted(tol)}")
    out["mixed_tol_pct"] = {}
    for k, v in tol.items():
        # tomllib parses `5` as an int and `5.0` as a float; both are numbers here
        if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0 < v <= 50):
            _err(f"{key}.mixed_tol_pct.{k}", f"must be a number in (0, 50], not {v!r}")
        out["mixed_tol_pct"][k] = float(v)
    return out


# ---- derived keys --------------------------------------------------------
def speed_keys(catalog, mid):
    """The preset's declared speed metrics for `mid` (decode, prefill, ctxbench extras, multibench, mixed load)."""
    if catalog["models"][mid].get("no_preset"):
        return []
    p = catalog["presets"][mid]
    extra = [k for e in p.get("ctxbench_extra", []) for k in (e["decode"], e["prefill"])]
    return list(p["decode"]) + list(p["prefill"]) + extra + list(p["multibench"]) + list(p["mixed"])


def mixed_suffix(catalog, key):
    """The gated metric a `{prefix}mixed_<suffix>_ms` key names."""
    for mid, p in catalog["presets"].items():
        if key in p["mixed"]:
            pre = catalog["models"][p["model"]]["prefix"]
            return key[len(pre) + len("mixed_"):-len("_ms")]
    raise KeyError(key)


def mixed_tol(catalog):
    """Every gated mixed metric's tolerance, by full metric name."""
    return {k: p["mixed_tol_pct"][mixed_suffix(catalog, k)] for p in catalog["presets"].values() for k in p["mixed"]}


def boot_keys(catalog, mid):
    """The three boot metrics perf measures for `mid` (not declared by the preset)."""
    if catalog["models"][mid].get("no_preset"):
        return []
    pre = catalog["models"][mid]["prefix"]
    return [f"{pre}cold_first_s", f"{pre}cold_resident_s", f"{pre}warm_first_s"]


def quantized_dtypes(catalog):
    """Every quantised KV format any published model uses, in the canonical order."""
    have = {dt for mid in catalog["model_order"] for dt in catalog["models"][mid]["kv_dtypes"]
            if not catalog["models"][mid].get("no_preset")}
    return [dt for dt in KV_DTYPES if dt in have and dt != "bf16"]


def set_names(catalog):
    """Every prompt set a published model uses, from the most streams to the fewest."""
    have = {s for mid in catalog["model_order"] for s in catalog["models"][mid]["sets"]
            if not catalog["models"][mid].get("no_preset")}
    return sorted(have, key=lambda s: -int(SET_RE.match(s).group(1)))


def required_paths(catalog):
    """Every path the manifest references, sorted."""
    out = []
    for mid in catalog["model_order"]:
        m = catalog["models"][mid]
        out.append(m["path"])
        for files in m.get("prompt_files", {}).values():
            out += files
        if m["prompt_source"] == "json":  # re-tokenized from the saved .json source
            for s in m["sets"]:
                files = m.get("prompt_files", {}).get(s, catalog["prompt_sets"][s])
                out += [p.removesuffix(".ids") + ".json" for p in files]
    for d in catalog["drafters"].values():
        if "path" in d:
            out.append(d["path"])
    for files in catalog["prompt_sets"].values():
        out += files
    for files in catalog.get("ab_prompt_sets", {}).values():
        out += files + [p.removesuffix(".ids") + ".json" for p in files]
    mx = catalog.get("mixed")
    if mx:
        out.append(mx["long"])
        for m in catalog["models"].values():
            if m.get("no_preset"):
                continue
            agents = m.get("mixed_agents", mx["agents"])
            out += agents
            if m["prompt_source"] == "json":  # re-tokenized from the .json
                out += [p.removesuffix(".ids") + ".json" for p in agents if p.endswith(".ids")]
    out += list(catalog["fixtures"].values())
    for t in catalog["tiny"].values():
        out += list(t["paths"].values()) + list(t["goldens"].values())
        if t.get("tokenizer"):
            out.append(t["tokenizer"])
    for o in catalog["oracles"].values():
        out += list(o.values())
    return sorted(set(out))


def git_index(root):
    """Every path in `root`'s Git index."""
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR")}
    out = subprocess.run(["git", "-C", root, "ls-files", "-z"], check=True, capture_output=True, env=env).stdout
    return {p.decode() for p in out.split(b"\0") if p}


def validate_tracked(root, catalog, index=None):
    """Every referenced path outside `models/` and `refdata/` must be in the index and on
    disk.  A directory needs tracked descendants under its own slash boundary, all present.
    `index` overrides the Git index (tests).  Raises `ManifestError` listing every problem."""
    tracked = git_index(root) if index is None else set(index)
    problems = []
    if MANIFEST not in tracked:
        problems.append(f"{MANIFEST}: not in the Git index")
    for path in [MANIFEST] + required_paths(catalog):
        if path.startswith(EXTERNAL):
            continue  # weights and third-party reference data: external by policy
        full = os.path.join(root, path)
        if path in tracked:
            if not os.path.isfile(full):
                problems.append(f"{path}: in the Git index but not a file on disk")
            continue
        kids = sorted(p for p in tracked if p.startswith(path + "/"))
        if not kids:
            problems.append(f"{path}: not in the Git index (no tracked file or directory by that name)")
            continue
        if not os.path.isdir(full):
            problems.append(f"{path}: tracked files live under it but it is not a directory on disk")
        for p in kids:
            if not os.path.isfile(os.path.join(root, p)):
                problems.append(f"{p}: in the Git index but not a file on disk (under {path})")
    if problems:
        raise ManifestError(f"{MANIFEST}: referenced paths are not all tracked and present:\n  "
                            + "\n  ".join(problems))


# ---- the model x check matrix -------------------------------------------
def _c(stage, name):
    return ("check", stage, name)


def _ref(stage, name):
    """A plain-vs-saved-reference comparison: only `identical tokens` proves identity."""
    return ("ref", stage, name)


def _fo(stage, name):
    """A label the gate only emits when that row fails (it cannot be required for PASS)."""
    return ("fail_only", stage, name)


def _m(key):
    return ("metric", key)


def _scope(need, key, mid, model):
    """(evidence key, why this model is structurally excluded)."""
    if "arch" in need and model["arch"] != need["arch"]:
        return None, f"the {need['arch']} architecture only"
    if "model" in need and mid != need["model"]:
        return None, f"the {need['model']} checkpoint only"
    if "kv" in need and need["kv"] not in model["kv_dtypes"]:
        return None, f"{need['kv']} KV is not a published format of this checkpoint"
    if "drafter" in need and need["drafter"] not in model["drafters"]:
        return None, f"{need['drafter']} is not a drafter of this checkpoint"
    if "quantized" in need and model["quantized"] != need["quantized"]:
        return None, ("a weight-quantised checkpoint only" if need["quantized"]
                      else "an unquantised checkpoint only")
    return {"all": "*", "tiny": model["tiny"], "arch": model["arch"], "model": mid,
            "kv": need.get("kv"), "drafter": need.get("drafter"), "set": need.get("set")}[key], None


def matrix_rows(catalog):
    """The ordered logical checks, each with the evidence every model is expected to
    produce: `{"id", "label", "cells": {model_id: {"evidence": [...], "na": reason|None}}}`.

    Applicability comes from the manifest alone -- never from a stage that was not
    selected, a checkpoint that is absent, a set that was not run or a result."""
    models, order = catalog["models"], catalog["model_order"]
    qdts, sets = quantized_dtypes(catalog), set_names(catalog)
    # the quantised KV formats each published tiny fixture family runs under, from
    # the manifest (presetless trials do not add evidence requirements)
    tiny_q = {fam: [dt for dt in KV_DTYPES if dt != "bf16"
                    and any(dt in m["kv_dtypes"] for m in models.values()
                            if m["tiny"] == fam and not m.get("no_preset"))]
              for fam in catalog["tiny"]}
    rows = []

    def add(rid, label, cells, key="all"):
        rows.append({"id": rid, "label": label, "cells": cells, "_key": key})

    def scoped(need=None, key="all", ev=None):
        out = {}
        for mid in order:
            k, why = _scope(need or {}, key, mid, models[mid])
            out[mid] = {"evidence": [] if why else list((ev or {}).get(k, [])), "na": why}
        return out

    # ---- fast: the tiny fixture families (one run per family, not per checkpoint)
    add("fast.tiny_stage", "fast · tiny stagecheck",
        scoped(key="tiny", ev={"qwen": [_c("fast", "stagecheck")]}), key="tiny")
    add("fast.tiny_batch", "fast · tiny batchcheck",
        scoped(key="tiny", ev={"qwen": [_c("fast", "batchcheck")],
                               "inkling": [_c("fast", "batchcheck tiny Inkling")],
                               "nemochonk": [_c("fast", f"batchcheck tiny NemoChonk, {dt} KV")
                                             for dt in ("fp8", "bf16")]}), key="tiny")
    add("fast.tiny_forward", "fast · tiny forwardcheck",
        scoped(key="tiny", ev={"qwen": [_c("fast", "forwardcheck tiny"), _c("fast", "forwardcheck tiny, coded"),
                                        _c("fast", "forwardcheck tiny per-expert")],
                               "inkling": [_c("fast", "forwardcheck tiny Inkling")],
                               "nemochonk": [_c("fast", "forwardcheck tiny NemoChonk"),
                                             _c("fast", "forwardcheck tiny NemoChonk, coded")]}), key="tiny")
    add("fast.tiny_vision", "fast · tiny visioncheck / visionfwd",
        scoped(key="tiny", ev={"nemochonk": [_c("fast", "visioncheck tiny NemoChonk"),
                                             _c("fast", "visionfwd tiny NemoChonk")]}), key="tiny")
    add("fast.tiny_decode", "fast · tiny decodecheck",
        scoped(key="tiny", ev={"qwen": [_c("fast", "decodecheck"), _c("fast", "decodecheck coded"),
                                        _c("fast", "decodecheck uncapped"),
                                        _c("fast", "decodecheck uncapped bf16")],
                               "inkling": [_c("fast", "inkdecodecheck tiny Inkling")]}), key="tiny")
    add("fast.tiny_mtp", "fast · tiny mtpcheck",
        scoped(need={"drafter": "mtp"}, key="tiny", ev={"qwen": [_c("fast", "mtpcheck tiny")]}), key="tiny")
    add("fast.tiny_sched", "fast · tiny schedcheck (incl. invariants)",
        scoped(key="tiny", ev={"qwen": [_c("fast", "schedcheck tiny"), _c("fast", "schedcheck tiny MTP"),
                                        _c("fast", "schedcheck tiny invariants")],
                               "inkling": [_c("fast", "schedcheck tiny Inkling"),
                                           _c("fast", "schedcheck tiny Inkling invariants")],
                               "nemochonk": [_c("fast", f"schedcheck tiny NemoChonk, {dt} KV")
                                             for dt in ("fp8", "bf16")]
                               + [_c("fast", f"schedcheck tiny NemoChonk invariants, {dt} KV")
                                  for dt in ("fp8", "bf16")]}), key="tiny")
    add("fast.tiny_prefix", "fast · tiny prefixcheck",
        scoped(key="tiny", ev={"qwen": [_c("fast", "prefixcheck tiny"), _c("fast", "prefixcheck tiny pooled KV")],
                               "inkling": [_c("fast", "prefixcheck tiny Inkling"),
                                           _c("fast", "prefixcheck tiny Inkling pooled KV")],
                               "nemochonk": [_c("fast", f"prefixcheck tiny NemoChonk{pool}, {dt} KV")
                                             for dt in ("fp8", "bf16")
                                             for pool in ("", " pooled")]
                               + [_c("fast", f"prefixcheck tiny NemoChonk vision, {dt} KV")
                                  for dt in ("fp8", "bf16")]}), key="tiny")
    add("fast.tiny_prefix_faults", "fast · tiny prefixcheck --faults",
        scoped(key="tiny", ev={"qwen": [_c("fast", "prefixcheck tiny faults")],
                               "inkling": [_c("fast", "prefixcheck tiny Inkling faults")],
                               "nemochonk": [_c("fast", f"prefixcheck tiny NemoChonk faults, {dt} KV")
                                             for dt in ("fp8", "bf16")]}), key="tiny")
    add("fast.tiny_fork", "fast · tiny forkcheck",
        scoped(key="tiny", ev={"qwen": [_c("fast", "forkcheck tiny"), _c("fast", "forkcheck tiny pooled KV")],
                               "inkling": [_c("fast", "forkcheck tiny Inkling"),
                                           _c("fast", "forkcheck tiny Inkling pooled KV")],
                               "nemochonk": [_c("fast", f"forkcheck tiny NemoChonk{pool}, {dt} KV")
                                             for dt in ("fp8", "bf16")
                                             for pool in ("", " pooled")]}), key="tiny")
    add("fast.tiny_verify", "fast · tiny verifycheck",
        scoped(key="tiny", ev={"qwen": [_c("fast", "verifycheck tiny")],
                               "inkling": [_c("fast", "verifycheck tiny Inkling")],
                               "nemochonk": [_c("fast", f"verifycheck tiny NemoChonk, {dt} KV")
                                             for dt in ("fp8", "bf16")]}), key="tiny")
    add("fast.tiny_pool", "fast · tiny kvpoolcheck",
        scoped(key="tiny", ev={"qwen": [_c("fast", "kvpoolcheck tiny")],
                               "inkling": [_c("fast", "kvpoolcheck tiny Inkling")],
                               "nemochonk": [_c("fast", f"kvpoolcheck tiny NemoChonk, {dt} KV")
                                             for dt in ("fp8", "bf16")]}), key="tiny")
    add("fast.tiny_logprob", "fast · tiny logprobcheck",
        scoped(key="tiny", ev={"qwen": [_c("fast", "logprobcheck tiny")],
                               "inkling": [_c("fast", "logprobcheck tiny Inkling")]}), key="tiny")
    add("fast.tiny_serve", "fast · tiny serve_e2e (Inkling/NemoChonk: smoke; the full serve_e2e runs on tiny Qwen)",
        scoped(key="tiny", ev={"qwen": [_c("fast", "serve_e2e tiny")],
                               "inkling": [_c("fast", "serve smoke tiny Inkling")],
                               "nemochonk": [_c("fast", "serve smoke tiny NemoChonk"),
                                             _c("fast", "serve smoke tiny NemoChonk, no drafter")]}), key="tiny")
    add("fast.tiny_graph", "fast · tiny graphcheck",
        scoped(key="tiny", ev={"qwen": [_c("fast", "graphcheck tiny")],
                               "inkling": [_c("fast", "graphcheck tiny Inkling")]
                               + [_c("fast", f"graphcheck tiny Inkling, {dt} KV") for dt in tiny_q["inkling"]],
                               "nemochonk": [_c("fast", f"graphcheck tiny NemoChonk, {dt} KV")
                                             for dt in ("fp8", "bf16")]}),
        key="tiny")
    add("fast.tiny_rowinv", "fast · tiny rowinv",
        scoped(key="tiny", ev={"qwen": [_c("fast", "rowinv tiny T=8"), _c("fast", "rowinv tiny T=16")],
                               "inkling": [_c("fast", "rowinv tiny Inkling T=8"), _c("fast", "rowinv tiny Inkling T=16")]
                               + [_c("fast", f"rowinv tiny Inkling T=16, {dt} KV") for dt in tiny_q["inkling"]],
                               "nemochonk": [_c("fast", f"rowinv tiny NemoChonk T={t}, {dt} KV")
                                             for t in (8, 16) for dt in ("fp8", "bf16")]}),
        key="tiny")
    add("fast.tiny_detcheck", "fast · tiny detcheck",
        scoped(key="tiny", ev={"qwen": [_c("fast", f"detcheck tiny T={t}") for t in (1, 32, 400)],
                               "inkling": [_c("fast", f"detcheck tiny Inkling T={t}") for t in (1, 8, 16, 20, 400)]
                               + [_c("fast", f"detcheck tiny Inkling T=400, {dt} KV") for dt in tiny_q["inkling"]],
                               "nemochonk": [_c("fast", f"detcheck tiny NemoChonk T={t}, {dt} KV")
                                             for t in (1, 400) for dt in ("fp8", "bf16")]
                               + [_c("fast", f"detcheck tiny NemoChonk union T={t}") for t in (20, 100)]}),
        key="tiny")
    for dt in qdts:
        add(f"fast.tiny_kv.{dt}", f"fast · tiny {dt} KV (sched/prefix/fork/pool)",
            scoped(need={"kv": dt}, key="tiny",
                   ev={"qwen": [_c("fast", f"schedcheck tiny MTP, {dt} KV"),
                                _c("fast", f"prefixcheck tiny pooled, {dt} KV"),
                                _c("fast", f"forkcheck tiny, {dt} KV"),
                                _c("fast", f"kvpoolcheck tiny, {dt} KV")],
                       "inkling": [_c("fast", f"schedcheck tiny Inkling, {dt} KV"),
                                   _c("fast", f"prefixcheck tiny Inkling pooled, {dt} KV"),
                                   _c("fast", f"forkcheck tiny Inkling, {dt} KV"),
                                   _c("fast", f"kvpoolcheck tiny Inkling, {dt} KV")],
                       **({"nemochonk": [_c("fast", f"schedcheck tiny NemoChonk, {dt} KV"),
                                         _c("fast", f"prefixcheck tiny NemoChonk pooled, {dt} KV"),
                                         _c("fast", f"forkcheck tiny NemoChonk, {dt} KV"),
                                         _c("fast", f"kvpoolcheck tiny NemoChonk, {dt} KV")]}
                          if dt == "fp8" else {})}), key="tiny")
    add("fast.qsa_selects", "fast · QSA select/scorer kernels",
        scoped(need={"arch": "qwen4"}, key="arch", ev={"qwen4": [_c("fast", "qsaselcheck")]}), key="arch")
    add("fast.inkling_kernels", "fast · Inkling loop-state / decode-expert kernels",
        scoped(need={"arch": "inkling2"}, key="arch",
               ev={"inkling2": [_c("fast", "inkattncheck"), _c("fast", "inkmoedcheck")]}), key="arch")
    add("fast.tiny_gpu_cargo", "fast · tiny GPU tests (cargo)",
        scoped(key="tiny", ev={"inkling": [_c("fast", "inkling GPU tests (engine)"),
                                           _c("fast", "inkling GPU tests (cuda)")]}), key="tiny")
    add("fast.prefix_fingerprint", "fast · prefix fingerprint goldens (combined)",
        scoped(ev={"*": [_c("fast", "prefix fingerprint goldens")]}))
    add("fast.bufspec", "fast · buffer-table checks (combined)",
        scoped(ev={"*": [_c("fast", "bufspec tables")]}))

    # ---- sanitize: the same tiny checks under compute-sanitizer
    add("sanitize.memcheck_stage", "sanitize · memcheck tiny stagecheck",
        scoped(key="tiny", ev={"qwen": [_c("sanitize", "memcheck stagecheck")]}),
        key="tiny")
    add("sanitize.memcheck_batch", "sanitize · memcheck tiny batchcheck",
        scoped(key="tiny", ev={"qwen": [_c("sanitize", "memcheck batchcheck")],
                               "inkling": [_c("sanitize", "memcheck batchcheck tiny Inkling")],
                               "nemochonk": [_c("sanitize", "memcheck batchcheck tiny NemoChonk, fp8 KV")]}), key="tiny")
    add("sanitize.memcheck_forward", "sanitize · memcheck tiny forwardcheck",
        scoped(key="tiny", ev={"qwen": [_c("sanitize", "memcheck forwardcheck tiny"),
                                        _c("sanitize", "memcheck forwardcheck tiny, coded")],
                               "inkling": [_c("sanitize", "memcheck forwardcheck tiny Inkling")],
                               "nemochonk": [_c("sanitize", "memcheck forwardcheck tiny NemoChonk")]}), key="tiny")
    add("sanitize.memcheck_decode", "sanitize · memcheck tiny decodecheck",
        scoped(key="tiny", ev={"qwen": [_c("sanitize", "memcheck decodecheck"),
                                        _c("sanitize", "memcheck decodecheck coded")],
                               "inkling": [_c("sanitize", "memcheck inkdecodecheck tiny Inkling")]}), key="tiny")
    add("sanitize.memcheck_mtp", "sanitize · memcheck tiny mtpcheck",
        scoped(need={"drafter": "mtp"}, key="tiny",
               ev={"qwen": [_c("sanitize", "memcheck mtpcheck tiny")]}), key="tiny")
    add("sanitize.memcheck_sched", "sanitize · memcheck tiny schedcheck",
        scoped(key="tiny", ev={"qwen": [_c("sanitize", "memcheck schedcheck tiny MTP")],
                               "inkling": [_c("sanitize", "memcheck schedcheck tiny Inkling")],
                               "nemochonk": [_c("sanitize", "memcheck schedcheck tiny NemoChonk, fp8 KV")]}), key="tiny")
    add("sanitize.memcheck_fork", "sanitize · memcheck tiny forkcheck",
        scoped(key="tiny", ev={"qwen": [_c("sanitize", "memcheck forkcheck tiny")],
                               "inkling": [_c("sanitize", "memcheck forkcheck tiny Inkling")],
                               "nemochonk": [_c("sanitize", "memcheck forkcheck tiny NemoChonk, fp8 KV")]}), key="tiny")
    add("sanitize.memcheck_logprob", "sanitize · memcheck tiny logprobcheck",
        scoped(key="tiny", ev={"qwen": [_c("sanitize", "memcheck logprobcheck tiny")],
                               "inkling": [_c("sanitize", "memcheck logprobcheck tiny Inkling")]}), key="tiny")
    for dt in qdts:
        add(f"sanitize.memcheck_prefix.{dt}", f"sanitize · memcheck tiny prefixcheck, {dt} KV",
            scoped(need={"kv": dt}, key="tiny",
                   ev={"qwen": [_c("sanitize", f"memcheck prefixcheck tiny pooled, {dt} KV")],
                       "inkling": [_c("sanitize", f"memcheck prefixcheck tiny Inkling pooled, {dt} KV")],
                       **({"nemochonk": [_c("sanitize", f"memcheck prefixcheck tiny NemoChonk pooled, {dt} KV")]}
                          if dt == "fp8" else {})}), key="tiny")
    add("sanitize.racecheck_stage", "sanitize · racecheck tiny stage checks",
        scoped(key="tiny", ev={"qwen": [_c("sanitize", "racecheck stagecheck")]}), key="tiny")
    add("sanitize.racecheck_forward", "sanitize · racecheck tiny forwardcheck",
        scoped(key="tiny", ev={"qwen": [_c("sanitize", "racecheck forwardcheck tiny")],
                               "inkling": [_c("sanitize", "racecheck forwardcheck tiny Inkling")]}), key="tiny")
    add("sanitize.racecheck_decode", "sanitize · racecheck tiny decodecheck",
        scoped(key="tiny", ev={"qwen": [_c("sanitize", "racecheck decodecheck")],
                               "inkling": [_c("sanitize", "racecheck inkdecodecheck tiny Inkling")]}), key="tiny")
    add("sanitize.racecheck_mtp", "sanitize · racecheck tiny mtpcheck",
        scoped(need={"drafter": "mtp"}, key="tiny",
               ev={"qwen": [_c("sanitize", "racecheck mtpcheck tiny")]}), key="tiny")
    add("sanitize.memcheck_qsa", "sanitize · memcheck QSA selects",
        scoped(need={"arch": "qwen4"}, key="arch", ev={"qwen4": [_c("sanitize", "memcheck qsaselcheck")]}),
        key="arch")
    add("sanitize.racecheck_qsa", "sanitize · racecheck QSA selects",
        scoped(need={"arch": "qwen4"}, key="arch", ev={"qwen4": [_c("sanitize", "racecheck qsaselcheck")]}),
        key="arch")
    add("sanitize.memcheck_inkling_kernels", "sanitize · memcheck Inkling kernels",
        scoped(need={"arch": "inkling2"}, key="arch",
               ev={"inkling2": [_c("sanitize", "memcheck inkattncheck"), _c("sanitize", "memcheck inkmoedcheck")]}),
        key="arch")
    add("sanitize.racecheck_inkling_kernels", "sanitize · racecheck Inkling kernels",
        scoped(need={"arch": "inkling2"}, key="arch",
               ev={"inkling2": [_c("sanitize", "racecheck inkattncheck"), _c("sanitize", "racecheck inkmoedcheck")]}),
        key="arch")

    # ---- cpu: the real checkpoints' tokenizer / processor (the primary, plus Inkling's and NemoChonk's grammarcheck)
    add("cpu.grammar", "cpu · grammarcheck",
        scoped(key="model", ev={"qwen_bf16": [_c("cpu", "grammarcheck")],
                                "inkling": [_c("cpu", "grammarcheck inkling")],
                                "nemochonk": [_c("cpu", "grammarcheck nemochonk")]}))
    add("cpu.videoproc", "cpu · videoproccheck", scoped(key="model", ev={"qwen_bf16": [_c("cpu", "videoproccheck")]}))

    # ---- real checkpoints
    real = {
        "real.forward": ("real · forwardcheck", ["forwardcheck"]),
        "real.mtp": ("real · mtpcheck", ["mtpcheck"]),
        "real.graph": ("real · graphcheck", ["graphcheck", "graphcheck head off"]),
        "real.serve": ("real · servecheck", ["servecheck"]),
        "real.moe_tile": ("real · moecheck (narrow MoE tile)",
                          ["moecheck T=32 (narrow MoE tile)", "moecheck T=128 (narrow MoE tile)"]),
        "real.detcheck": ("real · detcheck (Qwen T=200; Inkling T=1, 20, 400)",
                          ["detcheck T=200 (narrow MoE tile)"]),
        "real.rowinv": ("real · rowinv (Qwen T=8 at 16.6k; Inkling T=8, 16 across the SWA window)",
                        ["qsa select exact (rowinv, 16.6k prefix)"]),
        "real.spec_sched": ("real · schedcheck --spec-only",
                            ["schedcheck spec MTP", "schedcheck spec DFlash2", "schedcheck spec DFlash2 FP8 drafter"]),
        "real.structcheck": ("real · structcheck", ["structcheck MTP", "structcheck DFlash2"]),
        "real.logprob": ("real · logprobcheck", ["logprobcheck MTP", "logprobcheck DFlash2"]),
        "real.prefix": ("real · prefixcheck", ["prefixcheck"]),
        "real.fork": ("real · forkcheck", ["forkcheck"]),
        "real.kvpool": ("real · kvpoolcheck", ["kvpoolcheck"]),
        "real.vision": ("real · visioncheck", ["visioncheck", "visionfwd"]),
        "real.mm_image": ("real · mmcheck image vs HF", ["mmcheck vs HF", "mmcheck logit drift"]),
        "real.mm_video": ("real · mmcheck video vs HF", ["mmcheck video rotary rows", "mmcheck video logit drift"]),
        "real.mm_spec": ("real · mmcheck --spec (image and video)",
                         ["mmcheck --spec MTP", "mmcheck --spec DFlash2",
                          "mmcheck video --spec MTP", "mmcheck video --spec DFlash2"]),
    }
    INK_REAL_ROWS = {
        "real.forward": ["forwardcheck Inkling"],
        "real.prefix": ["prefixcheck Inkling"],
        "real.fork": ["forkcheck Inkling"],
        "real.vision": ["visioncheck Inkling"],
        "real.logprob": ["logprobcheck Inkling"],
        "real.rowinv": ["rowinv Inkling T=8", "rowinv Inkling T=16"],
        "real.detcheck": ["detcheck Inkling T=1", "detcheck Inkling T=20", "detcheck Inkling T=400"],
    }
    NEMO_REAL_ROWS = {
        "real.forward": ["forwardcheck NemoChonk"],
        "real.prefix": ["prefixcheck NemoChonk"],
        "real.fork": ["forkcheck NemoChonk"],
        "real.spec_sched": ["schedcheck spec NemoChonk"],
        "real.vision": ["visioncheck NemoChonk", "visionfwd NemoChonk"],
        "real.rowinv": ["rowinv NemoChonk T=16"],
        "real.detcheck": ["detcheck NemoChonk T=1", "detcheck NemoChonk T=20", "detcheck NemoChonk T=400"],
    }
    for rid, (label, names) in real.items():
        ev = {"qwen_bf16": [_c("correct", n) for n in names]}
        if rid == "real.structcheck":
            ev["inkling"] = [_c("inkling", "structcheck DSpark")]
        elif rid in INK_REAL_ROWS:
            ev["inkling"] = [_c("inkling", n) for n in INK_REAL_ROWS[rid]]
        if rid in NEMO_REAL_ROWS:
            ev["nemochonk"] = [_c("nemochonk", n) for n in NEMO_REAL_ROWS[rid]]
        if rid == "real.graph":
            ev["inkling"] = [_c("inkling", "graphcheck Inkling")]
        add(rid, label, scoped(key="model", ev=ev))
    add("real.nll", "real · NLL vs saved reference",
        scoped(key="model", ev={"nemochonk": [_c("nemochonk", "NLL vs saved reference")]}))
    add("real.serve_e2e", "real · serve_e2e (images)",
        scoped(key="model", ev={"nemochonk": [_c("nemochonk", "serve_e2e NemoChonk")]}))
    # an oracle cargo target is its own row: it does not stand in for visioncheck
    add("real.gpu_oracles", "real · GPU oracle tests (cargo)",
        scoped(key="model", ev={"inkling": [_c("inkling", "inkling GPU tests (real checkpoint)")]}))

    # ---- checkpoint loading and weight quantisation
    add("checkpoint.storecheck", "checkpoint · storecheck",
        scoped(key="model", ev={"qwen_fp8": [_c("fp8", "storecheck")]}))
    add("checkpoint.store_cargo", "checkpoint · store test (cargo)",
        scoped(key="model", ev={"inkling": [_c("inkling", "inkling store test (real checkpoint)")]}))
    add("checkpoint.config", "checkpoint · config test (cargo)",
        scoped(key="model", ev={"qwen_fp8": [_c("fp8", "qwen4 fp8 config test")]}))
    add("checkpoint.nll", "checkpoint · NLL vs BF16",
        scoped(need={"quantized": True}, key="model",
               ev={"qwen_fp8": [_c("fp8", "NLL vs bf16")]}))
    add("checkpoint.kld", "checkpoint · KLD vs BF16",
        scoped(need={"quantized": True}, key="model", ev={"qwen_fp8": [_c("fp8", "KLD vs bf16")]}))

    # ---- quantised KV on the real checkpoint
    kv_names = {"nll": "{dt} KV: NLL vs bf16 KV", "kld": "{dt} KV: KLD vs bf16 KV",
                "tail": "{dt} KV: decoded tail vs bf16 KV"}
    kv_labels = {"nll": "NLL", "kld": "KLD", "tail": "decoded tail", "spec": "speculation == plain"}
    for dt in qdts:
        for kind in KV_ROWS:
            cells = {}
            for mid in order:
                m = models[mid]
                _, why = _scope({"kv": dt}, "model", mid, m)
                ev = []
                if not why and kind in m["kv_rows"]:
                    st = m["kv_stage"]
                    if kind == "spec":
                        s = m["kv_spec_set"]
                        ev = [_fo(st, f"{dt} KV: multibench {s} plain")]
                        ev += [_c(st, f"{dt} KV: {d} {s} == plain") for d in m["drafters"] if d != "plain"]
                    else:
                        ev = [_c(st, kv_names[kind].format(dt=dt))]
                cells[mid] = {"evidence": ev, "na": why}
            add(f"kv.{dt}.{kind}", f"kv · {dt} {kv_labels[kind]} vs bf16 KV" if kind != "spec"
                else f"kv · {dt} speculation == plain", cells)

    # ---- Inkling's decode experts end to end
    add("moed.tail", "moed · decoded tail vs tensor-core experts",
        scoped(need={"arch": "inkling2"}, key="model",
               ev={"inkling": [_c("inkling", "decode experts: decoded tail vs tensor-core experts")]}))
    add("moed.kld", "moed · decoded-tail KLD vs tensor-core experts",
        scoped(need={"arch": "inkling2"}, key="model",
               ev={"inkling": [_c("inkling", "decode experts: decoded-tail KLD vs tensor-core experts")]}))

    # ---- exactness: plain vs the saved reference, and every drafter vs plain
    for s in sets:
        cells = {}
        for mid in order:
            m = models[mid]
            ev = []
            if s in m["sets"] and m.get("exact_stage"):
                st = m["exact_stage"]
                ev = [_ref(st, f"plain {s} vs reference"), _fo(st, f"multibench {s} plain")]
                ev += [_c(st, f"{d} {s} == plain") for d in m["drafters"] if d != "plain"]
            cells[mid] = {"evidence": ev, "na": None}
        add(f"exact.{s}", f"exact · {s}", cells, key="set")

    # ---- perf: one row per metric group, never "all metrics"
    for rid, label, name in (("perf.decode_8k", "perf · decode 8k", "decode_8k_ms"),
                             ("perf.decode_64k", "perf · decode 64k", "decode_64k_ms"),
                             ("perf.prefill_8k", "perf · prefill 8k", "prefill_8k_tps"),
                             ("perf.prefill_64k", "perf · prefill 64k", "prefill_64k_tps"),
                             ("perf.boot_cold_first", "perf · cold start, first token", "cold_first_s"),
                             ("perf.boot_cold_resident", "perf · cold start, fully resident", "cold_resident_s"),
                             ("perf.boot_warm_first", "perf · warm start (holder)", "warm_first_s")):
        cells = {}
        for mid in order:
            if models[mid]["no_preset"]:
                cells[mid] = {"evidence": [], "na": "no preset"}
            else:
                cells[mid] = {"evidence": [_m(models[mid]["prefix"] + name)], "na": None}
        add(rid, label, cells)
    presets_now = catalog.get("presets", {})
    extra_names = sorted({e["name"] for p in presets_now.values() for e in p.get("ctxbench_extra", [])})
    for name in extra_names:
        for kind, suffix, label in (("decode", "ms", f"perf · decode {name}"),
                                    ("prefill", "tps", f"perf · prefill {name}")):
            cells = {}
            for mid in order:
                p = presets_now.get(mid)
                if models[mid]["no_preset"]:
                    cells[mid] = {"evidence": [], "na": "no preset"}
                elif p and any(e["name"] == name for e in p.get("ctxbench_extra", [])):
                    cells[mid] = {"evidence": [_m(f"{models[mid]['prefix']}{kind}_{name}_{suffix}")], "na": None}
                else:
                    cells[mid] = {"evidence": [], "na": f"no {name} ctxbench row in this preset"}
            add(f"perf.{kind}_{name}", label, cells)
    for s in sets:
        cells = {}
        for mid in order:
            m = models[mid]
            if m["no_preset"]:
                cells[mid] = {"evidence": [], "na": "no preset"}
                continue
            ev = [_m(f"{m['prefix']}multi_{s}_{d}_tps") for d in m["drafters"]] if s in m["sets"] else []
            cells[mid] = {"evidence": ev, "na": None}
        add(f"perf.multi.{s}", f"perf · multibench {s}", cells, key="set")
    # the mixed-load row (#105): the three metrics each preset gates.  `_validate` builds
    # the row list before the presets are parsed (it only needs the IDs), so an absent
    # preset contributes no evidence here.
    presets = catalog.get("presets", {})
    mixed_cells = {mid: ({"evidence": [], "na": "no preset"} if models[mid]["no_preset"] else
                        {"evidence": [_m(k) for k in presets.get(mid, {}).get("mixed", [])], "na": None})
                   for mid in order}
    primary = next(mid for mid in order if models[mid]["primary"])
    gated = presets.get(primary, {}).get("mixed", [])
    mixed_label = ", ".join(MIXED_LABELS[mixed_suffix(catalog, k)] for k in gated) if gated else "ITL, long TTFT"
    add("perf.mixed", f"perf · mixed load ({mixed_label})", mixed_cells)

    for r in rows:
        if r["_key"] == "tiny":
            for mid in order:
                fam = models[mid]["tiny"]
                why = catalog["tiny"].get(fam, {}).get("not_applicable", {}).get(r["id"])
                if why:
                    r["cells"][mid] = {"evidence": [], "na": why}
    for r in rows:
        r["label"] = _shared_label(r, models, order)
        del r["_key"]
    return rows


def _shared_label(row, models, order):
    """Mark a row whose evidence is produced once per architecture (a tiny fixture
    family or a kernel set), not once per checkpoint."""
    if row["_key"] not in ("tiny", "arch"):
        return row["label"]
    for arch in {models[mid]["arch"] for mid in order if not models[mid].get("no_preset")}:
        group = [mid for mid in order if models[mid]["arch"] == arch and not models[mid].get("no_preset")]
        if len(group) < 2:
            continue
        evs = [row["cells"][mid]["evidence"] for mid in group]
        if evs[0] and all(e == evs[0] for e in evs[1:]):
            return f"{row['label']} (shared by arch)"
    return row["label"]


def _cell(evidence, checks, metrics):
    if not evidence:
        return NOT_RUN  # applicable, but nothing is expected to produce evidence yet
    failed = False
    for e in evidence:
        if e[0] == "metric":
            failed |= any(r[5] in PERF_FAIL for r in metrics.get(e[1], ()))
        else:
            failed |= any(not ok for ok, _ in checks.get((e[1], e[2]), ()))
    if failed:
        return FAIL  # any failed contributing verdict wins, duplicates included
    for e in evidence:
        if e[0] == "fail_only":
            continue  # only ever emitted on failure: it cannot be required for PASS
        if e[0] == "metric":
            hits = metrics.get(e[1], ())
            if not hits or not all(r[5] in PERF_PASS for r in hits):
                return NOT_RUN  # new, uncompared, filtered out or never measured
            continue
        hits = checks.get((e[1], e[2]), ())
        if not hits or not all(ok for ok, _ in hits):
            return NOT_RUN
        if e[0] == "ref" and not all(detail in REF_PROOF for _, detail in hits):
            return NOT_RUN  # a re-seeded reference or an allowed drift proves nothing
    return PASS


def coverage(catalog, checks, metric_rows):
    """The report's matrix from the finalized check tuples and perf metric rows."""
    idx, midx = {}, {}
    for stage, name, ok, detail in checks:
        idx.setdefault((stage, name), []).append((bool(ok), detail or ""))
    for row in metric_rows or ():
        midx.setdefault(row[0], []).append(row)
    rows = []
    notes = []
    for r in matrix_rows(catalog):
        cells, na = {}, {}
        for mid in catalog["model_order"]:
            spec = r["cells"][mid]
            manifest_reason = catalog["tiny"].get(catalog["models"][mid]["tiny"], {}).get(
                "not_applicable", {}).get(r["id"])
            if spec["na"]:
                cells[mid], na[mid] = NA, spec["na"]
                if manifest_reason and spec["na"] == manifest_reason:
                    notes.append(f"not applicable (bench/models.toml): {r['label']} / "
                                 f"{catalog['models'][mid]['label']}: {manifest_reason}")
            else:
                cells[mid] = _cell(spec["evidence"], idx, midx)
        rows.append({"id": r["id"], "label": r["label"], "cells": cells, "na": na})
    return {"models": list(catalog["model_order"]),
            "labels": {mid: catalog["models"][mid]["label"] for mid in catalog["model_order"]},
            "rows": rows, "manifest_na": notes}


LEGEND = (
    "cells: PASS, FAIL, not run, not applicable. `not run` also covers a check the manifest expects that "
    "no stage ran yet, a reference that "
    "was re-seeded or a drift that was allowed, and a metric that was filtered out, is new or was never "
    "measured.",
    "A row marked (shared by arch) runs once per tiny fixture family or kernel set, not once per "
    "checkpoint, and never exercises the real weights; a combined row's failure flags every family it "
    "covers without naming a culprit. The `cpu` rows run against the primary checkpoint, plus "
    "`grammarcheck` against Inkling when it is present and against NemoChonk; no `cpu` row runs against the FP8 checkpoint. "
    "Reasons in bench/models.toml `not_applicable` are footnoted below the table.",
)


def matrix_markdown(matrix):
    """The `## model x check` section, as report lines."""
    ids = matrix["models"]
    lines = ["", "## model × check",
             f"models: {', '.join(matrix['labels'][m] for m in ids)}"]
    lines += list(LEGEND)
    lines += ["", "| check | " + " | ".join(matrix["labels"][m] for m in ids) + " |",
              "|---" * (len(ids) + 1) + "|"]
    for r in matrix["rows"]:
        lines.append(f"| {r['label']} | " + " | ".join(r["cells"][m] for m in ids) + " |")
    if matrix.get("manifest_na"):
        lines.append("")
        lines += matrix["manifest_na"]
    return lines
