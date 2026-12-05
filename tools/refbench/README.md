# tools/refbench — an external performance bar for tenyak-engine

`docs/BACKLOG.md` item 4: compare against vLLM / SGLang / TokenSpeed, or write
down exactly why it cannot be done.

**Short answer: llama.cpp runs this model on this box, and it is the only one of
the three named reference engines that does.** vLLM and SGLang both install, but
neither registers this checkpoint's architecture name. Everything below is the
record.

## What works

`llama.cpp` master (`ggml commit 8b42ea7`) has a full `qwen4exp`
implementation — hyper-connections, QSA sparse attention with the pooled
indexer, the PLE n-gram hash embedding, and the MTP head — and its converter
registers **`Qwen4MoeForConditionalGeneration`**, which is exactly what
`models/qwen4-35b-a3b/config.json` declares. No rename, no patch, no shim.

Installed under `tmp/` (never `/tmp`):

| path | what |
|---|---|
| `tmp/llama.cpp/` | clone of ggml-org/llama.cpp, master @ 8b42ea7 |
| `tmp/llama.cpp/build-cuda/` | CMake build, `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=121a-real` |
| `tmp/refbench/gguf/qwen4-35b-a3b-nople.gguf` | 71.85 GB — trunk + vision + MTP, bf16 |
| `tmp/refbench/gguf/qwen4-35b-a3b-ple.gguf` | 40.96 GB — the n-gram PLE table, bf16 |
| `tmp/venv-ref/` | venv holding the vLLM 0.34.0 install (unused, see below) |

llama.cpp's CUDA CMakeLists already knows `121a-real`, so sm_121 needed no
patching; the build configured and compiled first try with CUDA 13.0.88.

### Why the GGUF is split in two

One 105.84 GiB file cannot be offloaded to a 121.6 GiB unified-memory pool that
also has to hold the KV cache and compute buffers. The converter has
`--no-ple` / `--ple-only`, and the runtime has `--shard` (alias `--ple`), so:

```
trunk  66.9 GiB  -> GPU
PLE    38.2 GiB  -> --shard, host/mmap, streamed per token (16 rows x 128 dims x 2 B)
```

This is the same shape as the engine's own design (the engine never copies the
PLE table either), so the split does not by itself disadvantage llama.cpp.

`tools/refbench/convert.sh` reproduces both files. It runs with
`CUDA_VISIBLE_DEVICES=` and `ionice -c3 nice -n19` so the conversion never
touches the GPU and yields the NVMe to any benchmark. It took about 5 minutes
for both files.

### Disk it costs

| path | size |
|---|---|
| `tmp/refbench/gguf/` | **106 GB** (71.85 GB trunk + 40.96 GB PLE) |
| `tmp/venv-ref/` | 9.1 GB (the unused vLLM install) |
| `tmp/llama.cpp/` | 495 MB (source + CUDA build) |

`tmp/refbench/gguf/` is reproducible from `convert.sh` in ~5 minutes, so it is
safe to delete once the measurements are done. (It, `tmp/venv-ref/` and the
llama.cpp build were deleted after the comparison in `docs/BENCH.md`; rebuild
them with the steps above to measure again.) `tmp/venv-ref/` is only there to
document the vLLM attempt and can be deleted now — see "What was tried" below.
Note `docs/BACKLOG.md` item 11 cleans `tmp/`; these three paths are new and are
not in its keep list.

## How to run it

```bash
# 1. the prompt has to be TEXT; tmp/prompt-16k.txt is 16,384 token ids
tmp/venv-oracle/bin/python \
    tools/refbench/detok.py                 # -> tmp/refbench/prompt-16k-text.txt

# 2. prompt of an exact token length (llama.cpp's own tokenizer counts it)
python3 tools/refbench/mkprompt.py --target 16384 \
    --out tmp/refbench/prompt-16384.txt

# 3. measure, under the GPU lease, warm second pass
tools/gpu --exclusive python3 tools/refbench/refbench.py \
    --ctx 16384 --decode 16 --repeat 2
```

At 512k / 1M the parent should run:

```bash
python3 tools/refbench/mkprompt.py --target 524288  --out tmp/refbench/prompt-524288.txt
python3 tools/refbench/mkprompt.py --target 1048576 --out tmp/refbench/prompt-1048576.txt

tools/gpu --exclusive python3 tools/refbench/refbench.py \
    --ctx 524288 --decode 16 --repeat 2 --out tmp/refbench/llamacpp-512k.json
tools/gpu --exclusive python3 tools/refbench/refbench.py \
    --ctx 1048576 --decode 16 --repeat 2 --out tmp/refbench/llamacpp-1m.json
```

`refbench.py` reports `load_ms`, `prompt_tokens`, `prompt_eval_ms`,
`prefill_tok_s`, `eval_runs`, `eval_ms`, `decode_ms_per_tok`, `ttft_ms` and
`peak_gpu_mib` (sampled from `nvidia-smi` while the process runs), and writes
the raw llama.cpp log to `tmp/refbench/llamacpp-<tag>-pass<N>.log`.

Useful flags: `--ngl` (layers offloaded, default 99), `--ubatch` (default 2048,
matching `ctxbench --chunk 2048`; worth sweeping 512/1024/2048/4096 to give
llama.cpp its best configuration), `--cpu-only` (sets `CUDA_VISIBLE_DEVICES=`
so a smoke test never takes the GPU while another agent holds the lease).

## Measurement method, and where it differs from `docs/BENCH.md`

Matched:

* fixed prompt of a fixed **token** length, counted by llama.cpp's own
  tokenizer, from the same corpus as `mtpspeed`'s prompt;
* fixed decode length;
* `-c` is set to `ctx + decode`, exactly as `ctxbench` allocates `len + decode`;
* `--repeat 2`, report pass 2 — never a cold run against a warm one.

Not matched, and the parent should say so in any comparison:

* **`--repeat 2` is two processes, not two passes in one process.** llama.cpp
  re-mmaps and re-uploads the trunk in each process, so pass 2 is
  page-cache-warm but not weights-already-resident. The engine's `ctxbench`
  keeps the weights resident across its two passes. Pass 2 is therefore
  slightly *unfavourable* to llama.cpp, and `load_ms` on pass 2 is not the
  engine's "engine construction 390–530 ms".
* **The engine's 16k prompt has no BOS; llama.cpp adds one.** The text
  detokenizes to exactly 16,384 ids and llama.cpp counts it as exactly 16,384
  tokens, so the prefill length matches; the extra BOS is a wash.
* **llama.cpp counts the first generated token inside prompt eval**, so
  `eval_runs` is `decode - 1`. `refbench.py` reports the raw counts and divides
  by `eval_runs`, which is what llama.cpp itself does.
* The engine's `decode ms/token` is a steady-state number; a 16-token decode is
  short enough that the first few steps (still warming caches) are a visible
  fraction of it. Use `--decode 64` if the parent wants a cleaner decode number.

## Verified working (CPU-only smoke test)

The GPU was leased by the parent thread's `ctxbench` for the whole of this task,
so the smoke test was run with `--cpu-only --ngl 0`. That exercises the entire
model — trunk, hyper-connections, QSA + pooled indexer, the PLE n-gram shard via
`--shard`, and the tokenizer — without touching the GPU.

`--ctx 512 --decode 4 --repeat 1 --ngl 0 --cpu-only` (first pass, disk-cold):

| | |
|---|---|
| load | 51.07 s |
| prompt | 511 tokens in 77.42 s = **6.60 tok/s** |
| decode | 3 runs in 3240.67 ms = **1080 ms/token** |
| TTFT | 128.5 s |
| peak GPU | 0 MiB (CPU only) |

Output was coherent English continuing the essay (`[__](https`), and stderr
carried no error or warning other than "no usable GPU found". **These are CPU
numbers and must not be compared against the engine's GPU numbers.**

**Not verified:** the CUDA offload path (`--ngl 99`) on sm_121, and therefore
any GPU-side performance number. The kernels are compiled for `121a-real` and
`ggml_cuda_init` succeeds when a device is visible, but no GPU run was possible
under the lease.

### Why pass 2 matters, measured

`--ctx 128 --decode 2 --repeat 2 --ngl 0 --cpu-only`, same command twice:

| | pass 1 | pass 2 |
|---|---|---|
| `load_ms` | ~38,000 | **3,050** |
| wall | 54.9 s | **23.1 s** |

A 12x difference in load time from the page cache alone. This is the concrete
reason `docs/BENCH.md`'s "never compare a cold run against a warm one" rule
matters for the reference engine too.

## What was tried, in order

### 1. vLLM — installs, does not know this architecture

```
python3 -m venv tmp/venv-ref
tmp/venv-ref/bin/pip install --no-cache-dir "vllm==0.34.0"
```

Install **succeeded**: PyPI publishes
`vllm-0.34.0-cp38-abi3-manylinux_2_28_aarch64.whl`, it resolves against
`torch==2.14.0` (`2.14.0+cu130`, aarch64) and `flashinfer-python==0.7.3`, and
`import vllm` works. The aarch64 + cu130 wheel gap that the backlog warned
about does not exist for vLLM 0.34.0.

It fails at the model, not the install:

```
>>> ModelRegistry.get_supported_archs()
'Qwen4ExpForCausalLM', 'Qwen4ExpForConditionalGeneration', 'Qwen4ExpMTP'
>>> "Qwen4MoeForConditionalGeneration" in archs
False
```

vLLM ships `vllm/models/qwen4_exp/` (with `ngram_embedding.py`, `ple_layer.py`,
`qsa.py`, `qsa_indexer.py`, `mtp.py`) for the **pre-release** `Qwen4Exp` name.
The released checkpoint declares `Qwen4MoeForConditionalGeneration` /
`model_type: qwen4_moe`, and neither vLLM 0.34.0 nor vLLM `main` maps one to the
other.

A config rename is structurally viable and was tested up to config resolution:
`transformers 5.22.2` (vLLM's pin) has `Qwen4ExpConfig` / `Qwen4ExpTextConfig`
and no `Qwen4Moe*` at all; `Qwen4ExpTextConfig(**our text_config)` constructs
without error; and with a rewritten `config.json`
(`architectures: ["Qwen4ExpForConditionalGeneration"]`, `model_type: qwen4_exp`,
`text_config.model_type: qwen4_exp_text` — see `tmp/refbench/vllm-cfg/`)
`vllm.transformers_utils.config.get_config()` returns `Qwen4ExpConfig` with the
right architecture. **End-to-end loading was not attempted**: it needs the GPU
(which was leased) and ~106 GiB of the 121.6 GiB pool for weights alone, before
any KV cache.

Two further risks for a vLLM attempt on this box, both unverified:

* vLLM's pinned `torch 2.14.0+cu130` has
  `arch list ['sm_80','sm_90','sm_100','sm_110','sm_120']` — **no sm_121 and no
  PTX**. It would have to rely on sm_120 cubins running on sm_121. (The oracle
  venv's `torch 2.14.1+cu130` reports `get_device_capability() == (12, 1)`, so
  torch itself is fine; it is vLLM's own precompiled kernels that are the
  question.)
* vLLM's `Qwen4Exp` implementation would need to keep the 38.15 GiB PLE table
  off the GPU to fit at all.

### 2. SGLang — same story, not installed

`pip install sglang==1.0.0` would work: PyPI has
`sglang-1.0.0-cp312-cp312-manylinux_2_34_aarch64.whl`. It was not installed
because the registry check already answered the question — SGLang v1.0.0 has
`python/sglang/srt/models/qwen4_exp.py` with
`EntryClass = [Qwen4ExpForConditionalGeneration]` and
`sglang/srt/configs/qwen4_exp.py` with `model_type = "qwen4_exp"`. Same missing
`Qwen4Moe` name, same rename would be needed, same ~106 GiB problem.

One thing in SGLang's favour if someone does pursue it: it has
`Qwen4ExpPinnedHostEmbedding` and a `test_qwen4_exp_ple_offload.py`, i.e. it can
keep the PLE table in pinned host memory — which is what makes the memory
budget plausible.

### 3. TokenSpeed — no aarch64 wheel

`tokenspeed` on PyPI is at 0.1.1 with two files per release and **no aarch64
wheel**. Installing it would mean a source build against CUDA 13.0 for sm_121,
which is exactly the multi-hour dead end the task said to avoid. Not attempted.

### 4. llama.cpp — works (see above)

## Is a fair comparison possible on this machine?

Partly, and with one structural caveat.

**Possible.** llama.cpp is an independent implementation of this exact
architecture, compiled natively for sm_121, and it fits the box once the PLE
table is a shard. Prefill tok/s and decode ms/token at 16k on one stream are
directly comparable to `docs/BENCH.md`'s 948–1146 tok/s and 79.3 ms/token, and
the memory footprint is comparable to the engine's 67.7 GiB resident.

**The caveat is the memory budget at 512k / 1M.** The engine holds 67.7 GiB of
weights and 20.62 KiB/token of state, so 1 stream at 1M is 20.69 GiB of state
and it fits. llama.cpp needs the 66.9 GiB trunk on the GPU, plus the 38.2 GiB
PLE shard (mmap'd, only the touched rows resident), plus its own KV cache for
QSA — and it does not have the engine's advantage of a hand-sized state pool.
Whether `-c 1048576` fits at all is an open question that only the parent's run
can answer; if it does not, `-ot` (override-tensor) can push the PLE table to
the host explicitly, and `--n-cpu-moe` can keep some expert layers there.

**The honest framing.** llama.cpp is a general-purpose engine with a broad
kernel library; tenyak-engine is a bespoke engine for one model with hand-tuned
kernels and a streaming PLE path. A win for the engine is a real result; a loss
would be worth knowing too. But a single llama.cpp configuration is not a
bar — the parent should sweep `--ubatch` and `--ngl` before drawing a
conclusion, and should report llama.cpp's best configuration, not its default.

**Second, stronger deliverable available.** Because llama.cpp is an independent
implementation of the same architecture, it can serve as a *correctness*
cross-check, not just a speed bar: run both on the same 16,384-token prompt with
greedy decoding and compare the generated token ids. `docs/DESIGN.md` §6 already
lists this as the intended third cross-check. That needs the GPU, so it is the
parent's to run — `refbench.py` logs the generated text for exactly this.
