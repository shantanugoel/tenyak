# NemoChonk reference outputs

## Tiny fixture

Run these commands from the repository root with the oracle's PyTorch and
safetensors environment. The generator writes the tiny consolidated checkpoint
and forward goldens under `refdata/nemochonk/tiny`.

```bash
tools/quiet refdata/venv-oracle/bin/python tools/oracle/nemochonk/tiny.py
tools/quiet refdata/venv-oracle/bin/python tools/oracle/nemochonk/tiny.py --check
tools/quiet refdata/venv-oracle/bin/python tools/oracle/nemochonk/load_reference.py \
    refdata/nemochonk/tiny tmp/nemo-tiny-reference
tools/gpu --exclusive target/release/storecheck refdata/nemochonk/tiny \
    --reference tmp/nemo-tiny-reference
```

The MTP-extended oracle writes to `refdata/nemochonk/tiny-mtp` (do not overwrite
`refdata/nemochonk/tiny`). Its checkpoint shard and the trunk `forward`/`decode`
goldens are byte-identical to `refdata/nemochonk/tiny`; `mtp.safetensors` holds
the drafter values: prefill over the prompt, three draft steps per decode
position, and a 1-of-3 partial-acceptance round with the cache state after
rollback and the next round.

```bash
tools/quiet refdata/venv-oracle/bin/python tools/oracle/nemochonk/tiny.py \
    --out refdata/nemochonk/tiny-mtp
sha256sum refdata/nemochonk/tiny/consolidated-00001-of-00001.safetensors \
    refdata/nemochonk/tiny-mtp/consolidated-00001-of-00001.safetensors \
    refdata/nemochonk/tiny/goldens/{fp32,served}/{forward,decode}.safetensors \
    refdata/nemochonk/tiny-mtp/goldens/{fp32,served}/{forward,decode}.safetensors
```

The CPU-only real-weight MTP check validates every `mtp_*` tensor name, shape,
dtype and scale encoding against the oracle layout and reports bytes per
format and per draft step:

```bash
tools/quiet refdata/venv-oracle/bin/python -P tools/oracle/nemochonk/real_mtp_check.py \
    --model models/nemochonk-nano-95b-a7b --tiny refdata/nemochonk/tiny-mtp
```

For the published checkpoint, the reference script reads a sample straight
from the consolidated shards. It covers each loaded tensor role, including
both expert projections and their scales, and all three BF16 stacks.
`storecheck` promotes the whole trunk before comparing the sample.

```bash
tools/quiet refdata/venv-oracle/bin/python tools/oracle/nemochonk/load_reference.py \
    models/nemochonk-nano-95b-a7b tmp/nemo-real-reference --sample
tools/gpu --exclusive --needs-gib 70 target/release/storecheck \
    models/nemochonk-nano-95b-a7b --reference tmp/nemo-real-reference --sample
target/release/memplan models/nemochonk-nano-95b-a7b --slots 4 --len 1048576
```

The plan covers trunk weights and state. Its checkpoint inventory also reports
deferred MTP and vision weights. Forward workspace sizing comes with the runner.

## Real weights

`Dockerfile` builds Mistral's vLLM fork for GB10 (`docker build -t tenyak-nemochonk-ref tools/oracle/nemochonk`).
`real/run.sh` runs it on the published checkpoint and saves tokens, logits and
the values between layers; `real/realcheck.py` feeds those values through
`tiny.py`'s math one layer at a time (`real/refmodel.py` holds the shared
real-weight model setup of the `real/` scripts):

```bash
refdata/venv-oracle/bin/python tools/oracle/nemochonk/real/realcheck.py \
    tools/oracle/nemochonk/tiny.py models/nemochonk-nano-95b-a7b refdata/nemochonk/real
```

The fork is not repeatable: two greedy runs of the same prompt part after 7 to
35 tokens on three of four prompts, and their first logits differ by 3 to 14%
(relative L2). Compare layers and likelihoods with it, not token sequences.

## Image input references

The image processor fixtures are generated with the tokenizer venv and
`mistral-common==2.0.0rc1` plus its OpenCV extra (the image encoder calls
`cv2.resize(..., INTER_AREA)`):

```bash
refdata/nemochonk/venv-tok/bin/pip install 'mistral-common[opencv]'
refdata/nemochonk/venv-tok/bin/python tools/oracle/nemochonk/make_image_reference.py
refdata/nemochonk/venv-tok/bin/python tools/oracle/nemochonk/make_chat_reference.py
```

`make_image_reference.py` writes the committed
`crates/tenyak-engine/tests/fixtures/nemochonk_imgproc/` (eight input images,
their `pixel_values` packed as raw-f32 PNGs, and tiny direct resizer cases;
about 100 KB). `make_chat_reference.py` adds the five image chats to
`crates/tenyak-tokenizer/tests/fixtures/mistral_chat_reference.json`.
`imgproccheck` checks the image fixture with `--nemochonk <dir>`, and the
tokenizer `crosscheck` checks the image chats and the row-wise placeholder
expansion.

## Vision encoder reference

`vision.py` writes a tiny random BF16 vision encoder (published tensor names
and structure) with `fp32`/`served` goldens to
`refdata/nemochonk/tiny-vision`, and runs the published 276 vision/projector
tensors (loaded from shard 3 only) on three committed preprocessing-fixture
images plus a deterministic synthetic 640x480 photo (`photo_640x480`, 46x36
patches / 414 merged tokens) into `refdata/nemochonk/real-vision`:

```bash
tools/quiet refdata/venv-oracle/bin/python -P tools/oracle/nemochonk/vision.py \
    --out refdata/nemochonk/tiny-vision
tools/quiet refdata/venv-oracle/bin/python -P tools/oracle/nemochonk/vision.py --real \
    --model models/nemochonk-nano-95b-a7b \
    --fixtures crates/tenyak-engine/tests/fixtures/nemochonk_imgproc \
    --images small_5x3,odd_37x23,very_wide_120x1,photo_640x480 \
    --out refdata/nemochonk/real-vision
```

The tiny vision fixture has no trunk, and the tiny MTP fixture has no vision
tensors. `make_tiny_vision_mtp.py` combines them into
`refdata/nemochonk/tiny-vision-mtp` for the server and prefix-cache checks: the
693 trunk+MTP tensors from `tiny-mtp`, the 24 vision/projector tensors from
`tiny-vision`, vision parameters from `tiny-vision`, and the two vocab-sized
weights (`tok_embeddings.weight`, `output.weight`) padded from 256 to 294 rows
so the vocabulary can hold the 38 special tokens plus all 256 Tekken byte
tokens (the BPE loader requires every byte). Its synthetic `tekken.json` keeps
the real special-token ranks (`</s>` 2, `[IMG]` 10, `[IMG_BREAK]` 12,
`[IMG_END]` 13) and single-byte mergeable tokens for ASCII text.

```bash
tools/quiet refdata/venv-oracle/bin/python -P tools/oracle/nemochonk/make_tiny_vision_mtp.py \
    --out refdata/nemochonk/tiny-vision-mtp
```

`vision_refcheck.py` lifts the Pixtral classes from
`refdata/nemochonk/reference/vllm/model_executor/models/pixtral.py` and runs
them on the CPU with the same checkpoint weights and golden input patches,
printing per-tensor max abs / relative L2 / exact differences:

```bash
tools/quiet refdata/venv-oracle/bin/python -P tools/oracle/nemochonk/vision_refcheck.py \
    --model models/nemochonk-nano-95b-a7b \
    --golden refdata/nemochonk/real-vision
```
