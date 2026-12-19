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
`tiny.py`'s math one layer at a time:

```bash
refdata/venv-oracle/bin/python tools/oracle/nemochonk/real/realcheck.py \
    tools/oracle/nemochonk/tiny.py models/nemochonk-nano-95b-a7b refdata/nemochonk/real
```

The fork is not repeatable: two greedy runs of the same prompt part after 7 to
35 tokens on three of four prompts, and their first logits differ by 3 to 14%
(relative L2). Compare layers and likelihoods with it, not token sequences.
