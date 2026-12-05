"""Image + text reference from upstream `Qwen4MoeForConditionalGeneration`.

Runs the real checkpoint on one image and a chat prompt, the way HF does it
(processor `pixel_values`, `mm_token_type_ids`, M-RoPE `get_rope_index`), and
saves what `mmcheck` compares the engine against:

* ``input_ids``      the prompt with the image placeholder expanded
* ``pixel_values``   ``AutoImageProcessor`` output, ``grid_thw`` its grid
* ``position_ids``   ``[3, T]`` M-RoPE positions (T/H/W) from ``get_rope_index``
* ``last_logits``    fp32 logits of the last ``--last`` prompt rows
* ``prompt_argmax``  argmax of every prompt row
* ``gen``            ``--gen`` greedy tokens after the prompt

```bash
./target/release/tenyak-tokenize chat --model-dir models/qwen4-35b-a3b \\
    --chat refdata/mm/chat.json --ids-only > refdata/mm/chat.ids
refdata/venv-oracle/bin/python -m tools.oracle.mm_dump --image refdata/test-image.png \\
    --ids refdata/mm/chat.ids --out refdata/mm/ref
```

``--ids`` is the chat-templated prompt with a single ``<|image_pad|>``, as the
server renders it; it is expanded to one placeholder per merged token here.
"""

import argparse
import json
import os
import time

import torch
from safetensors.torch import save_file

from tools.oracle.dump import load_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen4-35b-a3b")
    ap.add_argument("--image", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--last", type=int, default=8)
    ap.add_argument("--gen", type=int, default=48)
    ap.add_argument("--text-only", action="store_true",
                    help="drop the image (and its vision_start/end) from the prompt: a control run")
    args = ap.parse_args()

    from PIL import Image
    from transformers import AutoImageProcessor

    cfg = json.load(open(os.path.join(args.model, "config.json")))
    image_token = cfg["image_token_id"]
    merge = cfg["vision_config"]["spatial_merge_size"]

    proc = AutoImageProcessor.from_pretrained(args.model)
    image = Image.open(args.image)
    px = proc(images=image, return_tensors="pt")
    pixel_values, grid = px["pixel_values"], px["image_grid_thw"]
    n = int(grid[0].prod()) // (merge * merge)
    print(f"[mm] {type(proc).__name__}: pixel_values {tuple(pixel_values.shape)}, grid {grid.tolist()}, {n} tokens")

    ids = [int(x) for x in open(args.ids).read().split()]
    assert ids.count(image_token) == 1, "the prompt must hold one image placeholder"
    i = ids.index(image_token)
    if args.text_only:
        ids = ids[:i - 1] + ids[i + 2:]
    else:
        ids = ids[:i] + [image_token] * n + ids[i + 1:]
    input_ids = torch.tensor([ids], dtype=torch.long)
    mm = (input_ids == image_token).int()
    print(f"[mm] prompt {len(ids)} tokens")

    t0 = time.time()
    model = load_model(args.model)
    print(f"[mm] loaded in {time.time() - t0:.1f}s", flush=True)
    dev = next(model.parameters()).device
    input_ids, mm = input_ids.to(dev), mm.to(dev)
    pv, g = pixel_values.to(dev), grid.to(dev)

    with torch.no_grad():
        if args.text_only:
            pv = g = mm = None
            pos = torch.arange(input_ids.shape[1], device=dev).view(1, 1, -1).expand(3, 1, -1)
            pixel_values = torch.zeros(0)
            grid = torch.zeros(1, 3, dtype=torch.long)
        else:
            pos, _ = model.model.get_rope_index(input_ids, mm_token_type_ids=mm, image_grid_thw=g)
        model.model.rope_deltas = None
        out = model(input_ids=input_ids, pixel_values=pv, image_grid_thw=g, mm_token_type_ids=mm, use_cache=False)
        logits = out.logits[0].float()
        prompt_argmax = logits.argmax(-1).cpu()
        last_logits = logits[-args.last:].cpu().contiguous()
        del out, logits
        model.model.rope_deltas = None
        t0 = time.time()
        extra = {} if args.text_only else {"pixel_values": pv, "image_grid_thw": g, "mm_token_type_ids": mm}
        gen = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=args.gen,
            do_sample=False,
            **extra,
        )[0, input_ids.shape[1]:].cpu()
        print(f"[mm] generated {gen.numel()} tokens in {time.time() - t0:.1f}s: {gen.tolist()}")

    os.makedirs(args.out, exist_ok=True)
    save_file(
        {
            "input_ids": input_ids[0].cpu().contiguous(),
            "pixel_values": pixel_values.float().contiguous(),
            "grid_thw": grid.contiguous(),
            "position_ids": pos[:, 0].cpu().contiguous().long(),
            "last_logits": last_logits,
            "prompt_argmax": prompt_argmax.contiguous(),
            "gen": gen.contiguous(),
        },
        os.path.join(args.out, "mm.safetensors"),
    )
    print(f"[mm] wrote {args.out}/mm.safetensors")


if __name__ == "__main__":
    main()
