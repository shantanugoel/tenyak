"""Video + text reference from upstream `Qwen4MoeForConditionalGeneration`.

The video counterpart of `mm_dump.py`.  The pixels and the prompt text come
from `tools/oracle/video/refgen.py` (transformers' `Qwen3VLVideoProcessor` and
the checkpoint's own `replace_video_token`), recorded under
`refdata/video/ref/<case>.*`; this runs the model on them, the way HF does it
(`pixel_values_videos`, `video_grid_thw`, `mm_token_type_ids` = 2 on video
tokens, M-RoPE from `get_rope_index`), and saves what `mmcheck --video`
compares the engine against, in the same layout as `mm_dump.py`.

```bash
./target/release/tenyak-tokenize chat --model-dir models/qwen4-35b-a3b \\
    --chat refdata/mm/video-chat.json --ids-only > refdata/mm/video-chat.ids
tools/gpu refdata/venv-oracle/bin/python -m tools.oracle.mm_video_dump \\
    --case refdata/video/ref/testsrc2-default --ids refdata/mm/video-chat.ids --out refdata/mm/video-ref
```

The single `<|video_pad|>` the chat template renders (inside its
`<|vision_start|>`/`<|vision_end|>`) is replaced by the replacement text,
tokenized with special tokens allowed (`tenyak-tokenize encode`, whose ids
`videoproccheck` already ties to the same text), as the checkpoint's processor
does in token space.
"""

import argparse
import json
import os
import subprocess
import time

import numpy as np
import torch
from safetensors.torch import save_file

from tools.oracle.dump import load_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen4-35b-a3b")
    ap.add_argument("--case", required=True, help="refdata/video/ref/<case> (without extension)")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--last", type=int, default=8)
    ap.add_argument("--gen", type=int, default=48)
    ap.add_argument("--tokenize", default="./target/release/tenyak-tokenize")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.model, "config.json")))
    video_token = cfg["video_token_id"]
    meta = json.load(open(args.case + ".json"))
    pv = torch.from_numpy(np.fromfile(args.case + ".pv.f32", dtype="<f4").reshape(meta["pv_shape"]))
    grid = torch.tensor([meta["grid"]], dtype=torch.long)

    repl = subprocess.run([args.tokenize, "encode", "--model-dir", args.model, "--ids-only", meta["replacement"]],
                          check=True, capture_output=True, text=True).stdout.split()
    repl = [int(x) for x in repl]
    n = int(grid[0, 1:].prod()) // 4 * int(grid[0, 0])
    assert repl.count(video_token) == n, (repl.count(video_token), n)

    ids = [int(x) for x in open(args.ids).read().split()]
    assert ids.count(video_token) == 1, "the prompt must hold one video placeholder"
    i = ids.index(video_token)
    ids = ids[:i] + repl + ids[i + 1:]
    input_ids = torch.tensor([ids], dtype=torch.long)
    mm = (input_ids == video_token).int() * 2
    print(f"[mm-video] {meta['case']}: pixel_values_videos {tuple(pv.shape)}, grid {grid.tolist()}, "
          f"{n} video tokens, prompt {len(ids)} tokens")

    t0 = time.time()
    model = load_model(args.model)
    print(f"[mm-video] loaded in {time.time() - t0:.1f}s", flush=True)
    dev = next(model.parameters()).device
    input_ids, mm, g = input_ids.to(dev), mm.to(dev), grid.to(dev)
    pvd = pv.to(dev)

    with torch.no_grad():
        pos, _ = model.model.get_rope_index(input_ids, mm_token_type_ids=mm, video_grid_thw=g)
        model.model.rope_deltas = None
        out = model(input_ids=input_ids, pixel_values_videos=pvd, video_grid_thw=g, mm_token_type_ids=mm,
                    use_cache=False)
        logits = out.logits[0].float()
        prompt_argmax = logits.argmax(-1).cpu()
        last_logits = logits[-args.last:].cpu().contiguous()
        del out, logits
        model.model.rope_deltas = None
        t0 = time.time()
        gen = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=args.gen,
            do_sample=False,
            pixel_values_videos=pvd,
            video_grid_thw=g,
            mm_token_type_ids=mm,
        )[0, input_ids.shape[1]:].cpu()
        print(f"[mm-video] generated {gen.numel()} tokens in {time.time() - t0:.1f}s: {gen.tolist()}")

    os.makedirs(args.out, exist_ok=True)
    save_file(
        {
            "input_ids": input_ids[0].cpu().contiguous(),
            "pixel_values": pv.float().contiguous(),
            "grid_thw": grid[0].contiguous(),
            "video": torch.ones(1, dtype=torch.long),
            "position_ids": pos[:, 0].cpu().contiguous().long(),
            "last_logits": last_logits,
            "prompt_argmax": prompt_argmax.contiguous(),
            "gen": gen.contiguous(),
        },
        os.path.join(args.out, "mm.safetensors"),
    )
    print(f"[mm-video] wrote {args.out}/mm.safetensors")


if __name__ == "__main__":
    main()
