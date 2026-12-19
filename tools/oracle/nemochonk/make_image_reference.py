#!/usr/bin/env python3
"""Generate the committed NemoChonk image-preprocessing and image-chat fixtures.

Runs `mistral-common==2.0.0rc1` with its OpenCV image encoder (install the
`opencv` extra, e.g. `pip install 'mistral-common[opencv]'`) against the
checkpoint's `params.json` and `tekken.json`:

    refdata/nemochonk/venv-tok/bin/python tools/oracle/nemochonk/make_image_reference.py

Writes:

* `crates/tenyak-engine/tests/fixtures/nemochonk_imgproc/` — eight small PNG
  inputs covering small, large, very wide, very tall, odd-sized, greyscale,
  palette and transparent images; each expected `pixel_values` is stored as a
  PNG of its raw little-endian `f32` bytes (width 784 = one 588-float patch
  row), plus a few tiny direct `cv2.INTER_AREA` resize cases.  The input and
  whole reference directory together are well below 300 KB.
* `crates/tenyak-tokenizer/tests/fixtures/mistral_chat_reference.json` is
  extended with `image_chats` by `make_chat_reference.py`; rerun that too.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from mistral_common.protocol.instruct.chunk import ImageChunk
from mistral_common.tokens.tokenizers.image import ImageConfig, ImageEncoder, SpecialImageIDs

ROOT = Path(__file__).resolve().parents[3]
HF = ROOT / "refdata" / "nemochonk" / "hf"
OUT = ROOT / "crates" / "tenyak-engine" / "tests" / "fixtures" / "nemochonk_imgproc"

PATCH = 14
MERGE = 2
MAX_SIDE = 1540
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
IMG, IMG_BREAK, IMG_END = 10, 12, 13


def scene_rgb(w: int, h: int, seed: int) -> np.ndarray:
    """Smooth ramps plus low-frequency blocks/stripes: varied enough to
    exercise both resize axes and the patch order, compressible enough to
    keep the committed reference small."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = xx * 255.0 / max(w - 1, 1)
    g = yy * 255.0 / max(h - 1, 1)
    b = ((xx // max(1, w // 7)) * (37 + seed * 11) + (yy // max(1, h // 5)) * 13) % 256
    bx = ((np.arange(w) // max(1, w // 5)) % 2 == 0).astype(np.float32)
    by = ((np.arange(h) // max(1, h // 3)) % 2 == 0).astype(np.float32)
    r = r + 24 * bx[None, :] - 12 * by[:, None]
    g = g - 20 * by[:, None] + 16 * bx[None, :]
    arr = np.stack([r, g, b], axis=-1)
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def raw_pv_png(pv: np.ndarray, row_floats: int) -> bytes:
    """Pack raw little-endian f32 bytes into an RGB PNG, one patch row per
    pixel row (row bytes = 588*4 = 784*3, so no padding)."""
    raw = pv.astype("<f4", copy=False).tobytes(order="C")
    width = row_floats * 4 // 3
    height = len(raw) // (width * 3)
    assert height * width * 3 == len(raw), (len(raw), width)
    rgb = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
    buf = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(buf, format="PNG", compress_level=9)
    return buf.getvalue()


def pack_patches(chw: np.ndarray) -> np.ndarray:
    c, h, w = chw.shape
    rows, cols = h // PATCH, w // PATCH
    # vLLM `pack_image_patches`: raster patches, each flattened (C, ph, pw).
    return (
        chw.reshape(c, rows, PATCH, cols, PATCH)
        .transpose(1, 3, 0, 2, 4)
        .reshape(rows * cols, c * PATCH * PATCH)
        .astype(np.float32)
    )


def build_cases():
    cases = []
    cases.append(("small_5x3", Image.fromarray(scene_rgb(5, 3, 1), "RGB")))
    cases.append(("large_1600x29", Image.fromarray(scene_rgb(1600, 29, 2), "RGB")))
    cases.append(("very_wide_120x1", Image.fromarray(scene_rgb(120, 1, 3), "RGB")))
    cases.append(("very_tall_1x120", Image.fromarray(scene_rgb(1, 120, 4), "RGB")))
    cases.append(("odd_37x23", Image.fromarray(scene_rgb(37, 23, 5), "RGB")))
    gray = np.rint(scene_rgb(25, 17, 6).astype(np.float32).mean(axis=2)).astype(np.uint8)
    cases.append(("grey_25x17", Image.fromarray(gray, "L")))
    pal = Image.fromarray(scene_rgb(20, 13, 7), "RGB").convert("P", palette=Image.ADAPTIVE, colors=32)
    cases.append(("palette_20x13", pal))
    rgb = scene_rgb(21, 17, 8)
    alpha = (np.mgrid[0:17, 0:21][1] * 255 // 20).astype(np.uint8)
    rgba = np.dstack([rgb, alpha])
    cases.append(("transparent_21x17", Image.fromarray(rgba, "RGBA")))
    return cases


def resize_cases():
    rng = np.random.default_rng(20261219)
    shapes = [
        ("fast_4x4_to_2x2", 4, 4, 2, 2),
        ("fast_12x8_to_4x4", 12, 8, 4, 4),
        ("decimate_7x5_to_3x2", 7, 5, 3, 2),
        ("decimate_13x11_to_5x4", 13, 11, 5, 4),
        ("linear_5x5_to_4x4", 5, 5, 4, 4),
        ("linear_9x7_to_11x8", 9, 7, 11, 8),
        ("linear_mixed_9x11_to_11x9", 9, 11, 11, 9),
    ]
    out = []
    for name, sw, sh, dw, dh in shapes:
        a = (rng.random((sh, sw, 3)) * 255.0).astype(np.float32)
        want = cv2.resize(a, (dw, dh), interpolation=cv2.INTER_AREA).astype(np.float32)
        out.append((name, sw, sh, dw, dh, a, want))
    return out


def main() -> int:
    params = json.loads((HF / "params.json").read_text())
    vc = params["vision_encoder"]
    assert vc["patch_size"] == PATCH
    assert vc["spatial_merge_size"] == MERGE
    assert vc["max_image_size"] == MAX_SIDE
    enc = ImageEncoder(ImageConfig(PATCH, MAX_SIDE, MERGE), SpecialImageIDs(IMG, IMG_BREAK, IMG_END))
    OUT.mkdir(parents=True, exist_ok=True)

    manifest_cases = []
    for name, pil in build_cases():
        png = OUT / f"{name}.png"
        buf = io.BytesIO()
        pil.save(buf, format="PNG", compress_level=9)
        png.write_bytes(buf.getvalue())
        im = Image.open(io.BytesIO(png.read_bytes()))
        encoded = enc(ImageChunk(image=im))
        chw = np.asarray(encoded.image, dtype=np.float32)
        pv = pack_patches(chw)
        bpng = OUT / f"{name}.pv.png"
        bpng.write_bytes(raw_pv_png(pv, 3 * PATCH * PATCH))
        c, h, w = chw.shape
        grid = [1, h // PATCH, w // PATCH]
        positions = [[r, c] for r in range(grid[1]) for c in range(grid[2])]
        manifest_cases.append(
            {
                "name": name,
                "png": png.name,
                "pv_png": bpng.name,
                "width": im.width,
                "height": im.height,
                "mode": im.mode,
                "grid": grid,
                "token_grid": [w // (PATCH * MERGE), h // (PATCH * MERGE)],
                "tokens": encoded.tokens,
                "positions": positions,
                "pv_values": int(pv.size),
            }
        )
        print(f"{name}: mode={im.mode} wh={im.width}x{im.height} grid={grid} pv={pv.size}")

    resize_meta = []
    for name, sw, sh, dw, dh, a, want in resize_cases():
        (OUT / f"{name}.in.f32").write_bytes(a.astype("<f4").tobytes(order="C"))
        (OUT / f"{name}.out.f32").write_bytes(want.astype("<f4").tobytes(order="C"))
        resize_meta.append(
            {
                "name": name,
                "width": sw,
                "height": sh,
                "new_w": dw,
                "new_h": dh,
                "input": f"{name}.in.f32",
                "expected": f"{name}.out.f32",
            }
        )

    manifest = {
        "reference": "mistral-common==2.0.0rc1 ImageEncoder + cv2.INTER_AREA",
        "meta": {
            "patch_size": PATCH,
            "spatial_merge_size": MERGE,
            "max_image_size": MAX_SIDE,
            "image_mean": list(MEAN),
            "image_std": list(STD),
            "image_token": IMG,
            "image_break_token": IMG_BREAK,
            "image_end_token": IMG_END,
            "cv2_version": cv2.__version__,
        },
        "cases": manifest_cases,
        "resize": resize_meta,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    total = sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())
    print(f"wrote {len(manifest_cases)} image cases, {len(resize_meta)} resize cases, {total} bytes total")
    if total >= 300 * 1024:
        raise SystemExit(f"fixture directory is {total} bytes, over the 300 KB budget")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
