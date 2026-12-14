"""Reference data for the Inkling2 image processor (`imageproc_inkling2.rs`).

Run once, with the video venv (it is the one with `torchvision`, which
`AutoImageProcessor` needs to resolve `Inkling2ImageProcessor`; nothing here
touches the GPU):

    refdata/venv-video/bin/python tools/oracle/imageproc/inkling2_refgen.py

Writes into `refdata/imgproc-work/inkling2/` (gitignored, ~7.4 MiB):

| file | what |
|---|---|
| `inkling_synthetic_rgba.png` | the 103x67 RGBA input (alpha included) the padding control is built from |
| `<case>.pv.f32` | `Inkling2ImageProcessor` `pixel_values`, raw little-endian f32, row-major |

The inputs are the checkpoint (`models/inkling-2-mini`) and four images
(`refdata/test-image.png`, `refdata/jpeg/orient6.jpg`, `refdata/jpeg/orient3.jpg`,
`refdata/jpeg/s640x480_420_q75.jpg`); a missing one fails the run.  Every output
is checked against the SHA-256 recorded below before it is installed, a file
already there and identical is left alone, and one that differs is never
overwritten: these are the goldens the `--lib` test compares bit for bit, so a
silently different transformers / Pillow build must be investigated, not
written over.
"""

from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from transformers import AutoImageProcessor

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "models" / "inkling-2-mini"
OUT = ROOT / "refdata" / "imgproc-work" / "inkling2"
SYNTHETIC = "inkling_synthetic_rgba.png"

# case -> (input image, the grid_thw imageproc_inkling2.rs asserts)
CASES = [
    ("test_image_png", ROOT / "refdata" / "test-image.png", [1, 12, 16]),
    ("synthetic_rgba_103x67", None, [1, 2, 3]),  # SYNTHETIC, written below
    ("jpeg_orient6", ROOT / "refdata" / "jpeg" / "orient6.jpg", [1, 3, 2]),
    ("jpeg_orient3", ROOT / "refdata" / "jpeg" / "orient3.jpg", [1, 2, 3]),
    ("jpeg_640x480", ROOT / "refdata" / "jpeg" / "s640x480_420_q75.jpg", [1, 12, 16]),
]

# The oracle these goldens were first recorded from; a rebuild that does not
# reproduce them is not the same reference.
SHA256 = {
    "inkling_synthetic_rgba.png":
        "0aa293af33a7d3d5dedf8f2ba42237e7929cc882b3f3f376438c9da95101d73e",
    "test_image_png.pv.f32":
        "57f5573cee8c4e8bc0ccee8dbf88a3d786b3033ede638e6b912a2d6ce36d4aa3",
    "synthetic_rgba_103x67.pv.f32":
        "d5dffab8c44c91e234e643ffabf14a410e61be64d77f7f72454b733f77d57b69",
    "jpeg_orient6.pv.f32":
        "a797b63bd9694bb608784a1674649f0948d47d5252c8f7cfc8c4313338e73df0",
    "jpeg_orient3.pv.f32":
        "8e2e238311f15247e3b65318dd8cca4b6adfcc0294dfc06ea0e34621a4d31db0",
    "jpeg_640x480.pv.f32":
        "e7149b5c164f4dc52b8cd026066b5363ebd22df9d3af0a40a854cf1e88142bb8",
}


def require(path: Path) -> Path:
    if not path.is_file():
        raise SystemExit(f"missing input {path}")
    return path


def synthetic_rgba_png() -> bytes:
    """The 103x67 RGBA image of `imageproc_inkling2.rs`'s patch-layout test:
    4 alpha values, so the checkerboard composite and the right/bottom padding
    both take part."""
    w, h = 103, 67
    alphas = [0, 127, 200, 255]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            rgba[y, x, 0] = (x * 7 + y * 3) % 256
            rgba[y, x, 1] = (x * 11 + y * 5) % 256
            rgba[y, x, 2] = (x * 13 + y * 17) % 256
            rgba[y, x, 3] = alphas[(y * w + x) % 4]
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG")
    return buf.getvalue()


def install(name: str, data: bytes) -> Path:
    """Check `data` against the recorded oracle, then write it as OUT/name."""
    got = hashlib.sha256(data).hexdigest()
    want = SHA256[name]
    if got != want:
        raise SystemExit(f"{name}: sha256 {got}, the recorded oracle is {want}: "
                         "this transformers / Pillow build does not reproduce it")
    path = OUT / name
    if path.exists():
        if path.read_bytes() == data:
            print(f"{name}: unchanged")
            return path
        raise SystemExit(f"{path} differs from the generated reference and is never overwritten; "
                         "delete it to re-provision")
    path.write_bytes(data)
    print(f"{name}: written ({len(data)} bytes)")
    return path


def main() -> int:
    if not MODEL.is_dir():
        raise SystemExit(f"missing checkpoint {MODEL}")
    OUT.mkdir(parents=True, exist_ok=True)

    synth = install(SYNTHETIC, synthetic_rgba_png())
    proc = AutoImageProcessor.from_pretrained(str(MODEL), local_files_only=True)

    for name, image, want_grid in CASES:
        path = synth if image is None else require(image)
        # the processor sees the image as opened, alpha included
        pil = ImageOps.exif_transpose(Image.open(path))
        out = proc(images=pil, return_tensors="pt")
        pv = out["pixel_values"].contiguous().cpu().numpy().astype("<f4")
        grid = [int(x) for x in out["image_grid_thw"][0].tolist()]
        want_elems = want_grid[1] * want_grid[2] * 40 * 40 * 3
        if grid != want_grid or pv.size != want_elems:
            raise SystemExit(f"{name}: grid {grid} / {pv.size} elements, "
                             f"expected {want_grid} / {want_elems}")
        install(f"{name}.pv.f32", pv.tobytes(order="C"))
        print(f"{name}: mode={pil.mode} wh={pil.width}x{pil.height} grid={grid} elems={pv.size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
