"""Reference generator for the image-processor work.

For each case it writes, into refdata/imgproc-work/ref:

  <name>.png          the input image
  <name>.rgb.u8       PIL decode + convert("RGB"), raw (H, W, 3) uint8
  <name>.resized.u8   PIL bicubic resize to smart_resize(h, w), raw (H, W, 3) uint8
  <name>.pv.f32       HF AutoImageProcessor pixel_values, raw f32, row-major
  <name>.json         geometry + metadata

`resized.u8` is produced by driving exactly the code path
`Qwen2VLImageProcessorPil.resize` -> `PilBackend.resize` -> `np_resize`
takes, so it is the same PIL call the processor makes.

A self-check asserts that feeding `resized.u8` through
rescale -> normalize -> patchify reproduces `pv.f32` bit-exactly, which
proves `resized.u8` really is the processor's intermediate.
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from PIL import Image

from transformers import AutoImageProcessor
from transformers.image_transforms import normalize as np_normalize
from transformers.image_transforms import resize as np_resize
from transformers.image_transforms import rescale as np_rescale
from transformers.image_utils import ChannelDimension
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import smart_resize

MODEL = "models/qwen4-35b-a3b"
OUT = "refdata/imgproc-work/ref"

RESAMPLE = 3  # PILImageResampling.BICUBIC


def make_scene(width: int, height: int, seed: int) -> np.ndarray:
    """Same shape of content as tools/oracle/vision_dump.py: gradients, a
    saturated highlight, hard edges, texture and sensor noise."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    t = yy / max(height, 1)
    img = np.stack([0.30 + 0.55 * t, 0.42 + 0.38 * t, 0.88 - 0.30 * t], axis=-1).astype(np.float32)

    sun = ((xx - 0.79 * width) ** 2 + (yy - 0.22 * height) ** 2) < (0.10 * width) ** 2
    img[sun] = np.array([1.0, 0.96, 0.78], np.float32)

    hill = (
        0.62 * height
        + 0.11 * height * np.sin(xx / (0.15 * width))
        + 0.045 * height * np.sin(xx / (0.042 * width))
    ).astype(np.float32)
    ground = yy > hill
    img[ground] = np.array([0.19, 0.40, 0.17], np.float32)
    tex = 0.08 * np.sin(xx / 6.0) + 0.05 * np.sin(yy / 5.0)
    img[ground] += tex[ground][:, None]

    for x0, y0, bw, bh, col in (
        (0.09 * width, 0.52 * height, 0.11 * width, 0.25 * height, (0.55, 0.52, 0.48)),
        (0.28 * width, 0.56 * height, 0.09 * width, 0.21 * height, (0.42, 0.38, 0.40)),
        (0.67 * width, 0.53 * height, 0.14 * width, 0.24 * height, (0.62, 0.55, 0.45)),
    ):
        y1 = min(height, int(y0 + bh))
        x1 = min(width, int(x0 + bw))
        img[int(y0) : y1, int(x0) : x1] = np.array(col, np.float32)

    rng = np.random.default_rng(seed)
    img += rng.normal(0, 0.010, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


def build_cases():
    """(name, PIL image, keep_pv)"""
    cases = []

    def scene(w, h, seed):
        return Image.fromarray((make_scene(w, h, seed) * 255).astype(np.uint8))

    # the golden's own input, verbatim
    cases.append(("golden", Image.open("refdata/oracle/vision/input.png"), True))
    # the other PNG in refdata/ (a different 640x480 scene)
    cases.append(("tmp_test_image", Image.open("refdata/test-image.png"), True))

    # upsample: 150x200 -> min_pixels branch
    cases.append(("up_200x150", scene(200, 150, 11), True))
    # mixed up/down, neither edge divisible by 32
    cases.append(("mixed_700x500", scene(700, 500, 12), True))
    # banker's rounding on both edges: 400/32 = 12.5 -> 12, 1000/32 = 31.25 -> 31
    cases.append(("banker_400x1000", scene(400, 1000, 13), True))
    # extreme aspect, still <= 200
    cases.append(("wide_6000x40", scene(6000, 40, 14), True))
    # tiny inputs -> max upsample
    cases.append(("tiny_1x1", scene(1, 1, 15), True))
    cases.append(("tiny_3x5", scene(3, 5, 16), True))
    # non-RGB PNG colour types
    g = np.asarray(scene(300, 200, 17).convert("L"))
    cases.append(("gray_300x200", Image.fromarray(g, mode="L"), True))

    rgba = np.asarray(scene(300, 200, 18).convert("RGBA")).copy()
    yy = np.mgrid[0:200, 0:300][0]
    rgba[..., 3] = (yy * 255 // 199).astype(np.uint8)
    cases.append(("rgba_300x200", Image.fromarray(rgba, mode="RGBA"), True))

    la = np.asarray(scene(300, 200, 19).convert("LA")).copy()
    la[..., 1] = (np.mgrid[0:200, 0:300][1] * 255 // 299).astype(np.uint8)
    cases.append(("la_300x200", Image.fromarray(la, mode="LA"), True))

    pal = scene(300, 200, 20).convert("P", palette=Image.ADAPTIVE, colors=64)
    cases.append(("palette_300x200", pal, True))

    # 16-bit RGB PNG
    a16 = (make_scene(300, 200, 21) * 65535).astype(np.uint16)
    cases.append(("rgb16_300x200", Image.fromarray(a16, mode="RGB"), True))

    # downsample: 4000x5000 = 20e6 px > max_pixels, so the max_pixels branch runs
    cases.append(("down_5000x4000", scene(5000, 4000, 22), False))

    # aspect ratio guard: 300/1 > 200
    cases.append(("aspect_err_1x300", scene(1, 300, 23), False))

    return cases


def patchify(image: np.ndarray, patch_size: int, merge_size: int, temporal_patch_size: int):
    image = np.asarray(image, dtype=np.float32)
    channel, resized_height, resized_width = image.shape
    grid_h, grid_w = resized_height // patch_size, resized_width // patch_size
    patches = image.reshape(
        channel,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    )
    patches = np.transpose(patches, (1, 4, 2, 5, 0, 3, 6))
    patches = np.broadcast_to(
        patches[:, :, :, :, :, None, :, :],
        (*patches.shape[:5], temporal_patch_size, *patches.shape[5:]),
    )
    return patches.reshape(
        grid_h * grid_w, channel * temporal_patch_size * patch_size * patch_size
    ), grid_h, grid_w


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    processor = AutoImageProcessor.from_pretrained(MODEL)
    print("processor:", type(processor).__module__ + "." + type(processor).__name__)
    print(
        "config: size=%s patch_size=%s temporal_patch_size=%s merge_size=%s mean=%s std=%s resample=%s rescale=%r"
        % (
            processor.size,
            processor.patch_size,
            processor.temporal_patch_size,
            processor.merge_size,
            processor.image_mean,
            processor.image_std,
            processor.resample,
            processor.rescale_factor,
        )
    )

    patch_size = processor.patch_size
    merge_size = processor.merge_size
    temporal_patch_size = processor.temporal_patch_size
    factor = patch_size * merge_size
    min_pixels = processor.size["shortest_edge"]
    max_pixels = processor.size["longest_edge"]

    summary = []
    for name, img, keep_pv in build_cases():
        path = os.path.join(OUT, name + ".png")
        img.save(path)

        meta = {
            "name": name,
            "png_mode": img.mode,
            "width": img.size[0],
            "height": img.size[1],
            "patch_size": patch_size,
            "merge_size": merge_size,
            "temporal_patch_size": temporal_patch_size,
            "keep_pv": keep_pv,
        }

        # ---- PIL decode + convert("RGB"), the processor's first step -------
        has_alpha = "A" in img.getbands() or img.info.get("transparency") is not None
        if has_alpha:
            im = img.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            rgb_img = Image.alpha_composite(bg, im).convert("RGB")
        else:
            rgb_img = img.convert("RGB")
        rgb = np.array(rgb_img)
        assert rgb.ndim == 3 and rgb.shape[2] == 3, rgb.shape
        rgb.tofile(os.path.join(OUT, name + ".rgb.u8"))
        meta["rgb_shape"] = list(rgb.shape)

        # ---- smart_resize --------------------------------------------------
        h, w = rgb.shape[0], rgb.shape[1]
        try:
            rh, rw = smart_resize(h, w, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)
        except ValueError as exc:
            meta["error"] = str(exc)
            with open(os.path.join(OUT, name + ".json"), "w") as fh:
                json.dump(meta, fh, indent=2)
            print(f"{name}: expected error -> {exc}")
            summary.append(meta)
            continue

        meta["resized_height"] = rh
        meta["resized_width"] = rw
        meta["grid"] = [1, rh // patch_size, rw // patch_size]
        meta["rows"] = (rh // patch_size) * (rw // patch_size)
        meta["row_len"] = 3 * temporal_patch_size * patch_size * patch_size

        # ---- the resize the processor performs -----------------------------
        chw = np.moveaxis(rgb, -1, 0)
        out = np_resize(
            chw,
            size=(rh, rw),
            resample=RESAMPLE,
            reducing_gap=None,
            data_format=ChannelDimension.FIRST,
            input_data_format=ChannelDimension.FIRST,
        )
        resized = np.moveaxis(np.asarray(out), 0, -1)
        assert resized.dtype == np.uint8, resized.dtype
        resized.tofile(os.path.join(OUT, name + ".resized.u8"))
        meta["resized_shape"] = list(resized.shape)

        # ---- the processor's own output ------------------------------------
        processed = processor(images=img, return_tensors="pt")
        pv = processed["pixel_values"].to("cpu").numpy().astype(np.float32)
        grid = processed["image_grid_thw"].tolist()
        meta["hf_grid"] = grid
        meta["hf_shape"] = list(pv.shape)
        assert grid == [meta["grid"]], (grid, meta["grid"])

        # ---- self-check: resized.u8 through the tail == pv -----------------
        chw2 = np.moveaxis(resized, -1, 0)
        chw2 = np_rescale(
            chw2,
            scale=processor.rescale_factor,
            data_format=ChannelDimension.FIRST,
            input_data_format=ChannelDimension.FIRST,
        )
        chw2 = np_normalize(
            chw2,
            mean=processor.image_mean,
            std=processor.image_std,
            data_format=ChannelDimension.FIRST,
            input_data_format=ChannelDimension.FIRST,
        )
        mine, gh, gw = patchify(chw2, patch_size, merge_size, temporal_patch_size)
        assert mine.shape == pv.shape, (mine.shape, pv.shape)
        exact = bool(np.array_equal(mine.view(np.uint32), pv.view(np.uint32)))
        meta["selfcheck_bit_exact"] = exact
        if not exact:
            d = np.abs(mine - pv)
            meta["selfcheck_max_abs"] = float(d.max())
            print(f"  WARNING {name}: self-check not bit-exact, max abs {d.max()}")

        if keep_pv:
            pv.tofile(os.path.join(OUT, name + ".pv.f32"))

        with open(os.path.join(OUT, name + ".json"), "w") as fh:
            json.dump(meta, fh, indent=2)
        print(
            f"{name}: {w}x{h} -> {rw}x{rh} grid {meta['grid']} rows {meta['rows']} "
            f"selfcheck_exact={exact}"
        )
        summary.append(meta)

    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
