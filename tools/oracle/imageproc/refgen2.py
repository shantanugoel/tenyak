"""Second reference pass: exotic PNG variants (bit depths, colour types, tRNS,
Adam7, all five scanline filters) that Pillow's own writer cannot produce.

Writes the same file set as refgen.py into refdata/imgproc-work/ref.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pngwrite import samples_per_pixel, write_png  # noqa: E402
from refgen import OUT, make_scene, patchify  # noqa: E402

from transformers import AutoImageProcessor  # noqa: E402
from transformers.image_transforms import normalize as np_normalize  # noqa: E402
from transformers.image_transforms import resize as np_resize  # noqa: E402
from transformers.image_transforms import rescale as np_rescale  # noqa: E402
from transformers.image_utils import ChannelDimension  # noqa: E402
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import smart_resize  # noqa: E402

W, H = 300, 200
RESAMPLE = 3


def scene_u8(w, h, seed):
    return (make_scene(w, h, seed) * 255).astype(np.uint8)


def build_cases():
    """(name, kwargs-for-write_png, keep_pv)"""
    cases = []
    s = scene_u8(W, H, 31)

    def rgb_rows(a):
        return [list(map(int, a[y].reshape(-1))) for y in range(a.shape[0])]

    # ---- control: hand-written 8-bit RGB, all five filters ----------------
    cases.append(("e_rgb8_filters", dict(width=W, height=H, bit_depth=8, color_type=2,
                                         rows=rgb_rows(s), filters=[0, 1, 2, 3, 4]), True))
    # ---- 8-bit RGB, stored blocks / fixed huffman --------------------------
    cases.append(("e_rgb8_lvl0", dict(width=W, height=H, bit_depth=8, color_type=2,
                                      rows=rgb_rows(s), compress_level=0), True))

    # ---- grayscale at every bit depth -------------------------------------
    g = np.asarray(Image.fromarray(s).convert("L"))
    for bd in (1, 2, 4, 8):
        maxv = (1 << bd) - 1
        q = (g.astype(np.float64) * maxv / 255.0).round().astype(np.int64)
        cases.append((f"e_gray{bd}", dict(width=W, height=H, bit_depth=bd, color_type=0,
                                          rows=[list(map(int, q[y])) for y in range(H)]), True))
    g16 = (g.astype(np.uint32) * 257).astype(np.int64)  # 0..65535
    cases.append(("e_gray16", dict(width=W, height=H, bit_depth=16, color_type=0,
                                   rows=[list(map(int, g16[y])) for y in range(H)]), True))
    # 16-bit gray whose values mostly exceed 255 -> PIL's I->RGB clamp
    g16big = (g.astype(np.uint32) * 257 + 0).astype(np.int64)
    cases.append(("e_gray16_big", dict(width=W, height=H, bit_depth=16, color_type=0,
                                       rows=[list(map(int, (g16big[y] | 0x0100))) for y in range(H)]), True))

    # ---- grayscale + alpha ------------------------------------------------
    a8 = np.repeat(np.arange(H)[:, None] * 255 // max(H - 1, 1), W, axis=1).astype(np.int64)
    cases.append(("e_la8", dict(width=W, height=H, bit_depth=8, color_type=4,
                                rows=[list(map(int, np.stack([g[y], a8[y]], axis=1).reshape(-1)))
                                      for y in range(H)]), True))
    # ---- palette at every bit depth ---------------------------------------
    pal_img = Image.fromarray(s).convert("P", palette=Image.ADAPTIVE, colors=256)
    pal = bytes(pal_img.getpalette()[: 256 * 3])
    idx = np.asarray(pal_img).astype(np.int64)
    for bd in (1, 2, 4, 8):
        n = 1 << bd
        sub_idx = idx % n
        sub_pal = bytearray(pal[: n * 3])
        while len(sub_pal) < n * 3:
            sub_pal.append(0)
        cases.append((f"e_pal{bd}", dict(width=W, height=H, bit_depth=bd, color_type=3,
                                         rows=[list(map(int, sub_idx[y])) for y in range(H)],
                                         palette=bytes(sub_pal)), True))

    # palette + tRNS as a byte string (one alpha per entry)
    trns_bytes = bytes([(i * 7) % 256 for i in range(256)])
    cases.append(("e_pal8_trns_bytes", dict(width=W, height=H, bit_depth=8, color_type=3,
                                            rows=[list(map(int, idx[y])) for y in range(H)],
                                            palette=pal, trns=trns_bytes), True))
    # palette + tRNS that is "simple" (all 0xFF but one 0x00)
    simple = bytearray(b"\xff" * 256)
    simple[0] = 0
    cases.append(("e_pal8_trns_simple", dict(width=W, height=H, bit_depth=8, color_type=3,
                                             rows=[list(map(int, idx[y])) for y in range(H)],
                                             palette=pal, trns=bytes(simple)), True))
    # palette + tRNS shorter than the palette
    cases.append(("e_pal8_trns_short", dict(width=W, height=H, bit_depth=8, color_type=3,
                                            rows=[list(map(int, idx[y])) for y in range(H)],
                                            palette=pal, trns=bytes([0, 128, 255])), True))

    # ---- tRNS on grayscale / RGB ------------------------------------------
    cases.append(("e_gray8_trns", dict(width=W, height=H, bit_depth=8, color_type=0,
                                       rows=[list(map(int, g[y])) for y in range(H)],
                                       trns=bytes([0, 128])), True))
    cases.append(("e_gray4_trns", dict(width=W, height=H, bit_depth=4, color_type=0,
                                       rows=[list(map(int, ((g[y].astype(np.float64) * 15 / 255).round().astype(np.int64))))
                                             for y in range(H)],
                                       trns=bytes([0, 8])), True))
    cases.append(("e_gray1_trns", dict(width=W, height=H, bit_depth=1, color_type=0,
                                       rows=[list(map(int, (g[y] > 127).astype(np.int64))) for y in range(H)],
                                       trns=bytes([0, 0])), True))
    cases.append(("e_gray16_trns", dict(width=W, height=H, bit_depth=16, color_type=0,
                                        rows=[list(map(int, g16[y])) for y in range(H)],
                                        trns=bytes([0x10, 0x00])), True))
    trns_rgb = bytes([0, int(s[0, 0, 0]), 0, int(s[0, 0, 1]), 0, int(s[0, 0, 2])])
    cases.append(("e_rgb8_trns", dict(width=W, height=H, bit_depth=8, color_type=2,
                                      rows=rgb_rows(s), trns=trns_rgb), True))

    # ---- 16-bit truecolour / truecolour+alpha ------------------------------
    s16 = (make_scene(W, H, 32) * 65535).round().astype(np.int64)
    cases.append(("e_rgb16", dict(width=W, height=H, bit_depth=16, color_type=2,
                                  rows=rgb_rows(s16)), True))
    rgba16 = np.concatenate([s16, (a8[:, :, None] * 257).astype(np.int64)], axis=2)
    cases.append(("e_rgba16", dict(width=W, height=H, bit_depth=16, color_type=6,
                                   rows=rgb_rows(rgba16)), True))
    la16 = np.stack([g16, (a8.astype(np.int64) * 257)], axis=2)
    cases.append(("e_la16", dict(width=W, height=H, bit_depth=16, color_type=4,
                                 rows=rgb_rows(la16)), True))

    # ---- Adam7 ------------------------------------------------------------
    cases.append(("e_adam7_rgb8", dict(width=W, height=H, bit_depth=8, color_type=2,
                                       rows=rgb_rows(s), interlace=1,
                                       filters=[0, 1, 2, 3, 4]), True))
    rgba8 = np.concatenate([s, a8[:, :, None].astype(np.int64)], axis=2)
    cases.append(("e_adam7_rgba8", dict(width=W, height=H, bit_depth=8, color_type=6,
                                        rows=rgb_rows(rgba8), interlace=1), True))
    cases.append(("e_adam7_gray8", dict(width=W, height=H, bit_depth=8, color_type=0,
                                        rows=[list(map(int, g[y])) for y in range(H)],
                                        interlace=1), True))
    cases.append(("e_adam7_pal8", dict(width=W, height=H, bit_depth=8, color_type=3,
                                       rows=[list(map(int, idx[y])) for y in range(H)],
                                       palette=pal, interlace=1), True))

    return cases


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    processor = AutoImageProcessor.from_pretrained("models/qwen4-35b-a3b")
    patch_size = processor.patch_size
    merge_size = processor.merge_size
    temporal_patch_size = processor.temporal_patch_size
    factor = patch_size * merge_size
    min_pixels = processor.size["shortest_edge"]
    max_pixels = processor.size["longest_edge"]

    for name, kw, keep_pv in build_cases():
        kw = {k: v for k, v in kw.items() if v is not None and k != "color_type_override"}
        path = os.path.join(OUT, name + ".png")
        try:
            write_png(path, **kw)
        except Exception as exc:  # noqa: BLE001
            print(f"{name}: encoder failed: {exc}")
            continue

        meta = {
            "name": name,
            "width": kw["width"],
            "height": kw["height"],
            "bit_depth": kw["bit_depth"],
            "color_type": kw["color_type"],
            "interlace": kw.get("interlace", 0),
            "patch_size": patch_size,
            "merge_size": merge_size,
            "temporal_patch_size": temporal_patch_size,
            "keep_pv": keep_pv,
        }

        try:
            img = Image.open(path)
            img.load()
        except Exception as exc:  # noqa: BLE001
            meta["pil_open_error"] = str(exc)
            with open(os.path.join(OUT, name + ".json"), "w") as fh:
                json.dump(meta, fh, indent=2)
            print(f"{name}: PIL cannot open -> {exc}")
            continue

        meta["pil_mode"] = img.mode
        meta["pil_bands"] = list(img.getbands())
        meta["pil_has_transparency"] = "transparency" in img.info

        has_alpha = "A" in img.getbands() or img.info.get("transparency") is not None
        if has_alpha:
            im = img.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            rgb_img = Image.alpha_composite(bg, im).convert("RGB")
        else:
            rgb_img = img.convert("RGB")
        rgb = np.array(rgb_img)
        rgb.tofile(os.path.join(OUT, name + ".rgb.u8"))
        meta["rgb_shape"] = list(rgb.shape)

        h, w = rgb.shape[0], rgb.shape[1]
        rh, rw = smart_resize(h, w, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)
        meta["resized_height"] = rh
        meta["resized_width"] = rw
        meta["grid"] = [1, rh // patch_size, rw // patch_size]
        meta["rows"] = (rh // patch_size) * (rw // patch_size)
        meta["row_len"] = 3 * temporal_patch_size * patch_size * patch_size

        chw = np.moveaxis(rgb, -1, 0)
        out = np_resize(
            chw, size=(rh, rw), resample=RESAMPLE, reducing_gap=None,
            data_format=ChannelDimension.FIRST, input_data_format=ChannelDimension.FIRST,
        )
        resized = np.moveaxis(np.asarray(out), 0, -1)
        resized.tofile(os.path.join(OUT, name + ".resized.u8"))
        meta["resized_shape"] = list(resized.shape)

        try:
            processed = processor(images=img, return_tensors="pt")
            pv = processed["pixel_values"].to("cpu").numpy().astype(np.float32)
            meta["hf_grid"] = processed["image_grid_thw"].tolist()
            meta["hf_shape"] = list(pv.shape)
            assert meta["hf_grid"] == [meta["grid"]], (meta["hf_grid"], meta["grid"])

            chw2 = np.moveaxis(resized, -1, 0)
            chw2 = np_rescale(chw2, scale=processor.rescale_factor,
                              data_format=ChannelDimension.FIRST,
                              input_data_format=ChannelDimension.FIRST)
            chw2 = np_normalize(chw2, mean=processor.image_mean, std=processor.image_std,
                                data_format=ChannelDimension.FIRST,
                                input_data_format=ChannelDimension.FIRST)
            mine, _, _ = patchify(chw2, patch_size, merge_size, temporal_patch_size)
            exact = bool(np.array_equal(mine.view(np.uint32), pv.view(np.uint32)))
            meta["selfcheck_bit_exact"] = exact
            if not exact:
                meta["selfcheck_max_abs"] = float(np.abs(mine - pv).max())
            if keep_pv:
                pv.tofile(os.path.join(OUT, name + ".pv.f32"))
        except Exception as exc:  # noqa: BLE001
            meta["processor_error"] = f"{type(exc).__name__}: {exc}"
            print(f"{name}: processor raised -> {type(exc).__name__}: {exc}")

        with open(os.path.join(OUT, name + ".json"), "w") as fh:
            json.dump(meta, fh, indent=2)
        print(
            f"{name}: mode={img.mode} bd={kw['bit_depth']} ct={kw['color_type']} "
            f"il={kw.get('interlace',0)} trns={meta['pil_has_transparency']} "
            f"-> {rw}x{rh} grid {meta['grid']} selfcheck={meta.get('selfcheck_bit_exact')}"
        )


if __name__ == "__main__":
    main()
