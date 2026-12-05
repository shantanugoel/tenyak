"""Python model of PIL's 8-bit bicubic resize (`ImagingResampleInner`),
plus the rescale / normalise / patchify tail, checked against the references.
"""

from __future__ import annotations

import glob
import json
import math
import os
import struct
import sys

import numpy as np

PRECISION_BITS = 32 - 8 - 2
HALF = 1 << (PRECISION_BITS - 1)


def bicubic_filter(x: float) -> float:
    a = -0.5
    if x < 0.0:
        x = -x
    if x < 1.0:
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1
    if x < 2.0:
        return (((x - 5) * x + 8) * x - 4) * a
    return 0.0


def precompute_coeffs(in_size: int, out_size: int):
    in0 = 0.0
    in1 = float(np.float32(in_size))  # C `float` parameter
    scale = (in1 - in0) / out_size
    filterscale = scale
    if filterscale < 1.0:
        filterscale = 1.0
    support = 2.0 * filterscale
    ksize = int(math.ceil(support)) * 2 + 1
    kk = [0.0] * (out_size * ksize)
    bounds = [0] * (out_size * 2)
    for xx in range(out_size):
        center = in0 + (xx + 0.5) * scale
        ww = 0.0
        ss = 1.0 / filterscale
        xmin = int(center - support + 0.5)
        if xmin < 0:
            xmin = 0
        xmax = int(center + support + 0.5)
        if xmax > in_size:
            xmax = in_size
        xmax -= xmin
        base = xx * ksize
        for x in range(xmax):
            w = bicubic_filter(((x + xmin) - center + 0.5) * ss)
            kk[base + x] = w
            ww += w
        if ww != 0.0:
            for x in range(xmax):
                kk[base + x] /= ww
        bounds[xx * 2] = xmin
        bounds[xx * 2 + 1] = xmax
    return ksize, bounds, kk


def quantise(out_size: int, ksize: int, prekk):
    out = [0] * (out_size * ksize)
    for x in range(out_size * ksize):
        v = prekk[x]
        if v < 0:
            out[x] = int(-0.5 + v * (1 << PRECISION_BITS))
        else:
            out[x] = int(0.5 + v * (1 << PRECISION_BITS))
    return out


def clip8(v: int) -> int:
    j = v >> PRECISION_BITS
    if j < 0:
        return 0
    if j > 255:
        return 255
    return j


def i32(x: int) -> int:
    """Wrap to signed 32-bit, like C `int`."""
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x & 0x80000000 else x


def resize_rgb(src: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    """src is (H, W, 3) uint8."""
    h, w = src.shape[0], src.shape[1]
    need_h = new_w != w
    need_v = new_h != h

    ksh, bh, kkh = precompute_coeffs(w, new_w)
    ksv, bv, kkv = precompute_coeffs(h, new_h)

    cur = src
    if need_h:
        ybox_first = bv[0]
        ybox_last = bv[(new_h - 1) * 2] + bv[(new_h - 1) * 2 + 1]
        for i in range(new_h):
            bv[i * 2] -= ybox_first
        temp_h = ybox_last - ybox_first
        q = quantise(new_w, ksh, kkh)
        temp = np.zeros((temp_h, new_w, 3), dtype=np.uint8)
        for yy in range(temp_h):
            row = cur[yy + ybox_first]
            for xx in range(new_w):
                xmin = bh[xx * 2]
                xmax = bh[xx * 2 + 1]
                ss = [HALF, HALF, HALF]
                for x in range(xmax):
                    k = q[xx * ksh + x]
                    px = row[x + xmin]
                    for c in range(3):
                        ss[c] = i32(ss[c] + int(px[c]) * k)
                for c in range(3):
                    temp[yy, xx, c] = clip8(ss[c])
        cur = temp

    if need_v:
        q = quantise(new_h, ksv, kkv)
        out = np.zeros((new_h, new_w, 3), dtype=np.uint8)
        for yy in range(new_h):
            ymin = bv[yy * 2]
            ymax = bv[yy * 2 + 1]
            for xx in range(new_w):
                ss = [HALF, HALF, HALF]
                for y in range(ymax):
                    k = q[yy * ksv + y]
                    px = cur[y + ymin, xx]
                    for c in range(3):
                        ss[c] = i32(ss[c] + int(px[c]) * k)
                for c in range(3):
                    out[yy, xx, c] = clip8(ss[c])
        return out

    if not need_h:
        return cur.copy()
    return cur


def round_half_even(x: float) -> int:
    f = math.floor(x)
    d = x - f
    if d > 0.5:
        return int(f) + 1
    if d < 0.5:
        return int(f)
    return int(f) if int(f) % 2 == 0 else int(f) + 1


def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int):
    if max(height, width) / min(height, width) > 200:
        raise ValueError("aspect")
    h_bar = round_half_even(height / factor) * factor
    w_bar = round_half_even(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def tail(resized: np.ndarray, patch_size=16, merge_size=2, temporal_patch_size=2):
    chw = np.moveaxis(resized, -1, 0).astype(np.float64) * (1.0 / 255.0)
    chw = chw.astype(np.float32)
    mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    chw = ((chw.T - mean) / std).T
    c, h, w = chw.shape
    gh, gw = h // patch_size, w // patch_size
    p = chw.reshape(c, gh // merge_size, merge_size, patch_size, gw // merge_size, merge_size, patch_size)
    p = np.transpose(p, (1, 4, 2, 5, 0, 3, 6))
    p = np.broadcast_to(p[:, :, :, :, :, None, :, :], (*p.shape[:5], temporal_patch_size, *p.shape[5:]))
    return p.reshape(gh * gw, c * temporal_patch_size * patch_size * patch_size), gh, gw


def main() -> None:
    ref = "refdata/imgproc-work/ref"
    bad = 0
    good = 0
    for jpath in sorted(glob.glob(os.path.join(ref, "*.json"))):
        name = os.path.basename(jpath)[:-5]
        meta = json.load(open(jpath))
        if "resized_shape" not in meta:
            continue
        want = np.fromfile(os.path.join(ref, name + ".resized.u8"), dtype=np.uint8)
        src = np.fromfile(os.path.join(ref, name + ".rgb.u8"), dtype=np.uint8)
        h, w = meta["rgb_shape"][0], meta["rgb_shape"][1]
        src = src.reshape(h, w, 3)
        rh, rw = meta["resized_height"], meta["resized_width"]
        got = resize_rgb(src, rw, rh)
        g = got.reshape(-1)
        if g.shape != want.shape:
            print(f"{name}: RESIZE SHAPE {g.shape} vs {want.shape}")
            bad += 1
            continue
        n = int((g != want).sum())
        if n:
            d = np.abs(g.astype(int) - want.astype(int))
            print(f"{name}: RESIZE MISMATCH {n}/{g.size} max diff {d.max()}")
            bad += 1
            continue

        if not meta.get("keep_pv"):
            good += 1
            continue
        wantpv = np.fromfile(os.path.join(ref, name + ".pv.f32"), dtype=np.float32)
        pv, gh, gw = tail(got)
        pvf = pv.reshape(-1).astype(np.float32)
        if pvf.shape != wantpv.shape:
            print(f"{name}: PV SHAPE {pvf.shape} vs {wantpv.shape}")
            bad += 1
            continue
        if not np.array_equal(pvf.view(np.uint32), wantpv.view(np.uint32)):
            d = np.abs(pvf - wantpv)
            print(f"{name}: PV MISMATCH {int((d>0).sum())} max abs {d.max()}")
            bad += 1
            continue
        good += 1
    print(f"\n{good} exact, {bad} not exact")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
