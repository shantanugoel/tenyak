"""A pure-Python model of the decoder I intend to write in Rust.

If this reproduces every `*.rgb.u8` in refdata/imgproc-work/ref, the Rust port only
has to be a transliteration, not a design.
"""

from __future__ import annotations

import glob
import json
import os
import re
import struct
import sys
import zlib

import numpy as np

SIMPLE_PALETTE = re.compile(rb"^\xff*\x00\xff*$")

SPP = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}

ADAM7 = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))


class PngError(Exception):
    pass


def paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def parse_png(data: bytes):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise PngError("not a PNG")
    pos = 8
    ihdr = None
    plte = None
    trns = None
    idat = bytearray()
    while pos + 8 <= len(data):
        ln = struct.unpack(">I", data[pos : pos + 4])[0]
        tag = data[pos + 4 : pos + 8]
        body = data[pos + 8 : pos + 8 + ln]
        if len(body) != ln:
            raise PngError("truncated chunk")
        pos += 12 + ln
        if tag == b"IHDR":
            if ln != 13:
                raise PngError("bad IHDR")
            ihdr = struct.unpack(">IIBBBBB", body)
        elif tag == b"PLTE":
            plte = body
        elif tag == b"tRNS":
            trns = body
        elif tag == b"IDAT":
            idat += body
        elif tag == b"IEND":
            break
    if ihdr is None:
        raise PngError("no IHDR")
    w, h, bd, ct, comp, filt, interlace = ihdr
    if comp != 0 or filt != 0:
        raise PngError("unsupported compression/filter method")
    if ct not in SPP:
        raise PngError(f"bad colour type {ct}")
    if bd not in (1, 2, 4, 8, 16):
        raise PngError(f"bad bit depth {bd}")
    if interlace not in (0, 1):
        raise PngError(f"bad interlace {interlace}")
    return w, h, bd, ct, interlace, plte, trns, bytes(idat)


def unfilter(raw: bytes, height: int, stride: int, bpp: int) -> bytes:
    out = bytearray(height * stride)
    prev = bytearray(stride)
    pos = 0
    for y in range(height):
        if pos + 1 + stride > len(raw):
            raise PngError("short scanline data")
        ft = raw[pos]
        line = bytearray(raw[pos + 1 : pos + 1 + stride])
        pos += 1 + stride
        if ft == 0:
            pass
        elif ft == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 0xFF
        elif ft == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif ft == 3:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ft == 4:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                c = prev[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + paeth(a, prev[i], c)) & 0xFF
        else:
            raise PngError(f"bad filter {ft}")
        out[y * stride : (y + 1) * stride] = line
        prev = line
    return bytes(out)


def unpack_samples(line: bytes, count: int, bd: int):
    """count samples at bit depth bd, MSB first."""
    if bd == 8:
        return list(line[:count])
    if bd == 16:
        return [struct.unpack(">H", line[2 * i : 2 * i + 2])[0] for i in range(count)]
    per = 8 // bd
    mask = (1 << bd) - 1
    out = []
    for i in range(count):
        byte = line[i // per]
        shift = 8 - bd * (i % per + 1)
        out.append((byte >> shift) & mask)
    return out


def shiftfordiv255(a: int) -> int:
    return ((a >> 8) + a) >> 8


def alpha_over_white(r: int, g: int, b: int, a: int):
    """PIL ImagingAlphaComposite with dst = opaque white."""
    if a == 0:
        return (255, 255, 255)
    src_a = a
    dst_a = 255
    blend = dst_a * (255 - src_a)
    outa255 = src_a * 255 + blend
    coef1 = src_a * 255 * 255 * (1 << 7) // outa255
    coef2 = 255 * (1 << 7) - coef1

    def one(s, d):
        tmp = s * coef1 + d * coef2
        return (shiftfordiv255(tmp + (0x80 << 7)) >> 7) & 0xFF

    return (one(r, 255), one(g, 255), one(b, 255))


def decode_rgb(data: bytes):
    w, h, bd, ct, interlace, plte, trns, idat = parse_png(data)
    spp = SPP[ct]
    bpp = max(1, (bd * spp) // 8)
    raw = zlib.decompress(idat)

    # ---- deinterlace into a full sample grid -----------------------------
    grid = [[None] * w for _ in range(h)]
    pos = 0
    if interlace == 0:
        stride = (w * spp * bd + 7) // 8
        body = unfilter(raw, h, stride, bpp)
        for y in range(h):
            samples = unpack_samples(body[y * stride : (y + 1) * stride], w * spp, bd)
            for x in range(w):
                grid[y][x] = samples[x * spp : (x + 1) * spp]
    else:
        for x0, y0, dx, dy in ADAM7:
            sw = (w - x0 + dx - 1) // dx
            sh = (h - y0 + dy - 1) // dy
            if sw <= 0 or sh <= 0:
                continue
            stride = (sw * spp * bd + 7) // 8
            body = unfilter(raw[pos:], sh, stride, bpp)
            pos += sh * (1 + stride)
            for sy in range(sh):
                samples = unpack_samples(body[sy * stride : (sy + 1) * stride], sw * spp, bd)
                for sx in range(sw):
                    grid[y0 + sy * dy][x0 + sx * dx] = samples[sx * spp : (sx + 1) * spp]

    # ---- palette ---------------------------------------------------------
    pal = None
    if ct == 3:
        if plte is None:
            raise PngError("palette image without PLTE")
        size = len(plte) // 3
        pal = []
        for i in range(256):
            if i < size:
                pal.append((plte[3 * i], plte[3 * i + 1], plte[3 * i + 2], 255))
            else:
                pal.append((0, 0, 0, 0))
        if trns is not None:
            if len(trns) > 256:
                raise PngError("tRNS longer than the palette")
            if SIMPLE_PALETTE.match(trns):
                idx = trns.find(b"\x00")
                r, g, b, _ = pal[idx]
                pal[idx] = (r, g, b, 0)
            else:
                for i, a in enumerate(trns):
                    r, g, b, _ = pal[i]
                    pal[i] = (r, g, b, a)

    has_alpha = ct in (4, 6) or trns is not None

    out = bytearray(w * h * 3)
    for y in range(h):
        for x in range(w):
            px = grid[y][x]
            if ct == 0:
                if bd == 16:
                    v = px[0]
                    g8 = 255 if v >= 255 else v
                    g8 = 0 if v <= 0 else g8
                    rgb = (g8, g8, g8)
                else:
                    v = px[0]
                    g8 = 255 if bd == 1 and v else (v * (255 // ((1 << bd) - 1)) if bd > 1 else 0)
                    if bd == 1:
                        g8 = 255 if v else 0
                    rgb = (g8, g8, g8)
                a = 255
                if trns is not None:
                    t = struct.unpack(">H", trns[:2])[0]
                    a = 0 if rgb[0] == t else 255
            elif ct == 2:
                if bd == 16:
                    rgb = (px[0] >> 8, px[1] >> 8, px[2] >> 8)
                else:
                    rgb = (px[0], px[1], px[2])
                a = 255
                if trns is not None:
                    t = struct.unpack(">HHH", trns[:6])
                    a = 0 if rgb == t else 255
            elif ct == 3:
                r, g, b, a = pal[px[0]]
                rgb = (r, g, b)
            elif ct == 4:
                if bd == 16:
                    g8 = px[0] >> 8
                    a = px[1] >> 8
                else:
                    g8 = px[0]
                    a = px[1]
                rgb = (g8, g8, g8)
            elif ct == 6:
                if bd == 16:
                    rgb = (px[0] >> 8, px[1] >> 8, px[2] >> 8)
                    a = px[3] >> 8
                else:
                    rgb = (px[0], px[1], px[2])
                    a = px[3]
            else:
                raise PngError("unreachable")

            if has_alpha:
                rgb = alpha_over_white(rgb[0], rgb[1], rgb[2], a)
            o = (y * w + x) * 3
            out[o] = rgb[0]
            out[o + 1] = rgb[1]
            out[o + 2] = rgb[2]
    return w, h, bytes(out)


def main() -> None:
    ref = "refdata/imgproc-work/ref"
    bad = 0
    good = 0
    for jpath in sorted(glob.glob(os.path.join(ref, "*.json"))):
        name = os.path.basename(jpath)[:-5]
        meta = json.load(open(jpath))
        if "rgb_shape" not in meta:
            print(f"{name}: no reference rgb (skipped)")
            continue
        p = os.path.join(ref, name + ".png")
        want = np.fromfile(os.path.join(ref, name + ".rgb.u8"), dtype=np.uint8)
        try:
            w, h, got = decode_rgb(open(p, "rb").read())
        except Exception as exc:  # noqa: BLE001
            print(f"{name}: MODEL ERROR {type(exc).__name__}: {exc}")
            bad += 1
            continue
        g = np.frombuffer(got, dtype=np.uint8)
        if g.shape != want.shape:
            print(f"{name}: SHAPE {g.shape} vs {want.shape}")
            bad += 1
            continue
        n = int((g != want).sum())
        if n:
            d = np.abs(g.astype(int) - want.astype(int))
            print(f"{name}: MISMATCH {n} samples, max diff {d.max()}")
            bad += 1
        else:
            good += 1
    print(f"\n{good} exact, {bad} not exact")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
