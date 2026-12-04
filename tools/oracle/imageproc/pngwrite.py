"""Minimal PNG encoder for the image-processor differential tests.

Pillow cannot write interlaced PNGs, nor sub-8-bit truecolour, so the exotic
cases are encoded here directly.  All five scanline filters are supported so
the Rust unfilter can be exercised.
"""

from __future__ import annotations

import struct
import zlib

ADAM7 = (
    # x0, y0, dx, dy
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
)


def _chunk(tag: bytes, data: bytes) -> bytes:
    body = tag + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def samples_per_pixel(color_type: int) -> int:
    return {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color_type]


def pack_row(samples: list[int], bit_depth: int) -> bytes:
    """Pack one scanline of samples, MSB first."""
    if bit_depth == 8:
        return bytes(samples)
    if bit_depth == 16:
        out = bytearray()
        for s in samples:
            out += struct.pack(">H", s & 0xFFFF)
        return bytes(out)
    out = bytearray()
    per_byte = 8 // bit_depth
    acc = 0
    n = 0
    for s in samples:
        acc = (acc << bit_depth) | (s & ((1 << bit_depth) - 1))
        n += 1
        if n == per_byte:
            out.append(acc)
            acc = 0
            n = 0
    if n:
        out.append(acc << (bit_depth * (per_byte - n)))
    return bytes(out)


def paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def filter_row(raw: bytes, prev: bytes, ftype: int, bpp: int) -> bytes:
    out = bytearray(len(raw))
    for i, x in enumerate(raw):
        a = raw[i - bpp] if i >= bpp else 0
        b = prev[i] if prev else 0
        c = prev[i - bpp] if (prev and i >= bpp) else 0
        if ftype == 0:
            pred = 0
        elif ftype == 1:
            pred = a
        elif ftype == 2:
            pred = b
        elif ftype == 3:
            pred = (a + b) // 2
        elif ftype == 4:
            pred = paeth(a, b, c)
        else:
            raise ValueError(ftype)
        out[i] = (x - pred) & 0xFF
    return bytes(out)


def write_png(
    path: str,
    width: int,
    height: int,
    bit_depth: int,
    color_type: int,
    rows: list[list[int]],
    palette: bytes | None = None,
    trns: bytes | None = None,
    interlace: int = 0,
    filters: list[int] | None = None,
    compress_level: int = 6,
) -> None:
    """`rows` is height lists of width*samples_per_pixel samples."""
    spp = samples_per_pixel(color_type)
    assert len(rows) == height
    for r in rows:
        assert len(r) == width * spp, (len(r), width * spp)

    bpp = max(1, (spp * bit_depth) // 8)

    def scanlines(sub_rows):
        out = bytearray()
        prev = None
        for i, r in enumerate(sub_rows):
            packed = pack_row(r, bit_depth)
            ft = 0 if filters is None else filters[i % len(filters)]
            out.append(ft)
            out += filter_row(packed, prev, ft, bpp)
            prev = packed
        return bytes(out)

    raw = bytearray()
    if interlace == 0:
        raw += scanlines(rows)
    else:
        for x0, y0, dx, dy in ADAM7:
            sub_w = (width - x0 + dx - 1) // dx
            sub_h = (height - y0 + dy - 1) // dy
            if sub_w <= 0 or sub_h <= 0:
                continue
            sub_rows = []
            for sy in range(sub_h):
                y = y0 + sy * dy
                row = []
                for sx in range(sub_w):
                    x = x0 + sx * dx
                    base = x * spp
                    row.extend(rows[y][base : base + spp])
                sub_rows.append(row)
            raw += scanlines(sub_rows)

    png = b"\x89PNG\r\n\x1a\n"
    png += _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, interlace))
    if palette is not None:
        png += _chunk(b"PLTE", palette)
    if trns is not None:
        png += _chunk(b"tRNS", trns)
    png += _chunk(b"IDAT", zlib.compress(bytes(raw), compress_level))
    png += _chunk(b"IEND", b"")
    with open(path, "wb") as fh:
        fh.write(png)
