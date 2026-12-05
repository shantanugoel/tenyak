"""JPEG corpus for `jpegcheck`: files PIL encodes with every option that
changes how a decoder must work, each next to PIL's own decode of it.

For every `<name>.jpg` it writes `<name>.rgb`: a 12-byte header
(`width`, `height` as little-endian u32, then u32 0) followed by the bytes of
`ImageOps.exif_transpose(Image.open(f)).convert("RGB")`, i.e. what HF's
`load_image` and vLLM's loader hand the image processor.  Real photos given
with `--extra` are decoded the same way.

    refdata/venv-oracle/bin/python -m tools.oracle.imageproc.jpeg_corpus --out refdata/jpeg [--extra a.jpg b.jpg]
"""
import argparse, io, os, shutil, struct, subprocess
import numpy as np
from PIL import Image, ImageFile, ImageOps

# progressive / optimised encoding needs the whole file in one buffer
ImageFile.MAXBLOCK = 1 << 26


def scene(w, h, seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 127 + 120 * np.sin(x / (7 + seed % 5) + y / 31)
    g = 127 + 120 * np.cos(y / (5 + seed % 3)) * np.sin(x / 53)
    b = (x * 255 / max(w - 1, 1) + y * 255 / max(h - 1, 1)) / 2
    img = np.stack([r, g, b], -1)
    # hard edges and noise: what makes chroma upsampling and clamping matter
    img[h // 3: h // 2, w // 4: w // 2] = [255, 0, 0]
    img[h // 2:, w // 2: w // 2 + 3] = [0, 0, 255]
    img += rng.normal(0, 12, img.shape)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def save_ref(path_jpg, out_rgb):
    im = ImageOps.exif_transpose(Image.open(path_jpg)).convert("RGB")
    with open(out_rgb, "wb") as f:
        f.write(struct.pack("<III", im.width, im.height, 0))
        f.write(im.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    n = 0
    sizes = [(640, 480), (1, 1), (2, 3), (17, 9), (33, 47), (101, 67), (255, 129), (1023, 7), (9, 1031)]
    subs = {"444": 0, "422": 1, "420": 2}
    for (w, h) in sizes:
        for sname, sub in subs.items():
            for q in (35, 75, 95, 100):
                for prog in (False, True):
                    for rst in (0, 3):
                        if (w, h) != (640, 480) and (q, rst) not in ((75, 0), (95, 3)):
                            continue
                        im = scene(w, h, n)
                        name = f"s{w}x{h}_{sname}_q{q}{'_p' if prog else ''}{f'_r{rst}' if rst else ''}"
                        kw = dict(quality=q, subsampling=sub, progressive=prog, optimize=prog)
                        if rst:
                            kw["restart_marker_blocks"] = rst
                        try:
                            im.save(f"{a.out}/{name}.jpg", **kw)
                        except OSError:
                            # PIL's encoder cannot optimise some tiny images
                            kw["optimize"] = False
                            try:
                                im.save(f"{a.out}/{name}.jpg", **kw)
                            except OSError:
                                if os.path.exists(f"{a.out}/{name}.jpg"):
                                    os.remove(f"{a.out}/{name}.jpg")
                                continue
                        n += 1
    # grayscale, 4:4:0 and 4:1:1 via explicit factors, EXIF orientations
    for (w, h) in [(640, 480), (37, 23)]:
        for prog in (False, True):
            scene(w, h, 7).convert("L").save(f"{a.out}/g{w}x{h}{'_p' if prog else ''}.jpg", quality=85, progressive=prog)
    base = scene(97, 61, 3)
    for o in range(1, 9):
        ex = Image.Exif()
        ex[0x0112] = o
        base.save(f"{a.out}/orient{o}.jpg", quality=90, exif=ex)
        base.save(f"{a.out}/orient{o}_png.png", exif=ex)  # a PNG eXIf chunk
    # RGB-colourspace (Adobe transform 0) and keep_rgb, where available
    try:
        scene(64, 48, 5).save(f"{a.out}/rgbspace.jpg", quality=90, keep_rgb=True)
    except Exception:
        pass
    # sampling factors PIL cannot write (4:4:0, 4:1:1, odd ones), via ImageMagick
    if shutil.which("convert"):
        src = f"{a.out}/_src.png"
        for (w, h) in [(640, 480), (101, 67), (31, 75)]:
            scene(w, h, 11).save(src)
            for sf in ["1x2", "4x1", "2x1", "2x2", "1x4", "4x2"]:
                for extra, tag in [([], ""), (["-interlace", "JPEG"], "_p"), (["-define", "jpeg:restart-interval=2"], "_r2")]:
                    out = f"{a.out}/im{w}x{h}_{sf}{tag}.jpg"
                    r = subprocess.run(["convert", src, "-quality", "88", "-sampling-factor", sf, *extra, out],
                                       capture_output=True)
                    if r.returncode != 0 and os.path.exists(out):
                        os.remove(out)
        os.remove(src)
    for p in a.extra:
        base = os.path.basename(p)
        shutil.copy(p, f"{a.out}/extra_{os.path.splitext(base)[0]}.jpg")
    for f in sorted(os.listdir(a.out)):
        if f.endswith(".jpg") or f.endswith(".png"):
            save_ref(f"{a.out}/{f}", f"{a.out}/{f[:-4]}.rgb")
    print(f"{len([f for f in os.listdir(a.out) if f.endswith('.jpg')])} JPEGs in {a.out}")


if __name__ == "__main__":
    main()
