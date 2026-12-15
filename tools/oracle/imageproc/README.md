# Image-processor reference generation

Reference data for `crates/tenyak-engine/src/imageproc.rs` and its check
binary `imgproccheck`.  Nothing here touches the GPU.

The oracle is Hugging Face Transformers in `refdata/venv-oracle`.  Note that
`AutoImageProcessor.from_pretrained("models/qwen4-35b-a3b")` resolves to
**`Qwen2VLImageProcessorPil`**, not the `Qwen2VLImageProcessorFast` named in
`preprocessor_config.json`, because `torchvision` is not installed.  The PIL
backend is what `imageproc.rs` reproduces.

## Generating the references

```bash
refdata/venv-oracle/bin/python tools/oracle/imageproc/refgen.py     # 15 cases
refdata/venv-oracle/bin/python tools/oracle/imageproc/refgen2.py    # 28 exotic PNG cases
refdata/venv-oracle/bin/python tools/oracle/imageproc/dump_oracle_golden.py
```

`refgen.py` writes, per case, into `refdata/imgproc-work/ref`:

| file | what |
|---|---|
| `<name>.png` | the input image |
| `<name>.rgb.u8` | Pillow decode + `convert("RGB")`, raw `(H, W, 3)` `uint8` |
| `<name>.resized.u8` | Pillow's bicubic resize to `smart_resize(h, w)` |
| `<name>.pv.f32` | the real `AutoImageProcessor` `pixel_values`, raw `f32` |
| `<name>.json` | geometry and metadata |

`resized.u8` is produced by driving exactly the path
`Qwen2VLImageProcessorPil.resize` -> `PilBackend.resize` -> `np_resize` takes, so
it is the same PIL call the processor makes.  A self-check in `refgen.py`
asserts that feeding `resized.u8` through rescale -> normalise -> patchify
reproduces `pv.f32` **bit-exactly**, which proves `resized.u8` really is the
processor's intermediate.

`refgen2.py` adds the variants Pillow's own PNG writer cannot produce (Adam7
interlace, sub-8-bit truecolour, explicit `tRNS`, all five scanline filters)
using the small encoder in `pngwrite.py`.

`dump_oracle_golden.py` extracts the `pixel_values` / `grid_thw` tensors from
`refdata/oracle/vision/vision_sdpa.safetensors` into raw little-endian files so
`imgproccheck` can read the oracle's own golden without a safetensors
dependency.

## Running the check

```bash
./target/release/imgproccheck refdata/imgproc-work/ref \
    --oracle-golden refdata/imgproc-work/oracle_golden.pv.f32 \
    --oracle-grid   refdata/imgproc-work/oracle_golden.grid.i64 \
    --oracle-manifest refdata/oracle/vision/manifest.json \
    --neg-control --bench
```

## The two Python models

`model_decode.py` and `model_resize.py` are pure-Python models of the decoder
and of Pillow's resampler.  They were written first, to pin down the exact
algorithm against the references before any Rust was written; if they reproduce
every reference bit-exactly then the Rust port is a transliteration rather than
a design.  They are kept as executable documentation.

```bash
refdata/venv-oracle/bin/python tools/oracle/imageproc/model_decode.py   # 43 exact
refdata/venv-oracle/bin/python tools/oracle/imageproc/model_resize.py   # 42 exact
```

`model_resize.py` is slow (~2 minutes) because it is a scalar Python loop over
a 5000x4000 downscale.

## Inkling2 (`imageproc_inkling2.rs`)

The `--lib` test `matches_hf_oracle_goldens_bit_exact` compares
`crates/tenyak-engine/src/arch/inkling2/imageproc_inkling2.rs` with the checkpoint's own
`Inkling2ImageProcessor`, bit for bit.  Generate its goldens once per checkout:

```bash
refdata/venv-video/bin/python tools/oracle/imageproc/inkling2_refgen.py
```

It needs `models/inkling-2-mini` and four images — `refdata/test-image.png`,
`refdata/jpeg/orient6.jpg`, `refdata/jpeg/orient3.jpg` and
`refdata/jpeg/s640x480_420_q75.jpg` — and writes into `refdata/imgproc-work/inkling2/`
(gitignored, ~7.4 MiB):

| file | what |
|---|---|
| `inkling_synthetic_rgba.png` | the 103x67 RGBA input (alpha included) the padding control uses |
| `<case>.pv.f32` | `pixel_values`, raw little-endian f32, row-major |

Each output is checked against the SHA-256 the script records before it is
installed, an identical file already there is left alone, and a differing one is
never overwritten: a build that does not reproduce the recorded oracle fails
instead of moving the reference.  The venv matters — `refdata/venv-oracle` has no
`torchvision`, so `AutoImageProcessor` cannot resolve the Inkling processor there.
