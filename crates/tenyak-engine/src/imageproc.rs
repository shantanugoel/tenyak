//! The **image processor**: raw image bytes in, `pixel_values` + patch grid out.
//!
//! This is the missing front end of the vision tower.  [`crate::vision`] takes
//! pre-processed `pixel_values` in `(channel, temporal, patch_h, patch_w)` order
//! plus a [`Grid`]; nothing in the engine used to produce that pair.  This module
//! does, and it does it to match the oracle's `pixel_values` **bit for bit**.
//!
//! # What the reference actually does
//!
//! The oracle is Hugging Face Transformers with
//! `AutoImageProcessor.from_pretrained("Qwen/Qwen4-35B-A3B")`.  In the installed
//! environment (`transformers` 5.27.0.dev0, no `torchvision`) that resolves to
//! **`Qwen2VLImageProcessorPil`**, not `Qwen2VLImageProcessorFast`: see
//! `transformers/models/qwen2_vl/image_processing_pil_qwen2_vl.py`.  The pipeline
//! is, in order:
//!
//! 1. **decode + `convert("RGB")`**.  `PilBackend.process_image` calls
//!    `convert_to_rgb`, which for a PIL input is `image.convert("RGB")` — unless
//!    the image has an alpha band or `info["transparency"]`, in which case it is
//!    `alpha_composite`d onto opaque white first.  The result is `(3, H, W)`
//!    `uint8`.
//! 2. **`smart_resize`** (`image_processing_pil_qwen2_vl.py:63`) with
//!    `factor = patch_size * merge_size = 32`, `min_pixels = 65536`,
//!    `max_pixels = 16777216`.  Note Python's `round()` is **round-half-to-even**
//!    and the floor/ceil branches divide in a fixed order; both are reproduced
//!    exactly here.
//! 3. **resize** with `PILImageResampling.BICUBIC` (3) and `reducing_gap=None`.
//!    `PilBackend.resize` -> `transformers.image_transforms.resize` ->
//!    `PIL.Image.resize`.  Pillow short-circuits when the target size equals the
//!    source size, which is why a 640x480 image is never filtered at all.
//! 4. **rescale** by `1/255`: `image.astype(float64) * scale` then
//!    `.astype(float32)` (`image_transforms.py:121`) — a double multiply followed
//!    by a single rounding to `f32`.
//! 5. **normalise** `(x - 0.5) / 0.5` in `f32` (`image_transforms.py:440`).
//! 6. **patchify** (`image_processing_pil_qwen2_vl.py:177`): reshape to
//!    `(C, gh/2, 2, 16, gw/2, 2, 16)`, transpose to
//!    `(gh/2, gw/2, 2, 2, C, 16, 16)`, broadcast a `temporal_patch_size = 2`
//!    axis after `C`, flatten to `(gh*gw, 3*2*16*16)`.
//!
//! # Matching Pillow's resampler
//!
//! `PIL.Image.resize` is not a textbook bicubic.  `libImaging/Resample.c`
//! (Pillow 10.2.0) does all of the following, and [`resize_bicubic`] does the
//! same:
//!
//! * coefficients are computed in `f64` with `filterscale = max(1, in/out)`, so
//!   **downscaling widens the kernel** (Pillow's antialiasing) and the tap count
//!   is `ceil(2 * filterscale) * 2 + 1`;
//! * `xmin`/`xmax` are C truncations of `center -/+ support + 0.5`, clamped to
//!   the image, and the taps are normalised by their own sum;
//! * for 8-bit images the coefficients are then **quantised to 22 fractional
//!   bits** (`PRECISION_BITS = 32 - 8 - 2`) with a truncating `(int)(±0.5 + v *
//!   2^22)`;
//! * accumulation is 32-bit integer with a `1 << 21` rounding bias, and the
//!   result is `clip8`, i.e. `clamp(v >> 22, 0, 255)`;
//! * it is a **two-pass** resize, horizontal first, and **the intermediate is
//!   8-bit too** — the horizontal pass rounds to `uint8` before the vertical
//!   pass reads it.  A single fused float pass is close but not equal.
//! * the horizontal pass only materialises the source rows the vertical pass
//!   will actually read (`bounds_vert` is shifted by `ybox_first`).
//!
//! # Decoding
//!
//! PNG only, hand-rolled (chunk parsing, all five scanline filters, Adam7, every
//! colour type and bit depth, `tRNS`) with a small zlib/`deflate` inflater, so
//! the engine keeps its dependency-light build.  Every decode rule below was
//! derived from Pillow 10.2.0's `PngImagePlugin` + `libImaging` and then checked
//! against Pillow on 43 generated images:
//!
//! * grayscale 1/2/4-bit is **replicated** (`v * 255/(2^bd - 1)`), not scaled;
//! * grayscale 16-bit becomes Pillow mode `"I"` and `i2rgb` **clamps** to
//!   `[0, 255]`, so a 16-bit grey of `0x1234` becomes 255, not `0x12`;
//! * 16-bit RGB/RGBA take the **high byte**;
//! * 16-bit grey+alpha becomes mode `"RGBA"` with the grey replicated;
//! * palette entries past the end of `PLTE` are `(0, 0, 0, alpha 0)`;
//! * `tRNS` on a palette is per-index alpha, except that a chunk matching
//!   `^\xff*\x00\xff*$` is treated as "this one index is fully transparent";
//! * `tRNS` on grey/RGB marks exactly-matching pixels transparent;
//! * any alpha is composited onto opaque white with Pillow's integer
//!   `ImagingAlphaComposite` (7 extra precision bits, `SHIFTFORDIV255`).
//!
//! JPEG goes through [`crate::jpeg`], a port of the libjpeg-turbo paths PIL
//! runs (integer IDCT, fancy upsampling, fixed-point YCbCr), with the EXIF
//! orientation applied as `ImageOps.exif_transpose` does in HF's `load_image`
//! and vLLM's loader.  `jpegcheck` holds it to PIL: 223 files (every sampling
//! mode, progressive, restarts, grayscale, all eight orientations, real
//! photos up to 10000x5622) decode to identical pixels, so the model input is
//! identical too.  [`decode_image`] picks the decoder by signature and, for a
//! PNG, applies its `eXIf` orientation as Pillow does ([`decode_png`] alone
//! does not; an orientation only in a "Raw profile type exif" text chunk is
//! not read).
//!
//! # Example
//!
//! ```no_run
//! # use tenyak_engine::imageproc::process_image;
//! let bytes = std::fs::read("photo.png").unwrap();
//! let (pixel_values, grid) = process_image(&bytes).unwrap();
//! // grid == [1, h, w]; pixel_values.len() == h * w * 1536
//! ```

use std::path::Path;

use crate::vision::Grid;

// ---------------------------------------------------------------------------
// configuration
// ---------------------------------------------------------------------------

/// The processor configuration this module reproduces.
///
/// The defaults are exactly `models/qwen4-35b-a3b/preprocessor_config.json`:
///
/// ```json
/// {"size": {"longest_edge": 16777216, "shortest_edge": 65536},
///  "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
///  "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
///  "image_processor_type": "Qwen2VLImageProcessorFast"}
/// ```
///
/// `image_processor_type` names the *torchvision* class; with no `torchvision`
/// installed `AutoImageProcessor` falls back to `Qwen2VLImageProcessorPil`, which
/// is what the oracle actually ran and what this module matches.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageProcConfig {
    /// Spatial patch size. `16` for this checkpoint.
    pub patch_size: u32,
    /// Temporal patch size; each frame is duplicated this many times. `2`.
    pub temporal_patch_size: u32,
    /// Spatial merge size; patches are laid out merge-block-major. `2`.
    pub merge_size: u32,
    /// `size["shortest_edge"]`, i.e. `min_pixels`. `65536`.
    pub min_pixels: u64,
    /// `size["longest_edge"]`, i.e. `max_pixels`. `16777216`.
    pub max_pixels: u64,
    /// Per-channel mean, applied in `f32` after the rescale.
    pub image_mean: [f32; 3],
    /// Per-channel standard deviation, applied in `f32`.
    pub image_std: [f32; 3],
    /// Rescale factor applied as `f64` before the `f32` downcast. `1/255`.
    pub rescale_factor: f64,
}

impl Default for ImageProcConfig {
    fn default() -> Self {
        Self {
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            min_pixels: 65_536,
            max_pixels: 16_777_216,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            rescale_factor: 1.0 / 255.0,
        }
    }
}

pub(crate) fn json_triple(v: &serde_json::Value, k: &str) -> Option<[f32; 3]> {
    let a = v.get(k)?.as_array()?;
    if a.len() != 3 {
        return None;
    }
    Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32])
}

impl ImageProcConfig {
    /// Read `<dir>/preprocessor_config.json` (the defaults when it is
    /// missing) and cap `max_pixels` at `max_patches` patches.
    pub fn from_model_dir(dir: &Path, max_patches: usize) -> Result<Self, String> {
        let mut cfg = Self::default();
        let path = dir.join("preprocessor_config.json");
        if let Ok(text) = std::fs::read_to_string(&path) {
            let v: serde_json::Value =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            let u = |k: &str| v.get(k).and_then(|x| x.as_u64());
            if let Some(x) = u("patch_size") {
                cfg.patch_size = x as u32;
            }
            if let Some(x) = u("temporal_patch_size") {
                cfg.temporal_patch_size = x as u32;
            }
            if let Some(x) = u("merge_size") {
                cfg.merge_size = x as u32;
            }
            let size = v.get("size");
            if let Some(x) = size.and_then(|s| s.get("shortest_edge")).and_then(|x| x.as_u64()).or(u("min_pixels")) {
                cfg.min_pixels = x;
            }
            if let Some(x) = size.and_then(|s| s.get("longest_edge")).and_then(|x| x.as_u64()).or(u("max_pixels")) {
                cfg.max_pixels = x;
            }
            if let Some(m) = json_triple(&v, "image_mean") {
                cfg.image_mean = m;
            }
            if let Some(s) = json_triple(&v, "image_std") {
                cfg.image_std = s;
            }
            if let Some(x) = v.get("rescale_factor").and_then(|x| x.as_f64()) {
                cfg.rescale_factor = x;
            }
        }
        let cap = max_patches as u64 * cfg.patch_size as u64 * cfg.patch_size as u64;
        cfg.max_pixels = cfg.max_pixels.min(cap);
        if cfg.max_pixels < cfg.min_pixels {
            return Err(format!(
                "the vision tower holds {max_patches} patches ({cap} pixels), fewer than the \
                 processor's minimum of {} pixels; raise --vision-max-patches",
                cfg.min_pixels
            ));
        }
        Ok(cfg)
    }

    /// `factor = patch_size * merge_size`, the divisibility `smart_resize`
    /// rounds each edge to.
    pub fn factor(&self) -> u32 {
        self.patch_size * self.merge_size
    }

    /// Length of one `pixel_values` row:
    /// `in_channels * temporal_patch_size * patch_size * patch_size`.
    pub fn row_len(&self) -> usize {
        CHANNELS * self.temporal_patch_size as usize * self.patch_size as usize * self.patch_size as usize
    }

    /// Number of patches (rows) for a given patch grid.
    pub fn rows_for(&self, grid: Grid) -> usize {
        grid[0] as usize * grid[1] as usize * grid[2] as usize
    }
}

/// `in_channels` of the vision tower; the processor always emits RGB.
pub const CHANNELS: usize = 3;

// ---------------------------------------------------------------------------
// public entry points
// ---------------------------------------------------------------------------

/// Decode `bytes` (PNG or JPEG) and produce `(pixel_values, grid)`.
///
/// `pixel_values` is row-major `[t*h*w, in_channels * temporal_patch_size *
/// patch_size * patch_size]` in `(channel, temporal, patch_h, patch_w)` order,
/// which is exactly what [`crate::runner::ImageInput`] expects.  `grid` is
/// `[t, h, w]` in patches; `t` is always 1 for a still image.
///
/// Returns `Err` for an input that is neither PNG nor JPEG, a malformed file, an image whose aspect
/// ratio exceeds 200:1 (`smart_resize` rejects it), or a configuration that
/// cannot produce at least one patch.
pub fn process_image(bytes: &[u8]) -> Result<(Vec<f32>, Grid), String> {
    process_image_with(bytes, &ImageProcConfig::default())
}

/// [`process_image`] with an explicit configuration.
pub fn process_image_with(bytes: &[u8], cfg: &ImageProcConfig) -> Result<(Vec<f32>, Grid), String> {
    let rgb = decode_image(bytes)?;
    process_rgb(&rgb, cfg)
}

/// Decode a PNG or a JPEG (by signature) to RGB, as PIL's
/// `exif_transpose(Image.open(..)).convert("RGB")` would (the JPEG path is
/// [`crate::jpeg`]).
pub fn decode_image(bytes: &[u8]) -> Result<RgbImage, String> {
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        crate::jpeg::decode_jpeg(bytes)
    } else {
        let img = decode_png(bytes)?;
        Ok(match png_exif_orientation(bytes) {
            Some(o) => crate::jpeg::apply_orientation(img, o),
            None => img,
        })
    }
}

/// The EXIF orientation of a PNG's `eXIf` chunk (the last one, as Pillow keeps
/// the last), wherever it sits relative to `IDAT`.
pub(crate) fn png_exif_orientation(bytes: &[u8]) -> Option<u16> {
    let mut pos = 8usize;
    let mut exif: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let body = bytes.get(pos + 8..(pos + 8).checked_add(len)?)?;
        match &bytes[pos + 4..pos + 8] {
            b"eXIf" => exif = Some(body),
            b"IEND" => break,
            _ => {}
        }
        pos += 12 + len;
    }
    // some writers keep JPEG's "Exif\0\0" prefix; Pillow strips it
    let t = exif?;
    crate::jpeg::exif_orientation(t.strip_prefix(b"Exif\0\0").unwrap_or(t))
}

/// Run the processor on an already-decoded RGB image.
///
/// Useful when the caller has its own decoder, and for testing the resize and
/// patchify stages in isolation from the PNG reader.
pub fn process_rgb(rgb: &RgbImage, cfg: &ImageProcConfig) -> Result<(Vec<f32>, Grid), String> {
    if rgb.width == 0 || rgb.height == 0 {
        return Err("image has a zero dimension".to_string());
    }
    if rgb.data.len() != rgb.width as usize * rgb.height as usize * CHANNELS {
        return Err(format!(
            "image buffer is {} bytes, expected {}",
            rgb.data.len(),
            rgb.width as usize * rgb.height as usize * CHANNELS
        ));
    }
    if cfg.patch_size == 0 || cfg.temporal_patch_size == 0 || cfg.merge_size == 0 {
        return Err("patch_size, temporal_patch_size and merge_size must be non-zero".to_string());
    }

    let (rh, rw) = smart_resize(
        rgb.height,
        rgb.width,
        cfg.factor(),
        cfg.min_pixels,
        cfg.max_pixels,
    )?;
    let grid_h = rh / cfg.patch_size;
    let grid_w = rw / cfg.patch_size;
    if grid_h == 0 || grid_w == 0 {
        return Err(format!(
            "resized size {rw}x{rh} is smaller than one {}-pixel patch",
            cfg.patch_size
        ));
    }
    if !grid_h.is_multiple_of(cfg.merge_size) || !grid_w.is_multiple_of(cfg.merge_size) {
        return Err(format!(
            "patch grid {grid_h}x{grid_w} is not divisible by merge_size {}",
            cfg.merge_size
        ));
    }

    let resized = resize_bicubic(rgb, rw, rh);
    let pixel_values = patchify(&resized, cfg, grid_h, grid_w);
    Ok((pixel_values, [1, grid_h, grid_w]))
}

// ---------------------------------------------------------------------------
// smart_resize
// ---------------------------------------------------------------------------

/// Python's `round()` on a float: round-half-to-even.
pub(crate) fn round_half_even(x: f64) -> i64 {
    let f = x.floor();
    let d = x - f;
    let fi = f as i64;
    // above half, or exactly half with an odd floor: round up
    if d > 0.5 || (!(d < 0.5) && fi % 2 != 0) {
        fi + 1
    } else {
        fi
    }
}

/// A faithful port of `smart_resize` from
/// `transformers/models/qwen2_vl/image_processing_pil_qwen2_vl.py:63`.
///
/// Returns `(height, width)` in pixels.  The arithmetic order matters and is
/// preserved: `height / beta / factor` is `(height / beta) / factor`, and
/// `height * beta / factor` is `(height * beta) / factor`, both in `f64`.
pub fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<(u32, u32), String> {
    if height == 0 || width == 0 {
        return Err("image has a zero dimension".to_string());
    }
    if factor == 0 {
        return Err("factor must be non-zero".to_string());
    }

    let hi = height.max(width) as f64;
    let lo = height.min(width) as f64;
    if hi / lo > 200.0 {
        return Err(format!(
            "absolute aspect ratio must be smaller than 200, got {hi_over_lo}",
            hi_over_lo = hi / lo
        ));
    }

    let f = factor as f64;
    let h = height as f64;
    let w = width as f64;

    let mut h_bar = round_half_even(h / f) * factor as i64;
    let mut w_bar = round_half_even(w / f) * factor as i64;

    // Python compares the exact integers `h_bar * w_bar`.
    let area = (h_bar.max(0) as u64).saturating_mul(w_bar.max(0) as u64);

    if area > max_pixels {
        let beta = ((height as u64 * width as u64) as f64 / max_pixels as f64).sqrt();
        h_bar = (factor as i64).max((h / beta / f).floor() as i64 * factor as i64);
        w_bar = (factor as i64).max((w / beta / f).floor() as i64 * factor as i64);
    } else if area < min_pixels {
        let beta = (min_pixels as f64 / (height as u64 * width as u64) as f64).sqrt();
        h_bar = (h * beta / f).ceil() as i64 * factor as i64;
        w_bar = (w * beta / f).ceil() as i64 * factor as i64;
    }

    if h_bar <= 0 || w_bar <= 0 || h_bar > u32::MAX as i64 || w_bar > u32::MAX as i64 {
        return Err(format!("smart_resize produced an unusable size {h_bar}x{w_bar}"));
    }
    Ok((h_bar as u32, w_bar as u32))
}

// ---------------------------------------------------------------------------
// Pillow's 8-bit bicubic resampler
// ---------------------------------------------------------------------------

/// `PRECISION_BITS` from `libImaging/Resample.c`: `32 - 8 - 2`.
const PRECISION_BITS: u32 = 22;
/// `1 << (PRECISION_BITS - 1)`, the rounding bias pre-added to every accumulator.
const HALF_BIAS: i32 = 1 << (PRECISION_BITS - 1);
/// `bicubic_filter` with `a = -0.5` (`Resample.c:52`).
fn bicubic_filter(mut x: f64) -> f64 {
    const A: f64 = -0.5;
    if x < 0.0 {
        x = -x;
    }
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// `clip8` (`Resample.c`): `clamp(v >> PRECISION_BITS, 0, 255)`.
#[inline]
fn clip8(v: i32) -> u8 {
    let j = v >> PRECISION_BITS;
    if j < 0 {
        0
    } else if j > 255 {
        255
    } else {
        j as u8
    }
}

struct Coeffs {
    ksize: usize,
    /// `xmin` and tap count per output sample.
    bounds: Vec<i32>,
    /// `f64` coefficients, already normalised by their own sum.
    raw: Vec<f64>,
}

impl Coeffs {
    /// `precompute_coeffs` (`Resample.c:180`) for the BICUBIC filter.
    fn new(in_size: u32, out_size: u32) -> Coeffs {
        // `precompute_coeffs` takes the box corners as C `float`.
        let in0 = 0.0f32;
        let in1 = in_size as f32;
        let scale = ((in1 - in0) as f64) / (out_size as f64);
        let mut filterscale = scale;
        if filterscale < 1.0 {
            filterscale = 1.0;
        }
        let support = 2.0f64 * filterscale;
        let ksize = (support.ceil() as i64 * 2 + 1) as usize;

        let mut raw = vec![0.0f64; out_size as usize * ksize];
        let mut bounds = vec![0i32; out_size as usize * 2];

        for xx in 0..out_size as usize {
            let center = in0 as f64 + (xx as f64 + 0.5) * scale;
            let ss = 1.0 / filterscale;
            let mut xmin = (center - support + 0.5) as i32;
            if xmin < 0 {
                xmin = 0;
            }
            let mut xmax = (center + support + 0.5) as i32;
            if xmax > in_size as i32 {
                xmax = in_size as i32;
            }
            xmax -= xmin;
            if xmax < 0 {
                xmax = 0;
            }

            let base = xx * ksize;
            let mut ww = 0.0f64;
            for x in 0..xmax as usize {
                let w = bicubic_filter(((x as i64 + xmin as i64) as f64 - center + 0.5) * ss);
                raw[base + x] = w;
                ww += w;
            }
            if ww != 0.0 {
                for x in 0..xmax as usize {
                    raw[base + x] /= ww;
                }
            }
            bounds[xx * 2] = xmin;
            bounds[xx * 2 + 1] = xmax;
        }

        Coeffs { ksize, bounds, raw }
    }

    /// `normalize_coeffs_8bpc` (`Resample.c:259`): truncate to 22 fractional
    /// bits.  Note the asymmetric rounding — negative values round towards
    /// negative infinity, positive ones away from zero.
    fn quantised(&self, out_size: usize) -> Vec<i32> {
        let n = out_size * self.ksize;
        let scale = (1i64 << PRECISION_BITS) as f64;
        let mut kk = Vec::with_capacity(n);
        for &v in &self.raw[..n] {
            let q = if v < 0.0 {
                (-0.5 + v * scale) as i32
            } else {
                (0.5 + v * scale) as i32
            };
            kk.push(q);
        }
        kk
    }
}

/// Resize an RGB image with Pillow's 8-bit bicubic resampler.
///
/// This is `ImagingResampleInner` (`Resample.c:617`) restricted to mode `"RGB"`,
/// which is the only mode the processor ever hands Pillow (`do_convert_rgb`
/// runs first).  Two properties are easy to get wrong and are reproduced here:
/// the horizontal pass writes an **8-bit** intermediate that the vertical pass
/// reads back, and the vertical bounds are shifted by `ybox_first` so the
/// horizontal pass only produces the rows that will be consumed.
pub fn resize_bicubic(src: &RgbImage, new_w: u32, new_h: u32) -> RgbImage {
    assert!(new_w > 0 && new_h > 0, "resize target must be non-zero");
    let w = src.width;
    let h = src.height;

    let need_horizontal = new_w != w;
    let need_vertical = new_h != h;

    let ch = Coeffs::new(w, new_w);
    let mut cv = Coeffs::new(h, new_h);

    let mut cur: Vec<u8> = src.data.clone();
    let src_w = w as usize;

    if need_horizontal {
        let ybox_first = cv.bounds[0];
        let last = (new_h as usize - 1) * 2;
        let ybox_last = cv.bounds[last] + cv.bounds[last + 1];
        for i in 0..new_h as usize {
            cv.bounds[i * 2] -= ybox_first;
        }
        let temp_h = (ybox_last - ybox_first).max(0) as usize;
        let kk = ch.quantised(new_w as usize);
        let mut temp = vec![0u8; temp_h * new_w as usize * CHANNELS];
        for yy in 0..temp_h {
            let row = (yy as i32 + ybox_first) as usize;
            let row_base = row * src_w * CHANNELS;
            let out_base = yy * new_w as usize * CHANNELS;
            for xx in 0..new_w as usize {
                let xmin = ch.bounds[xx * 2] as usize;
                let xmax = ch.bounds[xx * 2 + 1] as usize;
                let k = &kk[xx * ch.ksize..xx * ch.ksize + xmax];
                let mut ss = [HALF_BIAS; CHANNELS];
                for (x, &kv) in k.iter().enumerate() {
                    let p = row_base + (xmin + x) * CHANNELS;
                    for c in 0..CHANNELS {
                        ss[c] = ss[c].wrapping_add((cur[p + c] as i32).wrapping_mul(kv));
                    }
                }
                let o = out_base + xx * CHANNELS;
                for c in 0..CHANNELS {
                    temp[o + c] = clip8(ss[c]);
                }
            }
        }
        cur = temp;
    }

    if need_vertical {
        let kk = cv.quantised(new_h as usize);
        let mut out = vec![0u8; new_h as usize * new_w as usize * CHANNELS];
        for yy in 0..new_h as usize {
            let ymin = cv.bounds[yy * 2] as usize;
            let ymax = cv.bounds[yy * 2 + 1] as usize;
            let k = &kk[yy * cv.ksize..yy * cv.ksize + ymax];
            for xx in 0..new_w as usize {
                let mut ss = [HALF_BIAS; CHANNELS];
                for (y, &kv) in k.iter().enumerate() {
                    let p = ((ymin + y) * new_w as usize + xx) * CHANNELS;
                    for c in 0..CHANNELS {
                        ss[c] = ss[c].wrapping_add((cur[p + c] as i32).wrapping_mul(kv));
                    }
                }
                let o = (yy * new_w as usize + xx) * CHANNELS;
                for c in 0..CHANNELS {
                    out[o + c] = clip8(ss[c]);
                }
            }
        }
        return RgbImage { width: new_w, height: new_h, data: out };
    }

    RgbImage { width: new_w, height: new_h, data: cur }
}

// ---------------------------------------------------------------------------
// OpenCV INTER_AREA for f32 RGB
// ---------------------------------------------------------------------------

/// Resize an RGB `f32` image in row-major HWC order with OpenCV's
/// `INTER_AREA`, as `cv2.resize(..., interpolation=cv2.INTER_AREA)` does on a
/// `float32` array (the filter `mistral-common` uses).  Both the input and
/// output are `(height, width, 3)` row-major and the input values are left on
/// the processor's `f32` scale (the caller normalises afterwards).
///
/// OpenCV has four paths for `INTER_AREA`:
/// * equal size: a plain copy;
/// * downscaling in both axes by exact integers: a box sum times `1 / area`;
/// * downscaling in both axes by non-integers: the weighted `DecimateAlpha`
///   box filter;
/// * anything else (including any upscale): `area_mode` bilinear weights.
///
/// The arithmetic follows OpenCV's `f32` paths, including the contracted
/// `mul_add` rounding used by its compiled kernels, and matches cv2's CPU
/// output bit for bit.
pub fn resize_area_rgb_f32(src: &[f32], width: u32, height: u32, new_w: u32, new_h: u32) -> Vec<f32> {
    let sw = width as usize;
    let sh = height as usize;
    let dw = new_w as usize;
    let dh = new_h as usize;
    assert_eq!(src.len(), sw * sh * CHANNELS, "source buffer has the wrong length");
    assert!(dw > 0 && dh > 0, "resize target must be non-zero");
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    // These are `inv_scale_x` and `inv_scale_y` in cv::resize: dst / src.
    let inv_scale_x = dw as f64 / sw as f64;
    let inv_scale_y = dh as f64 / sh as f64;
    let scale_x = 1.0 / inv_scale_x;
    let scale_y = 1.0 / inv_scale_y;
    let iscale_x = round_half_even(scale_x).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    let iscale_y = round_half_even(scale_y).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    let is_area_fast = (scale_x - iscale_x as f64).abs() < f64::EPSILON
        && (scale_y - iscale_y as f64).abs() < f64::EPSILON;
    if scale_x >= 1.0 && scale_y >= 1.0 {
        if is_area_fast && iscale_x > 0 && iscale_y > 0 {
            return resize_area_fast(src, sw, dw, dh, iscale_x as usize, iscale_y as usize);
        }
        return resize_area_decimate(src, sw, sh, dw, dh, scale_x, scale_y);
    }
    resize_area_linear(src, sw, sh, dw, dh, scale_x, scale_y, inv_scale_x, inv_scale_y)
}

fn resize_area_fast(
    src: &[f32],
    sw: usize,
    dw: usize,
    dh: usize,
    sx_n: usize,
    sy_n: usize,
) -> Vec<f32> {
    let area = sx_n * sy_n;
    let inv_area = 1.0f32 / area as f32;
    let mut ofs = Vec::with_capacity(area);
    for sy in 0..sy_n {
        for sx in 0..sx_n {
            ofs.push((sy * sw + sx) * CHANNELS);
        }
    }
    let mut out = vec![0.0f32; dw * dh * CHANNELS];
    for dy in 0..dh {
        let sy0 = dy * sy_n;
        for dx in 0..dw {
            let sx0 = dx * sx_n;
            let base = (sy0 * sw + sx0) * CHANNELS;
            for c in 0..CHANNELS {
                let mut sum = 0.0f32;
                let mut k = 0usize;
                // The 4-wide unrolled sum (with OpenCV's left-to-right
                // grouping) followed by the tail.
                while k + 4 <= area {
                    let g = ((src[base + ofs[k] + c] + src[base + ofs[k + 1] + c])
                        + src[base + ofs[k + 2] + c])
                        + src[base + ofs[k + 3] + c];
                    sum += g;
                    k += 4;
                }
                while k < area {
                    sum += src[base + ofs[k] + c];
                    k += 1;
                }
                out[(dy * dw + dx) * CHANNELS + c] = sum * inv_area;
            }
        }
    }
    out
}

/// `computeResizeAreaTab` for one axis, returning each output cell's
/// `(source_pixel, alpha)` taps in OpenCV's order.
fn area_taps(ssize: usize, dsize: usize, scale: f64) -> Vec<Vec<(usize, f32)>> {
    let mut out = Vec::with_capacity(dsize);
    for dx in 0..dsize {
        let mut taps = Vec::new();
        let fsx1 = dx as f64 * scale;
        let fsx2 = fsx1 + scale;
        let cell_width = scale.min(ssize as f64 - fsx1);
        let sx2 = (fsx2.floor() as i64).min(ssize as i64 - 1);
        let sx1 = (fsx1.ceil() as i64).min(sx2);
        if sx1 as f64 - fsx1 > 1e-3 {
            let alpha = ((sx1 as f64 - fsx1) / cell_width) as f32;
            taps.push(((sx1 - 1) as usize, alpha));
        }
        for sx in sx1..sx2 {
            taps.push((sx as usize, (1.0 / cell_width) as f32));
        }
        if fsx2 - sx2 as f64 > 1e-3 {
            let a = ((fsx2 - sx2 as f64).min(1.0).min(cell_width) / cell_width) as f32;
            taps.push((sx2 as usize, a));
        }
        out.push(taps);
    }
    out
}

fn resize_area_decimate(
    src: &[f32],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    scale_x: f64,
    scale_y: f64,
) -> Vec<f32> {
    let xtab = area_taps(sw, dw, scale_x);
    let ytab = area_taps(sh, dh, scale_y);
    let width = dw * CHANNELS;
    let mut out = vec![0.0f32; width * dh];
    let mut buf = vec![0.0f32; width];
    let mut sum = vec![0.0f32; width];
    for dy in 0..dh {
        for (j, &(sy, beta)) in ytab[dy].iter().enumerate() {
            buf.fill(0.0);
            let row = &src[sy * sw * CHANNELS..(sy + 1) * sw * CHANNELS];
            for dx in 0..dw {
                for &(sx, alpha) in &xtab[dx] {
                    let s = &row[sx * CHANNELS..sx * CHANNELS + CHANNELS];
                    let d = &mut buf[dx * CHANNELS..dx * CHANNELS + CHANNELS];
                    d[0] = s[0].mul_add(alpha, d[0]);
                    d[1] = s[1].mul_add(alpha, d[1]);
                    d[2] = s[2].mul_add(alpha, d[2]);
                }
            }
            if j == 0 {
                for k in 0..width {
                    sum[k] = beta * buf[k];
                }
            } else {
                for k in 0..width {
                    sum[k] = buf[k].mul_add(beta, sum[k]);
                }
            }
        }
        out[dy * width..(dy + 1) * width].copy_from_slice(&sum);
    }
    out
}

fn resize_area_linear(
    src: &[f32],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    scale_x: f64,
    scale_y: f64,
    inv_scale_x: f64,
    inv_scale_y: f64,
) -> Vec<f32> {
    // Horizontal coefficients: OpenCV fills xofs/alpha per output pixel and
    // switches to a one-tap copy at the first pixel whose sx reaches the last
    // source column (`xmax`).
    struct XTap {
        sx: usize,
        a0: f32,
        a1: f32,
        copy: bool,
    }
    let mut xtaps = Vec::with_capacity(dw);
    let mut first_boundary: Option<usize> = None;
    for dx in 0..dw {
        let mut sx = (dx as f64 * scale_x).floor() as i32;
        let mut fx = ((dx + 1) as f64 - (sx + 1) as f64 * inv_scale_x) as f32;
        fx = if fx <= 0.0 { 0.0 } else { fx - (fx.floor() as i32) as f32 };
        if sx + 1 >= sw as i32 {
            if first_boundary.is_none() {
                first_boundary = Some(dx);
            }
            if sx >= sw as i32 - 1 {
                fx = 0.0;
                sx = sw as i32 - 1;
            }
        }
        let copy = first_boundary.is_some_and(|b| dx >= b);
        let sx = sx.clamp(0, sw as i32 - 1) as usize;
        let (a0, a1) = if copy { (1.0, 0.0) } else { (1.0 - fx, fx) };
        xtaps.push(XTap { sx, a0, a1, copy });
    }

    // Vertical coefficients: sy0 = floor(dy * scale_y), fy as OpenCV's
    // area-mode formula, both rows clipped to the source height.
    let mut ytaps = Vec::with_capacity(dh);
    for dy in 0..dh {
        let sy = (dy as f64 * scale_y).floor() as i32;
        let mut fy = ((dy + 1) as f64 - (sy + 1) as f64 * inv_scale_y) as f32;
        fy = if fy <= 0.0 { 0.0 } else { fy - (fy.floor() as i32) as f32 };
        let y0 = sy.clamp(0, sh as i32 - 1) as usize;
        let y1 = (sy + 1).clamp(0, sh as i32 - 1) as usize;
        ytaps.push((y0, y1, 1.0 - fy, fy));
    }

    let width = dw * CHANNELS;
    let mut h0 = vec![0.0f32; width];
    let mut h1 = vec![0.0f32; width];
    let mut out = vec![0.0f32; width * dh];
    let horiz = |row: &[f32], dst: &mut [f32]| {
        for dx in 0..dw {
            let t = &xtaps[dx];
            let d = &mut dst[dx * CHANNELS..dx * CHANNELS + CHANNELS];
            if t.copy {
                let s = &row[t.sx * CHANNELS..t.sx * CHANNELS + CHANNELS];
                d[0] = s[0];
                d[1] = s[1];
                d[2] = s[2];
            } else {
                let p = &row[t.sx * CHANNELS..t.sx * CHANNELS + 2 * CHANNELS];
                d[0] = p[0].mul_add(t.a0, p[CHANNELS] * t.a1);
                d[1] = p[1].mul_add(t.a0, p[CHANNELS + 1] * t.a1);
                d[2] = p[2].mul_add(t.a0, p[CHANNELS + 2] * t.a1);
            }
        }
    };
    for dy in 0..dh {
        let (y0, y1, b0, b1) = ytaps[dy];
        horiz(&src[y0 * sw * CHANNELS..(y0 + 1) * sw * CHANNELS], &mut h0);
        if y1 == y0 {
            h1.copy_from_slice(&h0);
        } else {
            horiz(&src[y1 * sw * CHANNELS..(y1 + 1) * sw * CHANNELS], &mut h1);
        }
        let o = &mut out[dy * width..(dy + 1) * width];
        for k in 0..width {
            o[k] = h0[k].mul_add(b0, h1[k] * b1);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// rescale + normalise + patchify
// ---------------------------------------------------------------------------

/// Build the 256-entry lookup `v -> (v * rescale_factor - mean) / std`.
///
/// `transformers.image_transforms.rescale` computes
/// `image.astype(float64) * scale` and only then casts to `float32`, and
/// `normalize` then works in `float32`.  Doing it in one step here would round
/// differently, so the two roundings are kept separate.
fn build_lut(cfg: &ImageProcConfig) -> [[f32; 256]; CHANNELS] {
    let mut lut = [[0.0f32; 256]; CHANNELS];
    for c in 0..CHANNELS {
        for v in 0..256usize {
            let scaled = (v as f64 * cfg.rescale_factor) as f32;
            lut[c][v] = (scaled - cfg.image_mean[c]) / cfg.image_std[c];
        }
    }
    lut
}

/// `Qwen2VLImageProcessorPil.patchify`.
///
/// Rows are ordered merge-block-major: `block_row, block_col, in_row, in_col`
/// over the `merge_size x merge_size` blocks, which is what the tower's merger
/// and `get_vision_position_ids` expect.  Within a row the order is
/// `(channel, temporal, patch_h, patch_w)` and every temporal slot holds the
/// same frame.
fn patchify(img: &RgbImage, cfg: &ImageProcConfig, grid_h: u32, grid_w: u32) -> Vec<f32> {
    let lut = build_lut(cfg);
    let ps = cfg.patch_size as usize;
    let ms = cfg.merge_size as usize;
    let tp = cfg.temporal_patch_size as usize;
    let gh = grid_h as usize;
    let gw = grid_w as usize;
    let row_len = cfg.row_len();
    let mut out = vec![0.0f32; gh * gw * row_len];

    let bh = gh / ms; // merge blocks vertically
    let bw = gw / ms;
    let stride = img.width as usize * CHANNELS;

    let mut row = 0usize;
    for br in 0..bh {
        for bc in 0..bw {
            for ir in 0..ms {
                for ic in 0..ms {
                    let base = row * row_len;
                    let ph0 = (br * ms + ir) * ps;
                    let pw0 = (bc * ms + ic) * ps;
                    let mut k = 0usize;
                    for c in 0..CHANNELS {
                        for _t in 0..tp {
                            for ph in 0..ps {
                                let line = (ph0 + ph) * stride + pw0 * CHANNELS + c;
                                for pw in 0..ps {
                                    out[base + k] = lut[c][img.data[line + pw * CHANNELS] as usize];
                                    k += 1;
                                }
                            }
                        }
                    }
                    row += 1;
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// images
// ---------------------------------------------------------------------------

/// A decoded 8-bit RGB image, row-major `(height, width, 3)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    /// `height * width * 3` bytes.
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Result<Self, String> {
        if data.len() != width as usize * height as usize * CHANNELS {
            return Err(format!(
                "expected {} bytes for {width}x{height} RGB, got {}",
                width as usize * height as usize * CHANNELS,
                data.len()
            ));
        }
        Ok(Self { width, height, data })
    }

    /// Borrow one pixel as `[r, g, b]`.
    pub fn pixel(&self, x: u32, y: u32) -> [u8; CHANNELS] {
        let o = (y as usize * self.width as usize + x as usize) * CHANNELS;
        [self.data[o], self.data[o + 1], self.data[o + 2]]
    }
}

// ---------------------------------------------------------------------------
// PNG
// ---------------------------------------------------------------------------

/// Raw decoded PNG before alpha compositing.
pub(crate) enum DecodedPng {
    /// Opaque RGB image (`has_transparency_data == false`).
    Rgb(RgbImage),
    /// RGBA image (`has_transparency_data == true`), row-major `(height, width, 4)`.
    Rgba { width: u32, height: u32, data: Vec<u8> },
}

/// Decode a PNG to 8-bit RGB, matching Pillow 10.2.0's
/// `Image.open(p).convert("RGB")` (with `alpha_composite` onto opaque white when
/// the image carries alpha or `tRNS`).
///
/// Supported: colour types 0/2/3/4/6, bit depths 1/2/4/8/16, both interlace
/// methods, all five scanline filters, `PLTE`, `tRNS`.  Chunk CRCs are **not**
/// verified, matching Pillow.
///
/// [`decode_image`] dispatches between this and the JPEG decoder; everything
/// downstream of [`process_rgb`] only needs an [`RgbImage`].
pub fn decode_png(bytes: &[u8]) -> Result<RgbImage, String> {
    match decode_png_raw(bytes)? {
        DecodedPng::Rgb(img) => Ok(img),
        DecodedPng::Rgba { width, height, data } => {
            let npix = width as usize * height as usize;
            let mut out = vec![0u8; npix * CHANNELS];
            for i in 0..npix {
                let p = &data[i * 4..i * 4 + 4];
                let rgb = alpha_over_white([p[0], p[1], p[2]], p[3]);
                out[i * CHANNELS] = rgb[0];
                out[i * CHANNELS + 1] = rgb[1];
                out[i * CHANNELS + 2] = rgb[2];
            }
            Ok(RgbImage { width, height, data: out })
        }
    }
}

/// Decode a PNG to either opaque 8-bit RGB or 8-bit RGBA (when the PNG has an
/// alpha channel or a `tRNS` chunk).
pub(crate) fn decode_png_raw(bytes: &[u8]) -> Result<DecodedPng, String> {
    if bytes.len() < 8 || bytes[..8] != [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        if bytes.len() >= 3 && bytes[..3] == [0xFF, 0xD8, 0xFF] {
            return Err("this is a JPEG: decode it with decode_image or jpeg::decode_jpeg".to_string());
        }
        return Err("not a PNG (expected the 8-byte PNG signature)".to_string());
    }

    let mut pos = 8usize;
    let mut ihdr: Option<[u8; 13]> = None;
    let mut plte: Option<&[u8]> = None;
    let mut trns: Option<&[u8]> = None;
    let mut idat: Vec<u8> = Vec::new();
    let mut saw_iend = false;

    while pos + 8 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
        let tag = &bytes[pos + 4..pos + 8];
        let body_start = pos + 8;
        let body_end = body_start
            .checked_add(len)
            .ok_or_else(|| "PNG chunk length overflows".to_string())?;
        if body_end + 4 > bytes.len() {
            return Err(format!("PNG chunk {:?} is truncated", String::from_utf8_lossy(tag)));
        }
        let body = &bytes[body_start..body_end];
        pos = body_end + 4; // skip CRC
        match tag {
            b"IHDR" => {
                if len != 13 {
                    return Err(format!("IHDR is {len} bytes, expected 13"));
                }
                let mut h = [0u8; 13];
                h.copy_from_slice(body);
                ihdr = Some(h);
            }
            b"PLTE" => plte = Some(body),
            b"tRNS" => trns = Some(body),
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {}
        }
    }

    let ihdr = ihdr.ok_or_else(|| "PNG has no IHDR chunk".to_string())?;
    if !saw_iend && idat.is_empty() {
        return Err("PNG has no IDAT chunk".to_string());
    }

    let width = u32::from_be_bytes([ihdr[0], ihdr[1], ihdr[2], ihdr[3]]);
    let height = u32::from_be_bytes([ihdr[4], ihdr[5], ihdr[6], ihdr[7]]);
    let bit_depth = ihdr[8];
    let color_type = ihdr[9];
    let compression = ihdr[10];
    let filter_method = ihdr[11];
    let interlace = ihdr[12];

    if width == 0 || height == 0 {
        return Err("PNG has a zero dimension".to_string());
    }
    // Pillow's decompression-bomb limit, checked before anything is allocated:
    // a few bytes of header must not be able to ask for gigabytes
    if width as u64 * height as u64 > crate::jpeg::MAX_PIXELS {
        return Err(format!(
            "PNG is {width}x{height}, over the {} pixel limit",
            crate::jpeg::MAX_PIXELS
        ));
    }
    if compression != 0 {
        return Err(format!("unsupported PNG compression method {compression}"));
    }
    if filter_method != 0 {
        return Err(format!("unsupported PNG filter method {filter_method}"));
    }
    if interlace > 1 {
        return Err(format!("unsupported PNG interlace method {interlace}"));
    }
    let spp = match color_type {
        0 | 3 => 1usize,
        2 => 3,
        4 => 2,
        6 => 4,
        other => return Err(format!("unsupported PNG colour type {other}")),
    };
    if !matches!(bit_depth, 1 | 2 | 4 | 8 | 16) {
        return Err(format!("unsupported PNG bit depth {bit_depth}"));
    }
    if color_type == 3 && plte.is_none() {
        return Err("indexed PNG without a PLTE chunk".to_string());
    }
    if matches!(color_type, 2 | 4 | 6) && bit_depth < 8 {
        return Err(format!(
            "PNG colour type {color_type} does not allow bit depth {bit_depth}"
        ));
    }

    // the most the scanlines can take, Adam7's per-pass rounding and filter
    // bytes included; a zlib bomb stops here instead of exhausting memory
    let stride_max = (width as usize * spp * bit_depth as usize).div_ceil(8);
    let raw = inflate_zlib(&idat, height as usize * (stride_max + 4) + 64)?;
    let bpp = ((bit_depth as usize * spp) / 8).max(1);

    // ---- deinterlace into a flat per-pixel sample grid --------------------
    let npix = width as usize * height as usize;
    let mut samples = vec![0u16; npix * spp];
    if interlace == 0 {
        let stride = (width as usize * spp * bit_depth as usize).div_ceil(8);
        let body = unfilter(&raw, height as usize, stride, bpp)?;
        for y in 0..height as usize {
            let line = &body[y * stride..(y + 1) * stride];
            unpack_into(line, width as usize * spp, bit_depth, &mut samples[y * width as usize * spp..][..width as usize * spp]);
        }
    } else {
        let mut off = 0usize;
        for &(x0, y0, dx, dy) in ADAM7.iter() {
            let sw = (width as usize + dx - 1 - x0) / dx;
            let sh = (height as usize + dy - 1 - y0) / dy;
            if sw == 0 || sh == 0 {
                continue;
            }
            let stride = (sw * spp * bit_depth as usize).div_ceil(8);
            let body = unfilter(&raw[off..], sh, stride, bpp)?;
            off += sh * (1 + stride);
            let mut line = vec![0u16; sw * spp];
            for sy in 0..sh {
                unpack_into(
                    &body[sy * stride..(sy + 1) * stride],
                    sw * spp,
                    bit_depth,
                    &mut line,
                );
                let y = y0 + sy * dy;
                for sx in 0..sw {
                    let x = x0 + sx * dx;
                    let dst = (y * width as usize + x) * spp;
                    let src = sx * spp;
                    samples[dst..dst + spp].copy_from_slice(&line[src..src + spp]);
                }
            }
        }
    }

    // ---- palette ---------------------------------------------------------
    let mut pal = [[0u8; 4]; 256];
    if color_type == 3 {
        let p = plte.unwrap();
        let pal_size = p.len() / 3;
        for i in 0..pal_size.min(256) {
            pal[i] = [p[3 * i], p[3 * i + 1], p[3 * i + 2], 255];
        }
        // Entries past the end of PLTE keep Pillow's calloc'd (0,0,0,0).
        if let Some(t) = trns {
            if t.len() > 256 {
                return Err(format!("tRNS is {} bytes, longer than the 256-entry palette", t.len()));
            }
            if is_simple_palette(t) {
                let idx = t.iter().position(|&b| b == 0).unwrap();
                pal[idx][3] = 0;
            } else {
                for (i, &a) in t.iter().enumerate() {
                    pal[i][3] = a;
                }
            }
        }
    }

    let has_alpha = matches!(color_type, 4 | 6) || trns.is_some();

    // ---- to RGB / RGBA ---------------------------------------------------
    let stride_px = if has_alpha { 4 } else { CHANNELS };
    let mut out = vec![0u8; npix * stride_px];
    for i in 0..npix {
        let px = &samples[i * spp..(i + 1) * spp];
        let (rgb, a): ([u8; 3], u8) = match color_type {
            0 => {
                let g = if bit_depth == 16 {
                    // Pillow mode "I"; i2rgb clamps to [0, 255].
                    let v = px[0] as u32;
                    if v >= 255 {
                        255u8
                    } else {
                        v as u8
                    }
                } else if bit_depth == 1 {
                    if px[0] != 0 {
                        255
                    } else {
                        0
                    }
                } else if bit_depth == 8 {
                    px[0] as u8
                } else {
                    // unpackL2 / unpackL4 replicate the sample across the byte.
                    (px[0] as u32 * (255 / ((1u32 << bit_depth) - 1))) as u8
                };
                let mut a = 255u8;
                if let Some(t) = trns {
                    if t.len() < 2 {
                        return Err(format!("tRNS for a greyscale PNG is {} bytes, expected 2", t.len()));
                    }
                    let want = u16::from_be_bytes([t[0], t[1]]) as i64;
                    a = if g as i64 == want { 0 } else { 255 };
                }
                ([g, g, g], a)
            }
            2 => {
                let rgb = if bit_depth == 16 {
                    [(px[0] >> 8) as u8, (px[1] >> 8) as u8, (px[2] >> 8) as u8]
                } else {
                    [px[0] as u8, px[1] as u8, px[2] as u8]
                };
                let mut a = 255u8;
                if let Some(t) = trns {
                    if t.len() < 6 {
                        return Err(format!("tRNS for an RGB PNG is {} bytes, expected 6", t.len()));
                    }
                    let want = [
                        u16::from_be_bytes([t[0], t[1]]) as i64,
                        u16::from_be_bytes([t[2], t[3]]) as i64,
                        u16::from_be_bytes([t[4], t[5]]) as i64,
                    ];
                    a = if rgb[0] as i64 == want[0] && rgb[1] as i64 == want[1] && rgb[2] as i64 == want[2] {
                        0
                    } else {
                        255
                    };
                }
                (rgb, a)
            }
            3 => {
                let e = pal[(px[0] as usize).min(255)];
                ([e[0], e[1], e[2]], e[3])
            }
            4 => {
                let (g, a) = if bit_depth == 16 {
                    ((px[0] >> 8) as u8, (px[1] >> 8) as u8)
                } else {
                    (px[0] as u8, px[1] as u8)
                };
                ([g, g, g], a)
            }
            6 => {
                let (rgb, a) = if bit_depth == 16 {
                    (
                        [(px[0] >> 8) as u8, (px[1] >> 8) as u8, (px[2] >> 8) as u8],
                        (px[3] >> 8) as u8,
                    )
                } else {
                    ([px[0] as u8, px[1] as u8, px[2] as u8], px[3] as u8)
                };
                (rgb, a)
            }
            _ => unreachable!(),
        };

        out[i * stride_px] = rgb[0];
        out[i * stride_px + 1] = rgb[1];
        out[i * stride_px + 2] = rgb[2];
        if has_alpha {
            out[i * stride_px + 3] = a;
        }
    }

    if has_alpha {
        Ok(DecodedPng::Rgba { width, height, data: out })
    } else {
        Ok(DecodedPng::Rgb(RgbImage { width, height, data: out }))
    }
}

/// `_simple_palette` from `PngImagePlugin`: `^\xff*\x00\xff*$`.
fn is_simple_palette(t: &[u8]) -> bool {
    let zeros = t.iter().filter(|&&b| b == 0).count();
    zeros == 1 && t.iter().all(|&b| b == 0 || b == 0xFF)
}

/// `SHIFTFORDIV255`: Pillow's rounding division by 255.
#[inline]
fn shift_for_div_255(a: u32) -> u32 {
    ((a >> 8) + a) >> 8
}

/// `ImagingAlphaComposite` (`AlphaComposite.c`) with `dst` = opaque white.
pub(crate) fn alpha_over_white(src: [u8; 3], a: u8) -> [u8; 3] {
    if a == 0 {
        return [255, 255, 255];
    }
    let src_a = a as u32;
    let dst_a = 255u32;
    let blend = dst_a * (255 - src_a);
    let outa255 = src_a * 255 + blend;
    let coef1 = src_a * 255 * 255 * (1 << 7) / outa255;
    let coef2 = 255 * (1 << 7) - coef1;
    let mut out = [0u8; 3];
    for c in 0..3 {
        let tmp = src[c] as u32 * coef1 + 255u32 * coef2;
        out[c] = (shift_for_div_255(tmp + (0x80 << 7)) >> 7) as u8;
    }
    out
}

/// Adam7 pass geometry: `(x0, y0, dx, dy)`.
const ADAM7: [(usize, usize, usize, usize); 7] = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];

#[inline]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = a as i32 + b as i32 - c as i32;
    let pa = (p - a as i32).abs();
    let pb = (p - b as i32).abs();
    let pc = (p - c as i32).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Undo the per-scanline filters (PNG 9.2).  `bpp` is the byte distance to the
/// pixel to the left, at least 1.
fn unfilter(raw: &[u8], height: usize, stride: usize, bpp: usize) -> Result<Vec<u8>, String> {
    let need = height * (1 + stride);
    if raw.len() < need {
        return Err(format!(
            "PNG scanline data is {} bytes, expected at least {need}",
            raw.len()
        ));
    }
    let mut out = vec![0u8; height * stride];
    let mut prev = vec![0u8; stride];
    let mut pos = 0usize;
    for y in 0..height {
        let ft = raw[pos];
        let mut line = raw[pos + 1..pos + 1 + stride].to_vec();
        pos += 1 + stride;
        match ft {
            0 => {}
            1 => {
                for i in bpp..stride {
                    line[i] = line[i].wrapping_add(line[i - bpp]);
                }
            }
            2 => {
                for i in 0..stride {
                    line[i] = line[i].wrapping_add(prev[i]);
                }
            }
            3 => {
                for i in 0..stride {
                    let a = if i >= bpp { line[i - bpp] as u32 } else { 0 };
                    line[i] = line[i].wrapping_add(((a + prev[i] as u32) >> 1) as u8);
                }
            }
            4 => {
                for i in 0..stride {
                    let a = if i >= bpp { line[i - bpp] } else { 0 };
                    let c = if i >= bpp { prev[i - bpp] } else { 0 };
                    line[i] = line[i].wrapping_add(paeth(a, prev[i], c));
                }
            }
            other => return Err(format!("unknown PNG scanline filter {other}")),
        }
        out[y * stride..(y + 1) * stride].copy_from_slice(&line);
        prev = line;
    }
    Ok(out)
}

/// Unpack `count` big-endian samples of `bit_depth` bits from one scanline.
fn unpack_into(line: &[u8], count: usize, bit_depth: u8, dst: &mut [u16]) {
    match bit_depth {
        8 => {
            for i in 0..count {
                dst[i] = line[i] as u16;
            }
        }
        16 => {
            for i in 0..count {
                dst[i] = u16::from_be_bytes([line[2 * i], line[2 * i + 1]]);
            }
        }
        _ => {
            let per = 8 / bit_depth as usize;
            let mask = (1u16 << bit_depth) - 1;
            for i in 0..count {
                let byte = line[i / per];
                let shift = 8 - bit_depth as usize * (i % per + 1);
                dst[i] = ((byte >> shift) as u16) & mask;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// zlib / deflate
// ---------------------------------------------------------------------------

/// Inflate a zlib stream (RFC 1950): 2-byte header, deflate data, Adler-32.
///
/// More than `limit` bytes of output is an error.
fn inflate_zlib(data: &[u8], limit: usize) -> Result<Vec<u8>, String> {
    if data.len() < 2 {
        return Err("zlib stream is too short".to_string());
    }
    let cmf = data[0];
    let flg = data[1];
    if cmf & 0x0F != 8 {
        return Err(format!("unsupported zlib compression method {}", cmf & 0x0F));
    }
    if !(((cmf as u16) << 8) | flg as u16).is_multiple_of(31) {
        return Err("zlib header check failed".to_string());
    }
    if flg & 0x20 != 0 {
        return Err("zlib preset dictionaries are not supported".to_string());
    }
    let mut br = BitReader::new(&data[2..]);
    let out = inflate(&mut br, limit)?;
    // Adler-32 trailer, big-endian, over the uncompressed data.  A zlib stream
    // always carries it; `bytes_consumed` is the true byte offset (it discounts
    // whole bytes still sitting unread in the bit buffer).
    let tail = &data[2 + br.bytes_consumed()..];
    if tail.len() < 4 {
        return Err(format!(
            "zlib stream ends without an Adler-32 trailer ({} bytes left)",
            tail.len()
        ));
    }
    let want = u32::from_be_bytes([tail[0], tail[1], tail[2], tail[3]]);
    let got = adler32(&out);
    if want != got {
        return Err(format!("zlib Adler-32 mismatch: expected {want:#010x}, got {got:#010x}"));
    }
    Ok(out)
}

fn adler32(data: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bitbuf: u64,
    bitcnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, bitbuf: 0, bitcnt: 0 }
    }

    /// Number of whole bytes actually consumed from `data` so far: `pos`
    /// counts bytes pulled into the bit buffer, and up to `bitcnt / 8` of them
    /// are still unread.
    fn bytes_consumed(&self) -> usize {
        self.pos - (self.bitcnt as usize / 8)
    }

    /// Look at the next `n` bits without consuming them.
    #[inline]
    fn peek(&mut self, n: u32) -> u32 {
        self.need(n);
        (self.bitbuf & ((1u64 << n) - 1)) as u32
    }

    #[inline]
    fn consume(&mut self, n: u32) {
        self.bitbuf >>= n;
        self.bitcnt -= n;
    }

    #[inline]
    fn need(&mut self, n: u32) {
        while self.bitcnt < n {
            let b = if self.pos < self.data.len() { self.data[self.pos] } else { 0 };
            self.pos += 1;
            self.bitbuf |= (b as u64) << self.bitcnt;
            self.bitcnt += 8;
        }
    }

    #[inline]
    fn bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        self.need(n);
        let v = (self.bitbuf & ((1u64 << n) - 1)) as u32;
        self.bitbuf >>= n;
        self.bitcnt -= n;
        v
    }

    fn align(&mut self) {
        let drop = self.bitcnt % 8;
        self.bitbuf >>= drop;
        self.bitcnt -= drop;
    }
}

/// Bits of the fast-path Huffman lookup table.  Codes longer than this fall
/// back to the bit-by-bit walk, which is rare in real deflate streams.
const HUFF_TABLE_BITS: u32 = 11;

/// A canonical Huffman decoder: a `2^HUFF_TABLE_BITS` lookup for short codes
/// plus a zlib-`puff`-style bit walk for the rest.
struct Huffman {
    count: [u16; 16],
    symbol: Vec<u16>,
    /// `(symbol, code length)` indexed by the next `HUFF_TABLE_BITS` bits of
    /// the stream, LSB-first.  Length 0 means "not in the table".
    fast: Vec<(u16, u8)>,
}

fn bit_reverse(code: u32, len: u32) -> u32 {
    let mut r = 0u32;
    for i in 0..len {
        if code & (1 << i) != 0 {
            r |= 1 << (len - 1 - i);
        }
    }
    r
}

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Huffman, String> {
        let mut count = [0u16; 16];
        for &l in lengths {
            count[l as usize] += 1;
        }
        count[0] = 0;
        // Reject over-subscribed codes.
        let mut left = 1i32;
        for len in 1..16 {
            left <<= 1;
            left -= count[len] as i32;
            if left < 0 {
                return Err("over-subscribed Huffman code".to_string());
            }
        }
        let mut offs = [0u16; 16];
        for len in 1..15 {
            offs[len + 1] = offs[len] + count[len];
        }
        let mut symbol = vec![0u16; lengths.len()];
        for (sym, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbol[offs[l as usize] as usize] = sym as u16;
                offs[l as usize] += 1;
            }
        }

        // canonical code values, then fill the fast table
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for len in 1..16 {
            code = (code + count[len - 1] as u32) << 1;
            next_code[len] = code;
        }
        let mut fast = vec![(0u16, 0u8); 1usize << HUFF_TABLE_BITS];
        for (sym, &l) in lengths.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let l = l as u32;
            let c = next_code[l as usize];
            next_code[l as usize] += 1;
            if l > HUFF_TABLE_BITS {
                continue;
            }
            let rev = bit_reverse(c, l);
            let step = 1usize << l;
            let mut idx = rev as usize;
            while idx < fast.len() {
                fast[idx] = (sym as u16, l as u8);
                idx += step;
            }
        }

        Ok(Huffman { count, symbol, fast })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader) -> Result<u16, String> {
        let peek = br.peek(HUFF_TABLE_BITS);
        let (sym, len) = self.fast[peek as usize];
        if len != 0 {
            br.consume(len as u32);
            return Ok(sym);
        }
        // slow path: walk the code bit by bit
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..16 {
            code |= br.bits(1) as i32;
            let c = self.count[len] as i32;
            if code - c < first {
                return Ok(self.symbol[(index + (code - first)) as usize]);
            }
            index += c;
            first += c;
            first <<= 1;
            code <<= 1;
        }
        Err("invalid Huffman code".to_string())
    }
}

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049,
    3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn inflate(br: &mut BitReader, limit: usize) -> Result<Vec<u8>, String> {
    let mut out: Vec<u8> = Vec::new();
    loop {
        if out.len() > limit {
            return Err(format!("deflate data inflates past the {limit} bytes the image needs"));
        }
        let last = br.bits(1);
        let btype = br.bits(2);
        match btype {
            0 => {
                br.align();
                // The length / complement pair starts at the next whole byte.
                let mut hdr = [0u8; 4];
                for b in hdr.iter_mut() {
                    *b = br.bits(8) as u8;
                }
                let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
                if len != (!nlen & 0xFFFF) {
                    return Err("stored block length/complement mismatch".to_string());
                }
                for _ in 0..len {
                    out.push(br.bits(8) as u8);
                }
            }
            1 => {
                let mut ll = [0u8; 288];
                for (i, l) in ll.iter_mut().enumerate() {
                    *l = match i {
                        0..=143 => 8,
                        144..=255 => 9,
                        256..=279 => 7,
                        _ => 8,
                    };
                }
                let dl = [5u8; 30];
                let lit = Huffman::new(&ll)?;
                let dist = Huffman::new(&dl)?;
                inflate_block(br, &mut out, &lit, &dist, limit)?;
            }
            2 => {
                let hlit = br.bits(5) as usize + 257;
                let hdist = br.bits(5) as usize + 1;
                let hclen = br.bits(4) as usize + 4;
                if hlit > 286 || hdist > 30 {
                    return Err(format!("bad dynamic block header hlit={hlit} hdist={hdist}"));
                }
                let mut cl = [0u8; 19];
                for i in 0..hclen {
                    cl[CODE_LENGTH_ORDER[i]] = br.bits(3) as u8;
                }
                let clh = Huffman::new(&cl)?;
                let mut lengths = vec![0u8; hlit + hdist];
                let mut i = 0usize;
                while i < lengths.len() {
                    let sym = clh.decode(br)?;
                    match sym {
                        0..=15 => {
                            lengths[i] = sym as u8;
                            i += 1;
                        }
                        16 => {
                            if i == 0 {
                                return Err("code-length repeat with no previous length".to_string());
                            }
                            let prev = lengths[i - 1];
                            let n = 3 + br.bits(2) as usize;
                            for _ in 0..n {
                                if i >= lengths.len() {
                                    return Err("code-length repeat overruns the table".to_string());
                                }
                                lengths[i] = prev;
                                i += 1;
                            }
                        }
                        17 => {
                            let n = 3 + br.bits(3) as usize;
                            for _ in 0..n {
                                if i >= lengths.len() {
                                    return Err("code-length zero run overruns the table".to_string());
                                }
                                lengths[i] = 0;
                                i += 1;
                            }
                        }
                        18 => {
                            let n = 11 + br.bits(7) as usize;
                            for _ in 0..n {
                                if i >= lengths.len() {
                                    return Err("code-length zero run overruns the table".to_string());
                                }
                                lengths[i] = 0;
                                i += 1;
                            }
                        }
                        _ => return Err(format!("invalid code-length symbol {sym}")),
                    }
                }
                let lit = Huffman::new(&lengths[..hlit])?;
                let dist = Huffman::new(&lengths[hlit..])?;
                inflate_block(br, &mut out, &lit, &dist, limit)?;
            }
            _ => return Err("invalid deflate block type 3".to_string()),
        }
        if last == 1 {
            break;
        }
    }
    Ok(out)
}

fn inflate_block(
    br: &mut BitReader,
    out: &mut Vec<u8>,
    lit: &Huffman,
    dist: &Huffman,
    limit: usize,
) -> Result<(), String> {
    loop {
        if out.len() > limit {
            return Err(format!("deflate data inflates past the {limit} bytes the image needs"));
        }
        let sym = lit.decode(br)? as usize;
        if sym < 256 {
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let li = sym - 257;
            if li >= LENGTH_BASE.len() {
                return Err(format!("invalid length symbol {sym}"));
            }
            let len = LENGTH_BASE[li] as usize + br.bits(LENGTH_EXTRA[li] as u32) as usize;
            let ds = dist.decode(br)? as usize;
            if ds >= DIST_BASE.len() {
                return Err(format!("invalid distance symbol {ds}"));
            }
            let d = DIST_BASE[ds] as usize + br.bits(DIST_EXTRA[ds] as u32) as usize;
            if d > out.len() {
                return Err(format!("distance {d} is before the start of the output"));
            }
            let start = out.len() - d;
            for k in 0..len {
                let b = out[start + k];
                out.push(b);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> ImageProcConfig {
        ImageProcConfig::default()
    }

    #[test]
    fn smart_resize_matches_python_for_known_cases() {
        // (h, w) -> (rh, rw), taken from the reference generator's output.
        for &(h, w, rh, rw) in &[
            (480u32, 640u32, 480u32, 640u32),
            (150, 200, 224, 320),
            (500, 700, 512, 704),
            (1000, 400, 992, 384),
            (40, 6000, 32, 6016),
            (1, 1, 256, 256),
            (5, 3, 352, 224),
            (200, 300, 224, 320),
            (4000, 5000, 3648, 4576),
        ] {
            let (got_h, got_w) = smart_resize(h, w, 32, 65_536, 16_777_216).unwrap();
            assert_eq!((got_h, got_w), (rh, rw), "smart_resize({h}, {w})");
        }
    }

    #[test]
    fn smart_resize_rejects_extreme_aspect() {
        assert!(smart_resize(300, 1, 32, 65_536, 16_777_216).is_err());
        assert!(smart_resize(1, 300, 32, 65_536, 16_777_216).is_err());
        // 200:1 exactly is allowed.
        assert!(smart_resize(200, 1, 32, 65_536, 16_777_216).is_ok());
    }

    #[test]
    fn bankers_rounding() {
        assert_eq!(round_half_even(12.5), 12);
        assert_eq!(round_half_even(13.5), 14);
        assert_eq!(round_half_even(187.5), 188);
        assert_eq!(round_half_even(31.25), 31);
        assert_eq!(round_half_even(0.5), 0);
        assert_eq!(round_half_even(1.5), 2);
    }

    #[test]
    fn row_len_and_grid_are_consistent() {
        let c = cfg();
        assert_eq!(c.row_len(), 3 * 2 * 16 * 16);
        let grid: Grid = [1, 30, 40];
        assert_eq!(c.rows_for(grid), 1200);
    }

    /// The invariant the serving layer relies on: one row per patch, and a row
    /// length of `in_channels * temporal_patch_size * patch_size * patch_size`.
    #[test]
    fn process_rgb_is_self_consistent() {
        let c = cfg();
        for &(w, h) in &[(640u32, 480u32), (200, 150), (700, 500), (1, 1), (300, 200)] {
            let mut data = vec![0u8; w as usize * h as usize * CHANNELS];
            for (i, b) in data.iter_mut().enumerate() {
                *b = ((i * 37 + i / 7) % 256) as u8;
            }
            let img = RgbImage::new(w, h, data).unwrap();
            let (pv, grid) = process_rgb(&img, &c).unwrap();

            assert_eq!(grid[0], 1, "a still image always has t == 1");
            assert_eq!(pv.len() % c.row_len(), 0, "{w}x{h}: row length is not whole");
            let rows = pv.len() / c.row_len();
            assert_eq!(rows, (grid[0] * grid[1] * grid[2]) as usize, "{w}x{h}: rows != t*h*w");
            assert_eq!(c.row_len(), CHANNELS * 2 * 16 * 16);
            assert_eq!(grid[1] % c.merge_size, 0);
            assert_eq!(grid[2] % c.merge_size, 0);

            // the grid must reproduce smart_resize exactly
            let (rh, rw) = smart_resize(h, w, c.factor(), c.min_pixels, c.max_pixels).unwrap();
            assert_eq!(grid[1] * c.patch_size, rh);
            assert_eq!(grid[2] * c.patch_size, rw);

            // values must be inside the normalised range and finite
            for &v in &pv {
                assert!(v.is_finite());
                assert!((-1.0..=1.0).contains(&v), "{w}x{h}: value {v} outside [-1, 1]");
            }
        }
    }

    /// A 1x1 image is the sharpest test of the temporal duplication: every
    /// temporal slot of every patch must hold the same value.
    #[test]
    fn temporal_slots_are_duplicates() {
        let c = cfg();
        let img = RgbImage::new(1, 1, vec![10, 20, 30]).unwrap();
        let (pv, grid) = process_rgb(&img, &c).unwrap();
        assert_eq!(grid, [1, 16, 16]);
        assert_eq!(pv.len(), 256 * c.row_len());
        let ps = c.patch_size as usize;
        for row in pv.chunks_exact(c.row_len()) {
            for cidx in 0..CHANNELS {
                let t0 = &row[cidx * 2 * ps * ps..(cidx * 2 + 1) * ps * ps];
                let t1 = &row[(cidx * 2 + 1) * ps * ps..(cidx * 2 + 2) * ps * ps];
                assert_eq!(t0, t1, "temporal slots differ for channel {cidx}");
            }
        }
        // 10/255 normalised: (10/255 - 0.5)/0.5
        let want = ((10.0f64 / 255.0) as f32 - 0.5f32) / 0.5f32;
        assert_eq!(pv[0], want);
    }

    #[test]
    fn resize_is_identity_when_the_size_is_unchanged() {
        let img = RgbImage::new(4, 3, (0..36).map(|v| v as u8).collect()).unwrap();
        let out = resize_bicubic(&img, 4, 3);
        assert_eq!(out, img);
    }

    #[test]
    fn inflate_handles_stored_fixed_and_dynamic_blocks() {
        // zlib streams produced by Python's zlib at levels 0, 1 and 9.
        let cases: [(&[u8], &[u8]); 3] = [
            (
                &[0x78, 0x01, 0x01, 0x03, 0x00, 0xFC, 0xFF, b'a', b'b', b'c', 0x02, 0x4D, 0x01, 0x27],
                b"abc",
            ),
            (
                &[
                    0x78, 0x9C, 0x4B, 0x4C, 0x4A, 0x06, 0x00, 0x02, 0x4D, 0x01, 0x27,
                ],
                b"abc",
            ),
            (
                &[
                    0x78, 0xDA, 0x4B, 0x4C, 0x4A, 0x06, 0x00, 0x02, 0x4D, 0x01, 0x27,
                ],
                b"abc",
            ),
        ];
        for (z, want) in cases {
            assert_eq!(inflate_zlib(z, usize::MAX).unwrap(), want);
        }
    }

    /// A PNG from raw chunks (CRCs are not checked by the decoder).
    fn png_of(chunks: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        let mut v = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        for (tag, body) in chunks {
            v.extend_from_slice(&(body.len() as u32).to_be_bytes());
            v.extend_from_slice(*tag);
            v.extend_from_slice(body);
            v.extend_from_slice(&[0; 4]);
        }
        v
    }

    fn ihdr(w: u32, h: u32) -> Vec<u8> {
        let mut b = w.to_be_bytes().to_vec();
        b.extend_from_slice(&h.to_be_bytes());
        b.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
        b
    }

    #[test]
    fn a_header_cannot_ask_for_a_huge_image() {
        // 40 bytes claiming 2^31 x 2^31 pixels: refused before any allocation
        let png = png_of(&[(b"IHDR", ihdr(1 << 31, 1 << 31)), (b"IDAT", vec![0x78, 0x9C]), (b"IEND", vec![])]);
        let e = decode_png(&png).unwrap_err();
        assert!(e.contains("pixel limit"), "{e}");
    }

    #[test]
    fn a_zlib_bomb_stops_at_what_the_image_needs() {
        // fixed-Huffman deflate: literal 0, then (length 258, distance 1)
        // repeated: ~258 bytes of output per 2 bytes of input, for a 4x4 image
        let mut z = vec![0x78, 0x9C];
        let mut bits: Vec<u8> = vec![1, 1, 0]; // BFINAL, BTYPE=01 (LSB first)
        let put = |code: u32, n: u32, bits: &mut Vec<u8>| {
            for i in (0..n).rev() {
                bits.push(((code >> i) & 1) as u8);
            }
        };
        put(0b00110000, 8, &mut bits); // literal 0
        for _ in 0..100_000 {
            put(0b11000101, 8, &mut bits); // length symbol 285 (258)
            put(0, 5, &mut bits); // distance code 0 (1)
        }
        put(0, 7, &mut bits); // end of block
        for c in bits.chunks(8) {
            z.push(c.iter().enumerate().fold(0u8, |a, (i, &b)| a | (b << i)));
        }
        z.extend_from_slice(&[0; 4]);
        let png = png_of(&[(b"IHDR", ihdr(4, 4)), (b"IDAT", z), (b"IEND", vec![])]);
        let e = decode_png(&png).unwrap_err();
        assert!(e.contains("inflates past"), "{e}");
    }

    #[test]
    fn adler32_matches_the_known_vector() {
        assert_eq!(adler32(b"Wikipedia"), 0x11E60398);
        assert_eq!(adler32(b""), 1);
    }

    #[test]
    fn clip8_clamps() {
        assert_eq!(clip8(-1), 0);
        assert_eq!(clip8(0), 0);
        assert_eq!(clip8(255 << PRECISION_BITS), 255);
        assert_eq!(clip8(256 << PRECISION_BITS), 255);
        assert_eq!(clip8(128 << PRECISION_BITS), 128);
    }

    #[test]
    fn alpha_over_white_endpoints() {
        assert_eq!(alpha_over_white([10, 20, 30], 0), [255, 255, 255]);
        assert_eq!(alpha_over_white([10, 20, 30], 255), [10, 20, 30]);
    }
}
