//! The **Inkling2 image processor**: raw image bytes in, channels-last padded
//! patch tensor + patch grid out.
//!
//! Reproduces Hugging Face `Inkling2ImageProcessor`
//! (`transformers/models/inkling2/image_processing_inkling2.py`) **bit for bit**:
//!
//! 1. **Decode + EXIF transpose + RGBA checkerboard composite**:
//!    - JPEGs decode via [`crate::jpeg::decode_jpeg`] (with EXIF orientation
//!      applied, matching `ImageOps.exif_transpose`).
//!    - PNGs decode via [`crate::imageproc::decode_png_raw`] + EXIF orientation
//!      (`eXIf` chunk). When the PNG carries an alpha channel or `tRNS` chunk,
//!      pixels are composited onto an 8×8 gray checkerboard (`204` / `153`) using
//!      `((rgb_c * alpha + bg * (255 - alpha) + 127) / 255) as u8`, matching
//!      `Inkling2ImageProcessor.convert_to_rgb`.
//! 2. **Grid calculation & `-1.0` padding (no resize)**:
//!    - `patch_size = native_patch_size * adapter_merge_size` (`20 * 2 = 40`
//!      by default).
//!    - `rows = ceil(height / patch_size)`, `cols = ceil(width / patch_size)`.
//!    - Bottom and right edges are padded to `(rows * patch_size, cols * patch_size)`
//!      with `pad_value = -1.0f32` on the `0..255` scale.
//! 3. **Fused rescale + normalize**:
//!    - Matches `TorchvisionBackend.rescale_and_normalize`:
//!      `fused_mean = image_mean * (1.0 / rescale_factor) as f32` (`127.5`),
//!      `fused_std = image_std * (1.0 / rescale_factor) as f32` (`127.5`),
//!      `out = (x - fused_mean) / fused_std`.
//!    - Padded `-1.0` pixels normalize to `(-1.0 - 127.5) / 127.5 = -1.0078431...`.
//! 4. **Channels-last patch layout**:
//!    - Emits `[rows * cols, patch_size, patch_size, 3]` (`f32`) in raster
//!      patch order `(r in 0..rows, c in 0..cols)` and pixel order
//!      `(py in 0..patch_size, px in 0..patch_size)` with `[R, G, B]` innermost,
//!      plus `grid_thw = [1, rows, cols]`.

use crate::runner::ImageInput;
use crate::imageproc::{decode_png_raw, png_exif_orientation, DecodedPng, ImageProcConfig, RgbImage, CHANNELS};
use crate::jpeg::{apply_orientation_bytes, decode_jpeg};
use std::path::Path;

use crate::vision::Grid;

/// Configuration for [`Inkling2ImageProcessor`].
///
/// Defaults match `models/inkling-2-mini/processor_config.json` and
/// `models/inkling-2-mini/config.json` (`vision_config`):
/// - `native_patch_size = 20`, `adapter_merge_size = 2` -> `patch_size = 40`
/// - `image_mean = [0.5, 0.5, 0.5]`, `image_std = [0.5, 0.5, 0.5]`
/// - `rescale_factor = 1.0 / 255.0` (`0.00392156862745098`)
/// - `pad_value = -1.0`
/// - `max_tokens = None` (faithful no-resize matching Hugging Face)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Inkling2ImageProcConfig {
    /// Native ViT patch size (`20` for Inkling2-mini).
    pub native_patch_size: u32,
    /// Spatial adapter merge size (`2` for Inkling2-mini).
    pub adapter_merge_size: u32,
    /// Per-channel mean before rescaling fuse (`[0.5, 0.5, 0.5]`).
    pub image_mean: [f32; CHANNELS],
    /// Per-channel std before rescaling fuse (`[0.5, 0.5, 0.5]`).
    pub image_std: [f32; CHANNELS],
    /// Rescale factor (`1.0 / 255.0`).
    pub rescale_factor: f64,
    /// Constant fill value on the `0..255` scale for right/bottom padding (`-1.0`).
    pub pad_value: f32,
    /// Optional token budget guard. When `Some(limit)` and `rows * cols > limit`,
    /// processing returns an error instead of resizing.
    pub max_tokens: Option<usize>,
}

impl Default for Inkling2ImageProcConfig {
    fn default() -> Self {
        Self {
            native_patch_size: 20,
            adapter_merge_size: 2,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            rescale_factor: 1.0 / 255.0,
            pad_value: -1.0,
            max_tokens: None,
        }
    }
}

impl Inkling2ImageProcConfig {
    /// Read `<dir>/processor_config.json` / `<dir>/preprocessor_config.json`
    /// (plus `config.json` `vision_config` defaults) and cap `max_tokens` at `max_patches`
    /// native patches converted to merged adapter tokens.
    pub fn from_model_dir(dir: &Path, max_patches: usize) -> Result<Self, String> {
        let mut cfg = Self::default();
        let cfg_path = dir.join("config.json");
        if let Ok(text) = std::fs::read_to_string(&cfg_path) {
            let root: serde_json::Value =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", cfg_path.display()))?;
            if let Some(vis) = root.get("vision_config") {
                if let Some(x) = vis.get("native_patch_size").and_then(|x| x.as_u64()) {
                    cfg.native_patch_size = x as u32;
                }
                if let Some(x) = vis
                    .get("adapter_merge_size")
                    .or_else(|| vis.get("merge_size"))
                    .and_then(|x| x.as_u64())
                {
                    cfg.adapter_merge_size = x as u32;
                }
            }
        }
        for file in ["preprocessor_config.json", "processor_config.json"] {
            let path = dir.join(file);
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let root: serde_json::Value =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            let v = root.get("image_processor").unwrap_or(&root);
            let u = |k: &str| v.get(k).and_then(|x| x.as_u64());
            if let Some(x) = u("adapter_merge_size").or_else(|| u("merge_size")) {
                cfg.adapter_merge_size = x as u32;
            }
            if let Some(x) = u("native_patch_size").or_else(|| u("patch_size")) {
                cfg.native_patch_size = x as u32;
            }
            let size_h = v
                .get("size")
                .and_then(|s| s.get("height"))
                .and_then(|x| x.as_u64());
            let size_w = v
                .get("size")
                .and_then(|s| s.get("width"))
                .and_then(|x| x.as_u64());
            let size_patch = match (size_h, size_w) {
                (Some(h), Some(w)) => {
                    if h != w {
                        return Err(format!(
                            "{}: non-square size {h}x{w} is not supported",
                            path.display()
                        ));
                    }
                    Some(h)
                }
                (Some(h), None) => Some(h),
                (None, Some(w)) => Some(w),
                (None, None) => None,
            };
            if let Some(eff) = size_patch {
                if eff == 0 {
                    return Err(format!("{}: size must be > 0", path.display()));
                }
                let merge = cfg.adapter_merge_size.max(1) as u64;
                if eff.is_multiple_of(merge) {
                    cfg.native_patch_size = (eff / merge) as u32;
                } else {
                    cfg.native_patch_size = eff as u32;
                    cfg.adapter_merge_size = 1;
                }
            }
            if let Some(m) = crate::imageproc::json_triple(v, "image_mean") {
                cfg.image_mean = m;
            }
            if let Some(s) = crate::imageproc::json_triple(v, "image_std") {
                cfg.image_std = s;
            }
            if let Some(x) = v.get("rescale_factor").and_then(|x| x.as_f64()) {
                cfg.rescale_factor = x;
            }
            if let Some(x) = v.get("pad_value").and_then(|x| x.as_f64()) {
                cfg.pad_value = x as f32;
            }
        }
        if max_patches > 0 {
            let merge = cfg.adapter_merge_size.max(1) as usize;
            let max_tokens = max_patches / (merge * merge);
            if max_tokens == 0 {
                return Err(format!(
                    "the vision tower holds {max_patches} patches, fewer than one \
                     {merge}x{merge} merged token; raise --vision-max-patches"
                ));
            }
            cfg.max_tokens = Some(max_tokens);
        }
        Ok(cfg)
    }

    /// Effective spatial patch size (`native_patch_size * adapter_merge_size`, `40` by default).
    pub fn patch_size(&self) -> u32 {
        self.native_patch_size.saturating_mul(self.adapter_merge_size)
    }

    /// Number of `f32` values per vision token (`patch_size * patch_size * 3`, `4800` by default).
    pub fn row_len(&self) -> usize {
        let p = self.patch_size() as usize;
        p * p * CHANNELS
    }

    /// Number of vision tokens (rows) for a given `[t, rows, cols]` grid.
    pub fn rows_for(&self, grid: Grid) -> usize {
        grid[0] as usize * grid[1] as usize * grid[2] as usize
    }

    /// Compute the fused `(mean, std)` matching `TorchvisionBackend._fuse_mean_std_and_rescale_factor`.
    fn fused_mean_std(&self) -> Result<([f32; CHANNELS], [f32; CHANNELS]), String> {
        if !self.rescale_factor.is_finite() || self.rescale_factor == 0.0 {
            return Err(format!("invalid rescale_factor: {}", self.rescale_factor));
        }
        let inv_scale = (1.0f64 / self.rescale_factor) as f32;
        if !inv_scale.is_finite() {
            return Err(format!("1.0 / rescale_factor is not finite: {inv_scale}"));
        }
        let mut mean = [0.0f32; CHANNELS];
        let mut std = [0.0f32; CHANNELS];
        for c in 0..CHANNELS {
            if !self.image_mean[c].is_finite() || !self.image_std[c].is_finite() || self.image_std[c] == 0.0 {
                return Err(format!(
                    "invalid image_mean/image_std at channel {c}: mean={}, std={}",
                    self.image_mean[c], self.image_std[c]
                ));
            }
            mean[c] = self.image_mean[c] * inv_scale;
            std[c] = self.image_std[c] * inv_scale;
            if std[c] == 0.0 || !std[c].is_finite() || !mean[c].is_finite() {
                return Err(format!("non-finite fused normalization at channel {c}"));
            }
        }
        Ok((mean, std))
    }
}

/// A decoded 8-bit RGBA image, row-major `(height, width, 4)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    /// `height * width * 4` bytes.
    pub data: Vec<u8>,
}

impl RgbaImage {
    /// Construct a validated RGBA image buffer.
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Result<Self, String> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| format!("RGBA image dimensions {width}x{height} overflow"))?;
        if data.len() != expected {
            return Err(format!(
                "expected {expected} bytes for {width}x{height} RGBA, got {}",
                data.len()
            ));
        }
        Ok(Self { width, height, data })
    }
}

/// Output of an image processor: flattened `pixel_values` plus `[t, rows, cols]` grid.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcessedImage {
    pub pixel_values: Vec<f32>,
    pub grid: Grid,
}

impl ProcessedImage {
    /// Convert into [`crate::runner::ImageInput`].
    pub fn into_image_input(self) -> ImageInput {
        ImageInput {
            pixel_values: self.pixel_values,
            grid: self.grid,
        }
    }
}

/// Inkling2 image processor matching HF `Inkling2ImageProcessor`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Inkling2ImageProcessor {
    pub config: Inkling2ImageProcConfig,
}

impl Inkling2ImageProcessor {
    /// Create a new processor with the given configuration.
    pub fn new(config: Inkling2ImageProcConfig) -> Self {
        Self { config }
    }

    /// Decode PNG/JPEG bytes (with checkerboard alpha compositing) and process to `(pixel_values, grid)`.
    pub fn process_image(&self, bytes: &[u8]) -> Result<(Vec<f32>, Grid), String> {
        process_image_with(bytes, &self.config)
    }

    /// Process an already-decoded opaque RGB image.
    pub fn process_rgb(&self, rgb: &RgbImage) -> Result<(Vec<f32>, Grid), String> {
        process_rgb(rgb, &self.config)
    }

    /// Composite an RGBA image onto the 8×8 checkerboard and process it.
    pub fn process_rgba(&self, rgba: &RgbaImage) -> Result<(Vec<f32>, Grid), String> {
        let rgb = composite_checkerboard(rgba)?;
        process_rgb(&rgb, &self.config)
    }

    /// Decode and process into a [`ProcessedImage`].
    pub fn process(&self, bytes: &[u8]) -> Result<ProcessedImage, String> {
        let (pixel_values, grid) = self.process_image(bytes)?;
        Ok(ProcessedImage { pixel_values, grid })
    }

    /// Decode and process directly into an [`crate::runner::ImageInput`].
    pub fn process_to_input(&self, bytes: &[u8]) -> Result<ImageInput, String> {
        Ok(self.process(bytes)?.into_image_input())
    }
}

/// Unified image processor selector across supported vision architectures.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ImageProcessor {
    Qwen4(ImageProcConfig),
    Inkling2(Inkling2ImageProcConfig),
    NemoChonk(crate::arch::nemochonk_imgproc::NemoChonkImageProcConfig),
}

impl ImageProcessor {
    /// Load the checkpoint's processor and describe its configured image limits.
    pub fn from_model_dir(
        model: &tenyak_model::ModelConfig,
        dir: &Path,
        max_patches: usize,
    ) -> Result<(Self, String), String> {
        if !model.caps().vision {
            return Err(format!("{} checkpoint has no vision support", model.caps().name));
        }
        match model.common.arch {
            tenyak_model::ModelArch::Qwen4Moe => {
                let cfg = ImageProcConfig::from_model_dir(dir, max_patches)?;
                let desc = format!(
                    "PNG/JPEG, {}..{} pixels, patch {}",
                    cfg.min_pixels, cfg.max_pixels, cfg.patch_size
                );
                Ok((Self::Qwen4(cfg), desc))
            }
            tenyak_model::ModelArch::Inkling2Loop => {
                let cfg = Inkling2ImageProcConfig::from_model_dir(dir, max_patches)?;
                let desc = format!(
                    "PNG/JPEG, patch {}x{} ({} merged)",
                    cfg.native_patch_size,
                    cfg.adapter_merge_size,
                    cfg.patch_size()
                );
                Ok((Self::Inkling2(cfg), desc))
            }
            tenyak_model::ModelArch::NemoChonk => {
                let cfg = crate::arch::nemochonk_imgproc::NemoChonkImageProcConfig::from_model_dir(
                    dir, max_patches,
                )?;
                let desc = format!(
                    "PNG/JPEG, OpenCV INTER_AREA, patch {} (merge {}), max side {}",
                    cfg.patch_size, cfg.spatial_merge_size, cfg.max_image_size
                );
                Ok((Self::NemoChonk(cfg), desc))
            }
            _ => Err(format!("{} checkpoints do not support this operation", model.caps().name)),
        }
    }

    /// Decode and process raw PNG/JPEG bytes into `(pixel_values, grid)`.
    pub fn process_image(&self, bytes: &[u8]) -> Result<(Vec<f32>, Grid), String> {
        match self {
            Self::Qwen4(cfg) => crate::imageproc::process_image_with(bytes, cfg),
            Self::Inkling2(cfg) => process_image_with(bytes, cfg),
            Self::NemoChonk(cfg) => crate::arch::nemochonk_imgproc::process_image_with(bytes, cfg),
        }
    }

    /// Decode and process raw PNG/JPEG bytes into a [`ProcessedImage`].
    pub fn process(&self, bytes: &[u8]) -> Result<ProcessedImage, String> {
        let (pixel_values, grid) = self.process_image(bytes)?;
        Ok(ProcessedImage { pixel_values, grid })
    }

    /// Decode and process raw PNG/JPEG bytes into an [`crate::runner::ImageInput`].
    pub fn process_to_input(&self, bytes: &[u8]) -> Result<ImageInput, String> {
        Ok(self.process(bytes)?.into_image_input())
    }
}

/// Decode `bytes` (PNG or JPEG) with default [`Inkling2ImageProcConfig`].
pub fn process_image(bytes: &[u8]) -> Result<(Vec<f32>, Grid), String> {
    process_image_with(bytes, &Inkling2ImageProcConfig::default())
}

/// Decode `bytes` (PNG or JPEG) and process using `cfg`.
pub fn process_image_with(bytes: &[u8], cfg: &Inkling2ImageProcConfig) -> Result<(Vec<f32>, Grid), String> {
    let rgb = decode_image(bytes)?;
    process_rgb(&rgb, cfg)
}

/// Decode a PNG or JPEG to RGB using Inkling2's alpha rule:
/// EXIF orientation is applied first, then any PNG alpha/transparency is
/// composited onto the 8×8 gray checkerboard (`204` / `153`).
pub fn decode_image(bytes: &[u8]) -> Result<RgbImage, String> {
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return decode_jpeg(bytes);
    }
    let orientation = png_exif_orientation(bytes);
    match decode_png_raw(bytes)? {
        DecodedPng::Rgb(img) => Ok(match orientation {
            Some(o) => crate::jpeg::apply_orientation(img, o),
            None => img,
        }),
        DecodedPng::Rgba { width, height, data } => {
            let (ow, oh, transposed) = match orientation {
                Some(o) => apply_orientation_bytes::<4>(width, height, data, o),
                None => (width, height, data),
            };
            let rgba = RgbaImage::new(ow, oh, transposed)?;
            composite_checkerboard(&rgba)
        }
    }
}

/// Composite an RGBA image onto an 8×8 gray checkerboard (`204` / `153`),
/// matching `Inkling2ImageProcessor.convert_to_rgb` bit for bit:
/// `bg = if ((row / 8) + (col / 8)) % 2 == 0 { 204 } else { 153 }`
/// `out_c = ((rgb_c as i32 * alpha as i32 + bg * (255 - alpha as i32) + 127) / 255) as u8`.
pub fn composite_checkerboard(rgba: &RgbaImage) -> Result<RgbImage, String> {
    let w = rgba.width as usize;
    let h = rgba.height as usize;
    let expected = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| format!("RGBA image dimensions {}x{} overflow", rgba.width, rgba.height))?;
    if rgba.data.len() != expected {
        return Err(format!(
            "RGBA image buffer is {} bytes, expected {expected}",
            rgba.data.len()
        ));
    }
    let out_len = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(CHANNELS))
        .ok_or_else(|| format!("RGB image dimensions {}x{} overflow", rgba.width, rgba.height))?;
    let mut out = vec![0u8; out_len];
    for row in 0..h {
        let row_tile = row / 8;
        for col in 0..w {
            let bg = if (row_tile + (col / 8)) % 2 == 0 { 204i32 } else { 153i32 };
            let src_idx = (row * w + col) * 4;
            let dst_idx = (row * w + col) * CHANNELS;
            let alpha = rgba.data[src_idx + 3] as i32;
            let inv_alpha = 255 - alpha;
            for c in 0..CHANNELS {
                let rgb_c = rgba.data[src_idx + c] as i32;
                out[dst_idx + c] = ((rgb_c * alpha + bg * inv_alpha + 127) / 255) as u8;
            }
        }
    }
    Ok(RgbImage {
        width: rgba.width,
        height: rgba.height,
        data: out,
    })
}

/// Build the 256-entry normalization LUT per channel matching `TorchvisionBackend`.
fn build_lut(fused_mean: &[f32; CHANNELS], fused_std: &[f32; CHANNELS]) -> [[f32; 256]; CHANNELS] {
    let mut lut = [[0.0f32; 256]; CHANNELS];
    for c in 0..CHANNELS {
        for v in 0..256usize {
            lut[c][v] = (v as f32 - fused_mean[c]) / fused_std[c];
        }
    }
    lut
}

/// Run the Inkling2 pad, fused rescale/normalize, and channels-last patchify
/// pipeline on an already-decoded [`RgbImage`].
///
/// Output layout: `[rows * cols, patch_size, patch_size, 3]` (`f32`) in raster
/// `(r, c, py, px, channel)` order, with `grid = [1, rows, cols]`.
pub fn process_rgb(rgb: &RgbImage, cfg: &Inkling2ImageProcConfig) -> Result<(Vec<f32>, Grid), String> {
    if rgb.width == 0 || rgb.height == 0 {
        return Err("image has a zero dimension".to_string());
    }
    let expected_bytes = (rgb.width as usize)
        .checked_mul(rgb.height as usize)
        .and_then(|n| n.checked_mul(CHANNELS))
        .ok_or_else(|| "image byte size overflows".to_string())?;
    if rgb.data.len() != expected_bytes {
        return Err(format!(
            "image buffer is {} bytes, expected {expected_bytes}",
            rgb.data.len()
        ));
    }
    if cfg.native_patch_size == 0 || cfg.adapter_merge_size == 0 {
        return Err("native_patch_size and adapter_merge_size must be non-zero".to_string());
    }
    let patch = cfg
        .native_patch_size
        .checked_mul(cfg.adapter_merge_size)
        .ok_or_else(|| "patch_size overflows u32".to_string())?;

    let (fused_mean, fused_std) = cfg.fused_mean_std()?;
    let lut = build_lut(&fused_mean, &fused_std);
    let pad_norm = [
        (cfg.pad_value - fused_mean[0]) / fused_std[0],
        (cfg.pad_value - fused_mean[1]) / fused_std[1],
        (cfg.pad_value - fused_mean[2]) / fused_std[2],
    ];

    let rows = rgb.height.div_ceil(patch);
    let cols = rgb.width.div_ceil(patch);
    let num_tokens = (rows as usize)
        .checked_mul(cols as usize)
        .ok_or_else(|| "patch token count overflows".to_string())?;
    if let Some(limit) = cfg.max_tokens {
        if num_tokens > limit {
            return Err(format!(
                "image grid {rows}x{cols} ({num_tokens} tokens) exceeds max_tokens {limit}"
            ));
        }
    }

    let p = patch as usize;
    let total_elems = num_tokens
        .checked_mul(p)
        .and_then(|n| n.checked_mul(p))
        .and_then(|n| n.checked_mul(CHANNELS))
        .ok_or_else(|| "output tensor size overflows".to_string())?;

    let w = rgb.width as usize;
    let h = rgb.height as usize;
    let stride = w * CHANNELS;
    let mut out = vec![0.0f32; total_elems];

    let mut dst = 0usize;
    for r in 0..rows as usize {
        let y0 = r * p;
        for c in 0..cols as usize {
            let x0 = c * p;
            for py in 0..p {
                let y = y0 + py;
                if y < h {
                    let row_base = y * stride;
                    for px in 0..p {
                        let x = x0 + px;
                        if x < w {
                            let s = row_base + x * CHANNELS;
                            out[dst] = lut[0][rgb.data[s] as usize];
                            out[dst + 1] = lut[1][rgb.data[s + 1] as usize];
                            out[dst + 2] = lut[2][rgb.data[s + 2] as usize];
                        } else {
                            out[dst] = pad_norm[0];
                            out[dst + 1] = pad_norm[1];
                            out[dst + 2] = pad_norm[2];
                        }
                        dst += CHANNELS;
                    }
                } else {
                    for _px in 0..p {
                        out[dst] = pad_norm[0];
                        out[dst + 1] = pad_norm[1];
                        out[dst + 2] = pad_norm[2];
                        dst += CHANNELS;
                    }
                }
            }
        }
    }
    debug_assert_eq!(dst, total_elems);

    Ok((out, [1, rows, cols]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn adler32(data: &[u8]) -> u32 {
        let mut a = 1u32;
        let mut b = 0u32;
        for &x in data {
            a = (a + x as u32) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }

    /// Encode an uncompressed RGBA PNG (color_type=6, bit_depth=8) with a stored zlib stream.
    fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
        assert_eq!(rgba.len(), width as usize * height as usize * 4);
        let stride = width as usize * 4;
        let mut scanlines = Vec::with_capacity(height as usize * (1 + stride));
        for y in 0..height as usize {
            scanlines.push(0); // filter = None
            scanlines.extend_from_slice(&rgba[y * stride..(y + 1) * stride]);
        }

        // Stored deflate blocks (max 65535 bytes per block).
        let mut zlib = vec![0x78, 0x01];
        let mut offset = 0usize;
        if scanlines.is_empty() {
            zlib.extend_from_slice(&[0x01, 0x00, 0x00, 0xFF, 0xFF]);
        } else {
            while offset < scanlines.len() {
                let chunk_len = (scanlines.len() - offset).min(65535);
                let is_last = offset + chunk_len == scanlines.len();
                zlib.push(if is_last { 0x01 } else { 0x00 });
                let len_le = (chunk_len as u16).to_le_bytes();
                let nlen_le = (!(chunk_len as u16)).to_le_bytes();
                zlib.extend_from_slice(&len_le);
                zlib.extend_from_slice(&nlen_le);
                zlib.extend_from_slice(&scanlines[offset..offset + chunk_len]);
                offset += chunk_len;
            }
        }
        zlib.extend_from_slice(&adler32(&scanlines).to_be_bytes());

        let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let push_chunk = |out: &mut Vec<u8>, tag: &[u8; 4], body: &[u8]| {
            out.extend_from_slice(&(body.len() as u32).to_be_bytes());
            out.extend_from_slice(tag);
            out.extend_from_slice(body);
            out.extend_from_slice(&[0u8; 4]); // CRC ignored by decode_png
        };

        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
        push_chunk(&mut out, b"IHDR", &ihdr);
        push_chunk(&mut out, b"IDAT", &zlib);
        push_chunk(&mut out, b"IEND", &[]);
        out
    }

    #[test]
    fn checkerboard_alpha_compositing_is_exact() {
        let w = 17u32;
        let h = 17u32;
        let alphas = [0u8, 127, 200, 255];
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                rgba[idx] = ((x * 13) % 256) as u8;
                rgba[idx + 1] = ((y * 29) % 256) as u8;
                rgba[idx + 2] = (((x + y) * 17) % 256) as u8;
                rgba[idx + 3] = alphas[((y * w + x) % 4) as usize];
            }
        }
        let png = encode_rgba_png(w, h, &rgba);
        let rgb = decode_image(&png).unwrap();
        assert_eq!(rgb.width, w);
        assert_eq!(rgb.height, h);

        for y in 0..h as usize {
            for x in 0..w as usize {
                let s = (y * w as usize + x) * 4;
                let bg = if ((y / 8) + (x / 8)) % 2 == 0 { 204i32 } else { 153i32 };
                let a = rgba[s + 3] as i32;
                let expected = [
                    ((rgba[s] as i32 * a + bg * (255 - a) + 127) / 255) as u8,
                    ((rgba[s + 1] as i32 * a + bg * (255 - a) + 127) / 255) as u8,
                    ((rgba[s + 2] as i32 * a + bg * (255 - a) + 127) / 255) as u8,
                ];
                assert_eq!(rgb.pixel(x as u32, y as u32), expected, "pixel ({x}, {y})");
            }
        }

        // Verify alpha == 0 pixels at (0,0) and (8,0) pick up 204 and 153 respectively.
        assert_eq!(rgb.pixel(0, 0), [204, 204, 204]);
        assert_eq!(rgb.pixel(8, 0), [153, 153, 153]);
    }

    #[test]
    fn pad_value_negative_one_normalizes_below_minus_one_and_neg_control() {
        let rgb = RgbImage::new(5, 3, vec![0u8; 5 * 3 * 3]).unwrap();
        let cfg = Inkling2ImageProcConfig::default();
        let (pv, grid) = process_rgb(&rgb, &cfg).unwrap();
        assert_eq!(grid, [1, 1, 1]);
        assert_eq!(pv.len(), 40 * 40 * 3);

        // Active pixel (0, 0) = 0 -> (0 - 127.5) / 127.5 = -1.0
        assert_eq!(pv[0], -1.0f32);
        // Padded pixel at (px=5, py=0) -> (-1.0 - 127.5) / 127.5 = -1.0078431...
        let pad_idx = 5 * 3;
        let expected_pad = (-1.0f32 - 127.5f32) / 127.5f32;
        assert_eq!(pv[pad_idx].to_bits(), expected_pad.to_bits());
        assert_eq!(pv[pad_idx].to_bits(), 0xbf81_0101);
        assert!((pv[pad_idx] - (-1.0078431)).abs() < 1e-6);

        // Bottom padded row (py=3, px=0)
        let bot_idx = 3 * 40 * 3;
        assert_eq!(pv[bot_idx].to_bits(), 0xbf81_0101);

        // Negative control: using pad_value = 0.0 produces -1.0 instead of -1.0078431 and must diverge.
        let wrong_cfg = Inkling2ImageProcConfig {
            pad_value: 0.0,
            ..cfg
        };
        let (wrong_pv, _) = process_rgb(&rgb, &wrong_cfg).unwrap();
        assert_eq!(wrong_pv[pad_idx], -1.0f32);
        assert!((wrong_pv[pad_idx] - expected_pad).abs() > 0.007);
    }

    #[test]
    fn channels_last_patch_layout_and_non_multiple_dimensions() {
        // 103x67 -> ceil(67/40)=2 rows, ceil(103/40)=3 cols -> 6 patches
        let w = 103u32;
        let h = 67u32;
        let alphas = [0u8, 127, 200, 255];
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let s = ((y * w + x) * 4) as usize;
                rgba[s] = ((x * 7 + y * 3) % 256) as u8;
                rgba[s + 1] = ((x * 11 + y * 5) % 256) as u8;
                rgba[s + 2] = ((x * 13 + y * 17) % 256) as u8;
                rgba[s + 3] = alphas[((y * w + x) % 4) as usize];
            }
        }
        let png = encode_rgba_png(w, h, &rgba);
        let proc = Inkling2ImageProcessor::default();
        let out = proc.process_to_input(&png).unwrap();
        assert_eq!(out.grid, [1, 2, 3]);
        assert_eq!(out.pixel_values.len(), 6 * 40 * 40 * 3);

        // Spot check patch (r=1, c=2) -> patch_idx = 1*3 + 2 = 5, covers y in 40..80, x in 80..120.
        // At (py=26, px=22) -> global (y=66, x=102) which is inside 103x67.
        let rgb = decode_image(&png).unwrap();
        let px_expected = rgb.pixel(102, 66);
        let in_patch_idx = ((5 * 40 + 26) * 40 + 22) * 3;
        for ch in 0..3 {
            let want = (px_expected[ch] as f32 - 127.5f32) / 127.5f32;
            assert_eq!(out.pixel_values[in_patch_idx + ch].to_bits(), want.to_bits());
        }

        // At (py=27, px=23) -> global (y=67, x=103) which is padded.
        let pad_patch_idx = ((5 * 40 + 27) * 40 + 23) * 3;
        for ch in 0..3 {
            assert_eq!(out.pixel_values[pad_patch_idx + ch].to_bits(), 0xbf81_0101);
        }
    }

    #[test]
    fn parameterized_patch_size_and_max_tokens_guard() {
        let rgb = RgbImage::new(45, 45, vec![128u8; 45 * 45 * 3]).unwrap();
        // native=15, merge=2 -> patch=30 -> 2x2 = 4 tokens
        let cfg = Inkling2ImageProcConfig {
            native_patch_size: 15,
            adapter_merge_size: 2,
            max_tokens: Some(4),
            ..Default::default()
        };
        let (pv, grid) = process_rgb(&rgb, &cfg).unwrap();
        assert_eq!(grid, [1, 2, 2]);
        assert_eq!(pv.len(), 4 * 30 * 30 * 3);

        let tight = Inkling2ImageProcConfig {
            max_tokens: Some(3),
            ..cfg
        };
        let err = process_rgb(&rgb, &tight).unwrap_err();
        assert!(err.contains("exceeds max_tokens 3"), "{err}");
    }

    /// A fixture's bytes.  A missing fixture fails the test: nothing in a
    /// `--lib` test may return early (docs/DEVELOPING.md, "Where data lives").
    fn read_fixture(path: &Path) -> Vec<u8> {
        std::fs::read(path).unwrap_or_else(|e| {
            panic!(
                "missing fixture {}: {e}: see docs/DEVELOPING.md (\"Where data lives\")",
                path.display()
            )
        })
    }

    #[test]
    fn enum_dispatch_and_real_test_assets() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir.parent().unwrap().parent().unwrap();

        let png_path = root.join("refdata/test-image.png");
        let bytes = read_fixture(&png_path);
        let proc = ImageProcessor::Inkling2(Inkling2ImageProcConfig::default());
        let (pv, grid) = proc.process_image(&bytes).unwrap();
        assert_eq!(grid[0], 1);
        assert_eq!(pv.len(), (grid[1] * grid[2]) as usize * 40 * 40 * 3);

        let jpg_path = root.join("refdata/jpeg/orient6.jpg");
        let bytes = read_fixture(&jpg_path);
        let rgb = decode_image(&bytes).unwrap();
        let proc = Inkling2ImageProcessor::default();
        let (pv, grid) = proc.process_image(&bytes).unwrap();
        assert_eq!(grid, [1, rgb.height.div_ceil(40), rgb.width.div_ceil(40)]);
        assert_eq!(pv.len(), (grid[1] * grid[2]) as usize * 40 * 40 * 3);
    }

    fn read_f32_le_file(path: &Path) -> Vec<f32> {
        let bytes = read_fixture(path);
        let (chunks, rem) = bytes.as_chunks::<4>();
        assert!(rem.is_empty());
        chunks.iter().map(|c| f32::from_le_bytes(*c)).collect()
    }

    #[test]
    fn matches_hf_oracle_goldens_bit_exact() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir.parent().unwrap().parent().unwrap();
        // `refdata/venv-video/bin/python tools/oracle/imageproc/inkling2_refgen.py`
        let ref_dir = root.join("refdata/imgproc-work/inkling2");
        let synth_png = ref_dir.join("inkling_synthetic_rgba.png");

        let cases: [(&str, std::path::PathBuf, Grid); 5] = [
            ("test_image_png", root.join("refdata/test-image.png"), [1, 12, 16]),
            ("synthetic_rgba_103x67", synth_png.clone(), [1, 2, 3]),
            ("jpeg_orient6", root.join("refdata/jpeg/orient6.jpg"), [1, 3, 2]),
            ("jpeg_orient3", root.join("refdata/jpeg/orient3.jpg"), [1, 2, 3]),
            (
                "jpeg_640x480",
                root.join("refdata/jpeg/s640x480_420_q75.jpg"),
                [1, 12, 16],
            ),
        ];

        let proc = Inkling2ImageProcessor::default();
        for (name, img_path, expected_grid) in cases {
            let pv_path = ref_dir.join(format!("{name}.pv.f32"));
            let bytes = read_fixture(&img_path);
            let (got_pv, got_grid) = proc.process_image(&bytes).unwrap();
            let want_pv = read_f32_le_file(&pv_path);

            assert_eq!(got_grid, expected_grid, "{name}: grid mismatch");
            assert_eq!(got_pv.len(), want_pv.len(), "{name}: length mismatch");

            let mut max_abs_diff = 0.0f32;
            let mut bit_mismatches = 0usize;
            for (i, (&g, &w)) in got_pv.iter().zip(want_pv.iter()).enumerate() {
                let d = (g - w).abs();
                if d > max_abs_diff {
                    max_abs_diff = d;
                }
                if g.to_bits() != w.to_bits() {
                    if bit_mismatches < 5 {
                        eprintln!(
                            "{name} idx={i}: got={g} ({:#010x}) want={w} ({:#010x})",
                            g.to_bits(),
                            w.to_bits()
                        );
                    }
                    bit_mismatches += 1;
                }
            }
            eprintln!(
                "ORACLE_CMP {name}: grid={got_grid:?} elems={} max_abs_diff={max_abs_diff:.3e} bit_mismatches={bit_mismatches}",
                got_pv.len()
            );
            assert!(
                max_abs_diff <= 1e-6,
                "{name}: max_abs_diff {max_abs_diff} exceeded 1e-6"
            );
            assert_eq!(bit_mismatches, 0, "{name}: expected bit-exact match with HF");
        }

        // Negative control on padded RGBA image: pad_value = 0.0 must fail against HF oracle.
        let synth_bytes = read_fixture(&synth_png);
        let bad_proc = Inkling2ImageProcessor::new(Inkling2ImageProcConfig {
            pad_value: 0.0,
            ..Default::default()
        });
        let (bad_pv, _) = bad_proc.process_image(&synth_bytes).unwrap();
        let want_synth = read_f32_le_file(&ref_dir.join("synthetic_rgba_103x67.pv.f32"));
        let bad_max_diff = bad_pv
            .iter()
            .zip(want_synth.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(bad_max_diff > 0.007, "negative control should fail, got {bad_max_diff}");
    }

    #[test]
    fn rgba_validation_and_checked_mul() {
        assert!(RgbaImage::new(u32::MAX, u32::MAX, vec![]).is_err());
        assert!(RgbaImage::new(2, 2, vec![0; 15]).is_err());
        let bad = RgbaImage {
            width: 2,
            height: 2,
            data: vec![0; 12],
        };
        assert!(composite_checkerboard(&bad).is_err());
    }
}
