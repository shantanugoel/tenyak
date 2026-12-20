//! NemoChonk image preprocessing: raw bytes in, the vision tower's patch
//! tensor, patch grid and 2-D patch positions out.
//!
//! This reproduces `mistral-common==2.0.0rc1`'s `ImageEncoder` and
//! `transform_image` (as Mistral's vLLM fork feeds them to the vision tower):
//!
//! 1. decode PNG/JPEG with TENyak's shared decoders (including EXIF
//!    orientation); PNG alpha/`tRNS` is composited onto opaque white as
//!    `_convert_to_rgb` does (RGB PNG with `tRNS` is left opaque, as Pillow
//!    keeps mode `RGB` there);
//! 2. `_image_to_num_tokens`: scale the longer side down to `max_image_size`
//!    with Python's round-half-to-even when it exceeds it, then round each
//!    side up to a whole `patch_size * spatial_merge_size` cell;
//! 3. resize to `(width_tokens, height_tokens) * cell` with OpenCV
//!    `INTER_AREA` on the `f32` image (`resize_area_rgb_f32` in the shared
//!    `imageproc` module);
//! 4. normalise with the CLIP mean/std in `f32`: `(x / 255 - mean) / std`;
//! 5. pack patches in raster `(row, col)` order, each patch flattened in
//!    `(channel, patch_h, patch_w)` order, matching `pack_image_patches`;
//! 6. positions are the `(row, col)` pairs `_patch_grid_positions` builds.

use std::path::Path;

use crate::imageproc::{
    alpha_over_white, decode_png_raw, png_exif_orientation, resize_area_rgb_f32, round_half_even,
    DecodedPng, RgbImage, CHANNELS,
};
use crate::runner::ImageInput;
use crate::vision::Grid;

/// Patch size from `params.json` `vision_encoder.patch_size`.
pub const PATCH_SIZE: u32 = 14;
/// Spatial merge size from `params.json` `vision_encoder.spatial_merge_size`.
pub const SPATIAL_MERGE_SIZE: u32 = 2;
/// Maximum image side from `params.json` `vision_encoder.max_image_size`.
pub const MAX_IMAGE_SIZE: u32 = 1540;
/// `mistral_common.tokens.tokenizers.image.DATASET_MEAN`.
pub const IMAGE_MEAN: [f32; CHANNELS] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
/// `mistral_common.tokens.tokenizers.image.DATASET_STD`.
pub const IMAGE_STD: [f32; CHANNELS] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

/// NemoChonk image processor configuration. The defaults are the real
/// checkpoint's constants; `from_model_dir` overrides the geometry from
/// `params.json`'s `vision_encoder` (the tiny fixture uses smaller values).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NemoChonkImageProcConfig {
    pub patch_size: u32,
    pub spatial_merge_size: u32,
    pub max_image_size: u32,
    pub image_mean: [f32; CHANNELS],
    pub image_std: [f32; CHANNELS],
    /// Patch budget of the vision tower (`--vision-max-patches`), when set.
    pub max_patches: Option<usize>,
}

impl Default for NemoChonkImageProcConfig {
    fn default() -> Self {
        Self {
            patch_size: PATCH_SIZE,
            spatial_merge_size: SPATIAL_MERGE_SIZE,
            max_image_size: MAX_IMAGE_SIZE,
            image_mean: IMAGE_MEAN,
            image_std: IMAGE_STD,
            max_patches: None,
        }
    }
}

impl NemoChonkImageProcConfig {
    /// Read `vision_encoder` geometry from `<dir>/params.json` (the defaults
    /// when it is missing) and optionally cap the patch count.
    pub fn from_model_dir(dir: &Path, max_patches: usize) -> Result<Self, String> {
        let mut cfg = Self::default();
        let path = dir.join("params.json");
        if let Ok(text) = std::fs::read_to_string(&path) {
            let root: serde_json::Value =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            if let Some(v) = root.get("vision_encoder") {
                let u = |k: &str| v.get(k).and_then(|x| x.as_u64());
                if let Some(x) = u("patch_size") {
                    cfg.patch_size = x as u32;
                }
                if let Some(x) = u("spatial_merge_size") {
                    cfg.spatial_merge_size = x as u32;
                }
                if let Some(x) = u("max_image_size") {
                    cfg.max_image_size = x as u32;
                }
            }
        }
        if cfg.patch_size == 0 || cfg.spatial_merge_size == 0 || cfg.max_image_size == 0 {
            return Err(format!(
                "{}: patch_size, spatial_merge_size and max_image_size must be non-zero",
                path.display()
            ));
        }
        if max_patches > 0 {
            cfg.max_patches = Some(max_patches);
        }
        Ok(cfg)
    }

    /// `patch_size * spatial_merge_size`, the pixel stride of one merged token.
    pub fn cell_size(&self) -> u32 {
        self.patch_size.saturating_mul(self.spatial_merge_size)
    }

    /// Length of one patch row: `channels * patch_size * patch_size`.
    pub fn row_len(&self) -> usize {
        CHANNELS * self.patch_size as usize * self.patch_size as usize
    }

    /// Number of patches (rows) for a given patch grid.
    pub fn rows_for(&self, grid: Grid) -> usize {
        grid[0] as usize * grid[1] as usize * grid[2] as usize
    }

    /// `ImageEncoder._image_to_num_tokens`: `(width_tokens, height_tokens)` in
    /// merged-token cells.  An image over `max_patches` gets a smaller
    /// `max_image_size`, one cell at a time, until its grid fits.
    pub fn token_grid(&self, width: u32, height: u32) -> Result<(u32, u32), String> {
        let cell = self.cell_size();
        let limit = self.max_patches.map_or(u64::MAX, |p| p as u64);
        let merge = self.spatial_merge_size as u64 * self.spatial_merge_size as u64;
        let mut side = self.max_image_size.min(width.max(height).max(cell));
        loop {
            let (w, h) = self.token_grid_within(width, height, side)?;
            if w as u64 * h as u64 * merge <= limit {
                return Ok((w, h));
            }
            if side <= cell {
                return Err(format!("no image fits the vision tower's {limit} patches"));
            }
            side = side.saturating_sub(cell).max(cell);
        }
    }

    fn token_grid_within(&self, width: u32, height: u32, side: u32) -> Result<(u32, u32), String> {
        if width == 0 || height == 0 {
            return Err("image has a zero dimension".to_string());
        }
        let max_side = side as f64;
        let ratio = (height as f64 / max_side).max(width as f64 / max_side);
        let (w, h) = if ratio > 1.0 {
            let w = round_half_even(width as f64 / ratio).max(1);
            let h = round_half_even(height as f64 / ratio).max(1);
            (w, h)
        } else {
            (width as i64, height as i64)
        };
        let cell = self.cell_size() as i64;
        if cell <= 0 {
            return Err("cell size must be non-zero".to_string());
        }
        let width_tokens = (w - 1) / cell + 1;
        let height_tokens = (h - 1) / cell + 1;
        if width_tokens <= 0 || height_tokens <= 0 || width_tokens > u32::MAX as i64 || height_tokens > u32::MAX as i64 {
            return Err(format!("image grid {width_tokens}x{height_tokens} is unusable"));
        }
        Ok((width_tokens as u32, height_tokens as u32))
    }

    /// Resized pixel size `(width, height)` the processor hands to resize.
    pub fn resized_size(&self, width: u32, height: u32) -> Result<(u32, u32), String> {
        let (wt, ht) = self.token_grid(width, height)?;
        let cell = self.cell_size() as u64;
        let w = wt as u64 * cell;
        let h = ht as u64 * cell;
        if w > u32::MAX as u64 || h > u32::MAX as u64 {
            return Err(format!("resized size {w}x{h} overflows u32"));
        }
        Ok((w as u32, h as u32))
    }

    /// Pixel patch grid `[1, rows, cols]`; `rows`/`cols` are multiples of
    /// `spatial_merge_size`.
    pub fn patch_grid(&self, width: u32, height: u32) -> Result<Grid, String> {
        let (wt, ht) = self.token_grid(width, height)?;
        let rows = ht
            .checked_mul(self.spatial_merge_size)
            .ok_or_else(|| "patch grid overflows".to_string())?;
        let cols = wt
            .checked_mul(self.spatial_merge_size)
            .ok_or_else(|| "patch grid overflows".to_string())?;
        Ok([1, rows, cols])
    }
}

/// A processed image: the patch tensor, patch grid and 2-D patch positions.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcessedImage {
    /// Row-major patches in raster `(row, col)` order, each flattened as
    /// `(channel, patch_h, patch_w)`.
    pub pixel_values: Vec<f32>,
    /// Patch grid `[1, rows, cols]`.
    pub grid: Grid,
    /// `(row, col)` position of every patch, in the same raster order.
    pub position_ids: Vec<[u32; 2]>,
}

impl ProcessedImage {
    pub fn into_image_input(self) -> ImageInput {
        ImageInput { pixel_values: self.pixel_values, grid: self.grid }
    }
}

/// `_patch_grid_positions` for one image: raster `(row, col)` pairs.
pub fn patch_positions(grid: Grid) -> Vec<[u32; 2]> {
    let mut out = Vec::with_capacity((grid[1] as usize).saturating_mul(grid[2] as usize));
    for row in 0..grid[1] {
        for col in 0..grid[2] {
            out.push([row, col]);
        }
    }
    out
}

/// NemoChonk image processor.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct NemoChonkImageProcessor {
    pub config: NemoChonkImageProcConfig,
}

impl NemoChonkImageProcessor {
    pub fn new(config: NemoChonkImageProcConfig) -> Self {
        Self { config }
    }

    /// Decode PNG/JPEG bytes and process to `(pixel_values, grid)`.
    pub fn process_image(&self, bytes: &[u8]) -> Result<(Vec<f32>, Grid), String> {
        process_image_with(bytes, &self.config)
    }

    /// Process an already-decoded RGB image.
    pub fn process_rgb(&self, rgb: &RgbImage) -> Result<(Vec<f32>, Grid), String> {
        process_rgb(rgb, &self.config)
    }

    /// Decode and process into the structured result with position ids.
    pub fn process(&self, bytes: &[u8]) -> Result<ProcessedImage, String> {
        let (pixel_values, grid) = self.process_image(bytes)?;
        Ok(ProcessedImage { pixel_values, grid, position_ids: patch_positions(grid) })
    }

    /// Decode and process directly into the engine's [`ImageInput`].
    pub fn process_to_input(&self, bytes: &[u8]) -> Result<ImageInput, String> {
        Ok(self.process(bytes)?.into_image_input())
    }
}

/// Decode PNG/JPEG using the shared decoder, with Mistral's alpha rule.
///
/// `_convert_to_rgb` leaves an RGB image untouched, so an RGB PNG with `tRNS`
/// does not composite; every other mode with alpha/transparency is composited
/// onto opaque white (matching `alpha_over_white` / Pillow's paste mask).
pub fn decode_image(bytes: &[u8]) -> Result<RgbImage, String> {
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return crate::jpeg::decode_jpeg(bytes);
    }
    let orientation = png_exif_orientation(bytes);
    let ignore_alpha = png_color_type(bytes) == Some(2);
    match decode_png_raw(bytes)? {
        DecodedPng::Rgb(img) => Ok(match orientation {
            Some(o) => crate::jpeg::apply_orientation(img, o),
            None => img,
        }),
        DecodedPng::Rgba { width, height, data } => {
            let mut rgb = Vec::with_capacity(width as usize * height as usize * CHANNELS);
            for p in data.as_chunks::<4>().0 {
                let px = if ignore_alpha {
                    [p[0], p[1], p[2]]
                } else {
                    alpha_over_white([p[0], p[1], p[2]], p[3])
                };
                rgb.extend_from_slice(&px);
            }
            let img = RgbImage { width, height, data: rgb };
            Ok(match orientation {
                Some(o) => crate::jpeg::apply_orientation(img, o),
                None => img,
            })
        }
    }
}

fn png_color_type(bytes: &[u8]) -> Option<u8> {
    if bytes.len() >= 26
        && bytes[..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
        && &bytes[12..16] == b"IHDR"
    {
        Some(bytes[25])
    } else {
        None
    }
}

pub fn process_image(bytes: &[u8]) -> Result<(Vec<f32>, Grid), String> {
    process_image_with(bytes, &NemoChonkImageProcConfig::default())
}

pub fn process_image_with(
    bytes: &[u8],
    cfg: &NemoChonkImageProcConfig,
) -> Result<(Vec<f32>, Grid), String> {
    let rgb = decode_image(bytes)?;
    process_rgb(&rgb, cfg)
}

/// Resize, normalise and patchify an already-decoded RGB image.
pub fn process_rgb(
    rgb: &RgbImage,
    cfg: &NemoChonkImageProcConfig,
) -> Result<(Vec<f32>, Grid), String> {
    if rgb.width == 0 || rgb.height == 0 {
        return Err("image has a zero dimension".to_string());
    }
    if cfg.patch_size == 0 || cfg.spatial_merge_size == 0 || cfg.max_image_size == 0 {
        return Err("patch_size, spatial_merge_size and max_image_size must be non-zero".to_string());
    }
    let expected = (rgb.width as usize)
        .checked_mul(rgb.height as usize)
        .and_then(|n| n.checked_mul(CHANNELS))
        .ok_or_else(|| "image byte size overflows".to_string())?;
    if rgb.data.len() != expected {
        return Err(format!(
            "image buffer is {} bytes, expected {expected}",
            rgb.data.len()
        ));
    }
    let (dst_w, dst_h) = cfg.resized_size(rgb.width, rgb.height)?;
    let grid = cfg.patch_grid(rgb.width, rgb.height)?;
    let patches = cfg.rows_for(grid);
    let src: Vec<f32> = rgb.data.iter().map(|&v| v as f32).collect();
    let resized = resize_area_rgb_f32(&src, rgb.width, rgb.height, dst_w, dst_h);

    let ps = cfg.patch_size as usize;
    let rows = grid[1] as usize;
    let cols = grid[2] as usize;
    let stride = dst_w as usize * CHANNELS;
    let row_len = cfg.row_len();
    let mut out = vec![0.0f32; patches * row_len];
    let mut k = 0usize;
    for pr in 0..rows {
        for pc in 0..cols {
            let y0 = pr * ps;
            let x0 = pc * ps;
            for c in 0..CHANNELS {
                let mean = cfg.image_mean[c];
                let std = cfg.image_std[c];
                for ph in 0..ps {
                    let line = (y0 + ph) * stride + x0 * CHANNELS;
                    for pw in 0..ps {
                        let v = resized[line + pw * CHANNELS + c];
                        let scaled = v / 255.0f32;
                        out[k] = (scaled - mean) / std;
                        k += 1;
                    }
                }
            }
        }
    }
    debug_assert_eq!(k, out.len());
    Ok((out, grid))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_rule_matches_the_reference_dimensions() {
        let cfg = NemoChonkImageProcConfig::default();
        // width x height -> (width_tokens, height_tokens); the target is
        // width_tokens x height_tokens cells of 28 pixels.
        for &(w, h, wt, ht) in &[
            (1u32, 1u32, 1u32, 1u32),
            (28, 28, 1, 1),
            (29, 1, 2, 1),
            (640, 480, 23, 18),
            (1600, 29, 55, 1),
            (3080, 56, 55, 1),
            (4000, 5000, 44, 55),
        ] {
            assert_eq!(cfg.token_grid(w, h).unwrap(), (wt, ht), "{w}x{h}");
            assert_eq!(cfg.patch_grid(w, h).unwrap(), [1, ht * 2, wt * 2], "{w}x{h}");
            assert_eq!(cfg.resized_size(w, h).unwrap(), (wt * 28, ht * 28), "{w}x{h}");
        }
        assert!(cfg.token_grid(0, 1).is_err());
    }

    #[test]
    fn positions_are_raster_row_col_pairs() {
        assert_eq!(
            patch_positions([1, 2, 3]),
            vec![[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]
        );
    }

    #[test]
    fn tiny_triangle_is_normalised_and_packed_in_raster_order() {
        let cfg = NemoChonkImageProcConfig::default();
        let img = RgbImage::new(1, 1, vec![10, 20, 30]).unwrap();
        let (pv, grid) = process_rgb(&img, &cfg).unwrap();
        assert_eq!(grid, [1, 2, 2]);
        assert_eq!(pv.len(), 4 * cfg.row_len());
        let want = [
            ((10.0f32 / 255.0 - IMAGE_MEAN[0]) / IMAGE_STD[0]),
            ((20.0f32 / 255.0 - IMAGE_MEAN[1]) / IMAGE_STD[1]),
            ((30.0f32 / 255.0 - IMAGE_MEAN[2]) / IMAGE_STD[2]),
        ];
        let ps = cfg.patch_size as usize;
        for row in pv.chunks_exact(cfg.row_len()) {
            for c in 0..CHANNELS {
                let s = &row[c * ps * ps..(c + 1) * ps * ps];
                assert!(s.iter().all(|&v| v.to_bits() == want[c].to_bits()));
            }
        }
    }

    #[test]
    fn images_over_max_patches_are_scaled_down() {
        let grid = |max_patches, w, h| {
            NemoChonkImageProcConfig { max_patches, ..Default::default() }.patch_grid(w, h)
        };
        // the largest image of the reference, and a limit it just fits
        assert_eq!(grid(None, 4032, 3024).unwrap(), [1, 84, 110]);
        assert_eq!(grid(Some(84 * 110), 4032, 3024).unwrap(), [1, 84, 110]);
        // over the limit: smaller, same shape, close to the limit
        assert_eq!(grid(Some(4096), 4032, 3024).unwrap(), [1, 54, 72]);
        // under the limit: untouched
        assert_eq!(grid(Some(4096), 640, 480).unwrap(), grid(None, 640, 480).unwrap());
        assert_eq!(grid(Some(4), 5000, 1).unwrap(), [1, 2, 2]);
        assert!(grid(Some(3), 28, 28).unwrap_err().contains("no image fits"));
    }
}
