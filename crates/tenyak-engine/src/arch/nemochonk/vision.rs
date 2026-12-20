//! The NemoChonk (Pixtral) **vision tower**: patch embedding, 2-D RoPE, 30
//! plain non-causal transformer blocks (RMSNorm, SwiGLU), the pre-projector
//! RMSNorm, 2x2 channel-major patch merger and the vision-language adapter.
//!
//! # Pipeline
//!
//! ```text
//! images: &[ImageInput { pixel_values, grid: [1, rows, cols] }]
//!   -> patch rows [P, 588] BF16 (raster (row, col) order, (C, ph, pw))
//!   -> patch_conv linear        [P, H]
//!   -> ln_pre (RMSNorm)         [P, H]
//!   -> L x { attention_norm -> wq/wk/wv -> 2D pairwise RoPE
//!            -> non-causal per-image segment attention -> wo -> + residual
//!            -> ffn_norm -> w1 (gate), w3 (up) -> silu(gate) * up -> w2 -> + residual }
//!   -> pre_mm_projector_norm    [P, H]
//!   -> merge 2x2 feature-major  [P/4, 4H]
//!   -> merging_layer            [M, H]
//!   -> w_in -> gelu_tanh -> w_out -> [M, text_hidden] BF16
//! ```
//!
//! The tower shares the engine's cuBLASLt handle, `ops::rmsnorm`/`ops::silu_mul`/
//! `ops::add` and the existing vision kernels (`rope_pairwise`, segment
//! attention with head_dim 128 added to its dispatch), plus one small new
//! kernel for the feature-major 2x2 merger interleave.

use std::cell::RefCell;
use std::os::raw::c_void;
use std::rc::Rc;
use std::sync::Arc;

use tenyak_cuda::bufspec::{
    check_drift, observe_device, BufObservation, BufRow, BufTable,
};
use tenyak_cuda::{
    bf16_to_f32, f32_to_bf16, ops, vision as vk, DeviceBuf, Lt, Stream, MEMCPY_DEVICE_TO_DEVICE,
};
use tenyak_model::{ModelStore, NemoVisionConfig};

use crate::runner::ImageInput;
use crate::vision::{alloc, require_bf16};

const NORM_EPS: f32 = 1e-5;
const FLOOR: usize = 256;

/// Verification-only wrong behaviors, each of which must be rejected by the
/// vision check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemoVisionFault {
    /// Merger output laid out patch-major instead of feature-major.
    PatchMajorMerge,
    /// RoPE h/w frequency halves (and coordinates) swapped.
    SwappedRopeHw,
    /// One attention segment spanning every image in the call.
    CrossImageAttention,
}

// ------------------------------------------------------------------ weights

struct NemoLayerWeights {
    attention_norm: usize,
    wq: usize,
    wk: usize,
    wv: usize,
    wo: usize,
    ffn_norm: usize,
    w1: usize,
    w2: usize,
    w3: usize,
}

struct NemoVisionWeights {
    patch_conv: usize,
    ln_pre: usize,
    layers: Vec<NemoLayerWeights>,
    pre_projector_norm: usize,
    merging_layer: usize,
    w_in: usize,
    w_out: usize,
}

impl NemoVisionWeights {
    fn resolve(store: &ModelStore, cfg: &NemoVisionConfig) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let p = cfg.patch_size;
        let c = cfg.num_channels;
        let m = cfg.spatial_merge_size;
        let txt = cfg.text_hidden_size;

        let patch_conv = require_bf16(
            store,
            "vision_encoder.patch_conv.weight",
            &[h, c, p, p],
        )?;
        let ln_pre = require_bf16(store, "vision_encoder.ln_pre.weight", &[h])?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("vision_encoder.transformer.layers.{l}.");
            layers.push(NemoLayerWeights {
                attention_norm: require_bf16(store, &format!("{lp}attention_norm.weight"), &[h])?,
                wq: require_bf16(store, &format!("{lp}attention.wq.weight"), &[h, h])?,
                wk: require_bf16(store, &format!("{lp}attention.wk.weight"), &[h, h])?,
                wv: require_bf16(store, &format!("{lp}attention.wv.weight"), &[h, h])?,
                wo: require_bf16(store, &format!("{lp}attention.wo.weight"), &[h, h])?,
                ffn_norm: require_bf16(store, &format!("{lp}ffn_norm.weight"), &[h])?,
                w1: require_bf16(store, &format!("{lp}feed_forward.w1.weight"), &[inter, h])?,
                w2: require_bf16(store, &format!("{lp}feed_forward.w2.weight"), &[h, inter])?,
                w3: require_bf16(store, &format!("{lp}feed_forward.w3.weight"), &[inter, h])?,
            });
        }
        let pre_projector_norm =
            require_bf16(store, "pre_mm_projector_norm.weight", &[h])?;
        let merging_layer = require_bf16(
            store,
            "patch_merger.merging_layer.weight",
            &[h, h * m * m],
        )?;
        let w_in = require_bf16(
            store,
            "vision_language_adapter.w_in.weight",
            &[txt, h],
        )?;
        let w_out = require_bf16(
            store,
            "vision_language_adapter.w_out.weight",
            &[txt, txt],
        )?;
        Ok(Self {
            patch_conv,
            ln_pre,
            layers,
            pre_projector_norm,
            merging_layer,
            w_in,
            w_out,
        })
    }
}

// ----------------------------------------------------------------- geometry

struct NemoGeometry {
    grids: Vec<(usize, usize)>,
    patch_counts: Vec<usize>,
    merged_counts: Vec<usize>,
    positions: Vec<(i32, i32)>,
    cu_seqlens: Vec<i32>,
    total_patches: usize,
    total_merged: usize,
    max_seg_len: usize,
}

fn build_geometry(images: &[ImageInput], cfg: &NemoVisionConfig) -> Result<NemoGeometry, String> {
    if images.is_empty() {
        return Err("NemoChonk vision: no images".into());
    }
    let patch_elems = cfg.patch_elems();
    let max_side = cfg.max_grid_side();
    let mut grids = Vec::with_capacity(images.len());
    let mut patch_counts = Vec::with_capacity(images.len());
    let mut merged_counts = Vec::with_capacity(images.len());
    let mut positions = Vec::new();
    let mut cu_seqlens = vec![0i32];
    let mut total_patches = 0usize;
    for (i, img) in images.iter().enumerate() {
        let t = img.grid[0] as usize;
        let rows = img.grid[1] as usize;
        let cols = img.grid[2] as usize;
        if t != 1 {
            return Err(format!(
                "NemoChonk vision image {i}: only single-frame images are supported (grid[0] == 1, got {t})"
            ));
        }
        if rows == 0 || cols == 0 || !rows.is_multiple_of(2) || !cols.is_multiple_of(2) {
            return Err(format!(
                "NemoChonk vision image {i}: patch grid {rows}x{cols} must be positive and divisible by the merge size 2"
            ));
        }
        if rows > max_side || cols > max_side {
            return Err(format!(
                "NemoChonk vision image {i}: patch grid {rows}x{cols} exceeds the {max_side}x{max_side} RoPE table"
            ));
        }
        let n_patches = rows * cols;
        let want = n_patches * patch_elems;
        if img.pixel_values.len() != want {
            return Err(format!(
                "NemoChonk vision image {i}: pixel_values has {} elements, expected {want} for grid {:?}",
                img.pixel_values.len(),
                img.grid
            ));
        }
        grids.push((rows, cols));
        patch_counts.push(n_patches);
        merged_counts.push((rows / 2) * (cols / 2));
        total_patches += n_patches;
        let last = *cu_seqlens.last().unwrap();
        cu_seqlens.push(last + n_patches as i32);
        for r in 0..rows {
            for c in 0..cols {
                positions.push((r as i32, c as i32));
            }
        }
    }
    let total_merged: usize = merged_counts.iter().sum();
    let max_seg_len = patch_counts.iter().copied().max().unwrap_or(1).max(1);
    Ok(NemoGeometry {
        grids,
        patch_counts,
        merged_counts,
        positions,
        cu_seqlens,
        total_patches,
        total_merged,
        max_seg_len,
    })
}

/// Build the `[P, head_dim]` cos/sin tables for Pixtral's 2-D RoPE:
/// `freqs = theta^(-arange(0, head_dim, 2)/head_dim)`, row uses `freqs[::2]`
/// and col uses `freqs[1::2]`, followed by the adjacent-pair repeat expected
/// by `rope_pairwise`.  Positions are zero-based `(row, col)`.
fn build_rope_tables(
    head_dim: usize,
    theta: f64,
    positions: &[(i32, i32)],
    swap_hw: bool,
) -> (Vec<f32>, Vec<f32>) {
    let pairs = head_dim / 2;
    let half = head_dim / 4;
    let inv: Vec<f32> = (0..pairs)
        .map(|m| {
            let e = (2 * m) as f64 / head_dim as f64;
            (1.0 / theta.powf(e)) as f32
        })
        .collect();
    let mut cos = vec![0f32; positions.len() * head_dim];
    let mut sin = vec![0f32; positions.len() * head_dim];
    for (i, &(row, col)) in positions.iter().enumerate() {
        let (rh, cw) = if swap_hw { (col, row) } else { (row, col) };
        let base = i * head_dim;
        for j in 0..half {
            let (sr, cr) = (rh as f32 * inv[2 * j]).sin_cos();
            let (sc, cc) = (cw as f32 * inv[2 * j + 1]).sin_cos();
            let d0 = 2 * j;
            let d1 = 2 * (half + j);
            cos[base + d0] = cr;
            cos[base + d0 + 1] = cr;
            sin[base + d0] = sr;
            sin[base + d0 + 1] = sr;
            cos[base + d1] = cc;
            cos[base + d1 + 1] = cc;
            sin[base + d1] = sc;
            sin[base + d1 + 1] = sc;
        }
    }
    (cos, sin)
}

// ---------------------------------------------------------------- workspace

/// The ordered vision-workspace rows for up to `max_patches` patches (pure
/// metadata for the memory plan).
pub(crate) fn vision_workspace_rows(cfg: &NemoVisionConfig, max_patches: usize) -> Vec<BufRow> {
    NemoVisionWorkspace::specs(cfg, max_patches)
}

struct NemoVisionWorkspace {
    pixels: DeviceBuf,
    hidden: DeviceBuf,
    normed: DeviceBuf,
    q: DeviceBuf,
    k: DeviceBuf,
    v: DeviceBuf,
    q_rot: DeviceBuf,
    k_rot: DeviceBuf,
    attn: DeviceBuf,
    proj: DeviceBuf,
    gate: DeviceBuf,
    up: DeviceBuf,
    act: DeviceBuf,
    mlp: DeviceBuf,
    cos: DeviceBuf,
    sin: DeviceBuf,
    cu: DeviceBuf,
    merger_in: DeviceBuf,
    merged: DeviceBuf,
    adapter_hidden: DeviceBuf,
    mout: DeviceBuf,
}

impl NemoVisionWorkspace {
    fn max_merged(cfg: &NemoVisionConfig, max_patches: usize) -> usize {
        let m = cfg.spatial_merge_size * cfg.spatial_merge_size;
        max_patches.max(1).div_ceil(m.max(1)).max(1)
    }

    /// The ordered workspace rows, pure metadata for the memory plan.
    pub(crate) fn specs(cfg: &NemoVisionConfig, max_patches: usize) -> Vec<BufRow> {
        let p = max_patches.max(1);
        let merged = Self::max_merged(cfg, max_patches);
        let h = cfg.hidden_size;
        let bf = |rows: usize, cols: usize| rows * cols * 2;
        let f = |bytes: usize| bytes.max(FLOOR);
        vec![
            BufRow::device("pixels", f(bf(p, cfg.patch_elems()))),
            BufRow::device("hidden", f(bf(p, h))),
            BufRow::device("normed", f(bf(p, h))),
            BufRow::device("q", f(bf(p, h))),
            BufRow::device("k", f(bf(p, h))),
            BufRow::device("v", f(bf(p, h))),
            BufRow::device("q_rot", f(bf(p, h))),
            BufRow::device("k_rot", f(bf(p, h))),
            BufRow::device("attn", f(bf(p, h))),
            BufRow::device("proj", f(bf(p, h))),
            BufRow::device("gate", f(bf(p, cfg.intermediate_size))),
            BufRow::device("up", f(bf(p, cfg.intermediate_size))),
            BufRow::device("act", f(bf(p, cfg.intermediate_size))),
            BufRow::device("mlp", f(bf(p, h))),
            BufRow::device("cos", f(p * cfg.head_dim() * 4)),
            BufRow::device("sin", f(p * cfg.head_dim() * 4)),
            BufRow::device("cu", f(1024 * 4)),
            BufRow::device(
                "merger_in",
                f(bf(merged, h * cfg.spatial_merge_size * cfg.spatial_merge_size)),
            ),
            BufRow::device("merged", f(bf(merged, h))),
            BufRow::device("adapter_hidden", f(bf(merged, cfg.text_hidden_size))),
            BufRow::device("mout", f(bf(merged, cfg.text_hidden_size))),
        ]
    }

    fn buffers(&self) -> Vec<(&'static str, &DeviceBuf)> {
        vec![
            ("pixels", &self.pixels),
            ("hidden", &self.hidden),
            ("normed", &self.normed),
            ("q", &self.q),
            ("k", &self.k),
            ("v", &self.v),
            ("q_rot", &self.q_rot),
            ("k_rot", &self.k_rot),
            ("attn", &self.attn),
            ("proj", &self.proj),
            ("gate", &self.gate),
            ("up", &self.up),
            ("act", &self.act),
            ("mlp", &self.mlp),
            ("cos", &self.cos),
            ("sin", &self.sin),
            ("cu", &self.cu),
            ("merger_in", &self.merger_in),
            ("merged", &self.merged),
            ("adapter_hidden", &self.adapter_hidden),
            ("mout", &self.mout),
        ]
    }

    fn new(cfg: &NemoVisionConfig, max_patches: usize) -> Result<Self, String> {
        let table = BufTable::from_rows("nemochonk vision workspace", Self::specs(cfg, max_patches));
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let ws = Self {
            pixels: alloc(&mut cur, "pixels", "nemochonk vision pixels")?,
            hidden: alloc(&mut cur, "hidden", "nemochonk vision hidden")?,
            normed: alloc(&mut cur, "normed", "nemochonk vision normed")?,
            q: alloc(&mut cur, "q", "nemochonk vision q")?,
            k: alloc(&mut cur, "k", "nemochonk vision k")?,
            v: alloc(&mut cur, "v", "nemochonk vision v")?,
            q_rot: alloc(&mut cur, "q_rot", "nemochonk vision q_rot")?,
            k_rot: alloc(&mut cur, "k_rot", "nemochonk vision k_rot")?,
            attn: alloc(&mut cur, "attn", "nemochonk vision attn")?,
            proj: alloc(&mut cur, "proj", "nemochonk vision proj")?,
            gate: alloc(&mut cur, "gate", "nemochonk vision gate")?,
            up: alloc(&mut cur, "up", "nemochonk vision up")?,
            act: alloc(&mut cur, "act", "nemochonk vision act")?,
            mlp: alloc(&mut cur, "mlp", "nemochonk vision mlp")?,
            cos: alloc(&mut cur, "cos", "nemochonk vision cos")?,
            sin: alloc(&mut cur, "sin", "nemochonk vision sin")?,
            cu: alloc(&mut cur, "cu", "nemochonk vision cu")?,
            merger_in: alloc(&mut cur, "merger_in", "nemochonk vision merger_in")?,
            merged: alloc(&mut cur, "merged", "nemochonk vision merged")?,
            adapter_hidden: alloc(&mut cur, "adapter_hidden", "nemochonk vision adapter_hidden")?,
            mout: alloc(&mut cur, "mout", "nemochonk vision mout")?,
        };
        cur.finish().map_err(|e| e.to_string())?;
        check_drift("nemochonk vision workspace", table.rows(), &ws.observations())
            .map_err(|e| e.to_string())?;
        Ok(ws)
    }

    fn observations(&self) -> Vec<BufObservation> {
        self.buffers()
            .into_iter()
            .map(|(name, buf)| observe_device(name, None, buf, None))
            .collect()
    }

    fn device_bytes(&self) -> usize {
        self.buffers()
            .into_iter()
            .filter(|(_, b)| b.is_owned())
            .map(|(_, b)| b.bytes())
            .sum()
    }
}

fn grow_cu(bytes: usize) -> Result<DeviceBuf, String> {
    let table = BufTable::from_rows("nemochonk vision cu", [BufRow::device("cu", bytes.max(FLOOR))]);
    let mut cur = table.cursor().map_err(|e| e.to_string())?;
    let cu = alloc(&mut cur, "cu", "nemochonk vision cu")?;
    cur.finish().map_err(|e| e.to_string())?;
    Ok(cu)
}

// ------------------------------------------------------------------- tower

/// NemoChonk/Pixtral vision encoder and multimodal projector.
pub struct NemoVisionTower {
    cfg: NemoVisionConfig,
    weights: NemoVisionWeights,
    store: Arc<ModelStore>,
    lt: Rc<Lt>,
    ws: NemoVisionWorkspace,
    max_patches: usize,
    capture: bool,
    captures: RefCell<Vec<(String, Vec<f32>)>>,
    fault: Option<NemoVisionFault>,
}

impl NemoVisionTower {
    pub fn load(
        store: Arc<ModelStore>,
        cfg: &NemoVisionConfig,
        max_patches: usize,
    ) -> Result<Self, String> {
        let lt = Rc::new(Lt::new(64).ok_or("nemochonk vision cuBLASLt init failed")?);
        Self::load_with_lt(store, cfg, max_patches, lt)
    }

    pub fn load_with_lt(
        store: Arc<ModelStore>,
        cfg: &NemoVisionConfig,
        max_patches: usize,
        lt: Rc<Lt>,
    ) -> Result<Self, String> {
        cfg.validate()?;
        if max_patches == 0 {
            return Err("nemochonk vision: max_patches must be > 0".into());
        }
        let weights = NemoVisionWeights::resolve(&store, cfg)?;
        let ws = NemoVisionWorkspace::new(cfg, max_patches)?;
        Ok(Self {
            cfg: cfg.clone(),
            weights,
            store,
            lt,
            ws,
            max_patches,
            capture: false,
            captures: RefCell::new(Vec::new()),
            fault: None,
        })
    }

    pub fn max_patches(&self) -> usize {
        self.max_patches
    }

    pub fn text_hidden_size(&self) -> usize {
        self.cfg.text_hidden_size
    }

    pub fn device_bytes(&self) -> usize {
        self.ws.device_bytes()
    }

    /// Verification only: capture the named intermediate tensors.
    pub fn set_capture(&mut self, on: bool) {
        self.capture = on;
        if !on {
            self.captures.borrow_mut().clear();
        }
    }

    pub fn take_captures(&mut self) -> Vec<(String, Vec<f32>)> {
        std::mem::take(&mut *self.captures.borrow_mut())
    }

    /// Verification only: run with a deliberately wrong behavior.
    pub fn set_fault(&mut self, fault: Option<NemoVisionFault>) {
        self.fault = fault;
    }

    fn cap(&self, stream: &Stream, name: &str, p: *const c_void, n: usize) {
        if !self.capture {
            return;
        }
        stream.sync().expect("capture sync");
        let mut bits = vec![0u16; n];
        let rc = unsafe {
            tenyak_cuda::device_to_host(bits.as_mut_ptr() as *mut c_void, p, n * 2)
        };
        assert_eq!(rc, 0, "capture {name}");
        self.captures
            .borrow_mut()
            .push((name.to_string(), bits.into_iter().map(bf16_to_f32).collect()));
    }

    fn cap_host(&self, name: &str, values: Vec<f32>) {
        if self.capture {
            self.captures.borrow_mut().push((name.to_string(), values));
        }
    }

    fn linear(
        &self,
        stream: &Stream,
        a: *const c_void,
        w: usize,
        c: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        label: &str,
    ) -> Result<(), String> {
        let weight = self.store.device_ptr(w)?;
        self.lt
            .gemm_bf16_raw(stream, a, weight, c, m, n, k)
            .map_err(|e| format!("{label}: {e}"))
    }

    /// Encode `images` into a caller-provided BF16 device buffer
    /// `[total_tokens, text_hidden_size]`, returning `total_tokens`.
    pub fn encode_into(
        &mut self,
        stream: &Stream,
        images: &[ImageInput],
        out: &mut DeviceBuf,
    ) -> Result<usize, String> {
        let cap_tokens = out.bytes() / (self.cfg.text_hidden_size * 2);
        self.encode_into_ptr(stream, images, out.as_ptr(), cap_tokens)
    }

    /// Encode `images` into `dst_ptr` with capacity `dst_cap_tokens` tokens,
    /// returning the number of merged tokens written.
    pub fn encode_into_ptr(
        &mut self,
        stream: &Stream,
        images: &[ImageInput],
        dst_ptr: *mut c_void,
        dst_cap_tokens: usize,
    ) -> Result<usize, String> {
        if images.is_empty() {
            return Ok(0);
        }
        let total_tokens = self.run(stream, images)?;
        if total_tokens > dst_cap_tokens {
            return Err(format!(
                "nemochonk vision encode_into_ptr: output holds {dst_cap_tokens} tokens, need {total_tokens}"
            ));
        }
        let bytes = total_tokens * self.cfg.text_hidden_size * 2;
        tenyak_cuda::memcpy_async(
            dst_ptr,
            self.ws.mout.as_ptr(),
            bytes,
            MEMCPY_DEVICE_TO_DEVICE,
            stream,
        )
        .map_err(|e| format!("nemochonk vision out D2D: {e}"))?;
        Ok(total_tokens)
    }

    /// Encode `images` and return host FP32 `[total_tokens * text_hidden_size]`.
    pub fn encode(&mut self, stream: &Stream, images: &[ImageInput]) -> Result<Vec<f32>, String> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let total_tokens = self.run(stream, images)?;
        stream
            .sync()
            .map_err(|e| format!("nemochonk vision sync: {e}"))?;
        let mut bits = vec![0u16; total_tokens * self.cfg.text_hidden_size];
        self.ws
            .mout
            .copy_to_host(&mut bits)
            .map_err(|e| format!("nemochonk vision out D2H: {e}"))?;
        Ok(bits.into_iter().map(bf16_to_f32).collect())
    }

    fn run(&mut self, stream: &Stream, images: &[ImageInput]) -> Result<usize, String> {
        let geo = build_geometry(images, &self.cfg)?;
        let total_patches = geo.total_patches;
        if total_patches > self.max_patches {
            return Err(format!(
                "nemochonk vision: {total_patches} patches exceed the workspace's {} patches",
                self.max_patches
            ));
        }
        let total_merged = geo.total_merged;
        if self.capture {
            self.cap_host(
                "inputs.positions",
                geo.positions
                    .iter()
                    .flat_map(|&(r, c)| [r as f32, c as f32])
                    .collect(),
            );
            self.cap_host(
                "inputs.grids",
                geo.grids
                    .iter()
                    .flat_map(|&(r, c)| [r as f32, c as f32])
                    .collect(),
            );
            self.cap_host(
                "inputs.patch_counts",
                geo.patch_counts.iter().map(|&v| v as f32).collect(),
            );
            self.cap_host(
                "inputs.merged_counts",
                geo.merged_counts.iter().map(|&v| v as f32).collect(),
            );
            self.cap_host(
                "inputs.patches",
                images
                    .iter()
                    .flat_map(|img| img.pixel_values.iter().copied())
                    .collect(),
            );
        }

        // Upload the BF16 patch rows (the normalized float pixels are cast to
        // BF16 before the patch linear), the RoPE tables and the segment table.
        let mut pixels = Vec::with_capacity(total_patches * self.cfg.patch_elems());
        for img in images {
            pixels.extend(img.pixel_values.iter().map(|v| f32_to_bf16(*v)));
        }
        self.ws
            .pixels
            .copy_from_host(&pixels)
            .map_err(|e| format!("nemochonk vision pixels H2D: {e}"))?;
        let (cos, sin) = build_rope_tables(
            self.cfg.head_dim(),
            self.cfg.rope_theta,
            &geo.positions,
            self.fault == Some(NemoVisionFault::SwappedRopeHw),
        );
        self.ws
            .cos
            .copy_from_host(&cos)
            .map_err(|e| format!("nemochonk vision cos H2D: {e}"))?;
        self.ws
            .sin
            .copy_from_host(&sin)
            .map_err(|e| format!("nemochonk vision sin H2D: {e}"))?;
        let cu = if self.fault == Some(NemoVisionFault::CrossImageAttention) {
            vec![0i32, total_patches as i32]
        } else {
            geo.cu_seqlens.clone()
        };
        if cu.len() * 4 > self.ws.cu.bytes() {
            stream
                .sync()
                .map_err(|e| format!("nemochonk vision cu resize sync: {e}"))?;
            self.ws.cu = grow_cu(cu.len() * 4)?;
        }
        self.ws
            .cu
            .copy_from_host(&cu)
            .map_err(|e| format!("nemochonk vision cu H2D: {e}"))?;

        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let nh = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim();
        let p = total_patches;
        let merge = self.cfg.spatial_merge_size;

        // Patch embedding (no bias) then ln_pre.
        self.linear(
            stream,
            self.ws.pixels.as_ptr(),
            self.weights.patch_conv,
            self.ws.hidden.as_ptr(),
            p,
            h,
            self.cfg.patch_elems(),
            "nemochonk patch_conv",
        )?;
        self.cap(stream, "patch_linear", self.ws.hidden.as_ptr(), p * h);
        {
            let w = self.store.device_ptr(self.weights.ln_pre)?;
            ops::rmsnorm(
                stream,
                self.ws.hidden.as_ptr(),
                w,
                self.ws.normed.as_ptr(),
                p,
                h,
                NORM_EPS,
                false,
            )
            .map_err(|e| format!("nemochonk ln_pre: {e}"))?;
        }
        std::mem::swap(&mut self.ws.hidden, &mut self.ws.normed);
        self.cap(stream, "patch_embeds", self.ws.hidden.as_ptr(), p * h);

        let scale = (hd as f32).powf(-0.5);
        let (segments, max_seg_len) = if self.fault == Some(NemoVisionFault::CrossImageAttention) {
            (1usize, total_patches)
        } else {
            (images.len(), geo.max_seg_len)
        };
        for l in 0..self.weights.layers.len() {
            let lw = &self.weights.layers[l];

            // attention_norm -> wq/wk/wv -> RoPE -> attention -> wo -> residual
            {
                let w = self.store.device_ptr(lw.attention_norm)?;
                ops::rmsnorm(
                    stream,
                    self.ws.hidden.as_ptr(),
                    w,
                    self.ws.normed.as_ptr(),
                    p,
                    h,
                    NORM_EPS,
                    false,
                )
                .map_err(|e| format!("nemochonk layer {l} attention_norm: {e}"))?;
            }
            self.cap(
                stream,
                &format!("layer.{l}.attention_norm"),
                self.ws.normed.as_ptr(),
                p * h,
            );
            self.linear(
                stream,
                self.ws.normed.as_ptr(),
                lw.wq,
                self.ws.q.as_ptr(),
                p,
                h,
                h,
                &format!("nemochonk layer {l} wq"),
            )?;
            self.linear(
                stream,
                self.ws.normed.as_ptr(),
                lw.wk,
                self.ws.k.as_ptr(),
                p,
                h,
                h,
                &format!("nemochonk layer {l} wk"),
            )?;
            self.linear(
                stream,
                self.ws.normed.as_ptr(),
                lw.wv,
                self.ws.v.as_ptr(),
                p,
                h,
                h,
                &format!("nemochonk layer {l} wv"),
            )?;
            self.cap(stream, &format!("layer.{l}.v"), self.ws.v.as_ptr(), p * h);
            vk::rope_pairwise(
                stream,
                self.ws.q.as_ptr(),
                self.ws.q_rot.as_ptr(),
                self.ws.cos.as_ptr(),
                self.ws.sin.as_ptr(),
                p,
                nh,
                hd,
                0,
                h,
                0,
                h,
            )
            .map_err(|e| format!("nemochonk layer {l} rope q: {e}"))?;
            vk::rope_pairwise(
                stream,
                self.ws.k.as_ptr(),
                self.ws.k_rot.as_ptr(),
                self.ws.cos.as_ptr(),
                self.ws.sin.as_ptr(),
                p,
                nh,
                hd,
                0,
                h,
                0,
                h,
            )
            .map_err(|e| format!("nemochonk layer {l} rope k: {e}"))?;
            self.cap(
                stream,
                &format!("layer.{l}.q_rope"),
                self.ws.q_rot.as_ptr(),
                p * h,
            );
            self.cap(
                stream,
                &format!("layer.{l}.k_rope"),
                self.ws.k_rot.as_ptr(),
                p * h,
            );
            vk::attn(
                stream,
                self.ws.q_rot.as_ptr(),
                self.ws.k_rot.as_ptr(),
                self.ws.v.as_ptr(),
                self.ws.cu.as_ptr(),
                self.ws.attn.as_ptr(),
                p,
                nh,
                hd,
                segments,
                max_seg_len,
                0,
                h,
                0,
                h,
                0,
                h,
                scale,
            )
            .map_err(|e| format!("nemochonk layer {l} attn: {e}"))?;
            self.linear(
                stream,
                self.ws.attn.as_ptr(),
                lw.wo,
                self.ws.proj.as_ptr(),
                p,
                h,
                h,
                &format!("nemochonk layer {l} wo"),
            )?;
            self.cap(stream, &format!("layer.{l}.attn_out"), self.ws.proj.as_ptr(), p * h);
            ops::add(
                stream,
                self.ws.hidden.as_ptr(),
                self.ws.proj.as_ptr(),
                self.ws.hidden.as_ptr(),
                p * h,
            )
            .map_err(|e| format!("nemochonk layer {l} attn residual: {e}"))?;
            self.cap(stream, &format!("layer.{l}.h"), self.ws.hidden.as_ptr(), p * h);

            // ffn_norm -> gate/up -> silu(gate) * up -> w2 -> residual
            {
                let w = self.store.device_ptr(lw.ffn_norm)?;
                ops::rmsnorm(
                    stream,
                    self.ws.hidden.as_ptr(),
                    w,
                    self.ws.normed.as_ptr(),
                    p,
                    h,
                    NORM_EPS,
                    false,
                )
                .map_err(|e| format!("nemochonk layer {l} ffn_norm: {e}"))?;
            }
            self.cap(
                stream,
                &format!("layer.{l}.ffn_norm"),
                self.ws.normed.as_ptr(),
                p * h,
            );
            self.linear(
                stream,
                self.ws.normed.as_ptr(),
                lw.w1,
                self.ws.gate.as_ptr(),
                p,
                inter,
                h,
                &format!("nemochonk layer {l} w1"),
            )?;
            self.linear(
                stream,
                self.ws.normed.as_ptr(),
                lw.w3,
                self.ws.up.as_ptr(),
                p,
                inter,
                h,
                &format!("nemochonk layer {l} w3"),
            )?;
            ops::silu_mul(
                stream,
                self.ws.gate.as_ptr(),
                self.ws.up.as_ptr(),
                self.ws.act.as_ptr(),
                p * inter,
            )
            .map_err(|e| format!("nemochonk layer {l} silu_mul: {e}"))?;
            self.linear(
                stream,
                self.ws.act.as_ptr(),
                lw.w2,
                self.ws.mlp.as_ptr(),
                p,
                h,
                inter,
                &format!("nemochonk layer {l} w2"),
            )?;
            self.cap(stream, &format!("layer.{l}.ffn_out"), self.ws.mlp.as_ptr(), p * h);
            ops::add(
                stream,
                self.ws.hidden.as_ptr(),
                self.ws.mlp.as_ptr(),
                self.ws.hidden.as_ptr(),
                p * h,
            )
            .map_err(|e| format!("nemochonk layer {l} ffn residual: {e}"))?;
            self.cap(stream, &format!("layer.{l}.out"), self.ws.hidden.as_ptr(), p * h);
        }
        self.cap(stream, "final", self.ws.hidden.as_ptr(), p * h);

        // pre-projector norm, per patch
        {
            let w = self.store.device_ptr(self.weights.pre_projector_norm)?;
            ops::rmsnorm(
                stream,
                self.ws.hidden.as_ptr(),
                w,
                self.ws.normed.as_ptr(),
                p,
                h,
                NORM_EPS,
                false,
            )
            .map_err(|e| format!("nemochonk pre_projector_norm: {e}"))?;
        }
        self.cap(stream, "pre_projector_norm", self.ws.normed.as_ptr(), p * h);

        // Merger: per image, 2x2 feature-major interleave then linear.
        let mut src_row = 0usize;
        let mut dst_row = 0usize;
        let patch_major = self.fault == Some(NemoVisionFault::PatchMajorMerge);
        for &(rows, cols) in &geo.grids {
            let blocks = (rows / 2) * (cols / 2);
            let src = unsafe { crate::vision::at(self.ws.normed.as_ptr(), src_row * h * 2) };
            let dst = unsafe { crate::vision::at(self.ws.merger_in.as_ptr(), dst_row * h * merge * merge * 2) };
            vk::nemo_merge_patches(stream, src, dst, rows, cols, h, patch_major)
                .map_err(|e| format!("nemochonk merger interleave: {e}"))?;
            src_row += rows * cols;
            dst_row += blocks;
        }
        let merged_w = h * merge * merge;
        self.cap(
            stream,
            "merger_input",
            self.ws.merger_in.as_ptr(),
            total_merged * merged_w,
        );
        self.linear(
            stream,
            self.ws.merger_in.as_ptr(),
            self.weights.merging_layer,
            self.ws.merged.as_ptr(),
            total_merged,
            h,
            merged_w,
            "nemochonk merging_layer",
        )?;
        self.cap(stream, "merged", self.ws.merged.as_ptr(), total_merged * h);

        // Adapter: w_in -> gelu_tanh -> w_out.
        let txt = self.cfg.text_hidden_size;
        self.linear(
            stream,
            self.ws.merged.as_ptr(),
            self.weights.w_in,
            self.ws.adapter_hidden.as_ptr(),
            total_merged,
            txt,
            h,
            "nemochonk adapter w_in",
        )?;
        vk::gelu_tanh(stream, self.ws.adapter_hidden.as_ptr(), total_merged * txt)
            .map_err(|e| format!("nemochonk adapter gelu: {e}"))?;
        self.cap(
            stream,
            "adapter_gelu",
            self.ws.adapter_hidden.as_ptr(),
            total_merged * txt,
        );
        self.linear(
            stream,
            self.ws.adapter_hidden.as_ptr(),
            self.weights.w_out,
            self.ws.mout.as_ptr(),
            total_merged,
            txt,
            txt,
            "nemochonk adapter w_out",
        )?;
        self.cap(stream, "projected", self.ws.mout.as_ptr(), total_merged * txt);

        Ok(total_merged)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg() -> NemoVisionConfig {
        NemoVisionConfig {
            hidden_size: 128,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            patch_size: 14,
            spatial_merge_size: 2,
            num_channels: 3,
            image_size: 1540,
            max_image_size: 1540,
            rope_theta: 10_000.0,
            image_token_id: 10,
            image_break_token_id: 12,
            image_end_token_id: 13,
            mm_projector_id: "patch_merge".into(),
            add_pre_mm_projector_layer_norm: true,
            adapter_bias: false,
            projector_gelu_tanh_approximate: true,
            text_hidden_size: 128,
        }
    }

    #[test]
    fn geometry_is_raster_and_segments_per_image() {
        let cfg = tiny_cfg();
        let img = |grid: [u32; 3]| ImageInput {
            pixel_values: vec![0.0; (grid[1] * grid[2]) as usize * cfg.patch_elems()],
            grid,
        };
        let geo = build_geometry(&[img([1, 2, 4]), img([1, 4, 2])], &cfg).unwrap();
        assert_eq!(geo.total_patches, 16);
        assert_eq!(geo.total_merged, 4);
        assert_eq!(geo.patch_counts, vec![8, 8]);
        assert_eq!(geo.merged_counts, vec![2, 2]);
        assert_eq!(geo.cu_seqlens, vec![0, 8, 16]);
        assert_eq!(geo.grids, vec![(2, 4), (4, 2)]);
        assert_eq!(&geo.positions[..8], &[(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)]);
        assert_eq!(&geo.positions[8..12], &[(0, 0), (0, 1), (1, 0), (1, 1)]);
        assert_eq!(geo.max_seg_len, 8);
    }

    #[test]
    fn rope_is_zero_based_and_h_w_split() {
        let cfg = tiny_cfg();
        let head_dim = cfg.head_dim();
        let positions = [(0, 0), (0, 1), (1, 0), (1, 1)];
        let (cos, sin) = build_rope_tables(head_dim, cfg.rope_theta, &positions, false);
        assert_eq!(cos.len(), positions.len() * head_dim);
        for d in 0..head_dim {
            assert_eq!(cos[d], 1.0);
            assert_eq!(sin[d], 0.0);
        }
        let half = head_dim / 4;
        let inv = |m: usize| (1.0 / cfg.rope_theta.powf((2 * m) as f64 / head_dim as f64)) as f32;
        let check = |idx: usize, row: f32, col: f32| {
            let base = idx * head_dim;
            for j in 0..half {
                let (sr, cr) = (row * inv(2 * j)).sin_cos();
                let (sc, cc) = (col * inv(2 * j + 1)).sin_cos();
                assert!((cos[base + 2 * j] - cr).abs() < 1e-6);
                assert_eq!(cos[base + 2 * j], cos[base + 2 * j + 1]);
                assert!((sin[base + 2 * j] - sr).abs() < 1e-6);
                assert_eq!(sin[base + 2 * j], sin[base + 2 * j + 1]);
                let d1 = 2 * (half + j);
                assert!((cos[base + d1] - cc).abs() < 1e-6);
                assert_eq!(cos[base + d1], cos[base + d1 + 1]);
                assert!((sin[base + d1] - sc).abs() < 1e-6);
                assert_eq!(sin[base + d1], sin[base + d1 + 1]);
            }
        };
        check(1, 0.0, 1.0);
        check(2, 1.0, 0.0);
        // Swapping h and w swaps the two directions' tables.
        let (cos_swap, _) = build_rope_tables(head_dim, cfg.rope_theta, &positions, true);
        assert_eq!(&cos_swap[head_dim..2 * head_dim], &cos[2 * head_dim..3 * head_dim]);
        assert_eq!(&cos_swap[2 * head_dim..3 * head_dim], &cos[head_dim..2 * head_dim]);
    }

    #[test]
    fn workspace_specs_match_the_allocations() {
        let cfg = tiny_cfg();
        for p in [1usize, 4, 1564, 12100] {
            let rows = NemoVisionWorkspace::specs(&cfg, p);
            let table = BufTable::from_rows("nemochonk vision workspace", rows.clone());
            table.validate().unwrap();
            assert_eq!(rows.len(), 21);
            assert_eq!(rows[0].spec.bytes, (p.max(1) * cfg.patch_elems() * 2).max(FLOOR));
        }
    }
}
