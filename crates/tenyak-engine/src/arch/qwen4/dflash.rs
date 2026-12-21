//! DFlash2 block-diffusion drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`).
//!
//! A separate 5-layer dense model that proposes `block - 1` tokens in one
//! forward from the target's hidden states.  What it reads from the trunk is
//! the hyper-connection pre-mixed **attention input** of layers 20, 24, 28,
//! 32 and 36 (`target_layer_ids` 19/23/27/31/35 + 1 — SGLang's "capture the
//! input of layer id+1" convention, measured: every other candidate tensor
//! collapses the accept length, `docs/research/README.md`).
//!
//! Every trunk forward copies those five `[rows, 2048]` tensors into a tap
//! buffer, projects them (`hidden_norm(fc(concat))`) and writes each layer's
//! context K/V into a per-slot ring of `RING` positions.  A draft step then
//! runs the block `[anchor, MASK x (block-1)]` at positions `l .. l+block`
//! over that ring (sliding window 2048) and walks the candidate selector.
//!
//! Semantics follow SGLang `models/dflash.py` + `speculative/dflash_worker_v2.py`;
//! `tools/oracle/dflash2_ref.py` is the PyTorch reference.

use std::os::raw::c_void;
use std::path::Path;

use tenyak_cuda::bufspec::{BufRow, BufTable};
use tenyak_cuda::{dflash as dk, ops, DeviceBuf};
use tenyak_model::safetensors::ShardHeader;

use crate::spec::{dflash_tau, running_products, DraftBatch, DraftDriver, DrafterCaps, DrafterOps, OneDraft};
use crate::Engine;

const H: usize = 2048;
pub(crate) const DRAFT_PREFIX: usize = 65536;
/// The Qwen4 tokenizer's special tokens start here (`scheduler.rs` calls it
/// `SPECIAL_FIRST`).  They sit past `DRAFT_PREFIX`, so the draft vocabulary
/// could never propose them until #25.
const CTRL_FIRST: u32 = 248044;

const NL: usize = 5;
const QKV: usize = 2560; // 16*128 q + 2*128 k + 2*128 v
const FF: usize = 6144;
const RANK: usize = 256;
const NTAP: usize = 5;
const MASK_ID: u32 = 248077;
const THETA: f32 = 1.0e7;
const EPS: f32 = 1e-6;
const GROUP: usize = 16;
pub const WINDOW: usize = 2048;
/// Ring positions per slot: the window plus room for a verify's rows, so a
/// verify's (possibly rejected) rows never alias a position still in the
/// next draft's window.
const RING: usize = WINDOW + 64;
/// bf16 per ring position per layer: k heads then v heads (2 x 2 x 128).
const KVROW: usize = 512;
/// Bytes of one slot's context ring.
pub const RING_BYTES: usize = NL * RING * KVROW * 2;
pub const MAX_BLOCK: usize = 8;
const NSPLIT: usize = 8;
/// The target layers whose attention input is tapped.
pub const TAP_LAYERS: [usize; NTAP] = [20, 24, 28, 32, 36];

#[derive(Default, Clone, Copy)]
struct LayerOff {
    qkv: usize,
    o: usize,
    gate: usize,
    up: usize,
    down: usize,
    in_ln: usize,
    post_ln: usize,
    q_norm: usize,
    k_norm: usize,
    att_base: usize,
    att_proj: usize,
    mlp_base: usize,
    mlp_proj: usize,
}

pub struct DflashDraft {
    w: DeviceBuf,
    lo: [LayerOff; NL],
    fc: usize,
    hidden_norm: usize,
    norm: usize,
    hproj: usize,
    pred_cb: usize,
    succ_cb: usize,
    kv_all: usize,
    knorm_all: usize,
    /// Verify width: the anchor plus `block - 1` proposals.
    pub block: usize,
    /// `[slots][NL][RING][KVROW]` bf16.
    cache: DeviceBuf,
    slots: usize,
    // trunk-side context buffers, `[max_rows, ..]`
    pub(crate) taps: DeviceBuf,
    ctx_proj: DeviceBuf,
    ctx_kv: DeviceBuf,
    pub(crate) max_rows: usize,
    // draft-step buffers
    ids: DeviceBuf,
    anchor: DeviceBuf,
    x: DeviceBuf,
    r: DeviceBuf,
    n: DeviceBuf,
    n2: DeviceBuf,
    cproj: DeviceBuf,
    qkv: DeviceBuf,
    att: DeviceBuf,
    g: DeviceBuf,
    u: DeviceBuf,
    act: DeviceBuf,
    logits: DeviceBuf,
    /// Packed E4M3 copies of the draft-step GEMM weights, when
    /// `TENYAK_DFLASH_FP8=1`.
    wq: Option<DeviceBuf>,
    /// `(bf16 byte offset, fp8 byte offset, scale)` per quantised tensor.
    wq_scale: Vec<(usize, usize, f32)>,
    /// E4M3 copy of the trunk's draft-vocabulary prefix and its scale, when
    /// `TENYAK_DFLASH_FP8=1`.
    head_q: Option<(DeviceBuf, f32)>,
    tk_v: DeviceBuf,
    tk_i: DeviceBuf,
    cand_v: DeviceBuf,
    cand_i: DeviceBuf,
    /// Second top-16 set: the control-token slice of `lm_head`, so a draft can
    /// propose `</think>` / `<tool_call>` / `<|im_end|>` (issue #25).
    ctrl_v: DeviceBuf,
    ctrl_i: DeviceBuf,
    /// Merge output.  `k_df_merge16` declares every pointer `__restrict__`, so
    /// its output must not alias an input -- writing the merge back into
    /// `ctrl_*` was undefined behaviour, benign only because a warp reads
    /// before it writes.
    mrg_v: DeviceBuf,
    mrg_i: DeviceBuf,
    hp: DeviceBuf,
    out: DeviceBuf,
    ml: DeviceBuf,
    acc: DeviceBuf,
    vocab: usize,
    /// Per draft row of the last `dflash_draft`: the chosen token's softmax
    /// probability over that row's top 16 logits (an over-estimate of the
    /// full-vocab probability, used only to decide how much to verify).
    pub conf: Vec<f32>,
    /// Fingerprint of the drafter checkpoint (file length + header hash +
    /// block + FP8 flag) so the disk prefix store rejects snapshots from a
    /// different drafter.
    fingerprint: (u64, u64, usize, bool),
}

/// Round to nearest E4M3 (OCP `E4M3FN`), saturating.  This is the inverse of
/// what `k_skinny_fp8` decodes, so it has to cover the subnormal range exactly:
///
///   e == 0        subnormal: value = m * 2^-9
///   1 <= e <= 15  normal:    value = 2^(e-7) * (1 + m/8)
///   0x7f          NaN, 0x7e  the largest finite value (448)
///
/// An earlier version returned 0 below 2^-9 and then computed a negative
/// mantissa for the rest of the subnormal range, so every subnormal decoded to
/// twice its value and the smallest normals collapsed to zero.  The drafter's
/// weights are normalised by a per-tensor scale, so those magnitudes are real.
fn e4m3_rn(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7f;
    }
    if x.is_infinite() {
        return if x < 0.0 { 0xfe } else { 0x7e };
    }
    let sign = if x < 0.0 { 0x80u8 } else { 0 };
    let a = x.abs();
    if a == 0.0 {
        return sign;
    }
    // Subnormal: value = m * 2^-9, so m = round(a * 2^9).  Rounding up past 7
    // carries into the smallest normal (0x08 = 2^-6); clamping to 7 instead
    // left a in [0.014648, 0.015625) decoding to 0.01367, a 7.6% error.
    if a < 2f32.powi(-6) {
        let m = (a * 2f32.powi(9)).round() as u32;
        return sign | (m.min(8) as u8);
    }
    let e = a.log2().floor() as i32 + 7;
    if e > 15 {
        return sign | 0x7e; // saturate to 448
    }
    // Mantissa from the residual after the leading power of two, round-half-even.
    let frac = ((a / 2f32.powi(e - 7)) - 1.0) * 8.0;
    let mut m = frac.floor() as u32;
    let rem = frac - m as f32;
    if rem > 0.5 || (rem == 0.5 && m % 2 == 1) {
        m += 1;
    }
    if m > 7 {
        // rounding carried into the next binade
        let e = e + 1;
        if e > 15 {
            return sign | 0x7e;
        }
        return sign | ((e as u8) << 3);
    }
    let code = sign | ((e as u8) << 3) | (m as u8);
    // E4M3FN reserves 0x7f/0xff (e=15, m=7) for NaN.  a in [480, 496) gives
    // e=15, m=7 exactly and fell through both guards above, so a value that
    // is perfectly finite round-tripped to NaN.  Saturate to 448 instead.
    if (code & 0x7f) == 0x7f {
        return sign | 0x7e;
    }
    code
}

/// One checked 256-aligned layout walk for the DFlash2 checkpoint: validates
/// every tensor span against the file length and computes the packed device
/// weight length and each tensor's offset in it.  No payload is read; the
/// loader must build the same bytes in the same order.
#[derive(Clone, Debug)]
pub(crate) struct DflashLayout {
    pub file_len: u64,
    pub packed_len: u64,
}

pub(crate) fn dflash_layout(
    file_len: u64,
    hdr: &ShardHeader,
    vocab: usize,
) -> Result<DflashLayout, String> {
    let data_len = file_len
        .checked_sub(hdr.data_start as u64)
        .ok_or("dflash: header longer than the file")?;
    let meta = |name: &str, numel: usize| -> Result<(u64, u64), String> {
        let m = hdr.tensors.get(name).ok_or_else(|| format!("dflash: missing tensor {name}"))?;
        let len = m
            .end
            .checked_sub(m.start)
            .ok_or_else(|| format!("dflash: {name} has a reversed byte span"))?;
        let expected = numel.checked_mul(2).ok_or_else(|| format!("dflash: {name} bytes overflow"))?;
        if len != expected {
            return Err(format!("dflash: {name} has {len} bytes, expected {expected}"));
        }
        let end = hdr
            .data_start
            .checked_add(m.end)
            .ok_or_else(|| format!("dflash: {name} span overflows usize"))?;
        if end as u64 > file_len || m.end as u64 > data_len || m.start > m.end {
            return Err(format!("dflash: {name} span [{}..{}) is outside the {file_len}-byte file", m.start, m.end));
        }
        Ok((len as u64, m.end as u64))
    };
    let mut host_len = 0u64;
    let mut push = |names: &[(&str, usize)]| -> Result<u64, String> {
        host_len = host_len
            .checked_add(255)
            .map(|v| v & !255)
            .ok_or("dflash: packed layout alignment overflows u64")?;
        let at = host_len;
        for &(name, numel) in names {
            let (len, _) = meta(name, numel)?;
            host_len = host_len
                .checked_add(len)
                .ok_or("dflash: packed layout overflows u64")?;
        }
        Ok(at)
    };
    for l in 0..NL {
        let p = |s: &str| format!("layers.{l}.{s}");
        let qkv = [p("self_attn.q_proj.weight"), p("self_attn.k_proj.weight"), p("self_attn.v_proj.weight")];
        let qkv_ref: Vec<(&str, usize)> = qkv
            .iter()
            .enumerate()
            .map(|(i, n)| (n.as_str(), if i == 0 { H * H } else { 256 * H }))
            .collect();
        push(&qkv_ref)?;
        push(&[(&p("self_attn.o_proj.weight"), H * H)])?;
        push(&[(&p("mlp.gate_proj.weight"), FF * H)])?;
        push(&[(&p("mlp.up_proj.weight"), FF * H)])?;
        push(&[(&p("mlp.down_proj.weight"), H * FF)])?;
        push(&[(&p("input_layernorm.weight"), H)])?;
        push(&[(&p("post_attention_layernorm.weight"), H)])?;
        push(&[(&p("self_attn.q_norm.weight"), 128)])?;
        push(&[(&p("self_attn.k_norm.weight"), 128)])?;
        push(&[(&p("attention_conv.base_kernel"), 4 * H)])?;
        push(&[(&p("attention_conv.kernel_projection.weight"), 512 * H)])?;
        push(&[(&p("mlp_conv.base_kernel"), 4 * H)])?;
        push(&[(&p("mlp_conv.kernel_projection.weight"), 512 * H)])?;
    }
    push(&[("fc.weight", H * NTAP * H)])?;
    push(&[("hidden_norm.weight", H)])?;
    push(&[("norm.weight", H)])?;
    push(&[("candidate_selector.hidden_projection.weight", RANK * H)])?;
    push(&[("candidate_selector.predecessor_codebook", vocab * RANK)])?;
    push(&[("candidate_selector.successor_codebook", vocab * RANK)])?;
    {
        let mut names = Vec::new();
        for l in 0..NL {
            names.push((format!("layers.{l}.self_attn.k_proj.weight"), 256 * H));
            names.push((format!("layers.{l}.self_attn.v_proj.weight"), 256 * H));
        }
        let refs: Vec<(&str, usize)> = names.iter().map(|(n, e)| (n.as_str(), *e)).collect();
        push(&refs)?;
    }
    {
        let mut names = Vec::new();
        for l in 0..NL {
            names.push((format!("layers.{l}.self_attn.k_norm.weight"), 128));
        }
        let refs: Vec<(&str, usize)> = names.iter().map(|(n, e)| (n.as_str(), *e)).collect();
        push(&refs)?;
    }
    let packed_len = host_len;
    Ok(DflashLayout { file_len, packed_len })
}

/// Read only the bounded header of `dir/model.safetensors` and compute its
/// checked packed length (no payload read).  `Ok(None)` when the directory has
/// no weight file or it is empty.
pub fn dflash_meta(dir: &Path) -> Result<Option<(u64, u64)>, String> {
    use std::io::Read;
    let path = dir.join("model.safetensors");
    let file_len = match std::fs::metadata(&path) {
        Ok(m) => m.len(),
        Err(_) => return Ok(None),
    };
    if file_len == 0 {
        return Ok(None);
    }
    let mut f = std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut first = [0u8; 8];
    f.read_exact(&mut first).map_err(|e| format!("{}: {e}", path.display()))?;
    let n64 = u64::from_le_bytes(first);
    if 8u64
        .checked_add(n64)
        .is_none_or(|e| e > file_len)
    {
        return Err(format!("dflash: header length {n64} exceeds the {file_len}-byte file"));
    }
    let n = usize::try_from(n64).map_err(|_| format!("dflash: header length {n64} exceeds usize"))?;
    let total = n
        .checked_add(8)
        .ok_or_else(|| format!("dflash: header length {n64} overflows usize"))?;
    let mut buf = vec![0u8; total];
    buf[..8].copy_from_slice(&first);
    f.read_exact(&mut buf[8..]).map_err(|e| format!("{}: {e}", path.display()))?;
    // ShardHeader::parse checks 8 + n <= buf.len() and parses only the header
    let hdr = ShardHeader::parse(&buf)?;
    // vocab is validated by the layout walk against the checkpoint's own
    // codebook sizes; the drafter's target vocabulary comes from the model.
    // Read the vocab from the successor codebook's shape when present.
    let vocab = hdr
        .tensors
        .get("candidate_selector.successor_codebook")
        .and_then(|m| m.shape.first().copied())
        .ok_or("dflash: missing candidate_selector.successor_codebook")?;
    let layout = dflash_layout(file_len, &hdr, vocab)?;
    Ok(Some((layout.file_len, layout.packed_len)))
}

const LAYER_GEMM_ELEMS: [usize; 7] = [QKV * H, H * H, FF * H, FF * H, H * FF, 512 * H, 512 * H];
const HPROJ_ELEMS: usize = RANK * H;

fn packed_fp8_bytes() -> usize {
    NL * LAYER_GEMM_ELEMS.iter().sum::<usize>() + HPROJ_ELEMS
}

/// `(offset, own element count)` for each FP8 draft-step GEMM. The context
/// projections `fc` and `kv_all` stay BF16. Use each tensor's own length:
/// `push` interleaves norms, conv base kernels and the 242 MiB
/// of selector codebooks between them, and taking the amax over that span
/// inflates the scale.
fn quant_spans(lo: &[LayerOff; NL], hproj: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::with_capacity(NL * LAYER_GEMM_ELEMS.len() + 1);
    for o in lo {
        v.extend([o.qkv, o.o, o.gate, o.up, o.down, o.att_proj, o.mlp_proj].into_iter().zip(LAYER_GEMM_ELEMS));
    }
    v.push((hproj, HPROJ_ELEMS));
    v
}

fn e4m3_lut(scale: f32) -> Vec<u8> {
    (0..=u16::MAX)
        .map(|bits| e4m3_rn(f32::from_bits(u32::from(bits) << 16) / scale))
        .collect()
}

fn quantise_bf16(src: &[u8], dst: &mut [u8]) -> f32 {
    let (src, tail) = src.as_chunks::<2>();
    assert!(tail.is_empty());
    assert_eq!(src.len(), dst.len());
    // Magnitude bits have the same order as nonnegative BF16 values. Ignore
    // NaNs, as the scalar f32 max did, and keep infinities.
    let abs_max = src.iter().fold(0, |max, &bytes| {
        let abs = u16::from_le_bytes(bytes) & 0x7fff;
        max.max(if abs <= 0x7f80 { abs } else { 0 })
    });
    let amax = f32::from_bits(u32::from(abs_max) << 16);
    let scale = if amax > 0.0 { amax / 448.0 } else { 1.0 };
    let lut = e4m3_lut(scale);
    for (out, &bytes) in dst.iter_mut().zip(src) {
        *out = lut[usize::from(u16::from_le_bytes(bytes))];
    }
    scale
}

/// Quantise every GEMM span of `host` and `head_bf16` into their packed E4M3
/// buffers in parallel, returning the scales in the spans' order. Each span's
/// bytes and scale are exactly `quantise_bf16`'s; only the independent tensors
/// run on separate threads.
fn quantise_all(
    host: &[u8],
    spans: &[(usize, usize)],
    head_bf16: &[u8],
) -> (Vec<u8>, Vec<(usize, usize, f32)>, Vec<u8>, f32) {
    let total: usize = spans.iter().map(|&(_, n)| n).sum();
    let mut packed = vec![0u8; total];
    let mut dsts: Vec<&mut [u8]> = Vec::with_capacity(spans.len());
    let mut rest = packed.as_mut_slice();
    for &(_, n) in spans {
        let (a, b) = rest.split_at_mut(n);
        dsts.push(a);
        rest = b;
    }
    let mut packed_head = vec![0u8; head_bf16.len() / 2];
    let (scales, head_scale) = std::thread::scope(|s| {
        let head = s.spawn(|| quantise_bf16(head_bf16, &mut packed_head));
        let handles: Vec<_> = dsts
            .into_iter()
            .zip(spans.iter())
            .map(|(dst, &(off, n))| s.spawn(move || quantise_bf16(&host[off..off + 2 * n], dst)))
            .collect();
        let scales: Vec<f32> = handles.into_iter().map(|h| h.join().expect("quantise thread")).collect();
        let head_scale = head.join().expect("quantise head thread");
        (scales, head_scale)
    });
    let mut dst_offset = 0;
    let wq_scale = spans
        .iter()
        .zip(scales)
        .map(|(&(off, n), scale)| {
            let e = (off, dst_offset, scale);
            dst_offset += n;
            e
        })
        .collect();
    (packed, wq_scale, packed_head, head_scale)
}

fn dbuf(bytes: usize, what: &str) -> Result<DeviceBuf, String> {
    DeviceBuf::new(bytes.max(16)).map_err(|e| format!("dflash {what}: cuda {e}"))
}

/// The drafter's buffers, in the order they are allocated (every row
/// carries `dbuf`'s 16-byte floor).  Pure: no GPU, no environment; `fp8`
/// is the caller's flag and `host_len` the packed weights' length.
pub(crate) fn dflash_rows(
    host_len: usize,
    fp8: bool,
    slots: usize,
    max_rows: usize,
    vocab: usize,
) -> BufTable {
    let b = MAX_BLOCK * slots.max(1);
    let (tkv, tki) = dk::topk_scratch_bytes(b);
    let mut rows = BufTable::new("dflash drafter");
    rows.push(BufRow::device("w", host_len.max(16)));
    if fp8 {
        rows.push(BufRow::device("wq", packed_fp8_bytes()));
        rows.push(BufRow::device("head_q", (DRAFT_PREFIX.min(vocab) * H).max(16)));
    }
    rows.push(BufRow::device("cache", (slots * NL * RING * KVROW * 2).max(16)));
    rows.push(BufRow::device("taps", (max_rows * NTAP * H * 2).max(16)));
    rows.push(BufRow::device("ctx_proj", (max_rows * H * 2).max(16)));
    rows.push(BufRow::device("ctx_kv", (max_rows * NL * 512 * 2).max(16)));
    rows.push(BufRow::device("ids", (b * 4).max(16)));
    rows.push(BufRow::device("anchor", (slots.max(1) * 4).max(16)));
    rows.push(BufRow::device("x", (b * H * 2).max(16)));
    rows.push(BufRow::device("r", (b * H * 2).max(16)));
    rows.push(BufRow::device("n", (b * H * 2).max(16)));
    rows.push(BufRow::device("n2", (b * H * 2).max(16)));
    rows.push(BufRow::device("cproj", (b * 512 * 2).max(16)));
    rows.push(BufRow::device("qkv", (b * QKV * 2).max(16)));
    rows.push(BufRow::device("att", (b * H * 2).max(16)));
    rows.push(BufRow::device("g", (b * FF * 2).max(16)));
    rows.push(BufRow::device("u", (b * FF * 2).max(16)));
    rows.push(BufRow::device("act", (b * FF * 2).max(16)));
    rows.push(BufRow::device("logits", (b * vocab * 2).max(16)));
    rows.push(BufRow::device("tk_v", tkv.max(16)));
    rows.push(BufRow::device("tk_i", tki.max(16)));
    rows.push(BufRow::device("cand_v", (b * 16 * 4).max(16)));
    rows.push(BufRow::device("cand_i", (b * 16 * 4).max(16)));
    rows.push(BufRow::device("ctrl_v", (b * 16 * 4).max(16)));
    rows.push(BufRow::device("ctrl_i", (b * 16 * 4).max(16)));
    rows.push(BufRow::device("mrg_v", (b * 16 * 4).max(16)));
    rows.push(BufRow::device("mrg_i", (b * 16 * 4).max(16)));
    rows.push(BufRow::device("hp", (b * RANK * 2).max(16)));
    rows.push(BufRow::device("out", (b * 4).max(16)));
    rows.push(BufRow::device("ml", (MAX_BLOCK * 16 * NSPLIT * 2 * 4).max(16)));
    rows.push(BufRow::device("acc", (MAX_BLOCK * 16 * NSPLIT * 128 * 4).max(16)));
    rows
}

impl DflashDraft {
    /// Load `dir/model.safetensors` and allocate the per-slot rings and the
    /// tap buffers for forwards of up to `max_rows` rows.
    pub fn load(
        dir: &Path,
        slots: usize,
        max_rows: usize,
        vocab: usize,
        block: usize,
        head_bf16: Option<&[u8]>,
    ) -> Result<Self, String> {
        let _scope = tenyak_cuda::memledger::scope("dflash drafter");
        let block = block.clamp(2, MAX_BLOCK);
        let path = dir.join("model.safetensors");
        let file = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let hdr = ShardHeader::parse(&file)?;
        let checked_layout = dflash_layout(file.len() as u64, &hdr, vocab)?;
        let mut hdr_hash: u64 = 0xcbf29ce484222325;
        for &b in &file[..hdr.data_start] {
            hdr_hash ^= b as u64;
            hdr_hash = hdr_hash.wrapping_mul(0x100000001b3);
        }
        // Also sample payload bytes (first + last 4 KiB) so two DFlash2
        // checkpoints of identical architecture/shapes produce distinct hashes.
        let payload = &file[hdr.data_start..];
        let head = payload.len().min(4096);
        for &b in &payload[..head] {
            hdr_hash ^= b as u64;
            hdr_hash = hdr_hash.wrapping_mul(0x100000001b3);
        }
        if payload.len() > 4096 {
            for &b in &payload[payload.len() - 4096..] {
                hdr_hash ^= b as u64;
                hdr_hash = hdr_hash.wrapping_mul(0x100000001b3);
            }
        }
        let file_len = file.len() as u64;
        let get = |name: &str, numel: usize| -> Result<&[u8], String> {
            let m = hdr.tensors.get(name).ok_or_else(|| format!("dflash: missing tensor {name}"))?;
            let b = &file[hdr.data_start + m.start..hdr.data_start + m.end];
            if b.len() != numel * 2 {
                return Err(format!("dflash: {name} has {} bytes, expected {}", b.len(), numel * 2));
            }
            Ok(b)
        };
        // Assemble the device layout on the host: fused qkv per layer, and a
        // copy of every layer's k|v rows for the context projection.
        let mut host: Vec<u8> = Vec::with_capacity(file.len() + NL * 512 * H * 2 + (1 << 20));
        let push = |host: &mut Vec<u8>, parts: &[&[u8]]| -> usize {
            while !host.len().is_multiple_of(256) {
                host.push(0);
            }
            let off = host.len();
            for p in parts {
                host.extend_from_slice(p);
            }
            off
        };
        let mut lo = [LayerOff::default(); NL];
        for (l, o) in lo.iter_mut().enumerate() {
            let p = |s: &str| format!("layers.{l}.{s}");
            let q = get(&p("self_attn.q_proj.weight"), H * H)?;
            let k = get(&p("self_attn.k_proj.weight"), 256 * H)?;
            let v = get(&p("self_attn.v_proj.weight"), 256 * H)?;
            o.qkv = push(&mut host, &[q, k, v]);
            o.o = push(&mut host, &[get(&p("self_attn.o_proj.weight"), H * H)?]);
            o.gate = push(&mut host, &[get(&p("mlp.gate_proj.weight"), FF * H)?]);
            o.up = push(&mut host, &[get(&p("mlp.up_proj.weight"), FF * H)?]);
            o.down = push(&mut host, &[get(&p("mlp.down_proj.weight"), H * FF)?]);
            o.in_ln = push(&mut host, &[get(&p("input_layernorm.weight"), H)?]);
            o.post_ln = push(&mut host, &[get(&p("post_attention_layernorm.weight"), H)?]);
            o.q_norm = push(&mut host, &[get(&p("self_attn.q_norm.weight"), 128)?]);
            o.k_norm = push(&mut host, &[get(&p("self_attn.k_norm.weight"), 128)?]);
            o.att_base = push(&mut host, &[get(&p("attention_conv.base_kernel"), 4 * H)?]);
            o.att_proj = push(&mut host, &[get(&p("attention_conv.kernel_projection.weight"), 512 * H)?]);
            o.mlp_base = push(&mut host, &[get(&p("mlp_conv.base_kernel"), 4 * H)?]);
            o.mlp_proj = push(&mut host, &[get(&p("mlp_conv.kernel_projection.weight"), 512 * H)?]);
        }
        let fc = push(&mut host, &[get("fc.weight", H * NTAP * H)?]);
        let hidden_norm = push(&mut host, &[get("hidden_norm.weight", H)?]);
        let norm = push(&mut host, &[get("norm.weight", H)?]);
        let hproj = push(&mut host, &[get("candidate_selector.hidden_projection.weight", RANK * H)?]);
        let pred_cb = push(&mut host, &[get("candidate_selector.predecessor_codebook", vocab * RANK)?]);
        let succ_cb = push(&mut host, &[get("candidate_selector.successor_codebook", vocab * RANK)?]);
        let mut kv_parts: Vec<&[u8]> = Vec::new();
        let mut kn_parts: Vec<&[u8]> = Vec::new();
        for l in 0..NL {
            kv_parts.push(get(&format!("layers.{l}.self_attn.k_proj.weight"), 256 * H)?);
            kv_parts.push(get(&format!("layers.{l}.self_attn.v_proj.weight"), 256 * H)?);
            kn_parts.push(get(&format!("layers.{l}.self_attn.k_norm.weight"), 128)?);
        }
        let kv_all = push(&mut host, &kv_parts);
        let knorm_all = push(&mut host, &kn_parts);
        if host.len() as u64 != checked_layout.packed_len {
            return Err(format!(
                "dflash: packed layout {} bytes, loader built {} bytes",
                checked_layout.packed_len,
                host.len()
            ));
        }
        // The drafter's buffers, in the order they are allocated (every row
        // carries `dbuf`'s 16-byte floor).
        let fp8 = head_bf16.is_some();
        let rows = dflash_rows(host.len(), fp8, slots, max_rows, vocab);
        let mut cur = rows.cursor().map_err(|e| e.to_string())?;
        let mut next = |name: &'static str, what: &str| -> Result<DeviceBuf, String> {
            let bytes = cur.next_device(name, None).map_err(|e| e.to_string())?;
            dbuf(bytes, what)
        };

        let w = next("w", "weights")?;
        w.copy_from_host(&host).map_err(|e| format!("dflash upload: {e}"))?;

        let (wq, wq_scale, head_q) = if let Some(head_bf16) = head_bf16 {
            let d = next("wq", "weights fp8")?;
            let spans = quant_spans(&lo, hproj);
            let (packed, wq_scale, packed_head, head_scale) = quantise_all(&host, &spans, head_bf16);
            d.copy_from_host(&packed).map_err(|e| format!("dflash fp8 upload: {e}"))?;
            drop(packed);
            let h = next("head_q", "head fp8")?;
            h.copy_from_host(&packed_head).map_err(|e| format!("dflash head fp8: {e}"))?;
            drop(packed_head);
            (Some(d), wq_scale, Some((h, head_scale)))
        } else {
            (None, Vec::new(), None)
        };
        drop(host);

        let cache = next("cache", "cache")?;
        cache.zero().map_err(|e| format!("dflash cache zero: {e}"))?;
        // draft buffers hold one block per slot: a multi-sequence step
        // drafts every slot in one forward
        let wq_is_some = wq.is_some();
        let out = Self {
            wq,
            wq_scale,
            head_q,
            w,
            lo,
            fc,
            hidden_norm,
            norm,
            hproj,
            pred_cb,
            succ_cb,
            kv_all,
            knorm_all,
            block,
            cache,
            slots,
            taps: next("taps", "taps")?,
            ctx_proj: next("ctx_proj", "ctx_proj")?,
            ctx_kv: next("ctx_kv", "ctx_kv")?,
            max_rows,
            ids: next("ids", "ids")?,
            anchor: next("anchor", "anchor")?,
            x: next("x", "x")?,
            r: next("r", "r")?,
            n: next("n", "n")?,
            n2: next("n2", "n2")?,
            cproj: next("cproj", "cproj")?,
            qkv: next("qkv", "qkv")?,
            att: next("att", "att")?,
            g: next("g", "g")?,
            u: next("u", "u")?,
            act: next("act", "act")?,
            logits: next("logits", "logits")?,
            tk_v: next("tk_v", "tk_v")?,
            tk_i: next("tk_i", "tk_i")?,
            cand_v: next("cand_v", "cand_v")?,
            cand_i: next("cand_i", "cand_i")?,
            ctrl_v: next("ctrl_v", "ctrl_v")?,
            ctrl_i: next("ctrl_i", "ctrl_i")?,
            mrg_v: next("mrg_v", "mrg_v")?,
            mrg_i: next("mrg_i", "mrg_i")?,
            hp: next("hp", "hp")?,
            out: next("out", "out")?,
            ml: next("ml", "ml")?,
            acc: next("acc", "acc")?,
            vocab,
            conf: Vec::new(),
            fingerprint: (file_len, hdr_hash, block, wq_is_some),
        };
        cur.finish().map_err(|e| e.to_string())?;
        Ok(out)
    }

    /// Checkpoint/mode identity for the disk prefix store's fingerprint.
    pub(crate) fn fingerprint(&self) -> (u64, u64, usize, bool) {
        self.fingerprint
    }

    fn wp(&self, off: usize) -> *const c_void {
        unsafe { (self.w.as_ptr() as *const u8).add(off) as *const c_void }
    }

    /// The E4M3 copy of the tensor at BF16 offset `off`, with its scale.
    fn wpq(&self, off: usize) -> Option<(*const c_void, f32)> {
        let wq = self.wq.as_ref()?;
        let &(_, packed_offset, scale) = self.wq_scale.iter().find(|e| e.0 == off)?;
        Some((unsafe { (wq.as_ptr() as *const u8).add(packed_offset) } as *const c_void, scale))
    }

    fn cache_layer(&self, slot: usize, l: usize) -> *const c_void {
        unsafe { (self.cache.as_ptr() as *const u8).add(((slot * NL + l) * RING * KVROW) * 2) as *const c_void }
    }

    /// One slot's context ring (`[NL][RING][KVROW]` bf16, contiguous).  A
    /// prefix-cache snapshot saves it, so a resume after a cut-back of more
    /// than `RING - WINDOW` positions drafts from the right context.
    pub(crate) fn ring(&self, slot: usize) -> (*mut c_void, usize) {
        (self.cache_layer(slot, 0) as *mut c_void, RING_BYTES)
    }

    pub fn device_bytes(&self) -> usize {
        self.w.bytes() + self.slots * NL * RING * KVROW * 2 + self.max_rows * (NTAP * H + H + NL * 512) * 2
    }

    /// Which tap (0..5) layer `l`'s attention input feeds, if any.
    pub fn tap_index(l: usize) -> Option<usize> {
        TAP_LAYERS.iter().position(|&x| x == l)
    }
}

/// The block length an engine drafts with: [`MAX_BLOCK`] (block 8 was best with `tau` 0.3,
/// `docs/research/README.md`), which the engine's `logits_rows` must hold.  Shared by
/// [`Engine::enable_planned_dflash`] and `tenyak-serve`.
pub fn default_dflash_block(logits_rows: usize) -> Result<usize, String> {
    if MAX_BLOCK > logits_rows {
        return Err(format!("DFlash2 drafts blocks of {MAX_BLOCK}: the engine keeps only {logits_rows} logits rows"));
    }
    Ok(MAX_BLOCK)
}

impl DrafterOps for DflashDraft {
    fn caps(&self, logits_rows: usize) -> DrafterCaps {
        DrafterCaps {
            name: DrafterCaps::DFLASH2,
            max_k: self.block.min(logits_rows).saturating_sub(1),
            needs_post_sync: false,
            has_kv_bank: false,
            planned_single: false,
        }
    }

    fn multi_k_cap(&self, _n: usize, spec_k: usize) -> usize {
        spec_k
    }

    /// No QSA bank: the context rings are counted with the drafter's own allocations.
    fn state_device_bytes(&self) -> usize {
        0
    }

    fn reset_slot(&mut self, _slot: usize, _include_positional: bool) -> Result<(), String> {
        Ok(())
    }

    fn prefix_pieces(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        vec![self.ring(slot)]
    }

    fn digest_parts(&self, slot: usize) -> Vec<(&'static str, Vec<(*mut c_void, usize)>)> {
        vec![("drafter ring", vec![self.ring(slot)])]
    }

    #[allow(private_interfaces)]
    fn driver(&self) -> &'static dyn DraftDriver {
        &DflashDriver
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Drafting with the DFlash2 drafter.
pub(crate) struct DflashDriver;

impl DraftDriver for DflashDriver {
    fn draft_one(
        &self,
        e: &mut Engine,
        slot: usize,
        token: u32,
        max_k: usize,
        draft_cols: usize,
    ) -> Result<OneDraft, String> {
        let t_draft = std::time::Instant::now();
        let mut drafts = e.dflash_draft(slot, token, draft_cols)?;
        drafts.truncate(max_k.max(1));
        let conf = &e.dflash().ok_or("DFlash2 is not enabled")?.conf;
        let tau = dflash_tau();
        if tau > 0.0 {
            let mut c = 1.0f32;
            let mut keep = 0;
            while keep < drafts.len() {
                c *= conf[keep];
                if c < tau {
                    break;
                }
                keep += 1;
            }
            drafts.truncate(keep.max(1));
        }
        let chain = running_products(&conf[..drafts.len().min(conf.len())]);
        let draft_s = t_draft.elapsed().as_secs_f64();
        Ok(OneDraft { drafts, chain: Some(chain), alt: None, draft_s, mtp: false })
    }

    fn draft_multi(
        &self,
        e: &mut Engine,
        b: &DraftBatch<'_>,
        drafts: &mut [Vec<u32>],
        chains: &mut [Vec<f64>],
    ) -> Result<(), String> {
        let &DraftBatch { slots, anchors, kmax, ready, cols, calib, .. } = b;
        let q: Vec<(usize, u32)> =
            ready.iter().map(|&j| (slots[j], anchors[j])).collect();
        let t_draft = std::time::Instant::now();
        let out = e.dflash_draft_multi(&q, cols)?;
        e.note_draft_time(t_draft.elapsed().as_secs_f64());
        for (&j, (mut d, conf)) in ready.iter().zip(out) {
            d.truncate(kmax[j]);
            let mut c = 1.0f64;
            chains[j] = conf[..d.len()]
                .iter()
                .map(|&p| {
                    c *= (p as f64 * calib).min(1.0);
                    c
                })
                .collect();
            drafts[j] = d;
        }
        Ok(())
    }
}

impl Engine {
    /// Load the DFlash2 drafter the engine was built for, if it was built for one
    /// ([`Engine::planned_dflash`]), with the [`default_dflash_block`].
    pub fn enable_planned_dflash(&mut self) -> Result<bool, String> {
        let Some(dir) = self.planned_dflash().map(Path::to_path_buf) else { return Ok(false) };
        let block = default_dflash_block(self.logits_rows())?;
        self.enable_dflash(&dir, block)?;
        Ok(true)
    }

    /// Load the DFlash2 drafter from `dir`.  Must be called before the first
    /// forward of any sequence that will speculate with it: the context ring
    /// is filled by every forward from then on.  Drops captured graphs, which
    /// do not contain the tap copies.
    pub fn enable_dflash(&mut self, dir: &Path, block: usize) -> Result<(), String> {
        if !self.model_cfg().caps().supports_drafter(tenyak_model::DrafterKind::Dflash2) {
            return Err("DFlash2 drafter is only supported for Qwen4Moe".into());
        }
        let slots = self.slots();
        let max_tokens = self.max_tokens();
        let vocab = self.unpadded_vocab_size();
        let head = if crate::memplan::meta::dflash_fp8_from_env() {
            let head_id = self.as_qwen4().w.lm_head.data_id();
            let host = self.rt.store.host_bytes(head_id);
            Some(host.get(..DRAFT_PREFIX.min(vocab) * H * 2).ok_or("dflash: short BF16 head")?)
        } else {
            None
        };
        let d = DflashDraft::load(dir, slots, max_tokens, vocab, block, head)?;
        if self.as_qwen4().drafter.is_active() {
            self.kv_quiesce()?;
            let (rt, q) = self.split_qwen4_mut();
            if q.state.paged {
                if let Some(bank) = q.drafter.kv_bank() {
                    let mut freed = 0usize;
                    for slot in 0..q.state.slots {
                        freed += bank.kv_trim(slot, None)?;
                    }
                    if freed > 0 {
                        rt.kv_stats.releases += 1;
                        rt.kv_stats.released_bytes += freed as u64;
                    }
                }
            }
        }
        self.as_qwen4_mut().drafter = crate::spec::ActiveDrafter::new(d);
        self.drop_graphs();
        Ok(())
    }

    pub fn dflash_draft(&mut self, slot: usize, anchor: u32, cols: usize) -> Result<Vec<u32>, String> {
        let mut r = self.dflash_draft_multi(&[(slot, anchor)], cols)?;
        let (d, c) = r.pop().ok_or("dflash: no draft")?;
        self.dflash_mut().unwrap().conf = c;
        Ok(d)
    }

    pub fn dflash_draft_multi(&mut self, seqs: &[(usize, u32)], cols: usize) -> Result<Vec<(Vec<u32>, Vec<f32>)>, String> {
        let (rt, q) = self.split_qwen4();
        let df = q.drafter.get::<crate::arch::qwen4::dflash::DflashDraft>().ok_or("dflash is not enabled")?;
        let m = seqs.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        if m > df.slots.max(1) {
            return Err(format!("dflash: {m} sequences, buffers for {}", df.slots));
        }
        let b = df.block;
        let np = b - 1;
        let rows = m * b;
        let cols = cols.clamp(16, df.vocab);
        let s = &rt.stream;
        let e = |w: &'static str| move |c| format!("dflash draft {w}: {c}");
        let mut ids = vec![MASK_ID as i32; rows];
        for (j, &(_, anchor)) in seqs.iter().enumerate() {
            ids[j * b] = anchor as i32;
        }
        let anchors: Vec<i32> = seqs.iter().map(|q| q.1 as i32).collect();
        df.ids.copy_from_host(&ids).map_err(e("ids"))?;
        df.anchor.copy_from_host(&anchors).map_err(e("anchor"))?;
        let emb = rt.store.device_ptr(q.w.embed_tokens.data_id())?;
        ops::gather_rows(s, emb as *const c_void, df.ids.as_ptr(), df.x.as_ptr(), rows, H).map_err(e("embed"))?;
        let gemm = |a_: *const c_void, w_: *const c_void, c_: *mut c_void, mm: usize, n: usize, k: usize, what: &'static str| {
            rt.lt.gemm_bf16_raw(s, a_, w_, c_, mm, n, k).map_err(e(what))
        };
        let gemm_off = |a_: *const c_void, off: usize, c_: *mut c_void, mm: usize, n: usize, k: usize, what: &'static str| {
            match df.wpq(off) {
                Some((wq, scale)) if mm <= 8 && (k & 7) == 0 => {
                    match tenyak_cuda::kernels::skinny_gemm_fp8(s, a_, wq, scale, c_, mm, n, k) {
                        Ok(()) => Ok(()),
                        Err(_) => rt.lt.gemm_bf16_raw(s, a_, df.wp(off), c_, mm, n, k).map_err(e(what)),
                    }
                }
                _ => rt.lt.gemm_bf16_raw(s, a_, df.wp(off), c_, mm, n, k).map_err(e(what)),
            }
        };
        let at = |buf: &DeviceBuf, elems: usize| unsafe { (buf.as_ptr() as *mut u8).add(elems * 2) as *mut c_void };
        let hb = rows * H;
        for l in 0..NL {
            let o = df.lo[l];
            if l == 0 {
                tenyak_cuda::memcpy_async(df.r.as_ptr(), df.x.as_ptr(), hb * 2, 3, s)
                    .map_err(e("copy"))?;
            } else {
                ops::add(s, df.x.as_ptr(), df.r.as_ptr(), df.r.as_ptr(), hb).map_err(e("add"))?;
            }
            ops::rmsnorm(s, df.r.as_ptr(), df.wp(o.in_ln), df.n.as_ptr(), rows, H, EPS, false).map_err(e("in_ln"))?;
            gemm_off(df.n.as_ptr(), o.att_proj, df.cproj.as_ptr(), rows, 512, H, "att proj")?;
            dk::conv(s, df.n.as_ptr(), df.cproj.as_ptr(), 0, df.wp(o.att_base), df.n2.as_ptr(), rows, b, H, GROUP).map_err(e("conv"))?;
            gemm_off(df.n2.as_ptr(), o.qkv, df.qkv.as_ptr(), rows, QKV, H, "qkv")?;
            for (j, &(slot, _)) in seqs.iter().enumerate() {
                let a = q.state.seq_len[slot];
                let qkv = at(&df.qkv, j * b * QKV);
                dk::qk_norm_rope(s, qkv, b, QKV, df.wp(o.q_norm), df.wp(o.k_norm), a, THETA, EPS).map_err(e("qk"))?;
                dk::attn(s, qkv, QKV, df.cache_layer(slot, l), RING, a, b, WINDOW, NSPLIT, df.ml.as_ptr(), df.acc.as_ptr(), at(&df.att, j * b * H))
                    .map_err(e("attn"))?;
            }
            gemm_off(df.att.as_ptr(), o.o, df.n2.as_ptr(), rows, H, H, "o")?;
            let att_out_base = unsafe { (df.wp(o.att_base) as *const u8).add(2 * H * 2) } as *const c_void;
            dk::conv(s, df.n2.as_ptr(), df.cproj.as_ptr(), 1, att_out_base, df.x.as_ptr(), rows, b, H, GROUP).map_err(e("conv"))?;
            ops::add(s, df.x.as_ptr(), df.r.as_ptr(), df.r.as_ptr(), hb).map_err(e("add"))?;
            ops::rmsnorm(s, df.r.as_ptr(), df.wp(o.post_ln), df.n.as_ptr(), rows, H, EPS, false).map_err(e("post_ln"))?;
            gemm_off(df.n.as_ptr(), o.mlp_proj, df.cproj.as_ptr(), rows, 512, H, "mlp proj")?;
            dk::conv(s, df.n.as_ptr(), df.cproj.as_ptr(), 0, df.wp(o.mlp_base), df.n2.as_ptr(), rows, b, H, GROUP).map_err(e("conv"))?;
            gemm_off(df.n2.as_ptr(), o.gate, df.g.as_ptr(), rows, FF, H, "gate")?;
            gemm_off(df.n2.as_ptr(), o.up, df.u.as_ptr(), rows, FF, H, "up")?;
            ops::silu_mul(s, df.g.as_ptr(), df.u.as_ptr(), df.act.as_ptr(), rows * FF).map_err(e("silu"))?;
            gemm_off(df.act.as_ptr(), o.down, df.n.as_ptr(), rows, H, FF, "down")?;
            let mlp_out_base = unsafe { (df.wp(o.mlp_base) as *const u8).add(2 * H * 2) } as *const c_void;
            dk::conv(s, df.n.as_ptr(), df.cproj.as_ptr(), 1, mlp_out_base, df.x.as_ptr(), rows, b, H, GROUP).map_err(e("conv"))?;
        }
        ops::add(s, df.x.as_ptr(), df.r.as_ptr(), df.r.as_ptr(), hb).map_err(e("add"))?;
        ops::rmsnorm(s, df.r.as_ptr(), df.wp(df.norm), df.n.as_ptr(), rows, H, EPS, false).map_err(e("norm"))?;
        let head = rt.store.device_ptr(q.w.lm_head.data_id())? as *const c_void;
        // the first `cols` rows of the head are a row prefix of its coded copy when it has one
        let gemm_head = |a_: *const c_void, c_: *mut c_void, mm: usize, n: usize| {
            q.gemm_w(rt, a_, q.w.lm_head.data_id(), head, c_, mm, n, H).map_err(e("lm_head"))
        };
        let (r0, nr) = if m == 1 { (1, np) } else { (0, rows) };
        let src = at(&df.n, r0 * H) as *const c_void;
        match &df.head_q {
            Some((hq, hs)) if cols <= DRAFT_PREFIX && nr <= 8 => {
                match tenyak_cuda::kernels::skinny_gemm_fp8(s, src, hq.as_ptr(), *hs, df.logits.as_ptr(), nr, cols, H) {
                    Ok(()) => {}
                    Err(_) => gemm_head(src, df.logits.as_ptr(), nr, cols)?,
                }
            }
            _ => gemm_head(src, df.logits.as_ptr(), nr, cols)?,
        }
        dk::topk16(s, df.logits.as_ptr(), nr, cols, cols, df.tk_v.as_ptr(), df.tk_i.as_ptr(), df.cand_v.as_ptr() as *mut f32, df.cand_i.as_ptr() as *mut i32)
            .map_err(e("topk"))?;
        let ctrl_cols = (df.vocab as u32).saturating_sub(CTRL_FIRST) as usize;
        if ctrl_cols > 0 && cols < df.vocab {
            let head_ctrl = unsafe { (head as *const u8).add(CTRL_FIRST as usize * H * 2) } as *const c_void;
            gemm(src, head_ctrl, df.logits.as_ptr(), nr, ctrl_cols, H, "lm_head ctrl")?;
            dk::topk16(s, df.logits.as_ptr(), nr, ctrl_cols, ctrl_cols, df.tk_v.as_ptr(), df.tk_i.as_ptr(), df.ctrl_v.as_ptr() as *mut f32, df.ctrl_i.as_ptr() as *mut i32)
                .map_err(e("topk ctrl"))?;
            dk::add_offset(s, df.ctrl_i.as_ptr() as *mut i32, nr * 16, CTRL_FIRST as i32)
                .map_err(e("topk ctrl rebase"))?;
            dk::merge16(s, df.cand_v.as_ptr(), df.cand_i.as_ptr(), df.ctrl_v.as_ptr(), df.ctrl_i.as_ptr(),
                        df.mrg_v.as_ptr() as *mut f32, df.mrg_i.as_ptr() as *mut i32, nr)
                .map_err(e("merge16"))?;
            crate::state::copy_device_to_device(
                s, df.cand_v.as_ptr(), df.mrg_v.as_ptr(), nr * 16 * 4).map_err(|c| format!("dflash draft copy mrg_v: {c}"))?;
            crate::state::copy_device_to_device(
                s, df.cand_i.as_ptr(), df.mrg_i.as_ptr(), nr * 16 * 4).map_err(|c| format!("dflash draft copy mrg_i: {c}"))?;
        }
        gemm_off(src, df.hproj, df.hp.as_ptr(), nr, RANK, H, "hproj")?;
        for j in 0..m {
            let q_off = j * b + 1 - r0;
            dk::select(
                s,
                unsafe { (df.cand_i.as_ptr() as *const i32).add(q_off * 16) },
                unsafe { (df.cand_v.as_ptr() as *const f32).add(q_off * 16) },
                at(&df.hp, q_off * RANK) as *const c_void,
                df.wp(df.pred_cb),
                df.wp(df.succ_cb),
                RANK,
                np,
                unsafe { (df.anchor.as_ptr() as *const i32).add(j) },
                unsafe { (df.out.as_ptr() as *mut i32).add(j * np) },
            )
            .map_err(e("select"))?;
        }
        let mut out = vec![0i32; m * np];
        let mut cv = vec![0f32; nr * 16];
        let mut ci = vec![0i32; nr * 16];
        s.sync().map_err(e("sync"))?;
        df.out.copy_to_host(&mut out[..]).map_err(e("d2h"))?;
        df.cand_v.copy_to_host(&mut cv[..]).map_err(e("d2h"))?;
        df.cand_i.copy_to_host(&mut ci[..]).map_err(e("d2h"))?;
        Ok((0..m)
            .map(|j| {
                let toks = &out[j * np..(j + 1) * np];
                let conf = (0..np)
                    .map(|i| {
                        let r = j * b + 1 - r0 + i;
                        let v = &cv[r * 16..r * 16 + 16];
                        let mx = v[0];
                        let z: f32 = v.iter().map(|x| (x - mx).exp()).sum();
                        match ci[r * 16..r * 16 + 16].iter().position(|&t| t == toks[i]) {
                            Some(k) => (v[k] - mx).exp() / z,
                            None => 0.0,
                        }
                    })
                    .collect();
                (toks.iter().map(|&x| x as u32).collect(), conf)
            })
            .collect())
    }
}

impl crate::arch::qwen4::runner::Qwen4Runner {
    /// Copy layer `l`'s attention input rows `[r0, t)` into the tap buffer.
    pub(crate) fn dflash_tap(&self, rt: &crate::runner::Runtime, l: usize, r0: usize, t: usize) -> Result<(), String> {
        let (Some(df), Some(j)) = (self.drafter.get::<crate::arch::qwen4::dflash::DflashDraft>(), DflashDraft::tap_index(l)) else {
            return Ok(());
        };
        let src = unsafe { (self.ws.mixed.as_ptr() as *const u8).add(r0 * H * 2) } as *const c_void;
        dk::tap_copy(&rt.stream, src, df.taps.as_ptr(), t - r0, H, NTAP, j).map_err(|e| format!("dflash tap: {e}"))
    }

    /// Project the tapped rows `[r0, t)` and write their context K/V into the
    /// rings of their slots, at their positions.
    pub(crate) fn dflash_ctx(&self, rt: &crate::runner::Runtime, r0: usize, t: usize) -> Result<(), String> {
        let Some(df) = self.drafter.get::<crate::arch::qwen4::dflash::DflashDraft>() else { return Ok(()) };
        let n = t - r0;
        if n == 0 {
            return Ok(());
        }
        let s = &rt.stream;
        let e = |m: &'static str| move |c| format!("dflash ctx {m}: {c}");
        rt.lt
            .gemm_bf16_raw(s, df.taps.as_ptr(), df.wp(df.fc), df.ctx_proj.as_ptr(), n, H, NTAP * H)
            .map_err(e("fc"))?;
        ops::rmsnorm(s, df.ctx_proj.as_ptr(), df.wp(df.hidden_norm), df.ctx_proj.as_ptr(), n, H, EPS, false)
            .map_err(e("norm"))?;
        rt.lt
            .gemm_bf16_raw(s, df.ctx_proj.as_ptr(), df.wp(df.kv_all), df.ctx_kv.as_ptr(), n, NL * 512, H)
            .map_err(e("kv"))?;
        let pos = unsafe { (self.ws.positions.as_ptr() as *const i32).add(r0) };
        let slot = unsafe { (self.ws.slots.as_ptr() as *const i32).add(r0) };
        dk::ctx_write(s, df.ctx_kv.as_ptr(), n, NL, df.wp(df.knorm_all), pos, slot, df.cache.as_ptr(), RING, THETA, EPS)
            .map_err(e("write"))
    }
}

#[cfg(test)]
mod bufspec_tests {
    //! CPU only: the DFlash2 drafter's request table.
    use super::*;
    use tenyak_cuda::bufspec::BufBacking;

    #[test]
    fn e4m3_lut_matches_scalar_for_every_bf16_value() {
        for scale in [0.0, 0.00001, 0.0073, 1.0, 32.0, f32::INFINITY] {
            let lut = e4m3_lut(scale);
            for bits in 0..=u16::MAX {
                let x = f32::from_bits(u32::from(bits) << 16);
                assert_eq!(lut[usize::from(bits)], e4m3_rn(x / scale), "{bits:#06x} at scale {scale}");
            }
        }
    }

    #[test]
    fn parallel_quantise_matches_sequential_bytes_and_scales() {
        let mut host = vec![0u8; 4096];
        for (i, b) in host.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        let spans = [(0usize, 100usize), (256, 300), (1024, 700)];
        let head = &host[2048..];
        let (packed, scales, packed_head, head_scale) = quantise_all(&host, &spans, head);
        let mut want = Vec::new();
        let mut dst_offset = 0;
        let mut want_scales = Vec::new();
        for &(off, n) in &spans {
            let mut dst = vec![0u8; n];
            let scale = quantise_bf16(&host[off..off + 2 * n], &mut dst);
            want.extend_from_slice(&dst);
            want_scales.push((off, dst_offset, scale));
            dst_offset += n;
        }
        let mut want_head = vec![0u8; head.len() / 2];
        let want_head_scale = quantise_bf16(head, &mut want_head);
        assert_eq!(packed, want);
        assert_eq!(scales, want_scales);
        assert_eq!(packed_head, want_head);
        assert_eq!(head_scale, want_head_scale);
    }

    /// The rows in allocation order, each with the 16-byte floor; the fp8 copy
    /// of the weights and head is optional.
    #[test]
    fn bufspec_dflash_rows() {
        for (fp8, slots, max_rows, vocab) in [
            (false, 1usize, 8usize, 248_320usize),
            (true, 2, 17, 248_320),
            (false, 0, 1, 248_320),
            (true, 2, 17, DRAFT_PREFIX),
            (true, 2, 17, 384),
        ] {
            let ctx = format!("fp8={fp8} slots={slots} rows={max_rows} vocab={vocab}");
            let host_len = 4096;
            let table = dflash_rows(host_len, fp8, slots, max_rows, vocab);
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            let r = table.rows();
            assert_eq!(r.len(), if fp8 { 32 } else { 30 }, "{ctx}");
            assert_eq!(r[0].key(), ("w", None), "{ctx}");
            assert_eq!(r[0].spec.bytes, host_len.max(16), "{ctx}");
            if fp8 {
                assert_eq!(r[1].key(), ("wq", None), "{ctx}");
                assert_eq!(r[1].spec.bytes, 246_939_648, "{ctx}");
                assert_eq!(r[2].key(), ("head_q", None), "{ctx}");
                assert_eq!(r[2].spec.bytes, DRAFT_PREFIX.min(vocab) * H, "{ctx}");
            } else {
                assert_eq!(r[1].key(), ("cache", None), "{ctx}");
            }
            assert!(
                r.iter().all(|row| row.backing == BufBacking::Device && !row.is_alias() && row.index.is_none()),
                "{ctx}"
            );
            // every row is at least the 16-byte floor
            assert!(r.iter().all(|row| row.spec.bytes >= 16), "{ctx}");
            let b = MAX_BLOCK * slots.max(1);
            assert_eq!(table.total(BufBacking::Device).unwrap(), r.iter().map(|x| x.spec.bytes).sum::<usize>(), "{ctx}");
            assert_eq!(r.iter().find(|x| x.spec.name == "ids").map(|x| x.spec.bytes), Some((b * 4).max(16)), "{ctx}");
            // the cursor hands the rows out in that order
            let mut cur = table.cursor().unwrap();
            for row in r {
                assert_eq!(cur.next_device(row.spec.name, None).unwrap(), row.spec.bytes, "{ctx}");
            }
            cur.finish().unwrap();
        }
    }
}
