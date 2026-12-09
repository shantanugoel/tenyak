//! DFlash2 block-diffusion drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`).
//!
//! A separate 5-layer dense model that proposes `block - 1` tokens in one
//! forward from the target's hidden states.  What it reads from the trunk is
//! the hyper-connection pre-mixed **attention input** of layers 20, 24, 28,
//! 32 and 36 (`target_layer_ids` 19/23/27/31/35 + 1 — SGLang's "capture the
//! input of layer id+1" convention, measured: every other candidate tensor
//! collapses the accept length, `docs/RESEARCH-DFLASH2.md`).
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

use tenyak_cuda::{dflash as dk, ops, DeviceBuf};
use tenyak_model::safetensors::ShardHeader;

use crate::Engine;

const H: usize = 2048;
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
    /// E4M3 copy of the GEMM weights (`TENYAK_DFLASH_FP8=1`), same row-major
    /// layout at half the element size, plus a per-tensor scale.  Issue #36.
    wq: Option<DeviceBuf>,
    /// `(bf16 byte offset, scale)` for every quantised tensor.
    wq_scale: Vec<(usize, f32)>,
    /// E4M3 copy of the trunk `lm_head`'s first `DRAFT_PREFIX` columns, built
    /// lazily on the first FP8 draft (issue #36's remaining half).  The slice
    /// is 0.268 GB in bf16 and the draft reads it every step.
    head_q: Option<(DeviceBuf, f32)>,
    head_q_cols: usize,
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

/// `(offset, own byte length)` of the drafter's GEMM weights, from their
/// shapes.  The length must be the tensor's own, not the distance to the next
/// pushed offset: `push` interleaves norms, conv base kernels and the 242 MiB
/// of selector codebooks between them, and taking the amax over that span
/// inflates the scale.
fn quant_spans(lo: &[LayerOff; NL], fc: usize, hproj: usize, kv_all: usize) -> Vec<(usize, usize)> {
    let mut v = vec![
        (fc, H * NTAP * H * 2),
        (hproj, RANK * H * 2),
        (kv_all, NL * 2 * 256 * H * 2),
    ];
    for o in lo {
        v.extend_from_slice(&[
            (o.qkv, (H * H + 2 * 256 * H) * 2),
            (o.o, H * H * 2),
            (o.gate, FF * H * 2),
            (o.up, FF * H * 2),
            (o.down, H * FF * 2),
            (o.att_proj, 512 * H * 2),
            (o.mlp_proj, 512 * H * 2),
        ]);
    }
    v.sort_unstable();
    v.dedup_by_key(|e| e.0);
    v
}

fn dbuf(bytes: usize, what: &str) -> Result<DeviceBuf, String> {
    DeviceBuf::new(bytes.max(16)).map_err(|e| format!("dflash {what}: cuda {e}"))
}

impl DflashDraft {
    /// Load `dir/model.safetensors` and allocate the per-slot rings and the
    /// tap buffers for forwards of up to `max_rows` rows.
    pub fn load(dir: &Path, slots: usize, max_rows: usize, vocab: usize, block: usize) -> Result<Self, String> {
        let block = block.clamp(2, MAX_BLOCK);
        let path = dir.join("model.safetensors");
        let file = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let hdr = ShardHeader::parse(&file)?;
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
        let w = dbuf(host.len(), "weights")?;
        w.copy_from_host(&host).map_err(|e| format!("dflash upload: {e}"))?;

        // Issue #36: an E4M3 copy of the GEMM weights.  The drafter runs at
        // M <= 8, where `k_skinny` is weight-bandwidth bound, so halving the
        // weight bytes is the whole win (measured 1.88-1.93x).  Only the big
        // projections are quantised: the norms, the conv base kernels and the
        // 242 MiB of selector codebooks are read once or are not GEMMs.
        let fp8 = std::env::var("TENYAK_DFLASH_FP8").map(|v| v == "1").unwrap_or(false);
        let (wq, wq_scale) = if fp8 {
            let mut q = vec![0u8; host.len() / 2];
            let mut scales = Vec::new();
            // Each tensor's OWN byte length, from its shape.  Inferring it from
            // the next quantised offset spans the norms, conv base kernels and
            // codebooks pushed in between, and the amax over that polluted span
            // made 11 of 38 scales 1.75-3x too coarse -- `fc`'s own amax is
            // 2.359 against a span amax of 7.094, costing ~1.6 mantissa bits on
            // the largest GEMM.
            for (off, n) in quant_spans(&lo, fc, hproj, kv_all) {
                let src = &host[off..off + n];
                let mut amax = 0f32;
                for c in src.as_chunks::<2>().0 {
                    let x = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16).abs();
                    amax = amax.max(x);
                }
                let scale = if amax > 0.0 { amax / 448.0 } else { 1.0 };
                for (i, c) in src.as_chunks::<2>().0.iter().enumerate() {
                    let x = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16) / scale;
                    q[off / 2 + i] = e4m3_rn(x);
                }
                scales.push((off, scale));
            }
            let d = dbuf(q.len(), "weights fp8")?;
            d.copy_from_host(&q).map_err(|e| format!("dflash fp8 upload: {e}"))?;
            (Some(d), scales)
        } else {
            (None, Vec::new())
        };
        drop(host);

        let cache = dbuf(slots * NL * RING * KVROW * 2, "cache")?;
        cache.zero().map_err(|e| format!("dflash cache zero: {e}"))?;
        // draft buffers hold one block per slot: a multi-sequence step
        // drafts every slot in one forward
        let b = MAX_BLOCK * slots.max(1);
        let (tkv, tki) = dk::topk_scratch_bytes(b);
        let wq_is_some = wq.is_some();
        Ok(Self {
            wq,
            wq_scale,
            head_q: None,
            head_q_cols: 0,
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
            taps: dbuf(max_rows * NTAP * H * 2, "taps")?,
            ctx_proj: dbuf(max_rows * H * 2, "ctx_proj")?,
            ctx_kv: dbuf(max_rows * NL * 512 * 2, "ctx_kv")?,
            max_rows,
            ids: dbuf(b * 4, "ids")?,
            anchor: dbuf(slots.max(1) * 4, "anchor")?,
            x: dbuf(b * H * 2, "x")?,
            r: dbuf(b * H * 2, "r")?,
            n: dbuf(b * H * 2, "n")?,
            n2: dbuf(b * H * 2, "n2")?,
            cproj: dbuf(b * 512 * 2, "cproj")?,
            qkv: dbuf(b * QKV * 2, "qkv")?,
            att: dbuf(b * H * 2, "att")?,
            g: dbuf(b * FF * 2, "g")?,
            u: dbuf(b * FF * 2, "u")?,
            act: dbuf(b * FF * 2, "act")?,
            logits: dbuf(b * vocab * 2, "logits")?,
            tk_v: dbuf(tkv, "tk_v")?,
            tk_i: dbuf(tki, "tk_i")?,
            cand_v: dbuf(b * 16 * 4, "cand_v")?,
            cand_i: dbuf(b * 16 * 4, "cand_i")?,
            ctrl_v: dbuf(b * 16 * 4, "ctrl_v")?,
            ctrl_i: dbuf(b * 16 * 4, "ctrl_i")?,
            mrg_v: dbuf(b * 16 * 4, "mrg_v")?,
            mrg_i: dbuf(b * 16 * 4, "mrg_i")?,
            hp: dbuf(b * RANK * 2, "hp")?,
            out: dbuf(b * 4, "out")?,
            ml: dbuf(MAX_BLOCK * 16 * NSPLIT * 2 * 4, "ml")?,
            acc: dbuf(MAX_BLOCK * 16 * NSPLIT * 128 * 4, "acc")?,
            vocab,
            conf: Vec::new(),
            fingerprint: (file_len, hdr_hash, block, wq_is_some),
        })
    }

    /// Checkpoint/mode identity for the disk prefix store's fingerprint.
    pub(crate) fn fingerprint(&self) -> (u64, u64, usize, bool) {
        self.fingerprint
    }

    fn wp(&self, off: usize) -> *const c_void {
        unsafe { (self.w.as_ptr() as *const u8).add(off) as *const c_void }
    }

    /// The E4M3 copy of the tensor at `off`, with its scale, when
    /// `TENYAK_DFLASH_FP8=1` quantised it.
    fn wpq(&self, off: usize) -> Option<(*const c_void, f32)> {
        let wq = self.wq.as_ref()?;
        let &(_, scale) = self.wq_scale.iter().find(|e| e.0 == off)?;
        // the quantised buffer holds the same rows at half the element size
        Some((unsafe { (wq.as_ptr() as *const u8).add(off / 2) } as *const c_void, scale))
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

impl Engine {
    /// Load the DFlash2 drafter from `dir`.  Must be called before the first
    /// forward of any sequence that will speculate with it: the context ring
    /// is filled by every forward from then on.  Drops captured graphs, which
    /// do not contain the tap copies.
    /// `TENYAK_DFLASH=<dir>` (block `TENYAK_DFLASH_BLOCK`, default 8): load the
    /// drafter if asked.  Call before any sequence is prefilled: the drafter
    /// reads context the trunk records during every forward.
    pub fn enable_dflash_from_env(&mut self) -> Result<bool, String> {
        let Ok(dir) = std::env::var("TENYAK_DFLASH") else { return Ok(false) };
        let block = std::env::var("TENYAK_DFLASH_BLOCK").ok().and_then(|v| v.parse().ok()).unwrap_or(MAX_BLOCK);
        if !(2..=MAX_BLOCK).contains(&block) || block > self.ws.logits_rows {
            return Err(format!("TENYAK_DFLASH_BLOCK={block}: must be 2..={MAX_BLOCK} and at most the {} logits rows", self.ws.logits_rows));
        }
        self.enable_dflash(Path::new(&dir), block)?;
        Ok(true)
    }

    pub fn enable_dflash(&mut self, dir: &Path, block: usize) -> Result<(), String> {
        let d = DflashDraft::load(dir, self.state.slots, self.ws.max_tokens, self.cfg.vocab_size, block)?;
        if self.drafter.is_active() {
            // Wait until no queued work on either stream touches the previous
            // drafter's device/VMM allocations before dropping them, and release
            // its paged KV pages so `kv_stats` stays consistent.
            self.kv_quiesce()?;
            if self.state.paged {
                if let Some(bank) = self.drafter.qsa_bank() {
                    let mut freed = 0usize;
                    for slot in 0..self.state.slots {
                        freed += bank.kv_trim(slot, None)?;
                    }
                    if freed > 0 {
                        self.kv_stats.releases += 1;
                        self.kv_stats.released_bytes += freed as u64;
                    }
                }
            }
        }
        self.drafter = crate::spec::Drafter::Dflash(Box::new(d));
        self.drop_graphs();
        Ok(())
    }

    /// Copy layer `l`'s attention input rows `[r0, t)` into the tap buffer.
    pub(crate) fn dflash_tap(&self, l: usize, r0: usize, t: usize) -> Result<(), String> {
        let (Some(df), Some(j)) = (self.dflash(), DflashDraft::tap_index(l)) else {
            return Ok(());
        };
        let src = unsafe { (self.ws.mixed.as_ptr() as *const u8).add(r0 * H * 2) } as *const c_void;
        dk::tap_copy(&self.stream, src, df.taps.as_ptr(), t - r0, H, NTAP, j).map_err(|e| format!("dflash tap: {e}"))
    }

    /// Project the tapped rows `[r0, t)` and write their context K/V into the
    /// rings of their slots, at their positions.
    pub(crate) fn dflash_ctx(&self, r0: usize, t: usize) -> Result<(), String> {
        let Some(df) = self.dflash() else { return Ok(()) };
        let n = t - r0;
        if n == 0 {
            return Ok(());
        }
        let s = &self.stream;
        let e = |m: &'static str| move |c| format!("dflash ctx {m}: {c}");
        self.lt
            .gemm_bf16_raw(s, df.taps.as_ptr(), df.wp(df.fc), df.ctx_proj.as_ptr(), n, H, NTAP * H)
            .map_err(e("fc"))?;
        ops::rmsnorm(s, df.ctx_proj.as_ptr(), df.wp(df.hidden_norm), df.ctx_proj.as_ptr(), n, H, EPS, false)
            .map_err(e("norm"))?;
        self.lt
            .gemm_bf16_raw(s, df.ctx_proj.as_ptr(), df.wp(df.kv_all), df.ctx_kv.as_ptr(), n, NL * 512, H)
            .map_err(e("kv"))?;
        let pos = unsafe { (self.ws.positions.as_ptr() as *const i32).add(r0) };
        let slot = unsafe { (self.ws.slots.as_ptr() as *const i32).add(r0) };
        dk::ctx_write(s, df.ctx_kv.as_ptr(), n, NL, df.wp(df.knorm_all), pos, slot, df.cache.as_ptr(), RING, THETA, EPS)
            .map_err(e("write"))
    }

    /// Draft `block - 1` tokens after `anchor`, the token at position
    /// `seq_len[slot]` (not yet run through the trunk), with the lm_head
    /// restricted to the first `cols` token ids.  The per-row confidences
    /// are left in `conf`.
    pub fn dflash_draft(&mut self, slot: usize, anchor: u32, cols: usize) -> Result<Vec<u32>, String> {
        let mut r = self.dflash_draft_multi(&[(slot, anchor)], cols)?;
        let (d, c) = r.pop().ok_or("dflash: no draft")?;
        self.dflash_mut().unwrap().conf = c;
        Ok(d)
    }

    /// [`Engine::dflash_draft`] for several sequences in one drafter
    /// forward (each block attends only to its own slot's ring), so the
    /// drafter's and the lm_head's weights are read once for all of them.
    /// Returns `(drafts, confidences)` per `(slot, anchor)`.
    pub fn dflash_draft_multi(&mut self, seqs: &[(usize, u32)], cols: usize) -> Result<Vec<(Vec<u32>, Vec<f32>)>, String> {
        // The draft reads the trunk `lm_head`'s first `cols` columns every step
        // (0.268 GB at the 64k prefix).  Under FP8, quantise that slice once and
        // read half the bytes: measured 1.1427 -> 0.6090 ms at n=65536, k=2048.
        // Built here, before `df` is borrowed immutably for the closures below.
        {
            let want = cols.clamp(16, self.cfg.vocab_size);
            let have = self.dflash().map(|d| d.head_q_cols).unwrap_or(0);
            let fp8 = self.dflash().map(|d| d.wq.is_some()).unwrap_or(false);
            if fp8 && want <= 65536 && have < want {
                let need = want * H;
                let head = self.store.device_ptr(self.w.lm_head)? as *const c_void;
                let mut h = vec![0u16; need];
                let rc = unsafe { tenyak_cuda::device_to_host(h.as_mut_ptr() as *mut c_void, head, need * 2) };
                if rc != 0 {
                    return Err(format!("dflash head read: cuda {rc}"));
                }
                let mut amax = 0f32;
                for &b in &h {
                    amax = amax.max(f32::from_bits((b as u32) << 16).abs());
                }
                let scale = if amax > 0.0 { amax / 448.0 } else { 1.0 };
                let q: Vec<u8> = h.iter().map(|&b| e4m3_rn(f32::from_bits((b as u32) << 16) / scale)).collect();
                let d = dbuf(q.len(), "head fp8")?;
                d.copy_from_host(&q).map_err(|e| format!("dflash head fp8: {e}"))?;
                if let Some(dfm) = self.dflash_mut() {
                    dfm.head_q = Some((d, scale));
                    dfm.head_q_cols = want;
                }
            }
        }
        let df = self.dflash().ok_or("dflash is not enabled")?;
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
        let s = &self.stream;
        let e = |w: &'static str| move |c| format!("dflash draft {w}: {c}");
        let mut ids = vec![MASK_ID as i32; rows];
        for (j, &(_, anchor)) in seqs.iter().enumerate() {
            ids[j * b] = anchor as i32;
        }
        let anchors: Vec<i32> = seqs.iter().map(|q| q.1 as i32).collect();
        df.ids.copy_from_host(&ids).map_err(e("ids"))?;
        df.anchor.copy_from_host(&anchors).map_err(e("anchor"))?;
        let emb = self.store.device_ptr(self.w.embed_tokens)?;
        ops::gather_rows(s, emb as *const c_void, df.ids.as_ptr(), df.x.as_ptr(), rows, H).map_err(e("embed"))?;
        // The drafter's projections are weight-bandwidth bound at M <= 8, so
        // when `TENYAK_DFLASH_FP8=1` quantised them at load they go through
        // `skinny_gemm_fp8`, which reads half the bytes and runs the same fmaf
        // chain (measured 1.88-1.93x).  `head` is the trunk's `lm_head`, which
        // is not the drafter's, so it always stays bf16.
        let gemm = |a_: *const c_void, w_: *const c_void, c_: *mut c_void, mm: usize, n: usize, k: usize, what: &'static str| {
            self.lt.gemm_bf16_raw(s, a_, w_, c_, mm, n, k).map_err(e(what))
        };
        let gemm_off = |a_: *const c_void, off: usize, c_: *mut c_void, mm: usize, n: usize, k: usize, what: &'static str| {
            // `skinny_gemm_fp8` handles M <= 8; `ty_skinny_gemm` handles M <= 16.
            // A 2-slot batch is 16 rows, so it must fall through to bf16 rather
            // than error -- an earlier version hard-errored there.
            match df.wpq(off) {
                Some((wq, scale)) if mm <= 8 && (k & 7) == 0 => {
                    match tenyak_cuda::kernels::skinny_gemm_fp8(s, a_, wq, scale, c_, mm, n, k) {
                        Ok(()) => Ok(()),
                        Err(_) => self.lt.gemm_bf16_raw(s, a_, df.wp(off), c_, mm, n, k).map_err(e(what)),
                    }
                }
                _ => self.lt.gemm_bf16_raw(s, a_, df.wp(off), c_, mm, n, k).map_err(e(what)),
            }
        };
        let at = |buf: &DeviceBuf, elems: usize| unsafe { (buf.as_ptr() as *mut u8).add(elems * 2) as *mut c_void };
        let hb = rows * H;
        for l in 0..NL {
            let o = df.lo[l];
            // residual stream: R = X (layer 0) or X + R; N = rms(R)
            if l == 0 {
                tenyak_cuda::memcpy_async(df.r.as_ptr(), df.x.as_ptr(), hb * 2, 3, s)
                    .map_err(e("copy"))?;
            } else {
                ops::add(s, df.x.as_ptr(), df.r.as_ptr(), df.r.as_ptr(), hb).map_err(e("add"))?;
            }
            ops::rmsnorm(s, df.r.as_ptr(), df.wp(o.in_ln), df.n.as_ptr(), rows, H, EPS, false).map_err(e("in_ln"))?;
            // attention, wrapped in the grouped conv (which stays within each block)
            gemm_off(df.n.as_ptr(), o.att_proj, df.cproj.as_ptr(), rows, 512, H, "att proj")?;
            dk::conv(s, df.n.as_ptr(), df.cproj.as_ptr(), 0, df.wp(o.att_base), df.n2.as_ptr(), rows, b, H, GROUP).map_err(e("conv"))?;
            gemm_off(df.n2.as_ptr(), o.qkv, df.qkv.as_ptr(), rows, QKV, H, "qkv")?;
            for (j, &(slot, _)) in seqs.iter().enumerate() {
                let a = self.state.seq_len[slot];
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
            // MLP, wrapped in the grouped conv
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
        // proposals: rows 1..b of each block.  A single block runs the
        // lm_head over those rows only; several run it over every row (the
        // anchor rows' outputs are ignored) so it stays one GEMM.
        let head = self.store.device_ptr(self.w.lm_head)? as *const c_void;
        let (r0, nr) = if m == 1 { (1, np) } else { (0, rows) };
        let src = at(&df.n, r0 * H) as *const c_void;
        // `skinny_gemm_fp8` handles M <= 8 only; a multi-sequence draft is
        // `m * b` rows (4 streams x block 8 = 32), so it must fall through to
        // bf16.  An earlier version hard-errored here at 4 streams.
        match &df.head_q {
            Some((hq, hs)) if df.head_q_cols >= cols && nr <= 8 && (H & 7) == 0 => {
                match tenyak_cuda::kernels::skinny_gemm_fp8(s, src, hq.as_ptr(), *hs, df.logits.as_ptr(), nr, cols, H) {
                    Ok(()) => {}
                    Err(_) => gemm(src, head, df.logits.as_ptr(), nr, cols, H, "lm_head")?,
                }
            }
            _ => gemm(src, head, df.logits.as_ptr(), nr, cols, H, "lm_head")?,
        }
        dk::topk16(s, df.logits.as_ptr(), nr, cols, cols, df.tk_v.as_ptr(), df.tk_i.as_ptr(), df.cand_v.as_ptr() as *mut f32, df.cand_i.as_ptr() as *mut i32)
            .map_err(e("topk"))?;
        // The control-token slice: `DRAFT_PREFIX` covers columns [0, cols) and
        // the special tokens live at [CTRL_FIRST, vocab), so a draft could never
        // propose `</think>` or `<tool_call>` -- every transition into or out of
        // thinking or a tool call was a guaranteed miss.  A second tiny GEMM
        // over those columns (276 of them, 1.13 MB) plus a top-16 merge fixes
        // that.  The merge is exact on the candidate side: the two sets hold
        // disjoint column indices, so `df_better` is a strict total order and
        // the scatter needs no atomics.
        let ctrl_cols = (df.vocab as u32).saturating_sub(CTRL_FIRST) as usize;
        if ctrl_cols > 0 && cols < df.vocab {
            let head_ctrl = unsafe { (head as *const u8).add(CTRL_FIRST as usize * H * 2) } as *const c_void;
            // reuse `df.logits` for the control rows: it is [b, vocab] and the
            // control slice is narrower, so the first `nr * ctrl_cols` of it is free
            gemm(src, head_ctrl, df.logits.as_ptr(), nr, ctrl_cols, H, "lm_head ctrl")?;
            dk::topk16(s, df.logits.as_ptr(), nr, ctrl_cols, ctrl_cols, df.tk_v.as_ptr(), df.tk_i.as_ptr(), df.ctrl_v.as_ptr() as *mut f32, df.ctrl_i.as_ptr() as *mut i32)
                .map_err(e("topk ctrl"))?;
            // `topk16` reports slice-relative columns (0..275).  Rebase them to
            // real token ids before the merge: otherwise `<|im_end|>` arrives as
            // id 2 with its own logit, and the two id sets overlap, so
            // `df_better` is not a strict total order.
            dk::add_offset(s, df.ctrl_i.as_ptr() as *mut i32, nr * 16, CTRL_FIRST as i32)
                .map_err(e("topk ctrl rebase"))?;
            // merge into a scratch, then back into cand_v/cand_i
            // `k_df_merge16` declares all six pointers `__restrict__`, so the
            // output goes to `mrg_*`, never back into `ctrl_*` -- writing the
            // merge into its own input was undefined behaviour.
            dk::merge16(s, df.cand_v.as_ptr(), df.cand_i.as_ptr(), df.ctrl_v.as_ptr(), df.ctrl_i.as_ptr(),
                        df.mrg_v.as_ptr() as *mut f32, df.mrg_i.as_ptr() as *mut i32, nr)
                .map_err(e("merge16"))?;
            // copy the merged result over the candidate set the selector reads.
            crate::state::copy_device_to_device(
                s, df.cand_v.as_ptr(), df.mrg_v.as_ptr(), nr * 16 * 4).map_err(|c| format!("dflash draft copy mrg_v: {c}"))?;
            crate::state::copy_device_to_device(
                s, df.cand_i.as_ptr(), df.mrg_i.as_ptr(), nr * 16 * 4).map_err(|c| format!("dflash draft copy mrg_i: {c}"))?;
        }
        gemm_off(src, df.hproj, df.hp.as_ptr(), nr, RANK, H, "hproj")?;
        for j in 0..m {
            // this block's first proposal row within the `nr` rows above
            let q = j * b + 1 - r0;
            dk::select(
                s,
                unsafe { (df.cand_i.as_ptr() as *const i32).add(q * 16) },
                unsafe { (df.cand_v.as_ptr() as *const f32).add(q * 16) },
                at(&df.hp, q * RANK) as *const c_void,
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
