//! Speculative decoding and the active drafter abstraction.
//!
//! An [`Engine`] holds at most one active [`Drafter`] at a time:
//! - [`Drafter::None`] — plain autoregressive decoding;
//! - [`Drafter::Mtp`] — the checkpoint's own 1-layer MTP head;
//! - [`Drafter::Dflash`] — an external DFlash2 block-diffusion drafter.
//!
//! Keeping drafter selection and speculative verify/rollback here keeps
//! `scheduler.rs`, `kvpool.rs`, and `tenyak-serve` free of drafter-specific
//! branches without introducing dynamic dispatch.

use std::os::raw::c_void;

use tenyak_cuda::DeviceBuf;
use tenyak_model::TextConfig;

use crate::dflash::DflashDraft;
use crate::forward::Engine;
use crate::mtp::{draft_vocab, MtpHead};
use crate::pick::argmax;
use crate::scheduler::SPEC_MAX_K;
use crate::state::QsaBank;

/// Static capabilities of the active drafter, queried by the scheduler and server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrafterCaps {
    /// Human-readable drafter name (`"none"`, `"mtp"`, `"dflash2"`).
    pub name: &'static str,
    /// Maximum drafts per single-sequence speculative step (0 if no drafter).
    pub max_k: usize,
    /// Whether the drafter requires a post-forward sync (`drafter_sync_multi`)
    /// to keep its state in step with trunk forwards.
    pub needs_post_sync: bool,
    /// Whether the drafter owns a per-slot QSA KV bank managed by `kvpool`.
    pub has_kv_bank: bool,
}

/// The engine's active speculative drafter (mutually exclusive).
pub enum Drafter {
    None,
    Mtp(Box<MtpHead>),
    Dflash(Box<DflashDraft>),
}

impl Drafter {
    pub fn is_active(&self) -> bool {
        !matches!(self, Self::None)
    }

    pub fn is_mtp(&self) -> bool {
        matches!(self, Self::Mtp(_))
    }

    pub fn is_dflash(&self) -> bool {
        matches!(self, Self::Dflash(_))
    }

    pub fn mtp(&self) -> Option<&MtpHead> {
        match self {
            Self::Mtp(m) => Some(m),
            _ => None,
        }
    }

    pub fn mtp_mut(&mut self) -> Option<&mut MtpHead> {
        match self {
            Self::Mtp(m) => Some(m),
            _ => None,
        }
    }

    pub fn dflash(&self) -> Option<&DflashDraft> {
        match self {
            Self::Dflash(d) => Some(d),
            _ => None,
        }
    }

    pub fn dflash_mut(&mut self) -> Option<&mut DflashDraft> {
        match self {
            Self::Dflash(d) => Some(d),
            _ => None,
        }
    }

    /// Capabilities of this drafter given the engine's `logits_rows` budget.
    pub fn caps(&self, logits_rows: usize) -> DrafterCaps {
        match self {
            Self::None => DrafterCaps {
                name: "none",
                max_k: 0,
                needs_post_sync: false,
                has_kv_bank: false,
            },
            Self::Mtp(_) => DrafterCaps {
                name: "mtp",
                max_k: logits_rows.saturating_sub(1).min(SPEC_MAX_K),
                needs_post_sync: true,
                has_kv_bank: true,
            },
            Self::Dflash(d) => DrafterCaps {
                name: "dflash2",
                max_k: d.block.min(logits_rows).saturating_sub(1),
                needs_post_sync: false,
                has_kv_bank: false,
            },
        }
    }

    /// Maximum drafts per sequence in a multi-sequence speculative step of `n`
    /// sequences.
    pub fn multi_k_cap(&self, n: usize, spec_k: usize) -> usize {
        match self {
            Self::None => 0,
            Self::Dflash(_) => spec_k,
            Self::Mtp(_) => spec_mtp_multi_k(n),
        }
    }

    /// The drafter's QSA KV bank, if it has one (managed alongside the trunk's
    /// bank by `kvpool`).
    pub fn qsa_bank(&self) -> Option<&QsaBank> {
        match self {
            Self::Mtp(m) => Some(&m.state),
            _ => None,
        }
    }

    /// Device bytes of the drafter's per-slot KV state bank (0 if none).
    pub fn state_device_bytes(&self) -> usize {
        self.qsa_bank().map_or(0, QsaBank::device_bytes)
    }

    /// Reset a slot's drafter state.  When `include_positional` is false,
    /// positional KV buffers are left untouched (see `SlotReset::State`).
    pub fn reset_slot(&mut self, slot: usize, include_positional: bool) -> Result<(), String> {
        match self {
            Self::Mtp(m) => {
                if include_positional {
                    m.reset_slot(slot)
                } else {
                    m.reset_slot_state(slot)
                }
            }
            Self::Dflash(_) | Self::None => Ok(()),
        }
    }

    /// Running-state device pieces for `slot` saved/restored by prefix snapshots.
    pub(crate) fn prefix_pieces(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        match self {
            Self::Mtp(m) => m.prefix_pieces(slot),
            Self::Dflash(d) => vec![d.ring(slot)],
            Self::None => Vec::new(),
        }
    }

    /// The drafter's per-slot state for a digest, in named parts (live entries
    /// only: see [`MtpHead::digest_parts`]).  The stream must be synced.
    pub(crate) fn digest_parts(&self, slot: usize) -> Vec<(&'static str, Vec<(*mut c_void, usize)>)> {
        match self {
            Self::Mtp(m) => m.digest_parts(slot),
            Self::Dflash(d) => vec![("drafter ring", vec![d.ring(slot)])],
            Self::None => Vec::new(),
        }
    }

    /// Rows currently written in the drafter's per-slot state (0 if the drafter
    /// has no separate row counter).
    pub fn head_rows(&self, slot: usize) -> usize {
        match self {
            Self::Mtp(m) => m.rows[slot],
            _ => 0,
        }
    }

    /// Set the drafter's per-slot row counter (no-op if the drafter has none).
    pub fn set_head_rows(&mut self, slot: usize, rows: usize) {
        if let Self::Mtp(m) = self {
            m.rows[slot] = rows;
        }
    }

    /// Copy host-side per-slot drafter metadata from `src` to `dst`.
    pub fn copy_slot_meta(&mut self, src: usize, dst: usize) {
        if let Self::Mtp(m) = self {
            m.rows[dst] = m.rows[src];
        }
    }
}

/// What one speculative step produced.
#[derive(Debug, Clone)]
pub struct SpecStep {
    /// How many of the drafted tokens the trunk accepted.
    pub accepted: usize,
    /// The tokens this step commits: the accepted drafts, then the bonus
    /// token the trunk sampled from the first rejected position.
    pub tokens: Vec<u32>,
    /// Rows the verify forward ran (the drafts plus the token before them).
    pub verified_rows: usize,
}

/// One sequence of a [`Engine::spec_verify_multi`].
#[derive(Debug, Clone)]
pub struct SpecSeq {
    pub slot: usize,
    /// The token at position `seq_len[slot]`, not yet run through the trunk.
    pub token: u32,
    /// The drafted tokens after it (may be empty: a plain decode row).
    pub drafts: Vec<u32>,
    /// Keep this sequence's MTP head in step with its trunk.
    pub sync_head: bool,
    /// How many leading drafts equal what the MTP head itself drafted (its
    /// rows past that are for other tokens and are discarded after the verify,
    /// whatever is accepted).  `drafts.len()` when the head drafted them all;
    /// less when another source (prompt lookup) replaced the tail.
    pub head_valid: usize,
}

impl SpecSeq {
    /// A sequence whose drafts all came from the drafter in use.
    pub fn new(slot: usize, token: u32, drafts: Vec<u32>, sync_head: bool) -> Self {
        let head_valid = drafts.len();
        Self { slot, token, drafts, sync_head, head_valid }
    }
}

/// One sequence's draft, before its verify ([`Engine::drafter_draft_one`]).
#[derive(Debug, Clone)]
pub struct OneDraft {
    pub drafts: Vec<u32>,
    /// Cumulative acceptance probabilities of `drafts` (the DFlash2 and DSpark
    /// confidences' running products); `None` for the MTP head, whose single-
    /// sequence draft carries none.
    pub chain: Option<Vec<f64>>,
    /// Seconds the draft took.
    pub draft_s: f64,
    /// The MTP head drafted (and its rows must be kept in step).
    pub mtp: bool,
}

impl OneDraft {
    /// No draft (a plain decode row), as when a step skips its drafter.
    pub fn none(mtp: bool) -> Self {
        Self { drafts: Vec::new(), chain: None, draft_s: 0.0, mtp }
    }
}

/// Where one speculative step's wall clock went.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpecTiming {
    /// The drafter's draft rows plus their `lm_head` GEMMs.
    pub draft_s: f64,
    /// The trunk's batched verify forward over `k + 1` tokens.
    pub verify_s: f64,
    /// Restoring the state snapshot and replaying the accepted tokens.
    pub rollback_s: f64,
    /// Filling the head's rows the step made fillable.
    pub sync_s: f64,
    /// How many times a rollback happened.
    pub rollbacks: usize,
    /// How many times the MTP head's rows were rewound only because the
    /// verified draft was not the head's own ([`SpecSeq::head_valid`]): rows
    /// that `lens + accepted` alone would have kept.
    pub head_rewinds: usize,
    /// How many steps this covers.
    pub steps: usize,
}

/// The most drafts per sequence the MTP head makes in a multi-sequence step
/// of `n` sequences (`TENYAK_SPEC_MTP_K`; default 2 for two sequences, else
/// 1).  A second draft is one more head layer call (~3 ms for all of them):
/// with two sequences it pays (63.8 -> 64.8 tok/s), with four it does not
/// (81.5 -> 80.7), the verify being full already.
fn spec_mtp_multi_k(n: usize) -> usize {
    static K: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let k = *K.get_or_init(|| {
        std::env::var("TENYAK_SPEC_MTP_K")
            .ok()
            .and_then(|v| v.parse().ok())
    });
    k.unwrap_or(if n <= 2 { 2 } else { 1 }).clamp(1, SPEC_MAX_K)
}

/// Running products of per-token confidences: the cumulative probability that
/// draft `j` is committed (drafts `0..=j` all are).
pub(crate) fn running_products(conf: &[f32]) -> Vec<f64> {
    let mut c = 1.0f64;
    conf.iter()
        .map(|&p| {
            c *= (p as f64).min(1.0);
            c
        })
        .collect()
}

/// A sequence's MTP head drafts deeper only while its chain so far is at least
/// this likely to be accepted.
const MTP_CHAIN_MIN: f64 = 0.3;

/// Whether a rejected draft is undone by replaying the stateful ops on the
/// accepted rows (the default) instead of a whole trunk forward
/// (`TENYAK_SPEC_REPLAY=forward`).
pub(crate) fn spec_replay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TENYAK_SPEC_REPLAY").as_deref() != Ok("forward"))
}

/// `TENYAK_DF_TAU` (default 0.3): verify a DFlash draft only while the
/// running product of its per-token confidences stays at or above this
/// (0 = verify the whole block).  Each extra verify row costs ~7-8 ms of
/// expert reads on real text, so a long unlikely tail is not worth checking.
fn dflash_tau() -> f32 {
    static T: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("TENYAK_DF_TAU")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.3)
    })
}

/// `TENYAK_DSPARK_TAU` (default 0.25): verify a DSpark draft only while the
/// running product of its per-token softmax confidences stays at or above this
/// (0 = verify the whole block).
fn dspark_tau() -> f32 {
    static T: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("TENYAK_DSPARK_TAU")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.25)
    })
}

/// The inputs of every stateful op of one recorded forward.
///
/// A speculative verify runs the drafted tokens through the trunk in one
/// forward.  When a draft is rejected, the state has to end up where it would
/// be after only the accepted rows.  Everything a forward changes
/// irreversibly is a small sequential op — the DeltaNet conv and recurrence,
/// the PLE conv and the indexer's compression groups — and each of them
/// processes its rows in order, so row `r`'s update depends only on rows
/// `0..=r`.  Recording those ops' inputs during the verify lets the rollback
/// restore the snapshot and re-run just those ops on the accepted rows,
/// instead of a whole trunk forward.  The rows are the verify's own, so the
/// state is exactly the one the verify computed for them.
pub(crate) struct SpecRecord {
    pub(crate) buf: DeviceBuf,
    /// Rows per layer.
    pub(crate) rows: usize,
    pub(crate) conv_dim: usize,
    pub(crate) hv: usize,
    pub(crate) idx_w: usize,
    pub(crate) hdim: usize,
    n_gdn: usize,
    n_qsa: usize,
}

impl SpecRecord {
    /// The one row the packed GDN / QSA / PLE record is allocated from, at
    /// its first size and at every growth (at least 4 bytes).
    pub(crate) fn specs(bytes: usize) -> tenyak_cuda::bufspec::BufTable {
        tenyak_cuda::bufspec::BufTable::from_rows(
            "spec record",
            [tenyak_cuda::bufspec::BufRow::device("record", bytes.max(4))],
        )
    }

    /// Bytes of the packed record for `rows`: `rows * 2 * (gdn*(conv+2hv)
    /// + qsa*idx_w + ple*hdim)`.  Pure, shared by the allocator and the plan.
    pub(crate) fn bytes_for(cfg: &TextConfig, rows: usize) -> usize {
        let n_gdn = (0..cfg.num_hidden_layers)
            .filter(|&l| !cfg.is_full_attention(l))
            .count();
        let n_qsa = cfg.num_hidden_layers - n_gdn;
        let n_ple = cfg.ple_layer_ids.len();
        let key_dim = cfg.linear_key_head_dim * cfg.linear_num_key_heads;
        let conv_dim = key_dim * 2 + cfg.linear_value_head_dim * cfg.linear_num_value_heads;
        let hv = cfg.linear_num_value_heads;
        let idx_w =
            (cfg.indexer_n_heads.unwrap_or(0) + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let hdim = cfg.hc_count * cfg.hidden_size;
        rows * 2 * (n_gdn * (conv_dim + 2 * hv) + n_qsa * idx_w + n_ple * hdim)
    }

    pub(crate) fn new(cfg: &TextConfig, rows: usize) -> Result<Self, String> {
        let n_gdn = (0..cfg.num_hidden_layers)
            .filter(|&l| !cfg.is_full_attention(l))
            .count();
        let n_qsa = cfg.num_hidden_layers - n_gdn;
        let key_dim = cfg.linear_key_head_dim * cfg.linear_num_key_heads;
        let conv_dim = key_dim * 2 + cfg.linear_value_head_dim * cfg.linear_num_value_heads;
        let hv = cfg.linear_num_value_heads;
        let idx_w =
            (cfg.indexer_n_heads.unwrap_or(0) + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let hdim = cfg.hc_count * cfg.hidden_size;
        let bytes = Self::bytes_for(cfg, rows);
        let table = Self::specs(bytes);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let buf = cur.alloc_device("record", None).map_err(|e| match e {
            tenyak_cuda::bufspec::BufAllocError::Cuda { row, code } => {
                format!("spec record: {code} ({} bytes)", row.spec.bytes)
            }
            other => other.to_string(),
        })?;
        cur.finish().map_err(|e| e.to_string())?;
        Ok(Self {
            buf,
            rows,
            conv_dim,
            hv,
            idx_w,
            hdim,
            n_gdn,
            n_qsa,
        })
    }

    fn at(&self, off: usize) -> *mut c_void {
        unsafe { (self.buf.as_ptr() as *mut u8).add(off) as *mut c_void }
    }

    /// DeltaNet layer `gi`: the pre-conv `qkv`, then `a`, then `b`, each
    /// `[rows, ...]` bf16.
    pub(crate) fn gdn(&self, gi: usize) -> (*mut c_void, *mut c_void, *mut c_void) {
        let per = self.rows * 2 * (self.conv_dim + 2 * self.hv);
        let base = gi * per;
        let a = base + self.rows * 2 * self.conv_dim;
        let b = a + self.rows * 2 * self.hv;
        (self.at(base), self.at(a), self.at(b))
    }

    /// QSA layer `qi`: the indexer's `idx_qk` projection, `[rows, idx_w]`.
    pub(crate) fn qsa(&self, qi: usize) -> *mut c_void {
        let base = self.n_gdn * self.rows * 2 * (self.conv_dim + 2 * self.hv);
        self.at(base + qi * self.rows * 2 * self.idx_w)
    }

    /// PLE layer `pi`: the dilated conv's input, `[rows, hdim]`.
    pub(crate) fn ple(&self, pi: usize) -> *mut c_void {
        let base = self.n_gdn * self.rows * 2 * (self.conv_dim + 2 * self.hv)
            + self.n_qsa * self.rows * 2 * self.idx_w;
        self.at(base + pi * self.rows * 2 * self.hdim)
    }
}

impl Engine {
    /// Active MTP head, if MTP is the active drafter.
    pub fn mtp(&self) -> Option<&MtpHead> {
        match &self.runner {
            crate::runner::ModelRunner::Qwen4(q) => q.drafter.mtp(),
            crate::runner::ModelRunner::Inkling2(_) => None,
        }
    }

    /// Mutable access to the active MTP head, if MTP is the active drafter.
    pub fn mtp_mut(&mut self) -> Option<&mut MtpHead> {
        match &mut self.runner {
            crate::runner::ModelRunner::Qwen4(q) => q.drafter.mtp_mut(),
            crate::runner::ModelRunner::Inkling2(_) => None,
        }
    }

    /// Active DFlash2 drafter, if enabled.
    pub fn dflash(&self) -> Option<&DflashDraft> {
        match &self.runner {
            crate::runner::ModelRunner::Qwen4(q) => q.drafter.dflash(),
            crate::runner::ModelRunner::Inkling2(_) => None,
        }
    }

    /// Mutable access to the active DFlash2 drafter, if enabled.
    pub fn dflash_mut(&mut self) -> Option<&mut DflashDraft> {
        match &mut self.runner {
            crate::runner::ModelRunner::Qwen4(q) => q.drafter.dflash_mut(),
            crate::runner::ModelRunner::Inkling2(_) => None,
        }
    }

    /// Capabilities of the active drafter.
    pub fn drafter_caps(&self) -> DrafterCaps {
        self.runner.drafter_caps()
    }

    /// Resident device bytes of all per-slot state (trunk + drafter KV bank, if any).
    pub fn state_device_bytes(&self) -> usize {
        self.runner.state_device_bytes() + self.runner.drafter_state_device_bytes()
    }

    /// Sync the active drafter after a trunk forward, if it requires post-sync
    /// (currently MTP; a no-op for DFlash2 and `None`).
    pub fn drafter_sync_multi(&mut self, items: &[(usize, &[u32], u32)]) -> Result<(), String> {
        match &self.runner {
            crate::runner::ModelRunner::Qwen4(q) if q.drafter.is_mtp() => {
                self.mtp_sync_multi(items)
            }
            _ => Ok(()),
        }
    }

    /// One speculative step using whichever drafter is currently active.
    pub fn drafter_step_with(
        &mut self,
        slot: usize,
        token: u32,
        max_k: usize,
        draft_cols: usize,
        pick: impl FnMut(usize, &mut [f32]) -> (u32, bool),
    ) -> Result<SpecStep, String> {
        let d = self.drafter_draft_one(slot, token, max_k, draft_cols)?;
        let head_valid = d.drafts.len();
        self.spec_verify_one(slot, token, d.drafts, d.draft_s, d.mtp, head_valid, pick)
    }

    /// The active drafter's draft for one sequence (the first half of
    /// [`Engine::drafter_step_with`]): up to `max_k` tokens after `token`.
    pub fn drafter_draft_one(
        &mut self,
        slot: usize,
        token: u32,
        max_k: usize,
        draft_cols: usize,
    ) -> Result<OneDraft, String> {
        match &self.runner {
            crate::runner::ModelRunner::Qwen4(q) => match &q.drafter {
                Drafter::Dflash(_) => self.dflash_draft_one(slot, token, max_k, draft_cols),
                Drafter::Mtp(_) => self.mtp_draft_one(slot, token, max_k, draft_cols),
                Drafter::None => Err("no speculative drafter is enabled".into()),
            },
            crate::runner::ModelRunner::Inkling2(_) => {
                self.dspark_draft_one(slot, token, max_k, draft_cols)
            }
        }
    }

    fn dspark_draft_one(
        &mut self,
        slot: usize,
        token: u32,
        max_k: usize,
        draft_cols: usize,
    ) -> Result<OneDraft, String> {
        let anchor_pos = self.seq_len(slot);
        let t_draft = std::time::Instant::now();
        let (drafts, chain) = {
            let (rt, i) = self.split_inkling2_mut();
            let ds = i
                .dspark
                .as_mut()
                .ok_or("no speculative drafter is enabled")?;
            let k = max_k.min(ds.gamma());
            if k == 0 {
                (Vec::new(), Vec::new())
            } else {
                let (mut d, probs) =
                    ds.draft_with_conf(&rt.stream, slot, token, anchor_pos, k, draft_cols)?;
                let tau = dspark_tau();
                if tau > 0.0 && !d.is_empty() {
                    let mut c = 1.0f32;
                    let mut keep = 0;
                    while keep < d.len() {
                        c *= probs[keep];
                        if c < tau {
                            break;
                        }
                        keep += 1;
                    }
                    d.truncate(keep.max(1));
                }
                (d, running_products(&probs))
            }
        };
        let draft_s = t_draft.elapsed().as_secs_f64();
        let chain = chain[..drafts.len().min(chain.len())].to_vec();
        Ok(OneDraft { drafts, chain: Some(chain), draft_s, mtp: false })
    }

    /// Draft tokens and cumulative acceptance chains for a batch of decoding
    /// sequences using whichever drafter is active.
    #[allow(clippy::too_many_arguments)]
    pub fn drafter_draft_multi(
        &mut self,
        slots: &[usize],
        anchors: &[u32],
        kmax: &[usize],
        kcap: usize,
        cap: usize,
        cols: usize,
        calib: f64,
    ) -> Result<(Vec<Vec<u32>>, Vec<Vec<f64>>), String> {
        let n = slots.len();
        let mut drafts: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut chains: Vec<Vec<f64>> = vec![Vec::new(); n];
        let ready: Vec<usize> = (0..n).filter(|&j| kmax[j] > 0).collect();
        if ready.is_empty() {
            return Ok((drafts, chains));
        }
        match &self.runner {
            crate::runner::ModelRunner::Qwen4(q) => match &q.drafter {
                Drafter::Dflash(_) => {
                    let q: Vec<(usize, u32)> =
                        ready.iter().map(|&j| (slots[j], anchors[j])).collect();
                    let t_draft = std::time::Instant::now();
                    let out = self.dflash_draft_multi(&q, cols)?;
                    self.note_draft_time(t_draft.elapsed().as_secs_f64());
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
                }
                Drafter::Mtp(_) => {
                    let ready_slots: Vec<usize> = ready.iter().map(|&j| slots[j]).collect();
                    let t_draft = std::time::Instant::now();
                    let d1 = self.mtp_draft1_multi(&ready_slots, cols)?;
                    for (&j, (tok, p)) in ready.iter().zip(d1) {
                        drafts[j] = vec![tok];
                        chains[j] = vec![(p as f64 * calib).min(1.0)];
                    }
                    for depth in 1..kcap {
                        let rows_now: usize = n + chains.iter().map(|c| c.len()).sum::<usize>();
                        let next: Vec<usize> = ready
                            .iter()
                            .copied()
                            .filter(|&j| {
                                kmax[j] > depth
                                    && chains[j].len() == depth
                                    && chains[j][depth - 1] >= MTP_CHAIN_MIN
                            })
                            .collect();
                        if next.is_empty() || rows_now >= cap {
                            break;
                        }
                        let q: Vec<(usize, u32)> = next
                            .iter()
                            .map(|&j| (slots[j], drafts[j][depth - 1]))
                            .collect();
                        let dn = self.mtp_draft_next_multi(&q, cols)?;
                        for (&j, (tok, p)) in next.iter().zip(dn) {
                            let prev = chains[j][depth - 1];
                            drafts[j].push(tok);
                            chains[j].push(prev * (p as f64 * calib).min(1.0));
                        }
                    }
                    self.note_draft_time(t_draft.elapsed().as_secs_f64());
                }
                Drafter::None => {}
            },
            crate::runner::ModelRunner::Inkling2(_) => {
                let reqs: Vec<(usize, u32, usize)> = ready
                    .iter()
                    .map(|&j| (slots[j], anchors[j], self.seq_len(slots[j])))
                    .collect();
                let k_req = ready.iter().map(|&j| kmax[j]).max().unwrap_or(0);
                let t_draft = std::time::Instant::now();
                let out = {
                    let (rt, i) = self.split_inkling2_mut();
                    let ds = i
                        .dspark
                        .as_mut()
                        .ok_or("no speculative drafter is enabled")?;
                    let k = k_req.min(ds.gamma());
                    if k == 0 {
                        vec![(Vec::new(), Vec::new()); reqs.len()]
                    } else {
                        ds.draft_batch_with_conf(&rt.stream, &reqs, k, cols)?
                    }
                };
                self.note_draft_time(t_draft.elapsed().as_secs_f64());
                for (&j, (mut d, probs)) in ready.iter().zip(out) {
                    d.truncate(kmax[j]);
                    let mut c = 1.0f64;
                    chains[j] = probs[..d.len()]
                        .iter()
                        .map(|&p| {
                            c *= (p as f64 * calib).min(1.0);
                            c
                        })
                        .collect();
                    drafts[j] = d;
                }
            }
        }
        Ok((drafts, chains))
    }

    /// One speculative decode step with the MTP head (greedy argmax).
    pub fn speculative_step(
        &mut self,
        slot: usize,
        token: u32,
        k: usize,
    ) -> Result<SpecStep, String> {
        let cols = draft_vocab(self.unpadded_vocab_size());
        self.speculative_step_with(slot, token, k, cols, |_, row| (argmax(row), false))
    }

    pub fn speculative_step_with(
        &mut self,
        slot: usize,
        token: u32,
        k: usize,
        draft_cols: usize,
        pick: impl FnMut(usize, &mut [f32]) -> (u32, bool),
    ) -> Result<SpecStep, String> {
        let d = self.mtp_draft_one(slot, token, k, draft_cols)?;
        self.spec_verify(slot, token, d.drafts, d.draft_s, true, pick)
    }

    fn mtp_draft_one(
        &mut self,
        slot: usize,
        token: u32,
        k: usize,
        draft_cols: usize,
    ) -> Result<OneDraft, String> {
        let snap_rows = self
            .mtp()
            .ok_or("this checkpoint has no MTP head")?
            .snap_rows;
        if k + 1 > snap_rows {
            return Err(format!(
                "a draft of {k} tokens needs {} snapshot rows, but the head keeps {snap_rows}",
                k + 1
            ));
        }

        let t_draft = std::time::Instant::now();
        let drafts = self.mtp_draft_cols(slot, token, k, draft_cols)?;
        self.rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
        let draft_s = t_draft.elapsed().as_secs_f64();
        Ok(OneDraft { drafts, chain: None, draft_s, mtp: true })
    }

    pub fn dflash_step_with(
        &mut self,
        slot: usize,
        token: u32,
        max_k: usize,
        draft_cols: usize,
        pick: impl FnMut(usize, &mut [f32]) -> (u32, bool),
    ) -> Result<SpecStep, String> {
        let d = self.dflash_draft_one(slot, token, max_k, draft_cols)?;
        self.spec_verify(slot, token, d.drafts, d.draft_s, false, pick)
    }

    fn dflash_draft_one(
        &mut self,
        slot: usize,
        token: u32,
        max_k: usize,
        draft_cols: usize,
    ) -> Result<OneDraft, String> {
        let t_draft = std::time::Instant::now();
        let mut drafts = self.dflash_draft(slot, token, draft_cols)?;
        drafts.truncate(max_k.max(1));
        let conf = &self.dflash().ok_or("DFlash2 is not enabled")?.conf;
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
        Ok(OneDraft { drafts, chain: Some(chain), draft_s, mtp: false })
    }

    fn spec_verify(
        &mut self,
        slot: usize,
        token: u32,
        drafts: Vec<u32>,
        draft_s: f64,
        mtp: bool,
        pick: impl FnMut(usize, &mut [f32]) -> (u32, bool),
    ) -> Result<SpecStep, String> {
        let head_valid = drafts.len();
        self.spec_verify_one(slot, token, drafts, draft_s, mtp, head_valid, pick)
    }

    /// Verify one sequence's `drafts` in one `drafts.len() + 1`-row forward
    /// (the second half of [`Engine::drafter_step_with`]).  `head_valid`: how
    /// many leading drafts the MTP head drafted itself (see
    /// [`SpecSeq::head_valid`]).
    #[allow(clippy::too_many_arguments)]
    pub fn spec_verify_one(
        &mut self,
        slot: usize,
        token: u32,
        drafts: Vec<u32>,
        draft_s: f64,
        mtp: bool,
        head_valid: usize,
        mut pick: impl FnMut(usize, &mut [f32]) -> (u32, bool),
    ) -> Result<SpecStep, String> {
        let mut seq = SpecSeq::new(slot, token, drafts, mtp);
        seq.head_valid = head_valid.min(seq.drafts.len());
        let mut steps = self.spec_verify_impl(&[seq], draft_s, |_, i, row| pick(i, row))?;
        Ok(steps
            .pop()
            .expect("single-sequence verify returns one step"))
    }

    pub fn spec_verify_multi(
        &mut self,
        seqs: &[SpecSeq],
        mut pick: impl FnMut(usize, &mut [f32]) -> (u32, bool),
    ) -> Result<Vec<SpecStep>, String> {
        if !spec_replay() {
            return Err(
                "a multi-sequence verify needs the stateful replay (TENYAK_SPEC_REPLAY)".into(),
            );
        }
        self.spec_verify_impl(seqs, 0.0, |j, _, row| pick(j, row))
    }

    fn spec_verify_impl(
        &mut self,
        seqs: &[SpecSeq],
        draft_s: f64,
        pick: impl FnMut(usize, usize, &mut [f32]) -> (u32, bool),
    ) -> Result<Vec<SpecStep>, String> {
        match &self.runner {
            crate::runner::ModelRunner::Qwen4(_) => self.spec_verify_qwen4(seqs, draft_s, pick),
            crate::runner::ModelRunner::Inkling2(_) => {
                self.spec_verify_inkling2(seqs, draft_s, pick)
            }
        }
    }

    fn spec_verify_inkling2(
        &mut self,
        seqs: &[SpecSeq],
        draft_s: f64,
        mut pick: impl FnMut(usize, usize, &mut [f32]) -> (u32, bool),
    ) -> Result<Vec<SpecStep>, String> {
        let n = seqs.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        for q in seqs {
            let m_j = q.drafts.len() + 1;
            if m_j > crate::dspark::SWA_RING_SLACK {
                return Err(format!(
                    "inkling2 verify: sequence row count {m_j} exceeds SWA_RING_SLACK ({})",
                    crate::dspark::SWA_RING_SLACK
                ));
            }
        }
        let t: usize = seqs.iter().map(|q| q.drafts.len() + 1).sum();
        let lr = self.logits_rows();
        if t > lr {
            return Err(format!(
                "a verify of {t} rows, but the engine keeps {lr} logits rows"
            ));
        }
        let v = self.unpadded_vocab_size();
        let mut toks: Vec<u32> = Vec::with_capacity(t);
        let mut slots: Vec<usize> = Vec::with_capacity(t);
        let mut offs: Vec<usize> = Vec::with_capacity(n);
        let mut lens: Vec<usize> = Vec::with_capacity(n);
        for q in seqs {
            offs.push(toks.len());
            lens.push(self.seq_len(q.slot));
            toks.push(q.token);
            toks.extend_from_slice(&q.drafts);
            slots.extend(std::iter::repeat_n(q.slot, q.drafts.len() + 1));
        }

        {
            let (rt, i) = self.split_inkling2_mut();
            i.ensure_verify_sconv(rt, t, n)?;
            let seg = i.sconv_snapshot_bytes();
            let snap_buf = &i
                .verify_sconv
                .as_ref()
                .ok_or("missing verify_sconv record")?
                .snap_buf;
            for (j, seq) in seqs.iter().enumerate() {
                i.snapshot_sconv_at(seq.slot, &rt.stream, snap_buf, j * seg)?;
            }
        }

        let t_verify = std::time::Instant::now();
        self.rt.recording = true;
        let rows: Vec<usize> = (0..t).collect();
        let r = self.forward_rows(&toks, &slots, &rows);
        self.rt.recording = false;
        let mut logits = r?;
        let verify_s = t_verify.elapsed().as_secs_f64();

        let mut steps: Vec<SpecStep> = Vec::with_capacity(n);
        let mut stopped: Vec<bool> = Vec::with_capacity(n);
        for (j, q) in seqs.iter().enumerate() {
            let k = q.drafts.len();
            let mut out: Vec<u32> = Vec::with_capacity(k + 1);
            let mut stop = false;
            for i in 0..=k {
                let r0 = (offs[j] + i) * v;
                let (tok, s) = pick(j, i, &mut logits[r0..r0 + v]);
                out.push(tok);
                if s {
                    stop = true;
                    break;
                }
                if i == k || tok != q.drafts[i] {
                    break;
                }
            }
            steps.push(SpecStep {
                accepted: out.len() - 1,
                tokens: out,
                verified_rows: k + 1,
            });
            stopped.push(stop);
        }

        let settle = self.rt.spec_settle;
        let stopped: Vec<bool> = stopped.into_iter().map(|s| s && !settle).collect();
        if stopped.iter().all(|&s| s) {
            if let Some(tm) = self.rt.spec_timing.as_mut() {
                tm.draft_s += draft_s;
                tm.verify_s += verify_s;
                tm.steps += 1;
            }
            return Ok(steps);
        }

        let t_roll = std::time::Instant::now();
        let mut rollbacks = 0usize;
        {
            let (rt, i) = self.split_inkling2_mut();
            let seg = i.sconv_snapshot_bytes();
            let snap_buf = &i
                .verify_sconv
                .as_ref()
                .ok_or("missing verify_sconv record")?
                .snap_buf;
            for (j, seq) in seqs.iter().enumerate() {
                if stopped[j] {
                    continue;
                }
                let m_j = seq.drafts.len() + 1;
                let committed = steps[j].accepted + 1;
                i.state.seq_len[seq.slot] = lens[j] + committed;
                rt.last_rows[seq.slot] = committed;
                if committed < m_j {
                    rollbacks += 1;
                    i.rollback_sconv(seq.slot, &rt.stream, snap_buf, j * seg, offs[j], committed)?;
                }
            }
        }
        let rollback_s = t_roll.elapsed().as_secs_f64();

        let t_sync = std::time::Instant::now();
        {
            let (rt, i) = self.split_inkling2_mut();
            if let Some(ds) = i.dspark.as_mut() {
                let active: Vec<(usize, usize, usize, usize)> = seqs
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| !stopped[j])
                    .map(|(j, seq)| (seq.slot, lens[j], offs[j], steps[j].accepted + 1))
                    .collect();
                if active.len() == 1 {
                    let (slot, _, row_off, committed) = active[0];
                    let pos_dev = unsafe { (i.ws.positions.as_ptr() as *const i32).add(row_off) };
                    let slot_dev = unsafe { (i.ws.slots.as_ptr() as *const i32).add(row_off) };
                    ds.ingest_taps_range(
                        &rt.stream,
                        row_off,
                        committed,
                        pos_dev,
                        slot_dev,
                        &[(slot, row_off + committed - 1)],
                    )?;
                } else if active.len() > 1 {
                    ds.ingest_taps_packed(&rt.stream, &active)?;
                }
            }
            rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
        }
        let sync_s = t_sync.elapsed().as_secs_f64();

        if let Some(tm) = self.rt.spec_timing.as_mut() {
            tm.draft_s += draft_s;
            tm.verify_s += verify_s;
            tm.rollback_s += rollback_s;
            tm.sync_s += sync_s;
            tm.rollbacks += rollbacks;
            tm.steps += 1;
        }
        Ok(steps)
    }

    fn spec_verify_qwen4(
        &mut self,
        seqs: &[SpecSeq],
        draft_s: f64,
        mut pick: impl FnMut(usize, usize, &mut [f32]) -> (u32, bool),
    ) -> Result<Vec<SpecStep>, String> {
        let n = seqs.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let replay = spec_replay();
        if !replay && n > 1 {
            return Err(
                "a multi-sequence verify needs the stateful replay (TENYAK_SPEC_REPLAY)".into(),
            );
        }
        let t: usize = seqs.iter().map(|q| q.drafts.len() + 1).sum();
        let lr = self.logits_rows();
        if t > lr {
            return Err(format!(
                "a verify of {t} rows, but the engine keeps {lr} logits rows"
            ));
        }
        let v = self.unpadded_vocab_size();
        let mut toks: Vec<u32> = Vec::with_capacity(t);
        let mut slots: Vec<usize> = Vec::with_capacity(t);
        let mut offs: Vec<usize> = Vec::with_capacity(n);
        let mut lens: Vec<usize> = Vec::with_capacity(n);
        for q in seqs {
            offs.push(toks.len());
            lens.push(self.seq_len(q.slot));
            toks.push(q.token);
            toks.extend_from_slice(&q.drafts);
            slots.extend(std::iter::repeat_n(q.slot, q.drafts.len() + 1));
        }

        self.ensure_snap_segments(n)?;
        let ctxs: Vec<Vec<u64>> = {
            let (rt, q) = self.split_qwen4();
            if let Some(snap_buf) = rt.snap_buf.as_ref() {
                for (j, seq) in seqs.iter().enumerate() {
                    q.state.snapshot_at(
                        seq.slot,
                        &rt.stream,
                        snap_buf,
                        j * rt.snap_seg,
                        !replay,
                    )?;
                }
            }
            seqs.iter()
                .map(|seq| q.state.ngram_ctx[seq.slot].clone())
                .collect()
        };
        if replay {
            let (rt, q) = self.split_qwen4_mut();
            q.ensure_spec_record(rt, t)?;
        }
        let t_verify = std::time::Instant::now();
        self.rt.recording = replay;
        let rows: Vec<usize> = (0..t).collect();
        let r = self.forward_rows(&toks, &slots, &rows);
        self.rt.recording = false;
        let mut logits = r?;
        let verify_s = t_verify.elapsed().as_secs_f64();

        let mut steps: Vec<SpecStep> = Vec::with_capacity(n);
        let mut stopped: Vec<bool> = Vec::with_capacity(n);
        for (j, q) in seqs.iter().enumerate() {
            let k = q.drafts.len();
            let mut out: Vec<u32> = Vec::with_capacity(k + 1);
            let mut stop = false;
            for i in 0..=k {
                let r0 = (offs[j] + i) * v;
                let (tok, s) = pick(j, i, &mut logits[r0..r0 + v]);
                out.push(tok);
                if s {
                    stop = true;
                    break;
                }
                if i == k || tok != q.drafts[i] {
                    break;
                }
            }
            steps.push(SpecStep {
                accepted: out.len() - 1,
                tokens: out,
                verified_rows: k + 1,
            });
            stopped.push(stop);
        }

        let settle = self.rt.spec_settle;
        let stopped: Vec<bool> = stopped.into_iter().map(|s| s && !settle).collect();
        if stopped.iter().all(|&s| s) {
            if let Some(tm) = self.rt.spec_timing.as_mut() {
                tm.draft_s += draft_s;
                tm.verify_s += verify_s;
                tm.steps += 1;
            }
            return Ok(steps);
        }

        let t_roll = std::time::Instant::now();
        let mut rollbacks = 0usize;
        if replay {
            let mut segs: Vec<crate::forward::ReplaySeg> = Vec::new();
            {
                let (rt, q) = self.split_qwen4();
                for (j, seq) in seqs.iter().enumerate() {
                    let acc = steps[j].accepted;
                    if stopped[j] || acc == seq.drafts.len() {
                        continue;
                    }
                    if let Some(snap_buf) = rt.snap_buf.as_ref() {
                        crate::state::Qwen4StateSnapshot::restore_at(
                            &q.state,
                            seq.slot,
                            &rt.stream,
                            snap_buf,
                            j * rt.snap_seg,
                        )?;
                    }
                    segs.push(crate::forward::ReplaySeg {
                        slot: seq.slot,
                        pos0: lens[j],
                        r0: offs[j],
                        n: acc + 1,
                    });
                }
            }
            rollbacks = segs.len();
            {
                let (rt, q) = self.split_qwen4_mut();
                q.replay_multi(rt, &segs)?;
            }
            for (j, seq) in seqs.iter().enumerate() {
                let acc = steps[j].accepted;
                if stopped[j] || acc == seq.drafts.len() {
                    continue;
                }
                let kept = &toks[offs[j]..offs[j] + acc + 1];
                let (rt, q) = self.split_qwen4_mut();
                q.state.ngram_ctx[seq.slot] = q.ngram_ctx_after(&ctxs[j], kept);
                q.state.seq_len[seq.slot] = lens[j] + acc + 1;
                rt.last_rows[seq.slot] = acc + 1;
            }
        } else {
            let seq = &seqs[0];
            let acc = steps[0].accepted;
            if !stopped[0] && acc < seq.drafts.len() {
                rollbacks = 1;
                {
                    let (rt, q) = self.split_qwen4_mut();
                    if let Some(snap_buf) = rt.snap_buf.as_ref() {
                        crate::state::Qwen4StateSnapshot::restore_at(
                            &q.state, seq.slot, &rt.stream, snap_buf, 0,
                        )?;
                    }
                    q.state.ngram_ctx[seq.slot] = ctxs[0].clone();
                    q.state.seq_len[seq.slot] = lens[0];
                }
                let kept = &toks[..=acc];
                self.forward(seq.slot, kept)?;
            }
        }
        let mut head_rewinds = 0usize;
        {
            let (rt, q) = self.split_qwen4_mut();
            for (j, seq) in seqs.iter().enumerate() {
                let acc = steps[j].accepted;
                if !seq.sync_head || stopped[j] {
                    continue;
                }
                let head = q.drafter.mtp_mut().ok_or("no MTP head")?;
                // The head's row `p` was made from the drafted token at `p + 1`:
                // only the rows below `lens + min(acc, head_valid)` are for
                // tokens that were committed *and* drafted by the head itself.
                let keep = lens[j] + acc.min(seq.head_valid);
                if head.rows[seq.slot] > keep {
                    let st = head.slot_state(seq.slot);
                    head.load_snapshot(seq.slot, keep - 1, &st, &rt.stream)?;
                    head_rewinds += (head.rows[seq.slot] <= lens[j] + acc) as usize;
                    head.rows[seq.slot] = keep;
                }
            }
        }
        let rollback_s = t_roll.elapsed().as_secs_f64();

        let t_sync = std::time::Instant::now();
        let items: Vec<(usize, &[u32], u32)> = seqs
            .iter()
            .enumerate()
            .filter(|(j, q)| q.sync_head && !stopped[*j])
            .map(|(j, q)| {
                let acc = steps[j].accepted;
                (
                    q.slot,
                    &toks[offs[j]..offs[j] + acc + 1],
                    steps[j].tokens[acc],
                )
            })
            .collect();
        if !items.is_empty() {
            self.mtp_sync_multi(&items)?;
        }
        self.rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
        let sync_s = t_sync.elapsed().as_secs_f64();
        if let Some(tm) = self.rt.spec_timing.as_mut() {
            tm.draft_s += draft_s;
            tm.verify_s += verify_s;
            tm.rollback_s += rollback_s;
            tm.sync_s += sync_s;
            tm.rollbacks += rollbacks;
            tm.head_rewinds += head_rewinds;
            tm.steps += 1;
        }
        Ok(steps)
    }

    pub fn note_draft_time(&mut self, secs: f64) {
        if let Some(t) = self.rt.spec_timing.as_mut() {
            t.draft_s += secs;
        }
    }

    pub fn reset_spec_timing(&mut self) {
        self.rt.spec_timing = Some(SpecTiming::default());
    }

    pub fn spec_timing(&self) -> Option<SpecTiming> {
        self.rt.spec_timing
    }

    pub fn replay_selftest(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<(bool, bool, bool), String> {
        let n = tokens.len();
        if n < 2 {
            return Err("the replay self-test needs at least 2 tokens".into());
        }
        let l = self.seq_len(slot);
        let bytes = self.as_qwen4().state.snapshot_bytes(slot);
        let table = tenyak_cuda::bufspec::BufTable::from_rows(
            "replay self-test snapshot",
            [tenyak_cuda::bufspec::BufRow::device("selftest", bytes)],
        );
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let tmp = cur.alloc_device("selftest", None).map_err(|e| match e {
            tenyak_cuda::bufspec::BufAllocError::Cuda { row, code } => {
                format!("selftest buffer: {code} ({} bytes)", row.spec.bytes)
            }
            other => other.to_string(),
        })?;
        cur.finish().map_err(|e| e.to_string())?;
        let download = |eng: &Self| -> Result<Vec<u8>, String> {
            let (rt, q) = eng.split_qwen4();
            q.state.snapshot_into(slot, &rt.stream, &tmp)?;
            rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
            let mut v = vec![0u8; bytes];
            tmp.copy_to_host(&mut v).map_err(|e| format!("d2h: {e}"))?;
            Ok(v)
        };
        {
            let (rt, q) = self.split_qwen4_mut();
            let snap_buf = rt.snap_buf.as_ref().ok_or("no snapshot buffer")?;
            q.state.snapshot_into(slot, &rt.stream, snap_buf)?;
            q.ensure_spec_record(rt, n)?;
        }
        self.rt.recording = true;
        let r = self.forward(slot, tokens);
        self.rt.recording = false;
        r?;
        let f = download(self)?;

        {
            let (rt, q) = self.split_qwen4_mut();
            let snap_buf = rt.snap_buf.as_ref().ok_or("no snapshot buffer")?;
            crate::state::Qwen4StateSnapshot::restore(&q.state, slot, &rt.stream, snap_buf)?;
            q.replay_stateful(rt, slot, l, 0, n)?;
        }
        let full = download(self)? == f;

        {
            let (rt, q) = self.split_qwen4_mut();
            let snap_buf = rt.snap_buf.as_ref().ok_or("no snapshot buffer")?;
            crate::state::Qwen4StateSnapshot::restore(&q.state, slot, &rt.stream, snap_buf)?;
            q.replay_stateful(rt, slot, l, 0, n - 1)?;
        }
        let differs = download(self)? != f;
        {
            let (rt, q) = self.split_qwen4_mut();
            q.replay_stateful(rt, slot, l, n - 1, 1)?;
        }
        let composed = download(self)? == f;
        self.rt.last_rows[slot] = n;
        Ok((full, differs, composed))
    }

    pub fn rollback_selftest(&mut self, slot: usize, tokens: &[u32]) -> Result<f32, String> {
        if tokens.len() < 2 {
            return Err("the rollback self-test needs at least 2 tokens".into());
        }
        let v = self.unpadded_vocab_size();
        let l = self.seq_len(slot);
        let first = tokens[0];

        let ngram_ctx = {
            let (rt, q) = self.split_qwen4();
            let snap_buf = rt.snap_buf.as_ref().ok_or("no snapshot buffer")?;
            q.state.snapshot_into(slot, &rt.stream, snap_buf)?;
            q.state.ngram_ctx[slot].clone()
        };

        let a = self.forward(slot, &[first])?;
        let a = a[a.len() - v..].to_vec();

        let _ = self.forward(slot, &tokens[1..])?;
        self.rt.stream.sync().map_err(|e| format!("sync: {e}"))?;

        {
            let (rt, q) = self.split_qwen4_mut();
            let snap_buf = rt.snap_buf.as_ref().ok_or("no snapshot buffer")?;
            crate::state::Qwen4StateSnapshot::restore(&q.state, slot, &rt.stream, snap_buf)?;
            q.state.ngram_ctx[slot] = ngram_ctx;
            q.state.seq_len[slot] = l;
        }
        let b = self.forward(slot, &[first])?;
        let b = &b[b.len() - v..];

        let mut worst = 0f32;
        for (x, y) in a.iter().zip(b) {
            worst = worst.max((x - y).abs());
        }
        Ok(worst)
    }
}

#[cfg(test)]
mod bufspec_c4_tests {
    //! CPU only: the packed spec record's request.
    use super::*;

    /// One row, at least 4 bytes, at the first size and at every growth.
    #[test]
    fn bufspec_spec_record_row() {
        for bytes in [0usize, 3, 4, 1 << 20] {
            let ctx = format!("bytes={bytes}");
            let table = SpecRecord::specs(bytes);
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(table.rows().len(), 1, "{ctx}");
            assert_eq!(table.rows()[0].spec.bytes, bytes.max(4), "{ctx}");
            assert_eq!(table.total(tenyak_cuda::bufspec::BufBacking::Device).unwrap(), bytes.max(4), "{ctx}");
        }
    }
}
