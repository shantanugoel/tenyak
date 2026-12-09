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
    let k = *K.get_or_init(|| std::env::var("TENYAK_SPEC_MTP_K").ok().and_then(|v| v.parse().ok()));
    k.unwrap_or(if n <= 2 { 2 } else { 1 }).clamp(1, SPEC_MAX_K)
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
    *T.get_or_init(|| std::env::var("TENYAK_DF_TAU").ok().and_then(|v| v.parse().ok()).unwrap_or(0.3))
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
    pub(crate) fn new(cfg: &TextConfig, rows: usize) -> Result<Self, String> {
        let n_gdn = (0..cfg.num_hidden_layers).filter(|&l| !cfg.is_full_attention(l)).count();
        let n_qsa = cfg.num_hidden_layers - n_gdn;
        let n_ple = cfg.ple_layer_ids.len();
        let key_dim = cfg.linear_key_head_dim * cfg.linear_num_key_heads;
        let conv_dim = key_dim * 2 + cfg.linear_value_head_dim * cfg.linear_num_value_heads;
        let hv = cfg.linear_num_value_heads;
        let idx_w = (cfg.indexer_n_heads.unwrap_or(0) + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let hdim = cfg.hc_count * cfg.hidden_size;
        let bytes = rows * 2 * (n_gdn * (conv_dim + 2 * hv) + n_qsa * idx_w + n_ple * hdim);
        let buf = DeviceBuf::new(bytes.max(4)).map_err(|e| format!("spec record: {e}"))?;
        Ok(Self { buf, rows, conv_dim, hv, idx_w, hdim, n_gdn, n_qsa })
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
        self.drafter.mtp()
    }

    /// Mutable access to the active MTP head, if MTP is the active drafter.
    pub fn mtp_mut(&mut self) -> Option<&mut MtpHead> {
        self.drafter.mtp_mut()
    }

    /// Active DFlash2 drafter, if enabled.
    pub fn dflash(&self) -> Option<&DflashDraft> {
        self.drafter.dflash()
    }

    /// Mutable access to the active DFlash2 drafter, if enabled.
    pub fn dflash_mut(&mut self) -> Option<&mut DflashDraft> {
        self.drafter.dflash_mut()
    }

    /// Capabilities of the active drafter.
    pub fn drafter_caps(&self) -> DrafterCaps {
        self.drafter.caps(self.ws.logits_rows)
    }

    /// Resident device bytes of all per-slot state (trunk + drafter KV bank, if any).
    pub fn state_device_bytes(&self) -> usize {
        self.state.device_bytes() + self.drafter.state_device_bytes()
    }

    /// Sync the active drafter after a trunk forward, if it requires post-sync
    /// (currently MTP; a no-op for DFlash2 and `None`).
    pub fn drafter_sync_multi(&mut self, items: &[(usize, &[u32], u32)]) -> Result<(), String> {
        if self.drafter.is_mtp() {
            self.mtp_sync_multi(items)
        } else {
            Ok(())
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
        match &self.drafter {
            Drafter::Dflash(_) => self.dflash_step_with(slot, token, max_k, draft_cols, pick),
            Drafter::Mtp(_) => self.speculative_step_with(slot, token, max_k, draft_cols, pick),
            Drafter::None => Err("no speculative drafter is enabled".into()),
        }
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
        match &self.drafter {
            Drafter::Dflash(_) => {
                let q: Vec<(usize, u32)> = ready.iter().map(|&j| (slots[j], anchors[j])).collect();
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
                // Deeper drafts chain through the head one row per slot at a
                // time, all slots in one layer call, while some sequence's
                // next draft could still make the plan.
                for depth in 1..kcap {
                    let rows_now: usize = n + chains.iter().map(|c| c.len()).sum::<usize>();
                    let next: Vec<usize> = ready
                        .iter()
                        .copied()
                        .filter(|&j| kmax[j] > depth && chains[j].len() == depth && chains[j][depth - 1] >= MTP_CHAIN_MIN)
                        .collect();
                    if next.is_empty() || rows_now >= cap {
                        break;
                    }
                    let q: Vec<(usize, u32)> = next.iter().map(|&j| (slots[j], drafts[j][depth - 1])).collect();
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
        let cols = draft_vocab(self.cfg.vocab_size);
        self.speculative_step_with(slot, token, k, cols, |_, row| (argmax(row), false))
    }

    /// [`Engine::speculative_step`] with the caller choosing the tokens.
    ///
    /// `pick(i, row)` is called for the verify's logits rows in order and
    /// returns the token committed at that position and whether the sequence
    /// stops there.  Row `i + 1` is only offered when row `i`'s token equals
    /// draft `i`: the row was computed from that draft, so it is the true
    /// next-token distribution only then.  Sampling each row and accepting a
    /// draft iff the sample equals it commits exactly the sequence that
    /// sampling one token at a time would — for a deterministic draft this is
    /// the same law as speculative rejection sampling — so `pick` may be any
    /// sampler, not only argmax.
    ///
    /// When `pick` stops the sequence, the state is left as the verify left it
    /// (the slot is about to be freed) and the head is not synced.
    ///
    /// The head drafts over the first `draft_cols` token ids (see
    /// [`Engine::mtp_draft_cols`]); the verify always scores all of them.
    pub fn speculative_step_with(
        &mut self,
        slot: usize,
        token: u32,
        k: usize,
        draft_cols: usize,
        pick: impl FnMut(usize, &mut [f32]) -> (u32, bool),
    ) -> Result<SpecStep, String> {
        let snap_rows = self.mtp().ok_or("this checkpoint has no MTP head")?.snap_rows;
        if k + 1 > snap_rows {
            return Err(format!(
                "a draft of {k} tokens needs {} snapshot rows, but the head keeps {snap_rows}",
                k + 1
            ));
        }

        // ---- draft -------------------------------------------------------
        let t_draft = std::time::Instant::now();
        let drafts = self.mtp_draft_cols(slot, token, k, draft_cols)?;
        self.stream.sync().map_err(|e| format!("sync: {e}"))?;
        let draft_s = t_draft.elapsed().as_secs_f64();
        self.spec_verify(slot, token, drafts, draft_s, true, pick)
    }

    /// A speculative step drafted by the DFlash2 drafter (see
    /// [`Engine::enable_dflash`]): `block - 1` tokens in one draft forward,
    /// verified, accepted and rolled back exactly like
    /// [`Engine::speculative_step_with`].
    pub fn dflash_step_with(
        &mut self,
        slot: usize,
        token: u32,
        max_k: usize,
        draft_cols: usize,
        pick: impl FnMut(usize, &mut [f32]) -> (u32, bool),
    ) -> Result<SpecStep, String> {
        let t_draft = std::time::Instant::now();
        let mut drafts = self.dflash_draft(slot, token, draft_cols)?;
        drafts.truncate(max_k.max(1));
        // verify only the prefix the drafter is confident in: every extra
        // verify row costs most of a MoE layer's expert reads
        let tau = dflash_tau();
        if tau > 0.0 {
            let conf = &self.dflash().unwrap().conf;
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
        let draft_s = t_draft.elapsed().as_secs_f64();
        self.spec_verify(slot, token, drafts, draft_s, false, pick)
    }

    /// Verify `drafts` after `token` for a single sequence.
    fn spec_verify(
        &mut self,
        slot: usize,
        token: u32,
        drafts: Vec<u32>,
        draft_s: f64,
        mtp: bool,
        mut pick: impl FnMut(usize, &mut [f32]) -> (u32, bool),
    ) -> Result<SpecStep, String> {
        let mut steps = self.spec_verify_impl(
            &[SpecSeq { slot, token, drafts, sync_head: mtp }],
            draft_s,
            |_, i, row| pick(i, row),
        )?;
        Ok(steps.pop().expect("single-sequence verify returns one step"))
    }

    /// One speculative verify over several sequences at once.
    ///
    /// Each sequence contributes `token` and its drafts as one contiguous
    /// group of a single batched forward; then, per sequence, the longest
    /// prefix the trunk agrees with is committed (`pick(i, row)` is called
    /// for sequence `i`'s rows in order, exactly as in
    /// [`Engine::speculative_step_with`]), and the sequences that rejected a
    /// draft are rolled back together: their snapshots are restored and the
    /// stateful ops replayed over their accepted rows in one batch.  A
    /// sequence with no drafts is a plain decode row.
    ///
    /// With `sync_head` set on a sequence, its MTP head is kept in step with
    /// the trunk (all such sequences' rows go through the head together).
    pub fn spec_verify_multi(
        &mut self,
        seqs: &[SpecSeq],
        mut pick: impl FnMut(usize, &mut [f32]) -> (u32, bool),
    ) -> Result<Vec<SpecStep>, String> {
        if !spec_replay() {
            return Err("a multi-sequence verify needs the stateful replay (TENYAK_SPEC_REPLAY)".into());
        }
        self.spec_verify_impl(seqs, 0.0, |j, _, row| pick(j, row))
    }

    /// Unified single- and multi-sequence verify, accept, rollback, and head-sync.
    fn spec_verify_impl(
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
            return Err("a multi-sequence verify needs the stateful replay (TENYAK_SPEC_REPLAY)".into());
        }
        let t: usize = seqs.iter().map(|q| q.drafts.len() + 1).sum();
        if t > self.ws.logits_rows {
            return Err(format!(
                "a verify of {t} rows, but the engine keeps {} logits rows",
                self.ws.logits_rows
            ));
        }
        let v = self.cfg.vocab_size;
        let mut toks: Vec<u32> = Vec::with_capacity(t);
        let mut slots: Vec<usize> = Vec::with_capacity(t);
        let mut offs: Vec<usize> = Vec::with_capacity(n);
        let mut lens: Vec<usize> = Vec::with_capacity(n);
        for q in seqs {
            offs.push(toks.len());
            lens.push(self.state.seq_len[q.slot]);
            toks.push(q.token);
            toks.extend_from_slice(&q.drafts);
            slots.extend(std::iter::repeat_n(q.slot, q.drafts.len() + 1));
        }

        // ---- verify ------------------------------------------------------
        self.ensure_snap_segments(n)?;
        for (j, q) in seqs.iter().enumerate() {
            // A recording verify saves the DeltaNet states itself (see `gdn_block`).
            self.state.snapshot_at(q.slot, &self.stream, &self.snap_buf, j * self.snap_seg, !replay)?;
        }
        let ctxs: Vec<Vec<u64>> = seqs.iter().map(|q| self.state.ngram_ctx[q.slot].clone()).collect();
        if replay {
            self.ensure_spec_record(t)?;
        }
        let t_verify = std::time::Instant::now();
        self.recording = replay;
        let rows: Vec<usize> = (0..t).collect();
        let r = self.forward_rows(&toks, &slots, &rows);
        self.recording = false;
        let mut logits = r?;
        let verify_s = t_verify.elapsed().as_secs_f64();

        // ---- accept the longest matching prefix --------------------------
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
            steps.push(SpecStep { accepted: out.len() - 1, tokens: out, verified_rows: k + 1 });
            stopped.push(stop);
        }

        // with `spec_settle`, a stopped sequence is settled like the others
        let settle = self.spec_settle;
        let stopped: Vec<bool> = stopped.into_iter().map(|s| s && !settle).collect();
        if stopped.iter().all(|&s| s) {
            if let Some(tm) = self.spec_timing.as_mut() {
                tm.draft_s += draft_s;
                tm.verify_s += verify_s;
                tm.steps += 1;
            }
            return Ok(steps);
        }

        // ---- roll back ---------------------------------------------------
        let t_roll = std::time::Instant::now();
        let mut rollbacks = 0usize;
        if replay {
            let mut segs: Vec<crate::forward::ReplaySeg> = Vec::new();
            for (j, q) in seqs.iter().enumerate() {
                let acc = steps[j].accepted;
                if stopped[j] || acc == q.drafts.len() {
                    continue;
                }
                crate::state::StateSnapshot::restore_at(&self.state, q.slot, &self.stream, &self.snap_buf, j * self.snap_seg)?;
                segs.push(crate::forward::ReplaySeg { slot: q.slot, pos0: lens[j], r0: offs[j], n: acc + 1 });
            }
            rollbacks = segs.len();
            self.replay_multi(&segs)?;
            for (j, q) in seqs.iter().enumerate() {
                let acc = steps[j].accepted;
                if stopped[j] || acc == q.drafts.len() {
                    continue;
                }
                let kept = &toks[offs[j]..offs[j] + acc + 1];
                self.state.ngram_ctx[q.slot] = self.ngram_ctx_after(&ctxs[j], kept);
                self.state.seq_len[q.slot] = lens[j] + acc + 1;
                self.last_rows[q.slot] = acc + 1;
            }
        } else {
            // `TENYAK_SPEC_REPLAY=forward` fallback (single sequence only)
            let q = &seqs[0];
            let acc = steps[0].accepted;
            if !stopped[0] && acc < q.drafts.len() {
                rollbacks = 1;
                crate::state::StateSnapshot::restore_at(&self.state, q.slot, &self.stream, &self.snap_buf, 0)?;
                self.state.ngram_ctx[q.slot] = ctxs[0].clone();
                self.state.seq_len[q.slot] = lens[0];
                let kept = &toks[..=acc];
                self.forward(q.slot, kept)?;
            }
        }
        for (j, q) in seqs.iter().enumerate() {
            let acc = steps[j].accepted;
            if !q.sync_head || stopped[j] {
                continue;
            }
            // Head rows past the accepted length were drafted from tokens the
            // trunk did not commit (or did not verify): rewind its bookkeeping
            // to the last good row.
            let head = self.drafter.mtp_mut().ok_or("no MTP head")?;
            if head.rows[q.slot] > lens[j] + acc {
                let st = head.slot_state(q.slot);
                head.load_snapshot(q.slot, lens[j] + acc - 1, &st, &self.stream)?;
                head.rows[q.slot] = lens[j] + acc;
            }
        }
        let rollback_s = t_roll.elapsed().as_secs_f64();

        // ---- fill the heads' rows ----------------------------------------
        let t_sync = std::time::Instant::now();
        let items: Vec<(usize, &[u32], u32)> = seqs
            .iter()
            .enumerate()
            .filter(|(j, q)| q.sync_head && !stopped[*j])
            .map(|(j, q)| {
                let acc = steps[j].accepted;
                (q.slot, &toks[offs[j]..offs[j] + acc + 1], steps[j].tokens[acc])
            })
            .collect();
        if !items.is_empty() {
            self.mtp_sync_multi(&items)?;
        }
        self.stream.sync().map_err(|e| format!("sync: {e}"))?;
        let sync_s = t_sync.elapsed().as_secs_f64();
        if let Some(tm) = self.spec_timing.as_mut() {
            tm.draft_s += draft_s;
            tm.verify_s += verify_s;
            tm.rollback_s += rollback_s;
            tm.sync_s += sync_s;
            tm.rollbacks += rollbacks;
            tm.steps += 1;
        }
        Ok(steps)
    }

    /// Add a draft's wall clock to the speculative-step timing, if kept.
    pub fn note_draft_time(&mut self, secs: f64) {
        if let Some(t) = self.spec_timing.as_mut() {
            t.draft_s += secs;
        }
    }

    /// Start (or restart) the speculative-step timing accumulator.
    pub fn reset_spec_timing(&mut self) {
        self.spec_timing = Some(SpecTiming::default());
    }

    /// The accumulated speculative-step timing, if `reset_spec_timing` was
    /// called.
    pub fn spec_timing(&self) -> Option<SpecTiming> {
        self.spec_timing
    }

    /// An exact test of the stateful replay.
    ///
    /// Runs a recorded forward over `tokens` and keeps the state it ends in
    /// (`F`).  Then, from the snapshot taken before it:
    ///
    /// 1. replaying all rows must give `F` bit for bit;
    /// 2. replaying all rows but the last must *not* give `F` (the negative
    ///    control: the comparison can see a one-row difference);
    /// 3. replaying the last row on top of (2) must give `F` bit for bit,
    ///    which is what a rollback to an accepted prefix relies on.
    ///
    /// Leaves the slot at the end of `tokens`.  Returns the three outcomes.
    pub fn replay_selftest(&mut self, slot: usize, tokens: &[u32]) -> Result<(bool, bool, bool), String> {
        let n = tokens.len();
        if n < 2 {
            return Err("the replay self-test needs at least 2 tokens".into());
        }
        let l = self.state.seq_len[slot];
        let bytes = self.state.snapshot_bytes(slot);
        let tmp = DeviceBuf::new(bytes).map_err(|e| format!("selftest buffer: {e}"))?;
        let download = |eng: &Self| -> Result<Vec<u8>, String> {
            eng.state.snapshot_into(slot, &eng.stream, &tmp)?;
            eng.stream.sync().map_err(|e| format!("sync: {e}"))?;
            let mut v = vec![0u8; bytes];
            tmp.copy_to_host(&mut v).map_err(|e| format!("d2h: {e}"))?;
            Ok(v)
        };
        self.state.snapshot_into(slot, &self.stream, &self.snap_buf)?;
        self.ensure_spec_record(n)?;
        self.recording = true;
        let r = self.forward(slot, tokens);
        self.recording = false;
        r?;
        let f = download(self)?;

        crate::state::StateSnapshot::restore(&self.state, slot, &self.stream, &self.snap_buf)?;
        self.replay_stateful(slot, l, 0, n)?;
        let full = download(self)? == f;

        crate::state::StateSnapshot::restore(&self.state, slot, &self.stream, &self.snap_buf)?;
        self.replay_stateful(slot, l, 0, n - 1)?;
        let differs = download(self)? != f;
        self.replay_stateful(slot, l, n - 1, 1)?;
        let composed = download(self)? == f;
        self.last_rows[slot] = n;
        Ok((full, differs, composed))
    }

    /// An exact test of the rollback machinery.
    ///
    /// Returns the largest elementwise difference between forwarding `tokens[0]`
    /// directly vs forwarding `tokens[1..]`, restoring the snapshot, and
    /// forwarding `tokens[0]` again (must be 0.0, bit-identical).
    pub fn rollback_selftest(&mut self, slot: usize, tokens: &[u32]) -> Result<f32, String> {
        if tokens.len() < 2 {
            return Err("the rollback self-test needs at least 2 tokens".into());
        }
        let v = self.cfg.vocab_size;
        let l = self.state.seq_len[slot];
        let first = tokens[0];

        self.state.snapshot_into(slot, &self.stream, &self.snap_buf)?;
        let ngram_ctx = self.state.ngram_ctx[slot].clone();

        let a = self.forward(slot, &[first])?;
        let a = a[a.len() - v..].to_vec();

        let _ = self.forward(slot, &tokens[1..])?;
        self.stream.sync().map_err(|e| format!("sync: {e}"))?;

        crate::state::StateSnapshot::restore(&self.state, slot, &self.stream, &self.snap_buf)?;
        self.state.ngram_ctx[slot] = ngram_ctx;
        self.state.seq_len[slot] = l;
        let b = self.forward(slot, &[first])?;
        let b = &b[b.len() - v..];

        let mut worst = 0f32;
        for (x, y) in a.iter().zip(b) {
            worst = worst.max((x - y).abs());
        }
        Ok(worst)
    }
}
