//! NemoChonk sparse state geometry and allocation: paged KV and indexer banks
//! follow Qwen4's `Layered` reservations (one slice per layer and slot, backed
//! page by page), with kernels taking each slice's stride in bytes.

use std::cell::Cell;
use std::os::raw::c_void;

use tenyak_cuda::bufspec::{BufBacking, BufCursor, BufRow, BufTable};
use tenyak_model::nemochonk::{NemoConfig, NemoMixer};

use crate::state::{reset_poison, Layered, PositionalBank, PrefixState, KV_PAD};
use crate::KvDtype;

pub const KV_ROW_FP8: usize = 2 * NemoConfig::SPARSE_DIM + 4 * size_of::<f32>();
pub const KV_ROW_BF16: usize = NemoConfig::SPARSE_DIM * 2;
pub const INDEX_ROW_BYTES: usize = NemoConfig::INDEX_DIM + size_of::<f32>();

/// One sparse KV/indexer bank: `layers` slices of `max_len` rows per slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparsePlan {
    pub slots: usize,
    pub max_len: usize,
    pub layers: usize,
    pub dtype: KvDtype,
    pub granularity: usize,
    pub paged: bool,
    /// Bytes of one KV row: 528 for the joint FP8 row, 512 per bank for BF16.
    pub kv_row: usize,
    pub index_row: usize,
    /// One `(layer, slot)` slice of a KV bank, whole pages when paged.
    pub kv_per: usize,
    pub index_per: usize,
}

impl SparsePlan {
    pub fn new(
        slots: usize,
        max_len: usize,
        layers: usize,
        paged: bool,
        dtype: KvDtype,
        granularity: usize,
    ) -> Result<Self, String> {
        if max_len == 0 {
            return Err("NemoChonk sparse bank needs a positive context".into());
        }
        let kv_row = match dtype {
            KvDtype::Fp8 => KV_ROW_FP8,
            KvDtype::Bf16 => KV_ROW_BF16,
            KvDtype::Nvfp4 => {
                return Err(format!(
                    "NemoChonk KV dtype {} is not supported",
                    dtype.name()
                ))
            }
        };
        if paged && granularity == 0 {
            return Err("kv: the CUDA virtual memory API is not available".into());
        }
        let round = |bytes: usize| {
            if paged {
                bytes.next_multiple_of(granularity.max(1))
            } else {
                bytes
            }
        };
        Ok(Self {
            slots,
            max_len,
            layers,
            dtype,
            granularity: if paged { granularity } else { 1 },
            paged,
            kv_row,
            index_row: INDEX_ROW_BYTES,
            kv_per: round(max_len.checked_mul(kv_row).ok_or("kv slice overflow")?),
            index_per: round(
                max_len
                    .checked_mul(INDEX_ROW_BYTES)
                    .ok_or("indexer slice overflow")?,
            ),
        })
    }

    /// The sparse banks as `(name, row bytes, slice bytes)`. FP8 keeps K and V
    /// in one row; BF16 has two banks.
    pub fn banks(&self) -> Vec<(&'static str, usize, usize)> {
        let idx = ("indexer", self.index_row, self.index_per);
        match self.dtype {
            KvDtype::Fp8 => vec![("kv", self.kv_row, self.kv_per), idx],
            KvDtype::Bf16 => vec![("k", self.kv_row, self.kv_per), ("v", self.kv_row, self.kv_per), idx],
            KvDtype::Nvfp4 => Vec::new(),
        }
    }

    /// Rows a slot commits/needs for `end` positions: the `KV_PAD` slack covers
    /// the speculative rows and MTP head rows inside one growth check.
    pub fn want_rows(&self, end: usize) -> usize {
        end.saturating_add(KV_PAD).min(self.max_len)
    }

    /// Fresh bytes one slot maps for `end` rows in one layer (paged only; 0
    /// when dense).
    fn layer_bytes_at(&self, end: usize) -> usize {
        if !self.paged {
            return 0;
        }
        let g = self.granularity.max(1);
        let rows = self.want_rows(end);
        let mapped = |row: usize, per: usize| {
            let want = rows.saturating_mul(row).min(per);
            want.next_multiple_of(g).min(per)
        };
        self.banks()
            .iter()
            .map(|&(_, row, per)| mapped(row, per))
            .sum()
    }

    /// Fresh bytes one slot maps for `end` rows across every layer.
    pub fn bytes_at(&self, end: usize) -> usize {
        self.layers * self.layer_bytes_at(end)
    }

    /// Bytes of one token's KV rows across every layer (no indexer rows).
    pub fn kv_token_bytes(&self) -> usize {
        let row = self.kv_row;
        self.layers * match self.dtype {
            KvDtype::Fp8 => row,
            KvDtype::Bf16 => 2 * row,
            KvDtype::Nvfp4 => 0,
        }
    }

    /// Bytes per token across the sparse layers/banks.
    pub fn per_token_bytes(&self) -> usize {
        let banks = match self.dtype {
            KvDtype::Fp8 => self.kv_row,
            KvDtype::Bf16 => self.kv_row * 2,
            KvDtype::Nvfp4 => 0,
        };
        self.layers * (banks + self.index_row)
    }

    fn push_rows(&self, table: &mut BufTable) {
        let backing = if self.paged {
            BufBacking::Reserve
        } else {
            BufBacking::Device
        };
        let g = self.granularity.max(1);
        for (name, _, per) in self.banks() {
            let total = self.layers * self.slots * per;
            let bytes = if self.paged { total.max(g) } else { total };
            table.push(BufRow::root(name, backing, bytes));
        }
    }

    /// The table of this bank's allocation rows.
    pub fn table(&self, owner: &'static str) -> BufTable {
        let mut table = BufTable::new(owner);
        self.push_rows(&mut table);
        table
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatePlan {
    pub slots: usize,
    pub max_len: usize,
    pub gdp_layers: usize,
    /// The trunk's sparse attention bank.
    pub sparse: SparsePlan,
}

impl StatePlan {
    pub fn with_granularity(
        cfg: &NemoConfig,
        slots: usize,
        max_len: usize,
        paged: bool,
        dtype: KvDtype,
        g: usize,
    ) -> Result<Self, String> {
        let trunk = cfg.attention_layers().count();
        let sparse = SparsePlan::new(slots, max_len, trunk, paged, dtype, g)?;
        let gdp_layers = cfg
            .blocks
            .iter()
            .filter(|b| b.mixer == NemoMixer::Gdp)
            .count();
        Ok(Self {
            slots,
            max_len,
            gdp_layers,
            sparse,
        })
    }

    pub fn new(
        cfg: &NemoConfig,
        slots: usize,
        max_len: usize,
        paged: bool,
        dtype: KvDtype,
    ) -> Result<Self, String> {
        let g = if paged {
            tenyak_cuda::VmmRange::granularity()
        } else {
            1
        };
        Self::with_granularity(cfg, slots, max_len, paged, dtype, g)
    }

    pub fn banks(&self) -> Vec<(&'static str, usize, usize)> {
        self.sparse.banks()
    }

    pub fn want_rows(&self, end: usize) -> usize {
        self.sparse.want_rows(end)
    }

    pub fn bytes_at(&self, end: usize) -> usize {
        self.sparse.bytes_at(end)
    }

    /// Bytes of one slot's live running state: the live GDP bank of every GDP
    /// layer plus its conv history.
    pub fn snapshot_bytes(&self) -> usize {
        self.gdp_layers * (NemoConfig::GDP_STATE_BYTES + NemoConfig::CONV_STATE_BYTES)
    }

    pub fn specs(&self, cfg: &NemoConfig) -> BufTable {
        let mut table = BufTable::new("nemochonk state");
        self.sparse.push_rows(&mut table);
        for (layer, block) in cfg.blocks.iter().enumerate() {
            if block.mixer == NemoMixer::Gdp {
                for (name, bytes) in [
                    ("gdp_input", NemoConfig::GDP_STATE_BYTES),
                    ("gdp_output", NemoConfig::GDP_STATE_BYTES),
                    ("conv", 2 * NemoConfig::CONV_STATE_BYTES),
                ] {
                    table.push(BufRow::device_at(name, layer, bytes * self.sparse.slots));
                }
            }
        }
        table
    }
}

/// Pointers into a sparse layer's banks, starting at the requested slot.
#[derive(Clone, Copy, Debug)]
pub struct SparseStateView {
    pub kv: *mut c_void,
    pub k: *mut c_void,
    pub v: *mut c_void,
    pub indexer: *mut c_void,
    pub kv_slot_bytes: usize,
    pub index_slot_bytes: usize,
    pub kv_row: usize,
    pub index_row: usize,
    pub dtype: KvDtype,
}

/// One sparse attention layer's KV and indexer banks (trunk or MTP).
pub struct SparseBank {
    plan: SparsePlan,
    kv: Option<Layered>,
    k: Option<Layered>,
    v: Option<Layered>,
    indexer: Layered,
}

impl SparseBank {
    pub(crate) fn from_cursor(cur: &mut BufCursor<'_>, plan: SparsePlan) -> Result<Self, String> {
        let backing = if plan.paged {
            BufBacking::Reserve
        } else {
            BufBacking::Device
        };
        let mut next = |name: &'static str, per: usize| -> Result<Layered, String> {
            let row = cur
                .next_root(name, None, backing)
                .map_err(|e| e.to_string())?;
            Layered::from_row(row, plan.layers, plan.slots, per, name)
        };
        let mut kv = None;
        let mut k = None;
        let mut v = None;
        let indexer;
        match plan.dtype {
            KvDtype::Fp8 => {
                kv = Some(next("kv", plan.kv_per)?);
                indexer = next("indexer", plan.index_per)?;
            }
            KvDtype::Bf16 => {
                k = Some(next("k", plan.kv_per)?);
                v = Some(next("v", plan.kv_per)?);
                indexer = next("indexer", plan.index_per)?;
            }
            KvDtype::Nvfp4 => return Err("NemoChonk KV dtype nvfp4 is not supported".into()),
        }
        Ok(Self {
            plan,
            kv,
            k,
            v,
            indexer,
        })
    }

    pub fn new(plan: SparsePlan, owner: &'static str) -> Result<Self, String> {
        let table = plan.table(owner);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let bank = Self::from_cursor(&mut cur, plan)?;
        cur.finish().map_err(|e| e.to_string())?;
        Ok(bank)
    }

    pub fn plan(&self) -> &SparsePlan {
        &self.plan
    }

    fn banks_for_commit(&self) -> Vec<(&Layered, usize)> {
        let mut out = Vec::new();
        if let Some(kv) = &self.kv {
            out.push((kv, self.plan.kv_row));
        }
        if let Some(k) = &self.k {
            out.push((k, self.plan.kv_row));
        }
        if let Some(v) = &self.v {
            out.push((v, self.plan.kv_row));
        }
        out.push((&self.indexer, self.plan.index_row));
        out
    }

    fn bank_want(&self, end: usize, row: usize) -> usize {
        self.plan.want_rows(end).saturating_mul(row)
    }

    pub fn need(&self, slot: usize, end: usize) -> usize {
        self.banks_for_commit()
            .iter()
            .map(|&(bank, row)| bank.need(slot, self.bank_want(end, row)))
            .sum()
    }

    pub fn commit(&self, slot: usize, end: usize) -> Result<usize, String> {
        let mut added = 0usize;
        for (bank, row) in self.banks_for_commit() {
            added += bank.commit(slot, self.bank_want(end, row))?;
        }
        Ok(added)
    }

    pub fn trim(&self, slot: usize, keep: Option<usize>) -> Result<usize, String> {
        let mut freed = 0usize;
        for (bank, row) in self.banks_for_commit() {
            let want = keep.map_or(0, |e| self.bank_want(e, row));
            freed += bank.trim(slot, want)?;
        }
        Ok(freed)
    }

    pub fn committed(&self, slot: usize) -> usize {
        self.banks_for_commit()
            .iter()
            .map(|(bank, _)| bank.committed(slot))
            .sum()
    }

    pub fn per_token_bytes(&self) -> usize {
        self.plan.per_token_bytes()
    }

    pub fn kv_token_bytes(&self) -> usize {
        self.plan.kv_token_bytes()
    }

    pub fn rows(&self, slot: usize) -> usize {
        self.banks_for_commit()
            .iter()
            .map(|&(bank, row)| bank.committed_per_layer(slot) / row.max(1))
            .min()
            .unwrap_or(self.plan.max_len)
            .min(self.plan.max_len)
    }

    pub fn sparse_state(&self, layer: usize, slot: usize) -> SparseStateView {
        assert!(layer < self.plan.layers);
        assert!(slot < self.plan.slots);
        let kv = self.kv.as_ref().map_or(std::ptr::null_mut(), |b| b.at(layer, slot));
        let k = self.k.as_ref().map_or(std::ptr::null_mut(), |b| b.at(layer, slot));
        let v = self.v.as_ref().map_or(std::ptr::null_mut(), |b| b.at(layer, slot));
        SparseStateView {
            kv,
            k,
            v,
            indexer: self.indexer.at(layer, slot),
            kv_slot_bytes: self.plan.kv_per,
            index_slot_bytes: self.plan.index_per,
            kv_row: self.plan.kv_row,
            index_row: self.plan.index_row,
            dtype: self.plan.dtype,
        }
    }

    pub fn positional(&self, slot: usize, r: usize, kv: bool, idx: bool) -> Vec<(*mut c_void, usize)> {
        let mut v = Vec::new();
        for layer in 0..self.plan.layers {
            if kv {
                if let Some(bank) = &self.kv {
                    v.push((bank.at(layer, slot), r * self.plan.kv_row));
                }
                if let Some(bank) = &self.k {
                    v.push((bank.at(layer, slot), r * self.plan.kv_row));
                }
                if let Some(bank) = &self.v {
                    v.push((bank.at(layer, slot), r * self.plan.kv_row));
                }
            }
            if idx {
                v.push((self.indexer.at(layer, slot), r * self.plan.index_row));
            }
        }
        v
    }

    pub fn device_bytes(&self) -> usize {
        self.banks_for_commit()
            .iter()
            .map(|(b, _)| b.bytes())
            .sum()
    }

    pub fn buffers(&self) -> Vec<(&'static str, Option<usize>, BufBacking, usize, *mut c_void)> {
        let mut v = Vec::new();
        for (name, bank) in [
            ("kv", self.kv.as_ref()),
            ("k", self.k.as_ref()),
            ("v", self.v.as_ref()),
            ("indexer", Some(&self.indexer)),
        ] {
            if let Some(b) = bank {
                v.push((name, None, b.backing(), b.requested_bytes(), b.base()));
            }
        }
        v
    }

    pub fn reset_slot(&self, slot: usize) -> Result<(), String> {
        let value = if reset_poison(true) { 0xFF } else { 0 };
        for bank in [
            self.kv.as_ref(),
            self.k.as_ref(),
            self.v.as_ref(),
            Some(&self.indexer),
        ]
        .into_iter()
        .flatten()
        {
            let n = bank.committed_per_layer(slot);
            if n == 0 {
                continue;
            }
            for layer in 0..bank.layers {
                tenyak_cuda::memset(bank.at(layer, slot), value, n)
                    .map_err(|e| format!("reset NemoChonk sparse slot {slot}: CUDA error {e}"))?;
            }
        }
        Ok(())
    }

    pub(crate) fn remap_for_test(&self, layer: usize, slot: usize, row: usize) -> Result<(), String> {
        let bank = self
            .kv
            .as_ref()
            .or(self.k.as_ref())
            .ok_or("missing NemoChonk KV bank")?;
        bank.remap_for_test(layer, slot, row * self.plan.kv_row)
    }
}

impl crate::kvpool::KvPages for SparseBank {
    fn kv_committed(&self, slot: usize) -> usize {
        SparseBank::committed(self, slot)
    }
    fn kv_need(&self, slot: usize, end: usize) -> usize {
        SparseBank::need(self, slot, end)
    }
    fn kv_fresh(&self, end: usize) -> usize {
        self.plan.bytes_at(end)
    }
    fn kv_rows(&self, slot: usize) -> usize {
        SparseBank::rows(self, slot)
    }
    fn kv_commit(&self, slot: usize, end: usize) -> Result<usize, String> {
        SparseBank::commit(self, slot, end)
    }
    fn kv_trim(&self, slot: usize, keep: Option<usize>) -> Result<usize, String> {
        SparseBank::trim(self, slot, keep)
    }
}

impl PositionalBank for SparseBank {
    fn positional(&self, slot: usize, r: usize, kv: bool, idx: bool) -> Vec<(*mut c_void, usize)> {
        SparseBank::positional(self, slot, r, kv, idx)
    }

    fn layout_facts(&self, keys: bool) -> (usize, usize) {
        let kv_banks = match self.plan.dtype {
            KvDtype::Fp8 => 1,
            KvDtype::Bf16 => 2,
            KvDtype::Nvfp4 => 0,
        };
        let per_layer = kv_banks + keys as usize;
        (
            self.plan.layers * per_layer,
            self.plan.layers * kv_banks * self.plan.kv_row,
        )
    }

    fn is_paged(&self) -> bool {
        self.plan.paged
    }
}

pub struct StatePool {
    pub plan: StatePlan,
    pub slots: usize,
    pub max_len: usize,
    pub paged: bool,
    pub(crate) seq_len: Vec<usize>,
    /// Which GDP bank (0 or 1) and matching conv bank holds each slot's live state.
    pub(crate) live_bank: Vec<Cell<usize>>,
    pub sparse: SparseBank,
    gdp_layers: Vec<usize>,
    gdp_input: Vec<Layered>,
    gdp_output: Vec<Layered>,
    conv: Vec<Layered>,
}

impl StatePool {
    /// Build the pool a plan describes. `cfg` supplies the GDP layer positions.
    pub fn build(cfg: &NemoConfig, plan: &StatePlan) -> Result<Self, String> {
        let table = plan.specs(cfg);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let sparse = SparseBank::from_cursor(&mut cur, plan.sparse)?;
        let mut gdp_layers = Vec::new();
        let mut gdp_input = Vec::new();
        let mut gdp_output = Vec::new();
        let mut conv = Vec::new();
        for (layer, block) in cfg.blocks.iter().enumerate() {
            if block.mixer != NemoMixer::Gdp {
                continue;
            }
            let mut take = |name: &'static str, per: usize| -> Result<Layered, String> {
                let row = *cur
                    .next_root(name, Some(layer), BufBacking::Device)
                    .map_err(|e| e.to_string())?;
                Layered::from_row(&row, 1, plan.slots, per, name)
            };
            gdp_input.push(take("gdp_input", NemoConfig::GDP_STATE_BYTES)?);
            gdp_output.push(take("gdp_output", NemoConfig::GDP_STATE_BYTES)?);
            let row = *cur
                .next_root("conv", Some(layer), BufBacking::Device)
                .map_err(|e| e.to_string())?;
            conv.push(Layered::from_row(
                &row,
                2,
                plan.slots,
                NemoConfig::CONV_STATE_BYTES,
                "conv",
            )?);
            gdp_layers.push(layer);
        }
        cur.finish().map_err(|e| e.to_string())?;
        Ok(Self {
            plan: *plan,
            slots: plan.slots,
            max_len: plan.max_len,
            paged: plan.sparse.paged,
            seq_len: vec![0; plan.slots],
            live_bank: (0..plan.slots).map(|_| Cell::new(0)).collect(),
            sparse,
            gdp_layers,
            gdp_input,
            gdp_output,
            conv,
        })
    }

    /// Bytes [`StatePool::commit`] for `end` rows would map for `slot`.
    pub fn need(&self, slot: usize, end: usize) -> usize {
        self.sparse.need(slot, end)
    }

    /// Page in `slot`'s banks for rows below `end`, in every sparse layer.
    pub fn commit(&self, slot: usize, end: usize) -> Result<usize, String> {
        self.sparse.commit(slot, end)
    }

    /// Release pages past `keep` rows (`None`: all). The stream must be idle.
    pub fn trim(&self, slot: usize, keep: Option<usize>) -> Result<usize, String> {
        self.sparse.trim(slot, keep)
    }

    pub fn committed(&self, slot: usize) -> usize {
        self.sparse.committed(slot)
    }

    /// Bytes per token across the sparse layers/banks.
    pub fn per_token_bytes(&self) -> usize {
        self.sparse.per_token_bytes()
    }

    /// Rows of `slot` whose banks are mapped, capped by the smallest bank.
    pub fn rows(&self, slot: usize) -> usize {
        self.sparse.rows(slot)
    }

    /// Copy one sparse layer's KV and indexer row from `src_pos` to `dst_pos`
    /// in `slot`, preserving the encoded bytes (no requantization).
    pub(crate) fn copy_sparse_row(
        &self,
        stream: &tenyak_cuda::Stream,
        layer: usize,
        slot: usize,
        dst_pos: usize,
        src_pos: usize,
    ) -> Result<(), String> {
        let v = self.sparse_state(layer, 0);
        let slot_kv = slot
            .checked_mul(v.kv_slot_bytes)
            .ok_or("sparse row copy: slot offset overflow")?;
        let slot_idx = slot
            .checked_mul(v.index_slot_bytes)
            .ok_or("sparse row copy: index slot offset overflow")?;
        let kv_off = |pos: usize| -> Result<usize, String> {
            slot_kv
                .checked_add(pos.checked_mul(v.kv_row).ok_or("sparse row copy: kv offset overflow")?)
                .ok_or_else(|| "sparse row copy: kv offset overflow".into())
        };
        let idx_off = |pos: usize| -> Result<usize, String> {
            slot_idx
                .checked_add(pos.checked_mul(v.index_row).ok_or("sparse row copy: index offset overflow")?)
                .ok_or_else(|| "sparse row copy: index offset overflow".into())
        };
        let s_off = kv_off(src_pos)?;
        let d_off = kv_off(dst_pos)?;
        unsafe {
            if !v.kv.is_null() {
                crate::state::copy_device_to_device(
                    stream,
                    (v.kv as *mut u8).add(d_off).cast(),
                    (v.kv as *const u8).add(s_off).cast(),
                    v.kv_row,
                )?;
            } else if !v.k.is_null() && !v.v.is_null() {
                crate::state::copy_device_to_device(
                    stream,
                    (v.k as *mut u8).add(d_off).cast(),
                    (v.k as *const u8).add(s_off).cast(),
                    v.kv_row,
                )?;
                crate::state::copy_device_to_device(
                    stream,
                    (v.v as *mut u8).add(d_off).cast(),
                    (v.v as *const u8).add(s_off).cast(),
                    v.kv_row,
                )?;
            } else {
                return Err("sparse row copy: missing KV bank".into());
            }
            let si = idx_off(src_pos)?;
            let di = idx_off(dst_pos)?;
            crate::state::copy_device_to_device(
                stream,
                (v.indexer as *mut u8).add(di).cast(),
                (v.indexer as *const u8).add(si).cast(),
                v.index_row,
            )?;
        }
        Ok(())
    }

    pub fn sparse_state(&self, sparse_index: usize, slot: usize) -> SparseStateView {
        self.sparse.sparse_state(sparse_index, slot)
    }

    pub fn gdp_input(&self, gdp_index: usize, slot: usize) -> *mut c_void {
        self.gdp_input[gdp_index].at(0, slot)
    }
    pub fn gdp_output(&self, gdp_index: usize, slot: usize) -> *mut c_void {
        self.gdp_output[gdp_index].at(0, slot)
    }
    pub fn gdp_bank(&self, gdp_index: usize, slot: usize, bank: usize) -> *mut c_void {
        if bank == 0 {
            self.gdp_input(gdp_index, slot)
        } else {
            self.gdp_output(gdp_index, slot)
        }
    }
    /// Base of bank 0/1 across every slot (slot `0` of the `Layered` bank).
    pub fn gdp_base(&self, gdp_index: usize, bank: usize) -> *mut f32 {
        let p = if bank == 0 {
            self.gdp_input[gdp_index].at(0, 0)
        } else {
            self.gdp_output[gdp_index].at(0, 0)
        };
        p.cast()
    }
    pub fn conv_bank(&self, gdp_index: usize, slot: usize, bank: usize) -> *mut c_void {
        self.conv[gdp_index].at(bank, slot)
    }
    pub fn conv_base(&self, gdp_index: usize, bank: usize) -> *mut c_void {
        self.conv[gdp_index].at(bank, 0)
    }
    pub fn conv(&self, gdp_index: usize, slot: usize) -> *mut c_void {
        self.conv_bank(gdp_index, slot, self.live_bank(slot))
    }
    pub fn live_bank(&self, slot: usize) -> usize {
        self.live_bank[slot].get()
    }
    pub fn set_live_bank(&self, slot: usize, bank: usize) {
        self.live_bank[slot].set(bank & 1);
    }
    pub fn flip_live_bank(&self, slot: usize) {
        self.live_bank[slot].set(1 - self.live_bank[slot].get());
    }

    pub(crate) fn remap_for_test(&self, layer: usize, slot: usize, row: usize) -> Result<(), String> {
        self.sparse.remap_for_test(layer, slot, row)
    }

    pub(crate) fn per_slot_bytes(&self) -> (usize, usize) {
        let fixed = self.gdp_layers.len()
            * (2 * NemoConfig::GDP_STATE_BYTES + 2 * NemoConfig::CONV_STATE_BYTES);
        (fixed, self.per_token_bytes())
    }

    pub fn device_bytes(&self) -> usize {
        let gdp: usize = self
            .gdp_input
            .iter()
            .chain(self.gdp_output.iter())
            .chain(self.conv.iter())
            .map(Layered::bytes)
            .sum();
        self.sparse.device_bytes() + gdp
    }

    pub fn buffers(&self) -> Vec<(&'static str, Option<usize>, BufBacking, usize, *mut c_void)> {
        let mut v = self.sparse.buffers();
        for (i, &layer) in self.gdp_layers.iter().enumerate() {
            for (name, b) in [
                ("gdp_input", &self.gdp_input[i]),
                ("gdp_output", &self.gdp_output[i]),
                ("conv", &self.conv[i]),
            ] {
                v.push((name, Some(layer), b.backing(), b.requested_bytes(), b.base()));
            }
        }
        v
    }
}

impl crate::kvpool::KvPages for StatePool {
    fn kv_committed(&self, slot: usize) -> usize { self.committed(slot) }
    fn kv_need(&self, slot: usize, end: usize) -> usize { self.need(slot, end) }
    fn kv_fresh(&self, end: usize) -> usize { self.plan.bytes_at(end) }
    fn kv_rows(&self, slot: usize) -> usize { self.rows(slot) }
    fn kv_commit(&self, slot: usize, end: usize) -> Result<usize, String> { self.commit(slot, end) }
    fn kv_trim(&self, slot: usize, keep: Option<usize>) -> Result<usize, String> { self.trim(slot, keep) }
}

impl StatePool {
    fn reset_running(&self, slot: usize, value: i32) -> Result<(), String> {
        for bank in self
            .gdp_input
            .iter()
            .chain(self.gdp_output.iter())
            .chain(self.conv.iter())
        {
            for layer in 0..bank.layers {
                tenyak_cuda::memset(bank.at(layer, slot), value, bank.per)
                    .map_err(|e| format!("reset NemoChonk state slot {slot}: CUDA error {e}"))?;
            }
        }
        Ok(())
    }

    pub fn reset_slot(&self, slot: usize) -> Result<(), String> {
        self.reset_running(slot, if reset_poison(false) { 0xFF } else { 0 })?;
        self.sparse.reset_slot(slot)?;
        self.set_live_bank(slot, 0);
        Ok(())
    }

    pub fn reset_slot_state(&self, slot: usize) -> Result<(), String> {
        self.reset_running(slot, 0)?;
        self.set_live_bank(slot, 0);
        Ok(())
    }
}

impl crate::slots::SlotState for StatePool {
    fn claim(&mut self, slot: usize, keep: bool, _: &crate::slots::SlotCx) {
        if !keep {
            self.seq_len[slot] = 0;
            self.live_bank[slot].set(0);
        }
    }

    fn reset(&mut self, slot: usize, scope: crate::slots::ResetScope) -> Result<(), String> {
        match scope {
            crate::slots::ResetScope::All => self.reset_slot(slot),
            crate::slots::ResetScope::State => self.reset_slot_state(slot),
        }
    }

    fn free(&mut self, slot: usize) {
        self.seq_len[slot] = 0;
        self.live_bank[slot].set(0);
    }
}

impl PrefixState for StatePool {
    fn pieces_at(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        let n = self.gdp_layers.len();
        let bank = self.live_bank(slot);
        let mut v = Vec::with_capacity(2 * n);
        for layer in 0..n {
            v.push((self.gdp_bank(layer, slot, bank), NemoConfig::GDP_STATE_BYTES));
        }
        for layer in 0..n {
            v.push((self.conv_bank(layer, slot, bank), NemoConfig::CONV_STATE_BYTES));
        }
        v
    }

    fn kv_ranges(&self, slot: usize, r: usize) -> Vec<(*mut c_void, usize)> {
        self.sparse.positional(slot, r, true, false)
    }

    fn idx_ranges(&self, slot: usize, r: usize) -> Vec<(*mut c_void, usize)> {
        self.sparse.positional(slot, r, false, true)
    }

    fn kv_token_bytes(&self) -> usize {
        self.sparse.kv_token_bytes()
    }

    fn skip_recurrent_pieces(&self) -> usize {
        self.gdp_layers.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenyak_model::nemochonk::NemoBlock;

    fn cfg(sparse: usize, gdp: usize) -> NemoConfig {
        let mut blocks = Vec::new();
        let mut sub = 0usize;
        for _ in 0..gdp {
            blocks.push(NemoBlock { sublayer: sub, mixer: NemoMixer::Gdp, ffn: None });
            sub += 1;
        }
        for _ in 0..sparse {
            blocks.push(NemoBlock { sublayer: sub, mixer: NemoMixer::Sparse, ffn: None });
            sub += 1;
        }
        NemoConfig {
            hidden: 3072,
            dense: 12288,
            vocab: 262144,
            experts: 512,
            expert_topk: 10,
            expert_hidden: 4096,
            expert_latent: 768,
            index_topk: 2048,
            blocks,
            mtp_layers: 0,
            mtp_depth: 0,
            vision_layers: 0,
            max_context: 1 << 20,
        }
    }

    #[test]
    fn paged_plan_pages_each_bank_slice() {
        const G: usize = 2 << 20;
        let c = cfg(2, 3);
        let fp8 = StatePlan::with_granularity(&c, 4, 4096, true, KvDtype::Fp8, G).unwrap();
        assert_eq!(fp8.sparse.kv_row, 528);
        assert_eq!(fp8.sparse.index_row, 132);
        assert_eq!(fp8.sparse.kv_per, (4096 * 528usize).next_multiple_of(G));
        assert_eq!(fp8.sparse.index_per, (4096 * 132usize).next_multiple_of(G));
        // 4096*528 exceeds one page: two pages per slice; 2048 rows is one page.
        assert_eq!(fp8.sparse.kv_per, 2 * G);
        assert_eq!(fp8.bytes_at(2048), 2 * (G + G));
        assert_eq!(fp8.bytes_at(4096), 2 * (2 * G + G));
        // one KV and one indexer page per sparse layer even at zero rows: the
        // KV_PAD slack makes a fresh slot hold its first pages, as Qwen4/Inkling do
        assert_eq!(fp8.bytes_at(0), 2 * (G + G));
        assert_eq!(fp8.sparse.layers, 2);
        assert_eq!(fp8.snapshot_bytes(), 3 * (NemoConfig::GDP_STATE_BYTES + NemoConfig::CONV_STATE_BYTES));

        let bf = StatePlan::with_granularity(&c, 2, 4096, true, KvDtype::Bf16, G).unwrap();
        assert_eq!(bf.sparse.kv_row, 512);
        assert_eq!(bf.sparse.kv_per, (4096 * 512usize).next_multiple_of(G));
        assert_eq!(bf.banks().len(), 3);

        let dense = StatePlan::with_granularity(&c, 2, 4096, false, KvDtype::Fp8, 1).unwrap();
        assert_eq!(dense.bytes_at(4096), 0);

        let table = fp8.specs(&c);
        table.validate().unwrap();
        let rows = table.rows();
        let names: Vec<&str> = rows.iter().map(|r| r.spec.name).collect();
        assert_eq!(
            names,
            [
                "kv", "indexer", "gdp_input", "gdp_output", "conv", "gdp_input", "gdp_output",
                "conv", "gdp_input", "gdp_output", "conv"
            ]
        );
        assert_eq!(rows[0].backing, BufBacking::Reserve);
        assert_eq!(rows[0].spec.bytes, 2 * 4 * fp8.sparse.kv_per);
        assert_eq!(rows[3].backing, BufBacking::Device);

        let dense_table = dense.specs(&c);
        dense_table.validate().unwrap();
        assert_eq!(dense_table.total(BufBacking::Reserve).unwrap(), 0);
        let e = StatePlan::with_granularity(&c, 1, 4096, true, KvDtype::Fp8, 0).unwrap_err();
        assert!(e.contains("virtual memory API"), "{e}");
        let e = StatePlan::with_granularity(&c, 1, 4096, false, KvDtype::Nvfp4, 1).unwrap_err();
        assert!(e.contains("not supported"), "{e}");
    }
}
