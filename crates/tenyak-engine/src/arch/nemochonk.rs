//! NemoChonk state geometry. A sparse layer owns its KV and indexer banks.

use tenyak_cuda::bufspec::{BufBacking, BufRow, BufTable};
use tenyak_model::nemochonk::{NemoConfig, NemoMixer};

use crate::KvDtype;

pub mod bench;
pub(crate) mod ffn;
pub(crate) mod gdp;
pub(crate) mod head;
pub(crate) mod moe;

pub(crate) const FORWARD_PENDING: &str = "NemoChonk forward pass is not implemented yet";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatePlan {
    pub max_len: usize,
    pub sparse_layers: usize,
    pub dtype: KvDtype,
    pub granularity: usize,
}

impl StatePlan {
    fn sparse_banks(&self) -> impl Iterator<Item = (&'static str, usize)> {
        let kv = NemoConfig::kv_row_bytes(self.dtype);
        [
            ("kv", if self.dtype == KvDtype::Fp8 { kv } else { 0 }),
            (
                "k",
                if self.dtype == KvDtype::Bf16 {
                    kv / 2
                } else {
                    0
                },
            ),
            (
                "v",
                if self.dtype == KvDtype::Bf16 {
                    kv / 2
                } else {
                    0
                },
            ),
            ("indexer", NemoConfig::INDEX_ROW_BYTES),
        ]
        .into_iter()
        .filter(|&(_, row)| row > 0)
    }

    fn bank_bytes(&self, row: usize, end: usize) -> usize {
        (row * end.min(self.max_len)).next_multiple_of(self.granularity)
    }

    pub fn bytes_at(&self, end: usize) -> usize {
        self.sparse_banks()
            .map(|(_, row)| self.bank_bytes(row, end))
            .sum::<usize>()
            * self.sparse_layers
    }

    pub fn specs(&self, cfg: &NemoConfig, slots: usize, paged: bool) -> BufTable {
        let mut table = BufTable::new("nemochonk state");
        for (layer, block) in cfg.blocks.iter().enumerate() {
            match block.mixer {
                NemoMixer::Gdp => {
                    for (name, bytes) in [
                        ("gdp_input", NemoConfig::GDP_STATE_BYTES),
                        ("gdp_output", NemoConfig::GDP_STATE_BYTES),
                        ("conv", NemoConfig::CONV_STATE_BYTES),
                    ] {
                        table.push(BufRow::device_at(name, layer, bytes * slots));
                    }
                }
                NemoMixer::Sparse => {
                    let backing = if paged {
                        BufBacking::Reserve
                    } else {
                        BufBacking::Device
                    };
                    for (name, row) in self.sparse_banks() {
                        table.push(BufRow::root_at(
                            name,
                            backing,
                            layer,
                            self.bank_bytes(row, self.max_len) * slots,
                        ));
                    }
                }
            }
        }
        table
    }
}
