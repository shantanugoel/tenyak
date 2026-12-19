//! Check residual reads and writes, supplying each mixer and FFN's golden update.

use std::ffi::c_void;
use std::path::Path;
use std::ptr;

use tenyak_cuda::nemochonk::{self, ResidualRead, ResidualWrite};
use tenyak_cuda::testutil::{download, to_bf16};
use tenyak_cuda::{DeviceBuf, Stream};
use tenyak_model::nemochonk::{NemoConfig, NemoFfn};
use tenyak_model::ModelStore;

use crate::golden::Golden;

use super::nemo_gdp::relative_l2;

struct ReadNames {
    logit: String,
    weight: String,
    mix: String,
    normed: String,
}

struct ResidualCheck<'a> {
    stream: Stream,
    store: &'a ModelStore,
    golden: &'a Golden,
    streams: DeviceBuf,
    output: [DeviceBuf; 2],
    mix: [DeviceBuf; 2],
    update: DeviceBuf,
    extra: DeviceBuf,
    hidden: usize,
    rows: usize,
    worst_read: f64,
    worst_mix: f64,
    worst_write: f64,
}

impl<'a> ResidualCheck<'a> {
    fn new(store: &'a ModelStore, golden: &'a Golden, hidden: usize, embedding: &str) -> Self {
        let embed = to_bf16(&golden.f32s(embedding).unwrap());
        let rows = embed.len() / hidden;
        let streams = DeviceBuf::new(embed.len() * NemoConfig::STREAMS * 2).unwrap();
        let states: Vec<_> = embed
            .chunks_exact(hidden)
            .flat_map(|row| {
                std::iter::repeat_n(row, NemoConfig::STREAMS)
                    .flatten()
                    .copied()
            })
            .collect();
        streams.copy_from_host(&states).unwrap();
        let alloc = |width| DeviceBuf::new(embed.len() * width).unwrap();
        Self {
            stream: Stream::new().unwrap(),
            store,
            golden,
            streams,
            output: [alloc(2), alloc(2)],
            mix: [alloc(4), alloc(4)],
            update: alloc(2),
            extra: alloc(2),
            hidden,
            rows,
            worst_read: 0.0,
            worst_mix: 0.0,
            worst_write: 0.0,
        }
    }

    fn weight(&self, name: &str) -> *mut c_void {
        self.store
            .device_ptr(self.store.require(name).unwrap().id)
            .unwrap()
    }

    fn read(&self, index: usize, r: &ReadNames) -> ResidualRead {
        ResidualRead {
            logit: self.weight(&r.logit),
            weight: self.weight(&r.weight),
            output: self.output[index].as_ptr(),
            mix_capture: self.mix[index].as_ptr().cast(),
        }
    }

    fn write(&self, connection: &str, update: &str, extra: Option<&str>) -> ResidualWrite {
        let upload = |buffer: &DeviceBuf, name| {
            buffer
                .copy_from_host(&to_bf16(&self.golden.f32s(name).unwrap()))
                .unwrap();
            buffer.as_ptr()
        };
        ResidualWrite {
            logit: self.weight(&format!("{connection}.writer.write_logit")),
            retention_logit: self.weight(&format!("{connection}.writer.discount.retention_logit")),
            update: upload(&self.update, update),
            extra: extra.map_or(ptr::null_mut(), |name| upload(&self.extra, name)),
        }
    }

    fn launch(&self, write: Option<ResidualWrite>, first: &ReadNames, second: Option<&ReadNames>) {
        nemochonk::residual(
            &self.stream,
            self.streams.as_ptr(),
            write,
            self.read(0, first),
            second.map(|r| self.read(1, r)),
            self.rows,
            self.hidden,
        )
        .unwrap();
        self.stream.sync().unwrap();
    }

    fn check(
        &mut self,
        write: Option<ResidualWrite>,
        written: Option<&str>,
        first: &ReadNames,
        second: Option<&ReadNames>,
    ) {
        self.launch(write, first, second);
        for (index, r) in std::iter::once(first).chain(second).enumerate() {
            let count = self.rows * self.hidden;
            let mut mix = vec![0.0; count];
            self.mix[index].copy_to_host(&mut mix).unwrap();
            self.worst_mix = self.worst_mix.max(compare(self.golden, &r.mix, &mix));
            self.worst_read = self.worst_read.max(compare(
                self.golden,
                &r.normed,
                &download(&self.output[index], count),
            ));
        }
        if let Some(name) = written {
            self.worst_write = self.worst_write.max(compare(
                self.golden,
                name,
                &download(&self.streams, self.rows * self.hidden * NemoConfig::STREAMS),
            ));
        }
    }
}

fn compare(golden: &Golden, name: &str, got: &[f32]) -> f64 {
    let want = golden.f32s(name).unwrap();
    let error = relative_l2(got, &want);
    assert!(error.is_finite(), "{name}: non-finite comparison");
    let exact = got
        .iter()
        .zip(&want)
        .filter(|(a, b)| a.to_bits() == b.to_bits())
        .count();
    println!(
        "{name}: rel L2 {error:.3e}, exact bits {exact}/{}",
        got.len()
    );
    error
}

fn entry(cfg: &NemoConfig, block: usize) -> (ReadNames, Option<ReadNames>) {
    let Some(spec) = cfg.blocks.get(block) else {
        return (
            ReadNames {
                logit: "wide_residual_readout.read_logit".into(),
                weight: "norm.weight".into(),
                mix: "final_mix".into(),
                normed: "final_hidden".into(),
            },
            None,
        );
    };
    let layer = spec.sublayer;
    let mixer = ReadNames {
        logit: format!("layers.{layer}.attention_connection.reader.read_logit"),
        weight: format!("layers.{layer}.attention_norm.weight"),
        mix: format!("block.{block}.entry.mixer_mix"),
        normed: format!("block.{block}.entry.mixer_normed"),
    };
    let shortcut = (spec.ffn == Some(NemoFfn::Moe)).then(|| ReadNames {
        logit: format!("layers.{layer}.shortcut_moe_reader.read_logit"),
        weight: format!("layers.{layer}.shortcut_moe_pre_norm.weight"),
        mix: format!("block.{block}.entry.shortcut_mix"),
        normed: format!("block.{block}.entry.shortcut_normed"),
    });
    (mixer, shortcut)
}

pub(super) fn run(cfg: &NemoConfig, store: &ModelStore, dir: &Path) {
    let forward = Golden::open(&dir.join("forward.safetensors")).unwrap();
    let decode = Golden::open(&dir.join("decode.safetensors")).unwrap();
    // The residual starts from a fresh embedding after prefill and on every decode step.
    check_step(cfg, store, &forward, "", "prefill");
    for step in 0..16 {
        check_step(
            cfg,
            store,
            &decode,
            &format!("step.{step}."),
            &format!("decode {step}"),
        );
    }
}

// Prefix the per-token capture names, while the checkpoint parameters stay shared.
fn check_step(cfg: &NemoConfig, store: &ModelStore, golden: &Golden, prefix: &str, label: &str) {
    let name = |key: &str| format!("{prefix}{key}");
    let prefix_read = |mut r: ReadNames| {
        r.mix = name(&r.mix);
        r.normed = name(&r.normed);
        r
    };
    let entry = |block| {
        let (first, second) = entry(cfg, block);
        (prefix_read(first), second.map(prefix_read))
    };
    let mut check = ResidualCheck::new(store, golden, cfg.hidden, &name("embedding"));
    let (first, second) = entry(0);
    check.check(None, None, &first, second.as_ref());
    let mut negative: f64 = 0.0;
    for (block, spec) in cfg.blocks.iter().enumerate() {
        let sublayer = spec.sublayer;
        let (next, next_shortcut) = entry(block + 1);
        let attn_write = check.write(
            &format!("layers.{sublayer}.attention_connection"),
            &name(&format!("block.{block}.mixer_out")),
            None,
        );
        let after_mixer = name(&format!("block.{block}.streams_after_mixer"));
        let Some(ffn) = spec.ffn else {
            check.check(
                Some(attn_write),
                Some(&after_mixer),
                &next,
                next_shortcut.as_ref(),
            );
            continue;
        };
        let (ffn_layer, main, extra) = match ffn {
            NemoFfn::Dense(layer) => (layer, "mlp_output", None),
            NemoFfn::Moe => (
                sublayer,
                "shared_output",
                Some(name(&format!("block.{block}.routed_output"))),
            ),
        };
        let ffn_read = ReadNames {
            logit: format!("layers.{ffn_layer}.ffn_connection.reader.read_logit"),
            weight: format!("layers.{ffn_layer}.ffn_norm.weight"),
            mix: name(&format!("block.{block}.ffn_mix")),
            normed: name(&format!("block.{block}.ffn_input")),
        };
        check.check(Some(attn_write), Some(&after_mixer), &ffn_read, None);
        if let Some(shortcut) = entry(block).1 {
            check.launch(None, &shortcut, None);
            let got = download(&check.output[0], check.rows * cfg.hidden);
            let want = golden.f32s(&shortcut.normed).unwrap();
            negative = negative.max(relative_l2(&got, &want));
        }
        let ffn_write = check.write(
            &format!("layers.{ffn_layer}.ffn_connection"),
            &name(&format!("block.{block}.{main}")),
            extra.as_deref(),
        );
        check.check(
            Some(ffn_write),
            Some(&name(&format!("block.{block}.streams_after_ffn"))),
            &next,
            next_shortcut.as_ref(),
        );
    }
    // Each read/write output is rounded to BF16 once, whose relative half-ulp is
    // at most 2^-8 = 3.9e-3; 4e-3 bounds one rounding.
    let bound = 4e-3;
    let ok = check.worst_mix <= bound
        && check.worst_read <= bound
        && check.worst_write <= bound
        && negative.is_finite()
        && negative > bound;
    println!("NemoChonk residual {label}: {} (max rel L2 mix {:.3e}, norm {:.3e}, write {:.3e}; shortcut after mixer control {:.3e})",
        if ok { "PASS" } else { "FAIL" }, check.worst_mix, check.worst_read, check.worst_write, negative);
    assert!(ok, "residual {label} outside {bound:.1e} relative L2");
}
