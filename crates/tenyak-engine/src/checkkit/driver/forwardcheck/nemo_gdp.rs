//! Teacher-forced GDP mixer check against each served tiny block.

use std::hash::{DefaultHasher, Hasher};
use std::path::{Path, PathBuf};

use tenyak_cuda::testutil::{download, to_bf16};
use tenyak_cuda::{bf16_to_f32, DeviceBuf, Lt, Stream};
use tenyak_model::nemochonk::{NemoConfig as C, NemoMixer};
use tenyak_model::store::{StoreOptions, StorePolicy};
use tenyak_model::{ModelConfig, ModelStore};

use crate::arch::nemochonk::gdp::{
    GdpBanks, GdpCapture, GdpDecodeBanks, GdpPrefillWorkspace, GdpWeights, GdpWorkspace,
};
use crate::golden::Golden;

const HEADS: usize = C::GDP_HEADS;
const UPDATES: usize = C::GDP_UPDATES;

fn alloc(bytes: usize) -> DeviceBuf {
    DeviceBuf::new(bytes).expect("alloc")
}

fn download_f32(buf: &DeviceBuf, size: usize) -> Vec<f32> {
    let mut result = vec![0.0; size];
    buf.copy_to_host(&mut result).expect("download fp32");
    result
}

pub(super) fn relative_l2(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut error, mut norm) = (0.0, 0.0);
    for (&a, &b) in got.iter().zip(want) {
        error += (f64::from(a) - f64::from(b)).powi(2);
        norm += f64::from(b).powi(2);
    }
    if norm == 0.0 {
        error.sqrt()
    } else {
        (error / norm).sqrt()
    }
}

#[derive(Default)]
struct GdpError {
    mixer: f64,
    state: f64,
    conv: f64,
    g: f64,
    beta: f64,
    digest: DefaultHasher,
}

impl GdpError {
    fn check(&mut self, name: &str, got: &[f32], want: &[f32]) {
        for &v in got {
            self.digest.write_u32(v.to_bits());
        }
        let value = relative_l2(got, want);
        assert!(value.is_finite(), "{name}: non-finite comparison");
        let max = match name {
            "mixer_out" => &mut self.mixer,
            "gdp_state" => &mut self.state,
            "gdp_conv_state" => &mut self.conv,
            "gdp_g" => &mut self.g,
            "gdp_beta" => &mut self.beta,
            _ => unreachable!("unknown GDP capture {name}"),
        };
        *max = max.max(value);
    }

    fn report(&self, name: &str) -> bool {
        let mut pass = true;
        // BF16 has a relative half-ulp of at most 2^-8 = 3.9e-3.  mixer_out is an
        // fp32 accumulation rounded once to bf16, on top of bf16-rounded inputs:
        // ~1.5 half-ulps -> 6e-3.  gdp_state carries those bf16 inputs and
        // decay through the fp32 recurrence: ~1.25 half-ulps -> 5e-3.  conv_state
        // stores the last three raw inputs as bf16, one rounding -> 4e-3.  g is
        // -exp(A_log)*softplus(decay+dt_bias) from bf16 parameters, one rounding ->
        // 4e-3.  beta is sigmoid of a bf16 logit, Lipschitz 1/4, so
        // (2^-8)/4 = 0.98e-3 -> 1e-3.
        for (quantity, got, bound) in [
            ("mixer_out", self.mixer, 6e-3),
            ("gdp_state", self.state, 5e-3),
            ("gdp_conv_state", self.conv, 4e-3),
            ("gdp_g", self.g, 4e-3),
            ("gdp_beta", self.beta, 1e-3),
        ] {
            pass &= got <= bound;
            println!(
                "{name} {quantity:14} max rel L2 {got:.3e} <= {bound:.1e} {}",
                if got <= bound { "PASS" } else { "FAIL" }
            );
        }
        println!("{name} capture digest {:016x}", self.digest.finish());
        pass
    }
}

pub(in crate::checkkit::driver) fn run(
    cfg: &ModelConfig,
    model_dir: &Path,
    golden_dir: &Path,
    _fp32: Option<PathBuf>,
    _inject: PathBuf,
) {
    let tenyak_model::config::ArchConfig::NemoChonk(cfg_nemo) = &cfg.arch else {
        unreachable!("NemoChonk forwardcheck driver");
    };
    let options = StoreOptions { include_mtp: false };
    let store =
        ModelStore::open_with_policy(model_dir, StorePolicy::from_config(cfg, false), options)
            .expect("open checkpoint");
    if golden_dir.join("text600.safetensors").is_file() {
        let ffn_ok = super::nemo_ffn::run_real(cfg_nemo, &store, golden_dir);
        let sparse_ok = super::nemo_sparse::run_real(cfg_nemo, &store, golden_dir);
        real(cfg_nemo, &store, golden_dir);
        drop(store);
        let trunk_ok = super::nemo_trunk::real(cfg_nemo, model_dir, golden_dir);
        if !(ffn_ok && sparse_ok && trunk_ok) {
            std::process::exit(1);
        }
        return;
    }
    super::nemo_residual::run(cfg_nemo, &store, golden_dir);
    let tiny_ffn_ok = super::nemo_ffn::run_tiny(cfg_nemo, &store, golden_dir);
    let tiny_sparse_ok = super::nemo_sparse::run_tiny(cfg_nemo, &store, golden_dir);
    if Path::new(golden_dir).join("mtp.safetensors").is_file() {
        let tiny_mtp_ok = super::nemo_mtp::run(cfg_nemo, model_dir, golden_dir);
        if !tiny_mtp_ok {
            std::process::exit(1);
        }
    }
    let forward =
        Golden::open(&golden_dir.join("forward.safetensors")).expect("served forward goldens");
    let decode =
        Golden::open(&golden_dir.join("decode.safetensors")).expect("served decode goldens");
    let rows = forward.shape("input_ids").unwrap()[0];
    let hidden = cfg_nemo.hidden;
    let stream = Stream::new().unwrap();
    let workspace = GdpWorkspace::new(rows).unwrap();
    let prefill = GdpPrefillWorkspace::new(rows).unwrap();
    let lt = Lt::new(32).unwrap();
    let slots = alloc(4 * size_of::<i32>());
    let input = alloc(rows * hidden * 2);
    let output = alloc(rows * hidden * 2);
    let g = alloc(rows * HEADS * size_of::<f32>());
    let beta = alloc(rows * HEADS * UPDATES * size_of::<f32>());
    let conv = alloc(4 * C::CONV_STATE_BYTES);
    let mut state = [alloc(4 * C::GDP_STATE_BYTES), alloc(4 * C::GDP_STATE_BYTES)];
    let mut ok = true;
    for (layer, block) in cfg_nemo
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, b)| b.mixer == NemoMixer::Gdp)
    {
        conv.zero().unwrap();
        for bank in &state {
            bank.zero().unwrap();
        }
        slots.copy_from_host(&[0i32]).unwrap();
        let weights = GdpWeights::resolve(&store, block.sublayer).unwrap();
        let mut tokenwise_error = GdpError::default();
        let mut decode_error = GdpError::default();
        let steps = decode
            .names()
            .iter()
            .filter(|name| name.ends_with(".input_token"))
            .count();
        assert_eq!(steps, 16);
        let mut tokenwise = Vec::new();
        for step in 0..=steps {
            let (golden, prefix, checks) = if step == 0 {
                (&forward, format!("block.{layer}"), &mut tokenwise_error)
            } else {
                (
                    &decode,
                    format!("step.{}.block.{layer}", step - 1),
                    &mut decode_error,
                )
            };
            let wants = |name: &str| golden.f32s(&format!("{prefix}.{name}")).unwrap();
            let x = wants("entry.mixer_normed");
            input.copy_from_host(&to_bf16(&x)).unwrap();
            let count = x.len() / hidden;
            let mut got_g = Vec::with_capacity(count * HEADS);
            let mut got_beta = Vec::with_capacity(count * HEADS * UPDATES);
            let one_group = alloc(2 * 4);
            one_group.copy_from_host(&[0i32, 1]).unwrap();
            let one_bank = alloc(4);
            one_bank.copy_from_host(&[0i32]).unwrap();
            for row in 0..count {
                workspace
                    .decode(
                        &stream,
                        &weights,
                        GdpDecodeBanks {
                            conv: [conv.as_ptr(), conv.as_ptr()],
                            state: [state[0].as_ptr().cast(), state[1].as_ptr().cast()],
                        },
                        slots.as_ptr().cast(),
                        one_bank.as_ptr().cast(),
                        one_group.as_ptr().cast(),
                        1,
                        input.as_ptr().wrapping_byte_add(row * hidden * 2),
                        output.as_ptr().wrapping_byte_add(row * hidden * 2),
                        1,
                        hidden,
                        Some(GdpCapture { g: &g, beta: &beta }),
                    )
                    .unwrap();
                stream.sync().unwrap();
                state.swap(0, 1);
                got_g.extend(download_f32(&g, HEADS));
                got_beta.extend(download_f32(&beta, HEADS * UPDATES));
            }
            let result = download(&output, count * hidden);
            checks.check("mixer_out", &result, &wants("mixer_out"));
            if step == 0 {
                tokenwise = result;
            }
            checks.check(
                "gdp_state",
                &download_f32(&state[0], C::GDP_STATE_BYTES / 4),
                &wants("gdp_state"),
            );
            checks.check(
                "gdp_conv_state",
                &download(&conv, C::CONV_STATE_BYTES / 2),
                &wants("gdp_conv_state"),
            );
            checks.check("gdp_g", &got_g, &wants("gdp_g"));
            checks.check("gdp_beta", &got_beta, &wants("gdp_beta"));
        }
        ok &= tokenwise_error.report(&format!("block {layer} tokenwise prompt"));
        ok &= decode_error.report(&format!("block {layer} 16 decode steps"));
        let prefix = format!("block.{layer}");
        let wants = |name: &str| forward.f32s(&format!("{prefix}.{name}")).unwrap();
        let prompt = to_bf16(&wants("entry.mixer_normed"));
        input.copy_from_host(&prompt).unwrap();
        let mut outputs = Vec::new();
        for (tag, chunk_sizes) in [
            ("whole prefill", [rows, 0, 0, 0]),
            ("split prefill", [1, 2, 33, rows - 36]),
        ] {
            conv.zero().unwrap();
            for bank in &state {
                bank.zero().unwrap();
            }
            let mut offset = 0;
            let mut got_g = Vec::new();
            let mut got_beta = Vec::new();
            for count in chunk_sizes.into_iter().filter(|&n| n != 0) {
                workspace
                    .prefill(
                        &stream,
                        &lt,
                        &weights,
                        &prefill,
                        GdpBanks {
                            conv_in: conv.as_ptr(),
                            conv_out: conv.as_ptr(),
                            input: state[0].as_ptr().cast(),
                            output: state[1].as_ptr().cast(),
                        },
                        input.as_ptr().wrapping_byte_add(offset * hidden * 2),
                        output.as_ptr().wrapping_byte_add(offset * hidden * 2),
                        count,
                        hidden,
                        Some(GdpCapture { g: &g, beta: &beta }),
                    )
                    .unwrap();
                stream.sync().unwrap();
                state.swap(0, 1);
                offset += count;
                got_g.extend(download_f32(&g, count * HEADS));
                got_beta.extend(download_f32(&beta, count * HEADS * UPDATES));
            }
            let mut error = GdpError::default();
            let result = download(&output, rows * hidden);
            error.check("mixer_out", &result, &wants("mixer_out"));
            error.check(
                "gdp_state",
                &download_f32(&state[0], C::GDP_STATE_BYTES / 4),
                &wants("gdp_state"),
            );
            error.check(
                "gdp_conv_state",
                &download(&conv, C::CONV_STATE_BYTES / 2),
                &wants("gdp_conv_state"),
            );
            error.check("gdp_g", &got_g, &wants("gdp_g"));
            error.check("gdp_beta", &got_beta, &wants("gdp_beta"));
            ok &= error.report(&format!("block {layer} {tag}"));
            outputs.push(result);
        }
        let split_error = relative_l2(&outputs[0], &outputs[1]);
        println!("block {layer} whole vs split prefill mixer_out rel L2 {split_error:.3e}");
        let sequential_error = relative_l2(&outputs[0], &tokenwise);
        println!("block {layer} whole vs tokenwise prompt mixer_out rel L2 {sequential_error:.3e}");
        // Both prefill partitions round the same bf16 mixer output once; 6e-3 is
        // the same ~1.5 half-ulp bound as mixer_out above.
        ok &= split_error <= 6e-3 && sequential_error <= 6e-3;

        // The target is slot 0, with live state from prefill. The neighbours
        // have different inputs and occupy a permuted order of slot IDs.
        let mut saved_history = vec![0u16; C::CONV_STATE_BYTES / 2];
        conv.copy_to_host(&mut saved_history).unwrap();
        let target = to_bf16(
            &decode
                .f32s(&format!("step.0.block.{layer}.entry.mixer_normed"))
                .unwrap(),
        );
        input.copy_from_host(&target).unwrap();
        let one_group = alloc(2 * 4);
        one_group.copy_from_host(&[0i32, 1]).unwrap();
        let one_bank = alloc(4);
        one_bank.copy_from_host(&[0i32]).unwrap();
        workspace
            .decode(
                &stream,
                &weights,
                GdpDecodeBanks {
                    conv: [conv.as_ptr(), conv.as_ptr()],
                    state: [state[0].as_ptr().cast(), state[1].as_ptr().cast()],
                },
                slots.as_ptr().cast(),
                one_bank.as_ptr().cast(),
                one_group.as_ptr().cast(),
                1,
                input.as_ptr(),
                output.as_ptr(),
                1,
                hidden,
                None,
            )
            .unwrap();
        stream.sync().unwrap();
        let solo = download(&output, hidden);
        let saved_result = download_f32(&state[1], C::GDP_STATE_BYTES / 4);
        let solo_conv = download(&conv, C::CONV_STATE_BYTES / 2);
        conv.copy_from_host(&saved_history).unwrap();
        let mut batch = prompt[..4 * hidden].to_vec();
        batch[2 * hidden..3 * hidden].copy_from_slice(&target);
        slots.copy_from_host(&[2i32, 3, 0, 1]).unwrap();
        input.copy_from_host(&batch).unwrap();
        let four_groups = alloc(5 * 4);
        four_groups.copy_from_host(&[0i32, 1, 2, 3, 4]).unwrap();
        let four_banks = alloc(4 * 4);
        four_banks.copy_from_host(&[0i32, 0, 0, 0]).unwrap();
        workspace
            .decode(
                &stream,
                &weights,
                GdpDecodeBanks {
                    conv: [conv.as_ptr(), conv.as_ptr()],
                    state: [state[0].as_ptr().cast(), state[1].as_ptr().cast()],
                },
                slots.as_ptr().cast(),
                four_banks.as_ptr().cast(),
                four_groups.as_ptr().cast(),
                4,
                input.as_ptr(),
                output.as_ptr(),
                4,
                hidden,
                None,
            )
            .unwrap();
        stream.sync().unwrap();
        let batch_result = download(&output, 4 * hidden);
        let exact = solo
            .iter()
            .map(|v| v.to_bits())
            .eq(batch_result[2 * hidden..3 * hidden]
                .iter()
                .map(|v| v.to_bits()))
            && saved_result.iter().map(|v| v.to_bits()).eq(download_f32(
                &state[1],
                C::GDP_STATE_BYTES / 4,
            )
            .iter()
            .map(|v| v.to_bits()))
            && solo_conv
                .iter()
                .map(|v| v.to_bits())
                .eq(download(&conv, C::CONV_STATE_BYTES / 2)
                    .iter()
                    .map(|v| v.to_bits()));
        ok &= exact;
        println!(
            "block {layer} solo vs 4-slot decode mixer_out, state and history bit-exact: {exact}"
        );

        conv.zero().unwrap();
        state[0].zero().unwrap();
        slots.copy_from_host(&[0i32]).unwrap();
        input.copy_from_host(&target).unwrap();
        workspace
            .decode(
                &stream,
                &weights,
                GdpDecodeBanks {
                    conv: [conv.as_ptr(), conv.as_ptr()],
                    state: [state[0].as_ptr().cast(), state[1].as_ptr().cast()],
                },
                slots.as_ptr().cast(),
                one_bank.as_ptr().cast(),
                one_group.as_ptr().cast(),
                1,
                input.as_ptr(),
                output.as_ptr(),
                1,
                hidden,
                None,
            )
            .unwrap();
        stream.sync().unwrap();
        let negative = relative_l2(&download(&output, hidden), &solo);
        ok &= negative.is_finite() && negative > 6e-3;
        println!("block {layer} reset history negative control mixer_out rel L2 {negative:.3e}");
    }
    ok &= tiny_ffn_ok && tiny_sparse_ok;
    drop(store);
    let trunk_ok = super::nemo_trunk::tiny(cfg_nemo, model_dir, golden_dir);
    println!(
        "NemoChonk GDP forwardcheck: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    if !ok || !trunk_ok {
        std::process::exit(1);
    }
}

fn real(cfg: &C, store: &ModelStore, captures: &Path) {
    let data =
        Golden::open(&captures.join("text600.safetensors")).expect("Mistral text600 capture");
    let rows = data.shape("call0.block0.mixer.in.1").unwrap()[0];
    assert_eq!(rows, 600);
    let hidden = cfg.hidden;
    let stream = Stream::new().unwrap();
    let lt = Lt::new(32).unwrap();
    let workspace = GdpWorkspace::new(rows).unwrap();
    let prefill = GdpPrefillWorkspace::new(rows).unwrap();
    let input = alloc(rows * hidden * 2);
    let output = alloc(rows * hidden * 2);
    let conv = alloc(C::CONV_STATE_BYTES);
    let mut state = [alloc(C::GDP_STATE_BYTES), alloc(C::GDP_STATE_BYTES)];
    let slot = alloc(size_of::<i32>());
    slot.zero().unwrap();
    let mut worst: f64 = 0.0;
    let mut worst_decode: f64 = 0.0;
    for (layer, block) in cfg
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, b)| b.mixer == NemoMixer::Gdp)
    {
        let read = |call, kind, rows| {
            let name = format!("call{call}.block{layer}.mixer.{kind}");
            let raw = data.raw(&name).unwrap();
            assert_eq!(raw.len(), 2 * rows * hidden, "{name}: expected BF16");
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect::<Vec<_>>()
        };
        conv.zero().unwrap();
        state[0].zero().unwrap();
        input.copy_from_host(&read(0, "in.1", rows)).unwrap();
        let weights = GdpWeights::resolve(store, block.sublayer).unwrap();
        workspace
            .prefill(
                &stream,
                &lt,
                &weights,
                &prefill,
                GdpBanks {
                    conv_in: conv.as_ptr(),
                    conv_out: conv.as_ptr(),
                    input: state[0].as_ptr().cast(),
                    output: state[1].as_ptr().cast(),
                },
                input.as_ptr(),
                output.as_ptr(),
                rows,
                hidden,
                None,
            )
            .unwrap();
        stream.sync().unwrap();
        let want: Vec<_> = read(0, "out", rows).into_iter().map(bf16_to_f32).collect();
        let error = relative_l2(&download(&output, rows * hidden), &want);
        assert!(error.is_finite());
        worst = worst.max(error);
        state.swap(0, 1);
        let mut decode_error: f64 = 0.0;
        let real_group = alloc(2 * 4);
        real_group.copy_from_host(&[0i32, 1]).unwrap();
        let real_bank = alloc(4);
        real_bank.copy_from_host(&[0i32]).unwrap();
        for call in 1..8 {
            input.copy_from_host(&read(call, "in.1", 1)).unwrap();
            workspace
                .decode(
                    &stream,
                    &weights,
                    GdpDecodeBanks {
                        conv: [conv.as_ptr(), conv.as_ptr()],
                        state: [state[0].as_ptr().cast(), state[1].as_ptr().cast()],
                    },
                    slot.as_ptr().cast(),
                    real_bank.as_ptr().cast(),
                    real_group.as_ptr().cast(),
                    1,
                    input.as_ptr(),
                    output.as_ptr(),
                    1,
                    hidden,
                    None,
                )
                .unwrap();
            stream.sync().unwrap();
            state.swap(0, 1);
            let want: Vec<_> = read(call, "out", 1).into_iter().map(bf16_to_f32).collect();
            let error = relative_l2(&download(&output, hidden), &want);
            assert!(error.is_finite());
            decode_error = decode_error.max(error);
        }
        worst_decode = worst_decode.max(decode_error);
        println!("text600 GDP block {layer:2}: prefill mixer_out rel L2 {error:.3e}, decode max rel L2 {decode_error:.3e}");
    }
    // Prefill compares our bf16-rounded projection/norm/inverse against the fork's:
    // two bf16 roundings (2 * 2^-8 = 7.8e-3) plus fp32 accumulation and
    // normalization slack (2.2e-3) -> 1e-2.  Decode continues from
    // our own fp32 state, which carries the prefill's input rounding into every
    // step: half a half-ulp more (2e-3) -> 1.2e-2.
    let ok = worst <= 1e-2 && worst_decode <= 1.2e-2;
    println!(
        "NemoChonk GDP text600 forwardcheck: {} (worst mixer_out rel L2 prefill {worst:.3e} <= 1.0e-2, decode {worst_decode:.3e} <= 1.2e-2)",
        if ok { "PASS" } else { "FAIL" }
    );
    if !ok {
        std::process::exit(1);
    }
}
