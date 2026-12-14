//! Validates every elementwise / reduction kernel in `kernels/tenyak_ops.cu`
//! against a straightforward fp32 CPU reference.
//!
//! Run with: ./target/release/opstest

use std::os::raw::c_void;

use tenyak_cuda::{bf16_to_f32, f32_to_bf16, ops, DeviceBuf, Stream};

/// Deterministic uniform-ish values in [-1, 1) from splitmix64.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.unit()).collect()
    }
}

fn to_bf16(v: &[f32]) -> Vec<u16> {
    v.iter().map(|x| f32_to_bf16(*x)).collect()
}

/// Round-trip through bf16 so the CPU reference sees exactly the values the GPU
/// sees as inputs.
fn round_bf16(v: &[f32]) -> Vec<f32> {
    v.iter().map(|x| bf16_to_f32(f32_to_bf16(*x))).collect()
}

/// Scalar [`round_bf16`], for references that round an intermediate the way
/// upstream's bf16 tensors do.
fn rb(v: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(v))
}

fn upload(v: &[f32]) -> DeviceBuf {
    let bits = to_bf16(v);
    let buf = DeviceBuf::new(bits.len() * 2).expect("alloc");
    buf.copy_from_host(&bits).expect("h2d");
    buf
}

fn download(buf: &DeviceBuf, n: usize) -> Vec<f32> {
    let mut bits = vec![0u16; n];
    buf.copy_to_host(&mut bits).expect("d2h");
    bits.into_iter().map(bf16_to_f32).collect()
}

fn download_i32(buf: &DeviceBuf, n: usize) -> Vec<i32> {
    let mut v = vec![0i32; n];
    buf.copy_to_host(&mut v).expect("d2h");
    v
}

struct Report {
    name: &'static str,
    max_abs: f32,
    scale: f32,
}

impl Report {
    fn ok(&self) -> bool {
        // bf16 keeps 8 significand bits: one rounding is ~2^-9 relative. Allow a
        // few roundings of slack on top of the reference's own magnitude.
        self.max_abs <= 0.02 * self.scale.max(1.0)
    }
}

fn compare(name: &'static str, got: &[f32], want: &[f32]) -> Report {
    assert_eq!(got.len(), want.len(), "{name}: length mismatch");
    let mut max_abs = 0f32;
    let mut scale = 0f32;
    for (g, w) in got.iter().zip(want) {
        max_abs = max_abs.max((g - w).abs());
        scale = scale.max(w.abs());
    }
    let r = Report {
        name,
        max_abs,
        scale,
    };
    println!(
        "{:<28} max_abs_err {:>10.3e}  max|ref| {:>10.3e}  {}",
        name,
        r.max_abs,
        r.scale,
        if r.ok() { "ok" } else { "FAIL" }
    );
    r
}

fn rmsnorm_ref(x: &[f32], w: &[f32], rows: usize, dim: usize, eps: f32, add_one: bool) -> Vec<f32> {
    let mut out = vec![0f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let mean = xr.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let inv = 1.0 / (mean + eps).sqrt();
        for i in 0..dim {
            let wv = if add_one { 1.0 + w[i] } else { w[i] };
            out[r * dim + i] = xr[i] * inv * wv;
        }
    }
    out
}

fn rmsnorm_grouped_ref(
    x: &[f32],
    w: &[f32],
    rows: usize,
    dim: usize,
    group: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0f32; rows * dim];
    for r in 0..rows {
        for g in 0..dim / group {
            let base = r * dim + g * group;
            let mean = x[base..base + group].iter().map(|v| v * v).sum::<f32>() / group as f32;
            let inv = 1.0 / (mean + eps).sqrt();
            for i in 0..group {
                out[base + i] = x[base + i] * inv * (1.0 + w[g * group + i]);
            }
        }
    }
    out
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn conv1d_ref(
    x: &[f32],
    w: &[f32],
    state: &[f32],
    t: usize,
    c: usize,
    k: usize,
    do_silu: bool,
) -> (Vec<f32>, Vec<f32>) {
    let mut out = vec![0f32; t * c];
    let mut new_state = vec![0f32; c * (k - 1)];
    for ch in 0..c {
        // history oldest-first: state, then this call's tokens
        let mut hist = vec![0f32; k - 1 + t];
        for i in 0..k - 1 {
            hist[i] = state[ch * (k - 1) + i];
        }
        for i in 0..t {
            hist[k - 1 + i] = x[i * c + ch];
        }
        for i in 0..t {
            let mut acc = 0f32;
            for j in 0..k {
                acc += w[ch * k + j] * hist[i + j];
            }
            out[i * c + ch] = if do_silu { silu(acc) } else { acc };
        }
        for i in 0..k - 1 {
            new_state[ch * (k - 1) + i] = hist[t + i];
        }
    }
    (out, new_state)
}

fn main() {
    knobs::scan();
    let s = Stream::new().expect("stream");
    let mut rng = Rng(0x1234_5678);
    let mut reports = Vec::new();

    // ---- rmsnorm -------------------------------------------------------
    for &(rows, dim, add_one) in &[(5usize, 2048usize, true), (3, 128, false), (1, 2048, true)] {
        let x = round_bf16(&rng.vec(rows * dim));
        let w = round_bf16(&rng.vec(dim));
        let (dx, dw, dout) = (upload(&x), upload(&w), DeviceBuf::new(rows * dim * 2).unwrap());
        ops::rmsnorm(
            &s,
            dx.as_ptr() as *const c_void,
            dw.as_ptr() as *const c_void,
            dout.as_ptr(),
            rows,
            dim,
            1e-6,
            add_one,
        )
        .expect("rmsnorm");
        s.sync().unwrap();
        reports.push(compare(
            if add_one {
                "rmsnorm(1+w)"
            } else {
                "rmsnorm(w)"
            },
            &download(&dout, rows * dim),
            &rmsnorm_ref(&x, &w, rows, dim, 1e-6, add_one),
        ));
    }

    // ---- grouped rmsnorm ----------------------------------------------
    {
        let (rows, dim, group) = (3usize, 8192usize, 2048usize);
        let x = round_bf16(&rng.vec(rows * dim));
        let w = round_bf16(&rng.vec(dim));
        let (dx, dw, dout) = (upload(&x), upload(&w), DeviceBuf::new(rows * dim * 2).unwrap());
        ops::rmsnorm_grouped(
            &s,
            dx.as_ptr() as *const c_void,
            dw.as_ptr() as *const c_void,
            dout.as_ptr(),
            rows,
            dim,
            group,
            1e-6,
        )
        .expect("rmsnorm_grouped");
        s.sync().unwrap();
        reports.push(compare(
            "rmsnorm_grouped",
            &download(&dout, rows * dim),
            &rmsnorm_grouped_ref(&x, &w, rows, dim, group, 1e-6),
        ));
    }

    // ---- elementwise ---------------------------------------------------
    {
        let n = 4096;
        let a = round_bf16(&rng.vec(n));
        let b = round_bf16(&rng.vec(n));

        let d = upload(&a);
        ops::silu_scale(&s, d.as_ptr(), n, 0.5).unwrap();
        s.sync().unwrap();
        reports.push(compare(
            "silu_scale",
            &download(&d, n),
            &a.iter().map(|v| silu(v * 0.5)).collect::<Vec<_>>(),
        ));

        let d = upload(&a);
        ops::sigmoid(&s, d.as_ptr(), n).unwrap();
        s.sync().unwrap();
        reports.push(compare(
            "sigmoid",
            &download(&d, n),
            &a.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect::<Vec<_>>(),
        ));

        let da = upload(&a);
        let dout = DeviceBuf::new(n * 2).unwrap();
        ops::sigmoid_scale(
            &s,
            da.as_ptr() as *const c_void,
            dout.as_ptr(),
            n,
            2.0,
        )
        .unwrap();
        s.sync().unwrap();
        reports.push(compare(
            "sigmoid_scale(2)",
            &download(&dout, n),
            // upstream: the sigmoid is a bf16 tensor and `2 *` is a second bf16
            // op, so the sigmoid is rounded before the scale
            &a.iter()
                .map(|v| rb(2.0 * rb(1.0 / (1.0 + (-v).exp()))))
                .collect::<Vec<_>>(),
        ));

        let (da, db) = (upload(&a), upload(&b));
        ops::mul(
            &s,
            da.as_ptr() as *const c_void,
            db.as_ptr() as *const c_void,
            dout.as_ptr(),
            n,
        )
        .unwrap();
        s.sync().unwrap();
        reports.push(compare(
            "mul",
            &download(&dout, n),
            &a.iter().zip(&b).map(|(x, y)| x * y).collect::<Vec<_>>(),
        ));

        ops::add(
            &s,
            da.as_ptr() as *const c_void,
            db.as_ptr() as *const c_void,
            dout.as_ptr(),
            n,
        )
        .unwrap();
        s.sync().unwrap();
        reports.push(compare(
            "add",
            &download(&dout, n),
            &a.iter().zip(&b).map(|(x, y)| x + y).collect::<Vec<_>>(),
        ));

        ops::silu_mul(
            &s,
            da.as_ptr() as *const c_void,
            db.as_ptr() as *const c_void,
            dout.as_ptr(),
            n,
        )
        .unwrap();
        s.sync().unwrap();
        reports.push(compare(
            "silu_mul",
            &download(&dout, n),
            &a.iter().zip(&b).map(|(x, y)| silu(*x) * y).collect::<Vec<_>>(),
        ));

        let d = upload(&a);
        ops::scale(&s, d.as_ptr(), n, -1.5).unwrap();
        s.sync().unwrap();
        reports.push(compare(
            "scale",
            &download(&d, n),
            &a.iter().map(|v| v * -1.5).collect::<Vec<_>>(),
        ));
    }

    // ---- gather_rows ---------------------------------------------------
    {
        let (table_rows, dim, rows) = (997usize, 128usize, 7usize);
        let table = round_bf16(&rng.vec(table_rows * dim));
        let idx: Vec<i32> = (0..rows).map(|i| ((i * 137 + 11) % table_rows) as i32).collect();
        let dtable = upload(&table);
        let didx = DeviceBuf::new(rows * 4).unwrap();
        didx.copy_from_host(&idx).unwrap();
        let dout = DeviceBuf::new(rows * dim * 2).unwrap();
        ops::gather_rows(
            &s,
            dtable.as_ptr() as *const c_void,
            didx.as_ptr() as *const c_void,
            dout.as_ptr(),
            rows,
            dim,
        )
        .unwrap();
        s.sync().unwrap();
        let want: Vec<f32> = idx
            .iter()
            .flat_map(|i| table[*i as usize * dim..(*i as usize + 1) * dim].to_vec())
            .collect();
        reports.push(compare("gather_rows", &download(&dout, rows * dim), &want));
    }

    // ---- hyper-connections --------------------------------------------
    {
        let (rows, dim, hc) = (4usize, 512usize, 4usize);
        let x = round_bf16(&rng.vec(rows * dim));
        let w = round_bf16(&rng.vec(rows * hc * dim));
        let normed = round_bf16(&rng.vec(rows * hc * dim));
        let block_out = round_bf16(&rng.vec(rows * dim));
        let inj = round_bf16(&rng.vec(rows * hc));

        let dx = upload(&x);
        let drep = DeviceBuf::new(rows * hc * dim * 2).unwrap();
        ops::repeat_streams(&s, dx.as_ptr() as *const c_void, drep.as_ptr(), rows, dim, hc).unwrap();
        s.sync().unwrap();
        let mut want = Vec::with_capacity(rows * hc * dim);
        for r in 0..rows {
            for _ in 0..hc {
                want.extend_from_slice(&x[r * dim..(r + 1) * dim]);
            }
        }
        reports.push(compare("repeat_streams", &download(&drep, rows * hc * dim), &want));

        let (dw, dnormed) = (upload(&w), upload(&normed));
        let dmix = DeviceBuf::new(rows * dim * 2).unwrap();
        ops::hc_mix_reduce(
            &s,
            dw.as_ptr() as *const c_void,
            dnormed.as_ptr() as *const c_void,
            dmix.as_ptr(),
            rows,
            dim,
            hc,
        )
        .unwrap();
        s.sync().unwrap();
        let mut want = vec![0f32; rows * dim];
        for r in 0..rows {
            for i in 0..dim {
                let mut acc = 0f32;
                for c in 0..hc {
                    // upstream's product is a bf16 tensor; only the reduction
                    // accumulates in fp32
                    acc += rb(w[r * hc * dim + c * dim + i] * normed[r * hc * dim + c * dim + i]);
                }
                want[r * dim + i] = rb(acc / hc as f32);
            }
        }
        reports.push(compare("hc_mix_reduce", &download(&dmix, rows * dim), &want));

        let dhyper = upload(&normed);
        let dbo = upload(&block_out);
        let dinj = upload(&inj);
        let dpost = DeviceBuf::new(rows * hc * dim * 2).unwrap();
        ops::hc_post(
            &s,
            dhyper.as_ptr() as *const c_void,
            dbo.as_ptr() as *const c_void,
            dinj.as_ptr() as *const c_void,
            dpost.as_ptr(),
            rows,
            dim,
            hc,
        )
        .unwrap();
        s.sync().unwrap();
        let mut want = vec![0f32; rows * hc * dim];
        for r in 0..rows {
            for c in 0..hc {
                for i in 0..dim {
                    // upstream rounds the injection product to bf16 before the add
                    let prod = rb(block_out[r * dim + i] * inj[r * hc + c]);
                    want[r * hc * dim + c * dim + i] =
                        rb(normed[r * hc * dim + c * dim + i] + prod);
                }
            }
        }
        reports.push(compare("hc_post", &download(&dpost, rows * hc * dim), &want));
    }

    // ---- causal conv1d (two consecutive calls, state must carry) --------
    {
        let (c, k) = (64usize, 4usize);
        let w = round_bf16(&rng.vec(c * k));
        let state0 = round_bf16(&rng.vec(c * (k - 1)));
        let dw = upload(&w);
        let dstate = upload(&state0);
        let mut state_ref = state0.clone();
        let mut all_got = Vec::new();
        let mut all_want = Vec::new();
        for t in [1usize, 5, 9] {
            let x = round_bf16(&rng.vec(t * c));
            let dx = upload(&x);
            let dout = DeviceBuf::new(t * c * 2).unwrap();
            ops::causal_conv1d(
                &s,
                dx.as_ptr() as *const c_void,
                dw.as_ptr() as *const c_void,
                dstate.as_ptr(),
                dout.as_ptr(),
                t,
                c,
                k,
                true,
            )
            .unwrap();
            s.sync().unwrap();
            let (want, new_state) = conv1d_ref(&x, &w, &state_ref, t, c, k, true);
            state_ref = new_state;
            all_got.extend(download(&dout, t * c));
            all_want.extend(want);
        }
        reports.push(compare("causal_conv1d", &all_got, &all_want));
        reports.push(compare(
            "causal_conv1d state",
            &download(&dstate, c * (k - 1)),
            &state_ref,
        ));
    }

    // ---- argmax --------------------------------------------------------
    {
        let (rows, cols) = (3usize, 5000usize);
        let mut x = rng.vec(rows * cols);
        // force a tie in row 1 to pin the tie-break rule
        x[cols + 100] = 0.5;
        x[cols + 400] = 0.5;
        for v in x.iter_mut() {
            if v.abs() > 0.4 {
                *v = 0.4;
            }
        }
        x[cols + 100] = 0.5;
        x[cols + 400] = 0.5;
        let x = round_bf16(&x);
        let dx = upload(&x);
        let didx = DeviceBuf::new(rows * 4).unwrap();
        let dval = DeviceBuf::new(rows * 2).unwrap();
        ops::argmax(&s, dx.as_ptr() as *const c_void, didx.as_ptr() as *mut i32, dval.as_ptr(), rows, cols)
            .unwrap();
        s.sync().unwrap();
        let got = download_i32(&didx, rows);
        let mut want = vec![0i32; rows];
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let mut best = (0usize, f32::NEG_INFINITY);
            for (i, v) in row.iter().enumerate() {
                if *v > best.1 {
                    best = (i, *v);
                }
            }
            want[r] = best.0 as i32;
        }
        let ok = got == want;
        println!("{:<28} got {:?} want {:?}  {}", "argmax indices", got, want, if ok { "ok" } else { "FAIL" });
        if !ok {
            reports.push(Report {
                name: "argmax",
                max_abs: f32::INFINITY,
                scale: 1.0,
            });
        }
        let gotv = download(&dval, rows);
        let wantv: Vec<f32> = (0..rows)
            .map(|r| x[r * cols + want[r] as usize])
            .collect();
        reports.push(compare("argmax values", &gotv, &wantv));
    }

    // ---- gated RMSNorm, both gate activations --------------------------
    //
    // Qwen4-35B-A3B sets `output_gate_type = "sigmoid"`, so the sigmoid path is
    // the one the model actually uses; SiLU is the usual default elsewhere.
    {
        let rows = 192usize;
        let dim = 16usize;
        let eps = 1e-6f32;
        let mut rng = Rng(0x00A7_1D5E);
        let x = round_bf16(&rng.vec(rows * dim));
        let w = round_bf16(&rng.vec(dim));
        let g = round_bf16(&rng.vec(rows * dim));
        let dx = upload(&x);
        let dw = upload(&w);
        let dg = upload(&g);
        let dout = DeviceBuf::new(rows * dim * 2).expect("alloc");

        for (name, act, f) in [
            ("norm_gated silu", ops::GateActivation::Silu, (|v: f32| v / (1.0 + (-v).exp())) as fn(f32) -> f32),
            ("norm_gated sigmoid", ops::GateActivation::Sigmoid, (|v: f32| 1.0 / (1.0 + (-v).exp())) as fn(f32) -> f32),
        ] {
            ops::norm_gated(
                &s,
                dx.as_ptr() as *const c_void,
                dw.as_ptr() as *const c_void,
                dg.as_ptr() as *const c_void,
                dout.as_ptr(),
                rows,
                dim,
                eps,
                act,
            )
            .expect("norm_gated");
            s.sync().expect("sync");
            let got = download(&dout, rows * dim);

            // Upstream rounds to bf16 after the norm and again after the weight.
            let mut want = vec![0f32; rows * dim];
            for r in 0..rows {
                let xr = &x[r * dim..(r + 1) * dim];
                let mean = xr.iter().map(|v| v * v).sum::<f32>() / dim as f32;
                let inv = 1.0 / (mean + eps).sqrt();
                for i in 0..dim {
                    let n = bf16_to_f32(f32_to_bf16(xr[i] * inv));
                    let h = bf16_to_f32(f32_to_bf16(w[i] * n));
                    want[r * dim + i] = h * f(g[r * dim + i]);
                }
            }
            reports.push(compare(name, &got, &want));
        }
    }

    let failed: Vec<&Report> = reports.iter().filter(|r| !r.ok()).collect();
    println!("\n{} checks, {} failed", reports.len(), failed.len());
    if !failed.is_empty() {
        for r in failed {
            println!("  FAILED: {}", r.name);
        }
        std::process::exit(1);
    }
}
