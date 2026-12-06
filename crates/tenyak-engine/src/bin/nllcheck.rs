//! Next-token NLL and argmax of every position of a text, prefilled in
//! `--chunk`-token calls: a logits-level comparison of two kernel paths that
//! the capture-based checks cannot reach (captures turn some fusions off).
//!
//! ```text
//! nllcheck <model> --ids FILE [--chunk 2048] [--n 6144] [--decode N] [--save F] [--cmp F]
//! ```
//! `--save` writes `argmax nll` per position; `--cmp` reports argmax agreement
//! and the NLL differences against such a file.  `--decode N` feeds the last
//! N positions one token per call (the decode kernels instead of the prefill
//! ones) and reports them separately too.  `TENYAK_KV_DTYPE` selects the KV
//! cache format, as for every engine built with `Engine::new`.

use std::path::Path;

use tenyak_engine::Engine;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = Path::new(&args[1]);
    let ids: Vec<u32> = std::fs::read_to_string(arg(&args, "--ids").expect("--ids"))
        .expect("ids")
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let chunk: usize = arg(&args, "--chunk").map(|v| v.parse().unwrap()).unwrap_or(2048);
    let n: usize = arg(&args, "--n").map(|v| v.parse().unwrap()).unwrap_or(ids.len() - 1).min(ids.len() - 1);
    let mut e = Engine::new(model, chunk, 1, n + 1, chunk).expect("engine");
    let v = e.cfg.vocab_size;
    let slot = e.new_sequence().unwrap();
    let decode: usize = arg(&args, "--decode").map(|v| v.parse().unwrap()).unwrap_or(0).min(n);
    let mut out: Vec<(u32, f64)> = Vec::with_capacity(n);
    let calls = ids[..n - decode].chunks(chunk).chain(ids[n - decode..n].chunks(1));
    for c in calls {
        let l = e.forward(slot, c).unwrap();
        for i in 0..c.len() {
            let row = &l[i * v..(i + 1) * v];
            let (mut am, mut mx) = (0usize, f32::NEG_INFINITY);
            for (j, &x) in row.iter().enumerate() {
                if x > mx {
                    mx = x;
                    am = j;
                }
            }
            let lse = mx as f64 + row.iter().map(|&x| ((x - mx) as f64).exp()).sum::<f64>().ln();
            let next = ids[out.len() + 1] as usize;
            out.push((am as u32, lse - row[next] as f64));
        }
    }
    let mean = out.iter().map(|o| o.1).sum::<f64>() / out.len() as f64;
    println!(
        "{} positions, chunk {chunk}, kv {}: mean NLL {mean:.6} (ppl {:.4})",
        out.len(),
        e.kv_dtype().name(),
        mean.exp()
    );
    if let Some(f) = arg(&args, "--save") {
        let s: String = out.iter().map(|(a, l)| format!("{a} {l:.9}\n")).collect();
        std::fs::write(f, s).unwrap();
    }
    if let Some(f) = arg(&args, "--cmp") {
        let r: Vec<(u32, f64)> = std::fs::read_to_string(f)
            .unwrap()
            .lines()
            .map(|l| {
                let mut p = l.split(' ');
                (p.next().unwrap().parse().unwrap(), p.next().unwrap().parse().unwrap())
            })
            .collect();
        let m = r.len().min(out.len());
        let agree = (0..m).filter(|&i| r[i].0 == out[i].0).count();
        let d: Vec<f64> = (0..m).map(|i| out[i].1 - r[i].1).collect();
        let mad = d.iter().map(|x| x.abs()).sum::<f64>() / m as f64;
        let maxd = d.iter().fold(0f64, |a, x| a.max(x.abs()));
        let rmean = r[..m].iter().map(|o| o.1).sum::<f64>() / m as f64;
        println!(
            "vs ref: argmax agree {agree}/{m}, mean NLL {mean:.6} vs {rmean:.6} ({:+.2e}), mean |dNLL| {mad:.3e}, max {maxd:.3e}",
            mean - rmean
        );
        if decode > 0 && m == out.len() {
            // the decoded positions alone
            let a = m - decode;
            let agree = (a..m).filter(|&i| r[i].0 == out[i].0).count();
            let dm = (a..m).map(|i| out[i].1 - r[i].1).sum::<f64>() / decode as f64;
            let mad = (a..m).map(|i| (out[i].1 - r[i].1).abs()).sum::<f64>() / decode as f64;
            println!("decoded tail: argmax agree {agree}/{decode}, mean dNLL {dm:+.2e}, mean |dNLL| {mad:.3e}");
        }
    }
}
