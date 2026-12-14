//! Next-token NLL and argmax of every position of a text, prefilled in
//! `--chunk`-token calls: a logits-level comparison of two kernel paths that
//! the capture-based checks cannot reach (captures turn some fusions off).
//!
//! ```text
//! nllcheck <model> --ids FILE [--chunk 2048] [--n 6144] [--decode N] [--save F] [--cmp F]
//! ```
//! `--save` writes `argmax nll` per position; `--cmp` reports argmax agreement
//! and the NLL differences against such a file.
//!
//! `--kld-save F` / `--kld-cmp F` add a distribution-level metric (issue #20).
//! Argmax agreement plus a mean-NLL shift is coarse enough that known-bad
//! builds pass it (half-range-clipped FP8 and block-scaleless NVFP4 both do),
//! so KLD is the sharper gate for anything lossy.  Exact KLD needs both runs'
//! full 248320-wide rows, so the reference file stores the top-`--kld-k`
//! (default 256) log-probabilities and the log-sum-exp of every
//! `--kld-stride`-th position; the comparison recomputes its own
//! log-probabilities at those same indices.  The captured probability mass is
//! reported alongside the KLD so the truncation is visible rather than implied.  `--decode N` feeds the last
//! N positions one token per call (the decode kernels instead of the prefill
//! ones) and reports them separately too.  `TENYAK_KV_DTYPE` selects the KV
//! cache format, as for every engine built with `Engine::new`.
//!
//! The decoded tail is 4% of a 6144-position run and only 32 of the 768 KLD
//! samples, so an aggregate hides a decode-kernel error 24-fold.  With
//! `--decode N` and a KLD reference the tail's KLD is therefore printed on its
//! own line (`decoded tail kld: ...`); `--kld-tail-stride S` (default: the
//! main `--kld-stride`) samples the tail every S-th position when saving, and
//! `1` makes the tail's KLD cover every decoded position.  The aggregate `kld:`
//! line always covers the `--kld-stride` positions only, whatever the tail
//! stride.

use std::path::Path;

use tenyak_engine::Engine;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    let model = Path::new(&args[1]);
    // in this model's ids (`tenyak_engine::benchprompt`, issue #53)
    let ids: Vec<u32> = tenyak_engine::benchprompt::PromptLoader::new(model)
        .expect("prompt loader")
        .must(arg(&args, "--ids").expect("--ids"));
    let chunk: usize = arg(&args, "--chunk").map(|v| v.parse().unwrap()).unwrap_or(2048);
    let n: usize = arg(&args, "--n").map(|v| v.parse().unwrap()).unwrap_or(ids.len() - 1).min(ids.len() - 1);
    let mut e = Engine::new(model, chunk, 1, n + 1, chunk).expect("engine");
    let v = e.unpadded_vocab_size();
    let slot = e.new_sequence().unwrap();
    let decode: usize = arg(&args, "--decode").map(|v| v.parse().unwrap()).unwrap_or(0).min(n);
    let mut out: Vec<(u32, f64)> = Vec::with_capacity(n);
    // ---- KLD (issue #20).  Exact KLD needs both runs' full 248320-wide rows,
    // so the reference file stores the top-`--kld-k` log-probabilities and the
    // log-sum-exp of every `--kld-stride`-th position.  The comparison run
    // evaluates *its own* logits at the reference's saved indices, so the
    // candidate side is exact over that set and the truncation is only on the
    // reference's tail -- which the reported captured mass makes visible.
    let kld_save = arg(&args, "--kld-save");
    let kld_cmp = arg(&args, "--kld-cmp");
    let kld_k: usize = arg(&args, "--kld-k").and_then(|v| v.parse().ok()).unwrap_or(256);
    let kld_stride: usize = arg(&args, "--kld-stride").and_then(|v| v.parse().ok()).unwrap_or(8).max(1);
    let kld_tail_stride: usize = arg(&args, "--kld-tail-stride").and_then(|v| v.parse().ok()).unwrap_or(kld_stride).max(1);
    // (position, lse, captured mass, [(index, log-prob)] descending)
    let mut kld_ref: Vec<(usize, f64, f64, Vec<(u32, f64)>)> = Vec::new();
    // reference loaded from a --kld-save file: position -> [(index, log-prob)], lse
    let kld_file: Vec<(usize, f64, Vec<(u32, f64)>)> = kld_cmp
        .as_ref()
        .map(|f| {
            std::fs::read_to_string(f)
                .unwrap()
                .lines()
                .map(|l| {
                    let mut p = l.split(' ');
                    let pos: usize = p.next().unwrap().parse().unwrap();
                    let lse: f64 = p.next().unwrap().parse().unwrap();
                    let _mass: f64 = p.next().unwrap().parse().unwrap();
                    let mut v = Vec::new();
                    while let Some(i) = p.next() {
                        let Some(x) = p.next() else { break };
                        v.push((i.parse().unwrap(), x.parse().unwrap()));
                    }
                    (pos, lse, v)
                })
                .collect()
        })
        .unwrap_or_default();
    let mut kld_vals: Vec<(usize, f64, f64)> = Vec::new(); // (position, kld, captured mass)
    let tail_start = n - decode;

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
            let pos = out.len() - 1;
            let tail_sample = decode > 0 && pos >= tail_start && (pos - tail_start).is_multiple_of(kld_tail_stride);
            if kld_save.is_some() && (pos.is_multiple_of(kld_stride) || tail_sample) {
                let mut idx: Vec<(f32, u32)> =
                    row.iter().enumerate().map(|(j, &x)| (x, j as u32)).collect();
                let keep = kld_k.min(idx.len());
                idx.select_nth_unstable_by(keep - 1, |a, b| b.0.total_cmp(&a.0));
                idx.truncate(keep);
                idx.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                let top: Vec<(u32, f64)> = idx.iter().map(|&(x, j)| (j, x as f64 - lse)).collect();
                let mass: f64 = top.iter().map(|&(_, lp)| lp.exp()).sum();
                kld_ref.push((pos, lse, mass, top));
            }
            if let Some((_, _lse_r, top_r)) = kld_file.iter().find(|r| r.0 == pos) {
                // p_ref over its own top-K, evaluated against THIS run's logits
                // at the same indices -- exact on the candidate side.
                let mut acc = 0f64;
                let mut mass = 0f64;
                for &(j, lp_r) in top_r {
                    let p_r = lp_r.exp();
                    mass += p_r;
                    let lp_c = row[j as usize] as f64 - lse;
                    acc += p_r * (lp_r - lp_c);
                }
                kld_vals.push((pos, acc, mass));
            }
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
    if let Some(f) = &kld_save {
        let mut t = String::new();
        for (pos, lse, mass, top) in &kld_ref {
            t.push_str(&format!("{pos} {lse:.9} {mass:.9}"));
            for (j, lp) in top {
                t.push_str(&format!(" {j} {lp:.9}"));
            }
            t.push('\n');
        }
        std::fs::write(f, t).unwrap();
        println!(
            "kld reference: {} positions (stride {kld_stride}{}), top-{kld_k}, mean captured mass {:.6}",
            kld_ref.len(),
            if decode > 0 && kld_tail_stride != kld_stride {
                format!(", tail stride {kld_tail_stride}")
            } else {
                String::new()
            },
            kld_ref.iter().map(|r| r.2).sum::<f64>() / kld_ref.len().max(1) as f64
        );
    }
    let kld_line = |label: &str, v: &[(usize, f64, f64)]| {
        let mut k: Vec<f64> = v.iter().map(|x| x.1).collect();
        k.sort_by(|a, b| a.total_cmp(b));
        let mean = k.iter().sum::<f64>() / k.len() as f64;
        let p99 = k[((k.len() as f64 * 0.99) as usize).min(k.len() - 1)];
        let mass = v.iter().map(|x| x.2).sum::<f64>() / v.len() as f64;
        println!(
            "{label}kld: {} positions, mean {:.4e}, p99 {:.4e}  (over the reference's top-{kld_k}; mean captured mass {:.6})",
            k.len(),
            mean,
            p99,
            mass
        );
    };
    // the aggregate: the --kld-stride grid only, so a denser tail does not move it
    let grid: Vec<(usize, f64, f64)> = kld_vals.iter().filter(|x| x.0.is_multiple_of(kld_stride)).cloned().collect();
    if !grid.is_empty() {
        kld_line("", &grid);
    }
    let tail_kld: Vec<(usize, f64, f64)> = kld_vals.iter().filter(|x| decode > 0 && x.0 >= tail_start).cloned().collect();
    if !tail_kld.is_empty() {
        kld_line("decoded tail ", &tail_kld);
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
