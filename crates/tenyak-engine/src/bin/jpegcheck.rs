//! The JPEG decoder against PIL, file by file.
//!
//! ```text
//! refdata/venv-oracle/bin/python -m tools.oracle.imageproc.jpeg_corpus --out refdata/jpeg [--extra photo.jpg ..]
//! ./target/release/jpegcheck refdata/jpeg
//! (ulimit -v 8000000; ./target/release/jpegcheck refdata/jpeg --fuzz 200)   # must not panic; the cap turns a
//!                                         # runaway allocation into a failed test, not an OOM
//! ```
//!
//! For each `<name>.jpg` (and `<name>.png`, the PNG `eXIf` orientation cases)
//! the corpus holds `<name>.rgb`, PIL's `exif_transpose(open(f)).convert("RGB")`;
//! files go through `imageproc::decode_image`, the server's decoder.  A file whose pixels differ also
//! reports how far the processor's `pixel_values` move (they are a function of
//! the pixels, so identical pixels mean identical model input).

use std::path::Path;
use std::time::Instant;

use tenyak_engine::imageproc::{decode_image, process_rgb, ImageProcConfig, RgbImage};

fn main() {
    knobs::scan();
    let dir = std::env::args().nth(1).unwrap_or_else(|| "refdata/jpeg".into());
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .expect("corpus dir")
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.ends_with(".jpg") || n.ends_with(".png"))
        .collect();
    names.sort();
    if let Some(i) = std::env::args().position(|a| a == "--one") {
        let f = std::env::args().nth(i + 1).expect("--one FILE");
        println!("{:?}", decode_image(&std::fs::read(f).expect("file")).map(|g| (g.width, g.height)));
        return;
    }
    if let Some(i) = std::env::args().position(|a| a == "--fuzz") {
        let rounds: usize = std::env::args().nth(i + 1).and_then(|v| v.parse().ok()).unwrap_or(100);
        fuzz(&dir, &names, rounds);
        return;
    }
    let (mut same, mut differ, mut failed) = (0, 0, 0);
    let cfg = ImageProcConfig::default();
    for n in &names {
        let jpg = std::fs::read(Path::new(&dir).join(n)).expect("jpg");
        let r = std::fs::read(Path::new(&dir).join(format!("{}.rgb", &n[..n.len() - 4]))).expect("rgb");
        let (w, h) = (u32::from_le_bytes(r[0..4].try_into().unwrap()), u32::from_le_bytes(r[4..8].try_into().unwrap()));
        let want = &r[12..];
        let t0 = Instant::now();
        let got = match decode_image(&jpg) {
            Ok(g) => g,
            Err(e) => {
                println!("{n}: FAILED: {e}");
                failed += 1;
                continue;
            }
        };
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if got.width != w || got.height != h {
            println!("{n}: size {}x{} vs PIL {w}x{h}", got.width, got.height);
            differ += 1;
            continue;
        }
        let nd = got.data.iter().zip(want).filter(|(a, b)| a != b).count();
        if nd == 0 {
            same += 1;
            if n.starts_with("extra") {
                println!("{n}: {w}x{h} identical ({ms:.1} ms)");
            }
            continue;
        }
        differ += 1;
        let maxd = got.data.iter().zip(want).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap();
        let first = got.data.iter().zip(want).position(|(a, b)| a != b).unwrap() / 3;
        let mut msg = format!(
            "{n}: {w}x{h}: {nd} of {} samples differ, max {maxd}, first at ({}, {})",
            got.data.len(),
            first % w as usize,
            first / w as usize
        );
        if let (Ok((a, _)), Ok(pil)) = (process_rgb(&got, &cfg), RgbImage::new(w, h, want.to_vec())) {
            if let Ok((b, _)) = process_rgb(&pil, &cfg) {
                let pd = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                let pn = a.iter().zip(&b).filter(|(x, y)| x != y).count();
                msg += &format!("; pixel_values: {pn} of {} differ, max {pd:.4}", a.len());
            }
        }
        println!("{msg}");
    }
    println!("{} files: {same} identical to PIL, {differ} differ, {failed} failed", names.len());
    std::process::exit(if differ + failed > 0 { 1 } else { 0 });
}

/// Mutate and truncate every small corpus file `rounds` times and decode the
/// result: errors are fine, a panic is not.
fn fuzz(dir: &str, names: &[String], rounds: usize) {
    let mut seed: u64 = 0x9E3779B97F4A7C15;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (mut ok, mut err, mut panics) = (0usize, 0usize, 0usize);
    for n in names {
        let jpg = std::fs::read(Path::new(dir).join(n)).expect("jpg");
        if jpg.len() > 64 * 1024 {
            continue;
        }
        for _ in 0..rounds {
            let mut b = jpg.clone();
            match rnd() % 3 {
                0 => b.truncate((rnd() as usize) % b.len().max(1)),
                1 => {
                    for _ in 0..1 + rnd() % 8 {
                        let i = (rnd() as usize) % b.len();
                        b[i] = rnd() as u8;
                    }
                }
                _ => {
                    let i = (rnd() as usize) % b.len();
                    b[i] ^= 1 << (rnd() % 8);
                }
            }
            match std::panic::catch_unwind(|| decode_image(&b).map(|_| ())) {
                Ok(Ok(())) => ok += 1,
                Ok(Err(_)) => err += 1,
                Err(_) => {
                    panics += 1;
                    let p = format!("{dir}/panic_{panics}.bin");
                    std::fs::write(&p, &b).ok();
                    println!("{n}: PANIC, input saved to {p}");
                }
            }
        }
    }
    println!("fuzz: {ok} decoded, {err} refused, {panics} panics");
    std::process::exit(if panics > 0 { 1 } else { 0 });
}
