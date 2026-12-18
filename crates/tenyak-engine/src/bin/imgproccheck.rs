//! Differential check for the image processor against the oracle's goldens.
//!
//! ```text
//! imgproccheck <ref-dir> [--neg-control] [--verbose]
//! ```
//!
//! `<ref-dir>` is the directory written by `tools/oracle` style reference
//! generation (`refdata/imgproc-work/ref` here): for every case it holds
//! `<name>.png`, `<name>.rgb.u8` (Pillow decode + `convert("RGB")`),
//! `<name>.resized.u8` (Pillow's bicubic resize), `<name>.pv.f32` (the real
//! `AutoImageProcessor` output) and `<name>.json` (geometry).
//!
//! Stages checked, all against the reference:
//!
//! 1. **decode** — our PNG reader vs Pillow's `convert("RGB")`.
//! 2. **resize** — our Pillow-bicubic port vs Pillow's own resized image.
//! 3. **pixel_values** — our full processor vs `AutoImageProcessor`.
//! 4. **grid / shape self-consistency** — `rows == t*h*w`, row length
//!    `== in_channels * temporal_patch_size * patch_size * patch_size`.
//!
//! `--neg-control` additionally runs deliberately wrong variants that **must**
//! fail: a bilinear resize, a wrong normalisation constant, a transposed patch
//! order and a `smart_resize` that rounds half away from zero.  The two controls
//! `docs/DEVELOPING.md` rules out (`TENYAK_CHECK=moe-zero`, rolling the tiny
//! model's indexer selection) are not used.
//!
//! Every verdict prints the measured numbers, and the strict verdict
//! (`bit-exact`) is printed alongside any bound that was applied.  The only
//! bound used here is zero: this check is a bit-exactness check, not a
//! tolerance check.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use tenyak_engine::arch::nemochonk_imgproc::{
    patch_positions, process_image as process_nemochonk_image,
    process_image_with as process_nemochonk_with, NemoChonkImageProcConfig,
};
use tenyak_engine::imageproc::{
    decode_png, process_image, process_image_with, process_rgb, resize_area_rgb_f32,
    resize_bicubic, smart_resize, ImageProcConfig, RgbImage, CHANNELS,
};

// ---------------------------------------------------------------------------
// tiny JSON reader (the reference metadata is simple and flat)
// ---------------------------------------------------------------------------

/// Minimal extractor for `"key": <number|string|bool|array-of-numbers>`.
#[derive(Debug, Clone)]
enum J {
    Num(f64),
    Str(String),
    Bool,
    Arr(Vec<f64>),
}

fn parse_json(text: &str) -> BTreeMap<String, J> {
    let mut out = BTreeMap::new();
    let bytes: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] != '"' {
            i += 1;
            continue;
        }
        // read a key
        let mut k = String::new();
        i += 1;
        while i < bytes.len() && bytes[i] != '"' {
            if bytes[i] == '\\' {
                i += 1;
            }
            k.push(bytes[i]);
            i += 1;
        }
        i += 1;
        while i < bytes.len() && (bytes[i] == ' ' || bytes[i] == '\n' || bytes[i] == '\t' || bytes[i] == '\r') {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != ':' {
            continue;
        }
        i += 1;
        while i < bytes.len() && (bytes[i] == ' ' || bytes[i] == '\n' || bytes[i] == '\t' || bytes[i] == '\r') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        match bytes[i] {
            '"' => {
                let mut v = String::new();
                i += 1;
                while i < bytes.len() && bytes[i] != '"' {
                    if bytes[i] == '\\' {
                        i += 1;
                        if i < bytes.len() {
                            v.push(bytes[i]);
                        }
                        i += 1;
                        continue;
                    }
                    v.push(bytes[i]);
                    i += 1;
                }
                i += 1;
                out.insert(k, J::Str(v));
            }
            '[' => {
                let mut v = Vec::new();
                i += 1;
                while i < bytes.len() && bytes[i] != ']' {
                    if bytes[i].is_ascii_digit() || bytes[i] == '-' || bytes[i] == '.' || bytes[i] == 'e' || bytes[i] == 'E' || bytes[i] == '+' {
                        let start = i;
                        while i < bytes.len()
                            && (bytes[i].is_ascii_digit()
                                || bytes[i] == '-'
                                || bytes[i] == '.'
                                || bytes[i] == 'e'
                                || bytes[i] == 'E'
                                || bytes[i] == '+')
                        {
                            i += 1;
                        }
                        let s: String = bytes[start..i].iter().collect();
                        if let Ok(f) = s.parse::<f64>() {
                            v.push(f);
                        }
                    } else {
                        i += 1;
                    }
                }
                i += 1;
                out.insert(k, J::Arr(v));
            }
            't' | 'f' => {
                while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
                out.insert(k, J::Bool);
            }
            _ => {
                let start = i;
                while i < bytes.len()
                    && (bytes[i].is_ascii_digit()
                        || bytes[i] == '-'
                        || bytes[i] == '.'
                        || bytes[i] == 'e'
                        || bytes[i] == 'E'
                        || bytes[i] == '+')
                {
                    i += 1;
                }
                let s: String = bytes[start..i].iter().collect();
                if let Ok(f) = s.parse::<f64>() {
                    out.insert(k, J::Num(f));
                }
            }
        }
    }
    out
}

fn num(m: &BTreeMap<String, J>, k: &str) -> Option<f64> {
    match m.get(k) {
        Some(J::Num(f)) => Some(*f),
        _ => None,
    }
}

fn arr(m: &BTreeMap<String, J>, k: &str) -> Option<Vec<f64>> {
    match m.get(k) {
        Some(J::Arr(v)) => Some(v.clone()),
        _ => None,
    }
}

fn sstr(m: &BTreeMap<String, J>, k: &str) -> Option<String> {
    match m.get(k) {
        Some(J::Str(s)) => Some(s.clone()),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// comparison helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
struct Err {
    n: usize,
    max_abs: f64,
    max_rel: f64,
    at: usize,
}

impl Err {
    fn of(a: &[f32], b: &[f32]) -> Err {
        let mut e = Err::default();
        assert_eq!(a.len(), b.len(), "length mismatch {} vs {}", a.len(), b.len());
        for i in 0..a.len() {
            let d = (a[i] as f64 - b[i] as f64).abs();
            if d != 0.0 {
                e.n += 1;
            }
            if d > e.max_abs {
                e.max_abs = d;
                e.at = i;
            }
            let denom = (a[i] as f64).abs().max((b[i] as f64).abs());
            if denom > 0.0 {
                let r = d / denom;
                if r > e.max_rel {
                    e.max_rel = r;
                }
            } else if d > 0.0 {
                e.max_rel = f64::INFINITY;
            }
        }
        e
    }

    fn of_u8(a: &[u8], b: &[u8]) -> (usize, i64) {
        assert_eq!(a.len(), b.len(), "length mismatch {} vs {}", a.len(), b.len());
        let mut n = 0usize;
        let mut m = 0i64;
        for i in 0..a.len() {
            let d = (a[i] as i64 - b[i] as i64).abs();
            if d != 0 {
                n += 1;
                if d > m {
                    m = d;
                }
            }
        }
        (n, m)
    }
}

// ---------------------------------------------------------------------------
// deliberately wrong variants, for the negative controls
// ---------------------------------------------------------------------------

/// Bilinear instead of bicubic: same tap machinery, different kernel.
fn resize_bilinear(src: &RgbImage, new_w: u32, new_h: u32) -> RgbImage {
    // Implemented by resizing with a bilinear kernel in the same two-pass
    // 8-bit fixed-point scheme.  Only the kernel and support change.
    bilinear_impl(src, new_w, new_h)
}

fn bilinear_filter(mut x: f64) -> f64 {
    if x < 0.0 {
        x = -x;
    }
    if x < 1.0 {
        1.0 - x
    } else {
        0.0
    }
}

struct BCoeffs {
    ksize: usize,
    bounds: Vec<i32>,
    kk: Vec<i32>,
}

fn bcoeffs(in_size: u32, out_size: u32) -> BCoeffs {
    const PREC: u32 = 22;
    let in1 = in_size as f32;
    let scale = (in1 as f64) / (out_size as f64);
    let mut filterscale = scale;
    if filterscale < 1.0 {
        filterscale = 1.0;
    }
    let support = 1.0f64 * filterscale;
    let ksize = (support.ceil() as i64 * 2 + 1) as usize;
    let mut raw = vec![0.0f64; out_size as usize * ksize];
    let mut bounds = vec![0i32; out_size as usize * 2];
    for xx in 0..out_size as usize {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let mut xmin = (center - support + 0.5) as i32;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as i32;
        if xmax > in_size as i32 {
            xmax = in_size as i32;
        }
        xmax -= xmin;
        let base = xx * ksize;
        let mut ww = 0.0f64;
        for x in 0..xmax as usize {
            let w = bilinear_filter(((x as i64 + xmin as i64) as f64 - center + 0.5) * ss);
            raw[base + x] = w;
            ww += w;
        }
        if ww != 0.0 {
            for x in 0..xmax as usize {
                raw[base + x] /= ww;
            }
        }
        bounds[xx * 2] = xmin;
        bounds[xx * 2 + 1] = xmax;
    }
    let scale_f = (1i64 << PREC) as f64;
    let kk = raw
        .iter()
        .map(|&v| {
            if v < 0.0 {
                (-0.5 + v * scale_f) as i32
            } else {
                (0.5 + v * scale_f) as i32
            }
        })
        .collect();
    BCoeffs { ksize, bounds, kk }
}

fn clip8(v: i32) -> u8 {
    let j = v >> 22;
    if j < 0 {
        0
    } else if j > 255 {
        255
    } else {
        j as u8
    }
}

fn bilinear_impl(src: &RgbImage, new_w: u32, new_h: u32) -> RgbImage {
    let half = 1i32 << 21;
    let ch = bcoeffs(src.width, new_w);
    let mut cv = bcoeffs(src.height, new_h);
    let mut cur = src.data.clone();
    if new_w != src.width {
        let ybox_first = cv.bounds[0];
        let last = (new_h as usize - 1) * 2;
        let ybox_last = cv.bounds[last] + cv.bounds[last + 1];
        for i in 0..new_h as usize {
            cv.bounds[i * 2] -= ybox_first;
        }
        let temp_h = (ybox_last - ybox_first).max(0) as usize;
        let mut temp = vec![0u8; temp_h * new_w as usize * CHANNELS];
        for yy in 0..temp_h {
            let row_base = (yy as i32 + ybox_first) as usize * src.width as usize * CHANNELS;
            for xx in 0..new_w as usize {
                let xmin = ch.bounds[xx * 2] as usize;
                let xmax = ch.bounds[xx * 2 + 1] as usize;
                let mut ss = [half; CHANNELS];
                for x in 0..xmax {
                    let kv = ch.kk[xx * ch.ksize + x];
                    let p = row_base + (xmin + x) * CHANNELS;
                    for c in 0..CHANNELS {
                        ss[c] = ss[c].wrapping_add((cur[p + c] as i32).wrapping_mul(kv));
                    }
                }
                let o = (yy * new_w as usize + xx) * CHANNELS;
                for c in 0..CHANNELS {
                    temp[o + c] = clip8(ss[c]);
                }
            }
        }
        cur = temp;
    }
    let mut out = vec![0u8; new_h as usize * new_w as usize * CHANNELS];
    for yy in 0..new_h as usize {
        let ymin = cv.bounds[yy * 2] as usize;
        let ymax = cv.bounds[yy * 2 + 1] as usize;
        for xx in 0..new_w as usize {
            let mut ss = [half; CHANNELS];
            for y in 0..ymax {
                let kv = cv.kk[yy * cv.ksize + y];
                let p = ((ymin + y) * new_w as usize + xx) * CHANNELS;
                for c in 0..CHANNELS {
                    ss[c] = ss[c].wrapping_add((cur[p + c] as i32).wrapping_mul(kv));
                }
            }
            let o = (yy * new_w as usize + xx) * CHANNELS;
            for c in 0..CHANNELS {
                out[o + c] = clip8(ss[c]);
            }
        }
    }
    RgbImage { width: new_w, height: new_h, data: out }
}

/// Patchify with the two spatial axes inside a row swapped (`(channel,
/// temporal, patch_w, patch_h)`), i.e. a transposed patch order.
fn patchify_transposed(img: &RgbImage, cfg: &ImageProcConfig, grid_h: u32, grid_w: u32) -> Vec<f32> {
    let ps = cfg.patch_size as usize;
    let ms = cfg.merge_size as usize;
    let tp = cfg.temporal_patch_size as usize;
    let gh = grid_h as usize;
    let gw = grid_w as usize;
    let row_len = cfg.row_len();
    let mut out = vec![0.0f32; gh * gw * row_len];
    let stride = img.width as usize * CHANNELS;
    let mut row = 0usize;
    for br in 0..gh / ms {
        for bc in 0..gw / ms {
            for ir in 0..ms {
                for ic in 0..ms {
                    let base = row * row_len;
                    let ph0 = (br * ms + ir) * ps;
                    let pw0 = (bc * ms + ic) * ps;
                    let mut k = 0usize;
                    for c in 0..CHANNELS {
                        for _t in 0..tp {
                            // swapped: iterate pw outer, ph inner
                            for pw in 0..ps {
                                for ph in 0..ps {
                                    let line = (ph0 + ph) * stride + (pw0 + pw) * CHANNELS + c;
                                    let v = img.data[line] as f64 * cfg.rescale_factor;
                                    let v = v as f32;
                                    out[base + k] = (v - cfg.image_mean[c]) / cfg.image_std[c];
                                    k += 1;
                                }
                            }
                        }
                    }
                    row += 1;
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------

struct Case {
    name: String,
    dir: PathBuf,
    meta: BTreeMap<String, J>,
}

impl Case {
    fn png(&self) -> PathBuf {
        self.dir.join(format!("{}.png", self.name))
    }
    fn path(&self, ext: &str) -> PathBuf {
        self.dir.join(format!("{}.{}", self.name, ext))
    }
}

fn read_u8(p: &Path) -> Option<Vec<u8>> {
    fs::read(p).ok()
}

fn read_f32(p: &Path) -> Option<Vec<f32>> {
    let raw = fs::read(p).ok()?;
    if raw.len() % 4 != 0 {
        return None;
    }
    Some(
        raw.as_chunks::<4>().0.iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "usage: imgproccheck <ref-dir> [--oracle-golden <raw-f32>] \
             [--oracle-grid <raw-i64>] [--oracle-manifest <manifest.json>] \
             [--nemochonk <fixture-dir>] [--neg-control] [--bench] [--verbose]"
        );
        std::process::exit(2);
    }
    let dir = PathBuf::from(&args[1]);
    let neg = args.iter().any(|a| a == "--neg-control");
    let verbose = args.iter().any(|a| a == "--verbose");
    let bench = args.iter().any(|a| a == "--bench");
    let opt = |flag: &str| -> Option<String> {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let oracle_golden = opt("--oracle-golden");
    let oracle_grid = opt("--oracle-grid");
    let oracle_manifest = opt("--oracle-manifest");
    let nemochonk_dir = opt("--nemochonk");

    let cfg = ImageProcConfig::default();
    println!("image processor configuration under test");
    println!("  patch_size            {}", cfg.patch_size);
    println!("  temporal_patch_size   {}", cfg.temporal_patch_size);
    println!("  merge_size            {}", cfg.merge_size);
    println!("  factor                {}", cfg.factor());
    println!("  min_pixels            {}", cfg.min_pixels);
    println!("  max_pixels            {}", cfg.max_pixels);
    println!("  image_mean            {:?}", cfg.image_mean);
    println!("  image_std             {:?}", cfg.image_std);
    println!("  rescale_factor        {:e} (== 1/255: {})", cfg.rescale_factor, cfg.rescale_factor == 1.0 / 255.0);
    println!("  resample              PIL bicubic (3), reducing_gap = None");
    println!("  row_len               {}", cfg.row_len());
    println!();

    // ---- collect cases ---------------------------------------------------
    let mut cases: Vec<Case> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    for e in fs::read_dir(&dir).expect("read ref dir") {
        let e = e.expect("dir entry");
        let p = e.path();
        if p.extension().and_then(|s| s.to_str()) == Some("json") {
            if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                if stem == "summary" {
                    continue;
                }
                names.push(stem.to_string());
            }
        }
    }
    names.sort();
    for name in names {
        let text = fs::read_to_string(dir.join(format!("{name}.json"))).expect("read json");
        let meta = parse_json(&text);
        cases.push(Case { name, dir: dir.clone(), meta });
    }
    println!("{} reference cases in {}", cases.len(), dir.display());
    println!();

    let mut failures = 0usize;
    let mut checks = 0usize;

    // ---- 0. the golden itself -------------------------------------------
    // The single most important assertion: our processor on the oracle's own
    // input image must reproduce `refdata/oracle/vision`'s `pixel_values`.
    let golden_pv = match &oracle_golden {
        Some(p) => read_f32(Path::new(p)),
        None => read_f32(&dir.join("golden.pv.f32")),
    };
    let oracle_grid_want: Option<Vec<i64>> = oracle_grid.as_ref().and_then(|p| {
        let raw = fs::read(p).ok()?;
        Some(
            raw.as_chunks::<8>().0.iter()
                .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect(),
        )
    });
    let manifest = oracle_manifest
        .as_ref()
        .map(|p| parse_json(&fs::read_to_string(p).expect("read oracle manifest")));
    if let Some(want) = golden_pv {
        let png = fs::read(dir.join("golden.png")).expect("read golden.png");
        // Deliberately the plain public entry point, so the exact function the
        // serving layer will call is what is compared against the oracle.
        let (got, grid) = process_image(&png).expect("process golden");
        let e = Err::of(&got, &want);
        let bit_exact = e.n == 0;
        checks += 1;
        println!("=== golden: the oracle's own reference image ===");
        println!(
            "  reference source          {}",
            oracle_golden
                .as_ref()
                .map(|p| format!("{p} (dumped from refdata/oracle/vision/vision_sdpa.safetensors)"))
                .unwrap_or_else(|| format!("{} (regenerated by the reference script)", dir.join("golden.pv.f32").display()))
        );
        println!("  grid                       {grid:?}");
        println!("  rows                       {}", got.len() / cfg.row_len());
        if let Some(g) = &oracle_grid_want {
            println!("  oracle grid_thw            {g:?}");
        }
        if let Some(m) = &manifest {
            if let Some(v) = arr(m, "grid_thw") {
                let g: Vec<i64> = v.iter().map(|x| *x as i64).collect();
                println!("  manifest grid_thw          {g:?}");
            }
            if let Some(v) = num(m, "num_patches") {
                println!("  manifest num_patches       {}", v as i64);
            }
        }
        println!("  values compared            {}", want.len());
        println!("  differing values           {}", e.n);
        println!("  max absolute error         {:.9e}", e.max_abs);
        println!("  max relative error         {:.9e}", e.max_rel);
        println!("  bit-exact                  {bit_exact}");
        let grid_ok = match &oracle_grid_want {
            Some(g) => {
                g.len() == 3
                    && g[0] as u32 == grid[0]
                    && g[1] as u32 == grid[1]
                    && g[2] as u32 == grid[2]
            }
            None => grid == [1, 30, 40],
        };
        let rows_ok = match &manifest {
            Some(m) => num(m, "num_patches").map(|v| v as usize) == Some(got.len() / cfg.row_len()),
            None => got.len() / cfg.row_len() == 1200,
        };
        if !grid_ok {
            println!("  FAIL: grid does not match the oracle's grid_thw");
            failures += 1;
        } else if !rows_ok {
            println!("  FAIL: row count does not match the oracle's num_patches");
            failures += 1;
        } else if !bit_exact {
            println!("  FAIL: not bit-exact");
            failures += 1;
        } else {
            println!("  PASS");
        }
        println!();
    } else {
        println!("WARNING: no golden reference available; skipping the golden comparison");
        println!();
    }

    // ---- 1..3. per-case stages -------------------------------------------
    println!("=== per-case stages ===");
    println!(
        "{:<24} {:>14} {:>12} {:>12} {:>12} {:>10}",
        "case", "decode", "resize", "pixel_values", "grid/shape", "verdict"
    );
    for c in &cases {
        if sstr(&c.meta, "error").is_some() || sstr(&c.meta, "processor_error").is_some() {
            if verbose {
                println!("{:<24} (reference reports an error; skipped)", c.name);
            }
            continue;
        }
        if sstr(&c.meta, "pil_open_error").is_some() {
            if verbose {
                println!("{:<24} (Pillow cannot open the reference PNG; skipped)", c.name);
            }
            continue;
        }
        let Some(rgb_shape) = arr(&c.meta, "rgb_shape") else {
            continue;
        };
        let h = rgb_shape[0] as u32;
        let w = rgb_shape[1] as u32;
        let rh = num(&c.meta, "resized_height").unwrap() as u32;
        let rw = num(&c.meta, "resized_width").unwrap() as u32;
        let want_grid = arr(&c.meta, "grid").unwrap();

        let png = match fs::read(c.png()) {
            Ok(b) => b,
            Err(e) => {
                println!("{:<24} FAIL cannot read png: {e}", c.name);
                failures += 1;
                continue;
            }
        };

        // stage 1: decode
        let decoded = match decode_png(&png) {
            Ok(d) => d,
            Err(e) => {
                println!("{:<24} FAIL decode error: {e}", c.name);
                failures += 1;
                continue;
            }
        };
        let Some(want_rgb) = read_u8(&c.path("rgb.u8")) else {
            continue;
        };
        let (dn, dmax) = Err::of_u8(&decoded.data, &want_rgb);
        let decode_ok = dn == 0 && decoded.width == w && decoded.height == h;

        // stage 2: resize
        let resized = resize_bicubic(&decoded, rw, rh);
        let Some(want_resized) = read_u8(&c.path("resized.u8")) else {
            println!("{:<24} FAIL no resized reference", c.name);
            failures += 1;
            continue;
        };
        let (rn, rmax) = Err::of_u8(&resized.data, &want_resized);
        let resize_ok = rn == 0;

        // stage 3: full processor
        let (pv, grid) = match process_rgb(&decoded, &cfg) {
            Ok(v) => v,
            Err(e) => {
                println!("{:<24} FAIL process_rgb: {e}", c.name);
                failures += 1;
                continue;
            }
        };
        let mut pv_ok = true;
        let mut pv_note = String::from("n/a");
        if let Some(want_pv) = read_f32(&c.path("pv.f32")) {
            if want_pv.len() != pv.len() {
                pv_ok = false;
                pv_note = format!("len {} vs {}", pv.len(), want_pv.len());
            } else {
                let e = Err::of(&pv, &want_pv);
                pv_ok = e.n == 0;
                pv_note = if pv_ok {
                    "bit-exact".to_string()
                } else {
                    format!("{} diff, maxabs {:.3e}", e.n, e.max_abs)
                };
            }
        }

        // stage 4: self-consistency
        let rows = pv.len() / cfg.row_len();
        let shape_ok = pv.len() % cfg.row_len() == 0
            && rows == (grid[0] * grid[1] * grid[2]) as usize
            && rows == (want_grid[0] * want_grid[1] * want_grid[2]) as usize
            && grid[0] as f64 == want_grid[0]
            && grid[1] as f64 == want_grid[1]
            && grid[2] as f64 == want_grid[2]
            && grid[1] * cfg.patch_size == rh
            && grid[2] * cfg.patch_size == rw;

        let ok = decode_ok && resize_ok && pv_ok && shape_ok;
        checks += 4;
        if !ok {
            failures += 1;
        }
        println!(
            "{:<24} {:>14} {:>12} {:>12} {:>12} {:>10}",
            c.name,
            if decode_ok { "exact".to_string() } else { format!("{dn} diff/{dmax}") },
            if resize_ok { "exact".to_string() } else { format!("{rn} diff/{rmax}") },
            pv_note,
            if shape_ok { "ok".to_string() } else { "MISMATCH".to_string() },
            if ok { "PASS" } else { "FAIL" },
        );
    }
    println!();

    // ---- 4. negative controls -------------------------------------------
    if neg {
        println!("=== negative controls (each must FAIL) ===");
        let mut control_failures = 0usize;

        // Pick the cases that actually exercise a resize: without one, a wrong
        // filter would be a no-op and the control would prove nothing.  A
        // constant source image cannot distinguish two filters either (the
        // 1x1 upsample and the fully-clamped 16-bit greys are all constant), so
        // those are excluded as well -- otherwise the control would "fail to
        // fail" for a reason that has nothing to do with the filter.
        let resize_cases: Vec<&Case> = cases
            .iter()
            .filter(|c| {
                let Some(shape) = arr(&c.meta, "rgb_shape") else { return false };
                let Some(rh) = num(&c.meta, "resized_height") else { return false };
                let Some(rw) = num(&c.meta, "resized_width") else { return false };
                if rh as u32 == shape[0] as u32 && rw as u32 == shape[1] as u32 {
                    return false;
                }
                match read_u8(&c.path("rgb.u8")) {
                    Some(px) => {
                        // A source that is constant within each channel cannot
                        // distinguish two filters, however many distinct byte
                        // values it has across channels.
                        let mut first = [None::<u8>; CHANNELS];
                        let mut varies = false;
                        for (i, &b) in px.iter().enumerate() {
                            let c = i % CHANNELS;
                            match first[c] {
                                None => first[c] = Some(b),
                                Some(v) if v != b => varies = true,
                                _ => {}
                            }
                        }
                        varies
                    }
                    None => false,
                }
            })
            .collect();

        for c in &resize_cases {
            let png = fs::read(c.png()).unwrap();
            let decoded = decode_png(&png).unwrap();
            let rh = num(&c.meta, "resized_height").unwrap() as u32;
            let rw = num(&c.meta, "resized_width").unwrap() as u32;
            let want = read_u8(&c.path("resized.u8")).unwrap();
            let got = resize_bilinear(&decoded, rw, rh);
            let (n, m) = Err::of_u8(&got.data, &want);
            let rejected = n > 0;
            if !rejected {
                control_failures += 1;
            }
            println!(
                "  [control] bilinear instead of bicubic on {:<22} {} differing bytes, max diff {} -> {}",
                c.name,
                n,
                m,
                if rejected { "REJECTED (good)" } else { "NOT REJECTED (BAD)" }
            );
        }
        if resize_cases.is_empty() {
            println!("  [control] bilinear: no resize-exercising case available -- control invalid");
            control_failures += 1;
        }
        println!(
            "  [control] bilinear covered {} resize-exercising, non-constant cases",
            resize_cases.len()
        );

        // wrong normalisation constant
        {
            let png = fs::read(dir.join("golden.png")).unwrap();
            let mut bad = cfg;
            bad.image_mean = [0.485, 0.456, 0.406];
            bad.image_std = [0.229, 0.224, 0.225];
            let (got, _) = process_image_with(&png, &bad).unwrap();
            let want = read_f32(&dir.join("golden.pv.f32")).unwrap();
            let e = Err::of(&got, &want);
            let rejected = e.n > 0;
            if !rejected {
                control_failures += 1;
            }
            println!(
                "  [control] CLIP mean/std instead of 0.5/0.5 on golden   {} differing values, max abs {:.6} -> {}",
                e.n,
                e.max_abs,
                if rejected { "REJECTED (good)" } else { "NOT REJECTED (BAD)" }
            );
        }

        // transposed patch order
        {
            let png = fs::read(dir.join("golden.png")).unwrap();
            let decoded = decode_png(&png).unwrap();
            let got = patchify_transposed(&decoded, &cfg, 30, 40);
            let want = read_f32(&dir.join("golden.pv.f32")).unwrap();
            let e = Err::of(&got, &want);
            let rejected = e.n > 0;
            if !rejected {
                control_failures += 1;
            }
            println!(
                "  [control] transposed (patch_w, patch_h) order on golden  {} differing values, max abs {:.6} -> {}",
                e.n,
                e.max_abs,
                if rejected { "REJECTED (good)" } else { "NOT REJECTED (BAD)" }
            );
        }

        // smart_resize rounding half away from zero instead of half to even
        {
            // 400/32 == 12.5 exactly: banker's rounding gives 384, half-away
            // gives 416.  1000/32 == 31.25 -> 992 either way, so only the
            // width differs.
            let want = smart_resize(1000, 400, 32, 65_536, 16_777_216).unwrap();
            let bad_w = ((400.0f64 / 32.0).round() as u32) * 32;
            let rejected = bad_w != want.1;
            if !rejected {
                control_failures += 1;
            }
            println!(
                "  [control] round-half-away instead of half-to-even       width {} vs correct {} -> {}",
                bad_w,
                want.1,
                if rejected { "REJECTED (good)" } else { "NOT REJECTED (BAD)" }
            );
        }

        // wrong rescale constant
        {
            let png = fs::read(dir.join("golden.png")).unwrap();
            let mut bad = cfg;
            bad.rescale_factor = 1.0 / 256.0;
            let (got, _) = process_image_with(&png, &bad).unwrap();
            let want = read_f32(&dir.join("golden.pv.f32")).unwrap();
            let e = Err::of(&got, &want);
            let rejected = e.n > 0;
            if !rejected {
                control_failures += 1;
            }
            println!(
                "  [control] rescale 1/256 instead of 1/255 on golden       {} differing values, max abs {:.6} -> {}",
                e.n,
                e.max_abs,
                if rejected { "REJECTED (good)" } else { "NOT REJECTED (BAD)" }
            );
        }

        // non-PNG input must be rejected by the decoder
        {
            let jpeg_magic = [0xFFu8, 0xD8, 0xFF, 0xE0, 0, 16, b'J', b'F', b'I', b'F'];
            let rejected = decode_png(&jpeg_magic).is_err();
            if !rejected {
                control_failures += 1;
            }
            println!(
                "  [control] JPEG magic bytes must not decode as PNG       -> {}",
                if rejected { "REJECTED (good)" } else { "NOT REJECTED (BAD)" }
            );
        }

        // a corrupted zlib stream must be rejected, which only happens if the
        // inflater and its Adler-32 check are really running
        {
            let mut png = fs::read(dir.join("golden.png")).unwrap();
            // find the first IDAT chunk and flip one byte in the middle of its body
            let mut pos = 8usize;
            let mut flipped = false;
            while pos + 8 <= png.len() {
                let len = u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]])
                    as usize;
                if &png[pos + 4..pos + 8] == b"IDAT" {
                    let mid = pos + 8 + len / 2;
                    png[mid] ^= 0x5A;
                    flipped = true;
                    break;
                }
                pos += 12 + len;
            }
            let err = decode_png(&png).err();
            let rejected = flipped && err.is_some();
            if !rejected {
                control_failures += 1;
            }
            println!(
                "  [control] one flipped byte inside IDAT must not decode   -> {}",
                match (&err, rejected) {
                    (Some(e), true) => format!("REJECTED (good): {e}"),
                    _ => "NOT REJECTED (BAD)".to_string(),
                }
            );
        }

        // a truncated PNG must be rejected
        {
            let png = fs::read(dir.join("golden.png")).unwrap();
            let err = decode_png(&png[..png.len() / 2]).err();
            let rejected = err.is_some();
            if !rejected {
                control_failures += 1;
            }
            println!(
                "  [control] a truncated PNG must not decode               -> {}",
                match (&err, rejected) {
                    (Some(e), true) => format!("REJECTED (good): {e}"),
                    _ => "NOT REJECTED (BAD)".to_string(),
                }
            );
        }

        println!();
        if control_failures > 0 {
            println!("{} negative control(s) were NOT rejected", control_failures);
            failures += control_failures;
        } else {
            println!("all negative controls were rejected");
        }
        println!();
    }

    if let Some(dir) = &nemochonk_dir {
        check_nemochonk(Path::new(dir), neg, &mut checks, &mut failures);
        println!();
    }

    println!("=== summary ===");
    println!("checks run : {checks}");
    println!("failures   : {failures}");

    if bench {
        println!();
        println!("=== timing (best of 5, single thread, release) ===");
        println!(
            "{:<24} {:>12} {:>14} {:>10} {:>10} {:>10}",
            "case", "input", "resized", "decode ms", "proc ms", "total ms"
        );
        for c in &cases {
            if arr(&c.meta, "rgb_shape").is_none() || sstr(&c.meta, "error").is_some() {
                continue;
            }
            let Ok(png) = fs::read(c.png()) else { continue };
            let mut best_d = f64::MAX;
            let mut best_p = f64::MAX;
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                let decoded = decode_png(&png);
                let d = t.elapsed().as_secs_f64() * 1e3;
                let t = std::time::Instant::now();
                if let Ok(img) = &decoded {
                    let _ = process_rgb(img, &cfg);
                }
                let p = t.elapsed().as_secs_f64() * 1e3;
                let t = std::time::Instant::now();
                let _ = process_image(&png);
                let ms = t.elapsed().as_secs_f64() * 1e3;
                best_d = best_d.min(d);
                best_p = best_p.min(p);
                best = best.min(ms);
            }
            let shape = arr(&c.meta, "rgb_shape").unwrap();
            let rh = num(&c.meta, "resized_height").unwrap_or(0.0) as u64;
            let rw = num(&c.meta, "resized_width").unwrap_or(0.0) as u64;
            println!(
                "{:<24} {:>12} {:>14} {:>10.3} {:>10.3} {:>10.3}",
                c.name,
                format!("{}x{}", shape[1] as u64, shape[0] as u64),
                format!("{rw}x{rh}"),
                best_d,
                best_p,
                best
            );
        }
    }

    if failures == 0 {
        println!("RESULT: PASS");
    } else {
        println!("RESULT: FAIL");
        std::process::exit(1);
    }
}


/// NemoChonk's committed reference fixture: eight images (small, large, very
/// wide, very tall, odd, greyscale, palette, transparent) checked against
/// `mistral-common==2.0.0rc1` / OpenCV `INTER_AREA`, plus tiny direct resizer
/// cases. The bound is zero (bit-exact), the same as Qwen4 and Inkling.
fn check_nemochonk(dir: &Path, neg: bool, checks: &mut usize, failures: &mut usize) {
    let manifest_path = dir.join("manifest.json");
    let text = match std::fs::read_to_string(&manifest_path) {
        Ok(t) => t,
        Err(e) => {
            println!("NemoChonk fixture: cannot read {}: {e}", manifest_path.display());
            *failures += 1;
            return;
        }
    };
    let manifest: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            println!("NemoChonk fixture: bad JSON {}: {e}", manifest_path.display());
            *failures += 1;
            return;
        }
    };
    let cfg = NemoChonkImageProcConfig::default();
    println!("=== NemoChonk image processor (committed fixture) ===");
    println!(
        "fixture: {}  patch {}  merge {}  max_side {}  mean {:?}  std {:?}",
        dir.display(),
        cfg.patch_size,
        cfg.spatial_merge_size,
        cfg.max_image_size,
        cfg.image_mean,
        cfg.image_std
    );
    println!(
        "{:<22} {:>12} {:>12} {:>12} {:>12} {:>10}",
        "case", "grid", "positions", "values", "max_abs", "verdict"
    );

    let mut case_count = 0usize;
    let mut max_abs_all = 0.0f64;
    for case in manifest["cases"].as_array().expect("manifest cases") {
        let name = case["name"].as_str().unwrap_or("?");
        let grid_want: Vec<u32> = case["grid"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let want_grid = [grid_want[0], grid_want[1], grid_want[2]];
        let png = match fs::read(dir.join(case["png"].as_str().unwrap())) {
            Ok(b) => b,
            Err(e) => {
                println!("{name:<22} FAIL cannot read image: {e}");
                *failures += 1;
                continue;
            }
        };
        let (got, grid) = match process_nemochonk_image(&png) {
            Ok(v) => v,
            Err(e) => {
                println!("{name:<22} FAIL process: {e}");
                *failures += 1;
                continue;
            }
        };
        let grid_ok = grid == want_grid;
        let want_positions: Vec<[u32; 2]> = case["positions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| {
                let a = p.as_array().unwrap();
                [a[0].as_u64().unwrap() as u32, a[1].as_u64().unwrap() as u32]
            })
            .collect();
        let got_positions = patch_positions(grid);
        let positions_ok = got_positions == want_positions;

        let want_len = case["pv_values"].as_u64().unwrap() as usize;
        let pv_png = match fs::read(dir.join(case["pv_png"].as_str().unwrap())) {
            Ok(b) => b,
            Err(e) => {
                println!("{name:<22} FAIL cannot read pv.png: {e}");
                *failures += 1;
                continue;
            }
        };
        let pv_bytes = match decode_png(&pv_png) {
            Ok(img) => img.data,
            Err(e) => {
                println!("{name:<22} FAIL decode pv.png: {e}");
                *failures += 1;
                continue;
            }
        };
        if pv_bytes.len() < want_len * 4 || got.len() != want_len {
            println!(
                "{name:<22} FAIL shape: got {} values, reference {want_len}, pv.png holds {} bytes",
                got.len(),
                pv_bytes.len()
            );
            *failures += 1;
            continue;
        }
        let want: Vec<f32> = pv_bytes[..want_len * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let e = Err::of(&got, &want);
        max_abs_all = max_abs_all.max(e.max_abs);
        // Strict bit-exact bound (0), printed beside the verdict.
        let pv_ok = e.n == 0;
        let ok = grid_ok && positions_ok && pv_ok;
        *checks += 3;
        if !ok {
            *failures += 1;
        }
        case_count += 1;
        println!(
            "{name:<22} {:>12} {:>12} {:>12} {:>12.3e} {:>10}",
            if grid_ok {
                format!("{}x{}", grid[1], grid[2])
            } else {
                format!("want {}x{}", want_grid[1], want_grid[2])
            },
            if positions_ok { "ok".to_string() } else { "MISMATCH".to_string() },
            if pv_ok {
                format!("{} exact", want_len)
            } else {
                format!("{} diff/{}", e.n, want_len)
            },
            e.max_abs,
            if ok { "PASS" } else { "FAIL" },
        );
    }
    println!(
        "pixel error bound: 0.0 (bit-exact; Qwen4 and Inkling also require 0.0), max_abs observed {max_abs_all:.3e} over {case_count} cases"
    );

    // Direct resizer cases: the shared OpenCV INTER_AREA port.
    let mut resize_count = 0usize;
    let mut resize_ok_count = 0usize;
    for r in manifest["resize"].as_array().expect("manifest resize") {
        let name = r["name"].as_str().unwrap_or("?");
        let sw = r["width"].as_u64().unwrap() as u32;
        let sh = r["height"].as_u64().unwrap() as u32;
        let dw = r["new_w"].as_u64().unwrap() as u32;
        let dh = r["new_h"].as_u64().unwrap() as u32;
        let input = read_f32(&dir.join(r["input"].as_str().unwrap())).unwrap();
        let want = read_f32(&dir.join(r["expected"].as_str().unwrap())).unwrap();
        let got = resize_area_rgb_f32(&input, sw, sh, dw, dh);
        let e = Err::of(&got, &want);
        let ok = e.n == 0;
        *checks += 1;
        resize_count += 1;
        if ok {
            resize_ok_count += 1;
        } else {
            *failures += 1;
        }
        println!(
            "resize {:<28} {}x{} -> {}x{}  {}  max_abs {:.3e}  {}",
            name,
            sw,
            sh,
            dw,
            dh,
            if ok { format!("{} exact", got.len()) } else { format!("{} diff", e.n) },
            e.max_abs,
            if ok { "PASS" } else { "FAIL" }
        );
    }
    println!("resizer cases: {resize_ok_count}/{resize_count} bit-exact");

    if neg {
        println!("=== NemoChonk negative controls (each must FAIL) ===");
        let mut control_failures = 0usize;
        // Wrong normalisation statistics: Qwen's 0.5/0.5 must not match CLIP.
        if let Some(case) = manifest["cases"].as_array().unwrap().first() {
            let name = case["name"].as_str().unwrap();
            let png = fs::read(dir.join(case["png"].as_str().unwrap())).unwrap();
            let mut bad = cfg;
            bad.image_mean = [0.5, 0.5, 0.5];
            bad.image_std = [0.5, 0.5, 0.5];
            let (got, _) = process_nemochonk_with(&png, &bad).unwrap();
            let pv = decode_png(&fs::read(dir.join(case["pv_png"].as_str().unwrap())).unwrap()).unwrap();
            let want_len = case["pv_values"].as_u64().unwrap() as usize;
            let want: Vec<f32> = pv.data[..want_len * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let e = Err::of(&got, &want);
            let rejected = e.n > 0;
            if !rejected {
                control_failures += 1;
            }
            println!(
                "  [control] Qwen 0.5/0.5 normalisation on {name:<22} {} differing values, max abs {:.6} -> {}",
                e.n,
                e.max_abs,
                if rejected { "REJECTED (good)" } else { "NOT REJECTED (BAD)" }
            );
        }
        // Wrong resize rule (max side 1400 instead of 1540) on the large case.
        if let Some(case) = manifest["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"].as_str() == Some("large_1600x29"))
        {
            let name = case["name"].as_str().unwrap();
            let png = fs::read(dir.join(case["png"].as_str().unwrap())).unwrap();
            let mut bad = cfg;
            bad.max_image_size = 1400;
            let got = process_nemochonk_with(&png, &bad);
            let rejected = match got {
                Ok((got, grid)) => {
                    let grid_want = &case["grid"];
                    let grid_diff = grid[1] as u64 != grid_want[1].as_u64().unwrap()
                        || grid[2] as u64 != grid_want[2].as_u64().unwrap();
                    let pv = decode_png(&fs::read(dir.join(case["pv_png"].as_str().unwrap())).unwrap()).unwrap();
                    let want_len = case["pv_values"].as_u64().unwrap() as usize;
                    let want: Vec<f32> = pv.data[..want_len * 4]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect();
                    grid_diff || got.len() != want.len() || Err::of(&got, &want).n > 0
                }
                Err(_) => true,
            };
            if !rejected {
                control_failures += 1;
            }
            println!(
                "  [control] max_side 1400 instead of 1540 on {name:<15} -> {}",
                if rejected { "REJECTED (good)" } else { "NOT REJECTED (BAD)" }
            );
        }
        if control_failures > 0 {
            println!("{} NemoChonk negative control(s) were NOT rejected", control_failures);
            *failures += control_failures;
        } else {
            println!("all NemoChonk negative controls were rejected");
        }
    }
}
