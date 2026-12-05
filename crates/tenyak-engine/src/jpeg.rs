//! JPEG decoding that reproduces libjpeg-turbo, the decoder behind PIL
//! `Image.open(...).convert("RGB")`, and so behind HF's and vLLM's image
//! loading.
//!
//! Supported: 8-bit baseline (SOF0), extended sequential Huffman (SOF1) and
//! progressive (SOF2) files with 1 (grayscale) or 3 components, any sampling
//! factors libjpeg accepts with integral ratios, restart intervals, and the
//! EXIF orientation tag (applied like `ImageOps.exif_transpose`, which both
//! `transformers.image_utils.load_image` and vLLM's image loader call).
//! Not supported (refused): arithmetic coding, lossless and 12-bit JPEG,
//! CMYK/YCCK.
//!
//! Each stage is a port of the libjpeg-turbo routine PIL runs with its
//! defaults (`JDCT_ISLOW`, fancy upsampling on):
//!
//! * Huffman decoding (`jdhuff.c`, `jdphuff.c`), including what libjpeg does
//!   when a scan runs into a marker early: the missing bits read as zero and
//!   the rest of the restart interval is left blank;
//! * dequantisation and the accurate integer IDCT (`jidctint.c`,
//!   `jpeg_idct_islow`) with its range-limit table;
//! * "fancy" triangle-filter chroma upsampling (`jdsample.c`: h2v1, h1v2 and
//!   h2v2, edge rows replicated as `jdmainct.c` does), box upsampling for the
//!   other integral ratios;
//! * the fixed-point YCbCr→RGB tables (`jdcolor.c`).  On aarch64 libjpeg-turbo
//!   uses NEON for this with different constants; they give identical
//!   results for every input (checked exhaustively).
//!
//! `jpegcheck` measures the result against PIL over a corpus.

use crate::imageproc::RgbImage;

/// `jpeg_natural_order`: zigzag index -> natural (row-major) index, with 16
/// extra entries so a corrupt run cannot index past the block.
const NATURAL: [usize; 80] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
    28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61,
    54, 47, 55, 62, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
];

/// Largest image this decoder accepts, in pixels: PIL's decompression-bomb
/// limit (`2 * Image.MAX_IMAGE_PIXELS`), past which PIL refuses too.
pub const MAX_PIXELS: u64 = 178_956_970;

/// A decoded JPEG before orientation: RGB pixels plus the EXIF orientation
/// (1 = as stored).
pub struct Decoded {
    pub image: RgbImage,
    pub orientation: u16,
}

/// Decode `bytes` and apply the EXIF orientation.
pub fn decode_jpeg(bytes: &[u8]) -> Result<RgbImage, String> {
    let d = decode_jpeg_raw(bytes)?;
    Ok(apply_orientation(d.image, d.orientation))
}

// ---------------------------------------------------------------------------
// Huffman tables
// ---------------------------------------------------------------------------

const LOOKAHEAD: u32 = 9;

#[derive(Clone)]
struct Huff {
    /// (length, value) for every 9-bit prefix; length 0 = longer code.
    fast: Vec<(u8, u8)>,
    maxcode: [i32; 18],
    valoffset: [i32; 17],
    vals: Vec<u8>,
}

impl Huff {
    fn new(counts: &[u8; 16], vals: &[u8]) -> Result<Self, String> {
        let total: usize = counts.iter().map(|&c| c as usize).sum();
        if total > 256 || total > vals.len() {
            return Err("bad Huffman table".into());
        }
        let mut maxcode = [-1i32; 18];
        let mut valoffset = [0i32; 17];
        let mut fast = vec![(0u8, 0u8); 1 << LOOKAHEAD];
        let mut code: i32 = 0;
        let mut p = 0usize;
        for l in 1..=16usize {
            let n = counts[l - 1] as usize;
            // the codes of length l must fit in l bits, and none may be all
            // ones (jdhuff.c: JERR_BAD_HUFF_TABLE)
            if code + n as i32 >= 1 << l && n > 0 {
                return Err("bad Huffman table".into());
            }
            if n > 0 {
                valoffset[l] = p as i32 - code;
                for i in 0..n {
                    let c = code + i as i32;
                    if l as u32 <= LOOKAHEAD {
                        let shift = LOOKAHEAD - l as u32;
                        let base = (c as usize) << shift;
                        for e in &mut fast[base..base + (1 << shift)] {
                            *e = (l as u8, vals[p + i]);
                        }
                    }
                }
                p += n;
                code += n as i32;
                maxcode[l] = code - 1;
            }
            code <<= 1;
        }
        maxcode[17] = i32::MAX;
        Ok(Self { fast, maxcode, valoffset, vals: vals[..total].to_vec() })
    }
}

// ---------------------------------------------------------------------------
// bit reader
// ---------------------------------------------------------------------------

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    /// Buffered bits, most significant first.
    acc: u64,
    n: u32,
    /// How many of the buffered bits came from the data; the rest are the
    /// zeros supplied once the reader is up against a marker.
    real: u32,
    /// Up against a marker (or the end of the data).
    at_marker: bool,
    /// A read wanted bits past the marker: libjpeg's `insufficient_data`,
    /// after which it leaves the rest of the restart interval blank.
    short: bool,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self { data, pos, acc: 0, n: 0, real: 0, at_marker: false, short: false }
    }

    fn fill(&mut self) {
        while self.n <= 56 {
            let mut byte = 0u8;
            let mut real = false;
            if !self.at_marker {
                if self.pos >= self.data.len() {
                    self.at_marker = true;
                } else {
                    let b = self.data[self.pos];
                    if b != 0xFF {
                        byte = b;
                        real = true;
                        self.pos += 1;
                    } else {
                        // 0xFF: a stuffed zero (after any fill bytes) or a marker
                        let mut q = self.pos + 1;
                        while q < self.data.len() && self.data[q] == 0xFF {
                            q += 1;
                        }
                        if q < self.data.len() && self.data[q] == 0 {
                            byte = 0xFF;
                            real = true;
                            self.pos = q + 1;
                        } else {
                            self.at_marker = true;
                        }
                    }
                }
            }
            self.acc |= (byte as u64) << (56 - self.n);
            self.n += 8;
            if real {
                self.real += 8;
            }
        }
    }

    fn consume(&mut self, k: u32) {
        if k > self.real {
            self.short = true;
        }
        self.real = self.real.saturating_sub(k);
        self.acc <<= k;
        self.n -= k;
    }

    /// The next `k` (<= 16) bits.
    fn bits(&mut self, k: u32) -> u32 {
        if k == 0 {
            return 0;
        }
        if self.n < k {
            self.fill();
        }
        let v = (self.acc >> (64 - k)) as u32;
        self.consume(k);
        v
    }

    fn bit(&mut self) -> u32 {
        self.bits(1)
    }

    fn decode(&mut self, h: &Huff) -> Result<u8, String> {
        if self.n < 16 {
            self.fill();
        }
        let peek = (self.acc >> (64 - LOOKAHEAD)) as usize;
        let (l, v) = h.fast[peek];
        if l > 0 {
            self.consume(l as u32);
            return Ok(v);
        }
        let code16 = (self.acc >> 48) as i32;
        for l in LOOKAHEAD as usize + 1..=16 {
            let code = code16 >> (16 - l);
            if code <= h.maxcode[l] {
                self.consume(l as u32);
                let i = (code + h.valoffset[l]) as usize;
                return h.vals.get(i).copied().ok_or_else(|| "corrupt JPEG data: bad Huffman code".to_string());
            }
        }
        Err("corrupt JPEG data: bad Huffman code".into())
    }

    /// Drop the buffered bits (a restart, or the end of a scan).
    fn reset(&mut self) {
        self.acc = 0;
        self.n = 0;
        self.real = 0;
        self.at_marker = false;
    }

    /// Skip to just past the next marker if it is a restart marker
    /// (`jdmarker.c read_restart_marker`, without its resync heuristics).
    fn restart(&mut self) {
        self.reset();
        let d = self.data;
        let mut q = self.pos;
        while q + 1 < d.len() {
            if d[q] == 0xFF && d[q + 1] != 0 && d[q + 1] != 0xFF {
                if (0xD0..=0xD7).contains(&d[q + 1]) {
                    self.pos = q + 2;
                } else {
                    self.pos = q;
                }
                return;
            }
            q += 1;
        }
        self.pos = d.len();
    }
}

/// `HUFF_EXTEND`: a `s`-bit magnitude category value to its signed value.
fn extend(v: u32, s: u32) -> i32 {
    if s == 0 {
        0
    } else if v < 1 << (s - 1) {
        v as i32 - (1 << s) + 1
    } else {
        v as i32
    }
}

// ---------------------------------------------------------------------------
// frame
// ---------------------------------------------------------------------------

struct Component {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    /// Quantisation table latched at the component's first scan
    /// (`jdinput.c latch_quant_tables`), natural order.
    qt: Option<[u16; 64]>,
    /// Blocks per row / column of the padded (whole-MCU) grid.
    bw: usize,
    bh: usize,
    /// Blocks actually inside the component (`width_in_blocks`).
    wib: usize,
    hib: usize,
    /// `downsampled_width` / `downsampled_height`.
    dw: usize,
    dh: usize,
    coefs: Vec<i16>,
    dc_pred: i32,
}

struct Frame {
    width: usize,
    height: usize,
    progressive: bool,
    comps: Vec<Component>,
    hmax: usize,
    vmax: usize,
    mcux: usize,
    mcuy: usize,
}

struct Scan {
    comps: Vec<(usize, usize, usize)>, // (component index, dc table, ac table)
    ss: usize,
    se: usize,
    ah: u32,
    al: u32,
}

fn be16(d: &[u8], i: usize) -> Result<usize, String> {
    if i + 1 >= d.len() {
        return Err("truncated JPEG".into());
    }
    Ok(((d[i] as usize) << 8) | d[i + 1] as usize)
}

/// Decode `bytes` to RGB (no orientation applied).
pub fn decode_jpeg_raw(bytes: &[u8]) -> Result<Decoded, String> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return Err("not a JPEG (no SOI marker)".into());
    }
    let mut qts: [Option<[u16; 64]>; 4] = [None; 4];
    let mut dcs: [Option<Huff>; 4] = [None, None, None, None];
    let mut acs: [Option<Huff>; 4] = [None, None, None, None];
    let mut frame: Option<Frame> = None;
    let mut restart = 0usize;
    let mut saw_jfif = false;
    let mut adobe: Option<u8> = None;
    let mut orientation = 1u16;
    let mut eoi = false;
    let mut pos = 2usize;
    // progressive bookkeeping: is any coefficient still missing bits?
    let mut coef_bits: Vec<[i32; 64]> = Vec::new();

    while pos < bytes.len() {
        // find the next marker (skipping fill bytes and stray data)
        if bytes[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let m = bytes[pos];
        pos += 1;
        match m {
            0xD8 | 0x01 | 0xD0..=0xD7 => continue,
            0xD9 => {
                eoi = true;
                break;
            }
            _ => {}
        }
        let len = be16(bytes, pos)?;
        if len < 2 || pos + len > bytes.len() {
            return Err("truncated JPEG segment".into());
        }
        let seg = &bytes[pos + 2..pos + len];
        let after = pos + len;
        match m {
            0xDB => {
                let mut i = 0;
                while i < seg.len() {
                    let pq = seg[i] >> 4;
                    let tq = (seg[i] & 15) as usize;
                    if tq > 3 || pq > 1 {
                        return Err("bad quantisation table".into());
                    }
                    i += 1;
                    let n = if pq == 0 { 64 } else { 128 };
                    if i + n > seg.len() {
                        return Err("truncated quantisation table".into());
                    }
                    let mut t = [0u16; 64];
                    for k in 0..64 {
                        t[NATURAL[k]] = if pq == 0 { seg[i + k] as u16 } else { ((seg[i + 2 * k] as u16) << 8) | seg[i + 2 * k + 1] as u16 };
                    }
                    qts[tq] = Some(t);
                    i += n;
                }
            }
            0xC4 => {
                let mut i = 0;
                while i < seg.len() {
                    let tc = seg[i] >> 4;
                    let th = (seg[i] & 15) as usize;
                    if tc > 1 || th > 3 || i + 17 > seg.len() {
                        return Err("bad Huffman table".into());
                    }
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[i + 1..i + 17]);
                    let total: usize = counts.iter().map(|&c| c as usize).sum();
                    if i + 17 + total > seg.len() {
                        return Err("truncated Huffman table".into());
                    }
                    let h = Huff::new(&counts, &seg[i + 17..i + 17 + total])?;
                    if tc == 0 {
                        dcs[th] = Some(h);
                    } else {
                        acs[th] = Some(h);
                    }
                    i += 17 + total;
                }
            }
            0xDD => {
                restart = be16(seg, 0)?;
            }
            0xE0 => {
                if seg.starts_with(b"JFIF\0") {
                    saw_jfif = true;
                }
            }
            0xE1 => {
                if seg.starts_with(b"Exif\0\0") {
                    if let Some(o) = exif_orientation(&seg[6..]) {
                        orientation = o;
                    }
                }
            }
            0xEE => {
                if seg.len() >= 12 && seg.starts_with(b"Adobe") {
                    adobe = Some(seg[11]);
                }
            }
            0xC0..=0xC2 => {
                if frame.is_some() {
                    return Err("more than one frame".into());
                }
                if seg.len() < 6 || seg[0] != 8 {
                    return Err(format!("unsupported JPEG precision {} (only 8-bit)", seg.first().copied().unwrap_or(0)));
                }
                let height = be16(seg, 1)?;
                let width = be16(seg, 3)?;
                let nc = seg[5] as usize;
                if width == 0 || height == 0 {
                    return Err("JPEG with a zero dimension (DNL is not supported)".into());
                }
                if (width as u64) * (height as u64) > MAX_PIXELS {
                    return Err(format!("JPEG of {width}x{height} is too large"));
                }
                if nc != 1 && nc != 3 {
                    return Err(format!("JPEG with {nc} components is not supported (CMYK/YCCK)"));
                }
                if seg.len() < 6 + 3 * nc {
                    return Err("truncated frame header".into());
                }
                let mut comps = Vec::new();
                for c in 0..nc {
                    let b = &seg[6 + 3 * c..9 + 3 * c];
                    let (h, v) = ((b[1] >> 4) as usize, (b[1] & 15) as usize);
                    if !(1..=4).contains(&h) || !(1..=4).contains(&v) || b[2] > 3 {
                        return Err("bad sampling factors".into());
                    }
                    comps.push(Component {
                        id: b[0], h, v, tq: b[2] as usize, qt: None,
                        bw: 0, bh: 0, wib: 0, hib: 0, dw: 0, dh: 0, coefs: Vec::new(), dc_pred: 0,
                    });
                }
                let hmax = comps.iter().map(|c| c.h).max().unwrap();
                let vmax = comps.iter().map(|c| c.v).max().unwrap();
                let mcux = width.div_ceil(8 * hmax);
                let mcuy = height.div_ceil(8 * vmax);
                for c in &mut comps {
                    c.dw = (width * c.h).div_ceil(hmax);
                    c.dh = (height * c.v).div_ceil(vmax);
                    c.wib = c.dw.div_ceil(8);
                    c.hib = c.dh.div_ceil(8);
                    c.bw = mcux * c.h;
                    c.bh = mcuy * c.v;
                    c.coefs = vec![0i16; c.bw * c.bh * 64];
                }
                coef_bits = vec![[-1i32; 64]; nc];
                frame = Some(Frame { width, height, progressive: m == 0xC2, comps, hmax, vmax, mcux, mcuy });
            }
            0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                return Err("arithmetic-coded, lossless and hierarchical JPEGs are not supported".into());
            }
            0xDA => {
                let f = frame.as_mut().ok_or("scan before the frame header")?;
                let ns = *seg.first().ok_or("bad scan header")? as usize;
                if ns == 0 || ns > 4 || seg.len() < 1 + 2 * ns + 3 {
                    return Err("bad scan header".into());
                }
                let mut comps = Vec::new();
                for k in 0..ns {
                    let id = seg[1 + 2 * k];
                    let t = seg[2 + 2 * k];
                    let ci = f.comps.iter().position(|c| c.id == id).ok_or("scan names an unknown component")?;
                    comps.push((ci, (t >> 4) as usize & 3, (t & 15) as usize & 3));
                }
                let o = 1 + 2 * ns;
                let scan = Scan {
                    comps,
                    ss: seg[o] as usize,
                    se: seg[o + 1] as usize,
                    ah: (seg[o + 2] >> 4) as u32,
                    al: (seg[o + 2] & 15) as u32,
                };
                if !f.progressive && (scan.ss != 0 || scan.se != 63 || scan.ah != 0 || scan.al != 0) {
                    // libjpeg ignores these for sequential JPEGs
                }
                for &(ci, _, _) in &scan.comps {
                    let c = &mut f.comps[ci];
                    if c.qt.is_none() {
                        c.qt = Some(qts[c.tq].ok_or("missing quantisation table")?);
                    }
                }
                let end = decode_scan(f, &scan, bytes, after, restart, &dcs, &acs, &mut coef_bits)?;
                pos = end;
                continue;
            }
            _ => {}
        }
        pos = after;
    }
    let f = frame.ok_or("no JPEG frame")?;
    if !eoi {
        return Err("image file is truncated (no EOI marker)".into());
    }
    if f.comps.iter().any(|c| c.qt.is_none()) {
        return Err("a component never appeared in a scan".into());
    }
    let rgb = if f.comps.len() == 1 || saw_jfif {
        false
    } else if let Some(t) = adobe {
        t == 0
    } else {
        f.comps[0].id == b'R' && f.comps[1].id == b'G' && f.comps[2].id == b'B'
    };
    let image = output(&f, rgb)?;
    Ok(Decoded { image, orientation })
}

#[allow(clippy::too_many_arguments)]
fn decode_scan(
    f: &mut Frame,
    scan: &Scan,
    data: &[u8],
    start: usize,
    restart: usize,
    dcs: &[Option<Huff>; 4],
    acs: &[Option<Huff>; 4],
    coef_bits: &mut [[i32; 64]],
) -> Result<usize, String> {
    let progressive = f.progressive;
    let (ss, se, ah, al) = if progressive { (scan.ss, scan.se, scan.ah, scan.al) } else { (0, 63, 0, 0) };
    if progressive {
        if ss > se || se > 63 || (ss == 0 && se != 0) || (ss > 0 && scan.comps.len() != 1) || al > 13 {
            return Err("bad progressive scan parameters".into());
        }
        for &(ci, _, _) in &scan.comps {
            for k in ss..=se {
                coef_bits[ci][k] = al as i32;
            }
        }
    }
    let dc_needed = !progressive || (ss == 0 && ah == 0);
    let ac_needed = !progressive || ss > 0;
    for &(_, td, ta) in &scan.comps {
        if dc_needed && dcs[td].is_none() {
            return Err("missing DC Huffman table".into());
        }
        if ac_needed && acs[ta].is_none() {
            return Err("missing AC Huffman table".into());
        }
    }
    for &(ci, _, _) in &scan.comps {
        f.comps[ci].dc_pred = 0;
    }
    let mut br = Bits::new(data, start);
    let mut eobrun: u32 = 0;
    let single = scan.comps.len() == 1;
    // MCUs: one block each for a single-component scan, h x v blocks per
    // component otherwise
    let (mx, my) = if single {
        let c = &f.comps[scan.comps[0].0];
        (c.wib, c.hib)
    } else {
        (f.mcux, f.mcuy)
    };
    let total = mx * my;
    let mut todo = restart;
    for mcu in 0..total {
        if restart > 0 {
            if todo == 0 {
                br.restart();
                for &(ci, _, _) in &scan.comps {
                    f.comps[ci].dc_pred = 0;
                }
                eobrun = 0;
                todo = restart;
                br.short = false;
            }
            todo -= 1;
        }
        if br.short {
            // libjpeg leaves the rest of the segment as zeros
            continue;
        }
        let (mxi, myi) = (mcu % mx, mcu / mx);
        for &(ci, td, ta) in &scan.comps {
            let (bh, bv) = if single { (1, 1) } else { (f.comps[ci].h, f.comps[ci].v) };
            for yy in 0..bv {
                for xx in 0..bh {
                    let c = &mut f.comps[ci];
                    let (bx, by) = (mxi * bh + xx, myi * bv + yy);
                    let off = (by * c.bw + bx) * 64;
                    let blk = &mut c.coefs[off..off + 64];
                    if !progressive {
                        decode_block(&mut br, blk, &mut c.dc_pred, dcs[td].as_ref().unwrap(), acs[ta].as_ref().unwrap())?;
                    } else if ss == 0 {
                        if ah == 0 {
                            let t = br.decode(dcs[td].as_ref().unwrap())? as u32;
                            if t > 16 {
                                return Err("corrupt JPEG data: bad DC magnitude".into());
                            }
                            let diff = extend(br.bits(t), t);
                            c.dc_pred = c.dc_pred.wrapping_add(diff);
                            blk[0] = (c.dc_pred << al) as i16;
                        } else if br.bit() != 0 {
                            blk[0] |= (1i32 << al) as i16;
                        }
                    } else if ah == 0 {
                        ac_first(&mut br, blk, ss, se, al, &mut eobrun, acs[ta].as_ref().unwrap())?;
                    } else {
                        ac_refine(&mut br, blk, ss, se, al, &mut eobrun, acs[ta].as_ref().unwrap())?;
                    }
                }
            }
        }
    }
    // the scan ends at the next marker
    br.reset();
    let mut q = br.pos;
    while q + 1 < data.len() && !(data[q] == 0xFF && data[q + 1] != 0 && data[q + 1] != 0xFF) {
        q += 1;
    }
    Ok(q)
}

fn decode_block(br: &mut Bits, blk: &mut [i16], pred: &mut i32, dc: &Huff, ac: &Huff) -> Result<(), String> {
    let t = br.decode(dc)? as u32;
    if t > 16 {
        return Err("corrupt JPEG data: bad DC magnitude".into());
    }
    let diff = extend(br.bits(t), t);
    *pred = pred.wrapping_add(diff);
    blk[0] = *pred as i16;
    let mut k = 1usize;
    while k < 64 {
        let rs = br.decode(ac)?;
        let (r, s) = ((rs >> 4) as usize, (rs & 15) as u32);
        if s != 0 {
            k += r;
            let v = extend(br.bits(s), s);
            blk[NATURAL[k]] = v as i16;
        } else {
            if r != 15 {
                break;
            }
            k += 15;
        }
        k += 1;
    }
    Ok(())
}

fn ac_first(br: &mut Bits, blk: &mut [i16], ss: usize, se: usize, al: u32, eobrun: &mut u32, ac: &Huff) -> Result<(), String> {
    if *eobrun > 0 {
        *eobrun -= 1;
        return Ok(());
    }
    let mut k = ss;
    while k <= se {
        let rs = br.decode(ac)?;
        let (r, s) = ((rs >> 4) as u32, (rs & 15) as u32);
        if s != 0 {
            k += r as usize;
            let v = extend(br.bits(s), s);
            blk[NATURAL[k]] = (v << al) as i16;
        } else if r == 15 {
            k += 15;
        } else {
            *eobrun = 1 << r;
            if r > 0 {
                *eobrun += br.bits(r);
            }
            *eobrun -= 1;
            break;
        }
        k += 1;
    }
    Ok(())
}

fn refine(br: &mut Bits, c: &mut i16, p1: i16, m1: i16) {
    if br.bit() != 0 && (*c & p1) == 0 {
        if *c >= 0 {
            *c = c.wrapping_add(p1);
        } else {
            *c = c.wrapping_add(m1);
        }
    }
}

fn ac_refine(br: &mut Bits, blk: &mut [i16], ss: usize, se: usize, al: u32, eobrun: &mut u32, ac: &Huff) -> Result<(), String> {
    let p1 = (1i32 << al) as i16;
    let m1 = ((-1i32) << al) as i16;
    let mut k = ss;
    if *eobrun == 0 {
        while k <= se {
            let rs = br.decode(ac)?;
            let mut r = (rs >> 4) as i32;
            let s = (rs & 15) as u32;
            let mut val = 0i16;
            if s != 0 {
                val = if br.bit() != 0 { p1 } else { m1 };
            } else if r != 15 {
                *eobrun = 1 << r;
                if r > 0 {
                    *eobrun += br.bits(r as u32);
                }
                break;
            }
            loop {
                let pos = NATURAL[k];
                if blk[pos] != 0 {
                    refine(br, &mut blk[pos], p1, m1);
                } else {
                    r -= 1;
                    if r < 0 {
                        break;
                    }
                }
                k += 1;
                if k > se {
                    break;
                }
            }
            if s != 0 {
                blk[NATURAL[k]] = val;
            }
            k += 1;
        }
    }
    if *eobrun > 0 {
        while k <= se {
            let pos = NATURAL[k];
            if blk[pos] != 0 {
                refine(br, &mut blk[pos], p1, m1);
            }
            k += 1;
        }
        *eobrun -= 1;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// IDCT (jidctint.c, jpeg_idct_islow)
// ---------------------------------------------------------------------------

const CONST_BITS: i64 = 13;
const PASS1_BITS: i64 = 2;
const F_0_298: i64 = 2446;
const F_0_390: i64 = 3196;
const F_0_541: i64 = 4433;
const F_0_765: i64 = 6270;
const F_0_899: i64 = 7373;
const F_1_175: i64 = 9633;
const F_1_501: i64 = 12299;
const F_1_847: i64 = 15137;
const F_1_961: i64 = 16069;
const F_2_053: i64 = 16819;
const F_2_562: i64 = 20995;
const F_3_072: i64 = 25172;

fn descale(x: i64, n: i64) -> i64 {
    (x + (1 << (n - 1))) >> n
}

/// The post-IDCT range limit: `range_limit[x & RANGE_MASK]` with
/// `IDCT_range_limit = sample_range_limit + CENTERJSAMPLE`.
fn idct_limit(x: i64) -> u8 {
    let v = (((x & 1023) ^ 512) - 512) + 128;
    v.clamp(0, 255) as u8
}

/// One 8x8 block: dequantise, inverse DCT, write 8 rows of 8 samples.
fn idct_islow(coef: &[i16], q: &[i32; 64], out: &mut [u8], stride: usize) {
    let mut ws = [0i32; 64];
    for c in 0..8 {
        let at = |r: usize| coef[r * 8 + c] as i64 * q[r * 8 + c] as i64;
        if (1..8).all(|r| coef[r * 8 + c] == 0) {
            let dc = (at(0) << PASS1_BITS) as i32;
            for r in 0..8 {
                ws[r * 8 + c] = dc;
            }
            continue;
        }
        let (z2, z3) = (at(2), at(6));
        let z1 = (z2 + z3) * F_0_541;
        let tmp2 = z1 + z3 * -F_1_847;
        let tmp3 = z1 + z2 * F_0_765;
        let (z2, z3) = (at(0), at(4));
        let tmp0 = (z2 + z3) << CONST_BITS;
        let tmp1 = (z2 - z3) << CONST_BITS;
        let (tmp10, tmp13, tmp11, tmp12) = (tmp0 + tmp3, tmp0 - tmp3, tmp1 + tmp2, tmp1 - tmp2);
        let (mut t0, mut t1, mut t2, mut t3) = (at(7), at(5), at(3), at(1));
        let (z1, z2, mut z3, mut z4) = (t0 + t3, t1 + t2, t0 + t2, t1 + t3);
        let z5 = (z3 + z4) * F_1_175;
        t0 *= F_0_298;
        t1 *= F_2_053;
        t2 *= F_3_072;
        t3 *= F_1_501;
        let z1 = z1 * -F_0_899;
        let z2 = z2 * -F_2_562;
        z3 *= -F_1_961;
        z4 *= -F_0_390;
        z3 += z5;
        z4 += z5;
        t0 += z1 + z3;
        t1 += z2 + z4;
        t2 += z2 + z3;
        t3 += z1 + z4;
        let d = CONST_BITS - PASS1_BITS;
        ws[c] = descale(tmp10 + t3, d) as i32;
        ws[7 * 8 + c] = descale(tmp10 - t3, d) as i32;
        ws[8 + c] = descale(tmp11 + t2, d) as i32;
        ws[6 * 8 + c] = descale(tmp11 - t2, d) as i32;
        ws[2 * 8 + c] = descale(tmp12 + t1, d) as i32;
        ws[5 * 8 + c] = descale(tmp12 - t1, d) as i32;
        ws[3 * 8 + c] = descale(tmp13 + t0, d) as i32;
        ws[4 * 8 + c] = descale(tmp13 - t0, d) as i32;
    }
    let d = CONST_BITS + PASS1_BITS + 3;
    for r in 0..8 {
        let w = &ws[r * 8..r * 8 + 8];
        let o = &mut out[r * stride..r * stride + 8];
        if w[1..].iter().all(|&x| x == 0) {
            let v = idct_limit(descale(w[0] as i64, PASS1_BITS + 3));
            o.fill(v);
            continue;
        }
        let (z2, z3) = (w[2] as i64, w[6] as i64);
        let z1 = (z2 + z3) * F_0_541;
        let tmp2 = z1 + z3 * -F_1_847;
        let tmp3 = z1 + z2 * F_0_765;
        let tmp0 = (w[0] as i64 + w[4] as i64) << CONST_BITS;
        let tmp1 = (w[0] as i64 - w[4] as i64) << CONST_BITS;
        let (tmp10, tmp13, tmp11, tmp12) = (tmp0 + tmp3, tmp0 - tmp3, tmp1 + tmp2, tmp1 - tmp2);
        let (mut t0, mut t1, mut t2, mut t3) = (w[7] as i64, w[5] as i64, w[3] as i64, w[1] as i64);
        let (z1, z2, mut z3, mut z4) = (t0 + t3, t1 + t2, t0 + t2, t1 + t3);
        let z5 = (z3 + z4) * F_1_175;
        t0 *= F_0_298;
        t1 *= F_2_053;
        t2 *= F_3_072;
        t3 *= F_1_501;
        let z1 = z1 * -F_0_899;
        let z2 = z2 * -F_2_562;
        z3 *= -F_1_961;
        z4 *= -F_0_390;
        z3 += z5;
        z4 += z5;
        t0 += z1 + z3;
        t1 += z2 + z4;
        t2 += z2 + z3;
        t3 += z1 + z4;
        o[0] = idct_limit(descale(tmp10 + t3, d));
        o[7] = idct_limit(descale(tmp10 - t3, d));
        o[1] = idct_limit(descale(tmp11 + t2, d));
        o[6] = idct_limit(descale(tmp11 - t2, d));
        o[2] = idct_limit(descale(tmp12 + t1, d));
        o[5] = idct_limit(descale(tmp12 - t1, d));
        o[3] = idct_limit(descale(tmp13 + t0, d));
        o[4] = idct_limit(descale(tmp13 - t0, d));
    }
}

// ---------------------------------------------------------------------------
// output: IDCT, upsampling, colour conversion
// ---------------------------------------------------------------------------

/// A component's samples after the IDCT: `stride = bw * 8` columns.
struct Plane {
    data: Vec<u8>,
    stride: usize,
}

fn idct_component(c: &Component) -> Plane {
    // the dequantisation table as libjpeg keeps it: ISLOW_MULT_TYPE (short)
    let q: [i32; 64] = c.qt.unwrap().map(|v| v as i16 as i32);
    let stride = c.bw * 8;
    let mut data = vec![0u8; stride * c.bh * 8];
    for by in 0..c.hib {
        for bx in 0..c.wib {
            let off = (by * c.bw + bx) * 64;
            idct_islow(&c.coefs[off..off + 64], &q, &mut data[by * 8 * stride + bx * 8..], stride);
        }
    }
    Plane { data, stride }
}

/// Upsample one component to `width x height` full-resolution samples the
/// way `jdsample.c` does.
fn upsample(c: &Component, p: &Plane, hmax: usize, vmax: usize, width: usize, height: usize) -> Vec<u8> {
    let (dw, dh) = (c.dw, c.dh);
    let at = |x: usize, y: usize| p.data[y * p.stride + x] as i32;
    let mut out = vec![0u8; width * height];
    let fancy_h2 = c.h * 2 == hmax && dw > 2;
    if c.h == hmax && c.v == vmax {
        for y in 0..height {
            out[y * width..(y + 1) * width].copy_from_slice(&p.data[y * p.stride..y * p.stride + width]);
        }
    } else if c.h * 2 == hmax && c.v == vmax && fancy_h2 {
        // h2v1_fancy_upsample
        let mut row = vec![0u8; dw * 2];
        for y in 0..height {
            let v = |x: usize| at(x, y);
            row[0] = v(0) as u8;
            row[1] = ((v(0) * 3 + v(1) + 2) >> 2) as u8;
            for x in 1..dw - 1 {
                let iv = v(x) * 3;
                row[2 * x] = ((iv + v(x - 1) + 1) >> 2) as u8;
                row[2 * x + 1] = ((iv + v(x + 1) + 2) >> 2) as u8;
            }
            let l = dw - 1;
            row[2 * l] = ((v(l) * 3 + v(l - 1) + 1) >> 2) as u8;
            row[2 * l + 1] = v(l) as u8;
            out[y * width..(y + 1) * width].copy_from_slice(&row[..width]);
        }
    } else if c.h == hmax && c.v * 2 == vmax {
        // h1v2_fancy_upsample, edge rows replicated (jdmainct.c)
        for y in 0..height {
            let r = y / 2;
            let (other, bias) = if y % 2 == 0 { (r.saturating_sub(1), 1) } else { ((r + 1).min(dh - 1), 2) };
            for x in 0..width {
                out[y * width + x] = ((at(x, r) * 3 + at(x, other) + bias) >> 2) as u8;
            }
        }
    } else if c.h * 2 == hmax && c.v * 2 == vmax && fancy_h2 {
        // h2v2_fancy_upsample
        let mut row = vec![0u8; dw * 2];
        for y in 0..height {
            let r = y / 2;
            let other = if y % 2 == 0 { r.saturating_sub(1) } else { (r + 1).min(dh - 1) };
            let col = |x: usize| at(x, r) * 3 + at(x, other);
            let mut this = col(0);
            let mut next = col(1);
            row[0] = ((this * 4 + 8) >> 4) as u8;
            row[1] = ((this * 3 + next + 7) >> 4) as u8;
            let mut last = this;
            this = next;
            for x in 1..dw - 1 {
                next = col(x + 1);
                row[2 * x] = ((this * 3 + last + 8) >> 4) as u8;
                row[2 * x + 1] = ((this * 3 + next + 7) >> 4) as u8;
                last = this;
                this = next;
            }
            let l = dw - 1;
            row[2 * l] = ((this * 3 + last + 8) >> 4) as u8;
            row[2 * l + 1] = ((this * 4 + 7) >> 4) as u8;
            out[y * width..(y + 1) * width].copy_from_slice(&row[..width]);
        }
    } else {
        // h2v1_upsample / h2v2_upsample / int_upsample: replicate
        let (hx, vx) = (hmax / c.h, vmax / c.v);
        for y in 0..height {
            for x in 0..width {
                out[y * width + x] = at(x / hx, y / vx) as u8;
            }
        }
    }
    out
}

fn output(f: &Frame, rgb_space: bool) -> Result<RgbImage, String> {
    let (w, h) = (f.width, f.height);
    for c in &f.comps {
        if !f.hmax.is_multiple_of(c.h) || !f.vmax.is_multiple_of(c.v) {
            return Err("fractional sampling factors are not supported".into());
        }
    }
    let planes: Vec<Vec<u8>> =
        f.comps.iter().map(|c| upsample(c, &idct_component(c), f.hmax, f.vmax, w, h)).collect();
    let mut data = vec![0u8; w * h * 3];
    if planes.len() == 1 {
        for (i, &y) in planes[0].iter().enumerate() {
            data[3 * i..3 * i + 3].fill(y);
        }
    } else if rgb_space {
        for i in 0..w * h {
            data[3 * i] = planes[0][i];
            data[3 * i + 1] = planes[1][i];
            data[3 * i + 2] = planes[2][i];
        }
    } else {
        // jdcolor.c build_ycc_rgb_table / ycc_rgb_convert
        const ONE_HALF: i64 = 1 << 15;
        let mut crr = [0i32; 256];
        let mut cbb = [0i32; 256];
        let mut crg = [0i64; 256];
        let mut cbg = [0i64; 256];
        for i in 0..256 {
            let x = i as i64 - 128;
            crr[i] = ((91881 * x + ONE_HALF) >> 16) as i32;
            cbb[i] = ((116130 * x + ONE_HALF) >> 16) as i32;
            crg[i] = -46802 * x;
            cbg[i] = -22554 * x + ONE_HALF;
        }
        for i in 0..w * h {
            let (y, cb, cr) = (planes[0][i] as i32, planes[1][i] as usize, planes[2][i] as usize);
            data[3 * i] = (y + crr[cr]).clamp(0, 255) as u8;
            data[3 * i + 1] = (y + ((cbg[cb] + crg[cr]) >> 16) as i32).clamp(0, 255) as u8;
            data[3 * i + 2] = (y + cbb[cb]).clamp(0, 255) as u8;
        }
    }
    RgbImage::new(w as u32, h as u32, data)
}

// ---------------------------------------------------------------------------
// EXIF orientation
// ---------------------------------------------------------------------------

/// The orientation tag (0x0112) of IFD0 in a TIFF-structured EXIF block.
pub(crate) fn exif_orientation(t: &[u8]) -> Option<u16> {
    if t.len() < 8 {
        return None;
    }
    let le = match &t[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16_at = |i: usize| -> Option<u16> {
        let b = t.get(i..i + 2)?;
        Some(if le { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) })
    };
    let u32_at = |i: usize| -> Option<u32> {
        let b = t.get(i..i + 4)?;
        Some(if le { u32::from_le_bytes([b[0], b[1], b[2], b[3]]) } else { u32::from_be_bytes([b[0], b[1], b[2], b[3]]) })
    };
    let ifd = u32_at(4)? as usize;
    let n = u16_at(ifd)? as usize;
    for e in 0..n {
        let at = ifd + 2 + 12 * e;
        if u16_at(at)? == 0x0112 {
            let o = u16_at(at + 8)?;
            return (1..=8).contains(&o).then_some(o);
        }
    }
    None
}

/// `ImageOps.exif_transpose` for orientations 2..8.
pub fn apply_orientation(img: RgbImage, o: u16) -> RgbImage {
    if !(2..=8).contains(&o) {
        return img;
    }
    let (w, h) = (img.width as usize, img.height as usize);
    // orientations 5..8 swap the axes
    let (ow, oh) = if o >= 5 { (h, w) } else { (w, h) };
    let mut data = vec![0u8; w * h * 3];
    for y in 0..oh {
        for x in 0..ow {
            // the source pixel shown at (x, y)
            let (sx, sy) = match o {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (y, h - 1 - x),
                7 => (w - 1 - y, h - 1 - x),
                _ => (w - 1 - y, x),
            };
            let s = (sy * w + sx) * 3;
            let d = (y * ow + x) * 3;
            data[d..d + 3].copy_from_slice(&img.data[s..s + 3]);
        }
    }
    RgbImage::new(ow as u32, oh as u32, data).expect("same size")
}
