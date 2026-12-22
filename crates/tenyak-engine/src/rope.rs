//! RoPE tables.
//!
//! `Qwen4MoeTextRotaryEmbedding` builds `cos`/`sin` of width
//! `2 * (head_dim * partial_rotary_factor / 2)` by concatenating the frequency
//! vector with itself, and — for text-only input, where the T/H/W position rows
//! are identical — the mRoPE recomposition is a no-op. So the table is the
//! plain partial RoPE table, and we keep it in **fp32**: upstream keeps
//! `inv_freq` as a non-persistent fp32 buffer even in a bf16 model, and
//! rounding it to bf16 changes the indexer scores enough to move the QSA block
//! selection.

use tenyak_cuda::bufspec::{BufRow, BufTable};
use tenyak_cuda::{DeviceBuf, Stream};
use tenyak_model::TextConfig;

pub struct RopeTable {
    pub max_pos: usize,
    pub rotary_dim: usize,
    /// fp32 `[max_pos, rotary_dim]`
    pub cos: DeviceBuf,
    /// fp32 `[max_pos, rotary_dim]`
    pub sin: DeviceBuf,
}

impl RopeTable {
    pub fn new(cfg: &TextConfig, stream: &Stream, max_pos: usize) -> Result<Self, String> {
        Self::with_extra(cfg, stream, max_pos, 0)
    }

    /// A table from explicit `(rotary_dim, rope_theta)` geometry, for models
    /// whose config is not a [`TextConfig`] (issue #237).
    pub fn new_for(rotary_dim: usize, theta: f64, stream: &Stream, max_pos: usize) -> Result<Self, String> {
        Self::with_extra_for(rotary_dim, theta, stream, max_pos, 0)
    }

    /// The two ordered requests the table allocates: `cos`, then `sin`, each
    /// `(max_pos + extra) * rotary_dim * 4` bytes.  Pure: no GPU, no allocation.
    pub fn specs(cfg: &TextConfig, max_pos: usize, extra: usize) -> Result<[BufRow; 2], String> {
        Self::specs_for(cfg.rotary_dim(), max_pos, extra)
    }

    /// [`RopeTable::specs`] for an explicit rotary width.
    pub fn specs_for(rotary_dim: usize, max_pos: usize, extra: usize) -> Result<[BufRow; 2], String> {
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
            return Err(format!("bad rotary_dim {rotary_dim}"));
        }
        let rows = max_pos
            .checked_add(extra)
            .ok_or_else(|| "rope table row count overflows usize".to_string())?;
        let elements = rows
            .checked_mul(rotary_dim)
            .ok_or_else(|| "rope table element count overflows usize".to_string())?;
        let bytes = elements
            .checked_mul(4)
            .ok_or_else(|| "rope table bytes overflow usize".to_string())?;
        Ok([BufRow::device("rope_cos", bytes), BufRow::device("rope_sin", bytes)])
    }

    /// The table for positions `0..max_pos`, followed by `extra` rows that
    /// start zeroed and are written per image with [`mrope_rows`]: an image
    /// token's T, H and W positions differ, so its cos/sin is not any row of
    /// the plain table.
    pub fn with_extra(cfg: &TextConfig, stream: &Stream, max_pos: usize, extra: usize) -> Result<Self, String> {
        Self::with_extra_for(
            cfg.rotary_dim(),
            cfg.rope_parameters.rope_theta,
            stream,
            max_pos,
            extra,
        )
    }

    /// [`RopeTable::with_extra`] for explicit `(rotary_dim, rope_theta)` geometry.
    pub fn with_extra_for(
        rotary_dim: usize,
        theta: f64,
        stream: &Stream,
        max_pos: usize,
        extra: usize,
    ) -> Result<Self, String> {
        let table = BufTable::from_array("rope table", Self::specs_for(rotary_dim, max_pos, extra)?);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        if !theta.is_finite() || theta <= 0.0 {
            return Err(format!("rope table theta must be finite and positive, not {theta}"));
        }
        let half = rotary_dim / 2;

        // inv_freq[i] = 1 / theta^(2i / rotary_dim), computed in f64 then
        // narrowed, which is what torch does with a float32 arange.
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| {
                let e = (2 * i) as f64 / rotary_dim as f64;
                (1.0 / theta.powf(e)) as f32
            })
            .collect();

        let mut cos = vec![0f32; max_pos * rotary_dim];
        let mut sin = vec![0f32; max_pos * rotary_dim];
        for p in 0..max_pos {
            for i in 0..half {
                let angle = p as f32 * inv_freq[i];
                let (s, c) = angle.sin_cos();
                cos[p * rotary_dim + i] = c;
                cos[p * rotary_dim + half + i] = c;
                sin[p * rotary_dim + i] = s;
                sin[p * rotary_dim + half + i] = s;
            }
        }

        cos.resize((max_pos + extra) * rotary_dim, 0.0);
        sin.resize((max_pos + extra) * rotary_dim, 0.0);
        let cos_bytes = cur.next_device("rope_cos", None).map_err(|e| e.to_string())?;
        let sin_bytes = cur.next_device("rope_sin", None).map_err(|e| e.to_string())?;
        let _scope = tenyak_cuda::memledger::scope("rope table");
        let cos_buf = DeviceBuf::new(cos_bytes).map_err(|e| format!("rope cos alloc: {e}"))?;
        let sin_buf = DeviceBuf::new(sin_bytes).map_err(|e| format!("rope sin alloc: {e}"))?;
        cos_buf
            .copy_from_host(&cos)
            .map_err(|e| format!("rope cos H2D: {e}"))?;
        sin_buf
            .copy_from_host(&sin)
            .map_err(|e| format!("rope sin H2D: {e}"))?;
        stream.sync().map_err(|e| format!("rope sync: {e}"))?;
        cur.finish().map_err(|e| e.to_string())?;

        Ok(Self {
            max_pos,
            rotary_dim,
            cos: cos_buf,
            sin: sin_buf,
        })
    }

    pub fn bytes(&self) -> usize {
        self.cos.bytes() + self.sin.bytes()
    }

    /// Rows the table holds: `max_pos` plain rows plus the extra region.
    pub fn rows(&self) -> usize {
        self.cos.bytes() / (self.rotary_dim * 4)
    }

    /// The same table with its extra region grown to `extra` rows: every
    /// existing row copied on the device, the new ones zeroed.
    pub fn grown(&self, stream: &Stream, extra: usize) -> Result<Self, String> {
        let rows = self.max_pos + extra;
        if rows < self.rows() {
            return Err(format!("rope table cannot shrink from {} to {rows} rows", self.rows()));
        }
        let bytes = rows * self.rotary_dim * 4;
        let old = self.rows() * self.rotary_dim * 4;
        let zeros = vec![0u8; bytes - old];
        let table = BufTable::from_array(
            "rope grow",
            [BufRow::device("rope_cos", bytes), BufRow::device("rope_sin", bytes)],
        );
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity(2);
        let _scope = tenyak_cuda::memledger::scope("rope table");
        for (name, src) in [("rope_cos", &self.cos), ("rope_sin", &self.sin)] {
            let n = cur.next_device(name, None).map_err(|e| e.to_string())?;
            let dst = DeviceBuf::new(n).map_err(|e| format!("rope grow alloc: {e}"))?;
            for (d, s, n, kind) in [
                (dst.as_ptr() as *mut u8, src.as_ptr() as *const u8, old, tenyak_cuda::MEMCPY_DEVICE_TO_DEVICE),
                (unsafe { (dst.as_ptr() as *mut u8).add(old) }, zeros.as_ptr(), bytes - old, tenyak_cuda::MEMCPY_HOST_TO_DEVICE),
            ] {
                if n > 0 {
                    tenyak_cuda::memcpy_async(d as *mut std::ffi::c_void, s as *const std::ffi::c_void, n, kind, stream)
                        .map_err(|e| format!("rope grow copy: {e}"))?;
                }
            }
            out.push(dst);
        }
        stream.sync().map_err(|e| format!("rope grow sync: {e}"))?;
        cur.finish().map_err(|e| e.to_string())?;
        let sin = out.pop().unwrap();
        let cos = out.pop().unwrap();
        Ok(Self { max_pos: self.max_pos, rotary_dim: self.rotary_dim, cos, sin })
    }
}

/// Host-side cos/sin for one position, for tests and for the CPU reference.
pub fn rope_row(cfg: &TextConfig, pos: usize) -> (Vec<f32>, Vec<f32>) {
    let rotary_dim = cfg.rotary_dim();
    let half = rotary_dim / 2;
    let theta = cfg.rope_parameters.rope_theta;
    let mut cos = vec![0f32; rotary_dim];
    let mut sin = vec![0f32; rotary_dim];
    for i in 0..half {
        let e = (2 * i) as f64 / rotary_dim as f64;
        let inv = (1.0 / theta.powf(e)) as f32;
        let angle = pos as f32 * inv;
        let (s, c) = angle.sin_cos();
        cos[i] = c;
        cos[half + i] = c;
        sin[i] = s;
        sin[half + i] = s;
    }
    (cos, sin)
}

/// Which of the three M-RoPE positions (0 = T, 1 = H, 2 = W) frequency `i`
/// of `0..rotary_dim / 2` takes.
///
/// `Qwen4MoeTextRotaryEmbedding.recomposition_frequencies`, interleaved: T
/// everywhere, then H at `1, 4, 7, ..` below `3 * section[1]` and W at
/// `2, 5, 8, ..` below `3 * section[2]`.  Not interleaved (Qwen2-VL): the
/// sections are consecutive runs of T, H, W.
pub fn mrope_axis(cfg: &TextConfig, i: usize) -> usize {
    let Some(sec) = cfg.rope_parameters.mrope_section.as_deref() else { return 0 };
    if sec.len() != 3 {
        return 0;
    }
    if cfg.rope_parameters.mrope_interleaved {
        if i % 3 == 1 && i < 3 * sec[1] {
            1
        } else if i % 3 == 2 && i < 3 * sec[2] {
            2
        } else {
            0
        }
    } else if i < sec[0] {
        0
    } else if i < sec[0] + sec[1] {
        1
    } else {
        2
    }
}

/// cos/sin rows (`[n, rotary_dim]` each, row-major) for tokens at 3-D
/// positions `(t, h, w)`, computed exactly like the plain table: each
/// frequency's angle is `position as f32 * inv_freq` with the position its
/// axis selects.  For `t == h == w == p` this is row `p` of the table.
pub fn mrope_rows(cfg: &TextConfig, pos: &[[i64; 3]]) -> (Vec<f32>, Vec<f32>) {
    let rotary_dim = cfg.rotary_dim();
    let half = rotary_dim / 2;
    let theta = cfg.rope_parameters.rope_theta;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| {
            let e = (2 * i) as f64 / rotary_dim as f64;
            (1.0 / theta.powf(e)) as f32
        })
        .collect();
    let axis: Vec<usize> = (0..half).map(|i| mrope_axis(cfg, i)).collect();
    let mut cos = vec![0f32; pos.len() * rotary_dim];
    let mut sin = vec![0f32; pos.len() * rotary_dim];
    for (r, p) in pos.iter().enumerate() {
        for i in 0..half {
            let angle = p[axis[i]] as f32 * inv_freq[i];
            let (s, c) = angle.sin_cos();
            cos[r * rotary_dim + i] = c;
            cos[r * rotary_dim + half + i] = c;
            sin[r * rotary_dim + i] = s;
            sin[r * rotary_dim + half + i] = s;
        }
    }
    (cos, sin)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The checkpoint's text config.  A missing or unparsable one fails the
    /// test: `Config::load` names the `config.json` it could not read.
    fn cfg() -> TextConfig {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/qwen4-35b-a3b");
        tenyak_model::Config::load(&dir).expect("models/qwen4-35b-a3b/config.json").text_config
    }

    #[test]
    fn interleaved_mrope_takes_h_and_w_every_third_frequency() {
        let c = cfg();
        assert_eq!(c.rotary_dim(), 64);
        let axes: Vec<usize> = (0..32).map(|i| mrope_axis(&c, i)).collect();
        assert_eq!(axes.iter().filter(|&&a| a == 1).count(), 11);
        assert_eq!(axes.iter().filter(|&&a| a == 2).count(), 10);
        assert_eq!(&axes[..7], &[0, 1, 2, 0, 1, 2, 0]);
        // above 3 * 10 only T and H remain: 30 is T, 31 is H
        assert_eq!(&axes[29..], &[2, 0, 1]);
    }

    #[test]
    fn explicit_specs_reject_overflow() {
        assert!(RopeTable::specs_for(16, usize::MAX, 0).is_err());
        assert!(RopeTable::specs_for(usize::MAX - 1, 2, 1).is_err());
        assert!(RopeTable::specs_for(16, 1, 1).is_ok());
    }

    #[test]
    fn equal_positions_give_the_plain_row() {
        let c = cfg();
        for p in [0usize, 1, 7, 300, 8191] {
            let (cos, sin) = mrope_rows(&c, &[[p as i64; 3]]);
            let (c0, s0) = rope_row(&c, p);
            assert_eq!(cos, c0);
            assert_eq!(sin, s0);
        }
        // and differing ones are not
        let (a, _) = mrope_rows(&c, &[[5, 6, 7]]);
        let (b, _) = rope_row(&c, 5);
        assert_ne!(a, b);
        assert_eq!(a[0], b[0]);
    }
}
