//! Shared helpers for the kernel test binaries: deterministic random data,
//! bf16 round-tripping, host<->device transfers, and a comparison that reports
//! the max absolute error against a reference.

use crate::{bf16_to_f32, f32_to_bf16, DeviceBuf};

/// Deterministic uniform values in [-1, 1) from splitmix64.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
    pub fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.unit()).collect()
    }
}

pub fn to_bf16(v: &[f32]) -> Vec<u16> {
    v.iter().map(|x| f32_to_bf16(*x)).collect()
}

/// Round-trip through bf16 so a CPU reference sees exactly what the GPU sees.
pub fn round_bf16(v: &[f32]) -> Vec<f32> {
    v.iter().map(|x| bf16_to_f32(f32_to_bf16(*x))).collect()
}

pub fn upload(v: &[f32]) -> DeviceBuf {
    let bits = to_bf16(v);
    let buf = DeviceBuf::new(bits.len() * 2).expect("alloc");
    buf.copy_from_host(&bits).expect("h2d");
    buf
}

pub fn download(buf: &DeviceBuf, n: usize) -> Vec<f32> {
    let mut bits = vec![0u16; n];
    buf.copy_to_host(&mut bits).expect("d2h");
    bits.into_iter().map(bf16_to_f32).collect()
}

pub fn download_i32(buf: &DeviceBuf, n: usize) -> Vec<i32> {
    let mut v = vec![0i32; n];
    buf.copy_to_host(&mut v).expect("d2h");
    v
}

pub fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

pub fn compare(name: &str, got: &[f32], want: &[f32]) -> bool {
    assert_eq!(got.len(), want.len(), "{name}: length mismatch");
    let mut max_abs = 0f32;
    let mut scale = 0f32;
    for (g, w) in got.iter().zip(want) {
        max_abs = max_abs.max((g - w).abs());
        scale = scale.max(w.abs());
    }
    // bf16 keeps 8 significand bits, so one rounding is ~2^-9 relative; allow a
    // few roundings on top of the reference's own magnitude.
    let ok = max_abs <= 0.02 * scale.max(1.0);
    println!(
        "{:<34} max_abs_err {:>10.3e}  max|ref| {:>10.3e}  {}",
        name,
        max_abs,
        scale,
        if ok { "ok" } else { "FAIL" }
    );
    ok
}
