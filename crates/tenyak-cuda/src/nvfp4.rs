//! NVFP4 KV-cache quantisation: thin wrappers over `kernels/tenyak_nvfp4.cu`
//! plus the host-side reference the test harness compares against bit for bit.
//!
//! The format and the memory layout are documented at the top of
//! `kernels/tenyak_nvfp4.cu`. In short: bf16 `[rows, dim]` -> two planes,
//! `q: u8 [rows, dim/2]` (two E2M1 nibbles per byte, low nibble = even
//! element) and `s: u8 [rows, dim/blk]` (one E4M3 micro-scale per `blk`
//! elements), with `blk = 16` the NVFP4 convention.

use std::os::raw::{c_int, c_void};

use crate::{CudaResult, Stream};

/// Scale dtype codes shared with the kernel.
pub const SCALE_E4M3: i32 = 0;
pub const SCALE_FP16: i32 = 1;
pub const SCALE_BF16: i32 = 2;

pub fn scale_dtype_bytes(scale_dtype: i32) -> usize {
    match scale_dtype {
        SCALE_E4M3 => 1,
        _ => 2,
    }
}

pub fn scale_dtype_name(scale_dtype: i32) -> &'static str {
    match scale_dtype {
        SCALE_E4M3 => "e4m3",
        SCALE_FP16 => "fp16",
        _ => "bf16",
    }
}

extern "C" {
    fn ty_nvfp4_quantize(
        x: *const c_void,
        q: *mut c_void,
        s: *mut c_void,
        rows: usize,
        dim: c_int,
        blk: c_int,
        scale_dtype: c_int,
        global_scale: f32,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nvfp4_dequantize(
        q: *const c_void,
        s: *const c_void,
        out: *mut c_void,
        rows: usize,
        dim: c_int,
        blk: c_int,
        scale_dtype: c_int,
        global_scale: f32,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nvfp4_bytes(rows: usize, dim: c_int, blk: c_int, scale_dtype: c_int) -> usize;
}

fn check(rc: c_int) -> CudaResult<()> {
    if rc != 0 {
        return Err(rc);
    }
    Ok(())
}

/// Quantise a bf16 `[rows, dim]` tensor into the `q` and `s` planes.
///
/// # Safety
/// `x` must be `rows*dim` bf16, `q` `rows*dim/2` bytes and `s`
/// `rows*dim/blk*scale_dtype_bytes(scale_dtype)` bytes, all device pointers.
#[allow(clippy::too_many_arguments)]
pub unsafe fn quantize_raw(
    stream: &Stream,
    x: *const c_void,
    q: *mut c_void,
    s: *mut c_void,
    rows: usize,
    dim: usize,
    blk: usize,
    scale_dtype: i32,
    global_scale: f32,
) -> CudaResult<()> {
    check(ty_nvfp4_quantize(
        x,
        q,
        s,
        rows,
        dim as c_int,
        blk as c_int,
        scale_dtype,
        global_scale,
        stream.as_ptr(),
    ))
}

/// # Safety
/// Same buffer contract as [`quantize_raw`], with `out` `rows*dim` bf16.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dequantize_raw(
    stream: &Stream,
    q: *const c_void,
    s: *const c_void,
    out: *mut c_void,
    rows: usize,
    dim: usize,
    blk: usize,
    scale_dtype: i32,
    global_scale: f32,
) -> CudaResult<()> {
    check(ty_nvfp4_dequantize(
        q,
        s,
        out,
        rows,
        dim as c_int,
        blk as c_int,
        scale_dtype,
        global_scale,
        stream.as_ptr(),
    ))
}

/// Bytes occupied by the `q` plane.
pub fn q_bytes(rows: usize, dim: usize) -> usize {
    rows * dim / 2
}

/// Bytes occupied by the `s` plane.
pub fn s_bytes(rows: usize, dim: usize, blk: usize, scale_dtype: i32) -> usize {
    rows * (dim / blk) * scale_dtype_bytes(scale_dtype)
}

/// Total bytes of a quantised `[rows, dim]` tensor, computed by the kernel's
/// own helper so host and device cannot disagree.
pub fn packed_bytes(rows: usize, dim: usize, blk: usize, scale_dtype: i32) -> usize {
    unsafe { ty_nvfp4_bytes(rows, dim as c_int, blk as c_int, scale_dtype) }
}

// --------------------------------------------------------------- host model
//
// Transcribed from the device functions in `kernels/tenyak_nvfp4.cu`. The
// harness requires the GPU's packed bytes and scales to equal these bit for
// bit, so there is no tolerance anywhere in this file.

/// E2M1 magnitude grid: 0 0.5 1 1.5 2 3 4 6.
pub const E2M1_GRID: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Signed value of a full 4-bit E2M1 code (sign in bit 3).
pub fn e2m1_value(code: u32) -> f32 {
    let mag = E2M1_GRID[(code & 7) as usize];
    if code & 8 != 0 {
        -mag
    } else {
        mag
    }
}

/// Round-to-nearest-even onto the E2M1 grid, saturating; returns a 4-bit code.
/// Mirrors `e2m1_code` in the kernel, which in turn matches
/// `cvt.rn.satfinite.e2m1x2.f32` (verified in kernels/tests/test_nvfp4_mma.cu).
pub fn e2m1_code(v: f32) -> u32 {
    if v.is_nan() {
        return 7;
    }
    let sign = (v.to_bits() >> 31) & 1;
    let a = v.abs();
    let mag = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    (sign << 3) | mag
}

/// fp32 -> E4M3 (OCP E4M3FN), round-to-nearest-even, saturating.
pub fn f32_to_e4m3(x: f32) -> u8 {
    let sign = ((x.to_bits() >> 31) & 1) as u8;
    let ax = x.abs();
    if ax == 0.0 {
        return sign << 7;
    }
    // NaN canonicalises to +NaN (0x7f), matching cvt.rn.satfinite.e4m3x2.f32.
    if ax.is_nan() {
        return 0x7f;
    }
    if !(ax <= 448.0) {
        return (sign << 7) | 0x7e;
    }
    if ax < 0.015625 {
        // Subnormal region, grid step 2^-9.  f32::round_ties_even is RNE.
        let q = (ax * 512.0).round_ties_even() as u32;
        return (sign << 7) | (q as u8);
    }
    // ax = f * 2^ex with f in [1, 2)
    let (m, e) = frexp(ax);
    let f = m * 2.0;
    let mut ri = (f * 8.0).round_ties_even() as i32;
    let mut ex = e - 1;
    if ri == 16 {
        ri = 8;
        ex += 1;
    }
    if ex > 8 {
        return (sign << 7) | 0x7e;
    }
    (sign << 7) | (((ex + 7) as u8) << 3) | ((ri - 8) as u8)
}

pub fn e4m3_to_f32(v: u8) -> f32 {
    let sign = (v >> 7) & 1;
    let e = ((v >> 3) & 0xf) as i32;
    let m = (v & 7) as i32;
    let val = if e == 0 {
        m as f32 / 512.0
    } else if e == 15 && m == 7 {
        f32::NAN
    } else {
        (1.0 + m as f32 * 0.125) * exp2i(e - 7)
    };
    if sign == 1 {
        -val
    } else {
        val
    }
}

/// fp32 -> fp16, round-to-nearest-even (mirrors `__float2half`).
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        // inf / nan
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00; // overflow -> inf (no saturation in __float2half)
    }
    if e <= 0 {
        if e < -10 {
            return sign; // underflow to zero
        }
        // subnormal fp16: value = man_full * 2^-24 with 10 mantissa bits kept
        let full = man | 0x80_0000; // 24-bit significand
        let shift = (14 - e) as u32; // 24 -> 10 bits, plus the extra e deficit
        let half = 1u32 << (shift - 1);
        let q = (full + half) >> shift;
        return sign | (q as u16);
    }
    let half = 1u32 << 12;
    let mut q = man + half;
    let mut e2 = e;
    if q >= 0x80_0000 {
        q >>= 1;
        e2 += 1;
        if e2 >= 0x1f {
            return sign | 0x7c00;
        }
    }
    sign | ((e2 as u16) << 10) | ((q >> 13) as u16)
}

pub fn f16_to_f32(v: u16) -> f32 {
    let sign = ((v >> 15) & 1) as u32;
    let e = ((v >> 10) & 0x1f) as i32;
    let m = (v & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            sign << 31
        } else {
            // subnormal: m * 2^-24
            let mut mm = m;
            let mut ee = -1i32;
            while mm & 0x400 == 0 {
                mm <<= 1;
                ee -= 1;
            }
            let mant = (mm & 0x3ff) << 13;
            (sign << 31) | (((ee + 15 + 112) as u32) << 23) | mant
        }
    } else if e == 0x1f {
        (sign << 31) | 0x7f80_0000 | (m << 13)
    } else {
        (sign << 31) | (((e - 15 + 127) as u32) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

fn exp2i(e: i32) -> f32 {
    f32::from_bits(((e + 127) as u32) << 23)
}

/// `x = m * 2^e` with `m` in `[0.5, 1)`, matching `frexpf`.
fn frexp(x: f32) -> (f32, i32) {
    let b = x.to_bits();
    let mut e = ((b >> 23) & 0xff) as i32;
    if e == 0 {
        // subnormal: normalise
        let mut v = x;
        let mut n = 0i32;
        while v.abs() < 0.5 {
            v *= 2.0;
            n += 1;
        }
        return (v, -n);
    }
    e -= 126;
    let m = f32::from_bits((b & 0x807f_ffff) | 0x3f00_0000);
    (m, e)
}

/// Round a scale to `scale_dtype`; returns the stored bits and the effective
/// fp32 value (before the global scale).
pub fn round_scale(s: f32, scale_dtype: i32) -> (u16, f32) {
    match scale_dtype {
        SCALE_E4M3 => {
            let mut c = f32_to_e4m3(s);
            if c == 0 {
                c = 1;
            }
            (c as u16, e4m3_to_f32(c))
        }
        SCALE_FP16 => {
            let mut h = f32_to_f16(s);
            if h == 0 {
                h = 1;
            }
            (h, f16_to_f32(h))
        }
        _ => {
            let mut h = crate::f32_to_bf16(s);
            if h == 0 {
                h = 1;
            }
            (h, crate::bf16_to_f32(h))
        }
    }
}

/// Host reference for the quantise kernel: returns `(q, s_bits)`.
pub fn quantize_ref(
    x: &[f32],
    rows: usize,
    dim: usize,
    blk: usize,
    scale_dtype: i32,
    global_scale: f32,
) -> (Vec<u8>, Vec<u16>) {
    assert_eq!(x.len(), rows * dim);
    let bpr = dim / blk;
    let mut q = vec![0u8; rows * dim / 2];
    let mut s = vec![0u16; rows * bpr];
    for r in 0..rows {
        for b in 0..bpr {
            let base = r * dim + b * blk;
            let amax = x[base..base + blk]
                .iter()
                .fold(0f32, |a, v| a.max(v.abs()));
            // `g` divides before the rounding, matching the kernel.
            let (bits, s_q) = round_scale(amax / (6.0 * global_scale), scale_dtype);
            s[r * bpr + b] = bits;
            let s_eff = s_q * global_scale;
            for i in (0..blk).step_by(2) {
                let lo = e2m1_code(x[base + i] / s_eff);
                let hi = e2m1_code(x[base + i + 1] / s_eff);
                q[r * (dim / 2) + b * (blk / 2) + i / 2] = (lo | (hi << 4)) as u8;
            }
        }
    }
    (q, s)
}

/// Host reference for the dequantise kernel. The product of an E2M1 magnitude
/// and the scale is exactly representable in bf16, so this is not a second
/// rounding.
pub fn dequantize_ref(
    q: &[u8],
    s: &[u16],
    rows: usize,
    dim: usize,
    blk: usize,
    scale_dtype: i32,
    global_scale: f32,
) -> Vec<f32> {
    let bpr = dim / blk;
    let mut out = vec![0f32; rows * dim];
    for r in 0..rows {
        for b in 0..bpr {
            let s_q = match scale_dtype {
                SCALE_E4M3 => e4m3_to_f32(s[r * bpr + b] as u8),
                SCALE_FP16 => f16_to_f32(s[r * bpr + b]),
                _ => crate::bf16_to_f32(s[r * bpr + b]),
            };
            let s_eff = s_q * global_scale;
            for i in (0..blk).step_by(2) {
                let byte = q[r * (dim / 2) + b * (blk / 2) + i / 2];
                out[r * dim + b * blk + i] = e2m1_value((byte & 0xf) as u32) * s_eff;
                out[r * dim + b * blk + i + 1] = e2m1_value(((byte >> 4) & 0xf) as u32) * s_eff;
            }
        }
    }
    out
}

// ---------------------------------------------------------- engine geometry

/// Bytes per token of the QSA KV cache in the layout above, for the real model
/// geometry (10 full-attention layers, 2 KV heads, head_dim 256, K and V).
pub fn kv_bytes_per_token(blk: usize, scale_dtype: i32, n_full: usize, nkv: usize, hd: usize) -> usize {
    let elems = n_full * nkv * hd * 2;
    elems / 2 + elems / blk * scale_dtype_bytes(scale_dtype)
}

/// Bytes per token of the pooled indexer keys, which stay bf16.
pub const INDEXER_BYTES_PER_TOKEN: usize = 10 * 128 * 2 / 4;
