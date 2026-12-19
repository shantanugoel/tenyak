//! Shared device/golden read and bit-equality helpers for the NemoChonk
//! forwardcheck drivers.

use std::ffi::c_void;

use tenyak_cuda::bf16_to_f32;

use crate::golden::Golden;

/// Copy `count` values of `T` from a device pointer.
pub(super) fn read_device<T: Copy + Default>(ptr: *const c_void, count: usize) -> Vec<T> {
    let mut out = vec![T::default(); count];
    let rc = unsafe {
        tenyak_cuda::device_to_host(out.as_mut_ptr().cast(), ptr, count * size_of::<T>())
    };
    assert_eq!(rc, 0, "device_to_host");
    out
}

/// A golden's raw BF16 tensor widened to f32.
pub(super) fn raw_bf16(g: &Golden, name: &str) -> Vec<f32> {
    g.raw(name)
        .unwrap()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
        .collect()
}

/// Exact f32 bit equality (NaNs with the same bits compare equal).
pub(super) fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.iter()
        .map(|v| v.to_bits())
        .eq(b.iter().map(|v| v.to_bits()))
}
