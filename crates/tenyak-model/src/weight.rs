//! Quantized and unquantized weight matrix handles (`Copy`, allocation-free).

use crate::safetensors::Dtype;

pub type TensorId = usize;

/// Quantization / storage format of a [`WeightMatrix`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantFormat {
    Bf16,
    F32,
    Fp8Block128 {
        scale: TensorId,
    },
    Nvfp4 {
        scale: TensorId,
        amax: TensorId,
        denom: TensorId,
    },
    Mxfp4 {
        scale: TensorId,
    },
    Mxfp8 {
        scale: TensorId,
    },
}

impl QuantFormat {
    /// Companion tensor ids (`scale`, `amax`, `denom`) required by this format,
    /// without heap allocation.
    pub const fn companion_ids(self) -> [Option<TensorId>; 3] {
        match self {
            QuantFormat::Bf16 | QuantFormat::F32 => [None, None, None],
            QuantFormat::Fp8Block128 { scale } | QuantFormat::Mxfp8 { scale } | QuantFormat::Mxfp4 { scale } => {
                [Some(scale), None, None]
            }
            QuantFormat::Nvfp4 { scale, amax, denom } => [Some(scale), Some(amax), Some(denom)],
        }
    }

    /// Expected storage dtype of the primary data tensor.
    pub const fn data_dtype(self) -> Dtype {
        match self {
            QuantFormat::Bf16 => Dtype::BF16,
            QuantFormat::F32 => Dtype::F32,
            QuantFormat::Fp8Block128 { .. } | QuantFormat::Mxfp8 { .. } => Dtype::F8E4M3,
            QuantFormat::Nvfp4 { .. } | QuantFormat::Mxfp4 { .. } => Dtype::U8,
        }
    }
}

/// Lightweight handle to a weight tensor and its quantization companions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightMatrix {
    pub data: TensorId,
    pub format: QuantFormat,
}

impl WeightMatrix {
    pub const fn new(data: TensorId, format: QuantFormat) -> Self {
        Self { data, format }
    }

    pub const fn bf16(data: TensorId) -> Self {
        Self {
            data,
            format: QuantFormat::Bf16,
        }
    }

    pub const fn f32(data: TensorId) -> Self {
        Self {
            data,
            format: QuantFormat::F32,
        }
    }

    pub const fn data_id(self) -> TensorId {
        self.data
    }

    pub const fn companion_ids(self) -> [Option<TensorId>; 3] {
        self.format.companion_ids()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_matrix_is_copy_and_allocation_free() {
        fn assert_copy<T: Copy + Eq>() {}
        assert_copy::<WeightMatrix>();
        assert_copy::<QuantFormat>();

        let bf16 = WeightMatrix::bf16(3);
        let bf16_copy = bf16;
        assert_eq!(bf16, bf16_copy);
        assert_eq!(bf16.data_id(), 3);
        assert_eq!(bf16.companion_ids(), [None, None, None]);
        assert_eq!(bf16.format.data_dtype(), Dtype::BF16);

        let f32w = WeightMatrix::f32(5);
        assert_eq!(f32w.companion_ids(), [None, None, None]);
        assert_eq!(f32w.format.data_dtype(), Dtype::F32);

        let fp8 = WeightMatrix::new(10, QuantFormat::Fp8Block128 { scale: 11 });
        assert_eq!(fp8.data_id(), 10);
        assert_eq!(fp8.companion_ids(), [Some(11), None, None]);
        assert_eq!(fp8.format.data_dtype(), Dtype::F8E4M3);

        let mxfp8 = WeightMatrix::new(20, QuantFormat::Mxfp8 { scale: 21 });
        assert_eq!(mxfp8.data_id(), 20);
        assert_eq!(mxfp8.companion_ids(), [Some(21), None, None]);
        assert_eq!(mxfp8.format.data_dtype(), Dtype::F8E4M3);

        let nvfp4 = WeightMatrix::new(
            30,
            QuantFormat::Nvfp4 {
                scale: 31,
                amax: 32,
                denom: 33,
            },
        );
        assert_eq!(nvfp4.data_id(), 30);
        assert_eq!(nvfp4.companion_ids(), [Some(31), Some(32), Some(33)]);
        assert_eq!(nvfp4.format.data_dtype(), Dtype::U8);
    }
}
