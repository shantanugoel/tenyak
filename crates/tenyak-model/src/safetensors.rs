//! Minimal safetensors reader: header parsing over an `mmap`.

use std::collections::HashMap;

use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    BF16,
    F16,
    F32,
    F64,
    I8,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    Bool,
    /// OCP FP8 E4M3 ("E4M3FN": no infinities, 0x7f/0xff are NaN).
    F8E4M3,
    /// OCP FP8 E5M2.
    F8E5M2,
    Other,
}

impl Dtype {
    pub fn parse(s: &str) -> Self {
        match s {
            "BF16" => Dtype::BF16,
            "F16" => Dtype::F16,
            "F32" => Dtype::F32,
            "F64" => Dtype::F64,
            "I8" => Dtype::I8,
            "I32" => Dtype::I32,
            "I64" => Dtype::I64,
            "U8" => Dtype::U8,
            "U16" => Dtype::U16,
            "U32" => Dtype::U32,
            "U64" => Dtype::U64,
            "BOOL" => Dtype::Bool,
            "F8_E4M3" => Dtype::F8E4M3,
            "F8_E5M2" => Dtype::F8E5M2,
            _ => Dtype::Other,
        }
    }
    pub fn bytes(self) -> usize {
        match self {
            Dtype::BF16 | Dtype::F16 | Dtype::U16 => 2,
            Dtype::F32 | Dtype::I32 | Dtype::U32 => 4,
            Dtype::F64 | Dtype::I64 | Dtype::U64 => 8,
            Dtype::I8 | Dtype::U8 | Dtype::Bool | Dtype::F8E4M3 | Dtype::F8E5M2 | Dtype::Other => 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Byte range relative to the start of the data section.
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone)]
pub struct ShardHeader {
    /// Offset of the data section within the file.
    pub data_start: usize,
    pub tensors: HashMap<String, TensorMeta>,
}

impl ShardHeader {
    pub fn parse(file: &[u8]) -> Result<Self, String> {
        if file.len() < 8 {
            return Err("file too small for safetensors header".into());
        }
        let n = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        if 8 + n > file.len() {
            return Err(format!("header length {n} exceeds file size {}", file.len()));
        }
        let json: Value = serde_json::from_slice(&file[8..8 + n])
            .map_err(|e| format!("bad safetensors header JSON: {e}"))?;
        let obj = json
            .as_object()
            .ok_or_else(|| "safetensors header is not an object".to_string())?;

        let mut tensors = HashMap::new();
        for (name, v) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = v
                .get("dtype")
                .and_then(|d| d.as_str())
                .ok_or_else(|| format!("{name}: missing dtype"))?;
            let shape: Vec<usize> = v
                .get("shape")
                .and_then(|s| s.as_array())
                .ok_or_else(|| format!("{name}: missing shape"))?
                .iter()
                .map(|x| x.as_u64().unwrap_or(0) as usize)
                .collect();
            let offs = v
                .get("data_offsets")
                .and_then(|s| s.as_array())
                .ok_or_else(|| format!("{name}: missing data_offsets"))?;
            if offs.len() != 2 {
                return Err(format!("{name}: data_offsets must have 2 entries"));
            }
            let start = offs[0].as_u64().unwrap_or(0) as usize;
            let end = offs[1].as_u64().unwrap_or(0) as usize;
            tensors.insert(
                name.clone(),
                TensorMeta {
                    dtype: Dtype::parse(dtype),
                    shape,
                    start,
                    end,
                },
            );
        }
        Ok(Self {
            data_start: 8 + n,
            tensors,
        })
    }
}
