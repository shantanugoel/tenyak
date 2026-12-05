"""Dump the oracle's own `pixel_values` / `grid_thw` from the safetensors golden
to raw little-endian f32 / i64 so imgproccheck can read them without a
safetensors dependency."""
import json
import numpy as np
from safetensors import safe_open

OUT = "refdata/imgproc-work"
with safe_open("refdata/oracle/vision/vision_sdpa.safetensors", framework="pt", device="cpu") as f:
    pv = f.get_tensor("pixel_values").numpy().astype(np.float32)
    grid = f.get_tensor("grid_thw").numpy().astype(np.int64)
pv.tofile(f"{OUT}/oracle_golden.pv.f32")
grid.tofile(f"{OUT}/oracle_golden.grid.i64")
print("pixel_values", pv.shape, pv.dtype, "->", f"{OUT}/oracle_golden.pv.f32")
print("grid_thw", grid.tolist(), "->", f"{OUT}/oracle_golden.grid.i64")
m = json.load(open("refdata/oracle/vision/manifest.json"))
print("manifest grid_thw", m["grid_thw"], "num_patches", m["num_patches"])
