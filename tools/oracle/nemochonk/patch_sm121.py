"""Send sm_12x down the fork's SM90 routes: Humming experts, Triton sparse MQA.

Changes which kernels run, not the model. Fails if a patched line has moved.
"""

import os

import vllm

ROOT = os.path.join(os.path.dirname(vllm.__file__), "models/mistral/mistral_large5/nvidia")
SM90 = "current_platform.is_device_capability(90)"
SM90_OR_12X = f"({SM90} or current_platform.is_device_capability_family(120))"


def patch(name: str, old: str, new: str) -> None:
    path = os.path.join(ROOT, name)
    with open(path) as f:
        src = f.read()
    if src.count(old) != 1:
        raise SystemExit(f"{name}: expected one match, found {src.count(old)}: {old!r}")
    with open(path, "w") as f:
        f.write(src.replace(old, new))


patch("sparse_mqa.py", "capability.major in (9, 10)", "capability.major in (9, 10, 12)")
patch(
    "mxfp4_routed_experts.py",
    f"if {SM90}:\n                if self.packed_routed_experts:",
    f"if {SM90_OR_12X}:\n                if self.packed_routed_experts:",
)
patch("moe.py", f"and {SM90}\n        ):\n            moe_config.moe_backend", f"and {SM90_OR_12X}\n        ):\n            moe_config.moe_backend")
