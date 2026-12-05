"""How far does the oracle's own bf16 run sit from its fp32 run on the logits and
the indexer selection?  This is the noise floor the engine's bf16 output has to
be judged against."""

import numpy as np
from safetensors import safe_open

bf = safe_open("tmp/oracle/tiny-bf16/forward_seq48.safetensors", "np")
fp = safe_open("tmp/oracle/tiny-fp32/forward_seq48.safetensors", "np")

for name in ["logits", "final_hidden_state", "layer.3.hidden_out", "qsa.3.keys"]:
    try:
        a = bf.get_tensor(name).astype(np.float32).reshape(-1)
        b = fp.get_tensor(name).astype(np.float32).reshape(-1)
    except Exception as e:
        print(f"{name:24s} missing ({e})")
        continue
    d = np.abs(a - b)
    scale = np.abs(b).max()
    print(
        f"{name:24s} oracle bf16 vs fp32: max_abs {d.max():.3e}  scale {scale:.3e}  "
        f"rel {d.max()/scale:.4f}  differing {int((d>0).sum())}/{d.size}"
    )

# greedy token from each
lb = bf.get_tensor("logits").astype(np.float32).reshape(48, -1)
lf = fp.get_tensor("logits").astype(np.float32).reshape(48, -1)
print()
print("greedy last token: bf16 %d   fp32 %d" % (lb[-1].argmax(), lf[-1].argmax()))
print("rows where the greedy token differs between oracle bf16 and fp32: %d/48"
      % int((lb.argmax(1) != lf.argmax(1)).sum()))
