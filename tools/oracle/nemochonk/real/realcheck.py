"""Teacher-forced check of tiny.py's math on real weights against captures of Mistral's fork."""
import importlib.util, json, sys, torch
from safetensors import safe_open
torch.set_num_threads(8); torch.set_grad_enabled(False)
TINY, MODEL, CAP = sys.argv[1:4]
sp = importlib.util.spec_from_file_location("tiny", TINY); T = importlib.util.module_from_spec(sp); sys.modules["tiny"] = T; sp.loader.exec_module(T)
par = json.load(open(f"{MODEL}/params.json"))
T.HIDDEN_SIZE, T.VOCAB_SIZE, T.INDEX_TOPK, T.MOE_EXPERTS = 3072, 262144, 2048, 512
T.DENSE_INTER, T.EXPERT_INTER, T.EXPERT_LATENT = 12288, 4096, 768
idx = json.load(open(f"{MODEL}/consolidated.safetensors.index.json"))["weight_map"]
files = {}
def raw(n):
    f = idx[n]; files.setdefault(f, safe_open(f"{MODEL}/{f}", "pt")); return files[f].get_tensor(n)
class W(dict):
    def __missing__(s, k): s[k] = raw(k); return s[k]
    def __contains__(s, k): return k in idx
class Dq(dict):
    def __init__(s, t): s.t = t
    def __missing__(s, k): s[k] = T.quantize_weight_mxfp8(s.t[k], s.t[k.replace(".weight", ".qscale_weight")])[1]; return s[k]
class Ex:
    def __init__(s, t, p, w): s.t, s.p, s.w = t, p, w
    def __getitem__(s, e): n = f"{s.p}experts.{e}.{s.w}.weight"; return T.mxfp4_decode(raw(n), raw(n + "_scale"))
class Exs(dict):
    def __init__(s, t): s.t = t
    def __missing__(s, p): s[p] = (Ex(s.t, p, "w1"), Ex(s.t, p, "w2")); return s[p]
m = object.__new__(T.TinyOracleModel)
m.t = W(); m.params = par; m.mode = "served"; m.served = True; m.act_dtype = torch.bfloat16
pat = next(v for v in [par.get("hybrid_layer_pattern")] + [x.get("hybrid_layer_pattern") for x in par.values() if isinstance(x, dict)] if v)
m.blocks = T.build_block_specs(pat); m.h = 3072; m.vocab = 262144
m.q_dim, m.k_dim, m.v_dim = 3072, 9216, 4608; m.qkv_dim = 16896; m.sparse_q_dim, m.sparse_kv_dim = 4096, 256
m.fp8_dq = Dq(m.t); m.experts_dq = Exs(m.t); m._stack_cache = {}
cap = safe_open(f"{CAP}/text600.safetensors", "pt")
g = lambda n: cap.get_tensor("call0." + n)
def cmp(name, a, b):
    a, b = a.float(), b.float(); d = (a - b)
    print(f"{name:34s} rel L2 {float(d.norm()/b.norm()):.2e}  exact {float((a==b).float().mean())*100:6.2f}%  cos {float(torch.nn.functional.cosine_similarity(a.flatten(),b.flatten(),0)):.7f}", flush=True)
st = m.init_trunk_caches()
def read(streams, L, what): return m._wide_read(streams.reshape(-1, 3, 3072), *what(L))[1]
att = lambda L: (f"layers.{L}.attention_connection.reader.read_logit", f"layers.{L}.attention_norm.weight")
sc = lambda L: (f"layers.{L}.shortcut_moe_reader.read_logit", f"layers.{L}.shortcut_moe_pre_norm.weight")
for b in (0, 3, 4, 39):
    s = m.blocks[b]; L, F = s.mixer_layer, s.ffn_layer
    n = cap.get_tensor("call0.block%d.mixer.out" % b)
    ids = json.load(open(f"{CAP}/text600.json"))["prompt_ids"]
    prev = g(f"block{b-1}.out.0").reshape(-1, 3, 3072) if b else m.t["tok_embeddings.weight"][torch.tensor(ids)].unsqueeze(1).repeat(1, 3, 1)
    inp = g(f"block{b}.mixer.in.1") if s.mixer_type == "gdp" else g(f"block{b}.mixer.in.normed_hidden_states")
    cmp(f"block{b} {s.mixer_type}/{s.ffn_type} mixer read", read(prev, L, att), inp)
    if s.mixer_type == "gdp": out = m._gdp_forward(s, inp, st[b], None, "")
    else: out = m._sparse_forward(s, inp, st[b], None, "", "", True, True)
    cmp(f"block{b} mixer out", out, n)
    mid = m._wide_write(prev, n, None, f"layers.{L}.attention_connection.writer.write_logit", f"layers.{L}.attention_connection.writer.discount.retention_logit")
    ff = m._wide_read(mid, f"layers.{F}.ffn_connection.reader.read_logit", f"layers.{F}.ffn_norm.weight")[1]
    if s.ffn_type == "dense":
        upd, ext = m._clamped_ffn(ff, f"layers.{F}.ffn.ffn.", 12288), None
        cmp(f"block{b} dense out", upd, g(f"block{b}.ffn.out"))
    else:
        p = f"layers.{F}."; x = read(prev, L, sc)
        lg = m._linear_bf16(x, p + "gate.weight", out_f32=True); cmp(f"block{b} router logits", lg, g(f"block{b}.gate.out.0"))
        _, ti, tw = m._route(lg, p); ri = m._linear_bf16(x, p + "routed_expert_down_proj.weight"); cmp(f"block{b} latent in", ri, g(f"block{b}.experts.in.0"))
        ci = g(f"block{b}.experts.in.0")
        q = T.mxfp8_round_activation
        for tag, f in (("bf16 inputs", lambda v: v), ("FP8 inputs", q)):
            T.mxfp8_round_activation = f; ls, _ = m._experts_forward(p, ci, ti, tw); T.mxfp8_round_activation = q
            cmp(f"block{b} experts, {tag}", ls.bfloat16(), g(f"block{b}.experts.out"))
        _, rt = m._experts_forward(p, ci, ti, tw); rc = g(f"block{b}.routed_expert_up_proj.out.0")
        sh = m._clamped_ffn(ff, p + "shared_experts.", 4096); cmp(f"block{b} shared out", sh, g(f"block{b}.shared_experts.out"))
        upd, ext = g(f"block{b}.shared_experts.out"), rc
    new = m._wide_write(mid, upd, ext, f"layers.{F}.ffn_connection.writer.write_logit", f"layers.{F}.ffn_connection.writer.discount.retention_logit")
    cmp(f"block{b} streams out", new.reshape(-1, 9216), g(f"block{b}.out.0"))
    m._stack_cache.clear(); m.fp8_dq.clear()
fh = m._wide_read(g("block39.out.0").reshape(-1, 3, 3072), "wide_residual_readout.read_logit", "norm.weight")[1][-1:]
cmp("final hidden (last row)", fh, g("final_hidden")); lo = m._head_logits(fh); cmp("logits", lo, g("logits")); print("argmax", int(lo.argmax()), int(g("logits").argmax()))
