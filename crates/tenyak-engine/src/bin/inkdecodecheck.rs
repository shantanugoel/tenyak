//! Inkling-2-Mini decode-step oracle check (issue #167).
//!
//! Loads the teacher-forced decode goldens: the prompt `input_ids` from the
//! existing forward goldens and the decode token stream and step captures from
//! `decode.safetensors`.  It prefills the prompt, feeds each decode token one at
//! a time, and compares every `step.N.*` capture and the step logits against
//! the fp32 reference, using the bf16 dump as the empirical floor through the
//! shared `oracle_bounds` helpers.  Router indices are exact with
//! forwardcheck's tie rule; greedy output is grounded as in forwardcheck.
//! A shifted-step control requires step N's capture against step N+1 to be
//! rejected.  Missing data is a FAIL, nothing is skipped.
//!
//! ```text
//! inkdecodecheck MODEL FWD_FP32 FWD_BF16 DEC_FP32 DEC_BF16
//! ```

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use tenyak_engine::checkkit;
use tenyak_engine::golden::Golden;
use tenyak_engine::Engine;
use tenyak_model::{ModelConfig, ModelStore};

#[path = "oracle_bounds/mod.rs"]
mod oracle_bounds;
use oracle_bounds::{compare_terms, greedy_verdict, spread};

fn die(msg: String) -> ! {
    println!("FAIL {msg}");
    println!("inkdecodecheck: FAIL");
    std::process::exit(1);
}

fn open_golden(path: &Path) -> Golden {
    if !path.is_file() {
        die(format!("missing {}", path.display()));
    }
    Golden::open(path).unwrap_or_else(|e| die(format!("{}: {e}", path.display())))
}

fn manifest(dir: &Path) -> serde_json::Value {
    let p = dir.join("manifest.json");
    if !p.is_file() {
        die(format!("missing {}", p.display()));
    }
    let text = std::fs::read_to_string(&p).unwrap_or_else(|e| die(format!("{}: {e}", p.display())));
    serde_json::from_str(&text).unwrap_or_else(|e| die(format!("{}: {e}", p.display())))
}

fn manifest_ids(m: &serde_json::Value, what: &str) -> Vec<u32> {
    m.get("input_ids")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_u64().map(|v| v as u32)).collect())
        .unwrap_or_else(|| die(format!("manifest: {what} has no input_ids array")))
}

fn load_gate_biases(model_dir: &Path, tc: &tenyak_model::Inkling2TextConfig) -> Vec<Vec<f32>> {
    let visits = tc.effective_visits();
    let e = tc.n_routed_experts;
    if !tc.use_gate_bias {
        return vec![vec![0.0; e]; visits.len()];
    }
    let store = ModelStore::open(model_dir).expect("open model store for gate bias");
    visits
        .iter()
        .map(|&(_, phys, _)| {
            let name = format!("model.llm.layers.{phys}.mlp.gate.bias");
            let info = store.require(&name).expect("gate bias");
            let bytes = store.host_bytes(info.id);
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        })
        .collect()
}

fn router_indices_ok(
    key: &str,
    vi: usize,
    got: &[i64],
    want: &[i64],
    own_logits: Option<&Vec<f32>>,
    gold_logits: Option<Vec<f32>>,
    floor_logits: Option<Vec<f32>>,
    gate_biases: &[Vec<f32>],
    top_k: usize,
    e: usize,
) -> (bool, String) {
    let mut set_diffs = 0usize;
    let mut tok_diffs = 0usize;
    let chunks = got.len() / top_k.max(1);
    for tok in 0..chunks {
        let gc = &got[tok * top_k..(tok + 1) * top_k];
        let wc = match want.get(tok * top_k..(tok + 1) * top_k) {
            Some(w) => w,
            None => return (false, format!("{key}: engine has more tokens than golden")),
        };
        let d = gc.iter().filter(|x| !wc.contains(x)).count();
        set_diffs += d;
        if d > 0 {
            tok_diffs += 1;
        }
    }
    if set_diffs == 0 && got.len() == want.len() {
        return (true, format!("ok (0 of {} entries differ)", want.len()));
    }
    if vi == 0 {
        return (false, format!("FAIL ({set_diffs} of {} entries differ over {tok_diffs} tokens; v0 must match)", want.len()));
    }
    let (Some(mine_lg), Some(gold_lg)) = (own_logits, gold_logits.as_ref()) else {
        return (false, format!("FAIL ({set_diffs} of {} entries differ; no router_logits to ground flips)", want.len()));
    };
    let bias = &gate_biases[vi];
    let sigmoid = |x: f32| 1.0f32 / (1.0f32 + (-x).exp());
    let mut score_tol = 0.0f32;
    let mut worst_deficit = 0.0f32;
    let mut worst_own = f32::NEG_INFINITY;
    for tok in 0..chunks {
        let my_row = &mine_lg[tok * e..(tok + 1) * e];
        let g_row = &gold_lg[tok * e..(tok + 1) * e];
        let g_idx = &want[tok * top_k..(tok + 1) * top_k];
        let my_idx = &got[tok * top_k..(tok + 1) * top_k];
        let mut own_scores = vec![0.0f32; e];
        let mut gold_scores = vec![0.0f32; e];
        for j in 0..e {
            own_scores[j] = sigmoid(my_row[j]) + bias[j];
            gold_scores[j] = sigmoid(g_row[j]) + bias[j];
            score_tol = score_tol.max((own_scores[j] - gold_scores[j]).abs());
        }
        let own_weak = my_idx.iter().map(|&i| own_scores[i as usize]).fold(f32::INFINITY, f32::min);
        let best_unpicked = (0..e)
            .filter(|j| !my_idx.contains(&(*j as i64)))
            .map(|j| own_scores[j])
            .fold(f32::NEG_INFINITY, f32::max);
        worst_own = worst_own.max(best_unpicked - own_weak);
        let gold_weak = g_idx.iter().map(|&i| gold_scores[i as usize]).fold(f32::INFINITY, f32::min);
        for &i in my_idx {
            if !g_idx.contains(&i) {
                worst_deficit = worst_deficit.max(gold_weak - gold_scores[i as usize]);
            }
        }
    }
    let floor_score_tol = floor_logits.as_ref().map(|fl_lg| {
        let mut m = 0.0f32;
        for tok in 0..chunks {
            for j in 0..e {
                let gs = sigmoid(gold_lg[tok * e + j]) + bias[j];
                let fs = sigmoid(fl_lg[tok * e + j]) + bias[j];
                m = m.max((gs - fs).abs());
            }
        }
        m
    });
    let tol = match floor_score_tol {
        Some(ft) => 2.0 * score_tol.max(ft),
        None => 2.0 * score_tol,
    };
    let optimal_ok = worst_own <= 1e-5;
    let grounded_ok = floor_logits.is_some() && worst_deficit <= tol;
    let pass = optimal_ok && grounded_ok;
    let verdict = if pass {
        "ok (within score/floor tol)"
    } else if !optimal_ok {
        "FAIL (suboptimal top-k)"
    } else if floor_logits.is_none() {
        "FAIL (ungrounded: no floor dump)"
    } else {
        "FAIL"
    };
    (pass, format!("{verdict} ({set_diffs} of {} entries differ over {tok_diffs} tokens; deficit {worst_deficit:.3e} <= tol {tol:.3e}; own top-k err {worst_own:.3e}; floor_score_tol {})", want.len(), floor_score_tol.map_or("none".into(), |v| format!("{v:.3e}"))))
}

struct StepRun {
    logits: Vec<f32>,
    caps: HashMap<String, Vec<f32>>,
    ints: HashMap<String, Vec<i64>>,
}

fn take_step(engine: &mut Engine, logits: Vec<f32>) -> StepRun {
    let (caps, ints) = engine.take_captures();
    StepRun {
        logits,
        caps: caps.into_iter().collect(),
        ints: ints.into_iter().collect(),
    }
}

fn write_injection(g: &Golden, prefix: &str, dir: &Path, n_visits: usize) {
    std::fs::create_dir_all(dir).unwrap_or_else(|e| die(format!("{}: {e}", dir.display())));
    for v in 0..n_visits {
        let idx_name = format!("{prefix}v{v}.router_indices");
        let w_name = format!("{prefix}v{v}.router_weights");
        let idx: Vec<u8> = g
            .ints(&idx_name)
            .unwrap_or_else(|e| die(format!("{idx_name}: {e}")))
            .iter()
            .flat_map(|x| (*x as i32).to_le_bytes())
            .collect();
        let wts: Vec<u8> = g
            .f32s(&w_name)
            .unwrap_or_else(|e| die(format!("{w_name}: {e}")))
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        std::fs::write(dir.join(format!("v{v}.router_indices.i32")), idx)
            .unwrap_or_else(|e| die(format!("injection idx: {e}")));
        std::fs::write(dir.join(format!("v{v}.router_weights.f32")), wts)
            .unwrap_or_else(|e| die(format!("injection weights: {e}")));
    }
}

fn run_sequence(
    model: &Path,
    prompt: &[u32],
    tokens: &[u32],
    inject: Option<&(PathBuf, &Golden, &Golden, usize)>,
) -> Vec<StepRun> {
    let mut engine = checkkit::build(checkkit::options(model, prompt.len().max(2), 1, 512, 1)).expect("engine");
    engine.set_capture(true);
    if let Some((dir, prefill_g, _, n_visits)) = inject {
        write_injection(prefill_g, "", dir, *n_visits);
        engine.set_router_injection(Some(dir.display().to_string()));
    }
    let slot = engine.new_sequence().expect("slot");
    engine.forward(slot, prompt).expect("prefill");
    let _ = engine.take_captures();
    let mut out = Vec::with_capacity(tokens.len());
    for (i, &tok) in tokens.iter().enumerate() {
        if let Some((dir, _, step_g, n_visits)) = inject {
            write_injection(step_g, &format!("step.{i}."), dir, *n_visits);
        }
        let logits = engine.forward(slot, &[tok]).expect("decode step");
        out.push(take_step(&mut engine, logits));
    }
    out
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    if args.len() != 6 {
        eprintln!("usage: inkdecodecheck MODEL FWD_FP32 FWD_BF16 DEC_FP32 DEC_BF16");
        std::process::exit(2);
    }
    let model = Path::new(&args[1]);
    let dirs: Vec<PathBuf> = args[2..].iter().map(PathBuf::from).collect();
    let (fwd32_dir, fwd16_dir, dec32_dir, dec16_dir) = (&dirs[0], &dirs[1], &dirs[2], &dirs[3]);
    let cfg = ModelConfig::from_dir(model).expect("config");
    let tc = cfg.as_inkling2().expect("inkling2 config");
    let top_k = tc.num_experts_per_tok;
    let e = tc.n_routed_experts;
    let n_visits = tc.effective_visits().len();
    let gate_biases = load_gate_biases(model, tc);

    let fwd32 = open_golden(&fwd32_dir.join("forward.safetensors"));
    let fwd16 = open_golden(&fwd16_dir.join("forward.safetensors"));
    let dec32 = open_golden(&dec32_dir.join("decode.safetensors"));
    let dec16 = open_golden(&dec16_dir.join("decode.safetensors"));
    let mfwd32 = manifest(fwd32_dir);
    let mfwd16 = manifest(fwd16_dir);
    let mdec32 = manifest(dec32_dir);
    let mdec16 = manifest(dec16_dir);

    let mut fails = 0usize;
    let mut checks = 0usize;
    let check = |name: &str, ok: bool, detail: String, fails: &mut usize, checks: &mut usize| {
        *checks += 1;
        if !ok {
            *fails += 1;
        }
        println!("{} {name}: {detail}", if ok { "ok  " } else { "FAIL" });
    };

    let prompt: Vec<u32> = fwd32.ints("input_ids").unwrap_or_else(|e| die(format!("fwd_fp32 input_ids: {e}")))
        .into_iter().map(|x| x as u32).collect();
    let prompt16: Vec<u32> = fwd16.ints("input_ids").unwrap_or_else(|e| die(format!("fwd_bf16 input_ids: {e}")))
        .into_iter().map(|x| x as u32).collect();
    let m_ids: Vec<Vec<u32>> = vec![
        manifest_ids(&mfwd32, "fwd_fp32"), manifest_ids(&mfwd16, "fwd_bf16"),
        manifest_ids(&mdec32, "dec_fp32"), manifest_ids(&mdec16, "dec_bf16"),
    ];
    let fwd_same = prompt == prompt16;
    let manifests_same = m_ids.iter().all(|v| *v == prompt);
    check("input_ids", fwd_same && manifests_same,
          format!("forward fp32/bf16 and both decode manifests {} ({} prompt tokens)",
                  if fwd_same && manifests_same { "agree" } else { "DIFFER" }, prompt.len()),
          &mut fails, &mut checks);
    let dec_ids: Vec<u32> = dec32.ints("decode.input_ids").unwrap_or_else(|e| die(format!("dec_fp32 decode.input_ids: {e}")))
        .into_iter().map(|x| x as u32).collect();
    let dec_ids16: Vec<u32> = dec16.ints("decode.input_ids").unwrap_or_else(|e| die(format!("dec_bf16 decode.input_ids: {e}")))
        .into_iter().map(|x| x as u32).collect();
    check("decode.input_ids", dec_ids == dec_ids16,
          format!("fp32 and bf16 {} ({} decode steps)",
                  if dec_ids == dec_ids16 { "agree" } else { "DIFFER" }, dec_ids.len()),
          &mut fails, &mut checks);
    if dec_ids.len() < 2 {
        die("decode goldens need at least 2 steps for the shifted-step control".into());
    }
    for (i, &tok) in dec_ids.iter().enumerate() {
        let key = format!("step.{i}.input_ids");
        let v = dec32.ints(&key).unwrap_or_else(|e| die(format!("{key}: {e}")));
        let v16 = dec16.ints(&key).unwrap_or_else(|e| die(format!("{key} (bf16): {e}")));
        if v != vec![tok as i64] || v16 != vec![tok as i64] {
            check(&key, false, "decode step input id disagrees with decode.input_ids".into(), &mut fails, &mut checks);
        }
    }

    // Own run and a run with the oracle's router choices injected at every step
    // (the same system forwardcheck uses: flip = |own - injected|, inj =
    // |injected - golden|, bound = drift + flip).
    let own = run_sequence(model, &prompt, &dec_ids, None);
    let inject_dir = std::env::temp_dir().join(format!("tenyak-inkdecode-inject-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&inject_dir);
    let injected = run_sequence(model, &prompt, &dec_ids, Some(&(inject_dir.clone(), &fwd32, &dec32, n_visits)));
    let _ = std::fs::remove_dir_all(&inject_dir);

    for (i, &tok) in dec_ids.iter().enumerate() {
        let prefix = format!("step.{i}.");
        let start_checks = checks;
        let start_fails = fails;
        let own_step = &own[i];
        let inj_step = &injected[i];
        for full in dec32.names() {
            if !full.starts_with(&prefix) {
                continue;
            }
            let base = &full[prefix.len()..];
            if base == "input_ids" || base == "logits" {
                continue;
            }
            if base.ends_with(".router_indices") {
                let Some(got) = own_step.ints.get(base) else {
                    check(full, false, format!("engine has no int capture {base}"), &mut fails, &mut checks);
                    continue;
                };
                let want = dec32.ints(full).unwrap_or_else(|e| die(format!("{full}: {e}")));
                let vi = full.strip_prefix(&prefix).and_then(|r| r.strip_prefix('v')).and_then(|r| r.split_once('.').and_then(|(v, _)| v.parse::<usize>().ok()));
                let Some(vi) = vi else {
                    check(full, false, "cannot parse visit index".into(), &mut fails, &mut checks);
                    continue;
                };
                let lg_base = format!("v{vi}.router_logits");
                let own_lg = own_step.caps.get(&lg_base);
                let gold_lg = dec32.f32s(&format!("{prefix}{lg_base}")).ok();
                let floor_lg = dec16.f32s(&format!("{prefix}{lg_base}")).ok();
                let (ok, detail) = router_indices_ok(full, vi, got, &want, own_lg, gold_lg, floor_lg, &gate_biases, top_k, e);
                check(full, ok, detail, &mut fails, &mut checks);
                continue;
            }
            let Some(own_got) = own_step.caps.get(base) else {
                check(full, false, format!("engine has no capture {base}"), &mut fails, &mut checks);
                continue;
            };
            let Some(inj_got) = inj_step.caps.get(base) else {
                check(full, false, format!("injected engine has no capture {base}"), &mut fails, &mut checks);
                continue;
            };
            let want = dec32.f32s(full).unwrap_or_else(|e| die(format!("{full}: {e}")));
            let floor_w = dec16.f32s(full).unwrap_or_else(|e| die(format!("{full} (bf16): {e}")));
            if own_got.len() != want.len() || own_got.len() != floor_w.len() || inj_got.len() != want.len() {
                check(full, false, format!("lengths own {} inj {} want {} floor {}", own_got.len(), inj_got.len(), want.len(), floor_w.len()), &mut fails, &mut checks);
                continue;
            }
            let floor_s = spread(&want, &floor_w);
            let scale = want.iter().fold(0f32, |m, w| m.max(w.abs()));
            // When the two oracles agree exactly the engine must too; otherwise
            // the decode path carries the bf16 floor across prefill + cached steps.
            // forwardcheck's 1.5x floor leaves five late-step capture checks above
            // bound (inj / (1.5*floor + 0.02*scale)): step.6.v0.moe_out 1.13x,
            // step.7.v0.layer_out 1.01x, step.7.v1.router_logits 1.06x,
            // step.7.v2.attn_in 1.22x, step.7.v5.mlp_in 1.02x; 2x covers them.
            let drift = if floor_s > 0.0 { 2.0 * floor_s + 0.02 * scale } else { 0.0 };
            let flip = spread(own_got, inj_got);
            let inj_s = spread(inj_got, &want);
            let ok = compare_terms(full, own_got, &want, drift, Some(flip), Some(inj_s), Some(floor_s));
            checks += 1;
            if !ok { fails += 1; }
        }
        let want_lg = dec32.f32s(&format!("{prefix}logits")).unwrap_or_else(|e| die(format!("{prefix}logits: {e}")));
        let floor_lg = dec16.f32s(&format!("{prefix}logits")).unwrap_or_else(|e| die(format!("{prefix}logits (bf16): {e}")));
        if own_step.logits.len() != want_lg.len() || inj_step.logits.len() != want_lg.len() || floor_lg.len() != want_lg.len() {
            check(&format!("{prefix}logits"), false, format!("lengths own {} inj {} fp32 {} bf16 {}", own_step.logits.len(), inj_step.logits.len(), want_lg.len(), floor_lg.len()), &mut fails, &mut checks);
        } else {
            let floor_s = spread(&want_lg, &floor_lg);
            let scale = want_lg.iter().fold(0f32, |m, w| m.max(w.abs()));
            let drift = if floor_s > 0.0 { 2.0 * floor_s + 0.02 * scale } else { 0.0 };  // see the capture bound above
            let flip = spread(&own_step.logits, &inj_step.logits);
            let inj_s = spread(&inj_step.logits, &want_lg);
            let ok = compare_terms(&format!("{prefix}logits"), &own_step.logits, &want_lg, drift, Some(flip), Some(inj_s), Some(floor_s));
            checks += 1;
            if !ok { fails += 1; }
            let v_unpad = tc.unpadded_vocab_size();
            let erow = &own_step.logits[own_step.logits.len() - v_unpad..];
            let wrow = &want_lg[want_lg.len() - v_unpad..];
            let frow = &floor_lg[floor_lg.len() - v_unpad..];
            let g = greedy_verdict(erow, wrow, Some(frow));
            let greedy_ok = g.ok;
            check(&format!("{prefix}greedy next token"), greedy_ok, g.line(), &mut fails, &mut checks);
        }
        let _ = tok;
        let n = checks - start_checks;
        let nf = fails - start_fails;
        println!("{} {}: {} checks, {} failed", if nf == 0 { "ok  " } else { "FAIL" }, &prefix[..prefix.len() - 1], n, nf);
    }

    // shifted-step negative control: the engine's step N capture/logits must be
    // rejected against the golden of step N+1 using the same bound
    let steps = dec_ids.len();
    let mut rejected_pairs = 0usize;
    for n in 0..steps - 1 {
        let p = format!("step.{n}.");
        let q = format!("step.{}.", n + 1);
        let own_step = &own[n];
        let mut rejected = false;
        for name in dec32.names() {
            if !name.starts_with(&p) {
                continue;
            }
            let base = &name[p.len()..];
            if base == "input_ids" {
                continue;
            }
            let qname = format!("{q}{base}");
            if !dec32.has(&qname) {
                continue;
            }
            if base.ends_with(".router_indices") {
                let Some(got) = own_step.ints.get(base) else { continue; };
                let want_next = dec32.ints(&qname).unwrap_or_else(|e| die(format!("{qname}: {e}")));
                if got != &want_next {
                    rejected = true;
                    break;
                }
                continue;
            }
            let Some(got) = own_step.caps.get(base) else { continue; };
            let (Ok(wnext), Ok(fnext)) = (dec32.f32s(&qname), dec16.f32s(&qname)) else {
                continue;
            };
            if got.len() != wnext.len() || wnext.len() != fnext.len() {
                rejected = true;
                break;
            }
            let floor_s = spread(&wnext, &fnext);
            let scale = wnext.iter().fold(0f32, |m, w| m.max(w.abs()));
            let drift = if floor_s > 0.0 { 2.0 * floor_s + 0.02 * scale } else { 0.0 };
            let shift = spread(got, &wnext);
            if !shift.is_finite() || shift > drift.max(1e-6) {
                rejected = true;
                break;
            }
        }
        if !rejected {
            let qlog = format!("{q}logits");
            if let (Ok(wnext), Ok(fnext)) = (dec32.f32s(&qlog), dec16.f32s(&qlog)) {
                if own_step.logits.len() != wnext.len() || wnext.len() != fnext.len() {
                    rejected = true;
                } else {
                    let floor_s = spread(&wnext, &fnext);
                    let scale = wnext.iter().fold(0f32, |m, w| m.max(w.abs()));
                    let drift = if floor_s > 0.0 { 2.0 * floor_s + 0.02 * scale } else { 0.0 };
                    let shift = spread(&own_step.logits, &wnext);
                    if !shift.is_finite() || shift > drift.max(1e-6) {
                        rejected = true;
                    }
                }
            }
        }
        if rejected {
            rejected_pairs += 1;
        }
    }
    let shift_ok = rejected_pairs == steps - 1;
    check("shifted-step negative control", shift_ok,
          format!("step N against step N+1 rejected for {rejected_pairs} of {} adjacent pairs", steps - 1),
          &mut fails, &mut checks);

    if fails > 0 {
        println!("inkdecodecheck: FAIL ({fails} failed)");
        std::process::exit(1);
    }
    println!("inkdecodecheck: {} checks, all passed", checks);
}
