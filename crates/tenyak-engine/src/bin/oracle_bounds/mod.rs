//! Shared oracle comparison bounds for the Inkling-2 check binaries
//! (`forwardcheck` and `inkdecodecheck`).

/// Largest elementwise disagreement between two equally shaped tensors.
///
/// A `NaN` on either side, or an infinity on one side only, is not a
/// disagreement that can be bounded: it returns `+inf`, so every comparison
/// that uses it fails.  The callers also test the result for finiteness,
/// because `+inf <= +inf` would otherwise pass.  A matching pair of
/// infinities scores 0.  Finite inputs give exactly what they gave before.
pub fn spread(a: &[f32], b: &[f32]) -> f32 {
    let mut m = 0f32;
    for (x, y) in a.iter().zip(b) {
        if x.is_nan() || y.is_nan() {
            return f32::INFINITY;
        }
        if x.is_infinite() || y.is_infinite() {
            if x != y {
                return f32::INFINITY;
            }
            continue;
        }
        m = m.max((x - y).abs());
    }
    m
}

/// Compare one tensor across both runs.
///
/// `got` is the engine choosing for itself, `want` the golden.  `flip` is
/// `|own - injected|`, measured by running the same input twice, and `inj` is
/// the injected run's own distance from the golden.
///
/// The bound is `drift + flip`, which is exact rather than estimated: the
/// injected run made the reference's choices, so
/// `|own - want| <= |own - inj| + |inj - want| <= flip + drift`.  `flip` is a
/// measurement of this engine's own selection sensitivity, so it cannot be
/// tuned, and it needs no fp32 dump.
///
/// `inj <= drift` is checked separately and is what keeps the bound honest: a
/// broken kernel shows up there, and the flip term cannot launder it because a
/// broken kernel would also move the injected run.
pub fn compare_terms(
    name: &str,
    got: &[f32],
    want: &[f32],
    drift: f32,
    flip: Option<f32>,
    inj: Option<f32>,
    floor: Option<f32>,
) -> bool {
    assert_eq!(got.len(), want.len(), "{name}: length mismatch");
    let own = spread(got, want);
    let scale = want.iter().fold(0f32, |m, w| m.max(w.abs()));
    let strict = own <= (0.02 * scale).max(1e-6);
    let flip = flip.unwrap_or(0.0);
    let bound = drift + flip;
    let own_ok = own.is_finite() && bound.is_finite() && own <= bound.max(1e-6);
    let inj_ok = inj.is_none_or(|a| a.is_finite() && drift.is_finite() && a <= drift.max(1e-6));
    let ok = own_ok && inj_ok;
    let verdict = match (own_ok, inj_ok, strict) {
        (false, _, _) => "FAIL",
        (_, false, _) => "FAIL (injected)",
        (true, true, true) => "ok",
        (true, true, false) if flip > 0.0 => "ok (selection flip)",
        (true, true, false) => "ok (drift)",
    };
    println!(
        "{:<40} own {:>9.3e} inj {:>9.3e} max|ref| {:>9.3e} {:<19} \
         [bound {:.3e} = drift {:.3e} + flip {:.3e}; strict 2%: {}{}]",
        name,
        own,
        inj.unwrap_or(f32::NAN),
        scale,
        verdict,
        bound,
        drift,
        flip,
        if strict { "ok" } else { "over" },
        floor.map_or(String::new(), |f| format!("; oracle floor {f:.3e}"))
    );
    if !ok {
        // a non-finite element is what made it fail: name the first one
        // instead of ranking differences that are not numbers
        let worst = got
            .iter()
            .zip(want)
            .position(|(x, y)| !x.is_finite() || !y.is_finite())
            .or_else(|| {
                got.iter()
                    .zip(want)
                    .enumerate()
                    .max_by(|a, b| (a.1 .0 - a.1 .1).abs().total_cmp(&(b.1 .0 - b.1 .1).abs()))
                    .map(|(i, _)| i)
            })
            .unwrap();
        println!(
            "    worst at flat index {worst}: got {:e} want {:e}",
            got[worst], want[worst]
        );
    }
    ok
}

/// The greedy-next-token verdict on one row.
pub struct Greedy {
    pub ok: bool,
    pub finite: bool,
    pub verdict: &'static str,
    pub detail: String,
}

impl Greedy {
    pub fn line(&self) -> String {
        format!(
            "{} ({}{})",
            self.verdict,
            self.detail,
            if self.finite { "" } else { "; the engine's last row has a non-finite value" }
        )
    }
}

/// Greedy grounding as in forwardcheck: the engine's argmax may differ from
/// the fp32 oracle's only inside the tie margin, or when the bf16 floor picks
/// a different token than fp32 and the engine's shortfall is inside twice the
/// two oracles' own spread on that row.
pub fn greedy_verdict(engine_row: &[f32], want_row: &[f32], floor_row: Option<&[f32]>) -> Greedy {
    let finite = engine_row.iter().all(|x| x.is_finite());
    let next = engine_row
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap();
    let mut best = (0usize, f32::NEG_INFINITY);
    for (i, x) in want_row.iter().enumerate() {
        if *x > best.1 {
            best = (i, *x);
        }
    }
    let mut sorted: Vec<f32> = want_row.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let margin = sorted[0] - sorted[1];
    let same = next == best.0;
    let floor_last: Option<Vec<f32>> = floor_row.filter(|b| b.len() == want_row.len()).map(|b| b.to_vec());
    let floor_best = floor_last.as_ref().map(|fr| {
        let mut fb = (0usize, f32::NEG_INFINITY);
        for (i, x) in fr.iter().enumerate() {
            if *x > fb.1 {
                fb = (i, *x);
            }
        }
        fb.0
    });
    let floor_bound = floor_last.as_ref().map(|fr| 2.0 * spread(want_row, fr));
    let deficit = want_row[best.0] - want_row[next];
    let grounded = match (floor_best, floor_bound) {
        (Some(f), Some(b)) => f != best.0 && b.is_finite() && deficit <= b,
        _ => false,
    };
    let verdict = if !finite {
        "FAIL"
    } else if same {
        "ok"
    } else if margin < 0.01 {
        "ok (inside the tie margin)"
    } else if grounded {
        "ok"
    } else {
        "FAIL"
    };
    let bound_phrase = |b: Option<f32>| -> String {
        match b {
            Some(b) if b.is_finite() => {
                if deficit <= b {
                    format!("deficit {deficit:.4} <= floor bound {b:.4}")
                } else {
                    format!("deficit {deficit:.4} > floor bound {b:.4}")
                }
            }
            Some(_) => format!("deficit {deficit:.4}; floor bound not finite"),
            None => format!("deficit {deficit:.4}"),
        }
    };
    let detail = match (floor_best, floor_bound) {
        (Some(f), Some(b)) if f != best.0 => format!(
            "oracle and its floor disagree: engine {next}, oracle {}, floor {f}; {}",
            best.0,
            bound_phrase(Some(b))
        ),
        (Some(f), b) => format!(
            "engine {next} vs oracle {}, floor {f}; top-1/top-2 margin {margin:.4}; {}",
            best.0,
            bound_phrase(b)
        ),
        _ => format!("engine {next} vs oracle {}, top-1/top-2 margin {margin:.4}", best.0),
    };
    Greedy { ok: finite && (same || margin < 0.01 || grounded), finite, verdict, detail }
}
