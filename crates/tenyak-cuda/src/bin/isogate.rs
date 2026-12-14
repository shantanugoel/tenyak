//! Issue #32's gating experiment: can a compute-bound GDN chunk kernel and a
//! DRAM-bound MoE grouped GEMM co-reside on GB10's SMs?
//!
//! A research report (`git show v0.8.1:docs/RESEARCH-2.md` §2.3; outcome in
//! `docs/research/README.md`) designed two-stream intra-sequence overlap (ISO)
//! for prefill: split the sequence along the token dimension so two sub-batches
//! sit at different layers at once, overlapping the fp32-CUDA-core-bound GDN
//! recurrence against the DRAM-bound MoE / QSA / hyper-connection kernels.  The
//! document specifies this experiment before building anything, and says the
//! answer at chunk size 64 was guaranteed to be "no" — its prerequisite
//! (`TENYAK_GDN_CHUNK=32`, 49 KiB of shared memory) has since landed, so the
//! question is now live.
//!
//! Times each kernel alone, then both concurrently on two streams.  Co-residency
//! works if the concurrent wall time is meaningfully below the sum.
//!
//! ```text
//! tools/gpu --exclusive ./target/release/isogate [--t 16384] [--chunk 32] [--bench 8]
//! ```

use std::time::Instant;

use tenyak_cuda::kernels;
use tenyak_cuda::{f32_to_bf16, DeviceBuf, Stream};

fn arg(args: &[String], name: &str, d: usize) -> usize {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(d)
}

fn up<T: Copy>(v: &[T]) -> DeviceBuf {
    let b = DeviceBuf::new(std::mem::size_of_val(v).max(256)).unwrap();
    b.copy_from_host(v).unwrap();
    b
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    // Qwen4-35B-A3B shapes.
    let t = arg(&args, "--t", 16384);
    let chunk = arg(&args, "--chunk", 32);
    let bench = arg(&args, "--bench", 8);
    let (e, k, h, i, is) = (256usize, 8usize, 2048usize, 512usize, 512usize);
    let (hk, hv, dk, dv) = (16usize, 32usize, 128usize, 128usize);

    let s1 = Stream::new().expect("stream 1");
    let s2 = Stream::new().expect("stream 2");

    // ---- MoE inputs
    let x = up(&vec![f32_to_bf16(0.5); t * h]);
    let wts = up(&vec![f32_to_bf16(0.1); t * k]);
    let sh_out = up(&vec![f32_to_bf16(0.25); t * h]);
    let gl = up(&vec![f32_to_bf16(0.75); t]);
    // routed indices: uniform over all experts, the model's top-8
    let mut idx = vec![0i32; t * k];
    for r in 0..t {
        for j in 0..k {
            idx[r * k + j] = ((r * 7 + j * 31 + 5) % e) as i32;
        }
    }
    let indices = up(&idx);
    let gate_up = up(&vec![f32_to_bf16(0.05); e * 2 * i * h]);
    let down = up(&vec![f32_to_bf16(0.05); e * h * i]);
    let moe_out = DeviceBuf::new(t * h * 2).unwrap();
    let moe_ws_bytes = kernels::moe_workspace_bytes(t, e, k, h, i)
        .max(kernels::moe_decode_workspace_bytes(64, k, i, is));
    let moe_ws = DeviceBuf::new(moe_ws_bytes).unwrap();

    // ---- GDN inputs
    let q = up(&vec![f32_to_bf16(0.5); t * hk * dk]);
    let kk = up(&vec![f32_to_bf16(0.5); t * hk * dk]);
    let v = up(&vec![f32_to_bf16(0.5); t * hv * dv]);
    let a = up(&vec![f32_to_bf16(0.5); t * hv]);
    let b = up(&vec![f32_to_bf16(0.5); t * hv]);
    let a_log = up(&vec![0.0f32; hv]);
    let dt_bias = up(&vec![0.0f32; hv]);
    let slot = up(&vec![0i32; t]);
    let state = DeviceBuf::new(hv * dk * dv * 4).unwrap();
    let gdn_out = DeviceBuf::new(t * hv * dv * 2).unwrap();
    let gdn_ws_bytes = kernels::gdn_chunk_workspace_bytes_ex(t, hv, chunk);
    let gdn_ws = DeviceBuf::new(gdn_ws_bytes).unwrap();

    let moe = |s: &Stream| {
        kernels::moe_experts_shared(
            s, x.as_ptr(), wts.as_ptr(), indices.as_ptr() as *const i32,
            gate_up.as_ptr(), down.as_ptr(), moe_out.as_ptr(), moe_ws.as_ptr(), moe_ws.bytes(),
            t, e, k, h, i, sh_out.as_ptr(), gl.as_ptr(), std::ptr::null_mut(),
        )
        .unwrap();
    };
    let gdn = |s: &Stream| {
        kernels::gdn_chunk(
            s, q.as_ptr(), kk.as_ptr(), v.as_ptr(), a.as_ptr(), b.as_ptr(),
            a_log.as_ptr() as *const f32, dt_bias.as_ptr() as *const f32,
            slot.as_ptr() as *const i32, state.as_ptr() as *mut f32, gdn_out.as_ptr(),
            gdn_ws.as_ptr(), gdn_ws.bytes(), t, hk, hv, dk, dv, chunk,
        )
        .unwrap();
    };

    let time = |f: &dyn Fn()| -> f64 {
        f();
        s1.sync().unwrap();
        s2.sync().unwrap();
        let t0 = Instant::now();
        for _ in 0..bench {
            f();
        }
        s1.sync().unwrap();
        s2.sync().unwrap();
        t0.elapsed().as_secs_f64() * 1e3 / bench as f64
    };

    let ms_moe = time(&|| moe(&s1));
    let ms_gdn = time(&|| gdn(&s1));
    let ms_both = time(&|| {
        moe(&s1);
        gdn(&s2);
    });
    let sum = ms_moe + ms_gdn;

    println!("T={t} chunk={chunk}, {bench} iterations, two streams");
    println!("  MoE grouped GEMM alone   {ms_moe:8.3} ms");
    println!("  GDN chunk alone          {ms_gdn:8.3} ms");
    println!("  both, concurrent         {ms_both:8.3} ms");
    println!("  sum of the two           {sum:8.3} ms");
    println!("  overlap                  {:8.3} ms  ({:.1}% of the sum)", sum - ms_both, 100.0 * (sum - ms_both) / sum);
    println!();
    if ms_both < sum * 0.90 {
        println!("VERDICT: co-residency WORKS -- ISO is worth building (wall {:.2}x the better kernel alone)", ms_both / ms_moe.min(ms_gdn));
    } else if ms_both < sum * 0.98 {
        println!("VERDICT: marginal overlap -- ISO would buy a little, not the 10-20% the design assumed");
    } else {
        println!("VERDICT: no co-residency -- the SM scheduler is not interleaving them; ISO is dead on this GPU");
    }
}
