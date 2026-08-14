//! `nnbench` — CUDA bring-up proof + throughput benchmark (`--features nn`).
//!
//! Prints the live tch/CUDA state, asserts the CUDA forward (fp32 and fp16)
//! matches the CPU forward within tolerance, then benchmarks positions/sec for
//! CPU-fp32 vs CUDA-fp32 vs CUDA-fp16 across batch sizes 1/8/64/256/1024.
//!
//! Run (Windows):
//! ```text
//! $env:LIBTORCH_USE_PYTORCH="1"
//! $env:Path="C:\Users\Liam\AppData\Local\Programs\Python\Python312\Lib\site-packages\torch\lib;$env:Path"
//! cargo run --features nn --release --bin nnbench
//! ```

use std::time::Instant;

use quoridor::nn::TchEvaluator;
use quoridor::{generate_all_moves, GameState, MoveBuf};
use tch::Device;

const MODEL_DEFAULT: &str = "python/artifacts/model.pt";
const BATCHES: &[usize] = &[1, 8, 64, 256, 1024];

/// `QUORIDOR_MODEL` overrides the benched TorchScript file — the default
/// artifact is the SMALL export (16 MB) and reads ~6x faster than a production
/// 20x256 champion (102 MB); ceilings quoted for capacity planning must come
/// from the net that actually serves.
fn model_path() -> String {
    std::env::var("QUORIDOR_MODEL").unwrap_or_else(|_| MODEL_DEFAULT.to_string())
}

/// Tiny deterministic xorshift so the benchmark positions vary without rand.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

/// Build `n` varied positions by playing a few random legal moves from start.
fn make_positions(n: usize) -> Vec<GameState> {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut s = GameState::start();
        let depth = 2 + (rng.next() % 8) as usize;
        for _ in 0..depth {
            if s.is_terminal() {
                break;
            }
            let mut buf = MoveBuf::new();
            generate_all_moves(&s, &mut buf);
            let moves = buf.as_slice();
            if moves.is_empty() {
                break;
            }
            let mv = moves[(rng.next() as usize) % moves.len()];
            s.make_move(mv);
        }
        out.push(s);
    }
    out
}

/// Construct an evaluator with an explicit device + dtype (no env mutation).
fn build(device: Device, half: bool) -> TchEvaluator {
    TchEvaluator::with_config(&model_path(), device, half).expect("load model")
}

/// Median of repeated timed runs of `evaluate_batch`, returning positions/sec
/// and per-forward latency (ms). Syncs CUDA before and after for honest timing.
fn bench(ev: &TchEvaluator, positions: &[GameState], repeats: u32) -> (f64, f64) {
    let n = positions.len();
    // warm (new() already warmed pinned sizes, but this exact slice too)
    let _ = ev.evaluate_batch(positions);
    if ev.device().is_cuda() {
        tch::Cuda::synchronize(0);
    }
    let start = Instant::now();
    for _ in 0..repeats {
        let _ = ev.evaluate_batch(positions);
    }
    if ev.device().is_cuda() {
        tch::Cuda::synchronize(0);
    }
    let elapsed = start.elapsed().as_secs_f64();
    let pos_per_sec = (repeats as f64 * n as f64) / elapsed;
    let ms_per_forward = (elapsed / repeats as f64) * 1e3;
    (pos_per_sec, ms_per_forward)
}

/// Assert two prior/value results agree within tolerance.
fn assert_close(
    a: &(Vec<(usize, f32)>, f32),
    b: &(Vec<(usize, f32)>, f32),
    tol: f32,
    what: &str,
) {
    assert!(
        (a.1 - b.1).abs() < tol,
        "{what}: value {} vs {} (tol {tol})",
        a.1,
        b.1
    );
    assert_eq!(a.0.len(), b.0.len(), "{what}: prior length mismatch");
    for ((i, x), (j, y)) in a.0.iter().zip(&b.0) {
        assert_eq!(i, j, "{what}: prior index mismatch");
        assert!(
            (x - y).abs() < tol,
            "{what}: prior {i} {x} vs {y} (tol {tol})"
        );
    }
}

fn gpu_name() -> String {
    if let Ok(out) = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=name", "--format=csv,noheader"])
        .output()
    {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return s.lines().next().unwrap_or("").to_string();
            }
        }
    }
    "unknown".to_string()
}

fn main() {
    let model = model_path();
    if !std::path::Path::new(&model).exists() {
        eprintln!("missing {model}; run `python python/export_torchscript.py` first");
        std::process::exit(1);
    }

    let cuda = tch::Cuda::is_available();
    println!(
        "cuda={cuda} count={} cudnn={} name={:?}",
        tch::Cuda::device_count(),
        tch::Cuda::cudnn_is_available(),
        gpu_name(),
    );

    // Build the three evaluators up front.
    let cpu = build(Device::Cpu, false);
    println!("cpu evaluator: device={:?} half={}", cpu.device(), cpu.is_half());

    let (cuda_fp32, cuda_fp16) = if cuda {
        let f32 = build(Device::Cuda(0), false);
        let f16 = build(Device::Cuda(0), true);
        println!(
            "cuda-fp32 evaluator: device={:?} half={}",
            f32.device(),
            f32.is_half()
        );
        println!(
            "cuda-fp16 evaluator: device={:?} half={}",
            f16.device(),
            f16.is_half()
        );
        assert!(f32.device().is_cuda(), "QUORIDOR_DEVICE=cuda did not select CUDA");
        assert!(f16.is_half(), "fp16 path did not engage");
        (Some(f32), Some(f16))
    } else {
        eprintln!("WARNING: CUDA not available — running CPU-only (no GPU proof).");
        (None, None)
    };

    // ---- correctness gate (batch=1) before any throughput numbers ----
    let probe = make_positions(1);
    let ref_cpu = cpu.evaluate_batch(&probe).pop().unwrap();
    if let (Some(f32), Some(f16)) = (&cuda_fp32, &cuda_fp16) {
        let g32 = f32.evaluate_batch(&probe).pop().unwrap();
        let g16 = f16.evaluate_batch(&probe).pop().unwrap();
        // fp32-CUDA is pinned TIGHTLY: it must match the CPU fp32 forward to 1e-3
        // on priors AND value. A failure here means TF32 is silently active or a
        // wrong cuDNN algorithm slipped in. fp16 only gets the loose 2e-2 bound.
        assert_close(&ref_cpu, &g32, 1e-3, "CUDA-fp32 vs CPU");
        assert_close(&ref_cpu, &g16, 2e-2, "CUDA-fp16 vs CPU");
        println!("correctness OK: CUDA-fp32 matches CPU within 1e-3, CUDA-fp16 within 2e-2\n");
    } else {
        println!("correctness gate skipped (no CUDA)\n");
    }

    // ---- throughput table ----
    println!(
        "{:<14} {:>6} {:>16} {:>14}",
        "mode", "batch", "positions/sec", "ms/forward"
    );
    println!("{}", "-".repeat(54));

    for &b in BATCHES {
        let positions = make_positions(b);
        // Fewer repeats for big batches to keep wall time reasonable.
        let repeats: u32 = if b >= 256 { 50 } else { 300 };

        let (ps, ms) = bench(&cpu, &positions, repeats);
        println!("{:<14} {:>6} {:>16.1} {:>14.3}", "CPU-fp32", b, ps, ms);

        if let Some(f32) = &cuda_fp32 {
            let (ps, ms) = bench(f32, &positions, repeats);
            println!("{:<14} {:>6} {:>16.1} {:>14.3}", "CUDA-fp32", b, ps, ms);
        }
        if let Some(f16) = &cuda_fp16 {
            let (ps, ms) = bench(f16, &positions, repeats);
            println!("{:<14} {:>6} {:>16.1} {:>14.3}", "CUDA-fp16", b, ps, ms);
        }
        println!();
    }
}
