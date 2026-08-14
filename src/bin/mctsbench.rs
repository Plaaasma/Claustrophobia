//! `mctsbench` — MCTS throughput benchmark (`--features nn`).
//!
//! Three sections, mirroring the Phase-3 throughput plan:
//!
//!   (a) PURE-TREE sims/sec, single thread, trivial in-process evaluator. Reports
//!       BOTH the optimized [`run_mcts`] and the frozen [`run_mcts_reference`] so
//!       the §1.1 micro-opts are shown not to regress tree speed.
//!   (b) SINGLE-SEARCH sims/sec with the net via virtual-loss [`run_mcts_batched`]
//!       at batch_l ∈ {1,2,4,8,16,32}, n_vl ∈ {1,3} — sims/sec, mean realized
//!       batch size, and best_action / visit-L1 vs sequential (strength sanity).
//!   (c) CROSS-GAME self-play positions/sec + games/sec vs K / b_max / n_sims,
//!       with GPU utilization = achieved pos/sec ÷ the batched-forward ceiling
//!       (measured here, same device/dtype) and mean server batch occupancy.
//!
//! Run (Windows):
//! ```text
//! $env:LIBTORCH_USE_PYTORCH="1"
//! $env:Path="C:\Users\Liam\AppData\Local\Programs\Python\Python312\Lib\site-packages\torch\lib;$env:Path"
//! cargo run --features nn --release --bin mctsbench
//! ```
//!
//! Knobs (env): `MCTSBENCH_SECS` (per-config wall budget, default 1.5),
//! `QUORIDOR_FP16=1` (use fp16 on CUDA for sections b/c), `QUORIDOR_DEVICE`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use quoridor::mcts::{
    run_mcts, run_mcts_batched, run_mcts_reference, BatchEvaluator, BatchedConfig, Evaluator,
    SearchResult, DEFAULT_C_PUCT,
};
use quoridor::nn::TchEvaluator;
use quoridor::parallel::{
    game_seed, run_cross_game_selfplay, run_parallel_selfplay, BatchingServer, ParallelSelfPlay,
    SelfPlayConfig,
};
use quoridor::{
    legal_mask, play_self_play_game, GameConfig, GameOutcome, GameState, Rng, ACTION_COUNT,
};
use tch::Device;

const MODEL: &str = "python/artifacts/model.pt";

/// Trivial evaluator: uniform priors over legal actions, value 0 (one Vec per
/// leaf — the realistic per-leaf allocation), no net. Isolates tree cost.
struct Trivial;
impl Evaluator for Trivial {
    fn evaluate(&self, s: &GameState) -> (Vec<(usize, f32)>, f32) {
        let mask = legal_mask(s);
        let idxs: Vec<usize> = (0..ACTION_COUNT).filter(|&i| mask[i]).collect();
        let p = 1.0 / idxs.len() as f32;
        (idxs.into_iter().map(|i| (i, p)).collect(), 0.0f32)
    }
}

/// Wraps a `&TchEvaluator` as a [`BatchEvaluator`], counting forward calls and
/// total states so section (b) can report the mean realized batch size.
struct CountingBatch<'a> {
    inner: &'a TchEvaluator,
    states: AtomicU64,
    calls: AtomicU64,
}
impl<'a> CountingBatch<'a> {
    fn new(inner: &'a TchEvaluator) -> Self {
        CountingBatch {
            inner,
            states: AtomicU64::new(0),
            calls: AtomicU64::new(0),
        }
    }
    fn mean_batch(&self) -> f64 {
        let c = self.calls.load(Ordering::Relaxed);
        if c == 0 {
            0.0
        } else {
            self.states.load(Ordering::Relaxed) as f64 / c as f64
        }
    }
}
impl BatchEvaluator for CountingBatch<'_> {
    fn evaluate_batch(&self, states: &[GameState]) -> Vec<(Vec<(usize, f32)>, f32)> {
        self.states.fetch_add(states.len() as u64, Ordering::Relaxed);
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.inner.evaluate_batch(states)
    }
}

fn env_secs() -> f64 {
    std::env::var("MCTSBENCH_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.5)
}

fn want_fp16(dev: Device) -> bool {
    dev.is_cuda()
        && matches!(
            std::env::var("QUORIDOR_FP16").ok().as_deref(),
            Some("1") | Some("true")
        )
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

/// Visit-distribution L1 distance (normalized) between two searches over the same
/// root (matching by action; missing actions count as 0).
fn visit_l1(a: &SearchResult, b: &SearchResult) -> f64 {
    let ta: u32 = a.visit_counts.iter().map(|&(_, n)| n).sum();
    let tb: u32 = b.visit_counts.iter().map(|&(_, n)| n).sum();
    if ta == 0 || tb == 0 {
        return f64::NAN;
    }
    let mut l1 = 0.0;
    for &(action, na) in &a.visit_counts {
        let nb = b
            .visit_counts
            .iter()
            .find(|&&(x, _)| x == action)
            .map(|&(_, n)| n)
            .unwrap_or(0);
        l1 += (na as f64 / ta as f64 - nb as f64 / tb as f64).abs();
    }
    l1
}

// ---------------------------------------------------------------------------
// (a) pure-tree sims/sec — optimized vs frozen reference.
// ---------------------------------------------------------------------------
fn section_a() {
    println!("=== (a) PURE-TREE sims/sec (trivial eval, single thread, start pos) ===");
    let root = GameState::start();
    // warm
    let _ = run_mcts(root, &Trivial, 800, DEFAULT_C_PUCT);
    let _ = run_mcts_reference(root, &Trivial, 800, DEFAULT_C_PUCT);

    println!("  {:<22} {:>5} {:>14} {:>12}", "variant", "n", "sims/sec", "us/sim");
    for &n in &[800u32, 1600] {
        let reps = 40u32;
        // optimized
        let st = Instant::now();
        let mut sink = 0u64;
        for _ in 0..reps {
            sink += run_mcts(root, &Trivial, n, DEFAULT_C_PUCT).best_action as u64;
        }
        let el = st.elapsed().as_secs_f64();
        let sims = reps as f64 * n as f64;
        println!(
            "  {:<22} {:>5} {:>14.0} {:>12.3}   [sink={}]",
            "run_mcts (optimized)", n, sims / el, el / sims * 1e6, sink & 1
        );
        // reference
        let st = Instant::now();
        let mut sink = 0u64;
        for _ in 0..reps {
            sink += run_mcts_reference(root, &Trivial, n, DEFAULT_C_PUCT).best_action as u64;
        }
        let el = st.elapsed().as_secs_f64();
        println!(
            "  {:<22} {:>5} {:>14.0} {:>12.3}   [sink={}]",
            "run_mcts_reference", n, sims / el, el / sims * 1e6, sink & 1
        );
    }
    println!();
}

// ---------------------------------------------------------------------------
// (b) single-search virtual-loss sims/sec with the net.
// ---------------------------------------------------------------------------
fn section_b(ev: &TchEvaluator, label: &str) {
    println!("=== (b) SINGLE-SEARCH sims/sec via run_mcts_batched ({label}) ===");
    let root = GameState::start();
    let n_sims = 400u32;

    // Sequential reference (batch_l = 1) for the strength comparison.
    let seq = run_mcts(root, ev, n_sims, DEFAULT_C_PUCT);

    println!(
        "  {:>7} {:>5} {:>12} {:>11} {:>11} {:>9}",
        "batch_l", "n_vl", "sims/sec", "mean_batch", "best_act", "visitL1"
    );
    for &n_vl in &[1u32, 3] {
        for &batch_l in &[1usize, 2, 4, 8, 16, 32] {
            let cfg = BatchedConfig {
                batch_l,
                n_vl,
                max_collisions: batch_l as u32,
                early_stop: false,
                fpu_reduction: f32::NAN,
                forced_k: 0.0,
                solver: false,
                eval_tt: false,
            };
            let cnt = CountingBatch::new(ev);
            // warm
            let _ = run_mcts_batched(root, &cnt, n_sims.min(64), DEFAULT_C_PUCT, cfg);
            let cnt = CountingBatch::new(ev);
            if ev.device().is_cuda() {
                tch::Cuda::synchronize(0);
            }
            let st = Instant::now();
            let res = run_mcts_batched(root, &cnt, n_sims, DEFAULT_C_PUCT, cfg);
            if ev.device().is_cuda() {
                tch::Cuda::synchronize(0);
            }
            let el = st.elapsed().as_secs_f64();
            let agree = if res.best_action == seq.best_action { "==seq" } else { "DIFF" };
            println!(
                "  {:>7} {:>5} {:>12.0} {:>11.2} {:>11} {:>9.4}",
                batch_l,
                n_vl,
                n_sims as f64 / el,
                cnt.mean_batch(),
                agree,
                visit_l1(&res, &seq),
            );
        }
    }
    println!();
}

// ---------------------------------------------------------------------------
// (c) cross-game self-play throughput vs the batched-forward ceiling.
// ---------------------------------------------------------------------------

/// Measure the batched-forward ceiling (positions/sec) for `ev` at `batch`.
/// Uses `evaluate_batch_pinned` — the EXACT path the `BatchingServer` runs — so
/// the ceiling is comparable to the server's achieved pos/sec and util% is
/// bounded by ~100% (the allocating `evaluate_batch` is slower, which made the
/// ceiling a conservative underestimate and pushed util% above 100%).
fn forward_ceiling(ev: &mut TchEvaluator, batch: usize) -> f64 {
    let probe: Vec<GameState> = std::iter::repeat(GameState::start()).take(batch).collect();
    let mut out = Vec::new();
    ev.evaluate_batch_pinned(&probe, &mut out);
    if ev.device().is_cuda() {
        tch::Cuda::synchronize(0);
    }
    let reps: u32 = if batch >= 256 { 60 } else { 300 };
    let st = Instant::now();
    for _ in 0..reps {
        ev.evaluate_batch_pinned(&probe, &mut out);
    }
    if ev.device().is_cuda() {
        tch::Cuda::synchronize(0);
    }
    let el = st.elapsed().as_secs_f64();
    (reps as f64 * batch as f64) / el
}

fn section_c(device: Device, half: bool, label: &str) {
    let secs = env_secs();
    println!("=== (c) CROSS-GAME self-play pos/sec ({label}, {secs:.1}s/config) ===");
    println!("  L6: batch_l>1 runs within-tree virtual-loss waves so K = b_max/batch_l");
    println!("      games (threads) fill b_max instead of K = b_max single-leaf threads.");
    println!("  NOTE: 'ceiling' is the forward at EXACTLY b_max (under nn-cudagraph the");
    println!("        CUDA graph fires there). Self-play coalesces waves of meanB<b_max,");
    println!("        so the graph does NOT fire in self-play — GPUutil% is measured");
    println!("        against the b_max ceiling and slightly understates eager-forward use.");
    println!(
        "  {:>6} {:>4} {:>4} {:>6} {:>13} {:>11} {:>10} {:>9} {:>9}",
        "b_max", "bl", "K", "nsims", "pos/sec", "ceiling", "GPUutil%", "meanB", "games/s"
    );

    for &b_max in &[64usize, 256, 1024] {
        let mut ev = TchEvaluator::with_config_capacity(MODEL, device, half, b_max)
            .expect("load model");
        let ceiling = forward_ceiling(&mut ev, b_max);
        let server = BatchingServer::new(ev, Duration::from_micros(300));

        // (batch_l, K) pairs. batch_l=1 is the legacy single-leaf regime (K threads
        // fill K of b_max); batch_l>1 is L6 (K = b_max/batch_l threads fill b_max).
        // The combined batching lets a handful of threads saturate the GPU.
        let mut configs: Vec<(usize, usize)> = vec![
            (1, 1),           // batch-1 floor
            (1, 32),          // legacy partial
            (1, b_max),       // legacy full occupancy (needs b_max threads)
        ];
        for &bl in &[8usize, 16, 32] {
            if bl <= b_max {
                configs.push((bl, b_max / bl)); // L6: few threads fill b_max
            }
        }
        configs.retain(|&(bl, k)| bl >= 1 && k >= 1);

        for &(batch_l, k) in &configs {
            for &n_sims in &[160u32, 800] {
                let cfg = SelfPlayConfig {
                    k_games: k,
                    n_sims,
                    c_puct: DEFAULT_C_PUCT,
                    max_plies: 80,
                    duration: Duration::from_secs_f64(secs),
                    seed: 0xC0FFEE ^ ((k as u64) << 8 ^ batch_l as u64),
                    batch_l,
                    n_vl: 1,
                };
                let stats = run_cross_game_selfplay(&server, cfg);
                let pps = stats.positions_per_sec();
                println!(
                    "  {:>6} {:>4} {:>4} {:>6} {:>13.0} {:>11.0} {:>10.1} {:>9.1} {:>9.2}",
                    b_max,
                    batch_l,
                    k,
                    n_sims,
                    pps,
                    ceiling,
                    100.0 * pps / ceiling,
                    stats.mean_batch(),
                    stats.games_per_sec(),
                );
            }
        }
        drop(server);
        println!();
    }
}

/// (c') CROSS-GAME self-play pos/sec driven by the sm_121 custom CUDA engine —
/// the same `run_cross_game_selfplay` path as section (c) but with an
/// [`Sm121Evaluator`]-backed [`BatchingServer`], so its pos/sec is directly
/// comparable to the torch section above. Only compiled when the engine is linked.
#[cfg(all(feature = "nn-sm121", target_os = "linux", sm121_engine))]
fn section_c_sm121() {
    use quoridor::nn_sm121::Sm121Evaluator;
    const SM121_DIR: &str = "python/artifacts/sm121";
    let secs = env_secs();
    println!("=== (c') CROSS-GAME self-play pos/sec (SM121 engine, {secs:.1}s/config) ===");
    println!(
        "  {:>6} {:>4} {:>4} {:>6} {:>13} {:>9} {:>9}",
        "b_max", "bl", "K", "nsims", "pos/sec", "meanB", "games/s"
    );
    for &b_max in &[64usize, 256, 1024] {
        let ev = match Sm121Evaluator::with_capacity(SM121_DIR, b_max) {
            Ok(e) => e,
            Err(err) => {
                eprintln!("  sm121 create failed (b_max={b_max}): {err}");
                continue;
            }
        };
        let server = BatchingServer::new(ev, Duration::from_micros(300));
        let mut configs: Vec<(usize, usize)> = vec![(1, b_max)];
        for &bl in &[8usize, 16, 32] {
            if bl <= b_max {
                configs.push((bl, b_max / bl));
            }
        }
        for &(batch_l, k) in &configs {
            for &n_sims in &[160u32, 800] {
                let cfg = SelfPlayConfig {
                    k_games: k,
                    n_sims,
                    c_puct: DEFAULT_C_PUCT,
                    max_plies: 80,
                    duration: Duration::from_secs_f64(secs),
                    seed: 0x5121 ^ ((k as u64) << 8 ^ batch_l as u64),
                    batch_l,
                    n_vl: 1,
                };
                let stats = run_cross_game_selfplay(&server, cfg);
                println!(
                    "  {:>6} {:>4} {:>4} {:>6} {:>13.0} {:>9.1} {:>9.2}",
                    b_max,
                    batch_l,
                    k,
                    n_sims,
                    stats.positions_per_sec(),
                    stats.mean_batch(),
                    stats.games_per_sec(),
                );
            }
        }
        drop(server);
        println!();
    }
}

/// Byte-compare two flattened self-play runs (the Phase-5.3 identical-results check).
fn samples_identical(a: &[GameOutcome], b: &[GameOutcome]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for (ga, gb) in a.iter().zip(b) {
        if ga.plies != gb.plies || ga.samples.len() != gb.samples.len() {
            return false;
        }
        for (sa, sb) in ga.samples.iter().zip(&gb.samples) {
            // Bit-compare state/policy (like value) so this is exactly as strict
            // as to_bits() — f32 `==` would equate +0.0/-0.0 and reject NaN.
            if !sa.state.iter().zip(&sb.state).all(|(x, y)| x.to_bits() == y.to_bits())
                || !sa.policy.iter().zip(&sb.policy).all(|(x, y)| x.to_bits() == y.to_bits())
                || sa.value.to_bits() != sb.value.to_bits()
                || sa.player != sb.player
            {
                return false;
            }
        }
    }
    true
}

// ---------------------------------------------------------------------------
// (d) sample-recording self-play: sequential vs parallel (Phase 5.3 done-when).
// ---------------------------------------------------------------------------
fn section_d(device: Device, half: bool, label: &str) {
    println!("=== (d) SAMPLE-RECORDING self-play: sequential vs parallel ({label}) ===");
    println!("  proves: games/sec improves with K workers AND samples are byte-identical (CPU/fp32).");
    let games = 12u32;
    let base_seed = 0x5E1F_5E1Fu64;
    let mut gc = GameConfig::default();
    gc.params.n_sims = 128;
    gc.move_cap = 50;
    gc.use_root_noise = true;

    // Sequential GOLD baseline: raw evaluator, per-game seeds.
    let raw = TchEvaluator::with_config(MODEL, device, half).expect("load raw");
    let t0 = Instant::now();
    let mut seq: Vec<GameOutcome> = Vec::with_capacity(games as usize);
    for i in 0..games {
        let mut rng = Rng::new(game_seed(base_seed, i));
        seq.push(play_self_play_game(GameState::start(), &raw, &gc, &mut rng));
    }
    let seq_s = t0.elapsed().as_secs_f64();
    drop(raw);
    let seq_gps = games as f64 / seq_s;
    let seq_plies: u64 = seq.iter().map(|g| g.plies as u64).sum();

    println!(
        "  {:<10} {:>3} {:>10} {:>10} {:>9} {:>11}",
        "mode", "K", "games/s", "plies/s", "speedup", "samples"
    );
    println!(
        "  {:<10} {:>3} {:>10.2} {:>10.0} {:>9} {:>11}",
        "sequential", 1, seq_gps, seq_plies as f64 / seq_s, "1.00x", "gold"
    );
    // Byte-equality is a CPU/fp32 guarantee only — on CUDA/fp16 the forward is
    // not batch-invariant (varying batch size selects different GEMM/cuDNN algos
    // with different rounding), so a sequential-vs-parallel mismatch there is
    // EXPECTED, not a contract violation. Only hard-assert on the strict path.
    let strict = matches!(device, Device::Cpu) && !half;
    for &k in &[2usize, 4, 8, 16] {
        let ev = TchEvaluator::with_config_capacity(MODEL, device, half, k).expect("load server ev");
        let server = BatchingServer::new(ev, Duration::from_micros(300));
        let t0 = Instant::now();
        let par = run_parallel_selfplay(&server, games, base_seed, &gc, ParallelSelfPlay::sequential(k));
        let el = t0.elapsed().as_secs_f64();
        drop(server);
        let plies: u64 = par.iter().map(|g| g.plies as u64).sum();
        let gps = games as f64 / el;
        let identical = samples_identical(&seq, &par);
        println!(
            "  {:<10} {:>3} {:>10.2} {:>10.0} {:>8.2}x {:>11}",
            "parallel",
            k,
            gps,
            plies as f64 / el,
            gps / seq_gps,
            if identical { "IDENTICAL" } else { "MISMATCH!!" }
        );
        if strict {
            assert!(identical, "Phase 5.3 CONTRACT VIOLATION: parallel K={k} samples differ from sequential");
        } else if !identical {
            println!("  (note: CUDA/fp16 forward not batch-invariant; sample mismatch expected, not a contract violation)");
        }
    }
    println!();
}

/// Section (o): hands-(0,0) ORACLE TABLE BUILD cost (sprint item A.7).
///
/// One `solve_board` is a ~13k-state retrograde DP over the real movegen; the
/// oracle LRU pays it once per distinct wall board, so this number is the whole
/// cost model for the endgame hooks. Pre-registered target: **< 5 ms** per
/// build on the K4. Needs no model and no GPU — `MCTSBENCH_SECTION=oracle`.
fn section_oracle() {
    use quoridor::solve::{solve_board, Oracle};
    use quoridor::{generate_all_moves, MoveBuf};

    println!("=== (o) hands-(0,0) oracle table build ===");
    let mut rng = Rng::new(0x0AC1E_D15C_0DE5);
    let mut boards: Vec<GameState> = Vec::new();
    while boards.len() < 24 {
        let plies = 8 + rng.below(60);
        let mut s = quoridor::random_state(&mut rng, plies);
        if s.is_terminal() {
            continue;
        }
        s.walls_left = [0, 0];
        boards.push(s);
    }

    let mut worst = Duration::ZERO;
    let total = Instant::now();
    for s in &boards {
        let t = Instant::now();
        let table = solve_board(s);
        let e = t.elapsed();
        worst = worst.max(e);
        // Keep the table alive past the timer so LLVM cannot elide the DP.
        std::hint::black_box(table.status.len());
    }
    let mean = total.elapsed().as_secs_f64() / boards.len() as f64;
    println!(
        "  build: mean {:.2} ms, worst {:.2} ms over {} distinct boards (target < 5 ms)",
        mean * 1e3,
        worst.as_secs_f64() * 1e3,
        boards.len()
    );

    // Amortisation: the LRU must make a repeat query free.
    let mut oracle = Oracle::new(64);
    let t = Instant::now();
    for s in &boards {
        let _ = oracle.value(s);
    }
    let cold = t.elapsed();
    let t = Instant::now();
    for _ in 0..40 {
        for s in &boards {
            let _ = oracle.value(s);
        }
    }
    let warm = t.elapsed().as_secs_f64() / 40.0;
    println!(
        "  memoized query: cold {:.2} ms/board, warm {:.3} us/board ({} builds, {} hits)",
        cold.as_secs_f64() * 1e3 / boards.len() as f64,
        warm * 1e6 / boards.len() as f64,
        oracle.builds,
        oracle.hits
    );

    // Item B: the one-bitmask rules must be orders of magnitude cheaper than a
    // build — that is the entire reason they are tested first in the leaf hook.
    let mut probes: Vec<GameState> = Vec::new();
    let mut buf = MoveBuf::new();
    for s in &boards {
        let mut c = *s;
        for _ in 0..6 {
            if c.is_terminal() {
                break;
            }
            generate_all_moves(&c, &mut buf);
            let n = buf.as_slice().len();
            let mv = buf.as_slice()[rng.below(n as u32) as usize];
            c.make_move(mv);
            probes.push(c);
        }
    }
    let t = Instant::now();
    let mut fired = 0usize;
    for _ in 0..50 {
        for p in &probes {
            if quoridor::endgame::bitmask_terminal_win(p) == Some(true) {
                fired += 1;
            }
        }
    }
    let per = t.elapsed().as_secs_f64() / (50.0 * probes.len() as f64);
    println!(
        "  bitmask rules: {:.3} us/probe over {} positions ({fired} firings)\n",
        per * 1e6,
        probes.len()
    );
}

fn main() {
    // Model-free sections first: `MCTSBENCH_SECTION=oracle` must run on a box
    // with no checkpoint and no GPU.
    if std::env::var("MCTSBENCH_SECTION").as_deref() == Ok("oracle") {
        section_oracle();
        return;
    }
    if !std::path::Path::new(MODEL).exists() {
        eprintln!("missing {MODEL}; run `python python/export_torchscript.py` first");
        std::process::exit(1);
    }

    let cuda = tch::Cuda::is_available();
    println!(
        "mctsbench: cuda={cuda} count={} name={:?}\n",
        tch::Cuda::device_count(),
        gpu_name()
    );

    // Fast path: run ONLY section (d) (sample-recording self-play sequential vs
    // parallel — the Phase-5.3 done-when) and return. CPU always; CUDA too if
    // available (device/dtype mirroring the full run below).
    if std::env::var("MCTSBENCH_SECTION").as_deref() == Ok("d") {
        section_d(Device::Cpu, false, "CPU-fp32");
        if cuda {
            let half = want_fp16(Device::Cuda(0));
            section_d(Device::Cuda(0), half, if half { "CUDA-fp16" } else { "CUDA-fp32" });
        }
        return;
    }

    // sm_121-only fast path: pure-tree (a) + the sm121 cross-game self-play (c'),
    // skipping the torch sections. Useful on a GB10 where the libtorch nvrtc JIT
    // fuser cannot target sm_121 (so torch CUDA forwards abort) — the custom
    // engine has no such dependency. Enabled by QUORIDOR_ENGINE=sm121.
    #[cfg(all(feature = "nn-sm121", target_os = "linux", sm121_engine))]
    if std::env::var("QUORIDOR_ENGINE").as_deref() == Ok("sm121") {
        section_a();
        section_c_sm121();
        return;
    }

    // (a) pure tree — no net.
    section_a();

    // (b) single-search with the net. CPU always; CUDA (fp16 if opted in) too.
    let cpu = TchEvaluator::with_config(MODEL, Device::Cpu, false).expect("cpu load");
    section_b(&cpu, "CPU-fp32");
    if cuda {
        let half = want_fp16(Device::Cuda(0));
        let g = TchEvaluator::with_config(MODEL, Device::Cuda(0), half).expect("cuda load");
        section_b(&g, if half { "CUDA-fp16" } else { "CUDA-fp32" });
        drop(g);
    }
    drop(cpu);

    // (c) cross-game self-play.
    if cuda {
        let half = want_fp16(Device::Cuda(0));
        section_c(Device::Cuda(0), half, if half { "CUDA-fp16" } else { "CUDA-fp32" });
    } else {
        section_c(Device::Cpu, false, "CPU-fp32");
    }

    // (c') sm_121 custom-engine cross-game self-play — pos/sec vs the torch path.
    #[cfg(all(feature = "nn-sm121", target_os = "linux", sm121_engine))]
    section_c_sm121();

    // (d) sample-recording self-play: sequential vs parallel (Phase 5.3 done-when).
    section_d(Device::Cpu, false, "CPU-fp32");
    if cuda {
        let half = want_fp16(Device::Cuda(0));
        section_d(Device::Cuda(0), half, if half { "CUDA-fp16" } else { "CUDA-fp32" });
    }
}
