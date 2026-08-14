//! ONNX Runtime backend acceptance gate — the `nn-ort` twin of `trt_accept`.
//!
//! Compares the decision that actually matters to MCTS — the **masked argmax
//! over legal actions** — plus value MAE, across N diverse REAL positions
//! (the `gen_states` sampler), between the production tch fp32 reference and
//! the ORT CUDA-EP session over the acceptance-gated ONNX export.
//!
//! Usage:  ort_accept <champion.pt> <model.onnx>
//! Env:    QUORIDOR_NSTATES        sample size (default 8192)
//!         QUORIDOR_SEED           sampler seed (default 20260630)
//!         QUORIDOR_TRT_MIN_AGREE  min masked-argmax agreement % (default 99.5)
//!         QUORIDOR_TRT_MAX_VMAE   max value MAE (default 0.005)
//!         ORT_DYLIB_PATH          onnxruntime.dll/so with the CUDA EP
//!
//! Exit codes: 0 ACCEPT, 1 REFUSE/load-failure, 2 usage/reference failure.

fn env_u64(k: &str, d: u64) -> u64 {
    std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}
fn env_f64(k: &str, d: f64) -> f64 {
    std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}

fn main() {
    std::process::exit(run());
}

#[cfg(feature = "nn-ort")]
fn run() -> i32 {
    use quoridor::nn::TchEvaluator;
    use quoridor::nn_ort::OrtEvaluator;
    use quoridor::{generate_all_moves, GameState, MoveBuf, Rng};

    let mut args = std::env::args().skip(1);
    let (Some(champion), Some(model)) = (args.next(), args.next()) else {
        eprintln!("usage: ort_accept <champion.pt> <model.onnx>");
        return 2;
    };
    let n_states = env_u64("QUORIDOR_NSTATES", 8192) as usize;
    let seed = env_u64("QUORIDOR_SEED", 20260630);
    let min_agree = env_f64("QUORIDOR_TRT_MIN_AGREE", 99.5);
    let max_vmae = env_f64("QUORIDOR_TRT_MAX_VMAE", 0.005);
    // Gate at a production-realistic batch size.
    const CHUNK: usize = 256;

    // ---- the gen_states diversity sampler (depth buckets x pawn bias) ---- //
    const DEPTH_BUCKETS: &[(u32, u32)] = &[(2, 12), (12, 30), (30, 55), (55, 90), (90, 140)];
    const PAWN_BIAS: &[u32] = &[10, 30, 50, 75, 95];

    fn play_biased(rng: &mut Rng, depth: u32, bias: u32) -> GameState {
        let mut buf = MoveBuf::new();
        loop {
            let mut s = GameState::start();
            for _ in 0..depth {
                if s.is_terminal() {
                    s = GameState::start();
                }
                generate_all_moves(&s, &mut buf);
                let moves = buf.as_slice();
                if moves.is_empty() {
                    break;
                }
                let want_pawn = rng.below(100) < bias;
                let n_pawn = moves.iter().filter(|m| !m.is_wall()).count();
                let n_wall = moves.len() - n_pawn;
                let pick_pawn = if want_pawn { n_pawn > 0 } else { n_wall == 0 };
                let target = if pick_pawn { n_pawn } else { n_wall } as u32;
                let mut k = rng.below(target) as usize;
                let mut chosen = moves[0];
                for &m in moves {
                    if m.is_wall() != pick_pawn {
                        if k == 0 {
                            chosen = m;
                            break;
                        }
                        k -= 1;
                    }
                }
                s.make_move(chosen);
            }
            if !s.is_terminal() {
                return s;
            }
        }
    }

    eprintln!("ort_accept: sampling {n_states} diverse states (seed {seed})…");
    let mut rng = Rng::new(seed);
    let mut states: Vec<GameState> = Vec::with_capacity(n_states);
    for i in 0..n_states {
        let (lo, hi) = DEPTH_BUCKETS[i % DEPTH_BUCKETS.len()];
        let depth = lo + rng.below(hi - lo);
        let bias = PAWN_BIAS[(i / DEPTH_BUCKETS.len()) % PAWN_BIAS.len()];
        states.push(play_biased(&mut rng, depth, bias));
    }

    // ---- reference: the PRODUCTION tch fp32 path. ---- //
    let reference = match TchEvaluator::with_config_capacity(
        &champion,
        quoridor::nn::select_device(),
        false,
        CHUNK,
    ) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("ort_accept: failed to load tch reference {champion}: {e}");
            return 2;
        }
    };
    let ort = match OrtEvaluator::with_capacity(&model, CHUNK) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("ort_accept: failed to build ORT session {model}: {e}");
            return 1;
        }
    };

    // ---- compare per-state masked argmax + value across chunked forwards. -- //
    let argmax = |priors: &[(usize, f32)]| -> usize {
        let mut best = priors[0];
        for &(i, p) in priors.iter().skip(1) {
            if p > best.1 {
                best = (i, p);
            }
        }
        best.0
    };
    let mut agree = 0usize;
    let mut v_abs_sum = 0.0f64;
    let mut v_abs_max = 0.0f64;
    let start = std::time::Instant::now();
    for chunk in states.chunks(CHUNK) {
        let r_ref = reference.evaluate_batch(chunk);
        let r_ort = ort.evaluate_batch(chunk);
        assert_eq!(r_ref.len(), r_ort.len());
        for ((rp, rv), (op, ov)) in r_ref.iter().zip(&r_ort) {
            assert_eq!(rp.len(), op.len(), "legal-set size mismatch (mask bug)");
            if argmax(rp) == argmax(op) {
                agree += 1;
            }
            let dv = (rv - ov).abs() as f64;
            v_abs_sum += dv;
            v_abs_max = v_abs_max.max(dv);
        }
    }
    let secs = start.elapsed().as_secs_f64();

    // Throughput read on the same session: pure ORT forwards at CHUNK.
    let bench_start = std::time::Instant::now();
    let mut bench_n = 0usize;
    for chunk in states.chunks(CHUNK).take(16) {
        let _ = ort.evaluate_batch(chunk);
        bench_n += chunk.len();
    }
    let bench_pps = bench_n as f64 / bench_start.elapsed().as_secs_f64();

    let agree_pct = 100.0 * agree as f64 / n_states as f64;
    let vmae = v_abs_sum / n_states as f64;
    let pass = agree_pct >= min_agree && vmae <= max_vmae;
    println!(
        "ORT_ACCEPT n={n_states} agree={agree_pct:.3}% (min {min_agree}%) disagree={} \
         value_mae={vmae:.2e} (max_allowed {max_vmae:.0e}) value_max={v_abs_max:.2e} \
         ort_pps@{CHUNK}={bench_pps:.0} secs={secs:.1} verdict={}",
        n_states - agree,
        if pass { "ACCEPT" } else { "REFUSE" }
    );
    if pass {
        0
    } else {
        1
    }
}

#[cfg(not(feature = "nn-ort"))]
fn run() -> i32 {
    eprintln!("ort_accept: build with --features nn-ort");
    2
}
