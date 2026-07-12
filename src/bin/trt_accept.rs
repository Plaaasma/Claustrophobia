//! `trt_accept` — TensorRT engine ACCEPTANCE GATE (`--features nn-trt`, Spark-only).
//!
//! The production contract from docs/trt_probe.md §5: before ANY generator serves
//! a freshly built `.plan`, it must agree with the tch fp32 reference on the
//! decision that actually matters to MCTS — the **masked argmax over legal
//! actions** — across N=8192 diverse REAL positions (the `gen_states` sampler:
//! depth-bucket x pawn-bias sweeps spanning opening -> endgame), plus a value
//! tolerance. Random binary planes are far out-of-distribution and pessimistic
//! (probe §3); real positions are the honest gate.
//!
//! Usage:   trt_accept <champion.pt> <engine.plan>
//! Env:     QUORIDOR_NSTATES        sample size (default 8192)
//!          QUORIDOR_SEED           sampler seed (default 20260630)
//!          QUORIDOR_TRT_MIN_AGREE  min masked-argmax agreement % (default 99.5)
//!          QUORIDOR_TRT_MAX_VMAE   max mean |Δvalue| (default 0.005 — probe
//!                                  measured 1.8e-4 for fp16, so 0.005 is a
//!                                  ~25x-margin sanity bound, not a tight pin)
//! Exit:    0 = ACCEPT (serve the plan), nonzero = REFUSE (keep tch).
//!
//! `runs/farm/build_trt_engine.sh` runs this after every engine build; a nonzero
//! exit keeps the generator on the tch backend — datagen never stalls.

#[cfg(all(feature = "nn-trt", target_os = "linux", trt_engine))]
fn env_u64(key: &str, default: u64) -> u64 {
    std::env::var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

#[cfg(all(feature = "nn-trt", target_os = "linux", trt_engine))]
fn env_f64(key: &str, default: f64) -> f64 {
    std::env::var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn main() {
    std::process::exit(run());
}

#[cfg(all(feature = "nn-trt", target_os = "linux", trt_engine))]
fn run() -> i32 {
    use quoridor::nn::TchEvaluator;
    use quoridor::nn_trt::TrtEvaluator;
    use quoridor::{generate_all_moves, GameState, MoveBuf, Rng};

    let mut args = std::env::args().skip(1);
    let (Some(champion), Some(plan)) = (args.next(), args.next()) else {
        eprintln!("usage: trt_accept <champion.pt> <engine.plan>");
        return 2;
    };
    let n_states = env_u64("QUORIDOR_NSTATES", 8192) as usize;
    let seed = env_u64("QUORIDOR_SEED", 20260630);
    let min_agree = env_f64("QUORIDOR_TRT_MIN_AGREE", 99.5);
    let max_vmae = env_f64("QUORIDOR_TRT_MAX_VMAE", 0.005);
    // Gate at a production-realistic batch size (the probe's opt point).
    const CHUNK: usize = 256;

    // ---- the gen_states diversity sampler (depth buckets x pawn bias) ---- //
    const DEPTH_BUCKETS: &[(u32, u32)] =
        &[(2, 12), (12, 30), (30, 55), (55, 90), (90, 140)];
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

    eprintln!("trt_accept: sampling {n_states} diverse states (seed {seed})…");
    let mut rng = Rng::new(seed);
    let mut states: Vec<GameState> = Vec::with_capacity(n_states);
    for i in 0..n_states {
        let (lo, hi) = DEPTH_BUCKETS[i % DEPTH_BUCKETS.len()];
        let depth = lo + rng.below(hi - lo);
        let bias = PAWN_BIAS[(i / DEPTH_BUCKETS.len()) % PAWN_BIAS.len()];
        states.push(play_biased(&mut rng, depth, bias));
    }

    // ---- reference: the PRODUCTION tch fp32 path (same config the fallback
    //      backend runs), on the same device selection as production. ---- //
    let reference = match TchEvaluator::with_config_capacity(
        &champion,
        quoridor::nn::select_device(),
        false,
        CHUNK,
    ) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("trt_accept: failed to load tch reference {champion}: {e}");
            return 2;
        }
    };
    let trt = match TrtEvaluator::with_capacity(&plan, CHUNK) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("trt_accept: failed to load TRT engine {plan}: {e}");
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
        let r_trt = trt.evaluate_batch(chunk);
        assert_eq!(r_ref.len(), r_trt.len());
        for ((rp, rv), (tp, tv)) in r_ref.iter().zip(&r_trt) {
            assert_eq!(rp.len(), tp.len(), "legal-set size mismatch (mask bug)");
            if argmax(rp) == argmax(tp) {
                agree += 1;
            }
            let dv = (rv - tv).abs() as f64;
            v_abs_sum += dv;
            v_abs_max = v_abs_max.max(dv);
        }
    }
    let secs = start.elapsed().as_secs_f64();

    let agree_pct = 100.0 * agree as f64 / n_states as f64;
    let vmae = v_abs_sum / n_states as f64;
    let pass = agree_pct >= min_agree && vmae <= max_vmae;
    println!(
        "TRT_ACCEPT n={n_states} agree={agree_pct:.3}% (min {min_agree}%) disagree={} \
         value_mae={vmae:.2e} (max_allowed {max_vmae:.0e}) value_max={v_abs_max:.2e} \
         secs={secs:.1} verdict={}",
        n_states - agree,
        if pass { "ACCEPT" } else { "REFUSE" }
    );
    if pass {
        0
    } else {
        1
    }
}

#[cfg(not(all(feature = "nn-trt", target_os = "linux", trt_engine)))]
fn run() -> i32 {
    eprintln!(
        "trt_accept: the TRT backend is not compiled into this binary (build with \
         --features nn-trt on a Linux box with TensorRT headers + libs)"
    );
    2
}
