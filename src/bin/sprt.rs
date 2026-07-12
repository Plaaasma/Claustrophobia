//! `sprt` — sequential probability ratio test between two SEARCH CONFIGS of the
//! SAME net (`--features nn`): champion = `batch_l` A, challenger = `batch_l` B,
//! identical checkpoint/sims/c_puct. Answers "does the batched search itself
//! change playing strength?" with fishtest-style early stopping.
//!
//! Design: paired color-swapped games (the eval module's CRN pairing) played in
//! parallel through two BatchingServers; after every chunk the trinomial GSPRT
//! log-likelihood ratio is updated for H0: elo = ELO0 (challenger worse) vs
//! H1: elo = ELO1 (no regression). LLR >= log((1-beta)/alpha) accepts H1,
//! LLR <= log(beta/(1-alpha)) accepts H0. The batch-1 side's search is the EXACT
//! single-leaf search (BatchedConfig::sequential() is bit-identical to run_mcts);
//! cross-game co-batching on the server does not alter it (CPU/fp32-contract
//! batching; on CUDA statistically neutral and identical for both arms).
//!
//! Env knobs:
//!   QUORIDOR_CHECKPOINT (default webapp/champion.pt)   net BOTH sides play
//!   QUORIDOR_NSIMS      (default 1600)                 sims per move, both sides
//!   QUORIDOR_BATCH_A    (default 1)                    champion batch_l
//!   QUORIDOR_BATCH_B    (default 8)                    challenger batch_l
//!   QUORIDOR_MAX_PAIRS  (default 300)                  hard cap (600 games)
//!   QUORIDOR_CHUNK      (default 8)                    pairs per parallel chunk
//!   QUORIDOR_WORKERS    (default 16)                   concurrent games
//!   QUORIDOR_ELO0       (default -15)                  H0 elo (regression bound)
//!   QUORIDOR_ELO1      (default 0)                     H1 elo
//!   QUORIDOR_SEED       (default 0xSPRT)               master pair-seed stream
//!
//! Exit 0 with a verdict line: `SPRT=H1_ACCEPTED|H0_ACCEPTED|INCONCLUSIVE`.

use std::env;
use std::time::{Duration, Instant};

use quoridor::nn::TchEvaluator;
use quoridor::parallel::{run_parallel_eval_match_asym, BatchingServer};
use quoridor::{EvalConfig, Rng};

fn env_u64(key: &str, default: u64) -> u64 {
    env::var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}
fn env_f64(key: &str, default: f64) -> f64 {
    env::var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

/// Expected score for an elo difference (logistic).
fn elo_score(elo: f64) -> f64 {
    1.0 / (1.0 + 10f64.powf(-elo / 400.0))
}

/// Trinomial GSPRT log-likelihood ratio (fishtest's normal approximation):
/// `LLR = N (p1 - p0) (2 s̄ - p0 - p1) / (2 σ²)` with σ² the per-game score
/// variance. Returns 0 while the variance is degenerate (all-identical results).
fn gsprt_llr(w: u32, d: u32, l: u32, elo0: f64, elo1: f64) -> f64 {
    let n = (w + d + l) as f64;
    if n == 0.0 {
        return 0.0;
    }
    let s = (w as f64 + 0.5 * d as f64) / n;
    let var = (w as f64 * (1.0 - s).powi(2)
        + d as f64 * (0.5 - s).powi(2)
        + l as f64 * s.powi(2))
        / n;
    if var <= 1e-12 {
        return 0.0;
    }
    let (p0, p1) = (elo_score(elo0), elo_score(elo1));
    n * (p1 - p0) * (2.0 * s - p0 - p1) / (2.0 * var)
}

fn main() {
    let checkpoint = env::var("QUORIDOR_CHECKPOINT")
        .unwrap_or_else(|_| "webapp/champion.pt".to_string());
    let n_sims = env_u64("QUORIDOR_NSIMS", 1600) as u32;
    let batch_a = env_u64("QUORIDOR_BATCH_A", 1) as usize; // champion
    let batch_b = env_u64("QUORIDOR_BATCH_B", 8) as usize; // challenger
    let max_pairs = env_u64("QUORIDOR_MAX_PAIRS", 300) as usize;
    let chunk = (env_u64("QUORIDOR_CHUNK", 8) as usize).max(1);
    let workers = (env_u64("QUORIDOR_WORKERS", 16) as usize).max(1);
    let elo0 = env_f64("QUORIDOR_ELO0", -15.0);
    let elo1 = env_f64("QUORIDOR_ELO1", 0.0);
    let seed = env_u64("QUORIDOR_SEED", 0x5941_7274);
    let (alpha, beta) = (0.05f64, 0.05f64);
    let upper = ((1.0 - beta) / alpha).ln(); // accept H1
    let lower = (beta / (1.0 - alpha)).ln(); // accept H0

    let cfg = EvalConfig {
        n_games: 2, // per-pair bookkeeping only; pairing is driven by seeds below
        n_sims,
        move_cap: 200,
        race_shortcut: true,
        ..EvalConfig::default()
    };

    let device = quoridor::nn::select_device();
    let b_max_a = workers * batch_a.max(1);
    let b_max_b = workers * batch_b.max(1);
    let ev_a = TchEvaluator::with_config_capacity(&checkpoint, device, false, b_max_a)
        .expect("load champion evaluator");
    let ev_b = TchEvaluator::with_config_capacity(&checkpoint, device, false, b_max_b)
        .expect("load challenger evaluator");
    let champ_server = BatchingServer::new(ev_a, Duration::from_micros(300));
    let chall_server = BatchingServer::new(ev_b, Duration::from_micros(300));

    println!(
        "SPRT: {checkpoint} @ {n_sims} sims | champion batch_l={batch_a} vs challenger \
         batch_l={batch_b} | H0 elo={elo0} vs H1 elo={elo1} (alpha=beta=0.05, \
         bounds [{lower:.2}, {upper:.2}]) | up to {max_pairs} pairs"
    );

    let mut rng = Rng::new(seed);
    let (mut w, mut d, mut l) = (0u32, 0u32, 0u32);
    let started = Instant::now();
    let mut verdict = "INCONCLUSIVE";
    let mut pairs_done = 0usize;

    while pairs_done < max_pairs {
        let take = chunk.min(max_pairs - pairs_done);
        let pair_seeds: Vec<u64> = (0..take).map(|_| rng.next_u64()).collect();
        let r = run_parallel_eval_match_asym(
            &champ_server,
            &chall_server,
            &cfg,
            &pair_seeds,
            workers,
            batch_a,
            batch_b,
        );
        w += r.challenger_wins;
        d += r.draws;
        l += r.champion_wins;
        pairs_done += take;

        let llr = gsprt_llr(w, d, l, elo0, elo1);
        let n = w + d + l;
        let s = (w as f64 + 0.5 * d as f64) / n as f64;
        println!(
            "pairs {pairs_done:>4} | games {n:>4} | +{w} ={d} -{l} | score {s:.4} | \
             LLR {llr:+.3} in [{lower:.2}, {upper:.2}] | {:.0}s",
            started.elapsed().as_secs_f64()
        );
        if llr >= upper {
            verdict = "H1_ACCEPTED"; // no regression at the tested bounds
            break;
        }
        if llr <= lower {
            verdict = "H0_ACCEPTED"; // challenger (batch_b) is weaker
            break;
        }
    }

    let n = w + d + l;
    let s = (w as f64 + 0.5 * d as f64) / n.max(1) as f64;
    let elo = quoridor::elo_from_score(s);
    println!(
        "SPRT={verdict} | games {n} (+{w} ={d} -{l}) | challenger score {s:.4} \
         (elo {elo:+.1}) | {:.0}s",
        started.elapsed().as_secs_f64()
    );
    drop(chall_server);
    drop(champ_server);
}
