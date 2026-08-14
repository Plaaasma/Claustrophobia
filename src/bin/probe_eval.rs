//! Standalone PARALLEL gate probe: challenger vs champion with a configurable
//! opening regime — the discriminating test for "is a negative book-gate
//! reading real strength loss, or distribution mismatch?"
//!
//!   QUORIDOR_CHAMPION    champion .pt            (required)
//!   QUORIDOR_CHALLENGER  challenger .pt          (required)
//!   QUORIDOR_GAMES       total games, even       (default 200)
//!   QUORIDOR_NSIMS       sims per move           (default 512)
//!   QUORIDOR_MOVECAP     ply cap                 (default 200)
//!   QUORIDOR_BOOK        opening book jsonl; EMPTY/unset = standard start
//!   QUORIDOR_SEED        master seed             (default 20260708)
//!   QUORIDOR_SP_WORKERS / QUORIDOR_SP_BATCH_L    (default 16 / 8)
//!   QUORIDOR_CHAMPION_PLANES / QUORIDOR_CHALLENGER_PLANES
//!                        per-side input planes for CROSS-PLANE matches (e.g. a
//!                        16-plane anchor vs a 20-plane challenger); 0/unset =
//!                        the QUORIDOR_PLANES-seeded default. tch backend only.
//!   QUORIDOR_BACKEND=trt + QUORIDOR_TRT_ENGINE   TRT champion plan (challenger
//!                        plan is built+gated per run, exactly like the trainer
//!                        gate; any failure -> both nets tch, never mixed)
//!
//! Prints one summary line per run: games, W/L/D, win-rate, Elo, pentanomial.

use quoridor::parallel::BatchingServer;
use quoridor::{EvalConfig, Rng};
use std::time::Duration;

fn env_s(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.to_string())
}
fn env_u(k: &str, d: u64) -> u64 {
    std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}

fn main() {
    let champion = std::env::var("QUORIDOR_CHAMPION").expect("QUORIDOR_CHAMPION required");
    let challenger = std::env::var("QUORIDOR_CHALLENGER").expect("QUORIDOR_CHALLENGER required");
    let games = (env_u("QUORIDOR_GAMES", 200) as u32) & !1;
    let n_sims = env_u("QUORIDOR_NSIMS", 512) as u32;
    let move_cap = env_u("QUORIDOR_MOVECAP", 200) as u32;
    let book = env_s("QUORIDOR_BOOK", "");
    let seed = env_u("QUORIDOR_SEED", 20260708);
    let workers = env_u("QUORIDOR_SP_WORKERS", 16) as usize;
    let batch_l = env_u("QUORIDOR_SP_BATCH_L", 8) as usize;
    let b_max = workers.max(1) * batch_l.max(1);

    let starts: Vec<quoridor::GameState> = if book.is_empty() {
        Vec::new() // legacy standard-start gate
    } else {
        let b = quoridor::selfgame::load_opening_book(&book).expect("book load");
        let s = quoridor::opening_starts(&b);
        eprintln!("book: {} distinct starts from {} lines", s.len(), b.len());
        s
    };

    // QUORIDOR_NSIMS_CHALLENGER: per-side budget for EQUAL-WALL-CLOCK matches
    // between nets of different speeds (0/unset = symmetric n_sims).
    let challenger_n_sims = env_u("QUORIDOR_NSIMS_CHALLENGER", 0) as u32;
    let cfg = EvalConfig {
        n_games: games,
        n_sims,
        challenger_n_sims,
        move_cap,
        ..Default::default()
    };

    let device = if tch::Cuda::is_available() {
        tch::Device::Cuda(0)
    } else {
        tch::Device::Cpu
    };
    // Symmetric backend selection — identical to the trainer's eval gate.
    let (champ_server, chall_server) =
        match quoridor::parallel::trt_eval_pair_from_env(&champion, &challenger, b_max) {
            Some((ce, le)) => {
                eprintln!("backend = trt (both nets)");
                (
                    BatchingServer::new(ce, Duration::from_micros(500)),
                    BatchingServer::new(le, Duration::from_micros(500)),
                )
            }
            None => {
                eprintln!("backend = tch (both nets)");
                let champ_planes = env_u("QUORIDOR_CHAMPION_PLANES", 0) as usize;
                let chall_planes = env_u("QUORIDOR_CHALLENGER_PLANES", 0) as usize;
                let load = |path: &str, planes: usize, who: &str| {
                    if planes == 0 {
                        quoridor::nn::TchEvaluator::with_config_capacity(
                            path, device, false, b_max,
                        )
                    } else {
                        eprintln!("{who}: explicit {planes} planes");
                        quoridor::nn::TchEvaluator::with_config_capacity_planes(
                            path, device, false, b_max, planes,
                        )
                    }
                };
                let ce = load(&champion, champ_planes, "champion").expect("champion load");
                let le = load(&challenger, chall_planes, "challenger").expect("challenger load");
                (
                    BatchingServer::new(ce, Duration::from_micros(500)),
                    BatchingServer::new(le, Duration::from_micros(500)),
                )
            }
        };

    let mut rng = Rng::new(seed ^ 0xE7A1_0003);
    let pair_seeds: Vec<u64> = (0..games / 2).map(|_| rng.next_u64()).collect();
    let t0 = std::time::Instant::now();
    let r = quoridor::parallel::run_parallel_eval_match_openings(
        &champ_server,
        &chall_server,
        &cfg,
        &pair_seeds,
        &starts,
        workers,
        batch_l,
    );
    let m = &r.result;
    println!(
        "openings={} games={} W/L/D={}/{}/{} wr={:.4} elo={:+.1} penta={:?} secs={:.0}",
        if starts.is_empty() { "START-POS".to_string() } else { format!("book({})", starts.len()) },
        m.n_games,
        m.challenger_wins,
        m.champion_wins,
        m.draws,
        m.challenger_win_rate(),
        m.elo_diff(),
        r.penta,
        t0.elapsed().as_secs_f64(),
    );
}
