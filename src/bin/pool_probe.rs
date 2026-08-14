//! `pool_probe` — AUDIT SCAFFOLDING (runs/audit_aug11). Byte-faithful local
//! replica of the trainer's ANCHOR-POOL VETO rung match
//! (`orchestrate.rs:2304-2435`), with instrumentation the trainer does not have:
//! distinct-game / distinct-opening counts, game lengths, pentanomial bins.
//!
//! Mirrors the pool exactly:
//!   * anchor  = `TchEvaluator::with_config_capacity_planes(.., ANCHOR_PLANES)`
//!               (the pool hardcodes 16), served as the CHAMPION side;
//!   * challenger = `TchEvaluator::with_config_capacity(..)` (QUORIDOR_PLANES);
//!   * both wrapped in `BatchingServer`, 50 pairs from `GameState::start()`,
//!     `EvalConfig` = prod11 kv (n_sims / move_cap / race_shortcut) + the
//!     `Default` temperature schedule the pool inherits (tau 0.5, cutoff 12).
//!
//! The pair/game loop is a line-for-line copy of
//! `parallel::run_parallel_eval_match_impl` + `eval::play_eval_game_batched_asym`
//! with the move list recorded, so the tallies are identical to the trainer's
//! and the diversity numbers are exact.
//!
//! Env: QUORIDOR_ANCHOR, QUORIDOR_CHALLENGER (required), QUORIDOR_ANCHOR_PLANES
//! (16), QUORIDOR_GAMES (100), QUORIDOR_NSIMS (512), QUORIDOR_MOVECAP (200),
//! QUORIDOR_RACE (1), QUORIDOR_TAU_INIT (0.5), QUORIDOR_CUTOFF (12),
//! QUORIDOR_SP_WORKERS (16), QUORIDOR_SP_BATCH_L (8), QUORIDOR_SEED, QUORIDOR_PLANES.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use quoridor::mcts::{run_mcts_batched, BatchedConfig};
use quoridor::nn::TchEvaluator;
use quoridor::parallel::BatchingServer;
use quoridor::{
    forced_win_move, index_to_move, instant_win_move, pair_bin, race_policy_move, EvalConfig,
    GameState, GameWinner, Rng, TemperatureSchedule,
};

fn env_s(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.to_string())
}
fn env_u(k: &str, d: u64) -> u64 {
    std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}
fn env_f(k: &str, d: f64) -> f64 {
    std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}

/// FNV-1a over the played move indices — a game identity fingerprint.
fn fnv(xs: &[usize]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &x in xs {
        for b in (x as u64).to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn main() {
    let anchor = std::env::var("QUORIDOR_ANCHOR").expect("QUORIDOR_ANCHOR required");
    let challenger = std::env::var("QUORIDOR_CHALLENGER").expect("QUORIDOR_CHALLENGER required");
    let anchor_planes = env_u("QUORIDOR_ANCHOR_PLANES", 16) as usize;
    let games = (env_u("QUORIDOR_GAMES", 100) as u32) & !1;
    let workers = env_u("QUORIDOR_SP_WORKERS", 16) as usize;
    let batch_l = env_u("QUORIDOR_SP_BATCH_L", 8) as usize;
    let b_max = workers.max(1) * batch_l.max(1);
    let seed = env_u("QUORIDOR_SEED", 20260810);

    let cfg = EvalConfig {
        n_games: games,
        n_sims: env_u("QUORIDOR_NSIMS", 512) as u32,
        challenger_n_sims: 0,
        c_puct: env_f("QUORIDOR_CPUCT", quoridor::mcts::DEFAULT_C_PUCT),
        temperature: TemperatureSchedule {
            tau_init: env_f("QUORIDOR_TAU_INIT", 0.5),
            tau_final: env_f("QUORIDOR_TAU_FINAL", 0.0),
            cutoff_moves: env_u("QUORIDOR_CUTOFF", 12) as u32,
        },
        move_cap: env_u("QUORIDOR_MOVECAP", 200) as u32,
        race_shortcut: env_s("QUORIDOR_RACE", "1") != "0",
    };

    let device = if tch::Cuda::is_available() {
        tch::Device::Cuda(0)
    } else {
        tch::Device::Cpu
    };
    // EXACTLY the pool's tch construction (orchestrate.rs:2341-2353).
    let a_ev = TchEvaluator::with_config_capacity_planes(&anchor, device, false, b_max, anchor_planes)
        .expect("anchor load");
    let c_ev =
        TchEvaluator::with_config_capacity(&challenger, device, false, b_max).expect("chall load");
    let a_server = BatchingServer::new(a_ev, Duration::from_micros(500));
    let c_server = BatchingServer::new(c_ev, Duration::from_micros(500));

    let mut rng = Rng::new(seed ^ 0xE7A1_0003);
    let pair_seeds: Vec<u64> = (0..games / 2).map(|_| rng.next_u64()).collect();
    // ABLATION: per-pair random opening prefix (planes_gauntlet uses 6) and/or
    // an opening book, so the pool's start-position degeneracy can be measured
    // against a diverse-start control.
    let rand_plies = env_u("QUORIDOR_RANDPLIES", 0) as u32;
    let book = env_s("QUORIDOR_BOOK", "");
    let starts: Vec<GameState> = if book.is_empty() {
        Vec::new()
    } else {
        let b = quoridor::load_opening_book(&book).expect("book load");
        let s = quoridor::opening_starts(&b);
        eprintln!("book: {} distinct starts from {} lines", s.len(), b.len());
        s
    };

    let mk = |l: usize| BatchedConfig {
        batch_l: l.max(1),
        n_vl: 1,
        max_collisions: l.max(1) as u32,
        early_stop: false,
        fpu_reduction: f32::NAN,
        forced_k: 0.0,
        solver: false,
        eval_tt: false,
    };
    let bcfg = mk(batch_l);

    let next = AtomicU64::new(0);
    let cw = AtomicU64::new(0);
    let pw = AtomicU64::new(0);
    let dr = AtomicU64::new(0);
    let penta: [AtomicU64; 5] = Default::default();
    // (full-game hash, opening hash over the first `cutoff` plies, length)
    let log: Mutex<Vec<(u64, u64, usize, GameWinner)>> = Mutex::new(Vec::new());
    let n_threads = workers.max(1).min(pair_seeds.len().max(1));
    let cutoff = cfg.temperature.cutoff_moves as usize;
    let t0 = Instant::now();

    thread::scope(|scope| {
        for _ in 0..n_threads {
            let a_client = a_server.client();
            let c_client = c_server.client();
            let (next, cw, pw, dr, penta, log) = (&next, &cw, &pw, &dr, &penta, &log);
            let (cfg, bcfg, pair_seeds) = (&cfg, &bcfg, &pair_seeds);
            let starts = &starts;
            scope.spawn(move || loop {
                let claimed = next.fetch_add(1, Ordering::Relaxed) as usize;
                if claimed >= pair_seeds.len() {
                    break;
                }
                let pair_seed = pair_seeds[claimed];
                let mut start = if starts.is_empty() {
                    GameState::start()
                } else {
                    starts[quoridor::opening_index(pair_seed, starts.len())]
                };
                if rand_plies > 0 {
                    let mut orng = Rng::new(pair_seed ^ 0xA5A5_1234);
                    let mut buf = quoridor::MoveBuf::new();
                    for _ in 0..rand_plies {
                        if start.is_terminal() {
                            break;
                        }
                        buf.clear();
                        quoridor::generate_all_moves(&start, &mut buf);
                        let mv =
                            buf.as_slice()[orng.below(buf.as_slice().len() as u32) as usize];
                        start.make_move(mv);
                    }
                }
                let mut outcomes = [GameWinner::Draw; 2];
                for (slot, challenger_is_p0) in [true, false].into_iter().enumerate() {
                    let mut rng = Rng::new(pair_seed);
                    let mut moves: Vec<usize> = Vec::new();
                    let challenger_side: u8 = if challenger_is_p0 { 0 } else { 1 };
                    let mut state = start;
                    let mut ply = 0u32;
                    while !state.is_terminal() && ply < cfg.move_cap {
                        if cfg.race_shortcut {
                            if let Some(mv) = instant_win_move(&state) {
                                state.make_move(mv);
                                ply += 1;
                                moves.push(usize::MAX - 1);
                                continue;
                            }
                            if let Some(mv) = race_policy_move(&state) {
                                state.make_move(mv);
                                ply += 1;
                                moves.push(usize::MAX - 2);
                                continue;
                            }
                            if let Some(mv) = forced_win_move(&state) {
                                state.make_move(mv);
                                ply += 1;
                                moves.push(usize::MAX - 3);
                                continue;
                            }
                        }
                        let challenger_to_move = state.side == challenger_side;
                        let tau = cfg.temperature.tau(ply);
                        let argmax_move = tau <= quoridor::TAU_ARGMAX_EPS;
                        let (mut bc_a, mut bc_c) = (*bcfg, *bcfg);
                        if argmax_move {
                            bc_a.early_stop = true;
                            bc_c.early_stop = true;
                            bc_a.solver = true;
                            bc_c.solver = true;
                        }
                        let res = if challenger_to_move {
                            run_mcts_batched(state, &c_client, cfg.n_sims, cfg.c_puct, bc_c)
                        } else {
                            run_mcts_batched(state, &a_client, cfg.n_sims, cfg.c_puct, bc_a)
                        };
                        let a = res.sample_action(tau, &mut rng);
                        let mv = index_to_move(&state, a).expect("legal");
                        state.make_move(mv);
                        moves.push(a);
                        ply += 1;
                    }
                    let w = if state.is_terminal() {
                        if (state.side ^ 1) == challenger_side {
                            GameWinner::Challenger
                        } else {
                            GameWinner::Champion
                        }
                    } else {
                        GameWinner::Draw
                    };
                    outcomes[slot] = w;
                    match w {
                        GameWinner::Challenger => cw.fetch_add(1, Ordering::Relaxed),
                        GameWinner::Champion => pw.fetch_add(1, Ordering::Relaxed),
                        GameWinner::Draw => dr.fetch_add(1, Ordering::Relaxed),
                    };
                    let open = fnv(&moves[..moves.len().min(cutoff)]);
                    log.lock().unwrap().push((fnv(&moves), open, moves.len(), w));
                }
                penta[pair_bin(outcomes[0], outcomes[1])].fetch_add(1, Ordering::Relaxed);
            });
        }
    });

    let (cw, pw, dr) = (cw.into_inner(), pw.into_inner(), dr.into_inner());
    let n = (cw + pw + dr) as f64;
    let score = cw as f64 + 0.5 * dr as f64;
    let penta = penta.map(|c| c.into_inner());
    let log = log.into_inner().unwrap();
    let mut by_game: HashMap<u64, u32> = HashMap::new();
    let mut by_open: HashMap<u64, u32> = HashMap::new();
    for (g, o, _, _) in &log {
        *by_game.entry(*g).or_default() += 1;
        *by_open.entry(*o).or_default() += 1;
    }
    let mut mult: Vec<u32> = by_game.values().copied().collect();
    mult.sort_unstable_by(|a, b| b.cmp(a));
    let mean_len = log.iter().map(|r| r.2 as f64).sum::<f64>() / log.len().max(1) as f64;
    println!(
        "anchor={anchor} ({anchor_planes}p) challenger={challenger} games={} \
         W/L/D={cw}/{pw}/{dr} wr={:.4} score={score} penta={penta:?} \
         distinct_games={} distinct_openings={} top_multiplicities={:?} mean_len={:.1} secs={:.0}",
        n as u32,
        score / n.max(1.0),
        by_game.len(),
        by_open.len(),
        &mult[..mult.len().min(8)],
        mean_len,
        t0.elapsed().as_secs_f64(),
    );
}
