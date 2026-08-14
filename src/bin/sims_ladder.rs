//! `sims_ladder` — distance-to-ceiling probe (`--features nn`): the same net
//! plays ITSELF at N vs 2N simulations, color-swapped pairs over seeded
//! random opening prefixes, one rung per doubling. The per-doubling win rate
//! is the classic saturation proxy: ~65-70% for the doubled side = large
//! search headroom, ~52-55% = approaching the practical ceiling. Re-run each
//! era to watch the ceiling approach.
//!
//! Both sides of a rung use the SAME search mode (sequential exact PUCT below
//! the batching threshold, webserve-style early-stop batched search above),
//! so each rung is internally fair and production-representative.
//!
//! CLI: --rungs "64,128,256,512,1024,2048,4096" --games-per-rung 20
//! Env: QUORIDOR_CHECKPOINT (net), QUORIDOR_DEVICE.
//!      QUORIDOR_BOOK (optional): human-openings JSONL; replaces the 6-ply
//!      uniform-random prefix (wall-heavy junk, see NOTE below) with the
//!      top-(games/2) book lines by count, one color-swapped pair per line —
//!      the cert protocol's start distribution. Reports raw AND count-weighted
//!      per-rung scores when armed.

use std::env;

use quoridor::mcts::{run_mcts_batched, BatchedConfig, DEFAULT_C_PUCT};
use quoridor::nn::TchEvaluator;
use quoridor::{
    generate_all_moves, human_gate_starts, index_to_move, load_opening_book_lines,
    GameState, MoveBuf, Rng,
};

const PLY_CAP: u32 = 200;

fn bcfg_for(sims: u32) -> BatchedConfig {
    // Mirror webserve: tiny budgets stay sequential exact; big budgets get
    // the early-stop batched search with the in-tree solver.
    let mut c = if sims >= 8 * 8 {
        let batch = ((sims / 400) as usize).clamp(8, 256);
        let mut c = BatchedConfig::new_early_stop(batch);
        c.solver = true;
        c
    } else {
        BatchedConfig::sequential()
    };
    // ...INCLUDING the FPU. Both BatchedConfig constructors default
    // fpu_reduction to NaN (legacy Q=0 for unvisited children); webserve.rs:692
    // overrides it to 0.2 because the NaN default is what made bot@1-sim beat
    // bot@8-sims. The distortion is worst at SMALL budgets, so leaving it here
    // biases every rung's LOW side more than its HIGH side — i.e. it biases the
    // exact quantity this binary exists to measure.
    c.fpu_reduction = 0.2;
    c
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let get = |flag: &str| -> Option<String> {
        args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1).cloned())
    };
    let rungs: Vec<u32> = get("--rungs")
        .unwrap_or_else(|| "64,128,256,512,1024,2048,4096".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let games: u32 = get("--games-per-rung").and_then(|v| v.parse().ok()).unwrap_or(20);

    let ckpt = env::var("QUORIDOR_CHECKPOINT")
        .unwrap_or_else(|_| "python/artifacts/model.pt".to_string());
    let ev = TchEvaluator::new(&ckpt).expect("load checkpoint");

    // QUORIDOR_BOOK: top-(games/2) human lines by count, one color-swapped pair
    // per line — the cert protocol's start distribution (same helper as the
    // human-book gate stratum, so the two consumers can't drift).
    let book_starts: Option<Vec<(GameState, f64)>> = env::var("QUORIDOR_BOOK").ok().map(|p| {
        let lines = load_opening_book_lines(&p).expect("load QUORIDOR_BOOK");
        let starts = human_gate_starts(&lines, (games as usize).div_ceil(2));
        assert!(!starts.is_empty(), "QUORIDOR_BOOK produced no starts");
        println!(
            "sims_ladder: book={p} -> {} starts (pairs), replacing random prefix",
            starts.len()
        );
        starts
    });
    println!("sims_ladder: checkpoint={ckpt} rungs={rungs:?} games/rung={games}");

    for w in rungs.windows(2) {
        let (lo, hi) = (w[0], w[1]);
        let (mut hi_wins, mut lo_wins, mut draws) = (0u32, 0u32, 0u32);
        // Count-weighted accumulators (book mode): weight, hi-side score.
        let (mut wsum, mut wtot) = (0.0f64, 0.0f64);
        let n_games = match &book_starts {
            Some(s) => 2 * s.len() as u32, // one color-swapped pair per line
            None => games,
        };
        for g in 0..n_games {
            let hi_is_p0 = g % 2 == 0;
            let pair = g / 2;
            let mut weight = 0.0f64;
            let mut state = match &book_starts {
                Some(starts) => {
                    let (s, c) = &starts[pair as usize];
                    weight = *c;
                    *s
                }
                None => GameState::start(),
            };
            if book_starts.is_none() {
                // NOTE (audit_aug11): this 6-ply uniform-random prefix is
                // wall-heavy — 128 of the 131 legal moves at the start position
                // are wall placements, so 90.7% of rungs are measured from a
                // position with six randomly scattered walls and both pawns
                // unmoved. Set QUORIDOR_BOOK before quoting a "distance to
                // ceiling" number as production-representative.
                let mut rng = Rng::new(0x1ADD_E200 + pair as u64 * 6007 + lo as u64);
                let mut buf = MoveBuf::new();
                for _ in 0..6 {
                    if state.is_terminal() {
                        break;
                    }
                    buf.clear();
                    generate_all_moves(&state, &mut buf);
                    let mv = buf.as_slice()[rng.below(buf.as_slice().len() as u32) as usize];
                    state.make_move(mv);
                }
            }
            let mut plies = 0u32;
            let winner: Option<u8> = loop {
                if state.is_terminal() {
                    break Some(state.side ^ 1);
                }
                if plies >= PLY_CAP {
                    break None;
                }
                let hi_turn = (state.side == 0) == hi_is_p0;
                let sims = if hi_turn { hi } else { lo };
                let r = run_mcts_batched(state, &ev, sims, DEFAULT_C_PUCT, bcfg_for(sims));
                let mv = index_to_move(&state, r.best_action).expect("legal best action");
                state.make_move(mv);
                plies += 1;
            };
            let hi_side = if hi_is_p0 { 0u8 } else { 1u8 };
            let hi_score = match winner {
                Some(x) if x == hi_side => {
                    hi_wins += 1;
                    1.0
                }
                Some(_) => {
                    lo_wins += 1;
                    0.0
                }
                None => {
                    draws += 1;
                    0.5
                }
            };
            if weight > 0.0 {
                wsum += weight * hi_score;
                wtot += weight;
            }
        }
        let pct = 100.0 * hi_wins as f64 / (hi_wins + lo_wins).max(1) as f64;
        println!(
            "RUNG {lo} vs {hi}: {hi}sims {hi_wins} - {lo_wins} {lo}sims ({draws} draws) -> doubled-side {pct:.0}%"
        );
        if wtot > 0.0 {
            println!(
                "RUNG {lo} vs {hi} WEIGHTED: doubled-side {:.1}% count-weighted over {} book pairs",
                100.0 * wsum / wtot,
                n_games / 2
            );
        }
    }
    println!("ladder complete");
}
