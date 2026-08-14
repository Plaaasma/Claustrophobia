//! `mcgs_ab` — MCGS-vs-TREE A/B match driver (`--features nn`).
//!
//! Plays color-swapped game pairs of the GRAPH search ([`run_mcgs`]) against
//! the production TREE search ([`run_mcts`]), both driving the SAME
//! [`TchEvaluator`] at the SAME fixed simulation count, argmax move selection
//! (no temperature, no noise). The only variable is the search structure, so
//! the score isolates GRAPH vs TREE; the per-move dedup counters
//! (`nodes_merged`, `evals`) quantify how much evaluation work the graph
//! actually shares.
//!
//! Pairing: game `i` puts MCGS on P0 iff `i % 2 == 0`, so every consecutive
//! pair swaps colors (first-player advantage cancels over an even `--games`).
//! Games are capped at 200 plies and scored as a draw at the cap.
//!
//! ## CLI
//!   --games N   number of games (default 20; use an even count for full pairs)
//!   --sims S    simulations per move for BOTH engines (default 512)
//!   --help      print usage and exit
//!
//! Checkpoint comes from `QUORIDOR_CHECKPOINT` (default
//! `python/artifacts/model.pt`), loaded once and shared by both sides —
//! [`TchEvaluator::new`] picks the device via `select_device`
//! (`QUORIDOR_DEVICE=cpu|cuda` override), same as the other `nn` bins.
//!
//! Run (same env as `play`):
//! ```text
//! $env:LIBTORCH_USE_PYTORCH="1"
//! $env:PATH="C:\Users\Liam\AppData\Local\Programs\Python\Python312\Lib\site-packages\torch\lib;$env:PATH"
//! cargo run --release --features nn --bin mcgs_ab -- --games 20 --sims 512
//! ```

use std::env;
use std::time::Instant;

use quoridor::mcgs::{run_mcgs_batched_reused, run_mcgs_mix, McgsBatchedConfig, McgsGraph};
use quoridor::mcts::{run_mcts, run_mcts_batched, BatchedConfig, DEFAULT_C_PUCT};
use quoridor::nn::TchEvaluator;
use quoridor::{index_to_move, GameState};

/// Hard ply cap: a game still running after this many plies scores as a draw.
const PLY_CAP: u32 = 200;

fn print_usage() {
    println!(
        "mcgs_ab — MCGS-vs-tree A/B match + wall-clock bench (same net, same sims)\n\n\
         usage: mcgs_ab [--games N] [--sims S] [--mix A] [--bench] [--batch L] \
[--reuse] [--help]\n\n\
         --games N  game count, color-swapped pairs (default 20)\n\
         --sims S   simulations per move for both engines (default 512)\n\
         --mix A    MCGS leaf/Q-correction blend, 0..=1 (default 0)\n\
         --bench    WALL-CLOCK mode: no games, just timed searches on a fixed\n\
         \x20          position ladder; reports s/search, sims/s, evals,\n\
         \x20          nodes_merged and hashmap_probes for graph vs tree\n\
         --batch L  batch width for BOTH engines in --bench mode (default 8)\n\
         --reuse    --bench: keep ONE McgsGraph across the ladder (graph reuse)\n\
         --dummy    --bench: use a std-only goal-biased evaluator instead of the\n\
         \x20          net, isolating SEARCH-STRUCTURE CPU cost from NN cost\n\
         \x20          (and from GPU contention, which makes the net-backed\n\
         \x20          wall-clock unusable on a shared box)\n\n\
         checkpoint: QUORIDOR_CHECKPOINT (default python/artifacts/model.pt)"
    );
}

struct Args {
    games: u32,
    sims: u32,
    mix: f64,
    bench: bool,
    batch: usize,
    reuse: bool,
    dummy: bool,
}

/// Hand-rolled arg parse (house style: no clap). `None` = bad argument
/// (diagnostic + usage already printed); `--help` exits 0 inside.
fn parse_args() -> Option<Args> {
    let mut a = Args {
        games: 20,
        sims: 512,
        mix: 0.0,
        bench: false,
        batch: 8,
        reuse: false,
        dummy: false,
    };
    let argv: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let take = |i: &mut usize| -> Option<String> {
            *i += 1;
            argv.get(*i).cloned()
        };
        match argv[i].as_str() {
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            }
            "--games" => {
                a.games = match take(&mut i).and_then(|s| s.parse::<u32>().ok()) {
                    Some(n) if n >= 1 => n,
                    _ => {
                        eprintln!("invalid or missing value for --games\n");
                        print_usage();
                        return None;
                    }
                }
            }
            "--mix" => {
                a.mix = match take(&mut i).and_then(|s| s.parse::<f64>().ok()) {
                    Some(m) if (0.0..=1.0).contains(&m) => m,
                    _ => {
                        eprintln!("invalid or missing value for --mix (0..=1)
");
                        print_usage();
                        return None;
                    }
                }
            }
            "--bench" => a.bench = true,
            "--reuse" => a.reuse = true,
            "--dummy" => a.dummy = true,
            "--batch" => {
                a.batch = match take(&mut i).and_then(|s| s.parse::<usize>().ok()) {
                    Some(n) if n >= 1 => n,
                    _ => {
                        eprintln!("invalid or missing value for --batch\n");
                        print_usage();
                        return None;
                    }
                }
            }
            "--sims" => {
                a.sims = match take(&mut i).and_then(|s| s.parse::<u32>().ok()) {
                    Some(n) if n >= 1 => n,
                    _ => {
                        eprintln!("invalid or missing value for --sims\n");
                        print_usage();
                        return None;
                    }
                }
            }
            other => {
                eprintln!("unknown argument: {other}\n");
                print_usage();
                return None;
            }
        }
        i += 1;
    }
    Some(a)
}

/// Std-only stand-in for the net: priors favour moves that shrink the mover's
/// goal distance (`exp(-d)`), value 0. Cheap and DETERMINISTIC, so `--bench
/// --dummy` measures search-structure CPU cost with no GPU in the loop.
fn goal_biased_batch(states: &[GameState]) -> Vec<(Vec<(usize, f32)>, f32)> {
    states
        .iter()
        .map(|s| {
            let mut buf = quoridor::MoveBuf::new();
            quoridor::generate_all_moves(s, &mut buf);
            let mover = s.side as usize;
            let mut pairs = Vec::new();
            let mut total = 0.0f32;
            for &mv in buf.as_slice() {
                let idx = quoridor::move_to_index(s, mv);
                let mut c = *s;
                c.make_move(mv);
                let d = quoridor::goal_distance(
                    c.pawn[mover],
                    quoridor::GOAL[mover],
                    c.hblock,
                    c.vblock,
                )
                .unwrap_or(81) as f32;
                let w = (-d).exp();
                pairs.push((idx, w));
                total += w;
            }
            for p in pairs.iter_mut() {
                p.1 /= total;
            }
            (pairs, 0.0f32)
        })
        .collect()
}

/// A deterministic ladder of mid-game positions: `n` seeded random openings of
/// increasing depth, so the bench measures a realistic mix of branching factors
/// and wall densities rather than the start position `n` times.
fn bench_positions(n: usize) -> Vec<GameState> {
    let mut out = Vec::with_capacity(n);
    let mut rng = quoridor::Rng::new(0x0BEC_0001);
    let mut buf = quoridor::MoveBuf::new();
    for i in 0..n {
        let depth = 4 + (i as u32 % 7) * 4; // 4,8,...,28 plies
        let mut s = GameState::start();
        for _ in 0..depth {
            if s.is_terminal() {
                break;
            }
            buf.clear();
            quoridor::generate_all_moves(&s, &mut buf);
            let mv = buf.as_slice()[rng.below(buf.as_slice().len() as u32) as usize];
            s.make_move(mv);
        }
        if !s.is_terminal() {
            out.push(s);
        }
    }
    out
}

/// WALL-CLOCK BENCH (item G's deliverable). Runs the SAME positions at the SAME
/// sim count through the batched graph and the batched tree, on the same net and
/// the same device, and reports seconds/search + sims/s for each plus the
/// graph's dedup counters.
///
/// Pre-registered expectation (spec G.5): the graph must not be SLOWER per sim
/// than the tree; the win is expected in `evals` (NN forwards saved by
/// transposition merging), which is what `evals/sims` measures.
fn run_bench<E: quoridor::mcts::BatchEvaluator>(
    ev: &E,
    sims: u32,
    batch: usize,
    reuse: bool,
) {
    let positions = bench_positions(12);
    println!(
        "\nbench: {} positions x {sims} sims, batch_l={batch}, graph_reuse={reuse}",
        positions.len()
    );

    // --- GRAPH ---------------------------------------------------------- //
    let gcfg = McgsBatchedConfig::new(batch);
    let mut graph = McgsGraph::new();
    let (mut g_evals, mut g_merged, mut g_probes, mut g_created) = (0u64, 0u64, 0u64, 0u64);
    // One untimed warm-up so CUDA context / cuDNN autotune costs land outside
    // the measured region for BOTH engines.
    run_mcgs_batched_reused(
        &mut McgsGraph::new(), positions[0], ev, sims.min(64), DEFAULT_C_PUCT, gcfg,
    );
    let t0 = Instant::now();
    for p in &positions {
        if !reuse {
            graph.clear();
        }
        let r = run_mcgs_batched_reused(&mut graph, *p, ev, sims, DEFAULT_C_PUCT, gcfg);
        g_evals += r.evals as u64;
        g_merged += r.nodes_merged as u64;
        g_probes += r.hashmap_probes as u64;
        g_created += r.nodes_created as u64;
        assert_eq!(r.zobrist_collisions, 0, "zobrist collision during the bench");
    }
    let g_secs = t0.elapsed().as_secs_f64();

    // --- TREE ----------------------------------------------------------- //
    let tcfg = BatchedConfig::new(batch);
    run_mcts_batched(positions[0], ev, sims.min(64), DEFAULT_C_PUCT, tcfg);
    let t1 = Instant::now();
    for p in &positions {
        run_mcts_batched(*p, ev, sims, DEFAULT_C_PUCT, tcfg);
    }
    let t_secs = t1.elapsed().as_secs_f64();

    let n = positions.len() as f64;
    let total_sims = n * sims as f64;
    println!(
        "  graph: {:.3} s total | {:.4} s/search | {:.0} sims/s",
        g_secs,
        g_secs / n,
        total_sims / g_secs
    );
    println!(
        "  tree : {:.3} s total | {:.4} s/search | {:.0} sims/s",
        t_secs,
        t_secs / n,
        total_sims / t_secs
    );
    println!(
        "  graph/tree wall-clock ratio: {:.3}x  ({})",
        g_secs / t_secs,
        if g_secs <= t_secs * 1.02 {
            "PASS: graph is not slower per sim"
        } else {
            "FAIL vs the pre-registered expectation"
        }
    );
    println!(
        "  graph dedup: evals/sim {:.3} (tree pays ~1.0), nodes_merged/search {:.1}, \
         created/search {:.1}, hashmap_probes/search {:.1}",
        g_evals as f64 / total_sims,
        g_merged as f64 / n,
        g_created as f64 / n,
        g_probes as f64 / n
    );
    println!(
        "  probes/resolved-edge check: probes {} == created {} + merged {} + roots {} -> {}",
        g_probes,
        g_created,
        g_merged,
        n as u64,
        if g_probes == g_created + g_merged + n as u64 { "ok" } else { "MISMATCH" }
    );
}

fn main() {
    let args = match parse_args() {
        Some(a) => a,
        None => std::process::exit(2),
    };
    let ckpt = env::var("QUORIDOR_CHECKPOINT")
        .unwrap_or_else(|_| "python/artifacts/model.pt".to_string());
    let ev = match TchEvaluator::new(&ckpt) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("failed to load checkpoint {ckpt}: {e}");
            eprintln!(
                "ensure the net exists and the libtorch DLLs are on PATH \
                 (LIBTORCH_USE_PYTORCH=1; torch\\lib on PATH)."
            );
            std::process::exit(1);
        }
    };
    println!(
        "mcgs_ab: checkpoint={ckpt} games={} sims={} cpuct={DEFAULT_C_PUCT} ply_cap={PLY_CAP}",
        args.games, args.sims
    );

    if args.bench {
        if args.dummy {
            run_bench(
                &(goal_biased_batch as fn(&[GameState]) -> Vec<(Vec<(usize, f32)>, f32)>),
                args.sims,
                args.batch,
                args.reuse,
            );
        } else {
            run_bench(&ev, args.sims, args.batch, args.reuse);
        }
        return;
    }

    let (mut mcgs_wins, mut tree_wins, mut draws) = (0u32, 0u32, 0u32);
    // Dedup accounting, summed over every MCGS move of the whole match.
    let (mut mcgs_moves, mut merged_sum, mut evals_sum) = (0u64, 0u64, 0u64);

    for g in 0..args.games {
        // Color swap: MCGS is P0 on even games, P1 on odd games.
        let mcgs_is_p0 = g % 2 == 0;
        // OPENING DIVERSITY: both engines play deterministic argmax, so bare
        // starts collapse the whole match into two repeated games. Each PAIR
        // shares a seeded random opening prefix (6 plies, same for both
        // colors of the pair — first-mover advantage still cancels), giving
        // args.games/2 genuinely distinct positions.
        let pair = g / 2;
        let mut rng = quoridor::Rng::new(0x5EED_0001 + pair as u64 * 7919);
        let mut state = GameState::start();
        let mut buf = quoridor::MoveBuf::new();
        for _ in 0..6 {
            if state.is_terminal() {
                break;
            }
            buf.clear();
            quoridor::generate_all_moves(&state, &mut buf);
            let mv = buf.as_slice()[rng.below(buf.as_slice().len() as u32) as usize];
            state.make_move(mv);
        }
        let mut plies = 0u32;
        // `Some(side)` = that PLAYER INDEX won; `None` = ply-cap draw.
        let winner: Option<u8> = loop {
            if state.is_terminal() {
                // make_move already flipped `side`, so the mover who just won
                // is the OTHER index.
                break Some(state.side ^ 1);
            }
            if plies >= PLY_CAP {
                break None;
            }
            let mcgs_turn = (state.side == 0) == mcgs_is_p0;
            let action = if mcgs_turn {
                let r = run_mcgs_mix(state, &ev, args.sims, DEFAULT_C_PUCT, args.mix);
                mcgs_moves += 1;
                merged_sum += r.nodes_merged as u64;
                evals_sum += r.evals as u64;
                r.best_action
            } else {
                run_mcts(state, &ev, args.sims, DEFAULT_C_PUCT).best_action
            };
            let mv = index_to_move(&state, action)
                .expect("engine best_action must decode to a legal move");
            state.make_move(mv);
            plies += 1;
        };
        let mcgs_side = if mcgs_is_p0 { 0u8 } else { 1u8 };
        match winner {
            Some(w) if w == mcgs_side => {
                mcgs_wins += 1;
                println!("game {g}: MCGS(P{mcgs_side}) wins in {plies} plies");
            }
            Some(w) => {
                tree_wins += 1;
                println!("game {g}: TREE(P{w}) wins in {plies} plies");
            }
            None => {
                draws += 1;
                println!("game {g}: draw (ply cap {PLY_CAP})");
            }
        }
    }

    println!("\nresult: MCGS {mcgs_wins} - TREE {tree_wins} - draws {draws}");
    if mcgs_moves > 0 {
        let avg_merged = merged_sum as f64 / mcgs_moves as f64;
        let avg_evals = evals_sum as f64 / mcgs_moves as f64;
        println!(
            "mcgs dedup: avg nodes_merged/move {:.1}, avg evals/move {:.1} vs {} sims \
             ({:.1}% of the tree's eval budget)",
            avg_merged,
            avg_evals,
            args.sims,
            100.0 * avg_evals / args.sims as f64
        );
    }
}
