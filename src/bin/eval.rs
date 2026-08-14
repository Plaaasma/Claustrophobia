//! `eval` — Phase 4.4 evaluation-match + gating DRIVER (`--features nn`).
//!
//! A deliberately THIN driver around [`quoridor::run_eval_match`] + [`quoridor::gate`]:
//! load a CHAMPION and a CHALLENGER traced `QuoridorNet` into two tch
//! [`TchEvaluator`]s, play a fixed, fully-seeded match under tournament
//! conditions (low temperature, NO Dirichlet noise, alternating colors), then
//! print the win-rate, W/L/D, Elo difference, and the promotion decision. This is
//! a Phase-4.4 eval-step driver — NOT the Phase-5 self-play→train→eval outer loop
//! (no looping, no central config). It needs the libtorch DLLs on PATH at runtime.
//!
//! Env knobs (all optional):
//!   QUORIDOR_CHAMPION    (default python/artifacts/model.pt)          incumbent net
//!   QUORIDOR_CHALLENGER  (default python/artifacts/model_trained.pt)  candidate net
//!   QUORIDOR_GAMES       (default 200)        games to play (rounded down to even)
//!   QUORIDOR_NSIMS       (default 160)        MCTS sims per move (clamped to >= 1)
//!   QUORIDOR_SEED        (default 20260630)   master rng seed
//!   QUORIDOR_THRESHOLD   (default 0.55)       inclusive promotion win-rate
//!   QUORIDOR_MOVECAP     (default 400)        hard ply cap per game (clamped to >= 1)
//!   QUORIDOR_TEMP        (default 0.5)        opening temperature (tau_init)
//!   QUORIDOR_TEMP_MOVES  (default 12)         temperature cutoff ply
//!   (tau_final is ALWAYS 0.0; gating min_games stays GatingConfig::default() == 2.)
//!
//! Exit policy: exit 0 for BOTH PROMOTE and REJECT (a stable `GATE=PROMOTE` /
//! `GATE=REJECT` stdout token gives a later phase a deterministic parse target);
//! exit 1 ONLY on a net-load error.
//!
//! Run:
//! ```text
//! $env:LIBTORCH_USE_PYTORCH="1"
//! $env:PATH="C:\Users\Liam\AppData\Local\Programs\Python\Python312\Lib\site-packages\torch\lib;$env:PATH"
//! cargo run --features nn --bin eval
//! ```

use std::env;
use std::time::Instant;

use quoridor::nn::TchEvaluator;
use quoridor::{
    gate, join_bridge, make_sink, run_eval_match, spawn_bridge_if_enabled, EvalConfig, EventBuilder,
    GatingConfig, Rng, TemperatureSchedule,
};

fn env_str(key: &str, default: &str) -> String {
    env::var(key).unwrap_or_else(|_| default.to_string())
}

fn env_u64(key: &str, default: u64) -> u64 {
    env::var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn env_f64(key: &str, default: f64) -> f64 {
    env::var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn main() {
    let champion_path = env_str("QUORIDOR_CHAMPION", "python/artifacts/model.pt");
    let challenger_path = env_str("QUORIDOR_CHALLENGER", "python/artifacts/model_trained.pt");
    let games = env_u64("QUORIDOR_GAMES", 200) as u32;
    if games % 2 == 1 {
        eprintln!(
            "note: QUORIDOR_GAMES={games} is odd; rounding DOWN to {} (color-swapped pairs)",
            games - 1
        );
    }
    let n_sims = (env_u64("QUORIDOR_NSIMS", 160) as u32).max(1);
    let seed = env_u64("QUORIDOR_SEED", 20260630);
    let threshold = env_f64("QUORIDOR_THRESHOLD", 0.55);
    let move_cap = (env_u64("QUORIDOR_MOVECAP", 400) as u32).max(1);
    // Floor the opening temperature (mirrors the `.max(1)` sim/cap guards). At
    // `tau_init <= TAU_ARGMAX_EPS` the opening collapses to argmax from ply 0,
    // sampling draws NO rng, and — since the nets are deterministic — EVERY pair
    // replays the identical two games, degenerating the win-rate to {0, 0.5, 1}
    // and defeating the "stable win-rate over N games" goal. 1e-3 keeps a sliver
    // of opening diversity while staying effectively argmax.
    let temp = env_f64("QUORIDOR_TEMP", 0.5).max(1e-3);
    let temp_moves = env_u64("QUORIDOR_TEMP_MOVES", 12) as u32;

    // ---- load both nets; a load failure on EITHER is the only exit-1 path. ----
    let champion = match TchEvaluator::new(&champion_path) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("failed to load champion {champion_path}: {e}");
            eprintln!("run `python python/export_torchscript.py` (and `train`) first, with LIBTORCH_USE_PYTORCH=1.");
            std::process::exit(1);
        }
    };
    let challenger = match TchEvaluator::new(&challenger_path) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("failed to load challenger {challenger_path}: {e}");
            eprintln!("run the `train` driver to produce a challenger checkpoint first.");
            std::process::exit(1);
        }
    };

    // ---- config from knobs (c_puct from the canonical default). ----
    let c_puct = EvalConfig::default().c_puct;
    let cfg = EvalConfig {
        n_games: games,
        n_sims,
        c_puct,
        temperature: TemperatureSchedule {
            tau_init: temp,
            tau_final: 0.0,
            cutoff_moves: temp_moves,
        },
        move_cap,
        // Wall-less-race shortcut for the standalone driver: on via QUORIDOR_RACE=1.
        race_shortcut: std::env::var("QUORIDOR_RACE").ok().as_deref() == Some("1"),
        // symmetric sims for the standalone driver (probe_eval exposes the override)
        challenger_n_sims: 0,
    };
    let gcfg = GatingConfig {
        win_threshold: threshold,
        min_games: GatingConfig::default().min_games,
        sprt: false,
    };
    let mut rng = Rng::new(seed);

    // ---- wandb event stream (env-driven; NullSink when disabled). ----
    let (sink, events_path) = make_sink();
    let bridge = events_path.as_deref().and_then(spawn_bridge_if_enabled);
    if sink.enabled() {
        sink.emit(
            EventBuilder::new("run_start")
                .s("provenance", "eval_bin")
                .s("champion_path", &champion_path)
                .s("challenger_path", &challenger_path)
                .uint("n_games", games as u64)
                .uint("n_sims", n_sims as u64)
                .uint("move_cap", move_cap as u64)
                .f("win_threshold", threshold)
                .uint("seed", seed),
        );
    }

    // ---- run the match + gate. ----
    let eval_start = Instant::now();
    let result = run_eval_match(&champion, &challenger, &cfg, &mut rng);
    let eval_secs = eval_start.elapsed().as_secs_f64();
    let decision = gate(&result, &gcfg);

    let win_rate = result.challenger_win_rate();
    let score = result.challenger_score();
    let elo = result.elo_diff();

    // ---- human block + a stable machine token. ----
    println!("champion:   {champion_path}");
    println!("challenger: {challenger_path}");
    println!(
        "games={} sims={n_sims} cap={move_cap} c_puct={c_puct} tau_init={temp} cutoff={temp_moves} seed={seed} threshold={threshold}",
        result.n_games
    );
    println!();
    println!(
        "challenger W/L/D = {}/{}/{}  score={score:.1}  win_rate={win_rate:.4}  elo_diff={elo:+.1}",
        result.challenger_wins, result.champion_wins, result.draws
    );
    println!("gate: {}", decision.reason);
    println!("GATE={}", if decision.promote { "PROMOTE" } else { "REJECT" });

    // ---- wandb: emit the match + a run_summary sentinel, then drain the bridge. ----
    if sink.enabled() {
        let decisive_rate = if result.n_games == 0 {
            0.0
        } else {
            (result.challenger_wins + result.champion_wins) as f64 / result.n_games as f64
        };
        sink.emit(
            EventBuilder::new("eval_match")
                .usize_("iter", 0)
                .uint("n_games", result.n_games as u64)
                .uint("challenger_wins", result.challenger_wins as u64)
                .uint("champion_wins", result.champion_wins as u64)
                .uint("draws", result.draws as u64)
                .f("challenger_score", score)
                .f("win_rate", win_rate)
                .f("elo_diff", elo)
                .f("decisive_rate", decisive_rate)
                .boolean("promoted", decision.promote)
                .s("reason", &decision.reason)
                .f("win_threshold", threshold)
                .uint("min_games", gcfg.min_games as u64)
                .f("eval_secs", eval_secs),
        );
        sink.emit(
            EventBuilder::new("run_summary")
                .usize_("iterations_run", 0)
                .f("final_champion_elo", elo),
        );
        sink.flush();
    }
    join_bridge(bridge);

    // ---- exit 0 for both PROMOTE and REJECT (spec: "exit 0 normally"). ----
}
