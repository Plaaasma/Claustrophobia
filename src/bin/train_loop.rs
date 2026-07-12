//! `train_loop` — Phase 5.1 orchestration DRIVER (`--features nn`).
//!
//! A deliberately THIN driver around [`quoridor::run_training_loop`]: resolve an
//! [`OrchestratorConfig`] (from a config file or the built-in default), overlay
//! `QUORIDOR_*` env overrides, then run the full gated-AlphaZero loop
//! (self-play → buffer → train → periodic eval/gate → checkpoint → repeat) and
//! print the summary. Unlike the Phase-4 step drivers (`train`/`eval`), this is
//! the OUTER loop with a central config; it needs the libtorch DLLs on PATH at
//! runtime.
//!
//! Config resolution (in order):
//!   1. `argv[1]` if present, else `QUORIDOR_CONFIG` if set → parse that file;
//!      a parse/read error is fatal (eprintln + exit 1).
//!   2. otherwise [`OrchestratorConfig::default`] (a tiny-but-real CPU run).
//!   3. then `cfg.apply_env_overrides()` — env wins over the file/default.
//!
//! SAFETY CONTRAST with `src/bin/train.rs`: that driver REFUSES to overwrite the
//! canonical `python/artifacts/model.pt`. This loop does NOT — a promotion
//! overwriting the champion is the entire point of gated AlphaZero. So if
//! `champion_path` is the canonical net we print a LOUD warning (promotions WILL
//! overwrite it) but proceed; there is intentionally no refuse-to-overwrite guard.
//!
//! Exit policy: exit 1 ONLY on a config error or a fatal/net-load error inside the
//! loop; a clean run (any number of promotions/rejections) exits 0.
//!
//! Run:
//! ```text
//! $env:LIBTORCH_USE_PYTORCH="1"
//! $env:PATH="C:\Users\Liam\AppData\Local\Programs\Python\Python312\Lib\site-packages\torch\lib;$env:PATH"
//! cargo run --features nn --bin train_loop -- config/train_loop.kv
//! ```

use std::env;
use std::path::Path;

use quoridor::{run_training_loop, OrchestratorConfig};

/// The canonical inference net every `nn.rs` gate loads — promotions overwrite it
/// IN PLACE if `champion_path` points here (intended; warned about below).
const CANONICAL_MODEL: &str = "python/artifacts/model.pt";

fn main() {
    // ---- 1. resolve a config path: argv[1] else QUORIDOR_CONFIG. ----
    let config_path = env::args().nth(1).or_else(|| env::var("QUORIDOR_CONFIG").ok());

    let mut cfg = match &config_path {
        Some(p) => match OrchestratorConfig::from_file(p) {
            Ok(c) => {
                println!("loaded config from {p}");
                c
            }
            Err(e) => {
                eprintln!("failed to load config {p}: {e}");
                std::process::exit(1);
            }
        },
        None => {
            println!("no config file (argv[1] / QUORIDOR_CONFIG) — using built-in defaults");
            OrchestratorConfig::default()
        }
    };

    // ---- 2. env overrides win over the file/default. ----
    cfg.apply_env_overrides();

    // ---- 3. loud footgun warning: promotions overwrite the canonical net. ----
    if Path::new(&cfg.champion_path) == Path::new(CANONICAL_MODEL) {
        eprintln!(
            "WARNING: champion_path == {CANONICAL_MODEL}; a promotion WILL overwrite the \
             canonical net IN PLACE. This is intended gated-AlphaZero behavior — unlike the \
             `train` driver, the orchestrator has NO refuse-to-overwrite guard. Point \
             champion_path at a copy if you want to preserve the pristine net."
        );
    }

    println!(
        "starting loop: {} iters, {} games/iter, {} train steps/iter, eval every {}, device {}",
        cfg.iterations, cfg.games_per_iter, cfg.train_steps_per_iter, cfg.eval_every, cfg.device
    );

    // ---- 4. run; exit 1 only on a fatal/net-load error. ----
    match run_training_loop(&cfg) {
        Ok(s) => {
            println!(
                "summary: {} iters, {} promotions, champion_elo {:+.1}, final_loss {:.4}, \
                 mean_game_length {:.1}, {} samples, train_step {}",
                s.iterations_run,
                s.promotions,
                s.final_champion_elo,
                s.final_loss,
                s.final_mean_game_length,
                s.total_samples,
                s.final_train_step,
            );
        }
        Err(e) => {
            eprintln!("training loop failed: {e}");
            std::process::exit(1);
        }
    }
}
