//! `selfplay` — end-to-end native MCTS self-play demo (`--features nn`).
//!
//! Loads the traced `QuoridorNet` (`python/artifacts/model.pt`) into a tch
//! [`TchEvaluator`], then from the start position repeatedly runs MCTS and plays
//! the most-visited move (lowest-index tie-break) until a terminal position,
//! printing each move plus per-move visit/Q stats and the winner. Proves the
//! whole native stack (encode -> libtorch forward -> mask/softmax -> PUCT search
//! -> make_move) works on CPU.
//!
//! Run:
//! ```text
//! $env:LIBTORCH_USE_PYTORCH="1"
//! $env:PATH="C:\Users\Liam\AppData\Local\Programs\Python\Python312\Lib\site-packages\torch\lib;$env:PATH"
//! cargo run --features nn --bin selfplay
//! ```

use quoridor::mcts::{run_mcts, DEFAULT_C_PUCT};
use quoridor::nn::TchEvaluator;
use quoridor::{index_to_move, GameState};

const MODEL: &str = "python/artifacts/model.pt";
const N_SIMS: u32 = 160;
const MAX_PLIES: u32 = 400; // safety cap

/// Self-play-only winner derivation (NEVER used for backup): P0 reached row 8,
/// or P1 reached row 0.
fn winner(s: &GameState) -> Option<u8> {
    if s.pawn[0] >= 72 {
        Some(0)
    } else if s.pawn[1] <= 8 {
        Some(1)
    } else {
        None
    }
}

fn main() {
    let evaluator = match TchEvaluator::new(MODEL) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("failed to load {MODEL}: {e}");
            eprintln!("run `python python/export_torchscript.py` first (with LIBTORCH_USE_PYTORCH=1).");
            std::process::exit(1);
        }
    };
    println!("loaded {MODEL}; running self-play with {N_SIMS} sims/move\n");

    let mut state = GameState::start();
    let mut ply = 0u32;
    while !state.is_terminal() && ply < MAX_PLIES {
        let res = run_mcts(state, &evaluator, N_SIMS, DEFAULT_C_PUCT);
        let best = res.best_action;
        let mv = index_to_move(&state, best).expect("best_action reconstructs to a legal move");

        let best_node = res.child(best).expect("best child exists");
        let total: u32 = res.visit_counts.iter().map(|&(_, n)| n).sum();
        println!(
            "ply {:>3}  side {}  action {:>3} {:?}  N={}/{}  Q={:+.4}  (root.Q={:+.4})",
            ply,
            state.side,
            best,
            mv,
            best_node.visit_count,
            total,
            best_node.q(),
            res.root().q(),
        );

        state.make_move(mv);
        ply += 1;
    }

    println!();
    match winner(&state) {
        Some(w) => println!("game over after {ply} plies — player {w} wins"),
        None => println!("stopped after {ply} plies (no terminal; safety cap)"),
    }
}
