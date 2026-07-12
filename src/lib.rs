//! # quoridor
//!
//! The fastest-possible 2-player **standard Quoridor** move generator: `u128`
//! bitboards, precomputed wall->edge masks, allocation-free legal move
//! generation (full jump + diagonal pawn rule and flood-fill wall legality),
//! incremental make/undo, and `perft`. Zero external dependencies (std only).
//!
//! Encoding: `cell = row*9 + col`; P0 starts at row 0 (goal row 8), P1 at row 8
//! (goal row 0). Wall slots are the 8x8 interior grid, `slot = sr*8 + sc`.

pub mod action;
pub mod bitboard;
pub mod encode;
pub mod mcts; // always compiled, std-only
pub mod movegen;
pub mod state;
pub mod selfplay; // always compiled, std-only
pub mod sample; // Phase 4.1: self-play sample format + serialization (std-only)
pub mod selfgame; // Phase 4.1: self-play game runner (std-only)
pub mod replay; // Phase 4.2: replay buffer + dataset sampling (std-only)
pub mod eval; // Phase 4.4: evaluation match + gating (std-only, always compiled)
pub mod event; // wandb NDJSON event stream — std-only, always compiled (see module docs)
#[cfg(feature = "nn")]
pub mod nn; // gated: tch / libtorch inference
#[cfg(feature = "nn")]
pub mod parallel; // gated: cross-game batching self-play driver (tch + crossbeam)
#[cfg(feature = "nn")]
pub mod train; // Phase 4.3: training step + combined loss + checkpoints (tch)
#[cfg(feature = "nn")]
pub mod orchestrate; // Phase 5.1: central config + gated AlphaZero outer loop (tch)
// sm_121 custom CUDA inference engine — drop-in evaluator. Gated on the feature,
// Linux, AND build.rs having linked the engine (`sm121_engine` cfg). Inert on the
// default build / Windows / a Linux box without the CUDA-13 toolchain.
#[cfg(all(feature = "nn-sm121", target_os = "linux", sm121_engine))]
pub mod nn_sm121;
// TensorRT inference backend — drop-in evaluator (docs/trt_probe.md, ~7x forward
// on the GB10). Gated on the feature, Linux, AND build.rs having found + linked
// TensorRT (`trt_engine` cfg). Inert on the default build / Windows / a Linux
// box without the TRT wheel+headers. Runtime selection: QUORIDOR_BACKEND=trt +
// QUORIDOR_TRT_ENGINE=<path.plan> (self-play/eval inference only, never training).
#[cfg(all(feature = "nn-trt", target_os = "linux", trt_engine))]
pub mod nn_trt;

pub use action::{
    index_to_move, legal_mask, legal_mask_into, mirror_action, move_to_index, ACTION_COUNT,
    H_WALL_BASE, PAWN_ACTIONS, V_WALL_BASE, WALL_SLOTS,
};
pub use bitboard::{
    cell, reaches, slot, BOARD, COL0, COL8, GOAL, HMASK, ROW0, ROW8, START_CELL, START_WALLS, VMASK,
};
pub use encode::{
    encode, encode_into, mirror_state, mirror_state_into, DIST_DIFF, DIST_NORM, H_WALL, LEGAL_H,
    LEGAL_V, OPP_DIST, OPP_DIST_THREAT, OPP_PAWN, OPP_PATH, OPP_WALLS_LEFT, OWN_DIST,
    OWN_DIST_THREAT, OWN_PAWN, OWN_PATH,
    OWN_WALLS_LEFT, PLANES, PLANE_H, PLANE_SIZE, PLANE_W, SIDE_TO_MOVE, TENSOR_LEN, V_WALL,
};
pub use movegen::{generate_all_moves, generate_pseudo, is_wall_path_legal, MoveBuf, MAX_MOVES};
pub use state::{GameState, Move, MoveKind, Undo};
pub use selfplay::{
    resign_disabled_for_game, sample_action_by_temperature, sample_dirichlet, should_resign,
    ResignConfig, RootNoise, SelfPlayParams, TemperatureSchedule, TAU_ARGMAX_EPS,
};
pub use sample::{
    assign_values, assign_values_discounted, assign_values_discounted_at, cap_goal_distance_score, goal_distance, read_samples,
    write_samples, CAP_DIST_SCALE, GameMeta, GameResult, Sample,
};
pub use selfgame::{
    apply_opening_line, forced_win_move, instant_win_move, load_opening_book, opening_starts,
    play_self_play_game, play_self_play_game_batched, race_move, race_policy_move, race_solve,
    CapScoring, GameConfig, GameOutcome, OpeningBook,
};
pub use replay::{mirror_sample, Batch, ReplayBuffer};
pub use eval::{
    elo_expected_score, elo_from_score, gate, gsprt_llr, gsprt_llr_pentanomial, opening_index,
    pair_bin, play_eval_game, play_eval_game_batched, play_eval_game_batched_asym, run_eval_match,
    run_eval_match_openings, EvalConfig, GameWinner, GatingConfig, GatingDecision, MatchResult,
    PairMatchResult, SPRT_BOUND,
};
pub use event::{
    join_bridge, make_sink, resolve_events_path, spawn_bridge_if_enabled, EventBuilder, EventSink,
    NdjsonSink, NullSink,
};
#[cfg(feature = "nn")]
pub use train::{EpochStats, LrSchedule, OptKind, StepLosses, TrainConfig, Trainer};
#[cfg(feature = "nn")]
pub use orchestrate::{IterationLog, LoopSummary, OrchestratorConfig, run_training_loop};
#[cfg(feature = "nn")]
pub use parallel::{
    game_seed, run_parallel_eval_match, run_parallel_eval_match_asym,
    run_parallel_eval_match_openings, run_parallel_selfplay, ParallelSelfPlay,
};

/// Tiny deterministic xorshift64 RNG (no external crates). Seed must be nonzero.
pub struct Rng(u64);

impl Rng {
    #[inline]
    pub fn new(seed: u64) -> Self {
        Rng(if seed == 0 { 0x9E3779B97F4A7C15 } else { seed })
    }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// Uniform-ish value in `0..n` (n > 0).
    #[inline]
    pub fn below(&mut self, n: u32) -> u32 {
        (self.next_u64() % n as u64) as u32
    }
}

/// Count leaf nodes at `depth` using incremental make/undo. Players alternate;
/// terminal (goal-reached) positions are *not* pruned — `perft` counts the raw
/// move tree, which is what anchors correctness (`perft(1) == 131`).
pub fn perft(state: &mut GameState, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut buf = MoveBuf::new();
    generate_all_moves(state, &mut buf);
    if depth == 1 {
        return buf.len as u64;
    }
    let mut nodes = 0u64;
    for i in 0..buf.len {
        let m = buf.buf[i];
        let u = state.make_move(m);
        nodes += perft(state, depth - 1);
        state.undo_move(&u);
    }
    nodes
}

/// Reference `perft` that copy-restores the whole `GameState` per child instead
/// of using make/undo. Used to differentially validate the undo path.
pub fn perft_clone(state: &GameState, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut buf = MoveBuf::new();
    generate_all_moves(state, &mut buf);
    if depth == 1 {
        return buf.len as u64;
    }
    let mut nodes = 0u64;
    for i in 0..buf.len {
        let mut child = *state;
        child.make_move(buf.buf[i]);
        nodes += perft_clone(&child, depth - 1);
    }
    nodes
}

/// Play `plies` random legal moves from the start position (deterministic given
/// `rng`), resetting on a terminal position. Used by tests & the benchmark to
/// reach realistic mid-game states.
pub fn random_state(rng: &mut Rng, plies: u32) -> GameState {
    let mut s = GameState::start();
    let mut buf = MoveBuf::new();
    for _ in 0..plies {
        if s.is_terminal() {
            s = GameState::start();
        }
        generate_all_moves(&s, &mut buf);
        if buf.len == 0 {
            break;
        }
        let m = buf.buf[rng.below(buf.len as u32) as usize];
        s.make_move(m);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perft_one_is_131() {
        let mut s = GameState::start();
        assert_eq!(perft(&mut s, 1), 131);
    }

    #[test]
    fn perft_zero_is_one() {
        let mut s = GameState::start();
        assert_eq!(perft(&mut s, 0), 1);
    }

    #[test]
    fn start_pawn_moves_are_e_w_s() {
        // P0 at (row0,col4)=4: N is off-board; legal steps E=5, W=3, S=13.
        let s = GameState::start();
        let mut buf = MoveBuf::new();
        generate_all_moves(&s, &mut buf);
        let pawn: Vec<u8> = buf
            .as_slice()
            .iter()
            .filter(|m| !m.is_wall())
            .map(|m| m.dest())
            .collect();
        let mut pawn_sorted = pawn.clone();
        pawn_sorted.sort();
        assert_eq!(pawn_sorted, vec![3, 5, 13]);
        let walls = buf.as_slice().iter().filter(|m| m.is_wall()).count();
        assert_eq!(walls, 128);
    }

    #[test]
    fn make_undo_roundtrip_restores_state() {
        let mut rng = Rng::new(1);
        for _ in 0..200 {
            let plies = rng.below(40);
            let mut s = random_state(&mut rng, plies);
            let snapshot = s;
            let mut buf = MoveBuf::new();
            generate_all_moves(&s, &mut buf);
            for i in 0..buf.len {
                let m = buf.buf[i];
                let u = s.make_move(m);
                s.undo_move(&u);
                assert_eq!(s, snapshot, "make/undo changed state for {:?}", m);
            }
        }
    }

    #[test]
    fn perft_make_undo_equals_clone() {
        let mut s = GameState::start();
        for d in 0..=4 {
            let a = perft(&mut s, d);
            let b = perft_clone(&GameState::start(), d);
            assert_eq!(a, b, "perft mismatch at depth {d}");
            // The make/undo walk must leave the start position pristine.
            assert_eq!(s, GameState::start(), "state corrupted after perft depth {d}");
        }
    }

    #[test]
    fn perft_make_undo_equals_clone_from_random_states() {
        let mut rng = Rng::new(0xDEAD_BEEF);
        for _ in 0..40 {
            let plies = rng.below(30);
            let base = random_state(&mut rng, plies);
            let mut s = base;
            let a = perft(&mut s, 3);
            let b = perft_clone(&base, 3);
            assert_eq!(a, b);
            assert_eq!(s, base);
        }
    }
}
