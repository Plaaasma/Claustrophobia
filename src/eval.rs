//! Phase 4.4 — evaluation match + gating (std-only, ALWAYS compiled).
//!
//! This module is the Lc0 / AlphaGo-Zero *gating* element: it plays a fixed,
//! fully-seeded match between two networks ("champion" vs "challenger") under
//! tournament conditions — low temperature, NO Dirichlet noise, alternating
//! colors — reports a stable win-rate, and decides whether the challenger has
//! cleared a promotion threshold. An optional Elo helper turns the win-rate into
//! a rating difference for tracking.
//!
//! ## std-only / ALWAYS compiled
//! Like [`crate::selfgame`] and [`crate::replay`], this is a plain `pub mod`, NOT
//! `cfg(feature = "nn")`: it imports only crate types + `std`, pulls in no `tch`
//! and no new dependency, and so compiles and fully unit-tests under the default
//! zero-dep `cargo build` / `cargo test`. It is generic over the MCTS
//! [`crate::mcts::Evaluator`] seam, so the inline tests drive it with plain
//! closures (a strong `goal_biased` net vs a weak `uniform` net) — no libtorch.
//! The `nn`-gated driver that loads two real TorchScript nets lives in the
//! SEPARATE crate target `src/bin/eval.rs`.
//!
//! ## No noise, low temperature (tournament conditions)
//! Both sides search with [`run_mcts`] (the noise-FREE entry point) — there is no
//! Dirichlet root noise anywhere in this module, matching the spec's "no noise"
//! requirement. The move actually played is sampled at a LOW-temperature
//! [`TemperatureSchedule`]: a small `tau_init` opening (for cross-pair game
//! diversity, since deterministic nets at pure argmax would otherwise replay one
//! identical game) that drops to `tau_final = 0.0` after a short cutoff —
//! strictly below the `crate::TAU_ARGMAX_EPS` argmax floor, so late play is
//! provably deterministic argmax and draws no rng.
//!
//! ## Paired, color-swapped openings (stable + reproducible)
//! [`run_eval_match`] plays games in color-swapped PAIRS that share a per-pair
//! seed drawn from the master rng. Within a pair the only difference between the
//! two games is which evaluator owns which color (a common-random-numbers
//! variance reduction); distinct per-pair seeds give cross-pair opening
//! diversity. The whole match is deterministic from the master seed (same seed
//! => byte-identical [`MatchResult`]), and with IDENTICAL champion == challenger
//! evaluators every pair yields exactly one challenger win and one champion win
//! => an EXACT 0.5 win-rate (the color-fairness invariant the tests pin).
//!
//! ## Statistical caveat of the point-estimate gate
//! [`gate`] is a simple point gate (`win_rate >= threshold`), as the phase spec
//! asks. At the default 200 games the binomial standard error is `~0.035`, so an
//! EQUAL-strength challenger sits only `~1.4σ` below the default `0.55`
//! threshold — i.e. this gate has non-trivial false-promote risk for marginal
//! challengers. For a high-stakes gate prefer `>= 400` games. The decision is
//! deliberately left as a point estimate here; [`MatchResult`] exposes `score`,
//! `win_rate`, `n_games`, and `elo_diff` so a later phase can layer a Wilson
//! lower-bound or sequential SPRT on top WITHOUT touching this module.
//!
//! Note that this binomial SE models the games as independent, whereas
//! [`run_eval_match`] deliberately pairs the two color-swapped games of a pair on
//! a shared seed (common random numbers). That within-pair correlation REDUCES
//! variance, so the quoted binomial SE is a conservative UPPER bound on the true
//! uncertainty — it over-states, never under-states, the gate's false-promote risk.

use crate::mcts::{
    run_mcts, run_mcts_batched, BatchEvaluator, BatchedConfig, Evaluator, DEFAULT_C_PUCT,
};
use crate::{index_to_move, GameState, Rng, TemperatureSchedule};

/// Eval winner rule, replicated from [`crate::selfgame`]'s private `winner`
/// (the `pawn` field is in-crate accessible): P0 wins by reaching row 8
/// (`pawn[0] >= 72`), P1 by reaching row 0 (`pawn[1] <= 8`).
///
/// This rule is FRAME-INDEPENDENT (it reads absolute pawn cells, not the
/// side-to-move-relative frame), so it sidesteps the `make_move` side-flip and
/// can be called after the game loop exits. Returns `None` on a non-terminal
/// position — reachable here only via the move-cap path.
fn winner(s: &GameState) -> Option<u8> {
    if s.pawn[0] >= 72 {
        Some(0)
    } else if s.pawn[1] <= 8 {
        Some(1)
    } else {
        None
    }
}

/// Per-match evaluation configuration. `Copy` so it threads cheaply through the
/// pairing loop.
///
/// `Default` gives production-scale tournament values; the inline tests pass
/// small explicit even configs. There is deliberately NO `draw_on_cap` knob and
/// NO Dirichlet/noise field: a move-capped game is ALWAYS scored a draw, and
/// both sides always search via the noise-free [`run_mcts`].
#[derive(Clone, Copy, Debug)]
pub struct EvalConfig {
    /// Total games to play. Even => `n_games / 2` color-swapped pairs. An odd
    /// value rounds DOWN to the nearest pair (documented on [`run_eval_match`]).
    pub n_games: u32,
    /// MCTS simulations per move. MUST be `>= 1` (asserted).
    pub n_sims: u32,
    /// CHALLENGER-side simulations per move; `0` (default) = use `n_sims` for
    /// both sides (the historical symmetric behavior, byte-identical). Non-zero
    /// enables EQUAL-WALL-CLOCK matches between nets of different speeds
    /// (challenger_sims = time_budget x challenger pos/s) — the arch-sweep
    /// gauntlet metric. Only the batched game paths honor it.
    pub challenger_n_sims: u32,
    /// PUCT exploration constant (default [`DEFAULT_C_PUCT`] == 1.5).
    pub c_puct: f64,
    /// Low-temperature move-sampling schedule: small `tau_init` opening for
    /// cross-pair diversity, then provable argmax (`tau_final = 0.0`).
    pub temperature: TemperatureSchedule,
    /// Hard ply cap per game. MUST be `>= 1` (asserted). A capped game is a draw.
    pub move_cap: u32,
    /// Once the mover's OPPONENT is out of walls, both sides play the EXACT race
    /// move ([`crate::race_policy_move`] → [`crate::race_solve`], a full
    /// retrograde solve — **not** the greedy [`crate::race_move`], which has no
    /// production caller) instead of searching: with the opponent wall-less the
    /// pawn race is decided, so a search measures nothing and only costs sims
    /// (the shortcut still requires a PROVEN win when the mover holds walls).
    /// Applies to BOTH
    /// roles equally (fair). `false` (default) = search every ply, byte-identical
    /// to the pre-shortcut match behavior.
    pub race_shortcut: bool,
}

impl Default for EvalConfig {
    fn default() -> Self {
        EvalConfig {
            n_games: 200,
            n_sims: 160,
            challenger_n_sims: 0,
            c_puct: DEFAULT_C_PUCT,
            // tau_final = 0.0 is strictly below crate::TAU_ARGMAX_EPS (1e-6), so
            // late play is provably deterministic argmax (draws no rng) with
            // margin against the inclusive `tau <= TAU_ARGMAX_EPS` comparison.
            temperature: TemperatureSchedule {
                tau_init: 0.5,
                tau_final: 0.0,
                cutoff_moves: 12,
            },
            move_cap: 400,
            race_shortcut: false,
        }
    }
}

/// The outcome of a single evaluation game, labelled by ROLE (not color). `Draw`
/// is reachable ONLY via the move cap — a terminal Quoridor position always has
/// a winner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameWinner {
    /// The champion (incumbent) net won.
    Champion,
    /// The challenger (candidate) net won.
    Challenger,
    /// The move cap was hit before either side reached its goal.
    Draw,
}

/// Play ONE evaluation game, champion vs challenger, and return the winner by
/// ROLE. `challenger_is_p0` chooses the challenger's color (P0 = the side that
/// starts at row 0 and races to row 8).
///
/// Tournament conditions: BOTH sides search with the noise-free [`run_mcts`] —
/// each side using its OWN evaluator — and the played move is sampled at
/// `cfg.temperature` (low-temperature opening, then argmax). The two evaluators
/// have DISTINCT types `A` and `B`, so the `run_mcts` CALL is branched on the
/// moving side rather than unifying the evaluators behind a single binding or a
/// `&dyn` erasure (which would defeat monomorphization and the type system's
/// guarantee that the right net moves for the right side).
///
/// Deterministic given `rng`: the ONLY rng consumer is move sampling (the nets
/// are deterministic; the argmax branch draws nothing), so a fixed seed
/// reproduces the game byte-for-byte.
pub fn play_eval_game<A: Evaluator, B: Evaluator>(
    start: GameState,
    champion: &A,
    challenger: &B,
    challenger_is_p0: bool,
    cfg: &EvalConfig,
    rng: &mut Rng,
) -> GameWinner {
    assert!(
        cfg.n_sims >= 1 && cfg.move_cap >= 1,
        "play_eval_game: n_sims and move_cap must be >= 1"
    );
    let challenger_side: u8 = if challenger_is_p0 { 0 } else { 1 };
    let mut state = start;
    let mut ply = 0u32;

    // The `!is_terminal()` guard satisfies run_mcts's non-terminal-root
    // precondition; the n_sims >= 1 assert above satisfies the other.
    while !state.is_terminal() && ply < cfg.move_cap {
        // EXACT ENDGAME ORACLE (sprint item A.3.2, `QUORIDOR_EVAL_ORACLE=1`,
        // DEFAULT OFF — it changes gate results, so enabling it is its own
        // cert). At hands-empty the position is SOLVED: play the oracle move
        // (fastest win / draw-holding / longest resistance) for BOTH roles.
        // It supersedes the race shortcut below, which collapses draw and loss.
        if crate::solve::eval_oracle_enabled() {
            if let Some((mv, _)) = crate::solve::solve_endgame_move_tl(&state) {
                state.make_move(mv);
                ply += 1;
                continue;
            }
        }
        // Wall-less race: both roles play the optimal racing move (no search, no
        // rng draw) — the game is already decided, only the outcome matters.
        if cfg.race_shortcut {
            // Mate-in-1: play it, skip the search (and the race solve).
            if let Some(mv) = crate::instant_win_move(&state) {
                state.make_move(mv);
                ply += 1;
                continue;
            }
            if let Some(mv) = crate::race_policy_move(&state) {
                state.make_move(mv);
                ply += 1;
                continue;
            }
            if let Some(mv) = crate::forced_win_move(&state) {
                state.make_move(mv);
                ply += 1;
                continue;
            }
        }
        let challenger_to_move = state.side == challenger_side;
        // Branch the CALL on the moving side — the two evaluator types differ, so
        // there is no single "current evaluator" variable to bind.
        let res = if challenger_to_move {
            run_mcts(state, challenger, cfg.n_sims, cfg.c_puct)
        } else {
            run_mcts(state, champion, cfg.n_sims, cfg.c_puct)
        };
        let tau = cfg.temperature.tau(ply);
        // Only rng consumer; the argmax (tau == 0.0) branch draws none.
        let a = res.sample_action(tau, rng);
        let mv = index_to_move(&state, a).expect("sampled action reconstructs to a legal move");
        state.make_move(mv);
        ply += 1;
    }

    // Map the absolute winning SIDE back to a ROLE.
    match winner(&state) {
        Some(side) if side == challenger_side => GameWinner::Challenger,
        Some(_) => GameWinner::Champion,
        None => GameWinner::Draw, // reached only by the move cap
    }
}

/// Within-tree **batched** twin of [`play_eval_game`]: identical tournament
/// conditions (noise-free search per side, low-temperature schedule, cap = draw)
/// but each side searches with [`run_mcts_batched`] so ONE game emits waves of up
/// to `bcfg.batch_l` leaves per forward. Driven through per-net
/// [`crate::parallel::BatchingClient`]s, `K` concurrent eval games fill a
/// `K × batch_l` GPU batch — the same lever the self-play data path uses (the
/// single-leaf [`play_eval_game`] caps the realized batch at the worker count).
///
/// EQUIVALENCE: with [`BatchedConfig::sequential`] (`batch_l = 1`) the search is
/// bit-identical to [`play_eval_game`]. With `batch_l > 1` virtual-loss
/// exploration perturbs visit counts slightly (best move preserved) — both roles
/// are equally affected, so the match stays a fair strength measurement, and the
/// exact-0.5 identical-nets invariant still holds (game A and game B of a pair run
/// the SAME searches from the SAME seed; only the role label swaps).
pub fn play_eval_game_batched<A: BatchEvaluator, B: BatchEvaluator>(
    start: GameState,
    champion: &A,
    challenger: &B,
    challenger_is_p0: bool,
    cfg: &EvalConfig,
    bcfg: BatchedConfig,
    rng: &mut Rng,
) -> GameWinner {
    play_eval_game_batched_asym(start, champion, challenger, challenger_is_p0, cfg, bcfg, bcfg, rng)
}

/// [`play_eval_game_batched`] with PER-SIDE batch configs — the instrument for
/// measuring the batched search's own strength effect: e.g. champion at
/// `BatchedConfig::sequential()` (exact single-leaf search) vs challenger at
/// `batch_l = 8` (virtual-loss batched), SAME net, SAME sims. Equal configs are
/// exactly [`play_eval_game_batched`] (which forwards here).
#[allow(clippy::too_many_arguments)]
pub fn play_eval_game_batched_asym<A: BatchEvaluator, B: BatchEvaluator>(
    start: GameState,
    champion: &A,
    challenger: &B,
    challenger_is_p0: bool,
    cfg: &EvalConfig,
    bcfg_champion: BatchedConfig,
    bcfg_challenger: BatchedConfig,
    rng: &mut Rng,
) -> GameWinner {
    assert!(
        cfg.n_sims >= 1 && cfg.move_cap >= 1,
        "play_eval_game_batched_asym: n_sims and move_cap must be >= 1"
    );
    let challenger_side: u8 = if challenger_is_p0 { 0 } else { 1 };
    let mut state = start;
    let mut ply = 0u32;

    while !state.is_terminal() && ply < cfg.move_cap {
        // Exact endgame oracle — identical semantics to [`play_eval_game`]
        // (sprint item A.3.2, `QUORIDOR_EVAL_ORACLE=1`, DEFAULT OFF).
        if crate::solve::eval_oracle_enabled() {
            if let Some((mv, _)) = crate::solve::solve_endgame_move_tl(&state) {
                state.make_move(mv);
                ply += 1;
                continue;
            }
        }
        // Wall-less race shortcut — identical semantics to [`play_eval_game`].
        if cfg.race_shortcut {
            // Mate-in-1: play it, skip the search (and the race solve).
            if let Some(mv) = crate::instant_win_move(&state) {
                state.make_move(mv);
                ply += 1;
                continue;
            }
            if let Some(mv) = crate::race_policy_move(&state) {
                state.make_move(mv);
                ply += 1;
                continue;
            }
            if let Some(mv) = crate::forced_win_move(&state) {
                state.make_move(mv);
                ply += 1;
                continue;
            }
        }
        let challenger_to_move = state.side == challenger_side;
        // SMART PRUNING is sound only in the ARGMAX regime: during the small-tau
        // opening the move is SAMPLED from the visit distribution, which a
        // truncated search would perturb. Past the temperature cutoff the pick
        // is provably identical, so stop early and pocket the sims.
        let tau = cfg.temperature.tau(ply);
        let argmax_move = tau <= crate::TAU_ARGMAX_EPS;
        let (mut bc_champ, mut bc_chall) = (bcfg_champion, bcfg_challenger);
        if argmax_move {
            bc_champ.early_stop = true;
            bc_chall.early_stop = true;
            bc_champ.solver = true;
            bc_chall.solver = true;
        }
        let res = if challenger_to_move {
            run_mcts_batched(
                state,
                challenger,
                if cfg.challenger_n_sims > 0 { cfg.challenger_n_sims } else { cfg.n_sims },
                cfg.c_puct,
                bc_chall,
            )
        } else {
            run_mcts_batched(state, champion, cfg.n_sims, cfg.c_puct, bc_champ)
        };
        let a = res.sample_action(tau, rng);
        let mv = index_to_move(&state, a).expect("sampled action reconstructs to a legal move");
        state.make_move(mv);
        ply += 1;
    }

    match winner(&state) {
        Some(side) if side == challenger_side => GameWinner::Challenger,
        Some(_) => GameWinner::Champion,
        None => GameWinner::Draw,
    }
}

/// Aggregate result of an evaluation match, from the CHALLENGER's perspective.
///
/// Invariant maintained by [`run_eval_match`]:
/// `challenger_wins + champion_wins + draws == n_games`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatchResult {
    /// Actual games played == `2 * n_pairs`.
    pub n_games: u32,
    /// Games the challenger won.
    pub challenger_wins: u32,
    /// Games the champion won.
    pub champion_wins: u32,
    /// Games drawn (move cap hit).
    pub draws: u32,
}

impl MatchResult {
    /// Challenger match points: `wins + 0.5 * draws`.
    pub fn challenger_score(&self) -> f64 {
        self.challenger_wins as f64 + 0.5 * self.draws as f64
    }

    /// Challenger win-rate `score / n_games`. Returns `0.5` when `n_games == 0`,
    /// consistent with the `min_games` guard rejecting promotion on an empty
    /// match (and keeping [`elo_diff`](MatchResult::elo_diff) at 0).
    pub fn challenger_win_rate(&self) -> f64 {
        if self.n_games == 0 {
            0.5
        } else {
            self.challenger_score() / self.n_games as f64
        }
    }

    /// `true` iff this match actually carries data. Callers that apply a
    /// THRESHOLD must check this: [`challenger_win_rate`] reports a
    /// dead-even `0.5` for an empty match, which reads as "healthy" to any
    /// `< floor` test and as "not promotable" to any `>= threshold` test —
    /// i.e. an eval that silently played zero games is indistinguishable
    /// from a genuine draw.
    pub fn has_data(&self) -> bool {
        self.n_games > 0
    }

    /// Elo difference (challenger − champion) implied by the win-rate.
    pub fn elo_diff(&self) -> f64 {
        elo_from_score(self.challenger_win_rate())
    }
}

/// Run a full, fully-seeded evaluation match: `n_games / 2` color-swapped pairs,
/// challenger vs champion, returning the aggregated [`MatchResult`].
///
/// ## Pairing (why)
/// For each pair a single fresh `pair_seed` is drawn from the master `rng`, and
/// BOTH games of the pair are played from `Rng::new(pair_seed)` — game A with the
/// challenger as P0, game B with the challenger as P1. Because both games share
/// the SAME fresh rng stream, the only difference between them is which evaluator
/// owns which color: a common-random-numbers variance reduction that makes the
/// win-rate stable. Distinct per-pair seeds (from the master stream) supply
/// cross-pair opening diversity so the match is not one game replayed.
///
/// The master `rng` advances EXACTLY ONCE per pair (one `next_u64` draw),
/// regardless of how long either game runs — game length is absorbed by the
/// fresh per-pair child streams, so it can never desync the master stream. This
/// is what makes the common-random-numbers guarantee hold byte-for-byte across
/// runs and across evaluator pairs of differing playing strength.
///
/// The whole match is deterministic from the master seed (same seed =>
/// byte-identical result). With IDENTICAL champion == challenger evaluators each
/// pair produces exactly one challenger win and one champion win (the winning
/// SIDE is identical between games A and B; only the role label swaps) => an
/// EXACT 0.5 win-rate with zero draws.
///
/// Odd `n_games` rounds DOWN: `n_pairs = n_games / 2` and the reported
/// `MatchResult.n_games == 2 * n_pairs`.
pub fn run_eval_match<A: Evaluator, B: Evaluator>(
    champion: &A,
    challenger: &B,
    cfg: &EvalConfig,
    rng: &mut Rng,
) -> MatchResult {
    assert!(
        cfg.n_sims >= 1 && cfg.move_cap >= 1,
        "run_eval_match: n_sims and move_cap must be >= 1"
    );
    let n_pairs = cfg.n_games / 2;
    let mut challenger_wins = 0u32;
    let mut champion_wins = 0u32;
    let mut draws = 0u32;

    for _ in 0..n_pairs {
        // ONE draw from the master rng per pair. xorshift64 over a nonzero state
        // never yields 0, so pair_seed is always a valid nonzero Rng seed.
        let pair_seed = rng.next_u64();

        // Game A: challenger plays P0.
        let mut ra = Rng::new(pair_seed);
        match play_eval_game(GameState::start(), champion, challenger, true, cfg, &mut ra) {
            GameWinner::Challenger => challenger_wins += 1,
            GameWinner::Champion => champion_wins += 1,
            GameWinner::Draw => draws += 1,
        }

        // Game B: challenger plays P1 (same opening seed, colors swapped).
        let mut rb = Rng::new(pair_seed);
        match play_eval_game(GameState::start(), champion, challenger, false, cfg, &mut rb) {
            GameWinner::Challenger => challenger_wins += 1,
            GameWinner::Champion => champion_wins += 1,
            GameWinner::Draw => draws += 1,
        }
    }

    let n_games = 2 * n_pairs;
    debug_assert_eq!(challenger_wins + champion_wins + draws, n_games);
    MatchResult {
        n_games,
        challenger_wins,
        champion_wins,
        draws,
    }
}

/// A paired match result: the flat per-game [`MatchResult`] tallies PLUS the
/// pentanomial per-pair outcome histogram `[LL, LD, WL+DD, WD, WW]` (challenger
/// pair points `0, 0.5, 1, 1.5, 2` — see [`gsprt_llr_pentanomial`]).
///
/// Invariant: `penta.iter().sum() == result.n_games / 2` and the pair points
/// sum to `result.challenger_score()` (pair points are just the two games'
/// points added), so the futility arithmetic on `challenger_score` is the same
/// in game units and pair units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairMatchResult {
    /// Flat per-game tallies (identical semantics to [`run_eval_match`]).
    pub result: MatchResult,
    /// Pentanomial pair-outcome counts, index `k` = challenger pair points `k * 0.5`.
    pub penta: [u32; 5],
}

impl PairMatchResult {
    /// Pairs played (`== penta.iter().sum()`).
    pub fn pairs(&self) -> u32 {
        self.penta.iter().sum()
    }

    /// Pair-level GSPRT LLR ([`gsprt_llr_pentanomial`]) between `elo0`/`elo1`.
    pub fn llr(&self, elo0: f64, elo1: f64) -> f64 {
        gsprt_llr_pentanomial(self.penta, elo0, elo1)
    }

    /// Standard error of [`MatchResult::challenger_win_rate`], estimated from
    /// the OBSERVED pentanomial spread rather than assumed.
    ///
    /// The per-game binomial `sqrt(0.25 / n_games)` is wrong in BOTH directions
    /// here and must never be used on this match type:
    /// - the two games of a pair share an opening AND a CRN seed, so they are
    ///   strongly correlated — on the real prod11 gate 71% of pairs land in the
    ///   WL/DD bin and the true SE is 0.037, not the binomial 0.050;
    /// - from a SINGLE start position the pairs themselves correlate (only the
    ///   low-temperature opening plies diverge), and the measured anchor-pool
    ///   rungs run 1.8x-20x the paired variance (N_eff 56 down to 5 of 100).
    ///
    /// Estimator: pair scores `a_k = k/4` in `[0, 1]` (the same units as the
    /// per-game win-rate), sample variance over pairs, `sqrt(var / n_pairs)`.
    /// KT-regularized exactly like [`gsprt_llr_pentanomial`] so a degenerate
    /// one-bin histogram returns a finite positive SE instead of `0`.
    /// Returns `None` when there are no pairs.
    pub fn win_rate_se(&self) -> Option<f64> {
        let n = self.pairs();
        if n == 0 {
            return None;
        }
        let a = [0.0f64, 0.25, 0.5, 0.75, 1.0];
        let reg: Vec<f64> = self.penta.iter().map(|&c| c as f64 + 0.5).collect();
        let reg_n: f64 = reg.iter().sum();
        let s: f64 = reg.iter().zip(a).map(|(c, v)| c * v).sum::<f64>() / reg_n;
        let var: f64 = reg.iter().zip(a).map(|(c, v)| c * (v - s).powi(2)).sum::<f64>() / reg_n;
        Some((var / n as f64).sqrt())
    }

    /// One-sided lower confidence bound on the challenger win-rate at
    /// `z` standard errors (`z = 1.645` => 95%). `None` when there is no data.
    ///
    /// Use this — never the raw point estimate — on the LOSING side of a VETO:
    /// a veto that fires on a point estimate whose SE is 0.12 is a coin flip.
    pub fn win_rate_lcb(&self, z: f64) -> Option<f64> {
        self.win_rate_se()
            .map(|se| self.result.challenger_win_rate() - z * se)
    }

    /// One-sided UPPER confidence bound, the companion of
    /// [`win_rate_lcb`](PairMatchResult::win_rate_lcb).
    pub fn win_rate_ucb(&self, z: f64) -> Option<f64> {
        self.win_rate_se()
            .map(|se| self.result.challenger_win_rate() + z * se)
    }
}

/// Challenger points for one game outcome (win 1, draw 0.5, loss 0), in
/// half-point units (2/1/0) so pair binning stays integer.
fn half_points(w: GameWinner) -> usize {
    match w {
        GameWinner::Challenger => 2,
        GameWinner::Draw => 1,
        GameWinner::Champion => 0,
    }
}

/// The pentanomial bin (0..=4) of a pair from its two game outcomes:
/// challenger pair points in half-point units, `bin k` = `k * 0.5` points
/// (LL=0, LD=1, WL+DD=2, WD=3, WW=4).
pub fn pair_bin(a: GameWinner, b: GameWinner) -> usize {
    half_points(a) + half_points(b)
}

/// Deterministic opening pick for a pair: which of `n_starts` openings pair
/// `pair_seed` plays (both games of the pair use the SAME opening,
/// colors swapped). A splitmix64 finalizer decorrelates the index from the
/// pair's rng stream (the raw seed SEEDS `Rng::new`, so using its low bits
/// directly would correlate opening choice with in-game sampling); the final
/// modulo over `n_starts << 2^64` has negligible bias. `n_starts` must be > 0.
pub fn opening_index(pair_seed: u64, n_starts: usize) -> usize {
    debug_assert!(n_starts > 0, "opening_index: empty start set");
    let mut z = pair_seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z % n_starts as u64) as usize
}

/// [`run_eval_match`] with OPENING-PAIR starts + pentanomial pair scoring.
///
/// Each pair draws ONE `pair_seed` from the master rng (exactly like
/// [`run_eval_match`] — the master stream advances once per pair) and plays
/// its two color-swapped games from `starts[opening_index(pair_seed, len)]`
/// (uniform over the distinct openings, deterministic from the master seed).
/// Pair outcomes are additionally histogrammed into the pentanomial bins for
/// the pair-level GSPRT ([`gsprt_llr_pentanomial`]).
///
/// LEGACY EQUIVALENCE: with `starts` EMPTY every pair plays from
/// [`GameState::start`] and the master-rng draw pattern is identical, so
/// `.result` is byte-identical to [`run_eval_match`] on the same seed (the
/// legacy start-position path is a strict subset, pinned by test).
pub fn run_eval_match_openings<A: Evaluator, B: Evaluator>(
    champion: &A,
    challenger: &B,
    cfg: &EvalConfig,
    starts: &[GameState],
    rng: &mut Rng,
) -> PairMatchResult {
    assert!(
        cfg.n_sims >= 1 && cfg.move_cap >= 1,
        "run_eval_match_openings: n_sims and move_cap must be >= 1"
    );
    let n_pairs = cfg.n_games / 2;
    let mut challenger_wins = 0u32;
    let mut champion_wins = 0u32;
    let mut draws = 0u32;
    let mut penta = [0u32; 5];

    for _ in 0..n_pairs {
        // ONE draw from the master rng per pair (same discipline as run_eval_match).
        let pair_seed = rng.next_u64();
        let start = if starts.is_empty() {
            GameState::start()
        } else {
            starts[opening_index(pair_seed, starts.len())]
        };

        // Game A: challenger plays P0.
        let mut ra = Rng::new(pair_seed);
        let wa = play_eval_game(start, champion, challenger, true, cfg, &mut ra);
        // Game B: challenger plays P1 (same opening + seed, colors swapped).
        let mut rb = Rng::new(pair_seed);
        let wb = play_eval_game(start, champion, challenger, false, cfg, &mut rb);

        for w in [wa, wb] {
            match w {
                GameWinner::Challenger => challenger_wins += 1,
                GameWinner::Champion => champion_wins += 1,
                GameWinner::Draw => draws += 1,
            }
        }
        penta[pair_bin(wa, wb)] += 1;
    }

    let n_games = 2 * n_pairs;
    debug_assert_eq!(challenger_wins + champion_wins + draws, n_games);
    debug_assert_eq!(penta.iter().sum::<u32>(), n_pairs);
    PairMatchResult {
        result: MatchResult {
            n_games,
            challenger_wins,
            champion_wins,
            draws,
        },
        penta,
    }
}

/// Promotion-gate configuration: a point-estimate win-rate threshold plus a
/// minimum-games guard.
#[derive(Clone, Copy, Debug)]
pub struct GatingConfig {
    /// Win-rate the challenger must reach to promote. INCLUSIVE (`>=`).
    /// Default `0.55`.
    pub win_threshold: f64,
    /// Minimum games required before any promotion is allowed. Default `2`.
    pub min_games: u32,
    /// SPRT early termination for the gate match (fishtest-style GSPRT):
    /// stop as soon as the trinomial LLR crosses ±[`SPRT_BOUND`] between
    /// H0 (challenger not better, p = 0.5) and H1 (clearly better,
    /// p = `win_threshold + 0.05`), with `min_games` respected first.
    /// The DECISION operating point is unchanged (the SPRT boundary sits at
    /// ~`win_threshold`); typical clear promotions/rejections settle in a
    /// third of the games. `false` (default) = legacy fixed-length match.
    pub sprt: bool,
}

impl Default for GatingConfig {
    fn default() -> Self {
        GatingConfig {
            win_threshold: 0.55,
            min_games: 2,
                    sprt: false,
        }
    }
}

/// The result of applying [`gate`] to a [`MatchResult`]: the promotion verdict
/// plus the supporting statistics and a human-readable reason. Carries a
/// `String`, so it is `Clone` but NOT `Copy`.
#[derive(Clone, Debug)]
pub struct GatingDecision {
    /// Whether to promote the challenger to champion.
    pub promote: bool,
    /// The challenger win-rate the decision was made on.
    pub win_rate: f64,
    /// The challenger match score (`wins + 0.5 * draws`).
    pub score: f64,
    /// The number of games the decision was made on.
    pub n_games: u32,
    /// Human-readable explanation of the verdict.
    pub reason: String,
}

/// GSPRT log-likelihood-ratio bound for `alpha = beta = 0.05`
/// (`ln((1-beta)/alpha)` = `ln 19`).
pub const SPRT_BOUND: f64 = 2.9444389791664403;

/// Expected score for an Elo difference (logistic).
#[inline]
pub fn elo_expected_score(elo: f64) -> f64 {
    1.0 / (1.0 + 10f64.powf(-elo / 400.0))
}

/// Trinomial GSPRT log-likelihood ratio (fishtest-style) for a W/D/L record
/// between hypotheses "true strength = elo0" and "= elo1". Positive favors H1.
pub fn gsprt_llr(w: u32, d: u32, l: u32, elo0: f64, elo1: f64) -> f64 {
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
    let (p0, p1) = (elo_expected_score(elo0), elo_expected_score(elo1));
    n * (p1 - p0) * (2.0 * s - p0 - p1) / (2.0 * var)
}

/// Pentanomial GSPRT log-likelihood ratio (fishtest-style normal approximation)
/// over color-swapped PAIR outcomes. `counts[k]` = pairs where the challenger
/// scored `k * 0.5` points over the pair's two games, i.e. the five bins
/// `[LL, LD, WL+DD, WD, WW]` with per-pair normalized scores
/// `a_k = k/4 ∈ {0, 0.25, 0.5, 0.75, 1}`. Positive favors H1 (`elo1`).
///
/// Why pair units: the two games of a pair share an opening AND a CRN seed, so
/// their scores are strongly correlated — treating them as independent games
/// (the trinomial [`gsprt_llr`]) OVERSTATES the variance of a balanced pair
/// split and understates a color-asymmetric one. Scoring at the pair level
/// measures the empirical pair variance directly, which is exactly the
/// fishtest pentanomial argument.
///
/// VARIANCE REGULARIZATION (small-n guard, per the roadmap's verification
/// note): the raw MLE pentanomial variance is overconfident at small n and
/// degenerates to 0 when every pair lands in one bin (e.g. all 2–0 sweeps).
/// We add a `0.5` pseudo-count to each bin (Krichevsky–Trofimov / Jeffreys
/// prior) when estimating the score mean and variance, then scale by the REAL
/// pair count — symmetric count vectors keep `s == 0.5` exactly, one-bin
/// vectors get a finite positive variance instead of a 0/0, and the estimate
/// shrinks toward uniform at a `O(1/n)` rate. Zero pairs returns `0.0`
/// (mirrors the trinomial helper).
pub fn gsprt_llr_pentanomial(counts: [u32; 5], elo0: f64, elo1: f64) -> f64 {
    let n: u32 = counts.iter().sum();
    if n == 0 {
        return 0.0;
    }
    // Regularized bin masses and the per-pair normalized score values.
    let reg: [f64; 5] = [
        counts[0] as f64 + 0.5,
        counts[1] as f64 + 0.5,
        counts[2] as f64 + 0.5,
        counts[3] as f64 + 0.5,
        counts[4] as f64 + 0.5,
    ];
    let reg_n: f64 = reg.iter().sum();
    let a = [0.0f64, 0.25, 0.5, 0.75, 1.0];
    let s: f64 = reg.iter().zip(a).map(|(c, v)| c * v).sum::<f64>() / reg_n;
    let var: f64 = reg.iter().zip(a).map(|(c, v)| c * (v - s).powi(2)).sum::<f64>() / reg_n;
    if var <= 1e-12 {
        return 0.0;
    }
    let (p0, p1) = (elo_expected_score(elo0), elo_expected_score(elo1));
    n as f64 * (p1 - p0) * (2.0 * s - p0 - p1) / (2.0 * var)
}

/// Decide whether to promote the challenger, using an INCLUSIVE (`>=`) point gate
/// on the win-rate.
///
/// Logic:
/// - If `result.n_games < cfg.min_games`: never promote (`reason` =
///   "insufficient games: …").
/// - Otherwise `promote = win_rate >= cfg.win_threshold`, with `reason`
///   describing the pass/fail comparison.
///
/// The exposed `score` / `win_rate` / `n_games` let a later phase layer a
/// sequential test on top without changing this point decision.
pub fn gate(result: &MatchResult, cfg: &GatingConfig) -> GatingDecision {
    let win_rate = result.challenger_win_rate();
    let score = result.challenger_score();
    let n_games = result.n_games;

    if n_games < cfg.min_games {
        return GatingDecision {
            promote: false,
            win_rate,
            score,
            n_games,
            reason: format!(
                "insufficient games: {n_games} < min_games {}",
                cfg.min_games
            ),
        };
    }

    let promote = win_rate >= cfg.win_threshold;
    // Display at higher precision than the 4-dp the human block uses: the verdict
    // is made on the full-precision f64s, so a 4-dp reason could otherwise print
    // "win_rate 0.5500 < threshold 0.5500" when the underlying values differ in
    // the 5th+ decimal. 6 dp keeps the printed comparison consistent with `>=`.
    let reason = format!(
        "win_rate {win_rate:.6} {} threshold {:.6}",
        if promote { ">=" } else { "<" },
        cfg.win_threshold
    );
    GatingDecision {
        promote,
        win_rate,
        score,
        n_games,
        reason,
    }
}

/// Finite bound (in Elo points) clamping the degenerate `score <= 0` / `>= 1`
/// ends of [`elo_from_score`], so the helper never returns `±inf`.
const ELO_BOUND: f64 = 800.0;

/// Logistic score → Elo rating difference: `-400 * log10(1/score - 1)`.
///
/// `score = 0.5 -> 0`; `0.75 -> ~+191`; symmetric and monotone increasing in
/// `score`. Domain-guarded so the public helper is robust to out-of-`[0, 1]`
/// input: non-finite => `0.0`; `score <= 0` => `-ELO_BOUND`; `score >= 1` =>
/// `+ELO_BOUND`; otherwise the value is computed and clamped to
/// `[-ELO_BOUND, ELO_BOUND]`. The explicit guard is REQUIRED because
/// `log10(negative)` is `NaN` and `NaN` survives `clamp`.
pub fn elo_from_score(score: f64) -> f64 {
    if !score.is_finite() {
        return 0.0;
    }
    if score <= 0.0 {
        return -ELO_BOUND;
    }
    if score >= 1.0 {
        return ELO_BOUND;
    }
    (-400.0 * (1.0 / score - 1.0).log10()).clamp(-ELO_BOUND, ELO_BOUND)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{generate_all_moves, goal_distance, move_to_index, MoveBuf, GOAL};

    /// STRONG dummy net: priors ∝ `exp(-own_goal_distance_after_move)`, value
    /// `0.0`. Copied from the `selfgame.rs` tests — it races the mover toward its
    /// own goal, so it beats `uniform` decisively at low sims.
    fn goal_biased(s: &GameState) -> (Vec<(usize, f32)>, f32) {
        let mut buf = MoveBuf::new();
        generate_all_moves(s, &mut buf);
        let mover = s.side as usize;
        let mut pairs = Vec::new();
        let mut total = 0.0f32;
        for &mv in buf.as_slice() {
            let idx = move_to_index(s, mv);
            let mut c = *s;
            c.make_move(mv);
            let d =
                goal_distance(c.pawn[mover], GOAL[mover], c.hblock, c.vblock).unwrap_or(81) as f32;
            let w = (-d).exp();
            pairs.push((idx, w));
            total += w;
        }
        for p in pairs.iter_mut() {
            p.1 /= total;
        }
        (pairs, 0.0)
    }

    /// WEAK dummy net: equal priors over the legal moves, value `0.0`.
    fn uniform(s: &GameState) -> (Vec<(usize, f32)>, f32) {
        let mut buf = MoveBuf::new();
        generate_all_moves(s, &mut buf);
        let n = buf.len as f32;
        let pairs = buf
            .as_slice()
            .iter()
            .map(|&mv| (move_to_index(s, mv), 1.0 / n))
            .collect();
        (pairs, 0.0)
    }

    /// Small even-game eval config for the tests (low-temp opening, argmax late).
    fn eval_cfg(n_games: u32, n_sims: u32) -> EvalConfig {
        EvalConfig {
            n_games,
            n_sims,
            c_puct: DEFAULT_C_PUCT,
            temperature: TemperatureSchedule {
                tau_init: 0.5,
                tau_final: 0.0,
                cutoff_moves: 12,
            },
            move_cap: 400,
            race_shortcut: false,
            challenger_n_sims: 0,
        }
    }

    // --- 1. DONE-WHEN gate: stable win-rate + correct gating, both directions - //
    #[test]
    fn seeded_match_stable_winrate_and_correct_gating() {
        let cfg = eval_cfg(10, 128); // 5 pairs; decisive even at low sims, with margin
        let g = GatingConfig::default();
        for seed in [1u64, 7, 2024] {
            // Strong challenger vs weak champion => promote. With 10 games the
            // win-rate is a multiple of 0.1, so `> 0.7` (>= 8/10) keeps decisive
            // margin while staying ROBUST to a single unlucky color/first-move loss
            // (the spec asks for loose bounds, not a knife-edge `> 0.8` == >= 9/10).
            let m = run_eval_match(&uniform, &goal_biased, &cfg, &mut Rng::new(seed));
            assert!(
                m.challenger_win_rate() > 0.7,
                "seed {seed}: strong challenger win_rate {} not > 0.7",
                m.challenger_win_rate()
            );
            assert!(
                gate(&m, &g).promote,
                "seed {seed}: strong challenger must promote"
            );

            // Swap: weak challenger vs strong champion => reject.
            let m2 = run_eval_match(&goal_biased, &uniform, &cfg, &mut Rng::new(seed));
            assert!(
                m2.challenger_win_rate() < 0.3,
                "seed {seed}: weak challenger win_rate {} not < 0.3",
                m2.challenger_win_rate()
            );
            assert!(
                !gate(&m2, &g).promote,
                "seed {seed}: weak challenger must NOT promote"
            );
        }
    }

    // --- 2. determinism: same seed => identical MatchResult ---------------- //
    #[test]
    fn determinism_same_seed_identical() {
        let cfg = eval_cfg(8, 64);
        let m1 = run_eval_match(&uniform, &goal_biased, &cfg, &mut Rng::new(42));
        let m2 = run_eval_match(&uniform, &goal_biased, &cfg, &mut Rng::new(42));
        assert_eq!(m1, m2, "same seed must reproduce an identical MatchResult");
        // Two-runs-match only proves the impl is deterministic; ANY deterministic
        // impl passes it. Pin the EXACT rng-driven outcome too, so a silent change
        // to the master draw order, the per-pair child seeding, or the pairing
        // logic fails loudly here rather than slipping through.
        assert_eq!(
            m1,
            MatchResult {
                n_games: 8,
                challenger_wins: 8,
                champion_wins: 0,
                draws: 0,
            },
            "golden value for uniform-vs-goal_biased @ seed 42, eval_cfg(8, 64)"
        );
        // Seed-sensitivity is intentionally NOT asserted here: with these dummy
        // evaluators the strength gap is total (goal_biased sweeps 8/0 at every
        // seed) and identical-evaluator matches are structurally EXACTLY 0.5, so an
        // `assert_ne!` across seeds would be flaky/false. Seed-sensitivity is
        // instead implied by the rng-consuming low-temperature opening plies.
    }

    // --- 3. color fairness: identical evaluator => EXACT 0.5 --------------- //
    #[test]
    fn color_fairness_identical_evaluator() {
        // champion == challenger == goal_biased. The paired color-swap makes the
        // winning SIDE identical within each pair, so exactly one game is scored
        // a challenger win and one a champion win => an EXACT 50/50 split.
        let m = run_eval_match(&goal_biased, &goal_biased, &eval_cfg(20, 64), &mut Rng::new(5));
        assert_eq!(m.challenger_wins, m.champion_wins, "pairing must split evenly");
        assert_eq!(m.draws, 0, "no draws expected from a decisive evaluator");
        assert!(
            (m.challenger_win_rate() - 0.5).abs() < 1e-9,
            "identical evaluators must yield an exact 0.5 win-rate, got {}",
            m.challenger_win_rate()
        );
    }

    // --- 4. gating threshold boundary (bit-exact, inclusive >=) ------------ //
    #[test]
    fn gating_threshold_boundary() {
        let r = MatchResult {
            n_games: 20,
            challenger_wins: 11,
            champion_wins: 9,
            draws: 0,
        };
        let wr = r.challenger_win_rate();
        // Inclusive: threshold == win_rate promotes (wr >= wr).
        assert!(
            gate(&r, &GatingConfig { win_threshold: wr, min_games: 2, sprt: false }).promote,
            "win_rate exactly at threshold must promote (inclusive >=)"
        );
        // Just above the win_rate: must NOT promote.
        assert!(
            !gate(&r, &GatingConfig { win_threshold: wr + 1e-9, min_games: 2, sprt: false }).promote,
            "win_rate just below threshold must not promote"
        );
        // Insufficient games: never promote, regardless of win_rate.
        let r0 = MatchResult {
            n_games: 0,
            challenger_wins: 0,
            champion_wins: 0,
            draws: 0,
        };
        let d = gate(&r0, &GatingConfig::default());
        assert!(!d.promote, "an empty match must not promote");
        assert!(d.reason.contains("insufficient"), "reason must cite insufficient games");
    }

    // --- 5. elo_from_score properties -------------------------------------- //
    #[test]
    fn elo_from_score_properties() {
        assert!(elo_from_score(0.5).abs() < 1e-9, "0.5 must map to 0 Elo");
        assert!(elo_from_score(0.75) > 0.0, "advantage => positive Elo");
        assert!(elo_from_score(0.25) < 0.0, "disadvantage => negative Elo");
        // Monotone increasing.
        assert!(
            elo_from_score(0.6) > elo_from_score(0.55)
                && elo_from_score(0.55) > elo_from_score(0.5),
            "elo_from_score must be monotone increasing"
        );
        // Degenerate ends clamp to the finite bound.
        assert_eq!(elo_from_score(0.0), -800.0);
        assert_eq!(elo_from_score(1.0), 800.0);
        // Out-of-range finite inputs stay finite (clamped).
        assert!(elo_from_score(-0.5).is_finite() && elo_from_score(1.5).is_finite());
        // Non-finite input => 0.0; nothing is ever NaN/inf.
        assert_eq!(elo_from_score(f64::NAN), 0.0);
        for &s in &[-1.0, 0.0, 0.001, 0.5, 0.999, 1.0, 2.0, f64::INFINITY, f64::NAN] {
            let e = elo_from_score(s);
            assert!(e.is_finite(), "elo_from_score({s}) = {e} must be finite");
        }
    }

    // --- 6. play_eval_game decisive + per-color winner mapping + cap ------- //
    #[test]
    fn play_eval_game_decisive_and_per_color() {
        let cfg = eval_cfg(2, 128); // n_games unused by play_eval_game
        // Strong challenger wins as P0...
        assert_eq!(
            play_eval_game(GameState::start(), &uniform, &goal_biased, true, &cfg, &mut Rng::new(3)),
            GameWinner::Challenger,
            "strong net must win as P0"
        );
        // ...and as P1 (pins the winner->role map for BOTH colors).
        assert_eq!(
            play_eval_game(GameState::start(), &uniform, &goal_biased, false, &cfg, &mut Rng::new(3)),
            GameWinner::Challenger,
            "strong net must win as P1"
        );
        // A tiny move cap forces a Draw (no terminal reachable in 2 plies).
        let capped = EvalConfig { move_cap: 2, ..eval_cfg(2, 64) };
        assert_eq!(
            play_eval_game(GameState::start(), &goal_biased, &uniform, true, &capped, &mut Rng::new(1)),
            GameWinner::Draw,
            "move cap must score a Draw"
        );
    }

    /// Small opening start set for the pair tests: two distinct even 2-ply /
    /// 4-ply human-mainline prefixes replayed through the SAME pub notation
    /// helper the production book path uses.
    fn test_starts() -> Vec<GameState> {
        let mut starts = Vec::new();
        for line in [vec!["e2", "e8"], vec!["e2", "e8", "e3", "e7"]] {
            let line: Vec<String> = line.into_iter().map(String::from).collect();
            let mut s = GameState::start();
            let applied = crate::selfgame::apply_opening_line(&mut s, &line);
            assert_eq!(applied as usize, line.len(), "test opening must replay fully");
            starts.push(s);
        }
        assert_ne!(starts[0], starts[1]);
        starts
    }

    // --- 6b. measured win-rate SE / confidence bounds ------------------------ //
    #[test]
    fn win_rate_se_is_the_measured_pair_spread_not_the_binomial() {
        // The REAL prod11 gate histogram at iter 11 (runs/audit_aug11):
        // 50 colour-swapped pairs, 42 of them in the WL/DD bin.
        let m = PairMatchResult {
            result: MatchResult {
                n_games: 100,
                challenger_wins: 54,
                champion_wins: 45,
                draws: 1,
            },
            penta: [1, 1, 42, 0, 6],
        };
        let se = m.win_rate_se().expect("50 pairs is data");
        // sqrt(0.25 / 100) = 0.05 is the INDEPENDENT-games figure quoted in the
        // config comments. CRN pairing makes the real match materially tighter,
        // which makes a fixed win-rate threshold LOOSER, not safer.
        assert!(se < 0.045, "paired SE {se} must beat the binomial 0.05");
        assert!(se > 0.02, "paired SE {se} must not collapse to ~0");
        let wr = m.result.challenger_win_rate();
        assert!((m.win_rate_lcb(1.645).unwrap() - (wr - 1.645 * se)).abs() < 1e-12);
        assert!((m.win_rate_ucb(1.645).unwrap() - (wr + 1.645 * se)).abs() < 1e-12);

        // A degenerate one-bin histogram must NOT report zero uncertainty: the
        // KT pseudo-counts keep a clean sweep from certifying itself.
        let sweep = PairMatchResult {
            result: MatchResult {
                n_games: 20,
                challenger_wins: 20,
                champion_wins: 0,
                draws: 0,
            },
            penta: [0, 0, 0, 0, 10],
        };
        assert!(sweep.win_rate_se().unwrap() > 0.0);

        // No pairs => NO estimate. challenger_win_rate() still reports a
        // dead-even 0.5 for an empty match (a silent "healthy" reading to any
        // `< floor` veto), so every threshold caller must gate on has_data().
        let empty = PairMatchResult {
            result: MatchResult {
                n_games: 0,
                challenger_wins: 0,
                champion_wins: 0,
                draws: 0,
            },
            penta: [0; 5],
        };
        assert!(empty.win_rate_se().is_none());
        assert!(empty.win_rate_lcb(1.645).is_none());
        assert!(!empty.result.has_data());
        assert_eq!(empty.result.challenger_win_rate(), 0.5);
    }

    // --- 7. pentanomial LLR sanity ------------------------------------------ //
    #[test]
    fn pentanomial_llr_sanity() {
        // Zero pairs => 0 (mirrors the trinomial helper's n == 0 guard).
        assert_eq!(gsprt_llr_pentanomial([0; 5], 0.0, 35.0), 0.0);

        // Symmetric outcome histogram => mean pair score EXACTLY 0.5, so under
        // symmetric hypotheses (elo0 = -e, elo1 = +e => p0 + p1 == 1) the LLR
        // is exactly 0 — no evidence either way.
        let sym = [3u32, 2, 4, 2, 3];
        let llr_sym = gsprt_llr_pentanomial(sym, -50.0, 50.0);
        assert!(llr_sym.abs() < 1e-12, "symmetric outcomes must give llr 0, got {llr_sym}");
        // Under the production asymmetric pair (H0 p=0.5 vs H1 p=threshold+0.05)
        // a dead-even record is evidence FOR H0: negative, and far from +bound.
        let elo1 = 400.0 * (0.60f64 / 0.40).log10();
        let llr_h0 = gsprt_llr_pentanomial(sym, 0.0, elo1);
        assert!(llr_h0 < 0.0, "even record must lean H0, got {llr_h0}");
        assert!(llr_h0 > -SPRT_BOUND, "14 even pairs must not be decisive alone");

        // Monotonicity: shifting mass from LL to WW increases the LLR.
        let low = gsprt_llr_pentanomial([6, 2, 4, 2, 0], 0.0, elo1);
        let high = gsprt_llr_pentanomial([0, 2, 4, 2, 6], 0.0, elo1);
        assert!(low < llr_h0 && llr_h0 < high, "llr must be monotone in pair points");

        // Dominant 2-0 sweeps: 20 straight WW pairs must cross the promotion
        // bound DESPITE the raw one-bin variance being 0 — the 0.5 pseudo-count
        // regularization keeps the variance finite instead of degenerating.
        let sweep = gsprt_llr_pentanomial([0, 0, 0, 0, 20], 0.0, elo1);
        assert!(
            sweep > SPRT_BOUND,
            "20 straight 2-0 pairs must cross +{SPRT_BOUND}, got {sweep}"
        );
        // ...and the mirrored massacre crosses the rejection bound.
        let swept = gsprt_llr_pentanomial([20, 0, 0, 0, 0], 0.0, elo1);
        assert!(swept < -SPRT_BOUND, "20 straight 0-2 pairs must reject, got {swept}");
    }

    // --- 8. pair_bin mapping (all 9 outcome combinations) ------------------- //
    #[test]
    fn pair_bin_mapping() {
        use GameWinner::*;
        assert_eq!(pair_bin(Champion, Champion), 0); // LL
        assert_eq!(pair_bin(Champion, Draw), 1); // LD
        assert_eq!(pair_bin(Draw, Champion), 1);
        assert_eq!(pair_bin(Challenger, Champion), 2); // WL
        assert_eq!(pair_bin(Champion, Challenger), 2);
        assert_eq!(pair_bin(Draw, Draw), 2); // DD folds into the middle bin
        assert_eq!(pair_bin(Challenger, Draw), 3); // WD
        assert_eq!(pair_bin(Draw, Challenger), 3);
        assert_eq!(pair_bin(Challenger, Challenger), 4); // WW
    }

    // --- 9. opening pairs: determinism + legacy equivalence ----------------- //
    #[test]
    fn opening_pairs_determinism_and_legacy_equivalence() {
        let cfg = eval_cfg(8, 64);

        // LEGACY EQUIVALENCE: empty `starts` must reproduce run_eval_match
        // byte-for-byte (same master-rng draw pattern, same start position).
        let legacy = run_eval_match(&uniform, &goal_biased, &cfg, &mut Rng::new(42));
        let empty = run_eval_match_openings(&uniform, &goal_biased, &cfg, &[], &mut Rng::new(42));
        assert_eq!(empty.result, legacy, "empty starts must equal the legacy match");
        assert_eq!(empty.pairs(), legacy.n_games / 2, "penta must count every pair");
        // Pair points sum to the flat challenger score (half-point bookkeeping).
        let pair_points: f64 = empty
            .penta
            .iter()
            .enumerate()
            .map(|(k, &c)| k as f64 * 0.5 * c as f64)
            .sum();
        assert_eq!(pair_points, legacy.challenger_score());

        // PAIR DETERMINISM: same seed => identical PairMatchResult, from openings.
        let starts = test_starts();
        let a = run_eval_match_openings(&uniform, &goal_biased, &cfg, &starts, &mut Rng::new(7));
        let b = run_eval_match_openings(&uniform, &goal_biased, &cfg, &starts, &mut Rng::new(7));
        assert_eq!(a, b, "same seed must reproduce the identical paired result");
        // The strong net still sweeps from any near-even opening.
        assert!(a.result.challenger_win_rate() > 0.7);

        // opening_index is a pure function with in-range output.
        for seed in [1u64, 2, 3, 0xDEAD_BEEF, u64::MAX] {
            let i = opening_index(seed, starts.len());
            assert!(i < starts.len());
            assert_eq!(i, opening_index(seed, starts.len()));
        }
    }

    // --- 10. opening pairs: identical nets => every pair splits 1-1 --------- //
    #[test]
    fn opening_pair_color_fairness() {
        // With champion == challenger the two games of a pair run the SAME
        // searches from the SAME seed and opening; only the role label swaps.
        // So every decisive pair lands in the middle (1-1) bin and the score is
        // an EXACT 0.5 — the color-blindness fix the opening pairs exist for.
        let starts = test_starts();
        let m = run_eval_match_openings(
            &goal_biased,
            &goal_biased,
            &eval_cfg(12, 64),
            &starts,
            &mut Rng::new(5),
        );
        assert_eq!(m.penta, [0, 0, 6, 0, 0], "identical nets: every pair must split 1-1");
        assert!((m.result.challenger_win_rate() - 0.5).abs() < 1e-9);
        // ...and the pentanomial LLR of a perfectly-even record leans H0.
        let elo1 = 400.0 * (0.60f64 / 0.40).log10();
        assert!(m.llr(0.0, elo1) <= 0.0);
    }
}
