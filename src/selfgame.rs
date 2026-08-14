//! Phase 4.1 — self-play game runner (std-only, generic over an [`Evaluator`]).
//!
//! [`play_self_play_game`] plays one full MCTS game from a start position,
//! recording a [`Sample`] for every searched (pre-move) position, then on
//! completion assigns the value targets (+1/-1 own-perspective for a win; a
//! move-cap fallback scores a draw or by goal distance). The output
//! [`GameOutcome`] is the unit the Phase-4.1 serializer ([`crate::write_samples`])
//! persists.
//!
//! ## std-only / ALWAYS compiled
//! Generic over [`crate::mcts::Evaluator`], so it runs against either a real
//! `nn`-gated `TchEvaluator` (see `src/bin/gen_selfplay.rs`) or a plain closure —
//! the inline tests use a deterministic goal-biased dummy evaluator so a full game
//! terminates fast with no libtorch. The sample format itself lives in
//! [`crate::sample`].

use crate::mcts::{
    run_mcts, run_mcts_batched, run_mcts_batched_with_noise, run_mcts_batched_with_noise_reused,
    run_mcts_with_noise, BatchEvaluator, BatchedConfig, Evaluator, SubTree,
};
use crate::sample::{
    assign_values_discounted_at, cap_goal_distance_score, goal_distance, GameResult, Sample,
};
use crate::selfplay::{resign_disabled_for_game, SelfPlayParams};
use crate::{generate_all_moves, index_to_move, move_to_index, GameState, Move, MoveBuf, Rng, GOAL};

/// How a move-capped (unfinished) game is scored.
#[derive(Clone, Copy, Debug)]
pub enum CapScoring {
    /// Treat the cap as a draw (`0` value for every sample).
    Draw,
    /// Score the final position by goal distance ([`cap_goal_distance_score`]).
    GoalDistance,
}

/// Per-game self-play configuration.
pub struct GameConfig {
    /// MCTS / temperature / noise hyperparameters.
    pub params: SelfPlayParams,
    /// Hard ply cap for early noisy games (keeps a non-converging game bounded).
    pub move_cap: u32,
    /// How to score the position when the cap is hit before a terminal.
    pub cap_scoring: CapScoring,
    /// Whether to mix root Dirichlet noise into each search (self-play exploration).
    pub use_root_noise: bool,
    /// Lc0-style TREE REUSE across plies: after playing move `a`, the subtree
    /// under `a` seeds the next ply's search ([`SearchResult::extract_subtree`] →
    /// the `_reused` search entries), inheriting its visits/values (~1.5-2x
    /// effective sims). `false` (default) = fresh tree every ply, byte-identical
    /// to the pre-reuse data path. When enabled, the single-leaf game path routes
    /// through the batched search at `BatchedConfig::sequential()` (bit-identical
    /// search semantics) so reuse works at any `batch_l`.
    pub tree_reuse: bool,
    /// Once the mover's OPPONENT is out of walls, bypass search and play the
    /// EXACT race move ([`race_policy_move`] → [`race_solve`], a full retrograde
    /// solve of the frozen pawn game — **not** the greedy [`race_move`], which
    /// has no production caller); the recorded sample gets a
    /// ONE-HOT policy on that move (perfect racing supervision, no search cost).
    /// `false` (default) = search every ply, byte-identical to the pre-shortcut
    /// data path.
    pub race_shortcut: bool,
    /// Per-ply discount on decisive value targets — the "win faster" signal
    /// ([`crate::sample::assign_values_discounted`]). `1.0` (default) = classic
    /// undiscounted ±1 targets, bit-identical to the historical data path.
    /// Production uses ~0.99 so a win in 20 outvalues a win in 80 and search
    /// learns to convert instead of shuffle. Pair with a looser resign threshold.
    pub value_discount: f32,
    /// KataGo-style PLAYOUT-CAP RANDOMIZATION. Probability that a move gets the
    /// FULL noisy `params.n_sims` search AND a recorded policy sample; the rest
    /// play a cheap [`GameConfig::cheap_sims`] search with NO root noise and NO
    /// sample (they only steer the trajectory). Policy-target quality is
    /// unchanged (targets come exclusively from full searches) while games cost
    /// a fraction of the sims. `1.0` (default) = every move full, byte-identical
    /// legacy path (no extra rng draws). Inactive unless `cheap_sims > 0`.
    pub full_search_prob: f32,
    /// Simulations for the cheap (non-recorded) moves under playout-cap
    /// randomization. `0` (default) disables the feature entirely.
    pub cheap_sims: u32,
    /// Q/Z MIXED VALUE TARGETS: final value target =
    /// `(1 - q_mix) * z_discounted + q_mix * q_root` where `q_root` is the
    /// search's own root value (own-player frame) recorded at each full move.
    /// Cuts target variance massively (Lc0/KataGo standard). Proof-shortcut
    /// one-hot samples keep pure z (they are exact). `0.0` (default) = legacy.
    pub q_mix: f32,
    /// OPENING DIVERSIFICATION: play up to this many uniform-random legal plies
    /// at the start of each game (drawn per game from the game rng), recording
    /// NO samples for them — pure trajectory de-correlation (KataGo-style).
    /// `0` (default) = legacy.
    pub opening_random_plies: u32,
    /// GUMBEL-ALPHAZERO roots for FULL self-play searches (batched path):
    /// `m > 0` replaces Dirichlet-noise PUCT with sequential halving over `m`
    /// Gumbel-sampled candidates ([`crate::mcts::run_gumbel_root`]); the
    /// recorded policy target is the completed-Q improved policy and the move
    /// played is the halving winner (no temperature sampling — exploration
    /// comes from the Gumbel draw). `0` (default) = classic PUCT+noise.
    pub gumbel_m: usize,
    /// HUMAN OPENING BOOK seeding (community-measured +72 Elo for Zero-Ink;
    /// closes the off-distribution "anti-AI opening" hole): with probability
    /// `opening_book_prob`, a game starts by replaying a book line sampled
    /// with the book's precomputed cumulative weights (sqrt(count) at load —
    /// diversity over raw frequency), recording NO samples for those plies.
    /// Book games skip the uniform-random opening plies. `None`/`0.0`
    /// (default) = legacy.
    pub opening_book: Option<OpeningBook>,
    pub opening_book_prob: f32,
    /// KataGo forced playouts + policy-target pruning for FULL noisy searches:
    /// noise-boosted root children get a `sqrt(k*P*N)` visit floor during
    /// search, and the same quota is subtracted from the recorded policy
    /// target ([`crate::mcts::SearchResult::policy_pruned`]). `0.0` (default)
    /// = off, byte-identical legacy. KataGo uses `k = 2`.
    pub forced_k: f32,
    /// Plane count of RECORDED sample tensors (16 classic | 20 v20
    /// wall-saliency) — a RUN-LEVEL property, read once from
    /// `planes_from_env()` at generator init (orchestrator / `gen_selfplay`)
    /// and threaded here so the hot loop never touches the env. Default 16 =
    /// byte-identical legacy shards. This is independent of the EVALUATOR's
    /// per-instance plane handling (`nn*.rs`): the search net and the recorded
    /// data normally agree, but nothing couples them here.
    pub record_planes: usize,
}

impl Default for GameConfig {
    fn default() -> Self {
        GameConfig {
            params: SelfPlayParams::default(),
            move_cap: 400,
            cap_scoring: CapScoring::GoalDistance,
            use_root_noise: true,
            tree_reuse: false,
            race_shortcut: false,
            value_discount: 1.0,
            full_search_prob: 1.0,
            cheap_sims: 0,
            forced_k: 0.0,
            gumbel_m: 0,
            q_mix: 0.0,
            opening_random_plies: 0,
            opening_book: None,
            opening_book_prob: 0.0,
            record_planes: crate::PLANES,
        }
    }
}

impl GameConfig {
    /// The effective [`crate::LabelConvention`] games under this config are
    /// labelled with — the shard-manifest stamp (data_audit S3). Everything
    /// comes from the RESOLVED config (a parameter, not a write-time env
    /// read); the four exceptions are process-wide by construction: the
    /// exact-labels gate (`QUORIDOR_EXACT_LABELS`, the same OnceCell the
    /// sampler itself consults), the completed-Q target gate
    /// (`QUORIDOR_GUMBEL_TARGETS`, the same OnceLock [`gumbel_targets_m`] the
    /// self-play loop consults), the graph-driver gate
    /// (`QUORIDOR_MCGS_DRIVER`, the same OnceLock [`mcgs_driver_armed`] the
    /// worker dispatch consults) and the binary sha (compile-time, build.rs).
    pub fn label_convention(&self) -> crate::LabelConvention {
        crate::LabelConvention {
            gamma: self.value_discount,
            q_mix: self.q_mix,
            forced_k: self.forced_k,
            exact_labels: crate::solve::exact_labels_enabled(),
            planes: self.record_planes,
            n_sims: self.params.n_sims,
            resign_threshold: self.params.resign.threshold,
            playout_fraction: self.params.resign.playout_fraction,
            // Policy-target provenance: both Gumbel regimes (the explicit
            // `gumbel_m` config and the env-armed target-only mode) record
            // the completed-Q improved policy, everything else records the
            // visit-count distribution.
            policy_target: if self.gumbel_m > 0 || gumbel_targets_m() > 0 {
                "completed_q".to_string()
            } else {
                "visits".to_string()
            },
            // Search-driver provenance: the graph driver replaces the tree
            // search process-wide when armed (`QUORIDOR_MCGS_DRIVER`, the
            // same OnceLock the parallel worker dispatch consults).
            search_driver: if mcgs_driver_armed() { "mcgs" } else { "tree" }.to_string(),
            git_sha: env!("QUORIDOR_BUILD_SHA").to_string(),
        }
    }
}

/// `QUORIDOR_GUMBEL_TARGETS` arms COMPLETED-Q POLICY TARGETS (env-gated,
/// drastic-frontier #2) for the batched self-play loop
/// ([`play_self_play_game_batched`]): every recorded full move searches with
/// [`crate::mcts::run_gumbel_root`] and records its completed-Q improved
/// policy as the training target instead of the visit-count distribution,
/// while move SELECTION keeps the classic exploration semantics (sampled from
/// that improved policy at the schedule's tau via
/// [`crate::selfplay::sample_policy_by_temperature`]; the halving winner once
/// tau hits the argmax floor — no rng draw, mirroring the visit sampler).
///
/// Value: `1` arms the paper-default `m = 16` root candidates; `m >= 2` arms
/// exactly that candidate count; anything else (unset, `0`, garbage) = OFF.
/// An explicit `cfg.gumbel_m > 0` (the full Gumbel-move regime,
/// `QUORIDOR_GUMBEL_M`) takes precedence over this switch. Read once per
/// process (same [`std::sync::OnceLock`] style as the mcts root-FPU gate);
/// default OFF — byte-identical legacy behavior, zero extra rng draws.
pub fn gumbel_targets_m() -> usize {
    #[cfg(test)]
    if let Some(m) = GUMBEL_TARGETS_TEST_OVERRIDE.with(|c| c.get()) {
        return m;
    }
    static M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        parse_gumbel_targets(std::env::var("QUORIDOR_GUMBEL_TARGETS").ok().as_deref())
    })
}

/// Pure value mapping behind [`gumbel_targets_m`] (split out so the parse is
/// unit-testable without touching process env): `"1"` → 16 (paper-default
/// candidate count), `"m"` with `m >= 2` → `m`, everything else → 0 (off).
fn parse_gumbel_targets(raw: Option<&str>) -> usize {
    match raw.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(1) => 16,
        Some(m) if m >= 2 => m,
        _ => 0,
    }
}

#[cfg(test)]
thread_local! {
    /// Test-only PER-THREAD override for [`gumbel_targets_m`] (`None` = read
    /// the env exactly as in production). Thread-local by design: libtest
    /// runs tests on sibling threads of one process, so an armed test can
    /// never leak into the default-off suites (and the process-wide OnceLock
    /// env read stays untouched, preserving its read-once contract).
    static GUMBEL_TARGETS_TEST_OVERRIDE: std::cell::Cell<Option<usize>> =
        std::cell::Cell::new(None);
}

/// `QUORIDOR_MCGS_DRIVER=1` arms the MONTE-CARLO GRAPH self-play driver on
/// the production generator path: [`crate::parallel::run_parallel_selfplay`]'s
/// per-game worker (the seam both `gen_selfplay` write modes and the
/// orchestrator's self-play phase run through) dispatches
/// [`play_self_play_game_mcgs`] instead of the tree drivers. BOTH tree
/// branches are replaced ([`play_self_play_game_batched`] at `batch_l > 1`
/// and the single-leaf [`play_self_play_game`] at `batch_l == 1`, via the
/// graph config's VL-gated-off `batch_l = 1` form), so an armed run can never
/// silently mix tree games under an `"mcgs"` stamp. Anything but exactly
/// `"1"` = OFF.
///
/// Read once per process (same [`std::sync::OnceLock`] style as the mcts
/// root-FPU gate); default OFF — byte-identical legacy behavior, the tree
/// dispatch untouched. Provenance: [`GameConfig::label_convention`] stamps
/// `search_driver = "mcgs"` when armed (`"tree"` otherwise). Incompatible
/// with both Gumbel regimes: the worker dispatch asserts `gumbel_m == 0` and
/// [`gumbel_targets_m`] `== 0` at setup — the fail-early mirror of the
/// driver's own asserts (die before the first game, not mid-shard).
pub fn mcgs_driver_armed() -> bool {
    #[cfg(test)]
    if let Some(v) = MCGS_DRIVER_TEST_OVERRIDE.with(|c| c.get()) {
        return v;
    }
    static ARMED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ARMED.get_or_init(|| {
        std::env::var("QUORIDOR_MCGS_DRIVER").map_or(false, |v| v == "1")
    })
}

#[cfg(test)]
thread_local! {
    /// Test-only PER-THREAD override for [`mcgs_driver_armed`] (`None` = read
    /// the env exactly as in production). Same design as
    /// [`GUMBEL_TARGETS_TEST_OVERRIDE`]: thread-local so an armed test can
    /// never leak into the default-off suites. `pub(crate)` because the
    /// dispatch smoke test lives next to the seam in `parallel.rs`.
    pub(crate) static MCGS_DRIVER_TEST_OVERRIDE: std::cell::Cell<Option<bool>> =
        std::cell::Cell::new(None);
}

/// Loaded opening book: `(line, cumulative_weight)` pairs, weights sqrt(count)
/// cumulative for one-draw sampling. Arc: GameConfig clones per worker.
pub type OpeningBook = std::sync::Arc<Vec<(Vec<String>, f32)>>;

/// Load a `{"moves":[...],"count":N}` JSONL opening book as `(line, RAW count)`
/// pairs, in file order. House parser — same fixed shape rules as the
/// loss-mining reader. This is the single book parser: [`load_opening_book`]
/// (sqrt-count cumulative weights for one-draw sampling) and the human-book
/// gate stratum ([`human_gate_starts`], raw count weighting) both build on it,
/// so the two consumers can never drift on notation/shape parsing.
pub fn load_opening_book_lines(path: &str) -> std::io::Result<Vec<(Vec<String>, f32)>> {
    use std::io::BufRead;
    let f = std::fs::File::open(path)?;
    let mut lines: Vec<(Vec<String>, f32)> = Vec::new();
    for l in std::io::BufReader::new(f).lines() {
        let l = l?;
        let Some(ms) = l.find("\"moves\"") else { continue };
        let Some(lb) = l[ms..].find('[') else { continue };
        let Some(rb) = l[ms + lb..].find(']') else { continue };
        let moves: Vec<String> = l[ms + lb + 1..ms + lb + rb]
            .split(',')
            .map(|s| s.trim().trim_matches('"').to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if moves.is_empty() {
            continue;
        }
        let count = l
            .find("\"count\"")
            .and_then(|ci| l[ci + 7..].chars().skip_while(|c| !c.is_ascii_digit()).take_while(|c| c.is_ascii_digit()).collect::<String>().parse::<f32>().ok())
            .unwrap_or(1.0);
        lines.push((moves, count));
    }
    Ok(lines)
}

/// Load a `{"moves":[...],"count":N}` JSONL opening book (the output of
/// python/wallz_to_openings.py) for SELF-PLAY seeding. Weights are sqrt(count):
/// the 63%-dominant main line stays common but stops drowning the
/// named-opening deviations. Parsing is [`load_opening_book_lines`].
pub fn load_opening_book(path: &str) -> std::io::Result<OpeningBook> {
    let raw = load_opening_book_lines(path)?;
    let mut lines: Vec<(Vec<String>, f32)> = Vec::with_capacity(raw.len());
    let mut cum = 0.0f32;
    for (moves, count) in raw {
        cum += count.sqrt();
        lines.push((moves, cum));
    }
    Ok(std::sync::Arc::new(lines))
}

/// Replay one opening line (our text notation: pawn `"e2"`, wall `"e3h"`/`"e3v"`)
/// onto `state`. Every move is parsed against the live legal set — a
/// stale/foreign line stops replaying at the first mismatch (partial prefixes
/// are still fine opening diversity). Returns plies applied.
///
/// Pub seam shared by the self-play book seeding ([`apply_book_opening`] via
/// `GameConfig.opening_book`) and the EVAL opening-pair machinery
/// ([`opening_starts`]) so the two paths can never drift on notation parsing.
pub fn apply_opening_line(state: &mut GameState, line: &[String]) -> u32 {
    let mut applied = 0;
    for notation in line {
        if state.is_terminal() {
            break;
        }
        let mut buf = MoveBuf::new();
        generate_all_moves(state, &mut buf);
        let t = notation.as_bytes();
        let mv = if t.len() == 3 && t[2] == b'h' || t.len() == 3 && t[2] == b'v' {
            let (sc, sr) = ((t[0] - b'a') as usize, (t[1] - b'1') as usize);
            if sr >= 8 || sc >= 8 {
                break;
            }
            Move::wall((sr * 8 + sc) as u8, t[2] == b'h')
        } else if t.len() == 2 {
            let (c, r) = ((t[0] - b'a') as usize, (t[1] - b'1') as usize);
            if r >= 9 || c >= 9 {
                break;
            }
            Move::step((r * 9 + c) as u8)
        } else {
            break;
        };
        if !buf.as_slice().contains(&mv) {
            break;
        }
        state.make_move(mv);
        applied += 1;
    }
    applied
}

/// Replay a weighted-sampled book line onto `state` (unrecorded plies).
/// Returns plies applied. Sampling draws exactly one `rng.below(1_000_000)`;
/// the replay itself is [`apply_opening_line`].
fn apply_book_opening(state: &mut GameState, book: &OpeningBook, rng: &mut Rng) -> u32 {
    let total = match book.last() {
        Some(&(_, c)) => c,
        None => return 0,
    };
    let draw = (rng.below(1_000_000) as f32 / 1_000_000.0) * total;
    let idx = book.partition_point(|&(_, c)| c < draw).min(book.len() - 1);
    apply_opening_line(state, &book[idx].0)
}

/// Build the EVAL opening-pair start set from a loaded book: replay every line
/// from the start position and keep the positions where the WHOLE line applied
/// cleanly (non-terminal, `>= 1` ply). Duplicates (transpositions) are dropped
/// so a uniform draw over the returned slice is uniform over DISTINCT openings.
///
/// Filter choice (documented, deliberate): this is the "uniform" opening
/// filter — a uniform sample over the book's distinct openings, NOT the
/// champion-Q "even-position" filter. The book lines are short human-played
/// prefixes (2–6 plies), so the whole set is near-balanced by construction;
/// a champion-value probe filter ("even") was considered and deferred — a
/// badly calibrated probe ADDS variance, and uniform sampling was verified
/// acceptable for pair-level scoring (each opening is played once per color,
/// so any single-opening imbalance cancels within its pair).
pub fn opening_starts(book: &OpeningBook) -> Vec<GameState> {
    // Dedup on the LOGICAL position (pawns/walls/side), not derived-`PartialEq`
    // GameState equality: the incremental DSU arrays are move-order-dependent,
    // so two transpositions of the same position would otherwise both survive.
    let key = |s: &GameState| (s.hblock, s.vblock, s.pawn, s.walls_left, s.wall_h, s.wall_v, s.side);
    let mut starts: Vec<GameState> = Vec::new();
    for (line, _) in book.iter() {
        let mut s = GameState::start();
        let applied = apply_opening_line(&mut s, line);
        if applied as usize == line.len()
            && applied > 0
            && !s.is_terminal()
            && !starts.iter().any(|t| key(t) == key(&s))
        {
            starts.push(s);
        }
    }
    starts
}

// ---------------------------------------------------------------------------
// HUMAN-BOOK GATE STRATUM (gen4 recipe, phase 1) — promotion evidence must
// include performance on the top human-book starts. The internal gate + anchor
// pool sample the combined book UNIFORMLY over deduped starts; the external
// cert weights lines by HUMAN play frequency — and the two disagreed in
// production (promo-1/2/4 certified 93.4% / 50.0% / 50.3% count-weighted on
// the top-20 human lines while all three cleared the same internal gate;
// runs/farm/twosims_attack_aug10.md). These helpers are the std-only,
// unit-testable half; the orchestrator's env-gated rung wires them to the
// eval-match machinery.
// ---------------------------------------------------------------------------

/// Configuration for the human-book gate stratum, parsed from the environment
/// by the orchestrator. `None` = stratum DISABLED (the default): the gate is
/// byte-identical to the pre-stratum gate.
///
///   QUORIDOR_GATE_HUMAN_BOOK   path to the human book (arming switch)
///   QUORIDOR_GATE_HUMAN_FLOOR  count-weighted score floor (default 0.45)
///   QUORIDOR_GATE_HUMAN_TOP    top-N lines by count played (default 20 —
///                              85.3% of human mass per the Aug-10 forensics)
#[derive(Clone, Debug, PartialEq)]
pub struct HumanGateSpec {
    pub book_path: String,
    pub floor: f64,
    pub top_n: usize,
}

impl HumanGateSpec {
    /// Pure core of [`HumanGateSpec::from_env`] — `get` is the env lookup, so
    /// tests can pin the parsing without touching process globals.
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Option<Self> {
        let book_path = get("QUORIDOR_GATE_HUMAN_BOOK").filter(|p| !p.trim().is_empty())?;
        let floor = get("QUORIDOR_GATE_HUMAN_FLOOR")
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|f| f.is_finite() && (0.0..=1.0).contains(f))
            .unwrap_or(0.45);
        let top_n = get("QUORIDOR_GATE_HUMAN_TOP")
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(20);
        Some(HumanGateSpec { book_path, floor, top_n })
    }

    /// Read the stratum config from the environment; `None` (the default,
    /// `QUORIDOR_GATE_HUMAN_BOOK` unset/empty) disables the stratum entirely.
    pub fn from_env() -> Option<Self> {
        Self::from_lookup(|k| std::env::var(k).ok())
    }
}

/// Build the human-book rung's start set: the top-`top_n` lines by RAW count
/// (stable order — file order breaks count ties), each replayed to a start
/// position, keeping `(start, count)` so the rung can score count-weighted
/// like the external cert (`ka/ladder.py --book-mode exhaustive`). Lines that
/// do not replay cleanly (partial apply, terminal) are dropped;
/// transpositions of one position are merged with their counts SUMMED, so no
/// human mass is silently lost to the dedup.
pub fn human_gate_starts(lines: &[(Vec<String>, f32)], top_n: usize) -> Vec<(GameState, f64)> {
    let key = |s: &GameState| (s.hblock, s.vblock, s.pawn, s.walls_left, s.wall_h, s.wall_v, s.side);
    let mut order: Vec<usize> = (0..lines.len()).collect();
    // Stable sort: equal counts keep file order, so the pick is deterministic.
    order.sort_by(|&a, &b| {
        lines[b].1.partial_cmp(&lines[a].1).unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut starts: Vec<(GameState, f64)> = Vec::new();
    for &i in order.iter().take(top_n) {
        let (line, count) = &lines[i];
        let mut s = GameState::start();
        let applied = apply_opening_line(&mut s, line);
        if applied as usize != line.len() || applied == 0 || s.is_terminal() {
            continue;
        }
        match starts.iter_mut().find(|(t, _)| key(t) == key(&s)) {
            Some((_, c)) => *c += *count as f64,
            None => starts.push((s, *count as f64)),
        }
    }
    starts
}

/// Count-weighted challenger score over the rung's pairs — the exact measure
/// `ka/ladder.py` reports for exhaustive certs. `pairs` is one entry per book
/// line: `(count weight, challenger pair points 0..=2)` (each pair is two
/// color-swapped games; win 1, draw 0.5 per game). Returns the weighted
/// PER-GAME score in `[0, 1]`, or `None` when no weighted games were played —
/// callers must treat `None` as "the rung never ran", never as 0.5.
pub fn count_weighted_score(pairs: &[(f64, f64)]) -> Option<f64> {
    let wtot: f64 = pairs.iter().map(|(w, _)| *w).sum();
    if wtot <= 0.0 {
        return None;
    }
    Some(pairs.iter().map(|(w, s)| w * (s / 2.0)).sum::<f64>() / wtot)
}

/// The human-book rung's veto verdict: `Some(reason)` cancels the promotion.
///
/// * An EMPTY rung (no games / no weighted score) is a HARD veto — "the match
///   never ran" must never read as "it passed" (the anchor-pool lesson).
/// * Below-floor weighted score vetoes. The rung is exhaustive (every line
///   played exactly once per color), so unlike the pool rung there is no
///   sampling noise to model: the point estimate IS the measurement.
pub fn human_rung_verdict(weighted: Option<f64>, n_games: u32, floor: f64) -> Option<String> {
    match weighted {
        None => Some("no weighted games played — empty rung is a hard veto".to_string()),
        Some(_) if n_games == 0 => {
            Some("no games played — empty rung is a hard veto".to_string())
        }
        Some(w) if w < floor => Some(format!("weighted score {w:.3} < {floor:.2} floor")),
        Some(_) => None,
    }
}

/// The product of one self-play game: the per-move samples (values already
/// assigned), the game result, and the number of plies played.
pub struct GameOutcome {
    /// One sample per searched position, in play order; `value` already assigned.
    pub samples: Vec<Sample>,
    /// The terminal/cap result this game ended on.
    pub result: GameResult,
    /// Number of plies played (`>= samples.len()` — cheap/opening moves record
    /// no samples).
    pub plies: u32,
    /// Resign-holdout false-positive report: `Some(true)` iff this was a
    /// HOLDOUT game (the 10% played to the end), resignation WOULD have fired,
    /// and the would-be resigner went on to WIN — i.e. resigning would have
    /// thrown a won game. `Some(false)` = would have fired and was right (or
    /// never fired). `None` = not a holdout game. Feeds the orchestrator's
    /// adaptive resign-threshold controller.
    pub resign_fp: Option<bool>,
}

/// The optimal move in a WALL-LESS RACE, or `None` when the position is not one.
///
/// Once BOTH players have zero walls, Quoridor collapses to a deterministic foot
/// race: nobody can alter the board again, so the best strategy is simply to
/// minimize your own shortest-path distance to goal every ply. This returns the
/// legal move (pawn steps AND jumps — evaluated by the distance of the RESULTING
/// position, so a tempo-gaining jump is preferred automatically) that minimizes
/// the mover's [`goal_distance`]; ties break to the FIRST such move in movegen
/// order (deterministic). Search engines waste simulations here and, at low sim
/// counts, can even misplay a lost-by-one-tempo race that this never does.
///
/// (Known theoretical edge: rare jump-tempo positions where stepping ADJACENT to
/// the opponent to bait/deny a jump beats pure distance-greedy. Both sides using
/// the same policy keeps self-play symmetric; exact race minimax is future work.)
///
/// # NO PRODUCTION CALLER (audited 2026-08-12, item E / `runs/engine_sprint/race_audit.md`)
/// Every shortcut — self-play, eval and webserve — goes through
/// [`race_policy_move`] → [`race_solve`], the *exact* solve. This function is
/// reached only from tests. Do not wire it into a decision path: use
/// [`race_solve`]. Kept as the documented greedy baseline the exact solver fixed.
pub fn race_move(s: &GameState) -> Option<Move> {
    if s.walls_left[0] != 0 || s.walls_left[1] != 0 {
        return None;
    }
    let mover = s.side as usize;
    let mut buf = MoveBuf::new();
    generate_all_moves(s, &mut buf);
    let mut best: Option<(Move, u32)> = None;
    for &mv in buf.as_slice() {
        let mut c = *s;
        c.make_move(mv);
        let d = goal_distance(c.pawn[mover], GOAL[mover], c.hblock, c.vblock).unwrap_or(u32::MAX);
        if best.map_or(true, |(_, bd)| d < bd) {
            best = Some((mv, d));
        }
    }
    best.map(|(mv, _)| mv)
}

/// The bare M14 distance band: **hands empty** and `d_mover <= d_opp - 1`.
///
/// # THIS IS NOT A WIN CLAIM. Do not use it as one.
/// The literature result ("the shortest-path racer wins from a strict 1-tempo
/// lead", runs/solve_proofs/verdict.md §6.1 / claim M14) is certified on
/// **9×9 k=0** — the *empty* board — and on 5×5 k=1, i.e. two walls on a 5×5
/// board. It does **not** survive the transfer to walled 9×9 boards. Measured by
/// `tests/race_vectors.rs::racer_cutoff_domain_census` against the exact
/// retrograde solver on 242 frozen 9×9 boards (0…20 placed walls):
///
/// ```text
/// bare band fires 1,093,865 times  ->  41 of those positions are NOT wins
/// ```
///
/// and the engine's own [`race_solve`] independently confirms every one of them.
/// The mechanism is a goalkeeper: the mover's shortest route runs through the
/// opponent's cell inside a walled corridor, where the permissive jump lands
/// *past* the doorway instead of through it, so the tempo count is a fiction.
/// No cheap local guard repairs it — forbidding contact leaves 23 violations,
/// forbidding the opponent from standing on the mover's shortest-path bundle
/// leaves 12, both together leave 12.
///
/// Use it as a *feature* / move-ordering hint. For a verdict, call
/// [`race_solve`] (a full exact solve of the same frozen game — the only sound
/// answer at 9×9, and already what every production call site uses) or
/// [`racer_cutoff`] (the same band restricted to the certified domain).
#[inline]
pub fn racer_band(s: &GameState) -> bool {
    if s.walls_left != [0, 0] {
        return false;
    }
    let me = s.side as usize;
    let (Some(dm), Some(dop)) = (
        goal_distance(s.pawn[me], GOAL[me], s.hblock, s.vblock),
        goal_distance(s.pawn[1 - me], GOAL[1 - me], s.hblock, s.vblock),
    ) else {
        return false;
    };
    // NEVER `dm <= dop` — see racer_cutoff's tightness note.
    dm + 1 <= dop
}

/// EXACTLY TIGHT racer cutoff (solve_proofs §6.1 / M14), restricted to the
/// domain where the certificate actually holds — a PROVEN-WIN verdict for the
/// side to move with no search and no retrograde table.
///
/// ```text
/// both hands empty  AND  no walls on the board  AND  d_mover <= d_opp - 1
///     =>  the MOVER WINS
/// ```
///
/// `Some(true)` = the side to move has a forced win. `None` = **no verdict** —
/// the position may be a win, a draw or a loss; the caller must search or call
/// [`race_solve`]. This function NEVER returns `Some(false)`: it is a one-sided
/// certificate, not an evaluation.
///
/// # The `+ 1` is load-bearing — do not "simplify" it away
/// The band is **exactly tight**. Relaxing `d_mover + 1 <= d_opp` to
/// `d_mover <= d_opp` admits **10 / 21 / 36 genuine LOSSES** at N = 5 / 7 / 9
/// (runs/solve_proofs/verdict.md §6.1, `proof_menger.md` §S3, claim M14). On the
/// 9×9 board those 36 are the head-on files: e.g. mover P0 on `(row 3, col 0)`,
/// P1 on `(row 5, col 0)`, both distance 5 — P0 to move **loses in 10 plies**,
/// because stepping into contact hands P1 the free straight jump and with it the
/// tempo. The wall-free **start position** with empty hands is one of the 36.
/// `tests/race_vectors.rs::relaxed_racer_band_has_real_losses` and
/// `racer_cutoff_boundary_counterexamples` both fail the moment the `+ 1` goes.
///
/// # The empty-board gate is load-bearing too
/// See [`racer_band`]: the same inequality, applied with walls on the board,
/// is a **false proof 41 times in 1,093,865 firings** across 242 exact 9×9
/// boards. Widening this gate re-introduces those. In practice this means the
/// cutoff never fires in a real game (hands are empty only after all 20 walls
/// are placed) — which is the honest answer: at 9×9 there is no cheap sound
/// racer cutoff, and [`race_solve`] is the one to use.
///
/// # Relationship to [`race_solve`]
/// `race_solve` is a full exact retrograde solve of the same frozen pawn game:
/// strictly stronger (it decides draws and losses too, and it wins positions
/// outside this band, on any board) and more expensive (~13k-state DP vs 2 BFS).
#[inline]
pub fn racer_cutoff(s: &GameState) -> Option<bool> {
    // Walls in ANY hand => out of the certified domain. (Note this is STRICTER
    // than race_solve's gate, which only needs the OPPONENT's hand empty.)
    if s.walls_left != [0, 0] {
        return None;
    }
    // Walls ON the board => out of the certified domain as well; the transfer
    // to walled 9x9 is measurably false. Do NOT relax this.
    if s.hblock != 0 || s.vblock != 0 {
        return None;
    }
    if racer_band(s) {
        Some(true)
    } else {
        None
    }
}

/// The immediate WINNING move — a pawn move (jumps included) that lands on the
/// mover's goal row THIS ply — if one exists: Quoridor's "mate in 1". Playing it
/// is exactly optimal (the game ends, nothing else matters); searching past it
/// is pure wasted budget, and at panic-mode sim counts a search could even miss
/// it. Cheap: one movegen + at most ~12 pawn-move applications.
pub fn instant_win_move(s: &GameState) -> Option<Move> {
    let me = s.side as usize;
    let mut buf = MoveBuf::new();
    generate_all_moves(s, &mut buf);
    for &mv in buf.as_slice() {
        if mv.is_wall() {
            continue; // wall placements never end the game
        }
        let mut c = *s;
        c.make_move(mv);
        let won = if me == 0 { c.pawn[0] >= 72 } else { c.pawn[1] <= 8 };
        if won {
            return Some(mv);
        }
    }
    None
}

/// EXACT solve of the PAWN-ONLY race game from `s` — the position with both
/// wall reserves treated as empty and the wall configuration frozen. Requires
/// the MOVER's OPPONENT to have 0 walls (else returns `None`): the opponent's
/// real move set is then exactly the solved game's, so a proven win here is a
/// proven win in the real game (the mover simply never uses its own walls; extra
/// unused options cannot hurt a winning strategy).
///
/// Returns `(best_move, mover_wins)`:
/// * `mover_wins == true` — `best_move` starts a FORCED win (fastest: min plies).
/// * `mover_wins == false` — the pawn-only game is lost or drawn (a blockade
///   cycle counts as a draw = not-winning); `best_move` is the best resistance
///   (prefer reaching a draw-cycle, else the LONGEST losing line). A caller with
///   walls in hand should ignore it and search; a caller with 0 walls should play
///   it (the game is fully determined, search adds nothing).
///
/// Method: retrograde/fixpoint labeling over the 81×81×2 (= 13 122) state space
/// using the real movegen (jumps handled exactly — this also fixes the greedy
/// [`race_move`]'s known head-on flaw where it gifts the opponent a tempo jump).
/// Cost ~ a few ms — called once per shortcut ply, vs hundreds of ms of search.
///
/// This exactness discharges the whole community race-parity rulebook
/// (docs/discord_intel/theory.md §3) by construction: delta>=2 races, equal
/// distance/tempo, delta==1 jump interactions over the full shortest-path SET
/// (incl. jump-into-fortress and non-colliding-paths-but-jump-wins), pure-race
/// mutual zugzwang, and blockade cycles (unlabeled states = draw class, so a
/// repetition can never surface as a proven win). Pinned against an
/// independent retrograde solver in tests/race_rulebook_tests.rs.
pub fn race_solve(s: &GameState) -> Option<(Move, bool)> {
    let me = s.side as usize;
    if s.walls_left[1 - me] != 0 {
        return None;
    }

    // Frozen-wall pawn-only template: movegen emits ONLY pawn moves at [0,0].
    let mut tmpl = *s;
    tmpl.walls_left = [0, 0];

    const N: usize = 81 * 81 * 2;
    #[inline]
    fn idx(p0: u8, p1: u8, stm: u8) -> usize {
        (p0 as usize) * 162 + (p1 as usize) * 2 + stm as usize
    }
    // status: 0 unknown/draw, 1 = WIN for the side to move, 2 = LOSS for it.
    // dist: plies to the forced end under optimal play (min for WIN, max for LOSS).
    let mut status = vec![0u8; N];
    let mut dist = vec![0u16; N];

    // Successor list per state, built once with the real movegen. `None` entry =
    // illegal/unreachable state (overlapping pawns) — skipped.
    let mut succs: Vec<Option<Vec<(u8, u8, u8)>>> = vec![None; N];
    let mut buf = MoveBuf::new();
    for p0 in 0u8..81 {
        for p1 in 0u8..81 {
            if p0 == p1 {
                continue;
            }
            // Already-terminal configurations never occur as "to move" states.
            if p0 >= 72 || p1 <= 8 {
                continue;
            }
            for stm in 0u8..2 {
                let mut st = tmpl;
                st.pawn = [p0, p1];
                st.side = stm;
                buf.clear();
                generate_all_moves(&st, &mut buf);
                let mut list = Vec::with_capacity(buf.as_slice().len());
                for &mv in buf.as_slice() {
                    let mut c = st;
                    c.make_move(mv);
                    list.push((c.pawn[0], c.pawn[1], c.side));
                }
                succs[idx(p0, p1, stm)] = Some(list);
            }
        }
    }

    // Fixpoint sweeps: a state is WIN if any successor is terminal-for-mover or
    // LOSS-for-its-mover; LOSS if ALL successors are WIN-for-their-mover.
    // Terminal successor = the move just made reached the mover's goal.
    #[inline]
    fn terminal_win(p0: u8, p1: u8, prev_stm: u8) -> bool {
        if prev_stm == 0 {
            p0 >= 72
        } else {
            p1 <= 8
        }
    }
    loop {
        let mut changed = false;
        for p0 in 0u8..81 {
            for p1 in 0u8..81 {
                for stm in 0u8..2 {
                    let i = idx(p0, p1, stm);
                    if status[i] != 0 {
                        continue;
                    }
                    let Some(list) = &succs[i] else { continue };
                    let mut all_opp_win = !list.is_empty();
                    let mut best_win: Option<u16> = None;
                    let mut worst_loss: u16 = 0;
                    for &(q0, q1, nstm) in list {
                        if terminal_win(q0, q1, stm) {
                            best_win = Some(best_win.map_or(1, |b: u16| b.min(1)));
                            all_opp_win = false;
                            continue;
                        }
                        match status[idx(q0, q1, nstm)] {
                            2 => {
                                // opponent-to-move is LOST there => winning move
                                let d = dist[idx(q0, q1, nstm)] + 1;
                                best_win = Some(best_win.map_or(d, |b| b.min(d)));
                                all_opp_win = false;
                            }
                            1 => worst_loss = worst_loss.max(dist[idx(q0, q1, nstm)] + 1),
                            _ => all_opp_win = false, // unknown/draw successor
                        }
                    }
                    if let Some(d) = best_win {
                        status[i] = 1;
                        dist[i] = d;
                        changed = true;
                    } else if all_opp_win {
                        status[i] = 2;
                        dist[i] = worst_loss;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Read off the best move from the REAL position (pawn-only move list).
    let mut st = tmpl;
    st.pawn = s.pawn;
    st.side = s.side;
    buf.clear();
    generate_all_moves(&st, &mut buf);
    let stm = s.side;
    let mut best: Option<(Move, u8, u16)> = None; // (move, class, dist) class: 0 win, 1 draw, 2 loss
    for &mv in buf.as_slice() {
        let mut c = st;
        c.make_move(mv);
        let (q0, q1, nstm) = (c.pawn[0], c.pawn[1], c.side);
        let (class, d) = if terminal_win(q0, q1, stm) {
            (0u8, 1u16)
        } else {
            match status[idx(q0, q1, nstm)] {
                2 => (0, dist[idx(q0, q1, nstm)] + 1), // they're lost => our win
                0 => (1, 0),                           // draw cycle
                _ => (2, dist[idx(q0, q1, nstm)] + 1), // they win => our loss
            }
        };
        let better = match best {
            None => true,
            Some((_, bc, bd)) => {
                class < bc
                    || (class == bc
                        && ((class == 0 && d < bd)      // fastest win
                            || (class == 2 && d > bd))) // longest resistance
            }
        };
        if better {
            best = Some((mv, class, d));
        }
    }
    best.map(|(mv, class, _)| (mv, class == 0))
}

/// FORCED-MATE search: prove a 100% win even though the OPPONENT still holds a
/// couple of walls. Sufficient-strategy construction: WE forgo our own walls
/// (pawn moves only — a win proven under fewer options is a win with more),
/// while the opponent gets their FULL move set (pawn moves + every legal wall).
/// AND/OR proof search: at our nodes ONE winning child suffices; at theirs ALL
/// children must stay winning. Memoized on the exact position
/// (wall slots + pawns + opponent walls + side); results are only cached for
/// COMPLETED evaluations, and a depth cap + node budget abort as "unproven"
/// (falls through to normal search) — the function can be wrong only in the
/// SAFE direction, never claiming a win that isn't forced.
///
/// Cheap-attempt gates (returns `None` immediately unless): opponent has 1..=2
/// walls (0 walls is [`race_solve`]'s exact domain), our goal distance <= 8,
/// and we're not obviously behind (d_us <= d_opp + 1). Worst-case budget
/// ~150k nodes ≈ under ~0.2s; typical near-goal proofs are microseconds.
///
/// Repetition/zugzwang soundness (theory.md §3 category 4/5): proofs bottom
/// out ONLY at real goal arrivals under a strictly decreasing depth, and the
/// memo stores completed subproofs only — entries can reference only EARLIER
/// completions, so the composite strategy is well-founded and a cycle can
/// never be counted as a win. Drawn/zugzwang positions inside the gates
/// (e.g. the corpus turn-77 and shuffle-draw positions) come back `None`;
/// see tests/race_rulebook_tests.rs.
pub fn forced_win_move(s: &GameState) -> Option<Move> {
    use std::collections::HashMap;

    let me = s.side as usize;
    let opp = 1 - me;
    let opp_walls = s.walls_left[opp];
    if opp_walls == 0 || opp_walls > 2 {
        return None;
    }
    let d_me = goal_distance(s.pawn[me], GOAL[me], s.hblock, s.vblock).unwrap_or(u32::MAX);
    let d_op = goal_distance(s.pawn[opp], GOAL[opp], s.hblock, s.vblock).unwrap_or(u32::MAX);
    if d_me > 8 || d_me > d_op + 1 {
        return None; // not plausibly forced — don't spend the budget
    }

    // We never place walls in the proof: zero OUR reserve so movegen emits only
    // pawn moves at our nodes while the opponent's reserve stays live.
    let mut root = *s;
    root.walls_left[me] = 0;

    // Win within D plies; longer wins exist but stay unproven (sound).
    let depth_cap = (2 * d_me + 4 * opp_walls as u32 + 2).min(24) as u8;
    let budget = 150_000usize;

    type Key = (u64, u64, u8, u8, u8, bool); // wall slots, pawns, opp reserve, our-turn?
    struct Ctx {
        memo: HashMap<Key, bool>,
        nodes: usize,
        budget: usize,
        me: usize,
    }
    fn key(s: &GameState, me: usize, our_turn: bool) -> Key {
        (s.wall_h, s.wall_v, s.pawn[0], s.pawn[1], s.walls_left[1 - me], our_turn)
    }
    /// true == PROVEN win for `ctx.me`; false == unproven-or-lost. `None` from
    /// budget exhaustion propagates as unproven WITHOUT memoization.
    fn prove(s: &GameState, depth: u8, ctx: &mut Ctx) -> Option<bool> {
        ctx.nodes += 1;
        if ctx.nodes > ctx.budget {
            return None; // budget: abort the whole proof (caller treats as unproven)
        }
        let our_turn = s.side as usize == ctx.me;
        if depth == 0 {
            return Some(false); // depth cap: unproven
        }
        let k = key(s, ctx.me, our_turn);
        if let Some(&v) = ctx.memo.get(&k) {
            return Some(v);
        }
        let mut buf = MoveBuf::new();
        generate_all_moves(s, &mut buf);
        let result = if our_turn {
            // OR node: pawn moves only (our reserve is zeroed), best-first by
            // resulting distance so wins are found fast.
            let mut kids: Vec<(u32, GameState)> = Vec::new();
            for &mv in buf.as_slice() {
                let mut c = *s;
                c.make_move(mv);
                if goal_reached(&c, ctx.me) {
                    ctx.memo.insert(k, true);
                    return Some(true);
                }
                let d = goal_distance(c.pawn[ctx.me], GOAL[ctx.me], c.hblock, c.vblock)
                    .unwrap_or(u32::MAX);
                kids.push((d, c));
            }
            kids.sort_by_key(|&(d, _)| d);
            let mut won = false;
            for (_, c) in kids {
                match prove(&c, depth - 1, ctx) {
                    None => return None,
                    Some(true) => {
                        won = true;
                        break;
                    }
                    Some(false) => {}
                }
            }
            won
        } else {
            // AND node: EVERY opponent reply (pawn + walls) must stay winning.
            // Fail-fast ordering: their pawn moves first (racing is usually
            // their best try), then walls by how much they delay us.
            let mut walls: Vec<(std::cmp::Reverse<u32>, GameState)> = Vec::new();
            let mut all_win = true;
            for &mv in buf.as_slice() {
                let mut c = *s;
                c.make_move(mv);
                if goal_reached(&c, 1 - ctx.me) {
                    all_win = false; // they can win outright
                    break;
                }
                if mv.is_wall() {
                    let d = goal_distance(c.pawn[ctx.me], GOAL[ctx.me], c.hblock, c.vblock)
                        .unwrap_or(u32::MAX);
                    walls.push((std::cmp::Reverse(d), c));
                } else {
                    match prove(&c, depth - 1, ctx) {
                        None => return None,
                        Some(false) => {
                            all_win = false;
                            break;
                        }
                        Some(true) => {}
                    }
                }
            }
            if all_win {
                walls.sort_by_key(|&(d, _)| d); // most-delaying walls first
                for (_, c) in walls {
                    match prove(&c, depth - 1, ctx) {
                        None => return None,
                        Some(false) => {
                            all_win = false;
                            break;
                        }
                        Some(true) => {}
                    }
                }
            }
            all_win
        };
        ctx.memo.insert(k, result);
        Some(result)
    }
    #[inline]
    fn goal_reached(s: &GameState, p: usize) -> bool {
        if p == 0 {
            s.pawn[0] >= 72
        } else {
            s.pawn[1] <= 8
        }
    }

    // Root: try OUR pawn moves best-first; return the first proven-winning one.
    let mut ctx = Ctx { memo: HashMap::new(), nodes: 0, budget, me };
    let mut buf = MoveBuf::new();
    generate_all_moves(&root, &mut buf);
    let mut kids: Vec<(u32, Move, GameState)> = Vec::new();
    for &mv in buf.as_slice() {
        let mut c = root;
        c.make_move(mv);
        if goal_reached(&c, me) {
            return Some(mv); // (instant_win_move usually catches this earlier)
        }
        let d = goal_distance(c.pawn[me], GOAL[me], c.hblock, c.vblock).unwrap_or(u32::MAX);
        kids.push((d, mv, c));
    }
    kids.sort_by_key(|&(d, _, _)| d);
    for (_, mv, c) in kids {
        match prove(&c, depth_cap, &mut ctx) {
            Some(true) => return Some(mv),
            Some(false) => {}
            None => return None, // budget blown — unproven, fall to search
        }
    }
    None
}

/// The RACE-SHORTCUT policy move, or `None` when the position doesn't qualify.
/// Fires only when the mover's opponent has 0 walls, and then only when playing
/// the pawn-only race is SAFE to commit to:
/// * mover also has 0 walls — the game is fully determined; play the exact-solve
///   move whatever the verdict (optimal win, draw-hold, or longest resistance);
/// * mover still holds walls — commit ONLY on a PROVEN win (otherwise search:
///   the mover's walls may rescue a lost/drawn race).
pub fn race_policy_move(s: &GameState) -> Option<Move> {
    let me = s.side as usize;
    if s.walls_left[1 - me] != 0 {
        return None;
    }
    let (mv, win) = race_solve(s)?;
    if win || s.walls_left[me] == 0 {
        Some(mv)
    } else {
        None
    }
}

/// Self-play winner rule (NEVER used for MCTS backup): P0 wins by reaching row 8
/// (`pawn[0] >= 72`), P1 by reaching row 0 (`pawn[1] <= 8`).
fn winner(s: &GameState) -> Option<u8> {
    if s.pawn[0] >= 72 {
        Some(0)
    } else if s.pawn[1] <= 8 {
        Some(1)
    } else {
        None
    }
}

/// Play one full MCTS self-play game from `start`, returning the recorded samples
/// with value targets assigned.
///
/// Each ply: run MCTS (with root noise iff `cfg.use_root_noise`), record the
/// SEARCHED (pre-move) position with its visit-count policy target, then sample
/// the played move at the schedule's temperature and advance. Terminal positions
/// are never recorded. On exit, a terminal is scored as a [`GameResult::Win`]; a
/// move-cap exit is scored per `cfg.cap_scoring`.
///
/// SIGN CHECK: the last recorded sample is the pre-winning state whose `player`
/// equals the winner, so [`assign_values`] gives it `+1` — correct.
pub fn play_self_play_game<E: Evaluator>(
    start: GameState,
    evaluator: &E,
    cfg: &GameConfig,
    rng: &mut Rng,
) -> GameOutcome {
    // The completed-Q target mode needs the batched Gumbel machinery
    // ([`crate::mcts::run_gumbel_root`] is `BatchEvaluator`-only). Refuse
    // loudly rather than silently record visit targets under a stamp that
    // says `completed_q`. Env unset (the default) never trips this.
    assert_eq!(
        gumbel_targets_m(),
        0,
        "QUORIDOR_GUMBEL_TARGETS requires the batched self-play path \
         (play_self_play_game_batched, batch_l > 1)"
    );
    let mut state = start;
    let mut samples = Vec::new();
    // Real ply of each recorded sample — value discounting must use PLIES to the
    // end, not sample indices (samples are SPARSE under playout-cap
    // randomization: cheap moves record nothing).
    let mut sample_plies: Vec<u32> = Vec::new();
    let mut ply = 0u32;

    // Resignation (Phase-3.3 mechanism, wired here): a game PERMITS resignation
    // iff `enabled && !resign_disabled_for_game(..)` — the holdout draw happens
    // ONLY when enabled, so `enabled = false` consumes zero rng values and stays
    // byte-identical to the pre-resign data path (the determinism contracts).
    let resign_cfg = &cfg.params.resign;
    let resign_active = resign_cfg.enabled && !resign_disabled_for_game(resign_cfg, rng);
    let mut resigned_winner: Option<u8> = None;
    // Resign-holdout FP tracking: in the played-to-the-end 10%, note whether
    // resignation WOULD have fired and for which side (feeds adaptive tuning).
    let holdout = resign_cfg.enabled && !resign_active;
    let mut would_resign_side: Option<u8> = None;
    // Per-sample root-Q for the q/z mixed value target (NaN = exact shortcut
    // sample, keeps pure z).
    let mut sample_qs: Vec<f32> = Vec::new();
    // HUMAN OPENING BOOK: with prob opening_book_prob replay a sampled human
    // line (unrecorded); book games skip the random plies below.
    let mut book_opening = false;
    if let Some(book) = &cfg.opening_book {
        if cfg.opening_book_prob > 0.0
            && rng.below(1_000_000) < (cfg.opening_book_prob * 1e6) as u32
        {
            ply += apply_book_opening(&mut state, book, rng) as u32;
            book_opening = true;
        }
    }
    // OPENING DIVERSIFICATION: unrecorded uniform-random plies (0..=max drawn
    // per game) de-correlate trajectories; zero rng draws when off.
    if !book_opening && cfg.opening_random_plies > 0 {
        let r = rng.below(cfg.opening_random_plies + 1);
        for _ in 0..r {
            if state.is_terminal() {
                break;
            }
            let mut buf = MoveBuf::new();
            generate_all_moves(&state, &mut buf);
            let mv = buf.as_slice()[rng.below(buf.len as u32) as usize];
            state.make_move(mv);
            ply += 1;
        }
    }
    // Tree reuse carry (None every ply when cfg.tree_reuse is off).
    let mut carry: Option<SubTree> = None;

    while !state.is_terminal() && ply < cfg.move_cap {
        // Wall-less race: play the optimal racing move without searching; record a
        // one-hot policy sample (perfect racing supervision). The reuse carry is
        // stale from here on (no more searches this game) — drop it.
        if cfg.race_shortcut {
            // Mate-in-1 first: cheaper than the race solve and applies with ANY
            // wall counts. One-hot sample = perfect terminal supervision.
            if let Some(mv) = instant_win_move(&state) {
                let a = move_to_index(&state, mv);
                samples.push(Sample::record_planes(&state, &[(a, 1.0)], cfg.record_planes));
                sample_plies.push(ply);
                sample_qs.push(f32::NAN);
                state.make_move(mv);
                ply += 1;
                carry = None;
                continue; // loop exits: the position is terminal
            }
            if let Some(mv) = race_policy_move(&state) {
                let a = move_to_index(&state, mv);
                samples.push(Sample::record_planes(&state, &[(a, 1.0)], cfg.record_planes));
                sample_plies.push(ply);
                sample_qs.push(f32::NAN);
                state.make_move(mv);
                ply += 1;
                carry = None;
                continue;
            }
            // Forced mate vs 1-2 remaining opponent walls (proof search; cheap
            // gates inside — rarely attempts, never wrong).
            if let Some(mv) = forced_win_move(&state) {
                let a = move_to_index(&state, mv);
                samples.push(Sample::record_planes(&state, &[(a, 1.0)], cfg.record_planes));
                sample_plies.push(ply);
                sample_qs.push(f32::NAN);
                state.make_move(mv);
                ply += 1;
                carry = None;
                continue;
            }
        }

        // KataGo playout-cap randomization: most moves get a CHEAP, noiseless,
        // unrecorded search that only steers the trajectory; a random
        // `full_search_prob` fraction get the full noisy search AND become
        // policy-training samples. Zero rng draws when the feature is off.
        let cap_rand = cfg.cheap_sims > 0 && cfg.full_search_prob < 1.0;
        let full_move =
            !cap_rand || rng.below(1_000_000) < (cfg.full_search_prob * 1_000_000.0) as u32;
        let move_sims = if full_move { cfg.params.n_sims } else { cfg.cheap_sims };
        let move_noise = full_move && cfg.use_root_noise;

        let res = if cfg.tree_reuse {
            // Reuse requires the batched search entries; at
            // BatchedConfig::sequential() the search is bit-identical to run_mcts,
            // and the single-leaf evaluator is bridged through the blanket
            // Fn(&[GameState]) BatchEvaluator impl (one-leaf waves).
            let bridged = |s: &[GameState]| -> Vec<(Vec<(usize, f32)>, f32)> {
                s.iter().map(|st| evaluator.evaluate(st)).collect()
            };
            run_mcts_batched_with_noise_reused(
                state,
                &bridged,
                move_sims,
                cfg.params.c_puct,
                BatchedConfig::sequential(),
                move_noise.then_some(&cfg.params.root_noise),
                move_noise.then_some(&mut *rng),
                carry.take(),
            )
        } else if move_noise {
            run_mcts_with_noise(
                state,
                evaluator,
                move_sims,
                cfg.params.c_puct,
                &cfg.params.root_noise,
                rng,
            )
        } else {
            run_mcts(state, evaluator, move_sims, cfg.params.c_puct)
        };

        // Record the state we SEARCHED (pre-move); its policy is the visit-count
        // distribution over legal root children. Cheap (playout-capped) moves
        // record NOTHING — their shallow visit distributions would pollute the
        // policy targets; they exist only to advance the game.
        if full_move {
            let target = if move_noise && cfg.forced_k > 0.0 {
                res.policy_pruned(cfg.forced_k)
            } else {
                res.policy()
            };
            samples.push(Sample::record_planes(&state, &target, cfg.record_planes));
            sample_plies.push(ply);
            sample_qs.push(res.root_value_side_to_move() as f32);
        }

        // The side to move resigns instead of playing (searched position keeps its
        // sample — real search data; value targets come from the resignation result).
        // Checked BEFORE sample_action, so no rng is drawn on the resign path.
        if holdout && would_resign_side.is_none() && res.should_resign(resign_cfg) {
            would_resign_side = Some(state.side);
        }
        if resign_active && res.should_resign(resign_cfg) {
            resigned_winner = Some(1 - state.side);
            ply += 1;
            break;
        }

        let tau = cfg.params.temperature.tau(ply);
        let a = res.sample_action(tau, rng);
        let mv = index_to_move(&state, a).expect("sampled action reconstructs to a legal move");
        state.make_move(mv);
        ply += 1;
        if cfg.tree_reuse {
            carry = res.extract_subtree(a);
        }
    }

    let result = if let Some(w) = resigned_winner {
        GameResult::Win(w)
    } else if state.is_terminal() {
        GameResult::Win(winner(&state).expect("terminal has a winner"))
    } else {
        match cfg.cap_scoring {
            CapScoring::Draw => GameResult::CapDraw,
            CapScoring::GoalDistance => GameResult::CapGoalDistance {
                score_p0: cap_goal_distance_score(&state),
            },
        }
    };

    assign_values_discounted_at(&mut samples, &sample_plies, ply, result, cfg.value_discount);
    // Q/Z mixed value target: blend the search's own root estimate into the
    // (discounted) game outcome — huge variance reduction on the value head.
    if cfg.q_mix > 0.0 {
        for (s, &q) in samples.iter_mut().zip(&sample_qs) {
            if q.is_finite() {
                s.value = (1.0 - cfg.q_mix) * s.value + cfg.q_mix * q;
            }
        }
    }
    // Auxiliary targets: moves-left + FINAL race differential (player frame).
    let final_dd0 = {
        let d0 =
            goal_distance(state.pawn[0], GOAL[0], state.hblock, state.vblock).unwrap_or(81) as f32;
        let d1 =
            goal_distance(state.pawn[1], GOAL[1], state.hblock, state.vblock).unwrap_or(81) as f32;
        ((d1 - d0) / crate::DIST_NORM).clamp(-1.0, 1.0)
    };
    for (s, &p) in samples.iter_mut().zip(&sample_plies) {
        s.aux[0] = ((ply - p) as f32 / crate::sample::AUX_MOVES_LEFT_NORM).min(1.0);
        s.aux[1] = if s.player == 0 { final_dd0 } else { -final_dd0 };
    }
    let resign_fp = if holdout {
        Some(matches!((would_resign_side, &result), (Some(side), GameResult::Win(w)) if side == *w))
    } else {
        None
    };
    GameOutcome { samples, result, plies: ply, resign_fp }
}

/// Within-tree **batched** self-play: identical to [`play_self_play_game`] except
/// each ply searches with [`run_mcts_batched_with_noise`] (Phase-3.3 virtual-loss
/// leaf collection) so ONE game emits a WAVE of up to `bcfg.batch_l` leaves per
/// forward. Driven through a [`crate::parallel::BatchingClient`], `K` games each
/// emitting `batch_l`-wide waves fill a `K × batch_l` GPU batch with only `K`
/// threads — decoupling the realized batch size from the OS-thread count, which is
/// the lever the single-leaf path (max batch = worker count) cannot pull.
///
/// EQUIVALENCE: with `BatchedConfig::sequential()` (`batch_l = 1`) this is
/// bit-identical to [`play_self_play_game`] (the batched search reduces to the
/// sequential one and the RNG draw order — noise then `sample_action` — is the
/// same). With `batch_l > 1` the virtual-loss exploration perturbs the visit
/// counts slightly (best move preserved, near-zero strength drift — the standard
/// Lc0/KataGo batched-self-play trade), so the produced samples are NOT
/// byte-identical to the single-leaf path but ARE deterministic and
/// worker-count-invariant for a fixed per-game seed.
pub fn play_self_play_game_batched<B: BatchEvaluator>(
    start: GameState,
    batch_eval: &B,
    cfg: &GameConfig,
    bcfg: BatchedConfig,
    rng: &mut Rng,
) -> GameOutcome {
    let mut state = start;
    let mut samples = Vec::new();
    // EXACT VALUE LABELS (opt-in, QUORIDOR_EXACT_LABELS=1): per sampled
    // position, an oracle/proof-exact stm-frame value target (NaN = none).
    // Overrides the discounted-outcome + q_mix blend after the game — ground
    // truth beats any estimate wherever it is provable (soft-solve part 3).
    let mut sample_exact: Vec<f32> = Vec::new();
    let mut exact_oracle = crate::solve::Oracle::new(8);
    let mut exact_of = |s: &GameState| -> f32 {
        crate::solve::exact_label(s, &mut exact_oracle, cfg.value_discount)
    };
    // Real ply of each recorded sample — value discounting must use PLIES to the
    // end, not sample indices (samples are SPARSE under playout-cap
    // randomization: cheap moves record nothing).
    let mut sample_plies: Vec<u32> = Vec::new();
    let mut ply = 0u32;

    // Resignation wiring — identical semantics to [`play_self_play_game`]; the
    // holdout draw happens ONLY when enabled (zero rng change when off).
    let resign_cfg = &cfg.params.resign;
    let resign_active = resign_cfg.enabled && !resign_disabled_for_game(resign_cfg, rng);
    let mut resigned_winner: Option<u8> = None;
    // Resign-holdout FP tracking: in the played-to-the-end 10%, note whether
    // resignation WOULD have fired and for which side (feeds adaptive tuning).
    let holdout = resign_cfg.enabled && !resign_active;
    let mut would_resign_side: Option<u8> = None;
    // Per-sample root-Q for the q/z mixed value target (NaN = exact shortcut
    // sample, keeps pure z).
    let mut sample_qs: Vec<f32> = Vec::new();
    // HUMAN OPENING BOOK: with prob opening_book_prob replay a sampled human
    // line (unrecorded); book games skip the random plies below.
    let mut book_opening = false;
    if let Some(book) = &cfg.opening_book {
        if cfg.opening_book_prob > 0.0
            && rng.below(1_000_000) < (cfg.opening_book_prob * 1e6) as u32
        {
            ply += apply_book_opening(&mut state, book, rng) as u32;
            book_opening = true;
        }
    }
    // OPENING DIVERSIFICATION: unrecorded uniform-random plies (0..=max drawn
    // per game) de-correlate trajectories; zero rng draws when off.
    if !book_opening && cfg.opening_random_plies > 0 {
        let r = rng.below(cfg.opening_random_plies + 1);
        for _ in 0..r {
            if state.is_terminal() {
                break;
            }
            let mut buf = MoveBuf::new();
            generate_all_moves(&state, &mut buf);
            let mv = buf.as_slice()[rng.below(buf.len as u32) as usize];
            state.make_move(mv);
            ply += 1;
        }
    }
    let mut carry: Option<SubTree> = None;

    while !state.is_terminal() && ply < cfg.move_cap {
        // Wall-less race shortcut — identical semantics to [`play_self_play_game`].
        if cfg.race_shortcut {
            // Mate-in-1 first: cheaper than the race solve and applies with ANY
            // wall counts. One-hot sample = perfect terminal supervision.
            if let Some(mv) = instant_win_move(&state) {
                let a = move_to_index(&state, mv);
                samples.push(Sample::record_planes(&state, &[(a, 1.0)], cfg.record_planes));
                sample_plies.push(ply);
                sample_qs.push(f32::NAN);
                sample_exact.push(exact_of(&state));
                state.make_move(mv);
                ply += 1;
                carry = None;
                continue; // loop exits: the position is terminal
            }
            if let Some(mv) = race_policy_move(&state) {
                let a = move_to_index(&state, mv);
                samples.push(Sample::record_planes(&state, &[(a, 1.0)], cfg.record_planes));
                sample_plies.push(ply);
                sample_qs.push(f32::NAN);
                sample_exact.push(exact_of(&state));
                state.make_move(mv);
                ply += 1;
                carry = None;
                continue;
            }
            // Forced mate vs 1-2 remaining opponent walls (proof search; cheap
            // gates inside — rarely attempts, never wrong).
            if let Some(mv) = forced_win_move(&state) {
                let a = move_to_index(&state, mv);
                samples.push(Sample::record_planes(&state, &[(a, 1.0)], cfg.record_planes));
                sample_plies.push(ply);
                sample_qs.push(f32::NAN);
                sample_exact.push(exact_of(&state));
                state.make_move(mv);
                ply += 1;
                carry = None;
                continue;
            }
        }

        // KataGo playout-cap randomization — identical semantics to
        // [`play_self_play_game`] (see there for the rationale).
        let cap_rand = cfg.cheap_sims > 0 && cfg.full_search_prob < 1.0;
        let full_move =
            !cap_rand || rng.below(1_000_000) < (cfg.full_search_prob * 1_000_000.0) as u32;
        let move_sims = if full_move { cfg.params.n_sims } else { cfg.cheap_sims };
        let move_noise = full_move && cfg.use_root_noise;
        // Cheap moves record no sample; in the argmax regime (post-cutoff tau)
        // their pick is provably unchanged under smart pruning — free sims. Full
        // moves NEVER early-stop (their distribution is a training target).
        let mut move_bcfg = bcfg;
        if !full_move && cfg.params.temperature.tau(ply) <= crate::TAU_ARGMAX_EPS {
            move_bcfg.early_stop = true;
            move_bcfg.solver = true; // exact proofs for unrecorded argmax moves
        }
        if full_move && move_noise {
            move_bcfg.forced_k = cfg.forced_k;
        }

        // GUMBEL branch: full moves route through sequential halving; the
        // improved completed-Q policy is the sample, the halving winner is the
        // move, and the winner's subtree carries over like any search.
        if cfg.gumbel_m > 0 && full_move {
            let (best, policy, root_v, gres) = crate::mcts::run_gumbel_root(
                state,
                batch_eval,
                move_sims,
                cfg.params.c_puct,
                cfg.gumbel_m,
                move_bcfg,
                rng,
                if cfg.tree_reuse { carry.take() } else { None },
            );
            samples.push(Sample::record_planes(&state, &policy, cfg.record_planes));
            sample_plies.push(ply);
            sample_qs.push(root_v as f32);
            sample_exact.push(exact_of(&state));
            if holdout
                && would_resign_side.is_none()
                && crate::selfplay::should_resign(root_v, resign_cfg)
            {
                would_resign_side = Some(state.side);
            }
            if resign_active && crate::selfplay::should_resign(root_v, resign_cfg) {
                resigned_winner = Some(1 - state.side);
                ply += 1;
                break;
            }
            let mv = index_to_move(&state, best).expect("gumbel winner reconstructs");
            if cfg.tree_reuse {
                carry = gres.extract_subtree(best);
            } else {
                carry = None;
            }
            state.make_move(mv);
            ply += 1;
            continue;
        }

        // COMPLETED-Q POLICY TARGETS (`QUORIDOR_GUMBEL_TARGETS`, env-gated):
        // full moves search with Gumbel sequential halving purely for the
        // TARGET — the recorded policy is [`crate::mcts::run_gumbel_root`]'s
        // completed-Q improved policy over ALL legal root actions — while
        // move SELECTION keeps the classic exploration semantics: sampled
        // from that improved policy at the schedule's tau, the halving
        // winner (argmax, no rng draw) once tau hits the argmax floor.
        // Explicit `cfg.gumbel_m > 0` (the full Gumbel-move regime, handled
        // above) wins over the env switch; env unset ⇒ `gt_m == 0` and this
        // branch is dead code — byte-identical legacy behavior.
        let gt_m = if cfg.gumbel_m == 0 { gumbel_targets_m() } else { 0 };
        if gt_m > 0 && full_move {
            let (best, policy, root_v, gres) = crate::mcts::run_gumbel_root(
                state,
                batch_eval,
                move_sims,
                cfg.params.c_puct,
                gt_m,
                move_bcfg,
                rng,
                if cfg.tree_reuse { carry.take() } else { None },
            );
            samples.push(Sample::record_planes(&state, &policy, cfg.record_planes));
            sample_plies.push(ply);
            sample_qs.push(root_v as f32);
            sample_exact.push(exact_of(&state));
            if holdout
                && would_resign_side.is_none()
                && crate::selfplay::should_resign(root_v, resign_cfg)
            {
                would_resign_side = Some(state.side);
            }
            if resign_active && crate::selfplay::should_resign(root_v, resign_cfg) {
                resigned_winner = Some(1 - state.side);
                ply += 1;
                break;
            }
            let tau = cfg.params.temperature.tau(ply);
            let a = if tau <= crate::TAU_ARGMAX_EPS {
                best // argmax regime: play the halving winner, no rng draw
            } else {
                crate::selfplay::sample_policy_by_temperature(&policy, tau, rng)
            };
            let mv = index_to_move(&state, a).expect("gumbel-target action reconstructs");
            if cfg.tree_reuse {
                carry = gres.extract_subtree(a);
            } else {
                carry = None;
            }
            state.make_move(mv);
            ply += 1;
            continue;
        }

        let res = if cfg.tree_reuse {
            run_mcts_batched_with_noise_reused(
                state,
                batch_eval,
                move_sims,
                cfg.params.c_puct,
                move_bcfg,
                move_noise.then_some(&cfg.params.root_noise),
                move_noise.then_some(&mut *rng),
                carry.take(),
            )
        } else if move_noise {
            run_mcts_batched_with_noise(
                state,
                batch_eval,
                move_sims,
                cfg.params.c_puct,
                move_bcfg,
                &cfg.params.root_noise,
                rng,
            )
        } else {
            run_mcts_batched(state, batch_eval, move_sims, cfg.params.c_puct, move_bcfg)
        };

        if full_move {
            let target = if move_noise && cfg.forced_k > 0.0 {
                res.policy_pruned(cfg.forced_k)
            } else {
                res.policy()
            };
            samples.push(Sample::record_planes(&state, &target, cfg.record_planes));
            sample_plies.push(ply);
            sample_qs.push(res.root_value_side_to_move() as f32);
            sample_exact.push(exact_of(&state));
        }

        if holdout && would_resign_side.is_none() && res.should_resign(resign_cfg) {
            would_resign_side = Some(state.side);
        }
        if resign_active && res.should_resign(resign_cfg) {
            resigned_winner = Some(1 - state.side);
            ply += 1;
            break;
        }

        let tau = cfg.params.temperature.tau(ply);
        let a = res.sample_action(tau, rng);
        let mv = index_to_move(&state, a).expect("sampled action reconstructs to a legal move");
        state.make_move(mv);
        ply += 1;
        if cfg.tree_reuse {
            carry = res.extract_subtree(a);
        }
    }

    let result = if let Some(w) = resigned_winner {
        GameResult::Win(w)
    } else if state.is_terminal() {
        GameResult::Win(winner(&state).expect("terminal has a winner"))
    } else {
        match cfg.cap_scoring {
            CapScoring::Draw => GameResult::CapDraw,
            CapScoring::GoalDistance => GameResult::CapGoalDistance {
                score_p0: cap_goal_distance_score(&state),
            },
        }
    };

    assign_values_discounted_at(&mut samples, &sample_plies, ply, result, cfg.value_discount);
    // Q/Z mixed value target: blend the search's own root estimate into the
    // (discounted) game outcome — huge variance reduction on the value head.
    if cfg.q_mix > 0.0 {
        for (s, &q) in samples.iter_mut().zip(&sample_qs) {
            if q.is_finite() {
                s.value = (1.0 - cfg.q_mix) * s.value + cfg.q_mix * q;
            }
        }
    }
    // EXACT LABELS override both the discounted outcome AND the q-blend:
    // where the oracle/proof solver proved the position, the target is ground
    // truth, not an estimate. (NaN entries = unproven, keep the blend.)
    debug_assert_eq!(sample_exact.len(), samples.len());
    for (s, &ev) in samples.iter_mut().zip(&sample_exact) {
        if ev.is_finite() {
            s.value = ev;
        }
    }
    // Auxiliary targets: moves-left + FINAL race differential (player frame).
    let final_dd0 = {
        let d0 =
            goal_distance(state.pawn[0], GOAL[0], state.hblock, state.vblock).unwrap_or(81) as f32;
        let d1 =
            goal_distance(state.pawn[1], GOAL[1], state.hblock, state.vblock).unwrap_or(81) as f32;
        ((d1 - d0) / crate::DIST_NORM).clamp(-1.0, 1.0)
    };
    for (s, &p) in samples.iter_mut().zip(&sample_plies) {
        s.aux[0] = ((ply - p) as f32 / crate::sample::AUX_MOVES_LEFT_NORM).min(1.0);
        s.aux[1] = if s.player == 0 { final_dd0 } else { -final_dd0 };
    }
    let resign_fp = if holdout {
        Some(matches!((would_resign_side, &result), (Some(side), GameResult::Win(w)) if side == *w))
    } else {
        None
    };
    GameOutcome { samples, result, plies: ply, resign_fp }
}

/// One self-play game driven by the MONTE-CARLO GRAPH search
/// ([`crate::mcgs::run_mcgs_batched_full`]) instead of the tree — item G's
/// self-play driver.
///
/// A faithful mirror of [`play_self_play_game_batched`]: same opening book,
/// same uniform-random opening plies, same race/mate shortcuts, same KataGo
/// playout-cap randomization, same root noise, same forced playouts +
/// policy-target pruning, same resignation (including the holdout FP report),
/// same temperature schedule, same discounted / q-mixed / exact-label value
/// targets, same auxiliary heads. Only the search differs, which is the whole
/// point: an A/B against `play_self_play_game_batched` isolates GRAPH vs TREE.
///
/// ## Deliberate differences from the tree driver (all documented, none silent)
/// * **Reuse is a persistent [`McgsGraph`], not an extracted subtree.** Under
///   `cfg.tree_reuse` the same graph is threaded through every ply of the game,
///   so EVERY transposition any earlier ply discovered keeps paying — strictly
///   more reuse than `extract_subtree`. The graph is dropped at the end of the
///   game. With `tree_reuse == false` a fresh graph is built per ply, matching
///   the tree's fresh-tree semantics.
/// * **Item F's denominator is applied here from day one.** Because a graph node
///   is reachable from many plies (not just the previous one), inherited root
///   visits inflate the raw counts more than in a tree; the recorded policy
///   target therefore comes from [`McgsResult::policy`] /
///   [`McgsResult::policy_pruned`], which normalize over THIS search's backups.
/// * **No Gumbel branch.** `cfg.gumbel_m` has no graph analogue yet; this
///   driver asserts it is 0 rather than silently ignoring it.
///
/// Default-off in production: the parallel self-play worker
/// ([`crate::parallel::run_parallel_selfplay`] — the `gen_selfplay` /
/// orchestrator data path) dispatches here only under `QUORIDOR_MCGS_DRIVER=1`
/// ([`mcgs_driver_armed`]); env unset = the tree drivers, byte-identical.
pub fn play_self_play_game_mcgs<B: BatchEvaluator>(
    start: GameState,
    batch_eval: &B,
    cfg: &GameConfig,
    mcfg: crate::mcgs::McgsBatchedConfig,
    rng: &mut Rng,
) -> GameOutcome {
    assert_eq!(
        cfg.gumbel_m, 0,
        "gumbel_m has no MCGS analogue yet; use play_self_play_game_batched"
    );
    assert_eq!(
        gumbel_targets_m(),
        0,
        "QUORIDOR_GUMBEL_TARGETS has no MCGS analogue yet; use play_self_play_game_batched"
    );
    let mut state = start;
    let mut samples = Vec::new();
    let mut sample_exact: Vec<f32> = Vec::new();
    let mut exact_oracle = crate::solve::Oracle::new(8);
    let mut exact_of = |s: &GameState| -> f32 {
        crate::solve::exact_label(s, &mut exact_oracle, cfg.value_discount)
    };
    let mut sample_plies: Vec<u32> = Vec::new();
    let mut sample_qs: Vec<f32> = Vec::new();
    let mut ply = 0u32;

    let resign_cfg = &cfg.params.resign;
    let resign_active = resign_cfg.enabled && !resign_disabled_for_game(resign_cfg, rng);
    let mut resigned_winner: Option<u8> = None;
    let holdout = resign_cfg.enabled && !resign_active;
    let mut would_resign_side: Option<u8> = None;

    // HUMAN OPENING BOOK / OPENING DIVERSIFICATION — identical draws and
    // identical rng consumption to the tree driver.
    let mut book_opening = false;
    if let Some(book) = &cfg.opening_book {
        if cfg.opening_book_prob > 0.0
            && rng.below(1_000_000) < (cfg.opening_book_prob * 1e6) as u32
        {
            ply += apply_book_opening(&mut state, book, rng) as u32;
            book_opening = true;
        }
    }
    if !book_opening && cfg.opening_random_plies > 0 {
        let r = rng.below(cfg.opening_random_plies + 1);
        for _ in 0..r {
            if state.is_terminal() {
                break;
            }
            let mut buf = MoveBuf::new();
            generate_all_moves(&state, &mut buf);
            let mv = buf.as_slice()[rng.below(buf.len as u32) as usize];
            state.make_move(mv);
            ply += 1;
        }
    }

    // GRAPH REUSE: one graph for the whole game under `tree_reuse`, else a
    // fresh graph every ply (the tree's fresh-tree semantics).
    let mut graph = crate::mcgs::McgsGraph::new();

    while !state.is_terminal() && ply < cfg.move_cap {
        // Wall-less race shortcut — identical semantics to the tree drivers.
        if cfg.race_shortcut {
            if let Some(mv) = instant_win_move(&state) {
                let a = move_to_index(&state, mv);
                samples.push(Sample::record(&state, &[(a, 1.0)]));
                sample_plies.push(ply);
                sample_qs.push(f32::NAN);
                sample_exact.push(exact_of(&state));
                state.make_move(mv);
                ply += 1;
                continue;
            }
            if let Some(mv) = race_policy_move(&state) {
                let a = move_to_index(&state, mv);
                samples.push(Sample::record(&state, &[(a, 1.0)]));
                sample_plies.push(ply);
                sample_qs.push(f32::NAN);
                sample_exact.push(exact_of(&state));
                state.make_move(mv);
                ply += 1;
                continue;
            }
            if let Some(mv) = forced_win_move(&state) {
                let a = move_to_index(&state, mv);
                samples.push(Sample::record(&state, &[(a, 1.0)]));
                sample_plies.push(ply);
                sample_qs.push(f32::NAN);
                sample_exact.push(exact_of(&state));
                state.make_move(mv);
                ply += 1;
                continue;
            }
        }

        // KataGo PLAYOUT-CAP RANDOMIZATION — same draw, same rng consumption.
        let cap_rand = cfg.cheap_sims > 0 && cfg.full_search_prob < 1.0;
        let full_move =
            !cap_rand || rng.below(1_000_000) < (cfg.full_search_prob * 1_000_000.0) as u32;
        let move_sims = if full_move { cfg.params.n_sims } else { cfg.cheap_sims };
        let move_noise = full_move && cfg.use_root_noise;

        let mut move_cfg = mcfg;
        // Cheap moves record no sample, so in the argmax regime early stop is
        // provably free; full moves NEVER early-stop (their distribution is a
        // training target).
        if !full_move && cfg.params.temperature.tau(ply) <= crate::TAU_ARGMAX_EPS {
            move_cfg.early_stop = true;
            move_cfg.solver = true;
        }
        if full_move && move_noise {
            move_cfg.forced_k = cfg.forced_k;
        } else {
            move_cfg.forced_k = 0.0;
        }

        if !cfg.tree_reuse {
            graph.clear();
        }
        let res = crate::mcgs::run_mcgs_batched_full(
            &mut graph,
            state,
            batch_eval,
            move_sims,
            cfg.params.c_puct,
            move_cfg,
            move_noise.then_some(&cfg.params.root_noise),
            move_noise.then_some(&mut *rng),
            None,
        );

        if full_move {
            let target = if move_noise && cfg.forced_k > 0.0 {
                res.policy_pruned(cfg.forced_k)
            } else {
                res.policy()
            };
            samples.push(Sample::record(&state, &target));
            sample_plies.push(ply);
            sample_qs.push(res.root_q as f32);
            sample_exact.push(exact_of(&state));
        }

        if holdout && would_resign_side.is_none() && res.should_resign(resign_cfg) {
            would_resign_side = Some(state.side);
        }
        if resign_active && res.should_resign(resign_cfg) {
            resigned_winner = Some(1 - state.side);
            ply += 1;
            break;
        }

        let tau = cfg.params.temperature.tau(ply);
        let a = res.sample_action(tau, rng);
        let mv = index_to_move(&state, a).expect("sampled action reconstructs to a legal move");
        state.make_move(mv);
        ply += 1;
    }

    let result = if let Some(w) = resigned_winner {
        GameResult::Win(w)
    } else if state.is_terminal() {
        GameResult::Win(winner(&state).expect("terminal has a winner"))
    } else {
        match cfg.cap_scoring {
            CapScoring::Draw => GameResult::CapDraw,
            CapScoring::GoalDistance => GameResult::CapGoalDistance {
                score_p0: cap_goal_distance_score(&state),
            },
        }
    };

    assign_values_discounted_at(&mut samples, &sample_plies, ply, result, cfg.value_discount);
    if cfg.q_mix > 0.0 {
        for (s, &q) in samples.iter_mut().zip(&sample_qs) {
            if q.is_finite() {
                s.value = (1.0 - cfg.q_mix) * s.value + cfg.q_mix * q;
            }
        }
    }
    debug_assert_eq!(sample_exact.len(), samples.len());
    for (s, &ev) in samples.iter_mut().zip(&sample_exact) {
        if ev.is_finite() {
            s.value = ev;
        }
    }
    let final_dd0 = {
        let d0 =
            goal_distance(state.pawn[0], GOAL[0], state.hblock, state.vblock).unwrap_or(81) as f32;
        let d1 =
            goal_distance(state.pawn[1], GOAL[1], state.hblock, state.vblock).unwrap_or(81) as f32;
        ((d1 - d0) / crate::DIST_NORM).clamp(-1.0, 1.0)
    };
    for (s, &p) in samples.iter_mut().zip(&sample_plies) {
        s.aux[0] = ((ply - p) as f32 / crate::sample::AUX_MOVES_LEFT_NORM).min(1.0);
        s.aux[1] = if s.player == 0 { final_dd0 } else { -final_dd0 };
    }
    let resign_fp = if holdout {
        Some(matches!((would_resign_side, &result), (Some(side), GameResult::Win(w)) if side == *w))
    } else {
        None
    };
    GameOutcome { samples, result, plies: ply, resign_fp }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::{goal_distance, read_samples, write_samples, GameMeta};
    use crate::{generate_all_moves, legal_mask_into, move_to_index, MoveBuf, ACTION_COUNT, GOAL};

    /// Deterministic dummy evaluator: priors favor moves that advance the mover
    /// toward its goal (`exp(-distance)`), value `0`. No libtorch, no rng — it
    /// pushes pawns home so a full game terminates fast.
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
            let d = goal_distance(c.pawn[mover], GOAL[mover], c.hblock, c.vblock).unwrap_or(81)
                as f32;
            let w = (-d).exp();
            pairs.push((idx, w));
            total += w;
        }
        for p in pairs.iter_mut() {
            p.1 /= total;
        }
        (pairs, 0.0)
    }

    fn test_cfg(n_sims: u32, move_cap: u32) -> GameConfig {
        let mut cfg = GameConfig::default();
        cfg.params.n_sims = n_sims;
        cfg.move_cap = move_cap;
        cfg.cap_scoring = CapScoring::GoalDistance;
        cfg.use_root_noise = true;
        cfg
    }

    /// Batched form of [`goal_biased`] for [`BatchEvaluator`] (maps the single-state
    /// dummy over the wave, in input order).
    fn goal_biased_batch(states: &[GameState]) -> Vec<(Vec<(usize, f32)>, f32)> {
        states.iter().map(goal_biased).collect()
    }

    // --- GATE: batched self-play at batch_l=1 == single-leaf self-play -------- //
    /// [`play_self_play_game_batched`] with [`BatchedConfig::sequential`] (`batch_l =
    /// 1`) must reproduce [`play_self_play_game`] byte-for-byte: identical result,
    /// ply count, and every sample's (state, policy, value, player). This pins the
    /// no-regression contract — the fast path only diverges when `batch_l > 1`
    /// (documented virtual-loss visit drift), never at the sequential-equivalent
    /// config the loop falls back to.
    #[test]
    fn batched_batch_l1_matches_single_leaf() {
        let cfg = test_cfg(48, 400);
        let mut rng_a = Rng::new(2026);
        let single = play_self_play_game(GameState::start(), &goal_biased, &cfg, &mut rng_a);

        let mut rng_b = Rng::new(2026);
        let batched = play_self_play_game_batched(
            GameState::start(),
            &(goal_biased_batch as fn(&[GameState]) -> _),
            &cfg,
            BatchedConfig::sequential(),
            &mut rng_b,
        );

        assert_eq!(single.plies, batched.plies, "ply count diverged");
        assert!(
            matches!(
                (single.result, batched.result),
                (GameResult::Win(a), GameResult::Win(b)) if a == b
            ) || matches!(
                (single.result, batched.result),
                (GameResult::CapGoalDistance { score_p0: a }, GameResult::CapGoalDistance { score_p0: b })
                    if a.to_bits() == b.to_bits()
            ) || matches!(
                (single.result, batched.result),
                (GameResult::CapDraw, GameResult::CapDraw)
            ),
            "result diverged: {:?} vs {:?}",
            single.result,
            batched.result
        );
        assert_eq!(single.samples.len(), batched.samples.len());
        for (i, (s, b)) in single.samples.iter().zip(batched.samples.iter()).enumerate() {
            assert!(s.state == b.state, "state mismatch at ply {i}");
            assert!(s.policy == b.policy, "policy mismatch at ply {i}");
            assert_eq!(s.value.to_bits(), b.value.to_bits(), "value mismatch at ply {i}");
            assert_eq!(s.player, b.player, "player mismatch at ply {i}");
        }
    }

    // --- planes-aware recording: record_planes=20 yields v20 samples --------- //
    /// End-to-end guard for the run-level plane threading (prod11): a game
    /// played with `record_planes = 20` records every sample at TENSOR_LEN20
    /// with the 16-plane prefix byte-identical to the 16p run of the same seed
    /// (encode20's prefix contract), and everything else (policy/value/player/
    /// plies) identical — the plane count changes ONLY the tensor width.
    #[test]
    fn record_planes_20_yields_v20_samples() {
        let mut cfg16 = test_cfg(24, 200);
        cfg16.record_planes = 16;
        let mut cfg20 = test_cfg(24, 200);
        cfg20.record_planes = 20;

        let mut rng_a = Rng::new(0x2020);
        let g16 = play_self_play_game(GameState::start(), &goal_biased, &cfg16, &mut rng_a);
        let mut rng_b = Rng::new(0x2020);
        let g20 = play_self_play_game(GameState::start(), &goal_biased, &cfg20, &mut rng_b);

        assert_eq!(g16.plies, g20.plies);
        assert_eq!(g16.samples.len(), g20.samples.len());
        assert!(!g20.samples.is_empty(), "vacuous: game recorded no samples");
        for (s16, s20) in g16.samples.iter().zip(&g20.samples) {
            assert_eq!(s16.state.len(), crate::TENSOR_LEN);
            assert_eq!(s20.state.len(), crate::TENSOR_LEN20);
            // encode20's planes 0..15 are byte-identical to encode16.
            assert!(s16
                .state
                .iter()
                .zip(s20.state.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(s16.policy == s20.policy);
            assert_eq!(s16.value.to_bits(), s20.value.to_bits());
            assert_eq!(s16.player, s20.player);
        }
    }

    // --- DONE-WHEN gate: a full game yields correctly-shaped, signed samples - //
    #[test]
    fn full_game_yields_correctly_signed_samples() {
        let cfg = test_cfg(24, 400);
        let mut rng = Rng::new(7);
        let g = play_self_play_game(GameState::start(), &goal_biased, &cfg, &mut rng);

        assert_eq!(g.samples.len() as u32, g.plies);
        assert!(!g.samples.is_empty());
        let w = match g.result {
            GameResult::Win(w) => w,
            other => panic!("goal-biased self-play should terminate in a win, got {other:?}"),
        };

        // Replay the SAME game deterministically (identical seed, identical
        // evaluator) to recover the searched GameState at each ply for the legal-
        // mask cross-check. The rng draw order (noise, then sample_action) mirrors
        // play_self_play_game exactly, so states[i] aligns with g.samples[i].
        let mut rng2 = Rng::new(7);
        let mut state = GameState::start();
        let mut states = Vec::new();
        let mut ply = 0u32;
        while !state.is_terminal() && ply < cfg.move_cap {
            let res = run_mcts_with_noise(
                state,
                &goal_biased,
                cfg.params.n_sims,
                cfg.params.c_puct,
                &cfg.params.root_noise,
                &mut rng2,
            );
            states.push(state);
            let tau = cfg.params.temperature.tau(ply);
            let a = res.sample_action(tau, &mut rng2);
            let mv = index_to_move(&state, a).unwrap();
            state.make_move(mv);
            ply += 1;
        }
        assert_eq!(states.len(), g.samples.len(), "replay must align with samples");

        let mut mask = [false; ACTION_COUNT];
        for (i, sample) in g.samples.iter().enumerate() {
            legal_mask_into(&states[i], &mut mask);

            // Policy is a proper distribution summing to ~1 over legal actions,
            // and is exactly 0.0 on every illegal action.
            let mut sum = 0.0f32;
            for a in 0..ACTION_COUNT {
                if mask[a] {
                    sum += sample.policy[a];
                } else {
                    assert_eq!(
                        sample.policy[a], 0.0,
                        "illegal action {a} must have policy 0.0 at ply {i}"
                    );
                }
            }
            assert!(
                (sum - 1.0).abs() < 1e-4,
                "policy at ply {i} sums to {sum}, not ~1.0"
            );

            // Player is valid and the value is correctly signed for the winner.
            assert!(sample.player == 0 || sample.player == 1);
            let expected = if sample.player == w { 1.0 } else { -1.0 };
            assert_eq!(sample.value, expected, "value sign wrong at ply {i}");
        }

        // The last searched position's mover IS the winner (it played the win).
        assert_eq!(g.samples.last().unwrap().player, w);
    }

    // --- wall-less race shortcut -------------------------------------------- //
    /// (a) `race_move` is None while ANY walls remain; (b) with both at 0 walls it
    /// picks the forward (distance-reducing) move; (c) with the opponent directly
    /// ahead it prefers the straight JUMP (2 rows of progress in one ply — the
    /// resulting-position distance metric handles jumps automatically); (d) a
    /// self-play game with `race_shortcut` on finishes with one-hot race samples.
    #[test]
    fn race_shortcut_wiring() {
        // (a) start position: walls remain -> no shortcut.
        assert!(race_move(&GameState::start()).is_none());

        // (b)+(c) construct a wall-less mid-race: P0 at (4,4), P1 directly ahead
        // at (5,4), P0 to move. The straight jump to (6,4) is the unique
        // distance-minimizing move (dist 2 vs 4 for any sidestep).
        let mut s = GameState::start();
        s.walls_left = [0, 0];
        s.pawn = [4 * 9 + 4, 5 * 9 + 4];
        let mv = race_move(&s).expect("wall-less position must race");
        let mut c = s;
        c.make_move(mv);
        assert_eq!(c.pawn[0], 6 * 9 + 4, "must jump over the opponent");

        // (d) full self-play game with the shortcut on: a wall-less start races
        // from ply 0 — every ply takes the shortcut (no search, no rng), the game
        // finishes with a winner and every sample is one-hot. (Fun fact this test
        // originally got wrong: greedy racing in the head-on e-file corridor GIFTS
        // the straight jump to the SECOND mover — P1 wins the symmetric race. The
        // documented greedy-vs-exact-race caveat, live.)
        let mut cfg = test_cfg(16, 400);
        cfg.race_shortcut = true;
        let mut zero_wall_start = GameState::start();
        zero_wall_start.walls_left = [0, 0];
        let mut rng = Rng::new(3);
        let g = play_self_play_game(zero_wall_start, &goal_biased, &cfg, &mut rng);
        match g.result {
            GameResult::Win(_) => {}
            other => panic!("race game must end in a win, got {other:?}"),
        }
        for (i, smp) in g.samples.iter().enumerate() {
            let mx = smp.policy.iter().cloned().fold(0.0f32, f32::max);
            let sum: f32 = smp.policy.iter().sum();
            assert_eq!(mx, 1.0, "ply {i}: race sample must be one-hot");
            assert_eq!(sum, 1.0, "ply {i}: race sample must be one-hot");
        }
    }

    // --- gumbel self-play ------------------------------------------------------ //
    /// A full batched self-play game with Gumbel roots must terminate, record a
    /// normalized policy per full move, and stay deterministic per seed.
    #[test]
    fn gumbel_selfplay_game_smoke() {
        let mut cfg = GameConfig::default();
        cfg.params.n_sims = 48;
        cfg.move_cap = 200;
        cfg.gumbel_m = 8;
        cfg.tree_reuse = true;
        let bcfg = BatchedConfig::new(4);
        let mut rng = Rng::new(21);
        let g = play_self_play_game_batched(GameState::start(), &goal_biased_batch, &cfg, bcfg, &mut rng);
        assert!(!g.samples.is_empty());
        for s in &g.samples {
            let sum: f32 = s.policy.iter().sum();
            assert!((sum - 1.0).abs() < 1e-3, "policy target must normalize ({sum})");
        }
        let mut rng2 = Rng::new(21);
        let g2 = play_self_play_game_batched(GameState::start(), &goal_biased_batch, &cfg, bcfg, &mut rng2);
        assert_eq!(g.plies, g2.plies, "gumbel self-play must be deterministic");
    }

    // --- completed-Q policy targets (QUORIDOR_GUMBEL_TARGETS) ---------------- //
    /// The pure env parse behind the gate: `"1"` = paper-default m=16, an
    /// explicit `m >= 2` passes through, everything else (unset/`0`/garbage)
    /// is OFF — the default-off contract in one table.
    #[test]
    fn gumbel_targets_env_parse() {
        assert_eq!(parse_gumbel_targets(None), 0, "unset = off");
        assert_eq!(parse_gumbel_targets(Some("0")), 0, "0 = off");
        assert_eq!(parse_gumbel_targets(Some("")), 0, "empty = off");
        assert_eq!(parse_gumbel_targets(Some("soup")), 0, "garbage = off");
        assert_eq!(parse_gumbel_targets(Some("-4")), 0, "negative = off");
        assert_eq!(parse_gumbel_targets(Some("1")), 16, "1 = armed, paper-default m");
        assert_eq!(parse_gumbel_targets(Some(" 1 ")), 16, "whitespace tolerated");
        assert_eq!(parse_gumbel_targets(Some("2")), 2);
        assert_eq!(parse_gumbel_targets(Some("8")), 8);
        assert_eq!(parse_gumbel_targets(Some("32")), 32);
        // And the default-off gate itself (env is never set under the test
        // runner): the production read must resolve to 0.
        GUMBEL_TARGETS_TEST_OVERRIDE.with(|c| assert_eq!(c.get(), None));
        assert_eq!(gumbel_targets_m(), 0, "test env must default off");
    }

    /// The ARMED path's TARGET is `run_gumbel_root`'s completed-Q improved
    /// policy: on a constructed position it must (a) be a normalized
    /// distribution covering EVERY legal action, and (b) differ from the
    /// visit-count distribution of the very same search — support alone
    /// separates them (completed-Q spans all legal actions; m-candidate
    /// halving visits at most m children).
    #[test]
    fn gumbel_target_policy_differs_from_visit_distribution() {
        let start = GameState::start();
        let mut rng = Rng::new(0x6B7);
        let (best, policy, _v, res) = crate::mcts::run_gumbel_root(
            start,
            &goal_biased_batch,
            64,
            crate::mcts::DEFAULT_C_PUCT,
            8,
            BatchedConfig::new(4),
            &mut rng,
            None,
        );
        // (a) normalized over ALL legal actions.
        let mut mask = [false; ACTION_COUNT];
        legal_mask_into(&start, &mut mask);
        let n_legal = mask.iter().filter(|&&m| m).count();
        assert_eq!(policy.len(), n_legal, "completed-Q must cover every legal action");
        assert!(policy.iter().all(|&(a, _)| mask[a]), "no illegal action in the target");
        assert!(policy.iter().any(|&(a, _)| a == best), "winner must be in the target");
        let sum: f32 = policy.iter().map(|&(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-4, "target must normalize, got {sum}");
        // (b) differs from the visit distribution of the same search: halving
        // restricted to 8 candidates gives POSITIVE visit mass to at most 8
        // root actions (the rest sit at exactly 0.0 in `res.policy()`), while
        // the completed-Q softmax puts STRICTLY POSITIVE mass on every legal
        // action — the two can never be the same distribution here.
        assert!(
            policy.iter().all(|&(_, p)| p > 0.0),
            "completed-Q softmax must be strictly positive on every legal action"
        );
        let visits = res.policy();
        let visit_support = visits.iter().filter(|&&(_, p)| p > 0.0).count();
        assert!(
            visit_support <= 8 && policy.len() > visit_support,
            "completed-Q positive support ({}) must exceed the visit positive support ({})",
            policy.len(),
            visit_support
        );
    }

    /// End-to-end ARMED loop (via the per-thread test override — the env
    /// OnceLock stays untouched for sibling tests): a full batched self-play
    /// game under `QUORIDOR_GUMBEL_TARGETS` semantics must terminate, record
    /// a normalized policy for every sample, be deterministic per seed, stamp
    /// `policy_target = "completed_q"`, and record a DIFFERENT start-position
    /// target than the default-off game of the same seed (visits vs
    /// completed-Q at the shared root).
    #[test]
    fn gumbel_targets_armed_selfplay_records_completed_q() {
        let mut cfg = GameConfig::default();
        cfg.params.n_sims = 48;
        cfg.move_cap = 200;
        cfg.tree_reuse = true;
        let bcfg = BatchedConfig::new(4);

        GUMBEL_TARGETS_TEST_OVERRIDE.with(|c| c.set(Some(8)));
        assert_eq!(gumbel_targets_m(), 8, "override must arm the gate");
        assert_eq!(
            cfg.label_convention().policy_target,
            "completed_q",
            "armed stamp must say completed_q"
        );
        let mut rng = Rng::new(33);
        let armed =
            play_self_play_game_batched(GameState::start(), &goal_biased_batch, &cfg, bcfg, &mut rng);
        assert!(!armed.samples.is_empty());
        for (i, s) in armed.samples.iter().enumerate() {
            let sum: f32 = s.policy.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-3,
                "armed policy target at sample {i} must normalize ({sum})"
            );
        }
        let mut rng2 = Rng::new(33);
        let armed2 =
            play_self_play_game_batched(GameState::start(), &goal_biased_batch, &cfg, bcfg, &mut rng2);
        assert_eq!(armed.plies, armed2.plies, "armed self-play must be deterministic");
        assert!(
            armed.samples[0].policy == armed2.samples[0].policy,
            "armed self-play must be deterministic (start target)"
        );

        // Disarm (back to production default for this thread) and replay the
        // same seed: the start-position target must differ (completed-Q vs
        // visit distribution over the same root).
        GUMBEL_TARGETS_TEST_OVERRIDE.with(|c| c.set(None));
        assert_eq!(gumbel_targets_m(), 0, "override cleared = default off");
        assert_eq!(cfg.label_convention().policy_target, "visits");
        // gumbel_m config (the full Gumbel regime) also stamps completed_q.
        let mut gm_cfg = GameConfig::default();
        gm_cfg.gumbel_m = 8;
        assert_eq!(gm_cfg.label_convention().policy_target, "completed_q");
        let mut rng3 = Rng::new(33);
        let off =
            play_self_play_game_batched(GameState::start(), &goal_biased_batch, &cfg, bcfg, &mut rng3);
        assert!(
            armed.samples[0].policy != off.samples[0].policy,
            "armed start-position target must differ from the visit distribution"
        );
    }

    // --- MCGS self-play driver gate (QUORIDOR_MCGS_DRIVER) ------------------- //
    /// Default-off contract + stamp provenance: under the test runner the env
    /// is never set, so the gate must read OFF and the stamp must say
    /// `"tree"`; arming the per-thread override flips the stamp to `"mcgs"`
    /// and clearing it restores the default — the same arm/disarm shape as
    /// the completed-Q gate test above. (The actual armed DISPATCH is proven
    /// byte-exact in `parallel::tests::parallel_selfplay_mcgs_driver_dispatch`,
    /// next to the seam.)
    #[test]
    fn mcgs_driver_gate_defaults_off_and_stamps() {
        MCGS_DRIVER_TEST_OVERRIDE.with(|c| assert_eq!(c.get(), None));
        assert!(!mcgs_driver_armed(), "test env must default off");
        let cfg = GameConfig::default();
        assert_eq!(cfg.label_convention().search_driver, "tree", "default stamp must say tree");
        MCGS_DRIVER_TEST_OVERRIDE.with(|c| c.set(Some(true)));
        assert!(mcgs_driver_armed(), "override must arm the gate");
        assert_eq!(cfg.label_convention().search_driver, "mcgs", "armed stamp must say mcgs");
        MCGS_DRIVER_TEST_OVERRIDE.with(|c| c.set(None));
        assert!(!mcgs_driver_armed(), "override cleared = default off");
        assert_eq!(cfg.label_convention().search_driver, "tree");
    }

    // --- playout-cap randomization ------------------------------------------ //
    /// (a) default (prob 1.0 / cheap 0) records EVERY move — legacy dense path;
    /// (b) with the feature on, samples are SPARSE (fewer samples than plies)
    /// but every recorded value still uses the REAL plies-to-end discount:
    /// the LAST recorded sample of a decisive game must carry the exponent of
    /// its true distance to the end, not its index.
    #[test]
    fn playout_cap_randomization() {
        // (a) legacy: dense samples.
        let mut cfg = GameConfig::default();
        cfg.params.n_sims = 24;
        cfg.move_cap = 200;
        cfg.use_root_noise = false;
        let mut rng = Rng::new(11);
        let dense = play_self_play_game(GameState::start(), &goal_biased, &cfg, &mut rng);
        assert_eq!(dense.samples.len() as u32, dense.plies);

        // (b) capped: sparse samples, ply-aware discounts.
        cfg.full_search_prob = 0.25;
        cfg.cheap_sims = 8;
        cfg.value_discount = 0.9;
        let mut rng = Rng::new(11);
        let sparse = play_self_play_game(GameState::start(), &goal_biased, &cfg, &mut rng);
        assert!(
            (sparse.samples.len() as u32) < sparse.plies,
            "cheap moves must not record samples ({} vs {} plies)",
            sparse.samples.len(),
            sparse.plies
        );
        assert!(!sparse.samples.is_empty(), "some full searches must occur");
        if let GameResult::Win(w) = sparse.result {
            // Every |value| must be a legal gamma power of a distance WITHIN the
            // game (exponent <= plies-1), and signs must match the winner.
            for s in &sparse.samples {
                let mag = s.value.abs();
                let k = (mag.ln() / 0.9f32.ln()).round() as i64;
                assert!(
                    (0..sparse.plies as i64).contains(&k),
                    "discount exponent {k} out of range for {} plies",
                    sparse.plies
                );
                let expect = 0.9f32.powi(k as i32);
                assert!((mag - expect).abs() < 1e-5, "value {mag} not a gamma power");
                assert_eq!(s.value > 0.0, s.player == w);
            }
        } else {
            panic!("goal-biased game should be decisive");
        }
    }

    // --- mate-in-1 detection ------------------------------------------------ //
    /// (a) start position: no instant win; (b) pawn one step from goal: the
    /// goal-reaching step is returned; (c) JUMP win: two rows out with the
    /// opponent directly ahead, the straight jump lands on the goal row and must
    /// be found; (d) the winning move actually terminates the game.
    #[test]
    fn instant_win_detection() {
        assert!(instant_win_move(&GameState::start()).is_none());

        // (b) P0 at (7,4): one step from row 8.
        let mut s = GameState::start();
        s.pawn = [7 * 9 + 4, 0 * 9 + 0];
        s.side = 0;
        let mv = instant_win_move(&s).expect("win in 1 must be found");
        let mut c = s;
        c.make_move(mv);
        assert!(c.pawn[0] >= 72 && c.is_terminal(), "must land on goal and end the game");

        // (c) P0 at (6,4), P1 directly ahead at (7,4): straight jump to (8,4).
        let mut j = GameState::start();
        j.pawn = [6 * 9 + 4, 7 * 9 + 4];
        j.side = 0;
        let mv = instant_win_move(&j).expect("jump win must be found");
        let mut cj = j;
        cj.make_move(mv);
        assert_eq!(cj.pawn[0], 8 * 9 + 4, "the jump must land on the goal row");
        assert!(cj.is_terminal());
    }

    // --- forced-mate proof search vs 1-2 opponent walls ---------------------- //
    /// (a) POSITIVE: we're 2 steps from goal, opponent holds 1 wall but their
    /// pawn is 8+ steps out — no single wall can delay us enough; the proof must
    /// find a forced win. (b) NEGATIVE: same geometry but the opponent is ALSO
    /// 2 steps from goal and moves right after us — a wall + race beats us, so
    /// no win may be claimed. (c) gates: opp 0 walls (race_solve's domain) and
    /// opp 3+ walls return None immediately. (d) the returned first move must be
    /// legal in the REAL position (wall reserve untouched).
    #[test]
    fn forced_win_proof() {
        // (a) P0 at (6,4) (d=2), P1 at (1,0) with d=1... make P1 FAR: (7,0) has
        // d=7 to row 0. P1 holds 1 wall.
        let mut s = GameState::start();
        s.pawn = [6 * 9 + 4, 7 * 9 + 0];
        s.walls_left = [5, 1];
        s.side = 0;
        let mv = forced_win_move(&s).expect("2-from-goal vs 1 wall + slow pawn = forced");
        // The move must be legal in the real position.
        let mut buf = MoveBuf::new();
        generate_all_moves(&s, &mut buf);
        assert!(buf.as_slice().contains(&mv), "proof move must be legal");

        // (b) NEGATIVE: opponent ONE step from goal (d=1, moves right after us)
        // — we need 2 moves, they need 1: they win the race outright, nothing
        // to prove. (First attempt at this case used d=2 for the opponent and
        // the PROVER correctly out-analyzed the test author: moving second,
        // their wall lands after we reach row 7, where any single wall adds
        // only +1 — a genuine forced win by one tempo.)
        let mut t = GameState::start();
        t.pawn = [6 * 9 + 4, 1 * 9 + 4];
        t.walls_left = [5, 1];
        t.side = 0;
        assert!(forced_win_move(&t).is_none(), "opponent winning the race != forced win for us");

        // (c) gates.
        let mut g0 = s;
        g0.walls_left = [5, 0];
        assert!(forced_win_move(&g0).is_none(), "opp 0 walls is race_solve's domain");
        let mut g3 = s;
        g3.walls_left = [5, 3];
        assert!(forced_win_move(&g3).is_none(), "opp 3+ walls: not attempted");
    }

    // --- exact race solver + asymmetric shortcut policy --------------------- //
    /// (a) opponent holding walls -> no solve; (b) opponent wall-less + we're a
    /// tempo ahead -> proven WIN + policy fires even though WE hold walls; (c)
    /// opponent wall-less + we're hopelessly behind -> not-winning + policy does
    /// NOT fire (search must get the chance to use our walls); (d) both wall-less
    /// head-on e-file race (the position greedy MISPLAYS): rolling out solver
    /// moves for BOTH sides must produce exactly the solver's verdict for the
    /// first mover — self-consistency of the exact solve.
    #[test]
    fn race_solver_and_policy() {
        // (a) start position: opponent has walls.
        assert!(race_solve(&GameState::start()).is_none());
        assert!(race_policy_move(&GameState::start()).is_none());

        // (b) P0 to move at (7,4) (1 step from goal), P1 at (4,0) far away; P0
        // holds walls, P1 has none -> proven win, policy fires.
        let mut s = GameState::start();
        s.walls_left = [3, 0];
        s.pawn = [7 * 9 + 4, 4 * 9 + 0];
        s.side = 0;
        let (mv, win) = race_solve(&s).expect("opp wall-less -> solvable");
        assert!(win, "one step from goal must be a proven win");
        let mut c = s;
        c.make_move(mv);
        assert!(c.pawn[0] >= 72, "the winning move must finish the race");
        assert!(race_policy_move(&s).is_some(), "proven win -> shortcut fires");

        // (c) roles flipped: P0 to move but hopelessly behind (P1 one step from
        // its goal, P0 nine steps) while P0 holds walls -> NOT winning; the
        // policy must NOT fire (P0's walls could still save it in the real game).
        let mut t = GameState::start();
        t.walls_left = [3, 0];
        t.pawn = [0 * 9 + 4, 1 * 9 + 4]; // P1 at row 1, one step from row 0
        t.side = 0;
        let (_, win_t) = race_solve(&t).expect("solvable");
        assert!(!win_t, "hopelessly behind cannot be a proven win");
        assert!(race_policy_move(&t).is_none(), "not-winning + walls in hand -> search");

        // (d) both wall-less, symmetric head-on start: solver vs solver rollout
        // must land exactly on the solver's verdict for P0.
        let mut r = GameState::start();
        r.walls_left = [0, 0];
        let (_, p0_wins) = race_solve(&r).expect("both wall-less -> solvable");
        let mut cur = r;
        let mut guard = 0;
        while !cur.is_terminal() && guard < 200 {
            let (m, _) = race_solve(&cur).expect("solvable at every race ply");
            cur.make_move(m);
            guard += 1;
        }
        assert!(cur.is_terminal(), "solver rollout must terminate");
        let w = if cur.pawn[0] >= 72 { 0u8 } else { 1u8 };
        assert_eq!(
            w == 0,
            p0_wins,
            "rollout winner must match the exact solve verdict (guard={guard})"
        );
    }

    // --- racer cutoff (item E / solve_proofs M14) --------------------------- //
    /// The **boundary counterexamples**, hard-coded so they survive without the
    /// exported vector files: positions with `d_mover == d_opp` where the mover
    /// is a genuine LOSS. If anyone ever "simplifies" `dm + 1 <= dop` to
    /// `dm <= dop`, [`racer_cutoff`] would claim a PROVEN WIN in every one of
    /// them. `tests/race_vectors.rs` proves there are exactly 36 such positions
    /// on the empty 9×9 board; these are three of them.
    #[test]
    fn racer_cutoff_boundary_counterexamples() {
        // (row, col) in the engine frame; P0 races to row 8, P1 to row 0.
        let cases: [(u8, u8, u8); 3] = [
            // The WALL-FREE START POSITION with empty hands: d0 = d1 = 8, P0 to
            // move — and P0 LOSES. This is the published 9×9 k=0 permissive
            // result (P1 win); the head-on e-file corridor hands the second
            // mover the free straight jump.
            (4, 76, 0),
            // (row 3, col 0) vs (row 5, col 0), both distance 5, P0 to move:
            // exact DTM 10 LOSS.
            (3 * 9, 5 * 9, 0),
            // The 180°-rotated twin, P1 to move: (row 3, col 8) / (row 5, col 8).
            (3 * 9 + 8, 5 * 9 + 8, 1),
        ];
        for (p0, p1, side) in cases {
            let mut s = GameState::start();
            s.walls_left = [0, 0];
            s.pawn = [p0, p1];
            s.side = side;
            let me = side as usize;
            let dm = goal_distance(s.pawn[me], GOAL[me], s.hblock, s.vblock).unwrap();
            let dop = goal_distance(s.pawn[1 - me], GOAL[1 - me], s.hblock, s.vblock).unwrap();
            assert_eq!(dm, dop, "test vector must sit exactly ON the boundary");

            // The exact retrograde solve is the ground truth: NOT a win.
            let (_, win) = race_solve(&s).expect("hands empty => solvable");
            assert!(
                !win,
                "p0={p0} p1={p1} side={side}: the exact solve calls this a non-win, \
                 so the relaxed `d_mover <= d_opp` racer rule would be UNSOUND here"
            );
            // Therefore the cutoff must refuse.
            assert_eq!(
                racer_cutoff(&s),
                None,
                "racer_cutoff must NOT fire at d_mover == d_opp (the `+ 1` in \
                 `dm + 1 <= dop` is load-bearing: 10/21/36 real losses at N=5/7/9)"
            );
        }
    }

    /// Domain + polarity: refuses with any wall in hand (either hand), refuses
    /// when behind, fires one step inside the band, and never returns
    /// `Some(false)`.
    #[test]
    fn racer_cutoff_domain_and_polarity() {
        let mut s = GameState::start();
        s.pawn = [3 * 9, 5 * 9]; // d0 = 5, d1 = 5
        s.side = 0;

        // Walls in hand: out of the certified domain, whatever the distances.
        s.walls_left = [10, 10];
        assert_eq!(racer_cutoff(&s), None);
        s.pawn = [7 * 9, 7 * 9 + 4]; // d0 = 1, d1 = 7 — a huge lead
        assert_eq!(racer_cutoff(&s), None, "our own walls still leave the domain");
        s.walls_left = [1, 0];
        assert_eq!(racer_cutoff(&s), None, "one wall in OUR hand is still out of domain");
        s.walls_left = [0, 1];
        assert_eq!(racer_cutoff(&s), None, "a wall in the OPPONENT's hand is out of domain");

        // Hands empty and a strict 1-tempo lead: fires, and it is really a win.
        s.walls_left = [0, 0];
        assert_eq!(racer_cutoff(&s), Some(true));
        assert!(race_solve(&s).unwrap().1, "the exact solve must agree");

        // Behind or level: no verdict (never `Some(false)`).
        s.pawn = [0 * 9 + 4, 7 * 9 + 4]; // d0 = 8, d1 = 1
        assert_eq!(racer_cutoff(&s), None);
        s.pawn = [3 * 9, 5 * 9]; // level
        assert_eq!(racer_cutoff(&s), None);

        // A wall ON the board leaves the certified domain (see the walled
        // counterexample below), even though the raw band still fires.
        let mut w = GameState::start();
        w.walls_left = [0, 0];
        w.pawn = [6 * 9 + 4, 2 * 9 + 4]; // d0 = 2, d1 = 2 before the wall
        w.side = 0;
        assert!(!racer_band(&w), "level before the wall");
        w.setup_wall(crate::slot(1, 3) as usize, true); // H wall under P1: lengthens d1
        let d1 = goal_distance(w.pawn[1], GOAL[1], w.hblock, w.vblock).unwrap();
        assert!(d1 >= 3, "the wall must actually lengthen P1's route (got {d1})");
        assert!(racer_band(&w), "the raw band fires with walls on the board");
        assert_eq!(racer_cutoff(&w), None, "...but the CUTOFF refuses: walls on board");
    }

    /// The **walled counterexample**: the M14 inequality is a FALSE PROOF once
    /// walls are on a 9×9 board, which is why [`racer_cutoff`] carries the
    /// empty-board gate. Position found by the exact-vector census
    /// (`tests/race_vectors.rs::racer_cutoff_domain_census`, board 30 of the
    /// seed-20260811 set): 12 placed walls, both hands empty, P0 to move with a
    /// strict 1-tempo lead (`d = 5` vs `6`) — and P0 **loses in 12 plies**.
    ///
    /// Mechanism: P0's south and west edges are walled, so its only route runs
    /// north through the square P1 occupies; the permissive jump lands *past*
    /// the doorway at (4,7) instead of through it, and P1 simply steps back in.
    /// A shortest-path count cannot see a goalkeeper.
    #[test]
    fn racer_band_is_a_false_proof_with_walls_on_board() {
        let mut s = GameState::start();
        s.walls_left = [0, 0];
        for sl in [0usize, 6, 29, 43, 55] {
            s.setup_wall(sl, true);
        }
        for sl in [13usize, 16, 20, 25, 53, 54, 58] {
            s.setup_wall(sl, false);
        }
        s.pawn = [6 * 9 + 7, 5 * 9 + 7];
        s.side = 0;

        let dm = goal_distance(s.pawn[0], GOAL[0], s.hblock, s.vblock).unwrap();
        let dop = goal_distance(s.pawn[1], GOAL[1], s.hblock, s.vblock).unwrap();
        assert_eq!((dm, dop), (5, 6), "the counterexample must keep its 1-tempo lead");

        // The raw band claims a win here...
        assert!(racer_band(&s), "this is exactly the M14 band");
        // ...and the exact solver says the mover does NOT win.
        let (_, win) = race_solve(&s).expect("hands empty => solvable");
        assert!(
            !win,
            "the exact retrograde solve must refute the band here — if this ever \
             passes, re-run runs/engine_sprint/export_race_vectors.py, something moved"
        );
        // Therefore the cutoff must refuse: the empty-board gate is not optional.
        assert_eq!(
            racer_cutoff(&s),
            None,
            "racer_cutoff must NOT fire with walls on the board — the M14 certificate \
             covers 9x9 k=0 only, and the bare band is a false proof 41 times in \
             1,093,865 firings across 242 exact 9x9 boards"
        );
    }

    // --- tree reuse: full game smoke (both paths) --------------------------- //
    /// With `tree_reuse = true` a full self-play game must still terminate with
    /// valid, normalized policy targets (inherited visits are part of the visit
    /// distribution — Lc0 semantics) on BOTH the batched and single-leaf paths,
    /// and be deterministic for a fixed seed.
    #[test]
    fn tree_reuse_game_smoke() {
        let mut cfg = test_cfg(24, 400);
        cfg.tree_reuse = true;

        let mut rng = Rng::new(11);
        let g = play_self_play_game_batched(
            GameState::start(),
            &(goal_biased_batch as fn(&[GameState]) -> _),
            &cfg,
            BatchedConfig::new(4),
            &mut rng,
        );
        assert!(matches!(g.result, GameResult::Win(_)), "goal-biased game must finish");
        assert_eq!(g.samples.len() as u32, g.plies);
        for (i, s) in g.samples.iter().enumerate() {
            let sum: f32 = s.policy.iter().sum();
            assert!((sum - 1.0).abs() < 1e-4, "ply {i}: policy sums to {sum}");
        }

        // Single-leaf path (routes through the batched-sequential bridge).
        let mut rng_a = Rng::new(13);
        let a = play_self_play_game(GameState::start(), &goal_biased, &cfg, &mut rng_a);
        let mut rng_b = Rng::new(13);
        let b = play_self_play_game(GameState::start(), &goal_biased, &cfg, &mut rng_b);
        assert!(matches!(a.result, GameResult::Win(_)));
        assert_eq!(a.plies, b.plies, "reuse must be deterministic for a fixed seed");
        for (x, y) in a.samples.iter().zip(b.samples.iter()) {
            assert!(x.state == y.state && x.policy == y.policy);
        }
    }

    // --- resignation wiring ------------------------------------------------ //
    /// A hopeless-value evaluator (every leaf −0.99 for the side to move) must
    /// trigger an immediate ply-1 resignation when enabled with
    /// `playout_fraction = 0` (holdout never disables), scoring the game a Win
    /// for the NON-moving side with correctly signed samples. With
    /// `playout_fraction = 1` (holdout always disables) the same config never
    /// resigns. And the default `enabled = false` config must stay byte-identical
    /// to pre-wiring behavior (no extra rng draws — pinned by the existing
    /// determinism gates, sanity-checked here via identical outcomes).
    #[test]
    fn resignation_wiring() {
        // Uniform priors, value +0.99 in the LEAF's own side-to-move frame: every
        // child position reports its mover (the root mover's OPPONENT) as winning,
        // so the negamax backup makes the ROOT mover look lost (root value ~ -0.99
        // in the side-to-move frame) — below the -0.90 resign threshold. (A naive
        // -0.99 leaf value would flip to +0.99 at the root and never resign.)
        let hopeless = |s: &GameState| {
            let mut buf = MoveBuf::new();
            generate_all_moves(s, &mut buf);
            let n = buf.as_slice().len() as f32;
            let pairs: Vec<(usize, f32)> =
                buf.as_slice().iter().map(|&mv| (move_to_index(s, mv), 1.0 / n)).collect();
            (pairs, 0.99f32)
        };

        let mut cfg = test_cfg(16, 400);
        cfg.params.resign.enabled = true;
        cfg.params.resign.threshold = -0.90;
        cfg.params.resign.playout_fraction = 0.0; // never hold out => resign allowed

        let mut rng = Rng::new(42);
        let g = play_self_play_game(GameState::start(), &hopeless, &cfg, &mut rng);
        // P0 moves first, believes it is lost, resigns at once => P1 wins at ply 1.
        assert_eq!(g.plies, 1, "hopeless mover must resign immediately");
        assert_eq!(g.samples.len(), 1);
        match g.result {
            GameResult::Win(w) => assert_eq!(w, 1, "the NON-moving side wins on resignation"),
            other => panic!("resignation must score a Win, got {other:?}"),
        }
        assert_eq!(g.samples[0].player, 0);
        assert_eq!(g.samples[0].value, -1.0, "resigner's sample is a loss");

        // Holdout fraction 1.0: resignation disabled for every game => runs to the
        // (goal-biased-less) cap or terminal, NOT a ply-1 resignation.
        cfg.params.resign.playout_fraction = 1.0;
        cfg.move_cap = 8;
        let mut rng2 = Rng::new(42);
        let g2 = play_self_play_game(GameState::start(), &hopeless, &cfg, &mut rng2);
        assert!(g2.plies > 1, "holdout game must not resign at ply 1");

        // enabled = false must match pre-wiring behavior exactly (same seed).
        let mut base_cfg = test_cfg(16, 8);
        base_cfg.params.resign.enabled = false;
        let mut ra = Rng::new(7);
        let a = play_self_play_game(GameState::start(), &goal_biased, &base_cfg, &mut ra);
        let mut rb = Rng::new(7);
        let b = play_self_play_game(GameState::start(), &goal_biased, &base_cfg, &mut rb);
        assert_eq!(a.plies, b.plies);
        for (x, y) in a.samples.iter().zip(b.samples.iter()) {
            assert!(x.state == y.state && x.policy == y.policy);
        }
    }

    // --- move cap forces cap scoring -------------------------------------- //
    #[test]
    fn move_cap_forces_cap_scoring() {
        let cfg = test_cfg(16, 2);
        let mut rng = Rng::new(11);
        let g = play_self_play_game(GameState::start(), &goal_biased, &cfg, &mut rng);
        match g.result {
            GameResult::CapGoalDistance { score_p0 } => {
                assert!((-1.0..=1.0).contains(&score_p0), "score {score_p0} out of range");
            }
            other => panic!("a 2-ply cap must score CapGoalDistance, got {other:?}"),
        }
        assert_eq!(g.samples.len(), 2);
        for s in &g.samples {
            assert!((-1.0..=1.0).contains(&s.value));
        }
    }

    // --- serialization round-trips bit-exactly ---------------------------- //
    #[test]
    fn serialization_round_trip() {
        let cfg = test_cfg(16, 8);
        let mut rng = Rng::new(99);
        let g = play_self_play_game(GameState::start(), &goal_biased, &cfg, &mut rng);

        // Flatten the single game into (samples, metas).
        let mut samples: Vec<Sample> = Vec::new();
        let mut metas: Vec<GameMeta> = Vec::new();
        metas.push(GameMeta {
            start_index: 0,
            n_moves: g.samples.len(),
            result: g.result,
        });
        samples.extend_from_slice(&g.samples);

        let dir = std::env::temp_dir().join(format!("quoridor_selfplay_rt_{}", std::process::id()));
        let prefix = "rt";
        let n = write_samples(&dir, prefix, &samples, &metas).expect("write_samples");
        assert_eq!(n, samples.len());

        let back = read_samples(&dir, prefix).expect("read_samples");
        assert_eq!(back.len(), samples.len());
        for (o, b) in samples.iter().zip(back.iter()) {
            assert!(o.state == b.state, "state mismatch after round-trip");
            assert!(o.policy == b.policy, "policy mismatch after round-trip");
            assert_eq!(o.value.to_bits(), b.value.to_bits(), "value mismatch");
            assert_eq!(o.player, b.player, "player mismatch");
        }

        // Clean up the temp artifacts.
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- opening-pair eval helpers: apply_opening_line + opening_starts ---- //
    #[test]
    fn apply_opening_line_and_opening_starts() {
        let line: Vec<String> =
            ["e2", "e8", "e3", "e3h"].iter().map(|s| s.to_string()).collect();
        let mut s = GameState::start();
        assert_eq!(apply_opening_line(&mut s, &line), 4, "full clean line applies fully");
        assert_eq!(s.pawn[0], 2 * 9 + 4, "P0 walked e2, e3");
        assert_eq!(s.pawn[1], 7 * 9 + 4, "P1 walked e8");
        assert_eq!(s.walls_left, [crate::START_WALLS, crate::START_WALLS - 1]);
        assert_eq!(s.side, 0, "4 plies applied => P0 to move");

        // A foreign/garbage token stops the replay at the mismatch (prefix kept).
        let mut s2 = GameState::start();
        let bad: Vec<String> = ["e2", "zz9", "e8"].iter().map(|s| s.to_string()).collect();
        assert_eq!(apply_opening_line(&mut s2, &bad), 1, "stop at first bad token");

        // opening_starts: keeps only fully-replayed distinct lines. The book has
        // a clean 2-ply line, its exact duplicate (dropped — logical-position
        // dedup), a clean 4-ply line (kept), and a garbage line (dropped —
        // partial application).
        let book: OpeningBook = std::sync::Arc::new(vec![
            (vec!["e2".into(), "e8".into()], 1.0),
            (vec!["e2".into(), "e8".into()], 2.0),
            (vec!["e2".into(), "e8".into(), "e3".into(), "e7".into()], 3.0),
            (vec!["e8".into(), "nope".into()], 4.0), // e8 illegal for P0 => 0 plies
        ]);
        let starts = opening_starts(&book);
        assert_eq!(starts.len(), 2, "dedup + full-replay filter");
        assert!(starts.iter().all(|s| !s.is_terminal()));
        assert!(starts.iter().all(|s| s.side == 0), "even-ply openings leave P0 to move");
    }

    // --- human-book gate stratum (gen4 phase 1) ---------------------------- //

    /// CLOSURE: the stratum is env-gated and DEFAULT OFF — with no
    /// `QUORIDOR_GATE_HUMAN_BOOK` the spec is `None` and the orchestrator's
    /// rung block is never entered, so the gate is byte-identical to the
    /// pre-stratum gate. Parsing: floor/top defaults, overrides, junk values.
    #[test]
    fn human_gate_spec_default_off_and_parsing() {
        // Default off: no env at all.
        assert_eq!(HumanGateSpec::from_lookup(|_| None), None);
        // An empty/whitespace book path is still OFF (not an armed empty rung).
        assert_eq!(
            HumanGateSpec::from_lookup(|k| (k == "QUORIDOR_GATE_HUMAN_BOOK")
                .then(|| "  ".to_string())),
            None
        );
        // Book alone arms with the documented defaults.
        let spec = HumanGateSpec::from_lookup(|k| {
            (k == "QUORIDOR_GATE_HUMAN_BOOK").then(|| "book.jsonl".to_string())
        })
        .expect("armed");
        assert_eq!(spec.book_path, "book.jsonl");
        assert_eq!(spec.floor, 0.45);
        assert_eq!(spec.top_n, 20);
        // Explicit overrides.
        let spec = HumanGateSpec::from_lookup(|k| match k {
            "QUORIDOR_GATE_HUMAN_BOOK" => Some("b.jsonl".to_string()),
            "QUORIDOR_GATE_HUMAN_FLOOR" => Some("0.55".to_string()),
            "QUORIDOR_GATE_HUMAN_TOP" => Some("5".to_string()),
            _ => None,
        })
        .expect("armed");
        assert_eq!((spec.floor, spec.top_n), (0.55, 5));
        // Junk floor/top fall back to the defaults instead of arming nonsense.
        let spec = HumanGateSpec::from_lookup(|k| match k {
            "QUORIDOR_GATE_HUMAN_BOOK" => Some("b.jsonl".to_string()),
            "QUORIDOR_GATE_HUMAN_FLOOR" => Some("1.7".to_string()), // out of [0,1]
            "QUORIDOR_GATE_HUMAN_TOP" => Some("zero".to_string()),
            _ => None,
        })
        .expect("armed");
        assert_eq!((spec.floor, spec.top_n), (0.45, 20));
    }

    /// Stratum start-set construction from a FIXTURE book on disk: top-N by
    /// raw count, junk lines dropped, duplicate positions merged with counts
    /// SUMMED (no human mass lost to the dedup), and the raw-count parser
    /// (`load_opening_book_lines`) agrees with the sqrt-cumulative self-play
    /// loader on line content.
    #[test]
    fn human_gate_starts_top_n_counts_and_dedup() {
        let dir = std::env::temp_dir()
            .join(format!("quoridor_hbook_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("human_fixture.jsonl");
        let book = concat!(
            "{\"moves\": [\"e2\", \"e8\", \"e3\", \"e7\", \"e4\", \"e6\"], \"count\": 18807}\n",
            "{\"moves\": [\"e2\", \"e8\", \"e3\", \"e7\"], \"count\": 300}\n",
            "{\"moves\": [\"e2\", \"e8\", \"e3\", \"e7\"], \"count\": 200}\n", // dup: counts sum
            "{\"moves\": [\"e8\", \"nope\"], \"count\": 9999}\n",   // junk: 0 plies apply
            "{\"moves\": [\"e2\", \"e8\"], \"count\": 50}\n",
            "{\"moves\": [\"e2\", \"e8\", \"d3h\"], \"count\": 7}\n", // outside top-4 by count
        );
        std::fs::write(&path, book).expect("write fixture");

        let lines = load_opening_book_lines(path.to_str().unwrap()).expect("load");
        assert_eq!(lines.len(), 6);
        assert_eq!(lines[0].1, 18807.0);

        // top_n = 4 by count: mainline(18807), junk(9999), dup pair(300+200).
        // The junk line drops at replay; the dup pair merges; e2e8(50) is IN
        // the top-4 window (ranks: 18807, 9999, 300, 200 — 50 is 5th).
        let starts = human_gate_starts(&lines, 4);
        assert_eq!(starts.len(), 2, "junk dropped, dup merged");
        assert_eq!(starts[0].1, 18807.0, "mainline count preserved");
        assert_eq!(starts[1].1, 500.0, "transposition counts SUMMED (300+200)");
        assert!(starts.iter().all(|(s, _)| !s.is_terminal()));

        // Widening to the whole book pulls the remaining clean lines in.
        let all = human_gate_starts(&lines, 100);
        assert_eq!(all.len(), 4, "mainline, merged dup, e2e8, d3h line");

        // Same parse feeds the self-play loader (sqrt-count cumulative).
        let sp = load_opening_book(path.to_str().unwrap()).expect("load sp");
        assert_eq!(sp.len(), 6, "self-play loader sees the same lines");
        let expected_cum: f32 = lines.iter().map(|(_, c)| c.sqrt()).sum();
        assert!((sp.last().unwrap().1 - expected_cum).abs() < 1e-3);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Count-weighted scoring must match the external cert's arithmetic
    /// (ka/ladder.py: per GAME, wsum += count * result, wtot += count) and an
    /// empty/zero-weight rung must be `None`, never a healthy-looking 0.5.
    #[test]
    fn count_weighted_score_matches_ladder_arithmetic() {
        // Mainline swept (2/2), line 2 split (1/2), line 3 lost (0/2).
        let pairs = [(18807.0, 2.0), (514.0, 1.0), (499.0, 0.0)];
        let want = (18807.0 * 1.0 + 514.0 * 0.5 + 499.0 * 0.0) / (18807.0 + 514.0 + 499.0);
        let got = count_weighted_score(&pairs).expect("weighted");
        assert!((got - want).abs() < 1e-12, "got {got}, want {want}");
        // Sweep => 1.0 exactly; wipeout => 0.0 exactly.
        assert_eq!(count_weighted_score(&[(10.0, 2.0)]), Some(1.0));
        assert_eq!(count_weighted_score(&[(10.0, 0.0)]), Some(0.0));
        // Empty / zero-weight rungs carry NO data.
        assert_eq!(count_weighted_score(&[]), None);
        assert_eq!(count_weighted_score(&[(0.0, 2.0)]), None);
    }

    /// Veto verdict: empty rung = HARD veto; below floor vetoes; at/above
    /// floor passes. The floor comparison is strict `<` so a score exactly AT
    /// the floor stands (mirrors the pool rung's `>= 0.45` semantics).
    #[test]
    fn human_rung_verdict_floors_and_empty_rung() {
        assert!(human_rung_verdict(None, 40, 0.45).expect("empty").contains("hard veto"));
        assert!(human_rung_verdict(Some(0.9), 0, 0.45).expect("0 games").contains("hard veto"));
        let why = human_rung_verdict(Some(0.44), 40, 0.45).expect("below floor");
        assert!(why.contains("floor"), "reason names the floor: {why}");
        assert_eq!(human_rung_verdict(Some(0.45), 40, 0.45), None, "at floor passes");
        assert_eq!(human_rung_verdict(Some(0.934), 40, 0.45), None);
    }

    // ===================================================================== //
    // MCGS SELF-PLAY DRIVER (item G)
    // ===================================================================== //

    fn goal_biased_batch_mcgs(states: &[GameState]) -> Vec<(Vec<(usize, f32)>, f32)> {
        states.iter().map(goal_biased).collect()
    }


    /// The graph driver must produce a well-formed game: it terminates, every
    /// recorded sample carries a normalized policy over LEGAL actions, values
    /// are assigned, and the aux heads are filled — the same contract the tree
    /// driver's tests pin.
    #[test]
    fn mcgs_driver_plays_a_well_formed_game() {
        let mut cfg = test_cfg(48, 160);
        cfg.race_shortcut = true;
        cfg.value_discount = 0.99;
        let mut rng = Rng::new(0x6A5F_0001);
        let out = play_self_play_game_mcgs(
            GameState::start(),
            &(goal_biased_batch_mcgs as fn(&[GameState]) -> Vec<(Vec<(usize, f32)>, f32)>),
            &cfg,
            crate::mcgs::McgsBatchedConfig::new(8),
            &mut rng,
        );
        assert!(out.plies > 0 && out.plies <= cfg.move_cap);
        assert!(!out.samples.is_empty(), "a full-search game must record samples");
        assert!(matches!(out.result, GameResult::Win(_) | GameResult::CapGoalDistance { .. }));
        for s in &out.samples {
            let psum: f32 = s.policy.iter().sum();
            assert!(
                (psum - 1.0).abs() < 1e-4,
                "policy must be normalized, got {psum}"
            );
            assert!(s.value.is_finite());
            assert!(s.aux[0] >= 0.0 && s.aux[0] <= 1.0);
            // Legality is guaranteed by construction (the target is built from
            // root EDGE actions, which come from the evaluator's legal priors);
            // what is worth pinning is that the row is a proper distribution
            // with a sane, non-degenerate support.
            let support = s.policy.iter().filter(|&&p| p > 0.0).count();
            assert!(support >= 1 && support <= crate::MAX_MOVES, "support {support}");
            assert!(s.policy.iter().all(|&p| (0.0..=1.0).contains(&p)));
        }
    }

    /// GRAPH REUSE across plies must not corrupt the recorded targets: with
    /// `tree_reuse` on, the persistent graph inherits root visits from earlier
    /// plies, and item F's denominator must keep every policy row normalized
    /// over that ply's own sims (a k/n_sims lattice), never over the inflated
    /// accumulated total.
    #[test]
    fn mcgs_driver_reuse_keeps_targets_honest() {
        let sims = 64u32;
        let mut cfg = test_cfg(sims, 120);
        cfg.tree_reuse = true;
        cfg.use_root_noise = false; // isolate the denominator from noise effects
        let mut rng = Rng::new(0x6A5F_0002);
        let out = play_self_play_game_mcgs(
            GameState::start(),
            &(goal_biased_batch_mcgs as fn(&[GameState]) -> Vec<(Vec<(usize, f32)>, f32)>),
            &cfg,
            crate::mcgs::McgsBatchedConfig::new(8),
            &mut rng,
        );
        assert!(out.samples.len() > 5);
        for (i, s) in out.samples.iter().enumerate() {
            let psum: f32 = s.policy.iter().sum();
            assert!((psum - 1.0).abs() < 1e-4, "sample {i}: policy sum {psum}");
            for (a, &p) in s.policy.iter().enumerate() {
                if p == 0.0 {
                    continue;
                }
                let num = p * sims as f32;
                assert!(
                    (num - num.round()).abs() < 1e-2,
                    "sample {i} action {a}: weight {p} is not k/{sims} => the policy \
                     denominator is inflated by graph reuse"
                );
            }
        }
    }

    /// Determinism: no hidden rng or map-iteration-order dependence anywhere in
    /// the graph driver — two runs from the same seed must be identical.
    #[test]
    fn mcgs_driver_is_deterministic() {
        let run = || {
            let mut cfg = test_cfg(48, 120);
            cfg.tree_reuse = true;
            cfg.forced_k = 2.0;
            let mut rng = Rng::new(0x6A5F_0003);
            play_self_play_game_mcgs(
                GameState::start(),
                &(goal_biased_batch_mcgs as fn(&[GameState]) -> Vec<(Vec<(usize, f32)>, f32)>),
                &cfg,
                crate::mcgs::McgsBatchedConfig::new(8),
                &mut rng,
            )
        };
        let a = run();
        let b = run();
        assert_eq!(a.plies, b.plies);
        assert_eq!(a.samples.len(), b.samples.len());
        for (x, y) in a.samples.iter().zip(&b.samples) {
            assert_eq!(
                x.policy.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
                y.policy.iter().map(|p| p.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(x.value.to_bits(), y.value.to_bits());
        }
    }

    /// PLAYOUT-CAP RANDOMIZATION: cheap moves steer the game but record no
    /// sample, so samples must be strictly fewer than plies.
    #[test]
    fn mcgs_driver_playout_cap_records_only_full_moves() {
        let mut cfg = test_cfg(48, 160);
        cfg.full_search_prob = 0.25;
        cfg.cheap_sims = 8;
        let mut rng = Rng::new(0x6A5F_0004);
        let out = play_self_play_game_mcgs(
            GameState::start(),
            &(goal_biased_batch_mcgs as fn(&[GameState]) -> Vec<(Vec<(usize, f32)>, f32)>),
            &cfg,
            crate::mcgs::McgsBatchedConfig::new(8),
            &mut rng,
        );
        assert!(
            (out.samples.len() as u32) < out.plies,
            "playout-cap randomization must skip recording on cheap moves \
             ({} samples for {} plies)",
            out.samples.len(),
            out.plies
        );
        assert!(!out.samples.is_empty());
    }
}
