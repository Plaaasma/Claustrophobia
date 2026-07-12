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
    /// When BOTH players are out of walls, bypass search and play the provably
    /// near-optimal racing move ([`race_move`]); the recorded sample gets a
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
        }
    }
}

/// Loaded opening book: `(line, cumulative_weight)` pairs, weights sqrt(count)
/// cumulative for one-draw sampling. Arc: GameConfig clones per worker.
pub type OpeningBook = std::sync::Arc<Vec<(Vec<String>, f32)>>;

/// Load a `{"moves":[...],"count":N}` JSONL opening book (the output of
/// python/wallz_to_openings.py). House parser — same fixed shape rules as the
/// loss-mining reader. Weights are sqrt(count): the 63%-dominant main line
/// stays common but stops drowning the named-opening deviations.
pub fn load_opening_book(path: &str) -> std::io::Result<OpeningBook> {
    use std::io::BufRead;
    let f = std::fs::File::open(path)?;
    let mut lines: Vec<(Vec<String>, f32)> = Vec::new();
    let mut cum = 0.0f32;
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
                samples.push(Sample::record(&state, &[(a, 1.0)]));
                sample_plies.push(ply);
                sample_qs.push(f32::NAN);
                state.make_move(mv);
                ply += 1;
                carry = None;
                continue; // loop exits: the position is terminal
            }
            if let Some(mv) = race_policy_move(&state) {
                let a = move_to_index(&state, mv);
                samples.push(Sample::record(&state, &[(a, 1.0)]));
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
                samples.push(Sample::record(&state, &[(a, 1.0)]));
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
            samples.push(Sample::record(&state, &target));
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
                samples.push(Sample::record(&state, &[(a, 1.0)]));
                sample_plies.push(ply);
                sample_qs.push(f32::NAN);
                state.make_move(mv);
                ply += 1;
                carry = None;
                continue; // loop exits: the position is terminal
            }
            if let Some(mv) = race_policy_move(&state) {
                let a = move_to_index(&state, mv);
                samples.push(Sample::record(&state, &[(a, 1.0)]));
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
                samples.push(Sample::record(&state, &[(a, 1.0)]));
                sample_plies.push(ply);
                sample_qs.push(f32::NAN);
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
            samples.push(Sample::record(&state, &policy));
            sample_plies.push(ply);
            sample_qs.push(root_v as f32);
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
            samples.push(Sample::record(&state, &target));
            sample_plies.push(ply);
            sample_qs.push(res.root_value_side_to_move() as f32);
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
}
