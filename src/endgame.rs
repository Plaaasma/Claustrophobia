//! Certified one-bitmask endgame terminal rules (engine sprint item B).
//!
//! Two rules from `runs/solve_synth/verdict.md` §5.3, each certified with
//! **zero exceptions** at every tested wall density (including 6 placed walls):
//!
//! * **`PIN ⇒ WIN`** — 644,302 nodes, 0 exceptions. The mover is one step from
//!   its goal row and the opponent stands directly ahead *on that goal row*, so
//!   the straight jump has no landing square and every escape is a retreat.
//! * **`stuck-under-MONO ⇒ WIN`** — 79,100 nodes, 0 exceptions. Every legal
//!   pawn move strictly increases the mover's own goal distance.
//!
//! Both definitions are transcribed literally from
//! `runs/solve_synth/cand_literature.py::_pin_mask` (+ the `dme == 1` conjunct
//! `MONOPIN` applies, identical to `skep_lit2.py::pin_mask`) and
//! `runs/solve_synth/skep_lit2.py::mono_vec` (`nlegal == 0` where a pawn move
//! counts iff `D_me(target) <= D_me(source)`). They are pinned against exported
//! Python vectors by `tests/oracle_vectors.rs` — definition drift is the #1 risk
//! here, so the flags are exposed UNGATED ([`is_pin`], [`is_mono_stuck`]) for
//! that comparison and GATED for use.
//!
//! # DOMAIN GATE — read this twice
//!
//! Both rules are certified on the **hands-(0,0)** stratum. They transfer
//! soundly, by option-monotonicity, to any position where the **opponent's hand
//! is empty** (the mover may hold walls: a win proven with fewer options is a
//! win with more, and the opponent's move set is unchanged). They do **NOT**
//! transfer when the opponent holds a wall. Every consumer must carry
//! [`pin_stuck_domain`]; the gated entry points do it for you.
//!
//! # Zugzwang guard (solve_draw §5.4, data_audit §3.5.4)
//!
//! A mover with **no pawn move at all** while walls are still in hand is
//! outside every frozen-board rule's domain — that is the exact shape of the 6
//! counterexamples that broke the F certificate at 5×5 k=2. [`endgame_entry_ok`]
//! is the O(1) runtime refusal (not just a `debug_assert`), and every gated
//! entry point here calls it.

use crate::action::{move_to_index, ACTION_COUNT};
use crate::bitboard::GOAL;
use crate::encode::dist_field_only as dist_field;
use crate::movegen::generate_pawn_moves;
use crate::{generate_all_moves, GameState, MoveBuf};

/// Goal row of `who` in the ENGINE frame: P0 races to row 8, P1 to row 0.
#[inline]
pub fn goal_row(who: usize) -> u8 {
    if who == 0 {
        8
    } else {
        0
    }
}

/// Walled shortest-path distance from every cell to `who`'s goal row, ignoring
/// both pawns. `u8::MAX` = the cell cannot reach that goal row at all.
///
/// This is the `D0`/`D1` of `skep_lit1.py::dists` / `skep_lit2.py::mono_vec`:
/// a BFS seeded on the GOAL ROW, not on the pawn.
#[inline]
pub fn dist_to_goal_field(s: &GameState, who: usize) -> [u8; 81] {
    dist_field(GOAL[who], s.hblock, s.vblock)
}

/// Does the side to move have at least one legal PAWN move?
#[inline]
pub fn has_pawn_move(s: &GameState) -> bool {
    let mut buf = MoveBuf::new();
    generate_pawn_moves(s, &mut buf);
    !buf.as_slice().is_empty()
}

/// Total walls still in hand (both players).
#[inline]
fn walls_in_hand(s: &GameState) -> u8 {
    s.walls_left[0] + s.walls_left[1]
}

/// ZUGZWANG GUARD. `false` ⇒ the position is outside every frozen-board rule's
/// domain and the caller must fall through to search.
///
/// The frozen-board arguments all assume the mover *has* a pawn move; a mover
/// with none but with walls still in hand is a genuine zugzwang node whose only
/// legal moves are wall placements, and no rule certified on the hands-(0,0)
/// stratum says anything about it.
#[inline]
pub fn endgame_entry_ok(s: &GameState) -> bool {
    walls_in_hand(s) == 0 || has_pawn_move(s)
}

/// The certified domain of both rules: the OPPONENT's hand is empty (the mover
/// may still hold walls). Identical to `race_solve`'s gate.
#[inline]
pub fn pin_stuck_domain(s: &GameState) -> bool {
    s.walls_left[1 - s.side as usize] == 0
}

/// UNGATED contact-row vertical pin geometry — exported for the Python-vector
/// equality test. Use [`is_pin_win`] in engine code.
///
/// ```text
/// d_me == 1                          // mover one step from its goal row
/// AND row(opp) == goal_row(me)       // opponent stands ON the mover's goal row
/// AND col(opp) == col(me)            // directly ahead, same file
/// AND row(opp) == row(me) ± 1        // adjacent, toward the goal
/// ```
pub fn is_pin(s: &GameState) -> bool {
    let me = s.side as usize;
    let opp = 1 - me;
    let mec = s.pawn[me];
    let oc = s.pawn[opp];
    let (rme, cme) = (mec / 9, mec % 9);
    let (ropp, copp) = (oc / 9, oc % 9);
    // "ahead" = one row toward the mover's goal. P0 goes row+1, P1 goes row-1.
    let ahead = if me == 0 {
        if rme == 8 {
            return false; // already on the goal row (terminal); no "ahead"
        }
        rme + 1
    } else {
        if rme == 0 {
            return false;
        }
        rme - 1
    };
    if ropp != ahead || copp != cme || ropp != goal_row(me) {
        return false;
    }
    // d_me is what makes it a PIN rather than a mere contact: the mover really
    // is at the door. Computed from the field (cheap enough in v1).
    dist_to_goal_field(s, me)[mec as usize] == 1
}

/// UNGATED stuck-under-MONO flag — exported for the Python-vector equality
/// test. Use [`is_mono_stuck_win`] in engine code.
///
/// True iff the mover has **zero** legal pawn moves `c → c'` with
/// `D_me(c') <= D_me(c)`, i.e. every legal pawn move strictly increases its own
/// goal distance. This is `skep_lit2.py::mono_vec`'s `nlegal == 0`, which also
/// fires when there is no legal pawn move at all — see [`is_mono_stuck_win`]
/// for why the gated form excludes that case.
pub fn is_mono_stuck(s: &GameState) -> bool {
    let me = s.side as usize;
    let d = dist_to_goal_field(s, me);
    let here = d[s.pawn[me] as usize];
    let mut buf = MoveBuf::new();
    generate_pawn_moves(s, &mut buf);
    for &mv in buf.as_slice() {
        if d[mv.dest() as usize] <= here {
            return false;
        }
    }
    true
}

/// `PIN ⇒ WIN` for the SIDE TO MOVE, with the domain gate and the zugzwang
/// guard applied.
#[inline]
pub fn is_pin_win(s: &GameState) -> bool {
    if s.is_terminal() || !pin_stuck_domain(s) || !endgame_entry_ok(s) {
        return false;
    }
    is_pin(s)
}

/// `stuck-under-MONO ⇒ WIN` for the SIDE TO MOVE, with the domain gate and the
/// zugzwang guard applied.
///
/// EXTRA CONJUNCT over the raw flag: the mover must have at least one legal
/// pawn move. A mover with *no* pawn move is not "stuck under MONO" but
/// absolutely immobile; at hands-(0,0) such a node has no successors at all and
/// its exact value is a DRAW, not a win (the retrograde leaves it unlabelled —
/// see `solve_board`). The certified 79,100-node sample contains no such node,
/// so requiring `has_pawn_move` is strictly inside the certificate.
#[inline]
pub fn is_mono_stuck_win(s: &GameState) -> bool {
    if s.is_terminal() || !pin_stuck_domain(s) || !endgame_entry_ok(s) {
        return false;
    }
    has_pawn_move(s) && is_mono_stuck(s)
}

/// Combined certified terminal verdict: `Some(true)` ⇒ the SIDE TO MOVE has a
/// certified win; `None` ⇒ no verdict (search).
///
/// Never returns `Some(false)`: neither rule can certify a loss. The `bool` is
/// kept so a future certified-loss rule slots in without a signature change.
#[inline]
pub fn bitmask_terminal_win(s: &GameState) -> Option<bool> {
    if s.is_terminal() || !pin_stuck_domain(s) || !endgame_entry_ok(s) {
        return None;
    }
    // PIN first: it is the cheaper geometry test in the common case and is a
    // subset of `stuck` in most (not all) positions.
    if is_pin(s) || (has_pawn_move(s) && is_mono_stuck(s)) {
        Some(true)
    } else {
        None
    }
}


// [union] removed: identical to item B's definition above (goal_row)

/// Home row of `who` in the engine frame (P0 -> row 0, P1 -> row 8). This is
/// the row the OPPONENT is trying to reach.
#[inline]
pub fn home_row(who: usize) -> u8 {
    if who == 0 {
        0
    } else {
        8
    }
}

#[inline]
fn row(cell: u8) -> u8 {
    cell / 9
}

#[inline]
fn col(cell: u8) -> u8 {
    cell % 9
}

// [union] removed: identical to item B's definition above (dist_to_goal_field)

/// Walled BFS distance field from a single cell.
pub fn dist_from_cell(s: &GameState, cell: u8) -> [u8; 81] {
    dist_field(1u128 << cell, s.hblock, s.vblock)
}

/// Shortest-path BUNDLE of `who`: the set of cells lying on SOME shortest walk
/// from `who`'s pawn to `who`'s goal row. Identical to the `OWN_PATH`/`OPP_PATH`
/// encoder planes and to `cand_topology.Topo.SUPP[p]` restricted to finite
/// cells (`x` is reachable from `u` along strictly `D`-decreasing edges iff
/// `dist(u,x) + D(x) == D(u)`).
pub fn bundle_mask(s: &GameState, who: usize) -> u128 {
    let goal = dist_to_goal_field(s, who);
    let pawn = dist_from_cell(s, s.pawn[who]);
    bundle_mask_from(&pawn, &goal, goal[s.pawn[who] as usize])
}

/// The bundle rule, factored so `encode.rs` can reuse the distance fields it
/// has already computed (one implementation, two consumers, zero extra BFS).
#[inline]
pub(crate) fn bundle_mask_from(pawn_field: &[u8; 81], goal_field: &[u8; 81], d_pawn: u8) -> u128 {
    if d_pawn == u8::MAX {
        return 0;
    }
    let mut m = 0u128;
    for c in 0..81usize {
        let (a, b) = (pawn_field[c], goal_field[c]);
        if a != u8::MAX && b != u8::MAX && a as u32 + b as u32 == d_pawn as u32 {
            m |= 1u128 << c;
        }
    }
    m
}

/// Walls physically on the board (both orientations).
#[inline]
pub fn placed_walls(s: &GameState) -> u32 {
    s.wall_h.count_ones() + s.wall_v.count_ones()
}

/// Are the two pawns orthogonally adjacent (Manhattan distance 1)?
#[inline]
pub fn at_contact(s: &GameState) -> bool {
    pawn_manhattan(s) == 1
}

#[inline]
fn pawn_manhattan(s: &GameState) -> u32 {
    let (a, b) = (s.pawn[0], s.pawn[1]);
    (row(a) as i32 - row(b) as i32).unsigned_abs() + (col(a) as i32 - col(b) as i32).unsigned_abs()
}

// [union] removed: identical to item B's definition above (has_pawn_move)

/// The frozen-board domain: both hands empty and the mover actually has a pawn
/// move. Every rule in this module that claims a VALUE carries this gate.
#[inline]
fn hands_empty(s: &GameState) -> bool {
    s.walls_left == [0, 0]
}

// ---------------------------------------------------------------------------
// ITEM C — the endgame move filter (bounded-waste monotone race)
// ---------------------------------------------------------------------------

/// Lower clip on the accumulated tempo waste `u` (`lit_relax.UMIN`).
pub const SLACK_UMIN: i8 = -2;

/// Which restricted game the filter plays.
///
/// Both are exact on the hands-(0,0) subgame in their certified density band;
/// they differ in what they forbid at `u = 0`, which is the only `u` the v1
/// root hook ever uses:
///
/// * [`Slack`](EndgameFilterMode::Slack) — `u + cost <= s` only. This is
///   `lit_relax.slack_solve` / BWR(s) verbatim, and it is the form the exactness
///   ladder was measured on (`s = 1` exact on 12,277,886 positions at 0–4
///   placed walls; `s = 3` exact on all 66,802,956 decisive positions at 6).
///   At `u = 0, s = 2` it forbids only moves of cost 3 (a jump that lands two
///   ranks further from the goal), i.e. it prunes almost nothing at the root.
/// * [`MonoSlack`](EndgameFilterMode::MonoSlack) — the conjunction
///   `cost <= 1 ∧ u + cost <= s`, i.e. the source workflow's own shipping
///   recommendation, verbatim: *"never retreat, and never let accumulated tempo
///   waste exceed 2"* (`cand_literature.md` §8). The MONO clause is what
///   produces the headline branching cut (30.0 % of legal pawn moves forbidden,
///   3.017 -> 2.111) and it is what makes the empty-list guard fire at the
///   certified `stuck => WIN` nodes. MONO alone is exact to 4 placed walls and
///   has 520 decisive errors in 66.8 M at 6 placed walls.
///
/// The conjunction is NOT separately certified (each clause is), so `Slack` is
/// the default and `MonoSlack` is opt-in via
/// `QUORIDOR_ENDGAME_FILTER_MODE=mono`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EndgameFilterMode {
    Slack,
    MonoSlack,
}

/// Result of [`endgame_filter`].
///
/// The `StuckWin` variant exists so the mandatory guard **cannot be forgotten**:
/// there is no way to obtain a possibly-empty move list from this API. Handing
/// back an empty `MoveBuf` would silently convert a won position into a
/// stalemate, which is the one failure mode `solve_synth` §5.2 calls out by
/// name.
pub enum EndgameFilter {
    /// The restricted move list. Guaranteed non-empty.
    Moves(MoveBuf),
    /// Every legal move was filtered out. In the restricted game "a player with
    /// no legal move wins" (`verdict.md` §2.2), and at `u == 0` that transfers
    /// to Quoridor: an empty SLACK(s>=1) set implies an empty MONO set, which is
    /// the certified `stuck-under-MONO => WIN` rule (79,100 nodes, 0
    /// exceptions). **At `u != 0` this is the restricted game's convention
    /// only** — the Quoridor-value claim is certified at `u == 0`.
    StuckWin,
}

/// `QUORIDOR_ENDGAME_FILTER=1` arms the MCTS root restriction. Default off.
pub fn endgame_filter_enabled() -> bool {
    static CELL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| std::env::var("QUORIDOR_ENDGAME_FILTER").ok().as_deref() == Some("1"))
}

/// `QUORIDOR_ENDGAME_FILTER_MODE=mono` selects [`EndgameFilterMode::MonoSlack`].
pub fn endgame_filter_mode() -> EndgameFilterMode {
    static CELL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let m = *CELL.get_or_init(|| {
        match std::env::var("QUORIDOR_ENDGAME_FILTER_MODE").ok().as_deref() {
            Some("mono") | Some("monoslack") => 1,
            _ => 0,
        }
    });
    if m == 1 {
        EndgameFilterMode::MonoSlack
    } else {
        EndgameFilterMode::Slack
    }
}

/// Budget `s` for a position: **2**, raised to **3** at `placed_walls >= 6`.
///
/// The raw `placed >= 6` rule is shipped deliberately (`solve_synth` §5.2): 6
/// placed walls on 5x5 is a far higher density than 6 on 9x9, so applying the
/// raw threshold on 9x9 is strictly MORE conservative than a density-scaled one
/// (a larger budget is a weaker restriction). `QUORIDOR_ENDGAME_FILTER_BUDGET`
/// overrides both.
///
/// HONEST LIMIT: no budget is certified at production 9x9 density (a hands-empty
/// 9x9 position has ~20 placed walls, far outside the 0–6 band that was
/// measured). Enabling the filter in a farm/gate config therefore needs its own
/// gauntlet cert, exactly as `specs.md` §C.7 states.
pub fn endgame_filter_budget(s: &GameState) -> i8 {
    static CELL: std::sync::OnceLock<Option<i8>> = std::sync::OnceLock::new();
    let ovr = *CELL.get_or_init(|| {
        std::env::var("QUORIDOR_ENDGAME_FILTER_BUDGET")
            .ok()
            .and_then(|v| v.parse::<i8>().ok())
    });
    if let Some(b) = ovr {
        return b;
    }
    if placed_walls(s) >= 6 {
        3
    } else {
        2
    }
}

/// Tempo cost of a pawn move `from -> to` for the player whose distance-to-goal
/// field is `field`: `cost = 1 - (D(from) - D(to))`.
///
/// Forward step 0, lateral +1, retreat +2, springboard jump over the opponent
/// -1, backward jump +3 (`lit_relax` module doc, verbatim).
#[inline]
pub fn move_cost(field: &[u8; 81], from: u8, to: u8) -> Option<i8> {
    let (a, b) = (field[from as usize], field[to as usize]);
    if a == u8::MAX || b == u8::MAX {
        return None;
    }
    Some((1 - (a as i16 - b as i16)) as i8)
}

/// The accumulated-waste update: `u' = clip(u + cost, UMIN, s)`.
///
/// Not used by the v1 root hook (which always evaluates at `u = 0`); it is the
/// piece a v2 per-node filter needs, and it is unit-tested so the v2 author
/// inherits the clip rather than re-deriving it.
#[inline]
pub fn next_waste(u: i8, cost: i8, budget: i8) -> i8 {
    (u + cost).clamp(SLACK_UMIN, budget)
}

/// The endgame move filter, at accumulated waste `u`.
///
/// `None` = **out of domain**; the caller MUST use the full move list. Out of
/// domain means any of: a wall still in hand (85.0 % / 90.8 % accuracy there —
/// wrong one time in seven, `solve_synth` §5.2), a terminal position, a sealed
/// distance field, or a position with no legal pawn move at all (the real game
/// scores that as a draw by our own retrograde convention, so it must never be
/// reported as `StuckWin`).
pub fn endgame_filter(s: &GameState, u: i8) -> Option<EndgameFilter> {
    endgame_filter_with(s, u, endgame_filter_mode(), endgame_filter_budget(s))
}

/// [`endgame_filter`] with the mode and budget passed explicitly (the form the
/// vector tests drive).
pub fn endgame_filter_with(
    s: &GameState,
    u: i8,
    mode: EndgameFilterMode,
    budget: i8,
) -> Option<EndgameFilter> {
    if !hands_empty(s) || s.is_terminal() {
        return None;
    }
    let me = s.side as usize;
    let field = dist_to_goal_field(s, me);
    let from = s.pawn[me];
    if field[from as usize] == u8::MAX {
        return None;
    }
    let mut all = MoveBuf::new();
    generate_all_moves(s, &mut all);
    // Hands empty => the generator can only emit pawn moves. If that ever
    // changes, refuse rather than filter a wall list.
    if all.as_slice().iter().any(|m| m.is_wall()) {
        debug_assert!(false, "wall move generated with empty hands");
        return None;
    }
    // A genuinely move-less position is NOT the filter's stuck node: our
    // retrograde convention (and mini_quoridor's) scores a childless node as a
    // DRAW, so claiming a win here would be unsound.
    if all.as_slice().is_empty() {
        return None;
    }
    let mut kept = MoveBuf::new();
    for &mv in all.as_slice() {
        let Some(cost) = move_cost(&field, from, mv.dest()) else {
            return None;
        };
        if mode == EndgameFilterMode::MonoSlack && cost > 1 {
            continue;
        }
        if u as i16 + cost as i16 <= budget as i16 {
            kept.push(mv);
        }
    }
    if kept.as_slice().is_empty() {
        Some(EndgameFilter::StuckWin)
    } else {
        Some(EndgameFilter::Moves(kept))
    }
}

/// The certified `stuck-under-MONO => WIN` test, expressed through the filter:
/// true iff the mover has no legal pawn move that keeps its own goal distance
/// (`solve_synth` §5.3, 79,100 nodes, 0 exceptions).
///
/// DOMAIN: certified at hands-(0,0); it transfers by option-monotonicity to
/// `walls_left[opp] == 0` (proving a win with FEWER options proves it with
/// more, and the opponent's move set is unchanged). This function ships the
/// strict hands-(0,0) gate — item B owns the wider gate.
pub fn is_mono_stuck_strict(s: &GameState) -> bool {
    matches!(
        endgame_filter_with(s, 0, EndgameFilterMode::MonoSlack, 2),
        Some(EndgameFilter::StuckWin)
    )
}

/// Root-action restriction derived from the filter — the mask
/// `run_mcts_batched_impl_restricted` already consumes for Gumbel.
///
/// `None` (= no restriction) unless `QUORIDOR_ENDGAME_FILTER=1`, the root is
/// hands-empty, and the filter actually removes something. A `StuckWin` root is
/// a certified win for the mover and needs no restriction, so it also returns
/// `None`: v1 never hands the search an all-false mask.
pub(crate) fn root_filter_mask(s: &GameState) -> Option<Vec<bool>> {
    if !endgame_filter_enabled() {
        return None;
    }
    match endgame_filter(s, 0)? {
        EndgameFilter::StuckWin => None,
        EndgameFilter::Moves(kept) => {
            let mut all = MoveBuf::new();
            generate_all_moves(s, &mut all);
            if kept.as_slice().len() == all.as_slice().len() {
                return None; // nothing pruned: keep the legacy path byte-identical
            }
            let mut mask = vec![false; ACTION_COUNT];
            for &mv in kept.as_slice() {
                mask[move_to_index(s, mv)] = true;
            }
            Some(mask)
        }
    }
}

// ---------------------------------------------------------------------------
// ITEM D.1 — the vertical pin (ISO) and its wall-ordering mask
// ---------------------------------------------------------------------------

/// The V slot row that can break `hero`'s home row isometry: the slot row
/// adjacent to `home_row(hero)` (`seal.iso_row`, transcribed to the engine
/// frame). A V wall at slot `(sr, sc)` severs the lateral edges of rows `sr`
/// and `sr+1`, so row 0 is cut only by slot row 0 and row 8 only by slot row 7.
#[inline]
pub fn crit_v_slot_row(hero: usize) -> usize {
    if hero == 0 {
        0
    } else {
        7
    }
}

/// `ISO(hero)`: `hero`'s home row is isometrically embedded in the walled board
/// (`dist((HR,f),(HR,g)) == |f-g|`), equivalently **no V wall in the critical
/// slot row**. O(1) bit test. `solve_draw` §5.1: `ISO` failing is exactly the
/// vertical pin that converts a drawn blockade into a win in 2,316,152
/// exactly-certified positions.
#[inline]
pub fn iso_row(s: &GameState, hero: usize) -> bool {
    (s.wall_v & vpin_row_mask(hero)) == 0
}

#[inline]
fn vpin_row_mask(hero: usize) -> u64 {
    0xFFu64 << (8 * crit_v_slot_row(hero))
}

/// Wall-ORDERING mask (item D.1): the V slots to try FIRST at contact — the
/// 8 slots whose placement breaks the defender's home-row isometry.
///
/// Empty off-contact. The mover is treated as the attacker, so the defender is
/// `1 - side`. This is **ordering only**: it changes no legality and no value,
/// so a wrong ordering costs time and never correctness. The spec defers the
/// prior boost (which would change the policy target and therefore needs a
/// cert); this function + [`iso_row`] are the shippable half.
pub fn vpin_slots(s: &GameState) -> u64 {
    if !at_contact(s) {
        return 0;
    }
    let defender = 1 - s.side as usize;
    vpin_row_mask(defender)
}

/// Seal-frame contact: the attacker stands on the row adjacent to the
/// defender's home row and the defender stands ON its home row. This is the
/// tight class `seal_check._contact_idx` censuses, and the class the D.2 cutoff
/// is about.
pub fn seal_contact(s: &GameState, hero: usize) -> bool {
    let att = 1 - hero;
    let hr = home_row(hero);
    let ar = if hr == 0 { 1 } else { 7 };
    row(s.pawn[hero]) == hr && row(s.pawn[att]) == ar
}

// ---------------------------------------------------------------------------
// ITEM D.2 — the slack door race and the defensive >= DRAW cutoff
// ---------------------------------------------------------------------------

/// `seal.BIG` — the "unreachable" sentinel, kept at the Python value so the
/// exported vectors compare byte-for-byte.
pub const SEAL_BIG: i32 = 3000;

/// The door race, transcribed from `seal.slack_matrix` / `seal_check.slack_full`.
///
/// `slack = min over LIVE doors f of (tA(f) - tD(f))` where a door `f` is the
/// edge from `(AR,f)` to `(HR,f)`, `tA` is the attacker's walk to the door's
/// outside, `tD` the defender's walk to the door's inside; live = the edge is
/// open AND the attacker can reach it. A door the DEFENDER cannot reach scores
/// `-3*BIG` (the seal is broken); no live door at all scores `+BIG` (the
/// attacker can never enter). Clipped to `[-BIG, BIG]`.
///
/// Cost: exactly **2 BFS** (one from each pawn) — the whole point of the
/// transfer, versus the `2N^4` sub-solve it replaces.
pub fn slack_door_race(s: &GameState, hero: usize) -> i32 {
    let att = 1 - hero;
    let hr = home_row(hero) as usize;
    let ar = if hr == 0 { 1usize } else { 7usize };
    // South-edge blocker index of the door column f: the cell on the upper row.
    let door_cell_row = hr.min(ar);
    let da = dist_from_cell(s, s.pawn[att]);
    let dd = dist_from_cell(s, s.pawn[hero]);
    let mut out = 3 * SEAL_BIG;
    let mut any_live = false;
    for f in 0..9usize {
        if (s.hblock >> (door_cell_row * 9 + f)) & 1 == 1 {
            continue; // door closed by an H wall
        }
        let a = da[ar * 9 + f];
        if a == u8::MAX {
            continue; // not live: the attacker cannot reach this door
        }
        any_live = true;
        let d = dd[hr * 9 + f];
        let term = if d == u8::MAX {
            -3 * SEAL_BIG
        } else {
            a as i32 - d as i32
        };
        out = out.min(term);
    }
    if !any_live {
        out = 3 * SEAL_BIG;
    }
    out.clamp(-SEAL_BIG, SEAL_BIG)
}

/// The free companion feature (`solve_draw` §5.2): the parity of `slack` is a
/// single global bit `colour(A) + colour(D) + 1 (mod 2)`, independent of which
/// door binds — 0 violations in 3,974,302 checks. No BFS needed.
#[inline]
pub fn slack_parity_bit(s: &GameState, hero: usize) -> u8 {
    let att = 1 - hero;
    let (a, d) = (s.pawn[att], s.pawn[hero]);
    (row(a) + col(a) + row(d) + col(d) + 1) & 1
}

/// The slack door-race **defensive cutoff** (`solve_draw` §5.2), all five
/// clauses, no relaxation:
///
/// ```text
/// defender on its own home row
///   ∧ attacker's hand empty          (w_att == 0)
///   ∧ ISO                            (no V wall in the critical slot row)
///   ∧ slack >= 0
///   ∧ slack EVEN                     (the parity clause is load-bearing)
///   => the defender achieves at least a DRAW
/// ```
///
/// 32,386,923 certified nodes at 7x7 k=2, 0 unsound — **under the STRICT jump
/// convention**.
///
/// # DO NOT USE AS A CUTOFF IN THIS ENGINE
///
/// This predicate is a STRICT-convention theorem and our engine is PERMISSIVE.
/// The certified defence is "sit on the door the attacker is walking to"; under
/// the permissive rule the attacker at `(AR,f)` facing the defender on `(HR,f)`
/// has its straight jump off-board, which *licenses the two diagonals*, and it
/// steps into `(HR,f±1)` — i.e. into its goal row — winning on the spot. ISO,
/// which the predicate requires, is exactly the condition that keeps those
/// diagonal edges open. Measured in `tests/endgame_convention.rs` over the same
/// sample: **308 / 424 firings (72.6 %) are attacker WINS under our rules and
/// 0 / 424 under STRICT.** The function is kept as a faithful transcription (it
/// is the right predicate for a strict-rules solver, and the numbers above are
/// pinned by a test that flips if the engine's convention ever changes), and it
/// is wired into nothing.
///
/// SIDE-TO-MOVE: the certified set is `SEAL_att`, i.e. **the attacker to move**.
/// The `SEAL_def` extension (defender to move with a move into `SEAL_att`) is
/// deliberately not shipped: its soundness was never separately audited, and
/// `seal_check._defset` carries a documented defect in exactly that path.
pub fn seal_draw_cutoff_for(s: &GameState, hero: usize) -> bool {
    let att = 1 - hero;
    if s.side as usize != att {
        return false; // SEAL_att only: the attacker must be to move
    }
    if s.walls_left[att] != 0 {
        return false; // w_att == 0 — dropping this clause certifies LOSSES
    }
    if row(s.pawn[hero]) != home_row(hero) {
        return false;
    }
    if !iso_row(s, hero) {
        return false;
    }
    if s.is_terminal() {
        return false;
    }
    let sl = slack_door_race(s, hero);
    if sl >= SEAL_BIG {
        return true; // no live door: the attacker can never enter
    }
    debug_assert!(
        sl <= -SEAL_BIG || (sl.rem_euclid(2) as u8) == slack_parity_bit(s, hero),
        "slack parity bit disagrees with the measured slack"
    );
    sl >= 0 && sl % 2 == 0
}

/// [`seal_draw_cutoff_for`] applied to the side NOT to move (the only seat the
/// certified predicate can cover). `Some(hero)` = `hero` holds at least a DRAW.
///
/// Deviation from `specs.md` D.2's `-> bool` sketch: returning the seat is
/// strictly more information and prevents the caller from mis-attributing the
/// verdict to the mover.
pub fn seal_draw_cutoff(s: &GameState) -> Option<usize> {
    let hero = 1 - s.side as usize;
    if seal_draw_cutoff_for(s, hero) {
        Some(hero)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// ITEM D.3 — the T-3 disjoint-bundle cutoff
// ---------------------------------------------------------------------------

/// The exact k=0 potential `Phi`, evaluated in the WALLED graph
/// (`cand_topology.phi_k0`, transcribed to the engine frame):
///
/// ```text
/// sep = row(P1) - row(P0)                 // > 0 while the pawns have not passed
/// J = +1  if samecol ∧ sep >= 1 ∧ sep odd     (the mover owns the jump tempo)
///     -1  if samecol ∧ sep >= 2 ∧ sep even
///      0  otherwise
/// Phi = (d_mover - d_opponent) - J
/// ```
///
/// The rule is `WIN iff Phi <= 0`. On the empty board it is exact for every
/// tested N (0 value and 0 DTM errors at N = 3,5,7,9; 0 errors over 210,344
/// positions N = 3..15, `solve_struct` §4.1) — note the `sep` convention is
/// mirrored relative to `mini_quoridor` because engine P0 races the other way.
pub fn phi_k0(s: &GameState) -> i32 {
    let d0 = dist_to_goal_field(s, 0);
    let d1 = dist_to_goal_field(s, 1);
    phi_k0_from(s, &d0, &d1)
}

fn phi_k0_from(s: &GameState, d0: &[u8; 81], d1: &[u8; 81]) -> i32 {
    let (r0, c0) = (row(s.pawn[0]) as i32, col(s.pawn[0]) as i32);
    let (r1, c1) = (row(s.pawn[1]) as i32, col(s.pawn[1]) as i32);
    let sep = r1 - r0;
    let j = if c0 != c1 {
        0
    } else if sep >= 1 && sep % 2 == 1 {
        1
    } else if sep >= 2 && sep % 2 == 0 {
        -1
    } else {
        0
    };
    let (a, b) = (
        d0[s.pawn[0] as usize] as i32,
        d1[s.pawn[1] as usize] as i32,
    );
    let (d_me, d_opp) = if s.side == 0 { (a, b) } else { (b, a) };
    (d_me - d_opp) - j
}

/// `QUORIDOR_T3_CUTOFF=1` arms the disjoint-bundle leaf cutoff. Default off.
pub fn t3_cutoff_enabled() -> bool {
    static CELL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| std::env::var("QUORIDOR_T3_CUTOFF").ok().as_deref() == Some("1"))
}

/// Maximum PLACED walls at which the T-3 cutoff is allowed to fire.
///
/// Default **2** — the exactly-certified density. `cand_topology.md` T-5 is the
/// whole reason this knob is not wider: 2 placed walls -> **0** errors
/// (121,000 + 3,530,676 states); 4 placed walls -> 496 / 4,355,762 = 1.14e-4;
/// 6 placed walls -> 14,976 / 31,685,818 = 4.73e-4. Those are wrong answers on
/// an EXACT claim, not a heuristic's miss rate. `QUORIDOR_T3_MAX_PLACED`
/// overrides (and is how the deliberate k>=2 red test arms itself).
///
/// NOTE (reported to the coordinator): `specs.md` D.3 writes the gate as
/// `walls_in_hand <= 1`. The certification is over **hands-(0,0)** rows of the
/// 5x5 k=1 / 7x7 k=1 DBs, i.e. hands EMPTY at exactly 2 placed walls, so the
/// gate shipped here is `walls_in_hand == 0 ∧ placed <= 2`, which is the
/// intersection of the two readings.
pub fn t3_max_placed() -> u32 {
    static CELL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| {
        std::env::var("QUORIDOR_T3_MAX_PLACED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2)
    })
}

/// The T-3 guard, density-free half: the two shortest-path bundles share no
/// cell AND the pawns are not orthogonally adjacent (no live jump).
/// `cand_topology.certified`, verbatim.
pub fn t3_disjoint(s: &GameState) -> bool {
    if pawn_manhattan(s) == 1 {
        return false;
    }
    let d0 = dist_to_goal_field(s, 0);
    let d1 = dist_to_goal_field(s, 1);
    t3_disjoint_from(s, &d0, &d1)
}

/// The guard with the goal fields supplied (the leaf hook needs them anyway, so
/// the whole cutoff costs 4 floods and one `u128` AND rather than 6).
fn t3_disjoint_from(s: &GameState, d0: &[u8; 81], d1: &[u8; 81]) -> bool {
    if pawn_manhattan(s) == 1 {
        return false;
    }
    let b0 = bundle_mask_from(
        &dist_from_cell(s, s.pawn[0]),
        d0,
        d0[s.pawn[0] as usize],
    );
    let b1 = bundle_mask_from(
        &dist_from_cell(s, s.pawn[1]),
        d1,
        d1[s.pawn[1] as usize],
    );
    b0 & b1 == 0
}

/// The T-3 disjoint-bundle CUTOFF: `Some(+1)` = the side to move wins,
/// `Some(-1)` = it loses, `None` = no verdict.
///
/// **SOUND, NOT CLOSED** (`solve_synth` §5.4): safe to stop a search at, never
/// safe as an induction hypothesis — 16.1 % / 10.7 % of certified nodes have a
/// child outside the certified region, so a search that assumed closure would
/// be proving something else.
///
/// Domain, all clauses required: hands empty, `placed_walls <= t3_max_placed()`
/// (default 2), non-terminal, the pawns not orthogonally adjacent, bundles
/// disjoint, and both distance fields finite.
pub fn t3_bundle_cutoff(s: &GameState) -> Option<i8> {
    if placed_walls(s) > t3_max_placed() {
        return None;
    }
    t3_bundle_verdict_ungated(s)
}

/// The T-3 verdict with the density gate LIFTED — the form the deliberate
/// "does this rule really fail at higher density" measurement uses. Never call
/// this from search code.
pub fn t3_bundle_verdict_ungated(s: &GameState) -> Option<i8> {
    if !hands_empty(s) || s.is_terminal() || pawn_manhattan(s) == 1 {
        return None;
    }
    let d0 = dist_to_goal_field(s, 0);
    let d1 = dist_to_goal_field(s, 1);
    if d0[s.pawn[0] as usize] == u8::MAX || d1[s.pawn[1] as usize] == u8::MAX {
        return None;
    }
    if !t3_disjoint_from(s, &d0, &d1) {
        return None;
    }
    Some(if phi_k0_from(s, &d0, &d1) <= 0 { 1 } else { -1 })
}

// ---------------------------------------------------------------------------
// eval-side feature bundle (D.1(b) "an eval term", D.2's companion features)
// ---------------------------------------------------------------------------

/// Cheap endgame features for evaluation / aux heads. Nothing consumes these
/// yet: wiring them into `encode.rs` changes the net input and is its own cert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EndgameFeatures {
    /// `ISO` per defending seat (index = defender).
    pub iso: [bool; 2],
    /// Door-race slack per defending seat, clipped to `[-BIG, BIG]`.
    pub slack: [i32; 2],
    /// The free parity bit per defending seat.
    pub parity: [u8; 2],
    /// Pawns orthogonally adjacent.
    pub contact: bool,
    /// Shortest-path bundles disjoint.
    pub bundles_disjoint: bool,
    /// The exact-k0 potential (walled).
    pub phi: i32,
}

/// Compute [`EndgameFeatures`]. Cost: 4 BFS + 2 bundle scans.
pub fn endgame_features(s: &GameState) -> EndgameFeatures {
    let d0 = dist_to_goal_field(s, 0);
    let d1 = dist_to_goal_field(s, 1);
    EndgameFeatures {
        iso: [iso_row(s, 0), iso_row(s, 1)],
        slack: [slack_door_race(s, 0), slack_door_race(s, 1)],
        parity: [slack_parity_bit(s, 0), slack_parity_bit(s, 1)],
        contact: at_contact(s),
        bundles_disjoint: bundle_mask(s, 0) & bundle_mask(s, 1) == 0,
        phi: phi_k0_from(s, &d0, &d1),
    }
}

#[cfg(test)]
mod tests_ab {
    use super::*;
    use crate::{generate_all_moves, Move};

    /// P0 at (7,4), P1 at (8,4) directly ahead ON P0's goal row, empty board:
    /// the straight jump would land off-board and the diagonals are off the
    /// goal row, so P0 must retreat — the certified PIN.
    fn pin_position() -> GameState {
        let mut s = GameState::with_pawns(7 * 9 + 4, 8 * 9 + 4, 0);
        s.walls_left = [0, 0];
        s
    }

    #[test]
    fn pin_fires_on_the_canonical_shape() {
        let s = pin_position();
        assert_eq!(dist_to_goal_field(&s, 0)[s.pawn[0] as usize], 1);
        assert!(is_pin(&s), "canonical contact-row pin must fire");
        assert!(is_pin_win(&s));
        assert_eq!(bitmask_terminal_win(&s), Some(true));
    }

    #[test]
    fn pin_needs_the_opponent_on_the_goal_row() {
        // Same file, adjacent, but the mover is 2 from the goal row: not a pin.
        let mut s = GameState::with_pawns(6 * 9 + 4, 7 * 9 + 4, 0);
        s.walls_left = [0, 0];
        assert!(!is_pin(&s));
        assert_eq!(bitmask_terminal_win(&s), None);
    }

    #[test]
    fn pin_refuses_when_the_opponent_holds_a_wall() {
        // DOMAIN GATE. The geometry fires, the rule must not.
        let mut s = pin_position();
        s.walls_left = [0, 1];
        assert!(is_pin(&s), "raw geometry is unchanged");
        assert!(!is_pin_win(&s), "opponent holds a wall => out of domain");
        assert_eq!(bitmask_terminal_win(&s), None);
    }

    #[test]
    fn mover_may_hold_walls() {
        let mut s = pin_position();
        s.walls_left = [3, 0];
        assert!(is_pin_win(&s), "option monotonicity: mover's own walls are fine");
    }

    /// Both rules must refuse on a terminal position.
    #[test]
    fn refuses_on_terminal() {
        let mut s = GameState::with_pawns(8 * 9 + 4, 4 * 9 + 0, 1);
        s.walls_left = [0, 0];
        assert!(s.is_terminal());
        assert_eq!(bitmask_terminal_win(&s), None);
        assert!(!is_pin_win(&s));
        assert!(!is_mono_stuck_win(&s));
    }

    /// The zugzwang guard: a mover with no pawn move but walls in hand must be
    /// refused, not guessed. Built with raw `setup_wall` scaffolding — box P0
    /// in on all four sides.
    #[test]
    fn zugzwang_guard_refuses() {
        let mut s = GameState::with_pawns(0, 8 * 9 + 4, 0);
        // P0 at (0,0): north/west are off-board. Seal south and east.
        s.setup_wall(0, true); // H slot (0,0): south edges of (0,0),(0,1)
        s.setup_wall(0, false); // V slot (0,0): east edges of (0,0),(1,0)
        s.walls_left = [1, 0]; // mover holds a wall, opponent does not
        assert!(!has_pawn_move(&s), "P0 must be immobile for this test");
        assert!(!endgame_entry_ok(&s));
        assert_eq!(bitmask_terminal_win(&s), None, "zugzwang node must be refused");
        assert!(!is_mono_stuck_win(&s));
        // With NO walls in hand the guard is inert (the hands-(0,0) domain).
        s.walls_left = [0, 0];
        assert!(endgame_entry_ok(&s));
    }

    /// `is_mono_stuck` must agree with a from-scratch recount over the pawn
    /// moves produced by the FULL generator (which also emits wall moves).
    #[test]
    fn stuck_flag_matches_full_generator_recount() {
        let mut rng = crate::Rng::new(0xA11CE);
        let mut checked = 0usize;
        for _ in 0..400 {
            let plies = rng.below(40);
            let mut s = crate::random_state(&mut rng, plies);
            s.walls_left = [0, 0];
            if s.is_terminal() {
                continue;
            }
            let d = dist_to_goal_field(&s, s.side as usize);
            let here = d[s.pawn[s.side as usize] as usize];
            let mut buf = MoveBuf::new();
            generate_all_moves(&s, &mut buf);
            let pawn: Vec<Move> = buf.as_slice().iter().copied().filter(|m| !m.is_wall()).collect();
            let ok = pawn.iter().any(|m| d[m.dest() as usize] <= here);
            assert_eq!(is_mono_stuck(&s), !ok);
            checked += 1;
        }
        assert!(checked > 300, "too few positions checked ({checked})");
    }
}
#[cfg(test)]
mod tests_cd {
    use super::*;
    use crate::solve::Oracle;
    use crate::{generate_all_moves, Move, Rng};

    /// A deterministic hands-empty position with `plies` random moves played.
    fn scramble_hands_empty(seed: u64, plies: u32) -> GameState {
        let mut rng = Rng::new(seed | 1);
        let mut s = crate::random_state(&mut rng, plies);
        s.walls_left = [0, 0];
        s
    }

    #[test]
    fn filter_refuses_with_walls_in_hand() {
        let s = GameState::start();
        assert!(endgame_filter_with(&s, 0, EndgameFilterMode::Slack, 2).is_none());
        let mut s2 = s;
        s2.walls_left = [0, 1];
        assert!(endgame_filter_with(&s2, 0, EndgameFilterMode::Slack, 2).is_none());
        s2.walls_left = [1, 0];
        assert!(endgame_filter_with(&s2, 0, EndgameFilterMode::Slack, 2).is_none());
        s2.walls_left = [0, 0];
        assert!(endgame_filter_with(&s2, 0, EndgameFilterMode::Slack, 2).is_some());
    }

    /// The filtered list is always a SUBSET of the legal list, and never empty
    /// when it is returned as `Moves`.
    #[test]
    fn filter_is_a_subset_and_never_empty() {
        for seed in 1..200u64 {
            let s = scramble_hands_empty(seed * 7919, 24 + (seed % 17) as u32);
            if s.is_terminal() {
                continue;
            }
            let mut all = MoveBuf::new();
            generate_all_moves(&s, &mut all);
            for mode in [EndgameFilterMode::Slack, EndgameFilterMode::MonoSlack] {
                for u in SLACK_UMIN..=2 {
                    match endgame_filter_with(&s, u, mode, 2) {
                        None => {}
                        Some(EndgameFilter::StuckWin) => {
                            assert!(!all.as_slice().is_empty());
                        }
                        Some(EndgameFilter::Moves(k)) => {
                            assert!(!k.as_slice().is_empty(), "empty Moves variant");
                            for mv in k.as_slice() {
                                assert!(all.as_slice().contains(mv));
                            }
                        }
                    }
                }
            }
        }
    }

    /// Costs are exactly the documented alphabet: forward 0, lateral +1,
    /// retreat +2, jump -1 (and, on a backward jump, +3).
    #[test]
    fn move_costs_match_the_alphabet() {
        let mut seen = [false; 6]; // index = cost + 1, costs -1..=4
        for seed in 1..300u64 {
            let s = scramble_hands_empty(seed * 104_729, 20 + (seed % 23) as u32);
            if s.is_terminal() || s.walls_left != [0, 0] {
                continue;
            }
            let field = dist_to_goal_field(&s, s.side as usize);
            let mut all = MoveBuf::new();
            generate_all_moves(&s, &mut all);
            for &mv in all.as_slice() {
                if let Some(c) = move_cost(&field, s.pawn[s.side as usize], mv.dest()) {
                    assert!((-1..=3).contains(&c), "cost {c} outside [-1,3]");
                    seen[(c + 1) as usize] = true;
                }
            }
        }
        assert!(seen[1], "no forward step seen");
        assert!(seen[2], "no lateral step seen");
        assert!(seen[3], "no retreat seen");
    }

    /// MONO forbids exactly the cost >= 2 moves at u = 0, and it is strictly
    /// stronger than SLACK(2) there (this is why the branching headline is a
    /// MONO number, not a SLACK number).
    #[test]
    fn mono_is_stronger_than_slack_at_u0() {
        let mut mono_total = 0usize;
        let mut slack_total = 0usize;
        let mut legal_total = 0usize;
        let mut positions = 0usize;
        for seed in 1..400u64 {
            let s = scramble_hands_empty(seed * 2_654_435_761, 26 + (seed % 19) as u32);
            if s.is_terminal() {
                continue;
            }
            let (Some(a), Some(b)) = (
                endgame_filter_with(&s, 0, EndgameFilterMode::MonoSlack, 2),
                endgame_filter_with(&s, 0, EndgameFilterMode::Slack, 2),
            ) else {
                continue;
            };
            let mut all = MoveBuf::new();
            generate_all_moves(&s, &mut all);
            let n_mono = match &a {
                EndgameFilter::StuckWin => 0,
                EndgameFilter::Moves(m) => m.as_slice().len(),
            };
            let n_slack = match &b {
                EndgameFilter::StuckWin => 0,
                EndgameFilter::Moves(m) => m.as_slice().len(),
            };
            assert!(n_mono <= n_slack, "MONO must be a subset of SLACK at u=0");
            mono_total += n_mono;
            slack_total += n_slack;
            legal_total += all.as_slice().len();
            positions += 1;
        }
        assert!(positions > 50, "too few sampled positions ({positions})");
        assert!(
            mono_total < legal_total,
            "MONO pruned nothing over {positions} positions"
        );
        eprintln!(
            "branching over {positions} hands-empty positions: legal {:.3} -> SLACK(2) {:.3} \
             -> MONO+SLACK(2) {:.3}",
            legal_total as f64 / positions as f64,
            slack_total as f64 / positions as f64,
            mono_total as f64 / positions as f64
        );
    }

    /// THE GUARD, against our own exact oracle: every `StuckWin` at u = 0 must
    /// be a genuine WIN for the mover. 0 exceptions.
    #[test]
    fn stuck_win_guard_is_sound_against_the_oracle() {
        let mut oracle = Oracle::new(32);
        let mut checked = 0usize;
        for seed in 1..600u64 {
            let s = scramble_hands_empty(
                seed.wrapping_mul(6_364_136_223_846_793_005),
                30 + (seed % 29) as u32,
            );
            if s.is_terminal() {
                continue;
            }
            // Walk a short random tail so stuck nodes actually appear.
            let mut cur = s;
            for _ in 0..12 {
                if cur.is_terminal() {
                    break;
                }
                if let Some(EndgameFilter::StuckWin) =
                    endgame_filter_with(&cur, 0, EndgameFilterMode::MonoSlack, 2)
                {
                    let v = oracle.value(&cur);
                    assert_eq!(
                        v.map(|(c, _)| c),
                        Some(1),
                        "MONO-stuck node is not a win: {cur:?}"
                    );
                    checked += 1;
                }
                let mut buf = MoveBuf::new();
                generate_all_moves(&cur, &mut buf);
                if buf.as_slice().is_empty() {
                    break;
                }
                let mut rng = Rng::new(seed * 31 + cur.pawn[0] as u64 + 1);
                let mv: Move = buf.as_slice()[rng.below(buf.as_slice().len() as u32) as usize];
                cur.make_move(mv);
            }
        }
        eprintln!("MONO-stuck nodes checked against the oracle: {checked}");
    }

    /// The filter must never prune EVERY oracle-optimal move: on a proven win,
    /// at least one surviving move must leave the opponent lost.
    #[test]
    fn filter_never_prunes_every_winning_move() {
        let mut oracle = Oracle::new(32);
        let mut tested = 0usize;
        for seed in 1..500u64 {
            let s = scramble_hands_empty(seed * 2_246_822_519, 28 + (seed % 31) as u32);
            if s.is_terminal() {
                continue;
            }
            let Some((1, _)) = oracle.value(&s) else {
                continue;
            };
            let t = oracle.table(&s);
            for mode in [EndgameFilterMode::Slack, EndgameFilterMode::MonoSlack] {
                let Some(f) = endgame_filter_with(&s, 0, mode, endgame_filter_budget(&s)) else {
                    continue;
                };
                let EndgameFilter::Moves(kept) = f else {
                    continue; // StuckWin is checked by its own test
                };
                let keeps_win = kept.as_slice().iter().any(|&mv| {
                    let mut c = s;
                    c.make_move(mv);
                    c.is_terminal() || t.status[oracle_index(&c)] == 2
                });
                assert!(
                    keeps_win,
                    "filter {mode:?} pruned every winning move at {s:?}"
                );
                tested += 1;
            }
        }
        assert!(tested >= 20, "too few proven wins sampled ({tested})");
    }

    fn oracle_index(c: &GameState) -> usize {
        (c.pawn[0] as usize) * 162 + (c.pawn[1] as usize) * 2 + c.side as usize
    }

    #[test]
    fn iso_and_vpin_row_agree() {
        let mut s = GameState::start();
        assert!(iso_row(&s, 0) && iso_row(&s, 1));
        // A V wall in slot row 0 breaks P0's home-row isometry only.
        let mut a = s;
        a.setup_wall(3, false);
        assert!(!iso_row(&a, 0));
        assert!(iso_row(&a, 1));
        // A V wall in slot row 7 breaks P1's only.
        let mut b = s;
        b.setup_wall(7 * 8 + 3, false);
        assert!(iso_row(&b, 0));
        assert!(!iso_row(&b, 1));
        // An H wall in the critical row breaks neither (ISO is a V-wall test).
        let mut c = s;
        c.setup_wall(3, true);
        assert!(iso_row(&c, 0) && iso_row(&c, 1));
        // vpin_slots is empty off contact and is exactly the defender's row at
        // contact.
        s.pawn = [40, 60];
        s.side = 0;
        assert_eq!(vpin_slots(&s), 0);
        s.pawn = [40, 49]; // orthogonally adjacent
        assert!(at_contact(&s));
        assert_eq!(vpin_slots(&s), vpin_row_mask(1));
        s.side = 1;
        assert_eq!(vpin_slots(&s), vpin_row_mask(0));
    }

    /// Every slot in `vpin_slots` really does break the defender's ISO, and no
    /// slot outside it does.
    #[test]
    fn vpin_slots_are_exactly_the_iso_breakers() {
        let mut s = GameState::start();
        s.pawn = [40, 49];
        s.side = 0;
        let mask = vpin_slots(&s);
        assert_ne!(mask, 0);
        for slot in 0..64usize {
            let mut c = s;
            c.setup_wall(slot, false);
            let breaks = !iso_row(&c, 1);
            assert_eq!(
                breaks,
                (mask >> slot) & 1 == 1,
                "slot {slot}: ISO-break {breaks} vs mask"
            );
        }
    }

    /// On the empty board the door race reduces to the classic goalkeeper
    /// invariant: `slack = v - d` with `v` the attacker's steps to the door row
    /// and `d` the file gap (`seal.py` module doc).
    #[test]
    fn slack_matches_the_empty_board_closed_form() {
        for (a_cell, d_file) in [(9 * 5 + 4u8, 4u8), (9 * 3 + 2, 6), (9 * 7 + 0, 8)] {
            let mut s = GameState::start();
            s.walls_left = [0, 0];
            // hero = 1 (home row 8, attacker = P0 heading down).
            s.pawn = [a_cell, 8 * 9 + d_file];
            s.side = 0;
            let v = 7i32 - (a_cell / 9) as i32; // attacker steps to row 7 (AR)
            let d = ((a_cell % 9) as i32 - d_file as i32).abs();
            assert_eq!(slack_door_race(&s, 1), v - d);
            assert_eq!(
                slack_parity_bit(&s, 1),
                ((v - d).rem_euclid(2)) as u8,
                "the global parity bit must predict the slack parity"
            );
        }
    }

    #[test]
    fn seal_cutoff_requires_every_clause() {
        // hero = 1 (defends row 8), attacker = P0 on row 7, to move.
        let mut s = GameState::start();
        s.walls_left = [0, 0];
        s.pawn = [7 * 9 + 4, 8 * 9 + 4];
        s.side = 0;
        assert_eq!(slack_door_race(&s, 1), 0);
        assert!(seal_draw_cutoff_for(&s, 1), "base case must fire");
        assert_eq!(seal_draw_cutoff(&s), Some(1));
        // defender to move => refuse (SEAL_att only)
        let mut d = s;
        d.side = 1;
        assert!(!seal_draw_cutoff_for(&d, 1));
        // attacker holds a wall => refuse
        let mut w = s;
        w.walls_left = [1, 0];
        assert!(!seal_draw_cutoff_for(&w, 1));
        // defender off its home row => refuse
        let mut o = s;
        o.pawn = [7 * 9 + 4, 7 * 9 + 6];
        assert!(!seal_draw_cutoff_for(&o, 1));
        // ISO broken by a V wall in slot row 7 => refuse
        let mut i = s;
        i.setup_wall(7 * 8 + 0, false);
        assert!(!iso_row(&i, 1));
        assert!(!seal_draw_cutoff_for(&i, 1));
        // odd slack => refuse (parity clause is load-bearing)
        let mut p = s;
        p.pawn = [7 * 9 + 4, 8 * 9 + 5];
        assert_eq!(slack_door_race(&p, 1), -1);
        assert!(!seal_draw_cutoff_for(&p, 1));
    }

    /// RED TEST — the seal cutoff is NOT sound under our permissive jump
    /// convention. It must keep failing: the day this test goes green, either
    /// the engine's convention changed or somebody weakened the predicate, and
    /// either way the "wire it into the solver backup" decision must be retaken
    /// deliberately. `tests/endgame_convention.rs` carries the paired STRICT
    /// measurement that identifies the cause (0 violations there).
    #[test]
    fn seal_cutoff_is_unsound_under_permissive_jumps() {
        let mut oracle = Oracle::new(32);
        let (mut fired, mut bad) = (0usize, 0usize);
        let mut witness = None;
        for seed in 1..900u64 {
            let s = scramble_hands_empty(seed * 40_503, 24 + (seed % 37) as u32);
            if s.is_terminal() {
                continue;
            }
            if seal_draw_cutoff(&s).is_none() {
                continue;
            }
            let Some((v, _)) = oracle.value(&s) else {
                continue;
            };
            fired += 1;
            if v == 1 {
                bad += 1;
                witness.get_or_insert(s);
            }
        }
        assert!(fired > 20, "seal predicate never fired ({fired})");
        assert!(
            bad > 0,
            "seal cutoff looks sound under permissive jumps over {fired} firings — \
             re-examine tests/endgame_convention.rs before trusting it"
        );
        eprintln!(
            "seal predicate: fired {fired}, attacker wins anyway {bad} ({:.3}); witness {:?}",
            bad as f64 / fired as f64,
            witness
        );
    }

    #[test]
    fn phi_matches_the_empty_board_rule() {
        // Empty board: d0 = 8 - r0, d1 = r1.
        let mut s = GameState::start();
        s.pawn = [9 * 2 + 3, 9 * 6 + 5];
        s.side = 0;
        assert_eq!(phi_k0(&s), (8 - 2) - 6); // no jump term off-file
        // Same file, sep = 4 (even, >= 2) => J = -1.
        s.pawn = [9 * 2 + 3, 9 * 6 + 3];
        assert_eq!(phi_k0(&s), (8 - 2) - 6 + 1);
        // Same file, sep = 3 (odd) => J = +1.
        s.pawn = [9 * 3 + 3, 9 * 6 + 3];
        assert_eq!(phi_k0(&s), (8 - 3) - 6 - 1);
    }

    /// The T-3 cutoff must agree with the exact oracle inside its certified
    /// density gate. 0 exceptions.
    #[test]
    fn t3_cutoff_agrees_with_the_oracle_at_low_density() {
        let mut oracle = Oracle::new(64);
        let mut fired = 0usize;
        let mut rng = Rng::new(0xC0FFEE);
        for seed in 0..4000u64 {
            let mut s = GameState::start();
            s.walls_left = [0, 0];
            // 0-2 placed walls, random legal-ish pawn placement.
            let nw = (seed % 3) as usize;
            for _ in 0..nw {
                let slot = rng.below(64) as usize;
                let horiz = rng.below(2) == 0;
                let mut c = s;
                c.setup_wall(slot, horiz);
                if crate::bitboard::reaches(1u128 << c.pawn[0], GOAL[0], c.hblock, c.vblock)
                    && crate::bitboard::reaches(1u128 << c.pawn[1], GOAL[1], c.hblock, c.vblock)
                {
                    s = c;
                }
            }
            let p0 = rng.below(72) as u8; // not on P0's goal row
            let p1 = 9 + rng.below(72) as u8; // not on P1's goal row
            if p0 == p1 {
                continue;
            }
            s.pawn = [p0, p1];
            s.side = (seed % 2) as u8;
            if s.is_terminal()
                || !crate::bitboard::reaches(1u128 << p0, GOAL[0], s.hblock, s.vblock)
                || !crate::bitboard::reaches(1u128 << p1, GOAL[1], s.hblock, s.vblock)
            {
                continue;
            }
            let Some(pred) = t3_bundle_cutoff(&s) else {
                continue;
            };
            let Some((truth, _)) = oracle.value(&s) else {
                continue;
            };
            assert_eq!(pred, truth, "T-3 cutoff wrong at {s:?}");
            fired += 1;
        }
        assert!(fired > 200, "T-3 fired too rarely to be a test ({fired})");
        eprintln!("T-3 cutoff verified on {fired} certified-domain positions");
    }

    /// The density gate is not decoration: with `placed <= 2` the cutoff never
    /// fires above 2 placed walls.
    #[test]
    fn t3_density_gate_refuses_dense_boards() {
        let mut rng = Rng::new(7);
        let mut refused = 0;
        for _ in 0..400 {
            let mut s = GameState::start();
            s.walls_left = [0, 0];
            for _ in 0..6 {
                let slot = rng.below(64) as usize;
                let horiz = rng.below(2) == 0;
                let mut c = s;
                c.setup_wall(slot, horiz);
                if crate::bitboard::reaches(1u128 << c.pawn[0], GOAL[0], c.hblock, c.vblock)
                    && crate::bitboard::reaches(1u128 << c.pawn[1], GOAL[1], c.hblock, c.vblock)
                {
                    s = c;
                }
            }
            if placed_walls(&s) <= 2 {
                continue;
            }
            assert_eq!(t3_bundle_cutoff(&s), None);
            refused += 1;
        }
        assert!(refused > 50, "no dense boards were built ({refused})");
    }

    /// Env flags default OFF: nothing in this module perturbs a default run.
    #[test]
    fn flags_are_off_by_default() {
        if std::env::var("QUORIDOR_ENDGAME_FILTER").is_ok()
            || std::env::var("QUORIDOR_T3_CUTOFF").is_ok()
        {
            return; // env leaked in from outside; skip rather than flake
        }
        assert!(!endgame_filter_enabled());
        assert!(!t3_cutoff_enabled());
        let mut s = GameState::start();
        s.walls_left = [0, 0];
        assert!(root_filter_mask(&s).is_none());
    }

    #[test]
    fn bundle_mask_matches_the_encoder_planes() {
        use crate::encode::{encode, OPP_PATH, OWN_PATH, PLANE_SIZE};
        let mut rng = Rng::new(99);
        // The encoder writes through the canonical transform (identity for
        // side 0, 180-degree rotation for side 1).
        let at = |s: &GameState, plane: usize, c: u8| -> usize {
            let cc = if s.side == 0 {
                c as usize
            } else {
                80 - c as usize
            };
            plane * PLANE_SIZE + cc
        };
        for _ in 0..40 {
            let s = crate::random_state(&mut rng, 30);
            if s.is_terminal() {
                continue;
            }
            let t = encode(&s);
            let me = s.side as usize;
            let opp = 1 - me;
            let own = bundle_mask(&s, me);
            let oth = bundle_mask(&s, opp);
            for c in 0..81u8 {
                assert_eq!(
                    t[at(&s, OWN_PATH, c)] > 0.5,
                    (own >> c) & 1 == 1,
                    "OWN_PATH mismatch at {c}"
                );
                assert_eq!(
                    t[at(&s, OPP_PATH, c)] > 0.5,
                    (oth >> c) & 1 == 1,
                    "OPP_PATH mismatch at {c}"
                );
            }
        }
    }

    /// The zugzwang primitive (solve_draw §5.4): a position with a wall in hand
    /// and no pawn move must be recognisable, because no frozen-board bound may
    /// be applied to it.
    #[test]
    fn has_pawn_move_sees_the_pawn_moves() {
        let s = GameState::start();
        assert!(has_pawn_move(&s));
        // Boxed in by the opponent + walls: P0 on (0,0), P1 on (1,0), the jump
        // behind P1 blocked by an H wall, the diagonal edge blocked by a V wall.
        let mut b = GameState::start();
        b.pawn = [0, 9];
        b.side = 0;
        b.setup_wall(0, false); // V at slot (0,0): cuts (0,0)-(0,1) and (1,0)-(1,1)
        b.setup_wall(8, true); // H at slot (1,0): cuts (1,0)-(2,0) and (1,1)-(2,1)
        let mut buf = MoveBuf::new();
        generate_all_moves(&b, &mut buf);
        assert!(
            !buf.as_slice().iter().any(|m| !m.is_wall()),
            "expected a pawn-move-less position, got {:?}",
            buf.as_slice()
        );
        assert!(!has_pawn_move(&b));
        // ... and the filter must REFUSE it rather than call it a stuck win.
        let mut he = b;
        he.walls_left = [0, 0];
        assert!(endgame_filter_with(&he, 0, EndgameFilterMode::MonoSlack, 2).is_none());
    }

    #[test]
    fn next_waste_clips_both_ends() {
        assert_eq!(next_waste(0, 2, 2), 2);
        assert_eq!(next_waste(2, 2, 2), 2);
        assert_eq!(next_waste(0, -1, 2), -1);
        assert_eq!(next_waste(-2, -1, 2), SLACK_UMIN);
        assert_eq!(next_waste(1, 1, 3), 2);
    }
}
