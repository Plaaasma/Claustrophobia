//! Race/endgame RULEBOOK tests — the community race-parity rulebook from the
//! Discord corpus (docs/discord_intel/theory.md §3, §7, §8; actions.md item 2),
//! verified against our exact solvers:
//!
//!   * `race_solve`       — exact retrograde/fixpoint solve of the pawn-only race
//!                          (domain: the mover's OPPONENT holds 0 walls);
//!   * `race_policy_move` — the self-play/webserve commit gate on top of it;
//!   * `forced_win_move`  — AND/OR forced-mate prover vs 1..=2 opponent walls;
//!   * `instant_win_move` — mate-in-1 (covered by selfgame's inline tests).
//!
//! The five rulebook categories (theory.md §3; terminator2481 + cantaslaus +
//! kkyyaa, 2026-06-19/20):
//!   1. distance delta >= 2 for the side NOT to move => leader wins, jumps
//!      irrelevant ("you need 2 moves advantage to force win always").
//!   2. equal distances => side to move wins the pure race — UNLESS jump
//!      interactions change it.
//!   3. delta == 1 (and the equal-distance margin) => MUST resolve the jump
//!      interaction over the SET of shortest paths; a single-path collision
//!      test is wrong in BOTH directions (kkyyaa's non-colliding-paths-but-
//!      jump-wins and canta's jump-into-fortress, both 2026-06-19, image-only —
//!      reproduced here as equivalent structures).
//!   4. repetition: cyclical play must never be marked proven-won (terminator
//!      2026-06-20: "make repetition guard so it doesn't resolve position in
//!      certificate code as won if position repeats 3 or more times").
//!   5. mutual zugzwang: legitimate first-mover-loses positions exist (so1c
//!      2023-11-04: "both sides knew that the one who moved first would lose"),
//!      and with walls in hand genuine shuffle DRAWS exist (kkyyaa 2026-06-06).
//!
//! VERIFICATION STRATEGY: every constructed pure-race position is cross-checked
//! against an INDEPENDENT solver in this file (`retrograde_solve`) — queue-based
//! backward induction with out-degree counting, deliberately a different
//! algorithm from `race_solve`'s iterated fixpoint sweeps. Two independent
//! implementations agreeing, on top of the perft-validated movegen, is the
//! ground truth for margin cases nobody wants to hand-solve. Corpus qf codes
//! were decoded with a port of quoridorfansite's `qf_board_viewer.js`
//! `base64Decode` (runs/community_data); qf cell/slot indices map 1:1 onto our
//! `cell`/`slot` conventions (qf white == our P0).
//!
//! AUDIT FINDINGS (per the rulebook-hardening pass, 2026-07):
//!   * Categories 1-3 and the pure-race side of 4-5 are handled EXACTLY by
//!     `race_solve` by construction: it is a full minimax over the 81x81x2
//!     pawn-race space using the real movegen (straight + diagonal jumps), with
//!     no path heuristics anywhere — the naive rulebook is only needed by
//!     engines that lack an exact solve. These tests pin that exactness.
//!   * Category 4: cycles/blockades stay UNLABELED in the fixpoint (a win label
//!     requires a terminal-grounded finite strategy), so they surface as the
//!     draw class => never a false proof. `forced_win_move` proofs bottom out
//!     only at real goal arrivals under a strictly decreasing depth, and its
//!     memo stores only completed subproofs (acyclic by insertion order) — a
//!     repetition cannot be counted as a win. The MCTS-solver's proven marks
//!     originate only at true terminals / mate-in-1 leaves of a TREE (no proof
//!     transpositions), so no repetition guard is needed there either (see the
//!     `solver_never_proves_win_in_shuffle_position` unit test in src/mcts.rs).
//!   * Category 5 with walls in hand: the solvers correctly REFUSE — `race_solve`
//!     gates on opponent-walls == 0, `race_policy_move` additionally requires a
//!     PROVEN win before committing while the mover holds walls, and
//!     `forced_win_move` returns None on everything it cannot prove (falls back
//!     to search; unproven is safe, a wrong proof would corrupt games).
//!   * One LIVE-PLAY gap was found and fixed during this pass: webserve's
//!     proven-loss veto only consulted `forced_win_move`, whose 1..=2-wall gate
//!     never fires when WE are the wall-less side — `race_solve` on the child
//!     position covers exactly that case and was added to the veto
//!     (src/bin/webserve.rs).

use quoridor::{
    cell, forced_win_move, generate_all_moves, goal_distance, race_policy_move, race_solve, slot,
    GameState, Move, MoveBuf, GOAL,
};
use std::collections::{HashSet, VecDeque};

// ======================================================================== //
// Position-construction helpers
// ======================================================================== //

/// Wall-free position: pawns at (row, col), given side to move and reserves.
fn pos(p0: (u32, u32), p1: (u32, u32), side: u8, walls: [u8; 2]) -> GameState {
    let mut s = GameState::with_pawns(cell(p0.0, p0.1) as u8, cell(p1.0, p1.1) as u8, side);
    s.walls_left = walls;
    s
}

/// Place a horizontal wall at slot (sr, sc): blocks row sr <-> sr+1 at cols sc, sc+1.
fn h(s: &mut GameState, sr: u32, sc: u32) {
    s.setup_wall(slot(sr, sc) as usize, true);
}

/// Place a vertical wall at slot (sr, sc): blocks col sc <-> sc+1 at rows sr, sr+1.
fn v(s: &mut GameState, sr: u32, sc: u32) {
    s.setup_wall(slot(sr, sc) as usize, false);
}

/// True shortest-path distance (pawn-blind BFS) for player `who`.
fn dist(s: &GameState, who: usize) -> u32 {
    goal_distance(s.pawn[who], GOAL[who], s.hblock, s.vblock).expect("goal reachable")
}

/// The NAIVE community rulebook verdict with jump interactions ignored
/// (theory.md §3): the mover finishes on ply `2*d_mover - 1`, the opponent on
/// ply `2*d_opp`, so "mover wins iff d_mover <= d_opp" (equal distances => side
/// to move wins; delta >= 2 => leader wins). The margin cases below are exactly
/// where this rule is WRONG and jump resolution is mandatory.
fn naive_mover_wins(s: &GameState) -> bool {
    let me = s.side as usize;
    dist(s, me) <= dist(s, 1 - me)
}

/// Apply `mv` to a copy of `s`.
fn after(s: &GameState, mv: Move) -> GameState {
    let mut c = *s;
    c.make_move(mv);
    c
}

/// Winner of a finished game, if any (P0 reaches row 8, P1 reaches row 0).
fn winner(s: &GameState) -> Option<u8> {
    if s.pawn[0] >= 72 {
        Some(0)
    } else if s.pawn[1] <= 8 {
        Some(1)
    } else {
        None
    }
}

// ======================================================================== //
// Independent exact race solver (the cross-check oracle)
// ======================================================================== //

const N_STATES: usize = 81 * 81 * 2;

#[inline]
fn sidx(p0: u8, p1: u8, stm: u8) -> usize {
    (p0 as usize) * 162 + (p1 as usize) * 2 + stm as usize
}

/// INDEPENDENT exact solve of the pawn-only race over the frozen wall boards of
/// `template`: queue-based retrograde analysis with out-degree counting —
/// deliberately a different algorithm from `race_solve`'s fixpoint sweeps.
///
/// Returns one label per (p0, p1, side-to-move) state:
///   `+1` mover forces a win, `-1` mover loses, `0` draw/blockade-cycle
///   (or unreachable/terminal — callers only index valid non-terminal states).
///
/// The draw semantics match repetition-tolerant game-theoretic truth: a state
/// is a draw iff NEITHER side can force a win — exactly the states a sound
/// solver must never mark proven (rulebook category 4).
fn retrograde_solve(template: &GameState) -> Vec<i8> {
    let mut tmpl = *template;
    tmpl.walls_left = [0, 0]; // pawn moves only

    let mut label = vec![0i8; N_STATES];
    let mut outdeg = vec![0u8; N_STATES];
    let mut preds: Vec<Vec<u32>> = vec![Vec::new(); N_STATES];
    let mut immediate_win = vec![false; N_STATES];
    let mut buf = MoveBuf::new();

    for p0 in 0u8..81 {
        for p1 in 0u8..81 {
            if p0 == p1 || p0 >= 72 || p1 <= 8 {
                continue; // overlapping or already-terminal: never a to-move state
            }
            for stm in 0u8..2 {
                let i = sidx(p0, p1, stm);
                let mut st = tmpl;
                st.pawn = [p0, p1];
                st.side = stm;
                buf.clear();
                generate_all_moves(&st, &mut buf);
                for &mv in buf.as_slice() {
                    let c = after(&st, mv);
                    // A pawn move can only ever finish the game for the MOVER.
                    if c.is_terminal() {
                        immediate_win[i] = true;
                    } else {
                        outdeg[i] += 1;
                        preds[sidx(c.pawn[0], c.pawn[1], c.side)].push(i as u32);
                    }
                }
            }
        }
    }

    let mut queue: VecDeque<u32> = VecDeque::new();
    for (i, &iw) in immediate_win.iter().enumerate() {
        if iw {
            label[i] = 1;
            queue.push_back(i as u32);
        }
    }
    while let Some(t) = queue.pop_front() {
        let lt = label[t as usize];
        for k in 0..preds[t as usize].len() {
            let p = preds[t as usize][k] as usize;
            if label[p] != 0 {
                continue;
            }
            if lt == -1 {
                // Some successor is lost for its mover => the pred wins by moving there.
                label[p] = 1;
                queue.push_back(p as u32);
            } else {
                // This successor is won for its mover: one fewer escape for the pred.
                outdeg[p] -= 1;
                if outdeg[p] == 0 {
                    label[p] = -1; // every move hands the opponent a win
                    queue.push_back(p as u32);
                }
            }
        }
    }
    label
}

/// Cross-check `race_solve` against the independent oracle on ONE position:
/// same verdict, and the returned move must be class-consistent (a winning move
/// reaches a terminal or a mover-lost child; a drawn position's move HOLDS the
/// draw, never walking into a loss).
fn assert_race_solve_matches_oracle(s: &GameState, oracle: &[i8]) {
    let me = s.side as usize;
    assert_eq!(s.walls_left[1 - me], 0, "test bug: position outside race_solve domain");
    let lab = oracle[sidx(s.pawn[0], s.pawn[1], s.side)];
    let (mv, win) = race_solve(s).expect("opponent wall-less => solvable");
    assert_eq!(
        win,
        lab == 1,
        "race_solve verdict diverges from the independent retrograde solver at \
         pawns {:?} side {} (oracle {lab})",
        s.pawn,
        s.side
    );
    let c = after(s, mv);
    match lab {
        1 => assert!(
            winner(&c) == Some(s.side) || oracle[sidx(c.pawn[0], c.pawn[1], c.side)] == -1,
            "winning move must reach a terminal or a mover-lost child"
        ),
        0 => assert!(
            !c.is_terminal() && oracle[sidx(c.pawn[0], c.pawn[1], c.side)] == 0,
            "drawn position: the solver's move must HOLD the draw"
        ),
        _ => {} // lost: every move loses; race_solve picks the longest resistance
    }
}

/// Roll a race out with BOTH sides playing `race_solve` moves. Returns the
/// winner, or `None` if the `guard` ply cap was hit (a held blockade/draw).
/// Also reports whether any exact position repeated during the rollout.
fn race_rollout(start: &GameState, guard: u32) -> (Option<u8>, bool) {
    let mut cur = *start;
    let mut seen: HashSet<(u8, u8, u8)> = HashSet::new();
    let mut repeated = false;
    for _ in 0..guard {
        if let Some(w) = winner(&cur) {
            return (Some(w), repeated);
        }
        if !seen.insert((cur.pawn[0], cur.pawn[1], cur.side)) {
            repeated = true;
        }
        let (mv, _) = race_solve(&cur).expect("solvable at every race ply");
        cur.make_move(mv);
    }
    (winner(&cur), repeated)
}

// ======================================================================== //
// Shared wall templates
// ======================================================================== //

/// A single-file vertical TUBE on column 4, sealed both sides for rows 0..=7
/// (row 8 mouths sideways, which is P0's goal row anyway — neither pawn gains
/// by leaving). Head-on meetings inside a width-1 corridor are decided purely
/// by JUMP PARITY: whoever is forced adjacent first gets jumped over, and the
/// jump is worth exactly one tempo. The sharpest possible probe of rulebook
/// category 3 — and, at odd gaps, of category 5.
fn tube() -> GameState {
    let mut s = GameState::start();
    for sr in [0, 2, 4, 6] {
        v(&mut s, sr, 3); // west boundary of column 4
        v(&mut s, sr, 4); // east boundary of column 4
    }
    s
}

/// canta's JUMP-INTO-FORTRESS shape (2026-06-19, image-only; equivalent
/// structure per theory.md §7 #9): a two-cell pocket (5,4)-(6,4) sealed
/// east/west/north with its mouth facing south. Black sits in the mouth at
/// (5,4); white below at (4,4) has a tempo-"gaining" straight jump into (6,4)
/// — the box. Jumping loses; the quiet sidestep wins (see the category-3 test).
fn fortress() -> GameState {
    let mut s = GameState::start();
    v(&mut s, 5, 3); // seals the west edges of (5,4),(6,4)
    v(&mut s, 5, 4); // seals the east edges of (5,4),(6,4)
    h(&mut s, 6, 4); // seals the pocket's top: (6,4) <-> (7,4)
    s
}

/// theory.md §8 "what?" (jobib. 2024-01-22, qf `0KpgAqa+fjmswU5FO7NSD3IPATABQ`,
/// turn 77): white (3,6) with 1 wall, black (4,6) with 0 walls, BLACK to move,
/// pawns head-on adjacent in a walled channel. realjecto first said "draw",
/// then corrected himself: "white can do better than draw" — WHITE wins with
/// best play. The pawn-only race is BLACK-won (black's tempo jump over white),
/// so white's single remaining wall is precisely what flips the game — a
/// perfect probe of both solvers' domain gates.
fn corpus_turn77() -> GameState {
    let mut s = GameState::with_pawns(cell(3, 6) as u8, cell(4, 6) as u8, 1);
    s.walls_left = [1, 0];
    for sl in [0u32, 2, 14, 17, 19, 41, 43, 46, 51, 57, 62] {
        s.setup_wall(sl as usize, true);
    }
    for sl in [8u32, 15, 28, 32, 38, 44, 48, 60] {
        s.setup_wall(sl as usize, false);
    }
    s
}

/// theory.md §7 #1: the MUTUAL-ZUGZWANG SHUFFLE DRAW found by Zero-Ink
/// self-play (kkyyaa, qf `ibJgSIY5Vziw2VNXK/1CmKeQJA`, 2026-06-06). White
/// (2,1), black (5,5), ONE wall each, black to move. math_god: "blue cannot
/// run … or red closes behind them and wins … so blue is forced to move back
/// and forth, and if red decides one side or another, they will lose too";
/// "ishtar confirms it is a draw". The wall-in-hand THREATS are what make it a
/// draw — squarely outside both exact solvers' domains, so correct behavior is
/// REFUSAL (fall through to search), never a claimed proof.
fn corpus_zugzwang_draw() -> GameState {
    let mut s = GameState::with_pawns(cell(2, 1) as u8, cell(5, 5) as u8, 1);
    s.walls_left = [1, 1];
    for sl in [1u32, 8, 19, 21, 23, 33, 35, 37, 47, 50, 61] {
        s.setup_wall(sl as usize, true);
    }
    for sl in [10u32, 24, 34, 41, 48, 54, 57] {
        s.setup_wall(sl as usize, false);
    }
    s
}

/// theory.md §7 #4: hzy_sigmoid's KataGo-fork repetition/infinite-loop trap
/// (qf `1cBijByJIitpRNWa8y/cILwG+QZmI`, 2024-10-15). White (4,7) with 2 walls,
/// black (7,1) with 3 walls, white to move — a search-cycling position far
/// outside every exact-solver gate; the solvers must refuse, not guess.
fn corpus_repetition_trap() -> GameState {
    let mut s = GameState::with_pawns(cell(4, 7) as u8, cell(7, 1) as u8, 0);
    s.walls_left = [2, 3];
    for sl in [7u32, 8, 10, 12, 19, 21, 34, 36, 38, 47] {
        s.setup_wall(sl as usize, true);
    }
    for sl in [11u32, 41, 45, 48, 61] {
        s.setup_wall(sl as usize, false);
    }
    s
}

// ======================================================================== //
// Category 1 — delta >= 2 for the side not to move: decided, jumps irrelevant
// ======================================================================== //

/// theory.md §3: "Distance delta >= 2 → winner decided instantly; jumps
/// irrelevant" (terminator2481, 2026-06-19) and "you need 2 moves advantage to
/// force win always in wall-less scenario" (2026-06-20). `race_solve` agrees
/// with the naive rule here — including the adjacent case where the trailing
/// mover's jump gains two rows and STILL loses.
#[test]
fn category1_delta_ge_2_decided_ignoring_jumps() {
    let oracle = retrograde_solve(&GameState::start());

    // Leader NOT to move, two tempi up: white d=2 vs black d=4, black to move.
    let s = pos((6, 4), (4, 4), 1, [0, 0]);
    assert_eq!((dist(&s, 0), dist(&s, 1)), (2, 4));
    let (_, win) = race_solve(&s).unwrap();
    assert!(!win, "delta-2 leader wins even without the move");
    assert!(!naive_mover_wins(&s), "naive rule agrees on delta >= 2");
    assert_race_solve_matches_oracle(&s, &oracle);

    // Same pawns, leader to move: trivially won.
    let t = pos((6, 4), (4, 4), 0, [0, 0]);
    let (_, win_t) = race_solve(&t).unwrap();
    assert!(win_t);
    assert_race_solve_matches_oracle(&t, &oracle);

    // ADJACENT delta-3 case: black at (6,4) directly above white at (5,4),
    // black to move. Black's straight jump to (4,4) gains two rows in one ply
    // and black STILL loses (d 6 vs 3) — jumps cannot overturn a >= 2 deficit.
    let j = pos((5, 4), (6, 4), 1, [0, 0]);
    assert_eq!((dist(&j, 0), dist(&j, 1)), (3, 6));
    let (_, win_j) = race_solve(&j).unwrap();
    assert!(!win_j, "a tempo jump cannot save a >= 2-tempo deficit");
    assert_race_solve_matches_oracle(&j, &oracle);
}

// ======================================================================== //
// Category 2 — equal distances: the side to move wins the pure race
// ======================================================================== //

/// theory.md §3: "equal distances → you subtract 1 from the one to move" —
/// with NON-INTERACTING paths the mover always wins. (The interacting
/// equal-distance case is category 5 below, where this rule is WRONG.)
#[test]
fn category2_equal_distance_side_to_move_wins() {
    let oracle = retrograde_solve(&GameState::start());

    // Symmetric d=4 race on columns 2 and 6 — paths never interact.
    for side in [0u8, 1] {
        let s = pos((4, 2), (4, 6), side, [0, 0]);
        assert_eq!((dist(&s, 0), dist(&s, 1)), (4, 4));
        let (mv, win) = race_solve(&s).unwrap();
        assert!(win, "equal non-interacting race: mover wins (side {side})");
        assert!(naive_mover_wins(&s), "naive rule agrees when paths don't interact");
        // The winning move must make progress.
        let c = after(&s, mv);
        assert_eq!(dist(&c, side as usize), 3, "winning move reduces the mover's distance");
        assert_race_solve_matches_oracle(&s, &oracle);
    }
}

// ======================================================================== //
// Category 3 — the delta == 1 / margin cases: jump interaction is mandatory
// ======================================================================== //

/// theory.md §3: "The jump over enemy edge case only holds if the winning
/// player has only one tempo advantage or both have same distance"
/// (terminator2481, 2026-06-19). Two positions where the TRAILING-by-distance
/// mover WINS via the jump, i.e. the naive delta rule mispredicts:
///
/// (a) open board, pawns head-on adjacent: white d=5, black d=4, white to move
///     — naive says black; white's straight jump to (5,4) is the ONLY winning
///     move (the sidestep loses the race by one ply).
/// (b) kkyyaa's class (§7 #10, "the shortest paths don't collide, but …
///     jumping gives him the win"): inside the tube with an EVEN gap, white
///     d=6 vs black d=5, white to move — naive says black; the parity of the
///     head-on meeting FORCES the jump to go to white, netting the tempo back.
///     No path-collision heuristic survives this family; only resolving the
///     interaction (simulate/solve until the pawns disentangle) is correct.
#[test]
fn category3_delta1_jump_saves_the_trailing_mover() {
    // (a) open board.
    let oracle_open = retrograde_solve(&GameState::start());
    let s = pos((3, 4), (4, 4), 0, [0, 0]);
    assert_eq!((dist(&s, 0), dist(&s, 1)), (5, 4));
    assert!(!naive_mover_wins(&s), "naive delta rule says the mover loses...");
    let (mv, win) = race_solve(&s).unwrap();
    assert!(win, "...but the tempo jump wins the race");
    assert_eq!(
        after(&s, mv).pawn[0],
        cell(5, 4) as u8,
        "the straight jump is the unique winning move"
    );
    assert_race_solve_matches_oracle(&s, &oracle_open);

    // (b) tube, even gap.
    let tube_oracle = retrograde_solve(&tube());
    let mut t = tube();
    t.pawn = [cell(2, 4) as u8, cell(5, 4) as u8];
    t.side = 0;
    t.walls_left = [0, 0];
    assert_eq!((dist(&t, 0), dist(&t, 1)), (6, 5));
    assert!(!naive_mover_wins(&t), "naive delta rule says black...");
    let (mv_t, win_t) = race_solve(&t).unwrap();
    assert!(win_t, "...but the meeting parity hands WHITE the jump: white wins");
    assert_eq!(after(&t, mv_t).pawn[0], cell(3, 4) as u8, "advance into the forced meeting");
    assert_race_solve_matches_oracle(&t, &tube_oracle);
    // Rolling the solved race out really does end with a white win.
    assert_eq!(race_rollout(&t, 300).0, Some(0));
}

/// canta's JUMP-INTO-FORTRESS (theory.md §7 #9, 2026-06-19): "if white jumps,
/// it's stuck in a lil box, so it doesn't want to and shouldn't jump (but it
/// also doesn't want to move backwards…)". Equivalent structure: equal true
/// distances (5 vs 5, white to move), white has a straight tempo-"gaining"
/// jump into a sealed pocket. The jump LOSES (verified by handing black the
/// post-jump position); the quiet sidestep WINS. Any solver that resolves the
/// adjacency with a "jump = +1 tempo" rule instead of exact analysis fails
/// this position in the winning direction — Titanium's oracle shipped that
/// exact bug before their fix iterations (actions.md #2).
#[test]
fn category3_jump_into_fortress_loses_despite_tempo_gain() {
    let oracle = retrograde_solve(&fortress());
    let mut s = fortress();
    s.pawn = [cell(4, 4) as u8, cell(5, 4) as u8];
    s.side = 0;
    s.walls_left = [0, 0];
    assert_eq!((dist(&s, 0), dist(&s, 1)), (5, 5));

    let (mv, win) = race_solve(&s).unwrap();
    assert!(win, "white wins — but only by DECLINING the jump");
    let chosen = after(&s, mv).pawn[0];
    assert_ne!(chosen, cell(6, 4) as u8, "the tempo jump into the box must not be chosen");
    assert_race_solve_matches_oracle(&s, &oracle);

    // Force the jump: the resulting position is a proven BLACK win.
    let mut jumped = s;
    jumped.pawn[0] = cell(6, 4) as u8; // white inside the pocket
    jumped.side = 1;
    let (_, black_wins) = race_solve(&jumped).unwrap();
    assert!(black_wins, "jumping into the fortress hands black the race");
    assert_race_solve_matches_oracle(&jumped, &oracle);

    // The commit gate: a PROVEN win fires the shortcut even while the mover
    // still holds walls (their own reserve can only add options).
    let mut with_walls = s;
    with_walls.walls_left = [3, 0];
    assert!(race_policy_move(&with_walls).is_some(), "proven win => shortcut commits");

    // And the full solved race really is converted.
    assert_eq!(race_rollout(&s, 300).0, Some(0));
}

// ======================================================================== //
// Category 4 — repetition: cycles are draws, never proven wins
// ======================================================================== //

/// A pawn BLOCKADE that can only shuffle forever: both pawns sealed inside a
/// 3-cell corridor none of whose exits reach either goal. (This wall geometry
/// is NOT legally reachable — placement rules always preserve goal paths — but
/// solver soundness must not depend on input legality: analysis tools and
/// `setup_wall` scaffolding can construct arbitrary boards.) The fixpoint must
/// leave every such state UNLABELED (draw class): a win label requires a
/// terminal-grounded finite strategy, which is precisely why cyclical play can
/// never be marked proven-won (terminator's repetition-guard requirement,
/// 2026-06-20 — structurally satisfied rather than patched).
#[test]
fn category4_cycles_are_draws_never_proven_wins() {
    let mut b = GameState::start();
    h(&mut b, 2, 0); // south seal of (3,0)
    v(&mut b, 2, 0); // east seal of (3,0) (rows 2,3)
    v(&mut b, 4, 0); // east seal of (4,0),(5,0)
    h(&mut b, 5, 0); // north seal of (5,0)
    b.pawn = [cell(3, 0) as u8, cell(5, 0) as u8];
    b.walls_left = [0, 0];

    let oracle = retrograde_solve(&b);
    for side in [0u8, 1] {
        let mut s = b;
        s.side = side;
        assert_eq!(
            oracle[sidx(s.pawn[0], s.pawn[1], side)],
            0,
            "blockade must be a draw for the independent solver too"
        );
        let (_, win) = race_solve(&s).unwrap();
        assert!(!win, "a blockade cycle must NEVER be reported as a proven win");
        assert_race_solve_matches_oracle(&s, &oracle);
        // Both wall-less => the policy still supplies the (draw-holding)
        // shuffle move rather than refusing: the game is fully determined.
        assert!(race_policy_move(&s).is_some());
    }

    // Rolling the shuffle out: no winner within the guard, and positions
    // REPEAT — the ABAB cycle is held safely instead of being "resolved".
    let mut s = b;
    s.side = 0;
    let (w, repeated) = race_rollout(&s, 120);
    assert_eq!(w, None, "nobody can win a mutual blockade");
    assert!(repeated, "the draw is held by repetition (ABAB shuffle)");
}

/// theory.md §7 #4: hzy_sigmoid's repetition/infinite-loop trap (2024-10-15).
/// White holds 2 walls, black 3 — far outside every exact-solver gate. The
/// solvers must REFUSE (fall through to search); a claimed proof in a
/// search-cycling position is precisely the class of bug the community's
/// repetition guards exist for.
#[test]
fn category4_corpus_repetition_trap_refused() {
    let s = corpus_repetition_trap();
    assert!(race_solve(&s).is_none(), "opponent holds walls: outside race_solve's domain");
    assert!(race_policy_move(&s).is_none());
    assert!(forced_win_move(&s).is_none(), "opp 3 walls: outside the prover's gate");
    let mut flipped = s;
    flipped.side = 1;
    assert!(race_solve(&flipped).is_none());
    assert!(forced_win_move(&flipped).is_none(), "opp 2 walls, but nothing provable here");
}

// ======================================================================== //
// Category 5 — mutual zugzwang
// ======================================================================== //

/// PURE-RACE mutual zugzwang: the tube with an ODD gap and equal distances
/// (d 6 vs 6). WHOEVER MOVES LOSES — advancing walks into the opponent's jump
/// parity, retreating loses ground until the board edge forces the advance.
/// This is so1c's BGA observation (2023-11-04: "both sides knew that the one
/// who moved first would lose") in its minimal form, and a direct
/// counterexample to naive rule 2: equal distances and the SIDE TO MOVE LOSES.
/// (In the pure pawn race zugzwang shows up as mover-loses rather than a draw;
/// the shuffle-DRAW variant needs wall threats — next test.)
#[test]
fn category5_pure_race_mutual_zugzwang_first_mover_loses() {
    let oracle = retrograde_solve(&tube());
    for side in [0u8, 1] {
        let mut s = tube();
        s.pawn = [cell(2, 4) as u8, cell(6, 4) as u8];
        s.side = side;
        s.walls_left = [0, 0];
        assert_eq!((dist(&s, 0), dist(&s, 1)), (6, 6));
        assert!(naive_mover_wins(&s), "naive rule 2 claims the mover wins...");
        let (_, win) = race_solve(&s).unwrap();
        assert!(!win, "...but this is mutual zugzwang: the mover LOSES (side {side})");
        assert_race_solve_matches_oracle(&s, &oracle);

        // Commit gates: while the mover holds walls, a not-won race must NOT
        // be committed to (the walls may rescue it — search decides)...
        let mut with_walls = s;
        with_walls.walls_left = if side == 0 { [2, 0] } else { [0, 2] };
        assert!(race_policy_move(&with_walls).is_none(), "unproven + walls in hand => search");
        // ...but with both reserves empty the game is fully determined and the
        // policy plays the best resistance.
        assert!(race_policy_move(&s).is_some());

        // Rollout confirms the verdict: the NON-mover converts the win.
        assert_eq!(race_rollout(&s, 300).0, Some(1 - side));
    }
}

/// theory.md §7 #1: kkyyaa's mutual-zugzwang shuffle DRAW (2026-06-06),
/// confirmed a draw by Ishtar. Both sides still hold one wall, so the draw is
/// carried by wall THREATS ("red closes behind them and wins") — outside both
/// exact solvers' domains. The required behavior is refusal on every axis:
///
///   * `race_solve`/`race_policy_move`: None (the mover's opponent holds a wall);
///   * `forced_win_move` black-to-move: None (gated: black's distance is 14);
///   * `forced_win_move` WHITE-to-move: None — this variant genuinely RUNS the
///     prover (white d=7 <= 8, opponent holds 1 wall, not behind), and the
///     AND-node wall replies must refute every pawn-only winning try. A claimed
///     proof here would be exactly the fortress/zugzwang bug class Titanium
///     iterated through (actions.md #2).
#[test]
fn category5_corpus_zugzwang_draw_solvers_refuse() {
    let s = corpus_zugzwang_draw(); // black to move, as found by self-play
    assert_eq!((dist(&s, 0), dist(&s, 1)), (7, 14), "decode check (pins the qf import)");
    assert!(race_solve(&s).is_none());
    assert!(race_policy_move(&s).is_none());
    assert!(forced_win_move(&s).is_none(), "black has no forced win in a drawn position");

    let mut w = s;
    w.side = 0;
    assert!(race_solve(&w).is_none());
    assert!(
        forced_win_move(&w).is_none(),
        "prover runs (d=7, opp 1 wall) and must NOT prove a win in the drawn fortress"
    );
}

// ======================================================================== //
// Corpus: the turn-77 head-on race where one wall flips the verdict
// ======================================================================== //

/// theory.md §8 "what?" (jobib. 2024-01-22, turn 77; realjecto: "white can do
/// better than draw" — WHITE wins). Black to move, black wall-less, white
/// holds ONE wall, pawns head-on adjacent. The PAWN-ONLY race is BLACK-won
/// (black's straight tempo jump over white), so:
///
///   * black to move (the real position): both solvers must REFUSE — the race
///     verdict would be wrong for the real game (white's wall wins it), and
///     the domain gate `opponent walls == 0` is exactly what protects us.
///     `forced_win_move`'s gates pass here (black d=5, white d=6), so the
///     prover genuinely runs and must fail against white's wall defense.
///   * white to move (variant): black is wall-less, so this IS `race_solve`'s
///     domain, and white's pawn-only jump race is a proven win the shortcut
///     may commit to (the unused wall only adds options).
#[test]
fn corpus_turn77_one_wall_flips_the_tempo_race() {
    let s = corpus_turn77(); // black to move
    assert_eq!((dist(&s, 0), dist(&s, 1)), (6, 5), "decode check (pins the qf import)");

    // Black to move: refusal on every axis.
    assert!(race_solve(&s).is_none(), "white holds a wall: outside race_solve's domain");
    assert!(race_policy_move(&s).is_none());
    assert!(
        forced_win_move(&s).is_none(),
        "black's jump race is refuted by white's wall — no proof may be claimed"
    );

    // White to move: exact pawn-race domain. White wins by jumping over black.
    let mut w = s;
    w.side = 0;
    let oracle = retrograde_solve(&w);
    let (mv, win) = race_solve(&w).unwrap();
    assert!(win, "white to move wins the pawn-only race");
    assert_eq!(after(&w, mv).pawn[0], cell(5, 6) as u8, "via the straight jump over black");
    assert_race_solve_matches_oracle(&w, &oracle);
    // The pawn-only game with BLACK to move is black-won (the jump goes the
    // other way) — pinning that the wall, not the race, is white's resource in
    // the real position above.
    assert_eq!(oracle[sidx(w.pawn[0], w.pawn[1], 1)], 1);
    // forced_win_move hands this domain over to race_solve entirely.
    assert!(forced_win_move(&w).is_none(), "opp 0 walls is race_solve's domain by gate");
}

// ======================================================================== //
// The prover vs 2 walls (its gate ceiling) — positive + gate checks
// ======================================================================== //

/// `forced_win_move` positive proof at its 2-wall gate ceiling: white two
/// steps from goal, black's pawn hopelessly far (d=7) but holding TWO walls.
/// Walls can only delay a near-goal pawn (+1 detour each at best) — the proof
/// must go through, and its move must be legal in the REAL position. Gate
/// checks: 0 opponent walls (race_solve's domain) and 3+ (never attempted)
/// both refuse regardless of how won the position is.
#[test]
fn forced_win_move_two_wall_proof_and_gates() {
    let mut s = pos((6, 4), (7, 0), 0, [5, 2]);
    let mv = forced_win_move(&s).expect("2 steps from goal vs 2 walls + far pawn: forced");
    let mut buf = MoveBuf::new();
    generate_all_moves(&s, &mut buf);
    assert!(buf.as_slice().contains(&mv), "proof move must be legal in the real position");

    s.walls_left = [5, 0];
    assert!(forced_win_move(&s).is_none(), "opp 0 walls: race_solve's domain");
    s.walls_left = [5, 3];
    assert!(forced_win_move(&s).is_none(), "opp 3+ walls: outside the gate, never attempted");
}

// ======================================================================== //
// Equivalence sweep: race_solve == independent retrograde solver
// ======================================================================== //

/// The broad cross-check behind all of the above: across four wall templates
/// (open board, tube, fortress, the turn-77 corpus walls), `race_solve`'s
/// verdict must equal the independent retrograde solver's on a deterministic
/// grid of pawn placements, and every returned move must be class-consistent.
/// This is the "set of shortest paths" requirement discharged exactly: both
/// solvers analyze the full game, so every jump/parity/fortress interaction in
/// these templates is covered, not just the hand-picked ones.
#[test]
fn race_solve_matches_independent_retrograde_solver() {
    let templates = [GameState::start(), tube(), fortress(), corpus_turn77()];
    let mut checked = 0usize;
    for template in &templates {
        let oracle = retrograde_solve(template);
        for p0 in (0u8..72).step_by(13) {
            for p1 in (9u8..81).step_by(13) {
                if p0 == p1 {
                    continue;
                }
                for stm in 0u8..2 {
                    let mut s = *template;
                    s.pawn = [p0, p1];
                    s.side = stm;
                    s.walls_left = [0, 0];
                    assert_race_solve_matches_oracle(&s, &oracle);
                    checked += 1;
                }
            }
        }
        // Plus the tight-interaction band: pawns within one row of each other
        // around mid-board (where every jump case lives).
        for c0 in 0u8..9 {
            for c1 in 0u8..9 {
                let p0 = cell(4, c0 as u32) as u8;
                let p1 = cell(5, c1 as u32) as u8;
                for stm in 0u8..2 {
                    let mut s = *template;
                    s.pawn = [p0, p1];
                    s.side = stm;
                    s.walls_left = [0, 0];
                    assert_race_solve_matches_oracle(&s, &oracle);
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 800, "sweep must actually cover the grid ({checked} states)");
}
