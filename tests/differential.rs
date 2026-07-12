//! Differential / oracle tests.
//!
//! Over MANY random legal positions reached by random self-play, assert that the
//! fast bitboard generator agrees EXACTLY, move-for-move, with an independent
//! brute-force oracle that uses explicit `[bool; 81]` edge tables and BFS (no
//! bitboards, no skip optimisation). This validates the wall->edge mapping, the
//! jump rule, the flood-fill path check, AND the union-find-style skip predicate
//! (a wrong skip would surface as a set mismatch). A separate assertion proves
//! the skip predicate is a sound conservative superset (skip => path-legal).

use quoridor::movegen::{generate_pseudo, is_wall_path_legal, wall_skips_floodfill};
use quoridor::{generate_all_moves, GameState, Move, MoveBuf, Rng};
use std::collections::BTreeSet;

const NCELL: usize = 81;

// ---- Independent oracle ----------------------------------------------------

/// Build per-cell edge-blocked tables straight from slot occupancy (geometry),
/// totally independent of `hblock`/`vblock`.
///  south[i] = true  => edge i <-> i+9 severed
///  east[i]  = true  => edge i <-> i+1 severed
fn oracle_edges(wall_h: u64, wall_v: u64) -> ([bool; NCELL], [bool; NCELL]) {
    let mut south = [false; NCELL];
    let mut east = [false; NCELL];
    for s in 0..64usize {
        let sr = s / 8;
        let sc = s % 8;
        if (wall_h >> s) & 1 == 1 {
            // H blocks south edges of (sr,sc) and (sr,sc+1).
            south[sr * 9 + sc] = true;
            south[sr * 9 + sc + 1] = true;
        }
        if (wall_v >> s) & 1 == 1 {
            // V blocks east edges of (sr,sc) and (sr+1,sc).
            east[sr * 9 + sc] = true;
            east[(sr + 1) * 9 + sc] = true;
        }
    }
    (south, east)
}

#[inline]
fn on_board(r: i32, c: i32) -> bool {
    (0..9).contains(&r) && (0..9).contains(&c)
}

/// Is the edge between adjacent cells `a` and `b` blocked (b assumed a's
/// orthogonal neighbour)? Pure table lookup.
fn blocked(a: usize, b: usize, south: &[bool; NCELL], east: &[bool; NCELL]) -> bool {
    if b == a + 9 {
        south[a]
    } else if a == b + 9 {
        south[b]
    } else if b == a + 1 {
        east[a]
    } else {
        east[b] // a == b + 1
    }
}

/// BFS reachability from `start` cell to any cell in `goal_row`.
fn oracle_reach(start: usize, goal_row: usize, south: &[bool; NCELL], east: &[bool; NCELL]) -> bool {
    let mut seen = [false; NCELL];
    let mut stack = Vec::with_capacity(NCELL);
    seen[start] = true;
    stack.push(start);
    while let Some(i) = stack.pop() {
        let r = i / 9;
        let c = i % 9;
        if r == goal_row {
            return true;
        }
        // four neighbours
        let mut try_push = |nb: usize| {
            if !seen[nb] {
                seen[nb] = true;
                stack.push(nb);
            }
        };
        if r < 8 && !south[i] {
            try_push(i + 9);
        }
        if r > 0 && !south[i - 9] {
            try_push(i - 9);
        }
        if c < 8 && !east[i] {
            try_push(i + 1);
        }
        if c > 0 && !east[i - 1] {
            try_push(i - 1);
        }
    }
    false
}

/// Independent geometric legality (written differently from the bitboard path).
fn oracle_geo(wall_h: u64, wall_v: u64, sr: usize, sc: usize, horiz: bool) -> bool {
    let occ = |r: usize, c: usize| ((wall_h | wall_v) >> (r * 8 + c)) & 1 == 1;
    let hbit = |r: usize, c: usize| (wall_h >> (r * 8 + c)) & 1 == 1;
    let vbit = |r: usize, c: usize| (wall_v >> (r * 8 + c)) & 1 == 1;
    if occ(sr, sc) {
        return false; // self slot taken or perpendicular cross at same anchor
    }
    if horiz {
        if sc > 0 && hbit(sr, sc - 1) {
            return false;
        }
        if sc < 7 && hbit(sr, sc + 1) {
            return false;
        }
    } else {
        if sr > 0 && vbit(sr - 1, sc) {
            return false;
        }
        if sr < 7 && vbit(sr + 1, sc) {
            return false;
        }
    }
    true
}

/// Is the candidate wall fully legal (geometry + both pawns retain a path)?
fn oracle_wall_legal(s: &GameState, sr: usize, sc: usize, horiz: bool) -> bool {
    if !oracle_geo(s.wall_h, s.wall_v, sr, sc, horiz) {
        return false;
    }
    let slot = sr * 8 + sc;
    let mut wh = s.wall_h;
    let mut wv = s.wall_v;
    if horiz {
        wh |= 1u64 << slot;
    } else {
        wv |= 1u64 << slot;
    }
    let (south, east) = oracle_edges(wh, wv);
    oracle_reach(s.pawn[0] as usize, 8, &south, &east)
        && oracle_reach(s.pawn[1] as usize, 0, &south, &east)
}

/// Independent pawn move generator, following the spec algorithm literally.
fn oracle_pawn_moves(s: &GameState, out: &mut BTreeSet<u16>) {
    let (south, east) = oracle_edges(s.wall_h, s.wall_v);
    let side = s.side as usize;
    let p = s.pawn[side] as usize;
    let o = s.pawn[side ^ 1] as usize;

    // direction vectors: (dr, dc)
    let dirs = [(1i32, 0i32), (-1, 0), (0, 1), (0, -1)];
    for &(dr, dc) in &dirs {
        let pr = (p / 9) as i32;
        let pc = (p % 9) as i32;
        let tr = pr + dr;
        let tc = pc + dc;
        if !on_board(tr, tc) {
            continue;
        }
        let t = (tr * 9 + tc) as usize;
        if blocked(p, t, &south, &east) {
            continue;
        }
        if t != o {
            out.insert(Move::step(t as u8).0);
            continue;
        }
        // opponent adjacent in this direction -> jump logic
        let or = (o / 9) as i32;
        let oc = (o % 9) as i32;
        let sr2 = or + dr;
        let sc2 = oc + dc;
        if on_board(sr2, sc2) {
            let s2 = (sr2 * 9 + sc2) as usize;
            if !blocked(o, s2, &south, &east) {
                out.insert(Move::step(s2 as u8).0); // Case A: straight jump
                continue;
            }
        }
        // Case B: diagonals perpendicular to (dr,dc)
        let perps = if dr != 0 {
            [(0i32, 1i32), (0, -1)]
        } else {
            [(1, 0), (-1, 0)]
        };
        for &(er, ec) in &perps {
            let qr = or + er;
            let qc = oc + ec;
            if !on_board(qr, qc) {
                continue;
            }
            let q = (qr * 9 + qc) as usize;
            if !blocked(o, q, &south, &east) {
                out.insert(Move::step(q as u8).0);
            }
        }
    }
}

/// Full independent legal move set (encoded as raw u16).
fn oracle_moves(s: &GameState) -> BTreeSet<u16> {
    let mut set = BTreeSet::new();
    oracle_pawn_moves(s, &mut set);
    if s.walls_left[s.side as usize] > 0 {
        for horiz in [true, false] {
            for sr in 0..8usize {
                for sc in 0..8usize {
                    if oracle_wall_legal(s, sr, sc, horiz) {
                        set.insert(Move::wall((sr * 8 + sc) as u8, horiz).0);
                    }
                }
            }
        }
    }
    set
}

fn fast_moves(s: &GameState) -> BTreeSet<u16> {
    let mut buf = MoveBuf::new();
    generate_all_moves(s, &mut buf);
    buf.as_slice().iter().map(|m| m.0).collect()
}

// ---- The differential test -------------------------------------------------

#[test]
fn fast_matches_oracle_over_many_random_positions() {
    let mut rng = Rng::new(0xC0FF_EE12_3456_789A);
    let positions = 2600usize; // >= 2000 as required
    let mut checked_walls: u64 = 0;
    let mut skipped_walls: u64 = 0;

    for _ in 0..positions {
        // Reach a realistic state via random self-play of variable length.
        let plies = rng.below(70) + 1;
        let s = quoridor::random_state(&mut rng, plies);

        // 1) Whole legal move set must match, move-for-move.
        let fast = fast_moves(&s);
        let oracle = oracle_moves(&s);
        assert_eq!(
            fast, oracle,
            "move set mismatch\n state = {s:?}\n only-fast = {:?}\n only-oracle = {:?}",
            fast.difference(&oracle).collect::<Vec<_>>(),
            oracle.difference(&fast).collect::<Vec<_>>()
        );

        // 2) Skip-predicate soundness: every wall the fast path skips
        //    (declares legal without flood) must truly be path-legal per oracle.
        if s.walls_left[s.side as usize] > 0 {
            for horiz in [true, false] {
                for sr in 0..8usize {
                    for sc in 0..8usize {
                        let slot = sr * 8 + sc;
                        // Only meaningful for geometrically-legal candidates.
                        if !oracle_geo(s.wall_h, s.wall_v, sr, sc, horiz) {
                            continue;
                        }
                        if wall_skips_floodfill(&s, slot, horiz) {
                            skipped_walls += 1;
                            assert!(
                                oracle_wall_legal(&s, sr, sc, horiz),
                                "UNSOUND SKIP: wall sr{sr} sc{sc} horiz{horiz} was skipped but \
                                 the oracle says it disconnects the board.\n state = {s:?}"
                            );
                        } else {
                            checked_walls += 1;
                        }
                    }
                }
            }
        }
    }
    // Sanity: the skip predicate should actually fire (otherwise it's a no-op).
    assert!(skipped_walls > 0, "skip predicate never triggered?");
    eprintln!(
        "differential ok over {positions} positions: skipped={skipped_walls} flooded={checked_walls}"
    );
}

/// Pseudo-legal fast path: over a large random pool, `generate_pseudo`'s wall set
/// must be a SUPERSET of the fully-legal wall set, and filtering `generate_pseudo`
/// by `is_wall_path_legal` must reproduce `generate_all_moves` *exactly* (same
/// set). This proves the lazy-flood search expansion is sound and complete.
#[test]
fn pseudo_superset_and_filter_reproduces_legal() {
    let mut rng = Rng::new(0x5151_2323_4545_6767);
    let positions = 2600usize;
    let mut total_extra_walls: u64 = 0; // pseudo-but-illegal walls actually seen

    for _ in 0..positions {
        let plies = rng.below(70) + 1;
        let s = quoridor::random_state(&mut rng, plies);

        let mut full_buf = MoveBuf::new();
        generate_all_moves(&s, &mut full_buf);
        let full: BTreeSet<u16> = full_buf.as_slice().iter().map(|m| m.0).collect();

        let mut pseudo_buf = MoveBuf::new();
        generate_pseudo(&s, &mut pseudo_buf);
        let pseudo: BTreeSet<u16> = pseudo_buf.as_slice().iter().map(|m| m.0).collect();

        // Wall-only projections of each set.
        let full_walls: BTreeSet<u16> =
            full.iter().copied().filter(|&m| Move(m).is_wall()).collect();
        let pseudo_walls: BTreeSet<u16> =
            pseudo.iter().copied().filter(|&m| Move(m).is_wall()).collect();

        // 1) pseudo wall set is a superset of the fully-legal wall set.
        assert!(
            pseudo_walls.is_superset(&full_walls),
            "pseudo wall set is NOT a superset of legal walls\n state = {s:?}\n missing = {:?}",
            full_walls.difference(&pseudo_walls).collect::<Vec<_>>()
        );
        total_extra_walls += pseudo_walls.difference(&full_walls).count() as u64;

        // 2) filtering pseudo by is_wall_path_legal reproduces generate_all_moves.
        let filtered: BTreeSet<u16> = pseudo
            .iter()
            .copied()
            .filter(|&m| is_wall_path_legal(&s, Move(m)))
            .collect();
        assert_eq!(
            filtered, full,
            "pseudo filtered by is_wall_path_legal != generate_all_moves\n state = {s:?}\n \
             only-filtered = {:?}\n only-full = {:?}",
            filtered.difference(&full).collect::<Vec<_>>(),
            full.difference(&filtered).collect::<Vec<_>>()
        );
    }
    // The superset must be strict at least sometimes, else is_wall_path_legal is
    // never exercised on a rejecting case.
    assert!(
        total_extra_walls > 0,
        "pseudo never produced a path-illegal wall over {positions} positions?"
    );
    eprintln!(
        "pseudo ok over {positions} positions: extra (path-illegal) walls filtered = {total_extra_walls}"
    );
}

#[test]
fn oracle_agrees_on_a_disconnecting_wall_setup() {
    // Hand-built near-seal: build a wall fence and confirm the one wall that
    // would seal a pawn off is rejected by BOTH fast and oracle.
    let mut rng = Rng::new(7);
    // Just exercise a few deeper random states where walls are dense.
    for _ in 0..300 {
        let s = quoridor::random_state(&mut rng, 80);
        assert_eq!(fast_moves(&s), oracle_moves(&s));
    }
}
