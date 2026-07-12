//! Phase 2.1 encoder tests (RICH-FEATURE 14-plane encoding), exercising only
//! the public crate API.
//!
//! Covers shape, the start position (including the new distance/path/legality
//! planes), pawn one-hotness, wall popcounts, and the Phase 2.1 done-criterion:
//! the canonical encoding is invariant under the role-swapped 180-degree dual,
//! so `encode(S) == encode(D(S))` exactly.

use quoridor::{
    encode, encode_into, random_state, GameState, Rng, DIST_DIFF, DIST_NORM, H_WALL, LEGAL_H,
    LEGAL_V, OPP_DIST, OPP_DIST_THREAT, OPP_PAWN, OPP_PATH, OPP_WALLS_LEFT, OWN_DIST,
    OWN_DIST_THREAT, OWN_PAWN, OWN_PATH, OWN_WALLS_LEFT, PLANES, PLANE_SIZE, PLANE_W,
    SIDE_TO_MOVE, TENSOR_LEN, V_WALL,
};

/// A fully movegen-legal role-swapped 180-degree dual of `s`: pawns/side/
/// inventories rotated AND every wall re-placed through `setup_wall`, so the
/// edge boards (`hblock`/`vblock`) and the union-find are rebuilt consistently.
/// The rich encoder READS those structures (distance fields, wall legality), so
/// unlike the original 7-plane encoder a fields-only overwrite is not enough.
fn dual(s: &GameState) -> GameState {
    let mut d = GameState::start();
    d.pawn = [80 - s.pawn[1], 80 - s.pawn[0]];
    d.side = 1 - s.side;
    d.walls_left = [s.walls_left[1], s.walls_left[0]];
    let mut h = s.wall_h;
    while h != 0 {
        let slot = h.trailing_zeros() as usize;
        d.setup_wall(63 - slot, true);
        h &= h - 1;
    }
    let mut v = s.wall_v;
    while v != 0 {
        let slot = v.trailing_zeros() as usize;
        d.setup_wall(63 - slot, false);
        v &= v - 1;
    }
    d
}

/// Slice of plane `p` within a tensor.
fn plane(t: &[f32], p: usize) -> &[f32] {
    &t[p * PLANE_SIZE..p * PLANE_SIZE + PLANE_SIZE]
}

#[test]
fn shape_is_1296() {
    assert_eq!(PLANES, 16);
    assert_eq!(TENSOR_LEN, 1296);
    let t = encode(&GameState::start());
    assert_eq!(t.len(), 1296);
}

#[test]
fn start_position_planes() {
    let t = encode(&GameState::start());

    // P0 (mover) at cell 4, P1 at cell 76.
    assert_eq!(plane(&t, OWN_PAWN)[4], 1.0);
    assert_eq!(plane(&t, OPP_PAWN)[76], 1.0);

    // Both inventories full: 10/10 = 1.0 everywhere.
    assert!(plane(&t, OWN_WALLS_LEFT).iter().all(|&x| x == 1.0));
    assert!(plane(&t, OPP_WALLS_LEFT).iter().all(|&x| x == 1.0));

    // Side-to-move is the constant 1.0 plane.
    assert!(plane(&t, SIDE_TO_MOVE).iter().all(|&x| x == 1.0));

    // No walls placed yet.
    assert!(plane(&t, H_WALL).iter().all(|&x| x == 0.0));
    assert!(plane(&t, V_WALL).iter().all(|&x| x == 0.0));
}

#[test]
fn start_position_rich_planes() {
    let t = encode(&GameState::start());

    // Distance fields on the unwalled board: own goal is canonical row 8, so
    // dist((r,c) -> goal) = 8 - r; opp goal is row 0, dist = r.
    for r in 0..9usize {
        for c in 0..9usize {
            let i = r * PLANE_W + c;
            let own_expect = (8 - r) as f32 / DIST_NORM;
            let opp_expect = r as f32 / DIST_NORM;
            assert_eq!(plane(&t, OWN_DIST)[i], own_expect, "OWN_DIST at ({r},{c})");
            assert_eq!(plane(&t, OPP_DIST)[i], opp_expect, "OPP_DIST at ({r},{c})");
        }
    }

    // Shortest-path masks: on the unwalled board the mover's shortest paths
    // from (0,4) to row 8 are exactly the e-file (col 4) — any sideways step
    // adds 2 to the total. Symmetrically for the opponent from (8,4) to row 0.
    for r in 0..9usize {
        for c in 0..9usize {
            let i = r * PLANE_W + c;
            let on = if c == 4 { 1.0 } else { 0.0 };
            assert_eq!(plane(&t, OWN_PATH)[i], on, "OWN_PATH at ({r},{c})");
            assert_eq!(plane(&t, OPP_PATH)[i], on, "OPP_PATH at ({r},{c})");
        }
    }

    // Every wall placement is geometrically legal at the start: all 64 slots lit
    // per orientation (top-left 8x8), row/col 8 zero.
    for p in [LEGAL_H, LEGAL_V] {
        let lit = plane(&t, p).iter().filter(|&&x| x == 1.0).count();
        assert_eq!(lit, 64, "plane {p} must have all 64 slots legal at start");
        for r in 0..9usize {
            assert_eq!(plane(&t, p)[r * PLANE_W + 8], 0.0, "col 8 must stay zero");
        }
        for c in 0..9usize {
            assert_eq!(plane(&t, p)[8 * PLANE_W + c], 0.0, "row 8 must stay zero");
        }
    }

    // Symmetric race at the start: differential 0 everywhere.
    assert!(plane(&t, DIST_DIFF).iter().all(|&x| x == 0.0));

    // Threat fields dominate the base fields pointwise (a wall can only
    // lengthen paths) and strictly exceed them somewhere at the start (some
    // legal wall delays the e-file march).
    for (tp, bp) in [(OWN_DIST_THREAT, OWN_DIST), (OPP_DIST_THREAT, OPP_DIST)] {
        let th = plane(&t, tp);
        let ba = plane(&t, bp);
        assert!(th.iter().zip(ba).all(|(a, b)| a >= b), "threat must dominate base");
        assert!(th.iter().zip(ba).any(|(a, b)| a > b), "some wall must threaten at start");
    }
}

#[test]
fn dist_diff_tracks_race_lead() {
    // P0 (mover) at (6,4) => d_own = 2; P1 at (4,0) => d_opp (to row 0) = 4.
    let s = GameState::with_pawns(6 * 9 + 4, 4 * 9, 0);
    let t = encode(&s);
    let expect = (4.0 - 2.0) / DIST_NORM;
    assert!(plane(&t, DIST_DIFF).iter().all(|&x| (x - expect).abs() < 1e-6));

    // Own-pawn cell of OWN_DIST reads the mover's own distance.
    assert_eq!(plane(&t, OWN_DIST)[6 * PLANE_W + 4], 2.0 / DIST_NORM);
}

#[test]
fn walls_reshape_distance_and_legality_planes() {
    // An H wall at slot (7,4) blocks the south edges of (7,4)/(7,5): the
    // mover's OWN_DIST at (7,4) must lengthen from 1/20 to >= 2/20, the
    // occupied H slot must vanish from LEGAL_H, and the same-center crossing V
    // slot from LEGAL_V.
    let mut s = GameState::with_pawns(7 * 9 + 4, 0, 0);
    let t0 = encode(&s);
    assert_eq!(plane(&t0, OWN_DIST)[7 * PLANE_W + 4], 1.0 / DIST_NORM);

    s.setup_wall(7 * 8 + 4, true);
    let t = encode(&s);
    assert!(
        plane(&t, OWN_DIST)[7 * PLANE_W + 4] >= 2.0 / DIST_NORM,
        "wall must lengthen the mover's distance at (7,4)"
    );
    assert_eq!(plane(&t, LEGAL_H)[7 * PLANE_W + 4], 0.0, "occupied H slot");
    assert_eq!(plane(&t, LEGAL_V)[7 * PLANE_W + 4], 0.0, "crossing V slot");
    assert_eq!(plane(&t, LEGAL_H)[0], 1.0, "distant slot must stay legal");
}

#[test]
fn pawn_planes_are_one_hot() {
    let mut rng = Rng::new(0xC0FFEE);
    for _ in 0..500 {
        let plies = rng.below(60);
        let s = random_state(&mut rng, plies);
        let t = encode(&s);
        for p in [OWN_PAWN, OPP_PAWN] {
            let ones = plane(&t, p).iter().filter(|&&x| x == 1.0).count();
            let zeros = plane(&t, p).iter().filter(|&&x| x == 0.0).count();
            assert_eq!(ones, 1, "plane {p} must have exactly one 1.0");
            assert_eq!(zeros, 80, "plane {p} must have exactly 80 zeros");
        }
    }
}

#[test]
fn wall_plane_popcounts_match_boards() {
    let mut rng = Rng::new(0x1234_5678);
    for _ in 0..500 {
        let plies = rng.below(80);
        let s = random_state(&mut rng, plies);
        let t = encode(&s);
        // reverse_bits preserves popcount, so the raw board counts suffice.
        let h_ones = plane(&t, H_WALL).iter().filter(|&&x| x == 1.0).count();
        let v_ones = plane(&t, V_WALL).iter().filter(|&&x| x == 1.0).count();
        assert_eq!(h_ones as u32, s.wall_h.count_ones());
        assert_eq!(v_ones as u32, s.wall_v.count_ones());
    }
}

#[test]
fn canonical_symmetry_holds() {
    // The Phase 2.1 done-criterion: encode(S) == encode(D(S)) exactly, across
    // many positions and both starting sides — now over ALL 14 planes, so the
    // distance/path/legality features must also be rotation-covariant.
    for &seed in &[1u64, 7, 42, 0xDEAD_BEEF, 0x9E37_79B9] {
        let mut rng = Rng::new(seed);
        for _ in 0..400 {
            let plies = rng.below(80);
            let s = random_state(&mut rng, plies);
            let d = dual(&s);
            let a = encode(&s);
            let b = encode(&d);
            assert_eq!(a, b, "encode mismatch for {s:?} vs its dual");
        }
    }
}

#[test]
#[should_panic]
fn encode_into_rejects_wrong_length() {
    let mut buf = [0.0f32; TENSOR_LEN - 1];
    encode_into(&GameState::start(), &mut buf);
}
