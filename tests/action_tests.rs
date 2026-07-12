//! Phase 2.2 action-space tests (SPATIAL 209-space), exercising only the public
//! crate API.
//!
//! Covers the layout constants, the two Phase 2.2 done-criteria —
//!   1. the move<->index mapping is bijective over the legal move set, and
//!   2. the legal mask exactly matches the engine's legal list —
//! plus the AlphaZero-critical property that the canonical mask is invariant
//! under the role-swapped 180-degree dual (so the policy is position-symmetric).

use quoridor::{
    encode, generate_all_moves, index_to_move, legal_mask, move_to_index, random_state, GameState,
    Move, MoveBuf, Rng, ACTION_COUNT, H_WALL, H_WALL_BASE, OWN_PAWN, PAWN_ACTIONS, PLANE_SIZE,
    PLANE_W, V_WALL, V_WALL_BASE, WALL_SLOTS,
};

/// Collect the engine's legal moves for `s` into a plain `Vec`.
fn legal_moves(s: &GameState) -> Vec<Move> {
    let mut buf = MoveBuf::new();
    generate_all_moves(s, &mut buf);
    buf.as_slice().to_vec()
}

/// A fully movegen-consistent 180-degree dual of `s`: pawns/side/walls rotated
/// AND every wall re-placed through `setup_wall` so the edge boards and the live
/// union-find are rebuilt consistently (unlike the encoder-only dual, this one is
/// a legal board the move generator can run on). Rotation is an isomorphism, so
/// its legal move set is exactly the rotation of `s`'s legal set.
fn legal_dual(s: &GameState) -> GameState {
    let mut d = GameState::start(); // fresh BASE_PARENT/BASE_RANK, no walls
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

#[test]
fn layout_constants() {
    assert_eq!(PAWN_ACTIONS, 81);
    assert_eq!(WALL_SLOTS, 64);
    assert_eq!(H_WALL_BASE, 81);
    assert_eq!(V_WALL_BASE, 145);
    assert_eq!(ACTION_COUNT, 209);
}

#[test]
fn start_position_indices_are_explicit() {
    // Side 0 is the identity frame, so a pawn action's index IS its destination
    // cell: E -> 5, W -> 3, S -> 13.
    let s = GameState::start();
    assert_eq!(move_to_index(&s, Move::step(5)), 5); // E
    assert_eq!(move_to_index(&s, Move::step(3)), 3); // W
    assert_eq!(move_to_index(&s, Move::step(13)), 13); // S

    // Wall slot 0 of each orientation lands at the base of its block.
    assert_eq!(move_to_index(&s, Move::wall(0, true)), H_WALL_BASE);
    assert_eq!(move_to_index(&s, Move::wall(0, false)), V_WALL_BASE);
    assert_eq!(move_to_index(&s, Move::wall(63, true)), H_WALL_BASE + 63);
    assert_eq!(move_to_index(&s, Move::wall(63, false)), V_WALL_BASE + 63);
}

#[test]
fn pawn_round_trip_on_all_landing_cells() {
    // Center pawn: every landing cell (steps, straight jumps, diagonal jumps)
    // round-trips with index == canonical destination cell (side 0 = identity).
    let s = GameState::with_pawns(40, 0, 0); // own at (r4,c4)=40
    for dest in [31u8, 49, 41, 39, 22, 58, 42, 38, 32, 30, 50, 48] {
        let idx = dest as usize;
        assert_eq!(index_to_move(&s, idx), Some(Move::step(dest)), "idx {idx}");
        assert_eq!(move_to_index(&s, Move::step(dest)), idx, "dest {dest}");
    }
}

#[test]
fn side1_pawn_index_is_rotated_dest() {
    // Side 1's canonical frame is the 180-degree rotation: a P1 pawn move to
    // board cell d indexes at 80 - d, and decoding flips it back.
    let s = GameState::with_pawns(4, 40, 1); // P1 (the mover) at center
    for dest in [31u8, 49, 41, 39] {
        let idx = move_to_index(&s, Move::step(dest));
        assert_eq!(idx, 80 - dest as usize, "canonical index must be rotated");
        assert_eq!(index_to_move(&s, idx), Some(Move::step(dest)));
    }
}

#[test]
fn straight_jump_indexes_by_landing_cell() {
    // own at (4,4)=40, opp directly south at (5,4)=49, open board -> straight
    // jump lands on (6,4)=58 => action index 58.
    let s = GameState::with_pawns(40, 49, 0);
    let mut buf = MoveBuf::new();
    generate_all_moves(&s, &mut buf);
    let jump = buf
        .as_slice()
        .iter()
        .find(|m| !m.is_wall() && m.dest() == 58)
        .expect("straight jump south should be legal");
    assert_eq!(move_to_index(&s, *jump), 58);
}

#[test]
fn every_index_reconstructs() {
    // In the spatial space every pawn index is a real cell and every wall index
    // a real slot, so index_to_move is total (legality is the mask's job).
    for side in [0u8, 1] {
        let s = GameState::with_pawns(4, 76, side);
        for idx in 0..ACTION_COUNT {
            let m = index_to_move(&s, idx).expect("every index must reconstruct");
            if idx < PAWN_ACTIONS {
                assert!(!m.is_wall());
                let expect = if side == 0 { idx } else { 80 - idx };
                assert_eq!(m.dest() as usize, expect, "side {side} idx {idx}");
            } else {
                assert!(m.is_wall());
            }
        }
    }
}

#[test]
fn mapping_is_bijective_over_legal_moves() {
    // Done-criterion 1: over many positions (both sides), move->index is
    // injective and index->move inverts it exactly on the legal set.
    for &seed in &[1u64, 7, 42, 0xDEAD_BEEF, 0x9E37_79B9, 0xC0FFEE] {
        let mut rng = Rng::new(seed);
        for _ in 0..600 {
            let plies = rng.below(80);
            let s = random_state(&mut rng, plies);
            let moves = legal_moves(&s);

            let mut seen = [false; ACTION_COUNT];
            for &m in &moves {
                let idx = move_to_index(&s, m);
                assert!(idx < ACTION_COUNT);
                assert!(!seen[idx], "two legal moves collided on index {idx} in {s:?}");
                seen[idx] = true;
                assert_eq!(
                    index_to_move(&s, idx),
                    Some(m),
                    "round-trip failed for {m:?} (idx {idx}) in {s:?}"
                );
            }
        }
    }
}

#[test]
fn mask_exactly_matches_engine_legal_list() {
    // Done-criterion 2: the mask's set bits decode to precisely the engine's
    // legal move set — same count, same members.
    for &seed in &[3u64, 17, 99, 0xABCD_1234, 0x5151_5151] {
        let mut rng = Rng::new(seed);
        for _ in 0..600 {
            let plies = rng.below(80);
            let s = random_state(&mut rng, plies);
            let mut expected = legal_moves(&s);
            expected.sort();

            let mask = legal_mask(&s);
            assert_eq!(
                mask.iter().filter(|&&b| b).count(),
                expected.len(),
                "mask popcount != legal count in {s:?}"
            );
            let mut from_mask: Vec<Move> = (0..ACTION_COUNT)
                .filter(|&i| mask[i])
                .map(|i| index_to_move(&s, i).expect("set mask bit must decode"))
                .collect();
            from_mask.sort();
            assert_eq!(from_mask, expected, "mask set != legal set in {s:?}");
        }
    }
}

#[test]
fn action_frame_matches_encoder_frame_absolutely() {
    // The KEY CONTRACT: action.rs's canonical frame is the SAME absolute frame
    // as the encoder's, for BOTH sides (not merely a self-consistent involution).
    // We pin it directly against encode() so a unilateral side-convention flip in
    // either module is caught.
    for side in [0u8, 1] {
        // --- walls: an action's slot index (minus its base) is exactly the slot
        // whose encoder plane cell is lit. ---
        for &w in &[0usize, 5, 27, 62, 63] {
            for horiz in [true, false] {
                let mut s = GameState::with_pawns(4, 76, side);
                s.setup_wall(w, horiz);
                let t = encode(&s);
                let idx = move_to_index(&s, Move::wall(w as u8, horiz));
                let (base, plane) = if horiz {
                    (H_WALL_BASE, H_WALL)
                } else {
                    (V_WALL_BASE, V_WALL)
                };
                let canon_slot = idx - base;
                let (sr, sc) = (canon_slot / 8, canon_slot % 8);
                let cell = plane * PLANE_SIZE + sr * PLANE_W + sc;
                assert_eq!(
                    t[cell], 1.0,
                    "side {side}: encoder did not light action's canonical slot for wall {w} horiz={horiz}"
                );
                let lit = t[plane * PLANE_SIZE..plane * PLANE_SIZE + PLANE_SIZE]
                    .iter()
                    .filter(|&&x| x == 1.0)
                    .count();
                assert_eq!(lit, 1, "side {side}: exactly one wall expected lit");
            }
        }

        // --- pawns: a pawn action's index is a CANONICAL CELL in the encoder's
        // frame. De-canonicalizing it (same transform that placed OWN_PAWN's
        // one-hot) must recover the engine move's real destination, and the
        // one-hot itself must sit at the canonicalized mover cell. ---
        let mut rng = Rng::new(0x9009 ^ side as u64);
        for _ in 0..400 {
            let plies = rng.below(60);
            let mut s = random_state(&mut rng, plies);
            s.side = side; // force the perspective under test
            let t = encode(&s);
            let oc = (0..PLANE_SIZE)
                .find(|&i| t[OWN_PAWN * PLANE_SIZE + i] == 1.0)
                .expect("OWN_PAWN must be one-hot");
            let me = s.pawn[side as usize] as usize;
            let expect_oc = if side == 0 { me } else { 80 - me };
            assert_eq!(oc, expect_oc, "side {side}: OWN_PAWN one-hot off-frame");
            let mut buf = MoveBuf::new();
            generate_all_moves(&s, &mut buf);
            for &m in buf.as_slice() {
                if m.is_wall() {
                    continue;
                }
                let idx = move_to_index(&s, m);
                assert!(idx < PAWN_ACTIONS);
                let real = if side == 0 { idx } else { 80 - idx };
                assert_eq!(
                    real as u8,
                    m.dest(),
                    "side {side}: de-canonicalized action cell diverged from engine dest for {m:?}"
                );
            }
        }
    }
}

#[test]
fn canonical_mask_invariant_under_dual() {
    // AlphaZero-critical: the canonical action mask erases the 180-degree
    // role-swapped rotation, so a position and its legal dual share a mask.
    for &seed in &[2u64, 11, 64, 0xFEED_FACE, 0x1357_9BDF] {
        let mut rng = Rng::new(seed);
        for _ in 0..400 {
            let plies = rng.below(80);
            let s = random_state(&mut rng, plies);
            let d = legal_dual(&s);
            assert_eq!(
                legal_mask(&s),
                legal_mask(&d),
                "canonical mask differs between {s:?} and its dual {d:?}"
            );
        }
    }
}
