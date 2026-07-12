//! Wall geometry legality tests: parallel overlap, perpendicular crossing,
//! and the on-grid bound. Exercised through the public move generator.

use quoridor::bitboard::slot;
use quoridor::movegen::{geo_ok_h, geo_ok_v};
use quoridor::{generate_all_moves, GameState, MoveBuf, MoveKind};
use std::collections::BTreeSet;

/// Set of legal wall placements (slot, horiz) for the side to move.
fn legal_walls(s: &GameState) -> BTreeSet<(u8, bool)> {
    let mut buf = MoveBuf::new();
    generate_all_moves(s, &mut buf);
    let mut set = BTreeSet::new();
    for m in buf.as_slice() {
        if let MoveKind::Wall { slot, horiz } = m.kind() {
            set.insert((slot, horiz));
        }
    }
    set
}

#[test]
fn parallel_horizontal_overlap() {
    // Place H(3,3). Collinear H within distance<2 (cols 2,3,4 on row line 3)
    // are illegal; distance>=2 (cols 1,5) are legal; the crossing V(3,3) illegal.
    let mut s = GameState::start();
    s.setup_wall(slot(3, 3) as usize, true);
    let walls = legal_walls(&s);

    assert!(!walls.contains(&(slot(3, 3) as u8, true)), "self overlap");
    assert!(!walls.contains(&(slot(3, 2) as u8, true)), "left neighbour overlap");
    assert!(!walls.contains(&(slot(3, 4) as u8, true)), "right neighbour overlap");
    assert!(walls.contains(&(slot(3, 1) as u8, true)), "distance 2 left is fine");
    assert!(walls.contains(&(slot(3, 5) as u8, true)), "distance 2 right is fine");

    // Same-anchor crossing forbidden; different-row collinear allowed.
    assert!(!walls.contains(&(slot(3, 3) as u8, false)), "cross at same anchor");
    assert!(walls.contains(&(slot(4, 3) as u8, true)), "different row line, no conflict");
}

#[test]
fn parallel_vertical_overlap() {
    let mut s = GameState::start();
    s.setup_wall(slot(3, 3) as usize, false); // V(3,3)
    let walls = legal_walls(&s);

    assert!(!walls.contains(&(slot(3, 3) as u8, false)), "self overlap");
    assert!(!walls.contains(&(slot(2, 3) as u8, false)), "up neighbour overlap");
    assert!(!walls.contains(&(slot(4, 3) as u8, false)), "down neighbour overlap");
    assert!(walls.contains(&(slot(1, 3) as u8, false)), "distance 2 up is fine");
    assert!(walls.contains(&(slot(5, 3) as u8, false)), "distance 2 down is fine");

    assert!(!walls.contains(&(slot(3, 3) as u8, true)), "cross at same anchor");
}

#[test]
fn perpendicular_at_different_anchor_is_allowed() {
    // H(2,3) and V(3,3) at *different* anchors do not conflict.
    let mut s = GameState::start();
    s.setup_wall(slot(2, 3) as usize, true);
    let walls = legal_walls(&s);
    assert!(walls.contains(&(slot(3, 3) as u8, false)), "perp at different anchor ok");
    assert!(walls.contains(&(slot(3, 4) as u8, false)));
}

#[test]
fn all_128_placements_legal_at_start() {
    let s = GameState::start();
    let walls = legal_walls(&s);
    assert_eq!(walls.len(), 128, "every candidate is legal on the empty board");
    for slot in 0..64u8 {
        assert!(walls.contains(&(slot, true)));
        assert!(walls.contains(&(slot, false)));
    }
}

#[test]
fn no_walls_when_inventory_empty() {
    let mut s = GameState::start();
    s.walls_left[0] = 0;
    let walls = legal_walls(&s);
    assert!(walls.is_empty(), "0 walls left -> no placements");
}

#[test]
fn geo_helpers_respect_grid_bounds() {
    // Slots only ever range 0..63 (sr,sc in 0..7); the 0..7 bound already
    // encodes "no anchor extends off the board". Sanity check the helpers on a
    // fresh board: every slot is geometrically free.
    for s in 0..64usize {
        assert!(geo_ok_h(s, 0, 0));
        assert!(geo_ok_v(s, 0, 0));
    }
}
