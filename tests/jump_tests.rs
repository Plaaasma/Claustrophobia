//! Unit tests for every pawn jump / diagonal scenario from the spec.

use quoridor::bitboard::{cell, slot};
use quoridor::{generate_all_moves, GameState, MoveBuf};

/// Sorted destinations of all pawn (non-wall) moves for the side to move.
fn pawn_dests(s: &GameState) -> Vec<u8> {
    let mut buf = MoveBuf::new();
    generate_all_moves(s, &mut buf);
    let mut v: Vec<u8> = buf
        .as_slice()
        .iter()
        .filter(|m| !m.is_wall())
        .map(|m| m.dest())
        .collect();
    v.sort();
    v
}

#[test]
fn straight_jump_when_clear() {
    // P0 at (4,4)=40, P1 directly south at (5,4)=49. Straight jump lands (6,4)=58.
    let s = GameState::with_pawns(cell(4, 4) as u8, cell(5, 4) as u8, 0);
    let d = pawn_dests(&s);
    // N=(3,4)=31, E=(4,5)=41, W=(4,3)=39, jump S->(6,4)=58. NO diagonals, NO landing on opponent.
    assert_eq!(d, vec![31, 39, 41, 58]);
    assert!(!d.contains(&49), "must not land on opponent");
}

#[test]
fn jump_blocked_by_wall_behind_gives_two_diagonals() {
    // P0 at (4,4)=40, P1 at (5,4)=49. Wall behind P1 blocks 49->58.
    // H(5,4) blocks south edges of cells (5,4)=49 and (5,5)=50.
    let mut s = GameState::with_pawns(cell(4, 4) as u8, cell(5, 4) as u8, 0);
    s.setup_wall(slot(5, 4) as usize, true);
    let d = pawn_dests(&s);
    // Straight 58 gone; diagonals (5,3)=48 and (5,5)=50 appear. Plus N=31,E=41,W=39.
    assert!(d.contains(&48), "west diagonal");
    assert!(d.contains(&50), "east diagonal");
    assert!(!d.contains(&58), "straight jump must be blocked");
    assert!(!d.contains(&49), "never land on opponent");
    assert_eq!(d, vec![31, 39, 41, 48, 50]);
}

#[test]
fn jump_blocked_by_board_edge_gives_diagonals() {
    // P0 at (7,4)=67, P1 at (8,4)=76 on the far edge. Straight 85 is off-board.
    let s = GameState::with_pawns(cell(7, 4) as u8, cell(8, 4) as u8, 0);
    let d = pawn_dests(&s);
    // Diagonals (8,3)=75 and (8,5)=77. Plus N=(6,4)=58, E=(7,5)=68, W=(7,3)=66.
    assert!(d.contains(&75), "west diagonal");
    assert!(d.contains(&77), "east diagonal");
    assert_eq!(d, vec![58, 66, 68, 75, 77]);
}

#[test]
fn diagonal_blocked_by_perpendicular_wall() {
    // P0 at (7,4)=67, P1 at (8,4)=76 (edge -> diagonals). Block the east diagonal
    // by walling the (8,4)|(8,5) edge with V(7,4): vblock on cells (7,4) and (8,4).
    let mut s = GameState::with_pawns(cell(7, 4) as u8, cell(8, 4) as u8, 0);
    s.setup_wall(slot(7, 4) as usize, false);
    let d = pawn_dests(&s);
    // East diagonal (8,5)=77 removed; west diagonal (8,3)=75 remains.
    assert!(d.contains(&75), "west diagonal still legal");
    assert!(!d.contains(&77), "east diagonal blocked by side wall");
}

#[test]
fn wall_on_p_o_edge_voids_entire_jump() {
    // P0 at (4,4)=40, P1 at (5,4)=49, but a wall sits on the P|O edge (40->49).
    // H(4,4) blocks south edges of (4,4)=40 and (4,5)=41.
    let mut s = GameState::with_pawns(cell(4, 4) as u8, cell(5, 4) as u8, 0);
    s.setup_wall(slot(4, 4) as usize, true);
    let d = pawn_dests(&s);
    // S direction is dead: no jump (58), no diagonals (48/50), never land on 49.
    assert!(!d.contains(&49));
    assert!(!d.contains(&58));
    assert!(!d.contains(&48));
    assert!(!d.contains(&50));
    // Remaining: N=(3,4)=31, W=(4,3)=39 (E=(4,5)=41 is blocked? no, only south of 40/41).
    assert!(d.contains(&31));
    assert!(d.contains(&39));
    assert!(d.contains(&41));
}

#[test]
fn corner_jump_can_leave_one_diagonal_only() {
    // P0 at (7,0)=63, P1 at (8,0)=72 (bottom-left corner edge). Straight off-board.
    // West diagonal would be (8,-1) off-board; only east diagonal (8,1)=73 legal.
    let s = GameState::with_pawns(cell(7, 0) as u8, cell(8, 0) as u8, 0);
    let d = pawn_dests(&s);
    assert!(d.contains(&73), "east diagonal");
    // (8,-1) does not exist; west diagonal absent.
    assert!(!d.contains(&71)); // (7,8) would be the wrap target -- must NOT appear
    // Other moves: N=(6,0)=54, E=(7,1)=64. W=(7,-1) off-board.
    assert_eq!(d, vec![54, 64, 73]);
}

#[test]
fn opponent_to_move_jumps_too() {
    // Symmetry: P1 to move, P0 adjacent. P1 at (4,4)=40, P0 at (3,4)=31, side=1.
    // P1 moving N hits P0; straight jump to (2,4)=22.
    let s = GameState::with_pawns(cell(3, 4) as u8, cell(4, 4) as u8, 1);
    let d = pawn_dests(&s);
    assert!(d.contains(&22), "P1 straight jump north");
    assert!(!d.contains(&31), "never land on opponent");
}
