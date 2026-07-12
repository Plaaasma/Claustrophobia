//! Action space + move<->index mapping (Phase 2.2; SPATIAL rework 2026-07-02).
//!
//! A fixed-size action vector of [`ACTION_COUNT`] = 209 slots:
//!   * `0..81`    — 81 pawn **destination cells** (canonical frame, row-major),
//!   * `81..145`  — 64 horizontal wall slots,
//!   * `145..209` — 64 vertical wall slots.
//!
//! Everything is expressed in the **canonical, side-to-move frame** — the exact
//! frame [`crate::encode`] writes its tensor in — so a policy logit at action
//! index `i` lines up with the board the network actually sees.
//!
//! ## Why destination cells (the spatial rework)
//! The original space used 12 position-independent pawn *directions*. Destination
//! cells are the geometry a **convolutional policy head** speaks natively: the
//! pawn block is literally a 9x9 logit plane and the wall blocks are 8x8 planes,
//! so a 1x1-conv head maps board features to move logits at the SAME spatial
//! location — policy gradients land on board coordinates instead of being
//! shuffled through a flat FC. A legal pawn move is fully determined by its
//! landing cell (steps, straight jumps and diagonal jumps land on distinct
//! cells), so the mapping stays a bijection over the legal set.
//!
//! Canonicalization for `side == 1` is the role-swapped 180-degree rotation used
//! by the encoder: cell `c -> 80 - c` and wall slot `s -> 63 - s` (which is
//! exactly `reverse_bits` on the slot lane). Wall orientation is **preserved**
//! under a 180-degree rotation — only the slot index flips, never the H/V
//! channel. For `side == 0` the canonical frame is the identity.

use crate::{generate_all_moves, GameState, Move, MoveBuf};

/// Number of pawn-destination action slots (one per board cell, canonical frame).
pub const PAWN_ACTIONS: usize = 81;
/// Wall slots per orientation (the 8x8 interior grid).
pub const WALL_SLOTS: usize = 64;
/// First action index of the horizontal-wall block.
pub const H_WALL_BASE: usize = PAWN_ACTIONS; // 81
/// First action index of the vertical-wall block.
pub const V_WALL_BASE: usize = PAWN_ACTIONS + WALL_SLOTS; // 145
/// Total action-vector length (`81 + 64 + 64`).
pub const ACTION_COUNT: usize = PAWN_ACTIONS + 2 * WALL_SLOTS; // 209

/// Left-right mirror of a canonical action index, a self-inverse permutation over
/// `0..ACTION_COUNT`.
///
/// This is the board's *only* symmetry: a left-right reflection of the canonical
/// frame (`col -> 8 - col` on cells, `sc -> 7 - sc` on wall slots; rows and wall
/// orientation untouched). A pawn destination `r*9 + c` maps to `r*9 + (8 - c)`;
/// a wall slot `s = sr*8 + sc` maps to `sr*8 + (7 - sc) == s ^ 7` within its H
/// or V block (XOR-7 flips only the low 3 bits `sc`, leaving `sr = s >> 3`
/// intact and the result in `0..64`).
///
/// Note this is the left-right reflection, NOT the 180-degree rotation `63 - s`
/// used for `side == 1` canonicalization — those are different symmetries.
#[inline]
pub fn mirror_action(idx: usize) -> usize {
    debug_assert!(idx < ACTION_COUNT);
    if idx < PAWN_ACTIONS {
        let r = idx / 9;
        let c = idx % 9;
        r * 9 + (8 - c)
    } else if idx < V_WALL_BASE {
        H_WALL_BASE + ((idx - H_WALL_BASE) ^ 7)
    } else {
        V_WALL_BASE + ((idx - V_WALL_BASE) ^ 7)
    }
}

/// 180-degree cell rotation `(r,c) -> (8-r, 8-c)`, i.e. `c -> 80 - c`.
#[inline]
fn flip_cell(c: u8) -> u8 {
    80 - c
}

/// 180-degree wall-slot rotation `s -> 63 - s` (== `reverse_bits` on the slot
/// lane). Derivation: a wall through posts on grid line maps under
/// `(gr,gc) -> (9-gr, 9-gc)`, which sends slot `(sr,sc)` to `(7-sr, 7-sc)` for
/// both orientations, i.e. `sr*8+sc -> 63 - (sr*8+sc)`.
#[inline]
fn flip_slot(s: usize) -> usize {
    63 - s
}

/// Map a **legal** [`Move`] to its canonical action index in `0..ACTION_COUNT`.
///
/// Total over the engine's legal move set: every pawn move indexes by its
/// canonical landing cell, every wall by its canonical slot.
#[inline]
pub fn move_to_index(state: &GameState, mv: Move) -> usize {
    if mv.is_wall() {
        let cs = if state.side == 0 {
            mv.slot()
        } else {
            flip_slot(mv.slot())
        };
        if mv.horiz() {
            H_WALL_BASE + cs
        } else {
            V_WALL_BASE + cs
        }
    } else {
        let dest = if state.side == 0 {
            mv.dest()
        } else {
            flip_cell(mv.dest())
        };
        dest as usize
    }
}

/// Reconstruct the engine [`Move`] for a canonical action `idx`. Every index is
/// structurally reconstructable (each pawn index is a real board cell, each wall
/// index a real slot), so this returns `Some` for all `idx < ACTION_COUNT`; the
/// `Option` shape is kept for caller stability. This is the exact inverse of
/// [`move_to_index`] over the legal set: for every legal move `m`,
/// `index_to_move(state, move_to_index(state, m)) == Some(m)`.
///
/// Note: a `Some(_)` result is *reconstructable*, not necessarily *legal* (e.g.
/// a pawn "destination" three rows away). Use [`legal_mask`] to know which
/// actions are actually playable.
#[inline]
pub fn index_to_move(state: &GameState, idx: usize) -> Option<Move> {
    debug_assert!(idx < ACTION_COUNT);
    if idx < PAWN_ACTIONS {
        let dest_canon = idx as u8;
        let dest = if state.side == 0 {
            dest_canon
        } else {
            flip_cell(dest_canon)
        };
        Some(Move::step(dest))
    } else if idx < V_WALL_BASE {
        let cs = idx - H_WALL_BASE;
        let s = if state.side == 0 { cs } else { flip_slot(cs) };
        Some(Move::wall(s as u8, true))
    } else {
        let cs = idx - V_WALL_BASE;
        let s = if state.side == 0 { cs } else { flip_slot(cs) };
        Some(Move::wall(s as u8, false))
    }
}

/// Write the legal-action mask for `state` into `out`: `out[i] == true` iff some
/// engine-legal move maps to action index `i`. `out` is fully overwritten. By
/// construction `out.iter().filter(|&&b| b).count()` equals the engine's legal
/// move count, and decoding each set bit with [`index_to_move`] recovers exactly
/// that legal set.
pub fn legal_mask_into(state: &GameState, out: &mut [bool; ACTION_COUNT]) {
    *out = [false; ACTION_COUNT];
    let mut buf = MoveBuf::new();
    generate_all_moves(state, &mut buf);
    for &m in buf.as_slice() {
        out[move_to_index(state, m)] = true;
    }
}

/// Owned-array convenience wrapper over [`legal_mask_into`].
#[inline]
pub fn legal_mask(state: &GameState) -> [bool; ACTION_COUNT] {
    let mut out = [false; ACTION_COUNT];
    legal_mask_into(state, &mut out);
    out
}
