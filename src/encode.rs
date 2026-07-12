//! State -> tensor encoding (Phase 2.1; RICH-FEATURE rework 2026-07-02).
//!
//! Encodes a [`GameState`] into a fixed-length `f32` plane stack suitable for a
//! neural-network policy/value head. The encoding is *canonical*: it is always
//! written from the **side-to-move's** perspective, so a position and its
//! role-swapped 180-degree dual produce a bit-identical tensor. Concretely, when
//! `side == 1` the board is rotated 180 degrees (cell `c -> 80 - c`, wall slot
//! `s -> 63 - s == u64::reverse_bits`) and the two players' roles are swapped, so
//! the mover always faces "row 8" as its goal.
//!
//! ## The rich feature set (planes 7..14)
//! Quoridor strategy is entirely about SHORTEST PATHS through the wall graph and
//! how walls perturb them — exactly the computation a small conv stack spends
//! most of its capacity approximating. These planes hand the network the exact
//! answers (all engine-exact, all cheap), so its capacity goes to *judgment*
//! (wall economy, race tempo, cage geometry) instead of BFS emulation:
//!
//! * **Distance fields** ([`OWN_DIST`], [`OPP_DIST`]): per-cell shortest-path
//!   distance to each player's goal row through the current walls — the value
//!   surface of the race. A wall's true delay shows up as a gradient
//!   discontinuity in the field.
//! * **Shortest-path masks** ([`OWN_PATH`], [`OPP_PATH`]): the cells lying on at
//!   least one shortest path from each pawn — where the race actually happens
//!   and where a blocking wall actually bites.
//! * **Legal-wall planes** ([`LEGAL_H`], [`LEGAL_V`]): the exact geometric wall
//!   legality (overlap + crossing + path rule) for each slot, independent of the
//!   mover's reserve (the reserve is planes 4/5). The policy's wall logits sit
//!   on these same slots.
//! * **Distance differential** ([`DIST_DIFF`]): `(d_opp - d_own)/DIST_NORM`
//!   broadcast — the scalar every Quoridor eval starts from, fed directly so the
//!   value head doesn't have to rediscover it.
//!
//! Layout is CHW (channel-major): [`PLANES`] planes, each [`PLANE_H`]x[`PLANE_W`]
//! cells in row-major order, so `flat = plane * PLANE_SIZE + row * PLANE_W + col`.

use crate::bitboard::{flood_step, HMASK, VMASK};
use crate::{generate_pseudo, is_wall_path_legal, GameState, MoveBuf, GOAL, START_WALLS};

/// Number of feature planes.
pub const PLANES: usize = 16;
/// Plane width (board columns).
pub const PLANE_W: usize = 9;
/// Plane height (board rows).
pub const PLANE_H: usize = 9;
/// Cells per plane (`PLANE_W * PLANE_H`).
pub const PLANE_SIZE: usize = PLANE_W * PLANE_H;
/// Total encoded length (`PLANES * PLANE_SIZE` = 1296).
pub const TENSOR_LEN: usize = PLANES * PLANE_SIZE;

/// Plane 0: one-hot mover pawn.
pub const OWN_PAWN: usize = 0;
/// Plane 1: one-hot opponent pawn.
pub const OPP_PAWN: usize = 1;
/// Plane 2: horizontal wall slots (top-left 8x8; row 8 / col 8 stay zero).
pub const H_WALL: usize = 2;
/// Plane 3: vertical wall slots (top-left 8x8; row 8 / col 8 stay zero).
pub const V_WALL: usize = 3;
/// Plane 4: mover's walls remaining, normalized by [`START_WALLS`] (constant).
pub const OWN_WALLS_LEFT: usize = 4;
/// Plane 5: opponent's walls remaining, normalized by [`START_WALLS`] (constant).
pub const OPP_WALLS_LEFT: usize = 5;
/// Plane 6: side-to-move flag, constant `1.0` (canonical mover is always "to move").
pub const SIDE_TO_MOVE: usize = 6;
/// Plane 7: per-cell shortest-path distance to the MOVER's goal row (canonical
/// row 8) through the current walls, `min(d, DIST_NORM)/DIST_NORM`; unreachable
/// cells saturate at `1.0`.
pub const OWN_DIST: usize = 7;
/// Plane 8: per-cell distance to the OPPONENT's goal row (canonical row 0),
/// same normalization as [`OWN_DIST`].
pub const OPP_DIST: usize = 8;
/// Plane 9: one-hot mask of cells on at least one of the MOVER's shortest
/// pawn->goal paths.
pub const OWN_PATH: usize = 9;
/// Plane 10: one-hot mask of cells on at least one of the OPPONENT's shortest
/// pawn->goal paths.
pub const OPP_PATH: usize = 10;
/// Plane 11: geometrically legal horizontal wall slots (overlap + crossing +
/// path rule; reserve-independent). Top-left 8x8, like [`H_WALL`].
pub const LEGAL_H: usize = 11;
/// Plane 12: geometrically legal vertical wall slots, like [`LEGAL_H`].
pub const LEGAL_V: usize = 12;
/// Plane 13: `(d_opp - d_own) / DIST_NORM` clamped to `[-1, 1]`, broadcast
/// (positive = mover ahead in the race).
pub const DIST_DIFF: usize = 13;
/// Plane 14: WALL-IMPACT threat field — the MOVER's per-cell distance under
/// the POINTWISE-WORST single legal path-cutting wall (elementwise max over
/// candidate wall fields, floored at [`OWN_DIST`]): exact one-ply wall
/// lookahead, symmetric by construction. Equals [`OWN_DIST`] when no wall can
/// delay.
pub const OWN_DIST_THREAT: usize = 14;
/// Plane 15: the OPPONENT's threat field, same construction.
pub const OPP_DIST_THREAT: usize = 15;

/// Distance-normalization constant for [`OWN_DIST`]/[`OPP_DIST`]/[`DIST_DIFF`].
/// The unwalled board diameter is 16; walled detours beyond 20 are rare and
/// saturate harmlessly.
pub const DIST_NORM: f32 = 20.0;

/// Per-cell BFS distances from a source bitmask through the wall graph: level
/// `d` of a frontier flood. `u8::MAX` = unreachable (sealed region). Movement
/// edges are symmetric (a wall blocks both directions), so flooding FROM a goal
/// set yields exact dist(cell -> goal) for every cell.
fn dist_field(source: u128, hblock: u128, vblock: u128) -> [u8; 81] {
    let mut dist = [u8::MAX; 81];
    let mut visited = source;
    let mut frontier = source;
    let mut d: u8 = 0;
    while frontier != 0 {
        let mut f = frontier;
        while f != 0 {
            let c = f.trailing_zeros() as usize;
            dist[c] = d;
            f &= f - 1;
        }
        let grown = flood_step(visited, hblock, vblock);
        frontier = grown & !visited;
        visited = grown;
        d = d.saturating_add(1);
    }
    dist
}

/// Encode `state` into `out` (CHW, length [`TENSOR_LEN`]). The buffer is zeroed
/// first, then filled. Panics if `out.len() != TENSOR_LEN`.
///
/// The encoding is taken from the side-to-move's perspective: for `side == 1`
/// the board is rotated 180 degrees and the player roles are swapped, so the
/// mover always pushes toward "row 8". See the module docs for the rationale.
pub fn encode_into(state: &GameState, out: &mut [f32]) {
    assert_eq!(out.len(), TENSOR_LEN);
    for v in out.iter_mut() {
        *v = 0.0;
    }

    let me = state.side as usize;
    let opp = 1 - me;

    // Canonical cell/slot transforms: identity for side 0, 180-degree rotation
    // for side 1 (roles swapped so "own" is always the mover).
    let side = state.side;
    let cell_at = move |plane: usize, c: u8| -> usize {
        let cc = if side == 0 { c as usize } else { 80 - c as usize };
        plane * PLANE_SIZE + cc
    };
    let slot_at = move |plane: usize, s: usize| -> usize {
        let cs = if side == 0 { s } else { 63 - s };
        plane * PLANE_SIZE + (cs / 8) * PLANE_W + (cs % 8)
    };

    // Planes 0/1: one-hot pawns.
    out[cell_at(OWN_PAWN, state.pawn[me])] = 1.0;
    out[cell_at(OPP_PAWN, state.pawn[opp])] = 1.0;

    // Planes 2/3: wall-slot occupancy.
    let mut h = state.wall_h;
    while h != 0 {
        let s = h.trailing_zeros() as usize;
        out[slot_at(H_WALL, s)] = 1.0;
        h &= h - 1;
    }
    let mut v = state.wall_v;
    while v != 0 {
        let s = v.trailing_zeros() as usize;
        out[slot_at(V_WALL, s)] = 1.0;
        v &= v - 1;
    }

    // Planes 4/5: wall inventories, broadcast as a constant plane.
    let norm = START_WALLS as f32;
    let own_val = state.walls_left[me] as f32 / norm;
    let opp_val = state.walls_left[opp] as f32 / norm;
    out[OWN_WALLS_LEFT * PLANE_SIZE..(OWN_WALLS_LEFT + 1) * PLANE_SIZE].fill(own_val);
    out[OPP_WALLS_LEFT * PLANE_SIZE..(OPP_WALLS_LEFT + 1) * PLANE_SIZE].fill(opp_val);

    // Plane 6: side-to-move. Constant 1.0 in the canonical frame (the mover is
    // always "to move"), which keeps the position/dual symmetry exact.
    out[SIDE_TO_MOVE * PLANE_SIZE..(SIDE_TO_MOVE + 1) * PLANE_SIZE].fill(1.0);

    // Planes 7/8: per-cell distance-to-goal fields (computed in the board frame,
    // written through the canonical transform).
    let own_goal_field = dist_field(GOAL[me], state.hblock, state.vblock);
    let opp_goal_field = dist_field(GOAL[opp], state.hblock, state.vblock);
    for c in 0u8..81 {
        let dn = |d: u8| -> f32 {
            if d == u8::MAX {
                1.0
            } else {
                (d as f32).min(DIST_NORM) / DIST_NORM
            }
        };
        out[cell_at(OWN_DIST, c)] = dn(own_goal_field[c as usize]);
        out[cell_at(OPP_DIST, c)] = dn(opp_goal_field[c as usize]);
    }

    // Planes 9/10: shortest-path membership. Cell c is on a shortest pawn->goal
    // path iff dist(pawn -> c) + dist(c -> goal) == dist(pawn -> goal).
    let own_pawn_field = dist_field(1u128 << state.pawn[me], state.hblock, state.vblock);
    let opp_pawn_field = dist_field(1u128 << state.pawn[opp], state.hblock, state.vblock);
    let d_own = own_goal_field[state.pawn[me] as usize];
    let d_opp = opp_goal_field[state.pawn[opp] as usize];
    if d_own != u8::MAX {
        for c in 0u8..81 {
            let (a, b) = (own_pawn_field[c as usize], own_goal_field[c as usize]);
            if a != u8::MAX && b != u8::MAX && a as u32 + b as u32 == d_own as u32 {
                out[cell_at(OWN_PATH, c)] = 1.0;
            }
        }
    }
    if d_opp != u8::MAX {
        for c in 0u8..81 {
            let (a, b) = (opp_pawn_field[c as usize], opp_goal_field[c as usize]);
            if a != u8::MAX && b != u8::MAX && a as u32 + b as u32 == d_opp as u32 {
                out[cell_at(OPP_PATH, c)] = 1.0;
            }
        }
    }

    // Planes 11/12: geometric wall legality (overlap + crossing + path rule),
    // reserve-independent: probe with a mover reserve of 1 so the engine's own
    // pseudo-legal generator + path check produce the exact slot set.
    let mut probe = *state;
    probe.walls_left[probe.side as usize] = 1;
    let mut buf = MoveBuf::new();
    generate_pseudo(&probe, &mut buf);
    let mut legal_walls: Vec<(usize, bool)> = Vec::with_capacity(64);
    for &m in buf.as_slice() {
        if !m.is_wall() {
            continue;
        }
        if is_wall_path_legal(&probe, m) {
            let plane = if m.horiz() { LEGAL_H } else { LEGAL_V };
            out[slot_at(plane, m.slot() as usize)] = 1.0;
            legal_walls.push((m.slot() as usize, m.horiz()));
        }
    }

    // Plane 13: race differential, mover-positive.
    let dd = if d_own == u8::MAX || d_opp == u8::MAX {
        0.0
    } else {
        ((d_opp as f32 - d_own as f32) / DIST_NORM).clamp(-1.0, 1.0)
    };
    out[DIST_DIFF * PLANE_SIZE..(DIST_DIFF + 1) * PLANE_SIZE].fill(dd);

    // Planes 14/15: WALL-IMPACT threat fields — exact one-ply wall lookahead.
    // For each player, find the legal wall that most lengthens THEIR shortest
    // path and write their distance field under it. SOUND candidate filter: a
    // wall can only delay a player if it cuts EVERY current shortest path, so
    // its blocked cells must intersect the shortest-path mask — walls touching
    // no path cell are skipped without loss. Simulation is edge-mask-only
    // (hblock|HMASK), no DSU mutation. Costs ~a few dozen floods worst case.
    let path_mask_of = |pawn_field: &[u8; 81], goal_field: &[u8; 81], d_total: u8| -> u128 {
        let mut m = 0u128;
        if d_total == u8::MAX {
            return m;
        }
        for c in 0..81u32 {
            let (a, b) = (pawn_field[c as usize], goal_field[c as usize]);
            if a != u8::MAX && b != u8::MAX && a as u32 + b as u32 == d_total as u32 {
                m |= 1u128 << c;
            }
        }
        m
    };
    // Threat field = POINTWISE MAX over the fields of every path-cutting legal
    // wall (floored at the base field). Set-based (order-free), so it is
    // invariant under the board's rotation/reflection symmetries — an argmax
    // wall would need a symmetry-invariant tie-break, which does not exist.
    // It is also strictly richer: every wall threat is visible per cell.
    let threat_field = |pawn: u8, goal: u128, path_mask: u128, base: &[u8; 81]| -> [u8; 81] {
        let mut acc = *base;
        let base_d = base[pawn as usize];
        if base_d == u8::MAX {
            return acc;
        }
        for &(slot, horiz) in &legal_walls {
            let touched = if horiz { HMASK[slot] } else { VMASK[slot] };
            if touched & path_mask == 0 {
                continue; // cannot cut every shortest path -> no pawn delay
            }
            let (hb, vb) = if horiz {
                (state.hblock | HMASK[slot], state.vblock)
            } else {
                (state.hblock, state.vblock | VMASK[slot])
            };
            let f = dist_field(goal, hb, vb);
            // Only walls that ACTUALLY delay this player's pawn contribute —
            // "does it delay the pawn" is frame-invariant, which is what makes
            // the whole plane symmetric (the path-touch filter above is only a
            // performance pre-filter and is a valid superset for delaying
            // walls in every symmetry frame).
            if f[pawn as usize] != u8::MAX && f[pawn as usize] <= base_d {
                continue;
            }
            for c in 0..81 {
                acc[c] = acc[c].max(f[c]);
            }
        }
        acc
    };
    let own_path_mask = path_mask_of(&own_pawn_field, &own_goal_field, d_own);
    let opp_path_mask = path_mask_of(&opp_pawn_field, &opp_goal_field, d_opp);
    let own_threat = threat_field(state.pawn[me], GOAL[me], own_path_mask, &own_goal_field);
    let opp_threat = threat_field(state.pawn[opp], GOAL[opp], opp_path_mask, &opp_goal_field);
    for c in 0u8..81 {
        let dn = |d: u8| -> f32 {
            if d == u8::MAX {
                1.0
            } else {
                (d as f32).min(DIST_NORM) / DIST_NORM
            }
        };
        out[cell_at(OWN_DIST_THREAT, c)] = dn(own_threat[c as usize]);
        out[cell_at(OPP_DIST_THREAT, c)] = dn(opp_threat[c as usize]);
    }
}

/// Convenience wrapper over [`encode_into`] returning an owned tensor.
#[inline]
pub fn encode(state: &GameState) -> [f32; TENSOR_LEN] {
    let mut out = [0.0f32; TENSOR_LEN];
    encode_into(state, &mut out);
    out
}

/// Write the left-right mirror of a canonical tensor `src` (CHW, length
/// [`TENSOR_LEN`]) into `dst`. This is the data-augmentation companion to
/// [`crate::action::mirror_action`]: it reflects the board across its vertical
/// center line, the only symmetry Quoridor admits. Both buffers must be
/// [`TENSOR_LEN`] long (panics otherwise); `src` and `dst` must not alias.
///
/// The reflection is **plane-aware**, because the planes use the column axis
/// differently:
///
/// * CELL planes ([`OWN_PAWN`], [`OPP_PAWN`], [`OWN_DIST`], [`OPP_DIST`],
///   [`OWN_PATH`], [`OPP_PATH`]) live on the full 9x9 grid and flip the full
///   9-wide axis (`col -> 8 - col`).
/// * SLOT planes ([`H_WALL`], [`V_WALL`], [`LEGAL_H`], [`LEGAL_V`]) place slot
///   `s` at `(s/8, s%8)` in the top-left 8x8 sub-grid; `col 8` and `row 8` are
///   always zero. They flip only the interior 8 columns (`col -> 7 - col`) and
///   copy `col 8` verbatim. A naive whole-row `col -> 8 - col` flip would be
///   WRONG here: it would shift every wall by one column and leak occupancy into
///   the col-8 file.
/// * Broadcast planes ([`OWN_WALLS_LEFT`], [`OPP_WALLS_LEFT`], [`SIDE_TO_MOVE`],
///   [`DIST_DIFF`]) are constants, invariant under reflection: copied verbatim.
///
/// Self-inverse: `mirror_state_into(mirror_state_into(x)) == x` (flipping a column
/// axis twice — `8 - (8 - c)` on cell planes, `7 - (7 - c)` on slot interiors — is
/// the identity, and the copied planes are untouched).
pub fn mirror_state_into(src: &[f32], dst: &mut [f32]) {
    assert_eq!(src.len(), TENSOR_LEN);
    assert_eq!(dst.len(), TENSOR_LEN);
    for plane in 0..PLANES {
        let base = plane * PLANE_SIZE;
        match plane {
            OWN_PAWN | OPP_PAWN | OWN_DIST | OPP_DIST | OWN_PATH | OPP_PATH
            | OWN_DIST_THREAT | OPP_DIST_THREAT => {
                for r in 0..PLANE_H {
                    for c in 0..PLANE_W {
                        dst[base + r * PLANE_W + (PLANE_W - 1 - c)] = src[base + r * PLANE_W + c];
                    }
                }
            }
            H_WALL | V_WALL | LEGAL_H | LEGAL_V => {
                for r in 0..PLANE_H {
                    for c in 0..8 {
                        dst[base + r * PLANE_W + (7 - c)] = src[base + r * PLANE_W + c];
                    }
                    dst[base + r * PLANE_W + 8] = src[base + r * PLANE_W + 8];
                }
            }
            _ => {
                dst[base..base + PLANE_SIZE].copy_from_slice(&src[base..base + PLANE_SIZE]);
            }
        }
    }
}

/// Owned-tensor convenience wrapper over [`mirror_state_into`].
#[inline]
pub fn mirror_state(src: &[f32]) -> [f32; TENSOR_LEN] {
    let mut dst = [0.0f32; TENSOR_LEN];
    mirror_state_into(src, &mut dst);
    dst
}
