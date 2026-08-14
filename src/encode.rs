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

use crate::bitboard::{flood_step, H_POST_IDS, HMASK, VMASK, V_POST_IDS};
use crate::movegen::{legal_h_mask, legal_v_mask};
use crate::{is_wall_path_legal, GameState, Move, GOAL, START_WALLS};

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

// ---------------------------------------------------------------------------
// Distance primitives.
//
// SPEED NOTE (2026-08-12 encode sprint). Materialising a `[u8; 81]` distance
// field costs ~105 ns, and roughly 75% of that is the scalar per-cell write
// loop, not the ~16 `flood_step`s. The threat planes 14/15 and the v20
// saliency planes 16..19 used to build one such field PER CANDIDATE WALL (up to
// ~250 per state) and then either reduce it pointwise or read a single cell out
// of it. Both of those uses are served far more cheaply by the flood's
// *cumulative level masks* — see [`Levels`] and [`wall_delta`] — so the `[u8;
// 81]` form now survives only for the four base fields, where exact per-cell
// distances are genuinely needed (shortest-path membership, planes 9/10).
// ---------------------------------------------------------------------------

/// Number of flood levels tracked in the cumulative-mask representation.
///
/// [`DN`] maps every distance `>= DIST_NORM` — and `u8::MAX` (unreachable) — to
/// the same `1.0`, so levels `0..NLEV` are exactly what the output tensor can
/// distinguish. Anything further away is indistinguishable from unreachable.
const NLEV: usize = DIST_NORM as usize;

/// Cumulative flood levels: `lv[d]` = the set of cells within distance `d` of
/// the source (so `lv` is monotonically non-decreasing in `d`, and a cell's
/// distance is the least `d` whose mask contains it). Entries at or past the
/// flood's convergence repeat the closure, so every index is meaningful.
///
/// Why cumulative and not per-level: the threat planes need a POINTWISE MAX
/// over many distance fields, and `max(f, g)[c] <= d  <=>  f[c] <= d && g[c] <=
/// d`. In this representation that is one `u128` AND per level — 20 branchless
/// ops replacing an 81-byte reduction plus a full field materialisation.
type Levels = [u128; NLEV];

/// 3-argument view of [`dist_field`] for callers that do not need the level
/// masks (`src/endgame.rs`). Same output; the throwaway `lv` is elided.
pub(crate) fn dist_field_only(source: u128, hblock: u128, vblock: u128) -> [u8; 81] {
    let mut lv = [0u128; NLEV];
    dist_field(source, hblock, vblock, &mut lv)
}

/// Per-cell BFS distances from a source bitmask through the wall graph: level
/// `d` of a frontier flood. `u8::MAX` = unreachable (sealed region). Movement
/// edges are symmetric (a wall blocks both directions), so flooding FROM a goal
/// set yields exact dist(cell -> goal) for every cell.
///
/// `lv` receives the same flood in the cumulative-level form described above,
/// at no extra flood cost (it is the loop's `visited` set, which was previously
/// discarded).
fn dist_field(source: u128, hblock: u128, vblock: u128, lv: &mut Levels) -> [u8; 81] {
    let mut dist = [u8::MAX; 81];
    let mut visited = source;
    let mut frontier = source;
    let mut d: usize = 0;
    while frontier != 0 {
        let mut f = frontier;
        while f != 0 {
            let c = f.trailing_zeros() as usize;
            // The board has 81 cells, so no BFS level can exceed 80 and the
            // `u8` never saturates.
            debug_assert!(d < 81);
            dist[c] = d as u8;
            f &= f - 1;
        }
        if d < NLEV {
            lv[d] = visited; // cells within distance d
        }
        let grown = flood_step(visited, hblock, vblock);
        frontier = grown & !visited;
        visited = grown;
        d += 1;
    }
    // Past convergence every level is the closure.
    for k in lv.iter_mut().skip(d.min(NLEV)) {
        *k = visited;
    }
    dist
}

/// Normalised distance -> plane value, as a lookup over the whole `u8` domain
/// (`u8::MAX` = unreachable). Bit-identical to the closed form
/// `if d == u8::MAX { 1.0 } else { (d as f32).min(DIST_NORM) / DIST_NORM }`,
/// which `dn_lut_matches_closed_form` pins for all 256 inputs.
static DN: [f32; 256] = build_dn();

const fn build_dn() -> [f32; 256] {
    let mut t = [0f32; 256];
    let mut d = 0usize;
    while d < 256 {
        t[d] = if d == 255 {
            1.0
        } else if (d as f32) < DIST_NORM {
            d as f32 / DIST_NORM
        } else {
            DIST_NORM / DIST_NORM
        };
        d += 1;
    }
    t
}

/// Flood `goal` under one extra wall and report whether the wall actually
/// DELAYS `pawn_bit` (the only walls that contribute to a threat plane),
/// filling `out` with the resulting cumulative levels when it does.
///
/// Mirrors the reference predicate `!(f[pawn] != u8::MAX && f[pawn] <= base_d)`
/// exactly, including its treatment of a sealed-off pawn as "delaying". The
/// common case — a wall that does not delay — exits after `base_d + 1` flood
/// steps instead of running the flood to closure.
fn flood_levels_if_delaying(
    goal: u128,
    hblock: u128,
    vblock: u128,
    pawn_bit: u128,
    base_d: u8,
    out: &mut Levels,
) -> bool {
    let mut vis = goal;
    let mut d = 0usize;
    let mut pawn_found = false;
    loop {
        if !pawn_found && vis & pawn_bit != 0 {
            if d <= base_d as usize {
                return false; // f[pawn] <= base_d -> no delay, `out` unused
            }
            pawn_found = true;
        }
        out[d] = vis;
        if d + 1 == NLEV {
            break;
        }
        let grown = flood_step(vis, hblock, vblock);
        if grown == vis {
            // Converged. Either the pawn was found beyond `base_d`, or it is
            // sealed off (`f[pawn] == u8::MAX`); the reference counts both as
            // delaying.
            for k in out.iter_mut().skip(d + 1) {
                *k = vis;
            }
            return true;
        }
        vis = grown;
        d += 1;
    }
    // `out` is complete. A pawn still unlocated is at distance >= NLEV, which
    // already settles the comparison unless `base_d` is itself >= NLEV — a
    // heavily-walled outlier. Resolve that case exactly by flooding on.
    if !pawn_found && base_d as usize >= NLEV {
        let mut v = vis;
        let mut dd = NLEV - 1;
        loop {
            let grown = flood_step(v, hblock, vblock);
            if grown == v {
                return true; // sealed off -> delaying, per the reference
            }
            v = grown;
            dd += 1;
            if v & pawn_bit != 0 {
                return dd > base_d as usize;
            }
            if dd > base_d as usize {
                return true;
            }
        }
    }
    true
}

/// The v20 saliency value of one extra wall: the clamped increase in `pawn`'s
/// goal distance, or `None` when the wall does not delay the pawn (or seals it
/// off) and the reference therefore writes nothing.
///
/// Only a single cell of the perturbed field is ever read, so this floods from
/// the goal and stops the instant the pawn is reached — which for the large
/// majority of candidates (the ones that do not delay at all) is after
/// `base + 1` steps rather than the ~16 a full field costs.
///
/// There is deliberately NO early exit at the saturation point
/// `base + WALL_DELTA_NORM`: bailing out there would have to *assume* the pawn
/// is reachable, and a sealed-off pawn must return `None`, not `Some(1.0)`.
/// Callers only pass path-legal walls, so the assumption would hold today —
/// but it would be an unchecked invariant guarding a silent wrong answer, and
/// walls that delay by 8 or more are rare enough that the exit bought nothing.
#[inline]
fn wall_delta(goal: u128, hblock: u128, vblock: u128, pawn_bit: u128, base: u8) -> Option<f32> {
    let mut vis = goal;
    let mut d: u32 = 0;
    loop {
        if vis & pawn_bit != 0 {
            return if d > base as u32 {
                Some(((d - base as u32) as f32 / WALL_DELTA_NORM).min(1.0))
            } else {
                None // nd <= base: no delay
            };
        }
        let grown = flood_step(vis, hblock, vblock);
        if grown == vis {
            return None; // pawn sealed off (nd == u8::MAX): reference skips
        }
        vis = grown;
        d += 1;
    }
}

/// Intermediate results of the 16-plane encode that [`encode20_into`] would
/// otherwise recompute from scratch.
///
/// Wall path-legality is SIDE-AGNOSTIC ([`is_wall_path_legal`] tests both pawns
/// and reads only `hblock`/`vblock`) and the geometric masks read only
/// `wall_h`/`wall_v`, so the legal-wall set is the same for both placers and
/// the same as the one planes 11/12 already built. It used to be built three
/// times per 20-plane encode.
struct Core {
    /// Slot bitsets of the geometrically+path legal walls, reserve-independent.
    legal_h: u64,
    legal_v: u64,
    /// Mover / opponent shortest distance to their own goal (`u8::MAX` = sealed).
    d_own: u8,
    d_opp: u8,
    /// Cells on at least one of that player's shortest pawn->goal paths.
    own_path_mask: u128,
    opp_path_mask: u128,
}

/// Encode `state` into `out` (CHW, length [`TENSOR_LEN`]). The buffer is zeroed
/// first, then filled. Panics if `out.len() != TENSOR_LEN`.
///
/// The encoding is taken from the side-to-move's perspective: for `side == 1`
/// the board is rotated 180 degrees and the player roles are swapped, so the
/// mover always pushes toward "row 8". See the module docs for the rationale.
pub fn encode_into(state: &GameState, out: &mut [f32]) {
    encode_core(state, out);
}

/// [`encode_into`] plus the shared intermediates [`encode20_into`] needs.
fn encode_core(state: &GameState, out: &mut [f32]) -> Core {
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
    // written through the canonical transform). The cumulative level masks fall
    // out of the same flood and seed the threat planes below.
    let mut own_goal_lv: Levels = [0; NLEV];
    let mut opp_goal_lv: Levels = [0; NLEV];
    let own_goal_field = dist_field(GOAL[me], state.hblock, state.vblock, &mut own_goal_lv);
    let opp_goal_field = dist_field(GOAL[opp], state.hblock, state.vblock, &mut opp_goal_lv);
    for c in 0u8..81 {
        out[cell_at(OWN_DIST, c)] = DN[own_goal_field[c as usize] as usize];
        out[cell_at(OPP_DIST, c)] = DN[opp_goal_field[c as usize] as usize];
    }

    // Planes 9/10: shortest-path membership. Cell c is on a shortest pawn->goal
    // path iff dist(pawn -> c) + dist(c -> goal) == dist(pawn -> goal). The same
    // predicate defines the threat planes' candidate prefilter below, so it is
    // evaluated ONCE, into a mask, and both consumers read the mask.
    let mut scratch: Levels = [0; NLEV];
    let own_pawn_field = dist_field(
        1u128 << state.pawn[me],
        state.hblock,
        state.vblock,
        &mut scratch,
    );
    let opp_pawn_field = dist_field(
        1u128 << state.pawn[opp],
        state.hblock,
        state.vblock,
        &mut scratch,
    );
    let d_own = own_goal_field[state.pawn[me] as usize];
    let d_opp = opp_goal_field[state.pawn[opp] as usize];
    // The membership rule itself lives in `endgame::bundle_mask_from` (one
    // implementation, two consumers: planes 9/10 here AND the threat-plane
    // candidate prefilter below both read the mask); the distance fields above
    // are reused, so this costs no extra BFS, and it is evaluated ONCE.
    let path_mask_of = crate::endgame::bundle_mask_from;
    let own_path_mask = path_mask_of(&own_pawn_field, &own_goal_field, d_own);
    let opp_path_mask = path_mask_of(&opp_pawn_field, &opp_goal_field, d_opp);
    for (plane, mut m) in [(OWN_PATH, own_path_mask), (OPP_PATH, opp_path_mask)] {
        while m != 0 {
            let c = m.trailing_zeros() as u8;
            m &= m - 1;
            out[cell_at(plane, c)] = 1.0;
        }
    }

    // Planes 11/12: geometric wall legality (overlap + crossing + path rule),
    // reserve-independent, so the slot masks are read straight off the board and
    // no reserve-faking probe copy is needed.
    //
    // SPEED NOTE: this used to run `generate_pseudo` and then an UNCONDITIONAL
    // two-pawn flood (`is_wall_path_legal`) for each of the ~102 geometrically
    // legal slots — ~204 floods per state. The legal generator's incremental-DSU
    // cycle test is exact ("a wall can disconnect the board only if its two
    // edges close a cycle in the obstacle graph"), and it fires for only ~2% of
    // candidates, so gating the flood on it costs ~4.5 floods instead.
    let mut legal_h = 0u64;
    let mut legal_v = 0u64;
    let mut mh = legal_h_mask(state.wall_h, state.wall_v);
    while mh != 0 {
        let s = mh.trailing_zeros() as usize;
        mh &= mh - 1;
        if state.dsu_closes_cycle(H_POST_IDS[s])
            && !is_wall_path_legal(state, Move::wall(s as u8, true))
        {
            continue;
        }
        legal_h |= 1u64 << s;
        out[slot_at(LEGAL_H, s)] = 1.0;
    }
    let mut mv = legal_v_mask(state.wall_h, state.wall_v);
    while mv != 0 {
        let s = mv.trailing_zeros() as usize;
        mv &= mv - 1;
        if state.dsu_closes_cycle(V_POST_IDS[s])
            && !is_wall_path_legal(state, Move::wall(s as u8, false))
        {
            continue;
        }
        legal_v |= 1u64 << s;
        out[slot_at(LEGAL_V, s)] = 1.0;
    }

    // Plane 13: race differential, mover-positive.
    let dd = if d_own == u8::MAX || d_opp == u8::MAX {
        0.0
    } else {
        ((d_opp as f32 - d_own as f32) / DIST_NORM).clamp(-1.0, 1.0)
    };
    out[DIST_DIFF * PLANE_SIZE..(DIST_DIFF + 1) * PLANE_SIZE].fill(dd);

    // Planes 14/15: WALL-IMPACT threat fields — exact one-ply wall lookahead.
    // Threat field = POINTWISE MAX over the fields of every path-cutting legal
    // wall (floored at the base field). Set-based (order-free), so it is
    // invariant under the board's rotation/reflection symmetries — an argmax
    // wall would need a symmetry-invariant tie-break, which does not exist.
    // It is also strictly richer: every wall threat is visible per cell.
    //
    // SOUND candidate filter: a wall can only delay a player if it cuts EVERY
    // current shortest path, so its blocked cells must intersect the
    // shortest-path mask — walls touching no path cell are skipped without loss.
    // Simulation is edge-mask-only (hblock|HMASK), no DSU mutation.
    for (plane, pawn, goal, base_d, path_mask, base_lv) in [
        (
            OWN_DIST_THREAT,
            state.pawn[me],
            GOAL[me],
            d_own,
            own_path_mask,
            &own_goal_lv,
        ),
        (
            OPP_DIST_THREAT,
            state.pawn[opp],
            GOAL[opp],
            d_opp,
            opp_path_mask,
            &opp_goal_lv,
        ),
    ] {
        // The pointwise max becomes a per-level intersection: a cell is within
        // distance d of the goal in the MAX field iff it is within d in the base
        // field and in every contributing wall's field.
        let mut acc: Levels = *base_lv;
        if base_d != u8::MAX {
            let pawn_bit = 1u128 << pawn;
            let mut f: Levels = [0; NLEV];
            let mut slots = legal_h;
            while slots != 0 {
                let s = slots.trailing_zeros() as usize;
                slots &= slots - 1;
                let touched = HMASK[s];
                if touched & path_mask == 0 {
                    continue; // cannot cut every shortest path -> no pawn delay
                }
                if flood_levels_if_delaying(
                    goal,
                    state.hblock | touched,
                    state.vblock,
                    pawn_bit,
                    base_d,
                    &mut f,
                ) {
                    for (a, b) in acc.iter_mut().zip(f.iter()) {
                        *a &= *b;
                    }
                }
            }
            let mut slots = legal_v;
            while slots != 0 {
                let s = slots.trailing_zeros() as usize;
                slots &= slots - 1;
                let touched = VMASK[s];
                if touched & path_mask == 0 {
                    continue;
                }
                if flood_levels_if_delaying(
                    goal,
                    state.hblock,
                    state.vblock | touched,
                    pawn_bit,
                    base_d,
                    &mut f,
                ) {
                    for (a, b) in acc.iter_mut().zip(f.iter()) {
                        *a &= *b;
                    }
                }
            }
        }
        // Cells never covered are at distance >= NLEV (or unreachable); both map
        // to DN[NLEV] == 1.0, so pre-fill and overwrite only the covered ones.
        let base = plane * PLANE_SIZE;
        out[base..base + PLANE_SIZE].fill(DN[NLEV]);
        let mut prev = 0u128;
        for (d, &lvl) in acc.iter().enumerate() {
            let mut newly = lvl & !prev;
            prev = lvl;
            let val = DN[d];
            while newly != 0 {
                let c = newly.trailing_zeros() as u8;
                newly &= newly - 1;
                out[cell_at(plane, c)] = val;
            }
        }
    }

    Core {
        legal_h,
        legal_v,
        d_own,
        d_opp,
        own_path_mask,
        opp_path_mask,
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

// ======================= 20-plane extension (v20) ======================== //
//
// Planes 16..19: POLICY-ALIGNED WALL-SALIENCY maps (the "wall-delta" feature
// probe, roadmap Day 11-13). Where the DIST_THREAT planes answer "how bad can
// things get for this CELL", these answer, PER WALL ACTION, "what does this
// exact placement do to a shortest path" — spatially aligned with the policy
// head's 128 wall actions, so the net can read wall consequences instead of
// re-deriving flood fills inside its trunk:
//
//   ATTACK_H / ATTACK_V — for each wall the MOVER could legally place: the
//     increase in the OPPONENT's goal distance, clamp(delta,0,8)/8, written
//     at the wall's slot cell. 0 where illegal/unavailable/no walls in hand.
//   THREAT_H / THREAT_V — mirror image: walls the OPPONENT could place, and
//     the increase they inflict on the MOVER's goal distance.
//
// Cost: one BFS flood per legal wall of each color (<= ~256 floods, bitboard
// flood ~sub-microsecond) — bench_encode20 pins the wall-clock so the "<8%
// of eval" budget from the roadmap stays checkable.

/// Plane 16: mover's legal H-wall attack deltas (opponent-path damage).
pub const ATTACK_H: usize = 16;
/// Plane 17: mover's legal V-wall attack deltas.
pub const ATTACK_V: usize = 17;
/// Plane 18: opponent's legal H-wall threat deltas (own-path damage).
pub const THREAT_H: usize = 18;
/// Plane 19: opponent's legal V-wall threat deltas.
pub const THREAT_V: usize = 19;

/// Plane count / tensor length of the v20 encoding.
pub const PLANES20: usize = 20;
pub const TENSOR_LEN20: usize = PLANES20 * PLANE_SIZE;

/// DEFAULT NN input plane count for evaluator constructors whose call site does
/// not pin one explicitly: `QUORIDOR_PLANES` (16|20), [`PLANES`] (16) when
/// unset. Planes is a PER-INSTANCE evaluator property — one process may serve a
/// 20-plane champion and a 16-plane anchor simultaneously — so this env only
/// seeds the default for main-net constructors (webserve / gen_selfplay);
/// anchor/opponent nets pin their plane count explicitly and are never affected
/// by it. Any other value panics loudly: silently falling back to 16 would
/// masquerade as a wrong-shape net at first forward.
pub fn planes_from_env() -> usize {
    match std::env::var("QUORIDOR_PLANES").ok().as_deref() {
        None | Some("") | Some("16") => PLANES,
        Some("20") => PLANES20,
        Some(other) => panic!(
            "QUORIDOR_PLANES={other:?} invalid — expected 16 (classic encoding) or 20 (v20 \
             wall-saliency encoding)"
        ),
    }
}

/// Saturation for wall-delta values: detours beyond +8 plies all read as 1.0.
pub const WALL_DELTA_NORM: f32 = 8.0;

/// Encode `state` into `out` (CHW, length [`TENSOR_LEN20`]): planes 0..15 are
/// byte-identical to [`encode_into`], planes 16..19 are the wall-saliency
/// maps above (canonical frame: same 180-degree rotation as every other
/// plane).
pub fn encode20_into(state: &GameState, out: &mut [f32]) {
    assert_eq!(out.len(), TENSOR_LEN20);
    let core = encode_core(state, &mut out[..TENSOR_LEN]);
    for v in out[TENSOR_LEN..].iter_mut() {
        *v = 0.0;
    }

    let me = state.side as usize;
    let opp = 1 - me;
    let side = state.side;
    let slot_at = move |plane: usize, s: usize| -> usize {
        let cs = if side == 0 { s } else { 63 - s };
        plane * PLANE_SIZE + (cs / 8) * PLANE_W + (cs % 8)
    };

    // One pass per placer over the SHARED legal-wall set (see [`Core`]), flooding
    // the AFFECTED player's goal behind each wall and writing the clamped delta.
    //
    // SPEED NOTE: the shortest-path prefilter that planes 14/15 already apply is
    // sound here for exactly the same reason — a wall that misses the affected
    // pawn's shortest-path mask cannot lengthen its distance, so `nd == base`
    // and the reference writes nothing. Skipping it is output-identical and
    // removes ~75% of the floods.
    for (placer, goal, pawn, base, path_mask, h_plane, v_plane) in [
        (
            me,
            GOAL[opp],
            state.pawn[opp],
            core.d_opp,
            core.opp_path_mask,
            ATTACK_H,
            ATTACK_V,
        ),
        (
            opp,
            GOAL[me],
            state.pawn[me],
            core.d_own,
            core.own_path_mask,
            THREAT_H,
            THREAT_V,
        ),
    ] {
        // No walls in hand -> the whole plane pair stays zero. A sealed-off
        // affected pawn (`base == u8::MAX`) likewise writes nothing: the
        // reference's `nd <= base` is then vacuously true for every candidate.
        if state.walls_left[placer] == 0 || base == u8::MAX {
            continue;
        }
        let pawn_bit = 1u128 << pawn;
        let mut slots = core.legal_h;
        while slots != 0 {
            let s = slots.trailing_zeros() as usize;
            slots &= slots - 1;
            let touched = HMASK[s];
            if touched & path_mask == 0 {
                continue;
            }
            if let Some(delta) = wall_delta(
                goal,
                state.hblock | touched,
                state.vblock,
                pawn_bit,
                base,
            ) {
                out[slot_at(h_plane, s)] = delta;
            }
        }
        let mut slots = core.legal_v;
        while slots != 0 {
            let s = slots.trailing_zeros() as usize;
            slots &= slots - 1;
            let touched = VMASK[s];
            if touched & path_mask == 0 {
                continue;
            }
            if let Some(delta) = wall_delta(
                goal,
                state.hblock,
                state.vblock | touched,
                pawn_bit,
                base,
            ) {
                out[slot_at(v_plane, s)] = delta;
            }
        }
    }
}

/// Convenience wrapper over [`encode20_into`].
#[inline]
pub fn encode20(state: &GameState) -> [f32; TENSOR_LEN20] {
    let mut out = [0.0f32; TENSOR_LEN20];
    encode20_into(state, &mut out);
    out
}

/// Write the left-right mirror of a canonical **20-plane** tensor `src` (CHW,
/// length [`TENSOR_LEN20`]) into `dst`. Planes 0..15 mirror exactly as in
/// [`mirror_state_into`]; the v20 wall-saliency planes 16..19
/// ([`ATTACK_H`]/[`ATTACK_V`]/[`THREAT_H`]/[`THREAT_V`]) are SLOT planes —
/// their values sit at wall-slot coordinates `(s/8, s%8)` in the top-left 8x8
/// sub-grid — so they use the same slot-mirror convention as
/// [`H_WALL`]/[`V_WALL`]: flip only the interior 8 columns (`col -> 7 - col`,
/// i.e. slot `s -> s ^ 7`), copy `col 8` verbatim, orientation preserved (an H
/// wall stays H, a V wall stays V under a left-right reflection, and its
/// path-delay delta is reflection-invariant).
///
/// Both buffers must be [`TENSOR_LEN20`] long (panics otherwise); `src` and
/// `dst` must not alias. Self-inverse, like the 16-plane mirror.
pub fn mirror_state20_into(src: &[f32], dst: &mut [f32]) {
    assert_eq!(src.len(), TENSOR_LEN20);
    assert_eq!(dst.len(), TENSOR_LEN20);
    mirror_state_into(&src[..TENSOR_LEN], &mut dst[..TENSOR_LEN]);
    for plane in [ATTACK_H, ATTACK_V, THREAT_H, THREAT_V] {
        let base = plane * PLANE_SIZE;
        for r in 0..PLANE_H {
            for c in 0..8 {
                dst[base + r * PLANE_W + (7 - c)] = src[base + r * PLANE_W + c];
            }
            dst[base + r * PLANE_W + 8] = src[base + r * PLANE_W + 8];
        }
    }
}

/// Owned-tensor convenience wrapper over [`mirror_state20_into`].
#[inline]
pub fn mirror_state20(src: &[f32]) -> [f32; TENSOR_LEN20] {
    let mut dst = [0.0f32; TENSOR_LEN20];
    mirror_state20_into(src, &mut dst);
    dst
}

/// Invert the canonical frame of an encoded tensor back to a board-frame
/// [`GameState`] — the shared reconstruction used by the corpus re-encoder
/// (`reencode20`) and the trainer's 16p→20p ingest conversion. Reads only the
/// exact planes 0..5 (pawns, walls, inventories), so it accepts BOTH a
/// 16-plane and a 20-plane tensor (`t.len() >= TENSOR_LEN`; the derived rich
/// planes are recomputed by any re-encode). `side` is the recorded mover
/// (`players.bin`), which pins the canonical 180-degree rotation to invert.
///
/// Returns `None` when the tensor is malformed (no pawn bit etc.). Callers
/// that need bit-exact certainty MUST validate by re-encoding and comparing
/// against the stored tensor (see `Sample::to_planes20` / `reencode20`).
pub fn reconstruct_state(t: &[f32], side: u8) -> Option<GameState> {
    if t.len() < TENSOR_LEN {
        return None;
    }
    let inv_cell = |c: usize| -> usize { if side == 0 { c } else { 80 - c } };
    let inv_slot = |s: usize| -> usize { if side == 0 { s } else { 63 - s } };
    let plane = |p: usize| &t[p * PLANE_SIZE..(p + 1) * PLANE_SIZE];

    let mut s = GameState::start();
    s.wall_h = 0;
    s.wall_v = 0;

    // Pawns: one-hot argmax per plane.
    let own_c = plane(OWN_PAWN).iter().position(|&v| v > 0.5)?;
    let opp_c = plane(OPP_PAWN).iter().position(|&v| v > 0.5)?;
    let me = side as usize;
    s.pawn[me] = inv_cell(own_c) as u8;
    s.pawn[1 - me] = inv_cell(opp_c) as u8;
    s.side = side;

    // Walls: canonical slot grid is 8x8 embedded in the 9x9 plane.
    for cs in 0..64 {
        let pos = (cs / 8) * PLANE_W + (cs % 8);
        if plane(H_WALL)[pos] > 0.5 {
            s.setup_wall(inv_slot(cs), true);
        }
        if plane(V_WALL)[pos] > 0.5 {
            s.setup_wall(inv_slot(cs), false);
        }
    }

    // Inventories: constant planes, value = walls_left / START_WALLS.
    let norm = START_WALLS as f32;
    s.walls_left[me] = (plane(OWN_WALLS_LEFT)[0] * norm).round() as u8;
    s.walls_left[1 - me] = (plane(OPP_WALLS_LEFT)[0] * norm).round() as u8;
    Some(s)
}

#[cfg(test)]
mod dn_tests {
    use super::*;
    use crate::bitboard::BOARD;
    use crate::Rng;

    /// The pre-optimisation distance field: the oracle these tests hold the
    /// level-mask machinery to.
    fn brute_dist(source: u128, hblock: u128, vblock: u128) -> [u8; 81] {
        let mut dist = [u8::MAX; 81];
        let mut visited = source;
        let mut frontier = source;
        let mut d: u8 = 0;
        while frontier != 0 {
            let mut f = frontier;
            while f != 0 {
                dist[f.trailing_zeros() as usize] = d;
                f &= f - 1;
            }
            let grown = flood_step(visited, hblock, vblock);
            frontier = grown & !visited;
            visited = grown;
            d = d.saturating_add(1);
        }
        dist
    }

    /// Random edge boards spanning the three regimes the fast paths care about.
    ///
    /// Uniform random blockers only ever produce SHORT distances or fully
    /// SEALED cells — raising the density walls cells off long before it
    /// stretches them. Reaching the third regime, a finite distance past
    /// `NLEV`, needs structure, so half the boards are serpentines: every row's
    /// south edges blocked but one, forcing a boustrophedon march whose length
    /// is ~9 per row crossed (distances into the 60s).
    fn random_blocks(rng: &mut Rng) -> (u128, u128) {
        fn draw(rng: &mut Rng, keep: u32) -> u128 {
            let mut m = 0u128;
            for c in 0..81 {
                if rng.below(100) < keep {
                    m |= 1u128 << c;
                }
            }
            m
        }
        match rng.below(4) {
            0 => {
                let density = [2u32, 8, 20][rng.below(3) as usize];
                (draw(rng, density), draw(rng, density))
            }
            1 => {
                let density = [35u32, 50][rng.below(2) as usize];
                (draw(rng, density), draw(rng, density))
            }
            _ => {
                // Serpentine: one gap per row, alternating sides, jittered.
                let mut hb = 0u128;
                for r in 0..8u32 {
                    let gap = match rng.below(8) {
                        0 => rng.below(9),
                        _ if r % 2 == 0 => 0,
                        _ => 8,
                    };
                    for c in 0..9u32 {
                        if c != gap {
                            hb |= 1u128 << (r * 9 + c);
                        }
                    }
                }
                // A little vertical noise so the corridors are not all identical.
                let noise = rng.below(12);
                (hb, draw(rng, noise))
            }
        }
    }

    /// `flood_levels_if_delaying` must agree with the reference predicate
    /// `!(f[pawn] != u8::MAX && f[pawn] <= base_d)` for EVERY `base_d` — most
    /// importantly `base_d >= NLEV`, where the cumulative levels alone cannot
    /// settle the comparison and the encoder falls back to flooding on.
    #[test]
    fn flood_levels_if_delaying_matches_reference() {
        let mut rng = Rng::new(0x1EAF_5EED_0042);
        let mut checked_deep = 0usize;
        let mut checked_sealed = 0usize;
        let mut lv: Levels = [0; NLEV];
        for _ in 0..400 {
            let (hb, vb) = random_blocks(&mut rng);
            for &goal in &[GOAL[0], GOAL[1]] {
                let f = brute_dist(goal, hb, vb);
                for _ in 0..8 {
                    let pawn = rng.below(81) as u8;
                    let fp = f[pawn as usize];
                    for base_d in [0u8, 1, 5, 12, 19, 20, 21, 30, 60, 254] {
                        let want = !(fp != u8::MAX && fp <= base_d);
                        let got = flood_levels_if_delaying(
                            goal,
                            hb,
                            vb,
                            1u128 << pawn,
                            base_d,
                            &mut lv,
                        );
                        assert_eq!(
                            got, want,
                            "delay predicate: f[pawn]={fp} base_d={base_d} pawn={pawn}"
                        );
                        if base_d as usize >= NLEV && fp == u8::MAX {
                            checked_sealed += 1;
                        }
                        if base_d as usize >= NLEV && fp != u8::MAX && fp as usize >= NLEV {
                            checked_deep += 1;
                        }
                        if !got {
                            continue;
                        }
                        // When it contributes, every level mask must be the exact
                        // "within distance d" set, since the threat plane
                        // intersects them.
                        for (d, &mask) in lv.iter().enumerate() {
                            let mut want_mask = 0u128;
                            for (c, &fc) in f.iter().enumerate() {
                                if fc != u8::MAX && fc as usize <= d {
                                    want_mask |= 1u128 << c;
                                }
                            }
                            assert_eq!(
                                mask & BOARD,
                                want_mask,
                                "level {d} mask mismatch (base_d={base_d})"
                            );
                        }
                    }
                }
            }
        }
        // The deep and sealed fallbacks are the whole reason this test exists;
        // fail loudly if a generator change stops reaching them.
        assert!(checked_deep > 50, "deep (>= NLEV) cases too rare: {checked_deep}");
        assert!(
            checked_sealed > 50,
            "sealed-pawn cases too rare: {checked_sealed}"
        );
    }

    /// `wall_delta` must reproduce the reference's
    /// `((nd - base) as f32 / WALL_DELTA_NORM).min(1.0)`, including its
    /// `nd == u8::MAX || nd <= base` skip, bit-for-bit — the early exits at the
    /// pawn and at the saturation point must not change any written value.
    #[test]
    fn wall_delta_matches_reference() {
        let mut rng = Rng::new(0xD3AD_10CC_0007);
        let mut saturated = 0usize;
        let mut skipped = 0usize;
        for _ in 0..400 {
            let (hb, vb) = random_blocks(&mut rng);
            for &goal in &[GOAL[0], GOAL[1]] {
                let f = brute_dist(goal, hb, vb);
                for _ in 0..8 {
                    let pawn = rng.below(81) as u8;
                    let nd = f[pawn as usize];
                    for base in [0u8, 1, 3, 7, 12, 19, 25, 40] {
                        let want: Option<f32> = if nd == u8::MAX || nd <= base {
                            None
                        } else {
                            Some(((nd - base) as f32 / WALL_DELTA_NORM).min(1.0))
                        };
                        let got = wall_delta(goal, hb, vb, 1u128 << pawn, base);
                        match (got, want) {
                            (None, None) => skipped += 1,
                            (Some(g), Some(w)) => {
                                assert_eq!(
                                    g.to_bits(),
                                    w.to_bits(),
                                    "delta mismatch nd={nd} base={base}: {g} != {w}"
                                );
                                if w == 1.0 {
                                    saturated += 1;
                                }
                            }
                            _ => panic!("skip disagreement: nd={nd} base={base} got={got:?}"),
                        }
                    }
                }
            }
        }
        assert!(saturated > 50, "saturating cases too rare: {saturated}");
        assert!(skipped > 50, "skip cases too rare: {skipped}");
    }

    /// The `DN` lookup table replaced an inline closed form in the hot encode
    /// loops. It must reproduce that closed form BIT-FOR-BIT over the entire
    /// `u8` domain, or the encoding silently drifts.
    #[test]
    fn dn_lut_matches_closed_form() {
        for d in 0..=255u16 {
            let d = d as u8;
            let want: f32 = if d == u8::MAX {
                1.0
            } else {
                (d as f32).min(DIST_NORM) / DIST_NORM
            };
            assert_eq!(
                DN[d as usize].to_bits(),
                want.to_bits(),
                "DN[{d}] = {} != {want}",
                DN[d as usize]
            );
        }
    }

    /// The cumulative-level representation is capped at `NLEV`; every distance
    /// at or beyond it must be indistinguishable from "unreachable" in the
    /// output, which is what makes the cap lossless.
    #[test]
    fn levels_cap_is_lossless() {
        assert_eq!(NLEV, DIST_NORM as usize);
        for d in NLEV..=255 {
            assert_eq!(DN[d].to_bits(), 1.0f32.to_bits(), "DN[{d}] must saturate");
        }
    }
}
