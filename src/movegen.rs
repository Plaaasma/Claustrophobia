//! Allocation-free legal move generation: pawn moves (incl. the full
//! jump + diagonal rule), and wall placements (geometry + flood-fill path
//! existence, with a conservative skip optimisation).

use crate::bitboard::*;
use crate::state::{GameState, Move};

/// Upper bound on legal moves: pawn moves <= 5, walls <= 128 -> 133. Round up.
pub const MAX_MOVES: usize = 144;

/// Fixed-capacity, stack-resident move buffer. `generate_all_moves` writes here;
/// no heap allocation ever occurs.
pub struct MoveBuf {
    pub buf: [Move; MAX_MOVES],
    pub len: usize,
}

impl MoveBuf {
    #[inline]
    pub fn new() -> Self {
        MoveBuf {
            buf: [Move(0); MAX_MOVES],
            len: 0,
        }
    }
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }
    /// Append a move. `pub(crate)` so `endgame.rs` can build a FILTERED buffer
    /// (the type-level guard in `EndgameFilter` needs a real `MoveBuf`), while
    /// external callers still get their move lists only from the generator.
    #[inline]
    pub(crate) fn push(&mut self, m: Move) {
        debug_assert!(self.len < MAX_MOVES);
        // SAFETY: the legal-move count is bounded by MAX_MOVES (pawn <= 5 +
        // walls <= 128 = 133 < 144), so `self.len` never reaches MAX_MOVES here;
        // debug builds trap on the assert above before any out-of-bounds write.
        unsafe {
            *self.buf.get_unchecked_mut(self.len) = m;
        }
        self.len += 1;
    }
    #[inline]
    pub fn as_slice(&self) -> &[Move] {
        &self.buf[..self.len]
    }
}

impl Default for MoveBuf {
    fn default() -> Self {
        Self::new()
    }
}

// Direction codes.
const N: u8 = 0;
const S: u8 = 1;
const E: u8 = 2;
const W: u8 = 3;

/// Step from cell `i` in direction `d`, honouring board edges and wall blockers.
/// Returns the neighbour cell if the step is on-board and not walled.
///
/// Edge-test semantics: a south step out of `i` is blocked by `hblock[i]`; a
/// north step into `i-9` by `hblock[i-9]`; an east step out of `i` by
/// `vblock[i]`; a west step into `i-1` by `vblock[i-1]`.
#[inline(always)]
fn neighbour(i: u8, d: u8, hblock: u128, vblock: u128) -> Option<u8> {
    let r = i / 9;
    let c = i % 9;
    match d {
        N => {
            if r > 0 && (hblock >> (i - 9)) & 1 == 0 {
                Some(i - 9)
            } else {
                None
            }
        }
        S => {
            if r < 8 && (hblock >> i) & 1 == 0 {
                Some(i + 9)
            } else {
                None
            }
        }
        E => {
            if c < 8 && (vblock >> i) & 1 == 0 {
                Some(i + 1)
            } else {
                None
            }
        }
        _ => {
            if c > 0 && (vblock >> (i - 1)) & 1 == 0 {
                Some(i - 1)
            } else {
                None
            }
        }
    }
}

/// The two directions perpendicular to `d`.
#[inline(always)]
fn perpendiculars(d: u8) -> (u8, u8) {
    match d {
        N | S => (E, W),
        _ => (N, S),
    }
}

/// Generate legal pawn moves for the side to move into `out`.
///
/// Jump rule (mover at `p`, opponent at `o`): for the single direction `d` with
/// `p+d == o`, if the straight cell `o+d` is on-board and the `o|o+d` edge is
/// open we may *only* jump straight onto it (no diagonals). Otherwise (opponent
/// against the board edge or a wall directly behind it) the two cells
/// perpendicular to `d` next to `o` become legal diagonal moves, each
/// independently gated by its own `o|q` edge. If the `p|o` edge itself is walled
/// the whole direction is dead (handled by `neighbour` returning `None`).
fn gen_pawn_moves(s: &GameState, out: &mut MoveBuf) {
    let side = s.side as usize;
    let p = s.pawn[side];
    let o = s.pawn[side ^ 1];
    let hb = s.hblock;
    let vb = s.vblock;

    for d in 0..4u8 {
        match neighbour(p, d, hb, vb) {
            None => {}
            Some(t) if t != o => out.push(Move::step(t)),
            Some(_) => {
                // Opponent is the immediate neighbour in direction d.
                if let Some(straight) = neighbour(o, d, hb, vb) {
                    // Case A: straight jump only.
                    out.push(Move::step(straight));
                } else {
                    // Case B: diagonal alternatives.
                    let (e1, e2) = perpendiculars(d);
                    if let Some(q) = neighbour(o, e1, hb, vb) {
                        out.push(Move::step(q));
                    }
                    if let Some(q) = neighbour(o, e2, hb, vb) {
                        out.push(Move::step(q));
                    }
                }
            }
        }
    }
}

/// Geometric legality of a horizontal wall at `slot` (self-free + no cross +
/// no collinear parallel overlap within distance < 2).
#[inline]
pub fn geo_ok_h(slot: usize, wall_h: u64, wall_v: u64) -> bool {
    let b = slot;
    let sc = b & 7;
    (wall_h >> b) & 1 == 0
        && (wall_v >> b) & 1 == 0
        && (sc == 0 || (wall_h >> (b - 1)) & 1 == 0)
        && (sc == 7 || (wall_h >> (b + 1)) & 1 == 0)
}

/// Geometric legality of a vertical wall at `slot`.
#[inline]
pub fn geo_ok_v(slot: usize, wall_h: u64, wall_v: u64) -> bool {
    let b = slot;
    let sr = b >> 3;
    (wall_v >> b) & 1 == 0
        && (wall_h >> b) & 1 == 0
        && (sr == 0 || (wall_v >> (b - 8)) & 1 == 0)
        && (sr == 7 || (wall_v >> (b + 8)) & 1 == 0)
}

// ---------------------------------------------------------------------------
// Branchless geometric wall enumeration.
//
// The 8x8 slot grid is packed `slot = sr*8 + sc` into a `u64`, so column `sc`
// occupies bit-lane `slot & 7` and row `sr` occupies bit-lane `slot >> 3`.
// These masks let us compute, in a few branchless ops, the bitset of slots that
// pass `geo_ok_h`/`geo_ok_v` -- then the generator iterates only the set bits.
// ---------------------------------------------------------------------------

/// Slots with `sc == 0` (left interior column): bits 0,8,16,...,56.
const COL0_SLOTS: u64 = 0x0101010101010101;
/// Slots with `sc == 7` (right interior column): bits 7,15,...,63.
const COL7_SLOTS: u64 = 0x8080808080808080;
/// Slots with `sr == 0` (top interior row): bits 0..=7.
const ROW0_SLOTS: u64 = 0x0000_0000_0000_00FF;
/// Slots with `sr == 7` (bottom interior row): bits 56..=63.
const ROW7_SLOTS: u64 = 0xFF00_0000_0000_0000;

/// Bitset of every slot at which a horizontal wall is geometrically legal,
/// i.e. `(legal_h_mask(..) >> slot) & 1 == geo_ok_h(slot, ..)` for all 64 slots.
///
/// Derivation (each term reproduces one clause of `geo_ok_h`):
/// * `wall_h` / `wall_v` -- self-slot must be free of an H or crossing V wall.
/// * `(wall_h << 1) & !COL0_SLOTS` -- left neighbour (`slot-1`) is an H wall;
///   the `!COL0` mask drops the `sc == 0` lane so the shift can't wrap the
///   `sc==7` slot of the previous row into a left-overlap (the `sc==0` guard).
/// * `(wall_h >> 1) & !COL7_SLOTS` -- right neighbour (`slot+1`) is an H wall;
///   `!COL7` drops the `sc == 7` lane (the `sc==7` guard).
#[inline]
pub fn legal_h_mask(wall_h: u64, wall_v: u64) -> u64 {
    !(wall_h | wall_v | ((wall_h << 1) & !COL0_SLOTS) | ((wall_h >> 1) & !COL7_SLOTS))
}

/// Bitset of every slot at which a vertical wall is geometrically legal,
/// i.e. `(legal_v_mask(..) >> slot) & 1 == geo_ok_v(slot, ..)` for all 64 slots.
///
/// Mirror of [`legal_h_mask`] one row-lane (8 bits) apart: `<<8`/`>>8` test the
/// up/down neighbours, with `!ROW0_SLOTS`/`!ROW7_SLOTS` reproducing the
/// `sr==0`/`sr==7` guards.
#[inline]
pub fn legal_v_mask(wall_h: u64, wall_v: u64) -> u64 {
    !(wall_v | wall_h | ((wall_v << 8) & !ROW0_SLOTS) | ((wall_v >> 8) & !ROW7_SLOTS))
}

/// Union-find over the 100 post lattice nodes (border pre-merged to rep 0).
/// Opt [6] moved the production `gen_wall_moves` onto the incremental live DSU
/// carried by `GameState`; this rebuild-from-`BASE_PARENT` variant remains as the
/// independent correctness oracle behind [`wall_skips_floodfill`] (and thus the
/// differential test). Path-compressing `find` is fine here since it is built
/// fresh per query and never rolled back.
struct Dsu {
    parent: [u8; 100],
}

impl Dsu {
    /// Start from the border-merged template and union in all placed walls.
    #[inline]
    fn build(s: &GameState) -> Self {
        let mut d = Dsu {
            parent: BASE_PARENT,
        };
        let mut h = s.wall_h;
        while h != 0 {
            let slot = h.trailing_zeros() as usize;
            debug_assert!(slot < 64);
            // SAFETY: `slot` is `trailing_zeros` of a nonzero u64, so 0..=63;
            // H_POST_IDS has length 64.
            let q = unsafe { *H_POST_IDS.get_unchecked(slot) };
            d.union(q[0], q[1]);
            d.union(q[1], q[2]);
            h &= h - 1;
        }
        let mut v = s.wall_v;
        while v != 0 {
            let slot = v.trailing_zeros() as usize;
            debug_assert!(slot < 64);
            // SAFETY: `slot` is `trailing_zeros` of a nonzero u64, so 0..=63;
            // V_POST_IDS has length 64.
            let q = unsafe { *V_POST_IDS.get_unchecked(slot) };
            d.union(q[0], q[1]);
            d.union(q[1], q[2]);
            v &= v - 1;
        }
        d
    }

    #[inline]
    fn find(&mut self, x: u8) -> u8 {
        // SAFETY (all sites below): every index is a post id. Post ids are
        // gr*10+gc with gr,gc in 0..=9, hence < 100, and `parent` only ever
        // stores post ids, so each value we chase is also < 100. `parent` has
        // length 100, so every get_unchecked is provably in bounds.
        let mut r = x;
        loop {
            debug_assert!((r as usize) < 100);
            let pr = unsafe { *self.parent.get_unchecked(r as usize) };
            if pr == r {
                break;
            }
            r = pr;
        }
        // path halving
        let mut c = x;
        loop {
            debug_assert!((c as usize) < 100);
            let next = unsafe { *self.parent.get_unchecked(c as usize) };
            if next == r {
                break;
            }
            debug_assert!((c as usize) < 100);
            unsafe {
                *self.parent.get_unchecked_mut(c as usize) = r;
            }
            c = next;
        }
        r
    }

    #[inline]
    fn union(&mut self, a: u8, b: u8) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            debug_assert!((ra as usize) < 100);
            // SAFETY: `ra` is a find() result, i.e. a post id < 100; `parent`
            // has length 100.
            unsafe {
                *self.parent.get_unchecked_mut(ra as usize) = rb;
            }
        }
    }

    /// Adding a wall through posts [A,M,B] forms a cycle (so the flood must run)
    /// iff at least two of the three posts are already in the same component.
    #[inline]
    fn closes_cycle(&mut self, q: [u8; 3]) -> bool {
        let a = self.find(q[0]);
        let m = self.find(q[1]);
        let b = self.find(q[2]);
        a == m || m == b || a == b
    }
}

/// Both pawns still reach their goals after the candidate edges are applied.
#[inline]
fn paths_ok(s: &GameState, hblock: u128, vblock: u128) -> bool {
    reaches(s.pawn_bb(0), GOAL[0], hblock, vblock)
        && reaches(s.pawn_bb(1), GOAL[1], hblock, vblock)
}

// ---------------------------------------------------------------------------
// Opt [M2]: batch component-root resolution.
//
// `gen_wall_moves` runs ~102 cycle tests per call (mid-game), each chasing three
// parent chains through `GameState::dsu_find`. That `find` MUST stay
// non-mutating -- path compression would rewrite `parent` and break the exact
// make/undo rollback that `Undo` performs -- so every one of those ~306 chain
// walks is a fresh sequence of *dependent* L1 loads, and the loop is latency
// bound rather than work bound.
//
// Resolving all 100 posts once into a flat table (on a PRIVATE copy, where path
// compression is free because nothing rolls it back) converts each subsequent
// test into three independent single loads out of a 100-byte array. Measured
// mid-game (`mgprof` §3): wall generation 499 -> 293 ns/state, 1.70x, with the
// emitted move list byte-identical and in identical order.
//
// Chain-depth data that motivates this (`mgprof` §1, mean depth per find):
// opening 0.11, mid 0.21, late 0.58 -- shallow, but 306 dependent loads per call
// still dominate, which is why flattening them wins even in the opening.
// ---------------------------------------------------------------------------

/// Resolve every post-lattice node to its component root, once.
///
/// Operates on a copy of the live `parent` array and path-compresses it freely;
/// the caller's `GameState` is never touched, so the rollback invariant that
/// forbids compression in [`GameState::dsu_find`] does not apply here.
///
/// Deliberately uses checked indexing: `root` values are post ids (`< 100`) by
/// the same invariant `parent` maintains, but they are `u8`s the compiler cannot
/// range-prove, and the measured cost *with* bounds checks is already only
/// ~45-56 ns/call -- not worth an `unsafe` block.
#[inline]
fn build_roots(s: &GameState) -> [u8; 100] {
    let mut root = s.parent;
    for i in 0..100usize {
        let x0 = root[i];
        let px = root[x0 as usize];
        if px == x0 {
            continue; // already at depth <= 1: nothing to flatten
        }
        // Walk to the root...
        let mut y = px;
        while root[y as usize] != y {
            y = root[y as usize];
        }
        root[i] = y;
        // ...then flatten the traversed path so later posts resolve in one hop.
        let mut x = x0;
        while root[x as usize] != y {
            let nx = root[x as usize];
            root[x as usize] = y;
            x = nx;
        }
    }
    root
}

/// [`GameState::dsu_closes_cycle`] against a prebuilt root table. Same predicate:
/// adding a wall through posts `[A,M,B]` can only disconnect the board if it
/// closes a cycle, i.e. >=2 of the 3 posts already share a component.
#[inline]
fn closes_cycle_roots(root: &[u8; 100], q: [u8; 3]) -> bool {
    let a = root[q[0] as usize];
    let m = root[q[1] as usize];
    let b = root[q[2] as usize];
    a == m || m == b || a == b
}

/// Bitsets of the slots at which a wall is FULLY legal (geometry + both pawns
/// still reach their goals), `(horizontal, vertical)`.
///
/// **Reserve-independent**: this ignores `walls_left` entirely, so it answers
/// "could a wall legally go here" rather than "may the side to move place one".
/// That is exactly the question `encode`'s legality planes ask (they probe with a
/// forced reserve of 1), and it is the batch form of [`is_wall_path_legal`] —
/// one root-table build amortised over all 128 candidate slots instead of a DSU
/// chain walk per slot.
///
/// Requires the same live-DSU consistency as [`generate_all_moves`] (see
/// [`is_wall_path_legal`]).
pub fn legal_wall_masks(s: &GameState) -> (u64, u64) {
    let root = build_roots(s);
    let mut out_h = 0u64;
    let mut mh = legal_h_mask(s.wall_h, s.wall_v);
    while mh != 0 {
        let slot = mh.trailing_zeros() as usize;
        mh &= mh - 1;
        // SAFETY: `slot` is `trailing_zeros` of a nonzero u64, so 0..=63;
        // H_POST_IDS and HMASK both have length 64.
        let (q, hmask) = unsafe { (*H_POST_IDS.get_unchecked(slot), *HMASK.get_unchecked(slot)) };
        if closes_cycle_roots(&root, q) && !paths_ok(s, s.hblock | hmask, s.vblock) {
            continue;
        }
        out_h |= 1u64 << slot;
    }
    let mut out_v = 0u64;
    let mut mv = legal_v_mask(s.wall_h, s.wall_v);
    while mv != 0 {
        let slot = mv.trailing_zeros() as usize;
        mv &= mv - 1;
        // SAFETY: as above; V_POST_IDS and VMASK both have length 64.
        let (q, vmask) = unsafe { (*V_POST_IDS.get_unchecked(slot), *VMASK.get_unchecked(slot)) };
        if closes_cycle_roots(&root, q) && !paths_ok(s, s.hblock, s.vblock | vmask) {
            continue;
        }
        out_v |= 1u64 << slot;
    }
    (out_h, out_v)
}

/// Generate legal wall placements for the side to move into `out`.
fn gen_wall_moves(s: &GameState, out: &mut MoveBuf) {
    if s.walls_left[s.side as usize] == 0 {
        return;
    }
    // Opt [6]: the cycle test is answered from the incrementally-maintained live
    // DSU carried by `s`, never a rebuild from BASE_PARENT.
    // Opt [M2]: ...and its ~306 dependent chain walks are collapsed into one
    // root-table build. `build_roots` copies `parent`, so the live DSU (and the
    // rollback invariant) is untouched.
    let root = build_roots(s);

    // Horizontal walls: iterate only the geometrically-legal slots (set bits of
    // the precomputed mask), in ascending slot order via trailing_zeros.
    let mut mh = legal_h_mask(s.wall_h, s.wall_v);
    while mh != 0 {
        let slot = mh.trailing_zeros() as usize;
        mh &= mh - 1;
        debug_assert!(slot < 64);
        // SAFETY: `slot` is `trailing_zeros` of a nonzero u64, so 0..=63;
        // H_POST_IDS and HMASK both have length 64.
        let (q, hmask) =
            unsafe { (*H_POST_IDS.get_unchecked(slot), *HMASK.get_unchecked(slot)) };
        if closes_cycle_roots(&root, q) && !paths_ok(s, s.hblock | hmask, s.vblock) {
            continue;
        }
        out.push(Move::wall(slot as u8, true));
    }
    // Vertical walls.
    let mut mv = legal_v_mask(s.wall_h, s.wall_v);
    while mv != 0 {
        let slot = mv.trailing_zeros() as usize;
        mv &= mv - 1;
        debug_assert!(slot < 64);
        // SAFETY: `slot` is `trailing_zeros` of a nonzero u64, so 0..=63;
        // V_POST_IDS and VMASK both have length 64.
        let (q, vmask) =
            unsafe { (*V_POST_IDS.get_unchecked(slot), *VMASK.get_unchecked(slot)) };
        if closes_cycle_roots(&root, q) && !paths_ok(s, s.hblock, s.vblock | vmask) {
            continue;
        }
        out.push(Move::wall(slot as u8, false));
    }
}

/// Would the generator skip the flood-fill for this candidate wall, declaring it
/// path-legal purely from the union-find cycle test? Public so the differential
/// test can assert the skip is a sound conservative superset (skip => legal).
pub fn wall_skips_floodfill(s: &GameState, slot: usize, horiz: bool) -> bool {
    let mut dsu = Dsu::build(s);
    let q = if horiz {
        H_POST_IDS[slot]
    } else {
        V_POST_IDS[slot]
    };
    !dsu.closes_cycle(q)
}

/// Generate the complete legal move list (pawn moves first, then walls).
#[inline]
pub fn generate_all_moves(s: &GameState, out: &mut MoveBuf) {
    out.clear();
    gen_pawn_moves(s, out);
    gen_wall_moves(s, out);
}

/// Generate ONLY the legal pawn moves (identical set to the pawn prefix of
/// [`generate_all_moves`], with none of the wall work). Clears `out` first.
///
/// The endgame rules in `crate::endgame` are advertised as "one bitmask test",
/// which they only are if they never trigger the wall generator's DSU build and
/// flood-fills — those rules are legal at `walls_left[mover] > 0`, where
/// `generate_all_moves` would be orders of magnitude more expensive.
#[inline]
pub fn generate_pawn_moves(s: &GameState, out: &mut MoveBuf) {
    out.clear();
    gen_pawn_moves(s, out);
}

/// Generate all *pseudo-legal* wall placements (geometry only) into `out`: every
/// horizontal then vertical slot that passes `geo_ok_*`, with NO union-find build
/// and NO flood-fill path check. The result is a conservative SUPERSET of the
/// fully-legal wall set returned by `gen_wall_moves`: the only walls present here
/// but absent there are the handful that geometrically fit yet would seal a pawn
/// off its goal. Those are filtered per-move by [`is_wall_path_legal`].
#[inline]
fn gen_wall_moves_pseudo(s: &GameState, out: &mut MoveBuf) {
    if s.walls_left[s.side as usize] == 0 {
        return;
    }
    let mut mh = legal_h_mask(s.wall_h, s.wall_v);
    while mh != 0 {
        let slot = mh.trailing_zeros() as usize;
        mh &= mh - 1;
        out.push(Move::wall(slot as u8, true));
    }
    let mut mv = legal_v_mask(s.wall_h, s.wall_v);
    while mv != 0 {
        let slot = mv.trailing_zeros() as usize;
        mv &= mv - 1;
        out.push(Move::wall(slot as u8, false));
    }
}

/// Generate the complete *pseudo-legal* move list (real pawn moves first, then
/// every geometrically-legal wall) into `out`. Identical pawn set to
/// [`generate_all_moves`]; the wall set is a superset (skips the DSU build, the
/// cycle tests, and all flood-fills). Intended for a search that expands
/// pseudo-legal moves and pays the flood cost — via [`is_wall_path_legal`] — only
/// for the single move it actually plays.
#[inline]
pub fn generate_pseudo(s: &GameState, out: &mut MoveBuf) {
    out.clear();
    gen_pawn_moves(s, out);
    gen_wall_moves_pseudo(s, out);
}

/// Path-legality of a single move. Pawn moves are always path-legal (`true`). For
/// a wall move: a wall can disconnect the board only if adding its two unit edges
/// closes a cycle in the obstacle graph, so consult the live union-find first and
/// flood only when it says a cycle forms.
///
/// Opt [M1]. This is the same shortcut [`gen_wall_moves`] has always used, which
/// `is_wall_path_legal` was missing — and it is the difference between an
/// unconditional 2-pawn flood on *every* candidate and one on the ~0.2% (opening)
/// / ~2.3% (mid) / ~23% (late) that can actually cut something. `encode`'s
/// legality planes call this once per geometrically-legal slot (~102 per state),
/// so it turned ~204 flood-fills per encoded position into ~4.6. Measured over
/// that exact call pattern (`mgprof` §3): **10.9x / 6.3x / 2.6x**
/// (opening / mid / late), verdict-identical on every state tested.
///
/// # Precondition
///
/// `s`'s incremental DSU (`parent`/`rank`) must be consistent with
/// `s.wall_h`/`s.wall_v` — i.e. the state was built through `make_move` /
/// `setup_wall` / `GameState::start`, never by writing the wall fields directly.
/// This is the same precondition [`generate_all_moves`] has carried since opt [6];
/// any state that generator accepts is valid here. [`is_wall_path_legal_flood`] is
/// the DSU-independent reference if you need one.
///
/// The base position must additionally be path-legal itself (both pawns still
/// reach their goals): from an already-sealed base the shortcut and the
/// exhaustive flood diverge one-directionally (the shortcut is never stricter
/// than the flood). Unreachable through legal play — `make_move` cannot
/// produce a sealed position.
#[inline]
pub fn is_wall_path_legal(s: &GameState, mv: Move) -> bool {
    if !mv.is_wall() {
        return true;
    }
    let slot = mv.slot();
    debug_assert!(slot < 64);
    // SAFETY (both arms): `slot` = `mv.slot()` = (raw & 0x3F) < 64; HMASK, VMASK,
    // H_POST_IDS and V_POST_IDS all have length 64.
    if mv.horiz() {
        let q = unsafe { *H_POST_IDS.get_unchecked(slot) };
        if !s.dsu_closes_cycle(q) {
            return true; // forest edge: provably cannot enclose a region
        }
        let hmask = unsafe { *HMASK.get_unchecked(slot) };
        paths_ok(s, s.hblock | hmask, s.vblock)
    } else {
        let q = unsafe { *V_POST_IDS.get_unchecked(slot) };
        if !s.dsu_closes_cycle(q) {
            return true;
        }
        let vmask = unsafe { *VMASK.get_unchecked(slot) };
        paths_ok(s, s.hblock, s.vblock | vmask)
    }
}

/// [`is_wall_path_legal`] with NO union-find shortcut: always runs the two
/// flood-fills. Slower by construction, but it reads nothing except the pawn
/// positions and the edge boards, so it is valid on a state whose DSU is stale or
/// absent — and it is the independent oracle the differential tests check the
/// shortcut against.
#[inline]
pub fn is_wall_path_legal_flood(s: &GameState, mv: Move) -> bool {
    if !mv.is_wall() {
        return true;
    }
    let slot = mv.slot();
    debug_assert!(slot < 64);
    // SAFETY: `slot` = `mv.slot()` = (raw & 0x3F) < 64; HMASK/VMASK len 64.
    if mv.horiz() {
        let hmask = unsafe { *HMASK.get_unchecked(slot) };
        paths_ok(s, s.hblock | hmask, s.vblock)
    } else {
        let vmask = unsafe { *VMASK.get_unchecked(slot) };
        paths_ok(s, s.hblock, s.vblock | vmask)
    }
}

impl GameState {
    /// Convenience wrapper over [`generate_all_moves`].
    #[inline]
    pub fn generate(&self, out: &mut MoveBuf) {
        generate_all_moves(self, out);
    }
}

#[cfg(test)]
mod mask_tests {
    use super::*;

    /// Gate: the branchless legal-slot masks must reproduce the per-slot
    /// `geo_ok_h`/`geo_ok_v` predicates EXACTLY, bit-for-bit, over many random
    /// wall-occupancy configurations (including dense ones).
    #[test]
    fn legal_masks_match_geo_ok_over_random_configs() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64; // xorshift64 state
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };

        for iter in 0..20_000u32 {
            // Mix of densities: AND several draws to vary how many bits are set.
            let (wall_h, wall_v) = match iter % 4 {
                0 => (next(), next()),
                1 => (next() & next(), next() & next()),
                2 => (next() & next() & next(), next() & next() & next()),
                _ => (next() | next(), 0), // H-heavy, no V
            };

            let mh = legal_h_mask(wall_h, wall_v);
            let mv = legal_v_mask(wall_h, wall_v);
            for slot in 0..64usize {
                assert_eq!(
                    (mh >> slot) & 1 == 1,
                    geo_ok_h(slot, wall_h, wall_v),
                    "H mask mismatch slot={slot} wall_h={wall_h:#018x} wall_v={wall_v:#018x}"
                );
                assert_eq!(
                    (mv >> slot) & 1 == 1,
                    geo_ok_v(slot, wall_h, wall_v),
                    "V mask mismatch slot={slot} wall_h={wall_h:#018x} wall_v={wall_v:#018x}"
                );
            }
        }
    }
}
