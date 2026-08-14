//! `Move` encoding, the cache-friendly `GameState`, and incremental
//! make/undo (no realloc, pure bit twiddling).

use crate::bitboard::*;

/// A move packed into a `u16`.
///
/// Layout:
/// * bit 15 = wall flag (1 = wall placement, 0 = pawn step/jump).
/// * pawn:  bits 0..7  = destination cell (0..81). Jumps are encoded as a plain
///   step to the landing cell — the generator resolves the jump geometry.
/// * wall:  bit 14 = orientation (1 = horizontal), bits 0..6 = slot (0..64).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Move(pub u16);

const WALL_FLAG: u16 = 0x8000;
const HORIZ_FLAG: u16 = 0x4000;
const DEST_MASK: u16 = 0x007F;
const SLOT_MASK: u16 = 0x003F;

impl Move {
    /// A pawn move (or jump landing) to `dest`.
    #[inline]
    pub fn step(dest: u8) -> Move {
        Move(dest as u16)
    }
    /// A wall placement at `slot` with the given orientation.
    #[inline]
    pub fn wall(slot: u8, horiz: bool) -> Move {
        Move(WALL_FLAG | ((horiz as u16) << 14) | (slot as u16))
    }
    #[inline]
    pub fn is_wall(self) -> bool {
        self.0 & WALL_FLAG != 0
    }
    /// Destination cell (only valid when `!is_wall`).
    #[inline]
    pub fn dest(self) -> u8 {
        (self.0 & DEST_MASK) as u8
    }
    /// Wall orientation (only valid when `is_wall`).
    #[inline]
    pub fn horiz(self) -> bool {
        self.0 & HORIZ_FLAG != 0
    }
    /// Wall slot index 0..64 (only valid when `is_wall`).
    #[inline]
    pub fn slot(self) -> usize {
        (self.0 & SLOT_MASK) as usize
    }
    /// Decode into an ergonomic enum (for tests / display).
    #[inline]
    pub fn kind(self) -> MoveKind {
        if self.is_wall() {
            MoveKind::Wall {
                slot: self.slot() as u8,
                horiz: self.horiz(),
            }
        } else {
            MoveKind::Step(self.dest())
        }
    }
}

impl core::fmt::Debug for Move {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self.kind() {
            MoveKind::Step(d) => write!(f, "Step(r{},c{})", d / 9, d % 9),
            MoveKind::Wall { slot, horiz } => write!(
                f,
                "Wall({},sr{},sc{})",
                if horiz { 'H' } else { 'V' },
                slot / 8,
                slot % 8
            ),
        }
    }
}

/// Decoded view of a [`Move`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MoveKind {
    Step(u8),
    Wall { slot: u8, horiz: bool },
}

/// Full game state. Small and `Copy` so it can be either copy-restored or
/// mutated in place with [`GameState::make_move`] / [`GameState::undo_move`].
///
/// The four "logical" wall views are kept in sync:
/// * `hblock`/`vblock` are the per-edge blocker bitboards driving movement.
/// * `wall_h`/`wall_v` are 64-bit slot-occupancy sets driving geometric
///   legality and the post/anchor skip test.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct GameState {
    /// South-edge blockers: bit `i` set => edge `i <-> i+9` severed.
    pub hblock: u128,
    /// East-edge blockers: bit `i` set => edge `i <-> i+1` severed.
    pub vblock: u128,
    /// Pawn cell indices (0..81).
    pub pawn: [u8; 2],
    /// Walls remaining per player.
    pub walls_left: [u8; 2],
    /// Horizontal / vertical slot occupancy (bit `slot` set).
    pub wall_h: u64,
    pub wall_v: u64,
    /// Side to move (0 or 1).
    pub side: u8,
    /// Incrementally-maintained union-find over the 100 post-lattice nodes
    /// (opt [6]). Maintained by `make_move`/`undo_move`/`setup_wall` via
    /// union-by-rank with NO path compression, so `gen_wall_moves` can query the
    /// live DSU (`dsu_closes_cycle`) instead of rebuilding from `BASE_PARENT`
    /// every call. Queries use a non-mutating `find` so they never perturb the
    /// rollback invariant.
    pub parent: [u8; 100],
    pub rank: [u8; 100],
}

/// Reversible record produced by [`GameState::make_move`].
#[derive(Clone, Copy)]
pub struct Undo {
    pub mv: Move,
    prev_pawn: u8,
    /// Rollback for the incremental DSU (opt [6]). A wall does <=2 unions; each
    /// union re-parents exactly one (root) node and may bump one root's rank.
    /// `par[k]` = a node whose parent must be reset to itself; `rnk[k]` = a node
    /// whose rank must be decremented. `0xFF` = unused slot.
    par: [u8; 2],
    rnk: [u8; 2],
}

impl GameState {
    /// The standard start position, P0 to move.
    pub fn start() -> Self {
        GameState {
            hblock: 0,
            vblock: 0,
            pawn: START_CELL,
            walls_left: [START_WALLS, START_WALLS],
            wall_h: 0,
            wall_v: 0,
            side: 0,
            parent: BASE_PARENT,
            rank: BASE_RANK,
        }
    }

    /// A wall-free position with the given pawns / side (for tests & setups).
    pub fn with_pawns(p0: u8, p1: u8, side: u8) -> Self {
        GameState {
            hblock: 0,
            vblock: 0,
            pawn: [p0, p1],
            walls_left: [START_WALLS, START_WALLS],
            wall_h: 0,
            wall_v: 0,
            side,
            parent: BASE_PARENT,
            rank: BASE_RANK,
        }
    }

    /// One-hot bitboard of a pawn.
    #[inline]
    pub fn pawn_bb(&self, who: usize) -> u128 {
        1u128 << self.pawn[who]
    }

    /// Has either pawn reached its goal row?
    #[inline]
    pub fn is_terminal(&self) -> bool {
        self.pawn[0] >= 72 || self.pawn[1] <= 8
    }

    /// Raw wall placement for test scaffolding: updates both the edge boards and
    /// the slot-occupancy sets, without touching `side`, `walls_left`, or
    /// checking legality.
    pub fn setup_wall(&mut self, slot: usize, horiz: bool) {
        let q = if horiz {
            self.wall_h |= 1u64 << slot;
            self.hblock |= HMASK[slot];
            H_POST_IDS[slot]
        } else {
            self.wall_v |= 1u64 << slot;
            self.vblock |= VMASK[slot];
            V_POST_IDS[slot]
        };
        // Keep the live DSU consistent (no rollback needed for test scaffolding).
        let (mut par, mut rnk, mut np, mut nr) = ([0xFFu8; 2], [0xFFu8; 2], 0usize, 0usize);
        self.dsu_union_rec(q[0], q[1], &mut par, &mut rnk, &mut np, &mut nr);
        self.dsu_union_rec(q[1], q[2], &mut par, &mut rnk, &mut np, &mut nr);
    }

    /// Non-mutating union-find `find` (NO path compression): walk parent links to
    /// the root. Must stay non-mutating so `gen_wall_moves`'s many `closes_cycle`
    /// queries don't perturb the incremental-rollback invariant.
    #[inline]
    fn dsu_find(&self, mut x: u8) -> u8 {
        loop {
            debug_assert!((x as usize) < 100);
            // SAFETY: `x` is a post id (gr*10+gc, gr,gc in 0..=9) < 100, and
            // `parent` only ever stores post ids, so every chased value is < 100;
            // `parent` has length 100.
            let p = unsafe { *self.parent.get_unchecked(x as usize) };
            if p == x {
                return x;
            }
            x = p;
        }
    }

    /// Union `a`,`b` by rank (no path compression), recording the single
    /// re-parent (into `par`) and optional rank bump (into `rnk`) so the change
    /// can be rolled back exactly. `np`/`nr` track how many slots are used.
    #[inline]
    fn dsu_union_rec(
        &mut self,
        a: u8,
        b: u8,
        par: &mut [u8; 2],
        rnk: &mut [u8; 2],
        np: &mut usize,
        nr: &mut usize,
    ) {
        let ra = self.dsu_find(a);
        let rb = self.dsu_find(b);
        if ra == rb {
            return;
        }
        // SAFETY: ra/rb are find() results, i.e. post ids < 100; arrays len 100.
        let (rka, rkb) = unsafe {
            (
                *self.rank.get_unchecked(ra as usize),
                *self.rank.get_unchecked(rb as usize),
            )
        };
        let (child, root, inc) = if rka < rkb {
            (ra, rb, false)
        } else if rka > rkb {
            (rb, ra, false)
        } else {
            (rb, ra, true)
        };
        // SAFETY: child/root are post ids < 100; arrays len 100.
        unsafe {
            *self.parent.get_unchecked_mut(child as usize) = root;
        }
        par[*np] = child;
        *np += 1;
        if inc {
            unsafe {
                *self.rank.get_unchecked_mut(root as usize) += 1;
            }
            rnk[*nr] = root;
            *nr += 1;
        }
    }

    /// Does adding a wall through posts `q = [A,M,B]` close a cycle in the live
    /// obstacle graph (so the flood-fill must run)? True iff >=2 of the 3 posts
    /// already share a component. Uses the non-mutating `find`.
    ///
    /// Precondition beyond DSU consistency: the base position must itself be
    /// path-legal (both pawns retain a goal path). From a sealed base the
    /// cycle test can pass walls an exhaustive flood would reject — divergence
    /// is one-directional and unreachable through legal play.
    #[inline]
    pub fn dsu_closes_cycle(&self, q: [u8; 3]) -> bool {
        let a = self.dsu_find(q[0]);
        let m = self.dsu_find(q[1]);
        let b = self.dsu_find(q[2]);
        a == m || m == b || a == b
    }

    /// Apply a move in place, returning an [`Undo`] token. Wall moves decrement
    /// the mover's inventory; all edits are pure bit-sets so undo needs no saved
    /// board copy.
    #[inline]
    pub fn make_move(&mut self, mv: Move) -> Undo {
        let side = self.side as usize;
        let prev_pawn = self.pawn[side];
        let mut par = [0xFFu8; 2];
        let mut rnk = [0xFFu8; 2];
        if mv.is_wall() {
            let s = mv.slot();
            debug_assert!(s < 64);
            let q = if mv.horiz() {
                self.wall_h |= 1u64 << s;
                // SAFETY: `s` = `mv.slot()` = (raw & 0x3F) < 64; HMASK/H_POST_IDS len 64.
                self.hblock |= unsafe { *HMASK.get_unchecked(s) };
                unsafe { *H_POST_IDS.get_unchecked(s) }
            } else {
                self.wall_v |= 1u64 << s;
                // SAFETY: `s` = `mv.slot()` = (raw & 0x3F) < 64; VMASK/V_POST_IDS len 64.
                self.vblock |= unsafe { *VMASK.get_unchecked(s) };
                unsafe { *V_POST_IDS.get_unchecked(s) }
            };
            self.walls_left[side] -= 1;
            // Incrementally union the wall's two unit edges into the live DSU,
            // recording the change for exact rollback in `undo_move`.
            let (mut np, mut nr) = (0usize, 0usize);
            self.dsu_union_rec(q[0], q[1], &mut par, &mut rnk, &mut np, &mut nr);
            self.dsu_union_rec(q[1], q[2], &mut par, &mut rnk, &mut np, &mut nr);
        } else {
            self.pawn[side] = mv.dest();
        }
        self.side ^= 1;
        Undo {
            mv,
            prev_pawn,
            par,
            rnk,
        }
    }

    /// Exactly reverse a [`make_move`](Self::make_move).
    #[inline]
    pub fn undo_move(&mut self, u: &Undo) {
        self.side ^= 1;
        let side = self.side as usize;
        if u.mv.is_wall() {
            let s = u.mv.slot();
            debug_assert!(s < 64);
            if u.mv.horiz() {
                self.wall_h &= !(1u64 << s);
                // SAFETY: `s` = `mv.slot()` = (raw & 0x3F) < 64; HMASK len 64.
                let mask = unsafe { *HMASK.get_unchecked(s) };
                self.hblock &= !mask;
            } else {
                self.wall_v &= !(1u64 << s);
                // SAFETY: `s` = `mv.slot()` = (raw & 0x3F) < 64; VMASK len 64.
                let mask = unsafe { *VMASK.get_unchecked(s) };
                self.vblock &= !mask;
            }
            self.walls_left[side] += 1;
            // Roll back the incremental DSU. The two re-parented nodes are always
            // distinct roots (each was a root with `parent[x]==x`), so resetting
            // `parent[x]=x` is order-independent; rank bumps are undone by
            // decrementing the recorded root(s) (possibly the same root twice).
            for k in 0..2 {
                let c = u.par[k];
                if c != 0xFF {
                    // SAFETY: `c` is a recorded post id < 100; parent len 100.
                    unsafe {
                        *self.parent.get_unchecked_mut(c as usize) = c;
                    }
                }
            }
            for k in 0..2 {
                let n = u.rnk[k];
                if n != 0xFF {
                    // SAFETY: `n` is a recorded post id < 100; rank len 100.
                    unsafe {
                        *self.rank.get_unchecked_mut(n as usize) -= 1;
                    }
                }
            }
        } else {
            self.pawn[side] = u.prev_pawn;
        }
    }
}

impl core::fmt::Debug for GameState {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "GameState{{ P0=r{}c{} P1=r{}c{} walls={:?} side={} wallH={:#x} wallV={:#x} }}",
            self.pawn[0] / 9,
            self.pawn[0] % 9,
            self.pawn[1] / 9,
            self.pawn[1] % 9,
            self.walls_left,
            self.side,
            self.wall_h,
            self.wall_v
        )
    }
}
