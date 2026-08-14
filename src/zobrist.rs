//! Incremental 64-bit Zobrist hashing of [`GameState`] — the graph search's
//! node identity (item G.3).
//!
//! ## Why this is a free function and NOT a `GameState` field
//!
//! The spec's first sketch stored `zobrist: u64` inside `GameState` and updated
//! it in `make_move`/`undo_move`. That is unsafe **in this codebase**: `GameState`
//! has all-`pub` fields and ~30 production/test sites write them directly
//! (`s.walls_left = [0,0]`, `s.pawn = [..]`, `s.side = ..`, `reencode20`'s plane
//! decoder, `webserve.rs:1401`, `selfgame.rs:367/545`, `encode.rs:222/472`…).
//! Every one of those would silently desynchronize a stored key, and a stale key
//! in MCGS does not merely mis-hash — it **merges two different positions into
//! one node**, which is a correctness bug that no test would reliably catch.
//! `GameState` also derives `PartialEq`, so a stale field would make logically
//! equal states compare unequal.
//!
//! So the key is **derived, never stored on the state**:
//! * [`zobrist_key`] computes it from scratch (the fallback / verification form);
//! * [`zobrist_delta`] returns the XOR delta of one move, so a caller that
//!   already holds a parent's key gets the child's key in ~4 XORs
//!   ([`zobrist_make`]) and — because XOR is an involution — gets the parent's
//!   key back from the child's with the *same* delta ([`zobrist_unmake`]).
//!
//! MCGS stores the key on its own `BNode`/`Edge` (which it fully controls) and
//! advances it incrementally down every descent, which is exactly where the win
//! is. Nothing else in the engine has to maintain an invariant it can break.
//!
//! ## Identity contract
//! The hashed fields are EXACTLY the fields of
//! [`crate::mcts::SearchState::tt_key`]: `pawn[0..2]`, `wall_h`, `wall_v`,
//! `walls_left[0..2]`, `side`. `hblock`/`vblock` are pure functions of
//! `wall_h`/`wall_v`, and `parent`/`rank` are a derived DSU, so hashing them
//! would be redundant, not stronger.
//!
//! ## Collisions are DETECTED, not assumed away
//! 64 bits is a lot, but a silent transposition merge on a collision is a
//! correctness bug, so [`crate::mcgs`] keeps the full `(u64,u64,u64)` `tt_key`
//! as a verification field on every node and counts mismatches rather than
//! trusting the 64-bit key. This module just supplies the fast key.

use std::sync::OnceLock;

use crate::{GameState, Move};

/// Random-looking constants for every independent state feature.
///
/// Sizes: 81 cells x 2 pawns, 64 H slots, 64 V slots, 0..=10 walls in reserve
/// x 2 players, 1 side-to-move bit — the [`crate::mcts::SearchState::tt_key`]
/// field set, one lane each.
pub struct ZobristTable {
    pub pawn: [[u64; 81]; 2],
    pub wall_h: [u64; 64],
    pub wall_v: [u64; 64],
    /// `walls_left[who][k]` for `k` in `0..=10` ([`crate::START_WALLS`]).
    pub walls_left: [[u64; 11]; 2],
    /// XORed in iff `side == 1`.
    pub side: u64,
}

/// SplitMix64 — a fixed, self-contained stream so the table is byte-identical
/// on every machine and every run (no dependence on `crate::Rng`'s evolution).
#[inline]
fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

static TABLE: OnceLock<ZobristTable> = OnceLock::new();

/// The process-wide Zobrist table (built once, deterministically).
pub fn table() -> &'static ZobristTable {
    TABLE.get_or_init(|| {
        let mut s: u64 = 0x5175_6F72_6964_6F72; // "Quoridor"
        let mut t = ZobristTable {
            pawn: [[0; 81]; 2],
            wall_h: [0; 64],
            wall_v: [0; 64],
            walls_left: [[0; 11]; 2],
            side: 0,
        };
        for who in 0..2 {
            for c in 0..81 {
                t.pawn[who][c] = splitmix64(&mut s);
            }
        }
        for i in 0..64 {
            t.wall_h[i] = splitmix64(&mut s);
        }
        for i in 0..64 {
            t.wall_v[i] = splitmix64(&mut s);
        }
        for who in 0..2 {
            for k in 0..11 {
                t.walls_left[who][k] = splitmix64(&mut s);
            }
        }
        t.side = splitmix64(&mut s);
        t
    })
}

/// Full key, computed from scratch. O(popcount) over the two wall boards.
///
/// This is the ground truth every incremental path is checked against
/// (`zobrist_incremental_matches_scratch`) and the fallback for any caller that
/// has no parent key to advance from.
pub fn zobrist_key(s: &GameState) -> u64 {
    let t = table();
    let mut z = t.pawn[0][s.pawn[0] as usize] ^ t.pawn[1][s.pawn[1] as usize];
    let mut h = s.wall_h;
    while h != 0 {
        let i = h.trailing_zeros() as usize;
        z ^= t.wall_h[i];
        h &= h - 1;
    }
    let mut v = s.wall_v;
    while v != 0 {
        let i = v.trailing_zeros() as usize;
        z ^= t.wall_v[i];
        v &= v - 1;
    }
    z ^= t.walls_left[0][s.walls_left[0] as usize];
    z ^= t.walls_left[1][s.walls_left[1] as usize];
    if s.side == 1 {
        z ^= t.side;
    }
    z
}

/// The XOR delta of playing `mv` in `before`.
///
/// `before` is the state *as it is when the move is chosen* (i.e. before
/// [`GameState::make_move`]); the delta is a pure function of `(before, mv)`,
/// so the SAME value both applies and reverses the move — see [`zobrist_make`]
/// / [`zobrist_unmake`].
///
/// Panics in debug if `mv` is a wall placement with an empty reserve (which
/// `make_move` would underflow on anyway).
#[inline]
pub fn zobrist_delta(before: &GameState, mv: Move) -> u64 {
    let t = table();
    let side = before.side as usize;
    let mut d = t.side; // every move flips the side to move
    if mv.is_wall() {
        let slot = mv.slot();
        debug_assert!(slot < 64);
        d ^= if mv.horiz() {
            t.wall_h[slot]
        } else {
            t.wall_v[slot]
        };
        let w = before.walls_left[side] as usize;
        debug_assert!(w >= 1, "wall move with an empty reserve");
        d ^= t.walls_left[side][w] ^ t.walls_left[side][w - 1];
    } else {
        let from = before.pawn[side] as usize;
        let to = mv.dest() as usize;
        debug_assert!(to < 81);
        d ^= t.pawn[side][from] ^ t.pawn[side][to];
    }
    d
}

/// `zobrist_key(before)` -> `zobrist_key(after make_move(mv))`, in ~4 XORs.
#[inline]
pub fn zobrist_make(z_before: u64, before: &GameState, mv: Move) -> u64 {
    z_before ^ zobrist_delta(before, mv)
}

/// The exact inverse of [`zobrist_make`]: `zobrist_key(after)` ->
/// `zobrist_key(before)`. `before` is the PRE-move state (which
/// [`GameState::undo_move`] restores), not the post-move one.
#[inline]
pub fn zobrist_unmake(z_after: u64, before: &GameState, mv: Move) -> u64 {
    z_after ^ zobrist_delta(before, mv)
}

impl GameState {
    /// This position's 64-bit Zobrist key, computed from scratch.
    ///
    /// Identity-equivalent to [`crate::mcts::SearchState::tt_key`] (same field
    /// set), but hashable in one word. Derived on demand — see the module docs
    /// for why it is deliberately not a stored field.
    #[inline]
    pub fn zobrist(&self) -> u64 {
        zobrist_key(self)
    }
}

/// A pass-through `Hasher` for keys that are ALREADY well-mixed 64-bit hashes.
///
/// `HashMap`'s default SipHash re-hashes 8 bytes on every probe; a Zobrist key
/// is already uniformly distributed, so the extra round is pure overhead. Only
/// `write_u64` is supported — feeding it anything else is a programming error
/// (a `String` key through this hasher would collide catastrophically), so the
/// other `write*` methods panic instead of silently degrading.
#[derive(Default, Clone, Copy)]
pub struct NoHashHasher(u64);

impl std::hash::Hasher for NoHashHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.0 = n;
    }
    #[inline]
    fn write_u32(&mut self, n: u32) {
        self.0 = n as u64;
    }
    fn write(&mut self, _bytes: &[u8]) {
        panic!("NoHashHasher accepts only pre-hashed u64/u32 keys");
    }
}

/// `BuildHasher` for [`NoHashHasher`] — use as
/// `HashMap<u64, V, ZobristBuildHasher>`.
pub type ZobristBuildHasher = std::hash::BuildHasherDefault<NoHashHasher>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{generate_all_moves, MoveBuf, Rng};

    /// Table sanity: every constant is distinct and non-zero. A duplicated or
    /// zero lane would make two different positions hash the same for free.
    #[test]
    fn table_lanes_are_distinct_and_nonzero() {
        let t = table();
        let mut all: Vec<u64> = Vec::new();
        for who in 0..2 {
            all.extend_from_slice(&t.pawn[who]);
            all.extend_from_slice(&t.walls_left[who]);
        }
        all.extend_from_slice(&t.wall_h);
        all.extend_from_slice(&t.wall_v);
        all.push(t.side);
        assert!(all.iter().all(|&z| z != 0), "a zero lane is a free collision");
        let n = all.len();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), n, "duplicate zobrist lanes");
    }

    /// Determinism: the table is a fixed stream, so the key of a fixed position
    /// is stable across calls (and, by construction, across runs/machines).
    #[test]
    fn key_is_stable() {
        let s = GameState::start();
        assert_eq!(zobrist_key(&s), zobrist_key(&s));
        let mut a = GameState::start();
        a.setup_wall(31, true);
        let mut b = GameState::start();
        b.setup_wall(0, false);
        assert_ne!(
            zobrist_key(&a),
            zobrist_key(&b),
            "H/V wall lanes must not alias (the old u128 XOR-fold bug)"
        );
    }

    /// THE PIN (spec G.3): over 200k random plies, the incrementally advanced
    /// key equals the from-scratch key at every ply, and undoing restores the
    /// parent key exactly.
    #[test]
    fn zobrist_incremental_matches_scratch() {
        let mut rng = Rng::new(0x2026_0811);
        let mut plies = 0u64;
        let mut games = 0u64;
        while plies < 200_000 {
            let mut s = GameState::start();
            let mut z = zobrist_key(&s);
            let mut buf = MoveBuf::new();
            let mut depth = 0;
            while !s.is_terminal() && depth < 160 {
                buf.clear();
                generate_all_moves(&s, &mut buf);
                if buf.len == 0 {
                    break;
                }
                let mv = buf.as_slice()[rng.below(buf.len as u32) as usize];
                let before = s; // pre-move copy for the delta / undo check
                let z_parent = z;
                let d = zobrist_delta(&before, mv);
                let u = s.make_move(mv);
                z = z_parent ^ d;
                assert_eq!(
                    z,
                    zobrist_key(&s),
                    "incremental key drifted at ply {depth} of game {games} ({mv:?})"
                );
                // Undo must restore both the state and (via the same delta) the key.
                let mut probe = s;
                probe.undo_move(&u);
                assert_eq!(probe, before, "undo_move must restore the state");
                assert_eq!(
                    zobrist_unmake(z, &before, mv),
                    z_parent,
                    "unmake must restore the parent key"
                );
                assert_eq!(zobrist_key(&probe), z_parent);
                depth += 1;
                plies += 1;
            }
            games += 1;
        }
        println!("zobrist: {plies} plies over {games} games verified");
    }

    /// No 64-bit collision over a large reachable sample: any two states with
    /// the same zobrist key must have the same full `tt_key`. (The spec's
    /// "10M states" is a soak target; the committed test uses 1M so
    /// `cargo test --release` stays a few seconds, and mcgs verifies every
    /// merge at runtime anyway.)
    #[test]
    fn zobrist_no_collisions_in_sample() {
        use crate::mcts::SearchState;
        use std::collections::HashMap;
        let mut rng = Rng::new(0xC0FF_EE01);
        let mut seen: HashMap<u64, (u64, u64, u64)> = HashMap::with_capacity(1 << 20);
        let mut buf = MoveBuf::new();
        let target = 1_000_000usize;
        let mut collisions = 0u32;
        while seen.len() < target {
            let mut s = GameState::start();
            let mut depth = 0;
            while !s.is_terminal() && depth < 140 && seen.len() < target {
                buf.clear();
                generate_all_moves(&s, &mut buf);
                if buf.len == 0 {
                    break;
                }
                let full = SearchState::tt_key(&s).unwrap();
                let z = zobrist_key(&s);
                match seen.get(&z) {
                    Some(&prev) if prev != full => {
                        collisions += 1;
                        eprintln!("COLLISION z={z:#x}: {prev:?} vs {full:?}");
                    }
                    Some(_) => {}
                    None => {
                        seen.insert(z, full);
                    }
                }
                let mv = buf.as_slice()[rng.below(buf.len as u32) as usize];
                s.make_move(mv);
                depth += 1;
            }
        }
        assert_eq!(collisions, 0, "{collisions} zobrist collisions over {target} states");
        println!("zobrist: {} distinct states, 0 collisions", seen.len());
    }
}
