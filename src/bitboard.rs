//! Core `u128` bitboard layout, precomputed masks, the wall->edge projection
//! tables, and the flood-fill reachability primitive.
//!
//! Cell indexing: `cell = row*9 + col`, `row,col in 0..9`, so cells occupy the
//! low 81 bits of a `u128`. `row 0` is one edge, `row 8` the opposite. The high
//! 47 bits are always kept zero (masked with [`BOARD`]) so shift/popcount tricks
//! stay valid.

/// Bits 0..81 set: the set of valid cells.
pub const BOARD: u128 = (1u128 << 81) - 1;

/// `cell(r, c)` -> linear index `r*9 + c`.
#[inline]
pub const fn cell(r: u32, c: u32) -> u32 {
    r * 9 + c
}

/// `slot(sr, sc)` -> linear wall-slot index `sr*8 + sc` (8x8 interior grid).
#[inline]
pub const fn slot(sr: u32, sc: u32) -> u32 {
    sr * 8 + sc
}

/// Column mask: the 9 cells of column `c` (bits `c, c+9, c+18, ...`).
const fn col_mask(c: u32) -> u128 {
    let mut m = 0u128;
    let mut r = 0;
    while r < 9 {
        m |= 1u128 << (9 * r + c);
        r += 1;
    }
    m
}

/// Row mask: the 9 contiguous cells of row `r`.
const fn row_mask(r: u32) -> u128 {
    0x1FFu128 << (9 * r)
}

/// West file (col 0) and east file (col 8) — the wraparound guards.
pub const COL0: u128 = col_mask(0);
pub const COL8: u128 = col_mask(8);

pub const ROW0: u128 = row_mask(0);
pub const ROW8: u128 = row_mask(8);

/// Goal rows. Player 0 (starts row 0) must reach ROW8; player 1 the reverse.
pub const GOAL: [u128; 2] = [ROW8, ROW0];

/// Start cells: P0 at (row0,col4)=4, P1 at (row8,col4)=76.
pub const START_CELL: [u8; 2] = [cell(0, 4) as u8, cell(8, 4) as u8];
/// Walls each player starts with.
pub const START_WALLS: u8 = 10;

// ---------------------------------------------------------------------------
// Wall -> edge-bit projection tables.
//
// A wall is 2 cells long, so it severs exactly two parallel edges:
//   * Horizontal wall at slot (sr,sc) blocks the SOUTH edges of cells (sr,sc)
//     and (sr,sc+1)  -> two bits in `hblock`.
//   * Vertical   wall at slot (sr,sc) blocks the EAST  edges of cells (sr,sc)
//     and (sr+1,sc)  -> two bits in `vblock`.
// ---------------------------------------------------------------------------

const fn build_hmask() -> [u128; 64] {
    let mut a = [0u128; 64];
    let mut sr = 0usize;
    while sr < 8 {
        let mut sc = 0usize;
        while sc < 8 {
            let base = sr * 9 + sc; // cell(sr,sc)
            a[sr * 8 + sc] = 0b11u128 << base; // cells (sr,sc) and (sr,sc+1)
            sc += 1;
        }
        sr += 1;
    }
    a
}

const fn build_vmask() -> [u128; 64] {
    let mut a = [0u128; 64];
    let mut sr = 0usize;
    while sr < 8 {
        let mut sc = 0usize;
        while sc < 8 {
            let base = sr * 9 + sc; // cell(sr,sc)
            a[sr * 8 + sc] = (1u128 | (1u128 << 9)) << base; // (sr,sc) and (sr+1,sc)
            sc += 1;
        }
        sr += 1;
    }
    a
}

/// `HMASK[slot]` = bits to OR into `hblock` for a horizontal wall at `slot`.
pub static HMASK: [u128; 64] = build_hmask();
/// `VMASK[slot]` = bits to OR into `vblock` for a vertical wall at `slot`.
pub static VMASK: [u128; 64] = build_vmask();

// ---------------------------------------------------------------------------
// Wall-endpoint "post" lattice + the union-find skip optimisation.
//
// Posts are grid-line intersections at integer coords (gr,gc), gr,gc in 0..=9,
// post id = gr*10 + gc (0..=99, fits a u8). A wall is 2 units long, so it passes
// through 3 collinear posts A-M-B (two endpoints + a midpoint) and contributes
// two unit edges A-M and M-B to the "obstacle graph" (border rails + placed
// walls).
//
// EXACT skip rule: a candidate wall can disconnect the board *only if* adding
// its two edges creates a cycle in the obstacle graph -- i.e. at least two of
// its three posts {A,M,B} already lie in the same component. (The earlier
// "both far endpoints anchored" shortcut is WRONG: a wall can complete a barrier
// using just half its length, with its MIDPOINT as one anchor.) If no cycle is
// formed the wall is a forest edge and provably cannot enclose any region, so
// the flood-fill is skipped. This is differentially proven against a BFS oracle.
// ---------------------------------------------------------------------------

/// The 3 post ids (A, M, B) of each horizontal wall slot.
const fn build_h_post_ids() -> [[u8; 3]; 64] {
    let mut a = [[0u8; 3]; 64];
    let mut sr = 0usize;
    while sr < 8 {
        let mut sc = 0usize;
        while sc < 8 {
            let gr = sr + 1; // grid line between cell-rows sr and sr+1
            a[sr * 8 + sc] = [
                (gr * 10 + sc) as u8,
                (gr * 10 + sc + 1) as u8,
                (gr * 10 + sc + 2) as u8,
            ];
            sc += 1;
        }
        sr += 1;
    }
    a
}

/// The 3 post ids (A, M, B) of each vertical wall slot.
const fn build_v_post_ids() -> [[u8; 3]; 64] {
    let mut a = [[0u8; 3]; 64];
    let mut sr = 0usize;
    while sr < 8 {
        let mut sc = 0usize;
        while sc < 8 {
            let gc = sc + 1; // grid line between cell-cols sc and sc+1
            a[sr * 8 + sc] = [
                (sr * 10 + gc) as u8,
                ((sr + 1) * 10 + gc) as u8,
                ((sr + 2) * 10 + gc) as u8,
            ];
            sc += 1;
        }
        sr += 1;
    }
    a
}

pub static H_POST_IDS: [[u8; 3]; 64] = build_h_post_ids();
pub static V_POST_IDS: [[u8; 3]; 64] = build_v_post_ids();

/// Union-find parent template with every border post pre-merged to post 0
/// (post (0,0), itself a border post). Non-border posts point to themselves.
/// Each `Dsu` starts from a copy of this and unions the placed walls on top.
const fn build_base_parent() -> [u8; 100] {
    let mut p = [0u8; 100];
    let mut i = 0;
    while i < 100 {
        p[i] = i as u8;
        i += 1;
    }
    let mut gr = 0usize;
    while gr <= 9 {
        let mut gc = 0usize;
        while gc <= 9 {
            if gr == 0 || gr == 9 || gc == 0 || gc == 9 {
                p[gr * 10 + gc] = 0; // every border post -> rep 0
            }
            gc += 1;
        }
        gr += 1;
    }
    p[0] = 0;
    p
}

pub static BASE_PARENT: [u8; 100] = build_base_parent();

/// Union-by-rank rank template matching [`BASE_PARENT`]. The border rep (post 0)
/// is seeded to a rank larger than any interior post can ever reach (interior
/// unions over 100 nodes cap rank near `log2(100) ~ 7`), so the big
/// border-connected component always keeps post 0 as its root. This keeps the
/// no-path-compression `find` shallow for the common (border-reachable) case and
/// guarantees post 0's rank never changes (so rollback never has to touch it).
const fn build_base_rank() -> [u8; 100] {
    let mut r = [0u8; 100];
    r[0] = 64;
    r
}

pub static BASE_RANK: [u8; 100] = build_base_rank();

// ---------------------------------------------------------------------------
// Flood fill.
//
// One BFS expansion layer of a reachable-cell set `r`. Each direction's wall
// test picks the operand that is pre-aligned for source-side (pre-shift `&`) or
// target-side (post-shift `&`) semantics:
//   south: source-side hblock,  north: target-side hblock
//   east:  source-side vblock,  west:  target-side vblock
// `& !COL8` kills the col-8 -> next/prev-row wraparound that a +/-1 shift would
// otherwise leak (a +/-9 shift preserves the column, so N/S need no col guard).
// ---------------------------------------------------------------------------

#[inline(always)]
pub fn flood_step(r: u128, hblock: u128, vblock: u128) -> u128 {
    let s = ((r & !hblock) << 9) & BOARD;
    let n = (r >> 9) & !hblock;
    let e = ((r & !vblock & !COL8) << 1) & BOARD;
    let w = (r >> 1) & !vblock & !COL8;
    r | s | n | e | w
}

/// Does the reachable set seeded at `start` ever touch `goal`, given the wall
/// edge boards? Fixed-point flood with early-out; goal is tested *before* the
/// no-growth check so a start already on the goal is reported immediately.
#[inline]
pub fn reaches(start: u128, goal: u128, hblock: u128, vblock: u128) -> bool {
    let mut f = start;
    loop {
        if f & goal != 0 {
            return true;
        }
        let nf = flood_step(f, hblock, vblock);
        if nf == f {
            return false; // closure reached, goal never touched
        }
        f = nf;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_board_is_fully_connected_from_every_corner() {
        for &corner in &[cell(0, 0), cell(0, 8), cell(8, 0), cell(8, 8)] {
            let mut f = 1u128 << corner;
            loop {
                let nf = flood_step(f, 0, 0);
                if nf == f {
                    break;
                }
                f = nf;
            }
            assert_eq!(f, BOARD, "corner {corner} did not reach the whole board");
        }
    }

    #[test]
    fn no_column_wraparound() {
        // Flood from col8 must never reach col0 of the adjacent row in one step.
        let src = 1u128 << cell(4, 8);
        let next = flood_step(src, 0, 0);
        assert_eq!(next & (1u128 << cell(5, 0)), 0);
        assert_eq!(next & (1u128 << cell(3, 8)), 1u128 << cell(3, 8)); // north ok
    }

    #[test]
    fn hmask_vmask_match_geometry() {
        // H at slot (3,4) blocks south edges of cells (3,4) and (3,5).
        let s = slot(3, 4) as usize;
        assert_eq!(HMASK[s], (1u128 << cell(3, 4)) | (1u128 << cell(3, 5)));
        // V at slot (3,4) blocks east edges of cells (3,4) and (4,4).
        assert_eq!(VMASK[s], (1u128 << cell(3, 4)) | (1u128 << cell(4, 4)));
    }
}
