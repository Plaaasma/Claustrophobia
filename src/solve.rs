//! Certified-endgame machinery (soft-solve program, part 1):
//!
//! 1. [`Oracle`] — the hands-empty retrograde oracle from [`crate::race_solve`],
//!    MEMOIZED per wall board so it can serve in-tree leaf queries at O(1)
//!    after a one-time ~13k-state DP build (few ms). Exact WIN/LOSS/DRAW +
//!    mate distance for every pawn configuration on a frozen wall board.
//! 2. [`proof_value`] — a bounded full-width proof search for LOW-WALL
//!    positions (total walls in hand <= k): both WIN and LOSS provable, draws
//!    and blown budgets come back unproven (safe). Bottoms out at terminals
//!    and at hands-empty positions via the oracle.
//! 3. The MCTS leaf hook (see `solver_value` in mcts.rs) consults both under
//!    `QUORIDOR_ORACLE=1` / `QUORIDOR_SOLVE_KMAX=n` — opt-in, off by default,
//!    so farm self-play and gating are byte-identical unless enabled.
//!
//! Soundness: proofs bottom out ONLY at real goal arrivals or oracle-exact
//! states, under a strictly decreasing depth; the memo stores COMPLETED
//! evaluations only. Cycles/draws surface as unproven, never as wins/losses
//! (same discipline as `forced_win_move`, see theory.md §3).

use std::collections::HashMap;
use std::collections::VecDeque;
use std::sync::Arc;

use crate::{generate_all_moves, GameState, Move, MoveBuf};

/// Exact solution of the pawn-only game on one frozen wall board.
/// Indexed by `(p0 * 81 + p1) * 2 + side`.
pub struct OracleTable {
    /// 0 = draw/unreachable, 1 = WIN for the side to move, 2 = LOSS for it.
    pub status: Vec<u8>,
    /// Plies to the forced end under optimal play (min for WIN, max for LOSS).
    pub dist: Vec<u16>,
}

#[inline]
fn oidx(p0: u8, p1: u8, stm: u8) -> usize {
    (p0 as usize) * 162 + (p1 as usize) * 2 + stm as usize
}

/// Public form of the [`OracleTable`] row index — `(p0 * 81 + p1) * 2 + side`.
/// Exposed so external known-answer harnesses can address the raw table.
#[inline]
pub fn oracle_index(p0: u8, p1: u8, side: u8) -> usize {
    oidx(p0, p1, side)
}

impl OracleTable {
    /// Exact verdict for one table row, in the side-to-move frame.
    /// `None` for rows the retrograde left unlabelled — those are DRAWS by the
    /// loopy-game semantics (see [`solve_board`]), which [`Exact::Draw`]
    /// expresses; this accessor returns `Some(Exact::Draw)` for them, and is
    /// therefore total.
    #[inline]
    pub fn exact(&self, p0: u8, p1: u8, side: u8) -> Exact {
        let i = oidx(p0, p1, side);
        match self.status[i] {
            1 => Exact::Win(self.dist[i]),
            2 => Exact::Loss(self.dist[i]),
            _ => Exact::Draw,
        }
    }
}

/// Exact verdict for a hands-empty position, in the SIDE-TO-MOVE frame.
/// `u16` payload = distance to mate in plies (min for a win — fastest mate;
/// max for a loss — longest resistance). A draw has no mate distance.
///
/// This is the information [`Oracle::value`]'s `(i8, u16)` form carries and
/// that `race_solve` throws away: `race_solve` collapses DRAW and LOSS into
/// `mover_wins == false`, so a held draw is indistinguishable from a lost race.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Exact {
    Win(u16),
    Loss(u16),
    Draw,
}

impl Exact {
    /// `+1` / `-1` / `0` in the side-to-move frame.
    #[inline]
    pub fn sign(self) -> i8 {
        match self {
            Exact::Win(_) => 1,
            Exact::Loss(_) => -1,
            Exact::Draw => 0,
        }
    }
    /// Distance to mate in plies, `None` for a draw.
    #[inline]
    pub fn dtm(self) -> Option<u16> {
        match self {
            Exact::Win(d) | Exact::Loss(d) => Some(d),
            Exact::Draw => None,
        }
    }
    /// Undiscounted value target in the side-to-move frame.
    #[inline]
    pub fn value(self) -> f32 {
        self.sign() as f32
    }
}

/// Build the exact retrograde table for `s`'s wall board (pawn/side of `s`
/// are irrelevant; walls_left is forced to [0,0] for the template).
///
/// LAYERED BFS RETROGRADE (data_audit finding 5c): the original in-place
/// Gauss-Seidel sweep froze `dist` at the sweep that FIRST labelled a cell,
/// which over-stated DTM on ~1.9% of decided cells (measured worst: 17 vs
/// true 13) — statuses were correct, distances were not. This derivation
/// processes labels in non-decreasing distance order, so a WIN cell's `dist`
/// is the true minimum (fastest mate) and a LOSS cell's `dist` the true
/// maximum (longest resistance): WIN(d) ⇔ some losing child at d-1 (or a
/// terminal move, d = 1); LOSS(d) ⇔ every child is an opponent WIN and
/// 1 + max(child dist) = d. Pinned by `oracle_dtm_bellman_consistent`.
pub fn solve_board(s: &GameState) -> OracleTable {
    let mut tmpl = *s;
    tmpl.walls_left = [0, 0];

    const N: usize = 81 * 81 * 2;
    let mut status = vec![0u8; N];
    let mut dist = vec![0u16; N];
    // Reverse edges over the valid non-terminal state set, plus per-state
    // bookkeeping for the LOSS rule: how many successors are still unlabelled
    // (a LOSS needs ALL of them proven opponent wins) and the running max of
    // labelled successors' win distances.
    let mut preds: Vec<Vec<u32>> = vec![Vec::new(); N];
    let mut unresolved = vec![0u16; N];
    let mut max_win = vec![0u16; N];
    let mut queue: VecDeque<u32> = VecDeque::new();
    let mut buf = MoveBuf::new();
    for p0 in 0u8..81 {
        for p1 in 0u8..81 {
            if p0 == p1 || p0 >= 72 || p1 <= 8 {
                continue;
            }
            for stm in 0u8..2 {
                let i = oidx(p0, p1, stm);
                let mut st = tmpl;
                st.pawn = [p0, p1];
                st.side = stm;
                buf.clear();
                generate_all_moves(&st, &mut buf);
                let mut has_terminal = false;
                let mut n_succ = 0u16;
                for &mv in buf.as_slice() {
                    let mut c = st;
                    c.make_move(mv);
                    // The mover reaching its goal row ends the game — that
                    // successor is not a table state.
                    let terminal = if stm == 0 { c.pawn[0] >= 72 } else { c.pawn[1] <= 8 };
                    if terminal {
                        has_terminal = true;
                    } else {
                        preds[oidx(c.pawn[0], c.pawn[1], c.side)].push(i as u32);
                        n_succ += 1;
                    }
                }
                unresolved[i] = n_succ;
                if has_terminal {
                    // A terminal move is the fastest possible win: WIN in 1.
                    status[i] = 1;
                    dist[i] = 1;
                    queue.push_back(i as u32);
                }
                // A moveless, terminal-less cell (unreachable in practice)
                // stays status 0 — matching the historical DP, which never
                // declared a LOSS over an empty move list.
            }
        }
    }

    // FIFO pops arrive in non-decreasing dist order (every push is popped
    // dist + 1), which is what makes first-label-wins yield the minimum for
    // WIN and the all-children max exact for LOSS.
    while let Some(u) = queue.pop_front() {
        let u = u as usize;
        let (su, du) = (status[u], dist[u]);
        for pi in 0..preds[u].len() {
            let p = preds[u][pi] as usize;
            if su == 2 {
                // u is LOST for its mover: the predecessor wins by moving there.
                if status[p] == 0 {
                    status[p] = 1;
                    dist[p] = du + 1;
                    queue.push_back(p as u32);
                }
            } else {
                // u is WON for its mover: that predecessor move is losing.
                let line = du + 1;
                if line > max_win[p] {
                    max_win[p] = line;
                }
                unresolved[p] -= 1;
                if unresolved[p] == 0 && status[p] == 0 {
                    status[p] = 2;
                    dist[p] = max_win[p];
                    queue.push_back(p as u32);
                }
            }
        }
    }
    OracleTable { status, dist }
}

/// LRU-memoized oracle: one [`OracleTable`] per wall board, keyed on the
/// exact blocked-edge sets. Sized for a search tree's wall diversity — a
/// hands-empty subtree has ONE board, an in-tree band query a handful.
pub struct Oracle {
    cache: HashMap<(u128, u128), Arc<OracleTable>>,
    order: VecDeque<(u128, u128)>,
    cap: usize,
    pub builds: u64,
    pub hits: u64,
}

impl Oracle {
    pub fn new(cap: usize) -> Self {
        Oracle { cache: HashMap::new(), order: VecDeque::new(), cap: cap.max(1), builds: 0, hits: 0 }
    }

    pub fn table(&mut self, s: &GameState) -> Arc<OracleTable> {
        let key = (s.hblock, s.vblock);
        if let Some(t) = self.cache.get(&key) {
            self.hits += 1;
            return Arc::clone(t);
        }
        let t = Arc::new(solve_board(s));
        self.builds += 1;
        if self.cache.len() >= self.cap {
            if let Some(old) = self.order.pop_front() {
                self.cache.remove(&old);
            }
        }
        self.order.push_back(key);
        self.cache.insert(key, Arc::clone(&t));
        t
    }

    /// Exact value for a HANDS-EMPTY position (both walls_left == 0), in the
    /// side-to-move frame: `+1` win, `-1` loss, `0` draw — with mate distance.
    /// Returns `None` if the position still has walls in hand (not this
    /// oracle's domain) or is terminal.
    pub fn value(&mut self, s: &GameState) -> Option<(i8, u16)> {
        if s.walls_left != [0, 0] || s.is_terminal() {
            return None;
        }
        let t = self.table(s);
        let i = oidx(s.pawn[0], s.pawn[1], s.side);
        Some(match t.status[i] {
            1 => (1, t.dist[i]),
            2 => (-1, t.dist[i]),
            _ => (0, 0),
        })
    }

    /// Oracle-optimal move for a hands-empty position: fastest win, else any
    /// draw-holding move, else longest resistance. `None` off-domain.
    pub fn best_move(&mut self, s: &GameState) -> Option<(Move, i8, u16)> {
        if s.walls_left != [0, 0] || s.is_terminal() {
            return None;
        }
        let t = self.table(s);
        let mut buf = MoveBuf::new();
        generate_all_moves(s, &mut buf);
        let _stm = s.side;
        let mut best: Option<(Move, u8, u16)> = None;
        for &mv in buf.as_slice() {
            let mut c = *s;
            c.make_move(mv);
            let (class, d) = if c.is_terminal() {
                (0u8, 1u16)
            } else {
                let j = oidx(c.pawn[0], c.pawn[1], c.side);
                match t.status[j] {
                    2 => (0, t.dist[j] + 1),
                    0 => (1, 0),
                    _ => (2, t.dist[j] + 1),
                }
            };
            let better = match best {
                None => true,
                Some((_, bc, bd)) => {
                    class < bc
                        || (class == bc && ((class == 0 && d < bd) || (class == 2 && d > bd)))
                }
            };
            if better {
                best = Some((mv, class, d));
            }
        }
        best.map(|(mv, class, d)| (mv, if class == 0 { 1 } else if class == 2 { -1 } else { 0 }, d))
    }
}

// ---------------------------------------------------------------------------
// solve_endgame — the public face of the hands-(0,0) oracle (sprint item A)
// ---------------------------------------------------------------------------

/// Exact verdict for a HANDS-EMPTY position (`walls_left == [0, 0]`).
///
/// `None` iff walls are still in hand (not this oracle's domain), the position
/// is terminal, or the zugzwang guard refuses (see
/// [`crate::endgame::endgame_entry_ok`] — inert at hands-empty, shipped anyway
/// because it is O(1) and it is the exact shape of the counterexamples that
/// broke the F certificate at 5×5 k=2).
///
/// # Coexistence with `race_solve`
///
/// | condition | who answers |
/// |---|---|
/// | `walls_left == [0, 0]` | **`solve_endgame` supersedes** — it returns DRAW and DTM |
/// | `walls_left[opp] == 0 && walls_left[me] > 0` | `race_solve` only (outside this domain) |
/// | anything else | neither — search |
///
/// `race_solve` must NOT be deleted: it is the only prover for the
/// `opp == 0, me > 0` stratum and is pinned by `tests/race_rulebook_tests.rs`.
pub fn solve_endgame(s: &GameState, oracle: &mut Oracle) -> Option<Exact> {
    if s.walls_left != [0, 0] || s.is_terminal() || !crate::endgame::endgame_entry_ok(s) {
        return None;
    }
    let t = oracle.table(s);
    Some(t.exact(s.pawn[0], s.pawn[1], s.side))
}

/// Oracle-optimal move + the exact verdict: fastest win, else a draw-holding
/// move, else longest resistance. `None` off-domain (same gate as
/// [`solve_endgame`]).
pub fn solve_endgame_move(s: &GameState, oracle: &mut Oracle) -> Option<(Move, Exact)> {
    if s.walls_left != [0, 0] || s.is_terminal() || !crate::endgame::endgame_entry_ok(s) {
        return None;
    }
    let (mv, sign, d) = oracle.best_move(s)?;
    let ex = match sign {
        1 => Exact::Win(d),
        -1 => Exact::Loss(d),
        _ => Exact::Draw,
    };
    Some((mv, ex))
}

/// Thread-local-oracle convenience wrapper for call sites with no oracle to
/// thread through (eval, webserve). Shares `TL_ORACLE` (cap 64) with the leaf
/// hook, so a search and an eval driver on the same thread reuse one table.
pub fn solve_endgame_tl(s: &GameState) -> Option<Exact> {
    TL_ORACLE.with(|o| solve_endgame(s, &mut o.borrow_mut()))
}

/// [`solve_endgame_move`] against the thread-local oracle.
pub fn solve_endgame_move_tl(s: &GameState) -> Option<(Move, Exact)> {
    TL_ORACLE.with(|o| solve_endgame_move(s, &mut o.borrow_mut()))
}

/// Budget knobs for [`proof_value`].
#[derive(Clone, Copy)]
pub struct ProofCaps {
    /// Hard node budget for one proof attempt.
    pub nodes: usize,
    /// Ply horizon; deeper wins/losses stay unproven (sound).
    pub depth: u8,
}

impl Default for ProofCaps {
    fn default() -> Self {
        ProofCaps { nodes: 50_000, depth: 40 }
    }
}

/// Full-width bounded proof search for LOW-WALL positions.
///
/// Returns `Some(+1)` iff the side to move has a PROVEN forced win within the
/// caps, `Some(-1)` iff PROVEN lost (every move leads to a proven opponent
/// win), `None` otherwise (unknown/draw/budget). Unlike `forced_win_move`,
/// BOTH sides keep their full move sets (walls included), so LOSS proofs are
/// sound too. Bottoms out at terminals and at hands-empty states (oracle).
pub fn proof_value(s: &GameState, caps: ProofCaps, oracle: &mut Oracle) -> Option<i8> {
    proof_value_dist(s, caps, oracle).map(|(v, _)| v)
}

/// [`proof_value`] plus the PROVEN LINE LENGTH in plies (the label-discount
/// seam, data_audit finding 5b): a win's distance is the length of the found
/// winning line (an upper bound on optimal DTM — the search proves signs, it
/// does not minimize), a loss's distance is 1 + the max over the children's
/// proven win lines; hands-empty bottom-outs inherit the oracle's exact DTM.
/// The SIGN is ground truth; the distance is a sound line length for
/// magnitude discounting, not an exact DTM.
///
/// Memo stores completed verdicts only, keyed on the exact position; depth
/// strictly decreases along every path, so cycles can never be proven.
pub fn proof_value_dist(
    s: &GameState,
    caps: ProofCaps,
    oracle: &mut Oracle,
) -> Option<(i8, u16)> {
    type Key = (u64, u64, u8, u8, u8, u8, u8);
    #[inline]
    fn key(s: &GameState) -> Key {
        (s.wall_h, s.wall_v, s.pawn[0], s.pawn[1], s.walls_left[0], s.walls_left[1], s.side)
    }
    struct Ctx<'a> {
        memo: HashMap<Key, (i8, u16)>, // ±1 proven + line length (stm frame)
        nodes: usize,
        budget: usize,
        oracle: &'a mut Oracle,
    }
    // Returns Some((±1, plies)) proven for the side to move of `s`, None unknown.
    fn go(s: &GameState, depth: u8, ctx: &mut Ctx) -> Option<(i8, u16)> {
        ctx.nodes += 1;
        if ctx.nodes > ctx.budget || depth == 0 {
            return None;
        }
        if s.walls_left == [0, 0] {
            return ctx
                .oracle
                .value(s)
                .and_then(|(v, d)| if v == 0 { None } else { Some((v, d)) });
        }
        let k = key(s);
        if let Some(&v) = ctx.memo.get(&k) {
            return Some(v);
        }
        let mut buf = MoveBuf::new();
        generate_all_moves(s, &mut buf);
        // Pass 1: any immediate goal arrival wins BEFORE any recursion —
        // otherwise sibling subtrees can burn the whole budget first.
        for &mv in buf.as_slice() {
            let mut c = *s;
            c.make_move(mv);
            if c.is_terminal() {
                ctx.memo.insert(k, (1, 1));
                return Some((1, 1));
            }
        }
        let mut all_lost = true; // every child a proven opponent win?
        let mut worst: u16 = 0; // longest proven resistance among lost lines
        for &mv in buf.as_slice() {
            let mut c = *s;
            c.make_move(mv);
            match go(&c, depth - 1, ctx) {
                Some((v, d)) if v < 0 => {
                    // Opponent proven lost there => our win, via a d+1-ply line.
                    let r = (1, d.saturating_add(1));
                    ctx.memo.insert(k, r);
                    return Some(r);
                }
                Some((_, d)) => {
                    // child is an opponent win — keeps LOSS alive
                    worst = worst.max(d.saturating_add(1));
                }
                None => all_lost = false,
            }
            if ctx.nodes > ctx.budget {
                // Budget blown mid-scan: a LOSS claim would be incomplete.
                return None;
            }
        }
        if all_lost && !buf.as_slice().is_empty() {
            let r = (-1, worst);
            ctx.memo.insert(k, r);
            return Some(r);
        }
        None
    }
    let mut ctx = Ctx { memo: HashMap::new(), nodes: 0, budget: caps.nodes, oracle };
    go(s, caps.depth, &mut ctx)
}

/// Total walls still in hand — the "band" gate for in-tree proof attempts.
#[inline]
pub fn walls_in_hand(s: &GameState) -> u8 {
    s.walls_left[0] + s.walls_left[1]
}

// ---- env-gated leaf-hook configuration (read once) ----

/// `QUORIDOR_ORACLE=1` enables exact hands-empty leaf values.
pub fn oracle_enabled() -> bool {
    static CELL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| std::env::var("QUORIDOR_ORACLE").ok().as_deref() == Some("1"))
}

/// `QUORIDOR_BITMASK_RULES=1` enables the certified PIN / stuck-under-MONO leaf
/// verdicts ([`crate::endgame::bitmask_terminal_win`]) INDEPENDENTLY of the
/// oracle table. `QUORIDOR_ORACLE=1` implies it — the rules are a strictly
/// cheaper prefix of the same answer on the hands-empty stratum, and they also
/// cover the wider `walls_left[opp] == 0` domain. Default off.
pub fn bitmask_rules_enabled() -> bool {
    static CELL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| std::env::var("QUORIDOR_BITMASK_RULES").ok().as_deref() == Some("1"))
}

/// `QUORIDOR_EVAL_ORACLE=1` makes the evaluation-match drivers play the
/// oracle-optimal move at hands-empty positions instead of searching
/// (`src/eval.rs`). **Default off — it changes gate results, so turning it on
/// in a gate/farm config is its own cert.**
pub fn eval_oracle_enabled() -> bool {
    static CELL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| std::env::var("QUORIDOR_EVAL_ORACLE").ok().as_deref() == Some("1"))
}

/// `QUORIDOR_SOLVE_KMAX=n` enables in-tree proof attempts when
/// `walls_in_hand <= n` (0 = off, the default).
pub fn solve_kmax() -> u8 {
    static CELL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| {
        std::env::var("QUORIDOR_SOLVE_KMAX").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
    })
}

/// `QUORIDOR_SOLVE_NODES=n` proof node budget per leaf attempt (default 20k —
/// a leaf attempt must stay far cheaper than the NN eval it replaces).
pub fn solve_nodes() -> usize {
    static CELL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| {
        std::env::var("QUORIDOR_SOLVE_NODES").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000)
    })
}

/// `QUORIDOR_EXACT_LABELS=1` enables exact value labels in self-play sample
/// generation (see `play_self_play_game_batched`).
pub fn exact_labels_enabled() -> bool {
    static CELL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| std::env::var("QUORIDOR_EXACT_LABELS").ok().as_deref() == Some("1"))
}

/// `QUORIDOR_EXACT_KMAX=n` — proof-band gate for exact labels (default 2).
pub fn exact_kmax() -> u8 {
    static CELL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| {
        std::env::var("QUORIDOR_EXACT_KMAX").ok().and_then(|v| v.parse().ok()).unwrap_or(2)
    })
}

/// `QUORIDOR_EXACT_NODES=n` — proof node budget per label attempt (default 30k).
pub fn exact_nodes() -> usize {
    static CELL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| {
        std::env::var("QUORIDOR_EXACT_NODES").ok().and_then(|v| v.parse().ok()).unwrap_or(30_000)
    })
}

/// Exact stm-frame value TARGET for a sampled self-play position, or NaN when
/// unprovable / disabled. Hands-empty: oracle-exact with true mate distance.
/// Low-wall band (walls_in_hand <= QUORIDOR_EXACT_KMAX): proven ±1 from the
/// bounded proof search, discounted by the proven line length.
///
/// DISCOUNT CONVENTION (data_audit finding 5a/5b): the exponent matches the
/// outcome path's `z * gamma^(T-1-ply)` — a position `d` plies from the
/// forced end gets exponent `d - 1`, so the position that DELIVERS the win
/// keeps its full ±1 exactly like `assign_values_discounted_at`. The old code
/// used `gamma^d` on the oracle branch (off by one on 31/31 audited one-hot
/// rows) and undiscounted ±1.0 on the proof branch (a wall-count-correlated
/// value step on 1.3% of rows).
pub fn exact_label(s: &GameState, oracle: &mut Oracle, discount: f32) -> f32 {
    if !exact_labels_enabled() || s.is_terminal() {
        return f32::NAN;
    }
    exact_label_with(s, oracle, discount, exact_kmax(), exact_nodes())
}

/// Env-free core of [`exact_label`] (`kmax`/`nodes` passed explicitly so tests
/// can pin the label arithmetic without touching `QUORIDOR_EXACT_*`).
pub fn exact_label_with(
    s: &GameState,
    oracle: &mut Oracle,
    discount: f32,
    kmax: u8,
    nodes: usize,
) -> f32 {
    if s.is_terminal() {
        return f32::NAN;
    }
    // Outcome-path exponent for a position `d` plies from the forced end.
    let disc = |v: i8, d: u16| (v as f32) * discount.powi((d as i32 - 1).max(0));
    if s.walls_left == [0, 0] {
        if let Some((v, d)) = oracle.value(s) {
            return match v {
                0 => 0.0,
                _ => disc(v, d),
            };
        }
    } else if walls_in_hand(s) <= kmax {
        let caps = ProofCaps { nodes, depth: 40 };
        if let Some((v, d)) = proof_value_dist(s, caps, oracle) {
            return disc(v, d);
        }
    }
    f32::NAN
}

thread_local! {
    static TL_ORACLE: std::cell::RefCell<Oracle> = std::cell::RefCell::new(Oracle::new(64));
}

/// The leaf-hook body used by `SearchState::solver_value` for [`GameState`]:
/// exact ±1 for hands-empty positions (oracle), certified ±1 from the
/// one-bitmask terminal rules, and proven low-wall positions (bounded proof
/// search). Draws and unproven positions return `None` — a 0.0 return would
/// corrupt the proven-flag backup, so only ±1 ever escapes. (A.3.1: shipping
/// the DRAW as an exact 0.0 needs a widened `Node::proven`; v1 leaves draws as
/// `None` and delivers them through `solve_endgame` / the eval + webserve hooks
/// instead. Zero risk, zero search change.)
pub fn leaf_exact_value(s: &GameState) -> Option<f32> {
    // T-3 disjoint-bundle cutoff (engine sprint item D.3, QUORIDOR_T3_CUTOFF=1,
    // default off). Two BFS + a bitmask AND, so it is a strictly cheaper prefix
    // of the oracle's 13k-state DP on the positions it decides. SOUND, NOT
    // CLOSED: it is used here only to STOP a search (an exact leaf value), never
    // as an induction hypothesis. Gated to hands-empty + <= 2 placed walls.
    if crate::endgame::t3_cutoff_enabled() {
        if let Some(v) = crate::endgame::t3_bundle_cutoff(s) {
            return Some(v as f32);
        }
    }
    // ZUGZWANG GUARD (solve_draw §5.4): a mover with no pawn move but walls
    // still in hand is outside every frozen-board rule's domain. Runtime
    // refusal, not just a debug_assert — it is O(1).
    if !crate::endgame::endgame_entry_ok(s) {
        return None;
    }
    // Item B: two certified one-bitmask WIN rules, tested BEFORE the oracle so
    // a PIN hit costs ~one BFS where the oracle would cost a 13k-state DP.
    // Their domain (opponent hand empty) is strictly wider than the oracle's.
    if (oracle_enabled() || bitmask_rules_enabled())
        && crate::endgame::bitmask_terminal_win(s) == Some(true)
    {
        return Some(1.0);
    }
    if oracle_enabled() && s.walls_left == [0, 0] {
        return TL_ORACLE.with(|o| {
            o.borrow_mut().value(s).and_then(|(v, _)| match v {
                1 => Some(1.0),
                -1 => Some(-1.0),
                _ => None,
            })
        });
    }
    let kmax = solve_kmax();
    if kmax > 0 && walls_in_hand(s) <= kmax {
        return TL_ORACLE.with(|o| {
            let mut o = o.borrow_mut();
            let caps = ProofCaps { nodes: solve_nodes(), depth: 40 };
            proof_value(s, caps, &mut o).map(|v| v as f32)
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::race_solve;

    fn scramble(seed: u64) -> GameState {
        // Deterministic pseudo-random playout to a mid/endgame position.
        let mut s = GameState::start();
        let mut x = seed | 1;
        let mut buf = MoveBuf::new();
        for _ in 0..40 {
            if s.is_terminal() {
                break;
            }
            buf.clear();
            generate_all_moves(&s, &mut buf);
            let n = buf.as_slice().len();
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let mv = buf.as_slice()[(x as usize) % n];
            s.make_move(mv);
        }
        s
    }

    /// The memoized oracle must agree with race_solve wherever race_solve is
    /// exact (both hands empty): same win/not-win class on the chosen move.
    #[test]
    fn oracle_matches_race_solve_class() {
        let mut oracle = Oracle::new(8);
        let mut tested = 0;
        for seed in 1..40u64 {
            let mut s = scramble(seed * 7919);
            s.walls_left = [0, 0];
            if s.is_terminal() {
                continue;
            }
            let rs = race_solve(&s);
            let ov = oracle.value(&s);
            let (Some((_, rs_win)), Some((ov_class, _))) = (rs, ov) else { continue };
            assert_eq!(rs_win, ov_class == 1, "seed {seed}: race_solve vs oracle disagree");
            tested += 1;
        }
        assert!(tested >= 20, "too few comparable positions ({tested})");
    }

    /// `solve_endgame` must be exactly `Oracle::value` in `Exact` clothing —
    /// same class, same DTM, on every hands-empty position.
    #[test]
    fn solve_endgame_matches_oracle_value() {
        let mut oracle = Oracle::new(8);
        let mut tested = 0;
        for seed in 1..60u64 {
            let mut s = scramble(seed * 7919);
            s.walls_left = [0, 0];
            if s.is_terminal() {
                continue;
            }
            let want = oracle.value(&s).expect("hands-empty non-terminal answers");
            let got = solve_endgame(&s, &mut oracle).expect("same domain");
            assert_eq!(got.sign(), want.0, "class mismatch");
            if want.0 != 0 {
                assert_eq!(got.dtm(), Some(want.1), "dtm mismatch");
            } else {
                assert_eq!(got, Exact::Draw);
                assert_eq!(got.dtm(), None);
            }
            tested += 1;
        }
        assert!(tested >= 30, "too few positions ({tested})");
    }

    /// Domain: walls in hand (either side) => `None`, terminal => `None`.
    #[test]
    fn solve_endgame_refuses_off_domain() {
        let mut oracle = Oracle::new(4);
        let mut s = scramble(4242);
        s.walls_left = [0, 0];
        if s.is_terminal() {
            return;
        }
        assert!(solve_endgame(&s, &mut oracle).is_some());
        for wl in [[1, 0], [0, 1], [3, 4]] {
            let mut t = s;
            t.walls_left = wl;
            assert_eq!(solve_endgame(&t, &mut oracle), None, "walls_left {wl:?}");
            assert_eq!(solve_endgame_move(&t, &mut oracle), None);
        }
        // Terminal: P0 on row 8 to move as P1.
        let mut term = GameState::with_pawns(8 * 9 + 4, 4 * 9 + 4, 1);
        term.walls_left = [0, 0];
        assert!(term.is_terminal());
        assert_eq!(solve_endgame(&term, &mut oracle), None);
    }

    /// COEXISTENCE (A.4). At `walls_left == [0,0]` the oracle and `race_solve`
    /// must agree on the WIN class — the oracle merely adds DRAW and DTM. At
    /// `opp == 0, me > 0` the oracle must REFUSE and `race_solve` must answer:
    /// deleting `race_solve` would leave that stratum unproven.
    #[test]
    fn solve_endgame_and_race_solve_coexist() {
        let mut oracle = Oracle::new(8);
        let (mut both, mut only_race) = (0, 0);
        for seed in 1..60u64 {
            let mut s = scramble(seed * 31337);
            if s.is_terminal() {
                continue;
            }
            s.walls_left = [0, 0];
            let (_, rs_win) = race_solve(&s).expect("both hands empty is race_solve's domain");
            let ex = solve_endgame(&s, &mut oracle).expect("and the oracle's");
            assert_eq!(
                rs_win,
                matches!(ex, Exact::Win(_)),
                "seed {seed}: win-class disagreement between race_solve and the oracle"
            );
            both += 1;
            // Mover holds walls: oracle out of domain, race_solve still exact.
            let mut t = s;
            t.walls_left[t.side as usize] = 2;
            assert_eq!(solve_endgame(&t, &mut oracle), None, "oracle domain excludes me>0");
            assert!(race_solve(&t).is_some(), "race_solve owns the opp==0,me>0 stratum");
            only_race += 1;
        }
        assert!(both >= 30 && only_race >= 30, "too few positions ({both}/{only_race})");
    }

    /// `solve_endgame_move` plays a move of the oracle-optimal class: a WIN
    /// keeps the opponent lost, a DRAW keeps them not-winning.
    #[test]
    fn solve_endgame_move_preserves_the_class() {
        let mut oracle = Oracle::new(8);
        let mut tested = 0;
        for seed in 1..60u64 {
            let mut s = scramble(seed * 104_729);
            s.walls_left = [0, 0];
            if s.is_terminal() {
                continue;
            }
            let ex = solve_endgame(&s, &mut oracle).unwrap();
            let (mv, mv_ex) = solve_endgame_move(&s, &mut oracle).unwrap();
            assert_eq!(mv_ex.sign(), ex.sign(), "the played move changes the verdict");
            let mut c = s;
            c.make_move(mv);
            if c.is_terminal() {
                assert!(matches!(ex, Exact::Win(_)));
            } else {
                let child = solve_endgame(&c, &mut oracle).unwrap();
                match ex {
                    Exact::Win(_) => assert!(matches!(child, Exact::Loss(_)), "win not converted"),
                    Exact::Draw => assert!(!matches!(child, Exact::Win(_)), "draw thrown away"),
                    Exact::Loss(_) => assert!(matches!(child, Exact::Win(_))),
                }
            }
            tested += 1;
        }
        assert!(tested >= 30, "too few positions ({tested})");
    }

    /// Oracle memoization: same wall board never builds twice.
    #[test]
    fn oracle_memoizes_per_board() {
        let mut oracle = Oracle::new(8);
        let mut s = scramble(12345);
        s.walls_left = [0, 0];
        if s.is_terminal() {
            return;
        }
        let _ = oracle.value(&s);
        let builds = oracle.builds;
        for _ in 0..5 {
            let _ = oracle.value(&s);
            let _ = oracle.best_move(&s);
        }
        assert_eq!(oracle.builds, builds, "same board rebuilt");
        assert!(oracle.hits >= 5);
    }

    /// DTM KNOWN-ANSWER (data_audit finding 5c): every decided cell of the BFS
    /// table must satisfy the DTM fixpoint equations EXACTLY —
    /// `WIN(d)` ⇔ `d == min(1 if terminal move, loss-child dist + 1)` and
    /// `LOSS(d)` ⇔ all children opponent-WIN and `d == 1 + max(child dist)`.
    /// The pre-fix in-place Gauss-Seidel violated this on ~1.9% of decided
    /// cells (dist frozen at first labelling; measured worst 17 vs true 13),
    /// so this check is the regression pin for the rewrite.
    #[test]
    fn oracle_dtm_bellman_consistent() {
        let mut buf = MoveBuf::new();
        let mut checked = 0usize;
        for seed in 1..12u64 {
            let mut tmpl = scramble(seed * 4241);
            tmpl.walls_left = [0, 0];
            let t = solve_board(&tmpl);
            for p0 in 0u8..81 {
                for p1 in 0u8..81 {
                    if p0 == p1 || p0 >= 72 || p1 <= 8 {
                        continue;
                    }
                    for stm in 0u8..2 {
                        let i = oidx(p0, p1, stm);
                        let mut st = tmpl;
                        st.pawn = [p0, p1];
                        st.side = stm;
                        buf.clear();
                        generate_all_moves(&st, &mut buf);
                        let mut best_win: Option<u16> = None;
                        let mut worst_loss: u16 = 0;
                        let mut all_opp_win = !buf.as_slice().is_empty();
                        for &mv in buf.as_slice() {
                            let mut c = st;
                            c.make_move(mv);
                            let terminal =
                                if stm == 0 { c.pawn[0] >= 72 } else { c.pawn[1] <= 8 };
                            if terminal {
                                best_win = Some(best_win.map_or(1, |b: u16| b.min(1)));
                                all_opp_win = false;
                                continue;
                            }
                            let j = oidx(c.pawn[0], c.pawn[1], c.side);
                            match t.status[j] {
                                2 => {
                                    let d = t.dist[j] + 1;
                                    best_win = Some(best_win.map_or(d, |b| b.min(d)));
                                    all_opp_win = false;
                                }
                                1 => worst_loss = worst_loss.max(t.dist[j] + 1),
                                _ => all_opp_win = false,
                            }
                        }
                        match t.status[i] {
                            1 => {
                                assert_eq!(
                                    Some(t.dist[i]),
                                    best_win,
                                    "seed {seed} cell ({p0},{p1},{stm}): WIN dist {} is not \
                                     the fixpoint minimum {best_win:?}",
                                    t.dist[i]
                                );
                                checked += 1;
                            }
                            2 => {
                                assert!(
                                    all_opp_win,
                                    "seed {seed} cell ({p0},{p1},{stm}): LOSS with a \
                                     non-losing move"
                                );
                                assert_eq!(
                                    t.dist[i], worst_loss,
                                    "seed {seed} cell ({p0},{p1},{stm}): LOSS dist is not \
                                     1 + max(child dist)"
                                );
                                checked += 1;
                            }
                            _ => {
                                assert!(
                                    best_win.is_none() && !all_opp_win,
                                    "seed {seed} cell ({p0},{p1},{stm}): undecided cell \
                                     with a decided fixpoint"
                                );
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 50_000, "too few decided cells checked ({checked})");
    }

    /// EXACT-LABEL KNOWN ANSWER, hands-empty branch (data_audit finding 5a):
    /// the exact label must equal the OUTCOME-PATH label `z * gamma^(T-1-ply)`
    /// of an optimally played-out game — and shifting the exponent by ±1 (the
    /// pre-fix `gamma^d` behavior) must FAIL the same comparison.
    #[test]
    fn exact_label_matches_outcome_path_hands_empty() {
        let mut oracle = Oracle::new(8);
        let gamma = 0.95f32;
        let mut tested = 0;
        for seed in 1..80u64 {
            let mut s = scramble(seed * 7919);
            s.walls_left = [0, 0];
            if s.is_terminal() {
                continue;
            }
            let Some((v0, d0)) = oracle.value(&s) else { continue };
            if v0 == 0 {
                continue;
            }
            // Optimal playout (fastest win / longest resistance, both sides):
            // must last exactly the oracle's DTM.
            let mut c = s;
            let mut plies = 0u32;
            while !c.is_terminal() {
                let (mv, _, _) = oracle.best_move(&c).expect("playout stays in-domain");
                c.make_move(mv);
                plies += 1;
                assert!(plies <= 400, "optimal playout does not terminate");
            }
            assert_eq!(plies as u16, d0, "seed {seed}: DTM != optimal game length");
            // The outcome path stamps this position (ply 0 of T = plies) with
            // z * gamma^(T-1-0) — assign_values_discounted_at's exponent.
            let z = if v0 > 0 { 1.0f32 } else { -1.0 };
            let outcome = z * gamma.powi(plies as i32 - 1);
            let label = exact_label_with(&s, &mut oracle, gamma, 2, 30_000);
            assert!(
                (label - outcome).abs() < 1e-6,
                "seed {seed}: exact label {label} != outcome-path label {outcome} (T={plies})"
            );
            // Off-by-one in either direction must fail the known answer.
            if plies >= 2 {
                assert!(
                    (label - z * gamma.powi(plies as i32)).abs() > 1e-4,
                    "seed {seed}: gamma^T (pre-fix off-by-one) passes — test is vacuous"
                );
                assert!(
                    (label - z * gamma.powi(plies as i32 - 2)).abs() > 1e-4,
                    "seed {seed}: gamma^(T-2) passes — test is vacuous"
                );
            }
            tested += 1;
        }
        assert!(tested >= 15, "too few decisive hands-empty positions ({tested})");
    }

    /// EXACT-LABEL KNOWN ANSWER, proof branch (data_audit finding 5b): a
    /// proven mate-in-1 with walls in hand keeps its full +1 (exponent 0),
    /// and its forced-loss parent gets -gamma^1 — NOT the pre-fix
    /// undiscounted -1.0 (the wall-count-correlated value step).
    #[test]
    fn exact_label_proof_band_discounted() {
        let mut oracle = Oracle::new(8);
        let gamma = 0.9f32;
        // Mate in 1, one wall in hand: full +1, like the outcome path's final
        // searched position.
        let mut s = GameState::start();
        s.pawn = [67, 40];
        s.walls_left = [1, 1];
        s.side = 0;
        let l1 = exact_label_with(&s, &mut oracle, gamma, 2, 200_000);
        assert!((l1 - 1.0).abs() < 1e-6, "mate-in-1 must keep its full +1, got {l1}");

        // Parent: P1 to move with NO walls of its own (it cannot delay), P0
        // mates next ply — proven loss in 2, outcome-path label -gamma^(2-1).
        let mut p = GameState::start();
        p.pawn = [67, 40];
        p.walls_left = [1, 0];
        p.side = 1;
        let (v, d) = proof_value_dist(&p, ProofCaps { nodes: 200_000, depth: 12 }, &mut oracle)
            .expect("forced loss must be proven");
        assert_eq!((v, d), (-1, 2), "proof must carry the 2-ply line length");
        let l2 = exact_label_with(&p, &mut oracle, gamma, 2, 200_000);
        assert!((l2 - (-gamma)).abs() < 1e-6, "loss-in-2 must be -gamma^1, got {l2}");
        // The pre-fix undiscounted -1.0 must FAIL this known answer.
        assert!((l2 - (-1.0)).abs() > 1e-3, "proof-branch label is not discounted");
    }

    /// Proof solver: mate-in-1 with walls still in hand must be proven +1,
    /// and its parent (opponent to move, forced) -1 when truly lost.
    #[test]
    fn proof_value_proves_mate_in_one() {
        let mut oracle = Oracle::new(8);
        // p0 one step from goal row, p1 far, both with 1 wall in hand: any
        // sane position of this shape is a win for p0 to move.
        let mut s = GameState::start();
        s.pawn = [67, 40]; // p0 on row 7 (goal = row 8, one step), p1 mid-board
        s.walls_left = [1, 1];
        s.side = 0;
        let v = proof_value(&s, ProofCaps { nodes: 200_000, depth: 12 }, &mut oracle);
        assert_eq!(v, Some(1), "mate-in-1 with walls in hand must be proven");
    }

    /// The proof solver must never claim a verdict in the start position
    /// (way beyond any budget) — unproven, not wrong.
    #[test]
    fn proof_value_unproven_at_start() {
        let mut oracle = Oracle::new(8);
        let s = GameState::start();
        let v = proof_value(&s, ProofCaps { nodes: 50_000, depth: 20 }, &mut oracle);
        assert_eq!(v, None);
    }

    /// MECHANISM PROOF (run with `QUORIDOR_ORACLE=1` to arm the hook —
    /// skipped otherwise): under a maximally misleading net (uniform priors,
    /// "+1 everything is winning"), a 16-sim search WITH the oracle leaf hook
    /// must still play win-preserving moves at hands-empty proven-win
    /// positions where losing moves exist. This is the strength claim in
    /// miniature: the hook substitutes ground truth for net delusion.
    #[test]
    fn oracle_hook_rescues_adversarial_net() {
        if !oracle_enabled() {
            eprintln!("skipped (set QUORIDOR_ORACLE=1 to run)");
            return;
        }
        use crate::mcts::{run_mcts_batched, BatchedConfig};
        let bad_net = |states: &[GameState]| -> Vec<(Vec<(usize, f32)>, f32)> {
            states
                .iter()
                .map(|s| {
                    let mut buf = MoveBuf::new();
                    generate_all_moves(s, &mut buf);
                    let n = buf.as_slice().len().max(1);
                    let pri: Vec<(usize, f32)> = buf
                        .as_slice()
                        .iter()
                        .map(|&mv| (crate::move_to_index(s, mv), 1.0 / n as f32))
                        .collect();
                    (pri, 1.0) // everything is great, says the net
                })
                .collect()
        };
        let mut oracle = Oracle::new(16);
        let mut tested = 0;
        let mut rescued = 0;
        for seed in 1..400u64 {
            let mut s = scramble(seed * 104_729);
            s.walls_left = [0, 0];
            if s.is_terminal() {
                continue;
            }
            let Some((1, d)) = oracle.value(&s).map(|(v, d)| (v, d)) else { continue };
            if d < 4 {
                continue; // trivial conversions prove nothing
            }
            // Only positions where a LOSING move exists can be blundered.
            let t = oracle.table(&s);
            let mut buf = MoveBuf::new();
            generate_all_moves(&s, &mut buf);
            let mut has_losing = false;
            for &mv in buf.as_slice() {
                let mut c = s;
                c.make_move(mv);
                if !c.is_terminal() && t.status[oidx(c.pawn[0], c.pawn[1], c.side)] == 1 {
                    has_losing = true; // opponent to move WINS there = our blunder
                }
            }
            if !has_losing {
                continue;
            }
            let mut cfg = BatchedConfig::sequential();
            cfg.solver = true;
            let res = run_mcts_batched(s, &bad_net, 16, 1.5, cfg);
            let mv = crate::index_to_move(&s, res.best_action).expect("legal");
            let mut c = s;
            c.make_move(mv);
            let kept_win = c.is_terminal()
                || t.status[oidx(c.pawn[0], c.pawn[1], c.side)] == 2; // they're lost
            tested += 1;
            if kept_win {
                rescued += 1;
            }
        }
        assert!(tested >= 10, "too few blunderable positions found ({tested})");
        assert_eq!(
            rescued, tested,
            "oracle-armed search blundered {}/{} proven wins under the adversarial net",
            tested - rescued,
            tested
        );
    }

    /// NEGATIVE CONTROL (runs with env OFF): the same adversarial-net search
    /// WITHOUT the oracle hook must blunder at least once across the same
    /// positions — otherwise the rescue test above is vacuous.
    #[test]
    fn adversarial_net_blunders_without_oracle() {
        if oracle_enabled() {
            return; // control only valid with the hook disarmed
        }
        use crate::mcts::{run_mcts_batched, BatchedConfig};
        let bad_net = |states: &[GameState]| -> Vec<(Vec<(usize, f32)>, f32)> {
            states
                .iter()
                .map(|s| {
                    let mut buf = MoveBuf::new();
                    generate_all_moves(s, &mut buf);
                    let n = buf.as_slice().len().max(1);
                    let pri: Vec<(usize, f32)> = buf
                        .as_slice()
                        .iter()
                        .map(|&mv| (crate::move_to_index(s, mv), 1.0 / n as f32))
                        .collect();
                    (pri, 1.0)
                })
                .collect()
        };
        let mut oracle = Oracle::new(16);
        let mut tested = 0;
        let mut blundered = 0;
        for seed in 1..400u64 {
            let mut s = scramble(seed * 104_729);
            s.walls_left = [0, 0];
            if s.is_terminal() {
                continue;
            }
            let Some((1, d)) = oracle.value(&s).map(|(v, d)| (v, d)) else { continue };
            if d < 4 {
                continue;
            }
            let t = oracle.table(&s);
            let mut buf = MoveBuf::new();
            generate_all_moves(&s, &mut buf);
            let mut has_losing = false;
            for &mv in buf.as_slice() {
                let mut c = s;
                c.make_move(mv);
                if !c.is_terminal() && t.status[oidx(c.pawn[0], c.pawn[1], c.side)] == 1 {
                    has_losing = true;
                }
            }
            if !has_losing {
                continue;
            }
            let mut cfg = BatchedConfig::sequential();
            cfg.solver = true; // same flag; the hook is env-disarmed
            let res = run_mcts_batched(s, &bad_net, 16, 1.5, cfg);
            let mv = crate::index_to_move(&s, res.best_action).expect("legal");
            let mut c = s;
            c.make_move(mv);
            let kept_win = c.is_terminal()
                || t.status[oidx(c.pawn[0], c.pawn[1], c.side)] == 2;
            tested += 1;
            if !kept_win {
                blundered += 1;
            }
        }
        eprintln!("control: {blundered}/{tested} proven wins blundered without the oracle");
        assert!(tested >= 10, "too few blunderable positions ({tested})");
        assert!(
            blundered > 0,
            "adversarial net never blunders — rescue test would be vacuous"
        );
    }

    /// Env off => leaf hook inert (farm-safety contract).
    #[test]
    fn leaf_hook_inert_without_env() {
        // Tests must not set the env; the OnceLock reads it unset.
        if oracle_enabled() || solve_kmax() > 0 {
            return; // env leaked in from outside; skip rather than flake
        }
        let mut s = scramble(999);
        s.walls_left = [0, 0];
        assert_eq!(leaf_exact_value(&s), None);
    }
}
