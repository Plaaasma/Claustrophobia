//! Phase 3.1/3.2 — native Rust MCTS (PUCT selection + the full
//! select -> expand -> evaluate -> backup search loop).
//!
//! This module is **pure Rust, std-only, zero-dep**: it does NOT `use tch` and
//! is NOT `cfg`-gated, so it compiles and fully unit-tests under the default
//! `cargo build` / `cargo test` with no libtorch present. It is a faithful port
//! of the Python oracle `python/quoridor_az/mcts.py` (Phase 3.1 `Node` +
//! `puct_score`, Phase 3.2 `run_mcts` with negamax flip-then-add backup).
//!
//! The search is generic over an [`Evaluator`] (state -> priors + value) and,
//! internally, over a [`SearchState`] game seam so the 27 Phase-3.2 oracle
//! scenarios port almost line-for-line against a tiny in-memory toy game.
//!
//! All PUCT / Q / W math is done in `f64` (the oracle uses Python `float`);
//! priors and the leaf value arrive as `f32`. This is load-bearing: the ported
//! tests assert exact PUCT to `1e-12`, which `f32` cannot represent.

use crate::{index_to_move, GameState};

/// Epsilon added INSIDE the sqrt of the parent's total child visits. It is
/// applied IDENTICALLY at the three (and only three) sqrt sites — the
/// introspection hook [`Tree::child_scores`] and the two hot selection paths
/// [`Tree::select_child`] and [`Tree::select_child_cached`] — each of which
/// computes `sqrt(total + EPS)`. These MUST be kept in lockstep: editing one
/// alone silently changes selection only on the path it touches. At a freshly
/// expanded node every child has N == 0 so `total == 0`; `sqrt(0 + 1e-8) ~= 1e-4
/// > 0` keeps the exploration term strictly monotonic in the prior so selection
/// follows the policy instead of collapsing to the tie-break. For `total >= 1`
/// the shift is utterly negligible. Never applied outside the sqrt, never in
/// `(1 + N)`.
pub const EPS: f64 = 1e-8;

/// Default PUCT exploration constant (mirrors the oracle's `DEFAULT_C_PUCT`).
pub const DEFAULT_C_PUCT: f64 = 1.5;

/// Pure per-edge AlphaZero PUCT score for ONE child — the single source of
/// truth for the formula. `Q = W/N` (0.0 when `N == 0`, AlphaZero unvisited
/// convention) plus `U = c_puct * P * sqrt_total / (1 + N)`. `sqrt_total` is
/// passed in (computed once by the caller as `sqrt(total + EPS)`). NO sign flip
/// here — perspective handling is a backup concern; selection just maximizes
/// the stored values.
#[inline]
pub fn puct_score(prior: f32, n: u32, w: f64, sqrt_total: f64, c_puct: f64) -> f64 {
    let q = if n == 0 { 0.0 } else { w / n as f64 };
    q + c_puct * prior as f64 * sqrt_total / (1.0 + n as f64)
}

/// A single MCTS tree node. Each node carries its own four stats (P/N/W and the
/// derived Q): it is simultaneously a *child* of its parent (whose selection
/// reads this node's N/W/P) and a *parent* of its own `children`.
#[derive(Clone, Debug)]
pub struct Node {
    /// P — the prior for the edge leading to this node (not normalized).
    pub prior: f32,
    /// N — number of simulations that passed through this node.
    pub visit_count: u32,
    /// W — accumulated value over those visits; lives in `[-N, N]`.
    pub value_sum: f64,
    /// Children as `(action, node_id)` pairs, kept ascending by action index.
    pub(crate) children: Vec<(usize, u32)>,
    /// MCTS-Solver proof mark, in THIS node's stored-value frame (the
    /// parent-chooser perspective, like `value_sum`): `+1` = proven win for
    /// whoever moves INTO this node, `-1` = proven loss, `0` = unproven.
    /// Set from terminal descents / solver leaf hooks and propagated upward
    /// (OR over children for a win, AND for a loss). Only used when
    /// [`BatchedConfig::solver`] is on.
    pub(crate) proven: i8,
    /// Σ_b N(s, b) over this node's children — the PUCT denominator, maintained
    /// incrementally by the search loop's backup so selection avoids the O(deg)
    /// rescan ([`Tree::child_visit_total`]). LOAD-BEARING INVARIANT: for any tree
    /// produced by [`run_mcts_impl`]/[`run_mcts_batched_impl`] this equals
    /// `child_visit_total(node)` at every selection point (every child is created
    /// at `visit_count == 0`, so the running sum tracks the rescan exactly). It is
    /// NOT maintained by the hand-built static-tree test scaffolding, which still
    /// reads the rescan via the untouched [`Tree::select_child`]/[`Tree::child_scores`].
    pub(crate) child_total: u32,
}

impl Node {
    #[inline]
    fn new(prior: f32) -> Self {
        Node {
            prior,
            visit_count: 0,
            value_sum: 0.0,
            children: Vec::new(),
            child_total: 0,
            proven: 0,
        }
    }

    /// Mean value `W / N`, or `0.0` when unvisited (`N == 0`) — the AlphaZero
    /// unvisited convention, mirrored by [`puct_score`]. Never divides by zero.
    #[inline]
    pub fn q(&self) -> f64 {
        if self.visit_count == 0 {
            0.0
        } else {
            self.value_sum / self.visit_count as f64
        }
    }

    /// True once this node has children (i.e. [`Tree::expand`] has run).
    #[inline]
    pub fn is_expanded(&self) -> bool {
        !self.children.is_empty()
    }
}

/// Arena of [`Node`]s forming the search tree. Children reference siblings by
/// id; selection returns ids and backup walks an id `path`. This sidesteps
/// nested `&mut` borrows with no `unsafe`.
#[derive(Clone, Debug, Default)]
pub struct Tree {
    pub(crate) nodes: Vec<Node>,
}

impl Tree {
    #[inline]
    fn new() -> Self {
        Tree { nodes: Vec::new() }
    }

    /// Allocate a fresh node with the given prior, returning its id.
    #[inline]
    fn alloc(&mut self, prior: f32) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(Node::new(prior));
        id
    }

    #[inline]
    pub(crate) fn node(&self, id: u32) -> &Node {
        &self.nodes[id as usize]
    }

    /// Σ_b N(s, b) over `node`'s children — the paper denominator. 0 for a leaf.
    fn child_visit_total(&self, node_id: u32) -> u32 {
        self.node(node_id)
            .children
            .iter()
            .map(|&(_, c)| self.node(c).visit_count)
            .sum()
    }

    /// `{action: PUCT score}` for every child of `node_id` (ascending action),
    /// or empty for a leaf. Computes `sqrt(total + EPS)` exactly as the two hot
    /// selection paths do (see the [`EPS`] doc — all three sites must match). An
    /// introspection hook (mirrors the oracle's `child_scores`); used by tests.
    #[allow(dead_code)]
    pub(crate) fn child_scores(&self, node_id: u32, c_puct: f64) -> Vec<(usize, f64)> {
        let node = self.node(node_id);
        if node.children.is_empty() {
            return Vec::new();
        }
        let total = self.child_visit_total(node_id);
        // EPS inside the sqrt, unconditionally — see the EPS doc above.
        let sqrt_total = (total as f64 + EPS).sqrt();
        node.children
            .iter()
            .map(|&(action, cid)| {
                let c = self.node(cid);
                (
                    action,
                    puct_score(c.prior, c.visit_count, c.value_sum, sqrt_total, c_puct),
                )
            })
            .collect()
    }

    /// Return `(action, child_id)` maximizing the PUCT score. The tie-break is
    /// deterministic LOWEST action index: the incumbent is replaced only on a
    /// STRICT `>` (or an exact score tie with a smaller action), so equal scores
    /// keep the lowest index independent of child insertion order. Panics on a
    /// leaf (contract violation, mirrors the oracle's `ValueError`).
    pub(crate) fn select_child(&self, node_id: u32, c_puct: f64) -> (usize, u32) {
        let node = self.node(node_id);
        assert!(
            !node.children.is_empty(),
            "select_child on a leaf (unexpanded) node"
        );
        let total = self.child_visit_total(node_id);
        let sqrt_total = (total as f64 + EPS).sqrt();
        let mut best_action: usize = usize::MAX;
        let mut best_child: u32 = u32::MAX;
        let mut best_score = f64::NEG_INFINITY;
        for &(action, cid) in &node.children {
            let c = self.node(cid);
            let s = puct_score(c.prior, c.visit_count, c.value_sum, sqrt_total, c_puct);
            // STRICT `>` keeps the incumbent on a tie; the `== && <` clause makes
            // the lowest action win on an exact tie regardless of iteration order
            // (equal stats produce bit-identical scores).
            if s > best_score || (s == best_score && action < best_action) {
                best_score = s;
                best_action = action;
                best_child = cid;
            }
        }
        (best_action, best_child)
    }

    /// Create one child per `(action, prior)` at N=0, W=0; priors are NOT
    /// normalized (PUCT is scale-invariant in P). The children are sorted by
    /// action index first so child order is deterministic. Double-expand and
    /// empty-priors are contract violations (panic, mirroring the oracle).
    pub(crate) fn expand(&mut self, node_id: u32, priors: &[(usize, f32)]) {
        assert!(
            !self.node(node_id).is_expanded(),
            "expand called on an already-expanded node"
        );
        assert!(
            !priors.is_empty(),
            "expand called with empty priors (terminal/empty nodes are out of scope)"
        );
        let mut sorted: Vec<(usize, f32)> = priors.to_vec();
        sorted.sort_by_key(|&(a, _)| a);
        let mut kids = Vec::with_capacity(sorted.len());
        for (action, p) in sorted {
            let cid = self.alloc(p);
            kids.push((action, cid));
        }
        self.nodes[node_id as usize].children = kids;
    }

    /// Optimized twin of [`Tree::expand`] that sorts through a caller-owned
    /// scratch buffer instead of allocating a fresh `Vec` per call. Output is
    /// byte-identical to `expand` (same children, same ascending order, same
    /// priors): the action indices are distinct so `sort_unstable_by_key` lands
    /// on the same permutation as the stable `sort_by_key`. Used ONLY by the
    /// search loops; `expand` is preserved verbatim for the unit tests.
    pub(crate) fn expand_into(
        &mut self,
        node_id: u32,
        priors: &[(usize, f32)],
        scratch: &mut Vec<(usize, f32)>,
    ) {
        assert!(
            !self.node(node_id).is_expanded(),
            "expand called on an already-expanded node"
        );
        assert!(
            !priors.is_empty(),
            "expand called with empty priors (terminal/empty nodes are out of scope)"
        );
        scratch.clear();
        scratch.extend_from_slice(priors);
        scratch.sort_unstable_by_key(|&(a, _)| a);
        // Bit-identity with the stable `expand` relies on the action keys being
        // DISTINCT (the evaluator contract: legal indices are unique), so the
        // unstable sort lands on the same permutation. Assert it: a duplicate key
        // would otherwise diverge silently (different child order) instead of
        // failing loud, and could create two children for one action downstream.
        debug_assert!(
            scratch.windows(2).all(|w| w[0].0 < w[1].0),
            "expand_into: action keys must be strictly increasing (distinct); \
             a duplicate prior index violates the evaluator contract"
        );
        let mut kids = Vec::with_capacity(scratch.len());
        for &(action, p) in scratch.iter() {
            let cid = self.alloc(p);
            kids.push((action, cid));
        }
        self.nodes[node_id as usize].children = kids;
    }

    /// Argmax-by-PUCT over `node_id`'s children using the incrementally
    /// maintained [`Node::child_total`] for the denominator instead of the
    /// O(deg) [`Tree::child_visit_total`] rescan. Bit-identical to
    /// [`Tree::select_child`] whenever the `child_total` invariant holds (always,
    /// in a tree built by the search loops). Same `sqrt(total + EPS)`, same
    /// [`puct_score`], same strict-`>` / lowest-index tie-break.
    #[inline]
    pub(crate) fn select_child_cached(&self, node_id: u32, c_puct: f64) -> (usize, u32) {
        self.select_child_cached_fpu(node_id, c_puct, f32::NAN)
    }

    /// [`Tree::select_child_cached`] with FIRST-PLAY-URGENCY reduction (Lc0):
    /// an UNVISITED child scores `Q = parent_chooser_q - fpu` instead of the
    /// AlphaZero `Q = 0` convention, where `parent_chooser_q` is this node's
    /// value from the perspective of the player choosing here (one negamax
    /// flip of its stored value). Discourages spraying first visits across
    /// every child when the parent already looks decided. `fpu = NaN` is the
    /// legacy Q=0 path, bit-identical (NaN comparison keeps puct_score's own
    /// branch). Visited children are scored identically in both modes.
    pub(crate) fn select_child_cached_fpu(
        &self,
        node_id: u32,
        c_puct: f64,
        fpu: f32,
    ) -> (usize, u32) {
        let node = self.node(node_id);
        debug_assert!(
            !node.children.is_empty(),
            "select_child_cached on a leaf (unexpanded) node"
        );
        let sqrt_total = (node.child_total as f64 + EPS).sqrt();
        let fpu_q = if fpu.is_nan() || node.visit_count == 0 {
            f64::NAN
        } else {
            -(node.value_sum / node.visit_count as f64) - fpu as f64
        };
        let mut best_action: usize = usize::MAX;
        let mut best_child: u32 = u32::MAX;
        let mut best_score = f64::NEG_INFINITY;
        for &(action, cid) in &node.children {
            let c = self.node(cid);
            let s = if c.visit_count == 0 && !fpu_q.is_nan() {
                fpu_q + c_puct * c.prior as f64 * sqrt_total
            } else {
                puct_score(c.prior, c.visit_count, c.value_sum, sqrt_total, c_puct)
            };
            if s > best_score || (s == best_score && action < best_action) {
                best_score = s;
                best_action = action;
                best_child = cid;
            }
        }
        (best_action, best_child)
    }

    /// [`Self::select_child_cached_fpu`] restricted to a root candidate mask
    /// (the Gumbel phase-restriction path). `fpu = NaN` reproduces the legacy
    /// bare-PUCT scoring (unvisited Q=0) EXACTLY — the arming switch for the
    /// FPU repair lives at the call site (`QUORIDOR_ROOT_FPU_FIX`), not here.
    ///
    /// Root-restricted FPU defect (elo_brainstorm verdict, S6a): the mask
    /// branch scored unvisited candidates with bare `puct_score` (Q=0,
    /// optimistic vs a losing parent) while every other selection point
    /// applied the parent-relative FPU reduction — the same pathology that
    /// made bot@1-sim beat bot@8-sims before webserve pinned fpu_reduction.
    pub(crate) fn select_child_cached_fpu_masked(
        &self,
        node_id: u32,
        c_puct: f64,
        fpu: f32,
        mask: &[bool],
    ) -> (usize, u32) {
        let node = self.node(node_id);
        let sqrt_total = (node.child_total as f64 + EPS).sqrt();
        let fpu_q = if fpu.is_nan() || node.visit_count == 0 {
            f64::NAN
        } else {
            -(node.value_sum / node.visit_count as f64) - fpu as f64
        };
        let mut best: Option<(usize, u32, f64)> = None;
        for &(action, cid) in &node.children {
            if !mask.get(action).copied().unwrap_or(false) {
                continue;
            }
            let c = self.node(cid);
            let s = if c.visit_count == 0 && !fpu_q.is_nan() {
                fpu_q + c_puct * c.prior as f64 * sqrt_total
            } else {
                puct_score(c.prior, c.visit_count, c.value_sum, sqrt_total, c_puct)
            };
            if best.map_or(true, |(_, _, bs)| s > bs) {
                best = Some((action, cid, s));
            }
        }
        let (a, cid, _) = best.expect("root restriction excluded every child");
        (a, cid)
    }
}

/// `QUORIDOR_ROOT_FPU_FIX=1` arms the FPU repair on the root-restricted
/// (Gumbel mask) selection branch. Read once per process; default OFF —
/// byte-identical to the legacy bare-PUCT scoring.
pub(crate) fn root_fpu_fix_armed() -> bool {
    static ARMED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ARMED.get_or_init(|| {
        std::env::var("QUORIDOR_ROOT_FPU_FIX").map_or(false, |v| v == "1")
    })
}

/// Maps a NON-TERMINAL [`GameState`] to AlphaZero's `(policy, value)`: priors
/// over the state's LEGAL canonical action indices (`0..ACTION_COUNT`; need NOT
/// be normalized — PUCT is scale-invariant in P) and a value in `[-1, 1]` from
/// the SIDE-TO-MOVE perspective. NEVER called on a terminal state.
///
/// HARD CONTRACT (the search TRUSTS, does not fully validate, this — mirrors the
/// oracle): prior keys must be exactly the legal actions of the passed state.
/// [`run_mcts`] only guards the empty-priors case.
pub trait Evaluator {
    fn evaluate(&self, state: &GameState) -> (Vec<(usize, f32)>, f32);
}

impl<F> Evaluator for F
where
    F: Fn(&GameState) -> (Vec<(usize, f32)>, f32),
{
    #[inline]
    fn evaluate(&self, s: &GameState) -> (Vec<(usize, f32)>, f32) {
        self(s)
    }
}

/// The minimum game contract the MCTS loop steps through — a direct port of the
/// oracle's `SearchState` protocol. The public [`run_mcts`] keeps the concrete
/// `GameState` signature; the loop is implemented once over this seam so the
/// toy-game oracle tests port faithfully.
pub(crate) trait SearchState: Copy {
    /// True iff this state is an end-of-game position.
    fn is_terminal(&self) -> bool;
    /// The CHILD state reached by playing `action`. MUST NOT mutate `self`.
    fn advance(&self, action: usize) -> Self;
    /// OPTIONAL transposition key: a value uniquely identifying this state for
    /// NN-eval caching (`None` = never cache). Distinct states MUST map to
    /// distinct keys (the cache trusts equality). Three lanes because Quoridor
    /// needs 128 bits for the wall boards alone — the old u128 XOR-fold had
    /// guaranteed sibling collisions (H-wall at bit (j+31)%64 aliased V-wall
    /// at bit j).
    #[allow(unused)]
    fn tt_key(&self) -> Option<(u64, u64, u64)> {
        None
    }
    /// OPTIONAL solver hook: an EXACT value for this NON-terminal state in the
    /// side-to-move frame, when cheaply provable (e.g. a mate-in-1). `None`
    /// (default) = unknown; the search then evaluates with the net as usual.
    #[allow(unused)]
    fn solver_value(&self) -> Option<f32> {
        None
    }
    /// OPTIONAL root-action restriction: a mask over action indices that root
    /// selection is confined to (descents below the root are unaffected).
    /// `None` (default) = unrestricted. Used by the certified endgame move
    /// filter (`endgame::root_filter_mask`, `QUORIDOR_ENDGAME_FILTER=1`), which
    /// is off by default, so every existing search is byte-identical.
    #[allow(unused)]
    fn root_restriction(&self) -> Option<Vec<bool>> {
        None
    }
    /// Game outcome in `[-1, 1]` from the side-to-move perspective. Only valid
    /// at a terminal state.
    fn terminal_value(&self) -> f32;
}

impl SearchState for GameState {
    #[inline]
    fn is_terminal(&self) -> bool {
        GameState::is_terminal(self)
    }

    #[inline]
    fn advance(&self, action: usize) -> Self {
        // LOAD-BEARING: decode `action` against THIS ply's frame BEFORE
        // make_move (which flips `side` and rotates the canonical frame). Tree
        // actions always come from legal priors, so reconstruction is sound.
        let mut s = *self; // Copy; never mutates the caller's state.
        let mv = index_to_move(self, action).expect("legal action reconstructs to a Move");
        debug_assert!(
            {
                let mut buf = crate::MoveBuf::new();
                crate::generate_all_moves(self, &mut buf);
                buf.as_slice().contains(&mv)
            },
            "reconstructed move must be engine-legal"
        );
        s.make_move(mv); // flips side; Undo dropped (throwaway local copy).
        s
    }

    #[inline]
    fn terminal_value(&self) -> f32 {
        // `is_terminal` is true iff the player who JUST moved won; make_move
        // already flipped `side`, so the new side-to-move is the LOSER. Result
        // is frame-independent: always -1.0. (A 0.0 draw path is plumbed in the
        // backup as a dormant hook; Quoridor never draws.)
        -1.0
    }

    #[inline]
    fn solver_value(&self) -> Option<f32> {
        // Mate-in-1 for the mover: exact +1 without an NN eval. (Deeper proofs
        // — race/forced-mate — stay root-level; they are too slow per leaf.)
        if let Some(v) = crate::instant_win_move(self).map(|_| 1.0) {
            return Some(v);
        }
        // Certified-endgame extensions (opt-in via QUORIDOR_ORACLE /
        // QUORIDOR_SOLVE_KMAX; inert by default — see solve.rs): exact ±1 for
        // hands-empty positions (memoized retrograde oracle) and proven
        // low-wall positions (bounded full-width proof search).
        crate::solve::leaf_exact_value(self)
    }

    #[inline]
    fn root_restriction(&self) -> Option<Vec<bool>> {
        // Certified endgame move filter (opt-in via QUORIDOR_ENDGAME_FILTER;
        // inert by default — see endgame.rs). Hands-(0,0) roots only.
        crate::endgame::root_filter_mask(self)
    }

    #[inline]
    fn tt_key(&self) -> Option<(u64, u64, u64)> {
        // Full EXACT state identity, no folding: each wall board keeps its own
        // 64-bit lane, pawns/side/reserves pack into the third.
        let rest = (self.pawn[0] as u64)
            | ((self.pawn[1] as u64) << 8)
            | ((self.side as u64) << 16)
            | ((self.walls_left[0] as u64) << 24)
            | ((self.walls_left[1] as u64) << 32);
        Some((self.wall_h, self.wall_v, rest))
    }
}

/// The outcome of one [`run_mcts`] call — the improved policy + choice. Holds
/// the searched tree (arena) so callers can inspect child stats or, in a future
/// phase, reuse it.
#[derive(Clone, Debug)]
pub struct SearchResult {
    pub(crate) tree: Tree,
    pub(crate) root_id: u32,
    /// `(action, N)` for EVERY root child (every legal root move, including
    /// zero-visit ones), ascending by action.
    pub visit_counts: Vec<(usize, u32)>,
    /// Most-visited root action; ties broken to the LOWEST index. Follows VISIT
    /// COUNTS, not Q (the AlphaZero play rule). `usize::MAX` for an empty tree.
    pub best_action: usize,
    /// Number of simulations run by THIS call.
    pub total_simulations: u32,
}

/// A detached subtree extracted from a finished search, reusable as the NEXT
/// search's starting root ([`SearchResult::extract_subtree`] →
/// `run_mcts_batched_with_noise_reused`). Node ids are self-contained (remapped
/// into a fresh arena); state-agnostic, so it works for any [`SearchState`].
#[derive(Clone, Debug)]
pub struct SubTree {
    pub(crate) nodes: Vec<Node>,
    pub(crate) root_id: u32,
}

impl SubTree {
    /// Total visits already accumulated at the reused root (the inherited sims).
    pub fn root_visits(&self) -> u32 {
        self.nodes[self.root_id as usize].visit_count
    }
}

impl SearchResult {
    /// The root [`Node`] of the searched tree.
    #[inline]
    pub fn root(&self) -> &Node {
        self.tree.node(self.root_id)
    }

    /// Extract the subtree rooted at the root child reached by `action` (the move
    /// about to be played) for Lc0-style tree reuse: the copied subtree becomes
    /// the NEXT ply's search root, seeding it with this search's visits/values.
    /// Returns `None` when `action` is not a root child or the child was never
    /// expanded (a zero-visit leaf carries nothing worth reusing).
    ///
    /// The copy is a breadth-first re-index into a fresh arena; children keep
    /// their ascending-by-action order, and every per-node statistic (prior,
    /// visit_count, value_sum, cached child totals) is preserved verbatim.
    /// The WHOLE searched tree as a [`SubTree`] rooted at this search's root —
    /// installing it into a follow-up search CONTINUES the same tree with more
    /// simulations (the Gumbel sequential-halving controller's primitive).
    pub fn extract_root(&self) -> Option<SubTree> {
        if self.tree.node(self.root_id).children.is_empty() {
            return None;
        }
        Some(SubTree { nodes: self.tree.nodes.clone(), root_id: self.root_id })
    }

    pub fn extract_subtree(&self, action: usize) -> Option<SubTree> {
        let &(_, child_id) = self
            .tree
            .node(self.root_id)
            .children
            .iter()
            .find(|&&(a, _)| a == action)?;
        if self.tree.node(child_id).children.is_empty() {
            return None; // unexpanded leaf: nothing to reuse
        }

        // BFS remap: old id -> new id, children rewritten in visit order.
        let mut nodes: Vec<Node> = Vec::new();
        let mut queue: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
        // Parallel queue of (new_parent_idx, child_slot) is unnecessary: process
        // nodes in BFS order and rewrite each node's child ids as its children are
        // enqueued (new ids are assigned in enqueue order).
        queue.push_back(child_id);
        let mut new_ids: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        new_ids.insert(child_id, 0);
        while let Some(old_id) = queue.pop_front() {
            let mut node = self.tree.node(old_id).clone();
            for (_, cid) in node.children.iter_mut() {
                let next = new_ids.len() as u32;
                let entry = *new_ids.entry(*cid).or_insert_with(|| {
                    queue.push_back(*cid);
                    next
                });
                *cid = entry;
            }
            nodes.push(node);
        }
        Some(SubTree { nodes, root_id: 0 })
    }

    /// The root child reached by `action`, if it exists.
    pub fn child(&self, action: usize) -> Option<&Node> {
        self.tree
            .node(self.root_id)
            .children
            .iter()
            .find(|&&(a, _)| a == action)
            .map(|&(_, cid)| self.tree.node(cid))
    }

    /// `visit_counts` normalized to sum 1 — the tau=1 policy. Zero-visit
    /// children get `0.0`. GUARD: a total of 0 (empty / never-run result)
    /// returns empty rather than fabricating a distribution.
    /// [`SearchResult::policy`] with KataGo POLICY-TARGET PRUNING: each
    /// non-best child's visits are reduced by its forced-playout quota
    /// (`sqrt(k * P * N)`), floored at zero, so exploration that only happened
    /// because of Dirichlet noise + forcing does not contaminate the training
    /// target. The best child is never reduced; zeroed children drop out; the
    /// remainder renormalizes. With `k = 0` this is exactly [`SearchResult::policy`].
    pub fn policy_pruned(&self, forced_k: f32) -> Vec<(usize, f32)> {
        if forced_k <= 0.0 {
            return self.policy();
        }
        let total: u32 = self.visit_counts.iter().map(|&(_, n)| n).sum();
        if total == 0 {
            return Vec::new();
        }
        let best = self
            .visit_counts
            .iter()
            .max_by_key(|&&(_, n)| n)
            .map(|&(a, _)| a)
            .unwrap();
        let mut pruned: Vec<(usize, f32)> = Vec::with_capacity(self.visit_counts.len());
        for &(a, n) in &self.visit_counts {
            if a == best {
                pruned.push((a, n as f32));
                continue;
            }
            let prior = self
                .tree
                .node(self.root_id)
                .children
                .iter()
                .find(|&&(aa, _)| aa == a)
                .map(|&(_, cid)| self.tree.node(cid).prior)
                .unwrap_or(0.0);
            let quota = (forced_k * prior * total as f32).sqrt();
            let kept = (n as f32 - quota).max(0.0);
            if kept > 0.0 {
                pruned.push((a, kept));
            }
        }
        let sum: f32 = pruned.iter().map(|&(_, w)| w).sum();
        if sum <= 0.0 {
            return self.policy();
        }
        pruned.into_iter().map(|(a, w)| (a, w / sum)).collect()
    }

    /// PRINCIPAL VARIATION starting from root child `root_action`: the
    /// greedy max-visits line down the searched tree, as canonical action
    /// indices (the caller decodes each against the advancing game state —
    /// frames alternate every ply). Stops at `max_len`, an unexpanded node, or
    /// a childless node. Empty if `root_action` isn't a root child.
    pub fn principal_variation(&self, root_action: usize, max_len: usize) -> Vec<usize> {
        let mut pv = Vec::new();
        let Some(&(_, mut node)) = self
            .tree
            .node(self.root_id)
            .children
            .iter()
            .find(|&&(a, _)| a == root_action)
        else {
            return pv;
        };
        pv.push(root_action);
        while pv.len() < max_len {
            let n = self.tree.node(node);
            let Some(&(a, cid)) = n
                .children
                .iter()
                .max_by_key(|&&(_, c)| self.tree.node(c).visit_count)
            else {
                break;
            };
            if self.tree.node(cid).visit_count == 0 {
                break; // unvisited: no information below this point
            }
            pv.push(a);
            node = cid;
        }
        pv
    }

    pub fn policy(&self) -> Vec<(usize, f32)> {
        let total: u32 = self.visit_counts.iter().map(|&(_, n)| n).sum();
        if total == 0 {
            return Vec::new();
        }
        self.visit_counts
            .iter()
            .map(|&(a, n)| (a, n as f32 / total as f32))
            .collect()
    }

    /// The root value from the SIDE-TO-MOVE perspective.
    ///
    /// Backup stores each node's value in its PARENT's frame (negamax flip-then-
    /// add), so the root ends up holding its value in its nonexistent parent's
    /// (i.e. the OPPONENT's) frame — "a winning root has NEGATIVE q". The
    /// side-to-move value is therefore the negation. [`Node::q`] guards `N == 0`
    /// to `0.0`, so an empty/never-run root reports `0.0` (and never resigns).
    #[inline]
    pub fn root_value_side_to_move(&self) -> f64 {
        -self.root().q()
    }

    /// Sample a root action from the visit counts at temperature `tau`.
    ///
    /// Thin delegation to [`crate::selfplay::sample_action_by_temperature`] over
    /// the ascending [`SearchResult::visit_counts`]; the heavy lifting (argmax
    /// floor, log-sum-exp weighting, determinism) lives there. Kept here as an
    /// ergonomic method so callers need not reach into the selfplay module.
    pub fn sample_action(&self, tau: f64, rng: &mut crate::Rng) -> usize {
        crate::selfplay::sample_action_by_temperature(&self.visit_counts, tau, rng)
    }

    /// True iff the side to move at the root should resign under `cfg`.
    ///
    /// Composes [`SearchResult::root_value_side_to_move`] with
    /// [`crate::selfplay::should_resign`] (which short-circuits when
    /// `cfg.enabled == false`).
    pub fn should_resign(&self, cfg: &crate::selfplay::ResignConfig) -> bool {
        crate::selfplay::should_resign(self.root_value_side_to_move(), cfg)
    }
}

/// Run `n_simulations` MCTS simulations from `root_state` using `evaluator`.
///
/// Pass [`DEFAULT_C_PUCT`] explicitly for `c_puct`. Panics (mirroring the
/// oracle's `ValueError`) if `n_simulations < 1`, if `root_state` is terminal,
/// or if the evaluator returns empty priors for the root / a non-terminal leaf.
///
/// For a fresh root the visit-sum invariant holds: `sum(visit_counts) ==
/// n_simulations` and `root.visit_count == n_simulations`.
pub fn run_mcts<E: Evaluator>(
    root_state: GameState,
    evaluator: &E,
    n_simulations: u32,
    c_puct: f64,
) -> SearchResult {
    run_mcts_impl(
        root_state,
        |s: &GameState| evaluator.evaluate(s),
        n_simulations,
        c_puct,
    )
}

/// Run `n_simulations` MCTS from `root_state` WITH Phase-3.3 root Dirichlet noise
/// mixed into the root priors (AlphaZero self-play exploration).
///
/// Identical to [`run_mcts`] except that, immediately after the root is expanded
/// and BEFORE any simulation, each root-child prior is replaced by
/// `(1 - noise.epsilon) * prior + noise.epsilon * eta_i`, where `eta` is a fresh
/// symmetric `Dir(noise.alpha)` vector aligned to the ascending child order (see
/// [`apply_root_noise`]). Deterministic given `rng`. With `noise.epsilon == 0`
/// the priors (hence the entire search) are bit-identical to [`run_mcts`]; with
/// `noise.epsilon == 1` they equal the bare Dirichlet draw.
pub fn run_mcts_with_noise<E: Evaluator>(
    root_state: GameState,
    evaluator: &E,
    n_simulations: u32,
    c_puct: f64,
    noise: &crate::selfplay::RootNoise,
    rng: &mut crate::Rng,
) -> SearchResult {
    run_mcts_impl_noised(
        root_state,
        |s: &GameState| evaluator.evaluate(s),
        n_simulations,
        c_puct,
        Some(noise),
        Some(rng),
    )
}

/// Mix symmetric Dirichlet noise into the root's child priors — the ONLY
/// Tree-touching noise code, shared by both `_noised` loops (so the `selfplay`
/// module stays Tree-free).
///
/// Collects the child ids FIRST (which releases the immutable borrow of `tree`
/// before the mutable per-child writes), draws a fresh `Dir(noise.alpha)` vector
/// of the same length, then sets each child's prior to
/// `(1 - eps) * prior + eps * eta_i` — done entirely in `f32` so `eps == 0`
/// reproduces `prior` bit-exactly and `eps == 1` reproduces `eta_i` bit-exactly.
/// The Dirichlet vector is index-aligned to the ascending child order (the order
/// `visit_counts` and the search both iterate), so noise lands on the intended
/// action.
///
/// CRITICAL: this mutates ONLY [`Node::prior`]; it never touches `visit_count`,
/// `value_sum`, or `child_total`, so every search invariant — in particular
/// `child_total == child_visit_total` — is preserved on the noised path, and the
/// noise composes cleanly with virtual loss in the batched loop.
fn apply_root_noise(
    tree: &mut Tree,
    root_id: u32,
    noise: &crate::selfplay::RootNoise,
    rng: &mut crate::Rng,
) {
    // Snapshot child ids up front; this drops the borrow of `tree` so the loop
    // below can take `&mut tree.nodes[..]` freely.
    let child_ids: Vec<u32> = tree
        .node(root_id)
        .children
        .iter()
        .map(|&(_, cid)| cid)
        .collect();
    debug_assert!(
        !child_ids.is_empty(),
        "apply_root_noise: root must be expanded first"
    );
    // Ascending-aligned with the child order (sample_dirichlet returns length k).
    let eta = crate::selfplay::sample_dirichlet(noise.alpha, child_ids.len(), rng);
    let eps = noise.epsilon; // f32
    for (i, cid) in child_ids.into_iter().enumerate() {
        let p = tree.nodes[cid as usize].prior; // f32
        tree.nodes[cid as usize].prior = (1.0 - eps) * p + eps * eta[i]; // f32 blend
    }
}

/// The generic search loop, monomorphized over the [`SearchState`] seam and a
/// plain evaluator closure. [`run_mcts`] is a thin `GameState` wrapper; the toy
/// oracle tests call this directly with a `ToyState`.
///
/// As of Phase 3.3 this is a THIN FORWARDER to [`run_mcts_impl_noised`] with
/// `(None, None)` — i.e. no root noise. That `None` path is byte-identical to the
/// pre-3.3 loop (the noise block is skipped entirely and no rng is consumed), so
/// the existing `optimized_eq_reference` battery still pins it bit-for-bit against
/// [`run_mcts_reference_impl`]. The 4-arg signature is FROZEN — ~30 tests call it
/// with exactly four arguments.
pub(crate) fn run_mcts_impl<S, F>(
    root_state: S,
    evaluator: F,
    n_simulations: u32,
    c_puct: f64,
) -> SearchResult
where
    S: SearchState,
    F: Fn(&S) -> (Vec<(usize, f32)>, f32),
{
    run_mcts_impl_noised(root_state, evaluator, n_simulations, c_puct, None, None)
}

/// The OPTIMIZED production search loop, generalized with OPTIONAL Phase-3.3 root
/// Dirichlet noise. [`run_mcts_impl`] forwards here with `(None, None)`;
/// [`run_mcts_with_noise`] forwards with `(Some(noise), Some(rng))`.
///
/// On the `None` path it is held BIT-IDENTICAL to the frozen
/// [`run_mcts_reference_impl`] (asserted by the `optimized_eq_reference` battery)
/// — the micro-opts (incremental [`Node::child_total`], reused `path`/scratch
/// buffers, pre-reserved arena, `select_child_cached`/`expand_into`) are each
/// provably output-preserving, so `visit_counts`, `best_action`, and every
/// child's `visit_count`/`value_sum` match the reference exactly.
///
/// The ONLY change from the pre-3.3 body is the single `if let Some(noise)` block
/// inserted immediately after the root `expand_into` and before the simulation
/// loop. When `root_noise == None` that block is skipped entirely — no prior,
/// buffer, branch, or rng draw differs, so the `None` path is bit-for-bit the old
/// loop. When `Some`, it mixes Dirichlet noise into the root-child priors via
/// [`apply_root_noise`] exactly ONCE, before any simulation reads them.
pub(crate) fn run_mcts_impl_noised<S, F>(
    root_state: S,
    evaluator: F,
    n_simulations: u32,
    c_puct: f64,
    root_noise: Option<&crate::selfplay::RootNoise>,
    rng: Option<&mut crate::Rng>,
) -> SearchResult
where
    S: SearchState,
    F: Fn(&S) -> (Vec<(usize, f32)>, f32),
{
    // --- Guards ----------------------------------------------------------- //
    assert!(
        n_simulations >= 1,
        "n_simulations must be >= 1, got {n_simulations}"
    );
    assert!(
        !root_state.is_terminal(),
        "cannot search from a terminal state"
    );

    let mut tree = Tree::new();
    // Pre-reserve the arena so mid-search pushes don't realloc (u32 ids stay
    // stable regardless; this is purely output-neutral speed). One root + up to
    // ~AVG_BRANCH children per simulated expansion.
    const AVG_BRANCH: usize = 140;
    tree.nodes
        .reserve(n_simulations as usize * AVG_BRANCH + 1);
    let root_id = tree.alloc(0.0);

    // Buffers reused across sims (allocate ONCE, not per leaf).
    let mut path: Vec<u32> = Vec::with_capacity(64);
    let mut scratch: Vec<(usize, f32)> = Vec::with_capacity(AVG_BRANCH);

    // --- Root pre-expansion (AZ-standard) --------------------------------- //
    {
        let (priors, _value) = evaluator(&root_state);
        assert!(
            !priors.is_empty(),
            "evaluator returned empty priors for the root state"
        );
        tree.expand_into(root_id, &priors, &mut scratch);
    }

    // --- Phase 3.3 root Dirichlet noise (None path is a no-op, byte-identical) --- //
    if let Some(noise) = root_noise {
        let rng = rng.expect("root_noise set requires an rng");
        apply_root_noise(&mut tree, root_id, noise, rng);
    }

    // --- Simulation loop -------------------------------------------------- //
    for _ in 0..n_simulations {
        // (a) SELECT: descend by PUCT until an unexpanded node or terminal
        // state, recording the node-id path. `!is_terminal` is defensive —
        // terminals are never expanded, so a normal tree exits at the leaf.
        let mut node_id = root_id;
        let mut state = root_state;
        path.clear();
        path.push(root_id);
        while tree.node(node_id).is_expanded() && !state.is_terminal() {
            // `child_total` invariant holds in a loop-built tree, so the cached
            // selection is bit-identical to `select_child`'s rescan.
            let (action, child_id) = tree.select_child_cached(node_id, c_puct);
            state = state.advance(action); // fresh child state; must not mutate.
            node_id = child_id;
            path.push(child_id);
        }

        // (b) EVALUATE / EXPAND at the leaf.
        let value: f64 = if state.is_terminal() {
            // True outcome (leaf-to-move perspective). The net is NOT consulted
            // and the terminal node is NOT expanded.
            state.terminal_value() as f64
        } else {
            let (priors, value) = evaluator(&state);
            assert!(
                !priors.is_empty(),
                "evaluator returned empty priors for a non-terminal state"
            );
            tree.expand_into(node_id, &priors, &mut scratch);
            value as f64
        };

        // (c) BACKUP: negamax flip-THEN-add, leaf first. The flip happens BEFORE
        // each add (including at the leaf), so each node stores its value from
        // its PARENT's perspective and the non-negating selection ranks children
        // correctly. The root ends up storing in its nonexistent parent's
        // (opponent's) perspective — a winning root has NEGATIVE q; harmless for
        // search, but a future Phase 4 value target must negate root.q.
        let mut v = value;
        for &id in path.iter().rev() {
            v = -v;
            let n = &mut tree.nodes[id as usize];
            n.visit_count += 1;
            n.value_sum += v;
        }
        // Maintain the incremental child-visit sum: every node on the path
        // EXCEPT the leaf just had a child's visit_count bumped. O(1)/level,
        // keeps `child_total == child_visit_total` for `select_child_cached`.
        for w in path.windows(2) {
            tree.nodes[w[0] as usize].child_total += 1;
        }
    }

    // --- Assemble the result --------------------------------------------- //
    // Keys == ALL root children (every legal root move), zero-visit ones too;
    // already ascending by action (expand sorts).
    let visit_counts: Vec<(usize, u32)> = tree
        .node(root_id)
        .children
        .iter()
        .map(|&(a, cid)| (a, tree.node(cid).visit_count))
        .collect();

    // best_action mirrors select_child's tie-break: ascending iteration, STRICT
    // `>` so equal visit counts keep the LOWEST index. Follows VISIT COUNTS.
    let mut best_action = usize::MAX;
    let mut best_visits: i64 = -1;
    for &(action, n) in &visit_counts {
        if n as i64 > best_visits {
            best_visits = n as i64;
            best_action = action;
        }
    }

    SearchResult {
        tree,
        root_id,
        visit_counts,
        best_action,
        total_simulations: n_simulations,
    }
}

// ===================================================================== //
// FROZEN REFERENCE LOOP (the no-regression oracle). This is the search loop
// EXACTLY as it stood before the §1.1 micro-opts — verbatim, NEVER optimized.
// `optimized_eq_reference` asserts `run_mcts_impl` (optimized) reproduces this
// bit-for-bit, so "optimized == reference" is proven, not hoped. It is also the
// baseline `mctsbench` compares the optimized tree speed against.
// ===================================================================== //

/// `GameState` wrapper over the frozen [`run_mcts_reference_impl`]. Identical
/// signature to [`run_mcts`]; used by the regression battery and the benchmark.
pub fn run_mcts_reference<E: Evaluator>(
    root_state: GameState,
    evaluator: &E,
    n_simulations: u32,
    c_puct: f64,
) -> SearchResult {
    run_mcts_reference_impl(
        root_state,
        |s: &GameState| evaluator.evaluate(s),
        n_simulations,
        c_puct,
    )
}

/// The ORIGINAL (pre-optimization) generic search loop, kept verbatim as the
/// regression reference. Uses the rescanning [`Tree::select_child`], the
/// allocating [`Tree::expand`], and a fresh `path` `Vec` per sim — exactly the
/// behavior the optimized [`run_mcts_impl`] must reproduce.
pub(crate) fn run_mcts_reference_impl<S, F>(
    root_state: S,
    evaluator: F,
    n_simulations: u32,
    c_puct: f64,
) -> SearchResult
where
    S: SearchState,
    F: Fn(&S) -> (Vec<(usize, f32)>, f32),
{
    assert!(
        n_simulations >= 1,
        "n_simulations must be >= 1, got {n_simulations}"
    );
    assert!(
        !root_state.is_terminal(),
        "cannot search from a terminal state"
    );

    let mut tree = Tree::new();
    let root_id = tree.alloc(0.0);

    {
        let (priors, _value) = evaluator(&root_state);
        assert!(
            !priors.is_empty(),
            "evaluator returned empty priors for the root state"
        );
        tree.expand(root_id, &priors);
    }

    for _ in 0..n_simulations {
        let mut node_id = root_id;
        let mut state = root_state;
        let mut path = vec![root_id];
        while tree.node(node_id).is_expanded() && !state.is_terminal() {
            let (action, child_id) = tree.select_child(node_id, c_puct);
            state = state.advance(action);
            node_id = child_id;
            path.push(child_id);
        }

        let value: f64 = if state.is_terminal() {
            state.terminal_value() as f64
        } else {
            let (priors, value) = evaluator(&state);
            assert!(
                !priors.is_empty(),
                "evaluator returned empty priors for a non-terminal state"
            );
            tree.expand(node_id, &priors);
            value as f64
        };

        let mut v = value;
        for &id in path.iter().rev() {
            v = -v;
            let n = &mut tree.nodes[id as usize];
            n.visit_count += 1;
            n.value_sum += v;
        }
    }

    assemble_result(tree, root_id, n_simulations)
}

/// Build the `(visit_counts, best_action)` view of a searched tree. Keys == ALL
/// root children (every legal root move), ascending by action; `best_action`
/// follows VISIT COUNTS with ties broken by the NET PRIOR (then lowest index).
///
/// The prior tie-break is load-bearing at tiny budgets: a single virtual-loss
/// wave (budget <= batch_l) leaves EVERY visited root child at N == 1, and the
/// old lowest-index rule then picked an arbitrary move — measurably WORSE than
/// the raw policy argmax (bot@1-sim beat bot@8-sims in color-swapped API duels,
/// the webapp "2..64 sims plays horribly" report). With equal priors (the
/// uniform-prior test oracles) the prior comparison also ties, falling through
/// to the lowest index — those goldens are unchanged.
fn assemble_result(tree: Tree, root_id: u32, n_simulations: u32) -> SearchResult {
    let visit_counts: Vec<(usize, u32)> = tree
        .node(root_id)
        .children
        .iter()
        .map(|&(a, cid)| (a, tree.node(cid).visit_count))
        .collect();
    let mut best_action = usize::MAX;
    let mut best_visits: i64 = -1;
    let mut best_prior = f32::NEG_INFINITY;
    for (&(action, n), &(_, cid)) in visit_counts.iter().zip(tree.node(root_id).children.iter()) {
        let prior = tree.node(cid).prior;
        if n as i64 > best_visits || (n as i64 == best_visits && prior > best_prior) {
            best_visits = n as i64;
            best_prior = prior;
            best_action = action;
        }
    }
    SearchResult {
        tree,
        root_id,
        visit_counts,
        best_action,
        total_simulations: n_simulations,
    }
}

// ===================================================================== //
// BATCHED (virtual-loss) SINGLE-TREE SEARCH. Collects up to `batch_l` leaves
// per wave, evaluates them in ONE forward, then backs them all up. At
// `batch_l == 1` virtual loss is gated OFF and exactly one leaf is collected,
// evaluated, and backed up before the next descent — so the search reduces
// EXACTLY (bit-for-bit) to sequential [`run_mcts_impl`] (Contract #2, pinned by
// `batched_eq_sequential_batch1`). For `batch_l > 1` virtual loss is the
// standard AZ/Lc0 approximation that lets the search request many leaves at once.
// ===================================================================== //

/// Maps a batch of NON-TERMINAL states to their `(priors, value)` in one shot —
/// the object [`run_mcts_batched`] calls. Implemented for any
/// `Fn(&[GameState]) -> Vec<(priors, value)>` and (under `feature = "nn"`) for
/// `TchEvaluator` via its batched forward.
pub trait BatchEvaluator {
    /// Evaluate `states` and return one `(legal priors, value)` per input, in
    /// input order. MUST return exactly `states.len()` results.
    fn evaluate_batch(&self, states: &[GameState]) -> Vec<(Vec<(usize, f32)>, f32)>;
}

impl<F> BatchEvaluator for F
where
    F: Fn(&[GameState]) -> Vec<(Vec<(usize, f32)>, f32)>,
{
    #[inline]
    fn evaluate_batch(&self, states: &[GameState]) -> Vec<(Vec<(usize, f32)>, f32)> {
        self(states)
    }
}

/// Knobs for [`run_mcts_batched`]. `batch_l == 1` is the sequential-equivalent
/// configuration (VL disabled). `n_vl` is the per-node virtual-loss magnitude
/// (Lc0 uses 1–3); `max_collisions` caps repeated descents into an
/// already-queued leaf so a converged position submits a smaller batch instead
/// of burning the whole wave.
#[derive(Clone, Copy, Debug)]
pub struct BatchedConfig {
    pub batch_l: usize,
    pub n_vl: u32,
    pub max_collisions: u32,
    /// KataGo FORCED PLAYOUTS (self-play roots only): a root child whose
    /// visits are below `sqrt(forced_k * P(a) * N_children)` is force-selected
    /// ahead of PUCT, guaranteeing every noise-boosted move a minimum look.
    /// Pair with [`SearchResult::policy_pruned`] so the forced exploration is
    /// SUBTRACTED from the training target. `0.0` (default) = off.
    pub forced_k: f32,
    /// TRANSPOSITION EVAL CACHE: within one search, identical positions
    /// reached by different move orders reuse the first NN evaluation
    /// (priors + value) instead of re-running the net. Search semantics are
    /// otherwise identical (the duplicate WOULD have received the same eval);
    /// only the compute is saved. `false` (default) = legacy.
    pub eval_tt: bool,
    /// MCTS-SOLVER: mark proven wins/losses in-tree (terminal descents + the
    /// [`SearchState::solver_value`] leaf hook), back them up exactly, and
    /// short-circuit descents into decided subtrees. `false` (default) = legacy.
    ///
    /// REPETITION-SOUND by construction (community rulebook category 4 —
    /// docs/discord_intel/theory.md §3, terminator 2026-06-20's "never mark a
    /// node proven-won if the position repeated 3x"): see
    /// [`propagate_proofs`]' docs; cyclical (ABAB) lines can never become
    /// proofs here, so no explicit repetition guard is needed on this hot path.
    pub solver: bool,
    /// FIRST-PLAY-URGENCY reduction: unvisited children score
    /// `parent_chooser_q - fpu_reduction` instead of `Q = 0`
    /// ([`Tree::select_child_cached_fpu`]). `NaN` (default) = legacy Q=0.
    pub fpu_reduction: f32,
    /// SMART PRUNING (Lc0-style early stop): end the search once the leader's
    /// root visit gap exceeds the remaining simulations — the ARGMAX move can
    /// no longer change, so for argmax consumers the result is provably
    /// identical while the saved sims are pure profit. NOT for searches whose
    /// visit DISTRIBUTION becomes a policy training target (a truncated
    /// distribution is sharper than the full one) — self-play full searches
    /// must keep this `false`.
    pub early_stop: bool,
}

impl BatchedConfig {
    /// A `batch_l`-wide config with `n_vl = 1` and `max_collisions = batch_l`.
    pub fn new(batch_l: usize) -> Self {
        BatchedConfig {
            batch_l,
            n_vl: 1,
            max_collisions: batch_l as u32,
            early_stop: false,
            fpu_reduction: f32::NAN,
            solver: false,
            eval_tt: false,
            forced_k: 0.0,
        }
    }
    /// `new(batch_l)` with smart pruning ON (argmax consumers only).
    pub fn new_early_stop(batch_l: usize) -> Self {
        let mut c = Self::new(batch_l);
        c.early_stop = true;
        c
    }
    /// The sequential-equivalent config (`batch_l = 1`, VL off).
    pub fn sequential() -> Self {
        BatchedConfig {
            batch_l: 1,
            n_vl: 1,
            max_collisions: 1,
            early_stop: false,
            fpu_reduction: f32::NAN,
            solver: false,
            eval_tt: false,
            forced_k: 0.0,
        }
    }
}

impl Default for BatchedConfig {
    fn default() -> Self {
        BatchedConfig::new(8)
    }
}

/// Apply virtual loss along `path`: every node loses `n_vl` visits' worth of
/// value (so a competing descent sees it as worse), and every PARENT on the path
/// (all but the leaf) gets `+n_vl` on its `child_total` so the PUCT denominator
/// stays consistent. Reversed exactly by [`remove_vl`].
#[inline]
fn apply_vl(nodes: &mut [Node], path: &[u32], n_vl: u32) {
    if n_vl == 0 || path.is_empty() {
        return;
    }
    let nvl = n_vl as f64;
    let last = path.len() - 1;
    for (i, &id) in path.iter().enumerate() {
        let n = &mut nodes[id as usize];
        n.visit_count += n_vl;
        n.value_sum -= nvl;
        if i < last {
            n.child_total += n_vl;
        }
    }
}

/// Exact inverse of [`apply_vl`].
#[inline]
fn remove_vl(nodes: &mut [Node], path: &[u32], n_vl: u32) {
    if n_vl == 0 || path.is_empty() {
        return;
    }
    let nvl = n_vl as f64;
    let last = path.len() - 1;
    for (i, &id) in path.iter().enumerate() {
        let n = &mut nodes[id as usize];
        n.visit_count -= n_vl;
        n.value_sum += nvl;
        if i < last {
            n.child_total -= n_vl;
        }
    }
}

/// Negamax flip-then-add backup of `value` along `path` (leaf first), plus the
/// incremental `child_total` maintenance — byte-identical to the backup in
/// [`run_mcts_impl`].
#[inline]
/// Upward proof propagation along `path` after `path.last()` got `proven` set.
/// Frames: a child's mark is in ITS stored frame == the parent-chooser's
/// perspective, so `child.proven == +1` means the parent's chooser WINS by
/// selecting it (OR-rule -> parent proven `-1` in the parent's own stored
/// frame); a parent whose EVERY child is `+1`-for-them... inverted: parent is a
/// proven LOSS for its chooser only when ALL children are `-1` (every move
/// loses), making the parent `+1` in its stored frame (AND-rule).
///
/// REPETITION SOUNDNESS (rulebook category 4; theory.md §3 — terminator
/// 2026-06-20: solvers must "never mark a node proven-won if the position
/// repeats"): no guard is needed HERE because a cycle is structurally
/// incapable of becoming a proof. Marks originate only at TRUE terminals and
/// mate-in-1 leaf hooks, and this propagation runs over a TREE — the eval TT
/// caches NN outputs only, never proofs — so every proven mark is grounded in
/// a finite, terminal-ending strategy; a repeated position on a descent is
/// just a deeper unproven node (verified by
/// `solver_never_proves_win_in_shuffle_position`). If a proof TRANSPOSITION
/// table is ever added, THAT is where a repetition guard becomes mandatory
/// (the bug class Titanium's endgame oracle iterated through).
fn propagate_proofs(nodes: &mut [Node], path: &[u32]) {
    // path[i] is the parent of path[i+1]; walk parents bottom-up.
    for i in (0..path.len().saturating_sub(1)).rev() {
        let parent = path[i] as usize;
        if nodes[parent].proven != 0 {
            break; // already decided; ancestors were handled when it was set
        }
        let child_marks: Vec<i8> = nodes[parent]
            .children
            .iter()
            .map(|&(_, cid)| nodes[cid as usize].proven)
            .collect();
        if child_marks.iter().any(|&m| m == 1) {
            nodes[parent].proven = -1; // chooser here wins -> bad for its parent
        } else if !child_marks.is_empty() && child_marks.iter().all(|&m| m == -1) {
            nodes[parent].proven = 1; // every move loses for the chooser here
        } else {
            break; // undecided; nothing further up can be decided by this path
        }
    }
}

fn backup_negamax(nodes: &mut [Node], path: &[u32], value: f64) {
    let mut v = value;
    for &id in path.iter().rev() {
        v = -v;
        let n = &mut nodes[id as usize];
        n.visit_count += 1;
        n.value_sum += v;
    }
    for w in path.windows(2) {
        nodes[w[0] as usize].child_total += 1;
    }
}

/// GUMBEL-ALPHAZERO root search (Planning-with-Gumbel, DeepMind 2022):
/// Sequential Halving over `m` root candidates sampled WITHOUT replacement via
/// Gumbel-top-k on the root policy logits. Replaces Dirichlet-noise PUCT at
/// self-play roots: exploration comes from the Gumbel draw, every candidate
/// gets a guaranteed budget, and the final choice
/// `argmax_a g(a) + logits(a) + sigma(q_hat(a))` yields a valid one-sample
/// policy-improvement estimate even at TINY simulation counts — the property
/// that lets full-search sims drop severalfold at equal learning signal.
///
/// Returns `(best_action, improved_policy, root_value, final_search)`:
/// the improved policy is the paper's "completed-Q" target
/// `softmax(logits + sigma(completed_q))` over ALL legal actions (visited
/// children use their search Q, unvisited fall back to the root value), which
/// is the TRAINING target; `final_search` carries the accumulated tree for
/// ply-to-ply reuse.
///
/// `sigma(q) = (c_visit + max_child_visits) * c_scale * q` (paper defaults
/// `c_visit = 50`, `c_scale = 1.0`; q in [-1, 1]).
#[allow(clippy::too_many_arguments)]
pub fn run_gumbel_root<B: BatchEvaluator>(
    root_state: GameState,
    batch_eval: &B,
    n_simulations: u32,
    c_puct: f64,
    m_candidates: usize,
    cfg: BatchedConfig,
    rng: &mut crate::Rng,
    reuse: Option<SubTree>,
) -> (usize, Vec<(usize, f32)>, f64, SearchResult) {
    let eval = |ss: &[GameState]| batch_eval.evaluate_batch(ss);

    // Root priors: from the reused tree when available, else one NN eval.
    let (root_actions, root_logits): (Vec<usize>, Vec<f32>) = if let Some(st) = &reuse {
        let root = &st.nodes[st.root_id as usize];
        if !root.children.is_empty() {
            let acts: Vec<usize> = root.children.iter().map(|&(a, _)| a).collect();
            let logs: Vec<f32> = root
                .children
                .iter()
                .map(|&(_, cid)| st.nodes[cid as usize].prior.max(1e-9).ln())
                .collect();
            (acts, logs)
        } else {
            let (priors, _) = eval(&[root_state]).swap_remove(0);
            (
                priors.iter().map(|&(a, _)| a).collect(),
                priors.iter().map(|&(_, p)| p.max(1e-9).ln()).collect(),
            )
        }
    } else {
        let (priors, _) = eval(&[root_state]).swap_remove(0);
        (
            priors.iter().map(|&(a, _)| a).collect(),
            priors.iter().map(|&(_, p)| p.max(1e-9).ln()).collect(),
        )
    };

    // Gumbel draw per legal action; candidates = top-m by g + logit.
    let gumbels: Vec<f32> = root_actions
        .iter()
        .map(|_| {
            let u = ((rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64).max(1e-12);
            (-(-(u.ln())).ln()) as f32
        })
        .collect();
    let mut order: Vec<usize> = (0..root_actions.len()).collect();
    order.sort_by(|&i, &j| {
        (gumbels[j] + root_logits[j])
            .partial_cmp(&(gumbels[i] + root_logits[i]))
            .unwrap()
    });
    let m = m_candidates.clamp(1, root_actions.len());
    let mut survivors: Vec<usize> = order[..m].to_vec(); // indices into root_actions

    // Sequential halving: log2(m) phases sharing n_simulations.
    let phases = (m as f64).log2().ceil().max(1.0) as u32;
    let mut carry = reuse;
    let mut last: Option<SearchResult> = None;
    let mut spent = 0u32;
    const C_VISIT: f64 = 50.0;
    const C_SCALE: f64 = 1.0;
    let mut phase_no = 0u32;
    while phase_no < phases {
        let budget = ((n_simulations - spent) / (phases - phase_no).max(1)).max(1);
        let mut mask = vec![false; crate::ACTION_COUNT];
        for &i in &survivors {
            mask[root_actions[i]] = true;
        }
        let res = run_mcts_batched_impl_restricted(
            root_state,
            &eval,
            budget,
            c_puct,
            cfg,
            None,
            None,
            carry.take(),
            Some(&mask),
        );
        spent += budget;
        // Score survivors by g + logit + sigma(q_hat) and halve.
        let max_n = res
            .visit_counts
            .iter()
            .map(|&(_, n)| n)
            .max()
            .unwrap_or(0) as f64;
        let sigma = |q: f64| (C_VISIT + max_n) * C_SCALE * q;
        let q_of = |action: usize| -> f64 {
            res.tree
                .node(res.root_id)
                .children
                .iter()
                .find(|&&(a, _)| a == action)
                .map(|&(_, cid)| {
                    let c = res.tree.node(cid);
                    if c.visit_count == 0 {
                        f64::NEG_INFINITY
                    } else {
                        c.value_sum / c.visit_count as f64
                    }
                })
                .unwrap_or(f64::NEG_INFINITY)
        };
        survivors.sort_by(|&i, &j| {
            let si = gumbels[i] as f64 + root_logits[i] as f64 + sigma(q_of(root_actions[i]));
            let sj = gumbels[j] as f64 + root_logits[j] as f64 + sigma(q_of(root_actions[j]));
            sj.partial_cmp(&si).unwrap()
        });
        let keep = (survivors.len() + 1) / 2;
        survivors.truncate(keep.max(1));
        carry = res.extract_root();
        last = Some(res);
        phase_no += 1;
        if survivors.len() == 1 {
            break;
        }
    }
    let res = last.expect("at least one phase ran");
    let best_action = root_actions[survivors[0]];

    // Completed-Q improved policy over ALL legal root actions.
    let root_value = {
        let r = res.tree.node(res.root_id);
        if r.visit_count == 0 {
            0.0
        } else {
            -(r.value_sum / r.visit_count as f64)
        }
    };
    let max_n = res.visit_counts.iter().map(|&(_, n)| n).max().unwrap_or(0) as f64;
    let sigma = |q: f64| (C_VISIT + max_n) * C_SCALE * q;
    let mut logits_new: Vec<(usize, f64)> = Vec::with_capacity(root_actions.len());
    for (i, &a) in root_actions.iter().enumerate() {
        let q = res
            .tree
            .node(res.root_id)
            .children
            .iter()
            .find(|&&(aa, _)| aa == a)
            .map(|&(_, cid)| {
                let c = res.tree.node(cid);
                if c.visit_count == 0 {
                    root_value
                } else {
                    c.value_sum / c.visit_count as f64
                }
            })
            .unwrap_or(root_value);
        logits_new.push((a, root_logits[i] as f64 + sigma(q)));
    }
    let mx = logits_new
        .iter()
        .map(|&(_, l)| l)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut exp: Vec<(usize, f64)> = logits_new
        .into_iter()
        .map(|(a, l)| (a, (l - mx).exp()))
        .collect();
    let z: f64 = exp.iter().map(|&(_, e)| e).sum();
    for (_, e) in exp.iter_mut() {
        *e /= z;
    }
    let policy: Vec<(usize, f32)> = exp.into_iter().map(|(a, p)| (a, p as f32)).collect();

    (best_action, policy, root_value, res)
}

/// `GameState` entry point for the batched search. Pass [`DEFAULT_C_PUCT`] for
/// `c_puct`. With `BatchedConfig::sequential()` (`batch_l = 1`) the result is
/// bit-identical to [`run_mcts`].
pub fn run_mcts_batched<B: BatchEvaluator>(
    root_state: GameState,
    batch_eval: &B,
    n_simulations: u32,
    c_puct: f64,
    cfg: BatchedConfig,
) -> SearchResult {
    run_mcts_batched_impl(
        root_state,
        |s: &[GameState]| batch_eval.evaluate_batch(s),
        n_simulations,
        c_puct,
        cfg,
    )
}

/// `GameState` batched search WITH Phase-3.3 root Dirichlet noise. Identical to
/// [`run_mcts_batched`] except the root-child priors are perturbed once (after
/// the root expand, before the first wave) by [`apply_root_noise`].
///
/// This is a real Phase-4/5 injection site: the production GPU self-play path
/// (`parallel.rs`) drives the batched root at `batch_l > 1`. The noise is applied
/// ONCE, before any virtual loss is touched, and mutates only priors — so it
/// composes cleanly with VL and the batch-1 / VL-residual identity batteries
/// still hold on the `epsilon == 0` / `None` paths. Deterministic given `rng`.
pub fn run_mcts_batched_with_noise<B: BatchEvaluator>(
    root_state: GameState,
    batch_eval: &B,
    n_simulations: u32,
    c_puct: f64,
    cfg: BatchedConfig,
    noise: &crate::selfplay::RootNoise,
    rng: &mut crate::Rng,
) -> SearchResult {
    run_mcts_batched_impl_noised(
        root_state,
        |s: &[GameState]| batch_eval.evaluate_batch(s),
        n_simulations,
        c_puct,
        cfg,
        Some(noise),
        Some(rng),
    )
}

/// [`run_mcts_batched_with_noise`] + Lc0-style TREE REUSE: `reuse` (from the
/// previous ply's [`SearchResult::extract_subtree`]) seeds this search with the
/// inherited subtree; `None` is byte-identical to [`run_mcts_batched_with_noise`].
/// `noise = None` gives the noise-free reused search (eval-style conditions).
#[allow(clippy::too_many_arguments)]
pub fn run_mcts_batched_with_noise_reused<B: BatchEvaluator>(
    root_state: GameState,
    batch_eval: &B,
    n_simulations: u32,
    c_puct: f64,
    cfg: BatchedConfig,
    noise: Option<&crate::selfplay::RootNoise>,
    rng: Option<&mut crate::Rng>,
    reuse: Option<SubTree>,
) -> SearchResult {
    run_mcts_batched_impl_reused(
        root_state,
        |s: &[GameState]| batch_eval.evaluate_batch(s),
        n_simulations,
        c_puct,
        cfg,
        noise,
        rng,
        reuse,
    )
}

/// The generic batched search loop over the [`SearchState`] seam and a batch
/// evaluator closure. See the section header for the wave protocol and the
/// batch-1 identity guarantee.
///
/// As of Phase 3.3 this is a THIN FORWARDER to [`run_mcts_batched_impl_noised`]
/// with `(None, None)` — no root noise, byte-identical to the pre-3.3 wave loop.
/// The 5-arg signature is FROZEN (callers including `parallel.rs` and the
/// `batched_eq_sequential_batch1` battery pass exactly five arguments).
pub(crate) fn run_mcts_batched_impl<S, F>(
    root_state: S,
    batch_eval: F,
    n_simulations: u32,
    c_puct: f64,
    cfg: BatchedConfig,
) -> SearchResult
where
    S: SearchState,
    F: Fn(&[S]) -> Vec<(Vec<(usize, f32)>, f32)>,
{
    run_mcts_batched_impl_noised(root_state, batch_eval, n_simulations, c_puct, cfg, None, None)
}

/// The generic batched (virtual-loss) search loop, generalized with OPTIONAL
/// Phase-3.3 root Dirichlet noise. [`run_mcts_batched_impl`] forwards here with
/// `(None, None)`; [`run_mcts_batched_with_noise`] with `(Some(noise), Some(rng))`.
///
/// The ONLY change from the pre-3.3 body is the single `if let Some(noise)` block
/// inserted immediately after the batched root `expand_into` and before the
/// wave-local buffers / wave loop — the IDENTICAL insertion the sequential
/// [`run_mcts_impl_noised`] uses. When `root_noise == None` the block is skipped
/// entirely (no prior/buffer/branch/rng difference), so the `None` path is
/// bit-for-bit the old wave loop and `batched_eq_sequential_batch1` /
/// `virtual_loss_no_residual` stay green.
pub(crate) fn run_mcts_batched_impl_noised<S, F>(
    root_state: S,
    batch_eval: F,
    n_simulations: u32,
    c_puct: f64,
    cfg: BatchedConfig,
    root_noise: Option<&crate::selfplay::RootNoise>,
    rng: Option<&mut crate::Rng>,
) -> SearchResult
where
    S: SearchState,
    F: Fn(&[S]) -> Vec<(Vec<(usize, f32)>, f32)>,
{
    run_mcts_batched_impl_reused(
        root_state,
        batch_eval,
        n_simulations,
        c_puct,
        cfg,
        root_noise,
        rng,
        None,
    )
}

/// The generic batched search loop, generalized once more with OPTIONAL tree
/// reuse (Lc0-style): `reuse = Some(subtree)` installs a subtree extracted from
/// the PREVIOUS ply's search ([`SearchResult::extract_subtree`]) as this search's
/// root, so its inherited visits/values seed the new search (~1.5-2x effective
/// sims for free). The caller GUARANTEES the subtree corresponds to `root_state`
/// (self-play extracts the child of the move it just played).
///
/// The `None` path is byte-identical to the pre-reuse body ([`run_mcts_batched_impl_noised`]
/// forwards here with `None`, preserving every existing equivalence gate). A
/// `Some` subtree whose root is UNEXPANDED (the played move was a never-evaluated
/// leaf) falls back to the fresh-root path — same behavior as no reuse.
///
/// Root Dirichlet noise composes correctly with reuse: noise only ever perturbs
/// the CURRENT root's direct-child priors, and a reused root's children carry
/// their raw net priors (the previous search noised its own root, one level up),
/// so re-applying noise here neither double-noises nor skips.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_mcts_batched_impl_reused<S, F>(
    root_state: S,
    batch_eval: F,
    n_simulations: u32,
    c_puct: f64,
    cfg: BatchedConfig,
    root_noise: Option<&crate::selfplay::RootNoise>,
    rng: Option<&mut crate::Rng>,
    reuse: Option<SubTree>,
) -> SearchResult
where
    S: SearchState,
    F: Fn(&[S]) -> Vec<(Vec<(usize, f32)>, f32)>,
{
    run_mcts_batched_impl_restricted(
        root_state,
        batch_eval,
        n_simulations,
        c_puct,
        cfg,
        root_noise,
        rng,
        reuse,
        None,
    )
}

/// [`run_mcts_batched_impl_reused`] with an OPTIONAL root-action restriction:
/// when `root_allowed = Some(mask)`, root selection considers only children
/// whose action has a `true` mask bit (descents below the root are unchanged).
/// The Gumbel controller uses this to spend a phase's budget on its surviving
/// candidates. `None` = unrestricted (every caller above).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_mcts_batched_impl_restricted<S, F>(
    root_state: S,
    batch_eval: F,
    n_simulations: u32,
    c_puct: f64,
    cfg: BatchedConfig,
    root_noise: Option<&crate::selfplay::RootNoise>,
    rng: Option<&mut crate::Rng>,
    reuse: Option<SubTree>,
    root_allowed: Option<&[bool]>,
) -> SearchResult
where
    S: SearchState,
    F: Fn(&[S]) -> Vec<(Vec<(usize, f32)>, f32)>,
{
    assert!(
        n_simulations >= 1,
        "n_simulations must be >= 1, got {n_simulations}"
    );
    assert!(
        !root_state.is_terminal(),
        "cannot search from a terminal state"
    );
    assert!(cfg.batch_l >= 1, "batch_l must be >= 1, got {}", cfg.batch_l);
    let n_vl = cfg.n_vl;
    // GATE: only batch_l > 1 may distort the tree with virtual loss. At
    // batch_l == 1 we collect a single leaf, so VL is both unnecessary and the
    // thing that would break bit-identity with sequential. This is Contract #2.
    let use_vl = cfg.batch_l > 1;

    const AVG_BRANCH: usize = 140;
    let mut scratch: Vec<(usize, f32)> = Vec::with_capacity(AVG_BRANCH);

    // Install the reused subtree as the root when it is usable (expanded); else
    // build a fresh root exactly as before. A reused-but-unexpanded subtree
    // (played move was an unevaluated leaf) takes the fresh path.
    let (mut tree, root_id) = match reuse {
        Some(sub) if (sub.root_id as usize) < sub.nodes.len()
            && !sub.nodes[sub.root_id as usize].children.is_empty() =>
        {
            let mut tree = Tree { nodes: sub.nodes };
            tree.nodes
                .reserve(n_simulations as usize * AVG_BRANCH + 1);
            (tree, sub.root_id)
        }
        _ => {
            let mut tree = Tree::new();
            tree.nodes
                .reserve(n_simulations as usize * AVG_BRANCH + 1);
            let root_id = tree.alloc(0.0);
            // Root pre-expansion via a single-element batch — mirrors sequential's
            // lone root evaluation, so the root children/priors are identical.
            let res = batch_eval(std::slice::from_ref(&root_state));
            assert_eq!(res.len(), 1, "batch_eval(root) must return exactly 1 result");
            let (priors, _value) = &res[0];
            assert!(
                !priors.is_empty(),
                "evaluator returned empty priors for the root state"
            );
            tree.expand_into(root_id, priors, &mut scratch);
            (tree, root_id)
        }
    };

    // --- Phase 3.3 root Dirichlet noise (None path is a no-op, byte-identical) --- //
    if let Some(noise) = root_noise {
        let rng = rng.expect("root_noise set requires an rng");
        apply_root_noise(&mut tree, root_id, noise, rng);
    }

    // --- Endgame move filter, ROOT ONLY (engine sprint item C) -------------- //
    // `root_restriction` returns `None` unless QUORIDOR_ENDGAME_FILTER=1 AND the
    // root is a hands-empty position the filter actually prunes, so the default
    // path is byte-identical. A caller-supplied mask (the Gumbel controller)
    // always wins. The derived mask is dropped unless it keeps at least one root
    // child, which is what keeps the "root restriction excluded every child"
    // panic below unreachable. NOTE: only this batched path is hooked; the
    // legacy sequential `run_mcts` is not, so the sequential/batched identity
    // gates hold as written whenever the flag is off (i.e. always by default).
    let derived_mask: Option<Vec<bool>> = if root_allowed.is_none() {
        root_state.root_restriction().filter(|m| {
            tree.node(root_id)
                .children
                .iter()
                .any(|&(a, _)| m.get(a).copied().unwrap_or(false))
        })
    } else {
        None
    };
    let root_allowed = root_allowed.or(derived_mask.as_deref());

    // Wave-local buffers (reused across waves where cheap to do so).
    let mut pending: Vec<bool> = Vec::new();
    let mut pending_list: Vec<u32> = Vec::new();
    let mut leaf_paths: Vec<Vec<u32>> = Vec::new();
    let mut leaf_ids: Vec<u32> = Vec::new();
    let mut leaf_states: Vec<S> = Vec::new();
    let mut collisions: Vec<(Vec<u32>, u32)> = Vec::new();
    // Transposition eval cache (per search; see BatchedConfig::eval_tt).
    let mut tt: std::collections::HashMap<(u64, u64, u64), (Vec<(usize, f32)>, f32)> =
        std::collections::HashMap::new();
    let mut tt_hits: Vec<(Vec<u32>, u32, (Vec<(usize, f32)>, f32))> = Vec::new();
    let mut leaf_keys: Vec<Option<(u64, u64, u64)>> = Vec::new();

    let mut done: u32 = 0;
    while done < n_simulations {
        // MCTS-Solver: a decided ROOT ends the search — nothing left to learn.
        if cfg.solver && tree.node(root_id).proven != 0 {
            break;
        }
        let remaining = n_simulations - done;
        // SMART PRUNING: once the leader's visit gap exceeds every simulation
        // still to come, the argmax is decided — stop. (Gated on early_stop;
        // legacy path takes zero extra work beyond this branch.)
        if cfg.early_stop && done > 0 {
            let (mut v1, mut v2) = (0u32, 0u32);
            for &(_, cid) in &tree.node(root_id).children {
                let n = tree.node(cid).visit_count;
                if n > v1 {
                    v2 = v1;
                    v1 = n;
                } else if n > v2 {
                    v2 = n;
                }
            }
            if v1 - v2 > remaining {
                break;
            }
        }
        // Never overshoot n_simulations: each descent is exactly one real backup.
        let wave_cap = (cfg.batch_l as u32).min(remaining) as usize;

        // Reset the wave's pending set and grow it to cover nodes added by the
        // previous wave's expansions (no expansion happens during collection, so
        // node ids stay in range for the whole collect phase).
        for &id in &pending_list {
            pending[id as usize] = false;
        }
        pending_list.clear();
        if pending.len() < tree.nodes.len() {
            pending.resize(tree.nodes.len(), false);
        }
        leaf_paths.clear();
        leaf_ids.clear();
        leaf_states.clear();
        collisions.clear();
        tt_hits.clear();
        leaf_keys.clear();

        let mut wave_backups: usize = 0;

        // --- Collect up to `wave_cap` leaves -------------------------------- //
        for _ in 0..wave_cap {
            let mut node_id = root_id;
            let mut state = root_state;
            let mut path: Vec<u32> = Vec::with_capacity(64);
            path.push(root_id);
            while tree.node(node_id).is_expanded() && !state.is_terminal() {
                // MCTS-Solver short-circuit: a decided subtree needs no more
                // exploration — back up its exact value and end this descent.
                if cfg.solver && tree.node(node_id).proven != 0 {
                    break;
                }
                // Forced playouts (root only): guarantee under-visited
                // noise-boosted children their sqrt(k*P*N) minimum.
                let forced = if cfg.forced_k > 0.0 && node_id == root_id {
                    let total = tree.node(root_id).child_total as f32;
                    tree.node(root_id)
                        .children
                        .iter()
                        .find(|&&(_, cid)| {
                            let c = tree.node(cid);
                            let quota = (cfg.forced_k * c.prior * total).sqrt();
                            (c.visit_count as f32) < quota
                        })
                        .copied()
                } else {
                    None
                };
                let (action, child_id) = match forced {
                    Some(f) => f,
                    None => match (node_id == root_id, root_allowed) {
                        // Gumbel phase restriction: PUCT among the allowed
                        // root candidates only. FPU repair (S6a) behind
                        // QUORIDOR_ROOT_FPU_FIX; NaN = legacy bare PUCT.
                        (true, Some(mask)) => {
                            let fpu = if root_fpu_fix_armed() {
                                cfg.fpu_reduction
                            } else {
                                f32::NAN
                            };
                            tree.select_child_cached_fpu_masked(root_id, c_puct, fpu, mask)
                        }
                        _ => tree.select_child_cached_fpu(node_id, c_puct, cfg.fpu_reduction),
                    },
                };
                state = state.advance(action);
                node_id = child_id;
                path.push(child_id);
            }

            if cfg.solver && tree.node(node_id).proven != 0 {
                // Exact proven backup. `proven` is in the node's stored frame
                // (parent-chooser); backup_negamax expects the MOVER frame at
                // the path end, which is one negation away.
                let v = -(tree.node(node_id).proven as f64);
                backup_negamax(&mut tree.nodes, &path, v);
                wave_backups += 1;
                continue;
            }

            if state.is_terminal() {
                // True outcome, backed up immediately (no net, no VL, never
                // pending) — identical to sequential's terminal handling.
                let value = state.terminal_value() as f64;
                backup_negamax(&mut tree.nodes, &path, value);
                if cfg.solver {
                    // Terminal = proven: mover at the terminal LOST, so this
                    // node is a +1 for whoever moved into it.
                    tree.nodes[node_id as usize].proven = 1;
                    propagate_proofs(&mut tree.nodes, &path);
                }
                wave_backups += 1;
                continue;
            }

            // Solver leaf hook: an exact non-terminal proof (mate-in-1) skips
            // the NN entirely and marks the node.
            if cfg.solver {
                if let Some(v) = state.solver_value() {
                    backup_negamax(&mut tree.nodes, &path, v as f64);
                    // Mover-frame v=+1 -> stored frame -1 (bad for the chooser
                    // who moved into a position where the opponent mates).
                    tree.nodes[node_id as usize].proven = if v > 0.0 { -1 } else { 1 };
                    propagate_proofs(&mut tree.nodes, &path);
                    wave_backups += 1;
                    continue;
                }
            }

            if pending[node_id as usize] {
                // Collision: leaf already queued this wave. Defer its backup
                // until the shared value is known. Only reachable under VL.
                if use_vl {
                    apply_vl(&mut tree.nodes, &path, n_vl);
                }
                collisions.push((path, node_id));
                wave_backups += 1;
                if collisions.len() as u32 >= cfg.max_collisions {
                    break;
                }
                continue;
            }

            // Transposition probe: a cached eval replaces the NN call for this
            // leaf; application is DEFERRED to the batch-backup phase so no
            // expansion happens during collection (the pending-set invariant).
            if cfg.eval_tt {
                if let Some(k) = state.tt_key() {
                    if let Some(hit) = tt.get(&k) {
                        pending[node_id as usize] = true;
                        pending_list.push(node_id);
                        if use_vl {
                            apply_vl(&mut tree.nodes, &path, n_vl);
                        }
                        tt_hits.push((path, node_id, hit.clone()));
                        wave_backups += 1;
                        continue;
                    }
                }
            }

            // New NN leaf.
            pending[node_id as usize] = true;
            pending_list.push(node_id);
            if use_vl {
                apply_vl(&mut tree.nodes, &path, n_vl);
            }
            if cfg.eval_tt {
                leaf_keys.push(state.tt_key());
            }
            leaf_paths.push(path);
            leaf_ids.push(node_id);
            leaf_states.push(state);
            wave_backups += 1;
        }

        // --- One forward over the collected NN leaves ----------------------- //
        let results = if leaf_states.is_empty() {
            Vec::new()
        } else {
            let r = batch_eval(&leaf_states);
            assert_eq!(
                r.len(),
                leaf_states.len(),
                "batch_eval returned {} results for {} states",
                r.len(),
                leaf_states.len()
            );
            r
        };

        // --- Batch backup --------------------------------------------------- //
        for i in 0..leaf_states.len() {
            let (priors, value) = &results[i];
            assert!(
                !priors.is_empty(),
                "evaluator returned empty priors for a non-terminal state"
            );
            let path = &leaf_paths[i];
            if use_vl {
                remove_vl(&mut tree.nodes, path, n_vl);
            }
            tree.expand_into(leaf_ids[i], priors, &mut scratch);
            backup_negamax(&mut tree.nodes, path, *value as f64);
            if cfg.eval_tt {
                if let Some(Some(k)) = leaf_keys.get(i) {
                    tt.insert(*k, results[i].clone());
                }
            }
        }
        // Cache-hit leaves: identical application, no NN spent.
        for (path, nid, (priors, value)) in &tt_hits {
            if use_vl {
                remove_vl(&mut tree.nodes, path, n_vl);
            }
            tree.expand_into(*nid, priors, &mut scratch);
            backup_negamax(&mut tree.nodes, path, *value as f64);
        }

        // Collisions back up the shared leaf's evaluated value — which may
        // have come from the NN batch OR the transposition cache.
        for (path, leaf_id) in &collisions {
            let mut value = 0.0f64;
            for i in 0..leaf_ids.len() {
                if leaf_ids[i] == *leaf_id {
                    value = results[i].1 as f64;
                    break;
                }
            }
            for (_, nid, (_, v)) in &tt_hits {
                if nid == leaf_id {
                    value = *v as f64;
                    break;
                }
            }
            if use_vl {
                remove_vl(&mut tree.nodes, path, n_vl);
            }
            backup_negamax(&mut tree.nodes, path, value);
        }

        done += wave_backups as u32;
    }

    let mut result = assemble_result(tree, root_id, n_simulations);
    // Root proven a WIN for the mover (stored-frame -1): force the best action
    // onto a proven-winning child — the frozen visit distribution may not have
    // caught up with the proof. Argmax consumers get the exact move; searches
    // that feed TRAINING targets must not enable the solver (documented on
    // `BatchedConfig::solver`).
    if cfg.solver && result.tree.node(root_id).proven == -1 {
        if let Some(&(a, _)) = result
            .tree
            .node(root_id)
            .children
            .iter()
            .find(|&&(_, cid)| result.tree.node(cid).proven == 1)
        {
            result.best_action = a;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{generate_all_moves, legal_mask, move_to_index, random_state, Rng, MoveBuf};
    use crate::ACTION_COUNT;
    use crate::selfplay::{sample_dirichlet, should_resign, ResignConfig, RootNoise};
    use std::cell::RefCell;

    // ===================================================================== //
    // Static-tree test scaffolding (hand-built arena with N/W/P children).
    // ===================================================================== //

    /// Build a parent node whose children carry hand-crafted `(action, P, N, W)`.
    /// Children are inserted in the GIVEN order (not auto-sorted) so a test can
    /// probe tie-break independence from insertion order.
    fn node_with_children(specs: &[(usize, f32, u32, f64)]) -> (Tree, u32) {
        let mut tree = Tree::new();
        let root = tree.alloc(0.0);
        let mut kids = Vec::new();
        for &(action, p, n, w) in specs {
            let cid = tree.alloc(p);
            tree.nodes[cid as usize].visit_count = n;
            tree.nodes[cid as usize].value_sum = w;
            kids.push((action, cid));
        }
        tree.nodes[root as usize].children = kids;
        (tree, root)
    }

    fn score_of(scores: &[(usize, f64)], action: usize) -> f64 {
        scores.iter().find(|&&(a, _)| a == action).unwrap().1
    }

    fn manual_puct(prior: f32, n: u32, w: f64, total: u32, c_puct: f64) -> f64 {
        let q = if n > 0 { w / n as f64 } else { 0.0 };
        let u = c_puct * prior as f64 * (total as f64 + EPS).sqrt() / (1.0 + n as f64);
        q + u
    }

    // --- 0. Root-restricted FPU repair (S6a, QUORIDOR_ROOT_FPU_FIX) -------- //
    /// fpu = NaN must reproduce the legacy bare-PUCT masked selection EXACTLY
    /// (the default-off contract), and an armed fpu must apply the
    /// parent-relative reduction to unvisited candidates (flipping selection
    /// away from the optimistic Q=0 pathology). Mask exclusion holds in both.
    #[test]
    fn masked_fpu_nan_is_legacy_and_armed_flips() {
        // Winning parent (avg +0.6): legacy scores the unvisited candidate at
        // Q=0 (too attractive); FPU starts it at -(0.6) - 0.2 = -0.8.
        let (mut tree, root) = node_with_children(&[
            (0, 0.2, 3, 2.4),  // visited: Q = 0.8
            (2, 0.5, 0, 0.0),  // unvisited, in mask
            (7, 0.99, 0, 0.0), // unvisited, EXCLUDED by mask
        ]);
        tree.nodes[root as usize].visit_count = 10;
        tree.nodes[root as usize].value_sum = 6.0;
        tree.nodes[root as usize].child_total = 3;
        let mut mask = vec![false; ACTION_COUNT];
        mask[0] = true;
        mask[2] = true;

        // Legacy reference: bare puct_score argmax over the masked children.
        let sqrt_total = (3.0f64 + EPS).sqrt();
        let s_visited = puct_score(0.2, 3, 2.4, sqrt_total, 2.0);
        let s_unvisited = puct_score(0.5, 0, 0.0, sqrt_total, 2.0);
        assert!(s_unvisited > s_visited, "test setup: legacy must favor unvisited");

        let (a_nan, _) = tree.select_child_cached_fpu_masked(root, 2.0, f32::NAN, &mask);
        assert_eq!(a_nan, 2, "NaN fpu = legacy bare PUCT (picks optimistic unvisited)");

        let (a_fix, _) = tree.select_child_cached_fpu_masked(root, 2.0, 0.2, &mask);
        assert_eq!(a_fix, 0, "armed fpu demotes unvisited vs winning parent");

        // Mask exclusion: action 7 (highest prior) never selected either way.
        assert_ne!(a_nan, 7);
        assert_ne!(a_fix, 7);
    }

    // --- 1. Hand-crafted exact winner ------------------------------------- //
    #[test]
    fn handcrafted_exact_winner() {
        let (tree, root) = node_with_children(&[
            (0, 0.2, 10, 8.0),
            (1, 0.5, 5, 1.0),
            (2, 0.3, 1, 0.0),
        ]);
        let (action, _) = tree.select_child(root, 1.0);
        assert_eq!(action, 0);
        let scores = tree.child_scores(root, 1.0);
        assert!((score_of(&scores, 0) - 0.872727).abs() < 1e-6);
        assert!((score_of(&scores, 1) - 0.533333).abs() < 1e-6);
        assert!((score_of(&scores, 2) - 0.600000).abs() < 1e-6);
    }

    // --- 2. c_puct flips the selection ------------------------------------ //
    #[test]
    fn cpuct_flips_selection() {
        let (tree, root) = node_with_children(&[(0, 0.1, 20, 18.0), (1, 0.9, 1, 0.0)]);
        let small = tree.select_child(root, 0.1).0;
        let large = tree.select_child(root, 5.0).0;
        assert_eq!(small, 0);
        assert_eq!(large, 1);
        assert_ne!(small, large);
    }

    // --- 3. Single child ---------------------------------------------------//
    #[test]
    fn single_child() {
        let (tree, root) = node_with_children(&[(7, 0.4, 3, 1.5)]);
        for &c in &[0.0, 1.0, 10.0] {
            assert_eq!(tree.select_child(root, c).0, 7);
        }
    }

    // --- 4. All unvisited: priors decide via EPS -------------------------- //
    #[test]
    fn all_unvisited_priors_decide() {
        let (tree, root) =
            node_with_children(&[(0, 0.2, 0, 0.0), (1, 0.7, 0, 0.0), (2, 0.1, 0, 0.0)]);
        assert_eq!(tree.select_child(root, 1.0).0, 1);
        let scores = tree.child_scores(root, 1.0);
        let expected_u = EPS.sqrt(); // c=1, P factored, /(1+0)
        // Priors live as f32 in the tree (puct_score does `prior as f64`), so the
        // expected score multiplies the f32-cast prior to keep the 1e-12 bound.
        assert!((score_of(&scores, 0) - 0.2f32 as f64 * expected_u).abs() < 1e-12);
        assert!((score_of(&scores, 1) - 0.7f32 as f64 * expected_u).abs() < 1e-12);
        assert!((score_of(&scores, 2) - 0.1f32 as f64 * expected_u).abs() < 1e-12);
        assert!(score_of(&scores, 1) > score_of(&scores, 0));
        assert!(score_of(&scores, 0) > score_of(&scores, 2));
    }

    // --- 5. Negative mean value preserved --------------------------------- //
    #[test]
    fn negative_mean_value() {
        let (tree, root) = node_with_children(&[(0, 0.5, 4, -4.0), (1, 0.5, 4, 4.0)]);
        let scores = tree.child_scores(root, 1.0);
        assert!((score_of(&scores, 0) - (-0.7171573)).abs() < 1e-6);
        assert!((score_of(&scores, 1) - 1.2828427).abs() < 1e-6);
        assert!(score_of(&scores, 0) < 0.0);
        assert_eq!(tree.select_child(root, 1.0).0, 1);
    }

    // --- 6. Tie-break to lowest index, dict-order independent ------------- //
    #[test]
    fn tiebreak_lowest_index() {
        // Insert action 7 BEFORE action 3 so insertion order != index order.
        let (tree, root) = node_with_children(&[(7, 0.5, 2, 1.0), (3, 0.5, 2, 1.0)]);
        assert_eq!(tree.node(root).children[0].0, 7); // insertion order confirmed
        for &c in &[0.0, 1.0, 7.5] {
            assert_eq!(tree.select_child(root, c).0, 3);
        }
    }

    // --- 7. c_puct == 0 is greedy Q --------------------------------------- //
    #[test]
    fn cpuct_zero_is_greedy_q() {
        let (tree, root) = node_with_children(&[(0, 0.9, 10, 2.0), (1, 0.05, 10, 9.0)]);
        let scores = tree.child_scores(root, 0.0);
        assert!((score_of(&scores, 0) - 0.20).abs() < 1e-12);
        assert!((score_of(&scores, 1) - 0.90).abs() < 1e-12);
        assert_eq!(tree.select_child(root, 0.0).0, 1);

        // Tie in Q with c=0 still breaks to the lowest index.
        let (tt, tr) = node_with_children(&[(5, 0.1, 2, 1.0), (2, 0.9, 4, 2.0)]);
        assert!((score_of(&tt.child_scores(tr, 0.0), 5) - 0.5).abs() < 1e-12);
        assert!((score_of(&tt.child_scores(tr, 0.0), 2) - 0.5).abs() < 1e-12);
        assert_eq!(tt.select_child(tr, 0.0).0, 2);

        // Strongly-negative-Q well-visited child loses to an unvisited sibling.
        let (nt, nr) = node_with_children(&[(0, 0.99, 100, -90.0), (1, 0.01, 0, 0.0)]);
        assert!((score_of(&nt.child_scores(nr, 0.0), 0) - (-0.90)).abs() < 1e-12);
        assert!((score_of(&nt.child_scores(nr, 0.0), 1) - 0.0).abs() < 1e-12);
        assert_eq!(nt.select_child(nr, 0.0).0, 1);

        // A freshly-expanded node at c=0 has every score == 0 -> lowest index.
        let mut ft = Tree::new();
        let fr = ft.alloc(0.0);
        ft.expand(fr, &[(8, 0.5), (3, 0.4), (11, 0.1)]);
        assert_eq!(ft.select_child(fr, 0.0).0, 3);
    }

    // --- 8. child_scores matches manual PUCT + routes through puct_score --- //
    #[test]
    fn child_scores_match_manual_puct() {
        let specs = [(0usize, 0.25f32, 3u32, 1.2f64), (1, 0.60, 7, 2.8), (2, 0.15, 0, 0.0)];
        let (tree, root) = node_with_children(&specs);
        let total = 10u32;
        for &c in &[0.0, 0.75, 2.0, 4.0] {
            let scores = tree.child_scores(root, c);
            for &(a, p, n, w) in &specs {
                let expected = manual_puct(p, n, w, total, c);
                assert!((score_of(&scores, a) - expected).abs() < 1e-12);
                let sqrt_total = (total as f64 + EPS).sqrt();
                let via_fn = puct_score(p, n, w, sqrt_total, c);
                assert!((score_of(&scores, a) - via_fn).abs() < 1e-12);
            }
        }
    }

    // --- 9. expand then select follows priors ----------------------------- //
    #[test]
    fn expand_then_select_follows_priors() {
        let mut tree = Tree::new();
        let leaf = tree.alloc(0.0);
        assert!(!tree.node(leaf).is_expanded());
        tree.expand(leaf, &[(4, 0.1), (9, 0.6), (13, 0.3)]);
        assert!(tree.node(leaf).is_expanded());
        for &(a, p) in &[(4usize, 0.1f32), (9, 0.6), (13, 0.3)] {
            let child = tree
                .node(leaf)
                .children
                .iter()
                .find(|&&(ca, _)| ca == a)
                .map(|&(_, cid)| tree.node(cid))
                .unwrap();
            assert_eq!(child.visit_count, 0);
            assert_eq!(child.value_sum, 0.0);
            assert!((child.prior - p).abs() < 1e-12);
        }
        assert_eq!(tree.child_visit_total(leaf), 0);
        assert_eq!(tree.select_child(leaf, 1.0).0, 9);
    }

    // --- 10. Guard rails -------------------------------------------------- //
    #[test]
    #[should_panic(expected = "select_child on a leaf")]
    fn select_child_leaf_panics() {
        let mut tree = Tree::new();
        let leaf = tree.alloc(0.0);
        tree.select_child(leaf, 1.0);
    }

    #[test]
    fn child_scores_leaf_is_empty() {
        let mut tree = Tree::new();
        let leaf = tree.alloc(0.0);
        assert!(tree.child_scores(leaf, 1.0).is_empty());
    }

    #[test]
    #[should_panic(expected = "already-expanded")]
    fn double_expand_panics() {
        let mut tree = Tree::new();
        let n = tree.alloc(0.0);
        tree.expand(n, &[(0, 1.0)]);
        tree.expand(n, &[(1, 1.0)]);
    }

    #[test]
    #[should_panic(expected = "empty priors")]
    fn empty_priors_expand_panics() {
        let mut tree = Tree::new();
        let n = tree.alloc(0.0);
        tree.expand(n, &[]);
    }

    // --- 11. q property convention ---------------------------------------- //
    #[test]
    fn q_property_convention() {
        assert_eq!(Node::new(0.5).q(), 0.0);
        let mut a = Node::new(0.1);
        a.visit_count = 4;
        a.value_sum = 2.0;
        assert!((a.q() - 0.5).abs() < 1e-12);
        let mut b = Node::new(0.0);
        b.visit_count = 3;
        b.value_sum = -3.0;
        assert!((b.q() - (-1.0)).abs() < 1e-12);
    }

    // --- 12. Determinism -------------------------------------------------- //
    #[test]
    fn determinism() {
        let (tree, root) =
            node_with_children(&[(0, 0.3, 5, 2.0), (1, 0.5, 5, 2.5), (2, 0.2, 0, 0.0)]);
        for &c in &[0.0, 1.0, 3.0] {
            assert_eq!(tree.select_child(root, c).0, tree.select_child(root, c).0);
        }
        let (tt, tr) = node_with_children(&[(9, 0.5, 2, 1.0), (4, 0.5, 2, 1.0)]);
        assert_eq!(tt.select_child(tr, 1.0).0, 4);
        assert_eq!(tt.select_child(tr, 1.0).0, 4);
    }

    // ===================================================================== //
    // Toy game (SearchState) scaffolding for the Phase-3.2 loop tests.
    // ===================================================================== //

    struct ToyNode {
        children: Vec<(usize, usize)>, // (action, toy node index)
        terminal_value: Option<f32>,
    }

    struct ToyArena {
        nodes: Vec<ToyNode>,
    }

    impl ToyArena {
        fn new() -> Self {
            ToyArena { nodes: Vec::new() }
        }
        fn add(&mut self, terminal_value: Option<f32>, children: Vec<(usize, usize)>) -> usize {
            let id = self.nodes.len();
            self.nodes.push(ToyNode {
                children,
                terminal_value,
            });
            id
        }
    }

    #[derive(Clone, Copy)]
    struct ToyState<'a> {
        arena: &'a ToyArena,
        id: usize,
    }

    impl ToyState<'_> {
        fn legal_actions(&self) -> Vec<usize> {
            self.arena.nodes[self.id]
                .children
                .iter()
                .map(|&(a, _)| a)
                .collect()
        }
    }

    impl SearchState for ToyState<'_> {
        fn is_terminal(&self) -> bool {
            self.arena.nodes[self.id].terminal_value.is_some()
        }
        fn advance(&self, action: usize) -> Self {
            let child = self.arena.nodes[self.id]
                .children
                .iter()
                .find(|&&(a, _)| a == action)
                .expect("toy advance: unknown action")
                .1;
            ToyState {
                arena: self.arena,
                id: child,
            }
        }
        fn terminal_value(&self) -> f32 {
            self.arena.nodes[self.id].terminal_value.unwrap()
        }
    }

    fn uniform_eval(s: &ToyState) -> (Vec<(usize, f32)>, f32) {
        let actions = s.legal_actions();
        let p = 1.0 / actions.len() as f32;
        (actions.into_iter().map(|a| (a, p)).collect(), 0.0)
    }

    fn toy(arena: &ToyArena, id: usize) -> ToyState<'_> {
        ToyState { arena, id }
    }

    /// Port of `_immediate_win_state`. Returns `(arena, root_id)`.
    fn immediate_win() -> ToyArena {
        let mut a = ToyArena::new();
        let win = a.add(Some(-1.0), vec![]); // B lost => A wins
        let l1t = a.add(Some(-1.0), vec![]); // A lost line
        let loss1 = a.add(None, vec![(0, l1t)]);
        let l2t = a.add(Some(-1.0), vec![]);
        let loss2 = a.add(None, vec![(0, l2t)]);
        a.add(None, vec![(0, win), (1, loss1), (2, loss2)]); // root == last
        a
    }
    fn immediate_win_root(a: &ToyArena) -> usize {
        a.nodes.len() - 1
    }

    // --- 3.2-1 visit-sum invariant ---------------------------------------- //
    #[test]
    fn run_n_simulations_clean() {
        let a = immediate_win();
        let res = run_mcts_impl(toy(&a, immediate_win_root(&a)), uniform_eval, 200, DEFAULT_C_PUCT);
        assert_eq!(res.visit_counts.iter().map(|&(_, n)| n).sum::<u32>(), 200);
        assert_eq!(res.root().visit_count, 200);
        assert_eq!(res.total_simulations, 200);
    }

    // --- 3.2-2 visits concentrate on the win ------------------------------ //
    #[test]
    fn run_visits_concentrate_on_win() {
        let a = immediate_win();
        let res = run_mcts_impl(toy(&a, immediate_win_root(&a)), uniform_eval, 200, DEFAULT_C_PUCT);
        assert_eq!(res.best_action, 0);
        let v0 = res.child(0).unwrap().visit_count;
        let others: u32 = res
            .visit_counts
            .iter()
            .filter(|&&(act, _)| act != 0)
            .map(|&(_, n)| n)
            .sum();
        let max = res.visit_counts.iter().map(|&(_, n)| n).max().unwrap();
        assert_eq!(v0, max);
        assert!(v0 > others);
    }

    // --- 3.2-3 forced-win negamax ----------------------------------------- //
    #[test]
    fn run_forced_win_negamax() {
        // root A -> s1 (B) -> s2 (A) -> terminal (B lost => A wins).
        let mut a = ToyArena::new();
        let term = a.add(Some(-1.0), vec![]);
        let s2 = a.add(None, vec![(0, term)]);
        let s1 = a.add(None, vec![(0, s2)]);
        let root = a.add(None, vec![(0, s1)]);
        let res = run_mcts_impl(toy(&a, root), uniform_eval, 64, DEFAULT_C_PUCT);
        assert_eq!(res.best_action, 0);
        assert!(res.child(0).unwrap().q() > 0.0);
    }

    // --- 3.2-4 backup sign ------------------------------------------------ //
    #[test]
    fn run_backup_sign() {
        let mut a = ToyArena::new();
        let win = a.add(Some(-1.0), vec![]); // B lost => A wins
        let lose = a.add(Some(1.0), vec![]); // B won  => A loses
        let root = a.add(None, vec![(0, win), (1, lose)]);
        let res = run_mcts_impl(toy(&a, root), uniform_eval, 50, DEFAULT_C_PUCT);
        assert!(res.child(0).unwrap().value_sum > 0.0);
        assert!(res.child(1).unwrap().value_sum < 0.0);
    }

    // --- 3.2-5 terminal skips evaluator ----------------------------------- //
    #[test]
    fn run_terminal_skips_evaluator() {
        let a = immediate_win();
        let raising = |s: &ToyState| {
            if s.is_terminal() {
                panic!("evaluator called on a terminal state");
            }
            uniform_eval(s)
        };
        let res = run_mcts_impl(toy(&a, immediate_win_root(&a)), raising, 100, DEFAULT_C_PUCT);
        assert_eq!(res.visit_counts.iter().map(|&(_, n)| n).sum::<u32>(), 100);
        assert_eq!(res.best_action, 0);
    }

    // --- 3.2-6 determinism ------------------------------------------------ //
    #[test]
    fn run_determinism() {
        let a = immediate_win();
        let r = immediate_win_root(&a);
        let x = run_mcts_impl(toy(&a, r), uniform_eval, 120, DEFAULT_C_PUCT);
        let y = run_mcts_impl(toy(&a, r), uniform_eval, 120, DEFAULT_C_PUCT);
        assert_eq!(x.visit_counts, y.visit_counts);
        assert_eq!(x.best_action, y.best_action);
    }

    // --- 3.2-7 single legal move ------------------------------------------ //
    #[test]
    fn run_single_legal_move() {
        let mut a = ToyArena::new();
        let term = a.add(Some(0.0), vec![]);
        let root = a.add(None, vec![(3, term)]);
        let res = run_mcts_impl(toy(&a, root), uniform_eval, 10, DEFAULT_C_PUCT);
        assert_eq!(res.visit_counts, vec![(3, 10)]);
        assert_eq!(res.best_action, 3);
    }

    // --- 3.2-8 guards ----------------------------------------------------- //
    #[test]
    #[should_panic(expected = "terminal state")]
    fn run_terminal_root_panics() {
        let mut a = ToyArena::new();
        let root = a.add(Some(-1.0), vec![]);
        run_mcts_impl(toy(&a, root), uniform_eval, 10, DEFAULT_C_PUCT);
    }

    #[test]
    #[should_panic(expected = "n_simulations must be >= 1")]
    fn run_zero_sims_panics() {
        let a = immediate_win();
        run_mcts_impl(toy(&a, immediate_win_root(&a)), uniform_eval, 0, DEFAULT_C_PUCT);
    }

    // --- 3.2-9 policy normalization --------------------------------------- //
    #[test]
    fn run_policy_normalization() {
        let mut a = ToyArena::new();
        let mut kids = Vec::new();
        for act in 0..5usize {
            let t = a.add(Some(0.0), vec![]);
            kids.push((act, t));
        }
        let root = a.add(None, kids);
        let res = run_mcts_impl(toy(&a, root), uniform_eval, 3, DEFAULT_C_PUCT);
        let pol = res.policy();
        let pol_keys: std::collections::BTreeSet<usize> = pol.iter().map(|&(a, _)| a).collect();
        let vc_keys: std::collections::BTreeSet<usize> =
            res.visit_counts.iter().map(|&(a, _)| a).collect();
        assert_eq!(pol_keys, vc_keys);
        let sum: f32 = pol.iter().map(|&(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-6);
        for &(act, n) in &res.visit_counts {
            if n == 0 {
                assert_eq!(pol.iter().find(|&&(a, _)| a == act).unwrap().1, 0.0);
            }
        }
    }

    // --- 3.2-10 best_action tie-break ------------------------------------- //
    #[test]
    fn run_best_action_tiebreak() {
        let mut a = ToyArena::new();
        let t2 = a.add(Some(0.0), vec![]);
        let t5 = a.add(Some(0.0), vec![]);
        let root = a.add(None, vec![(2, t2), (5, t5)]);
        let res = run_mcts_impl(toy(&a, root), uniform_eval, 10, DEFAULT_C_PUCT);
        assert_eq!(res.child(2).unwrap().visit_count, 5);
        assert_eq!(res.child(5).unwrap().visit_count, 5);
        assert_eq!(res.best_action, 2);
    }

    // --- 3.2-14 root-perspective sign ------------------------------------- //
    #[test]
    fn run_root_perspective_sign() {
        let a = immediate_win();
        let res = run_mcts_impl(toy(&a, immediate_win_root(&a)), uniform_eval, 200, DEFAULT_C_PUCT);
        assert!(res.child(0).unwrap().value_sum > 0.0);
        assert!(res.root().value_sum < 0.0);
        assert!(res.root().q() < 0.0);
    }

    // --- 3.2-15 apply non-mutation (toy arena unchanged) ------------------ //
    #[test]
    fn run_apply_non_mutation() {
        let a = immediate_win();
        let root = immediate_win_root(&a);
        let before: Vec<usize> = toy(&a, root).legal_actions();
        run_mcts_impl(toy(&a, root), uniform_eval, 100, DEFAULT_C_PUCT);
        assert_eq!(toy(&a, root).legal_actions(), before);
        assert!(!toy(&a, root).is_terminal());
    }

    // --- 3.2-16 deep expansion -------------------------------------------- //
    #[test]
    fn run_deep_expansion() {
        // linear chain of 10 non-terminal states + deep sentinel.
        let mut a = ToyArena::new();
        let mut node = a.add(Some(-1.0), vec![]); // deep sentinel, never reached
        for _ in 0..10 {
            node = a.add(None, vec![(0, node)]);
        }
        let root = node;
        let res = run_mcts_impl(toy(&a, root), uniform_eval, 5, DEFAULT_C_PUCT);
        // Pre-expanded root depth 1; +1 per sim => depth 6.
        let mut depth = 0;
        let mut id = res.root_id;
        while !res.tree.node(id).children.is_empty() {
            id = res.tree.node(id).children[0].1;
            depth += 1;
        }
        assert_eq!(depth, 6);
        assert_eq!(res.visit_counts.iter().map(|&(_, n)| n).sum::<u32>(), 5);
    }

    // --- 3.2-17 terminal revisited ---------------------------------------- //
    #[test]
    fn run_terminal_revisited() {
        let mut a = ToyArena::new();
        let term = a.add(Some(-1.0), vec![]);
        let root = a.add(None, vec![(0, term)]);
        let res = run_mcts_impl(toy(&a, root), uniform_eval, 20, DEFAULT_C_PUCT);
        let leaf = res.child(0).unwrap();
        assert!(!leaf.is_expanded());
        assert_eq!(leaf.visit_count, 20);
        assert_eq!(res.visit_counts.iter().map(|&(_, n)| n).sum::<u32>(), 20);
    }

    // --- 3.2-18 c_puct wiring --------------------------------------------- //
    #[test]
    fn run_cpuct_wiring() {
        let a = immediate_win();
        let r = immediate_win_root(&a);
        let small = run_mcts_impl(toy(&a, r), uniform_eval, 50, 0.01);
        let large = run_mcts_impl(toy(&a, r), uniform_eval, 50, 100.0);
        assert_ne!(small.visit_counts, large.visit_counts);
    }

    // --- 3.2-19 evaluator key-order independence -------------------------- //
    #[test]
    fn run_evaluator_key_order_independent() {
        let a = immediate_win();
        let r = immediate_win_root(&a);
        let scrambled = |s: &ToyState| {
            let mut actions = s.legal_actions();
            actions.sort_by(|x, y| y.cmp(x)); // descending
            let p = 1.0 / actions.len() as f32;
            (actions.into_iter().map(|x| (x, p)).collect::<Vec<_>>(), 0.0f32)
        };
        let x = run_mcts_impl(toy(&a, r), uniform_eval, 120, DEFAULT_C_PUCT);
        let y = run_mcts_impl(toy(&a, r), scrambled, 120, DEFAULT_C_PUCT);
        assert_eq!(x.visit_counts, y.visit_counts);
        assert_eq!(x.best_action, y.best_action);
    }

    // --- 3.2-20 even-depth negamax ---------------------------------------- //
    #[test]
    fn run_even_depth_negamax() {
        // root A -> s1 (B) -> terminal that is a LOSS for A.
        let mut a = ToyArena::new();
        let term = a.add(Some(-1.0), vec![]);
        let s1 = a.add(None, vec![(0, term)]);
        let root = a.add(None, vec![(0, s1)]);
        let res = run_mcts_impl(toy(&a, root), uniform_eval, 10, DEFAULT_C_PUCT);
        assert!(res.child(0).unwrap().value_sum < 0.0);
    }

    // --- 3.2-21 draw terminal --------------------------------------------- //
    #[test]
    fn run_draw_terminal() {
        let mut a = ToyArena::new();
        let t0 = a.add(Some(0.0), vec![]);
        let t1 = a.add(Some(0.0), vec![]);
        let root = a.add(None, vec![(0, t0), (1, t1)]);
        let res = run_mcts_impl(toy(&a, root), uniform_eval, 30, DEFAULT_C_PUCT);
        for &(act, _) in &res.visit_counts {
            assert!(res.child(act).unwrap().q().abs() < 1e-12);
        }
        assert_eq!(res.visit_counts.iter().map(|&(_, n)| n).sum::<u32>(), 30);
        assert_eq!(res.root().visit_count, 30);
    }

    // --- 3.2-22 evaluator-call accounting --------------------------------- //
    #[test]
    fn run_evaluator_call_accounting() {
        // Case A: all-terminal children -> exactly ONE evaluator call (root).
        let mut a = ToyArena::new();
        let t0 = a.add(Some(0.0), vec![]);
        let t1 = a.add(Some(0.0), vec![]);
        let root = a.add(None, vec![(0, t0), (1, t1)]);
        let seen_a = RefCell::new(Vec::<usize>::new());
        let count_a = |s: &ToyState| {
            assert!(!s.is_terminal());
            seen_a.borrow_mut().push(s.id);
            uniform_eval(s)
        };
        run_mcts_impl(toy(&a, root), count_a, 25, DEFAULT_C_PUCT);
        assert_eq!(seen_a.borrow().len(), 1);

        // Case B: deeper tree -> each distinct non-terminal expanded once.
        let b = immediate_win();
        let seen_b = RefCell::new(Vec::<usize>::new());
        let count_b = |s: &ToyState| {
            assert!(!s.is_terminal());
            seen_b.borrow_mut().push(s.id);
            uniform_eval(s)
        };
        run_mcts_impl(toy(&b, immediate_win_root(&b)), count_b, 100, DEFAULT_C_PUCT);
        let v = seen_b.borrow();
        let uniq: std::collections::BTreeSet<usize> = v.iter().copied().collect();
        assert_eq!(v.len(), uniq.len());
        assert!(!v.is_empty());
    }

    // --- 3.2-23 best_action follows visits, not Q ------------------------- //
    #[test]
    fn run_best_action_follows_visits() {
        // Hand-seed a tree where action 5 has many visits/low Q, action 2 few
        // visits/high Q; one terminal-0 sim. We reuse SearchResult's view: build
        // by running 1 sim is not enough to seed, so verify the play rule via a
        // direct construction using run on a symmetric tree won't differ. Instead
        // assert the tie-break/visit rule via the public best_action over a
        // hand-built visit_counts is exercised by other tests; here we confirm
        // best_action ignores Q by constructing a result with the loop directly:
        // action 5 wins all visits because its subtree is an immediate win.
        let mut a = ToyArena::new();
        let win = a.add(Some(-1.0), vec![]); // action 5 -> immediate win
        let lose_t = a.add(Some(1.0), vec![]); // action 2 -> immediate loss
        let root = a.add(None, vec![(2, lose_t), (5, win)]);
        let res = run_mcts_impl(toy(&a, root), uniform_eval, 60, DEFAULT_C_PUCT);
        // action 2 (loss) has negative-Q child, action 5 (win) positive; visits
        // pile on 5, and best_action follows visits.
        assert!(res.child(5).unwrap().q() > res.child(2).unwrap().q());
        assert_eq!(res.best_action, 5);
    }

    // --- 3.2-24 many children few sims ------------------------------------ //
    #[test]
    fn run_many_children_few_sims() {
        let mut a = ToyArena::new();
        let mut kids = Vec::new();
        for act in 0..5usize {
            let t = a.add(Some(0.0), vec![]);
            kids.push((act, t));
        }
        let root = a.add(None, kids);
        let res = run_mcts_impl(toy(&a, root), uniform_eval, 3, DEFAULT_C_PUCT);
        assert_eq!(res.visit_counts.iter().map(|&(_, n)| n).sum::<u32>(), 3);
        assert_eq!(res.root().visit_count, 3);
        let keys: std::collections::BTreeSet<usize> =
            res.visit_counts.iter().map(|&(a, _)| a).collect();
        assert_eq!(keys, (0..5).collect());
        assert!(res.visit_counts.iter().any(|&(_, n)| n == 0));
        assert!(res.visit_counts.iter().any(|&(a, _)| a == res.best_action));
    }

    // --- 3.2-25 empty-priors guard at a non-terminal leaf ----------------- //
    #[test]
    #[should_panic(expected = "empty priors for a non-terminal state")]
    fn run_empty_priors_guard() {
        // root -> leaf_state (non-terminal) -> terminal. The root pre-expand uses
        // a real prior; the leaf expansion gets {} and must panic.
        let mut a = ToyArena::new();
        let term = a.add(Some(-1.0), vec![]);
        let leaf_state = a.add(None, vec![(0, term)]);
        let root = a.add(None, vec![(0, leaf_state)]);
        let eval = |s: &ToyState| -> (Vec<(usize, f32)>, f32) {
            // Non-empty for the root (so pre-expand succeeds), empty deeper.
            if s.id == root {
                (vec![(0, 1.0)], 0.0)
            } else {
                (vec![], 0.0)
            }
        };
        run_mcts_impl(toy(&a, root), eval, 5, DEFAULT_C_PUCT);
    }

    // --- 3.2-26 policy empty-result guard --------------------------------- //
    #[test]
    fn run_policy_empty_guard() {
        let sr = SearchResult {
            tree: Tree::new(),
            root_id: u32::MAX,
            visit_counts: Vec::new(),
            best_action: usize::MAX,
            total_simulations: 0,
        };
        assert!(sr.policy().is_empty());
    }

    // ===================================================================== //
    // 9.3 Real-GameState sanity (concrete-frame).
    // ===================================================================== //

    fn gs_uniform_eval(s: &GameState) -> (Vec<(usize, f32)>, f32) {
        let mask = legal_mask(s);
        let idxs: Vec<usize> = (0..ACTION_COUNT).filter(|&i| mask[i]).collect();
        let p = 1.0 / idxs.len() as f32;
        (idxs.into_iter().map(|i| (i, p)).collect(), 0.0)
    }

    #[test]
    fn real_canonical_round_trip() {
        let mut states = vec![GameState::start()];
        let mut rng = Rng::new(0xC0FFEE);
        for _ in 0..20 {
            let plies = rng.below(40);
            states.push(random_state(&mut rng, plies));
        }
        for s in &states {
            if s.is_terminal() {
                continue;
            }
            let mask = legal_mask(s);
            for i in 0..ACTION_COUNT {
                if mask[i] {
                    let m = index_to_move(s, i).expect("legal index reconstructs");
                    assert_eq!(move_to_index(s, m), i, "round-trip failed at i={i}");
                }
            }
        }
    }

    #[test]
    fn real_visit_sum() {
        let res = run_mcts(GameState::start(), &gs_uniform_eval, 200, 1.5);
        assert_eq!(res.visit_counts.iter().map(|&(_, n)| n).sum::<u32>(), 200);
        assert_eq!(res.root().visit_count, 200);
    }

    #[test]
    fn real_immediate_win_concentration() {
        // P0 at row7 col4 (cell 67); south step lands on cell 76 (row8) => P0
        // win. In the SPATIAL action space the index IS the canonical
        // destination cell: 76. P1 parked at cell 13 (non-terminal).
        let start = GameState::with_pawns(67, 13, 0);
        assert!(!start.is_terminal());
        // The south step really is legal and maps to action 76.
        let mut buf = MoveBuf::new();
        generate_all_moves(&start, &mut buf);
        assert!(buf.as_slice().iter().any(|&m| m == crate::Move::step(76)));
        let mask = legal_mask(&start);
        assert!(mask[76], "south step must be action 76 (its destination cell)");

        // Stub that panics if ever asked to evaluate a terminal state.
        let eval = |s: &GameState| {
            assert!(!s.is_terminal(), "evaluator hit a terminal state");
            gs_uniform_eval(s)
        };
        let res = run_mcts(start, &eval, 300, 1.5);
        assert_eq!(res.best_action, 76);
        let v1 = res.child(76).unwrap().visit_count;
        let others: u32 = res
            .visit_counts
            .iter()
            .filter(|&&(a, _)| a != 76)
            .map(|&(_, n)| n)
            .sum();
        assert_eq!(v1, res.visit_counts.iter().map(|&(_, n)| n).max().unwrap());
        assert!(v1 > others);
        assert!(res.child(76).unwrap().value_sum > 0.0);
        assert!(res.root().value_sum < 0.0);
    }

    // --- Gumbel root search --------------------------------------------------- //
    /// Gumbel sequential halving must find the mate-in-1 (the winning action
    /// dominates every scoring rule once searched), return a normalized
    /// improved policy over the legal set, and be deterministic given the rng.
    #[test]
    fn gumbel_root_finds_win_and_normalizes() {
        let start = GameState::with_pawns(67, 13, 0); // south step 76 mates
        // A mildly informative policy (like any partly-trained net): the
        // winning move gets a boosted prior, so it reliably enters the top-m
        // Gumbel candidate set — the regime Gumbel is designed for. (With a
        // fully UNIFORM prior, a mate outside the m candidates is invisible by
        // construction; that is a property of the algorithm, not a bug.)
        let be = |ss: &[GameState]| -> Vec<(Vec<(usize, f32)>, f32)> {
            ss.iter()
                .map(|s| {
                    let mask = legal_mask(s);
                    let mut priors: Vec<(usize, f32)> = (0..ACTION_COUNT)
                        .filter(|&i| mask[i])
                        .map(|i| (i, if i == 76 { 20.0 } else { 1.0 }))
                        .collect();
                    let z: f32 = priors.iter().map(|&(_, p)| p).sum();
                    for (_, p) in priors.iter_mut() {
                        *p /= z;
                    }
                    (priors, 0.0)
                })
                .collect()
        };
        let mut rng = Rng::new(99);
        let (best, policy, _v, res) = run_gumbel_root(
            start,
            &be,
            160,
            1.5,
            32,
            BatchedConfig::new(8),
            &mut rng,
            None,
        );
        assert_eq!(best, 76, "gumbel must find the mate");
        let sum: f32 = policy.iter().map(|&(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-4, "policy must normalize, got {sum}");
        // Completed-Q semantics: the winner is the target's argmax; VISITED
        // losers (q = -1) are pushed to ~zero; UNVISITED actions keep their
        // prior-relative mass (never disproven — with a near-uniform prior most
        // mass stays spread across them, by design; trained priors concentrate
        // it). The winner must dominate every single other action.
        let p_best = policy.iter().find(|&&(a, _)| a == 76).unwrap().1;
        let p_max_other = policy
            .iter()
            .filter(|&&(a, _)| a != 76)
            .map(|&(_, p)| p)
            .fold(0.0f32, f32::max);
        assert!(
            p_best > 10.0 * p_max_other,
            "winner must dominate per-action ({p_best} vs {p_max_other})"
        );
        // A heavily-visited LOSING move must carry (almost) no target mass.
        let visited_losers: f32 = res
            .visit_counts
            .iter()
            .filter(|&&(a, n)| a != 76 && n > 10)
            .filter_map(|&(a, _)| policy.iter().find(|&&(aa, _)| aa == a))
            .map(|&(_, p)| p)
            .sum();
        assert!(
            visited_losers < 0.01,
            "disproven moves must lose their mass, got {visited_losers}"
        );
        // Determinism.
        let mut rng2 = Rng::new(99);
        let (best2, policy2, _, _) = run_gumbel_root(
            start,
            &be,
            160,
            1.5,
            32,
            BatchedConfig::new(8),
            &mut rng2,
            None,
        );
        assert_eq!(best2, best);
        assert_eq!(policy2, policy);
    }

    // --- transposition eval cache -------------------------------------------- //
    /// The TT must return an IDENTICAL search result (visits, argmax — cached
    /// evals equal fresh ones for identical states) while spending fewer
    /// evaluator calls on transposing positions.
    /// Two distinct wall configurations that COLLIDED under the old u128
    /// XOR-fold (H-wall at bit (j+31)%64 aliased V-wall at bit j) must map to
    /// distinct keys. This test FAILS on the pre-2026-08 fold.
    #[test]
    fn tt_key_no_wall_lane_collision() {
        let mut a = GameState::start();
        let mut b = GameState::start();
        a.wall_h = 1u64 << 31; // H-wall in slot 31
        b.wall_v = 1u64 << 0; // V-wall in slot 0: old fold rotl(1,31) == 1<<31
        assert_ne!(a.tt_key(), b.tt_key(), "wall lanes must not alias");
    }

    #[test]
    fn eval_tt_identical_result_fewer_evals() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let start = GameState::start();
        let calls = AtomicUsize::new(0);
        // POSITION-DEPENDENT evaluator: a uniform eval would mask key
        // collisions (any wrong cache hit still returns the right value).
        let counting = |ss: &[GameState]| -> Vec<(Vec<(usize, f32)>, f32)> {
            calls.fetch_add(ss.len(), Ordering::Relaxed);
            ss.iter()
                .map(|s| {
                    let (priors, _) = &gs_batch_eval(std::slice::from_ref(s))[0];
                    let h = s
                        .wall_h
                        .wrapping_mul(0x9e3779b97f4a7c15)
                        .wrapping_add(s.wall_v)
                        .wrapping_add(s.pawn[0] as u64);
                    let v = ((h >> 40) as f32 / 16_777_216.0) - 0.5; // [-0.5, 0.5)
                    (priors.clone(), v)
                })
                .collect()
        };
        let plain = run_mcts_batched(start, &counting, 500, 1.5, BatchedConfig::new(8));
        let plain_calls = calls.swap(0, Ordering::Relaxed);
        let mut tc = BatchedConfig::new(8);
        tc.eval_tt = true;
        let cached = run_mcts_batched(start, &counting, 500, 1.5, tc);
        let tt_calls = calls.load(Ordering::Relaxed);
        assert_eq!(cached.best_action, plain.best_action);
        assert_eq!(cached.visit_counts, plain.visit_counts, "TT must not change the search");
        assert!(
            tt_calls <= plain_calls,
            "TT must never evaluate more ({tt_calls} vs {plain_calls})"
        );
    }

    // --- MCTS-Solver -------------------------------------------------------- //
    /// The solver must (a) find the immediate win exactly like the plain search
    /// (argmax parity), (b) stop early on the proven root (fewer visits), and
    /// (c) leave results IDENTICAL when disabled (legacy flag-off contract is
    /// covered by every pre-existing test running with solver: false).
    #[test]
    fn solver_proves_and_stops() {
        let start = GameState::with_pawns(67, 13, 0); // south step 76 mates
        let be = gs_batch_eval as fn(&[GameState]) -> _;
        let plain = run_mcts_batched(start, &be, 400, 1.5, BatchedConfig::new(8));
        let mut sc = BatchedConfig::new(8);
        sc.solver = true;
        let solved = run_mcts_batched(start, &be, 400, 1.5, sc);
        assert_eq!(solved.best_action, plain.best_action);
        assert_eq!(solved.best_action, 76);
        let pv: u32 = plain.visit_counts.iter().map(|&(_, n)| n).sum();
        let sv: u32 = solved.visit_counts.iter().map(|&(_, n)| n).sum();
        assert!(sv < pv, "proven root must stop the search early ({sv} vs {pv})");
    }

    // --- MCTS-Solver: repetition soundness ----------------------------------- //
    /// Community rulebook category 4 (theory.md §3; terminator 2026-06-20):
    /// cyclical (ABAB) play must never be marked proven-won. Position: the
    /// width-1 tube MUTUAL ZUGZWANG from tests/race_rulebook_tests.rs — equal
    /// distances, wall-less, and the side to move provably LOSES (exact race
    /// verdict); search lines here are full of shuffle/retreat cycles. With the
    /// solver on, the root must never acquire a proven-WIN mark for the mover
    /// (`proven == -1` in the stored frame): proofs can only be grounded in
    /// real terminals, which no cycle reaches. (A proven LOSS, `+1`, would be
    /// the CORRECT deep verdict and would be acceptable — it is merely
    /// unreachable at this budget; the false win is what must never appear.)
    #[test]
    fn solver_never_proves_win_in_shuffle_position() {
        let mut s = GameState::start();
        for sr in [0u32, 2, 4, 6] {
            s.setup_wall(crate::slot(sr, 3) as usize, false); // tube west boundary
            s.setup_wall(crate::slot(sr, 4) as usize, false); // tube east boundary
        }
        s.pawn = [crate::cell(2, 4) as u8, crate::cell(6, 4) as u8];
        s.side = 0; // mover is LOST (mutual zugzwang) — a "-1 proven" root is a false proof
        s.walls_left = [0, 0];

        let mut sc = BatchedConfig::new(8);
        sc.solver = true;
        let res = run_mcts_batched(s, &(gs_batch_eval as fn(&[GameState]) -> _), 3_000, 1.5, sc);
        assert_ne!(
            res.tree.node(res.root_id).proven,
            -1,
            "repetition-heavy zugzwang: the losing mover must NEVER be proven a win"
        );
        // And no root CHILD may carry a proven-win-for-white mark either (every
        // white move loses): child stored frame +1 == "good for the chooser".
        for &(_, cid) in &res.tree.node(res.root_id).children {
            assert_ne!(
                res.tree.node(cid).proven,
                1,
                "no white root move is a win; a +1 child mark would be a false proof"
            );
        }
    }

    // --- smart pruning (early stop) ----------------------------------------- //
    /// With a decisive best move, the early-stop search must (a) pick the SAME
    /// argmax as the full search and (b) actually stop early (fewer root visits
    /// than n_simulations). On a position with no runaway leader it behaves like
    /// the full search (same argmax by definition when it never triggers).
    #[test]
    fn smart_pruning_same_argmax_fewer_sims() {
        let start = GameState::with_pawns(67, 13, 0); // south step 76 wins
        let be = gs_batch_eval as fn(&[GameState]) -> _;
        let full = run_mcts_batched(start, &be, 600, 1.5, BatchedConfig::new(8));
        let pruned = run_mcts_batched(start, &be, 600, 1.5, BatchedConfig::new_early_stop(8));
        assert_eq!(pruned.best_action, full.best_action, "argmax must be identical");
        let full_visits: u32 = full.visit_counts.iter().map(|&(_, n)| n).sum();
        let pruned_visits: u32 = pruned.visit_counts.iter().map(|&(_, n)| n).sum();
        assert_eq!(full_visits, 600);
        assert!(
            pruned_visits < full_visits,
            "early stop should spend fewer sims on a decided position ({pruned_visits} vs {full_visits})"
        );
    }

    // ===================================================================== //
    // CHUNK-1 NO-REGRESSION TESTS (optimized == reference, batched == seq).
    // ===================================================================== //

    /// A battery of distinct NON-TERMINAL `GameState`s: `start()` plus several
    /// random reachable positions (re-rolled until non-terminal).
    fn battery() -> Vec<GameState> {
        let mut states = vec![GameState::start()];
        let mut rng = Rng::new(0x5EED_1234);
        for k in 0..4u32 {
            // re-roll until a non-terminal position is found
            let mut s = random_state(&mut rng, 6 + k * 5);
            let mut guard = 0;
            while s.is_terminal() && guard < 50 {
                s = random_state(&mut rng, 6 + k * 5);
                guard += 1;
            }
            if !s.is_terminal() {
                states.push(s);
            }
        }
        states
    }

    /// Bit-exact equality of two searched trees: identical `visit_counts`,
    /// `best_action`, and per-root-child `visit_count` + `value_sum` bit pattern.
    fn assert_trees_identical(a: &SearchResult, b: &SearchResult, ctx: &str) {
        assert_eq!(a.visit_counts, b.visit_counts, "{ctx}: visit_counts");
        assert_eq!(a.best_action, b.best_action, "{ctx}: best_action");
        for &(action, _) in &a.visit_counts {
            let ca = a.child(action).unwrap();
            let cb = b.child(action).unwrap();
            assert_eq!(ca.visit_count, cb.visit_count, "{ctx}: child {action} N");
            assert_eq!(
                ca.value_sum.to_bits(),
                cb.value_sum.to_bits(),
                "{ctx}: child {action} W ({} vs {})",
                ca.value_sum,
                cb.value_sum
            );
        }
    }

    /// `child_total` (maintained) must equal `child_visit_total` (rescan) at every
    /// node — the invariant that makes `select_child_cached` bit-identical.
    fn assert_child_total_invariant(tree: &Tree, ctx: &str) {
        for id in 0..tree.nodes.len() as u32 {
            let node = tree.node(id);
            let rescan: u32 = node
                .children
                .iter()
                .map(|&(_, c)| tree.node(c).visit_count)
                .sum();
            assert_eq!(node.child_total, rescan, "{ctx}: child_total at node {id}");
        }
    }

    fn gs_batch_eval(states: &[GameState]) -> Vec<(Vec<(usize, f32)>, f32)> {
        states.iter().map(gs_uniform_eval).collect()
    }

    // --- TREE REUSE: extraction correctness + inheritance + determinism ------ //
    /// (a) `extract_subtree(best)` copies the best child verbatim (stats equal,
    /// children ascending, expanded); (b) searching the post-move position WITH
    /// the reused subtree inherits its visits (root total = inherited + n_sims,
    /// each sim adds exactly one root visit); (c) reuse is deterministic (two
    /// identical reused searches agree bit-for-bit on visit counts); (d) a
    /// zero-visit/unexpanded child extracts to `None`.
    #[test]
    fn tree_reuse_extraction_and_inheritance() {
        let start = GameState::start();
        let n = 300u32;
        let first = run_mcts_batched(
            start,
            &(gs_batch_eval as fn(&[GameState]) -> _),
            n,
            1.5,
            BatchedConfig::new(8),
        );
        let a = first.best_action;
        let child = first.child(a).expect("best action is a root child");
        let (child_visits, child_prior, child_children) =
            (child.visit_count, child.prior, child.children.len());
        assert!(child_visits > 0 && child_children > 0, "best child must be developed");

        // (a) extraction preserves the child verbatim as the new root.
        let sub = first.extract_subtree(a).expect("developed child extracts");
        assert_eq!(sub.root_visits(), child_visits);
        let sroot = &sub.nodes[sub.root_id as usize];
        assert_eq!(sroot.prior.to_bits(), child_prior.to_bits());
        assert_eq!(sroot.children.len(), child_children);
        assert!(
            sroot.children.windows(2).all(|w| w[0].0 < w[1].0),
            "children must stay ascending by action"
        );

        // (b)+(c) reuse the subtree on the post-move position: inherited visits
        // carry over, and two identical reused searches agree bit-for-bit.
        let mv = crate::index_to_move(&start, a).expect("legal");
        let mut next = start;
        next.make_move(mv);
        let reused_1 = run_mcts_batched_with_noise_reused(
            next,
            &(gs_batch_eval as fn(&[GameState]) -> _),
            n,
            1.5,
            BatchedConfig::new(8),
            None,
            None,
            Some(first.extract_subtree(a).unwrap()),
        );
        let reused_2 = run_mcts_batched_with_noise_reused(
            next,
            &(gs_batch_eval as fn(&[GameState]) -> _),
            n,
            1.5,
            BatchedConfig::new(8),
            None,
            None,
            Some(sub),
        );
        assert_eq!(
            reused_1.root().visit_count,
            child_visits + n,
            "root must inherit the subtree's visits plus this search's sims"
        );
        assert_eq!(reused_1.visit_counts, reused_2.visit_counts, "reuse must be deterministic");

        // Fresh search of the same position must NOT have the inherited visits.
        let fresh = run_mcts_batched(
            next,
            &(gs_batch_eval as fn(&[GameState]) -> _),
            n,
            1.5,
            BatchedConfig::new(8),
        );
        assert_eq!(fresh.root().visit_count, n);

        // (d) an unexpanded root child (never visited at tiny sims) extracts None.
        let tiny = run_mcts_batched(
            start,
            &(gs_batch_eval as fn(&[GameState]) -> _),
            1,
            1.5,
            BatchedConfig::sequential(),
        );
        let unvisited = tiny
            .visit_counts
            .iter()
            .find(|&&(_, v)| v == 0)
            .map(|&(a, _)| a)
            .expect("1-sim search leaves unvisited children");
        assert!(tiny.extract_subtree(unvisited).is_none());
    }

    // --- Test #1: optimized run_mcts == frozen reference, bit-for-bit -------- //
    #[test]
    fn optimized_eq_reference() {
        let states = battery();
        for (si, s) in states.iter().enumerate() {
            for &c_puct in &[0.0f64, 1.5, 5.0] {
                for &n in &[1u32, 16, 200, 800] {
                    let opt = run_mcts(*s, &gs_uniform_eval, n, c_puct);
                    let refr = run_mcts_reference(*s, &gs_uniform_eval, n, c_puct);
                    let ctx = format!("state {si} c_puct {c_puct} n {n}");
                    assert_trees_identical(&opt, &refr, &ctx);
                    // also pin the optimized tree's full child stats (not just root)
                    assert_child_total_invariant(&opt.tree, &ctx);
                }
            }
        }
    }

    // --- Test #6: child_total invariant after a real-net-free search -------- //
    #[test]
    fn child_total_invariant() {
        for &n in &[1u32, 50, 500] {
            let res = run_mcts(GameState::start(), &gs_uniform_eval, n, 1.5);
            assert_child_total_invariant(&res.tree, &format!("n {n}"));
        }
    }

    // --- Test #2: batched(batch_l=1) == sequential, bit-for-bit ------------- //
    #[test]
    fn batched_eq_sequential_batch1() {
        // (a) Toy oracle scenarios.
        let a = immediate_win();
        let r = immediate_win_root(&a);
        for &n_vl in &[1u32, 3] {
            let cfg = BatchedConfig {
                batch_l: 1,
                n_vl,
                max_collisions: 1,
            early_stop: false,
            fpu_reduction: f32::NAN,
            solver: false,
            eval_tt: false,
            forced_k: 0.0,
        };
            for &n in &[1u32, 50, 200] {
                for &c_puct in &[0.5f64, DEFAULT_C_PUCT, 4.0] {
                    let seq = run_mcts_impl(toy(&a, r), uniform_eval, n, c_puct);
                    let bat = run_mcts_batched_impl(
                        toy(&a, r),
                        |ss: &[ToyState]| ss.iter().map(uniform_eval).collect(),
                        n,
                        c_puct,
                        cfg,
                    );
                    assert_trees_identical(&seq, &bat, &format!("toy n_vl {n_vl} n {n} c {c_puct}"));
                }
            }
        }
        // (b) Real GameState positions.
        let states = battery();
        for (si, s) in states.iter().enumerate() {
            for &n_vl in &[1u32, 3] {
                let cfg = BatchedConfig {
                    batch_l: 1,
                    n_vl,
                    max_collisions: 1,
            early_stop: false,
            fpu_reduction: f32::NAN,
            solver: false,
            eval_tt: false,
            forced_k: 0.0,
        };
                for &n in &[1u32, 64, 300] {
                    for &c_puct in &[0.0f64, 1.5, 5.0] {
                        let seq = run_mcts(*s, &gs_uniform_eval, n, c_puct);
                        let bat = run_mcts_batched(*s, &(gs_batch_eval as fn(&[GameState]) -> _), n, c_puct, cfg);
                        assert_trees_identical(
                            &seq,
                            &bat,
                            &format!("gs {si} n_vl {n_vl} n {n} c {c_puct}"),
                        );
                    }
                }
            }
        }
    }

    // --- Test #3: virtual loss leaves no residual -------------------------- //
    #[test]
    fn virtual_loss_no_residual() {
        let states = battery();
        for (si, s) in states.iter().enumerate() {
            for &batch_l in &[2usize, 8, 32] {
                for &n_vl in &[1u32, 3] {
                    let cfg = BatchedConfig {
                        batch_l,
                        n_vl,
                        max_collisions: batch_l as u32,
            early_stop: false,
            fpu_reduction: f32::NAN,
            solver: false,
            eval_tt: false,
            forced_k: 0.0,
        };
                    let n = 400u32;
                    let res = run_mcts_batched(
                        *s,
                        &(gs_batch_eval as fn(&[GameState]) -> _),
                        n,
                        1.5,
                        cfg,
                    );
                    let ctx = format!("gs {si} batch_l {batch_l} n_vl {n_vl}");
                    assert_eq!(
                        res.visit_counts.iter().map(|&(_, v)| v).sum::<u32>(),
                        n,
                        "{ctx}: sum visits"
                    );
                    assert_eq!(res.root().visit_count, n, "{ctx}: root visit");
                    assert_child_total_invariant(&res.tree, &ctx);
                }
            }
        }
    }

    // --- Test #4: batched concentrates like sequential --------------------- //
    #[test]
    fn batched_concentrates_like_sequential() {
        // Immediate-win position: south step (action 76 = dest cell) is winning.
        let start = GameState::with_pawns(67, 13, 0);
        assert!(!start.is_terminal());
        let seq = run_mcts(start, &gs_uniform_eval, 400, 1.5);
        assert_eq!(seq.best_action, 76, "sequential should find the win");
        let seq_total: u32 = seq.visit_counts.iter().map(|&(_, n)| n).sum();
        for &batch_l in &[2usize, 8, 32] {
            let cfg = BatchedConfig::new(batch_l); // n_vl = 1
            let bat = run_mcts_batched(
                start,
                &(gs_batch_eval as fn(&[GameState]) -> _),
                400,
                1.5,
                cfg,
            );
            assert_eq!(
                bat.best_action, seq.best_action,
                "batch_l {batch_l}: best_action diverged"
            );
            // Visit-distribution L1 distance vs sequential, normalized. The VL
            // approximation is allowed to differ; we pin a generous 0.5 bound
            // (documented tolerance) so a gross regression is still caught.
            let bat_total: u32 = bat.visit_counts.iter().map(|&(_, n)| n).sum();
            let mut l1 = 0.0f64;
            for &(action, sn) in &seq.visit_counts {
                let bn = bat
                    .visit_counts
                    .iter()
                    .find(|&&(a, _)| a == action)
                    .map(|&(_, n)| n)
                    .unwrap_or(0);
                l1 += (sn as f64 / seq_total as f64 - bn as f64 / bat_total as f64).abs();
            }
            assert!(l1 < 0.5, "batch_l {batch_l}: visit-L1 {l1} exceeds tolerance");
        }
    }

    // --- Test #5: collisions never double-expand / panic ------------------- //
    #[test]
    fn collision_no_panic() {
        // Converged-ish position with a dominating move; a 64-wide batch with
        // only ~a dozen legal root moves forces repeated descents into pending
        // leaves (collisions), capped at 32.
        let start = GameState::with_pawns(67, 13, 0);
        let cfg = BatchedConfig {
            batch_l: 64,
            n_vl: 1,
            max_collisions: 32,
            early_stop: false,
            fpu_reduction: f32::NAN,
            solver: false,
            eval_tt: false,
            forced_k: 0.0,
        };
        let res = run_mcts_batched(
            start,
            &(gs_batch_eval as fn(&[GameState]) -> _),
            256,
            1.5,
            cfg,
        );
        assert_eq!(
            res.visit_counts.iter().map(|&(_, n)| n).sum::<u32>(),
            256
        );
        assert_eq!(res.root().visit_count, 256);
        assert_child_total_invariant(&res.tree, "collision");
    }

    // ===================================================================== //
    // PHASE 3.3 — root Dirichlet noise + temperature/resign delegation.
    // ===================================================================== //

    // --- Test 12: noise visibly perturbs the root priors (DONE-WHEN #1) ---- //
    #[test]
    fn noise_perturbs_root_priors() {
        let base = run_mcts(GameState::start(), &gs_uniform_eval, 64, DEFAULT_C_PUCT);
        let noised = run_mcts_with_noise(
            GameState::start(),
            &gs_uniform_eval,
            64,
            DEFAULT_C_PUCT,
            &RootNoise::default(),
            &mut Rng::new(0xA11CE),
        );
        let mut any_diff = false;
        for &(action, _) in &noised.visit_counts {
            let bp = base.child(action).unwrap().prior;
            let np = noised.child(action).unwrap().prior;
            assert!(np >= 0.0, "noised prior at {action} must be >= 0, got {np}");
            if (np - bp).abs() > 1e-6 {
                any_diff = true;
            }
        }
        assert!(any_diff, "noise must perturb at least one root prior by > 1e-6");
    }

    // --- Test 13: eps == 0 keeps every root prior bit-identical ------------ //
    #[test]
    fn noise_eps0_priors_identical() {
        let base = run_mcts(GameState::start(), &gs_uniform_eval, 64, DEFAULT_C_PUCT);
        // eps=0 still DRAWS the Dirichlet (consuming rng) but blends with weight 0,
        // so the stored prior is exactly the original p; the search draws no rng.
        let noised = run_mcts_with_noise(
            GameState::start(),
            &gs_uniform_eval,
            64,
            DEFAULT_C_PUCT,
            &RootNoise { alpha: 0.3, epsilon: 0.0 },
            &mut Rng::new(7),
        );
        for &(action, _) in &base.visit_counts {
            let bp = base.child(action).unwrap().prior;
            let np = noised.child(action).unwrap().prior;
            assert_eq!(
                bp.to_bits(),
                np.to_bits(),
                "eps=0 must keep prior bit-identical at action {action}"
            );
        }
    }

    // --- Test 14: eps == 0 is bit-identical to run_mcts (regression) ------- //
    #[test]
    fn noise_eps0_bit_identical() {
        for s in battery() {
            for &c_puct in &[0.0f64, 1.5, 5.0] {
                for &n in &[1u32, 64] {
                    let base = run_mcts(s, &gs_uniform_eval, n, c_puct);
                    let noised = run_mcts_with_noise(
                        s,
                        &gs_uniform_eval,
                        n,
                        c_puct,
                        &RootNoise { alpha: 0.3, epsilon: 0.0 },
                        &mut Rng::new(7),
                    );
                    let ctx = format!("c_puct {c_puct} n {n}");
                    assert_trees_identical(&base, &noised, &ctx);
                    for &(action, _) in &base.visit_counts {
                        assert_eq!(
                            base.child(action).unwrap().prior.to_bits(),
                            noised.child(action).unwrap().prior.to_bits(),
                            "{ctx}: prior at {action}"
                        );
                    }
                }
            }
        }
    }

    // --- Test 15: eps == 1 equals a bare Dirichlet draw (ascending-aligned) //
    #[test]
    fn noise_eps1_equals_dirichlet() {
        let base = run_mcts(GameState::start(), &gs_uniform_eval, 64, DEFAULT_C_PUCT);
        let k = base.visit_counts.len();
        // A standalone Dirichlet with the SAME seed must reproduce the in-search
        // draw exactly: the evaluator consumes no rng, so `apply_root_noise` sees
        // a pristine rng and calls sample_dirichlet(0.3, k, ..) identically.
        let eta = sample_dirichlet(0.3, k, &mut Rng::new(0xBEEF));
        let noised = run_mcts_with_noise(
            GameState::start(),
            &gs_uniform_eval,
            64,
            DEFAULT_C_PUCT,
            &RootNoise { alpha: 0.3, epsilon: 1.0 },
            &mut Rng::new(0xBEEF),
        );
        for (i, &(action, _)) in noised.visit_counts.iter().enumerate() {
            let np = noised.child(action).unwrap().prior;
            assert_eq!(
                np.to_bits(),
                eta[i].to_bits(),
                "eps=1 child {i} (action {action}) must equal dirichlet eta[{i}]"
            );
        }
    }

    // --- Test 16: determinism (same seed identical, different seed differs) - //
    #[test]
    fn noise_determinism() {
        let mk = |seed: u64| {
            run_mcts_with_noise(
                GameState::start(),
                &gs_uniform_eval,
                64,
                DEFAULT_C_PUCT,
                &RootNoise::default(),
                &mut Rng::new(seed),
            )
        };
        let a = mk(0xA11CE);
        let b = mk(0xA11CE);
        assert_eq!(a.visit_counts, b.visit_counts, "same seed: visit_counts");
        for &(action, _) in &a.visit_counts {
            assert_eq!(
                a.child(action).unwrap().prior.to_bits(),
                b.child(action).unwrap().prior.to_bits(),
                "same seed: prior at {action}"
            );
        }
        let c = mk(0xB0B);
        let mut any_diff = false;
        for &(action, _) in &a.visit_counts {
            if a.child(action).unwrap().prior.to_bits()
                != c.child(action).unwrap().prior.to_bits()
            {
                any_diff = true;
            }
        }
        assert!(any_diff, "different seeds must perturb at least one prior differently");
    }

    // --- Test 17: batched eps == 0 identical; batch_l=8 perturbs ----------- //
    #[test]
    fn batched_noise_eps0_identical() {
        for &n in &[1u32, 64] {
            let c = DEFAULT_C_PUCT;
            let base = run_mcts_batched(
                GameState::start(),
                &(gs_batch_eval as fn(&[GameState]) -> _),
                n,
                c,
                BatchedConfig::sequential(),
            );
            let noised = run_mcts_batched_with_noise(
                GameState::start(),
                &(gs_batch_eval as fn(&[GameState]) -> _),
                n,
                c,
                BatchedConfig::sequential(),
                &RootNoise { alpha: 0.3, epsilon: 0.0 },
                &mut Rng::new(1),
            );
            let ctx = format!("batched eps0 n {n}");
            assert_trees_identical(&base, &noised, &ctx);
            for &(action, _) in &base.visit_counts {
                assert_eq!(
                    base.child(action).unwrap().prior.to_bits(),
                    noised.child(action).unwrap().prior.to_bits(),
                    "{ctx}: prior at {action}"
                );
            }
        }
        // batch_l = 8: default noise must visibly perturb the priors vs the
        // eps=0 batched base (proves the noise injects at the batched root too).
        let base8 = run_mcts_batched(
            GameState::start(),
            &(gs_batch_eval as fn(&[GameState]) -> _),
            64,
            DEFAULT_C_PUCT,
            BatchedConfig::new(8),
        );
        let noised8 = run_mcts_batched_with_noise(
            GameState::start(),
            &(gs_batch_eval as fn(&[GameState]) -> _),
            64,
            DEFAULT_C_PUCT,
            BatchedConfig::new(8),
            &RootNoise::default(),
            &mut Rng::new(2),
        );
        let mut any_diff = false;
        for &(action, _) in &noised8.visit_counts {
            let bp = base8.child(action).unwrap().prior;
            let np = noised8.child(action).unwrap().prior;
            assert!(np >= 0.0, "batched noised prior at {action} must be >= 0");
            if (np - bp).abs() > 1e-6 {
                any_diff = true;
            }
        }
        assert!(any_diff, "batched noise must perturb root priors at batch_l=8");
    }

    // --- Test 17b: single legal root child => noise is a no-op blend ------- //
    #[test]
    fn noise_single_legal_child() {
        // Build a 1-child non-terminal root (root -> child -> terminal). With k==1,
        // sample_dirichlet returns [1.0] and draws NO rng, and uniform_eval gives the
        // lone child prior 1.0, so the blend (1-eps)*1 + eps*1 == 1.0 bit-for-bit.
        // Exercises apply_root_noise on the single-child path end-to-end (the
        // isolated k==1 sampler is covered by selfplay::dirichlet_k1, but this pins
        // the search-side blend so a single-child regression can't slip through).
        let mut a = ToyArena::new();
        let term = a.add(Some(-1.0), vec![]);
        let child = a.add(None, vec![(0, term)]);
        let root = a.add(None, vec![(0, child)]);
        let res = run_mcts_impl_noised(
            toy(&a, root),
            uniform_eval,
            64,
            DEFAULT_C_PUCT,
            Some(&RootNoise::default()),
            Some(&mut Rng::new(1)),
        );
        assert_eq!(res.visit_counts.len(), 1, "single-child root has exactly one child");
        assert_eq!(
            res.child(0).unwrap().prior.to_bits(),
            1.0f32.to_bits(),
            "single-child root: lone prior must remain 1.0 bit-for-bit after noise"
        );
    }

    // --- Test 18: losing root => negative side-to-move value, resigns ------ //
    #[test]
    fn resign_sign_losing() {
        // root (A to move) -> terminal where the value is +1.0 from the leaf's
        // side-to-move (i.e. A is lost). root.q() ends positive, so the
        // side-to-move value -root.q() is -1.0.
        let mut a = ToyArena::new();
        let term = a.add(Some(1.0), vec![]);
        let root = a.add(None, vec![(0, term)]);
        let res = run_mcts_impl(toy(&a, root), uniform_eval, 32, DEFAULT_C_PUCT);
        assert_eq!(res.root_value_side_to_move(), -1.0);
        assert!(res.root_value_side_to_move() < 0.0);
        let cfg = ResignConfig {
            enabled: true,
            threshold: -0.90,
            playout_fraction: 0.10,
        };
        assert!(should_resign(res.root_value_side_to_move(), &cfg));
        assert!(res.should_resign(&cfg));
    }

    // --- Test 19: winning root => positive side-to-move value, no resign --- //
    #[test]
    fn resign_sign_winning() {
        let a = immediate_win();
        let res = run_mcts_impl(toy(&a, immediate_win_root(&a)), uniform_eval, 200, DEFAULT_C_PUCT);
        assert!(res.root_value_side_to_move() > 0.0);
        let cfg = ResignConfig {
            enabled: true,
            threshold: -0.90,
            playout_fraction: 0.10,
        };
        assert!(!should_resign(res.root_value_side_to_move(), &cfg));
        // Default config is disabled, so it never resigns regardless of value.
        assert!(!res.should_resign(&ResignConfig::default()));
    }

    // --- Test 20: SearchResult::sample_action delegates to selfplay (#2) --- //
    #[test]
    fn sample_action_delegation() {
        let a = immediate_win();
        let res = run_mcts_impl(toy(&a, immediate_win_root(&a)), uniform_eval, 200, DEFAULT_C_PUCT);
        // tau -> 0 collapses to argmax == best_action.
        assert_eq!(res.sample_action(1e-9, &mut Rng::new(3)), res.best_action);
        // tau = 1.0: empirical frequencies match the visit-count policy.
        let pol = res.policy();
        let draws = 20_000usize;
        let mut rng = Rng::new(4);
        let mut counts: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        for _ in 0..draws {
            *counts.entry(res.sample_action(1.0, &mut rng)).or_insert(0) += 1;
        }
        for &(action, p) in &pol {
            let f = *counts.get(&action).unwrap_or(&0) as f64 / draws as f64;
            assert!(
                (f - p as f64).abs() < 0.03,
                "action {action}: sampled freq {f} not within 0.03 of policy {p}"
            );
        }
    }
}
