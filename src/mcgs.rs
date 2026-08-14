//! Monte-Carlo GRAPH Search (MCGS) — sequential v1, opt-in, std-only.
//!
//! Same evaluator contract and PUCT selection as [`crate::mcts::run_mcts`], but
//! the search runs over a DIRECTED GRAPH of unique positions instead of a tree:
//! positions reached by different move orders (wall commuting, pawn-step
//! transpositions) SHARE one node — one NN evaluation, one statistics pool —
//! instead of being re-evaluated and re-searched once per path. This is the
//! AlphaZero-MCGS of Czech, Korus & Kersting 2021 ("Monte-Carlo Graph Search
//! for AlphaZero"), sequential form (no virtual loss, no batching).
//!
//! Callers OPT IN by calling [`run_mcgs`]; nothing here touches or is touched
//! by the existing `run_mcts` / `run_mcts_batched` paths, and no env var gates
//! anything.
//!
//! ## Mirrored `run_mcts` conventions (so an A/B isolates GRAPH vs TREE)
//! * PUCT: `Q + c_puct * P * sqrt(total + EPS) / (1 + n)` with the SAME
//!   [`EPS`]-inside-the-sqrt and `total = Σ edge n` (the incremental
//!   `child_total` analogue), computed in f64.
//! * Unvisited edge `Q = 0.0` — the AlphaZero convention `run_mcts` uses (its
//!   `select_child_cached` runs with `fpu = NaN`, i.e. the legacy Q=0 path in
//!   `puct_score`), NOT an FPU reduction.
//! * Selection tie-break: STRICT `>`, exact score tie goes to the LOWEST
//!   action index; edges kept ascending by action.
//! * Root: pre-expanded with one evaluator call whose VALUE is discarded, then
//!   `n_simulations` descents; `sum(root edge n) == n_simulations` (the
//!   `run_n_simulations_clean` invariant).
//! * Terminals: never evaluated, never expanded; `terminal_value() == -1.0`
//!   in the terminal side-to-move (loser) frame.
//! * `best_action`: argmax over root edge visits, strict `>` on an ascending
//!   scan (lowest index on a tie) — `run_mcts_impl`'s inline assembly.
//!
//! ## Frames (the load-bearing subtlety)
//! A tree node stores its value in its single PARENT's frame. A graph node has
//! MANY parents, so that convention is unusable. Instead:
//! * a NODE stores its running value mean in ITS OWN side-to-move frame;
//! * an EDGE stores its q in the frame of the node's chooser (== the frame a
//!   tree child's `value_sum` lives in), so selection still just maximizes
//!   stored edge values with no sign flips — exactly like the tree.
//!
//! ## Backup (Czech et al. Q-correction)
//! After a descent reaches its leaf (new node, terminal, or cycle stop), the
//! path is walked BACKWARD. At each level the child node absorbs the incoming
//! value (own frame), and the value passed to the parent edge/level is NOT the
//! raw leaf value but the CHILD NODE'S CURRENT MEAN (W/N including the update
//! just made), negamax-flipped. A naive raw-value backup would double-count a
//! shared subtree once per parent; propagating the child's mean instead makes
//! each parent's stats a function of the child's CONSOLIDATED estimate, which
//! is the whole point of merging.
//!
//! ## Cycle guard
//! Quoridor pawn oscillation (walls exhausted) makes the position graph
//! cyclic. During one descent we keep the path's NodeIds; selection that would
//! step into a node already ON THE PATH does not descend — the visit is scored
//! `0.0` (a draw-ish stop: an oscillation proves nothing for either side) and
//! backed up from there. This guarantees termination (a descent only walks
//! distinct existing nodes, and creating a node ends it) and can never
//! manufacture a false win/loss.

use std::collections::HashMap;

use crate::mcts::{Evaluator, SearchState, EPS};
use crate::zobrist::{zobrist_delta, zobrist_key, ZobristBuildHasher};
use crate::{index_to_move, GameState};

/// The graph's node table: 64-bit Zobrist key -> node id, hashed with the
/// identity hasher (the key is already well mixed — see [`crate::zobrist`]).
/// Every hit is VERIFIED against the node's stored full `tt_key`, so a 64-bit
/// collision is detected and refused rather than silently merging two
/// positions.
type NodeTable = HashMap<u64, u32, ZobristBuildHasher>;

/// One outgoing edge of a graph node. Stats live ON THE EDGE (a shared child
/// node cannot carry per-parent stats the way a tree child does).
struct Edge {
    /// Canonical action index (this node's frame).
    action: usize,
    /// P — prior from the evaluator (not normalized; PUCT is scale-invariant).
    prior: f32,
    /// n(s,a) — descents that traversed this edge.
    n: u32,
    /// Σ of the Q-corrected child values backed up through this edge, in the
    /// frame of THIS node's chooser. `q = q_sum / n` (0.0 unvisited).
    q_sum: f64,
    /// Resolved child NodeId, or `None` until the edge is first traversed
    /// (children materialize lazily, like tree leaves — but via the node
    /// table, so a transposition resolves to the EXISTING node).
    ///
    /// EDGE MEMOIZATION (item G.2): once set, the descent never advances the
    /// state, rehashes, or probes the node table for this edge again — exactly
    /// ONE `HashMap` probe per edge lifetime, pinned by
    /// `hashmap_probes_equal_edges_resolved`.
    child: Option<u32>,
    /// KataGo FORCED PLAYOUTS taken through this edge **in the current
    /// search** (root edges only; zeroed at every search entry — see
    /// [`run_mcgs_batched_full`]). Counted EXACTLY, never re-derived from a
    /// formula: [`McgsResult::policy_pruned`] subtracts this integer, which is
    /// the corrected semantics of data_audit finding 8 (the tree's
    /// `sqrt(k*P*N)` re-derivation over an inflated `N` is what blew the
    /// policy-target support from 36 to 101 actions).
    forced: u32,
}

/// A graph node: one unique position (exact `tt_key` identity).
struct McgsNode {
    /// The position (`GameState` is `Copy` — cheap to keep, and it lets the
    /// descent advance without replaying the path).
    state: GameState,
    /// This position's 64-bit Zobrist key — advanced INCREMENTALLY from the
    /// parent's key on first edge traversal (item G.3).
    zkey: u64,
    /// The full 3-lane `tt_key`. Stored purely to VERIFY every table hit: a
    /// 64-bit collision must be detected, never silently merged.
    fullkey: (u64, u64, u64),
    /// Outgoing edges, ascending by action. Empty iff `terminal` (a terminal
    /// is never expanded — mirrors the tree).
    edges: Vec<Edge>,
    /// N — descents that visited this node (through ANY parent).
    n: u32,
    /// W — Σ of backed-up values in THIS node's own side-to-move frame; the
    /// node's value estimate is the running mean `w / n`.
    w: f64,
    /// Σ edges.n — the PUCT sqrt numerator, maintained incrementally (the
    /// `Node::child_total` analogue; avoids an O(deg) rescan per selection).
    edge_total: u32,
    /// True for end-of-game positions; doubles as the "expanded" flag
    /// (every non-terminal node is expanded eagerly at creation).
    terminal: bool,
}

/// What ended a descent — drives the backup's bottom step.
enum Leaf {
    /// Reached a value-bearing leaf (freshly created node's eval value, or a
    /// terminal's exact value), in the frame of the DEEPEST PATH NODE's side
    /// to move.
    Value(f64),
    /// Selection pointed at a node already on the current path: the refused
    /// edge is scored 0.0 for this visit and backup starts one level up.
    CycleStop,
}

/// The outcome of one [`run_mcgs`] call — argmax-compatible with
/// [`crate::mcts::SearchResult`] plus the graph's dedup counters.
#[derive(Clone, Debug)]
pub struct McgsResult {
    /// Most-visited root action; ties break to the LOWEST index (strict `>`
    /// over the ascending scan — `run_mcts`'s convention). `usize::MAX` never
    /// escapes: the root always has at least one edge and `n_simulations >= 1`.
    pub best_action: usize,
    /// `(action, n)` for EVERY root edge (every legal root move, zero-visit
    /// ones included), ascending by action.
    pub visit_counts: Vec<(usize, u32)>,
    /// Root value mean in the ROOT's OWN side-to-move frame. NOTE the frame:
    /// this is the analogue of the tree's `root_value_side_to_move()` (the
    /// tree's raw `root().q()` is opponent-framed; MCGS nodes are self-framed,
    /// so no negation is needed here).
    pub root_q: f64,
    /// Edge resolutions that had to CREATE a node (root not counted). The
    /// arena holds `nodes_created + 1` nodes at the end.
    pub nodes_created: u32,
    /// Edge resolutions that hit an EXISTING node — transposition merges a
    /// tree cannot have. `> 0` means real work was deduplicated.
    pub nodes_merged: u32,
    /// Evaluator calls: 1 (root) + 1 per non-terminal node created. Always
    /// `<= n_simulations + 1`; strictly fewer once terminals are revisited or
    /// cycles are cut — and each MERGED reach of a position costs zero evals
    /// where a tree would have paid one.
    pub evals: u32,
    /// Node-table lookups performed by this search (item G.2 instrumentation).
    /// Thanks to [`Edge::child`] memoization this is exactly
    /// `1 (root) + edges resolved for the first time`, NOT one per descent
    /// step — pinned by `hashmap_probes_equal_edges_resolved`.
    pub hashmap_probes: u32,
    /// 64-bit Zobrist collisions DETECTED (table hit whose stored full
    /// `tt_key` disagreed). Such a resolve refuses to merge and creates a
    /// separate (untabled) node instead, so the search stays correct. Must be
    /// 0 in practice; a nonzero value is a signal, not a crash.
    pub zobrist_collisions: u32,
    /// Root edge visits that were ALREADY on the graph when this call started
    /// (`0` for a fresh graph / fresh root), ascending by action and aligned
    /// with [`Self::visit_counts`]. data_audit finding 7: the honest policy
    /// denominator is `n - entry`, not `n`.
    pub entry_visits: Vec<u32>,
    /// `Σ entry_visits` — inherited root backups, the amount by which a naive
    /// `Σ visit_counts` denominator would be inflated.
    pub inherited_visits: u32,
    /// KataGo forced playouts spent on each root edge **in this call**,
    /// aligned with [`Self::visit_counts`]. All zero unless
    /// `McgsBatchedConfig::forced_k > 0`.
    pub forced_counts: Vec<u32>,
    /// Root edge priors AS THE SEARCH SAW THEM (post-Dirichlet-noise),
    /// aligned with [`Self::visit_counts`]. Exposed so a caller can audit or
    /// replay the forced-playout quota without reaching into the graph.
    pub root_priors: Vec<f32>,
}

impl McgsResult {
    /// Root backups this call actually performed — the honest policy
    /// denominator (data_audit finding 7, item F semantics).
    #[inline]
    pub fn new_visits(&self) -> u32 {
        self.visit_counts.iter().map(|&(_, n)| n).sum::<u32>() - self.inherited_visits
    }

    /// Per-root-edge visits attributable to THIS search: `n - entry`.
    #[inline]
    fn new_counts(&self) -> Vec<u32> {
        self.visit_counts
            .iter()
            .zip(&self.entry_visits)
            .map(|(&(_, n), &e)| n.saturating_sub(e))
            .collect()
    }

    /// The tau=1 policy target, normalized over **this search's** root backups
    /// only.
    ///
    /// This is item F's fix (2a) written into the graph from day one: with a
    /// reused graph a root edge's `n` carries visits from every earlier ply
    /// that passed through the same position, so `n / Σn` is normalized over an
    /// inflated denominator (measured 1.72x median / 3.02x on deep searches in
    /// the tree — and the graph is MORE exposed, since a node is reachable from
    /// many plies, not just the previous one). On a fresh root every
    /// `entry_visits` is 0, so this is bit-identical to the naive form.
    ///
    /// GUARD: a denominator of 0 (never-run / fully-inherited result) returns
    /// empty rather than fabricating a distribution.
    pub fn policy(&self) -> Vec<(usize, f32)> {
        let new = self.new_counts();
        let total: u32 = new.iter().sum();
        if total == 0 {
            return Vec::new();
        }
        self.visit_counts
            .iter()
            .zip(&new)
            .map(|(&(a, _), &n)| (a, n as f32 / total as f32))
            .collect()
    }

    /// [`Self::policy`] with KataGo POLICY-TARGET PRUNING, using the EXACT
    /// forced-playout counts.
    ///
    /// The tree re-derives the quota as `sqrt(k * P * N)` and keeps any child
    /// with `visits - quota > 0.0`. Two defects (data_audit finding 8) are
    /// fixed here:
    /// 1. `N` was the inflated accumulated total — here the subtrahend is not
    ///    derived from `N` at all, it is the counter incremented every time the
    ///    forced branch actually fired;
    /// 2. an integer visit count minus a REAL quota leaves survivors at
    ///    `kept ∈ (0,1)` — 81 actions/row holding 0.8% of the mass. Here
    ///    `kept` is an integer and anything below 1 is dropped.
    ///
    /// The most-visited child is never reduced. With `forced_k <= 0` this is
    /// exactly [`Self::policy`]; if pruning would empty the target it falls
    /// back to [`Self::policy`].
    pub fn policy_pruned(&self, forced_k: f32) -> Vec<(usize, f32)> {
        if forced_k <= 0.0 {
            return self.policy();
        }
        let new = self.new_counts();
        if new.iter().sum::<u32>() == 0 {
            return Vec::new();
        }
        // Argmax over this search's own visits; ties to the lowest action
        // (the house convention everywhere else in both searches).
        let mut best_i = 0usize;
        for i in 1..new.len() {
            if new[i] > new[best_i] {
                best_i = i;
            }
        }
        let mut pruned: Vec<(usize, u32)> = Vec::with_capacity(new.len());
        for (i, &(a, _)) in self.visit_counts.iter().enumerate() {
            if i == best_i {
                pruned.push((a, new[i]));
                continue;
            }
            let forced = self.forced_counts.get(i).copied().unwrap_or(0);
            let kept = new[i].saturating_sub(forced);
            // INTEGER floor: `kept == 0` drops out. There is no fractional
            // survivor regime here by construction.
            if kept >= 1 {
                pruned.push((a, kept));
            }
        }
        let sum: u32 = pruned.iter().map(|&(_, w)| w).sum();
        if sum == 0 {
            return self.policy();
        }
        pruned
            .into_iter()
            .map(|(a, w)| (a, w as f32 / sum as f32))
            .collect()
    }

    /// Sample a root action from the visit counts at temperature `tau` — the
    /// graph mirror of [`crate::mcts::SearchResult::sample_action`].
    ///
    /// Deliberately uses the ACCUMULATED counts, exactly like the tree under
    /// `tree_reuse`: inherited visits are extra search effort spent on the same
    /// position, so they make the move CHOICE better informed. Item F's
    /// new-visits denominator applies to the policy TARGET
    /// ([`Self::policy`] / [`Self::policy_pruned`]), which is a label, not a
    /// decision — conflating the two is what made the tree's `policy()` wrong
    /// in the first place.
    pub fn sample_action(&self, tau: f64, rng: &mut crate::Rng) -> usize {
        crate::selfplay::sample_action_by_temperature(&self.visit_counts, tau, rng)
    }

    /// True iff the side to move at the root should resign under `cfg`.
    /// [`Self::root_q`] is already self-framed, so no negation.
    pub fn should_resign(&self, cfg: &crate::selfplay::ResignConfig) -> bool {
        crate::selfplay::should_resign(self.root_q, cfg)
    }
}

/// Advance `parent` by `action`, carrying the Zobrist key INCREMENTALLY
/// (item G.3): the child's key is the parent's key XOR a 2–3 term delta, so a
/// descent step never rehashes the board.
///
/// Mirrors [`SearchState::advance`] exactly (decode against the PRE-move frame,
/// then `make_move`), and `debug_assert`s the incremental key against the
/// from-scratch one so a drift can never reach a release build unnoticed.
#[inline]
fn advance_z(parent: &GameState, parent_z: u64, action: usize) -> (GameState, u64) {
    let mv = index_to_move(parent, action).expect("legal action reconstructs to a Move");
    debug_assert!(
        {
            let mut buf = crate::MoveBuf::new();
            crate::generate_all_moves(parent, &mut buf);
            buf.as_slice().contains(&mv)
        },
        "reconstructed move must be engine-legal"
    );
    let z = parent_z ^ zobrist_delta(parent, mv);
    let mut s = *parent;
    s.make_move(mv);
    debug_assert_eq!(z, zobrist_key(&s), "incremental zobrist drifted in advance_z");
    (s, z)
}

/// Argmax-by-PUCT over `node`'s edges. Mirrors `Tree::select_child_cached`
/// exactly: `sqrt(edge_total + EPS)`, unvisited `Q = 0.0`, strict-`>` with
/// lowest-action tie-break. Returns the edge INDEX (not the action).
fn select_edge(node: &McgsNode, c_puct: f64) -> usize {
    debug_assert!(!node.edges.is_empty(), "select_edge on a terminal node");
    let sqrt_total = (node.edge_total as f64 + EPS).sqrt();
    let mut best_i = usize::MAX;
    let mut best_action = usize::MAX;
    let mut best_score = f64::NEG_INFINITY;
    for (i, e) in node.edges.iter().enumerate() {
        // Same math as `puct_score` (q = 0 at n == 0), f64 throughout.
        let q = if e.n == 0 { 0.0 } else { e.q_sum / e.n as f64 };
        let s = q + c_puct * e.prior as f64 * sqrt_total / (1.0 + e.n as f64);
        if s > best_score || (s == best_score && e.action < best_action) {
            best_score = s;
            best_action = e.action;
            best_i = i;
        }
    }
    best_i
}

/// Build a node's edge list from evaluator priors: sorted ascending by action
/// (deterministic order, same as `Tree::expand`), stats zeroed, children
/// unresolved. The strict-increase check mirrors `expand_into`'s
/// duplicate-prior guard.
fn edges_from_priors(mut priors: Vec<(usize, f32)>) -> Vec<Edge> {
    priors.sort_unstable_by_key(|&(a, _)| a);
    debug_assert!(
        priors.windows(2).all(|w| w[0].0 < w[1].0),
        "duplicate prior action index violates the evaluator contract"
    );
    priors
        .into_iter()
        .map(|(action, prior)| Edge {
            action,
            prior,
            n: 0,
            q_sum: 0.0,
            child: None,
            forced: 0,
        })
        .collect()
}

/// Run `n_simulations` sequential MCGS simulations from `root` using
/// `evaluator`. Pass [`crate::mcts::DEFAULT_C_PUCT`] for `c_puct` unless
/// experimenting. Panics (mirroring `run_mcts`) if `n_simulations < 1`, if
/// `root` is terminal, or if the evaluator returns empty priors for a
/// non-terminal state.
///
/// Invariants (pinned by the tests below):
/// * `sum(visit_counts) == n_simulations` and root `N == n_simulations`;
/// * every descent terminates (cycle guard), even on hands-empty boards;
/// * `evals <= n_simulations + 1`.
pub fn run_mcgs<E: Evaluator>(
    root: GameState,
    evaluator: &E,
    n_simulations: u32,
    c_puct: f64,
) -> McgsResult {
    run_mcgs_mix(root, evaluator, n_simulations, c_puct, 0.0)
}

/// [`run_mcgs`] with a BLENDED backup: the value a level passes upward is
/// `leaf_mix * v_raw + (1 - leaf_mix) * child_mean`, where `v_raw` is the
/// bottom value negamax-flipped along the path (classic tree backup) and
/// `child_mean` is the child node's post-update running mean (Q-correction).
/// `leaf_mix = 0.0` = pure Q-correction (the v1 A/B loser at 512 sims —
/// value information propagates a running-mean step per visit, too slowly);
/// `1.0` = pure leaf backup over the shared graph (per-edge stats stay
/// self-consistent; the graph still merges transpositions for eval reuse and
/// shared PUCT priors/N). Czech et al. 2021 likewise interpolate.
pub fn run_mcgs_mix<E: Evaluator>(
    root: GameState,
    evaluator: &E,
    n_simulations: u32,
    c_puct: f64,
    leaf_mix: f64,
) -> McgsResult {
    // --- Guards (mirror run_mcts) ----------------------------------------- //
    assert!(
        n_simulations >= 1,
        "n_simulations must be >= 1, got {n_simulations}"
    );
    assert!(!root.is_terminal(), "cannot search from a terminal state");
    assert!((0.0..=1.0).contains(&leaf_mix), "leaf_mix must be in [0,1]");

    let mut nodes: Vec<McgsNode> = Vec::new();
    let mut table: NodeTable = NodeTable::default();
    let mut nodes_created: u32 = 0;
    let mut nodes_merged: u32 = 0;
    let mut evals: u32 = 0;
    let mut hashmap_probes: u32 = 0;
    let mut zobrist_collisions: u32 = 0;

    // --- Root pre-expansion (AZ-standard; root eval VALUE discarded) ------ //
    let root_id: u32 = {
        let (priors, _value) = evaluator.evaluate(&root);
        evals += 1;
        assert!(
            !priors.is_empty(),
            "evaluator returned empty priors for the root state"
        );
        nodes.push(McgsNode {
            state: root,
            zkey: zobrist_key(&root),
            fullkey: SearchState::tt_key(&root).expect("GameState always has a tt_key"),
            edges: edges_from_priors(priors),
            n: 0,
            w: 0.0,
            edge_total: 0,
            terminal: false,
        });
        table.insert(nodes[0].zkey, 0);
        hashmap_probes += 1;
        0
    };

    // Path buffers reused across sims.
    let mut path: Vec<u32> = Vec::with_capacity(64);
    let mut edge_path: Vec<(u32, usize)> = Vec::with_capacity(64); // (parent id, edge idx)

    for _ in 0..n_simulations {
        // (a) SELECT: descend by PUCT through existing expanded nodes,
        // resolving edges through the node table (the transposition merge).
        path.clear();
        edge_path.clear();
        let mut cur = root_id;
        path.push(root_id);

        let leaf: Leaf = loop {
            // `cur` is always expanded + non-terminal here (the root is
            // pre-expanded; terminals and fresh nodes break out below).
            let ei = select_edge(&nodes[cur as usize], c_puct);
            // Value of a node created THIS step (its eval), if any.
            let mut created_value: Option<f64> = None;
            let child_id: u32 = match nodes[cur as usize].edges[ei].child {
                Some(c) => c,
                None => {
                    // First traversal of this edge: advance and resolve via
                    // the node table — an existing position MERGES (the whole
                    // point), a new one materializes + evaluates eagerly.
                    let action = nodes[cur as usize].edges[ei].action;
                    let (child_state, zkey) =
                        advance_z(&nodes[cur as usize].state, nodes[cur as usize].zkey, action);
                    let fullkey = SearchState::tt_key(&child_state)
                        .expect("GameState always has a tt_key");
                    hashmap_probes += 1;
                    // A hit MERGES only when the full key agrees; a 64-bit
                    // collision is counted and refused (the colliding position
                    // gets its own, untabled node — correct, just undeduped).
                    let (hit, collided) = match table.get(&zkey) {
                        Some(&existing) if nodes[existing as usize].fullkey == fullkey => {
                            (Some(existing), false)
                        }
                        Some(_) => {
                            zobrist_collisions += 1;
                            (None, true)
                        }
                        None => (None, false),
                    };
                    let id = match hit {
                        Some(existing) => {
                            nodes_merged += 1;
                            existing
                        }
                        None => {
                            let id = nodes.len() as u32;
                            if child_state.is_terminal() {
                                // True outcome node: no eval, never expanded
                                // (mirrors the tree's terminal handling).
                                nodes.push(McgsNode {
                                    state: child_state,
                                    zkey,
                                    fullkey,
                                    edges: Vec::new(),
                                    n: 0,
                                    w: 0.0,
                                    edge_total: 0,
                                    terminal: true,
                                });
                            } else {
                                let (priors, value) = evaluator.evaluate(&child_state);
                                evals += 1;
                                assert!(
                                    !priors.is_empty(),
                                    "evaluator returned empty priors for a non-terminal state"
                                );
                                nodes.push(McgsNode {
                                    state: child_state,
                                    zkey,
                                    fullkey,
                                    edges: edges_from_priors(priors),
                                    n: 0,
                                    w: 0.0,
                                    edge_total: 0,
                                    terminal: false,
                                });
                                created_value = Some(value as f64);
                            }
                            nodes_created += 1;
                            if !collided {
                                table.insert(zkey, id);
                            }
                            id
                        }
                    };
                    nodes[cur as usize].edges[ei].child = Some(id);
                    id
                }
            };

            // CYCLE GUARD: never step into a node already on THIS descent.
            // (A move always changes the position, so child != cur, but a
            // 2-cycle A-B-A is routine once pawns can oscillate.) Terminals
            // can never be on the path (descents stop at them), so a merged
            // terminal is unaffected by this check.
            if path.contains(&child_id) {
                edge_path.push((cur, ei));
                break Leaf::CycleStop;
            }
            edge_path.push((cur, ei));
            path.push(child_id);

            if nodes[child_id as usize].terminal {
                // Exact outcome in the terminal's own (loser's) frame.
                break Leaf::Value(SearchState::terminal_value(&nodes[child_id as usize].state)
                    as f64);
            }
            if let Some(v) = created_value {
                // Fresh non-terminal node: its eval ends the descent (the
                // tree's expand-at-leaf analogue).
                break Leaf::Value(v);
            }
            // Existing expanded node (possibly just merged): keep descending.
            cur = child_id;
        };

        // (b) BACKUP: Czech et al. Q-corrected walk, bottom-up. `v` is always
        // in the frame of the node about to absorb it; the value passed one
        // level up is the CHILD's post-update mean, negamax-flipped — not the
        // raw leaf value (see the module docs for why).
        let (mut v, deepest) = match leaf {
            Leaf::Value(v_bottom) => (v_bottom, edge_path.len()),
            Leaf::CycleStop => {
                // The refused edge takes this visit at value 0.0 (the pseudo
                // child's "mean" is 0, and -0 == 0 in the chooser frame); the
                // on-path node's own stats are NOT touched by this bottom step
                // (it will be updated once, at its real position on the path).
                let &(pid, ei) = edge_path.last().unwrap();
                let e = &mut nodes[pid as usize].edges[ei];
                e.n += 1;
                // e.q_sum += 0.0 — spelled out as a no-op on purpose.
                nodes[pid as usize].edge_total += 1;
                (0.0, edge_path.len() - 1)
            }
        };
        // Levels: node path[k] absorbs v, its incoming edge edge_path[k-1]
        // absorbs the flipped BLENDED value. path[deepest] is the deepest
        // node to update (the leaf, or the cycle-stop's parent). `v` carries
        // the blended value; alongside it `v_raw` carries the pure
        // leaf-propagated value (classic tree backup) so the blend never
        // compounds its own smoothing level-over-level.
        let mut v_raw = v;
        for k in (1..=deepest).rev() {
            let nid = path[k] as usize;
            nodes[nid].n += 1;
            nodes[nid].w += v;
            let m = nodes[nid].w / nodes[nid].n as f64; // includes this update
            // Blend in this node's frame, then flip once for the level above.
            let up = leaf_mix * v_raw + (1.0 - leaf_mix) * m;
            let (pid, ei) = edge_path[k - 1];
            let e = &mut nodes[pid as usize].edges[ei];
            e.n += 1;
            e.q_sum -= up; // -up: child's own frame -> parent-chooser frame
            nodes[pid as usize].edge_total += 1;
            v = -up;
            v_raw = -v_raw;
        }
        // Root absorbs the (blended) value in its own frame.
        nodes[root_id as usize].n += 1;
        nodes[root_id as usize].w += v;
    }

    // --- Assemble the result (mirrors run_mcts_impl's inline assembly) ---- //
    let root_node = &nodes[root_id as usize];
    let visit_counts: Vec<(usize, u32)> = root_node
        .edges
        .iter()
        .map(|e| (e.action, e.n))
        .collect();
    let mut best_action = usize::MAX;
    let mut best_visits: i64 = -1;
    for &(action, n) in &visit_counts {
        if n as i64 > best_visits {
            best_visits = n as i64;
            best_action = action;
        }
    }
    let root_q = if root_node.n == 0 {
        0.0
    } else {
        root_node.w / root_node.n as f64
    };

    // A fresh-graph search inherits nothing and forces nothing, so the
    // item-F bookkeeping is all zeros here (and `policy()` is therefore
    // bit-identical to the naive `n / Σn`).
    let k = visit_counts.len();
    let root_priors: Vec<f32> = root_node.edges.iter().map(|e| e.prior).collect();
    McgsResult {
        best_action,
        visit_counts,
        root_q,
        nodes_created,
        nodes_merged,
        evals,
        hashmap_probes,
        zobrist_collisions,
        entry_visits: vec![0; k],
        inherited_visits: 0,
        forced_counts: vec![0; k],
        root_priors,
    }
}

// ======================================================================== //
// BATCHED (virtual-loss) GRAPH SEARCH — the production form of `run_mcgs`.
//
// Mirrors `run_mcts_batched`'s wave protocol, adapted to the graph: collect
// up to `batch_l` leaves per wave by PUCT descent with virtual loss applied
// along each descent's EDGE path, evaluate every fresh leaf in ONE
// `evaluate_batch` call, then back all paths up (each removing its virtual
// loss exactly). At `batch_l == 1` virtual loss is gated OFF and each wave
// is one descent = one eval = one backup — STEP-IDENTICAL to
// [`run_mcgs_mix`] (pinned by `batched_batch1_identical_to_sequential_mix`,
// the graph's analogue of the tree's `batched_eq_sequential_batch1`).
//
// THE GRAPH-ONLY WAVE SUBTLETY: in a tree, two descents of one wave collide
// only by walking to the SAME already-queued leaf node; on a graph they can
// also reach the same unexpanded node by DIFFERENT paths (an intra-wave
// transposition merge). Both cases funnel through the same `pending`
// mechanism the tree uses: the node is queued ONCE, evaluated ONCE, and
// every colliding path backs up its own edge chain from the shared value —
// so no position is ever evaluated twice within a wave (nor, thanks to the
// node table, within a whole search).
// ======================================================================== //

use crate::mcts::BatchEvaluator;

/// Knobs for [`run_mcgs_batched`] — the graph mirror of
/// [`crate::mcts::BatchedConfig`], minus the tree-only options (forced
/// playouts, FPU, `eval_tt` — the graph's node table subsumes the eval TT's
/// *role*, but measured against a tree with its eval TT ON the graph spends
/// 7.3% MORE forwards @512 and 23.6% MORE @3000; it is NOT strictly stronger)
/// plus [`run_mcgs_mix`]'s blend knob.
#[derive(Clone, Copy, Debug)]
pub struct McgsBatchedConfig {
    /// Wave width: maximum leaves gathered per `evaluate_batch` call.
    pub batch_l: usize,
    /// Virtual-loss magnitude pinned on each queued descent's nodes + edges
    /// (Lc0 uses 1–3). Only ACTIVE at `batch_l > 1` — the `batch_l == 1`
    /// identity gate turns it off, exactly like the tree's `use_vl` gate.
    pub vloss: u32,
    /// [`run_mcgs_mix`]'s blended backup:
    /// `up = leaf_mix * v_raw + (1 - leaf_mix) * child_mean`.
    pub leaf_mix: f64,
    /// MCGS-SOLVER: pin exact values (terminal descents + the
    /// [`SearchState::solver_value`] leaf hook) as proven flags on NODES —
    /// on a graph a proven node is automatically proven for EVERY parent —
    /// propagate proofs along the backed-up path (OR/AND over edge->child
    /// proven states — the tree's `propagate_proofs` rules restated for the
    /// graph, see [`propagate_bproofs`]), and end the search the moment the
    /// ROOT is proven, forcing the proving action. Off = legacy.
    pub solver: bool,
    /// Lc0-style smart pruning (the tree's `early_stop`): stop once the
    /// argmax root edge can no longer be overtaken by the remaining budget
    /// (`v1 - v2 > remaining`). Argmax consumers only — a truncated visit
    /// distribution is sharper than the full one, so never enable this for
    /// searches that feed policy training targets.
    pub early_stop: bool,
    /// KataGo FORCED PLAYOUTS (self-play roots only), ported from
    /// [`crate::mcts::BatchedConfig::forced_k`] with item F's CORRECTED
    /// semantics:
    /// * the quota is `sqrt(forced_k * P(a) * n_new)` where `n_new` counts only
    ///   root backups performed by THIS call (the tree used the accumulated
    ///   `child_total`, inflated 1.72-3.02x by reuse — data_audit finding 8);
    /// * the comparison is against the edge's OWN new visits, not its
    ///   inherited-inclusive total;
    /// * each firing is COUNTED on the edge, and [`McgsResult::policy_pruned`]
    ///   subtracts that exact integer instead of re-deriving a real-valued
    ///   quota (which left `kept in (0,1)` survivors — the 36 -> 101 support
    ///   explosion).
    ///
    /// Only ever applied at the ROOT (the tree's rule). `0.0` (default) = off,
    /// and the off path is byte-identical to the pre-port loop.
    pub forced_k: f32,
}

impl McgsBatchedConfig {
    /// A `batch_l`-wide config: `vloss = 1`, `leaf_mix = 0.5`, solver and
    /// early stop off (the tree's [`crate::mcts::BatchedConfig::new`]
    /// convention).
    pub fn new(batch_l: usize) -> Self {
        McgsBatchedConfig {
            batch_l,
            vloss: 1,
            leaf_mix: 0.5,
            solver: false,
            early_stop: false,
            forced_k: 0.0,
        }
    }

    /// [`Self::new`] with smart pruning ON (argmax consumers only) — mirrors
    /// [`crate::mcts::BatchedConfig::new_early_stop`].
    pub fn new_early_stop(batch_l: usize) -> Self {
        let mut c = Self::new(batch_l);
        c.early_stop = true;
        c
    }

    /// The sequential-equivalent config: `batch_l = 1` (VL gated off),
    /// `leaf_mix = 0.5`, solver + early stop off. [`run_mcgs_batched`] under
    /// this config is step-identical to [`run_mcgs_mix`] at the same
    /// `leaf_mix`.
    pub fn sequential() -> Self {
        McgsBatchedConfig {
            batch_l: 1,
            vloss: 1,
            leaf_mix: 0.5,
            solver: false,
            early_stop: false,
            forced_k: 0.0,
        }
    }
}

impl Default for McgsBatchedConfig {
    fn default() -> Self {
        McgsBatchedConfig::new(8)
    }
}

/// A batched-graph node: the [`McgsNode`] layout plus the solver's proven
/// flag. A separate type (not a field added to `McgsNode`) so the sequential
/// arena and every line of [`run_mcgs_mix`] stay byte-untouched.
struct BNode {
    /// The position (`GameState` is `Copy`; lets descents advance without
    /// replaying the path and feeds the wave's `leaf_states` batch).
    state: GameState,
    /// This position's 64-bit Zobrist key (item G.3) — advanced incrementally
    /// from the parent's key on the edge's first traversal, never rehashed.
    zkey: u64,
    /// The full 3-lane `tt_key`, kept as a VERIFICATION field: every node-table
    /// hit compares it before merging, so a 64-bit Zobrist collision is
    /// DETECTED (and refused) instead of silently fusing two positions into one
    /// node. "64 bits is plenty" is an assumption, not a fact.
    fullkey: (u64, u64, u64),
    /// Outgoing edges ascending by action. Empty while UNEXPANDED: a fresh
    /// leaf awaiting its wave's batch, a terminal, or a solver-pinned leaf.
    edges: Vec<Edge>,
    /// N — real visits. Virtual loss adds `vloss` here per queued descent and
    /// is removed EXACTLY before that descent's real backup.
    n: u32,
    /// W — Σ backed-up values in THIS node's own side-to-move frame.
    w: f64,
    /// Σ edges.n — the PUCT sqrt numerator, maintained incrementally.
    edge_total: u32,
    /// True for end-of-game positions (never expanded, never evaluated).
    terminal: bool,
    /// 0 = unknown; ±1 = EXACT game value in THIS node's own side-to-move
    /// frame (+1: the mover here wins). Set only under `cfg.solver`.
    ///
    /// SOUND ON THE CYCLIC GRAPH: unlike a tree, the graph's proven flags act
    /// as a proof transposition table, but circular "proofs" are structurally
    /// impossible — a flag is only ever derived from flags set STRICTLY
    /// EARLIER (OR/AND over children in [`propagate_bproofs`]), and the
    /// original marks are grounded at true terminals / [`SearchState::solver_value`]
    /// facts. Unfolding any mark's derivation therefore terminates in a
    /// finite strategy tree of grounded facts, even when the POSITION graph
    /// has cycles (Quoridor has no history-dependent rules, so a position's
    /// exact value is path-independent).
    proven: i8,
}

/// A persistent MCGS arena + node table, reusable across moves: a graph
/// "advance" is just searching from the new root — every transposition the
/// previous search stored keeps its visits/values/priors, and no pruning is
/// needed (v1). Memory policy: entering a search with more than [`Self::node_cap`]
/// nodes clears the graph wholesale.
pub struct McgsGraph {
    nodes: Vec<BNode>,
    table: NodeTable,
    /// Size cap (nodes). Exceeding it at search entry clears the graph.
    /// Default 2,000,000 (~a few hundred MB of `BNode` + edges at Quoridor
    /// branching factors).
    pub node_cap: usize,
}

impl McgsGraph {
    pub fn new() -> Self {
        McgsGraph {
            nodes: Vec::new(),
            table: NodeTable::default(),
            node_cap: 2_000_000,
        }
    }

    /// Number of stored nodes (unique positions, terminals included).
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Drop every node and table entry (the cap's action; also usable to
    /// reset between games).
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.table.clear();
    }

    /// Accumulated REAL visit count of `state`'s node, if the graph has seen
    /// it — the reuse probe ("how many inherited sims does a search from here
    /// start with?").
    pub fn visits(&self, state: &GameState) -> Option<u32> {
        Some(self.nodes[self.lookup(state)? as usize].n)
    }

    /// Node id of `state`, verified against the full `tt_key` (a Zobrist
    /// collision reports `None` rather than the wrong node).
    fn lookup(&self, state: &GameState) -> Option<u32> {
        let &id = self.table.get(&zobrist_key(state))?;
        let full = SearchState::tt_key(state)?;
        (self.nodes[id as usize].fullkey == full).then_some(id)
    }
}

impl Default for McgsGraph {
    fn default() -> Self {
        McgsGraph::new()
    }
}

/// [`select_edge`] over the batched arena — same math, same EPS, same
/// strict-`>` lowest-action tie-break (kept textually identical so the
/// `batch_l == 1` identity holds bit-for-bit).
fn select_edge_b(node: &BNode, c_puct: f64) -> usize {
    debug_assert!(!node.edges.is_empty(), "select_edge_b on an unexpanded node");
    let sqrt_total = (node.edge_total as f64 + EPS).sqrt();
    let mut best_i = usize::MAX;
    let mut best_action = usize::MAX;
    let mut best_score = f64::NEG_INFINITY;
    for (i, e) in node.edges.iter().enumerate() {
        let q = if e.n == 0 { 0.0 } else { e.q_sum / e.n as f64 };
        let s = q + c_puct * e.prior as f64 * sqrt_total / (1.0 + e.n as f64);
        if s > best_score || (s == best_score && e.action < best_action) {
            best_score = s;
            best_action = e.action;
            best_i = i;
        }
    }
    best_i
}

/// [`select_edge_b`] restricted to the actions whose `mask` bit is set — the
/// graph port of the tree's Gumbel `root_allowed` branch
/// (`mcts.rs:1815-1839`). Same math, same tie-break; only the candidate set
/// shrinks. Item C's hands-empty root move filter uses this mechanism too.
///
/// Panics if the mask excludes every edge (an empty candidate set is a caller
/// bug, exactly as in the tree).
fn select_edge_b_masked(node: &BNode, c_puct: f64, mask: &[bool]) -> usize {
    let sqrt_total = (node.edge_total as f64 + EPS).sqrt();
    let mut best_i = usize::MAX;
    let mut best_action = usize::MAX;
    let mut best_score = f64::NEG_INFINITY;
    for (i, e) in node.edges.iter().enumerate() {
        if !mask.get(e.action).copied().unwrap_or(false) {
            continue;
        }
        let q = if e.n == 0 { 0.0 } else { e.q_sum / e.n as f64 };
        let s = q + c_puct * e.prior as f64 * sqrt_total / (1.0 + e.n as f64);
        if s > best_score || (s == best_score && e.action < best_action) {
            best_score = s;
            best_action = e.action;
            best_i = i;
        }
    }
    assert!(best_i != usize::MAX, "root restriction excluded every edge");
    best_i
}

/// KataGo forced playouts at the ROOT: the first (lowest-action) edge whose
/// visits **in this search** are below `sqrt(forced_k * P * n_new)`.
///
/// Item F's corrected denominator: `n_new` is this call's own root backups
/// (`edge_total - entry_edge_total`), not the reuse-inflated accumulated
/// total, and the per-edge comparison uses `e.n - entry[i]` for the same
/// reason. Returns the edge INDEX, or `None` when nothing is under quota.
#[inline]
fn forced_edge(
    node: &BNode,
    forced_k: f32,
    entry: &[u32],
    entry_edge_total: u32,
    mask: Option<&[bool]>,
) -> Option<usize> {
    let n_new = node.edge_total.saturating_sub(entry_edge_total) as f32;
    for (i, e) in node.edges.iter().enumerate() {
        if let Some(m) = mask {
            if !m.get(e.action).copied().unwrap_or(false) {
                continue;
            }
        }
        let own_new = e.n.saturating_sub(entry[i]) as f32;
        let quota = (forced_k * e.prior * n_new).sqrt();
        if own_new < quota {
            return Some(i);
        }
    }
    None
}

/// Mix symmetric Dirichlet noise into the ROOT node's EDGE priors — the graph
/// port of [`crate::mcts`]'s `apply_root_noise`.
///
/// CRITICAL (verbatim from the tree's invariant note): this mutates ONLY
/// `Edge::prior`. It never touches `n`, `q_sum`, `edge_total`, or the node's
/// `n`/`w`, so every search invariant survives and the noise composes cleanly
/// with virtual loss. The Dirichlet vector is index-aligned to the ascending
/// edge order — the same order `visit_counts` and the search iterate — so noise
/// lands on the intended action. Done in `f32` so `eps == 0` reproduces the
/// prior bit-exactly and `eps == 1` reproduces `eta_i` bit-exactly.
fn apply_root_noise_mcgs(
    nodes: &mut [BNode],
    root_id: u32,
    noise: &crate::selfplay::RootNoise,
    rng: &mut crate::Rng,
) {
    let k = nodes[root_id as usize].edges.len();
    debug_assert!(k > 0, "apply_root_noise_mcgs: root must be expanded first");
    let eta = crate::selfplay::sample_dirichlet(noise.alpha, k, rng);
    let eps = noise.epsilon;
    for (i, e) in nodes[root_id as usize].edges.iter_mut().enumerate() {
        e.prior = (1.0 - eps) * e.prior + eps * eta[i];
    }
}

/// Apply virtual loss along one queued descent — the tree's `apply_vl`
/// adapted to edge stats: every path NODE gets `+vloss` visits and `-vloss`
/// value (its own frame), every traversed EDGE gets `+vloss` visits and
/// `-vloss` q-sum (chooser frame: looks worse to competitors), and every
/// PARENT's `edge_total` grows by `vloss` so the PUCT denominator stays
/// consistent (the tree's `child_total` bookkeeping — `edge_path` holds
/// exactly one entry per non-leaf path node). Reversed exactly by
/// [`remove_vl_graph`].
#[inline]
fn apply_vl_graph(nodes: &mut [BNode], path: &[u32], edge_path: &[(u32, u32)], vloss: u32) {
    if vloss == 0 {
        return;
    }
    let vl = vloss as f64;
    for &id in path {
        let n = &mut nodes[id as usize];
        n.n += vloss;
        n.w -= vl;
    }
    for &(pid, ei) in edge_path {
        let p = &mut nodes[pid as usize];
        p.edge_total += vloss;
        let e = &mut p.edges[ei as usize];
        e.n += vloss;
        e.q_sum -= vl;
    }
}

/// Exact inverse of [`apply_vl_graph`].
#[inline]
fn remove_vl_graph(nodes: &mut [BNode], path: &[u32], edge_path: &[(u32, u32)], vloss: u32) {
    if vloss == 0 {
        return;
    }
    let vl = vloss as f64;
    for &id in path {
        let n = &mut nodes[id as usize];
        n.n -= vloss;
        n.w += vl;
    }
    for &(pid, ei) in edge_path {
        let p = &mut nodes[pid as usize];
        p.edge_total -= vloss;
        let e = &mut p.edges[ei as usize];
        e.n -= vloss;
        e.q_sum += vl;
    }
}

/// The blended (Czech et al. Q-corrected) backup over the batched arena —
/// arithmetic kept expression-for-expression identical to the backup block
/// inside [`run_mcgs_mix`] so the `batch_l == 1` results match bit-for-bit.
/// `path` includes the root at index 0; `edge_path[k-1]` is the edge into
/// `path[k]`; cycle stops charge the refused edge and start one level up.
fn backup_graph(
    nodes: &mut [BNode],
    path: &[u32],
    edge_path: &[(u32, u32)],
    leaf: Leaf,
    leaf_mix: f64,
) {
    let (mut v, deepest) = match leaf {
        Leaf::Value(v_bottom) => (v_bottom, edge_path.len()),
        Leaf::CycleStop => {
            let &(pid, ei) = edge_path.last().unwrap();
            let e = &mut nodes[pid as usize].edges[ei as usize];
            e.n += 1;
            // e.q_sum += 0.0 — spelled out as a no-op on purpose.
            nodes[pid as usize].edge_total += 1;
            (0.0, edge_path.len() - 1)
        }
    };
    let mut v_raw = v;
    for k in (1..=deepest).rev() {
        let nid = path[k] as usize;
        nodes[nid].n += 1;
        nodes[nid].w += v;
        let m = nodes[nid].w / nodes[nid].n as f64; // includes this update
        let up = leaf_mix * v_raw + (1.0 - leaf_mix) * m;
        let (pid, ei) = edge_path[k - 1];
        let e = &mut nodes[pid as usize].edges[ei as usize];
        e.n += 1;
        e.q_sum -= up; // -up: child's own frame -> parent-chooser frame
        nodes[pid as usize].edge_total += 1;
        v = -up;
        v_raw = -v_raw;
    }
    let rid = path[0] as usize;
    nodes[rid].n += 1;
    nodes[rid].w += v;
}

/// Upward proof propagation along `path` after `path.last()`'s proven flag
/// was set — the tree's `propagate_proofs` OR/AND rules restated in the
/// graph's SELF-FRAMED convention over edge->child proven states:
/// * OR: ANY resolved child with `proven == -1` (that child's mover loses)
///   makes the parent `proven = +1` (the parent's mover wins by moving there);
/// * AND: ALL edges resolved AND every child `proven == +1` makes the parent
///   `proven = -1` (every move hands the opponent a win);
/// * otherwise undecided — stop (nothing further up can be decided by this
///   path), exactly like the tree.
fn propagate_bproofs(nodes: &mut [BNode], path: &[u32]) {
    for i in (0..path.len().saturating_sub(1)).rev() {
        let parent = path[i] as usize;
        if nodes[parent].proven != 0 {
            break; // already decided; ancestors were handled when it was set
        }
        let deg = nodes[parent].edges.len();
        let mut any_child_lost = false;
        let mut all_children_won = deg > 0;
        for j in 0..deg {
            match nodes[parent].edges[j].child {
                Some(cid) => match nodes[cid as usize].proven {
                    -1 => {
                        any_child_lost = true;
                        break;
                    }
                    1 => {}
                    _ => all_children_won = false,
                },
                None => all_children_won = false,
            }
        }
        if any_child_lost {
            nodes[parent].proven = 1;
        } else if all_children_won {
            nodes[parent].proven = -1;
        } else {
            break;
        }
    }
}

/// What ended one batched descent (a superset of [`Leaf`]: batching adds the
/// deferred-eval leaf and the solver short-circuit).
enum BStop {
    /// Reached an UNEXPANDED non-terminal node — disambiguated at the
    /// dispatch site: pending → wave collision, proven leftover → exact
    /// value, else a fresh leaf for this wave's batch.
    Leaf(u32),
    /// Stepped onto a terminal node (exact outcome, immediate backup).
    Terminal(u32),
    /// Solver short-circuit at a proven node (interior or root).
    Proven(u32),
    /// Selection pointed back into this descent's own path (cycle guard).
    Cycle,
}

/// One queued or collided descent: its leaf node id + this descent's ranges
/// into the flat path arenas (no per-descent allocations).
#[derive(Clone, Copy)]
struct PathRange {
    node: u32,
    n_start: u32,
    n_end: u32,
    e_start: u32,
    e_end: u32,
}

/// Per-call scratch for the wave loop. All buffers grow once and are reused
/// across waves, so the hot descent loop allocates nothing: descents write
/// their paths into the flat arenas (`nbuf`/`ebuf`) and immediate backups
/// truncate them back, while queued/collided descents keep their ranges
/// alive until the wave's batch backup.
struct WaveScratch {
    /// `pending[id]` — node already queued for THIS wave's batch. Kept in
    /// step with the arena (`push(false)` at node creation).
    pending: Vec<bool>,
    pending_list: Vec<u32>,
    /// Flat node-id path arena; each descent owns a contiguous range.
    nbuf: Vec<u32>,
    /// Flat edge-path arena: `(parent id, edge index)` per descent step.
    ebuf: Vec<(u32, u32)>,
    queued: Vec<PathRange>,
    collided: Vec<PathRange>,
    leaf_states: Vec<GameState>,
    /// Queued-leaf values, retained after the batch results are consumed so
    /// collision backups can look their shared value up.
    qvals: Vec<f32>,
}

/// Batched (virtual-loss) MCGS from a FRESH graph — the drop-in graph mirror
/// of [`crate::mcts::run_mcts_batched`]. See [`run_mcgs_batched_reused`] for
/// the search loop's contract; this wrapper just discards the graph after
/// one search.
///
/// Invariants (pinned by the tests below):
/// * `batch_l == 1` (VL off) is step-identical to [`run_mcgs_mix`] at equal
///   `leaf_mix` — every `McgsResult` field matches, `root_q` bit-for-bit;
/// * `sum(visit_counts) == n_simulations` (minus only the early-stop /
///   proven-root shortfall when those are enabled);
/// * no position is ever evaluated twice (node table + wave `pending` set);
/// * `evals` counts evaluated POSITIONS (== evaluator calls in the
///   sequential search): 1 for the root + 1 per non-terminal node created.
pub fn run_mcgs_batched<B: BatchEvaluator>(
    root: GameState,
    batch_eval: &B,
    n_simulations: u32,
    c_puct: f64,
    cfg: McgsBatchedConfig,
) -> McgsResult {
    let mut graph = McgsGraph::new();
    run_mcgs_batched_reused(&mut graph, root, batch_eval, n_simulations, c_puct, cfg)
}

/// [`run_mcgs_batched`] WITH root Dirichlet noise, from a fresh graph — the
/// graph mirror of [`crate::mcts::run_mcts_batched_with_noise`]. Deterministic
/// given `rng`; with `noise.epsilon == 0` the priors (hence the whole search)
/// are bit-identical to [`run_mcgs_batched`].
pub fn run_mcgs_batched_with_noise<B: BatchEvaluator>(
    root: GameState,
    batch_eval: &B,
    n_simulations: u32,
    c_puct: f64,
    cfg: McgsBatchedConfig,
    noise: &crate::selfplay::RootNoise,
    rng: &mut crate::Rng,
) -> McgsResult {
    let mut graph = McgsGraph::new();
    run_mcgs_batched_full(
        &mut graph,
        root,
        batch_eval,
        n_simulations,
        c_puct,
        cfg,
        Some(noise),
        Some(rng),
        None,
    )
}

/// [`run_mcgs_batched`] over a PERSISTENT [`McgsGraph`] (Lc0-style reuse,
/// graph form): if `root` is already in the graph, the search continues from
/// its accumulated visits/values/priors — and every transposition stored by
/// earlier searches keeps paying (root eval skipped, node table hits instead
/// of NN evals). A graph over [`McgsGraph::node_cap`] nodes is cleared at
/// entry (v1 memory policy — no reachability pruning).
///
/// The wave protocol (mirrors the batched tree search):
/// 1. up to `batch_l` PUCT descents; each ends at a terminal / proven node /
///    cycle stop (immediate blended backup) or an unexpanded node;
/// 2. a first reach of an unexpanded node queues it (`pending`) with virtual
///    loss pinned along the descent's node + edge path; ANY later reach this
///    wave — same path or a transposition — is a COLLISION: virtual loss is
///    pinned, the backup deferred, and NO second evaluation happens;
/// 3. all queued leaves are evaluated in ONE `evaluate_batch` call, then
///    expanded and backed up (virtual loss removed exactly); collisions back
///    up their own edge chains from the shared value.
///
/// Caller contract for reuse: keep `cfg.solver` and `cfg.leaf_mix` consistent
/// across searches on one graph (proven flags persist; inherited stats keep
/// the blend they were built with).
pub fn run_mcgs_batched_reused<B: BatchEvaluator>(
    graph: &mut McgsGraph,
    root: GameState,
    batch_eval: &B,
    n_simulations: u32,
    c_puct: f64,
    cfg: McgsBatchedConfig,
) -> McgsResult {
    run_mcgs_batched_full(
        graph, root, batch_eval, n_simulations, c_puct, cfg, None, None, None,
    )
}

/// [`run_mcgs_batched_reused`] with the full self-play knob set (item G.1) —
/// the single implementation every other entry point forwards to.
///
/// * `root_noise` / `rng`: AZ root Dirichlet exploration, applied to the root
///   EDGE priors exactly once, after the root is installed and before the first
///   descent ([`apply_root_noise_mcgs`]). `None` = no noise, no rng draw, and a
///   byte-identical loop.
/// * `root_allowed`: Gumbel / endgame-filter root restriction, identical in
///   meaning to the tree's `root_allowed` mask — root selection considers only
///   allowed actions; descents below the root are unchanged.
/// * `cfg.forced_k`: KataGo forced playouts at the root, counted exactly (see
///   [`McgsBatchedConfig::forced_k`] and [`McgsResult::policy_pruned`]).
///
/// ITEM F BOOKKEEPING (written in from day one, per the sprint land order):
/// the graph is MORE exposed to the reuse-inflated-denominator defect than the
/// tree, because a node is reachable from many plies rather than only the
/// previous one. So this function snapshots every root edge's visits BEFORE the
/// search (`entry_visits`), reports them, and both [`McgsResult::policy`] and
/// [`McgsResult::policy_pruned`] normalize over `n - entry`. On a fresh root
/// every entry is 0 and the outputs are bit-identical to the naive form.
#[allow(clippy::too_many_arguments)]
pub fn run_mcgs_batched_full<B: BatchEvaluator>(
    graph: &mut McgsGraph,
    root: GameState,
    batch_eval: &B,
    n_simulations: u32,
    c_puct: f64,
    cfg: McgsBatchedConfig,
    root_noise: Option<&crate::selfplay::RootNoise>,
    rng: Option<&mut crate::Rng>,
    root_allowed: Option<&[bool]>,
) -> McgsResult {
    // --- Guards (mirror run_mcgs_mix / the batched tree) ------------------- //
    assert!(
        n_simulations >= 1,
        "n_simulations must be >= 1, got {n_simulations}"
    );
    assert!(!root.is_terminal(), "cannot search from a terminal state");
    assert!(cfg.batch_l >= 1, "batch_l must be >= 1, got {}", cfg.batch_l);
    assert!(
        (0.0..=1.0).contains(&cfg.leaf_mix),
        "leaf_mix must be in [0,1]"
    );

    // v1 memory policy: over the cap, drop everything.
    if graph.nodes.len() > graph.node_cap {
        graph.clear();
    }

    // GATE: only batch_l > 1 may distort the graph with virtual loss — at
    // batch_l == 1 a wave is a single descent, so VL is both unnecessary and
    // the thing that would break the run_mcgs_mix identity (the tree's
    // Contract #2, restated for the graph).
    let use_vl = cfg.batch_l > 1;
    let vloss = cfg.vloss;
    let leaf_mix = cfg.leaf_mix;

    let mut nodes_created: u32 = 0;
    let mut nodes_merged: u32 = 0;
    let mut evals: u32 = 0;
    let mut hashmap_probes: u32 = 0;
    let mut zobrist_collisions: u32 = 0;

    // --- Root: reuse when present + expanded, else create/evaluate --------- //
    let root_zkey = zobrist_key(&root);
    let root_key = SearchState::tt_key(&root).expect("GameState always has a tt_key");
    hashmap_probes += 1;
    // Verify the hit against the full key: a Zobrist collision at the ROOT must
    // not adopt a different position's node.
    let existing_root = match graph.table.get(&root_zkey).copied() {
        Some(id) if graph.nodes[id as usize].fullkey == root_key => Some(id),
        Some(_) => {
            zobrist_collisions += 1;
            None
        }
        None => None,
    };
    let root_id: u32 = match existing_root {
        Some(id) if !graph.nodes[id as usize].edges.is_empty() => id, // inherited
        _ => {
            // AZ-standard root pre-expansion via a single-element batch, value
            // discarded — mirrors both run_mcgs_mix's root eval and the
            // batched tree's root path, so priors/edges are identical.
            let res = batch_eval.evaluate_batch(std::slice::from_ref(&root));
            assert_eq!(res.len(), 1, "batch_eval(root) must return exactly 1 result");
            evals += 1;
            let (priors, _value) = res.into_iter().next().unwrap();
            assert!(
                !priors.is_empty(),
                "evaluator returned empty priors for the root state"
            );
            match existing_root {
                Some(id) => {
                    // Present but unexpanded (e.g. a proven or freshly-created
                    // leaf of a prior search): expand in place, keep stats.
                    graph.nodes[id as usize].edges = edges_from_priors(priors);
                    id
                }
                None => {
                    let id = graph.nodes.len() as u32;
                    graph.nodes.push(BNode {
                        state: root,
                        zkey: root_zkey,
                        fullkey: root_key,
                        edges: edges_from_priors(priors),
                        n: 0,
                        w: 0.0,
                        edge_total: 0,
                        terminal: false,
                        proven: 0,
                    });
                    // A detected root collision leaves the OTHER position in the
                    // table; this node stays untabled (correct, just undeduped).
                    if zobrist_collisions == 0 {
                        graph.table.insert(root_zkey, id);
                    }
                    id
                }
            }
        }
    };

    // --- ROOT NOISE (item G.1): edge priors only, exactly once, before the
    // first descent. `None` => no rng draw and a byte-identical loop. -------- //
    if let Some(noise) = root_noise {
        let rng = rng.expect("root_noise set requires an rng");
        apply_root_noise_mcgs(&mut graph.nodes, root_id, noise, rng);
    }

    // --- ITEM F ENTRY BOOKKEEPING ------------------------------------------ //
    // Snapshot what the root already carried, so the reported policy can be
    // normalized over THIS call's backups. Also zero the root edges' forced
    // counters: last ply's forcing is not this ply's (the graph analogue of
    // "`extract_subtree` must zero `forced`" — and the graph needs it MORE,
    // since a node can be re-rooted from many different plies).
    let entry_visits: Vec<u32> = graph.nodes[root_id as usize]
        .edges
        .iter()
        .map(|e| e.n)
        .collect();
    let inherited_visits: u32 = entry_visits.iter().sum();
    let entry_edge_total: u32 = graph.nodes[root_id as usize].edge_total;
    for e in graph.nodes[root_id as usize].edges.iter_mut() {
        e.forced = 0;
    }
    let forced_k = cfg.forced_k;

    let mut sc = WaveScratch {
        pending: vec![false; graph.nodes.len()],
        pending_list: Vec::new(),
        nbuf: Vec::with_capacity(256),
        ebuf: Vec::with_capacity(256),
        queued: Vec::with_capacity(cfg.batch_l),
        collided: Vec::with_capacity(cfg.batch_l),
        leaf_states: Vec::with_capacity(cfg.batch_l),
        qvals: Vec::with_capacity(cfg.batch_l),
    };

    let mut done: u32 = 0;
    while done < n_simulations {
        // MCGS-Solver: a decided ROOT ends the search — nothing left to learn.
        if cfg.solver && graph.nodes[root_id as usize].proven != 0 {
            break;
        }
        let remaining = n_simulations - done;
        // SMART PRUNING: once the leader's edge-visit gap exceeds every
        // simulation still to come, the argmax is decided — stop.
        if cfg.early_stop && done > 0 {
            let (mut v1, mut v2) = (0u32, 0u32);
            for e in &graph.nodes[root_id as usize].edges {
                if e.n > v1 {
                    v2 = v1;
                    v1 = e.n;
                } else if e.n > v2 {
                    v2 = e.n;
                }
            }
            if v1 - v2 > remaining {
                break;
            }
        }
        // Never overshoot n_simulations: each descent is exactly one backup.
        let wave_cap = (cfg.batch_l as u32).min(remaining) as usize;

        for &id in &sc.pending_list {
            sc.pending[id as usize] = false;
        }
        sc.pending_list.clear();
        sc.nbuf.clear();
        sc.ebuf.clear();
        sc.queued.clear();
        sc.collided.clear();
        sc.leaf_states.clear();
        sc.qvals.clear();

        let mut wave_backups: u32 = 0;

        // --- Collect up to `wave_cap` descents ----------------------------- //
        for _ in 0..wave_cap {
            let n_start = sc.nbuf.len();
            let e_start = sc.ebuf.len();
            sc.nbuf.push(root_id);
            let mut cur = root_id;

            let stop = loop {
                // `cur` is always expanded + non-terminal here.
                if cfg.solver && graph.nodes[cur as usize].proven != 0 {
                    break BStop::Proven(cur);
                }
                let at_root = cur == root_id;
                // FORCED PLAYOUTS (root only, item G.1 + item F semantics):
                // a root edge under its `sqrt(k * P * n_new)` quota is taken
                // ahead of PUCT, and the firing is COUNTED on the edge so the
                // policy target can subtract the exact integer later.
                let forced_i = if forced_k > 0.0 && at_root {
                    forced_edge(
                        &graph.nodes[root_id as usize],
                        forced_k,
                        &entry_visits,
                        entry_edge_total,
                        root_allowed,
                    )
                } else {
                    None
                };
                let ei = match forced_i {
                    Some(i) => {
                        graph.nodes[root_id as usize].edges[i].forced += 1;
                        i
                    }
                    // ROOT RESTRICTION (Gumbel / item C's endgame filter):
                    // PUCT among the allowed root actions only.
                    None => match (at_root, root_allowed) {
                        (true, Some(mask)) => {
                            select_edge_b_masked(&graph.nodes[cur as usize], c_puct, mask)
                        }
                        _ => select_edge_b(&graph.nodes[cur as usize], c_puct),
                    },
                };
                let child_id: u32 = match graph.nodes[cur as usize].edges[ei].child {
                    Some(c) => c,
                    None => {
                        // First traversal: advance + node-table resolve (the
                        // transposition merge). The ONLY HashMap touch on a
                        // descent — resolved edges carry their child id
                        // (EDGE MEMOIZATION, item G.2). The child key is
                        // advanced INCREMENTALLY from the parent's Zobrist key
                        // (item G.3) — no board rehash, and the table hashes a
                        // single pre-mixed u64 instead of SipHashing 24 bytes.
                        let action = graph.nodes[cur as usize].edges[ei].action;
                        let (child_state, zkey) = advance_z(
                            &graph.nodes[cur as usize].state,
                            graph.nodes[cur as usize].zkey,
                            action,
                        );
                        let fullkey = SearchState::tt_key(&child_state)
                            .expect("GameState always has a tt_key");
                        hashmap_probes += 1;
                        let (hit, collided) = match graph.table.get(&zkey).copied() {
                            Some(existing)
                                if graph.nodes[existing as usize].fullkey == fullkey =>
                            {
                                (Some(existing), false)
                            }
                            // 64-bit collision: REFUSE the merge (a silent fuse
                            // of two positions is a correctness bug) and give
                            // the newcomer its own untabled node.
                            Some(_) => {
                                zobrist_collisions += 1;
                                (None, true)
                            }
                            None => (None, false),
                        };
                        let id = match hit {
                            Some(existing) => {
                                nodes_merged += 1;
                                existing
                            }
                            None => {
                                let id = graph.nodes.len() as u32;
                                graph.nodes.push(BNode {
                                    state: child_state,
                                    zkey,
                                    fullkey,
                                    // Expansion DEFERRED to the wave's batch
                                    // backup (never evaluate mid-collection).
                                    edges: Vec::new(),
                                    n: 0,
                                    w: 0.0,
                                    edge_total: 0,
                                    terminal: child_state.is_terminal(),
                                    proven: 0,
                                });
                                sc.pending.push(false); // arena/pending lockstep
                                nodes_created += 1;
                                if !collided {
                                    graph.table.insert(zkey, id);
                                }
                                id
                            }
                        };
                        graph.nodes[cur as usize].edges[ei].child = Some(id);
                        id
                    }
                };

                // CYCLE GUARD: never step into a node already on THIS descent
                // (path-set check over this descent's slice only).
                if sc.nbuf[n_start..].contains(&child_id) {
                    sc.ebuf.push((cur, ei as u32));
                    break BStop::Cycle;
                }
                sc.ebuf.push((cur, ei as u32));
                sc.nbuf.push(child_id);

                let ch = &graph.nodes[child_id as usize];
                if ch.terminal {
                    break BStop::Terminal(child_id);
                }
                if ch.edges.is_empty() {
                    break BStop::Leaf(child_id);
                }
                // Existing expanded node (possibly just merged): descend on.
                cur = child_id;
            };

            match stop {
                BStop::Proven(nid) => {
                    // Exact value, already in the node's OWN frame — the
                    // graph's convention makes the tree's `-(proven)` flip
                    // unnecessary.
                    let v = graph.nodes[nid as usize].proven as f64;
                    backup_graph(
                        &mut graph.nodes,
                        &sc.nbuf[n_start..],
                        &sc.ebuf[e_start..],
                        Leaf::Value(v),
                        leaf_mix,
                    );
                    sc.nbuf.truncate(n_start);
                    sc.ebuf.truncate(e_start);
                    wave_backups += 1;
                }
                BStop::Cycle => {
                    // The refused edge takes this visit at 0.0; backup starts
                    // one level up. Immediate (never queued), so no virtual
                    // loss is ever pinned on a cycle-stop path — equivalent
                    // to apply+remove, with zero residual by construction.
                    backup_graph(
                        &mut graph.nodes,
                        &sc.nbuf[n_start..],
                        &sc.ebuf[e_start..],
                        Leaf::CycleStop,
                        leaf_mix,
                    );
                    sc.nbuf.truncate(n_start);
                    sc.ebuf.truncate(e_start);
                    wave_backups += 1;
                }
                BStop::Terminal(nid) => {
                    // True outcome, backed up immediately (no net, no VL,
                    // never pending) — identical to sequential's handling.
                    let v = SearchState::terminal_value(&graph.nodes[nid as usize].state) as f64;
                    backup_graph(
                        &mut graph.nodes,
                        &sc.nbuf[n_start..],
                        &sc.ebuf[e_start..],
                        Leaf::Value(v),
                        leaf_mix,
                    );
                    if cfg.solver {
                        // Terminal = proven: the mover AT the terminal lost —
                        // own-frame -1 (== terminal_value's frame).
                        graph.nodes[nid as usize].proven = -1;
                        propagate_bproofs(&mut graph.nodes, &sc.nbuf[n_start..]);
                    }
                    sc.nbuf.truncate(n_start);
                    sc.ebuf.truncate(e_start);
                    wave_backups += 1;
                }
                BStop::Leaf(nid) => {
                    if sc.pending[nid as usize] {
                        // WAVE COLLISION — same-path or cross-path (the graph's
                        // intra-wave transposition): defer the backup until the
                        // shared value is known; never a second evaluation.
                        // (The tree re-probes its solver hook before this
                        // check; a pending node's hook already returned None
                        // when it was queued, so skipping the re-probe is
                        // semantically identical and cheaper.)
                        if use_vl {
                            apply_vl_graph(
                                &mut graph.nodes,
                                &sc.nbuf[n_start..],
                                &sc.ebuf[e_start..],
                                vloss,
                            );
                        }
                        sc.collided.push(PathRange {
                            node: nid,
                            n_start: n_start as u32,
                            n_end: sc.nbuf.len() as u32,
                            e_start: e_start as u32,
                            e_end: sc.ebuf.len() as u32,
                        });
                        wave_backups += 1;
                    } else if graph.nodes[nid as usize].proven != 0 {
                        // Unexpanded proven leftover (reused graph): exact
                        // value, no eval, no expansion needed.
                        let v = graph.nodes[nid as usize].proven as f64;
                        backup_graph(
                            &mut graph.nodes,
                            &sc.nbuf[n_start..],
                            &sc.ebuf[e_start..],
                            Leaf::Value(v),
                            leaf_mix,
                        );
                        sc.nbuf.truncate(n_start);
                        sc.ebuf.truncate(e_start);
                        wave_backups += 1;
                    } else {
                        // Solver leaf hook: an exact non-terminal proof
                        // (mate-in-1 + env-gated solve.rs extensions) skips
                        // the NN entirely and pins the NODE — proven for
                        // every parent, present and future.
                        let solved = if cfg.solver {
                            SearchState::solver_value(&graph.nodes[nid as usize].state)
                        } else {
                            None
                        };
                        match solved {
                            Some(v) => {
                                backup_graph(
                                    &mut graph.nodes,
                                    &sc.nbuf[n_start..],
                                    &sc.ebuf[e_start..],
                                    Leaf::Value(v as f64),
                                    leaf_mix,
                                );
                                // Mover-frame v == the node's own frame.
                                graph.nodes[nid as usize].proven =
                                    if v > 0.0 { 1 } else { -1 };
                                propagate_bproofs(&mut graph.nodes, &sc.nbuf[n_start..]);
                                sc.nbuf.truncate(n_start);
                                sc.ebuf.truncate(e_start);
                                wave_backups += 1;
                            }
                            None => {
                                // Fresh NN leaf: queue for this wave's batch.
                                sc.pending[nid as usize] = true;
                                sc.pending_list.push(nid);
                                if use_vl {
                                    apply_vl_graph(
                                        &mut graph.nodes,
                                        &sc.nbuf[n_start..],
                                        &sc.ebuf[e_start..],
                                        vloss,
                                    );
                                }
                                sc.leaf_states.push(graph.nodes[nid as usize].state);
                                sc.queued.push(PathRange {
                                    node: nid,
                                    n_start: n_start as u32,
                                    n_end: sc.nbuf.len() as u32,
                                    e_start: e_start as u32,
                                    e_end: sc.ebuf.len() as u32,
                                });
                                wave_backups += 1;
                            }
                        }
                    }
                }
            }
        }

        // --- One forward over the wave's fresh leaves ---------------------- //
        let results = if sc.leaf_states.is_empty() {
            Vec::new()
        } else {
            let r = batch_eval.evaluate_batch(&sc.leaf_states);
            assert_eq!(
                r.len(),
                sc.leaf_states.len(),
                "batch_eval returned {} results for {} states",
                r.len(),
                sc.leaf_states.len()
            );
            evals += r.len() as u32;
            r
        };

        // --- Batch backup: queued leaves first, then collisions ------------ //
        for (q, (priors, value)) in sc.queued.iter().zip(results.into_iter()) {
            assert!(
                !priors.is_empty(),
                "evaluator returned empty priors for a non-terminal state"
            );
            sc.qvals.push(value);
            let path = &sc.nbuf[q.n_start as usize..q.n_end as usize];
            let epath = &sc.ebuf[q.e_start as usize..q.e_end as usize];
            if use_vl {
                remove_vl_graph(&mut graph.nodes, path, epath, vloss);
            }
            graph.nodes[q.node as usize].edges = edges_from_priors(priors);
            backup_graph(&mut graph.nodes, path, epath, Leaf::Value(value as f64), leaf_mix);
        }
        for cq in &sc.collided {
            // The shared leaf was evaluated exactly once this wave; find its
            // value among the queued leaves (tree-identical linear scan).
            let mut value = 0.0f64;
            for (i, q) in sc.queued.iter().enumerate() {
                if q.node == cq.node {
                    value = sc.qvals[i] as f64;
                    break;
                }
            }
            let path = &sc.nbuf[cq.n_start as usize..cq.n_end as usize];
            let epath = &sc.ebuf[cq.e_start as usize..cq.e_end as usize];
            if use_vl {
                remove_vl_graph(&mut graph.nodes, path, epath, vloss);
            }
            backup_graph(&mut graph.nodes, path, epath, Leaf::Value(value), leaf_mix);
        }

        done += wave_backups;
    }

    // --- Assemble (identical to run_mcgs_mix's inline assembly) ------------ //
    let root_node = &graph.nodes[root_id as usize];
    let visit_counts: Vec<(usize, u32)> = root_node
        .edges
        .iter()
        .map(|e| (e.action, e.n))
        .collect();
    let mut best_action = usize::MAX;
    let mut best_visits: i64 = -1;
    for &(action, n) in &visit_counts {
        if n as i64 > best_visits {
            best_visits = n as i64;
            best_action = action;
        }
    }
    let root_q = if root_node.n == 0 {
        0.0
    } else {
        root_node.w / root_node.n as f64
    };
    // Root proven a WIN for its mover: force the proving action — the frozen
    // visit distribution may not have caught up with the proof (mirrors the
    // batched tree's post-assembly override).
    if cfg.solver && root_node.proven == 1 {
        if let Some(e) = root_node.edges.iter().find(|e| {
            e.child
                .map_or(false, |c| graph.nodes[c as usize].proven == -1)
        }) {
            best_action = e.action;
        }
    }

    let forced_counts: Vec<u32> = root_node.edges.iter().map(|e| e.forced).collect();
    let root_priors: Vec<f32> = root_node.edges.iter().map(|e| e.prior).collect();
    debug_assert_eq!(entry_visits.len(), visit_counts.len());
    debug_assert!(
        visit_counts
            .iter()
            .zip(&entry_visits)
            .all(|(&(_, n), &e)| n >= e),
        "a root edge lost visits during the search"
    );
    McgsResult {
        best_action,
        visit_counts,
        root_q,
        nodes_created,
        nodes_merged,
        evals,
        hashmap_probes,
        zobrist_collisions,
        entry_visits,
        inherited_visits,
        forced_counts,
        root_priors,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcts::{run_mcts, DEFAULT_C_PUCT};
    use crate::sample::goal_distance;
    use crate::{generate_all_moves, index_to_move, move_to_index, GameState, MoveBuf, GOAL};

    /// Deterministic dummy evaluator (same pattern as the selfgame tests):
    /// priors favor moves that shrink the mover's goal distance
    /// (`exp(-distance)`), value `0`. No libtorch, no rng.
    fn goal_biased(s: &GameState) -> (Vec<(usize, f32)>, f32) {
        let mut buf = MoveBuf::new();
        generate_all_moves(s, &mut buf);
        let mover = s.side as usize;
        let mut pairs = Vec::new();
        let mut total = 0.0f32;
        for &mv in buf.as_slice() {
            let idx = move_to_index(s, mv);
            let mut c = *s;
            c.make_move(mv);
            let d = goal_distance(c.pawn[mover], GOAL[mover], c.hblock, c.vblock).unwrap_or(81)
                as f32;
            let w = (-d).exp();
            pairs.push((idx, w));
            total += w;
        }
        for p in pairs.iter_mut() {
            p.1 /= total;
        }
        (pairs, 0.0)
    }

    // --- 1. visit conservation -------------------------------------------- //
    /// Every simulation traverses exactly one root edge (cycle stops included:
    /// the refused edge still takes the visit), so root edge visits sum to
    /// `n_simulations` — the same invariant `run_mcts` pins in
    /// `run_n_simulations_clean` / `real_visit_sum`.
    #[test]
    fn visit_conservation() {
        let res = run_mcgs(GameState::start(), &goal_biased, 200, DEFAULT_C_PUCT);
        assert_eq!(res.visit_counts.iter().map(|&(_, n)| n).sum::<u32>(), 200);
        // Root visits at least ... every sim updates the root exactly once.
        // (Root N is internal; the edge sum above is the public invariant.)
        assert!(res.best_action != usize::MAX);
    }

    // --- 2. merging happens ------------------------------------------------ //
    /// From the start position, wall commuting + pawn-step transpositions
    /// GUARANTEE merges at 800 sims. The eval saving is per-POSITION, not
    /// per-sim: a descent continues THROUGH a merged node and still expands
    /// one new node deeper, so at a fixed sim budget both searches pay ~1 eval
    /// per sim — but the TREE spends part of that budget RE-evaluating
    /// positions it has already seen (duplicates), while the graph provably
    /// never evaluates the same position twice. Both sides are pinned here
    /// with a counting evaluator keyed by exact position identity.
    #[test]
    fn merging_happens_and_saves_evals() {
        use std::cell::RefCell;
        use std::collections::HashMap;

        let sims = 800u32;

        // MCGS: count evals per unique position — every count must be 1.
        let g_counts: RefCell<HashMap<(u64, u64, u64), u32>> = RefCell::new(HashMap::new());
        let counting_graph = |s: &GameState| {
            *g_counts
                .borrow_mut()
                .entry(SearchState::tt_key(s).unwrap())
                .or_insert(0) += 1;
            goal_biased(s)
        };
        let res = run_mcgs(GameState::start(), &counting_graph, sims, DEFAULT_C_PUCT);
        assert!(
            res.nodes_merged > 0,
            "start position at {sims} sims must produce transposition merges"
        );
        // Hard cap: at most one eval per sim + the root.
        assert!(res.evals <= sims + 1, "evals {} > sims+1", res.evals);
        // The graph NEVER re-evaluates a position (the node table dedups).
        let g = g_counts.borrow();
        assert_eq!(g.values().sum::<u32>() as u32, res.evals, "eval counter drift");
        assert!(
            g.values().all(|&c| c == 1),
            "MCGS evaluated some position more than once"
        );
        // Consistency: every eval (past the root) created a node; terminal
        // creations eval nothing; a sim creates at most one node.
        assert!(
            res.evals <= res.nodes_created + 1,
            "evals {} exceed created nodes {} + root",
            res.evals,
            res.nodes_created
        );
        assert!(res.nodes_created <= sims);
        assert_eq!(res.visit_counts.iter().map(|&(_, n)| n).sum::<u32>(), sims);

        // TREE at the same budget: it MUST re-evaluate transposed positions
        // (that duplicated work is exactly what the graph merges away, so for
        // the same set of distinct positions the graph pays strictly fewer
        // evals than the tree).
        let t_counts: RefCell<HashMap<(u64, u64, u64), u32>> = RefCell::new(HashMap::new());
        let counting_tree = |s: &GameState| {
            *t_counts
                .borrow_mut()
                .entry(SearchState::tt_key(s).unwrap())
                .or_insert(0) += 1;
            goal_biased(s)
        };
        run_mcts(GameState::start(), &counting_tree, sims, DEFAULT_C_PUCT);
        let t = t_counts.borrow();
        let tree_evals: u32 = t.values().sum();
        let tree_distinct = t.len() as u32;
        assert!(
            tree_evals > tree_distinct,
            "tree at {sims} sims must have re-evaluated at least one transposition \
             ({tree_evals} evals over {tree_distinct} positions)"
        );
        println!(
            "dedup@{sims}: mcgs nodes_created={} nodes_merged={} evals={} | \
             tree evals={} distinct={} duplicated={}",
            res.nodes_created,
            res.nodes_merged,
            res.evals,
            tree_evals,
            tree_distinct,
            tree_evals - tree_distinct
        );
    }

    // --- 3. cycle termination ---------------------------------------------- //
    /// Hands-empty two-pawn position: the position graph is tiny and CYCLIC
    /// (pure pawn oscillation). Without the cycle guard this descent loops
    /// forever; with it, 2000 sims must return (a hang fails by test timeout).
    #[test]
    fn cycle_termination_hands_empty() {
        let mut s = GameState::start();
        s.walls_left = [0, 0];
        let res = run_mcgs(s, &goal_biased, 2000, DEFAULT_C_PUCT);
        assert_eq!(res.visit_counts.iter().map(|&(_, n)| n).sum::<u32>(), 2000);
        // A wall-less graph is SMALL: merges are massive by construction.
        assert!(res.nodes_merged > 0);
    }

    // --- 4. sane play ------------------------------------------------------- //
    /// With the goal-biased evaluator the chosen root move must be a legal
    /// pawn move that advances P0 toward its goal row (row 8) — the analogue
    /// of the tree's concentration tests.
    #[test]
    fn sane_play_advances_pawn() {
        let start = GameState::start();
        let res = run_mcgs(start, &goal_biased, 1000, DEFAULT_C_PUCT);
        let mv = index_to_move(&start, res.best_action)
            .expect("best_action must decode to a legal move");
        assert!(!mv.is_wall(), "goal-biased search must pick a pawn move, got {mv:?}");
        let row_before = start.pawn[0] / 9;
        let row_after = mv.dest() / 9;
        assert!(
            row_after > row_before,
            "pawn must advance toward row 8 (got r{row_before} -> r{row_after})"
        );
    }

    // --- 5. tree-agreement smoke -------------------------------------------- //
    /// Near-terminal position (P0 one step from its goal): the graph and the
    /// tree must both find the mate — same winning action at 200 sims. Same
    /// setup as mcts.rs `real_immediate_win_concentration` (south step from
    /// cell 67 lands on 76 = row 8; spatial action index == destination cell).
    #[test]
    fn tree_agreement_on_mate_in_one() {
        let start = GameState::with_pawns(67, 13, 0);
        assert!(!start.is_terminal());
        let graph = run_mcgs(start, &goal_biased, 200, DEFAULT_C_PUCT);
        let tree = run_mcts(start, &goal_biased, 200, DEFAULT_C_PUCT);
        assert_eq!(graph.best_action, 76, "MCGS must find the winning step");
        assert_eq!(tree.best_action, 76, "tree must find the winning step");
        assert_eq!(graph.best_action, tree.best_action);
        // The mate makes the root good for the side to move: MCGS root_q is
        // self-framed, so it must be positive here.
        assert!(graph.root_q > 0.0, "winning root must have positive self-framed q");
    }

    // --- determinism (house-style bonus guard) ------------------------------ //
    /// No rng anywhere: two identical calls must agree exactly.
    #[test]
    fn determinism() {
        let a = run_mcgs(GameState::start(), &goal_biased, 300, DEFAULT_C_PUCT);
        let b = run_mcgs(GameState::start(), &goal_biased, 300, DEFAULT_C_PUCT);
        assert_eq!(a.visit_counts, b.visit_counts);
        assert_eq!(a.best_action, b.best_action);
        assert_eq!(a.nodes_created, b.nodes_created);
        assert_eq!(a.nodes_merged, b.nodes_merged);
        assert_eq!(a.evals, b.evals);
        assert_eq!(a.root_q, b.root_q);
    }

    // --- guards mirror run_mcts --------------------------------------------- //
    #[test]
    #[should_panic(expected = "terminal state")]
    fn terminal_root_panics() {
        let s = GameState::with_pawns(72, 76, 0); // P0 already on row 8
        run_mcgs(s, &goal_biased, 10, DEFAULT_C_PUCT);
    }

    #[test]
    #[should_panic(expected = "n_simulations must be >= 1")]
    fn zero_sims_panics() {
        run_mcgs(GameState::start(), &goal_biased, 0, DEFAULT_C_PUCT);
    }

    // ===================================================================== //
    // BATCHED GRAPH SEARCH TESTS
    // ===================================================================== //

    /// [`goal_biased`] lifted to the batch contract (same pattern as the
    /// mcts tests' `gs_batch_eval`).
    fn goal_biased_batch(states: &[GameState]) -> Vec<(Vec<(usize, f32)>, f32)> {
        states.iter().map(goal_biased).collect()
    }

    type BE = fn(&[GameState]) -> Vec<(Vec<(usize, f32)>, f32)>;

    /// The identity anchor: at `batch_l == 1` (VL gated off) the batched
    /// graph search must be STEP-IDENTICAL to [`run_mcgs_mix`] at the same
    /// `leaf_mix` — every `McgsResult` field equal, `root_q` bit-for-bit —
    /// across positions (cyclic hands-empty included), mixes, and budgets.
    #[test]
    fn batched_batch1_identical_to_sequential_mix() {
        let mut positions = vec![GameState::start(), GameState::with_pawns(67, 13, 0)];
        let mut hands_empty = GameState::start();
        hands_empty.walls_left = [0, 0];
        positions.push(hands_empty);
        let mut rng = crate::Rng::new(0x00B1_B2B3);
        for k in 0..2u32 {
            let mut s = crate::random_state(&mut rng, 8 + k * 7);
            let mut guard = 0;
            while s.is_terminal() && guard < 50 {
                s = crate::random_state(&mut rng, 8 + k * 7);
                guard += 1;
            }
            if !s.is_terminal() {
                positions.push(s);
            }
        }
        for (si, s) in positions.iter().enumerate() {
            for &leaf_mix in &[0.0f64, 0.5, 1.0] {
                for &sims in &[1u32, 33, 200] {
                    let seq = run_mcgs_mix(*s, &goal_biased, sims, DEFAULT_C_PUCT, leaf_mix);
                    let mut cfg = McgsBatchedConfig::sequential();
                    cfg.leaf_mix = leaf_mix;
                    let bat = run_mcgs_batched(
                        *s,
                        &(goal_biased_batch as BE),
                        sims,
                        DEFAULT_C_PUCT,
                        cfg,
                    );
                    let ctx = format!("pos {si} mix {leaf_mix} sims {sims}");
                    assert_eq!(bat.visit_counts, seq.visit_counts, "{ctx}: visit_counts");
                    assert_eq!(bat.best_action, seq.best_action, "{ctx}: best_action");
                    assert_eq!(bat.evals, seq.evals, "{ctx}: evals");
                    assert_eq!(bat.nodes_created, seq.nodes_created, "{ctx}: nodes_created");
                    assert_eq!(bat.nodes_merged, seq.nodes_merged, "{ctx}: nodes_merged");
                    assert_eq!(
                        bat.root_q.to_bits(),
                        seq.root_q.to_bits(),
                        "{ctx}: root_q ({} vs {})",
                        bat.root_q,
                        seq.root_q
                    );
                }
            }
        }
    }

    /// Visit conservation at `batch_l == 8`: every descent (queued, collided,
    /// terminal, cycle-stopped) traverses exactly one root edge, so root edge
    /// visits sum to `n_simulations` — and with early stop ON the shortfall
    /// is exactly the unspent budget on a decided position (same argmax,
    /// strictly fewer sims — the tree's `smart_pruning` contract).
    #[test]
    fn batched_visit_conservation_batch8() {
        let res = run_mcgs_batched(
            GameState::start(),
            &(goal_biased_batch as BE),
            500,
            DEFAULT_C_PUCT,
            McgsBatchedConfig::new(8),
        );
        assert_eq!(res.visit_counts.iter().map(|&(_, n)| n).sum::<u32>(), 500);

        // Cyclic hands-empty graph: conservation must survive cycle stops.
        let mut he = GameState::start();
        he.walls_left = [0, 0];
        let res2 = run_mcgs_batched(
            he,
            &(goal_biased_batch as BE),
            1000,
            DEFAULT_C_PUCT,
            McgsBatchedConfig::new(8),
        );
        assert_eq!(res2.visit_counts.iter().map(|&(_, n)| n).sum::<u32>(), 1000);
        assert!(res2.nodes_merged > 0);

        // Early stop: decided position -> same argmax, fewer spent sims.
        let mate = GameState::with_pawns(67, 13, 0);
        let full = run_mcgs_batched(
            mate,
            &(goal_biased_batch as BE),
            600,
            DEFAULT_C_PUCT,
            McgsBatchedConfig::new(8),
        );
        let pruned = run_mcgs_batched(
            mate,
            &(goal_biased_batch as BE),
            600,
            DEFAULT_C_PUCT,
            McgsBatchedConfig::new_early_stop(8),
        );
        assert_eq!(pruned.best_action, full.best_action, "argmax must be identical");
        let full_sum: u32 = full.visit_counts.iter().map(|&(_, n)| n).sum();
        let pruned_sum: u32 = pruned.visit_counts.iter().map(|&(_, n)| n).sum();
        assert_eq!(full_sum, 600);
        assert!(
            pruned_sum < full_sum,
            "early stop should spend fewer sims on a decided position ({pruned_sum} vs {full_sum})"
        );
    }

    /// Wave collisions at `batch_l == 16` on the transposition-heaviest board
    /// (hands-empty pawns-only): a counting evaluator proves NO position is
    /// ever evaluated twice — intra-wave transposition collisions get one
    /// eval shared across their colliding paths — and the search terminates
    /// with full visit conservation.
    #[test]
    fn wave_collision_one_eval_per_position_batch16() {
        use std::cell::RefCell;
        use std::collections::HashMap as Map;
        let mut s = GameState::start();
        s.walls_left = [0, 0];
        let counts: RefCell<Map<(u64, u64, u64), u32>> = RefCell::new(Map::new());
        let be = |states: &[GameState]| {
            for st in states {
                *counts
                    .borrow_mut()
                    .entry(SearchState::tt_key(st).unwrap())
                    .or_insert(0) += 1;
            }
            states.iter().map(goal_biased).collect::<Vec<_>>()
        };
        let sims = 2000u32;
        let res = run_mcgs_batched(s, &be, sims, DEFAULT_C_PUCT, McgsBatchedConfig::new(16));
        assert_eq!(res.visit_counts.iter().map(|&(_, n)| n).sum::<u32>(), sims);
        let c = counts.borrow();
        assert_eq!(c.values().sum::<u32>(), res.evals, "eval counter drift");
        assert!(
            c.values().all(|&k| k == 1),
            "a position was evaluated more than once in one run"
        );
        assert!(res.nodes_merged > 0, "hands-empty must transpose heavily");
        println!(
            "wave-collision@16: sims={} evals={} created={} merged={}",
            sims, res.evals, res.nodes_created, res.nodes_merged
        );
    }

    /// Solver pin: on a mate-in-1 the first descent reaches the terminal,
    /// the proof propagates to the root (any child proven-loss-for-its-mover
    /// -> root proven win), and every later wave breaks immediately — near
    /// zero evals, the proving action forced, decisive root_q.
    #[test]
    fn solver_pins_mate_in_one() {
        let start = GameState::with_pawns(67, 13, 0); // south step to 76 wins
        let mut cfg = McgsBatchedConfig::new(8);
        cfg.solver = true;
        let res = run_mcgs_batched(start, &(goal_biased_batch as BE), 400, DEFAULT_C_PUCT, cfg);
        assert_eq!(res.best_action, 76, "must return the proving action");
        assert!(
            res.evals <= 2,
            "root proven immediately; evals must be near zero (got {})",
            res.evals
        );
        let spent: u32 = res.visit_counts.iter().map(|&(_, n)| n).sum();
        assert!(
            spent < 400,
            "proven root must end the search early (spent {spent})"
        );
        assert!(res.root_q > 0.9, "proven win must dominate root_q, got {}", res.root_q);
    }

    /// Graph reuse across moves: after a search, searching the PLAYED CHILD's
    /// position on the same graph (a) starts from that node's inherited
    /// visits, (b) accumulates >= the effective visits of an equal-budget
    /// fresh search, and (c) calls STRICTLY fewer evals (root eval skipped +
    /// node-table hits replace NN calls).
    #[test]
    fn graph_reuse_inherits_and_saves_evals() {
        let start = GameState::start();
        let n1 = 1600u32; // deep first search -> a well-developed played child
        let n = 400u32; // equal-budget comparison pair
        let cfg = McgsBatchedConfig::new(8);
        let mut g = McgsGraph::new();
        let r1 = run_mcgs_batched_reused(
            &mut g,
            start,
            &(goal_biased_batch as BE),
            n1,
            DEFAULT_C_PUCT,
            cfg,
        );
        assert_eq!(r1.visit_counts.iter().map(|&(_, v)| v).sum::<u32>(), n1);

        let mv = index_to_move(&start, r1.best_action).expect("legal best action");
        let mut next = start;
        next.make_move(mv);

        let inherited = g.visits(&next).expect("played child must be in the graph");
        assert!(inherited > 0, "second search must START with inherited visits");

        let r2 = run_mcgs_batched_reused(
            &mut g,
            next,
            &(goal_biased_batch as BE),
            n,
            DEFAULT_C_PUCT,
            cfg,
        );
        let fresh = run_mcgs_batched(next, &(goal_biased_batch as BE), n, DEFAULT_C_PUCT, cfg);
        let reused_sum: u32 = r2.visit_counts.iter().map(|&(_, v)| v).sum();
        let fresh_sum: u32 = fresh.visit_counts.iter().map(|&(_, v)| v).sum();
        assert_eq!(fresh_sum, n);
        assert!(
            reused_sum > fresh_sum,
            "reused root must carry inherited edge visits on top of the budget \
             ({reused_sum} vs {fresh_sum})"
        );
        assert!(
            r2.evals < fresh.evals,
            "reuse must call strictly fewer evals ({} vs {})",
            r2.evals,
            fresh.evals
        );
        println!(
            "reuse: inherited_node_visits={} reused_edge_sum={} reused_evals={} fresh_evals={}",
            inherited, reused_sum, r2.evals, fresh.evals
        );
    }

    /// No rng anywhere in the batched path either: identical inputs (fresh
    /// and reused, all config variants) must agree exactly, twice.
    #[test]
    fn batched_determinism() {
        let mut solver_cfg = McgsBatchedConfig::new(8);
        solver_cfg.solver = true;
        let cfgs = [
            McgsBatchedConfig::new(8),
            McgsBatchedConfig::new_early_stop(8),
            solver_cfg,
            McgsBatchedConfig::sequential(),
        ];
        for (ci, cfg) in cfgs.iter().enumerate() {
            let a = run_mcgs_batched(
                GameState::start(),
                &(goal_biased_batch as BE),
                300,
                DEFAULT_C_PUCT,
                *cfg,
            );
            let b = run_mcgs_batched(
                GameState::start(),
                &(goal_biased_batch as BE),
                300,
                DEFAULT_C_PUCT,
                *cfg,
            );
            assert_eq!(a.visit_counts, b.visit_counts, "cfg {ci}: visit_counts");
            assert_eq!(a.best_action, b.best_action, "cfg {ci}: best_action");
            assert_eq!(a.nodes_created, b.nodes_created, "cfg {ci}: nodes_created");
            assert_eq!(a.nodes_merged, b.nodes_merged, "cfg {ci}: nodes_merged");
            assert_eq!(a.evals, b.evals, "cfg {ci}: evals");
            assert_eq!(a.root_q.to_bits(), b.root_q.to_bits(), "cfg {ci}: root_q");
        }

        // Reused two-ply sequence: bit-identical across independent replays.
        let replay = || {
            let start = GameState::start();
            let mut g = McgsGraph::new();
            let r1 = run_mcgs_batched_reused(
                &mut g,
                start,
                &(goal_biased_batch as BE),
                300,
                DEFAULT_C_PUCT,
                McgsBatchedConfig::new(8),
            );
            let mv = index_to_move(&start, r1.best_action).unwrap();
            let mut next = start;
            next.make_move(mv);
            run_mcgs_batched_reused(
                &mut g,
                next,
                &(goal_biased_batch as BE),
                300,
                DEFAULT_C_PUCT,
                McgsBatchedConfig::new(8),
            )
        };
        let a = replay();
        let b = replay();
        assert_eq!(a.visit_counts, b.visit_counts, "reused replay: visit_counts");
        assert_eq!(a.best_action, b.best_action, "reused replay: best_action");
        assert_eq!(a.evals, b.evals, "reused replay: evals");
        assert_eq!(a.root_q.to_bits(), b.root_q.to_bits(), "reused replay: root_q");
    }

    // ===================================================================== //
    // ITEM G PORTS: root noise, forced playouts, root restriction,
    // edge memoization, incremental zobrist.
    // ===================================================================== //

    /// ROOT NOISE INVARIANT (spec G.5): `apply_root_noise_mcgs` may touch
    /// nothing but `Edge::prior`. Node `n`/`w`, every edge's `n`/`q_sum`, and
    /// `edge_total` must survive untouched, and the priors must stay a
    /// distribution (they arrive normalized; the blend of two simplex points
    /// is a simplex point).
    #[test]
    fn mcgs_root_noise_preserves_stats() {
        let start = GameState::start();
        let cfg = McgsBatchedConfig::new(8);
        let mut g = McgsGraph::new();
        // Develop the root so there are real stats to preserve.
        run_mcgs_batched_reused(&mut g, start, &(goal_biased_batch as BE), 300, DEFAULT_C_PUCT, cfg);
        let rid = g.lookup(&start).expect("root must be in the graph");
        let before: Vec<(u32, f64)> = g.nodes[rid as usize]
            .edges
            .iter()
            .map(|e| (e.n, e.q_sum))
            .collect();
        let (bn, bw, bt) = {
            let n = &g.nodes[rid as usize];
            (n.n, n.w, n.edge_total)
        };
        let noise = crate::selfplay::RootNoise { alpha: 0.3, epsilon: 0.25 };
        let mut rng = crate::Rng::new(0xD1CE_0001);
        apply_root_noise_mcgs(&mut g.nodes, rid, &noise, &mut rng);
        let after: Vec<(u32, f64)> = g.nodes[rid as usize]
            .edges
            .iter()
            .map(|e| (e.n, e.q_sum))
            .collect();
        assert_eq!(before, after, "noise must not touch edge n / q_sum");
        let n = &g.nodes[rid as usize];
        assert_eq!((n.n, n.w.to_bits(), n.edge_total), (bn, bw.to_bits(), bt));
        let psum: f32 = n.edges.iter().map(|e| e.prior).sum();
        assert!(
            (psum - 1.0).abs() < 1e-5,
            "noised priors must still sum to 1 (got {psum})"
        );
        // eps == 0 must be a bit-exact no-op (the tree's contract).
        let priors0: Vec<u32> = n.edges.iter().map(|e| e.prior.to_bits()).collect();
        let zero = crate::selfplay::RootNoise { alpha: 0.3, epsilon: 0.0 };
        let mut rng2 = crate::Rng::new(7);
        apply_root_noise_mcgs(&mut g.nodes, rid, &zero, &mut rng2);
        let priors1: Vec<u32> = g.nodes[rid as usize]
            .edges
            .iter()
            .map(|e| e.prior.to_bits())
            .collect();
        assert_eq!(priors0, priors1, "epsilon == 0 must reproduce priors bit-exactly");
    }

    /// FORCED PLAYOUT COUNTS ARE EXACT (item F(3), written into the graph from
    /// day one): every firing of the forced branch is recorded on its edge, so
    /// each edge's forced count never exceeds its own visits and the total
    /// never exceeds the sim budget.
    #[test]
    fn mcgs_forced_counts_are_exact() {
        let mut cfg = McgsBatchedConfig::new(1); // batch 1: 1 descent == 1 root edge
        cfg.forced_k = 2.0;
        let noise = crate::selfplay::RootNoise { alpha: 0.3, epsilon: 0.25 };
        let mut rng = crate::Rng::new(0xFEED_0001);
        let res = run_mcgs_batched_with_noise(
            GameState::start(),
            &(goal_biased_batch as BE),
            512,
            DEFAULT_C_PUCT,
            cfg,
            &noise,
            &mut rng,
        );
        let total_forced: u32 = res.forced_counts.iter().sum();
        assert!(total_forced > 0, "forced_k = 2.0 must actually force something");
        assert_eq!(res.forced_counts.len(), res.visit_counts.len());
        for (i, (&(a, n), &f)) in res.visit_counts.iter().zip(&res.forced_counts).enumerate() {
            assert!(
                f <= n,
                "edge {i} (action {a}) forced {f} times but only visited {n}"
            );
        }
        // Every sim is one root-edge visit; forced sims are a subset.
        assert_eq!(res.visit_counts.iter().map(|&(_, n)| n).sum::<u32>(), 512);
        assert!(total_forced <= 512);
        println!("mcgs forced: total_forced={total_forced} of 512 sims");
    }

    /// PRUNING ACTUALLY PRUNES, AND WITH NO FRACTIONAL SURVIVORS (item F).
    /// The tree's bug was an integer visit count minus a REAL quota kept at
    /// `> 0.0`, leaving ~81 actions/row holding 0.8% of the mass. Here the
    /// subtrahend is an integer count and anything under 1 is dropped, so the
    /// pruned target's support must be strictly smaller than the raw one and
    /// stay in the pre-regression band.
    #[test]
    fn mcgs_pruning_shrinks_support_no_fractional_survivors() {
        let mut cfg = McgsBatchedConfig::new(8);
        cfg.forced_k = 2.0;
        let noise = crate::selfplay::RootNoise { alpha: 0.3, epsilon: 0.25 };
        let mut rng = crate::Rng::new(0x5EED_0042);
        let res = run_mcgs_batched_with_noise(
            GameState::start(),
            &(goal_biased_batch as BE),
            512,
            DEFAULT_C_PUCT,
            cfg,
            &noise,
            &mut rng,
        );
        let raw = res.policy();
        let pruned = res.policy_pruned(2.0);
        let raw_support = raw.iter().filter(|&&(_, p)| p > 0.0).count();
        let pruned_support = pruned.iter().filter(|&&(_, p)| p > 0.0).count();
        assert!(
            pruned_support < raw_support,
            "pruning must remove forced-only actions ({pruned_support} vs {raw_support})"
        );
        // Every surviving weight must correspond to an integer `kept >= 1`.
        let new: Vec<u32> = res.new_counts();
        let sum: f32 = pruned.iter().map(|&(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-5, "pruned policy must normalize");
        let mut best_i = 0usize;
        for i in 1..new.len() {
            if new[i] > new[best_i] {
                best_i = i;
            }
        }
        for &(a, _) in &pruned {
            let i = res.visit_counts.iter().position(|&(aa, _)| aa == a).unwrap();
            let kept = if i == best_i {
                new[i]
            } else {
                new[i].saturating_sub(res.forced_counts[i])
            };
            assert!(
                kept >= 1,
                "action {a} survived with kept = {kept} (< 1 == a fractional survivor)"
            );
        }
        // An action whose EVERY visit was forced contributes nothing the search
        // chose on its own — it must be gone entirely.
        for (i, &(a, _)) in res.visit_counts.iter().enumerate() {
            if i != best_i && new[i] > 0 && new[i] == res.forced_counts[i] {
                assert!(
                    !pruned.iter().any(|&(aa, _)| aa == a),
                    "action {a} was pure-forced ({} visits, {} forced) but survived",
                    new[i],
                    res.forced_counts[i]
                );
            }
        }

        // THE REGRESSION STATEMENT (data_audit finding 8). Replay the TREE's
        // rule on this same search — real-valued quota `sqrt(k*P*N)` over the
        // accumulated total, survivors kept at `> 0.0` — and show (a) it keeps
        // survivors holding `kept in (0,1)`, which is the exact mechanism
        // behind the measured 36 -> 101 support explosion, and (b) our integer
        // rule's support is never larger.
        //
        // NOTE the absolute numbers here are NOT data_audit's "36 +/- 10": that
        // band was measured with the real net, whose root priors concentrate on
        // a handful of moves. This test's `exp(-distance)` dummy gives all ~131
        // root actions a comparable noised prior, so forcing touches the entire
        // move set by construction. The MECHANISM is what is under test.
        let total_acc: u32 = res.visit_counts.iter().map(|&(_, n)| n).sum();
        let mut tree_support = 0usize;
        let mut fractional = 0usize;
        for (i, &(_, n)) in res.visit_counts.iter().enumerate() {
            if i == best_i {
                tree_support += 1;
                continue;
            }
            let quota = (2.0f32 * res.root_priors[i] * total_acc as f32).sqrt();
            let kept = (n as f32 - quota).max(0.0);
            if kept > 0.0 {
                tree_support += 1;
                if kept < 1.0 {
                    fractional += 1;
                }
            }
        }
        assert!(
            fractional > 0,
            "the tree's real-valued rule must exhibit fractional survivors here, \
             otherwise this test is not exercising the defect"
        );
        assert!(
            pruned_support <= tree_support,
            "the integer rule must never keep MORE than the real-valued one \
             ({pruned_support} vs {tree_support})"
        );
        println!(
            "mcgs prune: raw={raw_support} ours={pruned_support} tree-rule={tree_support} \
             (of which {fractional} held kept in (0,1))"
        );
    }

    /// POLICY DENOMINATOR (item F / data_audit finding 7). Two claims:
    /// 1. on a FRESH root `entry_visits` is all-zero, so `policy()` is
    ///    bit-identical to the naive `n / Sum n` — the regression firewall;
    /// 2. on a REUSED graph the accumulated total is inflated, and `policy()`
    ///    normalizes over exactly `n_simulations`, not the inflated number.
    #[test]
    fn mcgs_policy_denominator_is_this_searchs_sims() {
        let start = GameState::start();
        let cfg = McgsBatchedConfig::new(8);

        // (1) fresh root: identical to the naive normalization.
        let fresh = run_mcgs_batched(start, &(goal_biased_batch as BE), 400, DEFAULT_C_PUCT, cfg);
        assert_eq!(fresh.inherited_visits, 0);
        let total: u32 = fresh.visit_counts.iter().map(|&(_, n)| n).sum();
        let naive: Vec<(usize, f32)> = fresh
            .visit_counts
            .iter()
            .map(|&(a, n)| (a, n as f32 / total as f32))
            .collect();
        let got = fresh.policy();
        assert_eq!(naive.len(), got.len());
        for (x, y) in naive.iter().zip(&got) {
            assert_eq!(x.0, y.0);
            assert_eq!(x.1.to_bits(), y.1.to_bits(), "fresh policy must be bit-identical");
        }
        assert_eq!(fresh.new_visits(), 400);

        // (2) reused graph over a played line: the denominator stays honest.
        let mut g = McgsGraph::new();
        let mut state = start;
        let mut inflated_plies = 0;
        for ply in 0..8 {
            let r = run_mcgs_batched_reused(
                &mut g,
                state,
                &(goal_biased_batch as BE),
                400,
                DEFAULT_C_PUCT,
                cfg,
            );
            let acc: u32 = r.visit_counts.iter().map(|&(_, n)| n).sum();
            assert_eq!(
                r.new_visits(),
                400,
                "ply {ply}: this search performed 400 root backups, denominator must be 400 \
                 (accumulated was {acc}, inherited {})",
                r.inherited_visits
            );
            let p = r.policy();
            let psum: f32 = p.iter().map(|&(_, w)| w).sum();
            assert!((psum - 1.0).abs() < 1e-5);
            // Every weight must be an exact multiple of 1/400 (integer numerator).
            for &(a, w) in &p {
                let num = w * 400.0;
                assert!(
                    (num - num.round()).abs() < 1e-3,
                    "action {a} weight {w} is not k/400 => the denominator is not 400"
                );
            }
            if acc > 400 {
                inflated_plies += 1;
            }
            let mv = index_to_move(&state, r.best_action).expect("legal");
            state.make_move(mv);
            if state.is_terminal() {
                break;
            }
        }
        assert!(
            inflated_plies > 0,
            "graph reuse must actually inflate the accumulated root total at least once \
             (otherwise this test proves nothing)"
        );
        println!("mcgs denominator: {inflated_plies} plies had an inflated accumulated total");
    }

    /// FORCED COUNTS ARE ZEROED AT SEARCH ENTRY (item F: "extract_subtree must
    /// zero `forced`, otherwise the bug re-enters through reuse" — the graph
    /// analogue is the re-rooted node). Two searches on the same graph from the
    /// same root must not accumulate each other's forcing.
    #[test]
    fn mcgs_forced_counts_reset_between_searches() {
        let start = GameState::start();
        let mut cfg = McgsBatchedConfig::new(1);
        cfg.forced_k = 2.0;
        let noise = crate::selfplay::RootNoise { alpha: 0.3, epsilon: 0.25 };
        let mut g = McgsGraph::new();
        let mut rng = crate::Rng::new(11);
        let r1 = run_mcgs_batched_full(
            &mut g, start, &(goal_biased_batch as BE), 256, DEFAULT_C_PUCT, cfg,
            Some(&noise), Some(&mut rng), None,
        );
        let r2 = run_mcgs_batched_full(
            &mut g, start, &(goal_biased_batch as BE), 256, DEFAULT_C_PUCT, cfg,
            Some(&noise), Some(&mut rng), None,
        );
        let f1: u32 = r1.forced_counts.iter().sum();
        let f2: u32 = r2.forced_counts.iter().sum();
        assert!(f1 > 0 && f2 > 0);
        assert_eq!(r2.inherited_visits, 256, "second search inherits the first's sims");
        assert!(
            f2 <= 256,
            "second search's forced counts ({f2}) must count only its own 256 sims"
        );
        // And the pruned target must never subtract more than this search's visits.
        for (&(a, _), (&f, n)) in r2
            .visit_counts
            .iter()
            .zip(r2.forced_counts.iter().zip(r2.new_counts()))
        {
            assert!(f <= n, "action {a}: forced {f} > new visits {n}");
        }
        println!("mcgs forced reset: search1={f1} search2={f2}");
    }

    /// ROOT RESTRICTION (Gumbel / item C's endgame filter): with a mask, only
    /// allowed actions may take root visits, and an all-true mask is a no-op.
    #[test]
    fn mcgs_root_allowed_restricts_root_only() {
        let start = GameState::start();
        let cfg = McgsBatchedConfig::new(8);
        let plain = run_mcgs_batched(start, &(goal_biased_batch as BE), 300, DEFAULT_C_PUCT, cfg);

        // All-true mask == unrestricted, bit-for-bit.
        let all = vec![true; crate::ACTION_COUNT];
        let mut g0 = McgsGraph::new();
        let full = run_mcgs_batched_full(
            &mut g0, start, &(goal_biased_batch as BE), 300, DEFAULT_C_PUCT, cfg,
            None, None, Some(&all),
        );
        assert_eq!(full.visit_counts, plain.visit_counts, "all-true mask must be a no-op");
        assert_eq!(full.root_q.to_bits(), plain.root_q.to_bits());

        // Restrict to the two lowest-index legal root actions.
        let legal: Vec<usize> = plain.visit_counts.iter().map(|&(a, _)| a).collect();
        assert!(legal.len() > 2);
        let keep = [legal[0], legal[1]];
        let mut mask = vec![false; crate::ACTION_COUNT];
        for &a in &keep {
            mask[a] = true;
        }
        let mut g1 = McgsGraph::new();
        let res = run_mcgs_batched_full(
            &mut g1, start, &(goal_biased_batch as BE), 300, DEFAULT_C_PUCT, cfg,
            None, None, Some(&mask),
        );
        for &(a, n) in &res.visit_counts {
            if !keep.contains(&a) {
                assert_eq!(n, 0, "masked-out action {a} took {n} root visits");
            }
        }
        assert_eq!(res.visit_counts.iter().map(|&(_, n)| n).sum::<u32>(), 300);
        assert!(keep.contains(&res.best_action));
    }

    /// EDGE MEMOIZATION (item G.2): the node table is probed exactly once per
    /// edge that ever gets traversed, plus once for the root — NOT once per
    /// descent step. This is the measurement that says the memoization works,
    /// rather than assuming it from the `Option<u32>`.
    #[test]
    fn hashmap_probes_equal_edges_resolved() {
        for &sims in &[64u32, 512, 2000] {
            let mut s = GameState::start();
            s.walls_left = [0, 0]; // transposition-heaviest board
            let mut g = McgsGraph::new();
            let res = run_mcgs_batched_reused(
                &mut g,
                s,
                &(goal_biased_batch as BE),
                sims,
                DEFAULT_C_PUCT,
                McgsBatchedConfig::new(8),
            );
            let resolved: u32 = g
                .nodes
                .iter()
                .map(|n| n.edges.iter().filter(|e| e.child.is_some()).count() as u32)
                .sum();
            assert_eq!(
                res.hashmap_probes,
                resolved + 1,
                "sims {sims}: {} probes for {resolved} resolved edges + 1 root",
                res.hashmap_probes
            );
            // Every probe either merged or created — nothing else touches the
            // table. (A descent that merges into an already-expanded node keeps
            // descending, so ONE sim can resolve several edges; the bound is
            // per-edge, not per-sim. That is what makes `resolved + 1` the
            // complete claim rather than `sims + 1`.)
            assert_eq!(
                res.hashmap_probes,
                res.nodes_created + res.nodes_merged + 1,
                "sims {sims}: probes must equal created + merged + root"
            );
            assert_eq!(res.zobrist_collisions, 0, "sims {sims}: zobrist collision");
            println!(
                "probes@{sims}: {} (resolved edges {resolved}, merged {})",
                res.hashmap_probes, res.nodes_merged
            );
        }
    }

    /// Every node's stored Zobrist key (advanced incrementally down descents)
    /// must equal the from-scratch key of its stored state, and the node table
    /// must map each key to the node that owns it.
    #[test]
    fn graph_zobrist_keys_match_scratch() {
        let mut g = McgsGraph::new();
        let mut state = GameState::start();
        for _ in 0..6 {
            let r = run_mcgs_batched_reused(
                &mut g,
                state,
                &(goal_biased_batch as BE),
                400,
                DEFAULT_C_PUCT,
                McgsBatchedConfig::new(8),
            );
            let mv = index_to_move(&state, r.best_action).expect("legal");
            state.make_move(mv);
            if state.is_terminal() {
                break;
            }
        }
        assert!(g.len() > 500, "need a substantial arena, got {}", g.len());
        for (i, n) in g.nodes.iter().enumerate() {
            assert_eq!(
                n.zkey,
                crate::zobrist::zobrist_key(&n.state),
                "node {i}: incremental zobrist drifted"
            );
            assert_eq!(
                n.fullkey,
                SearchState::tt_key(&n.state).unwrap(),
                "node {i}: stored full key drifted"
            );
        }
        for (&k, &id) in g.table.iter() {
            assert_eq!(g.nodes[id as usize].zkey, k, "table key != node key");
        }
        println!("graph zobrist: {} nodes verified", g.len());
    }

    /// The graph must never merge two DIFFERENT positions: every node's full
    /// key is unique across the arena (a merge failure shows up here even if
    /// the 64-bit keys happened to agree).
    #[test]
    fn graph_nodes_are_distinct_positions() {
        let mut s = GameState::start();
        s.walls_left = [0, 0];
        let mut g = McgsGraph::new();
        run_mcgs_batched_reused(
            &mut g,
            s,
            &(goal_biased_batch as BE),
            3000,
            DEFAULT_C_PUCT,
            McgsBatchedConfig::new(8),
        );
        let mut keys: Vec<(u64, u64, u64)> = g.nodes.iter().map(|n| n.fullkey).collect();
        let n = keys.len();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), n, "the arena holds duplicate positions");
    }
}
