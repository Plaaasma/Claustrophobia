"""Tests for the Phase 3.1/3.2 MCTS core: PUCT selection + the search loop.

Runs two ways:

  * under pytest:        ``pytest python/tests/test_mcts.py``
  * standalone (no deps): ``python python/tests/test_mcts.py``

The standalone ``__main__`` runner discovers every ``test_*`` function in this
module, executes it, and prints a PASS/FAIL/SKIP summary — so the suite works on
a machine without pytest installed.

Scope. Two layers:

  * Phase 3.1 (tests 1-13, ``test_handcrafted_exact_winner`` ... ) — the
    *engine-free, network-free* PUCT core. Each builds a STATIC tree with
    hand-crafted N/W/P stats and asserts which child the PUCT rule selects.
  * Phase 3.2 (``test_loop_*`` / ``test_run_*`` below) — the full
    select -> expand -> evaluate -> backup simulation loop in :func:`run_mcts`,
    driven by tiny hand-built TOY games (``_ToyState``) and a uniform stub
    evaluator. Expected values (especially the negamax backup signs) are
    hand-traced in the comments, matching the 3.1 style.

The PURE-PYTHON core (only ``math``) carries NO torch / numpy / engine import,
so the loop is verifiable in complete isolation. The handful of network-
integration tests (``make_network_evaluator`` + a real ``InferenceWrapper``) are
torch-guarded: they SKIP gracefully when torch is absent — both under pytest and
in the standalone runner — exactly like ``test_inference.py``'s CUDA tests.
"""

from __future__ import annotations

import math
import os
import sys

# Make `quoridor_az` importable whether pytest is launched from the repo root,
# from python/, or the file is run directly: prepend the package's parent dir.
_PYTHON_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

from quoridor_az.mcts import (  # noqa: E402
    DEFAULT_C_PUCT,
    EPS,
    Node,
    SearchResult,
    make_network_evaluator,
    puct_score,
    run_mcts,
)

# torch is OPTIONAL here (the 3.2 core is pure-python). Only the network-
# integration tests need it; everything else must import and run without it.
try:
    import torch  # noqa: E402
    _HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised only without torch installed
    _HAS_TORCH = False

# pytest is optional (the suite also runs standalone via __main__). When present
# we use its real skip mechanism for the torch tests so a torch-less runner
# reports SKIP — not a silent PASS that fakes coverage. The string-return path
# below still drives the standalone runner.
try:
    import pytest as _pytest  # noqa: E402
except ImportError:  # pragma: no cover - exercised only without pytest installed
    _pytest = None


def _skipif_no_torch(fn):
    """Mark a torch test skipped under pytest when torch is absent (no-op else)."""
    if _pytest is not None:
        return _pytest.mark.skipif(not _HAS_TORCH, reason="torch not available")(fn)
    return fn


# --------------------------------------------------------------------------- #
# Helpers.
# --------------------------------------------------------------------------- #
def _node_with_children(specs) -> Node:
    """Build a static parent whose children carry hand-crafted N/W/P.

    ``specs`` maps ``action -> (prior, visit_count, value_sum)``. Children are
    set directly (not via ``expand``, which only seeds priors) because a static
    tree needs arbitrary N/W. Insertion order follows ``specs`` iteration so a
    test can deliberately insert out of action-index order to probe tie-break
    independence from dict order.
    """
    parent = Node()
    for action, (p, n, w) in specs.items():
        parent.children[action] = Node(prior=p, visit_count=n, value_sum=w)
    return parent


def _manual_puct(prior, n, w, total, c_puct) -> float:
    """Reference PUCT computed straight from the paper formula, by hand.

    Mirrors the spec: Q = W/N (0 when N==0), U = c*P*sqrt(total+EPS)/(1+N).
    Independent of the implementation so tests can cross-check the impl output.
    """
    q = w / n if n > 0 else 0.0
    u = c_puct * prior * math.sqrt(total + EPS) / (1 + n)
    return q + u


# --------------------------------------------------------------------------- #
# 1. Hand-crafted stats: exact expected winner by manual PUCT arithmetic.
# --------------------------------------------------------------------------- #
def test_handcrafted_exact_winner():
    # children (action: prior, N, W):
    #   0: P=0.2, N=10, W=8.0  -> Q=0.80
    #   1: P=0.5, N=5,  W=1.0  -> Q=0.20
    #   2: P=0.3, N=1,  W=0.0  -> Q=0.00
    # total = 10+5+1 = 16 ; sqrt(16 + 1e-8) ~= 4.0 ; c_puct = 1.0
    #   U0 = 1*0.2*4/(1+10)  = 0.8/11   = 0.072727 ; score0 = 0.872727
    #   U1 = 1*0.5*4/(1+5)   = 2.0/6    = 0.333333 ; score1 = 0.533333
    #   U2 = 1*0.3*4/(1+1)   = 1.2/2    = 0.600000 ; score2 = 0.600000
    # argmax -> action 0.
    parent = _node_with_children({
        0: (0.2, 10, 8.0),
        1: (0.5, 5, 1.0),
        2: (0.3, 1, 0.0),
    })
    c_puct = 1.0
    action, child = parent.select_child(c_puct)
    assert action == 0
    assert child is parent.children[0]

    # Cross-check the full score map against hand arithmetic.
    scores = parent.child_scores(c_puct)
    assert math.isclose(scores[0], 0.872727, abs_tol=1e-6)
    assert math.isclose(scores[1], 0.533333, abs_tol=1e-6)
    assert math.isclose(scores[2], 0.600000, abs_tol=1e-6)


# --------------------------------------------------------------------------- #
# 2. Varying c_puct: small favors high-Q, large flips to high-prior/low-N.
# --------------------------------------------------------------------------- #
def test_cpuct_flips_selection():
    # Two children:
    #   0: high Q, low prior, well-visited   -> P=0.1, N=20, W=18 -> Q=0.90
    #   1: low  Q, high prior, under-visited -> P=0.9, N=1,  W=0  -> Q=0.00
    # total = 21 ; sqrt(21 + 1e-8) ~= 4.582576
    parent = _node_with_children({
        0: (0.1, 20, 18.0),
        1: (0.9, 1, 0.0),
    })

    # Small c_puct = 0.1: exploitation dominates.
    #   U0 = 0.1*0.1*4.582576/21 = 0.0458258/21 = 0.0021822 ; score0 = 0.9021822
    #   U1 = 0.1*0.9*4.582576/2  = 0.4124318/2  = 0.2062159 ; score1 = 0.2062159
    # argmax -> action 0 (high Q).
    action_small, _ = parent.select_child(0.1)
    assert action_small == 0

    # Large c_puct = 5.0: exploration dominates and flips the choice.
    #   U0 = 5*0.1*4.582576/21 = 2.291288/21  = 0.1091089 ; score0 = 1.0091089
    #   U1 = 5*0.9*4.582576/2  = 20.621591/2  = 10.310796 ; score1 = 10.310796
    # argmax -> action 1 (high prior, under-visited).
    action_large, _ = parent.select_child(5.0)
    assert action_large == 1

    # The flip is the whole point: the two c_puct values disagree.
    assert action_small != action_large


# --------------------------------------------------------------------------- #
# 3. Single child: selection always returns it.
# --------------------------------------------------------------------------- #
def test_single_child():
    parent = _node_with_children({7: (0.4, 3, 1.5)})
    for c_puct in (0.0, 1.0, 10.0):
        action, child = parent.select_child(c_puct)
        assert action == 7
        assert child is parent.children[7]


# --------------------------------------------------------------------------- #
# 4. All children unvisited (N==0): priors decide via the EPS in sqrt.
# --------------------------------------------------------------------------- #
def test_all_unvisited_priors_decide():
    # Fresh node: every Q == 0. total == 0, so sqrt_total = sqrt(0 + EPS) = 1e-4.
    #   U = c*P*1e-4/(1+0) = c*P*1e-4 -> strictly monotonic in P.
    # Highest prior is action 1 (0.7), so selection follows the policy.
    parent = _node_with_children({
        0: (0.2, 0, 0.0),
        1: (0.7, 0, 0.0),
        2: (0.1, 0, 0.0),
    })
    action, _ = parent.select_child(1.0)
    assert action == 1

    # Sanity: sqrt_total really is sqrt(EPS), and scores order by prior.
    scores = parent.child_scores(1.0)
    expected_u = math.sqrt(EPS)  # c=1, P factored, /(1+0)
    assert math.isclose(scores[0], 0.2 * expected_u, abs_tol=1e-12)
    assert math.isclose(scores[1], 0.7 * expected_u, abs_tol=1e-12)
    assert math.isclose(scores[2], 0.1 * expected_u, abs_tol=1e-12)
    assert scores[1] > scores[0] > scores[2]


# --------------------------------------------------------------------------- #
# 5. Negative mean value is handled (no abs / clamp) and loses to a positive Q.
# --------------------------------------------------------------------------- #
def test_negative_mean_value():
    #   0: P=0.5, N=4, W=-4.0 -> Q=-1.0
    #   1: P=0.5, N=4, W= 4.0 -> Q=+1.0
    # total = 8 ; sqrt(8 + 1e-8) ~= 2.828427 ; c_puct = 1.0
    #   U0 = U1 = 1*0.5*2.828427/5 = 1.414214/5 = 0.2828427 (equal priors & N)
    #   score0 = -1.0 + 0.2828427 = -0.7171573  (stays negative)
    #   score1 = +1.0 + 0.2828427 =  1.2828427
    # argmax -> action 1.
    parent = _node_with_children({
        0: (0.5, 4, -4.0),
        1: (0.5, 4, 4.0),
    })
    scores = parent.child_scores(1.0)
    assert math.isclose(scores[0], -0.7171573, abs_tol=1e-6)
    assert math.isclose(scores[1], 1.2828427, abs_tol=1e-6)
    assert scores[0] < 0.0  # negative value is preserved, not clamped
    action, _ = parent.select_child(1.0)
    assert action == 1


# --------------------------------------------------------------------------- #
# 6. Deterministic tie-break: equal scores -> lowest action index, regardless
#    of dict insertion order.
# --------------------------------------------------------------------------- #
def test_tiebreak_lowest_index():
    # Insert action 7 BEFORE action 3 so dict order != index order. Identical
    # stats => identical scores => the lower index (3) must win.
    parent = _node_with_children({
        7: (0.5, 2, 1.0),
        3: (0.5, 2, 1.0),
    })
    assert list(parent.children.keys()) == [7, 3]  # insertion order confirmed
    for c_puct in (0.0, 1.0, 7.5):
        action, child = parent.select_child(c_puct)
        assert action == 3
        assert child is parent.children[3]


# --------------------------------------------------------------------------- #
# 7. c_puct == 0 reduces PUCT to pure-Q (greedy) selection.
# --------------------------------------------------------------------------- #
def test_cpuct_zero_is_greedy_Q():
    # With c_puct = 0 the U term vanishes for every child, so score == Q and the
    # priors are IGNORED. Action 0 has a deliberately huge prior but a lower Q;
    # greedy selection must still pick the high-Q action 1.
    #   0: P=0.9, N=10, W=2.0 -> Q=0.20
    #   1: P=0.05, N=10, W=9.0 -> Q=0.90
    parent = _node_with_children({
        0: (0.9, 10, 2.0),
        1: (0.05, 10, 9.0),
    })
    scores = parent.child_scores(0.0)
    assert math.isclose(scores[0], 0.20, abs_tol=1e-12)  # exactly Q, no U
    assert math.isclose(scores[1], 0.90, abs_tol=1e-12)
    action, _ = parent.select_child(0.0)
    assert action == 1

    # Tie in Q with c=0 still breaks to the lowest index.
    tie = _node_with_children({5: (0.1, 2, 1.0), 2: (0.9, 4, 2.0)})
    # Q5 = 1/2 = 0.5 ; Q2 = 2/4 = 0.5 -> tie -> lowest index 2 wins.
    assert math.isclose(tie.child_scores(0.0)[5], 0.5, abs_tol=1e-12)
    assert math.isclose(tie.child_scores(0.0)[2], 0.5, abs_tol=1e-12)
    assert tie.select_child(0.0)[0] == 2

    # A strongly-NEGATIVE-Q well-visited child loses to an UNVISITED (Q==0)
    # sibling at c_puct=0: with U gone, score == Q, so -0.9 < 0.0.
    #   0: P=0.99, N=100, W=-90.0 -> Q=-0.90  (huge prior is ignored at c=0)
    #   1: P=0.01, N=0,   W=  0.0 -> Q= 0.00  (unvisited -> 0.0 convention)
    neg = _node_with_children({0: (0.99, 100, -90.0), 1: (0.01, 0, 0.0)})
    assert math.isclose(neg.child_scores(0.0)[0], -0.90, abs_tol=1e-12)
    assert math.isclose(neg.child_scores(0.0)[1], 0.0, abs_tol=1e-12)
    assert neg.select_child(0.0)[0] == 1

    # A freshly-expanded node at c_puct=0 has every score == 0 -> lowest index.
    fresh = Node()
    fresh.expand({8: 0.5, 3: 0.4, 11: 0.1})
    assert fresh.select_child(0.0)[0] == 3


# --------------------------------------------------------------------------- #
# 8. Introspection helper child_scores matches hand-computed PUCT, tightly.
# --------------------------------------------------------------------------- #
def test_child_scores_match_manual_puct():
    #   0: P=0.25, N=3, W=1.2 -> Q=0.40
    #   1: P=0.60, N=7, W=2.8 -> Q=0.40
    #   2: P=0.15, N=0, W=0.0 -> Q=0.00
    # total = 3+7+0 = 10
    specs = {
        0: (0.25, 3, 1.2),
        1: (0.60, 7, 2.8),
        2: (0.15, 0, 0.0),
    }
    parent = _node_with_children(specs)
    total = 10
    for c_puct in (0.0, 0.75, 2.0, 4.0):
        scores = parent.child_scores(c_puct)
        for action, (p, n, w) in specs.items():
            expected = _manual_puct(p, n, w, total, c_puct)
            assert math.isclose(scores[action], expected, rel_tol=0, abs_tol=1e-12)
        # And the free function is the single source of truth: same numbers.
        sqrt_total = math.sqrt(total + EPS)
        for action, (p, n, w) in specs.items():
            via_fn = puct_score(p, n, w, sqrt_total, c_puct)
            assert math.isclose(scores[action], via_fn, abs_tol=1e-12)


# --------------------------------------------------------------------------- #
# 9. expand() build primitive: seeds N=0/W=0 children with given priors, and a
#    freshly expanded node selects the highest-prior child (EPS path).
# --------------------------------------------------------------------------- #
def test_expand_then_select_follows_priors():
    leaf = Node()
    assert not leaf.is_expanded
    leaf.expand({4: 0.1, 9: 0.6, 13: 0.3})
    assert leaf.is_expanded
    # Children seeded at N=0, W=0, prior set; not normalized.
    for action, p in {4: 0.1, 9: 0.6, 13: 0.3}.items():
        c = leaf.children[action]
        assert c.visit_count == 0
        assert c.value_sum == 0.0
        assert math.isclose(c.prior, p, abs_tol=1e-12)
    assert leaf.child_visit_total() == 0
    # All Q==0 -> highest prior (action 9) wins via the EPS-driven U.
    assert leaf.select_child(1.0)[0] == 9


# --------------------------------------------------------------------------- #
# 10. Guard rails: double-expand, empty priors, and select/leaf errors raise.
# --------------------------------------------------------------------------- #
def test_guard_rails_raise():
    # select_child on a leaf (no children) must raise, not return a sentinel.
    raised = False
    try:
        Node().select_child(1.0)
    except ValueError:
        raised = True
    assert raised, "select_child on a leaf must raise ValueError"

    # child_scores on a leaf is empty (introspection no-op), not an error.
    assert Node().child_scores(1.0) == {}

    # expand twice is a programming error.
    n = Node()
    n.expand({0: 1.0})
    raised = False
    try:
        n.expand({1: 1.0})
    except ValueError:
        raised = True
    assert raised, "double expand must raise ValueError"

    # expand with empty priors (terminal/empty node) is out of 3.1 scope.
    raised = False
    try:
        Node().expand({})
    except ValueError:
        raised = True
    assert raised, "empty priors must raise ValueError"


# --------------------------------------------------------------------------- #
# 11. The q property mirrors the AlphaZero unvisited convention.
# --------------------------------------------------------------------------- #
def test_q_property_convention():
    assert Node(prior=0.5).q == 0.0  # N==0 -> 0.0, never ZeroDivisionError
    assert math.isclose(Node(prior=0.1, visit_count=4, value_sum=2.0).q, 0.5)
    assert math.isclose(Node(visit_count=3, value_sum=-3.0).q, -1.0)


# --------------------------------------------------------------------------- #
# 12. select_child is deterministic: identical calls on the same static tree
#     return the same action (no hidden randomness, stable tie-break).
# --------------------------------------------------------------------------- #
def test_determinism():
    parent = _node_with_children({
        0: (0.3, 5, 2.0),
        1: (0.5, 5, 2.5),
        2: (0.2, 0, 0.0),
    })
    for c_puct in (0.0, 1.0, 3.0):
        first = parent.select_child(c_puct)[0]
        second = parent.select_child(c_puct)[0]
        assert first == second
    # A tie (identical stats, dict order != index order) is deterministic too.
    tie = _node_with_children({9: (0.5, 2, 1.0), 4: (0.5, 2, 1.0)})
    assert tie.select_child(1.0)[0] == tie.select_child(1.0)[0] == 4


# --------------------------------------------------------------------------- #
# 13. __repr__ smoke: renders the four stats + child count, and an unvisited
#     node shows Q=0.000 (not NaN / no ZeroDivisionError).
# --------------------------------------------------------------------------- #
def test_repr_smoke():
    r = repr(Node())
    for token in ("P=", "N=", "W=", "Q=", "children="):
        assert token in r
    assert "Q=0.000" in r  # unvisited -> 0.0, never NaN

    parent = Node(prior=0.5, visit_count=10, value_sum=4.0)
    parent.expand({0: 0.5, 1: 0.5})
    r2 = repr(parent)
    assert "P=0.500" in r2 and "N=10" in r2 and "children=2" in r2


# =========================================================================== #
# Phase 3.2 — full search loop (run_mcts) tests.
#
# These drive run_mcts against tiny hand-built TOY games. The backup sign is the
# delicate part: every fixture below is annotated with the leaf-to-move outcome
# and the hand-traced value each node STORES (parent-perspective, negamax).
# =========================================================================== #


class _ToyState:
    """A minimal in-memory game node implementing the SearchState protocol.

    Terminal iff ``terminal_value is not None`` (then :meth:`is_terminal` is True
    and :meth:`terminal_value` returns it, from the perspective of the side to
    move at this terminal). Otherwise non-terminal with legal actions
    ``children.keys()``; :meth:`apply` returns the pre-built child object.

    :meth:`apply` NEVER mutates ``self`` — it just hands back the already-built
    child — so the shared ``root_state`` the loop holds is never corrupted. The
    same child object may be returned on repeat visits (the Node tree, not the
    state, accumulates statistics), which is exactly how a real game's transposed
    states behave.
    """

    def __init__(self, children=None, terminal_value=None):
        self._children = children
        self._terminal_value = terminal_value

    def is_terminal(self) -> bool:
        return self._terminal_value is not None

    def terminal_value(self) -> float:
        # Only valid at a terminal; mirrors the protocol's contract.
        assert self._terminal_value is not None
        return self._terminal_value

    def legal_actions(self):
        # Helper for the stub evaluator (not part of the SearchState protocol).
        return list(self._children.keys())

    def apply(self, action: int) -> "_ToyState":
        # Returns the pre-built child; does NOT mutate self.
        return self._children[action]


def _uniform_eval(state):
    """Stub Evaluator: uniform priors over legal actions + value 0.0.

    Value 0.0 means every NON-terminal backup contributes nothing, so the only
    signal in these toy searches comes from terminal outcomes — which makes the
    negamax signs analytically traceable.
    """
    actions = state.legal_actions()
    p = 1.0 / len(actions)
    return {a: p for a in actions}, 0.0


def _immediate_win_state() -> _ToyState:
    """Root (A to move), 3 actions; action 0 is an immediate win for A.

      * action 0 -> terminal with terminal_value=-1.0. That terminal is B-to-move
        and B has lost (A just won), so its leaf value is -1.0. Backup over
        path [root, child0]: child0 stores -(-1)=+1 (A's win, A's perspective),
        root stores -(+1)=-1. => child0.value_sum > 0, a winning root move.
      * actions 1,2 -> non-terminal child (B to move) whose single move leads to
        a terminal that is a LOSS for A (A-to-move, lost => terminal_value=-1.0).
        Path [root, n, term]: term stores +1, n stores -1, root stores +1. So
        the n (root child for action 1/2) accumulates NEGATIVE value_sum once it
        is visited past its own expansion — a losing root move.
    """
    win = _ToyState(terminal_value=-1.0)                      # B lost => A wins
    loss1 = _ToyState(children={0: _ToyState(terminal_value=-1.0)})  # A lost line
    loss2 = _ToyState(children={0: _ToyState(terminal_value=-1.0)})
    return _ToyState(children={0: win, 1: loss1, 2: loss2})


def _forced_win_2ply_state() -> _ToyState:
    """Forced 3-ply win line: root A -> S1 (B, forced) -> S2 (A) -> terminal.

    The terminal is B-to-move and B has lost (A wins) => terminal_value=-1.0.
    Path [root, n1, n2, term] (K=3): term stores -(-1)=+1, n2 stores -1, n1
    stores +1, root stores -1. So the single root child n1 accumulates POSITIVE
    value_sum (~+1) — an odd-depth win pinned through the negamax flips.
    """
    term = _ToyState(terminal_value=-1.0)        # B to move, B lost => A wins
    s2 = _ToyState(children={0: term})           # A to move
    s1 = _ToyState(children={0: s2})             # B to move (single forced move)
    return _ToyState(children={0: s1})           # A to move


def _linear_chain(n_nonterminal: int) -> _ToyState:
    """A forced single-action chain of ``n_nonterminal`` NON-terminal states.

    The very bottom is a terminal sentinel that the tests never descend to (the
    sim budget stays below ``n_nonterminal``), so selection only ever expands
    non-terminal internal nodes — letting a test watch tree depth grow.
    """
    node = _ToyState(terminal_value=-1.0)  # deep sentinel; never reached
    for _ in range(n_nonterminal):
        node = _ToyState(children={0: node})
    return node


def _tree_depth(node: Node) -> int:
    """Number of edges along the (single) deepest expanded path from ``node``."""
    depth = 0
    while node.children:
        node = next(iter(node.children.values()))
        depth += 1
    return depth


# --------------------------------------------------------------------------- #
# 3.2-1. N simulations run cleanly; visit-sum invariant holds (fresh root).
# --------------------------------------------------------------------------- #
def test_run_n_simulations_clean():
    res = run_mcts(_immediate_win_state(), _uniform_eval, n_simulations=200)
    # Every sim passes through exactly one root child and backs up once, so for a
    # FRESH root both totals equal n_simulations.
    assert sum(res.visit_counts.values()) == 200
    assert res.root.visit_count == 200
    assert res.total_simulations == 200


# --------------------------------------------------------------------------- #
# 3.2-2. Visits concentrate on the winning move (the done-criterion).
# --------------------------------------------------------------------------- #
def test_run_visits_concentrate_on_win():
    res = run_mcts(_immediate_win_state(), _uniform_eval, n_simulations=200)
    vc = res.visit_counts
    # action 0 is an immediate win (Q -> +1); 1,2 are losses (Q -> -1). PUCT
    # piles visits onto 0; the others get only the bounded exploration the
    # sqrt(total) term forces (a few visits each).
    assert res.best_action == 0
    others = sum(n for a, n in vc.items() if a != 0)
    assert vc[0] == max(vc.values())            # strict max winner
    assert vc[0] > others                        # dominates the rest combined


# --------------------------------------------------------------------------- #
# 3.2-3. Forced-win negamax across 3 plies: root child Q -> +1.
# --------------------------------------------------------------------------- #
def test_run_forced_win_negamax():
    res = run_mcts(_forced_win_2ply_state(), _uniform_eval, n_simulations=64)
    assert res.best_action == 0                  # the only / winning first move
    child = res.root.children[0]
    # n1 stores +1 per terminal-reaching sim (see fixture trace) => Q > 0.
    assert child.q > 0.0


# --------------------------------------------------------------------------- #
# 3.2-4. Backup sign: winning line W>0, losing line W<0 (pins the negamax sign).
# --------------------------------------------------------------------------- #
def test_run_backup_sign():
    # root A: action 0 -> terminal where B lost (A wins) -> child0 stores +1/visit
    #         action 1 -> terminal where B won  (A loses) -> child1 stores -1/visit
    win = _ToyState(terminal_value=-1.0)    # B to move, B lost  => A wins
    lose = _ToyState(terminal_value=+1.0)   # B to move, B won   => A loses
    root_state = _ToyState(children={0: win, 1: lose})
    res = run_mcts(root_state, _uniform_eval, n_simulations=50)
    assert res.root.children[0].value_sum > 0.0   # winning line: positive W
    assert res.root.children[1].value_sum < 0.0   # losing line: negative W


# --------------------------------------------------------------------------- #
# 3.2-5. Terminal leaves use the true outcome, never the evaluator.
# --------------------------------------------------------------------------- #
def test_run_terminal_skips_evaluator():
    def _raising_eval(state):
        # The loop must NEVER call the evaluator on a terminal state.
        if state.is_terminal():
            raise AssertionError("evaluator called on a terminal state")
        return _uniform_eval(state)

    # Run completes purely on terminal_value for the terminal lines.
    res = run_mcts(_immediate_win_state(), _raising_eval, n_simulations=100)
    assert sum(res.visit_counts.values()) == 100
    assert res.best_action == 0


# --------------------------------------------------------------------------- #
# 3.2-6. Determinism: identical calls -> identical results.
# --------------------------------------------------------------------------- #
def test_run_determinism():
    a = run_mcts(_immediate_win_state(), _uniform_eval, n_simulations=120)
    b = run_mcts(_immediate_win_state(), _uniform_eval, n_simulations=120)
    assert a.visit_counts == b.visit_counts
    assert a.best_action == b.best_action


# --------------------------------------------------------------------------- #
# 3.2-7. Single legal move at root: all visits on it.
# --------------------------------------------------------------------------- #
def test_run_single_legal_move():
    # root has exactly one action (3) -> a terminal; all visits land on it.
    root_state = _ToyState(children={3: _ToyState(terminal_value=0.0)})
    res = run_mcts(root_state, _uniform_eval, n_simulations=10)
    assert res.visit_counts == {3: 10}
    assert res.best_action == 3


# --------------------------------------------------------------------------- #
# 3.2-8. Guards: terminal root, n_simulations 0 and negative all raise.
# --------------------------------------------------------------------------- #
def test_run_guards_raise():
    terminal_root = _ToyState(terminal_value=-1.0)
    for bad in (terminal_root,):
        raised = False
        try:
            run_mcts(bad, _uniform_eval, n_simulations=10)
        except ValueError:
            raised = True
        assert raised, "terminal root must raise ValueError"

    for n in (0, -1):
        raised = False
        try:
            run_mcts(_immediate_win_state(), _uniform_eval, n_simulations=n)
        except ValueError:
            raised = True
        assert raised, f"n_simulations={n} must raise ValueError"


# --------------------------------------------------------------------------- #
# 3.2-9. policy() normalization over ALL root children (incl. zero-visit).
# --------------------------------------------------------------------------- #
def test_run_policy_normalization():
    # 5 actions, only 3 sims -> some children stay at 0 visits but must still
    # appear in the policy with probability 0.0.
    kids = {a: _ToyState(terminal_value=0.0) for a in (0, 1, 2, 3, 4)}
    res = run_mcts(_ToyState(children=kids), _uniform_eval, n_simulations=3)
    pol = res.policy()
    assert set(pol.keys()) == set(res.root.children)        # all root children
    assert set(pol.keys()) == set(res.visit_counts.keys())
    assert math.isclose(sum(pol.values()), 1.0, abs_tol=1e-9)
    # Zero-visit children carry exactly 0.0.
    for a, n in res.visit_counts.items():
        if n == 0:
            assert pol[a] == 0.0


# --------------------------------------------------------------------------- #
# 3.2-10. best_action tie-break: equal visits -> lowest index.
# --------------------------------------------------------------------------- #
def test_run_best_action_tiebreak():
    # Symmetric root: two equal terminal-0 moves. With 10 sims the PUCT
    # exploration term splits visits exactly 5/5, so the tie breaks to index 2.
    root_state = _ToyState(children={
        2: _ToyState(terminal_value=0.0),
        5: _ToyState(terminal_value=0.0),
    })
    res = run_mcts(root_state, _uniform_eval, n_simulations=10)
    assert res.visit_counts[2] == res.visit_counts[5] == 5
    assert res.best_action == 2                  # lowest index on the tie


# --------------------------------------------------------------------------- #
# 3.2-13. Tree reuse via root=.
# --------------------------------------------------------------------------- #
def test_run_tree_reuse():
    state = _immediate_win_state()
    # (a) An UNEXPANDED passed root is auto pre-expanded and matches root=None.
    baseline = run_mcts(state, _uniform_eval, n_simulations=80)
    reused_unexp = run_mcts(state, _uniform_eval, n_simulations=80, root=Node())
    assert reused_unexp.visit_counts == baseline.visit_counts
    assert reused_unexp.best_action == baseline.best_action

    # (b) A PRE-EXPANDED root carrying prior visits is reused (no re-expand,
    # no double-expand ValueError); counts ACCUMULATE.
    first = run_mcts(state, _uniform_eval, n_simulations=20)
    root = first.root
    before = dict(first.visit_counts)
    assert root.visit_count == 20
    second = run_mcts(state, _uniform_eval, n_simulations=15, root=root)
    assert second.root is root                    # same tree object reused
    assert root.visit_count == 20 + 15            # accumulated
    # Sum of per-child increments equals this call's sim count.
    inc = sum(second.visit_counts[a] - before[a] for a in before)
    assert inc == 15
    # total_simulations reports THIS call's count, not the cumulative total.
    assert second.total_simulations == 15


# --------------------------------------------------------------------------- #
# 3.2-14. Root-perspective sign pin (the Phase-4 negate-root-q trap).
# --------------------------------------------------------------------------- #
def test_run_root_perspective_sign():
    res = run_mcts(_immediate_win_state(), _uniform_eval, n_simulations=200)
    # The winning root child stores POSITIVE W (its parent==root perspective)...
    assert res.root.children[0].value_sum > 0.0
    # ...while the root itself stores in its NONEXISTENT parent's (opponent's)
    # perspective, so a winning root has NEGATIVE value_sum / q. Phase 4 must
    # negate root.q to recover the position value.
    assert res.root.value_sum < 0.0
    assert res.root.q < 0.0


# --------------------------------------------------------------------------- #
# 3.2-15. apply() non-mutation: root_state is intact after a full run.
# --------------------------------------------------------------------------- #
def test_run_apply_non_mutation():
    state = _immediate_win_state()
    before_actions = set(state.legal_actions())
    before_children = dict(state._children)
    run_mcts(state, _uniform_eval, n_simulations=100)
    # The shared root_state must be untouched: same legal actions, same child
    # objects, still non-terminal.
    assert set(state.legal_actions()) == before_actions
    assert state._children == before_children
    assert not state.is_terminal()


# --------------------------------------------------------------------------- #
# 3.2-16. Deep non-terminal expansion: tree depth grows one ply per sim.
# --------------------------------------------------------------------------- #
def test_run_deep_expansion():
    chain = _linear_chain(10)                    # far deeper than the 5 sims
    res = run_mcts(chain, _uniform_eval, n_simulations=5)
    # Pre-expanded root contributes depth 1; each sim expands one deeper node, so
    # after 5 sims the single path is root -> n1 -> ... -> n6: depth 6.
    assert _tree_depth(res.root) == 6
    assert sum(res.visit_counts.values()) == 5   # no double-expand, clean run


# --------------------------------------------------------------------------- #
# 3.2-17. Terminal leaf revisited many times: never expanded, N increments.
# --------------------------------------------------------------------------- #
def test_run_terminal_revisited():
    root_state = _ToyState(children={0: _ToyState(terminal_value=-1.0)})
    res = run_mcts(root_state, _uniform_eval, n_simulations=20)
    leaf = res.root.children[0]
    assert not leaf.is_expanded                  # terminal node never expanded
    assert leaf.visit_count == 20                # one increment per visit
    assert sum(res.visit_counts.values()) == 20


# --------------------------------------------------------------------------- #
# 3.2-18. c_puct is wired into select_child (tiny vs huge -> different dists).
# --------------------------------------------------------------------------- #
def test_run_cpuct_wiring():
    small = run_mcts(_immediate_win_state(), _uniform_eval,
                     n_simulations=50, c_puct=0.01)
    large = run_mcts(_immediate_win_state(), _uniform_eval,
                     n_simulations=50, c_puct=100.0)
    # Tiny c_puct exploits the winning move almost exclusively; huge c_puct
    # forces broad exploration. The distributions must differ — proving run_mcts
    # passes c_puct through rather than always using DEFAULT_C_PUCT.
    assert small.visit_counts != large.visit_counts


# --------------------------------------------------------------------------- #
# 3.2-19. Evaluator key-order independence.
# --------------------------------------------------------------------------- #
def test_run_evaluator_key_order_independent():
    def _scrambled_eval(state):
        # Same priors, emitted in DESCENDING key order (opposite of _uniform_eval).
        actions = sorted(state.legal_actions(), reverse=True)
        p = 1.0 / len(actions)
        return {a: p for a in actions}, 0.0

    a = run_mcts(_immediate_win_state(), _uniform_eval, n_simulations=120)
    b = run_mcts(_immediate_win_state(), _scrambled_eval, n_simulations=120)
    assert a.visit_counts == b.visit_counts
    assert a.best_action == b.best_action


# --------------------------------------------------------------------------- #
# 3.2-20. Even-depth negamax sign: 2-ply loss -> root child W<0.
# --------------------------------------------------------------------------- #
def test_run_even_depth_negamax():
    # root A -> S1 (B) -> terminal that is a LOSS for A (A-to-move, lost).
    # Path [root, n1, term] (even edge parity vs _ForcedWin2Ply): term stores
    # +1, n1 stores -1, root stores +1. So the root child n1 goes NEGATIVE.
    term = _ToyState(terminal_value=-1.0)        # A to move, A lost
    s1 = _ToyState(children={0: term})           # B to move
    root_state = _ToyState(children={0: s1})     # A to move
    res = run_mcts(root_state, _uniform_eval, n_simulations=10)
    assert res.root.children[0].value_sum < 0.0


# --------------------------------------------------------------------------- #
# 3.2-21. Draw terminal: zeros backed up, all Q ~ 0, invariant holds.
# --------------------------------------------------------------------------- #
def test_run_draw_terminal():
    kids = {0: _ToyState(terminal_value=0.0), 1: _ToyState(terminal_value=0.0)}
    res = run_mcts(_ToyState(children=kids), _uniform_eval, n_simulations=30)
    for child in res.root.children.values():
        assert math.isclose(child.q, 0.0, abs_tol=1e-12)
    assert sum(res.visit_counts.values()) == 30
    assert res.root.visit_count == 30


# --------------------------------------------------------------------------- #
# 3.2-22. Evaluator-call accounting: 1 per distinct non-terminal node, 0 terms.
# --------------------------------------------------------------------------- #
def test_run_evaluator_call_accounting():
    # Case A: a root whose children are ALL terminal -> exactly ONE evaluator
    # call (the root pre-expansion); terminals are never evaluated.
    seen_a: list[int] = []

    def _count_a(state):
        assert not state.is_terminal()           # 0 calls for terminals
        seen_a.append(id(state))
        return _uniform_eval(state)

    all_terminal = _ToyState(children={
        0: _ToyState(terminal_value=0.0),
        1: _ToyState(terminal_value=0.0),
    })
    run_mcts(all_terminal, _count_a, n_simulations=25)
    assert len(seen_a) == 1                       # root pre-expansion only

    # Case B: a deeper tree -> each distinct non-terminal node expanded exactly
    # once (no id repeats) and no terminal ever evaluated.
    seen_b: list[int] = []

    def _count_b(state):
        assert not state.is_terminal()
        seen_b.append(id(state))
        return _uniform_eval(state)

    run_mcts(_immediate_win_state(), _count_b, n_simulations=100)
    assert len(seen_b) == len(set(seen_b))        # never evaluated twice
    assert len(seen_b) >= 1                        # at least the root


# --------------------------------------------------------------------------- #
# 3.2-23. best_action follows VISITS, not Q (the AZ play rule).
# --------------------------------------------------------------------------- #
def test_run_best_action_follows_visits():
    # Hand-seed a pre-expanded root where action 5 has MANY visits but LOW Q,
    # and action 2 has FEW visits but HIGH Q. Reuse it (already expanded), run a
    # single terminal-0 sim (adds one visit, leaves the ordering intact).
    root = Node()
    root.expand({5: 0.5, 2: 0.5})
    root.children[5].visit_count = 100
    root.children[5].value_sum = 10.0            # Q = 0.10  (low Q, many visits)
    root.children[2].visit_count = 3
    root.children[2].value_sum = 2.97            # Q = 0.99  (high Q, few visits)
    state = _ToyState(children={
        5: _ToyState(terminal_value=0.0),
        2: _ToyState(terminal_value=0.0),
    })
    res = run_mcts(state, _uniform_eval, n_simulations=1, root=root)
    # The high-Q child really is higher-Q...
    assert res.root.children[2].q > res.root.children[5].q
    # ...yet best_action is the MOST-VISITED action 5, not the max-Q action 2.
    assert res.best_action == 5


# --------------------------------------------------------------------------- #
# 3.2-24. Many children, few sims: unvisited children present with count 0.
# --------------------------------------------------------------------------- #
def test_run_many_children_few_sims():
    kids = {a: _ToyState(terminal_value=0.0) for a in (0, 1, 2, 3, 4)}
    res = run_mcts(_ToyState(children=kids), _uniform_eval, n_simulations=3)
    assert sum(res.visit_counts.values()) == 3
    assert res.root.visit_count == 3
    assert set(res.visit_counts.keys()) == {0, 1, 2, 3, 4}   # all present
    assert any(n == 0 for n in res.visit_counts.values())     # some unvisited
    assert res.best_action in res.visit_counts                # well-defined


# --------------------------------------------------------------------------- #
# 3.2-25. Empty-priors guard: {} at a non-terminal leaf raises ValueError.
# --------------------------------------------------------------------------- #
def test_run_empty_priors_guard():
    # Pre-expand the root so the loop's leaf-expansion guard (not Node.expand's
    # root pre-expansion) is the one that fires on the empty priors.
    root = Node()
    root.expand({0: 1.0})
    leaf_state = _ToyState(children={0: _ToyState(terminal_value=-1.0)})
    root_state = _ToyState(children={0: leaf_state})

    def _empty_eval(state):
        return {}, 0.0

    raised = False
    try:
        run_mcts(root_state, _empty_eval, n_simulations=5, root=root)
    except ValueError:
        raised = True
    assert raised, "empty priors at a non-terminal leaf must raise ValueError"


# --------------------------------------------------------------------------- #
# 3.2-26. policy() empty-result guard: no ZeroDivisionError.
# --------------------------------------------------------------------------- #
def test_run_policy_empty_guard():
    sr = SearchResult(root=Node(), visit_counts={})
    assert sr.policy() == {}                      # {} not a div-by-zero crash


# =========================================================================== #
# Torch-guarded network-evaluator integration (SKIP when torch is absent).
# =========================================================================== #
def _net_toy_state(legal, children=None, terminal_value=None, seed=0):
    """A SearchState that also exposes encode()/legal_mask() for the net path.

    The legal action set is shared three ways — ``legal_mask()`` True indices ==
    ``apply()``-accepted keys == the priors the network evaluator derives — which
    the integration test asserts in setup.
    """
    import torch  # local: this helper is only called under the torch guard
    import quoridor_az.constants as C

    legal = sorted(legal)

    class _NetToyState:
        def __init__(self):
            self._legal = legal
            self._children = children or {}
            self._terminal_value = terminal_value

        def is_terminal(self):
            return self._terminal_value is not None

        def terminal_value(self):
            return self._terminal_value

        def legal_actions(self):
            return list(self._legal)

        def apply(self, action):
            return self._children[action]

        def encode(self):
            # A single CHW (7,9,9) float state, deterministic per `seed`.
            g = torch.Generator().manual_seed(seed)
            return torch.randn(C.N_PLANES, C.BOARD, C.BOARD, generator=g)

        def legal_mask(self):
            m = torch.zeros(C.N_ACTIONS, dtype=torch.bool)
            for i in self._legal:
                m[i] = True
            return m

    return _NetToyState()


def _small_wrapper():
    """A real InferenceWrapper around a tiny (filters=8, blocks=1) QuoridorNet."""
    import torch
    from quoridor_az.network import NetConfig, QuoridorNet
    from quoridor_az.inference import InferenceWrapper

    torch.manual_seed(0)
    net = QuoridorNet(NetConfig(filters=8, blocks=1)).eval()
    return InferenceWrapper(net, device="cpu")


# --------------------------------------------------------------------------- #
# 3.2-11. Network-evaluator integration: real wrapper drives a real search.
# --------------------------------------------------------------------------- #
@_skipif_no_torch
def test_network_evaluator_integration():
    if not _HAS_TORCH:
        return "skip: torch not available"
    wrapper = _small_wrapper()
    evaluator = make_network_evaluator(wrapper)

    # Root (A to move), legal {0,1,2}. action 0 is an immediate terminal win for
    # A; 1,2 lead one ply deeper to terminal losses for A.
    win = _net_toy_state([], terminal_value=-1.0)
    loss1 = _net_toy_state([0], children={0: _net_toy_state([], terminal_value=-1.0)}, seed=11)
    loss2 = _net_toy_state([0], children={0: _net_toy_state([], terminal_value=-1.0)}, seed=12)
    root_state = _net_toy_state([0, 1, 2],
                                children={0: win, 1: loss1, 2: loss2}, seed=1)

    # The three legal-action views must be the IDENTICAL set.
    mask_idxs = {i for i, b in enumerate(root_state.legal_mask().tolist()) if b}
    apply_keys = set(root_state.legal_actions())
    prior_keys = set(evaluator(root_state)[0].keys())
    assert mask_idxs == apply_keys == prior_keys == {0, 1, 2}

    res = run_mcts(root_state, evaluator, n_simulations=96)
    assert sum(res.visit_counts.values()) == 96
    assert res.root.visit_count == 96
    pol = res.policy()
    assert set(pol.keys()) == set(res.root.children)
    assert all(p >= 0.0 for p in pol.values())
    assert math.isclose(sum(pol.values()), 1.0, abs_tol=1e-9)
    # The embedded terminal win line is chosen.
    assert res.best_action == 0


# --------------------------------------------------------------------------- #
# 3.2-12. make_network_evaluator DEFAULT path: (dict over legal, value in range).
# --------------------------------------------------------------------------- #
def test_make_network_evaluator_default_path():
    if not _HAS_TORCH:
        return "skip: torch not available"
    wrapper = _small_wrapper()
    evaluator = make_network_evaluator(wrapper)
    legal = [3, 7, 12, 88, 139]
    state = _net_toy_state(legal, children={a: None for a in legal}, seed=5)
    priors, value = evaluator(state)
    assert isinstance(priors, dict)
    assert set(priors.keys()).issubset(set(legal))      # keys are legal indices
    assert set(priors.keys()) == set(legal)
    assert isinstance(value, float)
    assert -1.0 <= value <= 1.0
test_make_network_evaluator_default_path = _skipif_no_torch(
    test_make_network_evaluator_default_path
)


# --------------------------------------------------------------------------- #
# 3.2-27. make_network_evaluator OVERRIDE path: encode=/legal= callables.
# --------------------------------------------------------------------------- #
def test_make_network_evaluator_override_path():
    if not _HAS_TORCH:
        return "skip: torch not available"
    import torch
    import quoridor_az.constants as C

    wrapper = _small_wrapper()
    # A PLAIN state with NO encode()/legal_mask() — only the override callables
    # provide the network inputs.
    plain = _ToyState(children={a: _ToyState(terminal_value=0.0)
                                for a in (4, 9, 50)})
    assert not hasattr(plain, "encode")
    assert not hasattr(plain, "legal_mask")

    routed = {"enc": 0, "lgl": 0}

    def enc(s):
        routed["enc"] += 1
        return torch.zeros(C.N_PLANES, C.BOARD, C.BOARD)

    def lgl(s):
        routed["lgl"] += 1
        m = torch.zeros(C.N_ACTIONS, dtype=torch.bool)
        for i in s.legal_actions():
            m[i] = True
        return m

    evaluator = make_network_evaluator(wrapper, encode=enc, legal=lgl)
    priors, value = evaluator(plain)
    assert routed == {"enc": 1, "lgl": 1}               # routed through overrides
    assert set(priors.keys()) == {4, 9, 50}             # dict over legal actions
    assert isinstance(value, float)
    assert -1.0 <= value <= 1.0
test_make_network_evaluator_override_path = _skipif_no_torch(
    test_make_network_evaluator_override_path
)


# --------------------------------------------------------------------------- #
# Standalone runner (works without pytest installed).
# --------------------------------------------------------------------------- #
def _main() -> int:
    tests = sorted(
        (name, obj)
        for name, obj in globals().items()
        if name.startswith("test_") and callable(obj)
    )
    passed = failed = skipped = 0
    print(f"running {len(tests)} tests\n")
    for name, fn in tests:
        try:
            result = fn()
            if isinstance(result, str) and result.startswith("skip"):
                print(f"SKIP {name}: {result}")
                skipped += 1
            else:
                print(f"PASS {name}")
                passed += 1
        except Exception as e:  # noqa: BLE001
            import traceback

            print(f"FAIL {name}: {type(e).__name__}: {e}")
            traceback.print_exc()
            failed += 1
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_main())
