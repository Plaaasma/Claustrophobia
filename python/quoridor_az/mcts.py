"""Phase 3.1/3.2 — MCTS Node + PUCT selection and the full search loop.

This module is the *standalone, engine-free* core of the Monte-Carlo Tree
Search. It deliberately knows NOTHING about Quoridor, PyTorch, or the Rust
engine: a :class:`Node` carries only four plain numbers per child — N (visit
count), W (value sum), Q (mean value = W/N), and P (prior) — and the PUCT
child-selection rule operates purely on those numbers.

Phase 3.1 (frozen below: :data:`EPS`, :func:`puct_score`, :class:`Node`) is the
static-tree selection core. Phase 3.2 (added below: :func:`run_mcts`,
:class:`SearchResult`, :func:`make_network_evaluator`, the
:class:`SearchState` / :class:`NetworkSearchState` protocols and the
:data:`Evaluator` alias) wires that core into the
select -> expand -> evaluate -> backup simulation loop, driving an injected
``Evaluator`` (game state -> priors + value) and an injected ``SearchState``
(game transitions). Both stay duck-typed: this file imports NOTHING from torch,
numpy, or the engine — :func:`make_network_evaluator` only *calls* the Phase-2.4
wrapper it is handed.

**Why pure stdlib (only ``math``).** The Phase 3.1 done-criterion is that
selection picks the expected child for *hand-crafted* statistics across varying
``c_puct``. That is exactly a static-tree property: you build a tree with known
N/W/P by hand and assert which child wins. Keeping this file free of torch /
numpy / engine imports means the selection logic is unit-testable in complete
isolation, with no network to run and no game state to construct.

**Game-agnostic by construction.** Action indices are plain ``int`` keys and
values/priors are plain ``float``. Nothing here interprets what action ``37``
means or what a value of ``0.4`` represents — those bindings live in 3.2 where
the search loop wires a real network and the Rust engine in.

**Deliberately deferred to 3.3 (absent here on purpose):** Dirichlet root
noise, temperature / move sampling, resignation, and tree-reuse heuristics
beyond the ``root=`` plumbing in :func:`run_mcts`. Selection in 3.1 simply
maximizes ``Q + U`` over a node's existing children; 3.2 adds the backup
negamax sign-flip but does NOT touch the frozen 3.1 selection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Mapping, Protocol

__all__ = [
    # --- Phase 3.1 (frozen) ---
    "EPS",
    "Node",
    "puct_score",
    # --- Phase 3.2 ---
    "run_mcts",
    "SearchResult",
    "make_network_evaluator",
    "DEFAULT_C_PUCT",
    "SearchState",
    "NetworkSearchState",
    "Evaluator",
]


# ``EPS`` is load-bearing, not cosmetic. It is added INSIDE the sqrt of the
# parent's total visit count: ``sqrt_total = math.sqrt(total + EPS)``.
#
# At a freshly expanded node every child has N == 0, hence every Q == 0. The
# exploration term is ``U = c_puct * P * sqrt_total / (1 + N)``. If we used a
# bare ``sqrt(total)`` then ``total == 0`` would make ``sqrt_total == 0``, so
# every U == 0, every score ties, and the network priors would be *ignored* —
# selection would fall to the tie-break (lowest index) instead of following the
# policy. With ``sqrt(0 + 1e-8) ~= 1e-4 > 0``, every U becomes
# ``c_puct * P * 1e-4 / 1`` which is strictly monotonic in P, so argmax follows
# the highest prior, exactly as AlphaZero intends for an unvisited node.
#
# For ``total >= 1`` the ``+1e-8`` shifts sqrt by < 1e-8 and is utterly
# negligible. EPS is applied in EXACTLY ONE place (``Node.child_scores``),
# unconditionally, inside the sqrt — never outside it, never in the ``1 + N``
# denominator, and with no ``total == 0`` special case.
EPS: float = 1e-8


def puct_score(
    prior: float,
    visit_count: int,
    value_sum: float,
    sqrt_total: float,
    c_puct: float,
) -> float:
    """Pure per-edge AlphaZero PUCT score for ONE child.

    Exposed as a free function so the formula has a *single source of truth*
    that is unit-testable independently of any tree wiring. Given one child's
    stats and the precomputed ``sqrt_total`` of its parent, return ``Q + U``:

        Q = W / N           (mean value; 0.0 when N == 0, AlphaZero convention)
        U = c_puct * P * sqrt_total / (1 + N)        (paper denominator 1 + N)

    ``sqrt_total`` is passed IN — computed once by the caller as
    ``math.sqrt(total + EPS)`` — so a node with many children takes the sqrt a
    single time and EPS lives in exactly one place. This function contains no
    EPS logic. There is NO sign flip / negamax here: perspective handling is a
    Phase 3.2 backup concern; selection just maximizes the stored values.
    """
    # AlphaZero unvisited convention: an unexplored child scores Q = 0 (neither
    # optimistic nor pessimistic), so initial selection is driven entirely by U.
    q = value_sum / visit_count if visit_count > 0 else 0.0
    # Paper denominator ``1 + N`` is well-defined at N == 0 (gives U = c*P*sqrt).
    u = c_puct * prior * sqrt_total / (1 + visit_count)
    return q + u


class Node:
    """A single MCTS tree node holding per-child PUCT statistics.

    Every node carries its OWN four stats — ``prior`` (P), ``visit_count`` (N),
    ``value_sum`` (W), and a derived ``q`` (W/N) — because in a real tree a node
    is simultaneously a *child* of its parent (where its own N/W/P are read for
    that parent's selection) and a *parent* of its own ``children``. For THIS
    node's selection among its children, only the children's stats are consulted;
    this node's own ``visit_count`` / ``value_sum`` are not read by
    :meth:`select_child` (they exist for the parent's selection and for 3.2
    backup).

    Attributes:
        prior:       P(s, a) — the network's prior probability for the edge that
                     leads to this node. Plain float; not normalized here.
        visit_count: N — number of simulations that have passed through this
                     node. Plain int, starts at 0.
        value_sum:   W — accumulated value over those visits. May be negative;
                     values live in ``[-1, 1]`` so W lives in ``[-N, N]``.
        children:    ``dict[int, Node]`` keyed by integer action index. Empty
                     until :meth:`expand` is called (a leaf).
    """

    __slots__ = ("prior", "visit_count", "value_sum", "children")

    def __init__(
        self,
        prior: float = 0.0,
        *,
        visit_count: int = 0,
        value_sum: float = 0.0,
    ) -> None:
        # N and W are keyword-only so hand-crafted static-tree tests read
        # unambiguously, e.g. ``Node(prior=0.5, visit_count=10, value_sum=4.0)``.
        self.prior = prior
        self.visit_count = visit_count
        self.value_sum = value_sum
        self.children: dict[int, Node] = {}

    @property
    def q(self) -> float:
        """Mean value W / N, or 0.0 when unvisited (N == 0).

        Single implementation of the AlphaZero unvisited convention, mirrored by
        :func:`puct_score`. Never raises ``ZeroDivisionError`` and never returns
        NaN for a fresh node.
        """
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    @property
    def is_expanded(self) -> bool:
        """True once this node has children (i.e. :meth:`expand` has run)."""
        return bool(self.children)

    def child_visit_total(self) -> int:
        """Sum of children's visit counts — Σ_b N(s, b), the paper denominator.

        Computed FROM the children so a static hand-built tree needs no
        separately-maintained ``parent.visit_count``: the total that drives
        ``sqrt_total`` is always derivable from the children themselves. Returns
        0 for a leaf (no children).
        """
        return sum(c.visit_count for c in self.children.values())

    def expand(self, priors: Mapping[int, float]) -> None:
        """Create one child per ``action: prior`` entry — the build primitive.

        Each new child starts at N = 0, W = 0 with the given prior. Priors are
        NOT normalized here: PUCT selection is scale-invariant in P (a common
        factor cancels out of the argmax), and normalization / softmax of the
        raw policy belongs to the 3.2 evaluation step. This is purely a tree
        *construction* helper — no value, no evaluation, no backup.

        Raises:
            ValueError: if already expanded (double-expand guard), or if
                ``priors`` is empty (an empty / terminal node is out of Phase
                3.1 scope — fail loudly rather than build a leaf-with-no-moves).
        """
        if self.is_expanded:
            raise ValueError("expand called on an already-expanded node")
        if not priors:
            raise ValueError("expand called with empty priors (terminal/empty "
                             "nodes are out of Phase 3.1 scope)")
        for action, p in priors.items():
            self.children[action] = Node(prior=p)

    def child_scores(self, c_puct: float) -> dict[int, float]:
        """Return ``{action: PUCT score}`` for every child (introspection hook).

        Returns ``{}`` for a leaf. This is the ONLY place ``sqrt(total + EPS)``
        is computed, so EPS is applied exactly once. Exposing the full score map
        lets tests assert the entire ranking, not merely the winner.
        """
        if not self.children:
            return {}
        total = self.child_visit_total()
        # EPS inside the sqrt, unconditionally — see the EPS comment above.
        sqrt_total = math.sqrt(total + EPS)
        return {
            action: puct_score(
                child.prior,
                child.visit_count,
                child.value_sum,
                sqrt_total,
                c_puct,
            )
            for action, child in self.children.items()
        }

    def select_child(self, c_puct: float) -> tuple[int, Node]:
        """Return ``(action, child)`` maximizing the PUCT score.

        Built on :meth:`child_scores` so there is a single formula path. The
        tie-break is deterministic LOWEST action index: keys are iterated in
        ascending sorted order and the incumbent best is replaced only on a
        STRICT ``score > best_score`` (never ``>=``), so equal scores keep the
        lowest index regardless of dict insertion order.

        Raises:
            ValueError: on a leaf (no children) — never returns a sentinel/None.
        """
        if not self.children:
            raise ValueError("select_child on a leaf (unexpanded) node")
        scores = self.child_scores(c_puct)
        best_action: int | None = None
        best_score = -math.inf
        for action in sorted(scores):  # ascending index == deterministic tie-break
            s = scores[action]
            if s > best_score:  # STRICT > keeps the lowest index on ties
                best_score = s
                best_action = action
        # best_action is non-None here: children is non-empty, so the loop runs
        # at least once and any finite score beats the -inf seed.
        assert best_action is not None
        return best_action, self.children[best_action]

    def __repr__(self) -> str:
        return (
            f"Node(P={self.prior:.3f}, N={self.visit_count}, "
            f"W={self.value_sum:.3f}, Q={self.q:.3f}, "
            f"children={len(self.children)})"
        )


# =========================================================================== #
# Phase 3.2 — the full select -> expand -> evaluate -> backup search loop.
# =========================================================================== #
#
# Everything below builds on the FROZEN 3.1 core above without changing any of
# its behavior. The new surface is duck-typed: the search loop steps a
# ``SearchState`` (the game) and queries an ``Evaluator`` (the network), neither
# of which this file imports — they are passed in. That keeps mcts.py pure
# stdlib (only ``math`` / ``typing`` / ``dataclasses``) and the loop unit-
# testable against tiny hand-built toy games with no torch / engine present.


# ``Tensor`` / ``Mask`` are documentation-only aliases. This module never
# constructs or inspects a tensor — it only forwards whatever ``encode()`` /
# ``legal_mask()`` return straight into the injected wrapper — so we keep them as
# bare ``object`` rather than importing torch (which is forbidden here). For
# Quoridor these are a ``(7, 9, 9)`` float input tensor and a ``(140,)`` bool
# mask, but the loop neither knows nor cares.
Tensor = object
Mask = object


class SearchState(Protocol):
    """The minimum game contract the MCTS loop steps through (duck-typed).

    A ``SearchState`` is one node of the game tree from the search's point of
    view. The loop holds the root state, then walks DOWN by repeatedly calling
    :meth:`apply`, and at a leaf asks either the evaluator (non-terminal) or
    :meth:`terminal_value` (terminal). It is a :class:`typing.Protocol`, so any
    object exposing these three methods qualifies — no inheritance required;
    the annotations exist for static checkers and documentation only.
    """

    def is_terminal(self) -> bool:
        """True iff this state is an end-of-game position (no moves to make)."""
        ...

    def apply(self, action: int) -> "SearchState":
        """Return the CHILD state reached by playing ``action``.

        MUST return a fresh state and MUST NOT mutate ``self``. The loop does
        ``state = root_state`` once and then ``state = state.apply(action)``
        repeatedly per simulation; if ``apply`` mutated ``self`` in place, the
        shared ``root_state`` would be corrupted and every simulation after the
        first would start from the wrong position. This immutability is
        load-bearing (pinned by the apply-non-mutation test).
        """
        ...

    def terminal_value(self) -> float:
        """Game outcome in ``[-1, 1]`` from the perspective of the side TO MOVE.

        Called ONLY when :meth:`is_terminal` is True. For Quoridor a terminal
        position is always a LOSS for the side to move (the opponent just
        reached their goal row), so this returns ``-1.0``; the protocol permits
        ``0.0`` for draw-capable games. It is the TRUE outcome and replaces the
        network value at terminal leaves (the net is never consulted there).
        """
        ...


class NetworkSearchState(SearchState, Protocol):
    """A :class:`SearchState` that can also feed the DEFAULT network evaluator.

    The bare :class:`SearchState` contract is enough to *run* the search loop
    against any ``Evaluator``. The default :func:`make_network_evaluator` path,
    however, derives the evaluator inputs from the state itself, so it
    additionally requires these two single-state accessors. Supplying explicit
    ``encode=`` / ``legal=`` overrides to :func:`make_network_evaluator` lifts
    this requirement (then a plain :class:`SearchState` suffices).
    """

    def encode(self) -> Tensor:
        """Return THIS state's input tensor — a single ``(7, 9, 9)`` for Quoridor.

        Must encode exactly ONE state, never a batch:
        :meth:`InferenceWrapper.evaluate` returns ``(dict, float)`` for a single
        input but ``(list, list)`` for a batch, and the latter silently violates
        the :data:`Evaluator` ``(Mapping, float)`` contract.
        """
        ...

    def legal_mask(self) -> Mask:
        """Return THIS state's legal-move mask — a single ``(140,)`` bool row.

        Its True indices MUST be exactly the action ints that :meth:`apply`
        accepts, so the priors the wrapper derives from this mask key over the
        real legal actions (see the :data:`Evaluator` hard contract).
        """
        ...


# The evaluator turns a non-terminal ``SearchState`` into AlphaZero's
# (policy, value) pair: ``(priors {action: prior} over the state's LEGAL
# actions, value in [-1, 1] from the side-to-move perspective)``. This is
# exactly the tuple :meth:`InferenceWrapper.evaluate` returns for a single
# input, which is why :func:`make_network_evaluator` is a thin adapter.
#
# HARD CONTRACT (the loop TRUSTS, does not fully validate, this):
#   * Prior KEYS must be exactly the legal actions of the passed state, i.e. the
#     action ints ``state.apply()`` accepts. If a prior keys an illegal/unknown
#     action, :meth:`Node.expand` happily builds a child for it that
#     :meth:`Node.select_child` may later pick, and ``state.apply()`` then fails
#     far from the real cause. :func:`run_mcts` only guards the empty-priors
#     case; :func:`make_network_evaluator` is automatically safe because it
#     derives the keys from ``legal_mask()``.
#   * The value must already lie in ``[-1, 1]`` — :func:`run_mcts` does NOT clamp
#     (clamping is out of 3.2 scope); it trusts the wrapper's tanh range.
Evaluator = Callable[["SearchState"], "tuple[Mapping[int, float], float]"]


def make_network_evaluator(
    wrapper,
    *,
    encode: Callable[["SearchState"], Tensor] | None = None,
    legal: Callable[["SearchState"], Mask] | None = None,
) -> Evaluator:
    """Adapt a Phase-2.4 ``InferenceWrapper`` into an :data:`Evaluator`.

    This is the glue that satisfies STAGES.md's "evaluate (via 2.4)": it returns
    a one-argument callable mapping a single ``SearchState`` to
    ``(priors, value)`` by calling ``wrapper.evaluate(encode(state),
    legal(state))``. Because the wrapper masks + softmaxes over the legal mask,
    the resulting priors are guaranteed to key ONLY over legal actions, so the
    evaluator is automatically safe under the :data:`Evaluator` hard contract.

    By default the per-state inputs come from the state itself —
    ``state.encode()`` and ``state.legal_mask()`` (the
    :class:`NetworkSearchState` contract). Pass ``encode=`` / ``legal=`` to
    override either getter with an arbitrary ``state -> tensor`` /
    ``state -> mask`` callable; this lets a state that does NOT expose those
    methods still be searched (the override path).

    This function imports nothing from torch — it merely *calls* the wrapper it
    is handed. Each call evaluates a SINGLE state, so the wrapper returns the
    single-input ``(dict, float)`` shape the loop expects (never the batch
    ``(list, list)`` shape).
    """
    enc = encode if encode is not None else (lambda s: s.encode())
    lgl = legal if legal is not None else (lambda s: s.legal_mask())

    def evaluator(state: "SearchState") -> "tuple[Mapping[int, float], float]":
        return wrapper.evaluate(enc(state), lgl(state))

    return evaluator


# Default exploration constant. Tunable; AlphaZero papers use values around
# 1.0-4.0 and often a visit-dependent schedule. 3.2 ships a single flat
# constant and leaves any schedule to 3.3 — ``run_mcts`` accepts a ``c_puct``
# override so callers (and 3.3) need not touch this default.
DEFAULT_C_PUCT: float = 1.5


@dataclass
class SearchResult:
    """The outcome of one :func:`run_mcts` call — the improved policy + choice.

    Attributes:
        root: The root :class:`Node` of the searched tree (returned so callers
            can reuse it for tree-reuse / inspect child stats).
        visit_counts: ``{root_action: N}`` for EVERY root child — i.e. every
            legal root move, INCLUDING ones never selected, which appear with
            count ``0``. Built as ``{a: c.visit_count for a, c in
            root.children.items()}``; this is the raw search policy.
        best_action: The most-visited root action, ties broken to the LOWEST
            index (mirroring :meth:`Node.select_child`). Follows VISIT COUNTS,
            not Q — the AlphaZero play rule.
        total_simulations: The number of simulations run by THIS call
            (``n_simulations``). NOTE: with a reused root this UNDER-reports the
            tree's cumulative visits (``root.visit_count`` may exceed it); that
            is intentional for 3.2 — it is the this-call count, not a redefinition
            from ``root.visit_count``.
    """

    root: Node
    visit_counts: dict[int, int] = field(default_factory=dict)
    best_action: int = -1
    total_simulations: int = 0

    def policy(self) -> dict[int, float]:
        """Return ``visit_counts`` normalized to sum 1 — the tau=1 policy.

        Keys equal those of :attr:`visit_counts` (all root children); zero-visit
        children get probability ``0.0``. GUARD: if the total visit count is 0
        (only possible for an empty / never-run result) returns ``{}`` rather
        than fabricating a uniform distribution over moves it never explored —
        an empty result has no well-defined distribution.
        """
        total = sum(self.visit_counts.values())
        if total == 0:
            return {}
        return {a: c / total for a, c in self.visit_counts.items()}


def run_mcts(
    root_state: "SearchState",
    evaluator: Evaluator,
    *,
    n_simulations: int,
    c_puct: float = DEFAULT_C_PUCT,
    root: Node | None = None,
) -> SearchResult:
    """Run ``n_simulations`` MCTS simulations from ``root_state``.

    Each simulation walks the four AlphaZero phases:

      1. **SELECT** — from the root, repeatedly :meth:`Node.select_child` (PUCT)
         and ``state.apply`` until reaching an unexpanded node or a terminal
         state, recording the visited ``path``.
      2. **EXPAND** — at a non-terminal leaf, call ``evaluator(state)`` for
         ``(priors, value)`` and :meth:`Node.expand` the leaf with the priors.
      3. **EVALUATE** — ``value`` is the evaluator's value at a non-terminal
         leaf, or ``state.terminal_value()`` at a terminal leaf (the net is
         never consulted at terminals).
      4. **BACKUP** — propagate ``value`` up ``path`` with the negamax
         flip-then-add rule below.

    The returned :class:`SearchResult` exposes the root visit counts (improved
    policy) and the most-visited :attr:`~SearchResult.best_action`.

    Backup sign / the negamax rule (do not "fix" this — it is deliberate):
        Frozen 3.1 selection ranks a parent's children by ``child.q =
        value_sum / visit_count`` with NO negation and picks the MAX. For
        "parent picks the move best for the player to move at the parent" to
        hold, every child Node must STORE its value from the perspective of the
        player to move at its PARENT. The evaluator value and
        ``terminal_value()`` are both from the LEAF-to-move perspective, and
        adjacent plies have opposite players, so perspective flips ONCE per
        edge. Hence backup flips BEFORE each add, leaf first::

            v = value
            for n in reversed(path):
                v = -v
                n.visit_count += 1
                n.value_sum  += v

        The leaf stores ``-v_leaf`` (its parent's perspective); its parent
        stores ``+v_leaf``; alternating up to the root.

    ROOT-PERSPECTIVE GOTCHA: ``root.value_sum`` accumulates in the root's
        NONEXISTENT parent's perspective — the OPPONENT of the root player — so
        when the root player is winning ``root.q`` is NEGATIVE. This is harmless
        for 3.2 (selection never reads the root's own stats), but Phase 4
        value-target extraction MUST negate ``root.q`` to recover the root
        position's value.

    Args:
        root_state: The position to search from. Must not be terminal.
        evaluator: A non-terminal ``state -> (priors, value)`` callable. Its
            priors MUST key over the state's legal actions and its value MUST lie
            in ``[-1, 1]`` (trusted, not clamped — see the :data:`Evaluator`
            contract).
        n_simulations: Number of simulations to run this call. Must be >= 1.
        c_puct: Exploration constant passed straight into
            :meth:`Node.select_child`. Defaults to :data:`DEFAULT_C_PUCT`.
        root: Optional existing root for tree reuse. ``None`` -> a fresh
            pre-expanded root. An UNEXPANDED node -> pre-expanded in place. An
            already-EXPANDED node -> reused as-is (priors/visits accumulate;
            enables 3.3 root-noise injection without a re-expand).

    Returns:
        A :class:`SearchResult`. For a FRESH (zeroed) root the visit-sum
        invariant holds: ``sum(visit_counts.values()) == n_simulations`` and
        ``root.visit_count == n_simulations``. For a REUSED root both become
        ``old + n_simulations`` — but this assumes the passed root's OWN stats
        were produced by a prior :func:`run_mcts` (i.e. were already
        consistent). A hand-seeded reuse root whose ``visit_count`` does not
        already equal its children's visit sum keeps that discrepancy; the
        per-call increment is still exactly ``n_simulations``.

    Raises:
        ValueError: if ``n_simulations < 1``, if ``root_state`` is terminal, or
            if the evaluator returns empty priors for a non-terminal leaf (or
            for the root when a fresh / unexpanded root must be pre-expanded).

    Determinism: with a deterministic evaluator and game this function is fully
        deterministic — the selection tie-break, the backup, and the
        best-action tie-break are all deterministic and independent of evaluator
        dict / key ordering.
    """
    # --- Guards ----------------------------------------------------------- #
    # ``< 1`` covers both 0 and negatives in one check.
    if n_simulations < 1:
        raise ValueError(
            f"n_simulations must be >= 1, got {n_simulations}"
        )
    if root_state.is_terminal():
        raise ValueError("cannot search from a terminal state")

    # --- Root init (AZ-standard: the root is always pre-expanded) --------- #
    # Fresh root, or a passed-in root that is not yet expanded: expand it from
    # the evaluator's priors (the value is unused — the root is never a leaf we
    # back up an evaluation FROM; its stats come only from child backups).
    if root is None:
        root = Node()
    if not root.is_expanded:
        priors, _ = evaluator(root_state)
        # Same empty-priors guard as the leaf-expansion path below, raised here
        # with a root-specific message rather than letting Node.expand surface
        # its less-specific "out of Phase 3.1 scope" diagnostic for the root.
        if not priors:
            raise ValueError(
                "evaluator returned empty priors for the root state"
            )
        root.expand(priors)
    # else: an already-expanded root is REUSED verbatim (no re-expand), so prior
    # visits accumulate and 3.3 can inject root noise before calling us.

    # --- Simulation loop -------------------------------------------------- #
    for _ in range(n_simulations):
        # (a) SELECT: descend by PUCT until an unexpanded node or terminal state.
        node = root
        state = root_state
        path = [root]
        # ``not state.is_terminal()`` is DEFENSIVE only: terminal nodes are
        # never expanded, so a normally-built tree exits this loop the moment it
        # reaches a terminal leaf (is_expanded == False there). The clause only
        # guards a hand-built tree that pre-expanded a terminal node — kept so
        # such a tree cannot ``apply`` past the end of the game.
        while node.is_expanded and not state.is_terminal():
            action, node = node.select_child(c_puct)
            state = state.apply(action)  # fresh child state; must not mutate.
            path.append(node)

        # (b) EVALUATE / EXPAND at the leaf.
        if state.is_terminal():
            # True game outcome (leaf-to-move perspective). The net is NOT
            # consulted and the terminal node is NOT expanded.
            value = state.terminal_value()
        else:
            priors, value = evaluator(state)
            if not priors:
                raise ValueError(
                    "evaluator returned empty priors for a non-terminal state"
                )
            node.expand(priors)
        # ``value`` is from the perspective of the player TO MOVE at the leaf.

        # (c) BACKUP: negamax flip-then-add (see the docstring's sign reasoning).
        # The flip happens BEFORE the add, including at the leaf, so each node
        # stores its value from its PARENT's perspective and the frozen,
        # non-negating selection ranks children correctly. NOTE: the root ends
        # up storing in its nonexistent parent's (opponent's) perspective — see
        # the ROOT-PERSPECTIVE GOTCHA above; Phase 4 must negate root.q.
        v = value
        for n in reversed(path):
            v = -v
            n.visit_count += 1
            n.value_sum += v

    # --- Assemble the result --------------------------------------------- #
    # Keys == ALL root children (every legal root move), zero-visit ones too.
    visit_counts = {a: c.visit_count for a, c in root.children.items()}

    # best_action mirrors select_child's tie-break: iterate keys in ascending
    # order, replace the incumbent only on a STRICT ``>`` so equal visit counts
    # keep the LOWEST index. Follows VISIT COUNTS, not Q.
    best_action = -1
    best_visits = -1
    for action in sorted(visit_counts):
        v_count = visit_counts[action]
        if v_count > best_visits:
            best_visits = v_count
            best_action = action

    return SearchResult(
        root=root,
        visit_counts=visit_counts,
        best_action=best_action,
        total_simulations=n_simulations,  # this-call count (see field docstring)
    )
