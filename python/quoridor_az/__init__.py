"""quoridor_az — AlphaZero policy/value network + MCTS for Quoridor (Phase 3.2).

The Python side of the "world's best Quoridor bot" project. The game engine is a
pure-Rust crate (``H:\\Quoridor``); this package houses the PyTorch model that
consumes the Rust state encoder's tensors and emits policy + value heads, plus
the MCTS search loop that drives that model.

Public surface:

  * :data:`quoridor_az.constants` — the numeric contract (plane / action
    layout) mirrored bit-for-bit from ``src/encode.rs`` and ``src/action.rs``.
  * :class:`NetConfig`   — frozen dataclass describing a network topology.
  * :class:`QuoridorNet` — the dual-head residual network.
  * :func:`build_network` — convenience factory.
  * :class:`InferenceWrapper` — the Phase-2.4 single/batch evaluation wrapper.
  * :func:`run_mcts` / :class:`SearchResult` — the Phase-3.2 MCTS search loop
    and its result, with :func:`make_network_evaluator` wiring the network in.

Example::

    import torch
    from quoridor_az import QuoridorNet, NetConfig

    net = QuoridorNet(NetConfig()).eval()
    policy_logits, value = net(torch.zeros(2, 7, 9, 9))
    # policy_logits: (2, 140) raw logits;  value: (2, 1) in [-1, 1]
"""

from . import constants
from .inference import InferenceWrapper, build_inference_wrapper
from .mcts import (
    EPS,
    DEFAULT_C_PUCT,
    Evaluator,
    NetworkSearchState,
    Node,
    SearchResult,
    SearchState,
    make_network_evaluator,
    puct_score,
    run_mcts,
)
from .network import (
    ConvBlock,
    NetConfig,
    PolicyHead,
    QuoridorNet,
    ResidualBlock,
    SEBlock,
    ValueHead,
    build_network,
)

__all__ = [
    "constants",
    "NetConfig",
    "QuoridorNet",
    "build_network",
    "ConvBlock",
    "ResidualBlock",
    "SEBlock",
    "PolicyHead",
    "ValueHead",
    "InferenceWrapper",
    "build_inference_wrapper",
    "Node",
    "puct_score",
    "EPS",
    "run_mcts",
    "SearchResult",
    "make_network_evaluator",
    "DEFAULT_C_PUCT",
    "SearchState",
    "NetworkSearchState",
    "Evaluator",
    # Phase 4 wandb sidecar — lazily importable (see __getattr__ below); listed
    # here so `from quoridor_az import *` exposes it, but NOT eagerly imported.
    "wandb_bridge",
]

__version__ = "0.1.0"


def __getattr__(name: str):
    """PEP 562 lazy submodule loader for the Phase-4 wandb sidecar.

    ``quoridor_az.wandb_bridge`` (and ``from quoridor_az import wandb_bridge``)
    resolve on demand via this hook. The sidecar itself imports ``wandb`` only
    lazily (inside its ``main`` / bridge), so touching this attribute does NOT
    pull in wandb either — ``import quoridor_az`` stays fully importable on a box
    without wandb installed.
    """
    if name == "wandb_bridge":
        import importlib

        module = importlib.import_module(f"{__name__}.wandb_bridge")
        globals()[name] = module  # cache so subsequent access skips the hook
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
