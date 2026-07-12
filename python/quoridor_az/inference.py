"""Quoridor AlphaZero inference wrapper (Phase 2.4).

This module owns the *inference boundary* between the network and the search /
self-play code. :class:`QuoridorNet` (Phase 2.3) emits **raw, unmasked,
pre-softmax** policy logits and a tanh value; turning those into a usable,
legal-only move distribution is intentionally NOT the network's job. This
wrapper does exactly that:

    forward net  ->  (logits (B,140), value (B,1))
        -> mask illegal actions (set their logit to -inf)
        -> softmax per row (illegal entries collapse to probability 0)
        -> return per-row {legal_action_index: probability}, value float

**No-binding boundary.** There is no Rust<->Python binding (no pyo3 /
pyproject). The Rust engine owns ``state -> encoded tensor`` and
``state -> legal mask``; this wrapper never calls into Rust. Its input boundary
is an *already-encoded* state tensor (CHW ``(7,9,9)`` or the flat ``(567,)``
buffer the Rust encoder emits) plus a legal-move spec (a boolean mask or a list
of legal action indices). That keeps the Python side a standalone, pure-torch
component testable without the engine.

Done-criterion (Phase 2.4): for every row return a valid probability
distribution over **legal moves only** (illegal actions never appear, the
listed probabilities sum to ~1.0) and a value in ``[-1, 1]``.
"""

from __future__ import annotations

from typing import Sequence, Union

import torch
import torch.nn as nn

from . import constants as C

__all__ = [
    "InferenceWrapper",
    "build_inference_wrapper",
]

# Type aliases for the public surface (documentation only — torch-only at runtime).
StatesLike = Union[torch.Tensor, "Sequence", object]
LegalLike = Union[torch.Tensor, "Sequence", object]


class InferenceWrapper:
    """Wrap a policy+value net into a legal-masked, batched evaluator.

    The wrapped ``net`` must return the fixed 2-tuple ``(policy_logits, value)``
    with shapes ``(B, N_ACTIONS)`` and ``(B, 1)`` — typically
    :class:`quoridor_az.QuoridorNet`. The wrapper moves the net to ``device``,
    puts it in eval mode, and exposes :meth:`evaluate` (aliased by
    :meth:`__call__`) which runs forward, applies the legal mask, softmaxes per
    row, and returns per-row ``(policy_dict, value_float)``.
    """

    def __init__(
        self,
        net: nn.Module,
        device: torch.device | str | None = None,
        *,
        autocast: bool = False,
    ) -> None:
        # Resolve the target device: explicit arg wins; otherwise follow the
        # net's own parameters; fall back to CPU for a param-less net (e.g. a
        # stub/mock) since next(...) would raise StopIteration.
        if device is None:
            try:
                device = next(net.parameters()).device
            except StopIteration:
                device = torch.device("cpu")
        self.device = torch.device(device)

        # Move + eval: inference must never run BatchNorm in training mode.
        self.net = net.to(self.device)
        self.net.eval()

        self.n_actions = C.N_ACTIONS
        # autocast only helps (and is only valid) on CUDA; ignore it otherwise.
        self._autocast = bool(autocast) and self.device.type == "cuda"

    # -- input coercion -----------------------------------------------------
    def _coerce_states(self, states: StatesLike) -> tuple[torch.Tensor, bool]:
        """Coerce ``states`` to a ``(B, 7, 9, 9)`` float32 tensor on device.

        Returns ``(tensor, is_batch)`` where ``is_batch`` records whether the
        caller passed a batch (so the return shaping can match): ndim 1
        ``(567,)`` or 3 ``(7,9,9)`` => SINGLE; ndim 2 ``(B,567)`` or ndim 4
        ``(B,7,9,9)`` => BATCH.
        """
        # torch.as_tensor already accepts torch tensors, numpy arrays and nested
        # lists, so we don't need numpy here.
        t = torch.as_tensor(states, dtype=torch.float32)
        ndim = t.dim()

        if ndim == 1:
            # Single flat encoder buffer (567,) -> (1, 7, 9, 9).
            if t.shape[0] != C.TENSOR_LEN:
                raise ValueError(
                    f"single flat state must have length {C.TENSOR_LEN}, "
                    f"got shape {tuple(t.shape)}"
                )
            t = t.view(1, C.N_PLANES, C.BOARD, C.BOARD)
            is_batch = False
        elif ndim == 3:
            # Single CHW state (7,9,9) -> (1, 7, 9, 9).
            if tuple(t.shape) != (C.N_PLANES, C.BOARD, C.BOARD):
                raise ValueError(
                    f"single CHW state must have shape "
                    f"({C.N_PLANES},{C.BOARD},{C.BOARD}), got {tuple(t.shape)}"
                )
            t = t.unsqueeze(0)
            is_batch = False
        elif ndim == 2:
            # Batch of flat buffers (B, 567) -> (B, 7, 9, 9).
            if t.shape[1] != C.TENSOR_LEN:
                raise ValueError(
                    f"batched flat states must have shape (B,{C.TENSOR_LEN}), "
                    f"got {tuple(t.shape)}"
                )
            t = t.view(t.shape[0], C.N_PLANES, C.BOARD, C.BOARD)
            is_batch = True
        elif ndim == 4:
            # Batch of CHW states (B, 7, 9, 9).
            if tuple(t.shape[1:]) != (C.N_PLANES, C.BOARD, C.BOARD):
                raise ValueError(
                    f"batched CHW states must have shape "
                    f"(B,{C.N_PLANES},{C.BOARD},{C.BOARD}), got {tuple(t.shape)}"
                )
            is_batch = True
        else:
            raise ValueError(
                f"states must be (7,9,9)/(567,)/(B,7,9,9)/(B,567); got "
                f"{ndim}D tensor of shape {tuple(t.shape)}"
            )

        return t.to(self.device), is_batch

    def _coerce_legal(
        self, legal: LegalLike, batch_size: int, states_is_batch: bool
    ) -> torch.Tensor:
        """Normalize ``legal`` to a ``(B, 140)`` bool mask aligned with states.

        Accepts either a boolean / 0-1 mask (``(140,)`` single or ``(B,140)``
        batch, any numeric dtype) OR an index list of legal action indices (a
        flat list of ints for single, a sequence of sequences for batch). The
        single-vs-batch shape of ``legal`` must agree with ``states``.
        """
        # --- Index-list form: a list/tuple (not a tensor / ndarray). --------
        # Distinguish "flat list of ints" (single) from "list of lists" (batch)
        # by peeking at the first element.
        if isinstance(legal, (list, tuple)):
            is_index_batch = len(legal) > 0 and isinstance(
                legal[0], (list, tuple, torch.Tensor)
            )
            if is_index_batch:
                rows = [self._indices_to_row(idx) for idx in legal]
                mask = torch.stack(rows, dim=0) if rows else torch.zeros(
                    0, self.n_actions, dtype=torch.bool
                )
                legal_is_batch = True
            else:
                # Flat list of ints -> single row.
                mask = self._indices_to_row(legal).unsqueeze(0)
                legal_is_batch = False
        else:
            # --- Mask form: coerce to a bool tensor. ------------------------
            m = torch.as_tensor(legal)
            mdim = m.dim()
            if mdim == 1:
                if m.shape[0] != self.n_actions:
                    raise ValueError(
                        f"legal mask width must be {self.n_actions}, "
                        f"got {m.shape[0]}"
                    )
                mask = m.unsqueeze(0)
                legal_is_batch = False
            elif mdim == 2:
                if m.shape[1] != self.n_actions:
                    raise ValueError(
                        f"legal mask width must be {self.n_actions}, "
                        f"got {tuple(m.shape)}"
                    )
                mask = m
                legal_is_batch = True
            else:
                raise ValueError(
                    f"legal mask must be (140,) or (B,140); got {mdim}D "
                    f"of shape {tuple(m.shape)}"
                )
            mask = mask.to(torch.bool)

        # The batched-ness of legal must agree with that of states.
        if legal_is_batch != states_is_batch:
            raise ValueError(
                f"states is {'batched' if states_is_batch else 'single'} but "
                f"legal is {'batched' if legal_is_batch else 'single'}; they "
                f"must agree"
            )
        # Batch sizes must line up row-for-row.
        if mask.shape[0] != batch_size:
            raise ValueError(
                f"states batch size {batch_size} != legal batch size "
                f"{mask.shape[0]}"
            )

        return mask.to(self.device)

    def _indices_to_row(self, indices: LegalLike) -> torch.Tensor:
        """Turn a list of legal action indices into one ``(140,)`` bool row."""
        row = torch.zeros(self.n_actions, dtype=torch.bool)
        for raw in indices:
            i = int(raw)
            if i < 0 or i >= self.n_actions:
                raise ValueError(
                    f"legal index {i} out of range [0, {self.n_actions})"
                )
            row[i] = True
        return row

    # -- main entry point ---------------------------------------------------
    @torch.inference_mode()
    def evaluate(self, states: StatesLike, legal: LegalLike):
        """Evaluate ``states`` and return legal-masked policy + value.

        See the module docstring for the full pipeline. SINGLE input returns
        ``(one_dict, one_float)``; BATCH input returns
        ``(list_of_dicts, list_of_floats)``.
        """
        x, is_batch = self._coerce_states(states)
        batch_size = x.shape[0]
        mask = self._coerce_legal(legal, batch_size, is_batch)

        # Forward pass. autocast (CUDA-only) may speed up the conv tower, but we
        # force the masked softmax + value back to float32 below for stability.
        if self._autocast:
            with torch.autocast(device_type="cuda"):
                logits, value = self.net(x)
        else:
            logits, value = self.net(x)

        # Guard zero-legal rows BEFORE softmax: an all-illegal row would make
        # masked_fill produce an all -inf row, and softmax of that is NaN.
        # Non-terminal states always have >=1 legal move; terminal states are
        # scored by MCTS via the true outcome and never reach the net, so an
        # all-illegal row is a caller bug — name the offending row.
        row_has_legal = mask.any(dim=1)
        if not bool(row_has_legal.all()):
            bad = int((~row_has_legal).nonzero(as_tuple=False)[0].item())
            raise ValueError(
                f"row {bad} has zero legal actions; non-terminal states must "
                f"have >=1 legal move (terminal states are handled by MCTS, "
                f"never the net)"
            )

        # Masked softmax: set illegal logits to -inf so softmax assigns them
        # exactly 0 probability. Compute in float32 regardless of autocast dtype.
        logits = logits.float()
        masked = logits.masked_fill(~mask, float("-inf"))
        probs = torch.softmax(masked, dim=1)  # (B, 140), illegal entries == 0

        value = value.float()

        # Build per-row dicts of {legal_action_index: probability}. Only legal
        # indices appear; their probabilities are > 0 and sum to ~1.0.
        policies: list[dict[int, float]] = []
        for r in range(batch_size):
            row_mask = mask[r]
            idxs = row_mask.nonzero(as_tuple=False).flatten().tolist()
            row_probs = probs[r]
            policies.append({int(i): float(row_probs[i]) for i in idxs})

        values = [float(value[r, 0]) for r in range(batch_size)]

        if is_batch:
            return policies, values
        # SINGLE: unwrap the single row.
        return policies[0], values[0]

    # __call__ aliases evaluate for ergonomic call-site usage.
    __call__ = evaluate


def build_inference_wrapper(
    net: nn.Module | None = None,
    device: torch.device | str | None = None,
    **kw,
) -> InferenceWrapper:
    """Construct an :class:`InferenceWrapper`, defaulting to a fresh net.

    If ``net`` is ``None`` a default :class:`quoridor_az.QuoridorNet` is built
    via :func:`quoridor_az.build_network`. Extra keyword args (e.g.
    ``autocast=True``) are forwarded to the :class:`InferenceWrapper`
    constructor.
    """
    if net is None:
        from .network import build_network

        net = build_network()
    return InferenceWrapper(net, device, **kw)
