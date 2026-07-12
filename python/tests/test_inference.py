"""Tests for the Quoridor AlphaZero inference wrapper (Phase 2.4).

Runs two ways:

  * under pytest:        ``pytest python/tests/test_inference.py``
  * standalone (no deps): ``python python/tests/test_inference.py``

The standalone ``__main__`` runner discovers every ``test_*`` function in this
module, executes it, and prints a PASS/FAIL/SKIP summary — so the suite works on
a machine without pytest installed. GPU tests are guarded by
``torch.cuda.is_available()`` but DO run when CUDA is present.

Scope: this exercises :class:`InferenceWrapper` — the legal-masked, batched
evaluator that turns the network's raw unmasked logits + tanh value into a valid
probability distribution over **legal moves only** and a value in ``[-1, 1]``.
The network itself (Phase 2.3) is covered by ``test_network.py``.
"""

from __future__ import annotations

import math
import os
import sys

import torch
import torch.nn as nn

# Make `quoridor_az` importable whether pytest is launched from the repo root,
# from python/, or the file is run directly: prepend the package's parent dir.
_PYTHON_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

import quoridor_az.constants as C  # noqa: E402
from quoridor_az.network import NetConfig, QuoridorNet  # noqa: E402
from quoridor_az.inference import (  # noqa: E402
    InferenceWrapper,
    build_inference_wrapper,
)

CUDA = torch.cuda.is_available()

# pytest is optional (the suite also runs standalone via __main__). When it IS
# present we use its real skip mechanism for the GPU tests, so a CPU-only runner
# reports SKIP — not a silent PASS that fakes GPU coverage. The string-return
# path below still drives the standalone runner.
try:
    import pytest as _pytest
except ImportError:  # pragma: no cover - exercised only without pytest installed
    _pytest = None


def _skipif_no_cuda(fn):
    """Mark a GPU test skipped under pytest when CUDA is absent (no-op otherwise)."""
    if _pytest is not None:
        return _pytest.mark.skipif(not CUDA, reason="cuda not available")(fn)
    return fn


# --------------------------------------------------------------------------- #
# Helpers.
# --------------------------------------------------------------------------- #
def _net(seed: int = 0) -> QuoridorNet:
    """A real default net, seeded + eval'd for deterministic inference."""
    torch.manual_seed(seed)
    return QuoridorNet(NetConfig()).eval()


def _wrapper(seed: int = 0) -> InferenceWrapper:
    return InferenceWrapper(_net(seed))


def _state(seed: int = 0) -> torch.Tensor:
    """One random CHW (7,9,9) encoded state."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(C.N_PLANES, C.BOARD, C.BOARD, generator=g)


def _mask_from(indices) -> torch.Tensor:
    m = torch.zeros(C.N_ACTIONS, dtype=torch.bool)
    for i in indices:
        m[i] = True
    return m


class _ConstNet(nn.Module):
    """Param-less stub net returning constant logits/value (any batch size).

    Used to make the masked-softmax + value math analytically checkable: zeros
    logits => uniform distribution over legal moves; large +/- logits => a hard
    numerical-stability probe.
    """

    def __init__(self, logit_value=0.0, value=0.0, logit_vector=None):
        super().__init__()
        self.logit_value = logit_value
        self.value = value
        # Optional explicit per-action logit vector (length N_ACTIONS).
        self.logit_vector = logit_vector

    def forward(self, x):
        b = x.shape[0]
        if self.logit_vector is not None:
            logits = self.logit_vector.to(x.dtype).unsqueeze(0).expand(b, -1).clone()
        else:
            logits = torch.full((b, C.N_ACTIONS), float(self.logit_value), dtype=x.dtype)
        value = torch.full((b, 1), float(self.value), dtype=x.dtype)
        return logits, value


# --------------------------------------------------------------------------- #
# 1. Valid distribution (single).
# --------------------------------------------------------------------------- #
def test_valid_distribution_single():
    w = _wrapper()
    legal = [3, 7, 12, 40, 88, 139]
    mask = _mask_from(legal)
    policy, value = w.evaluate(_state(1), mask)

    assert isinstance(policy, dict)
    assert set(policy.keys()).issubset(set(legal))
    assert all(p > 0.0 for p in policy.values())
    assert math.isclose(sum(policy.values()), 1.0, abs_tol=1e-5)
    assert -1.0 <= value <= 1.0


# --------------------------------------------------------------------------- #
# 2. Only-legal keys: no illegal index ever appears.
# --------------------------------------------------------------------------- #
def test_only_legal_keys():
    w = _wrapper()
    legal = [0, 5, 13, 77]
    legal_set = set(legal)
    policy, _ = w.evaluate(_state(2), _mask_from(legal))
    # Every dict key is a legal index, and every legal index is present.
    for k in policy:
        assert k in legal_set
    assert set(policy.keys()) == legal_set


# --------------------------------------------------------------------------- #
# 3. Single legal index => {idx: 1.0}.
# --------------------------------------------------------------------------- #
def test_single_legal_index_is_certain():
    w = _wrapper()
    for idx in (0, 11, 12, 75, 76, 139):
        policy, _ = w.evaluate(_state(idx), [idx])
        assert set(policy.keys()) == {idx}
        assert math.isclose(policy[idx], 1.0, abs_tol=1e-6)


# --------------------------------------------------------------------------- #
# 4. Uniform when logits are zero (analytic, stub net).
# --------------------------------------------------------------------------- #
def test_uniform_when_zero_logits():
    w = InferenceWrapper(_ConstNet(logit_value=0.0, value=0.0))
    legal = [2, 9, 14, 50, 130]
    k = len(legal)
    policy, value = w.evaluate(_state(4), _mask_from(legal))
    assert set(policy.keys()) == set(legal)
    for p in policy.values():
        assert math.isclose(p, 1.0 / k, abs_tol=1e-6)
    assert math.isclose(value, 0.0, abs_tol=1e-7)


# --------------------------------------------------------------------------- #
# 5. Batch == single (eval-mode BN makes rows independent).
# --------------------------------------------------------------------------- #
def test_batch_equals_single():
    w = _wrapper(5)
    states = [_state(10 + i) for i in range(4)]
    legals = [
        [1, 2, 3],
        [0, 50, 100, 139],
        [12, 13, 14, 15, 16],
        [7],
    ]
    masks = [_mask_from(l) for l in legals]

    # Per-sample single evals.
    singles = [w.evaluate(s, m) for s, m in zip(states, masks)]
    single_policies = [p for p, _ in singles]
    single_values = [v for _, v in singles]

    # One batched eval.
    batch_states = torch.stack(states, dim=0)  # (4,7,9,9)
    batch_mask = torch.stack(masks, dim=0)  # (4,140)
    batch_policies, batch_values = w.evaluate(batch_states, batch_mask)

    assert isinstance(batch_policies, list) and isinstance(batch_values, list)
    assert len(batch_policies) == 4 and len(batch_values) == 4
    for sp, bp in zip(single_policies, batch_policies):
        assert set(sp.keys()) == set(bp.keys())
        for k in sp:
            assert math.isclose(sp[k], bp[k], abs_tol=1e-5)
    for sv, bv in zip(single_values, batch_values):
        assert math.isclose(sv, bv, abs_tol=1e-5)


# --------------------------------------------------------------------------- #
# 6. Input flexibility: CHW vs flat, numpy/torch/list, mask vs index-list.
# --------------------------------------------------------------------------- #
def test_input_flexibility():
    w = _wrapper(6)
    state = _state(6)
    legal = [3, 8, 21, 99]
    mask = _mask_from(legal)

    base_policy, base_value = w.evaluate(state, mask)

    # (a) flat (567,) buffer == CHW (7,9,9). The Rust encoder layout is
    # flat = plane*81 + row*9 + col, i.e. exactly state.reshape(-1).
    flat = state.reshape(-1).clone()
    assert flat.shape[0] == C.TENSOR_LEN
    fp, fv = w.evaluate(flat, mask)
    assert set(fp.keys()) == set(base_policy.keys())
    for k in base_policy:
        assert math.isclose(fp[k], base_policy[k], abs_tol=1e-6)
    assert math.isclose(fv, base_value, abs_tol=1e-6)

    # (b) numpy vs torch vs nested list states all agree.
    try:
        import numpy as np
        np_state = state.numpy()
        npp, npv = w.evaluate(np_state, mask)
        for k in base_policy:
            assert math.isclose(npp[k], base_policy[k], abs_tol=1e-6)
        assert math.isclose(npv, base_value, abs_tol=1e-6)
    except ImportError:  # pragma: no cover - numpy is present per env spec
        pass

    list_state = state.tolist()
    lp, lv = w.evaluate(list_state, mask)
    for k in base_policy:
        assert math.isclose(lp[k], base_policy[k], abs_tol=1e-6)
    assert math.isclose(lv, base_value, abs_tol=1e-6)

    # (c) bool mask vs index-list produce identical distributions.
    ip, iv = w.evaluate(state, legal)
    assert set(ip.keys()) == set(base_policy.keys())
    for k in base_policy:
        assert math.isclose(ip[k], base_policy[k], abs_tol=1e-6)
    assert math.isclose(iv, base_value, abs_tol=1e-6)

    # (d) 0/1 int mask behaves like a bool mask.
    int_mask = mask.to(torch.int64)
    intp, _ = w.evaluate(state, int_mask)
    assert set(intp.keys()) == set(base_policy.keys())


# --------------------------------------------------------------------------- #
# 7. Value bounds over many random inputs.
# --------------------------------------------------------------------------- #
def test_value_bounds_random():
    w = _wrapper(7)
    full_mask = torch.ones(C.N_ACTIONS, dtype=torch.bool)
    for i in range(40):
        _, value = w.evaluate(_state(1000 + i), full_mask)
        assert isinstance(value, float)
        assert math.isfinite(value)
        assert -1.0 - 1e-6 <= value <= 1.0 + 1e-6


# --------------------------------------------------------------------------- #
# 8. All-illegal raises (empty index list / all-False mask).
# --------------------------------------------------------------------------- #
def test_all_illegal_raises():
    w = _wrapper(8)
    state = _state(8)

    raised = False
    try:
        w.evaluate(state, torch.zeros(C.N_ACTIONS, dtype=torch.bool))
    except ValueError:
        raised = True
    assert raised, "all-False mask must raise ValueError"

    raised = False
    try:
        w.evaluate(state, [])
    except ValueError:
        raised = True
    assert raised, "empty index list must raise ValueError"


# --------------------------------------------------------------------------- #
# 9. Bad legal: wrong width, out-of-range indices.
# --------------------------------------------------------------------------- #
def test_bad_legal_raises():
    w = _wrapper(9)
    state = _state(9)

    # Mask width != 140.
    for bad_width in (139, 141):
        raised = False
        try:
            w.evaluate(state, torch.ones(bad_width, dtype=torch.bool))
        except ValueError:
            raised = True
        assert raised, f"mask width {bad_width} must raise ValueError"

    # Index >= 140.
    raised = False
    try:
        w.evaluate(state, [0, 140])
    except ValueError:
        raised = True
    assert raised, "index 140 must raise ValueError"

    # Index < 0.
    raised = False
    try:
        w.evaluate(state, [-1, 5])
    except ValueError:
        raised = True
    assert raised, "negative index must raise ValueError"


# --------------------------------------------------------------------------- #
# 10. States/legal batch-size mismatch raises.
# --------------------------------------------------------------------------- #
def test_batch_size_mismatch_raises():
    w = _wrapper(10)
    states = torch.stack([_state(i) for i in range(3)], dim=0)  # B=3
    # Mask batch of 2 != states batch of 3.
    masks = torch.stack(
        [_mask_from([1, 2]), _mask_from([3, 4])], dim=0
    )  # (2,140)
    raised = False
    try:
        w.evaluate(states, masks)
    except ValueError:
        raised = True
    assert raised, "states/legal batch mismatch must raise ValueError"

    # Single states but batched legal must also raise (single-vs-batch disagree).
    raised = False
    try:
        w.evaluate(_state(0), torch.stack([_mask_from([1])], dim=0))
    except ValueError:
        raised = True
    assert raised, "single states + batched legal must raise ValueError"


# --------------------------------------------------------------------------- #
# 11. Determinism: two evals of the same input are bit-identical.
# --------------------------------------------------------------------------- #
def test_determinism():
    w = _wrapper(11)
    state = _state(11)
    legal = [2, 4, 6, 80, 120]
    p1, v1 = w.evaluate(state, legal)
    p2, v2 = w.evaluate(state, legal)
    assert p1.keys() == p2.keys()
    for k in p1:
        # Bit-identical: exact equality, not approximate.
        assert p1[k] == p2[k]
    assert v1 == v2


# --------------------------------------------------------------------------- #
# 12. Numerical stability: huge logits stay finite, sum to 1, no NaN/Inf.
# --------------------------------------------------------------------------- #
def test_numerical_stability_large_logits():
    # Alternate +1e4 / -1e4 across actions so the masked softmax sees extreme
    # values; a naive (non-shifted) softmax would overflow to NaN/Inf.
    vec = torch.tensor(
        [1e4 if i % 2 == 0 else -1e4 for i in range(C.N_ACTIONS)],
        dtype=torch.float32,
    )
    w = InferenceWrapper(_ConstNet(value=0.5, logit_vector=vec))
    legal = [0, 1, 2, 3, 4, 5]  # mix of +1e4 (even) and -1e4 (odd) entries
    policy, value = w.evaluate(_state(12), _mask_from(legal))

    assert set(policy.keys()) == set(legal)
    for p in policy.values():
        assert math.isfinite(p)
        assert 0.0 <= p <= 1.0
    assert math.isclose(sum(policy.values()), 1.0, abs_tol=1e-5)
    # Among legal moves, the +1e4 entries should dominate the -1e4 entries.
    assert policy[0] > policy[1]
    assert math.isfinite(value)


# --------------------------------------------------------------------------- #
# 13. __call__ aliases evaluate.
# --------------------------------------------------------------------------- #
def test_call_aliases_evaluate():
    w = _wrapper(13)
    state = _state(13)
    legal = [1, 9, 50, 130]
    pe, ve = w.evaluate(state, legal)
    pc, vc = w(state, legal)
    assert pe.keys() == pc.keys()
    for k in pe:
        assert pe[k] == pc[k]
    assert ve == vc


# --------------------------------------------------------------------------- #
# 14. Factory build_inference_wrapper() returns a working wrapper.
# --------------------------------------------------------------------------- #
def test_factory_default():
    w = build_inference_wrapper()
    assert isinstance(w, InferenceWrapper)
    legal = [0, 5, 12, 76, 139]
    policy, value = w.evaluate(_state(14), _mask_from(legal))
    assert set(policy.keys()) == set(legal)
    assert math.isclose(sum(policy.values()), 1.0, abs_tol=1e-5)
    assert -1.0 <= value <= 1.0

    # An explicit net is honored too.
    w2 = build_inference_wrapper(_ConstNet(logit_value=0.0, value=0.0))
    p2, v2 = w2.evaluate(_state(14), _mask_from([1, 2]))
    assert math.isclose(p2[1], 0.5, abs_tol=1e-6)
    assert math.isclose(v2, 0.0, abs_tol=1e-7)


# --------------------------------------------------------------------------- #
# 15. Device inference (CPU): device is cpu, outputs are plain python floats.
# --------------------------------------------------------------------------- #
def test_device_cpu_python_floats():
    w = InferenceWrapper(_net(15), device="cpu")
    assert w.device == torch.device("cpu")
    legal = [3, 7, 19, 88]
    policy, value = w.evaluate(_state(15), _mask_from(legal))
    assert isinstance(value, float)
    assert type(value) is float  # not a 0-d tensor / numpy scalar
    for k, p in policy.items():
        assert isinstance(k, int)
        assert isinstance(p, float)
        assert type(p) is float


# --------------------------------------------------------------------------- #
# 16. CUDA: wrapper on cuda returns CPU python floats forming a valid dist.
# --------------------------------------------------------------------------- #
@_skipif_no_cuda
def test_cuda_returns_cpu_floats():
    if not CUDA:
        return "skip: cuda not available"  # standalone-runner path only
    w = InferenceWrapper(_net(16), device="cuda")
    assert w.device.type == "cuda"
    legal = [2, 10, 44, 120, 139]
    # Pass a CPU state; the wrapper must move it to the net's device internally.
    policy, value = w.evaluate(_state(16), _mask_from(legal))
    assert set(policy.keys()) == set(legal)
    for p in policy.values():
        assert type(p) is float
        assert p > 0.0
    assert math.isclose(sum(policy.values()), 1.0, abs_tol=1e-5)
    assert type(value) is float
    assert -1.0 <= value <= 1.0

    # Batched on CUDA too.
    states = torch.stack([_state(16), _state(17)], dim=0)
    masks = torch.stack([_mask_from(legal), _mask_from([0, 1])], dim=0)
    policies, values = w.evaluate(states, masks)
    assert len(policies) == 2 and len(values) == 2
    for pol in policies:
        assert math.isclose(sum(pol.values()), 1.0, abs_tol=1e-5)
    for v in values:
        assert type(v) is float and -1.0 <= v <= 1.0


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
    print(f"running {len(tests)} tests | cuda_available={CUDA}\n")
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
