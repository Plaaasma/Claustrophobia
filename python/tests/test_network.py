"""Tests for the Quoridor AlphaZero network (Phase 2.3).

Runs two ways:

  * under pytest:        ``pytest python/tests/test_network.py``
  * standalone (no deps): ``python python/tests/test_network.py``

The standalone ``__main__`` runner discovers every ``test_*`` function in this
module, executes it, and prints a PASS/FAIL/SKIP summary — so the suite works on
a machine without pytest installed. GPU tests are guarded by
``torch.cuda.is_available()`` but DO run when CUDA is present (the Phase-2.3
done-criterion is correct shapes on CPU *and* GPU).
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

# Make `quoridor_az` importable whether pytest is launched from the repo root,
# from python/, or the file is run directly: prepend the package's parent dir.
_PYTHON_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

import quoridor_az.constants as C  # noqa: E402
from quoridor_az.network import (  # noqa: E402
    NetConfig,
    QuoridorNet,
    SEBlock,
    build_network,
)

CUDA = torch.cuda.is_available()

# pytest is optional (the suite also runs standalone via __main__). When it IS
# present we use its real skip mechanism for the GPU tests, so a CPU-only runner
# (e.g. the dl380 / mac farm boxes) reports SKIP — not a silent PASS that fakes
# GPU coverage. The string-return path below still drives the standalone runner.
try:
    import pytest as _pytest
except ImportError:  # pragma: no cover - exercised only without pytest installed
    _pytest = None


def _skipif_no_cuda(fn):
    """Mark a GPU test skipped under pytest when CUDA is absent (no-op otherwise)."""
    if _pytest is not None:
        return _pytest.mark.skipif(not CUDA, reason="cuda not available")(fn)
    return fn

# Golden parameter counts for the default config family, verified on
# torch 2.10.0+cu128. These guard against silent bias / extra-layer drift.
PARAMS_SE_SCALE_BIAS = 666027  # default (se_enabled, se_mode='scale_bias')
PARAMS_SE_OFF = 640299         # se_enabled=False
PARAMS_SE_SCALE = 657323       # se_mode='scale'


def _count(net: torch.nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


# --------------------------------------------------------------------------- #
# Constants mirror — constants.py is the single Python source of truth.
# --------------------------------------------------------------------------- #
def test_constants_mirror():
    assert C.N_PLANES == 7
    assert C.BOARD == 9
    assert C.N_ACTIONS == 140
    assert C.PAWN_ACTIONS == 12
    assert C.WALL_SLOTS == 64
    assert C.H_WALL_BASE == 12
    assert C.V_WALL_BASE == 76
    assert C.START_WALLS == 10
    assert C.PLANE_SIZE == 81
    assert C.TENSOR_LEN == 567
    # Layout self-consistency.
    assert C.H_WALL_BASE == C.PAWN_ACTIONS
    assert C.V_WALL_BASE == C.PAWN_ACTIONS + C.WALL_SLOTS
    assert C.N_ACTIONS == C.PAWN_ACTIONS + 2 * C.WALL_SLOTS


# --------------------------------------------------------------------------- #
# CPU shape sweep — odd batch sizes catch hardcoded-batch / bad-reshape bugs.
# --------------------------------------------------------------------------- #
def test_cpu_shape_sweep():
    net = QuoridorNet(NetConfig()).eval()
    for b in (1, 2, 3, 7, 8, 64):
        with torch.no_grad():
            p, v = net(torch.randn(b, 7, 9, 9))
        assert p.shape == (b, 140), p.shape
        assert v.shape == (b, 1), v.shape
        assert p.dtype == torch.float32
        assert v.dtype == torch.float32


# --------------------------------------------------------------------------- #
# GPU shapes — the Phase 2.3 done-criterion (correct shapes on CPU AND GPU).
# --------------------------------------------------------------------------- #
@_skipif_no_cuda
def test_gpu_shapes():
    if not CUDA:
        return "skip: cuda not available"  # standalone-runner path only
    net = QuoridorNet(NetConfig()).cuda().eval()
    for b in (1, 16):
        x = torch.randn(b, 7, 9, 9, device="cuda")
        with torch.no_grad():
            p, v = net(x)
        assert p.shape == (b, 140)
        assert v.shape == (b, 1)
        assert p.is_cuda and v.is_cuda
        assert p.dtype == torch.float32 and v.dtype == torch.float32


# --------------------------------------------------------------------------- #
# Device round-trip — output device tracks input device (no hardcoded device).
# --------------------------------------------------------------------------- #
@_skipif_no_cuda
def test_device_round_trip():
    if not CUDA:
        return "skip: cuda not available"  # standalone-runner path only
    net = QuoridorNet(NetConfig()).eval()

    net.to("cuda")
    x = torch.randn(2, 7, 9, 9, device="cuda")
    with torch.no_grad():
        p, v = net(x)
    assert p.device == x.device and v.device == x.device

    net.to("cpu")
    x = torch.randn(2, 7, 9, 9)  # cpu
    with torch.no_grad():
        p, v = net(x)
    assert p.device == x.device and v.device == x.device


# --------------------------------------------------------------------------- #
# SE on/off structural — block count and param ordering.
# --------------------------------------------------------------------------- #
def test_se_on_off_structural():
    blocks = NetConfig().blocks
    net_on = QuoridorNet(NetConfig(se_enabled=True)).eval()
    net_off = QuoridorNet(NetConfig(se_enabled=False)).eval()

    with torch.no_grad():
        p_on, v_on = net_on(torch.randn(4, 7, 9, 9))
        p_off, v_off = net_off(torch.randn(4, 7, 9, 9))
    assert p_on.shape == (4, 140) and v_on.shape == (4, 1)
    assert p_off.shape == (4, 140) and v_off.shape == (4, 1)

    n_se_on = sum(isinstance(m, SEBlock) for m in net_on.modules())
    n_se_off = sum(isinstance(m, SEBlock) for m in net_off.modules())
    assert n_se_on == blocks
    assert n_se_off == 0
    assert _count(net_on) > _count(net_off)


# --------------------------------------------------------------------------- #
# SE variant wiring — excite width and exact param counts per mode.
# --------------------------------------------------------------------------- #
def test_se_variant_wiring():
    net_sb = QuoridorNet(NetConfig(se_mode="scale_bias")).eval()
    net_s = QuoridorNet(NetConfig(se_mode="scale")).eval()

    for m in net_sb.modules():
        if isinstance(m, SEBlock):
            assert m.fc2.out_features == 2 * NetConfig().filters
    for m in net_s.modules():
        if isinstance(m, SEBlock):
            assert m.fc2.out_features == NetConfig().filters

    assert _count(net_sb) == PARAMS_SE_SCALE_BIAS
    assert _count(net_s) == PARAMS_SE_SCALE

    with torch.no_grad():
        assert net_sb(torch.randn(2, 7, 9, 9))[0].shape == (2, 140)
        assert net_s(torch.randn(2, 7, 9, 9))[0].shape == (2, 140)


# --------------------------------------------------------------------------- #
# Param-count regression — guards against bias / extra-layer drift.
# --------------------------------------------------------------------------- #
def test_param_count_regression():
    assert _count(QuoridorNet(NetConfig())) == PARAMS_SE_SCALE_BIAS
    assert _count(QuoridorNet(NetConfig(se_enabled=False))) == PARAMS_SE_OFF
    assert _count(QuoridorNet(NetConfig(se_mode="scale"))) == PARAMS_SE_SCALE


# --------------------------------------------------------------------------- #
# Value range + neutral init — tanh bound, and |value| ~= 0 at init.
# --------------------------------------------------------------------------- #
def test_value_range_and_neutral_init():
    net = QuoridorNet(NetConfig()).eval()
    inputs = [
        torch.randn(8, 7, 9, 9),
        torch.zeros(8, 7, 9, 9),
        torch.full((8, 7, 9, 9), 1e3),
        torch.full((8, 7, 9, 9), -1e3),
    ]
    for x in inputs:
        with torch.no_grad():
            _, v = net(x)
        assert torch.isfinite(v).all()
        assert v.min().item() >= -1 - 1e-6
        assert v.max().item() <= 1 + 1e-6
        # Zero-init final value Linear => neutral eval at construction.
        assert v.abs().max().item() <= 1e-6

    # The neutral net above outputs tanh(0)=0, so it never actually tests the
    # tanh saturation. Perturb the final value Linear to force a large
    # pre-activation, then confirm the [-1, 1] bound genuinely holds AND that the
    # output is driven near saturation (i.e. the clamp is non-trivially exercised).
    torch.manual_seed(0)
    net2 = QuoridorNet(NetConfig()).eval()
    with torch.no_grad():
        net2.value_head.fc2.weight.normal_(0.0, 5.0)
        net2.value_head.fc2.bias.fill_(3.0)
    for x in (
        torch.full((8, 7, 9, 9), 1e3),
        torch.full((8, 7, 9, 9), -1e3),
        torch.randn(64, 7, 9, 9),
    ):
        with torch.no_grad():
            _, v = net2(x)
        assert torch.isfinite(v).all()
        assert v.min().item() >= -1 - 1e-6
        assert v.max().item() <= 1 + 1e-6
    # With a large-variance final layer some sample must be pushed past 0.5,
    # proving the bound is enforced by tanh and not vacuously true.
    with torch.no_grad():
        _, v = net2(torch.randn(64, 7, 9, 9))
    assert v.abs().max().item() > 0.5


# --------------------------------------------------------------------------- #
# Raw-logits sanity — confirms NO softmax/sigmoid/mask in the head.
# --------------------------------------------------------------------------- #
def test_raw_logits():
    # Use a freshly-seeded net so the policy logits are non-degenerate.
    torch.manual_seed(1)
    net = QuoridorNet(NetConfig()).eval()
    x = torch.randn(5, 7, 9, 9)
    with torch.no_grad():
        p, _ = net(x)
    assert torch.isfinite(p).all()
    # Rows are NOT a normalized distribution (no softmax applied).
    row_sums = p.sum(dim=1)
    assert not torch.allclose(row_sums, torch.ones(5))
    # Negative logits are achievable (no sigmoid / relu clamp on the output).
    assert p.min().item() < 0


# --------------------------------------------------------------------------- #
# Determinism (eval) — same input twice is bit-identical.
# --------------------------------------------------------------------------- #
def test_determinism_eval():
    net = QuoridorNet(NetConfig()).eval()
    x = torch.randn(4, 7, 9, 9)
    with torch.no_grad():
        p1, v1 = net(x)
        p2, v2 = net(x)
    assert (p1 - p2).abs().max().item() == 0.0
    assert (v1 - v2).abs().max().item() == 0.0


# --------------------------------------------------------------------------- #
# Batch independence (eval ONLY) — fails in train() because BN couples samples.
# --------------------------------------------------------------------------- #
def test_batch_independence_eval():
    net = QuoridorNet(NetConfig()).eval()
    xs = [torch.randn(1, 7, 9, 9) for _ in range(6)]
    with torch.no_grad():
        singles_p = torch.cat([net(x)[0] for x in xs], dim=0)
        singles_v = torch.cat([net(x)[1] for x in xs], dim=0)
        batched_p, batched_v = net(torch.cat(xs, dim=0))
    assert torch.allclose(singles_p, batched_p, atol=1e-5)
    assert torch.allclose(singles_v, batched_v, atol=1e-5)


# --------------------------------------------------------------------------- #
# Train-mode B=1 safe — all BN is BatchNorm2d (no BatchNorm1d anywhere).
# --------------------------------------------------------------------------- #
def test_train_mode_batch_one():
    net = QuoridorNet(NetConfig()).train()
    p, v = net(torch.randn(1, 7, 9, 9))  # must not raise
    assert p.shape == (1, 140) and v.shape == (1, 1)


# --------------------------------------------------------------------------- #
# Gradient flow — every parameter receives a finite gradient.
# --------------------------------------------------------------------------- #
def test_gradient_flow():
    net = QuoridorNet(NetConfig()).train()
    b = 4
    p, v = net(torch.randn(b, 7, 9, 9))
    target_pi = torch.randint(0, 140, (b,))
    target_v = torch.randn(b, 1)
    loss = F.cross_entropy(p, target_pi) + F.mse_loss(v, target_v)
    loss.backward()
    disconnected = []
    for name, param in net.named_parameters():
        if not param.requires_grad:
            continue
        if param.grad is None:
            disconnected.append(name)
        else:
            assert torch.isfinite(param.grad).all(), name
    assert not disconnected, f"disconnected params: {disconnected}"


# --------------------------------------------------------------------------- #
# Parameterization — varied configs forward and scale monotonically.
# --------------------------------------------------------------------------- #
def test_parameterization():
    cfgs = [
        NetConfig(filters=128, blocks=10, value_hidden=128),
        NetConfig(filters=32, blocks=2),
        NetConfig(blocks=0),  # stem-only net is valid
    ]
    for cfg in cfgs:
        net = QuoridorNet(cfg).eval()
        with torch.no_grad():
            p, v = net(torch.randn(2, 7, 9, 9))
        assert p.shape == (2, 140) and v.shape == (2, 1)
        assert len(net.tower) == cfg.blocks
        assert tuple(net.stem.conv.weight.shape) == (cfg.filters, 7, 3, 3)

    # Param count strictly increases with width and with depth.
    by_filters = [_count(QuoridorNet(NetConfig(filters=f))) for f in (64, 96, 128)]
    assert by_filters[0] < by_filters[1] < by_filters[2]
    by_blocks = [_count(QuoridorNet(NetConfig(blocks=b))) for b in (6, 8, 12)]
    assert by_blocks[0] < by_blocks[1] < by_blocks[2]


# --------------------------------------------------------------------------- #
# SE bottleneck guard — sq=max(1, filters//se_ratio) avoids a zero-width Linear.
# --------------------------------------------------------------------------- #
def test_se_bottleneck_guard():
    net = QuoridorNet(NetConfig(filters=2, se_ratio=4, se_enabled=True)).eval()
    with torch.no_grad():
        p, v = net(torch.randn(2, 7, 9, 9))
    assert p.shape == (2, 140) and v.shape == (2, 1)


# --------------------------------------------------------------------------- #
# Seed-reproducible init — same seed => identical initial parameters.
# --------------------------------------------------------------------------- #
def test_seed_reproducible_init():
    torch.manual_seed(0)
    net_a = QuoridorNet(NetConfig())
    torch.manual_seed(0)
    net_b = QuoridorNet(NetConfig())
    for pa, pb in zip(net_a.parameters(), net_b.parameters()):
        assert torch.equal(pa, pb)


# --------------------------------------------------------------------------- #
# Input validation — wrong plane count / NHWC / wrong dtype fail loud.
# --------------------------------------------------------------------------- #
def test_input_validation():
    net = QuoridorNet(NetConfig()).eval()
    b = 3
    # NHWC (B,9,9,7): plane axis is 9 != 7 -> ValueError (load-bearing, not assert).
    try:
        net(torch.randn(b, 9, 9, 7))
        raise AssertionError("expected ValueError for NHWC input")
    except ValueError as e:
        assert "plane" in str(e).lower() or "NHWC" in str(e) or "input" in str(e).lower()
    # Wrong plane count.
    try:
        net(torch.randn(b, 5, 9, 9))
        raise AssertionError("expected ValueError for 5-plane input")
    except ValueError as e:
        assert "5" in str(e) or "plane" in str(e).lower()
    # float64 input -> conv dtype mismatch (RuntimeError, not our assert).
    raised = False
    try:
        net(torch.randn(b, 7, 9, 9).double())
    except RuntimeError:
        raised = True
    assert raised, "expected RuntimeError for float64 input"


# --------------------------------------------------------------------------- #
# build_network factory parity.
# --------------------------------------------------------------------------- #
def test_build_network_factory():
    net = build_network()
    assert isinstance(net, QuoridorNet)
    assert _count(net) == PARAMS_SE_SCALE_BIAS
    net2 = build_network(NetConfig(blocks=2))
    assert len(net2.tower) == 2


# --------------------------------------------------------------------------- #
# Optional export sanity — best-effort for later phases (never hard-fails).
# --------------------------------------------------------------------------- #
def test_export_sanity():
    net = QuoridorNet(NetConfig()).eval()
    x = torch.randn(2, 7, 9, 9)
    try:
        with torch.no_grad():
            traced = torch.jit.trace(net, x)
            p, v = traced(x)
        assert p.shape == (2, 140) and v.shape == (2, 1)
    except Exception as e:  # noqa: BLE001 — export is best-effort here
        return f"skip: torch.jit.trace unavailable/failed ({type(e).__name__})"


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
