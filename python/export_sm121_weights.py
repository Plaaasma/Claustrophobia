"""Export folded QuoridorNet weights + a parity reference for the sm_121 C++ engine.

Phase: custom CUDA-13 / cuDNN-9 Blackwell engine bring-up. The Rust/Python torch
forward is the ground truth; the hand-written CUDA engine must reproduce the EXACT
raw ``(B, 140)`` logits and ``(B, 1)`` value for the SAME weights. This script
produces everything the engine needs to (a) load the weights and (b) verify parity.

What it writes (all into ``python/artifacts/sm121/``):

  weights.bin            flat little-endian float32 blob, all tensors concatenated
  weights_manifest.json  {name, shape, offset_floats, count, nbytes, dtype, order}
                         per tensor, in dump order, plus global meta describing the
                         forward the engine must implement (BN already folded in).
  parity_inputs.bin      K=8 fixed (8,7,9,9) float32 inputs (engine feeds these).
  parity_logits.bin      torch reference (8,140) float32 raw policy logits.
  parity_value.bin       torch reference (8,1)  float32 tanh value.
  parity_manifest.json   shapes / order / tolerance for the parity dumps.

Key transform — BatchNorm FOLDING. Every ``Conv2d(bias=False) -> BatchNorm2d`` pair
in the net (stem, both convs of every residual block, and the policy/value head 1x1
convs) is fused into a single conv WITH bias, valid because BN is affine in eval mode:

    bn(conv(x)) = gamma * (W*x - mean)/sqrt(var+eps) + beta
                = (W * s) * x + (beta - mean * s)          with  s = gamma/sqrt(var+eps)

so  W' = W * s[:,None,None,None],  b' = beta - mean*s. The engine therefore only ever
runs plain conv(+bias); there is NO BatchNorm at inference. The SE FCs, policy FC and
value FCs are dumped verbatim (no BN attached to them).

Determinism: a fresh ``build_network()`` is seeded and then every parameter AND buffer
(including BN running stats and the normally zero-initialised gamma/SE/value weights)
is filled from a fixed RNG, so EVERY code path is non-trivially exercised by the parity
reference (a vanilla init would leave the tower an identity and the value head a constant
zero, which would not catch engine bugs). The result is fully reproducible.

Run on Spark:  source ~/Quoridor/sparkenv.sh && python3 python/export_sm121_weights.py
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

from quoridor_az.network import build_network, config_from_state_dict
from quoridor_az import constants as C

SEED = 1234
K = 8                      # parity batch size
OUT_DIR = os.path.join("python", "artifacts", "sm121")
PARITY_TOL = 2e-3          # numpy-vs-torch fold consistency; decision-level is 2e-2 (fp32 fold drifts with weight magnitude as training matures)


# --------------------------------------------------------------------------- #
# 1. Build a deterministic, fully-active net.                                 #
# --------------------------------------------------------------------------- #
def build_active_net() -> torch.nn.Module:
    """build_network() with a fixed seed, then randomise all params + buffers.

    The stock ``_init_weights`` zeroes every residual ``bn2`` gamma, every SE
    ``fc2``, and the final value Linear, which makes a fresh net a near-identity
    with value==0 — useless for catching engine bugs. We seed, then overwrite
    those zeros and the BN running stats with fixed RNG draws so the parity
    reference exercises the residual branches, SE recalibration and value MLP.
    """
    torch.manual_seed(SEED)
    net = build_network().eval()
    g = torch.Generator().manual_seed(SEED + 1)

    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                n = m.num_features
                # gamma positive-ish but non-trivial; beta, running stats random.
                m.weight.copy_(0.5 + torch.rand(n, generator=g))          # (0.5,1.5)
                m.bias.copy_(0.1 * torch.randn(n, generator=g))
                m.running_mean.copy_(0.1 * torch.randn(n, generator=g))
                m.running_var.copy_(0.25 + 0.75 * torch.rand(n, generator=g))  # >0
        # Revive the deliberately-zeroed branches.
        for block in net.tower:
            if block.se is not None:
                block.se.fc2.weight.copy_(0.1 * torch.randn_like(block.se.fc2.weight))
                block.se.fc2.bias.copy_(0.1 * torch.randn_like(block.se.fc2.bias))
        # Value head fc2 is scaled SMALL (0.01) on purpose: a 256-wide hidden layer
        # with 0.1*randn weights drives the pre-tanh sum well outside [-3,3], so
        # tanh saturates to +/-1 and the value output becomes bit-identical
        # regardless of trunk rounding — which makes "value parity" vacuous (it
        # passes even if the value path is wrong). 0.01 keeps the pre-tanh argument
        # in tanh's near-linear region so the parity reference actually exercises
        # the value head end-to-end (and a real fp32/fp16 value error would show).
        net.value_head.fc2.weight.copy_(0.01 * torch.randn_like(net.value_head.fc2.weight))
        net.value_head.fc2.bias.copy_(0.02 * torch.randn_like(net.value_head.fc2.bias))
    return net.eval()


# --------------------------------------------------------------------------- #
# 2. BatchNorm folding.                                                       #
# --------------------------------------------------------------------------- #
def fold_conv_bn(conv: torch.nn.Conv2d, bn: torch.nn.BatchNorm2d):
    """Return (W', b') folding ``bn(conv(x))`` into a single conv-with-bias."""
    w = conv.weight.detach().clone()                      # (out,in,kh,kw)
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)   # (out,)
    b0 = conv.bias.detach() if conv.bias is not None else torch.zeros(w.shape[0])
    w_folded = w * s.view(-1, 1, 1, 1)
    b_folded = (b0 - bn.running_mean) * s + bn.bias
    return w_folded.contiguous(), b_folded.contiguous()


def collect_tensors(net: torch.nn.Module):
    """Ordered list of (name, np.ndarray float32) for the engine, BN folded in."""
    t: list[tuple[str, np.ndarray]] = []

    def add(name, tensor):
        t.append((name, tensor.detach().cpu().numpy().astype("<f4")))

    # stem: conv3x3 7->64 (+folded BN)
    w, b = fold_conv_bn(net.stem.conv, net.stem.bn)
    add("stem.conv.weight", w); add("stem.conv.bias", b)

    # tower: each block conv1/bn1, conv2/bn2 folded; SE fc1/fc2 verbatim.
    for i, blk in enumerate(net.tower):
        w1, b1 = fold_conv_bn(blk.conv1, blk.bn1)
        w2, b2 = fold_conv_bn(blk.conv2, blk.bn2)
        add(f"tower.{i}.conv1.weight", w1); add(f"tower.{i}.conv1.bias", b1)
        add(f"tower.{i}.conv2.weight", w2); add(f"tower.{i}.conv2.bias", b2)
        if blk.se is not None:
            add(f"tower.{i}.se.fc1.weight", blk.se.fc1.weight)
            add(f"tower.{i}.se.fc1.bias", blk.se.fc1.bias)
            add(f"tower.{i}.se.fc2.weight", blk.se.fc2.weight)
            add(f"tower.{i}.se.fc2.bias", blk.se.fc2.bias)

    # policy head: conv1x1 64->2 (+folded BN), then FC 162->140 verbatim.
    pw, pb = fold_conv_bn(net.policy_head.conv, net.policy_head.bn)
    add("policy_head.conv.weight", pw); add("policy_head.conv.bias", pb)
    add("policy_head.fc.weight", net.policy_head.fc.weight)
    add("policy_head.fc.bias", net.policy_head.fc.bias)

    # value head: conv1x1 64->1 (+folded BN), FC 81->256, FC 256->1 verbatim.
    vw, vb = fold_conv_bn(net.value_head.conv, net.value_head.bn)
    add("value_head.conv.weight", vw); add("value_head.conv.bias", vb)
    add("value_head.fc1.weight", net.value_head.fc1.weight)
    add("value_head.fc1.bias", net.value_head.fc1.bias)
    add("value_head.fc2.weight", net.value_head.fc2.weight)
    add("value_head.fc2.bias", net.value_head.fc2.bias)
    return t


# --------------------------------------------------------------------------- #
# 3. Independent numpy forward over the FOLDED weights (engine reference algo).#
# --------------------------------------------------------------------------- #
def _conv(x, w, b, pad):
    B, Cin, H, W_ = x.shape
    Cout, _, kh, kw = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    out = np.zeros((B, Cout, H, W_), dtype=np.float64)
    for ki in range(kh):
        for kj in range(kw):
            sl = xp[:, :, ki:ki + H, kj:kj + W_]            # (B,Cin,H,W_)
            out += np.einsum("bihw,oi->bohw", sl, w[:, :, ki, kj])
    return out + b[None, :, None, None]


def _relu(x):
    return np.maximum(x, 0.0)


def _lin(x, w, b):
    return x @ w.T + b


def numpy_forward(td: dict[str, np.ndarray], x: np.ndarray, n_blocks: int):
    """Reproduce QuoridorNet.forward from the folded tensors. Returns (logits,value)."""
    g = {k: v.astype(np.float64) for k, v in td.items()}
    x = x.astype(np.float64)
    # stem
    x = _relu(_conv(x, g["stem.conv.weight"], g["stem.conv.bias"], 1))
    # tower
    for i in range(n_blocks):
        ident = x
        o = _relu(_conv(x, g[f"tower.{i}.conv1.weight"], g[f"tower.{i}.conv1.bias"], 1))
        o = _conv(o, g[f"tower.{i}.conv2.weight"], g[f"tower.{i}.conv2.bias"], 1)
        # SE
        z = o.mean(axis=(2, 3))                              # (B,C)
        a = _relu(_lin(z, g[f"tower.{i}.se.fc1.weight"], g[f"tower.{i}.se.fc1.bias"]))
        e = _lin(a, g[f"tower.{i}.se.fc2.weight"], g[f"tower.{i}.se.fc2.bias"])
        Cf = o.shape[1]
        scale = e[:, :Cf][:, :, None, None]
        bias = e[:, Cf:][:, :, None, None]
        o = (1.0 / (1.0 + np.exp(-scale))) * o + bias
        x = _relu(o + ident)
    # policy head
    p = _relu(_conv(x, g["policy_head.conv.weight"], g["policy_head.conv.bias"], 0))
    p = p.reshape(p.shape[0], -1)                            # channel-major flatten
    logits = _lin(p, g["policy_head.fc.weight"], g["policy_head.fc.bias"])
    # value head
    v = _relu(_conv(x, g["value_head.conv.weight"], g["value_head.conv.bias"], 0))
    v = v.reshape(v.shape[0], -1)
    v = _relu(_lin(v, g["value_head.fc1.weight"], g["value_head.fc1.bias"]))
    v = np.tanh(_lin(v, g["value_head.fc2.weight"], g["value_head.fc2.bias"]))
    return logits.astype(np.float32), v.astype(np.float32)


# --------------------------------------------------------------------------- #
# 3b. LARGE diverse sample -> torch ground-truth reference.                    #
# --------------------------------------------------------------------------- #
LARGE_INPUTS = "large_inputs.bin"
LARGE_STATES_MANIFEST = "large_states_manifest.json"
LARGE_LOGITS = "large_logits.bin"
LARGE_VALUE = "large_value.bin"
LARGE_REF_MANIFEST = "large_ref_manifest.json"


def write_large_reference(net: torch.nn.Module, cfg) -> None:
    """Run the ground-truth torch net (fp32, CPU) over the large encoded sample.

    Reads ``large_inputs.bin`` (produced by ``src/bin/gen_states``) — N real,
    non-terminal encoded GameStates — and dumps ``large_logits.bin`` (N,140) and
    ``large_value.bin`` (N,1) plus a manifest. Reference runs on CPU in fp32 to
    stay bit-consistent with the K=8 reference (the fp32 engine matches that to
    ~1.8e-4). No-op (with a notice) if the sample has not been generated yet.
    """
    in_path = os.path.join(OUT_DIR, LARGE_INPUTS)
    man_path = os.path.join(OUT_DIR, LARGE_STATES_MANIFEST)
    if not (os.path.exists(in_path) and os.path.exists(man_path)):
        print(f"large sample      : SKIP ({LARGE_INPUTS}/{LARGE_STATES_MANIFEST} "
              "not found — run `cargo run --release --bin gen_states` first)")
        return

    with open(man_path) as f:
        states_manifest = json.load(f)
    n = int(states_manifest["n_states"])
    tlen = cfg.in_planes * cfg.board_size * cfg.board_size

    raw = np.fromfile(in_path, dtype="<f4")
    if raw.size != n * tlen:
        raise SystemExit(
            f"{LARGE_INPUTS}: {raw.size} floats != n_states*{tlen} = {n * tlen}"
        )
    inp_np = raw.reshape(n, cfg.in_planes, cfg.board_size, cfg.board_size)

    net = net.to("cpu").eval()
    chunk = 1024
    logits_out = np.empty((n, cfg.n_actions), dtype="<f4")
    value_out = np.empty((n, 1), dtype="<f4")
    with torch.no_grad():
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            x = torch.from_numpy(np.ascontiguousarray(inp_np[s:e])).float()
            lg, vl = net(x)
            logits_out[s:e] = lg.cpu().numpy().astype("<f4")
            value_out[s:e] = vl.cpu().numpy().astype("<f4")

    with open(os.path.join(OUT_DIR, LARGE_LOGITS), "wb") as f:
        f.write(np.ascontiguousarray(logits_out).tobytes())
    with open(os.path.join(OUT_DIR, LARGE_VALUE), "wb") as f:
        f.write(np.ascontiguousarray(value_out).tobytes())

    # Independent numpy-forward cross-check on a subset (guards the dumped ref).
    sub = min(128, n)
    raw_w = np.fromfile(os.path.join(OUT_DIR, "weights.bin"), dtype="<f4")
    with open(os.path.join(OUT_DIR, "weights_manifest.json")) as f:
        wman = json.load(f)
    td = {}
    for mt in wman["tensors"]:
        seg = raw_w[mt["offset_floats"]: mt["offset_floats"] + mt["count"]]
        td[mt["name"]] = seg.reshape(mt["shape"])
    np_l, np_v = numpy_forward(td, inp_np[:sub], cfg.blocks)
    d_l = float(np.max(np.abs(np_l - logits_out[:sub])))
    d_v = float(np.max(np.abs(np_v - value_out[:sub])))

    ref_manifest = {
        "endian": "little", "dtype": "float32", "order": "C",
        "n_states": n,
        "inputs": {"file": LARGE_INPUTS,
                   "shape": [n, cfg.in_planes, cfg.board_size, cfg.board_size]},
        "logits": {"file": LARGE_LOGITS, "shape": [n, cfg.n_actions]},
        "value": {"file": LARGE_VALUE, "shape": [n, 1]},
        "reference": "torch QuoridorNet (BN-folded weights), fp32, CPU — ground truth",
        "tolerance_maxabs_fp32": PARITY_TOL,
        "sampler": states_manifest.get("sampler", ""),
        "seed": states_manifest.get("seed"),
        "depth_buckets": states_manifest.get("depth_buckets"),
        "numpy_crosscheck": {"subset": sub, "max_dlogit": d_l, "max_dvalue": d_v},
        "note": "Engine: feed large_inputs.bin in chunks (batch<=b_max), compare "
                "logits+value to these per mode; fp32 tight, fp16/tf32 reported.",
    }
    with open(os.path.join(OUT_DIR, LARGE_REF_MANIFEST), "w") as f:
        json.dump(ref_manifest, f, indent=2)

    print(f"large sample      : N={n}  inputs {list(inp_np.shape)}")
    print(f"large reference   : logits {list(logits_out.shape)}  "
          f"value {list(value_out.shape)}  (torch fp32 CPU)")
    print(f"large np-vs-torch : max|dlogit|={d_l:.3e}  max|dvalue|={d_v:.3e} "
          f"(subset {sub})")
    val_min, val_max = float(value_out.min()), float(value_out.max())
    print(f"large value range : [{val_min:+.4f}, {val_max:+.4f}]  "
          f"(non-saturated => value path exercised)")


# --------------------------------------------------------------------------- #
# 4. Drive everything: dump, then verify.                                     #
# --------------------------------------------------------------------------- #
def load_checkpoint_net(path: str) -> torch.nn.Module:
    """Rebuild the eager net and load a TRAINED TorchScript checkpoint's weights.

    ``champion.pt`` is a traced ScriptModule; tracing preserves the module
    hierarchy, so its ``state_dict()`` keys match the eager ``build_network()``
    exactly (``strict=True`` guards drift). BN running stats load as trained
    (frozen 0/1 under this project's eval-baked training), so the fold produces
    the SAME conv+bias forward torch serves. This is the path the ORCHESTRATOR
    uses to keep the sm121 engine in lockstep with the live champion; the no-arg
    seeded-random path (build_active_net) remains for engine parity bring-up.
    """
    scripted = torch.jit.load(path, map_location="cpu")
    sd = scripted.state_dict()
    cfg = config_from_state_dict(sd)
    if cfg.filters != 64 or cfg.blocks != 8:
        # The sm121 CUDA engine hardcodes the 64x8 golden arch (descriptors,
        # weight-blob offsets, kernels). A mismatched dump would crash or
        # corrupt engine init INSIDE the trainer process — refuse instead so
        # the orchestrator takes its clean torch fallback.
        raise SystemExit(
            f"sm121 engine supports only 64x8; checkpoint is {cfg.blocks}x{cfg.filters} — torch fallback"
        )
    net = build_network(cfg).eval()
    net.load_state_dict(sd, strict=True)
    return net


def main() -> None:
    import argparse

    global OUT_DIR
    ap = argparse.ArgumentParser(description="sm121 engine weight/parity exporter")
    ap.add_argument("--checkpoint", default=None,
                    help="TorchScript .pt to export (default: seeded-random parity net)")
    ap.add_argument("--out", default=OUT_DIR, help=f"output dir (default {OUT_DIR})")
    args = ap.parse_args()
    OUT_DIR = args.out

    os.makedirs(OUT_DIR, exist_ok=True)
    net = load_checkpoint_net(args.checkpoint) if args.checkpoint else build_active_net()
    cfg = net.config
    n_params = net.num_parameters()

    # --- weights.bin + manifest -------------------------------------------- #
    tensors = collect_tensors(net)
    manifest_tensors = []
    offset = 0  # in float32 elements
    blob = bytearray()
    for name, arr in tensors:
        flat = np.ascontiguousarray(arr).reshape(-1)
        manifest_tensors.append({
            "name": name,
            "shape": list(arr.shape),
            "offset_floats": offset,
            "count": int(flat.size),
            "nbytes": int(flat.nbytes),
            "dtype": "float32",
            "order": "C",       # row-major / C-contiguous
        })
        blob += flat.tobytes()
        offset += int(flat.size)
    weights_path = os.path.join(OUT_DIR, "weights.bin")
    with open(weights_path, "wb") as f:
        f.write(blob)

    weights_manifest = {
        "format": "flat-concat-float32-LE",
        "endian": "little",
        "dtype": "float32",
        "order": "C",
        "total_floats": offset,
        "total_bytes": len(blob),
        "n_tensors": len(manifest_tensors),
        "source_params": n_params,
        "config": {
            "in_planes": cfg.in_planes, "board_size": cfg.board_size,
            "n_actions": cfg.n_actions, "filters": cfg.filters,
            "blocks": cfg.blocks, "se_enabled": cfg.se_enabled,
            "se_ratio": cfg.se_ratio, "se_mode": cfg.se_mode,
            "policy_channels": cfg.policy_channels,
            "value_channels": cfg.value_channels,
            "value_hidden": cfg.value_hidden, "bn_eps": cfg.bn_eps,
            "se_squeeze": max(1, cfg.filters // cfg.se_ratio),
        },
        "forward_contract": [
            "BatchNorm is PRE-FOLDED into the preceding conv (conv has bias now).",
            "stem: conv3x3 pad1 7->64, +bias, ReLU.",
            "block xN: y=ReLU(conv1 pad1)+; o=conv2 pad1; SE(o); ReLU(o+identity).",
            "SE: z=avgpool(o) -> fc1 (C->sq) ReLU -> fc2 (sq->2C); "
            "scale,bias=split; o=sigmoid(scale)*o+bias.",
            "policy: conv1x1 64->2 +bias ReLU, flatten channel-major (2*81=162), "
            "FC 162->140 -> RAW logits (no softmax/mask).",
            "value: conv1x1 64->1 +bias ReLU, flatten 81, FC 81->256 ReLU, "
            "FC 256->1, tanh.",
            "Linear weight is (out,in); y = x @ W^T + b.",
        ],
        "tensors": manifest_tensors,
    }
    with open(os.path.join(OUT_DIR, "weights_manifest.json"), "w") as f:
        json.dump(weights_manifest, f, indent=2)

    # --- parity inputs + torch reference ----------------------------------- #
    g_in = torch.Generator().manual_seed(777)
    inputs = torch.randn(K, cfg.in_planes, cfg.board_size, cfg.board_size,
                         generator=g_in)
    with torch.no_grad():
        ref_logits, ref_value = net(inputs)
    inp_np = inputs.cpu().numpy().astype("<f4")
    logit_np = ref_logits.cpu().numpy().astype("<f4")
    value_np = ref_value.cpu().numpy().astype("<f4")
    with open(os.path.join(OUT_DIR, "parity_inputs.bin"), "wb") as f:
        f.write(np.ascontiguousarray(inp_np).tobytes())
    with open(os.path.join(OUT_DIR, "parity_logits.bin"), "wb") as f:
        f.write(np.ascontiguousarray(logit_np).tobytes())
    with open(os.path.join(OUT_DIR, "parity_value.bin"), "wb") as f:
        f.write(np.ascontiguousarray(value_np).tobytes())
    parity_manifest = {
        "endian": "little", "dtype": "float32", "order": "C",
        "batch": K,
        "inputs": {"file": "parity_inputs.bin",
                   "shape": [K, cfg.in_planes, cfg.board_size, cfg.board_size]},
        "logits": {"file": "parity_logits.bin", "shape": [K, cfg.n_actions]},
        "value": {"file": "parity_value.bin", "shape": [K, 1]},
        "tolerance_maxabs": PARITY_TOL,
        "note": "Engine: load weights.bin, feed parity_inputs.bin, match logits+value.",
    }
    with open(os.path.join(OUT_DIR, "parity_manifest.json"), "w") as f:
        json.dump(parity_manifest, f, indent=2)

    # --- LARGE diverse sample: torch reference ----------------------------- #
    # If src/bin/gen_states has produced large_inputs.bin (N real, non-terminal
    # encoded GameStates spanning opening->endgame), run the SAME ground-truth
    # torch net over it (fp32) and dump reference logits/value so the engine's
    # fp16/tf32/fp32 error can be measured across thousands of states, not 8.
    write_large_reference(net, cfg)

    # --- VERIFY: reload blob, check shapes, numpy-forward vs torch ---------- #
    raw = np.fromfile(weights_path, dtype="<f4")
    assert raw.size == offset, f"blob size {raw.size} != manifest {offset}"
    td: dict[str, np.ndarray] = {}
    for mt in manifest_tensors:
        seg = raw[mt["offset_floats"]: mt["offset_floats"] + mt["count"]]
        assert seg.size == mt["count"], f"{mt['name']} slice size mismatch"
        td[mt["name"]] = seg.reshape(mt["shape"])

    np_logits, np_value = numpy_forward(td, inp_np, cfg.blocks)
    dlog = float(np.max(np.abs(np_logits - logit_np)))
    dval = float(np.max(np.abs(np_value - value_np)))

    print("=== sm121 weight export ===")
    print(f"out dir          : {os.path.abspath(OUT_DIR)}")
    print(f"net params       : {n_params}")
    print(f"tensors dumped   : {len(manifest_tensors)}")
    print(f"weights.bin      : {len(blob)} bytes = {offset} float32")
    print(f"parity batch K   : {K}  inputs {list(inp_np.shape)}")
    print(f"logits shape     : {list(logit_np.shape)}  value {list(value_np.shape)}")
    print(f"reload blob size : {raw.size} float32 (== manifest: "
          f"{raw.size == offset})")
    print(f"numpy-vs-torch   : max|dlogits|={dlog:.3e}  max|dvalue|={dval:.3e}  "
          f"tol={PARITY_TOL:.1e}")
    ok = dlog < PARITY_TOL and dval < PARITY_TOL and raw.size == offset
    print(f"PARITY SELF-CHECK: {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
