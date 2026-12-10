"""Export the champion TorchScript net to an ONNX that CoreML runs as one graph.

Same IO contract as export_trt_onnx.py (the `nn-ort` backend serves either):

    x    f32 (N, planes, 9, 9)
    mask f32 (N, actions), 1.0 == illegal
    probs = softmax(logits - mask * 1e9)   # illegal -> exactly 0
    value = value.reshape(N)

The TRT export does not run whole on CoreML: its attention reshapes read
``x.shape``, and the EP rejects ``qkv[0]`` and ``Flatten``. ``CoreMLNet`` uses
constant reshape sizes, ``torch.split`` and ``reshape`` on the same weights.
With the batch dim pinned, as src/nn_ort.rs does per batch size, CoreML runs
every node in one partition.

fp32 trunk by default; ``--fp16`` casts the trunk to half like the TRT export.

Checks before the output is written (on failure at most a ``.tmp`` file
remains): eager rebuild == traced champion; CoreMLNet == eager net, exactly;
ORT CPU on the file vs the traced net (probs and value within tolerance,
masked argmax equal on 256 random legal masks up to reference ties within
tolerance). Then, where the CoreML EP exists, a CoreML compile with CPU
fallback disabled (CPU-only first, then GPU) and its difference from ORT CPU.

Usage: python3 python/export_coreml_onnx.py <champion.pt> <out.onnx> [--fp16]
"""

import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quoridor_az.network import build_network, config_from_state_dict  # noqa: E402


class CoreMLNet(nn.Module):
    """QuoridorNet.forward minus the AuxHead, every reshape at constant sizes
    (batch = -1), plus the TRT export's in-graph masked softmax."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.half_trunk = False
        cfg = net.config
        self.c, self.cells, self.side = cfg.filters, cfg.plane_cells, cfg.board_size

    def se(self, m, u):
        c = self.c
        o = m.fc2(F.relu(m.fc1(u.mean(dim=(2, 3)))))
        if m.mode == "scale_bias":
            return torch.sigmoid(o[:, :c].reshape(-1, c, 1, 1)) * u + o[:, c:].reshape(-1, c, 1, 1)
        return torch.sigmoid(o.reshape(-1, c, 1, 1)) * u

    def block(self, m, x):
        if hasattr(m, "reduce"):  # NestedBottleneckBlock
            out = F.relu(m.bn_r(m.reduce(x)))
            out = F.relu(m.bn1(m.conv1(out)))
            out = m.bn_e(m.expand(F.relu(m.bn2(m.conv2(out)))))
        else:
            out = m.bn2(m.conv2(F.relu(m.bn1(m.conv1(x)))))
        if m.se is not None:
            out = self.se(m.se, out)
        if m.gpool is not None:
            out = m.gpool(out)
        return F.relu(out + x)

    def attn(self, m, t):
        n, c = self.cells, self.c
        # The 3C qkv features are [q | k | v]: split instead of upstream's
        # reshape(b, n, 3, H, hd)[i], whose scalar-index Gather CoreML rejects.
        q, k, v = (
            z.reshape(-1, n, m.n_heads, m.head_dim).transpose(1, 2)
            for z in torch.split(m.qkv(m.ln1(t)), c, dim=2)
        )
        att = torch.softmax((q @ k.transpose(-2, -1)) * m.scale, dim=-1)
        t = t + m.proj((att @ v).transpose(1, 2).reshape(-1, n, c))
        return t + m.mlp_fc2(F.gelu(m.mlp_fc1(m.ln2(t))))

    def logits_value(self, x):
        net, c, n, s = self.net, self.c, self.cells, self.side
        x = net.stem(x)
        for blk in net.tower:
            x = self.block(blk, x)
        if net.attn_tower is not None:
            t = x.reshape(-1, c, n).transpose(1, 2) + net.pos_emb
            for blk in net.attn_tower:
                t = self.attn(blk, t)
            x = t.transpose(1, 2).reshape(-1, c, s, s)
        p = net.policy_head.out(F.relu(net.policy_head.bn(net.policy_head.conv(x))))
        w = s - 1
        logits = torch.cat(
            [p[:, 0:1].reshape(-1, n), p[:, 1:2, :w, :w].reshape(-1, w * w),
             p[:, 2:3, :w, :w].reshape(-1, w * w)],
            dim=1,
        )
        vh = net.value_head
        v = F.relu(vh.bn(vh.conv(x))).reshape(-1, vh.fc1.in_features)
        return logits, torch.tanh(vh.fc2(F.relu(vh.fc1(v))))

    def forward(self, x, mask):
        p, v = self.logits_value(x.half() if self.half_trunk else x)
        p = p.float() - mask * 1e9  # mask: 1.0 == illegal -> -1e9 -> softmax 0
        return torch.softmax(p, dim=1), v.float().reshape(-1)


def test_inputs(planes, side, actions, n):
    """Sparse binary and uniform planes; masks ~70% illegal, >= 1 legal."""
    g = torch.Generator().manual_seed(20260630)
    x = torch.rand(n, planes, side, side, generator=g)
    x[: n // 2] = (x[: n // 2] < 0.15).float()
    mask = (torch.rand(n, actions, generator=g) < 0.7).float()
    mask[torch.arange(n), torch.randint(0, actions, (n,), generator=g)] = 0.0
    return x, mask


def check_rebuild(jit, net, wrapper, x):
    """Eager rebuild ~= traced champion; CoreMLNet == eager net, exactly."""
    with torch.no_grad():
        p_j, v_j = jit(x)[:2]
        p_e, v_e, _ = net(x)
        p_w, v_w = wrapper.logits_value(x)
    dp, dv = (p_j - p_e).abs().max().item(), (v_j - v_e).abs().max().item()
    print(f"eager-vs-jit parity: max|dpolicy|={dp:.2e} max|dvalue|={dv:.2e}")
    assert dp < 1e-4 and dv < 1e-4, "eager rebuild does not match champion"
    assert torch.equal(p_w, p_e) and torch.equal(v_w, v_e), "CoreMLNet differs from the eager net"
    return p_j, v_j


def check_ort_cpu(path, p_j, v_j, x, mask, fp16):
    """ORT CPU on the file vs the traced net's masked softmax. The fp16 bound
    leaves 4x room over champion v1.3.1 (2.3e-3 prob, 1.4e-3 value);
    ort_accept (N=8192 real states) remains the gate."""
    tol = 1e-2 if fp16 else 1e-4
    ref_p = torch.softmax(p_j - mask * 1e9, dim=1).numpy()
    cpu = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    probs, val = cpu.run(None, {"x": x.numpy(), "mask": mask.numpy()})
    dprob = np.abs(probs - ref_p).max()
    dval = np.abs(val - v_j.reshape(-1).numpy()).max()
    pick = probs.argmax(1)
    same = int((pick == ref_p.argmax(1)).sum())
    # A different pick passes only when the reference itself ties it within tol.
    agree = int((ref_p[np.arange(len(x)), pick] >= ref_p.max(1) - tol).sum())
    print(
        f"ort-cpu-vs-jit: max|dprob|={dprob:.2e} max|dvalue|={dval:.2e} "
        f"argmax {same}/{len(x)} equal, {agree}/{len(x)} within tol"
    )
    if not (dprob < tol and dval < tol and agree == len(x)):
        os.unlink(path)
        sys.exit(f"ORT CPU output does not match the champion (tol {tol}); nothing written")
    return cpu


def report_coreml(path, cpu, x, mask):
    """CPU-only compile first: with CPU fallback disabled an unsupported graph
    fails here instead of reaching MPSGraph, which aborts the process on one."""
    if "CoreMLExecutionProvider" not in ort.get_available_providers():
        return
    feed = {"x": x.numpy(), "mask": mask.numpy()}
    pc, vc = cpu.run(None, feed)
    for units in ("CPUOnly", "CPUAndGPU"):
        so = ort.SessionOptions()
        so.add_free_dimension_override_by_name("batch", len(x))
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        prov = ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": units})
        try:
            sess = ort.InferenceSession(path, so, providers=[prov])
            p, v = sess.run(None, feed)
        except Exception as e:  # the file is still valid ONNX; report and stop
            print(f"coreml {units}: not every node runs on CoreML ({str(e)[:200]})")
            return
        assert sess.get_providers()[0] == "CoreMLExecutionProvider", "CoreML EP not in use"
        print(
            f"coreml {units} (batch {len(x)}, every node on CoreML): max|dprob|="
            f"{np.abs(p - pc).max():.2e} max|dvalue|={np.abs(v - vc).max():.2e} "
            f"argmax {int((p.argmax(1) == pc.argmax(1)).sum())}/{len(x)} vs ORT CPU"
        )


def main():
    args = [a for a in sys.argv[1:] if a != "--fp16"]
    if len(args) != 2:
        sys.exit("usage: export_coreml_onnx.py <champion.pt> <out.onnx> [--fp16]")
    champion, out = args
    fp16 = "--fp16" in sys.argv

    jit = torch.jit.load(champion, map_location="cpu")
    sd = jit.state_dict()
    cfg = config_from_state_dict(sd)
    print(
        f"arch: {cfg.blocks}x{cfg.filters} attn={cfg.attn_blocks} planes={cfg.in_planes} "
        f"pc={cfg.policy_channels} vh={cfg.value_hidden} trunk={'fp16' if fp16 else 'fp32'}"
    )
    net = build_network(cfg).eval()
    net.load_state_dict(sd)
    wrapper = CoreMLNet(net).eval()
    x, mask = test_inputs(cfg.in_planes, cfg.board_size, cfg.n_actions, 256)
    p_j, v_j = check_rebuild(jit, net, wrapper, x)

    if fp16:
        net.half()
        wrapper.half_trunk = True
    tmp = out + ".tmp"
    torch.onnx.export(
        wrapper,
        (x[:2], mask[:2]),
        tmp,
        input_names=["x", "mask"],
        output_names=["probs", "value"],
        dynamic_axes={k: {0: "batch"} for k in ("x", "mask", "probs", "value")},
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(tmp))
    cpu = check_ort_cpu(tmp, p_j, v_j, x, mask, fp16)
    os.replace(tmp, out)
    print(f"exported {out} ({os.path.getsize(out) / 1e6:.1f} MB, {cfg.n_actions} actions)")
    report_coreml(out, cpu, x[:64], mask[:64])


if __name__ == "__main__":
    main()
