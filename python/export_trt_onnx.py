"""Export the champion TorchScript net to a TensorRT-ready ONNX.

The integration contract from docs/trt_probe.md §5: the Rust-facing dtypes stay
f32 planes + (u8->f32) illegal mask, and the fp16 precision + masked softmax
live IN-GRAPH, so the engine returns ``(probs, value)`` with the same semantics
as the tch path's ``masked_fill(-inf).softmax(1)``:

    x    f32 (N, planes, 9, 9) --Cast fp16--> trunk (tensor cores) --> logits fp16
    mask f32 (N, actions), 1.0 == illegal
    probs = softmax(logits.float() - mask * 1e9)   # fp32 math; illegal -> exactly 0
    value = value.float().reshape(N)

TRT 11 is strongly typed — precision follows the ONNX dtypes — so the in-graph
``x.half()`` cast IS the fp16 selection (probe §2: TRT 11 removed the
weakly-typed FP16 builder flag). The AuxHead (training-only) is dropped.

The arch is read from the checkpoint via ``config_from_state_dict`` (env-driven,
nothing hardcoded), and the eager fp32 rebuild is asserted bit-close to the
traced champion before the fp16 wrapper is exported.

Usage: python3 python/export_trt_onnx.py <champion.pt> <out.onnx>
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quoridor_az.network import build_network, config_from_state_dict  # noqa: E402


class TrtInferenceWrapper(nn.Module):
    """fp16 trunk + in-graph masked softmax; drops AuxHead.

    Holds the net in fp16; inputs/outputs are f32 (the Rust contract).
    """

    def __init__(self, net_half):
        super().__init__()
        self.net = net_half
        # QUORIDOR_EXPORT_FP32=1 keeps the trunk fp32 (no in-graph half cast) —
        # the INT8 quantizer needs a cast-free base graph (QDQ around the fp16
        # Casts broke the value head: gate read value_mae 0.52).
        self.fp32 = False

    def forward(self, x, mask):
        p, v, _aux = self.net(x if self.fp32 else x.half())
        p = p.float() - mask * 1e9  # mask: 1.0 == illegal -> -1e9 -> softmax 0
        return torch.softmax(p, dim=1), v.float().reshape(-1)


def main():
    if len(sys.argv) != 3:
        print("usage: export_trt_onnx.py <champion.pt> <out.onnx>", file=sys.stderr)
        sys.exit(2)
    champion, out = sys.argv[1], sys.argv[2]

    jit = torch.jit.load(champion, map_location="cpu")
    sd = jit.state_dict()
    cfg = config_from_state_dict(sd)
    print(
        f"arch: {cfg.blocks}x{cfg.filters} planes={cfg.in_planes} "
        f"pc={cfg.policy_channels} vh={cfg.value_hidden}"
    )

    net = build_network(cfg).eval()
    net.load_state_dict(sd)

    # Parity guard (probe method §4.1): the eager fp32 rebuild must match the
    # traced champion before we trust any precision-cast export of it.
    dummy = torch.zeros(2, cfg.in_planes, cfg.board_size, cfg.board_size)
    with torch.no_grad():
        jout = jit(dummy)
        p_j, v_j = jout[0], jout[1]
        p_e, v_e, _ = net(dummy)
    dp = (p_j - p_e).abs().max().item()
    dv = (v_j - v_e).abs().max().item()
    print(f"eager-vs-jit parity: max|dpolicy|={dp:.2e} max|dvalue|={dv:.2e}")
    assert dp < 1e-4 and dv < 1e-4, "eager rebuild does not match champion"

    actions = p_j.shape[1]
    import os
    fp32 = os.environ.get("QUORIDOR_EXPORT_FP32") == "1"
    wrapper = TrtInferenceWrapper(net if fp32 else net.half()).eval()
    if fp32:
        wrapper.fp32 = True
    mask = torch.zeros(2, actions)

    torch.onnx.export(
        wrapper,
        (dummy, mask),
        out,
        input_names=["x", "mask"],
        output_names=["probs", "value"],
        dynamic_axes={
            "x": {0: "batch"},
            "mask": {0: "batch"},
            "probs": {0: "batch"},
            "value": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    import onnx

    m = onnx.load(out)
    onnx.checker.check_model(m)
    print(f"exported {out} ({os.path.getsize(out) / 1e6:.1f} MB, {actions} actions)")

    # Informational smoke check (NOT the acceptance gate — that is trt_accept's
    # N=8192 masked-argmax run): the fp16-on-CPU wrapper vs the fp32 masked
    # softmax of the traced logits.
    with torch.no_grad():
        probs, val = wrapper(dummy, mask)
    ref = torch.softmax(p_j.float(), dim=1)
    print(
        f"wrapper-vs-jit (fp16 CPU, all-legal mask): max|dprob|="
        f"{(probs - ref).abs().max().item():.2e} "
        f"max|dvalue|={(val - v_j.reshape(-1)).abs().max().item():.2e}"
    )


if __name__ == "__main__":
    main()
