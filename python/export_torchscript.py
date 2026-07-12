"""Export the QuoridorNet to a TorchScript module the Rust tch evaluator loads.

Run recipe (Windows):
    $env:LIBTORCH_USE_PYTORCH="1"
    python python/export_torchscript.py
then for Rust: prepend torch\\lib to PATH and
    cargo run --features nn --bin selfplay

We use ``torch.jit.trace`` (NOT ``torch.jit.script``): scripting fails on the
forward shape guard, while tracing round-trips bit-exact for this fixed (B,7,9,9)
input. A libtorch-2.10 CModule loads the traced module natively.
"""

import os

import torch

from quoridor_az.network import build_network, config_from_env


def main() -> None:
    cfg = config_from_env()
    net = build_network(cfg).eval()
    n_params = sum(p.numel() for p in net.parameters())
    print(f"arch: {cfg.blocks} blocks x {cfg.filters} filters "
          f"(policy_ch={cfg.policy_channels}, value_hidden={cfg.value_hidden}) "
          f"= {n_params} params")
    example = torch.zeros(1, cfg.in_planes, cfg.board_size, cfg.board_size)
    traced = torch.jit.trace(net, example)  # trace, NOT script

    out_dir = os.path.join("python", "artifacts")
    os.makedirs(out_dir, exist_ok=True)
    out = os.environ.get("QUORIDOR_MODEL_OUT") or os.path.join(out_dir, "model.pt")
    traced.save(out)

    print(f"saved {os.path.abspath(out)}")
    print(
        "Rust: set LIBTORCH_USE_PYTORCH=1, prepend torch\\lib to PATH, "
        "cargo run --features nn --bin selfplay"
    )


if __name__ == "__main__":
    main()
