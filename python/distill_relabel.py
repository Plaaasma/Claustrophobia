"""Relabel a shard corpus with a TEACHER net's outputs for distillation.

Loads every shard under QUORIDOR_CORPUS (same format as pretrain_ddp's
load_corpus), batch-forwards the traced teacher over the states (fp16 CUDA),
and writes a single cache file holding the original states/aux plus the
teacher's soft policy (softmax over all actions) and value as the new
targets. pretrain_ddp.py loads it via QUORIDOR_DISTILL_CACHE and otherwise
trains unchanged — the distillation IS the relabeled data.

Usage: python distill_relabel.py <teacher.pt> <out.npz>
Env:   QUORIDOR_CORPUS (default runs/corpus_v4), QUORIDOR_BATCH (default 1024)
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quoridor_az.constants import N_ACTIONS  # noqa: E402


def main():
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    teacher_path, out_path = sys.argv[1], sys.argv[2]
    corpus = os.environ.get("QUORIDOR_CORPUS", "runs/corpus_v4")
    batch = int(os.environ.get("QUORIDOR_BATCH", "1024"))

    # Reuse the trainer's exact loader (states/pols/vals/aux arrays).
    from pretrain_ddp import load_corpus, TENSOR_LEN  # noqa: E402

    states, _pols, _vals, aux = load_corpus(corpus, rank=0)
    n = len(states)
    planes = TENSOR_LEN // 81

    dev = torch.device("cuda:0")
    teacher = torch.jit.load(teacher_path, map_location=dev).eval()
    teacher = teacher.half()

    pol_out = np.empty((n, N_ACTIONS), dtype=np.float32)
    val_out = np.empty(n, dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n, batch):
            xb = torch.from_numpy(states[i : i + batch]).to(dev)
            xb = xb.reshape(-1, planes, 9, 9).half()
            out = teacher(xb)
            logits, value = out[0].float(), out[1].float()
            # Soft targets over ALL actions — the student's soft-CE loss is
            # already unmasked over the full action space, so illegal actions
            # carry (near-)zero teacher mass and contribute nothing.
            pol_out[i : i + batch] = torch.softmax(logits, dim=1).cpu().numpy()
            val_out[i : i + batch] = value.reshape(-1).cpu().numpy()
            if (i // batch) % 200 == 0:
                print(f"relabel {i}/{n}", flush=True)

    np.savez(
        out_path,
        states=states,
        pols=pol_out,
        vals=val_out,
        aux=aux,
        teacher=os.path.basename(teacher_path),
    )
    print(f"wrote {out_path}: {n} samples relabeled by {teacher_path}")


if __name__ == "__main__":
    main()
