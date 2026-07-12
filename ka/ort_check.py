"""Parity + speed check: Ka TF session vs onnxruntime (CUDA) on the exported
ONNX graph. Run from ka/src in the winenv.

  cd ka/src && ../winenv/Scripts/python.exe ../ort_check.py \
      --ckpt ../app/.../epoch4100.ckpt --onnx ../ka_epoch4100.onnx
"""

import argparse
import os
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("DML_VISIBLE_DEVICES", "-1")

sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402

torch_lib = r"C:\Users\Liam\AppData\Local\Programs\Python\Python312\Lib\site-packages\torch\lib"
if os.path.isdir(torch_lib):
    os.add_dll_directory(torch_lib)

import onnxruntime as ort  # noqa: E402
from CNNAI import CNNAI  # noqa: E402
from State import State, State_init, feature_CNN  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--onnx", required=True)
    args = ap.parse_args()

    ai = CNNAI(0, search_nodes=1, use_mix_precision=False)
    ai.load(args.ckpt)

    sess = ort.InferenceSession(
        args.onnx, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    print("ORT providers:", sess.get_providers())
    in_name = sess.get_inputs()[0].name

    # Real start-position feature + random feature-range tensors.
    s = State()
    State_init(s)
    start = feature_CNN(s)[None].astype(np.float32)
    rng = np.random.default_rng(20260709)
    rand = rng.random((63, *start.shape[1:]), dtype=np.float32)
    batch = np.concatenate([start, rand])

    p_tf, y_tf = ai.sess.run([ai.p_tf, ai.y], feed_dict={ai.x: batch})
    p_ort, y_ort = sess.run(None, {in_name: batch})
    print(f"parity: |dp|max={np.abs(p_tf - p_ort).max():.2e} "
          f"|dy|max={np.abs(y_tf - y_ort).max():.2e} "
          f"argmax agree={(p_tf.argmax(1) == p_ort.argmax(1)).mean():.4f}")

    # Speed: batch-32 forwards (Ka's N_PARALLEL) x 100.
    b32 = batch[:32]
    for name, fn in [
        ("tf-cpu ", lambda: ai.sess.run([ai.p_tf, ai.y], feed_dict={ai.x: b32})),
        ("ort-gpu", lambda: sess.run(None, {in_name: b32})),
    ]:
        fn()  # warmup
        t0 = time.time()
        for _ in range(100):
            fn()
        dt = time.time() - t0
        print(f"{name}: {dt * 10:.2f} ms/forward (batch 32) -> ~{32 * 100 / dt:.0f} evals/s")


if __name__ == "__main__":
    main()
