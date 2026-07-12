"""Export the Ka TF1 graph (x -> p_tf, y) to ONNX for onnxruntime-gpu serving.

Run from ka/src in the winenv:
  cd ka/src && ../winenv/Scripts/python.exe ../export_ka_onnx.py \
      --ckpt ../app/quoridor241221/application_data/parameter/epoch4100.ckpt \
      --out ../ka_epoch4100.onnx
Prints the input/output tensor names the server shim needs.
"""

import argparse
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("DML_VISIBLE_DEVICES", "-1")

sys.path.insert(0, os.getcwd())

import tensorflow.compat.v1 as tf  # noqa: E402
import tf2onnx  # noqa: E402
from CNNAI import CNNAI  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ai = CNNAI(0, search_nodes=1, use_mix_precision=False)
    ai.load(args.ckpt)
    print(f"x={ai.x.name} p_tf={ai.p_tf.name} y={ai.y.name}")

    graph_def = tf.graph_util.convert_variables_to_constants(
        ai.sess,
        ai.sess.graph.as_graph_def(),
        [ai.p_tf.op.name, ai.y.op.name],
    )
    model, _ = tf2onnx.convert.from_graph_def(
        graph_def,
        input_names=[ai.x.name],
        output_names=[ai.p_tf.name, ai.y.name],
        opset=17,
    )
    with open(args.out, "wb") as f:
        f.write(model.SerializeToString())
    print(f"wrote {args.out} ({os.path.getsize(args.out)} bytes)")


if __name__ == "__main__":
    main()
