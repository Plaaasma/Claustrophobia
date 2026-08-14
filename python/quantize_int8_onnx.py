"""QDQ INT8 quantization of the masked-softmax ONNX (export_trt_onnx.py).

Static post-training quantization over REAL calibration positions (the
`dump_calib` bin: header u32 n / tensor_len / action_count, then n*tensor_len
f32 x-rows and n*action_count f32 mask-rows). Quantizes **Conv only** — the
trunk is ~all of the FLOPs; the policy/value heads, the mask arithmetic and the
softmax keep their original (fp16/fp32) dtypes so the output contract is
unchanged. The result is a strongly-typed QDQ graph TensorRT 11 builds INT8
kernels from (build_trt_engine.py needs no changes).

The plan must then pass the SAME acceptance gate as every fp16 plan
(trt_accept: >=99.5% masked-argmax agreement + value MAE <= 5e-3 vs tch fp32
over 8192 diverse states) or it is refused.

Usage: python quantize_int8_onnx.py <in.onnx> <calib.bin> <out.int8.onnx>
"""

import struct
import sys

import numpy as np
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)


class BinReader(CalibrationDataReader):
    """Feeds (x, mask) batches from the dump_calib raw file."""

    def __init__(self, path, batch=64):
        with open(path, "rb") as f:
            n, tlen, acts = struct.unpack("<III", f.read(12))
            xs = np.frombuffer(f.read(4 * n * tlen), dtype=np.float32).reshape(n, tlen)
            ms = np.frombuffer(f.read(4 * n * acts), dtype=np.float32).reshape(n, acts)
        planes = tlen // 81
        self.xs = xs.reshape(n, planes, 9, 9)
        self.ms = ms
        self.batch = batch
        self.i = 0
        print(f"calib: {n} states, {planes} planes, {acts} actions")

    def get_next(self):
        if self.i >= len(self.xs):
            return None
        j = min(self.i + self.batch, len(self.xs))
        d = {"x": self.xs[self.i : j], "mask": self.ms[self.i : j]}
        self.i = j
        return d

    def rewind(self):
        self.i = 0


def main():
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    in_onnx, calib, out_onnx = sys.argv[1:4]
    import onnx

    # Trunk-only: leave the policy/value heads at full precision (small share of
    # FLOPs, large share of output sensitivity), and keep biases FLOAT — TRT 11
    # strongly-typed refuses the quantizer's default Int32 bias DequantizeLinear.
    model = onnx.load(in_onnx)
    head_nodes = [
        n.name
        for n in model.graph.node
        if n.op_type == "Conv" and ("policy_head" in n.name or "value_head" in n.name)
    ]
    print(f"excluding {len(head_nodes)} head convs: {head_nodes[:4]}…")
    quantize_static(
        in_onnx,
        out_onnx,
        BinReader(calib),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv"],
        nodes_to_exclude=head_nodes,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
        # TRT strongly-typed QDQ: symmetric activations only (zero_point == 0)
        # and float biases (no Int32 DequantizeLinear).
        extra_options={"QuantizeBias": False, "ActivationSymmetric": True},
    )
    print(f"wrote {out_onnx}")


if __name__ == "__main__":
    main()
