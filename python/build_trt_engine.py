"""Build a TensorRT ``.plan`` from the masked-softmax ONNX (export_trt_onnx.py).

One STRONGLY-TYPED network (TRT 11: precision follows the ONNX dtypes — fp16
trunk, fp32 mask math + softmax) with ONE dynamic-shape profile
(min 1 / opt OPT / max MAX). The probe (docs/trt_probe.md §3/§6) measured a
single min1/opt256/max4096 profile within ~2% of a dedicated opt-1024 engine at
every batch size, and builds at 6.7–9.2 s on the GB10 — per-promotion rebuilds
are cheap.

The plan is written atomically (tmp + rename) so a watcher/generator never
deserializes a half-written engine.

Usage: python3 python/build_trt_engine.py <in.onnx> <out.plan> [opt=256] [max=4096]
"""

import os
import sys
import time

import tensorrt as trt


def main():
    if len(sys.argv) < 3:
        print(
            "usage: build_trt_engine.py <in.onnx> <out.plan> [opt=256] [max=4096]",
            file=sys.stderr,
        )
        sys.exit(2)
    onnx_path, plan_path = sys.argv[1], sys.argv[2]
    opt_b = int(sys.argv[3]) if len(sys.argv) > 3 else 256
    max_b = int(sys.argv[4]) if len(sys.argv) > 4 else 4096

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print("PARSE ERROR:", parser.get_error(i), file=sys.stderr)
            sys.exit(1)

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        shp = tuple(inp.shape[1:])
        profile.set_shape(inp.name, (1, *shp), (opt_b, *shp), (max_b, *shp))
        print(f"profile {inp.name}: min (1,{shp}) opt ({opt_b},{shp}) max ({max_b},{shp})")
    config.add_optimization_profile(profile)

    t0 = time.perf_counter()
    plan = builder.build_serialized_network(network, config)
    dt = time.perf_counter() - t0
    if plan is None:
        print("BUILD FAILED", file=sys.stderr)
        sys.exit(1)
    tmp = plan_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(plan)
    os.replace(tmp, plan_path)
    print(
        f"built {plan_path} in {dt:.1f}s "
        f"({os.path.getsize(plan_path) / 1e6:.1f} MB, opt {opt_b}, max {max_b})"
    )


if __name__ == "__main__":
    main()
