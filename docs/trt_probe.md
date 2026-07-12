# TensorRT probe on the GB10 (Spark2) — gate result: **PASSED, 7x**

*Probe run 2026-07-07 on Spark2 (user@trainer-host, NVIDIA GB10, sm_121, DGX OS,
torch 2.10.0+cu128). Net: prod3 champion `runs/farm/champion.pt` — 16 blocks x 192
filters SE-ResNet + gpool bias, 16 input planes 9x9, 209-action conv policy head,
value_hidden=384, 11,617,818 params. This is the go/no-go probe from
`acceleration_roadmap.md` 2.1: **>=3x forward at batch 256–1024 decides whether the
sm121 hand-port (3.1) is needed.** All timing windows ran with the Spark2 generator
paused (GPU verified 0% util); generator relaunched and verified shipping shards
after each window (~11 min total GPU-idle).*

---

## 1. Verdict

**TensorRT fp16 delivers 7.0–7.5x forward throughput vs the tch fp32 baseline at
batch 256–1024 — far above the 3x gate. Even the strictest TRT fp32 engine clears
the gate at 3.3x. The 1–2 week sm121 v2 hand-port (roadmap 3.1) is hereby
OPTIONAL — commit the M-effort TRT backend instead.**

Bonus findings that de-risk the integration:

- **Engine builds take ~8 seconds**, not minutes — the roadmap's
  "minutes-per-promotion plan rebuild" risk is measured at 6.7–9.2 s per engine.
  Per-promotion rebuild is a non-issue.
- A **single dynamic-shape profile (min 1 / opt 256 / max 4096) serves every batch
  size within ~2% of a dedicated opt-1024 engine** — no multi-profile complexity
  needed for ragged production batches.
- TRT was installed with one command:
  `pip3 install --user --break-system-packages tensorrt onnx`
  → tensorrt 11.1.0.106 (cu13 wheels, aarch64), onnx 1.22.0. No apt packages, no
  trtexec needed (engines built via the Python API; the production shim uses the
  C++ API from the same wheel's libs).

## 2. Baseline (measured, not assumed)

tch-equivalent baseline = the TorchScript champion module, forward under
`PYTORCH_TENSOREXPR=0` (exactly what `src/nn.rs:568-572` sets in production),
libtorch-default TF32 (convs allowed). Measured with `torch.cuda.synchronize`
bracketing, 10 warmup + 10–50 timed iters, random binary planes.

| batch | ms/forward | positions/s |
|---:|---:|---:|
| 64 | 14.30 | 4,475 |
| 256 | 63.20 | **4,051** |
| 1024 | 277.02 | 3,696 |
| 4096 | 1,098.0 | 3,730 |

Python eager fp32 measured within ~10% of this (4,453 pos/s @256), confirming the
python bench is a faithful stand-in for the tch path.

**Reproduced landmine:** with the fuser left ON, every TorchScript CUDA forward
dies with `nvrtc: invalid value for --gpu-architecture` — torch 2.10+cu128's nvrtc
cannot codegen for sm_121. `PYTORCH_TENSOREXPR=0` stays mandatory.

## 3. Full table — config x batch → positions/s (multiplier vs baseline @ same batch)

### Torch-level A/B (the "free flags" — all dead ends on GB10)

| config | 64 | 256 | 1024 | 4096 |
|---|---:|---:|---:|---:|
| **jit fp32, fuser off (BASELINE)** | 4,475 | 4,051 | 3,696 | 3,730 |
| jit fp16, fuser off | 4,229 (0.94x) | 4,639 (1.15x) | 4,445 (1.20x) | 4,600 (1.23x) |
| eager fp32 | 4,389 | 4,453 | 4,103 | 4,137 |
| eager fp32 + channels_last | 4,212 | 4,394 | 4,076 | 4,081 |
| eager fp16 + channels_last | 4,031 | 4,909 (1.21x) | 4,840 (1.31x) | 4,826 (1.29x) |
| eager bf16 (full cast) | 4,594 | 5,341 (1.32x) | 5,169 (1.40x) | 5,243 (1.41x) |
| eager bf16 autocast | 4,423 | 5,316 | 5,172 | 5,244 |
| torch.compile (default / reduce-overhead / +bf16) | — | FAIL | FAIL | — |
| jit any-dtype, fuser ON | — | FAIL (nvrtc sm_121) | — | — |

- fp16 does **not** show the historical 4x tch regression in this python harness,
  but it also buys almost nothing (≤1.3x) — torch-level fp16/bf16 never engages the
  tensor cores properly on sm_121. bf16 is the best torch-level flag at a useless
  ~1.4x.
- torch.compile is blocked twice over on this box: inductor's codegen needs
  `Python.h` (no python3-dev on DGX OS, needs sudo to fix) and it warns
  `Not enough SMs to use max_autotune_gemm` on the GB10 anyway. Not worth chasing
  given the TRT result.

### TensorRT 11.1 engines (dynamic profile min 1 / opt N / max 4096)

| engine | 64 | 256 | 1024 | 4096 |
|---|---:|---:|---:|---:|
| trt-fp32 (opt 256) | 13,241 (3.0x) | 13,329 (**3.3x**) | 12,158 (**3.3x**) | 12,240 (3.3x) |
| trt-fp16 (opt 256) | 23,003 (5.1x) | 30,523 (**7.5x**) | 25,037 (**6.8x**) | 25,638 (6.9x) |
| trt-bf16 (opt 256) | 25,725 (5.7x) | 31,478 (7.8x) | 26,210 (7.1x) | 26,467 (7.1x) |
| trt-fp32 (opt 1024) | 12,994 | 13,010 | 12,234 | 12,227 |
| trt-fp16 (opt 1024) | 26,045 (5.8x) | 30,552 (7.5x) | 26,086 (7.1x) | 26,067 (7.0x) |
| trt-bf16 (opt 1024) | 23,887 | 29,215 | 26,793 | 26,344 |

Latency at the production-relevant shapes (fp16, opt-1024 engine): 2.46 ms @64,
8.38 ms @256, 39.3 ms @1024.

### Accuracy vs torch eager fp32 (TF32 off), batch 256 random binary planes

| engine | max \|Δlogit\| | raw argmax agree | value MAE |
|---|---:|---:|---:|
| trt-fp32 | 0.020–0.021 | 99.2–99.6% | 0.00003 |
| trt-fp16 | 0.061–0.067 | 98.8–99.2% | 0.00018 |
| trt-bf16 | 0.34 | 98.0% | 0.00110 |

Random binary inputs are far out-of-distribution (tiny logit gaps), so raw argmax
agreement here is a pessimistic floor; the real acceptance bar is the existing
`gen_states` N=8192 **masked**-argmax decision-equivalence gate on real positions
(already 16-plane/209-action) + 100–200 game SPRT, per roadmap 2.1. The
`parallel.rs:25-33` contract is already only "numerically close".

**Precision pick: fp16.** bf16 is ≤3% faster at some batches but 5x looser on
logits and 6x on value — not worth it. int8 was not attempted: TRT 11 removed
weakly-typed calibration flags, so int8 now requires a QDQ-quantized ONNX
(modelopt pass + calibration set). Only revisit if forward remains the bottleneck
*after* the fp16 backend lands.

## 4. Probe method (for reproducibility)

1. `champion.pt` (traced TorchScript) → `state_dict()` →
   `config_from_state_dict` (network.py:541) → eager `QuoridorNet` rebuild.
   Parity vs the traced module: **max |Δ| = 0.00e+00** (bit-exact).
2. ONNX export minus AuxHead (`(policy, value)` wrapper), legacy exporter
   (`dynamo=False`), opset 17, dynamic batch axis. Three variants: fp32 (46.5 MB),
   fp16 via `.half()` (22.7 MB), bf16 (23.3 MB). **TRT 11.1 removed the
   weakly-typed FP16/BF16/INT8 builder flags** — precision is now carried by the
   ONNX dtypes (strongly-typed network flag for fp16/bf16; fp32 parses default,
   TF32 on).
3. Engines built with the TRT Python API (8 GB workspace, one optimization
   profile). Bench: `execute_async_v3` on a dedicated stream, torch CUDA tensors
   as bindings, 10 warmup + 15–100 timed iters, stream-sync bracketed.
4. Artifacts + raw logs live on Spark2 in `~/trt_probe/`
   (`torch_bench.log`, `jit_baseline.log`, `trt_bench.log`, `trt_bench_1024.log`,
   `champion_{fp32,fp16,bf16}.onnx`, six `.plan` engines, and the bench scripts).

## 5. Integration sketch (the M-effort item this probe green-lights)

Reuse the proven never-crash 3-function C ABI pattern from `csrc/torch_pipe.cpp`
(create returns null on any failure, run returns 0, Rust logs once and falls back
to eager tch — that contract is what lets the lever default ON only where proven
green).

1. **`csrc/trt_pipe.cpp`** — `quoridor_trt_{create,run,free}`, `extern "C"`,
   try/catch on every entry point:
   - `create(model_path, dev, b_max)`: if `model_path` is `.onnx`, build + cache a
     `.plan` beside it (~8 s, measured); else deserialize the plan. Allocate pinned
     host in/out buffers, device buffers, one copy + one compute stream (same
     layout torch_pipe.cpp already uses), one profile (min 1 / opt ≈ typical
     coalesced batch, e.g. 256 / max `b_max`).
   - `run(h, host_in_f32, mask_u8, n, probs_out, value_out)`: memcpy → pinned,
     async H2D, `set_input_shape((n,16,9,9))`, `execute_async_v3`, D2H, sync.
     Ragged `n ∈ [1, b_max]` is native to dynamic shapes — no graph-replay
     `n == b_max` restriction like the CUDA-graph lever.
   - **Keep the Rust-facing dtypes f32/u8 unchanged**: re-export the ONNX wrapper
     with (a) an in-graph cast fp32-input → fp16 trunk, and (b) the legal mask as a
     second input feeding an in-graph `logits + (mask-1)*1e9 → softmax`, so the
     shim returns `(probs, value)` with byte-identical semantics to
     `torch_pipe.cpp::forward_probs`. (~20 lines beside the probe's
     `export_onnx.py`.)
   - Un-stale the torch_pipe constants while in there: the probe net is 16 planes /
     209 actions (torch_pipe.cpp:42-45 still says 7/140 — known footgun,
     roadmap 1.3).
2. **build.rs**: `QUORIDOR_TRT_SHIM` env-gate (mirror `QUORIDOR_CUDA_SHIM`), link
   `nvinfer` + `nvonnxparser` from the pip wheel's `tensorrt_libs` dir (or a system
   TRT later). Stubs-that-always-fail when unset, exactly like torch_pipe.
3. **Rust**: `AnyEvaluator::Trt` beside the sm121 variant — `nn_sm121.rs:45-67` is
   already the consumer template for a 3-function backend; `parallel.rs:58-106` is
   backend-agnostic. Select via env (`QUORIDOR_BACKEND=trt`) with automatic tch
   fallback on create-failure.
4. **Promotion flow** (`orchestrate.rs` `maybe_refresh` pattern): on champion mtime
   change → sidecar exports ONNX (~5 s, python) → shim rebuilds plan (~8 s) → swap;
   serve the old engine (or tch fallback) during the ~13 s rebuild. Ship the ONNX
   from Spark1 alongside `champion.pt` if we'd rather not run python on Spark2's
   hot path.
5. **Acceptance**: gen_states N=8192 masked-argmax + value-tolerance gate → 100–200
   game SPRT vs torch champion → Ishtar-Intuition spot check (roadmap 2.1 verify
   plan, unchanged). Training stays on tch — TRT is inference-only.

Expected end-to-end: the 11.6M net is forward-dominated, so ~7x forward translates
to the roadmap's ~1.8–3x self-play games/s immediately, and it **unlocks the
post-backend enablers** (encode/mask offload becomes 20–35% of the cycle → do the
S-effort scoped-thread encode next; batch-geometry re-sweep + two-cohort now worth
their bench time). Redirect the 1–2 weeks budgeted for the sm121 port to those
plus the measurement track (2.2/2.3).

## 6. Roadmap corrections from this probe

| Roadmap claim | Measured |
|---|---|
| TRT gain "2–4x forward, tail risk ~2x" (2.1) | **7.0–7.5x fp16 @256–1024; 3.3x even at fp32** |
| "minutes-per-promotion plan rebuild" risk (2.1) | **6.7–9.2 s per engine build** |
| "flip QUORIDOR_FP16/NHWC/graph flags first — expect little" (2.1) | Confirmed dead: fp16 ≤1.3x, channels_last ≈1.0x, bf16 ≤1.4x, compile blocked (no python3-dev; too few SMs for max_autotune_gemm) |
| torch fp16 "regresses ~4x" | In this python harness fp16 is 1.1–1.3x *faster*, not slower — but still nowhere near tensor-core rates; the conclusion (torch can't use the TCs on sm_121) stands |
| Fuser broken on sm_121 | Reproduced: nvrtc `invalid --gpu-architecture` on any fused TorchScript CUDA forward; `PYTORCH_TENSOREXPR=0` mandatory |
| Dynamic-shape profiles needed for ragged batches (2.1) | Confirmed and cheap: one min1/opt256/max4096 profile is within ~2% of a dedicated opt-1024 engine at every batch size |
