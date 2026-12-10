//! ONNX Runtime inference backend — a drop-in MCTS [`Evaluator`] /
//! `BatchEvaluator` (`nn-ort`, any OS, pure Rust). The Windows counterpart to
//! the Linux-only TRT shim: the 4070 Ti box has no TensorRT SDK, but the
//! onnxruntime_gpu wheel (CUDA EP) is already on it serving Ka. On macOS it is
//! the GPU path, through CoreML.
//!
//! Runs the SAME ONNX the Spark TRT plans are built from
//! (`python/export_trt_onnx.py`: inputs `x` f32 (N,PLANES,9,9) + `mask` f32
//! (N,ACTIONS) with 1.0 == illegal; fp16 trunk cast AND masked softmax
//! IN-GRAPH; outputs `probs` f32 (N,ACTIONS) with illegal entries exactly 0 +
//! `value` f32 (N,)). Encode/mask staging is byte-identical to
//! [`crate::nn::TchEvaluator`] (`encode_into` + `legal_mask_into`); Rust only
//! collects the legal `(action, p)` pairs per row, exactly like the tch/TRT
//! readback loops.
//!
//! GATING — compiled only under `nn-ort`. At RUNTIME the backend is selected
//! only by `QUORIDOR_BACKEND=ort` + `QUORIDOR_ORT_MODEL=<model.onnx>` (see
//! [`crate::parallel::trt_backend_from_env`]); `ORT_DYLIB_PATH` must point at
//! an onnxruntime.dll/so with the CUDA EP (the wheel's lib dir). On macOS the
//! session runs on CoreML instead (the pip `onnxruntime` wheel's dylib; export
//! with `python/export_coreml_onnx.py`). ANY create
//! failure falls back to the tch path so datagen never stalls; a per-forward
//! error is FATAL by design (same rationale as the TRT/sm121 backends — a
//! faulted CUDA context is not recoverable by switching backends).
//!
//! Training NEVER uses this backend — the trainer stays on tch; ORT serves
//! self-play/eval inference only.
#![cfg(feature = "nn-ort")]

use std::sync::Mutex;

use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;

use crate::encode::{encode20_into, planes_from_env, PLANES, PLANES20, PLANE_SIZE};
use crate::mcts::{BatchEvaluator, Evaluator};
use crate::{encode_into, legal_mask_into, GameState, ACTION_COUNT};

/// One `(priors, value)` evaluation result (matches `nn::EvalResult`).
type EvalResult = (Vec<(usize, f32)>, f32);

/// `(batch, session)`, ascending. CUDA: one session, dynamic batch (`None`: a
/// forward runs at exactly `n` rows). CoreML: one session per pinned batch.
type Sessions = Vec<(Option<usize>, Session)>;

/// Reused per-forward host staging (encode planes + f32 illegal mask). The
/// session itself is also behind the same `Mutex`: one forward runs at a time
/// per device anyway (mirrors the tch `Scratch` rationale).
struct Inner {
    sessions: Sessions,
    input: Vec<f32>,
    mask: Vec<f32>,
    legal: [bool; ACTION_COUNT],
}

/// ONNX Runtime evaluator over the acceptance-gated export.
pub struct OrtEvaluator {
    inner: Mutex<Inner>,
    b_max: usize,
    model_path: String,
    /// Input plane count (16 = classic encoding, 20 = v20 wall-saliency).
    /// PER-INSTANCE — one process may serve mixed-plane sessions.
    planes: usize,
}

impl OrtEvaluator {
    /// Build a CUDA-EP (CoreML on macOS) session over `model_path`, staging sized for `b_max`.
    /// `QUORIDOR_ORT_DEVICE` picks the CUDA device (default 0). The plane
    /// count defaults from `QUORIDOR_PLANES` (16 when unset) — main-net call
    /// sites; anchors/opponents use [`Self::with_capacity_planes`]. Returns
    /// `Err` on ANY create failure — including IO names that do not match the
    /// export contract — so the caller can fall back to tch.
    pub fn with_capacity(model_path: &str, b_max: usize) -> Result<Self, String> {
        Self::with_capacity_planes(model_path, b_max, planes_from_env())
    }

    /// As [`Self::with_capacity`] but with an EXPLICIT input plane count
    /// (16|20), ignoring `QUORIDOR_PLANES`. Must match the exported model's
    /// input channel dim (a mismatch fails at first forward — ORT reports the
    /// shape error; the session's static dims are not introspected here).
    pub fn with_capacity_planes(
        model_path: &str,
        b_max: usize,
        planes: usize,
    ) -> Result<Self, String> {
        assert!(b_max > 0, "b_max must be positive");
        if !(planes == PLANES || planes == PLANES20) {
            return Err(format!(
                "planes must be 16 (classic encoding) or 20 (v20 wall-saliency), got {planes}"
            ));
        }
        #[cfg(not(target_os = "macos"))]
        let (sessions, provider) = Self::cuda_session(model_path)?;
        #[cfg(target_os = "macos")]
        let (sessions, provider) = Self::coreml_sessions(model_path, b_max)?;

        // The model's IO must match this build's encode/action space EXACTLY —
        // a stale export from an old net generation must be refused, not served.
        let session = &sessions[0].1;
        let in_names: Vec<&str> = session.inputs.iter().map(|i| i.name.as_str()).collect();
        let out_names: Vec<&str> = session.outputs.iter().map(|o| o.name.as_str()).collect();
        if in_names != ["x", "mask"] || out_names != ["probs", "value"] {
            return Err(format!(
                "model IO ({in_names:?} -> {out_names:?}) does not match the \
                 export contract ([\"x\", \"mask\"] -> [\"probs\", \"value\"]) — \
                 stale export? re-run python/export_trt_onnx.py (export_coreml_onnx.py on macOS)"
            ));
        }

        eprintln!(
            "quoridor: ONNX Runtime session ready (model={model_path}, b_max={b_max}, \
             {planes} planes / {ACTION_COUNT} actions, in-graph masked softmax, {provider})"
        );
        Ok(OrtEvaluator {
            inner: Mutex::new(Inner {
                sessions,
                input: vec![0.0; b_max * planes * PLANE_SIZE],
                mask: vec![0.0; b_max * ACTION_COUNT],
                legal: [false; ACTION_COUNT],
            }),
            b_max,
            model_path: model_path.to_string(),
            planes,
        })
    }

    /// The CUDA-EP session: one session, dynamic batch. `QUORIDOR_ORT_DEVICE`
    /// picks the device (default 0).
    #[cfg(not(target_os = "macos"))]
    fn cuda_session(model_path: &str) -> Result<(Sessions, String), String> {
        let dev: i32 = std::env::var("QUORIDOR_ORT_DEVICE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);

        let cuda = ort::execution_providers::CUDAExecutionProvider::default()
            .with_device_id(dev)
            .build()
            .error_on_failure();
        let session = Session::builder()
            .map_err(|e| format!("ort session builder: {e}"))?
            .with_execution_providers([cuda])
            .map_err(|e| format!("ort CUDA EP registration failed: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| format!("ort opt level: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| format!("ort load {model_path}: {e}"))?;
        Ok((vec![(None, session)], format!("CUDA EP, dev={dev}")))
    }

    /// The CoreML-EP sessions (macOS). CoreML runs the graph as one partition
    /// only when every shape is static, so each batch size gets its own session
    /// with the `batch` dim pinned: 1, 8 (webserve's default wave), then powers
    /// of 4 from 16, below `b_max`, then `b_max`. A forward pads up to the
    /// smallest size that fits (at most 4x the rows). CPU fallback is disabled,
    /// so an export that CoreML cannot run in full fails here (-> tch) instead
    /// of running partly on the CPU.
    #[cfg(target_os = "macos")]
    fn coreml_sessions(model_path: &str, b_max: usize) -> Result<(Sessions, String), String> {
        use ort::execution_providers::coreml::{
            CoreMLComputeUnits, CoreMLExecutionProvider, CoreMLModelFormat,
        };
        // No model cache: CoreML keys it on graph structure, not weights, so a
        // re-exported net of the same shape could load stale weights.
        let open = |batch: usize, units: CoreMLComputeUnits| -> Result<Session, String> {
            let coreml = CoreMLExecutionProvider::default()
                .with_model_format(CoreMLModelFormat::MLProgram)
                .with_compute_units(units)
                .build()
                .error_on_failure();
            Session::builder()
                .map_err(|e| format!("ort session builder: {e}"))?
                .with_execution_providers([coreml])
                .map_err(|e| format!("ort CoreML EP registration failed: {e}"))?
                .with_dimension_override("batch", batch as i64)
                .map_err(|e| format!("ort batch override: {e}"))?
                .with_config_entry("session.disable_cpu_ep_fallback", "1")
                .map_err(|e| format!("ort config: {e}"))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| format!("ort opt level: {e}"))?
                .commit_from_file(model_path)
                .map_err(|e| format!("ort load {model_path} at batch {batch}: {e}"))
        };
        let pow4 = std::iter::successors(Some(16), |b| Some(b * 4));
        let sizes = [1, 8].into_iter().chain(pow4);
        let mut batches: Vec<usize> = sizes.take_while(|&b| b < b_max).collect();
        batches.push(b_max);
        // CPU-only compile first: MPSGraph aborts the process (no tch fallback)
        // on a graph it cannot compile, so an unsupported export must fail here.
        open(batches[0], CoreMLComputeUnits::CPUOnly)?;
        let provider = format!("CoreML EP (MLProgram, CPUAndGPU) at batch {batches:?}");
        let sessions = batches
            .into_iter()
            .map(|b| Ok((Some(b), open(b, CoreMLComputeUnits::CPUAndGPU)?)))
            .collect::<Result<_, String>>()?;
        Ok((sessions, provider))
    }

    /// The input plane count this instance encodes (16 or 20).
    pub fn planes(&self) -> usize {
        self.planes
    }

    /// The max batch the staging buffers are sized for.
    pub fn b_max(&self) -> usize {
        self.b_max
    }

    /// The ONNX file this evaluator was loaded from.
    pub fn model_path(&self) -> &str {
        &self.model_path
    }

    /// Batched forward, allocating the result `Vec`. Identical numerics to
    /// [`Self::evaluate_batch_pinned`].
    pub fn evaluate_batch(&self, states: &[GameState]) -> Vec<EvalResult> {
        let mut out = Vec::with_capacity(states.len());
        self.eval_into(states, &mut out);
        out
    }

    /// Server-owned, buffer-reusing batched forward. Fills `out` in input order
    /// so [`crate::parallel::BatchingServer`] can recycle one `Vec`.
    pub fn evaluate_batch_pinned(&self, states: &[GameState], out: &mut Vec<EvalResult>) {
        self.eval_into(states, out);
    }

    /// The single forward-path implementation: encode + mask into the reused
    /// host buffers (byte-identical staging to `TchEvaluator::eval_into`, with
    /// the mask widened to the export's f32 contract), run ONE session forward
    /// (in-graph fp16 trunk + masked softmax), then collect the legal
    /// `(action, prob)` pairs per row + clamp the value.
    fn eval_into(&self, states: &[GameState], out: &mut Vec<EvalResult>) {
        out.clear();
        let n = states.len();
        if n == 0 {
            return;
        }
        assert!(n <= self.b_max, "batch {n} exceeds b_max {}", self.b_max);

        let mut guard = self.inner.lock().expect("ort scratch poisoned");
        let inner = &mut *guard;
        let (batch, session) = inner
            .sessions
            .iter_mut()
            .find(|(b, _)| b.unwrap_or(n) >= n)
            .expect("the last bucket is b_max");
        let rows = batch.unwrap_or(n);

        // ---- encode states + build the (1.0 == illegal) mask. Plane dispatch
        //      is resolved ONCE per call from the per-instance plane count,
        //      not per state. ----
        let tensor_len = self.planes * PLANE_SIZE;
        let encode_fn: fn(&GameState, &mut [f32]) = match self.planes {
            PLANES20 => encode20_into,
            _ => encode_into, // 16 — validated at construction
        };
        for (k, s) in states.iter().enumerate() {
            let hrow = &mut inner.input[k * tensor_len..(k + 1) * tensor_len];
            encode_fn(s, hrow);
            legal_mask_into(s, &mut inner.legal);
            let mrow = &mut inner.mask[k * ACTION_COUNT..(k + 1) * ACTION_COUNT];
            let mut any_legal = false;
            for i in 0..ACTION_COUNT {
                let legal = inner.legal[i];
                mrow[i] = if legal { 0.0 } else { 1.0 };
                any_legal |= legal;
            }
            // A terminal (all-illegal) state must never reach the net — same
            // unconditional guard as TchEvaluator::eval_into.
            assert!(
                any_legal,
                "no legal actions: a terminal state must never reach the net"
            );
        }
        // CoreML runs its pinned bucket: rows past `n` get zero planes and an
        // all-legal mask; their outputs are never read.
        inner.input[n * tensor_len..rows * tensor_len].fill(0.0);
        inner.mask[n * ACTION_COUNT..rows * ACTION_COUNT].fill(0.0);

        // ---- ONE session forward -> (n, ACTIONS) masked-softmax probs + (n,)
        //      tanh value. Per-forward errors are fatal by design (runtime tch
        //      fallback is load-time only — see module docs). ----
        let x = Tensor::from_array((
            [rows, self.planes, 9usize, 9usize],
            inner.input[..rows * tensor_len].to_vec(),
        ))
        .expect("ort input tensor");
        let m = Tensor::from_array((
            [rows, ACTION_COUNT],
            inner.mask[..rows * ACTION_COUNT].to_vec(),
        ))
        .expect("ort mask tensor");
        let outputs = session
            .run(ort::inputs!["x" => x, "mask" => m])
            .expect("ort forward failed — device-level error; per-forward errors are fatal");

        let (pshape, probs) = outputs["probs"]
            .try_extract_tensor::<f32>()
            .expect("ort probs extract");
        let (vshape, value) = outputs["value"]
            .try_extract_tensor::<f32>()
            .expect("ort value extract");
        assert_eq!(
            pshape.iter().product::<i64>() as usize,
            rows * ACTION_COUNT,
            "probs shape {pshape:?} != (rows={rows}, {ACTION_COUNT})"
        );
        assert_eq!(
            vshape.iter().product::<i64>() as usize,
            rows,
            "value shape {vshape:?} != (rows={rows},)"
        );

        // ---- collect the legal set per row. The probs are already the masked
        //      softmax (illegal entries exactly 0 via the in-graph -1e9), so
        //      this mirrors TchEvaluator::eval_into's readback: ALL legal
        //      entries are kept so the prior length matches the reference. ----
        for k in 0..n {
            let prow = &probs[k * ACTION_COUNT..(k + 1) * ACTION_COUNT];
            let mrow = &inner.mask[k * ACTION_COUNT..(k + 1) * ACTION_COUNT];
            let mut priors: Vec<(usize, f32)> = Vec::new();
            for i in 0..ACTION_COUNT {
                if mrow[i] == 0.0 {
                    priors.push((i, prow[i]));
                }
            }
            let val = value[k].clamp(-1.0, 1.0);
            out.push((priors, val));
        }
    }
}

impl BatchEvaluator for OrtEvaluator {
    fn evaluate_batch(&self, states: &[GameState]) -> Vec<EvalResult> {
        OrtEvaluator::evaluate_batch(self, states)
    }
}

impl Evaluator for OrtEvaluator {
    fn evaluate(&self, s: &GameState) -> EvalResult {
        let mut v = self.evaluate_batch(std::slice::from_ref(s));
        v.pop().unwrap()
    }
}
