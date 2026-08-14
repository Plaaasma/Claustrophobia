//! TensorRT inference backend — a drop-in MCTS [`Evaluator`] / `BatchEvaluator`
//! (`nn-trt`, Linux, shim linked). The probe-green 7x forward path on the GB10
//! Sparks (docs/trt_probe.md: TRT fp16 30.5k pos/s @256 vs 4.05k tch fp32).
//!
//! This is the Rust side of `csrc/trt_pipe.cpp`: a thin, safe wrapper over the
//! 3-function C ABI (`quoridor_trt_{create,run,free}`). It reuses the EXISTING
//! encode / legal-mask machinery (`encode_into` + `legal_mask_into`, byte-
//! identical to [`crate::nn::TchEvaluator`]) and hands the engine the SAME f32
//! planes + u8 illegal-mask bytes the tch path stages. The fp16 trunk cast AND
//! the masked softmax run IN-GRAPH (python/export_trt_onnx.py), so the engine
//! returns `(probs, value)` with the same semantics as the tch path's
//! `masked_fill(-inf).softmax(1)` — Rust only collects the legal `(action, p)`
//! pairs per row, exactly like `TchEvaluator::eval_into`'s readback loop.
//!
//! ENGINES are built OUT of process (`runs/farm/build_trt_engine.sh`:
//! champion.pt -> ONNX -> `.plan`, ~13 s, acceptance-gated by the `trt_accept`
//! bin at N=8192 masked-argmax agreement vs tch fp32). This module only
//! deserializes a pre-built plan; the plane count (16 classic | 20 v20
//! wall-saliency) is read PER-INSTANCE from the plan header and selects the
//! matching encoder — any other plane count, board size, or action space is
//! refused at load.
//!
//! GATING — the whole module is compiled ONLY when `nn-trt` is on, the target
//! is Linux, AND build.rs actually found + linked TensorRT (the `trt_engine`
//! cfg). At RUNTIME the backend is selected only by `QUORIDOR_BACKEND=trt` +
//! `QUORIDOR_TRT_ENGINE=<path.plan>` (see [`crate::parallel::trt_backend_from_env`]);
//! ANY create failure falls back to the tch path so datagen never stalls. A
//! per-forward error (zero `quoridor_trt_run` rc) is FATAL by design — same
//! rationale as [`crate::nn_sm121`]: a dead/faulted CUDA context is not
//! recoverable by switching backends on the same device, so the runtime
//! fallback is LOAD-TIME ONLY, never per-forward.
//!
//! Training NEVER uses this backend — the trainer stays on tch; TRT serves
//! self-play/eval inference only.
#![cfg(all(feature = "nn-trt", target_os = "linux", trt_engine))]

use std::ffi::CString;
use std::os::raw::{c_char, c_float, c_int, c_void};
use std::sync::Mutex;

use crate::encode::{encode20_into, PLANES, PLANES20, PLANE_SIZE, PLANE_W};
use crate::mcts::{BatchEvaluator, Evaluator};
use crate::{encode_into, legal_mask_into, GameState, ACTION_COUNT};

/// One `(priors, value)` evaluation result (matches `nn::EvalResult`).
type EvalResult = (Vec<(usize, f32)>, f32);

extern "C" {
    /// Deserialize `plan_path` on CUDA device `dev`, buffers sized for `b_max`.
    /// Returns NULL on any failure (missing/corrupt plan, contract mismatch,
    /// profile too small, alloc failure).
    fn quoridor_trt_create(plan_path: *const c_char, dev: c_int, b_max: c_int) -> *mut c_void;
    /// Engine IO dims (read from the plan, never hardcoded). 1 on success.
    fn quoridor_trt_dims(
        h: *mut c_void,
        planes: *mut c_int,
        board: *mut c_int,
        actions: *mut c_int,
    ) -> c_int;
    /// Forward `n` (<= b_max) positions: f32 planes + u8 illegal mask in, f32
    /// masked-softmax probs + f32 value out. 1 on success, 0 on ANY failure.
    fn quoridor_trt_run(
        h: *mut c_void,
        host_in: *const c_float,
        mask: *const u8,
        n: c_int,
        probs_out: *mut c_float,
        value_out: *mut c_float,
    ) -> c_int;
    fn quoridor_trt_free(h: *mut c_void);
}

/// RAII owner of the raw pipe pointer. All CUDA state (engine, context, stream,
/// pinned + device buffers) lives behind it; `free` releases everything.
struct TrtHandle(*mut c_void);

// The pipe is a single-stream object; every call is serialized under the
// `Mutex<Inner>` below, so moving the handle across threads is sound (the
// batching server owns it on its worker thread).
unsafe impl Send for TrtHandle {}
unsafe impl Sync for TrtHandle {}

impl Drop for TrtHandle {
    fn drop(&mut self) {
        unsafe { quoridor_trt_free(self.0) }
    }
}

/// Reused per-forward scratch + the engine handle, serialized by a `Mutex` (one
/// forward runs at a time per device, so the lock is uncontended in the
/// cross-game server — same layout as `Sm121Evaluator`).
struct Inner {
    handle: TrtHandle,
    /// `b_max * planes * 81` f32 NCHW host staging the encoder writes into
    /// (sized for THIS engine's plane count, read from the plan).
    input: Vec<f32>,
    /// `b_max * ACTION_COUNT` mask (1 == illegal).
    mask: Vec<u8>,
    /// `b_max * ACTION_COUNT` masked-softmax probs readback.
    probs: Vec<f32>,
    /// `b_max` value readback.
    value: Vec<f32>,
    /// Per-state legal-mask scratch (avoids a per-state stack array).
    legal: [bool; ACTION_COUNT],
}

/// A loaded TensorRT engine usable as an MCTS [`Evaluator`] / [`BatchEvaluator`].
pub struct TrtEvaluator {
    inner: Mutex<Inner>,
    b_max: usize,
    plan_path: String,
    /// Input plane count, READ FROM THE PLAN header at load (16 = classic
    /// encoding, 20 = v20 wall-saliency). PER-INSTANCE — a process may serve a
    /// 20p champion plan and a 16p anchor plan simultaneously; anything else is
    /// refused at load.
    planes: usize,
}

impl TrtEvaluator {
    /// Deserialize the pre-built engine at `plan_path`, buffers sized for
    /// `b_max` (the server's drain cap). `QUORIDOR_TRT_DEVICE` picks the CUDA
    /// device (default 0). Returns `Err` on ANY create failure — including an
    /// engine whose IO dims do not match the compiled `PLANES`/`ACTION_COUNT` —
    /// so the caller can fall back to the tch path.
    pub fn with_capacity(plan_path: &str, b_max: usize) -> Result<Self, String> {
        assert!(b_max > 0, "b_max must be positive");
        let dev: i32 = std::env::var("QUORIDOR_TRT_DEVICE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let c_path = CString::new(plan_path)
            .map_err(|_| "plan_path has an interior NUL".to_string())?;
        // SAFETY: c_path is a valid NUL-terminated string; the shim copies what
        // it needs and returns an owned handle (or NULL on failure).
        let raw = unsafe { quoridor_trt_create(c_path.as_ptr(), dev, b_max as c_int) };
        if raw.is_null() {
            return Err(format!(
                "quoridor_trt_create returned NULL (plan={plan_path}, dev={dev}, b_max={b_max})"
            ));
        }
        let handle = TrtHandle(raw);

        // The plan's dims must be SERVABLE by this build — the plane count is
        // read from the plan header (PER-INSTANCE: 16 = classic encoding, 20 =
        // v20 wall-saliency, dispatching the matching encoder below); anything
        // else, a non-9x9 board, or a different action space is a stale/foreign
        // plan and must be refused, not served.
        let (mut planes, mut board, mut actions) = (0 as c_int, 0 as c_int, 0 as c_int);
        let ok = unsafe { quoridor_trt_dims(raw, &mut planes, &mut board, &mut actions) };
        let planes = planes as usize;
        if ok != 1
            || !(planes == PLANES || planes == PLANES20)
            || board as usize != PLANE_W
            || actions as usize != ACTION_COUNT
        {
            return Err(format!(
                "engine IO dims ({planes} planes, {board}x{board}, {actions} actions) not \
                 servable by this build ({PLANES}|{PLANES20} planes, 9x9 board, \
                 {ACTION_COUNT} actions) — stale plan? rebuild via \
                 runs/farm/build_trt_engine.sh"
            ));
        }
        let tensor_len = planes * PLANE_SIZE;

        eprintln!(
            "quoridor: TensorRT engine ready (plan={plan_path}, dev={dev}, b_max={b_max}, \
             {planes} planes / {actions} actions, in-graph fp16 trunk + masked softmax)"
        );
        Ok(TrtEvaluator {
            inner: Mutex::new(Inner {
                handle,
                input: vec![0.0; b_max * tensor_len],
                mask: vec![0u8; b_max * ACTION_COUNT],
                probs: vec![0.0; b_max * ACTION_COUNT],
                value: vec![0.0; b_max],
                legal: [false; ACTION_COUNT],
            }),
            b_max,
            plan_path: plan_path.to_string(),
            planes,
        })
    }

    /// The max batch the engine buffers are sized for.
    pub fn b_max(&self) -> usize {
        self.b_max
    }

    /// The plan file this evaluator was loaded from.
    pub fn plan_path(&self) -> &str {
        &self.plan_path
    }

    /// The input plane count read from the plan header (16 or 20).
    pub fn planes(&self) -> usize {
        self.planes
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
    /// host buffers (byte-identical staging to `TchEvaluator::eval_into`), run
    /// ONE engine forward (in-graph fp16 trunk + masked softmax), then collect
    /// the legal `(action, prob)` pairs per row + clamp the value.
    fn eval_into(&self, states: &[GameState], out: &mut Vec<EvalResult>) {
        out.clear();
        let n = states.len();
        if n == 0 {
            return;
        }
        assert!(n <= self.b_max, "batch {n} exceeds b_max {}", self.b_max);

        let mut guard = self.inner.lock().expect("trt scratch poisoned");
        let inner = &mut *guard;

        // ---- encode states + build the (1 == illegal) mask. Plane dispatch is
        //      resolved ONCE per call from the per-instance plane count (read
        //      from the plan at load), not per state. ----
        let tensor_len = self.planes * PLANE_SIZE;
        let encode_fn: fn(&GameState, &mut [f32]) = match self.planes {
            PLANES20 => encode20_into,
            _ => encode_into, // 16 — validated at load
        };
        for (k, s) in states.iter().enumerate() {
            let hrow = &mut inner.input[k * tensor_len..(k + 1) * tensor_len];
            encode_fn(s, hrow);
            legal_mask_into(s, &mut inner.legal);
            let mrow = &mut inner.mask[k * ACTION_COUNT..(k + 1) * ACTION_COUNT];
            let mut any_legal = false;
            for i in 0..ACTION_COUNT {
                let legal = inner.legal[i];
                mrow[i] = u8::from(!legal); // 1 == illegal
                any_legal |= legal;
            }
            // A terminal (all-illegal) state must never reach the net — same
            // unconditional guard as TchEvaluator::eval_into.
            assert!(
                any_legal,
                "no legal actions: a terminal state must never reach the net"
            );
        }

        // ---- ONE engine forward -> (n, ACTIONS) masked-softmax probs + (n,)
        //      tanh value. ----
        let rc = unsafe {
            quoridor_trt_run(
                inner.handle.0,
                inner.input.as_ptr(),
                inner.mask.as_ptr(),
                n as c_int,
                inner.probs.as_mut_ptr(),
                inner.value.as_mut_ptr(),
            )
        };
        // A zero rc is a device-level failure (H2D / enqueue / D2H / sync) AFTER
        // a healthy create+warmup. It is not recoverable by switching backends
        // on the same faulted CUDA context, so we fail loudly rather than
        // silently degrade. Runtime fallback to tch is LOAD-TIME ONLY (see
        // trt_backend_from_env); per-forward errors are intentionally fatal.
        assert_eq!(
            rc, 1,
            "trt engine forward failed (rc={rc}) — device-level error; per-forward \
             errors are fatal by design (runtime tch fallback is load-time only)"
        );

        // ---- collect the legal set per row. The probs are already the masked
        //      softmax (illegal entries exactly 0 via the in-graph -1e9), so this
        //      mirrors TchEvaluator::eval_into's readback: ALL legal entries are
        //      kept (incl. any that softmaxed to ~0) so the prior length matches
        //      the reference exactly. ----
        for k in 0..n {
            let prow = &inner.probs[k * ACTION_COUNT..(k + 1) * ACTION_COUNT];
            let mrow = &inner.mask[k * ACTION_COUNT..(k + 1) * ACTION_COUNT];
            let mut priors: Vec<(usize, f32)> = Vec::new();
            for i in 0..ACTION_COUNT {
                if mrow[i] == 0 {
                    priors.push((i, prow[i]));
                }
            }
            let val = inner.value[k].clamp(-1.0, 1.0);
            out.push((priors, val));
        }
    }
}

impl BatchEvaluator for TrtEvaluator {
    fn evaluate_batch(&self, states: &[GameState]) -> Vec<EvalResult> {
        TrtEvaluator::evaluate_batch(self, states)
    }
}

impl Evaluator for TrtEvaluator {
    fn evaluate(&self, s: &GameState) -> EvalResult {
        let mut v = self.evaluate_batch(std::slice::from_ref(s));
        v.pop().unwrap()
    }
}
