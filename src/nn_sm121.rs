//! sm_121 custom CUDA inference engine — a drop-in MCTS [`Evaluator`] /
//! [`BatchEvaluator`] (`nn-sm121`, Linux, engine linked).
//!
//! This is the Rust side of `csrc/sm121/engine.cu`: a thin, safe wrapper over the
//! 3-function C ABI (`quoridor_engine_{create,forward,destroy}`). It reuses the
//! EXISTING encode / legal-mask machinery (`encode_into` + `legal_mask_into`,
//! byte-identical to [`crate::nn::TchEvaluator`]), runs ONE forward through the
//! engine to get RAW `(N,140)` logits + tanh `(N,1)` value, then applies the
//! same CPU stable-softmax over legal actions + priors recovery as the torch
//! reference path — so every equivalence gate that holds for `TchEvaluator`
//! holds here too. The engine returns no mask/softmax; numerics stay in Rust.
//!
//! GATING — the whole module is compiled ONLY when `nn-sm121` is on, the target
//! is Linux, AND build.rs actually linked the engine (the `sm121_engine` cfg).
//! On Windows / the default build it does not exist; on a Linux box without the
//! CUDA toolchain build.rs omits `sm121_engine` and `select_evaluator` falls
//! back to torch. At RUNTIME, a failed `quoridor_engine_create` (returns NULL)
//! also falls back to torch — see [`crate::parallel::select_evaluator`]. A
//! per-forward error (nonzero `quoridor_engine_forward` rc) is FATAL by design:
//! a dead/faulted CUDA context is not recoverable by switching backends on the
//! same device, so the runtime fallback is LOAD-TIME ONLY, never per-forward.
#![cfg(all(feature = "nn-sm121", target_os = "linux", sm121_engine))]

use std::ffi::CString;
use std::os::raw::{c_char, c_float, c_int};
use std::sync::Mutex;

use crate::mcts::{BatchEvaluator, Evaluator};
use crate::{encode_into, legal_mask_into, GameState, ACTION_COUNT, TENSOR_LEN};

/// One `(priors, value)` evaluation result (matches `nn::EvalResult`).
type EvalResult = (Vec<(usize, f32)>, f32);

// 16-PLANE ONLY — deliberately NOT planes-aware (unlike nn/nn_trt/nn_ort): the
// engine C ABI (`quoridor_engine_create`) carries no plane count and the sm_121
// `weights.bin` dump format bakes the 16-plane stem into its layout, so a
// per-instance `planes` here needs an engine.cu ABI + weight-dump change (Spark
// deployment — out of scope for the planes-aware pass). Every sm_121 path
// (GB10 self-play) stays on the 16-plane encoding; this guard goes off loudly
// if the canonical encoding ever changes shape underneath it.
const _: () = assert!(TENSOR_LEN == 16 * 9 * 9, "sm121 engine serves the 16-plane encoding only");

/// Default maximum serving batch — mirrors [`crate::nn::DEFAULT_B_MAX`]. The
/// engine sizes its device buffers + CUDA graph for this at create time.
pub const DEFAULT_B_MAX: usize = 1024;

/// Opaque handle to the C++ `QuoridorEngine`. We only ever pass the pointer back
/// across the FFI; Rust never dereferences it.
#[repr(C)]
pub struct QuoridorEngineRaw {
    _private: [u8; 0],
}

extern "C" {
    /// Create the engine from `weights_dir` (containing `weights.bin`). `fp32`:
    /// 0 = fp16-TC (speed), 1 = fp32 (tight parity), 2 = tf32-TC. Returns NULL on
    /// any failure (missing weights, no CUDA device, alloc failure).
    fn quoridor_engine_create(
        weights_dir: *const c_char,
        fp32: c_int,
        b_max: c_int,
    ) -> *mut QuoridorEngineRaw;

    /// Forward `batch` (<= b_max) positions. `input`: batch*7*9*9 f32 NCHW;
    /// `out_logits`: batch*140 f32 RAW logits; `out_value`: batch*1 f32 tanh
    /// value. Returns 0 on success, nonzero on error.
    fn quoridor_engine_forward(
        e: *mut QuoridorEngineRaw,
        input: *const c_float,
        batch: c_int,
        out_logits: *mut c_float,
        out_value: *mut c_float,
    ) -> c_int;

    fn quoridor_engine_destroy(e: *mut QuoridorEngineRaw);
}

/// RAII owner of the raw engine pointer. The engine holds all CUDA state (stream,
/// handles, device buffers, the captured graph) internally; `destroy` releases it.
struct EngineHandle(*mut QuoridorEngineRaw);

// The engine is a single-stream, single-threaded object. We never share the raw
// pointer concurrently — every call goes through the `Mutex<Inner>` below — so it
// is sound to move the handle across threads (the batching server owns it on its
// worker thread).
unsafe impl Send for EngineHandle {}
unsafe impl Sync for EngineHandle {}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        unsafe { quoridor_engine_destroy(self.0) }
    }
}

/// Reused per-forward scratch + the engine handle, serialized by a `Mutex` (the
/// engine's forward is NOT reentrant — it replays one CUDA graph over fixed
/// device buffers). One forward runs at a time per device anyway, so this lock is
/// uncontended in the cross-game server.
struct Inner {
    engine: EngineHandle,
    /// `b_max*7*9*9` f32 NCHW host staging the encoder writes straight into.
    input: Vec<f32>,
    /// `b_max*140` raw-logit readback.
    logits: Vec<f32>,
    /// `b_max` value readback.
    value: Vec<f32>,
    /// `b_max*140` mask (1 == illegal), parallel to `logits`.
    mask: Vec<u8>,
    /// Per-state legal-mask scratch (avoids a per-state stack array).
    legal: [bool; ACTION_COUNT],
}

/// A loaded sm_121 engine usable as an MCTS [`Evaluator`] / [`BatchEvaluator`].
pub struct Sm121Evaluator {
    inner: Mutex<Inner>,
    b_max: usize,
    mode: i32,
}

impl Sm121Evaluator {
    /// Load the engine from `weights_dir` (the directory holding `weights.bin`,
    /// e.g. `python/artifacts/sm121`) sized for [`DEFAULT_B_MAX`].
    ///
    /// Mode: the parity-exact **fp32** path is the DEFAULT (priors match the
    /// torch reference). `QUORIDOR_SM121_FP16=1` opts into the faster fp16-TC
    /// path (decision-equivalent: argmax-stable + tight value, but a ~0.115
    /// raw-logit perturbation over the diverse N=8192 sample — HW-limited by the
    /// 10-bit TensorCore conv mantissa, NOT a tunable; reaching <=2e-2 needs the
    /// trunk in fp32, i.e. fp32 speed. A speed/strength tradeoff unverified on
    /// the trained net), `QUORIDOR_SM121_TF32=1` the tf32-TC path. Returns `Err`
    /// on any create failure so the caller can fall back to torch.
    pub fn new(weights_dir: &str) -> Result<Self, String> {
        Self::with_capacity(weights_dir, DEFAULT_B_MAX)
    }

    /// As [`Self::new`] with an explicit `b_max` (the largest batch the engine's
    /// device buffers + CUDA graph are sized for — the server's drain cap).
    pub fn with_capacity(weights_dir: &str, b_max: usize) -> Result<Self, String> {
        Self::with_capacity_mode(weights_dir, b_max, Self::mode_from_env())
    }

    /// As [`Self::with_capacity`] but with an EXPLICIT numeric mode (0=fp16,
    /// 1=fp32, 2=tf32), bypassing the env. Preferred in parity tests that pin the
    /// tight fp32 path without racing on the process-global env.
    pub fn with_capacity_mode(weights_dir: &str, b_max: usize, mode: i32) -> Result<Self, String> {
        assert!(b_max > 0, "b_max must be positive");
        let c_dir = CString::new(weights_dir)
            .map_err(|_| "weights_dir has an interior NUL".to_string())?;
        // SAFETY: c_dir is a valid NUL-terminated string; the engine copies what
        // it needs and returns an owned handle (or NULL on failure).
        let raw =
            unsafe { quoridor_engine_create(c_dir.as_ptr(), mode as c_int, b_max as c_int) };
        if raw.is_null() {
            return Err(format!(
                "quoridor_engine_create returned NULL (weights_dir={weights_dir}, mode={mode})"
            ));
        }
        let inner = Inner {
            engine: EngineHandle(raw),
            input: vec![0.0; b_max * TENSOR_LEN],
            logits: vec![0.0; b_max * ACTION_COUNT],
            value: vec![0.0; b_max],
            mask: vec![0u8; b_max * ACTION_COUNT],
            legal: [false; ACTION_COUNT],
        };
        eprintln!(
            "quoridor: sm121 engine ready (mode={}, b_max={b_max}) — drop-in evaluator",
            match mode {
                1 => "fp32",
                2 => "tf32-TC",
                _ => "fp16-TC",
            }
        );
        Ok(Sm121Evaluator {
            inner: Mutex::new(inner),
            b_max,
            mode,
        })
    }

    /// fp32 (1) is the DEFAULT — the parity-exact path, so MCTS priors match the
    /// torch reference and search strength cannot silently regress. `QUORIDOR_SM121_FP16=1`
    /// opts into fp16-TC (0, speed; argmax-stable but non-tight priors);
    /// `QUORIDOR_SM121_TF32=1` -> tf32-TC (2). `QUORIDOR_SM121_FP32=1` is accepted
    /// as an explicit (redundant) selector of the default for back-compat.
    fn mode_from_env() -> i32 {
        let on = |k: &str| matches!(std::env::var(k).ok().as_deref(), Some("1") | Some("true"));
        if on("QUORIDOR_SM121_FP16") {
            0
        } else if on("QUORIDOR_SM121_TF32") {
            2
        } else {
            1 // fp32 parity-exact default; fp16 is opt-in via QUORIDOR_SM121_FP16.
        }
    }

    /// The max batch the engine buffers are sized for.
    pub fn b_max(&self) -> usize {
        self.b_max
    }

    /// The numeric mode (0=fp16, 1=fp32, 2=tf32).
    pub fn mode(&self) -> i32 {
        self.mode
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

    /// The single forward-path implementation: encode + mask into the reused host
    /// buffers, run ONE engine forward, then CPU stable-softmax over legal actions
    /// + priors recovery (byte-equivalent to the torch reference path).
    fn eval_into(&self, states: &[GameState], out: &mut Vec<EvalResult>) {
        out.clear();
        let n = states.len();
        if n == 0 {
            return;
        }
        assert!(n <= self.b_max, "batch {n} exceeds b_max {}", self.b_max);

        let mut guard = self.inner.lock().expect("sm121 scratch poisoned");
        let inner = &mut *guard;

        // ---- encode states + build the (true == illegal) mask. ----
        for (k, s) in states.iter().enumerate() {
            let hrow = &mut inner.input[k * TENSOR_LEN..(k + 1) * TENSOR_LEN];
            encode_into(s, hrow);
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

        // ---- ONE engine forward -> RAW (n,140) logits + (n,) tanh value. ----
        let rc = unsafe {
            quoridor_engine_forward(
                inner.engine.0,
                inner.input.as_ptr(),
                n as c_int,
                inner.logits.as_mut_ptr(),
                inner.value.as_mut_ptr(),
            )
        };
        // A nonzero rc is a device-level failure (H2D copy / graph launch / D2H /
        // stream sync) AFTER a healthy create. It is not recoverable by switching
        // backends on the same faulted CUDA context, so we fail loudly rather than
        // silently degrade. Runtime fallback to torch is LOAD-TIME ONLY (see
        // select_evaluator); per-forward errors are intentionally fatal.
        assert_eq!(
            rc, 0,
            "sm121 engine forward failed (rc={rc}) — device-level error; per-forward \
             errors are fatal by design (runtime torch fallback is load-time only)"
        );

        // ---- CPU masked stable-softmax over legal actions + priors recovery.
        //      Illegal -> excluded; legal normalized. Matches the torch path's
        //      masked_fill(-inf)+softmax then legal-set collect. ----
        for k in 0..n {
            let lrow = &inner.logits[k * ACTION_COUNT..(k + 1) * ACTION_COUNT];
            let mrow = &inner.mask[k * ACTION_COUNT..(k + 1) * ACTION_COUNT];
            let mut maxl = f32::NEG_INFINITY;
            for i in 0..ACTION_COUNT {
                if mrow[i] == 0 && lrow[i] > maxl {
                    maxl = lrow[i];
                }
            }
            let mut priors: Vec<(usize, f32)> = Vec::new();
            let mut sum = 0.0f32;
            for i in 0..ACTION_COUNT {
                if mrow[i] == 0 {
                    let e = (lrow[i] - maxl).exp();
                    sum += e;
                    priors.push((i, e));
                }
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for p in priors.iter_mut() {
                p.1 *= inv;
            }
            let val = inner.value[k].clamp(-1.0, 1.0);
            out.push((priors, val));
        }
    }
}

impl BatchEvaluator for Sm121Evaluator {
    fn evaluate_batch(&self, states: &[GameState]) -> Vec<EvalResult> {
        Sm121Evaluator::evaluate_batch(self, states)
    }
}

impl Evaluator for Sm121Evaluator {
    fn evaluate(&self, s: &GameState) -> EvalResult {
        let mut v = self.evaluate_batch(std::slice::from_ref(s));
        v.pop().unwrap()
    }
}
