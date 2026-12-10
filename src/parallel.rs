//! Cross-game batched self-play driver — `#[cfg(feature = "nn")]` only.
//!
//! The throughput engine of Phase 3. Each game runs an ordinary **sequential**
//! [`run_mcts`] (one leaf in flight per tree, so NO virtual-loss distortion — the
//! search is byte-for-byte the search it would run solo on CPU/fp32). A central
//! [`BatchingServer`] thread owns the single [`TchEvaluator`] and batches leaf
//! requests **across independent games**: it blocks for the first request, drains
//! more with a short `recv_timeout` coalesce window up to `b_max`, runs ONE GPU
//! forward via [`TchEvaluator::evaluate_batch_pinned`], and scatters the results
//! back to each game's one-shot reply channel.
//!
//! This is the regression-free path to GPU saturation: with `K ≈ b_max`
//! concurrent games the GPU sees batches of `min(K, b_max)` instead of the
//! batch-1 regime a single game produces, closing most of the 145× batch-1 →
//! batched gap WITHOUT touching the search algorithm.
//!
//! ## Determinism (Contract #3)
//!
//! On **CPU/fp32** [`BatchingClient::evaluate`] returns the same `(priors,
//! value)` as the raw evaluator regardless of batch composition / timing (the
//! library tests `batch_matches_single` / `pinned_eq_allocating` pin the
//! batch-invariance, and `batching_client_eq_solo` verifies a batched game
//! reproduces the solo game move-for-move, including `visit_counts`).
//!
//! This bit-exactness is SCOPED to CPU/fp32. On CUDA — especially fp16 — a
//! batched forward is NOT bit-identical to a batch-1 forward: cuDNN picks
//! different conv algorithms per batch size and fp16 accumulation is
//! non-associative, so the `(priors, value)` a leaf sees depends on which other
//! games happened to co-batch at that instant. Because the search's argmax /
//! tie-break is deterministic in the evaluator outputs, those last-ULP
//! differences CAN flip `best_action` and diverge whole games. So on GPU the
//! cross-game contract is only the advisory "numerically close", NOT reproducible
//! self-play — do not rely on GPU runs being bit-for-bit replayable.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, unbounded, RecvTimeoutError, Sender};

use crate::mcts::{run_mcts, run_mcts_batched, BatchEvaluator, BatchedConfig, Evaluator};
use crate::nn::TchEvaluator;
use crate::{
    gumbel_targets_m, index_to_move, mcgs_driver_armed, play_self_play_game,
    play_self_play_game_batched, play_self_play_game_mcgs, random_state, GameConfig,
    GameOutcome, GameState, Rng,
};

/// One `(priors, value)` evaluation result.
type EvalResult = (Vec<(usize, f32)>, f32);

/// The leaf-evaluation backend the [`BatchingServer`] owns. The default torch
/// oracle ([`TchEvaluator`]) is always available; the sm_121 custom CUDA engine
/// is an alternate variant compiled in only under `nn-sm121` on a Linux box where
/// build.rs actually linked the engine. Both delegate the SAME
/// `evaluate_batch_pinned` contract (one result per leaf, input order, identical
/// masking/softmax numerics), so the server's batching loop is variant-agnostic.
pub enum AnyEvaluator {
    /// The torch (libtorch) reference evaluator.
    Tch(TchEvaluator),
    /// The sm_121 custom CUDA inference engine.
    #[cfg(all(feature = "nn-sm121", target_os = "linux", sm121_engine))]
    Sm121(crate::nn_sm121::Sm121Evaluator),
    /// The TensorRT inference backend (docs/trt_probe.md — ~7x forward on GB10).
    #[cfg(all(feature = "nn-trt", target_os = "linux", trt_engine))]
    Trt(crate::nn_trt::TrtEvaluator),
    /// The ONNX Runtime backend (CUDA EP; the Windows counterpart to TRT; CoreML on macOS).
    #[cfg(feature = "nn-ort")]
    Ort(crate::nn_ort::OrtEvaluator),
}

impl AnyEvaluator {
    /// The max batch the backend's buffers are sized for.
    pub fn b_max(&self) -> usize {
        match self {
            AnyEvaluator::Tch(e) => e.b_max(),
            #[cfg(all(feature = "nn-sm121", target_os = "linux", sm121_engine))]
            AnyEvaluator::Sm121(e) => e.b_max(),
            #[cfg(all(feature = "nn-trt", target_os = "linux", trt_engine))]
            AnyEvaluator::Trt(e) => e.b_max(),
            #[cfg(feature = "nn-ort")]
            AnyEvaluator::Ort(e) => e.b_max(),
        }
    }

    /// Buffer-reusing batched forward — delegates to the active backend.
    pub fn evaluate_batch_pinned(&self, states: &[GameState], out: &mut Vec<EvalResult>) {
        match self {
            AnyEvaluator::Tch(e) => e.evaluate_batch_pinned(states, out),
            #[cfg(all(feature = "nn-sm121", target_os = "linux", sm121_engine))]
            AnyEvaluator::Sm121(e) => e.evaluate_batch_pinned(states, out),
            #[cfg(all(feature = "nn-trt", target_os = "linux", trt_engine))]
            AnyEvaluator::Trt(e) => e.evaluate_batch_pinned(states, out),
            #[cfg(feature = "nn-ort")]
            AnyEvaluator::Ort(e) => e.evaluate_batch_pinned(states, out),
        }
    }

    /// A short tag for logging the resolved backend.
    pub fn backend_name(&self) -> &'static str {
        match self {
            AnyEvaluator::Tch(_) => "torch",
            #[cfg(all(feature = "nn-sm121", target_os = "linux", sm121_engine))]
            AnyEvaluator::Sm121(_) => "sm121",
            #[cfg(all(feature = "nn-trt", target_os = "linux", trt_engine))]
            AnyEvaluator::Trt(_) => "trt",
            #[cfg(feature = "nn-ort")]
            AnyEvaluator::Ort(_) => "ort",
        }
    }
}

/// Lets a search run directly on whichever backend was selected (webserve).
impl BatchEvaluator for AnyEvaluator {
    fn evaluate_batch(&self, states: &[GameState]) -> Vec<EvalResult> {
        let mut out = Vec::with_capacity(states.len());
        self.evaluate_batch_pinned(states, &mut out);
        out
    }
}

impl From<TchEvaluator> for AnyEvaluator {
    fn from(e: TchEvaluator) -> Self {
        AnyEvaluator::Tch(e)
    }
}

#[cfg(all(feature = "nn-sm121", target_os = "linux", sm121_engine))]
impl From<crate::nn_sm121::Sm121Evaluator> for AnyEvaluator {
    fn from(e: crate::nn_sm121::Sm121Evaluator) -> Self {
        AnyEvaluator::Sm121(e)
    }
}

#[cfg(all(feature = "nn-trt", target_os = "linux", trt_engine))]
impl From<crate::nn_trt::TrtEvaluator> for AnyEvaluator {
    fn from(e: crate::nn_trt::TrtEvaluator) -> Self {
        AnyEvaluator::Trt(e)
    }
}

#[cfg(feature = "nn-ort")]
impl From<crate::nn_ort::OrtEvaluator> for AnyEvaluator {
    fn from(e: crate::nn_ort::OrtEvaluator) -> Self {
        AnyEvaluator::Ort(e)
    }
}

/// TensorRT backend selection for SELF-PLAY / EVAL inference (the trainer NEVER
/// uses TRT — training stays on tch).
///
/// Returns `Some(evaluator)` ONLY when `QUORIDOR_BACKEND=trt` is set AND the
/// engine at `QUORIDOR_TRT_ENGINE=<path.plan>` deserializes + passes the dims
/// check; every other path (env unset/`tch`, engine missing/stale/failed, or
/// the backend not compiled in) logs at most once and returns `None`, so the
/// caller falls back to the tch path — a bad engine must NEVER stall datagen.
///
/// Engines are produced acceptance-gated by `runs/farm/build_trt_engine.sh`
/// (champion.pt -> ONNX -> plan -> `trt_accept` N=8192 masked-argmax gate);
/// generators rebuild on champion change BEFORE setting the env.
pub fn trt_backend_from_env(b_max: usize) -> Option<AnyEvaluator> {
    match std::env::var("QUORIDOR_BACKEND").ok().as_deref() {
        Some("trt") => {}
        // ONNX Runtime backend (CUDA EP): QUORIDOR_ORT_MODEL=<model.onnx>
        // (+ ORT_DYLIB_PATH at the wheel's onnxruntime.dll). Same load-time-only
        // fallback contract as TRT.
        Some("ort") => {
            let model = match std::env::var("QUORIDOR_ORT_MODEL").ok().filter(|p| !p.is_empty()) {
                Some(p) => p,
                None => {
                    eprintln!(
                        "quoridor: QUORIDOR_BACKEND=ort but QUORIDOR_ORT_MODEL is unset — \
                         falling back to tch"
                    );
                    return None;
                }
            };
            return ort_try_load(&model, b_max);
        }
        None | Some("tch") | Some("torch") => return None,
        Some(other) => {
            eprintln!(
                "quoridor: QUORIDOR_BACKEND={other:?} not understood (expected trt|ort|tch) — \
                 using the tch path"
            );
            return None;
        }
    }
    // DATA-FOLLOWS-TRAINER: the self-play plan may differ from the eval-gate
    // champion plan (QUORIDOR_TRT_ENGINE). When QUORIDOR_TRT_SELFPLAY_ENGINE is
    // set it takes precedence HERE ONLY — trt_eval_pair_from_env still reads
    // QUORIDOR_TRT_ENGINE for the gate's champion side, so pointing self-play
    // at a challenger-derived plan can never contaminate the gate.
    let plan = match std::env::var("QUORIDOR_TRT_SELFPLAY_ENGINE")
        .ok()
        .filter(|p| !p.is_empty())
        .or_else(|| std::env::var("QUORIDOR_TRT_ENGINE").ok().filter(|p| !p.is_empty()))
    {
        Some(p) => p,
        None => {
            eprintln!(
                "quoridor: QUORIDOR_BACKEND=trt but QUORIDOR_TRT_ENGINE is unset — \
                 falling back to tch"
            );
            return None;
        }
    };
    trt_try_load(&plan, b_max)
}

/// Compiled-in half of [`trt_backend_from_env`]: try the engine, fall back on error.
#[cfg(all(feature = "nn-trt", target_os = "linux", trt_engine))]
fn trt_try_load(plan: &str, b_max: usize) -> Option<AnyEvaluator> {
    match crate::nn_trt::TrtEvaluator::with_capacity(plan, b_max) {
        Ok(e) => Some(AnyEvaluator::Trt(e)),
        Err(err) => {
            eprintln!("quoridor: TRT engine create failed ({err}) — falling back to tch");
            None
        }
    }
}

/// Compiled-in half of the `ort` branch: try the model, fall back on error.
#[cfg(feature = "nn-ort")]
fn ort_try_load(model: &str, b_max: usize) -> Option<AnyEvaluator> {
    match crate::nn_ort::OrtEvaluator::with_capacity(model, b_max) {
        Ok(e) => Some(AnyEvaluator::Ort(e)),
        Err(err) => {
            eprintln!("quoridor: ORT session create failed ({err}) — falling back to tch");
            None
        }
    }
}

/// Not-compiled-in half: `QUORIDOR_BACKEND=ort` on a build without the backend
/// is a loud log + tch fallback, never a stall.
#[cfg(not(feature = "nn-ort"))]
fn ort_try_load(_model: &str, _b_max: usize) -> Option<AnyEvaluator> {
    eprintln!(
        "quoridor: QUORIDOR_BACKEND=ort but the ORT backend is not compiled in (build \
         with --features nn-ort) — falling back to tch"
    );
    None
}

/// Not-compiled-in half: `QUORIDOR_BACKEND=trt` on a build without the shim is a
/// loud (once-per-construction) log + tch fallback, never a stall.
#[cfg(not(all(feature = "nn-trt", target_os = "linux", trt_engine)))]
fn trt_try_load(_plan: &str, _b_max: usize) -> Option<AnyEvaluator> {
    eprintln!(
        "quoridor: QUORIDOR_BACKEND=trt but the TRT backend is not compiled in (build \
         with --features nn-trt on a Linux box with TensorRT) — falling back to tch"
    );
    None
}

/// Was the TensorRT backend requested via `QUORIDOR_BACKEND=trt`? Pure env
/// check — says nothing about whether an engine actually loads. Callers use it
/// to gate TRT-only logging/telemetry so the legacy (env-unset) output stays
/// byte-identical.
pub fn trt_requested() -> bool {
    matches!(std::env::var("QUORIDOR_BACKEND").ok().as_deref(), Some("trt"))
}

/// TensorRT backend selection for the EVAL/GATE phase — BOTH nets or NEITHER.
///
/// The gate compares two nets, so the two evaluators must share numerics:
/// running one side on TRT fp16 and the other on tch fp32 would hand a
/// systematic (engine-quality, not playing-strength) edge to one side. This
/// returns `Some((champion, challenger))` ONLY when BOTH engines are ready:
///
/// * champion — the pre-built, watcher-maintained plan at
///   `QUORIDOR_TRT_ENGINE` (runs/farm/trt_watcher.sh rebuilds it on every
///   promotion), refused here if it is missing or STALER than `champion_pt`
///   (watcher mid-rebuild right after a promotion);
/// * challenger — a plan built ON DEMAND here by exec'ing the same
///   acceptance-gated script the watcher uses
///   (`runs/farm/build_trt_engine.sh <challenger.pt> <challenger.plan>`,
///   ~13–16 s including the masked-argmax acceptance gate).
///
/// ANY failure — env unset, plan stale, build script missing/failed,
/// acceptance refused, either engine failing to deserialize — logs ONE line
/// and returns `None`, and the caller must then run BOTH nets on tch: slow but
/// sound, never mixed. With `QUORIDOR_BACKEND` unset this is a silent no-op.
pub fn trt_eval_pair_from_env(
    champion_pt: &str,
    challenger_pt: &str,
    b_max: usize,
) -> Option<(AnyEvaluator, AnyEvaluator)> {
    if !trt_requested() {
        return None;
    }
    let champ_plan = match std::env::var("QUORIDOR_TRT_ENGINE") {
        Ok(p) if !p.is_empty() => p,
        _ => {
            eprintln!(
                "quoridor: eval gate: QUORIDOR_BACKEND=trt but QUORIDOR_TRT_ENGINE is unset — \
                 BOTH gate nets on tch"
            );
            return None;
        }
    };
    trt_eval_pair(&champ_plan, champion_pt, challenger_pt, b_max)
}

/// Compiled-in half of [`trt_eval_pair_from_env`]: staleness-check the champion
/// plan, build + acceptance-gate the challenger plan, load both engines.
#[cfg(all(feature = "nn-trt", target_os = "linux", trt_engine))]
fn trt_eval_pair(
    champ_plan: &str,
    champion_pt: &str,
    challenger_pt: &str,
    b_max: usize,
) -> Option<(AnyEvaluator, AnyEvaluator)> {
    // STALENESS GUARD: right after a promotion the watcher needs up to ~35 s
    // (20 s poll + ~15 s build) to rebuild champion.plan from the NEW
    // champion.pt. Gating against the OLD champion's engine would bias the
    // match — the exact asymmetry this pair loader exists to prevent — so a
    // plan older than its .pt (or either file missing) means tch this eval.
    let fresh = (|| {
        let plan_m = std::fs::metadata(champ_plan).ok()?.modified().ok()?;
        let pt_m = std::fs::metadata(champion_pt).ok()?.modified().ok()?;
        Some(plan_m >= pt_m)
    })();
    if fresh != Some(true) {
        eprintln!(
            "quoridor: eval gate: champion plan {champ_plan} is missing or STALER than \
             {champion_pt} (watcher mid-rebuild?) — BOTH gate nets on tch"
        );
        return None;
    }

    // Build the CHALLENGER's plan with the same acceptance-gated script the
    // champion watcher uses (ONNX export -> engine build -> trt_accept
    // masked-argmax agreement vs the challenger's own tch fp32 reference;
    // NOTHING is installed unless the gate accepts). LIGHTER GATE by design:
    // N=2048 states at min-agree 99.0% (overrides: QUORIDOR_TRT_EVAL_NSTATES /
    // QUORIDOR_TRT_EVAL_MIN_AGREE) vs the champion's N=8192 @ 99.5%. The gate
    // result is relative and a bad challenger plan mostly hurts the challenger
    // itself, so this check only needs to catch GROSS engine breakage (wrong
    // weights / corrupt plan score far below 99%), not pin fp16 numerics:
    // healthy plans measure ~99.5-99.9% agreement (watcher history), and at
    // N=2048 the champion's 99.5% bar is a coin flip on sampling noise alone
    // (sigma ~0.16%), which would pointlessly flap evals between trt and tch.
    let chall_plan = std::path::Path::new(challenger_pt)
        .with_extension("plan")
        .to_string_lossy()
        .into_owned();
    let script = std::env::var("QUORIDOR_TRT_BUILD_SCRIPT")
        .unwrap_or_else(|_| "runs/farm/build_trt_engine.sh".to_string());
    let n_states =
        std::env::var("QUORIDOR_TRT_EVAL_NSTATES").unwrap_or_else(|_| "2048".to_string());
    let min_agree =
        std::env::var("QUORIDOR_TRT_EVAL_MIN_AGREE").unwrap_or_else(|_| "99.0".to_string());
    // REUSE AN ALREADY-FRESH PLAN. `challenger_pt` is written ONCE per eval iter
    // (orchestrate.rs `trainer.save_model(challenger_path)`), but this function is
    // called once for the main gate and ONCE PER ANCHOR RUNG — six times per eval
    // under prod11's 5-rung QUORIDOR_GATE_EXTRA. Measured on spark1: six identical
    // 27-28 s ONNX->plan->trt_accept rebuilds of the same bytes, ~2.7 min of GPU
    // burned per eval, each one `mv -f`-ing over the plan the previous rung just
    // validated. Same freshness test as the champion side above.
    let plan_fresh = (|| {
        let plan_m = std::fs::metadata(&chall_plan).ok()?.modified().ok()?;
        let pt_m = std::fs::metadata(challenger_pt).ok()?.modified().ok()?;
        Some(plan_m >= pt_m)
    })() == Some(true);
    if plan_fresh {
        eprintln!(
            "quoridor: eval gate: challenger plan {chall_plan} already newer than \
             {challenger_pt} — reusing (no rebuild)"
        );
    } else {
        let t0 = Instant::now();
        match std::process::Command::new("bash")
            .arg(&script)
            .arg(challenger_pt)
            .arg(&chall_plan)
            .env("QUORIDOR_NSTATES", &n_states)
            .env("QUORIDOR_TRT_MIN_AGREE", &min_agree)
            .status()
        {
            Ok(s) if s.success() => {}
            Ok(s) => {
                eprintln!(
                    "quoridor: eval gate: challenger plan build/acceptance FAILED ({script} \
                     exited {s}) — BOTH gate nets on tch"
                );
                return None;
            }
            Err(e) => {
                eprintln!(
                    "quoridor: eval gate: could not exec {script} ({e}) — BOTH gate nets on tch"
                );
                return None;
            }
        }
        eprintln!(
            "quoridor: eval gate: challenger plan built + accepted in {:.1}s ({chall_plan})",
            t0.elapsed().as_secs_f64()
        );
    }

    // SYMMETRY: both engines load, or neither is served.
    let champ = crate::nn_trt::TrtEvaluator::with_capacity(champ_plan, b_max);
    let chall = crate::nn_trt::TrtEvaluator::with_capacity(&chall_plan, b_max);
    match (champ, chall) {
        (Ok(a), Ok(b)) => Some((AnyEvaluator::Trt(a), AnyEvaluator::Trt(b))),
        (a, b) => {
            let err = a.err().or_else(|| b.err()).unwrap_or_default();
            eprintln!(
                "quoridor: eval gate: TRT engine create failed ({err}) — BOTH gate nets on tch"
            );
            None
        }
    }
}

/// Not-compiled-in half: requesting the TRT eval gate on a build without the
/// shim logs once per eval and keeps both nets on tch — never a stall.
#[cfg(not(all(feature = "nn-trt", target_os = "linux", trt_engine)))]
fn trt_eval_pair(
    _champ_plan: &str,
    _champion_pt: &str,
    _challenger_pt: &str,
    _b_max: usize,
) -> Option<(AnyEvaluator, AnyEvaluator)> {
    eprintln!(
        "quoridor: eval gate: QUORIDOR_BACKEND=trt but the TRT backend is not compiled in \
         (build with --features nn-trt on a Linux box with TensorRT) — BOTH gate nets on tch"
    );
    None
}

/// Per-platform evaluator selection + graceful fallback, sized for `b_max`.
///
/// - `QUORIDOR_ENGINE=torch` forces the torch oracle.
/// - `QUORIDOR_ENGINE=sm121` forces the sm_121 engine (panics if the engine was
///   not compiled in — so a typo on a non-GB10 box fails loudly rather than
///   silently running torch).
/// - Default: on GB10 (Linux/aarch64, compute_cap 12.1) with the engine linked,
///   try sm_121 and FALL BACK to torch on any create failure (NULL handle). On
///   every other platform the default is the torch oracle, unchanged.
///
/// `torch_model` is the TorchScript path (e.g. `python/artifacts/model.pt`);
/// `sm121_dir` is the engine weights directory (e.g. `python/artifacts/sm121`).
pub fn select_evaluator(torch_model: &str, sm121_dir: &str, b_max: usize) -> AnyEvaluator {
    let want = std::env::var("QUORIDOR_ENGINE").ok();
    match want.as_deref() {
        Some("torch") => {
            return AnyEvaluator::Tch(
                TchEvaluator::with_config_capacity(
                    torch_model,
                    crate::nn::select_device(),
                    false,
                    b_max,
                )
                .or_else(|_| TchEvaluator::new(torch_model))
                .expect("QUORIDOR_ENGINE=torch: failed to load TorchScript model"),
            );
        }
        Some("sm121") => {
            return force_sm121(sm121_dir, b_max);
        }
        Some(other) => {
            eprintln!("quoridor: QUORIDOR_ENGINE={other:?} not understood (expected torch|sm121) — auto-selecting");
        }
        None => {}
    }

    // Auto: prefer sm_121 on a GB10 with the engine linked, else torch.
    #[cfg(all(feature = "nn-sm121", target_os = "linux", sm121_engine))]
    {
        if crate::nn::is_gb10() {
            match crate::nn_sm121::Sm121Evaluator::with_capacity(sm121_dir, b_max) {
                Ok(e) => return AnyEvaluator::Sm121(e),
                Err(err) => {
                    eprintln!("quoridor: sm121 engine create failed ({err}) — falling back to torch");
                }
            }
        }
    }
    AnyEvaluator::Tch(TchEvaluator::new(torch_model).expect("failed to load TorchScript model"))
}

/// `QUORIDOR_ENGINE=sm121` hard path: construct the engine or panic. Compiled out
/// (panics) when the engine is not linked, so the typo fails loudly.
#[cfg(all(feature = "nn-sm121", target_os = "linux", sm121_engine))]
fn force_sm121(sm121_dir: &str, b_max: usize) -> AnyEvaluator {
    match crate::nn_sm121::Sm121Evaluator::with_capacity(sm121_dir, b_max) {
        Ok(e) => AnyEvaluator::Sm121(e),
        Err(err) => panic!("QUORIDOR_ENGINE=sm121 but the engine failed to load: {err}"),
    }
}

#[cfg(not(all(feature = "nn-sm121", target_os = "linux", sm121_engine)))]
fn force_sm121(_sm121_dir: &str, _b_max: usize) -> AnyEvaluator {
    panic!(
        "QUORIDOR_ENGINE=sm121 requested but the sm_121 engine was not compiled in \
         (build with --features nn-sm121 on a Linux box with the CUDA-13 toolchain)"
    );
}

/// A leaf-evaluation request: a WAVE of `1..=batch_l` leaves from ONE game plus a
/// one-shot channel the server sends that wave's results back on, in input order.
///
/// L6 (combined within-tree virtual-loss × cross-game batching): a single game
/// running [`run_mcts_batched`] emits up to `batch_l` leaves per wave; the server
/// coalesces those whole waves ACROSS independent games to fill `b_max = K ×
/// batch_l` with only `K` OS threads instead of `b_max`. A length-1 wave is the
/// legacy single-leaf path ([`BatchingClient::evaluate`]), so the old
/// sequential-per-game driver and `batching_client_eq_solo` are unchanged.
struct Request {
    states: Vec<GameState>,
    reply: Sender<Vec<EvalResult>>,
}

/// The batching server: a background thread owning the [`TchEvaluator`], plus the
/// request channel and live throughput counters. Hand out a [`BatchingClient`]
/// per game thread with [`Self::client`].
///
/// SHUTDOWN: drop every [`BatchingClient`] BEFORE dropping the server (the driver
/// does this by scoping clients inside [`thread::scope`]). The server's `Drop`
/// drops its own retained sender and joins the thread; the worker exits once the
/// channel is fully disconnected. Dropping the server while a client is still
/// alive would block the join (the channel never disconnects).
///
/// FAULT MODEL — fail-stop, no per-game isolation (by design). The worker runs
/// one `evaluate_batch_pinned` over the whole coalesced batch. If that forward
/// panics (e.g. an unexpected non-terminal-with-no-legal-moves leaf, or a CUDA
/// OOM), the worker thread unwinds and dies; every game then blocked in `recv()`
/// gets `Err` and panics on its `.expect`, and subsequent `send()`s panic on the
/// dropped receiver — so ONE poisoned leaf aborts the whole run rather than just
/// its own request. This is intentional: a poisoned leaf indicates a contract or
/// hardware fault that should halt self-play loudly, and the release profile is
/// `panic = "abort"` (no unwinding), so per-request `catch_unwind` isolation is
/// not available anyway. It does not deadlock — panics propagate out through
/// `thread::scope`.
pub struct BatchingServer {
    handle: Option<JoinHandle<()>>,
    tx: Option<Sender<Request>>,
    /// Total leaf states the server has run through the net (one per request).
    positions: Arc<AtomicU64>,
    /// Total forward passes (batches) the server has executed.
    batches: Arc<AtomicU64>,
    b_max: usize,
}

impl BatchingServer {
    /// Spawn the server thread around `ev`. `coalesce` is the batch-fill window:
    /// after the first request the worker keeps draining queued requests with
    /// this `recv_timeout` until the batch hits `b_max` or the queue stays empty
    /// for `coalesce`. Small enough not to starve trees, large enough to fill the
    /// GPU — tuned in `mctsbench`.
    pub fn new(ev: impl Into<AnyEvaluator>, coalesce: Duration) -> Self {
        let ev: AnyEvaluator = ev.into();
        eprintln!("quoridor: batching server backend = {}", ev.backend_name());
        let b_max = ev.b_max();
        let (tx, rx) = unbounded::<Request>();
        let positions = Arc::new(AtomicU64::new(0));
        let batches = Arc::new(AtomicU64::new(0));
        let pos_c = Arc::clone(&positions);
        let bat_c = Arc::clone(&batches);

        let handle = thread::spawn(move || {
            let mut states: Vec<GameState> = Vec::with_capacity(b_max);
            // Per coalesced wave: (reply channel, leaf count), in input order. The
            // forward output is sliced back to each reply by these spans.
            let mut spans: Vec<(Sender<Vec<EvalResult>>, usize)> = Vec::with_capacity(b_max);
            let mut out: Vec<EvalResult> = Vec::with_capacity(b_max);
            // A request we pulled but could not fit in the current batch becomes
            // the FIRST wave of the next one — never dropped, never split.
            let mut carry: Option<Request> = None;

            loop {
                // First wave of the batch: the carried-over request, else block on
                // recv (Err == all senders dropped -> exit).
                let first = match carry.take() {
                    Some(r) => r,
                    None => match rx.recv() {
                        Ok(r) => r,
                        Err(_) => break,
                    },
                };
                states.clear();
                spans.clear();

                // Each wave is <= b_max by construction (batch_l <= b_max), so the
                // first one always fits whole.
                assert!(
                    first.states.len() <= b_max && !first.states.is_empty(),
                    "wave of {} leaves is not in 1..=b_max ({b_max})",
                    first.states.len()
                );
                states.extend_from_slice(&first.states);
                spans.push((first.reply, first.states.len()));

                // Coalesce more WHOLE waves up to b_max. `recv_timeout` returns
                // immediately while messages are queued and only waits when the
                // queue is momentarily empty. A wave that would overflow b_max is
                // carried to the next batch rather than split across forwards.
                while states.len() < b_max {
                    match rx.recv_timeout(coalesce) {
                        Ok(r) => {
                            if states.len() + r.states.len() > b_max {
                                carry = Some(r);
                                break;
                            }
                            states.extend_from_slice(&r.states);
                            spans.push((r.reply, r.states.len()));
                        }
                        Err(RecvTimeoutError::Timeout) => break,
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                }

                // ONE forward over the whole gathered batch.
                ev.evaluate_batch_pinned(&states, &mut out);
                // Correctness-critical scatter invariant: one result per leaf, in
                // input order. A length mismatch (e.g. a future readback/encode
                // refactor) would otherwise silently misroute results / hang an
                // un-replied game thread on `recv` — the exact failure class this
                // server must never hit. Hard assert (NOT debug_assert).
                assert_eq!(
                    out.len(),
                    states.len(),
                    "evaluator returned {} results for {} states",
                    out.len(),
                    states.len()
                );

                pos_c.fetch_add(states.len() as u64, Ordering::Relaxed);
                bat_c.fetch_add(1, Ordering::Relaxed);

                // Scatter each wave's contiguous slice back to its reply — ignore
                // send errors (a game thread may have exited). `drain(..n)` peels
                // the front span each iteration, leaving `out` empty.
                for (rep, n) in spans.drain(..) {
                    let wave: Vec<EvalResult> = out.drain(..n).collect();
                    let _ = rep.send(wave);
                }
            }
        });

        BatchingServer {
            handle: Some(handle),
            tx: Some(tx),
            positions,
            batches,
            b_max,
        }
    }

    /// A fresh client bound to this server's request channel. Clone freely (one
    /// per game thread); the channel stays open until ALL clients are dropped.
    pub fn client(&self) -> BatchingClient {
        BatchingClient {
            tx: self.tx.as_ref().expect("server live").clone(),
        }
    }

    /// Total leaf states evaluated since construction (the GPU-fed `positions`).
    pub fn positions(&self) -> u64 {
        self.positions.load(Ordering::Relaxed)
    }

    /// Total forward passes executed since construction.
    pub fn batches(&self) -> u64 {
        self.batches.load(Ordering::Relaxed)
    }

    /// `b_max` of the underlying evaluator (the per-forward drain cap).
    pub fn b_max(&self) -> usize {
        self.b_max
    }
}

impl Drop for BatchingServer {
    fn drop(&mut self) {
        // Drop our retained sender so the channel can disconnect once the last
        // client is gone, then join the worker. (Callers MUST have dropped all
        // clients first — see the type docs.)
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// A handle a game thread uses to evaluate leaves through the shared server.
/// Implements [`Evaluator`] transparently, so `run_mcts(state, &client, ..)`
/// works unchanged — every `evaluate` round-trips one state to the server and
/// blocks on the reply.
#[derive(Clone)]
pub struct BatchingClient {
    tx: Sender<Request>,
}

impl BatchingClient {
    /// Submit a WAVE of leaves (the L6 multiplexing primitive) and block for all
    /// their `(priors, value)` results, in input order. One round-trip to the
    /// server per wave; the server coalesces this wave with OTHER games' waves
    /// into a single `b_max` forward. `states` must be non-empty and `<= b_max`.
    pub fn evaluate_wave(&self, states: &[GameState]) -> Vec<EvalResult> {
        let (rtx, rrx) = bounded(1); // one-shot reply channel
        self.tx
            .send(Request {
                states: states.to_vec(),
                reply: rtx,
            })
            .expect("batching server is up");
        rrx.recv().expect("batching server replied")
    }
}

impl Evaluator for BatchingClient {
    fn evaluate(&self, s: &GameState) -> EvalResult {
        // Legacy single-leaf path: a length-1 wave. Preserves the sequential
        // per-game driver and the `batching_client_eq_solo` contract verbatim.
        self.evaluate_wave(std::slice::from_ref(s))
            .pop()
            .expect("server returned one result for a one-leaf wave")
    }
}

impl BatchEvaluator for BatchingClient {
    /// The L6 seam: [`run_mcts_batched`]'s wave of up to `batch_l` leaves is sent
    /// as ONE request, so K games each running a within-tree virtual-loss search
    /// fill `b_max = K × batch_l` with K threads.
    fn evaluate_batch(&self, states: &[GameState]) -> Vec<EvalResult> {
        self.evaluate_wave(states)
    }
}

/// Knobs for [`run_cross_game_selfplay`].
#[derive(Clone, Copy, Debug)]
pub struct SelfPlayConfig {
    /// Number of concurrent game threads (≈ `b_max / batch_l` desired GPU batch
    /// occupancy under L6).
    pub k_games: usize,
    /// MCTS simulations per move.
    pub n_sims: u32,
    /// PUCT exploration constant.
    pub c_puct: f64,
    /// Safety cap on plies per game.
    pub max_plies: u32,
    /// Wall-clock budget; each thread plays full games until this elapses.
    pub duration: Duration,
    /// Base RNG seed (per-thread streams are derived from it) for the randomized
    /// openings that desync threads so the batch carries diverse positions.
    pub seed: u64,
    /// L6 within-tree wave width: leaves each game requests per virtual-loss wave.
    /// `1` is the legacy sequential-per-game path (one leaf in flight per tree,
    /// no VL distortion). `> 1` runs [`run_mcts_batched`] so `K` games fill
    /// `b_max = K × batch_l` with `K` threads instead of `b_max`.
    pub batch_l: usize,
    /// Virtual-loss magnitude for `batch_l > 1` (ignored when `batch_l == 1`).
    pub n_vl: u32,
}

impl SelfPlayConfig {
    /// Legacy sequential-per-game config (`batch_l = 1`): one leaf per game in
    /// flight, byte-identical to a solo [`run_mcts`] on CPU/fp32.
    pub fn sequential(
        k_games: usize,
        n_sims: u32,
        c_puct: f64,
        max_plies: u32,
        duration: Duration,
        seed: u64,
    ) -> Self {
        SelfPlayConfig {
            k_games,
            n_sims,
            c_puct,
            max_plies,
            duration,
            seed,
            batch_l: 1,
            n_vl: 1,
        }
    }
}

/// Aggregate self-play throughput over one [`run_cross_game_selfplay`] call.
#[derive(Clone, Copy, Debug)]
pub struct SelfPlayStats {
    /// Games that ran to a terminal position.
    pub games: u64,
    /// Total plies (moves) played across all games and threads.
    pub plies: u64,
    /// Leaf states the server evaluated during the run (GPU-fed positions).
    pub positions: u64,
    /// Forward passes the server executed during the run.
    pub batches: u64,
    /// Wall-clock seconds the run took.
    pub elapsed_s: f64,
}

impl SelfPlayStats {
    /// GPU-fed leaf evaluations per second (the headline throughput).
    pub fn positions_per_sec(&self) -> f64 {
        self.positions as f64 / self.elapsed_s
    }
    /// Completed games per second.
    pub fn games_per_sec(&self) -> f64 {
        self.games as f64 / self.elapsed_s
    }
    /// Mean realized batch size per forward (server occupancy).
    pub fn mean_batch(&self) -> f64 {
        if self.batches == 0 {
            0.0
        } else {
            self.positions as f64 / self.batches as f64
        }
    }
}

/// A non-terminal opening: play a random number of random legal moves from the
/// start so each game/thread desyncs (diverse states fill the batch).
fn random_opening(rng: &mut Rng) -> GameState {
    let plies = rng.below(12);
    let mut s = random_state(rng, plies);
    let mut guard = 0;
    while s.is_terminal() && guard < 20 {
        let plies = rng.below(12);
        s = random_state(rng, plies);
        guard += 1;
    }
    if s.is_terminal() {
        GameState::start()
    } else {
        s
    }
}

/// Drive `cfg.k_games` concurrent self-play games through `server` for
/// `cfg.duration`, each running ordinary sequential [`run_mcts`] against a
/// [`BatchingClient`]. Returns aggregate throughput. The server's counters are
/// read as a delta around the run, so the reported `positions`/`batches` are
/// exactly this call's work.
pub fn run_cross_game_selfplay(server: &BatchingServer, cfg: SelfPlayConfig) -> SelfPlayStats {
    let games = AtomicU64::new(0);
    let plies = AtomicU64::new(0);
    let pos0 = server.positions();
    let bat0 = server.batches();

    let start = Instant::now();
    let deadline = start + cfg.duration;

    thread::scope(|scope| {
        for t in 0..cfg.k_games {
            let client = server.client();
            let games = &games;
            let plies = &plies;
            scope.spawn(move || {
                let mut rng =
                    Rng::new(cfg.seed ^ 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(t as u64 + 1));
                // L6: batch_l > 1 runs the within-tree virtual-loss search so each
                // game emits a wave of leaves the server multiplexes across games;
                // batch_l == 1 keeps the regression-safe sequential search.
                let bcfg = BatchedConfig {
                    batch_l: cfg.batch_l.max(1),
                    n_vl: cfg.n_vl,
                    max_collisions: cfg.batch_l.max(1) as u32,
                    early_stop: false,
                    fpu_reduction: f32::NAN,
                    forced_k: 0.0,
                    solver: false,
                    eval_tt: false,
                };
                while Instant::now() < deadline {
                    let mut state = random_opening(&mut rng);
                    let mut ply = 0u32;
                    while !state.is_terminal() && ply < cfg.max_plies {
                        if Instant::now() >= deadline {
                            break;
                        }
                        let res = if cfg.batch_l > 1 {
                            run_mcts_batched(state, &client, cfg.n_sims, cfg.c_puct, bcfg)
                        } else {
                            run_mcts(state, &client, cfg.n_sims, cfg.c_puct)
                        };
                        let mv = index_to_move(&state, res.best_action)
                            .expect("best_action reconstructs to a legal move");
                        state.make_move(mv);
                        ply += 1;
                    }
                    plies.fetch_add(ply as u64, Ordering::Relaxed);
                    if state.is_terminal() {
                        games.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
    });

    let elapsed = start.elapsed().as_secs_f64();
    SelfPlayStats {
        games: games.into_inner(),
        plies: plies.into_inner(),
        positions: server.positions() - pos0,
        batches: server.batches() - bat0,
        elapsed_s: elapsed,
    }
}

// ====================================================================== //
// Phase 5.3 — sample-recording parallel self-play (real training data).
//
// Unlike run_cross_game_selfplay (a throughput benchmark over random openings
// that records nothing), this plays EXACTLY `games` full games from the start,
// recording per-move Samples with assigned value targets — the real Phase-4.1
// data — but distributes them across K worker threads sharing one BatchingServer
// so the net forwards batch ACROSS games. The result is byte-identical to the
// sequential data path on CPU/fp32 (see run_parallel_selfplay docs).
// ====================================================================== //

/// Deterministic per-game seed from a base seed + game index. The game index is
/// run through a splitmix64 finalizer, ADDED to the base seed, and the COMBINED
/// value is finalized through splitmix64 once more. So game `i`'s RNG stream —
/// its Dirichlet noise draws, its temperature move samples, its whole trajectory
/// — is independent of `i±1` and, crucially, of WHICH worker thread happened to
/// run it. This per-game seeding (rather than one shared stream threaded across
/// games) is what makes the parallel output order-independent and reproducible.
///
/// The OUTER finalize (rather than `base_seed ^ splitmix(idx)`) matters across
/// iterations: with a bare XOR, for a fixed game index the two seeds from
/// iterations N and M differ by a constant mask `iter_base_N ^ iter_base_M`; an
/// xorshift64 RNG is GF(2)-linear, so seeds differing by a fixed XOR produce raw
/// streams differing by a fixed mask on every draw — correlating training data
/// across iterations. Finalizing the COMBINED seed breaks that linear
/// decomposition while keeping `game_seed` a pure function of its inputs, so the
/// parallel==sequential and k1==k4 byte-equality still hold.
#[inline]
pub fn game_seed(base_seed: u64, game_idx: u32) -> u64 {
    let mut z = (game_idx as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z = z ^ (z >> 31);
    // Finalize the COMBINED (base, index) seed so the per-iteration base seed is
    // mixed nonlinearly, not just XOR-folded.
    let mut w = base_seed.wrapping_add(z);
    w = (w ^ (w >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    w = (w ^ (w >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    w ^ (w >> 31)
}

/// Knobs for [`run_parallel_selfplay`].
#[derive(Clone, Copy, Debug)]
pub struct ParallelSelfPlay {
    /// Concurrent self-play game threads sharing the server. Effective threads are
    /// clamped to `1..=games` (never spawn more threads than games to play).
    pub k_workers: usize,
    /// Within-tree virtual-loss wave width per game. `1` (default) keeps the
    /// single-leaf path — byte-identical to a sequential run (the
    /// `parallel_selfplay_eq_sequential` contract). `> 1` switches each game to
    /// [`play_self_play_game_batched`], so `K` games fill a `K × batch_l` GPU batch
    /// with only `K` threads — the throughput lever the single-leaf path (max batch
    /// = worker count) cannot reach. `batch_l > 1` samples are deterministic and
    /// worker-count-invariant but NOT byte-identical to the single-leaf path
    /// (documented virtual-loss visit drift; best move preserved).
    pub batch_l: usize,
    /// Virtual-loss magnitude for the `batch_l > 1` path (ignored when `batch_l == 1`).
    pub n_vl: u32,
    /// First-play-urgency reduction forwarded into every search's
    /// [`BatchedConfig`]. `NaN` (default) = legacy unvisited-Q=0.
    pub fpu_reduction: f32,
}

impl ParallelSelfPlay {
    /// The legacy single-leaf config (`batch_l = 1`): byte-identical to a sequential
    /// run on CPU/fp32.
    pub fn sequential(k_workers: usize) -> Self {
        ParallelSelfPlay { k_workers, batch_l: 1, n_vl: 1, fpu_reduction: f32::NAN }
    }
}

/// Play EXACTLY `games` full self-play games (each recording per-move [`Sample`]s
/// with value targets assigned), distributed across `cfg.k_workers` threads that
/// share `server`'s single evaluator. Game `i` is seeded [`game_seed(base_seed, i)`].
/// Outcomes are returned in GAME-INDEX ORDER (sorted), so the flattened sample
/// stream is independent of which worker finished first.
///
/// IDENTICAL RESULTS (CPU/fp32 contract): the returned `Vec<GameOutcome>` — and
/// thus the flattened (state, policy, value, player, result, plies) stream — is
/// byte-for-byte the same as playing the same `games` with the same per-game seeds
/// SEQUENTIALLY against the raw evaluator, regardless of `k_workers` or thread
/// scheduling. WHY: (1) each game runs the ordinary sequential search through a
/// [`BatchingClient`], whose (priors, value) are batch-invariant on CPU/fp32
/// (Contract #3), so co-batching with other games cannot perturb a leaf; (2)
/// per-game seeding makes each game's RNG independent of run order; (3) the sort
/// removes completion-order nondeterminism. The throughput win is pure cross-game
/// batching of the net forwards. On CUDA/fp16 the forward is NOT batch-invariant
/// (see module docs), so this byte-equality is explicitly a CPU/fp32 guarantee.
///
/// `QUORIDOR_MCGS_DRIVER=1` ([`mcgs_driver_armed`], read ONCE at entry on the
/// caller thread) reroutes EVERY game to [`play_self_play_game_mcgs`] under
/// the mirrored graph config (see the dispatch comment below); env unset
/// (default) = the tree paths, byte-identical to before the gate existed.
pub fn run_parallel_selfplay(
    server: &BatchingServer,
    games: u32,
    base_seed: u64,
    game_cfg: &GameConfig,
    cfg: ParallelSelfPlay,
) -> Vec<GameOutcome> {
    if games == 0 {
        return Vec::new();
    }
    // QUORIDOR_MCGS_DRIVER=1 — read ONCE here on the caller thread (the
    // workers branch on the captured bool, so the test override can arm a
    // single call without touching the process env). Fail-early mirror of the
    // graph driver's own asserts: an armed run combined with either Gumbel
    // regime must die at setup, before the first game, not mid-shard inside a
    // worker thread.
    let use_mcgs = mcgs_driver_armed();
    if use_mcgs {
        assert_eq!(
            game_cfg.gumbel_m, 0,
            "QUORIDOR_MCGS_DRIVER=1 is incompatible with gumbel_m > 0 (QUORIDOR_GUMBEL_M): \
             the graph driver has no Gumbel analogue — unset one of the two"
        );
        assert_eq!(
            gumbel_targets_m(),
            0,
            "QUORIDOR_MCGS_DRIVER=1 is incompatible with QUORIDOR_GUMBEL_TARGETS: \
             the graph driver has no completed-Q analogue — unset one of the two"
        );
    }
    // Shared work counter: each worker claims the next game index until exhausted
    // (dynamic load-balancing — games vary widely in length).
    let next = AtomicU64::new(0);
    let n_threads = cfg.k_workers.max(1).min(games as usize);

    let mut indexed: Vec<(u32, GameOutcome)> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            let client = server.client();
            let next = &next;
            handles.push(scope.spawn(move || {
                let mut local: Vec<(u32, GameOutcome)> = Vec::new();
                loop {
                    let claimed = next.fetch_add(1, Ordering::Relaxed);
                    if claimed >= games as u64 {
                        break;
                    }
                    let idx = claimed as u32;
                    let mut rng = Rng::new(game_seed(base_seed, idx));
                    // batch_l > 1 runs the within-tree virtual-loss search so each
                    // game emits a wave the server multiplexes across games; batch_l
                    // == 1 keeps the byte-identical single-leaf path.
                    let outcome = if use_mcgs {
                        // GRAPH driver (QUORIDOR_MCGS_DRIVER=1): the
                        // McgsBatchedConfig mirrors the tree BatchedConfig below
                        // field-for-field where a graph analogue exists — batch
                        // shape (`batch_l`; VL gated off at 1 exactly like the
                        // tree) and virtual-loss magnitude. `forced_k` /
                        // `early_stop` / `solver` start off (the tree worker's
                        // values) and are set PER MOVE inside the driver from
                        // the same GameConfig fields the tree driver uses;
                        // `fpu_reduction` and `eval_tt` are tree-only knobs
                        // with no graph counterpart (the graph's node table
                        // subsumes the eval TT's role) and do not apply.
                        // batch_l == 1 dispatches here too (the sequential-
                        // equivalent graph config), so an armed run NEVER
                        // mixes tree games under an "mcgs" stamp.
                        let mut mcfg = crate::mcgs::McgsBatchedConfig::new(cfg.batch_l.max(1));
                        mcfg.vloss = cfg.n_vl.max(1);
                        play_self_play_game_mcgs(
                            GameState::start(),
                            &client,
                            game_cfg,
                            mcfg,
                            &mut rng,
                        )
                    } else if cfg.batch_l > 1 {
                        let bcfg = BatchedConfig {
                            batch_l: cfg.batch_l,
                            n_vl: cfg.n_vl.max(1),
                            max_collisions: cfg.batch_l as u32,
                            early_stop: false,
                            fpu_reduction: cfg.fpu_reduction,
                            forced_k: 0.0,
                            solver: false,
                            // SELF-PLAY ONLY (opt-in): NN-eval transposition
                            // cache. Eval-gate/webserve/bench paths stay
                            // hardcoded off so the honesty stack is untouched.
                            eval_tt: std::env::var("QUORIDOR_EVAL_TT").ok().as_deref()
                                == Some("1"),
                        };
                        play_self_play_game_batched(
                            GameState::start(),
                            &client,
                            game_cfg,
                            bcfg,
                            &mut rng,
                        )
                    } else {
                        play_self_play_game(GameState::start(), &client, game_cfg, &mut rng)
                    };
                    local.push((idx, outcome));
                }
                // Drop the client at thread end (before the server is dropped by the
                // caller) so the request channel can disconnect cleanly.
                drop(client);
                local
            }));
        }
        let mut all: Vec<(u32, GameOutcome)> = Vec::with_capacity(games as usize);
        for h in handles {
            all.extend(h.join().expect("self-play worker thread panicked"));
        }
        all
    });

    indexed.sort_by_key(|(idx, _)| *idx);
    indexed.into_iter().map(|(_, o)| o).collect()
}

// ====================================================================== //
// Parallel eval match (gate matches at self-play throughput).
//
// The sequential `run_eval_match` plays every game single-leaf on the raw
// evaluators (realized GPU batch == 1), which made large gate matches
// unaffordable and forced a statistically weak 24-game gate. This runs the
// SAME paired color-swapped design across K worker threads, each game searching
// via `play_eval_game_batched` through per-net `BatchingClient`s, so the two
// servers see `K × batch_l` batches — the same throughput lever as the
// self-play data path.
// ====================================================================== //

/// Play a full paired evaluation match in parallel: `pair_seeds.len()` pairs,
/// pair `i` playing game A (challenger = P0) and game B (challenger = P1) both
/// from `Rng::new(pair_seeds[i])` — byte-identical pairing semantics to
/// [`crate::run_eval_match`]. The caller pre-draws `pair_seeds` from its master
/// eval rng (one `next_u64` per pair, exactly like the sequential loop), so the
/// master-stream evolution is unchanged.
///
/// Worker-count invariance: each pair's two games depend only on its seed and the
/// (batch-invariant on CPU/fp32) evaluators; the tallies are sums, so the result
/// is independent of scheduling. With IDENTICAL champion == challenger nets each
/// pair yields exactly one Challenger and one Champion win (the color-fairness
/// invariant), preserving the exact-0.5 identical-nets guarantee.
pub fn run_parallel_eval_match(
    champion_server: &BatchingServer,
    challenger_server: &BatchingServer,
    cfg: &crate::EvalConfig,
    pair_seeds: &[u64],
    k_workers: usize,
    batch_l: usize,
) -> crate::MatchResult {
    run_parallel_eval_match_asym(
        champion_server,
        challenger_server,
        cfg,
        pair_seeds,
        k_workers,
        batch_l,
        batch_l,
    )
}

/// [`run_parallel_eval_match`] with PER-SIDE `batch_l` (see
/// [`crate::play_eval_game_batched_asym`]) — used by the `sprt` bin to A/B the
/// batched search itself (e.g. batch-1 champion vs batch-8 challenger, same net).
#[allow(clippy::too_many_arguments)]
pub fn run_parallel_eval_match_asym(
    champion_server: &BatchingServer,
    challenger_server: &BatchingServer,
    cfg: &crate::EvalConfig,
    pair_seeds: &[u64],
    k_workers: usize,
    batch_l_champion: usize,
    batch_l_challenger: usize,
) -> crate::MatchResult {
    run_parallel_eval_match_impl(
        champion_server,
        challenger_server,
        cfg,
        pair_seeds,
        &[],
        k_workers,
        batch_l_champion,
        batch_l_challenger,
    )
    .result
}

/// [`run_parallel_eval_match`] with OPENING-PAIR starts + pentanomial pair
/// scoring — the parallel twin of [`crate::run_eval_match_openings`].
///
/// Pair `i` plays its two color-swapped games from
/// `starts[crate::opening_index(pair_seeds[i], starts.len())]` (the SAME
/// deterministic pick as the sequential path — pair composition is a pure
/// function of the pre-drawn seed, independent of workers/scheduling), and the
/// pair outcome is histogrammed into the pentanomial bins.
///
/// LEGACY EQUIVALENCE: `starts = &[]` plays every pair from
/// [`GameState::start`] — byte-identical games and `.result` tallies to
/// [`run_parallel_eval_match`] on the same seeds.
pub fn run_parallel_eval_match_openings(
    champion_server: &BatchingServer,
    challenger_server: &BatchingServer,
    cfg: &crate::EvalConfig,
    pair_seeds: &[u64],
    starts: &[GameState],
    k_workers: usize,
    batch_l: usize,
) -> crate::PairMatchResult {
    run_parallel_eval_match_impl(
        champion_server,
        challenger_server,
        cfg,
        pair_seeds,
        starts,
        k_workers,
        batch_l,
        batch_l,
    )
}

/// Shared engine behind the three public parallel-eval entry points: paired
/// color-swapped games over pre-drawn `pair_seeds`, optional opening starts,
/// per-side batch configs, pentanomial pair tallies.
///
/// ## What is and is not invariant (corrected — audit_aug11)
///
/// The AGGREGATION is worker-count- and scheduling-invariant: every tally is a
/// pure sum over pairs, and each pair's opening and rng stream are pure
/// functions of its pre-drawn seed. That is all this function guarantees.
///
/// The GAMES are not. Leaves reach the GPU through [`BatchingServer`]'s
/// time-windowed coalescer, so which leaves share a forward depends on thread
/// scheduling and machine load; per Contract #3 (module docs) a CUDA forward is
/// not bit-identical across batch compositions, and a last-ULP prior difference
/// can flip `best_action`. Two runs with identical seeds may therefore differ.
/// Measured on the win box (tch/fp32/4070 Ti, prod9_final vs prod6b_plus184,
/// 128 sims, start position): identical W/L/D and pentanomial across 3 repeats
/// at workers=8 and across workers=1/2/8 — so the effect did not bite there,
/// but it is NOT prevented by construction and must not be relied on. Only the
/// CPU path is pinned (`batching_client_eq_solo`).
#[allow(clippy::too_many_arguments)]
fn run_parallel_eval_match_impl(
    champion_server: &BatchingServer,
    challenger_server: &BatchingServer,
    cfg: &crate::EvalConfig,
    pair_seeds: &[u64],
    starts: &[GameState],
    k_workers: usize,
    batch_l_champion: usize,
    batch_l_challenger: usize,
) -> crate::PairMatchResult {
    use crate::{pair_bin, play_eval_game_batched_asym, GameWinner};

    // FPU: the gate has always run the legacy NaN (Q=0 for unvisited children)
    // FPU while the DEPLOYED search runs 0.2 (webserve.rs:692, the fix for the
    // measured "1 sim beats 8 sims" inversion) — so "512 sims" names two
    // different searches and the gate is not measuring what ships. Flipping it
    // silently would invalidate every historical gate reading, so it is an
    // opt-in knob: run a controlled A/B (`probe_eval` with and without) before
    // changing the production default.
    let eval_fpu: f32 = std::env::var("QUORIDOR_EVAL_FPU")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(f32::NAN);
    let mk = |l: usize| BatchedConfig {
        batch_l: l.max(1),
        n_vl: 1,
        max_collisions: l.max(1) as u32,
        early_stop: false,
        fpu_reduction: eval_fpu,
        forced_k: 0.0,
        solver: false,
        eval_tt: false,
    };
    let bcfg_champ = mk(batch_l_champion);
    let bcfg_chall = mk(batch_l_challenger);
    let next = AtomicU64::new(0);
    let challenger_wins = AtomicU64::new(0);
    let champion_wins = AtomicU64::new(0);
    let draws = AtomicU64::new(0);
    let penta: [AtomicU64; 5] = Default::default();
    let n_threads = k_workers.max(1).min(pair_seeds.len().max(1));

    thread::scope(|scope| {
        for _ in 0..n_threads {
            let champ_client = champion_server.client();
            let chall_client = challenger_server.client();
            let (next, cw, pw, dr) = (&next, &challenger_wins, &champion_wins, &draws);
            let penta = &penta;
            scope.spawn(move || {
                loop {
                    let claimed = next.fetch_add(1, Ordering::Relaxed) as usize;
                    if claimed >= pair_seeds.len() {
                        break;
                    }
                    let pair_seed = pair_seeds[claimed];
                    // Opening pick: deterministic from the pair seed (empty
                    // starts = the legacy start position).
                    let start = if starts.is_empty() {
                        GameState::start()
                    } else {
                        starts[crate::opening_index(pair_seed, starts.len())]
                    };
                    // Game A (challenger = P0) and game B (challenger = P1), both
                    // from the same fresh per-pair stream (CRN variance reduction)
                    // and the same opening.
                    let mut outcomes = [GameWinner::Draw; 2];
                    for (slot, challenger_is_p0) in [true, false].into_iter().enumerate() {
                        let mut rng = Rng::new(pair_seed);
                        let w = play_eval_game_batched_asym(
                            start,
                            &champ_client,
                            &chall_client,
                            challenger_is_p0,
                            cfg,
                            bcfg_champ,
                            bcfg_chall,
                            &mut rng,
                        );
                        outcomes[slot] = w;
                        match w {
                            GameWinner::Challenger => cw.fetch_add(1, Ordering::Relaxed),
                            GameWinner::Champion => pw.fetch_add(1, Ordering::Relaxed),
                            GameWinner::Draw => dr.fetch_add(1, Ordering::Relaxed),
                        };
                    }
                    penta[pair_bin(outcomes[0], outcomes[1])].fetch_add(1, Ordering::Relaxed);
                }
                drop(champ_client);
                drop(chall_client);
            });
        }
    });

    let n_games = 2 * pair_seeds.len() as u32;
    let result = crate::MatchResult {
        n_games,
        challenger_wins: challenger_wins.into_inner() as u32,
        champion_wins: champion_wins.into_inner() as u32,
        draws: draws.into_inner() as u32,
    };
    debug_assert_eq!(
        result.challenger_wins + result.champion_wins + result.draws,
        n_games
    );
    let penta = penta.map(|c| c.into_inner() as u32);
    debug_assert_eq!(penta.iter().sum::<u32>(), pair_seeds.len() as u32);
    crate::PairMatchResult { result, penta }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcts::run_mcts;
    use crate::{CapScoring, GameResult};
    use std::path::Path;

    const MODEL: &str = "python/artifacts/model.pt";

    /// Is the checkpoint present? When absent, honors `QUORIDOR_REQUIRE_MODEL=1`
    /// by panicking instead of silently skipping, so a green CI run with the flag
    /// set GUARANTEES the cross-game determinism gate `batching_client_eq_solo`
    /// (and the shutdown gate) actually executed rather than no-op'd.
    fn model_present() -> bool {
        if Path::new(MODEL).exists() {
            return true;
        }
        if matches!(
            std::env::var("QUORIDOR_REQUIRE_MODEL").ok().as_deref(),
            Some("1") | Some("true")
        ) {
            panic!(
                "QUORIDOR_REQUIRE_MODEL set but {MODEL} is missing — \
                 run python/export_torchscript.py first"
            );
        }
        eprintln!("SKIP: {MODEL} not found");
        false
    }

    /// Play a full game solo from `start`, recording the `(best_action,
    /// visit_counts)` of each move. Deterministic for a fixed evaluator.
    fn play_solo<E: Evaluator>(
        start: GameState,
        ev: &E,
        n_sims: u32,
        c_puct: f64,
        max_plies: u32,
    ) -> Vec<(usize, Vec<(usize, u32)>)> {
        let mut state = start;
        let mut ply = 0u32;
        let mut trace = Vec::new();
        while !state.is_terminal() && ply < max_plies {
            let res = run_mcts(state, ev, n_sims, c_puct);
            trace.push((res.best_action, res.visit_counts.clone()));
            let mv = index_to_move(&state, res.best_action).expect("legal");
            state.make_move(mv);
            ply += 1;
        }
        trace
    }

    // --- Test #1 (PARALLEL): batching server game == solo game ------------- //
    /// A designated game played through the cross-game batcher (with several
    /// OTHER games hammering the server concurrently) must reproduce, move for
    /// move, the same game played solo against the raw evaluator. CPU/fp32 so the
    /// batched forward agrees with the batch-1 forward (Contract #3). Skipped if
    /// `model.pt` is absent.
    #[test]
    fn batching_client_eq_solo() {
        if !model_present() {
            return;
        }
        let n_sims = 64u32;
        let c_puct = 1.5f64;
        let max_plies = 16u32;
        let start = GameState::start();

        // Solo reference against a raw CPU/fp32 evaluator (batch-1 forwards).
        let solo_ev = TchEvaluator::with_config(MODEL, tch::Device::Cpu, false).expect("cpu");
        let solo = play_solo(start, &solo_ev, n_sims, c_puct, max_plies);
        drop(solo_ev);

        // Now run the SAME game through the batcher, with K-1 noisy background
        // games keeping the server busy so batches are genuinely mixed.
        let server_ev = TchEvaluator::with_config(MODEL, tch::Device::Cpu, false).expect("cpu");
        let server = BatchingServer::new(server_ev, Duration::from_micros(500));

        let batched = thread::scope(|scope| {
            // Background load: 4 threads playing random games until told to stop.
            let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let mut bg = Vec::new();
            for t in 0..4 {
                let client = server.client();
                let stop = Arc::clone(&stop);
                bg.push(scope.spawn(move || {
                    let mut rng = Rng::new(0xABCD ^ (t as u64 + 1));
                    while !stop.load(Ordering::Relaxed) {
                        let mut s = random_opening(&mut rng);
                        let mut p = 0;
                        while !s.is_terminal() && p < 12 && !stop.load(Ordering::Relaxed) {
                            let r = run_mcts(s, &client, 32, c_puct);
                            let mv = index_to_move(&s, r.best_action).expect("legal");
                            s.make_move(mv);
                            p += 1;
                        }
                    }
                }));
            }

            // The designated game on its own client.
            let client = server.client();
            let trace = play_solo(start, &client, n_sims, c_puct, max_plies);
            drop(client);

            stop.store(true, Ordering::Relaxed);
            for h in bg {
                let _ = h.join();
            }
            trace
        });
        drop(server);

        assert_eq!(
            solo.len(),
            batched.len(),
            "game length differs: solo {} vs batched {}",
            solo.len(),
            batched.len()
        );
        for (i, (s, b)) in solo.iter().zip(&batched).enumerate() {
            assert_eq!(s.0, b.0, "move {i}: best_action solo {} vs batched {}", s.0, b.0);
            assert_eq!(s.1, b.1, "move {i}: visit_counts diverged");
        }
    }

    /// Play a full game solo from `start` using the within-tree batched search
    /// (`run_mcts_batched`), recording `(best_action, visit_counts)` per move.
    fn play_solo_batched<B: BatchEvaluator>(
        start: GameState,
        ev: &B,
        n_sims: u32,
        c_puct: f64,
        max_plies: u32,
        bcfg: BatchedConfig,
    ) -> Vec<(usize, Vec<(usize, u32)>)> {
        let mut state = start;
        let mut ply = 0u32;
        let mut trace = Vec::new();
        while !state.is_terminal() && ply < max_plies {
            let res = run_mcts_batched(state, ev, n_sims, c_puct, bcfg);
            trace.push((res.best_action, res.visit_counts.clone()));
            let mv = index_to_move(&state, res.best_action).expect("legal");
            state.make_move(mv);
            ply += 1;
        }
        trace
    }

    // --- Test #1b (PARALLEL, L6): batched server game == solo batched game --- //
    /// A game played through the cross-game batcher with the L6 WITHIN-TREE batched
    /// search (batch_l=16 virtual-loss waves), co-batched with K-1 noisy background
    /// games, must reproduce move-for-move the same game played solo against the raw
    /// evaluator with the identical `run_mcts_batched` config. CPU/fp32 so the
    /// coalesced forward is batch-invariant (Contract #3). Guards L6 multiplexing.
    #[test]
    fn batching_client_batched_eq_solo() {
        if !model_present() {
            return;
        }
        let n_sims = 96u32;
        let c_puct = 1.5f64;
        let max_plies = 16u32;
        let bcfg = BatchedConfig {
            batch_l: 16,
            n_vl: 1,
            max_collisions: 16,
            early_stop: false,
            fpu_reduction: f32::NAN,
            forced_k: 0.0,
            solver: false,
            eval_tt: false,
        };
        let start = GameState::start();

        // Solo reference: batched search against a raw CPU/fp32 evaluator.
        let solo_ev = TchEvaluator::with_config(MODEL, tch::Device::Cpu, false).expect("cpu");
        let solo = play_solo_batched(start, &solo_ev, n_sims, c_puct, max_plies, bcfg);
        drop(solo_ev);

        // Same game through the batcher with K-1 noisy background games (each also
        // emitting batched waves) keeping co-batches genuinely mixed.
        let server_ev = TchEvaluator::with_config(MODEL, tch::Device::Cpu, false).expect("cpu");
        let server = BatchingServer::new(server_ev, Duration::from_micros(500));

        let batched = thread::scope(|scope| {
            let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let mut bg = Vec::new();
            for t in 0..4 {
                let client = server.client();
                let stop = Arc::clone(&stop);
                bg.push(scope.spawn(move || {
                    let mut rng = Rng::new(0xBEEF ^ (t as u64 + 1));
                    let bg_cfg = BatchedConfig {
                        batch_l: 8,
                        n_vl: 1,
                        max_collisions: 8,
                        early_stop: false,
                        fpu_reduction: f32::NAN,
                        forced_k: 0.0,
                        solver: false,
                        eval_tt: false,
                    };
                    while !stop.load(Ordering::Relaxed) {
                        let mut s = random_opening(&mut rng);
                        let mut p = 0;
                        while !s.is_terminal() && p < 12 && !stop.load(Ordering::Relaxed) {
                            let r = run_mcts_batched(s, &client, 48, c_puct, bg_cfg);
                            let mv = index_to_move(&s, r.best_action).expect("legal");
                            s.make_move(mv);
                            p += 1;
                        }
                    }
                }));
            }

            let client = server.client();
            let trace = play_solo_batched(start, &client, n_sims, c_puct, max_plies, bcfg);
            drop(client);

            stop.store(true, Ordering::Relaxed);
            for h in bg {
                let _ = h.join();
            }
            trace
        });
        drop(server);

        assert_eq!(
            solo.len(),
            batched.len(),
            "game length differs: solo {} vs batched {}",
            solo.len(),
            batched.len()
        );
        for (i, (s, b)) in solo.iter().zip(&batched).enumerate() {
            assert_eq!(s.0, b.0, "move {i}: best_action solo {} vs batched {}", s.0, b.0);
            assert_eq!(s.1, b.1, "move {i}: visit_counts diverged");
        }
    }

    // --- Test #2 (PARALLEL): clean shutdown, in-flight answered ------------- //
    /// Dropping all clients lets the server thread exit without hang/panic, and
    /// requests issued before shutdown are answered. Uses a trivial CPU/fp32
    /// evaluator if the model is present; skipped otherwise.
    #[test]
    fn server_shutdown_clean() {
        if !model_present() {
            return;
        }
        let ev = TchEvaluator::with_config(MODEL, tch::Device::Cpu, false).expect("cpu");
        let server = BatchingServer::new(ev, Duration::from_micros(200));

        // A few in-flight evaluations are answered correctly.
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..8 {
                let client = server.client();
                handles.push(scope.spawn(move || {
                    let (priors, value) = client.evaluate(&GameState::start());
                    assert!(!priors.is_empty(), "got priors");
                    assert!((-1.0..=1.0).contains(&value), "value in range");
                }));
            }
            for h in handles {
                h.join().expect("client thread ok");
            }
        });

        // All clients are dropped (scope ended). Dropping the server joins the
        // worker; if this returns, shutdown was clean (the test would hang
        // otherwise).
        drop(server);
    }

    /// Structural equality for GameResult (compares the cap score by bits).
    fn result_eq(a: GameResult, b: GameResult) -> bool {
        match (a, b) {
            (GameResult::Win(x), GameResult::Win(y)) => x == y,
            (GameResult::CapDraw, GameResult::CapDraw) => true,
            (
                GameResult::CapGoalDistance { score_p0: x },
                GameResult::CapGoalDistance { score_p0: y },
            ) => x.to_bits() == y.to_bits(),
            _ => false,
        }
    }

    /// Build the self-play GameConfig used by the determinism gates (small + with
    /// the NOISE path on, since that is the orchestrator default and is the path
    /// not previously exercised through a BatchingClient).
    fn det_cfg() -> GameConfig {
        let mut g = GameConfig::default();
        g.params.n_sims = 32;
        g.move_cap = 30;
        g.use_root_noise = true;
        g.cap_scoring = CapScoring::GoalDistance;
        g
    }

    fn assert_outcomes_byte_eq(seq: &[GameOutcome], par: &[GameOutcome]) {
        assert_eq!(seq.len(), par.len(), "game count differs");
        for (gi, (a, b)) in seq.iter().zip(par).enumerate() {
            assert_eq!(a.plies, b.plies, "game {gi}: plies differ");
            assert!(result_eq(a.result, b.result), "game {gi}: result differs");
            assert_eq!(a.samples.len(), b.samples.len(), "game {gi}: sample count differs");
            for (si, (sa, sb)) in a.samples.iter().zip(&b.samples).enumerate() {
                // Compare state/policy by BITS (like value) so the gate is exactly
                // as strict as to_bits() — f32 `==` treats +0.0/-0.0 as equal and
                // NaN as unequal, which would be strictly weaker.
                assert!(
                    sa.state.iter().zip(&sb.state).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "game {gi} sample {si}: state differs"
                );
                assert!(
                    sa.policy.iter().zip(&sb.policy).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "game {gi} sample {si}: policy differs"
                );
                assert_eq!(sa.value.to_bits(), sb.value.to_bits(), "game {gi} sample {si}: value differs");
                assert_eq!(sa.player, sb.player, "game {gi} sample {si}: player differs");
            }
        }
    }

    // --- DONE-WHEN gate: parallel K-worker self-play == sequential, byte-for-byte //
    #[test]
    fn parallel_selfplay_eq_sequential() {
        if !model_present() {
            return;
        }
        let base_seed = 0xA17E_5EEDu64;
        let games = 6u32;
        let game_cfg = det_cfg();

        // GOLD reference: sequential, RAW CPU/fp32 evaluator, per-game seeds.
        let raw = TchEvaluator::with_config(MODEL, tch::Device::Cpu, false).expect("cpu");
        let mut seq: Vec<GameOutcome> = Vec::with_capacity(games as usize);
        for i in 0..games {
            let mut rng = Rng::new(game_seed(base_seed, i));
            seq.push(play_self_play_game(GameState::start(), &raw, &game_cfg, &mut rng));
        }
        drop(raw);

        // PARALLEL: 4 workers sharing a batching server over the SAME net (CPU/fp32).
        let server_ev =
            TchEvaluator::with_config_capacity(MODEL, tch::Device::Cpu, false, 8).expect("cpu");
        let server = BatchingServer::new(server_ev, Duration::from_micros(500));
        let par = run_parallel_selfplay(
            &server,
            games,
            base_seed,
            &game_cfg,
            ParallelSelfPlay::sequential(4),
        );
        drop(server);

        assert!(seq.iter().any(|g| !g.samples.is_empty()), "self-play produced no samples");
        assert_outcomes_byte_eq(&seq, &par);
    }

    // --- worker-count invariance: k=1 and k=4 produce identical samples --------- //
    #[test]
    fn parallel_selfplay_worker_count_invariant() {
        if !model_present() {
            return;
        }
        let base_seed = 0xBEEF_F00Du64;
        let games = 5u32;
        let game_cfg = det_cfg();
        let ev = TchEvaluator::with_config_capacity(MODEL, tch::Device::Cpu, false, 8).expect("cpu");
        let server = BatchingServer::new(ev, Duration::from_micros(400));
        let k1 = run_parallel_selfplay(&server, games, base_seed, &game_cfg, ParallelSelfPlay::sequential(1));
        let k4 = run_parallel_selfplay(&server, games, base_seed, &game_cfg, ParallelSelfPlay::sequential(4));
        drop(server);
        assert_outcomes_byte_eq(&k1, &k4);
    }

    // --- BATCHED (batch_l>1) worker-count invariance: k=1 == k=4 --------------- //
    /// The within-tree-batched data path (`batch_l = 4`) must also be
    /// worker-count-invariant: game `i`'s trajectory depends only on its per-game
    /// seed and the (CPU/fp32 batch-invariant) evaluator, never on how many workers
    /// or which co-batched waves happened to share a forward. This is the
    /// determinism guarantee the loop relies on when it enables `batch_l > 1` for
    /// throughput. (It does NOT assert equality with the single-leaf path — batched
    /// virtual loss intentionally perturbs the visit counts.)
    #[test]
    fn parallel_selfplay_batched_worker_count_invariant() {
        if !model_present() {
            return;
        }
        let base_seed = 0x5A5A_1234u64;
        let games = 5u32;
        let game_cfg = det_cfg();
        // b_max must hold K concurrent batch_l-wide waves: 4 workers * batch_l 4 = 16.
        let ev = TchEvaluator::with_config_capacity(MODEL, tch::Device::Cpu, false, 16).expect("cpu");
        let server = BatchingServer::new(ev, Duration::from_micros(400));
        let bcfg1 = ParallelSelfPlay { k_workers: 1, batch_l: 4, n_vl: 1, fpu_reduction: f32::NAN };
        let bcfg4 = ParallelSelfPlay { k_workers: 4, batch_l: 4, n_vl: 1, fpu_reduction: f32::NAN };
        let k1 = run_parallel_selfplay(&server, games, base_seed, &game_cfg, bcfg1);
        let k4 = run_parallel_selfplay(&server, games, base_seed, &game_cfg, bcfg4);
        drop(server);
        assert!(k1.iter().any(|g| !g.samples.is_empty()), "batched self-play produced no samples");
        assert_outcomes_byte_eq(&k1, &k4);
    }

    // --- MCGS driver dispatch (QUORIDOR_MCGS_DRIVER=1) ----------------------- //
    /// The ARMED worker dispatch (via the per-thread test override — the env
    /// OnceLock stays untouched for sibling tests) must (a) play complete
    /// games with normalized policy targets, (b) stamp `search_driver =
    /// "mcgs"`, and (c) be EXACTLY [`play_self_play_game_mcgs`] under the
    /// mirrored graph config — proven by byte-equality against a direct
    /// sequential run of the graph driver on the raw CPU/fp32 evaluator with
    /// the same per-game seeds (the same equivalence shape as
    /// `parallel_selfplay_eq_sequential`, so a silent fall-through to the
    /// tree path or a drifted config mirror cannot pass).
    #[test]
    fn parallel_selfplay_mcgs_driver_dispatch() {
        if !model_present() {
            return;
        }
        let base_seed = 0x9C65_D81Bu64;
        let games = 2u32;
        let game_cfg = det_cfg();

        crate::selfgame::MCGS_DRIVER_TEST_OVERRIDE.with(|c| c.set(Some(true)));
        assert_eq!(
            game_cfg.label_convention().search_driver,
            "mcgs",
            "armed stamp must say mcgs"
        );
        // b_max holds K concurrent batch_l-wide waves: 2 workers * batch_l 4 = 8.
        let ev = TchEvaluator::with_config_capacity(MODEL, tch::Device::Cpu, false, 8).expect("cpu");
        let server = BatchingServer::new(ev, Duration::from_micros(400));
        let armed = run_parallel_selfplay(
            &server,
            games,
            base_seed,
            &game_cfg,
            ParallelSelfPlay { k_workers: 2, batch_l: 4, n_vl: 1, fpu_reduction: f32::NAN },
        );
        drop(server);
        crate::selfgame::MCGS_DRIVER_TEST_OVERRIDE.with(|c| c.set(None));
        assert_eq!(game_cfg.label_convention().search_driver, "tree", "disarmed stamp restored");

        assert_eq!(armed.len(), games as usize);
        assert!(armed.iter().all(|g| !g.samples.is_empty()), "armed games must record samples");
        for (gi, g) in armed.iter().enumerate() {
            for (si, s) in g.samples.iter().enumerate() {
                let sum: f32 = s.policy.iter().sum();
                assert!(
                    (sum - 1.0).abs() < 1e-3,
                    "game {gi} sample {si}: armed policy target must normalize ({sum})"
                );
            }
        }

        // Byte-exact against the graph driver run directly with the mirrored
        // config (CPU/fp32: the BatchingClient forward == the raw forward).
        let raw = TchEvaluator::with_config(MODEL, tch::Device::Cpu, false).expect("cpu");
        let mut direct: Vec<GameOutcome> = Vec::with_capacity(games as usize);
        for i in 0..games {
            let mut rng = Rng::new(game_seed(base_seed, i));
            let mut mcfg = crate::mcgs::McgsBatchedConfig::new(4);
            mcfg.vloss = 1;
            direct.push(play_self_play_game_mcgs(
                GameState::start(),
                &raw,
                &game_cfg,
                mcfg,
                &mut rng,
            ));
        }
        assert_outcomes_byte_eq(&direct, &armed);
    }

    // --- parallel eval match: exact-0.5 color fairness + worker invariance --- //
    /// With IDENTICAL champion == challenger nets, every pair must yield exactly
    /// one Challenger and one Champion win (game A and B run the same searches
    /// from the same seed; only the role label swaps) => EXACT 0.5 win-rate and 0
    /// draws — the same invariant the sequential `run_eval_match` pins. Checked at
    /// k_workers 1 and 4 (tallies are sums => worker-count-invariant), batch_l 4.
    #[test]
    fn parallel_eval_match_color_fairness() {
        if !model_present() {
            return;
        }
        let cfg = crate::EvalConfig {
            n_games: 6,
            n_sims: 24,
            move_cap: 60,
            ..crate::EvalConfig::default()
        };
        // Pre-draw pair seeds exactly like the orchestrator does.
        let mut rng = Rng::new(0xE7A1_5EED);
        let pair_seeds: Vec<u64> = (0..cfg.n_games / 2).map(|_| rng.next_u64()).collect();

        let champ =
            TchEvaluator::with_config_capacity(MODEL, tch::Device::Cpu, false, 16).expect("cpu");
        let chall =
            TchEvaluator::with_config_capacity(MODEL, tch::Device::Cpu, false, 16).expect("cpu");
        let champ_server = BatchingServer::new(champ, Duration::from_micros(400));
        let chall_server = BatchingServer::new(chall, Duration::from_micros(400));

        for k in [1usize, 4] {
            let r = run_parallel_eval_match(&champ_server, &chall_server, &cfg, &pair_seeds, k, 4);
            assert_eq!(r.n_games, 6, "k={k}");
            // With identical nets each pair's two games run the SAME searches from
            // the SAME seed, so outcomes are symmetric: decisive pairs split 1-1
            // (role label swaps) and capped pairs draw BOTH games. Hence wins are
            // equal, draws are even, and the win-rate is EXACTLY 0.5 — the same
            // color-fairness invariant the sequential run_eval_match pins (its
            // zero-draw form assumed a cap the untrained net never hits).
            assert_eq!(
                r.challenger_wins, r.champion_wins,
                "k={k}: decisive games must split symmetrically"
            );
            assert_eq!(r.draws % 2, 0, "k={k}: draws must come in symmetric pairs");
            assert_eq!(r.challenger_win_rate(), 0.5, "k={k}: exact 0.5");
        }

        // OPENING-PAIR path through the same servers: identical nets from BOOK
        // starts must land every pair in the middle pentanomial bin (decisive
        // pairs split 1-1, capped pairs double-draw — both are bin 2), keep the
        // exact 0.5, and stay worker-count-invariant. Also pins that empty
        // starts reproduce the legacy result byte-for-byte.
        let starts: Vec<GameState> = {
            let mk = |line: &[&str]| {
                let line: Vec<String> = line.iter().map(|s| s.to_string()).collect();
                let mut s = GameState::start();
                let n = crate::selfgame::apply_opening_line(&mut s, &line);
                assert_eq!(n as usize, line.len(), "test opening must replay fully");
                s
            };
            vec![mk(&["e2", "e8"]), mk(&["e2", "e8", "e3", "e7"])]
        };
        let legacy = run_parallel_eval_match(&champ_server, &chall_server, &cfg, &pair_seeds, 4, 4);
        let empty = run_parallel_eval_match_openings(
            &champ_server, &chall_server, &cfg, &pair_seeds, &[], 4, 4,
        );
        assert_eq!(empty.result, legacy, "empty starts must equal the legacy path");
        let r1 = run_parallel_eval_match_openings(
            &champ_server, &chall_server, &cfg, &pair_seeds, &starts, 1, 4,
        );
        let r4 = run_parallel_eval_match_openings(
            &champ_server, &chall_server, &cfg, &pair_seeds, &starts, 4, 4,
        );
        assert_eq!(r1, r4, "openings result must be worker-count-invariant");
        assert_eq!(r1.pairs(), 3);
        assert_eq!(
            r1.penta,
            [0, 0, 3, 0, 0],
            "identical nets: every opening pair must split 1-1 (or double-draw)"
        );
        assert_eq!(r1.result.challenger_win_rate(), 0.5, "openings: exact 0.5");

        drop(chall_server);
        drop(champ_server);
    }
}
