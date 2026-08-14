//! `tch` (libtorch) inference evaluator — `#[cfg(feature = "nn")]` only.
//!
//! Loads a TorchScript `CModule` (the traced `QuoridorNet`, exported by
//! `python/export_torchscript.py`) and implements [`crate::mcts::Evaluator`] by
//! reproducing `inference.py`'s pipeline exactly:
//!
//! ```text
//! encode -> forward -> mask illegal -> stable softmax over legal -> (priors, value)
//! ```
//!
//! This file is the ONLY place `tch` is used; the pure search core in
//! `src/mcts.rs` never references libtorch and compiles without it.
//!
//! ## Forward-path levers (Ada / 4070 Ti)
//!
//! The hot forward path applies, per the FWD plan, on devices where it wins:
//! - **L1 channels_last (NHWC)**: the conv input is relaid to NHWC through the
//!   `nn-tf32` C++ shim so cuDNN benchmark selects the much faster Ada NHWC
//!   kernels. (`tch` 0.23 exposes no `MemoryFormat`, hence the shim.)
//! - **L2 GPU masked-softmax**: illegal logits are `masked_fill`ed to `-inf` and
//!   softmaxed ON DEVICE (upcast reduction to f32), deleting the per-row CPU
//!   softmax loop that dominated the host stage.
//! - **L3/L4 overhead kill**: ONE buffer-reusing path (`eval_into`) serves every
//!   caller — states encode straight into a pinned host buffer, a single pinned
//!   non-blocking H2D fills a reused device buffer, the illegal mask rides along
//!   in its own reused pinned buffer, and only the final (N,140) probs + (N,)
//!   value are copied back (one D2H each). No per-call `Vec`/tensor churn.
//!
//! ## Per-platform config ([`DeviceConfig`])
//!
//! Opposite optima across GPUs, so the config is chosen ONCE at startup, never
//! global. Precedence: **env overrides** (`QUORIDOR_FP16`,
//! `QUORIDOR_CHANNELS_LAST`, `QUORIDOR_CUDA_GRAPH`, `QUORIDOR_DOUBLE_BUFFER`,
//! `QUORIDOR_BMAX`, parse `0/1`) win over **capability-detect** (sm_89 Ada ->
//! fp16+NHWC+b1024; sm_120/121 Blackwell -> fp32-eager+b256; unknown ->
//! conservative fp32-eager + optional startup auto-tune). Detection reads the
//! compute capability via the `nn-tf32` device-props shim when available, else
//! `nvidia-smi --query-gpu=compute_cap`. `QUORIDOR_AUTOTUNE=1` forces the
//! one-time auto-tune; unknown archs trigger it automatically.
//!
//! - Device is CUDA-if-available by default; override with `QUORIDOR_DEVICE`
//!   (`cpu` / `cuda`). `QUORIDOR_DEVICE=cuda` fails fast if no CUDA is present.
//! - Tests/benches that need a specific device+dtype call
//!   [`TchEvaluator::with_config`] / [`TchEvaluator::with_device_config`] rather
//!   than mutating the env, so concurrent tests cannot race on the
//!   process-global `QUORIDOR_*` vars.

use std::sync::Mutex;

use tch::{CModule, Device, IValue, Kind, Tensor};

use crate::encode::{encode20_into, planes_from_env, PLANES, PLANES20, PLANE_SIZE};
use crate::mcts::{BatchEvaluator, Evaluator};
use crate::{encode_into, legal_mask_into, GameState, ACTION_COUNT};

/// Default maximum batch the reused buffers are sized for (the server drains at
/// most this many leaves per forward). Overridable via [`TchEvaluator::with_config_capacity`].
pub const DEFAULT_B_MAX: usize = 1024;

/// One `(priors, value)` evaluation result.
type EvalResult = (Vec<(usize, f32)>, f32);

/// Per-device forward-path configuration. Chosen once at startup (see module
/// docs) and never mutated globally. `cuda_graph` (L7) / `double_buffer` (L5) are
/// the PIPE-phase levers: they route the forward through the `nn-cudagraph` CUDA
/// pipeline (`csrc/torch_pipe.cpp`) with mandatory eager fallback. Both default
/// **off**, are inert without the `nn-cudagraph` feature (forced off by
/// [`HAS_PIPE`]), and are enabled only by env (`QUORIDOR_CUDA_GRAPH` /
/// `QUORIDOR_DOUBLE_BUFFER`) once proven green per device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceConfig {
    /// Run the forward in fp16 (CUDA tensor-core path).
    pub fp16: bool,
    /// Relay the conv input to channels_last (NHWC) — Ada win, needs the shim.
    pub channels_last: bool,
    /// PIPE phase: capture/replay the fixed-shape forward as a CUDA graph.
    pub cuda_graph: bool,
    /// PIPE phase: overlap H2D + tree-work with prior compute via a copy stream.
    pub double_buffer: bool,
    /// Largest batch the reused pinned host / device buffers are sized for.
    pub b_max: usize,
    /// Input plane count this instance encodes/forwards: 16 (classic encoding)
    /// or 20 (v20 wall-saliency). PER-INSTANCE, never a process global — one
    /// process may serve a 20-plane champion and a 16-plane anchor at once.
    /// Validated at construction; default 16. `QUORIDOR_PLANES` seeds only the
    /// DEFAULT in the env-reading constructors (`new` / `with_config*`);
    /// explicit-planes call sites are never affected by it.
    pub planes: usize,
}

impl DeviceConfig {
    /// The CPU configuration: everything off, fp32, default capacity, 16 planes.
    pub fn cpu() -> Self {
        DeviceConfig {
            fp16: false,
            channels_last: false,
            cuda_graph: false,
            double_buffer: false,
            b_max: DEFAULT_B_MAX,
            planes: PLANES,
        }
    }
}

/// Reused per-forward scratch, guarded by a `Mutex` so the single buffer-reusing
/// path can serve `&self` callers (the cross-game server owns the evaluator and
/// hits an uncontended lock; the within-tree [`BatchEvaluator`] seam shares the
/// same buffers instead of allocating). One forward runs at a time per device
/// anyway, so serializing here is free and also keeps the non-reentrant module
/// forward safe.
struct Scratch {
    /// `(b_max,planes,9,9)` f32 host buffer, pinned on CUDA, that states encode
    /// directly into — removes the per-call `vec` + `from_slice` allocation.
    host_buf: Tensor,
    /// `(b_max,planes,9,9)` f32 device buffer reused as the H2D destination (CUDA).
    dev_buf: Option<Tensor>,
    /// `(b_max,140)` Bool host buffer, pinned on CUDA: `true` == illegal action.
    mask_host: Tensor,
    /// `(b_max,140)` Bool device buffer reused as the mask H2D destination.
    mask_dev: Option<Tensor>,
    /// Reused host scratch for the softmaxed-prob / value readbacks.
    probs_host: Vec<f32>,
    vals_host: Vec<f32>,
    /// Reused per-state legal-mask scratch (avoids a per-state stack array).
    legal_scratch: [bool; ACTION_COUNT],
    /// PIPE-phase handle (`nn-cudagraph`): the CUDA-graph + stream pipeline. `None`
    /// = eager tch path. Lives in `Scratch` so the `Mutex` serializes its calls.
    #[cfg(feature = "nn-cudagraph")]
    pipe: Option<pipe_ffi::PipeHandle>,
}

/// A loaded TorchScript policy/value network usable as an MCTS [`Evaluator`].
pub struct TchEvaluator {
    module: CModule,
    device: Device,
    cfg: DeviceConfig,
    scratch: Mutex<Scratch>,
}

/// Pick the inference device. `QUORIDOR_DEVICE=cpu|cuda` overrides auto-detect.
pub fn select_device() -> Device {
    match std::env::var("QUORIDOR_DEVICE").ok().as_deref() {
        Some("cpu") => Device::Cpu,
        Some("cuda") => {
            // Hard override: fail fast with an actionable message rather than
            // panicking deep inside libtorch on the first CUDA op.
            assert!(
                tch::Cuda::is_available(),
                "QUORIDOR_DEVICE=cuda but no CUDA device is available \
                 (torch_cuda not linked? try `cargo clean -p quoridor` then \
                 rebuild with --features nn, and ensure torch/lib is on PATH)"
            );
            Device::Cuda(0)
        }
        _ => Device::cuda_if_available(),
    }
}

/// Parse a `0/1` (or `true/false`) boolean env var; `None` if unset/garbage. A
/// SET-but-unrecognized value (typo like `on`/`yes`/`2`) is warned about rather
/// than silently dropped, so a malformed override does not masquerade as the
/// capability default.
fn parse_bool_env(name: &str) -> Option<bool> {
    match std::env::var(name).ok().as_deref() {
        None => None,
        Some("1") | Some("true") => Some(true),
        Some("0") | Some("false") => Some(false),
        Some(other) => {
            eprintln!(
                "quoridor: {name}={other:?} not understood (expected 0/1 or true/false) — ignoring"
            );
            None
        }
    }
}

/// `nn-tf32` C++ shim: NHWC relayout, TF32 setter, and (optional) device props.
#[cfg(feature = "nn-tf32")]
mod ffi {
    use tch::Tensor;

    /// Opaque C tensor handle — matches torch-sys' `C_tensor`. We only pass the
    /// pointer across FFI, never deref it on the Rust side, so a local opaque
    /// type (cast through) avoids taking a direct `torch-sys` dependency.
    #[repr(C)]
    pub struct CTensor {
        _private: [u8; 0],
    }

    extern "C" {
        pub fn quoridor_enable_tf32(b: bool);
        pub fn quoridor_to_channels_last(t: *mut CTensor) -> *mut CTensor;
        pub fn quoridor_param_to_channels_last(t: *mut CTensor);
        /// Writes major/minor of CUDA device `dev`; returns 1 on success, 0 if
        /// the CUDA device-props shim was not compiled in (no CUDA headers).
        pub fn quoridor_device_sm(dev: i32, major: *mut i32, minor: *mut i32) -> i32;
    }

    /// Relayout `t` to channels_last (NHWC) and return a NEW owned tensor (the
    /// shim `new`s it; `from_ptr` takes ownership). Takes `t` by value — we own
    /// the forward input — since `as_mut_ptr` needs `&mut`; `t` drops here.
    pub fn to_channels_last(mut t: Tensor) -> Tensor {
        let p = t.as_mut_ptr() as *mut CTensor;
        unsafe { Tensor::from_ptr(quoridor_to_channels_last(p) as *mut _) }
    }

    /// Convert every 4D conv weight of `module` to channels_last IN PLACE so
    /// cuDNN selects NHWC kernels (not just transposes the NHWC input back).
    pub fn module_to_channels_last(module: &tch::CModule) {
        if let Ok(params) = module.named_parameters() {
            for (_, mut p) in params {
                let ptr = p.as_mut_ptr() as *mut CTensor;
                unsafe { quoridor_param_to_channels_last(ptr) };
            }
        }
    }

    /// Compute capability of CUDA device `dev` via the props shim, if compiled.
    pub fn device_sm(dev: i32) -> Option<(i32, i32)> {
        let (mut maj, mut min) = (0i32, 0i32);
        let ok = unsafe { quoridor_device_sm(dev, &mut maj, &mut min) };
        if ok == 1 {
            Some((maj, min))
        } else {
            None
        }
    }
}

/// PIPE-phase FFI (`nn-cudagraph`): the opaque CUDA-graph + stream double-buffer
/// pipeline in `csrc/torch_pipe.cpp`. The handle owns its own `torch::jit::Module`
/// and all CUDA buffers/streams; every call returns a failure code on ANY error so
/// the Rust side falls back to the eager tch path. NEVER crashes.
#[cfg(feature = "nn-cudagraph")]
mod pipe_ffi {
    use std::os::raw::{c_char, c_int, c_void};

    extern "C" {
        pub fn quoridor_pipe_create(
            model_path: *const c_char,
            dev: c_int,
            b_max: c_int,
            half: c_int,
            channels_last: c_int,
            double_buffer: c_int,
            try_graph: c_int,
            planes: c_int,
            actions: c_int,
        ) -> *mut c_void;
        pub fn quoridor_pipe_run(
            h: *mut c_void,
            host_in: *const f32,
            mask: *const u8,
            n: c_int,
            probs_out: *mut f32,
            value_out: *mut f32,
        ) -> c_int;
        pub fn quoridor_pipe_graph_ready(h: *mut c_void) -> c_int;
        pub fn quoridor_pipe_free(h: *mut c_void);
    }

    /// Owning wrapper around the opaque pipe handle. `Send` is sound because every
    /// access is serialized under the evaluator's `scratch` `Mutex` (one forward at
    /// a time); the pipe's CUDA streams/graph are not thread-bound. `Drop` frees it.
    pub struct PipeHandle(pub *mut c_void);
    unsafe impl Send for PipeHandle {}

    impl PipeHandle {
        /// Whether the CUDA graph was captured (replay active at b_max).
        pub fn graph_ready(&self) -> bool {
            unsafe { quoridor_pipe_graph_ready(self.0) == 1 }
        }
    }

    impl Drop for PipeHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { quoridor_pipe_free(self.0) };
            }
        }
    }
}

/// Query `nvidia-smi` for device `dev`'s compute capability (e.g. `8.9`). This
/// is the dependency-light capability-detect path (no CUDA headers needed) and
/// the only one available without the `nn-tf32` device-props shim.
fn nvidia_smi_compute_cap(dev: i32) -> Option<(i32, i32)> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=compute_cap",
            "--format=csv,noheader",
            "-i",
            &dev.to_string(),
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    let line = s.lines().next()?.trim();
    let (maj, min) = line.split_once('.')?;
    Some((maj.trim().parse().ok()?, min.trim().parse().ok()?))
}

/// Whether this box is a GB10 (Spark): Linux/aarch64 with CUDA compute capability
/// 12.1 (sm_121). Used by [`crate::parallel::select_evaluator`] to default to the
/// sm_121 custom engine. Cheap-fails on every non-GB10 platform (wrong arch / no
/// CUDA / different cap), so the default stays the torch oracle everywhere else.
pub fn is_gb10() -> bool {
    if !cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        return false;
    }
    matches!(detect_compute_cap(0), Some((12, 1)))
}

/// Detect device `dev`'s compute capability: authoritative shim first (under
/// `nn-tf32`), then `nvidia-smi`.
fn detect_compute_cap(dev: i32) -> Option<(i32, i32)> {
    #[cfg(feature = "nn-tf32")]
    {
        if let Some(mm) = ffi::device_sm(dev) {
            return Some(mm);
        }
    }
    nvidia_smi_compute_cap(dev)
}

/// Whether `nn-tf32` (and thus the channels_last shim) is compiled in.
const HAS_SHIM: bool = cfg!(feature = "nn-tf32");

/// Whether the PIPE pipeline (`nn-cudagraph`: CUDA graph + stream double-buffer)
/// is compiled in. When false, `cuda_graph` / `double_buffer` config is inert and
/// the eager tch path always runs.
const HAS_PIPE: bool = cfg!(feature = "nn-cudagraph");

/// Capability-detect the base config for `device` from compute cap `cap`. Env
/// overrides are layered on AFTER this by the caller. NHWC is requested only
/// where it wins (Ada/Hopper/Ampere) and only when the shim exists.
fn base_config(device: Device, cap: Option<(i32, i32)>) -> DeviceConfig {
    if !device.is_cuda() {
        return DeviceConfig::cpu();
    }
    let mut cfg = match cap {
        // Ada (sm_89, the 4070 Ti) — and Ampere/Hopper, which also win on
        // fp16 + NHWC at these tiny spatial sizes. NOTE: only sm_89 is
        // EMPIRICALLY validated; the rest of sm_8x/9x (A100/H100/RTX 30xx) is
        // selected by reasoning, so this DEFAULTS fp16 numerics there. The
        // startup config log (auto_config) makes the chosen dtype visible, and
        // QUORIDOR_FP16=0 / QUORIDOR_AUTOTUNE=1 can override per-box.
        Some((8, _)) | Some((9, _)) => DeviceConfig {
            fp16: true,
            channels_last: true,
            cuda_graph: false,
            double_buffer: false,
            b_max: 1024,
            planes: PLANES,
        },
        // Blackwell (sm_120 / sm_121, GB10): fp16 regresses ~4x and NHWC ~35%
        // here — HOLD fp32 eager, smaller sweet-spot batch. NEVER force
        // fp16/NHWC on this arch.
        Some((12, _)) => DeviceConfig {
            fp16: false,
            channels_last: false,
            cuda_graph: false,
            double_buffer: false,
            b_max: 256,
            planes: PLANES,
        },
        // Unknown CUDA arch (or detection failed): conservative fp32 eager. The
        // caller runs the startup auto-tune to find the real optimum.
        _ => {
            eprintln!(
                "quoridor: unknown/undetected CUDA arch ({cap:?}); defaulting fp32 eager \
                 (run auto-tune via QUORIDOR_AUTOTUNE=1 to optimize)"
            );
            DeviceConfig {
                fp16: false,
                channels_last: false,
                cuda_graph: false,
                double_buffer: false,
                b_max: DEFAULT_B_MAX,
                planes: PLANES,
            }
        }
    };
    // channels_last is impossible without the NHWC shim — never request it.
    if !HAS_SHIM {
        cfg.channels_last = false;
    }
    cfg
}

/// Layer the `QUORIDOR_*` env overrides onto `cfg` (highest precedence).
fn apply_env_overrides(cfg: &mut DeviceConfig) {
    if let Some(b) = parse_bool_env("QUORIDOR_FP16") {
        cfg.fp16 = b;
    }
    if let Some(b) = parse_bool_env("QUORIDOR_CHANNELS_LAST") {
        cfg.channels_last = b;
    }
    if let Some(b) = parse_bool_env("QUORIDOR_CUDA_GRAPH") {
        cfg.cuda_graph = b;
    }
    if let Some(b) = parse_bool_env("QUORIDOR_DOUBLE_BUFFER") {
        cfg.double_buffer = b;
    }
    if let Ok(s) = std::env::var("QUORIDOR_BMAX") {
        if let Ok(v) = s.parse::<usize>() {
            if v >= 1 {
                cfg.b_max = v;
            }
        }
    }
    // Hard floor: channels_last cannot run without the shim, whatever the env.
    if !HAS_SHIM {
        cfg.channels_last = false;
    }
    // The PIPE levers are inert without the `nn-cudagraph` pipeline compiled in —
    // force them off so the config honestly reflects what will actually run.
    if !HAS_PIPE {
        cfg.cuda_graph = false;
        cfg.double_buffer = false;
    }
    // NOTE: `QUORIDOR_PLANES` is deliberately NOT layered here. It is a DEFAULT
    // (applied only in the constructors that opt in: `new` / `with_config*`),
    // never an override — an anchor built with explicit planes=16 must not be
    // silently re-shaped to 20 by a process-global env var.
}

impl TchEvaluator {
    /// Load a traced `QuoridorNet` from `path` (e.g. `python/artifacts/model.pt`)
    /// onto CUDA if available (else CPU), choosing the forward-path
    /// [`DeviceConfig`] by env override > capability-detect > auto-tune. This is
    /// the production constructor; tests/benches wanting determinism use
    /// [`Self::with_config`] / [`Self::with_device_config`].
    pub fn new(path: &str) -> Result<Self, tch::TchError> {
        let device = select_device();
        let cfg = Self::auto_config(path, device)?;
        Self::with_device_config(path, device, cfg)
    }

    /// Resolve the production [`DeviceConfig`] for `new`: capability-detect, then
    /// env overrides, then (on unknown arch or `QUORIDOR_AUTOTUNE=1`) a one-time
    /// startup auto-tune whose winner is itself still overridable by env.
    fn auto_config(path: &str, device: Device) -> Result<DeviceConfig, tch::TchError> {
        // `new` is a main-net constructor: the plane count defaults from
        // `QUORIDOR_PLANES` (16 when unset). Explicit-planes call sites use
        // `with_config_capacity_planes` / `with_device_config` instead.
        let planes = planes_from_env();
        if !device.is_cuda() {
            let mut cfg = DeviceConfig::cpu();
            cfg.planes = planes;
            return Ok(cfg);
        }
        let cap = detect_compute_cap(0);
        let mut cfg = base_config(device, cap);
        cfg.planes = planes;
        apply_env_overrides(&mut cfg);

        let unknown = cap.map_or(true, |(maj, _)| !matches!(maj, 8 | 9 | 12));
        let force = parse_bool_env("QUORIDOR_AUTOTUNE").unwrap_or(false);
        if unknown || force {
            eprintln!("quoridor: startup auto-tune (arch {cap:?}) — timing forward configs");
            cfg = Self::autotune(path, device, cfg.b_max, cfg.planes)?;
            // Env overrides remain highest precedence even after auto-tune.
            apply_env_overrides(&mut cfg);
        }
        // One-time startup log of the resolved forward config so operators notice
        // the auto-selected dtype/layout (e.g. the fp16-by-default flip on
        // sm_8x/9x) rather than discovering it via shifted move/value numerics.
        eprintln!(
            "quoridor: forward config (arch {cap:?}) fp16={} channels_last={} \
             cuda_graph={} double_buffer={} b_max={} planes={}",
            cfg.fp16, cfg.channels_last, cfg.cuda_graph, cfg.double_buffer, cfg.b_max, cfg.planes
        );
        Ok(cfg)
    }

    /// One-time startup auto-tune: build each candidate `{fp32-eager, fp16-eager,
    /// fp16-NHWC, fp32-NHWC}` at `b_max`, time a warmed forward, keep the fastest.
    /// The safety net for a future GPU — no code change needed. NHWC candidates
    /// are skipped when the shim is absent.
    fn autotune(
        path: &str,
        device: Device,
        b_max: usize,
        planes: usize,
    ) -> Result<DeviceConfig, tch::TchError> {
        let mut candidates = vec![(false, false), (true, false)];
        if HAS_SHIM {
            candidates.push((true, true));
            candidates.push((false, true));
        }
        let mut best: Option<DeviceConfig> = None;
        let mut best_pps = 0.0f64;
        for (fp16, channels_last) in candidates {
            let cfg = DeviceConfig {
                fp16,
                channels_last,
                cuda_graph: false,
                double_buffer: false,
                b_max,
                planes,
            };
            let ev = Self::with_device_config(path, device, cfg)?;
            let pps = ev.bench_forward(b_max);
            eprintln!(
                "  auto-tune: fp16={fp16} channels_last={channels_last} -> {pps:.0} pos/s"
            );
            if pps > best_pps {
                best_pps = pps;
                best = Some(cfg);
            }
        }
        let winner = best.unwrap_or_else(|| {
            let mut c = DeviceConfig::cpu();
            c.b_max = b_max;
            c.planes = planes;
            c
        });
        eprintln!("quoridor: auto-tune winner {winner:?} ({best_pps:.0} pos/s)");
        Ok(winner)
    }

    /// Load with an EXPLICIT device + fp16 flag (capability-detected NHWC, env
    /// `QUORIDOR_CHANNELS_LAST` A/B still honored), bypassing the
    /// `QUORIDOR_FP16`/auto-tune selection. Preferred in tests/benches that pin a
    /// dtype so concurrent constructions never race on the process-global env.
    /// `half` is forced off on non-CUDA devices. Buffers sized for [`DEFAULT_B_MAX`].
    pub fn with_config(path: &str, device: Device, half: bool) -> Result<Self, tch::TchError> {
        Self::with_config_capacity(path, device, half, DEFAULT_B_MAX)
    }

    /// As [`Self::with_config`] but with an explicit `b_max` (the largest batch
    /// the reused pinned host / device buffers are sized for). The cross-game
    /// batching server picks this to match its drain cap. The plane count
    /// defaults from `QUORIDOR_PLANES` (16 when unset) — main-net call sites;
    /// anchors/opponent nets use [`Self::with_config_capacity_planes`].
    pub fn with_config_capacity(
        path: &str,
        device: Device,
        half: bool,
        b_max: usize,
    ) -> Result<Self, tch::TchError> {
        Self::with_config_capacity_planes(path, device, half, b_max, planes_from_env())
    }

    /// As [`Self::with_config_capacity`] but with an EXPLICIT input plane count
    /// (16 = classic encoding, 20 = v20 wall-saliency), ignoring
    /// `QUORIDOR_PLANES`. Planes is PER-INSTANCE: use this for anchor/opponent
    /// nets so one process can serve mixed-plane nets (e.g. a 20p champion vs a
    /// frozen 16p anchor). `planes` must be 16 or 20 (validated in
    /// [`Self::with_device_config`]).
    pub fn with_config_capacity_planes(
        path: &str,
        device: Device,
        half: bool,
        b_max: usize,
        planes: usize,
    ) -> Result<Self, tch::TchError> {
        let cap = if device.is_cuda() {
            detect_compute_cap(0)
        } else {
            None
        };
        let mut cfg = base_config(device, cap);
        // fp16 is EXPLICIT here (tests/benches drive it); keep the
        // capability-detected channels_last but honor an explicit env A/B.
        cfg.fp16 = half && device.is_cuda();
        cfg.b_max = b_max;
        cfg.planes = planes;
        if let Some(b) = parse_bool_env("QUORIDOR_CHANNELS_LAST") {
            cfg.channels_last = b;
        }
        if !device.is_cuda() || !HAS_SHIM {
            cfg.channels_last = false;
        }
        // PIPE levers are opt-in here too (benches/tests A/B them by env). They are
        // re-forced off in `with_device_config` when the device/feature can't run
        // them, so this only requests — never forces — the pipeline.
        if let Some(b) = parse_bool_env("QUORIDOR_CUDA_GRAPH") {
            cfg.cuda_graph = b;
        }
        if let Some(b) = parse_bool_env("QUORIDOR_DOUBLE_BUFFER") {
            cfg.double_buffer = b;
        }
        Self::with_device_config(path, device, cfg)
    }

    /// Load with a FULLY explicit [`DeviceConfig`] — no env, no capability-detect,
    /// no auto-tune. The precise-control constructor (used by the
    /// channels_last==contiguous gate and the auto-tune candidates). `fp16` /
    /// `channels_last` are still forced off where the device / build cannot
    /// support them.
    pub fn with_device_config(
        path: &str,
        device: Device,
        mut cfg: DeviceConfig,
    ) -> Result<Self, tch::TchError> {
        assert!(cfg.b_max >= 1, "b_max must be >= 1");
        assert!(
            cfg.planes == PLANES || cfg.planes == PLANES20,
            "planes must be 16 (classic encoding) or 20 (v20 wall-saliency), got {}",
            cfg.planes
        );
        cfg.fp16 = cfg.fp16 && device.is_cuda();
        if !device.is_cuda() || !HAS_SHIM {
            cfg.channels_last = false;
        }
        // PIPE levers require both a CUDA device and the `nn-cudagraph` pipeline.
        if !device.is_cuda() || !HAS_PIPE {
            cfg.cuda_graph = false;
            cfg.double_buffer = false;
        }

        if device.is_cuda() {
            // Spark/sm_121 safety net: the bundled nvrtc (CUDA 12.8) rejects
            // sm_121, so the tensorexpr fuser must be disabled BEFORE the first
            // CUDA op or warmup() panics with "nvrtc: invalid value for
            // --gpu-architecture". Harmless on Ada. Only set if unset; funnel
            // through a `Once` so concurrent constructions cannot race the C
            // runtime's `getenv`.
            static TENSOREXPR_OFF: std::sync::Once = std::sync::Once::new();
            TENSOREXPR_OFF.call_once(|| {
                if std::env::var_os("PYTORCH_TENSOREXPR").is_none() {
                    std::env::set_var("PYTORCH_TENSOREXPR", "0");
                }
            });
            // (a) cuDNN autotune — set ONCE, globally, before the first forward.
            tch::Cuda::cudnn_set_benchmark(true);
            tch::Cuda::set_user_enabled_cudnn(true);
            // (b) TF32 for the fp32-CUDA path only (no-op once we go half).
            #[cfg(feature = "nn-tf32")]
            unsafe {
                ffi::quoridor_enable_tf32(true);
            }
        }

        let mut module = CModule::load_on_device(path, device)?;
        module.set_eval(); // BN/dropout -> inference

        if cfg.fp16 {
            // params + buffers -> fp16 (non_blocking is fine; warmup syncs).
            module.to(device, Kind::Half, true);
        }
        // L1: relay conv weights to channels_last so cuDNN picks NHWC kernels
        // (input NHWC alone only makes cuDNN transpose back to NCHW). Done AFTER
        // the fp16 cast so the half weights are the ones relaid out.
        #[cfg(feature = "nn-tf32")]
        if cfg.channels_last {
            ffi::module_to_channels_last(&module);
        }

        // Reused buffers (kept f32 regardless of fp16; the input is cast to Half
        // per-call AFTER the H2D copy). Host buffers are pinned on CUDA so the
        // H2D DMA is faster / can be issued non-blocking. Sized for THIS
        // instance's plane count (16 or 20).
        let shape = [cfg.b_max as i64, cfg.planes as i64, 9, 9];
        let mshape = [cfg.b_max as i64, ACTION_COUNT as i64];
        let host_cpu = Tensor::zeros(shape, (Kind::Float, Device::Cpu));
        let mask_cpu = Tensor::zeros(mshape, (Kind::Bool, Device::Cpu));
        let (host_buf, dev_buf, mask_host, mask_dev) = if device.is_cuda() {
            (
                host_cpu.pin_memory(device),
                Some(Tensor::zeros(shape, (Kind::Float, device))),
                mask_cpu.pin_memory(device),
                Some(Tensor::zeros(mshape, (Kind::Bool, device))),
            )
        } else {
            (host_cpu, None, mask_cpu, None)
        };

        // PIPE phase (`nn-cudagraph`): build the CUDA-graph + stream pipeline when
        // requested by config AND the device is CUDA. Best-effort — a null handle
        // (load/capture failure) silently leaves the eager tch path active.
        #[cfg(feature = "nn-cudagraph")]
        let pipe = Self::try_build_pipe(path, device, &cfg);

        let ev = Self {
            module,
            device,
            cfg,
            scratch: Mutex::new(Scratch {
                host_buf,
                dev_buf,
                mask_host,
                mask_dev,
                probs_host: Vec::new(),
                vals_host: Vec::new(),
                legal_scratch: [false; ACTION_COUNT],
                #[cfg(feature = "nn-cudagraph")]
                pipe,
            }),
        };
        ev.warmup(); // pin cuDNN autotune (per shape/dtype/layout) off the hot path
        Ok(ev)
    }

    /// Best-effort PIPE pipeline construction (`nn-cudagraph`). Returns `None` (use
    /// the eager path) unless the device is CUDA, a PIPE lever is enabled in `cfg`,
    /// and the C++ pipe both loads its own module and (for the graph) captures. Any
    /// failure logs once and falls back — never panics.
    #[cfg(feature = "nn-cudagraph")]
    fn try_build_pipe(
        path: &str,
        device: Device,
        cfg: &DeviceConfig,
    ) -> Option<pipe_ffi::PipeHandle> {
        let want = cfg.cuda_graph || cfg.double_buffer;
        let dev_idx = match device {
            Device::Cuda(i) => i as std::os::raw::c_int,
            _ => return None,
        };
        if !want {
            return None;
        }
        let cpath = std::ffi::CString::new(path).ok()?;
        let h = unsafe {
            pipe_ffi::quoridor_pipe_create(
                cpath.as_ptr(),
                dev_idx,
                cfg.b_max as std::os::raw::c_int,
                cfg.fp16 as std::os::raw::c_int,
                cfg.channels_last as std::os::raw::c_int,
                cfg.double_buffer as std::os::raw::c_int,
                cfg.cuda_graph as std::os::raw::c_int,
                cfg.planes as std::os::raw::c_int, // per-instance plane count (16|20)
                crate::action::ACTION_COUNT as std::os::raw::c_int,
            )
        };
        if h.is_null() {
            eprintln!(
                "quoridor: CUDA pipe (graph={} double_buffer={}) unavailable — \
                 using eager forward path",
                cfg.cuda_graph, cfg.double_buffer
            );
            return None;
        }
        let handle = pipe_ffi::PipeHandle(h);
        if cfg.cuda_graph && !handle.graph_ready() {
            eprintln!(
                "quoridor: CUDA graph capture failed — pipe running EAGER \
                 (stream double_buffer={})",
                cfg.double_buffer
            );
        } else {
            eprintln!(
                "quoridor: CUDA pipe active (graph={} double_buffer={})",
                handle.graph_ready(),
                cfg.double_buffer
            );
        }
        Some(handle)
    }

    /// Whether the PIPE pipeline is active and (if requested) its CUDA graph was
    /// captured. False on the eager path / without `nn-cudagraph`.
    pub fn graph_active(&self) -> bool {
        #[cfg(feature = "nn-cudagraph")]
        {
            let g = self.scratch.lock().expect("scratch poisoned");
            return g.pipe.as_ref().is_some_and(|p| p.graph_ready());
        }
        #[allow(unreachable_code)]
        false
    }

    /// The max batch the reused buffers are sized for.
    pub fn b_max(&self) -> usize {
        self.cfg.b_max
    }

    /// Whether forwards run in fp16 (CUDA tensor-core path).
    pub fn is_half(&self) -> bool {
        self.cfg.fp16
    }

    /// Whether the forward feeds channels_last (NHWC) input.
    pub fn is_channels_last(&self) -> bool {
        self.cfg.channels_last
    }

    /// The input plane count this instance encodes/forwards (16 or 20).
    pub fn planes(&self) -> usize {
        self.cfg.planes
    }

    /// The resolved forward-path configuration.
    pub fn config(&self) -> DeviceConfig {
        self.cfg
    }

    /// The device the module is loaded on.
    pub fn device(&self) -> Device {
        self.device
    }

    /// 2–3 forwards at each pinned batch size (<= b_max) so cuDNN benchmark
    /// autotunes once for the configured (shape, dtype, memory_format) — NHWC and
    /// fp16 are NOT covered by an NCHW/fp32 warmup, so this MUST run the live
    /// config. Any PTX-JIT is paid here, not on the first real eval.
    fn warmup(&self) {
        if !self.device.is_cuda() {
            return;
        }
        let dummy = GameState::start();
        let mut sizes = vec![1usize, 8, 64, 256, 1024, self.cfg.b_max];
        sizes.retain(|&k| k >= 1 && k <= self.cfg.b_max);
        sizes.sort_unstable();
        sizes.dedup();
        for &k in &sizes {
            let batch: Vec<GameState> = std::iter::repeat(dummy).take(k).collect();
            let _ = self.evaluate_batch(&batch);
        }
        tch::Cuda::synchronize(0);
    }

    /// Time a warmed forward at batch `n` (pos/s) — the auto-tune microbench.
    fn bench_forward(&self, n: usize) -> f64 {
        let batch: Vec<GameState> = std::iter::repeat(GameState::start()).take(n).collect();
        let mut out = Vec::new();
        self.evaluate_batch_pinned(&batch, &mut out);
        if self.device.is_cuda() {
            tch::Cuda::synchronize(0);
        }
        let reps = 30u32;
        let st = std::time::Instant::now();
        for _ in 0..reps {
            self.evaluate_batch_pinned(&batch, &mut out);
        }
        if self.device.is_cuda() {
            tch::Cuda::synchronize(0);
        }
        let el = st.elapsed().as_secs_f64();
        (reps as f64 * n as f64) / el
    }

    /// Relay to channels_last when configured (L1). No-op without the shim.
    #[cfg(feature = "nn-tf32")]
    fn maybe_channels_last(&self, x: Tensor) -> Tensor {
        if self.cfg.channels_last {
            ffi::to_channels_last(x)
        } else {
            x
        }
    }
    #[cfg(not(feature = "nn-tf32"))]
    fn maybe_channels_last(&self, x: Tensor) -> Tensor {
        x // cfg.channels_last is forced false without the shim
    }

    /// Encode N states -> one (N,7,9,9) forward -> per-state (legal priors, value).
    /// Allocates only the returned `Vec`; the encode/H2D/mask/readback all reuse
    /// the shared scratch.
    pub fn evaluate_batch(&self, states: &[GameState]) -> Vec<EvalResult> {
        let mut out = Vec::with_capacity(states.len());
        self.eval_into(states, &mut out);
        out
    }

    /// Server-owned, buffer-reusing batched forward. Identical numerics to
    /// [`Self::evaluate_batch`] (they share [`Self::eval_into`]); this entry just
    /// fills the caller's `out` in input order so the [`crate::parallel`] server
    /// can recycle one `Vec`. `states.len()` must be `<= b_max`.
    pub fn evaluate_batch_pinned(&self, states: &[GameState], out: &mut Vec<EvalResult>) {
        self.eval_into(states, out);
    }

    /// The single forward-path implementation (L1–L4). Encodes straight into the
    /// pinned host buffer + builds the illegal mask, runs ONE forward (NHWC/fp16
    /// per config), softmaxes over legal actions ON DEVICE, and copies back only
    /// the (N,140) probs and (N,) value. `out` is cleared then refilled in input
    /// order.
    fn eval_into(&self, states: &[GameState], out: &mut Vec<EvalResult>) {
        out.clear();
        let n = states.len();
        if n == 0 {
            return;
        }
        assert!(n <= self.cfg.b_max, "batch {n} exceeds b_max {}", self.cfg.b_max);

        let mut guard = self.scratch.lock().expect("scratch poisoned");
        let sc = &mut *guard;

        // ---- encode states + build the (true == illegal) mask into pinned host
        //      buffers (raw pointers; the Tensor storages outlive this scope). --
        // Plane dispatch is resolved ONCE per call from the per-instance config
        // (not per state): the row stride and the encode fn follow cfg.planes,
        // so the 16p path stays byte-identical and 20p rows get the 4 extra
        // wall-saliency planes.
        let tensor_len = self.cfg.planes * PLANE_SIZE;
        let encode_fn: fn(&GameState, &mut [f32]) = match self.cfg.planes {
            PLANES20 => encode20_into,
            _ => encode_into, // 16 — validated at construction
        };
        let host_ptr = sc.host_buf.data_ptr() as *mut f32;
        let mask_ptr = sc.mask_host.data_ptr() as *mut u8;
        let stage_t0 = encode_stats::maybe_now();
        for (k, s) in states.iter().enumerate() {
            let hrow =
                unsafe { std::slice::from_raw_parts_mut(host_ptr.add(k * tensor_len), tensor_len) };
            encode_fn(s, hrow);
            legal_mask_into(s, &mut sc.legal_scratch);
            let mrow = unsafe {
                std::slice::from_raw_parts_mut(mask_ptr.add(k * ACTION_COUNT), ACTION_COUNT)
            };
            let mut any_legal = false;
            for i in 0..ACTION_COUNT {
                let legal = sc.legal_scratch[i];
                mrow[i] = u8::from(!legal); // 1 == illegal
                any_legal |= legal;
            }
            // Guard an all-illegal row: a full -inf row would softmax to NaN.
            // Non-terminal always has >= 1 legal move; terminals never reach the
            // net. Always-on (matches inference.py's unconditional ValueError).
            assert!(
                any_legal,
                "no legal actions: a terminal state must never reach the net"
            );
        }

        encode_stats::record_stage(stage_t0, n);

        // Output scratch sized up front (the PIPE path writes straight into it).
        sc.probs_host.resize(n * ACTION_COUNT, 0.0);
        sc.vals_host.resize(n, 0.0);

        // ---- PIPE phase (`nn-cudagraph`): route the forward + masked-softmax +
        //      D2H through the CUDA-graph / stream pipeline when active. On ANY
        //      failure (run returns 0) fall through to the eager tch path below so
        //      a single bad call never aborts self-play. ----
        #[allow(unused_mut)]
        let mut filled = false;
        #[cfg(feature = "nn-cudagraph")]
        {
            let pipe_ptr = sc.pipe.as_ref().map(|p| p.0);
            if let Some(ptr) = pipe_ptr {
                let in_ptr = sc.host_buf.data_ptr() as *const f32;
                let mask_ro = sc.mask_host.data_ptr() as *const u8;
                let ok = unsafe {
                    pipe_ffi::quoridor_pipe_run(
                        ptr,
                        in_ptr,
                        mask_ro,
                        n as std::os::raw::c_int,
                        sc.probs_host.as_mut_ptr(),
                        sc.vals_host.as_mut_ptr(),
                    )
                };
                filled = ok == 1;
            }
        }

        // ---- build the forward input (L1 NHWC / fp16) and the device mask. ----
        if !filled {
        let hv = sc.host_buf.narrow(0, 0, n as i64);
        let x = match &sc.dev_buf {
            Some(dev) => {
                // Async H2D from pinned host into the reused device buffer.
                let mut dv = dev.narrow(0, 0, n as i64);
                dv.copy_(&hv);
                let dv = if self.cfg.fp16 { dv.to_kind(Kind::Half) } else { dv };
                self.maybe_channels_last(dv)
            }
            None => hv.shallow_clone(), // CPU: the host view IS the input (NCHW)
        };
        let mask = match &sc.mask_dev {
            Some(md) => {
                let mut mdv = md.narrow(0, 0, n as i64);
                mdv.copy_(&sc.mask_host.narrow(0, 0, n as i64));
                mdv
            }
            None => sc.mask_host.narrow(0, 0, n as i64),
        };

        // ---- ONE forward. Traced QuoridorNet -> (policy_logits (N,140), value).
        let (logits, value) = tch::no_grad(|| {
            let outv = self
                .module
                .forward_is(&[IValue::Tensor(x)])
                .expect("forward_is");
            match outv {
                IValue::Tuple(mut t) => {
                    // v2 nets return (logits, value, aux); aux is a pure
                    // TRAINING signal — inference drops it.
                    if t.len() == 3 {
                        t.pop();
                    }
                    let v = match t.pop().expect("value") {
                        IValue::Tensor(v) => v,
                        _ => panic!("expected a value tensor"),
                    };
                    let l = match t.pop().expect("logits") {
                        IValue::Tensor(l) => l,
                        _ => panic!("expected a logits tensor"),
                    };
                    (l, v)
                }
                _ => panic!("traced module must return a (logits, value[, aux]) tuple"),
            }
        });

        // ---- L2: masked-softmax over legal actions ON DEVICE. Illegal logits
        //      -> -inf; softmax upcasts the reduction to f32 (handles fp16
        //      input), so illegal entries come back exactly 0 and the legal
        //      entries match the CPU stable-softmax math. ----
        let probs = logits
            .reshape([n as i64, ACTION_COUNT as i64])
            .masked_fill(&mask, f64::NEG_INFINITY)
            .softmax(1, Some(Kind::Float))
            .to_device(Device::Cpu)
            .contiguous();
        let values = value
            .reshape([n as i64])
            .to_kind(Kind::Float)
            .to_device(Device::Cpu)
            .contiguous();

        // ---- readback (one D2H each, already done above) + host collect. ----
        probs.copy_data(&mut sc.probs_host, n * ACTION_COUNT);
        values.copy_data(&mut sc.vals_host, n);
        } // end eager tch path (!filled)

        // Re-read the host mask we built above to recover the legal set per row
        // (collecting all legal entries, incl. any that softmaxed to ~0, so the
        // prior length matches the CPU reference exactly).
        let mask_ro = sc.mask_host.data_ptr() as *const u8;
        for k in 0..n {
            let prow = &sc.probs_host[k * ACTION_COUNT..(k + 1) * ACTION_COUNT];
            let mut priors: Vec<(usize, f32)> = Vec::new();
            for i in 0..ACTION_COUNT {
                let illegal = unsafe { *mask_ro.add(k * ACTION_COUNT + i) } != 0;
                if !illegal {
                    priors.push((i, prow[i]));
                }
            }
            let val = sc.vals_host[k].clamp(-1.0, 1.0);
            out.push((priors, val));
        }
        encode_stats::record_total(stage_t0, n);
    }
}

/// Env-gated (`QUORIDOR_ENCODE_STATS=1`) CPU-share probe for the eval path:
/// accumulates the wall time of the encode+mask staging loop vs the whole
/// `eval_into` call and prints the split every ~30s. Zero cost when the env is
/// unset (a single relaxed load + None). Diagnostic only — drives the
/// incremental-encoding work; not a production counter.
mod encode_stats {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::Instant;

    static ENABLED: AtomicBool = AtomicBool::new(false);
    static INIT: std::sync::Once = std::sync::Once::new();
    static STAGE_NS: AtomicU64 = AtomicU64::new(0);
    static TOTAL_NS: AtomicU64 = AtomicU64::new(0);
    static STATES: AtomicU64 = AtomicU64::new(0);
    static LAST_PRINT: AtomicU64 = AtomicU64::new(0);

    fn enabled() -> bool {
        INIT.call_once(|| {
            ENABLED.store(
                std::env::var("QUORIDOR_ENCODE_STATS").ok().as_deref() == Some("1"),
                Ordering::Relaxed,
            );
        });
        ENABLED.load(Ordering::Relaxed)
    }

    pub fn maybe_now() -> Option<Instant> {
        if enabled() {
            Some(Instant::now())
        } else {
            None
        }
    }

    pub fn record_stage(t0: Option<Instant>, n: usize) {
        if let Some(t0) = t0 {
            STAGE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            STATES.fetch_add(n as u64, Ordering::Relaxed);
        }
    }

    pub fn record_total(t0: Option<Instant>, _n: usize) {
        let Some(t0) = t0 else { return };
        let total = TOTAL_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        // Print roughly every 30s of accumulated eval wall time.
        let bucket = total / 30_000_000_000;
        if bucket != LAST_PRINT.swap(bucket, Ordering::Relaxed) {
            let stage = STAGE_NS.load(Ordering::Relaxed) as f64;
            let tot = TOTAL_NS.load(Ordering::Relaxed) as f64;
            let states = STATES.load(Ordering::Relaxed).max(1);
            eprintln!(
                "[encode-stats] staging {:.1}% of eval wall ({:.1} us/state staged, {} states)",
                100.0 * stage / tot.max(1.0),
                stage / 1000.0 / states as f64,
                states
            );
        }
    }
}

/// Batched-evaluator seam for [`crate::mcts::run_mcts_batched`]. Shares the
/// single buffer-reusing [`TchEvaluator::eval_into`] path — no per-call alloc
/// beyond the returned `Vec`.
impl BatchEvaluator for TchEvaluator {
    fn evaluate_batch(&self, states: &[GameState]) -> Vec<EvalResult> {
        TchEvaluator::evaluate_batch(self, states)
    }
}

impl Evaluator for TchEvaluator {
    fn evaluate(&self, s: &GameState) -> EvalResult {
        // single-state delegates to the batch path (length-1 batch)
        let mut v = self.evaluate_batch(std::slice::from_ref(s));
        v.pop().unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcts::run_mcts;
    use crate::{index_to_move, legal_mask, GameState};
    use std::path::Path;

    const MODEL: &str = "python/artifacts/model.pt";
    /// 20-plane traced checkpoint (distill3 TF-hybrid). Like MODEL, tests that
    /// need it SKIP when the file is absent (the repo-wide checkpoint-test norm).
    const MODEL20: &str = "runs/pretrain/distill3_tfhybrid20.pt";

    /// Is the checkpoint present? When it is absent this honors
    /// `QUORIDOR_REQUIRE_MODEL=1|true`: a missing model PANICS instead of
    /// silently skipping, so a green CI run that sets the flag GUARANTEES the
    /// model-gated gates (determinism, GPU==CPU, pinned==alloc, NHWC==NCHW)
    /// actually ran. Without the flag the tests skip as before on dev machines
    /// that have not exported the net.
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
        eprintln!("SKIP: {MODEL} not found — run python/export_torchscript.py first");
        false
    }

    fn load() -> Option<TchEvaluator> {
        if !model_present() {
            return None;
        }
        Some(TchEvaluator::new(MODEL).expect("load model.pt"))
    }

    #[test]
    fn evaluate_is_legal_distribution() {
        let Some(ev) = load() else { return };
        // Battery (not just start()): the softmax mask and the priors-recovery
        // loop read the SAME sc.mask_host buffer, so the GPU==CPU / NHWC / graph
        // gates cannot catch a wrong encode->mask mapping (both sides would be
        // identically wrong yet agree). This is the ONLY check that keys priors
        // against an INDEPENDENT legal_mask, so it must cover non-start positions.
        for s in deterministic_positions(6) {
            let (priors, value) = ev.evaluate(&s);
            let mask = legal_mask(&s);
            // Only legal keys, all positive.
            for &(i, p) in &priors {
                assert!(mask[i], "prior keyed an illegal action {i}");
                assert!(p > 0.0, "prior {i} not positive");
            }
            // Exactly the legal set.
            let n_legal = mask.iter().filter(|&&b| b).count();
            assert_eq!(priors.len(), n_legal);
            let sum: f32 = priors.iter().map(|&(_, p)| p).sum();
            assert!((sum - 1.0).abs() < 1e-5, "priors sum {sum} != 1");
            assert!((-1.0..=1.0).contains(&value), "value {value} out of range");
        }
    }

    /// Planes is a PER-INSTANCE property defaulting to 16: the config default,
    /// the env default (when `QUORIDOR_PLANES` is unset), and a loaded 16p
    /// evaluator must all report 16 — and the explicit-planes constructor must
    /// pin 16 regardless of env.
    #[test]
    fn planes_default_is_16() {
        assert_eq!(DeviceConfig::cpu().planes, 16);
        assert_eq!(base_config(Device::Cpu, None).planes, 16);
        if std::env::var_os("QUORIDOR_PLANES").is_none() {
            assert_eq!(planes_from_env(), 16);
        }
        if !model_present() {
            return;
        }
        let ev = TchEvaluator::with_config_capacity_planes(MODEL, Device::Cpu, false, 4, 16)
            .expect("load cpu 16p");
        assert_eq!(ev.planes(), 16);
        assert_eq!(ev.config().planes, 16);
    }

    /// A planes=20 evaluator over the v20 traced checkpoint must produce a
    /// legal-move distribution at the start position (policy sums to ~1 over
    /// exactly the legal set, value in [-1,1]) — the same invariants the 16p
    /// battery checks. Skips when the 20p checkpoint is absent (repo norm for
    /// checkpoint-gated tests; see `model_present`).
    #[test]
    fn planes20_evaluate_is_legal_distribution() {
        if !Path::new(MODEL20).exists() {
            eprintln!("SKIP: {MODEL20} not found — 20-plane checkpoint absent");
            return;
        }
        let ev = TchEvaluator::with_config_capacity_planes(MODEL20, Device::Cpu, false, 8, 20)
            .expect("load 20p checkpoint");
        assert_eq!(ev.planes(), 20);
        let s = GameState::start();
        let (priors, value) = ev.evaluate(&s);
        let mask = legal_mask(&s);
        for &(i, p) in &priors {
            assert!(mask[i], "prior keyed an illegal action {i}");
            assert!(p >= 0.0, "prior {i} negative");
        }
        let n_legal = mask.iter().filter(|&&b| b).count();
        assert_eq!(priors.len(), n_legal, "priors must cover exactly the legal set");
        let sum: f32 = priors.iter().map(|&(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-4, "priors sum {sum} != 1");
        assert!((-1.0..=1.0).contains(&value), "value {value} out of range");

        // Mixed-plane coexistence: a 16p net in the SAME process alongside the
        // 20p one (the champion+anchor serving scenario planes-awareness exists
        // for). Both must keep their own plane counts and evaluate cleanly.
        if model_present() {
            let ev16 = TchEvaluator::with_config_capacity_planes(MODEL, Device::Cpu, false, 8, 16)
                .expect("load cpu 16p");
            assert_eq!(ev16.planes(), 16);
            assert_eq!(ev.planes(), 20);
            let (p16, v16) = ev16.evaluate(&s);
            assert_eq!(p16.len(), n_legal);
            assert!((-1.0..=1.0).contains(&v16));
        }
    }

    #[test]
    fn run_mcts_with_tch_completes() {
        let Some(ev) = load() else { return };
        let s = GameState::start();
        let res = run_mcts(s, &ev, 64, 1.5);
        assert_eq!(res.visit_counts.iter().map(|&(_, n)| n).sum::<u32>(), 64);
        assert_eq!(res.root().visit_count, 64);
        let mask = legal_mask(&s);
        assert!(mask[res.best_action], "best_action not legal");
        assert!(index_to_move(&s, res.best_action).is_some());
    }

    /// A handful of deterministic, distinct positions for cross-checks.
    fn deterministic_positions(n: usize) -> Vec<GameState> {
        let mut states = Vec::new();
        let mut s = GameState::start();
        states.push(s);
        while states.len() < n {
            if s.is_terminal() {
                break;
            }
            let mut buf = crate::MoveBuf::new();
            crate::generate_all_moves(&s, &mut buf);
            // Rotate which legal move we take so positions diverge.
            let slice = buf.as_slice();
            let mv = slice[states.len() % slice.len()];
            s.make_move(mv);
            states.push(s);
        }
        states
    }

    /// Batch path and single path must agree exactly. Pinned to CPU, where fp32
    /// makes the 1e-5 bound justified (cross-batch fp16 cuDNN algos can differ).
    #[test]
    fn batch_matches_single() {
        if !model_present() {
            return;
        }
        let ev = TchEvaluator::with_config(MODEL, Device::Cpu, false).expect("load cpu");
        let states = deterministic_positions(5);
        let batched = ev.evaluate_batch(&states);
        for (st, (bp, bv)) in states.iter().zip(&batched) {
            let (sp, sv) = ev.evaluate(st);
            assert!((sv - bv).abs() < 1e-5, "value {sv} vs {bv}");
            assert_eq!(sp.len(), bp.len());
            for ((i, a), (j, b)) in sp.iter().zip(bp) {
                assert_eq!(i, j);
                assert!((a - b).abs() < 1e-5, "prior {i}: {a} vs {b}");
            }
        }
    }

    /// GPU forwards must match the CPU reference. Runs AUTOMATICALLY whenever a
    /// CUDA device is present (no env opt-in). With capability-detect, the CUDA
    /// evaluators here run the live forward path — on Ada that is **NHWC**, so
    /// this is also the channels_last-matches-CPU gate.
    ///
    /// NOTE: the `half=false` GPU evaluator is fp32 STORAGE but its conv/matmul
    /// run in TF32 (the shim sets Float32MatmulPrecision('high') on every CUDA
    /// evaluator), so this is a CUDA-TF32-vs-CPU-fp32 comparison, not true fp32.
    /// 1e-3 comfortably absorbs TF32's ~10-bit-mantissa drift at this net's logit
    /// magnitudes while still catching a real kernel/relayout bug; fp16 gets the
    /// looser 2e-2 tensor-core bound.
    #[test]
    fn gpu_matches_cpu() {
        if !model_present() {
            return;
        }
        if !tch::Cuda::is_available() {
            eprintln!("SKIP: CUDA not available");
            return;
        }
        let states = deterministic_positions(6);
        let cpu = TchEvaluator::with_config(MODEL, Device::Cpu, false).unwrap();
        let gpu32 = TchEvaluator::with_config(MODEL, Device::Cuda(0), false).unwrap();
        let gpu16 = TchEvaluator::with_config(MODEL, Device::Cuda(0), true).unwrap();
        assert!(!cpu.is_half() && !gpu32.is_half() && gpu16.is_half());

        let r_cpu = cpu.evaluate_batch(&states);
        let r32 = gpu32.evaluate_batch(&states);
        let r16 = gpu16.evaluate_batch(&states);

        let check = |c: &(Vec<(usize, f32)>, f32),
                     g: &(Vec<(usize, f32)>, f32),
                     tol: f32,
                     what: &str| {
            assert!((c.1 - g.1).abs() < tol, "{what}: value {} vs {}", c.1, g.1);
            assert_eq!(c.0.len(), g.0.len(), "{what}: prior length mismatch");
            for ((i, a), (j, b)) in c.0.iter().zip(&g.0) {
                assert_eq!(i, j, "{what}: prior index mismatch");
                assert!((a - b).abs() < tol, "{what}: prior {i}: {a} vs {b}");
            }
        };

        for ((c, g32), g16) in r_cpu.iter().zip(&r32).zip(&r16) {
            check(c, g32, 1e-3, "CUDA-TF32 vs CPU"); // tight (TF32, not true fp32)
            check(c, g16, 2e-2, "CUDA-fp16 vs CPU"); // loose
        }
    }

    /// channels_last (NHWC) must match the contiguous (NCHW) forward within the
    /// same dtype tolerance — same kernels/algo, just a relaid-out input. Only
    /// meaningful with the NHWC shim on a CUDA device; trivially passes (configs
    /// collapse to NCHW) otherwise.
    #[test]
    fn channels_last_eq_contiguous() {
        if !model_present() {
            return;
        }
        if !tch::Cuda::is_available() || !cfg!(feature = "nn-tf32") {
            eprintln!("SKIP: channels_last gate needs CUDA + nn-tf32");
            return;
        }
        let states = deterministic_positions(6);
        let nchw = |fp16: bool| DeviceConfig {
            fp16,
            channels_last: false,
            cuda_graph: false,
            double_buffer: false,
            b_max: DEFAULT_B_MAX,
            planes: PLANES,
        };
        let nhwc = |fp16: bool| DeviceConfig {
            fp16,
            channels_last: true,
            ..nchw(fp16)
        };
        let dev = Device::Cuda(0);

        // fp32: tight (same algo, exact relayout). fp16: tensor-core loose bound.
        for &(fp16, tol) in &[(false, 1e-3f32), (true, 2e-2f32)] {
            let a = TchEvaluator::with_device_config(MODEL, dev, nchw(fp16)).unwrap();
            let b = TchEvaluator::with_device_config(MODEL, dev, nhwc(fp16)).unwrap();
            assert!(!a.is_channels_last() && b.is_channels_last(), "config not applied");
            let ra = a.evaluate_batch(&states);
            let rb = b.evaluate_batch(&states);
            for ((ap, av), (bp, bv)) in ra.iter().zip(&rb) {
                assert!((av - bv).abs() < tol, "fp16={fp16}: value {av} vs {bv}");
                assert_eq!(ap.len(), bp.len(), "fp16={fp16}: prior length mismatch");
                for ((i, x), (j, y)) in ap.iter().zip(bp) {
                    assert_eq!(i, j);
                    assert!((x - y).abs() < tol, "fp16={fp16}: prior {i}: {x} vs {y}");
                }
            }
        }
    }

    /// PIPE gate (`nn-cudagraph`): the CUDA-graph + stream pipeline must match the
    /// eager tch forward within the dtype tolerance — graph replay runs the SAME
    /// kernels on the SAME (relaid-out) input, so only fp16 ULP noise differs. Also
    /// exercises the stream double-buffer path. Skipped without CUDA / the feature,
    /// or if capture failed (pipe falls back to eager, making the test trivially
    /// equal). fp16 gets the 2e-2 tensor-core bound; fp32 the tight 1e-3.
    #[cfg(feature = "nn-cudagraph")]
    #[test]
    fn graph_eq_eager() {
        if !model_present() {
            return;
        }
        if !tch::Cuda::is_available() {
            eprintln!("SKIP: graph gate needs CUDA");
            return;
        }
        let states = deterministic_positions(7);
        let dev = Device::Cuda(0);
        // Drive both dtypes where supported; Ada wins on fp16+NHWC, but the gate
        // must hold for any captured config.
        for &(fp16, tol) in &[(false, 1e-3f32), (true, 2e-2f32)] {
            let base = base_config(dev, detect_compute_cap(0));
            // Size b_max to the probe count so the graph (captured at b_max) is the
            // path actually replayed here, not the n<b_max eager fallback.
            let eager = DeviceConfig {
                fp16,
                cuda_graph: false,
                double_buffer: false,
                b_max: states.len(),
                ..base
            };
            let piped = DeviceConfig {
                fp16,
                cuda_graph: true,
                double_buffer: true,
                b_max: states.len(),
                ..base
            };
            let a = TchEvaluator::with_device_config(MODEL, dev, eager).unwrap();
            let b = TchEvaluator::with_device_config(MODEL, dev, piped).unwrap();
            let ra = a.evaluate_batch(&states);
            let rb = b.evaluate_batch(&states);
            // If the pipe could not be built/captured this is eager==eager — still
            // a valid (trivial) pass; we log whether the graph was actually active.
            // GUARD DURABILITY: `QUORIDOR_REQUIRE_GRAPH=1|true` makes a missing
            // capture PANIC (mirrors QUORIDOR_REQUIRE_MODEL), so a CI run that sets
            // it GUARANTEES the replay path was exercised — the gate cannot rot into
            // a trivial eager==eager pass when capture silently breaks.
            let active = b.graph_active();
            eprintln!("graph_eq_eager fp16={fp16}: graph_active={active}");
            if matches!(
                std::env::var("QUORIDOR_REQUIRE_GRAPH").ok().as_deref(),
                Some("1") | Some("true")
            ) {
                assert!(
                    active,
                    "QUORIDOR_REQUIRE_GRAPH set but CUDA-graph capture did not fire \
                     (fp16={fp16}) — the graph replay path was NOT exercised"
                );
            }
            for ((ap, av), (bp, bv)) in ra.iter().zip(&rb) {
                assert!((av - bv).abs() < tol, "fp16={fp16}: value {av} vs {bv}");
                assert_eq!(ap.len(), bp.len(), "fp16={fp16}: prior length mismatch");
                for ((i, x), (j, y)) in ap.iter().zip(bp) {
                    assert_eq!(i, j);
                    assert!((x - y).abs() < tol, "fp16={fp16}: prior {i}: {x} vs {y}");
                }
            }
        }
    }

    /// The reused-buffer `evaluate_batch_pinned` must match the allocating
    /// `evaluate_batch` exactly (they share `eval_into`). Pinned to CPU/fp32
    /// where the 1e-6 bound is justified, plus the CUDA pinned/dev-buffer path.
    #[test]
    fn pinned_eq_allocating() {
        if !model_present() {
            return;
        }
        let ev = TchEvaluator::with_config(MODEL, Device::Cpu, false).expect("load cpu");
        let states = deterministic_positions(5);
        let alloc = ev.evaluate_batch(&states);
        let mut pinned = Vec::new();
        ev.evaluate_batch_pinned(&states, &mut pinned);
        assert_eq!(alloc.len(), pinned.len());
        for ((ap, av), (pp, pv)) in alloc.iter().zip(&pinned) {
            assert!((av - pv).abs() < 1e-6, "value {av} vs {pv}");
            assert_eq!(ap.len(), pp.len());
            for ((i, a), (j, b)) in ap.iter().zip(pp) {
                assert_eq!(i, j);
                assert!((a - b).abs() < 1e-6, "prior {i}: {a} vs {b}");
            }
        }
        // Empty batch is a clean no-op.
        ev.evaluate_batch_pinned(&[], &mut pinned);
        assert!(pinned.is_empty());

        // Exercise the CUDA pinned/dev-buffer + mask H2D path when present.
        if tch::Cuda::is_available() {
            let gpu = TchEvaluator::with_config(MODEL, Device::Cuda(0), false).expect("cuda");
            let a = gpu.evaluate_batch(&states);
            let mut p = Vec::new();
            gpu.evaluate_batch_pinned(&states, &mut p);
            assert_eq!(a.len(), p.len());
            for ((ap, av), (pp, pv)) in a.iter().zip(&p) {
                assert!((av - pv).abs() < 1e-3, "gpu value {av} vs {pv}");
                assert_eq!(ap.len(), pp.len());
                for ((i, x), (j, y)) in ap.iter().zip(pp) {
                    assert_eq!(i, j);
                    assert!((x - y).abs() < 1e-3, "gpu prior {i}: {x} vs {y}");
                }
            }
        }
    }
}
