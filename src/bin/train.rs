//! `train` — Phase 4.3 train-step DRIVER (`--features nn`).
//!
//! A deliberately THIN driver around [`quoridor::train::Trainer`]: load the traced
//! `QuoridorNet` (`python/artifacts/model.pt`) as a trainable module, read self-play
//! samples from disk into a [`ReplayBuffer`], run `QUORIDOR_STEPS` minibatch train
//! steps logging the combined loss, then save BOTH checkpoint artifacts (the
//! TorchScript `.pt` inference/resume net and the `.ot` VarStore params). This is a
//! Phase-4.3 train-step driver — NOT the Phase-5.1 self-play→train→eval orchestration
//! loop (no eval/gating, no outer loop, no central config). It needs the libtorch
//! DLLs on PATH at runtime.
//!
//! If the data dir is absent/empty the driver falls back to overfitting a small
//! synthetic one-hot batch so the bin still runs end-to-end.
//!
//! Env knobs:
//!   QUORIDOR_MODEL   (default python/artifacts/model.pt)         module to fine-tune
//!   QUORIDOR_DATA    (default data/selfplay)                     sample dir
//!   QUORIDOR_PREFIX  (default selfplay)                          sample file prefix
//!   QUORIDOR_STEPS   (default 200)                               train steps
//!   QUORIDOR_BATCH   (default 256)                               minibatch size
//!   QUORIDOR_MIRROR  (default 0.5)                               left-right mirror prob
//!   QUORIDOR_LR      (default 1e-3)                              base learning rate
//!   QUORIDOR_WD      (default 1e-4)                              weight decay
//!   QUORIDOR_SEED    (default 0x5EED5EED)                        rng seed
//!   QUORIDOR_CKPT    (default python/artifacts/model_trained.pt) output .pt (+ .ot)
//!   QUORIDOR_DEVICE  (cpu|cuda; see quoridor::nn::select_device)
//!
//! SAFETY: the default `QUORIDOR_CKPT` is `model_trained.pt`, NOT the canonical
//! `model.pt` every `nn.rs` gate loads — and a synthetic-fallback run REFUSES to
//! overwrite `model.pt` even if pointed at it, so a casual `cargo run --bin train`
//! never clobbers the canonical net.
//!
//! Run:
//! ```text
//! $env:LIBTORCH_USE_PYTORCH="1"
//! $env:PATH="C:\Users\Liam\AppData\Local\Programs\Python\Python312\Lib\site-packages\torch\lib;$env:PATH"
//! cargo run --features nn --bin train
//! ```

use std::env;
use std::path::{Path, PathBuf};

use quoridor::nn::select_device;
use quoridor::train::{TrainConfig, Trainer};
use quoridor::{
    join_bridge, legal_mask, make_sink, planes_from_env, random_state, read_samples,
    spawn_bridge_if_enabled, EventBuilder, GameState, ReplayBuffer, Rng, Sample, ACTION_COUNT,
};

/// The canonical inference net every `nn.rs` gate loads — never overwritten by a
/// synthetic-fallback run.
const CANONICAL_MODEL: &str = "python/artifacts/model.pt";

fn env_u64(key: &str, default: u64) -> u64 {
    env::var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn env_f64(key: &str, default: f64) -> f64 {
    env::var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn env_str(key: &str, default: &str) -> String {
    env::var(key).unwrap_or_else(|_| default.to_string())
}

/// Build a tiny synthetic overfit buffer: a handful of real positions with EXACT
/// one-hot policy targets and strictly-interior value targets, so the driver still
/// demonstrates a loss → ~0 overfit when no self-play data exists. Encodes at the
/// run's plane count (QUORIDOR_PLANES) so the fallback matches the loaded net.
fn synthetic_buffer(seed: u64, n: usize, planes: usize) -> ReplayBuffer {
    let mut rng = Rng::new(seed);
    let mut buf = ReplayBuffer::new(n.max(1));
    for _ in 0..n {
        // First non-terminal state from a short random rollout.
        let plies = rng.below(30);
        let mut s = random_state(&mut rng, plies);
        for _ in 0..8 {
            if !s.is_terminal() {
                break;
            }
            let p = rng.below(30);
            s = random_state(&mut rng, p);
        }
        if s.is_terminal() {
            // A non-terminal state always has >= 1 legal action; fall back to the
            // start position so the one-hot pick below cannot index an empty set.
            s = GameState::start();
        }
        let mask = legal_mask(&s);
        let legal: Vec<usize> = (0..ACTION_COUNT).filter(|&i| mask[i]).collect();
        let a = legal[rng.below(legal.len() as u32) as usize];
        let mut sample = Sample::record_planes(&s, &[(a, 1.0)], planes);
        sample.value = (rng.below(1801) as f32 / 1000.0) - 0.9; // [-0.9, 0.9]
        buf.push(sample);
    }
    buf
}

/// Whether two path strings name the same file (component-wise; handles `/` vs `\`).
fn same_path(a: &str, b: &str) -> bool {
    Path::new(a) == Path::new(b)
}

fn main() {
    let model = env_str("QUORIDOR_MODEL", CANONICAL_MODEL);
    let data_dir = env_str("QUORIDOR_DATA", "data/selfplay");
    let prefix = env_str("QUORIDOR_PREFIX", "selfplay");
    let steps = env_u64("QUORIDOR_STEPS", 200) as usize;
    let batch_size = env_u64("QUORIDOR_BATCH", 256) as usize;
    let mirror_prob = env_f64("QUORIDOR_MIRROR", 0.5);
    let lr = env_f64("QUORIDOR_LR", 1e-3);
    let wd = env_f64("QUORIDOR_WD", 1e-4);
    let seed = env_u64("QUORIDOR_SEED", 0x5EED_5EED);
    let mut ckpt = env_str("QUORIDOR_CKPT", "python/artifacts/model_trained.pt");

    let device = select_device();
    // RUN-LEVEL plane count (QUORIDOR_PLANES: 16|20) — must match the loaded
    // net's input width AND the data's stride (asserted at batch_tensors).
    let planes = planes_from_env();

    // ---- data -> ReplayBuffer, or a synthetic overfit fallback. ----
    let mut synthetic = false;
    let buffer = match read_samples(Path::new(&data_dir), &prefix) {
        Ok(samples) if !samples.is_empty() => {
            let n = samples.len();
            println!("loaded {n} samples from {data_dir}/{prefix}_*.bin");
            let mut b = ReplayBuffer::new(n);
            b.extend(samples);
            b
        }
        _ => {
            synthetic = true;
            eprintln!(
                "no usable data at {data_dir}/{prefix}_*.bin — \
                 overfitting a synthetic batch so the driver still runs"
            );
            synthetic_buffer(seed, 8, planes)
        }
    };

    // ---- training config. Synthetic fallback runs with wd=0 so the overfit loss
    //      can visibly reach ~0; real-data runs honor QUORIDOR_WD. ----
    let cfg = TrainConfig {
        lr,
        weight_decay: if synthetic { 0.0 } else { wd },
        device,
        planes,
        ..TrainConfig::default()
    };

    let mut trainer = match Trainer::load(&model, cfg) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("failed to load {model}: {e}");
            eprintln!(
                "run `python python/export_torchscript.py` first (with LIBTORCH_USE_PYTORCH=1)."
            );
            std::process::exit(1);
        }
    };

    // ---- guard the canonical net (vet FOOTGUN): never let a synthetic-fallback
    //      run overwrite python/artifacts/model.pt. ----
    if synthetic && same_path(&ckpt, CANONICAL_MODEL) {
        eprintln!(
            "refusing to overwrite canonical {CANONICAL_MODEL} from a synthetic-fallback \
             run — redirecting checkpoint to python/artifacts/model_trained.pt"
        );
        ckpt = "python/artifacts/model_trained.pt".to_string();
    }

    println!(
        "training {steps} steps @ batch {batch_size} (lr {lr}, wd {}, mirror {mirror_prob}) on {device:?}",
        cfg.weight_decay
    );

    // ---- wandb event stream (env-driven; NullSink when disabled). ----
    let (sink, events_path) = make_sink();
    let bridge = events_path.as_deref().and_then(spawn_bridge_if_enabled);
    if sink.enabled() {
        sink.emit(
            EventBuilder::new("run_start")
                .s("provenance", "train_bin")
                .usize_("steps", steps)
                .usize_("batch_size", batch_size)
                .f("lr", lr)
                .f("weight_decay", cfg.weight_decay)
                .f("mirror_prob", mirror_prob)
                .boolean("synthetic", synthetic)
                .s("model", &model),
        );
    }

    // ---- the train loop (a thin train-step driver, not the 5.1 outer loop). ----
    let mut rng = Rng::new(seed ^ 0xA5A5_A5A5);
    let log_every = (steps / 20).max(1);
    let mut first_total = None;
    let mut last_total = f64::NAN;
    for step in 0..steps {
        let batch = buffer.sample_batch(batch_size, mirror_prob, &mut rng);
        let l = trainer.train_step(&batch);
        if first_total.is_none() {
            first_total = Some(l.total);
        }
        last_total = l.total;
        if sink.enabled() {
            sink.emit(
                EventBuilder::new("train_step")
                    .usize_("iter", 0)
                    .usize_("global_step", trainer.step())
                    .f("total", l.total)
                    .f("policy_ce", l.policy_ce)
                    .f("policy_kl", l.policy_kl)
                    .f("value_mse", l.value_mse)
                    .f("lr", l.lr),
            );
        }
        if step % log_every == 0 || step + 1 == steps {
            eprintln!(
                "step {step:>5}: total={:.4} ce={:.4} kl={:.4} mse={:.4} lr={:.2e}",
                l.total, l.policy_ce, l.policy_kl, l.value_mse, l.lr
            );
        }
    }
    if let Some(f) = first_total {
        println!("loss: initial {f:.4} -> final {last_total:.4} over {steps} steps");
    }
    if sink.enabled() {
        sink.emit(
            EventBuilder::new("run_summary")
                .usize_("iterations_run", 0)
                .usize_("final_train_step", trainer.step())
                .f("final_loss", last_total),
        );
        sink.flush();
    }

    // ---- save BOTH artifacts: the TorchScript .pt (inference/resume) and the .ot
    //      VarStore params (training-state). ----
    let ot = PathBuf::from(&ckpt).with_extension("ot");
    if let Err(e) = trainer.save_model(&ckpt) {
        eprintln!("save_model({ckpt}) failed: {e}");
        std::process::exit(1);
    }
    if let Err(e) = trainer.save_varstore(&ot) {
        eprintln!("save_varstore({}) failed: {e}", ot.display());
        std::process::exit(1);
    }
    println!("saved checkpoint {ckpt} (+ {})", ot.display());

    // Drain an auto-spawned wandb bridge (no-op when logging is disabled).
    join_bridge(bridge);
}
