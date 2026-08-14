//! `pretrain` — supervised warm-start of a (bigger) net on the archived
//! self-play corpus (Lc0/KataGo-style net scaling: train the new architecture
//! on stored strong-policy data until it rivals the champion, THEN put it in
//! the self-play loop — hours to parity instead of days of from-scratch play).
//!
//! Env:
//!   QUORIDOR_TEMPLATE    traced init checkpoint of the NEW arch (required)
//!   QUORIDOR_CORPUS      dir containing shard subdirs (default runs/corpus)
//!   QUORIDOR_OUT         output checkpoint path (default runs/pretrain/pretrained.pt)
//!   QUORIDOR_STEPS       total optimizer steps (default 24000)
//!   QUORIDOR_BATCH       batch size (default 256)
//!   QUORIDOR_LR          base lr (default 6e-4; cosine to ~0 over STEPS, 300 warmup)
//!   QUORIDOR_EMA         ema decay (default 0.999)
//!   QUORIDOR_AUX_W       aux-head loss weight (default 0.1)
//!   QUORIDOR_SAVE_EVERY  checkpoint every N steps (default 2000)
//!   QUORIDOR_DEVICE      cpu|cuda (default auto)
//!   QUORIDOR_SEED        rng seed
//!
//! Progress goes to stdout; checkpoints are EMA-smoothed (save_model exports
//! the shadow when EMA is on) so the artifact gates like a champion.

use std::env;
use std::path::Path;

use quoridor::nn::select_device;
use quoridor::train::{LrSchedule, OptKind, TrainConfig, Trainer};
use quoridor::{read_samples, ReplayBuffer, Rng};

fn env_u64(k: &str, d: u64) -> u64 {
    env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}
fn env_f64(k: &str, d: f64) -> f64 {
    env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}

fn main() {
    let template = env::var("QUORIDOR_TEMPLATE").expect("QUORIDOR_TEMPLATE required");
    let corpus = env::var("QUORIDOR_CORPUS").unwrap_or_else(|_| "runs/corpus".into());
    let out = env::var("QUORIDOR_OUT").unwrap_or_else(|_| "runs/pretrain/pretrained.pt".into());
    let steps = env_u64("QUORIDOR_STEPS", 24_000) as usize;
    let batch = env_u64("QUORIDOR_BATCH", 256) as usize;
    let save_every = env_u64("QUORIDOR_SAVE_EVERY", 2000) as usize;

    // ---- load the whole corpus into one big buffer ----
    let mut dirs: Vec<_> = std::fs::read_dir(&corpus)
        .expect("corpus dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.join("selfplay_states.bin").exists())
        .collect();
    dirs.sort();
    assert!(!dirs.is_empty(), "no shards under {corpus}");
    let mut all = Vec::new();
    for d in &dirs {
        match read_samples(d, "selfplay") {
            Ok(mut s) => all.append(&mut s),
            Err(e) => eprintln!("skip {}: {e}", d.display()),
        }
    }
    println!("corpus: {} shards -> {} samples", dirs.len(), all.len());
    assert!(all.len() >= 100_000, "corpus too small to pretrain on");
    let mut buffer = ReplayBuffer::new(all.len());
    for s in all {
        buffer.push(s);
    }

    // ---- trainer over the NEW arch template ----
    let cfg = TrainConfig {
        lr: env_f64("QUORIDOR_LR", 6e-4),
        weight_decay: 1e-4,
        aux_loss_weight: env_f64("QUORIDOR_AUX_W", 0.1),
        ema_decay: env_f64("QUORIDOR_EMA", 0.999),
        grad_clip_norm: Some(5.0),
        optimizer: OptKind::AdamW,
        schedule: LrSchedule::Cosine {
            warmup_steps: 300,
            total_steps: steps,
            min_lr: 1e-5,
        },
        device: select_device(),
        // Run-level plane count (QUORIDOR_PLANES: 16|20) — set 20 to pretrain a
        // v20 template on a reencode20'd corpus; batch stride is asserted.
        planes: quoridor::planes_from_env(),
        ..Default::default()
    };
    let mut trainer = Trainer::load(&template, cfg).expect("template load");
    let mut rng = Rng::new(env_u64("QUORIDOR_SEED", 0x9E7A));

    if let Some(parent) = Path::new(&out).parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let t0 = std::time::Instant::now();
    let mut done = 0usize;
    while done < steps {
        let chunk = save_every.min(steps - done);
        let stats = trainer.train_epoch(&buffer, chunk, batch, 0.5, &mut rng);
        done += chunk;
        trainer.save_model(&out).expect("save checkpoint");
        println!(
            "step {done}/{steps}  loss {:.4} (kl {:.4} mse {:.4})  lr {:.2e}  {:.1} min elapsed  -> {out}",
            stats.mean_total,
            stats.mean_policy_kl,
            stats.mean_value_mse,
            stats.mean_lr,
            t0.elapsed().as_secs_f64() / 60.0
        );
    }
    println!("pretrain complete: {out}");
}
