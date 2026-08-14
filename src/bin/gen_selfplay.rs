//! `gen_selfplay` — Phase 4.1 self-play DATA GENERATOR (`--features nn`).
//!
//! Loads the traced `QuoridorNet` (`python/artifacts/model.pt`) into a tch
//! [`TchEvaluator`], plays `QUORIDOR_GAMES` full MCTS self-play games via
//! [`play_self_play_game`] (recording the per-move policy + own-perspective value
//! targets), and serializes every sample to disk via [`write_samples`]. This is
//! the real-data counterpart to the `selfplay` demo binary; it needs the libtorch
//! DLLs on PATH at runtime.
//!
//! Env knobs:
//!   QUORIDOR_GAMES   (default 1)         games to play
//!   QUORIDOR_SEED    (default 20260630)  rng seed
//!   QUORIDOR_NSIMS   (default 160)       MCTS sims per move
//!   QUORIDOR_MOVECAP (default 400)       hard ply cap per game
//!   QUORIDOR_OUT     (default data/selfplay)  output dir (prefix `selfplay`)
//!
//! Run:
//! ```text
//! $env:LIBTORCH_USE_PYTORCH="1"
//! $env:PATH="C:\Users\Liam\AppData\Local\Programs\Python\Python312\Lib\site-packages\torch\lib;$env:PATH"
//! cargo run --features nn --bin gen_selfplay
//! ```

use std::env;
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant, SystemTime};

use quoridor::nn::TchEvaluator;
use quoridor::parallel::{
    run_parallel_selfplay, trt_backend_from_env, AnyEvaluator, BatchingServer, ParallelSelfPlay,
};
use quoridor::{
    game_seed, join_bridge, make_sink, spawn_bridge_if_enabled, write_samples_stamped,
    EventBuilder, GameConfig, GameMeta, GameOutcome, GameResult, Sample,
};

const MODEL: &str = "python/artifacts/model.pt";

fn env_u64(key: &str, default: u64) -> u64 {
    env::var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn main() {
    let games_n = env_u64("QUORIDOR_GAMES", 1) as u32;
    let seed = env_u64("QUORIDOR_SEED", 20260630);
    let n_sims = env_u64("QUORIDOR_NSIMS", 160) as u32;
    let move_cap = env_u64("QUORIDOR_MOVECAP", 400) as u32;
    // Champion the generator plays. In a distributed farm this points at the
    // current champion synced from the trainer box (default = the canonical net).
    let model = env::var("QUORIDOR_CHAMPION").unwrap_or_else(|_| MODEL.to_string());
    let workers = env_u64("QUORIDOR_WORKERS", 1).max(1) as usize;
    let batch_l = env_u64("QUORIDOR_BATCH_L", 1).max(1) as usize;
    let coalesce_us = env_u64("QUORIDOR_COALESCE_US", 300);
    let out = env::var("QUORIDOR_OUT").unwrap_or_else(|_| "data/selfplay".to_string());

    // Sized for `workers * batch_l`: with within-tree batching each of the `workers`
    // games emits a wave of up to `batch_l` leaves, so the server must be able to
    // co-batch `workers * batch_l` leaves per forward (batch_l == 1 => one leaf per
    // concurrent game, the legacy single-leaf path).
    let b_max = workers * batch_l;
    // QUORIDOR_FP16=1 opts the generator's forward into half precision (a 4070
    // Ti-class win at larger batches; default fp32 = the exact/deterministic path).
    let half = env::var("QUORIDOR_FP16").ok().as_deref() == Some("1");
    // Backend: QUORIDOR_BACKEND=trt + QUORIDOR_TRT_ENGINE=<path.plan> selects the
    // TensorRT backend (~7x forward on the GB10, docs/trt_probe.md); ANY create
    // failure — or the backend not being compiled in — falls back to the tch
    // path below so datagen never stalls on a bad/stale engine.
    let evaluator: AnyEvaluator = match trt_backend_from_env(b_max) {
        Some(ev) => ev,
        None => match TchEvaluator::with_config_capacity(
            &model,
            quoridor::nn::select_device(),
            half,
            b_max,
        ) {
            Ok(e) => AnyEvaluator::from(e),
            Err(e) => {
                eprintln!("failed to load {model}: {e}");
                eprintln!(
                    "run `python python/export_torchscript.py` first (with LIBTORCH_USE_PYTORCH=1)."
                );
                std::process::exit(1);
            }
        },
    };

    let mut cfg = GameConfig::default();
    cfg.params.n_sims = n_sims;
    cfg.move_cap = move_cap;
    // RUN-LEVEL recorded-tensor plane count (QUORIDOR_PLANES: 16|20), read once
    // here: with QUORIDOR_PLANES=20 the farm emits native 20p shards. Default
    // 16 = byte-identical legacy shards.
    cfg.record_planes = quoridor::planes_from_env();
    if cfg.record_planes != quoridor::PLANES {
        eprintln!("recording {}-plane samples (QUORIDOR_PLANES)", cfg.record_planes);
    }
    // Keep farm-generated data on the SAME recipe as the trainer's own self-play:
    // QUORIDOR_ALPHA overrides the root Dirichlet concentration (the default 0.3
    // is chess-scale; production uses ~0.15 for Quoridor's ~131-branch root) and
    // QUORIDOR_RESIGN=1 enables resignation (threshold/holdout at the library
    // defaults -0.90 / 0.10, matching the production config).
    if let Some(a) = env::var("QUORIDOR_ALPHA").ok().and_then(|s| s.parse::<f32>().ok()) {
        cfg.params.root_noise.alpha = a;
    }
    if env::var("QUORIDOR_RESIGN").ok().as_deref() == Some("1") {
        cfg.params.resign.enabled = true;
    }
    if env::var("QUORIDOR_TREE_REUSE").ok().as_deref() == Some("1") {
        cfg.tree_reuse = true;
    }
    if env::var("QUORIDOR_RACE").ok().as_deref() == Some("1") {
        cfg.race_shortcut = true;
    }
    if let Some(g) = env::var("QUORIDOR_VALUE_DISCOUNT").ok().and_then(|s| s.parse::<f32>().ok()) {
        cfg.value_discount = g;
    }
    if let Some(p) = env::var("QUORIDOR_FULL_SEARCH_PROB").ok().and_then(|s| s.parse::<f32>().ok())
    {
        cfg.full_search_prob = p;
    }
    if let Some(c) = env::var("QUORIDOR_CHEAP_SIMS").ok().and_then(|s| s.parse::<u32>().ok()) {
        cfg.cheap_sims = c;
    }
    if let Some(k) = env::var("QUORIDOR_FORCED_K").ok().and_then(|s| s.parse::<f32>().ok()) {
        cfg.forced_k = k;
    }
    if let Some(m) = env::var("QUORIDOR_GUMBEL_M").ok().and_then(|s| s.parse::<usize>().ok()) {
        cfg.gumbel_m = m;
    }
    if let Some(q) = env::var("QUORIDOR_Q_MIX").ok().and_then(|s| s.parse::<f32>().ok()) {
        cfg.q_mix = q;
    }
    // Human opening book seeding: QUORIDOR_OPENING_BOOK=<jsonl> +
    // QUORIDOR_OPENING_BOOK_PROB (fraction of games starting from a book line).
    if let Ok(path) = env::var("QUORIDOR_OPENING_BOOK") {
        match quoridor::load_opening_book(&path) {
            Ok(book) => {
                eprintln!("opening book: {} lines from {path}", book.len());
                cfg.opening_book = Some(book);
                cfg.opening_book_prob = env::var("QUORIDOR_OPENING_BOOK_PROB")
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(0.03)
                    .clamp(0.0, 1.0);
            }
            Err(e) => eprintln!("opening book load FAILED ({path}): {e} — seeding disabled"),
        }
    }
    if let Some(o) = env::var("QUORIDOR_OPENING_PLIES").ok().and_then(|s| s.parse::<u32>().ok()) {
        cfg.opening_random_plies = o;
    }
    // Match the trainer's resign threshold when overridden (discounted values sit
    // above -1 far from the end, so production loosens the trigger).
    if let Some(t) = env::var("QUORIDOR_RESIGN_THRESHOLD").ok().and_then(|s| s.parse::<f64>().ok()) {
        cfg.params.resign.threshold = t;
    }
    // Resign playout (holdout) fraction: the share of games played to the
    // natural end with resignation disabled — the endgame-coverage lever AND
    // the resign-FP measurement population. Env-reachable now (data_audit
    // finding 3: the knob had no env var, so the farm was pinned to the 0.10
    // default and resigned games contained ZERO walls-exhausted positions).
    if let Some(f) = env::var("QUORIDOR_RESIGN_PLAYOUT_FRACTION")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
    {
        cfg.params.resign.playout_fraction = f.clamp(0.0, 1.0);
    }

    println!(
        "loaded {model}; playing {games_n} game(s), {n_sims} sims/move, cap {move_cap} \
         (seed {seed}, {workers} worker(s), batch_l {batch_l}, b_max {b_max})\n"
    );

    // Label-convention stamp (data_audit S3): the RESOLVED config, captured
    // once — every shard this process writes carries it in the manifest, so a
    // buffer mixing generators is diagnosable from the files alone. Both write
    // paths (persistent + one-shot) stamp.
    let convention = cfg.label_convention();

    // ---- PERSISTENT MODE (QUORIDOR_PERSIST=1): stay resident, amortize the
    // model/TRT init that dominated per-shard wall time in the bash-loop farm.
    // Loop: reload the evaluator ONLY when the champion (or TRT plan) file
    // changes -> play one QUORIDOR_GAMES shard -> write to QUORIDOR_SPOOL under
    // a tmp name and RENAME into place (the shipper treats a non-tmp dir as
    // complete). Seeds derive from the base seed + shard index so shards differ.
    if env::var("QUORIDOR_PERSIST").ok().as_deref() == Some("1") {
        let spool = env::var("QUORIDOR_SPOOL").unwrap_or_else(|_| "spool".to_string());
        let prefix = env::var("QUORIDOR_SHARD_PREFIX").unwrap_or_else(|_| "gen".to_string());
        fs::create_dir_all(&spool).expect("create spool dir");
        // Watch the champion weights AND (when on TRT) the self-play plan; a
        // change in either rebuilds the batching server on the next shard.
        let plan_path = env::var("QUORIDOR_TRT_SELFPLAY_ENGINE")
            .or_else(|_| env::var("QUORIDOR_TRT_ENGINE"))
            .ok();
        fn file_stamp(p: &str) -> Option<(SystemTime, u64)> {
            let m = fs::metadata(p).ok()?;
            Some((m.modified().ok()?, m.len()))
        }
        let mut model_stamp = file_stamp(&model);
        let mut plan_stamp = plan_path.as_deref().and_then(file_stamp);
        let mut server = BatchingServer::new(evaluator, Duration::from_micros(coalesce_us));
        let pp = ParallelSelfPlay {
            k_workers: workers,
            batch_l,
            n_vl: 1,
            fpu_reduction: env::var("QUORIDOR_FPU")
                .ok()
                .and_then(|s| s.parse().ok())
                .filter(|v: &f32| *v >= 0.0)
                .unwrap_or(f32::NAN),
        };
        let mut shard_idx: u64 = 0;
        loop {
            shard_idx += 1;
            // -- hot reload on champion/plan change --
            let ms = file_stamp(&model);
            let ps = plan_path.as_deref().and_then(file_stamp);
            if (ms != model_stamp && ms.is_some()) || (ps != plan_stamp && ps.is_some()) {
                eprintln!("[persist] champion/plan changed — reloading evaluator");
                drop(server);
                let ev: AnyEvaluator = match trt_backend_from_env(b_max) {
                    Some(ev) => ev,
                    None => match TchEvaluator::with_config_capacity(
                        &model,
                        quoridor::nn::select_device(),
                        half,
                        b_max,
                    ) {
                        Ok(e) => AnyEvaluator::from(e),
                        Err(e) => {
                            // Torn read mid-scp: keep the OLD stamps and retry
                            // next shard; never exit (datagen must not stall).
                            eprintln!("[persist] reload failed ({e}); retrying next shard");
                            std::thread::sleep(Duration::from_secs(5));
                            shard_idx -= 1;
                            // Rebuild from the previous weights so the server exists.
                            let ev2 = match trt_backend_from_env(b_max) {
                                Some(ev) => ev,
                                None => AnyEvaluator::from(
                                    TchEvaluator::with_config_capacity(
                                        &model,
                                        quoridor::nn::select_device(),
                                        half,
                                        b_max,
                                    )
                                    .expect("previous champion no longer loadable"),
                                ),
                            };
                            server = BatchingServer::new(ev2, Duration::from_micros(coalesce_us));
                            continue;
                        }
                    },
                };
                server = BatchingServer::new(ev, Duration::from_micros(coalesce_us));
                model_stamp = ms;
                plan_stamp = ps;
            }
            // -- one shard --
            let shard_seed = seed.wrapping_add(shard_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let t0 = Instant::now();
            let outcomes: Vec<GameOutcome> =
                run_parallel_selfplay(&server, games_n, shard_seed, &cfg, pp);
            let secs = t0.elapsed().as_secs_f64();
            let mut samples: Vec<Sample> = Vec::new();
            let mut metas: Vec<GameMeta> = Vec::new();
            for g in &outcomes {
                metas.push(GameMeta {
                    start_index: samples.len(),
                    n_moves: g.samples.len(),
                    result: g.result,
                });
                samples.extend_from_slice(&g.samples);
            }
            let name = format!("{prefix}_{shard_idx}_{shard_seed:x}");
            let tmp = format!("{spool}/{name}.tmp");
            let fin = format!("{spool}/{name}");
            let _ = fs::remove_dir_all(&tmp);
            match write_samples_stamped(Path::new(&tmp), "selfplay", &samples, &metas, Some(&convention)) {
                Ok(n) => {
                    if let Err(e) = fs::rename(&tmp, &fin) {
                        eprintln!("[persist] rename {tmp} -> {fin} failed: {e}");
                    } else {
                        println!(
                            "[persist] shard {shard_idx}: {} games, {n} samples, {secs:.1}s \
                             ({:.2} g/s) -> {fin}",
                            outcomes.len(),
                            outcomes.len() as f64 / secs.max(1e-9)
                        );
                    }
                }
                Err(e) => eprintln!("[persist] write_samples failed: {e}"),
            }
        }
    }

    // ---- wandb event stream (env-driven; NullSink when disabled). ----
    let (sink, events_path) = make_sink();
    let bridge = events_path.as_deref().and_then(spawn_bridge_if_enabled);
    if sink.enabled() {
        sink.emit(
            EventBuilder::new("run_start")
                .s("provenance", "gen_selfplay_bin")
                .usize_("games_per_iter", games_n as usize)
                .uint("n_sims", n_sims as u64)
                .uint("move_cap", move_cap as u64)
                .usize_("selfplay_workers", workers)
                .uint("coalesce_us", coalesce_us)
                .uint("seed", seed)
                .s("model", &model),
        );
    }

    // Parallel sample-recording self-play through a shared BatchingServer. Per-game
    // seeds derive deterministically from `seed` (via game_seed), so outcomes are
    // identical to a sequential run on CPU/fp32 regardless of worker count.
    let server = BatchingServer::new(evaluator, Duration::from_micros(coalesce_us));
    let start = Instant::now();
    let outcomes: Vec<GameOutcome> = run_parallel_selfplay(
        &server,
        games_n,
        seed,
        &cfg,
        ParallelSelfPlay {
            k_workers: workers,
            batch_l,
            n_vl: 1,
            fpu_reduction: env::var("QUORIDOR_FPU")
                .ok()
                .and_then(|s| s.parse().ok())
                .filter(|v: &f32| *v >= 0.0)
                .unwrap_or(f32::NAN),
        },
    );
    let elapsed = start.elapsed().as_secs_f64();
    // Throughput counters must be read before drop(server) joins the worker.
    let positions = server.positions();
    let batches = server.batches();
    drop(server);

    let mut plies_sum = 0u64;
    let mut wins_p0 = 0u64;
    let mut cap_games = 0u64;
    for (gi, g) in outcomes.iter().enumerate() {
        println!(
            "game {gi:>3}: plies={:>3}  result={:?}  samples={}",
            g.plies,
            g.result,
            g.samples.len()
        );
        plies_sum += g.plies as u64;
        let (result_tag, winner, cap_score) = match g.result {
            GameResult::Win(w) => ("win", Some(w), None),
            GameResult::CapDraw => ("cap_draw", None, None),
            GameResult::CapGoalDistance { score_p0 } => {
                ("cap_goal_distance", None, Some(score_p0 as f64))
            }
        };
        match winner {
            Some(0) => wins_p0 += 1,
            Some(_) => {}
            None => cap_games += 1,
        }
        if sink.enabled() {
            let n_samples = g.samples.len();
            let mean_value = if n_samples == 0 {
                0.0
            } else {
                g.samples.iter().map(|s| s.value as f64).sum::<f64>() / n_samples as f64
            };
            sink.emit(
                EventBuilder::new("selfplay_game")
                    .usize_("iter", 0)
                    .usize_("game_idx", gi)
                    .uint("seed", game_seed(seed, gi as u32))
                    .uint("plies", g.plies as u64)
                    .s("result", result_tag)
                    .opt_f("winner", winner.map(|w| w as f64))
                    .usize_("n_samples", n_samples)
                    .opt_f("cap_score_p0", cap_score)
                    .f("mean_value", mean_value),
            );
        }
    }
    let gps = games_n as f64 / elapsed.max(1e-9);
    println!("\nself-play: {games_n} game(s) in {elapsed:.2}s ({gps:.2} games/sec)");

    if sink.enabled() {
        let mean_plies = plies_sum as f64 / games_n.max(1) as f64;
        let mean_batch = if batches == 0 { 0.0 } else { positions as f64 / batches as f64 };
        sink.emit(
            EventBuilder::new("selfplay_phase")
                .usize_("iter", 0)
                .usize_("games_played", games_n as usize)
                .f("mean_plies", mean_plies)
                .uint("plies_sum", plies_sum)
                .f("selfplay_secs", elapsed)
                .f("games_per_sec", gps)
                .uint("positions", positions)
                .uint("batches", batches)
                .f("mean_batch", mean_batch)
                .f("positions_per_sec", positions as f64 / elapsed.max(1e-9))
                .f("win_p0_fraction", wins_p0 as f64 / games_n.max(1) as f64)
                .f("cap_game_fraction", cap_games as f64 / games_n.max(1) as f64)
                .usize_("selfplay_workers", workers)
                .uint("coalesce_us", coalesce_us),
        );
    }

    // Flatten the games into (samples, metas) for serialization.
    let mut samples: Vec<Sample> = Vec::new();
    let mut metas: Vec<GameMeta> = Vec::new();
    for g in &outcomes {
        metas.push(GameMeta {
            start_index: samples.len(),
            n_moves: g.samples.len(),
            result: g.result,
        });
        samples.extend_from_slice(&g.samples);
    }

    let dir = Path::new(&out);
    match write_samples_stamped(dir, "selfplay", &samples, &metas, Some(&convention)) {
        Ok(n) => println!("\nwrote {n} samples ({} games) to {}", metas.len(), dir.display()),
        Err(e) => {
            eprintln!("write_samples failed: {e}");
            std::process::exit(1);
        }
    }

    if sink.enabled() {
        sink.emit(
            EventBuilder::new("run_summary")
                .usize_("iterations_run", 0)
                .usize_("total_samples", samples.len())
                .f("final_mean_game_length", plies_sum as f64 / games_n.max(1) as f64),
        );
        sink.flush();
    }
    join_bridge(bridge);
}
