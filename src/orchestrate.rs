//! Phase 5.1 — central config + the gated AlphaZero outer loop — `#[cfg(feature = "nn")]`.
//!
//! This is the orchestration spine that ties the four prior phases into one
//! self-improving loop: **self-play → replay buffer → train → periodic eval/gate
//! → checkpoint → repeat**, with per-iteration logging of loss, Elo, and game
//! length. It is the Phase-5.1 counterpart to the thin Phase-4 step drivers
//! (`src/bin/{train,eval,gen_selfplay}.rs`): where those run ONE step of one
//! phase, this runs the whole gated-AlphaZero cycle for `iterations` rounds.
//!
//! ## Why `#[cfg(feature = "nn")]` (unlike `selfgame`/`eval`/`replay`)
//! Every prior library module is std-only and ALWAYS compiled — they are generic
//! over the [`crate::mcts::Evaluator`] seam, so their unit tests drive them with
//! plain closures and no libtorch. Orchestration is fundamentally tch-bound: it
//! owns a live [`Trainer`] (autograd + optimizer state) and concrete
//! [`TchEvaluator`]s (TorchScript inference), neither of which exists without
//! `tch`. So the whole module is gated, mirroring [`crate::train`].
//!
//! ## The gated-AlphaZero invariant (read before touching the loop)
//! There are TWO distinct nets in flight at all times:
//!   * the **champion** — the frozen incumbent that GENERATES self-play data
//!     ([`TchEvaluator`], reloaded only on a promotion), and
//!   * the **challenger-in-progress** — the single long-lived [`Trainer`] that
//!     trains CONTINUOUSLY across every iteration, never reset and never reloaded
//!     regardless of the gate verdict.
//! A promotion is just a SNAPSHOT: we save the trainer to the challenger `.pt`,
//! eval it against the champion, and if it clears the gate we `fs::copy` that file
//! over the champion path and reload the champion evaluator from it. The trainer
//! keeps its weights, optimizer moments, and global step counter either way — a
//! rejected challenger is not rolled back, it simply keeps training. This is the
//! canonical Lc0/AZ "train one net continuously, gate snapshots of it" design.
//!
//! ## Footguns this module deliberately does NOT guard (documented, not bugs)
//! * **Promotion overwrites `champion_path` on disk by design.** The canonical net
//!   improves in place. Unlike `src/bin/train.rs` (which refuses to clobber
//!   `python/artifacts/model.pt` on a synthetic-fallback run), the real loop has
//!   NO refuse-to-overwrite guard — promoting a champion is the entire point. The
//!   `train_loop` bin prints a loud warning when `champion_path` equals the
//!   canonical net; the tests always point it at a TEMP copy so the canonical
//!   `model.pt` is never touched.
//! * **The buffer is a sliding FIFO window.** If `buffer_capacity` is smaller than
//!   the samples produced per iteration, within-iteration samples are evicted
//!   before training ever sees them — expected AZ behavior. Tiny test capacities
//!   therefore mean heavy sample reuse (sampling with replacement); that is not a
//!   bug.
//! * **Determinism holds only on `device = "cpu"`.** `cuda` kernels are
//!   hardware/order-dependent. The three RNG streams (below) make the CPU path
//!   byte-reproducible for a fixed `(seed, games_per_iter, net-trajectory)`.
//!
//! ## RNG: three independent streams from one seed
//! Self-play, training minibatch sampling, and eval each get their OWN derived
//! stream (`seed ^ const`). The self-play stream is one continuous data-dependent
//! sequence (games draw a search-dependent number of values — fine; AZ needs no
//! cross-run pairing). The eval stream advances ONLY on eval iterations, with
//! [`run_eval_match`] drawing exactly once per color-swapped pair, so eval
//! reproducibility can NEVER be desynced by varying self-play game lengths — the
//! anti-desync property the eval module's pairing was built to guarantee.
//!
//! ## Config: hand-rolled `key = value`, NO serde / NO toml
//! [`OrchestratorConfig`] (de)serializes through a hand-written line grammar
//! ([`OrchestratorConfig::to_kv_string`] / [`OrchestratorConfig::from_kv_str`]),
//! matching the project's zero-dep house style (`sample::write_samples` hand-emits
//! JSON; the bins use `QUORIDOR_*` env knobs). It reuses the existing `Copy`
//! sub-configs ([`SelfPlayParams`], [`EvalConfig`], [`GatingConfig`], [`CapScoring`])
//! by value rather than re-inventing their fields, and the env-override set reuses
//! the EXACT canonical `QUORIDOR_*` names already used by `train.rs`/`eval.rs`.
//!
//! ## Single-file maintenance cost (keep in lockstep)
//! The manual [`PartialEq`], the KV (de)serializer, and the canonical dotted-key
//! list below all encode the SAME leaf order and MUST be edited together if a
//! reused sub-config ever gains or renames a field. That shared leaf order is the
//! single source of truth.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

use tch::{Device, TchError};

use crate::event::{EventBuilder, EventSink};
use crate::nn::TchEvaluator;
use crate::parallel::{run_parallel_selfplay, BatchingServer, ParallelSelfPlay};
use crate::train::{EpochStats, LrSchedule, OptKind, TrainConfig, Trainer};
use crate::{
    game_seed, gate, CapScoring, EvalConfig, GameConfig, GameResult, GatingConfig, ReplayBuffer,
    Rng, SelfPlayParams,
};

/// Central configuration for the whole self-play→train→eval→gate loop.
///
/// `Clone + Debug` but a **manual** [`PartialEq`] (see below): a derive would
/// require every reused sub-config to be `PartialEq`, and [`CapScoring`] is not.
/// The reused sub-configs ([`SelfPlayParams`], [`EvalConfig`], [`GatingConfig`],
/// [`CapScoring`]) are embedded by value (all `Copy`) rather than re-flattened, so
/// their AZ-tuned defaults and existing tests carry over unchanged.
///
/// [`OrchestratorConfig::default`] is a tiny-but-REAL setup runnable in minutes on
/// CPU: 4 iterations, 8 self-play games/iter at 100 sims, 100 train steps/iter,
/// and a scaled-down 20-game/100-sim eval every 2 iterations (the production
/// [`EvalConfig`] default is 200 games/160 sims — far too slow for a default run).
#[derive(Clone, Debug)]
pub struct OrchestratorConfig {
    // ---- run --------------------------------------------------------------- //
    /// Master RNG seed; the three internal streams are derived as `seed ^ const`.
    pub seed: u64,
    /// Inference/training device: `"cpu"` or `"cuda"` (validated). On Windows CUDA
    /// reports unavailable, so CPU is the verification path.
    pub device: String,
    /// Number of outer iterations to run. `0` is a legal no-op (NOT an error).
    pub iterations: usize,
    // ---- paths ------------------------------------------------------------- //
    /// The champion (incumbent) TorchScript `.pt`. **Overwritten on promotion.**
    pub champion_path: String,
    /// Where each eval iteration snapshots the trainer before the gate match.
    pub challenger_path: String,
    /// Optional `.ot` VarStore dump of the trainer at each eval (training-state
    /// round-trip); `None` disables it.
    pub varstore_path: Option<String>,
    /// JSONL metrics sink, one object per iteration (created + appended).
    pub metrics_path: String,
    // ---- self-play --------------------------------------------------------- //
    /// Self-play games generated per iteration by the FROZEN champion.
    pub games_per_iter: u32,
    /// Self-play search/temperature/noise params (reused [`SelfPlayParams`]).
    pub selfplay: SelfPlayParams,
    /// Hard ply cap per self-play game.
    pub move_cap: u32,
    /// Whether self-play mixes root Dirichlet noise into each search.
    pub use_root_noise: bool,
    /// How a move-capped self-play game is scored ([`CapScoring`]).
    pub cap_scoring: CapScoring,
    // ---- self-play scaling (Phase 5.3) ------------------------------------- //
    /// Concurrent self-play worker threads sharing one batching server (>=1). The
    /// net forwards batch across these games; CPU/fp32 output is byte-identical to
    /// workers=1 (Phase 5.3 identical-results contract).
    ///
    /// THROUGHPUT NOTE: the "materially faster" guarantee is fundamentally a
    /// GPU/batched property — co-batched leaves run as one larger forward. On the
    /// CPU/fp32 path the single server thread serializes forwards (using libtorch's
    /// default intra-op pool = num cores) while these K worker threads expand trees,
    /// so the gain comes only from amortizing per-forward overhead across coalesced
    /// length-1 waves. Setting K far above the physical core count oversubscribes
    /// the CPU (K workers + the intra-op pool contend) and can erode or reverse the
    /// speedup; tune K against cores there.
    pub selfplay_workers: usize,
    /// BatchingServer batch-fill coalesce window in microseconds (server waits this
    /// long for more leaves before firing a forward).
    pub selfplay_coalesce_us: u64,
    /// Within-tree virtual-loss wave width per self-play game (Phase-3.3 batched
    /// search). `1` (default) = the byte-identical single-leaf path. `> 1` switches
    /// self-play to [`crate::play_self_play_game_batched`], so each of the
    /// `selfplay_workers` games emits a `batch_l`-wide wave and the GPU forward sees
    /// a `workers × batch_l` batch with only `workers` threads — the throughput lever
    /// for a GPU box (max batch is no longer capped at the worker/core count). The
    /// self-play evaluator is sized to `workers × batch_l`. `batch_l > 1` samples are
    /// deterministic and worker-count-invariant but not byte-identical to the
    /// single-leaf path (virtual-loss visit drift; best move preserved — standard
    /// Lc0/KataGo batched self-play).
    pub selfplay_batch_l: usize,
    /// Lc0-style tree reuse across self-play plies (the played move's subtree
    /// seeds the next search — ~1.5-2x effective sims). `false` = fresh tree
    /// every ply (the pre-reuse byte-identical path).
    pub selfplay_tree_reuse: bool,
    /// Wall-less-race shortcut in SELF-PLAY: once the mover's OPPONENT has 0
    /// walls, play the EXACT race move ([`crate::race_policy_move`] →
    /// [`crate::race_solve`] — **not** the greedy [`crate::race_move`], which has
    /// no production caller) with a one-hot policy sample instead of searching.
    /// (The eval twin lives on `eval.race_shortcut`.)
    pub selfplay_race_shortcut: bool,
    /// Per-ply discount on decisive value targets (the "win faster" signal,
    /// [`crate::assign_values_discounted`]). `1.0` = classic undiscounted ±1.
    pub selfplay_value_discount: f32,
    /// KataGo playout-cap randomization: probability a self-play move gets the
    /// FULL noisy search + a recorded policy sample (`1.0` = legacy, all full).
    pub selfplay_full_search_prob: f32,
    /// Sims for the cheap unrecorded moves under playout-cap randomization
    /// (`0` disables the feature).
    pub selfplay_cheap_sims: u32,
    /// First-play-urgency reduction for ALL searches (self-play + eval).
    /// Negative (default) = legacy unvisited-Q=0.
    pub selfplay_fpu: f32,
    /// KataGo forced playouts + policy-target pruning k (0 = off; KataGo 2.0).
    pub selfplay_forced_k: f32,
    /// Gumbel sequential-halving root candidates for self-play (0 = PUCT+noise).
    pub selfplay_gumbel_m: usize,
    /// Q/Z mixed value target weight (0 = pure discounted z, legacy).
    pub selfplay_q_mix: f32,
    /// Max uniform-random unrecorded opening plies per game (0 = legacy).
    pub selfplay_opening_random_plies: u32,
    /// Human opening book (JSONL path; empty = off) + fraction of games seeded
    /// from it. See selfgame::load_opening_book.
    pub selfplay_opening_book_path: String,
    pub selfplay_opening_book_prob: f64,
    /// ADAPTIVE RESIGN THRESHOLD: auto-tune `selfplay.resign_threshold` from
    /// the measured false-positive rate of the 10% resign-holdout games
    /// (KataGo-style). `false` (default) = static threshold.
    pub adaptive_resign: bool,
    // ---- buffer ------------------------------------------------------------ //
    /// Replay-buffer capacity (FIFO sliding window). MUST be `> 0`.
    pub buffer_capacity: usize,
    // ---- training ---------------------------------------------------------- //
    /// Minibatch train steps per iteration on the continuous trainer.
    pub train_steps_per_iter: usize,
    /// Minibatch size. MUST be `> 0`.
    pub batch_size: usize,
    /// Probability each sampled position is left-right mirrored (augmentation).
    pub mirror_prob: f64,
    /// Base learning rate (the schedule scales it per step).
    pub lr: f64,
    /// Weight decay (coupled L2, applied by the optimizer).
    pub weight_decay: f64,
    /// Auxiliary-head loss weight (v2 nets; moves-left + final differential).
    pub aux_loss_weight: f64,
    /// EMA decay for gated/champion weights (0 = off).
    pub ema_decay: f64,
    /// Multiplier on the policy cross-entropy loss term.
    pub policy_loss_weight: f64,
    /// Multiplier on the value MSE loss term.
    pub value_loss_weight: f64,
    /// Optional global-norm gradient clip.
    pub grad_clip_norm: Option<f64>,
    /// Which optimizer to build (typed [`OptKind`], reused from [`crate::train`]).
    pub optimizer: OptKind,
    /// Learning-rate schedule (typed [`LrSchedule`], reused from [`crate::train`]).
    pub schedule: LrSchedule,
    // ---- eval + gating ----------------------------------------------------- //
    /// Run an eval/gate every `eval_every` iterations. `0` disables eval entirely.
    pub eval_every: usize,
    /// Eval-match config (reused [`EvalConfig`]; scaled down in `Default`).
    pub eval: EvalConfig,
    /// Promotion gate config (reused [`GatingConfig`], default 0.55 / 2).
    pub gating: GatingConfig,
    /// OPENING-PAIR GATING (kv `eval.opening_book_path`): path to a
    /// `{"moves":[...],"count":N}` JSONL opening book. When non-empty, every
    /// gate pair plays BOTH its color-swapped games from one book opening
    /// (uniform over the distinct fully-replayable lines, deterministic from
    /// the pair seed) and the SPRT verdict runs on the PENTANOMIAL pair LLR
    /// ([`crate::gsprt_llr_pentanomial`]) instead of the trinomial per-game
    /// one — this closes the start-position white-bias blindness (start-pos
    /// gates measure White-play only) and cuts eval games ~1.5-2x at equal
    /// power. EMPTY (default) = the legacy start-position gate, byte-identical.
    pub eval_opening_book_path: String,
    /// Opening selection filter (kv `eval.opening_filter`). Currently only
    /// `"uniform"` (uniform over distinct openings — the verified-acceptable
    /// simple choice, see [`crate::opening_starts`]); `"even"` (champion-value
    /// probe filtering) is reserved for a future phase and REJECTED by
    /// [`Self::validate`] so a config typo fails loudly rather than silently
    /// changing the sampling.
    pub eval_opening_filter: String,
}

impl Default for OrchestratorConfig {
    fn default() -> Self {
        OrchestratorConfig {
            seed: 0x5151_5151,
            device: "cpu".to_string(),
            iterations: 4,
            champion_path: "python/artifacts/model.pt".to_string(),
            challenger_path: "python/artifacts/model_challenger.pt".to_string(),
            varstore_path: None,
            metrics_path: "metrics/train_loop.jsonl".to_string(),
            games_per_iter: 8,
            // Tiny-but-real: 100 sims (vs the AZ-scale 800 default) so a default
            // run completes in minutes on CPU; everything else inherits AZ defaults
            // (c_puct 1.5, root_noise 0.3/0.25, temp 1.0→1e-3@30, resign off).
            selfplay: SelfPlayParams {
                n_sims: 100,
                ..SelfPlayParams::default()
            },
            move_cap: 200,
            use_root_noise: true,
            cap_scoring: CapScoring::GoalDistance,
            selfplay_workers: 1,
            selfplay_coalesce_us: 300,
            selfplay_batch_l: 1,
            selfplay_tree_reuse: false,
            selfplay_race_shortcut: false,
            selfplay_value_discount: 1.0,
            selfplay_full_search_prob: 1.0,
            selfplay_cheap_sims: 0,
            selfplay_fpu: -1.0,
            selfplay_forced_k: 0.0,
            selfplay_gumbel_m: 0,
            adaptive_resign: false,
            selfplay_q_mix: 0.0,
            selfplay_opening_random_plies: 0,
            selfplay_opening_book_path: String::new(),
            selfplay_opening_book_prob: 0.0,
            buffer_capacity: 50_000,
            train_steps_per_iter: 100,
            batch_size: 128,
            mirror_prob: 0.5,
            lr: 1e-3,
            weight_decay: 1e-4,
            aux_loss_weight: 0.1,
            ema_decay: 0.0,
            policy_loss_weight: 1.0,
            value_loss_weight: 1.0,
            grad_clip_norm: None,
            optimizer: OptKind::Adam,
            schedule: LrSchedule::Constant,
            eval_every: 2,
            // Scaled DOWN from EvalConfig::default()'s 200 games / 160 sims so a
            // default run's eval is minutes, not hours; c_puct + temperature
            // inherit the eval defaults (1.5, tau 0.5→0.0 @ cutoff 12).
            eval: EvalConfig {
                n_games: 20,
                n_sims: 100,
                move_cap: 200,
                ..EvalConfig::default()
            },
            gating: GatingConfig::default(),
            eval_opening_book_path: String::new(),
            eval_opening_filter: "uniform".to_string(),
        }
    }
}

/// Compare two [`CapScoring`] for the manual [`PartialEq`] — `CapScoring` is not
/// `PartialEq`, so we match the (Draw, Draw) / (GoalDistance, GoalDistance) arms.
fn cap_scoring_eq(a: CapScoring, b: CapScoring) -> bool {
    matches!(
        (a, b),
        (CapScoring::Draw, CapScoring::Draw)
            | (CapScoring::GoalDistance, CapScoring::GoalDistance)
    )
}

// Manual PartialEq over the canonical leaf order shared with the KV (de)serializer.
//
// Float `==` is exact-AND-intended here: Rust's `{}` Display is shortest-round-
// trippable, so `parse(format(x)) == x` is bit-exact for every finite value, and
// no config field is ever NaN/inf. This makes the round-trip test an EQUALITY
// check rather than an approximate one. `OptKind`/`LrSchedule`/`Option<f64>` are
// all `PartialEq`, so they compare with plain `==`.
#[allow(clippy::float_cmp)]
impl PartialEq for OrchestratorConfig {
    fn eq(&self, o: &Self) -> bool {
        self.seed == o.seed
            && self.device == o.device
            && self.iterations == o.iterations
            && self.champion_path == o.champion_path
            && self.challenger_path == o.challenger_path
            && self.varstore_path == o.varstore_path
            && self.metrics_path == o.metrics_path
            && self.games_per_iter == o.games_per_iter
            && self.move_cap == o.move_cap
            && self.use_root_noise == o.use_root_noise
            && self.selfplay_workers == o.selfplay_workers
            && self.selfplay_coalesce_us == o.selfplay_coalesce_us
            && self.selfplay_batch_l == o.selfplay_batch_l
            && self.selfplay_tree_reuse == o.selfplay_tree_reuse
            && self.selfplay_race_shortcut == o.selfplay_race_shortcut
            && self.selfplay_value_discount == o.selfplay_value_discount
            && self.selfplay_full_search_prob == o.selfplay_full_search_prob
            && self.selfplay_cheap_sims == o.selfplay_cheap_sims
            && self.selfplay_fpu == o.selfplay_fpu
            && self.selfplay_forced_k == o.selfplay_forced_k
            && self.selfplay_gumbel_m == o.selfplay_gumbel_m
            && self.adaptive_resign == o.adaptive_resign
            && self.selfplay_q_mix == o.selfplay_q_mix
            && self.selfplay_opening_random_plies == o.selfplay_opening_random_plies
            && self.selfplay_opening_book_path == o.selfplay_opening_book_path
            && self.selfplay_opening_book_prob == o.selfplay_opening_book_prob
            && self.buffer_capacity == o.buffer_capacity
            && self.train_steps_per_iter == o.train_steps_per_iter
            && self.batch_size == o.batch_size
            && self.mirror_prob == o.mirror_prob
            && self.lr == o.lr
            && self.weight_decay == o.weight_decay
            && self.aux_loss_weight == o.aux_loss_weight
            && self.ema_decay == o.ema_decay
            && self.policy_loss_weight == o.policy_loss_weight
            && self.value_loss_weight == o.value_loss_weight
            && self.grad_clip_norm == o.grad_clip_norm
            && self.optimizer == o.optimizer
            && self.schedule == o.schedule
            && self.eval_every == o.eval_every
            && cap_scoring_eq(self.cap_scoring, o.cap_scoring)
            // selfplay leaves
            && self.selfplay.c_puct == o.selfplay.c_puct
            && self.selfplay.n_sims == o.selfplay.n_sims
            && self.selfplay.root_noise.alpha == o.selfplay.root_noise.alpha
            && self.selfplay.root_noise.epsilon == o.selfplay.root_noise.epsilon
            && self.selfplay.temperature.tau_init == o.selfplay.temperature.tau_init
            && self.selfplay.temperature.tau_final == o.selfplay.temperature.tau_final
            && self.selfplay.temperature.cutoff_moves == o.selfplay.temperature.cutoff_moves
            && self.selfplay.resign.enabled == o.selfplay.resign.enabled
            && self.selfplay.resign.threshold == o.selfplay.resign.threshold
            && self.selfplay.resign.playout_fraction == o.selfplay.resign.playout_fraction
            // eval leaves
            && self.eval.n_games == o.eval.n_games
            && self.eval.n_sims == o.eval.n_sims
            && self.eval.c_puct == o.eval.c_puct
            && self.eval.temperature.tau_init == o.eval.temperature.tau_init
            && self.eval.temperature.tau_final == o.eval.temperature.tau_final
            && self.eval.temperature.cutoff_moves == o.eval.temperature.cutoff_moves
            && self.eval.move_cap == o.eval.move_cap
            && self.eval.race_shortcut == o.eval.race_shortcut
            // gating leaves
            && self.gating.win_threshold == o.gating.win_threshold
            && self.gating.min_games == o.gating.min_games
            && self.gating.sprt == o.gating.sprt
            // opening-pair gating leaves
            && self.eval_opening_book_path == o.eval_opening_book_path
            && self.eval_opening_filter == o.eval_opening_filter
    }
}

impl OrchestratorConfig {
    // ---- build helpers ----------------------------------------------------- //

    /// Resolve [`OrchestratorConfig::device`] to a concrete [`tch::Device`].
    ///
    /// Mirrors [`crate::nn::select_device`]'s fail-fast CUDA assert (same actionable
    /// message) rather than panicking deep inside libtorch on the first CUDA op.
    /// `validate` has already guaranteed the string is `cpu`/`cuda`, so the catch-all
    /// is `unreachable!`.
    fn device(&self) -> Device {
        match self.device.as_str() {
            "cpu" => Device::Cpu,
            "cuda" => {
                assert!(
                    tch::Cuda::is_available(),
                    "device=cuda but no CUDA device is available \
                     (torch_cuda not linked? try `cargo clean -p quoridor` then \
                     rebuild with --features nn, and ensure torch/lib is on PATH)"
                );
                Device::Cuda(0)
            }
            other => unreachable!("validate() guards device: {other}"),
        }
    }

    /// Build the [`TrainConfig`] for the long-lived trainer from the flat fields.
    fn build_train_config(&self) -> TrainConfig {
        TrainConfig {
            lr: self.lr,
            weight_decay: self.weight_decay,
            value_loss_weight: self.value_loss_weight,
            policy_loss_weight: self.policy_loss_weight,
            grad_clip_norm: self.grad_clip_norm,
            optimizer: self.optimizer,
            schedule: self.schedule,
            device: self.device(),
            aux_loss_weight: self.aux_loss_weight,
            ema_decay: self.ema_decay,
            // RUN-LEVEL plane count (16 classic | 20 v20), from QUORIDOR_PLANES
            // once at construction — threaded, never re-read in the loop.
            planes: crate::planes_from_env(),
        }
    }

    /// Build the per-game [`GameConfig`] for self-play. [`GameConfig`] is NOT `Copy`
    /// (and not `Clone`), so the loop builds it ONCE up front (the champion is frozen
    /// and these params are constant across the run) and borrows it every game.
    fn build_game_config(&self) -> GameConfig {
        GameConfig {
            params: self.selfplay,
            move_cap: self.move_cap,
            cap_scoring: self.cap_scoring,
            use_root_noise: self.use_root_noise,
            tree_reuse: self.selfplay_tree_reuse,
            race_shortcut: self.selfplay_race_shortcut,
            value_discount: self.selfplay_value_discount,
            full_search_prob: self.selfplay_full_search_prob,
            cheap_sims: self.selfplay_cheap_sims,
            forced_k: self.selfplay_forced_k,
            gumbel_m: self.selfplay_gumbel_m,
            q_mix: self.selfplay_q_mix,
            opening_random_plies: self.selfplay_opening_random_plies,
            opening_book: if self.selfplay_opening_book_path.is_empty() {
                None
            } else {
                match crate::selfgame::load_opening_book(&self.selfplay_opening_book_path) {
                    Ok(b) => {
                        eprintln!(
                            "opening book: {} lines from {}",
                            b.len(),
                            self.selfplay_opening_book_path
                        );
                        Some(b)
                    }
                    Err(e) => {
                        eprintln!(
                            "opening book load FAILED ({}): {e} — seeding disabled",
                            self.selfplay_opening_book_path
                        );
                        None
                    }
                }
            },
            opening_book_prob: self.selfplay_opening_book_prob as f32,
            // Recorded-sample plane count follows the run (QUORIDOR_PLANES),
            // read once here — the recording hot loop never touches the env.
            record_planes: crate::planes_from_env(),
        }
    }

    /// Validate the config before a run. Returns a human-readable `Err` on the few
    /// invariants that would otherwise panic deep in a dependency:
    /// * `device` must be `"cpu"` or `"cuda"`,
    /// * `buffer_capacity > 0` (else [`ReplayBuffer::new`] panics),
    /// * `batch_size > 0`,
    /// * `selfplay.n_sims > 0` and `move_cap > 0` (else `run_mcts`/`play_self_play_game`
    ///   assert `n_sims and move_cap must be >= 1` deep inside the engine),
    /// * when eval is enabled (`eval_every > 0`), `eval.n_sims > 0` and
    ///   `eval.move_cap > 0` (else `run_eval_match`/`play_eval_game` assert the same).
    ///
    /// `iterations == 0` is a LEGAL no-op (returns immediately with zero work), not
    /// an error. The typed [`OptKind`]/[`LrSchedule`] enums need no discriminant
    /// checks.
    pub fn validate(&self) -> Result<(), String> {
        if self.device != "cpu" && self.device != "cuda" {
            return Err(format!(
                "device must be `cpu` or `cuda`, got `{}`",
                self.device
            ));
        }
        if self.buffer_capacity == 0 {
            return Err("buffer_capacity must be > 0 (ReplayBuffer::new panics on 0)".to_string());
        }
        if self.batch_size == 0 {
            return Err("batch_size must be > 0".to_string());
        }
        if self.selfplay_workers == 0 {
            return Err("selfplay_workers must be > 0".to_string());
        }
        if self.selfplay_batch_l == 0 {
            return Err("selfplay_batch_l must be > 0 (1 = single-leaf path)".to_string());
        }
        if self.selfplay.n_sims == 0 {
            return Err(
                "selfplay.n_sims must be > 0 (run_mcts asserts n_sims >= 1)".to_string(),
            );
        }
        if self.move_cap == 0 {
            return Err(
                "move_cap must be > 0 (play_self_play_game asserts move_cap >= 1)".to_string(),
            );
        }
        if self.eval_every > 0 {
            if self.eval.n_sims == 0 {
                return Err(
                    "eval.n_sims must be > 0 when eval_every > 0 (run_eval_match asserts n_sims >= 1)"
                        .to_string(),
                );
            }
            if self.eval.move_cap == 0 {
                return Err(
                    "eval.move_cap must be > 0 when eval_every > 0 (play_eval_game asserts move_cap >= 1)"
                        .to_string(),
                );
            }
        }
        if self.eval_opening_filter != "uniform" {
            return Err(format!(
                "eval.opening_filter must be `uniform`, got `{}` (`even` — champion-probe \
                 filtering — is reserved but not implemented yet)",
                self.eval_opening_filter
            ));
        }
        Ok(())
    }

    // ---- env overrides ----------------------------------------------------- //

    /// Apply `QUORIDOR_*` environment overrides on top of this config (env wins).
    /// Thin wrapper over [`OrchestratorConfig::apply_overrides_from`] reading the
    /// real process environment.
    pub fn apply_env_overrides(&mut self) {
        self.apply_overrides_from(|k| std::env::var(k).ok());
    }

    /// Apply overrides from an injected getter (`name -> Some(value)` if set).
    ///
    /// Best-effort: an unparseable value is SILENTLY IGNORED (mirroring the bins'
    /// `env_u64`/`env_f64`, which fall back to the default on a parse miss). The
    /// getter injection (rather than reading `std::env` directly) lets the unit test
    /// drive a `HashMap` closure with ZERO global-state mutation — so it is safe
    /// under parallel `cargo test`, unlike `set_var`/`remove_var`.
    ///
    /// Env-var → field mapping reuses the EXACT canonical names already used by the
    /// step drivers. Disambiguation: bare `QUORIDOR_GAMES`/`QUORIDOR_NSIMS` target
    /// the SELF-PLAY side (as in `gen_selfplay.rs`); the `QUORIDOR_EVAL_*` twins
    /// target the eval side. `QUORIDOR_CONFIG` is consumed by the `train_loop` bin
    /// (file-path selection), not here.
    pub fn apply_overrides_from(&mut self, get: impl Fn(&str) -> Option<String>) {
        if let Some(v) = get("QUORIDOR_SEED").and_then(|s| s.parse().ok()) {
            self.seed = v;
        }
        if let Some(v) = get("QUORIDOR_DEVICE") {
            // Raw string; `validate` catches a bad device rather than this setter.
            self.device = v;
        }
        if let Some(v) = get("QUORIDOR_ITERS").and_then(|s| s.parse().ok()) {
            self.iterations = v;
        }
        if let Some(v) = get("QUORIDOR_CHAMPION") {
            self.champion_path = v;
        }
        if let Some(v) = get("QUORIDOR_CHALLENGER") {
            self.challenger_path = v;
        }
        if let Some(v) = get("QUORIDOR_VARSTORE") {
            self.varstore_path = Some(v);
        }
        if let Some(v) = get("QUORIDOR_METRICS") {
            self.metrics_path = v;
        }
        if let Some(v) = get("QUORIDOR_GAMES").and_then(|s| s.parse().ok()) {
            self.games_per_iter = v;
        }
        if let Some(v) = get("QUORIDOR_NSIMS").and_then(|s| s.parse().ok()) {
            self.selfplay.n_sims = v;
        }
        if let Some(v) = get("QUORIDOR_MOVECAP").and_then(|s| s.parse().ok()) {
            self.move_cap = v;
        }
        if let Some(v) = get("QUORIDOR_SP_WORKERS").and_then(|s| s.parse().ok()) {
            self.selfplay_workers = v;
        }
        if let Some(v) = get("QUORIDOR_SP_COALESCE_US").and_then(|s| s.parse().ok()) {
            self.selfplay_coalesce_us = v;
        }
        if let Some(v) = get("QUORIDOR_SP_BATCH_L").and_then(|s| s.parse().ok()) {
            self.selfplay_batch_l = v;
        }
        if let Some(v) = get("QUORIDOR_TREE_REUSE").and_then(|s| s.parse().ok()) {
            self.selfplay_tree_reuse = v;
        }
        if let Some(v) = get("QUORIDOR_RACE").and_then(|s| s.parse().ok()) {
            // One knob drives BOTH the self-play and eval race shortcuts.
            self.selfplay_race_shortcut = v;
            self.eval.race_shortcut = v;
        }
        if let Some(v) = get("QUORIDOR_VALUE_DISCOUNT").and_then(|s| s.parse().ok()) {
            self.selfplay_value_discount = v;
        }
        if let Some(v) = get("QUORIDOR_FULL_SEARCH_PROB").and_then(|s| s.parse().ok()) {
            self.selfplay_full_search_prob = v;
        }
        if let Some(v) = get("QUORIDOR_CHEAP_SIMS").and_then(|s| s.parse().ok()) {
            self.selfplay_cheap_sims = v;
        }
        if let Some(v) = get("QUORIDOR_GATE_SPRT").and_then(|s| s.parse().ok()) {
            self.gating.sprt = v;
        }
        if let Some(v) = get("QUORIDOR_FPU").and_then(|s| s.parse().ok()) {
            self.selfplay_fpu = v;
        }
        if let Some(v) = get("QUORIDOR_FORCED_K").and_then(|s| s.parse().ok()) {
            self.selfplay_forced_k = v;
        }
        if let Some(v) = get("QUORIDOR_GUMBEL_M").and_then(|s| s.parse().ok()) {
            self.selfplay_gumbel_m = v;
        }
        if let Some(v) = get("QUORIDOR_ADAPTIVE_RESIGN").and_then(|s| s.parse().ok()) {
            self.adaptive_resign = v;
        }
        if let Some(v) = get("QUORIDOR_Q_MIX").and_then(|s| s.parse().ok()) {
            self.selfplay_q_mix = v;
        }
        if let Some(v) = get("QUORIDOR_OPENING_PLIES").and_then(|s| s.parse().ok()) {
            self.selfplay_opening_random_plies = v;
        }
        if let Some(v) = get("QUORIDOR_BUFFER").and_then(|s| s.parse().ok()) {
            self.buffer_capacity = v;
        }
        if let Some(v) = get("QUORIDOR_STEPS").and_then(|s| s.parse().ok()) {
            self.train_steps_per_iter = v;
        }
        if let Some(v) = get("QUORIDOR_BATCH").and_then(|s| s.parse().ok()) {
            self.batch_size = v;
        }
        if let Some(v) = get("QUORIDOR_MIRROR").and_then(|s| s.parse().ok()) {
            self.mirror_prob = v;
        }
        if let Some(v) = get("QUORIDOR_LR").and_then(|s| s.parse().ok()) {
            self.lr = v;
        }
        if let Some(v) = get("QUORIDOR_WD").and_then(|s| s.parse().ok()) {
            self.weight_decay = v;
        }
        if let Some(v) = get("QUORIDOR_EVAL_EVERY").and_then(|s| s.parse().ok()) {
            self.eval_every = v;
        }
        if let Some(v) = get("QUORIDOR_EVAL_GAMES").and_then(|s| s.parse().ok()) {
            self.eval.n_games = v;
        }
        if let Some(v) = get("QUORIDOR_EVAL_NSIMS").and_then(|s| s.parse().ok()) {
            self.eval.n_sims = v;
        }
        if let Some(v) = get("QUORIDOR_THRESHOLD").and_then(|s| s.parse().ok()) {
            self.gating.win_threshold = v;
        }
        if let Some(v) = get("QUORIDOR_EVAL_OPENING_BOOK") {
            self.eval_opening_book_path = v;
        }
        if let Some(v) = get("QUORIDOR_EVAL_OPENING_FILTER") {
            self.eval_opening_filter = v;
        }
    }

    // ---- (de)serialization: hand-rolled `key = value` --------------------- //

    /// Serialize to the canonical `key = value` text grammar (section banners +
    /// one line per leaf, in the canonical order shared with [`Self::from_kv_str`]).
    /// Round-trips: `from_kv_str(&to_kv_string(c)).unwrap() == c`, and is idempotent
    /// (`to_kv_string(&from_kv_str(&s).unwrap()) == s`).
    pub fn to_kv_string(&self) -> String {
        let varstore = match &self.varstore_path {
            Some(p) => p.clone(),
            None => "none".to_string(),
        };
        let grad_clip = match self.grad_clip_norm {
            Some(v) => format!("{v}"),
            None => "none".to_string(),
        };
        let mut s = String::new();

        s.push_str("# ---- run ----\n");
        s.push_str(&format!("seed = {}\n", self.seed));
        s.push_str(&format!("device = {}\n", self.device));
        s.push_str(&format!("iterations = {}\n", self.iterations));

        s.push_str("# ---- paths ----\n");
        s.push_str(&format!("champion_path = {}\n", self.champion_path));
        s.push_str(&format!("challenger_path = {}\n", self.challenger_path));
        s.push_str(&format!("varstore_path = {varstore}\n"));
        s.push_str(&format!("metrics_path = {}\n", self.metrics_path));

        s.push_str("# ---- self-play ----\n");
        s.push_str(&format!("games_per_iter = {}\n", self.games_per_iter));
        s.push_str(&format!("move_cap = {}\n", self.move_cap));
        s.push_str(&format!("use_root_noise = {}\n", self.use_root_noise));
        s.push_str(&format!("cap_scoring = {}\n", cap_scoring_token(self.cap_scoring)));
        s.push_str(&format!("selfplay.c_puct = {}\n", self.selfplay.c_puct));
        s.push_str(&format!("selfplay.n_sims = {}\n", self.selfplay.n_sims));
        s.push_str(&format!("selfplay.dirichlet_alpha = {}\n", self.selfplay.root_noise.alpha));
        s.push_str(&format!("selfplay.dirichlet_epsilon = {}\n", self.selfplay.root_noise.epsilon));
        s.push_str(&format!("selfplay.tau_init = {}\n", self.selfplay.temperature.tau_init));
        s.push_str(&format!("selfplay.tau_final = {}\n", self.selfplay.temperature.tau_final));
        s.push_str(&format!("selfplay.cutoff_moves = {}\n", self.selfplay.temperature.cutoff_moves));
        s.push_str(&format!("selfplay.resign_enabled = {}\n", self.selfplay.resign.enabled));
        s.push_str(&format!("selfplay.resign_threshold = {}\n", self.selfplay.resign.threshold));
        s.push_str(&format!(
            "selfplay.resign_playout_fraction = {}\n",
            self.selfplay.resign.playout_fraction
        ));
        s.push_str(&format!("selfplay.workers = {}\n", self.selfplay_workers));
        s.push_str(&format!("selfplay.coalesce_us = {}\n", self.selfplay_coalesce_us));
        s.push_str(&format!("selfplay.batch_l = {}\n", self.selfplay_batch_l));
        s.push_str(&format!("selfplay.tree_reuse = {}\n", self.selfplay_tree_reuse));
        s.push_str(&format!("selfplay.race_shortcut = {}\n", self.selfplay_race_shortcut));
        s.push_str(&format!("selfplay.value_discount = {}\n", self.selfplay_value_discount));

        s.push_str("# ---- buffer ----\n");
        s.push_str(&format!("buffer_capacity = {}\n", self.buffer_capacity));

        s.push_str("# ---- training ----\n");
        s.push_str(&format!("train.steps_per_iter = {}\n", self.train_steps_per_iter));
        s.push_str(&format!("train.batch_size = {}\n", self.batch_size));
        s.push_str(&format!("train.mirror_prob = {}\n", self.mirror_prob));
        s.push_str(&format!("train.lr = {}\n", self.lr));
        s.push_str(&format!("train.weight_decay = {}\n", self.weight_decay));
        s.push_str(&format!("train.aux_loss_weight = {}\n", self.aux_loss_weight));
        s.push_str(&format!("train.ema_decay = {}\n", self.ema_decay));
        s.push_str(&format!("train.policy_loss_weight = {}\n", self.policy_loss_weight));
        s.push_str(&format!("train.value_loss_weight = {}\n", self.value_loss_weight));
        s.push_str(&format!("train.grad_clip_norm = {grad_clip}\n"));
        s.push_str(&format!("train.optimizer = {}\n", optimizer_token(self.optimizer)));
        s.push_str(&format!("train.schedule = {}\n", schedule_token(self.schedule)));

        s.push_str("# ---- eval + gating ----\n");
        s.push_str(&format!("eval_every = {}\n", self.eval_every));
        s.push_str(&format!("eval.n_games = {}\n", self.eval.n_games));
        s.push_str(&format!("eval.n_sims = {}\n", self.eval.n_sims));
        s.push_str(&format!("eval.c_puct = {}\n", self.eval.c_puct));
        s.push_str(&format!("eval.tau_init = {}\n", self.eval.temperature.tau_init));
        s.push_str(&format!("eval.tau_final = {}\n", self.eval.temperature.tau_final));
        s.push_str(&format!("eval.cutoff_moves = {}\n", self.eval.temperature.cutoff_moves));
        s.push_str(&format!("eval.move_cap = {}\n", self.eval.move_cap));
        s.push_str(&format!("eval.race_shortcut = {}\n", self.eval.race_shortcut));
        s.push_str(&format!("gating.win_threshold = {}\n", self.gating.win_threshold));
        s.push_str(&format!("gating.min_games = {}\n", self.gating.min_games));

        s
    }

    /// Parse the `key = value` grammar, OVERLAYING parsed keys onto
    /// [`OrchestratorConfig::default`] (so a partial file is legal — omitted keys
    /// keep their default — and round-trip holds).
    ///
    /// Lexing (1-based line index): strip everything from the first `#` (full-line
    /// and trailing comments), trim; skip blank lines; split on the FIRST `=`. A
    /// line without `=`, an unknown key, or an unparseable value is a HARD `Err`
    /// citing the line number.
    pub fn from_kv_str(s: &str) -> Result<Self, String> {
        let mut cfg = OrchestratorConfig::default();
        for (idx, raw) in s.lines().enumerate() {
            let n = idx + 1;
            let line = match raw.find('#') {
                Some(p) => &raw[..p],
                None => raw,
            };
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let (k, v) = match line.split_once('=') {
                Some(kv) => kv,
                None => return Err(format!("line {n}: expected `key = value`")),
            };
            let key = k.trim();
            let value = v.trim();
            match key {
                "seed" => cfg.seed = parse_scalar(value, n, key)?,
                "device" => cfg.device = value.to_string(),
                "iterations" => cfg.iterations = parse_scalar(value, n, key)?,
                "champion_path" => cfg.champion_path = value.to_string(),
                "challenger_path" => cfg.challenger_path = value.to_string(),
                "varstore_path" => {
                    cfg.varstore_path = if value == "none" {
                        None
                    } else {
                        Some(value.to_string())
                    }
                }
                "metrics_path" => cfg.metrics_path = value.to_string(),
                "games_per_iter" => cfg.games_per_iter = parse_scalar(value, n, key)?,
                "move_cap" => cfg.move_cap = parse_scalar(value, n, key)?,
                "use_root_noise" => cfg.use_root_noise = parse_bool(value, n, key)?,
                "cap_scoring" => cfg.cap_scoring = parse_cap_scoring(value, n, key)?,
                "selfplay.c_puct" => cfg.selfplay.c_puct = parse_scalar(value, n, key)?,
                "selfplay.n_sims" => cfg.selfplay.n_sims = parse_scalar(value, n, key)?,
                "selfplay.dirichlet_alpha" => {
                    cfg.selfplay.root_noise.alpha = parse_scalar::<f32>(value, n, key)?
                }
                "selfplay.dirichlet_epsilon" => {
                    cfg.selfplay.root_noise.epsilon = parse_scalar::<f32>(value, n, key)?
                }
                "selfplay.tau_init" => {
                    cfg.selfplay.temperature.tau_init = parse_scalar(value, n, key)?
                }
                "selfplay.tau_final" => {
                    cfg.selfplay.temperature.tau_final = parse_scalar(value, n, key)?
                }
                "selfplay.cutoff_moves" => {
                    cfg.selfplay.temperature.cutoff_moves = parse_scalar(value, n, key)?
                }
                "selfplay.resign_enabled" => {
                    cfg.selfplay.resign.enabled = parse_bool(value, n, key)?
                }
                "selfplay.resign_threshold" => {
                    cfg.selfplay.resign.threshold = parse_scalar(value, n, key)?
                }
                "selfplay.resign_playout_fraction" => {
                    cfg.selfplay.resign.playout_fraction = parse_scalar(value, n, key)?
                }
                "selfplay.workers" => cfg.selfplay_workers = parse_scalar(value, n, key)?,
                "selfplay.coalesce_us" => cfg.selfplay_coalesce_us = parse_scalar(value, n, key)?,
                "selfplay.batch_l" => cfg.selfplay_batch_l = parse_scalar(value, n, key)?,
                "selfplay.tree_reuse" => cfg.selfplay_tree_reuse = parse_bool(value, n, key)?,
                "selfplay.race_shortcut" => {
                    cfg.selfplay_race_shortcut = parse_bool(value, n, key)?
                }
                "selfplay.value_discount" => {
                    cfg.selfplay_value_discount = parse_scalar(value, n, key)?
                }
                "selfplay.full_search_prob" => {
                    cfg.selfplay_full_search_prob = parse_scalar(value, n, key)?
                }
                "selfplay.cheap_sims" => cfg.selfplay_cheap_sims = parse_scalar(value, n, key)?,
                "selfplay.fpu_reduction" => cfg.selfplay_fpu = parse_scalar(value, n, key)?,
                "selfplay.forced_k" => cfg.selfplay_forced_k = parse_scalar(value, n, key)?,
                "selfplay.gumbel_m" => cfg.selfplay_gumbel_m = parse_scalar(value, n, key)?,
                "selfplay.adaptive_resign" => {
                    cfg.adaptive_resign = parse_scalar(value, n, key)?
                }
                "selfplay.q_mix" => cfg.selfplay_q_mix = parse_scalar(value, n, key)?,
                "selfplay.opening_random_plies" => {
                    cfg.selfplay_opening_random_plies = parse_scalar(value, n, key)?
                }
                "selfplay.opening_book_path" => {
                    cfg.selfplay_opening_book_path = value.to_string()
                }
                "selfplay.opening_book_prob" => {
                    cfg.selfplay_opening_book_prob = parse_scalar(value, n, key)?
                }
                "buffer_capacity" => cfg.buffer_capacity = parse_scalar(value, n, key)?,
                "train.steps_per_iter" => {
                    cfg.train_steps_per_iter = parse_scalar(value, n, key)?
                }
                "train.batch_size" => cfg.batch_size = parse_scalar(value, n, key)?,
                "train.mirror_prob" => cfg.mirror_prob = parse_scalar(value, n, key)?,
                "train.lr" => cfg.lr = parse_scalar(value, n, key)?,
                "train.weight_decay" => cfg.weight_decay = parse_scalar(value, n, key)?,
                "train.aux_loss_weight" => cfg.aux_loss_weight = parse_scalar(value, n, key)?,
                "train.ema_decay" => cfg.ema_decay = parse_scalar(value, n, key)?,
                "train.policy_loss_weight" => {
                    cfg.policy_loss_weight = parse_scalar(value, n, key)?
                }
                "train.value_loss_weight" => {
                    cfg.value_loss_weight = parse_scalar(value, n, key)?
                }
                "train.grad_clip_norm" => {
                    cfg.grad_clip_norm = if value == "none" {
                        None
                    } else {
                        Some(parse_scalar::<f64>(value, n, key)?)
                    }
                }
                "train.optimizer" => cfg.optimizer = parse_optimizer(value, n, key)?,
                "train.schedule" => cfg.schedule = parse_schedule(value, n, key)?,
                "eval_every" => cfg.eval_every = parse_scalar(value, n, key)?,
                "eval.n_games" => cfg.eval.n_games = parse_scalar(value, n, key)?,
                "eval.n_sims" => cfg.eval.n_sims = parse_scalar(value, n, key)?,
                "eval.c_puct" => cfg.eval.c_puct = parse_scalar(value, n, key)?,
                "eval.tau_init" => {
                    cfg.eval.temperature.tau_init = parse_scalar(value, n, key)?
                }
                "eval.tau_final" => {
                    cfg.eval.temperature.tau_final = parse_scalar(value, n, key)?
                }
                "eval.cutoff_moves" => {
                    cfg.eval.temperature.cutoff_moves = parse_scalar(value, n, key)?
                }
                "eval.move_cap" => cfg.eval.move_cap = parse_scalar(value, n, key)?,
                "eval.race_shortcut" => cfg.eval.race_shortcut = parse_bool(value, n, key)?,
                "gating.sprt" => cfg.gating.sprt = parse_scalar(value, n, key)?,
                "gating.win_threshold" => {
                    cfg.gating.win_threshold = parse_scalar(value, n, key)?
                }
                "gating.min_games" => cfg.gating.min_games = parse_scalar(value, n, key)?,
                // Opening-pair gating (parse-only, like the newer selfplay.* keys:
                // omitted from to_kv_string so legacy configs/events stay byte-stable).
                "eval.opening_book_path" => {
                    cfg.eval_opening_book_path = value.to_string()
                }
                "eval.opening_filter" => cfg.eval_opening_filter = value.to_string(),
                other => return Err(format!("line {n}: unknown key `{other}`")),
            }
        }
        Ok(cfg)
    }

    /// Read + parse a config file. `fs` errors are mapped to a `String` so the whole
    /// load path has the uniform `Result<_, String>` error of [`Self::from_kv_str`].
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        let text = std::fs::read_to_string(p)
            .map_err(|e| format!("cannot read config `{}`: {e}", p.display()))?;
        Self::from_kv_str(&text)
    }

    /// Write the config to `path` (creating parent directories), serialized via
    /// [`Self::to_kv_string`].
    pub fn write_file<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        let p = path.as_ref();
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(p, self.to_kv_string())
    }
}

// ---- value (de)serialization helpers (private, hand-rolled) --------------- //

/// Parse a value into any `FromStr` scalar, formatting a line-cited error on miss.
fn parse_scalar<T>(value: &str, line: usize, key: &str) -> Result<T, String>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    value
        .parse::<T>()
        .map_err(|e| format!("line {line}: cannot parse `{value}` for key `{key}`: {e}"))
}

/// Parse a boolean accepting `true|false|1|0` (emitted as `true|false`).
fn parse_bool(value: &str, line: usize, key: &str) -> Result<bool, String> {
    match value {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        _ => Err(format!(
            "line {line}: cannot parse `{value}` for key `{key}`: expected true|false|1|0"
        )),
    }
}

/// Parse a [`CapScoring`] token (`draw|goal_distance`).
fn parse_cap_scoring(value: &str, line: usize, key: &str) -> Result<CapScoring, String> {
    match value {
        "draw" => Ok(CapScoring::Draw),
        "goal_distance" => Ok(CapScoring::GoalDistance),
        _ => Err(format!(
            "line {line}: cannot parse `{value}` for key `{key}`: expected draw|goal_distance"
        )),
    }
}

/// Render a [`CapScoring`] token.
fn cap_scoring_token(c: CapScoring) -> &'static str {
    match c {
        CapScoring::Draw => "draw",
        CapScoring::GoalDistance => "goal_distance",
    }
}

/// Parse `adam | adamw | sgd:<momentum_f64>` into an [`OptKind`].
fn parse_optimizer(value: &str, line: usize, key: &str) -> Result<OptKind, String> {
    let err = |d: &str| format!("line {line}: cannot parse `{value}` for key `{key}`: {d}");
    let mut parts = value.splitn(2, ':');
    let head = parts.next().unwrap_or("");
    match head {
        "adam" => Ok(OptKind::Adam),
        "adamw" => Ok(OptKind::AdamW),
        "sgd" => {
            let m = parts
                .next()
                .ok_or_else(|| err("sgd requires a momentum, e.g. `sgd:0.9`"))?;
            let momentum = m
                .trim()
                .parse::<f64>()
                .map_err(|e| err(&format!("bad sgd momentum: {e}")))?;
            Ok(OptKind::Sgd { momentum })
        }
        _ => Err(err("expected adam|adamw|sgd:<momentum>")),
    }
}

/// Render an [`OptKind`] token.
fn optimizer_token(o: OptKind) -> String {
    match o {
        OptKind::Adam => "adam".to_string(),
        OptKind::AdamW => "adamw".to_string(),
        OptKind::Sgd { momentum } => format!("sgd:{momentum}"),
    }
}

/// Parse `constant | step:every=<usize>,gamma=<f64> | cosine:total=<usize>,min_lr=<f64>,warmup=<usize>`.
fn parse_schedule(value: &str, line: usize, key: &str) -> Result<LrSchedule, String> {
    let err = |d: &str| format!("line {line}: cannot parse `{value}` for key `{key}`: {d}");
    let mut parts = value.splitn(2, ':');
    let head = parts.next().unwrap_or("");
    match head {
        "constant" => Ok(LrSchedule::Constant),
        "step" => {
            let args = parts
                .next()
                .ok_or_else(|| err("step requires every=..,gamma=.."))?;
            let list = parse_kv_list(args);
            let every = get_arg(&list, "every")
                .ok_or_else(|| err("step missing `every`"))?
                .parse::<usize>()
                .map_err(|e| err(&format!("bad every: {e}")))?;
            let gamma = get_arg(&list, "gamma")
                .ok_or_else(|| err("step missing `gamma`"))?
                .parse::<f64>()
                .map_err(|e| err(&format!("bad gamma: {e}")))?;
            Ok(LrSchedule::StepDecay { every, gamma })
        }
        "cosine" => {
            let args = parts
                .next()
                .ok_or_else(|| err("cosine requires total=..,min_lr=..,warmup=.."))?;
            let list = parse_kv_list(args);
            let total_steps = get_arg(&list, "total")
                .ok_or_else(|| err("cosine missing `total`"))?
                .parse::<usize>()
                .map_err(|e| err(&format!("bad total: {e}")))?;
            let min_lr = get_arg(&list, "min_lr")
                .ok_or_else(|| err("cosine missing `min_lr`"))?
                .parse::<f64>()
                .map_err(|e| err(&format!("bad min_lr: {e}")))?;
            let warmup_steps = get_arg(&list, "warmup")
                .ok_or_else(|| err("cosine missing `warmup`"))?
                .parse::<usize>()
                .map_err(|e| err(&format!("bad warmup: {e}")))?;
            Ok(LrSchedule::Cosine {
                total_steps,
                min_lr,
                warmup_steps,
            })
        }
        _ => Err(err("expected constant|step:..|cosine:..")),
    }
}

/// Render an [`LrSchedule`] token.
fn schedule_token(s: LrSchedule) -> String {
    match s {
        LrSchedule::Constant => "constant".to_string(),
        LrSchedule::StepDecay { every, gamma } => format!("step:every={every},gamma={gamma}"),
        LrSchedule::Cosine {
            total_steps,
            min_lr,
            warmup_steps,
        } => format!("cosine:total={total_steps},min_lr={min_lr},warmup={warmup_steps}"),
    }
}

/// Split a `k=v,k=v` comma list into trimmed `(key, value)` pairs.
fn parse_kv_list(s: &str) -> Vec<(&str, &str)> {
    s.split(',')
        .filter_map(|kv| {
            let mut it = kv.splitn(2, '=');
            let k = it.next()?.trim();
            let v = it.next()?.trim();
            Some((k, v))
        })
        .collect()
}

/// Look up a key in a [`parse_kv_list`] result.
fn get_arg<'a>(list: &[(&'a str, &'a str)], key: &str) -> Option<&'a str> {
    list.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

// ====================================================================== //
// Per-iteration log + final summary.
// ====================================================================== //

/// One iteration's metrics, serialized as a JSONL line and echoed as a human one-
/// liner. Eval fields are `Option` (→ JSON `null`) on a non-eval iteration.
#[derive(Clone, Debug)]
pub struct IterationLog {
    /// 0-based iteration index.
    pub iter: usize,
    /// New self-play samples produced this iteration.
    pub samples_added: usize,
    /// Replay-buffer length AFTER this iteration's `extend` (post-eviction).
    pub buffer_len: usize,
    /// Mean self-play game length (plies) this iteration.
    pub mean_plies: f64,
    /// Trainer global step counter AFTER this iteration's training.
    pub train_step: usize,
    /// Mean combined (data) loss over this iteration's train epoch.
    pub mean_total: f64,
    /// Mean policy cross-entropy.
    pub mean_policy_ce: f64,
    /// Mean policy KL (`ce - target entropy`).
    pub mean_policy_kl: f64,
    /// Mean value MSE.
    pub mean_value_mse: f64,
    /// Mean learning rate applied this epoch.
    pub mean_lr: f64,
    /// Whether an eval/gate ran this iteration.
    pub did_eval: bool,
    /// Challenger win-rate (eval iters only).
    pub win_rate: Option<f64>,
    /// Implied Elo difference (challenger − champion) (eval iters only).
    pub elo_diff: Option<f64>,
    /// Promotion verdict (eval iters only).
    pub promoted: Option<bool>,
    /// Running cumulative champion Elo (sum of promoted Elo gains).
    pub champion_elo: f64,
    /// Wall-clock seconds this iteration's self-play phase took.
    pub selfplay_secs: f64,
    /// Self-play games per second this iteration (`games_per_iter / selfplay_secs`).
    pub games_per_sec: f64,
}

/// Aggregate summary of a completed [`run_training_loop`].
#[derive(Clone, Debug)]
pub struct LoopSummary {
    /// Iterations actually run (== `cfg.iterations`).
    pub iterations_run: usize,
    /// Number of promotions (champion replacements) over the run.
    pub promotions: usize,
    /// Running cumulative champion Elo at the end of the run.
    pub final_champion_elo: f64,
    /// Last epoch's mean combined (data) loss.
    pub final_loss: f64,
    /// Last iteration's mean self-play game length (plies).
    pub final_mean_game_length: f64,
    /// Total self-play samples produced over the whole run.
    pub total_samples: usize,
    /// The trainer's final global step counter.
    pub final_train_step: usize,
}

/// Format a finite `f64` at 6 dp, or `"null"` for non-finite (JSON has no NaN/inf).
fn jf(x: f64) -> String {
    if x.is_finite() {
        format!("{x:.6}")
    } else {
        "null".to_string()
    }
}

/// Append exactly one JSONL object (+ `'\n'`) for `log` to `path`, mirroring
/// `sample::write_samples`'s hand-rolled JSON. `Option`s render as
/// `null`/`true`/`false`/a number.
fn append_jsonl(path: &str, log: &IterationLog) -> std::io::Result<()> {
    let opt_f = |o: Option<f64>| match o {
        Some(v) => jf(v),
        None => "null".to_string(),
    };
    let opt_b = |o: Option<bool>| match o {
        Some(true) => "true".to_string(),
        Some(false) => "false".to_string(),
        None => "null".to_string(),
    };
    let line = format!(
        "{{\"iter\":{},\"samples_added\":{},\"buffer_len\":{},\"mean_game_length\":{},\
         \"train_step\":{},\"mean_total\":{},\"mean_policy_ce\":{},\"mean_policy_kl\":{},\
         \"mean_value_mse\":{},\"mean_lr\":{},\"did_eval\":{},\"win_rate\":{},\
         \"elo_diff\":{},\"promoted\":{},\"champion_elo\":{},\
         \"selfplay_secs\":{},\"games_per_sec\":{}}}\n",
        log.iter,
        log.samples_added,
        log.buffer_len,
        jf(log.mean_plies),
        log.train_step,
        jf(log.mean_total),
        jf(log.mean_policy_ce),
        jf(log.mean_policy_kl),
        jf(log.mean_value_mse),
        jf(log.mean_lr),
        log.did_eval,
        opt_f(log.win_rate),
        opt_f(log.elo_diff),
        opt_b(log.promoted),
        jf(log.champion_elo),
        jf(log.selfplay_secs),
        jf(log.games_per_sec),
    );
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    f.write_all(line.as_bytes())
}

/// Decompose a [`GameResult`] into the flat fields the `selfplay_game` event
/// carries: a stable result tag, the winning player (`None` on a cap), and the
/// P0-perspective cap score (`Some` only for a goal-distance cap).
fn result_fields(r: GameResult) -> (&'static str, Option<u8>, Option<f64>) {
    match r {
        GameResult::Win(w) => ("win", Some(w), None),
        GameResult::CapDraw => ("cap_draw", None, None),
        GameResult::CapGoalDistance { score_p0 } => {
            ("cap_goal_distance", None, Some(score_p0 as f64))
        }
    }
}

// ====================================================================== //
// The outer loop.
// ====================================================================== //

/// Run the full gated-AlphaZero loop described in the module docs and return a
/// [`LoopSummary`].
///
/// Lifecycle (see the module-level "gated-AlphaZero invariant" for the WHY):
/// 1. INIT (once): validate; resolve the device; load the FROZEN champion
///    [`TchEvaluator`] (`with_config` to pin the device deterministically,
///    `half = false`); load the ONE long-lived [`Trainer`]; allocate the
///    [`ReplayBuffer`]; derive three RNG streams; build the [`GameConfig`] once;
///    `create_dir_all` the metrics parent.
/// 2. EACH ITER: self-play with the frozen champion → extend the buffer → train the
///    continuous trainer → on an eval iteration, snapshot the trainer to the
///    challenger `.pt`, play the gate match (champion vs challenger), and on a
///    promotion `fs::copy` the challenger over the champion and reload the champion
///    evaluator. The eval-iteration `save_model` doubles as an intermediate checkpoint.
/// 3. LOG: append a JSONL record + print a human one-liner.
/// 4. FINAL (once, after the loop): unconditionally `save_model` the trainer to the
///    challenger `.pt` so the latest weights are always persisted even when the run
///    ends on a non-eval iteration (the eval cadence alone does not guarantee the
///    trailing trainer state reaches disk). This is the canonical final checkpoint.
///
/// Weight-dump directory for the sm121 custom CUDA engine (GB10 fast path),
/// relative to the repo-root cwd — the same location `select_evaluator` and the
/// engine harness use.
const SM121_DIR: &str = "python/artifacts/sm121";

/// Re-dump the sm121 engine's BN-folded weight blob from the CURRENT champion
/// checkpoint so the custom engine serves the same net torch would. Called at
/// init and after every promotion; returns `true` only when a FRESH dump
/// succeeded — on any failure the caller must fall back to the torch evaluator
/// for self-play (stale sm121 weights would silently generate data with an OLD
/// champion, which is worse than the slower torch path).
///
/// No-op (false) unless this build/box can actually use the engine: the
/// `nn-sm121` feature compiled in, a GB10 detected, and `QUORIDOR_ENGINE` not
/// forcing torch. The dump shells out to the Python exporter with
/// `PYTHONPATH=python` (the package is not pip-installed), mirroring the wandb
/// bridge spawn.
fn maybe_refresh_sm121_weights(champion: &str) -> bool {
    if !cfg!(feature = "nn-sm121") || !crate::nn::is_gb10() {
        return false;
    }
    if std::env::var("QUORIDOR_ENGINE").ok().as_deref() == Some("torch") {
        return false;
    }
    let python = std::env::var("QUORIDOR_PYTHON").unwrap_or_else(|_| "python3".to_string());
    let started = Instant::now();
    let out = std::process::Command::new(&python)
        .args([
            "python/export_sm121_weights.py",
            "--checkpoint",
            champion,
            "--out",
            SM121_DIR,
        ])
        .env("PYTHONPATH", "python")
        .output();
    match out {
        Ok(o) if o.status.success() => {
            println!(
                "sm121: refreshed engine weights from {champion} ({:.1}s)",
                started.elapsed().as_secs_f64()
            );
            true
        }
        Ok(o) => {
            eprintln!(
                "sm121: weight dump FAILED ({}) — self-play falls back to torch. stderr: {}",
                o.status,
                String::from_utf8_lossy(&o.stderr)
            );
            false
        }
        Err(e) => {
            eprintln!("sm121: failed to spawn `{python}`: {e} — self-play falls back to torch");
            false
        }
    }
}

/// Adapt one shard's samples to the RUN'S plane count before they enter the
/// replay window. The three shard-loading paths (farm ingest, retention-ring
/// preload, corpus anchor) all funnel through here so 16p legacy/farm data
/// keeps flowing into a 20p run:
///
/// * shard planes == run planes  → pass through untouched (byte-identical),
/// * 16p shard into a 20p run    → re-encode per sample
///   ([`crate::sample::samples_to_planes20`]: validated reconstruction +
///   `encode20`; drops-and-counts any sample failing bit-exact validation),
/// * 20p shard into a 16p run    → `Err` — REFUSED loudly (truncating the v20
///   planes would silently train on a different feature set).
///
/// Returns the adapted samples plus the dropped-count for logging.
fn adapt_shard_planes(
    samples: Vec<crate::Sample>,
    run_planes: usize,
    shard_label: &str,
) -> Result<(Vec<crate::Sample>, usize), String> {
    let Some(first) = samples.first() else {
        return Ok((samples, 0)); // empty shard: nothing to adapt
    };
    let shard_planes = first.planes();
    if shard_planes == run_planes {
        return Ok((samples, 0));
    }
    if shard_planes == 16 && run_planes == 20 {
        let n_in = samples.len();
        let (conv, dropped) = crate::sample::samples_to_planes20(samples);
        println!(
            "ingest: re-encoded 16p shard {shard_label} to 20p ({} samples{})",
            conv.len(),
            if dropped > 0 { format!(", {dropped} of {n_in} dropped (validation)") } else { String::new() }
        );
        return Ok((conv, dropped));
    }
    Err(format!(
        "shard {shard_label} is {shard_planes}-plane but the run is {run_planes}-plane — \
         refusing to ingest (a 20p→16p truncation would silently change the feature set)"
    ))
}

/// Ingest externally-generated self-play shards from `<ingest_dir>/ready/` into
/// `buffer` (distributed-farm data path — see the call site). A shard is a
/// subdirectory of `selfplay_*.bin` blobs (as written by `gen_selfplay` /
/// [`crate::write_samples`] with prefix `"selfplay"`) that a remote generator marks
/// COMPLETE by touching a `DONE` file LAST — after every blob has fully landed — so
/// the trainer never reads a half-transferred shard. Ready shards are read in sorted
/// order (determinism), adapted to the run's plane count ([`adapt_shard_planes`]:
/// 16p shards are re-encoded on ingest when the run is 20p; a 20p shard in a 16p
/// run is refused loudly and left in place), pushed to `buffer`, then removed. A
/// read error leaves the shard in place (retried next iter) rather than losing
/// data. Returns `(shards_ingested, samples_ingested)`; a missing/empty `ready/`
/// dir is `(0, 0)`.
fn ingest_ready_shards(
    ingest_dir: &str,
    buffer: &mut ReplayBuffer,
    run_planes: usize,
) -> (usize, usize) {
    let ready = Path::new(ingest_dir).join("ready");
    let entries = match std::fs::read_dir(&ready) {
        Ok(e) => e,
        Err(_) => return (0, 0), // not created yet / nothing to ingest
    };
    let mut dirs: Vec<std::path::PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir() && p.join("DONE").is_file())
        .collect();
    // ARRIVAL (mtime) order, name as tiebreak — NOT lexicographic (data_audit
    // finding 4: every `deepwin_*` sorts before every `spark2_*`, so a backlog
    // ingest under a FIFO buffer evicted 100% of the deep-search corpus).
    dirs.sort_by(|a, b| shard_mtime(a).cmp(&shard_mtime(b)).then_with(|| a.cmp(b)));
    let mut shards = 0usize;
    let mut samples = 0usize;
    for d in dirs {
        match crate::read_samples(&d, "selfplay") {
            Ok(s) => {
                let label = d.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                let s = match adapt_shard_planes(s, run_planes, &label) {
                    Ok((s, _dropped)) => s,
                    Err(e) => {
                        // REFUSED (plane mismatch the trainer cannot convert):
                        // leave the shard in ready/ so no data is lost; it will
                        // be re-reported (loudly) every iteration until the
                        // operator resolves the run/farm planes split.
                        eprintln!("ingest: REFUSED shard {} — {e}", d.display());
                        continue;
                    }
                };
                samples += s.len();
                shards += 1;
                buffer.extend(s);
                // RETENTION (KataGo-style persistent window): folded shards move
                // to <ingest>/done/ instead of being deleted, so a restart can
                // pre-fill the buffer with recent history instead of starting
                // from an empty window dominated by the fresh challenger's own
                // games (the measured data-follows-trainer spiral seed).
                let done = Path::new(ingest_dir).join("done");
                let _ = std::fs::create_dir_all(&done);
                let name = d.file_name().map(|n| n.to_owned()).unwrap_or_default();
                if std::fs::rename(&d, done.join(&name)).is_err() {
                    let _ = std::fs::remove_dir_all(&d); // cross-device fallback
                }
            }
            Err(e) => {
                eprintln!("ingest: skip shard {} (read failed: {e}); will retry", d.display());
            }
        }
    }
    // Cap the retention ring (newest ~400 shards ≈ several hundred k samples).
    if shards > 0 {
        let done = Path::new(ingest_dir).join("done");
        if let Ok(rd) = std::fs::read_dir(&done) {
            let mut kept: Vec<_> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
            kept.sort_by(|a, b| shard_mtime(a).cmp(&shard_mtime(b)).then_with(|| a.cmp(b)));
            let is_deep: Vec<bool> = kept
                .iter()
                .map(|p| {
                    p.file_name()
                        .map(|n| n.to_string_lossy().starts_with("deepwin"))
                        .unwrap_or(false)
                })
                .collect();
            for i in plan_ring_evictions(&is_deep, 400) {
                let _ = std::fs::remove_dir_all(&kept[i]);
            }
        }
    }
    (shards, samples)
}

/// Completion time of a shard dir: the `DONE` marker's mtime (touched LAST by
/// every shipper), falling back to the dir's own mtime. Shard names interleave
/// generators lexicographically (`deepwin_*` < `spark2_*`), so name order is
/// NOT arrival order — this is the ingest/retention sort key.
fn shard_mtime(p: &Path) -> std::time::SystemTime {
    std::fs::metadata(p.join("DONE"))
        .and_then(|m| m.modified())
        .or_else(|_| std::fs::metadata(p).and_then(|m| m.modified()))
        .unwrap_or(std::time::SystemTime::UNIX_EPOCH)
}

/// Which retention-ring entries to delete, given the ring OLDEST-FIRST and a
/// per-entry deep-generator flag. Deletes oldest-first down to `cap`, but
/// NEVER takes the deep-generator share below 25% of the remaining ring
/// (data_audit finding 4: the ring deleted 94/94 deepwin dirs, 34 newer than
/// the oldest kept spark2 shard). When the floor binds, the next-oldest
/// non-deep entries are deleted instead; the ring may then exceed `cap`
/// slightly — the floor wins over the cap.
fn plan_ring_evictions(is_deep_oldest_first: &[bool], cap: usize) -> Vec<usize> {
    let mut total = is_deep_oldest_first.len();
    let mut deep = is_deep_oldest_first.iter().filter(|&&d| d).count();
    let mut excess = total.saturating_sub(cap);
    let mut out = Vec::new();
    for (i, &d) in is_deep_oldest_first.iter().enumerate() {
        if excess == 0 {
            break;
        }
        // Floor: after deleting a deep shard, deep' >= 25% of total' must
        // still hold (deep-1 >= (total-1)/4  <=>  4*(deep-1) >= total-1).
        if d && total > 1 && 4 * (deep - 1) < total - 1 {
            continue; // skip this deepwin dir; trim newer non-deep instead
        }
        out.push(i);
        if d {
            deep -= 1;
        }
        total -= 1;
        excess -= 1;
    }
    out
}

/// Pre-fill `buffer` from the retention ring (`<ingest>/done/`, newest shards
/// first, loaded in chronological order) up to `max_samples`. Returns the count
/// loaded. Gives a RESTARTED trainer the same protection a long-running
/// KataGo/Lc0 window has: early training draws from many recent nets' games
/// instead of only the fresh challenger's own output.
fn preload_recent_window(
    ingest_dir: &str,
    buffer: &mut ReplayBuffer,
    max_samples: usize,
    run_planes: usize,
) -> usize {
    let done = Path::new(ingest_dir).join("done");
    let Ok(rd) = std::fs::read_dir(&done) else {
        return 0;
    };
    let mut dirs: Vec<_> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    // Arrival (mtime) order — generator prefixes interleave lexicographically,
    // so a name sort is NOT chronological across generators (data_audit #4).
    dirs.sort_by(|a, b| shard_mtime(a).cmp(&shard_mtime(b)).then_with(|| a.cmp(b)));
    // Walk from the newest backwards until the budget is met, then load the
    // selected suffix in chronological order (FIFO buffer: oldest first).
    let mut chosen: Vec<&std::path::PathBuf> = Vec::new();
    let mut budget = 0usize;
    for d in dirs.iter().rev() {
        if budget >= max_samples {
            break;
        }
        // players.bin is 1 byte/sample: an exact, PLANES-INDEPENDENT count
        // without a full read (states.bin stride differs between 16p and 20p).
        let n = std::fs::metadata(d.join("selfplay_players.bin"))
            .map(|m| m.len() as usize)
            .unwrap_or(0);
        budget += n;
        chosen.push(d);
    }
    chosen.reverse();
    let mut loaded = 0usize;
    for d in chosen {
        if let Ok(s) = crate::read_samples(d, "selfplay") {
            let label = d.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            match adapt_shard_planes(s, run_planes, &label) {
                Ok((s, _)) => {
                    loaded += s.len();
                    buffer.extend(s);
                }
                Err(e) => eprintln!("window preload: skip shard {} — {e}", d.display()),
            }
        }
    }
    loaded
}

/// Load up to `buf.capacity()` supervised-corpus samples from `dir` — a directory
/// of shard SUBDIRECTORIES each holding `selfplay_*.bin` — into `buf`, shard order
/// shuffled by `seed` so a capacity-bounded load samples ACROSS sources (ours +
/// external) rather than the first alphabetical shards. Returns the buffered count.
/// Best-effort: an unreadable/missing dir returns 0; unreadable shards are skipped.
/// Backs the CORPUS ANCHOR (anti-forgetting) load in [`run_training_loop`].
/// Shards are adapted to the run's plane count like every other data source
/// (16p corpus into a 20p run re-encodes; a 20p corpus into a 16p run is
/// skipped loudly).
fn load_corpus_into(dir: &str, buf: &mut ReplayBuffer, seed: u64, run_planes: usize) -> usize {
    let rd = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(_) => return 0,
    };
    let mut shards: Vec<std::path::PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    // Deterministic Fisher-Yates so the cap-bounded subset spans the corpus.
    let mut rng = Rng::new(seed ^ 0xA11C_0C0A);
    for i in (1..shards.len()).rev() {
        let j = rng.below((i + 1) as u32) as usize;
        shards.swap(i, j);
    }
    for d in shards {
        if buf.len() >= buf.capacity() {
            break;
        }
        if let Ok(s) = crate::read_samples(&d, "selfplay") {
            let label = d.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            match adapt_shard_planes(s, run_planes, &label) {
                Ok((s, _)) => buf.extend(s), // FIFO-caps at buf.capacity()
                Err(e) => eprintln!("anchor: skip shard {} — {e}", d.display()),
            }
        }
    }
    buf.len()
}

/// Append every row of `src` onto `dst` in place (flat Vec fields + the size),
/// used to fuse a live-buffer minibatch with an anchor minibatch.
fn concat_batch_into(dst: &mut crate::replay::Batch, mut src: crate::replay::Batch) {
    dst.size += src.size;
    dst.states.append(&mut src.states);
    dst.policies.append(&mut src.policies);
    dst.values.append(&mut src.values);
    dst.players.append(&mut src.players);
    dst.aux.append(&mut src.aux);
}

/// Like [`Trainer::train_epoch_cb`] but every minibatch is `(1 - frac)` live
/// self-play rows + `frac` frozen-corpus ANCHOR rows (both mirror-augmented). The
/// constant anchor re-injects the supervised/external signal each step so a
/// warm-started net cannot drift below its pretrained optimum (the prod4
/// warm-start-regression fix). `frac` is clamped so at least one live AND one
/// anchor row are drawn. Determinism is intentionally its OWN stream (two draws per
/// step) — this is a distinct training mode, not required to match the un-anchored
/// byte sequence.
#[allow(clippy::too_many_arguments)]
fn train_epoch_anchored(
    trainer: &mut Trainer,
    live: &ReplayBuffer,
    anchor: &ReplayBuffer,
    frac: f64,
    batches: usize,
    batch_size: usize,
    mirror_prob: f64,
    rng: &mut Rng,
    on_step: &mut dyn FnMut(&crate::train::StepLosses, usize),
) -> EpochStats {
    let n_anchor = (((batch_size as f64) * frac).round() as usize)
        .clamp(1, batch_size.saturating_sub(1).max(1));
    let n_live = batch_size - n_anchor;
    let (mut s_total, mut s_ce, mut s_kl, mut s_mse, mut s_lr) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for _ in 0..batches {
        let mut batch = live.sample_batch(n_live, mirror_prob, rng);
        let anc = anchor.sample_batch(n_anchor, mirror_prob, rng);
        concat_batch_into(&mut batch, anc);
        let l = trainer.train_step(&batch);
        on_step(&l, trainer.step());
        s_total += l.total;
        s_ce += l.policy_ce;
        s_kl += l.policy_kl;
        s_mse += l.value_mse;
        s_lr += l.lr;
    }
    let n = batches.max(1) as f64;
    EpochStats {
        mean_total: s_total / n,
        mean_policy_ce: s_ce / n,
        mean_policy_kl: s_kl / n,
        mean_value_mse: s_mse / n,
        mean_lr: s_lr / n,
        n_batches: batches,
    }
}

/// Errors with [`tch::TchError`]: a `validate` failure surfaces as
/// [`TchError::Torch`]; net-load/save and `fs::copy` I/O errors propagate (the
/// latter via `TchError`'s `From<io::Error>`).
pub fn run_training_loop(cfg: &OrchestratorConfig) -> Result<LoopSummary, TchError> {
    // ---- INIT (once) ------------------------------------------------------- //
    cfg.validate().map_err(TchError::Torch)?;
    let device = cfg.device();
    // RUN-LEVEL plane count (QUORIDOR_PLANES: 16 classic | 20 v20), read ONCE
    // and threaded to every data path — trainer reshape (TrainConfig.planes),
    // self-play recording (GameConfig.record_planes), and shard ingest
    // adaptation. Evaluators keep their own per-instance handling.
    let run_planes = crate::planes_from_env();
    if run_planes != crate::PLANES {
        println!(
            "run planes = {run_planes} (v20 wall-saliency): recording {run_planes}p samples; \
             16p ingest shards will be re-encoded on ingest"
        );
    }

    // Fail fast if the champion net can't load (the per-iter self-play server and
    // the eval servers all reload it from champion_path on demand — since the
    // parallel batched eval landed there is no long-lived in-memory champion
    // evaluator to keep in sync; the DISK file is the single source of truth).
    drop(TchEvaluator::with_config(&cfg.champion_path, device, false)?);

    // sm121 fast path (GB10 only): dump the champion's weights for the custom
    // CUDA engine. `sm121_ready` gates the self-play evaluator selection each
    // iter and is refreshed on every promotion (stale-weight protection). The
    // eval/gate matches ALWAYS run on the torch reference path regardless.
    let mut sm121_ready = maybe_refresh_sm121_weights(&cfg.champion_path);

    // The single long-lived trainer: trains continuously, never reloaded/reset, and
    // keeps its weights + optimizer state + step counter across every iteration
    // regardless of the gate verdict.
    let mut trainer = Trainer::load(&cfg.champion_path, cfg.build_train_config())?;
    // WEIGHT-STATE RESUME (KataGo/Lc0 lesson: never reset the trainer): when a
    // varstore snapshot exists, restore the live trainer weights from it instead
    // of restarting from the champion — a fresh-Adam-on-champion restart is the
    // warm-start shock that seeded the measured post-restart spiral. (tch cannot
    // persist Adam moments/step, so this is weights-only resume; the varstore is
    // saved on every eval iteration.)
    if let Some(vs) = &cfg.varstore_path {
        if Path::new(vs).exists() {
            match trainer.load_varstore(vs) {
                Ok(()) => println!("trainer weights RESUMED from {vs} (not reset to champion)"),
                Err(e) => eprintln!("varstore resume failed ({e}) — fresh from champion"),
            }
        }
    }

    let mut buffer = ReplayBuffer::new(cfg.buffer_capacity); // validate => capacity > 0
    // WINDOW PRELOAD (KataGo/Lc0 lesson: the replay window survives restarts):
    // pre-fill from the ingest retention ring so early post-restart training
    // draws from many recent nets' games, diluting the fresh challenger's own
    // output instead of training on it exclusively.
    if let Ok(dir) = std::env::var("QUORIDOR_INGEST_DIR") {
        let n = preload_recent_window(&dir, &mut buffer, cfg.buffer_capacity / 2, run_planes);
        if n > 0 {
            println!("window preload: {n} samples from {dir}/done");
        }
    }

    // ---- CORPUS ANCHOR (anti-forgetting) — env-gated, default OFF ---------- //
    // A strong corpus-pretrained champion trained on PURE self-play drifts BELOW
    // its pretrained optimum: self-play targets are weaker than the supervised
    // corpus and nothing re-anchors the net (the prod4 diagnosis). Mixing a small
    // CONSTANT fraction of frozen corpus rows into every minibatch re-injects that
    // external signal (KataGo "keep old data in the window"). This is NOT the 50%
    // dripper that oscillated the loss — ~10% is a gentle regularizer.
    //   QUORIDOR_ANCHOR_FRAC    per-batch corpus fraction, 0..0.9 (default 0 = OFF)
    //   QUORIDOR_ANCHOR_CORPUS  dir of shard subdirs (required when FRAC > 0)
    //   QUORIDOR_ANCHOR_MAX     cap on anchor samples held in RAM (default 200000)
    let anchor_frac = std::env::var("QUORIDOR_ANCHOR_FRAC")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0)
        .clamp(0.0, 0.9);
    let anchor_buffer: Option<ReplayBuffer> = if anchor_frac > 0.0 {
        match std::env::var("QUORIDOR_ANCHOR_CORPUS") {
            Ok(dir) if !dir.is_empty() => {
                let cap = std::env::var("QUORIDOR_ANCHOR_MAX")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(200_000)
                    .max(1);
                let mut ab = ReplayBuffer::new(cap);
                let n = load_corpus_into(&dir, &mut ab, cfg.seed, run_planes);
                if n == 0 {
                    eprintln!("anchor: corpus dir '{dir}' yielded 0 samples — ANCHOR DISABLED");
                    None
                } else {
                    println!(
                        "anchor: {n} corpus samples from '{dir}' (frac {anchor_frac:.2}, cap {cap}) — anti-forgetting ON"
                    );
                    Some(ab)
                }
            }
            _ => {
                eprintln!(
                    "anchor: QUORIDOR_ANCHOR_FRAC>0 but QUORIDOR_ANCHOR_CORPUS unset — ANCHOR DISABLED"
                );
                None
            }
        }
    } else {
        None
    };

    // Three independent streams so self-play length can never desync eval (see docs).
    // Self-play now uses per-game seeding (see the parallel block below) rather than
    // one shared stream, so workers=1 and workers=K produce identical data.
    let mut train_rng = Rng::new(cfg.seed ^ 0x7A1A_0002);
    let mut eval_rng = Rng::new(cfg.seed ^ 0xE7A1_0003);

    // OPENING-PAIR GATING: load the eval opening book ONCE (path constant across
    // the run) and replay it into distinct start positions. Empty path — or a
    // load failure / a book yielding zero clean starts — leaves the vector empty,
    // which every downstream consumer treats as the byte-identical legacy
    // start-position gate.
    let eval_starts: Vec<crate::GameState> = if cfg.eval_opening_book_path.is_empty() {
        Vec::new()
    } else {
        match crate::selfgame::load_opening_book(&cfg.eval_opening_book_path) {
            Ok(book) => {
                let starts = crate::opening_starts(&book);
                eprintln!(
                    "eval opening book: {} distinct starts from {} lines ({})",
                    starts.len(),
                    book.len(),
                    cfg.eval_opening_book_path
                );
                if starts.is_empty() {
                    eprintln!("eval opening book yielded NO clean starts — legacy start-pos gating");
                }
                starts
            }
            Err(e) => {
                eprintln!(
                    "eval opening book load FAILED ({}): {e} — legacy start-pos gating",
                    cfg.eval_opening_book_path
                );
                Vec::new()
            }
        }
    };

    // GameConfig is not Copy/Clone; build once (champion frozen, params constant).
    let mut game_cfg = cfg.build_game_config();
    // Adaptive resign controller state: decayed holdout/false-positive counters
    // (recent games dominate) driving the live threshold.
    let mut resign_threshold = game_cfg.params.resign.threshold;
    let mut ar_holdouts = 0.0f64;
    let mut ar_fps = 0.0f64;

    // ---- DATA-FOLLOWS-TRAINER (env-gated, default OFF) --------------------- //
    // QUORIDOR_DATA_NET=trainer flips the self-play data generator from the
    // FROZEN champion to the trainer's own EMA snapshot (challenger_path,
    // rewritten every eval iter). This is the modern-AZ design (final-AZ /
    // KataGo / Lc0 self-play the LATEST net): small per-generation gains
    // compound through the DATA instead of having to clear the whole promotion
    // gate in one jump. The champion is demoted from data-gatekeeper to
    // reference opponent + deployment artifact + ROLLBACK anchor:
    //   QUORIDOR_ROLLBACK_ELO    (default -100) eval elo_diff below this counts
    //   QUORIDOR_ROLLBACK_EVALS  (default 3) consecutive bad evals -> reload the
    //                            trainer from champion_path (emergency brake;
    //                            optimizer/EMA/step reset — should ~never fire).
    let data_follows_trainer =
        std::env::var("QUORIDOR_DATA_NET").ok().as_deref() == Some("trainer");
    let rollback_elo = std::env::var("QUORIDOR_ROLLBACK_ELO")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(-100.0);
    let rollback_evals = std::env::var("QUORIDOR_ROLLBACK_EVALS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(3)
        .max(1);
    let mut rollback_bad_evals = 0usize;
    if data_follows_trainer {
        // Seed challenger_path NOW so iters before the first eval have a data
        // net (EMA shadow is empty at step 0, so this saves the live weights —
        // an exact champion clone).
        trainer.save_model(&cfg.challenger_path)?;
        println!(
            "data net = TRAINER (EMA snapshot at {}, refreshed each eval iter; \
             champion is reference/rollback anchor, rollback at elo<{} x{} evals)",
            cfg.challenger_path, rollback_elo, rollback_evals
        );
    }

    let mut champion_elo = 0.0f64;
    let mut promotions = 0usize;
    let mut total_samples = 0usize;
    let mut last_mean_total = 0.0f64;
    let mut last_mean_plies = 0.0f64;

    // Ensure the metrics parent exists once up front.
    if let Some(parent) = Path::new(&cfg.metrics_path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    // ---- WANDB EVENT STREAM (env-driven; NullSink + no-op when disabled) ---- //
    // The sink and the optional Python bridge are constructed from QUORIDOR_EVENTS
    // / QUORIDOR_WANDB only — the OrchestratorConfig KV surface is deliberately
    // untouched. `run_start` dumps the full resolved config so the bridge can seed
    // `wandb.config` for exact reproducibility.
    let (sink, events_path) = crate::event::make_sink();
    let bridge = match &events_path {
        Some(p) => crate::event::spawn_bridge_if_enabled(p),
        None => None,
    };
    if sink.enabled() {
        sink.emit(
            EventBuilder::new("run_start")
                .s("provenance", "run_training_loop")
                .usize_("iterations", cfg.iterations)
                .usize_("games_per_iter", cfg.games_per_iter as usize)
                .usize_("train_steps_per_iter", cfg.train_steps_per_iter)
                .usize_("batch_size", cfg.batch_size)
                .usize_("buffer_capacity", cfg.buffer_capacity)
                .usize_("eval_every", cfg.eval_every)
                .usize_("selfplay_workers", cfg.selfplay_workers)
                .uint("selfplay_coalesce_us", cfg.selfplay_coalesce_us)
                .s("device", &cfg.device)
                .uint("seed", cfg.seed)
                .s("config_kv", &cfg.to_kv_string()),
        );
        sink.flush();
    }

    // ---- EACH ITER --------------------------------------------------------- //
    for i in 0..cfg.iterations {
        let iter_start = Instant::now();
        // 1. SELF-PLAY with the FROZEN champion via K parallel workers sharing one
        //    BatchingServer (Phase 5.3). Per-iteration base seed is deterministic
        //    and independent of worker count, so the produced samples are identical
        //    whether run with 1 or K workers on CPU/fp32.
        let iter_base = (cfg.seed ^ 0x5E1F_0001)
            .wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        // With within-tree batching each of the `workers` games emits a `batch_l`-wide
        // wave, so the server must hold `workers × batch_l` leaves per forward
        // (batch_l == 1 => one leaf per concurrent game, the legacy single-leaf path).
        let batch_l = cfg.selfplay_batch_l.max(1);
        let b_max = cfg.selfplay_workers.max(1) * batch_l;
        // Load the self-play evaluator fresh from champion_path each iter so a
        // promotion (which overwrites champion_path on disk) is picked up; the
        // server OWNS it. When the sm121 engine weights are fresh, select the
        // custom-engine path (select_evaluator auto-picks sm121 on GB10 and falls
        // back to torch on any create failure); otherwise the torch reference.
        //
        // QUORIDOR_BACKEND=trt (+ QUORIDOR_TRT_ENGINE=<path.plan>) routes ONLY
        // this self-play inference through the TensorRT backend (docs/
        // trt_probe.md); training + the eval gate stay on tch unconditionally.
        // The evaluator (and thus the plan) is re-created here EVERY iteration,
        // so an external champion watcher that rebuilds the acceptance-gated
        // plan on promotion (runs/farm/build_trt_engine.sh) is a PREREQUISITE
        // for enabling this on a trainer box — otherwise a promotion would
        // leave self-play on the stale pre-promotion engine. Any create failure
        // falls back to the paths below.
        // DATA-FOLLOWS-TRAINER: the data net is the trainer's EMA snapshot
        // (challenger_path) instead of the frozen champion. On the TRT path the
        // plan comes from QUORIDOR_TRT_SELFPLAY_ENGINE (a watcher rebuilds it
        // from challenger.pt on every eval-iter refresh); tch/sm121 fall back
        // to loading the snapshot .pt directly.
        let data_net_path: &str = if data_follows_trainer {
            &cfg.challenger_path
        } else {
            &cfg.champion_path
        };
        let server = if let Some(trt_ev) = crate::parallel::trt_backend_from_env(b_max) {
            BatchingServer::new(trt_ev, Duration::from_micros(cfg.selfplay_coalesce_us))
        } else if sm121_ready {
            BatchingServer::new(
                crate::parallel::select_evaluator(data_net_path, SM121_DIR, b_max),
                Duration::from_micros(cfg.selfplay_coalesce_us),
            )
        } else {
            let sp_ev =
                TchEvaluator::with_config_capacity(data_net_path, device, false, b_max)?;
            BatchingServer::new(sp_ev, Duration::from_micros(cfg.selfplay_coalesce_us))
        };
        let sp_start = Instant::now();
        let outcomes = run_parallel_selfplay(
            &server,
            cfg.games_per_iter,
            iter_base,
            &game_cfg,
            ParallelSelfPlay {
                k_workers: cfg.selfplay_workers,
                batch_l,
                n_vl: 1,
                fpu_reduction: if cfg.selfplay_fpu >= 0.0 { cfg.selfplay_fpu } else { f32::NAN },
            },
        );
        let selfplay_secs = sp_start.elapsed().as_secs_f64();
        // Read the batching-server throughput counters BEFORE dropping it (drop
        // joins the worker thread and the accessors are then gone).
        let positions = server.positions();
        let batches = server.batches();
        drop(server);

        let mut collected = Vec::new();
        let mut plies_sum = 0u64;
        let mut wins_p0 = 0u64; // games P0 won -> win_p0_fraction
        let mut cap_games = 0u64; // games that hit the move cap (either cap variant)
        // `outcomes` is in game-index order (parallel.rs sorts post-join), so
        // per-game events are emitted deterministically regardless of worker count.
        let mut iter_holdouts = 0u32;
        let mut iter_fps = 0u32;
        for (game_idx, g) in outcomes.into_iter().enumerate() {
            if let Some(fp) = g.resign_fp {
                iter_holdouts += 1;
                if fp {
                    iter_fps += 1;
                }
            }
            plies_sum += g.plies as u64;
            let (result_tag, winner, cap_score) = result_fields(g.result);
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
                        .usize_("iter", i)
                        .usize_("game_idx", game_idx)
                        .uint("seed", game_seed(iter_base, game_idx as u32))
                        .uint("plies", g.plies as u64)
                        .s("result", result_tag)
                        .opt_f("winner", winner.map(|w| w as f64))
                        .usize_("n_samples", n_samples)
                        .opt_f("cap_score_p0", cap_score)
                        .f("mean_value", mean_value),
                );
            }
            collected.extend(g.samples);
        }
        let samples_added = collected.len();

        // Adaptive resign threshold (KataGo-style): keep the measured holdout
        // false-positive rate in a safe band by nudging the live threshold.
        // Decayed counters weight recent champions; only acts on >= 20 recent
        // holdouts. Tighter (less negative) = earlier resigns = cheaper games;
        // the FP band caps how many won games get thrown.
        if cfg.adaptive_resign {
            ar_holdouts = 0.9 * ar_holdouts + iter_holdouts as f64;
            ar_fps = 0.9 * ar_fps + iter_fps as f64;
            if ar_holdouts >= 20.0 {
                let fp_rate = ar_fps / ar_holdouts;
                let old_t = resign_threshold;
                if fp_rate > 0.03 {
                    resign_threshold = (resign_threshold - 0.02).max(-0.95);
                } else if fp_rate < 0.005 {
                    resign_threshold = (resign_threshold + 0.01).min(-0.60);
                }
                if resign_threshold != old_t {
                    game_cfg.params.resign.threshold = resign_threshold;
                }
                if sink.enabled() {
                    sink.emit(
                        EventBuilder::new("adaptive_resign")
                            .usize_("iter", i)
                            .f("resign_fp_rate", fp_rate)
                            .f("resign_threshold", resign_threshold)
                            .f("holdout_window", ar_holdouts),
                    );
                }
            }
        }
        total_samples += samples_added;
        let mean_plies = plies_sum as f64 / cfg.games_per_iter.max(1) as f64;
        let games_per_sec = cfg.games_per_iter as f64 / selfplay_secs.max(1e-9);
        let games_played = cfg.games_per_iter as f64;
        let win_p0_fraction = wins_p0 as f64 / games_played.max(1.0);
        let cap_game_fraction = cap_games as f64 / games_played.max(1.0);
        let mean_batch = if batches == 0 { 0.0 } else { positions as f64 / batches as f64 };
        let positions_per_sec = positions as f64 / selfplay_secs.max(1e-9);

        if sink.enabled() {
            sink.emit(
                EventBuilder::new("selfplay_phase")
                    .usize_("iter", i)
                    .usize_("samples_added", samples_added)
                    .usize_("games_played", cfg.games_per_iter as usize)
                    .f("mean_plies", mean_plies)
                    .uint("plies_sum", plies_sum)
                    .f("selfplay_secs", selfplay_secs)
                    .f("games_per_sec", games_per_sec)
                    .uint("positions", positions)
                    .uint("batches", batches)
                    .f("mean_batch", mean_batch)
                    .f("positions_per_sec", positions_per_sec)
                    .f("win_p0_fraction", win_p0_fraction)
                    .f("cap_game_fraction", cap_game_fraction)
                    .usize_("selfplay_workers", cfg.selfplay_workers)
                    .uint("coalesce_us", cfg.selfplay_coalesce_us),
            );
        }

        // 2. BUFFER (FIFO eviction at capacity).
        let buffer_prev_len = buffer.len();
        buffer.extend(collected);

        // 2b. INGEST external self-play shards (distributed farm; env-driven, opt-in).
        //     `QUORIDOR_INGEST_DIR=<dir>` makes remote generators (e.g. this project's
        //     other GPU boxes running `gen_selfplay`) contribute to the SAME champion's
        //     replay buffer: they drop completed shards under `<dir>/ready/<name>/`, we
        //     read + evict them here BEFORE training so the fresh external data is in the
        //     window this iter. The champion the generators play is kept current by
        //     syncing `champion_path` out to them on promotion (external tooling). This
        //     only ADDS data — local self-play still runs — so a farm is strictly more
        //     samples/hour toward one model.
        let ingested = match std::env::var("QUORIDOR_INGEST_DIR") {
            Ok(dir) if !dir.is_empty() => {
                let (shards, ext_samples) = ingest_ready_shards(&dir, &mut buffer, run_planes);
                if shards > 0 {
                    println!("iter {i}: ingested {shards} external shard(s) ({ext_samples} samples)");
                }
                (shards, ext_samples)
            }
            _ => (0, 0),
        };
        let evicted = (buffer_prev_len + samples_added + ingested.1).saturating_sub(buffer.len());
        if sink.enabled() {
            let occ = buffer.len() as f64 / cfg.buffer_capacity.max(1) as f64;
            sink.emit(
                EventBuilder::new("buffer_state")
                    .usize_("iter", i)
                    .usize_("buffer_len", buffer.len())
                    .usize_("buffer_capacity", cfg.buffer_capacity)
                    .f("occupancy_fraction", occ)
                    .usize_("evicted", evicted)
                    .usize_("ingested_shards", ingested.0)
                    .usize_("ingested_samples", ingested.1),
            );
        }

        // 3. TRAIN the continuous trainer. An empty buffer / zero steps is a clean
        //    all-zero no-op (the trainer step counter does not advance).
        let train_start = Instant::now();
        let stats = if !buffer.is_empty() && cfg.train_steps_per_iter > 0 {
            // Per-step callback surfaces each StepLosses to the event stream. It only
            // reads (no RNG), so instrumented training stays byte-identical.
            let sink_ref: &dyn EventSink = sink.as_ref();
            let mut on_step = |l: &crate::train::StepLosses, step: usize| {
                if sink_ref.enabled() {
                    sink_ref.emit(
                        EventBuilder::new("train_step")
                            .usize_("iter", i)
                            .usize_("global_step", step)
                            .f("total", l.total)
                            .f("policy_ce", l.policy_ce)
                            .f("policy_kl", l.policy_kl)
                            .f("value_mse", l.value_mse)
                            .f("lr", l.lr),
                    );
                }
            };
            match &anchor_buffer {
                Some(ab) => train_epoch_anchored(
                    &mut trainer,
                    &buffer,
                    ab,
                    anchor_frac,
                    cfg.train_steps_per_iter,
                    cfg.batch_size,
                    cfg.mirror_prob,
                    &mut train_rng,
                    &mut on_step,
                ),
                None => trainer.train_epoch_cb(
                    &buffer,
                    cfg.train_steps_per_iter,
                    cfg.batch_size,
                    cfg.mirror_prob,
                    &mut train_rng,
                    &mut on_step,
                ),
            }
        } else {
            EpochStats {
                mean_total: 0.0,
                mean_policy_ce: 0.0,
                mean_policy_kl: 0.0,
                mean_value_mse: 0.0,
                mean_lr: 0.0,
                n_batches: 0,
            }
        };
        let train_secs = train_start.elapsed().as_secs_f64();
        last_mean_total = stats.mean_total;

        if sink.enabled() {
            sink.emit(
                EventBuilder::new("train_epoch")
                    .usize_("iter", i)
                    .usize_("global_step", trainer.step())
                    .f("mean_total", stats.mean_total)
                    .f("mean_policy_ce", stats.mean_policy_ce)
                    .f("mean_policy_kl", stats.mean_policy_kl)
                    .f("mean_value_mse", stats.mean_value_mse)
                    .f("mean_lr", stats.mean_lr)
                    .usize_("n_batches", stats.n_batches)
                    .f("train_secs", train_secs),
            );
        }

        // 4. EVAL / GATE (only every `eval_every` iters; `0` disables).
        let did_eval = cfg.eval_every > 0 && (i + 1) % cfg.eval_every == 0;
        let mut win_rate: Option<f64> = None;
        let mut elo_diff: Option<f64> = None;
        let mut promoted: Option<bool> = None;
        if did_eval {
            // Snapshot the trainer to the challenger .pt — this save IS the checkpoint.
            trainer.save_model(&cfg.challenger_path)?;
            if let Some(vs) = &cfg.varstore_path {
                trainer.save_varstore(vs)?; // .ot by convention
            }
            // PARALLEL BATCHED eval (the sequential run_eval_match plays single-leaf
            // batch-1 and made large gates unaffordable). Pre-draw one pair seed per
            // pair from `eval_rng` — the master stream advances exactly once per pair,
            // byte-identical to the sequential loop's draws, so eval reproducibility
            // still can't be desynced by self-play. Both nets get their OWN
            // BatchingServer sized `workers × batch_l`; the K workers × batch_l waves
            // fill the GPU exactly like the self-play data path.
            let pair_seeds: Vec<u64> =
                (0..cfg.eval.n_games / 2).map(|_| eval_rng.next_u64()).collect();
            let eval_batch_l = cfg.selfplay_batch_l.max(1);
            let eval_b_max = cfg.selfplay_workers.max(1) * eval_batch_l;
            // EVAL BACKEND — SYMMETRIC by construction. When QUORIDOR_BACKEND=trt,
            // try to run BOTH gate nets on TensorRT: the champion from the
            // watcher-maintained QUORIDOR_TRT_ENGINE plan, the challenger from a
            // plan built RIGHT HERE by the same acceptance-gated script (lighter
            // N=2048 argmax gate — see parallel::trt_eval_pair_from_env). Mixed
            // backends would bias the gate with asymmetric numerics, so ANY
            // failure (env unset, stale/missing champion plan, challenger build
            // or acceptance failure, either engine refusing to load) puts BOTH
            // nets on the tch path below — slow but sound. With QUORIDOR_BACKEND
            // unset the call is a silent no-op and the tch construction is
            // byte-identical to the legacy eval.
            let trt_pair = crate::parallel::trt_eval_pair_from_env(
                &cfg.champion_path,
                &cfg.challenger_path,
                eval_b_max,
            );
            let eval_backend = if trt_pair.is_some() { "trt" } else { "tch" };
            if crate::parallel::trt_requested() {
                println!("iter {i}: eval gate backend = {eval_backend} (both nets, never mixed)");
            }
            let (champ_server, chall_server) = match trt_pair {
                Some((champ_ev, chall_ev)) => (
                    BatchingServer::new(champ_ev, Duration::from_micros(cfg.selfplay_coalesce_us)),
                    BatchingServer::new(chall_ev, Duration::from_micros(cfg.selfplay_coalesce_us)),
                ),
                None => {
                    let champ_ev = TchEvaluator::with_config_capacity(
                        &cfg.champion_path,
                        device,
                        false,
                        eval_b_max,
                    )?;
                    let chall_ev = TchEvaluator::with_config_capacity(
                        &cfg.challenger_path,
                        device,
                        false,
                        eval_b_max,
                    )?;
                    (
                        BatchingServer::new(
                            champ_ev,
                            Duration::from_micros(cfg.selfplay_coalesce_us),
                        ),
                        BatchingServer::new(
                            chall_ev,
                            Duration::from_micros(cfg.selfplay_coalesce_us),
                        ),
                    )
                }
            };
            let eval_start = Instant::now();
            // SPRT early termination (gating.sprt): play in paired CHUNKS and stop
            // as soon as the trinomial GSPRT LLR crosses ±SPRT_BOUND between
            // H0 "not better" (p = 0.5) and H1 "clearly better"
            // (p = win_threshold + 0.05) — the boundary sits at ~win_threshold,
            // so the operating point matches the legacy fixed-length gate while
            // clear verdicts settle in a fraction of the games. pair_seeds are
            // pre-drawn for the FULL match either way (the eval_rng stream cannot
            // desync on an early stop). sprt=false plays everything in one call,
            // byte-identical to the legacy path.
            let mut result = crate::MatchResult {
                n_games: 0,
                challenger_wins: 0,
                champion_wins: 0,
                draws: 0,
            };
            // Pentanomial pair-outcome accumulator (opening-pair gating): the
            // SPRT verdict runs on the pair-level LLR when openings are active,
            // because the two color-swapped games of a pair share an opening and
            // a CRN seed — pair units measure that correlation instead of
            // mis-modelling the games as independent.
            let mut penta = [0u32; 5];
            let mut sprt_verdict: Option<bool> = None;
            let elo1 = 400.0 * ((cfg.gating.win_threshold + 0.05) / (1.0 - (cfg.gating.win_threshold + 0.05))).log10();
            let chunk_pairs = ((cfg.gating.min_games as usize + 1) / 2).max(8);
            let mut offset = 0usize;
            while offset < pair_seeds.len() {
                let end = if cfg.gating.sprt {
                    (offset + chunk_pairs).min(pair_seeds.len())
                } else {
                    pair_seeds.len()
                };
                let chunk = crate::run_parallel_eval_match_openings(
                    &champ_server,
                    &chall_server,
                    &cfg.eval,
                    &pair_seeds[offset..end],
                    &eval_starts,
                    cfg.selfplay_workers,
                    eval_batch_l,
                );
                result.n_games += chunk.result.n_games;
                result.challenger_wins += chunk.result.challenger_wins;
                result.champion_wins += chunk.result.champion_wins;
                result.draws += chunk.result.draws;
                for (acc, c) in penta.iter_mut().zip(chunk.penta) {
                    *acc += c;
                }
                offset = end;
                if cfg.gating.sprt && result.n_games >= cfg.gating.min_games {
                    // Opening pairs active => pentanomial pair LLR; legacy
                    // start-pos gate => the trinomial per-game LLR, unchanged.
                    let llr = if eval_starts.is_empty() {
                        crate::gsprt_llr(
                            result.challenger_wins,
                            result.draws,
                            result.champion_wins,
                            0.0,
                            elo1,
                        )
                    } else {
                        crate::gsprt_llr_pentanomial(penta, 0.0, elo1)
                    };
                    if llr >= crate::SPRT_BOUND {
                        sprt_verdict = Some(true);
                        break;
                    }
                    if llr <= -crate::SPRT_BOUND {
                        sprt_verdict = Some(false);
                        break;
                    }
                    // ONE-SIDED FUTILITY: even winning every remaining game
                    // cannot reach the promotion threshold — H0 is decided
                    // deterministically before the LLR accumulates evidence
                    // (bites in the tail of a losing eval; saves whole chunks).
                    let total = (pair_seeds.len() * 2) as f64;
                    let best_possible =
                        (result.challenger_score() + (total - result.n_games as f64)) / total;
                    if best_possible < cfg.gating.win_threshold {
                        sprt_verdict = Some(false);
                        break;
                    }
                }
            }
            let eval_secs = eval_start.elapsed().as_secs_f64();
            drop(chall_server);
            drop(champ_server);
            let mut decision = match sprt_verdict {
                Some(promote) => crate::GatingDecision {
                    promote,
                    win_rate: result.challenger_win_rate(),
                    score: result.challenger_score(),
                    n_games: result.n_games,
                    reason: format!(
                        "SPRT {} at {} games (LLR crossed ±{:.2})",
                        if promote { "H1 accepted" } else { "H0 accepted" },
                        result.n_games,
                        crate::SPRT_BOUND
                    ),
                },
                // Exhausted without a verdict (or sprt off): the legacy
                // threshold rule on everything played.
                None => gate(&result, &cfg.gating),
            };
            // ANCHOR-POOL VETO (env-gated): challenger-vs-latest gating cycles
            // inside one net family and inflates (measured: ~+2700 gate Elo
            // over 60 promotions moved external strength vs Ka barely at all).
            // A would-be promotion must ALSO hold >= 0.50 aggregate win-rate
            // against FIXED anchor nets — frozen reference points that cannot
            // co-drift with the family. Runs ONLY on would-be promotions, so
            // rejected evals pay nothing.
            //   QUORIDOR_GATE_EXTRA = "path[=trt_plan][;path[=trt_plan]]..."
            // Each anchor plays eval.n_games GAMES = eval.n_games/2
            // color-swapped PAIRS, all from the same fixed opening sample
            // (see the seed/starts note below). Per-anchor backend is trt
            // when a plan is given (both nets or neither), else tch.
            if decision.promote {
                if let Ok(extra) = std::env::var("QUORIDOR_GATE_EXTRA") {
                    let mut a_games = 0u32;
                    let mut a_score = 0.0f64;
                    for spec in extra.split(';').filter(|s| !s.trim().is_empty()) {
                        let mut parts = spec.splitn(2, '=');
                        let a_path = parts.next().unwrap().trim().to_string();
                        let a_plan = parts.next().map(|s| s.trim().to_string());
                        let saved = std::env::var("QUORIDOR_TRT_ENGINE").ok();
                        match &a_plan {
                            Some(p) => std::env::set_var("QUORIDOR_TRT_ENGINE", p),
                            None => std::env::remove_var("QUORIDOR_TRT_ENGINE"),
                        }
                        let pair = crate::parallel::trt_eval_pair_from_env(
                            &a_path,
                            &cfg.challenger_path,
                            eval_b_max,
                        );
                        match saved {
                            Some(v) => std::env::set_var("QUORIDOR_TRT_ENGINE", v),
                            None => std::env::remove_var("QUORIDOR_TRT_ENGINE"),
                        }
                        let (a_server, c_server) = match pair {
                            Some((a_ev, c_ev)) => (
                                BatchingServer::new(
                                    a_ev,
                                    Duration::from_micros(cfg.selfplay_coalesce_us),
                                ),
                                BatchingServer::new(
                                    c_ev,
                                    Duration::from_micros(cfg.selfplay_coalesce_us),
                                ),
                            ),
                            None => {
                                // Anchors are frozen 16-plane nets (pre-v20):
                                // pin planes explicitly so QUORIDOR_PLANES (the
                                // main-net default) can never re-shape them.
                                let a_ev = TchEvaluator::with_config_capacity_planes(
                                    &a_path,
                                    device,
                                    false,
                                    eval_b_max,
                                    16,
                                )?;
                                let c_ev = TchEvaluator::with_config_capacity(
                                    &cfg.challenger_path,
                                    device,
                                    false,
                                    eval_b_max,
                                )?;
                                (
                                    BatchingServer::new(
                                        a_ev,
                                        Duration::from_micros(cfg.selfplay_coalesce_us),
                                    ),
                                    BatchingServer::new(
                                        c_ev,
                                        Duration::from_micros(cfg.selfplay_coalesce_us),
                                    ),
                                )
                            }
                        };
                        // Full eval budget per rung: n_games/2 color-swapped pairs.
                        // Runs only on would-be promotions, so the games are cheap.
                        let n_anchor = cfg.eval.n_games.max(2);
                        // ROOT CAUSE FIX (audit_aug11). Two defects, one line each.
                        //
                        // (1) STARTS. `no_starts` sent every pair to
                        // `GameState::start()`. The only divergence left is
                        // `eval.tau_init` sampling over the first `cutoff_moves`
                        // plies — and tau_init = 0.5 SHARPENS (weights are
                        // N_i^(1/tau) = N_i^2), so a trained net replays one line.
                        // Measured on the live challenger vs prod6b_plus184, same
                        // seed, same binary, only the start set changed:
                        //   empty starts : wr 0.100  11 distinct games / 20  N_eff 6.5
                        //   4 random plies: wr 0.700  20 distinct games / 20  N_eff 20
                        // and on 202 production rungs the successive-difference
                        // variance runs 1.1x-10x the binomial the 0.45/0.50 floors
                        // were sized against (N_eff 92 down to 9.9). Result: 40 of
                        // 40 pool runs vetoed, 0 promotions in 500 iters. Play the
                        // SAME curated book the main gate plays — that also makes
                        // the rung an apples-to-apples cross-check of the gate
                        // instead of a different experiment. `QUORIDOR_POOL_STARTPOS=1`
                        // restores the old start-position behavior for A/B only.
                        //
                        // (2) SEEDS. `eval_rng.next_u64()` drew from the MASTER eval
                        // stream inside a loop whose trip count depends on
                        // QUORIDOR_GATE_EXTRA and on whether the gate promoted —
                        // breaking the "master stream advances exactly once per
                        // pair" invariant asserted above, and re-rolling every
                        // rung's openings each eval so consecutive readings are
                        // unpaired. Derive them from a FIXED per-rung stream: the
                        // pool then replays one fixed opening sample forever, and
                        // a rung series becomes a paired time series in which a
                        // real regression is visible at a fraction of the games.
                        let pool_startpos = std::env::var("QUORIDOR_POOL_STARTPOS")
                            .map(|v| v == "1")
                            .unwrap_or(false);
                        let pool_starts: &[crate::GameState] =
                            if pool_startpos { &[] } else { &eval_starts };
                        // ONE stream, seeded once per rung from a high-entropy
                        // constant (Rng is bare xorshift64 with no output mixer,
                        // so seeds must not differ only in low bits; a single
                        // stream per rung sidesteps that entirely).
                        let mut pool_rng = crate::Rng::new(cfg.seed ^ 0xA5A5_5A5A_C3C3_3C3C);
                        let a_seeds: Vec<u64> =
                            (0..n_anchor / 2).map(|_| pool_rng.next_u64()).collect();
                        let r = crate::run_parallel_eval_match_openings(
                            &a_server,
                            &c_server,
                            &cfg.eval,
                            &a_seeds,
                            pool_starts,
                            cfg.selfplay_workers,
                            eval_batch_l,
                        );
                        a_games += r.result.n_games;
                        a_score += r.result.challenger_score();
                        // The old rung line printed a win-rate and nothing else,
                        // which is exactly why a 10x variance inflation went
                        // unnoticed for 40 evals. Print the pentanomial and the
                        // OBSERVED standard error next to the point estimate.
                        let a_se = r.win_rate_se().unwrap_or(f64::NAN);
                        let n_open = if pool_starts.is_empty() { 1 } else { pool_starts.len() };
                        println!(
                            "iter {i}: pool anchor {a_path}: challenger wr {:.3} +/- {:.3} \
                             over {} games ({} pairs, penta {:?}, book {} starts)",
                            r.result.challenger_win_rate(),
                            a_se,
                            r.result.n_games,
                            r.pairs(),
                            r.penta,
                            n_open
                        );
                        if sink.enabled() {
                            sink.emit(
                                EventBuilder::new("pool_rung")
                                    .usize_("iter", i)
                                    .s("anchor", &a_path)
                                    .f("win_rate", r.result.challenger_win_rate())
                                    .f("win_rate_se", a_se)
                                    .uint("n_games", r.result.n_games as u64)
                                    .uint("pairs", r.pairs() as u64),
                            );
                        }
                        // PER-ANCHOR FLOOR: an aggregate-only bar let the family
                        // farm its own recent rungs (0.78 vs gen21) while the
                        // corpus rung slid 0.58 -> 0.36 unnoticed — a measured
                        // -325 Elo collapse vs fixed references passed 10
                        // aggregate checks. No single anchor may drop below 0.45.
                        //
                        // The floor now fires on EVIDENCE, not on a point
                        // estimate: veto only when the 95% one-sided upper bound
                        // is still under the floor. `n_games == 0` no longer reads
                        // as a healthy 0.5 — an empty rung is a HARD veto, because
                        // "the match never ran" must never look like "it passed".
                        const POOL_FLOOR: f64 = 0.45;
                        const POOL_Z: f64 = 1.645;
                        let rung_veto = match r.win_rate_se() {
                            None => Some("no games played".to_string()),
                            Some(se) => {
                                let ucb = r.result.challenger_win_rate() + POOL_Z * se;
                                if ucb < POOL_FLOOR {
                                    Some(format!(
                                        "wr {:.3} (ucb {:.3}) < {:.2} floor",
                                        r.result.challenger_win_rate(),
                                        ucb,
                                        POOL_FLOOR
                                    ))
                                } else {
                                    None
                                }
                            }
                        };
                        if let Some(why) = rung_veto {
                            println!(
                                "iter {i}: POOL VETO — anchor {a_path} {why}, promotion cancelled"
                            );
                            decision.promote = false;
                            decision.reason = format!("pool veto: anchor {a_path} {why}");
                            if sink.enabled() {
                                sink.emit(
                                    EventBuilder::new("pool_veto")
                                        .usize_("iter", i)
                                        .s("anchor", &a_path)
                                        .s("scope", "rung")
                                        .f("win_rate", r.result.challenger_win_rate())
                                        .uint("anchor_games", r.result.n_games as u64),
                                );
                            }
                        }
                    }
                    if a_games > 0 {
                        let a_wr = a_score / a_games as f64;
                        if a_wr < 0.50 {
                            println!(
                                "iter {i}: POOL VETO — aggregate anchor wr {a_wr:.3} < 0.50 \
                                 ({a_games} games), promotion cancelled"
                            );
                            decision.promote = false;
                            decision.reason =
                                format!("pool veto: anchor wr {a_wr:.3} < 0.50 ({a_games} games)");
                            if sink.enabled() {
                                sink.emit(
                                    EventBuilder::new("pool_veto")
                                        .usize_("iter", i)
                                        .f("anchor_win_rate", a_wr)
                                        .uint("anchor_games", a_games as u64),
                                );
                            }
                        }
                    }
                }
            }
            // HUMAN-BOOK GATE STRATUM (env-gated, DEFAULT OFF — arming rides a
            // cert slot). The main gate + anchor pool sample the combined book
            // UNIFORMLY over deduped starts; the external cert weights lines
            // by HUMAN play frequency — and the two disagree in production:
            // promo-1/2/4 certified 93.4% / 50.0% / 50.3% count-weighted on
            // the top-20 human lines while all three cleared the same internal
            // gate (runs/farm/twosims_attack_aug10.md — the mainline flips
            // between promotions and the gate is blind to it). This rung adds
            // the missing promotion evidence: challenger vs the CURRENT
            // champion from the top-N human-book starts, each line exactly ONE
            // color-swapped pair (exhaustive — the cert protocol, zero
            // sampling noise), scored count-weighted exactly like
            // `ka/ladder.py --book-mode exhaustive`. A would-be promotion must
            // hold >= the floor; an empty rung is a HARD veto (the pool
            // lesson: "never ran" must not read as "passed"). Runs AFTER the
            // anchor pool so a pool-vetoed eval never pays for it.
            //   QUORIDOR_GATE_HUMAN_BOOK   book path (arming switch;
            //                              runs/openings/human_openings.jsonl)
            //   QUORIDOR_GATE_HUMAN_FLOOR  weighted-score floor (default 0.45)
            //   QUORIDOR_GATE_HUMAN_TOP    lines by count (default 20 = 85.3%
            //                              of human mass)
            if decision.promote {
                if let Some(spec) = crate::HumanGateSpec::from_env() {
                    let starts: Vec<(crate::GameState, f64)> =
                        match crate::load_opening_book_lines(&spec.book_path) {
                            Ok(lines) => crate::human_gate_starts(&lines, spec.top_n),
                            Err(e) => {
                                eprintln!(
                                    "iter {i}: human-book rung: book load FAILED \
                                     ({}): {e}",
                                    spec.book_path
                                );
                                Vec::new()
                            }
                        };
                    // Same backend construction as the main gate: both nets on
                    // TRT or both on tch, never mixed (asymmetric numerics
                    // would bias the rung).
                    let pair = crate::parallel::trt_eval_pair_from_env(
                        &cfg.champion_path,
                        &cfg.challenger_path,
                        eval_b_max,
                    );
                    let (h_champ, h_chall) = match pair {
                        Some((champ_ev, chall_ev)) => (
                            BatchingServer::new(
                                champ_ev,
                                Duration::from_micros(cfg.selfplay_coalesce_us),
                            ),
                            BatchingServer::new(
                                chall_ev,
                                Duration::from_micros(cfg.selfplay_coalesce_us),
                            ),
                        ),
                        None => {
                            let champ_ev = TchEvaluator::with_config_capacity(
                                &cfg.champion_path,
                                device,
                                false,
                                eval_b_max,
                            )?;
                            let chall_ev = TchEvaluator::with_config_capacity(
                                &cfg.challenger_path,
                                device,
                                false,
                                eval_b_max,
                            )?;
                            (
                                BatchingServer::new(
                                    champ_ev,
                                    Duration::from_micros(cfg.selfplay_coalesce_us),
                                ),
                                BatchingServer::new(
                                    chall_ev,
                                    Duration::from_micros(cfg.selfplay_coalesce_us),
                                ),
                            )
                        }
                    };
                    // FIXED per-rung seed stream (its own constant, distinct
                    // from the pool rung's): the rung replays one fixed seed
                    // sample forever, so successive readings are paired.
                    let mut h_rng = crate::Rng::new(cfg.seed ^ 0x9E3D_B00C_5EED_A11F);
                    let mut per_line: Vec<(f64, f64)> = Vec::with_capacity(starts.len());
                    let mut h_result = crate::MatchResult {
                        n_games: 0,
                        challenger_wins: 0,
                        champion_wins: 0,
                        draws: 0,
                    };
                    for (start, count) in &starts {
                        let pair_seed = [h_rng.next_u64()];
                        let r = crate::run_parallel_eval_match_openings(
                            &h_champ,
                            &h_chall,
                            &cfg.eval,
                            &pair_seed,
                            std::slice::from_ref(start),
                            cfg.selfplay_workers,
                            eval_batch_l,
                        );
                        h_result.n_games += r.result.n_games;
                        h_result.challenger_wins += r.result.challenger_wins;
                        h_result.champion_wins += r.result.champion_wins;
                        h_result.draws += r.result.draws;
                        per_line.push((*count, r.result.challenger_score()));
                    }
                    drop(h_chall);
                    drop(h_champ);
                    let weighted = crate::count_weighted_score(&per_line);
                    let raw = h_result.challenger_win_rate();
                    println!(
                        "iter {i}: human-book rung: challenger wr {:.3} raw / {} weighted \
                         over {} games ({} lines of top-{}, floor {:.2}, book {})",
                        raw,
                        weighted.map_or("n/a".to_string(), |w| format!("{w:.3}")),
                        h_result.n_games,
                        per_line.len(),
                        spec.top_n,
                        spec.floor,
                        spec.book_path
                    );
                    if sink.enabled() && h_result.has_data() {
                        sink.emit(
                            EventBuilder::new("pool_rung")
                                .usize_("iter", i)
                                .s("anchor", "human_book")
                                .opt_f("win_rate", weighted)
                                .f("raw_win_rate", raw)
                                .f("floor", spec.floor)
                                .uint("n_games", h_result.n_games as u64)
                                .uint("pairs", per_line.len() as u64)
                                .s("book", &spec.book_path),
                        );
                    }
                    if let Some(why) =
                        crate::human_rung_verdict(weighted, h_result.n_games, spec.floor)
                    {
                        println!(
                            "iter {i}: HUMAN-BOOK VETO — {why}, promotion cancelled"
                        );
                        decision.promote = false;
                        decision.reason = format!("human-book veto: {why}");
                        if sink.enabled() {
                            sink.emit(
                                EventBuilder::new("pool_veto")
                                    .usize_("iter", i)
                                    .s("anchor", "human_book")
                                    .s("scope", "human_book")
                                    .opt_f("anchor_win_rate", weighted)
                                    .uint("anchor_games", h_result.n_games as u64),
                            );
                        }
                    }
                }
            }
            let ed = result.elo_diff();
            let wr = result.challenger_win_rate();
            win_rate = Some(wr);
            elo_diff = Some(ed);
            promoted = Some(decision.promote);
            let decisive_rate = if result.n_games == 0 {
                0.0
            } else {
                (result.challenger_wins + result.champion_wins) as f64 / result.n_games as f64
            };
            if sink.enabled() {
                let mut eb = EventBuilder::new("eval_match")
                    .usize_("iter", i)
                    .uint("n_games", result.n_games as u64)
                    .uint("challenger_wins", result.challenger_wins as u64)
                    .uint("champion_wins", result.champion_wins as u64)
                    .uint("draws", result.draws as u64)
                    .f("challenger_score", result.challenger_score())
                    .f("win_rate", wr)
                    .f("elo_diff", ed)
                    .f("decisive_rate", decisive_rate)
                    .boolean("promoted", decision.promote)
                    .s("reason", &decision.reason)
                    .f("win_threshold", cfg.gating.win_threshold)
                    .uint("min_games", cfg.gating.min_games as u64)
                    .f("eval_secs", eval_secs);
                // Backend tag only when the TRT eval path was REQUESTED (env
                // set), so the legacy event stays byte-identical; the value
                // records what actually ran ("tch" = symmetric fallback).
                if crate::parallel::trt_requested() {
                    eb = eb.s("eval_backend", eval_backend);
                }
                // Opening-pair extras only when active, so the legacy event
                // stays byte-identical for existing dashboards.
                if !eval_starts.is_empty() {
                    let pairs: u32 = penta.iter().sum();
                    // Decisive-PAIR rate: fraction of pairs NOT in the middle
                    // (1-1 / DD) bin — the cross-net balance check the roadmap
                    // calls for (identical-nets calibration cannot measure it).
                    let decisive_pairs = pairs.saturating_sub(penta[2]);
                    eb = eb
                        .usize_("eval_openings", eval_starts.len())
                        .uint("pairs", pairs as u64)
                        .uint("penta_ll", penta[0] as u64)
                        .uint("penta_ld", penta[1] as u64)
                        .uint("penta_mid", penta[2] as u64)
                        .uint("penta_wd", penta[3] as u64)
                        .uint("penta_ww", penta[4] as u64)
                        .f(
                            "decisive_pair_rate",
                            if pairs == 0 {
                                0.0
                            } else {
                                decisive_pairs as f64 / pairs as f64
                            },
                        )
                        .f("pair_llr", crate::gsprt_llr_pentanomial(penta, 0.0, elo1));
                }
                sink.emit(eb);
            }
            if decision.promote {
                // Promotion overwrites the champion ON DISK by design (canonical net
                // improves). `?` converts io::Error -> TchError. The next iteration's
                // self-play server reloads champion_path from disk, so it picks up the
                // new champion automatically; the trainer is untouched — it keeps
                // training as the challenger-in-progress.
                std::fs::copy(&cfg.challenger_path, &cfg.champion_path)?;
                champion_elo += ed;
                promotions += 1;
                // Keep the sm121 engine's weight dump in lockstep with the NEW
                // champion; a failed re-dump downgrades self-play to torch rather
                // than serving stale weights.
                sm121_ready = maybe_refresh_sm121_weights(&cfg.champion_path);
                if sink.enabled() {
                    sink.emit(
                        EventBuilder::new("promotion")
                            .usize_("iter", i)
                            .f("promotion_elo_gain", ed)
                            .f("champion_elo", champion_elo)
                            .usize_("promotions_total", promotions)
                            .s("champion_path", &cfg.champion_path),
                    );
                }
            }
            // ROLLBACK ALARM (data-follows-trainer only): with the champion no
            // longer gatekeeping the data, a genuinely-regressing trainer would
            // keep feeding itself worse data. If the gate reads a deep deficit
            // for `rollback_evals` consecutive evals, hard-reset the trainer to
            // the champion (optimizer/EMA/step restart — the emergency brake)
            // and refresh the data snapshot immediately so self-play never runs
            // extra iters on the bad net.
            if data_follows_trainer {
                if !decision.promote && ed < rollback_elo {
                    rollback_bad_evals += 1;
                } else {
                    rollback_bad_evals = 0;
                }
                if rollback_bad_evals >= rollback_evals {
                    eprintln!(
                        "iter {i}: ROLLBACK — {rollback_bad_evals} consecutive evals below \
                         {rollback_elo} Elo; reloading trainer from {}",
                        cfg.champion_path
                    );
                    trainer = Trainer::load(&cfg.champion_path, cfg.build_train_config())?;
                    trainer.save_model(&cfg.challenger_path)?;
                    rollback_bad_evals = 0;
                    if sink.enabled() {
                        sink.emit(
                            EventBuilder::new("rollback")
                                .usize_("iter", i)
                                .f("elo_diff", ed)
                                .s("reloaded_from", &cfg.champion_path),
                        );
                    }
                }
            }
        }

        // 5/6. LOG: human one-liner + JSONL record.
        let mut human = format!(
            "iter {i}: +{samples_added} samples, len {mean_plies:.1}, loss {:.4} sp {games_per_sec:.1} g/s",
            stats.mean_total
        );
        if did_eval {
            let wr = win_rate.unwrap_or(0.5);
            let ed = elo_diff.unwrap_or(0.0);
            let verdict = if promoted.unwrap_or(false) {
                "PROMOTE"
            } else {
                "REJECT"
            };
            human.push_str(&format!(", eval wr {wr:.3} elo {ed:+.1} {verdict}"));
        }
        println!("{human}");

        let log = IterationLog {
            iter: i,
            samples_added,
            buffer_len: buffer.len(),
            mean_plies,
            train_step: trainer.step(),
            mean_total: stats.mean_total,
            mean_policy_ce: stats.mean_policy_ce,
            mean_policy_kl: stats.mean_policy_kl,
            mean_value_mse: stats.mean_value_mse,
            mean_lr: stats.mean_lr,
            did_eval,
            win_rate,
            elo_diff,
            promoted,
            champion_elo,
            selfplay_secs,
            games_per_sec,
        };
        append_jsonl(&cfg.metrics_path, &log)?;

        // Canonical per-iter TICK on the event stream — the structured twin of the
        // JSONL row (emitted in lockstep so the two can never diverge), plus the
        // wall-clock iteration time not carried in the JSONL sink.
        let iter_secs = iter_start.elapsed().as_secs_f64();
        if sink.enabled() {
            sink.emit(
                EventBuilder::new("iter")
                    .usize_("iter", i)
                    .usize_("samples_added", samples_added)
                    .usize_("buffer_len", buffer.len())
                    .f("mean_game_length", mean_plies)
                    .usize_("train_step", trainer.step())
                    .f("mean_total", stats.mean_total)
                    .f("mean_policy_ce", stats.mean_policy_ce)
                    .f("mean_policy_kl", stats.mean_policy_kl)
                    .f("mean_value_mse", stats.mean_value_mse)
                    .f("mean_lr", stats.mean_lr)
                    .boolean("did_eval", did_eval)
                    .opt_f("win_rate", win_rate)
                    .opt_f("elo_diff", elo_diff)
                    .opt_b("promoted", promoted)
                    .f("champion_elo", champion_elo)
                    .f("selfplay_secs", selfplay_secs)
                    .f("games_per_sec", games_per_sec)
                    .f("iter_secs", iter_secs),
            );
            sink.flush();
        }
        last_mean_plies = mean_plies;
    }

    // ---- FINAL CHECKPOINT -------------------------------------------------- //
    // The eval gate above only snapshots the trainer on eval iters. If the run ends
    // on a NON-eval iter (e.g. iterations=3, eval_every=2 evals at i=1 but not i=2),
    // the continuously-trained weights from the trailing iter(s) would never reach
    // disk and be lost on exit. So unconditionally persist the latest trainer state
    // here: this is the CANONICAL final checkpoint, written regardless of where the
    // eval cadence falls. (`iterations == 0` still wrote nothing above; this rewrites
    // the freshly loaded trainer unchanged, which is a harmless no-op.)
    trainer.save_model(&cfg.challenger_path)?;
    if let Some(vs) = &cfg.varstore_path {
        trainer.save_varstore(vs)?; // .ot by convention
    }

    // ---- RUN SUMMARY (event stream) + bridge shutdown ---------------------- //
    // `run_summary` is the bridge's shutdown sentinel: on receiving it the sidecar
    // finalizes `wandb.run.summary` and calls `wandb.finish()`. Emit it, flush, then
    // wait (best-effort) for an auto-spawned bridge to drain.
    if sink.enabled() {
        sink.emit(
            EventBuilder::new("run_summary")
                .usize_("iterations_run", cfg.iterations)
                .usize_("promotions", promotions)
                .f("final_champion_elo", champion_elo)
                .f("final_loss", last_mean_total)
                .f("final_mean_game_length", last_mean_plies)
                .usize_("total_samples", total_samples)
                .usize_("final_train_step", trainer.step()),
        );
        sink.flush();
    }
    crate::event::join_bridge(bridge);

    // ---- RETURN ------------------------------------------------------------ //
    Ok(LoopSummary {
        iterations_run: cfg.iterations,
        promotions,
        final_champion_elo: champion_elo,
        final_loss: last_mean_total,
        final_mean_game_length: last_mean_plies,
        total_samples,
        final_train_step: trainer.step(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};

    const MODEL: &str = "python/artifacts/model.pt";

    /// Is the checkpoint present? Mirrors `train.rs`/`nn.rs`: a missing model honors
    /// `QUORIDOR_REQUIRE_MODEL=1|true` (PANIC instead of skip) so a green CI run that
    /// sets the flag GUARANTEES the model-gated gate actually ran.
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

    /// A unique temp path under the system temp dir (cleaned up by the caller).
    fn tmp_path(name: &str) -> PathBuf {
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!("quoridor_orch_{pid}_{nanos}_{name}"))
    }

    /// RAII cleanup for temp files: removes each path on drop (on success AND on
    /// unwind), so a panicking assert mid-test never leaks the ~2.8 MB `.pt`.
    struct TmpFiles(Vec<PathBuf>);
    impl Drop for TmpFiles {
        fn drop(&mut self) {
            for p in &self.0 {
                let _ = std::fs::remove_file(p);
            }
        }
    }

    /// Assert BOTH round-trip (`from(to(cfg)) == cfg`) and idempotence
    /// (`to(from(s)) == s`) for a config.
    fn assert_kv_round_trip(cfg: &OrchestratorConfig) {
        let s = cfg.to_kv_string();
        let parsed = OrchestratorConfig::from_kv_str(&s).expect("from_kv_str(to_kv_string)");
        assert_eq!(&parsed, cfg, "round-trip changed the config");
        let s2 = parsed.to_kv_string();
        assert_eq!(s2, s, "to_kv_string is not idempotent");
    }

    // --- TEST 1: end-to-end tiny loop (model-gated, CPU) ------------------- //
    #[test]
    fn full_loop_runs_tiny_iterations() {
        if !model_present() {
            return;
        }
        // CRITICAL SAFETY: champion_path points at a TEMP COPY of model.pt, so a
        // promotion's fs::copy(challenger -> champion) only ever overwrites the temp
        // file — python/artifacts/model.pt is NEVER touched.
        let champ = tmp_path("champion.pt");
        std::fs::copy(MODEL, &champ).expect("copy model.pt to temp champion");
        let chall = tmp_path("challenger.pt");
        let metrics = tmp_path("metrics.jsonl");
        let _cleanup = TmpFiles(vec![champ.clone(), chall.clone(), metrics.clone()]);

        let mut cfg = OrchestratorConfig::default();
        cfg.device = "cpu".to_string();
        cfg.seed = 1;
        cfg.iterations = 2;
        cfg.champion_path = champ.display().to_string();
        cfg.challenger_path = chall.display().to_string();
        cfg.metrics_path = metrics.display().to_string();
        cfg.varstore_path = None;
        cfg.games_per_iter = 1;
        cfg.selfplay.n_sims = 8;
        cfg.move_cap = 40;
        cfg.buffer_capacity = 256;
        cfg.train_steps_per_iter = 2;
        cfg.batch_size = 4;
        cfg.mirror_prob = 0.5;
        cfg.eval_every = 1;
        cfg.eval.n_games = 2;
        cfg.eval.n_sims = 8;
        cfg.eval.move_cap = 40;
        cfg.selfplay_workers = 2;

        let s = run_training_loop(&cfg).expect("loop Ok");

        // DONE-WHEN is "runs without crashing": assert finiteness + shape, NOT a
        // specific promote verdict (a 2-game @8-sim eval may fluke a promote;
        // harmless since the champion is the temp copy).
        assert_eq!(s.iterations_run, 2);
        assert!(s.final_loss.is_finite());
        assert!(s.final_champion_elo.is_finite());
        assert!(s.final_mean_game_length.is_finite());
        assert!(s.promotions <= 2);
        assert!(s.total_samples > 0, "self-play produced no samples");

        let text = std::fs::read_to_string(&metrics).expect("metrics file exists");
        assert_eq!(
            text.matches('\n').count(),
            2,
            "expected exactly 2 JSONL lines, got: {text}"
        );
    }

    // --- TEST 2: config round-trip + idempotence (no model) ---------------- //
    #[test]
    fn config_round_trip() {
        // Default exercises Adam / Constant / None / GoalDistance.
        assert_kv_round_trip(&OrchestratorConfig::default());

        // Variant A: Sgd + Cosine + Some(grad_clip) + Draw + Some(varstore) + cuda,
        // plus tweaked selfplay/eval floats.
        let mut a = OrchestratorConfig::default();
        a.optimizer = OptKind::Sgd { momentum: 0.9 };
        a.schedule = LrSchedule::Cosine {
            total_steps: 1000,
            min_lr: 1e-4,
            warmup_steps: 100,
        };
        a.grad_clip_norm = Some(1.0);
        a.cap_scoring = CapScoring::Draw;
        a.varstore_path = Some("state.ot".to_string());
        a.device = "cuda".to_string();
        a.selfplay.c_puct = 1.25;
        a.selfplay.root_noise.alpha = 0.45;
        a.selfplay.root_noise.epsilon = 0.2;
        a.selfplay.temperature.tau_init = 0.8;
        a.selfplay.resign.threshold = -0.75;
        a.eval.c_puct = 2.0;
        a.eval.temperature.tau_init = 0.33;
        a.gating.win_threshold = 0.6;
        assert_kv_round_trip(&a);

        // Variant B: AdamW + StepDecay.
        let mut b = OrchestratorConfig::default();
        b.optimizer = OptKind::AdamW;
        b.schedule = LrSchedule::StepDecay {
            every: 50,
            gamma: 0.5,
        };
        assert_kv_round_trip(&b);
    }

    // --- TEST 3: env override (no model, race-free) ------------------------ //
    #[test]
    fn env_override_applies() {
        let mut map: HashMap<&str, &str> = HashMap::new();
        map.insert("QUORIDOR_LR", "0.005");
        map.insert("QUORIDOR_SEED", "123");
        map.insert("QUORIDOR_GAMES", "16");
        map.insert("QUORIDOR_DEVICE", "cuda");
        map.insert("QUORIDOR_THRESHOLD", "0.7");

        let mut c = OrchestratorConfig::default();
        c.apply_overrides_from(|k| map.get(k).map(|s| s.to_string()));

        assert_eq!(c.lr, 0.005);
        assert_eq!(c.seed, 123);
        assert_eq!(c.games_per_iter, 16);
        assert_eq!(c.device, "cuda");
        assert_eq!(c.gating.win_threshold, 0.7);
        // An UNSET var leaves the default untouched.
        assert_eq!(c.iterations, 4);
    }

    // --- TEST 4: unknown key + parse + tolerance (no model) ---------------- //
    #[test]
    fn unknown_key_and_parse_errors() {
        // Unknown key on line 2 cites both the line and the offending key.
        let e = OrchestratorConfig::from_kv_str("seed = 1\nbogus.key = 3\n")
            .expect_err("unknown key must error");
        assert!(e.contains("line 2"), "error should cite line 2: {e}");
        assert!(e.contains("bogus.key"), "error should cite the key: {e}");

        // A bad scalar value cites its line.
        let e2 = OrchestratorConfig::from_kv_str("iterations = notanint\n")
            .expect_err("bad value must error");
        assert!(e2.contains("line 1"), "error should cite line 1: {e2}");

        // Blank lines + comments are tolerated.
        let ok = OrchestratorConfig::from_kv_str("seed = 1\n# c\n\ndevice = cpu\n")
            .expect("blank/comment lines must parse");
        assert_eq!(ok.seed, 1);
        assert_eq!(ok.device, "cpu");
    }

    // --- TEST 4b: retention-ring deepwin floor (data_audit finding 4) ------- //
    #[test]
    fn ring_evictions_respect_deepwin_floor() {
        // Under cap: nothing deleted.
        assert!(plan_ring_evictions(&[true, false, false], 400).is_empty());

        // No deep shards at all: plain oldest-first FIFO trim.
        let all_spark: Vec<bool> = vec![false; 10];
        assert_eq!(plan_ring_evictions(&all_spark, 8), vec![0, 1]);

        // The audit scenario in miniature: a deep prefix followed by a spark2
        // flood. Lexicographic-FIFO would delete every deep shard; the floor
        // must keep deep >= 25% of the remaining ring.
        let mut ring: Vec<bool> = Vec::new();
        ring.extend(std::iter::repeat(true).take(20)); // oldest: all deepwin
        ring.extend(std::iter::repeat(false).take(80)); // newest: all spark2
        let evict = plan_ring_evictions(&ring, 60);
        assert_eq!(evict.len(), 40);
        let deep_left = ring
            .iter()
            .enumerate()
            .filter(|(i, &d)| d && !evict.contains(i))
            .count();
        let total_left = ring.len() - evict.len();
        assert!(
            4 * deep_left >= total_left,
            "deepwin floor violated: {deep_left} of {total_left} left"
        );
        assert!(deep_left >= 15, "floor should preserve ~15 of 20 deep shards, kept {deep_left}");

        // All-deep ring: the floor cannot bind (share stays 100%), trim is FIFO.
        let all_deep: Vec<bool> = vec![true; 10];
        assert_eq!(plan_ring_evictions(&all_deep, 8), vec![0, 1]);

        // Floor binding hard: 1 deep in 10 — it must never be deleted.
        let mut one_deep: Vec<bool> = vec![false; 10];
        one_deep[0] = true;
        let ev = plan_ring_evictions(&one_deep, 4);
        assert!(!ev.contains(&0), "the last deep shard must survive");
        assert_eq!(ev.len(), 6);
    }

    // --- TEST 5: opening-pair gating keys (parse, env, validate) ------------ //
    #[test]
    fn opening_pair_gating_keys() {
        // kv parse of the two new keys (parse-only, like the newer selfplay.* keys).
        let c = OrchestratorConfig::from_kv_str(
            "eval.opening_book_path = runs/openings/human_openings.jsonl\n\
             eval.opening_filter = uniform\n",
        )
        .expect("new eval.opening_* keys must parse");
        assert_eq!(c.eval_opening_book_path, "runs/openings/human_openings.jsonl");
        assert_eq!(c.eval_opening_filter, "uniform");
        assert!(c.validate().is_ok());

        // Defaults: empty path (legacy) + uniform filter; validate stays green.
        let d = OrchestratorConfig::default();
        assert!(d.eval_opening_book_path.is_empty());
        assert_eq!(d.eval_opening_filter, "uniform");
        assert!(d.validate().is_ok());

        // The reserved "even" filter (and any typo) is a loud validate error.
        let mut bad = OrchestratorConfig::default();
        bad.eval_opening_filter = "even".to_string();
        let e = bad.validate().expect_err("`even` filter must be rejected");
        assert!(e.contains("uniform"), "error should name the accepted value: {e}");

        // Env overrides.
        let mut map: HashMap<&str, &str> = HashMap::new();
        map.insert("QUORIDOR_EVAL_OPENING_BOOK", "book.jsonl");
        map.insert("QUORIDOR_EVAL_OPENING_FILTER", "uniform");
        let mut c2 = OrchestratorConfig::default();
        c2.apply_overrides_from(|k| map.get(k).map(|s| s.to_string()));
        assert_eq!(c2.eval_opening_book_path, "book.jsonl");
        assert_eq!(c2.eval_opening_filter, "uniform");
    }
}
