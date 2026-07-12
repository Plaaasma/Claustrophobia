# Weights & Biases logging

The Rust training / self-play / eval pipeline is native (`tch`); wandb is a Python
library. Rather than link a Python runtime into the engine, Rust writes a
structured **NDJSON event stream** and a standalone Python sidecar
(`python/quoridor_az/wandb_bridge.py`) tails that file and forwards every event to
wandb. **Rust never links wandb**, and the default `cargo build` stays zero-dep —
the emitter (`src/event.rs`) is std-only file writes.

## Turn it on

Logging is **off by default** and driven purely by environment variables (the
`OrchestratorConfig` KV surface is untouched):

| Env var                 | Effect                                                                                     |
| ----------------------- | ------------------------------------------------------------------------------------------ |
| `QUORIDOR_WANDB=1`       | Emit to `metrics/events.ndjson` **and** auto-spawn the Python bridge as a child process.   |
| `QUORIDOR_EVENTS=<path>` | Emit the NDJSON stream to `<path>` (no auto-spawn — run the bridge yourself).               |
| `QUORIDOR_PYTHON=<exe>`  | Python used to spawn the bridge (default `python`).                                         |
| `WANDB_PROJECT`          | wandb project (default `quoridor-az`).                                                      |
| `WANDB_ENTITY`           | wandb team/user (unset → your default entity).                                              |
| `WANDB_NAME` / `WANDB_GROUP` | run display name / group.                                                               |
| `WANDB_MODE`             | `online` (default), `offline`, or `disabled`.                                              |
| `WANDB_API_KEY`          | auth — or run `wandb login` once on the box beforehand.                                     |

With neither `QUORIDOR_WANDB` nor `QUORIDOR_EVENTS` set, the sink is a `NullSink`:
zero file writes, zero overhead, byte-identical behavior.

## Auto-spawn (one command)

```powershell
$env:LIBTORCH_USE_PYTORCH="1"
$env:PATH="C:\Users\Liam\AppData\Local\Programs\Python\Python312\Lib\site-packages\torch\lib;$env:PATH"
$env:QUORIDOR_WANDB="1"
wandb login                     # once per box
cargo run --features nn --bin train_loop -- config/train_loop.kv
```

The driver writes `metrics/events.ndjson`, spawns
`python -m quoridor_az.wandb_bridge metrics/events.ndjson --from-start`, and on the
final `run_summary` event the bridge finalizes `wandb.run.summary` and calls
`wandb.finish()`. Works for `train_loop`, `gen_selfplay`, `eval`, and `train`.

## Standalone bridge (separate shell)

```bash
export QUORIDOR_EVENTS=metrics/events.ndjson       # Rust emits, no spawn
cargo run --features nn --bin train_loop           # shell A
python -m quoridor_az.wandb_bridge metrics/events.ndjson   # shell B (live tail)
```

Replay a finished run's whole file instead of a live tail:

```bash
WANDB_MODE=offline python -m quoridor_az.wandb_bridge metrics/events.ndjson --from-start --no-follow
```

## What gets logged (all aspects)

| Section        | Metrics                                                                                             |
| -------------- | --------------------------------------------------------------------------------------------------- |
| `selfplay/`     | samples_added, games_played, mean_plies, win_p0_fraction, cap_game_fraction, plies/samples histograms, result distribution |
| `buffer/`       | len, capacity, occupancy, evicted                                                                   |
| `train/`        | **per-step** total, policy_ce, policy_kl, value_mse, lr (x-axis = `train/global_step`)              |
| `train_epoch/`  | per-iter mean_total / mean_policy_ce / mean_policy_kl / mean_value_mse / mean_lr, n_batches          |
| `eval/`         | win_rate, elo_diff, wins/losses/draws, score, decisive_rate, promoted, reason                       |
| `iter/`         | champion_elo, promotion_gain (x-axis = `iter/step`)                                                  |
| `sys/`          | selfplay_secs, games_per_sec, positions, batches, mean_batch, positions_per_sec, train_secs, eval_secs, iter_secs |
| `run/` (summary) | iterations_run, promotions, final_champion_elo, final_loss, final_mean_game_length, total_samples, final_train_step |

The full resolved `OrchestratorConfig` (via `to_kv_string()`) plus the flat
hyperparameters are captured into `wandb.config` from the `run_start` event.

## Event schema

Every line is one JSON object with an `event` discriminator plus `t` (wall-clock
seconds since the run started) and `seq` (monotone counter). Event types:
`run_start`, `selfplay_game`, `selfplay_phase`, `buffer_state`, `train_step`,
`train_epoch`, `eval_match`, `promotion`, `iter`, `run_summary` (and the
optional/forward-compat `batch_forward`, `eval_game`, `warning`). See
`src/event.rs` (emitter) and `python/quoridor_az/wandb_bridge.py` (consumer).

## Determinism

The emitter never draws RNG and never reorders games/batches — it only reads
finalized data, and self-play per-game events come from the post-sort (game-index
order) outcome list. So enabling logging is byte-identical for `workers=1` vs
`workers=K` on CPU/fp32 (the Phase 5.3 contract), and the existing
`metrics/train_loop.jsonl` sink is unchanged (the NDJSON stream is a separate file).
