"""Quoridor AlphaZero — Weights & Biases logging sidecar (Phase 4).

The Rust training/self-play drivers never link wandb. Instead they emit a
structured **NDJSON event stream** (one JSON object per line, each carrying an
``event`` discriminator plus ``t`` (f64 wall-clock secs) and ``seq`` (u64
monotone counter)) to a metrics file. This module is the *Python-side* sidecar
that tails that file and forwards every event to Weights & Biases. wandb stays
100% Python-side; the Rust engine only writes text.

Invocation (from the repo root ``H:\\Quoridor``)::

    python -m quoridor_az.wandb_bridge metrics/events.ndjson

    # replay a finished run's whole file rather than following a live tail:
    python -m quoridor_az.wandb_bridge metrics/events.ndjson --from-start --no-follow

By default the bridge *follows* the file live (seeking to EOF so a mid-run
attach does not re-log history) and blocks reading new lines until a
``run_summary`` event, EOF-with-``--no-follow``, or SIGINT/SIGTERM ends it
cleanly (exit 0). ``--from-start`` replays the file from offset 0.

The Rust drivers spawn this automatically when ``QUORIDOR_WANDB=1`` (passing the
metrics path as the sole positional arg); it also runs perfectly well
standalone against any events file, live or finished.

Environment variables honored (env takes precedence over the NDJSON
``run_start.config``):

  * ``WANDB_PROJECT`` — project name (default ``quoridor-az``).
  * ``WANDB_ENTITY``  — team/user; unset -> your wandb default entity.
  * ``WANDB_NAME``    — run display name; unset -> wandb auto-name.
  * ``WANDB_GROUP``   — run group (for grouping sweeps / parallel runs).
  * ``WANDB_MODE``    — ``online`` (default), ``offline``, or ``disabled``.
  * ``WANDB_API_KEY`` — auth (or run ``wandb login`` once beforehand).

Import safety: ``wandb`` is imported **lazily** inside :func:`main` /
:class:`WandbBridge`, never at module top level, so ``import quoridor_az`` (and
``from quoridor_az import wandb_bridge``) succeed on a box without wandb
installed. Only actually *running* the bridge requires wandb.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from collections import Counter
from typing import Any, Optional

__all__ = ["WandbBridge", "main"]

# How long to wait between failed reads while following a live tail.
POLL_INTERVAL = 0.25

# The per-section metric prefixes whose x-axis is the canonical per-iteration
# tick ``iter/step`` (everything except ``train/*`` which advances on
# ``train/global_step``).
_ITER_PREFIXES = ("selfplay", "buffer", "train_epoch", "eval", "iter", "sys", "run")

# Canonical self-play result buckets (for the result-distribution counts).
_RESULT_KINDS = ("win", "cap_draw", "cap_goal_distance")


def _is_finite(x: Any) -> bool:
    """True iff ``x`` is a real, finite number worth logging.

    NDJSON renders non-finite floats (NaN / +-inf) as JSON ``null`` and genuine
    optional fields as ``null`` too, so a ``None`` numeric must be *skipped*
    (never passed to ``wandb.log`` as ``None``). ``bool`` is excluded because
    ``True``/``False`` are logged explicitly as ``1.0``/``0.0`` where wanted,
    not smuggled in as numbers.
    """
    return (
        isinstance(x, (int, float))
        and not isinstance(x, bool)
        and math.isfinite(x)
    )


def _add(out: dict, key: str, value: Any) -> None:
    """Insert ``key -> value`` into ``out`` iff ``value`` is a finite number.

    The one-liner used everywhere below to honor the "skip null numerics" rule:
    a ``null`` (``None``) or non-finite field simply never reaches wandb.
    """
    if _is_finite(value):
        out[key] = value


class WandbBridge:
    """Stateful translator from NDJSON events to ``wandb.log`` calls.

    Holds the (lazily created) wandb run, the per-iteration accumulators for the
    events that are logged as histograms/tables rather than scalars
    (``selfplay_game``, ``batch_forward``, ``eval_game``), and a rolling list of
    warnings mirrored into ``run.summary``. Construct it with the imported
    ``wandb`` module and feed it parsed events via :meth:`handle`.
    """

    def __init__(self, wandb_mod: Any) -> None:
        self.wandb = wandb_mod
        self.run: Any = None
        self.initialized = False
        self.finished = False
        # Per-iter accumulators, keyed by iteration index.
        self._sp_games: dict[Any, dict[str, list]] = {}
        self._batch: dict[Any, dict[str, Any]] = {}
        self._eval_games: dict[Any, list[dict]] = {}
        self._warnings: list[dict[str, str]] = []

    # -- run lifecycle ------------------------------------------------------
    def _init_run(self, config: Optional[dict] = None) -> None:
        """Call ``wandb.init`` once, then declare per-section x-axes.

        Precedence is env > NDJSON ``run_start.config``: the env-derived
        ``project``/``entity``/``name``/``group``/``mode`` always win, while the
        NDJSON config only fills the ``config`` payload (backfilled later if this
        init happened mid-run before ``run_start`` was seen).
        """
        if self.initialized:
            return
        wandb = self.wandb
        kwargs: dict[str, Any] = dict(
            project=os.environ.get("WANDB_PROJECT", "quoridor-az"),
            entity=os.environ.get("WANDB_ENTITY"),      # None -> default entity
            name=os.environ.get("WANDB_NAME"),          # None -> auto-name
            group=os.environ.get("WANDB_GROUP"),
            mode=os.environ.get("WANDB_MODE", "online"),  # honor offline/disabled
        )
        if config:
            kwargs["config"] = config
        self.run = wandb.init(**kwargs)
        self.initialized = True
        self._define_metrics()

    def _define_metrics(self) -> None:
        """Bind each section's metrics to its step x-axis (post-init)."""
        wandb = self.wandb
        wandb.define_metric("iter/step")
        wandb.define_metric("train/global_step")
        for pfx in _ITER_PREFIXES:
            wandb.define_metric(f"{pfx}/*", step_metric="iter/step")
        wandb.define_metric("train/*", step_metric="train/global_step")

    def _ensure_init(self) -> None:
        """Guarantee a run exists before any log (env-only config if mid-run)."""
        if not self.initialized:
            self._init_run(config=None)

    def finish(self) -> None:
        """Close the wandb run exactly once (idempotent, never raises)."""
        if self.finished:
            return
        self.finished = True
        try:
            if self.initialized and self.wandb is not None:
                self.wandb.finish()
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[wandb_bridge] wandb.finish() failed: {exc!r}", file=sys.stderr)

    # -- dispatch -----------------------------------------------------------
    # event name -> handler method name.
    _DISPATCH = {
        "run_start": "_on_run_start",
        "selfplay_game": "_on_selfplay_game",
        "selfplay_phase": "_on_selfplay_phase",
        "batch_forward": "_on_batch_forward",
        "buffer_state": "_on_buffer_state",
        "train_step": "_on_train_step",
        "train_epoch": "_on_train_epoch",
        "eval_game": "_on_eval_game",
        "eval_match": "_on_eval_match",
        # The anchor pool is the ONLY thing that decides promotions in prod11
        # (35 of 41 evals cleared the main gate and every one was vetoed), and
        # it was entirely absent from _DISPATCH: every pool_veto was printed to
        # stderr as an "unknown event type" and dropped. The dashboard showed
        # eval/win_rate >= threshold with eval/promoted flat at 0 and no reason.
        "pool_rung": "_on_pool_rung",
        "pool_veto": "_on_pool_veto",
        "promotion": "_on_promotion",
        "iter": "_on_iter",
        "run_summary": "_on_run_summary",
        "warning": "_on_warning",
    }

    def handle(self, ev: dict) -> bool:
        """Route one parsed event; return True iff the bridge should stop.

        Unknown event types are logged to stderr and skipped (forward-compat) —
        never a crash. Only ``run_summary`` returns True (clean termination).
        """
        etype = ev.get("event")
        name = self._DISPATCH.get(etype)
        if name is None:
            print(
                f"[wandb_bridge] skipping unknown event type {etype!r} "
                f"(seq={ev.get('seq')})",
                file=sys.stderr,
            )
            return False
        return bool(getattr(self, name)(ev))

    # -- per-iter accumulator flushes --------------------------------------
    def _flush_selfplay(self, it: Any) -> None:
        """Emit the accumulated ``selfplay_game`` histograms + result counts."""
        acc = self._sp_games.pop(it, None)
        if not acc:
            return
        self._ensure_init()
        log: dict[str, Any] = {}
        _add(log, "iter/step", it)
        if acc["plies"]:
            log["selfplay/plies_hist"] = self.wandb.Histogram(acc["plies"])
        if acc["samples"]:
            log["selfplay/samples_per_game_hist"] = self.wandb.Histogram(acc["samples"])
        if acc["results"]:
            counts = Counter(acc["results"])
            for kind in _RESULT_KINDS:
                log[f"selfplay/result_{kind}"] = counts.get(kind, 0)
            # Forward-compat: surface any result label not in the known set too.
            for kind, n in counts.items():
                if kind not in _RESULT_KINDS:
                    log[f"selfplay/result_{kind}"] = n
        self._emit(log)

    def _flush_batch(self, it: Any) -> None:
        """Emit the accumulated ``batch_forward`` histograms + carry count."""
        acc = self._batch.pop(it, None)
        if not acc:
            return
        self._ensure_init()
        log: dict[str, Any] = {}
        _add(log, "iter/step", it)
        if acc["batch_size"]:
            log["sys/batch_size_hist"] = self.wandb.Histogram(acc["batch_size"])
        if acc["n_waves"]:
            log["sys/n_waves_hist"] = self.wandb.Histogram(acc["n_waves"])
        log["sys/carry_count"] = acc["carried"]
        self._emit(log)

    def _emit(self, log: dict) -> None:
        """Log ``log`` iff it carries at least one metric (not just an x-axis)."""
        if not log:
            return
        metrics = [k for k in log if k not in ("iter/step", "train/global_step")]
        if not metrics:
            return
        self.wandb.log(log)

    # -- event handlers -----------------------------------------------------
    # run_start envelope/meta keys that are NOT hyperparameters (handled below).
    _RUN_START_META = frozenset(
        {"event", "t", "seq", "config", "config_kv", "provenance", "nn_env"}
    )

    def _on_run_start(self, ev: dict) -> bool:
        # The Rust drivers emit hyperparameters as FLAT scalar keys on the
        # run_start event (not a nested ``config`` object), so fold every
        # non-meta field into the wandb config; a nested ``config`` dict, if
        # present, takes precedence.
        config = {k: v for k, v in ev.items() if k not in self._RUN_START_META}
        config.update(ev.get("config") or {})
        if not self.initialized:
            self._init_run(config=config if config else None)
        elif config:
            # Started mid-run before run_start: backfill the config now.
            try:
                self.wandb.config.update(config, allow_val_change=True)
            except Exception as exc:  # pragma: no cover - defensive
                print(f"[wandb_bridge] config.update failed: {exc!r}", file=sys.stderr)
        # Stash the flat config_kv string and provenance/nn_env as config too.
        extra: dict[str, Any] = {}
        if ev.get("config_kv") is not None:
            extra["config_kv"] = ev["config_kv"]
        if ev.get("provenance") is not None:
            extra["provenance"] = ev["provenance"]
        if isinstance(ev.get("nn_env"), dict):
            extra["nn_env"] = ev["nn_env"]
        if extra:
            try:
                self.wandb.config.update(extra, allow_val_change=True)
            except Exception as exc:  # pragma: no cover - defensive
                print(f"[wandb_bridge] config.update failed: {exc!r}", file=sys.stderr)
        return False

    def _on_selfplay_game(self, ev: dict) -> bool:
        it = ev.get("iter")
        acc = self._sp_games.setdefault(it, {"plies": [], "samples": [], "results": []})
        if _is_finite(ev.get("plies")):
            acc["plies"].append(ev["plies"])
        if _is_finite(ev.get("n_samples")):
            acc["samples"].append(ev["n_samples"])
        if ev.get("result") is not None:
            acc["results"].append(ev["result"])
        return False

    def _on_selfplay_phase(self, ev: dict) -> bool:
        it = ev.get("iter")
        # Flush the per-game histograms first (preceding log call at this iter).
        self._flush_selfplay(it)
        self._ensure_init()
        log: dict[str, Any] = {}
        _add(log, "iter/step", it)
        _add(log, "selfplay/samples_added", ev.get("samples_added"))
        _add(log, "selfplay/games_played", ev.get("games_played"))
        _add(log, "selfplay/mean_plies", ev.get("mean_plies"))
        _add(log, "selfplay/win_p0_fraction", ev.get("win_p0_fraction"))
        _add(log, "selfplay/cap_game_fraction", ev.get("cap_game_fraction"))
        _add(log, "sys/positions", ev.get("positions"))
        _add(log, "sys/batches", ev.get("batches"))
        _add(log, "sys/mean_batch", ev.get("mean_batch"))
        _add(log, "sys/positions_per_sec", ev.get("positions_per_sec"))
        _add(log, "sys/selfplay_secs", ev.get("selfplay_secs"))
        _add(log, "sys/games_per_sec", ev.get("games_per_sec"))
        self._emit(log)
        return False

    def _on_batch_forward(self, ev: dict) -> bool:
        it = ev.get("iter")
        acc = self._batch.setdefault(
            it, {"batch_size": [], "n_waves": [], "carried": 0}
        )
        if _is_finite(ev.get("batch_size")):
            acc["batch_size"].append(ev["batch_size"])
        if _is_finite(ev.get("n_waves")):
            acc["n_waves"].append(ev["n_waves"])
        if ev.get("carried"):
            acc["carried"] += 1
        return False

    def _on_buffer_state(self, ev: dict) -> bool:
        self._ensure_init()
        log: dict[str, Any] = {}
        _add(log, "iter/step", ev.get("iter"))
        _add(log, "buffer/len", ev.get("buffer_len"))
        _add(log, "buffer/capacity", ev.get("buffer_capacity"))
        _add(log, "buffer/occupancy", ev.get("occupancy_fraction"))
        _add(log, "buffer/evicted", ev.get("evicted"))
        self._emit(log)
        return False

    def _on_train_step(self, ev: dict) -> bool:
        # train's x-axis is train/global_step — NOT iter/step.
        self._ensure_init()
        log: dict[str, Any] = {}
        _add(log, "train/global_step", ev.get("global_step"))
        _add(log, "train/total", ev.get("total"))
        _add(log, "train/policy_ce", ev.get("policy_ce"))
        _add(log, "train/policy_kl", ev.get("policy_kl"))
        _add(log, "train/value_mse", ev.get("value_mse"))
        _add(log, "train/lr", ev.get("lr"))
        _add(log, "train/grad_norm", ev.get("grad_norm"))  # skipped if null
        self._emit(log)
        return False

    def _on_train_epoch(self, ev: dict) -> bool:
        self._ensure_init()
        log: dict[str, Any] = {}
        _add(log, "iter/step", ev.get("iter"))
        _add(log, "train_epoch/mean_total", ev.get("mean_total"))
        _add(log, "train_epoch/mean_policy_ce", ev.get("mean_policy_ce"))
        _add(log, "train_epoch/mean_policy_kl", ev.get("mean_policy_kl"))
        _add(log, "train_epoch/mean_value_mse", ev.get("mean_value_mse"))
        _add(log, "train_epoch/mean_lr", ev.get("mean_lr"))
        _add(log, "train_epoch/n_batches", ev.get("n_batches"))
        _add(log, "sys/train_secs", ev.get("train_secs"))
        self._emit(log)
        return False

    def _on_eval_game(self, ev: dict) -> bool:
        self._eval_games.setdefault(ev.get("iter"), []).append(ev)
        return False

    def _on_eval_match(self, ev: dict) -> bool:
        it = ev.get("iter")
        self._ensure_init()
        log: dict[str, Any] = {}
        _add(log, "iter/step", it)
        _add(log, "eval/win_rate", ev.get("win_rate"))
        _add(log, "eval/elo_diff", ev.get("elo_diff"))
        _add(log, "eval/wins", ev.get("challenger_wins"))
        _add(log, "eval/losses", ev.get("champion_wins"))
        _add(log, "eval/draws", ev.get("draws"))
        _add(log, "eval/score", ev.get("challenger_score"))
        _add(log, "eval/decisive_rate", ev.get("decisive_rate"))
        log["eval/promoted"] = 1.0 if ev.get("promoted") else 0.0
        # win_rate_se is the SE of THIS match measured from its own pentanomial,
        # not sqrt(0.25/n). Chart it as the error band on eval/win_rate: the
        # colour-swapped CRN pairing makes the true SE ~0.037 at 100 games, not
        # the 0.050 the config comments assume.
        _add(log, "eval/win_rate_se", ev.get("win_rate_se"))
        # 1 => the SPRT stopped early, so win_rate/elo_diff are computed on a
        # TRUNCATED sample and are biased outward in the direction of the
        # crossing. Never average elo_diff over a set filtered by the verdict.
        log["eval/sprt_early"] = 1.0 if ev.get("sprt_early") else 0.0
        _add(log, "eval/wr_by_color_p0", ev.get("wr_by_color_p0"))
        _add(log, "eval/wr_by_color_p1", ev.get("wr_by_color_p1"))
        _add(log, "sys/eval_secs", ev.get("eval_secs"))
        # Optional per-game record table for this eval match.
        games = self._eval_games.pop(it, None)
        if games:
            try:
                cols = ["pair_index", "challenger_color", "winner", "pair_seed"]
                table = self.wandb.Table(columns=cols)
                for g in games:
                    table.add_data(
                        g.get("pair_index"),
                        g.get("challenger_color"),
                        g.get("winner"),
                        g.get("pair_seed"),
                    )
                log["eval/game_records"] = table
            except Exception as exc:  # pragma: no cover - defensive
                print(f"[wandb_bridge] eval table build failed: {exc!r}", file=sys.stderr)
        self._emit(log)
        if self.run is not None and ev.get("reason") is not None:
            try:
                self.run.summary["eval/last_reason"] = ev["reason"]
            except Exception:  # pragma: no cover - defensive
                pass
        return False

    def _on_pool_rung(self, ev: dict) -> bool:
        """One anchor-pool rung reading, WITH its measured standard error.

        The rung win-rate is charted per anchor so the pool stops being a single
        opaque aggregate. ``win_rate_se`` comes from the rung's own pentanomial;
        on prod11 the per-rung measurement noise ranged 0.046 to 0.122 across
        anchors (N_eff 56 down to 5 of 100 games), which is why the raw 0.45
        floor behaved like a coin flip on the noisy rungs.
        """
        self._ensure_init()
        anchor = str(ev.get("anchor", "?")).rsplit("/", 1)[-1].removesuffix(".pt")
        log: dict[str, Any] = {}
        _add(log, "iter/step", ev.get("iter"))
        _add(log, f"pool/{anchor}/win_rate", ev.get("win_rate"))
        _add(log, f"pool/{anchor}/win_rate_se", ev.get("win_rate_se"))
        _add(log, f"pool/{anchor}/n_games", ev.get("n_games"))
        # Pair-outcome spread: a rung whose pairs all land in one bin is one
        # game replayed N times, not N games.
        decisive = (ev.get("penta_ll", 0) + ev.get("penta_ld", 0)
                    + ev.get("penta_wd", 0) + ev.get("penta_ww", 0))
        pairs = decisive + ev.get("penta_mid", 0)
        if pairs:
            log[f"pool/{anchor}/decisive_pair_rate"] = decisive / pairs
        self._emit(log)
        return False

    def _on_pool_veto(self, ev: dict) -> bool:
        """Aggregate anchor-pool veto — the actual promotion decision in prod11."""
        self._ensure_init()
        log: dict[str, Any] = {}
        _add(log, "iter/step", ev.get("iter"))
        _add(log, "pool/anchor_win_rate", ev.get("anchor_win_rate"))
        _add(log, "pool/anchor_games", ev.get("anchor_games"))
        log["pool/veto"] = 1.0
        self._emit(log)
        return False

    def _on_promotion(self, ev: dict) -> bool:
        self._ensure_init()
        log: dict[str, Any] = {}
        _add(log, "iter/step", ev.get("iter"))
        _add(log, "iter/promotion_gain", ev.get("promotion_elo_gain"))
        _add(log, "iter/champion_elo", ev.get("champion_elo"))
        self._emit(log)
        if self.run is not None and _is_finite(ev.get("promotions_total")):
            try:
                self.run.summary["promotions"] = ev["promotions_total"]
            except Exception:  # pragma: no cover - defensive
                pass
        return False

    def _on_iter(self, ev: dict) -> bool:
        # Canonical per-iteration tick: flush any pending histograms for this
        # iter FIRST, then log the iter-level scalars at the same x value.
        it = ev.get("iter")
        self._flush_selfplay(it)
        self._flush_batch(it)
        self._ensure_init()
        log: dict[str, Any] = {}
        _add(log, "iter/step", it)
        _add(log, "iter/champion_elo", ev.get("champion_elo"))
        _add(log, "sys/iter_secs", ev.get("iter_secs"))
        self._emit(log)
        return False

    def _on_run_summary(self, ev: dict) -> bool:
        self._ensure_init()
        summ: dict[str, Any] = {}
        _add(summ, "run/iterations_run", ev.get("iterations_run"))
        _add(summ, "run/promotions", ev.get("promotions"))
        _add(summ, "run/final_champion_elo", ev.get("final_champion_elo"))
        _add(summ, "run/final_loss", ev.get("final_loss"))
        _add(summ, "run/final_mean_game_length", ev.get("final_mean_game_length"))
        _add(summ, "run/total_samples", ev.get("total_samples"))
        _add(summ, "run/final_train_step", ev.get("final_train_step"))
        if self.run is not None and summ:
            try:
                self.run.summary.update(summ)
            except Exception as exc:  # pragma: no cover - defensive
                print(f"[wandb_bridge] summary.update failed: {exc!r}", file=sys.stderr)
        self.finish()
        return True  # terminate the tail loop cleanly (exit 0)

    def _on_warning(self, ev: dict) -> bool:
        self._ensure_init()
        kind = str(ev.get("kind", "warning"))
        message = str(ev.get("message", ""))
        # wandb.alert only works online; never let a failure kill the bridge.
        try:
            self.wandb.alert(title=kind, text=message)
        except Exception:
            pass
        self._warnings.append({"kind": kind, "message": message})
        print(f"[wandb_bridge] WARNING [{kind}] {message}", file=sys.stderr)
        if self.run is not None:
            try:
                self.run.summary["warnings"] = self._warnings
            except Exception:  # pragma: no cover - defensive
                pass
        return False


# -- NDJSON tailing ---------------------------------------------------------
def _process_line(line: str, bridge: WandbBridge) -> bool:
    """Parse and dispatch one complete NDJSON line; return True to stop.

    Wrapped so one malformed line or one throwing handler can never kill the
    bridge — bad lines are reported to stderr and skipped.
    """
    line = line.strip()
    if not line:
        return False
    try:
        ev = json.loads(line)
    except json.JSONDecodeError:
        # A complete '\n'-terminated line that still won't parse is corrupt
        # (a mid-flush partial has no newline yet and is buffered upstream).
        print("[wandb_bridge] skipping undecodable line", file=sys.stderr)
        return False
    if not isinstance(ev, dict):
        print("[wandb_bridge] skipping non-object line", file=sys.stderr)
        return False
    try:
        return bridge.handle(ev)
    except Exception as exc:  # never crash on a single bad event
        print(
            f"[wandb_bridge] error handling event {ev.get('event')!r}: {exc!r}",
            file=sys.stderr,
        )
        return False


def _tail(
    path: str,
    bridge: WandbBridge,
    follow: bool,
    from_start: bool,
    stop_flag: list,
) -> None:
    """Follow ``path`` line-by-line, forwarding complete lines to ``bridge``.

    Handles: seek-to-EOF for live attach (unless ``--from-start``); partial
    (non-newline-terminated) tail buffering; live-follow polling; and file
    truncation/rotation (reopen from 0 when the file shrinks below our offset).
    Returns on ``run_summary``, on EOF with ``--no-follow``, or when
    ``stop_flag[0]`` is set (by a signal handler).
    """
    # Wait for the file to appear when following (the Rust driver may spawn us
    # before it has created the metrics file).
    while follow and not os.path.exists(path) and not stop_flag[0]:
        time.sleep(POLL_INTERVAL)

    f = open(path, "r", encoding="utf-8", errors="replace")
    try:
        if not from_start:
            f.seek(0, os.SEEK_END)
        offset = f.tell()
        buf = ""
        while not stop_flag[0]:
            line = f.readline()
            if line == "":
                # Nothing new right now.
                if not follow:
                    break
                # Detect truncation / rotation: reopen from the top if the file
                # shrank below where we are reading.
                try:
                    size = os.stat(path).st_size
                except OSError:
                    size = offset
                if size < offset:
                    f.close()
                    f = open(path, "r", encoding="utf-8", errors="replace")
                    offset = 0
                    buf = ""
                    continue
                time.sleep(POLL_INTERVAL)
                continue

            offset = f.tell()
            buf += line
            if not buf.endswith("\n"):
                # Partial line (writer mid-flush): keep it and prepend next read.
                continue
            complete, buf = buf, ""
            if _process_line(complete, bridge):
                return
    finally:
        f.close()


def main(argv: Optional[list] = None) -> int:
    """CLI entry point: parse args, init the bridge, and tail the events file.

    ``wandb`` is imported here (lazily) so the module stays import-safe without
    it. Returns 0 on clean termination (``run_summary``, EOF-with-``--no-follow``,
    or a caught signal).
    """
    parser = argparse.ArgumentParser(
        prog="python -m quoridor_az.wandb_bridge",
        description=(
            "Tail a Rust-emitted NDJSON metrics stream and forward every event "
            "to Weights & Biases. Env vars: WANDB_PROJECT (default quoridor-az), "
            "WANDB_ENTITY, WANDB_NAME, WANDB_GROUP, WANDB_MODE (default online), "
            "WANDB_API_KEY."
        ),
    )
    parser.add_argument(
        "ndjson_path",
        help="path to the NDJSON events file (e.g. metrics/events.ndjson)",
    )
    parser.add_argument(
        "--follow",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep tailing for new lines (default); --no-follow stops at EOF",
    )
    parser.add_argument(
        "--from-start",
        action="store_true",
        default=False,
        help="replay the whole file from offset 0 (default: seek to EOF)",
    )
    args = parser.parse_args(argv)

    # Lazy import: importing quoridor_az must never require wandb.
    import wandb  # noqa: PLC0415  (intentionally lazy)

    bridge = WandbBridge(wandb)
    stop_flag = [False]

    def _handler(signum, frame):  # noqa: ANN001, ARG001
        stop_flag[0] = True
        bridge.finish()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _handler)
    try:
        signal.signal(signal.SIGTERM, _handler)
    except (AttributeError, ValueError):
        # SIGTERM may be unavailable (e.g. some Windows contexts).
        pass

    try:
        _tail(args.ndjson_path, bridge, args.follow, args.from_start, stop_flag)
    finally:
        bridge.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
