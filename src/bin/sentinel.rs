//! `sentinel` — per-promotion ABSOLUTE-strength sentinel (`--features nn`).
//!
//! The self-play gate only ever measures the challenger against the CURRENT
//! champion, so a run can climb self-Elo while its absolute strength collapses
//! (the documented warm-start-forgetting incident: self-metrics rose, external
//! strength cratered, and nobody noticed for days). This bin is the antidote:
//! an EXTERNALLY-INVOKED probe (never wired into the trainer loop — zero
//! trainer overhead, never gates) that pits the current champion against a
//! FROZEN reference under opening-pair tournament conditions and emits a
//! machine-readable JSON verdict. Run it from a champion watcher (the
//! `champion_watcher.sh` mtime pattern) or by hand after each promotion;
//! regression detection latency drops from days to 1-3 promotion cycles.
//!
//! ## Modes
//! * `anchor` — gate the current champion vs a frozen anchor checkpoint (the
//!   16x192 warm-start snapshot is the intended primary anchor) with balanced
//!   opening pairs at a small budget (default 48 games @ 512 sims). Verdict:
//!   `regression = score < floor`.
//! * `ishtar` — NOT implemented here by policy: driving quoridor-ai.com
//!   involves an external third-party service and must not run without an
//!   explicit go. The full automation design (protocol, rate limits, failure
//!   handling) lives in `docs/sentinel_ishtar_design.md`; this mode prints a
//!   pointer and exits 2.
//!
//! ## Anchor-mode knobs (flag overrides env; env overrides default)
//! ```text
//!   --anchor    QUORIDOR_SENTINEL_ANCHOR   (REQUIRED)  frozen anchor .pt
//!   --champion  QUORIDOR_CHAMPION          (webapp/champion.pt) net under test
//!   --games     QUORIDOR_SENTINEL_GAMES    (48)   games, rounded down to pairs
//!   --sims      QUORIDOR_SENTINEL_SIMS     (512)  MCTS sims per move, both sides
//!   --book      QUORIDOR_SENTINEL_BOOK     (runs/openings/human_openings.jsonl)
//!                                          opening book; "" = legacy start-pos
//!   --floor     QUORIDOR_SENTINEL_FLOOR    (0.45) regression when score < floor
//!   --seed      QUORIDOR_SENTINEL_SEED     (20260707) master pair-seed stream
//!   --workers   QUORIDOR_WORKERS           (8)    concurrent eval games
//!   --batch-l   QUORIDOR_BATCH_L           (8)    within-tree wave width
//! ```
//!
//! ## Output + exit codes
//! ONE JSON object on stdout (machine target; human progress goes to stderr):
//! `{"mode":"anchor","score":..,"win_rate":..,"elo_diff":..,"penta":[..],
//!   "regression":bool,...}` where `score`/`win_rate`/`elo_diff` are the
//! CHAMPION-under-test's numbers vs the anchor (positive elo_diff = champion
//! stronger). Exit 0 = healthy, 3 = REGRESSION (script-friendly), 1 = load
//! error, 2 = usage error / unimplemented mode.
//!
//! ## Why the floor defaults to 0.45, not 0.5
//! The anchor is frozen while the champion drifts through net generations; the
//! sentinel is a tripwire for COLLAPSE (forgetting-class events are >= 10-20
//! points of score), not a gate. 0.45 at 24 pairs keeps the false-alarm rate
//! negligible while still firing within one probe on a real incident; ratchet
//! the floor upward (env) as the champion pulls away from the anchor.
//!
//! Run (Windows):
//! ```text
//! $env:LIBTORCH_USE_PYTORCH="1"
//! $env:PATH="...\torch\lib;$env:PATH"
//! cargo run --release --features nn --bin sentinel -- anchor --anchor runs/anchors/pretrained16x192.pt
//! ```

use std::env;
use std::time::{Duration, Instant};

use quoridor::nn::TchEvaluator;
use quoridor::parallel::{run_parallel_eval_match_openings, BatchingServer};
use quoridor::{
    elo_from_score, load_opening_book, opening_starts, EvalConfig, GameState, Rng,
};

/// `--key value` flag lookup over raw args (first match wins), else env, else default.
fn knob(args: &[String], flag: &str, env_key: &str, default: &str) -> String {
    if let Some(p) = args.iter().position(|a| a == flag) {
        if let Some(v) = args.get(p + 1) {
            return v.clone();
        }
        eprintln!("sentinel: {flag} needs a value");
        std::process::exit(2);
    }
    env::var(env_key).unwrap_or_else(|_| default.to_string())
}

fn knob_u64(args: &[String], flag: &str, env_key: &str, default: u64) -> u64 {
    let s = knob(args, flag, env_key, &default.to_string());
    s.parse().unwrap_or_else(|_| {
        eprintln!("sentinel: cannot parse `{s}` for {flag}/{env_key}");
        std::process::exit(2);
    })
}

fn knob_f64(args: &[String], flag: &str, env_key: &str, default: f64) -> f64 {
    let s = knob(args, flag, env_key, &default.to_string());
    s.parse().unwrap_or_else(|_| {
        eprintln!("sentinel: cannot parse `{s}` for {flag}/{env_key}");
        std::process::exit(2);
    })
}

/// Minimal JSON string escaping for the paths we embed in the verdict.
fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mode = args.first().map(String::as_str).unwrap_or("");
    match mode {
        "anchor" => run_anchor(&args[1..]),
        "ishtar" => {
            eprintln!(
                "sentinel: the Ishtar-Short probe is DESIGNED but not implemented — driving \
                 quoridor-ai.com needs an explicit go (external third-party service). \
                 See docs/sentinel_ishtar_design.md for the full automation design."
            );
            std::process::exit(2);
        }
        other => {
            eprintln!(
                "usage: sentinel <anchor|ishtar> [--anchor <pt>] [--champion <pt>] [--games N] \
                 [--sims N] [--book <jsonl|''>] [--floor F] [--seed N] [--workers N] [--batch-l N]\n\
                 (got mode `{other}`)"
            );
            std::process::exit(2);
        }
    }
}

fn run_anchor(args: &[String]) {
    let anchor_path = knob(args, "--anchor", "QUORIDOR_SENTINEL_ANCHOR", "");
    if anchor_path.is_empty() {
        eprintln!(
            "sentinel anchor: --anchor <frozen .pt> (or QUORIDOR_SENTINEL_ANCHOR) is required \
             — the frozen 16x192 warm-start snapshot is the intended primary anchor"
        );
        std::process::exit(2);
    }
    let champion_path = knob(args, "--champion", "QUORIDOR_CHAMPION", "webapp/champion.pt");
    let games = knob_u64(args, "--games", "QUORIDOR_SENTINEL_GAMES", 48) as u32;
    let n_sims = (knob_u64(args, "--sims", "QUORIDOR_SENTINEL_SIMS", 512) as u32).max(1);
    let book_path = knob(
        args,
        "--book",
        "QUORIDOR_SENTINEL_BOOK",
        "runs/openings/human_openings.jsonl",
    );
    let floor = knob_f64(args, "--floor", "QUORIDOR_SENTINEL_FLOOR", 0.45);
    let seed = knob_u64(args, "--seed", "QUORIDOR_SENTINEL_SEED", 20_260_707);
    let workers = (knob_u64(args, "--workers", "QUORIDOR_WORKERS", 8) as usize).max(1);
    let batch_l = (knob_u64(args, "--batch-l", "QUORIDOR_BATCH_L", 8) as usize).max(1);

    // Opening-pair starts: uniform over the book's distinct fully-replayable
    // lines (the same helper the orchestrator gate uses). An empty/failed book
    // degrades to the legacy start position with a loud stderr note — a
    // sentinel that silently changed its measurement basis would be worse
    // than one that runs slightly color-blind.
    let starts: Vec<GameState> = if book_path.is_empty() {
        eprintln!("sentinel anchor: NO opening book (legacy start-pos pairs)");
        Vec::new()
    } else {
        match load_opening_book(&book_path) {
            Ok(book) => {
                let s = opening_starts(&book);
                eprintln!(
                    "sentinel anchor: {} distinct opening starts from {} lines ({book_path})",
                    s.len(),
                    book.len()
                );
                if s.is_empty() {
                    eprintln!("sentinel anchor: book yielded no clean starts — start-pos pairs");
                }
                s
            }
            Err(e) => {
                eprintln!("sentinel anchor: book load FAILED ({book_path}): {e} — start-pos pairs");
                Vec::new()
            }
        }
    };

    // Roles: the ANCHOR takes the "champion" slot, the CURRENT champion takes
    // the "challenger" slot — so every challenger_* statistic reads as "the
    // net under test", and `elo_diff > 0` means the champion is stronger than
    // the frozen anchor.
    let device = quoridor::nn::select_device();
    let b_max = workers * batch_l;
    // ANCHOR IS 16-PLANE, pinned EXPLICITLY: frozen anchors predate the v20
    // encoding, and `QUORIDOR_PLANES` (the main-net default) must never
    // re-shape a fixed reference point. The champion below keeps the env
    // default so a 20p champion measures against the same 16p anchor.
    let anchor_ev =
        match TchEvaluator::with_config_capacity_planes(&anchor_path, device, false, b_max, 16) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("sentinel anchor: failed to load anchor {anchor_path}: {e}");
            std::process::exit(1);
        }
    };
    let champ_ev = match TchEvaluator::with_config_capacity(&champion_path, device, false, b_max) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("sentinel anchor: failed to load champion {champion_path}: {e}");
            std::process::exit(1);
        }
    };
    let anchor_server = BatchingServer::new(anchor_ev, Duration::from_micros(300));
    let champ_server = BatchingServer::new(champ_ev, Duration::from_micros(300));

    // Tournament conditions (the eval module's noise-free defaults) at the
    // sentinel budget. race_shortcut: decided foot races measure nothing.
    let cfg = EvalConfig {
        n_games: games,
        n_sims,
        move_cap: 400,
        race_shortcut: true,
        ..EvalConfig::default()
    };
    let n_pairs = (games / 2) as usize;
    let mut rng = Rng::new(seed.max(1));
    let pair_seeds: Vec<u64> = (0..n_pairs).map(|_| rng.next_u64()).collect();

    eprintln!(
        "sentinel anchor: {champion_path} (under test) vs {anchor_path} (frozen) | \
         {n_pairs} pairs @ {n_sims} sims | floor {floor} | workers {workers} x batch_l {batch_l}"
    );
    let started = Instant::now();
    let pm = run_parallel_eval_match_openings(
        &anchor_server,
        &champ_server,
        &cfg,
        &pair_seeds,
        &starts,
        workers,
        batch_l,
    );
    let secs = started.elapsed().as_secs_f64();
    drop(champ_server);
    drop(anchor_server);

    let r = pm.result;
    let score = r.challenger_score();
    let win_rate = r.challenger_win_rate();
    let elo_diff = elo_from_score(win_rate);
    let regression = win_rate < floor;

    eprintln!(
        "sentinel anchor: champion W/L/D = {}/{}/{} | score {score:.1}/{} | win_rate {win_rate:.4} \
         | elo {elo_diff:+.1} | penta {:?} | {secs:.0}s | {}",
        r.challenger_wins,
        r.champion_wins,
        r.draws,
        r.n_games,
        pm.penta,
        if regression { "REGRESSION" } else { "OK" }
    );

    // THE machine artifact: one JSON object on stdout.
    println!(
        "{{\"mode\":\"anchor\",\"champion\":\"{}\",\"anchor\":\"{}\",\"n_games\":{},\"pairs\":{},\
         \"wins\":{},\"losses\":{},\"draws\":{},\"score\":{score},\"win_rate\":{win_rate},\
         \"elo_diff\":{elo_diff},\"penta\":[{},{},{},{},{}],\"n_openings\":{},\"n_sims\":{n_sims},\
         \"seed\":{seed},\"floor\":{floor},\"regression\":{regression},\"secs\":{secs}}}",
        json_escape(&champion_path),
        json_escape(&anchor_path),
        r.n_games,
        pm.pairs(),
        r.challenger_wins,
        r.champion_wins,
        r.draws,
        pm.penta[0],
        pm.penta[1],
        pm.penta[2],
        pm.penta[3],
        pm.penta[4],
        starts.len(),
    );

    if regression {
        std::process::exit(3);
    }
}
