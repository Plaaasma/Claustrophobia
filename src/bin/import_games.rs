//! `import_games` — convert community game records into OUR v2 sample shards
//! by replaying every move through OUR engine + encoder (the only sanctioned
//! path for producing `states.bin`: states are never fabricated).
//!
//! Input: JSONL at `QUORIDOR_GAMES`, one game per line, fixed shape
//! (`python/zeroink_to_games.py` emits it):
//!
//! ```json
//! {"winner":0|1|-1,"moves":["e2","e3h",...],
//!  "policies":[[act,prob,act,prob,...], ...]}
//! ```
//!
//! * `moves` — OUR notation, the moves actually played.
//! * `policies` — one sparse per-POSITION search distribution, already in OUR
//!   canonical 209-action space (`src/action.rs`), one per recorded position;
//!   `moves.len() == policies.len()` when the game-ending move is present, or
//!   `policies.len() - 1` when the tail move is unknown (move-cap draws).
//! * `winner` — OUR side index; `-1` = move-cap draw.
//!
//! Each position is re-encoded with [`quoridor::encode_into`] via
//! [`Sample::record`]; policy indices are validated against OUR legal mask
//! (entries our rules reject are dropped + the row renormalized — counted);
//! values are stamped with [`assign_values_discounted`]
//! (`QUORIDOR_VALUE_DISCOUNT`, default 0.99, matching the production farm) and
//! aux targets exactly mirror `selfgame`: moves-left/100 and the FINAL-position
//! race differential in the player frame.
//!
//! Output: v2 shard dirs `QUORIDOR_OUT_DIR/<prefix>_NNNNNN/selfplay_*.bin`,
//! whole games per shard, flushed once a shard holds >= `QUORIDOR_SHARD_SAMPLES`
//! (default 400). The first three shards are read back with
//! [`quoridor::read_samples`] and compared bit-exactly (round-trip check).

use std::env;
use std::io::BufRead;
use std::path::PathBuf;

use quoridor::sample::{assign_values_discounted, goal_distance, AUX_MOVES_LEFT_NORM};
use quoridor::{
    generate_all_moves, legal_mask, read_samples, write_samples, GameMeta, GameResult, GameState,
    Move, MoveBuf, Sample, ACTION_COUNT, DIST_NORM, GOAL,
};

fn env_str(k: &str, d: &str) -> String {
    env::var(k).unwrap_or_else(|_| d.to_string())
}
fn env_usize(k: &str, d: usize) -> usize {
    env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}
fn env_f32(k: &str, d: f32) -> f32 {
    env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}

/// Parse OUR notation ("e2" pawn dest / "e3h" wall) against the legal set
/// (same helper as `seed_selfplay`).
fn parse_move(input: &str, legal: &[Move]) -> Option<Move> {
    let t = input.trim().to_ascii_lowercase();
    let bytes = t.as_bytes();
    if bytes.len() == 3 {
        let (f, rk, o) = (bytes[0], bytes[1], bytes[2]);
        if (b'a'..=b'i').contains(&f) && (b'1'..=b'9').contains(&rk) && (o == b'h' || o == b'v') {
            let sc = (f - b'a') as usize;
            let sr = (rk - b'1') as usize;
            if sr < 8 && sc < 8 {
                let mv = Move::wall((sr * 8 + sc) as u8, o == b'h');
                return legal.iter().copied().find(|&m| m == mv);
            }
        }
        return None;
    }
    if bytes.len() == 2 && (b'a'..=b'i').contains(&bytes[0]) && (b'1'..=b'9').contains(&bytes[1]) {
        let c = (bytes[0] - b'a') as usize;
        let r = (bytes[1] - b'1') as usize;
        let mv = Move::step((r * 9 + c) as u8);
        return legal.iter().copied().find(|&m| m == mv);
    }
    None
}

struct ParsedGame {
    winner: i32,
    moves: Vec<String>,
    /// One sparse (canonical action, prob) row per recorded position.
    policies: Vec<Vec<(usize, f32)>>,
}

/// Hand-parse one fixed-shape game record (house style: no serde in-tree).
fn parse_game(line: &str) -> Option<ParsedGame> {
    let wk = line.find("\"winner\":")? + 9;
    let winner: i32 = line[wk..]
        .split(|c: char| c == ',' || c == '}')
        .next()?
        .trim()
        .parse()
        .ok()?;

    let mk = line.find("\"moves\":[")? + 9;
    let mend = line[mk..].find(']')? + mk;
    let moves: Vec<String> = line[mk..mend]
        .split(',')
        .map(|s| s.trim().trim_matches('"').to_string())
        .filter(|s| !s.is_empty())
        .collect();

    let pk = line.find("\"policies\":[")? + 12;
    let rest = &line[pk..];
    let mut policies = Vec::new();
    let mut i = 0usize;
    let b = rest.as_bytes();
    loop {
        while i < b.len() && (b[i] == b',' || b[i] == b' ') {
            i += 1;
        }
        if i >= b.len() || b[i] == b']' {
            break; // end of the outer array
        }
        if b[i] != b'[' {
            return None;
        }
        let close = rest[i..].find(']')? + i;
        let inner = &rest[i + 1..close];
        let mut row = Vec::new();
        let mut nums = inner.split(',').filter(|s| !s.trim().is_empty());
        loop {
            let a = match nums.next() {
                Some(t) => t.trim().parse::<usize>().ok()?,
                None => break,
            };
            let p = nums.next()?.trim().parse::<f32>().ok()?;
            if a >= ACTION_COUNT {
                return None;
            }
            row.push((a, p));
        }
        if row.is_empty() {
            return None;
        }
        policies.push(row);
        i = close + 1;
    }
    if policies.is_empty() {
        return None;
    }
    Some(ParsedGame {
        winner,
        moves,
        policies,
    })
}

#[derive(Default)]
struct Stats {
    games_in: usize,
    games_ok: usize,
    rejected_parse: usize,
    rejected_replay: usize,
    rejected_terminal: usize,
    rejected_policy: usize,
    draws: usize,
    samples: usize,
    shards: usize,
    /// Positions where at least one policy entry was our-illegal (dropped + renormalized).
    positions_policy_trimmed: usize,
    /// Total probability mass dropped that way (fidelity telemetry).
    policy_mass_dropped: f64,
}

/// Replay one parsed game; on success push its samples + meta. Returns why not.
fn convert_game(
    g: &ParsedGame,
    gamma: f32,
    stats: &mut Stats,
    samples_out: &mut Vec<Sample>,
    metas_out: &mut Vec<GameMeta>,
) -> Result<(), &'static str> {
    let n = g.policies.len();
    if !(g.moves.len() == n || g.moves.len() + 1 == n) {
        return Err("move/policy count mismatch");
    }
    if g.winner >= 0 && g.moves.len() != n {
        // Decisive games without a recovered final move still replay fine; the
        // final position is then one ply short. Allowed, but the terminal
        // checks below are skipped for them.
    }

    let mut s = GameState::start();
    let mut game_samples: Vec<Sample> = Vec::with_capacity(n);
    for (i, row) in g.policies.iter().enumerate() {
        if s.is_terminal() {
            return Err("position after terminal state");
        }
        // Validate policy entries against OUR legal mask; drop what our rules
        // reject and renormalize the remainder.
        let mask = legal_mask(&s);
        let mut kept: Vec<(usize, f32)> = Vec::with_capacity(row.len());
        let mut kept_mass = 0.0f32;
        let mut dropped = 0.0f32;
        for &(a, p) in row {
            if mask[a] {
                kept.push((a, p));
                kept_mass += p;
            } else {
                dropped += p;
            }
        }
        if kept.is_empty() || kept_mass <= 0.0 || dropped > 0.05 {
            return Err("policy row incompatible with our legal set");
        }
        if dropped > 0.0 {
            stats.positions_policy_trimmed += 1;
            stats.policy_mass_dropped += dropped as f64;
            for e in kept.iter_mut() {
                e.1 /= kept_mass;
            }
        }
        game_samples.push(Sample::record(&s, &kept));

        if i < g.moves.len() {
            let mut buf = MoveBuf::new();
            generate_all_moves(&s, &mut buf);
            let mv = parse_move(&g.moves[i], buf.as_slice()).ok_or("illegal/unparseable move")?;
            s.make_move(mv);
        }
    }

    // Terminal/winner verification when the game-ending move is present.
    let result = if g.winner >= 0 {
        if g.moves.len() == n {
            let w = if s.pawn[0] >= 72 {
                Some(0u8)
            } else if s.pawn[1] <= 8 {
                Some(1u8)
            } else {
                None
            };
            if w != Some(g.winner as u8) {
                return Err("terminal/winner mismatch after replay");
            }
        }
        GameResult::Win(g.winner as u8)
    } else {
        if s.is_terminal() {
            return Err("draw record reached a terminal state");
        }
        GameResult::CapDraw
    };

    // Value targets: our production discount ("win faster"), draws stay 0.
    assign_values_discounted(&mut game_samples, result, gamma);

    // Aux targets, exactly as selfgame computes them: moves-left / 100 (the
    // game has `n` plies total; sample i sits at ply i) and the FINAL-position
    // race differential in each sample's player frame.
    let final_dd0 = {
        let d0 = goal_distance(s.pawn[0], GOAL[0], s.hblock, s.vblock).unwrap_or(81) as f32;
        let d1 = goal_distance(s.pawn[1], GOAL[1], s.hblock, s.vblock).unwrap_or(81) as f32;
        ((d1 - d0) / DIST_NORM).clamp(-1.0, 1.0)
    };
    for (i, smp) in game_samples.iter_mut().enumerate() {
        smp.aux[0] = ((n - i) as f32 / AUX_MOVES_LEFT_NORM).min(1.0);
        smp.aux[1] = if smp.player == 0 { final_dd0 } else { -final_dd0 };
    }

    metas_out.push(GameMeta {
        start_index: samples_out.len(),
        n_moves: game_samples.len(),
        result,
    });
    stats.samples += game_samples.len();
    if g.winner < 0 {
        stats.draws += 1;
    }
    samples_out.extend(game_samples);
    Ok(())
}

/// Bit-exact round-trip comparison of a freshly written shard.
fn verify_roundtrip(dir: &std::path::Path, samples: &[Sample]) -> bool {
    let back = match read_samples(dir, "selfplay") {
        Ok(b) => b,
        Err(e) => {
            eprintln!("round-trip read failed at {}: {e}", dir.display());
            return false;
        }
    };
    if back.len() != samples.len() {
        return false;
    }
    for (a, b) in samples.iter().zip(back.iter()) {
        if a.player != b.player
            || a.value.to_bits() != b.value.to_bits()
            || a.aux.iter().zip(b.aux.iter()).any(|(x, y)| x.to_bits() != y.to_bits())
            || a.state.iter().zip(b.state.iter()).any(|(x, y)| x.to_bits() != y.to_bits())
            || a.policy.iter().zip(b.policy.iter()).any(|(x, y)| x.to_bits() != y.to_bits())
        {
            return false;
        }
    }
    true
}

fn main() {
    let games_path = env_str("QUORIDOR_GAMES", "runs/community_data/zeroink_games.jsonl");
    let out_root = PathBuf::from(env_str("QUORIDOR_OUT_DIR", "runs/zeroink_shards"));
    let prefix = env_str("QUORIDOR_PREFIX", "zi");
    let shard_target = env_usize("QUORIDOR_SHARD_SAMPLES", 400);
    let gamma = env_f32("QUORIDOR_VALUE_DISCOUNT", 0.99);

    let file = std::fs::File::open(&games_path)
        .unwrap_or_else(|e| panic!("cannot open {games_path}: {e}"));
    std::fs::create_dir_all(&out_root).expect("create out dir");

    let mut stats = Stats::default();
    let mut cur_samples: Vec<Sample> = Vec::new();
    let mut cur_metas: Vec<GameMeta> = Vec::new();
    let mut roundtrips_ok = 0usize;

    let mut flush = |samples: &mut Vec<Sample>, metas: &mut Vec<GameMeta>, stats: &mut Stats| {
        if samples.is_empty() {
            return;
        }
        let dir = out_root.join(format!("{prefix}_{:06}", stats.shards));
        let n = write_samples(&dir, "selfplay", samples, metas).expect("write shard");
        assert_eq!(n, samples.len());
        if stats.shards < 3 {
            if verify_roundtrip(&dir, samples) {
                roundtrips_ok += 1;
                println!("round-trip OK: {}", dir.display());
            } else {
                panic!("round-trip FAILED at {}", dir.display());
            }
        }
        stats.shards += 1;
        samples.clear();
        metas.clear();
    };

    for line in std::io::BufReader::new(file).lines().map_while(Result::ok) {
        if line.trim().is_empty() {
            continue;
        }
        stats.games_in += 1;
        let g = match parse_game(&line) {
            Some(g) => g,
            None => {
                stats.rejected_parse += 1;
                continue;
            }
        };
        match convert_game(&g, gamma, &mut stats, &mut cur_samples, &mut cur_metas) {
            Ok(()) => stats.games_ok += 1,
            Err("illegal/unparseable move") => stats.rejected_replay += 1,
            Err("terminal/winner mismatch after replay") => stats.rejected_terminal += 1,
            Err("policy row incompatible with our legal set") => stats.rejected_policy += 1,
            Err(_) => stats.rejected_parse += 1,
        }
        if cur_samples.len() >= shard_target {
            flush(&mut cur_samples, &mut cur_metas, &mut stats);
        }
        if stats.games_in % 4096 == 0 {
            println!(
                "... {} games in, {} ok, {} samples, {} shards",
                stats.games_in, stats.games_ok, stats.samples, stats.shards
            );
        }
    }
    flush(&mut cur_samples, &mut cur_metas, &mut stats);

    println!(
        "done: games_in={} games_ok={} draws={} samples={} shards={} gamma={gamma}\n\
         rejected: parse={} replay={} terminal={} policy={}\n\
         policy trim: positions={} mass_dropped={:.6}\n\
         round-trips verified: {roundtrips_ok}/3",
        stats.games_in,
        stats.games_ok,
        stats.draws,
        stats.samples,
        stats.shards,
        stats.rejected_parse,
        stats.rejected_replay,
        stats.rejected_terminal,
        stats.rejected_policy,
        stats.positions_policy_trimmed,
        stats.policy_mass_dropped,
    );
}
