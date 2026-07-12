//! `seed_selfplay` — targeted self-play from LOST-GAME positions (KataGo-style
//! "hint positions"), the sound way to learn from external-opponent defeats.
//!
//! Raw imported games make BAD training data (one-hot policy targets imitate
//! the losing moves at full confidence). Instead: replay each lost game, take
//! seed positions from the phase where the loss developed, and play FRESH
//! full-quality self-play games FROM those positions with the current champion
//! — proper search-distribution policy targets + real outcomes, concentrated
//! exactly in our observed failure regions.
//!
//! Input:  JSONL at `QUORIDOR_LOSSES` (default `external/losses/pending.jsonl`),
//!         one `{"moves":["e2","e3h",...],"winner":0|1}` per line (OUR notation,
//!         OUR winner side; the bridge writes these on every real loss).
//! Output: one v2 sample shard at `QUORIDOR_OUT` (states/policies/values/
//!         players/aux blobs + manifest), ready for the trainer's ingest dir.
//!
//! Env knobs mirror gen_selfplay: QUORIDOR_CHAMPION, QUORIDOR_DEVICE,
//! QUORIDOR_NSIMS, QUORIDOR_BATCH_L, QUORIDOR_GUMBEL_M, QUORIDOR_FPU,
//! QUORIDOR_Q_MIX, QUORIDOR_FORCED_K, QUORIDOR_VALUE_DISCOUNT,
//! QUORIDOR_RESIGN(_THRESHOLD), QUORIDOR_TREE_REUSE, QUORIDOR_RACE,
//! QUORIDOR_SEED, plus QUORIDOR_SEEDS_PER_GAME (default 6) and
//! QUORIDOR_GAMES_PER_SEED (default 2).

use std::env;
use std::io::BufRead;

use quoridor::mcts::BatchedConfig;
use quoridor::nn::{select_device, TchEvaluator};
use quoridor::{
    generate_all_moves, play_self_play_game_batched, write_samples, CapScoring, GameConfig,
    GameMeta, GameState, Move, MoveBuf, Rng,
};

fn env_u64(k: &str, d: u64) -> u64 {
    env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}
fn env_f32(k: &str, d: f32) -> f32 {
    env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}

/// Parse OUR notation ("e2" pawn dest / "e3h" wall) against the legal set.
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

/// Extremely small JSON reader for our fixed record shape (no serde in-tree).
fn parse_record(line: &str) -> Option<(Vec<String>, u8)> {
    let moves_start = line.find("\"moves\"")? + 7;
    let lb = line[moves_start..].find('[')? + moves_start;
    let rb = line[lb..].find(']')? + lb;
    let moves: Vec<String> = line[lb + 1..rb]
        .split(',')
        .map(|s| s.trim().trim_matches('"').to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let w_start = line.find("\"winner\"")? + 8;
    let winner = line[w_start..]
        .chars()
        .find(|c| c.is_ascii_digit())?
        .to_digit(10)? as u8;
    Some((moves, winner))
}

fn main() {
    let losses_path = env::var("QUORIDOR_LOSSES")
        .unwrap_or_else(|_| "external/losses/pending.jsonl".to_string());
    let out_dir = env::var("QUORIDOR_OUT").unwrap_or_else(|_| "runs/farm/seed_shard".to_string());
    let champion =
        env::var("QUORIDOR_CHAMPION").unwrap_or_else(|_| "runs/farm/champion.pt".to_string());
    let seeds_per_game = env_u64("QUORIDOR_SEEDS_PER_GAME", 6) as usize;
    let games_per_seed = env_u64("QUORIDOR_GAMES_PER_SEED", 2) as u32;
    let batch_l = env_u64("QUORIDOR_BATCH_L", 8) as usize;

    let file = match std::fs::File::open(&losses_path) {
        Ok(f) => f,
        Err(_) => {
            println!("no losses file at {losses_path}; nothing to do");
            return;
        }
    };
    let games: Vec<(Vec<String>, u8)> = std::io::BufReader::new(file)
        .lines()
        .map_while(Result::ok)
        .filter_map(|l| parse_record(&l))
        .collect();
    if games.is_empty() {
        println!("losses file empty; nothing to do");
        return;
    }
    println!("{} lost game(s) to mine for seed positions", games.len());

    // Self-play config mirroring the production generator.
    let mut cfg = GameConfig {
        move_cap: env_u64("QUORIDOR_MOVECAP", 100) as u32,
        cap_scoring: CapScoring::GoalDistance,
        use_root_noise: true,
        tree_reuse: env::var("QUORIDOR_TREE_REUSE").ok().as_deref() == Some("1"),
        race_shortcut: env::var("QUORIDOR_RACE").ok().as_deref() == Some("1"),
        value_discount: env_f32("QUORIDOR_VALUE_DISCOUNT", 1.0),
        full_search_prob: 1.0, // every move recorded: seeds are precious
        cheap_sims: 0,
        forced_k: env_f32("QUORIDOR_FORCED_K", 0.0),
        gumbel_m: env_u64("QUORIDOR_GUMBEL_M", 0) as usize,
        q_mix: env_f32("QUORIDOR_Q_MIX", 0.0),
        opening_random_plies: 0, // starts are the seeds themselves
        ..Default::default()
    };
    cfg.params.n_sims = env_u64("QUORIDOR_NSIMS", 256) as u32;
    cfg.params.resign.enabled = env::var("QUORIDOR_RESIGN").ok().as_deref() == Some("1");
    cfg.params.resign.threshold = env_f32("QUORIDOR_RESIGN_THRESHOLD", -0.8) as f64;

    let device = select_device();
    let ev = TchEvaluator::with_config_capacity(&champion, device, false, batch_l.max(1))
        .expect("champion load");
    let bcfg = BatchedConfig::new(batch_l.max(1));
    let mut rng = Rng::new(env_u64("QUORIDOR_SEED", 0x5EED_5EED));

    let mut samples = Vec::new();
    let mut metas: Vec<GameMeta> = Vec::new();
    let mut seeded_games = 0u32;
    for (moves, _winner) in &games {
        // Replay, collecting every position along the line.
        let mut positions: Vec<GameState> = Vec::with_capacity(moves.len() + 1);
        let mut s = GameState::start();
        positions.push(s);
        let mut ok = true;
        for mv_s in moves {
            let mut buf = MoveBuf::new();
            generate_all_moves(&s, &mut buf);
            match parse_move(mv_s, buf.as_slice()) {
                Some(m) => {
                    s.make_move(m);
                    positions.push(s);
                }
                None => {
                    eprintln!("skipping game: unparseable/illegal move {mv_s}");
                    ok = false;
                    break;
                }
            }
        }
        if !ok || positions.len() < 8 {
            continue;
        }
        // Seed positions: evenly spaced over the SECOND HALF of the game (where
        // the loss developed), skipping terminals.
        let lo = positions.len() / 2;
        let hi = positions.len().saturating_sub(2); // skip the final position
        let n = seeds_per_game.min(hi.saturating_sub(lo).max(1));
        for k in 0..n {
            let idx = lo + k * (hi - lo).max(1) / n.max(1);
            let seed_pos = positions[idx];
            if seed_pos.is_terminal() {
                continue;
            }
            for _ in 0..games_per_seed {
                let out = play_self_play_game_batched(seed_pos, &ev, &cfg, bcfg, &mut rng);
                let start_index = samples.len();
                let n_moves = out.samples.len();
                metas.push(GameMeta { start_index, n_moves, result: out.result });
                samples.extend(out.samples);
                seeded_games += 1;
            }
        }
    }

    if samples.is_empty() {
        println!("no samples produced");
        return;
    }
    let out = std::path::Path::new(&out_dir);
    let n = write_samples(out, "selfplay", &samples, &metas).expect("write shard");
    println!(
        "seeded self-play: {seeded_games} games from {} losses -> {n} samples at {out_dir}",
        games.len()
    );
}
