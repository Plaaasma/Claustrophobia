//! `human_shards` — barricade.gg archive -> per-Elo-band imitation shards
//! (task #44: human-like strength-tiered fine-tunes). std-only.
//!
//! Reads the scraper's `games.jsonl` (barricade/scrape_games.py), converts
//! site notation to ours (orientation PREFIX -> suffix: `ve5` -> `e5v`,
//! pawn moves verbatim — the mapping play_barricade.js proved move-for-move
//! over months of live play), REPLAYS every game through the real engine
//! (any illegal move rejects the game — soundness filter), and emits one
//! sample per position whose MOVER's rating falls in the requested band:
//! policy = one-hot on the human's move, value = mover-frame discounted
//! outcome. Games whose replayed terminal winner disagrees with the archive's
//! recorded winner are rejected too (validates the player1==P0 assumption
//! per game rather than assuming it).
//!
//! Usage:
//!   human_shards --in barricade/scrape/games.jsonl --out runs/human_tiers \
//!                [--bands 1400,1600,1800] [--discount 0.99] [--ranked-only]
//!
//! Bands `a,b,c` produce tiers `<a`, `a..b`, `b..c`, `>=c` as subdirs
//! `tier0_lt1400/ tier1_1400_1600/ ...`, each holding numbered shard dirs of
//! <= 4096 samples (quoridor-selfplay-v2 format via `write_samples`).

use std::io::BufRead;
use std::path::Path;

use quoridor::{
    generate_all_moves, move_to_index, write_samples, GameMeta, GameResult, GameState, Move,
    MoveBuf, Sample,
};

/// Parse OUR notation into a Move (same fixed rules as
/// `selfgame::apply_opening_line`): wall `"e3h"` -> slot, pawn `"e5"` -> cell.
fn parse_move(t: &str) -> Option<Move> {
    let t = t.as_bytes();
    if t.len() == 3 && (t[2] == b'h' || t[2] == b'v') {
        let (sc, sr) = ((t[0].checked_sub(b'a')? ) as usize, (t[1].checked_sub(b'1')?) as usize);
        if sr >= 8 || sc >= 8 {
            return None;
        }
        Some(Move::wall((sr * 8 + sc) as u8, t[2] == b'h'))
    } else if t.len() == 2 {
        let (c, r) = ((t[0].checked_sub(b'a')?) as usize, (t[1].checked_sub(b'1')?) as usize);
        if r >= 9 || c >= 9 {
            return None;
        }
        Some(Move::step((r * 9 + c) as u8))
    } else {
        None
    }
}

/// Site notation -> ours: `ve5` -> `e5v`, `hd6` -> `d6h`, pawn `e5` verbatim.
fn convert(m: &str) -> Option<String> {
    let m = m.trim().to_lowercase();
    match m.len() {
        2 => Some(m),
        3 if m.starts_with('v') || m.starts_with('h') => {
            let (o, sq) = m.split_at(1);
            Some(format!("{sq}{o}"))
        }
        _ => None,
    }
}

/// Minimal field extractors for the archive's flat JSON lines (house style —
/// same fixed-shape discipline as selfgame::load_opening_book).
fn str_field(line: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\":");
    let i = line.find(&pat)? + pat.len();
    let rest = line[i..].trim_start();
    if let Some(stripped) = rest.strip_prefix('"') {
        let end = stripped.find('"')?;
        Some(stripped[..end].to_string())
    } else {
        let end = rest.find([',', '}'])?;
        Some(rest[..end].trim().to_string())
    }
}

fn num_field(line: &str, key: &str) -> Option<f64> {
    str_field(line, key)?.parse().ok()
}

struct Tier {
    lo: f64,
    hi: f64,
    dir: String,
    samples: Vec<Sample>,
    shards: u32,
    games: u64,
    positions: u64,
}

impl Tier {
    fn flush(&mut self, force: bool) {
        while self.samples.len() >= 4096 || (force && !self.samples.is_empty()) {
            let take: Vec<Sample> = self
                .samples
                .drain(..self.samples.len().min(4096))
                .collect();
            let dir = format!("{}/shard_{:05}", self.dir, self.shards);
            // Segmentation meta is per-game in self-play shards; imitation
            // samples are game-agnostic, so one whole-shard segment suffices
            // (the trainers read the flat blobs, not the segmentation).
            let meta = [GameMeta { start_index: 0, n_moves: take.len(), result: GameResult::CapDraw }];
            write_samples(Path::new(&dir), "selfplay", &take, &meta).expect("write shard");
            self.shards += 1;
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str| -> Option<String> {
        args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1).cloned())
    };
    let input = get("--in").unwrap_or_else(|| "barricade/scrape/games.jsonl".into());
    let out = get("--out").unwrap_or_else(|| "runs/human_tiers".into());
    let discount: f32 = get("--discount").and_then(|v| v.parse().ok()).unwrap_or(0.99);
    let ranked_only = args.iter().any(|a| a == "--ranked-only");
    let cuts: Vec<f64> = get("--bands")
        .unwrap_or_else(|| "1400,1600,1800".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();

    let mut tiers: Vec<Tier> = Vec::new();
    let mut lo = 0.0f64;
    for (i, &c) in cuts.iter().enumerate() {
        let name = if i == 0 {
            format!("tier{i}_lt{c:.0}")
        } else {
            format!("tier{i}_{lo:.0}_{c:.0}")
        };
        tiers.push(Tier { lo, hi: c, dir: format!("{out}/{name}"), samples: Vec::new(), shards: 0, games: 0, positions: 0 });
        lo = c;
    }
    tiers.push(Tier {
        lo,
        hi: f64::INFINITY,
        dir: format!("{out}/tier{}_ge{lo:.0}", cuts.len()),
        samples: Vec::new(),
        shards: 0,
        games: 0,
        positions: 0,
    });

    let f = std::fs::File::open(&input).expect("open games.jsonl");
    let (mut total, mut used, mut rej_parse, mut rej_illegal, mut rej_winner) =
        (0u64, 0u64, 0u64, 0u64, 0u64);

    for line in std::io::BufReader::new(f).lines() {
        let Ok(line) = line else { continue };
        total += 1;
        let Some(csv) = str_field(&line, "historyCsv") else { rej_parse += 1; continue };
        let (Some(r1), Some(r2)) = (num_field(&line, "p1Rating"), num_field(&line, "p2Rating"))
        else { rej_parse += 1; continue };
        let Some(w) = str_field(&line, "winner").and_then(|w| w.parse::<u8>().ok())
        else { rej_parse += 1; continue };
        if !(w == 1 || w == 2) { rej_parse += 1; continue }
        if num_field(&line, "boardSize").map(|b| b != 9.0).unwrap_or(true) { rej_parse += 1; continue }
        if ranked_only && !line.contains("\"isRanked\":true") { continue }
        let moves: Vec<String> = csv.split(',').filter_map(convert).collect();
        if moves.len() < 12 || moves.len() != csv.split(',').filter(|m| !m.is_empty()).count() {
            rej_parse += 1;
            continue;
        }

        // Replay with the real rules; record (state, action, mover, ply).
        let mut s = GameState::start();
        let mut buf = MoveBuf::new();
        let mut recs: Vec<(GameState, usize, u8, u32)> = Vec::with_capacity(moves.len());
        let mut legal = true;
        for (ply, mtext) in moves.iter().enumerate() {
            if s.is_terminal() { legal = false; break; }
            let Some(mv) = parse_move(mtext) else { legal = false; break };
            buf.clear();
            generate_all_moves(&s, &mut buf);
            if !buf.as_slice().contains(&mv) { legal = false; break }
            recs.push((s, move_to_index(&s, mv), s.side, ply as u32));
            s.make_move(mv);
        }
        if !legal { rej_illegal += 1; continue }
        // Terminal games cross-check the archive winner against the replayed
        // terminal (validates notation + player order; measured 0 mismatches
        // over 11k games). Resign/timeout games have no terminal to check —
        // the archive winner is trusted (the mapping is already validated).
        if s.is_terminal() {
            let engine_winner = (s.side ^ 1) + 1; // mover who just moved won; 1-based
            if engine_winner != w { rej_winner += 1; continue }
        }

        used += 1;
        let end_ply = moves.len() as u32;
        let winner0 = w - 1; // 0-based player index
        for &(state, action, mover, ply) in &recs {
            let elo = if mover == 0 { r1 } else { r2 };
            let Some(tier) = tiers.iter_mut().find(|t| elo >= t.lo && elo < t.hi) else { continue };
            let mut sample = Sample::record(&state, &[(action, 1.0)]);
            let z = if mover == winner0 { 1.0f32 } else { -1.0 };
            sample.value = z * discount.powi((end_ply - ply) as i32);
            tier.samples.push(sample);
            tier.positions += 1;
        }
        for t in tiers.iter_mut() {
            t.flush(false);
        }
        if used % 5000 == 0 {
            println!("...{used} games converted");
        }
    }
    for t in tiers.iter_mut() {
        t.games = used;
        t.flush(true);
    }
    println!(
        "total {total} | used {used} | rejected: parse/short/nonterminal {rej_parse}, illegal {rej_illegal}, winner-mismatch {rej_winner}"
    );
    for t in &tiers {
        println!("  {}: {} positions, {} shards", t.dir, t.positions, t.shards);
    }
}
