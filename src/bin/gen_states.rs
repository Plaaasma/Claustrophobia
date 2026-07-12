//! `gen_states` — generate a LARGE, diverse sample of non-terminal Quoridor
//! GameStates, encode each to the canonical `(7,9,9)` tensor, and dump a flat
//! float32 blob + a JSON manifest for the sm_121 parity reference.
//!
//! This is the state-sampling half of the EXPANDED fp16 parity reference. The
//! K=8 fixed `parity_inputs.bin` uses `torch.randn` tensors (not real boards),
//! which is too few — and the wrong distribution — to call fp16 "fully working".
//! Here we draw N >= 4096 states spanning opening / midgame / endgame via random
//! self-play through the engine's OWN move generator (`generate_all_moves`),
//! exclude terminals, encode with the production `encode_into` (CHW,
//! channel-major, side-to-move canonical), and write the exact byte layout the
//! engine + torch reference both consume.
//!
//! SAMPLER. A naive uniform pick over the legal-move list is ~98% wall moves
//! (the start position has 128 wall moves vs 3 pawn moves), so pawns never
//! advance and the sample collapses to wall-heavy, pawns-at-start boards — no
//! real endgame. We therefore self-play with a per-game PAWN BIAS: with
//! probability `bias%` we pick a pawn move (else a wall move; fall back to the
//! other category when one is empty). Sweeping the bias from low (wall-heavy
//! midgames) to high (pawns racing to the goal -> advanced/endgame boards),
//! crossed with a sweep of ply DEPTHS, yields genuine opening->endgame coverage.
//!
//! Output (into `python/artifacts/sm121/`, override with arg 1):
//!   large_inputs.bin       N*7*9*9 float32 LE, C-contiguous (same layout as
//!                          parity_inputs.bin) — engine + torch both read this.
//!   large_legal.bin        N*140 u8 (1=legal), same state order — the parity
//!                          harness uses this for the production-relevant
//!                          legal-MASKED argmax (MCTS masks illegal moves first).
//!   large_states_manifest.json  {n_states, shape, sampler, seed, sweeps, stats}.
//!
//! Reproducible: a single seeded xorshift RNG drives every draw. Env knobs:
//!   QUORIDOR_NSTATES (default 8192), QUORIDOR_SEED (default 20260630).
//!
//! Run on Spark:  cargo build --release --bin gen_states && \
//!                ./target/release/gen_states python/artifacts/sm121

use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use quoridor::{
    encode_into, generate_all_moves, legal_mask_into, GameState, MoveBuf, Rng, ACTION_COUNT,
    TENSOR_LEN,
};

/// Ply-depth sweep (opening -> endgame). Per state we draw a depth uniformly
/// inside the chosen bucket; deeper => later game (fewer walls, pawns advanced).
const DEPTH_BUCKETS: &[(u32, u32, &str)] = &[
    (2, 12, "opening"),
    (12, 30, "early-mid"),
    (30, 55, "midgame"),
    (55, 90, "late-mid"),
    (90, 140, "endgame"),
];

/// Pawn-bias sweep (% chance of choosing a pawn move over a wall move each ply).
/// Low = wall-dominated boards; high = pawns race toward the goal.
const PAWN_BIAS: &[u32] = &[10, 30, 50, 75, 95];

fn env_u64(key: &str, default: u64) -> u64 {
    env::var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

/// Self-play `depth` plies from the start with `bias%` preference for pawn moves,
/// resetting on any terminal reached mid-walk. Returns a guaranteed non-terminal
/// final state (re-rolls if the last ply happened to win; each attempt advances
/// `rng`, so re-rolls differ).
fn play_biased(rng: &mut Rng, depth: u32, bias: u32) -> GameState {
    let mut buf = MoveBuf::new();
    loop {
        let mut s = GameState::start();
        for _ in 0..depth {
            if s.is_terminal() {
                s = GameState::start();
            }
            generate_all_moves(&s, &mut buf);
            let moves = buf.as_slice();
            if moves.is_empty() {
                break;
            }
            // Partition into pawn (steps/jumps) vs wall moves on the fly.
            let want_pawn = rng.below(100) < bias;
            let n_pawn = moves.iter().filter(|m| !m.is_wall()).count();
            let n_wall = moves.len() - n_pawn;
            let pick_pawn = if want_pawn { n_pawn > 0 } else { n_wall == 0 };
            let target = if pick_pawn { n_pawn } else { n_wall } as u32;
            let mut k = rng.below(target) as usize;
            let mut chosen = moves[0];
            for &m in moves {
                if m.is_wall() != pick_pawn {
                    // m is in the chosen category (pick_pawn => want !is_wall).
                    if k == 0 {
                        chosen = m;
                        break;
                    }
                    k -= 1;
                }
            }
            s.make_move(chosen);
        }
        if !s.is_terminal() {
            return s;
        }
    }
}

fn main() {
    let out_dir = env::args().nth(1).unwrap_or_else(|| "python/artifacts/sm121".to_string());
    let n: usize = env_u64("QUORIDOR_NSTATES", 8192) as usize;
    let seed = env_u64("QUORIDOR_SEED", 20260630);
    assert!(n >= 4096, "N must be >= 4096 for a meaningful parity sample (got {n})");

    let dir = Path::new(&out_dir);
    std::fs::create_dir_all(dir).expect("create out dir");
    let bin_path = dir.join("large_inputs.bin");
    let f = File::create(&bin_path).expect("create large_inputs.bin");
    let mut w = BufWriter::new(f);

    // Legal-action mask (N*ACTION_COUNT bytes, 1=legal) for the SAME states, in
    // the SAME order. The parity harness uses this to compute the PRODUCTION-
    // relevant LEGAL-MASKED argmax (MCTS masks illegal moves before reading the
    // policy), not just the raw 140-way argmax.
    let legal_path = dir.join("large_legal.bin");
    let lf = File::create(&legal_path).expect("create large_legal.bin");
    let mut lw = BufWriter::new(lf);
    let mut mask = [false; ACTION_COUNT];

    let mut rng = Rng::new(seed);
    let mut buf = [0.0f32; TENSOR_LEN];

    // Diversity accounting.
    let mut bucket_counts = vec![0usize; DEPTH_BUCKETS.len()];
    let mut walls_hist = [0usize; 11]; // own walls remaining 0..=10
    let mut row_hist = [0usize; 9]; // canonical mover row 0..8 (0 = start, 8 = goal)
    let mut sum_own_row = 0.0f64;
    let mut sum_walls_placed = 0.0f64;

    for i in 0..n {
        let bi = i % DEPTH_BUCKETS.len();
        let (lo, hi, _) = DEPTH_BUCKETS[bi];
        let depth = lo + rng.below(hi - lo);
        let bias = PAWN_BIAS[(i / DEPTH_BUCKETS.len()) % PAWN_BIAS.len()];
        let s = play_biased(&mut rng, depth, bias);

        encode_into(&s, &mut buf);
        // Flat C-contiguous float32 LE, exactly matching parity_inputs.bin.
        let mut bytes = [0u8; TENSOR_LEN * 4];
        for (j, v) in buf.iter().enumerate() {
            bytes[j * 4..j * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        w.write_all(&bytes).expect("write input");

        // Legal mask for this exact state (1 byte per action, 1=legal).
        legal_mask_into(&s, &mut mask);
        let mask_bytes: Vec<u8> = mask.iter().map(|&b| b as u8).collect();
        lw.write_all(&mask_bytes).expect("write legal mask");

        bucket_counts[bi] += 1;
        let own = if s.side == 0 { s.walls_left[0] } else { s.walls_left[1] };
        walls_hist[own.min(10) as usize] += 1;
        sum_walls_placed += (20 - s.walls_left[0] as i32 - s.walls_left[1] as i32) as f64;
        let own_cell = buf[..81].iter().position(|&x| x > 0.5).unwrap_or(0);
        let own_row = own_cell / 9;
        row_hist[own_row.min(8)] += 1;
        sum_own_row += own_row as f64;
    }
    w.flush().expect("flush");
    lw.flush().expect("flush legal");

    // --- manifest ---------------------------------------------------------- //
    let buckets_json: Vec<String> = DEPTH_BUCKETS
        .iter()
        .zip(bucket_counts.iter())
        .map(|((lo, hi, name), cnt)| {
            format!(
                "    {{\"name\": \"{name}\", \"ply_lo\": {lo}, \"ply_hi\": {hi}, \"count\": {cnt}}}"
            )
        })
        .collect();
    let walls_json: Vec<String> =
        walls_hist.iter().enumerate().map(|(k, c)| format!("\"{k}\": {c}")).collect();
    let row_json: Vec<String> =
        row_hist.iter().enumerate().map(|(k, c)| format!("\"{k}\": {c}")).collect();
    let bias_json: Vec<String> = PAWN_BIAS.iter().map(|b| b.to_string()).collect();

    let manifest = format!(
        "{{\n\
         \"endian\": \"little\",\n\
         \"dtype\": \"float32\",\n\
         \"order\": \"C\",\n\
         \"n_states\": {n},\n\
         \"shape\": [{n}, 7, 9, 9],\n\
         \"tensor_len\": {tl},\n\
         \"file\": \"large_inputs.bin\",\n\
         \"seed\": {seed},\n\
         \"terminals_excluded\": true,\n\
         \"sampler\": \"random self-play via engine generate_all_moves; per game a \
ply DEPTH (round-robin bucket, uniform-jittered) and a PAWN-BIAS% are swept; each \
ply picks a pawn move with prob bias% else a wall move (fallback to the other when \
empty); resets on any terminal reached mid-walk; final state re-rolled until \
non-terminal; encoded with production encode_into (CHW channel-major, side-to-move \
canonical)\",\n\
         \"pawn_bias_pct_sweep\": [{bias}],\n\
         \"depth_buckets\": [\n{buckets}\n  ],\n\
         \"own_walls_remaining_hist\": {{{walls}}},\n\
         \"mover_row_canonical_hist\": {{{rows}}},\n\
         \"mean_walls_on_board\": {mwb:.3},\n\
         \"mean_mover_row_canonical\": {mmr:.3}\n\
         }}\n",
        n = n,
        tl = TENSOR_LEN,
        seed = seed,
        bias = bias_json.join(", "),
        buckets = buckets_json.join(",\n"),
        walls = walls_json.join(", "),
        rows = row_json.join(", "),
        mwb = sum_walls_placed / n as f64,
        mmr = sum_own_row / n as f64,
    );
    let man_path = dir.join("large_states_manifest.json");
    File::create(&man_path)
        .and_then(|mut f| f.write_all(manifest.as_bytes()))
        .expect("write manifest");

    eprintln!("=== gen_states ===");
    eprintln!("out dir        : {}", dir.display());
    eprintln!("n_states       : {n}  (seed {seed})");
    eprintln!("large_inputs   : {} bytes", (n * TENSOR_LEN * 4));
    eprintln!("phase buckets  : {:?}", bucket_counts);
    eprintln!("walls-left hist: {:?}", walls_hist);
    eprintln!("mover-row hist : {:?}", row_hist);
    eprintln!("mean walls/brd : {:.3}", sum_walls_placed / n as f64);
    eprintln!("mean mover row : {:.3}", sum_own_row / n as f64);
}
