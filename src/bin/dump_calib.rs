//! Dump an INT8-calibration sample: N diverse REAL positions (the `gen_states`
//! depth-bucket x pawn-bias sampler, same as trt_accept/ort_accept) encoded to
//! the network's input planes + f32 illegal masks, written as one raw
//! little-endian file the Python quantizer memory-maps:
//!
//!   header: u32 n, u32 tensor_len (PLANES*81), u32 action_count
//!   body:   n * tensor_len f32 (x), then n * action_count f32 (mask, 1.0 == illegal)
//!
//! Usage:  dump_calib <out.bin>
//! Env:    QUORIDOR_NSTATES (default 4096), QUORIDOR_SEED (default 20260630)

use std::io::Write as _;

use quoridor::{
    encode_into, generate_all_moves, legal_mask_into, GameState, MoveBuf, Rng, ACTION_COUNT,
    TENSOR_LEN,
};

fn env_u64(k: &str, d: u64) -> u64 {
    std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}

const DEPTH_BUCKETS: &[(u32, u32)] = &[(2, 12), (12, 30), (30, 55), (55, 90), (90, 140)];
const PAWN_BIAS: &[u32] = &[10, 30, 50, 75, 95];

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
            let want_pawn = rng.below(100) < bias;
            let n_pawn = moves.iter().filter(|m| !m.is_wall()).count();
            let n_wall = moves.len() - n_pawn;
            let pick_pawn = if want_pawn { n_pawn > 0 } else { n_wall == 0 };
            let target = if pick_pawn { n_pawn } else { n_wall } as u32;
            let mut k = rng.below(target) as usize;
            let mut chosen = moves[0];
            for &m in moves {
                if m.is_wall() != pick_pawn {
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
    let out_path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: dump_calib <out.bin>");
        std::process::exit(2);
    });
    let n = env_u64("QUORIDOR_NSTATES", 4096) as usize;
    let seed = env_u64("QUORIDOR_SEED", 20260630);

    let mut rng = Rng::new(seed);
    let mut xs: Vec<f32> = vec![0.0; n * TENSOR_LEN];
    let mut masks: Vec<f32> = vec![0.0; n * ACTION_COUNT];
    let mut legal = [false; ACTION_COUNT];
    for i in 0..n {
        let (lo, hi) = DEPTH_BUCKETS[i % DEPTH_BUCKETS.len()];
        let depth = lo + rng.below(hi - lo);
        let bias = PAWN_BIAS[(i / DEPTH_BUCKETS.len()) % PAWN_BIAS.len()];
        let s = play_biased(&mut rng, depth, bias);
        encode_into(&s, &mut xs[i * TENSOR_LEN..(i + 1) * TENSOR_LEN]);
        legal_mask_into(&s, &mut legal);
        for a in 0..ACTION_COUNT {
            masks[i * ACTION_COUNT + a] = if legal[a] { 0.0 } else { 1.0 };
        }
    }

    let f = std::fs::File::create(&out_path).expect("create out");
    let mut w = std::io::BufWriter::new(f);
    for v in [n as u32, TENSOR_LEN as u32, ACTION_COUNT as u32] {
        w.write_all(&v.to_le_bytes()).unwrap();
    }
    for v in &xs {
        w.write_all(&v.to_le_bytes()).unwrap();
    }
    for v in &masks {
        w.write_all(&v.to_le_bytes()).unwrap();
    }
    w.flush().unwrap();
    eprintln!(
        "dump_calib: wrote {n} states ({TENSOR_LEN} f32 + {ACTION_COUNT} f32 mask each) to {out_path}"
    );
}
