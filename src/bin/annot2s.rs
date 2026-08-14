//! THROWAWAY (2026-08-10): deep-search annotation of 2-sims-vs-Ka lost games.
//!
//! Reads a TSV of games (`idx \t our_side \t move,move,...` in play.rs notation),
//! replays each game, and at every OUR-move ply runs a deep search (default 3000
//! sims) with the SAME champion net, emitting one NDJSON record per our-ply:
//! played move, deep best move, root value before, root value after (our frame).
//!
//!   argv[1] = input TSV, argv[2] = output NDJSON
//!   QUORIDOR_CHECKPOINT (net), QUORIDOR_NSIMS (3000), QUORIDOR_CPUCT (1.5)

use std::io::Write;

use quoridor::mcts::{run_mcts_batched, BatchedConfig};
use quoridor::nn::TchEvaluator;
use quoridor::{generate_all_moves, index_to_move, GameState, Move, MoveBuf};

fn file_char(c: usize) -> char {
    (b'a' + c as u8) as char
}

fn move_to_notation(mv: Move) -> String {
    if mv.is_wall() {
        let slot = mv.slot();
        format!(
            "{}{}{}",
            file_char(slot % 8),
            slot / 8 + 1,
            if mv.horiz() { 'h' } else { 'v' }
        )
    } else {
        let d = mv.dest() as usize;
        format!("{}{}", file_char(d % 9), d / 9 + 1)
    }
}

fn legal_moves(s: &GameState) -> Vec<Move> {
    let mut buf = MoveBuf::new();
    generate_all_moves(s, &mut buf);
    buf.as_slice().to_vec()
}

/// Notation -> legal move (walls `<file><rank><h|v>`, pawns `<file><rank>`).
fn parse_move(input: &str, legal: &[Move]) -> Option<Move> {
    let t = input.trim().to_ascii_lowercase();
    let b = t.as_bytes();
    if b.len() == 3 && (b'a'..=b'i').contains(&b[0]) && (b'1'..=b'9').contains(&b[1]) {
        let sc = (b[0] - b'a') as usize;
        let sr = (b[1] - b'1') as usize;
        if sr < 8 && sc < 8 && (b[2] == b'h' || b[2] == b'v') {
            let mv = Move::wall((sr * 8 + sc) as u8, b[2] == b'h');
            return legal.iter().copied().find(|&m| m == mv);
        }
        return None;
    }
    if b.len() == 2 && (b'a'..=b'i').contains(&b[0]) && (b'1'..=b'9').contains(&b[1]) {
        let c = (b[0] - b'a') as usize;
        let r = (b[1] - b'1') as usize;
        let mv = Move::step((r * 9 + c) as u8);
        return legal.iter().copied().find(|&m| m == mv);
    }
    None
}

fn env_u(k: &str, d: u64) -> u64 {
    std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}

fn cfg() -> BatchedConfig {
    let mut c = BatchedConfig::new(env_u("QUORIDOR_BATCH_L", 8) as usize);
    c.eval_tt = true;
    c.solver = true;
    c
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let inp = args.first().expect("argv[1] = input tsv").clone();
    let outp = args.get(1).expect("argv[2] = output ndjson").clone();
    let ckpt = std::env::var("QUORIDOR_CHECKPOINT").expect("QUORIDOR_CHECKPOINT required");
    let sims = env_u("QUORIDOR_NSIMS", 3000) as u32;
    let c_puct = std::env::var("QUORIDOR_CPUCT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.5f64);

    let ev = TchEvaluator::new(&ckpt).expect("load checkpoint");
    let text = std::fs::read_to_string(&inp).expect("read input");
    let mut out = std::fs::File::create(&outp).expect("create output");
    let t0 = std::time::Instant::now();

    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let mut f = line.split('\t');
        let game: u32 = f.next().unwrap().trim().parse().expect("game idx");
        let our_side: u8 = f.next().unwrap().trim().parse().expect("our side");
        let moves: Vec<String> = f
            .next()
            .unwrap()
            .trim()
            .split(',')
            .map(|s| s.to_string())
            .collect();

        let mut state = GameState::start();
        for (ply, tok) in moves.iter().enumerate() {
            if state.is_terminal() {
                eprintln!("game {game}: terminal before ply {ply}");
                break;
            }
            let legal = legal_moves(&state);
            let mv = match parse_move(tok, &legal) {
                Some(m) => m,
                None => {
                    eprintln!("game {game} ply {ply}: illegal token `{tok}` — aborting game");
                    break;
                }
            };

            if state.side == our_side {
                let res = run_mcts_batched(state, &ev, sims, c_puct, cfg());
                let vb = res.root_value_side_to_move();
                let best = index_to_move(&state, res.best_action).expect("best reconstructs");
                let total: u32 = res.visit_counts.iter().map(|&(_, n)| n).sum();
                let mut played_share = 0.0f64;
                let mut best_share = 0.0f64;
                for &(a, n) in &res.visit_counts {
                    if let Some(m) = index_to_move(&state, a) {
                        if m == mv {
                            played_share = n as f64 / total.max(1) as f64;
                        }
                        if m == best {
                            best_share = n as f64 / total.max(1) as f64;
                        }
                    }
                }

                let mut s2 = state;
                s2.make_move(mv);
                let va = if s2.is_terminal() {
                    1.0
                } else {
                    -run_mcts_batched(s2, &ev, sims, c_puct, cfg()).root_value_side_to_move()
                };

                writeln!(
                    out,
                    "{{\"game\":{},\"ply\":{},\"played\":\"{}\",\"best\":\"{}\",\
                     \"value_before\":{:.4},\"value_after\":{:.4},\
                     \"played_share\":{:.4},\"best_share\":{:.4},\
                     \"our_walls\":{},\"opp_walls\":{},\"played_is_wall\":{},\"best_is_wall\":{}}}",
                    game,
                    ply,
                    move_to_notation(mv),
                    move_to_notation(best),
                    vb,
                    va,
                    played_share,
                    best_share,
                    state.walls_left[our_side as usize],
                    state.walls_left[1 - our_side as usize],
                    mv.is_wall(),
                    best.is_wall(),
                )
                .expect("write");
                out.flush().ok();
            }

            state.make_move(mv);
        }
        eprintln!("game {game} done ({:.1}s elapsed)", t0.elapsed().as_secs_f64());
    }
}
