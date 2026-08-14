//! THROWAWAY (2026-08-10): tactical-lens probe of the 2-sims-vs-Ka blunder spots.
//!
//! For each target `(game, ply)` it replays the game to that ply and reports:
//!   * raw policy priors (net only, no search) — prior + rank of the played move
//!     and of the expected deep-best move,
//!   * a sims ladder (1..1024, sequential exact PUCT + fpu 0.2 = webserve's
//!     low-sims path) — which move each budget picks,
//!   * full-width depth-1 (-V(child)) and depth-2 (min over replies of V(gc))
//!     minimax with the SAME net — "would +N plies of lookahead fix it",
//!   * root-shortcut / proof-band eligibility (instant_win, race_solve,
//!     forced_win, walls_in_hand vs the oracle/proof bands).
//!
//!   argv[1] = games TSV (game \t our_side \t comma moves)
//!   argv[2] = output NDJSON
//!   QUORIDOR_TARGETS="game:ply:expected_best,..."
//!   QUORIDOR_CHECKPOINT, QUORIDOR_LADDER (default "1,2,4,8,16,32,64,128,256,512,1024")

use std::io::Write;

use quoridor::bitboard::GOAL;
use quoridor::mcts::{run_mcts_batched, BatchedConfig, Evaluator};
use quoridor::nn::TchEvaluator;
use quoridor::{
    generate_all_moves, goal_distance, index_to_move, GameState, Move, MoveBuf,
};

fn file_char(c: usize) -> char {
    (b'a' + c as u8) as char
}

fn nota(mv: Move) -> String {
    if mv.is_wall() {
        let slot = mv.slot();
        format!("{}{}{}", file_char(slot % 8), slot / 8 + 1, if mv.horiz() { 'h' } else { 'v' })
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

fn seq_cfg() -> BatchedConfig {
    // webserve's low-sims path: sequential exact PUCT, fpu_reduction 0.2,
    // solver off (default env: QUORIDOR_ORACLE unset, SOLVE_KMAX 0).
    let mut c = BatchedConfig::sequential();
    c.fpu_reduction = 0.2;
    c
}

/// terminal-aware value of `s` from ITS side to move.
fn net_value(ev: &TchEvaluator, s: &GameState) -> f32 {
    if s.is_terminal() {
        // whoever just moved won; side to move has lost.
        return -1.0;
    }
    ev.evaluate(s).1
}

fn batch_values(ev: &TchEvaluator, states: &[GameState]) -> Vec<f32> {
    let mut out = Vec::with_capacity(states.len());
    let mut pend: Vec<GameState> = Vec::new();
    let mut slots: Vec<usize> = Vec::new();
    for (i, s) in states.iter().enumerate() {
        if s.is_terminal() {
            out.push(-1.0);
        } else {
            out.push(f32::NAN);
            pend.push(*s);
            slots.push(i);
        }
    }
    for chunk in pend.chunks(256).zip(slots.chunks(256)) {
        let (cs, ci) = chunk;
        let r = ev.evaluate_batch(cs);
        for (k, (_, v)) in r.iter().enumerate() {
            out[ci[k]] = *v;
        }
    }
    out
}

fn jstr(s: &str) -> String {
    format!("\"{}\"", s)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let inp = args.first().expect("argv[1] = games tsv").clone();
    let outp = args.get(1).expect("argv[2] = out ndjson").clone();
    let ckpt = std::env::var("QUORIDOR_CHECKPOINT").expect("QUORIDOR_CHECKPOINT");
    let targets_s = std::env::var("QUORIDOR_TARGETS").expect("QUORIDOR_TARGETS");
    let ladder: Vec<u32> = std::env::var("QUORIDOR_LADDER")
        .unwrap_or_else(|_| "1,2,4,8,16,32,64,128,256,512,1024".to_string())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();

    // targets: game:ply:expected_best
    let mut targets: Vec<(u32, usize, String)> = Vec::new();
    for t in targets_s.split(',').filter(|t| !t.trim().is_empty()) {
        let p: Vec<&str> = t.trim().split(':').collect();
        targets.push((p[0].parse().unwrap(), p[1].parse().unwrap(), p[2].to_string()));
    }

    // QUORIDOR_PROBE_FP32=1 mirrors webserve's evaluator exactly (CUDA, fp32).
    let scan = std::env::var("QUORIDOR_SCAN").as_deref() == Ok("1");
    let scan_sims: u32 = std::env::var("QUORIDOR_SCAN_SIMS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let ev = if std::env::var("QUORIDOR_PROBE_FP32").as_deref() == Ok("1") {
        TchEvaluator::with_config(&ckpt, tch::Device::Cuda(0), false).expect("load checkpoint")
    } else {
        TchEvaluator::new(&ckpt).expect("load checkpoint")
    };
    let text = std::fs::read_to_string(&inp).expect("read tsv");
    let mut out = std::fs::File::create(&outp).expect("create out");

    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let mut f = line.split('\t');
        let game: u32 = f.next().unwrap().trim().parse().unwrap();
        let our_side: u8 = f.next().unwrap().trim().parse().unwrap();
        let moves: Vec<String> =
            f.next().unwrap().trim().split(',').map(|s| s.to_string()).collect();
        let want: Vec<&(u32, usize, String)> =
            targets.iter().filter(|t| t.0 == game).collect();
        if want.is_empty() && !scan {
            continue;
        }

        // ---- SCAN MODE: every OUR ply, `scan_sims` search, compare the search's
        //      best_action against what webserve's veto loop actually plays. ----
        if scan {
            let mut state = GameState::start();
            for (ply, tok) in moves.iter().enumerate() {
                if state.is_terminal() {
                    break;
                }
                let legal = legal_moves(&state);
                let Some(mv) = parse_move(tok, &legal) else { break };
                if state.side == our_side {
                    let r = run_mcts_batched(state, &ev, scan_sims, 1.5, seq_cfg());
                    let ba = index_to_move(&state, r.best_action).unwrap();
                    let mut ranked: Vec<(usize, u32)> = r.visit_counts.clone();
                    ranked.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
                    let mut vpick = r.best_action;
                    for (i, &(cand, nv)) in ranked.iter().take(5).enumerate() {
                        if nv == 0 && i > 0 {
                            break;
                        }
                        let Some(cmv) = index_to_move(&state, cand) else { continue };
                        let mut child = state;
                        child.make_move(cmv);
                        if child.is_terminal() {
                            vpick = cand;
                            break;
                        }
                        if quoridor::forced_win_move(&child).is_some()
                            || matches!(quoridor::race_solve(&child), Some((_, true)))
                        {
                            continue;
                        }
                        vpick = cand;
                        break;
                    }
                    let vp = index_to_move(&state, vpick).unwrap();
                    // D1 values of both candidates (only when they differ).
                    let (mut d1_ba, mut d1_vp) = (f32::NAN, f32::NAN);
                    if vp != ba {
                        let mut a = state;
                        a.make_move(ba);
                        let mut b = state;
                        b.make_move(vp);
                        let vs = batch_values(&ev, &[a, b]);
                        d1_ba = -vs[0];
                        d1_vp = -vs[1];
                    }
                    writeln!(
                        out,
                        "{{\"scan\":true,\"game\":{game},\"ply\":{ply},\"played\":{},\
                         \"best_action\":{},\"veto_pick\":{},\"match_played\":{},\
                         \"d1_best_action\":{:.4},\"d1_veto_pick\":{:.4}}}",
                        jstr(&nota(mv)),
                        jstr(&nota(ba)),
                        jstr(&nota(vp)),
                        vp == mv,
                        d1_ba,
                        d1_vp,
                    )
                    .expect("write");
                }
                state.make_move(mv);
            }
            out.flush().ok();
            eprintln!("g{game} scanned");
            continue;
        }

        let mut state = GameState::start();
        for (ply, tok) in moves.iter().enumerate() {
            if state.is_terminal() {
                break;
            }
            let legal = legal_moves(&state);
            let mv = match parse_move(tok, &legal) {
                Some(m) => m,
                None => {
                    eprintln!("g{game} ply{ply}: illegal `{tok}`");
                    break;
                }
            };

            if let Some(t) = want.iter().find(|t| t.1 == ply) {
                assert_eq!(state.side, our_side, "target ply is not our move");
                let exp = parse_move(&t.2, &legal).expect("expected-best not legal here");
                eprintln!("g{game} ply{ply}: probing ({} legal)", legal.len());

                // ---- raw policy ----
                let (priors, raw_v) = ev.evaluate(&state);
                let mut pl: Vec<(Move, f32)> = priors
                    .iter()
                    .filter_map(|&(a, p)| index_to_move(&state, a).map(|m| (m, p)))
                    .collect();
                pl.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                let psum: f32 = pl.iter().map(|x| x.1).sum();
                let rank_of = |m: Move| pl.iter().position(|x| x.0 == m).map(|i| i + 1).unwrap_or(0);
                let prior_of = |m: Move| pl.iter().find(|x| x.0 == m).map(|x| x.1).unwrap_or(0.0);
                let top: Vec<String> = pl
                    .iter()
                    .take(10)
                    .map(|(m, p)| format!("[{},{:.5}]", jstr(&nota(*m)), p))
                    .collect();

                // ---- shortcuts / proof bands ----
                let me = state.side as usize;
                let opp = 1 - me;
                let iw = quoridor::instant_win_move(&state).map(nota);
                let rs = quoridor::race_solve(&state).map(|(m, w)| (nota(m), w));
                let fw = quoridor::forced_win_move(&state).map(nota);
                let wih = quoridor::walls_in_hand(&state);
                let d_me =
                    goal_distance(state.pawn[me], GOAL[me], state.hblock, state.vblock).unwrap_or(999);
                let d_op = goal_distance(state.pawn[opp], GOAL[opp], state.hblock, state.vblock)
                    .unwrap_or(999);

                // ---- sims ladder ----
                let mut lad: Vec<String> = Vec::new();
                for &n in &ladder {
                    let r = run_mcts_batched(state, &ev, n, 1.5, seq_cfg());
                    let bm = index_to_move(&state, r.best_action).unwrap();
                    let tot: u32 = r.visit_counts.iter().map(|&(_, c)| c).sum();
                    let mut exp_n = 0u32;
                    for &(a, c) in &r.visit_counts {
                        if index_to_move(&state, a) == Some(exp) {
                            exp_n = c;
                        }
                    }
                    // WEBSERVE REPLICA of the proven-loss veto's candidate order:
                    // stable sort by visits desc (ties keep ascending action
                    // order), take the first candidate that does not hand the
                    // opponent a proven win — this is what actually gets played.
                    let mut ranked: Vec<(usize, u32)> = r.visit_counts.clone();
                    ranked.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
                    let mut veto_pick = r.best_action;
                    for (i, &(cand, nv)) in ranked.iter().take(5).enumerate() {
                        if nv == 0 && i > 0 {
                            break;
                        }
                        let Some(cmv) = index_to_move(&state, cand) else { continue };
                        let mut child = state;
                        child.make_move(cmv);
                        if child.is_terminal() {
                            veto_pick = cand;
                            break;
                        }
                        let opp_proven = quoridor::forced_win_move(&child).is_some()
                            || matches!(quoridor::race_solve(&child), Some((_, true)));
                        if opp_proven {
                            continue;
                        }
                        veto_pick = cand;
                        break;
                    }
                    let vp = index_to_move(&state, veto_pick).unwrap();
                    let dist: Vec<String> = {
                        let mut v: Vec<(usize, u32)> =
                            r.visit_counts.iter().cloned().filter(|&(_, c)| c > 0).collect();
                        v.sort_by_key(|&(_, c)| std::cmp::Reverse(c));
                        v.iter()
                            .take(4)
                            .map(|&(a, c)| {
                                format!("[{},{}]", jstr(&nota(index_to_move(&state, a).unwrap())), c)
                            })
                            .collect()
                    };
                    lad.push(format!(
                        "{{\"sims\":{},\"pick\":{},\"veto_pick\":{},\"root_v\":{:.4},\"exp_visits\":{},\"total\":{},\"dist\":[{}]}}",
                        n,
                        jstr(&nota(bm)),
                        jstr(&nota(vp)),
                        r.root_value_side_to_move(),
                        exp_n,
                        tot,
                        dist.join(",")
                    ));
                }

                // ---- full-width depth 1 ----
                let children: Vec<GameState> = legal
                    .iter()
                    .map(|&m| {
                        let mut c = state;
                        c.make_move(m);
                        c
                    })
                    .collect();
                let cv = batch_values(&ev, &children); // value to OPPONENT at child
                let d1: Vec<(Move, f32)> =
                    legal.iter().zip(cv.iter()).map(|(&m, &v)| (m, -v)).collect();
                let mut d1s = d1.clone();
                d1s.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                let d1_rank_exp =
                    d1s.iter().position(|x| x.0 == exp).map(|i| i + 1).unwrap_or(0);

                // ---- full-width depth 2: val(m) = min over opp replies of V(gc) (our frame) ----
                let mut d2: Vec<(Move, f32)> = Vec::with_capacity(legal.len());
                for (i, &m) in legal.iter().enumerate() {
                    let c = children[i];
                    if c.is_terminal() {
                        // we just reached goal -> win
                        d2.push((m, 1.0));
                        continue;
                    }
                    let rl = legal_moves(&c);
                    let gcs: Vec<GameState> = rl
                        .iter()
                        .map(|&r| {
                            let mut g = c;
                            g.make_move(r);
                            g
                        })
                        .collect();
                    let gv = batch_values(&ev, &gcs); // value to US at gc (our turn), -1 if terminal(opp won)
                    let worst = gv.iter().cloned().fold(f32::INFINITY, f32::min);
                    d2.push((m, worst));
                }
                let mut d2s = d2.clone();
                d2s.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                let d2_rank_exp =
                    d2s.iter().position(|x| x.0 == exp).map(|i| i + 1).unwrap_or(0);
                let getv = |v: &Vec<(Move, f32)>, m: Move| {
                    v.iter().find(|x| x.0 == m).map(|x| x.1).unwrap_or(f32::NAN)
                };

                writeln!(
                    out,
                    "{{\"game\":{game},\"ply\":{ply},\"played\":{},\"expected_best\":{},\
                     \"legal\":{},\"raw_value\":{:.4},\"prior_sum\":{:.4},\
                     \"prior_played\":{:.5},\"rank_played\":{},\
                     \"prior_best\":{:.5},\"rank_best\":{},\"prior_top1\":{:.5},\
                     \"top10\":[{}],\
                     \"our_walls\":{},\"opp_walls\":{},\"walls_in_hand\":{},\"d_me\":{},\"d_op\":{},\
                     \"instant_win\":{},\"race_solve\":{},\"forced_win\":{},\
                     \"ladder\":[{}],\
                     \"d1_best\":{},\"d1_best_val\":{:.4},\"d1_val_played\":{:.4},\"d1_val_expected\":{:.4},\"d1_rank_expected\":{},\
                     \"d2_best\":{},\"d2_best_val\":{:.4},\"d2_val_played\":{:.4},\"d2_val_expected\":{:.4},\"d2_rank_expected\":{}}}",
                    jstr(&nota(mv)),
                    jstr(&nota(exp)),
                    legal.len(),
                    raw_v,
                    psum,
                    prior_of(mv),
                    rank_of(mv),
                    prior_of(exp),
                    rank_of(exp),
                    pl.first().map(|x| x.1).unwrap_or(0.0),
                    top.join(","),
                    state.walls_left[me],
                    state.walls_left[opp],
                    wih,
                    d_me,
                    d_op,
                    match &iw {
                        Some(s) => jstr(s),
                        None => "null".into(),
                    },
                    match &rs {
                        Some((s, w)) => format!("[{},{}]", jstr(s), w),
                        None => "null".into(),
                    },
                    match &fw {
                        Some(s) => jstr(s),
                        None => "null".into(),
                    },
                    lad.join(","),
                    jstr(&nota(d1s[0].0)),
                    d1s[0].1,
                    getv(&d1, mv),
                    getv(&d1, exp),
                    d1_rank_exp,
                    jstr(&nota(d2s[0].0)),
                    d2s[0].1,
                    getv(&d2, mv),
                    getv(&d2, exp),
                    d2_rank_exp,
                )
                .expect("write");
                out.flush().ok();
            }

            state.make_move(mv);
        }
    }
}
