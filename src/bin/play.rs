//! `play` — Phase 5.2 PLAY INTERFACE (`--features nn`).
//!
//! The qualitative gut-check tool: load a traced `QuoridorNet` checkpoint into a
//! [`TchEvaluator`] and either PLAY it (human-vs-engine) or WATCH it
//! (engine-vs-engine), move by move, in the terminal. Both modes drive the exact
//! same production stack the rest of the project uses — [`run_mcts`] over the
//! loaded net, [`index_to_move`]/[`generate_all_moves`] for legality, and
//! [`GameState::make_move`] / terminal detection — so what you see here is what
//! self-play and eval see. It needs the libtorch DLLs on PATH at runtime (same as
//! the other `nn` bins).
//!
//! ## Coordinates / notation (printed by `help` and `moves`)
//! Files `a..i` are columns `0..8` (left→right); ranks `1..9` are rows `0..8`
//! (top→bottom). Internal `cell = row*9 + col`. P0 starts on rank 1 (top, cell 4)
//! and races to rank 9; P1 starts on rank 9 (bottom, cell 76) and races to rank 1.
//!   * Pawn move  — the DESTINATION square, e.g. `e2`. Direction shortcuts also
//!     work from the mover's pawn: `n s e w` (step), `nn ss ee ww` (straight jump),
//!     `ne nw se sw` (diagonal jump) — these are ABSOLUTE board directions
//!     (n = up / decreasing rank).
//!   * Wall move  — `<file><rank><h|v>`, e.g. `e3h`. The square is the wall slot's
//!     ANCHOR (top-left): a horizontal wall `sr,sc` lies on the line just BELOW
//!     rank `sr+1` spanning files `sc..sc+1`; a vertical wall lies just to the
//!     RIGHT of file `sc` spanning ranks `sr+1..sr+2`. Slot index = `sr*8 + sc`.
//!   * Or just type the INDEX shown by `moves` — always legal, always available.
//!
//! ## In-game commands (human turn)
//!   `moves`/`m`  list every legal move with its index + notation
//!   `hint`/`?`   run a quick search and print the engine's suggested move
//!   `board`/`b`  reprint the board
//!   `undo`/`u`   take back your last move (and the engine's reply)
//!   `help`/`h`   show the help block
//!   `quit`/`q`   resign and exit
//!
//! ## CLI (all optional; `QUORIDOR_*` env vars are the fallback)
//!   --mode hve|eve        human-vs-engine (default) | engine-vs-engine
//!   --checkpoint PATH      net for the engine / engine P0   (QUORIDOR_CHECKPOINT,
//!                          default python/artifacts/model.pt)
//!   --checkpoint2 PATH     net for engine P1 in eve         (QUORIDOR_CHECKPOINT2,
//!                          default = --checkpoint)
//!   --human-side 0|1       which color YOU play in hve (default 0 = top)
//!   --sims N               MCTS simulations per move        (QUORIDOR_NSIMS, 200)
//!   --cpuct F              PUCT constant                    (QUORIDOR_CPUCT, 1.5)
//!   --temp F               opening temperature (tau_init)   (QUORIDOR_TEMP, 0.0)
//!   --temp-moves N         temperature cutoff ply           (QUORIDOR_TEMP_MOVES, 0)
//!   --move-cap N           hard ply cap (draw if hit)       (QUORIDOR_MOVECAP, 400)
//!   --seed S               master rng seed                  (QUORIDOR_SEED, 20260630)
//!   --auto                 eve: play through with no pausing between moves
//!   --help                 print this and exit
//!
//! Run:
//! ```text
//! $env:LIBTORCH_USE_PYTORCH="1"
//! $env:PATH="C:\Users\Liam\AppData\Local\Programs\Python\Python312\Lib\site-packages\torch\lib;$env:PATH"
//! cargo run --features nn --bin play -- --mode hve
//! ```

use std::env;
use std::io::{self, BufRead, Write};

use quoridor::mcts::{run_mcts, Evaluator, SearchResult};
use quoridor::nn::TchEvaluator;
use quoridor::{
    generate_all_moves, index_to_move, GameState, Move, MoveBuf, Rng, TemperatureSchedule,
};

// ---------------------------------------------------------------------------- //
// Coordinates + rendering
// ---------------------------------------------------------------------------- //

/// File letter for column `c` (`0..8` -> `a..i`).
fn file_char(c: usize) -> char {
    (b'a' + c as u8) as char
}

/// `Some(side)` if a pawn has reached its goal row, else `None`. Frame-independent
/// (reads absolute cells), mirroring `eval::winner`.
fn winner(s: &GameState) -> Option<u8> {
    if s.pawn[0] >= 72 {
        Some(0)
    } else if s.pawn[1] <= 8 {
        Some(1)
    } else {
        None
    }
}

/// Render the board as a legible full-resolution ASCII grid. Cells sit on the even
/// rows/cols of a `17x17` canvas; walls fill the odd gaps. Pawns are `0`/`1`;
/// horizontal walls are `─`-runs, vertical walls `│`-runs (ASCII `-`/`|`).
fn render(s: &GameState) -> String {
    const N: usize = 9;
    const DIM: usize = 2 * N - 1; // 17
    let mut canvas = [[' '; DIM]; DIM];

    // Cells.
    for r in 0..N {
        for c in 0..N {
            let cell = (r * N + c) as u8;
            canvas[2 * r][2 * c] = if s.pawn[0] == cell {
                '0'
            } else if s.pawn[1] == cell {
                '1'
            } else {
                '.'
            };
        }
    }
    // Horizontal walls: slot (sr,sc) lies on the line below row sr, spanning cols
    // sc..sc+1. Canvas row 2*sr+1, cols 2*sc .. 2*sc+2.
    for sr in 0..(N - 1) {
        for sc in 0..(N - 1) {
            if s.wall_h & (1u64 << (sr * 8 + sc)) != 0 {
                let gr = 2 * sr + 1;
                canvas[gr][2 * sc] = '-';
                canvas[gr][2 * sc + 1] = '-';
                canvas[gr][2 * sc + 2] = '-';
            }
        }
    }
    // Vertical walls: slot (sr,sc) lies to the right of col sc, spanning rows
    // sr..sr+1. Canvas col 2*sc+1, rows 2*sr .. 2*sr+2.
    for sr in 0..(N - 1) {
        for sc in 0..(N - 1) {
            if s.wall_v & (1u64 << (sr * 8 + sc)) != 0 {
                let gc = 2 * sc + 1;
                canvas[2 * sr][gc] = '|';
                canvas[2 * sr + 1][gc] = '|';
                canvas[2 * sr + 2][gc] = '|';
            }
        }
    }

    let mut out = String::new();
    out.push_str("    ");
    for c in 0..N {
        out.push(file_char(c));
        out.push(' ');
    }
    out.push('\n');
    for gr in 0..DIM {
        if gr % 2 == 0 {
            // A cell row — label with its rank (row+1).
            let rank = gr / 2 + 1;
            out.push_str(&format!("{:>2}  ", rank));
        } else {
            out.push_str("    ");
        }
        for gc in 0..DIM {
            out.push(canvas[gr][gc]);
        }
        out.push('\n');
    }
    out
}

/// One-line status: side to move + walls remaining for each player.
fn status_line(s: &GameState) -> String {
    format!(
        "P0 walls:{}  P1 walls:{}   to move: P{}",
        s.walls_left[0], s.walls_left[1], s.side
    )
}

// ---------------------------------------------------------------------------- //
// Move notation
// ---------------------------------------------------------------------------- //

/// Human-readable notation for a move (see the module header).
fn move_to_notation(mv: Move) -> String {
    if mv.is_wall() {
        let slot = mv.slot();
        let sr = slot / 8;
        let sc = slot % 8;
        format!(
            "{}{}{}",
            file_char(sc),
            sr + 1,
            if mv.horiz() { 'h' } else { 'v' }
        )
    } else {
        let d = mv.dest() as usize;
        format!("{}{}", file_char(d % 9), d / 9 + 1)
    }
}

/// All legal moves for `s`, in engine generation order (stable within a turn — the
/// `moves` listing and integer-index parsing share this order).
fn legal_moves(s: &GameState) -> Vec<Move> {
    let mut buf = MoveBuf::new();
    generate_all_moves(s, &mut buf);
    buf.as_slice().to_vec()
}

/// Parse one line of human input into a legal [`Move`], or `None` if it does not
/// name a legal move. Accepts: an integer index into [`legal_moves`]; a wall
/// `<file><rank><h|v>`; a pawn destination `<file><rank>`; or an absolute
/// direction shortcut (`n/s/e/w/nn/ss/ee/ww/ne/nw/se/sw`). Every branch is
/// validated against the legal set, so a `Some` is always playable.
fn parse_move(s: &GameState, input: &str, legal: &[Move]) -> Option<Move> {
    let t = input.trim().to_ascii_lowercase();
    if t.is_empty() {
        return None;
    }

    // Integer index into the legal list.
    if t.chars().all(|ch| ch.is_ascii_digit()) {
        if let Ok(i) = t.parse::<usize>() {
            return legal.get(i).copied();
        }
        return None;
    }

    let bytes = t.as_bytes();

    // Wall: <file><rank><h|v>.
    if bytes.len() == 3 {
        let f = bytes[0];
        let rk = bytes[1];
        let o = bytes[2];
        if (b'a'..=b'i').contains(&f) && (b'1'..=b'9').contains(&rk) && (o == b'h' || o == b'v') {
            let sc = (f - b'a') as usize;
            let sr = (rk - b'1') as usize;
            // Wall anchors live on the 8x8 interior grid: sr,sc in 0..8.
            if sr < 8 && sc < 8 {
                let mv = Move::wall((sr * 8 + sc) as u8, o == b'h');
                return legal.iter().copied().find(|&m| m == mv);
            }
            return None;
        }
    }

    // Pawn destination: <file><rank>.
    if bytes.len() == 2 && (b'a'..=b'i').contains(&bytes[0]) && (b'1'..=b'9').contains(&bytes[1]) {
        let c = (bytes[0] - b'a') as usize;
        let r = (bytes[1] - b'1') as usize;
        let mv = Move::step((r * 9 + c) as u8);
        return legal.iter().copied().find(|&m| m == mv);
    }

    // Absolute direction shortcut from the mover's pawn cell.
    let delta = match t.as_str() {
        "n" => (-1i32, 0i32),
        "s" => (1, 0),
        "e" => (0, 1),
        "w" => (0, -1),
        "nn" => (-2, 0),
        "ss" => (2, 0),
        "ee" => (0, 2),
        "ww" => (0, -2),
        "ne" => (-1, 1),
        "nw" => (-1, -1),
        "se" => (1, 1),
        "sw" => (1, -1),
        _ => return None,
    };
    let own = s.pawn[s.side as usize] as i32;
    let r = own / 9 + delta.0;
    let c = own % 9 + delta.1;
    if !(0..9).contains(&r) || !(0..9).contains(&c) {
        return None;
    }
    let mv = Move::step((r * 9 + c) as u8);
    legal.iter().copied().find(|&m| m == mv)
}

/// Print the legal moves with their indices + notation, wrapped a few per line.
fn print_legal(legal: &[Move]) {
    println!("legal moves ({}):", legal.len());
    let mut line = String::new();
    for (i, &mv) in legal.iter().enumerate() {
        line.push_str(&format!("  [{:>3}] {:<4}", i, move_to_notation(mv)));
        if (i + 1) % 6 == 0 {
            println!("{line}");
            line.clear();
        }
    }
    if !line.is_empty() {
        println!("{line}");
    }
}

fn print_help() {
    println!(
        "\ncoordinates: files a..i = columns left->right, ranks 1..9 = rows top->bottom.\n\
         P0 starts rank 1 (top) racing to rank 9; P1 starts rank 9 racing to rank 1.\n\
         pawn move : destination square, e.g. `e2`  (or n/s/e/w, nn/ss/ee/ww, ne/nw/se/sw)\n\
         wall move : <file><rank><h|v>, e.g. `e3h` (anchor = top-left of the wall)\n\
         index     : the number shown by `moves` (always legal)\n\
         commands  : moves/m  hint/?  board/b  undo/u  help/h  quit/q\n"
    );
}

// ---------------------------------------------------------------------------- //
// Engine
// ---------------------------------------------------------------------------- //

/// Search `state` with `ev` and return `(chosen_move, search_result)`. The played
/// move is sampled from the visit counts at the schedule's temperature for `ply`
/// (argmax once `tau <= TAU_ARGMAX_EPS`).
fn engine_choose<E: Evaluator>(
    state: &GameState,
    ev: &E,
    sims: u32,
    c_puct: f64,
    temp: &TemperatureSchedule,
    ply: u32,
    rng: &mut Rng,
) -> (Move, SearchResult) {
    let res = run_mcts(*state, ev, sims, c_puct);
    let a = res.sample_action(temp.tau(ply), rng);
    let mv = index_to_move(state, a).expect("sampled action reconstructs to a legal move");
    (mv, res)
}

/// Print the engine's decision: chosen move, root value (from the side-to-move
/// perspective), and the top few root moves by visit share.
fn report_engine_move(state: &GameState, mv: Move, res: &SearchResult) {
    let v = res.root_value_side_to_move();
    let mut pol = res.policy(); // (action, share), descending by share below
    pol.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut top = String::new();
    for &(a, share) in pol.iter().take(4) {
        if let Some(m) = index_to_move(state, a) {
            top.push_str(&format!(" {}={:.0}%", move_to_notation(m), share * 100.0));
        }
    }
    println!(
        "engine plays {}   (value {:+.3}, top:{})",
        move_to_notation(mv),
        v,
        top
    );
}

// ---------------------------------------------------------------------------- //
// Game loops
// ---------------------------------------------------------------------------- //

/// Announce the final result of a finished/ capped game.
fn announce(state: &GameState, ply: u32, move_cap: u32) {
    print!("{}", render(state));
    match winner(state) {
        Some(w) => println!("\n*** P{w} wins! (ply {ply}) ***"),
        None => println!("\n*** draw — move cap {move_cap} reached (ply {ply}) ***"),
    }
}

/// Human-vs-engine. `human_side` is the color the human plays (0 = top). History
/// snapshots (`GameState` is `Copy`) drive `undo`; `ply == history.len()`.
fn human_vs_engine<E: Evaluator>(
    ev: &E,
    human_side: u8,
    sims: u32,
    c_puct: f64,
    temp: &TemperatureSchedule,
    move_cap: u32,
    rng: &mut Rng,
) {
    let mut state = GameState::start();
    let mut history: Vec<GameState> = Vec::new();
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();

    println!("\nyou are P{human_side}. type `help` for commands, `moves` to list legal moves.");

    loop {
        let ply = history.len() as u32;
        if state.is_terminal() || ply >= move_cap {
            announce(&state, ply, move_cap);
            return;
        }
        print!("\n{}{}\n", render(&state), status_line(&state));

        if state.side == human_side {
            print!("your move> ");
            io::stdout().flush().ok();
            let line = match lines.next() {
                Some(Ok(l)) => l,
                _ => {
                    println!("\n(eof) bye.");
                    return;
                }
            };
            let cmd = line.trim().to_ascii_lowercase();
            let legal = legal_moves(&state);
            match cmd.as_str() {
                "" => continue,
                "help" | "h" | "??" => print_help(),
                "moves" | "m" => print_legal(&legal),
                "board" | "b" => {}
                "quit" | "q" | "exit" => {
                    println!("you resigned. bye.");
                    return;
                }
                "hint" | "?" => {
                    let (mv, res) = engine_choose(&state, ev, sims, c_puct, temp, ply, rng);
                    let v = res.root_value_side_to_move();
                    println!("hint: {} (value {:+.3})", move_to_notation(mv), v);
                }
                "undo" | "u" => {
                    // Rewind to the most recent human-to-move snapshot (drops the
                    // human's last move AND the engine's reply). Non-destructive
                    // search: if the human has not yet moved (no human-to-move
                    // snapshot exists — e.g. you are P1 before your first move),
                    // there is nothing to undo and history is left untouched.
                    match history.iter().rposition(|s| s.side == human_side) {
                        Some(pos) => {
                            state = history[pos];
                            history.truncate(pos);
                        }
                        None => println!("nothing to undo."),
                    }
                }
                _ => match parse_move(&state, &line, &legal) {
                    Some(mv) => {
                        history.push(state);
                        state.make_move(mv);
                        println!("you play {}", move_to_notation(mv));
                    }
                    None => println!("illegal or unrecognized: `{}` — type `moves`.", line.trim()),
                },
            }
        } else {
            let (mv, res) = engine_choose(&state, ev, sims, c_puct, temp, ply, rng);
            report_engine_move(&state, mv, &res);
            history.push(state);
            state.make_move(mv);
        }
    }
}

/// Engine-vs-engine. P0 searches with `ev0`, P1 with `ev1` (may be the same net).
/// Pauses for Enter between moves unless `auto`.
fn engine_vs_engine<A: Evaluator, B: Evaluator>(
    ev0: &A,
    ev1: &B,
    sims: u32,
    c_puct: f64,
    temp: &TemperatureSchedule,
    move_cap: u32,
    auto: bool,
    rng: &mut Rng,
) {
    let mut state = GameState::start();
    let mut ply = 0u32;
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();

    println!("\nengine-vs-engine. {}", if auto { "auto-play." } else { "press Enter to step, `q`+Enter to stop." });

    while !state.is_terminal() && ply < move_cap {
        print!("\n{}{}\n", render(&state), status_line(&state));
        // Branch the CALL on the moving side: the two evaluators have distinct
        // types, so there is no single binding to unify them behind.
        let (mv, res) = if state.side == 0 {
            engine_choose(&state, ev0, sims, c_puct, temp, ply, rng)
        } else {
            engine_choose(&state, ev1, sims, c_puct, temp, ply, rng)
        };
        report_engine_move(&state, mv, &res);
        state.make_move(mv);
        ply += 1;

        if !auto {
            print!("[Enter] ");
            io::stdout().flush().ok();
            match lines.next() {
                Some(Ok(l)) if matches!(l.trim().to_ascii_lowercase().as_str(), "q" | "quit") => {
                    println!("stopped.");
                    return;
                }
                None => {
                    // EOF (e.g. piped/non-interactive): fall through to auto-play.
                }
                _ => {}
            }
        }
    }
    announce(&state, ply, move_cap);
}

// ---------------------------------------------------------------------------- //
// CLI
// ---------------------------------------------------------------------------- //

fn env_str(key: &str, default: &str) -> String {
    env::var(key).unwrap_or_else(|_| default.to_string())
}
fn env_u64(key: &str, default: u64) -> u64 {
    env::var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}
fn env_f64(key: &str, default: f64) -> f64 {
    env::var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

struct Args {
    mode: String,
    checkpoint: String,
    checkpoint2: Option<String>,
    human_side: u8,
    sims: u32,
    c_puct: f64,
    temp: f64,
    temp_moves: u32,
    move_cap: u32,
    seed: u64,
    auto: bool,
}

fn print_usage() {
    // Mirror the module header's CLI block.
    println!(
        "play — Phase 5.2 play interface\n\n\
         usage: play [--mode hve|eve] [--checkpoint PATH] [--checkpoint2 PATH]\n\
         \x20           [--human-side 0|1] [--sims N] [--cpuct F] [--temp F]\n\
         \x20           [--temp-moves N] [--move-cap N] [--seed S] [--auto] [--help]\n\n\
         hve = human-vs-engine (default), eve = engine-vs-engine.\n\
         defaults come from QUORIDOR_* env vars; see the file header for the full list."
    );
}

/// A value-taking flag's argument was missing — print a diagnostic + usage and
/// propagate `None`.
fn need(flag: &str, v: Option<String>) -> Option<String> {
    if v.is_none() {
        eprintln!("missing value for {flag}\n");
        print_usage();
    }
    v
}

/// Parse a value-taking flag's argument into `T`, printing a diagnostic + usage
/// on a missing OR unparseable value (so a typo like `--sims abc` never exits
/// silently with a success code).
fn parse_num<T: std::str::FromStr>(flag: &str, v: Option<String>) -> Option<T> {
    let s = need(flag, v)?;
    match s.parse::<T>() {
        Ok(x) => Some(x),
        Err(_) => {
            eprintln!("invalid value for {flag}: `{s}`\n");
            print_usage();
            None
        }
    }
}

/// Hand-rolled arg parse (house style: no clap). Returns `None` on `--help`
/// (clean) or on any bad argument (after printing a diagnostic + usage); `main`
/// maps the bad-argument `None` to a non-zero exit. Unknown flags abort with usage.
fn parse_args() -> Option<Args> {
    let mut a = Args {
        mode: "hve".to_string(),
        checkpoint: env_str("QUORIDOR_CHECKPOINT", "python/artifacts/model.pt"),
        checkpoint2: env::var("QUORIDOR_CHECKPOINT2").ok(),
        human_side: env_u64("QUORIDOR_HUMAN_SIDE", 0) as u8,
        sims: (env_u64("QUORIDOR_NSIMS", 200) as u32).max(1),
        c_puct: env_f64("QUORIDOR_CPUCT", 1.5),
        temp: env_f64("QUORIDOR_TEMP", 0.0),
        temp_moves: env_u64("QUORIDOR_TEMP_MOVES", 0) as u32,
        move_cap: (env_u64("QUORIDOR_MOVECAP", 400) as u32).max(1),
        seed: env_u64("QUORIDOR_SEED", 20260630),
        auto: false,
    };
    let argv: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let flag = argv[i].as_str();
        // Helper closure to take the next token as this flag's value.
        let take = |i: &mut usize| -> Option<String> {
            *i += 1;
            argv.get(*i).cloned()
        };
        match flag {
            // --help is the ONLY clean exit; do it here so any `None` returned to
            // main unambiguously means a bad-argument error (non-zero exit).
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            }
            "--auto" => a.auto = true,
            "--mode" => a.mode = need("--mode", take(&mut i))?,
            "--checkpoint" => a.checkpoint = need("--checkpoint", take(&mut i))?,
            "--checkpoint2" => a.checkpoint2 = Some(need("--checkpoint2", take(&mut i))?),
            "--human-side" => a.human_side = parse_num::<u8>("--human-side", take(&mut i))?,
            "--sims" => a.sims = parse_num::<u32>("--sims", take(&mut i))?.max(1),
            "--cpuct" => a.c_puct = parse_num::<f64>("--cpuct", take(&mut i))?,
            "--temp" => a.temp = parse_num::<f64>("--temp", take(&mut i))?,
            "--temp-moves" => a.temp_moves = parse_num::<u32>("--temp-moves", take(&mut i))?,
            "--move-cap" => a.move_cap = parse_num::<u32>("--move-cap", take(&mut i))?.max(1),
            "--seed" => a.seed = parse_num::<u64>("--seed", take(&mut i))?,
            other => {
                eprintln!("unknown argument: {other}\n");
                print_usage();
                return None;
            }
        }
        i += 1;
    }
    if a.mode != "hve" && a.mode != "eve" {
        eprintln!("--mode must be `hve` or `eve` (got `{}`)", a.mode);
        return None;
    }
    if a.human_side > 1 {
        eprintln!("--human-side must be 0 or 1 (got {})", a.human_side);
        return None;
    }
    Some(a)
}

fn load(path: &str) -> TchEvaluator {
    match TchEvaluator::new(path) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("failed to load checkpoint {path}: {e}");
            eprintln!(
                "ensure the net exists (run `python python/export_torchscript.py`) and that the\n\
                 libtorch DLLs are on PATH (LIBTORCH_USE_PYTORCH=1; torch\\lib on PATH)."
            );
            std::process::exit(1);
        }
    }
}

fn main() {
    let args = match parse_args() {
        Some(a) => a,
        // parse_args already printed a diagnostic + usage; --help exits 0 inside
        // parse_args, so reaching here always means a bad argument.
        None => std::process::exit(2),
    };

    let temp = TemperatureSchedule {
        tau_init: args.temp,
        tau_final: 0.0,
        cutoff_moves: args.temp_moves,
    };
    let mut rng = Rng::new(args.seed);

    println!(
        "mode={} checkpoint={} sims={} cpuct={} seed={} move_cap={}",
        args.mode, args.checkpoint, args.sims, args.c_puct, args.seed, args.move_cap
    );

    match args.mode.as_str() {
        "hve" => {
            let ev = load(&args.checkpoint);
            human_vs_engine(
                &ev,
                args.human_side,
                args.sims,
                args.c_puct,
                &temp,
                args.move_cap,
                &mut rng,
            );
        }
        "eve" => {
            let ev0 = load(&args.checkpoint);
            // Load a second net only if a distinct path was given; otherwise both
            // sides share the one evaluator (no second model load).
            match args.checkpoint2 {
                Some(ref p2) if p2 != &args.checkpoint => {
                    let ev1 = load(p2);
                    println!("checkpoint2={p2}");
                    engine_vs_engine(
                        &ev0, &ev1, args.sims, args.c_puct, &temp, args.move_cap, args.auto,
                        &mut rng,
                    );
                }
                _ => {
                    engine_vs_engine(
                        &ev0, &ev0, args.sims, args.c_puct, &temp, args.move_cap, args.auto,
                        &mut rng,
                    );
                }
            }
        }
        _ => unreachable!("mode validated in parse_args"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quoridor::random_state;

    /// The notation<->parse contract: every legal move's `move_to_notation` string
    /// reparses (via `parse_move`) to exactly that move, across the start position
    /// and a spread of random midgame states (both sides to move, walls down).
    #[test]
    fn notation_parse_roundtrips_over_legal_set() {
        let mut rng = Rng::new(12345);
        let mut states = vec![GameState::start()];
        for _ in 0..40 {
            let plies = rng.below(30);
            states.push(random_state(&mut rng, plies));
        }
        for s in &states {
            if s.is_terminal() {
                continue;
            }
            let legal = legal_moves(s);
            for &mv in &legal {
                let note = move_to_notation(mv);
                assert_eq!(
                    parse_move(s, &note, &legal),
                    Some(mv),
                    "notation `{note}` for {mv:?} must reparse to the same move"
                );
            }
        }
    }

    #[test]
    fn parse_index_pawn_wall_direction() {
        let s = GameState::start(); // P0 at e1 (cell 4); 131 legal moves
        let legal = legal_moves(&s);
        // integer index into the legal list
        assert_eq!(parse_move(&s, "0", &legal), legal.first().copied());
        assert_eq!(parse_move(&s, "130", &legal), legal.get(130).copied());
        assert_eq!(parse_move(&s, "9999", &legal), None); // out of range
        // pawn destination square: south of e1 is e2 (cell 13)
        assert_eq!(parse_move(&s, "e2", &legal), Some(Move::step(13)));
        // absolute direction shortcuts from e1
        assert_eq!(parse_move(&s, "s", &legal), Some(Move::step(13))); // e2
        assert_eq!(parse_move(&s, "e", &legal), Some(Move::step(5))); // f1
        assert_eq!(parse_move(&s, "w", &legal), Some(Move::step(3))); // d1
        assert_eq!(parse_move(&s, "n", &legal), None); // off the top edge
        // wall a1h = horizontal slot 0
        assert_eq!(parse_move(&s, "a1h", &legal), Some(Move::wall(0, true)));
        // rejections: teleport pawn, off-grid wall anchors, garbage, empty
        assert_eq!(parse_move(&s, "e5", &legal), None);
        assert_eq!(parse_move(&s, "i1h", &legal), None); // file i is not a wall anchor
        assert_eq!(parse_move(&s, "a9h", &legal), None); // rank 9 is not a wall anchor
        assert_eq!(parse_move(&s, "zzz", &legal), None);
        assert_eq!(parse_move(&s, "", &legal), None);
    }

    #[test]
    fn notation_formats() {
        assert_eq!(move_to_notation(Move::step(4)), "e1"); // P0 start
        assert_eq!(move_to_notation(Move::step(76)), "e9"); // P1 start
        assert_eq!(move_to_notation(Move::step(13)), "e2"); // row1 col4
        assert_eq!(move_to_notation(Move::wall(0, true)), "a1h"); // sr0 sc0 horiz
        assert_eq!(move_to_notation(Move::wall(0, false)), "a1v"); // sr0 sc0 vert
        assert_eq!(move_to_notation(Move::wall(63, true)), "h8h"); // sr7 sc7
    }

    #[test]
    fn winner_mapping_and_render() {
        assert_eq!(winner(&GameState::start()), None);
        assert_eq!(winner(&GameState::with_pawns(72, 76, 0)), Some(0)); // P0 on row8
        assert_eq!(winner(&GameState::with_pawns(4, 8, 1)), Some(1)); // P1 on row0
        let r = render(&GameState::start());
        assert!(r.contains('0') && r.contains('1'), "both pawns must render");
        assert!(r.contains("a b c d e f g h i"), "file header must render");
    }

    /// Walls must paint into the correct canvas gap: a horizontal wall produces a
    /// `-` run, a vertical wall a `|` run (regression guard on the render geometry).
    #[test]
    fn render_draws_walls() {
        let mut s = GameState::start();
        s.setup_wall(0, true); // horizontal slot 0: line below rank 1, files a..b
        s.setup_wall(5, false); // vertical slot 5: right of file f, ranks 1..2
        let r = render(&s);
        assert!(r.contains('-'), "horizontal wall must render a dash run");
        assert!(r.contains('|'), "vertical wall must render a pipe run");
    }
}
