//! `webserve` — a tiny, dependency-free web app for the Quoridor AlphaZero bot
//! (`--features nn`).
//!
//! ONE game, TWO configurable side controllers chosen in the browser:
//!   * Red  (= engine P0, top)    plays: Human | Our Bot | gorisanson AI
//!   * Blue (= engine P1, bottom) plays: Human | Our Bot | gorisanson AI
//! Any combination works (Human vs Bot, Bot vs gorisanson, gorisanson vs
//! gorisanson, Human vs Human, ...). WHO drives each side is entirely a frontend
//! concern; this server only ever applies a client-supplied legal move
//! (`/api/move`), runs OUR bot for the side to move (`/api/engine_move`, with an
//! optional per-request `sims`/`c_puct`), or resets (`/api/new`).
//!
//! It reuses the EXACT production stack the rest of the project uses — [`run_mcts`]
//! over a [`TchEvaluator`], [`generate_all_moves`]/[`index_to_move`] for legality,
//! and [`GameState::make_move`] / terminal detection. The board geometry + move
//! notation helpers are lifted verbatim from `src/bin/play.rs` (copied here so the
//! shared game logic is never touched — zero regression risk). The external
//! opponent (gorisanson/quoridor-ai, MIT) runs client-side in a web worker.
//!
//! ## Server
//! A hand-rolled blocking `std::net::TcpListener` HTTP/1.1 server (house style: no
//! frameworks, no new deps). One connection == one thread; a single
//! `Arc<Mutex<AppState>>` holds the game + the pre-loaded evaluators (CPU always,
//! CUDA when available), so requests serialize (fine for one local user). JSON is
//! hand-rolled.
//!
//! ## Config (env — all overridable per-request where noted)
//!   QUORIDOR_CHECKPOINT   TorchScript net              (default `webapp/champion.pt`)
//!   QUORIDOR_DEVICE       set to `cpu` to force the DEFAULT device to CPU; else the
//!                         default is GPU when CUDA loads. Both a CPU and (if a GPU
//!                         is present) a CUDA evaluator are ALWAYS loaded, so the UI
//!                         toggle / per-request `device` ("gpu"|"cpu") always works.
//!   QUORIDOR_NSIMS        default MCTS sims/move        (default 400; per-request `sims`)
//!   QUORIDOR_CPUCT        default PUCT constant         (default 1.5; per-request `c_puct`)
//!   QUORIDOR_MOVECAP      hard ply cap (draw)          (default 400)
//!   QUORIDOR_PORT         listen port                  (default 8080)
//!   QUORIDOR_BACKEND=ort  serve the GPU slot from the ONNX Runtime backend
//!                         (QUORIDOR_ORT_MODEL + ORT_DYLIB_PATH; CoreML on macOS,
//!                         see python/export_coreml_onnx.py); tch on any failure.
//!
//! Run (PowerShell):
//! ```text
//! $env:LIBTORCH_USE_PYTORCH="1"
//! $env:PATH="C:\Users\Liam\AppData\Local\Programs\Python\Python312\Lib\site-packages\torch\lib;$env:PATH"
//! cargo run --release --features nn --bin webserve
//! # then open http://localhost:8080
//! ```

use std::env;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;

use quoridor::mcts::BatchedConfig;
use quoridor::nn::TchEvaluator;
use quoridor::parallel::{trt_backend_from_env, AnyEvaluator};
use quoridor::{generate_all_moves, index_to_move, reaches, GameState, Move, MoveBuf, GOAL};

// ----------------------------------------------------------------------------
// Geometry + notation (copied verbatim from src/bin/play.rs — do NOT refactor the
// shared crate; keeping a local copy is the zero-risk path the brief asks for).
// ----------------------------------------------------------------------------

/// File letter for column `c` (`0..8` -> `a..i`).
fn file_char(c: usize) -> char {
    (b'a' + c as u8) as char
}

/// The checkpoint's input plane count (16 classic | 20 v20), probed by running
/// the traced module on zeros at each candidate width. `QUORIDOR_PLANES` wins
/// when set. Falls back to 16 on any load/probe failure — the evaluator load
/// right after will surface the real error.
fn detect_planes(checkpoint: &str) -> usize {
    if env::var_os("QUORIDOR_PLANES").is_some() {
        return quoridor::planes_from_env();
    }
    // load_on_device: a module traced on CUDA maps back to CUDA under a plain
    // load, and CPU probe tensors then fail on DEVICE mismatch for BOTH plane
    // counts — the exact silent-fallback that mis-served the first 20p deploy.
    match tch::CModule::load_on_device(checkpoint, tch::Device::Cpu) {
        Ok(m) => {
            for &p in &[16usize, 20] {
                let x =
                    tch::Tensor::zeros([1, p as i64, 9, 9], (tch::Kind::Float, tch::Device::Cpu));
                match m.forward_is(&[tch::IValue::Tensor(x)]) {
                    Ok(_) => return p,
                    Err(e) => eprintln!("planes probe {p}: {e}"),
                }
            }
            eprintln!("planes probe: no candidate width ran clean — defaulting 16");
        }
        Err(e) => eprintln!("planes probe: load failed ({e}) — defaulting 16"),
    }
    16
}

/// The ONNX Runtime evaluator for the GPU slot (256 = the search's widest wave),
/// or `None` on any load failure (logged). Only `ort` is honoured here; other
/// `QUORIDOR_BACKEND` values are ignored.
fn ort_from_env() -> Option<AnyEvaluator> {
    if env::var("QUORIDOR_BACKEND").ok().as_deref() == Some("ort") {
        trt_backend_from_env(256)
    } else {
        None
    }
}

/// `Some(side)` if a pawn has reached its goal row, else `None` (mirrors `eval::winner`).
fn winner(s: &GameState) -> Option<u8> {
    if s.pawn[0] >= 72 {
        Some(0)
    } else if s.pawn[1] <= 8 {
        Some(1)
    } else {
        None
    }
}

/// Human-readable notation for a move (see play.rs module header).
fn move_to_notation(mv: Move) -> String {
    if mv.is_wall() {
        let slot = mv.slot();
        let sr = slot / 8;
        let sc = slot % 8;
        format!("{}{}{}", file_char(sc), sr + 1, if mv.horiz() { 'h' } else { 'v' })
    } else {
        let d = mv.dest() as usize;
        format!("{}{}", file_char(d % 9), d / 9 + 1)
    }
}

/// All legal moves for `s`, in engine generation order (stable within a turn).
fn legal_moves(s: &GameState) -> Vec<Move> {
    let mut buf = MoveBuf::new();
    generate_all_moves(s, &mut buf);
    buf.as_slice().to_vec()
}

/// Parse one client-supplied move string into a legal [`Move`], or `None`.
/// Accepts: an integer index into `legal`; a wall `<file><rank><h|v>`; or a pawn
/// destination `<file><rank>`. Every branch is validated against the legal set.
fn parse_move(input: &str, legal: &[Move]) -> Option<Move> {
    let t = input.trim().to_ascii_lowercase();
    if t.is_empty() {
        return None;
    }
    // Integer index into the legal list.
    if t.chars().all(|ch| ch.is_ascii_digit()) {
        return t.parse::<usize>().ok().and_then(|i| legal.get(i).copied());
    }
    let bytes = t.as_bytes();
    // Wall: <file><rank><h|v>.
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
    // Pawn destination: <file><rank>.
    if bytes.len() == 2 && (b'a'..=b'i').contains(&bytes[0]) && (b'1'..=b'9').contains(&bytes[1]) {
        let c = (bytes[0] - b'a') as usize;
        let r = (bytes[1] - b'1') as usize;
        let mv = Move::step((r * 9 + c) as u8);
        return legal.iter().copied().find(|&m| m == mv);
    }
    None
}

// ----------------------------------------------------------------------------
// Game + server state
// ----------------------------------------------------------------------------

/// What the engine "thought" on its last move — surfaced to the UI.
struct EngineInfo {
    notation: String,
    value: f64,
    /// (notation, visit share 0..1, visit count) for the top few root moves.
    top: Vec<(String, f32, u32)>,
}

/// The single in-memory game. WHO drives each side (Human / Our Bot / gorisanson)
/// is entirely a frontend concern — the backend only ever: applies an externally
/// supplied legal move (`/api/move`), runs OUR bot for the side to move
/// (`/api/engine_move`), or resets (`/api/new`). Legality/winner come from the
/// engine, never the client.
struct Game {
    state: GameState,
    ply: u32,
    last_engine: Option<EngineInfo>,
    /// Simulations inherited from a ponder tree by the LAST engine move (0 =
    /// cold search). Surfaced as `ponderSims` in the engine_move response.
    ponder_sims: u32,
    /// GAME GENERATION: bumped by every /api/new. Scripted clients (the
    /// external bridge) pass it back as `expectGen` on /api/engine_move to
    /// make rebuild->move atomic: an interloping /api/new between their
    /// rebuild and their engine call turns into a 409 instead of an engine
    /// answer for a phantom game (ply counts alone can collide).
    gen: u64,
    /// Full move list (our notation) and which sides the ENGINE moved for —
    /// when the engine LOSES a completed game on any surface (webapp human,
    /// online bots like Ishtar), the game is appended to the loss-mining
    /// queue and becomes targeted self-play seeds (same pipeline as
    /// external losses).
    moves: Vec<String>,
    engine_sides: [bool; 2],
    /// False after /api/set_state (move list no longer complete) — disables
    /// loss-mining for the rest of that game.
    mining_ok: bool,
}

impl Game {
    fn new() -> Self {
        Game {
            state: GameState::start(),
            ply: 0,
            last_engine: None,
            ponder_sims: 0,
            gen: 0,
            moves: Vec::new(),
            engine_sides: [false; 2],
            mining_ok: true,
        }
    }

    /// Apply a validated move, logging it for loss-mining. Call for EVERY
    /// move application on the live game (engine and external alike).
    fn apply_move(&mut self, mv: Move, engine: bool) {
        let mover = self.state.side as usize;
        self.moves.push(move_to_notation(mv));
        if engine {
            self.engine_sides[mover] = true;
        }
        self.state.make_move(mv);
        self.ply += 1;
        if self.state.is_terminal() {
            self.maybe_record_engine_loss();
        }
    }

    /// Engine lost a completed, fully-logged game to a NON-engine opponent →
    /// append to the loss-mining queue (external/losses/pending.jsonl; the
    /// farm generator turns it into seeded self-play). Bridge-driven games
    /// are excluded — the bridge records its own losses (fresh bridge status
    /// = bridge owns this game).
    fn maybe_record_engine_loss(&self) {
        if !self.mining_ok || self.moves.len() < 8 {
            return;
        }
        let Some(w) = winner(&self.state) else { return };
        let w = w as usize;
        // engine lost: winner side was NOT engine-driven, loser side was
        if self.engine_sides[w] || !self.engine_sides[1 - w] {
            return;
        }
        {
            // The cell is born "fresh" with an EMPTY status at server start —
            // only a real bridge POST (non-empty status) makes a game
            // bridge-owned.
            let (status, at) = &*bridge_status_cell().lock().unwrap();
            if !status.is_empty() && at.elapsed().as_secs() < 60 {
                return; // external bridge owns this game's loss records
            }
        }
        let moves_json: Vec<String> = self.moves.iter().map(|m| format!("\"{m}\"")).collect();
        let rec = format!(
            "{{\"ts\":\"webapp\",\"moves\":[{}],\"winner\":{w}}}
",
            moves_json.join(",")
        );
        let _ = std::fs::create_dir_all("external/losses");
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open("external/losses/pending.jsonl")
        {
            let _ = f.write_all(rec.as_bytes());
            eprintln!("loss-mining: recorded engine defeat ({} moves) for seeded self-play", self.moves.len());
        }
    }
}

/// Everything the request handlers touch, behind one Mutex.
struct AppState {
    game: Game,
    /// Pre-loaded evaluators for OUR bot. CPU is always present; the GPU slot
    /// `ev_cuda` is loaded at startup when a GPU is available (tch CUDA from the
    /// same checkpoint, or the ONNX Runtime model under QUORIDOR_BACKEND=ort).
    /// Requests serialize under the mutex, so holding both is cheap (~2.8 MB net).
    ev_cpu: std::sync::Arc<AnyEvaluator>,
    ev_cuda: Option<std::sync::Arc<AnyEvaluator>>,
    /// Startup default MCTS sims / PUCT — used when a request omits them.
    sims: u32,
    cpuct: f64,
    move_cap: u32,
    /// Default inference device when a request omits `device`: "gpu" | "cpu".
    default_device: String,
    /// Checkpoint path the evaluators were built from — `/api/reload_model`
    /// re-reads THIS file and hot-swaps both evaluators in place (the running
    /// game is untouched; the next engine move simply uses the new net).
    checkpoint: String,
    /// Bumped on every successful hot reload (surfaced as `modelGen`).
    model_gen: u64,
    /// Whether the CUDA evaluator runs half precision (QUORIDOR_FP16=1) —
    /// preserved across hot reloads.
    cuda_half: bool,
    /// Within-tree virtual-loss wave width for the bot's search (GPU forwards see
    /// `batch_l`-leaf batches instead of batch-1 — ~4-7x lower move latency at
    /// the SAME sims/strength; the standard play-mode batching every AZ engine
    /// uses). 1 = the old single-leaf search.
    batch_l: usize,
}

// ----------------------------------------------------------------------------
// JSON (hand-rolled, house style)
// ----------------------------------------------------------------------------

/// Escape a string for embedding in a JSON double-quoted literal.
fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Serialize the full board state as JSON. `side` is the engine side to move
/// (0 = P0 = Red/top, 1 = P1 = Blue/bottom — the frontend owns the color map).
fn state_json(game: &Game) -> String {
    let s = &game.state;
    // `terminal` is pawn-reached-goal only; the ply-cap "draw" is enforced by the
    // move endpoints (409 at the cap) and displayed by the frontend comparing
    // `ply` against the /api/config `moveCap`.
    let terminal = s.is_terminal();
    let win = winner(s);

    // Walls: iterate the 8x8 interior slot grid.
    let mut hwalls = String::from("[");
    let mut vwalls = String::from("[");
    for sr in 0..8usize {
        for sc in 0..8usize {
            let bit = 1u64 << (sr * 8 + sc);
            if s.wall_h & bit != 0 {
                if hwalls.len() > 1 {
                    hwalls.push(',');
                }
                hwalls.push_str(&format!("[{sr},{sc}]"));
            }
            if s.wall_v & bit != 0 {
                if vwalls.len() > 1 {
                    vwalls.push(',');
                }
                vwalls.push_str(&format!("[{sr},{sc}]"));
            }
        }
    }
    hwalls.push(']');
    vwalls.push(']');

    // Legal moves for the side to move (empty if terminal).
    let mut legal = String::from("[");
    if !s.is_terminal() {
        for (i, &mv) in legal_moves(s).iter().enumerate() {
            if legal.len() > 1 {
                legal.push(',');
            }
            let note = move_to_notation(mv);
            if mv.is_wall() {
                let slot = mv.slot();
                let (sr, sc) = (slot / 8, slot % 8);
                legal.push_str(&format!(
                    "{{\"index\":{i},\"notation\":{},\"kind\":\"wall\",\"sr\":{sr},\"sc\":{sc},\"horiz\":{}}}",
                    json_str(&note),
                    mv.horiz()
                ));
            } else {
                let d = mv.dest() as usize;
                legal.push_str(&format!(
                    "{{\"index\":{i},\"notation\":{},\"kind\":\"pawn\",\"r\":{},\"c\":{}}}",
                    json_str(&note),
                    d / 9,
                    d % 9
                ));
            }
        }
    }
    legal.push(']');

    // Last engine move / evaluation.
    let last = match &game.last_engine {
        None => "null".to_string(),
        Some(e) => {
            let mut top = String::from("[");
            for (n, share, visits) in &e.top {
                if top.len() > 1 {
                    top.push(',');
                }
                top.push_str(&format!(
                    "{{\"notation\":{},\"share\":{:.4},\"visits\":{}}}",
                    json_str(n),
                    share,
                    visits
                ));
            }
            top.push(']');
            format!(
                "{{\"notation\":{},\"value\":{:.4},\"top\":{}}}",
                json_str(&e.notation),
                e.value,
                top
            )
        }
    };

    let winner_s = match win {
        Some(w) => w.to_string(),
        None => "null".to_string(),
    };

    // Full move history (our notation) for the UI's copyable game record.
    // movesComplete=false after /api/set_state — the earlier moves of that
    // game are unknown, so the list no longer reconstructs the position.
    let mut moves_j = String::from("[");
    for m in &game.moves {
        if moves_j.len() > 1 {
            moves_j.push(',');
        }
        moves_j.push_str(&json_str(m));
    }
    moves_j.push(']');

    format!(
        "{{\"pawns\":[[{},{}],[{},{}]],\"wallsLeft\":[{},{}],\
         \"hwalls\":{hwalls},\"vwalls\":{vwalls},\"side\":{},\
         \"ply\":{},\"terminal\":{terminal},\"winner\":{winner_s},\"legal\":{legal},\
         \"moves\":{moves_j},\"movesComplete\":{mc},\
         \"ponderSims\":{ps},\"gameGen\":{gen},\"lastEngine\":{last}}}",
        s.pawn[0] / 9,
        s.pawn[0] % 9,
        s.pawn[1] / 9,
        s.pawn[1] % 9,
        s.walls_left[0],
        s.walls_left[1],
        s.side,
        game.ply,
        mc = game.mining_ok,
        ps = game.ponder_sims,
        gen = game.gen,
    )
}

// ----------------------------------------------------------------------------
// Engine driving
// ----------------------------------------------------------------------------

/// Run MCTS on `game.state` with `sims`/`cpuct`, apply the strongest (argmax over
/// visits) move, record EngineInfo. Mutates the game. No-op if it is already over.
/// Returns `Err` (game untouched) if the engine's action can't be mapped back to a
/// legal move — "impossible", but the release profile is panic=abort, so a panic
/// here would kill the whole server.
// ---------------------------------------------------------------------------
// LIVE ANALYSIS PROGRESS — published by the chunked engine search, polled by
// GET /api/progress. Deliberately OUTSIDE AppState/its mutex: the game mutex is
// held for the whole search, and the whole point is reading progress DURING it.
// ---------------------------------------------------------------------------
#[derive(Clone)]
struct EngineProgress {
    thinking: bool,
    sims_done: u32,
    sims_total: u32,
    value: f64,
    nps: f64,
    /// (notation, visit share, PV line as space-joined notations)
    top: Vec<(String, f32, String)>,
    gen: u64,
}

fn progress_cell() -> &'static Mutex<EngineProgress> {
    static CELL: std::sync::OnceLock<Mutex<EngineProgress>> = std::sync::OnceLock::new();
    CELL.get_or_init(|| {
        Mutex::new(EngineProgress {
            thinking: false,
            sims_done: 0,
            sims_total: 0,
            value: 0.0,
            nps: 0.0,
            top: Vec::new(),
            gen: 0,
        })
    })
}

// Bridge status side-channel: the external bridge POSTs a small JSON blob;
// the /external page GETs it with a freshness age. Dumb store, no app lock.
// ---------------------------------------------------------------------------
// PONDERING — background search on the OPPONENT-to-move position, run while
// the opponent thinks (started by POST /api/ponder, typically from the
// external bridge right after our move is confirmed). The accumulated tree is
// keyed by (position content, model generation); when the opponent's move
// arrives and /api/engine_move runs, the matching CHILD subtree seeds the real
// search — inherited simulations are pure clock savings. Any mismatch (rebuild
// to a different position, hot reload, new game) simply discards the tree.
// ---------------------------------------------------------------------------
struct PonderSlot {
    model_gen: u64,
    /// GAME generation the tree was built in. A ponder tree belongs to ONE
    /// game: `/api/new` and `/api/set_state` both bump `Game::gen`, so a stale
    /// tree can never be harvested by a later game. Without this, a scripted
    /// client that replays the SAME opening every game (the ka ladder, the
    /// barricade bridge) lands on a position the previous game's ponder root
    /// matches exactly, and the "fixed sims" first move silently inherits a
    /// WALL-CLOCK-dependent number of simulations. Measured 2026-08-11 on an
    /// audit webserve: a 512-sim first move inherited 2592 / 7712 / 10784 /
    /// 24096 sims after 2 / 6 / 10 / 20 s of prior ponder, and the move
    /// flipped between `a3h` and `h3h` purely as a function of that delay.
    game_gen: u64,
    result: quoridor::mcts::SearchResult,
    root_state: GameState,
}

fn ponder_slot() -> &'static Mutex<Option<PonderSlot>> {
    static CELL: std::sync::OnceLock<Mutex<Option<PonderSlot>>> = std::sync::OnceLock::new();
    CELL.get_or_init(|| Mutex::new(None))
}
fn ponder_stop() -> &'static std::sync::atomic::AtomicBool {
    static CELL: std::sync::OnceLock<std::sync::atomic::AtomicBool> = std::sync::OnceLock::new();
    CELL.get_or_init(|| std::sync::atomic::AtomicBool::new(false))
}
fn ponder_running() -> &'static std::sync::atomic::AtomicBool {
    static CELL: std::sync::OnceLock<std::sync::atomic::AtomicBool> = std::sync::OnceLock::new();
    CELL.get_or_init(|| std::sync::atomic::AtomicBool::new(false))
}

/// EXACT logical position equality for ponder-tree matching. Compares only the
/// game-defining fields (pawns, walls left, side, both wall sets); the DSU
/// scratch fields (`parent`/`rank`) depend on move ORDER and must not
/// participate.
///
/// This replaces a 128-bit mixed key whose low word was
/// `wall_h ^ wall_v.rotate_left(31)` — NOT injective across orientations: an
/// h-wall child at slot `b` collided with the v-wall child at slot
/// `(b + 33) % 64`. Observed live (2026-07-03, external bridge game): the
/// opponent played our `g4v` (v slot 30) while the ponder root also had legal
/// `f8h` (h slot 61 = 30 + 31); h-walls enumerate first, so the harvest seeded
/// the next search with the f8h child's subtree. The search inherited that
/// subtree's ROOT EDGES, chose a move that was only legal in the phantom
/// position (`c5v`), and the server applied it — desyncing the game vs the
/// site, which correctly refused the wall. Exact equality makes a wrong-child
/// match impossible (two distinct moves from one root always differ in pawn
/// destination or a wall bit).
fn same_position(a: &GameState, b: &GameState) -> bool {
    a.pawn == b.pawn
        && a.walls_left == b.walls_left
        && a.side == b.side
        && a.wall_h == b.wall_h
        && a.wall_v == b.wall_v
}

fn bridge_status_cell() -> &'static Mutex<(String, std::time::Instant)> {
    static CELL: std::sync::OnceLock<Mutex<(String, std::time::Instant)>> =
        std::sync::OnceLock::new();
    CELL.get_or_init(|| Mutex::new((String::new(), std::time::Instant::now())))
}

fn publish_progress(
    thinking: bool,
    done: u32,
    total: u32,
    value: f64,
    nps: f64,
    top: Vec<(String, f32, String)>,
) {
    let mut p = progress_cell().lock().unwrap();
    p.thinking = thinking;
    p.sims_done = done;
    p.sims_total = total;
    p.value = value;
    p.nps = nps;
    p.top = top;
    p.gen += 1;
}

/// Top-k root candidates with visit shares and PRINCIPAL VARIATIONS, decoded
/// against the advancing position (frames alternate per ply).
fn top_with_pv(
    res: &quoridor::mcts::SearchResult,
    root: &GameState,
    k: usize,
    pv_len: usize,
) -> Vec<(String, f32, String)> {
    let mut pol = res.policy();
    pol.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = Vec::new();
    for &(a, share) in pol.iter().take(k) {
        let pv_actions = res.principal_variation(a, pv_len);
        let mut st = *root;
        let mut names = Vec::new();
        for &act in &pv_actions {
            let Some(m) = index_to_move(&st, act) else { break };
            // PVs are advisory display data, but never show an illegal line.
            let mut buf = MoveBuf::new();
            generate_all_moves(&st, &mut buf);
            if !buf.as_slice().contains(&m) {
                break;
            }
            names.push(move_to_notation(m));
            st.make_move(m);
        }
        if names.is_empty() {
            continue;
        }
        let head = names[0].clone();
        out.push((head, share, names.join(" ")));
    }
    out
}

fn engine_advance(
    game: &mut Game,
    sims: u32,
    // MOVETIME MODE: when set, the chunk loop stops on the clock instead of
    // the sims budget (sims then only serves as the 10M runaway backstop).
    movetime_ms: Option<u64>,
    cpuct: f64,
    ev: &AnyEvaluator,
    move_cap: u32,
    batch_l: usize,
    model_gen: u64,
) -> Result<(), String> {
    if game.state.is_terminal() || game.ply >= move_cap {
        return Ok(()); // callers 409 first; kept as a defensive no-op
    }

    // MATE-IN-1: a pawn move that reaches our goal row ends the game — play it
    // instantly, nothing to search (and at panic-mode sim counts a search could
    // even miss it).
    if let Some(mv) = quoridor::instant_win_move(&game.state) {
        game.last_engine = Some(EngineInfo {
            notation: move_to_notation(mv),
            value: 1.0,
            top: vec![(move_to_notation(mv), 1.0, 0)],
        });
        game.apply_move(mv, true);
        return Ok(());
    }

    // RACE SHORTCUT (exact): once the OPPONENT is out of walls the pawn-only
    // race game is solved exactly (~13k states, a few ms). Commit to racing when
    // the solve PROVES a win (opponent can never interfere — their move set IS
    // the solved game's), or when the mover is also wall-less (fully determined
    // either way). A lost/drawn race with walls in hand falls through to search
    // (the walls may rescue it). Value shown is the PROVEN verdict.
    //
    // COEXISTENCE (sprint item A.4): at `walls_left == [0,0]` the memoized
    // ORACLE supersedes `race_solve` — same game, but it distinguishes DRAW
    // from LOSS (which `race_solve` collapses into `mover_wins == false`, so
    // this branch reported a flat `-1.0` for a HELD DRAW). Opt-in via
    // `QUORIDOR_ORACLE=1` so the default served engine is byte-identical.
    // `race_solve` keeps the `opp == 0, me > 0` stratum, which the oracle's
    // domain excludes; do not delete it.
    {
        let s = &game.state;
        let me = s.side as usize;
        if quoridor::solve::oracle_enabled() {
            if let Some((mv, ex)) = quoridor::solve::solve_endgame_move_tl(s) {
                game.last_engine = Some(EngineInfo {
                    notation: move_to_notation(mv),
                    value: ex.value() as f64,
                    top: vec![(move_to_notation(mv), 1.0, 0)],
                });
                game.apply_move(mv, true);
                return Ok(());
            }
        }
        if s.walls_left[1 - me] == 0 {
            if let Some((mv, win)) = quoridor::race_solve(s) {
                if win || s.walls_left[me] == 0 {
                    game.last_engine = Some(EngineInfo {
                        notation: move_to_notation(mv),
                        value: if win { 1.0 } else { -1.0 },
                        top: vec![(move_to_notation(mv), 1.0, 0)],
                    });
                    game.apply_move(mv, true);
                    return Ok(());
                }
            }
        }
    }

    // FORCED MATE vs 1-2 remaining opponent walls: exact proof search (cheap
    // internal gates; sound — only ever plays PROVEN wins, aborts to search).
    if let Some(mv) = quoridor::forced_win_move(&game.state) {
        game.last_engine = Some(EngineInfo {
            notation: move_to_notation(mv),
            value: 1.0,
            top: vec![(move_to_notation(mv), 1.0, 0)],
        });
        game.apply_move(mv, true);
        return Ok(());
    }

    let root = game.state; // snapshot for notation decode (pre-move frame)
    // Batched (virtual-loss) search: batch_l leaves per GPU forward instead of 1
    // — same sims, same strength (best move preserved), far lower latency.
    // BatchedConfig::sequential() at batch_l=1 is bit-identical to run_mcts.
    // ADAPTIVE WAVE WIDTH (Ishtar-style): scale the virtual-loss batch with
    // the sim budget — a fixed 8 starves the GPU on 50-100k-sim thinks, while
    // wave/total ratio is what governs distortion (even 256/80000 = 0.3% per
    // wave, far below the ~1% regime where batching measurably cost strength).
    // Floor at the configured batch_l, cap 256.
    //
    // TINY-BUDGET GUARD: below ~8 waves of budget, within-tree batching is
    // actively harmful — a budget <= batch_l is a SINGLE virtual-loss wave that
    // spreads every sim onto a different root child (all N==1, argmax
    // meaningless), and budgets a few waves deep stay vloss-flattened. Measured
    // live: bot@1-sim (raw policy) beat bot@8-sims in color-swapped duels, and
    // the webapp played "horribly" from 2..64 sims. Sequential exact PUCT costs
    // nothing at these budgets (latency is sub-second anyway).
    let batch_eff = if batch_l > 1 && sims >= 8 * batch_l as u32 {
        ((sims / 400) as usize).clamp(batch_l, 256)
    } else {
        1
    };
    let mut bcfg = if batch_eff > 1 {
        // Engine moves are argmax picks: smart pruning is provably identical
        // and returns unspent sims as latency savings; the in-tree solver adds
        // exact proof short-circuits on top.
        {
            let mut c = BatchedConfig::new_early_stop(batch_eff);
            c.solver = true;
            c
        }
    } else {
        let mut c = BatchedConfig::sequential();
        // Certified-endgame leaf hook (solve.rs) needs the solver flag; enable
        // it in the sequential low-sims path ONLY when the env knobs are on so
        // the default path stays byte-identical to the legacy behavior.
        if quoridor::solve::oracle_enabled() || quoridor::solve::solve_kmax() > 0 {
            c.solver = true;
        }
        c
    };
    // FPU: match the production search (selfplay.fpu_reduction = 0.2). The
    // BatchedConfig default (NaN = legacy Q=0 for unvisited children) is
    // actively harmful with a strong net: in even/losing positions every
    // unvisited child (Q=0) outscores the honestly-evaluated best (Q<0), the
    // search sprays single visits across junk moves, and argmax-visits turns
    // into noise — measured live as bot@1-sim beating bot@256-sims vs Ka@256.
    bcfg.fpu_reduction = 0.2;
    // CHUNKED search: 256-sim slices continued through the whole-tree carry
    // (the same primitive Gumbel's phases use — an exact continuation), with
    // progress published after every slice for the live analysis panel. Smart
    // pruning is applied MANUALLY at slice granularity (per-slice early_stop
    // would compare the visit gap against the slice budget, not the true
    // remaining total, and stop too eagerly).
    let mut chunk_bcfg = bcfg;
    chunk_bcfg.early_stop = false;
    let started = std::time::Instant::now();
    // PONDER HARVEST: if a background ponder tree exists whose root was the
    // OPPONENT-to-move position that led here, the child subtree matching the
    // current position seeds this search (inherited sims = saved clock). A
    // direct root match (same position re-searched) reuses the whole tree.
    let mut carry: Option<quoridor::mcts::SubTree> = None;
    let mut inherited: u32 = 0;
    {
        // The stop flag was set by the route handler; the ponder thread
        // deposits its tree at the next chunk boundary. Wait (bounded) for
        // that deposit — racing past it would waste the whole ponder.
        let mut waited = 0;
        while ponder_running().load(std::sync::atomic::Ordering::SeqCst) && waited < 300 {
            std::thread::sleep(std::time::Duration::from_millis(10));
            waited += 1;
        }
        let mut slot = ponder_slot().lock().unwrap();
        if let Some(p) = slot.take() {
            if p.model_gen == model_gen && p.game_gen == game.gen {
                if same_position(&p.root_state, &game.state) {
                    if let Some(st) = p.result.extract_root() {
                        inherited = st.root_visits();
                        carry = Some(st);
                    }
                } else {
                    // Child match: which legal move from the ponder root lands
                    // EXACTLY on the current position? (Exact state comparison
                    // — see same_position docs for the collision this fixes.)
                    let mut buf = MoveBuf::new();
                    generate_all_moves(&p.root_state, &mut buf);
                    for &m in buf.as_slice() {
                        let mut c = p.root_state;
                        c.make_move(m);
                        if same_position(&c, &game.state) {
                            let a = quoridor::move_to_index(&p.root_state, m);
                            if let Some(st) = p.result.extract_subtree(a) {
                                inherited = st.root_visits();
                                carry = Some(st);
                            }
                            break;
                        }
                    }
                }
            }
        }
    }
    if inherited > 0 {
        eprintln!("ponder hit: {inherited} inherited sims");
    }
    game.ponder_sims = inherited;
    let mut done: u32 = 0;
    let mut prev_root_visits: u32 = 0;
    let res = loop {
        // GEOMETRIC slice growth: small early slices give the live panel fast
        // first paint while the tree is cheap to carry; later slices grow so
        // the whole-tree clone in extract_root stays O(log) occurrences (a
        // fixed 256 made the carry cost quadratic in total sims — the observed
        // nps regression).
        let chunk = (done / 2).clamp(256, 4096).min(sims - done);
        let r = quoridor::mcts::run_mcts_batched_with_noise_reused(
            root, ev, chunk, cpuct, chunk_bcfg, None, None, carry.take(),
        );
        done += chunk;
        let root_visits: u32 = r.visit_counts.iter().map(|&(_, n)| n).sum();
        // Time budget: out of clock = done (movetime mode), regardless of sims.
        let out_of_time =
            movetime_ms.is_some_and(|ms| started.elapsed().as_millis() as u64 >= ms);
        // Publish live stats (top-3 by share with PV lines, eval, nps). In
        // movetime mode the progress denominator is a projection from the
        // measured rate so the bar still fills sensibly.
        let top_live = top_with_pv(&r, &root, 3, 8);
        let nps = root_visits as f64 / started.elapsed().as_secs_f64().max(1e-6);
        let total_display = match movetime_ms {
            Some(ms) => ((nps * ms as f64 / 1000.0) as u32).max(root_visits).min(sims),
            None => sims,
        };
        publish_progress(
            done < sims && !out_of_time,
            root_visits.min(total_display),
            total_display,
            r.root_value_side_to_move(),
            nps,
            top_live,
        );
        if done >= sims || out_of_time {
            break r;
        }
        // Solver/terminal short-circuit: the slice stopped growing the root.
        if root_visits == prev_root_visits {
            break r;
        }
        prev_root_visits = root_visits;
        // Manual smart pruning against the TRUE remaining budget.
        let (mut v1, mut v2) = (0u32, 0u32);
        for &(_, n) in &r.visit_counts {
            if n > v1 {
                v2 = v1;
                v1 = n;
            } else if n > v2 {
                v2 = n;
            }
        }
        if v1 - v2 > sims - done {
            break r;
        }
        carry = r.extract_root();
    };
    // Final publish keeps the last top moves + throughput so the frozen panel
    // shows the search's concluding view instead of a blank.
    let final_top = top_with_pv(&res, &root, 3, 8);
    let final_visits: u32 = res.visit_counts.iter().map(|&(_, n)| n).sum();
    publish_progress(
        false,
        final_visits.min(sims),
        sims,
        res.root_value_side_to_move(),
        final_visits as f64 / started.elapsed().as_secs_f64().max(1e-6),
        final_top,
    );
    // PROVEN-LOSS VETO: entering a lost-by-tempo race (e.g. a symmetric
    // position as the wrong color) is invisible to a value head that reads
    // "equal distances" — but once the opponent is in an exact prover's
    // domain, we can CHECK. Try candidates in visit order; skip any move that
    // hands the opponent a PROVEN win (both provers are sound — they only ever
    // claim wins they can prove, so this never rejects a good move). If every
    // viable candidate is proven lost, keep the search's choice (best
    // resistance).
    let mut ranked: Vec<(usize, u32)> = res.visit_counts.clone();
    ranked.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    // assemble_result's best_action carries the prior tie-break among
    // equal-visit moves; a plain visit sort re-breaks those ties by list
    // order (ascending action index — pawns before walls). Put best_action
    // at the front so the veto only overrides it when it is proven lost.
    if let Some(pos) = ranked.iter().position(|&(a, _)| a == res.best_action) {
        let ba = ranked.remove(pos);
        ranked.insert(0, ba);
    }
    let mut action = res.best_action;
    for (i, &(cand, n)) in ranked.iter().take(5).enumerate() {
        if n == 0 && i > 0 {
            break; // unvisited tail: no information
        }
        let Some(cmv) = index_to_move(&game.state, cand) else { continue };
        let mut child = game.state;
        child.make_move(cmv);
        if child.is_terminal() {
            action = cand; // our own win: take it
            break;
        }
        // Two exact provers cover complementary domains for "the opponent now
        // has a proven win":
        //   * forced_win_move — opponent-to-move proof vs OUR remaining walls,
        //     gated on us holding 1..=2 of them;
        //   * race_solve — when WE are the WALL-LESS side, the pawn-only race
        //     is the opponent's to solve exactly (they may simply ignore their
        //     own reserve, so a proven pawn-race win is a proven real-game
        //     win). Without this arm the veto was inert for the entire
        //     walls_left[us] == 0 endgame — exactly where lost-by-tempo races
        //     live (rulebook hardening pass; see tests/race_rulebook_tests.rs,
        //     corpus turn-77 position).
        let opp_proven_win = quoridor::forced_win_move(&child).is_some()
            || matches!(quoridor::race_solve(&child), Some((_, true)));
        if opp_proven_win {
            eprintln!(
                "proven-loss veto: {} hands the opponent a proven win — trying next candidate",
                move_to_notation(cmv)
            );
            continue;
        }
        action = cand;
        break;
    }
    let Some(mv) = index_to_move(&root, action) else {
        return Err(format!("engine action {action} did not map to a legal move"));
    };
    // FINAL LEGALITY GATE — never trust the search output blindly.
    // index_to_move DECODES an action without validating it, and a carried
    // (ponder) tree poisoned with another position's root edges once made the
    // search emit a move that was illegal in the real position; make_move
    // would apply it anyway and permanently desync every mirroring client.
    // Membership in the true legal set is the last line: on failure this move
    // request errors out (500) with the game untouched — the caller's retry
    // searches cold (the ponder slot was consumed above) and succeeds.
    {
        let mut legal = MoveBuf::new();
        generate_all_moves(&root, &mut legal);
        if !legal.as_slice().contains(&mv) {
            return Err(format!(
                "engine chose {} which is NOT legal in the current position (poisoned carry tree?) — move rejected, game untouched",
                move_to_notation(mv)
            ));
        }
    }

    // Top candidates by visit share, decoded against the pre-move frame.
    let mut pol = res.policy();
    pol.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut top = Vec::new();
    for &(a, share) in pol.iter().take(4) {
        if let Some(m) = index_to_move(&root, a) {
            let visits = res
                .visit_counts
                .iter()
                .find(|&&(ac, _)| ac == a)
                .map(|&(_, n)| n)
                .unwrap_or(0);
            top.push((move_to_notation(m), share, visits));
        }
    }
    game.last_engine = Some(EngineInfo {
        notation: move_to_notation(mv),
        value: res.root_value_side_to_move(),
        top,
    });
    game.apply_move(mv, true);
    Ok(())
}

// ----------------------------------------------------------------------------
// Tiny JSON field extraction for request bodies (controlled client, minimal).
// ----------------------------------------------------------------------------

/// Pull the raw value token for `"key"` out of a flat JSON object body. Returns a
/// trimmed slice: for a quoted string the inner text (unescaped naively); for a
/// bare token everything up to the next `,`/`}`. `None` if the key is absent.
fn json_field(body: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let start = body.find(&needle)? + needle.len();
    let rest = body[start..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    if let Some(after) = rest.strip_prefix('"') {
        // Quoted string — read until the next unescaped quote.
        let mut out = String::new();
        let mut chars = after.chars();
        while let Some(c) = chars.next() {
            match c {
                '"' => return Some(out),
                '\\' => {
                    if let Some(n) = chars.next() {
                        out.push(n);
                    }
                }
                c => out.push(c),
            }
        }
        Some(out)
    } else {
        // Bare token (number / bool / null).
        let end = rest.find([',', '}', ' ', '\n', '\r', '\t']).unwrap_or(rest.len());
        Some(rest[..end].to_string())
    }
}

// ----------------------------------------------------------------------------
// HTTP
// ----------------------------------------------------------------------------

const INDEX_HTML: &str = include_str!("../../webapp/index.html");
const APP_JS: &str = include_str!("../../webapp/app.js");
const STYLE_CSS: &str = include_str!("../../webapp/style.css");
// Vendored gorisanson/quoridor-ai (MIT) + our thin worker wrapper. Served so the
// client-side web worker can `importScripts` them. See webapp/vendor/gorisanson.
const GOR_GAME_JS: &str = include_str!("../../webapp/vendor/gorisanson/game.js");
const GOR_AI_JS: &str = include_str!("../../webapp/vendor/gorisanson/ai.js");
const GOR_WORKER_JS: &str = include_str!("../../webapp/gorisanson_worker.js");
const ONLINE_ENGINE_JS: &str = include_str!("../../webapp/online_engine.js");
const EXTERNAL_HTML: &str = include_str!("../../webapp/external.html");
const EXTERNAL_LIVE_JS: &str = include_str!("../../webapp/external_live.js");

fn write_response(stream: &TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\
         Cache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let mut s = stream;
    let _ = s.write_all(header.as_bytes());
    let _ = s.write_all(body);
    let _ = s.flush();
}

fn json_ok(stream: &TcpStream, body: &str) {
    write_response(stream, "200 OK", "application/json; charset=utf-8", body.as_bytes());
}

fn json_err(stream: &TcpStream, status: &str, msg: &str) {
    let body = format!("{{\"error\":{}}}", json_str(msg));
    write_response(stream, status, "application/json; charset=utf-8", body.as_bytes());
}

/// Hard byte cap on a single request/header line (over -> 431).
const MAX_HEADER_LINE: usize = 8 * 1024;
/// Hard byte cap on all header lines combined (over -> 431).
const MAX_HEADERS_TOTAL: usize = 32 * 1024;
/// Hard byte cap on the request body / Content-Length (over -> 413). Real bodies
/// here are <100 B; the cap mainly stops a hostile Content-Length from driving a
/// huge allocation, which under the release profile's panic=abort would kill the
/// whole server.
const MAX_BODY_BYTES: usize = 64 * 1024;

/// Read one `\n`-terminated line with a hard byte cap so a peer can't grow the
/// buffer unboundedly. `Ok(None)` = clean EOF before any byte;
/// `Err(InvalidData)` = the line exceeded `max` bytes.
fn read_line_capped<R: BufRead>(reader: &mut R, max: usize) -> io::Result<Option<String>> {
    let mut buf = Vec::new();
    let n = reader.by_ref().take(max as u64).read_until(b'\n', &mut buf)?;
    if n == 0 {
        return Ok(None);
    }
    if !buf.ends_with(b"\n") && n == max {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "line too long"));
    }
    Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
}

/// Consume (bounded, briefly) whatever request bytes are still in flight before
/// an early error response: closing the socket with unread input pending makes
/// the OS send a TCP RST, which can destroy the queued response before the
/// client reads it. Best effort — capped at 256 KiB and ~250 ms.
fn drain_before_error(stream: &TcpStream, reader: &mut impl Read) {
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(250)));
    let mut buf = [0u8; 4096];
    let mut budget: usize = 256 * 1024;
    while budget > 0 {
        match reader.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => budget = budget.saturating_sub(n),
        }
    }
}

/// True if an `Origin` header value points at this machine. Browsers attach
/// Origin to all cross-site requests (and to every POST), so rejecting non-local
/// origins stops drive-by pages from driving the API; non-browser clients (curl,
/// the Node verifier) send no Origin and are unaffected.
fn origin_is_local(origin: &str) -> bool {
    let rest = origin.split("://").nth(1).unwrap_or(origin);
    let hostport = rest.split('/').next().unwrap_or("");
    let host = if let Some(b) = hostport.strip_prefix('[') {
        b.split(']').next().unwrap_or("")
    } else {
        hostport.split(':').next().unwrap_or("")
    };
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1"
}

fn handle_client(stream: TcpStream, app: Arc<Mutex<AppState>>) -> io::Result<()> {
    let mut reader = BufReader::new(&stream);

    // Request line (length-capped).
    let request_line = match read_line_capped(&mut reader, MAX_HEADER_LINE) {
        Ok(Some(l)) => l,
        Ok(None) => return Ok(()),
        Err(e) if e.kind() == io::ErrorKind::InvalidData => {
            drain_before_error(&stream, &mut reader);
            json_err(&stream, "431 Request Header Fields Too Large", "request line too long");
            return Ok(());
        }
        Err(e) => return Err(e),
    };
    let mut it = request_line.split_whitespace();
    let method = it.next().unwrap_or("").to_string();
    let target = it.next().unwrap_or("").to_string();

    // Headers (we only care about Content-Length + Origin), with per-line and
    // total byte caps.
    let mut content_length = 0usize;
    let mut origin: Option<String> = None;
    let mut headers_total = 0usize;
    loop {
        let line = match read_line_capped(&mut reader, MAX_HEADER_LINE) {
            Ok(Some(l)) => l,
            Ok(None) => break,
            Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                drain_before_error(&stream, &mut reader);
                json_err(&stream, "431 Request Header Fields Too Large", "header line too long");
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        headers_total += line.len();
        if headers_total > MAX_HEADERS_TOTAL {
            drain_before_error(&stream, &mut reader);
            json_err(&stream, "431 Request Header Fields Too Large", "headers too large");
            return Ok(());
        }
        let t = line.trim_end();
        if t.is_empty() {
            break;
        }
        let low = t.to_ascii_lowercase();
        if let Some(rest) = low.strip_prefix("content-length:") {
            content_length = rest.trim().parse().unwrap_or(0);
        } else if let Some(rest) = low.strip_prefix("origin:") {
            origin = Some(rest.trim().to_string());
        }
    }

    // Same-machine only: reject anything a browser marks as coming from a
    // non-local page (CSRF / DNS-rebinding guard; see origin_is_local).
    if let Some(o) = origin.as_deref() {
        if !origin_is_local(o) {
            drain_before_error(&stream, &mut reader);
            json_err(&stream, "403 Forbidden", "cross-origin request rejected");
            return Ok(());
        }
    }

    // Body — bounded BEFORE the allocation.
    if content_length > MAX_BODY_BYTES {
        drain_before_error(&stream, &mut reader);
        json_err(&stream, "413 Payload Too Large", "request body too large");
        return Ok(());
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
    let body = String::from_utf8_lossy(&body).into_owned();
    drop(reader);

    // Path only (query string, if any, is ignored — the single game needs no key).
    let path = target.split('?').next().unwrap_or(target.as_str());

    match (method.as_str(), path) {
        // ---- static frontend ----
        ("GET", "/") | ("GET", "/index.html") => {
            write_response(&stream, "200 OK", "text/html; charset=utf-8", INDEX_HTML.as_bytes());
        }
        ("GET", "/app.js") => {
            write_response(&stream, "200 OK", "application/javascript; charset=utf-8", APP_JS.as_bytes());
        }
        ("GET", "/style.css") => {
            write_response(&stream, "200 OK", "text/css; charset=utf-8", STYLE_CSS.as_bytes());
        }
        // ---- Ishtar/Ka online engine client (wss to quoridor-ai.com) ----
        ("GET", "/online_engine.js") => {
            write_response(&stream, "200 OK", "application/javascript; charset=utf-8", ONLINE_ENGINE_JS.as_bytes());
        }
        // ---- vendored gorisanson AI (client-side worker) ----
        ("GET", "/gorisanson_worker.js") => {
            write_response(&stream, "200 OK", "application/javascript; charset=utf-8", GOR_WORKER_JS.as_bytes());
        }
        ("GET", "/vendor/gorisanson/game.js") => {
            write_response(&stream, "200 OK", "application/javascript; charset=utf-8", GOR_GAME_JS.as_bytes());
        }
        ("GET", "/vendor/gorisanson/ai.js") => {
            write_response(&stream, "200 OK", "application/javascript; charset=utf-8", GOR_AI_JS.as_bytes());
        }

        ("GET", "/external") | ("GET", "/external.html") => {
            write_response(&stream, "200 OK", "text/html; charset=utf-8", EXTERNAL_HTML.as_bytes());
        }
        ("GET", "/external_live.js") => {
            write_response(
                &stream,
                "200 OK",
                "application/javascript; charset=utf-8",
                EXTERNAL_LIVE_JS.as_bytes(),
            );
        }
        // ---- external bridge status side-channel (NO app lock) ----
        ("POST", "/api/bridge_status") => {
            let mut cell = bridge_status_cell().lock().unwrap();
            *cell = (body.trim().to_string(), std::time::Instant::now());
            json_ok(&stream, "{\"ok\":true}");
        }
        ("GET", "/api/bridge_status") => {
            let (status, at) = {
                let cell = bridge_status_cell().lock().unwrap();
                (cell.0.clone(), cell.1)
            };
            let age = at.elapsed().as_millis();
            if status.is_empty() {
                json_ok(&stream, "{\"age_ms\":null,\"status\":null}");
            } else {
                json_ok(
                    &stream,
                    &format!("{{\"age_ms\":{age},\"status\":{status}}}"),
                );
            }
        }

        // ---- live analysis progress (NO app lock — readable mid-search) ----
        ("GET", "/api/progress") => {
            let p = progress_cell().lock().unwrap().clone();
            let top_json: Vec<String> = p
                .top
                .iter()
                .map(|(n, s, pv)| {
                    format!("{{\"notation\":\"{n}\",\"share\":{s:.4},\"pv\":\"{pv}\"}}")
                })
                .collect();
            json_ok(
                &stream,
                &format!(
                    "{{\"thinking\":{},\"sims\":{},\"total\":{},\"value\":{:.4},\"nps\":{:.0},\"gen\":{},\"top\":[{}]}}",
                    p.thinking, p.sims_done, p.sims_total, p.value, p.nps, p.gen,
                    top_json.join(",")
                ),
            );
        }

        // ---- config (for the header display) ----
        ("GET", "/api/config") => {
            let app = app.lock().unwrap();
            let cuda = app.ev_cuda.is_some();
            json_ok(
                &stream,
                &format!(
                    "{{\"sims\":{},\"cpuct\":{},\"moveCap\":{},\"cudaAvailable\":{},\
                     \"defaultDevice\":{},\"devices\":[{}],\"modelGen\":{},\"batchL\":{}}}",
                    app.sims,
                    app.cpuct,
                    app.move_cap,
                    cuda,
                    json_str(&app.default_device),
                    if cuda { "\"gpu\",\"cpu\"" } else { "\"cpu\"" },
                    app.model_gen,
                    app.batch_l
                ),
            );
        }

        // ---- HOT MODEL RELOAD: rebuild both evaluators from the checkpoint ----
        // The running game is untouched — the next engine move simply searches
        // with the new net. On ANY load failure the OLD evaluators stay in place
        // (the app is never left without a working net) and the response is 500.
        //
        // LOCKING: the loads run WITHOUT the app mutex. Loading two TorchScript
        // modules takes tens of seconds; holding the lock across them froze
        // every endpoint for ~40s — observed live blocking the external
        // bridge's rebuild mid-3+2-game (the exact second the watcher's marker
        // file was written matched the stall's release). Only the final
        // pointer swap needs the lock. If a concurrent reload raced us, the
        // later swap simply wins — both were loaded from the same file.
        ("POST", "/api/reload_model") => {
            let (checkpoint, want_cuda, cuda_half) = {
                let app = app.lock().unwrap();
                (app.checkpoint.clone(), app.ev_cuda.is_some(), app.cuda_half)
            };
            let new_cpu = match TchEvaluator::with_config(&checkpoint, tch::Device::Cpu, false) {
                Ok(e) => e,
                Err(e) => {
                    json_err(
                        &stream,
                        "500 Internal Server Error",
                        &format!("cpu reload failed (old model kept): {e}"),
                    );
                    return Ok(());
                }
            };
            // The ORT model is re-read from QUORIDOR_ORT_MODEL (re-export it first).
            let new_cuda = if !want_cuda {
                None
            } else if let Some(ev) = ort_from_env() {
                Some(ev)
            } else {
                match TchEvaluator::with_config(&checkpoint, tch::Device::Cuda(0), cuda_half) {
                    Ok(e) => Some(e.into()),
                    Err(e) => {
                        json_err(
                            &stream,
                            "500 Internal Server Error",
                            &format!("cuda reload failed (old model kept): {e}"),
                        );
                        return Ok(());
                    }
                }
            };
            let mut app = app.lock().unwrap();
            app.ev_cpu = std::sync::Arc::new(new_cpu.into());
            app.ev_cuda = new_cuda.map(std::sync::Arc::new);
            app.model_gen += 1;
            eprintln!("model hot-reloaded from {} (gen {})", app.checkpoint, app.model_gen);
            json_ok(&stream, &format!("{{\"ok\":true,\"modelGen\":{}}}", app.model_gen));
        }

        // ---- state (the single game) ----
        ("GET", "/api/state") => {
            let app = app.lock().unwrap();
            json_ok(&stream, &state_json(&app.game));
        }

        // ---- new game (reset the single game) ----
        ("POST", "/api/new") => {
            ponder_stop().store(true, std::sync::atomic::Ordering::SeqCst);
            // Drop any deposited tree eagerly (frees a 400k-node tree; the
            // gen check in the harvest is what makes this SOUND — a ponder
            // thread still winding down will re-deposit with the OLD game_gen
            // and be rejected there).
            *ponder_slot().lock().unwrap() = None;
            // (gen bump happens below where the game is reset)
            let mut app = app.lock().unwrap();
            let gen = app.game.gen + 1;
            app.game = Game::new();
            app.game.gen = gen;
            json_ok(&stream, &state_json(&app.game));
        }

        // ---- externally-supplied move (Human click or gorisanson AI) ----
        // Applies a legal move for WHOEVER is to move. The frontend routes the
        // right controller; the engine still validates legality (never trusts
        // the client) so an illegal move is rejected, never applied.
        ("POST", "/api/move") => {
            ponder_stop().store(true, std::sync::atomic::Ordering::SeqCst);
            let mv_str = json_field(&body, "move").unwrap_or_default();
            let mut app = app.lock().unwrap();
            let move_cap = app.move_cap;
            let g = &mut app.game;
            if g.state.is_terminal() {
                json_err(&stream, "409 Conflict", "game already over");
                return Ok(());
            }
            if g.ply >= move_cap {
                json_err(&stream, "409 Conflict", "move cap reached (draw)");
                return Ok(());
            }
            let legal = legal_moves(&g.state);
            match parse_move(&mv_str, &legal) {
                Some(mv) => {
                    g.apply_move(mv, false);
                    json_ok(&stream, &state_json(g));
                }
                None => json_err(&stream, "400 Bad Request", "illegal or unrecognized move"),
            }
        }

        // ---- SET STATE: install an authoritative position directly (recovery) ----
        // The external bridge normally rebuilds the game from the SITE's move
        // history. That history is an optimistic client-side hook the site never
        // reconciles against its own server (only the rendered board state is,
        // via applyAuthoritativeState) — reconnect gaps, rejected optimistic
        // moves and ranked-set rematches (which skip the history reset when
        // matchNumber > 1) can corrupt it permanently. When rebuilds from
        // history stop matching the rendered board, the bridge falls back to
        // POSTing the rendered board state here and plays on from the position.
        //
        // Flat string fields (house JSON parser): pawns "r0,c0,r1,c1",
        // wallsLeft "w0,w1", hwalls/vwalls "slot,slot,..." (slot = sr*8 + sc on
        // the 8x8 interior grid), side "0|1", ply (best-effort move count; only
        // drives the move cap / UI). Everything is validated — ranges, pawn
        // distinctness, wall overlap/crossing, wall accounting, and path
        // existence for both pawns; any failure is a 400 and the running game
        // is untouched.
        ("POST", "/api/set_state") => {
            fn u8_list(s: &str) -> Option<Vec<u8>> {
                let t = s.trim();
                if t.is_empty() {
                    return Some(Vec::new());
                }
                t.split(',').map(|x| x.trim().parse::<u8>().ok()).collect()
            }
            let built = (|| -> Result<(GameState, u32), String> {
                let pawns = u8_list(&json_field(&body, "pawns").ok_or("missing pawns")?)
                    .ok_or("bad pawns")?;
                if pawns.len() != 4 {
                    return Err("pawns must be r0,c0,r1,c1".into());
                }
                if pawns.iter().any(|&v| v > 8) {
                    return Err("pawn coords out of range".into());
                }
                let (p0, p1) = (pawns[0] * 9 + pawns[1], pawns[2] * 9 + pawns[3]);
                if p0 == p1 {
                    return Err("pawns overlap".into());
                }
                let wl = u8_list(&json_field(&body, "wallsLeft").ok_or("missing wallsLeft")?)
                    .ok_or("bad wallsLeft")?;
                if wl.len() != 2 || wl.iter().any(|&v| v > 10) {
                    return Err("wallsLeft must be w0,w1 in 0..=10".into());
                }
                let hw = u8_list(&json_field(&body, "hwalls").unwrap_or_default())
                    .ok_or("bad hwalls")?;
                let vw = u8_list(&json_field(&body, "vwalls").unwrap_or_default())
                    .ok_or("bad vwalls")?;
                if hw.iter().chain(vw.iter()).any(|&s| s >= 64) {
                    return Err("wall slot out of range".into());
                }
                if hw.len() + vw.len() != (20 - wl[0] as usize - wl[1] as usize) {
                    return Err("wall count does not match wallsLeft".into());
                }
                // Overlap/crossing checks on the slot masks before touching a state.
                let (mut mh, mut mv) = (0u64, 0u64);
                for &s in &hw {
                    let (sc, bit) = (s % 8, 1u64 << s);
                    let adj = bit | if sc > 0 { bit >> 1 } else { 0 } | if sc < 7 { bit << 1 } else { 0 };
                    if mh & adj != 0 {
                        return Err(format!("h-wall overlap at slot {s}"));
                    }
                    mh |= bit;
                }
                for &s in &vw {
                    let (sr, bit) = (s / 8, 1u64 << s);
                    let adj = bit | if sr > 0 { bit >> 8 } else { 0 } | if sr < 7 { bit << 8 } else { 0 };
                    if mv & adj != 0 {
                        return Err(format!("v-wall overlap at slot {s}"));
                    }
                    mv |= bit;
                }
                if mh & mv != 0 {
                    return Err("h/v walls cross".into());
                }
                let side = json_field(&body, "side")
                    .and_then(|s| s.parse::<u8>().ok())
                    .filter(|&s| s <= 1)
                    .ok_or("side must be 0 or 1")?;
                let ply = json_field(&body, "ply").and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                let mut st = GameState::with_pawns(p0, p1, side);
                st.walls_left = [wl[0], wl[1]];
                for &s in &hw {
                    st.setup_wall(s as usize, true);
                }
                for &s in &vw {
                    st.setup_wall(s as usize, false);
                }
                if !reaches(st.pawn_bb(0), GOAL[0], st.hblock, st.vblock)
                    || !reaches(st.pawn_bb(1), GOAL[1], st.hblock, st.vblock)
                {
                    return Err("a pawn has no path to its goal".into());
                }
                Ok((st, ply))
            })();
            match built {
                Err(e) => json_err(&stream, "400 Bad Request", &e),
                Ok((st, ply)) => {
                    ponder_stop().store(true, std::sync::atomic::Ordering::SeqCst);
                    let mut app = app.lock().unwrap();
                    let gen = app.game.gen + 1;
                    app.game = Game {
                        state: st,
                        ply,
                        last_engine: None,
                        ponder_sims: 0,
                        gen,
                        moves: Vec::new(),
                        engine_sides: [false; 2],
                        // move list can't be complete from here on — this
                        // game is not minable for loss seeds
                        mining_ok: false,
                    };
                    eprintln!(
                        "set_state: authoritative position installed (ply {ply}, gen {gen})"
                    );
                    json_ok(&stream, &state_json(&app.game));
                }
            }
        }

        // ---- PONDER: background search on the current (opponent-to-move)
        //      position; harvested by the next engine_move on a matching child.
        ("POST", "/api/ponder") => {
            let (state, ev, model_gen, game_gen, batch_l, cpuct) = {
                let app = app.lock().unwrap();
                if app.game.state.is_terminal() {
                    json_err(&stream, "409 Conflict", "game already over");
                    return Ok(());
                }
                let ev = match &app.ev_cuda {
                    Some(e) => e.clone(),
                    None => app.ev_cpu.clone(),
                };
                (app.game.state, ev, app.model_gen, app.game.gen, app.batch_l, app.cpuct)
            };
            // Restart semantics: signal any active ponder to wind down, wait
            // briefly for it to deposit, then start fresh on this position.
            ponder_stop().store(true, std::sync::atomic::Ordering::SeqCst);
            let mut waited = 0;
            while ponder_running().load(std::sync::atomic::Ordering::SeqCst) && waited < 200 {
                thread::sleep(std::time::Duration::from_millis(10));
                waited += 1;
            }
            ponder_stop().store(false, std::sync::atomic::Ordering::SeqCst);
            ponder_running().store(true, std::sync::atomic::Ordering::SeqCst);
            thread::spawn(move || {
                const PONDER_CAP: u32 = 400_000; // 1M trees OOM'd the process twice — clone-heavy carry
                let mut bcfg =
                    BatchedConfig::new(((PONDER_CAP / 400) as usize).clamp(batch_l.max(1), 256));
                bcfg.solver = true;
                bcfg.fpu_reduction = 0.2; // match production search (see engine_advance)
                let mut carry: Option<quoridor::mcts::SubTree> = None;
                let mut done: u32 = 0;
                let mut last: Option<quoridor::mcts::SearchResult> = None;
                while done < PONDER_CAP
                    && !ponder_stop().load(std::sync::atomic::Ordering::SeqCst)
                {
                    // 1024 cap keeps the stop latency (one chunk) ~300ms so
                    // the harvester's wait almost never times out.
                    let chunk = (done / 2).clamp(256, 1024).min(PONDER_CAP - done);
                    let r = quoridor::mcts::run_mcts_batched_with_noise_reused(
                        state, &*ev, chunk, cpuct, bcfg, None, None, carry.take(),
                    );
                    done += chunk;
                    let visits: u32 = r.visit_counts.iter().map(|&(_, n)| n).sum();
                    publish_progress(
                        true,
                        visits.min(PONDER_CAP),
                        PONDER_CAP,
                        r.root_value_side_to_move(),
                        0.0,
                        Vec::new(),
                    );
                    carry = r.extract_root();
                    let stalled = carry
                        .as_ref()
                        .map(|c| c.root_visits() == visits && visits < done)
                        .unwrap_or(false);
                    last = Some(r);
                    if stalled {
                        break; // solver proved the root; nothing more to learn
                    }
                }
                if let Some(r) = last {
                    *ponder_slot().lock().unwrap() = Some(PonderSlot {
                        model_gen,
                        game_gen,
                        result: r,
                        root_state: state,
                    });
                }
                publish_progress(false, 0, 0, 0.0, 0.0, Vec::new());
                ponder_running().store(false, std::sync::atomic::Ordering::SeqCst);
            });
            json_ok(&stream, "{\"ok\":true,\"pondering\":true}");
        }

        // ---- OUR bot move (advance one ply); optional per-request sims/c_puct ----
        ("POST", "/api/engine_move") => {
            let mut guard = app.lock().unwrap();
            // Reborrow the guard ONCE into a plain &mut AppState so the borrow
            // checker can split disjoint fields (&ev + &mut game) in the single
            // engine_advance call below.
            let app: &mut AppState = &mut guard;
            let move_cap = app.move_cap;
            // Finished/capped games are a 409, matching /api/move (a silent
            // no-op is indistinguishable from a move to a scripted client).
            if app.game.state.is_terminal() {
                json_err(&stream, "409 Conflict", "game already over");
                return Ok(());
            }
            if app.game.ply >= move_cap {
                json_err(&stream, "409 Conflict", "move cap reached (draw)");
                return Ok(());
            }
            // Device selection first — it bounds the sims cap. Explicit `device`
            // ("gpu"/"cuda"/"cpu"), else the startup default. GPU uses the
            // pre-loaded CUDA evaluator when present; a "gpu" request with no
            // CUDA silently falls back to CPU (never errors).
            let want = json_field(&body, "device").unwrap_or_else(|| app.default_device.clone());
            let use_cuda =
                matches!(want.as_str(), "gpu" | "cuda") && app.ev_cuda.is_some();
            // Per-request overrides (default to the startup values). The search
            // runs under the app mutex, so the sims cap bounds how long one
            // request can wedge the server: CPU is ~25x slower per sim, hence
            // its much lower cap (2000 ≈ ~2 min worst case vs 20000 on GPU).
            // GPU: effectively uncapped (adaptive wave width keeps even
            // million-sim thinks tractable; the time manager governs real
            // budgets). CPU stays low (25x slower per sim).
            let max_sims: u32 = if use_cuda { 10_000_000 } else { 2000 };
            // movetime (ms): time-budget mode — sims becomes the runaway backstop.
            let movetime = json_field(&body, "movetime")
                .and_then(|s| s.parse::<u64>().ok())
                .map(|ms| ms.clamp(50, 3_600_000));
            let sims = json_field(&body, "sims")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(if movetime.is_some() { max_sims } else { app.sims })
                .clamp(1, max_sims);
            let cpuct = json_field(&body, "c_puct")
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .map(|v| v.clamp(0.01, 100.0))
                .unwrap_or(app.cpuct);
            let ev: &AnyEvaluator = if use_cuda {
                app.ev_cuda.as_deref().unwrap()
            } else {
                &app.ev_cpu
            };
            let batch_l = app.batch_l;
            // Atomic rebuild->move for scripted clients: reject if the game
            // was recreated since the caller last observed it.
            if let Some(eg) = json_field(&body, "expectGen").and_then(|s| s.parse::<u64>().ok()) {
                if eg != app.game.gen {
                    json_err(
                        &stream,
                        "409 Conflict",
                        &format!(
                            "game generation changed (expected {eg}, now {}) — re-sync",
                            app.game.gen
                        ),
                    );
                    return Ok(());
                }
            }
            ponder_stop().store(true, std::sync::atomic::Ordering::SeqCst);
            let model_gen = app.model_gen;
            match engine_advance(
                &mut app.game,
                sims,
                movetime,
                cpuct,
                ev,
                move_cap,
                batch_l,
                model_gen,
            ) {
                Ok(()) => json_ok(&stream, &state_json(&app.game)),
                Err(e) => json_err(&stream, "500 Internal Server Error", &e),
            }
        }

        _ => {
            json_err(&stream, "404 Not Found", "no such endpoint");
        }
    }
    Ok(())
}

// ----------------------------------------------------------------------------
// Config + main
// ----------------------------------------------------------------------------

fn env_str(key: &str, default: &str) -> String {
    env::var(key).unwrap_or_else(|_| default.to_string())
}
fn env_u64(key: &str, default: u64) -> u64 {
    env::var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}
fn env_f64(key: &str, default: f64) -> f64 {
    env::var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn main() {
    let checkpoint = env_str("QUORIDOR_CHECKPOINT", "webapp/champion.pt");
    // PLANES AUTO-DETECT: the deploy pipeline can swap a 20-plane champion in
    // where a 16-plane one lived (first observed Aug 11: prod11's first
    // promotion crash-looped 9171 — the net wanted 20 channels, the env
    // default fed it 16). Probe the traced module with zeros at each plane
    // count and serve whatever the checkpoint actually is. An explicit
    // QUORIDOR_PLANES still wins (set_var here feeds every evaluator
    // construction, including /api/reload_model's).
    let planes = detect_planes(&checkpoint);
    env::set_var("QUORIDOR_PLANES", planes.to_string());
    println!("serving planes = {planes} (checkpoint {checkpoint})");
    let sims = (env_u64("QUORIDOR_NSIMS", 400) as u32).max(1);
    let cpuct = env_f64("QUORIDOR_CPUCT", 1.5);
    let move_cap = (env_u64("QUORIDOR_MOVECAP", 400) as u32).max(1);
    let port = env_u64("QUORIDOR_PORT", 8080) as u16;
    // QUORIDOR_DEVICE=cpu forces the *default* device to CPU; otherwise the default
    // is GPU whenever CUDA loads. (Both evaluators are loaded regardless, so the
    // UI toggle always works.)
    let force_cpu_default = env::var("QUORIDOR_DEVICE")
        .map(|v| v.eq_ignore_ascii_case("cpu"))
        .unwrap_or(false);

    // Always load a CPU evaluator (explicit Device::Cpu, fp32).
    let ev_cpu = match TchEvaluator::with_config(&checkpoint, tch::Device::Cpu, false) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("failed to load CPU checkpoint {checkpoint}: {e}");
            eprintln!(
                "ensure the net exists and the libtorch DLLs are on PATH \
                 (LIBTORCH_USE_PYTORCH=1; torch\\lib on PATH)."
            );
            std::process::exit(1);
        }
    };
    // Also load a CUDA evaluator when a GPU is present (RTX 4070 Ti). Failure is
    // non-fatal — GPU is simply unavailable and the app runs CPU-only.
    // QUORIDOR_FP16=1 runs the CUDA evaluator in half precision: ~10-15% faster
    // forwards at play-time batch sizes on the 4070 Ti, argmax-stable (~2e-2
    // logit tolerance vs fp32 — no practical strength change). CPU stays fp32.
    let cuda_half = env_str("QUORIDOR_FP16", "0") == "1";
    let cuda_available = tch::Cuda::is_available();
    // QUORIDOR_BACKEND=ort takes the GPU slot; unset or failed, the slot stays
    // the tch CUDA evaluator.
    let ev_ort = ort_from_env();
    let ev_cuda = if ev_ort.is_some() {
        ev_ort
    } else if cuda_available {
        match TchEvaluator::with_config(&checkpoint, tch::Device::Cuda(0), cuda_half) {
            Ok(e) => {
                println!(
                    "CUDA evaluator loaded (Device::Cuda(0), {}).",
                    if cuda_half { "fp16" } else { "fp32" }
                );
                Some(e.into())
            }
            Err(e) => {
                eprintln!("CUDA is available but the CUDA evaluator failed to load ({e}); GPU disabled.");
                None
            }
        }
    } else {
        None
    };
    let default_device = if ev_cuda.is_some() && !force_cpu_default {
        "gpu".to_string()
    } else {
        "cpu".to_string()
    };

    println!(
        "quoridor webserve: checkpoint={checkpoint} sims={sims} cpuct={cpuct} move_cap={move_cap} \
         port={port} cuda={} default_device={default_device}",
        ev_cuda.is_some()
    );

    // batch_l: within-tree batching width for the bot's search (see AppState).
    let batch_l = (env_u64("QUORIDOR_BATCH_L", 8) as usize).clamp(1, 64);

    let app = Arc::new(Mutex::new(AppState {
        game: Game::new(),
        ev_cpu: std::sync::Arc::new(ev_cpu.into()),
        ev_cuda: ev_cuda.map(std::sync::Arc::new),
        sims,
        cpuct,
        move_cap,
        default_device,
        checkpoint,
        model_gen: 1,
        cuda_half,
        batch_l,
    }));

    let listener = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("failed to bind 127.0.0.1:{port}: {e}");
            std::process::exit(1);
        }
    };
    // ALSO listen on IPv6 loopback: Windows resolves `localhost` to ::1 first,
    // and with only the v4 socket bound every fresh connection paid a ~200ms
    // try-::1-then-fall-back penalty (measured: 400-sim move 550ms via
    // `localhost` vs 80ms via `127.0.0.1`). Non-fatal if ::1 is unavailable.
    if let Ok(l6) = TcpListener::bind(("::1", port)) {
        let app6 = Arc::clone(&app);
        thread::spawn(move || {
            for stream in l6.incoming() {
                if let Ok(stream) = stream {
                    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(10)));
                    let app = Arc::clone(&app6);
                    thread::spawn(move || {
                        let _ = handle_client(stream, app);
                    });
                }
            }
        });
    } else {
        eprintln!("note: could not bind [::1]:{port}; `localhost` may connect slowly on Windows");
    }
    println!("Quoridor web app running:  http://localhost:{port}");
    println!("  (Ctrl-C to stop)");

    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                // A slow/hung peer can't pin a thread forever (read side only —
                // long MCTS responses still write freely).
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(10)));
                let app = Arc::clone(&app);
                thread::spawn(move || {
                    let _ = handle_client(stream, app);
                });
            }
            Err(e) => eprintln!("connection error: {e}"),
        }
    }
}
