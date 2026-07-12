# Quoridor web app

A tiny, zero-dependency browser front-end for the Quoridor AlphaZero bot.

**One game, two configurable side controllers.** Each color's controller is a
dropdown — **Human**, **Our Bot** (the trained net + MCTS), **gorisanson AI**
(the external MIT engine, run client-side), or the online engines **Ishtar** /
**Ka** from quoridor-ai.netlify.app (reputedly the strongest Quoridor bots;
played over their public websocket — see `ISHTAR.md`). Any combination works:
Human vs Bot, Bot vs Ishtar, gorisanson vs Ka, Human vs Human, etc. Pick the
two controllers, press **New Game**, and the turn loop drives whoever is to move:

- **Human** — the board accepts clicks (highlighted squares to move, grooves to
  place walls).
- **Our Bot** — `POST /api/engine_move` with the chosen sim count.
- **gorisanson** — the vendored worker searches, its move is mapped to our
  notation, and applied via `POST /api/move`.
- **Ishtar / Ka** — `online_engine.js` relays the game to
  `wss://quoridor-ai.com/{ishtar-v3,ka}`, translates the returned `bestmove`
  (Ishtar's Glendenning wall ranks are shifted by one), and applies it via
  `POST /api/move`. Strength presets (Intuition/Short/Medium/Long) mirror the
  site's visit counts. Needs internet; one socket per engine per game.

NOTE: the server **embeds** `index.html` / `app.js` / `online_engine.js` at
compile time (`include_str!`), so adding the online engines needs a
`cargo build --release --features nn --bin webserve` + server restart before
they appear at :9171 (stop the champion watcher first — `webapp/watcher.pid`).

**Start / Pause / Step + a speed slider** control the pace of the auto-players.

### Color ⇄ engine-side mapping

| color | engine side | start | goal | pawn |
|-------|-------------|-------|------|------|
| **Red**  | P0 | rank 1 (top)    | rank 9 (bottom) | red |
| **Blue** | P1 | rank 9 (bottom) | rank 1 (top)    | blue |

Our Rust engine stays the **single source of truth** for legality and winner
(`run_mcts` over `TchEvaluator`, `generate_all_moves` / `index_to_move`,
`GameState::make_move` / terminal detection). The client is never trusted — every
move (human or gorisanson) is validated by the engine before it is applied.

## Opponent AI credit / license

The external opponent is **[gorisanson/quoridor-ai](https://github.com/gorisanson/quoridor-ai)**,
an MIT-licensed pure-JavaScript MCTS Quoridor AI. Its `game.js` and `ai.js` are
**vendored** under `webapp/vendor/gorisanson/` (unmodified) alongside the upstream
`LICENSE`, served as static files, and run entirely in the browser (a web worker)
via our thin wrapper `webapp/gorisanson_worker.js`. Attribution also appears in
the app UI footer.

## Architecture

- `src/bin/webserve.rs` — hand-rolled blocking `std::net::TcpListener` HTTP/1.1
  server (house style: no frameworks, no new deps). One thread per connection; a
  single `Arc<Mutex<AppState>>` holds **one** `Game` + the two pre-loaded
  `TchEvaluator`s (CPU always, CUDA when available — both loaded once at
  startup). JSON is hand-rolled. WHO drives each side is a frontend concern —
  the backend only applies a client move, runs our bot for the side to move, or
  resets.
- `webapp/index.html`, `webapp/style.css`, `webapp/app.js` — the single-page
  front-end, embedded into the binary via `include_str!` (no build step, no npm).
- `webapp/gorisanson_worker.js` — worker wrapper: builds a gorisanson `Game` from
  our board state, runs its AI off-thread, maps the move back to our notation.
- `webapp/vendor/gorisanson/{game.js,ai.js,LICENSE}` — vendored MIT AI, served
  (and `include_str!`-embedded) so the worker can `importScripts` them.
  (Upstream's own `worker.js` is vendored alongside for completeness but is
  never served or used — our `gorisanson_worker.js` wrapper replaces it.)
- `webapp/champion.pt` — the trained TorchScript net (default checkpoint).
- `webapp/verify_gorisanson.js` — Node verification harness (see below).

### Coordinate mapping (ours ⇄ gorisanson)

Both engines use the **same physical grid**: `row 0 = top`, `col 0 = left`, origin
top-left. So pawn positions and wall anchors map with the **identity** `(row,col)`,
and wall orientation is preserved (a horizontal wall `(r,c)` blocks the row-r/r+1
boundary over cols `c,c+1`; vertical `(r,c)` blocks cols `c,c+1` over rows
`r,r+1`).

The only difference is which player index owns which goal (our P0 → row 8, our
P1 → row 0). gorisanson stores `goalRow` as a **per-pawn field** (the AI reads
`pawn.goalRow` everywhere), so **no board flip and no index swap** is needed: the
worker builds gorisanson `pawns[0]` = our P0 (goalRow 8), `pawns[1]` = our P1
(goalRow 0), copies walls with identity coords, reconstructs the derived arrays
(`openWays`, `validNextWalls`, `_probableNextWalls`), and sets `game.turn = ply`
(so `turn % 2` == our side-to-move, since our side == `ply % 2`). gorisanson's
returned tuple maps back to our notation: pawn `[r,c]` → `file(c)(r+1)`; H-wall →
`…h`; V-wall → `…v` — the strings `/api/move` accepts. Verified, not assumed.

### JSON API

| Method + path                          | Body                              | Returns |
|----------------------------------------|-----------------------------------|---------|
| `GET  /`                               | —                                 | HTML page |
| `GET  /app.js`, `/style.css`           | —                                 | static assets |
| `GET  /gorisanson_worker.js`           | —                                 | worker wrapper |
| `GET  /vendor/gorisanson/{game,ai}.js` | —                                 | vendored MIT AI |
| `GET  /api/config`                     | —                                 | `{sims, cpuct, moveCap, cudaAvailable, defaultDevice, devices}` |
| `GET  /api/state`                      | —                                 | full board state (see below) |
| `POST /api/new`                        | `{}`                              | reset the game, returns state |
| `POST /api/move`                       | `{move}`                          | apply an external legal move (notation `e2`/`e3h`/`e3v` or legal index) for the side to move |
| `POST /api/engine_move`                | `{sims?, c_puct?, device?}`       | run our MCTS (per-request `sims`/`c_puct`/`device`, else startup defaults), apply the bot's move, returns state (with `lastEngine`) |

State payload: `pawns` `[[r,c],[r,c]]` (P0, P1), `wallsLeft` `[n,n]`,
`hwalls`/`vwalls` (anchor `[sr,sc]` lists), `side` (0=Red/P0, 1=Blue/P1), `ply`,
`terminal`, `winner` (`null|0|1`), `legal` (list of `{index, notation,
kind:"pawn"|"wall", ...}` for the side to move), and `lastEngine` (`{notation,
value, top:[{notation, share, visits}]}` or `null`).

## Sim count (strength) — configurable per player

- **Our Bot:** the UI "Our Bot sims" input is sent as `sims` on every
  `/api/engine_move`. The backend clamps it per device — `[1, 20000]` on GPU,
  `[1, 2000]` on CPU (CPU is ~25× slower per sim and the search runs under the
  app mutex, so the CPU cap bounds the worst-case server stall to ≈2 min) — and
  passes it to `run_mcts` for that call (defaulting to `QUORIDOR_NSIMS` when
  absent). `c_puct` is also accepted per-request (default `QUORIDOR_CPUCT`).
- **gorisanson:** the UI "gorisanson sims" input is passed into the worker as
  `numOfMCTSSimulations` for each of its moves.

Higher sims = stronger + slower for that player.

## CPU / GPU toggle (Our Bot inference) — default GPU

The server loads **two** evaluators from the same checkpoint at startup: a CPU
`TchEvaluator` (`Device::Cpu`) and — when `tch::Cuda::is_available()` (true on this
box, RTX 4070 Ti) — a CUDA one (`Device::Cuda(0)`, fp32). The UI "Our Bot device"
toggle sends `device: "gpu" | "cpu"` on every `/api/engine_move`, and the backend
picks the matching pre-loaded evaluator for that call:

- **Default = GPU** (both the server default and the UI default) whenever CUDA
  loaded; `QUORIDOR_DEVICE=cpu` forces the *default* to CPU (both evaluators are
  still loaded, so the toggle keeps working).
- A `"gpu"` request with no CUDA silently falls back to CPU (never errors). If
  CUDA isn't available the UI disables the GPU option (CPU only).

GPU is fast + strong; CPU is much slower but uses **zero training-GPU time**.
Measured on this box at `sims=400`: **GPU ≈ 1.0 s/move vs CPU ≈ 23 s/move (~24×)**.

## Build

Rust 1.96 with the `nn` feature (links libtorch via pip torch). PowerShell:

```powershell
$env:LIBTORCH_USE_PYTORCH="1"
$env:PATH="C:\Users\Liam\AppData\Local\Programs\Python\Python312\Lib\site-packages\torch\lib;$env:PATH"
cargo build --release --features nn --bin webserve
```

The default zero-dep build (`cargo build`, no `nn`) remains untouched and never
links libtorch.

## Run

The same `torch\lib` must be on `PATH` at runtime:

```powershell
$env:LIBTORCH_USE_PYTORCH="1"
$env:PATH="C:\Users\Liam\AppData\Local\Programs\Python\Python312\Lib\site-packages\torch\lib;$env:PATH"
$env:QUORIDOR_PORT="9171"     # optional; default 8080
cargo run --release --features nn --bin webserve
# or: .\target\release\webserve.exe
```

Then open **http://localhost:9171** (or 8080 if you didn't set `QUORIDOR_PORT`).
Run from the repo root so `webapp/champion.pt` resolves (the whole front-end and
the vendored gorisanson AI are embedded at compile time).

## Config (environment variables)

| Var                   | Default              | Meaning |
|-----------------------|----------------------|---------|
| `QUORIDOR_CHECKPOINT` | `webapp/champion.pt` | TorchScript net to play |
| `QUORIDOR_DEVICE`     | _(unset)_            | set to `cpu` to force the **default** device to CPU; else default is GPU when CUDA loads. Both evaluators load regardless, so the per-request `device` / UI toggle always works |
| `QUORIDOR_NSIMS`      | `400`                | **default** our-bot MCTS sims/move (overridable per request via `sims`) |
| `QUORIDOR_CPUCT`      | `1.5`                | **default** PUCT constant (overridable per request via `c_puct`) |
| `QUORIDOR_MOVECAP`    | `400`                | hard ply cap (draw if reached) |
| `QUORIDOR_PORT`       | `8080`               | listen port (binds `127.0.0.1`) |

## Verification

`ours ⇄ gorisanson` mapping + role model + per-request sims is checked end-to-end
by a Node harness (`node webapp/verify_gorisanson.js`, with the server running;
`BASE=http://localhost:9171` by default) that loads the vendored `game.js` +
`ai.js` in a `vm` context and drives the server over HTTP:

- **Part A — legal-set parity:** over real our-bot self-play positions (pawns +
  walls, both sides to move), our engine's legal set (`/api/state`) vs
  gorisanson's own legal set mapped back to our notation → **16 positions,
  0 mismatches**.
- **Part B — full game:** Red=Our-Bot vs Blue=gorisanson over the API; every
  gorisanson move mapped back and applied via `/api/move` → **59 plies,
  29 gorisanson moves, 0 legal-set mismatches, 0 fallbacks, 0 illegal moves
  rejected**, winner declared.
- **Part C — per-request sims:** `/api/engine_move` with `sims=100` and `sims=800`
  both return a legal move (ply advances, no error); think-time scales with sims
  (on the default GPU: ~0.16 s vs ~1.3 s).

Device toggle (separately, via curl): at `sims=400`, `{"device":"gpu"}` ≈ **1.0 s**
vs `{"device":"cpu"}` ≈ **23 s** (~24× faster), both returning a legal move;
`/api/config` reports `cudaAvailable:true, defaultDevice:"gpu"`.

## Notes / limitations

- Single local user in mind: one game lives in memory; requests serialize behind
  one mutex (our MCTS runs under the lock). A server restart resets the game.
- gorisanson runs client-side (browser web worker); the Node harness reproduces
  it in a `vm` for headless verification.
- gorisanson's `ai.js` has a couple of hardcoded early-opening book moves that
  bypass its own legality check; the client validates every proposed move against
  our authoritative legal set and falls back to a legal shortest-path pawn move if
  needed (not observed in verification — `fallbackUsed: 0`).
- Our Bot defaults to GPU inference, which shares the box's GPU with any running
  training/self-play (a slight slowdown while you play test games). Switch the
  "Our Bot device" toggle to CPU for zero training-GPU impact.
- Binds to `127.0.0.1` only (local machine).
