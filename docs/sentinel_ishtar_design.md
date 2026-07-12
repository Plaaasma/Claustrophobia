# Sentinel Mode 2 — automated Ishtar-Short probe (DESIGN, not yet implemented)

*Companion to `src/bin/sentinel.rs` (Mode 1 "anchor" is implemented there). This
document is the full automation design for the EXTERNAL absolute-strength leg:
scripted match probes against Ishtar-Short on quoridor-ai.com. Roadmap item 2.3;
protocol facts below are drawn from the verified notes in `webapp/ISHTAR.md`
and the working browser client `webapp/online_engine.js`.*

> **HARD PRECONDITION: do NOT run games against quoridor-ai.com without an
> explicit go from the user.** Their service is free, unauthenticated, and has
> a history of fragility (down 2026-06-15 → 2026-07-06). Everything below is
> sized for courtesy: a probe is ~16–20 games fired only on a promotion event,
> never on a timer, one game at a time, with a kill switch.

## 1. Why this leg exists

The anchor sentinel (Mode 1) detects drift against our OWN frozen past. The
incident class that actually hurt us — warm-start forgetting, where self-Elo
climbed while strength against Ishtar collapsed — is only visible against an
EXTERNAL reference whose strength never co-drifts with our run. Ishtar-Short
(3200 visits, the site's second preset) is the community's de-facto ladder rung:
we currently beat Intuition (=2 visits, a near-zero bar) and lose to Short, so
Short win-rate is a live, sensitive dial exactly where our strength sits.

## 2. Architecture

One new Node script — `webapp/sentinel_ishtar.js` (headless, `node:` runtime,
`ws` npm package already vendored under `webapp/node_modules`) — orchestrating
two backends per game:

```
                 ┌────────────────────────────────────────────┐
                 │        sentinel_ishtar.js (Node)           │
                 │  game loop · notation · pairing · scoring  │
                 └───────┬──────────────────────────┬─────────┘
        HTTP (localhost) │                          │ WebSocket (TLS)
                         ▼                          ▼
        our `webserve` bin (:8080)        wss://quoridor-ai.com/ishtar-v3
        /api/new /api/state /api/move     handshake · setoption · makemove
        /api/engine_move {sims,device}    go · bestmove   (Glendenning walls)
```

- **Our side** goes through the running `webserve` HTTP API, NOT a private
  engine embed: `/api/move` re-validates every move (never trust the wire) and
  `/api/engine_move {sims: 3200, device: "gpu"}` gives us the same 3200-visit
  budget Ishtar-Short gets. `webserve` holds ONE game, so the probe owns the
  server for its duration (run it on a scratch `QUORIDOR_PORT`, not the box's
  interactive instance).
- **Ishtar side** is a headless port of the `OnlineEngine` class in
  `webapp/online_engine.js`. That client is browser-bound only through
  `window.*` globals and the DOM `WebSocket` — the protocol logic (connect →
  handshake → sync → go → bestmove) ports to Node by swapping in the `ws`
  package and deleting the UI hooks. Port the class, do not rewrite it: its
  quirk handling is verified live (see §3).

## 3. Protocol facts the port must preserve (all verified, `ISHTAR.md`)

1. **Handshake**: first frame after open is the JSON
   `{"token":"rbt_token_*","version":"0.0.0"}` (a literal placeholder from the
   site bundle), then Ishtar's static options
   `setoption name display value false`,
   `setoption name alternative_action_threshold value 0.1`.
2. **Connection = session**: the engine's game state lives on the socket; there
   is no `newgame` command. **Open a fresh socket per game**, close it at game
   end (this is the site's own flow).
3. **The engine never auto-applies its own bestmove** — every applied move,
   including Ishtar's own, is sent back via `makemove` before the next `go`.
   Keep the `syncedPlies` bookkeeping from `online_engine.js` verbatim.
4. **Glendenning notation**: wall ranks shift +1 on the wire (our `e3h` → wire
   `e4h`, wire `e4h` → our `e3h`); pawn moves are untouched (`toWire`/`fromWire`
   in `online_engine.js`).
5. **Strength**: before each `go`, re-send
   `setoption name visits value 3200` and
   `setoption name parallelism value 32` (the site's Short preset).
6. **`log Error` is not always an error**: both engines route benign warnings
   through it (`[ts WARN puct::backprop] ...`) and then answer `bestmove`
   normally. Keep the client's rule: warning-shaped `log Error` lines are
   noise; only non-warning `log Error` fails the request.
7. **Openings**: sync by replaying the full history (`makemove m1 m2 ...`) from
   ply 0. Ishtar DOES honor `setposition` (verified), but full-history
   `makemove` keeps our wire traffic identical to the site's own flow and works
   unchanged if we ever add a Ka probe (Ka ignores `setposition`).
8. **Timing**: Ishtar-Short answers in ~5 s/move; the browser client's 240 s
   Short timeout is the right ceiling.

## 4. Match design

- **Budget**: 8–10 color-swapped PAIRS per promotion (16–20 games,
  ≈ 45–90 min at ~5 s/move both sides). Enough for the tripwire purpose:
  a >2σ / >20-point collapse shows in one probe; forgetting-class drifts show
  as a 2–3-promotion trend.
- **Openings**: the SAME opening machinery as the gate and the anchor sentinel
  — `load_opening_book(runs/openings/human_openings.jsonl)` →
  `opening_starts()` → `opening_index(pair_seed, n)` per pair, both games of a
  pair from the same opening with colors swapped. (The script replays the
  opening plies into BOTH backends: `/api/move` on ours, the initial `makemove`
  history on Ishtar's socket.) This kills the same White-bias blindness the
  start position has, and makes probe numbers comparable across promotions
  when seeded identically (fixed seed per ladder, CRN across champions).
- **Scoring**: pentanomial pair bins exactly as in `eval.rs`
  (`pair_bin`, `[LL, LD, WL+DD, WD, WW]`), score = points/2N. Report
  `elo_from_score` vs Ishtar-Short as the ladder value. A configurable floor
  (start ≈ current baseline − 10 points) flags `regression: true`; but the
  primary consumer is the TREND across promotions, not a single verdict.
- **Determinism caveat**: Ishtar randomizes among near-equal moves
  (`alternative_action_threshold 0.1`), so probe games are NOT reproducible;
  the fixed opening set is what keeps variance across probes comparable.

## 5. Game loop (per game)

```
1. POST /api/new                                  (fresh local game)
2. open fresh WS → handshake → static setoptions
3. replay opening plies:  /api/move for each  +  collect into history[]
4. loop until terminal or move-cap:
     if our turn:    POST /api/engine_move {sims:3200}  → move m
     if Ishtar turn: send "makemove <history delta, wire-notation>"
                     send strength setoptions, send "go"
                     await "bestmove" (240 s timeout) → fromWire → m
                     POST /api/move {move: m}   ← authoritative legality check
     append m to history[]
5. winner from GET /api/state (terminal side), record; close WS
6. cooldown sleep (default 20 s) before the next game
```

## 6. Failure handling

| Failure | Handling |
|---|---|
| WS connect fails | retry with backoff (0 s/1 s/3 s — the client's schedule); after 3 failed games in a row, declare **`ishtar_unavailable`** and exit 4 — an outage is NOT a regression (3-week-outage precedent) |
| `bestmove` timeout (240 s) | teardown socket (a late bestmove must never desync the next request — client precedent), retry the game ONCE from scratch, else mark the game `aborted` |
| non-warning `log Error` | abort the game, count it `aborted` |
| Ishtar bestmove rejected by `/api/move` (400) | abort the game, log the wire+translated move (indicates a notation bug on OUR side — fail loudly, do not score) |
| local `webserve` unreachable / 409 | abort the probe, exit 1 (operator error) |
| aborted games | a pair with any aborted game is EXCLUDED from the pentanomial score; a probe with < 5 scored pairs reports `insufficient: true` instead of a verdict |
| kill switch | `QUORIDOR_SENTINEL_STOP=1` (checked between moves) and SIGINT both finish-and-close the current socket cleanly |

## 7. Courtesy / rate limiting (non-negotiable defaults)

- ONE socket, ONE game, ONE outstanding `go` at a time — never parallel games.
- ≥ 20 s cooldown between games; ≤ 10 pairs per probe; probes fire ONLY on a
  champion promotion (champion.pt mtime change, the `champion_watcher.sh`
  pattern), never on a cron loop.
- Hard daily cap (default 2 probes / 24 h) so a promotion burst can't hammer
  their tunnel.
- Abort the whole probe on the `ishtar_unavailable` signal rather than
  retry-storming. Fallback references when Ishtar is down: the local Titanium
  bridge (`webapp/titanium_bridge.js`, same wire protocol on
  `ws://127.0.0.1:9711`), gorisanson, and the frozen-anchor leg (Mode 1) —
  which is exactly why Mode 1 is the primary and this leg is additive.

## 8. Output

- Append one JSON line per probe to **`runs/ishtar_ladder.jsonl`**:
  ```json
  {"ts":"2026-07-07T12:00:00Z","champion":"webapp/champion.pt",
   "champion_mtime":1720353600,"engine":"ishtar","strength":"short",
   "visits":3200,"pairs_scored":8,"aborted_games":1,
   "penta":[1,2,3,2,0],"score":0.469,"elo_vs_ishtar_short":-21.6,
   "floor":0.35,"regression":false,"insufficient":false,"secs":3120}
  ```
- Mirror the same record onto the NDJSON event stream (`QUORIDOR_EVENTS`, event
  type `ishtar_probe`) so it lands in wandb next to `eval_match`/`promotion`.
- Exit codes: 0 ok, 1 operator/local error, 3 regression, 4 ishtar_unavailable.

## 9. Planned invocation (once approved)

```bash
# scratch server for the probe (not the interactive one)
QUORIDOR_PORT=8090 ./target/release/webserve &
node webapp/sentinel_ishtar.js --server http://127.0.0.1:8090 \
     --pairs 8 --strength short --seed 20260707 \
     --book runs/openings/human_openings.jsonl \
     --ladder runs/ishtar_ladder.jsonl
```

Wired (later) into the promotion watcher as: anchor sentinel first (cheap,
local); on anchor-OK, Ishtar probe if the daily cap allows.

## 10. Open questions for the go decision

1. Green light to run at all, and the per-day cap (default 2 probes).
2. Also probe Ka (`wss://quoridor-ai.com/ka`, official notation, full-history
   sync only)? Same script, one flag — but doubles external traffic.
3. Floor calibration: needs one manual baseline probe against Short to set the
   initial `elo_vs_ishtar_short` reference before the regression flag means
   anything.
