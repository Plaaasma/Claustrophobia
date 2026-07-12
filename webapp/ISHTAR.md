# Ishtar / Ka online engines (quoridor-ai.com)

Protocol notes for the engines behind <https://quoridor-ai.netlify.app/>
("the strongest Quoridor AI"), reverse-engineered from the site's JS bundle
(`/assets/index-xQ3tC4A2.js`) and verified with live websocket probes
(2026-07-02). Integrated here via `online_engine.js` + `app.js`.

## Endpoints

| Engine | URL | Notation | Notes |
|--------|-----|----------|-------|
| Ishtar | `wss://quoridor-ai.com/ishtar-v3` | Glendenning | AlphaZero-style, the site's flagship |
| Ka     | `wss://quoridor-ai.com/ka`        | Official    | TensorFlow-based (server logs TF warnings) |

- No auth: on open the client sends the JSON handshake
  `{"token":"rbt_token_*","version":"0.0.0"}` — the token is a literal
  placeholder string hard-coded in the site's bundle, not a per-session mint.
- No Origin check: verified the server accepts `Origin: http://localhost:9171`
  and no Origin at all. Browser-side `WebSocket` from our page works directly;
  no local relay needed.
- Connection = session: the engine keeps its game state (and search tree) per
  connection. The site starts every new game by closing and reopening the
  socket; there is no `newgame` wire command.

## Wire protocol (UCI-like text frames)

Client → server (one command per frame):

```
{"token":"rbt_token_*","version":"0.0.0"}   # first frame after open (JSON)
setoption name <key> value <value>
makemove <m1> [<m2> ...]                    # apply moves (engine notation)
setposition <H> / <V> / <p1> <p2> / <w1> <w2> / <toMove>
go                                          # search, answer with bestmove
go ponder                                   # (site's ponder mode; unused here)
stop                                        # cancels ponder (unused here)
```

Server → client:

```
log Debug: ...                              # noise (tunnel/validation)
log Error: ...                              # failure — but BOTH engines also route
                                            # benign warnings here and then answer
                                            # bestmove normally (observed live):
                                            #   Ka:     "log Error: WARNING:tensorflow ..."
                                            #   Ishtar: "log Error: [ts WARN puct::backprop] Sim N
                                            #            reached already-known hash ...; skipping"
                                            # -> treat warning-shaped lines as noise
info <fields>                               # progress/eval, e.g.:
                                            #   info ready
                                            #   info Updating tree with actions: [e2, e8]
                                            #   info time 10 playertomove 2 root_score 0.009 score 0.009 ... visits 3229 depth 18
                                            #   info multipv 1 score ... pv e8 e3 e7 ...
bestmove <move>                             # the reply to `go` (engine notation)
```

Important: the engine does NOT auto-apply its own `bestmove`. The site (and
we) send every applied move back via `makemove`, including the engine's own.

### setoption values used by the site

Per-engine static options (sent once after the handshake):

- Ishtar: `display=false`, `alternative_action_threshold=0.1`
- Ka: none

Per-strength ("time to move") options, re-sent before every `go`:

| Strength  | Ishtar visits / parallelism | Ka visits |
|-----------|-----------------------------|-----------|
| Intuition | 2 / 1                       | 1         |
| Short     | 3200 / 32                   | 1000      |
| Medium    | 200000 / 1024               | 5000      |
| Long      | 1000000 / 2048              | 20000     |

i.e. `setoption name visits value 3200`, and for Ishtar additionally
`setoption name parallelism value 32`.

### setposition format

From the bundle (used to start from a non-initial position):

```
<hWalls> / <vWalls> / <p1pos> <p2pos> / <p1wallsLeft> <p2wallsLeft> / <playerToMove 1|2>
```

`hWalls`/`vWalls` are the wall coordinates concatenated with no separator
(e.g. `e3d6`), in the engine's notation (so rank+1 for Ishtar walls, see
below). Empty wall lists serialize as empty strings (`" /  / e5 e9 / ..."`).
Player positions are never rank-shifted. We use `setposition` only as the
resync fallback when the full move history is unknown (page loaded
mid-game); the normal path is incremental `makemove`.

Engine support (verified live with a forced-win probe,
`setposition  /  / e8 e2 / 0 0 / 2` where only `e1` avoids losing):

- **Ishtar honors it** (answered `bestmove e1`, `game_length 1.000`).
  Note: with `alternative_action_threshold 0.1` Ishtar randomizes among
  near-equal moves, so in trivially-won positions it may play any winning
  move, not the fastest one.
- **Ka silently IGNORES it** (kept answering from the initial position).
  Ka can only be synced by replaying the full game via `makemove` — our
  client refuses to drive Ka without a from-move-1 history (the webapp
  persists the history in sessionStorage across reloads to keep this rare).

## Board / move encoding → our conventions

Their internal model: columns `a..i`, rows `1..9`; player 1 starts `e1` and
races to row 9, player 2 starts `e9` and races to row 1; player 1 moves first;
`playerToMove ∈ {1,2}`. From the bundle's `pawnCanMove`, their **official**
wall coordinate is the (min-col, min-row) square of the wall's 2x2 junction:
an H wall at `(x,r)` blocks row `r`↔`r+1` crossings at columns `x,x+1`; a V
wall at `(x,r)` blocks column `x`↔`x+1` crossings at rows `r,r+1`.

Map their row `r` → our row `r-1` (our rows 0-8 top-down), column letter
identity. Then their player 1 = our P0 (starts (0,4), goal row 8), player 2 =
our P1, and — checking both wall types — their **official notation is
string-identical to ours**:

- pawn: their `e2` ≡ our `e2` (dest col 4, row 1)
- wall: their official `e3h` ≡ our `e3h` (slot sr=2, sc=4, H blocks south
  edges of (2,4),(2,5)); same identity for `v`.

So **Ka: identity mapping both directions.**

**Ishtar speaks Glendenning**: same as official except wall moves have their
rank shifted **+1 on the wire** (bundle shifts wall coords "Up" when
serializing, "Down" when parsing; pawn moves untouched). So:

- sending to Ishtar: our `e3h` → wire `e4h` (wire wall ranks run 2..9)
- receiving from Ishtar: wire `e4h` → our `e3h`

Verified empirically: Ishtar accepted wire `e9h` (= official/our `e8h`,
out-of-range 1..8 would have been rejected under official notation) and
answered coherently (`info Updating tree with actions: [e2, e8, e9h]`,
p2 winning eval after p1 wasted a wall behind itself).

## Session flow used by our integration (per engine turn)

1. Ensure socket open (reconnect with backoff if not); on open send handshake
   + static setoptions, then sync: full `makemove <history>` when we have the
   game from ply 0, else `setposition <current>`.
2. Send any moves made since the last sync (`makemove a b ...`).
3. Send strength setoptions, then `go`.
4. Await `bestmove`, translate (Glendenning wall rank −1 for Ishtar), play it
   through our server `/api/move` (authoritative legality check), then it gets
   `makemove`d back on the next sync.

New Game / role change / game end / page unload → socket closed (site
behavior; engines are per-connection). One socket per engine, one `go`
outstanding at a time, no polling.

## Observed timing

- Ka @1000 visits: ~5-10 s to first bestmove (incl. model warmup).
- Ishtar @3200 visits: ~5 s. Ishtar reports `info time <ds?> ... visits ...`
  and a `multipv ... pv ...` line before `bestmove`.
