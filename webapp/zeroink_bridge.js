"use strict";
// ---------------------------------------------------------------------------
// Zero-Ink sidecar — exposes https://quoridor-zero.ink (kkyyaa's engine, a
// STATELESS JSON API) over the same local WebSocket protocol online_engine.js
// speaks for Ishtar/Ka/Titanium, so the webapp only needs a config entry.
//
//   client -> {"token":...}                  handshake: ignored
//   client -> setoption name visits value N  clamped to the server's 100..1000
//   client -> makemove m1 [m2 ...]           OUR notation, replayed into a
//                                            local state tracker (dest-based:
//                                            pawn notation IS the destination,
//                                            so no rules engine is needed)
//   client -> go                             POST /api/play {state, visits}
//   server <- bestmove <move> | log Error: ...
//
// Frames match ours exactly: cell = row*9+col (their target 13 == our e2);
// wall {x,y} -> our slot (sr=y, sc=x), same convention as wallz.gg (pinned
// empirically there; every reply is validated by the webapp before applying,
// so a mismatch fails loudly).
// ---------------------------------------------------------------------------

const { WebSocketServer } = require("ws");

const PORT = Number(process.env.ZEROINK_PORT || 9713);
const API = process.env.ZEROINK_API || "https://quoridor-zero.ink/api/play";

function startState() {
  return {
    currentPlayer: 0,
    player0Cell: 4, // e1
    player1Cell: 76, // e9
    player0Walls: 10,
    player1Walls: 10,
    horizontalWalls: [],
    verticalWalls: [],
  };
}

function applyOurMove(st, notation) {
  const t = notation.trim().toLowerCase();
  const mover = st.currentPlayer;
  if (t.length === 3 && (t[2] === "h" || t[2] === "v")) {
    const x = t.charCodeAt(0) - 97; // our sc
    const y = Number(t[1]) - 1; // our sr
    if (!(x >= 0 && x < 8 && y >= 0 && y < 8)) throw new Error(`bad wall ${t}`);
    (t[2] === "h" ? st.horizontalWalls : st.verticalWalls).push({ x, y });
    if (mover === 0) st.player0Walls -= 1;
    else st.player1Walls -= 1;
  } else if (t.length === 2) {
    const c = t.charCodeAt(0) - 97;
    const r = Number(t[1]) - 1;
    if (!(c >= 0 && c < 9 && r >= 0 && r < 9)) throw new Error(`bad pawn ${t}`);
    const cell = r * 9 + c;
    if (mover === 0) st.player0Cell = cell;
    else st.player1Cell = cell;
  } else {
    throw new Error(`unparseable move ${t}`);
  }
  st.currentPlayer = 1 - mover;
}

function toOurNotation(move) {
  if (move.kind === "pawn") {
    const c = move.target % 9;
    const r = Math.floor(move.target / 9);
    return `${String.fromCharCode(97 + c)}${r + 1}`;
  }
  // orientation arrives as "horizontal"/"vertical" — our notation wants h/v
  return `${String.fromCharCode(97 + move.x)}${move.y + 1}${(move.orientation || "?")[0]}`;
}

const wss = new WebSocketServer({ host: "127.0.0.1", port: PORT });
console.log(`[zeroink-bridge] listening on ws://127.0.0.1:${PORT} -> ${API}`);

wss.on("connection", (ws) => {
  let state = startState();
  let visits = 400;
  console.log("[zeroink-bridge] game started");

  ws.on("message", async (data) => {
    const msg = data.toString().trim();
    if (msg.startsWith("{")) return; // handshake
    const parts = msg.split(/\s+/);
    if (parts[0] === "setoption") {
      const nameIdx = parts.indexOf("name");
      const valIdx = parts.indexOf("value");
      if (nameIdx >= 0 && valIdx >= 0 && parts[nameIdx + 1] === "visits") {
        // their public API enforces 100..1000
        visits = Math.min(1000, Math.max(100, Number(parts[valIdx + 1]) || 400));
      }
      return;
    }
    if (parts[0] === "makemove") {
      try {
        for (const m of parts.slice(1)) applyOurMove(state, m);
      } catch (e) {
        ws.send(`log Error: ${e.message}`);
      }
      return;
    }
    if (parts[0] === "go") {
      try {
        const res = await fetch(API, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ state, visits }),
          signal: AbortSignal.timeout(120000),
        });
        if (!res.ok) throw new Error(`api ${res.status}`);
        const body = await res.json();
        if (!body.move) throw new Error(`no move in response`);
        const our = toOurNotation(body.move);
        if (typeof body.score === "number") {
          ws.send(`info string score ${body.score.toFixed(3)} visits ${visits} thinkMs ${body.thinkMs ?? "?"}`);
        }
        ws.send(`bestmove ${our}`);
      } catch (e) {
        console.error(`[zeroink-bridge] ${e.message}`);
        ws.send(`log Error: ${e.message}`);
      }
      return;
    }
  });

  ws.on("close", () => console.log("[zeroink-bridge] game over"));
});
