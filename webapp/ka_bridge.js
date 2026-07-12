"use strict";
// ---------------------------------------------------------------------------
// Ka sidecar — exposes the LOCAL Ka engine (sugiyama2718/Quoridor, the model
// behind quoridor-ai.netlify.app, running headless via ka/ka_server.py) over
// the same local WebSocket protocol online_engine.js speaks, replacing the
// dead wss://quoridor-ai.com/ka websocket.
//
//   client -> {"token":...}                  handshake: ignored
//   client -> setoption name visits value N  Ka search_nodes (uncapped locally)
//   client -> makemove m1 [m2 ...]           OUR notation; kept as a history
//   client -> go                             POST /move {actions, search_nodes}
//   server <- bestmove <move> | log Error: ...
//
// Notation: ka_server speaks Ka's native coordinates — a pure vertical mirror
// of ours (pawn rank r -> 10-r, wall rank r -> 9-r, columns and orientation
// unchanged; proven move-for-move by ka/conform.py against both engines'
// full legal sets). Ka is stateless per query: the full flipped history is
// sent on every `go`.
// ---------------------------------------------------------------------------

const { WebSocketServer } = require("ws");

const PORT = Number(process.env.KA_PORT || 9712);
const API = process.env.KA_API || "http://127.0.0.1:9715/move";

// ours <-> Ka: vertical mirror (self-inverse).
function flip(mv) {
  const t = mv.trim().toLowerCase();
  if (t.length === 2) return t[0] + String(10 - Number(t[1]));
  if (t.length === 3) return t[0] + String(9 - Number(t[1])) + t[2];
  throw new Error(`unparseable move ${t}`);
}

const wss = new WebSocketServer({ host: "127.0.0.1", port: PORT });
console.log(`[ka-bridge] listening on ws://127.0.0.1:${PORT} -> ${API}`);

wss.on("connection", (ws) => {
  let history = []; // our notation
  let visits = 1000;
  console.log("[ka-bridge] game started");

  ws.on("message", async (data) => {
    const msg = data.toString().trim();
    if (msg.startsWith("{")) return; // handshake
    const parts = msg.split(/\s+/);
    if (parts[0] === "setoption") {
      const nameIdx = parts.indexOf("name");
      const valIdx = parts.indexOf("value");
      if (nameIdx >= 0 && valIdx >= 0 && parts[nameIdx + 1] === "visits") {
        visits = Math.max(1, Number(parts[valIdx + 1]) || 1000);
      }
      return;
    }
    if (parts[0] === "makemove") {
      try {
        for (const m of parts.slice(1)) {
          const t = m.trim().toLowerCase();
          flip(t); // validate shape before recording
          history.push(t);
        }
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
          body: JSON.stringify({
            actions: history.map(flip),
            search_nodes: visits,
          }),
          // 20k nodes at ~350 nodes/s ≈ 60s; leave slack.
          signal: AbortSignal.timeout(600000),
        });
        if (!res.ok) throw new Error(`ka_server ${res.status}: ${(await res.text()).slice(0, 150)}`);
        const body = await res.json();
        if (!body.action) throw new Error(`no action in response: ${JSON.stringify(body).slice(0, 150)}`);
        const our = flip(body.action);
        if (typeof body.value === "number") {
          ws.send(`info string value ${body.value.toFixed(3)} nodes ${body.nodes ?? visits}`);
        }
        ws.send(`bestmove ${our}`);
      } catch (e) {
        console.error(`[ka-bridge] ${e.message}`);
        ws.send(`log Error: ${e.message}`);
      }
      return;
    }
  });

  ws.on("close", () => console.log("[ka-bridge] game over"));
});
