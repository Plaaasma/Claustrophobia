"use strict";
// ---------------------------------------------------------------------------
// Titanium sidecar — exposes the LOCAL titanium-quoridor UCI engine
// (github.com/titaniummachine1/titanium-quoridor, alpha-beta + ACE eval) over
// the SAME WebSocket protocol online_engine.js already speaks for Ishtar/Ka,
// so the webapp needs nothing but a config entry.
//
//   client -> {"token":...}                    handshake: ignored
//   client -> setoption name visits value N    mapped to a search budget below
//   client -> makemove m1 [m2 ...]             appended to the game history
//   client -> go                               UCI: position startpos moves ...
//                                                   + go <budget>  -> bestmove
//   server <- info string ...                  relayed from the engine
//   server <- bestmove <move>
//
// Notation: titanium's native algebraic is string-identical to OURS (pawn
// "e2", wall "e3h" — verified by probe; the webapp additionally validates
// every move it applies, so a mismatch fails loudly, not silently).
//
// One engine process per WebSocket connection (the client opens a socket per
// game, matching the Ishtar site's lifecycle). Engine killed on socket close.
//
// visits -> budget map (alpha-beta engine; visits are an MCTS concept, so the
// presets translate to depth/movetime):
//   <=2      -> depth 2        ("intuition")
//   <=1000   -> movetime 500
//   <=3200   -> movetime 2000  ("short")
//   <=200000 -> movetime 8000  ("medium")
//   else     -> movetime 20000 ("long")
// ---------------------------------------------------------------------------

const { WebSocketServer } = require("ws");
const { spawn } = require("child_process");
const path = require("path");

const PORT = Number(process.env.TITANIUM_PORT || 9711);
const ENGINE = process.env.TITANIUM_BIN || path.join(__dirname, "titanium.exe");

function budgetFor(visits) {
  if (visits <= 2) return "depth 2";
  if (visits <= 1000) return "movetime 500";
  if (visits <= 3200) return "movetime 2000";
  if (visits <= 200000) return "movetime 8000";
  return "movetime 20000";
}

const wss = new WebSocketServer({ host: "127.0.0.1", port: PORT });
console.log(`[titanium-bridge] listening on ws://127.0.0.1:${PORT} (engine: ${ENGINE})`);

wss.on("connection", (ws) => {
  const eng = spawn(ENGINE, ["uci"], { stdio: ["pipe", "pipe", "pipe"] });
  const history = [];
  let visits = 3200;
  let buf = "";

  console.log(`[titanium-bridge] game started (engine pid ${eng.pid})`);
  eng.stdout.on("data", (d) => {
    buf += d.toString();
    let nl;
    while ((nl = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line) continue;
      if (line.startsWith("bestmove")) {
        const mv = line.split(/\s+/)[1];
        if (mv && mv !== "(none)") ws.send(`bestmove ${mv}`);
        else ws.send("log Error: engine returned no move");
      } else if (line.startsWith("info")) {
        ws.send(line);
      }
    }
  });
  eng.stderr.on("data", (d) => console.error(`[titanium ${eng.pid}] ${d.toString().trim()}`));
  eng.on("exit", (code) => {
    if (code !== 0 && code !== null) {
      console.error(`[titanium-bridge] engine ${eng.pid} exited ${code}`);
      try { ws.send("log Error: engine process died"); } catch (_) {}
    }
  });

  ws.on("message", (data) => {
    const msg = data.toString().trim();
    if (msg.startsWith("{")) return; // JSON handshake — ignore
    const parts = msg.split(/\s+/);
    if (parts[0] === "setoption") {
      // "setoption name visits value N" — only visits matters to us
      const nameIdx = parts.indexOf("name");
      const valIdx = parts.indexOf("value");
      if (nameIdx >= 0 && valIdx >= 0 && parts[nameIdx + 1] === "visits") {
        visits = Number(parts[valIdx + 1]) || visits;
      }
      return;
    }
    if (parts[0] === "makemove") {
      history.push(...parts.slice(1));
      return;
    }
    if (parts[0] === "go") {
      const pos = history.length
        ? `position startpos moves ${history.join(" ")}`
        : "position startpos";
      eng.stdin.write(pos + "\n");
      eng.stdin.write(`go ${budgetFor(visits)}\n`);
      return;
    }
    // setposition unsupported (client is told via supportsSetposition:false)
  });

  ws.on("close", () => {
    console.log(`[titanium-bridge] game over (engine pid ${eng.pid})`);
    try { eng.stdin.write("quit\n"); } catch (_) {}
    setTimeout(() => { try { eng.kill(); } catch (_) {} }, 500);
  });
});
