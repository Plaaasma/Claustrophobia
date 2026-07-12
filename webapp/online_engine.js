"use strict";

// ---------------------------------------------------------------------------
// Engine client for external opponents. Ishtar rides the quoridor-ai.com
// websocket (protocol reverse-engineered from the site's bundle; ISHTAR.md).
// Titanium, Zero-Ink and Ka are LOCAL sidecar bridges speaking the same wire
// protocol (titanium_bridge.js / zeroink_bridge.js / ka_bridge.js).
//
// Wire protocol (text frames over a WebSocket):
//   -> {"token":"rbt_token_*","version":"0.0.0"}     JSON handshake on open
//   -> setoption name <k> value <v>
//   -> makemove <m1> [m2 ...]                        moves in ENGINE notation
//   -> setposition <H> / <V> / <p1> <p2> / <w1> <w2> / <toMove 1|2>
//   -> go
//   <- log Debug: ... | log Error: ... | info ... | bestmove <move>
//
// Notation: "official" (Ka) is string-identical to OUR notation (pawn "e2",
// wall "e3h"). "glendenning" (Ishtar) shifts WALL ranks +1 on the wire (our
// "e3h" -> wire "e4h"); pawn moves are untouched.
//
// The engine's game state lives on the connection (no `newgame` command — the
// site closes and reopens the socket per game, and so do we). The engine never
// auto-applies its own bestmove: every applied move, including the engine's
// own, is sent back via makemove on the next sync.
// ---------------------------------------------------------------------------

const ONLINE_ENGINES = {
  ishtar: {
    label: "Ishtar",
    uri: "wss://quoridor-ai.com/ishtar-v3",
    notation: "glendenning",
    // Verified live: honors `setposition` (forced-win probe answers the mate).
    supportsSetposition: true,
    exactSims: true, // honors an exact visits count from the sims box
    // Per-strength search budget — mirrors the site's presets exactly.
    strengths: {
      intuition: { visits: 2, parallelism: 1, timeoutMs: 60000 },
      short: { visits: 3200, parallelism: 32, timeoutMs: 240000 },
      medium: { visits: 200000, parallelism: 1024, timeoutMs: 900000 },
      long: { visits: 1000000, parallelism: 2048, timeoutMs: 3600000 },
    },
    // Static options the site sends for this engine after the handshake.
    options: { display: "false", alternative_action_threshold: "0.1" },
  },
  titanium: {
    label: "Titanium (local)",
    // Local alpha-beta engine (titaniummachine1/titanium-quoridor) behind
    // webapp/titanium_bridge.js — same wire protocol as the online engines.
    uri: "ws://127.0.0.1:9711",
    notation: "official",
    supportsSetposition: false,
    // visits values route through the sidecar's budget map (depth/movetime —
    // alpha-beta engine; see titanium_bridge.js).
    strengths: {
      intuition: { visits: 2, timeoutMs: 60000 },
      short: { visits: 3200, timeoutMs: 240000 },
      medium: { visits: 200000, timeoutMs: 900000 },
      long: { visits: 1000000, timeoutMs: 3600000 },
    },
    options: {},
  },
  zeroink: {
    label: "Zero-Ink (online)",
    // kkyyaa's engine at quoridor-zero.ink — stateless JSON API behind
    // webapp/zeroink_bridge.js (their public service caps visits at 1000).
    uri: "ws://127.0.0.1:9713",
    notation: "official",
    supportsSetposition: false,
    exactSims: true, // their API clamps to 100..1000 server-side
    strengths: {
      intuition: { visits: 100, timeoutMs: 60000 },
      short: { visits: 400, timeoutMs: 120000 },
      medium: { visits: 1000, timeoutMs: 240000 },
      long: { visits: 1000, timeoutMs: 240000 },
    },
    options: {},
  },
  ka: {
    label: "Ka (local)",
    // The open-source Ka engine (sugiyama2718/Quoridor) with the netlify
    // release model (epoch4100), running LOCALLY: ka/ka_server.py (CPU TF)
    // behind webapp/ka_bridge.js — no dependency on quoridor-ai.com uptime.
    uri: "ws://127.0.0.1:9712",
    notation: "official",
    // Ka is stateless per query; the bridge replays the full history on every
    // `go`, so setposition is unnecessary (and unsupported, as before).
    supportsSetposition: false,
    exactSims: true, // visits == search_nodes, uncapped locally
    // visits == Ka search_nodes, uncapped locally (~350 nodes/s on CPU).
    strengths: {
      intuition: { visits: 1, timeoutMs: 60000 },
      short: { visits: 1000, timeoutMs: 240000 },
      medium: { visits: 5000, timeoutMs: 900000 },
      long: { visits: 20000, timeoutMs: 3600000 },
    },
    options: {},
  },
};

const FILES = "abcdefghi";

// Our notation -> wire notation (walls get rank+1 under glendenning).
function toWire(notation, engNotation) {
  if (engNotation === "glendenning" && notation.length === 3) {
    return notation[0] + (Number(notation[1]) + 1) + notation[2];
  }
  return notation;
}

// Wire notation -> our notation (walls get rank-1 under glendenning).
function fromWire(wire, engNotation) {
  const m = wire.trim().split(/\s+/)[0].toLowerCase();
  if (engNotation === "glendenning" && m.length === 3) {
    return m[0] + (Number(m[1]) - 1) + m[2];
  }
  return m;
}

// Build the engine's `setposition` payload from our /api/state JSON. Wall
// coords are engine-notation (rank+1 for glendenning); pawn positions never
// shift. Format (from the site's bundle):
//   <H walls concat> / <V walls concat> / <p1> <p2> / <w1> <w2> / <toMove 1|2>
function setpositionFromState(state, engNotation) {
  const shift = engNotation === "glendenning" ? 1 : 0;
  const wall = ([sr, sc]) => FILES[sc] + (sr + 1 + shift);
  const pawn = ([r, c]) => FILES[c] + (r + 1);
  const h = state.hwalls.map(wall).join("");
  const v = state.vwalls.map(wall).join("");
  const pos = state.pawns.map(pawn).join(" ");
  const walls = state.wallsLeft.join(" ");
  return `${h} / ${v} / ${pos} / ${walls} / ${state.side + 1}`;
}

class OnlineEngine {
  constructor(key) {
    this.key = key;
    this.cfg = ONLINE_ENGINES[key];
    this.ws = null;
    this.wsOpen = false; // handshake + static options sent
    // Number of plies of the CURRENT server game already reflected in the
    // engine's connection state; -1 = connection carries no game yet.
    this.syncedPlies = -1;
    this.pending = null; // outstanding `go` {resolve, reject, timer}
    this.onStatus = null; // optional (text) => void, UI progress line
  }

  log(...args) {
    console.log(`[${this.key}]`, ...args);
  }

  // Open the socket, send the handshake + static setoptions. Resolves once
  // usable. Retries with backoff (their tunnel occasionally drops connects).
  async connect() {
    const delays = [0, 1000, 3000];
    let lastErr = null;
    for (const d of delays) {
      if (d) await new Promise((r) => setTimeout(r, d));
      try {
        await this.connectOnce();
        return;
      } catch (err) {
        lastErr = err;
        this.log("connect attempt failed:", err.message || err);
      }
    }
    throw new Error(`${this.cfg.label}: cannot connect (${lastErr && lastErr.message})`);
  }

  connectOnce() {
    return new Promise((resolve, reject) => {
      this.teardown(); // never hold two sockets
      const ws = new WebSocket(this.cfg.uri);
      this.ws = ws;
      this.syncedPlies = -1;
      const onOpen = () => {
        if (this.ws !== ws) return;
        ws.send(JSON.stringify({ token: "rbt_token_*", version: "0.0.0" }));
        for (const [k, v] of Object.entries(this.cfg.options)) {
          ws.send(`setoption name ${k} value ${v}`);
        }
        this.wsOpen = true;
        resolve();
      };
      const onErrOrClose = (what) => () => {
        if (this.ws !== ws) return;
        const err = new Error(`${this.cfg.label}: websocket ${what}`);
        this.ws = null;
        this.wsOpen = false;
        this.syncedPlies = -1;
        this.failPending(err);
        reject(err); // no-op if already resolved
      };
      ws.addEventListener("open", onOpen);
      ws.addEventListener("error", onErrOrClose("error"));
      ws.addEventListener("close", onErrOrClose("closed"));
      ws.addEventListener("message", (e) => {
        if (this.ws === ws) this.onMessage(String(e.data));
      });
    });
  }

  send(cmd) {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      throw new Error(`${this.cfg.label}: socket not open`);
    }
    this.log(">>", cmd);
    this.ws.send(cmd);
  }

  onMessage(msg) {
    // Real errors fail the outstanding request. BUT both engines route benign
    // warnings through "log Error" — Ka: "log Error: WARNING:tensorflow...",
    // Ishtar: "log Error: [ts WARN puct::backprop] Sim N reached already-known
    // hash; skipping" — and still answer bestmove afterwards, so anything
    // warning-shaped is noise (observed live; the site only flips a cosmetic
    // status flag on these and keeps playing).
    if (/^log Error/i.test(msg) && !/warn/i.test(msg)) {
      this.log("<<", msg);
      this.failPending(new Error(`${this.cfg.label}: ${msg.slice(0, 200)}`));
      return;
    }
    if (msg.startsWith("log ")) return; // debug noise
    if (msg.startsWith("info ")) {
      if (this.onStatus) {
        const score = / score (-?[\d.]+)/.exec(msg);
        const visits = / visits (\d+)/.exec(msg);
        if (score || visits) {
          this.onStatus(
            `thinking…${score ? " eval " + Number(score[1]).toFixed(3) : ""}` +
              `${visits ? " · " + visits[1] + " visits" : ""}`
          );
        }
      }
      return;
    }
    const bm = /^bestmove (.*)$/.exec(msg);
    if (bm && this.pending) {
      this.log("<<", msg);
      const p = this.pending;
      this.pending = null;
      clearTimeout(p.timer);
      p.resolve(fromWire(bm[1], this.cfg.notation));
    }
  }

  failPending(err) {
    if (!this.pending) return;
    const p = this.pending;
    this.pending = null;
    clearTimeout(p.timer);
    p.reject(err);
  }

  // Ask the engine for a move. `state` = /api/state JSON (side to move is the
  // engine's side); `history`/`historyBase` = our-notation moves recorded from
  // ply `historyBase` (0 = whole game). Returns the bestmove in OUR notation.
  async requestMove(state, history, historyBase, strength, simsOverride) {
    if (this.pending) throw new Error(`${this.cfg.label}: a request is already in flight`);
    let str = this.cfg.strengths[strength] || this.cfg.strengths.short;
    // Exact-budget engines: the sims box overrides the strength preset.
    // Parallelism scales like the site presets (~visits/100); the timeout is
    // a generous per-visit budget so slow engines (local Ka ~350 nodes/s on
    // CPU) never get cut off mid-search.
    if (simsOverride && this.cfg.exactSims) {
      const v = Math.max(1, Math.floor(simsOverride));
      str = {
        visits: v,
        parallelism:
          str.parallelism !== undefined
            ? Math.min(2048, Math.max(1, Math.round(v / 100)))
            : undefined,
        timeoutMs: Math.min(3600000, Math.max(120000, v * 60)),
      };
    }

    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) await this.connect();

    // --- sync the engine's connection-local game to the server game -------
    // Last resort when the full history is unknown: setposition — but Ka
    // silently ignores that command (verified live), so for Ka an unknown
    // history is a hard error rather than a silent desync.
    const syncByPosition = () => {
      if (!this.cfg.supportsSetposition) {
        throw new Error(
          `${this.cfg.label} needs the full game history (it ignores setposition) — start a New Game`
        );
      }
      this.send("setposition " + setpositionFromState(state, this.cfg.notation));
    };
    if (this.syncedPlies < 0) {
      // Fresh connection. Prefer replaying the full history (keeps the wire
      // identical to the site's own flow); fall back to setposition when the
      // page joined mid-game and the early moves are unknown.
      if (historyBase === 0 && history.length === state.ply) {
        if (history.length > 0) {
          this.send("makemove " + history.map((m) => toWire(m, this.cfg.notation)).join(" "));
        }
      } else {
        syncByPosition();
      }
      this.syncedPlies = state.ply;
    } else if (this.syncedPlies < state.ply) {
      // Established connection: append the moves made since last sync (the
      // opponent's replies AND this engine's own previous bestmove).
      const from = this.syncedPlies - historyBase;
      if (from < 0 || historyBase + history.length !== state.ply) {
        // History doesn't cover the gap (shouldn't happen) — hard resync.
        this.log("history gap, resyncing via fresh connection");
        await this.connect();
        syncByPosition();
      } else {
        const delta = history.slice(from);
        if (delta.length > 0) {
          this.send("makemove " + delta.map((m) => toWire(m, this.cfg.notation)).join(" "));
        }
      }
      this.syncedPlies = state.ply;
    } else if (this.syncedPlies > state.ply) {
      // Connection is ahead of the server game (e.g. aborted move) — resync.
      await this.connect();
      if (historyBase === 0 && history.length === state.ply) {
        if (history.length > 0) {
          this.send("makemove " + history.map((m) => toWire(m, this.cfg.notation)).join(" "));
        }
      } else {
        syncByPosition();
      }
      this.syncedPlies = state.ply;
    }

    // --- search ------------------------------------------------------------
    this.send(`setoption name visits value ${str.visits}`);
    if (str.parallelism !== undefined) {
      this.send(`setoption name parallelism value ${str.parallelism}`);
    }
    const move = await new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.failPending(new Error(`${this.cfg.label}: bestmove timeout`));
        // A timed-out connection has an unanswered `go`; drop it so a stray
        // late bestmove can't desync the next request.
        this.teardown();
      }, str.timeoutMs);
      this.pending = { resolve, reject, timer };
      try {
        this.send("go");
      } catch (err) {
        this.failPending(err);
      }
    });
    return move;
  }

  // Close the socket (new game / role change / game over / page unload). The
  // engines are per-connection, so this is also how the site starts new games.
  teardown() {
    const ws = this.ws;
    this.ws = null;
    this.wsOpen = false;
    this.syncedPlies = -1;
    this.failPending(new Error(`${this.cfg.label}: connection closed`));
    if (ws) {
      try {
        ws.close();
      } catch (_) {
        /* already dead */
      }
    }
  }
}

// Singletons — ONE connection per engine, created lazily on first use.
const onlineEngineInstances = new Map();

window.OnlineEngines = {
  isOnline(key) {
    return Object.prototype.hasOwnProperty.call(ONLINE_ENGINES, key);
  },
  label(key) {
    return ONLINE_ENGINES[key] ? ONLINE_ENGINES[key].label : key;
  },
  get(key) {
    if (!onlineEngineInstances.has(key)) onlineEngineInstances.set(key, new OnlineEngine(key));
    return onlineEngineInstances.get(key);
  },
  // Close every open connection (optionally keeping engines in `keep`).
  closeAll(keep) {
    for (const [key, eng] of onlineEngineInstances) {
      if (keep && keep.has(key)) continue;
      eng.teardown();
    }
  },
};

window.addEventListener("beforeunload", () => window.OnlineEngines.closeAll());
