"use strict";

// ---------------------------------------------------------------------------
// Quoridor web app — ONE game, TWO configurable side controllers.
//   Red  = engine P0 (top,    starts rank 1 -> goal rank 9)
//   Blue = engine P1 (bottom, starts rank 9 -> goal rank 1)
// Each color's controller is one of: Human | Our Bot | gorisanson AI |
// Ishtar (online) | Ka (LOCAL: ka_bridge.js -> ka/ka_server.py, the netlify model).
// The turn loop looks up the side-to-move's controller and drives it:
//   Human      -> enable board input (click a highlighted square / groove)
//   Our Bot    -> POST /api/engine_move {sims, device}   (device: "gpu"|"cpu")
//   gorisanson -> run the vendored worker {sims} -> map move -> POST /api/move
//   ishtar     -> websocket to quoridor-ai.com (online_engine.js, ISHTAR.md)
//   ka         -> LOCAL bridge ws://127.0.0.1:9712 (ka_bridge.js; engine runs on this box)
//                 -> translate bestmove -> POST /api/move
// The Rust backend stays authoritative for legality + winner.
//
// Board is a 17x17 CSS grid: cell (r,c) at grid line (2r+1, 2c+1); wall grooves
// sit on the gap tracks between cells (hblock = south edges, vblock = east edges).
// ---------------------------------------------------------------------------

const boardEl = document.getElementById("board");
const bannerEl = document.getElementById("banner");

let cfg = { moveCap: 400, sims: 400 };
let running = false; // auto-advance for Bot/gorisanson turns
let autoTimer = null;
let inFlight = false; // guards one auto move at a time
let busy = false; // guards a human move in flight
let lastState = null; // most recent rendered state
let lastMoveText = "";
// Bumped on New Game and on either role-dropdown change. A gorisanson worker
// or online-engine reply computed under an older generation is stale — its
// move belongs to a game/controller assignment that no longer exists — and
// must be DROPPED (never POSTed to /api/move).
let gorGen = 0;
// Our-notation move history of the CURRENT server game, needed to relay the
// game to the online engines (they take a move list, not a position). Every
// successful move application appends here. `historyBase` is the server ply
// the recording started at — 0 after New Game; >0 if this page joined a game
// already in progress (online engines then sync via setposition instead).
let moveHistory = [];
let historyBase = 0;
function recordMove(notation) {
  moveHistory.push(notation);
  saveHistory();
}
// Persist the history per-tab so a mid-game page reload keeps the full game
// (Ka can ONLY be synced by full history — it ignores setposition; ISHTAR.md).
function saveHistory() {
  try {
    sessionStorage.setItem(
      "quoridorHistory",
      JSON.stringify({ base: historyBase, moves: moveHistory })
    );
  } catch (_) { /* storage full/disabled — online engines just lose reload resync */ }
}
// Adopt the stored history iff it exactly covers the server game's plies.
function restoreHistory(ply) {
  try {
    const d = JSON.parse(sessionStorage.getItem("quoridorHistory"));
    if (d && d.base === 0 && Array.isArray(d.moves) && d.moves.length === ply) {
      moveHistory = d.moves;
      historyBase = 0;
      return true;
    }
  } catch (_) { /* corrupt/absent — fall through */ }
  return false;
}

// ---- controllers ----------------------------------------------------------

function redCtrl() { return document.getElementById("red-ctrl").value; }
function blueCtrl() { return document.getElementById("blue-ctrl").value; }
function controllerOf(side) { return side === 0 ? redCtrl() : blueCtrl(); }
function colorName(side) { return side === 0 ? "Red" : "Blue"; }
function ctrlLabel(c) {
  if (c === "human") return "Human";
  if (c === "bot") return "Our Bot";
  if (c === "gorisanson") return "gorisanson";
  return window.OnlineEngines && OnlineEngines.isOnline(c) ? OnlineEngines.label(c) + " (online)" : c;
}
function onlineStrength() { return document.getElementById("online-strength").value; }
function botSims() { return Math.max(1, Number(document.getElementById("bot-sims").value) || cfg.sims); }
function botBudgetMode() { return document.getElementById("bot-budget-mode").value; }
// Request-body budget for our bot: sims (default) or movetime (seconds in the
// UI -> ms on the wire; sims cap stays as the server-side runaway backstop).
function botBudget() {
  if (botBudgetMode() === "movetime") {
    return { movetime: Math.round(Math.max(0.1, Number(document.getElementById("bot-sims").value) || 5) * 1000) };
  }
  return { sims: botSims() };
}
// Empty box = null = "use the Opponent-lvl preset" (thinking modes work);
// any typed value is an exact-budget override for exactSims engines.
function engineSims() {
  const raw = document.getElementById("engine-sims").value.trim();
  if (raw === "") return null;
  return Math.min(1000000, Math.max(1, Number(raw) || 3000));
}
function botDevice() { return document.getElementById("bot-device").value; }
function speedMs() { return Number(document.getElementById("speed").value) || 0; }

// ---- gorisanson web worker ------------------------------------------------

let gorWorker = null;
function ensureWorker() {
  if (!gorWorker) gorWorker = new Worker("/gorisanson_worker.js");
  return gorWorker;
}
function askGorisanson(state, sims, uct) {
  return new Promise((resolve, reject) => {
    const w = ensureWorker();
    // NOTE: one ask in flight at a time (autoMove's inFlight guard). If
    // concurrent asks are ever added, tag messages with a request id — every
    // pending "message" listener currently fires on the first reply.
    const cleanup = () => {
      w.removeEventListener("message", onMsg);
      w.removeEventListener("error", onErr);
    };
    const onMsg = (e) => {
      cleanup();
      const d = e.data;
      if (d && d.ok) resolve(d);
      else reject(new Error((d && d.error) || "gorisanson worker error"));
    };
    // Without this, a worker load/runtime error (e.g. importScripts 404) never
    // settles the promise and the driver hangs with inFlight stuck true.
    const onErr = (e) => {
      cleanup();
      reject(new Error("gorisanson worker failed: " + ((e && e.message) || "error")));
    };
    w.addEventListener("message", onMsg);
    w.addEventListener("error", onErr);
    w.postMessage({ state, sims, uct });
  });
}

// ---- HTTP -----------------------------------------------------------------

async function getJSON(url) {
  const r = await fetch(url);
  return r.json();
}
async function postJSON(url, body) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return r.json();
}

// ---- Rendering ------------------------------------------------------------

function render(state) {
  if (!state || state.error) {
    if (state && state.error) console.warn("server error:", state.error);
    return;
  }
  lastState = state;
  boardEl.innerHTML = "";

  // The move-cap draw disables input like a terminal position (the server also
  // 409s past the cap; this just keeps the board from offering dead clicks).
  const capped = state.ply >= cfg.moveCap && !state.terminal;
  const humanTurn =
    !state.terminal && !capped && controllerOf(state.side) === "human" && !busy;

  const legalPawn = new Map(); // "r,c" -> notation
  const legalWalls = [];
  for (const m of state.legal) {
    if (m.kind === "pawn") legalPawn.set(m.r + "," + m.c, m.notation);
    else legalWalls.push(m);
  }

  for (let r = 0; r < 9; r++) {
    for (let c = 0; c < 9; c++) {
      const cell = document.createElement("div");
      cell.className = "cell";
      if (r === 8) cell.classList.add("goal0"); // Red goal
      if (r === 0) cell.classList.add("goal1"); // Blue goal
      cell.style.gridRow = String(2 * r + 1);
      cell.style.gridColumn = String(2 * c + 1);

      if (state.pawns[0][0] === r && state.pawns[0][1] === c) {
        const p = document.createElement("div");
        p.className = "pawn p0";
        cell.appendChild(p);
      } else if (state.pawns[1][0] === r && state.pawns[1][1] === c) {
        const p = document.createElement("div");
        p.className = "pawn p1";
        cell.appendChild(p);
      }

      const key = r + "," + c;
      if (humanTurn && legalPawn.has(key)) {
        cell.classList.add("legal");
        const notation = legalPawn.get(key);
        cell.addEventListener("click", () => humanMove(notation));
      }
      boardEl.appendChild(cell);
    }
  }

  for (const [sr, sc] of state.hwalls) addWall(sr, sc, true);
  for (const [sr, sc] of state.vwalls) addWall(sr, sc, false);

  if (humanTurn) for (const w of legalWalls) addSlot(w.sr, w.sc, w.horiz, w.notation);

  updatePanel(state);
}

function addWall(sr, sc, horiz) {
  const el = document.createElement("div");
  el.className = "wall";
  if (horiz) {
    el.style.gridRow = String(2 * sr + 2);
    el.style.gridColumn = `${2 * sc + 1} / span 3`;
  } else {
    el.style.gridColumn = String(2 * sc + 2);
    el.style.gridRow = `${2 * sr + 1} / span 3`;
  }
  boardEl.appendChild(el);
}

function addSlot(sr, sc, horiz, notation) {
  const el = document.createElement("div");
  el.className = "slot";
  if (horiz) {
    el.style.gridRow = String(2 * sr + 2);
    el.style.gridColumn = `${2 * sc + 1} / span 3`;
  } else {
    el.style.gridColumn = String(2 * sc + 2);
    el.style.gridRow = `${2 * sr + 1} / span 3`;
  }
  el.title = "wall " + notation;
  el.addEventListener("click", () => humanMove(notation));
  boardEl.appendChild(el);
}

function updatePanel(state) {
  document.getElementById("w0").textContent = state.wallsLeft[0];
  document.getElementById("w1").textContent = state.wallsLeft[1];
  document.getElementById("ply").textContent = state.ply;
  document.getElementById("last-move").textContent = lastMoveText;

  const capped = state.ply >= cfg.moveCap && !state.terminal;
  const turnEl = document.getElementById("turn-line");
  if (state.terminal) {
    turnEl.textContent = "Game over";
  } else if (capped) {
    turnEl.textContent = "Move cap reached (draw)";
  } else {
    const c = controllerOf(state.side);
    turnEl.textContent = `${colorName(state.side)} (P${state.side}) to move — ${ctrlLabel(c)}`;
  }

  if (state.winner !== null && state.winner !== undefined) {
    const c = controllerOf(state.winner);
    bannerEl.textContent = `${colorName(state.winner)} wins!  (${ctrlLabel(c)})`;
    bannerEl.classList.remove("hidden");
  } else if (capped) {
    bannerEl.textContent = "Draw (move cap)";
    bannerEl.classList.remove("hidden");
  } else {
    bannerEl.classList.add("hidden");
  }

  const e = state.lastEngine;
  const moveEl = document.getElementById("engine-move");
  const valEl = document.getElementById("engine-value");
  const topEl = document.getElementById("engine-top");
  if (e) {
    moveEl.textContent = e.notation;
    const v = e.value >= 0 ? "+" + e.value.toFixed(3) : e.value.toFixed(3);
    valEl.textContent = "root value " + v + "  (from mover's view)";
    topEl.innerHTML = "";
    for (const t of e.top) {
      const tr = document.createElement("tr");
      const pct = (t.share * 100).toFixed(0);
      tr.innerHTML =
        `<td class="mv">${t.notation}</td>` +
        `<td class="bar-cell"><div class="bar" style="width:${Math.max(2, t.share * 100)}%"></div></td>` +
        `<td class="pct">${pct}% · ${t.visits}</td>`;
      topEl.appendChild(tr);
    }
  } else {
    moveEl.textContent = "—";
    valEl.textContent = "";
    topEl.innerHTML = "";
  }
}

// Safety net: pick a legal move if a proposed one is somehow illegal.
function fallbackLegal(state) {
  const goal = state.side === 0 ? 8 : 0;
  let best = null,
    bd = 1e9;
  for (const m of state.legal) {
    if (m.kind === "pawn") {
      const d = Math.abs(goal - m.r);
      if (d < bd) {
        bd = d;
        best = m.notation;
      }
    }
  }
  return best || (state.legal.length ? state.legal[0].notation : null);
}

// ---- Driver ---------------------------------------------------------------

function clearTimer() {
  if (autoTimer) {
    clearTimeout(autoTimer);
    autoTimer = null;
  }
}

function setRunning(b) {
  running = b;
  if (!b) clearTimer();
  document.getElementById("btn-start").disabled = b;
  document.getElementById("btn-pause").disabled = !b;
}

// Decide what to do given the current state: park on human/terminal, or (when
// running) schedule the next auto move.
function driveFrom(s) {
  clearTimer();
  if (!s || s.error) return;
  if (s.terminal || s.ply >= cfg.moveCap) {
    setRunning(false);
    OnlineEngines.closeAll(); // game over — release the remote engines
    return;
  }
  if (controllerOf(s.side) === "human") return; // wait for a click
  if (running) autoTimer = setTimeout(autoMove, speedMs());
}

// Surface a failure in the status line (overwritten by the next good render).
function showError(msg) {
  document.getElementById("turn-line").textContent = "Error: " + msg;
}

// ---------------------------------------------------------------------------
// LIVE ANALYSIS PANEL — chess.com-style thinking view. While our bot searches,
// poll GET /api/progress (never blocked by the game lock) and render the live
// sim count, nps, evaluation bar and top-3 candidate moves.
// ---------------------------------------------------------------------------
function startLivePanel() {
  const panel = document.getElementById("live-panel");
  const simsEl = document.getElementById("live-sims");
  const evalEl = document.getElementById("live-eval");
  const barEl = document.getElementById("live-evalbar");
  const topEl = document.getElementById("live-top");
  const npsEl = document.getElementById("live-nps");
  panel.style.display = "";
  let stopped = false;
  const tick = async () => {
    if (stopped) return;
    try {
      const r = await fetch("/api/progress");
      const p = await r.json();
      if (stopped) return;
      simsEl.textContent = `${p.sims.toLocaleString()} / ${p.total.toLocaleString()} sims`;
      const v = Math.max(-1, Math.min(1, p.value));
      evalEl.textContent = `eval ${v >= 0 ? "+" : ""}${v.toFixed(3)} (side to move)`;
      barEl.style.width = `${((v + 1) / 2) * 100}%`;
      npsEl.textContent = p.nps > 0 ? `${Math.round(p.nps).toLocaleString()} sims/s` : "";
      topEl.innerHTML = (p.top || [])
        .map(
          (t) =>
            `<tr><td class="mv">${t.notation}</td><td class="pct">${(t.share * 100).toFixed(1)}%</td></tr>` +
            (t.pv && t.pv.includes(" ")
              ? `<tr class="pvline"><td colspan="2">${t.pv}</td></tr>`
              : "")
        )
        .join("");
    } catch (_) {
      /* server busy applying the move; next tick catches up */
    }
  };
  const iv = setInterval(tick, 150);
  tick();
  return () => {
    // Freeze the final analysis in place — the panel persists between moves
    // (a fresh think overwrites it live).
    stopped = true;
    clearInterval(iv);
  };
}

// Non-error status (e.g. "Ishtar thinking…"); overwritten by the next render.
function showStatus(msg) {
  document.getElementById("turn-line").textContent = msg;
}

// Perform exactly one Bot/gorisanson ply, then re-drive. Any thrown error
// (network, worker) STOPS auto-play — no zero-backoff retry hammering.
async function autoMove() {
  if (inFlight) return;
  inFlight = true;
  try {
    const s = await getJSON("/api/state");
    if (s.terminal || s.ply >= cfg.moveCap) {
      render(s);
      setRunning(false);
      return;
    }
    const ctrl = controllerOf(s.side);
    let ns = s;
    if (ctrl === "bot") {
      const stopLive = startLivePanel();
      try {
        ns = await postJSON("/api/engine_move", { ...botBudget(), device: botDevice() });
      } finally {
        stopLive();
      }
      if (!ns.error && ns.lastEngine) {
        lastMoveText = `Our Bot (${colorName(s.side)}): ${ns.lastEngine.notation}`;
        recordMove(ns.lastEngine.notation);
      }
    } else if (ctrl === "gorisanson" || OnlineEngines.isOnline(ctrl)) {
      ns = ctrl === "gorisanson" ? await gorisansonReply(s) : await onlineReply(s, ctrl);
      if (ns === null) {
        // Stale generation (New Game / role change while the worker thought).
        // Re-drive from the CURRENT server state so the new game isn't stalled
        // by this abandoned turn.
        const fresh = await getJSON("/api/state");
        render(fresh);
        driveFrom(fresh);
        return;
      }
    } else {
      render(s);
      return; // human turn; nothing to auto-do
    }
    const shown = ns && !ns.error ? ns : s;
    render(shown);
    driveFrom(shown);
  } catch (err) {
    console.error(err);
    setRunning(false);
    showError("auto-play stopped: " + ((err && err.message) || err));
  } finally {
    inFlight = false;
  }
}

// Returns the new state, the old state on a server-rejected move, or null if the
// reply is stale (generation changed while the worker was thinking) — stale
// moves are dropped, never POSTed. Worker errors propagate to autoMove's catch.
async function gorisansonReply(s) {
  const gen = gorGen;
  const res = await askGorisanson(s, engineSims() ?? 3000, 0.7);
  if (gen !== gorGen) return null; // computed for a dead game/role — drop it
  let notation = res.notation;
  const legalSet = new Set(s.legal.map((m) => m.notation));
  if (!notation || !legalSet.has(notation)) notation = fallbackLegal(s);
  const ns = await postJSON("/api/move", { move: notation });
  if (!ns.error) {
    lastMoveText = `gorisanson (${colorName(s.side)}): ${notation}`;
    recordMove(notation);
  }
  return ns.error ? s : ns;
}

// One Ishtar (quoridor-ai.com) or Ka (local bridge) ply. Returns the new state,
// or null if the reply is stale (generation changed while the engine thought).
// Unlike gorisanson there is NO silent legal-move fallback: an illegal proposal
// means a protocol/mapping bug and must be surfaced, not papered over. Errors
// propagate to autoMove's catch (auto-play stops, status line shows why).
async function onlineReply(s, ctrl) {
  const gen = gorGen;
  const eng = OnlineEngines.get(ctrl);
  const label = OnlineEngines.label(ctrl);
  const strength = onlineStrength();
  showStatus(`${colorName(s.side)} (P${s.side}) to move — ${label} thinking… (${strength})`);
  eng.onStatus = (t) => { if (gen === gorGen) showStatus(`${label} ${t}`); };
  let notation;
  try {
    notation = await eng.requestMove(s, moveHistory, historyBase, strength, engineSims());
  } catch (err) {
    if (gen !== gorGen) return null; // request died with an abandoned game
    throw err;
  } finally {
    eng.onStatus = null;
  }
  if (gen !== gorGen) return null; // computed for a dead game/role — drop it
  if (!s.legal.some((m) => m.notation === notation)) {
    throw new Error(`${label} proposed "${notation}" — illegal here (mapping bug?)`);
  }
  const ns = await postJSON("/api/move", { move: notation });
  if (ns.error) throw new Error(`server rejected ${label}'s "${notation}": ${ns.error}`);
  lastMoveText = `${label} (${colorName(s.side)}): ${notation}`;
  recordMove(notation);
  return ns;
}

async function humanMove(notation) {
  if (busy || !lastState) return;
  const mover = lastState.side;
  busy = true;
  let ns;
  try {
    ns = await postJSON("/api/move", { move: notation });
  } catch (err) {
    console.error(err);
    showError("move failed: " + ((err && err.message) || err));
    return;
  } finally {
    busy = false; // never wedge the board on a failed request
  }
  if (ns.error) {
    console.warn(ns.error);
    return;
  }
  lastMoveText = `You (${colorName(mover)}): ${notation}`;
  recordMove(notation);
  render(ns);
  driveFrom(ns); // let the opponent auto-reply if running
}

// ---- Buttons --------------------------------------------------------------

async function newGame() {
  gorGen++; // invalidate any in-flight gorisanson/online computation
  setRunning(false);
  busy = false;
  lastMoveText = "";
  // Online engines keep their game state per-connection: a new game means a
  // fresh connection (this is also how the site itself starts new games).
  OnlineEngines.closeAll();
  const s = await postJSON("/api/new", {});
  moveHistory = [];
  historyBase = 0;
  saveHistory();
  render(s);
  // Auto-start driving: Bot/gorisanson turns advance; a human turn just waits.
  if (await bridgeActive()) {
    showStatus("barricade bridge is playing a live game — this page is read-only until it finishes (watch it at /barricade)");
    return;
  }
  setRunning(true);
  driveFrom(s);
}

// While the barricade bridge is actively playing (fresh /api/bridge_status),
// this page must NOT drive the shared single-game server — doing so once
// desynced a live barricade.gg game into illegal-move territory. Read-only
// viewing stays fine; use the /barricade page to watch the bridge.
let _bridgeActiveUntil = 0;
async function bridgeActive() {
  const now = Date.now();
  if (now < _bridgeActiveUntil) return true;
  try {
    const r = await (await fetch("/api/bridge_status")).json();
    if (r.age_ms != null && r.age_ms < 15000 && r.status && r.status.inGame) {
      _bridgeActiveUntil = now + 5000;
      return true;
    }
  } catch (_) {}
  return false;
}

async function startAuto() {
  if (await bridgeActive()) {
    showStatus("barricade bridge is playing a live game — this page is read-only until it finishes (watch it at /barricade)");
    return;
  }
  setRunning(true);
  driveFrom(lastState);
}
function pauseAuto() {
  setRunning(false);
}
function stepOnce() {
  if (inFlight || !lastState) return;
  if (controllerOf(lastState.side) === "human") return; // humans click
  autoMove(); // one ply; driveFrom won't reschedule while paused
}

// ---- init -----------------------------------------------------------------

async function init() {
  cfg = await getJSON("/api/config");
  document.getElementById("bot-sims").value = cfg.sims;
  document.getElementById("bot-budget-mode").addEventListener("change", () => {
    const inp = document.getElementById("bot-sims");
    const lbl = document.getElementById("bot-sims-label");
    if (botBudgetMode() === "movetime") {
      lbl.textContent = "Seconds/move";
      inp.setAttribute("list", "movetime-presets");
      inp.min = "0.1"; inp.max = "3600"; inp.step = "0.5";
      inp.value = "5";
    } else {
      lbl.textContent = "Bot sims";
      inp.setAttribute("list", "sim-presets");
      inp.min = "1"; inp.max = "100000"; inp.step = "50";
      inp.value = String(cfg.sims);
    }
  });

  // Device toggle: default to the server default; disable GPU if no CUDA.
  const devSel = document.getElementById("bot-device");
  if (cfg.cudaAvailable) {
    devSel.value = cfg.defaultDevice === "cpu" ? "cpu" : "gpu";
  } else {
    // Hide/disable the GPU option; CPU only.
    const gpuOpt = devSel.querySelector('option[value="gpu"]');
    if (gpuOpt) gpuOpt.disabled = true;
    devSel.value = "cpu";
  }
  const updateHeader = () => {
    document.getElementById("engine-cfg").textContent =
      `net: champion · default ${cfg.sims} sims · Our Bot device: ${botDevice().toUpperCase()}` +
      (cfg.cudaAvailable ? "" : " (no CUDA — CPU only)");
  };
  updateHeader();
  devSel.addEventListener("change", updateHeader);

  document.getElementById("btn-new").addEventListener("click", newGame);
  document.getElementById("btn-start").addEventListener("click", startAuto);
  document.getElementById("btn-pause").addEventListener("click", pauseAuto);
  document.getElementById("btn-step").addEventListener("click", stepOnce);

  const speed = document.getElementById("speed");
  speed.addEventListener("input", () => {
    document.getElementById("speed-val").textContent = speed.value + " ms";
  });

  // If a controller changes mid-game, re-drive (e.g. switch a side to Bot).
  for (const id of ["red-ctrl", "blue-ctrl"]) {
    document.getElementById(id).addEventListener("change", () => {
      gorGen++; // a thinking worker's move may now belong to the wrong controller
      // Drop connections to online engines that are no longer selected. (Ones
      // still selected keep their socket; ones re-selected later reconnect and
      // resync from the recorded history.)
      OnlineEngines.closeAll(new Set([redCtrl(), blueCtrl()]));
      if (lastState) {
        render(lastState);
        driveFrom(lastState);
      }
    });
  }

  const s = await getJSON("/api/state");
  // Reload mid-game: restore the recorded history if it still matches the
  // server game. Otherwise earlier moves are unknown — online engines then
  // sync via setposition (Ishtar) or refuse until New Game (Ka).
  if (!restoreHistory(s.ply || 0)) {
    moveHistory = [];
    historyBase = s.ply || 0;
  }
  render(s);
}

init();
