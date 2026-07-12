"use strict";
// the external site LIVE VIEW — read-only mirror of the game the bridge is playing.
//
// Three independent pollers, all against the same 9171 server the bridge
// drives (the bridge mirrors every site move into /api/move and thinks through
// /api/engine_move, so /api/state and /api/progress are ALREADY live):
//   * /api/state          500 ms  -> board, walls, ply, turn line
//   * /api/progress       200 ms  -> the same live analysis the main app shows
//   * /api/bridge_status 1000 ms  -> bridge-only context (clocks, mode, book)

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------------------
// Board painter — same grid convention as app.js: cell (r,c) at grid
// (2r+1, 2c+1); H wall slot (sr,sc) at row 2sr+2 col 2sc+1 span 3; V wall at
// col 2sc+2 row 2sr+1 span 3. Read-only: no click handlers, no legal dots.
// ---------------------------------------------------------------------------
function paintBoard(state) {
  // SEAT-AWARE ORIENTATION. The site shows each player their own seat's view
  // (P2 gets the 180-degree rotation). Our engine frame relates to the site's
  // canonical frame by ours(r,c) = (8 - site_row, site_col), so:
  //   * seat P1 (canonical view): display (8 - r, c)      — flip ROWS
  //   * seat P2 (rotated view):   display (r, 8 - c)      — flip COLUMNS
  // matching whatever the user actually sees on the external site.
  const seat =
    (window._bridgeSeat ?? Number(localStorage.getItem("bridgeSeat") || 1)) === 2 ? 2 : 1;
  const dr = (r) => (seat === 1 ? 8 - r : r);
  const dc = (c) => (seat === 1 ? c : 8 - c);
  const dsr = (sr) => (seat === 1 ? 7 - sr : sr);
  const dsc = (sc) => (seat === 1 ? sc : 7 - sc);
  const board = $("board");
  board.innerHTML = "";
  for (let r = 0; r < 9; r++) {
    for (let c = 0; c < 9; c++) {
      const cell = document.createElement("div");
      cell.className = "cell";
      if (r === 8) cell.classList.add("goal0");
      if (r === 0) cell.classList.add("goal1");
      cell.style.gridRow = String(2 * dr(r) + 1);
      cell.style.gridColumn = String(2 * dc(c) + 1);
      if (state.pawns[0][0] === r && state.pawns[0][1] === c) {
        const p = document.createElement("div");
        p.className = "pawn p0";
        cell.appendChild(p);
      } else if (state.pawns[1][0] === r && state.pawns[1][1] === c) {
        const p = document.createElement("div");
        p.className = "pawn p1";
        cell.appendChild(p);
      }
      board.appendChild(cell);
    }
  }
  for (const [sr, sc] of state.hwalls) {
    const el = document.createElement("div");
    el.className = "wall";
    el.style.gridRow = String(2 * dsr(sr) + 2);
    el.style.gridColumn = `${2 * dsc(sc) + 1} / span 3`;
    board.appendChild(el);
  }
  for (const [sr, sc] of state.vwalls) {
    const el = document.createElement("div");
    el.className = "wall";
    el.style.gridColumn = String(2 * dsc(sc) + 2);
    el.style.gridRow = `${2 * dsr(sr) + 1} / span 3`;
    board.appendChild(el);
  }
}

async function pollState() {
  try {
    const s = await (await fetch("/api/state")).json();
    paintBoard(s);
    $("w0").textContent = s.wallsLeft[0];
    $("w1").textContent = s.wallsLeft[1];
    $("ply").textContent = s.ply;
    $("turn-line").textContent = s.terminal
      ? `game over — ${s.winner === 0 ? "Red" : "Blue"} wins`
      : window._bridgeWaiting
        ? `${s.side === 0 ? "Red" : "Blue"} to move · opponent thinking on the site (mirror syncs on our turn)`
        : `${s.side === 0 ? "Red" : "Blue"} to move`;
  } catch (_) {}
}

async function pollProgress() {
  try {
    const p = await (await fetch("/api/progress")).json();
    if (p.total > 0) {
      $("live-sims").textContent =
        `${p.sims.toLocaleString()} / ${p.total.toLocaleString()} sims` +
        (p.thinking ? "" : " · done");
      const v = Math.max(-1, Math.min(1, p.value));
      $("live-eval").textContent = `eval ${v >= 0 ? "+" : ""}${v.toFixed(3)} (side to move)`;
      $("live-evalbar").style.width = `${((v + 1) / 2) * 100}%`;
      $("live-nps").textContent = p.nps > 0 ? `${Math.round(p.nps).toLocaleString()} sims/s` : "";
      $("live-top").innerHTML = (p.top || [])
        .map(
          (t) =>
            `<tr><td class="mv">${t.notation}</td><td class="pct">${(t.share * 100).toFixed(1)}%</td></tr>` +
            (t.pv && t.pv.includes(" ")
              ? `<tr class="pvline"><td colspan="2">${t.pv}</td></tr>`
              : "")
        )
        .join("");
    }
  } catch (_) {}
}

function fmtClock(sec) {
  if (sec == null || !isFinite(sec)) return "—";
  const s = Math.max(0, Math.round(sec));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

async function pollBridge() {
  try {
    const r = await (await fetch("/api/bridge_status")).json();
    const fresh = r.age_ms != null && r.age_ms < 15000 && r.status;
    $("br-conn").textContent = fresh
      ? "bridge connected"
      : "no bridge running (start external/play_external.js)";
    $("br-conn").style.color = fresh ? "var(--legal)" : "";
    if (!fresh) return;
    const b = r.status;
    $("br-mode").textContent = `mode: ${b.mode || "?"}${b.timed ? " · timed" : " · untimed"}`;
    $("br-game").textContent = b.inGame
      ? `in game · site ply ${b.ply ?? "?"}`
      : "waiting for a game";
    window._bridgeSeat = b.myPlayer;
    try { localStorage.setItem("bridgeSeat", String(b.myPlayer)); } catch (_) {}
    window._bridgeWaiting = !!b.waitingOpponent;
    $("br-colors").textContent =
      b.myPlayer != null ? `we play ${b.myPlayer === 1 ? "Red (P1/first)" : "Blue (P2/second)"}` : "";
    $("br-clock-red").textContent = fmtClock(b.clockP1);
    $("br-clock-blue").textContent = fmtClock(b.clockP2);
    $("br-tc").textContent = b.tc || "";
    $("br-last").textContent = b.lastMove || "—";
    $("br-source").textContent = b.lastSource
      ? `via ${b.lastSource}`
      : "";
    $("br-result").textContent = b.result || "—";
  } catch (_) {}
}

setInterval(pollState, 500);
setInterval(pollProgress, 200);
setInterval(pollBridge, 1000);
pollState();
pollProgress();
pollBridge();
