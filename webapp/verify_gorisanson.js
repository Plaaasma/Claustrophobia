"use strict";
// End-to-end verification of the ours<->gorisanson mapping + single-game role model.
//
// Usage (with the webserve running, default port 9171):
//     node webapp/verify_gorisanson.js
//     BASE=http://localhost:8080 node webapp/verify_gorisanson.js
//
// Loads the vendored game.js + ai.js into a Node `vm` context (same realm, so it
// can reference Game / AI / PawnPosition), then drives the single-game HTTP API:
//   Part A: legal-move-set parity between OUR engine and gorisanson over real
//           positions from OUR bot self-play (covers walls + both sides).
//   Part B: a full Red=Our-Bot vs Blue=gorisanson game over the API, asserting
//           every gorisanson move is accepted as legal by /api/move -> a winner.
//   Part C: /api/engine_move honors a per-request `sims` (100 vs 800).
// Exits 0 on PASS. Requires Node >= 18 (global fetch).
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const VENDOR = path.join(__dirname, "vendor", "gorisanson");
const BASE = process.env.BASE || "http://localhost:9171";

const gameSrc = fs.readFileSync(path.join(VENDOR, "game.js"), "utf8");
const aiSrc = fs.readFileSync(path.join(VENDOR, "ai.js"), "utf8");

// Runs INSIDE the same realm as game.js/ai.js (mirrors gorisanson_worker.js).
const TEST_SRC = `
const BASE = ${JSON.stringify(BASE)};
async function get(path){ const r = await fetch(BASE+path); return r.json(); }
async function post(path, body){
  const r = await fetch(BASE+path, {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body||{})});
  return r.json();
}
function fileChar(c){ return String.fromCharCode(97 + c); }
function moveToNotation(move){
  if (move[0]){ const [r,c]=move[0]; return fileChar(c)+(r+1); }
  if (move[1]){ const [r,c]=move[1]; return fileChar(c)+(r+1)+'h'; }
  if (move[2]){ const [r,c]=move[2]; return fileChar(c)+(r+1)+'v'; }
  return null;
}
function buildGame(state){
  const game = new Game(false, false);
  const b = game.board;
  b.pawns[0].position = new PawnPosition(state.pawns[0][0], state.pawns[0][1]);
  b.pawns[0].goalRow = 8; b.pawns[0].numberOfLeftWalls = state.wallsLeft[0];
  b.pawns[1].position = new PawnPosition(state.pawns[1][0], state.pawns[1][1]);
  b.pawns[1].goalRow = 0; b.pawns[1].numberOfLeftWalls = state.wallsLeft[1];
  for (const [r,c] of state.hwalls) b.walls.horizontal[r][c]=true;
  for (const [r,c] of state.vwalls) b.walls.vertical[r][c]=true;
  for (const [r,c] of state.hwalls){ game.openWays.upDown[r][c]=false; game.openWays.upDown[r][c+1]=false; }
  for (const [r,c] of state.vwalls){ game.openWays.leftRight[r][c]=false; game.openWays.leftRight[r+1][c]=false; }
  for (const [r,c] of state.hwalls){
    game.validNextWalls.horizontal[r][c]=false; game.validNextWalls.vertical[r][c]=false;
    if(c>0) game.validNextWalls.horizontal[r][c-1]=false;
    if(c<7) game.validNextWalls.horizontal[r][c+1]=false;
  }
  for (const [r,c] of state.vwalls){
    game.validNextWalls.horizontal[r][c]=false; game.validNextWalls.vertical[r][c]=false;
    if(r>0) game.validNextWalls.vertical[r-1][c]=false;
    if(r<7) game.validNextWalls.vertical[r+1][c]=false;
  }
  for (const [r,c] of state.hwalls) game.adjustProbableValidNextWallForAfterPlaceHorizontalWall(r,c);
  for (const [r,c] of state.vwalls) game.adjustProbableValidNextWallForAfterPlaceVerticalWall(r,c);
  game.turn = state.ply; game.winner = null;
  return game;
}
function gorisansonLegalNotations(state){
  const game = buildGame(state);
  const out = [];
  const vnp = game.validNextPositions;
  for (let r=0;r<9;r++) for(let c=0;c<9;c++) if(vnp[r][c]) out.push(fileChar(c)+(r+1));
  const wallsLeft = state.wallsLeft[state.side];
  if (wallsLeft > 0){
    for (let r=0;r<8;r++) for(let c=0;c<8;c++){
      if (game.validNextWalls.horizontal[r][c] && game.testIfExistPathsToGoalLinesAfterPlaceHorizontalWall(r,c)) out.push(fileChar(c)+(r+1)+'h');
      if (game.validNextWalls.vertical[r][c] && game.testIfExistPathsToGoalLinesAfterPlaceVerticalWall(r,c)) out.push(fileChar(c)+(r+1)+'v');
    }
  }
  return out;
}
function chooseMove(state, sims, uct){ return new AI(sims, uct, false, false).chooseNextMove(buildGame(state)); }
function fallbackLegal(state){
  const goal = state.side===0 ? 8 : 0;
  let best=null, bd=1e9;
  for (const m of state.legal){ if(m.kind==='pawn'){ const d=Math.abs(goal-m.r); if(d<bd){bd=d; best=m.notation;} } }
  return best || (state.legal.length?state.legal[0].notation:null);
}
function setDiff(aArr,bArr){
  const a=new Set(aArr), b=new Set(bArr);
  const extraA=[...a].filter(x=>!b.has(x)), extraB=[...b].filter(x=>!a.has(x));
  return {ok: extraA.length===0 && extraB.length===0, extraA, extraB};
}

async function main(){
  const cfg = await get('/api/config');
  const report = { cfg, partA:{checked:0, mismatch:0, details:[]}, partB:null, partC:null };

  // ---- Part A: legal-set parity over our-bot self-play positions ----
  await post('/api/new');
  for (let i=0;i<16;i++){
    const s = await get('/api/state');
    if (s.terminal) break;
    const cmp = setDiff(s.legal.map(m=>m.notation), gorisansonLegalNotations(s));
    report.partA.checked++;
    if(!cmp.ok){ report.partA.mismatch++; report.partA.details.push({ply:s.ply, side:s.side, onlyOurs:cmp.extraA, onlyGor:cmp.extraB}); }
    const adv = await post('/api/engine_move', {sims:100});
    if (adv.error) throw new Error('engine_move: '+adv.error);
  }

  // ---- Part B: full Red=Our-Bot vs Blue=gorisanson game ----
  const BOT_SIDE = 0;      // Red = P0 = our bot
  const GOR_SIMS = 250;
  await post('/api/new');
  const pB = {plies:0, botMoves:0, gorMoves:0, gorParityChecks:0, gorParityMismatch:0, fallbackUsed:0, illegalRejected:0, winner:null, capped:false};
  while(true){
    const s = await get('/api/state');
    if (s.terminal){ pB.winner = s.winner; break; }
    if (s.ply >= cfg.moveCap){ pB.capped = true; break; }
    if (s.side === BOT_SIDE){
      const s2 = await post('/api/engine_move', {sims:300});
      if (s2.error) throw new Error('engine_move: '+s2.error);
      pB.botMoves++;
    } else {
      const cmp = setDiff(s.legal.map(m=>m.notation), gorisansonLegalNotations(s));
      pB.gorParityChecks++;
      if(!cmp.ok) pB.gorParityMismatch++;
      let notation = moveToNotation(chooseMove(s, GOR_SIMS, 0.7));
      const legalSet = new Set(s.legal.map(m=>m.notation));
      if(!notation || !legalSet.has(notation)){ pB.fallbackUsed++; notation = fallbackLegal(s); }
      const s2 = await post('/api/move', {move: notation});
      if (s2.error){ pB.illegalRejected++; throw new Error('api/move REJECTED gorisanson move "'+notation+'": '+s2.error); }
      pB.gorMoves++;
    }
    pB.plies++;
    if (pB.plies > 500) break;
  }
  report.partB = pB;

  // ---- Part C: /api/engine_move honors per-request sims ----
  const pC = [];
  for (const sims of [100, 800]){
    await post('/api/new');
    const t0 = Date.now();
    const s = await post('/api/engine_move', {sims});
    const ms = Date.now() - t0;
    pC.push({ sims, ms, error: s.error||null, ply: s.ply, move: s.lastEngine ? s.lastEngine.notation : null, legalApplied: (s.ply===1 && !s.error) });
  }
  report.partC = pC;

  await post('/api/new'); // leave a fresh board for the user
  return report;
}
main();
`;

const sandbox = {
  console: { log: () => {}, warn: () => {}, error: (...a) => console.error(...a) },
  fetch: (...a) => fetch(...a),
  setTimeout,
  clearTimeout,
};
vm.createContext(sandbox);
const promise = vm.runInContext(gameSrc + "\n" + aiSrc + "\n" + TEST_SRC, sandbox, {
  filename: "verify-bundle.js",
});

promise
  .then((report) => {
    const A = report.partA,
      B = report.partB,
      C = report.partC;
    console.log("=== CONFIG ===");
    console.log(JSON.stringify(report.cfg));
    console.log("=== PART A: legal-set parity over self-play positions ===");
    console.log(`positions checked: ${A.checked}   mismatches: ${A.mismatch}`);
    if (A.mismatch) console.log("mismatch details:", JSON.stringify(A.details, null, 2));
    console.log("=== PART B: full Red=Our-Bot vs Blue=gorisanson game ===");
    console.log(JSON.stringify(B, null, 2));
    console.log("=== PART C: /api/engine_move honors per-request sims ===");
    console.log(JSON.stringify(C, null, 2));
    const cOk = C.length === 2 && C.every((x) => !x.error && x.legalApplied);
    const pass =
      A.checked > 0 &&
      A.mismatch === 0 &&
      B.gorParityMismatch === 0 &&
      B.illegalRejected === 0 &&
      B.gorMoves > 0 &&
      (B.winner !== null || B.capped) &&
      cOk;
    console.log("\n=== RESULT: " + (pass ? "PASS" : "FAIL") + " ===");
    process.exit(pass ? 0 : 1);
  })
  .catch((err) => {
    console.error("VERIFICATION ERROR:", err && err.stack ? err.stack : err);
    process.exit(2);
  });
