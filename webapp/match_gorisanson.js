"use strict";
// Diagnostic match runner: OUR bot vs gorisanson over the webapp API, full
// per-ply records for post-game analysis (value trajectory, walls, distances).
//
//   GAMES=4 OUR_SIMS=1600 GOR_SIMS=10000 node webapp/match_gorisanson.js
//
// Writes runs/gorimatch/game<N>.json + a summary line per game. Requires the
// webserve on 9171 (GPU) and Node >= 18.
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const VENDOR = path.join(__dirname, "vendor", "gorisanson");
const BASE = process.env.BASE || "http://localhost:9171";
const GAMES = parseInt(process.env.GAMES || "4", 10);
const OUR_SIMS = parseInt(process.env.OUR_SIMS || "1600", 10);
const GOR_SIMS = parseInt(process.env.GOR_SIMS || "10000", 10);
const OUT_DIR = path.join(__dirname, "..", "runs", "gorimatch");

const gameSrc = fs.readFileSync(path.join(VENDOR, "game.js"), "utf8");
const aiSrc = fs.readFileSync(path.join(VENDOR, "ai.js"), "utf8");

const MAIN_SRC = `
const BASE = ${JSON.stringify(BASE)};
async function get(p){ const r = await fetch(BASE+p); return r.json(); }
async function post(p, body){
  const r = await fetch(BASE+p, {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body||{})});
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
function chooseMove(state, sims, uct){ return new AI(sims, uct, false, false).chooseNextMove(buildGame(state)); }
function fallbackLegal(state){
  const goal = state.side===0 ? 8 : 0;
  let best=null, bd=1e9;
  for (const m of state.legal){ if(m.kind==='pawn'){ const d=Math.abs(goal-m.r); if(d<bd){bd=d; best=m.notation;} } }
  return best || (state.legal.length?state.legal[0].notation:null);
}
// Shortest-path distance to goal row in pawn steps (walls respected, opponent
// ignored) — mirrors the engine's goal_distance for trajectory analysis.
function dist(state, p){
  const hw=new Set(state.hwalls.map(([r,c])=>r+","+c)), vw=new Set(state.vwalls.map(([r,c])=>r+","+c));
  const blockedS=(r,c)=> hw.has(r+","+c) || (c>0 && hw.has(r+","+(c-1)));
  const blockedE=(r,c)=> vw.has(r+","+c) || (r>0 && vw.has((r-1)+","+c));
  const goal = p===0 ? 8 : 0;
  const [sr,sc]=state.pawns[p];
  const seen=Array.from({length:9},()=>Array(9).fill(false));
  let q=[[sr,sc]]; seen[sr][sc]=true; let d=0;
  while(q.length){
    const nq=[];
    for(const [r,c] of q){
      if(r===goal) return d;
      if(r<8 && !blockedS(r,c) && !seen[r+1][c]){seen[r+1][c]=true; nq.push([r+1,c]);}
      if(r>0 && !blockedS(r-1,c) && !seen[r-1][c]){seen[r-1][c]=true; nq.push([r-1,c]);}
      if(c<8 && !blockedE(r,c) && !seen[r][c+1]){seen[r][c+1]=true; nq.push([r,c+1]);}
      if(c>0 && !blockedE(r,c-1) && !seen[r][c-1]){seen[r][c-1]=true; nq.push([r,c-1]);}
    }
    q=nq; d++;
  }
  return -1;
}
async function main(){
  for (let g = 0; g < ${GAMES}; g++) {
    const ourSide = g % 2; // alternate colors
    await post('/api/new', {});
    const plies = [];
    let result = 'cap';
    for (let guard = 0; guard < 400; guard++) {
      const s = await get('/api/state');
      if (s.terminal) { result = 'winner ' + s.winner; break; }
      const rec = { ply: s.ply, side: s.side, wallsLeft: [...s.wallsLeft],
                    pawns: [s.pawns[0].slice(), s.pawns[1].slice()],
                    d0: dist(s,0), d1: dist(s,1) };
      if (s.side === ourSide) {
        const r = await post('/api/engine_move', { sims: ${OUR_SIMS}, device: 'gpu' });
        if (r.error) { result = 'error:' + r.error; break; }
        rec.actor = 'ours'; rec.move = r.lastEngine ? r.lastEngine.notation : null;
        rec.ourValue = r.lastEngine ? r.lastEngine.value : null;
      } else {
        let notation = moveToNotation(chooseMove(s, ${GOR_SIMS}, 0.7));
        const legalSet = new Set(s.legal.map(m=>m.notation));
        let fb = false;
        if (!notation || !legalSet.has(notation)) { notation = fallbackLegal(s); fb = true; }
        const r = await post('/api/move', { move: notation });
        if (r.error) { result = 'moveerr:' + r.error; break; }
        rec.actor = 'gorisanson'; rec.move = notation; rec.fallback = fb;
      }
      plies.push(rec);
    }
    const fin = await get('/api/state');
    const record = { game: g, ourSide, ourSims: ${OUR_SIMS}, gorSims: ${GOR_SIMS},
                     result, winner: fin.winner, terminal: fin.terminal,
                     finalPly: fin.ply, plies };
    writeGame(g, record);
    const ourWin = fin.terminal && fin.winner === ourSide;
    console.log('game ' + g + ': ourSide=' + (ourSide===0?'Red(P0)':'Blue(P1)')
      + ' -> ' + (fin.terminal ? (ourWin ? 'OUR WIN' : 'GORISANSON WIN') : result)
      + ' in ' + fin.ply + ' plies');
  }
  console.log('MATCH DONE');
}
main().catch(e => { console.error('FATAL', e); process.exit(1); });
`;

fs.mkdirSync(OUT_DIR, { recursive: true });
const ctx = vm.createContext({
  console, fetch, setTimeout,
  writeGame: (g, rec) =>
    fs.writeFileSync(path.join(OUT_DIR, `game${g}.json`), JSON.stringify(rec)),
});
vm.runInContext(gameSrc, ctx, { filename: "game.js" });
vm.runInContext(aiSrc, ctx, { filename: "ai.js" });
vm.runInContext(MAIN_SRC, ctx, { filename: "match.js" });
