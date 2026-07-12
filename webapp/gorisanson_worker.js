"use strict";

/*
 * gorisanson_worker.js
 *
 * Thin wrapper that runs the vendored gorisanson/quoridor-ai (MIT) MCTS AI
 * off the main thread. It receives OUR backend's board state (from /api/state),
 * builds a gorisanson `Game` via an IDENTITY coordinate mapping, asks the AI for
 * a move, and posts back the move in OUR move notation (which /api/move accepts).
 *
 * ----------------------------------------------------------------------------
 * Coordinate mapping (ours <-> gorisanson) — see webapp/README.md for the proof.
 *
 * Both engines use the SAME physical grid: row 0 = top, col 0 = left,
 * origin top-left. So pawn positions and wall anchors map with the IDENTITY
 * (row,col); wall orientation is preserved. The ONLY thing that differs is which
 * player index owns which goal:
 *   - OURS:  P0 starts row 0, wins at row 8.  P1 starts row 8, wins at row 0.
 * gorisanson stores goalRow as a *per-pawn field* (not hardcoded at the Game
 * level; the AI reads pawn.goalRow everywhere), so we simply build gorisanson
 * pawns[0]=our P0 (goalRow 8) and pawns[1]=our P1 (goalRow 0). Because
 * pawnIndexOfTurn = turn % 2 and our side-to-move == ply % 2, setting
 * game.turn = ply makes gorisanson search for the correct side. No board flip,
 * no index swap — verified by matching legal-move sets (see webapp/README.md).
 * ----------------------------------------------------------------------------
 */

importScripts("/vendor/gorisanson/game.js", "/vendor/gorisanson/ai.js");

function fileChar(c) {
  return String.fromCharCode(97 + c); // 'a' + c
}

// gorisanson move tuple [pawnMoveTo, placeHWallAt, placeVWallAt] -> our notation.
function moveToNotation(move) {
  if (move[0]) {
    const [r, c] = move[0];
    return fileChar(c) + (r + 1); // pawn destination, e.g. "e2"
  }
  if (move[1]) {
    const [r, c] = move[1];
    return fileChar(c) + (r + 1) + "h"; // horizontal wall, e.g. "e3h"
  }
  if (move[2]) {
    const [r, c] = move[2];
    return fileChar(c) + (r + 1) + "v"; // vertical wall, e.g. "e3v"
  }
  return null;
}

// Build a fully-populated gorisanson Game from OUR /api/state payload. All the
// derived arrays gorisanson maintains incrementally (openWays, validNextWalls,
// _probableNextWalls) are reconstructed here so Game.clone (used by the MCTS)
// produces correct simulations.
function buildGame(state) {
  const game = new Game(false, false); // args irrelevant; we overwrite everything
  const b = game.board;

  // Pawns — identity coordinates, explicit goal rows (OUR convention).
  b.pawns[0].position = new PawnPosition(state.pawns[0][0], state.pawns[0][1]);
  b.pawns[0].goalRow = 8;
  b.pawns[0].numberOfLeftWalls = state.wallsLeft[0];
  b.pawns[1].position = new PawnPosition(state.pawns[1][0], state.pawns[1][1]);
  b.pawns[1].goalRow = 0;
  b.pawns[1].numberOfLeftWalls = state.wallsLeft[1];

  // Walls (identity (row,col), orientation preserved).
  for (const [r, c] of state.hwalls) b.walls.horizontal[r][c] = true;
  for (const [r, c] of state.vwalls) b.walls.vertical[r][c] = true;

  // openWays: a horizontal wall (r,c) severs the up/down edges at cols c,c+1 on
  // row line r; a vertical wall (r,c) severs the left/right edges at rows r,r+1
  // on col line c. (Arrays start all-true from the constructor.)
  for (const [r, c] of state.hwalls) {
    game.openWays.upDown[r][c] = false;
    game.openWays.upDown[r][c + 1] = false;
  }
  for (const [r, c] of state.vwalls) {
    game.openWays.leftRight[r][c] = false;
    game.openWays.leftRight[r + 1][c] = false;
  }

  // validNextWalls: mirror gorisanson's placeHorizontalWall / placeVerticalWall
  // bookkeeping so the AI's candidate wall set excludes overlaps/adjacencies.
  for (const [r, c] of state.hwalls) {
    game.validNextWalls.horizontal[r][c] = false;
    game.validNextWalls.vertical[r][c] = false;
    if (c > 0) game.validNextWalls.horizontal[r][c - 1] = false;
    if (c < 7) game.validNextWalls.horizontal[r][c + 1] = false;
  }
  for (const [r, c] of state.vwalls) {
    game.validNextWalls.horizontal[r][c] = false;
    game.validNextWalls.vertical[r][c] = false;
    if (r > 0) game.validNextWalls.vertical[r - 1][c] = false;
    if (r < 7) game.validNextWalls.vertical[r + 1][c] = false;
  }

  // _probableNextWalls: seed "near existing walls" candidates (heuristic parity).
  for (const [r, c] of state.hwalls)
    game.adjustProbableValidNextWallForAfterPlaceHorizontalWall(r, c);
  for (const [r, c] of state.vwalls)
    game.adjustProbableValidNextWallForAfterPlaceVerticalWall(r, c);

  // turn: parity selects the side to move; absolute value drives gorisanson's
  // opening heuristics. Our side-to-move == ply % 2, so turn = ply is exact.
  game.turn = state.ply;
  game.winner = null;
  return game;
}

// Compute gorisanson's own legal-move set for `state` (used by the mapping
// verification harness; also lets the caller validate before applying).
function gorisansonLegalNotations(state) {
  const game = buildGame(state);
  const side = state.side; // side to move
  const out = [];
  // Legal pawn destinations.
  const vnp = game.validNextPositions;
  for (let r = 0; r < 9; r++) {
    for (let c = 0; c < 9; c++) {
      if (vnp[r][c]) out.push(fileChar(c) + (r + 1));
    }
  }
  // Legal walls: geometric validity (validNextWalls) + walls remaining + a path
  // to goal still exists for BOTH pawns.
  const wallsLeft = state.wallsLeft[side];
  if (wallsLeft > 0) {
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        if (
          game.validNextWalls.horizontal[r][c] &&
          game.testIfExistPathsToGoalLinesAfterPlaceHorizontalWall(r, c)
        ) {
          out.push(fileChar(c) + (r + 1) + "h");
        }
        if (
          game.validNextWalls.vertical[r][c] &&
          game.testIfExistPathsToGoalLinesAfterPlaceVerticalWall(r, c)
        ) {
          out.push(fileChar(c) + (r + 1) + "v");
        }
      }
    }
  }
  return out;
}

onmessage = function (e) {
  const msg = e.data || {};
  if (msg.cmd === "legal") {
    // Verification hook: return gorisanson's legal set for a state.
    try {
      postMessage({ ok: true, kind: "legal", notations: gorisansonLegalNotations(msg.state) });
    } catch (err) {
      postMessage({ ok: false, error: String((err && err.stack) || err) });
    }
    return;
  }
  // Default: choose a move.
  try {
    const game = buildGame(msg.state);
    const sims = msg.sims || 2000;
    const uct = typeof msg.uct === "number" ? msg.uct : 0.7;
    const ai = new AI(sims, uct, false, false);
    const move = ai.chooseNextMove(game);
    postMessage({ ok: true, kind: "move", notation: moveToNotation(move), move });
  } catch (err) {
    postMessage({ ok: false, error: String((err && err.stack) || err) });
  }
};
