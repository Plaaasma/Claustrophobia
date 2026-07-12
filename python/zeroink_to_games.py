"""Convert Zero-Ink community self-play shards (kkyyaa, 40k games, iters 1-20)
into OUR games JSONL for src/bin/import_games.rs.

Their format (SelfPlayDataSharing.md): JSONL, one PER-POSITION sample per line:
  state {player0Cell, player1Cell, player0Walls, player1Walls,
         horizontalWalls, verticalWalls, currentPlayer}
  policyActions/policyValues: sparse MCTS visit policy over 209 RAW-frame actions
  outcome: final result from side-to-move perspective; rootValue: search estimate.

Frame identity (verified empirically via --framecheck against our engine server):
  * cells 0..80, cell = y*9 + x; P0 starts 4 -> goal y=8; P1 starts 76 -> goal
    y=0 — exactly OUR rows/cols and START_CELL.
  * wall slot = y*8 + x over the 8x8 interior grid, h/v masks bit-per-slot —
    exactly OUR wall_h/wall_v.
  * action space 0..80 pawn dest | 81..144 hwall | 145..208 vwall — OUR layout;
    their player-1 canonicalization (cell->80-cell, slot->63-slot) is byte-for-
    byte OUR side==1 canonical frame (src/action.rs).

Their shards store no explicit move list; games are contiguous runs starting at
the standard start state, and the move PLAYED at sample i is reconstructed from
the state diff to sample i+1 (temperature sampling means it is NOT always the
policy argmax). The final (game-ending) move has no successor sample: for
decisive games it is recovered as the searched pawn action onto the winner's
goal row with the highest visit share; draw-capped games simply omit the last
move (position i still gets its sample from policies[i]).

Output record, one game per line (fixed shape, hand-parsed by import_games.rs):
  {"winner":0|1|-1,"moves":["e2","e3h",...],
   "policies":[[act,prob,act,prob,...], ...]}
moves are OUR notation; policies are OUR canonical action indices, renormalized;
len(moves) == len(policies) (terminal move recovered) or len(policies)-1.

Usage:
  python python/zeroink_to_games.py --iters-dir <dir-with-iter_0000NN> \
      --out runs/community_data/zeroink_games.jsonl \
      [--framecheck-per-iter 10 --server http://127.0.0.1:9272]
"""

import argparse
import glob
import json
import os
import random
import sys
import urllib.request

START_KEY = (4, 76, 10, 10, 0, 0, 0)


def state_key(s):
    return (
        s["player0Cell"], s["player1Cell"], s["player0Walls"], s["player1Walls"],
        s["horizontalWalls"], s["verticalWalls"], s["currentPlayer"],
    )


def canon_action(a, cp):
    """Their raw action -> OUR canonical (side-to-move) action index.
    Identical formula to their canonical_action() and our move_to_index()."""
    if cp == 0:
        return a
    if a < 81:
        return 80 - a
    if a < 145:
        return 81 + (63 - (a - 81))
    return 145 + (63 - (a - 145))


def pawn_notation(dest):
    return f"{chr(97 + dest % 9)}{dest // 9 + 1}"


def wall_notation(slot, o):
    return f"{chr(97 + slot % 8)}{slot // 8 + 1}{o}"


class GameError(Exception):
    pass


def infer_move(a, b):
    """Move played by a.currentPlayer between consecutive samples a -> b (raw states)."""
    mover = a["currentPlayer"]
    if b["currentPlayer"] != 1 - mover:
        raise GameError("side-to-move does not alternate")
    dh = a["horizontalWalls"] ^ b["horizontalWalls"]
    dv = a["verticalWalls"] ^ b["verticalWalls"]
    w0d = a["player0Walls"] - b["player0Walls"]
    w1d = a["player1Walls"] - b["player1Walls"]
    p0d = a["player0Cell"] != b["player0Cell"]
    p1d = a["player1Cell"] != b["player1Cell"]
    if dh or dv:
        if (dh and dv) or p0d or p1d:
            raise GameError("wall move with extra state changes")
        mask = dh or dv
        if mask & (mask - 1):
            raise GameError("more than one wall bit changed")
        if not ((b["horizontalWalls"] | b["verticalWalls"]) & mask):
            raise GameError("wall bit removed, not added")
        if (w0d, w1d) != ((1, 0) if mover == 0 else (0, 1)):
            raise GameError("wall counts inconsistent with mover")
        slot = mask.bit_length() - 1
        return ("w", slot, "h" if dh else "v")
    if w0d or w1d:
        raise GameError("wall count changed without a wall bit")
    if mover == 0:
        if not p0d or p1d:
            raise GameError("pawn diff inconsistent with mover 0")
        return ("p", b["player0Cell"])
    if not p1d or p0d:
        raise GameError("pawn diff inconsistent with mover 1")
    return ("p", b["player1Cell"])


def convert_game(samples, stats):
    """One game (list of raw sample dicts) -> output record + expected states."""
    n = len(samples)
    outcomes = [s["outcome"] for s in samples]
    cps = [s["state"]["currentPlayer"] for s in samples]
    if cps != [i % 2 for i in range(n)]:
        raise GameError("players do not alternate from 0")

    if all(o == 0 for o in outcomes):
        winner = -1
    else:
        last_o, last_cp = outcomes[-1], cps[-1]
        if last_o not in (1, -1):
            raise GameError(f"bad final outcome {last_o}")
        winner = last_cp if last_o == 1 else 1 - last_cp
        for o, cp in zip(outcomes, cps):
            if o != (1 if cp == winner else -1):
                raise GameError("outcome not consistent with a single winner")

    moves = []
    for i in range(n - 1):
        moves.append(infer_move(samples[i]["state"], samples[i + 1]["state"]))

    # Final move: decisive games end with the winner stepping onto its goal row.
    if winner >= 0:
        if cps[-1] != winner:
            stats["loser_last_mover"] += 1
            raise GameError("decisive game whose last mover is the loser")
        goal_lo, goal_hi = (72, 80) if winner == 0 else (0, 8)
        cands = [
            (p, a)
            for a, p in zip(samples[-1]["policyActions"], samples[-1]["policyValues"])
            if a < 81 and goal_lo <= a <= goal_hi
        ]
        if not cands:
            stats["no_final_move"] += 1
        else:
            moves.append(("p", max(cands)[1]))

    notated = [pawn_notation(m[1]) if m[0] == "p" else wall_notation(m[1], m[2]) for m in moves]

    policies = []
    for s in samples:
        cp = s["state"]["currentPlayer"]
        acts, vals = s["policyActions"], s["policyValues"]
        if len(acts) != len(vals) or not acts:
            raise GameError("bad policy arrays")
        tot = sum(vals)
        if tot <= 0:
            raise GameError("non-positive policy mass")
        flat = []
        for a, v in zip(acts, vals):
            if not (0 <= a < 209):
                raise GameError(f"action {a} out of range")
            flat.append(canon_action(a, cp))
            flat.append(round(v / tot, 8))
        policies.append(flat)

    rec = {"winner": winner, "moves": notated, "policies": policies}
    return rec, [s["state"] for s in samples]


# ---------------------------------------------------------------------------
# Frame check: replay through our engine server, compare FULL state per move.
# ---------------------------------------------------------------------------

def api(server, path, body=None):
    req = urllib.request.Request(
        server + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
        method="POST" if body is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read())
        except Exception:
            return {"error": f"http {e.code}"}


def raw_state_to_server_view(s):
    def walls(mask):
        return sorted([[i // 8, i % 8] for i in range(64) if mask >> i & 1])
    return {
        "pawns": [[s["player0Cell"] // 9, s["player0Cell"] % 9],
                  [s["player1Cell"] // 9, s["player1Cell"] % 9]],
        "wallsLeft": [s["player0Walls"], s["player1Walls"]],
        "hwalls": walls(s["horizontalWalls"]),
        "vwalls": walls(s["verticalWalls"]),
        "side": s["currentPlayer"],
    }


def framecheck_game(server, rec, expected_states):
    """Replay rec.moves on the server; verify full state equality after every
    move against THEIR next raw sample, and terminal/winner at the end."""
    r = api(server, "/api/new", {})
    if "error" in r:
        return f"new failed: {r['error']}"
    n = len(expected_states)
    for i, mv in enumerate(rec["moves"]):
        r = api(server, "/api/move", {"move": mv})
        if "error" in r:
            return f"move {i} ({mv}) rejected: {r['error']}"
        if i + 1 < n:
            want = raw_state_to_server_view(expected_states[i + 1])
            got = {
                "pawns": r["pawns"], "wallsLeft": r["wallsLeft"],
                "hwalls": sorted(r["hwalls"]), "vwalls": sorted(r["vwalls"]),
                "side": r["side"],
            }
            if got != want:
                return f"state mismatch after move {i} ({mv}): got {got} want {want}"
        else:
            if rec["winner"] >= 0:
                if not r["terminal"] or r["winner"] != rec["winner"]:
                    return (f"final move {mv}: terminal={r['terminal']} "
                            f"winner={r['winner']} want winner={rec['winner']}")
    if rec["winner"] >= 0 and len(rec["moves"]) != n:
        return "decisive game without recovered final move reached framecheck"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--framecheck-per-iter", type=int, default=0)
    ap.add_argument("--server", default="http://127.0.0.1:9272")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    shard_files = sorted(glob.glob(os.path.join(args.iters_dir, "iter_*", "shard_*.jsonl")))
    if not shard_files:
        sys.exit(f"no iter_*/shard_*.jsonl under {args.iters_dir}")
    print(f"{len(shard_files)} shard files")

    rng = random.Random(args.seed)
    stats = {
        "games": 0, "samples": 0, "draws": 0, "rejected": 0,
        "no_final_move": 0, "loser_last_mover": 0,
        "framecheck_ok": 0, "framecheck_fail": 0,
    }
    fails = []

    with open(args.out, "w", encoding="utf8", newline="\n") as out:
        for sf in shard_files:
            games_here = 0
            cur = []
            manifest = os.path.join(os.path.dirname(sf), "manifest.json")
            want_games = None
            if os.path.exists(manifest):
                with open(manifest, encoding="utf-8-sig") as mf:
                    want_games = json.load(mf).get("games")

            def flush(cur):
                nonlocal games_here
                if not cur:
                    return
                games_here += 1
                try:
                    rec, exp = convert_game(cur, stats)
                except GameError as e:
                    stats["rejected"] += 1
                    if len(fails) < 10:
                        fails.append(f"{sf} game {games_here}: {e}")
                    return
                stats["games"] += 1
                stats["samples"] += len(rec["policies"])
                if rec["winner"] < 0:
                    stats["draws"] += 1
                out.write(json.dumps(rec, separators=(",", ":")) + "\n")
                if args.framecheck_per_iter and rng.random() < args.framecheck_per_iter / 2048.0:
                    err = framecheck_game(args.server, rec, exp)
                    if err is None:
                        stats["framecheck_ok"] += 1
                    else:
                        stats["framecheck_fail"] += 1
                        if len(fails) < 20:
                            fails.append(f"FRAMECHECK {sf} game {games_here}: {err}")

            with open(sf, encoding="utf-8-sig") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    d = json.loads(line)
                    if state_key(d["state"]) == START_KEY and cur:
                        flush(cur)
                        cur = []
                    cur.append(d)
            flush(cur)
            tag = "" if want_games is None or want_games == games_here else \
                f"  !! manifest says {want_games}"
            print(f"{sf}: {games_here} games{tag}", flush=True)

    print(json.dumps(stats, indent=2))
    for f_ in fails:
        print(f_)
    if stats["framecheck_fail"] or stats["rejected"]:
        print("WARNING: rejections or framecheck failures present", file=sys.stderr)
        sys.exit(2 if stats["framecheck_fail"] else 0)


if __name__ == "__main__":
    main()
