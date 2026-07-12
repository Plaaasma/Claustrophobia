"""Intuition ladder: our champion at sims=1 (raw policy) vs Ka at N nodes.

Drives two HTTP engines through full games:
  - ours:  webserve  http://127.0.0.1:9171  (/api/new, /api/engine_move sims=1,
           /api/move to apply Ka's replies — server validates legality)
  - Ka:    ka_server http://127.0.0.1:9715  (stateless: full action list per query)

Both engines emit the same Glendenning-style strings ("e8", "e3h", ...); every
move is cross-validated by BOTH engines (webserve rejects illegal /api/move,
ka_server rejects illegal action lists), so a notation mismatch fails loudly
instead of desyncing.

Usage: python ka/ladder.py --nodes 1000 --pairs 1
Prints one line per game + a rung summary; appends JSONL to ka/ladder_results.jsonl.
"""

import argparse
import json
import time
import urllib.request

import os
OURS = os.environ.get("LADDER_OURS", "http://127.0.0.1:9172")
KA = "http://127.0.0.1:9715"


def post(url: str, obj: dict, timeout: float = 600.0) -> dict:
    req = urllib.request.Request(
        url, json.dumps(obj).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        try:
            d = json.loads(body)
        except ValueError:
            d = {}
        d.setdefault("error", f"HTTP {e.code}: {body[:200]}")
        return d


def get(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def flip(mv: str) -> str:
    """Ours <-> Ka: vertical mirror. Pawn 'e2' -> 'e8' (r -> 10-r); wall
    'e3h' -> 'e6h' (r -> 9-r, orientation/column unchanged). Self-inverse."""
    if len(mv) == 2:  # pawn: <col><row>
        return mv[0] + str(10 - int(mv[1]))
    if len(mv) == 3:  # wall: <col><row><h|v>
        return mv[0] + str(9 - int(mv[1])) + mv[2]
    raise ValueError(f"unrecognized move string {mv!r}")


def play_game(
    ka_nodes: int, our_first: bool, opening: list[str] | None = None, move_cap: int = 200,
    our_sims: int = 1,
) -> dict:
    post(OURS + "/api/new", {})
    ka_actions: list[str] = []  # Ka's coordinate system
    actions: list[str] = []  # ours (for the log)
    t0 = time.time()
    n_open = len(opening or [])
    for mv in opening or []:  # shared balanced opening (our notation)
        a = post(OURS + "/api/move", {"move": mv})
        if a.get("error"):
            return {"error": f"opening move {mv!r} rejected: {a}"}
        actions.append(mv)
        ka_actions.append(flip(mv))
    for ply in range(n_open, move_cap):
        our_turn = (ply % 2 == 0) == our_first
        if our_turn:
            r = post(OURS + "/api/engine_move", {"sims": str(our_sims), "device": "gpu"})
            mv = (r.get("lastEngine") or {}).get("notation")
            if not mv:
                return {"error": f"no engine move at ply {ply}: {r}"}
            actions.append(mv)
            ka_actions.append(flip(mv))
        else:
            r = post(KA + "/move", {"actions": ka_actions, "search_nodes": ka_nodes})
            if "action" not in r:
                return {"error": f"ka error at ply {ply}: {r}"}
            ka_actions.append(r["action"])
            mv = flip(r["action"])
            actions.append(mv)
            a = post(OURS + "/api/move", {"move": mv})
            if a.get("error"):
                return {"error": f"webserve rejected ka move {mv!r} at ply {ply}: {a}"}
        s = get(OURS + "/api/state")
        if s.get("terminal"):
            winner = s.get("winner")  # 0 = first mover
            our_win = (winner == 0) == our_first
            return {
                "our_win": our_win,
                "plies": ply + 1,
                "secs": round(time.time() - t0, 1),
                "moves": actions,
            }
    # Both engines shuffling to the cap = a draw, not a harness failure.
    return {"draw": True, "plies": move_cap, "secs": round(time.time() - t0, 1), "moves": actions}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, required=True)
    ap.add_argument("--pairs", type=int, default=1)
    ap.add_argument("--our-sims", type=int, default=1)
    ap.add_argument("--book", default="runs/openings/human_openings.jsonl")
    ap.add_argument("--seed", type=int, default=20260709)
    args = ap.parse_args()

    import random

    openings = []
    if args.book:
        with open(args.book, encoding="utf-8") as f:
            openings = [json.loads(line)["moves"] for line in f if line.strip()]
    rng = random.Random(args.seed)

    wins = losses = draws = 0
    for p in range(args.pairs):
        opening = rng.choice(openings) if openings else None
        for our_first in (True, False):
            g = play_game(args.nodes, our_first, opening=opening, our_sims=args.our_sims)
            rec = {"nodes": args.nodes, "our_sims": args.our_sims, "our_first": our_first, **g}
            with open("ka/ladder_results.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({k: v for k, v in rec.items() if k != "moves"}) + "\n")
            if "error" in g:
                print(f"nodes={args.nodes} our_first={our_first} ERROR: {g['error']}")
                return
            if g.get("draw"):
                draws += 1
                print(f"nodes={args.nodes} our_first={our_first} DRAW (move cap)")
                continue
            wins += g["our_win"]
            losses += not g["our_win"]
            print(
                f"nodes={args.nodes} our_first={our_first} "
                f"{'WE WIN' if g['our_win'] else 'ka wins'} in {g['plies']} plies ({g['secs']}s)"
            )
    print(f"RUNG ka={args.nodes} oursims={args.our_sims}: us {wins} - {losses} ka ({draws} draws)")


if __name__ == "__main__":
    main()
