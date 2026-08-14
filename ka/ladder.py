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


def post(url: str, obj: dict, timeout: float = 1800.0) -> dict:
    # 1800s: Ka on DirectML can stall for many minutes when our 512-sim
    # searches + deepgen saturate the GPU (observed 600s+ on a single /move,
    # Aug 10). Ka is non-reentrant, so a timeout must NOT be retried — the
    # server may still be working the request; a long timeout is the only
    # safe option.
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
    fresh = post(OURS + "/api/new", {})
    # ATOMIC vs concurrent resets: webserve holds ONE global game per process.
    # A browser tab on the same port, a second ladder, or ka_heal relaunching
    # the server mid-run silently reparents our game; expectGen makes
    # engine_move 409 instead of searching someone else's position.
    gen = str(fresh.get("gameGen", ""))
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
            r = post(
                OURS + "/api/engine_move",
                {"sims": str(our_sims), "device": "gpu", "expectGen": gen},
            )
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
    # weighted = sample lines by human frequency (count field). uniform was the
    # old behavior and it inverts the book: the 73.5%-mass balanced mainline
    # almost never appears while sub-0.1% junk sidelines (many pre-decided at
    # |v|>0.45) dominate — pinning any paired score near 40-50% regardless of
    # engine strength.
    # exhaustive = play the top --book-top lines by count, each seat once, and
    # report a count-weighted score. Sampling with replacement re-plays cells
    # that carry no new information: OUR side is exactly deterministic
    # (audit_aug11: 3/3 byte-identical 512-sim replays), and while KA's replies
    # are NOT reproducible (audit_aug11: 6 of 8 repeated (line, seat) cells
    # diverged, always first on a Ka ply, at plies 35-64), every one of those
    # 8 repeats still ended with the SAME winner in the SAME number of plies.
    # So a repeated cell adds zero independent information: `--pairs N
    # --book-mode weighted` over the human book draws only 2.3 distinct lines
    # on average (P(all 5 identical) = 21%). exhaustive mode is the cert
    # protocol; weighted is for exploration only, never for a gating number.
    ap.add_argument("--book-mode", choices=["weighted", "uniform", "exhaustive"], default="weighted")
    ap.add_argument("--book-top", type=int, default=20)
    args = ap.parse_args()

    import random

    openings = []
    if args.book:
        with open(args.book, encoding="utf-8") as f:
            openings = [json.loads(line) for line in f if line.strip()]
    rng = random.Random(args.seed)

    if args.book_mode == "exhaustive":
        # --pairs is meaningless here (one pair per book line); say so loudly
        # rather than silently playing 4x the requested games.
        if args.pairs != ap.get_default("pairs"):
            print(f"note: --pairs {args.pairs} ignored in exhaustive mode "
                  f"(one pair per book line; use --book-top)")
        book_lines = sorted(openings, key=lambda o: -o.get("count", 1))[: args.book_top]
        total_mass = sum(o.get("count", 1) for o in openings)
        covered = sum(o.get("count", 1) for o in book_lines)
        print(
            f"exhaustive book: top {len(book_lines)} lines, "
            f"{covered}/{total_mass} = {covered / total_mass:.1%} of human mass"
        )
    else:
        book_lines = None

    wins = losses = draws = 0
    wsum = wtot = 0.0
    n_pairs = len(book_lines) if book_lines is not None else args.pairs
    for p in range(n_pairs):
        if book_lines is not None:
            line = book_lines[p]
        elif openings and args.book_mode == "weighted":
            line = rng.choices(openings, weights=[o.get("count", 1) for o in openings])[0]
        elif openings:
            line = rng.choice(openings)
        else:
            line = None
        opening = line["moves"] if line else None
        for our_first in (True, False):
            g = play_game(args.nodes, our_first, opening=opening, our_sims=args.our_sims)
            rec = {
                "nodes": args.nodes,
                "our_sims": args.our_sims,
                "our_first": our_first,
                "book_mode": args.book_mode if line else None,
                "opening": opening,
                "opening_count": line.get("count") if line else None,
                **g,
            }
            with open("ka/ladder_results.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({k: v for k, v in rec.items() if k != "moves"}) + "\n")
            # Full record incl. moves — opening-book source (build_external_openings.py).
            with open("ka/ladder_lines.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if "error" in g:
                # The failed game is ALREADY appended to both jsonl files above;
                # emit an explicit marker so a consumer grepping for RUNG sees a
                # truncated rung instead of nothing (and never a silent partial).
                print(f"nodes={args.nodes} our_first={our_first} ERROR: {g['error']}")
                print(
                    f"RUNG ABORTED ka={args.nodes} oursims={args.our_sims}: "
                    f"partial us {wins} - {losses} ka ({draws} draws) "
                    f"after {2 * p + int(not our_first)} of {2 * n_pairs} games — DO NOT USE"
                )
                return
            if g.get("draw"):
                draws += 1
                if line is not None:
                    wsum += line.get("count", 1) * 0.5
                    wtot += line.get("count", 1)
                print(f"nodes={args.nodes} our_first={our_first} DRAW (move cap)")
                continue
            wins += g["our_win"]
            losses += not g["our_win"]
            if line is not None:
                wsum += line.get("count", 1) * float(g["our_win"])
                wtot += line.get("count", 1)
            print(
                f"nodes={args.nodes} our_first={our_first} "
                f"{'WE WIN' if g['our_win'] else 'ka wins'} in {g['plies']} plies ({g['secs']}s)"
            )
    print(f"RUNG ka={args.nodes} oursims={args.our_sims}: us {wins} - {losses} ka ({draws} draws)")
    if wtot > 0:
        print(
            f"WEIGHTED ka={args.nodes} oursims={args.our_sims}: "
            f"{wsum / wtot:.1%} count-weighted over {n_pairs} openings ({args.book_mode})"
        )


if __name__ == "__main__":
    main()
