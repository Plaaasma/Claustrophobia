"""Regenerate the opening book FROM THE CURRENT MODEL.

Walks a prefix tree: at each node one 512-sim search on the live webserve
(default http://127.0.0.1:9172 — the dedicated instance, never the user's
9171) yields the root visit distribution (lastEngine.top). A virtual game
count is split proportionally over moves above a share floor and the walk
recurses until the target depth, emitting frequency-weighted JSONL lines
compatible with runs/openings/human_openings.jsonl ({"moves": [...],
"count": n}).

The result is the book of openings the CHAMPION actually prefers at search
strength — replaces the wallz.gg human-frequency book per user request
(2026-07-11). One search per distinct prefix ~= a few hundred searches total.

Usage: python python/gen_model_book.py [--depth 6] [--total 20000]
       [--min-share 0.03] [--min-count 50] [--sims 512]
       [--out runs/openings/model_openings.jsonl]

Deep main-line extension (2026-07-11): past --deep-from plies the walk stops
going wide and follows only the --deep-top strongest moves per node, searched
harder (--deep-sims — 512-sim distributions get noisy in mid-wall-fight
positions) and with a lower survival floor (--deep-min-count). This is what
lets MAIN lines run to --depth 20 without spending hours widening side lines:
  python python/gen_model_book.py --depth 20 --deep-from 10 --min-count 50
"""

import argparse
import json
import time
import urllib.request

BASE = "http://127.0.0.1:9172"  # overridable via --base (sentinel uses 9173)


def post(path: str, obj: dict, timeout: float = 300.0) -> dict:
    req = urllib.request.Request(
        BASE + path, json.dumps(obj).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def search_prefix(prefix: list[str], sims: int, _tries: int = 5):
    """Fresh game, replay prefix, one engine search; returns ([(move, share)],
    root_value). The engine's own move is NOT kept — only the root output.
    Retries with backoff on replay failure (webserve is single-game: anything
    else touching it mid-walk resets the state under us)."""
    try:
        post("/api/new", {})
        for mv in prefix:
            a = post("/api/move", {"move": mv})
            if a.get("error"):
                raise RuntimeError(f"replay rejected {mv!r} after {prefix}: {a}")
        r = post("/api/engine_move", {"sims": str(sims), "device": "gpu"})
    except Exception:
        if _tries <= 1:
            raise
        time.sleep(2 * (6 - _tries))
        return search_prefix(prefix, sims, _tries=_tries - 1)
    le = r.get("lastEngine") or {}
    top = le.get("top") or []
    return [(t["notation"], float(t["share"])) for t in top], le.get("value")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--total", type=int, default=20000)
    ap.add_argument("--min-share", type=float, default=0.01)
    ap.add_argument("--min-count", type=int, default=25)
    ap.add_argument("--tau", type=float, default=1.4, help="share flattening; >1 widens coverage")
    ap.add_argument("--sims", type=int, default=512)
    ap.add_argument("--deep-from", type=int, default=None,
                    help="plies after which only --deep-top moves are followed (default: off)")
    ap.add_argument("--deep-top", type=int, default=2)
    ap.add_argument("--deep-sims", type=int, default=1600)
    ap.add_argument("--deep-min-count", type=int, default=10)
    ap.add_argument("--out", default="runs/openings/model_openings.jsonl")
    ap.add_argument("--seed", default="",
                    help="PREFIX:m1,m2 — force extra branches at PREFIX (e.g. the ply-6 hub)")
    ap.add_argument("--evals-out", default="runs/openings/model_openings_evals.jsonl",
                    help="per-searched-prefix root evals (side-to-move view); empty to skip")
    ap.add_argument("--base", default="",
                    help="webserve instance to search against (sentinel stack uses 9173)")
    args = ap.parse_args()
    if args.base:
        global BASE
        BASE = args.base
    deep_from = args.deep_from if args.deep_from is not None else args.depth
    seed_prefix, seed_moves = None, []
    if args.seed and ":" in args.seed:
        a, b = args.seed.split(":", 1)
        seed_prefix = a.split()
        seed_moves = [m for m in b.split(",") if m]

    lines: list[dict] = []
    evals: list[dict] = []
    searches = 0
    t0 = time.time()
    # stack of (prefix, count); a node emits when it reaches depth or its
    # count is too small to be worth splitting further.
    stack: list[tuple[list[str], int]] = [([], args.total)]
    while stack:
        prefix, count = stack.pop()
        deep = len(prefix) >= deep_from
        floor = args.deep_min_count if deep else args.min_count
        if len(prefix) >= args.depth or count < floor * 2:
            if prefix:
                lines.append({"moves": prefix, "count": count})
            continue
        dist, value = search_prefix(prefix, args.deep_sims if deep else args.sims)
        searches += 1
        if value is not None:
            evals.append({"moves": prefix, "value": value})
        keep = [(m, s ** (1.0 / args.tau)) for m, s in dist if s >= args.min_share]
        if seed_prefix is not None and prefix == seed_prefix:
            have = {m for m, _ in keep}
            for m in seed_moves:
                if m not in have:
                    keep.append((m, 0.06))  # forced branch: modest share, engine-verified subtree
        if not keep:
            keep = dist[:1]
        if deep:
            keep = sorted(keep, key=lambda t: -t[1])[: args.deep_top]
        z = sum(s for _, s in keep)
        alloc = [(m, int(round(count * s / z))) for m, s in keep]
        alloc = [(m, c) for m, c in alloc if c >= floor]
        if not alloc:
            lines.append({"moves": prefix, "count": count})
            continue
        for m, c in alloc:
            stack.append((prefix + [m], c))
        if searches % 20 == 0:
            print(f"{searches} searches, {len(lines)} lines, {time.time()-t0:.0f}s", flush=True)

    lines.sort(key=lambda d: -d["count"])
    with open(args.out, "w", encoding="utf-8") as f:
        for d in lines:
            f.write(json.dumps(d) + "\n")
    if args.evals_out:
        with open(args.evals_out, "w", encoding="utf-8") as f:
            for d in evals:
                f.write(json.dumps(d) + "\n")
    print(f"DONE: {len(lines)} lines, {searches} searches, {time.time()-t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
