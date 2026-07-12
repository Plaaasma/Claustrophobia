"""Convert wallz.gg replay dumps into a frequency-weighted opening book for
self-play seeding (community-measured +72 Elo for Zero-Ink; closes the
off-distribution "anti-AI opening" hole — docs/discord_intel/actions.md #4).

Wallz format (runs/community_data/*.jsonl.gz): one game per line;
payload.moves = [{move: {type:"pawn", to:{x,y}} | {type:"wall",
wall:{o:"h"|"v", x, y}}, player:"p1"|"p2"}]. p1 starts at (4,0) heading y=8 —
same frame as OUR P0. Pawn conversion is therefore direct: file=chr(a+x),
rank=y+1. The WALL anchor convention is pinned EMPIRICALLY: every candidate
mapping is replayed through our engine server (/api/move validates fully);
the mapping that replays the most games without an illegal move wins.

Output: runs/openings/human_openings.jsonl — {"moves": [...], "count": N}
records of PLY-length opening prefixes, ranked by frequency, filtered to
ranked games only.

Usage: python python/wallz_to_openings.py [--server http://127.0.0.1:9271]
       [--plies 6] [--min-count 3] [--sample 4000]
"""
import argparse
import gzip
import json
import random
import urllib.request
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("--server", default="http://127.0.0.1:9271")
ap.add_argument("--dump", default="runs/community_data/wallz_replays_214k_update.jsonl.gz")
ap.add_argument("--plies", type=int, default=6)
ap.add_argument("--min-count", type=int, default=3)
ap.add_argument("--sample", type=int, default=4000, help="games replayed for validation/extraction")
ap.add_argument("--out", default="runs/openings/human_openings.jsonl")
args = ap.parse_args()


def api(path, body=None):
    req = urllib.request.Request(
        args.server + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
        method="POST" if body is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        # 4xx bodies are the engine's legality verdicts, not transport errors
        try:
            return json.loads(e.read())
        except Exception:
            return {"error": f"http {e.code}"}


def pawn_notation(mv):
    return f"{chr(ord('a') + mv['to']['x'])}{mv['to']['y'] + 1}"


def wall_notation(mv, conv):
    """conv: (dy, flip_o) — candidate anchor adjustments."""
    o = mv["wall"]["o"]
    if conv[1]:
        o = "h" if o == "v" else "v"
    sr = mv["wall"]["y"] + conv[0]
    sc = mv["wall"]["x"]
    if not (0 <= sr < 8 and 0 <= sc < 8):
        return None
    return f"{chr(ord('a') + sc)}{sr + 1}{o}"


def convert(moves, conv):
    out = []
    for m in moves:
        mm = m["move"]
        if mm["type"] == "pawn":
            out.append(pawn_notation(mm))
        else:
            w = wall_notation(mm, conv)
            if w is None:
                return None
            out.append(w)
    return out


def replay_ok(line):
    api("/api/new", {})
    for mv in line:
        r = api("/api/move", {"move": mv})
        if "error" in r:
            return False
    return True


games = []
with gzip.open(args.dump, "rt", encoding="utf8") as f:
    for ln in f:
        g = json.loads(ln)["payload"]
        if not g.get("ranked"):
            continue
        if len(g.get("moves", [])) < args.plies + 2:
            continue
        games.append(g["moves"])
print(f"{len(games)} ranked games with >= {args.plies + 2} plies")
rng = random.Random(42)
rng.shuffle(games)

# ---- pin the wall convention on games that CONTAIN early walls ----
wally = [g for g in games if any(m["move"]["type"] == "wall" for m in g[:10])][:60]
best_conv, best_ok = None, -1
for conv in [(0, False), (-1, False), (0, True), (-1, False), (1, False), (0, False)][:5]:
    ok = 0
    for g in wally:
        line = convert(g[:10], conv)
        if line and replay_ok(line):
            ok += 1
    print(f"convention dy={conv[0]} flip={conv[1]}: {ok}/{len(wally)} clean")
    if ok > best_ok:
        best_ok, best_conv = ok, conv
assert best_ok >= len(wally) * 0.9, f"no convention replays clean (best {best_ok}/{len(wally)})"
print(f"pinned convention: dy={best_conv[0]} flip={best_conv[1]} ({best_ok}/{len(wally)})")

# ---- extract opening prefixes (validated) ----
prefix_counts = Counter()
checked = 0
for g in games[: args.sample]:
    line = convert(g[: args.plies], best_conv)
    if line is None:
        continue
    if not replay_ok(line):
        continue
    checked += 1
    prefix_counts[tuple(line)] += 1
print(f"{checked} games validated, {len(prefix_counts)} distinct {args.plies}-ply openings")

import os
os.makedirs(os.path.dirname(args.out), exist_ok=True)
kept = 0
with open(args.out, "w", encoding="utf8", newline="\n") as f:
    for prefix, count in prefix_counts.most_common():
        if count < args.min_count:
            break
        f.write(json.dumps({"moves": list(prefix), "count": count}) + "\n")
        kept += 1
print(f"wrote {kept} openings (count >= {args.min_count}) to {args.out}")
