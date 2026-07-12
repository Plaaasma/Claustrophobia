"""Notation-conformance fuzzer: random games, both engines, full legal-set diff
every ply. First divergence pinpoints the mapping bug exactly.

Usage: python ka/conform.py [games] [max_plies]
"""

import json
import random
import sys
import urllib.request

OURS = "http://127.0.0.1:9172"
KA = "http://127.0.0.1:9715"


def post(url, obj, timeout=300.0):
    req = urllib.request.Request(
        url, json.dumps(obj).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}"}


def get(url, timeout=10.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def flip(mv):
    if len(mv) == 2:
        return mv[0] + str(10 - int(mv[1]))
    return mv[0] + str(9 - int(mv[1])) + mv[2]


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    max_plies = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    rng = random.Random(20260708)
    for g in range(games):
        post(OURS + "/api/new", {})
        ka_actions = []
        ours_hist = []
        for ply in range(max_plies):
            s = get(OURS + "/api/state")
            if s.get("terminal"):
                break
            raw = s.get("legal") or []
            our_legal = {
                e["notation"] if isinstance(e, dict) else e for e in raw
            }
            kr = post(KA + "/legal", {"actions": ka_actions})
            if "legal" not in kr:
                print(f"game {g} ply {ply}: KA /legal error: {kr}")
                print("hist:", ours_hist)
                return
            ka_legal = {flip(a) for a in kr["legal"]}
            if our_legal != ka_legal:
                print(f"game {g} ply {ply}: LEGAL-SET MISMATCH")
                print("  ours-only:", sorted(our_legal - ka_legal))
                print("  ka-only  :", sorted(ka_legal - our_legal))
                print("  hist:", ours_hist)
                return
            mv = rng.choice(sorted(our_legal))
            a = post(OURS + "/api/move", {"move": mv})
            if a.get("error"):
                print(f"game {g} ply {ply}: webserve rejected own legal {mv!r}: {a}")
                return
            ka_actions.append(flip(mv))
            ours_hist.append(mv)
        print(f"game {g}: OK through {len(ours_hist)} plies")
    print("CONFORMANCE OK")


if __name__ == "__main__":
    main()
