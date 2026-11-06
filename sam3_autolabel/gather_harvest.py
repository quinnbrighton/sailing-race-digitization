"""Merge the harvest sources into one corpus, with window ids made unique.

Each harvest run numbers its windows 0..N-1 by position in its own sampled
start-time list. Different runs used different seeds, so run A's window 5 and
run B's window 5 are DIFFERENT MOMENTS that both record win=5 -- and every
downstream lookup is keyed on (win, frame, obj). Merging them naively makes
two different boats the same key, which would silently corrupt the corpus,
the solves and the splat alike.

So each source gets an id block, chosen above the existing corpus's range
(0..1141) so the new material cannot collide with it either.
"""
from __future__ import annotations

import argparse
import glob
import pickle
from collections import Counter

OFFSETS = {"late": 2000, "spread": 4000, "colab": 6000,
           "more": 8000}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", default="", help="existing corpus, to verify "
                                                 "the new ids cannot collide")
    a = ap.parse_args()

    rows, per = [], Counter()
    for src, off in OFFSETS.items():
        for f in sorted(glob.glob(f"{a.root}/harvest_{src}/shards/w_*.pkl")):
            try:
                R = pickle.load(open(f, "rb"))
            except Exception:
                continue
            for r in R:
                r = dict(r)
                r["win"] = int(r["win"]) + off
                r["src"] = src
                rows.append(r)
                per[src] += 1
    keys = [(int(r["win"]), int(r["frame"]), int(r["obj"])) for r in rows]
    c = Counter(keys)
    dup = sum(v - 1 for v in c.values() if v > 1)
    if dup:
        seen, ded = set(), []
        for r, k in zip(rows, keys):
            if k in seen:
                continue
            seen.add(k); ded.append(r)
        rows = ded
    print(f"{sum(per.values())} rows in: " +
          ", ".join(f"{k} {v}" for k, v in per.items()))
    print(f"  {dup} duplicates removed -> {len(rows)} unique boats")
    print(f"  windows: {len({int(r['win']) for r in rows})}")
    if a.corpus:
        old = {int(c0["win"]) for c0 in pickle.load(open(a.corpus, "rb"))}
        new = {int(r["win"]) for r in rows}
        print(f"  existing corpus windows {min(old)}..{max(old)}; "
              f"new {min(new)}..{max(new)}; overlap {len(old & new)}")
    pickle.dump(rows, open(a.out, "wb"))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
