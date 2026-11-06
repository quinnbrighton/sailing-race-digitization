"""Pool every human-approved fit into one de-duplicated row set.

Approvals arrived in three passes over overlapping sources, so the same boat
can carry a verdict more than once: 7 of the 35 rows in the second batch were
already in the first set. Pooled without de-duplication, one copy can land in
training and another in test, which quietly inflates held-out scores.

Rows are keyed by (window, frame, object) -- the same key the approval tool
writes -- and the first occurrence wins.
"""
from __future__ import annotations

import argparse, json, pickle


def key(r):
    return (r["b"].get("win"), int(r["b"]["frame"]), int(r["b"]["obj"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, nargs="+",
                    help="rows.pkl:approvals.json pairs, or rows.pkl alone "
                         "for a set already filtered to approved fits")
    ap.add_argument("--out", required=True)
    ap.add_argument("--verdicts", default="good",
                    help="comma-separated verdicts to keep")
    a = ap.parse_args()

    want = set(a.verdicts.split(","))
    seen, out = set(), []
    for spec in a.pairs:
        rows_p, _, app_p = spec.partition(":")
        rows = pickle.load(open(rows_p, "rb"))
        if app_p:
            app = json.load(open(app_p))
            def ok(r):
                w = r["b"].get("win")
                k = (f"w{w:05d}_f{r['b']['frame']:02d}_obj{r['b']['obj']}"
                     if w is not None
                     else f"f{r['b']['frame']:02d}_obj{r['b']['obj']}")
                return app.get(k) in want
            rows = [r for r in rows if ok(r)]
        n_dup = 0
        for r in rows:
            k = key(r)
            if k in seen:
                n_dup += 1
                continue
            seen.add(k); out.append(r)
        print(f"  {rows_p.split('/')[-1]}: {len(rows)} approved, "
              f"{n_dup} duplicates dropped")
    pickle.dump(out, open(a.out, "wb"))
    print(f"wrote {len(out)} unique approved fits -> {a.out}")


if __name__ == "__main__":
    main()
