"""Per-colour splats built so they can be USED as a per-boat reference.

The existing tex_v8n_*.pkl cannot serve that purpose: they record no
contributor list, so scoring any boat against its own colour texture may be
scoring it against a texture its own pose helped paint. That is circular and
would pass whatever the truth is.

So each colour is built three times: from half its boats (A), from the other
half (B), and from all of them (full). The halves are split by WINDOW, not by
boat -- frames half a second apart are near-duplicates of each other, and a
boat-level split would leave a boat's own twin in the training half. A boat
from window set B is then scored against texture A and vice versa, which is
what makes the per-colour reference honest. The full texture is for painting
and for display only.

Why do this at all: the fleet-mean splat cannot predict this boat's masthead
panel or sail number, so weighting the fit toward those divergent regions
pays it to stretch the mesh instead of to locate it (that fit grew the boat
and slid it down on two thirds of boats). A reference that knows the boat's
own colour is the thing that would make those regions informative.
"""
from __future__ import annotations

import argparse
import glob
import pickle

import numpy as np

import fit_mesh_to_mask as FM
import splat_mesh as SP
from colour_from_heat import classify

SKIP = {"yellow", "orange", "none"}


def load_solves(pat):
    """Accepts both record shapes: corpus solves and arm-structured re-solves."""
    sol = {}
    for fp in sorted(glob.glob(pat)):
        try:
            rows = pickle.load(open(fp, "rb"))
        except Exception:
            continue
        for s in rows:
            if "key" in s:
                key = tuple(int(v) for v in s["key"])
            elif "win" in s:
                key = (int(s["win"]), int(s["frame"]), int(s["obj"]))
            else:
                continue
            if "p" in s:
                p, extra = np.asarray(s["p"], float), s
            elif isinstance(s.get("new"), dict) and "p" in s["new"]:
                p, extra = np.asarray(s["new"]["p"], float), s["new"]
            else:
                continue
            prev = sol.get(key)
            # a key can appear in several shards; keep the lowest residual
            r = float(extra.get("surf", np.inf))
            if prev is None or r < prev[1]:
                sol[key] = (p, r, extra)
    return sol


def build(picks, corp, TF, TL, jib_t, sail, mj, mw, gi):
    acc, wsum, seen, _ = SP.paint(SP.from_corpus(picks, corp, pose="p1"),
                                  TF, TL, jib_t)
    macc = (acc[mj] * mw[..., None]).sum(1); mwi = (wsum[mj] * mw).sum(1)
    ms = (seen[mj] * mw).sum(1)
    acc[~sail] += macc[~sail]; wsum[~sail] += mwi[~sail]
    seen[~sail] = seen[~sail] + ms[~sail].astype(np.int32)
    cov = wsum > 0
    tex = np.zeros((len(TF), 3), np.float32)
    tex[cov] = acc[cov] / wsum[cov, None]
    return tex, seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--solves", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--min-hull", type=float, default=0.65)
    ap.add_argument("--min-scale", type=float, default=15.0)
    ap.add_argument("--min-conc", type=float, default=0.5)
    ap.add_argument("--max-surf", type=float, default=1e9)
    ap.add_argument("--min-boats", type=int, default=20)
    ap.add_argument("--cls", default="cfj")
    ap.add_argument("--out-prefix", required=True)
    a = ap.parse_args()

    FM.set_class(a.cls)
    TF, TL = SP.texels()
    gi = np.zeros(len(TF), np.int8)
    for k, key in enumerate(SP.GROUPS):
        lo, hi = FM.G[key]
        gi[(TF[:, 0] >= lo) & (TF[:, 0] < hi)] = k
    jib_t = gi == SP.GROUPS.index("jib")
    sail = np.isin(gi, [SP.GROUPS.index("mainsail"), SP.GROUPS.index("jib")])
    pos = (FM.V0[TF] * TL[..., None]).sum(1)
    mj, mw = SP.mirror_resample(pos)

    corp = {(int(c["win"]), int(c["frame"]), int(c["obj"])): c
            for c in pickle.load(open(a.corpus, "rb"))}
    sol = load_solves(a.solves)
    print(f"{len(sol)} poses, {len(corp)} corpus crops")

    R = [o for o in pickle.load(open(a.ids, "rb")) if o.get("hue") is not None]
    for o in R:
        o["band"] = classify(o)

    groups, rej = {}, dict(band=0, nopose=0, hull=0, scale=0, conc=0, surf=0)
    for o in R:
        if o["band"] in SKIP:
            rej["band"] += 1; continue
        if o.get("conc", 1.0) < a.min_conc:
            rej["conc"] += 1; continue
        key = tuple(int(v) for v in o["key"])
        got = sol.get(key)
        if got is None or key not in corp:
            rej["nopose"] += 1; continue
        p, r, extra = got
        if float(extra.get("hull", extra.get("hull_iou", 1.0))) < a.min_hull:
            rej["hull"] += 1; continue
        if p[4] < a.min_scale:
            rej["scale"] += 1; continue
        if r > a.max_surf:
            rej["surf"] += 1; continue
        groups.setdefault(o["band"], []).append(
            dict(win=key[0], frame=key[1], obj=key[2], p1=p, goose=False,
                 key=key))
    print("rejected: " + ", ".join(f"{k} {v}" for k, v in rej.items() if v))

    for name in sorted(groups, key=lambda k: -len(groups[k])):
        picks = groups[name]
        if len(picks) < a.min_boats:
            print(f"  {name:8s} only {len(picks)} boats -- skipped, a texture "
                  f"from that few is mostly one boat")
            continue
        wins = sorted({p["win"] for p in picks})
        # deterministic window split, so the halves are reproducible and a
        # boat's near-duplicate neighbours stay on the same side as the boat
        rng = np.random.default_rng(7)
        order = rng.permutation(len(wins))
        half = {wins[i]: ("A" if j < len(wins) / 2 else "B")
                for j, i in enumerate(order)}
        parts = {"A": [p for p in picks if half[p["win"]] == "A"],
                 "B": [p for p in picks if half[p["win"]] == "B"],
                 "full": picks}
        for tag, pk in parts.items():
            if not pk:
                continue
            tex, seen = build(pk, corp, TF, TL, jib_t, sail, mj, mw, gi)
            cov = seen > 0
            out = f"{a.out_prefix}{name}_{tag}.pkl"
            pickle.dump(dict(TF=TF, TL=TL, tex=tex, seen=seen, gi=gi,
                             n=len(pk), colour=name, half=tag,
                             # the contributor list the old textures lacked,
                             # so a later scorer can prove it is not scoring a
                             # boat against its own paint
                             keys=[p["key"] for p in pk],
                             wins=sorted({p["win"] for p in pk})),
                        open(out, "wb"))
            sm = cov & sail
            print(f"  {name:8s} {tag:4s} {len(pk):4d} boats  "
                  f"{len(set(p['win'] for p in pk)):3d} windows  "
                  f"{cov.sum():6d} texels ({sm.sum():5d} sail)  "
                  f"median {np.median(seen[cov]):4.0f} views -> {out}")


if __name__ == "__main__":
    main()
