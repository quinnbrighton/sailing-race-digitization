"""Build a texture by ALIGNING each addition to a template splat first.

Painting from whatever passes a fit-quality gate lets small errors accumulate:
a pose that is two pixels out smears its boat across texels that belong to its
neighbours, and in a group of forty that is enough to wash the group out. So
every candidate is first refit against the main splat by render-and-compare,
and then admitted only if what is left disagrees with the template by very
little.

The acceptance residual is measured on the HULL and the lower sail only. Those
are white on every boat in the fleet, so disagreement there is error. The
masthead is deliberately excluded: that is where a green boat is supposed to
differ from a magenta one, and scoring it would reject precisely the boats
whose colour the group exists to capture.
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle

import cv2
import numpy as np
from scipy.optimize import minimize

import fit_mesh_to_mask as FM
import splat_mesh as SP
import splat_score as SS
from colour_from_heat import classify
from refine_corpus import BOUNDS, apply

SKIP = {"yellow", "orange", "none"}


def neutral_mask(TF, TL, gi):
    """Texels that are white on every boat: hull, rudder, and sail below the
    top third of the rig, where no fleet marking sits."""
    pos = (FM.V0[TF] * TL[..., None]).sum(1)
    z = pos[:, 2]
    sail = np.isin(gi, [SP.GROUPS.index("mainsail"), SP.GROUPS.index("jib")])
    zlo, zhi = z[sail].min(), z[sail].max()
    low_sail = sail & (z < zlo + 0.62 * (zhi - zlo))
    hull = np.isin(gi, [SP.GROUPS.index("hull"), SP.GROUPS.index("rudder")])
    return hull | low_sail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--solves", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--min-hull", type=float, default=0.60)
    ap.add_argument("--min-scale", type=float, default=15.0)
    ap.add_argument("--max-scale", type=float, default=90.0)
    ap.add_argument("--max-move", type=float, default=3.0)
    ap.add_argument("--cls", default="cfj")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    FM.set_class(a.cls)
    T = pickle.load(open(a.template, "rb"))
    TF, TL, tex = T["TF"], T["TL"], T["tex"].astype(np.float32)
    gi, cov = T["gi"], T["seen"] > 0
    neutral = neutral_mask(TF, TL, gi) & cov
    print(f"template: {cov.sum()} texels, {neutral.sum()} of them colour-neutral",
          flush=True)

    corp = {(int(c["win"]), int(c["frame"]), int(c["obj"])): c
            for c in pickle.load(open(a.corpus, "rb"))}
    sol = {}
    for fp in sorted(glob.glob(a.solves)):
        for s in pickle.load(open(fp, "rb")):
            sol[(int(s["win"]), int(s["frame"]), int(s["obj"]))] = s
    R = [o for o in pickle.load(open(a.ids, "rb")) if o.get("hue") is not None]
    cand = []
    for o in R:
        o["band"] = classify(o)
        s = sol.get(o["key"])
        if o["band"] in SKIP or s is None:
            continue
        p = np.asarray(s["p"], float)
        if (float(s.get("hull_iou", 0.0)) < a.min_hull
                or not (a.min_scale <= p[4] <= a.max_scale)):
            continue
        cand.append((o, p))
    if a.workers > 1:
        cand = cand[a.index::a.workers]
    print(f"{len(cand)} candidates in this shard", flush=True)

    out = []
    if os.path.exists(a.out):
        try:
            out = pickle.load(open(a.out, "rb"))
        except Exception:
            out = []
    done = {tuple(r["key"]) for r in out}

    for o, p0 in cand:
        if tuple(o["key"]) in done:
            continue
        c = corp.get(o["key"])
        if c is None:
            continue
        shp = tuple(int(v) for v in c["shape"]); npx = int(np.prod(shp))
        boat = np.unpackbits(c["boat"])[:npx].reshape(shp).astype(bool)
        boat &= ~np.unpackbits(c["ign"])[:npx].reshape(shp).astype(bool)
        img = cv2.imdecode(np.frombuffer(c["jpg"], np.uint8), cv2.IMREAD_COLOR)
        if img is None or boat.sum() < 300:
            continue
        if img.shape[:2] != shp:
            img = cv2.resize(img, (shp[1], shp[0]))
        imf = img.astype(np.float32)
        med = np.median(imf[boat], axis=0)
        imf = imf * (128.0 / np.maximum(med, 1.0))[None, None, :]

        def cost(z):
            ren, hit = SS.render(tex, cov, TF, TL, apply(p0, z), shp)
            m = hit | boat
            if m.sum() < 200:
                return 1e3
            dif = np.abs(ren - imf).mean(2)
            dif[~hit & boat] = np.abs(imf[~hit & boat] - 128.0).mean(1)
            dif[hit & ~boat] = np.abs(ren[hit & ~boat] - 128.0).mean(1)
            return float(dif[m].mean())

        r_ = minimize(cost, np.zeros(5), method="Powell", bounds=BOUNDS,
                      options=dict(maxfev=300, xtol=0.05, ftol=0.01))
        p1 = apply(p0, r_.x)

        # What is left on the colour-neutral surface after aligning.
        u, v, d, _ = FM.project_full(p1)
        zb = SP.zbuffer(p1, shp)
        tu = (u[TF] * TL).sum(1); tv = (v[TF] * TL).sum(1); tz = (d[TF] * TL).sum(1)
        xi = np.round(tu).astype(int); yi = np.round(tv).astype(int)
        ok = (xi >= 0) & (xi < shp[1]) & (yi >= 0) & (yi < shp[0])
        vis = np.zeros(len(TF), bool)
        vis[ok] = tz[ok] <= zb[yi[ok], xi[ok]] + 0.06
        vis &= ok & boat[np.clip(yi, 0, shp[0] - 1), np.clip(xi, 0, shp[1] - 1)]
        m = vis & neutral
        col = SP.sample(imf, tu, tv)
        err = (float(np.abs(col[m] - tex[m]).mean()) if m.sum() > 150
               else float("inf"))
        out.append(dict(key=o["key"], band=o["band"], p0=p0, p1=p1,
                        res0=float(cost(np.zeros(5))), res1=float(r_.fun),
                        move=float(np.hypot(r_.x[0], r_.x[1])),
                        neutral_err=err, n_neutral=int(m.sum()),
                        scale=float(p1[4])))
        if len(out) % 20 == 0:
            pickle.dump(out, open(a.out, "wb"))
            print(f"  {len(out)} aligned", flush=True)

    pickle.dump(out, open(a.out, "wb"))
    e = np.array([r["neutral_err"] for r in out if np.isfinite(r["neutral_err"])])
    if len(e):
        print(f"shard done: {len(out)} aligned; neutral-surface error "
              f"median {np.median(e):.1f}, 25th {np.percentile(e, 25):.1f}",
              flush=True)


if __name__ == "__main__":
    main()
