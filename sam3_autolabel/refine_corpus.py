"""Photometric refinement over the FJ corpus, sharded and resumable.

The texture is built once from the best keypoint fits and then applied to
boats that had no part in painting it. Nothing here reads a label: the pose
moves only to reduce the difference between the rendered boat and the pixels,
inside bounds the size of a decent fit's error.

The guard is the silhouette. A refinement that improves the photometric
residual while collapsing hull IoU has found a wrong basin, not a better pose,
so both are recorded for every boat.
"""
from __future__ import annotations

import argparse
import os
import glob
import pickle

import cv2
import numpy as np
from scipy.optimize import minimize

import fit_mesh_to_mask as FM
import part_seg as PS
import splat_mesh as SP
import splat_score as SS

BOUNDS = [(-6, 6), (-6, 6), (-3.5, 3.5), (-3.5, 3.5), (-1.0, 1.0)]


def apply(p0, z):
    p = np.asarray(p0, float).copy()
    p[5] += z[0]; p[6] += z[1]; p[0] += z[2] / 20.0
    p[2] += z[3] / 20.0; p[4] *= 1.0 + z[4] / 20.0
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solves", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tex", required=True)
    ap.add_argument("--cls", default="cfj")
    ap.add_argument("--maxfev", type=int, default=300)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-hull", type=float, default=0.0,
                    help="only refine fits that already score this well; the "
                         "residual polishes a good pose and searches from a "
                         "bad one")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    FM.set_class(a.cls)
    T = pickle.load(open(a.tex, "rb"))
    TF, TL, tex = T["TF"], T["TL"], T["tex"].astype(np.float32)
    cov = T["seen"] > 0

    corp = pickle.load(open(a.corpus, "rb"))
    by = {(int(c["win"]), int(c["frame"]), int(c["obj"])): c for c in corp}
    sol = []
    for fp in sorted(glob.glob(a.solves)):
        sol.extend(pickle.load(open(fp, "rb")))
    sol = [s for s in sol if s.get("cls", a.cls) == a.cls
           and float(s.get("hull_iou", 1.0)) >= a.min_hull]
    sol = sol[a.index::a.workers] if a.workers > 1 else sol
    if a.limit:
        sol = sol[:a.limit]

    done, out = set(), []
    if os.path.exists(a.out):                     # resumable: the reaper is real
        try:
            out = pickle.load(open(a.out, "rb"))
            done = {(o["win"], o["frame"], o["obj"]) for o in out}
        except Exception:
            out = []
    print(f"{len(sol)} {a.cls} boats in this shard, {len(done)} already done",
          flush=True)

    for n, s in enumerate(sol):
        key = (int(s["win"]), int(s["frame"]), int(s["obj"]))
        if key in done:
            continue
        c = by.get(key)
        if c is None:
            continue
        img = cv2.imdecode(np.frombuffer(c["jpg"], np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        shp = tuple(int(x) for x in c["shape"])
        npx = int(np.prod(shp))
        boat = np.unpackbits(c["boat"])[:npx].reshape(shp).astype(bool)
        ign = np.unpackbits(c["ign"])[:npx].reshape(shp).astype(bool)
        boat = boat & ~ign
        if img.shape[:2] != shp:
            img = cv2.resize(img, (shp[1], shp[0]))
        if boat.sum() < 300:
            continue
        img = img.astype(np.float32)
        img *= 128.0 / max(float(np.median(img[boat])), 1.0)
        p0 = np.asarray(s["p"], float)

        def cost(z):
            ren, hit = SS.render(tex, cov, TF, TL, apply(p0, z), shp)
            m = hit | boat
            if m.sum() < 200:
                return 1e3
            dif = np.abs(ren - img).mean(2)
            dif[~hit & boat] = np.abs(img[~hit & boat] - 128.0).mean(1)
            dif[hit & ~boat] = np.abs(ren[hit & ~boat] - 128.0).mean(1)
            return float(dif[m].mean())

        r_ = minimize(cost, np.zeros(5), method="Powell", bounds=BOUNDS,
                      options=dict(maxfev=a.maxfev, xtol=0.05, ftol=0.01))
        p1 = apply(p0, r_.x)
        hu = np.unpackbits(c["hull_u8"])[:npx].reshape(shp).astype(np.float32) \
            if c["hull_u8"].ndim == 1 else c["hull_u8"].astype(np.float32) / 255.
        su = np.unpackbits(c["sail_u8"])[:npx].reshape(shp).astype(np.float32) \
            if c["sail_u8"].ndim == 1 else c["sail_u8"].astype(np.float32) / 255.
        seg = PS.segment_boat(boat, hu, su, None)
        oh, os_, ig = (seg["label"] == 0), (seg["label"] == 1), seg["ignore"]
        rec = dict(win=key[0], frame=key[1], obj=key[2], idx=int(s.get("idx", -1)),
                   res0=float(cost(np.zeros(5))), res1=float(r_.fun),
                   z=np.asarray(r_.x, float), p0=p0.copy(), p1=p1)
        for tag, p in (("0", p0), ("1", p1)):
            pr = FM.silhouette_parts(p, shp, exact=True, split=True)
            rec[f"hull{tag}"] = float(FM.iou(pr["hull"], oh, ig))
            rec[f"sail{tag}"] = float(FM.iou(pr["sail"], os_, ig))
        out.append(rec)
        if len(out) % 20 == 0:
            pickle.dump(out, open(a.out, "wb"))
            print(f"  {len(out)} done (shard item {n+1}/{len(sol)})", flush=True)

    pickle.dump(out, open(a.out, "wb"))
    r0 = np.array([o["res0"] for o in out]); r1 = np.array([o["res1"] for o in out])
    h0 = np.array([o["hull0"] for o in out]); h1 = np.array([o["hull1"] for o in out])
    print(f"shard done: {len(out)} boats  residual {r0.mean():.2f} -> {r1.mean():.2f}"
          f"   hull IoU {h0.mean():.4f} -> {h1.mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
