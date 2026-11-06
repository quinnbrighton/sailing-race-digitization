"""Re-solve the approved FJ boats on the current mesh, for the mast fit.

The stored approved poses were all fitted with a c420 hull and mast (the class
leak), so measuring a mast correction against them would attribute that error
to the spar. The poses have to be re-solved on the corrected geometry first,
and then the mast fit repeated -- alternating, because each depends on the
other.

Seeded from the stored pose so this is a refinement, not a fresh search: the
geometry change is small (the projected masthead moved 0.4 px when the leak was
fixed) and a fresh search would introduce its own variance into a measurement
of a few pixels.
"""
from __future__ import annotations

import argparse
import pickle

import numpy as np

import fit_mesh_to_mask as FM
import part_seg as PS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--cls", default="cfj")
    ap.add_argument("--only", default="",
                    help="pickle of boats to do (masttip.pkl); its `row` field "
                         "picks which approved rows matter here")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--corpus", required=True,
                    help="fresh_final.pkl: the approved rows carry no "
                         "pose-independent part priors (their `pr` is the "
                         "stored pose's own render and `h`/`s` are scalars), "
                         "so hull_u8/sail_u8 are joined in from here by "
                         "(window, frame, obj). Segmenting from the stored "
                         "pose's silhouette instead makes the target favour "
                         "that pose and any re-solve lose by construction.")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    FM.set_class(a.cls)
    rows = pickle.load(open(a.rows, "rb"))
    corp = pickle.load(open(a.corpus, "rb"))
    by = {}
    for c in corp:
        by[(int(c["win"]), int(c["frame"]), int(c["obj"]))] = c
    want = list(range(len(rows)))
    if a.only:
        want = sorted({int(d["row"]) for d in pickle.load(open(a.only, "rb"))})
    if a.workers > 1:
        want = want[a.index::a.workers]
    print(f"{len(want)} approved boats to re-solve on the {FM.CLS} mesh "
          f"(worker {a.index+1}/{a.workers})", flush=True)

    out = {}
    for n in want:
        r = rows[n]
        boat = r["b"]["boat"] & ~r["ig"]
        if boat.sum() < 200:
            continue
        shp = boat.shape
        p0 = np.asarray(r["p"], float)
        key = (int(r["b"].get("win", -1)), int(r["b"]["frame"]),
               int(r["b"]["obj"]))
        c = by.get(key)
        if c is None or tuple(c["shape"]) != shp:
            continue
        hull = c["hull_u8"].astype(np.float32) / 255.0
        sail = c["sail_u8"].astype(np.float32) / 255.0
        seg = PS.segment_boat(boat, hull, sail, None)
        oh, os_, ig = (seg["label"] == 0), (seg["label"] == 1), seg["ignore"]
        if oh.sum() < 60 or os_.sum() < 60:
            continue
        p, sc = FM.fit_seeded(boat, p0, obs_hull=oh, obs_sail=os_,
                              obs_any=boat, ignore=ig)
        pr0 = FM.silhouette_parts(p0, shp, exact=True, split=True)
        pr = FM.silhouette_parts(p, shp, exact=True, split=True)
        out[n] = dict(p=p.astype(np.float32), score=float(sc),
                      hull_iou=float(FM.iou(pr["hull"], oh, ig)),
                      sail_iou=float(FM.iou(pr["sail"], os_, ig)),
                      old_hull_iou=float(FM.iou(pr0["hull"], oh, ig)),
                      old_sail_iou=float(FM.iou(pr0["sail"], os_, ig)))
    pickle.dump(out, open(a.out, "wb"))
    if out:
        h = np.array([v["hull_iou"] for v in out.values()])
        ho = np.array([v["old_hull_iou"] for v in out.values()])
        s = np.array([v["sail_iou"] for v in out.values()])
        so = np.array([v["old_sail_iou"] for v in out.values()])
        print(f"{len(out)} re-solved; hull IoU {ho.mean():.4f} -> {h.mean():.4f} "
              f"({int((h>ho).sum())}/{len(h)} better)")
        print(f"               sail IoU {so.mean():.4f} -> {s.mean():.4f} "
              f"({int((s>so).sum())}/{len(s)} better)")
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
