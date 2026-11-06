"""Bin the re-solved boats by heading and build an approval batch.

Selection is deliberately two-tier:
  AGREE  -- the silhouette objective and the CNN independently chose the same
            orientation. These are the confident ones.
  DISAGREE -- the two differ. These are the HARD cases (edge-on, distant,
            ambiguous rig) and they are included on purpose: a training set
            made only of agreements would be easier than reality and would
            teach the next CNN nothing about the regime where it fails.

Heading bins keep the next round balanced, which is the single thing that
made the current CNN work.
"""
from __future__ import annotations

import argparse, glob, pickle
import numpy as np
import cv2

import fit_mesh_to_mask as FM


def rehydrate(r):
    img = cv2.imdecode(np.frombuffer(r["jpg"], np.uint8), cv2.IMREAD_COLOR)
    shp = tuple(r["shape"]); n = int(np.prod(shp))
    if img is None or img.shape[:2] != shp:
        return None
    boat = np.unpackbits(r["boat"])[:n].reshape(shp).astype(bool)
    ign = np.unpackbits(r["ign"])[:n].reshape(shp).astype(bool)
    p = np.asarray(r["p"], float)
    pr = FM.silhouette_parts(p, shp, exact=True, split=True)
    return dict(b=dict(frame=int(r["frame"]), obj=int(r["obj"]), img=img,
                       boat=boat, box=r["box"], win=int(r["win"]), t=float(r["t"])),
                p=p, sc=float(r["score"]), pr=pr, ig=ign,
                a=float(r["cover"]), h=float(r["hull_iou"]), s=float(r["sail_iou"]),
                agree=bool(r["agree"]), yaw=float(r["bow_deg"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin-deg", type=float, default=30.0)
    ap.add_argument("--agree-per-bin", type=int, default=12)
    ap.add_argument("--disagree-per-bin", type=int, default=4)
    ap.add_argument("--min-hull", type=float, default=0.55)
    a = ap.parse_args()

    recs = []
    for f in sorted(glob.glob(a.parts + "/*.pkl")):
        try:
            recs.extend(pickle.load(open(f, "rb")))
        except Exception:
            continue
    if not recs:
        print("no records"); return
    yaw = np.array([r["bow_deg"] for r in recs])
    ag = np.array([r["agree"] for r in recs])
    hl = np.array([r["hull_iou"] for r in recs])
    t = np.array([r["t"] for r in recs])
    nb = int(round(360 / a.bin_deg))
    b = (yaw // a.bin_deg).astype(int) % nb
    print(f"{len(recs)} solves from {len({r['win'] for r in recs})} windows, "
          f"{t.min()/60:.0f}-{t.max()/60:.0f} min of race")
    print(f"agreement {100*ag.mean():.0f}%   hull>={a.min_hull}: {int((hl>=a.min_hull).sum())}")
    print(f"\nbin        agree  disagree   take")
    pick = []
    for k in range(nb):
        m = (b == k) & (hl >= a.min_hull)
        ia = np.where(m & ag)[0]
        idd = np.where(m & ~ag)[0]
        ta = ia[np.argsort(-hl[ia])][:a.agree_per_bin]
        td = idd[np.argsort(-hl[idd])][:a.disagree_per_bin]
        pick.extend(ta.tolist() + td.tolist())
        print(f"  {k*a.bin_deg:3.0f}-{(k+1)*a.bin_deg:3.0f}  {len(ia):6d} {len(idd):9d}  "
              f"{len(ta)}+{len(td)}")
    rows, bad = [], 0
    for i in pick:
        row = rehydrate(recs[i])
        if row is None:
            bad += 1
        else:
            rows.append(row)
    rows.sort(key=lambda r: (not r["agree"], -r["h"]))   # agreeing first, best first
    pickle.dump(rows, open(a.out, "wb"))
    na = sum(r["agree"] for r in rows)
    print(f"\nwrote {len(rows)} rows ({na} agree, {len(rows)-na} disagree) -> {a.out}")
    h = np.array([r["h"] for r in rows])
    print(f"selected hull IoU mean {h.mean():.3f}")


if __name__ == "__main__":
    main()
