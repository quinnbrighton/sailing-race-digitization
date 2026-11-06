"""Turn the overnight harvest into a heading-balanced batch to approve.

The approved training set so far clusters into a few narrow heading bands,
which is why the canonical-surface network learned a directional prior it
could not be talked out of. This bins the harvest by solved heading and takes
the best fits from EACH bin, so what reaches the approval tool is balanced by
construction rather than by whatever the camera happened to favour.

Records are stored compactly (JPEG + packed bits); the part masks the
approval UI draws are recomputed from the pose, which is cheap.
"""
from __future__ import annotations

import argparse, glob, json, pickle, re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import fit_mesh_to_mask as FM


def load_all(spec):
    """spec: comma-separated "dir" or "dir:win_offset" entries.

    Window ids restart at 0 in every harvest run, so two shard directories
    pooled as-is would hand the approval tool duplicate w*_f*_obj* keys and
    silently collapse labels onto one another -- the bug that cost a whole
    labelling pass. The offset keeps each run's ids disjoint, and must stay
    fixed once anything has been labelled under it.
    """
    recs = []
    for part in spec.split(","):
        d, _, off = part.partition(":")
        off = int(off or 0)
        got = 0
        for f in sorted(glob.glob(str(Path(d.strip()) / "*.pkl"))):
            try:
                rs = pickle.load(open(f, "rb"))
            except Exception:
                continue                   # a half-written shard must not stop us
            for r in rs:
                r["win"] = int(r["win"]) + off
            recs.extend(rs); got += len(rs)
        print(f"  {d.strip()}: {got} solves (win offset {off:+d})")
    return recs


def load_done(spec):
    """(win, frame, obj) triples that already carry a human verdict."""
    done = set()
    for f in (spec or "").split(","):
        f = f.strip()
        if not f:
            continue
        for k in json.load(open(f)):
            m = re.match(r"w(\d+)_f(\d+)_obj(\d+)$", k)
            if m:
                done.add(tuple(int(g) for g in m.groups()))
    return done


def rehydrate(r):
    """Compact record -> the row shape approve_fits.py and the sheets expect."""
    img = cv2.imdecode(np.frombuffer(r["jpg"], np.uint8), cv2.IMREAD_COLOR)
    shp = tuple(r["shape"])
    n = int(np.prod(shp))
    boat = np.unpackbits(r["boat"])[:n].reshape(shp).astype(bool)
    ign = np.unpackbits(r["ign"])[:n].reshape(shp).astype(bool)
    if img is None or img.shape[:2] != shp:
        return None
    p = r["p"].astype(float)
    pr = FM.silhouette_parts(p, shp, exact=True, split=True)
    return dict(b=dict(frame=int(r["frame"]), obj=int(r["obj"]), img=img,
                       boat=boat, box=r["box"], win=int(r["win"]), t=float(r["t"])),
                p=p, sc=float(r["score"]), pr=pr, ig=ign,
                a=float(r["iou"]), h=float(r["hull_iou"]), s=float(r["sail_iou"]),
                near_heldout=bool(r["near_heldout"]), yaw=float(r["yaw"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin-deg", type=float, default=15.0)
    ap.add_argument("--per-bin", type=int, default=15)
    ap.add_argument("--min-score", type=float, default=0.70)
    ap.add_argument("--exclude", default="",
                    help="comma-separated approval JSONs whose fits to skip")
    a = ap.parse_args()

    recs = load_all(a.shards)
    if not recs:
        print("no records"); return
    done = load_done(a.exclude)
    if done:
        keep = [r for r in recs
                if (int(r["win"]), int(r["frame"]), int(r["obj"])) not in done]
        print(f"excluded {len(recs) - len(keep)} already-labelled fits "
              f"({len(done)} verdicts on file)")
        recs = keep
    yaw = np.array([r["yaw"] for r in recs])
    sc = np.array([r["score"] for r in recs])
    nh = np.array([r["near_heldout"] for r in recs])
    nb = int(round(360 / a.bin_deg))
    b = (yaw // a.bin_deg).astype(int) % nb

    print(f"{len(recs)} solves from {len({r['win'] for r in recs})} windows, "
          f"spanning {min(r['t'] for r in recs)/60:.0f}-{max(r['t'] for r in recs)/60:.0f} min "
          f"of the race")
    print(f"near_heldout (NCC>=0.92 vs the 60 pool-eval frames): "
          f"{int(nh.sum())}/{len(nh)} = {100*nh.mean():.2f}%")
    print(f"objective: mean {sc.mean():.3f}, >= {a.min_score}: {int((sc>=a.min_score).sum())}")
    print(f"\nheading histogram ({a.bin_deg:.0f} deg bins, * = selected):")
    pick = []
    for k in range(nb):
        idx = np.where((b == k) & (sc >= a.min_score))[0]
        allk = int((b == k).sum())
        take = idx[np.argsort(-sc[idx])][:a.per_bin]
        pick.extend(take.tolist())
        bar = "#" * min(int(allk / max(len(recs) / 120, 1)), 60)
        print(f"  {k*a.bin_deg:5.0f}-{(k+1)*a.bin_deg:5.0f}  n={allk:5d}  "
              f"good={len(idx):4d}  take={len(take):3d}  {bar}")
    print(f"\nselected {len(pick)} fits across {sum(1 for k in range(nb) if (b==k).any())} bins")

    rows, bad = [], 0
    for i in pick:
        row = rehydrate(recs[i])
        if row is None:
            bad += 1
        else:
            rows.append(row)
    rows.sort(key=lambda r: -r["sc"])
    pickle.dump(rows, open(a.out, "wb"))
    print(f"wrote {len(rows)} rows -> {a.out}" + (f"  ({bad} unreadable)" if bad else ""))
    hs = np.array([r["h"] for r in rows]); ss = np.array([r["s"] for r in rows])
    print(f"selected quality: hull {hs.mean():.3f}, sail {ss.mean():.3f}, "
          f"both>=thresh {int(((hs>=0.75)&(ss>=0.65)).sum())}")


if __name__ == "__main__":
    main()
