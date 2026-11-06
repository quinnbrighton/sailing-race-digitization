"""Apply CNN headings to every harvested solve and write corrected poses.

The silhouette fit supplies geometry (position, scale, heel); the CNN supplies
fore-aft direction, which the silhouette provably cannot see -- forcing the
CNN's orientation flips the boat end-for-end for 0.6% of IoU, so both
orientations fit the pixels equally well.

A pose is corrected by adding pi to yaw when the fit's projected bow points
away from the CNN's. That is exact, not a re-fit: the two orientations are the
same solve seen end-for-end, so the rest of the pose is unchanged.
"""
from __future__ import annotations

import argparse, pickle
import numpy as np

import fit_mesh_to_mask as FM
import build_boat_mesh as BM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headings", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    recs = pickle.load(open(a.headings, "rb"))
    _, _, _, K0, _ = BM.build()

    def fit_bow(p):
        ux, vy = FM.project_points(p, [K0["stern"], K0["bow"]])
        v = np.array([ux[1] - ux[0], vy[1] - vy[0]])
        return v / max(np.linalg.norm(v), 1e-9)

    out, flipped, kept, skipped = [], 0, 0, 0
    for r in recs:
        if r.get("cnn_yaw") is None or "p" not in r:
            out.append(dict(r, p_corrected=r.get("p"), source="fit-only"))
            skipped += 1
            continue
        p = np.asarray(r["p"], float).copy()
        cv = np.array([np.cos(np.radians(r["cnn_yaw"])),
                       np.sin(np.radians(r["cnn_yaw"]))])
        if float(fit_bow(p) @ cv) < 0:
            p[0] = (p[0] + np.pi)          # same solve, seen end-for-end
            flipped += 1
        else:
            kept += 1
        bow = fit_bow(p)
        out.append(dict(r, p_corrected=p, source="cnn-heading",
                        bow_img_deg=float(np.degrees(np.arctan2(bow[1], bow[0])) % 360)))
    pickle.dump(out, open(a.out, "wb"))
    n = flipped + kept
    print(f"{len(recs)} solves: {n} corrected by CNN heading, {skipped} left as-is")
    print(f"  orientation flipped: {flipped} ({100*flipped/max(n,1):.1f}%)")
    print(f"  orientation kept:    {kept} ({100*kept/max(n,1):.1f}%)")
    sc = np.array([r["score"] for r in recs if r.get("cnn_yaw") is not None])
    fl = np.array([float(fit_bow(np.asarray(r["p"], float)) @
                   np.array([np.cos(np.radians(r["cnn_yaw"])),
                             np.sin(np.radians(r["cnn_yaw"]))])) < 0
                   for r in recs if r.get("cnn_yaw") is not None])
    for lo, hi, nm in ((0, 0.6, "poor <0.6"), (0.6, 0.75, "ok 0.6-0.75"),
                       (0.75, 2, "good >0.75")):
        m = (sc >= lo) & (sc < hi)
        if m.sum():
            print(f"  {nm:12s} n={int(m.sum()):5d}  flipped {100*fl[m].mean():5.1f}%")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
