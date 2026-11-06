"""RANSAC correspondence matching between the rectified mainsails.

The charts are already in one shared material frame, so if the sail were a
flat plane and every fit exact, the map between any two charts would be the
IDENTITY. It is not, and what is left over is what we are after.

Two things are measured, in this order:

1. Does the sail have real correspondence at all? The hull does not -- its
   SIFT keypoints recur but are position-blind. The sail carries printed
   numerals, a logo and stripes, so it should. Inlier counts answer this.

2. What survives a planar model? RANSAC fits an affine between charts and
   calls the rest outliers; but camber is not noise, it is a QUADRATIC in
   the chord coordinate, so it cannot be absorbed by an affine and shows up
   as structured residual. Structure, not size, is the signal: random fit
   error has no preferred shape.

Front and back views are matched separately. SIFT is not mirror invariant
and a back view reads the printing reversed, so cross-side matches would
fail for a reason that has nothing to do with geometry.
"""
from __future__ import annotations

import argparse
import json
import itertools

import cv2
import numpy as np


def feats(im, mk, nfeat=1200):
    sift = cv2.SIFT_create(nfeatures=nfeat, contrastThreshold=0.015)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    kp, de = sift.detectAndCompute(g, mk.astype(np.uint8)*255)
    return kp, de


def match(d1, d2, ratio=0.75):
    if d1 is None or d2 is None or len(d1) < 2 or len(d2) < 2:
        return []
    bf = cv2.BFMatcher(cv2.NORM_L2)
    out = []
    for m, n in bf.knnMatch(d1, d2, k=2):
        if m.distance < ratio * n.distance:
            out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ratio", type=float, default=0.75)
    ap.add_argument("--thresh", type=float, default=4.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    M = json.load(open(f"{a.root}/meta.json"))
    views = M["views"]; px = M["px"]
    U0, U1, V0, V1 = M["bounds"]
    mpp_u = (U1-U0)/px; mpp_v = (V1-V0)/px

    data = []
    for v in views:
        im = cv2.imread(f"{a.root}/img/{v['i']}.jpg")
        mk = im.sum(2) > 60
        mk = cv2.erode(mk.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        kp, de = feats(im, mk)
        data.append(dict(v=v, im=im, mk=mk, kp=kp, de=de))
        print(f"  {tuple(v['key'])}: {len(kp)} keypoints "
              f"({'back' if v['back'] else 'front'}, {v['theta']:.0f} deg)",
              flush=True)

    print(f"\n{'pair':34} {'side':>6} {'raw':>5} {'inl':>5} {'rate':>6} "
          f"{'resid px':>9} {'dtheta':>7}")
    rows = []
    for i, j in itertools.combinations(range(len(data)), 2):
        A, B = data[i], data[j]
        same = A["v"]["back"] == B["v"]["back"]
        ms = match(A["de"], B["de"], a.ratio)
        if len(ms) < 6:
            rows.append(dict(i=i, j=j, same=same, raw=len(ms), inl=0))
            continue
        p1 = np.float32([A["kp"][m.queryIdx].pt for m in ms])
        p2 = np.float32([B["kp"][m.trainIdx].pt for m in ms])
        Mx, inl = cv2.estimateAffine2D(p1, p2, method=cv2.RANSAC,
                                       ransacReprojThreshold=a.thresh,
                                       maxIters=5000, confidence=0.995)
        if Mx is None or inl is None:
            rows.append(dict(i=i, j=j, same=same, raw=len(ms), inl=0))
            continue
        inl = inl.ravel().astype(bool)
        pr = (Mx[:, :2] @ p1.T).T + Mx[:, 2]
        res = np.linalg.norm(pr - p2, axis=1)
        dth = abs(A["v"]["theta"] - B["v"]["theta"])
        r = dict(i=i, j=j, same=same, raw=len(ms), inl=int(inl.sum()),
                 resid=float(np.median(res[inl])) if inl.any() else np.nan,
                 dtheta=dth, p1=p1[inl], p2=p2[inl], M=Mx)
        rows.append(r)
        if inl.sum() >= 8:
            print(f"{str(tuple(A['v']['key']))[:16]:16}->"
                  f"{str(tuple(B['v']['key']))[:16]:16} "
                  f"{'same' if same else 'cross':>6} {len(ms):5d} "
                  f"{int(inl.sum()):5d} {inl.mean()*100:5.0f}% "
                  f"{r['resid']:9.2f} {dth:6.0f}d")

    good = [r for r in rows if r.get("inl", 0) >= 8]
    same = [r for r in good if r["same"]]
    cross = [r for r in good if not r["same"]]
    print(f"\n{len(good)} of {len(rows)} pairs matched (>=8 inliers)")
    print(f"  same-side pairs:  {len(same)}  "
          f"median inliers {np.median([r['inl'] for r in same]):.0f}"
          if same else "  same-side pairs: none")
    print(f"  cross-side pairs: {len(cross)}  "
          f"median inliers {np.median([r['inl'] for r in cross]):.0f}"
          if cross else "  cross-side pairs: none  <- SIFT is not mirror "
                        "invariant, as expected")

    if same:
        # the test: does the leftover after an affine have QUADRATIC
        # structure in the chord coordinate, as camber must?
        print("\nresidual structure after the affine (camber is quadratic "
              "in chord):")
        q, lin = [], []
        for r in same:
            if len(r["p1"]) < 12:
                continue
            pr = (r["M"][:, :2] @ r["p1"].T).T + r["M"][:, 2]
            d = pr - r["p2"]
            x = (r["p1"][:, 0] - px/2) / (px/2)
            for k in (0, 1):
                c2, c1, c0 = np.polyfit(x, d[:, k], 2)
                base = np.std(d[:, k])
                fit = np.std(d[:, k] - np.polyval([c2, c1, c0], x))
                if k == 0:
                    q.append(abs(c2)); lin.append(base)
        if q:
            print(f"  quadratic coefficient |c2|: median {np.median(q):.2f} px "
                  f"over {len(q)} pairs")
            print(f"  residual spread:            median {np.median(lin):.2f} px")
            # a shuffle control: break the x-to-residual pairing
            rng = np.random.default_rng(0)
            sh = []
            for r in same:
                if len(r["p1"]) < 12:
                    continue
                pr = (r["M"][:, :2] @ r["p1"].T).T + r["M"][:, 2]
                d = (pr - r["p2"])[:, 0]
                x = (r["p1"][:, 0] - px/2)/(px/2)
                sh.append(abs(np.polyfit(rng.permutation(x), d, 2)[0]))
            print(f"  shuffled control:           median {np.median(sh):.2f} px")
            print("  a real camber signal must beat the shuffle; equal means")
            print("  the quadratic is just fitting noise")
        dr = np.array([r["resid"] for r in same])
        dt = np.array([r["dtheta"] for r in same])
        if len(dr) > 4:
            rr = np.corrcoef(dt, dr)[0, 1]
            print(f"\n  residual vs obliquity difference: r = {rr:+.3f}")
            print("  camber predicts positive: two views at different angles")
            print("  see the belly displaced differently")
    if a.out and good:
        best = max(good, key=lambda r: r["inl"])
        A, B = data[best["i"]], data[best["j"]]
        vis = cv2.drawMatches(
            A["im"], A["kp"], B["im"], B["kp"],
            [cv2.DMatch(k, k, 0) for k in range(len(best["p1"]))][:60],
            None, matchesThickness=1,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS) \
            if False else None
        # draw the inliers ourselves, since indices were filtered
        h = max(A["im"].shape[0], B["im"].shape[0])
        cvs = np.zeros((h, A["im"].shape[1]+B["im"].shape[1], 3), np.uint8)
        cvs[:A["im"].shape[0], :A["im"].shape[1]] = A["im"]
        cvs[:B["im"].shape[0], A["im"].shape[1]:] = B["im"]
        off = A["im"].shape[1]
        for (x1, y1), (x2, y2) in zip(best["p1"], best["p2"]):
            c = tuple(int(t) for t in np.random.default_rng(
                int(x1*7+y1)).integers(80, 255, 3))
            cv2.line(cvs, (int(x1), int(y1)), (int(x2)+off, int(y2)), c, 1,
                     cv2.LINE_AA)
            cv2.circle(cvs, (int(x1), int(y1)), 3, c, 1, cv2.LINE_AA)
            cv2.circle(cvs, (int(x2)+off, int(y2)), 3, c, 1, cv2.LINE_AA)
        cv2.putText(cvs, f"{tuple(A['v']['key'])} -> {tuple(B['v']['key'])}  "
                         f"{best['inl']} inliers", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
        cv2.imwrite(a.out, cvs)
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
