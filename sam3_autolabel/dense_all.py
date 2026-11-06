"""Dense flow over every pair of the 14 sails, and the depth map it implies.

A point D metres off the sail plane lands, in the chart, at D*g for that
view, where g comes from the pose (see export_charts). So the flow between
two views is

    F(u,v)  =  D(u,v) * (g_j - g_i)

which is a DIRECTION as well as a size. That gives the measurement its own
null: camber can only displace along (g_j - g_i), so whatever appears
PERPENDICULAR to it is fit error. Parallel versus perpendicular is the
control, measured on the same pixels of the same flow, with no shuffling or
resampling needed.

Each pair yields a noisy estimate of the same depth map D(u,v). Pairs with a
small |g_j - g_i| are nearly blind to camber and are weighted accordingly.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import time

import cv2
import numpy as np

from ransac_match import feats, match
from warp_align import (affine_flow, compose_err, dense_refine, photo,
                        remap_by)


def global_init(A, B, px):
    """A global alignment BEFORE any local search.

    Starting from identity assumed the shared material frame already put the
    two charts on top of each other. It does not -- fit error offsets views
    by tens of pixels, far outside a +-10 px block search, and the flow came
    back with a 36 px forward-backward error. RANSAC affine where SIFT gives
    one, phase correlation otherwise.
    """
    ms = match(A.get("de"), B.get("de"))
    if len(ms) >= 6:
        p1 = np.float32([A["kp"][m.queryIdx].pt for m in ms])
        p2 = np.float32([B["kp"][m.trainIdx].pt for m in ms])
        Mx, inl = cv2.estimateAffine2D(p1, p2, method=cv2.RANSAC,
                                       ransacReprojThreshold=4.0)
        if Mx is not None and inl is not None and inl.sum() >= 8:
            return affine_flow(Mx, (px, px)), int(inl.sum())
    ga = cv2.cvtColor(A["im"], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(B["im"], cv2.COLOR_BGR2GRAY).astype(np.float32)
    win = cv2.createHanningWindow((px, px), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(ga * win, gb * win)
    f = np.zeros((px, px, 2), np.float32)
    f[..., 0] = dx; f[..., 1] = dy
    return f, 0


def block_fast(a, b, mk, flow, blk=48, rad=10, step=24):
    """Block matching by matchTemplate: the python loop version took ~40 s a
    pair, which is 2 hours over 91 pairs."""
    h, w = mk.shape
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(remap_by(b, flow), cv2.COLOR_BGR2GRAY).astype(np.float32)
    cy, cx, dv = [], [], []
    for y0 in range(rad, h - blk - rad, step):
        for x0 in range(rad, w - blk - rad, step):
            if mk[y0:y0+blk, x0:x0+blk].mean() < 0.85:
                continue
            tpl = ga[y0:y0+blk, x0:x0+blk]
            if tpl.std() < 3.0:
                continue
            win = gb[y0-rad:y0+blk+rad, x0-rad:x0+blk+rad]
            if win.shape[0] < blk or win.shape[1] < blk:
                continue
            r = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(r)
            if mx < 0.3:
                continue
            cy.append(y0 + blk/2); cx.append(x0 + blk/2)
            dv.append((loc[1] - rad, loc[0] - rad))
    if len(cy) < 6:
        return flow.astype(np.float32), 0
    from scipy.interpolate import griddata
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    pts = np.stack([np.array(cx), np.array(cy)], 1)
    dv = np.array(dv, float)
    out = flow.copy()
    for k, comp in ((0, dv[:, 1]), (1, dv[:, 0])):
        g = griddata(pts, comp, (xs, ys), method="linear")
        gn = griddata(pts, comp, (xs, ys), method="nearest")
        out[..., k] = flow[..., k] + np.where(np.isnan(g), gn,
                                              g).astype(np.float32)
    return out.astype(np.float32), len(cy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--budget", type=float, default=0.0)
    ap.add_argument("--fb-max", type=float, default=2.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    M = json.load(open(f"{a.root}/meta.json"))
    views, px = M["views"], M["px"]
    U0, U1, V0, V1 = M["bounds"]
    ppm = px / (U1 - U0)                      # chart px per material metre

    D = []
    for v in views:
        im = cv2.imread(f"{a.root}/img/{v['i']}.jpg")
        mk = cv2.erode((im.sum(2) > 60).astype(np.uint8),
                       np.ones((9, 9), np.uint8)) > 0
        kp, de = feats(im, mk)
        D.append(dict(v=v, im=im, mk=mk, kp=kp, de=de,
                      g=np.array(v["g"], float)))

    done, out = {}, []
    if os.path.exists(a.out):
        out = pickle.load(open(a.out, "rb"))
        done = {(r["i"], r["j"]) for r in out}

    t0 = time.time()
    pairs = list(itertools.combinations(range(len(D)), 2))
    for i, j in pairs:
        if (i, j) in done:
            continue
        if a.budget and time.time() - t0 > a.budget:
            break
        A, B = D[i], D[j]
        mk = A["mk"] & B["mk"]
        if mk.sum() < 0.05 * px * px:
            out.append(dict(i=i, j=j, bad=1)); continue
        g1, ninl = global_init(A, B, px)
        g2, _ = global_init(B, A, px)
        f1, nb = block_fast(A["im"], B["im"], mk, g1, rad=16)
        f1 = dense_refine(A["im"], B["im"], f1)
        f2, _ = block_fast(B["im"], A["im"], mk, g2, rad=16)
        f2 = dense_refine(B["im"], A["im"], f2)
        fb = compose_err(f1, f2, mk)
        dg = B["g"] - A["g"]
        ndg = float(np.linalg.norm(dg))
        rec = dict(i=i, j=j, bad=0, nb=nb, ninl=ninl, fb=fb, ndg=ndg,
                   same=A["v"]["back"] == B["v"]["back"],
                   e0=photo(A["im"], B["im"], mk),
                   e1=photo(A["im"], remap_by(B["im"], f1), mk))
        if ndg > 1e-6:
            u = dg / ndg                       # camber can only act here
            par = f1[..., 0]*u[0] + f1[..., 1]*u[1]
            perp = -f1[..., 0]*u[1] + f1[..., 1]*u[0]
            # depth in metres: chart px along u, per metre of depth, is
            # ndg * ppm
            rec["depth"] = (par / (ndg * ppm)).astype(np.float32)
            rec["par"] = float(np.std(par[mk]))
            rec["perp"] = float(np.std(perp[mk]))
            rec["mk"] = mk
        out.append(rec)
        if len(out) % 8 == 0:
            pickle.dump(out, open(a.out + ".tmp", "wb"))
            os.replace(a.out + ".tmp", a.out)
    pickle.dump(out, open(a.out + ".tmp", "wb"))
    os.replace(a.out + ".tmp", a.out)

    g = [r for r in out if not r.get("bad") and "par" in r]
    print(f"{len(out)}/{len(pairs)} pairs done, {len(g)} with a camber "
          f"direction", flush=True)
    if not g:
        return
    ok = [r for r in g if r["fb"] <= a.fb_max and r["ndg"] > 0.5]
    print(f"  {len(ok)} pass fb<={a.fb_max} px and |dg|>0.5\n")
    e0 = np.array([r["e0"] for r in g]); e1 = np.array([r["e1"] for r in g])
    print(f"photometric residual {np.median(e0):.2f} -> {np.median(e1):.2f}")
    print(f"forward-backward error median {np.median([r['fb'] for r in g]):.2f} px")
    if ok:
        par = np.array([r["par"] for r in ok])
        perp = np.array([r["perp"] for r in ok])
        print(f"\nflow along the camber direction vs perpendicular to it:")
        print(f"  parallel      {np.median(par):6.2f} px")
        print(f"  perpendicular {np.median(perp):6.2f} px   <- the null")
        print(f"  ratio {np.median(par/perp):.2f}  "
              f"(1.0 = no camber signal at all)")
        from scipy.stats import wilcoxon
        try:
            st, pv = wilcoxon(par, perp)
            print(f"  paired Wilcoxon p = {pv:.2g} over {len(ok)} pairs")
        except Exception:
            pass
        acc = np.zeros((px, px)); cnt = np.zeros((px, px))
        for r in ok:
            w = r["ndg"] ** 2                 # blind pairs contribute little
            acc[r["mk"]] += r["depth"][r["mk"]] * w
            cnt[r["mk"]] += w
        dm = np.zeros((px, px)); m = cnt > 0
        dm[m] = acc[m] / cnt[m]
        print(f"\nrecovered depth map over {int(m.sum()):,} cells:")
        print(f"  range {np.percentile(dm[m],2)*100:+.1f} to "
              f"{np.percentile(dm[m],98)*100:+.1f} cm")
        print(f"  peak-to-peak {np.ptp(np.percentile(dm[m],[2,98]))*100:.1f} cm"
              f"   (mesh draft is about 8 cm at mid-height)")
        pickle.dump(dict(depth=dm, mask=m, ppm=ppm, bounds=M["bounds"]),
                    open(a.out.replace(".pkl", "_depth.pkl"), "wb"))


if __name__ == "__main__":
    main()
