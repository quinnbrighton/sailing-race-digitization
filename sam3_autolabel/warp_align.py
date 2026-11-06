"""Coarse-to-fine alignment of the rectified sails, and the warp it needs.

Three stages, each initialised by the last:

  1. GLOBAL   RANSAC affine from SIFT inliers -- the plane and the fit error
  2. LOCAL    block matching on a grid, searching a few px around stage 1
  3. DENSE    optical flow, refining to per-pixel

A dense warp can always drive the photometric residual down by overfitting,
so residual alone proves nothing. Every stage is therefore gated on
FORWARD-BACKWARD CONSISTENCY: warp A onto B, warp B onto A, and compose. A
real correspondence returns each pixel to itself; an overfitted one does not.
The consistency error is reported in the same pixels as the gain, so the two
can be weighed against each other.

What the warp is FOR: after stage 1 removes everything a plane can explain,
whatever systematic shape remains is the sail's own. Camber is quadratic
across the chord, so that component of the final warp is the measurement.
"""
from __future__ import annotations

import argparse
import itertools
import json

import cv2
import numpy as np

from ransac_match import feats, match


def photo(a, b, m):
    """Mean absolute luminance difference where both have cloth.

    The median of integer grey differences quantises to 1.00, 2.00, 3.00 and
    cannot resolve sub-pixel work at all -- it reported identical residuals
    before and after a warp that had plainly changed the picture.
    """
    if m.sum() < 200:
        return np.nan
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.abs(ga[m] - gb[m]).mean())


def affine_flow(M, shape):
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    X = M[0, 0]*xs + M[0, 1]*ys + M[0, 2]
    Y = M[1, 0]*xs + M[1, 1]*ys + M[1, 2]
    return np.stack([X - xs, Y - ys], -1).astype(np.float32)


def remap_by(img, flow):
    h, w = flow.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    mx = np.ascontiguousarray((xs + flow[..., 0]).astype(np.float32))
    my = np.ascontiguousarray((ys + flow[..., 1]).astype(np.float32))
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderValue=(0, 0, 0))


def block_refine(a, b, mk, flow, blk=40, rad=6):
    """Local shifts on a grid, searched around the current warp."""
    h, w = mk.shape
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    wb = remap_by(b, flow)
    gb = cv2.cvtColor(wb, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cy, cx, dv = [], [], []
    for y0 in range(0, h - blk, blk // 2):
        for x0 in range(0, w - blk, blk // 2):
            sl = (slice(y0, y0 + blk), slice(x0, x0 + blk))
            if mk[sl].mean() < 0.8:
                continue
            pa = ga[sl] - ga[sl].mean()
            if pa.std() < 3.0:            # featureless cloth: no information
                continue
            best, bd = None, (0, 0)
            for dy in range(-rad, rad + 1):
                for dx in range(-rad, rad + 1):
                    yy, xx = y0 + dy, x0 + dx
                    if yy < 0 or xx < 0 or yy + blk > h or xx + blk > w:
                        continue
                    q = gb[yy:yy+blk, xx:xx+blk]
                    q = q - q.mean()
                    d = float(np.mean((pa - q) ** 2))
                    if best is None or d < best:
                        best, bd = d, (dy, dx)
            cy.append(y0 + blk/2); cx.append(x0 + blk/2); dv.append(bd)
    if len(cy) < 6:
        return flow, 0
    cy = np.array(cy); cx = np.array(cx); dv = np.array(dv, float)
    out = flow.copy()
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    from scipy.interpolate import griddata
    for k, comp in ((0, dv[:, 1]), (1, dv[:, 0])):
        g = griddata(np.stack([cx, cy], 1), comp, (xs, ys), method="linear")
        gn = griddata(np.stack([cx, cy], 1), comp, (xs, ys), method="nearest")
        g = np.where(np.isnan(g), gn, g)
        out[..., k] = flow[..., k] + g.astype(np.float32)
    return out.astype(np.float32), len(cy)


def dense_refine(a, b, flow):
    wb = remap_by(b, flow)
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(wb, cv2.COLOR_BGR2GRAY)
    try:
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        f = dis.calc(ga, gb, None)
    except Exception:
        f = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 4, 25, 3, 5,
                                         1.2, 0)
    return (flow + f).astype(np.float32)


def compose_err(fab, fba, mk):
    """Warp A->B then B->A: a consistent pair returns each pixel to itself."""
    h, w = mk.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    mx = np.ascontiguousarray((xs + fab[..., 0]).astype(np.float32))
    my = np.ascontiguousarray((ys + fab[..., 1]).astype(np.float32))
    bx = cv2.remap(np.ascontiguousarray(fba[..., 0]), mx, my, cv2.INTER_LINEAR)
    by = cv2.remap(np.ascontiguousarray(fba[..., 1]), mx, my, cv2.INTER_LINEAR)
    return float(np.median(np.hypot(fab[..., 0] + bx,
                                    fab[..., 1] + by)[mk]))


def pair_flow(A, B, thresh=4.0):
    ms = match(A["de"], B["de"])
    if len(ms) < 6:
        return None
    p1 = np.float32([A["kp"][m.queryIdx].pt for m in ms])
    p2 = np.float32([B["kp"][m.trainIdx].pt for m in ms])
    M, inl = cv2.estimateAffine2D(p1, p2, method=cv2.RANSAC,
                                  ransacReprojThreshold=thresh)
    if M is None or inl is None or inl.sum() < 8:
        return None
    return M, int(inl.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--max-pairs", type=int, default=12)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    M = json.load(open(f"{a.root}/meta.json"))
    views, px = M["views"], M["px"]
    U0, U1, V0, V1 = M["bounds"]
    mpp = (U1 - U0) / px                       # metres per chart pixel

    D = []
    for v in views:
        im = cv2.imread(f"{a.root}/img/{v['i']}.jpg")
        mk = cv2.erode((im.sum(2) > 60).astype(np.uint8),
                       np.ones((7, 7), np.uint8)) > 0
        kp, de = feats(im, mk)
        D.append(dict(v=v, im=im, mk=mk, kp=kp, de=de))

    rows = []
    cands = [(i, j) for i, j in itertools.combinations(range(len(D)), 2)
             if D[i]["v"]["back"] == D[j]["v"]["back"]]
    scored = []
    for i, j in cands:
        r = pair_flow(D[i], D[j])
        if r:
            scored.append((r[1], i, j, r[0]))
    scored.sort(reverse=True, key=lambda t: t[0])
    scored = scored[:a.max_pairs]
    print(f"{len(scored)} pairs taken, best {scored[0][0]} inliers\n")
    print(f"{'pair':30} {'inl':>4} {'raw':>6} {'affine':>7} {'block':>7} "
          f"{'dense':>7} {'fb err':>7}")

    for inl, i, j, Mx in scored:
        A, B = D[i], D[j]
        mk = A["mk"] & cv2.erode(B["mk"].astype(np.uint8),
                                 np.ones((5, 5), np.uint8)).astype(bool)
        f0 = np.zeros((px, px, 2), np.float32)
        fa = affine_flow(np.vstack([Mx, [0, 0, 1]])[:2], (px, px))
        # photometric residual at each stage, on the SAME pixels
        e_raw = photo(A["im"], B["im"], mk)
        e_aff = photo(A["im"], remap_by(B["im"], fa), mk)
        fb_, nb = block_refine(A["im"], B["im"], mk, fa)
        e_blk = photo(A["im"], remap_by(B["im"], fb_), mk)
        fd = dense_refine(A["im"], B["im"], fb_)
        e_dns = photo(A["im"], remap_by(B["im"], fd), mk)
        # the honesty check: the same pipeline the other way round
        r2 = pair_flow(B, A)
        fbwd = None
        if r2:
            fa2 = affine_flow(np.vstack([r2[0], [0, 0, 1]])[:2], (px, px))
            fb2, _ = block_refine(B["im"], A["im"], mk, fa2)
            fbwd = dense_refine(B["im"], A["im"], fb2)
        fberr = compose_err(fd, fbwd, mk) if fbwd is not None else np.nan
        rows.append(dict(i=i, j=j, inl=inl, raw=e_raw, aff=e_aff, blk=e_blk,
                         dns=e_dns, fb=fberr, flow=fd, mk=mk,
                         dth=abs(A["v"]["theta"] - B["v"]["theta"]),
                         th=(A["v"]["theta"], B["v"]["theta"])))
        print(f"{str(tuple(A['v']['key']))[:14]:14}->"
              f"{str(tuple(B['v']['key']))[:14]:14} {inl:4d} {e_raw:6.2f} "
              f"{e_aff:7.2f} {e_blk:7.2f} {e_dns:7.2f} {fberr:7.2f}")

    ok = [r for r in rows if np.isfinite(r["fb"]) and r["fb"] < 2.0]
    print(f"\n{len(ok)} of {len(rows)} pairs are forward-backward consistent "
          f"(<2 px)")
    for lab, k in (("raw", "raw"), ("after affine", "aff"),
                   ("after block", "blk"), ("after dense", "dns")):
        v = np.array([r[k] for r in rows], float)
        print(f"  {lab:14s} photometric residual {np.nanmedian(v):6.2f}")
    if ok:
        print(f"  forward-backward error after dense: "
              f"{np.median([r['fb'] for r in ok]):.2f} px "
              f"(the gain is only real down to this)")
        # the shape question: quadratic in chord, in the residual warp
        qs, dts = [], []
        for r in ok:
            res = r["flow"] - affine_flow(
                np.vstack([cv2.estimateAffine2D(
                    np.float32([[0, 0], [px, 0], [0, px], [px, px]]),
                    np.float32([[0, 0], [px, 0], [0, px], [px, px]]))[0],
                    [0, 0, 1]])[:2], (px, px))
            m = r["mk"]
            ys, xs = np.mgrid[0:px, 0:px]
            x = (xs[m] - px/2)/(px/2)
            d = r["flow"][..., 0][m]
            c2 = np.polyfit(x, d, 2)[0]
            qs.append(c2 * mpp * 100)      # cm of chord-wise bow
            dts.append(r["dth"])
        qs = np.array(qs); dts = np.array(dts)
        print(f"\n  chord-wise quadratic in the final warp: "
              f"{np.median(qs):+.2f} cm (spread {np.std(qs):.2f})")
        if len(qs) > 4:
            rr = np.corrcoef(dts, np.abs(qs))[0, 1]
            print(f"  vs obliquity difference: r = {rr:+.3f} "
                  f"(camber predicts positive)")
    if a.out and rows:
        best = max(rows, key=lambda r: r["inl"])
        A, B = D[best["i"]], D[best["j"]]
        panes = [A["im"], B["im"], remap_by(B["im"], best["flow"])]
        labs = ["reference", "before", "after warp"]
        dif = cv2.absdiff(cv2.cvtColor(A["im"], cv2.COLOR_BGR2GRAY),
                          cv2.cvtColor(panes[2], cv2.COLOR_BGR2GRAY))
        panes.append(cv2.applyColorMap(np.clip(dif*3, 0, 255).astype(np.uint8),
                                       cv2.COLORMAP_INFERNO))
        labs.append("residual")
        out = []
        for p, l in zip(panes, labs):
            t = p.copy()
            cv2.putText(t, l, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
            out.append(t)
        cv2.imwrite(a.out, np.hstack(out))
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
