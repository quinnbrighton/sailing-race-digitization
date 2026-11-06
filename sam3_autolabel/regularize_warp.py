"""How much to regularize the warp, decided by measurement rather than taste.

The sail is a smooth surface, so the warp between two views of it must be
smooth too. The dense stage is under no such obligation and spends its
freedom on noise -- which is why its forward-backward error (1.6 px and up)
was as large as the corrections it was making.

The trade is explicit here. Tightening the warp must RAISE the photometric
residual a little (it is fitting less) while LOWERING the forward-backward
error a lot (it is fitting less noise). The right amount of regularization
is where the second stops buying the first. A variant that worsens both is
simply too tight, and one that improves both means the looser one was
overfitting outright.
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from dense_all import block_fast, global_init
from ransac_match import feats, match
from warp_align import compose_err, dense_refine, photo, remap_by


def poly_fit(flow, mk, deg):
    """Replace the flow with its best polynomial of this degree."""
    h, w = mk.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    x = (xs[mk] - w/2)/(w/2); y = (ys[mk] - h/2)/(h/2)
    cols = [np.ones_like(x)]
    for d in range(1, deg+1):
        for k in range(d+1):
            cols.append((x**(d-k)) * (y**k))
    A = np.stack(cols, 1)
    X = (xs - w/2)/(w/2); Y = (ys - h/2)/(h/2)
    full = [np.ones_like(X)]
    for d in range(1, deg+1):
        for k in range(d+1):
            full.append((X**(d-k)) * (Y**k))
    F = np.stack(full, -1)
    out = np.zeros_like(flow)
    for c in (0, 1):
        b = flow[..., c][mk]
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
        out[..., c] = (F * coef).sum(-1)
    return out.astype(np.float32)


def smooth(flow, sigma):
    o = flow.copy()
    for c in (0, 1):
        o[..., c] = cv2.GaussianBlur(flow[..., c], (0, 0), sigma)
    return o.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--side", default="front")
    a = ap.parse_args()

    M = json.load(open(f"{a.root}/meta.json"))
    views, px = M["views"], M["px"]
    want = (a.side == "back")
    views = [v for v in views if bool(v["back"]) == want]
    D = []
    for v in views:
        im = cv2.imread(f"{a.root}/img/{v['i']}.jpg")
        mk = cv2.erode((im.sum(2) > 60).astype(np.uint8),
                       np.ones((9, 9), np.uint8)) > 0
        kp, de = feats(im, mk)
        D.append(dict(v=v, im=im, mk=mk, kp=kp, de=de))
    tot = [sum(len(match(d["de"], e["de"])) for e in D if e is not d)
           for d in D]
    r0 = int(np.argmax(tot))
    R = D[r0]
    print(f"{len(D)} {a.side} views, reference {tuple(R['v']['key'])}\n")

    VARIANTS = [("affine only (deg 1)", lambda f, m: poly_fit(f, m, 1)),
                ("quadratic (deg 2)", lambda f, m: poly_fit(f, m, 2)),
                ("cubic (deg 3)", lambda f, m: poly_fit(f, m, 3)),
                ("smooth sigma 30", lambda f, m: smooth(f, 30)),
                ("smooth sigma 15", lambda f, m: smooth(f, 15)),
                ("smooth sigma 6", lambda f, m: smooth(f, 6)),
                ("raw dense", lambda f, m: f)]

    res = {k: dict(e=[], fb=[]) for k, _ in VARIANTS}
    for d in D:
        if d is R:
            continue
        mk = R["mk"] & d["mk"]
        if mk.sum() < 500:
            continue
        g0, ninl = global_init(R, d, px)
        if ninl < 8:
            continue
        f1, _ = block_fast(R["im"], d["im"], mk, g0, rad=16)
        f1 = dense_refine(R["im"], d["im"], f1)
        g1, _ = global_init(d, R, px)
        f2, _ = block_fast(d["im"], R["im"], mk, g1, rad=16)
        f2 = dense_refine(d["im"], R["im"], f2)
        for name, fn in VARIANTS:
            a1 = fn(f1, mk); a2 = fn(f2, mk)
            res[name]["e"].append(photo(R["im"], remap_by(d["im"], a1), mk))
            res[name]["fb"].append(compose_err(a1, a2, mk))

    n = len(res["raw dense"]["e"])
    print(f"{n} views registered to the reference\n")
    print(f"{'warp model':22} {'residual':>9} {'fb error':>9} "
          f"{'resid cost':>11} {'fb gain':>9}")
    base_e = np.median(res["raw dense"]["e"])
    base_f = np.median(res["raw dense"]["fb"])
    for name, _ in VARIANTS:
        e = np.median(res[name]["e"]); f = np.median(res[name]["fb"])
        print(f"{name:22} {e:9.2f} {f:9.2f} {e-base_e:+11.2f} "
              f"{base_f-f:+9.2f}")
    print(f"\nraw dense is the baseline. A model is worth using when it buys")
    print(f"more forward-backward consistency than it costs in residual.")


if __name__ == "__main__":
    main()
