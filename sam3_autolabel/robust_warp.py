"""Heavily regularised, Huber-weighted warp estimation.

Plain Gaussian smoothing treats every pixel as equally believable, so one
badly segmented patch -- a hole punched in a mask, a bit of another boat,
an occluded corner -- spreads its wrong displacement into everything within
a sigma of it. Here the smoothing is NORMALISED CONVOLUTION weighted by a
Huber function of each pixel's own photometric residual:

    smoothed = G_sigma(w * flow) / G_sigma(w),    w = 1        if r <= delta
                                                      delta/r  otherwise

so a pixel that does not agree with the picture gets quietly outvoted by its
neighbours instead of dragging them. Iterated a few times (IRLS), because
the weights depend on the warp and the warp on the weights.

Reported against plain smoothing at the same sigma, so the Huber term has to
earn its place rather than being assumed to help.
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from dense_all import block_fast, global_init
from ransac_match import feats, match
from regularize_warp import smooth
from warp_align import compose_err, dense_refine, photo, remap_by


def huber_w(res, delta):
    r = np.abs(res)
    return np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-6)
                    ).astype(np.float32)


def wsmooth(flow, w, sigma):
    """Normalised convolution: weighted mean within the kernel."""
    num = np.zeros_like(flow)
    den = cv2.GaussianBlur(w, (0, 0), sigma) + 1e-6
    for c in (0, 1):
        num[..., c] = cv2.GaussianBlur(flow[..., c] * w, (0, 0), sigma) / den
    return num.astype(np.float32)


def robust_flow(ref, refmk, im, mk, flow, sigma, delta=12.0, iters=3):
    m = refmk & mk
    gr = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
    f = flow.copy()
    w = None
    for _ in range(iters):
        wi = cv2.cvtColor(remap_by(im, f), cv2.COLOR_BGR2GRAY).astype(np.float32)
        res = np.abs(gr - wi)
        w = huber_w(res, delta) * m.astype(np.float32)
        f = wsmooth(flow, w, sigma)
    return f, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--side", default="front")
    ap.add_argument("--sigmas", default="15,30,60")
    ap.add_argument("--delta", type=float, default=12.0)
    ap.add_argument("--min-inl", type=int, default=8,
                    help="0 admits views SIFT cannot match, which is where a "
                         "robust loss should earn its keep")
    ap.add_argument("--out", default="")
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
    R = D[int(np.argmax(tot))]
    print(f"{len(D)} {a.side} views, reference {tuple(R['v']['key'])}, "
          f"Huber delta {a.delta:.0f} grey levels\n")

    sig = [float(s) for s in a.sigmas.split(",")]
    acc = {}
    keep = []
    for d in D:
        if d is R:
            continue
        mk = R["mk"] & d["mk"]
        if mk.sum() < 500:
            continue
        g0, ninl = global_init(R, d, px)
        if ninl < a.min_inl:
            continue
        f, _ = block_fast(R["im"], d["im"], mk, g0, rad=16)
        f = dense_refine(R["im"], d["im"], f)
        g1, _ = global_init(d, R, px)
        f2, _ = block_fast(d["im"], R["im"], mk, g1, rad=16)
        f2 = dense_refine(d["im"], R["im"], f2)
        row = dict(d=d, mk=mk, raw=f, raw2=f2, ninl=ninl)
        for s in sig:
            pl = smooth(f, s); pl2 = smooth(f2, s)
            hb, w = robust_flow(R["im"], R["mk"], d["im"], d["mk"], f, s,
                                a.delta)
            hb2, _ = robust_flow(d["im"], d["mk"], R["im"], R["mk"], f2, s,
                                 a.delta)
            row[f"plain{s}"] = (photo(R["im"], remap_by(d["im"], pl), mk),
                                compose_err(pl, pl2, mk))
            row[f"hub{s}"] = (photo(R["im"], remap_by(d["im"], hb), mk),
                              compose_err(hb, hb2, mk))
            row[f"w{s}"] = w
            row[f"f{s}"] = hb
        row["rawm"] = (photo(R["im"], remap_by(d["im"], f), mk),
                       compose_err(f, f2, mk))
        keep.append(row)

    print(f"{len(keep)} views registered\n")
    print(f"{'view':16} {'inliers':>8}")
    for r in keep:
        print(f"{str(tuple(r['d']['v']['key'])):16} {r['ninl']:8d}")
    print()
    print(f"{'warp':24} {'residual':>9} {'fb error':>9}")
    e = np.median([r["rawm"][0] for r in keep])
    fb = np.median([r["rawm"][1] for r in keep])
    print(f"{'raw dense':24} {e:9.2f} {fb:9.2f}")
    for s in sig:
        for kind, lab in (("plain", "plain smooth"), ("hub", "HUBER")):
            e = np.median([r[f"{kind}{s}"][0] for r in keep])
            fb = np.median([r[f"{kind}{s}"][1] for r in keep])
            print(f"{lab + f' sigma {s:.0f}':24} {e:9.2f} {fb:9.2f}")

    best = max(sig)
    print(f"\nHuber weights at sigma {best:.0f} (low = outvoted):")
    for r in keep:
        w = r[f"w{best}"][r["mk"]]
        print(f"  {str(tuple(r['d']['v']['key'])):16} median weight "
              f"{np.median(w):.2f}, {float((w < 0.5).mean())*100:4.0f}% of "
              f"cloth down-weighted below 0.5")

    if a.out:
        tiles = []
        for r in keep:
            im = remap_by(r["d"]["im"], r[f"f{best}"]).copy()
            w = r[f"w{best}"]
            heat = cv2.applyColorMap(
                np.clip((1.0 - w) * 255, 0, 255).astype(np.uint8),
                cv2.COLORMAP_INFERNO)
            im = cv2.addWeighted(im, 0.72, heat, 0.28, 0)
            f = r[f"f{best}"]
            for y in range(24, px-24, 30):
                for x in range(24, px-24, 30):
                    if not r["mk"][y, x]:
                        continue
                    dx, dy = f[y, x, 0], f[y, x, 1]
                    n = np.hypot(dx, dy)
                    if n < 0.4:
                        continue
                    sc = min(3.0, 16.0/max(n, 1e-6))
                    cv2.arrowedLine(im, (x, y),
                                    (int(x+dx*sc), int(y+dy*sc)),
                                    (90, 255, 160), 1, cv2.LINE_AA,
                                    tipLength=0.3)
            cv2.putText(im, f"{r['d']['v']['key'][0]}/{r['d']['v']['key'][1]}"
                            f"  inl{r['ninl']}  fb{r[f'hub{best}'][1]:.1f}",
                        (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1,
                        cv2.LINE_AA)
            tiles.append(im)
        ref = R["im"].copy()
        cv2.putText(ref, "REFERENCE", (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles = [ref] + tiles
        rows = [np.hstack(tiles[i:i+4]) for i in range(0, len(tiles), 4)]
        wm = max(t.shape[1] for t in rows)
        rows = [np.hstack([t, np.full((t.shape[0], wm-t.shape[1], 3), 16,
                                      np.uint8)]) for t in rows]
        cv2.imwrite(a.out, np.vstack(rows))
        print(f"\nwrote {a.out}  (orange = Huber-down-weighted cloth)")


if __name__ == "__main__":
    main()
