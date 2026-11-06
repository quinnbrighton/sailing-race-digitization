"""Score every candidate sail by how well it warps onto the good mean.

The mean built from the registered views is sharp enough to act as a
template. A candidate is rectified into the SAME material frame using its
own fit, then registered to the mean with the pipeline that was measured
into shape: global init, block matching, dense flow, sigma-60 smoothing and
a Huber weight.

THE CHEAP GATE COMES FIRST. A fit whose mainsail falls outside the boat mask
is sampling water or a neighbouring boat, and no amount of warping fixes
that -- it was what ruined 6317/1/1 (21% off-boat, hull IoU 0.30) while its
fit score still read 0.47. Measuring it costs one projection and rejects
those candidates before any registration work.

Two scores are kept, because they fail differently:
  resid   photometric agreement after warping -- how much it LOOKS like the
          mean once aligned
  fb      forward-backward error -- whether the alignment is real at all
A candidate needs both; a big warp that lands on anything scores well on the
first alone.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import cv2
import numpy as np

import fit_mesh_to_mask as FM
import splat_mesh as SP
from camber_head_splat import head_frame
from dense_all import block_fast, global_init
from ransac_match import feats
from regularize_warp import smooth
from robust_warp import robust_flow
from sail_mirror_overlap import sail_frame_for
from splat_colour_split import load_solves
from splat_cycle import crop_of_key
from warp_align import compose_err, dense_refine, photo, remap_by


def rectify_to(img, msk, p, TFm, TLm, bounds, px):
    su, sv, _ = sail_frame_for(p, TFm, TLm)
    u, v, _, _ = FM.project_full(p)
    tu = (u[TFm] * TLm).sum(1); tv = (v[TFm] * TLm).sum(1)
    A = np.stack([su, sv, np.ones_like(su)], 1)
    cu, *_ = np.linalg.lstsq(A, tu, rcond=None)
    cv_, *_ = np.linalg.lstsq(A, tv, rcond=None)
    J = np.array([[cu[0], cu[1]], [cv_[0], cv_[1]]])
    U0, U1, V0, V1 = bounds
    GU, GV = np.meshgrid(np.linspace(U0, U1, px), np.linspace(V1, V0, px))
    X = (cu[0]*GU + cu[1]*GV + cu[2]).astype(np.float32)
    Y = (cv_[0]*GU + cv_[1]*GV + cv_[2]).astype(np.float32)
    im = cv2.remap(img.astype(np.float32), X, Y, cv2.INTER_LINEAR,
                   borderValue=(0, 0, 0))
    mk = cv2.remap(msk.astype(np.float32), X, Y, cv2.INTER_NEAREST,
                   borderValue=0) > 0.5
    return np.clip(im, 0, 255).astype(np.uint8), mk, float(np.linalg.det(J))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mean", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--fits", required=True)
    ap.add_argument("--sub-sail", type=int, default=16)
    ap.add_argument("--max-off", type=float, default=0.15)
    ap.add_argument("--sigma", type=float, default=60.0)
    ap.add_argument("--budget", type=float, default=70.0)
    ap.add_argument("--cls", default="cfj")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    T = pickle.load(open(a.mean, "rb"))
    ref, refmk, bounds, px = T["im"], T["mk"], T["bounds"], T["px"]
    rkp, rde = feats(ref, refmk)
    R = dict(im=ref, mk=refmk, kp=rkp, de=rde)

    FM.set_class(a.cls)
    TF, TL = SP.texels(sub_sail=a.sub_sail)
    _, _, _, gi = head_frame(TF, TL, 1.0)
    main = gi == SP.GROUPS.index("mainsail")
    TFm, TLm = TF[main], TL[main]

    corp = {(int(c["win"]), int(c["frame"]), int(c["obj"])): c
            for c in pickle.load(open(a.rows, "rb"))}
    sol = load_solves(a.fits)
    pool = [tuple(k) for k in pickle.load(open(a.pool, "rb"))]
    pool = [k for k in pool if k in corp and k in sol]

    done, out = set(), []
    if os.path.exists(a.out):
        out = pickle.load(open(a.out, "rb"))
        done = {tuple(r["key"]) for r in out}
    t0 = time.time()
    for k in pool:
        if k in done:
            continue
        if time.time() - t0 > a.budget:
            break
        got = crop_of_key(corp[k])
        if got is None:
            out.append(dict(key=k, skip="nocrop")); continue
        boat, img, shp = got
        p = np.asarray(sol[k][0], float)
        ms = FM.group_masks(p, shp, exact=True, keys=("mainsail",))["mainsail"]
        if ms.sum() < 400:
            out.append(dict(key=k, skip="nosail")); continue
        off = float((ms & ~boat).sum()) / float(ms.sum())
        if off > a.max_off:
            out.append(dict(key=k, skip="offboat", off=off)); continue
        imf = img.astype(np.float32)
        med = np.median(imf[boat], axis=0)
        imf = np.clip(imf * (128.0/np.maximum(med, 1.0)), 0, 255).astype(np.uint8)
        ch, mk, det = rectify_to(imf, ms & boat, p, TFm, TLm, bounds, px)
        m = refmk & mk
        if m.sum() < 0.03*px*px:
            out.append(dict(key=k, skip="nooverlap", off=off)); continue
        kp, de = feats(ch, mk)
        C = dict(im=ch, mk=mk, kp=kp, de=de)
        g0, ninl = global_init(R, C, px)
        f, _ = block_fast(ref, ch, m, g0, rad=16)
        f = dense_refine(ref, ch, f)
        f, w = robust_flow(ref, refmk, ch, mk, f, a.sigma)
        g1, _ = global_init(C, R, px)
        f2, _ = block_fast(ch, ref, m, g1, rad=16)
        f2 = dense_refine(ch, ref, f2)
        f2, _ = robust_flow(ch, mk, ref, refmk, f2, a.sigma)
        out.append(dict(key=k, skip=None, off=off, back=bool(det < 0),
                        ninl=ninl, scale=float(p[4]),
                        resid=photo(ref, remap_by(ch, f), m),
                        fb=compose_err(f, f2, m),
                        ovl=float(m.sum())/float(refmk.sum()),
                        warp=float(np.median(np.hypot(f[..., 0][m],
                                                      f[..., 1][m])))))
        if len(out) % 20 == 0:
            pickle.dump(out, open(a.out + ".tmp", "wb"))
            os.replace(a.out + ".tmp", a.out)
    pickle.dump(out, open(a.out + ".tmp", "wb"))
    os.replace(a.out + ".tmp", a.out)
    g = [r for r in out if r.get("skip") is None]
    from collections import Counter
    print(f"{len(out)}/{len(pool)} scanned, {len(g)} scored  "
          + ", ".join(f"{k}:{v}" for k, v in
                      Counter(str(r.get('skip')) for r in out).items()),
          flush=True)


if __name__ == "__main__":
    main()
