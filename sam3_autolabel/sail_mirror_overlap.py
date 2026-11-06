"""Mirror the mainsails onto one handedness and register them together.

Half these views see the FRONT of the sail and half the BACK. Rectifying
each into the sail's own plane does not fix that: the back views come out
mirrored, which is visible in the ZIM logo reading backwards. Averaging the
two handednesses together cancels exactly the structure we want.

The handedness is not guessed from the picture -- it is the SIGN OF THE
DETERMINANT of the plane-to-image affine, which is negative precisely when
the surface is seen from behind.

Then the sails are registered to a running median by a similarity search
(shift and scale), and the overlap reported before and after. The mirror is
only justified if flipping raises overlap; the script measures both ways.
"""
from __future__ import annotations

import argparse
import json
import pickle

import cv2
import numpy as np

import fit_mesh_to_mask as FM
import splat_mesh as SP
from camber_head_splat import head_frame
from camber_topdown import boat_frame_V
from splat_colour_split import load_solves
from splat_cycle import crop_of_key


def sail_frame_for(p, TFm, TLm):
    V = boat_frame_V(p, 0.0)
    P = (V[TFm] * TLm[..., None]).sum(1)
    _, _, Vt = np.linalg.svd(P - P.mean(0), full_matrices=False)
    nrm = Vt[2]
    tack = P[np.argmin(P[:, 2])]; head = P[np.argmax(P[:, 2])]
    up = head - tack; up -= (up @ nrm) * nrm; up /= np.linalg.norm(up)
    across = np.cross(nrm, up); across /= np.linalg.norm(across)
    if np.median((P - tack) @ across) < 0:
        across = -across
    return (P - tack) @ across, (P - tack) @ up, nrm


def rectify(img, msk, p, TFm, TLm, su, sv, px, margin=0.05):
    u, v, _, _ = FM.project_full(p)
    tu = (u[TFm] * TLm).sum(1); tv = (v[TFm] * TLm).sum(1)
    A = np.stack([su, sv, np.ones_like(su)], 1)
    cu, *_ = np.linalg.lstsq(A, tu, rcond=None)
    cv_, *_ = np.linalg.lstsq(A, tv, rcond=None)
    J = np.array([[cu[0], cu[1]], [cv_[0], cv_[1]]])
    sg = np.linalg.svd(J, compute_uv=False)
    u0, u1 = su.min(), su.max(); v0, v1 = sv.min(), sv.max()
    du, dv = (u1-u0)*margin, (v1-v0)*margin
    GU, GV = np.meshgrid(np.linspace(u0-du, u1+du, px),
                         np.linspace(v1+dv, v0-dv, px))
    X = (cu[0]*GU + cu[1]*GV + cu[2]).astype(np.float32)
    Y = (cv_[0]*GU + cv_[1]*GV + cv_[2]).astype(np.float32)
    im = cv2.remap(img.astype(np.float32), X, Y, cv2.INTER_LINEAR,
                   borderValue=(0, 0, 0))
    mk = cv2.remap(msk.astype(np.float32), X, Y, cv2.INTER_NEAREST,
                   borderValue=0) > 0.5
    return im, mk, float(np.linalg.det(J)), float(sg[1]/max(sg[0], 1e-9))


def align(ink, ref, rad=26, scales=(0.94, 0.97, 1.0, 1.03, 1.06)):
    """Shift-and-scale search maximising mask overlap (IoU)."""
    best = (-1.0, 0, 0, 1.0)
    h, w = ink.shape
    for s in scales:
        if abs(s - 1.0) < 1e-9:
            m0 = ink
        else:
            m0 = cv2.resize(ink.astype(np.uint8), None, fx=s, fy=s,
                            interpolation=cv2.INTER_NEAREST) > 0
            c = np.zeros_like(ink)
            hh, ww = min(h, m0.shape[0]), min(w, m0.shape[1])
            oy, ox = (h-hh)//2, (w-ww)//2
            sy, sx = (m0.shape[0]-hh)//2, (m0.shape[1]-ww)//2
            c[oy:oy+hh, ox:ox+ww] = m0[sy:sy+hh, sx:sx+ww]
            m0 = c
        for dy in range(-rad, rad+1, 2):
            for dx in range(-rad, rad+1, 2):
                m = np.roll(np.roll(m0, dy, 0), dx, 1)
                i = float((m & ref).sum()); un = float((m | ref).sum())
                if un > 0 and i/un > best[0]:
                    best = (i/un, dy, dx, s)
    return best


def warp(x, dy, dx, s, nearest=False):
    h, w = x.shape[:2]
    if abs(s-1.0) > 1e-9:
        r = cv2.resize(x, None, fx=s, fy=s,
                       interpolation=cv2.INTER_NEAREST if nearest
                       else cv2.INTER_LINEAR)
        c = np.zeros_like(x)
        hh, ww = min(h, r.shape[0]), min(w, r.shape[1])
        oy, ox = (h-hh)//2, (w-ww)//2
        sy, sx = (r.shape[0]-hh)//2, (r.shape[1]-ww)//2
        c[oy:oy+hh, ox:ox+ww] = r[sy:sy+hh, sx:sx+ww]
        x = c
    return np.roll(np.roll(x, dy, 0), dx, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--fits", required=True)
    ap.add_argument("--sub-sail", type=int, default=16)
    ap.add_argument("--px", type=int, default=380)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--force-mirror", action="store_true",
                    help="mirror back views (measured to be WORSE)")
    ap.add_argument("--cls", default="cfj")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    FM.set_class(a.cls)
    TF, TL = SP.texels(sub_sail=a.sub_sail)
    _, su0, sv0, gi = head_frame(TF, TL, 1.0)
    main = gi == SP.GROUPS.index("mainsail")
    TFm, TLm = TF[main], TL[main]

    keys = [tuple(k) for k in json.load(open(a.keys))]
    corp = {(int(c["win"]), int(c["frame"]), int(c["obj"])): c
            for c in pickle.load(open(a.rows, "rb"))}
    sol = load_solves(a.fits)

    V = []
    for k in keys:
        if k not in corp or k not in sol:
            continue
        got = crop_of_key(corp[k])
        if got is None:
            continue
        boat, img, shp = got
        p = np.asarray(sol[k][0], float)
        su, sv, _ = sail_frame_for(p, TFm, TLm)
        msk = FM.group_masks(p, shp, exact=True,
                             keys=("mainsail",))["mainsail"] & boat
        if msk.sum() < 500:
            continue
        imf = img.astype(np.float32)
        med = np.median(imf[boat], axis=0)
        imf = imf * (128.0/np.maximum(med, 1.0))[None, None, :]
        im, mk, det, ratio = rectify(imf, msk, p, TFm, TLm, su, sv, a.px)
        if mk.sum() < 0.02*a.px*a.px:
            continue
        back = det < 0
        # NOT mirrored here. The chart is already in MATERIAL coordinates, so
        # a given point of cloth lands in the same chart cell whichever side
        # it is seen from -- mirroring moves the ink to the wrong place and
        # drops overlap from 0.880 to 0.682. What a back view reverses is the
        # SHAPE of the printing (you are reading it through the sail), not
        # its position, so the two sides are averaged separately instead.
        if back and a.force_mirror:
            im = im[:, ::-1].copy(); mk = mk[:, ::-1].copy()
        V.append(dict(key=k, im=im, mk=mk, back=back, det=det,
                      theta=float(np.degrees(np.arccos(np.clip(ratio, 0, 1))))))

    if len(V) < 2:
        print(f"only {len(V)} views usable"); return
    nb = sum(v["back"] for v in V)
    print(f"{len(V)} views: {nb} seen from the BACK (affine determinant "
          f"negative), {len(V)-nb} from the front")
    print(f"  forced mirroring: {'ON' if a.force_mirror else 'off'}\n")

    ref = np.median(np.stack([v["mk"] for v in V]).astype(np.float32), 0) > 0.5
    for it in range(a.iters):
        for v in V:
            iou, dy, dx, s = align(v["mk"], ref)
            v.update(iou=iou, dy=dy, dx=dx, s=s)
        ref = np.median(np.stack([warp(v["mk"].astype(np.uint8), v["dy"],
                                       v["dx"], v["s"], True)
                                  for v in V]).astype(np.float32), 0) > 0.5
        print(f"  pass {it+1}: mean overlap IoU "
              f"{np.mean([v['iou'] for v in V]):.3f}")

    def mean_of(vs):
        acc = np.zeros((a.px, a.px, 3)); cnt = np.zeros((a.px, a.px))
        for v in vs:
            m = warp(v["mk"].astype(np.uint8), v["dy"], v["dx"], v["s"],
                     True) > 0
            c = warp(v["im"], v["dy"], v["dx"], v["s"])
            acc[m] += c[m]; cnt[m] += 1
        g = cnt > max(2, 0.4*len(vs))
        o = np.full((a.px, a.px, 3), 20, np.uint8)
        o[g] = np.clip(acc[g]/cnt[g, None], 0, 255).astype(np.uint8)
        return o, g

    def sharp(o, g):
        gy = cv2.cvtColor(o, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return float(np.hypot(cv2.Sobel(gy, cv2.CV_32F, 1, 0, ksize=3)[g],
                              cv2.Sobel(gy, cv2.CV_32F, 0, 1, ksize=3)[g]).mean())

    avg, good = mean_of(V)
    fr = [v for v in V if not v["back"]]; bk = [v for v in V if v["back"]]
    print("\nIf reversed printing is what blurs the combined average, each")
    print("side on its own must be SHARPER than the two together:")
    # EQUAL n. A smaller group averages fewer views and looks sharper for
    # free, so front(8) and back(6) must be compared against MIXED groups of
    # the same size, not against the 14.
    import random
    rng = random.Random(0)
    nmin = min(len(fr), len(bk))
    for lab, vs in (("front only", fr), ("back only", bk), ("both", V)):
        if len(vs) >= 2:
            o, g = mean_of(vs)
            print(f"  {lab:12s} n={len(vs):2d}  sharpness {sharp(o, g):6.2f}")
    print(f"\n  equal-n at {nmin}, 20 draws:")
    for lab, pool in (("front subset", fr), ("back subset", bk),
                      ("MIXED (control)", V)):
        vals = []
        for _ in range(20):
            o, g = mean_of(rng.sample(pool, nmin))
            vals.append(sharp(o, g))
        print(f"    {lab:16s} {np.mean(vals):6.2f} +- {np.std(vals):4.2f}")
    print("    a side only wins if it beats the MIXED control at the same n")
    panes = []
    for lab, vs, mir in (("front", fr, False), ("back", bk, False),
                         ("back mirrored", bk, True), ("all", V, False)):
        if len(vs) < 2:
            continue
        o, g = mean_of(vs)
        if mir:
            o = o[:, ::-1].copy()
        t = o.copy()
        cv2.putText(t, f"{lab}  n={len(vs)}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1,
                    cv2.LINE_AA)
        panes.append(t)
    sidebyside = np.hstack([np.hstack([p, np.full((a.px, 6, 3), 70, np.uint8)])
                            for p in panes])
    cv2.imwrite(a.out.replace(".png", "_sides.png"), sidebyside)
    print(f"  wrote {a.out.replace('.png', '_sides.png')}")

    print(f"\n{'view':16} {'side':>6} {'theta':>7} {'IoU':>7}")
    for v in sorted(V, key=lambda z: -z["iou"]):
        print(f"{str(v['key']):16} {'back' if v['back'] else 'front':>6} "
              f"{v['theta']:6.1f}d {v['iou']:7.3f}")
    print(f"\nmean overlap {np.mean([v['iou'] for v in V]):.3f}, "
          f"median {np.median([v['iou'] for v in V]):.3f}")
    gx = cv2.Sobel(cv2.cvtColor(avg, cv2.COLOR_BGR2GRAY).astype(np.float32),
                   cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(cv2.cvtColor(avg, cv2.COLOR_BGR2GRAY).astype(np.float32),
                   cv2.CV_32F, 0, 1, ksize=3)
    print(f"averaged-sail sharpness {np.hypot(gx[good], gy[good]).mean():.2f}")

    tiles = [warp(np.clip(v["im"], 0, 255).astype(np.uint8), v["dy"], v["dx"],
                  v["s"]) for v in V[:10]]
    for t, v in zip(tiles, V[:10]):
        cv2.putText(t, f"{'B' if v['back'] else 'F'} {v['iou']:.2f}",
                    (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
    strip = np.hstack(tiles[:5]) if len(tiles) >= 5 else np.hstack(tiles)
    big = cv2.resize(avg, (strip.shape[0], strip.shape[0]),
                     interpolation=cv2.INTER_CUBIC)
    cv2.putText(big, "mean of all", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    pad = np.full((strip.shape[0], 8, 3), 70, np.uint8)
    cv2.imwrite(a.out, np.hstack([big, pad, strip]))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
