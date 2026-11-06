"""Paint the boat's real appearance onto the mesh, from the fits that earned it.

Every approved fit is a camera pose for the same one-design hull, so the pixels
under it can be pushed back onto the mesh surface and accumulated. Only the
fits with the smallest KEYPOINT error are used -- the silhouette cannot tell an
exact fit from a decent one, and a fit that is a few pixels off smears the
texture rather than sharpening it.

Two things make the accumulation honest:

  self-occlusion    a texel is painted only when the boat's own z-buffer says
                    it is the nearest surface at that pixel, so the far side of
                    the hull and the jib behind the mainsail are not painted
                    with whatever happens to be in front of them.
  the gooseneck rule
                    the user's observation: if the gooseneck is visible the jib
                    is occluded. When the gooseneck finder fires on a boat, its
                    jib texels are dropped regardless of what the z-buffer says
                    -- and the disagreement between the two is reported, since
                    that is a free check on the occlusion model.

Output is a splat render: each texel drawn as a soft disc from novel viewpoints,
painter-ordered by depth.
"""
from __future__ import annotations

import argparse
import glob
import pickle

import cv2
import numpy as np

import fit_mesh_to_mask as FM

PTS = ["mast_top", "main_clew", "jib_head", "jib_tack", "gooseneck"]
WEIGHT_SCALE_CAP = 60.0          # px per metre; above this, weight stops growing
GROUPS = ("hull", "mast", "mainsail", "jib", "rudder")


def texels(sub_hull=4, sub_sail=7):
    """Barycentric sample points on every face: the texture's resolution."""
    out_f, out_l = [], []
    for key in GROUPS:
        lo, hi = FM.G[key]
        n = sub_sail if key in ("mainsail", "jib") else sub_hull
        bar = []
        for i in range(n):
            for j in range(n - i):
                bar.append([(i + 1 / 3) / n, (j + 1 / 3) / n, 0.0])
        bar = np.array(bar); bar[:, 2] = 1.0 - bar[:, 0] - bar[:, 1]
        fs = FM.F[(FM.F[:, 0] >= lo) & (FM.F[:, 0] < hi)]
        for f in fs:
            for b in bar:
                out_f.append(f); out_l.append(b)
    return np.array(out_f), np.array(out_l, np.float32)


def mirror_resample(pos, k=4):
    """Weights that resample a per-texel field at its mirrored position.

    Snapping each texel to the single nearest texel across the centreplane
    does not work: the barycentric sample grid is not itself mirror-symmetric,
    so the median partner sits a full texel spacing away and only a third of
    the hull finds one within tolerance. Interpolating the mirrored field over
    the k nearest texels instead resamples it properly, and the resampled
    field is defined everywhere the mirrored surface is painted.

    Returns (idx, w) of shape (N, k): the texels to read and their weights.
    """
    from scipy.spatial import cKDTree
    t = cKDTree(pos)
    q = pos.copy(); q[:, 1] *= -1.0
    d, j = t.query(q, k=k)
    w = 1.0 / np.maximum(d, 1e-4)
    return j, w / w.sum(1, keepdims=True)


def zbuffer(p, hw):
    u, v, d, _ = FM.project_full(p)
    h, w = hw
    zb = np.full((h, w), np.inf, np.float32)
    for f in FM.F:
        x, y = u[f], v[f]
        x0 = max(int(np.floor(x.min())), 0); x1 = min(int(np.ceil(x.max())) + 1, w)
        y0 = max(int(np.floor(y.min())), 0); y1 = min(int(np.ceil(y.max())) + 1, h)
        if x1 <= x0 or y1 <= y0:
            continue
        den = ((y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2]))
        if abs(den) < 1e-9:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        l0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / den
        l1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / den
        l2 = 1 - l0 - l1
        ins = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not ins.any():
            continue
        z = l0 * d[f[0]] + l1 * d[f[1]] + l2 * d[f[2]]
        sub = zb[y0:y1, x0:x1]
        win = ins & (z < sub)
        sub[win] = z[win]
    return zb


def sample(img, x, y):
    h, w = img.shape[:2]
    xi = np.clip(x, 0, w - 1); yi = np.clip(y, 0, h - 1)
    x0 = np.floor(xi).astype(int); y0 = np.floor(yi).astype(int)
    x1 = np.minimum(x0 + 1, w - 1); y1 = np.minimum(y0 + 1, h - 1)
    fx = (xi - x0)[:, None]; fy = (yi - y0)[:, None]
    a = img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy)
    return a + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy


def paint(samples, TF, TL, jib_t, no_goose=False):
    """Paint every texel from every SAMPLE; returns (acc, wsum, seen, stats).

    A sample is {img, boat, p, goose}: the crop, its mask, the pose, and
    whether the gooseneck finder fired. Keeping the painter free of where the
    boat came from is what lets approved rows and raw corpus crops feed the
    same texture.
    """
    acc = np.zeros((len(TF), 3), np.float64)
    wsum = np.zeros(len(TF), np.float64)
    seen = np.zeros(len(TF), np.int32)
    goose_n = jibvis_n = 0
    for sm in samples:
        boat, img = sm["boat"], sm["img"]
        if img is None or boat is None or not boat.any():
            continue
        if img.shape[:2] != boat.shape:
            img = cv2.resize(img, (boat.shape[1], boat.shape[0]))
        img = img.astype(np.float32)
        # Exposure AND white balance vary shot to shot. Scaling brightness
        # alone leaves the cast: a clip graded blue paints a blue hull, which
        # is how the blue group ended up with a blue boat under it when every
        # real hull is white. Each channel is normalised separately against
        # the boat's own median -- the boat is mostly white sail and white
        # topsides, so that median is a usable grey reference, and a small
        # coloured panel does not move it.
        med = np.median(img[boat], axis=0) if boat.any() else np.full(3, 128.0)
        img = img * (128.0 / np.maximum(med, 1.0))[None, None, :]
        p = np.asarray(sm["p"], float)
        u, v, d, _ = FM.project_full(p)
        zb = zbuffer(p, boat.shape)
        tu = (u[TF] * TL).sum(1); tv = (v[TF] * TL).sum(1); tz = (d[TF] * TL).sum(1)
        h, w = boat.shape
        xi = np.round(tu).astype(int); yi = np.round(tv).astype(int)
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        vis = np.zeros(len(TF), bool)
        # one texel-spacing of slack: the z-buffer is rasterised, the texel is not
        vis[ok] = tz[ok] <= zb[yi[ok], xi[ok]] + 0.06
        vis &= ok & boat[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)]
        if sm.get("goose") and not no_goose:
            goose_n += 1
            if vis[jib_t].mean() > 0.25:
                jibvis_n += 1
            vis[jib_t] = False           # the user's rule, applied
        col = sample(img, tu, tv)
        # Bigger in frame means sharper pixels, but the square of the scale
        # lets a handful of huge crops own a whole texture: two frames at
        # 320 and 363 px/m -- ten times the corpus median, and in fact the
        # broadcast's own close-up graphics -- carried 88% of the weight of
        # the blue splat and painted its hull blue. The scale is capped
        # before squaring so no single view can dominate a small group.
        wt = min(float(p[4]), WEIGHT_SCALE_CAP) ** 2 / 1e4
        acc[vis] += col[vis] * wt
        wsum[vis] += wt
        seen[vis] += 1
    return acc, wsum, seen, (goose_n, jibvis_n)


def from_rows(recs, rows, pose="p_pri"):
    """Samples from approved rows (crops already unpacked)."""
    out = []
    for o in recs:
        r = rows[int(o["row"])]
        out.append(dict(img=r["b"].get("img"), boat=r["b"]["boat"] & ~r["ig"],
                        p=np.asarray(o[pose], float),
                        goose="gooseneck" in o.get("pts", [])))
    return out


def from_corpus(recs, corp, pose="p1"):
    """Samples from raw corpus records (packed masks, encoded jpg)."""
    out = []
    for o in recs:
        c = corp.get((o["win"], o["frame"], o["obj"]))
        if c is None:
            continue
        shp = tuple(int(v) for v in c["shape"]); npx = int(np.prod(shp))
        boat = np.unpackbits(c["boat"])[:npx].reshape(shp).astype(bool)
        boat &= ~np.unpackbits(c["ign"])[:npx].reshape(shp).astype(bool)
        img = cv2.imdecode(np.frombuffer(c["jpg"], np.uint8), cv2.IMREAD_COLOR)
        out.append(dict(img=img, boat=boat, p=np.asarray(o[pose], float),
                        goose=bool(o.get("goose", False))))
    return out


def accumulate(recs, rows, TF, TL, jib_t, no_goose=False):
    """Back-compatible wrapper: approved rows in, texture out."""
    return paint(from_rows(recs, rows), TF, TL, jib_t, no_goose)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--fits", required=True)
    ap.add_argument("--cls", default="cfj")
    ap.add_argument("--max-kp", type=float, default=3.0,
                    help="use only fits whose mean keypoint error is under this")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump", default="")
    ap.add_argument("--mirror", action="store_true",
                    help="fold port and starboard together (the boat is a "
                         "one-design hull built to one mould)")
    ap.add_argument("--mirror-sails", action="store_true",
                    help="also fold the sails, which are NOT symmetric: the "
                         "main sits on one side of the mast and the jib bellies "
                         "to one side")
    ap.add_argument("--no-goose-rule", action="store_true",
                    help="paint the jib from every view, z-buffer only")
    a = ap.parse_args()

    FM.set_class(a.cls)
    rows = pickle.load(open(a.rows, "rb"))
    recs = []
    for fp in sorted(glob.glob(a.fits)):
        recs.extend(pickle.load(open(fp, "rb")))
    for o in recs:
        o["kp"] = float(np.mean([o[f"{p}_pri"] for p in PTS
                                 if f"{p}_pri" in o]))
    recs = [o for o in recs if o["kp"] <= a.max_kp]
    recs.sort(key=lambda o: o["kp"])
    print(f"{len(recs)} fits with mean keypoint error <= {a.max_kp:.1f} px "
          f"(best {recs[0]['kp']:.2f}, worst {recs[-1]['kp']:.2f})")

    TF, TL = texels()
    gi = np.zeros(len(TF), np.int8)
    for k, key in enumerate(GROUPS):
        lo, hi = FM.G[key]
        gi[(TF[:, 0] >= lo) & (TF[:, 0] < hi)] = k
    jib_t = gi == GROUPS.index("jib")
    print(f"{len(TF)} texels ({jib_t.sum()} on the jib)")

    acc, wsum, seen, (goose_n, jibvis_n) = accumulate(
        recs, rows, TF, TL, jib_t, a.no_goose_rule)
    print(f"gooseneck visible on {goose_n}/{len(recs)} boats; the z-buffer "
          f"disagreed (called the jib mostly visible too) on {jibvis_n}")
    cov = wsum > 0
    print(f"{cov.sum()}/{len(TF)} texels painted; median {np.median(seen[cov]):.0f} "
          f"views per texel, max {seen.max()}")

    if a.mirror:
        pos = (FM.V0[TF] * TL[..., None]).sum(1)
        mj, mw = mirror_resample(pos)
        macc = (acc[mj] * mw[..., None]).sum(1)
        mw_ = (wsum[mj] * mw).sum(1)
        mseen = (seen[mj] * mw).sum(1)
        # Before folding, MEASURE whether the two sides agree. If port and
        # starboard disagree, mirroring is not modelling symmetry, it is
        # smearing one side over the other, and the number says which.
        both = cov & (mw_ > 0)
        ta = np.zeros((len(TF), 3), np.float32)
        ta[cov] = acc[cov] / wsum[cov, None]
        tb = np.zeros_like(ta)
        tb[both] = macc[both] / mw_[both, None]
        for k, key in enumerate(GROUPS):
            m = both & (gi == k) & (np.abs(pos[:, 1]) > 0.08)
            if m.sum() < 50:
                continue
            d = np.abs(ta[m] - tb[m]).mean()
            print(f"  {key:9s} port vs starboard differ by {d:5.1f}/255 "
                  f"over {m.sum():5d} texels off the centreline")
        fold = np.ones(len(TF), bool)
        if not a.mirror_sails:
            fold &= ~np.isin(gi, [GROUPS.index("mainsail"), GROUPS.index("jib")])
        acc[fold] += macc[fold]
        wsum[fold] += mw_[fold]
        seen[fold] = seen[fold] + mseen[fold].astype(np.int32)
        cov = wsum > 0
        print(f"folded {fold.sum()} texels across the centreplane; "
              f"{cov.sum()}/{len(TF)} now painted, median "
              f"{np.median(seen[cov]):.0f} views")

    tex = np.zeros((len(TF), 3), np.float32)
    tex[cov] = (acc[cov] / wsum[cov, None])

    if a.dump:
        pickle.dump(dict(TF=TF, TL=TL, tex=tex, seen=seen, gi=gi,
                         n=len(recs)), open(a.dump, "wb"))

    # Novel-view splat render.
    views = [("beam, main side", 0.0), ("bow quarter", -60.0), ("bow on", -90.0),
             ("stern quarter", 60.0), ("stern on", 90.0), ("beam, jib side", 180.0)]
    W, Hh = 600, 560
    tiles = []
    base = np.asarray(recs[0]["p_pri"], float).copy()
    for title, dyaw in views:
        q = base.copy()
        q[0] = np.radians(dyaw)       # yaw swept, everything else from a real fit
        q[1] = np.radians(12.0); q[2] = 0.0; q[3] = 0.0
        q[4] = 100.0; q[5] = 0.0; q[6] = 0.0
        u, v, d, _ = FM.project_full(q)
        tu = (u[TF] * TL).sum(1); tv = (v[TF] * TL).sum(1); tz = (d[TF] * TL).sum(1)
        # Frame the mesh in the tile rather than trusting a fixed scale: the
        # boat is three times taller than it is long, and a bow-on view is a
        # sixth as wide as a beam view.
        pad = 26
        f = min((W - 2 * pad) / max(np.ptp(tu[cov]), 1e-6),
                (Hh - 2 * pad) / max(np.ptp(tv[cov]), 1e-6))
        tu = (tu - tu[cov].min()) * f + pad
        tv = (tv - tv[cov].min()) * f + pad
        rad = max(int(round(0.9 * f * q[4] ** -1 * 100 * 0.02)), 2)
        H = np.full((Hh, W, 3), 18, np.uint8)
        order = np.argsort(-tz)        # painter's algorithm: far drawn first
        for i in order:
            if not cov[i]:
                continue
            x, y = int(round(tu[i])), int(round(tv[i]))
            if not (0 <= x < W and 0 <= y < Hh):
                continue
            cv2.circle(H, (x, y), rad, tuple(float(c) for c in tex[i]), -1)
        H = cv2.GaussianBlur(H, (3, 3), 0)
        cv2.putText(H, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (235, 235, 235), 1, cv2.LINE_AA)
        tiles.append(H)
    S = np.full((2 * (Hh + 8) + 36, 3 * (W + 8), 3), 12, np.uint8)
    for k, t in enumerate(tiles):
        r_, c_ = divmod(k, 3)
        S[r_ * (Hh + 8):r_ * (Hh + 8) + Hh, c_ * (W + 8):c_ * (W + 8) + W] = t
    note = ("jib painted from every view (z-buffer only)" if a.no_goose_rule
            else "jib dropped wherever the gooseneck is visible")
    cv2.putText(S, f"appearance from {len(recs)} fits with keypoint error "
                f"<= {a.max_kp:.0f} px, accumulated on the mesh and "
                f"re-projected -- {note}",
                (10, S.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                (210, 210, 210), 1, cv2.LINE_AA)
    cv2.imwrite(a.out, S)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
