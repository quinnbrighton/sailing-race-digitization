"""Read a boat's colour off its chroma disagreement with the fleet splat.

The splat is the fleet average, so subtracting it in chroma leaves exactly
what is particular to this boat -- its masthead panel, its sail number, its
logo. Those pixels are where the colour sits, so they are the ones to read the
hue from. No window has to be guessed: the residual finds the markings itself,
wherever they are on the sail, and it keeps working when the masthead is
clipped or hidden behind the main.

Scored against the masthead-window measurement on the boats where that one is
confident, and reported separately for the boats where it is not -- the second
group is the point of the method.
"""
from __future__ import annotations

import argparse
import glob
import pickle

import cv2
import numpy as np

import fit_mesh_to_mask as FM
import splat_mesh as SP
from splat_heat import lab_ab


def lab_full(bgr):
    """L, a, b for an N x 3 array of BGR floats (L in 0-255, a/b centred)."""
    x = np.clip(np.asarray(bgr, np.float32), 0, 255).reshape(-1, 1, 3)
    lab = cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return (lab[:, 0].astype(np.float32),
            lab[:, 1].astype(np.float32) - 128.0,
            lab[:, 2].astype(np.float32) - 128.0)

BANDS = [("green", [(140, 195)]), ("blue", [(195, 255)]),
         ("magenta", [(285, 352)]), ("orange", [(352, 360), (0, 45)]),
         ("yellow", [(45, 100)])]


# Chroma first, hue second. Below CHROMA_MIN the marking has no colour at all
# -- it is a black or grey panel, and its "hue" is whatever the water and the
# shadow around it lean toward, which in this footage is blue. That is why
# grey, black and blue arrived in one group and why green carried grey with
# it. The split by lightness is the one the eye makes: a dark panel and a
# pale one are different markings even though neither has a hue.
CHROMA_MIN = 11.0
DARK_MAX = 95.0


def classify(o):
    """Colour class of one boat from its chroma, lightness and hue."""
    c = float(o.get("chroma", 0.0))
    if c < CHROMA_MIN:
        return "black" if float(o.get("light", 128.0)) < DARK_MAX else "grey"
    return band_of(float(o["hue"]))


def signature(dab, m, gi, TF, TL, nx=14, nz=18):
    """Bin the residual over the mainsail into a canonical (fore-aft, height)
    grid. Coarse on purpose: at 20-40 px per metre a digit is a handful of
    pixels, so a fine grid would mostly encode noise."""
    key = SP.GROUPS.index("mainsail")
    sel = m & (gi == key)
    if sel.sum() < 100:
        return None
    pos = (FM.V0[TF] * TL[..., None]).sum(1)
    x, z = pos[:, 0], pos[:, 2]
    lo = np.array([x[gi == key].min(), z[gi == key].min()])
    hi = np.array([x[gi == key].max(), z[gi == key].max()])
    ix = np.clip(((x - lo[0]) / max(hi[0] - lo[0], 1e-6) * nx).astype(int), 0, nx - 1)
    iz = np.clip(((z - lo[1]) / max(hi[1] - lo[1], 1e-6) * nz).astype(int), 0, nz - 1)
    acc = np.zeros(nx * nz, np.float32); cnt = np.zeros(nx * nz, np.float32)
    b = iz * nx + ix
    np.add.at(acc, b[sel], dab[sel])
    np.add.at(cnt, b[sel], 1.0)
    out = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    return out.astype(np.float32)


def band_of(h):
    for name, bs in BANDS:
        if any(lo <= h < hi for lo, hi in bs):
            return name
    return "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solves", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tex", required=True)
    ap.add_argument("--ref", default="", help="masthead-window hues, to score against")
    ap.add_argument("--min-scale", type=float, default=15.0)
    ap.add_argument("--top", type=int, default=250,
                    help="how many of the most-disagreeing texels to read")
    ap.add_argument("--min-dab", type=float, default=6.0)
    ap.add_argument("--cls", default="cfj")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    FM.set_class(a.cls)
    T = pickle.load(open(a.tex, "rb"))
    TF, TL, tex = T["TF"], T["TL"], T["tex"].astype(np.float32)
    gi, cov = T["gi"], T["seen"] > 0
    sail = np.isin(gi, [SP.GROUPS.index("mainsail"), SP.GROUPS.index("jib")])
    tex_ab = lab_ab(tex)

    corp = {(int(c["win"]), int(c["frame"]), int(c["obj"])): c
            for c in pickle.load(open(a.corpus, "rb"))}
    # both record shapes: corpus solves keyed by win/frame/obj and the
    # re-solves keyed by 'key'. Reading only the first held the colour table
    # to a third of the boats that have a pose.
    from splat_colour_split import load_solves
    sol = [dict(win=k[0], frame=k[1], obj=k[2], p=v[0])
           for k, v in load_solves(a.solves).items()]
    sol = [s for s in sol if np.asarray(s["p"], float)[4] >= a.min_scale]
    if a.workers > 1:
        sol = sol[a.index::a.workers]
    if a.limit:
        sol = sol[:a.limit]
    print(f"{len(sol)} boats", flush=True)

    out = []
    for n, s in enumerate(sol):
        key = (int(s["win"]), int(s["frame"]), int(s["obj"]))
        c = corp.get(key)
        if c is None:
            continue
        shp = tuple(int(v) for v in c["shape"]); npx = int(np.prod(shp))
        boat = np.unpackbits(c["boat"])[:npx].reshape(shp).astype(bool)
        boat &= ~np.unpackbits(c["ign"])[:npx].reshape(shp).astype(bool)
        img = cv2.imdecode(np.frombuffer(c["jpg"], np.uint8), cv2.IMREAD_COLOR)
        if img is None or boat.sum() < 300:
            continue
        if img.shape[:2] != shp:
            img = cv2.resize(img, (shp[1], shp[0]))
        imf = img.astype(np.float32) * (128.0 / max(float(np.median(img[boat])), 1.0))
        p = np.asarray(s["p"], float)
        u, v, d, _ = FM.project_full(p)
        zb = SP.zbuffer(p, shp)
        tu = (u[TF] * TL).sum(1); tv = (v[TF] * TL).sum(1); tz = (d[TF] * TL).sum(1)
        h_, w_ = shp
        xi = np.round(tu).astype(int); yi = np.round(tv).astype(int)
        ok = (xi >= 0) & (xi < w_) & (yi >= 0) & (yi < h_)
        vis = np.zeros(len(TF), bool)
        vis[ok] = tz[ok] <= zb[yi[ok], xi[ok]] + 0.06
        vis &= ok & boat[np.clip(yi, 0, h_ - 1), np.clip(xi, 0, w_ - 1)]
        m = vis & cov & sail
        if m.sum() < 300:
            continue
        col = SP.sample(imf, tu, tv)
        dab = np.zeros(len(TF), np.float32)
        dab[m] = np.linalg.norm(lab_ab(col)[m] - tex_ab[m], axis=1)
        idx = np.where(m & (dab > a.min_dab))[0]
        if len(idx) < 20:
            out.append(dict(key=key, hue=None, n=len(idx),
                            scale=float(p[4]))); continue
        idx = idx[np.argsort(-dab[idx])][:a.top]
        hsv = cv2.cvtColor(np.clip(col[idx], 0, 255).astype(np.uint8)
                           .reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        hue = hsv[:, 0].astype(np.float32) * 2.0
        wgt = hsv[:, 1].astype(np.float32) * dab[idx]
        ang = np.radians(hue)
        hm = float(np.degrees(np.arctan2((np.sin(ang) * wgt).sum(),
                                         (np.cos(ang) * wgt).sum())) % 360)
        # concentration of the hues that voted: a real marking is one colour,
        # a misread is a spread of them
        conc = float(np.hypot((np.sin(ang) * wgt).sum(),
                              (np.cos(ang) * wgt).sum()) / max(wgt.sum(), 1e-9))
        # Hue alone cannot tell a blue marking from a black or grey one: an
        # unsaturated pixel's hue is whatever the water and the shadow lean
        # toward, which here is blue. Chroma is what separates them, so it is
        # measured and kept rather than inferred from the hue afterwards.
        L_, a_, b_ = lab_full(col[idx])
        C_ = np.hypot(a_, b_)
        w2 = dab[idx]
        rec_ = dict(key=key, hue=hm, conc=conc, n=int(len(idx)),
                    dab=float(dab[idx].mean()), scale=float(p[4]),
                    chroma=float((C_ * w2).sum() / max(w2.sum(), 1e-9)),
                    chroma_p75=float(np.percentile(C_, 75)),
                    light=float((L_ * w2).sum() / max(w2.sum(), 1e-9)),
                    sat=float(np.median(hsv[:, 1])))
        rec_["band"] = classify(rec_)
        # The marking map: chroma residual binned on the SAIL's own canonical
        # coordinates. Two views of the same boat land on the same texels, so
        # this is pose-free by construction -- which is what makes a sail
        # number comparable between a beam shot and a bow shot.
        rec_["sig"] = signature(dab, vis & cov, gi, TF, TL)
        out.append(rec_)
        if (n + 1) % 200 == 0:
            print(f"  {n+1}/{len(sol)}", flush=True)

    pickle.dump(out, open(a.out, "wb"))
    got = [o for o in out if o.get("hue") is not None]
    print(f"\n{len(got)} of {len(out)} boats produced a colour")
    from collections import Counter
    print("  " + ", ".join(f"{k} {v}" for k, v in
                           Counter(o["band"] for o in got).most_common()))

    if a.ref:
        ref = {(o["win"], o["frame"], o["obj"]): o["hue"]
               for o in pickle.load(open(a.ref, "rb"))}
        both = [o for o in got if o["key"] in ref]
        if both:
            same = [o for o in both if band_of(ref[o["key"]]) == o["band"]]
            print(f"\n  scored against the masthead window on {len(both)} boats "
                  f"where it is confident: agree {len(same)}/{len(both)} "
                  f"({len(same)/len(both)*100:.0f}%)")
            dd = np.array([abs((o["hue"] - ref[o["key"]] + 180) % 360 - 180)
                           for o in both])
            print(f"    hue difference median {np.median(dd):.1f} deg, "
                  f"within 20 deg on {np.mean(dd < 20)*100:.0f}%")
            for th in (0.5, 0.7):
                h2 = [o for o in both if o["conc"] >= th]
                s2 = [o for o in h2 if band_of(ref[o["key"]]) == o["band"]]
                print(f"    at concentration >= {th}: {len(h2)} boats, agree "
                      f"{len(s2)/max(len(h2),1)*100:.0f}%")
            extra = [o for o in got if o["key"] not in ref]
            print(f"  boats the masthead window could NOT read but this did: "
                  f"{len(extra)}")


if __name__ == "__main__":
    main()
