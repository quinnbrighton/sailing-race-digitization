"""Which of the re-solved high-resolution boats actually agree with the splat?

Hull IoU says how well the outline matches; it cannot say whether the pose has
the boat in the right place on its own surface. Rendering the splat under each
final pose and measuring what is left -- on the colour-neutral surface, so a
coloured boat is not penalised for its colour -- separates the fits that are
genuinely right from the ones that merely cover the mask.
"""
from __future__ import annotations

import argparse
import glob
import pickle

import cv2
import numpy as np

import fit_mesh_to_mask as FM
import splat_mesh as SP
import splat_score as SS
from colour_from_heat import lab_full
from splat_align_build import neutral_mask


def hue_invariant(col, tex):
    """Difference in lightness and in colour STRENGTH, ignoring which hue.

    Restricting the residual to colour-neutral surface throws away the most
    informative part of the boat: the masthead panel, the sail number and the
    logo all have structure, and a fit that puts them in the wrong place
    should be penalised for it. They cannot be compared to a fleet-average
    template directly, because a green boat is supposed to differ from it in
    hue. Comparing lightness and chroma MAGNITUDE keeps the structure -- a
    marking is dark and saturated wherever it is -- while letting the hue be
    whatever that boat's hue is.
    """
    L1, a1, b1 = lab_full(col)
    L2, a2, b2 = lab_full(tex)
    return (np.abs(L1 - L2) + np.abs(np.hypot(a1, b1) - np.hypot(a2, b2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tex", required=True)
    ap.add_argument("--cls", default="cfj")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    FM.set_class(a.cls)
    T = pickle.load(open(a.tex, "rb"))
    TF, TL, tex = T["TF"], T["TL"], T["tex"].astype(np.float32)
    gi, cov = T["gi"], T["seen"] > 0
    neutral = neutral_mask(TF, TL, gi) & cov
    corp = {(int(c["win"]), int(c["frame"]), int(c["obj"])): c
            for c in pickle.load(open(a.corpus, "rb"))}
    R = []
    for f in sorted(glob.glob(a.fits)):
        try:
            R.extend(pickle.load(open(f, "rb")))
        except Exception:
            pass

    out = []
    for r in R:
        c = corp.get(tuple(r["key"]))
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
        imf = img.astype(np.float32)
        med = np.median(imf[boat], axis=0)
        imf = imf * (128.0 / np.maximum(med, 1.0))[None, None, :]
        p = np.asarray(r["p_fin"], float)
        ren, hit = SS.render(tex, cov, TF, TL, p, shp)
        m = hit | boat
        dif = np.abs(ren - imf).mean(2)
        dif[~hit & boat] = np.abs(imf[~hit & boat] - 128.0).mean(1)
        dif[hit & ~boat] = np.abs(ren[hit & ~boat] - 128.0).mean(1)
        full = float(dif[m].mean()) if m.sum() > 200 else float("inf")

        u, v, d, _ = FM.project_full(p)
        zb = SP.zbuffer(p, shp)
        tu = (u[TF] * TL).sum(1); tv = (v[TF] * TL).sum(1); tz = (d[TF] * TL).sum(1)
        xi = np.round(tu).astype(int); yi = np.round(tv).astype(int)
        ok = (xi >= 0) & (xi < shp[1]) & (yi >= 0) & (yi < shp[0])
        vis = np.zeros(len(TF), bool)
        vis[ok] = tz[ok] <= zb[yi[ok], xi[ok]] + 0.06
        vis &= ok & boat[np.clip(yi, 0, shp[0] - 1), np.clip(xi, 0, shp[1] - 1)]
        mm = vis & neutral
        col = SP.sample(imf, tu, tv)
        neu = (float(np.abs(col[mm] - tex[mm]).mean()) if mm.sum() > 150
               else float("inf"))
        # the same comparison over the WHOLE visible surface, hue allowed
        allm = vis & cov
        hi = (float(hue_invariant(col[allm], tex[allm]).mean())
              if allm.sum() > 200 else float("inf"))
        sailm = allm & np.isin(gi, [SP.GROUPS.index("mainsail"),
                                    SP.GROUPS.index("jib")])
        hs = (float(hue_invariant(col[sailm], tex[sailm]).mean())
              if sailm.sum() > 150 else float("inf"))
        o = dict(r)
        o.update(full_res=full, neutral_err=neu, n_neutral=int(mm.sum()),
                 hue_inv=hi, hue_inv_sail=hs, n_all=int(allm.sum()))
        out.append(o)

    pickle.dump(out, open(a.out, "wb"))
    e = np.array([o["neutral_err"] for o in out if np.isfinite(o["neutral_err"])])
    h = np.array([o["hull_fin"] for o in out if np.isfinite(o["neutral_err"])])
    print(f"{len(e)} boats scored against the splat")
    print("  neutral-surface error percentiles: " + " ".join(
        f"{p}:{np.percentile(e, p):.1f}" for p in (10, 25, 50, 75, 90)))
    print(f"  correlation with hull IoU: r = {np.corrcoef(e, h)[0,1]:+.2f}")
    for t in (14, 16, 18, 20):
        m = e <= t
        print(f"  error <= {t}: {int(m.sum()):4d} boats, hull IoU "
              f"{h[m].mean():.3f} (vs {h[~m].mean():.3f} for the rest)")
    hi = np.array([o["hue_inv"] for o in out if np.isfinite(o["hue_inv"])])
    hh = np.array([o["hull_fin"] for o in out if np.isfinite(o["hue_inv"])])
    hsl = np.array([o["hue_inv_sail"] for o in out if np.isfinite(o["hue_inv"])])
    print(f"\n  hue-invariant, whole surface: percentiles " + " ".join(
        f"{p}:{np.percentile(hi, p):.1f}" for p in (10, 25, 50, 75, 90)))
    print(f"    correlation with hull IoU: r = {np.corrcoef(hi, hh)[0,1]:+.2f}"
          f"   (neutral-surface was {np.corrcoef(e, h)[0,1]:+.2f})")
    print(f"  hue-invariant, SAIL only:    percentiles " + " ".join(
        f"{p}:{np.percentile(hsl, p):.1f}" for p in (10, 25, 50, 75, 90)))
    print(f"    correlation with sail IoU: r = "
          f"{np.corrcoef(hsl, np.array([o['sail_fin'] for o in out if np.isfinite(o['hue_inv'])]))[0,1]:+.2f}")


if __name__ == "__main__":
    main()
