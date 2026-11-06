"""Score a pose by RENDERING the splat and comparing it to the pixels.

The silhouette cannot separate an exact fit from a decent one -- that is why
the keypoints exist, and why the five-prior fits lose sail IoU while landing
on every measured point. A textured model gives a third option: render the
accumulated appearance under a candidate pose and measure the photometric
residual against the frame. If that residual prefers the keypoint fits, it is
a fine-grained, LABEL-FREE fit score, usable on the whole corpus where no
keypoint fires.

The test is paired and split, because the texture was painted USING these
poses: boats are halved, the texture is built from half A, and only half B's
two poses are scored with it. Scoring a boat with a texture its own pose
helped paint would be circular and would pass whatever the truth is.
"""
from __future__ import annotations

import argparse
import glob
import pickle

import cv2
import numpy as np

import fit_mesh_to_mask as FM
import splat_mesh as SP


def divergence_weights(chroma_path, cov, gain=1.0, floor=0.2, cap=2.0):
    """Per-texel fit weight rising with the fleet's chroma divergence.

    The divergent regions -- masthead panel, sail number, class logo -- carry
    nearly all the localised structure on a boat that is otherwise smooth white
    cloth and white hull, so they are what a pose can actually be pinned
    against. Everything else can slide a long way for very little residual.

    Weighting them up is NOT inverse-variance weighting, and runs against it:
    these are also the texels where boats genuinely differ, so the fleet mean
    predicts them worst and their residual is high even at the correct pose.
    That raised baseline is why a residual RATIO is the wrong way to judge this
    weighting -- it flatters whatever inflates the denominator. Judge it by how
    far a wrong pose moves the residual relative to that rise's own spread.
    """
    import pickle as _pk
    D = _pk.load(open(chroma_path, "rb"))
    spread = np.asarray(D["spread"], float)
    ref = max(float(np.percentile(spread[cov], 95)), 1e-6)
    w = floor + gain * np.clip(spread / ref, 0.0, cap)
    return w * cov


def render(tex, cov, TF, TL, p, shp, wt=None):
    """Paint the textured mesh under pose p; returns (bgr, painted mask).

    With per-texel weights, also returns the weight painted into the same
    pixels, so a pixel cost can weight the structure-bearing regions up.
    """
    u, v, d, _ = FM.project_full(p)
    tu = (u[TF] * TL).sum(1); tv = (v[TF] * TL).sum(1); tz = (d[TF] * TL).sum(1)
    h, w = shp
    out = np.zeros((h, w, 3), np.float32)
    hit = np.zeros((h, w), bool)
    wm = None if wt is None else np.zeros((h, w), np.float32)
    order = np.argsort(-tz)                       # far first, near overwrites
    # The 2x2 block must be CENTRED on the texel. Painting it at (round, +1)
    # dilates every render half a pixel toward +x and +y, and the optimiser
    # pays for that by shrinking the boat ~3% and sliding it -- a systematic
    # bias that a one-sided shift scan cannot see.
    x = np.floor(tu - 0.5).astype(int); y = np.floor(tv - 0.5).astype(int)
    ok = cov & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    order = order[ok[order]]
    # a texel covers about one pixel at these scales; splat 2x2 to close seams
    for dx in (0, 1):
        for dy in (0, 1):
            xi = np.clip(x[order] + dx, 0, w - 1); yi = np.clip(y[order] + dy, 0, h - 1)
            out[yi, xi] = tex[order]
            hit[yi, xi] = True
            if wm is not None:
                wm[yi, xi] = wt[order]
    return (out, hit) if wm is None else (out, hit, wm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--fits", required=True)
    ap.add_argument("--cls", default="cfj")
    ap.add_argument("--max-kp", type=float, default=4.0)
    ap.add_argument("--vis", default="")
    a = ap.parse_args()

    FM.set_class(a.cls)
    rows = pickle.load(open(a.rows, "rb"))
    recs = []
    for fp in sorted(glob.glob(a.fits)):
        recs.extend(pickle.load(open(fp, "rb")))
    for o in recs:
        o["kp"] = float(np.mean([o[f"{p}_pri"] for p in SP.PTS
                                 if f"{p}_pri" in o]))
    recs = [o for o in recs if o["kp"] <= a.max_kp]
    recs.sort(key=lambda o: int(o["row"]))
    TF, TL = SP.texels()
    gi = np.zeros(len(TF), np.int8)
    for k, key in enumerate(SP.GROUPS):
        lo, hi = FM.G[key]
        gi[(TF[:, 0] >= lo) & (TF[:, 0] < hi)] = k
    jib_t = gi == SP.GROUPS.index("jib")
    pos = (FM.V0[TF] * TL[..., None]).sum(1)
    mj, mw = SP.mirror_resample(pos)
    sail = np.isin(gi, [SP.GROUPS.index("mainsail"), SP.GROUPS.index("jib")])

    out = []
    for half in (0, 1):
        build = [o for i, o in enumerate(recs) if i % 2 == half]
        score = [o for i, o in enumerate(recs) if i % 2 != half]
        acc, wsum, seen, _ = SP.accumulate(build, rows, TF, TL, jib_t)
        macc = (acc[mj] * mw[..., None]).sum(1); mwi = (wsum[mj] * mw).sum(1)
        fold = ~sail
        acc[fold] += macc[fold]; wsum[fold] += mwi[fold]
        cov = wsum > 0
        tex = np.zeros((len(TF), 3), np.float32)
        tex[cov] = acc[cov] / wsum[cov, None]
        print(f"half {half}: texture from {len(build)} fits, scoring {len(score)}")
        for o in score:
            r = rows[int(o["row"])]
            boat = r["b"]["boat"] & ~r["ig"]
            img = r["b"].get("img")
            if img is None:
                continue
            if img.shape[:2] != boat.shape:
                img = cv2.resize(img, (boat.shape[1], boat.shape[0]))
            img = img.astype(np.float32)
            img *= 128.0 / max(float(np.median(img[boat])), 1.0)
            rec = dict(row=int(o["row"]), kp=o["kp"],
                       sail_base=o["sail_base"], sail_pri=o["sail_pri"],
                       hull_base=o["hull_base"], hull_pri=o["hull_pri"])
            for tag in ("base", "pri"):
                ren, hit = render(tex, cov, TF, TL,
                                  np.asarray(o[f"p_{tag}"], float), boat.shape)
                # Score over the union of rendered and observed: a pose that
                # renders the boat somewhere else must be punished for the
                # pixels it misses, not just for the ones it covers.
                m = hit | boat
                if m.sum() < 200:
                    continue
                dif = np.abs(ren - img).mean(2)
                dif[~hit & boat] = np.abs(img[~hit & boat] - 128.0).mean(1)
                dif[hit & ~boat] = np.abs(ren[hit & ~boat] - 128.0).mean(1)
                rec[f"res_{tag}"] = float(dif[m].mean())
            if "res_base" in rec and "res_pri" in rec:
                out.append(rec)

    rb = np.array([o["res_base"] for o in out])
    rp = np.array([o["res_pri"] for o in out])
    sb = np.array([o["sail_base"] for o in out])
    sp = np.array([o["sail_pri"] for o in out])
    n = len(out)
    print(f"\n{n} held-out boats scored with a texture they did not paint")
    print(f"  photometric residual  base {rb.mean():6.2f}   "
          f"keypoint fit {rp.mean():6.2f}   better in {(rp < rb).sum()}/{n}")
    print(f"  sail IoU              base {sb.mean():6.3f}   "
          f"keypoint fit {sp.mean():6.3f}   better in {(sp > sb).sum()}/{n}")
    from scipy.stats import binomtest, wilcoxon
    k = int((rp < rb).sum())
    print(f"  sign test on the photometric residual: p = "
          f"{binomtest(k, n, 0.5).pvalue:.3g}   "
          f"wilcoxon p = {wilcoxon(rb, rp).pvalue:.3g}")
    pickle.dump(out, open("/tmp/splat_score.pkl", "wb"))


if __name__ == "__main__":
    main()
