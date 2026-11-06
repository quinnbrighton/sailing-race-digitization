"""Move the template so the warps themselves are minimised (unbiased atlas).

The warps all pointed the same way (~+130 deg) regardless of geometry: a
common offset between the template's frame and every sail's, costing warp
energy that carries no information. The fix is standard atlas construction.

Each pass:
  1. register every sail to the current template, giving flows f_i
  2. take the MEAN flow fbar -- the direction the template sits away from
     the average sail
  3. move the template by -fbar, so the next pass's flows have zero mean
  4. rebuild the template's appearance from the re-aligned sails

This drives sum_i ||f_i||^2 down by construction, and what it removes is
exactly the part shared by every sail, which cannot distinguish them.

The number to watch is not the mean warp (which goes to zero by
definition) but the RESIDUAL warp energy after the common mode is gone. If
that also falls, the template was genuinely mis-placed. If only the mean
falls, all that happened is a relabelling of the origin.
"""
from __future__ import annotations

import argparse
import pickle

import cv2
import numpy as np

import fit_mesh_to_mask as FM
import splat_mesh as SP
from camber_head_splat import head_frame
from dense_all import block_fast, global_init
from match_to_mean import rectify_to
from ransac_match import feats
from robust_warp import robust_flow
from splat_colour_split import load_solves
from splat_cycle import crop_of_key
from warp_align import compose_err, dense_refine, photo, remap_by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mean", required=True)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--fits", required=True)
    ap.add_argument("--sigma", type=float, default=60.0)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--cls", default="cfj")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vis", default="")
    a = ap.parse_args()

    T = pickle.load(open(a.mean, "rb"))
    ref, refmk, bounds, px = T["im"], T["mk"], T["bounds"], T["px"]

    FM.set_class(a.cls)
    TF, TL = SP.texels(sub_sail=16)
    _, _, _, gi = head_frame(TF, TL, 1.0)
    main = gi == SP.GROUPS.index("mainsail")
    TFm, TLm = TF[main], TL[main]
    corp = {(int(c["win"]), int(c["frame"]), int(c["obj"])): c
            for c in pickle.load(open(a.rows, "rb"))}
    sol = load_solves(a.fits)
    keys = [tuple(k) for k in pickle.load(open(a.keys, "rb"))]

    C = []
    for k in keys:
        got = crop_of_key(corp[k])
        if got is None:
            continue
        boat, img, shp = got
        p = np.asarray(sol[k][0], float)
        ms = FM.group_masks(p, shp, exact=True, keys=("mainsail",))["mainsail"]
        imf = img.astype(np.float32)
        med = np.median(imf[boat], axis=0)
        imf = np.clip(imf*(128.0/np.maximum(med, 1.0)), 0, 255).astype(np.uint8)
        ch, mk, det = rectify_to(imf, ms & boat, p, TFm, TLm, bounds, px)
        kp, de = feats(ch, mk)
        C.append(dict(key=k, im=ch, mk=mk, kp=kp, de=de))
    print(f"{len(C)} sails\n")
    print(f"{'pass':>5} {'mean |warp|':>12} {'rms warp':>10} "
          f"{'common mode':>12} {'residual rms':>13} {'resid photo':>12}")

    for it in range(a.iters):
        R = dict(im=ref, mk=refmk)
        R["kp"], R["de"] = feats(ref, refmk)
        shared = refmk.copy()
        for c in C:
            m = refmk & c["mk"]
            g0, _ = global_init(R, c, px)
            f, _ = block_fast(ref, c["im"], m, g0, rad=16)
            f = dense_refine(ref, c["im"], f)
            f, _ = robust_flow(ref, refmk, c["im"], c["mk"], f, a.sigma)
            c["flow"] = f
            c["resid"] = photo(ref, remap_by(c["im"], f), m)
            shared &= c["mk"]
        if shared.sum() < 500:
            print("  shared region collapsed"); break
        FL = np.stack([c["flow"] for c in C])
        fbar = FL.mean(0)
        mag = np.hypot(FL[..., 0], FL[..., 1])[:, shared]
        common = float(np.hypot(fbar[..., 0], fbar[..., 1])[shared].mean())
        resid = FL - fbar[None]
        rres = float(np.sqrt((np.hypot(resid[..., 0],
                                       resid[..., 1])[:, shared]**2).mean()))
        print(f"{it+1:5d} {mag.mean():12.2f} "
              f"{np.sqrt((mag**2).mean()):10.2f} {common:12.2f} "
              f"{rres:13.2f} {np.median([c['resid'] for c in C]):12.2f}")
        # move the template by -fbar so the next pass's warps have zero mean
        ref = remap_by(ref, -fbar)
        refmk = remap_by(refmk.astype(np.uint8)*255, -fbar) > 127
        # rebuild appearance from the re-aligned sails
        ims = [remap_by(c["im"], c["flow"] - fbar) for c in C]
        mks = [remap_by(c["mk"].astype(np.uint8)*255, c["flow"] - fbar) > 127
               for c in C]
        st = np.stack(ims).astype(np.float32); mm = np.stack(mks)
        import warnings
        o = np.zeros((px, px, 3), np.float32)
        for ch_ in range(3):
            q = st[..., ch_].copy(); q[~mm] = np.nan
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                o[..., ch_] = np.nan_to_num(np.nanmedian(q, 0))
        ok = (mm.sum(0) >= max(3, 0.5*len(C))) & refmk
        ref = np.clip(o, 0, 255).astype(np.uint8); ref[~ok] = (16, 16, 16)
        refmk = ok

    def sharp(img, m):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return float(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)[m],
                              cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)[m]).mean())
    old = pickle.load(open(a.mean, "rb"))
    print(f"\ntemplate sharpness {sharp(old['im'], old['mk']):.2f} -> "
          f"{sharp(ref, refmk):.2f}, cells {int(old['mk'].sum()):,} -> "
          f"{int(refmk.sum()):,}")
    pickle.dump(dict(im=ref, mk=refmk, bounds=bounds, px=px, n=len(C)),
                open(a.out, "wb"))
    if a.vis:
        t0 = old["im"].copy()
        cv2.putText(t0, "before", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
        t1 = ref.copy()
        cv2.putText(t1, "atlas (warp-minimising)", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
        cv2.imwrite(a.vis, np.hstack([t0, np.full((px, 8, 3), 70, np.uint8),
                                      t1]))
        print(f"wrote {a.vis}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
