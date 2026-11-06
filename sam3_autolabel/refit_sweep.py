"""Re-fit a boat from MANY seeds instead of refining from one.

The failure this exists for: a boat pointing toward the camera has a short
hull and a full-height mast. A local refinement started from a beam-on seed
cannot get there -- yaw would have to swing through poses that score worse on
the way -- so it buys the short hull by raising the camera elevation and
foreshortening the mast instead. Both explain the silhouette; only one is the
boat.

So yaw and elevation are swept, each seed is refined with the same objective
and the same keypoint priors, and the candidates are scored BY THE SPLAT --
hue-invariant, over the whole surface -- because the silhouette is the thing
that could not tell them apart in the first place.
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle

import cv2
import numpy as np

import fit_mesh_to_mask as FM
import keypoints as KP
import part_seg as PS
import splat_mesh as SP
from hires_agree import hue_invariant
from masttip_human import TinyTip
from rig_refit import CFG, find


def surface_err(p, img_f, boat, TF, TL, tex, cov, gi, sail_only=False, w=None,
                trim=0.0, expect=None):
    """trim: fraction of the WORST-disagreeing texels to ignore.

    A crew member, spray, or a neighbouring boat's sail overlapping the crop
    puts a handful of texels wildly off, and under a plain mean those few
    drag the pose until it appeases pixels that are not the boat at all.
    Dropping the worst tail makes the cost care about the body of the
    surface instead. It is NOT the same as trimming when painting, which
    lets each texel pick its own contributors and injects spatially
    incoherent noise; here one pose is scored and the same tail is dropped
    across the whole boat.
    """
    shp = boat.shape
    u, v, d, _ = FM.project_full(p)
    zb = SP.zbuffer(p, shp)
    tu = (u[TF] * TL).sum(1); tv = (v[TF] * TL).sum(1); tz = (d[TF] * TL).sum(1)
    xi = np.round(tu).astype(int); yi = np.round(tv).astype(int)
    ok = (xi >= 0) & (xi < shp[1]) & (yi >= 0) & (yi < shp[0])
    vis = np.zeros(len(TF), bool)
    vis[ok] = tz[ok] <= zb[yi[ok], xi[ok]] + 0.06
    vis &= ok & boat[np.clip(yi, 0, shp[0] - 1), np.clip(xi, 0, shp[1] - 1)]
    m = vis & cov
    if sail_only:
        m = m & np.isin(gi, [SP.GROUPS.index("mainsail"), SP.GROUPS.index("jib")])
    if m.sum() < 150:
        return float("inf")
    col = SP.sample(img_f, tu, tv)
    dif = hue_invariant(col[m], tex[m])
    if trim > 0.0 and len(dif) > 40:
        # Trim on residual RELATIVE to how much this texel normally
        # disagrees. Trimming the raw residual discards the sail numbers,
        # class logos and coloured panels every time, because the fleet mean
        # cannot predict them and they carry high residual at ANY pose --
        # so the filter deletes exactly the structure that pins the fit.
        # Dividing by the expected disagreement leaves those texels in and
        # drops the ones that are unusually wrong HERE, which is what an
        # occluder looks like.
        score = dif if expect is None else dif / np.maximum(expect[m], 1e-3)
        k = max(int(round(len(dif) * (1.0 - trim))), 20)
        keep = np.argpartition(score, k - 1)[:k]
        dif = dif[keep]
        if w is not None:
            ww = w[m][keep]
            return float((dif * ww).sum() / max(ww.sum(), 1e-9))
        return float(dif.mean())
    if w is None:
        return float(dif.mean())
    # weighted toward the chroma-divergent texels, which hold the only
    # localised structure on an otherwise featureless white boat
    ww = w[m]
    return float((dif * ww).sum() / max(ww.sum(), 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True, help="win,frame,obj")
    ap.add_argument("--fits", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tex", required=True)
    ap.add_argument("--nets", required=True)
    ap.add_argument("--yaw", default="-60,-40,-20,0,20,40,60,180")
    ap.add_argument("--elev", default="8,14,20")
    ap.add_argument("--cls", default="cfj")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    FM.set_class(a.cls)
    keys, names, _ = KP.candidates(FM.V0, FM.G, FM.AXR)
    T = pickle.load(open(a.tex, "rb"))
    TF, TL, tex = T["TF"], T["TL"], T["tex"].astype(np.float32)
    gi, cov = T["gi"], T["seen"] > 0
    want = tuple(int(x) for x in a.key.split(","))
    corp = {(int(c["win"]), int(c["frame"]), int(c["obj"])): c
            for c in pickle.load(open(a.corpus, "rb"))}
    R = []
    for f in sorted(glob.glob(a.fits)):
        try:
            R.extend(pickle.load(open(f, "rb")))
        except Exception:
            pass
    rec = next(r for r in R if tuple(r["key"]) == want)
    c = corp[want]
    shp = tuple(int(v) for v in c["shape"]); npx = int(np.prod(shp))
    boat = np.unpackbits(c["boat"])[:npx].reshape(shp).astype(bool)
    ign = np.unpackbits(c["ign"])[:npx].reshape(shp).astype(bool)
    obs = boat & ~ign
    img = cv2.imdecode(np.frombuffer(c["jpg"], np.uint8), cv2.IMREAD_COLOR)
    if img.shape[:2] != shp:
        img = cv2.resize(img, (shp[1], shp[0]))
    imf = img.astype(np.float32)
    med = np.median(imf[obs], axis=0)
    imf = imf * (128.0 / np.maximum(med, 1.0))[None, None, :]
    seg = PS.segment_boat(obs, c["hull_u8"].astype(np.float32) / 255.,
                          c["sail_u8"].astype(np.float32) / 255., None)
    oh, os_ = (seg["label"] == 0), (seg["label"] == 1)

    dev = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    import torch
    nets = {}
    for p_, cfg in CFG.items():
        path = os.path.join(a.nets, cfg["ckpt"])
        if os.path.exists(path):
            n_ = TinyTip().to(dev)
            n_.load_state_dict(torch.load(path, map_location=dev,
                                          weights_only=False)["model"])
            n_.eval(); nets[p_] = n_

    p_cur = np.asarray(rec["p_fin"], float)
    u, v, _, _ = FM.project_full(p_cur)
    base = KP.positions(np.stack([u, v], 1), keys)
    pri, det = [], {}
    for pname, nnet in nets.items():
        ki = names.index(pname)
        uvp, conc = find(nnet, img, base[ki], dev)
        det[pname] = (uvp, float(conc))
        if conc >= CFG[pname]["gate"]:
            pri.append((keys[ki], uvp, CFG[pname]["w"]))

    def score(p, tag):
        pr = FM.silhouette_parts(p, shp, exact=True, split=True)
        hu = float(FM.iou(pr["hull"], oh, ign)); sa = float(FM.iou(pr["sail"], os_, ign))
        e = surface_err(p, imf, obs, TF, TL, tex, cov, gi)
        es = surface_err(p, imf, obs, TF, TL, tex, cov, gi, sail_only=True)
        uu, vv, _, _ = FM.project_full(p)
        q = KP.positions(np.stack([uu, vv], 1), keys)
        kpe = [float(np.linalg.norm(q[names.index(pn)] - det[pn][0]))
               for pn in det if det[pn][1] >= CFG[pn]["gate"]]
        mast = float(np.linalg.norm(q[names.index("mast_top")]
                                    - q[names.index("mast_base")]))
        hull = float(np.linalg.norm(q[names.index("bow")] - q[names.index("stern")]))
        return dict(tag=tag, p=p, hull_iou=hu, sail_iou=sa, surf=e, surf_sail=es,
                    kp=float(np.mean(kpe)) if kpe else np.nan,
                    yaw=float(np.degrees(p[0]) % 360),
                    elev=float(np.degrees(p[1])), mast_px=mast, hull_px=hull)

    cands = [score(p_cur, "current")]
    for dy in [float(x) for x in a.yaw.split(",")]:
        for el in [float(x) for x in a.elev.split(",")]:
            q = p_cur.copy()
            q[0] += np.radians(dy); q[1] = np.radians(el)
            p_, _ = FM.fit_seeded(obs, q, obs_hull=oh, obs_sail=os_, obs_any=obs,
                                  ignore=ign, kp_priors=pri or None)
            cands.append(score(p_, f"yaw{dy:+.0f} elev{el:.0f}"))
    cands.sort(key=lambda d: d["surf"])
    print(f"boat {want}; {len(pri)} rig points used as priors\n")
    print(f"  {'seed':16s} {'surf':>6s} {'sail':>6s} {'hull IoU':>9s} "
          f"{'sail IoU':>9s} {'kp px':>6s} {'yaw':>6s} {'elev':>5s} "
          f"{'mast px':>8s} {'hull px':>8s}")
    for d in cands[:10]:
        print(f"  {d['tag']:16s} {d['surf']:6.1f} {d['surf_sail']:6.1f} "
              f"{d['hull_iou']:9.3f} {d['sail_iou']:9.3f} {d['kp']:6.1f} "
              f"{d['yaw']:6.1f} {d['elev']:5.1f} {d['mast_px']:8.1f} "
              f"{d['hull_px']:8.1f}")
    cur = cands[[d["tag"] for d in cands].index("current")]
    best = cands[0]
    print(f"\n  current:  surf {cur['surf']:.1f}  hull IoU {cur['hull_iou']:.3f}  "
          f"mast {cur['mast_px']:.0f} px  hull {cur['hull_px']:.0f} px  "
          f"elev {cur['elev']:.1f}")
    print(f"  best:     surf {best['surf']:.1f}  hull IoU {best['hull_iou']:.3f}  "
          f"mast {best['mast_px']:.0f} px  hull {best['hull_px']:.0f} px  "
          f"elev {best['elev']:.1f}  [{best['tag']}]")
    if a.out:
        t = img.copy()
        for d, col in ((cur, (70, 70, 235)), (best, (90, 230, 120))):
            s_ = FM.silhouette_parts(d["p"], shp, exact=True, split=True)
            for part in ("hull", "sail"):
                cs, _ = cv2.findContours(s_[part].astype(np.uint8),
                                         cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(t, cs, -1, col, 1, cv2.LINE_AA)
        ys, xs = np.where(obs)
        t = t[max(ys.min() - 6, 0):ys.max() + 6, max(xs.min() - 6, 0):xs.max() + 6]
        f = 520.0 / max(t.shape[0], 1)
        t = cv2.resize(t, (max(int(t.shape[1] * f), 1), 520),
                       interpolation=cv2.INTER_CUBIC)
        pan = np.full((t.shape[0] + 34, max(t.shape[1], 520), 3), 18, np.uint8)
        pan[:t.shape[0], :t.shape[1]] = t
        cv2.putText(pan, f"red: current (elev {cur['elev']:.0f}, mast "
                    f"{cur['mast_px']:.0f}px)   green: swept (elev "
                    f"{best['elev']:.0f}, mast {best['mast_px']:.0f}px)",
                    (4, t.shape[0] + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                    (225, 225, 225), 1, cv2.LINE_AA)
        cv2.imwrite(a.out, pan)
        print(f"  wrote {a.out}")


if __name__ == "__main__":
    main()
