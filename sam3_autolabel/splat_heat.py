"""Where does one good boat's COLOUR disagree with the fleet splat?

The splat is an average, so anything a boat does not share with the fleet is
averaged away: its masthead colour, its sail number, its hull graphics. Those
are exactly the places where the splat cannot represent that boat -- and they
are the places that carry its identity.

Disagreement is measured in CHROMA, not brightness: both colours go to CIE Lab
and only the (a, b) distance is kept, so a boat that is simply lit brighter
than the fleet average does not light up the whole hull. A good boat is used
on purpose -- one whose pose is trusted -- so the heat shows colour difference
rather than misregistration.
"""
from __future__ import annotations

import argparse
import glob
import pickle

import cv2
import numpy as np

import fit_mesh_to_mask as FM
import splat_mesh as SP


def lab_ab(bgr):
    """(a, b) of CIE Lab for an N x 3 array of BGR floats."""
    x = np.clip(np.asarray(bgr, np.float32), 0, 255).reshape(-1, 1, 3)
    lab = cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_BGR2LAB)
    return lab.reshape(-1, 3)[:, 1:].astype(np.float32) - 128.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--fits", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tex", required=True)
    ap.add_argument("--max-kp", type=float, default=4.0)
    ap.add_argument("--rank", type=int, default=0,
                    help="0 = the contributor that agrees best overall")
    ap.add_argument("--vmax", type=float, default=24.0, help="heat scale, Lab units")
    ap.add_argument("--cls", default="cfj")
    ap.add_argument("--out", required=True)
    ap.add_argument("--crop-out", default="")
    a = ap.parse_args()

    FM.set_class(a.cls)
    T = pickle.load(open(a.tex, "rb"))
    TF, TL, tex = T["TF"], T["TL"], T["tex"].astype(np.float32)
    gi, cov = T["gi"], T["seen"] > 0
    jib_t = gi == SP.GROUPS.index("jib")

    rows = pickle.load(open(a.rows, "rb"))
    S = []
    for f in sorted(glob.glob(a.fits)):
        S.extend(pickle.load(open(f, "rb")))
    S = [o for o in S
         if np.mean([o[f"{p}_pri"] for p in SP.PTS if f"{p}_pri" in o]) <= a.max_kp]
    corp = {(int(c["win"]), int(c["frame"]), int(c["obj"])): c
            for c in pickle.load(open(a.corpus, "rb"))}
    N = [o for o in pickle.load(open(a.seeds, "rb")) if o["kp"] <= a.max_kp]
    for o in N:
        o["goose"] = "gooseneck" in o.get("pts", [])
    samples = SP.from_rows(S, rows) + SP.from_corpus(N, corp, pose="p_pri")

    A = pickle.load(open(a.audit, "rb"))
    # A "good boat": agrees with the texture overall and is big enough in frame
    # for its own markings to be resolved.
    good = sorted([r for r in A if r["scale"] > 25 and r["kp"] < 3],
                  key=lambda r: r["dis"])
    r = good[a.rank]
    print(f"{r['kind']} {r['key']}: disagreement {r['dis']:.1f}, "
          f"keypoint residual {r['kp']:.2f} px, scale {r['scale']:.0f} px/m")

    sm = samples[r["i"]]
    boat, img = sm["boat"], sm["img"]
    if img.shape[:2] != boat.shape:
        img = cv2.resize(img, (boat.shape[1], boat.shape[0]))
    imf = img.astype(np.float32) * (128.0 / max(float(np.median(img[boat])), 1.0))
    p = np.asarray(sm["p"], float)

    u, v, d, _ = FM.project_full(p)
    zb = SP.zbuffer(p, boat.shape)
    tu = (u[TF] * TL).sum(1); tv = (v[TF] * TL).sum(1); tz = (d[TF] * TL).sum(1)
    h, w = boat.shape
    xi = np.round(tu).astype(int); yi = np.round(tv).astype(int)
    ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    vis = np.zeros(len(TF), bool)
    vis[ok] = tz[ok] <= zb[yi[ok], xi[ok]] + 0.06
    vis &= ok & boat[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)]
    if sm.get("goose"):
        vis[jib_t] = False
    seen_here = vis & cov
    col = SP.sample(imf, tu, tv)
    dab = np.linalg.norm(lab_ab(col) - lab_ab(tex), axis=1)
    dab[~seen_here] = 0.0

    heat = cv2.applyColorMap(
        np.clip(dab / a.vmax * 255, 0, 255).astype(np.uint8).reshape(-1, 1),
        cv2.COLORMAP_INFERNO).reshape(-1, 3).astype(np.float32)
    heat[~seen_here] = 18.0
    pickle.dump(dict(TF=TF, TL=TL, tex=heat, gi=gi,
                     seen=np.where(seen_here, 1, 0).astype(np.int32),
                     n=1), open(a.out, "wb"))
    for k, key in enumerate(SP.GROUPS):
        m = seen_here & (gi == k)
        if m.sum() > 50:
            print(f"  {key:9s} chroma disagreement mean {dab[m].mean():5.1f}  "
                  f"90th {np.percentile(dab[m], 90):5.1f}  "
                  f"over {m.sum():5d} texels")
    print(f"wrote {a.out}  (scale 0-{a.vmax:.0f} Lab chroma units)")

    if a.crop_out:
        ys, xs = np.where(boat)
        x0, y0 = max(xs.min() - 4, 0), max(ys.min() - 4, 0)
        x1, y1 = min(xs.max() + 4, w), min(ys.max() + 4, h)
        pix = np.full((h, w, 3), 18, np.float32)
        hit = np.zeros((h, w), bool)
        order = np.argsort(-tz)
        order = order[seen_here[order]]
        for dx in (0, 1):
            for dy in (0, 1):
                px = np.clip(np.floor(tu - 0.5).astype(int) + dx, 0, w - 1)
                py = np.clip(np.floor(tv - 0.5).astype(int) + dy, 0, h - 1)
                pix[py[order], px[order]] = heat[order]
                hit[py[order], px[order]] = True
        panes = [img[y0:y1, x0:x1],
                 np.clip(pix[y0:y1, x0:x1], 0, 255).astype(np.uint8)]
        out = []
        for t in panes:
            f = 420.0 / max(t.shape[0], 1)
            out.append(cv2.resize(t, (max(int(t.shape[1] * f), 1), 420),
                                  interpolation=cv2.INTER_NEAREST))
        W = sum(t.shape[1] for t in out) + 8
        S_ = np.full((452, W, 3), 16, np.uint8)
        x = 0
        for t in out:
            S_[:420, x:x + t.shape[1]] = t
            x += t.shape[1] + 8
        cv2.putText(S_, "the boat        chroma disagreement with the fleet "
                    "splat (dark = agrees)", (6, 440),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (215, 215, 215), 1,
                    cv2.LINE_AA)
        cv2.imwrite(a.crop_out, S_)
        print(f"wrote {a.crop_out}")


if __name__ == "__main__":
    main()
