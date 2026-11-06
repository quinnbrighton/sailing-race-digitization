"""Two splats of the pink sail's top section, one per camber mesh.

Each boat is painted under the mesh it chose, so the arcs of the stripes
should curve one way in the first splat and the other way in the second. If
the camber sign carries real geometry that is what it must look like; if it
does not, the two will be the same picture twice.

Painted at a fine texel density but only on the mainsail head -- the whole
mesh at this density is 100k texels, and all but the head of it is cloth
that would be averaged over boats whose heads disagree.
"""
from __future__ import annotations

import argparse
import pickle

import cv2
import numpy as np

import fit_mesh_to_mask as FM
import splat_mesh as SP
from splat_colour_split import load_solves
from splat_cycle import crop_of_key
from splat_robust import paint_robust, reduce_robust


def head_frame(TF, TL, frac):
    gi = np.zeros(len(TF), np.int8)
    for k, key in enumerate(SP.GROUPS):
        lo, hi = FM.G[key]
        gi[(TF[:, 0] >= lo) & (TF[:, 0] < hi)] = k
    main = gi == SP.GROUPS.index("mainsail")
    pos = (FM.V0[TF] * TL[..., None]).sum(1)
    P = pos[main]
    _, _, Vt = np.linalg.svd(P - P.mean(0), full_matrices=False)
    nrm = Vt[2]
    tack = P[np.argmin(P[:, 2])]; head = P[np.argmax(P[:, 2])]
    up = head - tack; up -= (up @ nrm) * nrm; up /= np.linalg.norm(up)
    across = np.cross(nrm, up); across /= np.linalg.norm(across)
    if np.median((P - tack) @ across) < 0:
        across = -across
    su = (pos - tack) @ across; sv = (pos - tack) @ up
    top = main & (sv >= sv[main].max() * (1.0 - frac))
    return top, su, sv, gi


def chart(tex, cov, su, sv, px=460, zoom=1):
    """Rasterise the head texels into their own orthographic sail plane.

    Each chart cell takes its colour from the NEAREST texel, with a distance
    cut so cells off the cloth stay background. Scattering texels into cells
    instead leaves most of a reasonably sized chart empty -- the texels are
    not uniformly spread in the sail plane -- and inpainting those holes
    invents most of the picture, which renders a good splat as a black smear.
    """
    from scipy.spatial import cKDTree

    idx = np.where(cov)[0]
    pts = np.stack([su[idx], sv[idx]], 1)
    u0, u1 = su.min(), su.max(); v0, v1 = sv.min(), sv.max()
    asp = (u1 - u0) / max(v1 - v0, 1e-9)
    W = max(int(px * asp), 40)
    gu, gv = np.meshgrid(np.linspace(u0, u1, W), np.linspace(v1, v0, px))
    d, j = cKDTree(pts).query(np.stack([gu.ravel(), gv.ravel()], 1))
    # a cell further from any texel than the local texel spacing is not cloth
    step = np.sqrt((u1 - u0) * (v1 - v0) / max(len(pts), 1))
    out = np.full((px * W, 3), 20, np.float32)
    good = d < 2.0 * step
    out[good] = tex[idx][j[good]]
    out = np.clip(out, 0, 255).astype(np.uint8).reshape(px, W, 3)
    print(f"    chart {px}x{W}, {good.mean()*100:.0f}% of cells on cloth",
          flush=True)
    if zoom != 1:
        out = cv2.resize(out, (W * zoom, px * zoom),
                         interpolation=cv2.INTER_LANCZOS4)
    return out, good.reshape(px, W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", required=True)
    ap.add_argument("--fits", action="append", required=True)
    ap.add_argument("--frac", type=float, default=0.33)
    ap.add_argument("--sub-sail", type=int, default=16)
    ap.add_argument("--margin", type=float, default=0.02,
                    help="minimum relative gap between the two meshes")
    ap.add_argument("--keep-best", type=float, default=0.6,
                    help="fraction of each group kept, best residual first")
    ap.add_argument("--cap", type=int, default=400)
    ap.add_argument("--keep", type=float, default=0.6)
    ap.add_argument("--quality", default="",
                    help="per-boat frame quality; enables the ppt gate")
    ap.add_argument("--ppt-q", type=float, default=0.0,
                    help="keep boats above this quantile of pixels-per-texel")
    ap.add_argument("--obs", default="",
                    help="per-boat mesh separation; enables the oblique gate")
    ap.add_argument("--min-sep", type=float, default=0.0,
                    help="px the two meshes must separate on the head for a "
                         "view to carry camber information at all")
    ap.add_argument("--cls", default="cfj")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    FM.set_class(a.cls)
    TF, TL = SP.texels(sub_sail=a.sub_sail)
    top, su, sv, gi = head_frame(TF, TL, a.frac)
    TFh, TLh = TF[top], TL[top]
    suh, svh = su[top], sv[top]
    print(f"{int(top.sum()):,} head texels at sub_sail={a.sub_sail}",
          flush=True)

    pools = []
    for spec in a.fits:
        g, cpath = spec.split("::")
        corp = {(int(c["win"]), int(c["frame"]), int(c["obj"])): c
                for c in pickle.load(open(cpath, "rb"))}
        pools.append((load_solves(g), corp))

    S = [r for r in pickle.load(open(a.scan, "rb")) if not r.get("skip")]
    for r in S:
        mean = 0.5 * (r["e_pos"] + r["e_neg"])
        r["marg"] = abs(r["e_pos"] - r["e_neg"]) / max(mean, 1e-9)
        r["win"] = +1.0 if r["e_pos"] < r["e_neg"] else -1.0
        r["best"] = min(r["e_pos"], r["e_neg"])
    if a.quality and a.ppt_q > 0:
        Q = {tuple(r["key"]): r for r in pickle.load(open(a.quality, "rb"))
             if not r.get("bad")}
        for r in S:
            r["ppt"] = Q.get(tuple(r["key"]), {}).get("ppt", np.nan)
        S = [r for r in S if np.isfinite(r["ppt"])]
        cut = np.quantile([r["ppt"] for r in S], a.ppt_q)
        n0 = len(S)
        S = [r for r in S if r["ppt"] >= cut]
        print(f"pixels-per-texel gate at {cut:.3f}: {len(S)} of {n0} boats "
              f"(the head is what limits this splat, not the texel grid)",
              flush=True)
    if a.obs and a.min_sep > 0:
        O = {tuple(r["key"]): r["sep"]
             for r in pickle.load(open(a.obs, "rb"))}
        n0 = len(S)
        S = [r for r in S if O.get(tuple(r["key"]), 0.0) >= a.min_sep]
        print(f"oblique gate at {a.min_sep:.2f} px of mesh separation: "
              f"{len(S)} of {n0} boats kept (the rest are square-on, where "
              f"the two meshes land on the same pixels)", flush=True)

    print(f"{len(S)} pink boats scored; "
          f"{sum(1 for r in S if r['win'] > 0)} choose port-bowing, "
          f"{sum(1 for r in S if r['win'] < 0)} starboard-bowing", flush=True)

    panes, info = [], []
    for cs in (+1.0, -1.0):
        grp = [r for r in S if r["win"] == cs and r["marg"] >= a.margin]
        grp.sort(key=lambda r: r["best"])
        grp = grp[:max(int(len(grp) * a.keep_best), 1)]
        picks = []
        for r in grp:
            k = tuple(r["key"])
            for sol, corp in pools:
                if k in sol and k in corp:
                    picks.append(dict(win=k[0], frame=k[1], obj=k[2],
                                      p1=np.asarray(sol[k][0], float),
                                      goose=False, key=k))
                    break
        if not picks:
            continue
        FM.set_camber(cs)
        buf, wbuf, cnt, seen = paint_robust(
            SP.from_corpus(picks, [c for _, c in pools][0]
                           if len(pools) == 1 else
                           {k: v for _, c in pools for k, v in c.items()},
                           pose="p1"),
            TFh, TLh, np.zeros(len(TFh), bool), cap=a.cap)
        FM.set_camber(0)
        tex = reduce_robust(buf, wbuf, cnt, keep=a.keep)
        cov = cnt > 0
        im, m = chart(tex, cov, suh, svh)
        side = "PORT" if cs > 0 else "STARBOARD"
        info.append((cs, len(picks), int(cov.sum()),
                     float(np.median(cnt[cov])) if cov.any() else 0.0))
        hdr = np.full((44, im.shape[1], 3), 16, np.uint8)
        cv2.putText(hdr, f"camber {cs:+.0f}  bows {side}   n={len(picks)}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                    (63, 81, 232) if cs > 0 else (225, 125, 47), 2,
                    cv2.LINE_AA)
        panes.append(np.vstack([hdr, im]))
        pickle.dump(dict(TF=TFh, TL=TLh, tex=tex, seen=seen,
                         gi=gi[top], n=len(picks), cs=cs),
                    open(a.out.replace(".png", f"_{int(cs):+d}.pkl"), "wb"))

    h = max(p.shape[0] for p in panes)
    panes = [np.vstack([p, np.full((h-p.shape[0], p.shape[1], 3), 16,
                                   np.uint8)]) for p in panes]
    cv2.imwrite(a.out, np.hstack([panes[0],
                                  np.full((h, 14, 3), 70, np.uint8),
                                  panes[1]]))
    for cs, n, c, md in info:
        print(f"camber {cs:+.0f}: {n} boats, {c:,} head texels painted, "
              f"median {md:.0f} views each")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
