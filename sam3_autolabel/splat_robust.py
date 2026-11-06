"""Robust per-texel aggregation: median and trimmed mean instead of the mean.

A texel's colour is currently a weighted mean over every boat that saw it, so
a handful of wrong poses drag it and the texture blurs. The acceptance gate
attacks that by throwing whole boats away, which is blunt -- a boat can be
well posed over its hull and wrong at the masthead, and the gate either keeps
all of it or none. Trimming per texel removes the bad CONTRIBUTIONS instead
of the bad boats, so a boat can contribute where it is right.

The trim is by distance from the texel's own median colour, not per channel
independently: trimming channels separately can invent a colour that no
contributor ever saw. Weights are kept -- bigger boats really do carry
sharper pixels -- so survivors are combined by the same weighted mean as
before. Median is the trim=0 limit, the existing mean is trim=1.

Memory is the reason this is a separate painter: it holds every contribution
rather than a running sum, so views per texel are capped.
"""
from __future__ import annotations

import argparse
import pickle

import cv2
import numpy as np

import fit_mesh_to_mask as FM
import splat_mesh as SP


def paint_robust(samples, TF, TL, jib_t, keep=0.6, cap=2200, no_goose=False):
    """keep: the central FRACTION of contributions to average (1.0 = mean)."""
    n = len(TF)
    buf = np.zeros((n, cap, 3), np.float16)
    wbuf = np.zeros((n, cap), np.float16)
    cnt = np.zeros(n, np.int32)
    seen = np.zeros(n, np.int32)
    for sm in samples:
        boat, img = sm["boat"], sm["img"]
        if img is None or boat is None or not boat.any():
            continue
        if img.shape[:2] != boat.shape:
            img = cv2.resize(img, (boat.shape[1], boat.shape[0]))
        img = img.astype(np.float32)
        med = np.median(img[boat], axis=0)
        img = img * (128.0 / np.maximum(med, 1.0))[None, None, :]
        p = np.asarray(sm["p"], float)
        u, v, d, _ = FM.project_full(p)
        zb = SP.zbuffer(p, boat.shape)
        tu = (u[TF] * TL).sum(1); tv = (v[TF] * TL).sum(1)
        tz = (d[TF] * TL).sum(1)
        h, w = boat.shape
        xi = np.round(tu).astype(int); yi = np.round(tv).astype(int)
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        vis = np.zeros(n, bool)
        vis[ok] = tz[ok] <= zb[yi[ok], xi[ok]] + 0.06
        vis &= ok & boat[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)]
        if sm.get("goose") and not no_goose:
            vis[jib_t] = False
        col = SP.sample(img, tu, tv)
        wt = min(float(p[4]), SP.WEIGHT_SCALE_CAP) ** 2 / 1e4
        idx = np.where(vis & (cnt < cap))[0]
        if not len(idx):
            continue
        buf[idx, cnt[idx]] = col[idx].astype(np.float16)
        wbuf[idx, cnt[idx]] = np.float16(wt)
        cnt[idx] += 1
        seen[vis] += 1
    return buf, wbuf, cnt, seen


def mirror_fold(tex, cov, sail, mj, mw):
    """Average each texel with its mirror partner, hull/mast/rudder only.

    The production painter does this and it halves the noise on those parts;
    leaving it out made the robust textures look far noisier than they are
    and made their hull detail -- the noise floor everything else is measured
    against -- meaningless. The sails are NOT folded: they are genuinely
    asymmetric.
    """
    tm = (tex[mj] * mw[..., None]).sum(1)
    cm = (cov[mj] * mw).sum(1)
    out = tex.copy()
    both = (~sail) & cov & (cm > 1e-6)
    out[both] = 0.5 * (tex[both] + tm[both])
    return out


def reduce_robust(buf, wbuf, cnt, keep=0.6):
    n = len(cnt)
    tex = np.zeros((n, 3), np.float32)
    for i in np.where(cnt > 0)[0]:
        c = int(cnt[i])
        V = buf[i, :c].astype(np.float32)
        W = wbuf[i, :c].astype(np.float32)
        if c <= 2 or keep >= 1.0:
            tex[i] = (V * W[:, None]).sum(0) / max(W.sum(), 1e-6)
            continue
        med = np.median(V, axis=0)
        dist = np.abs(V - med).sum(1)
        k = max(int(round(c * keep)), 1)
        sel = np.argpartition(dist, k - 1)[:k]
        Vs, Ws = V[sel], W[sel]
        tex[i] = (Vs * Ws[:, None]).sum(0) / max(Ws.sum(), 1e-6)
    return tex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solves", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--scores", default="",
                    help="per-boat scores; with --keep-boats, gate on them")
    ap.add_argument("--keep-boats", type=float, default=1.0)
    ap.add_argument("--keeps", default="1.0,0.8,0.6,0.4,0.2")
    ap.add_argument("--min-scale", type=float, default=15.0)
    ap.add_argument("--cap", type=int, default=2200)
    ap.add_argument("--cls", default="cfj")
    ap.add_argument("--out-prefix", default="")
    a = ap.parse_args()

    FM.set_class(a.cls)
    TF, TL = SP.texels()
    gi = np.zeros(len(TF), np.int8)
    for k, key in enumerate(SP.GROUPS):
        lo, hi = FM.G[key]
        gi[(TF[:, 0] >= lo) & (TF[:, 0] < hi)] = k
    jib_t = gi == SP.GROUPS.index("jib")
    sailt = np.isin(gi, [SP.GROUPS.index("mainsail"), SP.GROUPS.index("jib")])
    pos = (FM.V0[TF] * TL[..., None]).sum(1)
    mj, mw = SP.mirror_resample(pos)

    from splat_colour_split import load_solves
    corp = {(int(c["win"]), int(c["frame"]), int(c["obj"])): c
            for c in pickle.load(open(a.corpus, "rb"))}
    sol = load_solves(a.solves)
    gate = None
    if a.scores and a.keep_boats < 1.0:
        SC = [r for r in pickle.load(open(a.scores, "rb"))
              if np.isfinite(r.get("disc", np.nan))]
        D = np.array([r["disc"] for r in SC])
        cut = float(np.quantile(D, 1.0 - a.keep_boats))
        gate = {tuple(r["key"]) for r in SC if r["disc"] >= cut}
        print(f"boat gate: {len(gate)} of {len(SC)} at disc >= {cut:.3f}")
    picks = []
    for key, (p, r, extra) in sol.items():
        if key not in corp or p[4] < a.min_scale:
            continue
        if gate is not None and key not in gate:
            continue
        picks.append(dict(win=key[0], frame=key[1], obj=key[2], p1=p,
                          goose=False, key=key))
    print(f"{len(picks)} boats", flush=True)

    print("painting (holds every contribution, so this is the slow part)",
          flush=True)
    buf, wbuf, cnt, seen = paint_robust(
        SP.from_corpus(picks, corp, pose="p1"), TF, TL, jib_t, cap=a.cap)
    full = int((cnt >= a.cap).sum())
    print(f"  contributions per texel: median {np.median(cnt[cnt>0]):.0f}, "
          f"max {cnt.max()}  ({full} texels hit the cap)", flush=True)

    from tex_detail import detail
    print(f"\n{'keep':>6s} {'sail':>8s} {'hull':>8s} {'structure':>10s}  note")
    for kf in [float(x) for x in a.keeps.split(",")]:
        tex = reduce_robust(buf, wbuf, cnt, keep=kf)
        cov = cnt > 0
        tex = mirror_fold(tex, cov, sailt, mj, mw)
        T = dict(TF=TF, TL=TL, tex=tex, seen=seen, gi=gi, n=len(picks),
                 keep=kf)
        s, h, _ = detail(T, a.cls)
        note = ("the current mean" if kf >= 1.0
                else "median-like" if kf <= 0.2 else "")
        print(f"{kf:6.2f} {s:8.1f} {h:8.1f} {s-h:10.1f}  {note}")
        if a.out_prefix:
            pickle.dump(T, open(f"{a.out_prefix}{int(kf*100):03d}.pkl", "wb"))


if __name__ == "__main__":
    main()
