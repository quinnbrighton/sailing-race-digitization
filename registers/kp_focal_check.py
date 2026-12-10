"""What pins the focal length, and does the camera need to climb or tilt?  python kp_focal_check.py MEAS.npz SOLVE_DIR
SOLVE_DIR holds solves of the clip at fixed focal lengths (f<focal>_tracks.npz, f<focal>_camera.npz from kp_topdown.py).
"""
from __future__ import annotations

import glob
import sys

import numpy as np
import torch

from kp_topdown import KP_DIR, far_field, fit_layout


def aspect(med: np.ndarray, pts: np.ndarray, seen: np.ndarray) -> float:
    """Signed width of the boat relative to its height, against the layout (1 = seen square-on, 0 = end-on)."""
    use = seen if seen.sum() >= 8 else np.ones(len(med), bool)
    a = np.c_[med[use], np.ones(use.sum())]
    m = np.linalg.lstsq(a, pts[use], rcond=None)[0][:2].T  # image = m @ layout
    up = m[:, 1] / np.linalg.norm(m[:, 1])
    across = np.array([up[1], -up[0]])
    return float(m[:, 0] @ across / np.linalg.norm(m[:, 1]))


def main() -> None:
    z = np.load(sys.argv[1])
    med = torch.load(f"{KP_DIR}/kp.pt", weights_only=False)["med"]
    kp, seen, tid = z["kp"], z["agree"] > 0.5, z["track"]
    s0, step, ns = int(z["s0"]), int(z["step"]), int(z["ns"])
    samp = ((z["frame"] - s0) // step).astype(int)
    fits = [fit_layout(med, p, s) for p, s in zip(kp, seen)]
    mast = np.array([q[0] for q in fits])
    foot = np.array([q[2] for q in fits])
    head = np.array([q[3] for q in fits])
    asp = np.array([aspect(med, p, s) for p, s in zip(kp, seen)])
    base = np.load(sorted(glob.glob(f"{sys.argv[2]}/f*_tracks.npz"))[0])
    det = base["det"][base["good"]]
    print(f"{len(det)} trusted detections of {len(np.unique(tid[det]))} boats")

    # 1. why mast lean is a weak ruler here
    lean = (head[det, 0] - foot[det, 0]) / (foot[det, 1] - head[det, 1])
    x = foot[det, 0] - 640
    sl, ic = np.polyfit(x, lean, 1)
    res = lean - (sl * x + ic)
    print(f"mast lean: boats span {np.quantile(x, 0.05):.0f} to {np.quantile(x, 0.95):.0f} px from the centre; the fitted lean changes by {np.degrees(sl * (np.quantile(x, 0.95) - np.quantile(x, 0.05))):.1f} deg across that span, scatter of single masts around the line {np.degrees(np.std(res)):.1f} deg; per-boat mean offsets {np.degrees(np.std([res[tid[det] == t].mean() for t in np.unique(tid[det])])):.1f} deg")
    xb = np.concatenate([x[tid[det] == t] - x[tid[det] == t].mean() for t in np.unique(tid[det])])
    lb = np.concatenate([lean[tid[det] == t] - lean[tid[det] == t].mean() for t in np.unique(tid[det])])
    slb = (xb * lb).sum() / (xb * xb).sum()
    boot = [np.polyfit(*(lambda i: (xb[i], lb[i]))(np.random.default_rng(j).integers(0, len(xb), len(xb))), 1)[0] for j in range(200)]
    print(f"   same fit inside each boat's own track (its average heel removed): each boat moves {np.median([np.ptp(x[tid[det] == t]) for t in np.unique(tid[det])]):.0f} px sideways in the frame (median); lean change across the span {np.degrees(slb * (np.quantile(x, 0.95) - np.quantile(x, 0.05))):.1f} deg (resampled {np.degrees(np.quantile(boot, 0.16) * (np.quantile(x, 0.95) - np.quantile(x, 0.05))):.1f} to {np.degrees(np.quantile(boot, 0.84) * (np.quantile(x, 0.95) - np.quantile(x, 0.05))):.1f})")
    for f in (1100, 1500, 2223):
        print(f"   a focal length of {f} px would mean a lean change of {np.degrees((np.quantile(x, 0.95) - np.quantile(x, 0.05)) / (f * f / 240)):.1f} deg across the span")

    # 2. heading from looks (aspect) against heading from travel, per focal length
    print("focal   corr(aspect, sideways share of travel)   median |aspect - k*sideways share|   speed along view / across view (median)")
    for p in sorted(glob.glob(f"{sys.argv[2]}/f*_tracks.npz"), key=lambda q: int(q.split("/f")[-1].split("_")[0])):
        f = int(p.split("/f")[-1].split("_")[0])
        tr, cam = np.load(p), np.load(p.replace("_tracks", "_camera"))
        a_all, s_all, va, vc = [], [], [], []
        for b in np.unique(tr["boat"]):
            m = tr["boat"] == b
            w, k, d, g = tr["world"][m], tr["sample"][m], tr["det"][m], tr["good"][m]
            if len(k) < 30:
                continue
            v = np.gradient(w, cam["tsec"][k], axis=0)
            los = w - cam["pos"][k]
            los /= np.hypot(*los.T)[:, None]
            lat = v[:, 0] * los[:, 1] - v[:, 1] * los[:, 0]
            along = (v * los).sum(1)
            sp = np.hypot(*v.T)
            ok = g & (sp > 0.15)
            a_all.append(asp[d][ok]); s_all.append((lat / np.maximum(sp, 1e-6))[ok]); va.append(np.abs(along[ok])); vc.append(np.abs(lat[ok]))
        a, s = np.concatenate(a_all), np.concatenate(s_all)
        sgn = np.sign(np.corrcoef(a, s)[0, 1])
        kfit = np.median(np.abs(a)) / np.median(np.abs(s))
        print(f"{f:>5}   {np.corrcoef(a, s)[0, 1]:+.3f}   {np.median(np.abs(a - sgn * kfit * s)):.3f}   {np.median(np.concatenate(va)) / np.median(np.concatenate(vc)):.2f}   ({len(a)} samples)")

    # 3. does the camera climb or tilt?  mast height = a * (waterline row - horizon row); a ~ 1 / camera height
    cam = np.load(f"{sys.argv[2]}/f1400_camera.npz")
    y0 = float(np.median(cam["y0"]))
    far = far_field(z["flow"], ns, np.full(ns, y0))
    sky = np.zeros(ns) if far is None else np.cumsum(far[:, 1])
    print(f"skyline (features above the horizon): {'not usable' if far is None else f'moves vertically over a range of {np.ptp(sky):.0f} px in the clip, {np.ptp(np.cumsum(far[:, 0])):.0f} px sideways'}; the solve applied a tilt of {np.ptp(cam['y0']):.1f} px")
    wnd = samp[det] // 50
    yf, ms, tk = foot[det, 1], mast[det], tid[det]

    def score(tilt: np.ndarray, free_height: bool, free_horizon: bool) -> float:
        """Leave-one-boat-out: median % miss in mast height."""
        out = []
        for t in np.unique(tk):
            tr_, te = tk != t, tk == t
            yy = yf - tilt[samp[det]]
            best = (np.inf, None)
            for c in np.arange(y0 - 120, y0 + 120, 2.0):
                pred = np.zeros(len(yy))
                for w in (np.unique(wnd) if free_height else [None]):
                    m = np.ones(len(yy), bool) if w is None else wnd == w
                    if (m & tr_).sum() < 5:
                        pred[m] = np.nan
                        continue
                    a = (ms[m & tr_] * (yy[m & tr_] - c)).sum() / ((yy[m & tr_] - c) ** 2).sum()
                    pred[m] = a * (yy[m] - c)
                sc = np.nanmedian(np.abs(pred[tr_] - ms[tr_]))
                if sc < best[0]:
                    best = (sc, pred)
            if free_horizon:  # horizon free per 10 s window as well
                pred = np.full(len(yy), np.nan)
                for w in np.unique(wnd):
                    m = wnd == w
                    if (m & tr_).sum() < 20 or np.ptp(yy[m & tr_]) < 60:
                        continue
                    k1, k0 = np.polyfit(yy[m & tr_], ms[m & tr_], 1)
                    pred[m] = k1 * yy[m] + k0
                best = (0, pred)
            out.append(np.abs(best[1][te] / ms[te] - 1))
        return float(np.nanmedian(np.concatenate(out)) * 100)

    zero = np.zeros(ns)
    print("mast-height miss on a boat left out of the fit (median %):")
    print(f"   fixed height, fixed pitch                         {score(zero, False, False):.1f}")
    print(f"   height free every 10 s, fixed pitch (as solved)   {score(zero, True, False):.1f}")
    print(f"   fixed height, pitch from the skyline              {score(sky, False, False):.1f}")
    print(f"   height free every 10 s, pitch from the skyline    {score(sky, True, False):.1f}")
    print(f"   height and pitch both free every 10 s (boats only) {score(zero, True, True):.1f}")
    for w in np.unique(wnd):
        m = wnd == w
        if m.sum() >= 20:
            k1, k0 = np.polyfit(yf[m], ms[m], 1)
            k1s, k0s = np.polyfit(yf[m] - sky[samp[det][m]], ms[m], 1)
            print(f"   {w * 10:>2}-{w * 10 + 10} s: boats alone put the horizon at row {-k0 / k1:.0f} (slope {k1:.3f}); skyline says it moved {np.median(sky[samp[det][m]]):+.0f} px; boats span rows {np.quantile(yf[m], .05):.0f}-{np.quantile(yf[m], .95):.0f}")


if __name__ == "__main__":
    main()
