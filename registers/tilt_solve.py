"""Camera-correction solve with a per-sample TILT correction (buoy_anchor.solve is unchanged; this extends it).

The original solve corrects the camera's position and pan at every sample, but the tilt (horizon row) stays at its
first estimate. When the drone tilts, a distant boat's range is very sensitive to the angle (near the horizon a small
error is a large distance), so it gets thrown across the map. Here each sample also gets a tilt correction tau_k:
to first order a point at range r from a camera at height h moves along the line of sight by (h^2 + r^2) / h per
radian, which is linear in tau_k, so it joins the same sparse least squares. Tilt is kept smooth over time like pan,
with its own stiffness (tilt_soft < 1 = more flexible than pan).
Optional speed prior (wsp > 0): where a boat carries "spd" (masts/s) and "spd_c" (0..1), its velocity along its
heading is pulled to that speed, (hd . (p[i+1] - p[i])) / dt = spd, weighted by sqrt(wsp) * spd_c. Linear too.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from boat_iterative import fit as smooth_fit
from kp_heading_joint import LAM

G_TYPICAL = 45.0      # masts moved per radian of tilt for a typical boat (r ~ 15 masts, h ~ 5 masts): sets the scale


def tilt_dir(w: np.ndarray, cam_pos: np.ndarray, cam_h: np.ndarray) -> np.ndarray:
    """Displacement of map points per radian of tilt (along the line of sight, outward)."""
    arm = w - cam_pos; r = np.maximum(np.hypot(*arm.T), 1e-3)
    return arm / r[:, None] * ((cam_h ** 2 + r ** 2) / cam_h)[:, None]


def solve(boats: list[dict], cam_pos: np.ndarray, cam_h: np.ndarray, wh: float, cam_smooth: float, tilt: bool = True,
          tilt_soft: float = 1.0, wsp: float = 0.0) -> dict:
    ns = len(cam_pos)
    off = np.cumsum([0] + [2 * len(b["k"]) for b in boats]); c0 = off[-1]; p0 = c0 + 2 * ns; t0 = p0 + ns; n = t0 + (ns if tilt else 0)
    r_, c_, v_, rhs = [], [], [], []

    def row(cols: list[int], vals: list[float], b: float) -> None:
        r_.extend([len(rhs)] * len(cols)); c_.extend(cols); v_.extend(vals); rhs.append(b)

    for bi, b in enumerate(boats):
        o, k, t = off[bi], b["k"], b["t"]; dt = np.maximum(np.diff(t), 1e-3)
        g = tilt_dir(b["raw"], cam_pos[k], cam_h[k])
        for i in range(len(k)):
            arm = b["raw"][i] - cam_pos[k[i]]; perp = (-arm[1], arm[0])
            for c in range(2):
                cols, vals = [o + 2 * i + c, c0 + 2 * k[i] + c, p0 + k[i]], [1.0, -1.0, -perp[c]]
                if tilt:
                    cols.append(t0 + k[i]); vals.append(-g[i, c])
                row(cols, vals, b["raw"][i, c])
        s = np.sqrt(LAM)
        for i in range(1, len(k) - 1):
            for c in range(2):
                row([o + 2 * (i + 1) + c, o + 2 * i + c, o + 2 * (i - 1) + c], [s / dt[i], -s * (1 / dt[i] + 1 / dt[i - 1]), s / dt[i - 1]], 0.0)
        for i in range(len(k) - 1):
            w = np.sqrt(wh) * b["conf"][i] / dt[i]; nx, ny = -b["hd"][i, 1], b["hd"][i, 0]
            row([o + 2 * (i + 1), o + 2 * (i + 1) + 1, o + 2 * i, o + 2 * i + 1], [w * nx, w * ny, -w * nx, -w * ny], 0.0)
            if wsp > 0 and "spd" in b and b["spd_c"][i] > 0:
                w2 = np.sqrt(wsp) * b["spd_c"][i] / dt[i]; hx, hy = b["hd"][i]
                row([o + 2 * (i + 1), o + 2 * (i + 1) + 1, o + 2 * i, o + 2 * i + 1], [w2 * hx, w2 * hy, -w2 * hx, -w2 * hy], w2 * dt[i] * b["spd"][i])
    s, z = np.sqrt(cam_smooth) / 0.2, np.sqrt(1e-3)
    gt = G_TYPICAL * tilt_soft
    for k in range(ns):
        for c in range(2):
            j = c0 + 2 * k + c; row([j], [z], 0.0)
            if 0 < k < ns - 1:
                row([j + 2, j, j - 2], [s, -2 * s, s], 0.0)
        row([p0 + k], [15 * z], 0.0)
        if 0 < k < ns - 1:
            row([p0 + k + 1, p0 + k, p0 + k - 1], [15 * s, -30 * s, 15 * s], 0.0)
        if tilt:
            row([t0 + k], [gt * z], 0.0)
            if 0 < k < ns - 1:
                row([t0 + k + 1, t0 + k, t0 + k - 1], [gt * s, -2 * gt * s, gt * s], 0.0)
    m = sp.csr_matrix((v_, (r_, c_)), shape=(len(rhs), n))
    x = spl.spsolve((m.T @ m).tocsc(), m.T @ np.array(rhs))
    return {"shift": x[c0:p0].reshape(ns, 2), "pan": x[p0:t0], "tilt": x[t0:n] if tilt else np.zeros(ns), "cam_h": cam_h}


def place(w: np.ndarray, k: np.ndarray, cam_pos: np.ndarray, sol: dict) -> np.ndarray:
    arm = w - cam_pos[k]
    p = w + sol["shift"][k] + sol["pan"][k][:, None] * np.stack([-arm[:, 1], arm[:, 0]], 1)
    return p + sol["tilt"][k][:, None] * tilt_dir(w, cam_pos[k], sol["cam_h"][k])


def halves(boats: list[dict], cam, wh: float, stiff: float, tilt: bool, tilt_soft: float, wsp: float = 0.0) -> tuple[float, float]:
    """Split-half disagreement (as heading_resolve.halves) with this solve."""
    if len(boats) < 4:
        return np.nan, np.nan
    sa, sb = (solve(boats[h::2], cam["pos"], cam["cam_h"], wh, stiff, tilt, tilt_soft, wsp) for h in (0, 1))
    ang, dsp = [], []
    for b in boats:
        one = np.ones(len(b["k"]))
        va, vb = (np.gradient(smooth_fit({"t": b["t"], "obs": place(b["raw"], b["k"], cam["pos"], s_), "cam": cam["pos"][b["k"]]}, one > 0, one, one, 2.0), b["t"], axis=0) * 6 for s_ in (sa, sb))
        na, nb = np.hypot(*va.T), np.hypot(*vb.T); mv = (na > 0.5) & (nb > 0.5)
        ang.append(np.degrees(np.arccos(np.clip((va * vb).sum(1)[mv] / (na * nb)[mv], -1, 1)))); dsp.append(np.abs(na - nb))
    return float(np.median(np.concatenate(ang))), float(np.median(np.concatenate(dsp)))
