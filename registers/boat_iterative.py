"""Iterative track solve: start with a weak motion prior, learn which frames to trust and how each boat moves, tighten.
python boat_iterative.py CLIP_DIR OUT.png
Round 1: light smoothing, trust from keypoint confidence only.
Each later round: (a) frames far from the current track, for their distance and direction, lose trust;
(b) each boat's motion prior is set from how sharply it has been turning; (c) the prior is tightened.
Check: every fifth frame is hidden from the solve; the miss is scored at the hidden frames that had all keypoints agreeing.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from matplotlib.collections import LineCollection

from boat_kalman import tracks_of
from boat_kalman_compare import SEQ
from kp_code_map import BLUE, INK, INK2

SCHEDULE = (0.02, 0.2, 1.0, 2.0)


def axes_of(tr: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    los = tr["obs"] - tr["cam"]
    rng = np.hypot(*los.T)
    u = los / rng[:, None]
    return u, np.stack([-u[:, 1], u[:, 0]], 1), rng


def fit(tr: dict, use: np.ndarray, w_al: np.ndarray, w_ac: np.ndarray, lam: float, turn: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Smooth track through the frames in `use`; each frame weighted separately along and across the line of sight."""
    n = len(tr["t"])
    u, v, _ = axes_of(tr)
    r_, c_, v_, rhs = [], [], [], []

    def row(cc: list[int], vv: list[float], b: float) -> None:
        r_.extend([len(rhs)] * len(cc)); c_.extend(cc); v_.extend(vv); rhs.append(b)

    for i in np.where(use)[0]:
        for ax, w in ((u[i], w_al[i]), (v[i], w_ac[i])):
            row([2 * i, 2 * i + 1], [w * ax[0], w * ax[1]], w * (tr["obs"][i] @ ax))
    s, t = np.sqrt(lam), tr["t"]
    for i in range(1, n - 1):
        d1, d0 = max(t[i + 1] - t[i], 1e-3), max(t[i] - t[i - 1], 1e-3)
        for a in range(2):
            row([2 * (i + 1) + a, 2 * i + a, 2 * (i - 1) + a], [s / d1, -s * (1 / d1 + 1 / d0), s / d0], 0.0)
        if turn is not None and turn[1][i] > 0:  # extra penalty on velocity change sideways to the direction of travel (turning)
            nx, ny, wt = turn[0][i, 0], turn[0][i, 1], turn[1][i]
            row([2 * (i + 1), 2 * (i + 1) + 1, 2 * i, 2 * i + 1, 2 * (i - 1), 2 * (i - 1) + 1],
                [wt * nx / d1, wt * ny / d1, -wt * nx * (1 / d1 + 1 / d0), -wt * ny * (1 / d1 + 1 / d0), wt * nx / d0, wt * ny / d0], 0.0)
    m = sp.csr_matrix((v_, (r_, c_)), shape=(len(rhs), 2 * n))
    return spl.spsolve((m.T @ m + 1e-9 * sp.eye(2 * n)).tocsc(), m.T @ np.array(rhs)).reshape(n, 2)


def accel(p: np.ndarray, t: np.ndarray) -> float:
    v = np.diff(p, axis=0) / np.maximum(np.diff(t), 1e-3)[:, None]
    return float(np.sqrt(np.mean(np.sum((np.diff(v, axis=0) / 0.2) ** 2, 1))))


def iterate(trs: list[dict], uses: list[np.ndarray], conf_w: list[np.ndarray], robust: bool, per_boat: bool, schedule: tuple[float, ...]) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
    w_al = [w.copy() for w in conf_w]
    w_ac = [w.copy() for w in conf_w]
    lam_b = [1.0] * len(trs)
    ps: list[np.ndarray] = []
    for rnd, lam in enumerate(schedule):
        ps = [fit(t, u_, a, c, lam * f) for t, u_, a, c, f in zip(trs, uses, w_al, w_ac, lam_b)]
        if rnd == len(schedule) - 1:
            break
        if robust:  # trust per frame from how far it sits from the current track, along and across the view separately
            e_al, e_ac = [], []
            for t, p in zip(trs, ps):
                u, v, rng = axes_of(t)
                e = t["obs"] - p
                e_al.append((e * u).sum(1) / (rng / 10)); e_ac.append((e * v).sum(1))
            s_al = 1.4826 * np.median(np.abs(np.concatenate([e[u_] for e, u_ in zip(e_al, uses)]))) + 1e-6
            s_ac = 1.4826 * np.median(np.abs(np.concatenate([e[u_] for e, u_ in zip(e_ac, uses)]))) + 1e-6
            for i in range(len(trs)):
                w_al[i] = conf_w[i] / np.sqrt(1 + (e_al[i] / (2.5 * s_al)) ** 2)
                w_ac[i] = conf_w[i] / np.sqrt(1 + (e_ac[i] / (2.5 * s_ac)) ** 2)
        if per_boat:  # a boat that has been holding a steady course is held tighter than one that is manoeuvring
            a = np.array([accel(p, t["t"]) for p, t in zip(ps, trs)])
            lam_b = list(np.clip((np.median(a) / np.maximum(a, 1e-6)) ** 2, 0.3, 3.0))
    return ps, [np.minimum(a, c) for a, c in zip(w_al, w_ac)], lam_b


def zig(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    v = np.diff(p, axis=0) / np.maximum(np.diff(t), 1e-3)[:, None]
    return np.hypot(*np.diff(v, axis=0).T) * 6


def main() -> None:
    clip_dir, out = sys.argv[1:3]
    clips = sorted(os.path.basename(p)[:-17] for p in glob.glob(f"{clip_dir}/*_map_anchored.npz"))
    kf = np.array(json.load(open("../harvest_run/kp128/boat_kalman_both.json"))["conf"][3:])
    data = {c: tracks_of(clip_dir, c) for c in clips}
    trs = [t for c in clips for t in data[c]]
    conf_w = [np.exp(-t["conf"] @ kf) for t in trs]
    ones = [np.ones(len(t["t"])) for t in trs]
    hide = [np.arange(len(t["t"])) % 5 == 2 for t in trs]
    clean = [h & (t["conf"][:, 0] < 0.1) & (t["conf"][:, 1] < 0.5) for h, t in zip(hide, trs)]
    hard = [np.convolve((t["conf"][:, 0] > 0.2).astype(float), np.ones(11), mode="same") > 0 for t in trs]  # within 1 s of a hidden stretch

    variants = [("one pass, every frame trusted equally", ones, False, False, (2.0,)),
                ("one pass, trust from keypoint confidence", conf_w, False, False, (2.0,)),
                ("iterative: + frames re-trusted from the fit", conf_w, True, False, SCHEDULE),
                ("iterative: + motion prior per boat", conf_w, True, True, SCHEDULE),
                ("iterative, 3 more rounds at the final strength", conf_w, True, True, SCHEDULE + (2.0, 2.0, 2.0))]
    print(f"{len(trs)} tracks in {len(clips)} clips; every fifth frame hidden from the solve")
    print("columns: miss at hidden clear frames (m): median, 90th pct | same, within 1 s of a hidden stretch | velocity change per frame (m/s): median, 95th pct")
    full = {}
    for name, w, rob, pb, sched in variants:
        ps, _, _ = iterate(trs, [~h for h in hide], w, rob, pb, sched)
        e = np.concatenate([np.hypot(*(p - t["obs"]).T)[c] for p, t, c in zip(ps, trs, clean)]) * 6
        eh = np.concatenate([np.hypot(*(p - t["obs"]).T)[c & h] for p, t, c, h in zip(ps, trs, clean, hard)]) * 6
        pf, wf, lb = iterate(trs, [np.ones(len(t["t"]), bool) for t in trs], w, rob, pb, sched)
        full[name] = (pf, wf, lb)
        z = np.concatenate([zig(p, t["t"]) for p, t in zip(pf, trs)])
        print(f"RESULT {name:<48} {np.median(e):.3f}, {np.quantile(e, .9):.3f} | {np.median(eh):.3f}, {np.quantile(eh, .9):.3f} ({len(eh)} frames) | {np.median(z):.3f}, {np.quantile(z, .95):.3f}", flush=True)
    pf, wf, lb = full[variants[3][0]]
    p1 = full[variants[1][0]][0]
    down = np.concatenate([w / c for w, c in zip(wf, conf_w)])
    diff = np.concatenate([np.hypot(*(a - b).T) for a, b in zip(pf, p1)]) * 6
    print(f"RESULT frames that lost more than half their trust in the iterative solve: {np.mean(down < 0.5):.1%}; per-boat prior strength ranges {min(lb):.2f}x to {max(lb):.2f}x; tracks differ from the one-pass solve by a median of {np.median(diff):.2f} m (95th pct {np.quantile(diff, .95):.2f} m)")

    fig, axs = plt.subplots(len(clips), 2, figsize=(15, 7.1 * len(clips)), facecolor="white")
    fig.suptitle("Iterative track solve on the buoy-pinned clips", x=0.01, y=0.996, ha="left", fontsize=15, color=INK, weight="bold")
    fig.text(0.01, 0.984, "Left: single-frame positions joined up. Right: iterative solve (weak prior first; frames re-trusted from the fit; motion prior per boat; tightened over four rounds).\nRight-hand line coloured by the trust each frame ended with (darker = trusted less). Open circle = start, dot = end. Axes in mast heights; grid squares 5 masts (30 m).", fontsize=10, color=INK2, va="top")
    i0 = 0
    for r, c in enumerate(clips):
        n = len(data[c])
        sub, ps, ws = trs[i0:i0 + n], pf[i0:i0 + n], wf[i0:i0 + n]
        i0 += n
        pts = np.concatenate([t["obs"] for t in sub])
        lo, hi = np.quantile(pts, 0.005, 0) - 1.5, np.quantile(pts, 0.995, 0) + 1.5
        half, mid = 0.5 * max(hi - lo), 0.5 * (lo + hi)
        for col in range(2):
            ax = axs[r, col]
            for t, p, w in zip(sub, ps, ws):
                q = t["obs"] if col == 0 else p
                if col == 0:
                    ax.plot(q[:, 0], q[:, 1], color=BLUE, lw=1.2)
                else:
                    lc = LineCollection(np.stack([q[:-1], q[1:]], 1), cmap=SEQ, array=np.clip(1 - 0.5 * (w[:-1] + w[1:]), 0, 1), linewidths=1.9)
                    lc.set_clim(0, 1)
                    ax.add_collection(lc)
                ax.scatter(*q[0], s=22, facecolors="white", edgecolors=INK, linewidths=1.1, zorder=4)
                ax.scatter(*q[-1], s=22, c=INK, zorder=4, linewidths=0)
            ax.set_xlim(mid[0] - half, mid[0] + half); ax.set_ylim(mid[1] - half, mid[1] + half); ax.set_aspect("equal")
            ax.set_xticks(np.arange(np.ceil((mid[0] - half) / 5) * 5, mid[0] + half, 5)); ax.set_yticks(np.arange(np.ceil((mid[1] - half) / 5) * 5, mid[1] + half, 5))
            ax.grid(color="#e9e9e9", lw=0.8); ax.set_axisbelow(True); ax.tick_params(labelsize=8, labelcolor=INK2, color="#d0d0d0")
            for s_ in ax.spines.values():
                s_.set_color("#d0d0d0")
            v_, s0 = c.split("_")
            sec = int(s0) / 29.97
            ax.set_title(f"{v_} from {int(sec // 60)}:{int(sec % 60):02d} — {'single-frame positions' if col == 0 else 'iterative solve'}", loc="left", fontsize=11, color=INK)
            if col == 1:
                cb = fig.colorbar(lc, ax=ax, fraction=0.035, pad=0.02, ticks=[0, 0.5, 1])
                cb.ax.set_yticklabels(["fully trusted", "half", "ignored"], fontsize=9, color=INK2); cb.outline.set_visible(False)
        np.savez(f"{clip_dir}/{c}_map_iterative.npz", boat=np.concatenate([np.full(len(t["k"]), i + 1) for i, t in enumerate(sub)]), sample=np.concatenate([t["k"] for t in sub]), world=np.concatenate(ps), trust=np.concatenate(ws))
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=2.5); fig.savefig(out, dpi=105)
    print("RESULT wrote", out)


if __name__ == "__main__":
    main()
