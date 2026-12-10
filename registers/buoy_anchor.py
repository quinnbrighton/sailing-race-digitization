"""Pin anchored buoys to fixed points and re-solve the clips where they are visible.
python buoy_anchor.py CLIP_DIR CROP_ROOT BUOY_DIR OUT.png
Solved together per clip: every boat's track, one fixed map position per buoy, and a correction to the camera at each
sample (position, and optionally pan). Check: with two buoys in a clip, pin one and see whether the other stays put.
"""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from buoy_check import BUOYS
from kp_code_map import BLUE, INK, INK2, ORANGE
from kp_heading_joint import LAM, build

RED = "#dc3c3d"


def solve(boats: list[dict], anchors: list[dict], cam_pos: np.ndarray, wh: float, cam_smooth: float, pan: bool, w_anchor: float = 9.0) -> dict:
    ns = len(cam_pos)
    off = np.cumsum([0] + [2 * len(b["k"]) for b in boats])
    c0 = off[-1]
    p0 = c0 + 2 * ns
    a0 = p0 + (ns if pan else 0)
    r_, c_, v_, rhs = [], [], [], []

    def row(cols: list[int], vals: list[float], b: float) -> None:
        r_.extend([len(rhs)] * len(cols)); c_.extend(cols); v_.extend(vals); rhs.append(b)

    def observe(col: int, k: int, obs: np.ndarray, w: float) -> None:
        """unknown point (2 cols from `col`) - camera correction at sample k = observed map position."""
        arm = obs - cam_pos[k]
        perp = (-arm[1], arm[0])
        for c in range(2):
            cols, vals = [col + c, c0 + 2 * k + c], [w, -w]
            if pan:
                cols.append(p0 + k); vals.append(-w * perp[c])
            row(cols, vals, w * obs[c])

    for bi, b in enumerate(boats):
        o, k, t = off[bi], b["k"], b["t"]
        dt = np.maximum(np.diff(t), 1e-3)
        for i in range(len(k)):
            observe(o + 2 * i, k[i], b["raw"][i], 1.0)
        s = np.sqrt(LAM)
        for i in range(1, len(k) - 1):
            for c in range(2):
                row([o + 2 * (i + 1) + c, o + 2 * i + c, o + 2 * (i - 1) + c], [s / dt[i], -s * (1 / dt[i] + 1 / dt[i - 1]), s / dt[i - 1]], 0.0)
        for i in range(len(k) - 1):
            w = np.sqrt(wh) * b["conf"][i] / dt[i]
            nx, ny = -b["hd"][i, 1], b["hd"][i, 0]
            row([o + 2 * (i + 1), o + 2 * (i + 1) + 1, o + 2 * i, o + 2 * i + 1], [w * nx, w * ny, -w * nx, -w * ny], 0.0)
    for ai, a in enumerate(anchors):
        for i in range(len(a["k"])):
            observe(a0 + 2 * ai, a["k"][i], a["w"][i], np.sqrt(w_anchor))
    s, z = np.sqrt(cam_smooth) / 0.2, np.sqrt(1e-3)
    for k in range(ns):
        for c in range(2):
            j = c0 + 2 * k + c
            row([j], [z], 0.0)
            if 0 < k < ns - 1:
                row([j + 2, j, j - 2], [s, -2 * s, s], 0.0)
        if pan:
            row([p0 + k], [15 * z], 0.0)
            if 0 < k < ns - 1:
                row([p0 + k + 1, p0 + k, p0 + k - 1], [15 * s, -30 * s, 15 * s], 0.0)  # 15 masts: a typical distance, so pan is as stiff as position
    m = sp.csr_matrix((v_, (r_, c_)), shape=(len(rhs), a0 + 2 * len(anchors)))
    x = spl.spsolve((m.T @ m).tocsc(), m.T @ np.array(rhs))
    return {"boats": [x[off[i]:off[i + 1]].reshape(-1, 2) for i in range(len(boats))], "shift": x[c0:p0].reshape(ns, 2), "pan": x[p0:a0] if pan else np.zeros(ns), "anchor": x[a0:].reshape(-1, 2)}


def place(w: np.ndarray, k: np.ndarray, cam_pos: np.ndarray, sol: dict) -> np.ndarray:
    arm = w - cam_pos[k]
    return w + sol["shift"][k] + sol["pan"][k][:, None] * np.stack([-arm[:, 1], arm[:, 0]], 1)


def moved(p: np.ndarray) -> float:
    return float(np.hypot(*(p[-5:].mean(0) - p[:5].mean(0))) * 6)


def main() -> None:
    clip_dir, root, bdir, out = sys.argv[1:5]
    data, _ = build(clip_dir, root)
    t = np.load(f"{bdir}/tracks.npz", allow_pickle=True)
    by_clip: dict[str, list[dict]] = {}
    for c, i in BUOYS:
        j = [q for q in range(len(t["clip"])) if t["clip"][q] == c and t["id"][q] == i][0]
        by_clip.setdefault(c, []).append({"w": t["world"][j].astype(float), "k": t["k"][j].astype(int), "id": i})

    configs = [(wh, pan) for wh in (0.5, 5.0, 50.0) for pan in (False, True)]
    print("one buoy pinned, the other left out: metres the left-out buoy moves on the map start to end (0 = correct)")
    print(f"{'':<44}" + "".join(f"{c.split('_')[0][:3]} {int(c.split('_')[1]) / 29.97 // 60:.0f}m #{b['id']}".rjust(12) for c in by_clip for b in by_clip[c]) + "    mean")
    base = [moved(b["w"]) for c in by_clip for b in by_clip[c]]
    print(f"{'solver as it is':<44}" + "".join(f"{v:>12.1f}" for v in base) + f"{np.mean(base):>8.1f}")
    scores = {}
    for wh, pan in configs:
        vals = []
        for c, bs in by_clip.items():
            boats, ns, cam = data[c]
            for j, b in enumerate(bs):
                sol = solve(boats, [q for i, q in enumerate(bs) if i != j], cam["pos"], wh, 100.0, pan)
                vals.append(moved(place(b["w"], b["k"], cam["pos"], sol)))
        scores[wh, pan] = np.mean(vals)
        print(f"{f'heading penalty {wh:g}, camera position' + (' and pan' if pan else '') + ' free':<44}" + "".join(f"{v:>12.1f}" for v in vals) + f"{np.mean(vals):>8.1f}", flush=True)
    wh, pan = min(scores, key=scores.get)
    print(f"using heading penalty {wh:g}, pan {'free' if pan else 'fixed'} for the final solves, both buoys pinned")

    fig, axs = plt.subplots(len(by_clip), 2, figsize=(14, 7 * len(by_clip)), facecolor="white")
    fig.suptitle("Clips with anchored buoys: before and after pinning them", x=0.01, y=0.995, ha="left", fontsize=15, color=INK, weight="bold")
    fig.text(0.01, 0.981, "Left: the solver's map; the red trails are where it puts each anchored buoy over time (they should be points). Right: re-solved with the buoys pinned.\nBlue = boat tracks (open circle start, dot end), dashed = camera path, red = buoys. Axes in mast heights; grid squares 5 masts (30 m).", fontsize=10, color=INK2, va="top")
    for r, (c, bs) in enumerate(by_clip.items()):
        boats, ns, cam = data[c]
        sol = solve(boats, bs, cam["pos"], wh, 100.0, pan)
        after = [place(b["w"], b["k"], cam["pos"], sol) for b in bs]
        np.savez(f"{clip_dir}/{c}_map_anchored.npz", shift=sol["shift"], pan=sol["pan"], cam_pos=cam["pos"] + sol["shift"], buoys=sol["anchor"], boat=np.concatenate([np.full(len(b["k"]), i + 1) for i, b in enumerate(boats)]),
                 sample=np.concatenate([b["k"] for b in boats]), world=np.concatenate(sol["boats"]), heading_penalty=wh, pan_free=pan)
        bef = ", ".join(f"{moved(b['w']):.1f}" for b in bs)
        aft = ", ".join(f"{moved(a):.1f}" for a in after)
        sca = ", ".join(f"{np.median(np.hypot(*(a - q).T)) * 6:.1f}" for a, q in zip(after, sol["anchor"]))
        bm = np.median(np.concatenate([np.hypot(*(p - b["ref"]).T) for p, b in zip(sol["boats"], boats)])) * 6
        print(f"{c}: buoys moved {bef} m before, {aft} m after; scatter around the pinned point {sca} m; camera correction up to {np.hypot(*sol['shift'].T).max() * 6:.0f} m, pan up to {np.degrees(np.abs(sol['pan']).max()):.1f} deg; boats moved by a median of {bm:.1f} m")
        allp = np.concatenate([b["ref"] for b in boats] + sol["boats"] + [cam["pos"], cam["pos"] + sol["shift"]] + [b["w"] for b in bs])
        lo, hi = allp.min(0) - 2, allp.max(0) + 2
        half, mid = 0.5 * max(hi - lo), 0.5 * (lo + hi)
        for ax, tracks, cp, bw, title in ((axs[r, 0], [b["ref"] for b in boats], cam["pos"], [b["w"] for b in bs], "solver as it is"), (axs[r, 1], sol["boats"], cam["pos"] + sol["shift"], after, "buoys pinned")):
            for p in tracks:
                ax.plot(p[:, 0], p[:, 1], color=BLUE, lw=1.4)
                ax.scatter(*p[0], s=24, facecolors="white", edgecolors=BLUE, linewidths=1.2, zorder=4)
                ax.scatter(*p[-1], s=24, c=BLUE, zorder=4, linewidths=0)
            ax.plot(cp[:, 0], cp[:, 1], color=INK, lw=1.3, ls=(0, (4, 2)))
            ax.scatter(*cp[0], marker="s", s=34, c=INK, zorder=5)
            for i, w in enumerate(bw):
                ax.plot(w[:, 0], w[:, 1], color=RED, lw=1.6, zorder=5)
                ax.scatter(*w[0], s=40, facecolors="white", edgecolors=RED, linewidths=1.5, zorder=6)
                ax.scatter(*w[-1], s=40, c=RED, zorder=6, linewidths=0)
                ax.annotate(f"buoy {i + 1}: moves {moved(w):.1f} m", w.mean(0), xytext=(8, 8), textcoords="offset points", fontsize=9, color=INK)
            ax.set_xlim(mid[0] - half, mid[0] + half); ax.set_ylim(mid[1] - half, mid[1] + half); ax.set_aspect("equal")
            ax.set_xticks(np.arange(np.ceil((mid[0] - half) / 5) * 5, mid[0] + half, 5)); ax.set_yticks(np.arange(np.ceil((mid[1] - half) / 5) * 5, mid[1] + half, 5))
            ax.grid(color="#e6e6e6", lw=0.8); ax.set_axisbelow(True); ax.tick_params(labelsize=8, labelcolor=INK2, color="#d0d0d0")
            for s_ in ax.spines.values():
                s_.set_color("#d0d0d0")
            v, s0 = c.split("_")
            sec = int(s0) / 29.97
            ax.set_title(f"{v} from {int(sec // 60)}:{int(sec % 60):02d} — {title}", loc="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=2.5); fig.savefig(out, dpi=105)
    print("wrote", out)


if __name__ == "__main__":
    main()
