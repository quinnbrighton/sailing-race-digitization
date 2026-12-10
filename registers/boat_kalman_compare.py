"""Both Kalman versions on the buoy-pinned clips, the confidence one coloured by keypoint confidence.
python boat_kalman_compare.py CLIP_DIR OUT.png CACHE.json"""
from __future__ import annotations

import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

from boat_kalman import run, tracks_of, tune
from kp_code_map import BLUE, INK, INK2

SEQ = LinearSegmentedColormap.from_list("seq", ["#84b9f3", "#338ced", "#1757ac", "#0e3d7e", "#071f42"])


def main() -> None:
    clip_dir, out, cache = sys.argv[1:4]
    clips = sorted(os.path.basename(p)[:-17] for p in glob.glob(f"{clip_dir}/*_map_anchored.npz"))
    data = {c: tracks_of(clip_dir, c) for c in clips}
    if os.path.exists(cache):
        prm = {k: np.array(v) for k, v in json.load(open(cache)).items()}
    else:
        alltr = [t for c in clips for t in data[c]]
        prm = {"plain": tune(alltr, False), "conf": tune(alltr, True)}
        json.dump({k: v.tolist() for k, v in prm.items()}, open(cache, "w"))
    print("plain:", " ".join(f"{v:.3f}" for v in prm["plain"]), "| with confidence:", " ".join(f"{v:.3f}" for v in prm["conf"]))
    fig, axs = plt.subplots(len(clips), 2, figsize=(15, 7.1 * len(clips)), facecolor="white")
    fig.suptitle("Live Kalman track on the buoy-pinned clips: without and with keypoint confidence", x=0.01, y=0.996, ha="left", fontsize=15, color=INK, weight="bold")
    fig.text(0.01, 0.984, "Grey dots: single-frame positions. Lines: the filter's running estimate (no look-ahead). Left: every frame trusted equally. Right: frames trusted less when keypoints are hidden,\nline coloured by the share of the 49 keypoints that agree with the image (darker = fewer agree = boat more hidden). Open circle = start, dot = end. Axes in mast heights; grid squares 5 masts (30 m).", fontsize=10, color=INK2, va="top")
    saw = {"plain": [], "conf": []}
    saw_hidden = {"plain": [], "conf": []}
    for r, c in enumerate(clips):
        pts = np.concatenate([t["obs"] for t in data[c]])
        lo, hi = np.quantile(pts, 0.005, 0) - 1.5, np.quantile(pts, 0.995, 0) + 1.5
        half, mid = 0.5 * max(hi - lo), 0.5 * (lo + hi)
        for col, key in enumerate(("plain", "conf")):
            ax = axs[r, col]
            for tr in data[c]:
                x = run(tr, prm[key])["x"]
                dv = np.hypot(*np.diff(x[5:, 2:], axis=0).T) * 6
                saw[key].append(dv); saw_hidden[key].append(dv[tr["conf"][6:, 0] > 0.2])
                ax.scatter(tr["obs"][:, 0], tr["obs"][:, 1], s=3, c="#c4c4c4", linewidths=0, zorder=1)
                if key == "plain":
                    ax.plot(x[:, 0], x[:, 1], color=BLUE, lw=1.5, zorder=3)
                else:
                    seg = np.stack([x[:-1, :2], x[1:, :2]], 1)
                    lc = LineCollection(seg, cmap=SEQ, array=np.clip(0.5 * (tr["conf"][:-1, 0] + tr["conf"][1:, 0]), 0, 0.5), linewidths=1.9, zorder=3)
                    lc.set_clim(0, 0.5)
                    ax.add_collection(lc)
                ax.scatter(*x[0, :2], s=24, facecolors="white", edgecolors=INK, linewidths=1.1, zorder=4)
                ax.scatter(*x[-1, :2], s=24, c=INK, zorder=4, linewidths=0)
            ax.set_xlim(mid[0] - half, mid[0] + half); ax.set_ylim(mid[1] - half, mid[1] + half); ax.set_aspect("equal")
            ax.set_xticks(np.arange(np.ceil((mid[0] - half) / 5) * 5, mid[0] + half, 5)); ax.set_yticks(np.arange(np.ceil((mid[1] - half) / 5) * 5, mid[1] + half, 5))
            ax.grid(color="#e9e9e9", lw=0.8); ax.set_axisbelow(True); ax.tick_params(labelsize=8, labelcolor=INK2, color="#d0d0d0")
            for s_ in ax.spines.values():
                s_.set_color("#d0d0d0")
            v_, s0 = c.split("_")
            sec = int(s0) / 29.97
            ax.set_title(f"{v_} from {int(sec // 60)}:{int(sec % 60):02d} — {'every frame trusted equally' if key == 'plain' else 'trust set by keypoint confidence'}", loc="left", fontsize=11, color=INK)
            if key == "conf":
                cb = fig.colorbar(lc, ax=ax, fraction=0.035, pad=0.02, ticks=[0, 0.25, 0.5])
                cb.ax.set_yticklabels(["all keypoints agree", "75% agree", "50% or fewer"], fontsize=9, color=INK2); cb.outline.set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=2.5); fig.savefig(out, dpi=105)
    for key in ("plain", "conf"):
        a, h = np.concatenate(saw[key]), np.concatenate(saw_hidden[key])
        print(f"{key}: frame-to-frame velocity change in the live track, median {np.median(a):.3f} m/s, 95th pct {np.quantile(a, 0.95):.3f}; on frames with over 20% of keypoints hidden: median {np.median(h):.3f}, 95th pct {np.quantile(h, 0.95):.3f} ({len(h) / len(a):.0%} of frames)")
    print("wrote", out)


if __name__ == "__main__":
    main()
