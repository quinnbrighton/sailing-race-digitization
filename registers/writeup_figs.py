"""Summary charts for docs/ENCODING_SPACES.md, drawn from numbers quoted from the run logs (no data needed).
python writeup_figs.py OUT_DIR

Sources (run-log files written by runlog/run.sh; not in this repository):
  jobs/proto_v4.out, proto_v5.out, proto_v6.out, proto_v8.out   final (step 6000; v8 step 12000) held-out scores
  v5 token variation reproduced (8%): one-off check on 400 held-out boats with reg_proto_v5_s06000.pt (no log file)
  jobs/v8solve_s6.out                     held-out split-half comparison (22 clips)
  jobs/v8cap2.out, nohead.out             split-half disagreement as v8's heading weight is scaled down / removed
  jobs/v8buoys.out                        buoy drift on the three buoy clips
"""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, INK2, GREY = "#257de0", "#f47230", "#191919", "#666666", "#bdbdbd"
plt.rcParams.update({"font.size": 13, "figure.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#cccccc", "xtick.color": INK2, "ytick.color": INK2})


def bars(ax, labels, vals, title, unit, hi=None, better="higher is better"):
    cols = [BLUE if (hi is not None and l == hi) else GREY for l in labels]
    xs = range(len(labels))
    ax.bar(xs, [0 if v is None else v for v in vals], color=cols, width=0.62)
    for x, v in zip(xs, vals):
        ax.text(x, (v or 0) + max(v_ for v_ in vals if v_) * 0.02, "n/a" if v is None else f"{v:g}{unit}", ha="center", va="bottom", fontsize=12, color=INK)
    ax.set_xticks(list(xs)); ax.set_xticklabels(labels); ax.set_yticks([]); ax.set_ylim(0, max(v_ for v_ in vals if v_) * 1.22)
    ax.set_title(f"{title}\n({better})", fontsize=13, color=INK, loc="left")


def registers(out: str) -> None:
    v = ["v4", "v5", "v6", "v8"]
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.6))
    bars(axs[0], v, [2.0, 18.9, 11.3, 24.0], "Keypoints move when the heading\nregister is turned 180°", " px", "v8")
    bars(axs[1], v, [None, 8, 19.7, 30.3], "Real boat-token variation\nreproduced by the rebuild", "%", "v8")
    bars(axs[2], v, [5.9, 8.3, 5.7, 6.2], "Rebuilt keypoint error\n(median, 224 px crop)", " px", "v8", "lower is better")
    bars(axs[3], v, [16.7, 15.8, 15.0, 16.1], "Heading register error\n(median, held-out clips)", "°", "v8", "lower is better")
    fig.text(0.01, 0.98, "How the register model changed, v4 to v8 (held-out boats)", fontsize=17, color=INK, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(out, dpi=130)


def solver(out: str) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
    bars(axs[0], ["current\nread-out", "v8 x1"], [11.9, 9.7], "Held-out clips: half-solves disagree\non travel direction (22 clips)", "°", "v8 x1", "lower is better")
    axs[0].text(0.5, -0.32, "self-consistent clips: 9 of 22 -> 13 of 22", transform=axs[0].transAxes, ha="center", color=INK2, fontsize=11.5)
    lab = ["x1", "x0.1", "x0.03", "x0.01", "none"]
    bars(axs[1], lab, [9.7, 7.6, 4.1, 1.6, 0.0], "Split-half score as v8's heading weight\nis turned down (it rewards doing nothing)", "°", None, "lower looks better, but see text")
    lab2 = ["current", "v8 x1", "v8 x0.1", "v8 x0.01", "none"]
    bars(axs[2], lab2, [8.3, 7.9, 8.5, 14.6, 16.4], "Buoy clips: how far the anchored buoys\ndrift (mean of 3 clips; should be 0)", " m", "v8 x1", "lower is better")
    fig.text(0.01, 0.98, "Feeding the v8 heading register back into the camera solve", fontsize=17, color=INK, va="top")
    fig.tight_layout(rect=(0, 0.02, 1, 0.9)); fig.savefig(out, dpi=130)


if __name__ == "__main__":
    d = sys.argv[1]
    registers(f"{d}/register_versions.png"); solver(f"{d}/v8_solver_feedback.png")
