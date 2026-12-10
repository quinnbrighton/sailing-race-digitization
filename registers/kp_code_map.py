"""Every boat's 8-number shape code on its two strongest directions.  python kp_code_map.py CLIP_DIR CROP_ROOT OUT.png"""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from kp_heading_probe import load
from kp_topdown import KP_DIR
from kp_topdown_embed import AE

INK, INK2, BLUE, ORANGE, MID = "#191919", "#666666", "#257de0", "#f47230", "#dcdcdc"
DIV = LinearSegmentedColormap.from_list("div", ["#0f4a96", BLUE, MID, ORANGE, "#a8400f"])


def main() -> None:
    clip_dir, root, out = sys.argv[1:4]
    kpd = torch.load(f"{KP_DIR}/kp.pt", weights_only=False)
    med, edges = kpd["med"], kpd["edges"]
    ae = AE(len(med))
    ae.load_state_dict(torch.load(f"{KP_DIR}/ae.pt", map_location="cpu"))
    ae.eval()
    d = load(clip_dir, root, med)
    y, clip = d["y"], d["clip"]
    code = np.zeros((len(y), 8), np.float32)
    for c in np.unique(clip):
        z = np.load(f"{clip_dir}/{c}.npz")
        m = clip == c
        det = d["det"][m]
        box = z["box"][det]
        centre = np.stack([0.5 * (box[:, 0] + box[:, 2]), 0.5 * (box[:, 1] + box[:, 3])], 1)
        side = 1.25 * np.maximum(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1])
        kp = (z["kp"][det] - centre[:, None]) / side[:, None, None] + 0.5
        seen = (z["agree"][det] > 0.5).astype(np.float32)
        with torch.no_grad():
            code[m] = ae.encode(torch.tensor(kp, dtype=torch.float32) * torch.tensor(seen)[..., None], torch.tensor(seen)).numpy()
    mu = code.mean(0)
    u, s, vt = np.linalg.svd(code - mu, full_matrices=False)
    p = (code - mu) @ vt[:2].T
    share = s[:2] ** 2 / (s ** 2).sum()
    vid = np.array([c.split("_")[0] for c in clip])
    lim = np.quantile(np.abs(p), 0.995) * 1.08
    rng = np.random.default_rng(0)
    order = rng.permutation(len(p))

    fig, axs = plt.subplots(2, 2, figsize=(14, 13.4), facecolor="white")
    fig.suptitle(f"Every tracked boat in the shape code's two strongest directions ({len(p):,} boats, 25 clips)", x=0.02, ha="left", fontsize=15, color=INK, weight="bold")
    fig.text(0.02, 0.945, f"Each dot is one boat in one frame: its 49 keypoints compressed to 8 numbers, shown on the 2 directions that hold {share.sum():.0%} of the variation.", fontsize=10.5, color=INK2)
    for ax in axs.flat:
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#d0d0d0")
        ax.set_xlabel(f"strongest direction ({share[0]:.0%} of variation)", fontsize=9, color=INK2)
        ax.set_ylabel(f"second direction ({share[1]:.0%})", fontsize=9, color=INK2)

    ax = axs[0, 0]
    ax.set_title("What the plane means: boat shapes the decoder draws at each place", loc="left", fontsize=11.5, color=INK)
    ax.scatter(p[order, 0], p[order, 1], s=2, c="#e4e4e4", linewidths=0, rasterized=True)
    g = np.linspace(-0.8 * lim, 0.8 * lim, 6)
    cell = (g[1] - g[0]) * 0.8
    for gx in g:
        for gy in g:
            near = np.hypot(p[:, 0] - gx, p[:, 1] - gy) < 0.5 * (g[1] - g[0])
            if near.sum() < 25:
                continue
            with torch.no_grad():
                k = ae.decode(torch.tensor((mu + gx * vt[0] + gy * vt[1])[None], dtype=torch.float32))[0].numpy()
            k = (k - k.mean(0)) / max(np.ptp(k[:, 1]), 1e-6) * cell
            for a, b in edges:
                ax.plot([gx + k[a, 0], gx + k[b, 0]], [gy - k[a, 1], gy - k[b, 1]], color=INK, lw=0.5, alpha=0.55)

    ax = axs[0, 1]
    ax.set_title("Coloured by which way the boat travels across the view", loc="left", fontsize=11.5, color=INK)
    sc = ax.scatter(p[order, 0], p[order, 1], s=3, c=y[order, 0], cmap=DIV, vmin=-1, vmax=1, linewidths=0, rasterized=True)
    cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02, ticks=[-1, 0, 1]); cb.ax.set_yticklabels(["to the left", "along the view", "to the right"], fontsize=9, color=INK2); cb.outline.set_visible(False)

    ax = axs[1, 0]
    ax.set_title("Coloured by travel toward or away from the camera", loc="left", fontsize=11.5, color=INK)
    sc = ax.scatter(p[order, 0], p[order, 1], s=3, c=y[order, 1], cmap=DIV, vmin=-1, vmax=1, linewidths=0, rasterized=True)
    cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02, ticks=[-1, 0, 1]); cb.ax.set_yticklabels(["toward camera", "across the view", "away"], fontsize=9, color=INK2); cb.outline.set_visible(False)

    ax = axs[1, 1]
    ax.set_title("Coloured by video", loc="left", fontsize=11.5, color=INK)
    for v, col in zip(np.unique(vid), (BLUE, ORANGE)):
        pass
    cols = np.where(vid == np.unique(vid)[0], BLUE, ORANGE)
    ax.scatter(p[order, 0], p[order, 1], s=3, c=cols[order], linewidths=0, alpha=0.6, rasterized=True)
    for v, col in zip(np.unique(vid), (BLUE, ORANGE)):
        ax.scatter([], [], s=40, c=col, label=f"{v} ({(vid == v).sum():,} boats)")
    ax.legend(loc="upper right", frameon=False, fontsize=9.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.935))
    fig.savefig(out, dpi=130)
    c1 = [np.corrcoef(p[:, j], y[:, i])[0, 1] for i in range(2) for j in range(2)]
    print(f"wrote {out}; correlation of sideways travel with direction 1 / 2: {c1[0]:+.2f} / {c1[1]:+.2f}; toward/away: {c1[2]:+.2f} / {c1[3]:+.2f}; sail side with direction 1 / 2: {np.corrcoef(p[:, 0], d['side'])[0, 1]:+.2f} / {np.corrcoef(p[:, 1], d['side'])[0, 1]:+.2f}")


if __name__ == "__main__":
    main()
