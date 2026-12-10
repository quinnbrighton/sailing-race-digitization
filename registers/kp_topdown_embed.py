"""The shape autoencoder's code space for the boats on the top-down map.
python kp_topdown_embed.py MEASUREMENTS.npz TRACKS.npz OUT.png   (tracks file is written by kp_topdown.py next to its figure)

Each confident detection's 49 keypoints (in crop coordinates) go through the autoencoder's encoder -> 8 numbers. The 8 numbers
are projected onto their two strongest directions. Left: that plane, one colour per boat, with the structures the decoder
draws at a grid of places in the plane. Middle and right: the same plane and the map, sharing one colour key.
"""
from __future__ import annotations

import sys

import matplotlib
import numpy as np
import torch
from torch import nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import hsv_to_rgb  # noqa: E402

KP_DIR = "../harvest_run/kp128"
LAT = 8
from kp_topdown import COLORS  # noqa: E402


class AE(nn.Module):
    """Same layout as the shape autoencoder trained in kp128.py."""

    def __init__(self, nk: int) -> None:
        super().__init__()
        self.nk = nk
        self.enc = nn.Sequential(nn.Linear(3 * nk, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, LAT))
        self.dec = nn.Sequential(nn.Linear(LAT, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 2 * nk))

    def encode(self, x: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
        return self.enc(torch.cat([x.flatten(1), seen], 1))

    def decode(self, code: torch.Tensor) -> torch.Tensor:
        return self.dec(code).view(-1, self.nk, 2)


def key_colour(p: np.ndarray, scale: float) -> np.ndarray:
    """2D position in the plane -> colour: direction from the centre = hue, distance = strength."""
    hue = (np.arctan2(p[:, 1], p[:, 0]) / (2 * np.pi)) % 1.0
    sat = np.clip(np.hypot(p[:, 0], p[:, 1]) / scale, 0, 1)
    return hsv_to_rgb(np.stack([hue, 0.25 + 0.75 * sat, 0.95 - 0.25 * sat], 1))


def main() -> None:
    meas, trk, out = np.load(sys.argv[1]), np.load(sys.argv[2]), sys.argv[3]
    kpd = torch.load(f"{KP_DIR}/kp.pt", weights_only=False)
    edges, nk = kpd["edges"], len(kpd["med"])
    ae = AE(nk)
    ae.load_state_dict(torch.load(f"{KP_DIR}/ae.pt", map_location="cpu"))
    ae.eval()

    g = trk["good"]
    det, boat, world, tsec, facing = trk["det"][g], trk["boat"][g], trk["world"][g], trk["tsec"][g], trk["facing"][g]
    box = meas["box"][det]
    centre = np.stack([0.5 * (box[:, 0] + box[:, 2]), 0.5 * (box[:, 1] + box[:, 3])], 1)
    side = 1.25 * np.maximum(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1])
    crop_kp = (meas["kp"][det] - centre[:, None]) / side[:, None, None] + 0.5  # the coordinates the autoencoder was trained in
    seen = (meas["agree"][det] > 0.5).astype(np.float32)
    with torch.no_grad():
        x = torch.tensor(crop_kp, dtype=torch.float32) * torch.tensor(seen)[..., None]
        code = ae.encode(x, torch.tensor(seen))
        recon = ae.decode(code).numpy()
    code = code.numpy()
    height = np.ptp(crop_kp[:, :, 1], axis=1)
    err = (np.linalg.norm(recon - crop_kp, axis=-1) * seen).sum(1) / seen.sum(1) / height
    print(f"{len(code)} confident detections of {len(np.unique(boat))} boats; autoencoder gives the structure back to within {np.median(err):.3f} boat heights (median)")

    mu = code.mean(0)
    u, s, vt = np.linalg.svd(code - mu, full_matrices=False)
    var = s**2 / (s**2).sum()
    p = (code - mu) @ vt[:2].T
    print("share of the code's spread per direction:", " ".join(f"{v:.0%}" for v in var))

    # what the two directions mean, in measurable terms
    a = np.linalg.lstsq(np.concatenate([np.tile(kpd["med"], (1, 1)), np.ones((nk, 1))], 1), np.zeros((nk, 2)), rcond=None)  # noqa: F841 (shape check only)
    width = np.array([np.linalg.norm(w[0]) / np.linalg.norm(w[1]) for w in (np.linalg.lstsq(np.concatenate([kpd["med"], np.ones((nk, 1))], 1), q, rcond=None)[0][:2] for q in crop_kp)])
    props = {"facing (as learned / mirrored)": facing, "apparent width / height": width, "width x facing (signed turn)": width * facing,
             "size in the crop": height, "left-right place in the crop": crop_kp[:, :, 0].mean(1), "up-down place in the crop": crop_kp[:, :, 1].mean(1)}
    for name, v in props.items():
        print(f"  {name}: correlation with direction 1 {np.corrcoef(v, p[:, 0])[0, 1]:+.2f}, direction 2 {np.corrcoef(v, p[:, 1])[0, 1]:+.2f}")

    scale = np.quantile(np.hypot(p[:, 0], p[:, 1]), 0.95)
    kc = key_colour(p, scale)
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), dpi=140, gridspec_kw={"width_ratios": [1.25, 1.25, 0.8], "wspace": 0.16})
    lo, hi = p.min(0), p.max(0)
    padv = 0.12 * (hi - lo)

    ax = axes[0]  # decoded structures on a grid, then the boats
    nx, ny = 7, 5
    cell = min((hi[0] - lo[0]) / (nx - 1), (hi[1] - lo[1]) / (ny - 1)) * 0.95
    for gx in np.linspace(lo[0], hi[0], nx):
        for gy in np.linspace(lo[1], hi[1], ny):
            if np.hypot(*(p - [gx, gy]).T).min() > 0.9 * cell:
                continue  # the decoder was never asked about empty parts of the plane
            with torch.no_grad():
                q = ae.decode(torch.tensor(mu + gx * vt[0] + gy * vt[1], dtype=torch.float32)[None]).numpy()[0]
            q = (q - q.mean(0)) / max(np.ptp(q[:, 1]), 1e-6) * cell * 0.8
            q = np.stack([gx + q[:, 0], gy - q[:, 1]], 1)
            ax.add_collection(LineCollection(np.stack([q[edges[:, 0]], q[edges[:, 1]]], 1), colors="#b9b9b9", linewidths=0.5, zorder=1))
            ax.scatter(q[:, 0], q[:, 1], s=1.5, c="#8c8c8c", linewidths=0, zorder=1)
    for n in np.unique(boat):
        m = boat == n
        col = COLORS[(n - 1) % len(COLORS)]
        ax.plot(p[m, 0], p[m, 1], color=col, lw=0.6, alpha=0.5, zorder=2)
        ax.scatter(p[m, 0], p[m, 1], s=9, color=col, zorder=3, linewidths=0, label=f"boat {n}")
        ax.scatter(*p[m][0], s=45, facecolors="white", edgecolors=col, linewidths=1.4, zorder=4)
    ax.legend(fontsize=6 if len(np.unique(boat)) > 8 else 7, frameon=False, ncol=3 if len(np.unique(boat)) <= 8 else 7, loc="upper left", handletextpad=0.1, columnspacing=0.6)
    ax.set_title("Code space, one colour per boat (open circle = start).\nGrey = the structure the decoder draws at that place in the plane", fontsize=8, loc="left", fontweight="bold")

    ax = axes[1]
    ax.scatter(p[:, 0], p[:, 1], s=14, c=kc, linewidths=0)
    for n in np.unique(boat):
        m = boat == n
        ax.annotate(str(n), p[m].mean(0), fontsize=9, fontweight="bold", color="#222222", ha="center", va="center")
    ax.set_title("Same plane with the colour key used on the map\n(direction from the centre = hue; numbers = each boat's average place)", fontsize=8, loc="left", fontweight="bold")
    for ax in axes[:2]:
        ax.set_xlim(lo[0] - padv[0], hi[0] + padv[0])
        ax.set_ylim(lo[1] - padv[1], hi[1] + 1.8 * padv[1])
        ax.set_aspect("equal")
        ax.set_xlabel(f"strongest direction of the 8-number code ({var[0]:.0%} of its spread)", fontsize=7)
        ax.set_ylabel(f"second direction ({var[1]:.0%})", fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.spines[["top", "right"]].set_visible(False)

    ax = axes[2]
    ax.set_facecolor("#f4f7fa")
    ax.grid(color="#d5dde5", lw=0.7)
    ax.scatter(world[:, 0], world[:, 1], s=16, c=kc, linewidths=0, zorder=3)
    for n in np.unique(boat):
        m = trk["boat"] == n
        w = trk["world"][m]
        ax.plot(w[:, 0], w[:, 1], color="#9aa4ae", lw=0.8, zorder=2)
        ax.annotate(str(n), w[0], xytext=(5, 5), textcoords="offset points", fontsize=9, fontweight="bold", color="#222222")
        ax.scatter(*w[0], s=40, facecolors="white", edgecolors="#222222", linewidths=1.2, zorder=4)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6.5)
    ax.set_xlabel("across the first view (mast heights)", fontsize=7)
    ax.set_ylabel("away from the first camera position (mast heights)", fontsize=7)
    ax.set_title("Top-down map, each point coloured by where\nthat detection sits in the code space", fontsize=8, loc="left", fontweight="bold")
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)
    _ = tsec


if __name__ == "__main__":
    main()
