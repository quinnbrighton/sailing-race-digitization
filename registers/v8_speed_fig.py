"""Speed per boat over time on one buoy clip: v8 speed register (appearance + wake, with its 68% band) vs the speed of
the solved tracks (current heading guesses, and v8 heading register x1). Boat numbers match v8_video.py.
python v8_speed_fig.py CLIP OUT.png"""
from __future__ import annotations

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from kp_heading_joint import build
from reg_proto import DEV
from reg_proto8 import Data6, Proto8, forward
from v8_overlay import CK, HR, crop_index, solved
from v8_solve_fig import v8_boats

BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({"font.size": 12, "figure.facecolor": "white"})


def main() -> None:
    c, out = sys.argv[1:3]; clip_dir = f"{HR}/clips"
    d = Data6(f"{HR}/regset"); r = np.load(f"{HR}/regset/crops224_reg.npz")
    kf = np.array(json.load(open(f"{HR}/kp128/boat_kalman_both.json"))["conf"][3:])
    data, _ = build(clip_dir, f"{HR}/sail_crops"); by, head, conf = crop_index(d, r, clip_dir, [c], True)
    sel = np.nonzero(r["clip"] == c)[0]
    net = Proto8().to(DEV); net.load_state_dict(torch.load(CK, map_location=DEV, weights_only=False)["state"]); net.eval()
    with torch.no_grad():
        p = forward(net, d.batch(sel), False)["pose"].cpu().numpy()
    mu = np.exp(p[:, 3] * d.ss + d.sm); sd = np.exp(0.5 * np.clip(p[:, 4], -6, 6)) * d.ss
    lo, hi = np.exp(p[:, 3] * d.ss + d.sm - sd), np.exp(p[:, 3] * d.ss + d.sm + sd)
    tr, cam = np.load(f"{clip_dir}/{c}_map_tracks.npz"), np.load(f"{clip_dir}/{c}_map_camera.npz")
    sols = {"current": solved(c, data[c][0], data, clip_dir, kf), "v8": solved(c, v8_boats(c, data, clip_dir, r, by, head, conf), data, clip_dir, kf)}
    bids = np.unique(tr["boat"]); n = len(bids); ncol = 2; nrow = -(-n // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(13, 2.6 * nrow + 1.4), sharex=True, sharey=True); axs = axs.ravel()
    inv = {q: key for key, q in by.items()}
    for i, bid in enumerate(bids):
        ax = axs[i]; m = tr["boat"] == bid; t = cam["tsec"][tr["sample"][m]]
        for name, col, lw in (("current", GREY, 1.6), ("v8", BLUE, 2.2)):
            w = sols[name]["world"][m] * 6; v = np.hypot(*np.gradient(w, t, axis=0).T)
            ax.plot(t, v, color=col, lw=lw, label=f"solved track, {'current heading guesses' if name == 'current' else 'v8 heading register'}")
        qs = sorted(q for q, key in inv.items() if key[0] == c and key[2] == int(bid))
        if qs:
            qs = np.array(qs); ts = cam["tsec"][[inv[q][1] for q in qs]]
            ax.fill_between(ts, lo[qs], hi[qs], color=ORANGE, alpha=0.18, lw=0)
            ax.plot(ts, mu[qs], "o-", color=ORANGE, ms=3.5, lw=1.2, label="v8 speed register (68% band)")
        ax.set_title(f"boat {i + 1}", fontsize=12.5, color=INK, loc="left")
        ax.grid(color="#e9e9e9", lw=0.8); ax.tick_params(colors=INK2, labelsize=10)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    for ax in axs[n:]:
        ax.axis("off")
    for ax in axs[(nrow - 1) * ncol:(nrow - 1) * ncol + ncol]:
        ax.set_xlabel("time in the clip (s)", color=INK2)
    for ax in axs[::ncol]:
        ax.set_ylabel("speed (m/s)", color=INK2)
    axs[0].set_ylim(0, 5)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 1 - 0.78 / fig.get_figheight()), ncol=3, frameon=False, fontsize=11)
    fig.text(0.01, 1 - 0.25 / fig.get_figheight(), f"{c}: speed of each boat over time", fontsize=17, color=INK, va="top")
    fig.text(0.01, 1 - 0.55 / fig.get_figheight(), "Speeds assume a 6 m mast. The register guesses speed from one crop (boat + wake); the lines come from the solved positions. "
             "This clip is in v8's training set.", fontsize=10.5, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.15 / fig.get_figheight())); fig.savefig(out, dpi=130)
    for name in sols:
        print(f"RESULT {name} solve: median track speed {np.nanmedian(np.concatenate([np.hypot(*np.gradient(sols[name]['world'][tr['boat'] == b] * 6, cam['tsec'][tr['sample'][tr['boat'] == b]], axis=0).T) for b in bids])):.2f} m/s")
    print(f"RESULT v8 register median {np.median(mu):.2f} m/s over {len(sel)} crops; wrote {out}")


if __name__ == "__main__":
    main()
