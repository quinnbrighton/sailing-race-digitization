"""Top-down tracks on held-out clips: current heading guesses vs the v8 heading register, with both half-solves overlaid.
python v8_solve_fig.py CLIP_DIR CROP_ROOT REG_SET CKPT OUT.png CLIP [CLIP ...]
SCALES="1,0.1,0.01" (env) adds one v8 column per confidence scale (default: just 1)."""
from __future__ import annotations

import copy
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from boat_iterative import fit as smooth_fit
from buoy_anchor import place, solve
from heading_resolve import STIFF, WH, halves
from kp_heading_joint import build
from reg_proto8 import Data6
from v8_solve import GAP_S, to_world, v8_heads

INK, INK2 = "#191919", "#666666"
HEX = ["#257de0", "#f47230", "#2a9d5c", "#8b5cd6", "#d6409f", "#11a3b8", "#b8860b", "#d93a3a", "#555555", "#7a9a01"]
plt.rcParams.update({"font.size": 13, "figure.facecolor": "white"})


def v8_boats(c: str, data: dict, clip_dir: str, r, by: dict, head: np.ndarray, conf: np.ndarray) -> list[dict]:
    boats, _, cam = data[c]; tr = np.load(f"{clip_dir}/{c}_map_tracks.npz"); out = []
    for b, bid in zip(boats, np.unique(tr["boat"])):
        k, t = b["k"], b["t"]; los = b["ref"] - cam["pos"][k]; los = los / np.maximum(np.hypot(*los.T), 1e-9)[:, None]
        have = [(j, by[(c, int(s), int(bid))]) for j, s in enumerate(k) if (c, int(s), int(bid)) in by]
        vec = np.zeros((len(k), 2))
        if have:
            js = np.array([j for j, _ in have]); qs = np.array([q for _, q in have])
            w = to_world(head[qs], los[js]) * conf[qs][:, None]
            for ax in (0, 1):
                vec[:, ax] = np.interp(t, t[js], w[:, ax])
            near = np.min(np.abs(t[:, None] - t[js][None, :]), 1) <= GAP_S / 2
            vec[~near] = 0
        nb = copy.copy(b); n = np.hypot(*vec.T); nb["hd"], nb["conf"] = vec / np.maximum(n, 1e-9)[:, None], np.clip(n, 0, 1); out.append(nb)
    return out


def track(b: dict, cam_pos: np.ndarray, sol: dict) -> np.ndarray:
    one = np.ones(len(b["k"]))
    return smooth_fit({"t": b["t"], "obs": place(b["raw"], b["k"], cam_pos, sol), "cam": cam_pos[b["k"]]}, one > 0, one, one, 2.0) * 6


def main() -> None:
    clip_dir, root, sd, ck, out = sys.argv[1:6]; want = sys.argv[6:]
    d = Data6(sd); r = np.load(f"{sd}/crops224_reg.npz")
    data, _ = build(clip_dir, root)
    sel = np.nonzero(np.isin(r["clip"], want))[0]; head, conf = v8_heads(d, ck, sel)
    by = {(r["clip"][i], int(r["sample"][i]), int(r["boat"][i])): q for q, i in enumerate(sel)}
    scales = [float(v) for v in os.environ.get("SCALES", "1").split(",")]
    ncol = 1 + len(scales)
    fig, axs = plt.subplots(len(want), ncol, figsize=(6 * ncol, 5.6 * len(want) + 1.2))
    axs = np.atleast_2d(axs)
    for row, c in enumerate(want):
        boats0, _, cam = data[c]
        lims = []
        cols = [("current heading guesses", boats0)] + [(("v8 heading register" if sc == 1 else f"v8, confidence x{sc}"), v8_boats(c, data, clip_dir, r, by, head, conf * sc)) for sc in scales]
        for col, (name, bs) in enumerate(cols):
            ax = axs[row, col]; cp = cam["pos"]
            full = solve(bs, [], cp, WH, STIFF, True); ha, hb = (solve(bs[h::2], [], cp, WH, STIFF, True) for h in (0, 1))
            dis = halves(bs, cam)
            for i, b in enumerate(bs):
                colr = HEX[i % len(HEX)]
                for s, ls in ((ha, "-"), (hb, "--")):
                    p = track(b, cp, s); ax.plot(p[:, 0], p[:, 1], ls, color=colr, lw=1.0, alpha=0.55)
                p = track(b, cp, full); ax.plot(p[:, 0], p[:, 1], color=colr, lw=2.6)
                ax.plot(*p[-1], "o", color=colr, ms=6); lims.append(p)
            ok = "self-consistent" if dis[0] < 15 and dis[1] < 0.5 else "not self-consistent"
            ax.set_title(f"{name}\nhalves disagree {dis[0]:.1f}° and {dis[1]:.2f} m/s ({ok})", fontsize=12.5, color=INK)
            ax.set_aspect("equal"); ax.grid(color="#e6e6e6", lw=0.8); ax.tick_params(colors=INK2, labelsize=10)
            for s_ in ax.spines.values():
                s_.set_color("#cccccc")
        allp = np.concatenate(lims); lo, hi = allp.min(0) - 8, allp.max(0) + 8
        for ax in axs[row]:
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
        v_, s0 = c.split("_"); sec = int(s0) / 29.97
        axs[row, 0].set_ylabel(f"{v_} at {int(sec // 60)}:{int(sec % 60):02d}\nmetres", fontsize=12.5, color=INK)
    fig.text(0.02, 1 - 0.3 / fig.get_figheight(), "Held-out clips solved with the v8 heading register", fontsize=19, color=INK, va="top")
    fig.text(0.02, 1 - 0.72 / fig.get_figheight(), "Thick line: each boat's track from the full solve (dot = end). Thin solid / dashed: the same boat placed by a solve that used only half\n"
             "the boats, then the other half. Where they split apart, the camera solve is not self-consistent. Metres assume a 6 m mast.",
             fontsize=11, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.3 / fig.get_figheight())); fig.savefig(out, dpi=120); print(f"RESULT wrote {out}")


if __name__ == "__main__":
    main()
