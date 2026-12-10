"""Strong heading prior with the camera path left free.  python kp_heading_joint.py CLIP_DIR CROP_ROOT OUT_PREFIX
Per clip, solved together: every boat's track, and a correction to the camera's position at each sample (shared by all
boats). Boats must move along the heading their sail shape suggests; the camera correction is only asked to be smooth.
Check: the correction is fitted without one boat, then that boat's travel is compared with its own heading.
"""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import torch

from kp_code_map import BLUE, INK, INK2, ORANGE
from kp_heading_head import fit
from kp_heading_prior import codes
from kp_heading_probe import load
from kp_topdown import KP_DIR
from kp_topdown_embed import AE

LAM = 0.1


def solve(boats: list[dict], ns: int, wh: float, cam_smooth: float | None, cam_size: float = 1e-3) -> tuple[list[np.ndarray], np.ndarray]:
    """Boat tracks and the camera correction (ns, 2). cam_smooth None = camera fixed."""
    off = np.cumsum([0] + [2 * len(b["k"]) for b in boats])
    nc = 0 if cam_smooth is None else 2 * ns
    r_, c_, v_, rhs = [], [], [], []

    def row(cols: list[int], vals: list[float], b: float) -> None:
        r_.extend([len(rhs)] * len(cols)); c_.extend(cols); v_.extend(vals); rhs.append(b)

    for bi, b in enumerate(boats):
        o, k, t, raw = off[bi], b["k"], b["t"], b["raw"]
        dt = np.maximum(np.diff(t), 1e-3)
        for i in range(len(k)):
            for c in range(2):
                cols, vals = [o + 2 * i + c], [1.0]
                if nc:
                    cols.append(off[-1] + 2 * k[i] + c); vals.append(-1.0)
                row(cols, vals, raw[i, c])
        s = np.sqrt(LAM)
        for i in range(1, len(k) - 1):
            for c in range(2):
                row([o + 2 * (i + 1) + c, o + 2 * i + c, o + 2 * (i - 1) + c], [s / dt[i], -s * (1 / dt[i] + 1 / dt[i - 1]), s / dt[i - 1]], 0.0)
        for i in range(len(k) - 1):
            w = np.sqrt(wh) * b["conf"][i] / dt[i]
            nx, ny = -b["hd"][i, 1], b["hd"][i, 0]
            row([o + 2 * (i + 1), o + 2 * (i + 1) + 1, o + 2 * i, o + 2 * i + 1], [w * nx, w * ny, -w * nx, -w * ny], 0.0)
    if nc:
        s, z = np.sqrt(cam_smooth) / 0.2, np.sqrt(cam_size)
        for k in range(ns):
            for c in range(2):
                j = off[-1] + 2 * k + c
                row([j], [z], 0.0)
                if 0 < k < ns - 1:
                    row([j + 2, j, j - 2], [s, -2 * s, s], 0.0)
    a = sp.csr_matrix((v_, (r_, c_)), shape=(len(rhs), off[-1] + nc))
    x = spl.spsolve((a.T @ a).tocsc(), a.T @ np.array(rhs))
    return [x[off[i]:off[i + 1]].reshape(-1, 2) for i in range(len(boats))], (x[off[-1]:].reshape(ns, 2) if nc else np.zeros((ns, 2)))


def smooth_track(b: dict, shift: np.ndarray) -> np.ndarray:
    return solve([{**b, "raw": b["raw"] + shift[b["k"]], "conf": np.zeros(len(b["k"]))}], len(shift), 0.0, None)[0][0]


def fold_err(p: np.ndarray, b: dict) -> np.ndarray:
    v = np.gradient(p, b["t"], axis=0)
    m = (np.hypot(*v.T) > 0.15) & (b["conf"] > 0.3)
    cross = np.abs(v[:, 0] * b["hd"][:, 1] - v[:, 1] * b["hd"][:, 0]) / np.maximum(np.hypot(*v.T), 1e-6)
    return np.degrees(np.arcsin(np.clip(cross, 0, 1)))[m]


def build(clip_dir: str, root: str) -> tuple[dict, list]:
    med = torch.load(f"{KP_DIR}/kp.pt", weights_only=False)["med"]
    ae = AE(len(med)); ae.load_state_dict(torch.load(f"{KP_DIR}/ae.pt", map_location="cpu")); ae.eval()
    d = load(clip_dir, root, med)
    clips = sorted(np.unique(d["clip"]), key=lambda n: (n.split("_")[0], int(n.split("_")[1])))
    fold_of = {c: i % 5 for i, c in enumerate(np.unique(d["clip"]))}
    all_code = {c: codes(np.load(f"{clip_dir}/{c}.npz"), np.load(f"{clip_dir}/{c}_map_tracks.npz")["det"], ae) for c in clips}
    stack = np.concatenate(list(all_code.values()))
    mu = stack.mean(0)
    vt = np.linalg.svd(stack - mu, full_matrices=False)[2]
    sd = ((stack - mu) @ vt.T).std(0)
    to_x = lambda a: ((a - mu) @ vt.T / sd).astype(np.float32)  # noqa: E731
    xtr = {c: codes(np.load(f"{clip_dir}/{c}.npz"), d["det"][d["clip"] == c], ae) for c in clips}
    heads = {f: fit(np.concatenate([to_x(xtr[c]) for c in clips if fold_of[c] != f]), np.concatenate([d["y"][d["clip"] == c] for c in clips if fold_of[c] != f]).astype(np.float32), 0) for f in range(5)}
    data = {}
    for c in clips:
        tr, cam = np.load(f"{clip_dir}/{c}_map_tracks.npz"), np.load(f"{clip_dir}/{c}_map_camera.npz")
        with torch.no_grad():
            out = heads[fold_of[c]](torch.tensor(to_x(all_code[c])).cuda()).cpu().numpy()
        boats = []
        for b in np.unique(tr["boat"]):
            m = tr["boat"] == b
            k = tr["sample"][m]
            los = tr["world"][m] - cam["pos"][k]
            los = los / np.hypot(*los.T)[:, None]
            hw = out[m][:, 1:2] * los + out[m][:, 0:1] * np.stack([los[:, 1], -los[:, 0]], 1)
            boats.append({"k": k, "t": cam["tsec"][k], "raw": tr["raw"][m], "ref": tr["world"][m], "conf": np.clip(np.hypot(*hw.T), 0, 1), "hd": hw / np.maximum(np.hypot(*hw.T), 1e-6)[:, None]})
        data[c] = (boats, len(cam["tsec"]), cam)

    return data, clips


def main() -> None:
    clip_dir, root, prefix = sys.argv[1:4]
    data, clips = build(clip_dir, root)
    # check on a boat left out of the camera fit
    print("boat left out of the camera fit: angle between its travel and its own sail-shape heading line (median, deg; lower = the camera correction carried over)")
    base = np.concatenate([fold_err(b["ref"], b) for c in clips for b in data[c][0]])
    print(f"   solver as it is: {np.median(base):.1f}")
    settings = [(wh, cs) for wh in (0.5, 5.0, 50.0) for cs in (100.0, 10.0, 1.0)]
    for wh, cs in settings:
        errs, size = [], []
        for c in clips:
            boats, ns, _ = data[c]
            if len(boats) < 4:
                continue
            for j in range(len(boats)):
                _, shift = solve(boats[:j] + boats[j + 1:], ns, wh, cs)
                errs.append(fold_err(smooth_track(boats[j], shift), boats[j]))
                size.append(np.hypot(*shift.T))
        print(f"   heading penalty {wh:>4}, camera smoothness {cs:>5}: {np.median(np.concatenate(errs)):.1f}   (camera moved by a median of {np.median(np.concatenate(size)):.2f} masts, up to {np.quantile(np.concatenate(size), 0.95):.2f})", flush=True)

    wh, cs = 50.0, 1.0
    moved = []
    for page in range(0, len(clips), 9):
        fig, axs = plt.subplots(3, 3, figsize=(16.5, 17.5), facecolor="white")
        fig.suptitle(f"Top-down tracks: strong heading prior, camera path free ({page // 9 + 1} of {(len(clips) + 8) // 9})", x=0.01, y=0.992, ha="left", fontsize=15, color=INK, weight="bold")
        fig.text(0.01, 0.972, f"Blue: boats and camera solved together (heading penalty {wh:g}, camera only asked to be smooth). Grey: the solver's tracks and camera path. Orange ticks: sail-shape heading line every 3 s.\nOpen circle = start, dot = end, squares = camera at the start; the lines from them are the camera paths. Axes in mast heights; grid squares are 5 masts (30 m).", fontsize=10, color=INK2, va="top")
        for ax, c in zip(axs.flat, clips[page:page + 9]):
            boats, ns, cam = data[c]
            ps, shift = solve(boats, ns, wh, cs)
            pts = []
            for b, p in zip(boats, ps):
                moved.append(np.hypot(*(p - b["ref"]).T))
                ax.plot(b["ref"][:, 0], b["ref"][:, 1], color="#b0b0b0", lw=1.6, zorder=1)
                ax.plot(p[:, 0], p[:, 1], color=BLUE, lw=1.4, zorder=3)
                ax.scatter(*p[0], s=26, facecolors="white", edgecolors=BLUE, linewidths=1.3, zorder=4)
                ax.scatter(*p[-1], s=26, c=BLUE, zorder=4, linewidths=0)
                for i in range(7, len(p), 15):
                    h = 0.9 * b["conf"][i] * b["hd"][i]
                    ax.plot([p[i, 0] - h[0], p[i, 0] + h[0]], [p[i, 1] - h[1], p[i, 1] + h[1]], color=ORANGE, lw=1.3, zorder=2, solid_capstyle="round")
                pts += [p, b["ref"]]
            cp = cam["pos"]
            ax.plot(cp[:, 0], cp[:, 1], color="#b0b0b0", lw=1.6, zorder=1)
            ax.plot(cp[:, 0] + shift[:, 0], cp[:, 1] + shift[:, 1], color=BLUE, lw=1.4, ls=(0, (4, 2)), zorder=3)
            ax.scatter(*cp[0], marker="s", s=36, c=INK, zorder=5)
            pts = np.concatenate(pts + [cp, cp + shift])
            lo, hi = pts.min(0) - 2, pts.max(0) + 2
            half, mid = 0.5 * max(hi - lo), 0.5 * (lo + hi)
            ax.set_xlim(mid[0] - half, mid[0] + half); ax.set_ylim(mid[1] - half, mid[1] + half); ax.set_aspect("equal")
            ax.set_xticks(np.arange(np.ceil((mid[0] - half) / 5) * 5, mid[0] + half, 5)); ax.set_yticks(np.arange(np.ceil((mid[1] - half) / 5) * 5, mid[1] + half, 5))
            ax.grid(color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
            ax.tick_params(labelsize=8, labelcolor=INK2, color="#d0d0d0")
            for s_ in ax.spines.values():
                s_.set_color("#d0d0d0")
            v, s0 = c.split("_")
            sec = int(s0) / 29.97
            ax.set_title(f"{v}  from {int(sec // 60)}:{int(sec % 60):02d}   camera correction up to {np.hypot(*shift.T).max():.1f} masts", loc="left", fontsize=10.5, color=INK)
        for ax in axs.flat[len(clips[page:page + 9]):]:
            ax.axis("off")
        fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=2.5); fig.savefig(f"{prefix}_{page // 9 + 1}.png", dpi=110)
        plt.close(fig)
    mv = np.concatenate(moved)
    print(f"maps written with heading penalty {wh:g}, camera smoothness {cs:g}: boats move by a median of {np.median(mv):.2f} masts from the solver's tracks ({np.quantile(mv, 0.9):.2f} at the 90th percentile)")


if __name__ == "__main__":
    main()
