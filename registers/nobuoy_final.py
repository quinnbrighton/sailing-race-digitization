"""Final smoothed tracks (confidence-weighted one-pass + heading held to the keypoints) on a camera path corrected
with NO buoy data, against the same final solve on the buoy-pinned camera.
python nobuoy_final.py CLIP_DIR CROP_ROOT OUT.png"""
from __future__ import annotations

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from boat_iterative import fit
from boat_stitch import LAM, RATE0, TURN
from boat_track_video import HEX
from buoy_anchor import place, solve
from kp_code_map import INK, INK2
from kp_heading_joint import build

CLIPS = ("otr2026_28000", "otr2026_85000", "wtr2024d1b_94000")


def final(t: np.ndarray, obs: np.ndarray, cam: np.ndarray, w: np.ndarray, hd: np.ndarray) -> np.ndarray:
    trk = {"t": t, "obs": obs, "cam": cam}
    seen = np.ones(len(t), bool)
    p = fit(trk, seen, w, w, LAM)
    th = np.arctan2(hd[:, 0], hd[:, 1])
    cs = np.stack([np.cos(th), np.sin(th)], 1)
    sm = np.array([cs[max(0, i - 3):i + 4].mean(0) for i in range(len(th))])
    ths = np.arctan2(sm[:, 1], sm[:, 0])
    rate = np.array([abs(np.degrees(np.angle(np.exp(1j * (ths[min(len(th) - 1, i + 5)] - ths[max(0, i - 5)]))))) / max((min(len(th) - 1, i + 5) - max(0, i - 5)) * 0.2, 0.2) for i in range(len(th))])
    for _ in range(3):
        v = np.gradient(p, t, axis=0)
        nrm = np.stack([-v[:, 1], v[:, 0]], 1) / np.maximum(np.hypot(*v.T), 1e-6)[:, None]
        wt = np.sqrt(LAM * TURN) / (1 + (rate / RATE0) ** 2) * np.clip(np.hypot(*v.T) * 6 / 0.5, 0, 1)
        p = fit(trk, seen, w, w, LAM, (nrm, wt))
    return p


def main() -> None:
    clip_dir, root, out = sys.argv[1:4]
    data, _ = build(clip_dir, root)
    kf = np.array(json.load(open("../harvest_run/kp128/boat_kalman_both.json"))["conf"][3:])
    fig, axs = plt.subplots(3, 2, figsize=(14, 20), facecolor="white")
    tot = {"ang": [], "dsp": [], "zf": [], "zp": []}
    for r, c in enumerate(CLIPS):
        boats, ns, cam = data[c]
        z, tr, an = np.load(f"{clip_dir}/{c}.npz"), np.load(f"{clip_dir}/{c}_map_tracks.npz"), np.load(f"{clip_dir}/{c}_map_anchored.npz")
        sol = solve(boats, [], cam["pos"], 500.0, 1e4, True)
        res = {"free": [], "pin": []}
        for i, b in enumerate(boats):
            m = tr["boat"] == i + 1
            det, k = tr["det"][m], b["k"]
            conf = np.stack([1 - (z["agree"][det] > 0.5).mean(1), (~tr["good"][m]).astype(float), z["pres"][det]], 1)
            w = np.exp(-conf @ kf)
            res["free"].append(final(b["t"], place(b["raw"], k, cam["pos"], sol), cam["pos"][k], w, b["hd"]))
            res["pin"].append(final(b["t"], b["raw"] + an["shift"][k], an["cam_pos"][k], w, b["hd"]))
        ang, dsp, zf, zp, dpos = [], [], [], [], []
        for b, pf, pp in zip(boats, res["free"], res["pin"]):
            vf, vp = np.gradient(pf, b["t"], axis=0) * 6, np.gradient(pp, b["t"], axis=0) * 6
            sf, sp_ = np.hypot(*vf.T), np.hypot(*vp.T)
            mv = (sf > 0.5) & (sp_ > 0.5)
            ang.append(np.degrees(np.arccos(np.clip((vf * vp).sum(1)[mv] / (sf * sp_)[mv], -1, 1)))); dsp.append(np.abs(sf - sp_))
            zf.append(np.hypot(*np.diff(vf, axis=0).T)); zp.append(np.hypot(*np.diff(vp, axis=0).T)); dpos.append(pf - pp)
        ang, dsp, zf, zp = (np.concatenate(a) for a in (ang, dsp, zf, zp))
        d = np.concatenate(dpos); d = np.hypot(*(d - np.median(d, 0)).T) * 6
        for key, val in zip(tot, (ang, dsp, zf, zp)):
            tot[key].append(val)
        print(f"RESULT {c}: travel direction differs by median {np.median(ang):.0f} deg (within 20 deg on {np.mean(ang < 20):.0%}, over 45 deg on {np.mean(ang > 45):.0%}); speed differs by median {np.median(dsp):.2f} m/s; position median {np.median(d):.1f} m; velocity change per frame: no buoys {np.median(zf):.3f} (95th {np.quantile(zf, .95):.2f}), pinned {np.median(zp):.3f} (95th {np.quantile(zp, .95):.2f}) m/s")
        allp = np.concatenate(res["free"] + res["pin"])
        lo, hi = allp.min(0) - 1.5, allp.max(0) + 1.5
        half, mid = 0.5 * max(hi - lo), 0.5 * (lo + hi)
        v_, s0 = c.split("_")
        sec = int(s0) / 29.97
        for ax, key, title in zip(axs[r], ("free", "pin"), ("no buoys, final smoothed solve", "buoys pinned, final smoothed solve")):
            for i, p in enumerate(res[key]):
                ax.plot(p[:, 0], p[:, 1], color=HEX[i % len(HEX)], lw=1.8)
                ax.scatter(*p[0], s=24, facecolors="white", edgecolors=INK, linewidths=1.1, zorder=4); ax.scatter(*p[-1], s=24, c=INK, zorder=4, linewidths=0)
            ax.set_xlim(mid[0] - half, mid[0] + half); ax.set_ylim(mid[1] - half, mid[1] + half); ax.set_aspect("equal")
            ax.set_xticks(np.arange(np.ceil((mid[0] - half) / 5) * 5, mid[0] + half, 5)); ax.set_yticks(np.arange(np.ceil((mid[1] - half) / 5) * 5, mid[1] + half, 5))
            ax.grid(color="#e9e9e9", lw=0.8); ax.set_axisbelow(True); ax.tick_params(labelsize=8, labelcolor=INK2, color="#d0d0d0")
            for s_ in ax.spines.values():
                s_.set_color("#d0d0d0")
            ax.set_title(f"{v_} from {int(sec // 60)}:{int(sec % 60):02d}: {title}", loc="left", fontsize=11, color=INK)
        np.savez(f"{clip_dir}/{c}_map_nobuoy_final.npz", boat=tr["boat"], sample=tr["sample"], world=np.concatenate(res["free"]), shift=sol["shift"], pan=sol["pan"])
    a = {k: np.concatenate(v) for k, v in tot.items()}
    print(f"RESULT all three: travel direction differs by median {np.median(a['ang']):.0f} deg (within 20 deg on {np.mean(a['ang'] < 20):.0%}); speed by median {np.median(a['dsp']):.2f} m/s; velocity change per frame no buoys {np.median(a['zf']):.3f}, pinned {np.median(a['zp']):.3f} m/s")
    fig.suptitle("Final smoothed tracks with no buoy data against the buoy-pinned ones", x=0.01, y=0.995, ha="left", fontsize=15, color=INK, weight="bold")
    fig.text(0.01, 0.981, "Both columns use the same final solve (trust from keypoint confidence, speed-change penalty, heading held to the keypoints); only the camera path differs.\nSame boats and colours across each row. Open circle = start, dot = end. Axes in mast heights; grid squares 5 masts (30 m).", fontsize=10, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.965)); fig.savefig(out, dpi=95)


if __name__ == "__main__":
    main()
