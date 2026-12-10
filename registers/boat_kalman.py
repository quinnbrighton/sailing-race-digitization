"""A Kalman filter for boat position on the map, tuned on the clips whose camera path is pinned by buoys.
python boat_kalman.py CLIP_DIR OUT.png OUT_PARAMS.json
State: position and velocity (masts, masts/s); boats keep their velocity apart from random accelerations.
Observation: the boat's map position from one frame, noisier along the line of sight than across it, more so far away.
Three numbers are tuned so the filter predicts each next observation as well as possible:
  accel   - how hard boats accelerate (masts/s^2 per root-second)
  across  - observation noise across the line of sight (masts)
  along   - observation noise along the line of sight at 10 masts range (masts; grows in proportion to range)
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
from scipy.optimize import minimize

from kp_code_map import BLUE, INK, INK2, ORANGE

H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])


def tracks_of(clip_dir: str, clip: str) -> list[dict]:
    tr, cam, an = np.load(f"{clip_dir}/{clip}_map_tracks.npz"), np.load(f"{clip_dir}/{clip}_map_camera.npz"), np.load(f"{clip_dir}/{clip}_map_anchored.npz")
    z = np.load(f"{clip_dir}/{clip}.npz")
    out = []
    for b in np.unique(tr["boat"]):
        m = tr["boat"] == b
        k = tr["sample"][m]
        frac = (z["agree"][tr["det"][m]] > 0.5).mean(1)  # share of the 49 keypoints that agree with the image
        conf = np.stack([1 - frac, (~tr["good"][m]).astype(float), z["pres"][tr["det"][m]]], 1)  # hidden share, position from the box only, second boat in the crop
        out.append({"clip": clip, "k": k, "t": cam["tsec"][k], "obs": tr["raw"][m] + an["shift"][k], "cam": an["cam_pos"][k], "conf": conf})
    return out


def step(x: np.ndarray, p: np.ndarray, dt: float, q: float) -> tuple[np.ndarray, np.ndarray]:
    f = np.eye(4); f[0, 2] = f[1, 3] = dt
    g = np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]]) * q * q
    qm = np.zeros((4, 4)); qm[np.ix_([0, 2], [0, 2])] = g; qm[np.ix_([1, 3], [1, 3])] = g
    return f @ x, f @ p @ f.T + qm


def noise(pos: np.ndarray, cam: np.ndarray, across: float, along: float) -> np.ndarray:
    los = pos - cam
    rng = max(np.hypot(*los), 1e-3)
    u = los / rng
    v = np.array([-u[1], u[0]])
    return (along * rng / 10) ** 2 * np.outer(u, u) + across ** 2 * np.outer(v, v)


def run(tr: dict, prm: np.ndarray, upto: int | None = None) -> dict:
    """Filter one track. Returns per-observation innovation, its covariance, log-likelihood, and the filtered states."""
    q, across, along = prm[:3]
    t, z, cam = tr["t"], tr["obs"], tr["cam"]
    scale = np.exp(2 * tr["conf"] @ prm[3:]) if len(prm) > 3 else np.ones(len(t))  # noise variance multiplier per observation
    n = len(t) if upto is None else upto
    x = np.r_[z[0], 0, 0]
    p = np.diag([1.0, 1.0, 0.25, 0.25])
    xs, ps, xp, pp, inn, ll = [], [], [], [], [], 0.0
    for i in range(n):
        if i:
            x, p = step(x, p, t[i] - t[i - 1], q)
        xp.append(x); pp.append(p)
        r = noise(x[:2], cam[i], across, along) * scale[i]
        s = H @ p @ H.T + r
        e = z[i] - x[:2]
        si = np.linalg.inv(s)
        if i > 4:
            ll += -0.5 * (e @ si @ e + np.log(np.linalg.det(s)) + 2 * np.log(2 * np.pi))
        kg = p @ H.T @ si
        x = x + kg @ e
        p = (np.eye(4) - kg @ H) @ p
        xs.append(x); ps.append(p); inn.append(e)
    return {"x": np.array(xs), "p": np.array(ps), "xp": np.array(xp), "pp": np.array(pp), "inn": np.array(inn), "ll": ll}


def smooth(tr: dict, prm: np.ndarray) -> np.ndarray:
    """Filter forward, then pass back through (uses later observations too): the best track given everything."""
    f = run(tr, prm)
    xs, ps = f["x"].copy(), f["p"].copy()
    for i in range(len(xs) - 2, -1, -1):
        dt = tr["t"][i + 1] - tr["t"][i]
        fm = np.eye(4); fm[0, 2] = fm[1, 3] = dt
        c = f["p"][i] @ fm.T @ np.linalg.inv(f["pp"][i + 1])
        xs[i] = f["x"][i] + c @ (xs[i + 1] - f["xp"][i + 1])
        ps[i] = f["p"][i] + c @ (ps[i + 1] - f["pp"][i + 1]) @ c.T
    return xs


def tune(trs: list[dict], use_conf: bool = False) -> np.ndarray:
    unpack = lambda lp: np.r_[np.exp(lp[:3]), lp[3:]]  # noqa: E731
    obj = lambda lp: -sum(run(tr, unpack(lp))["ll"] for tr in trs)  # noqa: E731
    extra = [0.5, 0.5, 0.5] if use_conf else []
    best = min((minimize(obj, np.r_[np.log(s), extra], method="Nelder-Mead", options={"xatol": 0.02, "fatol": 1.0, "maxiter": 500 if use_conf else 250}) for s in ([0.1, 0.1, 0.3], [0.3, 0.05, 0.1])), key=lambda r: r.fun)
    return unpack(best.x)


def horizons(trs: list[dict], prm: np.ndarray, hs: tuple[float, ...]) -> dict[float, dict[str, float]]:
    """From filtered states every 2 s, coast with no observations and compare with what was then observed."""
    acc: dict[float, list] = {h: [] for h in hs}
    for tr in trs:
        f = run(tr, prm)
        t = tr["t"]
        for i in range(25, len(t), 10):
            for h in hs:
                j = int(np.searchsorted(t, t[i] + h))
                if j >= len(t) or abs(t[j] - t[i] - h) > 0.15:
                    continue
                x, p = step(f["x"][i], f["p"][i], t[j] - t[i], prm[0])
                s = H @ p @ H.T + noise(x[:2], tr["cam"][j], prm[1], prm[2]) * (np.exp(2 * tr["conf"][j] @ prm[3:]) if len(prm) > 3 else 1.0)
                e = tr["obs"][j] - x[:2]
                acc[h].append((np.hypot(*e), e @ np.linalg.inv(s) @ e, np.hypot(*(tr["obs"][j] - f["x"][i][:2])), np.sqrt(np.trace(s))))
    return {h: {"n": len(a), "miss": float(np.median([q[0] for q in a]) * 6), "inside": float(np.mean([q[1] < 5.99 for q in a])), "stay": float(np.median([q[2] for q in a]) * 6), "sigma": float(np.median([q[3] for q in a]) * 6)} for h, a in acc.items() if a}


def main() -> None:
    clip_dir, out, out_json = sys.argv[1:4]
    clips = sorted(os.path.basename(p)[:-17] for p in glob.glob(f"{clip_dir}/*_map_anchored.npz"))
    data = {c: tracks_of(clip_dir, c) for c in clips}
    print(f"{len(clips)} buoy-pinned clips, {sum(len(v) for v in data.values())} boat tracks, {sum(len(t['t']) for v in data.values() for t in v)} observations")
    hs = (1.0, 2.0, 5.0, 10.0)

    def zigzag(tr: dict, prm: np.ndarray) -> np.ndarray:
        """Sawtooth in the filtered track: size of the change in velocity between consecutive samples (m/s)."""
        v = run(tr, prm)["x"][5:, 2:]
        return np.hypot(*np.diff(v, axis=0).T) * 6

    # first: does a low-confidence frame sit further from the track?
    base = tune([t for c in clips for t in data[c]])
    res, cf = [], []
    for c in clips:
        for tr in data[c]:
            sm = smooth(tr, base)[:, :2]
            res.append(np.hypot(*(tr["obs"] - sm).T) * 6); cf.append(tr["conf"])
    res, cf = np.concatenate(res), np.concatenate(cf)
    print("distance of a single-frame position from the smoothed track (median, m), by how much of the boat is hidden:")
    for lo, hi in ((0, 0.1), (0.1, 0.2), (0.2, 0.35), (0.35, 0.5), (0.5, 1.01)):
        m = (cf[:, 0] >= lo) & (cf[:, 0] < hi)
        print(f"   {lo:.0%}-{min(hi, 1):.0%} of keypoints not agreeing: {np.median(res[m]):.2f} m  ({m.mean():.0%} of frames)")
    print(f"   position taken from the box only: {np.median(res[cf[:, 1] > 0.5]):.2f} m ({(cf[:, 1] > 0.5).mean():.0%} of frames); second boat in the crop (score > 0.5): {np.median(res[cf[:, 2] > 0.5]):.2f} m ({(cf[:, 2] > 0.5).mean():.0%}); neither: {np.median(res[(cf[:, 1] < 0.5) & (cf[:, 2] < 0.5) & (cf[:, 0] < 0.1)]):.2f} m")

    held = {h: [] for h in hs}
    for use_conf in (False, True):
        print(f"{'WITH' if use_conf else 'without'} keypoint confidence; tuned on two clips, tested on the third:")
        ll, zz, hz_all = [], [], {h: [] for h in hs}
        for c in clips:
            prm = tune([t for d in clips if d != c for t in data[d]], use_conf)
            hz = horizons(data[c], prm, hs)
            n_obs = sum(len(t["t"]) - 5 for t in data[c])
            ll.append(sum(run(t, prm)["ll"] for t in data[c]) / n_obs)
            zz.append(np.concatenate([zigzag(t, prm) for t in data[c]]))
            for h, v in hz.items():
                hz_all[h].append(v)
            print(f"   test {c}: " + " ".join(f"{p:.3f}" for p in prm) + f" | log-likelihood per observation {ll[-1]:+.2f}", flush=True)
        print(f"   held-out log-likelihood per observation {np.mean(ll):+.3f}; sawtooth in the live track (velocity change per frame): median {np.median(np.concatenate(zz)):.3f} m/s, 95th pct {np.quantile(np.concatenate(zz), 0.95):.3f} m/s")
        print("   coasting with no observations: " + "  ".join(f"{h:g} s: miss {np.mean([v['miss'] for v in hz_all[h]]):.1f} m (staying put {np.mean([v['stay'] for v in hz_all[h]]):.1f}), inside 95% region {np.mean([v['inside'] for v in hz_all[h]]):.0%}" for h in hs))
        held = hz_all
    prm = tune([t for c in clips for t in data[c]], True)
    print(f"tuned on all three with confidence: accel {prm[0] * 6:.2f} m/s^2 per root-s, noise across {prm[1] * 6:.2f} m, along at 60 m range {prm[2] * 6:.2f} m; noise multiplied by {np.exp(prm[3]):.1f}x when every keypoint is hidden ({np.exp(0.3 * prm[3]):.2f}x at 30% hidden), {np.exp(prm[4]):.1f}x when the position comes from the box only, {np.exp(prm[5]):.1f}x with a second boat in the crop")
    json.dump({"accel": float(prm[0]), "across": float(prm[1]), "along_at_10_masts": float(prm[2]), "log_noise_per_hidden_share": float(prm[3]), "log_noise_box_only": float(prm[4]), "log_noise_second_boat": float(prm[5]), "units": "masts, seconds", "tuned_on": clips}, open(out_json, "w"), indent=1)

    fig, axs = plt.subplots(1, 4, figsize=(21, 6.2), facecolor="white", gridspec_kw={"width_ratios": [1, 1, 1, 0.95]})
    fig.suptitle("Kalman filter for boat position, tuned on the three buoy-pinned clips", x=0.01, y=0.995, ha="left", fontsize=14, color=INK, weight="bold")
    for ax, c in zip(axs[:3], clips):
        for tr in data[c]:
            sm = smooth(tr, prm)
            ax.scatter(tr["obs"][:, 0], tr["obs"][:, 1], s=3, c="#b8b8b8", linewidths=0, zorder=1)
            ax.plot(sm[:, 0], sm[:, 1], color=BLUE, lw=1.5, zorder=3)
            ax.scatter(*sm[0, :2], s=24, facecolors="white", edgecolors=BLUE, linewidths=1.2, zorder=4)
            ax.scatter(*sm[-1, :2], s=24, c=BLUE, zorder=4, linewidths=0)
            i = len(tr["t"]) // 2  # one 5 s coast per track, to show what the prior looks like with no observations
            j = int(np.searchsorted(tr["t"], tr["t"][i] + 5.0))
            if j < len(tr["t"]):
                f = run(tr, prm, i + 1)
                x, p = step(f["x"][-1], f["p"][-1], tr["t"][j] - tr["t"][i], prm[0])
                w, v = np.linalg.eigh(p[:2, :2] + noise(x[:2], tr["cam"][j], prm[1], prm[2]))
                ang = np.linspace(0, 2 * np.pi, 60)
                ell = x[:2] + (np.stack([np.cos(ang), np.sin(ang)], 1) * np.sqrt(5.99 * w)) @ v.T
                ax.plot(ell[:, 0], ell[:, 1], color=ORANGE, lw=1.2, zorder=5)
                ax.plot([f["x"][-1][0], x[0]], [f["x"][-1][1], x[1]], color=ORANGE, lw=1.2, zorder=5)
                ax.scatter(*tr["obs"][j], s=22, c=INK, marker="x", linewidths=1.2, zorder=6)
        ax.set_aspect("equal"); ax.grid(color="#e6e6e6", lw=0.8); ax.set_axisbelow(True); ax.tick_params(labelsize=8, labelcolor=INK2, color="#d0d0d0")
        for s_ in ax.spines.values():
            s_.set_color("#d0d0d0")
        v_, s0 = c.split("_")
        sec = int(s0) / 29.97
        ax.set_title(f"{v_} from {int(sec // 60)}:{int(sec % 60):02d}", loc="left", fontsize=11, color=INK)
    axs[0].set_xlabel("grey dots: single-frame positions; blue: filtered track; orange: where the filter expects the boat 5 s after losing it\n(95% region), black cross: where it was then seen. Axes in mast heights.", fontsize=9, color=INK2, loc="left")
    ax = axs[3]
    miss = [np.mean([v["miss"] for v in held[h]]) for h in hs]
    stay = [np.mean([v["stay"] for v in held[h]]) for h in hs]
    ax.plot(hs, stay, color="#9a9a9a", lw=2, marker="o", ms=7, label="assume the boat stays put")
    ax.plot(hs, miss, color=BLUE, lw=2, marker="o", ms=7, label="Kalman prediction")
    for h, a, b in zip(hs, miss, stay):
        ax.annotate(f"{a:.1f} m", (h, a), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=9, color=INK)
        ax.annotate(f"{b:.1f} m", (h, b), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.set_xticks(hs); ax.set_xticklabels([f"{h:g} s" for h in hs]); ax.set_ylim(0, max(stay) * 1.15)
    ax.set_xlabel("time since the boat was last seen", fontsize=9.5, color=INK2); ax.set_ylabel("median miss when it is seen again (m)", fontsize=9.5, color=INK2)
    ax.set_title("Prediction with no observations (clip left out of tuning)", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", labelcolor=INK); ax.grid(color="#e6e6e6", lw=0.8); ax.set_axisbelow(True); ax.tick_params(labelsize=9, labelcolor=INK2, color="#d0d0d0")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"):
        ax.spines[s_].set_color("#d0d0d0")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(out, dpi=110)
    print("wrote", out, "and", out_json)


if __name__ == "__main__":
    main()
