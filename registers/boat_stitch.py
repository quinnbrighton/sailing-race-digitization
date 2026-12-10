"""Repair identity breaks in the tracks of one clip, then redo the one-pass solve.
python boat_stitch.py CLIP_DIR CLIP
1. Every detector fragment that looks like a sailboat is used, including short ones the solver threw away
   (their map position comes from the box foot and the solved camera).
2. Frames where a box has slid onto another boat are dropped.
3. A fragment that ends is joined to one that starts within 8 s where the first boat would have coasted to.
4. One-pass smooth track per joined boat; the unobserved stretch is bridged by the motion prior.
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.optimize import minimize

from boat_iterative import fit
from kp_heading_joint import build
from kp_topdown import cam_to_world, to_ground

LAM = 2.0
TURN = 20.0  # extra penalty on turning while the keypoint heading holds steady, as a multiple of LAM
RATE0 = 15.0  # deg/s of keypoint-heading change at which the turning penalty is halved
MAX_GAP = 40  # samples (8 s)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def follow(z: np.lib.npyio.NpzFile, samp: np.ndarray, box: np.ndarray, tid: np.ndarray, frac: np.ndarray, pres: np.ndarray, clip_dir: str) -> tuple:
    """Where the detector drops a boat that is still in view, follow it with a visual tracker until the detector finds it again.
    The followed frames are added as box-only detections and the re-found fragment takes the same identity."""
    import os

    import cv2
    step, s0, ns = int(z["step"]), int(z["s0"]), int(z["ns"])
    n_real = len(samp)
    video = os.path.normpath(os.path.join(clip_dir, "..", str(z["video"])))
    ok_ids = [int(t) for t in np.unique(tid) if (tid == t).sum() >= 5 and np.median(frac[tid == t]) >= 0.5]
    queue = sorted(ok_ids, key=lambda t: samp[tid == t].max())
    while queue:
        t = queue.pop(0)
        ix = np.where(tid == t)[0]
        if not len(ix):
            continue  # already absorbed into another boat
        last = ix[np.argmax(samp[ix])]
        ke, b0 = int(samp[last]), box[last]
        if ke >= ns - 2 or b0[0] < 8 or b0[2] > 1272 or b0[1] < 8 or b0[3] > 712:
            continue  # runs to the end of the clip, or leaves the frame
        cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_FRAMES, s0 + ke * step)
        _, img = cap.read()
        trk = cv2.TrackerMIL_create(); trk.init(img, (int(b0[0] - 4), int(b0[1] - 4), int(b0[2] - b0[0] + 8), int(b0[3] - b0[1] + 8)))
        got, joined = [], None
        for fr in range(ke * step + 1, min(ke + 100, ns - 1) * step + 1):
            ok, img = cap.read()
            if not ok:
                break
            _, bb = trk.update(img)
            if fr % step:
                continue
            k = fr // step
            tb = np.array([bb[0] + 4, bb[1] + 4, bb[0] + bb[2] - 4, bb[1] + bb[3] - 4], float)
            c = np.array([bb[0] + bb[2] / 2, bb[1] + bb[3] / 2])
            here = [i for i in np.where(samp[:n_real] == k)[0] if tid[i] != t and box[i, 0] - 0.25 * bb[2] < c[0] < box[i, 2] + 0.25 * bb[2] and box[i, 1] - 0.5 * bb[3] < c[1] < box[i, 3] + 0.5 * bb[3]]
            if here:
                o = int(tid[here[0]])
                joined = o if samp[tid == o].min() == k else -1  # a fragment that starts here = the same boat re-found; otherwise the tracker ran into another boat
                break
            got.append((k, tb))
        cap.release()
        if joined is None or joined < 0:
            print(f"RESULT fragment id {t} ends at {ke * 0.2:.1f} s in view; followed it for {len(got) * 0.2:.1f} s but {'ran into another boat' if joined else 'the detector never found it again'}: not used")
            continue
        print(f"RESULT fragment id {t} lost by the detector at {ke * 0.2:.1f} s while still in view; followed visually for {len(got) * 0.2:.1f} s until the detector found it again as id {joined}")
        tid[tid == joined] = t
        queue.insert(0, t)  # the joined boat may be dropped again later
        samp = np.r_[samp, [g[0] for g in got]]; box = np.r_[box, np.array([g[1] for g in got]).reshape(-1, 4)]
        tid = np.r_[tid, np.full(len(got), t)]; frac = np.r_[frac, np.full(len(got), 0.5)]; pres = np.r_[pres, np.zeros(len(got))]
    return samp, box, tid, frac, pres, n_real


def main() -> None:
    clip_dir, clip = sys.argv[1:3]
    z = np.load(f"{clip_dir}/{clip}.npz", allow_pickle=True)
    tr, an, cam = (np.load(f"{clip_dir}/{clip}{s}.npz") for s in ("_map_tracks", "_map_anchored", "_map_camera"))
    kf = np.array(json.load(open("../harvest_run/kp128/boat_kalman_both.json"))["conf"][3:])
    samp = (z["frame"] - int(z["s0"])) // int(z["step"])
    box, tid, frac = z["box"], z["track"], (z["agree"] > 0.5).mean(1)
    f, cx, cy = float(cam["f"]), float(cam["cx"]), float(cam["cy"])
    pres = z["pres"].copy()
    samp, box, tid, frac, pres, n_real = follow(z, samp, box, tid, frac, pres, clip_dir)

    def project(ix: np.ndarray, off: np.ndarray) -> np.ndarray:
        k = samp[ix]
        x = 0.5 * (box[ix, 0] + box[ix, 2]) + off[0] * (box[ix, 3] - box[ix, 1]); y = box[ix, 3] + off[1] * (box[ix, 3] - box[ix, 1])
        gx, gz = to_ground(x, y, f, cam["y0"][k], cam["cam_h"][k], cx, cy)
        return np.stack(cam_to_world(gx, gz, cam["psi"][k], cam["pos"][k]), 1)

    off = minimize(lambda o: np.median(np.hypot(*(project(tr["det"], o) - tr["raw"]).T)), [0.0, 0.0], method="Nelder-Mead").x
    miss = np.hypot(*(project(tr["det"], off) - tr["raw"]).T) * 6
    print(f"RESULT box-foot positions vs the solver's keypoint positions on solved detections: median {np.median(miss):.2f} m, 90th pct {np.quantile(miss, .9):.2f} m")

    solved = {int(d): i for i, d in enumerate(tr["det"])}
    heads = build(clip_dir, sys.argv[3])[0][clip][0]
    hd_row = np.concatenate([b["hd"] for b in heads])  # keypoint heading guess per solved detection, map frame
    assert len(hd_row) == len(tr["det"])
    frags = []
    for t in np.unique(tid):
        ix = np.where(tid == t)[0]
        ix = ix[np.argsort(samp[ix])]
        if len(ix) < 5 or np.median(frac[ix]) < 0.5:
            continue  # too short, or not a sailboat (keypoints do not fit)
        in_solve = np.array([int(i) in solved for i in ix])
        obs = project(ix, off)
        obs[in_solve] = tr["raw"][[solved[int(i)] for i in ix[in_solve]]]
        good = np.zeros(len(ix), bool); good[in_solve] = tr["good"][[solved[int(i)] for i in ix[in_solve]]]
        boat = int(tr["boat"][solved[int(ix[in_solve][0])]]) if in_solve.any() else None
        frags.append({"id": int(t), "boat": boat, "ix": ix, "k": samp[ix], "obs": obs + an["shift"][samp[ix]], "good": good, "keep": np.ones(len(ix), bool)})

    # frames where this box sits on a different boat: it overlaps where another fragment's box is, or was a moment ago
    for a in frags:
        for j, i in enumerate(a["ix"]):
            slid = not a["good"][j] and pres[i] > 0.5
            for b in frags:
                if b is a or slid:
                    continue
                near = np.where(np.abs(b["k"] - a["k"][j]) <= 3)[0]
                slid = any(iou(box[i], box[b["ix"][n]]) > 0.6 for n in near)
            a["keep"][j] = not slid
        while a["keep"].any() and not a["keep"][-1 - np.argmax(a["keep"][::-1]):].all():
            break
    for a in frags:
        dropped = a["k"][~a["keep"]]
        if len(dropped):
            print(f"RESULT fragment id {a['id']} (boat {a['boat']}): dropped {len(dropped)} frames where the box sits on another boat: samples {dropped.tolist()[:12]}{'...' if len(dropped) > 12 else ''}")
        for key in ("ix", "k", "obs", "good"):
            a[key] = a[key][a["keep"]]
    frags = [a for a in frags if len(a["k"]) >= 5]

    def vel(a: dict, tail: bool) -> np.ndarray:
        s = slice(-10, None) if tail else slice(0, 10)
        k, p = a["k"][s], a["obs"][s]
        return np.polyfit(k, p, 1)[0] if len(k) >= 4 else np.zeros(2)  # masts per sample

    cands = []
    for a in frags:
        for b in frags:
            gap = b["k"][0] - a["k"][-1]
            if a is b or not 0 < gap <= MAX_GAP:
                continue
            v = 0.5 * (vel(a, True) + vel(b, False))
            pa, pb = np.median(a["obs"][-3:], 0), np.median(b["obs"][:3], 0)
            d = float(np.hypot(*(pa + v * gap - pb))) * 6
            if d < 4.0 + 2.0 * gap * 0.2:  # metres: 4 m plus 2 m per second apart
                cands.append((d, a["id"], b["id"], int(gap)))
    nxt, prv = {}, {}
    for d, ia, ib, gap in sorted(cands):
        if ia not in nxt and ib not in prv:
            nxt[ia], prv[ib] = ib, ia
            print(f"RESULT joined fragment id {ia} -> id {ib}: {gap * 0.2:.1f} s apart, {d:.1f} m from where it would have coasted")
    by_id = {a["id"]: a for a in frags}
    chains = []
    for a in frags:
        if a["id"] in prv:
            continue
        ch, i = [a], a["id"]
        while i in nxt:
            i = nxt[i]; ch.append(by_id[i])
        if sum(len(c["k"]) for c in ch) >= 60:
            chains.append(ch)
    chains.sort(key=lambda ch: (ch[0]["k"][0], ch[0]["id"]))

    out = {"boat": [], "sample": [], "world": [], "observed": [], "box": []}
    obs_all: list[np.ndarray] = []
    for n, ch in enumerate(chains):
        k_obs = np.concatenate([c["k"] for c in ch]); ix = np.concatenate([c["ix"] for c in ch]); obs = np.concatenate([c["obs"] for c in ch]); good = np.concatenate([c["good"] for c in ch])
        k_all = np.arange(k_obs[0], k_obs[-1] + 1)
        pos = np.searchsorted(k_all, k_obs)
        seen = np.zeros(len(k_all), bool); seen[pos] = True
        o = np.stack([np.interp(k_all, k_obs, obs[:, a]) for a in range(2)], 1)
        obs_all.append(o)
        w = np.ones(len(k_all)); w[pos] = np.exp(-np.stack([1 - frac[ix], (~good).astype(float), pres[ix]], 1) @ kf)
        bx = np.full((len(k_all), 4), np.nan); bx[pos] = box[ix]
        trk = {"t": cam["tsec"][k_all], "obs": o, "cam": an["cam_pos"][k_all]}
        p0 = fit(trk, seen, w, w, LAM)
        # keypoint heading along the track: smoothed over 1 s, then how fast it is turning (deg/s)
        has = np.array([int(i) in solved for i in ix])
        th = np.full(len(k_all), np.nan)
        hh = hd_row[[solved[int(i)] for i in ix[has]]]
        th[pos[has]] = np.arctan2(hh[:, 0], hh[:, 1])
        cs = np.stack([np.cos(th), np.sin(th)], 1)
        sm = np.array([np.nanmean(cs[max(0, i - 3):i + 4], 0) if np.isfinite(cs[max(0, i - 3):i + 4]).any() else [np.nan, np.nan] for i in range(len(th))])
        ths = np.arctan2(sm[:, 1], sm[:, 0])
        rate = np.full(len(th), np.nan)
        for i in range(len(th)):
            a_, b_ = max(0, i - 5), min(len(th) - 1, i + 5)
            if np.isfinite(ths[a_]) and np.isfinite(ths[b_]) and b_ > a_:
                rate[i] = abs(np.degrees(np.angle(np.exp(1j * (ths[b_] - ths[a_]))))) / ((b_ - a_) * 0.2)
        p = p0
        for _ in range(3):  # the sideways direction comes from the current track, so repeat a few times
            v = np.gradient(p, trk["t"], axis=0)
            sp = np.hypot(*v.T) * 6
            nrm = np.stack([-v[:, 1], v[:, 0]], 1) / np.maximum(np.hypot(*v.T), 1e-6)[:, None]
            wt = np.sqrt(LAM * TURN) / (1 + (np.nan_to_num(rate, nan=1e3) / RATE0) ** 2) * np.clip(sp / 0.5, 0, 1)
            p = fit(trk, seen, w, w, LAM, (nrm, wt))
        out.setdefault("plain", []).append(p0); out.setdefault("kp_rate", []).append(rate)
        kp_ok = np.zeros(len(k_all), bool); kp_ok[pos] = good  # position measured from keypoints (not the box, not bridged)
        out.setdefault("from_keypoints", []).append(kp_ok)
        for key, val in zip(("boat", "sample", "world", "observed", "box"), (np.full(len(k_all), n + 1), k_all, p, seen, bx)):
            out[key].append(val)
        was = [f"boat {c['boat']}" if c["boat"] else f"unused id {c['id']}" for c in ch]
        print(f"RESULT new boat {n + 1}: {k_all[0] * 0.2:.0f}-{k_all[-1] * 0.2:.0f} s, was {' + '.join(was)}; {int((~seen).sum())} samples bridged")
    def stats(ps: list[np.ndarray]) -> str:
        zz, tv, fr = [], [], []
        for p_, k_, o_, s_ in zip(ps, out["sample"], obs_all, out["observed"]):
            v = np.diff(p_, axis=0) / 0.2 * 6
            zz.append(np.hypot(*np.diff(v, axis=0).T))
            h = np.unwrap(np.arctan2(v[:, 0], v[:, 1]))[np.hypot(*v.T) > 0.3]
            tv.append(np.degrees(np.abs(np.diff(h)).sum()) / max(len(h) * 0.2, 1) if len(h) > 2 else 0.0)
            fr.append(np.hypot(*(p_ - o_).T)[s_] * 6)
        return f"velocity change per frame median {np.median(np.concatenate(zz)):.3f} m/s (95th pct {np.quantile(np.concatenate(zz), .95):.3f}); turning {np.mean(tv):.1f} deg per second of track; distance from single-frame positions median {np.median(np.concatenate(fr)):.2f} m (95th pct {np.quantile(np.concatenate(fr), .95):.2f})"
    print("RESULT stitched, plain one-pass:   ", stats(out["plain"]))
    print("RESULT stitched, heading held:     ", stats(out["world"]))
    np.savez(f"{clip_dir}/{clip}_map_stitched_plain.npz", **{k: np.concatenate(out[k]) for k in ("boat", "sample", "observed", "box")}, world=np.concatenate(out["plain"]))
    out = {k: v for k, v in out.items() if k != "plain"}
    np.savez(f"{clip_dir}/{clip}_map_stitched.npz", **{k: np.concatenate(v) for k, v in out.items()}, speed_change_penalty=LAM)


if __name__ == "__main__":
    main()
