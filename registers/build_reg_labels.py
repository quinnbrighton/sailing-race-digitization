"""Labels and split for register training v2, written next to the set (never overwrites build_reg_set.py's files).
python build_reg_labels.py SET_DIR CLIP_DIR
Writes SET_DIR/crops224_labels.npz:
  box (N,4) frame px, frame_wh (N,2) = (2cx, 2cy)         -> position input for the actual view window
  frame_ok (N,) bool   camera solve trusted (self-consistent clip)  -> frame registers trained only here
  head (N,2) direction of travel vs the camera line of sight (sideways, away), unit; speed (N,) m/s
  head_ok (N,) bool    trusted heading (self-consistent, good sample, speed > 0.5, clip not in BAD_HEADING)
  speed_ok (N,) bool   trusted speed (self-consistent, good sample)
  track (N,) int       global boat-track id;  group (N,) int  frame id (clip, sample) -> cross-boat batches
and SET_DIR/split_v2.npz: train, test, buffer (crop indices), test_clips, buffer_clips.
Split: per video, one contiguous block of clips (by start time) is test; the clip on each side of it is buffer."""
from __future__ import annotations

import collections
import pickle
import sys

import numpy as np

BAD_HEADING = {"wtr2024d1b_30000", "otr2026_51800", "otr2026_55900", "otr2026_79650"}


def main() -> None:
    sd, clip_dir = sys.argv[1:3]
    r = np.load(f"{sd}/crops224_reg.npz"); keys = pickle.load(open(f"{sd}/crops224_keys.pkl", "rb"))
    clips, n = r["clips"], len(keys)
    box = np.zeros((n, 4), np.float32); wh = np.zeros((n, 2), np.float32); head = np.zeros((n, 2), np.float32); speed = np.zeros(n, np.float32)
    frame_ok = np.zeros(n, bool); head_ok = np.zeros(n, bool); speed_ok = np.zeros(n, bool)
    sc = {}
    for ci, c in enumerate(clips):
        z = np.load(f"{clip_dir}/{c}.npz", allow_pickle=True); tr = np.load(f"{clip_dir}/{c}_map_tracks.npz")
        cam = np.load(f"{clip_dir}/{c}_map_camera.npz"); sol = np.load(f"{clip_dir}/{c}_map_nobuoy_final.npz")
        sc[c] = bool(sol["self_consistent"]); cam_pos = cam["pos"] + sol["shift"]
        rows = np.nonzero(r["clip"] == c)[0]
        box[rows] = z["box"][r["det"][rows]]; wh[rows] = (2 * float(cam["cx"]), 2 * float(cam["cy"])); frame_ok[rows] = sc[c]
        for b in np.unique(r["boat"][rows]):
            m = tr["boat"] == b; k = tr["sample"][m]; p_w = sol["world"][m]
            if len(k) < 3:
                continue
            v = np.gradient(p_w, cam["tsec"][k], axis=0) * 6; sp = np.hypot(*v.T)
            los = p_w - cam_pos[k]; los = los / np.maximum(np.hypot(*los.T), 1e-6)[:, None]
            yy = np.stack([v[:, 0] * los[:, 1] - v[:, 1] * los[:, 0], (v * los).sum(1)], 1) / np.maximum(sp, 1e-6)[:, None]
            at = {int(s_): q for q, s_ in enumerate(k)}
            for i in rows[r["boat"][rows] == b]:
                q = at.get(int(r["sample"][i]))
                if q is None:
                    continue
                head[i], speed[i] = yy[q], sp[q]
                ok = bool(tr["good"][m][q]) and sc[c]
                speed_ok[i] = ok; head_ok[i] = ok and sp[q] > 0.5 and c not in BAD_HEADING
    tid, gid = {}, {}
    track = np.array([tid.setdefault((k[0], k[2]), len(tid)) for k in keys]); group = np.array([gid.setdefault((k[0], k[1]), len(gid)) for k in keys])
    np.savez(f"{sd}/crops224_labels.npz", box=box, frame_wh=wh, frame_ok=frame_ok, head=head, speed=speed, head_ok=head_ok, speed_ok=speed_ok, track=track, group=group)
    # split: per video, the contiguous block (~20% of its clips) whose self-consistent count is closest to 20% of the video's
    by_vid = collections.defaultdict(list)
    for c in clips:
        v, t = c.rsplit("_", 1); by_vid[v].append((int(t), c))
    test, buf = [], []
    for v, lst in sorted(by_vid.items()):
        lst = [c for _, c in sorted(lst)]; L = max(1, round(0.2 * len(lst)))
        if len(lst) < 5:
            continue                                   # too short to split without leaking: training only
        want = 0.2 * sum(sc[c] for c in lst)
        best = min(range(1, len(lst) - L), key=lambda s: (abs(sum(sc[c] for c in lst[s:s + L]) - want), -sum(sc[c] for c in lst[s:s + L])))
        test += lst[best:best + L]; buf += [lst[best - 1], lst[best + L]] if best + L < len(lst) else [lst[best - 1]]
    clip_of = np.array([clips[k[0]] for k in keys])
    te = np.isin(clip_of, test); bu = np.isin(clip_of, buf)
    np.savez(f"{sd}/split_v2.npz", train=np.nonzero(~te & ~bu)[0], test=np.nonzero(te)[0], buffer=np.nonzero(bu)[0], test_clips=np.array(test), buffer_clips=np.array(buf))
    print(f"RESULT labels: frame trusted on {frame_ok.mean():.0%} of crops, heading on {head_ok.mean():.0%}, speed on {speed_ok.mean():.0%} (median {np.median(speed[speed_ok]):.1f} m/s); {len(tid)} tracks, {len(gid)} frames, median {np.median(np.bincount(group)):.0f} boats per frame")
    print(f"RESULT split v2: test {len(test)} clips ({sum(sc[c] for c in test)} self-consistent), {te.sum()} crops; buffer {len(buf)} clips, {bu.sum()} crops; train {(~te & ~bu).sum()} crops ({sum(sc[c] for c in clips if c not in test and c not in buf)} self-consistent clips)")
    print(f"RESULT test clips: {' '.join(test)}")
    print(f"RESULT test crops with trusted heading {head_ok[te].sum()}, trusted frame {frame_ok[te].sum()}")


if __name__ == "__main__":
    main()
