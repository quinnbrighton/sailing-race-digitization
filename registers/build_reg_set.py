"""Training set for the register backbone, cut from the solved clips so every crop has truth for its registers.
python build_reg_set.py CLIP_DIR OUT_DIR [STRIDE]
Writes OUT/crops224.npy (N,224,224,3 BGR, the corpus crop convention), crops224_keys.pkl [(window=clip index, frame=sample, object=boat)],
heldout.npy (crop indices of every fifth clip), crops224_reg.npz: cam_h (masts), focal (px at 1280 wide), pos (x, waterline y in half-frames from the centre,
log box height / 100 px), clip, sample, boat, det, self_consistent."""
from __future__ import annotations

import glob
import os
import pickle
import sys

import cv2
import numpy as np

R = 224
BAD = {"otr2026_18740"}  # shore camera


def crop_of(img: np.ndarray, b: np.ndarray) -> np.ndarray:  # same geometry as big_harvest.crop_of
    from big_harvest import crop_of as c
    return c(img, b)


def main() -> None:
    clip_dir, out = sys.argv[1:3]
    stride = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    os.makedirs(out, exist_ok=True)
    clips = sorted(os.path.basename(p)[:-len("_map_nobuoy_final.npz")] for p in glob.glob(f"{clip_dir}/*_map_nobuoy_final.npz"))
    clips = [c for c in clips if c not in BAD]
    plan = []
    for ci, c in enumerate(clips):
        tr = np.load(f"{clip_dir}/{c}_map_tracks.npz")
        m = tr["sample"] % stride == 0
        plan.append((ci, c, np.where(m)[0]))
    total = sum(len(p[2]) for p in plan)
    print(f"RESULT {len(clips)} clips, {total} crops at one every {stride * 0.2:.1f} s", flush=True)
    x = np.lib.format.open_memmap(f"{out}/crops224.npy", mode="w+", dtype=np.uint8, shape=(total, R, R, 3))
    keys, reg = [], {k: [] for k in ("cam_h", "focal", "pos", "clip", "sample", "boat", "det", "self_consistent")}
    n = 0
    for ci, c, rows in plan:
        z, tr, cam, sol = (np.load(f"{clip_dir}/{c}{s}.npz", allow_pickle=True) for s in ("", "_map_tracks", "_map_camera", "_map_nobuoy_final"))
        cap = cv2.VideoCapture(os.path.normpath(os.path.join(clip_dir, "..", str(z["video"]))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(z["s0"]))
        step, want = int(z["step"]), set(tr["sample"][rows].tolist())
        by_sample: dict[int, list[int]] = {}
        for r in rows:
            by_sample.setdefault(int(tr["sample"][r]), []).append(int(r))
        cx, cy = float(cam["cx"]), float(cam["cy"])
        for s in range(int(max(want)) + 1):
            if s in want:
                ok, img = cap.read()
                if not ok:
                    break
                for r in by_sample[s]:
                    d = int(tr["det"][r]); b = z["box"][d]
                    x[n] = crop_of(img, b); n += 1
                    keys.append((ci, s, int(tr["boat"][r])))
                    reg["cam_h"].append(float(cam["cam_h"][s])); reg["focal"].append(float(cam["f"]))
                    reg["pos"].append(((0.5 * (b[0] + b[2]) - cx) / cx, (b[3] - cy) / cy, np.log((b[3] - b[1]) / 100)))
                    reg["clip"].append(c); reg["sample"].append(s); reg["boat"].append(int(tr["boat"][r])); reg["det"].append(d); reg["self_consistent"].append(bool(sol["self_consistent"]))
            else:
                cap.grab()
            for _ in range(step - 1):
                cap.grab()
        cap.release()
        print(f"RESULT {c}: {n} crops so far", flush=True)
    x.flush()
    assert n == total, (n, total)
    pickle.dump(keys, open(f"{out}/crops224_keys.pkl", "wb"))
    held = np.array([i for i, k in enumerate(keys) if clips[k[0]] in set(clips[2::5])])
    np.save(f"{out}/heldout.npy", held)
    np.savez(f"{out}/crops224_reg.npz", **{k: np.array(v) for k, v in reg.items()}, clips=np.array(clips))
    print(f"RESULT wrote {out}: {n} crops, {len(held)} held out ({len(set(clips[2::5]))} clips), {len({(k[0], k[2]) for k in keys})} boat tracks", flush=True)


if __name__ == "__main__":
    main()
