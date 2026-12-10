"""Side-by-side video for a clip solved WITHOUT buoys: footage with each boat boxed, and the no-buoy top-down tracks as they unfold.
python boat_track_video_nobuoy.py CLIP_DIR CLIP OUT.mp4"""
from __future__ import annotations

import os
import subprocess
import sys

import cv2
import numpy as np

MAST_M = 6.0
SUB = 2  # video frames per output frame (source 29.97 fps -> 15 fps)
SIDE = 720
HEX = ["#257de0", "#f47230", "#2a9d5c", "#8b5cd6", "#d6409f", "#11a3b8", "#b8860b", "#d93a3a", "#555555", "#7a9a01"]
COL = [tuple(int(h[i:i + 2], 16) for i in (5, 3, 1)) for h in HEX]  # BGR
INK, INK2, GRID = (25, 25, 25), (110, 110, 110), (233, 233, 233)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def interp(k: np.ndarray, vals: np.ndarray, at: float) -> np.ndarray | None:
    """Value at fractional sample `at`; None outside the track or inside a gap longer than 1 s."""
    i = np.searchsorted(k, at, side="right") - 1
    if i < 0 or at > k[-1]:
        return None
    if i == len(k) - 1:
        return vals[i]
    if k[i + 1] - k[i] > 5:
        return vals[i] if at - k[i] < 0.5 else None
    a = (at - k[i]) / (k[i + 1] - k[i])
    return (1 - a) * vals[i] + a * vals[i + 1]


def main() -> None:
    clip_dir, clip, out = sys.argv[1:4]
    z = np.load(f"{clip_dir}/{clip}.npz", allow_pickle=True)
    tr, op, cam = (np.load(f"{clip_dir}/{clip}{s}.npz") for s in ("_map_tracks", "_map_nobuoy_final", "_map_camera"))
    video = os.path.normpath(os.path.join(clip_dir, "..", str(z["video"])))
    s0, step, ns = int(z["s0"]), int(z["step"]), int(z["ns"])
    boats = []
    if len(sys.argv) > 4:  # stitched tracks: positions at every sample, boxes only where the boat was detected
        st = np.load(f"{clip_dir}/{clip}{sys.argv[4]}.npz")
        for b in np.unique(st["boat"]):
            m = st["boat"] == b
            k, p = st["sample"][m], st["world"][m]
            bx = st["box"][m]
            kps, agr = np.full((len(k), z["kp"].shape[1], 2), np.nan), np.zeros((len(k), z["kp"].shape[1]), bool)
            for j in np.where(np.isfinite(bx).all(1))[0]:  # the detection this box came from, if it is a real one (not followed or bridged)
                hit = np.where(np.abs(z["box"] - bx[j]).max(1) < 1e-3)[0]
                if len(hit):
                    kps[j], agr[j] = z["kp"][hit[0]], z["agree"][hit[0]] > 0.5
            boats.append({"k": k.astype(float), "p": p, "v": np.gradient(p, cam["tsec"][k], axis=0), "box": bx, "kp": st["from_keypoints"][m], "kpts": kps, "agr": agr})
    else:
        for b in np.unique(tr["boat"]):
            m = tr["boat"] == b
            k, p = tr["sample"][m], op["world"][m]
            v = np.gradient(p, cam["tsec"][k], axis=0)
            boats.append({"k": k.astype(float), "p": p, "v": v, "box": z["box"][tr["det"][m]]})
    pts = np.concatenate([b["p"] for b in boats])
    lo, hi = pts.min(0) - 1.5, pts.max(0) + 1.5
    half, mid = 0.5 * max(hi - lo), 0.5 * (lo + hi)
    pad, top = 28, 64
    sc = (SIDE - 2 * pad - top + pad) / (2 * half)

    def px(p: np.ndarray) -> np.ndarray:
        q = np.atleast_2d(p)
        return np.stack([pad + (q[:, 0] - (mid[0] - half)) * sc, SIDE - pad - (q[:, 1] - (mid[1] - half)) * sc], 1)

    base = np.full((SIDE, SIDE, 3), 255, np.uint8)
    for g in np.arange(np.ceil((mid[0] - half) / 5) * 5, mid[0] + half, 5):
        x = int(px(np.array([g, 0.0]))[0, 0]); cv2.line(base, (x, top), (x, SIDE - pad), GRID, 1)
    for g in np.arange(np.ceil((mid[1] - half) / 5) * 5, mid[1] + half, 5):
        y = int(px(np.array([0.0, g]))[0, 1]); cv2.line(base, (pad, y), (SIDE - pad, y), GRID, 1)
    cv2.rectangle(base, (pad, top), (SIDE - pad, SIDE - pad), (208, 208, 208), 1)
    v_, f0 = clip.split("_")
    sec0 = int(f0) / 29.97
    cv2.putText(base, f"Top-down tracks: {v_} from {int(sec0 // 60)}:{int(sec0 % 60):02d}", (pad, 26), FONT, 0.62, INK, 1, cv2.LINE_AA)
    cv2.putText(base, "grid 30 m; no buoy data; dotted track = from the box, not keypoints", (pad, 50), FONT, 0.44, INK2, 1, cv2.LINE_AA)

    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, s0)
    tmp = out[:-4] + "_raw.mp4"
    wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 29.97 / SUB, (1280 + SIDE, SIDE))
    trail = base.copy()
    last: list[np.ndarray | None] = [None] * len(boats)
    dot: list[np.ndarray | None] = [None] * len(boats)
    for f in range((ns - 1) * step + 1):
        ok, img = cap.read()
        if not ok:
            break
        if f % SUB:
            continue
        at = f / step
        mp = None
        marks = []
        for i, b in enumerate(boats):
            c = COL[i % len(COL)]
            p = interp(b["k"], b["p"], at)
            if p is None:
                last[i] = None
                continue
            q = px(p)[0]
            solid = "kp" not in b or bool(b["kp"][min(int(round(at - b["k"][0])), len(b["kp"]) - 1)])
            if last[i] is not None and solid:
                cv2.line(trail, tuple(last[i].astype(int)), tuple(q.astype(int)), c, 2, cv2.LINE_AA)
            elif not solid and (dot[i] is None or np.hypot(*(q - dot[i])) >= 9):  # dotted where the position comes from the box or is bridged, not from keypoints
                cv2.circle(trail, tuple(q.astype(int)), 2, c, -1, cv2.LINE_AA)
                dot[i] = q
            last[i] = q
            marks.append((i, q, interp(b["k"], b["v"], at), interp(b["k"], b["box"], at)))
        mp = cv2.addWeighted(trail, 0.55, base, 0.45, 0)  # trails drawn lighter than the live markers
        for i, q, v, box in marks:
            c = COL[i % len(COL)]
            sp = float(np.hypot(*v)) * MAST_M
            if sp > 0.3:
                d = np.array([v[0], -v[1]]) / np.hypot(*v)
                cv2.arrowedLine(mp, tuple(q.astype(int)), tuple((q + d * (10 + 5 * min(sp, 6.0))).astype(int)), c, 2, cv2.LINE_AA, tipLength=0.35)
            cv2.circle(mp, tuple(q.astype(int)), 7, c, -1, cv2.LINE_AA); cv2.circle(mp, tuple(q.astype(int)), 7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(mp, str(i + 1), (int(q[0]) + 10, int(q[1]) - 9), FONT, 0.5, INK, 1, cv2.LINE_AA)
            if box is None or not np.isfinite(box).all():
                cv2.circle(mp, tuple(q.astype(int)), 3, (255, 255, 255), -1, cv2.LINE_AA)  # hollow marker: position bridged, boat not detected
                continue
            x0, y0, x1, y1 = (int(round(a)) for a in box)
            b = boats[i]
            kq = interp(b["k"], b["kpts"], at) if "kpts" in b else None
            if kq is not None and np.isfinite(kq).all():  # keypoints on the sail; hollow where the model is unsure
                ag = b["agr"][int(np.clip(round(at - b["k"][0]), 0, len(b["agr"]) - 1))]
                for (qx, qy), a_ in zip(kq, ag):
                    cv2.circle(img, (int(round(qx)), int(round(qy))), 3, (255, 255, 255), -1, cv2.LINE_AA)
                    if a_:
                        cv2.circle(img, (int(round(qx)), int(round(qy))), 2, c, -1, cv2.LINE_AA)
            else:  # no keypoints at this moment (boat followed visually): thin box so it is still marked
                cv2.rectangle(img, (x0, y0), (x1, y1), c, 1, cv2.LINE_AA)
            cv2.rectangle(img, (x0, y0 - 18), (x0 + 12 + 10 * len(str(i + 1)), y0), c, -1)
            cv2.putText(img, str(i + 1), (x0 + 5, y0 - 4), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        t = f / 29.97
        cv2.putText(mp, f"{t:4.1f} s", (SIDE - pad - 70, 26), FONT, 0.62, INK, 1, cv2.LINE_AA)
        wr.write(np.hstack([img, mp]))
    wr.release(); cap.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", out], check=True)
    os.remove(tmp)
    print("wrote", out, f"{os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
