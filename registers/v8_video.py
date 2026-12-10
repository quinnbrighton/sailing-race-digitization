"""Side-by-side solve video for a buoy clip: footage | top-down map from the current heading guesses | map from v8 x1.
python v8_video.py OUT_DIR CLIP [CLIP ...]        (buoy clips from buoy_check.BUOYS; data from harvest_run/clips)

Both maps share one extent and a 30 m grid. Boats: live dot + 4 s trail; buoys: red ring + full trail, which should
stay on one point if the camera solve is right.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import cv2
import numpy as np

from boat_track_video_nobuoy import COL, FONT, INK, INK2, GRID, interp
from buoy_anchor import place
from buoy_check import BUOYS
from kp_heading_joint import build
from reg_proto8 import Data6
from v8_overlay import CK, HR, crop_index, solved
from v8_solve_fig import v8_boats

MAST_M, SUB, FW, FH, MS, TRAIL_S = 6.0, 2, 960, 540, 540, 4.0


def main() -> None:
    out_dir, clips = sys.argv[1], sys.argv[2:]
    clip_dir = f"{HR}/clips"
    d = Data6(f"{HR}/regset"); r = np.load(f"{HR}/regset/crops224_reg.npz")
    kf = np.array(json.load(open(f"{HR}/kp128/boat_kalman_both.json"))["conf"][3:])
    t = np.load(f"{clip_dir}/buoys/tracks.npz", allow_pickle=True)
    data, _ = build(clip_dir, f"{HR}/sail_crops"); by, head, conf = crop_index(d, r, clip_dir, clips, True)
    for c in clips:
        z, tr, cam = np.load(f"{clip_dir}/{c}.npz", allow_pickle=True), np.load(f"{clip_dir}/{c}_map_tracks.npz"), np.load(f"{clip_dir}/{c}_map_camera.npz")
        sols = [("current heading guesses", solved(c, data[c][0], data, clip_dir, kf)),
                ("v8 heading register (x1)", solved(c, v8_boats(c, data, clip_dir, r, by, head, conf), data, clip_dir, kf))]
        bu = [(t["world"][j].astype(float), t["k"][j].astype(int)) for j in range(len(t["clip"])) if t["clip"][j] == c and (c, int(t["id"][j])) in BUOYS]
        tracks, buoys = [], []
        for _, s in sols:
            tracks.append([(tr["sample"][tr["boat"] == b].astype(float), s["world"][tr["boat"] == b] * MAST_M) for b in np.unique(tr["boat"])])
            buoys.append([(k.astype(float), place(w, k, cam["pos"], s) * MAST_M) for w, k in bu])
        pts = np.concatenate([p for tl in tracks for _, p in tl] + [p for bl in buoys for _, p in bl]); pts = pts[np.isfinite(pts).all(1)]
        lo, hi = np.percentile(pts, 1, 0) - 10, np.percentile(pts, 99, 0) + 10; half, mid = 0.5 * max(hi - lo), 0.5 * (lo + hi)
        pad, top = 16, 56; sc = (MS - 2 * pad - top + pad) / (2 * half)
        px = lambda p: np.stack([pad + (np.atleast_2d(p)[:, 0] - (mid[0] - half)) * sc, MS - pad - (np.atleast_2d(p)[:, 1] - (mid[1] - half)) * sc], 1)
        bases = []
        for name, s in sols:
            base = np.full((MS, MS, 3), 255, np.uint8)
            for g in np.arange(np.ceil((mid[0] - half) / 30) * 30, mid[0] + half, 30):
                x = int(px(np.array([g, 0.0]))[0, 0]); cv2.line(base, (x, top), (x, MS - pad), GRID, 1)
            for g in np.arange(np.ceil((mid[1] - half) / 30) * 30, mid[1] + half, 30):
                y = int(px(np.array([0.0, g]))[0, 1])
                if y > top:
                    cv2.line(base, (pad, y), (MS - pad, y), GRID, 1)
            cv2.putText(base, name, (pad, 24), FONT, 0.6, INK, 1, cv2.LINE_AA)
            ok = s["ok"]
            cv2.putText(base, f"halves disagree {s['dis'][0]:.1f} deg, {s['dis'][1]:.2f} m/s", (pad, 46), FONT, 0.45, (60, 140, 30) if ok else (40, 40, 210), 1, cv2.LINE_AA)
            bases.append(base)
        video = os.path.normpath(os.path.join(clip_dir, "..", str(z["video"]))); s0, step, ns = int(z["s0"]), int(z["step"]), int(z["ns"])
        cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_FRAMES, s0)
        out = f"{out_dir}/vid_v8_solve_{c}.mp4"; tmp = out[:-4] + "_raw.mp4"
        wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 29.97 / SUB, (FW + 2 * MS + 16, max(FH, MS)))
        boxes = [(tr["sample"][tr["boat"] == b].astype(float), z["box"][tr["det"][tr["boat"] == b]]) for b in np.unique(tr["boat"])]
        for f in range((ns - 1) * step + 1):
            ok, img = cap.read()
            if not ok:
                break
            if f % SUB:
                continue
            at = f / step; sfac = FW / img.shape[1]; img = cv2.resize(img, (FW, FH), interpolation=cv2.INTER_AREA)
            for i, (k, bx) in enumerate(boxes):
                b_ = interp(k, bx, at)
                if b_ is not None and np.isfinite(b_).all():
                    x0, y0, x1, y1 = (int(round(v * sfac)) for v in b_); col = COL[i % len(COL)]
                    cv2.rectangle(img, (x0, y0), (x1, y1), col, 2, cv2.LINE_AA)
                    cv2.rectangle(img, (x0, y0 - 16), (x0 + 12 + 9 * len(str(i + 1)), y0), col, -1)
                    cv2.putText(img, str(i + 1), (x0 + 4, y0 - 3), FONT, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(img, f"{c}   {f / 29.97:4.1f} s", (10, 26), FONT, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            maps = []
            for base, tl, bl in zip(bases, tracks, buoys):
                mp = base.copy()
                for k, p in bl:
                    m = k <= at
                    if m.sum() > 1:
                        cv2.polylines(mp, [px(p[m]).round().astype(np.int32).reshape(-1, 1, 2)], False, (150, 150, 235), 2, cv2.LINE_AA)
                    q = interp(k, p, at)
                    if q is not None:
                        cv2.circle(mp, tuple(px(q)[0].astype(int)), 8, (30, 30, 220), 2, cv2.LINE_AA)
                for i, (k, p) in enumerate(tl):
                    col = COL[i % len(COL)]; m = (k <= at) & (k >= at - TRAIL_S * 29.97 / step)
                    if m.sum() > 1:
                        cv2.polylines(mp, [px(p[m]).round().astype(np.int32).reshape(-1, 1, 2)], False, col, 2, cv2.LINE_AA)
                    q = interp(k, p, at)
                    if q is not None and np.isfinite(q).all():
                        qq = tuple(px(q)[0].astype(int)); cv2.circle(mp, qq, 6, col, -1, cv2.LINE_AA); cv2.circle(mp, qq, 6, (255, 255, 255), 1, cv2.LINE_AA)
                        cv2.putText(mp, str(i + 1), (qq[0] + 8, qq[1] - 7), FONT, 0.42, INK, 1, cv2.LINE_AA)
                cv2.putText(mp, "red ring = buoy (should not move); grid 30 m", (pad, MS - 6), FONT, 0.38, INK2, 1, cv2.LINE_AA)
                maps.append(mp)
            sep = np.full((MS, 8, 3), 255, np.uint8)
            wr.write(np.hstack([img, sep, maps[0], sep, maps[1]]))
        wr.release(); cap.release()
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart", out], check=True)
        os.remove(tmp); print(f"RESULT wrote {out} {os.path.getsize(out) / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
