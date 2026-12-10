"""Side-by-side solve video for a buoy clip: footage | map from v8 x1 (tilt fixed) | v8 x1 + tilt correction + speed prior.
python v8_video_tilt.py OUT_DIR CLIP [CLIP ...]        (buoy clips from buoy_check.BUOYS; data from harvest_run/clips)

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
from heading_resolve import STIFF, WH
from nobuoy_final import final
from speed_test import v8_speed, with_speed
import tilt_solve
from buoy_check import BUOYS
from kp_heading_joint import build
from reg_proto8 import Data6
from v8_overlay import CK, HR, crop_index, solved
from v8_solve_fig import v8_boats

WSP = 10.0
ZOOM_MIN, ZOOM_PAD, ZOOM_SMOOTH_S = 0.25, 0.15, 2.5      # min crop width (share of frame), padding around boats, smoothing


def last_seen(k: np.ndarray, p: np.ndarray, at: float) -> int | None:
    """Index of the boat's last finite sample at or before `at` (None if not yet seen)."""
    i = np.searchsorted(k, at, side="right") - 1
    while i >= 0 and not np.isfinite(p[i]).all():
        i -= 1
    return i if i >= 0 else None


def zoom_windows(boxes: list, ns: int, iw: int, ih: int, step: int) -> np.ndarray:
    """Per-sample crop window (x0, y0, w) at 16:9 that follows the tracked boats, smoothed over time."""
    win = np.full((ns, 3), np.nan)
    for q in range(ns):
        bb = [interp(k, bx, float(q)) for k, bx in boxes]; bb = np.array([b for b in bb if b is not None and np.isfinite(b).all()])
        if len(bb):
            x0, y0, x1, y1 = bb[:, 0].min(), bb[:, 1].min(), bb[:, 2].max(), bb[:, 3].max()
            w = max((x1 - x0) * (1 + 2 * ZOOM_PAD), (y1 - y0) * (1 + 2 * ZOOM_PAD) * 16 / 9, ZOOM_MIN * iw)
            win[q] = 0.5 * (x0 + x1), 0.5 * (y0 + y1), min(w, iw)
    ok = np.isfinite(win[:, 0])
    if not ok.any():
        win[:] = iw / 2, ih / 2, iw
    elif not ok.all():
        idx = np.nonzero(ok)[0]
        for c in range(3):
            win[:, c] = np.interp(np.arange(ns), idx, win[idx, c])
    r = max(1, int(ZOOM_SMOOTH_S * 29.97 / step / 2)); pad = np.pad(win, ((r, r), (0, 0)), mode="edge")
    win = np.stack([pad[i:i + 2 * r + 1].mean(0) for i in range(ns)])
    w = win[:, 2]; h = w * 9 / 16
    x0 = np.clip(win[:, 0] - w / 2, 0, iw - w); y0 = np.clip(win[:, 1] - h / 2, 0, ih - h)
    return np.stack([x0, y0, w], 1)
MAST_M, SUB, FW, FH, MS, TRAIL_S = 6.0, 2, 960, 540, 540, 4.0


def solved_tilt(c: str, bs: list[dict], data: dict, clip_dir: str, kf: np.ndarray) -> dict:
    """As v8_overlay.solved, but with the tilt-corrected solve and the speed prior."""
    _, _, cam = data[c]; z, tr = np.load(f"{clip_dir}/{c}.npz"), np.load(f"{clip_dir}/{c}_map_tracks.npz")
    sol = tilt_solve.solve(bs, cam["pos"], cam["cam_h"], WH, STIFF, True, 1.0, WSP); world = np.full((len(tr["boat"]), 2), np.nan)
    for b, bid in zip(bs, np.unique(tr["boat"])):
        m = tr["boat"] == bid; det = tr["det"][m]
        conf = np.stack([1 - (z["agree"][det] > 0.5).mean(1), (~tr["good"][m]).astype(float), z["pres"][det]], 1)
        world[m] = final(b["t"], tilt_solve.place(b["raw"], b["k"], cam["pos"], sol), cam["pos"][b["k"]], np.exp(-conf @ kf), b["hd"])
    dis = tilt_solve.halves(bs, cam, WH, STIFF, True, 1.0, WSP)
    return dict(sol, world=world, dis=dis, ok=dis[0] < 15 and dis[1] < 0.5, placer=tilt_solve.place)


def main() -> None:
    out_dir, clips = sys.argv[1], sys.argv[2:]
    clip_dir = f"{HR}/clips"
    d = Data6(f"{HR}/regset"); r = np.load(f"{HR}/regset/crops224_reg.npz")
    kf = np.array(json.load(open(f"{HR}/kp128/boat_kalman_both.json"))["conf"][3:])
    t = np.load(f"{clip_dir}/buoys/tracks.npz", allow_pickle=True)
    data, _ = build(clip_dir, f"{HR}/sail_crops"); by, head, conf = crop_index(d, r, clip_dir, clips, True)
    mu, sd = v8_speed(d, np.nonzero(np.isin(r["clip"], clips))[0])
    for c in clips:
        z, tr, cam = np.load(f"{clip_dir}/{c}.npz", allow_pickle=True), np.load(f"{clip_dir}/{c}_map_tracks.npz"), np.load(f"{clip_dir}/{c}_map_camera.npz")
        v8b = v8_boats(c, data, clip_dir, r, by, head, conf)
        sols = [("v8 heading, tilt fixed", dict(solved(c, v8b, data, clip_dir, kf), placer=place)),
                ("v8 heading + tilt correction + speed prior", solved_tilt(c, with_speed(c, v8b, clip_dir, by, mu, sd), data, clip_dir, kf))]
        bu = [(t["world"][j].astype(float), t["k"][j].astype(int)) for j in range(len(t["clip"])) if t["clip"][j] == c and (c, int(t["id"][j])) in BUOYS]
        tracks, buoys = [], []
        for _, s in sols:
            tracks.append([(tr["sample"][tr["boat"] == b].astype(float), s["world"][tr["boat"] == b] * MAST_M) for b in np.unique(tr["boat"])])
            buoys.append([(k.astype(float), s["placer"](w, k, cam["pos"], s) * MAST_M) for w, k in bu])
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
        out = f"{out_dir}/vid_v8_tilt_speed_{c}.mp4"; tmp = out[:-4] + "_raw.mp4"
        wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 29.97 / SUB, (FW + 2 * MS + 16, max(FH, MS)))
        boxes = [(tr["sample"][tr["boat"] == b].astype(float), z["box"][tr["det"][tr["boat"] == b]]) for b in np.unique(tr["boat"])]
        iw, ih = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); wins = zoom_windows(boxes, ns, iw, ih, step)
        for f in range((ns - 1) * step + 1):
            ok, img = cap.read()
            if not ok:
                break
            if f % SUB:
                continue
            at = f / step; wq = interp(np.arange(ns, dtype=float), wins, min(at, ns - 1.0)); zx, zy, zw = wq; sfac = FW / zw
            img = cv2.resize(img[int(zy):int(zy + zw * 9 / 16), int(zx):int(zx + zw)], (FW, FH), interpolation=cv2.INTER_LINEAR)
            for i, (k, bx) in enumerate(boxes):
                b_ = interp(k, bx, at)
                if b_ is not None and np.isfinite(b_).all():
                    x0, y0, x1, y1 = (int(round((v - o) * sfac)) for v, o in zip(b_, (zx, zy, zx, zy))); col = COL[i % len(COL)]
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
                    else:                               # lost or out of view: remember it at its last known spot
                        j = last_seen(k, p, at)
                        if j is not None:
                            faded = tuple(int(255 - 0.45 * (255 - v)) for v in col); m2 = (k <= k[j]) & (k >= k[j] - TRAIL_S * 29.97 / step) & np.isfinite(p).all(1)
                            if m2.sum() > 1:
                                cv2.polylines(mp, [px(p[m2]).round().astype(np.int32).reshape(-1, 1, 2)], False, faded, 2, cv2.LINE_AA)
                            qq = tuple(px(p[j])[0].astype(int)); cv2.circle(mp, qq, 6, col, 2, cv2.LINE_AA)
                            cv2.putText(mp, f"{i + 1} ({(at - k[j]) * step / 29.97:.0f} s ago)", (qq[0] + 8, qq[1] - 7), FONT, 0.38, INK2, 1, cv2.LINE_AA)
                cv2.putText(mp, "red ring = buoy (should not move); hollow = boat last seen; grid 30 m", (pad, MS - 6), FONT, 0.38, INK2, 1, cv2.LINE_AA)
                maps.append(mp)
            sep = np.full((MS, 8, 3), 255, np.uint8)
            wr.write(np.hstack([img, sep, maps[0], sep, maps[1]]))
        wr.release(); cap.release()
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart", out], check=True)
        os.remove(tmp); print(f"RESULT wrote {out} {os.path.getsize(out) / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
