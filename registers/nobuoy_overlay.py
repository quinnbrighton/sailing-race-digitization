"""Overlay sheets: every clip's no-buoy tracks drawn back onto one frame of its footage, pass or fail. CPU only, read-only on data.
python nobuoy_overlay.py CLIP_DIR LIST.txt OUT_PREFIX"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

from kp_topdown import to_pixel, world_to_cam

HEX = ["#257de0", "#f47230", "#2a9d5c", "#8b5cd6", "#d6409f", "#b8860b", "#17a2b8", "#e03131"]
W, H, COLS, PER = 960, 540, 4, 16


def bgr(h: str) -> tuple[int, int, int]:
    return int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16)


def to_frame(p: np.ndarray, k: int, cam: np.lib.npyio.NpzFile, sol: np.lib.npyio.NpzFile) -> np.ndarray:
    """Corrected world points -> pixels in sample k's frame (undo that sample's shift and pan, then project onto the water)."""
    a, c = float(sol["pan"][k]), cam["pos"][k]
    d = p - sol["shift"][k] - c
    arm = np.stack([d[:, 0] + a * d[:, 1], d[:, 1] - a * d[:, 0]], 1) / (1 + a * a)  # inverse of arm + a * perp(arm)
    gx, gz = world_to_cam(arm[:, 0] + c[0], arm[:, 1] + c[1], float(cam["psi"][k]), c)
    gz = np.where(gz > 0.5, gz, np.nan)
    return np.stack(to_pixel(gx, gz, 0.0, float(cam["f"]), float(cam["y0"][k]), float(cam["cam_h"][k]), float(cam["cx"]), float(cam["cy"])), 1)


def tile(clip_dir: str, name: str) -> tuple[np.ndarray, float]:
    z, tr = np.load(f"{clip_dir}/{name}.npz", allow_pickle=True), np.load(f"{clip_dir}/{name}_map_tracks.npz")
    cam, sol = np.load(f"{clip_dir}/{name}_map_camera.npz"), np.load(f"{clip_dir}/{name}_map_nobuoy_final.npz")
    samples, counts = np.unique(tr["sample"], return_counts=True)
    best = samples[counts >= counts.max()]
    k = int(best[len(best) // 2])
    cap = cv2.VideoCapture(os.path.normpath(os.path.join(clip_dir, "..", str(z["video"]))))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(z["frame"][tr["det"][tr["sample"] == k][0]]))
    _, img = cap.read()
    s = W / img.shape[1]
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    errs = []
    for b in np.unique(tr["boat"]):
        m = sol["boat"] == b
        col = bgr(HEX[(int(b) - 1) % len(HEX)])
        px = to_frame(sol["world"][m], k, cam, sol) * s
        ok = np.isfinite(px).all(1) & (np.abs(px) < 4000).all(1)
        seg = px[ok].round().astype(np.int32)
        if len(seg) > 1:
            cv2.polylines(img, [seg.reshape(-1, 1, 2)], False, (255, 255, 255), 4, cv2.LINE_AA)
            cv2.polylines(img, [seg.reshape(-1, 1, 2)], False, col, 2, cv2.LINE_AA)
        now = np.where(sol["sample"][m] == k)[0]
        if len(now) and ok[now[0]]:
            d = tr["det"][(tr["boat"] == b) & (tr["sample"] == k)][0]
            x0, y0, x1, y1 = z["box"][d] * s
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), col, 1, cv2.LINE_AA)
            cv2.circle(img, tuple(px[now[0]].round().astype(int)), 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, tuple(px[now[0]].round().astype(int)), 4, col, -1, cv2.LINE_AA)
            errs.append(np.hypot(px[now[0], 0] - 0.5 * (x0 + x1), px[now[0], 1] - y1) / max(y1 - y0, 1))
    good = bool(sol["self_consistent"])
    cv2.rectangle(img, (0, 0), (W, 30), (255, 255, 255), -1)
    cv2.putText(img, f"{name}   {len(np.unique(tr['boat']))} boats", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(img, "SELF-CONSISTENT" if good else "FAILED CHECK", (W - 250, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 140, 30) if good else (40, 40, 210), 2, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), (60, 140, 30) if good else (40, 40, 210), 4)
    return img, float(np.median(errs)) if errs else np.nan


if __name__ == "__main__":
    clip_dir, lst, out = sys.argv[1:4]
    names = [f"{a[0]}_{a[1]}" for a in (ln.split() for ln in open(lst)) if a]
    names = [n for n in names if os.path.exists(f"{clip_dir}/{n}_map_nobuoy_final.npz")]
    tiles = []
    for n in names:
        t, e = tile(clip_dir, n)
        tiles.append(t)
        print(f"RESULT {n}: track dot sits {e:.2f} box heights from the box foot")
    for i in range(0, len(tiles), PER):
        part = tiles[i:i + PER]
        rows = -(-len(part) // COLS)
        sheet = np.full((rows * (H + 8), COLS * (W + 8), 3), 255, np.uint8)
        for j, t in enumerate(part):
            y, x = (j // COLS) * (H + 8), (j % COLS) * (W + 8)
            sheet[y:y + H, x:x + W] = t
        cv2.imwrite(f"{out}_{i // PER + 1}.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
