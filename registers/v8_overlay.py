"""Solve overlays, current heading guesses vs the v8 heading register (confidence x1), drawn back onto the footage.
python v8_overlay.py OUT.jpg

Buoy clips (in v8's training set) come from harvest_run/clips with crops matched by box overlap, and also show each
buoy's solved position over the clip as a red trail (a perfect solve keeps it on one point). The held-out clips come
from clips_sens2. Tracks are smoothed with the production smoother (nobuoy_final.final), as in heading_resolve.py.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

from buoy_anchor import place, solve
from buoy_check import BUOYS
from heading_resolve import STIFF, WH, halves
from kp_heading_joint import build
from nobuoy_final import final
from nobuoy_overlay import HEX, H, W, bgr, to_frame
from reg_proto8 import Data6
from v8_buoys import iou
from v8_solve import v8_heads
from v8_solve_fig import v8_boats

HR = "../harvest_run"
CK = f"{HR}/kp128/reg_proto_v8_s06000.pt"
HELD = ["wtr2024d1_36950", "wtr2024d1_43520", "otr2026_7810", "otr2026_12010"]


def crop_index(d: Data6, r, clip_dir: str, clips: list[str], match: bool) -> tuple[dict, np.ndarray, np.ndarray]:
    sel = np.nonzero(np.isin(r["clip"], clips))[0]; head, conf = v8_heads(d, CK, sel)
    box = np.load(f"{HR}/regset/crops224_labels.npz")["box"]; by = {}
    for q, i in enumerate(sel):
        c, s = r["clip"][i], int(r["sample"][i])
        if not match:
            by[(c, s, int(r["boat"][i]))] = q; continue
        z, tr = np.load(f"{clip_dir}/{c}.npz"), np.load(f"{clip_dir}/{c}_map_tracks.npz")
        rows = np.nonzero(tr["sample"] == s)[0]
        if len(rows):
            ov = iou(box[i], z["box"][tr["det"][rows]])
            if ov.max() > 0.5:
                by[(c, s, int(tr["boat"][rows[ov.argmax()]]))] = q
    return by, head, conf


def solved(c: str, bs: list[dict], data: dict, clip_dir: str, kf: np.ndarray) -> dict:
    _, _, cam = data[c]; z, tr = np.load(f"{clip_dir}/{c}.npz"), np.load(f"{clip_dir}/{c}_map_tracks.npz")
    sol = solve(bs, [], cam["pos"], WH, STIFF, True); world = np.full((len(tr["boat"]), 2), np.nan)
    for b, bid in zip(bs, np.unique(tr["boat"])):
        m = tr["boat"] == bid; det = tr["det"][m]
        conf = np.stack([1 - (z["agree"][det] > 0.5).mean(1), (~tr["good"][m]).astype(float), z["pres"][det]], 1)
        world[m] = final(b["t"], place(b["raw"], b["k"], cam["pos"], sol), cam["pos"][b["k"]], np.exp(-conf @ kf), b["hd"])
    dis = halves(bs, cam)
    return dict(shift=sol["shift"], pan=sol["pan"], boat=tr["boat"], sample=tr["sample"], world=world, dis=dis, ok=dis[0] < 15 and dis[1] < 0.5)


def tile(clip_dir: str, c: str, sol: dict, label: str, buoys: list[dict] | None) -> np.ndarray:
    z, tr, cam = np.load(f"{clip_dir}/{c}.npz", allow_pickle=True), np.load(f"{clip_dir}/{c}_map_tracks.npz"), np.load(f"{clip_dir}/{c}_map_camera.npz")
    samples, counts = np.unique(tr["sample"], return_counts=True); best = samples[counts >= counts.max()]; k = int(best[len(best) // 2])
    cap = cv2.VideoCapture(os.path.normpath(os.path.join(clip_dir, "..", str(z["video"]))))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(z["frame"][tr["det"][tr["sample"] == k][0]])); _, img = cap.read()
    s = W / img.shape[1]; img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    for b in np.unique(tr["boat"]):
        m = sol["boat"] == b; col = bgr(HEX[(int(b) - 1) % len(HEX)])
        px = to_frame(sol["world"][m], k, cam, sol) * s; ok = np.isfinite(px).all(1) & (np.abs(px) < 4000).all(1)
        seg = px[ok].round().astype(np.int32)
        if len(seg) > 1:
            cv2.polylines(img, [seg.reshape(-1, 1, 2)], False, (255, 255, 255), 4, cv2.LINE_AA)
            cv2.polylines(img, [seg.reshape(-1, 1, 2)], False, col, 2, cv2.LINE_AA)
        now = np.where(sol["sample"][m] == k)[0]
        if len(now) and ok[now[0]]:
            d = tr["det"][(tr["boat"] == b) & (tr["sample"] == k)][0]; x0, y0, x1, y1 = z["box"][d] * s
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), col, 1, cv2.LINE_AA)
            cv2.circle(img, tuple(px[now[0]].round().astype(int)), 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, tuple(px[now[0]].round().astype(int)), 4, col, -1, cv2.LINE_AA)
    for bu in buoys or []:
        p = place(bu["w"], bu["k"], cam["pos"], sol); px = to_frame(p, k, cam, sol) * s
        ok = np.isfinite(px).all(1) & (np.abs(px) < 4000).all(1); seg = px[ok].round().astype(np.int32)
        if len(seg) > 1:
            cv2.polylines(img, [seg.reshape(-1, 1, 2)], False, (255, 255, 255), 5, cv2.LINE_AA)
            cv2.polylines(img, [seg.reshape(-1, 1, 2)], False, (30, 30, 220), 3, cv2.LINE_AA)
    good = sol["ok"]; green, red = (60, 140, 30), (40, 40, 210)
    cv2.rectangle(img, (0, 0), (W, 30), (255, 255, 255), -1)
    cv2.putText(img, f"{c}   {label}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(img, f"halves {sol['dis'][0]:.1f} deg {sol['dis'][1]:.2f} m/s", (W - 300, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, green if good else red, 2, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), green if good else red, 4)
    return img


def main() -> None:
    out = sys.argv[1]
    d = Data6(f"{HR}/regset"); r = np.load(f"{HR}/regset/crops224_reg.npz")
    kf = np.array(json.load(open(f"{HR}/kp128/boat_kalman_both.json"))["conf"][3:])
    t = np.load(f"{HR}/clips/buoys/tracks.npz", allow_pickle=True); buoys: dict[str, list[dict]] = {}
    for c, i in BUOYS:
        j = [q for q in range(len(t["clip"])) if t["clip"][q] == c and t["id"][q] == i][0]
        buoys.setdefault(c, []).append({"w": t["world"][j].astype(float), "k": t["k"][j].astype(int)})
    rows = []
    for clip_dir, root, clips, match in ((f"{HR}/clips", f"{HR}/sail_crops", sorted(buoys), True), (f"{HR}/clips_sens2", f"{HR}/sail_crops_sens2", HELD, False)):
        data, _ = build(clip_dir, root); by, head, conf = crop_index(d, r, clip_dir, clips, match)
        for c in clips:
            tag = "buoy clip, trained on" if match else "held out"
            cur = solved(c, data[c][0], data, clip_dir, kf); v8 = solved(c, v8_boats(c, data, clip_dir, r, by, head, conf), data, clip_dir, kf)
            rows.append(np.concatenate([tile(clip_dir, c, cur, f"current ({tag})", buoys.get(c)), np.full((H, 8, 3), 255, np.uint8),
                                        tile(clip_dir, c, v8, f"v8 x1 ({tag})", buoys.get(c))], 1))
            print(f"RESULT {c}: current halves {cur['dis'][0]:.1f} deg / v8 {v8['dis'][0]:.1f} deg", flush=True)
    sheet = np.concatenate([np.concatenate([rw, np.full((8, rw.shape[1], 3), 255, np.uint8)], 0) for rw in rows], 0)
    cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]); print(f"RESULT wrote {out}")


if __name__ == "__main__":
    main()
