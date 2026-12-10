"""Score heading sources on the three clips with buoys checked by eye (buoys must stay still).
python v8_buoys.py CLIP_DIR CROP_ROOT BUOY_DIR REG_SET CKPT

These clips are in v8's TRAINING set (v8 did not memorise: 14.5 deg in-sample vs 16.5 deg held out).
v8 crops come from clips_sens2; boat numbers differ in CLIP_DIR, so each crop is matched to a CLIP_DIR track by sample
and box overlap (IoU > 0.5). Variants: current read-out, no heading, v8 at confidence x1 / x0.1 / x0.01.
Scores: buoy drift start to end, apparent buoy speed, and the camera path's distance from the buoy-pinned solve.
"""
from __future__ import annotations

import sys

import numpy as np

from buoy_anchor import moved, place, solve
from buoy_check import BUOYS
from heading_resolve import STIFF, WH
from kp_heading_joint import build
from reg_proto8 import Data6
from v8_solve import v8_heads
from v8_solve_fig import v8_boats


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x0, y0 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1]); x1, y1 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter)


def main() -> None:
    clip_dir, root, bdir, sd, ck = sys.argv[1:6]
    clips = sorted({c for c, _ in BUOYS})
    d = Data6(sd); r = np.load(f"{sd}/crops224_reg.npz"); box = np.load(f"{sd}/crops224_labels.npz")["box"]
    data, _ = build(clip_dir, root)
    sel = np.nonzero(np.isin(r["clip"], clips))[0]; head, conf = v8_heads(d, ck, sel)
    by, n_match = {}, 0
    for q, i in enumerate(sel):
        c, s = r["clip"][i], int(r["sample"][i])
        z, tr = np.load(f"{clip_dir}/{c}.npz"), np.load(f"{clip_dir}/{c}_map_tracks.npz")
        rows = np.nonzero(tr["sample"] == s)[0]
        if len(rows):
            ov = iou(box[i], z["box"][tr["det"][rows]])
            if ov.max() > 0.5:
                by[(c, s, int(tr["boat"][rows[ov.argmax()]]))] = q; n_match += 1
    print(f"RESULT {len(sel)} v8 crops on the buoy clips, {n_match} matched to a track in {clip_dir}", flush=True)

    t = np.load(f"{bdir}/tracks.npz", allow_pickle=True); buoys: dict[str, list[dict]] = {}
    for c, i in BUOYS:
        j = [q for q in range(len(t["clip"])) if t["clip"][q] == c and t["id"][q] == i][0]
        buoys.setdefault(c, []).append({"w": t["world"][j].astype(float), "k": t["k"][j].astype(int)})
    variants = {"current": lambda c: data[c][0],
                "no heading": lambda c: [dict(b, conf=np.zeros_like(b["conf"])) for b in data[c][0]]}
    for sc in (1.0, 0.1, 0.01):
        variants[f"v8 x{sc:g}"] = (lambda s_: lambda c: v8_boats(c, data, clip_dir, r, by, head, conf * s_))(sc)
    print("RESULT per clip: buoy drift start to end (m) | apparent buoy speed (m/s) | camera path vs buoy-pinned: max / end (m)", flush=True)
    summary = {n: [] for n in variants}
    for c in clips:
        boats0, _, cam = data[c]; an = np.load(f"{clip_dir}/{c}_map_anchored.npz")
        for n, f in variants.items():
            bs = f(c); sol = solve(bs, [], cam["pos"], WH, STIFF, True)
            mv, rate = [], []
            for b in buoys[c]:
                p = place(b["w"], b["k"], cam["pos"], sol); mv.append(moved(p)); rate.append(np.median(np.hypot(*(p[25:] - p[:-25]).T)) * 6 / 5)
            eb = np.full((len(bs), len(cam["pos"]), 2), np.nan)
            for i, b in enumerate(bs):
                eb[i, b["k"]] = (place(b["raw"], b["k"], cam["pos"], sol) - (b["raw"] + an["shift"][b["k"]])) * 6
            e = np.nanmean(eb, 0); e = e[np.isfinite(e[:, 0])]; e = e - e[0]
            row = (np.mean(mv), np.mean(rate), np.hypot(*e.T).max(), np.hypot(*e[-1]))
            summary[n].append(row)
            print(f"RESULT   {c:18s} {n:11s} drift {row[0]:5.1f} m | speed {row[1]:.2f} m/s | camera off by {row[2]:5.1f} m max, {row[3]:5.1f} m at end", flush=True)
    print("RESULT averaged over the three clips:", flush=True)
    for n, rows in summary.items():
        a = np.array(rows).mean(0)
        print(f"RESULT   {n:11s} drift {a[0]:5.1f} m | speed {a[1]:.2f} m/s | camera off by {a[2]:5.1f} m max, {a[3]:5.1f} m at end", flush=True)


if __name__ == "__main__":
    main()
