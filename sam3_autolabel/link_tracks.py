"""Re-link detections into stable tracks from geometry.

Why: SAM 3's own object ids are a strong prior but they break in two places
this pipeline creates. (1) split_components renames a fused object's parts by
component ORDER each frame, so a boat alternates between obj#3a and obj#3b and
its track shatters -- measured, that took frame-to-frame id continuity from
98.4% to 91.2% and median track length from 61 frames to 5. (2) Tracking does
not cross a chunk boundary at all, so every seam renames everything.

This pass ignores both problems and re-derives identity from where boxes are,
which is what a reconstruction actually needs.
"""
from __future__ import annotations
import numpy as np


def _iou(a, b):
    ax0, ay0, ax1, ay1 = a; bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / ua if ua > 0 else 0.0


def _corners(y):
    """yolo (cls,cx,cy,w,h) normalised -> (x0,y0,x1,y1)."""
    _, cx, cy, w, h = y
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def link(frames: dict[int, list[dict]], iou_thr: float = 0.3,
         max_dist: float = 0.04, max_age: int = 4,
         sam_bonus: float = 0.15) -> dict[int, list[dict]]:
    """Assign `gid` to every detection.

    frames: {frame_index: [ {yolo, track, ...}, ... ]}

    Greedy matching on IoU plus a centre-distance fallback (small boats far
    apart can have zero IoU between frames at 2 fps). A detection carrying the
    same SAM id as a candidate gets `sam_bonus` added to its score, so SAM's
    own association still wins ties -- this pass corrects it, it does not
    discard it. Lost tracks stay matchable for `max_age` frames so a brief
    occlusion does not start a new id.
    """
    live: list[dict] = []     # {gid, box, cx, cy, sam, last}
    nxt = 0
    for fi in sorted(frames):
        dets = frames[fi]
        for d in dets:
            d["_box"] = _corners(d["yolo"])
            d["_c"] = ((d["_box"][0] + d["_box"][2]) / 2,
                       (d["_box"][1] + d["_box"][3]) / 2)
        live = [t for t in live if fi - t["last"] <= max_age]
        pairs = []
        for di, d in enumerate(dets):
            for ti, t in enumerate(live):
                iou = _iou(d["_box"], t["box"])
                dist = np.hypot(d["_c"][0] - t["cx"], d["_c"][1] - t["cy"])
                if iou < iou_thr and dist > max_dist:
                    continue
                s = iou + (sam_bonus if d.get("track") == t["sam"] else 0.0) \
                    - 0.5 * dist
                pairs.append((s, di, ti))
        pairs.sort(reverse=True)
        used_d, used_t = set(), set()
        for s, di, ti in pairs:
            if di in used_d or ti in used_t:
                continue
            used_d.add(di); used_t.add(ti)
            t = live[ti]; d = dets[di]
            d["gid"] = t["gid"]
            t.update(box=d["_box"], cx=d["_c"][0], cy=d["_c"][1],
                     sam=d.get("track"), last=fi)
        for di, d in enumerate(dets):
            if di in used_d:
                continue
            d["gid"] = f"b{nxt}"; nxt += 1
            live.append(dict(gid=d["gid"], box=d["_box"], cx=d["_c"][0],
                             cy=d["_c"][1], sam=d.get("track"), last=fi))
        for d in dets:
            d.pop("_box", None); d.pop("_c", None)
    return frames
