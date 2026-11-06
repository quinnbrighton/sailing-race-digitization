"""Derive tip / base / bow / stern from a SAM 3 mask.

The constraint that makes this worth doing: every keypoint is forced to lie
INSIDE the silhouette. The existing solver has no such guarantee -- the hull
probe measured 56% of its sterns sitting in open water.

Silhouette structure, measured over 175 masks on this footage: width at the
bottom 15% of the mask equals the maximum width (1.00 median) while the top 15%
is 0.13 of it. So a sailboat mask is a narrow sail tapering to the masthead,
sitting on a wide, short hull. That gives:

  tip    the topmost mask pixel            -> masthead
  hull   the bottom band where the mask is near its widest
  bow /  the two extreme points of the hull along its principal axis
  stern  (which is which needs a heading; this returns them ordered left->right)
  base   where the mast column meets the hull -> deck at the mast
"""
from __future__ import annotations
import numpy as np


def _mask2d(m):
    a = np.asarray(m)
    if a.ndim == 3:
        a = a[0]
    return a.astype(bool)


def keypoints(mask, hull_frac: float = 0.60, min_px: int = 12) -> dict | None:
    """Keypoints in (x, y) pixel coords of the mask's own frame, or None."""
    m = _mask2d(mask)
    ys = np.flatnonzero(m.any(1))
    xs = np.flatnonzero(m.any(0))
    if len(ys) < min_px or len(xs) < 3:
        return None
    y0, y1 = ys[0], ys[-1]
    width = m.sum(1).astype(float)
    wmax = width[y0:y1 + 1].max()
    if wmax <= 0:
        return None

    # TIP: centroid of the topmost occupied row (the masthead is 1-2 px wide).
    top_cols = np.flatnonzero(m[y0])
    tip = (float(top_cols.mean()), float(y0))

    # HULL BAND. First attempt walked up while width >= 0.55*max, which cut at
    # BOOM height: with the sail set, the silhouette is still wide there, so
    # half the sail was being treated as hull and the "stern" landed mid-sail.
    # The measured structure is tighter than that -- the hull is the bottom
    # ~15% of the mask's height -- so cap the band and require it to stay near
    # the widest rows, taking whichever is more conservative.
    H = y1 - y0 + 1
    cap = max(2, int(round(0.22 * H)))          # never call more than this hull
    wbot = width[max(y0, y1 - max(1, cap // 2)):y1 + 1].max()
    yh = y1
    while (yh > y0 and (y1 - yh) < cap
           and width[yh] >= hull_frac * wbot):
        yh -= 1
    yh = min(yh + 1, y1)
    if y1 - yh < 2:
        yh = max(y0, y1 - 2)

    hull = np.zeros_like(m)
    hull[yh:y1 + 1] = m[yh:y1 + 1]
    pts = np.column_stack(np.nonzero(hull))[:, ::-1].astype(float)  # (x,y)
    if len(pts) < 6:
        return None

    # BOW/STERN from the silhouette's LOWER BOUNDARY, not a horizontal band.
    # A band fails on a heeled boat: the lowest rows then cover only the bow,
    # so both "ends" collapse together (measured: a 177 px hull reported as
    # 34 px). The waterline is the bottom edge of the mask whatever the tilt,
    # so walk the extreme columns and take their lowest pixel.
    cols = np.flatnonzero(m.any(0))
    xl, xr = int(cols[0]), int(cols[-1])
    def low(x):
        r = np.flatnonzero(m[:, x])
        return (float(x), float(r.max()))
    ends = [low(xl), low(xr)]
    # keep the band for reporting/base, but derive length from the ends
    pts = np.column_stack(np.nonzero(m[yh:y1 + 1]))[:, ::-1].astype(float)
    if len(pts) < 6:
        return None
    pts[:, 1] += yh
    axis = np.array(ends[1]) - np.array(ends[0])
    nrm = float(np.hypot(*axis)) or 1.0
    axis = axis / nrm
    c = pts.mean(0)

    # BASE: the mast column meets the deck. Take the x of the mask just ABOVE
    # the hull band (that slice is the mast/sail foot) and drop to the hull top.
    above = m[max(y0, yh - 3):yh]
    if above.any():
        bx = float(np.flatnonzero(above.any(0)).mean())
    else:
        bx = float(c[0])
    col = np.flatnonzero(hull[:, int(np.clip(bx, 0, m.shape[1] - 1))])
    by = float(col.min()) if len(col) else float(yh)
    base = (bx, by)

    return {"tip": tip, "base": base,
            "end_left": (float(ends[0][0]), float(ends[0][1])),
            "end_right": (float(ends[1][0]), float(ends[1][1])),
            "hull_axis": (float(axis[0]), float(axis[1])),
            "hull_y0": int(yh), "y1": int(y1),
            "hull_len_px": float(nrm)}


def inside(mask, pt) -> bool:
    """Every returned keypoint must lie in the mask -- the whole point."""
    m = _mask2d(mask)
    x, y = int(round(pt[0])), int(round(pt[1]))
    return 0 <= y < m.shape[0] and 0 <= x < m.shape[1] and bool(m[y, x])
