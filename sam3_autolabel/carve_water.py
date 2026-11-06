"""Find the water that SAM left inside a boat mask.

A 420's sail plan is full of holes: the slot between the jib's leech and the
main's luff, the triangle under the boom, the gap between foot and deck. SAM
fills them -- its mask is a blob around the rig, not a cut-out of it -- so the
fitter is asked to cover water with sailcloth and pays for it by stretching
the sails.

Nothing needs training. Every crop carries its own labelled background: the
pixels OUTSIDE the mask are water, by construction. Fit an appearance model
to those and ask which pixels inside the mask look the same.

Deliberately conservative. Only pixels that look like water AND connect to
the outside through the mask, or sit in an enclosed hole, are carved; a
boat's own white topsides never match a grey-green water model, and bright
spray does but is kept by the brightness guard.
"""
from __future__ import annotations

import cv2
import numpy as np


def water_model(img, mask, ring=6):
    """Mean and covariance of the water, taken from just outside the mask."""
    out = (~mask) & (cv2.dilate(mask.astype(np.uint8),
                                np.ones((ring * 2 + 1,) * 2, np.uint8)) > 0)
    if out.sum() < 50:
        out = ~mask
    if out.sum() < 50:
        return None
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab).astype(np.float32)
    X = lab[out]
    mu = X.mean(0)
    cov = np.cov(X.T) + np.eye(3) * 4.0
    return mu, np.linalg.inv(cov), lab


def carve(img, mask, k=2.2, min_frac=0.004, keep_bright=True,
          hull_p=None, sail_p=None, part_thr=0.35):
    """Return (carved mask, water-inside mask).

    k is the Mahalanobis radius: a pixel within k of the water distribution
    is called water.
    """
    mask = np.asarray(mask, bool)
    m = water_model(img, mask)
    if m is None:
        return mask, np.zeros_like(mask)
    mu, inv, lab = m
    d = lab - mu
    maha = np.sqrt(np.einsum("...i,ij,...j->...", d, inv, d))
    like_water = (maha < k) & mask
    if hull_p is not None and sail_p is not None:
        # Appearance alone carves the wrong things: the hull's shaded
        # waterline, crew, and the mast's shadow on the sail are all dark and
        # all match a water model, which cost 0.11 of hull IoU on 39 boats.
        # Require SAM to have no part evidence there either -- background is
        # inside the instance blob but is NEITHER hull NOR sail.
        like_water &= (np.asarray(hull_p, np.float32) < part_thr)
        like_water &= (np.asarray(sail_p, np.float32) < part_thr)
    if keep_bright:
        # Spray and sun-lit sailcloth can sit near the water colour; a sail is
        # the brightest thing in the crop, so protect the top of the L range.
        L = lab[:, :, 0]
        thr = np.percentile(L[mask], 70) if mask.any() else 255
        like_water &= L < thr
    like_water = cv2.morphologyEx(like_water.astype(np.uint8), cv2.MORPH_OPEN,
                                  np.ones((3, 3), np.uint8)).astype(bool)
    n, lb, st, _ = cv2.connectedComponentsWithStats(like_water.astype(np.uint8), 8)
    keep = np.zeros_like(like_water)
    area = mask.sum()
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < max(min_frac * area, 12):
            continue
        keep |= (lb == i)
    return mask & ~keep, keep
