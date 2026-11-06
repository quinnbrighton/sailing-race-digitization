"""Analytic initial pose from what is already known, instead of a blind search.

The blind silhouette search degenerated: all ten boats landed at yaw ~102 deg
with 40-81 deg camera elevation, which is impossible for footage with the
horizon in frame (measured at row 157 of 1080, boats below row 356) and with
masts a median 11.9 deg from image-vertical.

Known quantities, none of which the search was using:
  * mast is 5.98 m and vertical in the world  -> pixel scale, and heel from
    its apparent tilt
  * hull is 4.19 m along the boat             -> yaw from foreshortening,
    apparent_hull_m = 4.19 * |cos(yaw)|
  * one camera per frame                      -> elevation is SHARED, not a
    free parameter per boat
"""
from __future__ import annotations
import numpy as np

MAST_M = 5.98 - 0.689      # masthead above the mast foot
HULL_M = 4.186             # bow to stern


def seed(kp, elev_deg=12.0):
    """(yaw, elev, heel, pitch, scale, tx, ty, theta_main, rake, roach).

    kp comes from mask_keypoints.keypoints(): tip/base/end_left/end_right in
    the same pixel frame the fit will rasterise into.
    """
    tip = np.asarray(kp["tip"], float); base = np.asarray(kp["base"], float)
    L = np.asarray(kp["end_left"], float); R = np.asarray(kp["end_right"], float)

    mast_v = tip - base
    mast_px = float(np.hypot(*mast_v))
    hull_px = float(np.hypot(*(R - L)))
    if mast_px < 1e-6:
        return None

    # scale: the mast is nearly vertical, so its apparent length is close to
    # its true length times the pixel scale.
    s = mast_px / MAST_M

    # heel: the mast leans in the image by roughly the heel angle (small
    # camera elevation means little extra projection tilt).
    heel = float(np.arctan2(mast_v[0], -mast_v[1]))

    # yaw: how much the hull is foreshortened against its known length.
    cos_yaw = np.clip((hull_px / s) / HULL_M, 0.0, 1.0)
    yaw = float(np.arccos(cos_yaw))
    if R[0] < L[0]:
        yaw = -yaw

    cx = float((L[0] + R[0] + base[0]) / 3.0)
    cy = float((L[1] + R[1] + base[1]) / 3.0)
    # (yaw, elev, heel, pitch, scale, tx, ty, theta_main, rake, roach)
    # pitch and rake start level; roach starts at the class value and the fit
    # is free to flatten the sail towards a triangle.
    return np.array([yaw, np.radians(elev_deg), heel, 0.0, s, cx, cy,
                     0.0, 0.0, 1.0])


def horizon_elev_deg(gray, f_px=1600.0, principal_y=None):
    """Camera elevation from the horizon row: pitch = atan((cy - y_h) / f).

    f_px is a broadcast-lens guess; the result is a PRIOR to constrain the
    search, not a calibrated value.
    """
    h = gray.shape[0]
    rows = np.abs(np.diff(gray.mean(1)))
    y_h = int(np.argmax(rows[:int(0.6 * h)]))
    cy = principal_y if principal_y is not None else h / 2.0
    return float(np.degrees(np.arctan((cy - y_h) / f_px))), y_h
