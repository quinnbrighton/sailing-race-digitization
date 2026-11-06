"""Recover pose from predicted canonical coordinates, and test HEADING.

The silhouette fit cannot tell bow from stern -- a boat's outline is nearly
symmetric fore-and-aft, so direction came out near chance. A canonical-surface
network predicts WHERE ON THE BOAT each pixel is, so direction is read off the
correspondences directly rather than inferred from shape.

Pose is recovered with the SAME weak-perspective camera the fit uses (scaled
orthographic), so the comparison is like for like:  x_img = s * R[:2] @ X + t.
Solving the 2x4 affine camera by least squares and orthonormalising gives the
rotation; its first column projected into the image is the bow direction.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from csm_data import denormalise
from csm_train import UNet


def affine_camera(X, x):
    """Least-squares scaled-orthographic camera from 3D->2D correspondences."""
    n = len(X)
    A = np.zeros((2 * n, 8))
    A[0::2, 0:3] = X
    A[0::2, 3] = 1
    A[1::2, 4:7] = X
    A[1::2, 7] = 1
    b = x.reshape(-1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    M = np.array([sol[0:3], sol[4:7]])
    t = np.array([sol[3], sol[7]])
    # Orthonormalise the two image rows to get a rotation and a single scale.
    # full_matrices=False: M is 2x3, so vt must be 2x3 for u @ vt
    u, s_, vt = np.linalg.svd(M, full_matrices=False)
    scale = float(s_.mean())
    R2 = u @ vt
    R = np.vstack([R2, np.cross(R2[0], R2[1])])
    return R, scale, t


def bow_dir(R, scale):
    """Bow direction in the image. Canonical bow is -x in the boat frame."""
    d = scale * R[:2] @ np.array([-1.0, 0.0, 0.0])
    n = np.linalg.norm(d)
    return d / n if n > 1e-9 else d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    d = np.load(a.data, allow_pickle=True)
    img, tgt, msk = d["img"], d["tgt"], d["msk"]
    frames = np.array([eval(s)["frame"] for s in d["meta"]])
    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    hold = set(ck["holdout"])
    va = np.where(np.isin(frames, list(hold)))[0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = UNet().to(dev)
    net.load_state_dict(ck["model"])
    net.eval()
    print(f"held-out frames {sorted(hold)}: {len(va)} boats\n")
    print(f"{'boat':>10} {'npx':>5} {'err m':>7} {'bow err':>8} {'yaw err':>8}")
    be, ye = [], []
    for j in va:
        x = torch.from_numpy(img[j].astype(np.float32) / 255.0)[None].permute(0, 3, 1, 2).to(dev)
        with torch.no_grad():
            pc, pf = net(x)
        fg = (torch.sigmoid(pf)[0].cpu().numpy() > 0.5) & msk[j]
        if fg.sum() < 50:
            print(f"{j:>10} too few foreground pixels"); continue
        ys, xs = np.nonzero(fg)
        Xp = denormalise(pc[0].permute(1, 2, 0).cpu().numpy()[fg])   # predicted canonical
        Xt = denormalise(tgt[j][fg])                                  # label canonical
        pix = np.stack([xs, ys], 1).astype(float)
        Rp, sp, tp = affine_camera(Xp, pix)
        Rt, st, tt = affine_camera(Xt, pix)
        dp, dt = bow_dir(Rp, sp), bow_dir(Rt, st)
        ang = float(np.degrees(np.arccos(np.clip(dp @ dt, -1, 1))))
        # yaw about the vertical, from the rotation's first column
        yp = np.degrees(np.arctan2(Rp[0, 1], Rp[0, 0]))
        yt = np.degrees(np.arctan2(Rt[0, 1], Rt[0, 0]))
        dy = abs((yp - yt + 180) % 360 - 180)
        err = float(np.linalg.norm(Xp - Xt, axis=1).mean())
        be.append(ang); ye.append(dy)
        print(f"{j:>10} {fg.sum():>5} {err:>7.3f} {ang:>7.1f}° {dy:>7.1f}°")
    be, ye = np.array(be), np.array(ye)
    print(f"\nbow-direction error: mean {be.mean():.1f}°, median {np.median(be):.1f}°")
    print(f"  within 30 deg: {int((be<30).sum())}/{len(be)}    "
          f"within 90 deg (correct END): {int((be<90).sum())}/{len(be)}")
    print(f"yaw error: mean {ye.mean():.1f}°, median {np.median(ye):.1f}°")
    print("\nreference: the silhouette fit put the bow on the correct end "
          "51-73% of the time (chance 50%).")


if __name__ == "__main__":
    main()
