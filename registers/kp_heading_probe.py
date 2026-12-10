"""Is heading a direction in the frozen sail features?  python kp_heading_probe.py CLIP_DIR CROP_ROOT
Target: travel direction relative to the line of sight on the solved map (sideways share, toward/away share).
Linear read-out from the saved DINOv3 features of each sail crop, tested on clips left out of the fit.
"""
from __future__ import annotations

import csv
import glob
import os
import sys

import numpy as np
import torch

from kp_focal_check import aspect
from kp_topdown import KP_DIR


def load(clip_dir: str, root: str, med: np.ndarray) -> dict[str, np.ndarray]:
    xs, ys, cl, asp, side, dets, bts, sms = [], [], [], [], [], [], [], []
    for p in sorted(glob.glob(f"{clip_dir}/*_map_tracks.npz")):
        n = os.path.basename(p)[:-15]
        if not os.path.exists(f"{root}/{n}/features.npz"):
            continue
        tr, cam, z = np.load(p), np.load(p.replace("_tracks", "_camera")), np.load(f"{clip_dir}/{n}.npz")
        x = np.load(f"{root}/{n}/features.npz")["x"]
        rows = list(csv.reader(open(f"{root}/{n}/index.csv")))[1:]
        s0, step = int(z["s0"]), int(z["step"])
        look = {}
        for b in np.unique(tr["boat"]):
            m = tr["boat"] == b
            w, k = tr["world"][m], tr["sample"][m]
            if len(k) < 30:
                continue
            v = np.gradient(w, cam["tsec"][k], axis=0)
            los = w - cam["pos"][k]
            los = los / np.hypot(*los.T)[:, None]
            sp = np.hypot(*v.T)
            lat, along = (v[:, 0] * los[:, 1] - v[:, 1] * los[:, 0]) / np.maximum(sp, 1e-6), (v * los).sum(1) / np.maximum(sp, 1e-6)
            for i in range(len(k)):
                if sp[i] > 0.5 * np.median(sp) and tr["good"][m][i]:
                    look[int(b), int(k[i])] = (lat[i], along[i], int(tr["det"][m][i]))
        seen = z["agree"] > 0.5
        for i, r in enumerate(rows):
            key = (int(r[2]), (int(r[3]) - s0) // step)
            if key in look:
                la, al, d = look[key]
                xs.append(x[i]); ys.append((la, al)); cl.append(n); asp.append(aspect(med, z["kp"][d], seen[d])); side.append(int(r[4])); dets.append(d); bts.append(key[0]); sms.append(key[1])
    return {"x": np.array(xs), "y": np.array(ys), "clip": np.array(cl), "asp": np.array(asp), "side": np.array(side), "det": np.array(dets), "boat": np.array(bts), "sample": np.array(sms)}


def ridge(xa: np.ndarray, ya: np.ndarray, xb: np.ndarray, lam: float = 30.0) -> np.ndarray:
    mu, sd = xa.mean(0), xa.std(0) + 1e-6
    a, b = (xa - mu) / sd, (xb - mu) / sd
    w = np.linalg.solve(a.T @ a + lam * len(a) / 100 * np.eye(a.shape[1]), a.T @ (ya - ya.mean(0)))
    return b @ w + ya.mean(0)


def report(name: str, pred: np.ndarray, y: np.ndarray) -> None:
    r2 = 1 - ((pred - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
    err = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(pred[:, 0], pred[:, 1]) - np.arctan2(y[:, 0], y[:, 1]))))))
    print(f"{name:<58} sideways R2 {r2[0]:+.2f}   toward/away R2 {r2[1]:+.2f}   heading error median {np.median(err):.0f} deg, within 45 deg {np.mean(err < 45):.0%}")


def main() -> None:
    med = torch.load(f"{KP_DIR}/kp.pt", weights_only=False)["med"]
    d = load(sys.argv[1], sys.argv[2], med)
    x, y, clip = d["x"], d["y"], d["clip"]
    vid = np.array([c.split("_")[0] for c in clip])
    print(f"{len(x)} sail crops with a travel direction, {len(np.unique(clip))} clips, 2 videos; chance heading error is 90 deg")
    feats = {"number crop features (768)": x[:, :768], "whole-sail crop features (768)": x[:, 768:], "both (1536)": x,
             "keypoint shape only: width/height and sail side (2)": np.c_[d["asp"], d["side"], d["asp"] * d["side"]]}
    for name, f in feats.items():
        pred = np.zeros_like(y)
        for c in np.unique(clip):
            pred[clip == c] = ridge(f[clip != c], y[clip != c], f[clip == c], 30.0 if f.shape[1] > 10 else 0.01)
        report(name + ", clip left out", pred, y)
    pred = np.zeros_like(y)
    for v in np.unique(vid):
        pred[vid == v] = ridge(x[vid != v], y[vid != v], x[vid == v])
    report("both (1536), other video left out", pred, y)
    rng = np.random.default_rng(0)
    pred = np.zeros_like(y)
    for c in np.unique(clip):
        pred[clip == c] = ridge(x[clip != c], y[rng.permutation(len(y))][clip != c], x[clip == c])
    report("both, shuffled targets (should be ~0)", pred, y)
    # how many directions does it take?
    mu, sd = x.mean(0), x.std(0) + 1e-6
    a = (x - mu) / sd
    w = np.linalg.solve(a.T @ a + 0.3 * len(a) * np.eye(a.shape[1]), a.T @ (y - y.mean(0)))
    u, s, vt = np.linalg.svd(a - a.mean(0), full_matrices=False)
    var = s ** 2 / (s ** 2).sum()
    for j in range(2):
        proj = (w[:, j] / np.linalg.norm(w[:, j])) @ vt.T
        print(f"   read-out direction for {'sideways' if j == 0 else 'toward/away'}: {np.sum(proj[:10] ** 2):.0%} of it lies in the 10 largest directions of variation of the features, {np.sum(proj[:50] ** 2):.0%} in the top 50; the features vary {np.var(a @ w[:, j] / np.linalg.norm(w[:, j])) / a.var(0).sum():.1%} of their total along it")
    print(f"   angle between the two read-out directions: {np.degrees(np.arccos(abs(w[:, 0] @ w[:, 1]) / np.linalg.norm(w[:, 0]) / np.linalg.norm(w[:, 1]))):.0f} deg")


if __name__ == "__main__":
    main()
