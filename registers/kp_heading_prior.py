"""Does a heading prior from the sail shape help place boats?  python kp_heading_prior.py CLIP_DIR CROP_ROOT
Each track is refitted from a thinned set of its position fixes (the rest hidden), with and without a term that says
"the boat moves along the heading its sail shape suggests" (either way along it). Score: miss at the hidden fixes.
The heading read-out used on a clip was trained on other clips only.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import torch

from kp_heading_head import fit
from kp_heading_probe import load
from kp_topdown import KP_DIR
from kp_topdown_embed import AE


def codes(z: np.lib.npyio.NpzFile, det: np.ndarray, ae: AE) -> np.ndarray:
    box = z["box"][det]
    centre = np.stack([0.5 * (box[:, 0] + box[:, 2]), 0.5 * (box[:, 1] + box[:, 3])], 1)
    side = 1.25 * np.maximum(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1])
    kp = (z["kp"][det] - centre[:, None]) / side[:, None, None] + 0.5
    seen = (z["agree"][det] > 0.5).astype(np.float32)
    with torch.no_grad():
        return ae.encode(torch.tensor(kp, dtype=torch.float32) * torch.tensor(seen)[..., None], torch.tensor(seen)).numpy()


def refit(t: np.ndarray, r: np.ndarray, kept: np.ndarray, hd: np.ndarray, conf: np.ndarray, lam: float, wh: float) -> np.ndarray:
    """Positions p (n, 2): match the kept fixes, small acceleration, velocity along the heading line hd (unit, n-1)."""
    n = len(t)
    rows, rhs = [], []
    eye = np.eye(2 * n)
    for i in np.where(kept)[0]:
        rows += [eye[2 * i], eye[2 * i + 1]]; rhs += [r[i, 0], r[i, 1]]
    dt = np.maximum(np.diff(t), 1e-3)
    for i in range(1, n - 1):
        for c in range(2):
            row = np.zeros(2 * n)
            row[2 * (i + 1) + c] += 1 / dt[i]; row[2 * i + c] -= 1 / dt[i] + 1 / dt[i - 1]; row[2 * (i - 1) + c] += 1 / dt[i - 1]
            rows.append(np.sqrt(lam) * row); rhs.append(0.0)
    if wh > 0:
        for i in range(n - 1):
            nx, ny = -hd[i, 1], hd[i, 0]
            row = np.zeros(2 * n)
            row[2 * (i + 1)] += nx / dt[i]; row[2 * (i + 1) + 1] += ny / dt[i]; row[2 * i] -= nx / dt[i]; row[2 * i + 1] -= ny / dt[i]
            rows.append(np.sqrt(wh * conf[i]) * row); rhs.append(0.0)
    return np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0].reshape(n, 2)


def main() -> None:
    clip_dir, root = sys.argv[1:3]
    med = torch.load(f"{KP_DIR}/kp.pt", weights_only=False)["med"]
    ae = AE(len(med)); ae.load_state_dict(torch.load(f"{KP_DIR}/ae.pt", map_location="cpu")); ae.eval()
    d = load(clip_dir, root, med)
    clips = np.unique(d["clip"])
    fold_of = {c: i % 5 for i, c in enumerate(clips)}
    all_code = {c: codes(np.load(f"{clip_dir}/{c}.npz"), np.load(f"{clip_dir}/{c}_map_tracks.npz")["det"], ae) for c in clips}
    stack = np.concatenate(list(all_code.values()))
    mu = stack.mean(0)
    vt = np.linalg.svd(stack - mu, full_matrices=False)[2]
    sd = ((stack - mu) @ vt.T).std(0)
    xtr = {c: codes(np.load(f"{clip_dir}/{c}.npz"), d["det"][d["clip"] == c], ae) for c in clips}
    to_x = lambda a: ((a - mu) @ vt.T / sd).astype(np.float32)  # noqa: E731
    heads = {}
    for f in range(5):
        tr = [c for c in clips if fold_of[c] != f]
        heads[f] = fit(np.concatenate([to_x(xtr[c]) for c in tr]), np.concatenate([d["y"][d["clip"] == c] for c in tr]).astype(np.float32), 0)
    tracks = []
    for c in clips:
        tr, cam = np.load(f"{clip_dir}/{c}_map_tracks.npz"), np.load(f"{clip_dir}/{c}_map_camera.npz")
        with torch.no_grad():
            out = heads[fold_of[c]](torch.tensor(to_x(all_code[c])).cuda()).cpu().numpy()
        for b in np.unique(tr["boat"]):
            m = tr["boat"] == b
            k = tr["sample"][m]
            if len(k) < 100:
                continue
            tracks.append({"clip": c, "t": cam["tsec"][k], "raw": tr["raw"][m], "ref": tr["world"][m], "cam": cam["pos"][k], "out": out[m], "good": tr["good"][m]})
    print(f"{len(tracks)} tracks of 20 s or more from {len(clips)} clips")

    def run(keep_every: int, lam: float, wh: float, block: int = 0) -> tuple[float, float]:
        errs, derr = [], []
        for q in tracks:
            n = len(q["t"])
            if block:  # hide 4 s out of every 8
                kept = (np.arange(n) // block) % 2 == 0
            else:
                kept = np.arange(n) % keep_every == 0
            kept[[0, n - 1]] = True
            ki = np.where(kept)[0]
            est = np.stack([np.interp(q["t"], q["t"][ki], q["raw"][ki, c]) for c in range(2)], 1)
            los = est - q["cam"]
            los = los / np.hypot(*los.T)[:, None]
            o = q["out"]
            hw = o[:, 1:2] * los + o[:, 0:1] * np.stack([los[:, 1], -los[:, 0]], 1)  # heading in map coordinates
            conf = np.clip(np.hypot(*hw.T), 0, 1) ** 2
            hd = hw / np.maximum(np.hypot(*hw.T), 1e-6)[:, None]
            p = refit(q["t"], q["raw"], kept, hd[:-1], conf[:-1], lam, wh)
            errs.append(np.hypot(*(p - q["ref"]).T)[~kept])
            v, vr = np.gradient(p, q["t"], axis=0), np.gradient(q["ref"], q["t"], axis=0)
            mv = np.hypot(*vr.T) > 0.15
            derr.append(np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(v[:, 0], v[:, 1]) - np.arctan2(vr[:, 0], vr[:, 1]))))))[mv & ~kept])
        return float(np.median(np.concatenate(errs))), float(np.median(np.concatenate(derr)))

    for name, ke, blk in (("8 s hidden out of every 16 s", 0, 40), ("12 s hidden out of every 24 s", 0, 60)):
        res = {(lam, wh): run(ke, lam, wh, blk) for lam in (0.01, 0.1, 1.0, 10.0) for wh in (0.0, 0.01, 0.03, 0.1, 0.5)}
        b0 = min((v for (lam, wh), v in res.items() if wh == 0), key=lambda v: v[0])
        print(f"{name:<30} without the prior: miss {b0[0]:.3f} masts, travel direction off by {b0[1]:.0f} deg")
        print("      miss / direction error by prior weight (best smoothness for each): " + "  ".join(f"{wh}: {min(v for (l_, w_), v in res.items() if w_ == wh)[0]:.3f} / {min(v for (l_, w_), v in res.items() if w_ == wh)[1]:.0f} deg" for wh in (0.0, 0.01, 0.03, 0.1, 0.5)))


if __name__ == "__main__":
    main()
