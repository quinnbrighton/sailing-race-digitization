"""A small heading read-out on the boat shape code.  python kp_heading_head.py CLIP_DIR CROP_ROOT OUT.pt
Input: the code's 8 eigen-directions (scores along the principal directions of the 8-number shape code).
Target: direction of travel relative to the line of sight (0 = away, 90 = to the right, 180 = toward, 270 = to the left).
"""
from __future__ import annotations

import sys

import numpy as np
import torch
import torch.nn as nn

from kp_heading_probe import load
from kp_topdown import KP_DIR
from kp_topdown_embed import AE


def fit(x: np.ndarray, y: np.ndarray, hidden: int, steps: int = 600, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    net = nn.Linear(x.shape[1], 2) if hidden == 0 else nn.Sequential(nn.Linear(x.shape[1], hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 2))
    net = net.cuda()
    xt, yt = torch.tensor(x, dtype=torch.float32).cuda(), torch.tensor(y, dtype=torch.float32).cuda()
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        loss = ((net(xt) - yt) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.eval()


def angle_err(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(p[:, 0], p[:, 1]) - np.arctan2(y[:, 0], y[:, 1]))))))


def describe(name: str, p: np.ndarray, y: np.ndarray) -> None:
    e = angle_err(p, y)
    fold = np.minimum(e, 180 - e)  # coming and going treated as the same
    sec = lambda v: np.round(np.degrees(np.arctan2(v[:, 0], v[:, 1])) / 45).astype(int) % 8  # noqa: E731
    print(f"{name:<52} heading error median {np.median(e):>3.0f} deg, within 45 deg {np.mean(e < 45):.0%}, right 45-degree sector of 8 {np.mean(sec(p) == sec(y)):.0%} | coming/going folded: median {np.median(fold):.0f} deg | coming vs going right {np.mean(np.sign(p[:, 1]) == np.sign(y[:, 1])):.0%}, left vs right right {np.mean(np.sign(p[:, 0]) == np.sign(y[:, 0])):.0%}")


def main() -> None:
    clip_dir, root, out = sys.argv[1:4]
    med = torch.load(f"{KP_DIR}/kp.pt", weights_only=False)["med"]
    ae = AE(len(med)); ae.load_state_dict(torch.load(f"{KP_DIR}/ae.pt", map_location="cpu")); ae.eval()
    d = load(clip_dir, root, med)
    y, clip = d["y"].astype(np.float32), d["clip"]
    code = np.zeros((len(y), 8), np.float32)
    for c in np.unique(clip):
        z = np.load(f"{clip_dir}/{c}.npz"); m = clip == c; det = d["det"][m]; box = z["box"][det]
        centre = np.stack([0.5 * (box[:, 0] + box[:, 2]), 0.5 * (box[:, 1] + box[:, 3])], 1)
        side = 1.25 * np.maximum(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1])
        kp = (z["kp"][det] - centre[:, None]) / side[:, None, None] + 0.5
        seen = (z["agree"][det] > 0.5).astype(np.float32)
        with torch.no_grad():
            code[m] = ae.encode(torch.tensor(kp, dtype=torch.float32) * torch.tensor(seen)[..., None], torch.tensor(seen)).numpy()
    mu = code.mean(0)
    vt = np.linalg.svd(code - mu, full_matrices=False)[2]
    sd = ((code - mu) @ vt.T).std(0)
    x = ((code - mu) @ vt.T / sd).astype(np.float32)
    vid = np.array([c.split("_")[0] for c in clip])
    clips = np.unique(clip)
    fold_of = {c: i % 5 for i, c in enumerate(clips)}
    fold = np.array([fold_of[c] for c in clip])
    print(f"{len(y)} boats, 25 clips; chance: heading error 90 deg, sector 12%, folded 45 deg")
    preds = {}
    for name, hidden, cols in (("linear on the 8 eigen-directions (18 weights)", 0, 8), ("small network on the top 3 eigen-directions", 32, 3), ("small network on the 8 eigen-directions (1.4k weights)", 32, 8)):
        for how, grp in (("clips left out", fold), ("other video left out", vid)):
            p = np.zeros_like(y)
            for g in np.unique(grp):
                net = fit(x[grp != g][:, :cols], y[grp != g], hidden)
                with torch.no_grad():
                    p[grp == g] = net(torch.tensor(x[grp == g][:, :cols]).cuda()).cpu().numpy()
            preds[name, how] = p
            describe(f"{name}, {how}"[:52] if False else f"{name} | {how}", p, y)
    # along a track: average the single-frame outputs over +-2 s (the heading changes slowly)
    p = preds["small network on the 8 eigen-directions (1.4k weights)", "clips left out"]
    ps = np.zeros_like(p)
    for c in clips:
        for b in np.unique(d["boat"][clip == c]):
            m = np.where((clip == c) & (d["boat"] == b))[0]
            k = d["sample"][m]
            for i, kk in zip(m, k):
                ps[i] = p[m[np.abs(k - kk) <= 10]].mean(0)
    describe("small network, 8 directions, averaged over +-2 s of the track | clips left out", ps, y)
    conf = np.hypot(*ps.T)
    top = conf > np.quantile(conf, 0.5)
    describe("   the more confident half of those (longer output vector)", ps[top], y[top])
    net = fit(x, y, 32)
    torch.save({"state": net.cpu().state_dict(), "mu": mu, "vt": vt, "sd": sd, "hidden": 32, "target": "(sideways to the right, away) share of travel, relative to the line of sight"}, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
