"""Train a deliberately underfit mast-tip finder on a handful of human clicks.

Fifteen labels cannot support a model that is exact anywhere, so the target is
one that is roughly right everywhere: few channels, heavy augmentation, a wide
Gaussian target and a short schedule. The alternative -- a model with the
capacity to memorise fifteen points -- would score perfectly on them and tell
us nothing.

NO TRAIN/TEST SPLIT. Holding out five of fifteen gives a median whose interval
spans most of the plausible range; the model is judged instead by how many of
its predictions on FRESH boats a human accepts. An accept rate over forty
predictions is a measurement, a five-point median is not.

These are the only labels in the project that do not come from the mesh, which
is the point: every earlier masthead number was scored against labels derived
from the same fits the network was learning, so a shared bias was invisible.
The clicks already show one -- the modelled mast is ~0.26 m too tall and its
axis ~0.13 m off to one side.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

WIN = 128
SIGMA = 4.0          # wider than the label noise, on purpose


class TinyTip(nn.Module):
    """Small on purpose: ~12k parameters, one downsample, no skip connections."""

    def __init__(self, c=(10, 16, 24)):
        super().__init__()
        def blk(i, o, s=1):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride=s, padding=1),
                                 nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.body = nn.Sequential(blk(3, c[0]), blk(c[0], c[1], 2),
                                  blk(c[1], c[2]), blk(c[2], c[2]))
        self.head = nn.Conv2d(c[2], 1, 1)

    def forward(self, x):
        h = self.head(self.body(x))
        return torch.nn.functional.interpolate(
            h, scale_factor=2, mode="bilinear", align_corners=False)[:, 0]


def soft_target(t, h, w, sigma=SIGMA):
    ys = torch.arange(h, device=t.device).view(1, h, 1).float()
    xs = torch.arange(w, device=t.device).view(1, 1, w).float()
    d2 = ((xs - t[:, 0].view(-1, 1, 1)) ** 2 + (ys - t[:, 1].view(-1, 1, 1)) ** 2)
    g = torch.exp(-d2 / (2 * sigma ** 2)).flatten(1)
    return g / g.sum(1, keepdim=True).clamp(min=1e-9)


def peak(heat, rad=6):
    b, h, w = heat.shape
    flat = heat.flatten(1); am = flat.argmax(1)
    ay, ax = (am // w).float(), (am % w).float()
    ys = torch.arange(h, device=heat.device).view(1, h, 1)
    xs = torch.arange(w, device=heat.device).view(1, 1, w)
    near = ((ys - ay.view(b, 1, 1)).abs() <= rad) & \
           ((xs - ax.view(b, 1, 1)).abs() <= rad)
    p = torch.softmax(torch.where(near, heat, torch.full_like(heat, -1e4))
                      .flatten(1), 1).view(b, h, w)
    return torch.stack([(p * xs).sum((1, 2)), (p * ys).sum((1, 2))], 1)


def sample(img, tip, rng, train=True):
    h, w = img.shape[:2]
    if train:
        cy = tip[1] + rng.integers(-WIN // 3, WIN // 3 + 1)
        cx = tip[0] + rng.integers(-WIN // 3, WIN // 3 + 1)
    else:
        cy, cx = tip[1], tip[0]
    y0 = int(np.clip(cy - WIN // 2, 0, max(h - WIN, 0)))
    x0 = int(np.clip(cx - WIN // 2, 0, max(w - WIN, 0)))
    P = np.zeros((WIN, WIN, 3), np.uint8)
    sy, sx = min(WIN, h - y0), min(WIN, w - x0)
    P[:sy, :sx] = img[y0:y0 + sy, x0:x0 + sx]
    t = np.array([tip[0] - x0, tip[1] - y0], np.float32)
    if train:
        if rng.random() < 0.5:
            P = P[:, ::-1].copy(); t[0] = WIN - 1 - t[0]
        if rng.random() < 0.9:
            P = np.clip(P.astype(np.float32) * rng.uniform(0.6, 1.5)
                        + rng.uniform(-30, 30), 0, 255).astype(np.uint8)
        if rng.random() < 0.8:
            M = cv2.getRotationMatrix2D((WIN / 2., WIN / 2.),
                                        float(rng.uniform(-12, 12)),
                                        float(rng.uniform(0.75, 1.3)))
            P = cv2.warpAffine(P, M, (WIN, WIN), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
            t = (M[:, :2] @ t + M[:, 2]).astype(np.float32)
        if rng.random() < 0.3:
            P = cv2.GaussianBlur(P, (0, 0), float(rng.uniform(0.4, 1.2)))
    return P, t, (x0, y0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="tip_tiny.pt")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=-1,
                    help="-1 trains on everything; 0/1 holds out half the "
                         "WINDOWS, which is the only honest split -- boats in "
                         "one window are half a second apart and near-duplicates")
    ap.add_argument("--folds", type=int, default=2)
    a = ap.parse_args()

    human = pickle.load(open(a.human, "rb"))
    data = pickle.load(open(a.data, "rb"))
    va = []
    if a.fold >= 0:
        wins = sorted({int(data[r["i"]]["win"]) for r in human})
        tw = set(np.random.default_rng(7).permutation(wins)[a.fold::a.folds].tolist())
        tr_r = [r for r in human if int(data[r["i"]]["win"]) not in tw]
        va_r = [r for r in human if int(data[r["i"]]["win"]) in tw]
        va = [(data[r["i"]]["img"], np.array(r["click"], np.float32)) for r in va_r]
        human = tr_r
        print(f"fold {a.fold}: {len(tr_r)} train / {len(va_r)} held out "
              f"({len(tw)} of {len(wins)} windows)")
    tr = [(data[r["i"]]["img"], np.array(r["click"], np.float32)) for r in human]
    nh = sum(1 for r in human if r.get("src", "human") == "human")
    print(f"{len(tr)} labels ({nh} clicked by hand, {len(tr)-nh} accepted "
          f"predictions); TinyTip has "
          f"{sum(p.numel() for p in TinyTip().parameters()):,} parameters")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = TinyTip().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    rng = np.random.default_rng(a.seed)
    for ep in range(1, a.epochs + 1):
        net.train()
        order = rng.permutation(len(tr))
        tl = n = 0
        for s in range(0, len(order), a.bs):
            xs, ts = [], []
            for j in order[s:s + a.bs]:
                img, tip = tr[j]
                P, t, _ = sample(img, tip, rng, True)
                xs.append(P); ts.append(t)
            x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).float().to(dev) / 255.
            t = torch.from_numpy(np.stack(ts)).float().to(dev)
            heat = net(x)
            lp = heat.flatten(1).log_softmax(1)
            loss = -(soft_target(t, heat.shape[1], heat.shape[2]) * lp).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tl += float(loss) * len(xs); n += len(xs)
        sch.step()
        if ep % 25 == 0:
            net.eval()
            def ev(S):
                e = []
                with torch.no_grad():
                    for img, tip in S:
                        P, t, _ = sample(img, tip, rng, False)
                        x = torch.from_numpy(P).permute(2, 0, 1)[None].float().to(dev) / 255.
                        p = peak(net(x))[0].cpu().numpy()
                        e.append(float(np.linalg.norm(p - t)))
                return np.median(e) if e else float("nan")
            msg = (f"  ep {ep:4d} loss {tl/max(n,1):.3f}  train "
                   f"{ev(tr):5.1f} px")
            if va:
                msg += f"   HELD OUT {ev(va):5.1f} px"
            print(msg, flush=True)
    torch.save({"model": net.state_dict(), "win": WIN, "n_train": len(tr)}, a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
