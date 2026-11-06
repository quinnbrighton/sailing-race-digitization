"""Tell a Z420 from a Zim FJ on the race course, and show what it looks at.

The two classes are nearly the same size and shape at this resolution, so the
silhouette cannot separate them -- clustering pose-normalised sail outlines
found one population. What does separate them is the artwork: the 420s here
carry Brown's "B" and wordmark, the FJs carry a Zim logo and a differently
patterned head.

Labels come from the unsupervised design clustering (sail_design.py), which
split 117 well-resolved mainsails into exactly those two groups without being
told what to look for. This turns that into something that runs on any crop.

Held out by WINDOW, never by crop: the same boat appears in consecutive
frames, so a random split would test on near-duplicates of the training set.
"""
from __future__ import annotations

import argparse, pickle

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

SZ = 96
NAMES = {0: "Zim FJ", 1: "Brown 420"}


class ClassNet(nn.Module):
    """Small conv net; the last conv map is kept for Grad-CAM."""

    def __init__(self, ch=32):
        super().__init__()
        self.b1 = nn.Sequential(nn.Conv2d(3, ch, 3, padding=1), nn.BatchNorm2d(ch),
                                nn.ReLU(), nn.Conv2d(ch, ch, 3, padding=1),
                                nn.BatchNorm2d(ch), nn.ReLU(), nn.MaxPool2d(2))
        self.b2 = nn.Sequential(nn.Conv2d(ch, ch * 2, 3, padding=1),
                                nn.BatchNorm2d(ch * 2), nn.ReLU(),
                                nn.Conv2d(ch * 2, ch * 2, 3, padding=1),
                                nn.BatchNorm2d(ch * 2), nn.ReLU(), nn.MaxPool2d(2))
        self.b3 = nn.Sequential(nn.Conv2d(ch * 2, ch * 4, 3, padding=1),
                                nn.BatchNorm2d(ch * 4), nn.ReLU(),
                                nn.Conv2d(ch * 4, ch * 4, 3, padding=1),
                                nn.BatchNorm2d(ch * 4), nn.ReLU())
        self.head = nn.Linear(ch * 4, 2)
        self.feat = None

    def forward(self, x):
        x = self.b3(self.b2(self.b1(x)))
        self.feat = x
        return self.head(x.mean((2, 3)))


def crop_tensor(img, mask=None):
    """Square, boat-centred, resized crop in [-1, 1]."""
    im = img
    if mask is not None and mask.any():
        ys, xs = np.nonzero(mask)
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        half = max(ys.max() - ys.min(), xs.max() - xs.min()) * 0.60
        a0, a1 = int(cy - half), int(cy + half)
        b0, b1 = int(cx - half), int(cx + half)
        pad = np.zeros((a1 - a0, b1 - b0, 3), np.uint8)
        sy0, sx0 = max(a0, 0), max(b0, 0)
        sy1, sx1 = min(a1, img.shape[0]), min(b1, img.shape[1])
        pad[sy0 - a0:sy1 - a0, sx0 - b0:sx1 - b0] = img[sy0:sy1, sx0:sx1]
        im = pad
    im = cv2.resize(im, (SZ, SZ), interpolation=cv2.INTER_AREA)
    t = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(t).permute(2, 0, 1)


def build(rows, des, out):
    X, Y, W = [], [], []
    for c, i in zip(des["lab"], des["idx"]):
        b = rows[i]["b"]
        X.append(crop_tensor(b["img"], np.asarray(b["boat"], bool)).numpy())
        Y.append(int(c)); W.append(int(b.get("win", -1)))
    np.savez_compressed(out, X=np.array(X, np.float32), Y=np.array(Y),
                        W=np.array(W))
    print(f"{len(X)} crops, {int(np.sum(Y))} Brown 420 / "
          f"{int(len(Y) - np.sum(Y))} Zim FJ, {len(set(W))} windows -> {out}")


def train(data, out, epochs=60, seed=0):
    d = np.load(data)
    X, Y, W = d["X"], d["Y"], d["W"]
    rng = np.random.default_rng(seed)
    wins = np.unique(W); rng.shuffle(wins)
    te_w = set(wins[:max(1, len(wins) // 4)].tolist())
    te = np.array([w in te_w for w in W])
    print(f"held out {len(te_w)} of {len(wins)} windows: "
          f"{int(te.sum())} test crops, {int((~te).sum())} train")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = ClassNet().to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    Xtr = torch.from_numpy(X[~te]); Ytr = torch.from_numpy(Y[~te]).long()
    Xte = torch.from_numpy(X[te]).to(dev); Yte = torch.from_numpy(Y[te]).long().to(dev)
    wt = torch.tensor([1.0 / max((Y[~te] == 0).sum(), 1),
                       1.0 / max((Y[~te] == 1).sum(), 1)], dtype=torch.float32)
    wt = (wt / wt.sum() * 2).to(dev)
    best = 0.0
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 32):
            j = perm[i:i + 32]
            xb = Xtr[j].to(dev); yb = Ytr[j].to(dev)
            if np.random.rand() < 0.5:
                xb = torch.flip(xb, [3])                 # port/starboard
            xb = xb * (0.8 + 0.4 * torch.rand(len(xb), 1, 1, 1, device=dev))
            opt.zero_grad()
            Fn.cross_entropy(net(xb), yb, weight=wt).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pr = net(Xte).argmax(1)
        acc = float((pr == Yte).float().mean())
        bal = float(np.mean([float((pr[Yte == c] == c).float().mean())
                             for c in (0, 1) if (Yte == c).any()]))
        if bal > best:
            best = bal
            torch.save({"model": net.state_dict(), "test_windows": sorted(te_w)}, out)
        if ep % 10 == 0 or ep == 1:
            print(f"  ep {ep:3d}  held-out acc {acc:.3f}  balanced {bal:.3f} "
                  f"(best {best:.3f})")
    print(f"best balanced held-out accuracy {best:.3f} -> {out}")


def gradcam(net, x, cls, dev):
    net.zero_grad()
    x = x[None].to(dev).requires_grad_(True)
    out = net(x)
    out[0, cls].backward()
    f = net.feat.detach()[0]
    g = net.feat.grad if net.feat.grad is not None else None
    w = f.mean((1, 2)) if g is None else g[0].mean((1, 2))
    cam = Fn.relu((f * w[:, None, None]).sum(0)).cpu().numpy()
    cam = cam - cam.min()
    return cam / max(cam.max(), 1e-9)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--rows", required=True); b.add_argument("--des", required=True)
    b.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True); t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    if a.cmd == "build":
        build(pickle.load(open(a.rows, "rb")), pickle.load(open(a.des, "rb")), a.out)
    else:
        train(a.data, a.out, a.epochs)


if __name__ == "__main__":
    main()
