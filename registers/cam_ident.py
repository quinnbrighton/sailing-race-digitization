"""Which camera quantities can boats pin down? A small cross-boat model predicts log height, log focal, tilt, horizon row
(and, as a control, the camera's compass direction) per video frame from pixel geometry only, with a FULL covariance
(Gaussian NLL, Cholesky output). Trained on split_v2 train frames from trusted clips, scored on held-out frames, once
with every boat of the frame and once with a single boat.
python cam_ident.py SET_DIR CLIP_DIR"""
from __future__ import annotations

import sys

import numpy as np
import torch
import torch.nn as nn

from reg_proto6 import Data6

NAMES = ["log height", "log focal", "tilt", "horizon row", "compass (control)"]
P = len(NAMES); DEV = "cuda"


def frames(d: Data6, clip_dir: str) -> tuple[list, np.ndarray, list]:
    r = np.load(f"{d_dir}/crops224_reg.npz"); L = np.load(f"{d_dir}/crops224_labels.npz"); box = L["box"]
    y0 = np.zeros(len(box)); cx = np.zeros(len(box)); cy = np.zeros(len(box)); psi = np.zeros(len(box))
    for c in np.unique(r["clip"]):
        cam = np.load(f"{clip_dir}/{c}_map_camera.npz"); m = r["clip"] == c; s = r["sample"][m]
        y0[m] = cam["y0"][s]; cx[m] = float(cam["cx"]); cy[m] = float(cam["cy"]); psi[m] = cam["psi"][s]
    tilt = np.degrees(np.arctan2(cy - y0, r["focal"]))
    feat = np.stack([(0.5 * (box[:, 0] + box[:, 2]) - cx) / cx, (box[:, 3] - cy) / cy, d.scale_raw[:, 0] - np.log(cy), d.scale_raw[:, 1] - np.log(cy),
                     d.scale_raw[:, 2] - np.log(cy), d.scale_raw[:, 3]], 1).astype(np.float32)        # sizes relative to the frame
    lab = np.stack([np.log(r["cam_h"]), np.log(r["focal"]), tilt, (y0 - cy) / cy, np.sin(psi)], 1).astype(np.float32)
    groups, split = {}, np.full(len(box), -1); split[d.train] = 0; split[d.test] = 1
    for i in np.nonzero(d.frame_ok)[0]:
        groups.setdefault(int(d.group[i]), []).append(int(i))
    fr = [(np.array(v[:10]), split[v[0]]) for v in groups.values() if split[v[0]] >= 0]
    return fr, feat, lab


class SetNet(nn.Module):
    def __init__(self, nin: int) -> None:
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(nin, 128), nn.GELU(), nn.Linear(128, 128))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(128, 4, 256, 0.1, batch_first=True), 2)
        self.out = nn.Linear(128, P + P * (P + 1) // 2)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(self.inp(x), src_key_padding_mask=pad); h = (h * (~pad)[..., None]).sum(1) / (~pad).sum(1, keepdim=True)
        o = self.out(h); mu = o[:, :P]; Lt = torch.zeros(len(x), P, P, device=x.device)
        il = torch.tril_indices(P, P); Lt[:, il[0], il[1]] = o[:, P:]
        dg = torch.arange(P); Lt[:, dg, dg] = torch.nn.functional.softplus(Lt[:, dg, dg]) + 1e-3
        return mu, Lt                                                          # covariance = Lt Lt^T


def pack(fr: list, feat: np.ndarray, single: bool, rng: np.random.Generator) -> tuple:
    n = 1 if single else 10; X = np.zeros((len(fr), n, feat.shape[1]), np.float32); pad = np.ones((len(fr), n), bool)
    for q, (idx, _) in enumerate(fr):
        k = rng.choice(idx, 1) if single else idx
        X[q, :len(k)] = feat[k]; pad[q, :len(k)] = False
    return torch.from_numpy(X).to(DEV), torch.from_numpy(pad).to(DEV)


def run(fr: list, feat: np.ndarray, lab: np.ndarray, single: bool, seed: int = 0) -> None:
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    tr = [f for f in fr if f[1] == 0]; te = [f for f in fr if f[1] == 1]
    ytr = np.stack([lab[f[0][0]] for f in tr]); yte = np.stack([lab[f[0][0]] for f in te])
    mu_y, sd_y = ytr.mean(0), ytr.std(0) + 1e-6; Ytr = torch.from_numpy((ytr - mu_y) / sd_y).to(DEV); Yte = (yte - mu_y) / sd_y
    fm, fs = feat[np.concatenate([f[0] for f in tr])].mean(0), feat[np.concatenate([f[0] for f in tr])].std(0) + 1e-6; fm[5], fs[5] = 0, 1
    fz = (feat - fm) / fs
    net = SetNet(feat.shape[1]).to(DEV); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    for step in range(3000):
        b = rng.choice(len(tr), 256); X, pad = pack([tr[i] for i in b], fz, single, rng)
        mu, Lt = net(X, pad); dist = torch.distributions.MultivariateNormal(mu, scale_tril=Lt)
        loss = -dist.log_prob(Ytr[b]).mean(); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        X, pad = pack(te, fz, single, np.random.default_rng(1)); mu, Lt = net(X, pad); cov = (Lt @ Lt.transpose(1, 2)).cpu().numpy(); mu = mu.cpu().numpy()
    tag = "ONE boat " if single else "ALL boats"
    r2 = 1 - ((mu - Yte) ** 2).mean(0) / Yte.var(0)                           # share of the held-out spread explained
    post = np.array([cov[:, a, a].mean() for a in range(P)])                  # model's own remaining uncertainty (prior = 1)
    print(f"\nRESULT [{tag}] held-out frames {len(te)} ({len(set(np.load(f'{d_dir}/crops224_reg.npz')['clip'][[f[0][0] for f in te]]))} clips); learnable = share of the spread explained (1 = fully, 0 = none)")
    for a in range(P):
        print(f"RESULT [{tag}]   {NAMES[a]:18s} explained {r2[a]:+.2f}   model's remaining uncertainty {post[a]:.2f} of the prior spread", flush=True)
    C = cov.mean(0); Cc = C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
    print(f"RESULT [{tag}] model's remaining-uncertainty correlation matrix (how errors in one go with errors in another):")
    for a in range(P):
        print(f"RESULT [{tag}]   {NAMES[a]:18s} " + " ".join(f"{Cc[a, b]:+.2f}" for b in range(P)))
    w, v = np.linalg.eigh(C)
    print(f"RESULT [{tag}] best-pinned and worst-pinned combinations (in prior-spread units; variance left):")
    for k in (0, 1, P - 2, P - 1):
        comb = " ".join(f"{v[a, k]:+.2f} {NAMES[a].split(' (')[0]}" for a in np.argsort(-np.abs(v[:, k]))[:3])
        print(f"RESULT [{tag}]   variance left {w[k]:.2f}: {comb}")


if __name__ == "__main__":
    d_dir, clip_dir = sys.argv[1:3]
    d = Data6(d_dir); fr, feat, lab = frames(d, clip_dir)
    yl = np.stack([lab[f[0][0]] for f in fr]); C = np.corrcoef(yl.T)
    print(f"RESULT {len(fr)} trusted frames; label correlation matrix:")
    for a in range(P):
        print(f"RESULT   {NAMES[a]:18s} " + " ".join(f"{C[a, b]:+.2f}" for b in range(P)))
    run(fr, feat, lab, single=False); run(fr, feat, lab, single=True)
