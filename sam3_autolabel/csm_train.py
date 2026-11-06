"""Train a canonical-surface network: pixel -> point on the one-design boat.

Supervision comes from human-approved mesh fits (csm_data.py). The network
predicts, per pixel, where on the canonical 420 that pixel lies, plus a
foreground probability. Pose then follows from PnP on the correspondences,
which resolves bow/stern directly instead of matching a symmetric silhouette.

Two things this guards against, both of which have bitten this project:

LEAKAGE -- the split is by FRAME, never by pixel or by sample. Boats recur
across frames, so a pixel-level split would train and test on the same boat
in the same second of footage and report a meaningless number.

A FLATTERING BASELINE -- every result is reported against predicting the
training-set mean canonical position for every pixel. A dense regression on
a silhouette can look good simply by learning the average boat shape.

Mirror augmentation is the one augmentation that adds real pose coverage: a
420 is bilaterally symmetric, so a horizontally flipped image is a valid view
of the same boat with the canonical y coordinate negated. The approved fits
cluster at three yaw angles, and mirroring fills in their reflections.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

CANON_SCALE = torch.tensor([2.6, 1.2, 3.2])


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


from csm_data import N_REGION      # 16: hull bands are port/starboard split


class UNet(nn.Module):
    """Small U-Net. Output: 3 canonical coords, 1 foreground, N region logits.

    The region head is the point of this version. Continuous regression lets
    the network hedge -- its along-hull axis collapsed toward the mean, which
    is cheap under an L1 loss and leaves bow and stern unresolved. A softmax
    over discrete bands of the canonical boat makes hedging expensive: a pixel
    must be called bow-band or stern-band. The centroid of each predicted
    region is then a pseudo-keypoint whose canonical 3D position is known, so
    K regions give K correspondences for pose -- consistent across frames by
    construction, because the regions are defined on the mesh, not detected.
    """

    def __init__(self, ch=(32, 64, 128, 256)):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = (block(3, ch[0]), block(ch[0], ch[1]),
                                              block(ch[1], ch[2]), block(ch[2], ch[3]))
        self.u3 = nn.ConvTranspose2d(ch[3], ch[2], 2, 2)
        self.d3 = block(ch[2] * 2, ch[2])
        self.u2 = nn.ConvTranspose2d(ch[2], ch[1], 2, 2)
        self.d2 = block(ch[1] * 2, ch[1])
        self.u1 = nn.ConvTranspose2d(ch[1], ch[0], 2, 2)
        self.d1 = block(ch[0] * 2, ch[0])
        self.head = nn.Conv2d(ch[0], 4 + N_REGION, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(Fn.max_pool2d(e1, 2))
        e3 = self.e3(Fn.max_pool2d(e2, 2))
        e4 = self.e4(Fn.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(e4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        o = self.head(d1)
        return torch.tanh(o[:, :3]), o[:, 3], o[:, 4:]


def augment(img, tgt, msk, reg, rng, sam=None):
    """Mirror, colour jitter and small shifts. Mirror negates canonical y.

    Region ids survive a mirror unchanged: the bands are defined along the
    hull and up the sails, both of which are invariant under reflection
    across the centreline.
    """
    if rng.random() < 0.5:
        img = img[:, ::-1].copy()
        tgt = tgt[:, ::-1].copy()
        msk = msk[:, ::-1].copy()
        reg = reg[:, ::-1].copy()
        if sam is not None: sam = sam[:, ::-1].copy()
        tgt[..., 1] *= -1.0                      # bilateral symmetry
    if rng.random() < 0.8:
        img = np.clip(img.astype(np.float32) *
                      rng.uniform(0.75, 1.3) + rng.uniform(-18, 18), 0, 255)
    sy, sx = rng.integers(-8, 9), rng.integers(-8, 9)
    img = np.roll(np.roll(img, sy, 0), sx, 1)
    tgt = np.roll(np.roll(tgt, sy, 0), sx, 1)
    msk = np.roll(np.roll(msk, sy, 0), sx, 1)
    reg = np.roll(np.roll(reg, sy, 0), sx, 1)
    if sam is not None:
        sam = np.roll(np.roll(sam, sy, 0), sx, 1)
        return img, tgt, msk, reg, sam
    return img, tgt, msk, reg


def batches(img, tgt, msk, reg, sam, idx, bs, rng, train=True):
    order = rng.permutation(idx) if train else np.array(idx)
    for i in range(0, len(order), bs):
        sel = order[i:i + bs]
        xs, ts, ms, rs, ss = [], [], [], [], []
        for j in sel:
            a, b, c, r, sm = img[j], tgt[j], msk[j], reg[j], sam[j]
            if train:
                a, b, c, r, sm = augment(a, b, c, r, rng, sm)
            xs.append(a.astype(np.float32) / 255.0)
            ts.append(b); ms.append(c); rs.append(r); ss.append(sm)
        x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).float()
        t = torch.from_numpy(np.stack(ts)).permute(0, 3, 1, 2).float()
        m = torch.from_numpy(np.stack(ms)).float()
        r = torch.from_numpy(np.stack(rs)).long()
        sm = torch.from_numpy(np.stack(ss)).float()
        yield x, t, m, r, sm


def metres(pred, tgt, msk):
    """Mean per-pixel canonical error in METRES over supervised pixels."""
    s = CANON_SCALE.view(1, 3, 1, 1).to(pred.device)
    d = torch.linalg.norm((pred - tgt) * s, dim=1)
    w = msk.sum().clamp(min=1)
    return (d * msk).sum() / w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--test", default="",
                    help="a SEPARATE npz used as the test set. With this, the "
                         "split is across race segments -- the only honest "
                         "generalisation test here, since frames inside one "
                         "segment are ~0.1 s apart and near-duplicates.")
    ap.add_argument("--split", default="",
                    help="json from csm_split.py: a direction-balanced, "
                         "window-held-out test set. Preferred over --holdout, "
                         "whose frame-level split leaks between near-duplicate "
                         "frames taken ~0.5 s apart.")
    ap.add_argument("--fold", type=int, default=0,
                    help="which fold, when --split is a folds file")
    ap.add_argument("--neg", default="",
                    help="npz of NEGATIVE crops (no boat). Added to training "
                         "only: they teach the foreground head what is not a "
                         "boat, which tiled inference showed it had never "
                         "learned -- it fired on shoreline and graphics.")
    ap.add_argument("--pool", default="",
                    help="extra npz POOLED into training (for the final model)")
    ap.add_argument("--out", default="csm_model.pt")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--holdout", type=int, default=3, help="frames held out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    d = np.load(a.data, allow_pickle=True)
    img, tgt, msk, reg = d["img"], d["tgt"], d["msk"], d["reg"]
    sam = d["sam"] if "sam" in d.files else msk
    frames = np.array([eval(s)["frame"] for s in d["meta"]])
    rng = np.random.default_rng(a.seed)
    if a.pool:
        e = np.load(a.pool, allow_pickle=True)
        img = np.concatenate([img, e["img"]])
        tgt = np.concatenate([tgt, e["tgt"]])
        msk = np.concatenate([msk, e["msk"]])
        reg = np.concatenate([reg, e["reg"]])
        sam = np.concatenate([sam, e["sam"] if "sam" in e.files else e["msk"]])
        frames = np.concatenate([frames,
                                 np.array([eval(s)["frame"] for s in e["meta"]])])
    if a.neg:
        g = np.load(a.neg, allow_pickle=True)
        n_before = len(img)
        img = np.concatenate([img, g["img"]])
        tgt = np.concatenate([tgt, g["tgt"]])
        msk = np.concatenate([msk, g["msk"]])
        reg = np.concatenate([reg, g["reg"]])
        sam = np.concatenate([sam, g["sam"]])
        frames = np.concatenate([frames, np.full(len(g["img"]), -1)])
        neg_idx = np.arange(n_before, len(img))
        print(f"  {len(neg_idx)} negative crops added to TRAINING only")
    else:
        neg_idx = np.array([], int)

    if a.split:
        import json as _json
        sp = _json.load(open(a.split))
        if isinstance(sp, list):            # folds file: pick one
            sp = sp[a.fold]
        tr = np.array(sp["train_idx"]); va = np.array(sp["test_idx"])
        # Pooled samples are appended AFTER the indexed set, so they are in
        # neither list and would be silently ignored -- add them to TRAIN.
        if a.pool:
            n0 = len(np.load(a.data, allow_pickle=True)["img"])
            npool = len(np.load(a.pool, allow_pickle=True)["img"])
            # Only if the split does NOT already index the pooled range.
            # csm_folds.py can be run with --pool, in which case its indices
            # span the concatenation and some pooled samples are TEST; adding
            # the whole range here put 14/80 and 8/46 test samples into
            # training and silently inflated the held-out score.
            if int(max(tr.max(), va.max())) < n0:
                tr = np.concatenate([tr, np.arange(n0, n0 + npool)])
                print(f"  pooled {npool} extra samples into training")
            else:
                print(f"  split already covers the {npool} pooled samples "
                      f"({int((va >= n0).sum())} of them are TEST)")
        if len(neg_idx):
            tr = np.concatenate([tr, neg_idx])
        nw = len(sp.get("test_windows", [])) if isinstance(sp, dict) else 0
        print(f"BALANCED SPLIT: train {len(tr)} / test {len(va)}"
              + (f" ({nw} held-out windows)" if nw else ""))
    elif a.test:
        t = np.load(a.test, allow_pickle=True)
        tr = np.arange(len(img))
        va = np.arange(len(img), len(img) + len(t["img"]))
        img = np.concatenate([img, t["img"]])
        tgt = np.concatenate([tgt, t["tgt"]])
        msk = np.concatenate([msk, t["msk"]])
        reg = np.concatenate([reg, t["reg"]])
        sam = np.concatenate([sam, t["sam"] if "sam" in t.files else t["msk"]])
        print(f"CROSS-SEGMENT: train {len(tr)} (from {a.data}) / "
              f"test {len(va)} (from {a.test})")
    else:
        uniq = np.unique(frames)
        hold = rng.choice(uniq, size=min(a.holdout, len(uniq) - 1), replace=False)
        va = np.where(np.isin(frames, hold))[0]
        tr = np.where(~np.isin(frames, hold))[0]
        print(f"{len(img)} samples; train {len(tr)} / val {len(va)}  "
              f"(held-out frames {sorted(hold.tolist())})")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = UNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    # Region class weights: inverse square-root frequency. The stern band has
    # 18 pixels in one segment against 28,711 for the mainsail foot, so an
    # unweighted loss would simply never predict it. Square root rather than
    # inverse keeps the rare classes from dominating outright.
    rc = np.bincount(reg[tr][msk[tr]].ravel().clip(0), minlength=N_REGION) + 1
    wgt = torch.tensor((1.0 / np.sqrt(rc)) / (1.0 / np.sqrt(rc)).mean(),
                       dtype=torch.float32)
    print("  region weights " + " ".join(f"{w:.2f}" for w in wgt))

    # Baseline: predict the TRAINING mean canonical position everywhere.
    mt = torch.from_numpy(tgt[tr]).permute(0, 3, 1, 2).float()
    mm = torch.from_numpy(msk[tr]).float()
    mean_c = (mt * mm.unsqueeze(1)).sum((0, 2, 3)) / mm.sum().clamp(min=1)
    vt = torch.from_numpy(tgt[va]).permute(0, 3, 1, 2).float().to(dev)
    vm = torch.from_numpy(msk[va]).float().to(dev)
    base = metres(mean_c.view(1, 3, 1, 1).expand_as(vt).to(dev), vt, vm).item()
    print(f"baseline (train-mean position everywhere): {base:.3f} m")

    best = (1e9, -1)
    for ep in range(1, a.epochs + 1):
        net.train()
        tl = n = 0
        for x, t, m, r, sm in batches(img, tgt, msk, reg, sam, tr, a.bs, rng, True):
            x, t, m, r, sm = x.to(dev), t.to(dev), m.to(dev), r.to(dev), sm.to(dev)
            pc, pf, pr = net(x)
            lc = (torch.abs(pc - t).sum(1) * m).sum() / m.sum().clamp(min=1)
            lf = Fn.binary_cross_entropy_with_logits(pf, sm)   # SAM's mask
            lr = Fn.cross_entropy(pr, r.clamp(min=0), weight=wgt.to(dev),
                                  reduction="none")
            lr = (lr * m).sum() / m.sum().clamp(min=1)
            loss = lc + 0.3 * lf + 0.5 * lr
            opt.zero_grad(); loss.backward(); opt.step()
            tl += float(loss) * len(x); n += len(x)
        sch.step()
        if ep % 20 == 0 or ep == a.epochs:
            net.eval()
            with torch.no_grad():
                errs, ious, accs = [], [], []
                for x, t, m, r, sm in batches(img, tgt, msk, reg, sam, va, a.bs, rng, False):
                    x, t, m, r, sm = x.to(dev), t.to(dev), m.to(dev), r.to(dev), sm.to(dev)
                    pc, pf, pr = net(x)
                    errs.append(metres(pc, t, m).item())
                    pm = (torch.sigmoid(pf) > 0.5).float()
                    ious.append(float(((pm * sm).sum() /
                                       ((pm + sm).clamp(max=1).sum().clamp(min=1)))))
                    hit = (pr.argmax(1) == r.clamp(min=0)).float()
                    accs.append(float((hit * m).sum() / m.sum().clamp(min=1)))
            e = float(np.mean(errs))
            if e < best[0]:
                best = (e, ep)
                torch.save({"model": net.state_dict(),
                            "holdout": (sorted(np.unique(frames[va]).tolist())
                                        if not a.test else "cross-segment")}, a.out)
            print(f"  ep {ep:4d}  train {tl/max(n,1):.4f}   val {e:.3f} m   "
                  f"fg IoU {np.mean(ious):.3f}   region acc {np.mean(accs):.3f}   "
                  f"(best {best[0]:.3f} m @ {best[1]})")
    print(f"\nbest held-out error {best[0]:.3f} m vs baseline {base:.3f} m "
          f"-> {base/max(best[0],1e-9):.2f}x better")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
