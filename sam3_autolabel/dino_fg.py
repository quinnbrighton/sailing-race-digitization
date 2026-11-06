"""A DINOv3 foreground probe, to gate the leech edge search.

The 15x15 intensity classifier localises the leech well through the middle of
the sail (0.25-0.67 px off the true edge) and fails at both ends, where its
leech probability collapses to 0.05-0.07. It fails there because a 15x15 window
of white cloth beside white water is genuinely ambiguous -- the evidence it
needs is not inside the window.

DINO features are the right tool for that specific job. They are computed with
global attention, so a patch "knows" it belongs to a boat rather than to the
water, which is exactly the foreground/background call the gate needs -- and it
is a different question from the one DINO lost at before: appearance-based
CORRESPONDENCE on the hull went nowhere (position-only beat DINOv3 there), but
figuring out which side of a boundary is boat is what these features are good
at.

Labels come from SAM's observed instance mask, NOT from the mesh. That matters:
the whole reason the leech work was re-scored was that the mesh is a guide, so a
gate trained on mesh silhouettes would inherit the error it is meant to correct.

The division of labour is the same one that has held three times now: DINO says
WHICH side is the boat, the intensity derivative says WHERE the edge is. Each
is used only for what it can do.
"""
from __future__ import annotations

import argparse
import pickle

import cv2
import numpy as np
import torch

MODEL = "facebook/dinov3-vits16-pretrain-lvd1689m"
PATCH = 16
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load(dev):
    from transformers import AutoModel
    net = AutoModel.from_pretrained(MODEL).to(dev).eval()
    return net


def features(net, img_bgr, long, dev):
    """Patch features upsampled to the crop's own pixel grid: (H, W, D)."""
    rgb = img_bgr[:, :, ::-1]
    h, w = rgb.shape[:2]
    f = long / max(h, w)
    hh = max(int(round(h * f / PATCH)), 2) * PATCH
    ww = max(int(round(w * f / PATCH)), 2) * PATCH
    r = cv2.resize(rgb, (ww, hh), interpolation=cv2.INTER_CUBIC)
    x = torch.from_numpy(r.copy()).permute(2, 0, 1)[None].float() / 255.0
    x = ((x - MEAN) / STD).to(dev)
    with torch.no_grad():
        o = net(pixel_values=x).last_hidden_state
    hp, wp = hh // PATCH, ww // PATCH
    tok = o[:, -hp * wp:, :]                     # drop CLS / register tokens
    fm = tok.reshape(1, hp, wp, -1).permute(0, 3, 1, 2)
    fm = torch.nn.functional.interpolate(fm, size=(h, w), mode="bilinear",
                                         align_corners=False)
    return fm[0].permute(1, 2, 0).contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--long", type=int, default=896)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--per-view", type=int, default=1500,
                    help="pixels sampled per view for the probe")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cache = pickle.load(open(a.cache, "rb"))
    net = load(dev)
    wins = sorted({c["win"] for c in cache})
    test_w = set(np.random.default_rng(a.seed).permutation(wins)[a.fold::a.folds].tolist())
    rng = np.random.default_rng(a.seed)

    feats, Xtr, Ytr = [], [], []
    for c in cache:
        fm = features(net, c["img"], a.long, dev)
        feats.append(fm)
        if c["win"] in test_w:
            continue
        y = torch.from_numpy(c["obs"].astype(np.float32)).to(dev)
        n = fm.shape[0] * fm.shape[1]
        k = min(a.per_view, n)
        idx = torch.from_numpy(rng.choice(n, k, replace=False)).to(dev)
        Xtr.append(fm.reshape(n, -1)[idx])
        Ytr.append(y.reshape(n)[idx])
    X = torch.cat(Xtr); Y = torch.cat(Ytr)
    X = X / X.norm(dim=1, keepdim=True).clamp(min=1e-6)
    print(f"probe trains on {len(X):,} pixels from "
          f"{len([c for c in cache if c['win'] not in test_w])} views; "
          f"{float(Y.mean())*100:.0f}% foreground")

    lin = torch.nn.Linear(X.shape[1], 1).to(dev)
    opt = torch.optim.AdamW(lin.parameters(), lr=3e-3, weight_decay=1e-3)
    for ep in range(a.epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            lin(X)[:, 0], Y)
        loss.backward(); opt.step()
    print(f"probe final loss {float(loss):.4f}")

    # Held-out pixel accuracy and AUC on the foreground call itself.
    accs, aucs = [], []
    out = []
    for c, fm in zip(cache, feats):
        n = fm.shape[0] * fm.shape[1]
        f2 = fm.reshape(n, -1)
        f2 = f2 / f2.norm(dim=1, keepdim=True).clamp(min=1e-6)
        with torch.no_grad():
            p = torch.sigmoid(lin(f2)[:, 0]).reshape(fm.shape[0], fm.shape[1])
        pm = p.cpu().numpy().astype(np.float32)
        out.append(pm)
        if c["win"] in test_w:
            y = c["obs"].ravel()
            pr = pm.ravel()
            accs.append(float(((pr > 0.5) == y).mean()))
            pos, neg = pr[y], pr[~y]
            if len(pos) and len(neg):
                s = rng.choice(len(pos), min(2000, len(pos)))
                t = rng.choice(len(neg), min(2000, len(neg)))
                aucs.append(float((pos[s][:, None] > neg[t][None]).mean()))
    print(f"held-out foreground: pixel accuracy {np.mean(accs):.3f}, "
          f"AUC {np.mean(aucs):.3f}")
    pickle.dump(dict(prob=out, fold=a.fold, long=a.long,
                     test_w=sorted(test_w)), open(a.out, "wb"))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
