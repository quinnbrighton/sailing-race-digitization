"""Can DINO features tell the boat's PARTS apart -- hull, mast, main, jib?

The foreground probe works (held-out mask IoU 0.813 against SAM) but a boundary
is not what the fit is short of. What it is short of is part identity: the
mainsail and the jib are currently scored as one merged sail region, which is
why the jib can settle onto the main and why tuning the rig kept failing. A
mask that said "this is jib cloth, not main" would be worth more than a sharper
outline.

So this asks the part question directly, with the same cheap instrument: a
multinomial linear probe on DINOv3 patch features, no fine-tuning.

Labels come from the mesh part raster, which is a guide, not truth -- but the
same argument that licensed the leech-versus-luff classification applies here
and not to edge placement. The parts are far apart and differently textured, so
a few pixels of mesh error does not change which part a pixel belongs to;
positions would be corrupted by it, class labels are not. Pixels near a part
boundary are dropped for exactly that reason.
"""
from __future__ import annotations

import argparse
import pickle

import cv2
import numpy as np
import torch

import csm_data as CD
import fit_mesh_to_mask as FM
from dino_fg import features, load

NAMES = ["background", "hull", "mast", "mainsail", "jib"]
PARTS = {0: 1, 1: 2, 2: 3, 3: 4, 4: 1}      # raster part id -> our class
ERODE = 2                                    # px dropped at part boundaries


def part_label(r):
    img = r["b"]["img"]
    h, w = img.shape[:2]
    canon, cm, pm = CD.rasterise_canonical(r["p"], (h, w))
    obs = r["b"]["boat"] & ~r["ig"]
    lab = np.zeros((h, w), np.int8)           # background
    for pid, cls in PARTS.items():
        m = (pm == pid) & cm & obs
        if m.sum() < 20:
            continue
        lab[m] = cls
    # Drop a couple of pixels either side of every part boundary: that is
    # where mesh error actually changes the answer. But NOT for a part thinner
    # than the kernel -- the mast is 1-2 px wide, so dilate-minus-erode
    # deleted it entirely and left 9 training pixels and an IoU of 0.000,
    # which looked like a failure of the features rather than of the labels.
    ign = np.zeros((h, w), bool)
    for cls in range(1, len(NAMES)):
        m = (lab == cls).astype(np.uint8)
        if m.sum() == 0:
            continue
        k = np.ones((2 * ERODE + 1,) * 2, np.uint8)
        er = cv2.erode(m, k).astype(bool)
        if er.sum() < 0.15 * m.sum():
            continue                     # too thin to erode: keep it whole
        ign |= (cv2.dilate(m, k).astype(bool) & ~er)
    lab[ign] = -1
    # background far from the boat is uninformative; keep a collar only
    far = ~cv2.dilate(obs.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
    lab[far & (lab == 0)] = -1
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--cls", default="cfj")
    ap.add_argument("--long", type=int, default=896)
    ap.add_argument("--min-px", type=int, default=40)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-view", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--vis", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    FM.set_class(a.cls)
    CD.set_class(a.cls)
    rows = pickle.load(open(a.rows, "rb"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = load(dev)

    keep = []
    for n, r in enumerate(rows):
        obs = r["b"]["boat"] & ~r["ig"]
        if obs.sum() < 200:
            continue
        xs = np.nonzero(obs.any(0))[0]
        if xs.max() - xs.min() < a.min_px:
            continue
        keep.append(n)
    wins = sorted({int(rows[n]["b"].get("win", -1)) for n in keep})
    test_w = set(np.random.default_rng(a.seed).permutation(wins)[a.fold::a.folds].tolist())
    rng = np.random.default_rng(a.seed)

    F, L, isva = [], [], []
    for n in keep:
        r = rows[n]
        lab = part_label(r)
        fm = features(net, r["b"]["img"], a.long, dev)
        F.append(fm); L.append(lab)
        isva.append(int(r["b"].get("win", -1)) in test_w)
    print(f"{len(F)} views, {sum(isva)} held out "
          f"({len(test_w)} of {len(wins)} windows)")

    Xs, Ys = [], []
    for fm, lab, v in zip(F, L, isva):
        if v:
            continue
        ok = np.nonzero(lab.ravel() >= 0)[0]
        if not len(ok):
            continue
        k = min(a.per_view, len(ok))
        idx = rng.choice(ok, k, replace=False)
        f2 = fm.reshape(-1, fm.shape[-1])[torch.from_numpy(idx).to(dev)]
        Xs.append(f2)
        Ys.append(torch.from_numpy(lab.ravel()[idx].astype(np.int64)).to(dev))
    X = torch.cat(Xs); Y = torch.cat(Ys)
    X = X / X.norm(dim=1, keepdim=True).clamp(min=1e-6)
    cnt = torch.bincount(Y, minlength=len(NAMES)).float()
    print("  training pixels " + "  ".join(f"{n}={int(c):,}"
                                           for n, c in zip(NAMES, cnt)))
    w = (1.0 / cnt.clamp(min=1).sqrt()); w = w / w.mean()

    lin = torch.nn.Linear(X.shape[1], len(NAMES)).to(dev)
    opt = torch.optim.AdamW(lin.parameters(), lr=3e-3, weight_decay=1e-3)
    for _ in range(a.epochs):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lin(X), Y, weight=w)
        loss.backward(); opt.step()
    print(f"  probe loss {float(loss):.4f}")

    C = np.zeros((len(NAMES), len(NAMES)), np.int64)
    for fm, lab, v in zip(F, L, isva):
        if not v:
            continue
        ok = lab >= 0
        if not ok.any():
            continue
        f2 = fm.reshape(-1, fm.shape[-1])
        f2 = f2 / f2.norm(dim=1, keepdim=True).clamp(min=1e-6)
        with torch.no_grad():
            pr = lin(f2).argmax(1).cpu().numpy().reshape(lab.shape)
        t = lab[ok]; p = pr[ok]
        np.add.at(C, (t, p), 1)

    print("\nheld-out confusion (rows = truth, cols = prediction, % of row)")
    print("            " + "".join(f"{n[:9]:>11s}" for n in NAMES))
    for i, n in enumerate(NAMES):
        tot = max(C[i].sum(), 1)
        print(f"  {n:10s}" + "".join(f"{C[i, j]/tot*100:10.1f}%"
                                     for j in range(len(NAMES))))
    print("\nper-class IoU")
    for i, n in enumerate(NAMES):
        inter = C[i, i]
        union = C[i].sum() + C[:, i].sum() - inter
        print(f"  {n:10s} IoU {inter/max(union,1):.3f}   "
              f"recall {inter/max(C[i].sum(),1):.3f}   "
              f"precision {inter/max(C[:, i].sum(),1):.3f}")
    mi, ji = NAMES.index("mainsail"), NAMES.index("jib")
    sub = C[np.ix_([mi, ji], [mi, ji])]
    print(f"\nMAIN vs JIB alone, on pixels truly one of the two: "
          f"accuracy {np.trace(sub)/max(sub.sum(),1)*100:.1f}% "
          f"(chance {max(sub.sum(1))/max(sub.sum(),1)*100:.1f}% by taking the "
          f"larger class)")
    print(f"  main called jib {C[mi, ji]/max(C[mi].sum(),1)*100:.1f}%, "
          f"jib called main {C[ji, mi]/max(C[ji].sum(),1)*100:.1f}%")
    if a.vis:
        cols = []
        pal = np.array([[40, 40, 40], [70, 110, 220], [230, 200, 60],
                        [80, 220, 100], [220, 100, 220]], np.uint8)
        order = [i for i, v in enumerate(isva) if v]
        order.sort(key=lambda i: F[i].shape[0] * F[i].shape[1])
        for i in [order[k] for k in np.linspace(0, len(order) - 1,
                                                min(9, len(order))).astype(int)]:
            fm, lab = F[i], L[i]
            f2 = fm.reshape(-1, fm.shape[-1])
            f2 = f2 / f2.norm(dim=1, keepdim=True).clamp(min=1e-6)
            with torch.no_grad():
                pr = lin(f2).argmax(1).cpu().numpy().reshape(lab.shape)
            r = rows[keep[i]]
            obs = r["b"]["boat"] & ~r["ig"]
            ys, xs = np.nonzero(obs)
            y0, y1 = max(ys.min() - 8, 0), ys.max() + 8
            x0, x1 = max(xs.min() - 8, 0), xs.max() + 8
            raw = r["b"]["img"][y0:y1, x0:x1]
            seg = pal[pr[y0:y1, x0:x1]]
            blend = cv2.addWeighted(raw, 0.5, seg, 0.5, 0)
            f = 240.0 / max(raw.shape[0], 1)
            sz = (int(round(raw.shape[1] * f)), 240)
            cols.append(np.vstack([cv2.resize(raw, sz, interpolation=cv2.INTER_CUBIC),
                                   cv2.resize(blend, sz, interpolation=cv2.INTER_NEAREST)]))
        H = max(c.shape[0] for c in cols)
        W = sum(c.shape[1] + 6 for c in cols)
        sheet = np.full((H + 26, W, 3), 18, np.uint8)
        x = 0
        for c in cols:
            sheet[:c.shape[0], x:x + c.shape[1]] = c
            x += c.shape[1] + 6
        cv2.putText(sheet, "DINOv3 + linear probe, HELD-OUT windows:  blue = "
                    "hull   yellow = mast   green = mainsail   magenta = jib",
                    (8, H + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (205, 205, 205), 1, cv2.LINE_AA)
        cv2.imwrite(a.vis, sheet)
        print(f"wrote {a.vis} {sheet.shape}")
    if a.out:
        torch.save({"w": lin.state_dict(), "names": NAMES, "long": a.long,
                    "test_w": sorted(test_w)}, a.out)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
