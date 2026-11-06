"""Do the same points on a boat align in feature space across frames of a track?

Label-free. For a fixed set of adjacent-frame pairs from many tracks: flow (forward-backward checked) says where
each token of frame A went in frame B. A checkpoint's features match each such token to its nearest neighbour
among frame B's tokens. Score: fraction of matches within one token (14 px) of the flow target, and the median
pixel error. A feature that encodes "which part of the boat" lands near the target; one that encodes only
"boat vs water" lands anywhere on the boat (random-on-boat baseline printed from shuffled targets).
"""
from __future__ import annotations
import argparse, os, pickle, collections, sys
os.environ.setdefault("XFORMERS_DISABLED", "1")
import cv2, numpy as np, torch
ap = argparse.ArgumentParser()
ap.add_argument("--crops", required=True); ap.add_argument("--keys", required=True)
ap.add_argument("--ckpt", action="append", default=[]); ap.add_argument("--pairs", type=int, default=200)
ap.add_argument("--up", type=int, default=2)
ap.add_argument("--hmax", type=float, default=0, help="only boats at most this tall on screen (px), from crops224_sizes.npy")
ap.add_argument("--ratio-max", type=float, default=0, help="only tracks whose crops are bow/stern-on: hull width / boat height below this (crops224_hullratio.npy)")
ap.add_argument("--aspect-min", type=float, default=0, help="only boats whose on-screen mask is at least this many times taller than wide (an upright sail; excludes motorboats)")
ap.add_argument("--degrade", type=float, default=1, help="shrink each crop by this factor and blow it back up (simulated distance)"); ap.add_argument("--viz", default=""); ap.add_argument("--jitter", action="store_true", help="give frame B a random similarity transform (scale 0.6-1, shift, mirror) and carry the flow targets through it, so absolute crop position carries no information")
ap.add_argument("--parts", type=int, default=8, help="k for the part-consistency score")
ap.add_argument("--gap", type=int, default=1, help="frames apart in track order (harder as it grows)")
a = ap.parse_args(); dev = "cuda"; P = 14; S = 224
X0 = np.load(a.crops, mmap_mode="r"); SZ = np.load(a.crops.replace(".npy", "_sizes.npy"))
class _Deg:
    def __getitem__(self, i):
        im = np.ascontiguousarray(X0[i])
        if a.degrade > 1:
            s_ = max(8, int(round(224/a.degrade))); im = cv2.resize(cv2.resize(im, (s_, s_), interpolation=cv2.INTER_AREA), (224, 224), interpolation=cv2.INTER_LINEAR)
        return im
    def __len__(self): return len(X0)
X = _Deg(); keys = pickle.load(open(a.keys, "rb"))
by = collections.defaultdict(list)
for i, k in enumerate(keys): by[(k[0], k[2])].append(i)   # keys = (window, frame, object); track = (window, object)
rng = np.random.default_rng(0); tracks = sorted(t for t, v in by.items() if len(v) >= 2); rng.shuffle(tracks)
pairs = []
if a.hmax: tracks = [t for t in tracks if SZ[by[t], 0].max() <= a.hmax]
if a.aspect_min: tracks = [t for t in tracks if (SZ[by[t], 0] >= a.aspect_min*SZ[by[t], 1]).all()]
if a.ratio_max:
    HR = np.load(a.crops.replace(".npy", "_hullratio.npy")); tracks = [t for t in tracks if np.nanmedian(HR[by[t]]) < a.ratio_max and np.nanmedian(HR[by[t]]) >= 0.18]
for t in tracks[:a.pairs]:
    ids = sorted(by[t], key=lambda q: keys[q][1])
    if len(ids) <= a.gap: continue
    p = int(rng.integers(0, len(ids)-a.gap)); pairs.append((ids[p], ids[p+a.gap]))
Su = S*a.up; G = Su//P
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
def flow_targets(A, B):
    """(G*G,2) pixel position in B (at 224 scale) of each token centre of A, nan where flow fails the fb check."""
    ga, gb = cv2.cvtColor(A, cv2.COLOR_BGR2GRAY), cv2.cvtColor(B, cv2.COLOR_BGR2GRAY)
    fab = dis.calc(ga, gb, None); fba = dis.calc(gb, ga, None)
    c = (np.arange(G)+0.5)*P/a.up; cy, cx = np.meshgrid(c, c, indexing="ij"); cx = cx.ravel(); cy = cy.ravel()
    def samp(f, x, y): return cv2.remap(f, x.astype(np.float32).reshape(1, -1), y.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0]
    d = samp(fab, cx, cy); xb = cx+d[:, 0]; yb = cy+d[:, 1]
    back = samp(fba, np.clip(xb, 0, S-1), np.clip(yb, 0, S-1)); err = np.hypot(xb+back[:, 0]-cx, yb+back[:, 1]-cy)
    ok = (err < 2.0) & (xb >= 0) & (xb < S) & (yb >= 0) & (yb < S) & (np.hypot(d[:, 0], d[:, 1]) > 0.0)
    out = np.stack([xb, yb], 1); out[~ok] = np.nan; return out
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
def backbone(path):
    if path.startswith("concat:"):
        m1 = backbone("stock"); m2 = backbone(path[7:]); return ("concat", m1, m2)
    m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", source="github", verbose=False).to(dev).eval()
    if path != "stock": m.load_state_dict(torch.load(path, map_location=dev)["teacher"])
    return m
@torch.no_grad()
def toks(m, img):
    if isinstance(m, tuple): return torch.nn.functional.normalize(torch.cat([toks(m[1], img), toks(m[2], img)], -1), dim=-1)
    x = cv2.resize(img, (Su, Su), interpolation=cv2.INTER_CUBIC)
    t = torch.from_numpy(x[:, :, ::-1].copy()).to(dev).permute(2, 0, 1).float().unsqueeze(0)/255.0
    return torch.nn.functional.normalize(m.forward_features((t-mean)/std)["x_norm_patchtokens"][0].float(), dim=-1)
# flow targets once; water is excluded by the fb check only partially, so also drop tokens whose flow equals the
# dominant (camera) motion of the frame -- the boat moves relative to the water in these crops because crops are
# re-centred on the boat each frame: the boat is near-static in crop coordinates and the water streams past.
print(f"{len(pairs)} adjacent-frame pairs from {len(pairs)} tracks", flush=True)
data = []
c = (np.arange(G)+0.5)*P/a.up; cy, cx = np.meshgrid(c, c, indexing="ij"); cen = np.stack([cx.ravel(), cy.ravel()], 1)
for i, j in pairs:
    A = np.ascontiguousarray(X[i]); B = np.ascontiguousarray(X[j]); tg = flow_targets(A, B)
    ok = ~np.isnan(tg[:, 0])
    if a.jitter:
        sc = rng.uniform(0.6, 1.0); fl = rng.random() < 0.5; ang = 0.0
        tx, ty = rng.uniform(-0.25, 0.25)*S, rng.uniform(-0.25, 0.25)*S
        M = np.array([[sc*(-1 if fl else 1), 0, 0], [0, sc, 0]], np.float64)
        M[:, 2] = np.array([S/2, S/2]) - M[:, :2] @ np.array([S/2, S/2]) + np.array([tx, ty])
        B = cv2.warpAffine(B, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        tg = np.where(np.isnan(tg), np.nan, tg @ M[:, :2].T + M[:, 2]); ok &= (tg[:, 0] >= 0) & (tg[:, 0] < S) & (tg[:, 1] >= 0) & (tg[:, 1] < S)
    if ok.sum() < 20: continue
    data.append((A, B, tg, ok))
print(f"{len(data)} pairs with >=20 flow-verified tokens; mean verified {np.mean([d[3].mean() for d in data]):.2f}", flush=True)
# position-only baseline: every point predicted to stay at its own crop coordinates. Crops are re-centred on the
# boat each frame, so a feature that only encodes "where in the crop" would score this well without seeing anything.
idh = [(np.hypot(*(cen-tg).T)[ok] <= P).mean() for A, B, tg, ok in data]; ide = [np.median(np.hypot(*(cen-tg).T)[ok]) for A, B, tg, ok in data]
print(f"{'position-only (same crop xy)':28s} within-1-token {np.mean(idh):.3f}   median px err {np.median(ide):.1f}", flush=True)
cks = [("stock", "stock")] + [cc.split("=", 1) for cc in a.ckpt]
viz_rows = []
for lab, path in cks:
    m = backbone(path); hits = []; errs = []; sh_hits = []; FA = []; FB = []; MT = []
    for n, (A, B, tg, ok) in enumerate(data):
        fa, fb = toks(m, A), toks(m, B); sim = fa @ fb.T; nn_ = sim.argmax(1).cpu().numpy()
        # flow target token in B for each verified token of A, for the part-consistency score
        tgi = np.clip((tg[ok]*a.up/P).astype(int), 0, G-1); FA.append(fa[ok].cpu().numpy()); FB.append(fb[tgi[:, 1]*G+tgi[:, 0]].cpu().numpy())
        pred = cen[nn_]; e = np.hypot(*(pred-tg).T)[ok]
        hits.append((e <= P).mean()); errs.append(np.median(e))
        # shuffled control: random assignment among the flow-verified tokens of B's boat region
        perm = rng.permutation(np.where(ok)[0]); e2 = np.hypot(*(cen[perm]-tg[ok]).T); sh_hits.append((e2 <= P).mean())
        if a.viz and n == 0:
            canvas = np.hstack([A, B]).copy(); idx = np.where(ok)[0]; r2 = np.random.default_rng(1)
            for t in r2.choice(idx, min(30, len(idx)), replace=False):
                p0 = (int(cen[t, 0]), int(cen[t, 1])); p1 = (S+int(pred[t, 0]), int(pred[t, 1])); good = np.hypot(*(pred[t]-tg[t])) <= P
                cv2.line(canvas, p0, p1, (60, 220, 60) if good else (40, 40, 230), 1, cv2.LINE_AA)
            canvas = cv2.resize(canvas, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            cv2.putText(canvas, f"{lab}: feature NN matches, green = within 1 token of flow", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            viz_rows.append(canvas)
    # part consistency: one k-means over all matched boat tokens of this checkpoint; does a physical point keep its
    # part label from frame A to frame B? Cohen's kappa so that one giant cluster scores 0, not 1.
    from scipy.cluster.vq import kmeans2
    A_ = np.concatenate(FA); B_ = np.concatenate(FB); mu = A_.mean(0)
    c_, la = kmeans2(np.concatenate([A_, B_])-mu, a.parts, seed=0, minit="++"); la_a, la_b = la[:len(A_)], la[len(A_):]
    agree = (la_a == la_b).mean(); pa = np.bincount(la_a, minlength=a.parts)/len(la_a); pb = np.bincount(la_b, minlength=a.parts)/len(la_b)
    chance = float((pa*pb).sum()); kappa = (agree-chance)/(1-chance)
    print(f"{lab:28s} within-1-token {np.mean(hits):.3f}  (shuffled-on-boat {np.mean(sh_hits):.3f})   median px err {np.median(errs):.1f}   "
          f"part-label kept {agree:.3f} (chance {chance:.3f}, kappa {kappa:.3f})", flush=True)
    # sharpness: mean cosine DISSIMILARITY between 4-neighbour tokens inside the boat region (flow-verified tokens' bbox)
    sh = []
    for (A, B, tg, ok) in data[:80]:
        fa = toks(m, A).reshape(G, G, -1); d1 = 1 - (fa[1:] * fa[:-1]).sum(-1); d2 = 1 - (fa[:, 1:] * fa[:, :-1]).sum(-1)
        sh.append(float(torch.cat([d1.flatten(), d2.flatten()]).mean()))
    print(f"{'':28s} sharpness (mean neighbour-token dissimilarity) {np.mean(sh):.4f}", flush=True)
    del m; torch.cuda.empty_cache()
if a.viz: cv2.imwrite(a.viz, np.vstack(viz_rows)); print(f"wrote {a.viz}")
