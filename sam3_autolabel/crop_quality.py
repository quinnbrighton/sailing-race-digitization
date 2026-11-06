"""Label-free quality score for every crop, from the trained representation, to decide which crops to drop.

atyp   : distance from the crop's mean boat embedding (SAM-masked tokens) to its 10 nearest crops in OTHER tracks
         (racks, dock close-ups, fused multi-boat crops have no close neighbours)
layout : mean |height of each region on this boat - that region's fleet height| under one 8-region clustering of
         boat tokens (a scrambled part layout = not a normal boat view)
track  : best fraction of tokens surviving forward-backward flow to an adjacent frame of the same track (cached
         flows); low = identity switch, occlusion or no usable neighbour. NaN for single-frame tracks.
Each score is turned into a percentile; badness = max of the three percentiles. Writes crops224_quality.npz and a
gallery of the worst crops, plus a strip at a few badness levels so a threshold can be chosen by eye.
"""
from __future__ import annotations
import argparse, os, pickle, collections
os.environ.setdefault("XFORMERS_DISABLED", "1")
import cv2, numpy as np, torch
from scipy.cluster.vq import kmeans2
ap = argparse.ArgumentParser()
ap.add_argument("--crops", required=True); ap.add_argument("--keys", required=True); ap.add_argument("--ckpt", required=True)
ap.add_argument("--flow-cache", default=""); ap.add_argument("--out", required=True); ap.add_argument("--gallery", required=True)
a = ap.parse_args(); dev = "cuda"; P = 14; S = 224; G = 16
X = np.load(a.crops, mmap_mode="r"); keys = pickle.load(open(a.keys, "rb")); N = len(X)
MK = np.load(a.crops.replace(".npy", "_masks.npy"), mmap_mode="r"); SZ = np.load(a.crops.replace(".npy", "_sizes.npy"))
track = [(k[0], k[2]) for k in keys]; tid = {t: n for n, t in enumerate(sorted(set(track)))}; T_ = np.array([tid[t] for t in track])
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", source="github", verbose=False).to(dev).eval()
m.load_state_dict(torch.load(a.ckpt, map_location=dev)["teacher"])
def tmask(i):
    mm = np.unpackbits(MK[i])[:224*224].reshape(224, 224).astype(np.float32)
    return cv2.resize(mm, (G, G), interpolation=cv2.INTER_AREA) >= 0.25
F = np.zeros((N, G*G, 384), np.float16); M = np.zeros((N, G*G), bool)
with torch.no_grad():
    for s in range(0, N, 128):
        idx = range(s, min(N, s+128))
        x = torch.from_numpy(np.ascontiguousarray(np.stack([X[i] for i in idx])[..., ::-1])).to(dev).permute(0, 3, 1, 2).float()/255.0
        with torch.autocast("cuda"): f = m.forward_features((x-mean)/std)["x_norm_patchtokens"]
        F[s:s+len(idx)] = torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy().astype(np.float16)
        for i in idx: M[i] = tmask(i).ravel()
print("features done", flush=True)
# 1. atypicality
E = np.stack([F[i][M[i]].astype(np.float32).mean(0) if M[i].sum() >= 3 else F[i].astype(np.float32).mean(0) for i in range(N)])
E /= np.linalg.norm(E, axis=1, keepdims=True); Et = torch.from_numpy(E).to(dev); Tt = torch.from_numpy(T_).to(dev); atyp = np.zeros(N)
for s in range(0, N, 1024):
    sim = Et[s:s+1024] @ Et.T; sim[Tt[s:s+1024, None] == Tt[None, :]] = -9
    atyp[s:s+1024] = (1 - sim.topk(10, dim=1).values.mean(1)).cpu().numpy()
# 2. layout error
rng = np.random.default_rng(0); fit = rng.choice(N, 600, replace=False)
A = np.concatenate([F[i][M[i]].astype(np.float32) for i in fit]); mu = A.mean(0); c, _ = kmeans2(A-mu, 8, seed=0, minit="++")
def regions(i):
    l = ((F[i].astype(np.float32)-mu)[:, None]-c[None]).__pow__(2).sum(-1).argmin(1).reshape(G, G); mk = M[i].reshape(G, G)
    rows = np.nonzero(mk.any(1))[0]
    if len(rows) < 3: return None
    top, bot = rows.min(), rows.max(); out = {}
    for j in range(8):
        sel = (l == j) & mk
        if sel.sum() >= 2: out[j] = np.mean((np.nonzero(sel)[0]-top)/max(bot-top, 1))
    return out
R = [regions(i) for i in range(N)]
fleet = np.array([np.median([r[j] for r in R if r and j in r]) for j in range(8)])
layout = np.array([np.mean([abs(h-fleet[j]) for j, h in r.items()]) if r else 1.0 for r in R])
# 3. track consistency from cached flows
trk = np.full(N, np.nan)
if a.flow_cache and os.path.exists(a.flow_cache):
    FL = np.load(a.flow_cache, mmap_mode="r"); by = collections.defaultdict(list)
    for i, t in enumerate(track): by[t].append(i)
    pairs = [(t_[q], t_[q+1]) for t_ in [sorted(v, key=lambda q: keys[q][1]) for v in by.values() if len(v) > 1] for q in range(len(t_)-1)]
    def samp(f, x, y): return cv2.remap(f, x.astype(np.float32).reshape(1, -1), y.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0]
    for h, (i, j) in enumerate(pairs):
        for (u, v, d) in ((i, j, 0), (j, i, 1)):
            mk = M[u].reshape(G, G); ys, xs = np.nonzero(mk)
            if len(ys) == 0: continue
            x = (xs+0.5)*P; y = (ys+0.5)*P; fab = FL[h, d].astype(np.float32); fba = FL[h, 1-d].astype(np.float32)
            dd = samp(fab, x, y); xb = x+dd[:, 0]; yb = y+dd[:, 1]; bk = samp(fba, np.clip(xb, 0, 223), np.clip(yb, 0, 223))
            ok = (np.hypot(xb+bk[:, 0]-x, yb+bk[:, 1]-y) < 2.0).mean()
            trk[u] = ok if np.isnan(trk[u]) else max(trk[u], ok)
def pct(v, bad_high=True):
    v = np.where(np.isnan(v), np.nanmedian(v), v); r = v.argsort().argsort()/(len(v)-1); return r if bad_high else 1-r
bad = np.maximum.reduce([pct(atyp), pct(layout), pct(trk, bad_high=False)])
np.savez(a.out, atyp=atyp, layout=layout, track=trk, bad=bad)
for q in (0.99, 0.97, 0.95, 0.90):
    print(f"badness >= {q}: {(bad >= q).sum()} crops", flush=True)
# gallery: worst 48 by badness, then 4 strips sampled at badness levels
order = np.argsort(-bad); T = 112
def tile(i):
    im = cv2.resize(np.ascontiguousarray(X[i]), (T, T)); why = ["atyp", "layout", "track"][int(np.argmax([pct(atyp)[i], pct(layout)[i], pct(trk, False)[i]]))]
    cv2.putText(im, f"{bad[i]:.3f} {why}", (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA); return im
worst = [np.hstack([tile(i) for i in order[r*12:(r+1)*12]]) for r in range(4)]
levels = []
for lo, hi in ((0.97, 0.99), (0.93, 0.97), (0.88, 0.93), (0.5, 0.6)):
    cand = np.nonzero((bad >= lo) & (bad < hi))[0]; sel = rng.choice(cand, min(12, len(cand)), replace=False)
    r_ = np.hstack([tile(i) for i in sel]); cv2.putText(r_, f"badness {lo}-{hi}", (2, T-4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1); levels.append(r_)
cv2.imwrite(a.gallery, np.vstack(worst + [np.full((8, worst[0].shape[1], 3), 255, np.uint8)] + levels)); print(f"wrote {a.gallery}")
