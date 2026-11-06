"""Embedding maps of FIXED frames at each checkpoint, so change over
training is visible as change in the picture and nothing else.

For a fixed set of crops (one per livery, plus a crowded frame): patch
tokens from each checkpoint's teacher backbone -> PCA to 3 components ->
RGB. The PCA basis is fitted ONCE, on the stock DINOv2 tokens of these same
frames, and reused for every checkpoint, so a colour means the same
direction in feature space in every row. A second strip shows k-means
(k=6, fitted once on stock tokens, assigned per checkpoint) -- if parts are
emerging, regions should sharpen and stabilise down the column.

Rows = checkpoints in training order; columns = the fixed frames.
"""
from __future__ import annotations
import argparse, os, pickle
os.environ.setdefault("XFORMERS_DISABLED", "1")
import cv2, numpy as np, torch
ap = argparse.ArgumentParser()
ap.add_argument("--crops", required=True); ap.add_argument("--keys", required=True)
ap.add_argument("--ckpt", action="append", default=[], help="label=path.pt (teacher weights); 'stock' built in")
ap.add_argument("--frames", default="", help="comma-separated crop indices; default picks across liveries")
ap.add_argument("--up", type=int, default=2); ap.add_argument("--tile", type=int, default=112)
ap.add_argument("--k", type=int, default=6, help="clusters for the fine k-means, fitted on boat tokens only")
ap.add_argument("--shift", type=int, default=1, help="shift-and-interleave factor: run the net at k*k sub-patch offsets and interleave the token maps (k=2 halves the token spacing)"); ap.add_argument("--out", required=True)
a = ap.parse_args(); dev = "cuda"; P = 14
X = np.load(a.crops, mmap_mode="r"); keys = pickle.load(open(a.keys, "rb"))
if a.frames:
    idx = [int(i) for i in a.frames.split(",")]
else:
    # one frame from each of a few known identities, by key
    want = {(8044, 7, 11): "7", (8250, 12, 1): "8", (8208, 7, 1): "9", (8074, 0, 1): "2", (8133, 6, 1): "3"}
    kidx = {tuple(k): i for i, k in enumerate(keys)}
    idx = [kidx[k] for k in want if k in kidx]
    rng = np.random.default_rng(1); idx += [int(i) for i in rng.choice(len(keys), 4, replace=False)]
    idx = idx[:8]
frames = [np.ascontiguousarray(X[i]) for i in idx]
print(f"{len(frames)} fixed frames: {[tuple(keys[i]) for i in idx]}")
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
S = 224*a.up; G0 = S//P; G = G0*a.shift
def backbone(path):
    m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", source="github", verbose=False).to(dev).eval()
    if path != "stock":
        ck = torch.load(path, map_location=dev); m.load_state_dict(ck["teacher"]); 
    return m
@torch.no_grad()
def tokens(m, img):
    """Patch tokens on a (G,G) grid. With --shift k the image is run k*k times, offset by multiples of P/k pixels
    (edge-replicated), and the token maps are interleaved: the receptive field of each token is unchanged, the
    sampling grid is k times finer."""
    x = cv2.resize(img, (S, S), interpolation=cv2.INTER_CUBIC); out = np.zeros((G, G, 384), np.float32)
    pad = P; xp = cv2.copyMakeBorder(x, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    for iy in range(a.shift):
        for ix in range(a.shift):
            oy = int(round(iy*P/a.shift)); ox = int(round(ix*P/a.shift))
            xs = xp[pad-oy:pad-oy+S, pad-ox:pad-ox+S]
            t = torch.from_numpy(xs[:, :, ::-1].copy()).to(dev).permute(2, 0, 1).float().unsqueeze(0)/255.0
            f = m.forward_features((t-mean)/std)["x_norm_patchtokens"][0].float().cpu().numpy().reshape(G0, G0, -1)
            out[iy::a.shift, ix::a.shift] = f
    return out
cks = [("stock", "stock")] + [c.split("=", 1) for c in a.ckpt]
feats = {}
for lab, path in cks:
    m = backbone(path); feats[lab] = [tokens(m, f) for f in frames]; del m; torch.cuda.empty_cache()
    print(f"  {lab}: tokens done", flush=True)
# shared PCA basis + shared k-means from the stock tokens of these frames
ref = np.concatenate([f.reshape(-1, 384) for f in feats["stock"]], 0)
mu = ref.mean(0); U_, S_, Vt = np.linalg.svd(ref-mu, full_matrices=False); W3 = Vt[:3].T
proj = (ref-mu) @ W3; lo = np.percentile(proj, 2, 0); hi = np.percentile(proj, 98, 0)
from scipy.cluster.vq import kmeans2
cent, _ = kmeans2(ref-mu, 6, seed=0, minit="++")
cols = np.array([(230, 60, 40), (60, 170, 70), (40, 90, 230), (220, 180, 40), (180, 60, 200), (60, 200, 210)], np.uint8)
# water is several stock clusters, not one: call a cluster water when it is spread over the frame like water is,
# i.e. a large share of its tokens sit in the outer ring of the grid (boat clusters are central, the crops are boat-centred)
c12, _ = kmeans2(ref-mu, 12, seed=0, minit="++"); lab0 = ((ref-mu)[:, None, :]-c12[None]).__pow__(2).sum(-1).argmin(1)
yy, xx = np.meshgrid(np.arange(G), np.arange(G), indexing="ij"); m_ = int(0.12*G)
ring = ((yy < m_) | (yy >= G-m_) | (xx < m_) | (xx >= G-m_)).ravel(); ring_all = np.tile(ring, len(frames))
ringfrac = np.array([ring_all[lab0 == c].mean() if (lab0 == c).any() else 1 for c in range(12)])
fg_ref = ringfrac[lab0] < 0.5*ring.mean()
print(f"foreground tokens: {fg_ref.mean():.2f}  (ring share per cluster {np.round(ringfrac, 2)}, ring area {ring.mean():.2f})")
nF = len(feats["stock"][0].reshape(-1, 384)); fg_frames = [fg_ref[i*nF:(i+1)*nF] for i in range(len(frames))]
hsv = np.stack([np.arange(a.k)*180//a.k, np.full(a.k, 200), np.full(a.k, 230)], 1).astype(np.uint8)[None]
fcols = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0]
def pca_rgb(f):
    p = ((f.reshape(-1, 384)-mu) @ W3 - lo)/np.maximum(hi-lo, 1e-6)
    return (np.clip(p, 0, 1)*255).astype(np.uint8).reshape(G, G, 3)
def own_pca_rgb(fs):
    A_ = np.concatenate([f.reshape(-1, 384)[fg] for f, fg in zip(fs, fg_frames)], 0); m_ = A_.mean(0)
    V_ = np.linalg.svd(A_-m_, full_matrices=False)[2][:3].T; p_ = (A_-m_) @ V_
    l_, h_ = np.percentile(p_, 2, 0), np.percentile(p_, 98, 0); out = []
    for f in fs:
        q = ((f.reshape(-1, 384)-m_) @ V_ - l_)/np.maximum(h_-l_, 1e-6)
        out.append((np.clip(q, 0, 1)*255).astype(np.uint8).reshape(G, G, 3))
    return out
def fine_km_rgb(fs):
    """k-means with --k clusters on THIS checkpoint's boat tokens (water fixed from stock, drawn dark)."""
    A_ = np.concatenate([f.reshape(-1, 384)[fg] for f, fg in zip(fs, fg_frames)], 0); m_ = A_.mean(0)
    c_, _ = kmeans2(A_-m_, a.k, seed=0, minit="++"); out = []
    for f, fg in zip(fs, fg_frames):
        l_ = ((f.reshape(-1, 384)-m_)[:, None, :]-c_[None]).__pow__(2).sum(-1).argmin(1)
        im = fcols[l_].copy(); im[~fg] = (25, 25, 35); out.append(im.reshape(G, G, 3))
    return out
def km_rgb(f):
    d = ((f.reshape(-1, 384)-mu)[:, None, :]-cent[None]).__pow__(2).sum(-1); lab = d.argmin(1)
    return cols[lab].reshape(G, G, 3)
T = a.tile
rows = []
for lab, _ in cks:
    strip = []; own = own_pca_rgb(feats[lab]); fine = fine_km_rgb(feats[lab])
    for fi, f in enumerate(feats[lab]):
        im = cv2.resize(frames[fi], (T, T), interpolation=cv2.INTER_AREA)
        pc = cv2.resize(pca_rgb(f), (T, T), interpolation=cv2.INTER_NEAREST)
        km = cv2.resize(km_rgb(f), (T, T), interpolation=cv2.INTER_NEAREST)
        ow = cv2.resize(own[fi], (T, T), interpolation=cv2.INTER_NEAREST); fk = cv2.resize(fine[fi], (T, T), interpolation=cv2.INTER_NEAREST)
        strip.append(np.hstack([im, pc[:, :, ::-1], ow[:, :, ::-1], fk[:, :, ::-1], np.full((T, 6, 3), 255, np.uint8)]))
    row = np.hstack(strip); hd = np.full((26, row.shape[1], 3), 255, np.uint8)
    cv2.putText(hd, f"{lab}   (image | PCA-3 shared stock basis | PCA-3 own basis, boat tokens | k-means {a.k} on boat tokens)", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    rows.append(np.vstack([hd, row]))
cv2.imwrite(a.out, np.vstack(rows)); print(f"wrote {a.out}")
# a number per checkpoint: how much the token field moved from stock (mean cosine), and how 'parted' it is
# (silhouette-like: ratio of between-cluster to within-cluster token distance under the shared k-means)
for lab, _ in cks:
    A_ = np.concatenate([f.reshape(-1, 384) for f in feats[lab]], 0); B_ = ref
    cos = float(np.mean(np.sum(A_*B_, 1)/(np.linalg.norm(A_, axis=1)*np.linalg.norm(B_, axis=1)+1e-9)))
    d = ((A_-mu)[:, None, :]-cent[None]).__pow__(2).sum(-1); lab_ = d.argmin(1); within = np.sqrt(d[np.arange(len(d)), lab_]).mean()
    between = np.mean([np.linalg.norm(cent[i]-cent[j]) for i in range(6) for j in range(i+1, 6)])
    print(f"{lab:14s} cosine to stock tokens {cos:.3f}   between/within cluster distance {between/within:.2f}")
