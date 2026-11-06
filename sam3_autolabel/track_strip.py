"""Does a part keep its colour as the boat moves? One k-means per (checkpoint, track), fitted jointly on the boat
tokens of ALL frames of that track, so a colour is one cluster across the whole strip. If the features encode
'which part of the boat', each colour stays on the same part from frame to frame; if they encode texture or
position-in-image, colours slide or flicker. Water mask: tokens whose flow fails the forward-backward check
against the next frame AND that sit in spatially spread stock clusters are drawn dark."""
from __future__ import annotations
import argparse, os, pickle, collections
os.environ.setdefault("XFORMERS_DISABLED", "1")
import cv2, numpy as np, torch
from scipy.cluster.vq import kmeans2
ap = argparse.ArgumentParser()
ap.add_argument("--crops", required=True); ap.add_argument("--keys", required=True)
ap.add_argument("--ckpt", action="append", default=[]); ap.add_argument("--tracks", default="")
ap.add_argument("--frames", type=int, default=6); ap.add_argument("--k", type=int, default=8)
ap.add_argument("--up", type=int, default=4); ap.add_argument("--tile", type=int, default=200); ap.add_argument("--out", required=True)
a = ap.parse_args(); dev = "cuda"; P = 14; S = 224*a.up; G = S//P
X = np.load(a.crops, mmap_mode="r"); keys = pickle.load(open(a.keys, "rb"))
by = collections.defaultdict(list)
for i, k in enumerate(keys): by[(k[0], k[2])].append(i)   # keys = (window, frame, object); track = (window, object)
if a.tracks: tracks = [tuple(int(v) for v in t.split(":")) for t in a.tracks.split(",")]
else:
    long_ = sorted([t for t, v in by.items() if len(v) >= a.frames*2], key=lambda t: -len(by[t])); rng = np.random.default_rng(4)
    tracks = [long_[i] for i in rng.choice(len(long_), 3, replace=False)]
sel = {}
for t in tracks:
    ids = sorted(by[t], key=lambda q: keys[q][1]); sel[t] = [ids[int(round(x))] for x in np.linspace(0, len(ids)-1, a.frames)]
print("tracks:", {t: len(by[t]) for t in tracks}, flush=True)
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
def backbone(path):
    m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", source="github", verbose=False).to(dev).eval()
    if path != "stock": m.load_state_dict(torch.load(path, map_location=dev)["teacher"])
    return m
@torch.no_grad()
def toks(m, img):
    x = cv2.resize(img, (S, S), interpolation=cv2.INTER_CUBIC)
    t = torch.from_numpy(x[:, :, ::-1].copy()).to(dev).permute(2, 0, 1).float().unsqueeze(0)/255.0
    return m.forward_features((t-mean)/std)["x_norm_patchtokens"][0].float().cpu().numpy()
cks = [("stock", "stock")] + [c.split("=", 1) for c in a.ckpt]
F_ = {}
for lab, path in cks:
    m = backbone(path); F_[lab] = {t: [toks(m, np.ascontiguousarray(X[i])) for i in sel[t]] for t in tracks}; del m; torch.cuda.empty_cache()
    print(f"  {lab} done", flush=True)
# foreground = the SAM boat mask each crop was cut from (crops224_masks.npy), at token resolution: a token is boat
# if a quarter of its pixels are. The earlier spread-of-cluster heuristic dropped hulls that touch the crop edge.
MK = np.load(a.crops.replace(".npy", "_masks.npy"), mmap_mode="r")
def token_mask(i):
    m = np.unpackbits(MK[i])[:224*224].reshape(224, 224).astype(np.float32)
    return (cv2.resize(m, (G, G), interpolation=cv2.INTER_AREA) >= 0.25).ravel()
fg = {t: [token_mask(i) for i in sel[t]] for t in tracks}
hsv = np.stack([np.arange(a.k)*180//a.k, np.full(a.k, 210), np.full(a.k, 235)], 1).astype(np.uint8)[None]; cols = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0]
T = a.tile; rows = []
for t in tracks:
    imrow = np.hstack([cv2.resize(np.ascontiguousarray(X[i]), (T, T)) for i in sel[t]])
    hd = np.full((22, imrow.shape[1], 3), 255, np.uint8); cv2.putText(hd, f"track {t}: frames across the track", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    rows += [hd, imrow]
    for lab, _ in cks:
        A = np.concatenate([f[m_] for f, m_ in zip(F_[lab][t], fg[t])]); A = A/np.linalg.norm(A, axis=1, keepdims=True); mu = A.mean(0)
        c, _ = kmeans2(A-mu, a.k, seed=0, minit="++"); tiles = []
        for f, m_, i in zip(F_[lab][t], fg[t], sel[t]):
            fn = f/np.linalg.norm(f, axis=1, keepdims=True); l = ((fn-mu)[:, None]-c[None]).__pow__(2).sum(-1).argmin(1)
            im = cols[l].copy(); im[~m_] = (30, 25, 25); im = cv2.resize(im.reshape(G, G, 3), (T, T), interpolation=cv2.INTER_NEAREST)
            base = cv2.resize(np.ascontiguousarray(X[i]), (T, T)); tiles.append(cv2.addWeighted(im, 0.75, base, 0.25, 0))
        r = np.hstack(tiles); cv2.putText(r, lab, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA); rows.append(r)
    rows.append(np.full((10, imrow.shape[1], 3), 255, np.uint8))
cv2.imwrite(a.out, np.vstack(rows)); print(f"wrote {a.out}")
