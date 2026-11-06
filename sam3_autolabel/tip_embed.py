"""Masthead tip of the target boat in every crop, from the trained embedding (label-free).

Prototype: mean chained-backbone feature at the topmost SAM-mask token of 600 clean upright crops (the sail head).
Per crop: cosine-similarity map of all tokens to the prototype (32x32 from a 448 pass), local maxima above
--thr are tip candidates (one per visible boat). The target boat is the crop's centred boat, so among candidates we
take the one whose x is closest to the crop centre, weighted by its similarity. Sub-token refinement: similarity-
weighted centroid of the 3x3 neighbourhood. Accuracy is checked against the top of the SAM mask on clean
held-out-track crops (the mask is used for this check and to build the prototype, never as the output).
Writes crops224_tips.npy: x, y (crop px, 0-224), score, number of candidates.
"""
from __future__ import annotations
import argparse, os, pickle
os.environ.setdefault("XFORMERS_DISABLED", "1")
import cv2, numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument("--backbone", required=True); ap.add_argument("--thr", type=float, default=0.55)
ap.add_argument("--viz", required=True); ap.add_argument("--out-tips", default="", help="where to write tips (default crops224_tips.npy); use another path to compare backbones without overwriting")
a = ap.parse_args()
H = __import__("os").environ.get("HARVEST_DIR", "/path/to/workspace/harvest_run"); dev = "cuda"; G = 32; R = 224; P = R/G
X = np.load(f"{H}/crops224.npy", mmap_mode="r"); MK = np.load(f"{H}/crops224_masks.npy", mmap_mode="r"); keys = pickle.load(open(f"{H}/crops224_keys.pkl", "rb"))
SZ = np.load(f"{H}/crops224_sizes.npy"); excl = set(np.load(f"{H}/crops224_exclude.npy").tolist()); N = len(X)
m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", source="github", verbose=False).to(dev).eval(); m.load_state_dict(torch.load(a.backbone, map_location=dev)["teacher"])
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
@torch.no_grad()
def toks(idx):
    x = np.stack([cv2.resize(np.ascontiguousarray(X[i]), (448, 448), interpolation=cv2.INTER_CUBIC) for i in idx])
    t = torch.from_numpy(np.ascontiguousarray(x[..., ::-1])).to(dev).permute(0, 3, 1, 2).float()/255.0
    with torch.autocast("cuda"): f = m.forward_features((t-mean)/std)["x_norm_patchtokens"]
    return F.normalize(f.float(), dim=-1)
def sam_top(i):
    mm = np.unpackbits(MK[i])[:R*R].reshape(R, R); ys, xs = np.nonzero(mm)
    if len(ys) == 0: return None
    y0 = ys.min(); return float(xs[ys <= y0+2].mean()), float(y0)
test = np.array([hash((k[0], k[2])) % 10 == 0 for k in keys]); upright = SZ[:, 0] >= 1.2*SZ[:, 1]
pool = [i for i in range(N) if upright[i] and not test[i] and i not in excl]; rng = np.random.default_rng(0); fit = rng.choice(pool, min(600, len(pool)), replace=False)
protos = []
for s in range(0, len(fit), 32):
    f = toks(fit[s:s+32])
    for j, i in enumerate(fit[s:s+32]):
        t = sam_top(i)
        if t is None: continue
        gx, gy = min(G-1, int(t[0]/P)), min(G-1, int((t[1]+3)/P)); protos.append(f[j, gy*G+gx])
proto = F.normalize(torch.stack(protos).mean(0), dim=0)
tips = np.zeros((N, 4), np.float32)
for s in range(0, N, 64):
    idx = list(range(s, min(N, s+64))); f = toks(idx); sim = (f @ proto).reshape(len(idx), 1, G, G)
    mx = F.max_pool2d(sim, 3, 1, 1); peak = (sim == mx) & (sim > a.thr); sim_ = sim[:, 0].cpu().numpy(); pk = peak[:, 0].cpu().numpy()
    for j, i in enumerate(idx):
        ys, xs = np.nonzero(pk[j])
        if len(ys) == 0: ys, xs = np.unravel_index([sim_[j].argmax()], (G, G))
        cx = (xs+0.5)*P; score = sim_[j][ys, xs] - 0.25*np.abs(cx-R/2)/(R/2)          # prefer the centred boat
        k = int(np.argmax(score)); y0, x0 = ys[k], xs[k]
        y1, y2, x1, x2 = max(0, y0-1), min(G, y0+2), max(0, x0-1), min(G, x0+2); w = np.clip(sim_[j][y1:y2, x1:x2]-a.thr+0.05, 0, None)
        yy, xx = np.mgrid[y1:y2, x1:x2]
        if w.sum() <= 0: w = np.zeros_like(w, dtype=np.float64); w[y0-y1, x0-x1] = 1.0   # weak peak: use the peak cell itself
        w = w/w.sum()   # (the first version divided by max(sum, 1e-6), which sent weak-peak crops to the (0,0) corner)
        tips[i] = ((xx*w).sum()+0.5)*P, ((yy*w).sum()+0.5)*P, sim_[j][y0, x0], len(ys)
np.save(a.out_tips or f"{H}/crops224_tips.npy", tips)
ev = [i for i in range(N) if test[i] and upright[i] and i not in excl]
err = np.array([np.hypot(tips[i, 0]-t[0], tips[i, 1]-t[1]) for i in ev if (t := sam_top(i)) is not None])
print(f"{os.path.basename(a.backbone)}: tip vs SAM-mask top on {len(err)} clean held-out crops: mean {np.mean(err):.2f}px median {np.median(err):.2f}px  within 7px {np.mean(err<=7):.2f}  within 14px {np.mean(err<=14):.2f}  >30px {np.mean(err>30):.2f}")
print(f"candidates per crop: 1: {np.mean(tips[:,3]==1):.2f}  2: {np.mean(tips[:,3]==2):.2f}  3+: {np.mean(tips[:,3]>=3):.2f}")
# visual: 12 held-out clean + 12 multi-candidate crops; all candidate peaks yellow, chosen tip red, SAM top cyan
T = 180; rows = []
for name, pool_ in (("held-out clean", [i for i in ev]), ("2+ candidates (crowded)", [i for i in range(N) if tips[i, 3] >= 2 and i not in excl])):
    sel = rng.choice(pool_, min(12, len(pool_)), replace=False); ff = toks(list(sel)); simv = (ff @ proto).reshape(len(sel), G, G).cpu().numpy(); tiles = []
    for j, i in enumerate(sel):
        im = cv2.resize(np.ascontiguousarray(X[i]), (T, T)); sc = T/R
        heat = cv2.applyColorMap((np.clip((cv2.resize(simv[j], (T, T))-0.2)/0.6, 0, 1)*255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        im = cv2.addWeighted(im, 0.7, heat, 0.3, 0)
        t = sam_top(i)
        if t: cv2.circle(im, (int(t[0]*sc), int(t[1]*sc)), 5, (255, 255, 0), 1)
        cv2.drawMarker(im, (int(tips[i, 0]*sc), int(tips[i, 1]*sc)), (0, 0, 255), cv2.MARKER_CROSS, 12, 2); tiles.append(im)
    r = np.vstack([np.hstack(tiles[:6]), np.hstack(tiles[6:])]); hd = np.full((22, r.shape[1], 3), 255, np.uint8)
    cv2.putText(hd, f"{name}: heat = similarity to tip embedding, red = chosen tip, cyan circle = SAM mask top", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA); rows += [hd, r]
cv2.imwrite(a.viz, np.vstack(rows)); print(f"wrote {a.viz}")
