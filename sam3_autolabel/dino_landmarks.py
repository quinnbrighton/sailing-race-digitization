"""Point landmarks from DINO features across UNRELATED boats, their distance ratios and angles, and an affine-SfM
3D landmark model (label-free; decoder boat masks restrict tokens to the boat).

1. prototypes = k-means of boat tokens over many crops (one crop per track).
2. detection of prototype p in crop c: peak of cos-sim(tokens, p) inside the boat; accepted (an inlier) when the
   peak is strong (>= the prototype's own 40th-percentile peak) and DISTINCT: no other boat token outside a 2-token
   radius reaches 0.97x the peak (Lowe-style). Sub-token refinement by the 3x3 similarity centroid.
3. landmarks = prototypes detected in many crops with a compact position on the boat; keep the best --nl.
4. per crop, pair distances / the crop's median pair distance -> per-pair CV across crops (rigidity);
   per pair, circular sd of the image angle (rotation); corr(ratio, |cos angle|) flags foreshortening.
5. affine SfM (Tomasi-Kanade) on crops with every landmark detected: centred 2D tracks W (2F x P), SVD, rank-3
   energy, 3D shape up to an affine transform; metric upgrade by orthographic constraints when solvable.
"""
from __future__ import annotations
import argparse, os, pickle, collections, json
os.environ.setdefault("XFORMERS_DISABLED", "1")
import cv2, numpy as np, torch, torch.nn.functional as F
from scipy.cluster.vq import kmeans2
ap = argparse.ArgumentParser(); ap.add_argument("--backbone", required=True); ap.add_argument("--k", type=int, default=48)
ap.add_argument("--n", type=int, default=900); ap.add_argument("--nl", type=int, default=12); ap.add_argument("--out", required=True)
ap.add_argument("--per-track", type=int, default=1, help="frames per track (more than 1 lets per-boat parameters be checked for consistency within a track)")
ap.add_argument("--sail-dilate", type=int, default=0, help="grow the sail token region by this many tokens (inside the boat) to take in the boom and foot")
ap.add_argument("--save-all", default="", help="npz with detections of ALL prototypes (before landmark selection)")
ap.add_argument("--sailonly", action="store_true", help="keep ONLY sail tokens (sail_token_w.npy classifier): keypoints on the sails")
ap.add_argument("--nosail", action="store_true", help="mask sail tokens out (sail_token_w.npy classifier) so prototypes and keypoints come from hull + mast only")
ap.add_argument("--crops-file", default="", help="crop images npy (default crops224.npy); same order as crops224_keys.pkl")
ap.add_argument("--masks-file", default="", help="packed region masks npy (default crops224_masks_dec.npy)")
ap.add_argument("--protos", default="", help="npz from a previous --save: reuse its prototypes and landmark choice (same points, new crops)")
ap.add_argument("--crop-list", default="", help="npy of crop indices to use instead of sampling")
ap.add_argument("--rethr", action="store_true", help="with --protos: recompute the detection threshold (40th pct of peaks) instead of reusing it (new backbone)")
ap.add_argument("--save", default="", help="npz with landmark detections etc. for articulated_fit.py")
a = ap.parse_args(); H = __import__("os").environ.get("HARVEST_DIR", "/path/to/workspace/harvest_run"); dev = "cuda"; R = 224; G = 32; P = R/G
X = np.load(a.crops_file or f"{H}/crops224.npy", mmap_mode="r"); keys = pickle.load(open(f"{H}/crops224_keys.pkl", "rb")); MK = np.load(a.masks_file or f"{H}/crops224_masks_dec.npy", mmap_mode="r")
SZ = np.load(f"{H}/crops224_sizes.npy"); ex = set(np.load(f"{H}/crops224_exclude_notip.npy").tolist())
by = collections.defaultdict(list)
for i, k in enumerate(keys):
    if i not in ex and SZ[i, 0] >= 1.2*SZ[i, 1]: by[(k[0], k[2])].append(i)
rng = np.random.default_rng(0); tr = list(by); rng.shuffle(tr)
if a.crop_list: crops = [int(c) for c in np.load(a.crop_list)]
elif a.per_track == 1: crops = [by[t][int(rng.integers(0, len(by[t])))] for t in tr[:a.n]]
else:
    crops = []
    for t in tr:
        v = sorted(by[t], key=lambda q: keys[q][1]); crops += v[:a.per_track]
        if len(crops) >= a.n: break
m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", source="github", verbose=False).to(dev).eval(); m.load_state_dict(torch.load(a.backbone, map_location=dev)["teacher"])
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
Fe = np.zeros((len(crops), G*G, 384), np.float16); Mt = np.zeros((len(crops), G*G), bool)
FeF = np.zeros((len(crops), G*G, 384), np.float16); MtF = np.zeros((len(crops), G*G), bool)   # mirrored crops
with torch.no_grad():
    for s in range(0, len(crops), 32):
        idx = crops[s:s+32]; x = np.stack([cv2.resize(np.ascontiguousarray(X[i]), (448, 448), interpolation=cv2.INTER_CUBIC) for i in idx])
        t = torch.from_numpy(np.ascontiguousarray(x[..., ::-1])).to(dev).permute(0, 3, 1, 2).float()/255.0
        with torch.autocast("cuda"): f = m.forward_features((t-mean)/std)["x_norm_patchtokens"]
        Fe[s:s+len(idx)] = F.normalize(f.float(), dim=-1).cpu().numpy().astype(np.float16)
        with torch.autocast("cuda"): ff = m.forward_features((torch.flip(t, dims=[3])-mean)/std)["x_norm_patchtokens"]
        FeF[s:s+len(idx)] = F.normalize(ff.float(), dim=-1).cpu().numpy().astype(np.float16)
        for j, i in enumerate(idx):
            mm = np.unpackbits(MK[i])[:R*R].reshape(R, R).astype(np.float32); Mt[s+j] = (cv2.resize(mm, (G, G), interpolation=cv2.INTER_AREA) >= 0.5).ravel()
            MtF[s+j] = (cv2.resize(mm[:, ::-1].copy(), (G, G), interpolation=cv2.INTER_AREA) >= 0.5).ravel()
        if a.nosail or a.sailonly:
            Wsail = torch.tensor(np.load(f"{H}/sail_token_w.npy"), device=dev, dtype=torch.float32)
            ps = (F.normalize(f.float(), dim=-1) @ Wsail[:-1] + Wsail[-1]).cpu().numpy() > 0; pf = (F.normalize(ff.float(), dim=-1) @ Wsail[:-1] + Wsail[-1]).cpu().numpy() > 0
            if a.sailonly:
                if a.sail_dilate:
                    ker = np.ones((2*a.sail_dilate+1, 2*a.sail_dilate+1), np.uint8)
                    ps = np.stack([cv2.dilate(p_.reshape(G, G).astype(np.uint8), ker).ravel() > 0 for p_ in ps]); pf = np.stack([cv2.dilate(p_.reshape(G, G).astype(np.uint8), ker).ravel() > 0 for p_ in pf])
                Mt[s:s+len(idx)] &= ps; MtF[s:s+len(idx)] &= pf
            else: Mt[s:s+len(idx)] &= ~ps; MtF[s:s+len(idx)] &= ~pf
if a.protos:
    PZ = np.load(a.protos); cent = PZ["cent"]; a.k = len(cent); print(f"reusing {a.k} prototypes and their landmark choice from {a.protos}", flush=True)
else:
    fit = rng.choice(len(crops), min(400, len(crops)), replace=False)
    A = np.concatenate([Fe[c][Mt[c]].astype(np.float32) for c in fit]); cent, _ = kmeans2(A, a.k, seed=0, minit="++"); cent /= np.linalg.norm(cent, axis=1, keepdims=True)
yy, xx = np.mgrid[0:G, 0:G]
det = np.full((len(crops), a.k, 2), np.nan); peakv = np.full((len(crops), a.k), np.nan); flip = np.zeros(len(crops), bool)
for c in range(len(crops)):
    # the prototypes are handed (a boat seen from its other side is a mirror image): match the crop and its mirror,
    # keep the orientation whose prototypes peak higher on the boat, map detections back to original coordinates
    so = Fe[c].astype(np.float32) @ cent.T; so[~Mt[c]] = -1; sf = FeF[c].astype(np.float32) @ cent.T; sf[~MtF[c]] = -1
    flip[c] = np.mean(np.sort(sf.max(0))[-12:]) > np.mean(np.sort(so.max(0))[-12:])
    sim = sf if flip[c] else so
    for p in range(a.k):
        s_ = sim[:, p].reshape(G, G); y0, x0 = np.unravel_index(s_.argmax(), s_.shape); pv = s_[y0, x0]
        far = (np.abs(yy-y0) > 2) | (np.abs(xx-x0) > 2)
        if (s_[far] >= 0.97*pv).any() or pv <= 0: continue
        y1, y2, x1, x2 = max(0, y0-1), min(G, y0+2), max(0, x0-1), min(G, x0+2); w = np.clip(s_[y1:y2, x1:x2]-0.9*pv, 0, None) + 1e-9
        det[c, p] = ((xx[y1:y2, x1:x2]*w).sum()/w.sum()+0.5)*P, ((yy[y1:y2, x1:x2]*w).sum()/w.sum()+0.5)*P; peakv[c, p] = pv
thr = PZ["thr"] if (a.protos and not a.rethr) else np.nanpercentile(peakv, 40, axis=0); det[peakv < thr[None]] = np.nan
det[flip, :, 0] = R - det[flip, :, 0]                                     # back to original image coordinates
if a.save_all: np.savez(a.save_all, det=det, peakv=peakv, cent=cent, thr=thr, crops=np.array(crops), flip=flip)
print(f"mirror matching: {flip.mean():.2f} of crops matched better as their mirror image", flush=True)
# normalised position on the boat (0 = top of mask, 1 = bottom; x relative to mask centre / mask height) for compactness
def boat_frame(c):
    mt = Mt[c].reshape(G, G); ys, xs = np.nonzero(mt)
    if len(ys) < 2: return np.nan, np.nan, np.nan
    top, bot = ys.min()*P, (ys.max()+1)*P; return top, bot-top, (xs.mean()+0.5)*P
fr = np.array([boat_frame(c) for c in range(len(crops))])
hn = (det[..., 1]-fr[:, None, 0])/fr[:, None, 1]; xn = np.abs(det[..., 0]-fr[:, None, 2])/fr[:, None, 1]
rate = np.mean(~np.isnan(det[..., 0]), 0); compact = np.nanstd(hn, 0)
score = rate*(1-np.clip(compact/0.15, 0, 1)); medh = np.nanmedian(hn, 0)
# spread landmarks over the boat's height: best-scoring prototypes per height band (bands with no good point stay empty)
bands = np.linspace(0, 1, 7); L = []
for b0, b1 in zip(bands[:-1], bands[1:]):
    inb = [p for p in np.argsort(-score) if b0 <= medh[p] < b1 and score[p] > 0.2*score.max()]
    L += inb[:max(1, a.nl//6)]
L.sort(key=lambda p: medh[p])
if a.protos: L = [int(p) for p in PZ["L"]]
print("landmarks (sorted top->bottom): prototype, detected-in, height on boat median+-sd")
for p in L: print(f"  p{p:02d}  inlier in {rate[p]:.0%} of crops   height {np.nanmedian(hn[:, p]):.2f} +- {compact[p]:.3f}")
D = det[:, L]; K = len(L)
# 4. distance ratios and angles
pairs = [(i, j) for i in range(K) for j in range(i+1, K)]
dist = np.stack([np.hypot(*(D[:, i]-D[:, j]).T) for i, j in pairs], 1)                     # crops x pairs
scale = fr[:, 1:2]; ratio = dist/scale                                          # boat heights (mask extent)
longp = np.nanmedian(ratio, 0) >= 0.15                                             # pairs too short to measure are not scored
cv = np.nanstd(ratio, 0)/np.nanmean(ratio, 0); cv[~longp] = np.nan
ang = np.stack([np.arctan2(*(D[:, j]-D[:, i])[:, ::-1].T) for i, j in pairs], 1)
def circ_sd(t): t = t[~np.isnan(t)]; Rb = np.hypot(np.cos(t).mean(), np.sin(t).mean()); return np.sqrt(-2*np.log(max(Rb, 1e-9)))
asd = np.array([circ_sd(ang[:, q]) for q in range(len(pairs))])
fore = np.array([np.corrcoef(ratio[ok, q], np.abs(np.cos(ang[ok, q])))[0, 1] if (ok := ~np.isnan(ratio[:, q])).sum() > 30 else np.nan for q in range(len(pairs))])
print(f"\npair distances in boat heights ({int(longp.sum())} pairs >= 0.15 boat heights): CV median {np.nanmedian(cv):.3f}; most rigid pairs:")
for q in np.argsort(np.nan_to_num(cv, nan=9))[:6]: print(f"  L{pairs[q][0]}-L{pairs[q][1]}  CV {cv[q]:.3f}  angle sd {np.degrees(asd[q]):.1f} deg  ratio~|cos angle| r={fore[q]:+.2f}")
print("same distance, different angle (CV < median, angle sd largest):")
cand = [q for q in range(len(pairs)) if not np.isnan(cv[q]) and cv[q] < np.nanmedian(cv)]
for q in sorted(cand, key=lambda q: -asd[q])[:5]: print(f"  L{pairs[q][0]}-L{pairs[q][1]}  CV {cv[q]:.3f}  angle sd {np.degrees(asd[q]):.1f} deg  ratio~|cos angle| r={fore[q]:+.2f}")
print("distance changes with angle (foreshortening, |r| largest):")
for q in [q for q in np.argsort(-np.abs(np.nan_to_num(fore))) if longp[q]][:5]: print(f"  L{pairs[q][0]}-L{pairs[q][1]}  CV {cv[q]:.3f}  angle sd {np.degrees(asd[q]):.1f} deg  ratio~|cos angle| r={fore[q]:+.2f}")
# 5. affine SfM on complete crops
full = ~np.isnan(D[..., 0]).any(1); Wc = D[full]; Fn = len(Wc)
print(f"\naffine SfM: {Fn} crops with all {K} landmarks")
res = {}
if Fn >= 10:
    Wc = Wc/fr[full, 1][:, None, None]                         # per-crop scale by boat height
    W = np.concatenate([Wc[:, :, 0], Wc[:, :, 1]], 0); W = W - W.mean(1, keepdims=True)
    U, s, Vt = np.linalg.svd(W, full_matrices=False); e = s**2/np.sum(s**2)
    print(f"  singular-value energy: rank1 {e[0]:.3f}  rank2 {e[:2].sum():.3f}  rank3 {e[:3].sum():.3f}  rank4 {e[:4].sum():.3f}")
    M_ = U[:, :3]*np.sqrt(s[:3]); S3 = np.sqrt(s[:3])[:, None]*Vt[:3]
    # metric upgrade: find Q (L = QQ^T) with |m_x|^2 = |m_y|^2 and m_x.m_y = 0 per crop
    def gv(u, v): return np.array([u[0]*v[0], u[0]*v[1]+u[1]*v[0], u[0]*v[2]+u[2]*v[0], u[1]*v[1], u[1]*v[2]+u[2]*v[1], u[2]*v[2]])
    Arows = []; b = []
    for f_ in range(Fn):
        mx, my = M_[f_], M_[Fn+f_]; Arows += [gv(mx, mx)-gv(my, my), gv(mx, my), gv(mx, mx)]; b += [0, 0, 1]
    l = np.linalg.lstsq(np.array(Arows), np.array(b), rcond=None)[0]; Lm = np.array([[l[0], l[1], l[2]], [l[1], l[3], l[4]], [l[2], l[4], l[5]]])
    ev, evec = np.linalg.eigh(Lm)
    if (ev > 0).all():
        Q = evec*np.sqrt(ev); S3 = np.linalg.inv(Q) @ S3; print("  metric upgrade: solved (orthographic cameras)")
    else: print(f"  metric upgrade: not positive definite (eigenvalues {np.round(ev, 3)}); shape is affine only")
    rec = (U[:, :3]*s[:3]) @ Vt[:3]; resid = np.sqrt(((W-rec)**2).reshape(2, Fn, K).sum(0)).mean()
    print(f"  mean rank-3 reprojection residual: {resid:.4f} boat heights")
    res = dict(S3=S3.tolist(), energy=e[:5].tolist(), resid=float(resid))
if a.save:
    np.savez(a.save, cent=cent, thr=thr, L=np.array(L), flip=flip, D=D, fr=fr, crops=np.array(crops), hgt=np.array([np.nanmedian(hn[:, p]) for p in L]),
             track=np.array([hash((keys[c][0], keys[c][2])) for c in crops]), frame=np.array([keys[c][1] for c in crops]))
    print(f"saved {a.save}")
json.dump(dict(landmarks=[int(p) for p in L], rate=[float(rate[p]) for p in L], height=[float(np.nanmedian(hn[:, p])) for p in L],
               pairs=pairs, cv=cv.tolist(), angle_sd=asd.tolist(), fore=np.nan_to_num(fore).tolist(), sfm=res), open(a.out.replace(".png", ".json"), "w"))
# visuals: 12 unrelated crops with landmarks; pair CV matrix; CV vs angle sd; 3 orthographic views of the 3D model
hsv = np.stack([(np.arange(K)*180//K), np.full(K, 230), np.full(K, 250)], 1).astype(np.uint8)[None]; cols = [tuple(int(v) for v in c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0]]
T = 200; tiles = []
for c in rng.choice(len(crops), min(12, len(crops)), replace=False):
    im = cv2.resize(np.ascontiguousarray(X[crops[c]]), (T, T)); sc = T/R
    for q, p in enumerate(L):
        if not np.isnan(D[c, q, 0]): cv2.circle(im, (int(D[c, q, 0]*sc), int(D[c, q, 1]*sc)), 5, cols[q], -1); cv2.putText(im, str(q), (int(D[c, q, 0]*sc)+5, int(D[c, q, 1]*sc)-3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, cols[q], 1, cv2.LINE_AA)
    tiles.append(im)
gal = np.vstack([np.hstack(tiles[:6]), np.hstack(tiles[6:])])
Cm = np.full((K, K), np.nan)
for q, (i, j) in enumerate(pairs): Cm[i, j] = Cm[j, i] = cv[q]
cmimg = cv2.applyColorMap((np.clip(np.nan_to_num(Cm, nan=0.6)/0.6, 0, 1)*255).astype(np.uint8), cv2.COLORMAP_VIRIDIS); cmimg = cv2.resize(cmimg, (T*2, T*2), interpolation=cv2.INTER_NEAREST)
for q in range(K): cv2.putText(cmimg, str(q), (q*2*T//K+4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1); cv2.putText(cmimg, str(q), (2, q*2*T//K+18), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
sc_ = np.full((T*2, T*2, 3), 255, np.uint8)
for q in range(len(pairs)):
    if np.isnan(cv[q]): continue
    px = int(20+min(np.degrees(asd[q]), 90)/90*(2*T-40)); py = int(2*T-20-min(cv[q], 0.6)/0.6*(2*T-40)); cv2.circle(sc_, (px, py), 3, (40, 40, 200) if fore[q] > 0.3 else (90, 90, 90), -1)
cv2.putText(sc_, "x: angle sd 0-90 deg   y: distance-ratio CV 0-0.6", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 1); cv2.putText(sc_, "red: ratio grows with |cos angle| (foreshortening)", (6, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (40, 40, 200), 1)
views = np.full((T*2, T*2, 3), 255, np.uint8)
if res:
    S = np.array(res["S3"]); S = S - S.mean(1, keepdims=True); S /= np.abs(S).max()+1e-9
    for v, (u, w_, name) in enumerate(((0, 1, "x-y"), (2, 1, "z-y"), (0, 2, "x-z"))):
        ox, oy = (v % 2)*T, (v//2)*T
        cv2.putText(views, name, (ox+4, oy+14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (20, 20, 20), 1)
        for q in range(K): cv2.circle(views, (int(ox+T/2+S[u, q]*T*0.42), int(oy+T/2+S[w_, q]*T*0.42)), 5, cols[q], -1); cv2.putText(views, str(q), (int(ox+T/2+S[u, q]*T*0.42)+5, int(oy+T/2+S[w_, q]*T*0.42)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (20, 20, 20), 1)
bottom = np.hstack([cmimg, sc_, views]); pad = np.full((bottom.shape[0], gal.shape[1]-bottom.shape[1], 3), 255, np.uint8) if gal.shape[1] > bottom.shape[1] else None
bottom = np.hstack([bottom, pad]) if pad is not None else bottom[:, :gal.shape[1]]
hd = np.full((22, gal.shape[1], 3), 255, np.uint8); cv2.putText(hd, "DINO landmarks on unrelated boats (colour/number = same landmark) | pair distance-ratio CV matrix | CV vs angle sd | affine-SfM 3D landmark model", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
cv2.imwrite(a.out, np.vstack([hd, gal, bottom])); print(f"wrote {a.out}")

# ---- articulated model, steps 1-2: cameras from the rigid core (masthead + hull landmarks), then which landmarks
# ride rigidly with that frame (one fixed 3D point fits every boat) and which do not (sails rotating about mast /
# forestay, cloth bending).
hgt = np.array([np.nanmedian(hn[:, p]) for p in L])
core = [0] + [q for q in range(K) if hgt[q] >= 0.85]
okc = ~np.isnan(D[:, core, 0]).any(1)
print(f"\nrigid core: landmarks {core} (masthead + hull), {okc.sum()} crops have all of them")
Dn = D/fr[:, 1][:, None, None]                                              # boat heights
Wc = Dn[okc][:, core]; Fc = len(Wc)
W = np.concatenate([Wc[:, :, 0], Wc[:, :, 1]], 0); mu_ = W.mean(1, keepdims=True); W0 = W - mu_
U, s, Vt = np.linalg.svd(W0, full_matrices=False); Mc = U[:, :3]*np.sqrt(s[:3]); Sc = np.sqrt(s[:3])[:, None]*Vt[:3]
print(f"core SfM energy rank2 {np.sum(s[:2]**2)/np.sum(s**2):.3f} rank3 {np.sum(s[:3]**2)/np.sum(s**2):.4f}; "
      f"core reprojection residual {np.sqrt(((W0 - Mc@Sc)**2).reshape(2, Fc, len(core)).sum(0)).mean():.4f} boat heights")
idx_c = np.nonzero(okc)[0]; rows = []
for q in range(K):
    obs = ~np.isnan(Dn[idx_c, q, 0])
    if obs.sum() < 12: rows.append((q, np.nan, np.nan, obs.sum())); continue
    Mx, My = Mc[:Fc][obs], Mc[Fc:][obs]; bx = Dn[idx_c[obs], q, 0]-mu_[:Fc, 0][obs]; by = Dn[idx_c[obs], q, 1]-mu_[Fc:, 0][obs]
    Am = np.concatenate([Mx, My]); bm = np.concatenate([bx, by]); X3 = np.linalg.lstsq(Am, bm, rcond=None)[0]
    r = np.hypot(*(np.stack([Mx@X3-bx, My@X3-by]))); rows.append((q, float(np.median(r)), float(np.percentile(r, 90)), int(obs.sum())))
print("landmark | height on boat | median / p90 residual as ONE fixed 3D point in the hull-mast frame (boat heights) | crops")
for q, med, p90, n in rows:
    tag = "rigid frame" if med < 0.02 else ("moves (sail?)" if med == med else "")
    print(f"  L{q:<2d}  h {hgt[q]:.2f}   {med:.4f} / {p90:.4f}   n={n:<4d} {tag}")

# ---- grow the rigid core greedily so cameras become over-determined, then re-test every landmark
def fit_core(core):
    okc = ~np.isnan(Dn[:, core, 0]).any(1); idx = np.nonzero(okc)[0]; Wc = Dn[idx][:, core]; Fc = len(idx)
    W = np.concatenate([Wc[:, :, 0], Wc[:, :, 1]], 0); mu_ = W.mean(1, keepdims=True); U, s, Vt = np.linalg.svd(W - mu_, full_matrices=False)
    Mc = U[:, :3]*np.sqrt(s[:3]); res_core = np.sqrt(((W - mu_ - Mc@(np.sqrt(s[:3])[:, None]*Vt[:3]))**2).reshape(2, Fc, len(core)).sum(0))
    out = {}
    for q in range(K):
        obs = ~np.isnan(Dn[idx, q, 0])
        if obs.sum() < 12: continue
        Mx, My = Mc[:Fc][obs], Mc[Fc:][obs]; bx = Dn[idx[obs], q, 0]-mu_[:Fc, 0][obs]; by = Dn[idx[obs], q, 1]-mu_[Fc:, 0][obs]
        X3 = np.linalg.lstsq(np.concatenate([Mx, My]), np.concatenate([bx, by]), rcond=None)[0]
        out[q] = float(np.median(np.hypot(Mx@X3-bx, My@X3-by)))
    return out, Fc, float(np.median(res_core))
core = [0] + [q for q in range(K) if hgt[q] >= 0.85]
while True:
    res_, Fc, rc = fit_core(core); cand = sorted([(r, q) for q, r in res_.items() if q not in core])
    if not cand or cand[0][0] > 0.02: break
    core.append(cand[0][1])
res_, Fc, rc = fit_core(core)
print(f"\ngrown rigid core: {sorted(core)}  ({Fc} crops with all, median core residual {rc:.4f} boat heights)")
print("landmark | height | residual as one fixed 3D point in the grown frame | class")
cls = {}
for q in range(K):
    r = res_.get(q, np.nan); cls[q] = "rigid" if q in core else ("moving" if r == r else "n/a")
    print(f"  L{q:<2d}  h {hgt[q]:.2f}   {r:.4f}   {cls[q]}")
# drawing: rigid = filled green, moving = hollow magenta, with the landmark number
T = 220; tiles = []
for c in rng.choice(len(crops), min(10, len(crops)), replace=False):
    im = cv2.resize(np.ascontiguousarray(X[crops[c]]), (T, T)); sc = T/R
    for q in range(K):
        if np.isnan(D[c, q, 0]): continue
        pt = (int(D[c, q, 0]*sc), int(D[c, q, 1]*sc))
        if cls[q] == "rigid": cv2.circle(im, pt, 5, (60, 220, 60), -1)
        else: cv2.circle(im, pt, 5, (220, 60, 220), 2)
        cv2.putText(im, str(q), (pt[0]+6, pt[1]-2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    tiles.append(im)
g = np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:])]); hd = np.full((22, g.shape[1], 3), 255, np.uint8)
cv2.putText(hd, "green dot = rides rigidly with the hull+mast frame; magenta ring = moves relative to it (sail rotating about mast/forestay, cloth)", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
cv2.imwrite(a.out.replace(".png", "_rigid.png"), np.vstack([hd, g])); print("wrote rigid/moving view")

# ---- metric (scaled-orthographic) cameras: rotation + scale + translation only, so a sail turning about the mast
# cannot be absorbed by camera stretch/shear the way an affine camera absorbs it.
def so_camera(S, x):
    """Scaled-orthographic camera: 2D points x (P,2) from 3D points S (3,P). Affine fit, then nearest s*R (orthonormal rows)."""
    Sc = S - S.mean(1, keepdims=True); xc = x - x.mean(0)
    A_ = np.linalg.lstsq(Sc.T, xc, rcond=None)[0].T                      # 2x3 affine
    U_, sv, Vt_ = np.linalg.svd(A_, full_matrices=False); s_ = sv.mean(); Rm = U_ @ Vt_
    return s_*Rm, x.mean(0) - (s_*Rm) @ S.mean(1)
core0 = [0] + [q for q in range(K) if hgt[q] >= 0.85]
okc = ~np.isnan(Dn[:, core0, 0]).any(1); idx = np.nonzero(okc)[0]
Wc = Dn[idx][:, core0]; Fc = len(idx); W = np.concatenate([Wc[:, :, 0], Wc[:, :, 1]], 0); W0 = W - W.mean(1, keepdims=True)
U, s, Vt = np.linalg.svd(W0, full_matrices=False); Mh = U[:, :3]*np.sqrt(s[:3]); Sh = np.sqrt(s[:3])[:, None]*Vt[:3]
Arows, b = [], []
for f_ in range(Fc):
    mx, my = Mh[f_], Mh[Fc+f_]; Arows += [gv(mx, mx)-gv(my, my), gv(mx, my)]; b += [0, 0]
    Arows.append(gv(mx, mx)); b.append(1)
l = np.linalg.lstsq(np.array(Arows), np.array(b), rcond=None)[0]; Lm = np.array([[l[0], l[1], l[2]], [l[1], l[3], l[4]], [l[2], l[4], l[5]]])
ev, evec = np.linalg.eigh(Lm)
print(f"\nmetric core {core0}: Lm eigenvalues {np.round(ev, 4)}")
if (ev > 0).all():
    S_core = np.linalg.inv(evec*np.sqrt(ev)) @ Sh
    cams = {}
    for n, c in enumerate(idx): cams[c] = so_camera(S_core, Dn[c, core0])
    rc = np.median([np.hypot(*((cams[c][0] @ S_core).T + cams[c][1] - Dn[c, core0]).T).mean() for c in idx])
    print(f"  core fit with scaled-orthographic cameras: median residual {rc:.4f} boat heights over {Fc} crops")
    print("landmark | height | residual as ONE fixed 3D point under metric cameras (boat heights)")
    for q in range(K):
        if q in core0: continue
        obs = [c for c in idx if not np.isnan(Dn[c, q, 0])]
        if len(obs) < 12: continue
        Am = np.concatenate([cams[c][0] for c in obs]); bm = np.concatenate([Dn[c, q] - cams[c][1] for c in obs])
        X3 = np.linalg.lstsq(Am, bm, rcond=None)[0]; r = np.array([np.hypot(*(cams[c][0] @ X3 + cams[c][1] - Dn[c, q])) for c in obs])
        print(f"  L{q:<2d}  h {hgt[q]:.2f}   median {np.median(r):.4f}  p90 {np.percentile(r, 90):.4f}   n={len(obs)}")
else:
    print("  metric upgrade not positive definite with this core; cameras stay affine")

# ---- view: every landmark coloured by its metric-camera residual (green = rides with the hull+mast frame, red = moves)
if (ev > 0).all():
    resq = {}
    for q in range(K):
        if q in core0: resq[q] = 0.0; continue
        obs = [c for c in idx if not np.isnan(Dn[c, q, 0])]
        if len(obs) < 12: continue
        Am = np.concatenate([cams[c][0] for c in obs]); bm = np.concatenate([Dn[c, q] - cams[c][1] for c in obs])
        X3 = np.linalg.lstsq(Am, bm, rcond=None)[0]; resq[q] = float(np.median([np.hypot(*(cams[c][0] @ X3 + cams[c][1] - Dn[c, q])) for c in obs]))
    def colr(r): t = float(np.clip(r/0.08, 0, 1)); return (40, int(220*(1-t)+40*t), int(60*(1-t)+230*t))
    T = 240; tiles = []
    for c in rng.choice(idx, min(10, len(idx)), replace=False):
        im = cv2.resize(np.ascontiguousarray(X[crops[c]]), (T, T)); sc = T/R
        for q in range(K):
            if np.isnan(D[c, q, 0]) or q not in resq: continue
            pt = (int(D[c, q, 0]*sc), int(D[c, q, 1]*sc))
            if q in core0: cv2.drawMarker(im, pt, (255, 255, 255), cv2.MARKER_SQUARE, 9, 2)
            cv2.circle(im, pt, 4, colr(resq[q]), -1); cv2.putText(im, str(q), (pt[0]+6, pt[1]-2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im)
    g = np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:])]); hd = np.full((22, g.shape[1], 3), 255, np.uint8)
    cv2.putText(hd, "metric-camera test: white square = rigid core (masthead + hull); dot colour = how much the point moves vs that frame (green 0 -> red >= 0.08 boat heights)", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.imwrite(a.out.replace(".png", "_metric.png"), np.vstack([hd, g])); print("wrote metric view")
