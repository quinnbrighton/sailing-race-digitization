"""Verify that consecutive crops of a track are the SAME boat before any track-based step uses them.
Per consecutive pair: (1) optical-flow survival = fraction of boat-mask points whose forward-backward flow agrees
(<2 px) -- an identity switch breaks the flow; (2) DINO appearance = cosine of the mean boat-token embedding (sail
number, livery, crew); (3) class agreement (420 vs FJ). Thresholds from a control of different-boat pairs taken from
the same video window. Tracks are cut at failed pairs -> crops224_segment.npy (verified same-boat segment id per crop)."""
import os, pickle, collections, numpy as np, cv2, torch, torch.nn.functional as F
os.environ.setdefault("XFORMERS_DISABLED", "1")
import part_region_assign as PRA
H = "/path/to/workspace/harvest_run"; R = 224; G = 32; dev = "cuda"
X = np.load(f"{H}/crops224.npy", mmap_mode="r"); keys = pickle.load(open(f"{H}/crops224_keys.pkl", "rb")); N = len(X)
BM = np.load(f"{H}/crops224_masks_dec.npy", mmap_mode="r"); CLS = np.load(f"{H}/crops224_class.npy"); FL = np.load(f"{H}/flow_cache.npy", mmap_mode="r")
by = collections.defaultdict(list)
for i, k in enumerate(keys): by[(k[0], k[2])].append(i)
tracks = [sorted(v, key=lambda q: keys[q][1]) for v in by.values()]
pairs = [(t[q], t[q+1]) for t in tracks for q in range(len(t)-1)]; hop = {p_: h for h, p_ in enumerate(pairs)}
# (2) appearance embeddings
m = PRA._model(); mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
E = np.zeros((N, 384), np.float32)
with torch.no_grad():
    for s in range(0, N, 64):
        ii = list(range(s, min(N, s+64))); x = np.stack([cv2.resize(np.ascontiguousarray(X[i]), (448, 448), interpolation=cv2.INTER_CUBIC) for i in ii])
        t = torch.from_numpy(np.ascontiguousarray(x[..., ::-1])).to(dev).permute(0, 3, 1, 2).float()/255.0
        with torch.autocast("cuda"): f = F.normalize(m.forward_features((t-mean)/std)["x_norm_patchtokens"].float(), dim=-1).cpu().numpy()
        for j, i in enumerate(ii):
            mk = cv2.resize(np.unpackbits(BM[i])[:R*R].reshape(R, R).astype(np.float32), (G, G), interpolation=cv2.INTER_AREA).ravel() >= 0.5
            E[i] = f[j][mk].mean(0) if mk.sum() >= 3 else f[j].mean(0)
E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
def samp(f, x, y): return cv2.remap(f, x.astype(np.float32).reshape(1, -1), y.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0]
def flow_survival(i, j):
    h = hop[(i, j)]; fab, fba = FL[h, 0].astype(np.float32), FL[h, 1].astype(np.float32)
    mk = np.unpackbits(BM[i])[:R*R].reshape(R, R).astype(bool); ys, xs = np.nonzero(mk[::4, ::4]); x = xs*4.0; y = ys*4.0
    if len(x) < 10: return np.nan
    d = samp(fab, x, y); xb, yb = x + d[:, 0], y + d[:, 1]; bk = samp(fba, np.clip(xb, 0, R-1), np.clip(yb, 0, R-1))
    ok = np.hypot(xb + bk[:, 0] - x, yb + bk[:, 1] - y) < 2.0
    mj = np.unpackbits(BM[j])[:R*R].reshape(R, R).astype(bool); xi, yi = np.clip(xb.astype(int), 0, R-1), np.clip(yb.astype(int), 0, R-1)
    return float(np.mean(ok & mj[yi, xi]))                                           # lands on the next crop's boat AND is consistent
fs = np.array([flow_survival(i, j) for i, j in pairs]); cs = np.array([float(E[i] @ E[j]) for i, j in pairs]); same_cls = np.array([CLS[i] == CLS[j] or CLS[i] < 0 or CLS[j] < 0 for i, j in pairs])
# control: different objects in the same window and frame
bywf = collections.defaultdict(list)
for i, k in enumerate(keys): bywf[(k[0], k[1])].append(i)
ctrl = [float(E[v[a_]] @ E[v[b_]]) for v in bywf.values() if len(v) >= 2 for a_ in range(len(v)) for b_ in range(a_+1, len(v))]
th_c = float(np.percentile(ctrl, 95)); th_f = 0.30
print(f"{len(pairs)} consecutive pairs; flow survival median {np.nanmedian(fs):.2f}; DINO cosine median {np.median(cs):.3f} vs different boats in the same frame median {np.median(ctrl):.3f} (95th pct {th_c:.3f})")
# identity = relative: j must be i's best DINO match among ALL boats in j's frame, and i must be j's best among all boats
# in i's frame (mutual nearest neighbour); a single-boat frame falls back to an absolute 0.90 cosine
def mnn(i, j):
    cj = bywf[(keys[j][0], keys[j][1])]; ci = bywf[(keys[i][0], keys[i][1])]
    fwd = cj[int(np.argmax([E[i] @ E[q] for q in cj]))] == j; bwd = ci[int(np.argmax([E[j] @ E[q] for q in ci]))] == i
    alone = len(cj) == 1 and len(ci) == 1
    return (fwd and bwd) and (not alone or float(E[i] @ E[j]) >= 0.90)
mn = np.array([mnn(i, j) for i, j in pairs])
print(f"mutual-nearest-neighbour identity: holds for {mn.mean():.3f} of pairs; frames with another boat present: {np.mean([len(bywf[(keys[j][0], keys[j][1])]) > 1 for _, j in pairs]):.2f}")
strong_flow = (np.nan_to_num(fs, nan=0) >= 0.8) & (cs >= 0.95)                     # flow carries the boat through: a twin elsewhere can't fake that
flow_ok = np.isnan(fs) | (fs >= th_f)                                              # flow absent (tiny mask) or not contradicting
good = same_cls & (strong_flow | (mn & flow_ok))
print(f"same boat by strong flow {strong_flow.mean():.3f}; by mutual appearance match with non-contradicting flow {(mn & flow_ok).mean():.3f}")
print(f"pairs failing: flow {np.mean(np.nan_to_num(fs, nan=0) < th_f):.3f}, identity (MNN) {np.mean(~mn):.3f}, class {np.mean(~same_cls):.3f}; all checks pass {good.mean():.3f}")
seg = np.full(N, -1, np.int64); sid = 0; bad_pairs = []
for t in tracks:
    seg[t[0]] = sid
    for q in range(len(t)-1):
        if not good[hop[(t[q], t[q+1])]]: sid += 1; bad_pairs.append((t[q], t[q+1]))
        seg[t[q+1]] = sid
    sid += 1
np.save(f"{H}/crops224_segment.npy", seg); L = np.bincount(seg[seg >= 0])
print(f"{len(tracks)} tracks -> {sid} verified same-boat segments ({len(bad_pairs)} cuts); segments with >= 3 crops: {(L >= 3).sum()}")
T = 150; rows = []; rng = np.random.default_rng(0)
for i, j in [bad_pairs[k] for k in rng.choice(len(bad_pairs), min(8, len(bad_pairs)), replace=False)]:
    h = hop[(i, j)]; a_ = cv2.resize(np.ascontiguousarray(X[i]), (T, T)); b_ = cv2.resize(np.ascontiguousarray(X[j]), (T, T))
    cv2.putText(b_, f"flow {fs[h]:.2f} cos {cs[h]:.2f}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA); rows.append(np.hstack([a_, b_, np.full((T, 6, 3), 255, np.uint8)]))
g = np.vstack([np.hstack(rows[k:k+2]) for k in range(0, len(rows) - 1, 2)]); hd = np.full((22, g.shape[1], 3), 255, np.uint8)
cv2.putText(hd, "consecutive crops of one 'track' that FAILED the same-boat check (cut there)", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
cv2.imwrite(f"{H}/track_cuts.png", np.vstack([hd, g])); print("wrote")
