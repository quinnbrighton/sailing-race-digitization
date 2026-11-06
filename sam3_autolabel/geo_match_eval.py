"""Cross-boat, cross-heading matching measured directly on geometry pairs: for view pairs (different tracks) with a
heading difference in a bin, every template hull point visible in both -> nearest-feature token in view B to the
point's token in view A; correct if within one token of where the geometry puts it in B. Hull crops, 448 input."""
import os, sys, numpy as np, cv2, torch, torch.nn.functional as F, pickle
os.environ.setdefault("XFORMERS_DISABLED", "1")
H = "/path/to/workspace/harvest_run"; dev = "cuda"; G = 32; P = 224/G
Z = np.load(f"{H}/geo_pairs.npz"); crops, pts, yaw = Z["crops"], Z["pts"], Z["yaw"]; keys = pickle.load(open(f"{H}/crops224_keys.pkl", "rb"))
trk = np.array([hash((keys[c][0], keys[c][2])) for c in crops]); X = np.load(f"{H}/crops_hull224.npy", mmap_mode="r")
held = np.array([t % 5 == 0 for t in trk])                                     # split for later held-out training runs
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
rng = np.random.default_rng(0); pairs = []
while len(pairs) < 3000:
    i, j = rng.integers(0, len(crops), 2)
    if trk[i] != trk[j]: pairs.append((i, j, abs((yaw[i] - yaw[j] + 180) % 360 - 180)))
def run(path, sub):
    m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", source="github", verbose=False).to(dev).eval(); m.load_state_dict(torch.load(path, map_location=dev)["teacher"])
    Fe = {}
    with torch.no_grad():
        for s in range(0, len(crops), 32):
            idx = list(range(s, min(len(crops), s+32))); x = np.stack([cv2.resize(np.ascontiguousarray(X[crops[k]]), (448, 448), interpolation=cv2.INTER_CUBIC) for k in idx])
            t = torch.from_numpy(np.ascontiguousarray(x[..., ::-1])).to(dev).permute(0, 3, 1, 2).float()/255.0
            f = F.normalize(m.forward_features((t-mean)/std)["x_norm_patchtokens"].float(), dim=-1).cpu().numpy()
            for a_, k in enumerate(idx): Fe[k] = f[a_]
    res = {}
    for i, j, dy in pairs:
        if not (sub(i) and sub(j)): continue
        both = ~np.isnan(pts[i, :, 0]) & ~np.isnan(pts[j, :, 0])
        if both.sum() < 3: continue
        ti = (np.clip(pts[i, both, 1]//P, 0, G-1)*G + np.clip(pts[i, both, 0]//P, 0, G-1)).astype(int)
        nn_ = (Fe[i][ti] @ Fe[j].T).argmax(1); py, px = nn_ // G, nn_ % G
        gy, gx = pts[j, both, 1]/P, pts[j, both, 0]/P; hit = (np.abs(px + 0.5 - gx) <= 1.5) & (np.abs(py + 0.5 - gy) <= 1.5)
        b = "0-25" if dy < 25 else ("25-50" if dy < 50 else ("50-90" if dy < 90 else "90+"))
        res.setdefault(b, []).extend(hit.tolist())
    return {b: (np.mean(v), len(v)) for b, v in sorted(res.items())}
for name, path in (("best before (chain s08000)", f"{H}/ibot_snaps/ibot_chain_s08000.pt"), ("hull-only (s04000)", f"{H}/ibot_hull_s04000.pt"), ("geometry-paired (s04000)", f"{H}/ibot_geo_s04000.pt")):
    r = run(path, lambda k: True)
    print(f"{name:28s} " + "  ".join(f"dHeading {b}: {v[0]:.3f} (n={v[1]})" for b, v in r.items()), flush=True)
