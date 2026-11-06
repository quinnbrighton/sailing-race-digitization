"""Held-out cross-boat correspondence in 3D: for pairs of views from DIFFERENT verified segments (geo3d_heldout.npz,
never trained on), each token with a 3D position is matched to its nearest-feature boat token in the other view;
correct if the matched token is on the same part and within 0.30 m in 3D. Per part and overall."""
import sys, numpy as np, cv2, torch, torch.nn.functional as F, os
os.environ.setdefault("XFORMERS_DISABLED", "1")
H = "/path/to/workspace/harvest_run"; dev = "cuda"
HF = os.environ.get("HELDOUT", "geo3d_heldout.npz"); ALLC = os.environ.get("ALL_CANDIDATES", "0") == "1"
Z = np.load(f"{H}/{HF}"); crops, part, xyz = Z["crops"], Z["part"], Z["xyz"].astype(np.float32); SEG = np.load(f"{H}/crops224_segment.npy")
X = np.load(f"{H}/crops224.npy", mmap_mode="r"); mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
rng = np.random.default_rng(0); pairs = []
while len(pairs) < 1500:
    i, j = rng.integers(0, len(crops), 2)
    if SEG[crops[i]] != SEG[crops[j]]: pairs.append((i, j))
for lab, path in [a.split("=", 1) for a in sys.argv[1:]]:
    m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", source="github", verbose=False).to(dev).eval()
    if path != "stock": m.load_state_dict(torch.load(path, map_location=dev)["teacher"])
    Fe = np.zeros((len(crops), 1024, 384), np.float16)
    with torch.no_grad():
        for s in range(0, len(crops), 32):
            x = np.stack([cv2.resize(np.ascontiguousarray(X[c]), (448, 448), interpolation=cv2.INTER_CUBIC) for c in crops[s:s+32]])
            t = torch.from_numpy(np.ascontiguousarray(x[..., ::-1])).to(dev).permute(0, 3, 1, 2).float()/255.0
            Fe[s:s+32] = F.normalize(m.forward_features((t-mean)/std)["x_norm_patchtokens"].float(), dim=-1).cpu().numpy()
    hits = {1: [], 2: [], 3: []}; wat = []; mis = []; rung = []
    for i, j in pairs:
        qa = np.nonzero(part[i] > 0)[0]; cb = np.arange(1024) if ALLC else np.nonzero(part[j] > 0)[0]
        if len(qa) < 5 or len(cb) < 5: continue
        nn_ = cb[(Fe[i][qa].astype(np.float32) @ Fe[j][cb].astype(np.float32).T).argmax(1)]
        ok = (part[j][nn_] == part[i][qa]) & (np.linalg.norm(xyz[j][nn_] - xyz[i][qa], axis=1) < 0.30)
        for k in (1, 2, 3): hits[k].extend(ok[part[i][qa] == k].tolist())
        wat.extend((part[j][nn_] == 0).tolist())
        islab = part[j][nn_] > 0; far = islab & ((part[j][nn_] != part[i][qa]) | (np.linalg.norm(xyz[j][nn_] - xyz[i][qa], axis=1) > 1.0))
        mis.extend(far.tolist()); rung.extend((far & (np.abs(nn_//32 - qa//32) <= 2)).tolist())
    allh = sum(hits.values(), [])
    print(f"{lab:28s} held-out cross-boat 3D match (same part, < 0.30 m): all {np.mean(allh):.3f}   hull {np.mean(hits[1]):.3f}  main {np.mean(hits[2]):.3f}  jib {np.mean(hits[3]):.3f}  ({len(allh)} tokens; boat tokens matched to water {np.mean(wat):.3f})  misfire (>1 m or other part) {np.mean(mis):.3f}, same-rung misfire {np.mean(rung):.3f}", flush=True)
    del m; torch.cuda.empty_cache()
