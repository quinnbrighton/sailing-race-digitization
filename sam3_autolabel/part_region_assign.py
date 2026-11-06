"""Region centroids (soft keypoints) for any crops: DINO part classes (part_token_w) + per-part regions (part_regions.npz).
region ids: hull 0-15, main 16-39, jib 40-51. Returns {crop: {rid: (u, v, n_tokens)}} in crop224 pixels."""
import os, numpy as np, cv2, torch, torch.nn.functional as F
os.environ.setdefault("XFORMERS_DISABLED", "1")
H = __import__("os").environ.get("HARVEST_DIR", "/path/to/workspace/harvest_run"); G = 32; P = 224/G; dev = "cuda"
OFF = {1: 0, 2: 16, 3: 40}; _m = None
def _model():
    global _m
    if _m is None:
        _m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", source="github", verbose=False).to(dev).eval()
        _m.load_state_dict(torch.load(os.environ.get("DINO_BACKBONE", f"{H}/ibot_snaps/ibot_chain_s08000.pt"), map_location=dev)["teacher"])
    return _m
def centroids(crops, min_tok=2):
    X = np.load(f"{H}/crops224.npy", mmap_mode="r"); Z = np.load(f"{H}/part_regions.npz"); W = torch.tensor(Z["W"], device=dev)
    cent = {1: torch.tensor(Z["hull"], device=dev), 2: torch.tensor(Z["main"], device=dev), 3: torch.tensor(Z["jib"], device=dev)}
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    yy, xx = np.mgrid[0:G, 0:G]; out = {}; m = _model(); crops = list(crops)
    for s in range(0, len(crops), 32):
        idx = crops[s:s+32]; x = np.stack([cv2.resize(np.ascontiguousarray(X[i]), (448, 448), interpolation=cv2.INTER_CUBIC) for i in idx])
        t = torch.from_numpy(np.ascontiguousarray(x[..., ::-1])).to(dev).permute(0, 3, 1, 2).float()/255.0
        with torch.no_grad():
            with torch.autocast("cuda"): f = m.forward_features((t-mean)/std)["x_norm_patchtokens"]
            f = F.normalize(f.float(), dim=-1); cl = (torch.cat([f, torch.ones(*f.shape[:2], 1, device=dev)], -1) @ W).argmax(-1)
            for j, i in enumerate(idx):
                d = {}
                for k in (1, 2, 3):
                    sel = (cl[j] == k).nonzero()[:, 0]
                    if len(sel) == 0: continue
                    r_ = (f[j, sel] @ cent[k].T).argmax(1).cpu().numpy(); sel = sel.cpu().numpy()
                    for rr in np.unique(r_):
                        tk = sel[r_ == rr]
                        if len(tk) >= min_tok: d[int(rr + OFF[k])] = ((xx.ravel()[tk].mean() + 0.5)*P, (yy.ravel()[tk].mean() + 0.5)*P, len(tk))
                out[int(i)] = d
    return out

def classmaps(crops):
    """DINO part class per token (32x32): 0 background, 1 hull, 2 main, 3 jib."""
    X = np.load(f"{H}/crops224.npy", mmap_mode="r"); W = torch.tensor(np.load(f"{H}/part_regions.npz")["W"], device=dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    m = _model(); out = {}; crops = list(crops)
    for s in range(0, len(crops), 32):
        idx = crops[s:s+32]; x = np.stack([cv2.resize(np.ascontiguousarray(X[i]), (448, 448), interpolation=cv2.INTER_CUBIC) for i in idx])
        t = torch.from_numpy(np.ascontiguousarray(x[..., ::-1])).to(dev).permute(0, 3, 1, 2).float()/255.0
        with torch.no_grad():
            with torch.autocast("cuda"): f = m.forward_features((t-mean)/std)["x_norm_patchtokens"]
            cl = (torch.cat([F.normalize(f.float(), dim=-1), torch.ones(*f.shape[:2], 1, device=dev)], -1) @ W).argmax(-1).cpu().numpy()
        for j, i in enumerate(idx): out[int(i)] = cl[j].reshape(G, G).astype(np.int8)
    return out
