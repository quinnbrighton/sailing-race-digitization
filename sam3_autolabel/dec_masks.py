"""Boat masks for every crop from the approved tip-prompted decoder (mask_head_tip.pt), same packed format and order
as crops224_masks.npy. Crops with no visible tip (crops224_notip.npy) get an empty mask and are excluded anyway."""
import os, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, cv2
os.environ.setdefault("XFORMERS_DISABLED", "1")
H = __import__("os").environ.get("HARVEST_DIR", "/path/to/workspace/harvest_run"); dev = "cuda"; R = 224
X = np.load(f"{H}/crops224.npy", mmap_mode="r"); TIPS = np.load(f"{H}/crops224_tips.npy"); notip = set(np.load(f"{H}/crops224_notip.npy").tolist()); N = len(X)
src = open("mask_head.py").read(); exec(compile(src[src.index("def blk"):src.index("CIN = ")], "mh", "exec"))
ck = torch.load(f"{H}/mask_head_tip.pt", map_location=dev); assert ck["tip"] and not ck["coords"]
dec = Dec(cin=4).to(dev); dec.load_state_dict(ck["dec"]); dec.eval()
bb = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", source="github", verbose=False).to(dev).eval(); bb.load_state_dict(torch.load(ck["backbone"], map_location=dev)["teacher"])
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
g = torch.arange(R, device=dev).float(); out = np.zeros((N, (R*R+7)//8), np.uint8); area = np.zeros(N)
with torch.no_grad():
    for s in range(0, N, 32):
        idx = np.arange(s, min(N, s+32)); ims = np.stack([np.ascontiguousarray(X[i]) for i in idx])
        x = torch.from_numpy(np.ascontiguousarray(ims[..., ::-1])).to(dev).permute(0, 3, 1, 2).float()/255.0; xn = (x-mean)/std
        with torch.autocast("cuda"): f = bb.forward_features(F.interpolate(xn, size=448, mode="bicubic", align_corners=False))["x_norm_patchtokens"]
        tt = torch.from_numpy(TIPS[idx, :2]).to(dev)
        tip = torch.exp(-((g[None, None, :]-tt[:, 0, None, None])**2 + (g[None, :, None]-tt[:, 1, None, None])**2)/(2*36.0))[:, None]
        p = (torch.sigmoid(dec(torch.cat([xn, tip], 1), f.float().reshape(len(idx), 32, 32, 384).permute(0, 3, 1, 2)))[:, 0] > 0.5).cpu().numpy()
        for j, i in enumerate(idx):
            m = p[j] if i not in notip else np.zeros((R, R), bool); out[i] = np.packbits(m.ravel()); area[i] = m.mean()
np.save(f"{H}/crops224_masks_dec.npy", out)
sam = np.array([np.unpackbits(np.load(f"{H}/crops224_masks.npy", mmap_mode="r")[i])[:R*R].mean() for i in range(0, N, 50)])
print(f"decoder masks for {N - len(notip)} crops with a visible tip; mean boat area {area[[i for i in range(N) if i not in notip]].mean():.3f} (SAM sample {sam.mean():.3f})")
