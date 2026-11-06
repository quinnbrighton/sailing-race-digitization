"""Boat mask decoder on the FROZEN chained backbone: crop -> full-resolution boat mask.

Targets are the SAM masks of the crops (automatic, not human), minus the crops the user rejected in review (bad
masks / not sailboats). Split by TRACK: 10% of tracks never seen in training. The decoder is a small U-Net on the
224 px image whose bottleneck receives the backbone's 32x32 patch features (from a 448 px pass), so the coarse
'what is boat' comes from the backbone and the pixel-exact edge from the image. Loss: BCE + soft dice.
"""
from __future__ import annotations
import argparse, os, pickle, time
os.environ.setdefault("XFORMERS_DISABLED", "1")
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ap = argparse.ArgumentParser()
ap.add_argument("--crops", required=True); ap.add_argument("--keys", required=True); ap.add_argument("--backbone", required=True)
ap.add_argument("--exclude", default=""); ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--coords", action="store_true", help="add x,y coordinate channels: crops are centred on the target boat, so this lets the decoder pick THE boat at the centre instead of every boat in view")
ap.add_argument("--tip", action="store_true", help="add a heatmap channel at the target boat's masthead tip (crops224_tips.npy, from the tip embedding): segment the boat whose mast that is")
ap.add_argument("--crowd", type=float, default=0.0, help="probability of pasting a second boat (cut from another training crop by its mask, shifted sideways) BEHIND the target; the target mask is unchanged, so only the tip prompt says which boat to segment")
ap.add_argument("--bs", type=int, default=16); ap.add_argument("--lr", type=float, default=1e-3)
a = ap.parse_args(); dev = "cuda"; R = 224
X = np.load(a.crops, mmap_mode="r"); keys = pickle.load(open(a.keys, "rb")); MK = np.load(a.crops.replace(".npy", "_masks.npy"), mmap_mode="r"); N = len(X)
excl = set(np.load(a.exclude).tolist()) if a.exclude else set()
tr_ = np.array([hash((k[0], k[2])) % 10 for k in keys]); test = (tr_ == 0)
train_idx = np.array([i for i in range(N) if not test[i] and i not in excl]); test_idx = np.array([i for i in range(N) if test[i] and i not in excl])
print(f"train {len(train_idx)}  held-out-track test {len(test_idx)}  excluded {len(excl)}", flush=True)
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
bb = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", source="github", verbose=False).to(dev).eval()
bb.load_state_dict(torch.load(a.backbone, map_location=dev)["teacher"])
for p in bb.parameters(): p.requires_grad = False
def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
class Dec(nn.Module):
    def __init__(s, w=32, cin=3):
        super().__init__()
        s.e1, s.e2, s.e3 = blk(cin, w), blk(w, 2*w), blk(2*w, 4*w)                  # 224, 112, 56
        s.fp = nn.Conv2d(384, 4*w, 1); s.mid = blk(8*w, 4*w)                      # 28: image + backbone
        s.d3, s.d2, s.d1 = blk(8*w, 2*w), blk(4*w, w), blk(2*w, w); s.out = nn.Conv2d(w, 1, 1)
        s.u3, s.u2, s.u1 = (nn.ConvTranspose2d(4*w, 4*w, 2, 2), nn.ConvTranspose2d(2*w, 2*w, 2, 2), nn.ConvTranspose2d(w, w, 2, 2))
    def forward(s, x, f):
        e1 = s.e1(x); e2 = s.e2(F.max_pool2d(e1, 2)); e3 = s.e3(F.max_pool2d(e2, 2)); b = F.max_pool2d(e3, 2)
        fb = F.interpolate(s.fp(f), size=b.shape[-2:], mode="bilinear", align_corners=False)
        m = s.mid(torch.cat([b, fb], 1))
        d3 = s.d3(torch.cat([s.u3(m), e3], 1)); d2 = s.d2(torch.cat([s.u2(d3), e2], 1)); d1 = s.d1(torch.cat([s.u1(d2), e1], 1))
        return s.out(d1)
CIN = 3 + (2 if a.coords else 0) + (1 if a.tip else 0)
TIPS = torch.from_numpy(np.load(a.crops.replace(".npy", "_tips.npy"))[:, :2]).to(dev) if a.tip else None
def tip_map(idx, flip=None):
    t = TIPS[torch.as_tensor(np.asarray(idx), device=dev)].clone()
    if flip is not None: t[torch.as_tensor(flip, device=dev), 0] = R-1-t[torch.as_tensor(flip, device=dev), 0]
    g = torch.arange(R, device=dev).float()
    return torch.exp(-((g[None, None, :]-t[:, 0, None, None])**2 + (g[None, :, None]-t[:, 1, None, None])**2)/(2*6.0**2))[:, None]
yy_, xx_ = torch.meshgrid(torch.linspace(-1, 1, R, device=dev), torch.linspace(-1, 1, R, device=dev), indexing="ij"); COORD = torch.stack([xx_, yy_])[None]
def with_coords(xn, idx=None, flip=None):
    parts = [xn] + ([COORD.expand(len(xn), -1, -1, -1)] if a.coords else []) + ([tip_map(idx, flip)] if a.tip else [])
    return torch.cat(parts, 1)
dec = Dec(cin=CIN).to(dev); opt = torch.optim.AdamW(dec.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.1)
def batch(idx, aug):
    ims = np.stack([np.ascontiguousarray(X[i]) for i in idx]); ms = np.stack([np.unpackbits(MK[i])[:R*R].reshape(R, R) for i in idx]).astype(np.float32)
    fl = np.zeros(len(idx), bool)
    if aug and a.crowd > 0:
        for b in range(len(idx)):
            if np.random.rand() >= a.crowd: continue
            o = int(train_idx[np.random.randint(len(train_idx))]); oim = np.ascontiguousarray(X[o]); om = np.unpackbits(MK[o])[:R*R].reshape(R, R).astype(bool)
            dx = int(np.random.choice([-1, 1])*np.random.randint(40, 110)); dy = int(np.random.randint(-25, 26)); sc = np.random.uniform(0.7, 1.15)
            M_ = np.float32([[sc, 0, (1-sc)*R/2+dx], [0, sc, (1-sc)*R/2+dy]])
            oimw = cv2.warpAffine(oim, M_, (R, R), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); omw = cv2.warpAffine(om.astype(np.uint8), M_, (R, R), flags=cv2.INTER_NEAREST) > 0
            put = omw & (ms[b] < 0.5); ims[b][put] = oimw[put]          # behind the target: never covers target pixels
    if aug:
        fl = np.random.rand(len(idx)) < 0.5; ims[fl] = ims[fl][:, :, ::-1]; ms[fl] = ms[fl][:, :, ::-1]
    global LAST; LAST = (np.asarray(idx), fl)
    x = torch.from_numpy(np.ascontiguousarray(ims[..., ::-1])).to(dev).permute(0, 3, 1, 2).float()/255.0
    if aug: x = (x*torch.empty(len(idx), 1, 1, 1, device=dev).uniform_(0.7, 1.3) + torch.empty(len(idx), 3, 1, 1, device=dev).uniform_(-0.08, 0.08)).clamp(0, 1)
    xn = (x-mean)/std
    with torch.no_grad(), torch.autocast("cuda"):
        f = bb.forward_features(F.interpolate(xn, size=448, mode="bicubic", align_corners=False))["x_norm_patchtokens"]
    f = f.float().reshape(len(idx), 32, 32, 384).permute(0, 3, 1, 2)
    return xn, f, torch.from_numpy(np.ascontiguousarray(ms)).to(dev)[:, None]
def scores(logit, m):
    p = (logit > 0).float(); inter = (p*m).sum((1, 2, 3)); uni = ((p+m) > 0).float().sum((1, 2, 3))
    return (inter/uni.clamp(min=1)).cpu().numpy()
rng = np.random.default_rng(0); t0 = time.time()
for step in range(a.steps):
    dec.train(); xn, f, m = batch(rng.choice(train_idx, a.bs), True)
    lo = dec(with_coords(xn, *LAST), f); pr = torch.sigmoid(lo)
    dice = 1 - (2*(pr*m).sum((1, 2, 3))+1)/(pr.sum((1, 2, 3))+m.sum((1, 2, 3))+1)
    loss = F.binary_cross_entropy_with_logits(lo, m) + dice.mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if step % 250 == 0 or step == a.steps-1:
        dec.eval(); ious = []
        with torch.no_grad():
            for s in range(0, min(len(test_idx), 480), 32):
                xn, f, m = batch(test_idx[s:s+32], False); ious.append(scores(dec(with_coords(xn, *LAST), f), m))
        print(f"step {step:5d}  loss {float(loss):.4f}  held-out-track IoU vs SAM {np.concatenate(ious).mean():.3f}  {time.time()-t0:.0f}s", flush=True)
torch.save(dict(dec=dec.state_dict(), backbone=a.backbone, coords=a.coords, tip=a.tip), a.out); print(f"saved {a.out}")
