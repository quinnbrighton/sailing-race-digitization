"""Small CNN: is this bright spot a stationary buoy? 48x48 patches, balanced batches, flips/rot90/brightness jitter.
Test = later frames of the shot (>= 110); reports AP and precision/recall at the operating threshold."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, sys
W = "/path/to/workspace"; Z = np.load(f"{W}/harvest_night/buoy_patches_shot2_v2.npz"); X, Y, T = Z["X"], Z["Y"], Z["T"]
dev = "cuda"; torch.manual_seed(0); rng = np.random.default_rng(0)
tr = np.nonzero((T < 110) & (Y >= 0))[0]; te = np.nonzero((T >= 110) & (Y >= 0))[0]; trp = tr[Y[tr] == 1]; trn = tr[Y[tr] == 0]
class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(96, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        s.h = nn.Linear(128, 1)
    def forward(s, x): return s.h(s.f(x).flatten(1)).squeeze(1)
def prep(x): return torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float()/255.0
def aug(x):
    if rng.random() < 0.5: x = x[:, :, ::-1]
    if rng.random() < 0.5: x = x[:, ::-1]
    x = np.rot90(x, rng.integers(0, 4), axes=(1, 2)); return np.ascontiguousarray(np.clip(x*rng.uniform(0.8, 1.2) + rng.uniform(-15, 15), 0, 255).astype(np.uint8))
net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
def evaluate(idx):
    net.eval(); out = []
    with torch.no_grad():
        for b in range(0, len(idx), 2048): out.append(torch.sigmoid(net(prep(X[idx[b:b + 2048]]))).cpu().numpy())
    net.train(); return np.concatenate(out)
def ap(s, y):
    o = np.argsort(-s); y = y[o]; tp = np.cumsum(y); prec = tp/np.arange(1, len(y) + 1); return float((prec*y).sum()/max(y.sum(), 1))
for it in range(4000):
    bp = rng.choice(trp, 48); bn = rng.choice(trn, 272); xb = np.concatenate([X[bp], X[bn]]); yb = torch.tensor([1]*48 + [0]*272, dtype=torch.float32, device=dev)
    loss = F.binary_cross_entropy_with_logits(net(prep(aug(xb))), yb, pos_weight=torch.tensor(272/48*0.5, device=dev)); opt.zero_grad(); loss.backward(); opt.step()
    if it % 1000 == 999:
        s = evaluate(te); y = Y[te]; base = y.mean()
        th = np.sort(s[y == 1])[int(0.1*y.sum())]                                       # threshold keeping 90% of test buoys
        print(f"it {it + 1}: test AP {ap(s, y):.3f} (chance {base:.4f}); at 90% recall precision {y[s >= th].mean():.3f}; at p>0.5: recall {np.mean(s[y == 1] > 0.5):.3f} precision {y[s > 0.5].mean() if (s > 0.5).any() else 0:.3f}", flush=True)
torch.save(net.state_dict(), f"{W}/harvest_night/buoy_cnn_v2.pt"); print("saved")
