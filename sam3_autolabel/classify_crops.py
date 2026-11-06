"""Class (Brown 420 vs Zim FJ) for every cached crop, before fitting.
(1) clsnet2.pt (boat_class.ClassNet; trained on unsupervised design-clustering labels, artwork-based) on each crop.
(2) Cross-check: logistic on the chained-DINO mean boat token, trained on clsnet's confident calls (p >= 0.9), held
out by WINDOW. Final class = both agree and clsnet p >= 0.7, else 'unsure' (left out of class-specific fits).
Writes crops224_class.npy: 0 = FJ, 1 = 420, -1 = unsure; and a gallery per class."""
import os, pickle, numpy as np, cv2, torch, torch.nn.functional as F
os.environ.setdefault("XFORMERS_DISABLED", "1")
from boat_class import ClassNet, crop_tensor, NAMES
H = __import__("os").environ.get("HARVEST_DIR", "/path/to/workspace/harvest_run"); R = 224; G = 32; dev = "cuda"
X = np.load(f"{H}/crops224.npy", mmap_mode="r"); BM = np.load(f"{H}/crops224_masks_dec.npy", mmap_mode="r"); keys = pickle.load(open(f"{H}/crops224_keys.pkl", "rb")); N = len(X)
net = ClassNet().to(dev); ck = torch.load(f"{H}/clsnet2.pt", map_location=dev); net.load_state_dict(ck["model"] if "model" in ck else ck); net.eval()
P1 = np.zeros((N, 2), np.float32)
with torch.no_grad():
    for s in range(0, N, 128):
        idx = range(s, min(N, s+128))
        x = torch.stack([crop_tensor(np.ascontiguousarray(X[i]), np.unpackbits(BM[i])[:R*R].reshape(R, R).astype(bool)) for i in idx]).to(dev)
        P1[s:s+len(idx)] = torch.softmax(net(x), 1).cpu().numpy()
c1 = P1.argmax(1); conf = P1.max(1)
print(f"class net: FJ {np.sum((c1 == 0) & (conf >= 0.7))}, 420 {np.sum((c1 == 1) & (conf >= 0.7))}, unsure {np.sum(conf < 0.7)} of {N}", flush=True)
m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", source="github", verbose=False).to(dev).eval(); m.load_state_dict(torch.load(f"{H}/ibot_snaps/ibot_chain_s08000.pt", map_location=dev)["teacher"])
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
E = np.zeros((N, 384), np.float32)
with torch.no_grad():
    for s in range(0, N, 64):
        idx = list(range(s, min(N, s+64))); x = np.stack([cv2.resize(np.ascontiguousarray(X[i]), (448, 448), interpolation=cv2.INTER_CUBIC) for i in idx])
        t = torch.from_numpy(np.ascontiguousarray(x[..., ::-1])).to(dev).permute(0, 3, 1, 2).float()/255.0
        with torch.autocast("cuda"): f = F.normalize(m.forward_features((t-mean)/std)["x_norm_patchtokens"].float(), dim=-1).cpu().numpy()
        for j, i in enumerate(idx):
            mk = cv2.resize(np.unpackbits(BM[i])[:R*R].reshape(R, R).astype(np.float32), (G, G), interpolation=cv2.INTER_AREA).ravel() >= 0.5
            E[i] = f[j][mk].mean(0) if mk.sum() >= 3 else f[j].mean(0)
E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
win = np.array([k[0] for k in keys]); held = (win % 5) == 0; lab = (conf >= 0.9)
Xt = torch.tensor(np.c_[E, np.ones(N)], device=dev, dtype=torch.float32); Yt = torch.tensor(c1, device=dev, dtype=torch.float32)
w = torch.zeros(385, device=dev, requires_grad=True); opt = torch.optim.Adam([w], lr=0.05); tr_ = torch.tensor(lab & ~held, device=dev)
pw = (Yt[tr_] == 0).float().sum()/(Yt[tr_] == 1).float().sum().clamp(min=1)
for it in range(400):
    loss = F.binary_cross_entropy_with_logits(Xt[tr_] @ w, Yt[tr_], pos_weight=pw) + 1e-4*(w[:-1]**2).sum(); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad(): p2 = torch.sigmoid(Xt @ w).cpu().numpy()
c2 = (p2 > 0.5).astype(int); te = lab & held
print(f"DINO cross-check, held-out windows (class net confident): agreement {np.mean(c2[te] == c1[te]):.3f} on {te.sum()} crops (FJ {np.mean(c2[te & (c1 == 0)] == 0):.3f}, 420 {np.mean(c2[te & (c1 == 1)] == 1):.3f})", flush=True)
cls = np.where((conf >= 0.7) & (c1 == c2), c1, -1)
print(f"final: FJ {np.sum(cls == 0)}, 420 {np.sum(cls == 1)}, unsure/disagree {np.sum(cls == -1)}  (all crops agreement {np.mean(c1 == c2):.3f})", flush=True)
np.save(f"{H}/crops224_class.npy", cls.astype(np.int8)); np.save(f"{H}/crops224_class_p.npy", np.c_[P1, p2])
rng = np.random.default_rng(1); T = 130; rows = []
for k, nm in ((1, "Brown 420"), (0, "Zim FJ"), (-1, "unsure / disagree")):
    sel = rng.choice(np.nonzero(cls == k)[0], min(10, len(np.nonzero(cls == k)[0])), replace=False); r_ = np.hstack([cv2.resize(np.ascontiguousarray(X[i]), (T, T)) for i in sel])
    cv2.putText(r_, nm, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA); rows.append(r_)
cv2.imwrite(f"{H}/class_gallery.png", np.vstack(rows)); print("wrote")
