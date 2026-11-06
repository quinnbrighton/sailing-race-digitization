"""Heading-aware head on frozen DINO tokens. Labels: image-plane BOW direction of the 211 human-approved fits
(csm_harvest.npz, hull band 0 = bow, band 4 = stern; vector stern-centroid -> bow-centroid). Mirror flips (label x
negated) keep left/right balanced; scale/shift jitter because these fit crops are framed differently from SAM crops.
Tests: split.json held-out windows; the sequence clip's track motion (independent of the model).
Then: predict on harvest_run crops224, 12 bins x 20 examples, each next to its 3 nearest APPROVED neighbours in the
head's embedding.   usage: heading_probe.py"""
import os, json, pickle, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
os.environ.setdefault("XFORMERS_DISABLED", "1")
W = "/path/to/workspace"; H = f"{W}/harvest_run"; HS = os.environ.get("SEQ_DIR", f"{W}/harvest_seq"); dev = "cuda"; SEED_ = int(os.environ.get("SEED", "0")); torch.manual_seed(SEED_); rng = np.random.default_rng(SEED_)
Z = np.load(f"{H}/csm_harvest.npz"); IMG, REG = Z["img"], Z["reg"]; sp = json.load(open(f"{H}/split.json"))
lab = np.full((len(IMG), 2), np.nan)
for n in range(len(IMG)):
    ys, xs = np.nonzero(REG[n] == 0); ys2, xs2 = np.nonzero(REG[n] == 4)
    if len(xs) < 5: ys, xs = np.nonzero(REG[n] == 1)
    if len(xs2) < 5: ys2, xs2 = np.nonzero(REG[n] == 3)
    if len(xs) >= 5 and len(xs2) >= 5: lab[n] = [xs.mean() - xs2.mean(), ys.mean() - ys2.mean()]
ok = np.linalg.norm(lab, axis=1) > 3; tr = np.array([i for i in sp["train_idx"] if ok[i]]); te = np.array([i for i in sp["test_idx"] if ok[i]])
lab = lab/np.maximum(np.linalg.norm(lab, axis=1, keepdims=True), 1e-9)
print(f"labels: {ok.sum()} of {len(IMG)} approved fits have a readable bow->stern axis; train {len(tr)}, held-out {len(te)}")
m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", source="github", verbose=False).to(dev).eval()
m.load_state_dict(torch.load(f"{H}/ibot_rig_s02000.pt", map_location=dev)["teacher"])
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
@torch.no_grad()
def tokens(bgr):                                              # list of HxWx3 BGR uint8 -> (N, 384, 16, 16)
    x = np.stack([cv2.resize(np.ascontiguousarray(b), (224, 224), interpolation=cv2.INTER_CUBIC) for b in bgr])
    t = torch.from_numpy(np.ascontiguousarray(x[..., ::-1])).to(dev).permute(0, 3, 1, 2).float()/255.0
    f = m.forward_features((t - mean)/std)["x_norm_patchtokens"]; return f.transpose(1, 2).reshape(len(bgr), 384, 16, 16)
def jitter(img, v):
    s = rng.uniform(0.75, 1.0); n = img.shape[0]; c = int(n*s); x0, y0 = rng.integers(0, n - c + 1, 2); im = img[y0:y0 + c, x0:x0 + c]
    if rng.random() < 0.5: im = im[:, ::-1]; v = v*np.array([-1, 1])
    return im, v
class Head(nn.Module):
    def __init__(s):
        super().__init__(); s.a = nn.Sequential(nn.Conv2d(384, 128, 1), nn.GELU(), nn.Conv2d(128, 64, 3, padding=1), nn.GELU()); s.att = nn.Conv2d(64, 1, 1); s.emb = nn.Linear(64*16, 64); s.out = nn.Linear(64, 2)
    def forward(s, f):                                        # keeps the spatial layout (direction is a layout property), then embeds
        h = s.a(f); w = torch.softmax(s.att(h).flatten(2), -1).view_as(s.att(h)); h = F.adaptive_avg_pool2d(h*w*256, (4, 4)).flatten(1)
        e = F.normalize(s.emb(h), dim=-1); return s.out(e), e
hd = Head().to(dev); opt = torch.optim.AdamW(hd.parameters(), 1e-3, weight_decay=0.05)
def ang_err(p, v): return np.degrees(np.arccos(np.clip((p*v).sum(1)/np.maximum(np.linalg.norm(p, axis=1), 1e-9), -1, 1)))
def evaluate(idx, flipped=False):
    hd.eval()
    with torch.no_grad():
        ims = [IMG[i][:, ::-1] if flipped else IMG[i] for i in idx]; p = hd(tokens(ims))[0].cpu().numpy()
    v = lab[idx]*(np.array([-1, 1]) if flipped else 1); hd.train(); e = ang_err(p, v); return e, np.mean(np.sign(p[:, 0]) == np.sign(v[:, 0]))
for ep in range(60):
    perm = rng.permutation(tr)
    for b in range(0, len(perm), 32):
        ii = perm[b:b + 32]; pairs = [jitter(IMG[i], lab[i]) for i in ii]
        f = tokens([q[0] for q in pairs]); y = torch.tensor(np.array([q[1] for q in pairs]), dtype=torch.float32, device=dev)
        p, _ = hd(f); loss = (1 - F.cosine_similarity(p, y)).mean() + 0.1*((p.norm(dim=1) - 1)**2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    if ep % 20 == 19 or ep == 59:
        e, s_ = evaluate(te); e2, s2 = evaluate(te, True)
        print(f"epoch {ep + 1}: held-out angle error median {np.median(e):.1f} deg (mirrored {np.median(e2):.1f}), bow side {s_:.3f} (mirrored {s2:.3f}), n {len(te)}", flush=True)
torch.save(hd.state_dict(), f"{H}/heading_probe.pt")
# --- independent test: the sequence clip, direction of travel from the smoothed tracks (camera ground frame) -> image direction
meta = pickle.load(open(f"{HS}/seq_meta.pkl", "rb")); J = {r["c"]: r for r in pickle.load(open(f"{HS}/joint_seq_hp.pkl", "rb"))}
hp = pickle.load(open(f"{HS}/seq_track3b_heading_prior.pkl", "rb")); X = np.load(f"{HS}/crops224.npy", mmap_mode="r")
cs = [c for c in hp if c in J]; P = []
with torch.no_grad():
    hd.eval()
    for b in range(0, len(cs), 64): P.append(hd(tokens([X[c] for c in cs[b:b + 64]]))[0].cpu().numpy())
P = np.concatenate(P); V = []
for c in cs:
    r = J[c]; E = np.radians(r["elev_frame"] if np.isfinite(r["elev_frame"]) else r["elev"]); g = hp[c]; V.append([g[0], -g[1]*np.sin(E)])
V = np.array(V); V /= np.linalg.norm(V, axis=1, keepdims=True); e = ang_err(P, V); side = np.abs(V[:, 0]) > 0.3
print(f"clip (track motion, {len(cs)} boat-frames): image-direction error median {np.median(e):.1f} deg; bow side {np.mean(np.sign(P[side, 0]) == np.sign(V[side, 0])):.3f} on {side.sum()} clearly sideways views "
      f"(travel image-left {np.mean(V[side, 0] < 0):.2f} of them, so a constant 'left' guess scores that)")
# --- bins: predictions on harvest_run crops, 20 per bin, with the 3 nearest approved neighbours in the head's embedding
XR = np.load(f"{H}/crops224.npy", mmap_mode="r"); pick = np.sort(rng.choice(len(XR), min(8000, len(XR)), replace=False)); PP, EE = [], []
with torch.no_grad():
    for b in range(0, len(pick), 64):
        p, e_ = hd(tokens([XR[c] for c in pick[b:b + 64]])); PP.append(p.cpu().numpy()); EE.append(e_.cpu().numpy())
    _, ET = hd(tokens([IMG[i] for i in tr])); ET = ET.cpu().numpy()
PP, EE = np.concatenate(PP), np.concatenate(EE); A = (np.degrees(np.arctan2(PP[:, 0], -PP[:, 1])) + 360) % 360   # 0 = bow pointing UP in the image, 90 = right
conf = np.linalg.norm(PP, axis=1); TS = 112
def tile(img, v, col, txt):
    t = cv2.resize(np.ascontiguousarray(img), (TS, TS)); c = np.array([TS/2, TS/2]); d = v/max(np.linalg.norm(v), 1e-9)*TS*0.38
    cv2.arrowedLine(t, tuple((c - d).astype(int)), tuple((c + d).astype(int)), col, 2, cv2.LINE_AA, tipLength=0.3); cv2.putText(t, txt, (3, TS - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA); return t
sheets = []
for k in range(12):
    inb = np.nonzero((A >= 30*k) & (A < 30*(k + 1)))[0]; inb = inb[np.argsort(-conf[inb])][:20]; rows = []
    for q in inb:
        nn_ = np.argsort(-(ET @ EE[q]))[:3]
        g = [tile(XR[pick[q]], PP[q], (0, 255, 255), f"pred {A[q]:.0f}")] + [tile(IMG[tr[j]], lab[tr[j]], (0, 255, 0), f"approved {(np.degrees(np.arctan2(lab[tr[j], 0], -lab[tr[j], 1])) + 360) % 360:.0f}") for j in nn_]
        rows.append(np.hstack(g))
    while len(rows) < 20: rows.append(np.zeros((TS, 4*TS, 3), np.uint8))
    grid = np.vstack([np.hstack(rows[r*4:(r + 1)*4]) for r in range(5)])
    hdr = np.full((30, grid.shape[1], 3), 255, np.uint8); cv2.putText(hdr, f"bow direction {30*k}-{30*(k + 1)} deg (0 = up, 90 = right): {len(np.nonzero((A >= 30*k) & (A < 30*(k + 1)))[0])} of {len(A)} crops.  Each group: prediction (yellow) + 3 nearest approved boats (green = human-approved heading)", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    sheets.append(np.vstack([hdr, grid]))
for s_ in range(4): cv2.imwrite(f"{H}/heading_sheets/bins_{s_*3*30:03d}_{(s_ + 1)*3*30:03d}.jpg", np.vstack(sheets[s_*3:(s_ + 1)*3]), [cv2.IMWRITE_JPEG_QUALITY, 85])
print("bin counts:", np.histogram(A, bins=12, range=(0, 360))[0].tolist()); print("wrote", f"{H}/heading_sheets")
