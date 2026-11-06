"""One DINO pass per crop -> heading, mast length (scale, crop px), mast foot and masthead (crop px). Frozen DINO
(ibot_rig_s02000), small conv head. Augment: flip + crop jitter applied to the labels too. Split by segment (20% held out)."""
import os, pickle, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F, sys
sys.argv = ["x"]; src = open("heading_probe.py").read(); exec(compile(src[:src.index("lab = np.full")], "hp0", "exec")); exec(compile(src[src.index("m = torch.hub.load"):src.index("def jitter")], "hp1", "exec"))
N = f"{W}/harvest_night"; RW = pickle.load(open(f"{N}/multihead_rows.pkl", "rb")); CACHE = {}
def crop(seq, c):
    if seq not in CACHE: CACHE[seq] = np.load(f"{seq}/crops224.npy", mmap_mode="r")
    return CACHE[seq][c]
segs = sorted(set(r["seq"] for r in RW)); r2 = np.random.default_rng(3); test_seg = set(r2.choice(segs, max(1, len(segs)//5), replace=False))
tr = [r for r in RW if r["seq"] not in test_seg]; te = [r for r in RW if r["seq"] in test_seg]
print(f"train {len(tr)} crops / {len(segs) - len(test_seg)} segments, test {len(te)} crops / {len(test_seg)} segments")
class MH(nn.Module):
    def __init__(s):
        super().__init__(); s.a = nn.Sequential(nn.Conv2d(384, 128, 1), nn.GELU(), nn.Conv2d(128, 64, 3, padding=1), nn.GELU()); s.att = nn.Conv2d(64, 1, 1)
        s.emb = nn.Linear(64*16, 128); s.hd = nn.Linear(128, 2); s.sc = nn.Linear(128, 1); s.kp = nn.Linear(128, 4)
    def forward(s, f):
        h = s.a(f); w = torch.softmax(s.att(h).flatten(2), -1).view_as(s.att(h)); h = F.adaptive_avg_pool2d(h*w*256, (4, 4)).flatten(1); e = F.gelu(s.emb(h))
        return s.hd(e), s.sc(e).squeeze(1), s.kp(e)*112 + 112
def aug(r):
    im = crop(r["seq"], r["crop"]); s_ = rng.uniform(0.85, 1.0); c = int(224*s_); x0, y0 = rng.integers(0, 224 - c + 1, 2); im = im[y0:y0 + c, x0:x0 + c]; z = 224/c
    sc = r["scale"]*z if np.isfinite(r["scale"]) else np.nan; kp = (np.array(r["foot"] + r["top"]) - np.array([x0, y0, x0, y0]))*z if r["foot"] else None
    hd = np.array(r["heading"]) if r["heading"] is not None else None
    if rng.random() < 0.5:
        im = im[:, ::-1]
        if kp is not None: kp[[0, 2]] = 224 - kp[[0, 2]]
        if hd is not None: hd = hd*np.array([-1, 1])
    return np.ascontiguousarray(im), sc, kp, hd
net = MH().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
for it in range(3000):
    b = [tr[i] for i in rng.integers(0, len(tr), 48)]; A = [aug(r) for r in b]
    hd, sc, kp = net(tokens([a[0] for a in A])); loss = 0
    ms = torch.tensor([bool(np.isfinite(a[1])) for a in A], device=dev)
    if ms.any():
        ts = torch.tensor([np.log(a[1]) if np.isfinite(a[1]) else 0 for a in A], dtype=torch.float32, device=dev); loss = loss + F.smooth_l1_loss(sc[ms], ts[ms], beta=0.05)*10
        tk = torch.tensor(np.array([a[2] if a[2] is not None else np.zeros(4) for a in A]), dtype=torch.float32, device=dev)
        loss = loss + (F.smooth_l1_loss(kp[ms], tk[ms], reduction="none").mean(1)/torch.exp(ts[ms])*20).mean()
    mh = torch.tensor([bool(a[3] is not None) for a in A], device=dev)
    if mh.any():
        th_ = torch.tensor(np.array([a[3] if a[3] is not None else np.array([1.0, 0]) for a in A]), dtype=torch.float32, device=dev); loss = loss + (1 - F.cosine_similarity(hd[mh], th_[mh])).mean()
    opt.zero_grad(); loss.backward(); opt.step()
net.eval(); P = {"hd": [], "sc": [], "kp": []}
with torch.no_grad():
    for i in range(0, len(te), 64):
        h, s_, k = net(tokens([crop(r["seq"], r["crop"]) for r in te[i:i + 64]])); P["hd"].append(h.cpu().numpy()); P["sc"].append(s_.cpu().numpy()); P["kp"].append(k.cpu().numpy())
P = {k: np.concatenate(v) for k, v in P.items()}
ms = np.array([np.isfinite(r["scale"]) for r in te]); se = np.abs(np.exp(P["sc"][ms]) - np.array([r["scale"] for r in te if np.isfinite(r["scale"])]))/np.array([r["scale"] for r in te if np.isfinite(r["scale"])])
kt = np.array([r["foot"] + r["top"] for r in te if np.isfinite(r["scale"])]); ke = np.linalg.norm((P["kp"][ms] - kt).reshape(-1, 2, 2), axis=2)
mh = np.array([r["heading"] is not None for r in te]); he = np.degrees(np.arccos(np.clip((P["hd"][mh]/np.linalg.norm(P["hd"][mh], axis=1, keepdims=True)*np.array([r["heading"] for r in te if r["heading"] is not None])).sum(1), -1, 1)))
print(f"held-out segments: mast length error median {np.median(se)*100:.1f}% (90% {np.percentile(se, 90)*100:.1f}%) on {ms.sum()} crops | mast foot error median {np.median(ke[:, 0]):.1f} px, masthead {np.median(ke[:, 1]):.1f} px (crop 224) | heading within 45 deg {np.mean(he < 45):.2f}, median {np.median(he):.1f} deg on {mh.sum()} labels")
torch.save(net.state_dict(), f"{N}/multihead.pt"); print("saved")
