"""Do DINO embeddings already group a boat with itself over time? For each crop, nearest neighbour among crops of the SAME
segment from frames >= 2 away (1 s): same track (same boat) or not? Chance = 1/number of boats."""
import glob, os, pickle, numpy as np, torch, torch.nn.functional as F, sys
sys.argv = ["x"]; src = open("heading_probe.py").read(); exec(compile(src[:src.index("lab = np.full")], "hp0", "exec")); exec(compile(src[src.index("m = torch.hub.load"):src.index("def jitter")], "hp1", "exec"))
N = f"{W}/harvest_night"; res = []; chance = []
for D in sorted(glob.glob(f"{N}/race_seg_[0-9]*"))[:14]:
    if not os.path.exists(f"{D}/retrack.pkl"): continue
    meta = pickle.load(open(f"{D}/seq_meta.pkl", "rb")); NT = pickle.load(open(f"{D}/retrack.pkl", "rb")); X = np.load(f"{D}/crops224.npy", mmap_mode="r")
    cs = sorted(NT); tr = np.array([NT[c] for c in cs]); t = np.array([meta[c]["gfi"] for c in cs])
    if len(set(tr)) < 3: continue
    with torch.no_grad(): E = np.concatenate([F.normalize(tokens([X[c] for c in cs[i:i + 64]]).mean((2, 3)), dim=-1).cpu().numpy() for i in range(0, len(cs), 64)])
    S = E @ E.T
    for i in range(len(cs)):
        ok = np.abs(t - t[i]) >= 2
        if ok.sum() == 0: continue
        j = np.nonzero(ok)[0][np.argmax(S[i, ok])]; res.append(tr[j] == tr[i]); chance.append(1/len(set(tr[ok])))
print(f"{len(res)} crops: nearest DINO neighbour (>= 1 s away) is the SAME boat {np.mean(res):.2f} of the time (chance {np.mean(chance):.2f})")
