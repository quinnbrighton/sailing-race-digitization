"""Re-identify boats across longer gaps (out of frame, occluded) in a stitched track: a track that ends and one that starts
later are the same boat when the DINO identity head says so AND it is physically possible (never seen together; start within
reach of the end at <= 3 m/s + 5 m). The similarity threshold is calibrated on this track: same-boat pairs (two halves of one
long track) vs different-boat pairs (seen together), at ~1% false merges. Rewrites the stitched track in place.
usage: reid_merge.py STITCHED_PREFIX [max_gap_s]"""
import sys, os, pickle, numpy as np, torch, torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
PRE = sys.argv[1]; MAXG = float(sys.argv[2]) if len(sys.argv) > 2 else 40.0; sys.argv = ["x"]
src = open("heading_probe.py").read(); exec(compile(src[:src.index("lab = np.full")], "hp0", "exec")); exec(compile(src[src.index("m = torch.hub.load"):src.index("def jitter")], "hp1", "exec"))
gsrc = open("dino_geo_ft.py").read(); ns = {"nn": torch.nn, "F": F, "torch": torch}; exec(compile(gsrc[gsrc.index("class GeoHead"):gsrc.index("def targets")], "gh", "exec"), ns)
gh = ns["GeoHead"]().to(dev); gh.load_state_dict(torch.load(f"{W}/harvest_night/dino_geo_ft0.pt")["head"]); gh.eval()
S = pickle.load(open(f"{PRE}.pkl", "rb")); K = pickle.load(open(f"{PRE}_kps.pkl", "rb")); dirs = S["chunk_dirs"]; boats = list(S["boats"]); seen = S["seen"]; dt = S["dt"]
X = {}
def crop(ki, cc):
    if ki not in X: X[ki] = np.load(f"{dirs[ki]}/crops224.npy", mmap_mode="r")
    return X[ki][cc]
byid = {}
for (ki, cc), kk in K.items(): byid.setdefault(kk["track"], []).append((kk["t"], ki, cc))
def emb(lst, n=12):
    lst = sorted(lst); idx = np.linspace(0, len(lst) - 1, min(n, len(lst))).astype(int)
    with torch.no_grad(): _, idv = gh(tokens([crop(lst[i][1], lst[i][2]) for i in idx]))
    return F.normalize(F.normalize(idv, dim=1).mean(0), dim=0).cpu().numpy()
ids = [g for g in boats if len(byid.get(g, [])) >= 6]
E_end, E_start, span = {}, {}, {}
for g in ids:
    l = sorted(byid[g]); span[g] = (l[0][0], l[-1][0]); E_end[g] = emb(l[-12:]); E_start[g] = emb(l[:12])
# calibration: same boat = first vs last 12 crops of one long track; different = tracks seen together
same = [E_start[g] @ E_end[g] for g in ids if span[g][1] - span[g][0] > 40]
diff = []
for i, a in enumerate(ids):
    for b in ids[i + 1:]:
        if (seen[boats.index(a)] & seen[boats.index(b)]).sum() >= 10: diff.append(E_end[a] @ E_start[b]); diff.append(E_start[a] @ E_end[b])
same, diff = np.array(same), np.array(diff)
thr = max(np.quantile(diff, 0.99) if len(diff) else 0.9, 0.5)
print(f"calibration: same-boat sim median {np.median(same):.3f} (n {len(same)}), different-boat 99th pct {thr:.3f} (n {len(diff)}); same-boat recall at thr {np.mean(same >= thr):.2f}")
P = S["p"]
def pos(g, t): return P[boats.index(g), t]
ends = [g for g in ids if span[g][1] < seen.shape[1] - 2]; starts = [g for g in ids if span[g][0] > 1]
cost = np.full((len(ends), len(starts)), 1e9)
for i, a in enumerate(ends):
    for j, b in enumerate(starts):
        ta, tb = span[a][1], span[b][0]; gap = (tb - ta)*dt
        if a == b or not (0 < gap <= MAXG) or (seen[boats.index(a)] & seen[boats.index(b)]).any(): continue
        if np.linalg.norm(pos(a, ta) - pos(b, tb)) > 3.0*gap + 5.0: continue
        s = E_end[a] @ E_start[b]
        if s >= thr: cost[i, j] = -s
r, c = linear_sum_assignment(cost); pairs = [(ends[i], starts[j], -cost[i, j]) for i, j in zip(r, c) if cost[i, j] < 1e8]
# apply: chains a -> b -> ... collapse onto the earliest id
root = {}
def find(g):
    while g in root: g = root[g]
    return g
for a, b, s in sorted(pairs, key=lambda x: span[x[0]][1]): root[b] = find(a)
if pairs:
    T = seen.shape[1]; keep_ids = [g for g in boats if g not in root]; ki = {g: i for i, g in enumerate(boats)}
    P2, PSI2, SEEN2 = [], [], []
    for g in keep_ids:
        members = [h for h in boats if find(h) == g]; sm = np.zeros(T, bool); pp = np.zeros((T, 2)); ps = np.zeros(T); have = np.zeros(T, bool)
        for h in members:
            k = ki[h]; ts = np.nonzero(seen[k])[0]
            if len(ts) == 0: continue
            rng = np.arange(ts[0], ts[-1] + 1); pp[rng] = P[k, rng]; ps[rng] = S["psi"][k, rng]; have[rng] = True; sm |= seen[k]
        if have.any():
            hv = np.nonzero(have)[0]
            for d in (0, 1): pp[:, d] = np.interp(np.arange(T), hv, pp[hv, d])
            ps = np.interp(np.arange(T), hv, np.unwrap(ps[hv]))
        P2.append(pp); PSI2.append(ps); SEEN2.append(sm)
    S.update(p=np.array(P2), psi=np.array(PSI2), seen=np.array(SEEN2), boats=keep_ids, phi=np.zeros((len(keep_ids), T)))
    for kk in K.values(): kk["track"] = find(kk["track"])
    pickle.dump(S, open(f"{PRE}.pkl", "wb")); pickle.dump(K, open(f"{PRE}_kps.pkl", "wb"))
print(f"re-identified {len(pairs)} track pairs across gaps up to {MAXG:.0f} s: " + ", ".join(f"{a}->{b} ({s:.2f}, {(span[b][0]-span[a][1])*dt:.0f} s)" for a, b, s in pairs))
