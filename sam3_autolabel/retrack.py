"""Re-link sequence detections into boats: per frame, Hungarian matching of detections to tracks on predicted image
position / size (constant velocity, zoom steps applied about the image centre) plus DINO appearance; duplicate boxes
dropped. New ids are renamed to the SAM id they overlap most, so labels stay familiar.  usage: retrack.py OUT.pkl"""
import sys, os, pickle, collections, numpy as np, torch, torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
OUT_RT = sys.argv[1]; sys.argv = sys.argv[:1]
src = open("heading_probe.py").read(); exec(compile(src[:src.index("lab = np.full")], "hp_setup0", "exec"))
exec(compile(src[src.index("m = torch.hub.load"):src.index("def jitter")], "hp_setup1", "exec"))
meta = pickle.load(open(f"{HS}/seq_meta.pkl", "rb")); X = np.load(f"{HS}/crops224.npy", mmap_mode="r"); TMAX = 150
cs = [c for c in range(len(meta)) if meta[c]["gfi"] < TMAX]; EMB = {}
with torch.no_grad():
    for b in range(0, len(cs), 64):
        f = tokens([X[c] for c in cs[b:b + 64]]); e = F.normalize(f.mean((2, 3)), dim=-1).cpu().numpy()
        for c, v in zip(cs[b:b + 64], e): EMB[c] = v
by = collections.defaultdict(list)
for c in cs:
    m = meta[c]; bx = m["box"]; by[m["gfi"]].append((c, np.array([0.5*(bx[0] + bx[2]), bx[3], np.log(bx[3] - bx[1])])))
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); I = ix*iy
    return I/((a[2] - a[0])*(a[3] - a[1]) + (b[2] - b[0])*(b[3] - b[1]) - I + 1e-9)
tracks = []; assign = {}; prev_lh = None; nid = 0
for t in range(TMAX):
    dets = by.get(t, []); keep = []
    for c, z in dets:                                                                # duplicates: same box listed twice
        if all(iou(meta[c]["box"], meta[k]["box"]) < 0.8 for k, _ in keep): keep.append((c, z))
    lh = np.median([z[2] for _, z in keep]) if keep else None; zf = 0.0
    if prev_lh is not None and lh is not None and abs(lh - prev_lh) > 0.1 and len(keep) >= 5: zf = lh - prev_lh   # zoom step: every box rescales about the centre
    if keep: prev_lh = lh
    live = [k for k in tracks if t - k["last"] <= 8]; P = []
    for k in live:
        dt = t - k["last"]; z = k["z"] + k["v"]*dt
        if zf: s = np.exp(zf); z = np.array([960 + (z[0] - 960)*s, 540 + (z[1] - 540)*s, z[2] + zf])
        P.append(z)
    C = np.full((len(live), len(keep)), 1e6)
    for i, (k, zp) in enumerate(zip(live, P)):
        h = np.exp(zp[2]); sg = 0.35*h*(1 + 0.5*(t - k["last"] - 1))
        for j, (c, z) in enumerate(keep):
            d2 = ((z[0] - zp[0])/sg)**2 + ((z[1] - zp[1])/sg)**2 + ((z[2] - zp[2])/0.15)**2; a = 1 - float(EMB[c] @ k["e"])
            cost = d2 + 40*a
            if d2 < 25: C[i, j] = cost
    used = set()
    if len(live) and len(keep):
        ri, ci = linear_sum_assignment(C)
        for i, j in zip(ri, ci):
            if C[i, j] >= 1e6: continue
            k = live[i]; c, z = keep[j]; dt = t - k["last"]; zprev = P[i] - k["v"]*dt if not zf else P[i]
            k["v"] = 0.6*k["v"] + 0.4*(z - k["z"] - (np.array([0, 0, zf]) if zf else 0))/max(dt, 1) if not zf else k["v"]
            k["z"] = z; k["last"] = t; k["e"] = F.normalize(torch.tensor(0.8*k["e"] + 0.2*EMB[c]), dim=0).numpy(); assign[c] = k["id"]; used.add(j)
    for j, (c, z) in enumerate(keep):
        if j in used: continue
        tracks.append(dict(id=nid, z=z, v=np.zeros(3), last=t, e=EMB[c])); assign[c] = nid; nid += 1
ov = collections.defaultdict(collections.Counter)
for c, k in assign.items(): ov[k][meta[c]["track"]] += 1
span = collections.defaultdict(set)
for c, k in assign.items(): span[k].add(meta[c]["gfi"])
name = {}; frames_of = collections.defaultdict(set)                                    # pieces split by a zoom step share a SAM name when their frames don't overlap
for k in sorted(ov, key=lambda k: -sum(ov[k].values())):
    for old, _ in ov[k].most_common():
        if not (frames_of[old] & span[k]): name[k] = old; frames_of[old] |= span[k]; break
    else: name[k] = 100 + k
newtrack = {c: name[k] for c, k in assign.items()}
changed = sum(1 for c, v in newtrack.items() if v != meta[c]["track"]); lens = collections.Counter(newtrack.values())
print(f"{len(newtrack)} detections (duplicates dropped: {len(cs) - len(newtrack)}); {len(lens)} tracks; long (>= 20): {sorted([k for k, v in lens.items() if v >= 20])}")
print(f"detections whose boat id changed vs SAM: {changed}; by frame: {sorted(collections.Counter(meta[c]['gfi'] for c, v in newtrack.items() if v != meta[c]['track']).items())[:20]}")
pickle.dump(newtrack, open(OUT_RT, "wb"))
