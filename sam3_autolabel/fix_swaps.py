"""Keep SAM's boat ids, fix only frames where they break: predict each track's box in frame t by interpolating its
nearest detections before and after (within 3 frames); if SAM's labelling puts a box far (> 0.5 box height) from its
own prediction and a Hungarian re-assignment fits much better, adopt it for that frame. Duplicate boxes dropped.
usage: fix_swaps.py OUT.pkl"""
import sys, pickle, collections, numpy as np
from scipy.optimize import linear_sum_assignment
OUT_FS = sys.argv[1]; import os; HS = os.environ.get("SEQ_DIR", "/path/to/workspace/harvest_seq"); TMAX = int(os.environ.get("TMAX", "150"))
meta = pickle.load(open(f"{HS}/seq_meta.pkl", "rb"))
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); I = ix*iy
    return I/((a[2] - a[0])*(a[3] - a[1]) + (b[2] - b[0])*(b[3] - b[1]) - I + 1e-9)
by = collections.defaultdict(list)
for c, m in enumerate(meta):
    if m["gfi"] < TMAX: by[m["gfi"]].append(c)
dup = set()
for t, cs in by.items():
    for i, a in enumerate(cs):
        for b in cs[i + 1:]:
            if b not in dup and a not in dup and iou(meta[a]["box"], meta[b]["box"]) > 0.8: dup.add(b)
z = lambda c: np.array([0.5*(meta[c]["box"][0] + meta[c]["box"][2]), meta[c]["box"][3], meta[c]["box"][3] - meta[c]["box"][1]])
pos = collections.defaultdict(dict)
for c, m in enumerate(meta):
    if m["gfi"] < TMAX and c not in dup: pos[m["track"]][m["gfi"]] = z(c)
newtrack = {c: meta[c]["track"] for c in range(len(meta)) if meta[c]["gfi"] < TMAX and c not in dup}; bad = set()
def predict(k, t):
    bef = [u for u in pos[k] if t - 3 <= u < t and u not in bad]; aft = [u for u in pos[k] if t < u <= t + 3 and u not in bad]
    if not (bef and aft): return None
    a, b = max(bef), min(aft); w = (t - a)/(b - a); return pos[k][a]*(1 - w) + pos[k][b]*w
def own_cost(t):
    cs = [c for c in by.get(t, []) if c not in dup]; e = []
    for c in cs:
        p = predict(meta[c]["track"], t)
        if p is not None: e.append(np.hypot(*(z(c)[:2] - p[:2]))/p[2] + abs(np.log(z(c)[2]/p[2])))
    return max(e) if e else 0.0
while True:                                                                           # flag the worst frame, drop it from the predictions, repeat
    oc = {t: own_cost(t) for t in range(TMAX) if t not in bad}; t_ = max(oc, key=oc.get)
    if oc[t_] < 0.5: break
    bad.add(t_)
fixed_frames = []
for t in sorted(bad):
    cs = [c for c in by.get(t, []) if c not in dup]; ks = sorted({meta[c]["track"] for c in cs} | {k for k in pos if predict(k, t) is not None})
    ks = [k for k in ks if predict(k, t) is not None]
    if not ks: continue
    C = np.array([[np.hypot(*(z(c)[:2] - predict(k, t)[:2]))/predict(k, t)[2] + abs(np.log(z(c)[2]/predict(k, t)[2])) for c in cs] for k in ks])
    ri, ci = linear_sum_assignment(C)
    for i, j in zip(ri, ci):
        if C[i, j] < 1.0: newtrack[cs[j]] = ks[i]
    fixed_frames.append((t, len(cs)))
changed = sum(1 for c, v in newtrack.items() if v != meta[c]["track"])
print(f"duplicates dropped {len(dup)}; frames re-assigned {len(fixed_frames)}: {fixed_frames}; detections whose id changed {changed}")
pickle.dump(newtrack, open(OUT_FS, "wb"))
