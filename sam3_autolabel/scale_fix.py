"""Per-frame scale from ground-plane geometry: all boats share one mast length and one camera, so within a frame the
apparent mast length is linear in the image row of the boat's waterline (zero at the horizon). Robust line per frame
(IRLS, Tukey), waterline row = SAM box bottom (keypoint mast feet collapse with the keypoints). Boats > TOL off their
frame's line get the line's mast length (and the box centre as the mast column). Frames with < 3 boats use the line
interpolated from neighbouring frames.   usage: scale_fix.py OBS.pkl KPS.pkl OUT_OBS.pkl OUT_FIX.pkl"""
import sys, pickle, collections, numpy as np
OBS, KPF, OUT, OUTF = sys.argv[1:5]; TOL = 0.15; import os; HS = os.environ.get("SEQ_DIR", "/path/to/workspace/harvest_seq")
meta = pickle.load(open(f"{HS}/seq_meta.pkl", "rb")); R = pickle.load(open(OBS, "rb")); K = pickle.load(open(KPF, "rb"))
# contamination: a boat's mast must lie inside its own box, and two overlapping boats cannot share one mast;
# the shared mast belongs to the box that contains it more centrally (the other crop's keypoints locked onto it)
def foot_x(r): m = meta[r["c"]]; return m["cx"] + (r["mast_foot_crop"][0] - 112)/m["sc"]
def central(r, x): b = meta[r["c"]]["box"]; return abs(x - 0.5*(b[0] + b[2]))/max(0.5*(b[2] - b[0]), 1.0)   # 0 centre, 1 edge
byf = collections.defaultdict(list)
for r in R: byf[meta[r["c"]]["gfi"]].append(r)
contam = set()
for t, rs in byf.items():
    for r in rs:
        if central(r, foot_x(r)) > 1.15: contam.add(r["c"])                                  # mast outside its own box
    for i, a in enumerate(rs):
        for b in rs[i + 1:]:
            if abs(foot_x(a) - foot_x(b)) < 0.15*0.5*((meta[a["c"]]["box"][2] - meta[a["c"]]["box"][0]) + (meta[b["c"]]["box"][2] - meta[b["c"]]["box"][0])):
                x = 0.5*(foot_x(a) + foot_x(b)); contam.add(a["c"] if central(a, x) > central(b, x) else b["c"])
by = collections.defaultdict(list)
for r in R:
    if r["c"] in contam: continue
    m = meta[r["c"]]; by[m["gfi"]].append((r["c"], float(m["box"][3]), r["luff_px"]/m["sc"]))
def fit(y, l):
    w = np.ones(len(y))
    for _ in range(10):
        A, B = np.polyfit(y, l, 1, w=np.sqrt(w)); e = (l - (A*y + B))/np.maximum(A*y + B, 1.0); s = max(1.4826*np.median(np.abs(e)), 0.02)
        u = e/(4.685*s); w = np.where(np.abs(u) < 1, (1 - u**2)**2, 0.0)
    return A, B
T = max(by) + 1; AB = np.full((T, 2), np.nan); nb = np.zeros(T, int)
for t, v in by.items():
    if len(v) >= 3: a = np.array([(y, l) for _, y, l in v]); AB[t] = fit(a[:, 0], a[:, 1]); nb[t] = len(v)
ok = np.isfinite(AB[:, 0]) & (AB[:, 0] > 0)
for t in range(T):                                                                    # sparse fleets: pool +-3 frames (>= 4 observations) where a frame has < 3 boats
    if ok[t]: continue
    v = [x for u in range(max(0, t - 3), min(T, t + 4)) for x in by.get(u, [])]
    if len(v) >= 4 and len({round(y) for _, y, _ in v}) >= 3:
        a = np.array([(y, l) for _, y, l in v]); A_, B_ = fit(a[:, 0], a[:, 1])
        if A_ > 0: AB[t] = (A_, B_); nb[t] = -len(v)
ok = np.isfinite(AB[:, 0]) & (AB[:, 0] > 0)
if not ok.any(): sys.exit(f"scale_fix: too few boats for a ground-plane line ({len(R)} observations over {T} frames)")
for d in (0, 1): AB[:, d] = np.interp(np.arange(T), np.nonzero(ok)[0], AB[ok, d])
fixed, out, err = {}, [], []
for r in R:
    m = meta[r["c"]]; t = m["gfi"]; y = float(m["box"][3]); l = r["luff_px"]/m["sc"]; pl = AB[t, 0]*y + AB[t, 1]; e = (l - pl)/pl; r = dict(r)
    if (abs(e) > TOL or r["c"] in contam) and pl > 8:
        r["luff_px"] = float(pl*m["sc"]); bx = 0.5*(m["box"][0] + m["box"][2]); r["mast_foot_crop"] = [float(112 + (bx - m["cx"])*m["sc"]), r["mast_foot_crop"][1]]
        r["scale_fixed"] = True; r["contaminated"] = r["c"] in contam; fixed[r["c"]] = dict(meas=l, line=pl, t=t, contaminated=r["c"] in contam)
    else: err.append(abs(e))
    out.append(r)
hz = -AB[:, 1]/AB[:, 0]
pickle.dump(out, open(OUT, "wb")); pickle.dump(dict(AB=AB, horizon=hz, nboats=nb, fixed=fixed), open(OUTF, "wb"))
print(f"masts borrowed from another boat or outside the own box: {len(contam)} ({dict(collections.Counter(r.get('track', meta[r['c']]['track']) for r in R if r['c'] in contam))})")
print(f"{len(R)} observations, {int(ok.sum())} of {T} frames with their own line (>= 3 boats), rest interpolated")
print(f"kept as measured: {len(err)} (median {np.median(err)*100:.1f}% off their frame's line); replaced by the line: {len(fixed)} ({len(fixed)/len(R)*100:.1f}%), per track {dict(collections.Counter(meta[c]['track'] for c in fixed))}")
print(f"horizon row (full frame, 0 = top): median {np.median(hz[ok]):.0f}, 10-90% {np.percentile(hz[ok], 10):.0f}..{np.percentile(hz[ok], 90):.0f}")
