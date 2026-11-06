"""Stitch a seed solve and its forward-extension chunks into one continuous solve.
Chunk k starts 36 solve frames (18 s) after chunk k-1, so frames 0..3 of chunk k are frames 36..39 of chunk k-1.
Identity: tracks matched across the overlap by box IoU. Coordinates: chunk k's world -> chunk k-1's via the drone pose at
the shared frame (chunk k's camera at t=0 is the identity): p_prev = R(th_prev[36]) p_k + c_prev[36]; chained to the seed.
usage: stitch.py SEED_F0 OUT_PREFIX   (uses race_seg_<seed> + ext_<seed>_1..n that exist and are solved)"""
import sys, os, glob, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from solve_choice import choose
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from nonsail_tracks import flagged
SEED, OUTP = int(sys.argv[1]), sys.argv[2]; N = "/path/to/workspace/harvest_night"; OV = 4; STEP = 36
chain = []                                                                         # k start nframes kind [pre_dir]; forward chain + backward chain, in time order
for f in (f"{N}/ext_{SEED}_chain.txt", f"{N}/ext_{SEED}_back.txt"):
    if os.path.exists(f): chain += [l.split() for l in open(f).read().splitlines() if l.strip()]
if not any(r[3] == "seed" for r in chain): chain.append(["0", str(SEED), "40", "seed"])
if os.environ.get("NO_BACK"): chain = [r for r in chain if not r[0].startswith("b")]
chain.sort(key=lambda r: int(r[1]))
def solved(D): return os.path.exists(f"{D}/final0.pkl") or os.path.exists(f"{D}/final3.pkl")
rows = [(f"{N}/race_seg_{SEED}" if r[3] == "seed" else f"{N}/ext_{SEED}_{r[0]}", r) for r in chain]
while rows and not solved(rows[0][0]): rows.pop(0)                                   # earliest backward chunks that never solved
dirs, starts, kinds = [], [], []
for D, row in rows:
    if not solved(D): break
    dirs.append(D); starts.append(int(row[1])); kinds.append(row[3])
def chosen(D):
    b = choose(D)
    return (b[2], b[1]) if b else None
chunks = []
for D, F0_, kd in zip(dirs, starts, kinds):
    b = chosen(D)
    if b is None: break
    lab = pickle.load(open(f"{D}/labels.pkl", "rb")) if os.path.exists(f"{D}/labels.pkl") else []
    chunks.append(dict(F0=F0_, kind=kd, D=D, S=b[1], nonsail=set(flagged(D, b[1])) if os.environ.get("SAIL_ONLY", "1") == "1" else set(), agree=b[0], ok=any(d["ok"] for d in lab) or os.path.exists(f"{D}/CARRIED"), carried=os.path.exists(f"{D}/CARRIED"), meta=pickle.load(open(f"{D}/seq_meta.pkl", "rb")), NT=pickle.load(open(f"{D}/retrack.pkl", "rb")) if os.path.exists(f"{D}/retrack.pkl") else None,
                       kps=pickle.load(open(f"{D}/dino_kps.pkl", "rb"))))
# stop the stitch after two consecutive failing chunks (a single failing chunk is a hiccup and is kept)
for i, c in enumerate(chunks):                                                     # a chunk whose geometry is known wrong (BROKEN) ends the track
    if os.path.exists(f"{c['D']}/BROKEN"):
        seg = [chunks[:i], chunks[i + 1:]]; chunks = max(seg, key=lambda s: sum(x["ok"] for x in s) * 1000 + len(s)) if os.environ.get("BROKEN_KEEP") != "after" else seg[1]; print(f"  {os.path.basename(c['D'])}: broken geometry, track split there"); break
while chunks and not chunks[0]["ok"]: chunks.pop(0)                              # a track starts at its first good chunk
keep = []; fails = 0
for c in chunks:
    fails = 0 if c["ok"] else fails + 1
    if fails >= 2: break
    keep.append(c)
while keep and not keep[-1]["ok"]: keep.pop()
def umeyama(X, Y, free=False):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my; U, D, Vt = np.linalg.svd(Yc.T @ Xc / len(X)); Sg = np.diag([1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ Sg @ Vt; sc = np.trace(np.diag(D) @ Sg)/(Xc**2).sum(1).mean() if free or os.environ.get("FREE_SCALE") else 1.0   # solves are metric (mast length): rigid by default
    return sc, R, my - sc*(R @ mx)
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); I = ix*iy
    return I/((a[2] - a[0])*(a[3] - a[1]) + (b[2] - b[0])*(b[3] - b[1]) - I + 1e-9)
def tracks_boxes(c):
    out = {}
    for ci, m in enumerate(c["meta"]):
        tr = c["NT"].get(ci) if c["NT"] else m["track"]
        if tr is not None: out.setdefault(tr, {})[m["gfi"]] = m["box"]
    return out
T = (keep[-1]["F0"] - keep[0]["F0"])//30 + keep[-1]["S"]["p"].shape[1]; gid = {}; nxt = 0; R_acc = np.eye(2); t_acc = np.zeros(2); rows = []
G = dict(p={}, psi={}, seen={}); C = np.zeros((T, 2)); TH = np.zeros(T); LK = np.zeros(T); KPS = {}; BQ = []; BR = {}; BQC = []
prev_end = 0
for ki, c in enumerate(keep):
    S = c["S"]; off = (c["F0"] - keep[0]["F0"])//30; bs = list(S["boats"]); TB = tracks_boxes(c)
    if ki > 0 and c["kind"] == "postcut":                                          # across a camera cut: RANSAC alignment (align_cut.py)
        al = pickle.load(open(f"{c['D']}/cut_align.pkl", "rb")); prev = keep[ki - 1]
        for tr_post, tr_pre in al["idmap"].items():
            if (ki - 1, tr_pre) in gid: gid[(ki, tr_post)] = gid[(ki - 1, tr_pre)]
        Rk = al["s"]*al["R"]; R_acc, t_acc = R_acc @ Rk, R_acc @ al["t"] + t_acc
    elif ki > 0:                                                                   # identity across the overlap + coordinate transform
        prev = keep[ki - 1]; PB = tracks_boxes(prev); Sp = prev["S"]
        for tr, bx in TB.items():
            best = (0.4, None)
            for ptr, pbx in PB.items():
                dd = (c["F0"] - prev["F0"])//30; v = [iou(bx[t], pbx[t + dd]) for t in range(40) if t in bx and t + dd in pbx]
                if v and np.mean(v) > best[0]: best = (np.mean(v), ptr)
            if best[1] is not None and (ki - 1, best[1]) in gid: gid[(ki, tr)] = gid[(ki - 1, best[1])]
        dd = (c["F0"] - prev["F0"])//30; thp, cp = Sp["th"][dd], Sp["c"][dd]; Rk = np.array([[np.cos(thp), -np.sin(thp)], [np.sin(thp), np.cos(thp)]])
        R_pose, t_pose = R_acc @ Rk, R_acc @ cp + t_acc
        # fit the link from the boats themselves: matched boats over the overlap, current-chunk local -> global (already placed)
        X, Y = [], []
        for k, tr in enumerate(bs):
            g = gid.get((ki, tr))
            if g is None: continue
            for t in range(S["p"].shape[1]):
                tg = off + t
                if tg in G["p"].get(g, {}) and S["seen"][k, t] and G["seen"][g].get(tg): X.append(S["p"][k, t]); Y.append(G["p"][g][tg])
        X, Y = np.array(X), np.array(Y); fit = None
        if len(X) >= 6 and len({tuple(np.round(y)) for y in Y}) >= 3:
            keepm = np.ones(len(X), bool)
            for _ in range(3):                                                    # passing chunks are metric (implied masts ~3.8 m): only a failed chunk may bend its scale
                sc, Rf, tf = umeyama(X[keepm], Y[keepm], free=not c["ok"]); r = np.linalg.norm((sc*(Rf @ X.T)).T + tf - Y, axis=1)
                keepm = r < max(3.0, 2.5*np.median(r))
            rp = np.linalg.norm((R_pose @ X.T).T + t_pose - Y, axis=1)
            fit = (sc, Rf, tf); print(f"  link {ki}: {len(X)} boat-frames, seam median {np.median(rp):.1f} m (drone pose) -> {np.median(r[keepm]):.1f} m (boat fit, scale {sc:.3f}, {keepm.mean():.0%} inliers)")
        if fit is not None and abs(np.log(fit[0])) < 0.8: R_acc, t_acc = fit[0]*fit[1], fit[2]
        elif fit is not None: R_acc, t_acc = R_pose, t_pose; print(f"  link {ki}: scale {fit[0]:.2f} implausible, drone-pose link")
        if fit is None: R_acc, t_acc = R_pose, t_pose; print(f"  link {ki}: too few matched boats ({len(X)}), drone-pose link")
    for tr in list(gid):
        if tr[0] == ki and tr[1] in c["nonsail"]: del gid[tr]                     # coach / mark boats are not part of the race map
    for tr in bs:
        if (ki, tr) not in gid and tr not in c["nonsail"]: gid[(ki, tr)] = nxt; nxt += 1
    dth = -np.arctan2(R_acc[1, 0], R_acc[0, 0])                                     # headings are clockwise from +y: a CCW frame rotation subtracts
    for k, tr in enumerate(bs):
        if (ki, tr) not in gid: continue
        g = gid[(ki, tr)]
        for t in range(S["p"].shape[1]):
            tg = off + t
            if tg >= T: break
            pn = R_acc @ S["p"][k, t] + t_acc
            if ki > 0 and tg in G["p"].get(g, {}) and tg < prev_end:              # overlap: crossfade from the previous chunk to this one
                a = (tg - off + 1)/(prev_end - off + 1); G["p"][g][tg] = (1 - a)*G["p"][g][tg] + a*pn; continue
            G["p"].setdefault(g, {})[tg] = pn; G["psi"].setdefault(g, {})[tg] = S["psi"][k, t] + dth; G["seen"].setdefault(g, {})[tg] = bool(S["seen"][k, t])
    for t in range(S["p"].shape[1]):
        tg = off + t
        if tg < T and (ki == 0 or tg >= prev_end): C[tg] = R_acc @ S["c"][t] + t_acc; TH[tg] = S["th"][t] + np.arctan2(R_acc[1, 0], R_acc[0, 0]); LK[tg] = S["lk"][t]
    prev_end = off + S["p"].shape[1]
    if S.get("buoys") is not None:
        for j, e in (S.get("buoy_resid") or {}).items():
            if e <= 3.0 and (j < len(S["buoys"])): BR[len(BQ)] = e; BQ.append(R_acc @ S["buoys"][j] + t_acc); BQC.append(ki)   # only buoys that agreed with their own solve
    for cc, kk in c["kps"].items():
        tr = kk.get("track")
        if (ki, tr) in gid: k2 = dict(kk); k2["t"] = kk["t"] + off; k2["track"] = gid[(ki, tr)]; KPS[(ki, cc)] = k2
# fragment merge: a track that ends and another that starts soon after are one boat when the first, carried on at its
# velocity, lands where the second starts (3 m + 1.5 m per s of gap) with a similar heading; one-to-one (Hungarian)
from scipy.optimize import linear_sum_assignment
def merge_fragments(G, dt, max_gap=12):
    merged = 0
    while True:
        ids = [g for g in G["seen"] if sum(G["seen"][g].values()) >= 2]
        span = {g: (min(t for t, v in G["seen"][g].items() if v), max(t for t, v in G["seen"][g].items() if v)) for g in ids}
        ends, starts = ids, ids; cost = np.full((len(ends), len(starts)), 1e9)
        for i, a in enumerate(ends):
            ta = span[a][1]; ts_a = sorted(t for t in G["p"][a] if t <= ta and G["seen"][a].get(t))[-4:]
            if len(ts_a) < 2: continue
            va = (G["p"][a][ts_a[-1]] - G["p"][a][ts_a[0]])/((ts_a[-1] - ts_a[0])*dt)
            for j, b in enumerate(starts):
                tb = span[b][0]
                if a == b or not (ta - 3 <= tb <= ta + max_gap) or span[b][1] <= ta: continue
                co = [t for t in range(span[a][0], ta + 1) if G["seen"][b].get(t)]            # seen together: two boats, unless a brief duplicate
                if len(co) > 3 or any(np.linalg.norm(G["p"][a][t] - G["p"][b][t]) > 3.0 for t in co): continue
                gap = max(tb - ta, 0)*dt; d = np.linalg.norm(G["p"][a][ta] + va*gap - G["p"][b][max(tb, ta) if max(tb, ta) in G["p"][b] else tb]); dh = abs(np.angle(np.exp(1j*(G["psi"][a][ta] - G["psi"][b][tb]))))
                if d < 3.0 + 1.5*gap and dh < np.radians(45): cost[i, j] = d/(3.0 + 1.5*gap) + dh/np.radians(45)
        r, c = linear_sum_assignment(cost); pairs = [(ends[i], starts[j]) for i, j in zip(r, c) if cost[i, j] < 1e8]
        if not pairs: return merged
        done = set()
        for a, b in pairs:
            if a in done or b in done: continue
            for key in ("p", "psi", "seen"):
                for t, v in G[key][b].items():
                    if t not in G[key][a] or (key == "seen" and v) or (key != "seen" and G["seen"][b].get(t) and not G["seen"][a].get(t)): G[key][a][t] = v
                del G[key][b]
            for kk in KPS.values():
                if kk["track"] == b: kk["track"] = a
            done |= {a, b}; merged += 1
nm = merge_fragments(G, keep[0]["S"]["dt"]) if os.environ.get("MERGE", "1") == "1" else 0
if nm: print(f"  merged {nm} track fragments")
boats = sorted(G["p"]); B = len(boats); P = np.zeros((B, T, 2)); PSI = np.zeros((B, T)); SEEN = np.zeros((B, T), bool)
for i, g in enumerate(boats):
    ts = sorted(G["p"][g]); arr = np.array([G["p"][g][t] for t in ts]); ps = np.unwrap(np.array([G["psi"][g][t] for t in ts]))
    for d in (0, 1): P[i, :, d] = np.interp(np.arange(T), ts, arr[:, d])
    PSI[i] = np.interp(np.arange(T), ts, ps)
    for t in ts: SEEN[i, t] = G["seen"][g][t]
# one dot per buoy: the same buoy seen by several chunks is merged (<= 4 m, different chunks); the spread of those copies is
# an independent check of the stitch (buoys never move, and no link was fitted to them)
if BQ:
    Bq = np.array(BQ); Bc = np.array(BQC); lab = -np.ones(len(Bq), int); nl = 0
    for i in np.argsort(Bc):
        if lab[i] >= 0: continue
        lab[i] = nl; members = [i]
        for j in range(len(Bq)):
            if lab[j] < 0 and Bc[j] not in Bc[members] and np.linalg.norm(Bq[j] - Bq[members].mean(0)) <= 4.0: lab[j] = nl; members.append(j)
        nl += 1
    multi = [np.linalg.norm(Bq[lab == l] - Bq[lab == l].mean(0), axis=1) for l in range(nl) if (lab == l).sum() >= 2]
    spread = np.concatenate(multi) if multi else np.array([])
    print(f"  buoys: {len(Bq)} sightings across chunks -> {nl} buoys; {len(multi)} seen by >= 2 chunks, cross-chunk spread median {np.median(spread) if len(spread) else float('nan'):.1f} m (independent check)")
    BQ = [Bq[lab == l].mean(0) for l in range(nl)]; BR = {l: float(np.median([BR[i] for i in np.nonzero(lab == l)[0]])) for l in range(nl)}
S0 = keep[0]["S"]
out = dict(chunk_dirs=[c["D"] for c in keep], p=P, psi=PSI, seen=SEEN, c=C, th=TH, lk=LK, boats=boats, dt=S0["dt"], t0=0, foc=S0["foc"], buoys=np.array(BQ) if BQ else None, buoy_resid=BR, phi=np.zeros((B, T)))
pickle.dump(out, open(f"{OUTP}.pkl", "wb")); pickle.dump({k: v for k, v in KPS.items()}, open(f"{OUTP}_kps.pkl", "wb"))
print(f"stitched {len(keep)} chunks ({', '.join(('carried' if c['carried'] else 'pass') if c['ok'] else 'hiccup' for c in keep)}) -> {T*S0['dt']:.0f} s, {B} boats; {sum(1 for g in boats if SEEN[boats.index(g)].sum() > 60)} boats seen for > 30 s")
