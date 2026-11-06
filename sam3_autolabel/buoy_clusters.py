"""Clusters vs dispersed buoys. A cluster = tracks that stay within 40 px of each other (a boat's hull/crew/wake).
Mode 'split': write the cluster members (to drop from a dispersed-only solve). Mode 'score': with a dispersed-only solve,
triangulate each cluster (held out) from the solved camera and score it; keep clusters that fit (anchored), drop the rest.
usage: buoy_clusters.py split BUOYS.pkl OUT_drop.pkl | score BUOYS.pkl TRACK.pkl GEOM SCALEFIX OUT_drop.pkl"""
import sys, pickle, collections, numpy as np
mode, BF = sys.argv[1], sys.argv[2]; B = pickle.load(open(BF, "rb"))
def clusters():
    n = len(B); adj = collections.defaultdict(set)
    for i in range(n):
        for j in range(i + 1, n):
            com = [t for t in B[i] if t in B[j]]
            if len(com) >= 2 and np.mean([np.hypot(B[i][t][0] - B[j][t][0], B[i][t][1] - B[j][t][1]) < 40 for t in com]) > 0.5: adj[i].add(j); adj[j].add(i)
    seen, out = set(), []
    for i in range(n):
        if i in seen or i not in adj: continue
        st, comp = [i], set()
        while st:
            k = st.pop()
            if k in comp: continue
            comp.add(k); st.extend(adj[k] - comp)
        seen |= comp; comp = sorted(comp)
        pd = [np.median([np.hypot(B[a][t][0] - B[b][t][0], B[a][t][1] - B[b][t][1]) for t in B[a] if t in B[b]] or [99]) for ai, a in enumerate(comp) for b in comp[ai + 1:]]
        if max(pd) > 8: out.append(comp)                                              # tracks within 8 px of each other are one buoy tracked twice, not a cluster
    return out
C = clusters(); members = sorted({j for c in C for j in c})
if mode == "split":
    pickle.dump(members, open(sys.argv[3], "wb"))
    print(f"{len(B)} tracks: {len(C)} clusters ({len(members)} tracks: {[len(c) for c in C]}), {len(B) - len(members)} dispersed buoys")
else:
    S = pickle.load(open(sys.argv[3], "rb")); G = pickle.load(open(sys.argv[4], "rb")); F = pickle.load(open(sys.argv[5], "rb")); T0 = S["t0"]; FOC = S["foc"]; L = 3.556
    c, th, lk = S["c"], S["th"], S["lk"]
    def rays(j):
        out = []
        for tg, (u, v) in B[j].items():
            t = tg - T0
            if not (0 <= t < len(th)): continue
            A = F["AB"][tg, 0]; vh = G["horizon_smooth"][tg]
            if A <= 0 or v - vh < 40: continue
            k = np.exp(lk[t]); Z = FOC*(L/A)/(v - vh)*k; X = (u - 960)*Z/(FOC*k); ct, st_ = np.cos(th[t]), np.sin(th[t])
            out.append((c[t] + np.array([ct*X - st_*Z, st_*X + ct*Z]), Z, X))      # world point implied by this sighting
        return out
    keep_c, drop = [], []
    for ci, comp in enumerate(C):
        pts = [r for j in comp for r in rays(j)]
        if len(pts) < 3: drop.extend(comp); continue
        W_ = np.array([p for p, _, _ in pts]); Zs = np.array([z for _, z, _ in pts]); ctr = np.median(W_, 0)
        e = np.linalg.norm(W_ - ctr, axis=1)/(0.06*Zs)                               # scatter of the implied positions, in range-noise units
        spread = np.median(e); drift = np.linalg.norm(np.polyfit(np.arange(len(W_)), W_, 1)[0])*len(W_)   # metres moved over its sightings
        ok = spread < float(__import__("os").environ.get("CLUSTER_TOL", "0.8"))
        print(f"cluster {ci}: {len(comp)} tracks, {len(pts)} sightings, scatter {spread:.2f} (range-noise units), centre at {ctr.round(1)} -> {'ANCHORED (keep)' if ok else 'MOVING (drop)'}")
        if ok: keep_c.append(ci)
        else: drop.extend(comp)
    pickle.dump(sorted(set(drop)), open(sys.argv[6], "wb")); print(f"keep {len(keep_c)} clusters, drop {len(set(drop))} cluster tracks")
