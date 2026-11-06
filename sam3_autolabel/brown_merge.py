"""Merge track fragments of a whole-race solve in WORLD coordinates: an id that ends and one that starts <= MAXG frames later
are one boat when never seen together, the start is within 3 m + 2.5 m/s x gap of the end, and headings agree (< 60 deg).
Greedy by gap, repeated until nothing merges. Rewrites the solve (and its kps ids) in place.   usage: brown_merge.py PREFIX"""
import sys, pickle, numpy as np
from scipy.optimize import linear_sum_assignment
PRE = sys.argv[1]; MAXG = 20
S = pickle.load(open(f"{PRE}.pkl", "rb")); K = pickle.load(open(f"{PRE}_kps.pkl", "rb"))
p, psi, seen, dt, boats = S["p"], S["psi"], S["seen"], S["dt"], list(S["boats"]); merged_total = 0
while True:
    B = len(boats); span = [(np.nonzero(seen[k])[0][0], np.nonzero(seen[k])[0][-1]) for k in range(B)]; C = np.full((B, B), 1e9)
    for a in range(B):
        for b in range(B):
            ta, tb = span[a][1], span[b][0]; gap = tb - ta
            if a == b or not (0 < gap <= MAXG) or (seen[a] & seen[b]).any(): continue
            d = np.linalg.norm(p[a, ta] - p[b, tb]); dh = abs(np.angle(np.exp(1j*(psi[a, ta] - psi[b, tb]))))
            if d < 3 + 2.5*gap*dt and dh < np.radians(60): C[a, b] = d/(3 + 2.5*gap*dt) + dh/np.radians(60)
    r, c = linear_sum_assignment(C); pairs = [(a, b) for a, b in zip(r, c) if C[a, b] < 1e8]
    if not pairs: break
    drop = set()
    for a, b in pairs:
        if a in drop or b in drop: continue
        m = seen[b]; p[a][m] = p[b][m]; psi[a][m] = psi[b][m]; seen[a] |= seen[b]
        ts = np.nonzero(seen[a])[0]                                                     # re-interpolate the gap
        for d in (0, 1): p[a, :, d] = np.interp(np.arange(p.shape[1]), ts, p[a, ts, d])
        psi[a] = np.interp(np.arange(p.shape[1]), ts, np.unwrap(psi[a, ts]))
        for kk in K.values():
            if kk["track"] == boats[b]: kk["track"] = boats[a]
        drop.add(b); merged_total += 1
    keep = [k for k in range(B) if k not in drop]; p, psi, seen = p[keep], psi[keep], seen[keep]; boats = [boats[k] for k in keep]
    if "speed_factor" in S: S["speed_factor"] = np.asarray(S["speed_factor"])[keep]
# known fleet size (FLEET env): a long track that starts while FLEET-1 other long tracks are running, right after the only
# other long track ended, is that boat -- by elimination, whatever the distance (a positioning error around the gap)
import os
FLEET = int(os.environ.get("FLEET", "0"))
if FLEET:
    while True:
        B = len(boats); long_ = [k for k in range(B) if seen[k].sum() >= 60]; span = {k: (np.nonzero(seen[k])[0][0], np.nonzero(seen[k])[0][-1]) for k in long_}; done = False
        for b in long_:
            tb = span[b][0]; running = [k for k in long_ if k != b and span[k][0] <= tb <= span[k][1]]
            ended = [k for k in long_ if k != b and span[k][1] < tb and not (seen[k] & seen[b]).any()]
            if len(running) == FLEET - 1 and len(ended) >= 1:
                a = max(ended, key=lambda k: span[k][1])
                if tb - span[a][1] <= 60:
                    m = seen[b]; p[a][m] = p[b][m]; psi[a][m] = psi[b][m]; seen[a] |= seen[b]; ts = np.nonzero(seen[a])[0]
                    for d in (0, 1): p[a, :, d] = np.interp(np.arange(p.shape[1]), ts, p[a, ts, d])
                    psi[a] = np.interp(np.arange(p.shape[1]), ts, np.unwrap(psi[a, ts]))
                    for kk in K.values():
                        if kk["track"] == boats[b]: kk["track"] = boats[a]
                    keep = [k for k in range(B) if k != b]; print(f"by elimination (fleet of {FLEET}): id {boats[b]} is id {boats[a]} ({tb - span[a][1]} frame gap)")
                    p, psi, seen = p[keep], psi[keep], seen[keep]; boats = [boats[k] for k in keep]; merged_total += 1; done = True; break
        if not done: break
S.update(p=p, psi=psi, seen=seen, boats=boats, phi=np.zeros_like(psi)); pickle.dump(S, open(f"{PRE}.pkl", "wb")); pickle.dump(K, open(f"{PRE}_kps.pkl", "wb"))
print(f"merged {merged_total} fragments -> {len(boats)} boats; seen frames per boat: {[int(s.sum()) for s in seen]}")
