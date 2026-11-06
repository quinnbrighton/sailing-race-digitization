"""Seeded buoy selection with a WATER GUARD. Per frame pair 2 s apart: the static homography is fitted from the strict set,
best candidates first (persistence x contrast x whiteness ordering, PROSAC-style); it is rejected if it also explains the
water (> 30% of water-texture tracks within 3 px). A water homography is fitted from the water tracks. A track is static
only if it follows the static model (< 2 px) clearly better than the water model.   usage: buoy_merge.py STRICT.pkl LOOSE.pkl OUT.pkl"""
import sys, os, pickle, collections, numpy as np, cv2
SF, LF, OUT = sys.argv[1:4]; S, Lz = pickle.load(open(SF, "rb")), pickle.load(open(LF, "rb"))
T0, T1 = int(os.environ.get("T0", "28")), int(os.environ.get("T1", "150"))
def load_opt(p, default):
    return pickle.load(open(p, "rb")) if os.path.exists(p) else default
SC = load_opt(SF.replace(".pkl", "_scores.pkl"), [(len(d), 0.0, 255.0) for d in S]); WT = load_opt(SF.replace(".pkl", "_water.pkl"), [])
def rank(sc):                                                                          # what tends to be static: long-lived, high-contrast, low-saturation
    a = np.array(sc, float); z = lambda x: (x - x.mean())/(x.std() + 1e-9); return z(a[:, 0]) + z(a[:, 1]) - z(a[:, 2])
order = np.argsort(-rank(SC)) if len(SC) == len(S) and len(S) else np.arange(len(S))
Hs, Hw, amb = {}, {}, 0
for t in range(T0, T1 - 4):
    ids = [j for j in order if t in S[j] and t + 4 in S[j]]
    if len(ids) < 4: continue
    a = np.array([S[j][t] for j in ids], np.float32); b = np.array([S[j][t + 4] for j in ids], np.float32)
    top = max(4, len(ids)//2); Hm, inl = cv2.findHomography(a[:top], b[:top], cv2.RANSAC, 2.0)           # fit on the best-ranked half first
    if Hm is None or inl.sum() < 4: Hm, inl = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
    if Hm is None: continue
    wi = [d for d in WT if t in d and t + 4 in d]
    if len(wi) >= 10:
        wa = np.array([d[t] for d in wi], np.float32); wb = np.array([d[t + 4] for d in wi], np.float32)
        wres = np.linalg.norm(cv2.perspectiveTransform(wa.reshape(-1, 1, 2), Hm).reshape(-1, 2) - wb, axis=1)
        if np.mean(wres < 3) > 0.3: amb += 1; continue                                   # the 'static' model explains the water: ambiguous pair
        Hw_, _ = cv2.findHomography(wa, wb, cv2.RANSAC, 3.0)
        if Hw_ is not None: Hw[t] = Hw_
    Hs[t] = Hm
def resid(d, Hd):
    e = [np.linalg.norm(cv2.perspectiveTransform(np.array([[d[t]]], np.float32), H_)[0, 0] - np.array(d[t + 4])) for t, H_ in Hd.items() if t in d and t + 4 in d]
    return (np.median(e) if e else np.nan), len(e)
def is_static(d):
    rs, n = resid(d, Hs); rw, _ = resid(d, Hw)
    return n >= 3 and rs < 2.0 and (np.isnan(rw) or rw > 2*rs + 2.0)
keep_s = [d for d in S if is_static(d) or resid(d, Hs)[1] < 3 and not (resid(d, Hs)[0] > 2.0)]
water_like = sum(1 for d in S if resid(d, Hs)[1] >= 3 and not np.isnan(resid(d, Hw)[0]) and resid(d, Hw)[0] <= 2*resid(d, Hs)[0] + 2.0)
def near_existing(d, pool):
    for q in pool:
        common = [t for t in d if t in q]
        if common and np.median([np.hypot(d[t][0] - q[t][0], d[t][1] - q[t][1]) for t in common]) < 6: return True
    return False
add = [d for d in Lz if len(d) >= 10 and is_static(d)]
add = [d for i, d in enumerate(add) if not near_existing(d, keep_s + add[:i])]
out = keep_s + add; per_t = collections.Counter(t for d in out for t in d)
print(f"static model on {len(Hs)} of {T1 - T0 - 4} frame pairs (water-ambiguous pairs dropped: {amb}; water model on {len(Hw)}); strict kept {len(keep_s)} of {len(S)} ({water_like} follow the water better), loose admitted {len(add)} of {len(Lz)}")
print(f"total {len(out)} buoys; per solve frame median {np.median([per_t.get(t, 0) for t in range(T0, T1)]):.0f}, min {min(per_t.get(t, 0) for t in range(T0, T1))}")
pickle.dump(out, open(OUT, "wb"))
