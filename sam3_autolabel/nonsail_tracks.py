"""Tracks that are not sailboats: implied mast height (mast px x range / focal) far below a dinghy's ~4 m (a coach or
mark boat's antenna or console read as a mast). Returns {track: implied height} for flagged tracks of one solved segment.
usage (report over segments): nonsail_tracks.py SEG_DIR [...]"""
import sys, os, pickle, numpy as np
MIN_H = 1.8
def implied(D, S=None):
    if S is None:
        S = pickle.load(open(f"{D}/final0.pkl", "rb"))
    K = pickle.load(open(f"{D}/dino_kps.pkl", "rb")); bs = list(S["boats"]); m = {}
    for kk in K.values():
        g, t = kk.get("track"), kk["t"] - S.get("t0", 0)
        if g not in bs or not (0 <= t < S["p"].shape[1]): continue
        rng = np.linalg.norm(S["p"][bs.index(g), t] - S["c"][t]); L = np.linalg.norm(np.asarray(kk["top"]) - np.asarray(kk["foot"]))
        m.setdefault(g, []).append(L*rng/(2000*np.exp(S["lk"][t])))
    return {g: float(np.median(v)) for g, v in m.items() if len(v) >= 5}
def flagged(D, S=None):
    """absolute (< 1.8 m) AND relative to this solve's own fleet (< 0.45 x median): a solve whose scale is off flags nothing wholesale"""
    h = implied(D, S)
    if not h: return {}
    med = float(np.median(list(h.values()))); return {g: v for g, v in h.items() if v < MIN_H and v < 0.45*med}
if __name__ == "__main__":
    tot = bad = 0
    for D in sys.argv[1:]:
        if not os.path.exists(f"{D}/labels.pkl") or not os.path.exists(f"{D}/final0.pkl"): continue
        L = pickle.load(open(f"{D}/labels.pkl", "rb")); f = flagged(D); n = sum(1 for x in L if x["ok"]); nb = sum(1 for x in L if x["ok"] and x["track"] in f)
        tot += n; bad += nb
        if f: print(f"{os.path.basename(D)}: non-sailboat tracks {sorted((g, round(h, 1)) for g, h in f.items())}, {nb} of {n} ok labels on them")
    print(f"total: {bad} of {tot} ok labels are on non-sailboat tracks")
