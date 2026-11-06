"""Which solve of a segment is the one to use. finalR (the robust buoy re-solve) when it exists; otherwise final0 / final3 by
heading agreement with DINO -- but when the segment was solved as a CONTINUATION (prior.pkl newer than init.pkl), a solve that
strays > 2 m (median) from the continuation prior is not eligible: the tack prior in final3 can override the prior and break
the chain (7.2 m vs 0.2 m on ext_25800_b12)."""
import os, pickle, numpy as np
def agreement(D, S):
    meta = pickle.load(open(f"{D}/seq_meta.pkl", "rb")); R = pickle.load(open(f"{D}/dino_obs_sf.pkl", "rb")); bs = list(S["boats"]); ag = []
    for r in R:
        t = meta[r["c"]]["gfi"] - S["t0"]
        if r["track"] not in bs or not (0 <= t < S["p"].shape[1]): continue
        k = bs.index(r["track"]); fw = np.array(r["fwd_cam"]); e = np.radians(15); gd = np.array([fw[0], fw[2]*np.cos(e)]); gd /= np.linalg.norm(gd)
        w = np.array([np.sin(S["psi"][k, t]), np.cos(S["psi"][k, t])]); ct, st = np.cos(S["th"][t]), np.sin(S["th"][t]); gc = np.array([ct*w[0] + st*w[1], -st*w[0] + ct*w[1]])
        ag.append(np.degrees(np.arccos(np.clip(gd @ gc, -1, 1))) < 30)
    return float(np.mean(ag)) if ag else 0.0
def prior_resid(D, S):
    if not (os.path.exists(f"{D}/prior.pkl") and os.path.exists(f"{D}/init.pkl") and os.path.getmtime(f"{D}/prior.pkl") >= os.path.getmtime(f"{D}/init.pkl")): return None
    P = pickle.load(open(f"{D}/prior.pkl", "rb")); a = int(P.get("anchor", 0)); bs = list(S["boats"]); ca, sa = np.cos(S["th"][a]), np.sin(S["th"][a]); R = np.array([[ca, -sa], [sa, ca]])
    r = [np.linalg.norm(S["p"][bs.index(tr), t] - (S["c"][a] + R @ np.array([x, y]))) for tr, v in P["prior"].items() if tr in bs for (t, x, y) in v if t < S["p"].shape[1]]
    return float(np.median(r)) if r else None
def choose(D, names=("final0", "final3"), _explicit=False):
    """-> (name, S, agreement) or None"""
    if "finalR" not in names and os.path.exists(f"{D}/finalR.pkl") and names == ("final0", "final3") and not _explicit: names = ("finalR",)
    best = None
    for n in names:
        if not os.path.exists(f"{D}/{n}.pkl"): continue
        S = pickle.load(open(f"{D}/{n}.pkl", "rb"))
        if not np.isfinite(S["p"]).all(): continue
        pr = prior_resid(D, S)
        if pr is not None and pr > 2.0 and len(names) > 1: continue
        a = agreement(D, S)
        if best is None or a > best[2]: best = (n, S, a)
    if best is None and len(names) > 1:                                               # nothing respects the prior: fall back to plain agreement
        for n in names:
            if os.path.exists(f"{D}/{n}.pkl"):
                S = pickle.load(open(f"{D}/{n}.pkl", "rb")); a = agreement(D, S)
                if np.isfinite(S["p"]).all() and (best is None or a > best[2]): best = (n, S, a)
    return best
if __name__ == "__main__":
    import sys; b = choose(sys.argv[1], _explicit=True) if "--no-r" in sys.argv else choose(sys.argv[1]); print(b[0] if b else "final0")
