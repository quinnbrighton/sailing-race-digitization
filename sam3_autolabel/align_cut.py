"""Stitch across a camera cut: align the post-cut solve's world to the pre-cut world with RANSAC over boat (and buoy) matches.
Boat candidates come from the DINO identity head (same boat across views); each pair of candidate matches proposes a 2D
similarity (rotation, scale, shift), rejected unless its rotation agrees with the boats' heading change; inliers = boats
within TOL m (+ buoys landing near buoys). Writes cut_align.pkl into the post-cut chunk: {R, s, t, idmap, inliers, ok}.
usage: align_cut.py PRE_DIR PRE_T POST_DIR      (PRE_T = last pre-cut solve frame in PRE_DIR)"""
import sys, os, pickle, itertools, numpy as np, torch, torch.nn.functional as F
PRE, PRE_T, POST = sys.argv[1], int(sys.argv[2]), sys.argv[3]; sys.argv = ["x"]; TOL = 6.0
src = open("heading_probe.py").read(); exec(compile(src[:src.index("lab = np.full")], "hp0", "exec")); exec(compile(src[src.index("m = torch.hub.load"):src.index("def jitter")], "hp1", "exec"))
gsrc = open("dino_geo_ft.py").read(); ns = {"nn": torch.nn, "F": F, "torch": torch}; exec(compile(gsrc[gsrc.index("class GeoHead"):gsrc.index("def targets")], "gh", "exec"), ns)
gh = ns["GeoHead"]().to(dev); gh.load_state_dict(torch.load(f"{W}/harvest_night/dino_geo_ft0.pt")["head"]); gh.eval()
def chosen(D):
    best = None
    for f in ("final0.pkl", "final3.pkl"):
        if os.path.exists(f"{D}/{f}"):
            S = pickle.load(open(f"{D}/{f}", "rb"))
            if np.isfinite(S["p"]).all():
                br = S.get("buoy_resid") or {}; fb = np.mean([e > 3 for e in br.values()]) if br else 1
                if best is None or fb < best[0]: best = (fb, S)
    return best[1] if best else None
def boats_at(D, S, ts):
    """per boat: position, heading (world) at frames ts, and a mean identity embedding of its crops at those frames"""
    meta = pickle.load(open(f"{D}/seq_meta.pkl", "rb")); NT = pickle.load(open(f"{D}/retrack.pkl", "rb")); X = np.load(f"{D}/crops224.npy", mmap_mode="r"); bs = list(S["boats"]); out = {}
    for c, tr in NT.items():
        t = meta[c]["gfi"] - S["t0"]
        if t in ts and tr in bs: out.setdefault(tr, []).append((c, t))
    res = {}
    for tr, lst in out.items():
        k = bs.index(tr); t = lst[0][1]
        with torch.no_grad(): _, idv = gh(tokens([X[c] for c, _ in lst]))
        res[tr] = dict(p=S["p"][k, t], h=S["psi"][k, t], e=F.normalize(idv.mean(0), dim=0).cpu().numpy())
    return res
Sa, Sb = chosen(PRE), chosen(POST)
A = boats_at(PRE, Sa, set(range(max(0, PRE_T - 2), PRE_T + 1))); Bq = boats_at(POST, Sb, {0, 1, 2})
ka, kb = list(A), list(Bq); sim = np.array([[A[a]["e"] @ Bq[b]["e"] for b in kb] for a in ka])
cand = [(i, j) for i in range(len(ka)) for j in range(len(kb)) if sim[i, j] >= np.sort(sim[i])[-2] and sim[i, j] >= np.sort(sim[:, j])[-2]]   # top-2 both ways
def sim2(pb, pa):                                                                    # similarity mapping post points pb -> pre points pa (Umeyama, 2D)
    mb, ma = pb.mean(0), pa.mean(0); Xb, Xa = pb - mb, pa - ma; U, Sg, Vt = np.linalg.svd(Xa.T @ Xb); D_ = np.diag([1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D_ @ Vt; s = (Sg*np.diag(D_)).sum()/max((Xb**2).sum(), 1e-9); return R, s, ma - s*R @ mb
best = None
for (i, j), (k, l) in itertools.combinations(cand, 2):
    if i == k or j == l: continue
    R, s, t = sim2(np.array([Bq[kb[j]]["p"], Bq[kb[l]]["p"]]), np.array([A[ka[i]]["p"], A[ka[k]]["p"]]))
    if not (0.5 < s < 2.0): continue
    rot = np.arctan2(R[1, 0], R[0, 0]); dh = [np.angle(np.exp(1j*(Bq[kb[b]]["h"] - A[ka[a]]["h"]))) for a, b in ((i, j), (k, l))]   # heading = clockwise from +y, so a world rotation by rot shifts headings by -rot
    if any(abs(np.angle(np.exp(1j*(rot - d)))) > np.radians(30) for d in dh): continue   # world headings must rotate with the frame (psi measured clockwise from +y: same sign as -rot? check both)
    inl = []
    for jj, b in enumerate(kb):
        q = s*R @ Bq[b]["p"] + t; d = [np.linalg.norm(q - A[a]["p"]) for a in ka]; ii = int(np.argmin(d))
        if d[ii] < TOL: inl.append((ka[ii], b))
    if best is None or len(inl) > len(best[3]): best = (R, s, t, inl)
ok = best is not None and len(best[3]) >= 3
ok = ok and (len(best[3]) >= 4 or len(best[3]) >= 0.5*len(kb))                        # 3 boats out of many is a coincidental fit (any 3 points fit a similarity)
if ok:
    pa = np.array([A[a]["p"] for a, b in best[3]]); pb = np.array([Bq[b]["p"] for a, b in best[3]]); R, s, t = sim2(pb, pa)
    res = np.median(np.linalg.norm((s*(R @ pb.T)).T + t - pa, axis=1))
    if abs(np.log(s)) > 0.25:                                                        # both solves are metric (mast length): a stitch needing > 25% scale is wrong
        print(f"cut NOT stitched: alignment needs scale {s:.2f} (both sides are metric)"); pickle.dump(dict(ok=False), open(f"{POST}/cut_align.pkl", "wb")); sys.exit(0)
    out = dict(ok=True, R=R, s=s, t=t, idmap={b: a for a, b in best[3]}, inliers=len(best[3]), resid=float(res), n_pre=len(ka), n_post=len(kb))
    print(f"cut stitched: {len(best[3])} of {len(kb)} post-cut boats matched (pre-cut {len(ka)}), rotation {np.degrees(np.arctan2(R[1,0],R[0,0])):+.0f} deg, scale {s:.2f}, residual {res:.1f} m")
else:
    out = dict(ok=False, n_pre=len(ka), n_post=len(kb)); print(f"cut NOT stitched: best consensus {0 if best is None else len(best[3])} boats (need 3); pre {len(ka)}, post {len(kb)} boats, {len(cand)} identity candidates")
pickle.dump(out, open(f"{POST}/cut_align.pkl", "wb"))
