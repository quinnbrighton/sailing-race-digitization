"""Mainsail-pinned fit: the measured main (per-class layout) and each view's camera are FIXED; the class mesh's hull
and jib hang from the pinned mast with 2 DOF: rotation psi about the mast (heading relative to the sail = boom angle)
and pitch about the gooseneck. Mesh -> layout frame: mesh main head on the layout head, mesh mast on the layout mast,
metres -> luff lengths from the mesh's own hoist (head -> gooseneck) vs the layout's gooseneck depth.
Score: IoU(hull, DINO hull) + IoU(jib + measured main, DINO sail) + jib tack keypoint + DINO bow/stern regions."""
import argparse, os, pickle, numpy as np, cv2
import fit_mesh_to_mask as FM, keypoints as KP
ap = argparse.ArgumentParser(); ap.add_argument("--cls", type=int, default=0); ap.add_argument("--out", required=True); ap.add_argument("--dz", type=float, default=0.0, help="GLOBAL shift of the hung hull/jib along the mast (luff lengths, + = up); shared by all views")
ap.add_argument("--anchor", default="boom", choices=("boom", "tack", "tack_up1ft")); ap.add_argument("--psi-max", type=float, default=100.0)
ap.add_argument("--elev-range", default="", help="lo,hi deg: per view, tilt the pinned camera about its image x-axis so the view elevation (over the plane normal to the mast) lies in this range; searched jointly")
ap.add_argument("--w-forestay", type=float, default=0.0, help="weight of the DINO forestay keypoints (forestay_kp.pkl), used only where detected")
ap.add_argument("--layout", default="", help="layout npz (default main_layout_v2_cls<cls>.npz)")
ap.add_argument("--bs-tiebreak", type=int, default=0, help="1 = break the forestay depth-mirror with the DINO bow/stern regions (else the full hull/sail score)")
ap.add_argument("--jib-head-up", type=float, default=0.0, help="raise the jib head (forestay attachment on the mast) by this many metres along the mast; tack fixed")
ap.add_argument("--hull-up", type=float, default=0.0, help="raise the hull (and the jib foot with it, head fixed so the tack stays on the bow) by this many metres along the mast, relative to the mast/mainsail")
ap.add_argument("--jib-foot-up", type=float, default=0.0, help="raise the whole jib FOOT (tack and clew) by this many metres along the mast, head fixed (user: one foot = 0.3048)")
ap.add_argument("--jib-clew-up", type=float, default=0.0, help="raise the jib clew by this many metres along the mast (tack and head fixed, cloth follows linearly by its clew barycentric weight); user: 8 in = 0.2032")
ap.add_argument("--boom-up", type=float, default=0.0, help="raise the boom at the gooseneck by this many luff lengths (the hull hang point does NOT move)")
ap.add_argument("--boom-rise", type=float, default=8.3, help="boom angle above the mast-normal plane, degrees (user clew correction gave 8.3)")
ap.add_argument("--boom-check", type=int, default=1, help="1 = report each view's boom distance to the DINO boom line (needs the DINO class maps)")
ap.add_argument("--boom-fit", type=int, default=0, help="1 = per-view hoist scale (rig stretched along the mast about the head, 0.85-1.15) so the projected boom meets the DINO boom line (bottom edge of the DINO main region) while the luff keypoints stay on the luff")
ap.add_argument("--w-order", type=float, default=0.0, help="weight of the jib/main depth-order check: in their image overlap the nearer sail must be the one DINO labels there")
ap.add_argument("--staged", type=int, default=0, help="1 = main -> forestay -> jib: heading + elevation from forestay/bow-stern/main keypoints only; jib camber+face from the DINO jib region only; silhouettes only reported")
ap.add_argument("--jib-camber", type=int, default=1, help="1 = per view jib camber depth (0..0.18 of chord) and face (+/-), chosen by the fit")
ap.add_argument("--n-tracks", type=int, default=0, help="fit all views of this many random tracks (with >= 3 views) instead of --limit random views")
ap.add_argument("--track-pass", type=int, default=1, help="1 = refit views > 30 deg off their track's median heading within +-15 deg of it")
ap.add_argument("--chord-scale", type=int, default=1, help="1 = per view, scale the main's chord (leech reach) with the camera fixed; luff/tack unchanged")
ap.add_argument("--heading-from", default="all", choices=("all", "forestay"), help="forestay: heading = the rotation about the measured mast that puts the hung forestay through the DINO forestay keypoints (mast + forestay + centreline coplanar); silhouettes only report")
ap.add_argument("--pitch", type=int, default=0, help="1 = allow hull pitch about the gooseneck. OFF by default: it tilts the hung mast + forestay away from the measured mast, breaking mast/forestay/centreline coplanarity")
ap.add_argument("--jib-plane", type=int, default=1, help="1 = jib held in the plane of the mast and the hull centreline (no jib swing)")
ap.add_argument("--camber-flip", type=int, default=1, help="1 = per view, try the measured main with its camber reflected (other face of the sail seen) and keep the better")
ap.add_argument("--hull-scale", type=float, default=1.0, help="GLOBAL scale of the hung hull+jib relative to the measured main (shared by all views)")
ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
H = __import__("os").environ.get("HARVEST_DIR", "/path/to/workspace/harvest_run"); R = 224; MESH = "cfj" if a.cls == 0 else "c420"; FM.set_class(MESH)
keys, names, _ = KP.candidates(FM.V0, FM.G, FM.AXR); kp = dict(zip(names, keys))
L = np.load(a.layout or f"{H}/main_layout_v2_cls{a.cls}.npz"); S, rv, ls, tt, flip, crops = L["S"], L["rv"], L["ls"], L["tt"], L["flip"], L["crops"]
Zv = np.load(f"{H}/main_points_v2.npz"); LUFF = set(int(q) for q in Zv["luff"]); body = [q for q in range(len(S)) if q not in LUFF]
ang = np.arctan2(np.median(S[body, 1]), np.median(S[body, 0])); e_w = np.array([np.cos(ang), np.sin(ang), 0.0]); e_n = np.array([-np.sin(ang), np.cos(ang), 0.0]); zh = np.array([0, 0, 1.0])
# boom from the class layout (lower envelope of the body points)
u_ = -S[:, 2]; w_ = S @ e_w; foot = []
for b0 in np.arange(0.05, w_.max() + 0.06, 0.06):
    sel = [q for q in body if b0 - 0.06 <= w_[q] < b0]
    if sel: foot.append(max(sel, key=lambda q: u_[q]))
P3 = S[sorted(set(foot))]; c_ = P3.mean(0); _, _, Vt = np.linalg.svd(P3 - c_); d_ = Vt[0] if Vt[0] @ e_w > 0 else -Vt[0]
goose_line = c_ + (-np.dot(c_[:2], d_[:2])/max(np.dot(d_[:2], d_[:2]), 1e-9))*d_
# the main's TACK = the lowest luff keypoint of the measured layout, on the mast: that is the gooseneck (user)
tack_z = min(S[q, 2] for q in LUFF); goose = np.array([0.0, 0.0, tack_z]) if a.anchor == "tack" else goose_line; gdepth = abs(goose_line[2])
if a.anchor == "tack_up1ft":
    # user: the MAINSAIL tack (boom at the mast) sits a foot too low; the gooseneck is the main tack. Iterate the scale:
    # gooseneck depth d -> metres per luff length = hoist / d -> one foot in luff lengths -> d = lowest luff depth - 1 ft.
    d = abs(tack_z)
    for _ in range(5): unit_ = 4.83/d; d = abs(tack_z) - 0.3048/unit_
    goose = np.array([0.0, 0.0, -d]); gdepth = d
    # the main's FOOT lies along the boom: boom from the gooseneck rising to the clew (8.3 deg above horizontal after the
    # user's clew correction); per chord station the lowest main point is put ON the boom, anything below it raised to it
    S = S.copy(); rise = np.tan(np.radians(a.boom_rise)); wq_ = S @ e_w; zboom = -d + a.boom_up + rise*np.clip(wq_, 0, None)
    near = (S[:, 2] - zboom < 0.10) & ~np.isin(np.arange(len(S)), list(LUFF)); S[near, 2] = zboom[near]   # only points already at the foot
    low = S[:, 2] < zboom; S[low, 2] = zboom[low]; nfoot = int(near.sum())
    wmax = float(np.percentile(wq_[~np.isin(np.arange(len(S)), list(LUFF))], 98))
    foot_pts = np.array([[t*wmax*e_w[0], t*wmax*e_w[1], -d + a.boom_up + rise*t*wmax] for t in np.linspace(0, 1, 12)])
    S = np.vstack([S, foot_pts])                                                    # extra outline points ALONG the boom (indices past the keypoints)
    BOOM_L = foot_pts[[0, -1]]
    print(f"main foot: {nfoot} points already at the foot snapped to the boom, {int(low.sum())} below-boom raised, 12 boom outline points added", flush=True)
    print(f"main tack / gooseneck raised one foot: depth {abs(tack_z):.3f} -> {d:.3f} luff lengths; {int(low.sum())} main points clipped to the boom", flush=True)
print(f"gooseneck from the main tack (lowest luff keypoint): depth {abs(tack_z):.3f} luff lengths (boom-line estimate was {abs(goose_line[2]):.3f})", flush=True)
# mesh frame: mast, main head, gooseneck, scale
mb, mt = FM.V0[kp["mast_base"][0]], FM.V0[kp["mast_top"][0]]; up = (mt - mb)/np.linalg.norm(mt - mb)
mlo, mhi = FM.G["mainsail"]; a0 = np.asarray(FM.AXR["mainsail"][0]); dm = np.asarray(FM.AXR["mainsail"][1]) - a0; dm /= np.linalg.norm(dm)
qm = FM.V0[mlo:mhi] + FM.CTR - a0; alm = qm @ dm; pem = np.linalg.norm(qm - np.outer(alm, dm), axis=1); luff = pem < pem.min() + 0.12*(pem.max() - pem.min())
zh_m = float((FM.V0[mlo:mhi][luff])[np.argmax(alm[luff]), 2]); zg_m = float((FM.V0[mlo:mhi][luff])[np.argmin(alm[luff]), 2])
head_m = mb + up*(zh_m - mb[2])/up[2]; goose_m = mb + up*(zg_m - mb[2])/up[2]; UNIT = np.linalg.norm(head_m - goose_m)/gdepth/a.hull_scale   # metres per luff length
aft_m = np.array([1.0, 0, 0]) - up*up[0]; aft_m /= np.linalg.norm(aft_m); lat_m = np.cross(up, aft_m)
print(f"class {a.cls} ({MESH}): {len(crops)} pinned views; mesh hoist {np.linalg.norm(head_m - goose_m):.2f} m -> {UNIT:.2f} m per luff length; layout gooseneck depth {gdepth:.3f}", flush=True)
hlo, hhi = FM.G["hull"]; jlo, jhi = FM.G["jib"]; ib, is_ = kp["bow"][0], kp["stern"][0]; jt = kp["jib_tack"]
JCB = None
def jib_bump(V):
    """per jib vertex: normalised camber profile 4 d (dmax - d) / dmax^2 (0 on the forestay and the leech, 1 mid-chord) times dmax (m)."""
    jt_ = V[kp["jib_tack"][0]]*(1 - kp["jib_tack"][2]) + V[kp["jib_tack"][1]]*kp["jib_tack"][2]; jh_ = V[kp["jib_head"][0]]*(1 - kp["jib_head"][2]) + V[kp["jib_head"][1]]*kp["jib_head"][2]
    u_ = (jh_ - jt_)/np.linalg.norm(jh_ - jt_); Q = V[jlo:jhi] - jt_; d = np.linalg.norm(Q - np.outer(Q @ u_, u_), axis=1); dmax = max(d.max(), 1e-6)
    return 4*d*(dmax - d)/dmax**2*dmax
JC = {}
def mesh_V(tm):
    p = np.array([0, np.pi/2, 0, 0, 1, 0, 0, tm, 0, 0]); u, v, z, _ = FM.project_full(p)
    V_ = np.stack([u, v, z], 1) - FM.CTR[None]            # project_full returns the RAW frame; mast/gooseneck refs are in the CENTRED frame (FM.V0)
    if a.jib_clew_up or a.jib_foot_up or a.hull_up or a.jib_head_up:
        kq = lambda k: V_[kp[k][0]]*(1 - kp[k][2]) + V_[kp[k][1]]*kp[k][2]
        ta, hd, cl = kq("jib_tack"), kq("jib_head"), kq("jib_clew"); A2 = np.stack([hd - ta, cl - ta], 1)
        bc = np.linalg.lstsq(A2, (V_[jlo:jhi] - ta).T, rcond=None)[0]                  # (head, clew) barycentric weights per jib vertex
        upv = (hd - ta)/np.linalg.norm(hd - ta); upv = np.array([0.0, 0.0, 1.0]) if "up" not in globals() else up/np.linalg.norm(up)
        ust = (hd - ta)/np.linalg.norm(hd - ta)                                            # up the forestay, from the stem fitting toward the head
        V_ = V_.copy(); wf_ = np.clip(1 - bc[0], 0, 1)[:, None]; V_[jlo:jhi] += np.clip(bc[0], 0, 1)[:, None]*a.jib_head_up*upv[None]
        V_[jlo:jhi] += np.clip(bc[1], 0, 1)[:, None]*a.jib_clew_up*upv[None] + wf_*a.hull_up*upv[None] + wf_*a.jib_foot_up*ust[None]   # foot raised ALONG the stay: the tack stays on the forestay line above the stem
        V_[hlo:hhi] += a.hull_up*upv[None]                                                # hull up the mast; the jib tack (foot) moves with it
    return V_
def to_layout(V, psi, pitch):
    Q = V - goose_m[None]; cp, sp = np.cos(pitch), np.sin(pitch)                    # pitch about the lateral axis through the gooseneck
    a_, l_, z_ = Q @ aft_m, Q @ lat_m, Q @ up; a2, z2 = cp*a_ + sp*z_, -sp*a_ + cp*z_
    aft_l = np.cos(psi)*e_w + np.sin(psi)*e_n; lat_l = np.cross(zh, aft_l)
    return goose[None] + (a2[:, None]*aft_l + l_[:, None]*lat_l + z2[:, None]*zh)/UNIT + np.array([0, 0, a.dz])
TILT = {}; ZC = {}; KCH = {}; KZ = {}
S_ref = S - 2*(S @ e_n)[:, None]*e_n[None]                                         # camber reflected about the luff-chord plane
def S_of(f_):
    S_ = S_ref if ZC.get(f_, 1) < 0 else S; k_ = KCH.get(f_, 1.0)
    return S_ if k_ == 1.0 else S_ + (k_ - 1.0)*(S_ @ e_w)[:, None]*e_w[None]       # chord stretch; luff points (on the mast) unchanged
def cam(f_):
    R3 = cv2.Rodrigues(rv[f_])[0]; de = TILT.get(f_, 0.0)
    if de: c_, s_ = np.cos(de), np.sin(de); R3 = np.array([[1, 0, 0], [0, c_, -s_], [0, s_, c_]]) @ R3
    return R3
def elev_of(R3): return np.degrees(np.arcsin(np.clip(abs(R3[2, 2]), 0, 1)))
def proj(f_, P):
    R2 = cam(f_)[:2]; fl = -1.0 if flip[f_] else 1.0; return (np.exp(ls[f_])*(R2 @ (P*np.array([1, fl, KZ.get(f_, 1.0)])).T)).T + tt[f_]
def fill(pts):
    img = np.zeros((R, R), np.uint8)
    if len(pts) >= 3: cv2.fillConvexPoly(img, cv2.convexHull(np.round(pts).astype(np.int32)), 1)
    return img.astype(bool)
BMk = np.load(f"{H}/crops224_masks_dec.npy", mmap_mode="r"); CT = np.load(f"{H}/crops_hull224_T.npy"); HM = np.load(f"{H}/crops_hull224_masks.npy", mmap_mode="r")
G_ = np.load(f"{H}/landmarks_sail_grid.npz"); GD = G_["D"]; gidx = {int(c): n for n, c in enumerate(G_["crops"])}
import part_region_assign as PRA; RC = PRA.centroids([int(c) for c in crops])
CM = PRA.classmaps([int(c) for c in crops]) if (a.w_order > 0 or a.staged or a.boom_fit or a.boom_check) else {}
A = np.load(f"{H}/landmarks_tracks.npz"); SEG = np.load(f"{H}/crops224_segment.npy")
tr = {int(c): (int(SEG[int(c)]), int(f)) for c, f in zip(A["crops"], A["frame"])}   # VERIFIED same-boat segment (verify_tracks.py), not the raw tracker id
Vcache = {}
def Vt_(tm, f_=None):
    global JCB
    if a.jib_plane: tm = 0.0                                                       # hull is rigid; jib stays coplanar with mast + centreline
    k = round(float(tm), 2)
    if k not in Vcache: Vcache[k] = mesh_V(k)
    V = Vcache[k]
    if a.jib_camber and f_ is not None and JC.get(f_, 0.0) != 0.0:
        if JCB is None: JCB = jib_bump(V)
        V = V.copy(); V[jlo:jhi] = V[jlo:jhi] + JC[f_]*JCB[:, None]*lat_m[None]     # signed camber fraction: sign = face
    return V
FS = pickle.load(open(f"{H}/forestay_kp.pkl", "rb")) if a.w_forestay > 0 else []
names_ = list(np.load(f"{H}/main_points_v2.npz")["names"])
A2 = np.load(f"{H}/landmarks_tracks.npz"); AD2 = A2["D"]; aidx2 = {int(c): n for n, c in enumerate(A2["crops"])}
def main_obs(c):
    out = []
    for q, nm in enumerate(names_):
        if nm.startswith("G"): x = GD[gidx[c], int(nm[1:])] if c in gidx else None
        else: x = AD2[aidx2[c], {"L0": 0, "L2": 2, "L7": 7, "L10": 10}[nm]] if c in aidx2 else None
        if x is not None and not np.isnan(x[0]) and q not in LUFF: out.append((q, x))
    return out
def solve_chord(f_, c):
    """closed-form 1-D least squares for the chord scale k with the camera fixed (projection is linear in k)."""
    obs_ = main_obs(c)
    if len(obs_) < 6: return 1.0
    S_ = S_ref if ZC.get(f_, 1) < 0 else S; R2 = cam(f_)[:2]*np.exp(ls[f_]); fl = np.array([1, -1 if flip[f_] else 1, 1])
    q_ = np.array([q for q, _ in obs_]); X_ = np.array([x for _, x in obs_])
    base = (R2 @ (S_[q_]*fl).T).T + tt[f_]; dirv = (R2 @ (((S_[q_] @ e_w)[:, None]*e_w[None])*fl).T).T
    num = np.sum(dirv*(X_ - base)); den = np.sum(dirv*dirv); return float(np.clip(1.0 + num/max(den, 1e-9), 0.6, 1.3))
def boom_line(c):
    """DINO boom line: bottom edge of the DINO main region (class 2) per token column inside the decoder mask, robust
    (Theil-Sen) line y = a x + b in crop pixels. None if fewer than 5 columns or a poor fit."""
    if c not in CM: return None
    bm = cv2.resize(np.unpackbits(BMk[c])[:R*R].reshape(R, R).astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA) >= 0.5
    mn = (CM[c] == 2) & bm; xs, ys = [], []
    for x in range(32):
        col = np.nonzero(mn[:, x])[0]
        if len(col) >= 2: xs.append((x + 0.5)*7.0); ys.append((col.max() + 1)*7.0)
    if len(xs) < 5: return None
    xs, ys = np.array(xs), np.array(ys); sl = [(ys[j] - ys[i])/(xs[j] - xs[i]) for i in range(len(xs)) for j in range(i + 1, len(xs)) if xs[j] != xs[i]]
    a_ = float(np.median(sl)); b_ = float(np.median(ys - a_*xs)); res_ = np.abs(ys - (a_*xs + b_))
    inl = res_ < 7.0
    if inl.sum() < 5: return None
    return a_, b_, float(xs[inl].min()), float(xs[inl].max()), float(np.median(res_[inl]))
def solve_kz(f_, c):
    """hoist scale: projected boom onto the DINO boom line + luff keypoints onto the projected luff (both px)."""
    bl = boom_line(c)
    if bl is None or "BOOM_L" not in globals(): return 1.0, float("nan")
    a_, b_, x0, x1, _ = bl; seg = BOOM_L[0][None]*(1 - np.linspace(0, 1, 9)[:, None]) + BOOM_L[1][None]*np.linspace(0, 1, 9)[:, None]
    lo = [(q, x) for q, x in luff_obs(c)]
    def J(kz):
        KZ[f_] = kz; p = proj(f_, seg); keep = (p[:, 0] >= x0 - 7) & (p[:, 0] <= x1 + 7)
        if keep.sum() < 3: return 1e9, 1e9
        db = float(np.mean(np.abs(a_*p[keep, 0] - p[keep, 1] + b_)/np.sqrt(a_*a_ + 1)))
        if lo: Pm = proj(f_, S_of(f_)); dl = float(np.median([np.linalg.norm(Pm[q] - x) for q, x in lo]))
        else: dl = 0.0
        return db + dl, db
    old = KZ.get(f_, 1.0); best = min((J(k) + (k,) for k in np.arange(0.85, 1.1501, 0.01)), key=lambda t: t[0])
    j1 = J(1.0)
    if best[0] < j1[0] - 1.0: KZ[f_] = float(best[2]); return float(best[2]), best[1]
    KZ[f_] = 1.0; return 1.0, j1[1]
def luff_obs(c):
    out = []
    for q, nm in enumerate(names_):
        if q not in LUFF: continue
        if nm.startswith("G"): x = GD[gidx[c], int(nm[1:])] if c in gidx else None
        else: x = AD2[aidx2[c], {"L0": 0, "L2": 2, "L7": 7, "L10": 10}[nm]] if c in aidx2 else None
        if x is not None and not np.isnan(x[0]): out.append((q, x))
    return out
RCAN_FJ = pickle.load(open(f"{H}/region_canon_cfj.pkl", "rb")) if (a.cls == 0 and os.path.exists(f"{H}/region_canon_cfj.pkl")) else {}
BSI = tuple(int(x) for x in os.environ.get("BS_IDS", "2,10").split(","))   # bow, stern hull-region ids (part_regions.npz)
BS_V = {BSI[0]: RCAN_FJ[BSI[0]]["vertex"] if BSI[0] in RCAN_FJ else ib, BSI[1]: RCAN_FJ[BSI[1]]["vertex"] if BSI[1] in RCAN_FJ else is_}
res = []
def _views():
    if a.n_tracks:
        import collections
        bt = collections.defaultdict(list)
        for f0 in range(len(crops)): bt[tr.get(int(crops[f0]), (0, 0))[0]].append(f0)
        tl = [t for t, v in bt.items() if len(v) >= 3]; rr = np.random.default_rng(1); rr.shuffle(tl)
        return [f0 for t in tl[:a.n_tracks] for f0 in bt[t]]
    return range(len(crops)) if not a.limit else np.random.default_rng(1).choice(len(crops), a.limit, replace=False)
for f_ in _views():
    c = int(crops[f_]); boat = np.unpackbits(BMk[c])[:R*R].reshape(R, R).astype(bool)
    hm = cv2.warpAffine(np.unpackbits(HM[c])[:R*R].reshape(R, R).astype(np.uint8), cv2.invertAffineTransform(CT[c].astype(np.float64)), (R, R), flags=cv2.INTER_NEAREST).astype(bool)
    oh = hm & boat; os_ = boat & ~cv2.dilate(hm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if oh.sum() < 40: continue
    if a.chord_scale: TILT[f_] = 0.0; ZC[f_] = 1; KCH[f_] = solve_chord(f_, c)
    BERR = float("nan")
    if a.boom_fit: TILT[f_] = 0.0; _, BERR = solve_kz(f_, c)
    fsk = [(GD[gidx[c], k], t_) for k, t_ in FS if c in gidx and not np.isnan(GD[gidx[c], k, 0])]   # only detected ones
    if fsk:   # drop points that lie ON THE MAST in the image: those are mast, not jib luff
        TILT[f_] = 0.0; m0, m1 = proj(f_, np.array([[0, 0, 0.0], [0, 0, goose[2]]])); mu_ = (m1 - m0)/max(np.linalg.norm(m1 - m0), 1e-6); mn_ = np.array([-mu_[1], mu_[0]])
        fsk = [(x, t_) for x, t_ in fsk if abs(np.dot(x - m0, mn_)) > 4.0]
    jk = GD[gidx[c], 100] if c in gidx else np.array([np.nan, np.nan]); rc = RC.get(c, {})
    def fs_err(psi):
        tm = 0.0; Vl = to_layout(Vt_(tm), psi, 0.0); P2 = proj(f_, Vl)
        ta = P2[jt[0]]*(1 - jt[2]) + P2[jt[1]]*jt[2]; jh = kp["jib_head"]; hd_ = P2[jh[0]]*(1 - jh[2]) + P2[jh[1]]*jh[2]
        return float(np.mean([np.linalg.norm(ta + t_*(hd_ - ta) - x) for x, t_ in fsk])) if fsk else 1e9
    def score_noorder(psi):
        w0 = a.w_order; a.w_order = 0.0; v_ = score(psi, 0.0); a.w_order = w0; return v_
    def score(psi, pitch, parts=False):
        tm = float(np.clip(-((psi + np.pi) % (2*np.pi) - np.pi), -FM.MAIN_MAX, FM.MAIN_MAX))
        Vl = to_layout(Vt_(tm, f_), psi, pitch); P2 = proj(f_, Vl); hull = fill(P2[hlo:hhi]); jib = fill(P2[jlo:jhi]); main2d = fill(proj(f_, S_of(f_))); sail = jib | main2d
        s_ = 0.55*FM.iou(hull, oh) + 0.35*FM.iou(sail, os_) + 0.10*FM.iou(hull | sail, boat)
        if a.w_order > 0 and c in CM:
            ov = cv2.resize((jib & main2d).astype(np.uint8), (32, 32), interpolation=cv2.INTER_AREA) > 0
            cm_ = CM[c]; lab = cm_[ov]; lab = lab[(lab == 2) | (lab == 3)]
            if len(lab) >= 3:
                R3_ = cam(f_); flv = np.array([1, -1 if flip[f_] else 1, 1])
                dj = float(np.mean((R3_ @ (Vl[jlo:jhi]*flv).T)[2])); dmn = float(np.mean((R3_ @ (S_of(f_)*flv).T)[2]))
                front_jib = dj < dmn; frac_jib = float(np.mean(lab == 3))
                s_ -= a.w_order*(1 - frac_jib if front_jib else frac_jib)
        if not np.isnan(jk[0]): jp = P2[jt[0]]*(1 - jt[2]) + P2[jt[1]]*jt[2]; s_ -= 0.08*min(np.linalg.norm(jp - jk), 15)/15
        if fsk:
            ta = P2[jt[0]]*(1 - jt[2]) + P2[jt[1]]*jt[2]; jh = kp["jib_head"]; hd_ = P2[jh[0]]*(1 - jh[2]) + P2[jh[1]]*jh[2]
            e_ = np.mean([min(np.linalg.norm(ta + t_*(hd_ - ta) - x), 15) for x, t_ in fsk]); s_ -= a.w_forestay*e_/15
        for rid, mi in ((BSI[0], ib), (BSI[1], is_)):
            if rid in rc: s_ -= 0.06*min(np.linalg.norm(P2[mi] - np.array(rc[rid][:2])), 20)/20
        return (s_, hull, jib, sail, P2) if parts else s_
    # psi: the sail trails aft, so the hull's aft direction is within +-100 deg of the sail chord direction
    tilts = [0.0]
    if a.elev_range:
        lo_e, hi_e = map(float, a.elev_range.split(",")); R0 = cv2.Rodrigues(rv[f_])[0]; tilts = []
        for de in np.radians(np.arange(-60, 60.5, 3)):
            c_, s_ = np.cos(de), np.sin(de); e_ = elev_of(np.array([[1, 0, 0], [0, c_, -s_], [0, s_, c_]]) @ R0)
            if lo_e <= e_ <= hi_e: tilts.append(de)
        if not tilts: tilts = [0.0]
    if a.staged and len(fsk) >= 3:
        mobs = main_obs(c)
        def main_err():
            if not mobs: return 0.0
            mp_ = proj(f_, S_of(f_)); return float(np.median([np.linalg.norm(mp_[q] - x) for q, x in mobs]))
        bests = (1e9, 0.0, 0.0)
        for de in tilts:                                                            # stage 2: forestay + bow/stern + main keypoints only
            TILT[f_] = de; me_ = main_err()
            for ps in np.radians(np.arange(-a.psi_max, a.psi_max + 1, 2)):
                P2_ = proj(f_, to_layout(Vt_(0.0), ps, 0.0)); ta = P2_[jt[0]]*(1 - jt[2]) + P2_[jt[1]]*jt[2]; jh = kp["jib_head"]; hd_ = P2_[jh[0]]*(1 - jh[2]) + P2_[jh[1]]*jh[2]
                fe = float(np.mean([np.linalg.norm(ta + t_*(hd_ - ta) - x) for x, t_ in fsk]))
                eb = [np.linalg.norm(P2_[BS_V[rid]] - np.array(rc[rid][:2])) for rid in BSI if rid in rc]
                j_ = fe + 0.5*(np.mean(eb) if eb else 0.0) + me_
                if j_ < bests[0]: bests = (j_, ps, de)
        TILT[f_] = bests[2]
        for ps in bests[1] + np.radians(np.arange(-2, 2.25, 0.25)):
            if fs_err(ps) < fs_err(bests[1]): bests = (bests[0], ps, bests[2])
        best = (score(bests[1], 0.0), bests[1], 0.0)
        if a.jib_camber and c in CM:                                                # stage 3: jib camber + face against the DINO JIB region only
            bmk = cv2.resize(boat.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA) >= 0.5
            jt_obs = cv2.resize(((CM[c] == 3) & bmk).astype(np.uint8), (R, R), interpolation=cv2.INTER_NEAREST).astype(bool)
            if jt_obs.sum() > 30:
                bj = (-1, 0.0)
                for cj in (0.0, -0.18, -0.12, -0.06, 0.06, 0.12, 0.18):
                    JC[f_] = cj; P2_ = proj(f_, to_layout(Vt_(0.0, f_), bests[1], 0.0)); v_ = FM.iou(fill(P2_[jlo:jhi]), jt_obs)
                    if v_ > bj[0]: bj = (v_, cj)
                JC[f_] = bj[1]
    elif a.heading_from == "forestay" and len(fsk) >= 3:
        # the forestay fixes the centre-plane but an orthographic view cannot tell the two depth-mirrored plane
        # orientations apart: keep every heading whose forestay error is within 2 px of the best, let the hull choose
        cands = []
        for de in tilts:
            TILT[f_] = de
            for ps in np.radians(np.arange(-a.psi_max, a.psi_max + 1, 2)): cands.append((fs_err(ps), ps, de))
        emin = min(c_[0] for c_ in cands); keep_ = [c_ for c_ in cands if c_[0] <= emin + 2.0]
        if a.bs_tiebreak and ((BSI[0] in rc) or (BSI[1] in rc)):
            # JOINT: forestay error + bow/stern region error over ALL headings (the right one need not be within 2 px)
            def bs_err(ps, de):
                TILT[f_] = de; P2_ = proj(f_, to_layout(Vt_(0.0), ps, 0.0)); eb = [np.linalg.norm(P2_[BS_V[rid]] - np.array(rc[rid][:2])) for rid in BSI if rid in rc]
                return float(np.mean(eb))
            # heading per elevation from forestay + bow/stern; the elevation itself chosen by the full hull/sail score
            per_tilt = {}
            for c_ in cands: per_tilt.setdefault(c_[2], []).append((c_[0] + 0.5*bs_err(c_[1], c_[2]), c_))
            keep_ = []
            for de_, lst in per_tilt.items():                                         # two best DISTINCT headings per elevation
                lst.sort(key=lambda t: t[0]); keep_.append(lst[0][1])
                far = [t for t in lst[1:] if abs(((t[1][1] - lst[0][1][1]) + np.pi) % (2*np.pi) - np.pi) > np.radians(20)]
                if far: keep_.append(far[0][1])
        best_sc = -9; bestf = keep_[0]
        have_bs = False   # bow/stern already used above when available; the elevation is chosen by the full score
        for e_, ps, de in keep_:
            TILT[f_] = de
            if have_bs:   # mirror broken by the DINO bow/stern regions: each must sit at its own end of the hung centreline
                P2_ = proj(f_, to_layout(Vt_(0.0), ps, 0.0)); eb = 0.0
                for rid in BSI:
                    if rid in rc: eb += np.linalg.norm(P2_[BS_V[rid]] - np.array(rc[rid][:2]))
                sc_ = -eb + 1e-3*score(ps, 0.0)
            else: sc_ = score(ps, 0.0)
            if sc_ > best_sc: best_sc, bestf = sc_, (e_, ps, de)
        TILT[f_] = bestf[2]
        if a.chord_scale: KCH[f_] = solve_chord(f_, c)
        for ps in bestf[1] + np.radians(np.arange(-2, 2.25, 0.25)):
            e_ = fs_err(ps)
            if e_ < bestf[0]: bestf = (e_, ps, bestf[2])
        zbest = max(((score(bestf[1], 0.0), z_) for z_ in ((1, -1) if a.camber_flip else (1,)) if not ZC.__setitem__(f_, z_)), key=lambda t: t[0])[1]; ZC[f_] = zbest
        best = (score(bestf[1], 0.0), bestf[1], 0.0)
    else:
     best = (-9, 0, 0, 0, 1)
     for zc_ in ((1, -1) if a.camber_flip else (1,)):
        ZC[f_] = zc_
        for de in tilts:
            TILT[f_] = de
            b_ = max(((score(ps, pt), ps, pt) for ps in np.radians(np.arange(-a.psi_max, a.psi_max + 1, 4)) for pt in (np.radians((-4, 0, 4)) if a.pitch else (0.0,))), key=lambda t: t[0])
            if b_[0] > best[0]: best = (b_[0], b_[1], b_[2], de, zc_)
     TILT[f_] = best[3]; ZC[f_] = best[4]
     best = max(((score(ps, pt), ps, pt) for ps in best[1] + np.radians(np.arange(-4, 4.5, 1)) for pt in ((best[2] + np.radians((-2, 0, 2))) if a.pitch else (0.0,))), key=lambda t: t[0])
    if a.jib_camber and not a.staged:
        bestj = (score(best[1], best[2]), 0.0)
        for cj in (-0.18, -0.12, -0.06, 0.06, 0.12, 0.18):
            JC[f_] = cj; v_ = score(best[1], best[2])
            if v_ > bestj[0]: bestj = (v_, cj)
        JC[f_] = bestj[1]
    s_, hull, jib, sail, P2 = score(best[1], best[2], parts=True)
    R3 = cam(f_); fl = -1.0 if flip[f_] else 1.0
    bow_l = to_layout(Vt_(0.0)[[ib, is_]], best[1], best[2]); bvec = (bow_l[0] - bow_l[1]); bvec[2] = 0; bc = R3 @ (bvec*np.array([1, fl, 1]))
    res.append(dict(c=c, f=f_, psi=best[1], pitch=best[2], score=s_, hull_iou=FM.iou(hull, oh), sail_iou=FM.iou(sail, os_), boat_iou=FM.iou(hull | sail, boat),
                    boom=float(np.degrees(abs((best[1] + np.pi) % (2*np.pi) - np.pi))), nfs=len(fsk), jc=float(JC.get(f_, 0.0)), kch=float(KCH.get(f_, 1.0)), bs=int((BSI[0] in rc) or (BSI[1] in rc)), fs_err=float(fs_err(best[1])) if fsk else float("nan"), tilt=float(TILT.get(f_, 0.0)), kz=float(KZ.get(f_, 1.0)), boom_err=BERR, elev=float(elev_of(cam(f_))), zc=int(ZC.get(f_, 1)), elev0=float(elev_of(cv2.Rodrigues(rv[f_])[0])), yaw=float(np.degrees(np.arctan2(bc[0], -bc[2]))), tr=tr.get(c, (0, 0))))
    if len(res) % 40 == 0: pickle.dump(res, open(a.out + ".partial", "wb"))   # progress snapshot for live viewing
if a.track_pass:
    import collections
    bytr = collections.defaultdict(list)
    for r in res: bytr[r["tr"][0]].append(r)
    nref = 0
    for t_, rs_ in bytr.items():
        if len(rs_) < 3: continue
        ys = np.array([r["yaw"] for r in rs_]); med = np.degrees(np.angle(np.mean(np.exp(1j*np.radians(ys)))))
        for r in rs_:
            if abs((r["yaw"] - med + 180) % 360 - 180) <= 30: continue
            f_ = r["f"]; c = r["c"]; TILT[f_] = r.get("tilt", 0.0); ZC[f_] = r.get("zc", 1); KCH[f_] = r.get("kch", 1.0); R3 = cam(f_); fl = -1.0 if flip[f_] else 1.0
            def yaw_of(ps):
                bl = to_layout(Vt_(0.0)[[ib, is_]], ps, 0.0); bv = bl[0] - bl[1]; bv[2] = 0; bc = R3 @ (bv*np.array([1, fl, 1])); return np.degrees(np.arctan2(bc[0], -bc[2]))
            grid = np.radians(np.arange(-a.psi_max, a.psi_max + 1, 1)); ok_ = [ps for ps in grid if abs((yaw_of(ps) - med + 180) % 360 - 180) <= 15]
            if not ok_: continue
            boat = np.unpackbits(BMk[c])[:R*R].reshape(R, R).astype(bool)
            hm = cv2.warpAffine(np.unpackbits(HM[c])[:R*R].reshape(R, R).astype(np.uint8), cv2.invertAffineTransform(CT[c].astype(np.float64)), (R, R), flags=cv2.INTER_NEAREST).astype(bool)
            oh = hm & boat; os_ = boat & ~cv2.dilate(hm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            def sc2(ps):
                Vl = to_layout(Vt_(0.0), ps, 0.0); P2 = proj(f_, Vl); hull = fill(P2[hlo:hhi]); sail = fill(P2[jlo:jhi]) | fill(proj(f_, S_of(f_)))
                return 0.55*FM.iou(hull, oh) + 0.35*FM.iou(sail, os_) + 0.10*FM.iou(hull | sail, boat), hull, sail
            ps = max(ok_, key=lambda p_: sc2(p_)[0]); s2, hull, sail = sc2(ps)
            r.update(psi=ps, yaw=float(yaw_of(ps)), boom=float(np.degrees(abs((ps + np.pi) % (2*np.pi) - np.pi))), hull_iou=FM.iou(hull, oh), sail_iou=FM.iou(sail, os_), boat_iou=FM.iou(hull | sail, boat), refit=1); nref += 1
    print(f"track pass: {nref} views more than 30 deg off their track's median heading refitted within +-15 deg of it", flush=True)
def _diag(r):
    """rig/heading checks independent of IoU: DINO mast/luff keypoints vs the projected luff; DINO bow/stern regions vs
    the projected bow/stern vertices (px in the 224 crop; nan where not detected)."""
    f_, c = r["f"], r["c"]; TILT[f_] = r.get("tilt", 0.0); ZC[f_] = r.get("zc", 1); KCH[f_] = r.get("kch", 1.0); JC[f_] = r.get("jc", 0.0); KZ[f_] = r.get("kz", 1.0)
    Pm = proj(f_, S_of(f_)); er = []
    for q, nm in enumerate(names_):
        if q not in LUFF: continue
        if nm.startswith("G"): x = GD[gidx[c], int(nm[1:])] if c in gidx else None
        else: x = AD2[aidx2[c], {"L0": 0, "L2": 2, "L7": 7, "L10": 10}[nm]] if c in aidx2 else None
        if x is not None and not np.isnan(x[0]): er.append(np.linalg.norm(Pm[q] - x))
    P2 = proj(f_, to_layout(Vt_(0.0), r["psi"], r["pitch"])); rc = RC.get(c, {})
    be = float(np.linalg.norm(P2[BS_V[BSI[0]]] - np.array(rc[BSI[0]][:2]))) if BSI[0] in rc else float("nan")
    se = float(np.linalg.norm(P2[BS_V[BSI[1]]] - np.array(rc[BSI[1]][:2]))) if BSI[1] in rc else float("nan")
    bd = float("nan"); bl = boom_line(c) if "boom_line" in globals() else None
    if bl is not None and "BOOM_L" in globals():
        a_, b_, x0, x1, _ = bl; seg = BOOM_L[0][None]*(1 - np.linspace(0, 1, 9)[:, None]) + BOOM_L[1][None]*np.linspace(0, 1, 9)[:, None]; p = proj(f_, seg)
        keep = (p[:, 0] >= x0 - 7) & (p[:, 0] <= x1 + 7)
        if keep.sum() >= 3: bd = float(np.mean(np.abs(a_*p[keep, 0] - p[keep, 1] + b_)/np.sqrt(a_*a_ + 1)))
    return dict(mast_err=float(np.median(er)) if er else float("nan"), n_mast=len(er), bow_err=be, stern_err=se, boom_dist=bd)
for r in res: r.update(_diag(r))
def good_fit(r, mast_px=6.0, fs_px=8.0, bs_px=12.0, min_fs=3):
    bs_ok = (r["bow_err"] <= bs_px) or (r["stern_err"] <= bs_px)           # nan compares False
    return bool(r["mast_err"] <= mast_px and r["nfs"] >= min_fs and r["fs_err"] <= fs_px and bs_ok)
for r in res: r["good"] = good_fit(r)
g_ = lambda k: np.array([r[k] for r in res], float)
print(f"rig checks: mast/luff keypoint error median {np.nanmedian(g_('mast_err')):.1f} px; forestay {np.nanmedian(g_('fs_err')):.1f} px; bow region error median {np.nanmedian(g_('bow_err')):.1f} px (found {np.mean(~np.isnan(g_('bow_err'))):.2f}), stern {np.nanmedian(g_('stern_err')):.1f} px (found {np.mean(~np.isnan(g_('stern_err'))):.2f})", flush=True)
print(f"boom vs DINO boom line: median {np.nanmedian(g_('boom_dist')):.1f} px (found {np.mean(~np.isnan(g_('boom_dist'))):.2f})", flush=True)
print(f"GOOD FITS (mast <= 6 px, >= 3 forestay keypoints within 8 px, bow or stern region within 12 px): {np.mean(g_('good')):.2f} of {len(res)} views", flush=True)
pickle.dump(res, open(a.out, "wb"))
g = lambda k: np.array([r[k] for r in res]); rs = sorted(res, key=lambda r: r["tr"])
d = [abs((x["yaw"] - y["yaw"] + 180) % 360 - 180) for x, y in zip(rs[:-1], rs[1:]) if x["tr"][0] == y["tr"][0]]; yv = g("yaw"); rp = np.random.default_rng(0).permutation(len(yv))
db = [abs(x["boom"] - y["boom"]) for x, y in zip(rs[:-1], rs[1:]) if x["tr"][0] == y["tr"][0]]
print(f"chord scale per view: 10-90% {np.percentile(g('kch'), 10):.2f}-{np.percentile(g('kch'), 90):.2f}; mirror broken by bow/stern regions in {np.mean(g('bs')):.2f} of views")
print(f"jib camber: |camber| median {np.median(np.abs(g('jc'))):.2f} of chord; flat {np.mean(g('jc') == 0):.2f}, face + {np.mean(g('jc') > 0):.2f}, face - {np.mean(g('jc') < 0):.2f}")
print(f"forestay keypoint error at the chosen heading: median {np.nanmedian(g('fs_err')):.1f} px")
print(f"forestay keypoints detected per view: median {np.median(g('nfs')):.0f} (views with none: {np.mean(g('nfs') == 0):.2f})")
print(f"camber reflected (other face of the sail) in {np.mean(g('zc') < 0):.2f} of views")
print(f"view elevation: pinned median {np.median(g('elev0')):.1f} deg -> fitted median {np.median(g('elev')):.1f} deg")
print(f"{len(res)} views: hull IoU {np.median(g('hull_iou')):.3f}  sail IoU {np.median(g('sail_iou')):.3f}  whole-boat IoU {np.median(g('boat_iou')):.3f}")
print(f"heading change between consecutive frames of a track {np.median(d):.1f} deg ({len(d)} pairs) vs random {np.median(np.abs((yv - yv[rp] + 180) % 360 - 180)):.1f}; boom angle median {np.median(g('boom')):.0f} deg, frame-to-frame change {np.median(db):.1f} deg; pitch median {np.degrees(np.median(np.abs(g('pitch')))):.1f} deg")
X = np.load(f"{H}/crops224.npy", mmap_mode="r"); T = 250; tiles = []; rng = np.random.default_rng(6)
for r in sorted(res, key=lambda r: rng.random())[:10]:
    f_ = r["f"]; im = cv2.resize(np.ascontiguousarray(X[r["c"]]), (T, T)); TILT[f_] = 0.0 if "tilt" not in r else r["tilt"]; ZC[f_] = r.get("zc", 1); KCH[f_] = r.get("kch", 1.0); KZ[f_] = r.get("kz", 1.0)
    tm = float(np.clip(-((r["psi"] + np.pi) % (2*np.pi) - np.pi), -FM.MAIN_MAX, FM.MAIN_MAX)); JC[f_] = r.get("jc", 0.0); Vl = to_layout(Vt_(tm, f_), r["psi"], r["pitch"]); P2 = proj(f_, Vl)
    R3 = cam(f_); fl = np.array([1, -1 if flip[f_] else 1, 1]); depth = lambda P: float(np.mean((R3 @ (P*fl).T)[2]))   # camera looks along +z: larger = farther
    Sm = S_of(f_); parts = [("hull", fill(P2[hlo:hhi]), depth(Vl[hlo:hhi]), (0, 255, 0)), ("main", fill(proj(f_, Sm)), depth(Sm), (255, 160, 60)), ("jib", fill(P2[jlo:jhi]), depth(Vl[jlo:jhi]), (230, 80, 230))]
    nearer = np.zeros((R, R), bool)
    for nm, mk, dpt, col in sorted(parts, key=lambda t: t[2]):                    # nearest first: each part shows only where nothing nearer covers it
        vis = mk & ~nearer; nearer |= mk
        if vis.sum() < 4: continue                                                 # fully hidden from this view: draw nothing
        cn, _ = cv2.findContours(cv2.resize(vis.astype(np.uint8), (T, T), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cn, -1, col, 2)
    if "BOOM_L" in globals():
        bl = proj(f_, BOOM_L); cv2.line(im, tuple((bl[0]*T/R).astype(int)), tuple((bl[1]*T/R).astype(int)), (0, 140, 255), 2, cv2.LINE_AA)
    cv2.arrowedLine(im, tuple((P2[ib]*T/R).astype(int)), tuple((P2[is_]*T/R).astype(int)), (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.12)
    cv2.putText(im, f"hull {r['hull_iou']:.2f} sail {r['sail_iou']:.2f} boom {r['boom']:.0f}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA); tiles.append(im)
gg = np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:])]); hd = np.full((22, gg.shape[1], 3), 255, np.uint8)
cv2.putText(hd, f"mainsail-pinned {MESH} fit: blue = measured main (fixed), green hull, magenta jib -- only the VISIBLE part of each is outlined (occlusion by depth); yellow bow->stern", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
cv2.imwrite(a.out.replace(".pkl", ".png"), np.vstack([hd, gg])); print("wrote")
