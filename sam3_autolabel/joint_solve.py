"""Joint solve over frames (per verified same-boat track) AND across boats in a frame (shared drone camera).
State per boat-frame: boom angle psi (signed: sign = boom side; with the pinned mainsail this also fixes heading) x
camera elevation tilt. Unary = forestay error (if >= 3 forestay kps) + 0.5 * bow/stern region error - 20 * silhouette
score (all px). Track pairwise: 0.3 px per degree of heading change + 0.2 px per degree of elevation change + 15 px
for a boom side switch. Frame coupling: each boat's elevation is pulled toward the frame consensus (median of the
boats in that frame) at 0.3 px per degree; solved by alternating consensus <-> per-track Viterbi.
Then per frame: jib angle about the forestay on the boom side (0-30 deg, smoothed along the track) fitted to the DINO
jib region, plus an independent both-sides jib fit as a check; heel from the hull's up axis assuming the drone camera
has no roll (observable only when the hull's lateral axis is not along the line of sight); position in the video frame
(mast foot) and on the water plane (orthographic drone, elevation = frame consensus).
usage: joint_solve.py OUT.pkl"""
import sys, os, pickle, collections, numpy as np, cv2
OUTP = sys.argv[1]
sys.argv = ["x", "--cls", "0", "--layout", os.environ.get("LAYOUT", "../harvest_run/main_layout_v2_cls0_lufw.npz"), "--anchor", "tack_up1ft", "--dz", "0", "--elev-range", "5,80", "--psi-max", "85",
            "--w-forestay", "0.15", "--heading-from", "forestay", "--bs-tiebreak", "1", "--boom-check", "1", "--jib-foot-up", "0.3048", "--hull-up", "0.30", "--hull-scale", "0.95", "--jib-head-up", "0.34", "--out", "/dev/null"]
src = open("pin_main_fit.py").read(); exec(compile(src[:src.index("res = []")], "setup", "exec"))
keys = pickle.load(open(f"{H}/crops224_keys.pkl", "rb")); SEG = np.load(f"{H}/crops224_segment.npy")
# forestay keypoints keep their ORIGINAL positions along the stem -> head line (the raised tack sits on that line)
PSI1 = np.radians(np.arange(-96, 96.1, 4)); NP = len(PSI1); PSI = np.concatenate([PSI1, PSI1])   # state i: branch i // NP (0 layout pose, 1 depth-reversed pose), psi
W_FS, W_BS, W_SIL, W_ORD, W_SHAPE, W_HKP, W_WATER = 1.0, 0.5, 20.0, 10.0, 12.0, 1.0, 3.0; A_YAW, A_EL, A_SW, A_CON = 0.3, 0.2, 15.0, 1.0
RV0 = {f_: rv[f_].copy() for f_ in range(len(crops))}; FN = np.eye(3) - 2*np.outer(e_n, e_n)
SWING = {}; CURF = [None]
# heading-informed fit: direction of travel from the sequence smoother (camera ground frame, x right, y away), per crop
HPRI = pickle.load(open(os.environ["HPRIOR"], "rb")) if os.environ.get("HPRIOR") else {}; W_HP, HP_CAP = float(os.environ.get("W_HP", "0.2")), 90.0; HPE = {}
def ground_dir(v, E_deg):
    e = np.radians(E_deg); g = np.array([v[0], v[2]*np.cos(e) - v[1]*np.sin(e)]); return g/max(np.linalg.norm(g), 1e-9)
def ang_deg(a, b): return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))
# constant wind: per crop, the into-the-wind direction in the camera ground frame (x right, y away). Sails sit to leeward and
# are never eased past the wind angle (angle off centreline <= angle between heading and wind). Skipped when head to wind.
WIND = pickle.load(open(os.environ["WIND"], "rb")) if os.environ.get("WIND") else {}; W_LEE, W_EASE, WA_MIN = 50.0, 2.0, 15.0; WCOST = {}
def cross2(a, b): return float(a[0]*b[1] - a[1]*b[0])
def wind_terms(c, E_deg, fwd, vecs):
    """wind angle off the bow, and per sail vector (camera coords): windward? and degrees eased past the wind angle"""
    w = WIND[int(c)]; gf = ground_dir(fwd, E_deg); wa = ang_deg(gf, w); sw = np.sign(cross2(gf, w)); out = []
    for v_, a_ in vecs: out.append((wa > WA_MIN and np.sign(cross2(gf, ground_dir(v_, E_deg))) == sw, max(0.0, a_ - wa)))
    return wa, out
if os.environ.get("FSWING"):
    _fa = pickle.load(open(os.environ["FSWING"], "rb")); _A0 = _fa["A0"]; _byseg = _fa["seg_angle"]
    SWING = {f: np.radians(np.clip(_byseg[int(SEG[int(crops[f])])] - _A0, -10, 10)) for f in range(len(crops)) if int(SEG[int(crops[f])]) in _byseg} if "SEG" in globals() else {}
def swing_V(V_):
    d_ = SWING.get(CURF[0], 0.0)
    if not d_: return V_
    k_ = lambda k: V_[kp[k][0]]*(1 - kp[k][2]) + V_[kp[k][1]]*kp[k][2]; hd = k_("jib_head"); Rm = cv2.Rodrigues(lat_m/np.linalg.norm(lat_m)*d_)[0]
    V2 = V_.copy(); V2[jlo:jhi] = (V_[jlo:jhi] - hd) @ Rm.T + hd; return V2
_Vt_orig = Vt_
def Vt_(tm, f_=None): return swing_V(_Vt_orig(tm, f_))
def set_branch(f_, b):
    CURF[0] = f_
    """b = 0: the layout pose. b = 1: the depth-reversed pose R2 = diag(1,1,-1) R F with the camber reflected
    (F = reflection across the sail plane): it projects the mainsail to exactly the same outline, but the boom and
    the hung hull/jib point the other way in depth (the head-on bow/stern swap)."""
    if b == 0: rv[f_] = RV0[f_]; ZC[f_] = 1
    else: R = cv2.Rodrigues(RV0[f_])[0]; rv[f_] = cv2.Rodrigues(np.diag([1.0, 1.0, -1.0]) @ R @ FN)[0].ravel(); ZC[f_] = -1
def order_cost(f_, c, Vl):
    if c not in CM: return 0.0
    P2 = proj(f_, Vl); ov = cv2.resize((fill(P2[jlo:jhi]) & fill(proj(f_, S_of(f_)))).astype(np.uint8), (32, 32), interpolation=cv2.INTER_AREA) > 0
    lab = CM[c][ov]; lab = lab[(lab == 2) | (lab == 3)]
    if len(lab) < 3: return 0.0
    fj = float(np.mean(lab == 3))
    if 0.3 < fj < 0.7: return 0.0
    R3 = cam(f_); flv = np.array([1, -1 if flip[f_] else 1, 1]); front_jib = float(np.mean((R3 @ (Vl[jlo:jhi]*flv).T)[2])) < float(np.mean((R3 @ (S_of(f_)*flv).T)[2]))
    return 0.0 if (fj >= 0.7) == front_jib else W_ORD
_RCN = pickle.load(open(f"{H}/region_canon_cfj.pkl", "rb"))
HKP = {rid: int(v["vertex"]) for rid, v in _RCN.items() if v["n"] >= 150 and v["spread"] < 0.5}     # reliable DINO hull regions -> hull mesh vertex
print(f"hull keypoints from DINO hull regions: {sorted(HKP)}", flush=True)
def filled(m):
    out = np.zeros(m.shape, np.uint8); cn, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(out, cn, -1, 1, -1); return out.astype(bool)
def hull_score(m, V):
    """water vs occlusion: model hull on WATER (outside the boat's filled outline) is penalised hard; model hull on
    occluded boat (sail, crew, gaps under the boom) costs nothing; the visible hull is rewarded for being covered."""
    a_ = max(int(m.sum()), 1); wf = float((m & V["water"]).sum())/a_; ohe = V["oh_eff"]; cv_ = float((m & ohe).sum())/max(int(ohe.sum()), 1)
    return cv_ - W_WATER*wf, wf, cv_
def view_setup(f_):
    c = int(crops[f_]); boat = np.unpackbits(BMk[c])[:R*R].reshape(R, R).astype(bool)
    hm = cv2.warpAffine(np.unpackbits(HM[c])[:R*R].reshape(R, R).astype(np.uint8), cv2.invertAffineTransform(CT[c].astype(np.float64)), (R, R), flags=cv2.INTER_NEAREST).astype(bool)
    oh = hm & boat; os_ = boat & ~cv2.dilate(hm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if oh.sum() < 40: return None
    TILT[f_] = 0.0; ZC[f_] = 1; KCH[f_] = 1.0; KZ[f_] = 1.0
    fsk = [(GD[gidx[c], k], t_) for k, t_ in FS if c in gidx and not np.isnan(GD[gidx[c], k, 0])]
    if fsk:
        m0, m1 = proj(f_, np.array([[0, 0, 0.0], [0, 0, goose[2]]])); mu_ = (m1 - m0)/max(np.linalg.norm(m1 - m0), 1e-6); mn_ = np.array([-mu_[1], mu_[0]])
        fsk = [(x, t_) for x, t_ in fsk if abs(np.dot(x - m0, mn_)) > 4.0]
    lo_e, hi_e = 5.0, 80.0; R0 = cv2.Rodrigues(rv[f_])[0]; tilts = []
    for de in np.radians(np.arange(-60, 60.5, 6)):
        c_, s_ = np.cos(de), np.sin(de); e_ = elev_of(np.array([[1, 0, 0], [0, c_, -s_], [0, s_, c_]]) @ R0)
        if lo_e <= e_ <= hi_e: tilts.append(de)
    # hull/jib junction: hull and jib features overlap there (bow-end hull regions match jib tokens 8-13% of the time)
    jibt = (CM[c] == 3) if c in CM else np.zeros((32, 32), bool)
    near1 = cv2.dilate(jibt.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    band = cv2.resize((cv2.dilate(jibt.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0).astype(np.uint8), (R, R), interpolation=cv2.INTER_NEAREST).astype(bool)
    rc = RC.get(c, {}); kw = {rid: (0.3 if near1[min(int(rc[rid][1]/7), 31), min(int(rc[rid][0]/7), 31)] else 1.0) for rid in HKP if rid in rc}
    return dict(c=c, boat=boat, oh=oh, oh_eff=oh & ~band, os_=os_, fsk=fsk, rc=rc, tilts=tilts or [0.0], hel=elong(oh), water=~filled(boat), kw=kw)
LEECH_PEN = 1.0
FOOT_UP = a.jib_foot_up; _Vm = mesh_V(0.0); _kk = lambda k: _Vm[kp[k][0]]*(1 - kp[k][2]) + _Vm[kp[k][1]]*kp[k][2]; LUFF_M = float(np.linalg.norm(_kk("jib_head") - _kk("jib_tack")))
def pt_(P2, k): q = kp[k]; return P2[q[0]]*(1 - q[2]) + P2[q[1]]*q[2]
def stem_pt(P2):
    """the forestay's lower end = the stem fitting on the bow: the raised jib tack moved FOOT_UP metres up the stay, so
    in the (orthographic, linear) image the stem lies FOOT_UP / luff-length below the tack along tack -> head."""
    ta, hd_ = pt_(P2, "jib_tack"), pt_(P2, "jib_head"); return ta - (FOOT_UP/LUFF_M)*(hd_ - ta)
def fs_assoc(P2, fsk):
    """the DINO forestay keypoints may sit on the jib LUFF (tack -> head) or, in bow-on views where the luff is in line
    with the mast, on the visible outer edge = the LEECH (clew -> head). Score both, keep the better (luff wins ties)."""
    hd_ = pt_(P2, "jib_head"); ta = stem_pt(P2); cl = pt_(P2, "jib_clew")
    el = float(np.mean([min(np.linalg.norm(ta + t_*(hd_ - ta) - x), 30) for x, t_ in fsk]))
    ec = float(np.mean([min(np.linalg.norm(cl + t_*(hd_ - cl) - x), 30) for x, t_ in fsk])) + LEECH_PEN
    return (el, "luff") if el <= ec else (ec, "leech")
HSHIFT = np.arange(-6, 7, 2); SH = {}
_V0j = mesh_V(0.0); _kq = lambda k: _V0j[kp[k][0]]*(1 - kp[k][2]) + _V0j[kp[k][1]]*kp[k][2]
_bcj = np.linalg.lstsq(np.stack([_kq("jib_head") - _kq("jib_tack"), _kq("jib_clew") - _kq("jib_tack")], 1), (_V0j[jlo:jhi] - _kq("jib_tack")).T, rcond=None)[0]
JFOOT_W = np.clip(1 - _bcj[0], 0, 1)                                                     # jib vertex weight: 1 at the foot, 0 at the head
def slide(P2, sh, md):
    """hull slide that keeps the rig together: the hull moves by sh along the image mast, the jib's foot moves with it
    (tack stays on the bow) and its head stays on the mast; the mainsail does not move."""
    P = P2.copy(); P[hlo:hhi] += sh*md[None]; P[jlo:jhi] += (JFOOT_W*sh)[:, None]*md[None]; return P
def elong(m):
    ys, xs = np.nonzero(m)
    if len(xs) < 10: return float("nan")
    ev = np.sort(np.linalg.eigvalsh(np.cov(np.stack([xs, ys])))); return float(np.sqrt(ev[1]/max(ev[0], 1e-6)))
def heading_of(f_, psi):
    bl = to_layout(Vt_(0.0)[[ib, is_]], psi, 0.0); bv = bl[0] - bl[1]; bv[2] = 0; fl = -1.0 if flip[f_] else 1.0; bc = cam(f_) @ (bv*np.array([1, fl, 1]))
    return float(np.degrees(np.arctan2(bc[0], -bc[2]))), bc
def unary(f_, V):
    U = np.zeros((len(PSI), len(V["tilts"]))); Y = np.zeros_like(U); E = np.zeros_like(U)
    for j, de in enumerate(V["tilts"]):
        for i, ps in enumerate(PSI):
            set_branch(f_, i // NP); TILT[f_] = de; E[i, j] = elev_of(cam(f_))
            if not (5.0 <= E[i, j] <= 80.0): U[i, j] = 1e6; Y[i, j] = 0.0; continue
            Vl = to_layout(Vt_(0.0), ps, 0.0); P2 = proj(f_, Vl); Pmain = fill(proj(f_, S_of(f_)))
            m0, m1 = proj(f_, np.array([[0, 0, 0.0], [0, 0, -1.0]])); md = (m1 - m0)/max(np.linalg.norm(m1 - m0), 1e-6)
            best_h = (-1.0, 0.0, None)
            best_h = (-9.0, 0.0, None)
            for sh in HSHIFT:                                                          # slide the hull (and the jib foot with it) along the image mast
                hp = fill(P2[hlo:hhi] + sh*md[None]); v_ = hull_score(hp, V)[0] - 0.004*abs(sh)
                if v_ > best_h[0]: best_h = (v_, sh, hp)
            hull = best_h[2]; SH[(f_, i, j)] = (best_h[1], float(np.linalg.norm(m1 - m0))); P2h = slide(P2, best_h[1], md); P2 = P2h
            sail = fill(P2[jlo:jhi]) | Pmain
            sc = 0.55*hull_score(hull, V)[0] + 0.35*FM.iou(sail, V["os_"]) + 0.10*FM.iou(hull | sail, V["boat"])
            ek = [(min(np.linalg.norm(P2h[vx] - np.array(V["rc"][rid][:2])), 40), V["kw"][rid]) for rid, vx in HKP.items() if rid in V["rc"]]
            if ek: u_hkp = W_HKP*float(sum(e*w for e, w in ek)/sum(w for _, w in ek))
            else: u_hkp = 0.0
            u = -W_SIL*sc
            he = elong(hull)                                                         # hull SHAPE: elongation only, position-free (bow-on hulls look compact)
            if np.isfinite(he) and np.isfinite(V["hel"]): u += W_SHAPE*abs(np.log(he/V["hel"]))
            if len(V["fsk"]) >= 3:
                u += W_FS*fs_assoc(P2, V["fsk"])[0]
            u += u_hkp                                                                 # all reliable hull keypoints (bow and stern included)
            yv, bcv = heading_of(f_, ps); U[i, j] = u + order_cost(f_, V["c"], Vl); Y[i, j] = yv
            if int(V["c"]) in WIND:
                G_ = geom(f_, V, i, j); wa_, ((ww_, ex_),) = wind_terms(V["c"], E[i, j], G_["fwd_c"], [(G_["boom_c"], G_["boom_ang"])])
                WCOST[(f_, i, j)] = (wa_, bool(ww_), ex_); U[i, j] += W_LEE*ww_ + W_EASE*ex_
            if int(V["c"]) in HPRI:                                                    # heading ~ smoothed direction of travel
                HPE[(f_, i, j)] = ang_deg(ground_dir(bcv, E[i, j]), HPRI[int(V["c"])]); U[i, j] += W_HP*min(HPE[(f_, i, j)], HP_CAP)
    set_branch(f_, 0); return U, Y, E
views = {}
FRAME = {tuple(int(v) for v in fr.split(",")) for fr in os.environ["FRAME"].split(";")} if os.environ.get("FRAME") else None
for f_ in range(int(os.environ.get("LIMIT", len(crops)))):
    if FRAME is not None and tuple(keys[int(crops[f_])][:2]) not in FRAME: continue
    V = view_setup(f_)
    if V is None: continue
    V["U"], V["Y"], V["E"] = unary(f_, V); views[f_] = V
    if len(views) % 100 == 0: print(f"  unaries: {len(views)} views", flush=True)
print(f"{len(views)} views with unaries", flush=True)
# tracks (verified segments, frame order) and frames (window, frame)
trk = collections.defaultdict(list); frm = collections.defaultdict(list)
for f_, V in views.items():
    k = keys[V["c"]]; trk[int(SEG[V["c"]])].append((k[1], f_)); frm[(k[0], k[1])].append(f_)
trk = {s: [f for _, f in sorted(v)] for s, v in trk.items()}
def wrap(d): return (d + 180) % 360 - 180
sol = {f_: np.unravel_index(V["U"].argmin(), V["U"].shape) for f_, V in views.items()}      # per-frame start
CON = {}
for it in range(3):
    for fk, fl_ in frm.items():                                                     # frame consensus elevation (needs >= 2 boats)
        if len(fl_) >= 2: CON[fk] = float(np.median([views[f]["E"][sol[f]] for f in fl_]))
    sw = 0; ch = 0
    for s, tl in trk.items():
        cost = []; back = []
        for q, f_ in enumerate(tl):
            V = views[f_]; k = keys[V["c"]]; Uq = V["U"].copy()
            if (k[0], k[1]) in CON: Uq = Uq + A_CON*np.abs(V["E"] - CON[(k[0], k[1])])
            if q == 0: cost.append(Uq); back.append(None); continue
            P = views[tl[q - 1]]; cp = cost[-1]
            # transition (prev state a=(i,j)) -> (cur state b=(i2,j2))
            dy = np.abs(wrap(V["Y"][None, None, :, :] - P["Y"][:, :, None, None])); de = np.abs(V["E"][None, None, :, :] - P["E"][:, :, None, None])
            swc = (np.sign(PSI)[:, None, None, None] != np.sign(PSI)[None, None, :, None])*A_SW
            T = cp[:, :, None, None] + A_YAW*dy + A_EL*de + swc
            Tf = T.reshape(-1, *Uq.shape); bi = Tf.argmin(0); cost.append(Tf.min(0) + Uq); back.append(bi)
        st = np.unravel_index(cost[-1].argmin(), cost[-1].shape); path = [st]
        for q in range(len(tl) - 1, 0, -1): st = np.unravel_index(back[q][st], cost[q - 1].shape); path.append(st)
        path = path[::-1]
        for f_, st in zip(tl, path):
            if sol[f_] != st: ch += 1
            sol[f_] = st
        sw += sum(np.sign(PSI[a[0]]) != np.sign(PSI[b[0]]) for a, b in zip(path[:-1], path[1:]))
    print(f"iteration {it}: {len(CON)} frames with an elevation consensus; {ch} boat-frames changed; boom side switches in tracks {sw}", flush=True)
# jib angle about the forestay on the boom side, and an independent both-sides check
def jib_rot(V, phi):
    ta = V[jt[0]]*(1 - jt[2]) + V[jt[1]]*jt[2]; jh = kp["jib_head"]; hd_ = V[jh[0]]*(1 - jh[2]) + V[jh[1]]*jh[2]
    ax = (hd_ - ta)/np.linalg.norm(hd_ - ta); Rm = cv2.Rodrigues(ax*phi)[0]; V2 = V.copy(); V2[jlo:jhi] = (V[jlo:jhi] - ta) @ Rm.T + ta
    # swinging about the RAKED stay lifts the clew (the triangle looks upside down at large angles); an eased or poled-out
    # jib keeps its clew near deck height: put the clew back at its height, the cloth following by its clew weight
    cl0 = V[kp["jib_clew"][0]]*(1 - kp["jib_clew"][2]) + V[kp["jib_clew"][1]]*kp["jib_clew"][2]; cl1 = V2[kp["jib_clew"][0]]*(1 - kp["jib_clew"][2]) + V2[kp["jib_clew"][1]]*kp["jib_clew"][2]
    upv_ = up/np.linalg.norm(up); dzc = float(np.dot(cl1 - cl0, upv_))
    if dzc:
        bcw = np.linalg.lstsq(np.stack([hd_ - ta, cl0 - ta], 1), (V[jlo:jhi] - ta).T, rcond=None)[0][1]
        V2[jlo:jhi] -= (np.clip(bcw, 0, 1)*dzc)[:, None]*upv_[None]
    return V2
PHI = np.radians(np.arange(-100, 101, 5)); BOOM_LIM, W_JANG, W_JIOU = 70.0, 0.3, 20.0
kpt = lambda V_, k: V_[kp[k][0]]*(1 - kp[k][2]) + V_[kp[k][1]]*kp[k][2]
def geom(f_, V, i, j):
    """solved geometry of state (i, j) in TRUE camera coordinates (mirror flip applied)."""
    psi = PSI[i]; set_branch(f_, i // NP); TILT[f_] = V["tilts"][j]; R3 = cam(f_); fl = -1.0 if flip[f_] else 1.0; flv = np.array([1, fl, 1]); C = lambda v: R3 @ (v*flv)
    p0 = to_layout(goose_m[None], psi, 0.0)[0]; u_c = C(to_layout((goose_m + up)[None], psi, 0.0)[0] - p0); u_c /= np.linalg.norm(u_c)
    l_c = C(to_layout((goose_m + lat_m)[None], psi, 0.0)[0] - p0); l_c /= np.linalg.norm(l_c)
    Vh = to_layout(Vt_(0.0), psi, 0.0); fwd_c = C(Vh[ib] - Vh[is_]); fwd_c /= np.linalg.norm(fwd_c); boom_c = C(BOOM_L[1] - BOOM_L[0]); boom_c /= np.linalg.norm(boom_c)
    hz = lambda v: v - np.dot(v, u_c)*u_c
    ang = lambda v: float(np.degrees(np.arccos(np.clip(np.dot(hz(-fwd_c), hz(v))/max(np.linalg.norm(hz(fwd_c))*np.linalg.norm(hz(v)), 1e-9), -1, 1))))   # angle from the centreline, aft = 0
    side = lambda v: int(np.sign(np.dot(np.cross(hz(fwd_c), hz(v)), u_c))) or 1          # +1 port (counter-clockwise from forward, seen from above), -1 starboard
    return dict(psi=psi, R3=R3, fl=fl, C=C, u_c=u_c, l_c=l_c, fwd_c=fwd_c, boom_c=boom_c, boom_ang=ang(boom_c), boom_side=side(boom_c), ang=ang, side=side)
def jib_table(f_, V, G):
    """per signed rotation phi: IoU with the DINO jib region, 3D jib angle and side (jib foot tack -> clew)."""
    bm = cv2.resize(V["boat"].astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA) >= 0.5
    obs = cv2.resize(((CM[V["c"]] == 3) & bm).astype(np.uint8), (R, R), interpolation=cv2.INTER_NEAREST).astype(bool) if V["c"] in CM else None
    if obs is not None and obs.sum() < 30: obs = None
    io, an, sd, vec = [], [], [], []
    for ph in PHI:
        Vj = to_layout(jib_rot(swing_V(mesh_V(0.0)), ph), G["psi"], 0.0); jv = G["C"](kpt(Vj, "jib_clew") - kpt(Vj, "jib_tack")); jv /= np.linalg.norm(jv)
        io.append(FM.iou(fill(proj(f_, Vj)[jlo:jhi]), obs) if obs is not None else 0.0); an.append(G["ang"](jv)); sd.append(G["side"](jv)); vec.append(jv)
    return np.array(io), np.array(an), np.array(sd), vec, obs is not None
res = []
for s, tl in trk.items():
    GS, JT = [], []
    for f_ in tl:
        V = views[f_]; i, j = sol[f_]; G = geom(f_, V, i, j); GS.append(G); JT.append(jib_table(f_, V, G)); set_branch(f_, 0)
    # jib along the track: below a BOOM_LIM boom the jib must be on the boom's side and close to the boom's angle
    cost = None; back = []; free = []
    for q, (io, an, sd, vec, has) in enumerate(JT):
        G = GS[q]; u = -W_JIOU*io
        if G["boom_ang"] <= BOOM_LIM:                                                     # main within 70: jib on the boom's side, close to its angle
            bad = (sd != G["boom_side"]) & (an > 3.0); u = u + np.where(bad, 1e6, 0.0) + W_JANG*np.abs(an - G["boom_ang"])
        else:                                                                             # main past 70: jib past 70 too, either side (goose-winged allowed)
            u = u + np.where(an <= BOOM_LIM, 1e6, 0.0)
        if int(views[tl[q]]["c"]) in WIND:                                                # jib to leeward and never eased past the wind angle (hard)
            Eq = float(views[tl[q]]["E"][sol[tl[q]]]); _, jw = wind_terms(views[tl[q]]["c"], Eq, G["fwd_c"], list(zip(vec, an)))
            u = u + np.array([1e6*w_ + 1e6*(x_ > 0) for w_, x_ in jw])
            if np.all(u >= 1e6): u = u - 1e6*np.floor(u/1e6)                                # nothing feasible (bad heading): fall back to the image
        free.append(int(np.argmax(io)) if has else -1)
        if cost is None: cost = u; back.append(None); continue
        T = cost[:, None] + 0.1*np.abs(np.degrees(PHI)[:, None] - np.degrees(PHI)[None, :]); back.append(T.argmin(0)); cost = T.min(0) + u
    st = int(cost.argmin()); path = [st]
    for q in range(len(tl) - 1, 0, -1): st = int(back[q][st]); path.append(st)
    path = path[::-1]
    for q, f_ in enumerate(tl):
        V = views[f_]; i, j = sol[f_]; psi = PSI[i]; set_branch(f_, i // NP); TILT[f_] = V["tilts"][j]; R3 = cam(f_); fl = -1.0 if flip[f_] else 1.0
        shp, lpx = SH.get((f_, i, j), (0.0, 1.0)); dz_ = -shp/max(lpx, 1e-6)                 # px down the mast -> luff lengths (z is negative down the mast)
        yaw, bc = heading_of(f_, psi)
        # hull up and lateral axes in camera coordinates -> heel (camera assumed roll-free)
        p0 = to_layout(goose_m[None], psi, 0.0)[0]; pu = to_layout((goose_m + up)[None], psi, 0.0)[0]; pl = to_layout((goose_m + lat_m)[None], psi, 0.0)[0]
        u_c = R3 @ ((pu - p0)*np.array([1, fl, 1])); u_c /= np.linalg.norm(u_c); l_c = R3 @ ((pl - p0)*np.array([1, fl, 1])); l_c /= np.linalg.norm(l_c)
        heel = float(np.degrees(np.arcsin(np.clip(u_c[0]/l_c[0], -1, 1)))) if abs(l_c[0]) > 0.5 else float("nan")
        G = GS[q]; io, an, sd, vec, has = JT[q]; k_ = path[q]; fwd_c, boom_c, jib_c = G["fwd_c"], G["boom_c"], vec[k_]
        boom_true, jib_true = G["boom_ang"], float(an[k_]); bfree = free[q]
        mf = proj(f_, np.array([goose]))[0]                                              # mast foot (gooseneck) in crop px
        luff_px = float(np.linalg.norm(proj(f_, np.array([[0, 0, 0.0]]))[0] - mf))
        # rig checks at the joint solution (same thresholds as pin_main_fit good_fit)
        m0_, m1_ = proj(f_, np.array([[0, 0, 0.0], [0, 0, -1.0]])); md_ = (m1_ - m0_)/max(np.linalg.norm(m1_ - m0_), 1e-6)
        P2 = slide(proj(f_, to_layout(Vt_(0.0), psi, 0.0)), shp, md_); Pm = proj(f_, S_of(f_))
        me = [np.linalg.norm(Pm[q_] - x_) for q_, x_ in luff_obs(V["c"])]; mast_err = float(np.median(me)) if me else float("nan")
        if V["fsk"]:
            ta = P2[jt[0]]*(1 - jt[2]) + P2[jt[1]]*jt[2]; jh = kp["jib_head"]; hd_ = P2[jh[0]]*(1 - jh[2]) + P2[jh[1]]*jh[2]
            fs_e, fs_edge = fs_assoc(P2, V["fsk"])
        else: fs_e = float("nan"); fs_edge = "none"
        be = float(np.linalg.norm(P2[BS_V[BSI[0]]] - np.array(V["rc"][BSI[0]][:2]))) if BSI[0] in V["rc"] else float("nan")
        se = float(np.linalg.norm(P2[BS_V[BSI[1]]] - np.array(V["rc"][BSI[1]][:2]))) if BSI[1] in V["rc"] else float("nan")
        good = bool(mast_err <= 6 and len(V["fsk"]) >= 3 and fs_e <= 8 and ((be <= 12) or (se <= 12)))
        P2s = P2
        hs_, wfrac, cover = hull_score(fill(P2s[hlo:hhi]), V); hk = [np.linalg.norm(P2s[vx] - np.array(V["rc"][rid][:2])) for rid, vx in HKP.items() if rid in V["rc"]]
        res.append(dict(c=V["c"], f=f_, seg=s, key=keys[V["c"]], psi=float(psi), boom=float(abs(np.degrees(psi))), boom_side=int(np.sign(psi)) or 1, yaw=yaw, bc=bc.tolist(), tilt=float(V["tilts"][j]),
                        elev=float(V["E"][i, j]), branch=int(i // NP), dz=float(dz_), hull_shift_px=float(shp), rv=rv[f_].tolist(), zc=int(ZC[f_]), elev_frame=CON.get((keys[V["c"]][0], keys[V["c"]][1]), float("nan")), jib=float(np.degrees(PHI[k_])), jib_side=int(sd[k_]), jib_free_side=(int(sd[bfree]) if bfree >= 0 else 0), jib_free_angle=(float(an[bfree]) if bfree >= 0 else float("nan")), heel=heel, mast_foot_crop=mf.tolist(), fwd_cam=fwd_c.tolist(), boom_cam=boom_c.tolist(), jib_cam=jib_c.tolist(), up_cam=u_c.tolist(), boom_angle_3d=boom_true, jib_angle_3d=jib_true, boom_side_3d=G['boom_side'], jib_side_3d=int(sd[k_]), luff_px=luff_px, mast_err=mast_err, fs_err=fs_e, nfs=len(V["fsk"]), bow_err=be, stern_err=se, good=good, fs_edge=fs_edge, hull_on_water=wfrac, hull_cover=cover, hull_kp_err=(float(np.median(hk)) if hk else float('nan')), n_hull_kp=len(hk), pitch=0.0, unary=float(V["U"][i, j]), hp_err=HPE.get((f_, i, j), float('nan')), wind_angle=WCOST.get((f_, i, j), (float('nan'),))[0], boom_windward=WCOST.get((f_, i, j), (0, False))[1], boom_past_wind=WCOST.get((f_, i, j), (0, 0, 0.0))[2], hp_err_fwd=(ang_deg(ground_dir(fwd_c, float(V['E'][i, j])), HPRI[int(V['c'])]) if int(V['c']) in HPRI else float('nan'))))
        set_branch(f_, 0)
pickle.dump(res, open(OUTP, "wb")); print(f"wrote {OUTP}: {len(res)} boat-frames in {len(trk)} tracks", flush=True)
