"""Whole-race solve for single-shot steep drone footage (no horizon, few or no buoys).
Camera per solve frame: yaw th, pitch phi (below horizontal), height H, ground position c; one focal f for the video.
Boats: p_k(t) = p0_k + sum v*s_k*dir(psi_k) dt -- heading IS the direction of travel, ONE fleet speed v with small per-boat
factors s_k (constant over the race), Huber turns. Observations, all in the image through the pinhole projection:
  mast foot at the waterline (6 px), masthead L_MAST m above it (10 px: mast lean + length pin pitch and height),
  DINO's image-space heading vs the projected heading (~15 deg, robust: DINO flips are rare but exist).
Staged init: (A) per-frame pitch/height from masts with free camera-frame boat positions, (B) yaw from the median rotation
of all boats' camera-frame headings, (C) drone motion from the constant-speed fleet, then (D) everything jointly.
usage: brown_solve.py HARVEST_DIR OUT_PREFIX     (chunk_* dirs: 40 frames at 15-video-frame steps, step 540)"""
import sys, os, glob, pickle, numpy as np, torch
from scipy.optimize import linear_sum_assignment
torch.set_default_dtype(torch.float64); HB, OUT = sys.argv[1], sys.argv[2]
L_MAST = float(os.environ.get("L_MAST", "3.9")); F0C = float(os.environ.get("FOCAL", "1100")); FSIG = float(os.environ.get("FOCAL_SIG", "0.03")); DT = 0.5; STEP = 15; CX, CY = 960.0, 540.0
W_PS, D_TURN = float(os.environ.get("W_PS", "3")), float(os.environ.get("D_TURN", "0.15")); W_HD = float(os.environ.get("W_HD", "1"))
chunks = sorted(d for d in glob.glob(f"{HB}/chunk_*") if os.path.exists(f"{d}/OBS"))
# ---- detections, global frames, identities across chunk overlaps (same image: match by foot pixel distance) ----
dets = []; gid = {}; nxt = 0; prev = None
for ci, D in enumerate(chunks):
    F0 = int(D.split("_")[-1]); g0 = F0//STEP; K = pickle.load(open(f"{D}/dino_kps.pkl", "rb"))
    byk = {}
    for c, kk in K.items(): byk.setdefault(kk["track"], {})[g0 + kk["t"]] = kk
    if prev is not None:
        pk, pg = prev; ka, kb = list(pk), list(byk); C = np.full((len(ka), len(kb)), 1e6)
        for i, a in enumerate(ka):
            for j, b in enumerate(kb):
                sh = [g for g in pk[a] if g in byk[b]]
                if sh: C[i, j] = np.mean([np.linalg.norm(np.asarray(pk[a][g]["foot"]) - np.asarray(byk[b][g]["foot"])) for g in sh])
        r, cc = linear_sum_assignment(C)
        for i, j in zip(r, cc):
            if C[i, j] < 25: gid[(ci, kb[j])] = gid[(ci - 1, ka[i])]
    for tr in byk:
        if (ci, tr) not in gid: gid[(ci, tr)] = nxt; nxt += 1
    for tr, d in byk.items():
        for g, kk in d.items():
            if prev is not None and g <= pg: continue                                  # overlap frames: keep the earlier chunk's detection
            dets.append((g, gid[(ci, tr)], kk, ci, F0))
    prev = (byk, g0 + 39)
# fragment merge in the image: an id that ends and one that starts <= 6 frames later near the extrapolated foot (Hungarian)
def merge_fragments(dets):
    while True:
        tr = {}
        for d in dets: tr.setdefault(d[1], []).append((d[0], np.asarray(d[2]["foot"], float)))
        for v in tr.values(): v.sort(key=lambda x: x[0])
        ids_ = [i for i in tr if len(tr[i]) >= 2]; C = np.full((len(ids_), len(ids_)), 1e9)
        for i, a in enumerate(ids_):
            ea = tr[a][-1]; pa = tr[a][-min(4, len(tr[a]))]; va = (ea[1] - pa[1])/max(ea[0] - pa[0], 1)
            sa = {g for g, _ in tr[a]}
            for j, b in enumerate(ids_):
                sb = tr[b][0]
                if a == b or not (0 < sb[0] - ea[0] <= 6) or len(sa & {g for g, _ in tr[b]}): continue
                e = np.linalg.norm(ea[1] + va*(sb[0] - ea[0]) - sb[1])
                if e < 60 + 15*(sb[0] - ea[0]): C[i, j] = e
        r, c = linear_sum_assignment(C); pairs = [(ids_[i], ids_[j]) for i, j in zip(r, c) if C[i, j] < 1e8]
        if not pairs: return dets
        ren = {}
        for a, b in pairs:
            while a in ren: a = ren[a]
            ren[b] = a
        dets = [(d[0], ren.get(d[1], d[1]), d[2], d[3], d[4]) for d in dets]
        print(f"merged {len(pairs)} track fragments")
dets = merge_fragments(dets)
G = np.array([d[0] for d in dets]); ids = sorted({d[1] for d in dets}); bi = {b: i for i, b in enumerate(ids)}
keep_ids = [b for b in ids if sum(1 for d in dets if d[1] == b) >= 6]; bi = {b: i for i, b in enumerate(keep_ids)}
dets = [d for d in dets if d[1] in bi]
T = int(G.max()) + 1; B = len(keep_ids)
k_ = torch.tensor([bi[d[1]] for d in dets]); t_ = torch.tensor([d[0] for d in dets])
FOOT = torch.tensor(np.array([d[2]["foot"] for d in dets], float)); TOP = torch.tensor(np.array([d[2]["top"] for d in dets], float))
HD = np.array([d[2]["img_dir"] for d in dets], float); HD /= np.linalg.norm(HD, axis=1, keepdims=True) + 1e-9; HD = torch.tensor(HD)
print(f"{len(chunks)} chunks, {T} frames ({T*DT/60:.1f} min), {len(dets)} detections, {B} boats (of {len(ids)} ids)")
LMK = [t for t in pickle.load(open(os.environ["LANDMARKS"], "rb"))] if os.environ.get("LANDMARKS") else []
LOBS = [(j, g, u, v) for j, tr in enumerate(LMK) for (g, u, v) in tr["obs"] if g < T]
W_LM = float(os.environ.get("W_LM", "1")); LMAP = list(range(len(LMK))); LMW = np.ones(len(LMK))      # track -> landmark id; per-track weight (0 = dropped)
if LMK: print(f"landmarks: {len(LMK)} tracks, {len(LOBS)} sightings ({sum(t['col'] == 'red' for t in LMK)} red)")
seen = np.zeros((B, T), bool)
for d in dets: seen[bi[d[1]], d[0]] = True
first = torch.tensor([int(np.nonzero(seen[k])[0][0]) for k in range(B)])
def axes(th, ph):
    r = torch.stack([torch.cos(th), torch.sin(th), torch.zeros_like(th)], -1); h = torch.stack([-torch.sin(th), torch.cos(th), torch.zeros_like(th)], -1)
    z = torch.cos(ph)[..., None]*h + torch.sin(ph)[..., None]*torch.tensor([0., 0., -1.]); up = torch.sin(ph)[..., None]*h + torch.cos(ph)[..., None]*torch.tensor([0., 0., 1.])
    return r, -up, z
def project(P, c, H, th, ph, f):
    d = torch.cat([P[..., :2] - c, P[..., 2:3] - H[..., None]], -1); r, y, z = axes(th, ph)
    zc = (d*z).sum(-1).clamp(min=1e-3); return torch.stack([CX + f*(d*r).sum(-1)/zc, CY + f*(d*y).sum(-1)/zc], -1)
def soft(x): return torch.sign(x)*torch.sqrt(2*(torch.sqrt(1 + x**2) - 1) + 1e-12)
def huber(x, d):
    a = x.abs(); return torch.where(a <= d, x, torch.sign(x)*torch.sqrt((2*d*a - d*d).clamp(min=1e-12)))
# ---- stage A: pitch / height per frame (camera-frame positions free per detection; yaw = 0, c = 0) ----
LF = torch.tensor([np.log(F0C)])                                                       # focal fixed (known lens)
# pitch init per frame from the masts' vanishing point (vertical lines meet below the image at cy + f/tan(pitch))
_vp = {}
for d in dets: _vp.setdefault(d[0], []).append(d[2])
_pit = np.full(T, np.nan)
for t, ks in _vp.items():
    A, bb = [], []
    for kk in ks:
        f_, tp = np.asarray(kk["foot"], float), np.asarray(kk["top"], float); dd = tp - f_; Ln = np.linalg.norm(dd)
        if Ln >= 20: n = np.array([-dd[1], dd[0]])/Ln; A.append(n); bb.append(n @ f_)
    if len(A) >= 3:
        vp = np.linalg.lstsq(np.array(A), np.array(bb), rcond=None)[0]; _pit[t] = np.degrees(np.arctan2(F0C, max(vp[1] - CY, 1.0)))
ok = np.isfinite(_pit); _pit = np.interp(np.arange(T), np.nonzero(ok)[0], _pit[ok]) if ok.any() else np.full(T, 28.0)
_pit = np.clip(np.array([np.median(_pit[max(0, t - 10):t + 11]) for t in range(T)]), 12, 65)
print(f"pitch from mast vanishing points: median {np.median(_pit):.0f} deg, 10-90% {np.percentile(_pit, 10):.0f}-{np.percentile(_pit, 90):.0f}")
PHr = torch.tensor(np.log((_pit - 8)/(70 - _pit)), requires_grad=True)                   # pitch = 8 + 62*sigmoid                           # phi = 10 + 80*sigmoid
mpx = np.median([np.linalg.norm(np.asarray(d[2]["top"]) - np.asarray(d[2]["foot"])) for d in dets])
_h0 = np.clip(F0C*L_MAST*np.cos(np.radians(_pit))*np.sin(np.radians(_pit))/mpx*np.sin(np.radians(_pit))**0 , 5, 150)     # mast px ~ f L cos(p) sin(p)/H near the image centre
LH = torch.tensor(np.log((_h0 - 3)/(200 - _h0)), requires_grad=True)                     # height = 3 + 197*sigmoid
def phi(): return np.radians(8) + np.radians(62)*torch.sigmoid(PHr)
with torch.no_grad():                                                                 # back-project feet at the init camera for the per-detection ground init
    ph0, H0, f0 = phi()[t_], (3 + 197*torch.sigmoid(LH))[t_], torch.exp(LF)
    u, v = FOOT[:, 0] - CX, FOOT[:, 1] - CY; r, y, z = axes(torch.zeros_like(ph0), ph0); ray = u[:, None]*r + v[:, None]*y + f0*z
    tt = H0/(-ray[:, 2]).clamp(min=1e-3); Q0 = (tt[:, None]*ray[:, :2])
Q = Q0.clone().requires_grad_(True)
def stageA():
    ph, H, f = phi(), 3 + 197*torch.sigmoid(LH), torch.exp(LF); z0 = torch.zeros(len(dets))
    Pf = torch.cat([Q, z0[:, None]], 1); Pt = torch.cat([Q, torch.full((len(dets), 1), L_MAST)], 1); c0 = torch.zeros(len(dets), 2)
    rf = soft((project(Pf, c0, H[t_], z0, ph[t_], f) - FOOT)/6.0); rt = soft((project(Pt, c0, H[t_], z0, ph[t_], f) - TOP)/10.0)
    rs = torch.cat([20*(PHr[2:] - 2*PHr[1:-1] + PHr[:-2]), 20*(LH[2:] - 2*LH[1:-1] + LH[:-2]), 3*(PHr[1:] - PHr[:-1]), 3*(LH[1:] - LH[:-1]), (LF - np.log(F0C))/FSIG])
    return (rf**2).sum() + (rt**2).sum() + (rs**2).sum()
opt = torch.optim.LBFGS([Q, PHr, LH], lr=1, max_iter=400, line_search_fn="strong_wolfe")
def clA(): opt.zero_grad(); L = stageA(); L.backward(); return L
for _ in range(4): opt.step(clA)
with torch.no_grad():
    ph, H, f = phi(), 3 + 197*torch.sigmoid(LH), torch.exp(LF)
    print(f"stage A: focal {float(f):.0f} px, pitch {np.degrees(ph.min()):.0f}-{np.degrees(ph.max()):.0f} deg (median {np.degrees(ph.median()):.0f}), height {float(H.min()):.0f}-{float(H.max()):.0f} m (median {float(H.median()):.0f})")
    # camera-frame boat headings (ground, camera yaw 0): project-direction inversion via a small step along the image heading
    u, v = FOOT[:, 0] - CX + 8*HD[:, 0], FOOT[:, 1] - CY + 8*HD[:, 1]; r, y, z = axes(torch.zeros_like(ph[t_]), ph[t_]); ray = u[:, None]*r + v[:, None]*y + f*z
    tt = H[t_]/(-ray[:, 2]).clamp(min=1e-3); Q2 = tt[:, None]*ray[:, :2]; hc = torch.atan2((Q2 - Q)[:, 0], (Q2 - Q)[:, 1]).numpy()   # clockwise from +y
    Qn = Q.numpy().copy()
# ---- stage B: drone yaw from the median frame-to-frame rotation of all boats' camera-frame headings ----
kk_, tt_ = k_.numpy(), t_.numpy(); hcam = {(kk_[i], tt_[i]): hc[i] for i in range(len(dets))}; qcam = {(kk_[i], tt_[i]): Qn[i] for i in range(len(dets))}
th0 = np.zeros(T)
for t in range(1, T):
    dd = [np.angle(np.exp(1j*(hcam[(k, t - 1)] - hcam[(k, t)]))) for k in range(B) if (k, t) in hcam and (k, t - 1) in hcam]
    th0[t] = th0[t - 1] + (np.median(dd) if len(dd) >= 2 else 0.0)
if os.environ.get("RIPPLES") and os.environ.get("RIPPLE_INIT", "1") == "1":            # yaw init from the ripples: a_cam - yaw = wind axis (mod 180), gauge yaw(0) = 0
    _rp = pickle.load(open(os.environ["RIPPLES"], "rb")); ok_ = np.array([g in _rp and _rp[g][1] > 0.4 for g in range(T)])
    if ok_.sum() > T//4:
        a_ = np.array([_rp[g][0] if ok_[g] else np.nan for g in range(T)]); g0_ = int(np.nonzero(ok_)[0][0]); w_ = a_[g0_]
        th_r = np.full(T, np.nan); prev_ = 0.0
        for g in range(T):
            if not ok_[g]: continue
            base = a_[g] - w_; k = np.round((prev_ - base)/np.pi); th_r[g] = base + k*np.pi; prev_ = th_r[g]   # the branch continuing from the previous frame
        idx = np.nonzero(np.isfinite(th_r))[0]; th0 = np.interp(np.arange(T), idx, th_r[idx]); th0 -= th0[0]
        print(f"yaw init from ripples: drone turned {np.degrees(np.ptp(th0)):.0f} deg over the race (boat-heading init: see above)")
YM = pickle.load(open(os.environ["YAW_MEAS"], "rb")) if os.environ.get("YAW_MEAS") else None
if YM is not None:                                                                       # yaw init: integrate the measured turn rate (shoreline where visible, else water x 0.75)
    _sh, _wa = YM["shore"][:T], YM["water"][:T]; _d = np.where(np.isfinite(_sh), _sh, 0.75*np.nan_to_num(_wa)); _d[0] = 0.0
    th0 = np.cumsum(_d); print(f"yaw init from image motion: drone turned {np.degrees(th0[-1] - th0[0]):+.0f} deg over the race")
# world heading per detection = camera heading - yaw (camera yaw rotates the scene the other way); per boat, smooth
psi0 = np.zeros((B, T))
for k in range(B):
    ts = [t for t in range(T) if (k, t) in hcam]; a = np.unwrap([hcam[(k, t)] - th0[t] for t in ts]); psi0[k] = np.interp(np.arange(T), ts, a)
# ---- stage C: drone motion from the fleet: c_{t+1} - c_t = median_k [v dir(psi) dt - R(th) dq] ----
V0 = 1.8; c0 = np.zeros((T, 2))
def Rm(a): return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
for t in range(1, T):
    m = []
    for k in range(B):
        if (k, t) in qcam and (k, t - 1) in qcam:
            w = V0*DT*np.array([np.sin(psi0[k, t]), np.cos(psi0[k, t])]); m.append(w - (Rm(th0[t]) @ qcam[(k, t)] - Rm(th0[t - 1]) @ qcam[(k, t - 1)]))
    c0[t] = c0[t - 1] + (np.median(m, 0) if len(m) >= 2 else 0.0)
p00 = np.zeros((B, 2))
for k in range(B):
    t = int(first[k]); p00[k] = c0[t] + Rm(th0[t]) @ qcam[(k, t)]
def lm_init(lmap):
    """world position per landmark id: mean back-projection of its sightings through the current camera"""
    with torch.no_grad():
        th_, c_ = (torch.cat([torch.zeros(1), TH]), torch.cat([torch.zeros(1, 2), C])) if "TH" in globals() else (torch.tensor(th0), torch.tensor(c0))
        ph_, H_, f_ = phi(), 3 + 197*torch.sigmoid(LH), torch.exp(LF); acc = {}
        for j, g, u, v in LOBS:
            if LMW[j] == 0: continue
            r, y, z = axes(th_[g:g + 1], ph_[g:g + 1]); ray = (u - CX)*r + (v - CY)*y + f_*z; tt = H_[g]/(-ray[0, 2]).clamp(min=1e-3)
            acc.setdefault(lmap[j], []).append((c_[g] + tt*ray[0, :2]).numpy())
        n = max(lmap) + 1 if lmap else 0; M0 = np.zeros((max(n, 1), 2))
        for k, v in acc.items(): M0[k] = np.median(v, 0)
    return M0
M = torch.tensor(lm_init(LMAP), requires_grad=True)
# ripples (crests lie across the wind; the wind axis is constant): per frame the rectified ripple axis in the drone frame,
# a_cam, must equal W + yaw (mod 180) -- a direct, per-frame check on the drone yaw that does not need boats or marks
RP = pickle.load(open(os.environ["RIPPLES"], "rb")) if os.environ.get("RIPPLES") else {}
RPG = [g for g, (a, coh, n) in RP.items() if g < T and coh > 0.4]; W_RP = float(os.environ.get("W_RP", "1"))
if RPG:
    RPA = torch.tensor([RP[g][0] for g in RPG]); RPW = torch.tensor([np.sqrt(RP[g][1]) for g in RPG]); RPT = torch.tensor(RPG)
    w0 = np.angle(np.mean(np.exp(2j*(np.array([RP[g][0] for g in RPG]) - th0[RPG]))))/2
    WIND = torch.tensor([w0], requires_grad=True); print(f"ripples: {len(RPG)} frames; initial wind axis {np.degrees(w0):.0f} deg")
else: WIND = torch.zeros(1, requires_grad=True)
KW = torch.zeros(1, requires_grad=True)
if YM is not None:
    _sh, _wa = YM["shore"][1:T], YM["water"][1:T]
    YMS = torch.tensor(np.nonzero(np.isfinite(_sh))[0]); YSH = torch.tensor(_sh[np.isfinite(_sh)])
    YMW = torch.tensor(np.nonzero(np.isfinite(_wa) & ~np.isfinite(_sh))[0]); YWA = torch.tensor(_wa[np.isfinite(_wa) & ~np.isfinite(_sh)])
# ---- stage D: joint ----
TH = torch.tensor(th0[1:], requires_grad=True); C = torch.tensor(c0[1:], requires_grad=True); PSI = torch.tensor(psi0, requires_grad=True)
P0 = torch.tensor(p00, requires_grad=True); UV = torch.full((T,), float(np.log(np.exp(V0) - 1)), requires_grad=True); SK = torch.zeros(B, requires_grad=True)   # fleet speed per frame (smooth), per-boat factor near 1
# soft kinematics: free per-frame positions, initialised from the back-projected detections through the init camera
pinit = np.zeros((B, T, 2))
for k in range(B):
    ts = [t for t in range(T) if (k, t) in qcam]; xy = np.array([c0[t] + Rm(th0[t]) @ qcam[(k, t)] for t in ts])
    for dd in (0, 1): pinit[k, :, dd] = np.interp(np.arange(T), ts, xy[:, dd])
PF = torch.tensor(pinit, requires_grad=True); SOFT = os.environ.get("KIN", "soft") == "soft"; SIG_V = float(os.environ.get("SIG_V", "0.3"))
act = torch.tensor(np.array([[first[k] <= t for t in range(T)] for k in range(B)]))
def state():
    th = torch.cat([torch.zeros(1), TH]); c = torch.cat([torch.zeros(1, 2), C]); v = torch.nn.functional.softplus(UV)[None]*torch.exp(SK)[:, None]
    dv = torch.stack([torch.sin(PSI), torch.cos(PSI)], -1); step = (v[..., None]*dv*DT)*act[..., None]
    P = P0[:, None] + torch.cumsum(torch.cat([torch.zeros(B, 1, 2), step[:, :-1]], 1), 1) - torch.cumsum(torch.cat([torch.zeros(B, 1, 2), step[:, :-1]], 1), 1).gather(1, first[:, None, None].expand(B, 1, 2))
    if SOFT: P = PF
    return th, c, P, dv
def stageD():
    th, c, P, dv = state(); ph, H, f = phi(), 3 + 197*torch.sigmoid(LH), torch.exp(LF); p = P[k_, t_]
    Pf = torch.cat([p, torch.zeros(len(dets), 1)], 1); Pt = torch.cat([p, torch.full((len(dets), 1), L_MAST)], 1)
    uf = project(Pf, c[t_], H[t_], th[t_], ph[t_], f); rf = soft((uf - FOOT)/6.0); rt = soft((project(Pt, c[t_], H[t_], th[t_], ph[t_], f) - TOP)/10.0)
    Ph = torch.cat([p + dv[k_, t_], torch.zeros(len(dets), 1)], 1); hp = project(Ph, c[t_], H[t_], th[t_], ph[t_], f) - uf; hp = hp/hp.norm(dim=1, keepdim=True).clamp(min=1e-6)
    rh = W_HD*soft((hp - HD)/0.26)
    dps = (PSI[:, 1:] - PSI[:, :-1])*act[:, 1:]; rps = W_PS*huber(dps/0.15, D_TURN/0.15)
    if SOFT:                                                                          # each step = fleet speed along the heading, softly (errors stay local)
        vk = (torch.nn.functional.softplus(UV)[None, :-1]*torch.exp(SK)[:, None])[..., None]
        rkin = (((P[:, 1:] - P[:, :-1])/DT - vk*dv[:, :-1])/SIG_V*act[:, 1:, None]).flatten()
        rps = torch.cat([rps.flatten(), rkin])
    rc = torch.cat([30*(c[2:] - 2*c[1:-1] + c[:-2]).flatten(), 20*(th[2:] - 2*th[1:-1] + th[:-2]), 20*(PHr[2:] - 2*PHr[1:-1] + PHr[:-2]), 20*(LH[2:] - 2*LH[1:-1] + LH[:-2]),
                    (LF - np.log(F0C))/FSIG, SK/0.05, (torch.nn.functional.softplus(UV) - 1.8)/3.0, 40*(UV[2:] - 2*UV[1:-1] + UV[:-2]), 4*(UV[1:] - UV[:-1])])
    rlm = torch.zeros(1)
    if LOBS:                                                                          # landmarks never move: one world position per landmark, every sighting on it
        lj = torch.tensor([LMAP[j] for j, g, u, v in LOBS]); lg = torch.tensor([g for j, g, u, v in LOBS]); luv = torch.tensor([[u, v] for j, g, u, v in LOBS])
        lw = torch.tensor([LMW[j] for j, g, u, v in LOBS])[:, None]
        up = project(torch.cat([M[lj], torch.zeros(len(LOBS), 1)], 1), c[lg], H[lg], th[lg], ph[lg], f); rlm = W_LM*lw*soft((up - luv)/3.0)
    rym = torch.zeros(1)
    if YM is not None:                                                                # measured turn per step: shoreline exact, water flow x k (parallax bias)
        dth = th[1:] - th[:-1]; kscale = 0.75*torch.exp(KW)
        rym = torch.cat([soft((dth[YMS] - YSH)/np.radians(0.3)), soft((dth[YMW] - kscale*YWA)/np.radians(1.0)), (KW/0.15).reshape(1)])
    rrp = torch.zeros(1)
    if RPG: rrp = W_RP*RPW*soft(torch.sin(2*(RPA - th[RPT] - WIND))/np.sin(2*np.radians(8)))       # axial: a 180-degree turn of the drone is free
    return (rf**2).sum() + (rt**2).sum() + (rh**2).sum() + (rps**2).sum() + (rc**2).sum() + (rlm**2).sum() + (rrp**2).sum() + (rym**2).sum()
opt = torch.optim.LBFGS([TH, C, PSI, P0, UV, SK, PHr, LH, M, WIND, KW] + ([PF] if SOFT else []), lr=1, max_iter=500, line_search_fn="strong_wolfe")
def clD(): opt.zero_grad(); L = stageD(); L.backward(); return L
for it in range(int(os.environ.get("LB_OUTER", "8"))): L = opt.step(clD)
def lm_report(tag):
    with torch.no_grad():
        th_, c_, P_, dv_ = state(); ph_, H_, f_ = phi(), 3 + 197*torch.sigmoid(LH), torch.exp(LF); res = {}
        for j, g, u, v in LOBS:
            up = project(torch.cat([M[LMAP[j]:LMAP[j] + 1], torch.zeros(1, 1)], 1), c_[g:g + 1], H_[g:g + 1], th_[g:g + 1], ph_[g:g + 1], f_)[0]
            res.setdefault(j, []).append(float((up - torch.tensor([u, v])).norm()))
    med = {j: np.median(v) for j, v in res.items()}; kept = [j for j in med if LMW[j] > 0]
    print(f"{tag}: landmark residual median {np.median([med[j] for j in kept]):.1f} px over {len(kept)} tracks, {len(set(LMAP[j] for j in kept))} landmarks")
    return med
if LOBS:
    med = lm_report("landmarks pass 1")
    for j, e in med.items():
        if e > 10: LMW[j] = 0                                                           # moved: foam, a coach boat, a capsized hull -- not a landmark
    print(f"dropped {int((LMW == 0).sum())} non-static tracks")
    span = {j: (min(o[0] for o in LMK[j]["obs"]), max(o[0] for o in LMK[j]["obs"])) for j in range(len(LMK))}
    MERGE_M = float(os.environ.get("LM_MERGE_M", "8"))
    for rnd in range(int(os.environ.get("LM_ROUNDS", "3"))):
        with torch.no_grad(): Mn = M.detach().numpy().copy()
        live = [j for j in range(len(LMK)) if LMW[j] > 0]; ids_ = sorted({LMAP[j] for j in live})
        mem = {k: [j for j in live if LMAP[j] == k] for k in ids_}; col = {k: LMK[mem[k][0]]["col"] for k in ids_}
        frames = {k: set(g for j in mem[k] for g, _, _ in LMK[j]["obs"]) for k in ids_}
        Cm = np.full((len(ids_), len(ids_)), 1e9)                                         # landmark pairs: same colour, never seen together, within MERGE_M
        for a in range(len(ids_)):
            for b in range(a + 1, len(ids_)):
                ka, kb = ids_[a], ids_[b]
                if col[ka] != col[kb] or frames[ka] & frames[kb]: continue
                d = np.linalg.norm(Mn[ka] - Mn[kb])
                if d < MERGE_M: Cm[a, b] = d
        pairs = sorted([(Cm[a, b], ids_[a], ids_[b]) for a in range(len(ids_)) for b in range(len(ids_)) if Cm[a, b] < 1e8])
        if not pairs: print(f"merge round {rnd + 1}: nothing within {MERGE_M:.0f} m"); break
        old_map = list(LMAP); done = set(); gaps = []
        for d, ka, kb in pairs:                                                           # greedy, closest first, each landmark merged once per round
            if ka in done or kb in done: continue
            for j in mem[kb]: LMAP[j] = ka
            done |= {ka, kb}; gaps.append(d)
        rid = {r: i for i, r in enumerate(sorted({LMAP[j] for j in live}))}; LMAP = [rid.get(LMAP[j], 0) for j in range(len(LMK))]
        M = torch.tensor(lm_init(LMAP), requires_grad=True)
        opt = torch.optim.LBFGS([TH, C, PSI, P0, UV, SK, PHr, LH, M, WIND, KW] + ([PF] if SOFT else []), lr=1, max_iter=500, line_search_fn="strong_wolfe")
        for it in range(int(os.environ.get("LB_OUTER2", "6"))): opt.step(clD)
        med = lm_report(f"merge round {rnd + 1}: {len(gaps)} merges (gaps {np.round(sorted(gaps), 1).tolist()} m)")
        bad = {LMAP[j] for j in live if med.get(j, 0) > 8}
        if bad:                                                                           # a wrong merge cannot fit one position: undo those
            print(f"  undoing {len(bad)} merged landmark(s) that no longer fit (> 8 px)")
            for j in live:
                if LMAP[j] in bad: LMAP[j] = max(LMAP) + 1 + j
            rid = {r: i for i, r in enumerate(sorted({LMAP[j] for j in live}))}; LMAP = [rid.get(LMAP[j], 0) for j in range(len(LMK))]
            M = torch.tensor(lm_init(LMAP), requires_grad=True)
            opt = torch.optim.LBFGS([TH, C, PSI, P0, UV, SK, PHr, LH, M, WIND, KW] + ([PF] if SOFT else []), lr=1, max_iter=500, line_search_fn="strong_wolfe")
            for it in range(int(os.environ.get("LB_OUTER2", "6"))): opt.step(clD)
    lm_report("landmarks pass 2")
with torch.no_grad():
    th, c, P, dv = state(); ph, H, f = phi(), 3 + 197*torch.sigmoid(LH), torch.exp(LF); p = P[k_, t_]
    uf = project(torch.cat([p, torch.zeros(len(dets), 1)], 1), c[t_], H[t_], th[t_], ph[t_], f); ef = (uf - FOOT).norm(dim=1).numpy()
    ut = project(torch.cat([p, torch.full((len(dets), 1), L_MAST)], 1), c[t_], H[t_], th[t_], ph[t_], f); et = (ut - TOP).norm(dim=1).numpy()
    hp = project(torch.cat([p + dv[k_, t_], torch.zeros(len(dets), 1)], 1), c[t_], H[t_], th[t_], ph[t_], f) - uf; hp = hp/hp.norm(dim=1, keepdim=True)
    ag = np.degrees(np.arccos(np.clip((hp*HD).sum(1).numpy(), -1, 1)))
    vt = torch.nn.functional.softplus(UV).numpy(); v = float(np.median(vt)); sk = torch.exp(SK).numpy()
print(f"solve: foot err median {np.median(ef):.1f} px, masthead {np.median(et):.1f} px; DINO heading within 30 deg {np.mean(ag < 30):.2f} (median {np.median(ag):.0f} deg)")
print(f"fleet speed median {v:.2f} m/s (10-90% {np.percentile(vt, 10):.2f}-{np.percentile(vt, 90):.2f}), per-boat factors {np.round(sk, 2).tolist()}; focal {float(f):.0f} px; pitch median {np.degrees(float(ph.median())):.0f} deg; height median {float(H.median()):.0f} m; drone moved {np.linalg.norm(c[-1] - c[0]):.0f} m")
out = dict(water_flow_scale=float(0.75*torch.exp(KW).detach()), wind_axis=float(WIND.detach()), landmarks=M.detach().numpy(), landmark_map=LMAP, landmark_keep=LMW.tolist(), p=P.detach().numpy(), fleet_v_t=vt, psi=PSI.detach().numpy(), seen=seen, c=c.numpy(), th=th.numpy(), lk=np.zeros(T), boats=keep_ids, dt=DT, t0=0, foc=float(f), buoys=None, buoy_resid={},
           phi=np.zeros((B, T)), pitch=ph.numpy(), height=H.numpy(), fleet_v=v, speed_factor=sk, chunk_dirs=chunks, head_agree=float(np.mean(ag < 30)))
pickle.dump(out, open(f"{OUT}.pkl", "wb"))
K2 = {}
for i, d in enumerate(dets):
    kk = dict(d[2]); kk["t"] = int(d[0]); kk["track"] = d[1]; K2[(d[3], i)] = kk
pickle.dump(K2, open(f"{OUT}_kps.pkl", "wb")); print("wrote", OUT)
