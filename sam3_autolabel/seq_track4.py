"""Sequence smoother where HEADING IS THE DIRECTION OF TRAVEL by construction. Per boat: start position, a heading angle
per frame and a speed (constant per track, small per-frame variation); positions are integrated from them, so a boat
can only move along its heading. Observations as seq_track3 (range from mast length, lateral from the mast foot, zoom
steps measured); the DINO heading enters as a robust observation of the heading angle. The drone is held much stiffer.
usage: seq_track4.py OBS.pkl OUT_PREFIX INIT.pkl [fps]"""
import sys, os, pickle, collections, numpy as np, torch
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "seq_track3.py")).read()
INIT = sys.argv[3]; sys.argv = sys.argv[:3] + sys.argv[4:]
exec(compile(src[:src.index("# start where the drone follows")], "seq_track3_head", "exec"))
W_HO, W_PS, W_DS, W_DV, W_DTH, W_DTH1 = float(os.environ.get("W_HO", "2")), float(os.environ.get("W_PS", "3")), float(os.environ.get("W_DS", "20")), float(os.environ.get("W_DV", "10")), float(os.environ.get("W_DTH", "200")), float(os.environ.get("W_DTH1", "5"))
W_D0 = float(os.environ.get("W_D0", "2")); W_TH0, W_KL, W_UL = float(os.environ.get("W_TH0", "0")), float(os.environ.get("W_KL", "0.2")), float(os.environ.get("W_UL", "1"))   # pan ~ 0, focal level ~ default, speed ~ nominal (the three gauges)
I0 = pickle.load(open(INIT, "rb")); assert I0["p"].shape[1] == T and set(boats) <= set(I0["boats"]), "init must cover these boats and frames"
_sel = [list(I0["boats"]).index(b) for b in boats]; I0 = dict(I0, p=I0["p"][_sel])
pI = I0["p"]; vI = np.diff(pI, axis=1)/DT
psi0 = np.arctan2(vI[..., 0], vI[..., 1]); psi0 = np.concatenate([psi0, psi0[:, -1:]], 1)
if os.environ.get("PSI_INIT", "velocity") == "dino":                                  # start from DINO's headings (rotated by the init pan) so tacks can form
    for k_ in range(B):
        ts_ = [o["t"] for o in obs if bi[o["b"]] == k_]; hs_ = [np.arctan2(*(np.array([np.cos(I0["th"][o["t"]])*o["fg"][0] - np.sin(I0["th"][o["t"]])*o["fg"][1], np.sin(I0["th"][o["t"]])*o["fg"][0] + np.cos(I0["th"][o["t"]])*o["fg"][1]]))) for o in obs if bi[o["b"]] == k_]
        if len(ts_) < 3: continue
        o_ = np.argsort(ts_); ts_ = np.array(ts_)[o_]; hu = np.unwrap(np.array(hs_)[o_]); hm = np.array([np.median(hu[max(0, i - 2):i + 3]) for i in range(len(hu))])
        psi0[k_] = np.interp(np.arange(T), ts_, hm)
psi0 = np.unwrap(psi0, axis=1)
spd0 = np.array([np.median(np.linalg.norm(vI[k][seen[k, :-1]], axis=1)) if seen[k, :-1].any() else U0 for k in range(B)])
Q0 = torch.tensor(np.ascontiguousarray(pI[:, 0]), dtype=dd, requires_grad=True); PSI = torch.tensor(np.ascontiguousarray(psi0), dtype=dd, requires_grad=True)
UB = torch.tensor(np.log(np.expm1(np.clip(spd0, 0.2, 4.0))), dtype=dd, requires_grad=True); DS = torch.zeros((B, T), dtype=dd, requires_grad=True)
Cn = torch.tensor(np.ascontiguousarray(I0["c"][1:]), dtype=dd, requires_grad=True); THn = torch.tensor(np.ascontiguousarray(I0["th"][1:]), dtype=dd, requires_grad=True)
FOCAL_FIXED = os.environ.get("FOCAL_FIXED", "1") == "1"   # focal constant except at measured zoom steps (a slow drift would explain boats sailing away)
LKP = torch.tensor(np.ascontiguousarray(I0["lk"]) if not FOCAL_FIXED else np.array([float(np.median(I0["lk"] - lk0))]), dtype=dd, requires_grad=True); LK0T = torch.tensor(lk0, dtype=dd)
FOC_BOUND = float(os.environ.get("FOC_BOUND", "0"))                                  # > 0: focal kept within FOC*exp(+-FOC_BOUND) (smooth tanh bound)
def LKf():
    if FOCAL_FIXED: return LK0T + (FOC_BOUND*torch.tanh(LKP[0]/FOC_BOUND) if FOC_BOUND > 0 else LKP[0])
    return LKP
BRK = torch.tensor(brk, dtype=dd); STEP = torch.tensor(np.diff(lk0), dtype=dd)
SV = torch.tensor(seen); act = torch.tensor(np.array([[seen[k, :t + 1].any() and seen[k, t:].any() for t in range(T)] for k in range(B)]))   # inside the track's span
HO_IMAGE = os.environ.get("HO_IMAGE", "1") == "1"; SE_ = float(np.sin(np.radians(15.0)))
IMO = torch.stack([FG[:, 0], -FG[:, 1]*SE_], 1); IMO = IMO/IMO.norm(dim=1, keepdim=True)
if os.environ.get("GEOM"):                                                            # per-boat viewing elevation from the smoothed horizon and the focal length
    _G = pickle.load(open(os.environ["GEOM"], "rb")); _m = pickle.load(open(f"{HS}/seq_meta.pkl", "rb"))
    _E = np.array([np.arctan((_m[r["c"]]["box"][3] - _G["horizon_smooth"][_m[r["c"]]["gfi"]])/_G["focal"]) for r in res]); _E = np.clip(_E, np.radians(5), np.radians(40))
    SEo = torch.tensor(np.sin(_E), dtype=dd); CEo = torch.tensor(np.cos(_E), dtype=dd)
    DVo = torch.tensor(np.array([_m[r["c"]]["box"][3] - _G["horizon_smooth"][_m[r["c"]]["gfi"]] for r in res]).clip(30, None), dtype=dd)   # px below the horizon
else: SEo = torch.full((len(obs),), SE_, dtype=dd); CEo = torch.full((len(obs),), float(np.cos(np.radians(15.0))), dtype=dd)
BUOY = []                                                                            # stationary buoys: (buoy index, local frame, bearing column u, range at FOC)
if os.environ.get("BUOYS"):
    _B = pickle.load(open(os.environ["BUOYS"], "rb")); _G = pickle.load(open(os.environ["GEOM"], "rb")); _F = pickle.load(open(os.environ["SCALEFIX"], "rb"))
    DROPB = set(pickle.load(open(os.environ["BUOY_DROP"], "rb"))) if os.environ.get("BUOY_DROP") else set()
    for j, d in enumerate(_B):
        if j in DROPB: continue
        for tg, (u, v) in d.items():
            tl = tg - TMIN
            if not (0 <= tl < T): continue
            A_ = _F["AB"][tg, 0]; vh = _G["horizon_smooth"][tg]
            if A_ <= 0 or v - vh < float(os.environ.get("BUOY_MIN_DV", "40")): continue
            Hc = LUFF_M/A_; Zb = FOC*Hc/(v - vh); BUOY.append((j, tl, (u - WIMG/2)*Zb/FOC, Zb, 0.05*Zb + Zb*8.0/(v - vh)))   # range noise: 5% + 8 px of horizon
    print(f"buoys: {len({b[0] for b in BUOY})} buoys, {len(BUOY)} sightings (dropped {len(DROPB)})")
NBU = max([b[0] for b in BUOY], default=-1) + 1; bj = torch.tensor([b[0] for b in BUOY], dtype=torch.long); bt = torch.tensor([b[1] for b in BUOY], dtype=torch.long)
BG = torch.tensor(np.array([[b[2], b[3]] for b in BUOY]).reshape(-1, 2), dtype=dd); BS = torch.tensor([b[4] for b in BUOY], dtype=dd)
HOW = torch.tensor([0.0 if r.get("contaminated") else 1.0 for r in res], dtype=dd)[:, None]     # a crop holding two boats: its DINO heading is not this boat's    # DINO's own image direction (undo the ground conversion)
TURN_HUBER, HEEL = os.environ.get("TURN_HUBER", "1") == "1", os.environ.get("HEEL", "1") == "1"; D_TURN = float(os.environ.get("D_TURN", "0.1"))
def huber(x, d):                                                                     # residual whose square is the Huber cost: quadratic below d, linear above
    a = x.abs(); return torch.where(a <= d, x, torch.sign(x)*torch.sqrt((2*d*a - d*d).clamp(min=1e-12)))
# mast in the image (foot -> top, full-frame px) for observations with real keypoints: constrains heel; corrected masts carry none
KPM = pickle.load(open(os.environ["KPS"], "rb")) if os.environ.get("KPS") else {}
MV = np.zeros((len(obs), 2)); MW = np.zeros(len(obs))
for n_, r in enumerate(res):
    kk = KPM.get(r["c"])
    if kk is not None and not r.get("scale_fixed") and not kk.get("fixed"):
        v = np.asarray(kk["top"]) - np.asarray(kk["foot"]); L_ = np.linalg.norm(v)
        if L_ > 15: MV[n_] = v/L_; MW[n_] = 1.0
if MW.sum() > 10:                                                                     # camera roll (shared lean per frame) + perspective lean (per column): measured, then removed
    lean = np.arctan2(MV[:, 0], -MV[:, 1]); tt_ = np.array([o["t"] for o in obs]); uu = np.array([o["g"][0]*FOC/o["g"][1] for o in obs])/1000.0; mw = MW > 0
    kap = np.polyfit(uu[mw], lean[mw], 1)[0]; resid = lean - kap*uu; roll = np.zeros(T)
    for t_ in range(T):
        q = mw & (tt_ == t_)
        roll[t_] = np.median(resid[q]) if q.sum() >= 3 else np.nan
    okr = np.isfinite(roll); roll = np.interp(np.arange(T), np.nonzero(okr)[0], roll[okr]); lean2 = lean - kap*uu - roll[tt_]
    MV = np.stack([np.sin(lean2), -np.cos(lean2)], 1)*mw[:, None]
    print(f"camera lean removed: roll median {np.degrees(np.median(roll)):+.1f} deg (range {np.degrees(roll.min()):+.1f}..{np.degrees(roll.max()):+.1f}), perspective {np.degrees(kap)*0.96:+.1f} deg at the frame edge")
MV = torch.tensor(MV, dtype=dd); MW = torch.tensor(MW, dtype=dd); CE = float(np.cos(np.radians(15.0)))
PHI = torch.zeros((B, T), dtype=dd, requires_grad=True)
ROLL = torch.zeros(T, dtype=dd, requires_grad=True); KAP = torch.zeros(1, dtype=dd, requires_grad=True)   # camera roll per frame + perspective lean per image column (camera, not boats)
UCOL = torch.tensor([(960 + o["g"][0]*FOC/o["g"][1] - 960)/1000.0 for o in obs], dtype=dd)                               # heel (rad, + = mast toward starboard)
DYN_E = os.environ.get("DYN_E", "0") == "1" and os.environ.get("GEOM")
def elev_now():
    """per-observation sin/cos of the viewing elevation from px-below-horizon and the CURRENT focal length"""
    if not DYN_E: return SEo, CEo
    f_ = FOC*torch.exp(LKf()[ti]); hyp = torch.sqrt(DVo**2 + f_**2); return DVo/hyp, f_/hyp
def mast_img(dvo, gc_lat, phi):
    """mast unit vector (cos phi up + sin phi starboard) -> image direction and projected length (orthographic, 15 deg elevation)"""
    ux, uy, uz = torch.sin(phi)*gc_lat[:, 0], torch.sin(phi)*gc_lat[:, 1], torch.cos(phi)
    se_, ce_ = elev_now(); im = torch.stack([ux, -(uy*se_ + uz*ce_)], 1); return im, im.norm(dim=1)
W_BUOY = float(os.environ.get("W_BUOY", "1"))
W_WIND, A0 = float(os.environ.get("W_WIND", "0")), float(np.radians(float(os.environ.get("TACK_HALF", "45"))))
def soft(r): return torch.sign(r)*torch.sqrt(2*(torch.sqrt(1 + r**2) - 1) + 1e-12)
def state():
    C = torch.cat([torch.zeros((1, 2), dtype=dd), Cn]); TH = torch.cat([torch.zeros(1, dtype=dd), THn])
    sp = torch.nn.functional.softplus(UB)[:, None]*torch.exp(DS); dv = torch.stack([torch.sin(PSI), torch.cos(PSI)], -1)
    P = Q0[:, None] + torch.cat([torch.zeros((B, 1, 2), dtype=dd), torch.cumsum((sp[..., None]*dv*DT)[:, :-1], 1)], 1)
    return C, TH, P, sp, dv
W_PRI = float(os.environ.get("W_PRI", "3")); PRI_T = None
if os.environ.get("PRIOR"):
    _prd = pickle.load(open(os.environ["PRIOR"], "rb")); _pr = _prd["prior"]; PRI_A = int(_prd.get("anchor", 0)); _rows = [(boats.index(tr), t, x, y) for tr, v in _pr.items() if tr in boats for (t, x, y) in v if t < T]
    if _rows:
        _rows = np.array(_rows); PRI_K = torch.tensor(_rows[:, 0].astype(int)); PRI_T = torch.tensor(_rows[:, 1].astype(int)); PRI_X = torch.tensor(_rows[:, 2:], dtype=dd)
        print(f"continuation prior: {len(_rows)} boat-frames on {len(set(_rows[:, 0]))} boats")
def loss_fn():
    C, TH, P, sp, dv = state(); ct, st = torch.cos(TH[ti]), torch.sin(TH[ti]); d = P[ki, ti] - C[ti]
    pc = torch.stack([ct*d[:, 0] + st*d[:, 1], -st*d[:, 0] + ct*d[:, 1]], 1); k_ = torch.exp(LKf()[ti])
    if HEEL:                                                                          # range uses the HEELED mast's projected length; the boat's size never changes
        dvo_ = dv[ki, ti]; lat_w = torch.stack([dvo_[:, 1], -dvo_[:, 0]], 1); lat_c = torch.stack([ct*lat_w[:, 0] + st*lat_w[:, 1], -st*lat_w[:, 0] + ct*lat_w[:, 1]], 1)
        mim, mlen = mast_img(dvo_, lat_c, PHI[ki, ti]); Gk = torch.stack([G_[:, 0], G_[:, 1]*k_*mlen/CE], 1)   # G_ assumed cos(15); mlen carries the real elevation
    else: Gk = torch.stack([G_[:, 0], G_[:, 1]*k_], 1)
    r_obs = soft(WO[:, None]*(Gk - pc)/torch.stack([torch.full_like(SZ, 0.5), SZ*k_], 1))
    if HO_IMAGE:                                                                          # compare in the IMAGE: DINO sees left/right well but is nearly blind to away/toward
        dvo = dv[ki, ti]; gc = torch.stack([ct*dvo[:, 0] + st*dvo[:, 1], -st*dvo[:, 0] + ct*dvo[:, 1]], 1)    # solved heading -> camera ground frame
        im = torch.stack([gc[:, 0], -gc[:, 1]*elev_now()[0]], 1); im = im/im.norm(dim=1, keepdim=True).clamp(min=1e-9)
        r_ho = W_HO*HOW*soft((im - IMO)/0.12)                                                  # ~7 deg image-angle noise
    else:
        hw = torch.stack([ct*FG[:, 0] - st*FG[:, 1], st*FG[:, 0] + ct*FG[:, 1]], 1)        # DINO heading in the world frame
        r_ho = W_HO*soft((dv[ki, ti] - hw)/0.3)
    a_ = act.to(dd); dps = PSI[:, 1:] - PSI[:, :-1]
    r_ps = (W_PS*huber(dps/0.15, D_TURN/0.15) if TURN_HUBER else W_PS*soft(dps/0.15))*a_[:, 1:]   # Huber on turns: quick tacks cost linearly
    if HEEL:
        md = mim/mlen[:, None].clamp(min=1e-6)
        r_mast = 3.0*MW[:, None]*(md - MV)/0.09                                            # mast direction in the image (~5 deg)
        r_roll = torch.zeros(1, dtype=dd)
        r_heel = torch.cat([(PHI/0.35).flatten(), (huber((PHI[:, 1:] - PHI[:, :-1])/0.05, D_TURN/0.05)*a_[:, 1:]).flatten()])
    else: r_mast = r_heel = r_roll = torch.zeros(1, dtype=dd)
    r_ds = W_DS*(DS[:, 1:] - DS[:, :-1]); r_d0 = W_D0*DS
    W_FS = float(os.environ.get("W_FS", "0"))                                         # fleet speed: every frame, each boat near that frame's fleet mean
    if W_FS > 0:
        a2 = act.to(dd); mu = (sp*a2).sum(0)/a2.sum(0).clamp(min=1); r_fs = W_FS*((sp - mu[None])*a2).flatten()
    else: r_fs = torch.zeros(1, dtype=dd)
    spk = torch.nn.functional.softplus(UB); r_u = torch.cat([W_UL*(spk - U0), 2.0*(spk - spk.mean())])     # nominal speed (sets the unobservable common speed); fleet speeds similar
    r_dv = W_DV*(C[2:] - 2*C[1:-1] + C[:-2]); r_dth = W_DTH*(TH[2:] - 2*TH[1:-1] + TH[:-2]); r_dth1 = W_DTH1*(TH[1:] - TH[:-1])
    if W_WIND > 0:                                                                    # upwind leg: every boat ~A0 off ONE constant wind (either tack); Huber lets tacks through
        aw = torch.atan2(torch.sin(PSI - WIND[0]), torch.cos(PSI - WIND[0])); aab = torch.sqrt(aw**2 + 1e-6)
        with torch.no_grad():                                                         # tacks weighted evenly: each tack's frames share the same total weight
            sv_ = act & (aw > 0); pv_ = act & (aw <= 0); n_s, n_p = sv_.sum().clamp(min=1), pv_.sum().clamp(min=1); n_a = act.sum()
            wt = torch.where(aw > 0, torch.sqrt(n_a/(2*n_s)), torch.sqrt(n_a/(2*n_p)))*act.to(dd)
        r_wind = W_WIND*(huber((aab - A0)/0.17, 1.0)*wt).flatten()
    else: r_wind = torch.zeros(1, dtype=dd)
    if NBU > 0:                                                                       # buoys never move: the camera's own motion is measured, not assumed
        cb, sb = torch.cos(TH[bt]), torch.sin(TH[bt]); db = BQ[bj] - C[bt]
        pcb = torch.stack([cb*db[:, 0] + sb*db[:, 1], -sb*db[:, 0] + cb*db[:, 1]], 1); kb = torch.exp(LKf()[bt])
        r_buoy = W_BUOY*soft(torch.stack([(BG[:, 0]*kb - pcb[:, 0])/(0.002*BG[:, 1]*kb + 0.2), (BG[:, 1]*kb - pcb[:, 1])/(BS*kb)], 1)).flatten()
    else: r_buoy = torch.zeros(1, dtype=dd)
    if PRI_T is not None:                                                             # target = camera at the anchor frame (identity when anchor 0) applied to the prior
        ca, sa = torch.cos(TH[PRI_A]), torch.sin(TH[PRI_A]); tgt = C[PRI_A] + torch.stack([ca*PRI_X[:, 0] - sa*PRI_X[:, 1], sa*PRI_X[:, 0] + ca*PRI_X[:, 1]], 1)
        r_pri = W_PRI*soft((P[PRI_K, PRI_T] - tgt)/2.0).flatten()          # continuation: the previous chunk's boats over the overlap (2 m)
    else: r_pri = torch.zeros(1, dtype=dd)
    LK_ = LKf(); r_k = W_K*(LK_[1:] - LK_[:-1] - STEP); r_k0 = W_KL*(LK_ - np.log(float(os.environ.get('FOC0', '1371'))/FOC)); r_th0 = W_TH0*TH
    return sum((x**2).sum() for x in (r_obs, r_ho, r_ps, r_ds, r_d0, r_u, r_dv, r_dth, r_dth1, r_k, r_k0, r_th0, r_mast, r_heel, r_roll, r_wind, r_fs, r_buoy, r_pri))
_hs = np.concatenate([psi0[k_][seen[k_]] for k_ in range(B)]); WIND = torch.tensor([float(np.angle(np.mean(np.exp(1j*_hs))))], dtype=dd, requires_grad=True)   # init: mean heading (refined in the solve)
_bq0 = np.zeros((max(NBU, 1), 2))
for j in range(NBU):                                                                   # init buoy positions from their first sighting through the init camera
    rows_ = [b for b in BUOY if b[0] == j]
    if rows_:
        b = rows_[0]; t_ = b[1]; ct_, st_ = np.cos(I0["th"][t_]), np.sin(I0["th"][t_]); gx, gy = b[2], b[3]*np.exp(I0["lk"][t_] if len(I0["lk"]) == T else 0.0)
        _bq0[j] = I0["c"][t_] + np.array([ct_*gx - st_*gy, st_*gx + ct_*gy])
BQ = torch.tensor(_bq0, dtype=dd, requires_grad=True)
opt = torch.optim.LBFGS([Q0, PSI, UB, DS, Cn, THn, LKP, PHI, WIND, BQ], lr=1.0, max_iter=int(os.environ.get("LB_ITER", "500")), line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)
def closure():
    opt.zero_grad(); L_ = loss_fn(); L_.backward(); return L_
for _ in range(int(os.environ.get("LB_OUTER", "8"))): opt.step(closure)
with torch.no_grad():
    C, TH, P, sp, dv = state()
p, c, th, lk, psi, spd = P.numpy(), C.numpy(), TH.numpy(), LKf().detach().numpy(), PSI.detach().numpy(), sp.numpy()
fgw = []
for o in obs:
    t = o["t"]; c_, s_ = np.cos(th[t]), np.sin(th[t]); fgw.append((np.array([c_*o["fg"][0] - s_*o["fg"][1], s_*o["fg"][0] + c_*o["fg"][1]]), dv[bi[o["b"]], t].numpy()))
agr = np.array([np.degrees(np.arccos(np.clip(a @ b, -1, 1))) for a, b in fgw])
long_ = [k for k in range(B) if seen[k].sum() >= 20]
print(f"{len(obs)} boat-frames, {B} tracks, {T} frames")
print(f"drone smoothness: max acceleration {np.linalg.norm(np.diff(c, 2, axis=0), axis=1).max()/DT**2:.2f} m/s^2, max pan rate {np.degrees(np.abs(np.diff(th)).max())/DT:.1f} deg/s"); print(f"drone: moved {np.linalg.norm(c[-1] - c[0]):.1f} m (path {np.linalg.norm(np.diff(c, axis=0), axis=1).sum():.1f} m), panned {np.degrees(th[-1] - th[0]):+.1f} deg (max |pan| {np.degrees(np.abs(th).max()):.1f})")
print("per-track speed (m/s): " + " ".join(f"{boats[k]}:{np.median(spd[k][seen[k]]):.2f}" for k in range(B)))
print(f"DINO heading vs solved heading (= direction of travel): median {np.median(agr):.0f} deg, within 30 {np.mean(agr < 30):.2f}, opposite {np.mean(agr > 90):.2f}")
tk = [np.degrees(np.abs(np.diff(psi[k][seen[k]]))) for k in long_]; print(f"heading change per frame on long tracks: median {np.median(np.concatenate(tk)) if tk else float('nan'):.1f} deg; tacks (> 60 deg within 3 s): " + ", ".join(f"{boats[k]}" for k in long_ if np.any(np.abs(psi[k, 6:] - psi[k, :-6])[seen[k, 6:]] > np.radians(60))))
hp = {}
for o, r in zip(obs, res):
    t = o["t"]; w = dv[bi[o["b"]], t].numpy(); c_, s_ = np.cos(-th[t]), np.sin(-th[t]); hp[int(r["c"])] = np.array([c_*w[0] - s_*w[1], s_*w[0] + c_*w[1]])
pickle.dump(hp, open(f"{OUTP}_heading_prior.pkl", "wb"))
if W_WIND > 0:
    aw_ = np.degrees(np.angle(np.exp(1j*(psi - WIND.item()))))
    on = np.concatenate([aw_[k][seen[k]] for k in range(B)])
    print(f"wind from {np.degrees(WIND.item()):+.0f} deg (world map frame); heading off the wind: one tack median {np.median(on[on > 0]):.0f} deg (n {np.sum(on > 0)}), other tack {np.median(-on[on < 0]):.0f} deg (n {np.sum(on < 0)}); fleet speed median {np.median(np.concatenate([spd[k][seen[k]] for k in range(B)])):.2f} m/s")
if NBU > 0:                                                                           # per-buoy agreement with the global solve
    with torch.no_grad():
        C_, TH_ = state()[:2]
        cb, sb = torch.cos(TH_[bt]), torch.sin(TH_[bt]); db = BQ[bj] - C_[bt]; pcb = torch.stack([cb*db[:, 0] + sb*db[:, 1], -sb*db[:, 0] + cb*db[:, 1]], 1); kb = torch.exp(LKf()[bt])
        eb = torch.sqrt(((BG[:, 0]*kb - pcb[:, 0])/(0.002*BG[:, 1]*kb + 0.2))**2 + ((BG[:, 1]*kb - pcb[:, 1])/(BS*kb))**2).numpy()
    bmed = {j: float(np.median(eb[bj.numpy() == j])) for j in set(bj.numpy().tolist())}
    bad = sorted(j for j, e in bmed.items() if e > float(os.environ.get("BUOY_TOL", "3")))
    print(f"buoy agreement with the global solve: median normalised residual {np.median(list(bmed.values())):.2f}; buoys disagreeing (> tol): {len(bad)} of {len(bmed)}")
    pickle.dump(bad, open(f"{OUTP}_buoy_bad.pkl", "wb")); bq_out = BQ.detach().numpy()
else: bq_out = None; bmed = {}
phi = PHI.detach().numpy(); print(f"heel: median |heel| {np.degrees(np.median(np.abs(phi[seen]))):.1f} deg, 90% {np.degrees(np.percentile(np.abs(phi[seen]), 90)):.1f}; mast-direction observations {int(MW.sum())}")
pickle.dump(dict(buoys=bq_out, buoy_resid=bmed, buoy_obs=[(b[0], b[1]) for b in BUOY], foc=FOC, t0=TMIN, phi=phi, p=p, c=c, th=th, lk=lk, psi=psi, boats=boats, seen=seen, dt=DT), open(f"{OUTP}.pkl", "wb")); print(f"wrote {OUTP}.pkl")
