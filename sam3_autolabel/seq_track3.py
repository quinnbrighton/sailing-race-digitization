"""Sequence smoothing with a PERSPECTIVE drone camera (low elevation makes image height a poor range cue).
Per boat-frame observation in the camera's ground frame: range Z = f * luff_m * cos(E) / luff_px (apparent mast length),
lateral X = (u - W/2) * Z / f (mast foot column); f assumed from a 70 deg horizontal field of view (not in our data).
Unknowns: per frame the drone's ground position c_t and heading th_t; per boat-frame the boat's ground position p_bt.
Model: g_bt = R(th_t)^T (p_bt - c_t). Noise: range 11% of Z, lateral 0.5 m. Priors: boat constant velocity, heading ~
direction of travel (weak, moving boats), drone constant velocity and smooth heading change. c_0 = 0, th_0 = 0.
usage: seq_track2.py JOINT.pkl OUT_PREFIX [fps]"""
import sys, os, pickle, collections, numpy as np, torch
JS, OUTP = sys.argv[1], sys.argv[2]; FPS = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0; DT = 1.0/FPS
HS = os.environ.get("SEQ_DIR", "/path/to/workspace/harvest_seq"); R = 224; LUFF_M = 3.556; WIMG = 1920; FOC = float(os.environ.get("FOC", (WIMG/2)/np.tan(np.radians(35))))
W_CV, W_HD, W_DV, W_DTH, W_SD, W_K, W_K0 = 8.0, 3.0, 0.05, float(os.environ.get('W_DTH', '0.5')), 2.0, 200.0, 0.2
ROBUST_HD = os.environ.get('ROBUST_HD', '0') == '1'
U0, W_U = float(os.environ.get('U0', '1.5')), 1.0   # nominal boat speed (m/s, ~3 kn): the fleet's common speed is unobservable from one moving camera, this prior sets it   # boat const velocity, heading~travel (strong), drone (super weak), fleet speed match, focal smoothness, focal ~ default (very weak)
meta = pickle.load(open(f"{HS}/seq_meta.pkl", "rb")); res = pickle.load(open(JS, "rb"))
obs = []
for r in res:
    m = meta[r["c"]]; E = np.radians(r["elev_frame"] if np.isfinite(r["elev_frame"]) else r["elev"])
    u = m["cx"] + (r["mast_foot_crop"][0] - R/2)/m["sc"]; lpx = r["luff_px"]/m["sc"]
    Z = FOC*LUFF_M*np.cos(E)/max(lpx, 1e-3); X = (u - WIMG/2)*Z/FOC
    fw = np.array(r["fwd_cam"]); fg = np.array([fw[0], fw[2]*np.cos(E) - fw[1]*np.sin(E)]); fg /= max(np.linalg.norm(fg), 1e-9)   # heading in the camera ground frame (x right, y away)
    obs.append(dict(lpx=lpx, t=m["gfi"], b=r.get("track", m["track"]), g=np.array([X, Z]), sz=(float(os.environ.get("SZ_LINE", "0.11")) if r.get("scale_fixed") else 0.11)*Z, fg=fg, good=r["good"]))
TMAX = int(os.environ.get("TMAX", "150")); TMIN = int(os.environ.get("TMIN", "0"))   # footage after 1:15 is choppy; TMIN = first frame of the shot (camera cut at 13.75 s -> 28)
keep_ = [i for i, o in enumerate(obs) if TMIN <= o["t"] < TMAX]; obs = [obs[i] for i in keep_]; res = [res[i] for i in keep_]
for o in obs: o["t"] -= TMIN
T = max(o["t"] for o in obs) + 1; boats = sorted({o["b"] for o in obs}); bi = {b: k for k, b in enumerate(boats)}; B = len(boats)
seen = np.zeros((B, T), bool)
for o in obs: seen[bi[o["b"]], o["t"]] = True
# zoom steps: a frame where every boat's apparent mast length changes by the same ratio (median over >= 3 boats, > 8%)
LP = {(o["b"], o["t"]): o["lpx"] for o in obs}; stp = collections.defaultdict(list)
for (b_, t_), v in LP.items():
    if (b_, t_ - 1) in LP: stp[t_].append(np.log(v/LP[(b_, t_ - 1)]))
lk0 = np.zeros(T); brk = np.ones(T - 1)
for t_ in range(1, T):
    r_ = stp.get(t_, [])
    if len(r_) >= int(os.environ.get("ZOOM_MIN_BOATS", "3")) and abs(np.median(r_)) > 0.08: lk0[t_:] += np.median(r_); brk[t_ - 1] = 0.0; print(f"zoom step at {t_*DT:.1f} s: apparent size {np.exp(np.median(r_)) - 1:+.0%} on {len(r_)} boats")
lk0 -= np.median(lk0)
p0 = np.zeros((B, T, 2))
for o in obs: p0[bi[o["b"]], o["t"]] = o["g"]*np.array([1.0, np.exp(lk0[o["t"]])])   # ranges with the detected zoom applied
for k in range(B):
    ts = np.nonzero(seen[k])[0]
    for d in (0, 1): p0[k, :, d] = np.interp(np.arange(T), ts, p0[k, ts, d])
dd = torch.float64; ti = torch.tensor([o["t"] for o in obs]); ki = torch.tensor([bi[o["b"]] for o in obs])
G_ = torch.tensor(np.array([o["g"] for o in obs]), dtype=dd); SZ = torch.tensor([o["sz"] for o in obs], dtype=dd); FG = torch.tensor(np.array([o["fg"] for o in obs]), dtype=dd)
WO = torch.tensor([1.0 if o["good"] else 0.5 for o in obs], dtype=dd)
# start where the drone follows the fleet: drone path = nominal speed along the fleet's mean solved heading (camera ground frame), boats shifted with it
fh = np.zeros((T, 2))
for o in obs: fh[o["t"]] += o["fg"]
fh = np.array([np.convolve(fh[:, d], np.ones(9)/9, mode="same") for d in (0, 1)]).T; fh /= np.maximum(np.linalg.norm(fh, axis=1, keepdims=True), 1e-9)
c0 = np.vstack([np.zeros((1, 2)), np.cumsum(U0*DT*fh[:-1], axis=0)]); p0 = p0 + c0[None]
print(f"init: drone follows the fleet {np.linalg.norm(c0[-1]):.0f} m over the window")
P = torch.tensor(np.ascontiguousarray(p0), dtype=dd, requires_grad=True); Cn = torch.tensor(np.ascontiguousarray(c0[1:]), dtype=dd, requires_grad=True); THn = torch.zeros(T - 1, dtype=dd, requires_grad=True)
UB = torch.full((B,), float(np.log(np.expm1(U0))), dtype=dd, requires_grad=True); LK = torch.tensor(lk0, dtype=dd, requires_grad=True); BRK = torch.tensor(brk, dtype=dd); STEP = torch.tensor(np.diff(lk0), dtype=dd)                                     # per-frame log focal factor (zoom): depth scales by exp(LK), lateral does not
def parts():
    C = torch.cat([torch.zeros((1, 2), dtype=dd), Cn]); TH = torch.cat([torch.zeros(1, dtype=dd), THn]); return C, TH
def loss_fn():
    C, TH = parts(); ct, st = torch.cos(TH[ti]), torch.sin(TH[ti]); d = P[ki, ti] - C[ti]
    pc = torch.stack([ct*d[:, 0] + st*d[:, 1], -st*d[:, 0] + ct*d[:, 1]], 1)                 # into the camera ground frame
    k_ = torch.exp(LK[ti]); Gk = torch.stack([G_[:, 0], G_[:, 1]*k_], 1)                    # range = f_t L cosE / luff_px: focal is free per frame
    r_obs = WO[:, None]*(Gk - pc)/torch.stack([torch.full_like(SZ, 0.5), SZ*k_], 1); r_obs = torch.sign(r_obs)*torch.sqrt(2*(torch.sqrt(1 + r_obs**2) - 1) + 1e-12)   # soft-L1: one bad mast length cannot drag the frame
    r_cv = W_CV*(P[:, 2:] - 2*P[:, 1:-1] + P[:, :-2])
    vel = (P[:, 1:] - P[:, :-1])/DT; m_ = ti < T - 1; vv = vel[ki[m_], ti[m_]]; sp = vv.norm(dim=-1).clamp(min=1e-6)
    hw = torch.stack([ct[m_]*FG[m_, 0] - st[m_]*FG[m_, 1], st[m_]*FG[m_, 0] + ct[m_]*FG[m_, 1]], 1)   # heading back in the world frame
    U_ = torch.nn.functional.softplus(UB)[ki[m_]]
    r_hd = W_HD*(vv - U_[:, None]*hw)
    if ROBUST_HD: n_ = r_hd.norm(dim=1, keepdim=True); r_hd = r_hd/n_.clamp(min=1e-9)*torch.sqrt(2*(torch.sqrt(1 + n_**2) - 1) + 1e-12)   # soft-L1: a wrong heading costs linearly, not quadratically                                                     # boats sail forward along the solved heading at a constant per-track speed (not gated on speed: "stopped" is no escape)
    r_dv = W_DV*(C[2:] - 2*C[1:-1] + C[:-2]); r_dth = W_DTH*(TH[2:] - 2*TH[1:-1] + TH[:-2])
    spd_all = vel.norm(dim=-1); sv = torch.tensor(seen[:, :-1]); n_t = sv.sum(0).clamp(min=1); mean_t = (spd_all*sv).sum(0)/n_t
    r_sd = W_SD*((spd_all - mean_t[None])*sv)[:, sv.sum(0) >= 2]                            # fleet: boats move at similar speeds
    dk = LK[1:] - LK[:-1] - STEP; r_k = W_K*dk   # smooth focal, except the measured zoom step (focal ratio = common apparent-size ratio)
    r_k0 = torch.cat([W_K0*LK, W_U*(torch.nn.functional.softplus(UB) - U0)])   # focal ~ default (very weak); per-track speed ~ nominal
    return sum((x**2).sum() for x in (r_obs, r_cv, r_hd, r_dv, r_dth, r_sd, r_k, r_k0))
opt = torch.optim.LBFGS([P, Cn, THn, LK, UB], lr=1.0, max_iter=500, line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)
def closure():
    opt.zero_grad(); L_ = loss_fn(); L_.backward(); return L_
for _ in range(8): opt.step(closure)
C, TH = parts(); p = P.detach().numpy(); c = C.detach().numpy(); th = TH.detach().numpy()
vel = (p[:, 1:] - p[:, :-1])/DT; spd = np.linalg.norm(vel, axis=-1)
print(f"{len(obs)} boat-frames, {B} tracks, {T} frames; focal assumed {FOC:.0f} px; boat range from the camera median {np.median([o['g'][1] for o in obs]):.0f} m")
print(f"drone: moved {np.linalg.norm(c[-1] - c[0]):.1f} m, panned {np.degrees(th[-1] - th[0]):+.1f} deg over {T*DT:.0f} s")
hdv = []
for o in obs:
    k, t = bi[o["b"]], o["t"]
    if t < T - 1 and spd[k, t] > 0.5:
        hw = np.array([np.cos(th[t])*o["fg"][0] - np.sin(th[t])*o["fg"][1], np.sin(th[t])*o["fg"][0] + np.cos(th[t])*o["fg"][1]])
        hdv.append(np.degrees(np.arccos(np.clip(np.dot(vel[k, t]/spd[k, t], hw), -1, 1))))
long_ = [k for k in range(B) if seen[k].sum() >= 100]
print(f"long tracks: speed median {np.median(spd[long_][seen[long_][:, :-1]]):.2f} m/s ({np.median(spd[long_][seen[long_][:, :-1]])*1.944:.1f} kn); frame-to-frame speed change median {np.median(np.abs(np.diff(spd[long_], axis=1))):.2f} m/s; heading vs direction of travel median {np.median(hdv):.0f} deg, within 30 deg {np.mean(np.array(hdv) < 30):.2f}")
print("per-track speed (m/s): " + " ".join(f"{b_}:{u_:.2f}" for b_, u_ in zip(boats, torch.nn.functional.softplus(UB).detach().numpy())))
lk = LK.detach().numpy(); dl = np.diff(lk); big = np.argsort(-np.abs(dl))[:3]
print("largest focal steps: " + ", ".join(f"{(j + 1)*DT:.1f} s ({np.exp(dl[j]) - 1:+.0%})" for j in big))
print("drone path every 10 s (m, deg):", " ".join(f"({c[t,0]:.0f},{c[t,1]:.0f},{np.degrees(th[t]):.0f})" for t in range(0, T, 20)))
print(f"focal per frame: {np.exp(lk.min())*FOC:.0f} .. {np.exp(lk.max())*FOC:.0f} px (median {np.exp(np.median(lk))*FOC:.0f}); fleet speed spread per frame (std) median {np.median([np.std(spd[seen[:, t] & seen[:, t + 1], t]) for t in range(T - 1) if (seen[:, t] & seen[:, t + 1]).sum() >= 2]):.2f} m/s")
# heading prior for the next joint solve: each solved boat-frame's direction of travel in its camera ground frame
hp = {}
for o, r in zip(obs, res):
    k, t = bi[o["b"]], o["t"]; vv = vel[k, min(t, T - 2)]; sp_ = np.linalg.norm(vv)
    if sp_ > 0.3: c_, s_ = np.cos(-th[t]), np.sin(-th[t]); hp[int(r["c"])] = np.array([c_*vv[0] - s_*vv[1], s_*vv[0] + c_*vv[1]])/sp_
pickle.dump(hp, open(f"{OUTP}_heading_prior.pkl", "wb")); print(f"heading prior written for {len(hp)} boat-frames")
pickle.dump(dict(p=p, c=c, th=th, lk=lk, boats=boats, seen=seen, dt=DT, t0=TMIN), open(f"{OUTP}.pkl", "wb"))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(19, 6.5)); cm = plt.get_cmap("tab10")
for k, b in enumerate(boats):
    ts = np.nonzero(seen[k])[0]
    if len(ts) < 20: continue
    col = cm(k % 10); ax[0].plot(p[k, ts[0]:ts[-1] + 1, 0], p[k, ts[0]:ts[-1] + 1, 1], "-", color=col, lw=1.6, label=f"track {b} ({len(ts)} frames)")
    for t in ts[::10]:
        o = [o_ for o_ in obs if o_["t"] == t and o_["b"] == b][0]; hw = np.array([np.cos(th[t])*o["fg"][0] - np.sin(th[t])*o["fg"][1], np.sin(th[t])*o["fg"][0] + np.cos(th[t])*o["fg"][1]])
        ax[0].arrow(p[k, t, 0], p[k, t, 1], *(hw*4), color=col, width=0.2, head_width=1.3, alpha=0.8)
    tt = np.arange(ts[0], min(ts[-1], T - 2) + 1); ax[1].plot(tt*DT, spd[k, tt]*1.944, "-", color=col)
ax[0].set_aspect("equal"); ax[0].set_title("boats on the water, drone motion removed; arrows = solved heading every 5 s"); ax[0].legend(fontsize=7); ax[0].set_xlabel("m"); ax[0].set_ylabel("m")
ax[1].set_title("boat speed (knots)"); ax[1].set_xlabel("s")
ax[2].plot(c[:, 0], c[:, 1], "k-"); ax[2].plot(*c[0], "go"); ax[2].set_aspect("equal"); ax[2].set_title(f"drone ground track (start = green); panned {np.degrees(th[-1] - th[0]):+.0f} deg")
fig.tight_layout(); fig.savefig(f"{OUTP}.png", dpi=100); print("wrote", f"{OUTP}.png")
