"""Mainsail layout from DINO keypoints across all views, and per-view cameras pinned to it.
Points: main keypoints (head/masthead L0, luff L2 L7 L10 on the mast, leech/body/foot L1 L3-L6 L8 L9 L11-L14) from the
side-view and bow/stern-view sets (same prototypes). Shared 3D main (sail frame), scaled-orthographic camera per view,
mirror-matched views see the reflected sail (camber flip). Soft: luff points on one straight line (the mast).
Gauge: head at the origin, mast along -z, luff length (head -> L10) = 1. Layout = points in the best-fit sail plane
(u down the luff, w across); camber = distance from that plane. Per view: mast direction in the image (roll),
elevation of the view over the mast-normal plane, and how face-on the sail is (|cos| between view and sail normal)."""
import numpy as np, torch, cv2
dev = "cuda"; torch.manual_seed(0); H = __import__("os").environ.get("HARVEST_DIR", "/path/to/workspace/harvest_run")
import sys
V2 = len(sys.argv) > 1 and sys.argv[1] == "v2"
CLS_ONLY = int(sys.argv[2]) if len(sys.argv) > 2 else -9
CFLIP = len(sys.argv) > 3 and sys.argv[3] == "camberflip"
WARP = len(sys.argv) > 3 and sys.argv[3] == "warp"
TOPW = len(sys.argv) > 3 and sys.argv[3] == "topw"   # head-weighted: fit the top of the sail tightly, weak prior at the foot/boom
LUFW = len(sys.argv) > 3 and sys.argv[3] in ("warp", "lufw", "bimodal", "topw")
BIMODAL = len(sys.argv) > 3 and sys.argv[3] == "bimodal"
SUBSET = sys.argv[4] if len(sys.argv) > 4 else ""                                  # npy of crop ids to restrict to (one layout mode)                           # two layout shapes, each view assigned to the better one                       # luff/tack weighting (camera pinned by the luff)                                 # per-view chordwise warp (twist + camber scale), luff/tack weighted                         # per-view camber sign (sail face seen)                       # 0 FJ, 1 420 (crops224_class.npy)
if V2:
    Zv = np.load(f"{H}/main_points_v2.npz"); D = Zv["D"]; flip = Zv["flip"]; crops = Zv["crops"]; LUFF = [int(q) for q in Zv["luff"]]; MAIN = list(range(D.shape[1]))
    src = np.zeros(len(D)); HR = np.load(f"{H}/crops224_hullratio.npy")[crops]; REF = 3      # REF = L10, the lower mast point
    ok = ~np.isnan(D[:, [0, REF], 0]).any(1) & (np.sum(~np.isnan(D[..., 0]), 1) >= 8)
    if CLS_ONLY != -9: ok &= np.load(f"{H}/crops224_class.npy")[crops] == CLS_ONLY
    if SUBSET: ok &= np.isin(crops, np.load(SUBSET))
else:
  A = np.load(f"{H}/landmarks_tracks.npz"); B = np.load(f"{H}/landmarks_tracks_bs.npz")
  MAIN = list(range(0, 15)); LUFF = [0, 2, 7, 10]; REF = 10
  D = np.concatenate([A["D"][:, MAIN], B["D"][:, MAIN]]); flip = np.concatenate([A["flip"], B["flip"]]); crops = np.concatenate([A["crops"], B["crops"]])
  src = np.r_[np.zeros(len(A["D"])), np.ones(len(B["D"]))]; HR = np.load(f"{H}/crops224_hullratio.npy")[crops]
  ok = ~np.isnan(D[:, [0, 10], 0]).any(1) & (np.sum(~np.isnan(D[..., 0]), 1) >= 6)
D, flip, crops, src, HR = D[ok], flip[ok], crops[ok], src[ok], HR[ok]; Fn, K = D.shape[:2]
lufflen = np.hypot(*(D[:, REF] - D[:, 0]).T)
print(f"{Fn} views with head + lower luff + 6 main points (side set {int((src==0).sum())}, bow/stern set {int((src==1).sum())}; mirror {flip.mean():.2f})")
Y = torch.tensor(np.nan_to_num(D), device=dev, dtype=torch.float32); obs = torch.tensor(~np.isnan(D[..., 0]), device=dev)
sc = torch.tensor(lufflen, device=dev, dtype=torch.float32); fl = torch.tensor(np.where(flip, -1.0, 1.0), device=dev, dtype=torch.float32)
# init: side-view mean layout (image coords relative to head, scaled by luff length, rotated so the luff points down)
S0 = np.zeros((K, 3)); side = src == 0
for q in range(K):
    u_ = D[side, REF] - D[side, 0]; u_ = u_/np.linalg.norm(u_, axis=1, keepdims=True); n_ = np.stack([-u_[:, 1], u_[:, 0]], 1)
    rel = (D[side, q] - D[side, 0])/lufflen[side][:, None]; a_ = np.nanmedian(np.sum(rel*u_, 1)); b_ = np.nanmedian(np.sum(rel*n_, 1))
    S0[q] = [b_, 0.0, -a_] if not np.isnan(a_) else [0.1, 0, -0.5]
S0[0] = [0, 0, 0]; S0[REF, 0] = 0; S0[REF, 2] = -1
import os as _os
FIX_S = _os.environ.get("FIX_S", "")
if FIX_S: S0 = np.load(FIX_S)["S"][:K].astype(np.float64); print(f"FIXED sail shape from {FIX_S}: only per-view poses are solved", flush=True)
rv0, ls0, t0 = [], [], []
for f_ in range(Fn):
    o = ~np.isnan(D[f_, :, 0]); X3 = S0[o].copy(); X3[:, 1] *= fl[f_].item(); x = D[f_, o]
    A_ = np.linalg.lstsq(X3 - X3.mean(0), x - x.mean(0), rcond=None)[0].T; U_, sv, Vt_ = np.linalg.svd(A_, full_matrices=False); R2 = U_ @ Vt_
    R3 = np.vstack([R2, np.cross(R2[0], R2[1])]); rv0.append(cv2.Rodrigues(R3)[0].ravel()); ls0.append(np.log(lufflen[f_])); t0.append(x.mean(0) - lufflen[f_]*R2 @ X3.mean(0))
P_ = lambda z: torch.nn.Parameter(torch.tensor(np.array(z), device=dev, dtype=torch.float32))
Sp, rv, ls, tt = P_(S0), P_(rv0), P_(ls0), P_(t0)
def Rmat(r):
    th = r.norm(dim=-1, keepdim=True).clamp(min=1e-8); k_ = r/th; Kx = torch.zeros(len(r), 3, 3, device=dev)
    Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 0], Kx[:, 1, 2], Kx[:, 2, 0], Kx[:, 2, 1] = -k_[:, 2], k_[:, 1], k_[:, 2], -k_[:, 0], -k_[:, 1], k_[:, 0]
    st, ct = torch.sin(th)[..., None], torch.cos(th)[..., None]; return torch.eye(3, device=dev)[None] + st*Kx + (1-ct)*(Kx @ Kx)
zc = torch.ones(Fn, device=dev)                                                 # camber sign per view
mode = torch.zeros(Fn, dtype=torch.long, device=dev); Sp2 = None
tw = torch.nn.Parameter(torch.zeros(Fn, device=dev)); csc = torch.nn.Parameter(torch.zeros(Fn, device=dev))   # twist (rad per luff length above the boom), log camber scale
def camber_normal():
    S_ = Sp.detach(); b_ = S_[[q for q in MAIN if q not in LUFF]]; ang_ = torch.atan2(b_[:, 1].median(), b_[:, 0].median())
    return torch.stack([-torch.sin(ang_), torch.cos(ang_), torch.zeros((), device=dev)])
def project(zv=None, md=None):
    zv = zc if zv is None else zv; md = mode if md is None else md; en = camber_normal()
    Sb = Sp[None].expand(Fn, -1, -1) if Sp2 is None else torch.where((md == 1)[:, None, None], Sp2[None].expand(Fn, -1, -1), Sp[None].expand(Fn, -1, -1))
    cn = (Sb @ en)[..., None]*en[None, None, :]                                    # camber component per point
    Sv = Sb - (1 - zv)[:, None, None]*cn                                    # z = -1 reflects the camber (other face of the sail)
    if WARP:   # chordwise warp: luff points sit on the mast axis (x = y = 0) so neither term moves them
        Sv = Sv + (torch.exp(csc) - 1)[:, None, None]*cn*zv[:, None, None]
        zb = Sp[REF, 2].detach(); ang = tw[:, None]*(Sv[..., 2] - zb).clamp(min=0)
        c_, s_ = torch.cos(ang), torch.sin(ang); x_, y_ = Sv[..., 0], Sv[..., 1]
        Sv = torch.stack([c_*x_ - s_*y_, s_*x_ + c_*y_, Sv[..., 2]], -1)
    Sv = torch.cat([Sv[..., :1], Sv[..., 1:2]*fl[:, None, None], Sv[..., 2:]], -1)
    return torch.exp(ls)[:, None, None]*torch.einsum("fij,fkj->fki", Rmat(rv)[:, :2], Sv) + tt[:, None, :]
if FIX_S: Sp.requires_grad_(False)
opt = torch.optim.Adam(([] if FIX_S else [Sp]) + [rv, ls, tt] + ([tw, csc] if WARP else []), lr=0.01); lid = torch.tensor(LUFF, device=dev)
wq = torch.ones(K, device=dev)
if LUFW:
    zz = torch.tensor(S0[:, 2], device=dev); low_luff = sorted(LUFF, key=lambda q: S0[q, 2])[:3]
    for q in LUFF: wq[q] = 4.0
    for q in low_luff: wq[q] = 6.0
    wq[(zz < S0[REF, 2] - 0.35) & torch.tensor([q not in LUFF for q in range(K)], device=dev)] = 0.3
    if TOPW:   # height fraction: 1 at the head (z = 0), 0 at the foot (z = REF - 0.5)
        hf = ((zz - (S0[REF, 2] - 0.5))/(0.0 - (S0[REF, 2] - 0.5))).clamp(0, 1); isl = torch.tensor([q in LUFF for q in range(K)], device=dev)
        wq = torch.where(isl, 2.0 + 6.0*hf, 0.5 + 1.5*hf)
        wq[(zz < S0[REF, 2] - 0.35) & ~isl] = 0.2
        print(f"head-weighted fit: luff weight {float(wq[isl].min()):.1f}-{float(wq[isl].max()):.1f}, body {float(wq[~isl].min()):.1f}-{float(wq[~isl].max()):.1f}", flush=True)
for step in range(5000):
    r = (project() - Y).norm(dim=-1)/sc[:, None]; rep = (torch.where(r < 0.03, 0.5*r**2/0.03, r - 0.015)*obs*wq[None]).sum()/(obs*wq[None]).sum()
    lp = Sp[lid]; d_ = lp[:, :2]                                                # luff on the mast line x = y = 0 (mast = z axis)
    if Sp2 is not None: pri_b = (Sp2[lid][:, :2]**2).sum()*20 + (Sp2[0]**2).sum()*100 + ((Sp2[LUFF] - Sp[LUFF])**2).sum()*50    # same luff in both modes
    else: pri_b = 0
    pri = pri_b + (d_**2).sum()*20 + (Sp[0]**2).sum()*100 + (Sp[REF, 2] + 1)**2*100 + ((tw**2).mean()*0.5 + (csc**2).mean()*0.5 if WARP else 0)
    loss = rep + pri; opt.zero_grad(); loss.backward(); opt.step()
    if BIMODAL and step == 800:
        with torch.no_grad(): en0 = camber_normal()
        Sp2 = torch.nn.Parameter((Sp.detach() - 2*(Sp.detach() @ en0)[:, None]*en0[None]).clone()); opt.add_param_group({"params": [Sp2], "lr": 0.01})
    if BIMODAL and Sp2 is not None and step >= 1000 and step % 400 == 0:
        with torch.no_grad():
            e = []
            for mm in (0, 1):
                r_ = (project(md=torch.full((Fn,), mm, dtype=torch.long, device=dev)) - Y).norm(dim=-1)/sc[:, None]; e.append((torch.where(r_ < 0.03, 0.5*r_**2/0.03, r_ - 0.015)*obs*wq[None]).sum(1))
            mode = (e[1] < e[0]).long()
    if CFLIP and step >= 1000 and step % 500 == 0:
        with torch.no_grad():
            e = []
            for zz in (1.0, -1.0):
                r_ = (project(torch.full((Fn,), zz, device=dev)) - Y).norm(dim=-1)/sc[:, None]; e.append((torch.where(r_ < 0.03, 0.5*r_**2/0.03, r_ - 0.015)*obs).sum(1))
            zc = torch.where(e[1] < e[0], -torch.ones_like(zc), torch.ones_like(zc))
    if BIMODAL and (step % 1000 == 0 or step == 4999): print(f"   mode 2 share {float(mode.float().mean()):.2f}", flush=True)
    if step % 1000 == 0 or step == 4999: print(f"step {step:5d} reprojection {float(rep):.5f} (luff lengths) prior {float(pri):.5f}" + (f"  camber flipped in {float((zc < 0).float().mean()):.2f} of views" if CFLIP else ""), flush=True)
with torch.no_grad(): r = torch.where(obs, (project() - Y).norm(dim=-1)/sc[:, None], torch.full(obs.shape, float("nan"), device=dev)).cpu().numpy()
S = Sp.detach().cpu().numpy()
# sail plane: through the mast (z axis) and the body points; layout coords u (down the luff), w (out from the luff), camber off-plane
body = [q for q in MAIN if q not in LUFF]; xy = S[body, :2]; ang = np.arctan2(np.median(xy[:, 1]), np.median(xy[:, 0]))
e_w = np.array([np.cos(ang), np.sin(ang), 0]); e_n = np.array([-np.sin(ang), np.cos(ang), 0])
u = -S[:, 2]; w = S @ e_w; cam = S @ e_n
print("\nmain layout (luff lengths; u = down the luff from the head, w = out from the mast, camber = off the sail plane) | reprojection")
for q in np.argsort(u): print(f"  L{q:<2d} {'luff' if q in LUFF else '    '}  u {u[q]:.3f}  w {w[q]:+.3f}  camber {cam[q]:+.3f}   {np.nanmedian(r[:, q]):.4f}  seen {np.mean(~np.isnan(r[:, q])):.2f}")
print(f"all: median reprojection {np.nanmedian(r):.4f} luff lengths;  luff points {np.nanmedian(r[:, LUFF]):.4f};  others {np.nanmedian(np.delete(r, LUFF, axis=1)):.4f}")
if WARP: print(f"per-view warp: twist median |{np.degrees(np.median(np.abs(tw.detach().cpu().numpy()))):.1f}| deg per luff length, camber scale 10-90% {np.exp(np.percentile(csc.detach().cpu().numpy(), 10)):.2f}-{np.exp(np.percentile(csc.detach().cpu().numpy(), 90)):.2f}")
Rm = Rmat(rv).detach().cpu().numpy(); n_world = e_n
roll = np.degrees(np.arctan2(Rm[:, 0, 2], Rm[:, 1, 2]))                       # image direction of the mast (+z world)
elev = np.degrees(np.arcsin(np.clip(np.abs(Rm[:, 2, 2]), 0, 1)))             # view elevation above the plane normal to the mast
face = np.abs(Rm[:, 2, :] @ n_world)                                          # 1 = sail seen face-on, 0 = edge-on
for lo, hi, nm in ((0.55, 0.9, "side (hull ratio 0.55+)"), (0.32, 0.55, "off-side/quartering"), (0.18, 0.32, "bow/stern-on")):
    s_ = (HR >= lo) & (HR < hi); print(f"  {nm:24s} n={s_.sum():4d}  sail face-on |cos| median {np.median(face[s_]):.2f}   view elevation median {np.median(elev[s_]):.0f} deg   mast tilt in image median {np.median(np.abs(roll[s_]-180*np.sign(roll[s_]))):.0f} deg")
np.savez(f"{H}/main_layout{'_v2' if V2 else ''}{('_cls%d' % CLS_ONLY) if CLS_ONLY != -9 else ''}{'_cf' if CFLIP else ''}{'_bimodal' if BIMODAL else ('_warp' if WARP else ('_topw' if TOPW else ('_lufw' if LUFW else '')))}{('_' + SUBSET.split('/')[-1].replace('_crops.npy', '')) if SUBSET else ''}.npz", S2=(Sp2.detach().cpu().numpy() if Sp2 is not None else np.zeros(0)), mode=mode.cpu().numpy(), tw=tw.detach().cpu().numpy(), csc=csc.detach().cpu().numpy(), zb=float(Sp[REF, 2].detach()), zc=zc.cpu().numpy(), S=S, u=u, w=w, camber=cam, rv=rv.detach().cpu().numpy(), ls=ls.detach().cpu().numpy(), tt=tt.detach().cpu().numpy(), crops=crops, flip=flip, face=face, elev=elev, roll=roll, hr=HR, resid=r)
# views: the flat layout + 8 crops (4 side, 4 bow/stern) with keypoints (white) vs layout reprojected (cross), mast line
T = 300; L_ = np.full((T, T, 3), 255, np.uint8); sx = T*0.8/max(np.abs(w).max()+0.05, 0.5)
cv2.putText(L_, "flat main layout (u down, w out)", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1)
cv2.line(L_, (30, 30), (30, int(30 + 1.0*(T-60))), (120, 120, 120), 1)
for q in range(K): p_ = (int(30 + w[q]*(T-60)), int(30 + u[q]*(T-60))); cv2.circle(L_, p_, 5, (0, 0, 255) if q in LUFF else (220, 120, 40), -1); cv2.putText(L_, str(q), (p_[0]+5, p_[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (20, 20, 20), 1)
X = np.load(f"{H}/crops224.npy", mmap_mode="r"); tiles = []; rng = np.random.default_rng(3)
with torch.no_grad(): pr = project().cpu().numpy()
pick = list(rng.choice(np.nonzero(HR >= 0.55)[0], 4, replace=False)) + list(rng.choice(np.nonzero(HR < 0.45)[0], 4, replace=False))
for f_ in pick:
    im = cv2.resize(np.ascontiguousarray(X[crops[f_]]), (T, T)); s_ = T/224
    for q in range(K):
        if not np.isnan(D[f_, q, 0]): cv2.circle(im, tuple((D[f_, q]*s_).astype(int)), 3, (255, 255, 255), -1)
        cv2.drawMarker(im, tuple((pr[f_, q]*s_).astype(int)), (0, 0, 255) if q in LUFF else (40, 200, 255), cv2.MARKER_CROSS, 9, 2)
    cv2.line(im, tuple((pr[f_, 0]*s_).astype(int)), tuple((pr[f_, REF]*s_).astype(int)), (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(im, f"face {face[f_]:.2f} elev {elev[f_]:.0f}{' mirror' if flip[f_] else ''}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA); tiles.append(im)
g = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]); top = np.hstack([L_, np.full((T, g.shape[1]-T, 3), 255, np.uint8)])
hd = np.full((22, g.shape[1], 3), 255, np.uint8); cv2.putText(hd, "mainsail layout from DINO keypoints (red = luff/mast points) | crops: white = keypoint, cross = layout reprojected; top row side views, bottom row bow/stern-on", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
cv2.imwrite(f"{H}/main_layout{'_v2' if V2 else ''}{('_cls%d' % CLS_ONLY) if CLS_ONLY != -9 else ''}{'_cf' if CFLIP else ''}{'_bimodal' if BIMODAL else ('_warp' if WARP else ('_topw' if TOPW else ('_lufw' if LUFW else '')))}{('_' + SUBSET.split('/')[-1].replace('_crops.npy', '')) if SUBSET else ''}.png", np.vstack([hd, top, g])); print("wrote")
