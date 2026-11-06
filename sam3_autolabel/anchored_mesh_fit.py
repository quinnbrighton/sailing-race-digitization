"""Mesh fit anchored to the DINO mainsail layout (rig pinned), DINO regions as observations and validation.
Per pinned view (main_layout_v3 camera): rig points in crop224 px -- masthead, gooseneck, boom clew (layout projected)
and jib tack (DINO keypoint G100, else the fitted tack) -> keypoint priors on mesh mast_top / gooseneck / main_clew /
jib_tack. Observations: boat = decoder mask; obs_hull = DINO hull region (hull-crop mask warped back), obs_sail =
boat minus the dilated hull region. Seed: grid over yaw x elev x boom side, scale/translation from mast_top +
gooseneck alignment, scored on all four rig points; then FM.fit_seeded with the priors.
Validation: mesh mainsail / jib vs the DINO main/jib split (sail_split_dino.pkl) where it exists; heading consistency."""
import argparse, os, pickle, numpy as np, cv2
import fit_mesh_to_mask as FM, keypoints as KP
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=120); ap.add_argument("--w", type=float, default=0.12); ap.add_argument("--out", required=True); ap.add_argument("--regions", type=float, default=0.0, help="weight per region-centroid prior (0 = off)")
ap.add_argument("--main-kp", type=float, default=0.0, help="weight per mainsail keypoint prior (DINO grid keypoints mapped to the mesh main by hoist/chord fractions)")
ap.add_argument("--cls", default="c420", choices=("c420", "cfj"), help="mesh class to fit with")
ap.add_argument("--only-class", type=int, default=-9, help="fit only crops of this class (crops224_class.npy: 0 FJ, 1 420)")
ap.add_argument("--max-spread", type=float, default=9.0, help="only regions whose mesh placement spread (m) is below this")
ap.add_argument("--tracks", type=int, default=0, help="pick whole tracks (views of tracks with >= 3 pinned views) instead of random views"); a = ap.parse_args()
H = "/path/to/workspace/harvest_run"; R = 224
FM.set_class(a.cls); keys, names, _ = KP.candidates(FM.V0, FM.G, FM.AXR); kp = {n: k for n, k in zip(names, keys)}
mlo, mhi = FM.G["mainsail"]; a0 = np.asarray(FM.AXR["mainsail"][0]); dm = np.asarray(FM.AXR["mainsail"][1]) - a0; dm /= np.linalg.norm(dm)
qm = FM.V0[mlo:mhi] + FM.CTR - a0; alm = qm @ dm; pem = np.linalg.norm(qm - np.outer(alm, dm), axis=1); luff = pem < pem.min() + 0.12*(pem.max() - pem.min())
zg = float((FM.V0[mlo:mhi][luff])[np.argmin(alm[luff]), 2]); zb = float(FM.V0[kp["mast_base"][0], 2]); ztp = float(FM.V0[kp["mast_top"][0], 2])
kp["gooseneck"] = (kp["mast_base"][0], kp["mast_top"][0], float(np.clip((zg - zb)/(ztp - zb), 0, 1)))
zh = float((FM.V0[mlo:mhi][luff])[np.argmax(alm[luff]), 2])                     # mainsail head height (DINO's top point)
kp["main_head_mast"] = (kp["mast_base"][0], kp["mast_top"][0], float(np.clip((zh - zb)/(ztp - zb), 0, 1)))
# mesh mainsail vertices in sail fractions: hoist h (0 boom .. 1 head), chord c (0 luff .. 1 leech at that height)
al_t, al_h = alm[luff].min(), alm[luff].max(); hm_ = (alm - al_t)/(al_h - al_t)
cm_ = np.zeros_like(pem)
for b0 in np.linspace(0, 1, 21):
    sel = np.abs(hm_ - b0) <= 0.03
    if sel.any(): cm_[sel] = pem[sel]/max(pem[sel].max(), 1e-6)
M = np.load(f"{H}/main_layout_v3.npz"); rv, ls, tt, flip, crops = M["rv"], M["ls"], M["tt"], M["flip"], M["crops"]
Bm = np.load(f"{H}/boom.npz"); goose, clew = Bm["goose"], Bm["clew"]; Ht = np.load(f"{H}/heading_tack.npz"); hc = {int(c): n for n, c in enumerate(Ht["crops"])}
SF = {r["c"]: r for r in pickle.load(open(f"{H}/silhouette_fit.pkl", "rb"))}
BMk = np.load(f"{H}/crops224_masks_dec.npy", mmap_mode="r"); CT = np.load(f"{H}/crops_hull224_T.npy"); HM = np.load(f"{H}/crops_hull224_masks.npy", mmap_mode="r")
G_ = np.load(f"{H}/landmarks_sail_grid.npz"); gidx = {int(c): n for n, c in enumerate(G_["crops"])}
SPL = pickle.load(open(f"{H}/sail_split_dino.pkl", "rb"))
A = np.load(f"{H}/landmarks_tracks.npz"); tr = {int(c): (int(t), int(f)) for c, t, f in zip(A["crops"], A["track"], A["frame"])}
def proj(f_, P3):
    R2 = cv2.Rodrigues(rv[f_])[0][:2]; fl = -1.0 if flip[f_] else 1.0
    return (np.exp(ls[f_])*(R2 @ (np.atleast_2d(P3)*np.array([1, fl, 1])).T)).T + tt[f_]
def kp_uv(p, blend):
    u, v = FM._project(p); a_, b_, t_ = blend; return np.array([u[a_]*(1-t_) + u[b_]*t_, v[a_]*(1-t_) + v[b_]*t_])
CLS_ = np.load(f"{H}/crops224_class.npy")
views = [f_ for f_ in range(len(crops)) if int(crops[f_]) in SF and (a.only_class == -9 or CLS_[int(crops[f_])] == a.only_class)]; rng = np.random.default_rng(0)
if a.tracks:
    bytr = {}
    for f_ in views: bytr.setdefault(tr.get(int(crops[f_]), (0, 0))[0], []).append(f_)
    tl = [t for t, v_ in bytr.items() if len(v_) >= 3]; rng.shuffle(tl); views = [f_ for t in tl[:a.tracks] for f_ in bytr[t]]
else: views = list(rng.choice(views, min(a.n, len(views)), replace=False))
RCAN = pickle.load(open(f"{H}/region_canon.pkl", "rb")) if a.regions > 0 else {}
MKP = []
if a.main_kp > 0 and os.path.exists(f"{H}/main_kp_canon.pkl"):                 # data-driven mapping (main_kp_canon.py)
    MKP = [(k, v[0]) for k, v in pickle.load(open(f"{H}/main_kp_canon.pkl", "rb")).items()]
    print(f"main keypoint priors: {len(MKP)} keypoints with data-driven mesh vertices", flush=True)
elif a.main_kp > 0:                                                              # grid main keypoints -> mesh main vertices
    uw = G_["uw"]; ug = abs(float(goose[2])); cw_, cu_ = float(clew @ np.array([1, 0, 0])*0 + np.hypot(*clew[:2])), abs(float(clew[2]))
    for k in range(len(uw)):
        u_, w_ = uw[k]
        if w_ < -0.03 or u_ > ug + 0.05: continue                              # jib side or below the boom: not mainsail
        h_ = np.clip(1 - u_/ug, 0, 1); lw = max(cw_*min(u_/cu_, 1.0), 1e-3); c_ = np.clip(w_/lw, 0, 1)
        vi = mlo + int(np.argmin((hm_ - h_)**2 + (0.5*(cm_ - c_))**2)); MKP.append((k, vi))
    print(f"main keypoint priors: {len(MKP)} grid keypoints mapped to mesh mainsail vertices", flush=True)
if RCAN:
    import part_region_assign as PRA; RCEN = PRA.centroids([int(crops[f_]) for f_ in views])
print(f"{len(views)} views; region priors {'on, w=' + str(a.regions) if RCAN else 'off'}", flush=True)
out = []
for f_ in views:
    c = int(crops[f_]); boat = np.unpackbits(BMk[c])[:R*R].reshape(R, R).astype(bool)
    hm = cv2.warpAffine(np.unpackbits(HM[c])[:R*R].reshape(R, R).astype(np.uint8), cv2.invertAffineTransform(CT[c].astype(np.float64)), (R, R), flags=cv2.INTER_NEAREST).astype(bool)
    oh = hm & boat; os_ = boat & ~cv2.dilate(hm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if oh.sum() < 40 or os_.sum() < 200: continue
    obs = {"main_head_mast": proj(f_, np.zeros(3))[0], "gooseneck": proj(f_, goose)[0], "main_clew": proj(f_, clew)[0]}
    jt = G_["D"][gidx[c], 100] if c in gidx else np.array([np.nan, np.nan])
    if np.isnan(jt[0]): ph = Ht["phi"][hc[c]]; jt = proj(f_, np.array([Ht["rt"]*np.cos(ph), Ht["rt"]*np.sin(ph), Ht["zt"]]))[0]
    obs["jib_tack"] = jt
    boom_deg = 180 - np.degrees(abs((SF[c]["phi"] + np.pi) % (2*np.pi) - np.pi))
    best = (1e9, None)
    for yaw in np.radians(np.arange(0, 360, 15)):
        for elev in np.radians((6, 12, 20)):
            for sgn in (1, -1):
                p = np.array([yaw, elev, 0.0, 0.0, 1.0, 0.0, 0.0, sgn*np.radians(max(boom_deg, 3)), 0.0, 0.0])
                m1, m2 = kp_uv(p, kp["main_head_mast"]), kp_uv(p, kp["gooseneck"]); d_mesh = m2 - m1; d_obs = obs["gooseneck"] - obs["main_head_mast"]
                s_ = np.linalg.norm(d_obs)/max(np.linalg.norm(d_mesh), 1e-6); p[4] = s_
                m1 = kp_uv(p, kp["main_head_mast"]); p[5], p[6] = obs["main_head_mast"] - m1
                e = sum(np.linalg.norm(kp_uv(p, kp[k]) - obs[k]) for k in obs)
                if e < best[0]: best = (e, p.copy())
    p0 = best[1]; pri = [(kp[k], tuple(obs[k]), a.w) for k in obs]
    if MKP and c in gidx:
        for k, vi in MKP:
            d_ = G_["D"][gidx[c], k]
            if not np.isnan(d_[0]): pri.append(((vi, vi, 0.0), tuple(d_), a.main_kp))
    if RCAN:
        for rid, (cu, cv, nt) in RCEN.get(c, {}).items():
            if rid in RCAN and RCAN[rid]["spread"] < a.max_spread: pri.append(((RCAN[rid]["vertex"], RCAN[rid]["vertex"], 0.0), (cu, cv), a.regions))
    p, sc = FM.fit_seeded(boat, p0, obs_hull=oh, obs_sail=os_, obs_any=boat, kp_priors=pri, tip_cap=10.0)
    parts = FM.silhouette_parts(p, (R, R), exact=True, split=True); parts0 = FM.silhouette_parts(p0, (R, R), exact=True, split=True)
    kerr = {k: float(np.linalg.norm(kp_uv(p, kp[k]) - obs[k])) for k in obs}
    r = dict(c=c, f=f_, p=p, p0=p0, seed_err=best[0], hull_iou=FM.iou(parts["hull"], oh), sail_iou=FM.iou(parts["sail"], os_), boat_iou=FM.iou(parts["hull"] | parts["sail"], boat),
             hull_iou0=FM.iou(parts0["hull"], oh), kerr=kerr, tr=tr.get(c, (0, 0)))
    if c in SPL:                                                               # validation against the DINO main/jib split
        sm = np.unpackbits(SPL[c]["main"])[:R*R].reshape(R, R).astype(bool); sj = np.unpackbits(SPL[c]["jib"])[:R*R].reshape(R, R).astype(bool)
        r["main_iou_dino"] = FM.iou(parts["mainsail"], sm); r["jib_iou_dino"] = FM.iou(parts["jib"], sj)
    bowv = FM._rot(p[0], p[1], p[2], p[3]) @ np.array([-1.0, 0, 0]); r["yaw_cam"] = float(np.degrees(np.arctan2(bowv[0], bowv[2])))
    out.append(r)
    if len(out) % 20 == 0: print(f"  {len(out)} fitted", flush=True)
pickle.dump(out, open(a.out, "wb"))
g = lambda k: np.array([r[k] for r in out if k in r])
print(f"{len(out)} views: hull IoU (vs DINO hull region) seed {np.median(g('hull_iou0')):.3f} -> fit {np.median(g('hull_iou')):.3f}; sail IoU {np.median(g('sail_iou')):.3f}; whole-boat IoU {np.median(g('boat_iou')):.3f}")
print("rig keypoint error after the fit (px, median): " + "  ".join(f"{k} {np.median([r['kerr'][k] for r in out]):.1f}" for k in out[0]['kerr']))
if MKP:
    me = []
    for r in out:
        if r["c"] not in gidx: continue
        for k, vi in MKP:
            d_ = G_["D"][gidx[r["c"]], k]
            if not np.isnan(d_[0]): me.append(np.linalg.norm(kp_uv(r["p"], (vi, vi, 0.0)) - d_))
    print(f"mainsail keypoint error after the fit: median {np.median(me):.1f} px over {len(me)} keypoint observations")
if len(g("main_iou_dino")): print(f"validation vs DINO main/jib split ({len(g('main_iou_dino'))} views): mesh mainsail IoU {np.median(g('main_iou_dino')):.3f}, mesh jib IoU {np.median(g('jib_iou_dino')):.3f}")
rs = sorted(out, key=lambda r: r["tr"]); d = [abs((x["yaw_cam"]-y["yaw_cam"]+180) % 360 - 180) for x, y in zip(rs[:-1], rs[1:]) if x["tr"][0] == y["tr"][0]]
yv = g("yaw_cam"); rp = rng.permutation(len(yv)); print(f"mesh heading: change between consecutive frames of a track {np.median(d) if d else float('nan'):.1f} deg ({len(d)} pairs) vs random {np.median(np.abs((yv - yv[rp] + 180) % 360 - 180)):.1f} deg")
# figure
X = np.load(f"{H}/crops224.npy", mmap_mode="r"); T = 260; tiles = []
for r in sorted(out, key=lambda r: rng.random())[:10]:
    im = cv2.resize(np.ascontiguousarray(X[r["c"]]), (T, T)); parts = FM.silhouette_parts(r["p"], (R, R), exact=True, split=True)
    for key, col in (("hull", (0, 255, 0)), ("mainsail", (255, 160, 60)), ("jib", (230, 80, 230))):
        cn, _ = cv2.findContours(cv2.resize(parts[key].astype(np.uint8), (T, T), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cn, -1, col, 2)
    u, v = FM.project_points(r["p"], np.array([FM.V0[kp["bow"][0]], FM.V0[kp["stern"][0]]])); cv2.arrowedLine(im, (int(u[0]*T/R), int(v[0]*T/R)), (int(u[1]*T/R), int(v[1]*T/R)), (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.12)
    cv2.putText(im, f"hull {r['hull_iou']:.2f} sail {r['sail_iou']:.2f}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA); tiles.append(im)
gg = np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:10])]); hd = np.full((22, gg.shape[1], 3), 255, np.uint8)
cv2.putText(hd, "mesh fit anchored to the DINO rig: green hull, blue mainsail, magenta jib; yellow = bow -> stern of the fitted mesh", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
cv2.imwrite(a.out.replace(".pkl", ".png"), np.vstack([hd, gg])); print("wrote")
