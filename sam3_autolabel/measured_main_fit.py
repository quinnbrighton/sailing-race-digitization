"""Mesh fit with the MEASURED mainsail, alternated with a global update of that mainsail shape (label-free).
Hull + jib = c420 mesh (FM._project, articulated by the boom angle); mainsail = the DINO 3D layout (main_layout_v3 S,
81 points) hung at the main head on the mesh mast, scaled by 3.5 m/luff-length, swung about the mast by the boom angle
(tm), camber to the clew side. Silhouette of the main = convex hull of its projected points.
Round: (1) per-view pose (yaw, elev, heel, pitch, scale, tx, ty, tm) by Nelder-Mead on IoU(hull, DINO hull) +
IoU(main+jib, DINO sail) + IoU(boat) - keypoint terms (each DINO main keypoint vs its own layout point; jib tack;
gooseneck); (2) shared main shape re-solved by least squares from every view's main keypoints (poses fixed, luff
points kept on the mast). Repeat until the global score stops improving."""
import argparse, pickle, numpy as np, cv2
from scipy.optimize import minimize
import fit_mesh_to_mask as FM, keypoints as KP
ap = argparse.ArgumentParser(); ap.add_argument("--rounds", type=int, default=4); ap.add_argument("--wkp", type=float, default=0.25); a = ap.parse_args()
H = "/path/to/workspace/harvest_run"; R = 224; FM.set_class("c420")
keys, names, _ = KP.candidates(FM.V0, FM.G, FM.AXR); kp = dict(zip(names, keys))
Lm = np.load(f"{H}/main_layout_v3.npz"); S = Lm["S"].copy(); Zv = np.load(f"{H}/main_points_v2.npz"); LUFF = set(int(q) for q in Zv["luff"]); pname = list(Zv["names"])
Bm = np.load(f"{H}/boom.npz"); UNIT = float(Bm["unit_m"]); goose = Bm["goose"]
body = [q for q in range(len(S)) if q not in LUFF]; ang = np.arctan2(np.median(S[body, 1]), np.median(S[body, 0]))
e_w = np.array([np.cos(ang), np.sin(ang), 0.0]); e_n = np.array([-np.sin(ang), np.cos(ang), 0.0])
def layout_coords(S_): return np.stack([S_ @ e_w, S_ @ e_n, S_[:, 2]], 1)          # (chord, camber, up) in luff lengths
LC = layout_coords(S)
# mesh mast frame (canonical, unarticulated): main head on the mast, up, aft, lateral
mb, mt = FM.V0[kp["mast_base"][0]], FM.V0[kp["mast_top"][0]]; up = (mt - mb)/np.linalg.norm(mt - mb)
mlo, mhi = FM.G["mainsail"]; zh = FM.V0[mlo:mhi][:, 2].max(); head = mb + up*(zh - mb[2])/max(up[2], 1e-6)
aft = np.array([1.0, 0, 0]) - up*up[0]; aft /= np.linalg.norm(aft); lat = np.cross(up, aft)
def main3d(LC_, tm):
    c, s_ = np.cos(tm), np.sin(tm); af = c*aft + s_*lat; la = -s_*aft + c*lat; cs = 1.0 if tm >= 0 else -1.0
    return head[None] + UNIT*(LC_[:, 0:1]*af[None] + cs*LC_[:, 1:2]*la[None] + LC_[:, 2:3]*up[None])
# observations
v5 = {r["c"]: r for r in pickle.load(open(f"{H}/amf_v5_tracks.pkl", "rb"))}
BMk = np.load(f"{H}/crops224_masks_dec.npy", mmap_mode="r"); CT = np.load(f"{H}/crops_hull224_T.npy"); HM = np.load(f"{H}/crops_hull224_masks.npy", mmap_mode="r")
G_ = np.load(f"{H}/landmarks_sail_grid.npz"); GD = G_["D"]; gidx = {int(c): n for n, c in enumerate(G_["crops"])}   # load once: npz entries re-read on every access
A = np.load(f"{H}/landmarks_tracks.npz"); tr = {int(c): (int(t), int(f)) for c, t, f in zip(A["crops"], A["track"], A["frame"])}
gk = {q: int(pname[q][1:]) for q in range(len(pname)) if pname[q].startswith("G")}  # layout point -> grid keypoint id
views = []
for c, r in v5.items():
    boat = np.unpackbits(BMk[c])[:R*R].reshape(R, R).astype(bool)
    hm = cv2.warpAffine(np.unpackbits(HM[c])[:R*R].reshape(R, R).astype(np.uint8), cv2.invertAffineTransform(CT[c].astype(np.float64)), (R, R), flags=cv2.INTER_NEAREST).astype(bool)
    oh = hm & boat; os_ = boat & ~cv2.dilate(hm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    obs = {q: GD[gidx[c], k] for q, k in gk.items() if c in gidx and not np.isnan(GD[gidx[c], k, 0])}
    jt = GD[gidx[c], 100] if c in gidx else np.array([np.nan, np.nan])
    views.append(dict(c=c, p=np.asarray(r["p"], float).copy(), boat=boat, oh=oh, os=os_, obs=obs, jt=jt, tr=tr.get(c, (0, 0))))
print(f"{len(views)} views; {np.mean([len(v['obs']) for v in views]):.0f} main keypoints observed per view on average", flush=True)
jlo, jhi = FM.G["jib"]; hlo, hhi = FM.G["hull"]
def fill(pts):
    img = np.zeros((R, R), np.uint8)
    if len(pts) >= 3: cv2.fillConvexPoly(img, cv2.convexHull(pts.astype(np.int32)), 1)
    return img.astype(bool)
def render(p, LC_):
    u, v = FM._project(p); hull = fill(np.stack([u[hlo:hhi], v[hlo:hhi]], 1)); jib = fill(np.stack([u[jlo:jhi], v[jlo:jhi]], 1))
    mp = FM._project_canon(p, main3d(LC_, p[7])); return hull, jib, fill(mp), mp
def score(p, v, LC_, parts=False):
    hull, jib, main, mp = render(p, LC_); sail = main | jib
    s_ = 0.5*FM.iou(hull, v["oh"]) + 0.35*FM.iou(sail, v["os"]) + 0.15*FM.iou(hull | sail, v["boat"])
    if v["obs"]:
        e = np.array([np.linalg.norm(mp[q] - xy) for q, xy in v["obs"].items()]); s_ -= a.wkp*np.mean(np.minimum(e, 12.0))/12.0
    if not np.isnan(v["jt"][0]):
        u, vv = FM._project(p); a_, b_, t_ = kp["jib_tack"]; jp = np.array([u[a_]*(1-t_) + u[b_]*t_, vv[a_]*(1-t_) + vv[b_]*t_]); s_ -= 0.05*min(np.linalg.norm(jp - v["jt"]), 12)/12
    return (s_, hull, sail, main) if parts else s_
def fit_view(v, LC_):
    x0 = v["p"][[0, 1, 2, 3, 4, 5, 6, 7]]
    def f(x):
        p = v["p"].copy(); p[[0, 1, 2, 3, 4, 5, 6, 7]] = x; p[1] = np.clip(p[1], np.radians(2), np.radians(40)); p[2] = np.clip(p[2], -0.5, 0.5); p[3] = np.clip(p[3], -0.07, 0.07)
        p[7] = np.clip(p[7], -FM.MAIN_MAX, FM.MAIN_MAX); return -score(p, v, LC_)
    best = minimize(f, x0, method="Nelder-Mead", options=dict(maxiter=160, xatol=1e-3, fatol=1e-4, initial_simplex=None))
    p = v["p"].copy(); p[[0, 1, 2, 3, 4, 5, 6, 7]] = best.x; p[1] = np.clip(p[1], np.radians(2), np.radians(40)); p[7] = np.clip(p[7], -FM.MAIN_MAX, FM.MAIN_MAX); return p
def update_shape(LC_):
    """Per layout point: least squares for its (chord, camber, up) from all views where its keypoint is seen; projection is
    linear in LC given the pose. Luff points keep chord = camber = 0 (on the mast)."""
    new = LC_.copy(); n_upd = 0
    for q in range(len(LC_)):
        Arows, b = [], []
        for v in views:
            if q not in v["obs"]: continue
            p = v["p"]; tm = p[7]; c, s_ = np.cos(tm), np.sin(tm); af = c*aft + s_*lat; la = -s_*aft + c*lat; cs = 1.0 if tm >= 0 else -1.0
            Rm = FM._rot(p[0], p[1], p[2], p[3])[:2]*p[4]; Bq = Rm @ np.stack([UNIT*af, UNIT*cs*la, UNIT*up], 1)   # 2x3
            Arows.append(Bq); b.append(v["obs"][q] - (Rm @ head + p[5:7]))
        if len(Arows) < 10: continue
        Am = np.concatenate(Arows); bm = np.concatenate(b)
        if q in LUFF: x = np.array([0.0, 0.0, np.linalg.lstsq(Am[:, 2:3], bm, rcond=None)[0][0]])
        else:
            x, *_ = np.linalg.lstsq(np.vstack([Am, 0.3*np.eye(3)*np.sqrt(len(Arows))]), np.r_[bm, 0.3*LC_[q]*np.sqrt(len(Arows))], rcond=None)   # mild pull to the current shape
        new[q] = x; n_upd += 1
    return new, n_upd
def global_score(LC_): return float(np.mean([score(v["p"], v, LC_) for v in views]))
def report(tag, LC_):
    sc = [score(v["p"], v, LC_, parts=True) for v in views]
    hi = np.median([FM.iou(s[1], v["oh"]) for s, v in zip(sc, views)]); si = np.median([FM.iou(s[2], v["os"]) for s, v in zip(sc, views)])
    ke = np.median([np.median([np.linalg.norm(FM._project_canon(v["p"], main3d(LC_, v["p"][7]))[q] - xy) for q, xy in v["obs"].items()]) for v in views if v["obs"]])
    rs = sorted(views, key=lambda v: v["tr"]); yaw = lambda v: np.degrees(np.arctan2(*(FM._rot(*v["p"][:4]) @ np.array([-1.0, 0, 0]))[[0, 2]]))
    d = [abs((yaw(x) - yaw(y) + 180) % 360 - 180) for x, y in zip(rs[:-1], rs[1:]) if x["tr"][0] == y["tr"][0]]
    print(f"{tag}: global score {np.mean([s[0] for s in sc]):.4f}  hull IoU {hi:.3f}  sail IoU {si:.3f}  main keypoint error {ke:.1f} px  heading change/frame {np.median(d):.1f} deg", flush=True)
report("start (v5 poses, measured main)", LC)
prev = global_score(LC)
for rd in range(a.rounds):
    for v in views: v["p"] = fit_view(v, LC)
    report(f"round {rd+1} after poses", LC)
    LC2, n = update_shape(LC); g2 = global_score(LC2)
    print(f"  shape update on {n} points: global score {global_score(LC):.4f} -> {g2:.4f}; mean point move {np.mean(np.linalg.norm(LC2 - LC, axis=1)):.3f} luff lengths", flush=True)
    if g2 > global_score(LC): LC = LC2
    report(f"round {rd+1} after shape", LC); cur = global_score(LC)
    if cur - prev < 1e-3: print("converged", flush=True); break
    prev = cur
pickle.dump(dict(LC=LC, views=[dict(c=v["c"], p=v["p"]) for v in views]), open(f"{H}/measured_main_fit.pkl", "wb"))
# figure
X = np.load(f"{H}/crops224.npy", mmap_mode="r"); T = 250; tiles = []; rng = np.random.default_rng(5)
for v in sorted(views, key=lambda v: rng.random())[:10]:
    im = cv2.resize(np.ascontiguousarray(X[v["c"]]), (T, T)); s_, hull, sail, main = score(v["p"], v, LC, parts=True); _, jib, _, mp = render(v["p"], LC)
    for mk, col in ((hull, (0, 255, 0)), (main, (255, 160, 60)), (jib, (230, 80, 230))):
        cn, _ = cv2.findContours(cv2.resize(mk.astype(np.uint8), (T, T), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cn, -1, col, 2)
    for q, xy in v["obs"].items(): cv2.line(im, tuple((xy*T/R).astype(int)), tuple((mp[q]*T/R).astype(int)), (0, 0, 255), 1, cv2.LINE_AA); cv2.circle(im, tuple((xy*T/R).astype(int)), 2, (255, 255, 255), -1)
    tiles.append(im)
g = np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:])]); hd = np.full((22, g.shape[1], 3), 255, np.uint8)
cv2.putText(hd, "measured mainsail + mesh hull/jib after the global alternation: blue = measured main, magenta jib, green hull; white = DINO main keypoint, red = to its point on the main", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (20, 20, 20), 1, cv2.LINE_AA)
cv2.imwrite(f"{H}/measured_main_fit.png", np.vstack([hd, g])); print("wrote")
