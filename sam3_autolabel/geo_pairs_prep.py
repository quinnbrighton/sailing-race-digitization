"""Template 420 hull points projected into each pinned view's HULL crop, for geometry-paired correspondence training.
Per pinned view (main_layout_v3 camera + heading_tack bow angle phi, tack = stem head at deck height):
hull frame = bow at the tack, x aft along -bow direction, y beam, z up the mast. Points (metres, converted to luff
units): gunwale port/starboard and waterline port/starboard at stations along the hull, plus the deck centreline.
Projected to crop224, mapped through crops_hull224_T into the hull crop; kept only inside the (1 px dilated) hull mask.
Writes geo_pairs.npz: crops, pts (n, P, 2) hull-crop pixels (NaN = not visible), yaw, point names."""
import numpy as np, cv2
H = "/path/to/workspace/harvest_run"; R = 224
M = np.load(f"{H}/main_layout_v3.npz"); rv, ls, tt, flip, crops = M["rv"], M["ls"], M["tt"], M["flip"], M["crops"]
Ht = np.load(f"{H}/heading_tack.npz"); Bm = np.load(f"{H}/boom.npz"); unit = float(Bm["unit_m"]); zt, rt = float(Ht["zt"]), float(Ht["rt"])
CT = np.load(f"{H}/crops_hull224_T.npy"); HM = np.load(f"{H}/crops_hull224_masks.npy", mmap_mode="r"); ok = np.load(f"{H}/crops_hull224_ok.npy")
hc = {int(c): n for n, c in enumerate(Ht["crops"])}
L, HB, FB = 4.19, 0.815, 0.33                                                   # hull length, half-beam, freeboard (m)
def half_beam(s): return HB*np.clip(np.sin(np.pi*np.clip(s, 0, 1)**0.65), 0, 1)*np.where(s > 0.5, 1 - 0.25*((s - 0.5)/0.5)**2, 1)
pts_m, names = [], []
for s in np.linspace(0, 1, 12):
    for side, sg in (("port", 1), ("stbd", -1)): pts_m.append([s*L, sg*half_beam(s), 0.0]); names.append(f"gunwale_{side}_{s:.2f}")
for s in np.linspace(0.08, 0.95, 9):
    for side, sg in (("port", 1), ("stbd", -1)): pts_m.append([s*L, sg*0.78*half_beam(s), -FB]); names.append(f"waterline_{side}_{s:.2f}")
for s in np.linspace(0, 1, 10): pts_m.append([s*L, 0.0, 0.02]); names.append(f"deck_centre_{s:.2f}")
pts_m = np.array(pts_m); P = len(pts_m)
out_c, out_p, out_y = [], [], []
for f_ in range(len(crops)):
    c = int(crops[f_])
    if c not in hc or not ok[c] or Ht["err"][hc[c]] >= 0.03: continue
    ph = Ht["phi"][hc[c]]; d = np.array([np.cos(ph), np.sin(ph), 0.0]); b = np.array([-np.sin(ph), np.cos(ph), 0.0]); bow = np.array([rt*np.cos(ph), rt*np.sin(ph), zt])
    P3 = bow[None] + (-pts_m[:, 0:1]*d[None] + pts_m[:, 1:2]*b[None] + pts_m[:, 2:3]*np.array([0, 0, 1.0])[None])/unit
    fl = -1.0 if flip[f_] else 1.0; R2 = cv2.Rodrigues(rv[f_])[0][:2]; x224 = (np.exp(ls[f_])*(R2 @ (P3*np.array([1, fl, 1])).T)).T + tt[f_]
    xh = (CT[c][:, :2] @ x224.T).T + CT[c][:, 2]
    hm = cv2.dilate(np.unpackbits(HM[c])[:R*R].reshape(R, R), np.ones((3, 3), np.uint8)).astype(bool)
    xi = np.round(xh).astype(int); inside = (xi[:, 0] >= 0) & (xi[:, 0] < R) & (xi[:, 1] >= 0) & (xi[:, 1] < R)
    vis = inside.copy(); vis[inside] = hm[xi[inside, 1], xi[inside, 0]]
    p = xh.copy(); p[~vis] = np.nan
    if vis.sum() >= 6: out_c.append(c); out_p.append(p); out_y.append(Ht["yaw"][hc[c]])
out_p = np.array(out_p); vis = ~np.isnan(out_p[..., 0])
print(f"{len(out_c)} pinned views with >= 6 visible template hull points (of {P}); visible per view median {np.median(vis.sum(1)):.0f}")
yaw = np.array(out_y); print(f"heading spread of these views: |heading| 10-90% {np.percentile(np.abs(yaw), 10):.0f}..{np.percentile(np.abs(yaw), 90):.0f} deg (0 = bow-on, 90 = side-on)")
np.savez(f"{H}/geo_pairs.npz", crops=np.array(out_c), pts=out_p, yaw=yaw, names=np.array(names))
# check figure: template points on 8 hull crops
X = np.load(f"{H}/crops_hull224.npy", mmap_mode="r"); tiles = []; rng = np.random.default_rng(1)
for k in rng.choice(len(out_c), 8, replace=False):
    im = np.ascontiguousarray(X[out_c[k]]).copy()
    for q in range(P):
        if np.isnan(out_p[k, q, 0]): continue
        col = (0, 255, 0) if names[q].startswith("gunwale") else ((255, 160, 0) if names[q].startswith("waterline") else (0, 200, 255))
        cv2.circle(im, tuple(out_p[k, q].astype(int)), 2, col, -1)
    cv2.putText(im, f"heading {yaw[k]:+.0f}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA); tiles.append(cv2.resize(im, (180, 180)))
g = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]); hd = np.full((22, g.shape[1], 3), 255, np.uint8)
cv2.putText(hd, "template hull points projected from geometry (green gunwale, blue waterline, yellow deck centre)", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
cv2.imwrite(f"{H}/geo_pairs_check.png", np.vstack([hd, g])); print("wrote")
