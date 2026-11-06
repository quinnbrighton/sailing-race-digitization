"""Top-down map from joint_solve.pkl. Water-plane coordinates for an orthographic drone at the frame's consensus
elevation E (camera roll assumed 0): X = frame u / s, Y = -frame v / (s sin E), s = px per metre from the boats' own
projected mast (luff) length (a vertical mast images at L cos E). Heading: the fitted bow vector (camera coords) taken
back to the water plane with E. Per frame: left = the boats pasted at their video-frame positions, right = the map
(hull 4.0 x 1.5 m, boom on the solved side at the solved angle, jib on the jib side). usage: topdown_map.py IN.pkl OUT.png [n_frames]"""
import sys, pickle, collections, numpy as np, cv2
IN, OUT = sys.argv[1], sys.argv[2]; NF = int(sys.argv[3]) if len(sys.argv) > 3 else 6
H = "/path/to/workspace/harvest_run"; S = 224
res = pickle.load(open(IN, "rb")); keyset = {tuple(r["key"]) for r in res}
rows = {}; 
for c in pickle.load(open(f"{H}/more_rows.pkl", "rb")):
    k = (int(c["win"]), int(c["frame"]), int(c["obj"]))
    if k in keyset: rows[k] = c
def crop_tf(c):   # crop224 px -> video frame px (inverse of the crop cache transform)
    shp = tuple(int(v) for v in c["shape"]); boat = np.unpackbits(c["boat"])[:int(np.prod(shp))].reshape(shp).astype(bool) & ~np.unpackbits(c["ign"])[:int(np.prod(shp))].reshape(shp).astype(bool)
    ys, xs = np.nonzero(boat); cx, cy = 0.5*(xs.min() + xs.max()), 0.5*(ys.min() + ys.max()); half = 0.5*max(xs.max() - xs.min(), ys.max() - ys.min())*1.25; sc = S/(2*half)
    x0, y0 = int(c["box"][0]), int(c["box"][1]); return lambda u, v: (x0 + cx + (u - S/2)/sc, y0 + cy + (v - S/2)/sc), sc, x0, y0
X = np.load(f"{H}/crops224.npy", mmap_mode="r")
byf = collections.defaultdict(list)
for r in res: byf[(r["key"][0], r["key"][1])].append(r)
frames = sorted([k for k, v in byf.items() if len(v) >= 3 and np.isfinite(v[0]["elev_frame"])], key=lambda k: -len(byf[k]))[:NF]
COL = [(60, 60, 230), (230, 120, 40), (60, 200, 60), (200, 60, 200), (40, 200, 230), (120, 120, 120)]
panels = []
for fk in frames:
    B = byf[fk]; E = np.radians(B[0]["elev_frame"])
    pos = []; scl = []
    for r in B:
        k = tuple(r["key"]); tf, sc, x0, y0 = crop_tf(rows[k]); u, v = tf(*r["mast_foot_crop"]); pos.append((u, v))
        scl.append(r.get("luff_px", 120.0)/sc)
    pos = np.array(pos)
    # px per metre: projected luff length in the frame / (luff metres * cos E); the luff is ~4.83 m on the FJ (hoist used by the fit)
    pxm = np.median([s_/(4.83*max(np.cos(E), 0.2)) for s_ in scl])
    G = np.stack([pos[:, 0]/pxm, -pos[:, 1]/(pxm*max(np.sin(E), 0.15))], 1); G -= G.mean(0)
    # left: boats pasted at their frame positions
    wins = [(np.array(crop_tf(rows[tuple(r["key"])])[0](0, 0)), S/crop_tf(rows[tuple(r["key"])])[1]) for r in B]
    lo = np.min([w[0] for w in wins], 0) - 20; hi = np.max([w[0] + w[1] for w in wins], 0) + 20; sz = hi - lo; k_ = min(700/sz[0], 520/sz[1]); canvas = np.full((int(sz[1]*k_) + 1, int(sz[0]*k_) + 1, 3), 70, np.uint8)
    for n, r in enumerate(B):
        tf, sc, x0, y0 = crop_tf(rows[tuple(r["key"])]); im = np.ascontiguousarray(X[r["c"]]); s2 = k_/sc
        tl = np.array(tf(0, 0)); w = max(int(S*s2), 2); x_, y_ = int((tl[0] - lo[0])*k_), int((tl[1] - lo[1])*k_)
        sm = cv2.resize(im, (w, w)); ys, xs = max(0, y_), max(0, x_); ye, xe = min(canvas.shape[0], y_ + w), min(canvas.shape[1], x_ + w)
        if ye > ys and xe > xs: canvas[ys:ye, xs:xe] = sm[ys - y_:ye - y_, xs - x_:xe - x_]
        p = ((pos[n] - lo)*k_).astype(int); cv2.circle(canvas, tuple(p), 4, COL[n % 6], -1); cv2.putText(canvas, str(n), (p[0] + 5, p[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL[n % 6], 2)
    # right: top-down map
    T = 520; mp = np.full((T, T, 3), (120, 90, 50), np.uint8); span = max(np.ptp(G, 0).max() + 10, 20); mpm = (T - 60)/span
    to = lambda g: (int(T/2 + g[0]*mpm), int(T/2 - g[1]*mpm))
    for gx in np.arange(-100, 101, 5): cv2.line(mp, to((gx, -100)), to((gx, 100)), (130, 100, 60), 1); cv2.line(mp, to((-100, gx)), to((100, gx)), (130, 100, 60), 1)
    for n, r in enumerate(B):
        gp = lambda v: (lambda g_: g_/max(np.linalg.norm(g_), 1e-9))(np.array([v[0], v[2]*np.cos(E) - v[1]*np.sin(E)]))   # camera vector -> water plane
        fw_g = gp(r["fwd_cam"]); th = np.arctan2(fw_g[0], fw_g[1])
        fwd = np.array([np.sin(th), np.cos(th)]); lat = np.array([fwd[1], -fwd[0]]); c0 = G[n]
        bow = c0 + fwd*1.3; stern = c0 - fwd*2.7; hull = [bow, c0 - fwd*0.3 + lat*0.75, stern + lat*0.6, stern - lat*0.6, c0 - fwd*0.3 - lat*0.75]
        cv2.fillPoly(mp, [np.array([to(p) for p in hull], np.int32)], (235, 235, 235)); cv2.polylines(mp, [np.array([to(p) for p in hull], np.int32)], True, COL[n % 6], 2)
        bdir = gp(r["boom_cam"])                                                                            # solved 3D boom, projected
        cv2.line(mp, to(c0), to(c0 + bdir*2.2), (40, 140, 255), 3)                                        # boom from the mast
        jdir = gp(r["jib_cam"])                                                                             # solved 3D jib foot, projected
        cv2.line(mp, to(bow), to(bow + jdir*1.6), (200, 60, 200), 2)                                       # jib foot from the tack
        cv2.circle(mp, to(c0), 3, (0, 0, 0), -1)
        hl = "" if not np.isfinite(r["heel"]) else f" heel {r['heel']:+.0f}"
        sd_ = lambda v: "port" if v > 0 else "stbd"
        cv2.putText(mp, f"{n}: boom {r['boom_angle_3d']:.0f} {sd_(r['boom_side_3d'])} jib {r['jib_angle_3d']:.0f} {sd_(r['jib_side_3d'])}{hl}", (6, 18 + 16*n), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL[n % 6], 1, cv2.LINE_AA)
    cv2.putText(mp, f"5 m grid; elevation {np.degrees(E):.0f} deg", (6, T - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    lh = canvas[:T, :700]; lh = np.pad(lh, ((0, T - lh.shape[0]), (0, 0), (0, 0)), constant_values=255)
    hd = np.full((24, lh.shape[1] + T, 3), 255, np.uint8); cv2.putText(hd, f"window {fk[0]} frame {fk[1]}: boats at their video-frame positions | top-down map (orange boom, magenta jib)", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    panels.append(np.vstack([hd, np.hstack([lh, mp])]))
wmax = max(p.shape[1] for p in panels); panels = [np.pad(p, ((0, 8), (0, wmax - p.shape[1]), (0, 0)), constant_values=255) for p in panels]
cv2.imwrite(OUT, np.vstack(panels)); print("wrote", OUT, "frames", frames)
