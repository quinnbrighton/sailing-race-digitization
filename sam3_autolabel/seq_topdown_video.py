"""Top-down map video of the sequence: left = clean frame with each solved boat marked (track colour), right = water
plane from seq_track2 (drone motion removed): trails, hull glyph along the heading (solved heading where the frame was
solved, else the direction of travel), boom and jib from the joint solve, speed. usage: seq_topdown_video.py OUT.mp4 [fps]"""
import sys, os, glob, pickle, numpy as np, cv2
OUT = sys.argv[1]; VFPS = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
W = "/path/to/workspace"; HS = f"{W}/harvest_seq"; R = 224
S = pickle.load(open(os.environ.get("TRACK", f"{HS}/seq_track2.pkl"), "rb")); p, th, boats, seen, DT = S["p"], S["th"], S["boats"], S["seen"], S["dt"]
meta = pickle.load(open(f"{HS}/seq_meta.pkl", "rb")); J = pickle.load(open(os.environ.get("JOINT", f"{HS}/joint_seq.pkl"), "rb"))
frames = sorted(glob.glob(f"{W}/clip_2fps_frames/*.jpg")); T = p.shape[1]; bi = {b: k for k, b in enumerate(boats)}
rec = {}
for r in J:
    m = meta[r["c"]]; E = np.radians(r["elev_frame"] if np.isfinite(r["elev_frame"]) else r["elev"]); k = bi[m["track"]]; t = m["gfi"]
    def g(v): v = np.asarray(v); w = np.array([v[0], v[2]*np.cos(E) - v[1]*np.sin(E)]); w /= max(np.linalg.norm(w), 1e-9); c_, s_ = np.cos(th[t]), np.sin(th[t]); return np.array([c_*w[0] - s_*w[1], s_*w[0] + c_*w[1]])
    u = m["cx"] + (r["mast_foot_crop"][0] - R/2)/m["sc"]; v = m["cy"] + (r["mast_foot_crop"][1] - R/2)/m["sc"]
    rec[(k, t)] = dict(fw=g(r["fwd_cam"]), bm=(g(r["boom_cam"]) if "boom_cam" in r else None), jb=(g(r["jib_cam"]) if "jib_cam" in r else None), uv=(u, v), good=r["good"], c=r["c"], E=E)
KPS = pickle.load(open(os.environ["KPS"], "rb")) if os.environ.get("KPS") else {}; KBYT = {}
for c_, kk in KPS.items(): KBYT.setdefault(kk["t"], []).append(kk)
OUTL = pickle.load(open(os.environ["OUTLINES"], "rb")) if os.environ.get("OUTLINES") else {}
Cd, LK = S["c"], S.get("lk", np.zeros(T)); FOC = 1371.0
def cam_pt(k, t):                                                       # smoothed track -> camera ground frame (lateral X, range Z at the assumed focal)
    d = p[k, t] - Cd[t]; c_, s_ = np.cos(th[t]), np.sin(th[t]); X, Zk = c_*d[0] + s_*d[1], -s_*d[0] + c_*d[1]; return X, Zk/np.exp(LK[t])
def slerp(a, b, w):
    ang = np.arctan2(a[1], a[0]) + w*((np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0]) + np.pi) % (2*np.pi) - np.pi); return np.array([np.cos(ang), np.sin(ang)])
PRED = {}                                                                # frames with no solve, inside the track's span: where the boat should be
for k in range(len(boats)):
    ts = [t for t in range(T) if (k, t) in rec]
    if len(ts) < 2: continue
    vs = np.array([rec[(k, t)]["uv"][1] for t in ts])
    du = np.array([rec[(k, q)]["uv"][0] - (960 + cam_pt(k, q)[0]*FOC/cam_pt(k, q)[1]) for q in ts])   # camera-model column error at the solves, interpolated across the gap
    for t in range(ts[0], ts[-1] + 1):
        if (k, t) in rec: continue
        a = max(q for q in ts if q < t); b = min(q for q in ts if q > t); w = (t - a)/(b - a); ref = a if w <= 0.5 else b
        X, Z = cam_pt(k, t); Xr, Zr = cam_pt(k, ref)
        u = 960 + X*FOC/max(Z, 1e-3) + np.interp(t, ts, du); v = np.interp(t, ts, vs); sc_ = Zr/max(Z, 1e-3)
        PRED[(k, t)] = dict(uv=(u, v), ref=ref, sc=sc_, fw=slerp(rec[(k, a)]["fw"], rec[(k, b)]["fw"], w))
print(f"{len(PRED)} predicted boat-frames (no solve) inside track spans")
long_ = [k for k in range(len(boats)) if seen[k].sum() >= 20]
P_ = np.concatenate([p[k, np.nonzero(seen[k])[0]] for k in long_]); lo, hi = P_.min(0) - 8, P_.max(0) + 8
# map follows the fleet: centred on the (smoothed) centroid of the visible long tracks, fixed scale set by the widest frame
cen = np.array([p[[k for k in long_ if seen[k, t]] or long_, t].mean(0) for t in range(T)]); cen = np.array([np.convolve(np.pad(cen[:, d], 6, mode="edge"), np.ones(13)/13, mode="valid") for d in (0, 1)]).T
HALF = max(max(np.abs(p[k, t] - cen[t]).max() for k in long_ for t in range(T) if seen[k, t]), max(np.abs(S["c"][t] - cen[t]).max() for t in range(T))) + 10;   # keep the drone on the map lo, hi = cen[0] - HALF, cen[0] + HALF
MS = 720; scl = (MS - 60)/max(hi - lo); to = lambda q: (int(30 + (q[0] - lo[0])*scl), int(MS - 30 - (q[1] - lo[1])*scl))
COL = [(60, 60, 230), (230, 120, 40), (60, 200, 60), (200, 60, 200), (40, 200, 230), (120, 120, 255), (255, 200, 80), (160, 255, 160), (255, 120, 200), (200, 200, 200)]
OCOL = dict(hull=(60, 200, 60), main=(40, 140, 230), jib=(220, 60, 220))
def draw_outline(im, o, anchor, scale, sx, w, to_uv=None):
    """o: full-frame polygons. For a prediction: scale about the reference mast foot `anchor` and move it to `to_uv`."""
    if o is None: return
    tf = (lambda P: P*sx) if to_uv is None else (lambda P: ((P - np.array(anchor))*scale + np.array(to_uv))*sx)
    for kk in ("hull", "main", "jib"): cv2.polylines(im, [np.round(tf(o[kk])).astype(np.int32)], True, OCOL[kk], w, cv2.LINE_AA)
    st = np.round(tf(o["stay"])).astype(int); cv2.line(im, tuple(st[0]), tuple(st[1]), (0, 0, 255), w, cv2.LINE_AA)
vw = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), VFPS, (1280 + MS, MS))
vel = np.concatenate([(p[:, 1:] - p[:, :-1])/DT, ((p[:, -1:] - p[:, -2:-1])/DT)], 1)
for t in range(T):
    img = cv2.imread(frames[t]); sx = 1280/img.shape[1]; left = cv2.resize(img, (1280, int(img.shape[0]*sx)))
    left = np.pad(left, ((0, MS - left.shape[0]), (0, 0), (0, 0)), constant_values=20) if left.shape[0] < MS else left[:MS]
    mp = np.full((MS, MS, 3), (110, 80, 45), np.uint8)
    lo, hi = cen[t] - HALF, cen[t] + HALF; g0 = np.floor(lo/10)*10
    for gx in np.arange(g0[0], hi[0] + 10, 10): cv2.line(mp, to((gx, lo[1])), to((gx, hi[1])), (125, 95, 60), 1)
    for gy in np.arange(g0[1], hi[1] + 10, 10): cv2.line(mp, to((lo[0], gy)), to((hi[0], gy)), (125, 95, 60), 1)
    for kk in KBYT.get(t, []):                                                      # every detection: DINO keypoints, mast line, heading arrow
        for x_, y_ in kk["pts"]: cv2.circle(left, (int(x_*sx), int(y_*sx)), 1, (255, 255, 0), -1)
        a_, b_ = kk["top"]*sx, kk["foot"]*sx; cv2.line(left, tuple(a_.astype(int)), tuple(b_.astype(int)), (0, 165, 255), 2, cv2.LINE_AA)
        L_ = np.linalg.norm(a_ - b_); cv2.arrowedLine(left, tuple(b_.astype(int)), tuple((b_ + kk["img_dir"]*0.8*L_).astype(int)), (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.25)
    dc = S["c"][t]; vd = np.array([-np.sin(th[t]), np.cos(th[t])]); hf = np.arctan(960/(1371*np.exp(LK[t])))   # drone guess: position, look direction, field of view
    for sg in (-1, 1): ang_ = np.arctan2(vd[1], vd[0]) + sg*hf; cv2.line(mp, to(dc), to(dc + 70*np.array([np.cos(ang_), np.sin(ang_)])), (200, 200, 120), 1, cv2.LINE_AA)
    cv2.circle(mp, to(dc), 7, (0, 220, 255), -1); cv2.putText(mp, "drone (guess)", (to(dc)[0] + 9, to(dc)[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)
    for k in long_:
        ts = np.nonzero(seen[k])[0]
        if t < ts[0] or t > ts[-1]: continue
        col = COL[k % len(COL)]; tr = [to(p[k, q]) for q in range(max(ts[0], t - 40), t + 1)]
        if len(tr) > 1: cv2.polylines(mp, [np.array(tr, np.int32)], False, col, 2, cv2.LINE_AA)
        q = p[k, t]; rr = rec.get((k, t)); sp = np.linalg.norm(vel[k, t])
        pr = PRED.get((k, t)); fw = rr["fw"] if rr else (pr["fw"] if pr else (vel[k, t]/sp if sp > 0.2 else np.array([0, 1.0])))   # no solve: heading interpolated between solves
        lat = np.array([fw[1], -fw[0]]); hull = [q + fw*1.3, q - fw*0.3 + lat*0.75, q - fw*2.7 + lat*0.6, q - fw*2.7 - lat*0.6, q - fw*0.3 - lat*0.75]
        cv2.fillPoly(mp, [np.array([to(h) for h in hull], np.int32)], (240, 240, 240) if rr else (170, 170, 170)); cv2.polylines(mp, [np.array([to(h) for h in hull], np.int32)], True, col, 2, cv2.LINE_AA)
        if rr:
            if rr["bm"] is not None: cv2.line(mp, to(q), to(q + rr["bm"]*2.2), (40, 140, 255), 2, cv2.LINE_AA); cv2.line(mp, to(q + fw*1.3), to(q + fw*1.3 + rr["jb"]*1.5), (200, 60, 200), 2, cv2.LINE_AA)
            u, v = rr["uv"]; draw_outline(left, OUTL.get(rr["c"]), (0, 0), 1.0, sx, 2); cv2.putText(left, f"{boats[k]}", (int(u*sx) + 9, int(v*sx) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        elif pr and 0 <= pr["uv"][0] < 1920 and 0 <= pr["uv"][1] < 1080:
            ro = rec[(k, pr["ref"])]; o = OUTL.get(ro["c"]); u, v = pr["uv"]
            if o is not None: draw_outline(left, o, ro["uv"], pr["sc"], sx, 1, (u, v))
            cv2.drawMarker(left, (int(u*sx), int(v*sx)), col, cv2.MARKER_TILTED_CROSS, 12, 2); cv2.putText(left, f"{boats[k]} pred", (int(u*sx) + 9, int(v*sx) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        cv2.putText(mp, f"{boats[k]} {sp*1.944:.1f}kn", (to(q)[0] + 8, to(q)[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    cv2.putText(mp, f"t = {t*DT:5.1f} s   10 m grid   grey hull = no solve (position from track, heading interpolated)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if "lk" in S: cv2.putText(mp, f"focal {1371*np.exp(S['lk'][t]):.0f} px", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(left, ("outline: green hull, orange main, magenta jib, red forestay; thin + 'pred' = no solve, placed from the track" if OUTL else "fit-free: cyan dots = DINO keypoints, orange = mast (range), yellow arrow = DINO heading; 'pred' = no detection, placed from the track"), (12, 705), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(left, f"clip.mp4 frame {7005 + 30*t}  ({t*DT:.1f} s)", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    vw.write(np.hstack([left, mp]))
vw.release(); print("wrote", OUT, T, "frames")
