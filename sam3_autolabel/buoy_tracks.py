"""Stationary buoys for the post-cut shot: bright, compact, low-saturation spots outside sailboat boxes and the banner,
re-detected every 2 s, tracked at 10 fps with forward-backward LK. Kept: persistent brightness (not a glint), ISOLATED
at detection (clusters are motorboat crews), and motion consistent with the shared camera motion (RANSAC affine per
step; movers rejected). Positions are saved at the 2 fps solve frames.   usage: buoy_tracks.py OUT.pkl [t_start t_end]"""
import sys, pickle, collections, numpy as np, cv2
OUT = sys.argv[1]; T0 = int(sys.argv[2]) if len(sys.argv) > 2 else 28; T1 = int(sys.argv[3]) if len(sys.argv) > 3 else 150
W = "/path/to/workspace"; import os; HS = os.environ.get("SEQ_DIR", f"{W}/harvest_seq"); F0 = int(os.environ.get("F0", "7005")); meta = pickle.load(open(f"{HS}/seq_meta.pkl", "rb"))
boxes = collections.defaultdict(list)
for x in meta: boxes[x["gfi"]].append([int(v) for v in x["box"]])
def mask(fr_idx, shape):
    H, Wd = shape[:2]; m = np.zeros((H, Wd), np.uint8); t = (fr_idx - F0)/30.0
    for tt in (int(np.floor(t)), int(np.ceil(t))):
        for b in boxes.get(tt, []): cv2.rectangle(m, (b[0] - 25, b[1] - 25), (b[2] + 25, b[3] + 60), 255, -1)
    m[int(0.82*H):int(0.93*H), int(0.08*Wd):int(0.93*Wd)] = 255; m[:int(0.15*H), :int(0.16*Wd)] = 255; return m
def hp(g): return g.astype(np.float32) - cv2.GaussianBlur(g.astype(np.float32), (0, 0), 7)
import os; THR = float(os.environ.get("THR", "60")); REQ_ISO = os.environ.get("REQ_ISO", "1") == "1"; NBF = os.environ.get("NBF", "1") == "1"; PERSIST = float(os.environ.get("PERSIST", "0.7"))
CNNF = os.environ.get("BUOY_CNN"); CNN_T = float(os.environ.get("CNN_T", "0.5")); GEOMF = os.environ.get("GEOM")
HZ = pickle.load(open(GEOMF, "rb"))["horizon_smooth"] if GEOMF else None
if CNNF:                                                                              # learned buoy check on each candidate (48x48 colour patch)
    import torch; _src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "buoy_cnn.py")).read()
    _ns = {}; exec(compile(_src[_src.index("class Net"):_src.index("def prep")], "buoy_net", "exec"), {"nn": torch.nn, "torch": torch}, _ns)
    BNET = _ns["Net"]().cuda().eval(); BNET.load_state_dict(torch.load(CNNF)); CUR = {"t": 0}
def cnn_keep(img, c):
    if not CNNF or not len(c): return np.ones(len(c), bool)
    P = 24; H, Wd = img.shape[:2]; ok = (c[:, 0] >= P) & (c[:, 0] < Wd - P) & (c[:, 1] >= P) & (c[:, 1] < H - P); keep = np.zeros(len(c), bool)
    idx = np.nonzero(ok)[0]
    if len(idx):
        x = np.stack([img[int(c[i, 1]) - P:int(c[i, 1]) + P, int(c[i, 0]) - P:int(c[i, 0]) + P] for i in idx])
        with torch.no_grad(): s = torch.sigmoid(BNET(torch.from_numpy(x).cuda().permute(0, 3, 1, 2).float()/255.0)).cpu().numpy()
        keep[idx] = s > CNN_T
    return keep
def detect(img, g, m):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); hpg = hp(g)
    mark = (hsv[..., 1] > 120) & (hsv[..., 2] > 80) & ((hsv[..., 0] < 12) | (hsv[..., 0] > 165) | ((hsv[..., 0] > 15) & (hsv[..., 0] < 35)))   # red / orange / yellow marks
    n, lab, st, cen = cv2.connectedComponentsWithStats(((((hpg > THR) & (hsv[..., 1] < 90)) | mark) & (m == 0)).astype(np.uint8))
    bright = (hpg > 40).astype(np.float32); red = (((hsv[..., 0] < 10) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 120) & (hsv[..., 2] > 80)).astype(np.float32)
    nb_b = cv2.boxFilter(bright, -1, (41, 41), normalize=False); nb_r = cv2.boxFilter(red, -1, (41, 41), normalize=False)   # a boat hull / crew / red RIB around the spot
    c = np.array([cen[i] for i in range(1, n) if 4 <= st[i, cv2.CC_STAT_AREA] <= 80 and st[i, cv2.CC_STAT_WIDTH] <= 12 and st[i, cv2.CC_STAT_HEIGHT] <= 12
                  and (not NBF or (nb_b[int(cen[i][1]), int(cen[i][0])] <= st[i, cv2.CC_STAT_AREA] + 40 and nb_r[int(cen[i][1]), int(cen[i][0])] <= 3))], np.float32).reshape(-1, 2)
    if HZ is not None and len(c):                                                     # below the horizon only (shore features are 'static' at infinity)
        c = c[c[:, 1] > HZ[min(int(round(CUR_T[0])), len(HZ) - 1)] + 40]
    c = c[cnn_keep(img, c)] if len(c) else c
    if len(c) < 2: return c, np.ones(len(c), bool)
    n2, _, st2, cen2 = cv2.connectedComponentsWithStats(((hpg > 60) & (m == 0)).astype(np.uint8))   # isolation is judged against STRONG spots only (weak glints are everywhere)
    strong = np.array([cen2[i] for i in range(1, n2) if st2[i, cv2.CC_STAT_AREA] >= 4]).reshape(-1, 2)
    d = np.linalg.norm(c[:, None] - strong[None], axis=-1) if len(strong) else np.zeros((len(c), 0)); iso = ((d < 40) & (d > 3)).sum(1) == 0
    return c, iso
cap = cv2.VideoCapture(os.environ.get("VIDEO", f"{W}/clip.mp4")); f_start = F0 + 30*T0; f_end = F0 + 30*(T1 - 1); cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
CUR_T = [0.0]; tracks = []; active = []; prev = None; wtr = []; wact = []; fr = f_start; step = 6; nbright = {}
while fr <= f_end:
    ok, img = cap.read()
    for _ in range(step - 1): cap.grab()
    if not ok: break
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); m = mask(fr, img.shape); hpg = hp(g); CUR_T[0] = (fr - F0)/30.0
    if prev is not None and active:
        p = np.array([tracks[i]["pts"][-1][1] for i in active], np.float32).reshape(-1, 1, 2)
        p2, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p, None, winSize=(21, 21), maxLevel=3); pb, stb, _ = cv2.calcOpticalFlowPyrLK(g, prev, p2, None, winSize=(21, 21), maxLevel=3)
        good = (st.ravel() == 1) & (stb.ravel() == 1) & (np.linalg.norm(pb - p, axis=2).ravel() < 1.0)
        if good.sum() >= 4:                                                          # shared camera motion: RANSAC affine; movers rejected
            A, inl = cv2.estimateAffinePartial2D(p[good], p2[good], method=cv2.RANSAC, ransacReprojThreshold=3.0)
            ig = np.zeros(len(active), bool); ig[np.nonzero(good)[0][inl.ravel() == 1]] = True; good = ig
        keep = []
        for j, i in enumerate(active):
            x, y = p2[j, 0]; H, Wd = g.shape
            if good[j] and 5 <= x < Wd - 5 and 5 <= y < H - 5 and m[int(y), int(x)] == 0:
                yy, xx = int(y), int(x); hsv_ = cv2.cvtColor(img[yy - 2:yy + 3, xx - 2:xx + 3], cv2.COLOR_BGR2HSV)
                markp = ((hsv_[..., 1] > 120) & (hsv_[..., 2] > 80)).any()
                tracks[i]["pts"].append((fr, (float(x), float(y)))); tracks[i]["bright"] += (hpg[yy - 2:yy + 3, xx - 2:xx + 3].max() > 40) or markp; keep.append(i)
                tracks[i].setdefault("con", []).append(float(hpg[yy - 2:yy + 3, xx - 2:xx + 3].max())); tracks[i].setdefault("sat", []).append(float(hsv_[..., 1].max()))
            else: tracks[i]["inliers_lost"] = True
        active = keep
    if prev is not None and wact:                                                      # water texture (for the water-vs-static guard)
        pw = np.array([wtr[i][-1][1] for i in wact], np.float32).reshape(-1, 1, 2)
        pw2, stw, _ = cv2.calcOpticalFlowPyrLK(prev, g, pw, None, winSize=(21, 21), maxLevel=3); pwb, stwb, _ = cv2.calcOpticalFlowPyrLK(g, prev, pw2, None, winSize=(21, 21), maxLevel=3)
        okw = (stw.ravel() == 1) & (stwb.ravel() == 1) & (np.linalg.norm(pwb - pw, axis=2).ravel() < 1.0); nw = []
        for j, i in enumerate(wact):
            if okw[j]: wtr[i].append((fr, (float(pw2[j, 0, 0]), float(pw2[j, 0, 1])))); nw.append(i)
        wact = nw
    if (fr - f_start) % 120 == 0:
        H_, W_ = g.shape; wm = (m == 0).astype(np.uint8)*255; wm[:int(0.25*H_)] = 0; wm[int(0.8*H_):] = 0
        if HZ is not None: wm[:max(0, int(HZ[min(int(round(CUR_T[0])), len(HZ) - 1)] + 60))] = 0
        cw = cv2.goodFeaturesToTrack(g, 200, 0.01, 15, mask=wm)
        if cw is not None:
            for q in cw.reshape(-1, 2): wtr.append([(fr, (float(q[0]), float(q[1])))]); wact.append(len(wtr) - 1)
    if (fr - f_start) % 120 == 0:                                                     # re-detect every 2 s, away from live tracks
        c, iso = detect(img, g, m); live = np.array([tracks[i]["pts"][-1][1] for i in active]).reshape(-1, 2)
        for q, ok_ in zip(c, iso):
            if (REQ_ISO and not ok_) or (len(live) and np.min(np.linalg.norm(live - q, axis=1)) < 15): continue
            tracks.append(dict(pts=[(fr, (float(q[0]), float(q[1])))], bright=0)); active.append(len(tracks) - 1)
    prev = g; fr += step
good_tr = [tr for tr in tracks if len(tr["pts"]) >= 20 and tr["bright"] >= PERSIST*(len(tr["pts"]) - 1)]
out = []; SC = []
for tr in good_tr:
    d = {}
    for f_, xy in tr["pts"]:
        if (f_ - F0) % 30 == 0: d[(f_ - F0)//30] = xy
    if len(d) >= 4: out.append(d); SC.append((len(tr["pts"]), float(np.median(tr.get("con", [0]))), float(np.median(tr.get("sat", [255])))))   # persistence, contrast, saturation
# shared movement: buoys lie on the water plane, so between frames 2 s apart ONE homography maps all of them; a track that
# breaks it (motorboat, wave crest) is not a buoy
res = collections.defaultdict(list)
for t in range(T0, T1 - 4):
    ids = [j for j, d in enumerate(out) if t in d and t + 4 in d]
    if len(ids) < 5: continue
    a = np.array([out[j][t] for j in ids], np.float32); b = np.array([out[j][t + 4] for j in ids], np.float32)
    Hm, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    if Hm is None: continue
    pr = cv2.perspectiveTransform(a.reshape(-1, 1, 2), Hm).reshape(-1, 2)
    for j, e in zip(ids, np.linalg.norm(pr - b, axis=1)): res[j].append(e)
med = {j: float(np.median(v)) for j, v in res.items()}
drop = {j for j, m_ in med.items() if m_ > 3.0}
print(f"shared-movement check: {len(med)} tracks testable, {len(drop)} break the water-plane motion (median residual > 3 px): {sorted((round(med[j], 1)) for j in drop)}")
SC = [sc for j, sc in enumerate(SC) if j not in drop]; out = [d for j, d in enumerate(out) if j not in drop]
L = [len(d) for d in out]; per_t = collections.Counter(t for d in out for t in d)
print(f"{len(tracks)} candidates -> {len(good_tr)} persistent isolated consistent buoys -> {len(out)} with >= 4 solve frames; track length median {np.median(L):.0f} frames (2 fps); buoys per solve frame median {np.median([per_t.get(t, 0) for t in range(T0, T1)]):.0f}, min {min(per_t.get(t, 0) for t in range(T0, T1))}")
pickle.dump(out, open(OUT, "wb")); pickle.dump(SC, open(OUT.replace(".pkl", "_scores.pkl"), "wb"))
WOUT = []
for w_ in wtr:
    d = {(f_ - F0)//30: xy for f_, xy in w_ if (f_ - F0) % 30 == 0}
    if len(d) >= 2: WOUT.append(d)
pickle.dump(WOUT, open(OUT.replace(".pkl", "_water.pkl"), "wb")); print(f"water texture tracks saved: {len(WOUT)}")
