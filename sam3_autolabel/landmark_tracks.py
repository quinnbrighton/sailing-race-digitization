"""Static landmarks (race marks, floats) through a whole single-shot video: candidates every 1 s (compact red/yellow marks
or bright compact blobs, verified by the buoy CNN, not inside a boat box), Lucas-Kanade at 10 fps with a forward-backward
check, re-detection to extend/restart tracks. Output: per track, its pixel position at every solve frame (every STEP video
frames) it was alive, and its colour class.   usage: landmark_tracks.py VIDEO HARVEST_DIR OUT.pkl [STEP=15]"""
import sys, glob, os, pickle, numpy as np, cv2, torch
VID, HB, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; STEP = int(sys.argv[4]) if len(sys.argv) > 4 else 15
src = open("pin_score.py").read(); sys.argv = ["x", VID, "/dev/null", "/dev/null"]
pre = src[:src.index("res = []")].replace('VID, STARTS, OUT = sys.argv[1], [int(x) for x in open(sys.argv[2]).read().split(",") if x.strip()], sys.argv[3]', 'VID = sys.argv[1]')
exec(compile(pre, "pin_score_head", "exec"))                                             # -> net, candidates(img), cap, FPS, step (10 fps)
# boat boxes per solve frame (dilated) from the harvest, to reject candidates on boats (sails, hulls, wakes at the stern)
boxes = {}
for D in glob.glob(f"{HB}/chunk_*"):
    if not os.path.exists(f"{D}/seq_meta.pkl"): continue
    g0 = int(D.split("_")[-1])//STEP
    for m in pickle.load(open(f"{D}/seq_meta.pkl", "rb")): boxes.setdefault(g0 + m["gfi"], []).append(m["box"])
def on_boat(x, y, f):
    g = int(round(f/STEP))
    for bx in boxes.get(g, []):
        x0, y0, x1, y1 = bx; w, h = x1 - x0, y1 - y0
        if x0 - 0.3*w - 20 <= x <= x1 + 0.3*w + 20 and y0 - 20 <= y <= y1 + 0.5*h + 30: return True
    return False
def red_marks(img):
    """race marks: saturated red, round, 20-1500 px (larger than the buoy-scan candidates allow)"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); m = (((hsv[..., 0] < 10) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 140) & (hsv[..., 2] > 90)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); n, lab, st, cen = cv2.connectedComponentsWithStats(m); out = []
    for i in range(1, n):
        a, w, h = st[i, cv2.CC_STAT_AREA], st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        if 20 <= a <= 1500 and 0.5 <= w/max(h, 1) <= 2.0 and a >= 0.5*w*h and cen[i][1] > 60: out.append(cen[i])
    return np.array(out, np.float32).reshape(-1, 2)
def colour(img, x, y):
    p = cv2.cvtColor(img[max(0, int(y) - 3):int(y) + 4, max(0, int(x) - 3):int(x) + 4], cv2.COLOR_BGR2HSV).reshape(-1, 3)
    red = ((p[:, 0] < 12) | (p[:, 0] > 165)) & (p[:, 1] > 120); yel = (p[:, 0] > 15) & (p[:, 0] < 35) & (p[:, 1] > 120)
    return "red" if red.mean() > 0.2 else ("yellow" if yel.mean() > 0.2 else "white")
cap = cv2.VideoCapture(VID); N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); step = max(1, int(round(cap.get(cv2.CAP_PROP_FPS)/10)))
tracks = []; prev = None; nid = 0; f = 0
while f < N:
    ok, img = cap.read()
    if not ok: break
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); live = [t for t in tracks if t["alive"]]
    if prev is not None and live:
        p = np.array([t["pts"][-1][1:] for t in live], np.float32).reshape(-1, 1, 2)
        p2, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p, None, winSize=(21, 21), maxLevel=3); pb, stb, _ = cv2.calcOpticalFlowPyrLK(g, prev, p2, None, winSize=(21, 21), maxLevel=3)
        good = (st.ravel() == 1) & (stb.ravel() == 1) & (np.linalg.norm(pb - p, axis=2).ravel() < 1.0)
        for t, q, gd in zip(live, p2.reshape(-1, 2), good):
            if gd and 0 < q[0] < 1920 and 0 < q[1] < 1080 and not on_boat(q[0], q[1], f): t["pts"].append((f, float(q[0]), float(q[1])))
            else: t["alive"] = False
    if (f//step) % 10 == 0:                                                             # re-detect every second
        c = np.concatenate([candidates(img).reshape(-1, 2), red_marks(img)]); live = [t for t in tracks if t["alive"]]
        c = np.array([q for q in c if not on_boat(q[0], q[1], f)], np.float32).reshape(-1, 2); used = set()
        for t in live:                                                                 # a track must be re-confirmed every second: snap to its detection,
            d = np.hypot(c[:, 0] - t["pts"][-1][1], c[:, 1] - t["pts"][-1][2]) if len(c) else np.array([])   # or die after 2 misses (LK drifts on open water)
            i = int(np.argmin(d)) if len(d) else -1
            if i >= 0 and d[i] < 15 and i not in used: used.add(i); t["hits"] += 1; t["miss"] = 0; t["pts"][-1] = (f, float(c[i, 0]), float(c[i, 1]))
            else:
                t["miss"] = t.get("miss", 0) + 1
                if t["miss"] >= 2: t["alive"] = False
        for i, (x, y) in enumerate(c):
            if i in used: continue
            tracks.append(dict(id=nid, alive=True, pts=[(f, float(x), float(y))], hits=1, miss=0, col=colour(img, x, y))); nid += 1
    prev = g; f += 1
    for _ in range(step - 1): cap.grab(); f += 1
    if (f//step) % 600 == 0: print(f"frame {f}/{N}: {sum(t['alive'] for t in tracks)} live, {len(tracks)} total", flush=True)
out = []
for t in tracks:
    obs = [(fr//STEP, x, y) for fr, x, y in t["pts"] if fr % STEP < step]          # samples landing on solve frames
    dur = (t["pts"][-1][0] - t["pts"][0][0])/cap.get(cv2.CAP_PROP_FPS) if len(t["pts"]) > 1 else 0
    if dur >= 3.0 and t["hits"] >= 3 and len(obs) >= 4: out.append(dict(id=t["id"], col=t["col"], obs=obs, dur=dur, hits=t["hits"]))
pickle.dump(out, open(OUT, "wb"))
print(f"landmark tracks: {len(out)} kept (>= 3 s, re-detected >= 3 times) of {len(tracks)}; colours {dict((c, sum(o['col'] == c for o in out)) for c in ('red', 'yellow', 'white'))}")
