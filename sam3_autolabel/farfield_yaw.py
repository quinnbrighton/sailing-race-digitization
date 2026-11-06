"""Drone yaw rate from the far field: water near the horizon (>100 m) shifts sideways by ~ f * dyaw when the drone turns,
while the drone's own travel barely moves it. Phase correlation of the top band (rows 12-32%, boats masked out by blanking)
at 10 fps, summed to per-solve-frame (15 video frames) horizontal shifts. dyaw = +du/f (a CCW turn moves the scene right).
usage: farfield_yaw.py VIDEO HARVEST_DIR OUT.pkl"""
import sys, glob, os, pickle, numpy as np, cv2
VID, HB, OUT = sys.argv[1:4]; STEP = 15; F = 1100.0
boxes = {}
for D in glob.glob(f"{HB}/chunk_*"):
    if os.path.exists(f"{D}/seq_meta.pkl"):
        g0 = int(D.split("_")[-1])//STEP
        for m in pickle.load(open(f"{D}/seq_meta.pkl", "rb")): boxes.setdefault(g0 + m["gfi"], []).append(m["box"])
cap = cv2.VideoCapture(VID); N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); y0, y1 = int(0.12*1080), int(0.32*1080)
win = cv2.createHanningWindow((1920, y1 - y0), cv2.CV_32F); prev = None; du = np.zeros(N//STEP + 1); resp = np.zeros(N//STEP + 1); f = 0
while f < N:
    ok, im = cap.read()
    if not ok: break
    band = cv2.cvtColor(im[y0:y1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    for x0, by0, x1, by1 in boxes.get(int(round(f/STEP)), []):
        if by0 < y1: band[:, max(0, int(x0 - 40)):int(x1 + 40)] = band.mean()      # blank columns holding a boat in the band
    band = band - cv2.GaussianBlur(band, (0, 0), 15)
    if prev is not None:
        (dx, dy), r = cv2.phaseCorrelate(prev, band, win); g = f//STEP; du[g] += dx; resp[g] = max(resp[g], r)
    prev = band; f += 1
    for _ in range(2): cap.grab(); f += 1
pickle.dump(dict(du=du, resp=resp, dyaw=du/F), open(OUT, "wb")); print("wrote", OUT, f"total turn {np.degrees(np.sum(du/F)):.0f} deg")
