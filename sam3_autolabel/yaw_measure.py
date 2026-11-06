"""Drone yaw rate per solve step, measured from the image, for the whole video:
  shore: when land is in frame (horizon row 8-300 with textured land above it), phase-correlate the land band (km away:
         no parallax) -> exact yaw change;
  water: always, the near-horizon water band (rows 12-32%) -> yaw change biased by the drone's own travel (~20% high).
Sign: content sliding right (+du) = a CCW turn (+yaw).   usage: yaw_measure.py VIDEO HARVEST_DIR OUT.pkl"""
import sys, glob, os, pickle, numpy as np, cv2
VID, HB, OUT = sys.argv[1:4]; STEP = 15; F = 1100.0
boxes = {}
for D in glob.glob(f"{HB}/chunk_*"):
    if os.path.exists(f"{D}/seq_meta.pkl"):
        g0 = int(D.split("_")[-1])//STEP
        for m in pickle.load(open(f"{D}/seq_meta.pkl", "rb")): boxes.setdefault(g0 + m["gfi"], []).append(m["box"])
cap = cv2.VideoCapture(VID); N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); G = N//STEP + 1
sh = np.zeros(G); sh_n = np.zeros(G); wa = np.zeros(G); wa_n = np.zeros(G); hz = np.full(G, np.nan)
WS, WW = cv2.createHanningWindow((1920, 48), cv2.CV_32F), cv2.createHanningWindow((1920, int(0.32*1080) - int(0.12*1080)), cv2.CV_32F)
prev_s = prev_w = None; f = 0
while f < N:
    ok, im = cap.read()
    if not ok: break
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32); gi = f//STEP
    prof = np.abs(cv2.Sobel(cv2.GaussianBlur(g[:320], (0, 0), 2), cv2.CV_32F, 0, 1, ksize=5)).mean(1); h = int(np.argmax(prof[5:300])) + 5
    land = g[max(0, h - 40):h + 8]; vis = 8 <= h <= 300 and prof[h] > 3*np.median(prof) and land.shape[0] >= 30 and land.std() > 8
    sb = (cv2.resize(land, (1920, 48)) - land.mean()) if vis else None
    wb = g[int(0.12*1080):int(0.32*1080)].copy()
    for x0, by0, x1, by1 in boxes.get(int(round(f/STEP)), []):
        if by0 < 0.32*1080: wb[:, max(0, int(x0 - 40)):int(x1 + 40)] = wb.mean()
    wb = wb - cv2.GaussianBlur(wb, (0, 0), 15)
    if sb is not None and prev_s is not None:
        (dx, _), r = cv2.phaseCorrelate(prev_s, sb, WS)
        if r > 0.3: sh[gi] += dx; sh_n[gi] += 1
    if prev_w is not None:
        (dx, _), r = cv2.phaseCorrelate(prev_w, wb, WW)
        if r > 0.2: wa[gi] += dx; wa_n[gi] += 1
    prev_s = sb; prev_w = wb; hz[gi] = h if vis else np.nan; f += 1
    for _ in range(2): cap.grab(); f += 1
shore = np.where(sh_n >= 4, sh/F*5/np.maximum(sh_n, 1), np.nan)                         # per solve step (5 sub-steps); need >= 4 good ones
water = np.where(wa_n >= 3, wa/F*5/np.maximum(wa_n, 1), np.nan)
pickle.dump(dict(shore=shore, water=water, horizon=hz), open(OUT, "wb"))
print(f"wrote {OUT}: shore-visible steps {np.isfinite(shore).sum()} of {G}, water steps {np.isfinite(water).sum()}; total turn shore-where-visible {np.degrees(np.nansum(shore)):+.0f} deg, water {np.degrees(np.nansum(water)):+.0f} deg")
m = np.isfinite(shore) & np.isfinite(water); print(f"where both: water/shore turn ratio {np.nansum(water[m])/np.nansum(shore[m]):.2f}, rate corr {np.corrcoef(water[m], shore[m])[0, 1]:.2f}")
