"""Shot boundaries in clip.mp4: mean abs difference of small grey frames at 10 fps; a cut is a spike > 6x the local median."""
import cv2, numpy as np, json
W = "/path/to/workspace"; cap = cv2.VideoCapture(f"{W}/clip.mp4"); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); step = 6
prev = None; d = []; idx = []
for i in range(0, n, step):
    ok, img = cap.read()
    for _ in range(step - 1): cap.grab()
    if not ok: break
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (320, 180)).astype(np.float32)
    if prev is not None: d.append(np.abs(g - prev).mean()); idx.append(i)
    prev = g
d = np.array(d); med = np.array([np.median(d[max(0, k - 25):k + 25]) for k in range(len(d))])
cuts = [idx[k] for k in range(len(d)) if d[k] > 3.5*max(med[k], 1.0) and d[k] > 10]
b = [0] + cuts + [n]; shots = [(b[k], b[k + 1]) for k in range(len(b) - 1)]
json.dump(dict(cuts=cuts, shots=shots), open(f"{W}/harvest_night/shots.json", "w"))
print(f"{len(cuts)} cuts; shots >= 20 s: " + ", ".join(f"{a/60:.0f}-{e/60:.0f}s" for a, e in shots if (e - a)/60 >= 20))
