"""Buoy CNN training data from the post-cut shot: every loose candidate spot (bright, compact) at each 2 fps frame;
positive = within 4 px of a sighting of a buoy that passed the water-plane (shared-movement) test, negative = the rest
(glints, wave texture, motorboat crews). 48x48 colour patches. Split by time: frames >= 110 are the test set."""
import pickle, numpy as np, cv2
W = "/path/to/workspace"; HS = f"{W}/harvest_seq"; meta = pickle.load(open(f"{HS}/seq_meta.pkl", "rb"))
BU = pickle.load(open(f"{HS}/buoys_shot2_final.pkl", "rb")); DROP = set(pickle.load(open(f"{HS}/buoy_cluster_drop.pkl", "rb")))   # final labels: static = dispersed + anchored clusters; moving clusters = negatives
cap = cv2.VideoCapture(f"{W}/clip.mp4"); P = 24
X, Y, T, J = [], [], [], []
for t in range(28, 150):
    cap.set(cv2.CAP_PROP_POS_FRAMES, 7005 + 30*t); ok, img = cap.read()
    if not ok: break
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32); hp = g - cv2.GaussianBlur(g, (0, 0), 7); H, Wd = g.shape
    m = np.zeros((H, Wd), np.uint8)
    for x in meta:
        if x["gfi"] == t: b = [int(v) for v in x["box"]]; cv2.rectangle(m, (b[0] - 10, b[1] - 10), (b[2] + 10, b[3] + 10), 255, -1)
    m[int(0.82*H):int(0.93*H), int(0.08*Wd):int(0.93*Wd)] = 255; m[:int(0.15*H), :int(0.16*Wd)] = 255
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); mark = (hsv[..., 1] > 120) & (hsv[..., 2] > 80) & ((hsv[..., 0] < 12) | (hsv[..., 0] > 165) | ((hsv[..., 0] > 15) & (hsv[..., 0] < 35)))
    n, lab, st, cen = cv2.connectedComponentsWithStats((((hp > 35) | mark) & (m == 0)).astype(np.uint8))
    pos = [(j, np.array(d[t])) for j, d in enumerate(BU) if t in d and j not in DROP]
    for i in range(1, n):
        if not (3 <= st[i, cv2.CC_STAT_AREA] <= 120): continue
        cx, cy = cen[i]
        if not (P <= cx < Wd - P and P <= cy < H - P): continue
        dj = [(np.hypot(*(q - (cx, cy))), j) for j, q in pos]; dmin, jb = min(dj) if dj else (1e9, -1)
        X.append(img[int(cy) - P:int(cy) + P, int(cx) - P:int(cx) + P].copy()); Y.append(int(dmin < 4)); T.append(t); J.append(jb if dmin < 4 else -1)
X, Y, T, J = np.array(X), np.array(Y), np.array(T), np.array(J)
np.savez_compressed(f"{W}/harvest_night/buoy_patches_shot2_v2.npz", X=X, Y=Y, T=T, J=J)
print(f"{len(X)} candidate patches: {Y.sum()} buoys, {len(Y) - Y.sum()} not; train frames < 110: {np.sum(T < 110)} ({Y[T < 110].sum()} buoys), test: {np.sum(T >= 110)} ({Y[T >= 110].sum()} buoys)")
