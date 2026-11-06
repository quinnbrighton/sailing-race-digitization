"""Pick sail keypoints on a GRID in sail coordinates, so the lower main / boom and the far leech / clew are kept.
For every prototype (sail_all.npz): per crop, position relative to the DINO mast line of the same crop
(landmarks_tracks.npz mast keypoints L0 L2 L7 L10): u = down the mast from the head, w = out from the mast toward the
main (luff lengths; negative = jib side). Per prototype: detection rate, median (u, w), spread (median distance from
its median position). Cells: u in 0.1 steps, w in 0.06 steps; per cell keep the prototype with the best
rate*(1 - spread/0.12), if detected in >= 25% of crops and spread < 0.12."""
import numpy as np, cv2, os
H = __import__("os").environ.get("HARVEST_DIR", "/path/to/workspace/harvest_run")
A = np.load(f"{H}/landmarks_tracks.npz"); S = np.load(f"{H}/sail_all.npz"); det = S["det"]; K = det.shape[1]
assert (A["crops"] == S["crops"]).all(); DA = A["D"]; MAST = [0, 2, 7, 10]
UW = np.full(det.shape, np.nan)
for f_ in range(len(DA)):
    P_ = np.array([DA[f_, q] for q in MAST if not np.isnan(DA[f_, q, 0])])
    if len(P_) < 3 or np.isnan(DA[f_, 0, 0]) or np.isnan(DA[f_, 10, 0]): continue
    c_ = P_.mean(0); _, _, Vt = np.linalg.svd(P_ - c_); u = Vt[0] if Vt[0][1] > 0 else -Vt[0]; n = np.array([-u[1], u[0]])
    L_ = np.linalg.norm(DA[f_, 10] - DA[f_, 0])
    mo = [np.dot(DA[f_, q] - c_, n) for q in (3, 5, 6, 8, 9, 11) if not np.isnan(DA[f_, q, 0])]
    if not mo or L_ < 20: continue
    sg = np.sign(np.median(mo)); rel = det[f_] - DA[f_, 0]
    UW[f_, :, 0] = (rel @ u)/L_; UW[f_, :, 1] = ((det[f_] - c_) @ n)/L_*sg
valid = ~np.isnan(UW[:, 0, 0]) | True
rate = np.mean(~np.isnan(UW[..., 0]), 0); med = np.nanmedian(UW, 0); spread = np.nanmedian(np.hypot(*(UW - med[None]).transpose(2, 0, 1)), 0)
cells = {}
for p in range(K):
    if rate[p] < 0.25 or not (spread[p] < 0.12) or np.isnan(med[p, 0]): continue
    key = (int(np.floor(med[p, 0]/0.1)), int(np.floor(med[p, 1]/0.06))); sc = rate[p]*(1 - spread[p]/0.12)
    if key not in cells or sc > cells[key][0]: cells[key] = (sc, p)
sel = sorted([v[1] for v in cells.values()], key=lambda p: (med[p, 0], med[p, 1]))
import os
if os.environ.get("KEEP_SEL"): sel = [int(p) for p in np.load(os.environ["KEEP_SEL"])["proto"]]; print(f"keeping the previous selection of {len(sel)} prototypes (ids stable)")
print(f"{K} prototypes; {np.sum(rate >= 0.25)} detected in >= 25% of crops; {len(sel)} keypoints chosen on the grid")
print(f"coverage: u (down the mast) {med[sel, 0].min():.2f} .. {med[sel, 0].max():.2f} luff lengths;  w (out from the mast) {med[sel, 1].min():+.2f} .. {med[sel, 1].max():+.2f}")
far = [p for p in sel if med[p, 1] > 0.3]; low = [p for p in sel if med[p, 0] > 1.2]
print(f"  far from the mast (w > 0.30): {len(far)}  |  low, toward the boom (u > 1.20): {len(low)}  |  jib side (w < -0.03): {sum(med[p, 1] < -0.03 for p in sel)}")
np.savez(f"{H}/landmarks_sail_grid.npz", D=det[:, sel], uw=med[sel], rate=rate[sel], spread=spread[sel], proto=np.array(sel), crops=S["crops"], flip=S["flip"])
# coverage plot in sail coordinates + 8 boats with the chosen keypoints
T = 320; cv_ = np.full((T, T, 3), 255, np.uint8); sx = lambda w: int(60 + w*(T-80)/0.7); sy = lambda u: int(20 + u*(T-40)/1.7)
cv2.line(cv_, (sx(0), sy(0)), (sx(0), sy(1.7)), (0, 0, 200), 1); cv2.putText(cv_, "mast", (sx(0)+3, sy(1.65)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 200), 1)
for p in range(K):
    if rate[p] >= 0.25 and spread[p] < 0.12 and not np.isnan(med[p, 0]): cv2.circle(cv_, (sx(med[p, 1]), sy(med[p, 0])), 2, (190, 190, 190), -1)
for p in sel: cv2.circle(cv_, (sx(med[p, 1]), sy(med[p, 0])), 4, (220, 120, 40) if med[p, 1] >= -0.03 else (200, 60, 200), -1)
cv2.putText(cv_, "u down the mast (luffs) x w out from it", (4, T-6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (20, 20, 20), 1)
X = np.load(f"{H}/crops224.npy", mmap_mode="r"); tiles = []; rng = np.random.default_rng(2); cr = S["crops"]
good = np.nonzero(np.sum(~np.isnan(det[:, sel, 0]), 1) >= 0.5*len(sel))[0]
for f_ in rng.choice(good, min(8, len(good)), replace=False):
    im = cv2.resize(np.ascontiguousarray(X[cr[f_]]), (T, T)); s_ = T/224
    for k_, p in enumerate(sel):
        if np.isnan(det[f_, p, 0]): continue
        col = (200, 60, 200) if med[p, 1] < -0.03 else ((60, 220, 60) if med[p, 1] > 0.3 or med[p, 0] > 1.2 else (40, 200, 255))
        cv2.circle(im, tuple((det[f_, p]*s_).astype(int)), 3, col, -1)
    tiles.append(im)
g = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]); top = np.hstack([cv_, np.full((T, g.shape[1]-T, 3), 255, np.uint8)])
hd = np.full((22, g.shape[1], 3), 255, np.uint8); cv2.putText(hd, "sail keypoints chosen on a grid in sail coordinates (left: grey = candidates, blue = chosen main, magenta = jib) | boats: green = far out / toward the boom, yellow = rest of main, magenta = jib", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (20, 20, 20), 1, cv2.LINE_AA)
cv2.imwrite(f"{H}/sail_grid.png", np.vstack([hd, top, g])); print("wrote")
