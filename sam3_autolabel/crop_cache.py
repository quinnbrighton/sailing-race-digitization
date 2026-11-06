"""Cache every boat crop in the corpus at 224 px for self-supervised training.
Unlabelled by design: the masked-prediction objective needs only images."""
import argparse, pickle, time
import cv2, numpy as np
from splat_cycle import crop_of_key
ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); ap.add_argument("--min-px", type=int, default=2500)
ap.add_argument("--size", type=int, default=224); ap.add_argument("--max", type=int, default=20000); ap.add_argument("--out", required=True)
a = ap.parse_args(); t0 = time.time(); S = a.size
rows = pickle.load(open(a.rows, "rb")); imgs = []; keys = []
for c in rows:
    k = (int(c["win"]), int(c["frame"]), int(c["obj"]))
    got = crop_of_key(c)
    if got is None: continue
    boat, img, shp = got
    if boat.sum() < a.min_px: continue
    ys, xs = np.nonzero(boat); cx, cy = 0.5*(xs.min()+xs.max()), 0.5*(ys.min()+ys.max())
    half = 0.5*max(xs.max()-xs.min(), ys.max()-ys.min())*1.25; sc = S/(2*half)
    A = np.array([[sc, 0, S/2-sc*cx], [0, sc, S/2-sc*cy]], np.float32)
    imgs.append(cv2.warpAffine(img, A, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)); keys.append(k)
    if len(imgs) >= a.max: break
np.save(a.out, np.stack(imgs)); pickle.dump(keys, open(a.out.replace(".npy", "_keys.pkl"), "wb"))
print(f"{len(imgs)} crops cached ({len(imgs)*S*S*3/1e9:.1f} GB) in {time.time()-t0:.0f}s -> {a.out}")
