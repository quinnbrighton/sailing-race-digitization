"""SAM boat mask for every cached crop, warped with the crop's own transform (same loop and filters as
crop_cache.py, so row i matches crops224.npy row i). For display only: greying out water in embedding maps."""
import pickle, numpy as np, cv2
from splat_cycle import crop_of_key
H = "/path/to/workspace/harvest_run"; S = 224
rows = pickle.load(open(f"{H}/more_rows.pkl", "rb")); keys = pickle.load(open(f"{H}/crops224_keys.pkl", "rb"))
out = []; ks = []
for c in rows:
    k = (int(c["win"]), int(c["frame"]), int(c["obj"])); got = crop_of_key(c)
    if got is None: continue
    boat, img, shp = got
    if boat.sum() < 2500: continue
    ys, xs = np.nonzero(boat); cx, cy = 0.5*(xs.min()+xs.max()), 0.5*(ys.min()+ys.max())
    half = 0.5*max(xs.max()-xs.min(), ys.max()-ys.min())*1.25; sc = S/(2*half)
    A = np.array([[sc, 0, S/2-sc*cx], [0, sc, S/2-sc*cy]], np.float32)
    out.append(np.packbits(cv2.warpAffine(boat.astype(np.uint8), A, (S, S), flags=cv2.INTER_NEAREST) > 0)); ks.append(k)
    if len(out) >= 20000: break
assert ks == [tuple(k) for k in keys], "order mismatch with crops224_keys.pkl"
np.save(f"{H}/crops224_masks.npy", np.stack(out)); print(f"{len(out)} masks, order matches crops224_keys")
