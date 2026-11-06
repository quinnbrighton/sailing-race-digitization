"""Tight water + mesh-space regions for geo3d_bal(.npz / _heldout.npz).
water (part 0) = token centre outside the APPROVED decoder mask grown by 2 px (no one-token unlabelled band);
regions = k-means on mesh coordinates per part, fitted on the TRAINING views only (hull 8, main 16, jib 8), so a region
is the same physical patch of the boat on every boat. reg: -1 unknown, 0 water, 1..8 hull, 9..24 main, 25..32 jib.
Writes geo3d_reg.npz and geo3d_reg_heldout.npz (crops, part, xyz, bin, reg) and region_centroids.npz."""
import numpy as np, cv2
from scipy.cluster.vq import kmeans2
H = "/path/to/workspace/harvest_run"; R = 224
MD = np.load(f"{H}/crops224_masks_dec.npy", mmap_mode="r"); unpack = lambda v: np.unpackbits(v)[:R*R].reshape(R, R).astype(bool)
TI = ((np.stack(np.meshgrid(np.arange(32), np.arange(32), indexing="xy"), -1).reshape(-1, 2) + 0.5)*7.0).astype(int)
K = {1: 8, 2: 16, 3: 8}; OFF = {1: 1, 2: 9, 3: 25}
tr = dict(np.load(f"{H}/geo3d_bal.npz")); ho = dict(np.load(f"{H}/geo3d_bal_heldout.npz"))
cent = {}
for k in (1, 2, 3):
    A = tr["xyz"][tr["part"] == k].astype(np.float32); c_, _ = kmeans2(A, K[k], seed=0, minit="++"); cent[k] = c_
    print(f"part {k}: {len(A)} training tokens -> {K[k]} mesh regions; region size (median nn spacing) {np.median(np.sort(np.linalg.norm(c_[:, None] - c_[None], axis=-1), 1)[:, 1]):.2f} m")
np.savez(f"{H}/region_centroids.npz", hull=cent[1], main=cent[2], jib=cent[3])
for nm, Z in (("geo3d_reg", tr), ("geo3d_reg_heldout", ho)):
    part = Z["part"].copy(); reg = np.full(part.shape, -1, np.int16); nb = []
    for n, c in enumerate(Z["crops"]):
        boat = cv2.dilate(unpack(MD[int(c)]).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        out = ~boat[TI[:, 1], TI[:, 0]]; p = part[n]; p[(p <= 0) & out] = 0; p[(p == 0) & ~out] = -1; part[n] = p
        reg[n][p == 0] = 0
        for k in (1, 2, 3):
            s = p == k
            if s.any(): reg[n][s] = OFF[k] + np.linalg.norm(Z["xyz"][n][s][:, None].astype(np.float32) - cent[k][None], axis=-1).argmin(1)
        nb.append(len(set(reg[n][reg[n] > 0].tolist())))
    np.savez_compressed(f"{H}/{nm}.npz", crops=Z["crops"], part=part, xyz=Z["xyz"], bin=Z["bin"], reg=reg)
    print(f"{nm}: {len(part)} views; water tokens/view {np.mean((part == 0).sum(1)):.0f} (was {np.mean((Z['part'] == 0).sum(1)):.0f}); regions visible per view median {np.median(nb):.0f} of 32")
