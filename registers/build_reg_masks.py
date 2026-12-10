"""Label-free boat mask per crop for ibot_boats.py --boat-masks: stock DINOv3 patches that resemble the crop's summary token (automatic threshold),
keeping the piece nearest the crop centre. Packed 224 x 224 bits in crop order.   python build_reg_masks.py SET_DIR"""
from __future__ import annotations

import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

import dino_compat

R, G = 224, 28
MEAN = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)


def otsu(v: np.ndarray) -> float:
    t = np.sort(v); n = len(t); k = np.arange(1, n)
    c = np.cumsum(t)[:-1]
    return float(t[np.argmax(k * (n - k) * (c / k - (t.sum() - c) / (n - k)) ** 2)])


@torch.no_grad()
def main() -> None:
    d = sys.argv[1]
    x = np.load(f"{d}/crops224.npy", mmap_mode="r")
    m = dino_compat.build("v3").cuda().eval()
    out = np.lib.format.open_memmap(f"{d}/crops224_masks.npy", mode="w+", dtype=np.uint8, shape=(len(x), R * R // 8))
    yy, xx = np.mgrid[0:G, 0:G]
    share = []
    for s in range(0, len(x), 128):
        b = torch.from_numpy(np.ascontiguousarray(x[s:s + 128][..., ::-1])).cuda().permute(0, 3, 1, 2).float() / 255
        b = (F.interpolate(b, size=G * 16, mode="bilinear", align_corners=False) - MEAN) / STD
        o = m.forward_features(b)
        sim = (F.normalize(o["x_norm_patchtokens"].float(), dim=-1) @ F.normalize(o["x_norm_clstoken"].float(), dim=-1)[..., None])[..., 0].cpu().numpy()
        for q in range(len(sim)):
            on = (sim[q] > otsu(sim[q])).reshape(G, G)
            lab, nl = ndimage.label(on, np.ones((3, 3)))
            if nl:
                dist = [np.hypot(yy[lab == j] - G / 2, xx[lab == j] - G / 2).min() - 0.02 * (lab == j).sum() for j in range(1, nl + 1)]
                on = lab == 1 + int(np.argmin(dist))
            big = cv2.resize(on.astype(np.uint8), (R, R), interpolation=cv2.INTER_NEAREST)
            out[s + q] = np.packbits(big.ravel()); share.append(big.mean())
        if (s // 128) % 100 == 0:
            print(f"RESULT {s + len(sim)}/{len(x)}", flush=True)
    out.flush()
    print(f"RESULT masks written: boat covers a median {np.median(share):.0%} of the crop (5-95%: {np.quantile(share, .05):.0%}-{np.quantile(share, .95):.0%})")
    idx = np.linspace(0, len(x) - 1, 12).astype(int)
    tiles = []
    for i in idx:
        mk = np.unpackbits(out[i])[:R * R].reshape(R, R).astype(bool); t = np.asarray(x[i]).copy(); t[~mk] = (0.35 * t[~mk] + 0.65 * 255).astype(np.uint8); tiles.append(t)
    cv2.imwrite(f"{d}/masks_sample.jpg", np.vstack([np.hstack(tiles[:6]), np.hstack(tiles[6:])]))


if __name__ == "__main__":
    main()
