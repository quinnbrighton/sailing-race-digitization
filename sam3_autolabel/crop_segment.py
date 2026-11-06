"""Re-segment each boat on its own crop, instead of on the whole frame.

SAM 3 returns its fields at a fixed 288x288 regardless of input size. Run on
a 1920x1080 frame, a boat 190 px wide occupies about 28 px of that field, so
the mask that reaches the fitter has been upsampled ~7x and its edges are
blocky -- which is precisely the evidence the sail/hull split needs. Run on a
~250 px crop instead, the same 288x288 is finer than the pixels, and the mask
comes back at the image's own resolution.
"""
from __future__ import annotations

import argparse, pickle, tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

import part_seg as PS
import sam3_label as S


def load_sam(device="cuda"):
    from transformers import Sam3VideoModel, Sam3VideoProcessor
    mid = "facebook/sam3"
    proc = Sam3VideoProcessor.from_pretrained(mid)
    model = Sam3VideoModel.from_pretrained(mid, torch_dtype=torch.bfloat16).to(device)
    model.eval()
    return model, proc


def segment_crop(model, proc, img, device="cuda", pad=0.25):
    """Boat / hull / sail fields for one crop, at the crop's own resolution."""
    h, w = img.shape[:2]
    py, px = int(h * pad), int(w * pad)
    big = cv2.copyMakeBorder(img, py, py, px, px, cv2.BORDER_REPLICATE)
    vid = S._frames_as_arrays([big, big, big]) if not isinstance(big, np.ndarray) \
        else np.stack([big, big, big])
    out = {}
    objs = PS.objects_all(model, proc, vid, "sailboat", frames=[1], device=device)
    per = objs.get(1, {})
    H, W = big.shape[:2]
    def up(f):
        return cv2.resize(np.asarray(f, np.float32), (W, H),
                          interpolation=cv2.INTER_CUBIC).clip(0, 1)
    boat = np.zeros((H, W), np.float32)
    for f in per.values():
        boat = np.maximum(boat, up(f))
    out["boat"] = boat[py:py + h, px:px + w]
    for pr in ("hull", "sail"):
        heat = PS.heat_all(model, proc, vid, pr, frames=[1], device=device)
        f = heat.get(1)
        out[pr] = (up(f) if f is not None else np.zeros((H, W), np.float32)
                   )[py:py + h, px:px + w]
    return out


def edge_sharpness(f):
    """Mean |gradient| on the 0.5 contour: higher = crisper boundary."""
    f = np.asarray(f, np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, 3)
    g = np.hypot(gx, gy)
    band = (f > 0.35) & (f < 0.65)
    return float(g[band].mean()) if band.sum() > 20 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rs = pickle.load(open(a.inp, "rb"))
    rng = np.random.default_rng(a.seed)
    px = np.array([int(np.unpackbits(r["boat"])[:int(np.prod(r["shape"]))].sum())
                   for r in rs])
    cand = np.where(px > 4000)[0]
    idx = rng.permutation(cand)[:a.n]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, proc = load_sam(dev)
    out = []
    for j, i in enumerate(idx):
        r = rs[i]
        img = cv2.imdecode(np.frombuffer(r["jpg"], np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        f = segment_crop(model, proc, img, dev)
        old_sail = r["sail_u8"].astype(np.float32) / 255.0
        old_hull = r["hull_u8"].astype(np.float32) / 255.0
        shp = tuple(r["shape"])
        n = int(np.prod(shp))
        old_boat = np.unpackbits(r["boat"])[:n].reshape(shp).astype(np.float32)
        rec = dict(i=int(i), img=img, new=f,
                   old=dict(boat=old_boat, hull=old_hull, sail=old_sail))
        out.append(rec)
        print(f"[{j+1}/{len(idx)}] crop {img.shape[1]}x{img.shape[0]}  "
              f"edge sharpness sail {edge_sharpness(old_sail):.3f} -> "
              f"{edge_sharpness(f['sail']):.3f}", flush=True)
    pickle.dump(out, open(a.out, "wb"))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
