"""Re-segment every boat on its own crop, with the IMAGE-level SAM 3 API.

The harvest ran SAM on whole 1920x1080 frames. SAM returns its fields at a
fixed internal resolution, so a 190 px boat occupied about 28 px of it and
the mask that reached the fitter had been upsampled roughly 7x -- blocky
edges, exactly where the silhouette fit takes its evidence. Run on the boat's
own ~200 px crop, the same budget is finer than the pixels.

The video API was used before because the harvest needed tracking across
frames. Here each crop is independent, so the image model applies: no
session, no propagation, and crops batch, which is ~25x faster.

Resumable in chunks; each chunk writes its own shard.
"""
from __future__ import annotations

import argparse, glob, pickle, time
from pathlib import Path

import cv2
import numpy as np
import torch

PROMPTS = ("sailboat", "hull", "sail")


def fields(proc, model, imgs, prompt, dev, thr=0.4):
    """Per-crop soft field: max over instances of mask * score."""
    inp = proc(images=imgs, text=[prompt] * len(imgs), return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**inp)
    res = proc.post_process_instance_segmentation(
        out, threshold=thr, mask_threshold=0.5,
        target_sizes=[im.shape[:2] for im in imgs])
    fs = []
    for im, r in zip(imgs, res):
        f = np.zeros(im.shape[:2], np.float32)
        for m, s in zip(r["masks"], r["scores"]):
            m = np.asarray(m.cpu() if hasattr(m, "cpu") else m, bool)
            np.maximum(f, m.astype(np.float32) * float(s), out=f)
        fs.append(f)
    return fs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=400)
    a = ap.parse_args()
    from transformers import Sam3Model, Sam3Processor
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rs = pickle.load(open(a.inp, "rb"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Sam3Processor.from_pretrained("facebook/sam3")
    model = Sam3Model.from_pretrained("facebook/sam3",
                                      torch_dtype=torch.bfloat16).to(dev).eval()
    print(f"{len(rs)} boats, chunks of {a.chunk}", flush=True)

    t0 = time.time()
    for c0 in range(0, len(rs), a.chunk):
        dst = out / f"c{c0:06d}.pkl"
        if dst.exists():
            continue
        chunk = rs[c0:c0 + a.chunk]
        imgs, keep = [], []
        for r in chunk:
            im = cv2.imdecode(np.frombuffer(r["jpg"], np.uint8), cv2.IMREAD_COLOR)
            if im is None or im.shape[:2] != tuple(r["shape"]):
                continue
            imgs.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); keep.append(r)
        got = {p: [] for p in PROMPTS}
        for i in range(0, len(imgs), a.batch):
            b = imgs[i:i + a.batch]
            for p in PROMPTS:
                got[p].extend(fields(proc, model, b, p, dev))
        res = []
        for j, r in enumerate(keep):
            boat = got["sailboat"][j] > 0.5
            if boat.sum() < 40:
                continue
            res.append(dict(win=r["win"], frame=r["frame"], obj=r["obj"],
                            boat=np.packbits(boat), shape=tuple(r["shape"]),
                            hull_u8=(np.clip(got["hull"][j], 0, 1) * 255).astype(np.uint8),
                            sail_u8=(np.clip(got["sail"][j], 0, 1) * 255).astype(np.uint8)))
        dst.write_bytes(pickle.dumps(res))
        done = c0 + len(chunk)
        el = time.time() - t0
        print(f"[{done}/{len(rs)}] {el/60:.1f} min, "
              f"{el/max(done,1)*1000:.0f} ms/boat, "
              f"~{el/max(done,1)*(len(rs)-done)/60:.0f} min left", flush=True)
    print("CROP SAM DONE", flush=True)


if __name__ == "__main__":
    main()
