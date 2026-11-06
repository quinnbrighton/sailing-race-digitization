"""Sequence harvest for a continuous video section, using only the frame images and our own pipeline: SAM 3 video
tracking with the 'sailboat' prompt (the harvest's segmenter) in overlapping chunks, identities linked across chunks by
mask IoU on the shared frames; per boat per frame the harvest's filters and the crop_cache 224 px convention.
Writes into harvest_seq/: crops224.npy, crops224_masks.npy (SAM), crops224_keys.pkl (0, frame, track), crops224_segment.npy
(track), seq_meta.pkl (frame name, box, crop->frame transform).
usage: seq_harvest.py FRAMES_DIR STEP [CHUNK]"""
import os, sys, glob, pickle, time, numpy as np, cv2, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sam3_label as S, part_seg as PS
FD, STEP = sys.argv[1], int(sys.argv[2]); CH = int(sys.argv[3]) if len(sys.argv) > 3 else 24; OV = 2
OUT = os.environ.get("SEQ_DIR", "/path/to/workspace/harvest_seq"); R = 224
paths = sorted(glob.glob(f"{FD}/*.jpg"))[::STEP]; print(f"{len(paths)} frames (every {STEP}) from {FD}", flush=True)
from transformers import Sam3VideoModel, Sam3VideoProcessor
cfg = __import__("transformers").Sam3VideoConfig.from_pretrained("facebook/sam3"); cfg.score_threshold_detection = 0.30; cfg.new_det_thresh = 0.45   # same as the harvest
sam = Sam3VideoModel.from_pretrained("facebook/sam3", config=cfg, dtype=torch.bfloat16, device_map="cuda").eval()
proc = Sam3VideoProcessor.from_pretrained("facebook/sam3")
crops, masks, keys, meta = [], [], [], []
gid = {}; nxt = [0]; prev_masks = {}                      # (chunk-local id) -> global track id; masks on the overlap frames
t0 = time.time()
for c0 in range(0, len(paths), CH - OV):
    cp = paths[c0:c0 + CH]
    if len(cp) < 3: break
    vid = S._frames_as_arrays(cp); objs = PS.objects_all(sam, proc, vid, "sailboat"); S._free("cuda")
    img0 = cv2.imread(cp[0]); Hh, Ww = img0.shape[:2]
    full = {fi: {o: cv2.resize(p.astype(np.float32), (Ww, Hh), interpolation=cv2.INTER_LINEAR) > 0.5 for o, p in per.items()} for fi, per in objs.items()}
    # link this chunk's ids to global tracks through the overlap frames (mask IoU)
    loc2g = {}
    for k in range(min(OV, len(cp))):
        gfi = c0 + k
        for o, m in full.get(k, {}).items():
            best = (0.5, None)
            for g_, pm in prev_masks.get(gfi, {}).items():
                iou = (m & pm).sum()/max((m | pm).sum(), 1)
                if iou > best[0]: best = (iou, g_)
            if best[1] is not None and o not in loc2g: loc2g[o] = best[1]
    for o in {o for per in full.values() for o in per}:
        if o not in loc2g: loc2g[o] = nxt[0]; nxt[0] += 1
    prev_masks = {}
    for fi in sorted(full):
        gfi = c0 + fi
        if gfi >= len(paths): continue
        if fi < OV and c0 > 0: continue                                                  # already harvested by the previous chunk
        img = cv2.imread(cp[fi]); union = np.zeros((Hh, Ww), bool)
        for m in full[fi].values(): union |= m
        if fi >= len(cp) - OV: prev_masks[gfi] = {loc2g[o]: m for o, m in full[fi].items()}
        for o, mf in full[fi].items():
            n, lab, st, _ = cv2.connectedComponentsWithStats(mf.astype(np.uint8), 8)
            if n < 2: continue
            i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); x, y, w, h = st[i, :4]
            if st[i, cv2.CC_STAT_AREA] < 1500 or w < 40 or h < 40: continue
            this = lab == i; oth = union & ~mf; keep = this & ~oth
            ys, xs = np.nonzero(keep); cx, cy = 0.5*(xs.min() + xs.max()), 0.5*(ys.min() + ys.max()); half = 0.5*max(xs.max() - xs.min(), ys.max() - ys.min())*1.25; sc = R/(2*half)
            A = np.array([[sc, 0, R/2 - sc*cx], [0, sc, R/2 - sc*cy]], np.float32)
            crops.append(cv2.warpAffine(img, A, (R, R), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
            masks.append(np.packbits(cv2.warpAffine(keep.astype(np.uint8), A, (R, R), flags=cv2.INTER_NEAREST) > 0))
            keys.append((0, gfi, loc2g[o])); meta.append(dict(frame=os.path.basename(cp[fi]), gfi=gfi, track=loc2g[o], cx=float(cx), cy=float(cy), sc=float(sc), box=(int(x), int(y), int(x + w), int(y + h)), h_px=int(h)))
    print(f"  frames {c0}-{c0 + len(cp) - 1}: {len(crops)} boat crops so far, {nxt[0]} tracks, {time.time() - t0:.0f}s", flush=True)
    np.save(f"{OUT}/crops224.npy", np.stack(crops)); np.save(f"{OUT}/crops224_masks.npy", np.stack(masks))
    pickle.dump(keys, open(f"{OUT}/crops224_keys.pkl", "wb")); pickle.dump(meta, open(f"{OUT}/seq_meta.pkl", "wb")); np.save(f"{OUT}/crops224_segment.npy", np.array([k[2] for k in keys]))
print(f"done: {len(crops)} boat crops, {nxt[0]} tracks over {len(paths)} frames", flush=True)
