"""How close does a fast COCO detector get to SAM 3's sailboat boxes? Per segment frame: recall / precision at IoU >= 0.5
against SAM boxes, and seconds per frame.   usage: det_vs_sam.py SEG_DIR [SEG_DIR ...]"""
import sys, glob, pickle, time, numpy as np, cv2, torch, torchvision
dev = "cuda"; W_ = torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
net = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=W_, box_score_thresh=0.2).to(dev).eval(); BOAT = 9   # COCO 'boat'
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); I = ix*iy
    return I/((a[2] - a[0])*(a[3] - a[1]) + (b[2] - b[0])*(b[3] - b[1]) - I + 1e-9)
for D in sys.argv[1:]:
    meta = pickle.load(open(f"{D}/seq_meta.pkl", "rb")); frames = sorted(glob.glob(f"{D}/frames/*.jpg")); tp = fn = fp = 0; dt = 0
    for t, fpth in enumerate(frames):
        img = cv2.imread(fpth); gt = [x["box"] for x in meta if x["gfi"] == t]
        x = torch.from_numpy(img[..., ::-1].copy()).permute(2, 0, 1).float().div(255).to(dev); t0 = time.time()
        with torch.no_grad(): o = net([x])[0]
        torch.cuda.synchronize(); dt += time.time() - t0
        pb = [b.tolist() for b, l, s in zip(o["boxes"], o["labels"], o["scores"]) if l == BOAT and s > 0.3]
        used = set()
        for g in gt:
            m = max(range(len(pb)), key=lambda j: iou(g, pb[j]), default=None)
            if m is not None and iou(g, pb[m]) >= 0.5 and m not in used: tp += 1; used.add(m)
            else: fn += 1
        fp += len(pb) - len(used)
    print(f"{D.split('/')[-1]}: SAM boxes {tp + fn}; COCO detector recall {tp/max(tp + fn, 1):.2f}, precision {tp/max(tp + fp, 1):.2f}; {dt/len(frames)*1000:.0f} ms/frame ({dt:.1f} s for the segment vs ~100 s SAM)")
