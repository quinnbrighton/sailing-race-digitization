"""Fast harvest (replaces SAM 3): distilled sailboat detector + IoU/constant-velocity Hungarian tracker; crops in the same
224 px convention as seq_harvest (square on the box, x1.25), same size filter. Writes crops224.npy, crops224_masks.npy (box
masks), crops224_keys.pkl, crops224_segment.npy, seq_meta.pkl into SEQ_DIR.   usage: fast_harvest.py FRAMES_DIR [score_thr]"""
import os, sys, glob, pickle, time, numpy as np, cv2, torch, torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from scipy.optimize import linear_sum_assignment
FD = sys.argv[1]; THR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5; OUT = os.environ["SEQ_DIR"]; R = 224; dev = "cuda"
net = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None); net.roi_heads.box_predictor = FastRCNNPredictor(net.roi_heads.box_predictor.cls_score.in_features, 2)
net.load_state_dict(torch.load("/path/to/workspace/harvest_night/sail_det.pt")); net = net.to(dev).eval()
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); I = ix*iy
    return I/((a[2] - a[0])*(a[3] - a[1]) + (b[2] - b[0])*(b[3] - b[1]) - I + 1e-9)
paths = sorted(glob.glob(f"{FD}/*.jpg")); crops, masks, keys, meta = [], [], [], []; tracks = []; nxt = 0; t0 = time.time()
SUB = int(os.environ.get("TRACK_SUB", "1"))                                              # track at SUB x the solve rate from the video (crops only on solve frames)
if SUB > 1:
    cap = cv2.VideoCapture(os.environ["VIDEO"]); F0 = int(os.environ["F0"]); cap.set(cv2.CAP_PROP_POS_FRAMES, F0); step = 30//SUB
    def frames():
        for k in range(len(paths)*SUB - (SUB - 1)):
            ok, im = cap.read()
            for _ in range(step - 1): cap.grab()
            if not ok: return
            yield k, im
else:
    def frames():
        for k, p_ in enumerate(paths): yield k, cv2.imread(p_)
for k, img in frames():
    gfi = k/SUB; pth = paths[min(int(gfi), len(paths) - 1)]; x = torch.from_numpy(img[..., ::-1].copy()).permute(2, 0, 1).float().div(255).to(dev)
    with torch.no_grad(): o = net([x])[0]
    B = [b for b, s in zip(o["boxes"].cpu().numpy(), o["scores"].cpu().numpy()) if s >= THR]
    B = [b for b in B if (b[2] - b[0]) >= 40 and (b[3] - b[1]) >= 40 and (b[2] - b[0])*(b[3] - b[1]) >= 1500]
    live = [t for t in tracks if gfi - t["last"] <= 4/SUB*SUB/1.0 and gfi - t["last"] <= 4]; pred = [t["box"] + t["vel"]*(gfi - t["last"]) for t in live]
    C = np.array([[1 - iou(p, b) for b in B] for p in pred]) if live and B else np.zeros((len(live), len(B)))
    ids = [None]*len(B)
    if live and B:
        ri, ci = linear_sum_assignment(C)
        for i, j in zip(ri, ci):
            if C[i, j] < 0.7:
                t = live[i]; dt = gfi - t["last"]; t["vel"] = 0.5*t["vel"] + 0.5*(B[j] - t["box"])/dt; t["box"] = B[j]; t["last"] = gfi; ids[j] = t["id"]
    for j, b in enumerate(B):
        if ids[j] is None: tracks.append(dict(id=nxt, box=b, vel=np.zeros(4), last=gfi)); ids[j] = nxt; nxt += 1
    if k % SUB: continue                                                                  # tracking-only frame
    gfi = k//SUB
    for j, b in enumerate(B):
        x0, y0, x1, y1 = b; cx, cy = 0.5*(x0 + x1), 0.5*(y0 + y1); half = 0.5*max(x1 - x0, y1 - y0)*1.25; sc = R/(2*half)
        A = np.array([[sc, 0, R/2 - sc*cx], [0, sc, R/2 - sc*cy]], np.float32)
        crops.append(cv2.warpAffine(img, A, (R, R), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        bm = np.zeros(img.shape[:2], np.uint8); cv2.rectangle(bm, (int(x0), int(y0)), (int(x1), int(y1)), 1, -1)
        masks.append(np.packbits(cv2.warpAffine(bm, A, (R, R), flags=cv2.INTER_NEAREST) > 0))
        keys.append((0, gfi, ids[j])); meta.append(dict(frame=os.path.basename(pth), gfi=gfi, track=ids[j], cx=float(cx), cy=float(cy), sc=float(sc), box=(int(x0), int(y0), int(x1), int(y1)), h_px=int(y1 - y0)))
np.save(f"{OUT}/crops224.npy", np.stack(crops)); np.save(f"{OUT}/crops224_masks.npy", np.stack(masks)); pickle.dump(keys, open(f"{OUT}/crops224_keys.pkl", "wb"))
pickle.dump(meta, open(f"{OUT}/seq_meta.pkl", "wb")); np.save(f"{OUT}/crops224_segment.npy", np.array([k[2] for k in keys]))
print(f"done: {len(crops)} boat crops, {nxt} tracks over {len(paths)} frames in {time.time() - t0:.1f} s", flush=True)
