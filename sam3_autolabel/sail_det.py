"""Fast sailboat detector distilled from SAM 3: Faster R-CNN MobileNetV3-FPN (COCO init), one class, trained on SAM's
boxes from every processed segment; split by segment. Reports recall/precision at IoU >= 0.5 vs SAM, box IoU, speed."""
import glob, os, pickle, time, numpy as np, cv2, torch, torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
dev = "cuda"; W = "/path/to/workspace"; N = f"{W}/harvest_night"; torch.manual_seed(0); rng = np.random.default_rng(0)
items = []
for D in sorted(glob.glob(f"{N}/seg_*")) + sorted(glob.glob(f"{N}/race_seg_*")):
    if not (os.path.exists(f"{D}/seq_meta.pkl") and os.path.isdir(f"{D}/frames")): continue
    meta = pickle.load(open(f"{D}/seq_meta.pkl", "rb")); frames = sorted(glob.glob(f"{D}/frames/*.jpg"))
    for t, f in enumerate(frames):
        bx = [x["box"] for x in meta if x["gfi"] == t]
        if bx: items.append((D, f, np.array(bx, np.float32)))
segs = sorted(set(i[0] for i in items)); test_seg = set(rng.choice(segs, max(2, len(segs)//6), replace=False))
tr = [i for i in items if i[0] not in test_seg]; te = [i for i in items if i[0] in test_seg]
print(f"{len(items)} frames / {len(segs)} segments ({sum(len(i[2]) for i in items)} SAM boxes); test {len(te)} frames from {len(test_seg)} segments", flush=True)
net = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT)
net.roi_heads.box_predictor = FastRCNNPredictor(net.roi_heads.box_predictor.cls_score.in_features, 2); net = net.to(dev)
opt = torch.optim.SGD([p for p in net.parameters() if p.requires_grad], lr=0.01, momentum=0.9, weight_decay=1e-4)
def load(f, bx, flip):
    img = cv2.imread(f)[..., ::-1]; b = bx.copy()
    if flip: img = img[:, ::-1]; w = img.shape[1]; b[:, [0, 2]] = w - b[:, [2, 0]]
    return torch.from_numpy(img.copy()).permute(2, 0, 1).float().div(255).to(dev), {"boxes": torch.from_numpy(b).to(dev), "labels": torch.ones(len(b), dtype=torch.int64, device=dev)}
net.train(); its = 2500
for it in range(its):
    if it == int(its*0.7): [g.__setitem__("lr", 0.001) for g in opt.param_groups]
    batch = [tr[j] for j in rng.integers(0, len(tr), 4)]; ims, tg = zip(*[load(f, b, rng.random() < 0.5) for _, f, b in batch])
    loss = sum(net(list(ims), list(tg)).values()); opt.zero_grad(); loss.backward(); opt.step()
    if it % 500 == 0: print(f"it {it} loss {loss.item():.3f}", flush=True)
torch.save(net.state_dict(), f"{N}/sail_det.pt")
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); I = ix*iy
    return I/((a[2] - a[0])*(a[3] - a[1]) + (b[2] - b[0])*(b[3] - b[1]) - I + 1e-9)
net.eval(); res = {th: [0, 0, 0] for th in (0.3, 0.5, 0.7, 0.9)}; ious = []; dt = 0
for _, f, gt in te:
    x, _ = load(f, gt, False); t0 = time.time()
    with torch.no_grad(): o = net([x])[0]
    torch.cuda.synchronize(); dt += time.time() - t0; pb = o["boxes"].cpu().numpy(); ps = o["scores"].cpu().numpy()
    for th in res:
        b = pb[ps >= th]; used = set()
        for g in gt:
            m = max(range(len(b)), key=lambda j: iou(g, b[j]), default=None)
            if m is not None and iou(g, b[m]) >= 0.5 and m not in used:
                res[th][0] += 1; used.add(m)
                if th == 0.5: ious.append(iou(g, b[m]))
            else: res[th][1] += 1
        res[th][2] += len(b) - len(used)
for th, (tp, fn, fp) in res.items(): print(f"score >= {th}: recall {tp/(tp + fn):.3f}, precision {tp/max(tp + fp, 1):.3f}")
print(f"box IoU with SAM (matched, score >= 0.5): median {np.median(ious):.3f}; speed {dt/len(te)*1000:.0f} ms/frame -> {dt/len(te)*40:.1f} s per 40-frame segment (SAM ~100 s)")
