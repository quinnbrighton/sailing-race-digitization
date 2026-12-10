"""Harvest boat crops with long tracks from a whole video, for self-supervised training. No SAM, no labels.

Reads the video straight through at --step frames, runs the distilled sailboat detector (harvest_night/sail_det.pt),
links boxes into tracks (IoU + constant velocity, Hungarian), and writes 224 px crops in the corpus convention
(square on the box x1.25). Work is cut into --seg-frames pieces; each finished piece writes its own shard and is
skipped on a rerun, so the job can be killed and restarted.

Kept: tracks with >= --min-track crops, boxes >= --min-h px tall, at most --per-track crops per track (evenly spaced).
Shard: OUT/seg_<first frame>.npz with jpg (all crops as JPEG q93 bytes, concatenated) + off (N+1 offsets), keys (N,3) =
(segment id, sample index, track id), box (N,4), src_frame (N,). load_shard() decodes it. JPEG keeps 46k crops under
1 GB where raw arrays would need 7.   usage: big_harvest.py --video V --out DIR [--step 15] [--every 1]
"""
import argparse, glob, os, time
import numpy as np, cv2, torch, torchvision
from scipy.optimize import linear_sum_assignment
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

W = "/path/to/workspace"; R = 224


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1])); inter = ix*iy
    return inter/((a[2] - a[0])*(a[3] - a[1]) + (b[2] - b[0])*(b[3] - b[1]) - inter + 1e-9)


def link(tracks: list, boxes: list, k: int, next_id: int, max_gap: int = 4, max_cost: float = 0.7) -> tuple:
    """Assign this sample's boxes to live tracks (predicted by constant velocity); unmatched boxes start tracks.
    Returns (track id per box, next free id). Mutates tracks."""
    live = [t for t in tracks if k - t["last"] <= max_gap]; ids = [None]*len(boxes)
    if live and boxes:
        C = np.array([[1 - iou(t["box"] + t["vel"]*(k - t["last"]), b) for b in boxes] for t in live])
        for i, j in zip(*linear_sum_assignment(C)):
            if C[i, j] < max_cost:
                t = live[i]; dt = k - t["last"]; t["vel"] = 0.5*t["vel"] + 0.5*(boxes[j] - t["box"])/dt; t["box"] = boxes[j]; t["last"] = k; ids[j] = t["id"]
    for j, b in enumerate(boxes):
        if ids[j] is None: tracks.append({"id": next_id, "box": b, "vel": np.zeros(4), "last": k}); ids[j] = next_id; next_id += 1
    return ids, next_id


def crop_of(img: np.ndarray, b: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = b; cx, cy = 0.5*(x0 + x1), 0.5*(y0 + y1); half = 0.5*max(x1 - x0, y1 - y0)*1.25; sc = R/(2*half)
    A = np.array([[sc, 0, R/2 - sc*cx], [0, sc, R/2 - sc*cy]], np.float32)
    return cv2.warpAffine(img, A, (R, R), flags=cv2.INTER_CUBIC if sc > 1 else cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def select(rows: list, min_track: int, per_track: int) -> list:
    """rows: (sample k, track id, box, crop). Keep tracks with >= min_track rows, thinned evenly to per_track."""
    by = {}
    for r in rows: by.setdefault(r[1], []).append(r)
    out = []
    for v in by.values():
        if len(v) < min_track: continue
        v.sort(key=lambda r: r[0]); idx = np.unique(np.linspace(0, len(v) - 1, min(per_track, len(v))).round().astype(int)); out += [v[i] for i in idx]
    return out


def pack(crops: list) -> tuple:
    """JPEG-encode crops into one byte blob plus offsets."""
    enc = [cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes() for c in crops]
    off = np.zeros(len(enc) + 1, np.int64); off[1:] = np.cumsum([len(e) for e in enc])
    return np.frombuffer(b"".join(enc), np.uint8), off


def load_shard(path: str) -> tuple:
    """(crops (N,224,224,3) BGR uint8, keys, box, src_frame) of one shard."""
    z = np.load(path); off = z["off"]; blob = z["jpg"]
    crops = np.stack([cv2.imdecode(blob[off[i]:off[i + 1]], cv2.IMREAD_COLOR) for i in range(len(off) - 1)]) if len(off) > 1 else np.zeros((0, R, R, 3), np.uint8)
    return crops, z["keys"], z["box"], z["src_frame"]


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--video", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=int, default=15); ap.add_argument("--seg-frames", type=int, default=9000); ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--thr", type=float, default=0.6); ap.add_argument("--min-h", type=int, default=60); ap.add_argument("--min-track", type=int, default=8); ap.add_argument("--per-track", type=int, default=40)
    ap.add_argument("--every", type=int, default=1, help="process one segment in this many (spreads a fixed budget over a long video)")
    ap.add_argument("--max-crops", type=int, default=20000); ap.add_argument("--time-budget", type=float, default=1e9)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True); dev = "cuda"
    net = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None)
    net.roi_heads.box_predictor = FastRCNNPredictor(net.roi_heads.box_predictor.cls_score.in_features, 2)
    net.load_state_dict(torch.load(f"{W}/harvest_night/sail_det.pt", map_location="cpu")); net = net.to(dev).eval()
    cap = cv2.VideoCapture(a.video); nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); end = nf if a.end < 0 else min(a.end, nf)
    have = sum(len(np.load(f)["keys"]) for f in glob.glob(f"{a.out}/seg_*.npz"))
    for s0 in range(a.start, end, a.seg_frames):
        done = f"{a.out}/seg_{s0:08d}.npz"
        if os.path.exists(done) or (s0//a.seg_frames) % a.every: continue
        if have >= a.max_crops or time.time() - t0 > a.time_budget: break
        cap.set(cv2.CAP_PROP_POS_FRAMES, s0); tracks = []; nid = 0; rows = []; prev = None; ncut = 0
        for k in range((min(s0 + a.seg_frames, end) - s0)//a.step):
            ok, img = cap.read()
            for _ in range(a.step - 1): cap.grab()
            if not ok: break
            small = cv2.resize(img, (64, 36), interpolation=cv2.INTER_AREA).astype(np.int16)
            if prev is not None and np.abs(small - prev).mean() > 25: tracks = []; ncut += 1          # shot change: never link across it
            prev = small
            x = torch.from_numpy(np.ascontiguousarray(img[..., ::-1])).permute(2, 0, 1).float().div(255).to(dev)
            with torch.no_grad(): o = net([x])[0]
            B = [b for b, s in zip(o["boxes"].cpu().numpy(), o["scores"].cpu().numpy()) if s >= a.thr and (b[3] - b[1]) >= a.min_h and (b[2] - b[0]) >= 30]
            ids, nid = link(tracks, B, k, nid)
            for b, i in zip(B, ids): rows.append((k, i, b, crop_of(img, b)))
        keep = select(rows, a.min_track, a.per_track); seg_id = s0//a.seg_frames
        blob, off = pack([r[3] for r in keep])
        np.savez(done + ".tmp.npz", jpg=blob, off=off,
                 keys=np.array([(seg_id, r[0], r[1]) for r in keep], np.int64).reshape(-1, 3), box=np.array([r[2] for r in keep], np.float32).reshape(-1, 4),
                 src_frame=np.array([s0 + r[0]*a.step for r in keep], np.int64))
        os.replace(done + ".tmp.npz", done); have += len(keep)
        print(f"segment {s0:8d}: {len(rows):5d} boxes in {nid:4d} tracks, {ncut} cuts -> kept {len(keep):5d} crops in {len(set(r[1] for r in keep)):3d} tracks   total {have}   {time.time() - t0:.0f}s", flush=True)
    print(f"HARVEST {'DONE' if have >= a.max_crops or s0 + a.seg_frames >= end else 'PAUSED'}: {have} crops in {a.out}", flush=True)


if __name__ == "__main__":
    main()
