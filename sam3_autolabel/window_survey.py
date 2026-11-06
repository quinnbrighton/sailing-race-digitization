"""Survey every 10 s window of the race video for what a solve needs: an AERIAL race shot with several small sailboats.
Two frames per window (f0, f0+10 s) through the distilled sailboat detector (score >= 0.5): boat count, median box height,
and whether any box is close-up size (> 400 px tall: chase-boat camera). Writes a list of dicts.
usage: window_survey.py OUT.pkl"""
import sys, pickle, numpy as np, cv2, torch, torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
W = "/path/to/workspace"; OUT = sys.argv[1]; dev = "cuda"
net = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None)
net.roi_heads.box_predictor = FastRCNNPredictor(net.roi_heads.box_predictor.cls_score.in_features, 2)
sd = torch.load(f"{W}/harvest_night/sail_det.pt", map_location="cpu"); net.load_state_dict(sd.get("model", sd) if isinstance(sd, dict) else sd); net.to(dev).eval()
cap = cv2.VideoCapture(f"{W}/video.mp4"); NF = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); out = []
for f0 in range(600, NF - 1200, 600):
    rec = dict(f0=f0, n=[], h=[], close=False)
    for f in (f0, f0 + 600):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
        if not ok: continue
        x = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255).to(dev)
        with torch.no_grad(): o = net([x])[0]
        b = o["boxes"][o["scores"] >= 0.5].cpu().numpy(); hh = b[:, 3] - b[:, 1] if len(b) else np.zeros(0)
        rec["n"].append(int((hh < 250).sum())); rec["h"] += hh.tolist(); rec["close"] |= bool((hh > 400).any())
    out.append(rec)
    if len(out) % 100 == 0: print(f"{len(out)} windows, at frame {f0}", flush=True); pickle.dump(out, open(OUT, "wb"))
pickle.dump(out, open(OUT, "wb")); print("done", len(out))
