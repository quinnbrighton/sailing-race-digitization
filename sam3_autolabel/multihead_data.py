"""Training data for a one-pass DINO multi-head (no keypoint pipeline, no solve): per crop
  scale  = mast length in crop px (keypoint measurement ONLY where it agrees with its frame's ground-plane line, |e| < 15%)
  foot, top = mast foot / masthead in crop px (same gate)
  heading = gated discovered label (image direction) where available
  mast  = masthead visible (tip score >= 0.6)
from every processed segment (harvest_seq shot 2, clip seg_*, race race_seg_*)."""
import glob, os, pickle, numpy as np
W = "/path/to/workspace"; N = f"{W}/harvest_night"; rows = []
dirs = [f"{W}/harvest_seq"] + sorted(glob.glob(f"{N}/seg_*")) + sorted(glob.glob(f"{N}/race_seg_*"))
for D in dirs:
    obsf = "dino_obs_v2_sf.pkl" if D.endswith("harvest_seq") else "dino_obs_sf.pkl"; kpf = "dino_kps_v2.pkl" if D.endswith("harvest_seq") else "dino_kps.pkl"
    if not (os.path.exists(f"{D}/{obsf}") and os.path.exists(f"{D}/{kpf}")): continue
    meta = pickle.load(open(f"{D}/seq_meta.pkl", "rb")); R = pickle.load(open(f"{D}/{obsf}", "rb")); K = pickle.load(open(f"{D}/{kpf}", "rb")); T = np.load(f"{D}/crops224_tips.npy")
    LB = {}
    for lf in ([f"{D}/labels.pkl"] if not D.endswith("harvest_seq") else [f"{D}/labels_shot2.pkl"]):
        if os.path.exists(lf):
            for d in pickle.load(open(lf, "rb")):
                if d["ok"]: LB[d["crop"]] = (d["dx"], d["dy"])
    for r in R:
        c = r["c"]; m = meta[c]; k = K.get(c)
        good_scale = not r.get("scale_fixed") and not r.get("contaminated") and k is not None and not k.get("fixed")
        tocrop = lambda q: [float(112 + (q[0] - m["cx"])*m["sc"]), float(112 + (q[1] - m["cy"])*m["sc"])]
        rows.append(dict(seq=D, crop=int(c), scale=float(r["luff_px"]) if good_scale else np.nan, foot=tocrop(k["foot"]) if good_scale else None, top=tocrop(k["top"]) if good_scale else None,
                         heading=LB.get(c), mast=bool(T[c, 2] >= 0.6)))
pickle.dump(rows, open(f"{N}/multihead_rows.pkl", "wb"))
n = len(rows); print(f"{n} crops from {len(set(r['seq'] for r in rows))} segments: scale/keypoint labels {sum(np.isfinite(r['scale']) for r in rows)}, heading labels {sum(r['heading'] is not None for r in rows)}, masthead visible {sum(r['mast'] for r in rows)}")
