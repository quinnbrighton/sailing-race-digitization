"""Fit-free observations for every sequence detection: mast length from the luff keypoints (+ masthead tip), calibrated
to the solver's luff (x 1/1.115, IQR +-2.5%), mast foot = lowest luff keypoint, heading from the DINO heading head
(approved-only training), image direction -> camera ground frame with a fixed 15 deg elevation. Writes records in the
joint-solve format seq_track3 reads, plus full-frame keypoints for the video.   usage: seq_dino_obs.py OUT.pkl KP.pkl"""
import sys, os, pickle, numpy as np, torch, torch.nn.functional as F
os.environ.setdefault("XFORMERS_DISABLED", "1"); sys.argv_ = sys.argv[:]
OUT_R, OUT_K = sys.argv[1], sys.argv[2]
src = open("heading_probe.py").read(); exec(compile(src[:src.index("hd = Head().to(dev); opt")], "hp_setup", "exec"))
hd = Head().to(dev); hd.load_state_dict(torch.load(os.environ.get("HEAD_W", f"{H}/heading_probe.pt"))); hd.eval()
NT = pickle.load(open(os.environ["RETRACK"], "rb")) if os.environ.get("RETRACK") else None
E0 = 15.0; CAL = 1.115; TMAX = int(os.environ.get("TMAX", "150"))
meta = pickle.load(open(f"{HS}/seq_meta.pkl", "rb")); Zm = np.load(f"{HS}/main_points_v2.npz"); D, LU = Zm["D"], Zm["luff"]; ci = {int(c): n for n, c in enumerate(Zm["crops"])}
TIP = np.load(f"{HS}/crops224_tips.npy"); X = np.load(f"{HS}/crops224.npy", mmap_mode="r")
cs = [c for c in range(len(meta)) if meta[c]["gfi"] < TMAX and c in ci and (NT is None or c in NT)]; P = []
with torch.no_grad():
    for b in range(0, len(cs), 64): P.append(hd(tokens([X[c] for c in cs[b:b + 64]]))[0].cpu().numpy())
P = np.concatenate(P); recs, kps = [], {}; e = np.radians(E0)
for c, pv in zip(cs, P):
    m = meta[c]; q = D[ci[c]][LU]; ok = ~np.isnan(q[:, 0])
    if ok.sum() < 2: continue
    q = q[ok]; top = q[np.argmin(q[:, 1])]; bot = q[np.argmax(q[:, 1])]
    if TIP[c, 2] >= 0.6 and TIP[c, 1] < top[1]: top = TIP[c, :2]
    lpx = np.linalg.norm(top - bot)/CAL
    if lpx < 8: continue
    v = pv/max(np.linalg.norm(pv), 1e-9); g = np.array([v[0], -v[1]/np.sin(e)]); g /= np.linalg.norm(g)
    recs.append(dict(track=(NT[c] if NT else m["track"]), c=c, luff_px=float(lpx), mast_foot_crop=bot.tolist(), elev=E0, elev_frame=float("nan"), good=True, fwd_cam=[float(g[0]), 0.0, float(g[1]/np.cos(e))], conf=float(np.linalg.norm(pv))))
    full = lambda Q: np.stack([m["cx"] + (Q[:, 0] - 112)/m["sc"], m["cy"] + (Q[:, 1] - 112)/m["sc"]], 1)
    allp = D[ci[c]]; allp = allp[~np.isnan(allp[:, 0])]
    kps[c] = dict(luff=full(q), pts=full(allp), top=full(top[None])[0], foot=full(bot[None])[0], img_dir=v, t=m["gfi"], track=(NT[c] if NT else m["track"]))
pickle.dump(recs, open(OUT_R, "wb")); pickle.dump(kps, open(OUT_K, "wb"))
print(f"{len(recs)} fit-free observations of {len(cs)} detections in frames < {TMAX}; tracks {len({r['track'] for r in recs})}")
