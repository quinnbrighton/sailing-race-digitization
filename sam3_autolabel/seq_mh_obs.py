"""Fast path: one DINO pass per crop with the multi-head -> fit-free observations (mast length, mast foot, heading) and
keypoints, replacing tips/masks/class/landmarks/main points + seq_dino_obs.   usage: seq_mh_obs.py OUT_OBS.pkl OUT_KPS.pkl"""
import sys, os, pickle, numpy as np, torch
OUT_R, OUT_K = sys.argv[1], sys.argv[2]; sys.argv = ["x"]
MHSRC = open("multihead.py").read(); exec(compile(MHSRC[:MHSRC.index("N = f\"{W}/harvest_night\"")], "mh0", "exec")); exec(compile(MHSRC[MHSRC.index("class MH"):MHSRC.index("def aug")], "mh1", "exec"))
net = MH().to(dev); net.load_state_dict(torch.load(f"{W}/harvest_night/multihead.pt")); net.eval()
HPSRC = open("heading_probe.py").read(); _ns = {"nn": torch.nn, "F": torch.nn.functional, "torch": torch}; exec(compile(HPSRC[HPSRC.index("class Head"):HPSRC.index("hd = Head()")], "hd", "exec"), _ns)
HDNET = _ns["Head"]().to(dev); HDNET.load_state_dict(torch.load(f"{H}/heading_probe_disc_nouser.pt")); HDNET.eval()   # dedicated heading head, same DINO tokens
SD = os.environ["SEQ_DIR"]; TMAX = int(os.environ.get("TMAX", "150")); meta = pickle.load(open(f"{SD}/seq_meta.pkl", "rb")); X = np.load(f"{SD}/crops224.npy", mmap_mode="r")
NT = pickle.load(open(os.environ["RETRACK"], "rb")) if os.environ.get("RETRACK") else None
cs = [c for c in range(len(meta)) if meta[c]["gfi"] < TMAX and (NT is None or c in NT)]; H_, S_, K_ = [], [], []
with torch.no_grad():
    for b in range(0, len(cs), 64):
        tk = tokens([X[c] for c in cs[b:b + 64]]); _, s, k = net(tk); h = HDNET(tk)[0]; H_.append(h.cpu().numpy()); S_.append(s.cpu().numpy()); K_.append(k.cpu().numpy())
H_, S_, K_ = np.concatenate(H_), np.concatenate(S_), np.concatenate(K_); e = np.radians(15.0); recs, kps = [], {}
for c, h, s, k in zip(cs, H_, S_, K_):
    m = meta[c]; lpx = float(np.exp(s)); v = h/max(np.linalg.norm(h), 1e-9); g = np.array([v[0], -v[1]/np.sin(e)]); g /= np.linalg.norm(g)
    if lpx < 8: continue
    recs.append(dict(track=(NT[c] if NT else m["track"]), c=c, luff_px=lpx, mast_foot_crop=[float(k[0]), float(k[1])], elev=15.0, elev_frame=float("nan"), good=True, fwd_cam=[float(g[0]), 0.0, float(g[1]/np.cos(e))]))
    full = lambda q: np.array([m["cx"] + (q[0] - 112)/m["sc"], m["cy"] + (q[1] - 112)/m["sc"]])
    kps[c] = dict(luff=np.zeros((0, 2)), pts=np.zeros((0, 2)), top=full(k[2:]), foot=full(k[:2]), img_dir=v, t=m["gfi"], track=(NT[c] if NT else m["track"]))
pickle.dump(recs, open(OUT_R, "wb")); pickle.dump(kps, open(OUT_K, "wb")); print(f"{len(recs)} observations from one DINO pass over {len(cs)} crops")
