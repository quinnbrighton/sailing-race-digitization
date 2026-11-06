"""Data for the long-track replay page: per stitched track, every boat's position/heading per solve frame, the drone, buoys,
chunk boundaries with their status, scorecard numbers, and 6 video frames with each boat's id at its mast.
usage: gen_long_tracks.py OUT.json SEED [SEED ...]"""
import sys, os, pickle, json, base64, numpy as np, cv2
W = "/path/to/workspace"; N = f"{W}/harvest_night"; OUT = sys.argv[1]; SEEDS = [s if ":" in s else int(s) for s in sys.argv[2:]]   # "name:PREFIX:VIDEO:FPS_STEP" = a whole-video solve (e.g. the Brown practice race)
PAL = ["#e4572e", "#2e86ab", "#3bb273", "#f3a712", "#a23b72", "#00a6a6", "#7768ae", "#e07a5f", "#5c8001", "#c1121f", "#457b9d", "#bc6c25"]
cap = cv2.VideoCapture(f"{W}/video.mp4")
def rgb(h): return tuple(int(h[i:i + 2], 16) for i in (5, 3, 1))
tracks = []
for seed in SEEDS:
    whole = isinstance(seed, str)
    if whole: name, pre, vid, fstep = seed.split(":"); fstep = int(fstep); vcap = cv2.VideoCapture(vid)
    else: pre = f"{N}/stitched_{seed}m"; vcap = cap; fstep = 30; name = None
    S = pickle.load(open(f"{pre}.pkl", "rb")); K = pickle.load(open(f"{pre}_kps.pkl", "rb"))
    p, psi, seen, c, th, dt = S["p"], S["psi"], S["seen"], S["c"], S["th"], S["dt"]; B, T = seen.shape; boats = list(S["boats"])
    keep = [k for k in range(B) if seen[k].sum() >= 20]
    # chunk boundaries: from chunk_dirs and their start frames
    dirs = S.get("chunk_dirs", []); starts = []
    for D in dirs:
        name = os.path.basename(D); real = os.path.realpath(D)
        f0 = int(open(f"{real}/F0").read()) if os.path.exists(f"{real}/F0") else None
        starts.append(name)
    chain = {}
    for f in (f"{N}/ext_{seed}_chain.txt", f"{N}/ext_{seed}_back.txt"):
        if os.path.exists(f):
            for l in open(f).read().split("\n"):
                if l.strip(): r = l.split(); chain[r[0]] = int(r[1])
    F0 = None; chunks = []
    for D in dirs:
        b = os.path.basename(D); key = "0" if b.startswith("race_seg") else b.split(f"ext_{seed}_")[-1]
        f0 = seed if key == "0" else chain.get(key)
        if f0 is None: continue
        lab = pickle.load(open(f"{D}/labels.pkl", "rb")) if os.path.exists(f"{D}/labels.pkl") else []
        st = "carried" if os.path.exists(f"{D}/CARRIED") else ("pass" if any(x["ok"] for x in lab) else "fail")
        chunks.append(dict(f0=f0, status=st, n=sum(x["ok"] for x in lab)))
    if whole:                                                                          # whole-video solve: chunks are harvest windows, all solved jointly
        chunks = [dict(f0=int(os.path.basename(D).split("_")[-1]), status="pass", n=0) for D in dirs]
    F0 = min(ch["f0"] for ch in chunks) if not whole else 0; 
    for ch in chunks: ch["t"] = (ch["f0"] - F0)//fstep
    sp = np.linalg.norm(np.diff(p, axis=1), axis=2)/dt; sv = seen[:, 1:] & seen[:, :-1]
    acc = np.linalg.norm(np.diff(np.diff(p, axis=1)/dt, axis=1), axis=2)/dt; sa = seen[:, 2:] & seen[:, 1:-1] & seen[:, :-2]
    bt = []
    for j, k in enumerate(keep):
        ts = np.nonzero(seen[k])[0]
        bt.append(dict(id=int(boats[k]), color=PAL[j % len(PAL)], t0=int(ts[0]), t1=int(ts[-1]),
                       x=[round(float(v), 1) for v in p[k, :, 0]], y=[round(float(v), 1) for v in p[k, :, 1]],
                       h=[round(float(np.degrees(v)) % 360, 0) for v in psi[k]], seen=[int(v) for v in seen[k]],
                       v=round(float(np.median(sp[k][sv[k]])), 2) if sv[k].any() else None))
    col = {int(boats[k]): PAL[j % len(PAL)] for j, k in enumerate(keep)}
    frames = []
    for t in np.linspace(2, T - 3, 6).astype(int):
        vcap.set(cv2.CAP_PROP_POS_FRAMES, F0 + fstep*int(t)); ok, im = vcap.read()
        if not ok: continue
        for kk in K.values():
            if kk["t"] == t and kk["track"] in col:
                a, b_ = np.asarray(kk["foot"]).astype(int), np.asarray(kk["top"]).astype(int); cl = rgb(col[kk["track"]])
                cv2.line(im, tuple(a), tuple(b_), cl, 4); cv2.circle(im, tuple(a), 7, cl, -1)
                cv2.putText(im, str(kk["track"]), (int(b_[0]) + 6, int(b_[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 5); cv2.putText(im, str(kk["track"]), (int(b_[0]) + 6, int(b_[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.1, cl, 2)
        im = cv2.resize(im[:700], (640, 373)); ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 62])
        frames.append(dict(t=int(t), img="data:image/jpeg;base64," + base64.b64encode(buf).decode()))
    bq = S.get("buoys"); 
    fps = 30.0*fstep/15 if whole else 60.0
    tracks.append(dict(seed=name or seed, label=name, race_min=round(F0/fps/60, 2), end_min=round((F0 + fstep*(T - 1))/fps/60, 2), dt=dt, T=T, boats=bt,
                       drone=dict(x=[round(float(v), 1) for v in c[:, 0]], y=[round(float(v), 1) for v in c[:, 1]], th=[round(float(np.degrees(v)), 1) for v in th]),
                       buoys=[[round(float(b[0]), 1), round(float(b[1]), 1)] for b in (bq if bq is not None else [])], chunks=chunks, frames=frames,
                       stats=dict(dur=round(T*dt), fast=round(float(np.mean(sp[sv] > 4)), 3), jump=round(float(np.mean(acc[sa] > 3)), 3), long=int((seen.sum(1)*dt > 30).sum()),
                                  ids=int((seen.sum(1) >= 10).sum()), simul=int(seen.sum(0).max()), fleet_v=round(float(np.median(sp[sv])), 2))))
    print(f"{seed}: {T*dt:.0f} s, {len(bt)} boats, {len(chunks)} chunks, {len(frames)} frames")
json.dump(dict(tracks=tracks), open(OUT, "w"), separators=(",", ":"))
print("wrote", OUT, os.path.getsize(OUT)//1024, "KB")
