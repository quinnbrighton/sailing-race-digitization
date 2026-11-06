"""Scorecard for a stitched long track (stitch.py output). Nothing here is used by the solver, so it can judge it.
  dur        length of the track (s)
  ids/simul  track ids vs the most boats seen at once: 1.0 = every boat kept one id (fragmentation above 1)
  long       boats seen for > 30 s
  dino30     solved heading vs DINO's own image heading, fraction within 30 deg (image plane, all detections)
  fast       seen frames with speed > 4 m/s (dinghies upwind/reaching ~1-3 m/s)
  jump       seen frames whose position step implies > 3 m/s^2 change in velocity (seams, swaps)
usage: track_quality.py STITCHED_PREFIX [...]"""
import sys, pickle, numpy as np
SE = np.sin(np.radians(15.0))
for pre in sys.argv[1:]:
    S = pickle.load(open(f"{pre}.pkl", "rb")); K = pickle.load(open(f"{pre}_kps.pkl", "rb"))
    p, psi, seen, th, dt = S["p"], S["psi"], S["seen"], S["th"], S["dt"]; B, T = seen.shape; boats = list(S["boats"])
    simul = seen.sum(0).max(); real = int((seen.sum(1) >= 10).sum()); long_ = int((seen.sum(1)*dt > 30).sum())
    ag = []
    for kk in K.values():
        if kk["track"] not in boats or "img_dir" not in kk: continue
        k, t = boats.index(kk["track"]), kk["t"]
        if not (0 <= t < T): continue
        w = np.array([np.sin(psi[k, t]), np.cos(psi[k, t])]); ct, st = np.cos(th[t]), np.sin(th[t]); gc = np.array([ct*w[0] + st*w[1], -st*w[0] + ct*w[1]])
        im = np.array([gc[0], -gc[1]*SE]); im /= np.linalg.norm(im) + 1e-9; d = np.asarray(kk["img_dir"], float); d /= np.linalg.norm(d) + 1e-9
        ag.append(np.degrees(np.arccos(np.clip(im @ d, -1, 1))) < 30)
    v = np.diff(p, axis=1)/dt; sp = np.linalg.norm(v, axis=2); sv = seen[:, 1:] & seen[:, :-1]
    acc = np.linalg.norm(np.diff(v, axis=1), axis=2)/dt; sa = seen[:, 2:] & seen[:, 1:-1] & seen[:, :-2]
    print(f"{pre.split('/')[-1]:24s} dur {T*dt:5.0f} s | ids(>=5 s) {real:3d} / simul {simul:2d} = {real/max(simul,1):.2f} (all ids {B}) | long {long_:2d} | dino30 {np.mean(ag):.3f} (n {len(ag)}) | fast {np.mean(sp[sv] > 4):.3f} | jump {np.mean(acc[sa] > 3):.3f}")
