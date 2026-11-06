"""Discovered heading labels from a buoy-anchored solve: for every observed boat-frame, the solved heading (= direction of
travel) projected into the image with that boat's viewing elevation. Gates: segment buoys agree (frac disagreeing <= 0.1),
range fits the mast (<= 15%), crop not contaminated, speed >= 0.5 m/s, a sailboat (implied mast >= 1.8 m).  usage: seg_labels.py TRACK.pkl OBS.pkl GEOM SEQ_DIR OUT.pkl"""
import sys, os, pickle, numpy as np
S = pickle.load(open(sys.argv[1], "rb")); R = pickle.load(open(sys.argv[2], "rb")); G = pickle.load(open(sys.argv[3], "rb")); SD = sys.argv[4]
from nonsail_tracks import flagged; NONSAIL = flagged(SD, S) if os.path.exists(f"{SD}/dino_kps.pkl") else {}   # coach / mark boats: antenna read as a mast
meta = pickle.load(open(f"{SD}/seq_meta.pkl", "rb")); T0 = S["t0"]; FOC = S["foc"]; p, c, th, lk, psi, seen, boats = S["p"], S["c"], S["th"], S["lk"], S["psi"], S["seen"], S["boats"]
br = S.get("buoy_resid", {}) or {}; frac_bad = np.mean([e > 3 for e in br.values()]) if br else 1.0
# heading agreement: DINO's heading (observation) vs the solved heading (= direction of travel), within 30 deg
agree = []
for r in R:
    m = meta[r["c"]]; t = m["gfi"] - T0
    if not (0 <= t < p.shape[1]) or r["track"] not in {b: 0 for b in boats}: continue
    k = list(boats).index(r["track"]); e = np.radians(15); f = np.array(r["fwd_cam"]); gd = np.array([f[0], f[2]*np.cos(e)]); gd /= np.linalg.norm(gd)
    w = np.array([np.sin(psi[k, t]), np.cos(psi[k, t])]); ct, st = np.cos(th[t]), np.sin(th[t]); gc = np.array([ct*w[0] + st*w[1], -st*w[0] + ct*w[1]])
    agree.append(np.degrees(np.arccos(np.clip(gd @ gc, -1, 1))) < 30)
rev = []                                                                              # staircase detector: left<->right reversals of significant turns per boat per minute
for k in range(len(boats)):
    h = psi[k][seen[k]]
    if len(h) < 6: continue
    dd = np.degrees(np.angle(np.exp(1j*np.diff(h)))); sg = np.sign(dd)*(np.abs(dd) > 4); sg = sg[sg != 0]; rev.append(np.sum(sg[1:] != sg[:-1])/(len(h)/120))
REV = float(np.median(rev)) if rev else 0.0; REV_MAX = float(__import__("os").environ.get("REV_MAX", "1.0"))
AGREE = float(np.mean(agree)) if agree else 0.0; AG_MIN = float(__import__("os").environ.get("AGREE_MIN", "0"))
out = []; bi = {b: k for k, b in enumerate(boats)}; v = np.linalg.norm(np.diff(p, axis=1), axis=-1)/S["dt"]
for r in R:
    m = meta[r["c"]]; t = m["gfi"] - T0
    if not (0 <= t < p.shape[1] - 1) or r["track"] not in bi: continue
    k = bi[r["track"]]; f = FOC*np.exp(lk[t]); dv = max(m["box"][3] - G["horizon_smooth"][m["gfi"]], 30); se = dv/np.hypot(dv, f)
    Z = FOC*3.556*np.cos(np.radians(15))/(r["luff_px"]/m["sc"])*np.exp(lk[t]); d = p[k, t] - c[t]; Zm = -np.sin(th[t])*d[0] + np.cos(th[t])*d[1]
    w = np.array([np.sin(psi[k, t]), np.cos(psi[k, t])]); ct, st = np.cos(th[t]), np.sin(th[t]); gc = np.array([ct*w[0] + st*w[1], -st*w[0] + ct*w[1]])
    im = np.array([gc[0], -gc[1]*se]); im /= np.linalg.norm(im)
    ok = REV <= REV_MAX and AGREE >= AG_MIN and frac_bad <= 0.1 and abs(Zm - Z)/Z <= 0.15 and not r.get("contaminated") and v[k, t] >= 0.5 and r["track"] not in NONSAIL
    out.append(dict(seq=SD, crop=int(r["c"]), dx=float(im[0]), dy=float(im[1]), cam=float(np.degrees(np.arctan2(gc[0], gc[1]))), ok=bool(ok), t=int(m["gfi"]), track=int(r["track"])))
if os.path.exists(f"{SD}/BROKEN"): os.remove(f"{SD}/BROKEN")                       # geometry known wrong (set below): stitching must not bridge it
_sp = np.linalg.norm(np.diff(S["p"], axis=1), axis=2)/S["dt"]; _sv = S["seen"][:, 1:] & S["seen"][:, :-1]
FLEET_V = float(np.median(_sp[_sv])) if _sv.any() else 0.0; MAX_V = float(os.environ.get("MAX_FLEET_SPEED", "3.5"))
if FLEET_V > MAX_V:                                                                    # dinghies: ~1-2.5 m/s upwind; a whole fleet at 4 m/s = the drone was solved as moving with it
    print(f"segment rejected: fleet median speed {FLEET_V:.2f} m/s > {MAX_V} (drone motion absorbed into the boats; too few fixed buoys)"); open(f"{SD}/BROKEN", "w").write("fleet speed\n")
    for o in out: o["ok"] = False
MIN_B = 1 if os.environ.get("PRIOR") else int(os.environ.get("MIN_BUOYS", "2"))     # a seed (no continuation prior) needs 2 fixed buoys: 1 pins position, not rotation
if len(br) < MIN_B and any(o["ok"] for o in out):
    print(f"segment rejected: {len(br)} buoy(s); a segment without a continuation prior needs >= {MIN_B}")
    for o in out: o["ok"] = False
MIN_FRAC = float(os.environ.get("MIN_PASS_FRAC", "0.2"))                            # a solve where few observations fit their masts has the wrong scale
if out and 0 < sum(o["ok"] for o in out) < MIN_FRAC*len(out):
    print(f"segment rejected: only {sum(o['ok'] for o in out)} of {len(out)} observations pass the per-observation gates (< {MIN_FRAC:.0%}): the solve's scale does not fit the masts"); open(f"{SD}/BROKEN", "w").write("scale\n")
    for o in out: o["ok"] = False
pickle.dump(out, open(sys.argv[5], "wb"))
ok = [o for o in out if o["ok"]]; cam = np.array([o["cam"] for o in ok])
print(f"labels: {len(ok)} of {len(out)} boat-frames pass the gates (segment buoys disagreeing {frac_bad:.2f}, heading agreement {AGREE:.2f}, turn reversals {REV:.1f}/boat/min, {len(br)} buoys); heading vs camera: away(<60) {np.mean(np.abs(cam) < 60) if len(cam) else 0:.2f}, side {np.mean((np.abs(cam) >= 60) & (np.abs(cam) < 120)) if len(cam) else 0:.2f}, toward {np.mean(np.abs(cam) >= 120) if len(cam) else 0:.2f}")
