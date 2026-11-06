#!/bin/bash
# one segment: ids -> fit-free observations -> scale fix -> buoys -> geometry -> buoy-anchored solves (tack prior only if it is
# an upwind leg the buoys accept) -> discovered heading labels.   usage: seg_solve.sh SEG_DIR F0
set -e; cd /path/to/workspace/sam3_autolabel; export VIDEO=${VIDEO:-/path/to/workspace/video.mp4};   # buoy_tracks defaults to clip.mp4, a DIFFERENT video
 D=$1; F0=$2; HR=../harvest_run; NF=${NF:-40}; export SEQ_DIR=$D TMAX=$NF
_t=$(date +%s.%N)
python3 fix_swaps.py $D/retrack.pkl 2>&1 | grep -E "dropped|Traceback"
echo "TIMING fix_swaps.py $(echo "$(date +%s.%N) - $_t" | bc)"
_t=$(date +%s.%N)
HEAD_W=$HR/heading_probe_disc2.pt RETRACK=$D/retrack.pkl python3 seq_dino_obs.py $D/dino_obs.pkl $D/dino_kps.pkl 2>&1 | grep -E "observations|Traceback"
echo "TIMING seq_dino_obs.py $(echo "$(date +%s.%N) - $_t" | bc)"
_t=$(date +%s.%N)
python3 scale_fix.py $D/dino_obs.pkl $D/dino_kps.pkl $D/dino_obs_sf.pkl $D/scale_fix.pkl 2>&1 | grep -E "replaced|Traceback"
echo "TIMING scale_fix.py $(echo "$(date +%s.%N) - $_t" | bc)"
_t=$(date +%s.%N)
python3 geometry_fit.py $D/scale_fix.pkl $D/geom.pkl $D/scale_fix_smooth.pkl 0 $NF 2300 2>&1 | grep -E "geometry|Traceback"
echo "TIMING geometry_fit.py $(echo "$(date +%s.%N) - $_t" | bc)"
_t=$(date +%s.%N)
BUOY_CNN=../harvest_night/buoy_cnn.pt GEOM=$D/geom.pkl F0=$F0 THR=60 PERSIST=0.7 NBF=0 REQ_ISO=0 python3 buoy_tracks.py $D/buoys_strict.pkl 0 $NF 2>&1 | grep -E "candidates|Traceback"
echo "TIMING buoy_tracks.py $(echo "$(date +%s.%N) - $_t" | bc)"
_t=$(date +%s.%N)
BUOY_CNN=../harvest_night/buoy_cnn.pt GEOM=$D/geom.pkl F0=$F0 THR=50 PERSIST=0.5 NBF=0 REQ_ISO=0 python3 buoy_tracks.py $D/buoys_loose.pkl 0 $NF 2>&1 | grep -E "candidates|Traceback"
echo "TIMING buoy_tracks.py $(echo "$(date +%s.%N) - $_t" | bc)"
_t=$(date +%s.%N)
T0=0 T1=$NF python3 buoy_merge.py $D/buoys_strict.pkl $D/buoys_loose.pkl $D/buoys.pkl 2>&1 | grep -E "total|Traceback"
echo "TIMING buoy_merge.py $(echo "$(date +%s.%N) - $_t" | bc)"
_t=$(date +%s.%N)
FOC=2300 TMIN=0 ZOOM_MIN_BOATS=99 W_DTH=40 ROBUST_HD=1 python3 seq_track3.py $D/dino_obs_sf.pkl $D/init 2.0 2>&1 | grep -E "Traceback" || true
echo "TIMING seq_track3.py $(echo "$(date +%s.%N) - $_t" | bc)"
if [ -n "$PREV_DIR" ]; then python3 make_prior.py $PREV_DIR $D ${PREV_DD:-36} $D/prior.pkl 2>&1 | grep -E "continuation|Traceback" || true; [ -f $D/prior.pkl ] && [ $D/prior.pkl -nt $D/init.pkl ] && export PRIOR=$D/prior.pkl; fi   # continue the previous chunk's position/rotation/scale
if [ -n "$PREV_DIR" ]; then SPD=$(python3 -c "
import sys, numpy as np; sys.path.insert(0, '.'); from solve_choice import choose
b = choose('$PREV_DIR'); S = b[1]; sp = np.linalg.norm(np.diff(S['p'], axis=1), axis=2)/S['dt']; sv = S['seen'][:, 1:] & S['seen'][:, :-1]
print(round(float(np.median(sp[sv])), 2) if sv.any() else '')" 2>/dev/null); fi   # the fleet speed the previous chunk measured

C="FOC_BOUND=0.7 BUOY_MIN_DV=60 BUOYS=$D/buoys.pkl GEOM=$D/geom.pkl SCALEFIX=$D/scale_fix_smooth.pkl DYN_E=1 W_FS=5 W_UL=0.01 U0=1.2 FOC=2000 FOC0=2000 TMIN=0 SZ_LINE=0.05 KPS=$D/dino_kps.pkl PSI_INIT=dino W_PS=3 D_TURN=0.15 W_D0=5 W_TH0=0 W_KL=0.001 W_DTH=20 W_DTH1=1 W_DV=50 ZOOM_MIN_BOATS=99 TACK_HALF=43"
[ -n "$SPD" ] && C="$C W_UL=1 U0=$SPD"   # continuation: the fleet keeps its speed unless buoys say otherwise (env: later assignment wins)
_t=$(date +%s.%N)
python3 buoy_clusters.py split $D/buoys.pkl $D/cl_members.pkl 2>&1 | grep -E "clusters|Traceback" || true
echo "TIMING buoy_clusters.py $(echo "$(date +%s.%N) - $_t" | bc)"
_t=$(date +%s.%N)
env $C W_WIND=0 BUOY_DROP=$D/cl_members.pkl python3 seq_track4.py $D/dino_obs_sf.pkl $D/disp $D/init.pkl 2.0 2>&1 | grep -E "buoy agreement|Traceback" || true
echo "TIMING seq_track4 $(echo "$(date +%s.%N) - $_t" | bc)"
_t=$(date +%s.%N)
python3 buoy_clusters.py score $D/buoys.pkl $D/disp.pkl $D/geom.pkl $D/scale_fix_smooth.pkl $D/cl_drop.pkl 2>&1 | grep -E "^keep|Traceback" || true
echo "TIMING buoy_clusters.py $(echo "$(date +%s.%N) - $_t" | bc)"
_t=$(date +%s.%N)
env $C W_WIND=0 BUOY_DROP=$D/cl_drop.pkl python3 seq_track4.py $D/dino_obs_sf.pkl $D/final0 $D/init.pkl 2.0 2>&1 | grep -E "buoy agreement|Traceback" || true
echo "TIMING seq_track4 $(echo "$(date +%s.%N) - $_t" | bc)"
_t=$(date +%s.%N)
env $C W_WIND=3 BUOY_DROP=$D/cl_drop.pkl python3 seq_track4.py $D/dino_obs_sf.pkl $D/final3 $D/init.pkl 2.0 2>&1 | grep -E "buoy agreement|wind from|Traceback" || true
echo "TIMING seq_track4 $(echo "$(date +%s.%N) - $_t" | bc)"
CH=$(python3 - <<PY 2>/dev/null | tail -1
import pickle, numpy as np
def st(f):
    S = pickle.load(open(f, "rb")); br = S.get("buoy_resid") or {}; fb = np.mean([e > 3 for e in br.values()]) if br else 1.0; return S, fb
S0, f0 = st("$D/final0.pkl"); S3, f3 = st("$D/final3.pkl")
psi, seen = S3["psi"], S3["seen"]; a = np.concatenate([psi[k][seen[k]] for k in range(len(S3["boats"]))])
# upwind leg test: does the tack-prior solve split headings into two tacks both 30-55 deg off its wind, with buoys no worse?
from numpy import angle, exp
c = np.array([np.percentile(angle(exp(1j*a)), 25), np.percentile(angle(exp(1j*a)), 75)])
for _ in range(20):
    lab = np.argmin(np.abs(angle(exp(1j*(a[:, None] - c[None])))), 1); c = np.array([angle(np.mean(exp(1j*a[lab == i]))) if (lab == i).any() else c[i] for i in (0, 1)])
tack = abs(np.degrees(angle(exp(1j*(c[0] - c[1])))))
# choose by evidence: heading agreement with DINO under realistic turning, at no worse buoy agreement (not the tack split, which the prior forces)
import os
def agree(S):
    R = pickle.load(open("$D/dino_obs_sf.pkl", "rb")); meta = pickle.load(open("$D/seq_meta.pkl", "rb")); bs = list(S["boats"]); ok = []
    if not np.isfinite(S["p"]).all(): return -1
    for r in R:
        t = meta[r["c"]]["gfi"] - S["t0"]
        if r["track"] not in bs or not (0 <= t < S["p"].shape[1]): continue
        k = bs.index(r["track"]); f = np.array(r["fwd_cam"]); e = np.radians(15); gd = np.array([f[0], f[2]*np.cos(e)]); gd /= np.linalg.norm(gd)
        w = np.array([np.sin(S["psi"][k, t]), np.cos(S["psi"][k, t])]); ct, st = np.cos(S["th"][t]), np.sin(S["th"][t]); gc = np.array([ct*w[0] + st*w[1], -st*w[0] + ct*w[1]])
        ok.append(np.degrees(np.arccos(np.clip(gd @ gc, -1, 1))) < 30)
    return np.mean(ok) if ok else 0
a0, a3 = agree(S0), agree(S3)
print("final3" if (a3 > a0 and f3 <= f0 + 0.05) else "final0")
PY
)
_t=$(date +%s.%N)
CH=$(python3 -c "
import pickle, numpy as np, sys
ok = lambda n: np.isfinite(pickle.load(open('$D/' + n + '.pkl', 'rb'))['p']).all()
c, o = '$CH', ('final3' if '$CH' == 'final0' else 'final0')
print(c if ok(c) else (o if ok(o) else c))" 2>/dev/null || echo $CH)   # never label a non-finite (diverged) solve
[ -n "$PRIOR" ] && CH=$(python3 solve_choice.py $D --no-r 2>/dev/null | tail -1)   # continuation: only solves that respect the prior
# robust buoy pass: a near-miss (0.1 < bad <= 0.35) whose disagreeing points are few (>= 4 and >= 70% agree) drops them as
# not-buoys (ref / mark-set boats: things that move) and re-solves; the result still has to pass every gate on its own
RB=$(python3 - <<PY 2>/dev/null
import pickle, numpy as np
S = pickle.load(open("$D/$CH.pkl", "rb")); r = S.get("buoy_resid") or {}; bad = pickle.load(open("$D/${CH}_buoy_bad.pkl", "rb")) if r else []
n = len(r); fb = len(bad)/n if n else 1.0
if 0.1 < fb <= 0.35 and n - len(bad) >= 4 and (n - len(bad))/n >= 0.7:
    drop = set(pickle.load(open("$D/cl_drop.pkl", "rb"))) | set(bad); pickle.dump(sorted(drop), open("$D/robust_drop.pkl", "wb")); print(f"{len(bad)} {n}")
PY
)
if [ -n "$RB" ]; then
  WW=$([ "$CH" = final3 ] && echo 3 || echo 0); echo "robust buoy pass: dropping $(echo $RB | cut -d' ' -f1) of $(echo $RB | cut -d' ' -f2) buoys (moved: not buoys), re-solving"
  env $C W_WIND=$WW BUOY_DROP=$D/robust_drop.pkl python3 seq_track4.py $D/dino_obs_sf.pkl $D/finalR $D/init.pkl 2.0 2>&1 | grep -E "buoy agreement|Traceback" || true
  [ -f $D/finalR.pkl ] && CH=finalR
else rm -f $D/finalR.pkl; fi
echo "chosen: $CH"; AGREE_MIN=${AGREE_MIN:-0.8} python3 seg_labels.py $D/$CH.pkl $D/dino_obs_sf.pkl $D/geom.pkl $D $D/labels.pkl 2>&1 | grep -E "labels|Traceback"; touch $D/SOLVED
echo "TIMING seg_labels.py $(echo "$(date +%s.%N) - $_t" | bc)"
