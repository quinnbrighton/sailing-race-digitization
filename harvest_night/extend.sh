#!/bin/bash
# Extend a good solve forward in 20 s chunks (2 s overlap) until it degenerates: stop after 2 failing chunks in a row, or at a camera cut.
# usage: extend.sh SEED_F0 [max_chunks]
cd /path/to/workspace/sam3_autolabel; W=/path/to/workspace; N=$W/harvest_night; export VIDEO=$W/video.mp4
SEED=$1; MAXC=${2:-30}; STEP=1080; fails=0; k=0; F=$SEED
echo "seed $SEED (race $(python3 -c "print(round($SEED/3600,1))") min)"
while [ $k -lt $MAXC ]; do
  k=$((k+1)); F=$((SEED + k*STEP)); D=$N/ext_${SEED}_$k; mkdir -p $D/frames
  CUT=$(python3 - <<PY 2>/dev/null
import cv2, numpy as np
c=cv2.VideoCapture("$VIDEO"); c.set(cv2.CAP_PROP_POS_FRAMES, $F); prev=None; d=[]
for i in range(200):
    ok,im=c.read()
    for _ in range(5): c.grab()
    if not ok: break
    g=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(320,180)).astype(np.float32)
    if prev is not None: d.append(np.abs(g-prev).mean())
    prev=g
d=np.array(d); m=np.median(d) if len(d) else 0; print(int(np.any(d > max(3.5*m, 10))) if len(d) else 1)
PY
)
  if [ "$CUT" = "1" ]; then echo "  chunk $k (race $(python3 -c "print(round($F/3600,2))") min): camera cut inside -> stop"; break; fi
  python3 -c "
import cv2; c=cv2.VideoCapture('$VIDEO')
for i in range(40):
    c.set(cv2.CAP_PROP_POS_FRAMES, $F + 30*i); ok, im = c.read()
    if ok: cv2.imwrite('$D/frames/%04d.jpg' % i, im)"
  cp $W/harvest_seq/protos_sail.npz $D/ 2>/dev/null; for f in $(find $W/harvest_seq -maxdepth 1 -type l -printf "%f\n"); do ln -sf $(readlink -f $W/harvest_seq/$f) $D/$f; done
  SEQ_DIR=$D python3 seq_harvest.py $D/frames 1 24 > /dev/null 2>&1; SEQ_DIR=$D ./seq_pipeline_fast.sh > /dev/null 2>&1
  if [ ! -f $D/main_points_v2.npz ]; then res="pipeline failed"; ok=0
  else
    out=$(timeout 3000 $N/seg_solve.sh $D $F 2>&1 | grep -E "labels:" | tail -1); n=$(echo "$out" | sed -E 's/.*labels: ([0-9]+) of.*/\1/'); [ -z "$n" ] && n=0
    res=$(echo "$out" | sed -E 's/.*labels: ([0-9]+ of [0-9]+).*disagreeing ([0-9.]+), heading agreement ([0-9.]+), turn reversals ([0-9.]+).*/\1 labels, buoys bad \2, agree \3, reversals \4/'); ok=$([ "$n" -gt 0 ] && echo 1 || echo 0)
  fi
  echo "  chunk $k (race $(python3 -c "print(round($F/3600,2))") min): $res -> $([ $ok = 1 ] && echo PASS || echo fail)"
  if [ $ok = 1 ]; then fails=0; else fails=$((fails+1)); fi
  if [ $fails -ge 2 ]; then echo "  two failing chunks in a row -> stop"; break; fi
done
echo "EXTEND DONE $SEED"
