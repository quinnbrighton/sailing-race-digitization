#!/bin/bash
# Extend a good solve BACKWARD in 20 s chunks (2 s overlap): chunk k starts 18 s before chunk k-1, and its last 4 frames are
# pulled toward chunk k-1's first 4 (continuation prior anchored at this chunk's camera at frame 36). Same pass / carried /
# 2-fails rules as extend2.sh; stops at a camera cut (no backward cut stitching yet).   usage: extend_back.sh SEED_F0 [max_chunks]
cd /path/to/workspace/sam3_autolabel; W=/path/to/workspace; N=$W/harvest_night; export VIDEO=$W/video.mp4
SEED=$1; MAXC=${2:-30}; fails=0; carried=0; PREVOK=1; k=0; F=$((SEED - 1080)); NEXT=$N/race_seg_$SEED; LOG=$N/ext_${SEED}_back.txt; : > $LOG
export PREV_DD=-36
min() { python3 -c "print(round($1/3600,2))"; }
run_chunk() {  # dir start nframes -> sets OK (1/0) and RES
  while [ $(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) -lt ${MEM_GB:-8} ]; do sleep 30; done   # earlyoom would kill the harvest
  local D=$1 S0=$2 NFR=$3; mkdir -p $D/frames
  python3 -c "
import cv2; c=cv2.VideoCapture('$VIDEO')
for i in range($NFR):
    c.set(cv2.CAP_PROP_POS_FRAMES, $S0 + 30*i); ok, im = c.read()
    if ok: cv2.imwrite('$D/frames/%04d.jpg' % i, im)"
  cp $W/harvest_seq/protos_sail.npz $D/ 2>/dev/null; for f in $(find $W/harvest_seq -maxdepth 1 -type l -printf "%f\n"); do ln -sf $(readlink -f $W/harvest_seq/$f) $D/$f; done
  SEQ_DIR=$D python3 seq_harvest.py $D/frames 1 24 > /dev/null 2>&1; SEQ_DIR=$D ./seq_pipeline_fast.sh > /dev/null 2>&1
  if [ ! -f $D/main_points_v2.npz ]; then RES="pipeline failed"; OK=0; return; fi
  local out=$(PREV_DIR=$PRIOR_FROM NF=$NFR timeout 3000 $N/seg_solve.sh $D $S0 2>&1 | grep -E "labels:" | tail -1); local n=$(echo "$out" | sed -E 's/.*labels: ([0-9]+) of.*/\1/'); [ -z "$n" ] && n=0
  [ -z "$out" ] && out="labels: 0 of 0 (solve stopped early: too few boats or a failed stage)"; RAW="$out"; RES=$(echo "$out" | sed -E 's/.*labels: ([0-9]+ of [0-9]+).*disagreeing ([0-9.]+), heading agreement ([0-9.]+), turn reversals ([0-9.]+).*/\1 labels, buoys bad \2, agree \3, reversals \4/'); OK=$([ "$n" -gt 0 ] && echo 1 || echo 0)
}
echo "seed $SEED backward (race $(min $SEED) min)"
while [ $k -lt $MAXC ] && [ $F -ge 0 ]; do
  k=$((k+1)); D=$N/ext_${SEED}_b$k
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
d=np.array(d); m=np.median(d) if len(d) else 0; print(int((d > max(3.5*m, 10)).sum()) if len(d) else 0)
PY
)
  if [ "$CUT" != "0" ]; then echo "  camera cut inside chunk b$k (race $(min $F) min) -> stop"; break; fi
  PRIOR_FROM=$NEXT PREV_DD=-36 run_chunk $D $F 40
  echo "  chunk b$k (race $(min $F) min): $RES -> $([ $OK = 1 ] && echo PASS || echo fail)"; echo "b$k $F 40 overlap" >> $LOG
  if [ $OK = 1 ]; then fails=0; carried=0
  elif [ "$PREVOK" = 1 ] && echo "$RAW" | grep -qE ", [01] buoys\)" && python3 -c "import sys; a, r = map(float, sys.argv[1:]); sys.exit(0 if a >= 0.85 and r <= 1 else 1)" $(echo "$RAW" | sed -E 's/.*heading agreement ([0-9.]+), turn reversals ([0-9.]+).*/\1 \2/') 2>/dev/null && [ $carried -lt 2 ]; then
    carried=$((carried+1)); touch $D/CARRIED; echo "    -> carried (no buoys; DINO agrees, realistic turns) $carried/2"
  else fails=$((fails+1)); fi
  if [ $fails -ge 2 ]; then echo "  two failing chunks in a row -> stop"; break; fi
  if [ $OK = 1 ] || [ -f $D/CARRIED ]; then PREVOK=1; else PREVOK=0; fi
  NEXT=$D; F=$((F - 1080))
done
echo "BACK DONE $SEED"
