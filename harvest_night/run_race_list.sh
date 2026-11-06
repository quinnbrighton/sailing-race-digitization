#!/bin/bash
# overnight: each 20 s segment of clip.mp4 (40 frames at 2 fps) -> SAM 3 harvest -> fit-free pipeline -> buoy-anchored solve
# -> gated heading labels. Resumable (DONE / SOLVED markers).
LIST=${1:?list json}; export VIDEO=/path/to/workspace/video.mp4; cd /path/to/workspace/sam3_autolabel; W=/path/to/workspace; N=$W/harvest_night
for F0 in $(python3 -c "import json; print(' '.join(map(str, json.load(open('/path/to/workspace/harvest_night/'+'$LIST')))))"); do
  D=$N/race_seg_$F0; mkdir -p $D/frames; t0=$(date +%s)
  if [ ! -f $D/DONE ]; then
    python3 -c "
import cv2; c=cv2.VideoCapture('$W/video.mp4')
for i in range(40):
    c.set(cv2.CAP_PROP_POS_FRAMES, $F0 + 30*i); ok, im = c.read()
    if ok: cv2.imwrite('$D/frames/%04d.jpg' % i, im)"
    cp $W/harvest_seq/protos_sail.npz $D/ 2>/dev/null
    for f in $(find $W/harvest_seq -maxdepth 1 -type l -printf "%f\n"); do ln -sf $(readlink -f $W/harvest_seq/$f) $D/$f; done
    w=0; while [ $(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) -lt ${MEM_GB:-8} ]; do [ $w = 0 ] && echo "   waiting for 10 GB free RAM (earlyoom kills the harvest below ~3 GB free) $(date +%T)"; w=1; sleep 30; done
    echo "== seg $F0 harvest $(date +%T)"; _h=$(date +%s); SEQ_DIR=$D python3 seq_harvest.py $D/frames 1 24 2>&1 | grep -E "^done" | tail -1
    echo "TIMING harvest $(( $(date +%s) - _h ))"; echo "== seg $F0 pipeline $(date +%T)"; _p=$(date +%s); SEQ_DIR=$D ./seq_pipeline_fast.sh 2>&1 | grep -E "main points|masthead filled" | tail -2
    echo "TIMING pipeline $(( $(date +%s) - _p ))"; [ -f $D/main_points_v2.npz ] && touch $D/DONE
  fi
  if [ -f $D/DONE ] && [ ! -f $D/SOLVED ]; then
    echo "== seg $F0 solve $(date +%T)"; R=$(timeout 3000 $N/seg_solve.sh $D $F0 2>&1 | grep -E "robust|rejected|labels:" | tr "\n" " " | cut -c1-220); echo "seg $F0: $R"; touch $D/SOLVED
  fi
  echo "== seg $F0 finished in $(( $(date +%s) - t0 )) s"
done
echo "ALL SEGMENTS DONE $(date +%T)"
