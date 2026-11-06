#!/bin/bash
# Extend a good solve forward in 20 s chunks (2 s overlap). At a camera cut: solve the pre-cut part as a short chunk, start a
# new chunk after the cut, and stitch the two views with RANSAC (align_cut.py). Stop after 2 failing chunks in a row, or a failed stitch.
# usage: extend2.sh SEED_F0 [max_chunks]
cd /path/to/workspace/sam3_autolabel; W=/path/to/workspace; N=$W/harvest_night; export VIDEO=$W/video.mp4
SEED=$1; MAXC=${2:-30}; fails=0; carried=0; PREVOK=1; PREVF=$1; k=0; F=$((SEED + 1080)); PREV=$N/race_seg_$SEED; LOG=$N/ext_${SEED}_chain.txt
if [ -n "$RESUME_K" ]; then k=$((RESUME_K - 1)); F=$((SEED + 1080*RESUME_K)); PREV=$([ $k -eq 0 ] && echo $N/race_seg_$SEED || echo $N/ext_${SEED}_$k); PREVF=$(awk -v k=$k '$1==k{print $2}' $LOG); sed -i "/^$RESUME_K /,\$d" $LOG; rm -rf $N/ext_${SEED}_$RESUME_K $N/ext_${SEED}_$((RESUME_K+1)) $N/ext_${SEED}_${RESUME_K}a
else echo "0 $SEED 40 seed" > $LOG; fi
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
echo "seed $SEED (race $(min $SEED) min)"
while [ $k -lt $MAXC ]; do
  k=$((k+1)); D=$N/ext_${SEED}_$k
  CUTI=$(python3 - <<PY 2>/dev/null
import cv2, numpy as np
c=cv2.VideoCapture("$VIDEO"); c.set(cv2.CAP_PROP_POS_FRAMES, $F); prev=None; d=[]
for i in range(200):
    ok,im=c.read()
    for _ in range(5): c.grab()
    if not ok: break
    g=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(320,180)).astype(np.float32)
    if prev is not None: d.append(np.abs(g-prev).mean())
    prev=g
d=np.array(d); m=np.median(d) if len(d) else 0; hits=np.nonzero(d > max(3.5*m, 10))[0] if len(d) else []
print(int(hits[0]) + 1 if len(hits) else -1)
PY
)
  if [ "$CUTI" != "-1" ]; then
    FC=$((F + CUTI*6)); NPRE=$(( (FC - F)/30 )); echo "  camera cut at race $(min $FC) min"
    if [ $NPRE -ge 6 ]; then export PREV_DD=$(( (F - PREVF)/30 )); PRIOR_FROM=$PREV run_chunk ${D}a $F $NPRE; echo "  chunk ${k}a (pre-cut, $NPRE frames): $RES -> $([ $OK = 1 ] && echo PASS || echo fail)"; echo "${k}a $F $NPRE precut" >> $LOG; if [ -f ${D}a/final0.pkl ]; then PRE=${D}a; PRET=$((NPRE-1)); else PRE=$PREV; PRET=$(( (FC - PREVF)/30 - 1 )); [ $PRET -gt 39 ] && PRET=39; fi   # an unsolved pre-cut chunk: align from the last solved one
    else PRE=$PREV; PRET=39; fi
    PRIOR_FROM= run_chunk $D $FC 40; echo "  chunk $k (post-cut): $RES -> $([ $OK = 1 ] && echo PASS || echo fail)"
    ST=$(python3 align_cut.py $PRE $PRET $D 2>&1 | grep -E "cut (NOT )?stitched"); echo "  $ST"
    if ! echo "$ST" | grep -q "cut stitched"; then echo "  stitch failed -> stop"; break; fi
    echo "$k $FC 40 postcut $PRE" >> $LOG; F=$((FC + 1080)); PREV=$D; PREVF=$FC; [ $OK = 1 ] && fails=0 || fails=$((fails+1)); continue
  fi
  export PREV_DD=$(( (F - PREVF)/30 )); PRIOR_FROM=$PREV run_chunk $D $F 40; echo "  chunk $k (race $(min $F) min): $RES -> $([ $OK = 1 ] && echo PASS || echo fail)"; FK=$F
  # near-miss on the buoy check (0.1 < bad <= 0.35, DINO agrees): which frames get sampled matters, so retry 0.5 s later
  if [ $OK = 0 ] && python3 -c "import sys, re; m = re.search(r'disagreeing ([0-9.]+), heading agreement ([0-9.]+), turn reversals ([0-9.]+)', sys.argv[1]); sys.exit(0 if m and 0.1 < float(m[1]) <= 0.35 and float(m[2]) >= 0.85 and float(m[3]) <= 1 else 1)" "$RAW"; then
    mv $D ${D}_p0; export PREV_DD=$(( (F + 30 - PREVF)/30 )); PRIOR_FROM=$PREV run_chunk $D $((F + 30)) 40
    if [ $OK = 1 ]; then FK=$((F + 30)); echo "    retry 0.5 s later: $RES -> PASS"; rm -rf ${D}_p0
    else echo "    retry 0.5 s later: $RES -> fail"; rm -rf $D; mv ${D}_p0 $D; OK=0; RAW=""; fi
  fi
  echo "$k $FK 40 overlap" >> $LOG
  if [ $OK = 1 ]; then fails=0; carried=0
  elif [ "$PREVOK" = 1 ] && echo "$RAW" | grep -qE ", [01] buoys\)" && python3 -c "import sys; a, r = map(float, sys.argv[1:]); sys.exit(0 if a >= 0.85 and r <= 1 else 1)" $(echo "$RAW" | sed -E 's/.*heading agreement ([0-9.]+), turn reversals ([0-9.]+).*/\1 \2/') 2>/dev/null && [ $carried -lt 2 ]; then
    carried=$((carried+1)); touch $D/CARRIED; echo "    -> carried (no buoys; DINO agrees, realistic turns) $carried/2"
  else fails=$((fails+1)); fi
  if [ $fails -ge 2 ]; then echo "  two failing chunks in a row -> stop"; break; fi
  if [ $OK = 1 ] || [ -f $D/CARRIED ]; then PREVOK=1; else PREVOK=0; fi
  PREV=$D; PREVF=$FK; F=$((F + 1080))
done
echo "EXTEND DONE $SEED"
