#!/bin/bash
# harvest + solve a list of new 20 s windows, then extend every one that passes, forward and backward
cd /path/to/workspace/harvest_night; LIST=$1
echo "=== harvest round: $LIST ($(python3 -c "import json; print(len(json.load(open('$LIST'))))") windows) $(date +%T)"
./run_race_list.sh $LIST
echo "=== retry pass (windows killed mid-harvest have no DONE marker)"; ./run_race_list.sh $LIST
for s in $(python3 -c "import json; print(' '.join(map(str, json.load(open('$LIST')))))"); do
  n=$(python3 -c "import pickle; print(sum(x['ok'] for x in pickle.load(open('race_seg_$s/labels.pkl','rb'))))" 2>/dev/null)
  if [ "${n:-0}" -gt 0 ]; then echo "=== extending new seed $s ($n labels)"; ./extend2.sh $s 30; ./extend_back.sh $s 30; fi
done; echo "HARVEST ROUND DONE $LIST $(date +%T)"
