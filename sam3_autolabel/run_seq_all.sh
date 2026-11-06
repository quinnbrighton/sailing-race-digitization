#!/bin/bash
# clean frames -> SAM 3 sequence harvest -> our pipeline -> joint solve -> perspective sequence smoother
cd /path/to/workspace/sam3_autolabel; W=/path/to/workspace; HS=$W/harvest_seq
echo "== SAM 3 sequence harvest"; python3 seq_harvest.py $W/clip_2fps_frames 1 24 2>&1 | grep -E "frames [0-9]|^done|Traceback"
echo "== pipeline"; ./seq_pipeline.sh 2>&1 | grep -E "^==|no visible|decoder masks for|class:|reusing|saved|keeping|main points|masthead filled|hull masks|FIXED|views with|all:|Traceback|DONE"
cmp $W/harvest_run/main_layout_v2_cls0_lufw.npz $W/harvest_run/backup_chain_s08000/main_layout_v2_cls0_lufw.npz && echo "main data layout untouched"
echo "== joint solve"; HARVEST_DIR=$HS LAYOUT=$HS/main_layout_v2_cls0_lufw.npz FSWING= XFORMERS_DISABLED=1 python3 joint_solve.py $HS/joint_seq.pkl 2>&1 | grep -E "views with|iteration 2|wrote|Traceback"
echo "== sequence smoother"; python3 seq_track2.py $HS/joint_seq.pkl $HS/seq_track2 2.0 2>&1 | grep -vE "NumPy|_ARRAY_API|Warning|warn|^\s*$" | tail -4
echo "ALL DONE"
