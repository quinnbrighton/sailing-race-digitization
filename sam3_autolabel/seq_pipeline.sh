#!/bin/bash
# Our whole pipeline on the sequence harvest (harvest_seq): tips -> decoder masks -> class -> DINO landmarks -> sail grid
# -> main points -> hull masks (strict parts decoder) -> per-view mainsail poses with the APPROVED shape fixed.
set -e; cd /path/to/workspace/sam3_autolabel
HS=${SEQ_DIR:-/path/to/workspace/harvest_seq}; export SEQ_DIR=$HS; HR=/path/to/workspace/harvest_run; B=$HR/ibot_snaps/ibot_chain_s08000.pt
export HARVEST_DIR=$HS XFORMERS_DISABLED=1 PARTS_INFER=1
python3 - <<'PY'
import numpy as np, pickle
import os; HS = os.environ.get("SEQ_DIR", "/path/to/workspace/harvest_seq"); R = 224
M = np.load(f"{HS}/crops224_masks.npy"); meta = pickle.load(open(f"{HS}/seq_meta.pkl", "rb"))
sz = []
for n, m in enumerate(meta):
    mk = np.unpackbits(M[n])[:R*R].reshape(R, R); ys, xs = np.nonzero(mk); s = m["sc"]
    sz.append(((ys.max() - ys.min() + 1)/s, (xs.max() - xs.min() + 1)/s, mk.sum()/s**2))
np.save(f"{HS}/crops224_sizes.npy", np.array(sz)); np.save(f"{HS}/crops224_exclude.npy", np.array([], np.int64)); print("sizes + empty exclude written", len(sz))
PY
echo "== masthead tips"; timeout 1800 python3 tip_embed.py --backbone $B --viz $HS/tips.png 2>&1 | grep -vE "NumPy|_ARRAY_API|Warning|warn|^\s*$" | tail -2
python3 -c "
import numpy as np; HS='$HS'; t=np.load(f'{HS}/crops224_tips.npy'); nt=np.nonzero(t[:,2] < 0.6)[0]; np.save(f'{HS}/crops224_notip.npy', nt); np.save(f'{HS}/crops224_exclude_notip.npy', nt); print(f'no visible masthead: {len(nt)} of {len(t)}')"
echo "== decoder masks"; timeout 1800 python3 dec_masks.py 2>&1 | grep -vE "NumPy|_ARRAY_API|Warning|warn|^\s*$" | tail -1
echo "== class"; timeout 1800 python3 classify_crops.py 2>&1 | grep -vE "NumPy|_ARRAY_API|Warning|warn|^\s*$" | tail -2
python3 -c "
import numpy as np; HS='$HS'; c=np.load(f'{HS}/crops224_class.npy'); nt=set(np.load(f'{HS}/crops224_notip.npy').tolist()); fj=np.array([i for i in range(len(c)) if c[i]==0 and i not in nt]); np.save(f'{HS}/fj_crops.npy', fj); print(f'class: FJ {int((c==0).sum())}, 420 {int((c==1).sum())}, unsure {int((c==-1).sum())}; FJ with a masthead {len(fj)}')
z=np.load('$HR/sail_all.npz'); np.savez(f'{HS}/protos_sail.npz', cent=z['cent'], thr=z['thr'], L=np.arange(len(z['cent'])))"
echo "== DINO landmarks (approved prototypes)"; timeout 2400 python3 dino_landmarks.py --backbone $B --protos $HR/landmarks_tracks.npz --crop-list $HS/fj_crops.npy --nl 18 --save $HS/landmarks_tracks.npz --out $HS/dl_tracks.png 2>&1 | grep -E "reusing|saved|Traceback" | head -3
timeout 2400 python3 dino_landmarks.py --backbone $B --protos $HS/protos_sail.npz --sailonly --sail-dilate 2 --crop-list $HS/fj_crops.npy --nl 42 --save-all $HS/sail_all.npz --out $HS/dl_sail.png 2>&1 | grep -E "reusing|mirror|Traceback" | head -3
KEEP_SEL=$HR/landmarks_sail_grid.npz timeout 600 python3 sail_grid_select.py 2>&1 | grep -E "keeping|Traceback" | head -2
python3 - <<'PY'
import numpy as np
import os; HS = os.environ.get("SEQ_DIR", "/path/to/workspace/harvest_seq"); HR = "/path/to/workspace/harvest_run"
A = np.load(f"{HS}/landmarks_tracks.npz"); G_ = np.load(f"{HS}/landmarks_sail_grid.npz"); O = np.load(f"{HR}/main_points_v2.npz")
D = np.stack([A["D"][:, {"L0": 0, "L2": 2, "L7": 7, "L10": 10}[nm]] if nm.startswith("L") else G_["D"][:, int(nm[1:])] for nm in O["names"]], 1)
np.savez(f"{HS}/main_points_v2.npz", D=D, flip=A["flip"], crops=A["crops"], luff=O["luff"], names=O["names"]); print("main points", D.shape)
PY
echo "== hull masks (strict parts decoder)"; python3 - <<'PY'
import os, sys, numpy as np, torch, cv2
sys.argv = ["parts_head.py", "/path/to/workspace/harvest_run/ibot_rig_s02000.pt", "/dev/null"]
import parts_head as PH
HS = PH.H; R = 224; N = len(PH.X); dec = PH.Dec().to(PH.dev).eval(); dec.load_state_dict(torch.load(f"{HS}/parts_head_strict.pt", map_location=PH.dev)["dec"])
hm = np.zeros((N, (R*R + 7)//8), np.uint8); hr = np.zeros(N)
for s in range(0, N, 16):
    idx = list(range(s, min(N, s + 16))); xin, f, _ = PH.inputs(idx)
    with torch.no_grad(): lg = dec(xin, f); lg[:, 3] -= 6.0; L = lg.argmax(1).cpu().numpy()
    for j, i in enumerate(idx):
        roi = cv2.dilate(PH.UNP(PH.MD[i]).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0; h = (L[j] == 0) & roi; hm[i] = np.packbits(h.ravel())
        ys, xs = np.nonzero(PH.UNP(PH.MD[i])); hh = np.nonzero(h)[1]; hr[i] = (np.ptp(hh) + 1)/max(np.ptp(ys) + 1, 1) if len(hh) and len(ys) else 0
np.save(f"{HS}/crops_hull224_masks.npy", hm); np.save(f"{HS}/crops_hull224_T.npy", np.tile(np.array([[1, 0, 0], [0, 1, 0]], np.float32), (N, 1, 1))); np.save(f"{HS}/crops224_hullratio.npy", hr)
print(f"hull masks for {N} crops; hull ratio median {np.median(hr):.2f}")
PY
echo "== masthead fill from the tip locator"; python3 - <<'PY'
import numpy as np
import os; HS = os.environ.get("SEQ_DIR", "/path/to/workspace/harvest_seq")
T = np.load(f"{HS}/crops224_tips.npy"); Z = dict(np.load(f"{HS}/main_points_v2.npz")); A = dict(np.load(f"{HS}/landmarks_tracks.npz")); fill = 0
for n, c in enumerate(Z["crops"]):
    if np.isnan(Z["D"][n, 0, 0]) and T[c, 2] >= 0.6: Z["D"][n, 0] = T[c, :2]; A["D"][n, 0] = T[c, :2]; fill += 1
np.savez(f"{HS}/main_points_v2.npz", **Z); np.savez(f"{HS}/landmarks_tracks.npz", **A); print("masthead filled in", fill, "crops")
PY
echo "== mainsail poses, approved shape fixed"; FIX_S=$HR/backup_chain_s08000/main_layout_v2_cls0_lufw.npz timeout 2400 python3 main_layout.py v2 0 lufw 2>&1 | grep -E "FIXED|views|all:|wrote|Traceback" | head -5
echo "PIPELINE DONE"
