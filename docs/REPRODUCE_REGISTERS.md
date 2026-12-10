# Re-running the register experiments

These are the commands behind [ENCODING_SPACES.md](ENCODING_SPACES.md), in order. Like the rest of this repository, they **cannot run from a clone alone**: the footage, the solved clips, the crops and the model weights are not included (see the Data note in the main README). What follows is the exact sequence that was run, so that someone with the data can repeat it.

## Environment

- Python 3.11, a CUDA GPU (12 GB was enough for every step below), `pip install -r requirements.txt` (adds `timm` for DINOv3), and `ffmpeg` on the path for the video script.
- Run everything from `registers/`. The scripts import each other flatly and read data from `../harvest_run`. Point that at your data:
  ```bash
  ln -s /path/to/workspace/harvest_run harvest_run   # at the repository root
  cd registers
  ```
- Long jobs were run through `runlog/run.sh`, which starts each job as its own systemd user unit and records status and output in `runlog/jobs/`. This matters on a desktop: a memory-pressure kill by systemd-oomd once took down the whole terminal, along with every `nohup`/`setsid` job started from it. Usage: `runlog/run.sh NAME "command" [after OTHER]`; check with `runlog/status.sh`; stop with `systemctl --user stop rl-NAME`. Running the commands directly works too.

## Data the commands expect (not in this repository)

| Path under `harvest_run/` | What it is | Made by |
|---|---|---|
| `clips_sens2/<clip>.npz`, `<clip>_map_tracks.npz`, `<clip>_map_camera.npz`, `<clip>_map_nobuoy_final.npz` | Detections and keypoints, tracks, camera solve and no-buoy solve for each clip (114 clips) | `kp_topdown_extract.py`, `kp_topdown.py`, `nobuoy_batch.py` (earlier pipeline, not in `registers/`) |
| `sail_crops_sens2/<clip>/features.npz`, `index.csv` | Sail-crop features used by the old heading read-out | `clip_crops.py` (earlier pipeline) |
| `clips/`, `sail_crops/`, `clips/buoys/tracks.npz`, `clips/<clip>_map_anchored.npz` | Older solve of the three buoy clips, the buoy tracks checked by eye, and the buoy-pinned solves | `buoy_tracks.py`, `buoy_anchor.py` |
| `kp128/kp.pt`, `kpnet.pt`, `ae.pt`, `V.npy`, `boat_kalman_both.json` | Keypoint layout and decoder, shape autoencoder, token projection, track-confidence weights | earlier keypoint work |
| `ibot_snaps/ibot_v3long_s08000.pt` | Fine-tuned DINOv3 ViT-S/16 backbone | `ibot_boats.py` (run `v3long`) |
| the race videos | Referenced from the clip files | not distributable |

## Steps

Times are on one 12 GB GPU.

| # | Command | Output | Time |
|---|---|---|---|
| 1 | `python build_reg_set.py ../harvest_run/clips_sens2 ../harvest_run/regset` | `regset/crops224.npy` (48,002 crops from 113 clips), `crops224_keys.pkl`, `crops224_reg.npz`, `heldout.npy` | about 30 min, reads video |
| 2 | `python build_reg_masks.py ../harvest_run/regset` | `regset/crops224_masks.npy` (label-free boat masks from stock DINOv3) | minutes |
| 3 | `nice -n 10 ionice -c3 python build_flow_cache.py --crops ../harvest_run/regset/crops224.npy --keys ../harvest_run/regset/crops224_keys.pkl --out ../harvest_run/regset/flow_cache.npy --workers 4` | optical-flow partners for 46,583 crop pairs. Keep `--workers` low: this step caused the memory-pressure kill | about 1 h |
| 4 | `python build_reg_labels.py ../harvest_run/regset ../harvest_run/clips_sens2` | `regset/crops224_labels.npz` (heading, speed, trust flags), `split_v2.npz` (train 35,844 crops / test 22 clips / buffer 6 clips) | minutes |
| 5 | `python reg_proto.py cache ../harvest_run/regset ../harvest_run/clips_sens2 ../harvest_run/ibot_snaps/ibot_v3long_s08000.pt` | frozen token, keypoint and mask caches (`regset/proto_tok.npy` is about 9.4 GB in fp16) | about 20 min |
| 6 | `python reg_proto.py train ../harvest_run/regset ../harvest_run/kp128/reg_proto_v1.pt 12000` | v1 (identity shortcut) | about 45 min |
| 7 | `python reg_proto2.py ../harvest_run/regset ../harvest_run/kp128/reg_proto_v2 6000` | v2 (stopped at 4,000 in the original run) | about 25 min |
| 8 | `python reg_proto4.py ../harvest_run/regset ../harvest_run/kp128/reg_proto_v4 6000` | v4 reconstruction | about 25 min |
| 9 | `python reg_proto5.py ../harvest_run/regset ../harvest_run/kp128/reg_proto_v5 6000` | v5 swapped code | about 25 min |
| 10 | `python reg_proto6.py ../harvest_run/regset ../harvest_run/kp128/reg_proto_v6 6000` | v6 grid + moment code | about 35 min |
| 11 | `python reg_proto8.py ../harvest_run/regset ../harvest_run/kp128/reg_proto_v8 12000` | **v8**, snapshots every 2,000 steps; the solver used `_s06000.pt` (best heading) | about 65 min |
| 12 | `python cam_ident.py ../harvest_run/regset ../harvest_run/clips_sens2` | which camera quantities boats can pin down (label correlation matrix, share explained, learned covariance) | minutes |
| 13 | `python heading_sweep_fig.py ../harvest_run/kp128/reg_proto_v8_s12000.pt OUT.png v8` | heading sweep figure (`v5` with a v5 checkpoint) | 1 min |
| 14 | `python v8_solve.py ../harvest_run/clips_sens2 ../harvest_run/sail_crops_sens2 ../harvest_run/regset ../harvest_run/kp128/reg_proto_v8_s06000.pt v8s6` | held-out split-half comparison; writes `<clip>_map_nobuoy_v8s6_{v8,both}.npz` (new files only) | about 3 min |
| 15 | `python v8_cap.py ../harvest_run/clips_sens2 ../harvest_run/sail_crops_sens2 ../harvest_run/regset ../harvest_run/kp128/reg_proto_v8_s06000.pt` | confidence caps, trust gate, scaled weights | about 4 min |
| 16 | `python v8_buoys.py ../harvest_run/clips ../harvest_run/sail_crops ../harvest_run/clips/buoys ../harvest_run/regset ../harvest_run/kp128/reg_proto_v8_s06000.pt` | buoy drift for current, no heading, and v8 ×1 / ×0.1 / ×0.01 | about 3 min |
| 17 | `python v8_solve_fig.py ../harvest_run/clips_sens2 ../harvest_run/sail_crops_sens2 ../harvest_run/regset ../harvest_run/kp128/reg_proto_v8_s06000.pt OUT.png wtr2024d1_36950 wtr2024d1_43520 otr2026_7810 otr2026_12010` (`SCALES=1,0.1,0.01` in the environment for the scaled version) | top-down comparison figures | about 3 min |
| 18 | `python v8_overlay.py OUT.jpg` and `python v8_video.py OUT_DIR otr2026_28000 otr2026_85000 wtr2024d1b_94000` | overlays and side-by-side videos on the footage (not committed) | minutes |
| 19 | `python writeup_figs.py ../docs/figs` | the two summary charts, from numbers quoted from the logs (no data needed) | seconds |

Optional, on the backbone rather than the prototypes:
- `ibot_boats_reg.py` trains the DINOv3 backbone with register tokens (run `v3reg`, stopped at 2,000 steps). For example: `python ibot_boats_reg.py --arch v3 --res 256 --crops ../harvest_run/regset/crops224.npy --keys ../harvest_run/regset/crops224_keys.pkl --exclude ../harvest_run/regset/heldout.npy --pair track --corr --corr-chain --flow-cache ../harvest_run/regset/flow_cache.npy --boat-masks ../harvest_run/regset/crops224_masks.npy --mask-boat 0.6 --far-w 1.0 --far-sigma 0.25 --far-frames 24 --unfreeze 6 --lr 1e-4 --amp --reg-set ../harvest_run/regset/crops224_reg.npz --out ../harvest_run/ibot_snaps/ibot_v3reg.pt --steps 8000 --bs 64 --workers 8 --save-every 1000`.
- `eval_reg_snap.py` scores backbone snapshots (point tracking and heading read-out on held-out clips): `python eval_reg_snap.py ../harvest_run/regset ../harvest_run/clips_sens2 stock=stock3 final_v3long=../harvest_run/ibot_snaps/ibot_v3long_s08000.pt`.

`reg_proto3.py` (nested identity codes) and `reg_proto7.py` (adversary with a swapped code) were stopped early and are kept for the record. `reg_proto7_horizon.py` is the horizon-register variant described in the write-up.

## Known rough edges

- `reg_proto.py` creates a CUDA tensor when it is imported, so nothing that imports it runs on CPU only.
- `v8_overlay.py` and `v8_video.py` read their paths from constants at the top (`HR = "../harvest_run"`).
- `big_harvest.py` and `pose_distill.py` contain a workspace path anonymised to `/path/to/workspace`. `pose_distill.py` also reads the `SAILCV_ROOT` environment variable.
- Each training script prints `RESULT` lines; the numbers in the write-up are copied from those lines.
