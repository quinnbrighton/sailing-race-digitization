# Pipeline reference

*The project overview is on the [front page](../README.md); the technical write-up is [ENCODING_SPACES.md](ENCODING_SPACES.md). This page documents the pipeline scripts, commands and verified results.*

Turn single-shot drone footage of a sailing race into per-boat tracks with heading, and place the boats on a water-plane map. Boats are found and segmented with SAM 3, fitted with a 3D boat mesh, and described by DINOv2 features. Those features are further trained without labels (DINO plus iBOT objectives) on crops of the boats themselves.

**Status: research code, not a packaged tool.** It was developed as many small scripts against local data. The footage, model weights, and intermediate caches are not in this repository, so the pipeline cannot be re-run from a clone. Every number below is copied from a file in this repository, and the source is listed next to it. Paths in the scripts were anonymised to `/path/to/workspace`.

## Problem and pipeline stages

The code in `sam3_autolabel/` implements the following stages, as described in the scripts' own docstrings.

1. **Boat labelling with SAM 3** (`sam3_label.py`). Prompts SAM 3 video tracking with "boat" over pre-loaded video segments. Each detection is classified as sailboat or motorboat using CLIP, and the output is a YOLO-format dataset with audit images. Classes are `sailboat` and `motorboat` (`results/sam3_dataset.yaml`).
2. **Fast detector** (`sail_det.py`). A Faster R-CNN MobileNetV3-FPN with one class, distilled from SAM 3's boxes so that a frame no longer needs SAM 3 (`fast_harvest.py`).
3. **Harvesting** (`overnight_harvest.py`, `seq_harvest.py`, `gather_harvest.py`, `harvest_prep.py`). Random windows (or a continuous section) of the race video go through SAM 3. Each boat is cut out as a 224 px crop (`crop_cache.py`) with its SAM mask and a crop-to-frame transform.
4. **Mesh fitting** (`build_boat_mesh.py`, `fit_mesh_to_mask.py`, `pin_main_fit.py`, `anchored_mesh_fit.py`). A canonical 420 dinghy mesh is built from `boat_template_fit.json`. It is fitted to each SAM mask by silhouette IoU. `anchored_mesh_fit.py` additionally pins the rig to a mainsail layout derived from DINO keypoints.
5. **Human approval** (`approve_fits.py`). A browser tool where a person marks each fit good, hull-only, iffy or reject. Approved fits become the supervision for the heading and canonical-surface networks (`heading_probe.py`, `csm_train.py`).
6. **Heading** (`heading_probe.py`, `apply_headings.py`). A head on frozen DINO tokens predicts the image-plane bow direction. The silhouette cannot tell bow from stern, so `apply_headings.py` adds pi to the yaw when the fit's bow points away from the network's.
7. **Tracks and a map** (`seq_harvest.py`, `retrack.py`, `fix_swaps.py`, `seq_track4.py`, `brown_solve.py`, `stitch.py`). See the next section.
8. **Self-supervised backbone training** (`ibot_boats.py`). See the section after next.
9. **Utilities** (`trace_sail.py`, `atlas_template.py`, `train_monitor.py`). A click-to-trace sail tool, an unbiased sail atlas, and a live training-log dashboard.

## How tracks are produced

- `seq_harvest.py` runs SAM 3 video tracking with the `sailboat` prompt in overlapping chunks and links identities across chunks by mask IoU on shared frames (its docstring).
- `fix_swaps.py` keeps SAM's ids and repairs only frames where a box is far (more than 0.5 box height) from the box predicted by interpolating the track's neighbouring detections. `retrack.py` is an alternative that re-links detections per frame with Hungarian matching on predicted position and size plus DINO appearance.
- `verify_tracks.py` checks that consecutive crops of a track show the same boat before any track-based training uses them.
- `seq_track4.py` and `brown_solve.py` smooth the observations into world coordinates. Heading is the direction of travel by construction, observations are the mast foot and masthead in the image, and the DINO heading enters as a robust observation. `brown_solve.py` also solves the drone's pose (yaw, pitch, height, position) and a shared focal length for the whole video.
- `stitch.py` chains solved 20 s chunks into a continuous solve; `harvest_night/extend.sh` extends a good solve forward and stops after two failing chunks or at a camera cut.
- The shell drivers that chain these are in `harvest_night/` (`seg_solve.sh`, `run_race_list.sh`, `extend.sh`) and `sam3_autolabel/` (`seq_pipeline_fast.sh`, `run_seq_all.sh`).

## Self-supervised DINOv2 training

`sam3_autolabel/ibot_boats.py` continues the training of a pretrained `dinov2_vits14` (loaded with `torch.hub`) on unlabelled boat crops. In the code:

- A student and an EMA teacher are built from the same weights (lines 230-231). Teacher momentum goes from 0.996 towards 1.0 over the run (line 473, `mom = 0.996 + ...`).
- The DINO term is student-view-1 against teacher-view-2 on the CLS token, with prototype heads, teacher centering and sharpening (the `center_c`, `center_p`, `tdist` and `sdist` definitions).
- The iBOT term is masked-patch prediction against the teacher's patch distribution, with 30-50% of patches masked.
- Optional extra terms (all off by default) add optical-flow correspondences between tracked frames (`--pair track --corr`), 3D-surface correspondences from approved fits (`--geo3d`), and region contrastive and ranking losses.
- The last `--unfreeze` blocks (default 12) of the student are trained; the earlier blocks are frozen.

The tracks matter to this training only in that `--pair track` takes the second view from another frame of the same tracked boat. The tracks themselves come from SAM 3 and the linking scripts above, not from the trained network.

The checkpoint `ibot_chain_s08000.pt` (not included) is the backbone that `seq_pipeline_fast.sh` passes to `tip_embed.py` and `dino_landmarks.py`.

## Shaping the encoding spaces (December 2026)

Later work made the boat features interpretable: a register model on frozen DINOv3 tokens with a heading you can read and turn, a speed with a confidence, and a small appearance code (v1 to v8). The v8 heading was then fed back into the no-buoy camera solve. On 22 held-out clips, direction disagreement between the half-solves fell from 11.9° to 9.7°, and self-consistent clips rose from 9 to 13.

- Write-up: [docs/ENCODING_SPACES.md](ENCODING_SPACES.md)
- Commands to re-run it: [docs/REPRODUCE_REGISTERS.md](REPRODUCE_REGISTERS.md)
- Figures: [docs/FIGURES.md](FIGURES.md)
- Code: [`registers/`](../registers/)

## Setup

Python 3.11 was used. `pip install -r requirements.txt`. SAM 3 is loaded from `facebook/sam3` through Hugging Face `transformers`; access to those weights is gated and must be requested separately. A CUDA GPU is needed for SAM 3 and the training scripts. Edit `/path/to/workspace` in the scripts to the directory where you keep the data. The scripts expect the same layout as this repository (`sam3_autolabel/`, `harvest_night/`, and a `harvest_run/` directory for outputs). `boat_template_fit.json` and `boat_template_cfj.json` at the root are the mesh dimensions and are required by `build_boat_mesh.py`.

## Usage

Commands below are taken from the scripts' argument parsers, docstrings and shell drivers. **Only the commands marked "executed" were run while preparing this repository.** The others were not run, because they need footage, weights and a GPU that are not here.

| Step | Command | Status |
|---|---|---|
| Unit tests for mask to YOLO conversion | `cd sam3_autolabel && python3 test_sam3_label.py` | executed, "all tests passed" |
| Argument help | `python3 approve_fits.py --help` (also `train_monitor.py`, `trace_sail.py`, `overnight_harvest.py`, `apply_headings.py`, `ibot_boats.py`) | executed |
| SAM 3 auto-label a folder of clips | `python3 run_full.py` (edit the `Config(...)` paths inside; it calls `sam3_label.run_all`) | not executed |
| Harvest random windows | `python3 -u overnight_harvest.py --video VIDEO --out DIR --windows N --nfr 6 --fps 2 --stride 1 --max-per-window 25 --target 12000 --min-free-gb 5 --seed 7` | not executed |
| Sequence harvest | `python3 seq_harvest.py FRAMES_DIR STEP [CHUNK]` | not executed |
| Approve fits | `python3 approve_fits.py --rows rows.pkl --out decisions.json --port 8077` then open `http://localhost:8077` | not executed |
| Heading head | `python3 heading_probe.py` | not executed |
| Apply headings | `python3 apply_headings.py --headings HEADINGS --out OUT` | not executed |
| Self-supervised training | `python3 ibot_boats.py --crops crops224.npy --out ibot.pt [--steps 3000 --bs 32 --unfreeze 12 --amp]` | not executed |
| Track smoothing | `python3 seq_track4.py OBS.pkl OUT_PREFIX INIT.pkl [fps]` | not executed |
| Whole-race solve | `python3 brown_solve.py HARVEST_DIR OUT_PREFIX` | not executed |
| Stitch chunks | `python3 stitch.py SEED_F0 OUT_PREFIX` | not executed |
| Extend a solve | `harvest_night/extend.sh SEED_F0 [max_chunks]` | not executed |
| Training dashboard | `python3 train_monitor.py --logs LOG_DIR --port 8090` | not executed |

**Network exposure.** `train_monitor.py`, `approve_fits.py` and `trace_sail.py` default to `127.0.0.1`. Passing `--host 0.0.0.0` exposes them to the network. `approve_fits.py` and `trace_sail.py` accept `--token`; `train_monitor.py` has no access control at all, so keep it on localhost.

## Verified results

Each number is quoted from a file in this repository.

**SAM 3 auto-labelling** (`results/logs/sam3_autolabel_summary.txt`). Over 1263 frames sampled at stride 30 (config in `sam3_autolabel/run_full.py`): 12218 boxes, 203 track ids, 8350 sailboat and 3868 motorboat, 0 overlaps. 682 detections were re-classed by a per-track vote.

**Distilled fast detector** (`results/logs/sail_det.log`). Trained on 2000 frames from 50 segments (13351 SAM boxes), tested on 320 frames from 8 held-out segments. At score 0.5: recall 0.952, precision 0.934. Median box IoU with SAM among matched boxes: 0.895. Speed 23 ms per frame, against about 100 s per segment for SAM, as noted in the same log.

**Human review of mesh fits** (counted from `results/harvest_approvals.json` and `results/fjbatch_approvals.json`). First set: 339 fits, 211 good and 128 rejected. Second set: 300 fits, 147 good and 153 rejected.

**Heading head** (`results/logs/heading_pooled.log`). With 1629 discovered labels from 7 segments plus the approved fits, on 44 hand-picked test boats: 0.95 within 45 degrees, median error 9 degrees, held-out bow-side accuracy 0.895. With the last two DINO blocks also tuned: 0.93 within 45 degrees, median 8 degrees, bow-side 0.905. The 44 picks and 22 groups are described in the same log.

**Fine-tuning DINO blocks for geometry** (`results/logs/geo_ft_compare.log`, 3183 train and 728 test boat-frames, 5 held-out segments). Heading median 6.6 degrees (0 blocks tuned) versus 5.9 degrees (4 blocks tuned); identity nearest-neighbour accuracy 0.97 in both.

**Self-supervised checkpoint quality** (`results/logs/ibot_checkpoint_scores.txt`, produced by `track_align.py`). Fraction of optical-flow-matched tokens whose nearest-neighbour feature match lies within one token: 0.814 at step 500 and 0.883 at step 8000 of the `ibot_chain` run, against 0.020 for shuffled targets. Median pixel error falls from 4.8 to 3.9. No score for the unmodified DINOv2 checkpoint is recorded in these files, so this table does not show how much the training improved on stock DINOv2.

**Self-supervised training logs** (`results/logs/train_*.log`). For example `train_viewbal.log` shows the loss falling from 16.295 at step 0 to 4.036 at step 3000. Several of the logs show higher final losses (for instance `train_rep.log`, loss 12.439 at step 2950), because they add extra loss terms.

**Sequence extension** (`results/logs/extend.log`). Across the logged extension chunks, 31 passed the gates and 63 failed.

**Overnight report** (`docs/overnight_report_2026-10-30.md`, written during the work and not independently re-run here). It reports 109 buoys kept in a solve of one shot, a heading agreement of 96% between DINO and the solve in the final map, and 3.0 kn fleet speed. Treat these as the author's notes.

## Layout

- `sam3_autolabel/` Python scripts: labelling, detector, harvesting, fitting, approval, heading, tracking, self-supervised training, utilities. Scripts import each other flatly, so run them from this directory.
- `harvest_night/` shell drivers for the overnight harvest, solve and extend runs.
- `results/` small logs, the dataset config and approval decisions quoted above.
- `docs/` the overnight report.
- `boat_template_fit.json`, `boat_template_cfj.json` mesh dimensions.

The original working directory holds 542 scripts in this folder; 412 of them (one-off experiments, versioned copies of solvers, visualisations) are not included.

## Limitations

- Not reproducible from this repository: footage, weights, crops and caches are absent, and many scripts read intermediate files that earlier scripts wrote.
- Several fits still need a human decision. The approval counts above show that about half of the fits in the reviewed sets were rejected.
- The self-supervised training is evaluated only by the label-free checks in `track_align.py` and by downstream heading and fit results. No comparison against stock DINOv2 is stored here.
- Paths are placeholders. Some scripts have hard-coded file names that belong to the original working directory.
- The solve fails across camera cuts; the extend logs show many failing chunks.
- Versions of dependencies were not recorded.

## Data note

The footage is not included. It is race video whose redistribution rights are not clear, so no frames, crops, masks or images of boats are committed, except the short footage previews on the front page and in `docs/media/`, included only while the repository is private.
