# Figures index

Every figure committed under `docs/figs/`, in the order the story uses them. No figure contains race footage. In the two heading sweeps, the photo panels were blanked to respect the Data note in the main README. The figures that do show footage (the overlays on video frames, point-match and tack filmstrips, the side-by-side videos) are kept locally and are not in this repository.

| File | Shows | Made by | Used in |
|---|---|---|---|
| `deck_mast_ruler.png` | Sail height from the fitted keypoints vs the detector box, frame to frame | `registers/deck_figs.py` | ENCODING_SPACES §1 |
| `fig88_speed_heading_stitched_wtr2024d1b_94000.png` | Speed and heading of every boat over one minute | `registers/boat_stitch.py` | §1 |
| `fig93_camera_error.png` | Camera path error without buoys, against the buoy-pinned solve | `registers/buoy_check.py` | §1 |
| `deck_embed_space.png` | Sail patches from 14 boats laid out by feature similarity, stock vs fine-tuned DINO | `registers/deck_figs.py` | §2 |
| `deck_embed_final.png` | Similarity of spots a boat-height apart, before vs after fine-tuning | `registers/deck_figs.py` | §2 |
| `fig2_checkpoints.png` | Backbone checkpoints compared on held-out correspondence | earlier fine-tuning evaluation | background for §2 |
| `fig71_shape_code_map.png` | 29,840 boats in the shape code's two strongest directions | `registers/kp_code_map.py` | §3 |
| `fig72_folded_heading_axis.png` | Folded heading along the code's strongest direction | `registers/kp_heading_probe.py` | §3 |
| `fig57_gybes_before_now.png` | Shape code around 21 gybes, before and after the temporal loss | `registers/ae_heading_register.py` | §3 |
| `register_versions.png` | v4 to v8: heading control, token variation reproduced, keypoint error, heading error | `registers/writeup_figs.py` | §4 |
| `heading_sweep_v5.png` | v5: rebuild as only the heading register turns (photo panels blanked) | `registers/heading_sweep_fig.py` | §4 |
| `heading_sweep_v8.png` | v8: the same boats (photo panels blanked) | `registers/heading_sweep_fig.py` | §4 |
| `v8_solver_feedback.png` | v8 heading in the solve: held-out split-half, the scaling trap, buoy drift | `registers/writeup_figs.py` | §5 |
| `deck_v8_solves.png` | Four held-out clips solved with the old heading guesses vs v8 | `registers/v8_solve_fig.py` | §5 |
| `deck_v8_solves_scaled.png` | The same clips at heading weight ×1, ×0.1 and ×0.01 | `registers/v8_solve_fig.py` (`SCALES=1,0.1,0.01`) | §5 |

`fig2_checkpoints.png` comes from the earlier backbone evaluation. Its script is not in this repository.
| `../media/tracks_keypoints.gif` | Tracks with sail keypoints on the footage next to the live map | earlier pipeline (`boat_track_video_nobuoy.py`) | technical write-up |
| `../media/solve.gif`, `solve_*.mp4` | Buoy clips: zoomed footage and the map (v8 heading, tilt correction, speed prior) with drone position, view cone, height/tilt and solver settings; box, low-threshold and bridged gap fills | `registers/v8_video_final.py` | front page |
| `../media/register_turn.gif` | Held-out boats: the heading register swept 360°, redrawn sail and feature map | `registers/interp_anims.py` | front page |
| `../media/code_blend.gif` | Appearance code blended from a sail-out boat to a sail-in boat with the heading register fixed: the sail opens edge-on to broadside | `registers/interp_anims.py` | front page |
