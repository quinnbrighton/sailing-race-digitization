# Shaping the encoding spaces for interpretability

*Sailing race digitization, December 2026 work. Code in [`registers/`](../registers/); how to re-run it in [REPRODUCE_REGISTERS.md](REPRODUCE_REGISTERS.md); every figure is listed in [FIGURES.md](FIGURES.md).*

The goal is unchanged: one drone video of a race in, a top-down map of every boat out, with no camera calibration and no GPS on the boats. This note covers the December work. In it, the boat features stopped being a black box that a solver reads from, and became a set of encodings with named, checkable parts: a heading you can read and turn, a speed with a confidence, and a small appearance code that carries everything else.

Numbers are quoted from the run logs written by [`registers/runlog/`](../registers/runlog/), which are not in this repository. Where a number comes from a one-off check rather than a log, the text says so.

## 1. From video to a map

The pipeline that the encodings serve:

1. **Boats and sail keypoints.** A detector finds the sailboats. A keypoint decoder on fine-tuned DINO tokens places 49 points on each sail (the mast, the two lower corners, the edges and the middle).
2. **Mast height as the ruler.** Every boat in the fleet carries the same mast. So a mast's height in pixels, against where its waterline sits in the frame, gives the horizon row: the mast shrinks to zero there. How far off-centre masts lean gives the focal length, and the measured mast length gives the camera height, in masts, for each frame. Fitting the keypoint layout measures the mast far more steadily than the detector's box does (below).
3. **Camera motion.** Pan and tilt come from the skyline. Sideways and forward motion come from optical flow on the water plane, with the drift of the waves removed.
4. **Tracks.** Each waterline point is cast onto the water plane. Tracks are smoothed, fragments are stitched across short gaps, and a no-buoy joint solve lets the camera path shift where the boats' headings demand it.
5. **Checks without ground truth.**
   - **Buoys.** Anchored buoys must stay still. Three clips have buoys checked by eye.
   - **Split-half self-consistency.** Solve the camera with half the boats, then with the other half, and compare the travel directions and speeds they give.

![Mast height from the fitted keypoints is steadier than the detector box](figs/deck_mast_ruler.png)

*The ruler. Sail height from the fitted keypoints (blue) wobbles 0.8 to 1.7 px from frame to frame, against 1.9 to 2.7 px for the detector's box (grey).*

![Speed and heading of every boat over one minute](figs/fig88_speed_heading_stitched_wtr2024d1b_94000.png)

*What the solve produces: speed and heading for every boat over one minute of one race (lengths assume a 6 m mast).*

![Camera position error against the buoy-pinned path](figs/fig93_camera_error.png)

*How the camera path drifts without buoys, measured against the solve pinned to the buoys.*

## 2. Teaching the backbone what a sail is

The keypoints and every later encoding read DINO patch tokens. The backbone (DINOv3 ViT-S/16, run `v3long`) was trained further, with no labels, on boat crops. The second view is another frame of the same tracked boat, and an extra term asks optical-flow partners to find each other. The details are in the separate fine-tuning write-up; the effect on the encoding space is this:

![Off-the-shelf vs fine-tuned token map of a sail](figs/deck_embed_space.png)

*Each dot is a patch of sail from 14 boats, laid out by feature similarity and coloured by where on the sail it really is. Off the shelf, the closest look-alike in other footage is the same part of the sail 81% of the time. After fine-tuning it is 99%, and the colours form one smooth map of the sail.*

![Does the model see a boat as one blob or distinct parts](figs/deck_embed_final.png)

*Before fine-tuning, spots a boat-height apart look alike (0.59); after, they do not (0.00). The model describes parts, not one blob per boat.*

On held-out tracks, point tracking to the next frame within one token goes from 93.9% (stock DINOv3) to 99.3% (`v3long`), and exact-token matching goes from 59.2% to 83.1% (`jobs/eval_v3reg2k.out`).

## 3. The first code: an 8-number shape code

Before the registers, an autoencoder compressed the 49 keypoints into 8 numbers. Two findings shaped everything after it.

- **The code's main direction is the sail's apparent width and side.** It carries 75% of the variance, so heading is in there, but folded: toward and away from the camera look almost the same.
- **Codes jump at gybes.** When the boom crosses, the sail flips sides. An "upright" normalisation (foot at the origin, mast vertical) plus a loss tying each frame to its neighbours made the code change once, cleanly, instead of flickering.

![The shape code's two strongest directions](figs/fig71_shape_code_map.png)

*Every tracked boat (29,840 boats, 25 clips) in the shape code's two strongest directions, coloured by sideways travel, by toward/away travel, and by video.*

![Folded heading along the strongest direction](figs/fig72_folded_heading_axis.png)

*Heading with toward and away folded together lies along the strongest direction, which is why a plain read-out of this code could not tell bow from stern.*

![Gybes before and after the temporal loss](figs/fig57_gybes_before_now.png)

*21 gybes: the code's main direction around the moment the sail switches sides, before (left) and after (middle) the upright normalisation and neighbouring-frames loss.*

## 4. Registers: naming the parts of the encoding

A code that is only "8 numbers" is hard to trust or steer. The next step was **registers**: named inputs and outputs that the model either receives or must predict, each with a confidence. Everything else goes into a small appearance code. The prototypes (`reg_proto*.py`) run on frozen backbone tokens, so each version trains in about 25 to 65 minutes.

**What each register crop sees:** the 256 patch tokens of the crop, 49 keypoint tokens (keypoint identity, position, and the DINO feature sampled at that point), plus a position token (where the boat is in the frame and its pixel size), which is always given.

**What it predicts, with a confidence:**
- **Heading:** a von Mises distribution, direction plus concentration κ. Heading is the direction of travel relative to the camera's line of sight.
- **Speed:** a Gaussian on log speed.

Both are sometimes given and sometimes held out. Keypoints, tokens or both are randomly hidden during training. A decoder must rebuild the crop's token map and keypoints from the registers plus the appearance code.

The data is 48,002 crops from 113 clips. The split holds out one contiguous block of about 20% of each video, with a one-clip buffer on each side, so that neighbouring clips cannot leak into the test.

### What each version changed, and why

| Version | Change | What it showed |
|---|---|---|
| v1 | Frame (camera height and focal), pose and boat-identity registers; identity trained on nearby frames | Identity cheated: from geometry alone (no image), it still picked the same boat in a nearby frame 75% of the time against 18% chance (`jobs/proto_v1.out`), so it was reading position, not appearance |
| v2 | Frame given as input; identity from a pass with position hidden | Geometry-only identity fell to chance. Training broke down at step 3,000: batches held about 8 clips sharing wind, and the speed bias swung. Fixed with batches from distinct clips, averaged weights and warm-up |
| v3 | Nested identity codes | Stopped: boat identity is not wanted. The aim is to rebuild the token and pose maps, not to recognise the same boat again |
| v4 | Reconstruction: decoder rebuilds tokens (as a change from the average map) and keypoints through a 4 to 64 number bottleneck | Heading leaked into the appearance code: turning the heading register 180° moved the rebuilt keypoints only **2.0 px** |
| v5 | The appearance code is taken from the same boat 2.4 to 12 s away (swapped), so it cannot carry this frame's pose | The heading register now controls pose (**18.9 px**), but the token map is a blurry average: **8%** of the real boat-token variation reproduced (one-off check on 400 held-out boats) |
| v6 | 4 × 4 grid code, an extra per-frame "moment" code, a contrastive token loss, and a size-matching loss | Tokens up to **19.7%**, but the moment code took over pose again (**11.3 px**). The predicted camera height was worse than guessing the average |
| v7 | Frame register dropped; adversary keeps pose out of the moment code | Stopped at step 2,000 in favour of v8 (below) |
| **v8** | **No per-boat code at all** (boats of one class look the same). One code per crop: a 4 × 4 grid × up to 4 numbers, nested. It must stay close for the same boat a few seconds apart, relative to other boats, and an adversary removes heading and speed from it | **30.3%** of token variation reproduced, heading turn moves keypoints **24.0 px**, keypoints 6.2 px, heading 16.1° |

![How the register model changed, v4 to v8](figs/register_versions.png)

*Held-out boats. Logs: `jobs/proto_v4.out`, `proto_v5.out`, `proto_v6.out`, `proto_v8.out`; the v5 token figure is the one-off check noted in the table.*

**Why the heading register sometimes did not control pose.** The decoder had two routes to pose:
- the heading register: one angle, noisy, with trusted labels on only about 35% of crops
- the appearance code: computed from the same crop, so it can hold the exact sail shape

A rebuild loss rewards the more accurate route, so pose went through the code whenever it could (v4, v6). Closing that route forced the decoder to use the register: in v5 by swapping the code in from another moment, in v8 with the slowness pull and the adversary.

### Turning one register and watching the rebuild

![Heading sweep, v5](figs/heading_sweep_v5.png)

*v5. Only the heading register changes across each row. The rebuilt sail is broad when the boat crosses the view and edge-on toward or away from the camera, but the token maps are the same blob for both boats. (Photo panels removed; see Data note.)*

![Heading sweep, v8](figs/heading_sweep_v8.png)

*v8, same boats. Each boat keeps its own token pattern. Going from moving right to moving left swaps the bright hull blobs from side to side, and the sail keeps some width at 0° and 180°. The heading read-out is worse on these two boats (65° vs a true 100°, 40° vs 19°), in line with v8's 16.1° median.*

### The frame register, and the ratio that replaced it

Every crop is scaled to the boat's size, so nothing the decoder rebuilds needs metric scale. That is why the frame register went unused in v1 to v5: changing the given height by 30% moved the keypoints by 1.4 px. When v6 had to predict height, it did worse than guessing the average (18 to 19% error against 12%).

`cam_ident.py` asks which camera quantities boats can pin down at all. It predicts height, focal, tilt and horizon row with a full covariance, from pixel geometry only.

- **The labels are entangled.** Across flights, height correlates −0.80 with the horizon row and +0.72 with tilt: the drone climbs, tilts down and the horizon rises together.
- **With all the boats in a frame, only tilt is partly learnable** (share of spread explained +0.33; horizon +0.11; height and focal about 0). A single boat gives nothing.
- **A control shows the learned model memorises flights.** The camera's compass direction should be unlearnable, but the model scored −2.03 on it. With about 38 training flights, the learned covariance is not to be trusted.
- **One image ratio carries height:** log((waterline row − horizon row) ÷ mast length in pixels) correlates **0.97** with the solved height, given the true horizon. Across a frame's boats, mast length against waterline row is a line: its zero crossing is the horizon and its slope is 1/height. A plain line fit already gets correlation 0.63 for height.

So height belongs in the camera solve, as this ratio, not in the register model. The horizon-register variant is kept as `reg_proto7_horizon.py` for that purpose. Speed does not need height either, because the boat is its own ruler.

## 5. Feeding the encoding back into the solve

The v8 heading register (direction plus confidence A(κ) = I₁(κ)/I₀(κ)) replaced the old heading guesses in the no-buoy solve. Those old guesses were a straight-line read-out of the shape code, fitted with each clip held out.

- **Held-out clips** (22 clips, never trained on): the half-solves' direction disagreement fell from **11.9° to 9.7°**, speed disagreement from 0.51 to 0.38 m/s, and self-consistent clips rose from **9 to 13 of 22**. Heading error against the trusted labels fell from 18.9° to 16.5°. v8's more confident half is off by 12.6°, the rest by 22.5° (`jobs/v8solve_s6.out`, step-6,000 snapshot).
- **Buoy clips** (3 clips; in v8's training set, though v8 did not memorise: 14.5° on training clips vs 16.5° held out): buoy drift is 7.9 m against 8.3 m, and apparent buoy speed 0.63 against 0.71 m/s. That is about level overall, better on the wtr2024 clip (5.0 vs 8.8 m) and slightly worse on the two otr2026 clips (`jobs/v8buoys.out`).
- **The split-half check cannot set the heading weight.** Turning v8's weight down makes the split-half score look better and better, down to **0.0° with no heading at all** (`jobs/nohead.out`), because both halves fall back to the same uncorrected camera. The buoys show the truth: at ×0.01 the drift nearly doubles (14.6 m, close to no heading's 16.4 m). Capping the confidence at 0.3 to 0.7 changes almost nothing, because the solve's heading weight acts as a near-hard constraint.

![Feeding v8 heading back into the solve](figs/v8_solver_feedback.png)

*Left: held-out self-consistency. Middle: the split-half score rewards switching heading off. Right: the buoys, which do not.*

![Held-out clips solved with current guesses vs v8](figs/deck_v8_solves.png)

*Four held-out clips. Thick lines are the full solve; thin solid and dashed lines are the two half-solves. Rows 1 to 3 improve; row 4 (otr2026 at 6:40) gets worse, with long implausible streaks.*

![Solve at different heading weights](figs/deck_v8_solves_scaled.png)

*The same clips at heading weight ×1, ×0.1 and ×0.01. The ×0.01 column is close to no heading correction at all, which is why its halves agree.*

## 6. Letting the camera tilt, and a speed prior

**Tilt.** The solve corrected the camera's position and pan at every sample, but kept its tilt at the first estimate. When the drone tilts, a distant boat's range is very sensitive to the angle, so boats were thrown across the map (up to 5% of track samples faster than 5 m/s). `tilt_solve.py` adds a tilt correction per sample: to first order, a point at range r from a camera at height h moves along the line of sight by (h² + r²) / h per radian, which is linear, so it joins the same least-squares solve. With tilt off it reproduces the old solve exactly (checked).

| | Track samples > 5 m/s | Buoy drift | Apparent buoy speed | Held-out split-half (speed) | Self-consistent (held-out) |
|---|---|---|---|---|---|
| old guesses, tilt fixed | 1.0% / 4.8% | 8.3 m | 0.71 m/s | 0.51 m/s | 9 / 22 |
| old guesses, tilt corrected | 0.0% / 0.3% | 7.3 m | 0.45 m/s | 0.31 m/s | 15 / 22 |
| v8 heading, tilt corrected | 0.1% / 0.2% | 7.4 m | 0.48 m/s | 0.28 m/s | 14 / 22 |

*(First column: buoy clips / held-out clips. A stiff tilt setting, as stiff as pan, beat a flexible one. Logs: `jobs/tilttest.out`.)*

**Speed prior.** With the heading fixing each boat's direction, "speed along that heading equals the v8 speed register" is also a linear constraint, weighted by the register's confidence. If a boat's look says 2 m/s, leftover apparent motion is attributed to the camera. On the buoy clips, a light weight helps on top of tilt: with v8 headings, buoy drift 7.4 → 6.6 m and apparent speed 0.48 → 0.38 m/s. Heavier weights lose most of the gain (`jobs/speedtest.out`). The held-out check of the speed prior was still running when this was written.

## What is not shown yet

- **otr2026.** v8 helps the wtr2024 footage and makes otr2026 no better, sometimes worse. The labels v8 rejects in training cluster there too (the worst fifth of clips hold 39% of rejections; 5 of the worst 6 are otr2026). It is not settled whether the labels or v8 are wrong there.
- **The heading labels come from earlier solves.** Heading-error numbers compare sources against a shared reference, not ground truth.
- **v8 is used only on clips it never saw.** Using it on every clip needs cross-fitting (five models, each leaving out a fifth of the clips), which has not been run.
- **Speed labels are over the ground, not through the water.** The water speed the wake tokens see is not yet supervised.
- **The buoy check covers three clips,** and all three are in v8's training set.
- **The appearance code is very consistent per boat** (same boat 0.06 of the distance to other boats), so in practice it acts as a per-boat style code. Its use for checking track stitching has not been tried.
