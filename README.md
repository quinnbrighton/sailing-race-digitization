# Sailing race digitization

**One drone video of a sailing race in, a live top-down map of every boat out**: where each boat is, which way it's heading and how fast it's going. There is no GPS on the boats and no camera calibration, just the broadcast footage. Underneath is a vision model whose internal representation was reshaped until its parts mean something you can read, turn and test.

![Race footage with every boat tracked, next to the top-down map the system builds](docs/media/solve.gif)

*Left: the footage, zoomed to follow the fleet. Right: the map worked out from the video alone, with the drone (black triangle and view cone), its height and tilt, and the solver's settings underneath. Dotted stretches are where a boat's sail points failed and its box, or a low-confidence detection, kept it on the map. The red ring is a buoy anchored to the bottom: it should stay put, and that's how the map is checked. Full videos: [this race](docs/media/solve_wtr2024d1b_94000.mp4), [a second](docs/media/solve_otr2026_28000.mp4), [a third](docs/media/solve_otr2026_85000.mp4).*

## Opening up the model

A neural network's understanding of an image is normally a long list of numbers that mean nothing to a person. It may "know" which way a boat is pointing, but you can't read it out, check it or change it. Most of this project went into fixing that: shaping the model's internal space so that its parts have names.

### Registers: named dials inside the model

A **register** is a named slot inside the model, such as *heading* or *speed*, that the model must fill with a value **and a confidence**. Training forces the information to go through that slot and nowhere else. Everything else the model sees goes into a small, separate **appearance code**. A decoder then has to redraw the boat (its sail shape and its internal feature map) from the registers and the code alone.

That makes the registers testable. Turn the heading dial by hand, ask the model to redraw the boat, and see whether it turns:

![Turning only the heading register turns the boat the model draws](docs/media/register_turn.gif)

*Real boats the model never trained on. Only the heading register changes, swept through 360°. The sail it draws narrows when the boat points toward or away from the camera and swings from side to side as it crosses the view. The colour map is the model's internal picture of the boat (the three strongest directions of its features), which reorganises to match.*

### The appearance code: what's left once direction is taken out

If direction really lives in the register, the appearance code should hold everything else, including how the sail is trimmed. To test that, hold the heading dial fixed and slide the code from a boat with its sail eased all the way out to one with its sail sheeted all the way in:

![Blending the appearance code from a sail-out boat to a sail-in boat while the heading stays fixed](docs/media/code_blend.gif)

*Two real boats crossing the view: A with the sail eased all the way out (edge-on to the camera), B with it sheeted all the way in (broadside). In each row the heading register is held fixed (crossing the view, top; coming toward the camera at an angle, bottom). As the code slides from A to B, the redrawn sail opens from edge-on to broadside and the feature pattern changes with it. The direction stays put. The model has split "which way the boat is going" (register) from "how its sail is set" (code).*

Getting there took eight versions. In early ones the decoder ignored the heading dial and read the exact sail shape straight out of the appearance code, because that was more accurate. The fix was to close that route: the code has to stay the same for one boat across seconds of video, and an adversary network tries to read heading from it while the code is trained to make that hard. (It isn't perfect: a probe can still read heading from the code to about 25°.) Turning the dial now moves the redrawn sail 24 px, up from 2 px.

### Teaching the backbone what a sail is

Every part of the model reads features from a vision backbone (DINOv3). It was fine-tuned with no labels at all, by asking each patch of sail to find the same patch in another frame of the same boat. The effect on its feature space:

![Off-the-shelf vs fine-tuned feature map of a sail](docs/figs/deck_embed_space.png)

*Each dot is a patch of sail from 14 boats, placed so that patches the model finds alike sit together, and coloured by where on the sail it really is. Off the shelf, the space is scattered into clumps. After fine-tuning, the colours form one continuous map of a sail, the same for every boat.*

![Does the model see a boat as one blob or distinct parts](docs/figs/deck_embed_final.png)

## From model to map

The readable parts pay off downstream.

- **The mast is a ruler.** Every boat in a one-design fleet has the same mast. How tall it looks, and where it sits in the frame, gives the distance to each boat and the drone's height, so no camera calibration is needed.
- **Registers become clues.** Heading and speed come with confidences, so they go straight into the camera solve: if a boat's look says it's sailing across at 2 m/s, any other apparent motion must be the drone's. Letting the solve also correct the drone's tilt stops boats being thrown across the map, and on clips the model never saw, the two halves of the fleet now agree on the camera's motion in 17 of 22 clips, up from 9.
- **Boats are never just dropped.** When the sail points fail, the box keeps the boat on the map. When the detector loses it, a low-threshold pass follows it until it's found again, and broken tracks are joined. None of those fallback positions are allowed to steer the solve.

## What this project shows

- **Interpretable representation learning:** registers you can read and turn, an appearance code with direction trained out of it, and checks that each part means what it claims.
- **Self-supervised learning:** a vision backbone taught what a sail is, with no hand labels.
- **3D vision from one uncalibrated camera:** keypoints, tracking through occlusion, and camera height, tilt and motion worked out from the scene itself.
- **Honest evaluation without ground truth:** buoys that must stay still, half-and-half solves that must agree, and catching a score that rewarded switching the model off.

## More detail

- [Technical write-up](docs/ENCODING_SPACES.md): every experiment, the numbers, and what isn't shown yet.
- [Pipeline reference](docs/PIPELINE.md): the earlier pipeline (SAM 3 segmentation, mesh fitting, DINO training, tracking) and its commands.
- [Reproducing the experiments](docs/REPRODUCE_REGISTERS.md) and the [figure index](docs/FIGURES.md). The code is in [`registers/`](registers/).

*Footage note: the short race footage previews on this page come from broadcast race video and are shown to illustrate the method.*
