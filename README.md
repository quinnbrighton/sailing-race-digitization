# Sailing race digitization

**One drone video of a sailing race in, a live top-down map of every boat out**: where each boat is, which way it's heading and how fast it's going. There is no GPS on the boats and no camera calibration, just the broadcast footage.

![Race footage with every boat tracked, next to the top-down map the system builds](docs/media/solve_tilt_speed.gif)

*Left: the footage, zoomed to follow the fleet, with every boat found and numbered. Middle and right: the map the system works out from the video alone, before and after letting it correct the drone's tilt and use each boat's predicted speed. A hollow marker is a boat that has dropped out of view, kept at its last known spot. The red ring is a buoy anchored to the bottom: if the map is right it stays put, and that's how the results are checked. Full videos: [this clip](docs/media/solve_tilt_speed_wtr2024d1b_94000.mp4), [a second race](docs/media/solve_tilt_speed_otr2026_28000.mp4), [a third](docs/media/solve_tilt_speed_otr2026_85000.mp4).*

## What it does

1. **Finds every boat** in each frame and places 49 points on its sail.
2. **Uses the mast as a ruler.** Every boat in a one-design fleet carries the same mast, so how tall a mast looks, and where it sits in the frame, tells you how far away it is and how high the drone is flying.
3. **Works out how the drone moves** (drifting, turning, tilting) from the skyline and the water.
4. **Places every boat on a map** and follows it through the race, including through crowded starts where boats overlap.

![The finish of a start sequence: boxes on the footage and the matching top-down tracks](docs/figs/fig90_stitched_dotted_wtr2024d1b_94000.png)

*A one-minute start sequence. Six boats converge on the line and overlap in the image (left), but each keeps its own track on the map (right). The orange dots are buoys, which stay where they should. Grid squares are 30 m.*

![Two and a half minutes of a race placed on the water](docs/figs/fig53_topdown_150s.png)

*151 seconds of another race. The white grid drawn on the footage is fixed to the water, and the map on the right is that same grid seen from above.*

From the map, every boat's speed and heading follow directly:

![Speed and heading of every boat over one minute](docs/figs/fig88_speed_heading_stitched_wtr2024d1b_94000.png)

## What's a register, and why it matters

A neural network's understanding of an image is normally a long list of numbers that mean nothing to a person. It may "know" which way a boat is pointing, but you can't read it out, check it or correct it.

A **register** is a named slot inside the model, such as *heading* or *speed*, that the model has to fill with a value **and a confidence**. The model is trained so that this information really does go through that slot and nowhere else. The rest of what it sees goes into a small, separate appearance code.

That buys three things.

- **You can read it.** The model reports "this boat is crossing left to right, and I'm fairly sure", in plain units, with an honest confidence. Its confident guesses really are more accurate (about 13° off, against 22° for the rest).
- **You can steer it.** Change only the heading register and ask the model to redraw the boat. If the register really means heading, the sail turns:

![Turning only the heading register turns the boat the model draws](docs/figs/heading_sweep_v8.png)

*Each row is one real boat. From left to right, only the heading register changes. The sail the model draws narrows when the boat points toward or away from the camera and widens when it crosses the view. The colour maps below show the model's internal picture of the boat changing to match.*

- **Other systems can use it.** Because the heading and speed come with confidences, they can go straight into the map-building step. There they act as clues that help work out how the drone moved: if a boat's look says it's sailing at 2 m/s, any extra apparent motion must be the drone. Adding them, along with letting the solver correct the drone's up-and-down tilt, keeps the buoys stiller and stops boats from being flung across the map when the drone tilts.

The buoy clips shown here were part of the model's training data. That's by design: each round of maps produces better labels, which train a better model, which produces better maps. Checks on clips the model never saw are in the technical write-up.

## What this project shows

- **Computer vision from a single uncalibrated camera:** detection, keypoints, tracking through occlusion, and camera geometry worked out from the scene itself.
- **Self-supervised learning:** a vision backbone (DINOv3) taught what a sail is, with no hand labels.
- **Interpretable representations:** registers that you can read, test and turn, instead of a black box.
- **Honest evaluation without ground truth:** buoys that must stay still, solves that must agree with themselves, and catching a score that rewarded the wrong thing.

## More detail

- [Technical write-up](docs/ENCODING_SPACES.md): every experiment, the numbers, and what isn't shown yet.
- [Pipeline reference](docs/PIPELINE.md): the earlier pipeline (SAM 3 segmentation, mesh fitting, DINO training, tracking) and its commands.
- [Reproducing the experiments](docs/REPRODUCE_REGISTERS.md) and the [figure index](docs/FIGURES.md). The code is in [`registers/`](registers/).

*Footage note: the short race footage previews on this page come from broadcast race video and are shown to illustrate the method.*
