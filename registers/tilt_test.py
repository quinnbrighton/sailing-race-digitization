"""Does a per-sample tilt correction stop boats being thrown across the map?
python tilt_test.py

Heading sources: current read-out, v8 heading register (x1). Tilt: off (= buoy_anchor.solve), stiff (as stiff as pan),
flexible (a third of that). Buoy clips (harvest_run/clips, in v8's training set): buoy drift and apparent speed.
Held-out clips (clips_sens2): split-half disagreement. Both: share of track samples faster than 5 m/s, and the worst.
"""
from __future__ import annotations

import numpy as np

import buoy_anchor
from boat_iterative import fit as smooth_fit
from buoy_anchor import moved
from buoy_check import BUOYS
from heading_resolve import STIFF, WH
from kp_heading_joint import build
from reg_proto8 import Data6
from tilt_solve import halves, place, solve
from v8_overlay import HELD, HR, crop_index
from v8_solve_fig import v8_boats

SETTINGS = (("tilt off", False, 1.0), ("tilt stiff", True, 1.0), ("tilt flexible", True, 1 / 3))


def speeds(bs: list[dict], cam, sol: dict) -> np.ndarray:
    out = []
    for b in bs:
        one = np.ones(len(b["k"]))
        p = smooth_fit({"t": b["t"], "obs": place(b["raw"], b["k"], cam["pos"], sol), "cam": cam["pos"][b["k"]]}, one > 0, one, one, 2.0) * 6
        out.append(np.hypot(*np.gradient(p, b["t"], axis=0).T))
    return np.concatenate(out)


def main() -> None:
    d = Data6(f"{HR}/regset"); r = np.load(f"{HR}/regset/crops224_reg.npz")
    t = np.load(f"{HR}/clips/buoys/tracks.npz", allow_pickle=True)
    buoys: dict[str, list] = {}
    for c, i in BUOYS:
        j = [q for q in range(len(t["clip"])) if t["clip"][q] == c and t["id"][q] == i][0]
        buoys.setdefault(c, []).append((t["world"][j].astype(float), t["k"][j].astype(int)))
    checked = False
    for group, clip_dir, root, clips, match in (("BUOY CLIPS", f"{HR}/clips", f"{HR}/sail_crops", sorted(buoys), True),
                                                ("HELD-OUT CLIPS", f"{HR}/clips_sens2", f"{HR}/sail_crops_sens2", sorted(set(r["clip"][d.test].tolist())), False)):
        data, _ = build(clip_dir, root); clips = [c for c in clips if c in data]
        by, head, conf = crop_index(d, r, clip_dir, clips, match)
        if not checked:
            c = clips[0]; bs, _, cam = data[c]
            a = buoy_anchor.solve(bs, [], cam["pos"], WH, STIFF, True); b_ = solve(bs, cam["pos"], cam["cam_h"], WH, STIFF, False)
            print(f"RESULT check: tilt off reproduces the original solve: max shift difference {np.abs(a['shift'] - b_['shift']).max() * 6:.2e} m, "
                  f"pan {np.abs(a['pan'] - b_['pan']).max():.2e}; cam_h per sample {np.asarray(cam['cam_h']).shape}", flush=True)
            checked = True
        print(f"RESULT ===== {group} ({len(clips)}) =====", flush=True)
        for src in ("current", "v8 x1"):
            for name, tilt, soft in SETTINGS:
                drift, bsp, dis, fast, top, tl = [], [], [], [], [], []
                for c in clips:
                    _, _, cam = data[c]
                    bs = data[c][0] if src == "current" else v8_boats(c, data, clip_dir, r, by, head, conf)
                    sol = solve(bs, cam["pos"], cam["cam_h"], WH, STIFF, tilt, soft)
                    sp = speeds(bs, cam, sol); fast.append(np.mean(sp > 5)); top.append(np.percentile(sp, 99.5)); tl.append(np.degrees(np.abs(sol["tilt"]).max()))
                    if match:
                        for w, k in buoys[c]:
                            p = place(w, k, cam["pos"], sol); drift.append(moved(p)); bsp.append(np.median(np.hypot(*(p[25:] - p[:-25]).T)) * 6 / 5)
                    else:
                        dis.append(halves(bs, cam, WH, STIFF, tilt, soft))
                line = f"RESULT {src:8s} {name:14s} track samples > 5 m/s {100 * np.mean(fast):4.1f}%, fastest 0.5% {np.median(top):4.1f} m/s, largest tilt correction {np.median(tl):4.2f} deg"
                if match:
                    line += f" | buoys drift {np.mean(drift):5.1f} m, apparent speed {np.mean(bsp):.2f} m/s"
                else:
                    a = np.array(dis); ok = np.isfinite(a[:, 0])
                    line += f" | halves disagree {np.median(a[ok, 0]):4.1f} deg, {np.median(a[ok, 1]):.2f} m/s, self-consistent {int(((a[:, 0] < 15) & (a[:, 1] < 0.5)).sum())}/{len(clips)}"
                print(line, flush=True)


if __name__ == "__main__":
    main()
