"""Speed prior from the v8 speed register in the solve (on top of the stiff tilt correction).
python speed_test.py

Each crop's v8 speed (m/s -> masts/s at a 6 m mast) and confidence exp(-sd of log speed) are carried along its track
(none further than 0.8 s from a crop). Heading sources: current read-out, v8 x1. Speed weight 0 (off) / 10 / 100 / 1000
(the heading weight is 500). Buoy clips: buoy drift + apparent speed. Held-out clips: split-half. Both: fast samples.
"""
from __future__ import annotations

import numpy as np
import torch

from buoy_anchor import moved
from buoy_check import BUOYS
from heading_resolve import STIFF, WH
from kp_heading_joint import build
from reg_proto import DEV
from reg_proto8 import Data6, Proto8, forward
from tilt_solve import halves, place, solve
from tilt_test import speeds
from v8_overlay import CK, HR, crop_index
from v8_solve import GAP_S
from v8_solve_fig import v8_boats

WSP = (0.0, 10.0, 100.0, 1000.0)


def v8_speed(d: Data6, sel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    net = Proto8().to(DEV); net.load_state_dict(torch.load(CK, map_location=DEV, weights_only=False)["state"]); net.eval(); mu, sd = [], []
    with torch.no_grad():
        for a in range(0, len(sel), 256):
            p = forward(net, d.batch(sel[a:a + 256]), False)["pose"].cpu().numpy()
            mu.append(np.exp(p[:, 3] * d.ss + d.sm)); sd.append(np.exp(0.5 * np.clip(p[:, 4], -6, 6)) * d.ss)
    return np.concatenate(mu), np.concatenate(sd)


def with_speed(c: str, bs: list[dict], clip_dir: str, by: dict, mu: np.ndarray, sd: np.ndarray) -> list[dict]:
    tr = np.load(f"{clip_dir}/{c}_map_tracks.npz"); out = []
    for b, bid in zip(bs, np.unique(tr["boat"])):
        have = [(j, by[(c, int(s), int(bid))]) for j, s in enumerate(b["k"]) if (c, int(s), int(bid)) in by]
        nb = dict(b); nb["spd"], nb["spd_c"] = np.zeros(len(b["k"])), np.zeros(len(b["k"]))
        if have:
            js = np.array([j for j, _ in have]); qs = np.array([q for _, q in have]); t = b["t"]
            nb["spd"] = np.interp(t, t[js], mu[qs] / 6.0); nb["spd_c"] = np.interp(t, t[js], np.exp(-sd[qs]))
            nb["spd_c"][np.min(np.abs(t[:, None] - t[js][None, :]), 1) > GAP_S / 2] = 0
        out.append(nb)
    return out


def main() -> None:
    d = Data6(f"{HR}/regset"); r = np.load(f"{HR}/regset/crops224_reg.npz")
    t = np.load(f"{HR}/clips/buoys/tracks.npz", allow_pickle=True); buoys: dict[str, list] = {}
    for c, i in BUOYS:
        j = [q for q in range(len(t["clip"])) if t["clip"][q] == c and t["id"][q] == i][0]
        buoys.setdefault(c, []).append((t["world"][j].astype(float), t["k"][j].astype(int)))
    for group, clip_dir, root, clips, match in (("BUOY CLIPS", f"{HR}/clips", f"{HR}/sail_crops", sorted(buoys), True),
                                                ("HELD-OUT CLIPS", f"{HR}/clips_sens2", f"{HR}/sail_crops_sens2", sorted(set(r["clip"][d.test].tolist())), False)):
        data, _ = build(clip_dir, root); clips = [c for c in clips if c in data]
        by, head, conf = crop_index(d, r, clip_dir, clips, match)
        mu, sd = v8_speed(d, np.nonzero(np.isin(r["clip"], clips))[0])
        print(f"RESULT ===== {group} ({len(clips)}), tilt correction on (stiff) =====", flush=True)
        for src in ("current", "v8 x1"):
            for wsp in WSP:
                drift, bsp, dis, fast, top, agree = [], [], [], [], [], []
                for c in clips:
                    _, _, cam = data[c]
                    bs = data[c][0] if src == "current" else v8_boats(c, data, clip_dir, r, by, head, conf)
                    bs = with_speed(c, bs, clip_dir, by, mu, sd)
                    sol = solve(bs, cam["pos"], cam["cam_h"], WH, STIFF, True, 1.0, wsp)
                    sp = speeds(bs, cam, sol); fast.append(np.mean(sp > 5)); top.append(np.percentile(sp, 99.5))
                    reg = np.concatenate([b["spd"] * 6 for b in bs]); cw = np.concatenate([b["spd_c"] for b in bs]) > 0
                    agree.append(np.median(np.abs(np.log(np.maximum(sp[cw], 0.2)) - np.log(np.maximum(reg[cw], 0.2)))))
                    if match:
                        for w, k in buoys[c]:
                            p = place(w, k, cam["pos"], sol); drift.append(moved(p)); bsp.append(np.median(np.hypot(*(p[25:] - p[:-25]).T)) * 6 / 5)
                    else:
                        dis.append(halves(bs, cam, WH, STIFF, True, 1.0, wsp))
                line = (f"RESULT {src:8s} speed weight {wsp:6.0f}: track samples > 5 m/s {100 * np.mean(fast):4.1f}%, fastest 0.5% {np.median(top):4.1f} m/s, "
                        f"track vs register speed {100 * (np.exp(np.median(agree)) - 1):3.0f}% apart")
                if match:
                    line += f" | buoys drift {np.mean(drift):5.1f} m, apparent speed {np.mean(bsp):.2f} m/s"
                else:
                    a = np.array(dis); ok = np.isfinite(a[:, 0])
                    line += f" | halves disagree {np.median(a[ok, 0]):4.1f} deg, {np.median(a[ok, 1]):.2f} m/s, self-consistent {int(((a[:, 0] < 15) & (a[:, 1] < 0.5)).sum())}/{len(clips)}"
                print(line, flush=True)


if __name__ == "__main__":
    main()
