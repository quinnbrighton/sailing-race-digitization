"""Do anchored buoys stay put?  Solver camera path vs the heading-prior camera path.  python buoy_check.py CLIP_DIR CROP_ROOT BUOY_DIR"""
from __future__ import annotations

import sys

import numpy as np

from kp_heading_joint import build, solve

BUOYS = [("otr2026_28000", 0), ("otr2026_28000", 1), ("otr2026_85000", 0), ("otr2026_85000", 1), ("wtr2024d1b_94000", 0), ("wtr2024d1b_94000", 1)]  # checked by eye: round red marks


def main() -> None:
    clip_dir, root, bdir = sys.argv[1:4]
    data, _ = build(clip_dir, root)
    t = np.load(f"{bdir}/tracks.npz", allow_pickle=True)
    buoys = []
    for c, i in BUOYS:
        j = [q for q in range(len(t["clip"])) if t["clip"][q] == c and t["id"][q] == i][0]
        buoys.append((c, i, t["world"][j].astype(float), t["k"][j].astype(int)))

    def stats(shifts: dict[str, np.ndarray]) -> list[tuple[float, float]]:
        out = []
        for c, _, w, k in buoys:
            tsec = data[c][2]["tsec"][k]
            p = w + shifts[c][k]
            sl = np.array([np.polyfit(tsec, p[:, a], 1)[0] for a in range(2)])
            out.append((np.hypot(*sl) * 6, np.hypot(*(p[-5:].mean(0) - p[:5].mean(0))) * 6))
        return out

    zero = {c: np.zeros((data[c][1], 2)) for c in set(b[0] for b in buoys)}
    res = {"solver as it is": stats(zero)}
    for wh, cs in ((0.5, 100.0), (0.5, 1.0), (5.0, 100.0), (5.0, 1.0), (50.0, 100.0), (50.0, 1.0)):
        res[f"heading penalty {wh:g}, camera {'stiff' if cs > 10 else 'loose'}"] = stats({c: solve(data[c][0], data[c][1], wh, cs)[1] for c in zero})
    print("apparent speed of each anchored buoy on the map, m/s (0 = correct)   [and metres moved start to end]")
    print(f"{'':<36}" + "".join(f"{c.split('_')[0][:3]} {int(c.split('_')[1]) / 29.97 // 60:.0f}m #{i}".rjust(14) for c, i, _, _ in buoys) + "      mean")
    for name, st in res.items():
        print(f"{name:<36}" + "".join(f"{a:>6.2f} [{b:>4.1f}]" for a, b in st) + f"   {np.mean([a for a, _ in st]):>6.2f}")
    for c, i, w, k in buoys:
        cam = data[c][2]
        print(f"   {c} #{i}: seen {cam['tsec'][k[-1]] - cam['tsec'][k[0]]:.0f} s, {np.hypot(*(w.mean(0) - cam['pos'][k].mean(0))) * 6:.0f} m from the camera; camera moved {np.hypot(*(cam['pos'][k[-1]] - cam['pos'][k[0]])) * 6:.0f} m in that time according to the solver")


if __name__ == "__main__":
    main()
