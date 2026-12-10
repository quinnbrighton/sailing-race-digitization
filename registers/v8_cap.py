"""Cap the v8 heading confidence before it enters the no-buoy solve (held-out clips only).
python v8_cap.py CLIP_DIR CROP_ROOT REG_SET CKPT

Variants: uncapped; plain caps (confidence <= 0.3 / 0.5 / 0.7); and a label-free per-clip trust gate: the median angle
between v8 and the current read-out in that clip (samples where both are fairly confident) sets a factor, 1 up to 15 deg,
falling linearly to 0.2 at 40 deg, which multiplies v8's confidence. Also scaled confidence (x0.1 / x0.03 / x0.01),
alone and added to the current read-out at full strength. Each gated variant also tried combined with the
current read-out. Scored by split-half disagreement, as in v8_solve.py.
"""
from __future__ import annotations

import sys

import numpy as np

from heading_resolve import halves
from kp_heading_joint import build
from reg_proto8 import Data6
from v8_solve import angle, to_world, v8_heads
from v8_solve_fig import v8_boats


def clip_agreement(c: str, data: dict, clip_dir: str, by: dict, head: np.ndarray, conf: np.ndarray) -> float:
    boats, _, cam = data[c]; tr = np.load(f"{clip_dir}/{c}_map_tracks.npz"); errs = []
    for b, bid in zip(boats, np.unique(tr["boat"])):
        los = b["ref"] - cam["pos"][b["k"]]; los = los / np.maximum(np.hypot(*los.T), 1e-9)[:, None]
        for j, s in enumerate(b["k"]):
            q = by.get((c, int(s), int(bid)))
            if q is not None and conf[q] > 0.5 and b["conf"][j] > 0.3:
                errs.append(angle(to_world(head[q:q + 1], los[j:j + 1]), b["hd"][j:j + 1])[0])
    return float(np.median(errs)) if len(errs) >= 10 else 90.0


def combine(cur: list[dict], new: list[dict]) -> list[dict]:
    out = []
    for a, b in zip(cur, new):
        s = a["hd"] * a["conf"][:, None] + b["hd"] * b["conf"][:, None]; n = np.hypot(*s.T)
        nb = dict(b); nb["hd"], nb["conf"] = s / np.maximum(n, 1e-9)[:, None], np.clip(n, 0, 1); out.append(nb)
    return out


def main() -> None:
    clip_dir, root, sd, ck = sys.argv[1:5]
    d = Data6(sd); r = np.load(f"{sd}/crops224_reg.npz")
    data, _ = build(clip_dir, root)
    clips = [c for c in sorted(set(r["clip"][d.test].tolist())) if c in data]
    sel = np.nonzero(np.isin(r["clip"], clips))[0]; head, conf = v8_heads(d, ck, sel)
    by = {(r["clip"][i], int(r["sample"][i]), int(r["boat"][i])): q for q, i in enumerate(sel)}
    agree = {c: clip_agreement(c, data, clip_dir, by, head, conf) for c in clips}
    gate = {c: float(np.clip(1 - 0.8 * (agree[c] - 15) / 25, 0.2, 1.0)) for c in clips}
    print("RESULT per-clip median disagreement between v8 and the current read-out (deg) -> trust factor:", flush=True)
    for c in clips:
        print(f"RESULT   {c:18s} {agree[c]:5.1f} deg -> {gate[c]:.2f}", flush=True)

    variants = {"current": lambda c: data[c][0]}
    for cap in (1.0, 0.7, 0.5, 0.3):
        variants[f"v8 cap {cap}" if cap < 1 else "v8 uncapped"] = (lambda cap_: lambda c: v8_boats(c, data, clip_dir, r, by, head, np.minimum(conf, cap_)))(cap)
    for sc in (0.1, 0.03, 0.01):
        variants[f"v8 x{sc}"] = (lambda s_: lambda c: v8_boats(c, data, clip_dir, r, by, head, conf * s_))(sc)
        variants[f"v8 x{sc} + current"] = (lambda s_: lambda c: combine(data[c][0], v8_boats(c, data, clip_dir, r, by, head, conf * s_)))(sc)
    variants["v8 gated"] = lambda c: v8_boats(c, data, clip_dir, r, by, head, conf * gate[c])
    variants["v8 gated + current"] = lambda c: combine(data[c][0], v8_boats(c, data, clip_dir, r, by, head, conf * gate[c]))
    variants["v8 cap 0.5 + current"] = lambda c: combine(data[c][0], v8_boats(c, data, clip_dir, r, by, head, np.minimum(conf, 0.5)))
    res = {n: {c: halves(f(c), data[c][2]) for c in clips} for n, f in variants.items()}
    base = np.array([res["current"][c] for c in clips])
    for n in variants:
        a = np.array([res[n][c] for c in clips]); ok = np.isfinite(a[:, 0]) & np.isfinite(base[:, 0])
        worst = np.max(a[ok, 0] - base[ok, 0])
        print(f"RESULT {n:22s} direction median {np.median(a[ok, 0]):5.1f} deg  speed median {np.median(a[ok, 1]):.2f} m/s  self-consistent {int(((a[:, 0] < 15) & (a[:, 1] < 0.5)).sum()):2d}/{len(clips)}"
              + ("" if n == "current" else f"  better {int((a[ok, 0] < base[ok, 0]).sum()):2d} worse {int((a[ok, 0] > base[ok, 0]).sum()):2d}  biggest loss {worst:+.1f} deg"), flush=True)
    print("RESULT direction disagreement per clip (deg):  " + "  ".join(n.replace("v8 ", "") for n in variants), flush=True)
    for c in clips:
        print(f"RESULT   {c:18s} " + "  ".join(f"{res[n][c][0]:5.1f}" for n in variants), flush=True)


if __name__ == "__main__":
    main()
