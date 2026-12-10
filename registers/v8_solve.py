"""Feed the v8 register model's heading (with its confidence) into the no-buoy track solve, on the held-out clips only.
python v8_solve.py CLIP_DIR CROP_ROOT REG_SET CKPT [OUT_TAG]

v8's heading labels came from earlier solves, so only split_v2 TEST clips (never trained on) are scored.
Heading guesses per track sample, three ways:
  current   straight-line read-out of the old shape code (kp_heading_joint.build, each clip held out of its fit)
  v8        v8 heading register: direction + confidence A(kappa) = I1/I0 (mean cos of the error), placed on the map with
            the line of sight, carried along each track between crops (0.8 s apart; none across gaps over 1.6 s)
  both      confidence-weighted sum of the two
Scored by split-half disagreement (solve with half the boats, then the other half: travel direction and speed) and by
heading error against the trusted labels at the crop samples.
"""
from __future__ import annotations

import copy
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import i0e, i1e

from buoy_anchor import solve
from heading_resolve import STIFF, WH, halves
from kp_heading_joint import build
from reg_proto import DEV
from reg_proto8 import Data6, Proto8, forward

GAP_S = 1.6


def v8_heads(d: Data6, ck: str, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    net = Proto8().to(DEV); net.load_state_dict(torch.load(ck, map_location=DEV, weights_only=False)["state"]); net.eval()
    hs, ks = [], []
    with torch.no_grad():
        for a in range(0, len(idx), 256):
            p = forward(net, d.batch(idx[a:a + 256]), False)["pose"]
            hs.append(F.normalize(p[:, :2], dim=1).cpu().numpy()); ks.append(torch.exp(p[:, 2].clamp(-3, 5)).cpu().numpy())
    kap = np.concatenate(ks)
    return np.concatenate(hs), i1e(kap) / i0e(kap)


def to_world(rel: np.ndarray, los: np.ndarray) -> np.ndarray:
    """(sideways, away) relative to the line of sight -> map direction (same convention as kp_heading_joint.build)."""
    return rel[:, 1:2] * los + rel[:, 0:1] * np.stack([los[:, 1], -los[:, 0]], 1)


def angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9); b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))


def main() -> None:
    clip_dir, root, sd, ck = sys.argv[1:5]; tag = sys.argv[5] if len(sys.argv) > 5 else "v8"
    d = Data6(sd); r = np.load(f"{sd}/crops224_reg.npz")
    test_clips = sorted(set(r["clip"][d.test].tolist()))
    data, clips = build(clip_dir, root)
    test_clips = [c for c in test_clips if c in data]
    sel = np.nonzero(np.isin(r["clip"], test_clips))[0]
    head, conf = v8_heads(d, ck, sel)
    print(f"RESULT {len(test_clips)} held-out clips, {len(sel)} crops; v8 confidence median {np.median(conf):.2f}", flush=True)
    by = {(r["clip"][i], int(r["sample"][i]), int(r["boat"][i])): q for q, i in enumerate(sel)}

    src: dict[str, dict[str, list[dict]]] = {"current": {}, "v8": {}, "both": {}}
    e_lin, e_v8, e_both, c_v8 = [], [], [], []
    for c in test_clips:
        boats, ns, cam = data[c]; tr = np.load(f"{clip_dir}/{c}_map_tracks.npz")
        src["current"][c] = boats; src["v8"][c] = []; src["both"][c] = []
        for bi, (b, bid) in enumerate(zip(boats, np.unique(tr["boat"]))):
            k = b["k"]; los = b["ref"] - cam["pos"][k]; los = los / np.maximum(np.hypot(*los.T), 1e-9)[:, None]
            have = [(j, by[(c, int(s), int(bid))]) for j, s in enumerate(k) if (c, int(s), int(bid)) in by]
            vec = np.zeros((len(k), 2))
            if have:
                js = np.array([j for j, _ in have]); qs = np.array([q for _, q in have])
                w = to_world(head[qs], los[js]) * conf[qs][:, None]
                t = b["t"]
                for ax in (0, 1):
                    vec[:, ax] = np.interp(t, t[js], w[:, ax])
                near = np.min(np.abs(t[:, None] - t[js][None, :]), 1) <= GAP_S / 2
                inside = (t >= t[js].min() - GAP_S / 2) & (t <= t[js].max() + GAP_S / 2)
                vec[~(near & inside)] = 0
                lab = np.array([d.head_ok[sel[q]] for q in qs])
                if lab.any():
                    ytrue = to_world(np.stack([d.head[sel[q]] for q in qs[lab]]), los[js[lab]])
                    e_lin.append(angle(b["hd"][js[lab]], ytrue)); e_v8.append(angle(w[lab], ytrue)); c_v8.append(conf[qs[lab]])
                    both_v = b["hd"][js[lab]] * b["conf"][js[lab], None] + w[lab]; e_both.append(angle(both_v, ytrue))
            nb = copy.copy(b); n = np.hypot(*vec.T)
            nb["hd"], nb["conf"] = vec / np.maximum(n, 1e-9)[:, None], np.clip(n, 0, 1)
            src["v8"][c].append(nb)
            bb = copy.copy(b); s = b["hd"] * b["conf"][:, None] + vec; n2 = np.hypot(*s.T)
            bb["hd"], bb["conf"] = s / np.maximum(n2, 1e-9)[:, None], np.clip(n2, 0, 1)
            src["both"][c].append(bb)

    el, ev, eb, cv = (np.concatenate(v) for v in (e_lin, e_v8, e_both, c_v8))
    hi = cv >= np.median(cv)
    print(f"RESULT heading error vs trusted labels at {len(el)} crop samples (median): current {np.median(el):.1f} deg | v8 {np.median(ev):.1f} deg "
          f"(confident half {np.median(ev[hi]):.1f}, rest {np.median(ev[~hi]):.1f}) | both {np.median(eb):.1f} deg", flush=True)
    res = {}
    for name, bs in src.items():
        res[name] = {c: halves(bs[c], data[c][2]) for c in test_clips}
    base = np.array([res["current"][c] for c in test_clips])
    for name in src:
        a = np.array([res[name][c] for c in test_clips]); ok = np.isfinite(a[:, 0]) & np.isfinite(base[:, 0])
        kept = int(((a[:, 0] < 15) & (a[:, 1] < 0.5)).sum())
        print(f"RESULT {name:8s} split-half disagreement over {ok.sum()} clips: direction median {np.median(a[ok, 0]):.1f} deg, speed median {np.median(a[ok, 1]):.2f} m/s; "
              f"self-consistent clips {kept}/{len(test_clips)}" + ("" if name == "current" else f"; direction better in {int((a[ok, 0] < base[ok, 0]).sum())}, worse in {int((a[ok, 0] > base[ok, 0]).sum())}"), flush=True)
    for c in test_clips:
        print("RESULT   " + c.ljust(18) + "  ".join(f"{n} {res[n][c][0]:5.1f} deg {res[n][c][1]:4.2f} m/s" for n in src), flush=True)
    for name in ("v8", "both"):
        for c in test_clips:
            sol = solve(src[name][c], [], data[c][2]["pos"], WH, STIFF, True)
            np.savez(f"{clip_dir}/{c}_map_nobuoy_{tag}_{name}.npz", shift=sol["shift"], pan=sol["pan"])


if __name__ == "__main__":
    main()
