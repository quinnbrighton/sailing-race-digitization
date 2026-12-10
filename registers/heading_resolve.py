"""Re-solve every clip with no buoy data, taking the heading guesses from a small network on the frozen shape code.
python heading_resolve.py CLIP_DIR CROP_ROOT BUOY_DIR
Round 1: heading guesses from the linear read-out -> no-buoy solve -> self-consistent clips give heading labels.
Round 2: a small network on the frozen code is trained on those labels (never on the clip it is applied to),
         its guesses replace the linear ones, and every clip is solved again.
Scored by how still the known buoys stay (three clips) and by the split-half self-consistency (all clips)."""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

from ae_heading_register import SHOT_CHANGE
from boat_iterative import fit as smooth_fit
from buoy_anchor import moved, place, solve
from buoy_check import BUOYS
from kp_heading_head import angle_err, fit as fit_head
from kp_heading_joint import build
from kp_heading_prior import codes
from kp_topdown import KP_DIR
from kp_topdown_embed import AE
from nobuoy_final import final

WH, STIFF = 500.0, 1e4


def halves(boats: list[dict], cam: np.lib.npyio.NpzFile) -> tuple[float, float]:
    if len(boats) < 4:
        return np.nan, np.nan
    sa, sb = (solve(boats[h::2], [], cam["pos"], WH, STIFF, True) for h in (0, 1))
    ang, dsp = [], []
    for b in boats:
        one = np.ones(len(b["k"]))
        va, vb = (np.gradient(smooth_fit({"t": b["t"], "obs": place(b["raw"], b["k"], cam["pos"], s), "cam": cam["pos"][b["k"]]}, one > 0, one, one, 2.0), b["t"], axis=0) * 6 for s in (sa, sb))
        na, nb = np.hypot(*va.T), np.hypot(*vb.T)
        mv = (na > 0.5) & (nb > 0.5)
        ang.append(np.degrees(np.arccos(np.clip((va * vb).sum(1)[mv] / (na * nb)[mv], -1, 1)))); dsp.append(np.abs(na - nb))
    return float(np.median(np.concatenate(ang))), float(np.median(np.concatenate(dsp)))


def main() -> None:
    clip_dir, root, bdir = sys.argv[1:4]
    data, clips = build(clip_dir, root)
    kf = np.array(json.load(open("../harvest_run/kp128/boat_kalman_both.json"))["conf"][3:])
    med = torch.load(f"{KP_DIR}/kp.pt", weights_only=False)["med"]
    ae = AE(len(med)); ae.load_state_dict(torch.load(f"{KP_DIR}/ae.pt", map_location="cpu")); ae.eval()
    t = np.load(f"{bdir}/tracks.npz", allow_pickle=True)
    buoys: dict[str, list[dict]] = {}
    for c, i in BUOYS:
        j = [q for q in range(len(t["clip"])) if t["clip"][q] == c and t["id"][q] == i][0]
        buoys.setdefault(c, []).append({"w": t["world"][j].astype(float), "k": t["k"][j].astype(int)})

    def buoy_score(sols: dict) -> str:
        mv, rate = [], []
        for c, bs in buoys.items():
            for b in bs:
                p = place(b["w"], b["k"], data[c][2]["pos"], sols[c])
                mv.append(moved(p)); rate.append(np.median(np.hypot(*(p[25:] - p[:-25]).T)) * 6 / 5)
        return f"buoys move {np.mean(mv):.1f} m start to end, apparent speed {np.mean(rate):.2f} m/s"

    def tracks(c: str, sol: dict) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Final smoothed track per boat, its heading label (sideways, away) and which frames can carry a label."""
        boats, ns, cam = data[c]
        z, tr = np.load(f"{clip_dir}/{c}.npz"), np.load(f"{clip_dir}/{c}_map_tracks.npz")
        cam_pos = cam["pos"] + sol["shift"]
        ps, ys, hs = [], [], []
        for i, b in enumerate(boats):
            m = tr["boat"] == i + 1
            det, k = tr["det"][m], b["k"]
            conf = np.stack([1 - (z["agree"][det] > 0.5).mean(1), (~tr["good"][m]).astype(float), z["pres"][det]], 1)
            p = final(b["t"], place(b["raw"], k, cam["pos"], sol), cam["pos"][k], np.exp(-conf @ kf), b["hd"])
            v = np.gradient(p, b["t"], axis=0) * 6
            sp = np.hypot(*v.T)
            los = p - cam_pos[k]; los = los / np.hypot(*los.T)[:, None]
            ys.append(np.stack([v[:, 0] * los[:, 1] - v[:, 1] * los[:, 0], (v * los).sum(1)], 1) / np.maximum(sp, 1e-6)[:, None])
            hs.append(tr["good"][m] & (sp > 0.5)); ps.append(p)
        return ps, ys, hs

    # round 1: linear read-out
    sol1 = {c: solve(data[c][0], [], data[c][2]["pos"], WH, STIFF, True) for c in clips}
    con1 = {c: halves(data[c][0], data[c][2]) for c in clips}
    kept = [c for c in clips if c not in SHOT_CHANGE and con1[c][0] < 15 and con1[c][1] < 0.5]
    print(f"RESULT round 1 (linear read-out): {len(kept)} of {len(clips)} clips self-consistent; {buoy_score(sol1)}", flush=True)
    code = {c: codes(np.load(f"{clip_dir}/{c}.npz"), np.load(f"{clip_dir}/{c}_map_tracks.npz")["det"], ae) for c in clips}
    stack = np.concatenate(list(code.values())); mu, sd = stack.mean(0), stack.std(0)
    xs = {c: ((code[c] - mu) / sd).astype(np.float32) for c in clips}
    lab = {}
    for c in kept:
        _, ys, hs = tracks(c, sol1[c])
        lab[c] = (np.concatenate(ys).astype(np.float32), np.concatenate(hs))

    # round 2: small network on the frozen code, trained on the other kept clips
    full_net = None
    err_net, err_lin = [], []
    for c in clips:
        src = [q for q in kept if q != c]
        if c in kept or full_net is None:
            net = fit_head(np.concatenate([xs[q][lab[q][1]] for q in src]), np.concatenate([lab[q][0][lab[q][1]] for q in src]), 32)
            if c not in kept:
                full_net = net
        else:
            net = full_net
        with torch.no_grad():
            out = net(torch.tensor(xs[c]).cuda()).cpu().numpy()
        boats, ns, cam = data[c]
        tr = np.load(f"{clip_dir}/{c}_map_tracks.npz")
        if c in kept:
            old = np.concatenate([np.stack([b["hd"][:, 0] * l[:, 1] - b["hd"][:, 1] * l[:, 0], (b["hd"] * l).sum(1)], 1) for b, l in ((b, (lambda v: v / np.hypot(*v.T)[:, None])(tr["world"][tr["boat"] == i + 1] - cam["pos"][b["k"]])) for i, b in enumerate(boats))])
            err_net.append(angle_err(out[lab[c][1]], lab[c][0][lab[c][1]])); err_lin.append(angle_err(old[lab[c][1]], lab[c][0][lab[c][1]]))
        for i, b in enumerate(boats):
            m = tr["boat"] == i + 1
            los = tr["world"][m] - cam["pos"][b["k"]]; los = los / np.hypot(*los.T)[:, None]
            hw = out[m][:, 1:2] * los + out[m][:, 0:1] * np.stack([los[:, 1], -los[:, 0]], 1)
            b["hd_linear"], b["conf_linear"] = b["hd"], b["conf"]
            b["hd"], b["conf"] = hw / np.maximum(np.hypot(*hw.T), 1e-6)[:, None], np.clip(np.hypot(*hw.T), 0, 1)
    print(f"RESULT heading guess against the round-1 labels on kept clips (clip held out of the network's training): small network median {np.median(np.concatenate(err_net)):.0f} deg, linear read-out {np.median(np.concatenate(err_lin)):.0f} deg", flush=True)
    sol2 = {c: solve(data[c][0], [], data[c][2]["pos"], WH, STIFF, True) for c in clips}
    con2 = {c: halves(data[c][0], data[c][2]) for c in clips}
    kept2 = [c for c in clips if c not in SHOT_CHANGE and con2[c][0] < 15 and con2[c][1] < 0.5]
    print(f"RESULT round 2 (small network):   {len(kept2)} of {len(clips)} clips self-consistent; {buoy_score(sol2)}")
    a1, a2 = np.array([con1[c][0] for c in clips]), np.array([con2[c][0] for c in clips])
    s1, s2 = np.array([con1[c][1] for c in clips]), np.array([con2[c][1] for c in clips])
    ok = np.isfinite(a1) & np.isfinite(a2)
    print(f"RESULT split-half disagreement over {ok.sum()} clips: direction median {np.median(a1[ok]):.1f} -> {np.median(a2[ok]):.1f} deg; speed median {np.median(s1[ok]):.2f} -> {np.median(s2[ok]):.2f} m/s; better in {int((a2[ok] < a1[ok]).sum())} clips, worse in {int((a2[ok] > a1[ok]).sum())}")
    for c in clips:
        v_, s0 = c.split("_")
        sec = int(s0) / 29.97
        print(f"RESULT   {v_} {int(sec // 60):>2}:{int(sec % 60):02d}  halves disagree: linear {con1[c][0]:5.1f} deg {con1[c][1]:4.2f} m/s -> network {con2[c][0]:5.1f} deg {con2[c][1]:4.2f} m/s  {'kept' if c in kept2 else ''}{'  (was kept)' if c in kept and c not in kept2 else ''}")
        ps, _, _ = tracks(c, sol2[c])
        tr = np.load(f"{clip_dir}/{c}_map_tracks.npz")
        np.savez(f"{clip_dir}/{c}_map_nobuoy_net.npz", boat=tr["boat"], sample=tr["sample"], world=np.concatenate(ps), shift=sol2[c]["shift"], pan=sol2[c]["pan"], self_consistent=c in kept2)
    for c in buoys:
        an = np.load(f"{clip_dir}/{c}_map_anchored.npz")
        boats, ns, cam = data[c]
        for name, sol in (("linear", sol1[c]), ("network", sol2[c])):
            eb = np.full((len(boats), ns, 2), np.nan)
            for i, b in enumerate(boats):
                eb[i, b["k"]] = (place(b["raw"], b["k"], cam["pos"], sol) - (b["raw"] + an["shift"][b["k"]])) * 6
            e = np.nanmean(eb, 0); e = e[np.isfinite(e[:, 0])]; e = e - e[0]
            print(f"RESULT   {c} {name}: net camera error at the boats vs buoy-pinned reaches {np.hypot(*e.T).max():.1f} m, ends {np.hypot(*e[-1]):.1f} m")


if __name__ == "__main__":
    main()
