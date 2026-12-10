"""Heading-sweep figure for the v5 register model: for a few held-out boats, the photo with its real keypoints, the
rebuild at its true heading, then the heading register swept through 8 directions (rebuilt sail mesh + rebuilt token
map coloured by a shared PCA of the boat-specific part).
python heading_sweep_fig.py CKPT OUT.png [v5|v8]   (default v5)"""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.collections import LineCollection

from reg_proto import DEV, G, Data
from reg_proto4 import Proto4
from reg_proto5 import forward as forward5

SD = "../harvest_run/regset"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 14, "figure.facecolor": "white"})


def sideways_sign(d: Data) -> float:
    """+1 if a positive 'sideways' heading means the boat moves RIGHT in the image (from box motion along tracks)."""
    L = np.load(f"{SD}/crops224_labels.npz"); box, ok = L["box"], d.head_ok
    cx = 0.5 * (box[:, 0] + box[:, 2]); s = []
    order = np.lexsort((d.sample, d.track))
    for a, b in zip(order[:-1], order[1:]):
        if d.track[a] == d.track[b] and ok[a] and d.sample[b] - d.sample[a] <= 8:
            s.append(np.sign(d.head[a, 0]) * np.sign(cx[b] - cx[a]))
    return float(np.sign(np.mean(s))), float(np.mean(np.array(s) > 0))


def pick(d: Data, n: int = 3) -> list[int]:
    rng = np.random.default_rng(3); r = np.load(f"{SD}/crops224_reg.npz")
    cand = d.test[d.head_ok[d.test] & (d.vis[d.test].sum(1) == 49) & (r["pos"][d.test, 2] > np.log(1.4))]
    out, clips, heads = [], set(), []
    for i in rng.permutation(cand):
        h = np.degrees(np.arctan2(d.head[i, 0], d.head[i, 1]))
        if d.clip[i] in clips or any(abs((h - g + 180) % 360 - 180) < 35 for g in heads):
            continue
        out.append(int(i)); clips.add(d.clip[i]); heads.append(h)
        if len(out) == n:
            break
    return out


def main() -> None:
    ck, out = sys.argv[1:3]; ver = sys.argv[3] if len(sys.argv) > 3 else "v5"
    st = torch.load(ck, map_location=DEV, weights_only=False); x = np.load(f"{SD}/crops224.npy", mmap_mode="r")
    if ver == "v8":
        import reg_proto8 as v8
        d = v8.Data6(SD); net = v8.Proto8().to(DEV); forward = v8.forward
        fixed = "the boat's appearance code, position and pixel size stay fixed"
    else:
        d = Data(SD); net = Proto4().to(DEV); forward = forward5
        fixed = "the boat latent, position and camera stay fixed"
    net.load_state_dict(st["state"]); net.eval()
    edges = np.asarray(torch.load("../harvest_run/kp128/kp.pt", weights_only=False)["edges"])
    sgn, agree = sideways_sign(d); print(f"RESULT positive sideways = moving {'right' if sgn > 0 else 'left'} in the image ({agree:.0%} of track steps agree)")
    idx = pick(d); bt = d.batch(np.array(idx))
    angles = np.arange(0, 360, 45)
    word = {0: "away from\ncamera", 180: "toward\ncamera", 90: "moving\n" + ("right" if sgn > 0 else "left"), 270: "moving\n" + ("left" if sgn > 0 else "right")}
    with torch.no_grad():
        own = forward(net, bt, False, head_override=bt["head"])      # rebuilt at the TRUE heading
        pred = F.normalize(forward(net, bt, False)["pose"][:, :2], dim=1).cpu().numpy()
        sweep = []
        for a in angles:
            t = np.radians(a); h = torch.tensor([[np.sin(t), np.cos(t)]], device=DEV, dtype=torch.float32).expand(len(idx), 2)
            sweep.append(forward(net, bt, False, head_override=h))
    base = net.tok_base.cpu().numpy()
    toks = [own["tok"].cpu().numpy()] + [s["tok"].cpu().numpy() for s in sweep] + [bt["tok"].float().cpu().numpy()]
    allr = np.concatenate([(t - base).reshape(-1, t.shape[-1]) for t in toks])
    mu = allr.mean(0); _, _, vt = np.linalg.svd(allr[::7] - mu, full_matrices=False); pc = vt[:3]
    proj = [((t - base) - mu) @ pc.T for t in toks]; lo, hi = np.percentile(np.concatenate([p.reshape(-1, 3) for p in proj]), [2, 98], axis=0)
    col = lambda p: np.clip((p - lo) / (hi - lo), 0, 1).reshape(G, G, 3)

    nb, nc = len(idx), 2 + len(angles)
    fig, axs = plt.subplots(2 * nb, nc, figsize=(2.05 * nc, 2.2 * 2 * nb + 1.6))
    def mesh(ax, kp, color, lw=1.4):
        p = kp * 224
        ax.add_collection(LineCollection([p[[a, b]] for a, b in edges], colors=color, linewidths=lw, alpha=0.9))
        ax.scatter(p[:, 0], p[:, 1], s=9, c=color, zorder=3)
        ax.set_xlim(0, 224); ax.set_ylim(224, 0); ax.set_aspect("equal")
    for r, i in enumerate(idx):
        true_deg = np.degrees(np.arctan2(d.head[i, 0], d.head[i, 1])) % 360
        a0, a1 = axs[2 * r], axs[2 * r + 1]
        a0[0].imshow(np.asarray(x[i])[..., ::-1]); mesh(a0[0], bt["kp"][r].cpu().numpy(), ORANGE, 1.0)
        a1[0].imshow(col(proj[-1][r]), interpolation="nearest")
        a0[1].set_facecolor("#f7f7f7"); mesh(a0[1], own["kp"][r, :, :2].cpu().numpy(), BLUE)
        a1[1].imshow(col(proj[0][r]), interpolation="nearest")
        for c, a in enumerate(angles):
            a0[c + 2].set_facecolor("#f7f7f7"); mesh(a0[c + 2], sweep[c]["kp"][r, :, :2].cpu().numpy(), BLUE)
            a1[c + 2].imshow(col(proj[c + 1][r]), interpolation="nearest")
            if abs((a - true_deg + 180) % 360 - 180) <= 22.5:
                for ax_ in (a0[c + 2], a1[c + 2]):
                    for s_ in ax_.spines.values():
                        s_.set_color(ORANGE); s_.set_linewidth(3)
        pred_deg = np.degrees(np.arctan2(pred[r, 0], pred[r, 1])) % 360
        a0[0].set_ylabel(f"boat {r + 1}: true {true_deg:.0f}°,\npredicted {pred_deg:.0f}°", fontsize=12.5, color=INK); a1[0].set_ylabel("token map", fontsize=12.5, color=INK)
    for ax_ in axs.ravel():
        ax_.set_xticks([]); ax_.set_yticks([])
    axs[0, 0].set_title("photo + real points\n(below: real tokens)", fontsize=12, color=INK); axs[0, 1].set_title("rebuilt at its\ntrue heading", fontsize=13, color=INK)
    for c, a in enumerate(angles):
        axs[0, c + 2].set_title(f"{a}°" + (f"\n{word[a]}" if a in word else "\n"), fontsize=13, color=INK)
    top = 1 - 1.2 / fig.get_figheight()
    fig.text(0.02, 1 - 0.3 / fig.get_figheight(), f"Turning the heading register turns the rebuilt boat ({ver} model)", fontsize=20, color=INK, ha="left", va="top")
    fig.text(0.02, 1 - 0.68 / fig.get_figheight(), "Held-out boats. Only the heading register changes across each row; " + fixed + ".\n"
             "Orange box = closest to the boat's real heading. Token colours: the three main directions of the rebuilt boat-specific tokens.",
             fontsize=11.5, color=INK2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, top)); fig.savefig(out, dpi=130); print(f"RESULT wrote {out}")


if __name__ == "__main__":
    main()
