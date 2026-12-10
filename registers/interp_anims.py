"""Interpretability visuals from the v8 register model, for the README front page.
python interp_anims.py CKPT OUT_DIR

1. register_turn.gif  - held-out boats; the heading register sweeps 360 deg, the model redraws sail + token map.
2. code_blend.gif     - heading fixed; the appearance code slides from boat A to boat B and back.
3. code_space.png     - 2-D map (t-SNE) of held-out appearance codes, coloured by boat and by heading.
"""
from __future__ import annotations

import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.collections import LineCollection
from PIL import Image

import reg_proto8 as v8
from heading_sweep_fig import sideways_sign
from reg_proto import DEV, G

SD = "../harvest_run/regset"
INK, INK2, BLUE, ORANGE, BG = "#191919", "#666666", "#257de0", "#f47230", "#f7f7f7"
plt.rcParams.update({"font.size": 12, "figure.facecolor": "white"})


def pick_boats(d, n: int, seed: int) -> list[int]:
    """n clear, fully visible, reasonably large held-out boats from different clips."""
    r = np.load(f"{SD}/crops224_reg.npz"); rng = np.random.default_rng(seed)
    cand = d.test[d.head_ok[d.test] & (d.vis[d.test].sum(1) == 49) & (r["pos"][d.test, 2] > np.log(1.6))]
    out, clips = [], set()
    for i in rng.permutation(cand):
        if d.clip[i] not in clips:
            out.append(int(i)); clips.add(d.clip[i])
        if len(out) == n:
            break
    return out


def encode(net, bt: dict) -> dict:
    b = len(bt["tok"]); dev = bt["tok"].device
    pval = torch.cat([bt["head"], bt["lspeed"][:, None]], 1); on = torch.ones(b, dtype=torch.bool, device=dev)
    return v8._encode(net, bt, pval, torch.zeros(b, device=dev), on, on)


def decode(net, e: dict, head: torch.Tensor, code: torch.Tensor | None = None, ps=None, sc=None) -> tuple[np.ndarray, np.ndarray]:
    z = e["code"] if code is None else code
    tok, kp = net.decode(z, head, e["pose"][:, 3].float(), e["ps"] if ps is None else ps, e["sc"] if sc is None else sc)
    return tok.float().cpu().numpy(), kp.float().cpu().numpy()


def hvec(deg: float, n: int) -> torch.Tensor:
    t = np.radians(deg); return torch.tensor([[np.sin(t), np.cos(t)]], device=DEV, dtype=torch.float32).expand(n, 2)


class Colour:
    """Shared 3-D PCA colouring of boat-specific token change (token minus the average map)."""
    def __init__(self, toks: list[np.ndarray], base: np.ndarray):
        self.base = base; r = np.concatenate([(t - base).reshape(-1, t.shape[-1]) for t in toks])
        self.mu = r.mean(0); _, _, vt = np.linalg.svd(r[::5] - self.mu, full_matrices=False); self.pc = vt[:3]
        p = (r - self.mu) @ self.pc.T; self.lo, self.hi = np.percentile(p, [2, 98], axis=0)

    def __call__(self, tok: np.ndarray) -> np.ndarray:
        p = ((tok - self.base) - self.mu) @ self.pc.T
        return np.clip((p - self.lo) / (self.hi - self.lo), 0, 1).reshape(G, G, 3)


def mesh(ax, kp: np.ndarray, edges: np.ndarray, color: str, lw: float = 1.6) -> None:
    p = kp[:, :2] * 224
    ax.add_collection(LineCollection([p[[a, b]] for a, b in edges], colors=color, linewidths=lw, alpha=0.9))
    ax.scatter(p[:, 0], p[:, 1], s=8, c=color, zorder=3); ax.set_xlim(0, 224); ax.set_ylim(224, 0); ax.set_aspect("equal")


def clean(ax) -> None:
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#dddddd")


def compass(ax, deg: float, right_word: str, left_word: str) -> None:
    ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="#cccccc", lw=1.5))
    t = np.radians(deg); ax.annotate("", (np.sin(t) * 0.95, np.cos(t) * 0.95), (0, 0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=3, mutation_scale=18))
    for txt, (x, y) in (("away", (0, 1.3)), ("toward", (0, -1.35)), (right_word, (1.35, 0)), (left_word, (-1.35, 0))):
        ax.text(x, y, txt, ha="center", va="center", fontsize=9, color=INK2)


def to_frame(fig) -> Image.Image:
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=90); plt.close(fig); buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_gif(frames: list[Image.Image], path: str, ms: int) -> None:
    q = [f.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=ms, loop=0, optimize=True)
    print(f"RESULT wrote {path}", flush=True)


def main() -> None:
    ck, out = sys.argv[1:3]
    d = v8.Data6(SD); net = v8.Proto8().to(DEV); net.load_state_dict(torch.load(ck, map_location=DEV, weights_only=False)["state"]); net.eval()
    x = np.load(f"{SD}/crops224.npy", mmap_mode="r"); edges = np.asarray(torch.load("../harvest_run/kp128/kp.pt", weights_only=False)["edges"])
    sgn, _ = sideways_sign(d); rw, lw = ("right", "left") if sgn > 0 else ("left", "right")
    base = net.tok_base.cpu().numpy()

    only = os.environ.get("ONLY", "")
    # 1. heading register turn
    if only not in ("", "turn"):
        pass
    else:
        turn(net, d, x, edges, base, rw, lw, out)
    if only in ("", "blend"):
        blend(net, d, x, edges, base, out)
    if only == "":
        space(net, d, rw, lw, out)


def turn(net, d, x, edges, base, rw, lw, out) -> None:
    idx = pick_boats(d, 3, 3); bt = d.batch(np.array(idx)); angles = np.arange(0, 360, 5)
    with torch.no_grad():
        e = encode(net, bt); sweep = [decode(net, e, hvec(a, len(idx))) for a in angles]
    col = Colour([s[0] for s in sweep] + [bt["tok"].float().cpu().numpy()], base)
    frames = []
    for a, (tok, kp) in zip(angles, sweep):
        fig, axs = plt.subplots(len(idx), 3, figsize=(7.2, 2.35 * len(idx) + 1.7), gridspec_kw=dict(width_ratios=[1, 1, 1]))
        for r, i in enumerate(idx):
            axs[r, 0].imshow(np.asarray(x[i])[..., ::-1]); axs[r, 1].set_facecolor(BG); mesh(axs[r, 1], kp[r], edges, BLUE)
            axs[r, 2].imshow(col(tok[r]), interpolation="bilinear")
            for ax in axs[r]:
                clean(ax)
        axs[0, 0].set_title("the real boat", color=INK); axs[0, 1].set_title("sail the model draws", color=INK); axs[0, 2].set_title("its internal token map", color=INK)
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=1 - 1.6 / fig.get_figheight(), wspace=0.06, hspace=0.08)
        fig.text(0.03, 1 - 0.25 / fig.get_figheight(), "Turning one dial inside the model", fontsize=16, color=INK, va="top")
        fig.text(0.03, 1 - 0.62 / fig.get_figheight(), f"Only the heading register changes: {a:3d}°", fontsize=11, color=INK2, va="top")
        cax = fig.add_axes([0.76, 1 - 1.3 / fig.get_figheight(), 0.2, 1.25 / fig.get_figheight()]); compass(cax, a, rw, lw)
        frames.append(to_frame(fig))
    save_gif(frames, f"{out}/register_turn.gif", 90)


def blend(net, d, x, edges, base, out) -> None:
    pair = [int(v) for v in os.environ["PAIR"].split(",")] if "PAIR" in os.environ else pick_boats(d, 2, 11)
    names = os.environ.get("NAMES", "boat A|boat B").split("|"); bp = d.batch(np.array(pair))
    alphas = np.r_[np.linspace(0, 1, 30), np.ones(6), np.linspace(1, 0, 30), np.zeros(6)]; heads = (90, 200)
    with torch.no_grad():
        ep = encode(net, bp); outs = []
        for al in alphas:
            z = ((1 - al) * ep["code"][0] + al * ep["code"][1])[None].expand(len(heads), *ep["code"].shape[1:])
            ps = ((1 - al) * ep["ps"][0] + al * ep["ps"][1])[None].expand(len(heads), *ep["ps"].shape[1:])
            sc = ((1 - al) * ep["sc"][0] + al * ep["sc"][1])[None].expand(len(heads), *ep["sc"].shape[1:])
            e2 = dict(ep, pose=ep["pose"][:1].expand(len(heads), -1))
            hh = torch.cat([hvec(h, 1) for h in heads])
            outs.append(decode(net, e2, hh, z, ps, sc))
    col2 = Colour([o[0] for o in outs] + [bp["tok"].float().cpu().numpy()], base)
    frames = []
    for al, (tok, kp) in zip(alphas, outs):
        fig = plt.figure(figsize=(9.0, 5.6)); gs = fig.add_gridspec(2, 6, width_ratios=[1.15, 0.12, 1, 1, 0.12, 1.15], left=0.02, right=0.98, bottom=0.1, top=0.8, wspace=0.05, hspace=0.12)
        for side, (i, c) in enumerate(((pair[0], 0), (pair[1], 5))):
            ax = fig.add_subplot(gs[:, c]); ax.imshow(np.asarray(x[i])[..., ::-1]); clean(ax)
            w = 1 - al if side == 0 else al
            for s in ax.spines.values():
                s.set_color(ORANGE); s.set_linewidth(1 + 4 * w)
            ax.set_title(names[side], color=INK, fontsize=11)
        for r, h in enumerate(heads):
            a1 = fig.add_subplot(gs[r, 2]); a1.set_facecolor(BG); mesh(a1, kp[r], edges, BLUE); clean(a1)
            a2 = fig.add_subplot(gs[r, 3]); a2.imshow(col2(tok[r]), interpolation="bilinear"); clean(a2)
            a1.set_ylabel(f"heading {h}°", color=INK2, fontsize=10)
        bar = fig.add_axes([0.3, 0.04, 0.4, 0.03]); bar.barh([0], [al], color=ORANGE, height=1); bar.set_xlim(0, 1); bar.set_yticks([]); bar.set_xticks([0, 1]); bar.set_xticklabels(["A", "B"])
        fig.text(0.02, 0.97, os.environ.get("TITLE", "Swapping a boat's look, keeping its direction"), fontsize=16, color=INK, va="top")
        fig.text(0.02, 0.905, os.environ.get("SUB", "The appearance code slides from boat A to boat B. The heading register is held fixed in each row.").replace("\\n", "\n"), fontsize=10.5, color=INK2, va="top")
        frames.append(to_frame(fig))
    save_gif(frames, f"{out}/code_blend.gif", 80)


def space(net, d, rw, lw, out) -> None:
    te = d.test[d.head_ok[d.test]]; codes, heads_deg = [], []
    with torch.no_grad():
        for a in range(0, len(te), 256):
            bb = d.batch(te[a:a + 256]); codes.append(encode(net, bb)["code"].float().flatten(1).cpu().numpy())
    codes = np.concatenate(codes); hd = np.degrees(np.arctan2(d.head[te, 0], d.head[te, 1])) % 360
    key = np.array([f"{c}/{t}" for c, t in zip(d.clip[te], d.track[te])]); u, cnt = np.unique(key, return_counts=True)
    keep_keys = u[np.argsort(-cnt)[:24]]; m = np.isin(key, keep_keys)
    rng = np.random.default_rng(0); sel = np.nonzero(m)[0]; sel = sel[rng.permutation(len(sel))[:3000]]
    from sklearn.manifold import TSNE
    y = TSNE(2, perplexity=35, init="pca", random_state=0).fit_transform(codes[sel])
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.6))
    lab = np.searchsorted(keep_keys, key[sel]); cmap = plt.get_cmap("tab20b")
    axs[0].scatter(y[:, 0], y[:, 1], c=[cmap(v % 20) for v in lab], s=7, alpha=0.85, linewidths=0)
    sc = axs[1].scatter(y[:, 0], y[:, 1], c=hd[sel], cmap="twilight", vmin=0, vmax=360, s=7, alpha=0.85, linewidths=0)
    axs[0].set_title("coloured by which boat it is", color=INK); axs[1].set_title("coloured by heading", color=INK)
    for ax in axs:
        clean(ax)
    cb = fig.colorbar(sc, ax=axs[1], fraction=0.04, pad=0.02); cb.set_ticks([0, 90, 180, 270]); cb.set_ticklabels(["away", rw, "toward", lw]); cb.outline.set_visible(False)
    fig.suptitle("The appearance code knows which boat, not which way", x=0.02, ha="left", fontsize=17, color=INK, y=0.99)
    fig.text(0.02, 0.905, f"{len(sel):,} held-out crops of {len(keep_keys)} boats, each code (64 numbers) laid out in 2-D with t-SNE. "
             "Codes cluster tightly by boat (left) and carry no heading (right): that lives in its own register.", fontsize=10.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.savefig(f"{out}/code_space.png", dpi=130); print(f"RESULT wrote {out}/code_space.png", flush=True)


if __name__ == "__main__":
    main()
