"""Demo figures for the lay-audience deck. CPU only (the GPU is left to the clip batch). Reads data, writes only deck_* figures.
python deck_figs.py {match|embed_final|tack|ruler|space} OUT_DIR
Tokens are cached under the scratch folder so reruns are quick."""
from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["XFORMERS_DISABLED"] = "1"

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.collections import LineCollection
from scipy import ndimage

sys.path.insert(0, os.getcwd())
import dino_compat  # noqa: E402

torch.set_num_threads(4)
CLIPS = "../harvest_run/clips"
SNAP = "../harvest_run/ibot_snaps"
CACHE = "/tmp/claude-1000/s/057424876995/scratchpad/deck_cache"
os.makedirs(CACHE, exist_ok=True)
SU = 512
MODELS = {"stock": "stock3", "final": f"{SNAP}/ibot_v3long_s08000.pt", "solo8k": f"{SNAP}/ibot_v3solo_s08000.pt", "long1k": f"{SNAP}/ibot_v3long_s01000.pt", "long2k": f"{SNAP}/ibot_v3long_s02000.pt"}
INK, INK2, BLUE, ORANGE, GREY = "#191919", "#555555", "#257de0", "#f47230", "#b5b5b5"
CAT = ["#257de0", "#f47230", "#2a9d5c", "#8b5cd6", "#d6409f", "#b8860b"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "figure.facecolor": "white"})
_models: dict = {}


def model(name: str) -> torch.nn.Module:
    if name not in _models:
        _models[name] = (dino_compat.build("v3") if MODELS[name] == "stock3" else dino_compat.load(MODELS[name], "cpu")).eval()
    return _models[name]


@torch.no_grad()
def tokens(name: str, crops: np.ndarray, n: int = 2, key: str | None = None) -> np.ndarray:
    """(B, 32n, 32n, 384) unit-length tokens from n x n half-patch-shifted passes over 512-pixel crops."""
    path = f"{CACHE}/{key}_{name}_{n}.npy" if key else None
    if path and os.path.exists(path):
        return np.load(path)
    st, g = 16 // n, 32
    out = np.zeros((len(crops), g * n, g * n, 384), np.float32)
    for i, c in enumerate(crops):
        pad = cv2.copyMakeBorder(c, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
        x = (torch.from_numpy(np.ascontiguousarray(pad[..., ::-1])).permute(2, 0, 1)[None].float() / 255.0 - MEAN) / STD
        off = 8 - (16 - st) // 2  # shifts centred on the crop
        sh = torch.cat([x[:, :, off + st * r:off + st * r + SU, off + st * q:off + st * q + SU] for r in range(n) for q in range(n)])
        f = F.normalize(model(name).forward_features(sh)["x_norm_patchtokens"].float(), dim=-1).reshape(n * n, g, g, 384).numpy()
        for j in range(n * n):
            out[i, j // n::n, j % n::n] = f[j]
    out /= np.linalg.norm(out, axis=-1, keepdims=True)
    if path:
        np.save(path, out)
    return out


def boat_crop(cap: cv2.VideoCapture, frame: int, box: np.ndarray, kp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """512-pixel square crop around the box (1.25 x its longer side) and the keypoints in crop coordinates (0-1)."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
    _, img = cap.read()
    cx, cy, side = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3]), 1.25 * max(box[2] - box[0], box[3] - box[1])
    m = np.array([[SU / side, 0, SU / 2 - cx * SU / side], [0, SU / side, SU / 2 - cy * SU / side]])
    return cv2.warpAffine(img, m, (SU, SU), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), (kp - [cx, cy]) / side + 0.5


def clip(name: str) -> tuple:
    z = np.load(f"{CLIPS}/{name}.npz", allow_pickle=True)
    tr = np.load(f"{CLIPS}/{name}_map_tracks.npz")
    video = os.path.normpath(os.path.join(CLIPS, "..", str(z["video"])))
    return z, tr, video


def pick(name: str, per_boat: int, min_h: float = 75, skip_boats: tuple = ()) -> list[tuple]:
    """Clean detections (all keypoints agreeing, decent size), spread over the clip: (clip, det index)."""
    z, tr, _ = clip(name)
    out = []
    for b in np.unique(tr["boat"]):
        if b in skip_boats:
            continue
        det = tr["det"][tr["boat"] == b]
        ok = det[((z["agree"][det] > 0.5).mean(1) > 0.97) & (z["box"][det, 3] - z["box"][det, 1] > min_h) & (z["pres"][det] < 0.3)]
        if len(ok) >= per_boat:
            out += [(name, int(d)) for d in ok[np.linspace(0, len(ok) - 1, per_boat + 2).round().astype(int)[1:-1]]]
    return out


def crops_of(items: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    cs, ks = [], []
    caps: dict = {}
    for name, d in items:
        z, _, video = clip(name)
        caps.setdefault(video, cv2.VideoCapture(video))
        c, k = boat_crop(caps[video], z["frame"][d], z["box"][d], z["kp"][d])
        cs.append(c); ks.append(k)
    return np.stack(cs), np.stack(ks)


def layout() -> tuple[np.ndarray, np.ndarray]:
    k = torch.load("../harvest_run/kp128/kp.pt", weights_only=False)
    return np.asarray(k["med"]), np.asarray(k["edges"])


def rgb(c: np.ndarray) -> np.ndarray:
    return c[..., ::-1]


def clean(ax: plt.Axes) -> None:
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#d0d0d0")


def named_points(med: np.ndarray) -> tuple[list[int], list[str]]:
    y = (med[:, 1] - med[:, 1].min()) / np.ptp(med[:, 1])
    low, mid = np.where(y > 0.85)[0], np.where((y > 0.42) & (y < 0.62))[0]
    idx = [int(np.argmin(y)), int(low[np.argmin(med[low, 0])]), int(low[np.argmax(med[low, 0])]), int(mid[np.argmin(med[mid, 0])]), int(mid[np.argmax(med[mid, 0])]),
           int(np.argmin(np.hypot(med[:, 0] - med[:, 0].mean(), y - 0.6)))]
    return idx, ["top of the sail (mast tip)", "lower corner, one side", "lower corner, other side", "edge of the sail, halfway up", "other edge, halfway up", "middle of the sail"]


def match_set() -> tuple[list[tuple], np.ndarray, np.ndarray]:
    ref = pick("wtr2024d1_24630", 1, min_h=110)[:1]
    others = pick("wtr2024d1_24630", 2, skip_boats=()) + pick("wtr2024d1_32150", 2) + pick("otr2026_85000", 2) + pick("wtr2024d1b_94000", 2) + pick("otr2026_28000", 2)
    z, tr, _ = clip(ref[0][0])
    ref_boat = tr["boat"][tr["det"] == ref[0][1]][0]
    others = [o for o in others if not (o[0] == ref[0][0] and tr["boat"][tr["det"] == o[1]][0] == ref_boat)]
    items = ref + others
    c, k = crops_of(items)
    return items, c, k


def fig_match(out: str) -> None:
    med, _ = layout()
    idx, names = named_points(med)
    items, crops, kps = match_set()
    g = 64
    res = {}
    for name in ("stock", "final"):
        t = tokens(name, crops, 2, "match")
        pos = np.zeros((len(crops), len(idx), 2)); hit = np.zeros((len(crops), len(idx)), bool)
        for j, ki in enumerate(idx):
            q = t[0][int(np.clip(kps[0, ki, 1] * g, 0, g - 1)), int(np.clip(kps[0, ki, 0] * g, 0, g - 1))]
            for i in range(1, len(crops)):
                s = t[i] @ q
                r, c_ = np.unravel_index(np.argmax(s), s.shape)
                pos[i, j] = [(c_ + 0.5) / g, (r + 0.5) / g]
                hit[i, j] = np.hypot(*(pos[i, j] - kps[i, ki])) < 0.12 * np.ptp(kps[i, :, 1])
        res[name] = (pos, hit)
        print(f"RESULT match {name}: lands within 12% of a sail height of the right spot on {hit[1:].mean():.0%} of {hit[1:].size} tries ({len(crops) - 1} other boats/frames); per point " + ", ".join(f"{n.split(',')[0].split(' (')[0]} {h:.0%}" for n, h in zip(names, hit[1:].mean(0))))
    # six target boats from different clips for the picture
    clips_seen, show = set(), []
    for i in range(1, len(items)):
        if len(show) < 6 and (items[i][0] not in clips_seen or len(items) - i <= 6 - len(show)):
            show.append(i); clips_seen.add(items[i][0])
    show = (show + [i for i in range(1, len(items)) if i not in show])[:6]
    fig, axs = plt.subplots(2, 7, figsize=(26, 10.6))
    for r, (name, lab) in enumerate((("stock", "Off-the-shelf model"), ("final", "Our model"))):
        pos, hit = res[name]
        for cidx, i in enumerate([0] + show):
            ax = axs[r, cidx]
            ax.imshow(rgb(crops[i])); clean(ax)
            for j, ki in enumerate(idx):
                if i == 0:
                    ax.scatter(*(kps[0, ki] * SU), s=260, c=CAT[j], edgecolors="white", linewidths=2.5, zorder=3)
                else:
                    ax.scatter(*(kps[i, ki] * SU), s=330, facecolors="none", edgecolors=CAT[j], linewidths=2.5, zorder=3)
                    ax.scatter(*(pos[i, j] * SU), s=150, c=CAT[j], edgecolors="white", linewidths=2, zorder=4)
                    ax.plot([kps[i, ki, 0] * SU, pos[i, j, 0] * SU], [kps[i, ki, 1] * SU, pos[i, j, 1] * SU], color=CAT[j], lw=1.5, zorder=2)
            ax.set_xlim(0, SU); ax.set_ylim(SU, 0)
            if cidx == 0:
                ax.text(0.03, 0.03, "We point at 6 spots\non this boat", transform=ax.transAxes, fontsize=15, color=INK, va="bottom", bbox=dict(fc="white", ec="none", alpha=0.85, pad=4))
                ax.set_ylabel(f"{lab}\n{hit[1:].mean():.0%} right", fontsize=19, color=INK, labelpad=12)
            else:
                ax.text(0.03, 0.03, f"{int(hit[i].sum())} of 6 right", transform=ax.transAxes, fontsize=16, color=INK, va="bottom", bbox=dict(fc="white", ec="none", alpha=0.85, pad=4))
    fig.suptitle("Can the computer find the same spot on a different boat?", x=0.01, y=0.995, ha="left", fontsize=26, color=INK, weight="bold")
    fig.text(0.01, 0.935, "Solid dot = where the model says the matching spot is.   Ring = where that spot really is.   A dot inside its ring is a hit.", fontsize=17, color=INK2, va="top")
    handles = [plt.Line2D([], [], marker="o", ls="", ms=13, color=CAT[j], label=names[j]) for j in range(6)]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=15, handletextpad=0.2, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.045, 1, 0.92), w_pad=0.4, h_pad=0.6)
    fig.savefig(f"{out}/deck_point_match.png", dpi=80)


def boat_mask(p: np.ndarray, c: np.ndarray, g: int = 32) -> np.ndarray:
    """Stock model: patches that resemble the image's summary token more than an automatic threshold; largest piece."""
    v = p.reshape(-1, p.shape[-1]) @ (c / np.linalg.norm(c))
    t = np.sort(v); w = np.arange(1, len(t)) / len(t)
    m0 = np.cumsum(t)[:-1] / np.arange(1, len(t)); m1 = (t.sum() - np.cumsum(t)[:-1]) / (len(t) - np.arange(1, len(t)))
    m = (v > t[np.argmax(w * (1 - w) * (m0 - m1) ** 2)]).reshape(g, g)
    lab, nl = ndimage.label(m, np.ones((3, 3)))
    return lab == (1 + np.argmax(ndimage.sum(m, lab, range(1, nl + 1)))) if nl else m


@torch.no_grad()
def fig_embed_final(out: str) -> None:
    d = np.load("../harvest_run/noise_bias/pairs.npz")
    order = np.argsort(-d["Okj"].sum(1))
    crops = np.stack([cv2.resize(c, (SU, SU), interpolation=cv2.INTER_CUBIC) for c in d["A"][order[np.linspace(10, 250, 48).astype(int)]]])
    x = (torch.from_numpy(np.ascontiguousarray(crops[..., ::-1])).permute(0, 3, 1, 2).float() / 255.0 - MEAN) / STD
    path = f"{CACHE}/embed_final_masks.npy"
    if os.path.exists(path):
        masks = np.load(path)
    else:
        o = [model("stock").forward_features(x[i:i + 4]) for i in range(0, len(x), 4)]
        p = torch.cat([F.normalize(v["x_norm_patchtokens"].float(), dim=-1) for v in o]).numpy(); c = torch.cat([v["x_norm_clstoken"].float() for v in o]).numpy()
        masks = np.stack([boat_mask(p[i], c[i]) for i in range(len(p))]); np.save(path, masks)
    yy, xx = np.mgrid[0:32, 0:32]
    rows = []
    order_m = [("stock", "Off-the-\nshelf"), ("long1k", "Ours,\n1,000\nsteps"), ("long2k", "Ours,\n2,000\nsteps"), ("solo8k", "One boat\nper image,\n8,000"), ("final", "Ours,\nfinal\n(8,000)")]
    for name, _ in order_m:
        path = f"{CACHE}/embed_final_{name}.npy"
        if os.path.exists(path):
            t = np.load(path)
        else:
            t = torch.cat([F.normalize(model(name).forward_features(x[i:i + 4])["x_norm_patchtokens"].float(), dim=-1) for i in range(0, len(x), 4)]).numpy().reshape(len(x), 32, 32, -1); np.save(path, t)
        far, adj, tall = [], [], []
        for i in range(len(t)):
            m = masks[i]
            if m.sum() < 30:
                continue
            z = t[i][m]; py, px = yy[m], xx[m]
            dist = np.hypot(py[:, None] - py[None], px[:, None] - px[None]); sim = z @ z.T
            far.append(sim[np.arange(len(z)), dist.argmax(1)].mean())
            h = np.ptp(py) + 1
            band = (dist > 0.9 * h) & (dist < 1.0 * h)
            if band.sum():
                tall.append(sim[band].mean())
            lo = np.full(len(z), 2.0)
            near = (dist > 0) & (dist < 1.5)
            lo = np.where(near, sim, 2.0).min(1)
            adj.append(lo[lo < 2].mean())
        rows.append((np.mean(tall), np.mean(far), np.mean(adj)))
        print(f"RESULT embed_final {name}: similarity ~0.95 boat heights apart {rows[-1][0]:.3f}; to the farthest boat token {rows[-1][1]:.3f}; to the least-similar adjacent token {rows[-1][2]:.3f}  ({len(far)} boats)")
    rows = np.array(rows)
    fig = plt.figure(figsize=(21, 10.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.55, 1], hspace=0.5, wspace=0.22, left=0.05, right=0.985, top=0.83, bottom=0.03)
    titles = ["Two spots a whole boat-height apart", "A spot and the farthest spot on the same boat", "A spot and its most different neighbour"]
    notes = ["lower = the model tells the top from the bottom", "lower = the model tells the far ends apart", "higher = no sudden breaks between neighbours"]
    for j in range(3):
        ax = fig.add_subplot(gs[0, j])
        cols = [GREY, GREY, GREY, GREY, BLUE]
        b = ax.bar(range(5), rows[:, j], color=cols, width=0.68)
        for k, r in enumerate(b):
            ax.text(r.get_x() + r.get_width() / 2, rows[k, j] + 0.015, f"{rows[k, j]:.2f}", ha="center", fontsize=17, color=INK, weight="bold" if k == 4 else "normal")
        ax.set_xticks(range(5)); ax.set_xticklabels([m[1] for m in order_m], fontsize=14, color=INK2)
        ax.set_ylim(0, 1.08); ax.set_yticks([0, 0.5, 1]); ax.tick_params(axis="y", labelsize=13, labelcolor=INK2)
        ax.set_title(f"{titles[j]}\n", fontsize=18, color=INK, loc="left")
        ax.text(0, 1.02, notes[j], transform=ax.transAxes, fontsize=14, color=INK2)
        ax.set_ylabel("how alike (1 = identical)" if j == 0 else "", fontsize=14, color=INK2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e9e9e9"); ax.set_axisbelow(True)
    ax = fig.add_subplot(gs[1, :]); ax.axis("off")
    cell = [[m[1].replace("\n", " ")] + [f"{v:.2f}" for v in rows[k]] for k, m in enumerate(order_m)]
    tb = ax.table(cellText=cell, colLabels=["Model", "A boat-height apart", "Farthest spot on the boat", "Most different neighbour"], loc="center", cellLoc="center", colWidths=[0.3, 0.2, 0.22, 0.22])
    tb.auto_set_font_size(False); tb.set_fontsize(16); tb.scale(1, 2.1)
    for (r, c), cl in tb.get_celld().items():
        cl.set_edgecolor("#d0d0d0")
        if r == 0:
            cl.set_text_props(weight="bold", color=INK); cl.set_facecolor("#f1f1f1")
        if r == 5:
            cl.set_text_props(weight="bold", color=BLUE)
    fig.suptitle("Does the model see a boat as one blob, or as distinct parts?", x=0.01, y=0.985, ha="left", fontsize=26, color=INK, weight="bold")
    fig.text(0.01, 0.925, f"How alike the model's description is at two spots on the same boat, averaged over {len(far)} boats. Blue = the final model.", fontsize=17, color=INK2, va="top")
    fig.savefig(f"{out}/deck_embed_final.png", dpi=80)


def fig_tack(out: str) -> None:
    name, boat, mid = "wtr2024d1_24630", 7, 125
    z, tr, video = clip(name)
    med, edges = layout()
    m = tr["boat"] == boat
    samp, det = tr["sample"][m], tr["det"][m]
    want = mid + np.array([-18, -12, -6, 0, 6, 12, 18])
    pickd = [int(det[np.argmin(np.abs(samp - w))]) for w in want]
    crops, kps = crops_of([(name, d) for d in pickd])
    t = tokens("final", crops, 2, "tack")
    from matplotlib.path import Path
    from scipy.spatial import ConvexHull
    gy, gx = np.mgrid[0:64, 0:64]
    pts = np.stack([(gx.ravel() + 0.5) / 64, (gy.ravel() + 0.5) / 64], 1)
    on = np.stack([Path((kps[i][ConvexHull(kps[i]).vertices] - kps[i].mean(0)) * 1.18 + kps[i].mean(0)).contains_points(pts) for i in range(len(crops))])  # on the sail
    flat = t.reshape(len(crops), -1, t.shape[-1])
    mu = flat[on].mean(0)
    vt = np.linalg.svd(flat[on] - mu, full_matrices=False)[2]
    p = (flat - mu) @ vt[:3].T
    lo, hi = np.quantile(p[on], 0.02, 0), np.quantile(p[on], 0.98, 0)
    col = np.clip((p - lo) / (hi - lo), 0, 1)
    col = np.where(on[..., None], col, 0.93).reshape(len(crops), 64, 64, 3)  # water left pale so the sail's colours stand out
    fig, axs = plt.subplots(3, 7, figsize=(26, 12.2))
    rows = ["What the\ncamera sees", "What the model sees\n(colour = part of sail)", "Points it places\non the sail"]
    for i in range(7):
        sec = (samp[np.argmin(np.abs(samp - want[i]))] - mid) * 0.2
        seen = z["agree"][pickd[i]] > 0.5
        axs[0, i].imshow(rgb(crops[i])); axs[0, i].set_title(f"{sec:+.1f} s" if abs(sec) > 0.05 else "the tack", fontsize=19, color=INK)
        axs[1, i].imshow(cv2.resize(col[i], (SU, SU), interpolation=cv2.INTER_NEAREST))
        axs[2, i].imshow(rgb(crops[i]), alpha=0.55)
        k = kps[i] * SU
        axs[2, i].add_collection(LineCollection(np.stack([k[edges[:, 0]], k[edges[:, 1]]], 1), colors=BLUE, linewidths=1.2))
        axs[2, i].scatter(k[seen, 0], k[seen, 1], s=42, c=ORANGE, edgecolors="white", linewidths=0.8, zorder=3)
        axs[2, i].scatter(k[~seen, 0], k[~seen, 1], s=42, facecolors="none", edgecolors=ORANGE, linewidths=1.2, zorder=3)
        for r in range(3):
            clean(axs[r, i]); axs[r, i].set_xlim(0, SU); axs[r, i].set_ylim(SU, 0)
            if i == 0:
                axs[r, i].set_ylabel(rows[r], fontsize=18, color=INK, labelpad=10)
    print(f"RESULT tack: {name} boat {boat}, frames at {[round(float((samp[np.argmin(np.abs(samp - w))] - mid) * 0.2), 1) for w in want]} s around the sail change; keypoints agreeing per frame {[int((z['agree'][d] > 0.5).sum()) for d in pickd]} of 49")
    fig.suptitle("One boat turning through the wind (a tack)", x=0.01, y=0.995, ha="left", fontsize=26, color=INK, weight="bold")
    fig.text(0.01, 0.945, "Seven moments about a second apart. The sail swings from one side to the other; the model's colour map and its points follow it. Hollow points = the model is unsure.", fontsize=16.5, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.915), w_pad=0.3, h_pad=0.6)
    fig.savefig(f"{out}/deck_tack_filmstrip.png", dpi=80)


def fig_ruler(out: str) -> None:
    name = "wtr2024d1b_94000"
    z, tr, _ = clip(name)
    med, _ = layout()
    a = np.concatenate([med, np.ones((len(med), 1))], 1)
    hmed = np.ptp(med[:, 1])
    fig, axs = plt.subplots(2, 3, figsize=(24, 11.5), sharex=True)
    stats = []
    for c, boat in enumerate((3, 1, 2)):
        m = tr["boat"] == boat
        det, t = tr["det"][m], tr["tsec"][m]
        kh, bh = [], []
        for d in det:
            seen = z["agree"][d] > 0.5
            if seen.sum() < 25:
                kh.append(np.nan)
            else:
                w = np.linalg.lstsq(a[seen], z["kp"][d][seen], rcond=None)[0]
                kh.append(np.hypot(*w[1]) * hmed)
            bh.append(z["box"][d, 3] - z["box"][d, 1])
        kh, bh = np.array(kh), np.array(bh)
        ok = np.isfinite(kh)
        t, kh, bh = t[ok], kh[ok], bh[ok]
        sm = lambda v: ndimage.median_filter(ndimage.uniform_filter1d(v, 11, mode="nearest"), 5, mode="nearest")  # noqa: E731
        rk, rb = kh - sm(kh), bh - sm(bh)
        stats.append((np.std(rk), np.std(rb), np.mean(np.abs(rk) < 0.5), np.mean(np.abs(rb) < 0.5)))
        ax = axs[0, c]
        ax.plot(t, bh, color=GREY, lw=2.2, label="height of the detector's box"); ax.plot(t, kh, color=BLUE, lw=2.2, label="sail height from the fitted points")
        ax.set_title(f"Boat {'ABC'[c]}", fontsize=20, color=INK, loc="left")
        if c == 0:
            ax.set_ylabel("height in the image (pixels)", fontsize=16, color=INK2); ax.legend(frameon=False, fontsize=15, loc="upper left")
        ax = axs[1, c]
        ax.axhspan(-0.5, 0.5, color="#ffe3d3", zorder=0); ax.axhline(0, color="#c8c8c8", lw=1)
        ax.plot(t, rb, color=GREY, lw=1.8); ax.plot(t, rk, color=BLUE, lw=1.8)
        ax.set_ylim(-5, 5); ax.set_xlabel("seconds into the clip", fontsize=16, color=INK2)
        ax.set_title(f"Wobble: fitted points {np.std(rk):.1f} pixels, detector box {np.std(rb):.1f} pixels", fontsize=16, color=INK, loc="left")
        if c == 0:
            ax.set_ylabel("wobble around the trend (pixels)", fontsize=16, color=INK2)
            ax.text(0.98, 0.04, "shaded band = 1 pixel tall", transform=ax.transAxes, fontsize=15, color="#c2410c", ha="right", bbox=dict(fc="white", ec="none", pad=3))
        for r in range(2):
            axs[r, c].grid(color="#ececec"); axs[r, c].set_axisbelow(True); axs[r, c].tick_params(labelsize=13, labelcolor=INK2)
            for s in ("top", "right"):
                axs[r, c].spines[s].set_visible(False)
        print(f"RESULT ruler boat {'ABC'[c]} (track {boat}): wobble around a 2 s trend: fitted points {np.std(rk):.2f} px (within the 1 px band {np.mean(np.abs(rk) < 0.5):.0%} of frames), detector box {np.std(rb):.2f} px ({np.mean(np.abs(rb) < 0.5):.0%}); height {np.median(kh):.0f} px vs box {np.median(bh):.0f} px")
    s = np.array(stats)
    print(f"RESULT ruler mean of 3 boats: points {s[:, 0].mean():.2f} px, box {s[:, 1].mean():.2f} px; inside the 1 px band {s[:, 2].mean():.0%} vs {s[:, 3].mean():.0%}")
    fig.suptitle("Measuring a sail to the pixel", x=0.01, y=0.995, ha="left", fontsize=26, color=INK, weight="bold")
    fig.text(0.01, 0.945, "A boat's height in the image tells us how far away it is, so a steady measurement matters. Top: the measurement over one minute. Bottom: how much it jumps from frame to frame.", fontsize=16.5, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.915), h_pad=1.5)
    fig.savefig(f"{out}/deck_mast_ruler.png", dpi=80)


def fig_space(out: str) -> None:
    from matplotlib.colors import hsv_to_rgb
    from matplotlib.path import Path
    from scipy.spatial import ConvexHull
    from sklearn.manifold import TSNE
    med, _ = layout()
    items, crops, kps = match_set()
    use = list(range(len(items)))[:14]
    g = 64
    gy, gx = np.mgrid[0:g, 0:g]
    pts = np.stack([(gx.ravel() + 0.5) / g, (gy.ravel() + 0.5) / g], 1)
    yn = (med[:, 1] - med[:, 1].min()) / np.ptp(med[:, 1]); xn = (med[:, 0] - med[:, 0].min()) / np.ptp(med[:, 0])
    kcol = hsv_to_rgb(np.stack([0.78 * yn, 0.35 + 0.6 * xn, np.full(len(med), 0.92)], 1))
    rng = np.random.default_rng(0)
    sel = []
    for i in use:
        inside = np.where(Path(kps[i][ConvexHull(kps[i]).vertices]).contains_points(pts))[0]
        inside = rng.choice(inside, min(260, len(inside)), replace=False)
        lab = np.argmin(np.hypot(pts[inside, None, 0] - kps[i][None, :, 0], pts[inside, None, 1] - kps[i][None, :, 1]), 1)
        sel.append((i, inside, lab))
    boat = np.concatenate([np.full(len(s[1]), s[0]) for s in sel]); lab = np.concatenate([s[2] for s in sel])
    fig, axs = plt.subplots(1, 2, figsize=(22, 11.2))
    for ax, (name, title) in zip(axs, (("stock", "Off-the-shelf model"), ("final", "Our model, trained on sailboats"))):
        t = tokens(name, crops, 2, "match")
        x = np.concatenate([t[i].reshape(-1, t.shape[-1])[ins] for i, ins, _ in sel])
        sim = x @ x.T
        src = np.array([items[b][0] for b in boat])
        sim[src[:, None] == src[None]] = -2  # nearest neighbour must come from a different clip, so never the same boat
        nn = sim.argmax(1)
        dlay = np.hypot(*(med[lab] - med[lab[nn]]).T) / np.ptp(med[:, 1])
        print(f"RESULT space {name}: nearest look-alike in a DIFFERENT clip sits at the same part of the sail to within a median of {np.median(dlay):.2f} sail heights; within 0.15 on {np.mean(dlay < 0.15):.0%}; chance {np.median(np.hypot(*(med[lab] - med[rng.permutation(lab)]).T) / np.ptp(med[:, 1])):.2f}  ({len(x)} tokens, {len(sel)} boats)")
        mu = x.mean(0)
        p50 = (x - mu) @ np.linalg.svd(x - mu, full_matrices=False)[2][:30].T
        e = TSNE(2, perplexity=40, init="pca", random_state=0).fit_transform(p50)
        ax.scatter(e[:, 0], e[:, 1], s=20, c=kcol[lab], linewidths=0)
        clean(ax)
        ax.set_title(f"{title}\nclosest look-alike in other footage is the same part of the sail {np.mean(dlay < 0.15):.0%} of the time", fontsize=19, color=INK, loc="left")
        if name == "stock":
            ins = ax.inset_axes([0.0, 0.0, 0.2, 0.3])
            ins.scatter(med[:, 0], -med[:, 1], s=70, c=kcol, linewidths=0); ins.set_title("colour key:\nplace on the sail", fontsize=13, color=INK2); clean(ins); ins.set_aspect("equal")
    fig.suptitle("The model's map of a sail", x=0.01, y=0.995, ha="left", fontsize=26, color=INK, weight="bold")
    fig.text(0.01, 0.94, f"Each dot is one small patch of sail, from {len(sel)} different boats, placed so that patches the model finds alike sit together. Colour = where on the sail the patch really is.\nIf colours form a smooth map, the model knows which part of a sail it is looking at, whatever the boat.", fontsize=16.5, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.885), w_pad=1.5)
    fig.savefig(f"{out}/deck_embed_space.png", dpi=80)


if __name__ == "__main__":
    {"match": fig_match, "embed_final": fig_embed_final, "tack": fig_tack, "ruler": fig_ruler, "space": fig_space}[sys.argv[1]](sys.argv[2])
