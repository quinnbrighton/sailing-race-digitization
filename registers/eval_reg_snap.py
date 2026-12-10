"""Score backbones on the regset held-out clips: register readout (register snapshots only), boat pick, point tracking,
heading readout.   python eval_reg_snap.py SET_DIR CLIP_DIR NAME=CKPT [NAME=CKPT ...]      (CKPT 'stock3' = stock DINOv3)
Writes nothing but stdout (RESULT lines)."""
from __future__ import annotations

import os
import pickle
import sys

os.environ.setdefault("XFORMERS_DISABLED", "1")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

import dino_compat

S, R, P = 256, 224, 16
G = S // P
MEAN = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
BAD_HEADING = {"wtr2024d1b_30000", "otr2026_51800", "otr2026_55900", "otr2026_79650"}


@torch.no_grad()
def features(m: nn.Module, x: np.ndarray, idx: np.ndarray) -> dict[str, np.ndarray]:
    out = {"cls": [], "reg": [], "patch": []}
    for s in range(0, len(idx), 128):
        b = torch.from_numpy(np.ascontiguousarray(x[idx[s:s + 128]][..., ::-1])).cuda().permute(0, 3, 1, 2).float() / 255
        b = (F.interpolate(b, size=S, mode="bilinear", align_corners=False) - MEAN) / STD
        with torch.autocast("cuda"):
            o = m.forward_features(b)
        out["cls"].append(o["x_norm_clstoken"].float().cpu()); out["reg"].append(o["x_norm_regtokens"].float().cpu())
        out["patch"].append(F.normalize(o["x_norm_patchtokens"].float(), dim=-1).half().cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def motion_labels(reg: dict, clip_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """Per crop: direction of travel relative to the camera line of sight (sideways, away) and whether it is trusted.
    Same recipe as ae_registers.py."""
    y = np.zeros((len(reg["clip"]), 2), np.float32); has = np.zeros(len(reg["clip"]), bool)
    for c in np.unique(reg["clip"]):
        tr = np.load(f"{clip_dir}/{c}_map_tracks.npz"); cam = np.load(f"{clip_dir}/{c}_map_camera.npz"); sol = np.load(f"{clip_dir}/{c}_map_nobuoy_final.npz")
        ok_clip = bool(sol["self_consistent"]) and c not in BAD_HEADING; cam_pos = cam["pos"] + sol["shift"]
        rows = np.nonzero(reg["clip"] == c)[0]
        for b in np.unique(reg["boat"][rows]):
            m = tr["boat"] == b; k = tr["sample"][m]; p_w = sol["world"][m]
            if len(k) < 3:
                continue
            v = np.gradient(p_w, cam["tsec"][k], axis=0) * 6; sp = np.hypot(*v.T)
            los = p_w - cam_pos[k]; los = los / np.maximum(np.hypot(*los.T), 1e-6)[:, None]
            yy = np.stack([v[:, 0] * los[:, 1] - v[:, 1] * los[:, 0], (v * los).sum(1)], 1) / np.maximum(sp, 1e-6)[:, None]
            good = tr["good"][m] & (sp > 0.5) & ok_clip
            pos = {int(s_): q for q, s_ in enumerate(k)}
            for r_ in rows[reg["boat"][rows] == b]:
                q = pos.get(int(reg["sample"][r_]))
                if q is not None:
                    y[r_] = yy[q]; has[r_] = good[q]
    return y, has


def ridge(xtr: np.ndarray, ytr: np.ndarray, xte: np.ndarray, lam: float = 10.0) -> np.ndarray:
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6; a = (xtr - mu) / sd; b = (xte - mu) / sd
    w = np.linalg.solve(a.T @ a + lam * len(a) / 1000 * np.eye(a.shape[1]), a.T @ (ytr - ytr.mean(0)))
    return b @ w + ytr.mean(0)


def tracking(feat: np.ndarray, pairs: np.ndarray, fl, hop: dict, masks: np.ndarray, pos_of: dict) -> tuple[float, float, int]:
    c_ = (np.arange(G) + 0.5) * R / G; qx, qy = np.meshgrid(c_, c_); pts = np.stack([qx.ravel(), qy.ravel()], 1)
    pi = pts.astype(int); exact = near = n = 0
    for i, j in pairs:
        h = hop[(i, j)]; fab, fba = np.asarray(fl[h, 0], np.float32), np.asarray(fl[h, 1], np.float32)
        boat = np.unpackbits(masks[i])[:R * R].reshape(R, R)[pi[:, 1], pi[:, 0]].astype(bool)
        dst = pts + fab[pi[:, 1], pi[:, 0]]
        inb = (dst >= 0).all(1) & (dst < R).all(1)
        di = np.clip(dst, 0, R - 1).astype(int); back = dst + fba[di[:, 1], di[:, 0]]
        ok = boat & inb & (np.hypot(*(back - pts).T) < 3)
        if ok.sum() < 3:
            continue
        a, b = feat[pos_of[i]].astype(np.float32), feat[pos_of[j]].astype(np.float32)
        nn_ = (a[ok] @ b.T).argmax(1); gx, gy = nn_ % G, nn_ // G
        tx, ty = (dst[ok, 0] * G / R).astype(int), (dst[ok, 1] * G / R).astype(int)
        exact += int(((gx == tx) & (gy == ty)).sum()); near += int((np.maximum(abs(gx - tx), abs(gy - ty)) <= 1).sum()); n += int(ok.sum())
    return exact / n, near / n, n


def main() -> None:
    sd_, clip_dir = sys.argv[1:3]; models = [a.split("=", 1) for a in sys.argv[3:]]
    x = np.load(f"{sd_}/crops224.npy", mmap_mode="r"); keys = pickle.load(open(f"{sd_}/crops224_keys.pkl", "rb"))
    held = np.load(f"{sd_}/heldout.npy"); rz = np.load(f"{sd_}/crops224_reg.npz"); reg = {k: rz[k] for k in rz.files}
    rng = np.random.default_rng(0)
    train_all = np.setdiff1d(np.arange(len(x)), held); tr_idx = np.sort(rng.choice(train_all, 8000, replace=False))
    y, has = motion_labels(reg, clip_dir)
    pairs = np.load(f"{sd_}/flow_cache_pairs.npy"); hs = set(held.tolist())
    hop = {(int(i), int(j)): h for h, (i, j) in enumerate(pairs)}
    hp = np.array([(int(i), int(j)) for i, j in pairs if int(i) in hs and int(j) in hs]); hp = hp[rng.choice(len(hp), min(1500, len(hp)), replace=False)]
    fl = np.load(f"{sd_}/flow_cache.npy", mmap_mode="r"); masks = np.load(f"{sd_}/crops224_masks.npy", mmap_mode="r")
    pos_of = {int(c): q for q, c in enumerate(held)}
    te_h = has[held]
    print(f"RESULT held out: {len(held)} crops, {len(np.unique(reg['clip'][held]))} clips; heading labels on {te_h.sum()} held-out crops from {len(np.unique(reg['clip'][held][te_h]))} clips; tracking on {len(hp)} adjacent held-out pairs", flush=True)
    for name, ck in models:
        m = dino_compat.load(ck, "cuda")
        fe = features(m, x, held); ftr = features(m, x, tr_idx)
        e1, e3, n = tracking(fe["patch"], hp, fl, hop, masks, pos_of)
        print(f"RESULT {name}: point tracking to the next frame, exact token {e1:.1%}, within one token {e3:.1%} ({n} boat points)", flush=True)
        def summ(f_: dict) -> np.ndarray:
            return np.concatenate([f_["cls"], f_["reg"].reshape(len(f_["cls"]), -1)], 1)
        trh = has[tr_idx]
        pr = ridge(summ(ftr)[trh], y[tr_idx][trh], summ(fe)[te_h])
        err = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(pr[:, 0], pr[:, 1]) - np.arctan2(y[held][te_h, 0], y[held][te_h, 1]))))))
        print(f"RESULT {name}: heading readout (linear, summary + register tokens), median error {np.median(err):.0f} deg, within 45 deg {np.mean(err < 45):.0%}, wrong way (>135 deg) {np.mean(err > 135):.0%}", flush=True)
        raw = torch.load(ck, map_location="cpu", weights_only=False) if ck != "stock3" else {}
        if "registers" in raw:
            rg = raw["registers"]; nm = rg["norm"]
            ro = nn.ModuleDict(dict(frame=nn.Linear(384, 4), pos=nn.Linear(384, 6), boat=nn.Linear(384, 384), boat_lv=nn.Linear(384, 1))); ro.load_state_dict(rg["reg_out"])
            rt = torch.from_numpy(fe["reg"])
            with torch.no_grad():
                of = ro["frame"](rt[:, 0]).numpy(); op = ro["pos"](rt[:, 1]).numpy(); eb = ro["boat"](rt[:, 2]); lb = ro["boat_lv"](rt[:, 2])[:, 0].numpy()
            tf = (np.stack([np.log(reg["cam_h"][held]), np.log(reg["focal"][held])], 1) - nm["fm"]) / nm["fs"]
            tp = (reg["pos"][held] - nm["pm"]) / nm["ps"]
            for lab, t_, o_, names in (("frame", tf, of, ("height", "focal")), ("position", tp, op, ("sideways", "waterline", "size"))):
                d = t_.shape[1]; mu, sd = o_[:, :d], np.exp(0.5 * np.clip(o_[:, d:], -6, 6))
                trivial = np.abs(t_ - (np.stack([np.log(reg["cam_h"]), np.log(reg["focal"])], 1)[train_all].mean(0) - nm["fm"]) / nm["fs"]) if lab == "frame" else np.abs(t_ - ((reg["pos"][train_all].mean(0) - nm["pm"]) / nm["ps"]))
                for q, nme in enumerate(names):
                    e_ = np.abs(t_[:, q] - mu[:, q]); rho = spearmanr(sd[:, q], e_).correlation; conf = sd[:, q] <= np.median(sd[:, q])
                    phys = f"{100 * (np.exp(np.median(e_) * nm['fs'][q]) - 1):.0f}% (guessing the average {100 * (np.exp(np.median(trivial[:, q]) * nm['fs'][q]) - 1):.0f}%)" if lab == "frame" else f"{np.median(e_):.2f} sd (guessing the average {np.median(trivial[:, q]):.2f})"
                    print(f"RESULT {name}: {lab} register, {nme}: median error {phys}; confidence vs error rank corr {rho:+.2f}; most confident half {np.median(e_[conf]):.2f} sd vs least {np.median(e_[~conf]):.2f}", flush=True)
            # boat pick: guess embedding vs teacher summaries of a different frame of every boat in the same clip
            cls = torch.from_numpy(fe["cls"]); tracks = {}
            for q, c in enumerate(held):
                tracks.setdefault((keys[c][0], keys[c][2]), []).append(q)
            hits = tot = 0; chance = []; eg = F.normalize(eb, dim=-1)
            for (cl, bt), qs in tracks.items():
                others = [(k_, v_) for k_, v_ in tracks.items() if k_[0] == cl]
                if len(others) < 2:
                    continue
                for q in qs[::3]:
                    cand = [F.normalize(cls[[r_ for r_ in v_ if r_ != q][len(v_) // 2 if len(v_) > 1 else 0]], dim=0) if len(v_) > 1 or k_ != (cl, bt) else None for k_, v_ in others]
                    ok_ = [z_ is not None for z_ in cand]; mat = torch.stack([z_ for z_ in cand if z_ is not None])
                    lab_ = [k_ for (k_, _), o_ in zip(others, ok_) if o_]
                    hits += int(lab_[int((mat @ eg[q]).argmax())] == (cl, bt)); tot += 1; chance.append(1 / len(lab_))
            print(f"RESULT {name}: boat register picks the right boat among the clip's boats {hits / tot:.0%} of {tot} tries (chance {np.mean(chance):.0%})", flush=True)
        del m; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
