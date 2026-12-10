"""Solve video for a buoy clip: zoomed footage | one top-down map (v8 heading + tilt correction + speed prior).
python v8_video_final.py OUT_DIR CLIP [CLIP ...]        (buoy clips; data from harvest_run/clips)

Where a boat's keypoints fail, its position comes from the detector box foot (cast with the camera, placed with the
tilt-corrected solve, and shifted per boat to agree with its keypoint positions). A track that ends is joined to an
unclaimed box fragment that starts within 8 s near where the boat would have coasted to; any gap still left (<= 8 s)
is bridged straight. Box and bridged stretches are dotted. Boats that have gone are kept, hollow, where last seen.
The map also shows the drone (solved position, view direction, trail) and a settings box.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import cv2
import numpy as np
from scipy.optimize import minimize

import tilt_solve
from boat_track_video_nobuoy import COL, FONT, GRID, INK, INK2, interp
from buoy_check import BUOYS
from heading_resolve import STIFF, WH
from kp_heading_joint import build
from kp_topdown import cam_to_world, to_ground
from reg_proto8 import Data6
from speed_test import v8_speed, with_speed
from v8_overlay import HR, crop_index
from v8_solve_fig import v8_boats
from v8_video_tilt import WSP, solved_tilt, zoom_windows

MAST_M, SUB, FW, FH, MS, TRAIL_S, MAX_GAP = 6.0, 2, 1280, 720, 720, 4.0, 50       # MAX_GAP in samples (10 s)
VMAX, TOL0 = 0.6, 8.0      # coasting speed cap (m per 0.2 s sample = 3 m/s) and base join tolerance (m)
KP, BOX, BRIDGE, GUESS = 0, 1, 2, 3
LOW_SCORE, LOW_MINH = 0.05, 12        # low-threshold detector pass used only for display guesses


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]); i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def low_dets(c: str, z, clip_dir: str) -> list[np.ndarray]:
    """Sail detector at a low score threshold on every sampled frame; cached in CLIP_lowdet.npz. Returns (n, 5) per sample."""
    cache = f"{clip_dir}/{c}_lowdet.npz"
    if os.path.exists(cache):
        q = np.load(cache); return [q["box"][q["sample"] == k] for k in range(int(z["ns"]))]
    import torch
    import torchvision
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    det = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None, box_score_thresh=LOW_SCORE)
    det.roi_heads.box_predictor = FastRCNNPredictor(det.roi_heads.box_predictor.cls_score.in_features, 2)
    det.load_state_dict(torch.load(os.path.normpath(f"{HR}/../harvest_night/sail_det.pt"), map_location="cpu")); det = det.to("cuda").eval()
    cap = cv2.VideoCapture(os.path.normpath(os.path.join(clip_dir, "..", str(z["video"])))); cap.set(cv2.CAP_PROP_POS_FRAMES, int(z["s0"]))
    out, ks = [], []
    for k in range(int(z["ns"])):
        ok, img = cap.read()
        for _ in range(int(z["step"]) - 1):
            cap.grab()
        if not ok:
            break
        with torch.no_grad():
            o = det([torch.from_numpy(np.ascontiguousarray(img[..., ::-1])).permute(2, 0, 1).float().div(255).cuda()])[0]
        b, sc = o["boxes"].cpu().numpy(), o["scores"].cpu().numpy(); m = (sc >= LOW_SCORE) & (b[:, 3] - b[:, 1] >= LOW_MINH)
        out.append(np.c_[b[m], sc[m]]); ks += [k] * int(m.sum())
    cap.release(); allb = np.concatenate(out) if out else np.zeros((0, 5))
    np.savez(cache, sample=np.array(ks, int), box=allb.astype(np.float32))
    return [allb[np.array(ks) == k] for k in range(int(z["ns"]))]


def follow_guesses(tracks: list, pix: list, lowdet: list, ns: int) -> list[np.ndarray]:
    """Follow each boat through low-score boxes where it has no keypoint/box position. Returns (ns, 4) guessed boxes per boat."""
    known = [dict(zip(k.astype(int).tolist(), bx)) for k, bx in pix]; claimed: dict[int, list] = {}
    for i, kn in enumerate(known):
        for k, b in kn.items():
            claimed.setdefault(k, []).append(b)
    guesses = []
    for i, (pos, kind) in enumerate(tracks):
        g = np.full((ns, 4), np.nan); last = None
        for k in range(ns):
            if k in known[i]:
                last = (k, known[i][k]); continue
            if last is None or kind[k] in (KP, BOX) or k - last[0] > 10:
                continue
            lb = last[1]; h = lb[3] - lb[1]; c0 = 0.5 * (lb[:2] + lb[2:4]); best, bd = None, 0.8 + 0.1 * (k - last[0])
            for cand in lowdet[k]:
                b = cand[:4]; hb = b[3] - b[1]
                if not 0.6 < hb / h < 1.6 or any(iou(b, o) > 0.3 for o in claimed.get(k, [])):
                    continue
                dd = np.hypot(*(0.5 * (b[:2] + b[2:]) - c0)) / h
                if dd < bd:
                    best, bd = b, dd
            if best is not None:
                g[k] = best; last = (k, best); claimed.setdefault(k, []).append(best)
        guesses.append(g)
    return guesses



def project_boxes(box: np.ndarray, samp: np.ndarray, cam, off: np.ndarray) -> np.ndarray:
    """Box foot (with a learned offset in box heights) cast onto the water with the uncorrected camera, in masts."""
    h = box[:, 3] - box[:, 1]; x = 0.5 * (box[:, 0] + box[:, 2]) + off[0] * h; y = box[:, 3] + off[1] * h
    gx, gz = to_ground(x, y, float(cam["f"]), cam["y0"][samp], cam["cam_h"][samp], float(cam["cx"]), float(cam["cy"]))
    return np.stack(cam_to_world(gx, gz, cam["psi"][samp], cam["pos"][samp]), 1)


def coast_miss(pos: np.ndarray, kind: np.ndarray, k0: int, p0: np.ndarray) -> float:
    """How far p0 (at sample k0) is from where this track would have coasted to, minus the allowed tolerance (m)."""
    seen = np.nonzero(kind >= 0)[0]; before = seen[seen < k0]
    if not len(before) or k0 - before[-1] > MAX_GAP:
        return np.inf
    e = before[-1]; prev = before[max(0, len(before) - 10)]
    v = (pos[e] - pos[prev]) / max(e - prev, 1); sp = np.hypot(*v)
    v = v * min(1.0, VMAX / sp) if sp > 0 else v; gap = k0 - e
    return float(np.hypot(*(p0 - (pos[e] + v * gap))) - (TOL0 + VMAX * gap))


def bridged_tracks(z, tr, cam, sol: dict, world: np.ndarray, ns: int) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[list[int]]]:
    """Per joined boat: dense (ns, 2) map positions in metres (NaN where unknown) and (ns,) kind (KP / BOX / BRIDGE / -1);
    plus, per joined boat, the original boat indices it is made of."""
    samp = ((z["frame"] - int(z["s0"])) // int(z["step"])).astype(int); tid = z["track"]; frac = (z["agree"] > 0.5).mean(1)
    off = minimize(lambda o: np.median(np.hypot(*(project_boxes(z["box"][tr["det"]], samp[tr["det"]], cam, o) - tr["raw"]).T)), [0.0, 0.0], method="Nelder-Mead").x
    ok = (samp >= 0) & (samp < ns)
    allpos = np.full((len(samp), 2), np.nan)
    allpos[ok] = tilt_solve.place(project_boxes(z["box"][ok], samp[ok], cam, off), samp[ok], cam["pos"], sol) * MAST_M
    used = set(int(t) for t in tid[tr["det"]]); boats = []
    for bid in np.unique(tr["boat"]):
        m = tr["boat"] == bid; pos = np.full((ns, 2), np.nan); kind = np.full(ns, -1)
        pos[tr["sample"][m]] = world[m]; kind[tr["sample"][m]] = KP
        mine = np.isin(tid, np.unique(tid[tr["det"][m]])) & ok
        shift = np.nanmedian(world[m] - allpos[tr["det"][m]], 0)      # box foot vs keypoint position for this boat
        for i in np.nonzero(mine)[0]:
            if kind[samp[i]] < 0:
                pos[samp[i]] = allpos[i] + shift; kind[samp[i]] = BOX
        boats.append([pos, kind, shift])
    # join tracks that end to tracks that start later near the coasted position (identity breaks), greedily by miss
    groups = [[i] for i in range(len(boats))]; pairs = []
    for a in range(len(boats)):
        for b in range(len(boats)):
            if a != b:
                sb = np.nonzero(boats[b][1] >= 0)[0]; sa = np.nonzero(boats[a][1] >= 0)[0]
                if sb[0] > sa[-1] - 1:
                    miss = coast_miss(boats[a][0], boats[a][1], sb[0], boats[b][0][sb[0]])
                    if miss < 0:
                        pairs.append((miss + (TOL0 + VMAX * (sb[0] - sa[-1])), a, b))
    succ, pred = {}, {}
    for _, a, b in sorted(pairs):
        if a not in succ and b not in pred:
            succ[a], pred[b] = b, a
    merged = []
    for a in range(len(boats)):
        if a in pred:
            continue
        chain = [a]
        while chain[-1] in succ:
            chain.append(succ[chain[-1]])
        pos, kind, shift = boats[a][0].copy(), boats[a][1].copy(), boats[a][2]
        for b in chain[1:]:
            m = (boats[b][1] >= 0) & (kind < 0); pos[m] = boats[b][0][m]; kind[m] = boats[b][1][m]
        merged.append([pos, kind, shift]); groups_chain = chain
        merged[-1].append(groups_chain)
    boats = [m[:3] for m in merged]; groups = [m[3] for m in merged]
    # join unclaimed sailboat fragments onto tracks that ended shortly before, near the coasted position
    frags = []
    for t in np.unique(tid[ok]):
        ix = np.nonzero((tid == t) & ok)[0]
        if int(t) in used or len(ix) < 5 or np.median(frac[ix]) < 0.5:
            continue
        ix = ix[np.argsort(samp[ix])]; frags.append((samp[ix], allpos[ix]))
    for ks, ps in sorted(frags, key=lambda f: f[0][0]):
        best, bd = None, np.inf
        for b in boats:
            if (b[1][ks] >= 0).any():
                continue
            d = coast_miss(b[0], b[1], int(ks[0]), ps[0] + b[2])
            if d < 0 and d < bd:
                best, bd = b, d
        if best is not None:
            best[0][ks] = ps + best[2]; best[1][ks] = BOX
    out = []
    for pos, kind, _ in boats:
        kind = kind.copy(); sm = pos.copy()                                               # light smoothing of box-only stretches
        for i in np.nonzero(kind == BOX)[0]:
            w = np.nonzero(kind[max(0, i - 2):i + 3] >= 0)[0] + max(0, i - 2)
            sm[i] = np.nanmean(pos[w], 0)
        seen = np.nonzero(kind >= 0)[0]
        for a, b in zip(seen[:-1], seen[1:]):
            if 1 < b - a <= MAX_GAP:
                for q in range(a + 1, b):
                    sm[q] = sm[a] + (sm[b] - sm[a]) * (q - a) / (b - a); kind[q] = BRIDGE
        out.append((sm, kind))
    return out, groups, off, [b[2] for b in boats]


def at_dense(pos: np.ndarray, at: float) -> np.ndarray | None:
    i = int(np.floor(at))
    if i < 0 or i >= len(pos) or not np.isfinite(pos[i]).all():
        return None
    if i + 1 < len(pos) and np.isfinite(pos[i + 1]).all():
        a = at - i; return (1 - a) * pos[i] + a * pos[i + 1]
    return pos[i] if at - i < 0.5 else None


def main() -> None:
    out_dir, clips = sys.argv[1], sys.argv[2:]
    clip_dir = f"{HR}/clips"
    d = Data6(f"{HR}/regset"); r = np.load(f"{HR}/regset/crops224_reg.npz")
    kf = np.array(json.load(open(f"{HR}/kp128/boat_kalman_both.json"))["conf"][3:])
    t = np.load(f"{clip_dir}/buoys/tracks.npz", allow_pickle=True)
    data, _ = build(clip_dir, f"{HR}/sail_crops"); by, head, conf = crop_index(d, r, clip_dir, clips, True)
    mu, sd = v8_speed(d, np.nonzero(np.isin(r["clip"], clips))[0])
    for c in clips:
        z, tr, cam = np.load(f"{clip_dir}/{c}.npz", allow_pickle=True), np.load(f"{clip_dir}/{c}_map_tracks.npz"), np.load(f"{clip_dir}/{c}_map_camera.npz")
        ns, step = int(z["ns"]), int(z["step"])
        s = solved_tilt(c, with_speed(c, v8_boats(c, data, clip_dir, r, by, head, conf), clip_dir, by, mu, sd), data, clip_dir, kf)
        tracks, groups, off, shifts = bridged_tracks(z, tr, cam, s, s["world"] * MAST_M, ns)
        print(f"RESULT {c}: joined tracks {[[g + 1 for g in grp] for grp in groups if len(grp) > 1]}", flush=True)
        nk = sum(int((k == KP).sum()) for _, k in tracks); nb = sum(int((k == BOX).sum()) for _, k in tracks); ng = sum(int((k == BRIDGE).sum()) for _, k in tracks)
        print(f"RESULT {c}: boat-samples from keypoints {nk}, from boxes {nb}, bridged {ng}", flush=True)
        bu = [(t["world"][j].astype(float), t["k"][j].astype(int)) for j in range(len(t["clip"])) if t["clip"][j] == c and (c, int(t["id"][j])) in BUOYS]
        buoys = [(k.astype(float), tilt_solve.place(w, k, cam["pos"], s) * MAST_M) for w, k in bu]
        drone = (cam["pos"] + s["shift"]) * MAST_M                                  # solved drone position per sample
        look = cam["psi"] - s["pan"]      # view direction (map frame); the solve rotates points by +pan, i.e. the camera by -pan
        tilt0 = np.degrees(np.arctan2(float(cam["cy"]) - cam["y0"], float(cam["f"])))  # down-tilt from the horizon row
        pts = np.concatenate([p for p, _ in tracks] + [p for _, p in buoys] + [drone]); pts = pts[np.isfinite(pts).all(1)]
        lo, hi = np.percentile(pts, 0.5, 0) - 12, np.percentile(pts, 99.5, 0) + 12; half, mid = 0.5 * max(hi - lo), 0.5 * (lo + hi)
        pad, top, bot = 16, 34, 130; sc = (MS - top - bot) / (2 * half)
        ox = pad + (MS - 2 * pad - 2 * half * sc) / 2
        px = lambda p: np.stack([ox + (np.atleast_2d(p)[:, 0] - (mid[0] - half)) * sc, top + (np.atleast_2d(p)[:, 1] * -1 + (mid[1] + half)) * sc], 1)
        base = np.full((MS, MS, 3), 255, np.uint8)
        for g in np.arange(np.ceil((mid[0] - half) / 30) * 30, mid[0] + half, 30):
            x = int(px(np.array([g, 0.0]))[0, 0]); cv2.line(base, (x, top), (x, MS - bot), GRID, 1)
        for g in np.arange(np.ceil((mid[1] - half) / 30) * 30, mid[1] + half, 30):
            y = int(px(np.array([0.0, g]))[0, 1]); cv2.line(base, (int(ox), y), (int(ox + 2 * half * sc), y), GRID, 1)
        cv2.putText(base, "top-down map (no buoys used)", (pad, 24), FONT, 0.6, INK, 1, cv2.LINE_AA)
        video = os.path.normpath(os.path.join(clip_dir, "..", str(z["video"]))); s0 = int(z["s0"])
        cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_FRAMES, s0)
        out = f"{out_dir}/vid_v8_final_{c}.mp4"; tmp = out[:-4] + "_raw.mp4"
        wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 29.97 / SUB, (FW + 8 + MS, FH))
        bids = np.unique(tr["boat"]); boxes = []
        for grp in groups:                                               # footage boxes follow the joined identities
            m = np.isin(tr["boat"], bids[grp]); o = np.argsort(tr["sample"][m])
            boxes.append((tr["sample"][m][o].astype(float), z["box"][tr["det"][m]][o]))
        guesses = follow_guesses(tracks, boxes, low_dets(c, z, clip_dir), ns); ng2 = 0
        for (p, kind), g, sh in zip(tracks, guesses, shifts):           # display only: the solve above never sees these
            m = np.isfinite(g).all(1) & (kind != KP) & (kind != BOX); ng2 += int(m.sum())
            if m.any():
                p[m] = tilt_solve.place(project_boxes(g[m], np.nonzero(m)[0], cam, off), np.nonzero(m)[0], cam["pos"], s) * MAST_M + sh; kind[m] = GUESS
        print(f"RESULT {c}: boat-samples guessed from low-score boxes (display only) {ng2}", flush=True)
        zb = boxes + [(np.nonzero(np.isfinite(g).all(1))[0].astype(float), g[np.isfinite(g).all(1)]) for g in guesses if np.isfinite(g).all(1).sum() > 1]
        iw, ih = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); wins = zoom_windows(zb, ns, iw, ih, step)
        trail_n = TRAIL_S * 29.97 / step
        for f in range((ns - 1) * step + 1):
            ok, img = cap.read()
            if not ok:
                break
            if f % SUB:
                continue
            at = f / step; q0 = min(int(round(at)), ns - 1)
            zx, zy, zw = interp(np.arange(ns, dtype=float), wins, min(at, ns - 1.0)); sfac = FW / zw
            img = cv2.resize(img[int(zy):int(zy + zw * 9 / 16), int(zx):int(zx + zw)], (FW, FH), interpolation=cv2.INTER_LINEAR)
            for i, (k, bx) in enumerate(boxes):
                b_ = interp(k, bx, at)
                if b_ is not None and np.isfinite(b_).all():
                    x0, y0, x1, y1 = (int(round((v - o) * sfac)) for v, o in zip(b_, (zx, zy, zx, zy))); col = COL[i % len(COL)]
                    cv2.rectangle(img, (x0, y0), (x1, y1), col, 2, cv2.LINE_AA)
                    cv2.rectangle(img, (x0, y0 - 18), (x0 + 14 + 10 * len(str(i + 1)), y0), col, -1)
                    cv2.putText(img, str(i + 1), (x0 + 4, y0 - 4), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            for i, g in enumerate(guesses):
                gb = g[min(int(round(at)), ns - 1)]
                b_ = interp(boxes[i][0], boxes[i][1], at)
                if np.isfinite(gb).all() and (b_ is None or not np.isfinite(b_).all()):
                    x0, y0, x1, y1 = (int(round((v - o) * sfac)) for v, o in zip(gb, (zx, zy, zx, zy))); col = COL[i % len(COL)]
                    cv2.rectangle(img, (x0, y0), (x1, y1), col, 1, cv2.LINE_AA)
                    cv2.putText(img, f"{i + 1}?", (x0 + 2, y0 - 4), FONT, 0.5, col, 1, cv2.LINE_AA)
            cv2.putText(img, f"{c}   {f / 29.97:4.1f} s", (12, 30), FONT, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            mp = base.copy()
            # drone: trail, view wedge, marker
            dm = np.arange(ns) <= at
            cv2.polylines(mp, [px(drone[dm]).round().astype(np.int32).reshape(-1, 1, 2)], False, (170, 170, 170), 1, cv2.LINE_AA)
            dp = px(drone[q0])[0]; fov = np.arctan2(0.5 * iw, float(cam["f"])); reach = 60.0
            for side in (-1, 1):
                a = look[q0] + side * fov; e = drone[q0] + reach * np.array([np.sin(a), np.cos(a)])
                cv2.line(mp, tuple(dp.astype(int)), tuple(px(e)[0].astype(int)), (200, 200, 200), 1, cv2.LINE_AA)
            tri = np.array([[0, 9], [-6, -6], [6, -6]], float); ca, sa = np.cos(look[q0]), np.sin(look[q0])
            tri = np.stack([tri[:, 0] * ca + tri[:, 1] * sa, -(- tri[:, 0] * sa + tri[:, 1] * ca)], 1) + dp
            cv2.fillPoly(mp, [tri.round().astype(np.int32)], (25, 25, 25), cv2.LINE_AA)
            cv2.putText(mp, "drone", (int(dp[0]) + 10, int(dp[1]) + 4), FONT, 0.42, INK, 1, cv2.LINE_AA)
            for k, p in buoys:
                m = k <= at
                if m.sum() > 1:
                    cv2.polylines(mp, [px(p[m]).round().astype(np.int32).reshape(-1, 1, 2)], False, (150, 150, 235), 2, cv2.LINE_AA)
                qb = interp(k, p, at)
                if qb is not None:
                    cv2.circle(mp, tuple(px(qb)[0].astype(int)), 8, (30, 30, 220), 2, cv2.LINE_AA)
            for i, (p, kind) in enumerate(tracks):
                col = COL[i % len(COL)]; idx = np.arange(ns); w = (idx <= at) & (idx >= at - trail_n) & (kind >= 0)
                for a0, a1 in zip(idx[w][:-1], idx[w][1:]):
                    if a1 == a0 + 1:
                        p0, p1 = px(p[a0])[0].astype(int), px(p[a1])[0].astype(int)
                        if kind[a0] == KP and kind[a1] == KP:
                            cv2.line(mp, tuple(p0), tuple(p1), col, 2, cv2.LINE_AA)
                        else:
                            cv2.circle(mp, tuple(p1), 2, col, -1, cv2.LINE_AA)
                q = at_dense(p, at)
                if q is not None:
                    qq = tuple(px(q)[0].astype(int)); src = kind[min(int(np.floor(at)), ns - 1)]
                    if src == KP:
                        cv2.circle(mp, qq, 7, col, -1, cv2.LINE_AA); cv2.circle(mp, qq, 7, (255, 255, 255), 1, cv2.LINE_AA)
                    elif src == GUESS:
                        cv2.circle(mp, qq, 7, (255, 255, 255), -1, cv2.LINE_AA); cv2.circle(mp, qq, 7, col, 2, cv2.LINE_AA); cv2.circle(mp, qq, 2, col, -1, cv2.LINE_AA)
                    else:
                        cv2.circle(mp, qq, 7, col, -1, cv2.LINE_AA); cv2.circle(mp, qq, 3, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.putText(mp, str(i + 1) + ("" if src == KP else " box" if src == BOX else " guess" if src == GUESS else " bridged"), (qq[0] + 9, qq[1] - 8), FONT, 0.45, INK, 1, cv2.LINE_AA)
                else:
                    seen = np.nonzero((kind >= 0) & (np.arange(ns) <= at))[0]
                    if len(seen):
                        j = seen[-1]; qq = tuple(px(p[j])[0].astype(int)); cv2.circle(mp, qq, 7, col, 2, cv2.LINE_AA)
                        cv2.putText(mp, f"{i + 1} ({(at - j) * step / 29.97:.0f} s ago)", (qq[0] + 9, qq[1] - 8), FONT, 0.42, INK2, 1, cv2.LINE_AA)
            # settings box
            y = MS - bot + 22
            lines = [f"drone: height {cam['cam_h'][q0] * MAST_M:5.1f} m   tilt {tilt0[q0] - np.degrees(s['tilt'][q0]):5.1f} deg down "
                     f"(solve corr. {-np.degrees(s['tilt'][q0]):+.1f})   focal {float(cam['f']):.0f} px",
                     f"drone position ({drone[q0, 0]:+6.1f}, {drone[q0, 1]:+6.1f}) m   pan corr. {-np.degrees(s['pan'][q0]):+.1f} deg",
                     f"solve: v8 heading x1, tilt correction (stiff), speed prior w={WSP:g}; halves disagree {s['dis'][0]:.1f} deg, {s['dis'][1]:.2f} m/s",
                     "solid = keypoints, dots = box/guess/bridged (guess = low-score box,", "not used in the solve), hollow = last seen, red ring = buoy, grid 30 m"]
            cv2.line(mp, (pad, MS - bot + 4), (MS - pad, MS - bot + 4), GRID, 1)
            for n, ln in enumerate(lines):
                cv2.putText(mp, ln, (pad, y + 20 * n), FONT, 0.4, INK if n < 3 else INK2, 1, cv2.LINE_AA)
            wr.write(np.hstack([img, np.full((FH, 8, 3), 255, np.uint8), mp]))
        wr.release(); cap.release()
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart", out], check=True)
        os.remove(tmp); print(f"RESULT wrote {out} {os.path.getsize(out) / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
