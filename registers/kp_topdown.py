"""Top-down boat tracks from one camera, with mast height as the ruler.
python kp_topdown.py MEASUREMENTS.npz OUT.png [OUT.mp4] [focal_px]     (measurements from kp_topdown_extract.py)

Units are mast heights (every boat is assumed to carry the same mast). Steps:
  1. each detection: fit the learned keypoint layout -> mast height in pixels, waterline point, mast lean
  2. horizon row: mast height falls to zero there (straight-line fit of mast height against waterline row)
  3. focal length: masts are vertical, so off-centre masts lean towards a point below the frame; with the horizon this
     fixes the focal length (or pass it on the command line)
  4. camera height per frame: the height that makes the predicted mast length match the measured one
  5. boat position: waterline pixel -> ray -> water plane
  6. camera motion between samples from background flow on the water plane (pan, sideways, forward), integrated
"""
from __future__ import annotations

import os
import sys

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402

MAST_M = 6.0  # assumed mast height in metres, only used for the metre labels
COLORS = ["#e8871f", "#257de0", "#1fa97a", "#d6336c", "#7b5cd6", "#8a8a2b", "#444444", "#00a3b4", "#b5651d", "#5a7d2a", "#c2409f", "#2f4b7c", "#ff7c43", "#3d9970", "#85144b", "#6f6f6f"]
KP_DIR = "../harvest_run/kp128"
MIN_TRACK = int(os.environ.get("MIN_TRACK", "60"))  # samples: shorter track fragments are not drawn
SMOOTH_CAM = int(__import__("os").environ.get("SMOOTH_CAM", 41))  # samples; longer than a wave period


def fit_layout(med: np.ndarray, pts: np.ndarray, seen: np.ndarray | None = None) -> tuple[float, float, np.ndarray, np.ndarray, int]:
    """Similarity fit (mirror allowed) of the layout to one detection: mast px, facing, mast foot, mast head, points used.
    Only keypoints flagged as seen are fitted, and ones that land far from the fitted structure (on a neighbouring boat,
    or hidden) are dropped and the fit repeated, so a partly covered boat is still placed from the part that shows."""
    use = np.ones(len(med), bool) if seen is None or seen.sum() < 6 else seen.copy()
    for _ in range(3):
        mx, my = med[use].mean(0), pts[use].mean(0)
        u, s, vt = np.linalg.svd((med[use] - mx).T @ (pts[use] - my))
        rot = u @ vt
        sc = s.sum() / ((med[use] - mx) ** 2).sum()
        res = np.linalg.norm((med - mx) @ rot * sc + my - pts, axis=1)
        new = use & (res < 0.08 * sc)
        if new.sum() < 6 or new.sum() == use.sum():
            break
        use = new
    foot = (np.array([0.0, 1.0]) - mx) @ rot * sc + my
    head = (np.array([0.0, 0.0]) - mx) @ rot * sc + my
    return float(sc), float(np.sign(np.linalg.det(rot))), foot, head, int(use.sum())


def running_median(k: np.ndarray, v: np.ndarray, ok: np.ndarray, at: np.ndarray, half: int = 10) -> np.ndarray:
    """Median of v over the trusted samples within `half` samples of each requested sample (nan where there are none)."""
    out = np.full(len(at), np.nan)
    for i, a in enumerate(at):
        m = ok & (np.abs(k - a) <= half)
        if m.sum() >= 3:
            out[i] = np.median(v[m])
    return out


def to_ground(x: np.ndarray, y: np.ndarray, f: float, y0: float, cam_h: np.ndarray | float, cx: float, cy: float) -> tuple[np.ndarray, np.ndarray]:
    """Pixel -> point on the water plane, camera frame (X right, Z forward), for a camera cam_h above the water."""
    th = np.arctan2(cy - y0, f)
    fwd = f * np.cos(th) - (y - cy) * np.sin(th)
    down = f * np.sin(th) + (y - cy) * np.cos(th)
    t = cam_h / np.maximum(down, 1e-6)
    return t * (x - cx), t * fwd


def to_pixel(gx: np.ndarray, gz: np.ndarray, up: np.ndarray | float, f: float, y0: float, cam_h: np.ndarray | float, cx: float, cy: float) -> tuple[np.ndarray, np.ndarray]:
    """Point at height `up` above the water (camera frame) -> pixel."""
    th = np.arctan2(cy - y0, f)
    down = cam_h - up
    zc = gz * np.cos(th) + down * np.sin(th)
    yc = -gz * np.sin(th) + down * np.cos(th)
    zc = np.where(zc > 1e-6, zc, np.nan)
    return cx + f * gx / zc, cy + f * yc / zc


def camera_height(x: np.ndarray, y: np.ndarray, mast_px: np.ndarray, f: float, y0: float, cx: float, cy: float) -> np.ndarray:
    """Camera height (in masts) at which a one-mast pole standing at each waterline pixel has the measured length."""
    h = np.full(len(x), 3.0)
    for _ in range(6):
        gx, gz = to_ground(x, y, f, y0, h, cx, cy)
        tx, ty = to_pixel(gx, gz, 1.0, f, y0, h, cx, cy)
        h = h * np.hypot(tx - x, ty - y) / mast_px
    return h


def huber_lstsq(a: np.ndarray, b: np.ndarray, delta: float = 0.5, iters: int = 6) -> np.ndarray:
    """Least squares with Huber weights (flow outliers: waves, wakes, the score graphic)."""
    w = np.ones(len(b))
    sol = np.zeros(a.shape[1])
    for _ in range(iters):
        sol = np.linalg.lstsq(a * w[:, None], b * w, rcond=None)[0]
        r = np.abs(a @ sol - b)
        w = np.sqrt(np.where(r < delta, 1.0, delta / np.maximum(r, 1e-9)))
    return sol


def far_field(flow: np.ndarray, ns: int, y0: np.ndarray) -> np.ndarray | None:
    """Per sample: median (dx, dy) of features above the horizon (skyline: too far away to show camera travel).
    None when the horizon is out of frame or there are too few such features."""
    out = np.zeros((ns, 2))
    far = flow[:, 2] < y0[flow[:, 0].astype(int)] - 8
    missing = 0
    for k in range(1, ns):
        m = far & (flow[:, 0] == k)
        if m.sum() < 25:
            missing += 1  # skyline briefly out of frame: assume no pan or tilt on that step
            continue
        out[k] = np.median(flow[m, 3:5] - flow[m, 1:3], 0)
    return None if missing > 0.2 * ns else out


def camera_steps(flow: np.ndarray, ns: int, f: float, y0: np.ndarray, cam_h: np.ndarray, cx: float, far: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Per sample: (pan in radians, sideways shift, forward shift) of the camera since the previous sample, in masts.
    Water-plane features: dx = -f*pan - tx*r/C + tz*(x-cx)*r/(f*C), dy = tz*r^2/(f*C) + tilt, with r = row - horizon.
    With a skyline in view, pan and tilt come from it and only the two shifts are fitted to the water."""
    steps = np.zeros((ns, 3))
    for k in range(1, ns):
        m = flow[:, 0] == k
        p0, d = flow[m, 1:3], flow[m, 3:5] - flow[m, 1:3]
        keep = (p0[:, 1] > y0[k] + 40) & (np.abs(d).max(1) > 0.03) & (np.abs(d).max(1) < 8)  # water only; drop the static graphic
        if keep.sum() < 60:
            continue
        r, xo, c = p0[keep, 1] - y0[k], p0[keep, 0] - cx, cam_h[k]
        n = int(keep.sum())
        a = np.zeros((2 * n, 4))
        a[:n, 0], a[:n, 1], a[:n, 2] = -f, -r / c, xo * r / (f * c)
        a[n:, 2], a[n:, 3] = r * r / (f * c), 1.0
        b = np.concatenate([d[keep, 0], d[keep, 1]])
        if far is None:
            steps[k] = huber_lstsq(a, b)[:3]
        else:
            b[:n] -= far[k, 0]
            b[n:] -= far[k, 1]
            steps[k] = [-far[k, 0] / f, *huber_lstsq(a[:, 1:3], b)]
    raw = steps.copy()
    steps[:, 1], steps[:, 2] = smooth(steps[:, 1], SMOOTH_CAM), smooth(steps[:, 2], SMOOTH_CAM)  # water texture surges with each wave; the drone does not
    return steps, raw


def integrate(steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Camera heading and position in the frame of sample 0."""
    psi = np.cumsum(steps[:, 0])
    pos = np.zeros((len(steps), 2))
    for k in range(1, len(steps)):
        c, s = np.cos(psi[k]), np.sin(psi[k])
        pos[k] = pos[k - 1] + np.array([c * steps[k, 1] + s * steps[k, 2], -s * steps[k, 1] + c * steps[k, 2]])
    return psi, pos


def cam_to_world(gx: np.ndarray, gz: np.ndarray, psi: np.ndarray | float, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c, s = np.cos(psi), np.sin(psi)
    return pos[..., 0] + c * gx + s * gz, pos[..., 1] - s * gx + c * gz


def world_to_cam(wx: np.ndarray, wz: np.ndarray, psi: float, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c, s = np.cos(psi), np.sin(psi)
    dx, dz = wx - pos[0], wz - pos[1]
    return c * dx - s * dz, s * dx + c * dz


def smooth(v: np.ndarray, win: int = 11) -> np.ndarray:
    return savgol_filter(v, win, 2) if len(v) >= win else v


def main() -> None:
    src, out = sys.argv[1], sys.argv[2]
    out_mp4 = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None
    f_arg = float(sys.argv[4]) if len(sys.argv) > 4 else None
    z = np.load(src)
    kpd = torch.load(f"{KP_DIR}/kp.pt", weights_only=False)
    med, edges = kpd["med"], kpd["edges"]
    video, s0, step, ns = str(z["video"]), int(z["s0"]), int(z["step"]), int(z["ns"])
    cap = cv2.VideoCapture(video)
    wpx, hpx, fps = cap.get(3), cap.get(4), cap.get(5)
    cx, cy = wpx / 2, hpx / 2
    samp = ((z["frame"] - s0) // step).astype(int)
    tid, kp, box = z["track"], z["kp"], z["box"]
    seen = z["agree"] > 0.5
    frac = seen.mean(1)
    strict = (frac >= 0.8) & (z["pres"] < 0.5)  # the earlier rule: also threw out every crop with a second boat in it

    fits = [fit_layout(med, p, sn) for p, sn in zip(kp, seen)]
    mast = np.array([q[0] for q in fits])
    face = np.array([q[1] for q in fits])
    foot = np.array([q[2] for q in fits])
    head = np.array([q[3] for q in fits])
    nfit = np.array([q[4] for q in fits])
    # tier 1: most keypoints agree with the image (a second boat in the crop no longer disqualifies it)
    # tier 2: fewer agree, but the fit matches what the same boat looked like within 2 s (mast height) and its box (foot)
    good = frac >= 0.8
    bh = box[:, 3] - box[:, 1]
    for t in np.unique(tid):
        ix = np.where(tid == t)[0]
        prior = running_median(samp[ix], mast[ix], good[ix], samp[ix])
        ratio = running_median(samp[ix], mast[ix] / bh[ix], good[ix], samp[ix], half=10**6)
        prior = np.where(np.isfinite(prior), prior, ratio * bh[ix])  # no trusted neighbour in time: fall back on box height
        inside = (foot[ix, 0] > box[ix, 0] - 0.15 * bh[ix]) & (foot[ix, 0] < box[ix, 2] + 0.15 * bh[ix]) & (np.abs(foot[ix, 1] - box[ix, 3]) < 0.2 * bh[ix])
        loose = ~good[ix] & (nfit[ix] >= 12) & (np.abs(mast[ix] / prior - 1) < 0.10) & inside
        good[ix[loose]] = True
    tier2 = good & (frac < 0.8)
    # detections the decoder is unsure about: fall back to the box (bottom centre, shifted by the usual offset)
    off = np.median(foot[good] - np.stack([0.5 * (box[good, 0] + box[good, 2]), box[good, 3]], 1) , 0) / np.median(box[good, 3] - box[good, 1])
    box_foot = np.stack([0.5 * (box[:, 0] + box[:, 2]), box[:, 3]], 1) + off * (box[:, 3] - box[:, 1])[:, None]
    wl = np.where(good[:, None], foot, box_foot)

    keep_tracks = [int(t) for t in np.unique(tid) if (tid == t).sum() >= min(0.65 * ns, MIN_TRACK) and good[tid == t].mean() >= 0.5]
    print(f"{len(keep_tracks)} boat tracks of at least {min(0.65 * ns, MIN_TRACK) * step / fps:.0f} s kept, out of {len(np.unique(tid))} track fragments")
    use = good & np.isin(tid, keep_tracks)

    # 2. horizon
    k1, k0 = np.polyfit(foot[use, 1], mast[use], 1)
    y0 = -k0 / k1
    r2 = np.corrcoef(foot[use, 1], mast[use])[0, 1] ** 2
    print(f"horizon row {y0:.0f} of {hpx:.0f} (mast height vs waterline row: straight line explains {r2:.0%}, {use.sum()} detections)")
    y0_base = np.full(ns, y0)
    long_clip = ns > 200
    if long_clip:
        # long clip: the camera tilts and climbs, so one line for the whole clip is wrong. The skyline at the top of the
        # frame gives the tilt from sample to sample; one starting horizon row is then fitted to all boats at once,
        # with the slope (camera height) free to change every 10 s.
        far0 = far_field(z["flow"], ns, np.full(ns, 68.0))
        if far0 is None:  # skyline lower in the frame than that first guess: use the horizon the boats give
            far0 = far_field(z["flow"], ns, np.full(ns, y0))
        if far0 is not None:
            cum = np.cumsum(far0[:, 1])
            # only boats followed for 30 s or more and fully inside the frame (the race itself; passing boats of other
            # fleets and boats cut by the frame edge pull an ordinary fit a long way), scored by the median miss
            counts = {int(t): int((tid == t).sum()) for t in np.unique(tid)}
            inside = (box[:, 0] > 4) & (box[:, 2] < wpx - 4) & (box[:, 1] > 4) & (box[:, 3] < hpx - 4)
            sel = use & inside & np.array([counts[int(t)] >= 150 for t in tid])
            yy = foot[sel, 1] - cum[samp[sel]]
            wnd = samp[sel] // 50
            best = (np.inf, y0)
            for cand in np.arange(-60.0, 220.0, 2.0):
                res = np.zeros(int(sel.sum()))
                for w in np.unique(wnd):
                    m = wnd == w
                    a = (mast[sel][m] * (yy[m] - cand)).sum() / ((yy[m] - cand) ** 2).sum()
                    res[m] = mast[sel][m] - a * (yy[m] - cand)
                score = float(np.median(np.abs(res)))
                if score < best[0]:
                    best = (score, float(cand))
            y0_base = best[1] + cum
            y0 = float(np.median(y0_base))
            print(f"long clip: skyline tilt moves the horizon over {np.ptp(cum):.0f} px; starting horizon row fitted to all boats {best[1]:.0f}; horizon row from {y0_base.min():.0f} to {y0_base.max():.0f} (median miss {best[0]:.1f} px of mast height, {int(sel.sum())} detections)")

    # 3. focal length from mast lean
    lean = (head[:, 0] - foot[:, 0]) / (foot[:, 1] - head[:, 1])
    ymid = 0.5 * (foot[:, 1] + head[:, 1])

    def focal(ix: np.ndarray) -> float:
        sl = np.polyfit(foot[ix, 0] - cx, lean[ix], 1)[0]
        return float(np.sqrt((cy - y0) * (1 / sl + np.median(ymid[ix]) - cy))) if sl > 0 else float("nan")

    ui = np.where(use)[0]
    rng = np.random.default_rng(0)
    blocks = [ui[(tid[ui] == t) & (samp[ui] // 25 == b)] for t in keep_tracks for b in range(ns // 25 + 1)]
    blocks = [b for b in blocks if len(b)]
    boot = np.array([focal(np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])) for _ in range(400)])
    f_lean = focal(ui)
    lo, hi = np.nanquantile(boot, [0.16, 0.84])
    fov = lambda q: np.degrees(2 * np.arctan(cx / q))  # noqa: E731
    print(f"focal length from mast lean: {f_lean:.0f} px (68% range {lo:.0f} to {hi:.0f}; {np.isnan(boot).mean():.0%} of resamples gave no answer) = {fov(f_lean):.0f} deg wide view")
    f = f_arg if f_arg else f_lean
    if not np.isfinite(f):
        raise SystemExit("no focal length from mast lean; pass one on the command line")
    print(f"using focal length {f:.0f} px ({fov(f):.0f} deg wide), camera looking {np.degrees(np.arctan2(cy - y0, f)):.1f} deg below level")

    # 4. camera height per sample (masts)
    ch = camera_height(foot[:, 0], foot[:, 1] - (y0_base[samp] - y0), mast, f, y0, cx, cy)  # first pass with one horizon row; redone below once the horizon per sample is known
    ch_s = np.array([np.median(ch[use & (np.abs(samp - k) <= 5)]) if (use & (np.abs(samp - k) <= 5)).sum() >= 3 else np.nan for k in range(ns)])
    ch_s = np.interp(np.arange(ns), np.where(np.isfinite(ch_s))[0], ch_s[np.isfinite(ch_s)])
    ch_s = smooth(ch_s, 21)
    resid = ch[use] / ch_s[samp[use]] - 1
    print(f"camera height {np.median(ch_s):.2f} masts ({ch_s.min():.2f} to {ch_s.max():.2f}) = {np.median(ch_s) * MAST_M:.0f} m at {MAST_M:.0f} m; single-boat scatter around it {np.median(np.abs(resid)):.1%}")
    for t in keep_tracks:
        m = use & (tid == t)
        if m.sum():
            print(f"  boat {keep_tracks.index(t) + 1}: mast height {np.median(ch[m] / ch_s[samp[m]]) - 1:+.1%} from the fleet (negative = shorter mast or heeled); frames with a usable keypoint fit {good[tid == t].mean():.0%} (old rule {strict[tid == t].mean():.0%}; {tier2[tid == t].sum()} accepted on the track prior, {(~good[tid == t]).sum()} still dropped)")

    # 6. camera motion
    far = far_field(z["flow"], ns, y0_base)
    cum = np.zeros(ns) if far is None else np.cumsum(far[:, 1])
    tilt = np.zeros(ns) if long_clip else cum - cum.mean()  # long clip: the tilt is already in y0_base
    y0_t = y0_base + tilt  # horizon row per sample
    print("pan and tilt from the skyline" if far is not None else "no skyline in view: pan fitted to the water together with the shifts", f"(horizon row moves {np.ptp(tilt):.1f} px)")
    ch = camera_height(foot[:, 0], foot[:, 1] - (y0_t[samp] - y0), mast, f, y0, cx, cy)
    ch_s = np.array([np.median(ch[use & (np.abs(samp - k) <= 5)]) if (use & (np.abs(samp - k) <= 5)).sum() >= 3 else np.nan for k in range(ns)])
    ch_s = smooth(np.interp(np.arange(ns), np.where(np.isfinite(ch_s))[0], ch_s[np.isfinite(ch_s)]), 21)
    print(f"camera height with the per-sample horizon: {np.median(ch_s):.2f} masts ({ch_s.min():.2f} to {ch_s.max():.2f})")
    steps, steps_raw = camera_steps(z["flow"], ns, f, y0_t, ch_s, cx, far)
    override = __import__("os").environ.get("CAM_STEPS")
    if override:  # camera travel worked out elsewhere (kp_water_flow.py: shoreline for sideways, across-crest flow for forward)
        steps = np.load(override)["steps"]
        print("camera travel taken from", override)
    psi, cpos = integrate(steps)
    tsec = np.arange(ns) * step / fps
    print(f"camera over {tsec[-1]:.0f} s: pans {np.degrees(psi[-1]):+.1f} deg, moves {cpos[-1, 0]:+.1f} masts sideways and {cpos[-1, 1]:+.1f} forward ({np.hypot(*cpos[-1]) * MAST_M / tsec[-1]:.1f} m/s)")

    # 5. boats on the water, world frame = camera frame of the first sample
    tracks: dict[int, dict[str, np.ndarray]] = {}
    for t in keep_tracks:
        ix = np.where(tid == t)[0]
        ix = ix[np.argsort(samp[ix])]
        k = samp[ix]
        gx, gz = to_ground(wl[ix, 0], wl[ix, 1], f, y0_t[k], ch_s[k], cx, cy)
        raw = np.stack(cam_to_world(gx, gz, psi[k], cpos[k]), 1)
        nopan = np.stack([gx, gz], 1)
        w = np.stack([smooth(raw[:, 0], 21), smooth(raw[:, 1], 21)], 1)  # 4 s: the waterline row bobs with the boat, and the shallow view magnifies it in depth
        tracks[t] = {"k": k, "w": w, "raw": raw, "cam": nopan, "ix": ix}
        sp = np.hypot(*np.diff(w, axis=0).T) / np.diff(tsec[k])
        jit = np.median(np.hypot(*(raw - w).T))
        print(f"  boat {keep_tracks.index(t) + 1}: {np.hypot(*(w[-1] - w[0])):.1f} masts start to end, median speed {np.median(sp):.2f} masts/s = {np.median(sp) * MAST_M:.1f} m/s, position jitter {jit:.2f} masts, range {np.hypot(*(w - cpos[k]).T).mean() * MAST_M:.0f} m")

    hp = lambda v: v - savgol_filter(v, 41, 2)  # noqa: E731
    wig_c = np.median([np.hypot(hp(tracks[t]["cam"][:, 0]), hp(tracks[t]["cam"][:, 1])).std() for t in keep_tracks if len(tracks[t]["k"]) >= 41])
    wig_w = np.median([np.hypot(hp(tracks[t]["raw"][:, 0]), hp(tracks[t]["raw"][:, 1])).std() for t in keep_tracks if len(tracks[t]["k"]) >= 41])
    print(f"fast wobble of the tracks (faster than 8 s): {wig_c:.2f} masts before the camera correction, {wig_w:.2f} after")
    # how much the camera correction matters, and facing vs travel in the top-down frame
    for t in keep_tracks:
        tr = tracks[t]
        d_w = tr["w"][-1] - tr["w"][0]
        d_c = tr["cam"][-1] - tr["cam"][0]
        tr["shift"] = d_w - d_c
    print(f"camera correction changes start-to-end displacement by a median of {np.median([np.hypot(*tracks[t]['shift']) for t in keep_tracks]):.1f} masts per boat")
    agree = []
    for t in keep_tracks:
        tr = tracks[t]
        k, w = tr["k"], tr["w"]
        v = np.gradient(w, tsec[k], axis=0)
        los = w - cpos[k]
        lat = (v[:, 0] * los[:, 1] - v[:, 1] * los[:, 0]) / np.hypot(*los.T)  # travel to the camera's right (masts/s)
        fc = face[tr["ix"]]
        m = good[tr["ix"]] & (np.abs(lat) > 0.1)
        agree.append(np.sign(lat[m]) == fc[m])
    agree = np.concatenate(agree)
    a = agree.mean() if len(agree) else float("nan")
    print(f"facing vs sideways travel in the top-down frame: same sign on {a:.0%} of {len(agree)} samples (50% = unrelated; the layout's left/right sign is arbitrary, so far from 50% either way = related)")

    det = np.concatenate([tracks[t]["ix"] for t in keep_tracks])
    np.savez(out.rsplit(".", 1)[0] + "_camera.npz", f=f, y0=y0_t, cam_h=ch_s, steps=steps, steps_raw=steps_raw, psi=psi, pos=cpos, tsec=tsec, far=far if far is not None else np.zeros((0, 2)), cx=cx, cy=cy)
    np.savez(out.rsplit(".", 1)[0] + "_tracks.npz", det=det, boat=np.concatenate([np.full(len(tracks[t]["ix"]), n + 1) for n, t in enumerate(keep_tracks)]),
             world=np.concatenate([tracks[t]["w"] for t in keep_tracks]), raw=np.concatenate([tracks[t]["raw"] for t in keep_tracks]), sample=samp[det], good=good[det], facing=face[det], tsec=tsec[samp[det]])
    render(z, tracks, keep_tracks, kp, box, good, samp, tid, edges, foot, head, f, y0_t, ch_s, psi, cpos, tsec, cx, cy, out, out_mp4, fov(f))


def draw_frame(img: np.ndarray, k: int, z_tracks: dict, keep: list[int], kp: np.ndarray, box: np.ndarray, good: np.ndarray, edges: np.ndarray, foot: np.ndarray, head: np.ndarray,
               f: float, y0: np.ndarray, ch: np.ndarray, psi: np.ndarray, cpos: np.ndarray, cx: float, cy: float, grid: tuple[np.ndarray, np.ndarray], spacing: float) -> np.ndarray:
    """Video frame with the world grid (fixed to the water), keypoints, mast line and trail of each boat."""
    img = img.copy()
    over = img.copy()
    gxs, gzs = grid
    lines = [(np.full(60, a), np.linspace(gzs[0], gzs[-1], 60)) for a in gxs] + [(np.linspace(gxs[0], gxs[-1], 60), np.full(60, b)) for b in gzs]
    for lx, lz in lines:
        ccx, ccz = world_to_cam(lx, lz, psi[k], cpos[k])
        px, py = to_pixel(ccx, np.where(ccz > 2, ccz, np.nan), 0.0, f, y0[k], ch[k], cx, cy)
        pts = np.stack([px, py], 1)
        for a, b in zip(pts[:-1], pts[1:]):
            if np.isfinite(a).all() and np.isfinite(b).all() and max(abs(a[0]), abs(b[0])) < 4000 and min(a[1], b[1]) > y0[k]:
                cv2.line(over, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (255, 255, 255), 2, cv2.LINE_AA)
    img = cv2.addWeighted(over, 0.5, img, 0.5, 0)
    for n, t in enumerate(keep):
        tr = z_tracks[t]
        col = tuple(int(COLORS[n % len(COLORS)][i:i + 2], 16) for i in (5, 3, 1))
        past = tr["k"] <= k
        if past.sum() >= 2:  # trail: past world positions drawn on the water in this frame
            ccx, ccz = world_to_cam(tr["w"][past, 0], tr["w"][past, 1], psi[k], cpos[k])
            px, py = to_pixel(ccx, ccz, 0.0, f, y0[k], ch[k], cx, cy)
            pts = np.stack([px, py], 1)
            pts = pts[np.isfinite(pts).all(1)]
            cv2.polylines(img, [pts.astype(np.int32)], False, col, 2, cv2.LINE_AA)
        j = np.where(tr["k"] == k)[0]
        if not len(j):
            continue
        i = tr["ix"][j[0]]
        if good[i]:
            for a, b in edges:
                cv2.line(img, tuple(int(v) for v in kp[i, a]), tuple(int(v) for v in kp[i, b]), (255, 255, 255), 1, cv2.LINE_AA)
            for p in kp[i]:
                cv2.circle(img, (int(p[0]), int(p[1])), 2, col, -1, cv2.LINE_AA)
            cv2.line(img, tuple(int(v) for v in foot[i]), tuple(int(v) for v in head[i]), col, 2, cv2.LINE_AA)
        else:
            b = box[i].astype(int)
            cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), col, 1, cv2.LINE_AA)
        b = box[i].astype(int)
        cv2.putText(img, str(n + 1), (b[0] - 4, b[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, str(n + 1), (b[0] - 4, b[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
    return img


def draw_map(ax: plt.Axes, k: int, tracks: dict, keep: list[int], cpos: np.ndarray, psi: np.ndarray, half_fov: float, lim: tuple[float, float, float, float], spacing: float, marks: list[int]) -> None:
    """Top-down map up to sample k. Axes in masts; grid spacing matches the grid drawn on the video frame."""
    ax.set_facecolor("#f4f7fa")
    ax.set_xticks(np.arange(np.ceil(lim[0] / spacing) * spacing, lim[1] + 1e-6, spacing))
    ax.set_yticks(np.arange(np.ceil(lim[2] / spacing) * spacing, lim[3] + 1e-6, spacing))
    ax.grid(color="#d5dde5", lw=0.7)
    ax.plot(cpos[:k + 1, 0], cpos[:k + 1, 1], color="#333333", lw=1.2)
    for sgn in (-1, 1):
        a = psi[k] + sgn * half_fov
        ax.plot([cpos[k, 0], cpos[k, 0] + 400 * np.sin(a)], [cpos[k, 1], cpos[k, 1] + 400 * np.cos(a)], color="#999999", lw=0.7, ls="--")
    ax.scatter(*cpos[k], marker="s", s=28, color="#333333", zorder=5)
    ax.annotate("camera", cpos[k], xytext=(6, -3), textcoords="offset points", fontsize=7, color="#333333")
    for n, t in enumerate(keep):
        tr = tracks[t]
        col = COLORS[n % len(COLORS)]
        m = tr["k"] <= k
        if not m.any():
            continue
        w = tr["w"][m]
        ax.plot(w[:, 0], w[:, 1], color=col, lw=1.8)
        for mk in marks:
            j = np.where(tr["k"] == mk)[0]
            if len(j) and mk <= k:
                ax.scatter(*tr["w"][j[0]], s=14, color="white", edgecolors=col, linewidths=1.2, zorder=4)
        if len(w) >= 6:
            d = w[-1] - w[-6]
            if np.hypot(*d) > 1e-3:
                d = d / np.hypot(*d) * spacing * 0.22
                ax.annotate("", xy=w[-1] + d, xytext=w[-1], arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.6})
        ax.scatter(*w[-1], s=42, color=col, zorder=6, edgecolors="white", linewidths=0.8)
        ax.annotate(str(n + 1), w[-1], xytext=(5, 5), textcoords="offset points", fontsize=8, color=col, fontweight="bold")
    ax.set_xlim(lim[0], lim[1])
    ax.set_ylim(lim[2], lim[3])
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6.5)
    ax.set_xlabel(f"across the first view (mast heights; grid squares are {spacing:.0f} masts = {spacing * MAST_M:.0f} m at a {MAST_M:.0f} m mast)", fontsize=7)
    ax.set_ylabel("away from the first camera position (mast heights)", fontsize=7)


def render(z: np.lib.npyio.NpzFile, tracks: dict, keep: list[int], kp: np.ndarray, box: np.ndarray, good: np.ndarray, samp: np.ndarray, tid: np.ndarray, edges: np.ndarray, foot: np.ndarray, head: np.ndarray,
           f: float, y0: np.ndarray, ch: np.ndarray, psi: np.ndarray, cpos: np.ndarray, tsec: np.ndarray, cx: float, cy: float, out: str, out_mp4: str | None, fov_deg: float) -> None:
    video, s0, step, ns = str(z["video"]), int(z["s0"]), int(z["step"]), int(z["ns"])
    allw = np.concatenate([tracks[t]["w"] for t in keep] + [cpos])
    spacing = 5.0
    pad = 3.0
    lim = (allw[:, 0].min() - pad, allw[:, 0].max() + pad, min(allw[:, 1].min(), 0) - pad, allw[:, 1].max() + pad)
    boats = np.concatenate([tracks[t]["w"] for t in keep])
    gxs = np.arange(np.floor((boats[:, 0].min() - 15) / spacing) * spacing, boats[:, 0].max() + 15 + 1e-6, spacing)
    gzs = np.arange(np.floor((boats[:, 1].min() - 10) / spacing) * spacing, boats[:, 1].max() + 30 + 1e-6, spacing)
    cap = cv2.VideoCapture(video)

    def frame(k: int) -> np.ndarray:
        cap.set(cv2.CAP_PROP_POS_FRAMES, s0 + k * step)
        ok, img = cap.read()
        if not ok:
            raise RuntimeError(f"cannot read frame {s0 + k * step}")
        return draw_frame(img, k, tracks, keep, kp, box, good, edges, foot, head, f, y0, ch, psi, cpos, cx, cy, (gxs, gzs), spacing)

    marks = [0, ns // 3, 2 * ns // 3, ns - 1]
    fig = plt.figure(figsize=(17, 6.6), dpi=140)
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 0.42, 0.42], wspace=0.05, hspace=0.12)
    for i, k in enumerate(marks):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        ax.imshow(frame(k)[..., ::-1])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{tsec[k]:.0f} s", fontsize=8, loc="left", fontweight="bold")
    ax = fig.add_subplot(gs[:, 2:])
    draw_map(ax, ns - 1, tracks, keep, cpos, psi, np.radians(fov_deg / 2), lim, spacing, marks)
    ax.set_title(f"Top-down view over {tsec[-1]:.0f} s (open circles = the four frames on the left; arrow = direction at the end)", fontsize=8, loc="left", fontweight="bold")
    fig.suptitle("Boats placed on the water from one camera: mast height is the ruler, the white grid is fixed to the water and is the same grid as on the map", fontsize=9.5, x=0.125, ha="left", y=0.955)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)

    if out_mp4:
        tmp = out_mp4 + ".raw.mp4"
        vw = None
        for k in range(ns):
            fig = plt.figure(figsize=(7.2, 7.2), dpi=100)
            ax = fig.add_axes([0.11, 0.09, 0.86, 0.86])
            draw_map(ax, k, tracks, keep, cpos, psi, np.radians(fov_deg / 2), lim, spacing, [])
            ax.set_title(f"top-down, {tsec[k]:.1f} s", fontsize=9, loc="left", fontweight="bold")
            fig.canvas.draw()
            mp = np.asarray(fig.canvas.buffer_rgba())[..., 2::-1]
            plt.close(fig)
            fr = frame(k)
            fr = cv2.resize(fr, (int(fr.shape[1] * 720 / fr.shape[0]), 720))
            mp = cv2.resize(mp, (720, 720))
            both = np.ascontiguousarray(np.hstack([fr, mp]))
            if vw is None:
                vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 30.0 / step * 1.0, (both.shape[1], both.shape[0]))
            vw.write(both)
        vw.release()
        import os
        import subprocess
        rc = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out_mp4]).returncode
        if rc == 0:
            os.remove(tmp)
        else:
            os.replace(tmp, out_mp4)
        print("wrote", out_mp4)


if __name__ == "__main__":
    main()
