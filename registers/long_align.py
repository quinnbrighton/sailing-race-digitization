"""Does a patch keep its code as the boat turns? Held-out long tracks, label-free.

For two crops of the same tracked boat `gap` samples apart (0.5 s each), optical flow chained through the frames in
between (forward-backward checked at every hop) says where each patch of A went in B. The second crop is then shifted,
rescaled and maybe mirrored, so "same place in the picture" is useless. Score = share of followed patches whose
nearest code among B's patches lies within `tol` px of where flow says it went.
Only the last --holdout fraction of each video's segments is used: the fine-tune never saw those stretches.
usage: long_align.py --backbone stock --backbone a.pt --backbone b.pt [--gaps 1,4,10,20]
"""
import argparse, glob, os
import numpy as np, cv2, torch, torch.nn.functional as F
import pose_distill as pd
from big_harvest import load_shard
from build_big_set import split_segments

R = 224; RES = 448; G = RES//14


def chain(crops: list, pts: np.ndarray, fb_tol: float = 2.0) -> tuple:
    """Follow pts (N,2 xy in crop px) from crops[0] to crops[-1] by DIS flow hop by hop. Returns (pts, alive)."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); p = pts.astype(np.float32).copy(); alive = np.ones(len(p), bool)
    gray = [cv2.cvtColor(np.ascontiguousarray(c), cv2.COLOR_BGR2GRAY) for c in crops]
    def samp(f: np.ndarray, q: np.ndarray) -> np.ndarray: return cv2.remap(f, q[:, 0].reshape(1, -1), q[:, 1].reshape(1, -1), cv2.INTER_LINEAR)[0]
    for a, b in zip(gray[:-1], gray[1:]):
        fw = dis.calc(a, b, None); bw = dis.calc(b, a, None); q = p + samp(fw, p); back = q + samp(bw, q)
        alive &= (np.linalg.norm(back - p, axis=1) <= fb_tol) & (q[:, 0] >= 0) & (q[:, 0] < R) & (q[:, 1] >= 0) & (q[:, 1] < R); p = q
    return p, alive


def jitter(img: np.ndarray, pts: np.ndarray, rng: np.random.Generator) -> tuple:
    """Random similarity (scale 0.7-1, shift, mirror) of crop B and of its points."""
    s = rng.uniform(0.7, 1.0); tx, ty = rng.uniform(-0.2, 0.2, 2)*R; A = np.array([[s, 0, R/2*(1 - s) + tx], [0, s, R/2*(1 - s) + ty]], np.float32)
    out = cv2.warpAffine(img, A, (R, R), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); q = pts*s + A[:, 2]
    if rng.random() < 0.5: out = out[:, ::-1]; q = q.copy(); q[:, 0] = R - q[:, 0]
    return np.ascontiguousarray(out), q


@torch.no_grad()
def toks(m: torch.nn.Module, x: np.ndarray) -> torch.Tensor:
    xr = np.stack([cv2.resize(b, (RES, RES), interpolation=cv2.INTER_CUBIC) for b in x])
    t = torch.from_numpy(np.ascontiguousarray(xr[..., ::-1])).cuda().permute(0, 3, 1, 2).float()/255.0
    mean = torch.tensor(pd._MEAN, device="cuda").view(1, 3, 1, 1); std = torch.tensor(pd._STD, device="cuda").view(1, 3, 1, 1)
    with torch.autocast("cuda", dtype=torch.float16): f = m.forward_features((t - mean)/std)["x_norm_patchtokens"]
    return F.normalize(f.float(), dim=-1)


def hit_rate(fa: torch.Tensor, fb: torch.Tensor, pa: np.ndarray, pb: np.ndarray, tol: float = 14.0) -> tuple:
    """fa, fb (G*G, d). pa: query points in A (crop px), pb: where they truly are in B. Returns (hits, n)."""
    cell = R/G; ia = np.clip((pa[:, 1]//cell).astype(int), 0, G - 1)*G + np.clip((pa[:, 0]//cell).astype(int), 0, G - 1)
    best = (fa[torch.from_numpy(ia).cuda()] @ fb.T).argmax(1).cpu().numpy(); bx = (best % G + 0.5)*cell; by = (best//G + 0.5)*cell
    return int((np.hypot(bx - pb[:, 0], by - pb[:, 1]) <= tol).sum()), len(pa)


def heldout_tracks(src: str, holdout: float) -> list:
    """[(crops array, sample indices)] for every held-out track with >= 6 crops."""
    out = []
    for name in sorted(os.listdir(src)):
        files = sorted(glob.glob(f"{src}/{name}/seg_*.npz")); segs = [int(np.load(f)["keys"][0, 0]) for f in files if len(np.load(f)["keys"])]
        held = split_segments(segs, holdout)
        for f in files:
            k = np.load(f)["keys"]
            if not len(k) or int(k[0, 0]) not in held: continue
            crops, keys, box, _ = load_shard(f); ok = (box[:, 3] - box[:, 1]) >= 1.2*(box[:, 2] - box[:, 0])
            for t in np.unique(keys[ok, 2]):
                i = np.nonzero(ok & (keys[:, 2] == t))[0]; i = i[np.argsort(keys[i, 1])]
                if len(i) >= 6: out.append((crops[i], keys[i, 1], name))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--backbone", action="append", required=True); ap.add_argument("--src", default=f"{pd.H}/big")
    ap.add_argument("--gaps", default="1,4,10,20"); ap.add_argument("--pairs", type=int, default=250); ap.add_argument("--holdout", type=float, default=0.12)
    a = ap.parse_args(); tracks = heldout_tracks(a.src, a.holdout); gaps = [int(g) for g in a.gaps.split(",")]
    print(f"{len(tracks)} held-out tracks, {sum(len(t[0]) for t in tracks)} crops")
    c = (np.arange(16) + 0.5)*(R/16); qx, qy = np.meshgrid(c, c); grid = np.stack([qx.ravel(), qy.ravel()], 1); grid = grid[(np.abs(grid - R/2) < R*0.36).all(1)]   # central region = the boat
    jobs = {}
    for g in gaps:                                                    # the same pairs, flows and jitters for every backbone
        rng = np.random.default_rng(g); cand = [(ti, s) for ti, (cr, sm, _) in enumerate(tracks) for s in range(len(cr) - g)]; rng.shuffle(cand); js = []
        for ti, s in cand:
            cr = tracks[ti][0]; pb, alive = chain(list(cr[s:s + g + 1]), grid)
            if alive.sum() < 12: continue
            B, pbj = jitter(cr[s + g], pb[alive], rng); inside = (pbj >= 0).all(1) & (pbj < R).all(1)
            if inside.sum() < 12: continue
            js.append((cr[s], B, grid[alive][inside], pbj[inside], pb[alive][inside]))
            if len(js) >= a.pairs: break
        jobs[g] = js
    print(f"{'backbone':24s} " + "  ".join(f"{g*0.5:4.1f} s" for g in gaps) + "    (share of followed patches found again, B shifted/scaled/mirrored)")
    pos = []
    for g in gaps: h = sum(int((np.hypot(*(j[2] - j[3]).T) <= 14).sum()) for j in jobs[g]); n = sum(len(j[2]) for j in jobs[g]); pos.append(h/max(n, 1))
    print(f"{'same place in the picture':24s} " + "  ".join(f"{v:6.3f}" for v in pos)); print(f"{'pairs / patches per pair':24s} " + "  ".join(f"{len(jobs[g]):3d}/{np.mean([len(j[2]) for j in jobs[g]]) if jobs[g] else 0:3.0f}" for g in gaps))
    for bb in a.backbone:
        m = pd.load_backbone(bb); res = []
        for g in gaps:
            H = N = 0
            for A_, B_, pa, pbj, _ in jobs[g]:
                f = toks(m, np.stack([A_, B_])); h, n = hit_rate(f[0], f[1], pa, pbj); H += h; N += n
            res.append(H/max(N, 1))
        print(f"{os.path.basename(bb):24s} " + "  ".join(f"{v:6.3f}" for v in res), flush=True)


if __name__ == "__main__":
    main()
