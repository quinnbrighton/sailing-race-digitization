"""long_align.py split by crowding: is a patch found again as often when ANOTHER boat is in the crop? (label-free)

Same test as long_align.py (two crops of one held-out track `gap` samples apart, flow chained between them says where
each patch went, crop B shifted / scaled / mirrored, score = share of patches whose nearest code in B lands within
14 px of where flow put them). Each pair is tagged crowded when another tracked boat's detector box enters crop A's
window in the same frame, and the scores are reported separately for crowded and clear pairs.
usage: crowded_align.py --backbone a.pt --backbone b.pt --src ../harvest_run/big5 [--gaps 1,4,10]
"""
import argparse, glob, os
import numpy as np, torch


def crowded_flags(box: np.ndarray, frame: np.ndarray, min_cover: float = 0.1) -> np.ndarray:
    """(n,) bool per crop of one shard: another box of the same frame covers more than min_cover of this crop's window
    outside this crop's own box (area relative to the box)."""
    out = np.zeros(len(box), bool)
    for i, b in enumerate(box):
        half = 0.5*1.25*max(b[2] - b[0], b[3] - b[1]); cx, cy = 0.5*(b[0] + b[2]), 0.5*(b[1] + b[3]); w = (cx - half, cy - half, cx + half, cy + half); area = (b[2] - b[0])*(b[3] - b[1]); cov = 0.0
        for j in np.nonzero(frame == frame[i])[0]:
            if j == i: continue
            o = box[j]; ix = max(0, min(o[2], w[2]) - max(o[0], w[0])); iy = max(0, min(o[3], w[3]) - max(o[1], w[1])); jx = max(0, min(o[2], b[2]) - max(o[0], b[0])); jy = max(0, min(o[3], b[3]) - max(o[1], b[1])); cov += max(ix*iy - jx*jy, 0)
        out[i] = cov/max(area, 1e-6) > min_cover
    return out


def others_in_window(box: np.ndarray, frame: np.ndarray, r: int = 224) -> list:
    """Per crop of one shard: the other boxes of the same frame in that crop's window coordinates (k, 4)."""
    out = []
    for i, b in enumerate(box):
        half = 0.5*1.25*max(b[2] - b[0], b[3] - b[1]); cx, cy = 0.5*(b[0] + b[2]), 0.5*(b[1] + b[3]); sc = r/(2*half); o = [box[j] for j in np.nonzero(frame == frame[i])[0] if j != i]
        out.append(np.array([[(q[0] - cx)*sc + r/2, (q[1] - cy)*sc + r/2, (q[2] - cx)*sc + r/2, (q[3] - cy)*sc + r/2] for q in o]).reshape(-1, 4))
    return out


def near_any(pts: np.ndarray, boxes: np.ndarray, margin: float) -> np.ndarray:
    """(n,) bool: point within `margin` px of (or inside) any box."""
    if not len(boxes): return np.zeros(len(pts), bool)
    dx = np.maximum(np.maximum(boxes[None, :, 0] - pts[:, None, 0], 0), pts[:, None, 0] - boxes[None, :, 2]); dy = np.maximum(np.maximum(boxes[None, :, 1] - pts[:, None, 1], 0), pts[:, None, 1] - boxes[None, :, 3])
    return (np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) <= margin).any(1)


def main() -> None:
    import pose_distill as pd
    from big_harvest import load_shard
    from build_big_set import split_segments
    from long_align import R, toks, chain, jitter, hit_rate
    ap = argparse.ArgumentParser(); ap.add_argument("--backbone", action="append", required=True); ap.add_argument("--src", default=f"{pd.H}/big"); ap.add_argument("--gaps", default="1,4,10"); ap.add_argument("--pairs", type=int, default=300)
    a = ap.parse_args(); tracks = []
    for name in sorted(os.listdir(a.src)):
        files = sorted(glob.glob(f"{a.src}/{name}/seg_*.npz")); segs = {f: int(np.load(f)["keys"][0, 0]) for f in files if len(np.load(f)["keys"])}; held = split_segments(list(segs.values()), 0.12)
        for f in files:
            if segs.get(f) not in held: continue
            crops, keys, box, fr = load_shard(f); crowd = crowded_flags(box, fr); oth = others_in_window(box, fr); ok = (box[:, 3] - box[:, 1]) >= 1.2*(box[:, 2] - box[:, 0])
            for t in np.unique(keys[ok, 2]):
                i = np.nonzero(ok & (keys[:, 2] == t))[0]; i = i[np.argsort(keys[i, 1])]
                if len(i) >= 6: tracks.append((crops[i], crowd[i], [oth[q] for q in i]))
    print(f"{len(tracks)} held-out tracks; crowded crops (another boat's box in the window): {np.mean(np.concatenate([t[1] for t in tracks])):.2f}")
    c = (np.arange(16) + 0.5)*(R/16); qx, qy = np.meshgrid(c, c); grid = np.stack([qx.ravel(), qy.ravel()], 1); grid = grid[(np.abs(grid - R/2) < R*0.36).all(1)]; jobs = {}
    for g in [int(v) for v in a.gaps.split(",")]:
        rng = np.random.default_rng(g); want = {True: [], False: []}; cand = [(ti, s) for ti, (cr, _, _) in enumerate(tracks) for s in range(len(cr) - g)]; rng.shuffle(cand)
        for ti, s in cand:
            cr, cw, ow = tracks[ti]; k = bool(cw[s])
            if len(want[k]) >= a.pairs: continue
            pb, alive = chain(list(cr[s:s + g + 1]), grid)
            if alive.sum() < 12: continue
            B, pbj = jitter(cr[s + g], pb[alive], rng); inside = (pbj >= 0).all(1) & (pbj < R).all(1)
            if inside.sum() < 12: continue
            near = near_any(grid[alive][inside], ow[s], 10.0) | near_any(pb[alive][inside], ow[s + g], 10.0); want[k].append((cr[s], B, grid[alive][inside], pbj[inside], near))
            if all(len(v) >= a.pairs for v in want.values()): break
        jobs[g] = want
    gaps = list(jobs); print(f"{'backbone':22s} " + "  ".join(f"{g*0.5:4.1f} s clear / crowded [crowded: points far from / near the other boat]" for g in gaps))
    for bb in a.backbone:
        m = pd.load_backbone(bb); cells = []
        for g in gaps:
            sc = {}
            for k in (False, True):
                H = N = Hf = Nf = Hn = Nn = 0
                for A_, B_, pa, pbj, near in jobs[g][k]:
                    with torch.no_grad(): f = toks(m, np.stack([A_, B_]))
                    h, n = hit_rate(f[0], f[1], pa, pbj); H += h; N += n
                    if k and (~near).sum(): h2, n2 = hit_rate(f[0], f[1], pa[~near], pbj[~near]); Hf += h2; Nf += n2
                    if k and near.sum(): h3, n3 = hit_rate(f[0], f[1], pa[near], pbj[near]); Hn += h3; Nn += n3
                sc[k] = H/max(N, 1)
                if k: sc["far"] = Hf/max(Nf, 1); sc["near"] = Hn/max(Nn, 1); sc["share"] = Nn/max(Nn + Nf, 1)
            cells.append(f"   {sc[False]:.3f} / {sc[True]:.3f} [far {sc['far']:.3f}, near {sc['near']:.3f}]")
        print(f"{os.path.basename(bb):22s} " + "".join(cells), flush=True)


if __name__ == "__main__":
    main()
