"""Consistent visual pairs: can appearance alone say where a patch of the boat went, without optical flow?

For two crops A, B of one tracked boat, a patch of A and a patch of B form a PAIR when each is the other's nearest
code (mutual), and the match survives a detour through a third crop C between them (A -> C -> B lands on the same
spot). Flow is used here only to GRADE the pairs: where flow survives, does the pair agree with it; and how many
pairs sit where flow died. An "apart event" is two patches that touch in A whose partners in B are >= --far cells
apart: the evidence the push-apart loss needs. A wrong match looks exactly like an apart event, so events are graded
against flow too. B is shifted and rescaled, so "same place in the picture" does not help.
usage: visual_pairs.py --backbone stock --backbone a.pt [--gaps 4,10,20] [--pairs 120] [--pic out.jpg]
"""
import argparse, os
import numpy as np, cv2, torch
import pose_distill as pd
from long_align import chain, toks, heldout_tracks, R, G

CELL = R/G


def nearest(fa: torch.Tensor, fb: torch.Tensor) -> torch.Tensor:
    """Index of the most similar row of fb for every row of fa (rows are unit vectors)."""
    return (fa @ fb.T).argmax(1)


def cell_dist(i: torch.Tensor, j: torch.Tensor, g: int) -> torch.Tensor:
    """Distance in cells between row-major grid indices i and j."""
    return torch.hypot((i//g - j//g).float(), (i % g - j % g).float())


def mutual_pairs(fa: torch.Tensor, fb: torch.Tensor, g: int, slack: float = 1.5) -> tuple:
    """(ia, ib): patches of A whose nearest patch in B points back to within `slack` cells of where it started."""
    ab = nearest(fa, fb); back = nearest(fb, fa)[ab]; ia = torch.arange(len(fa), device=fa.device)
    ok = cell_dist(back, ia, g) <= slack
    return ia[ok], ab[ok]


def cycle_keep(fa: torch.Tensor, fb: torch.Tensor, fc: torch.Tensor, ia: torch.Tensor, ib: torch.Tensor, g: int,
               slack: float = 1.5) -> torch.Tensor:
    """Bool per pair: going A -> C -> B by nearest code lands within `slack` cells of the direct partner."""
    via = nearest(fc[nearest(fa[ia], fc)], fb)
    return cell_dist(via, ib, g) <= slack


def apart_events(ia: torch.Tensor, ib: torch.Tensor, g: int, far: float = 5.0) -> tuple:
    """Index pairs (p, q) into the pair list: patches touching in A (<= 1.5 cells) whose partners are >= far apart."""
    if len(ia) < 2: z = torch.zeros(0, dtype=torch.long, device=ia.device); return z, z
    p, q = torch.triu_indices(len(ia), len(ia), 1, device=ia.device)
    ok = (cell_dist(ia[p], ia[q], g) <= 1.5) & (cell_dist(ib[p], ib[q], g) >= far)
    return p[ok], q[ok]


def shift_scale(img: np.ndarray, pts: np.ndarray, rng: np.random.Generator) -> tuple:
    """Random scale 0.7-1 and shift of crop B and of its points (no mirror: numerals must stay readable)."""
    s = rng.uniform(0.7, 1.0); tx, ty = rng.uniform(-0.2, 0.2, 2)*R; A = np.array([[s, 0, R/2*(1 - s) + tx], [0, s, R/2*(1 - s) + ty]], np.float32)
    return cv2.warpAffine(img, A, (R, R), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), pts*s + A[:, 2]


def centres(idx: np.ndarray) -> np.ndarray:
    """Crop-pixel centres (x, y) of row-major grid indices."""
    return np.stack([(idx % G + 0.5)*CELL, (idx//G + 0.5)*CELL], 1)


def make_jobs(tracks: list, gap: int, n: int) -> list:
    """[(A, C, B, flow destination of every patch centre in B, flow alive)] for n crop pairs `gap` samples apart."""
    rng = np.random.default_rng(100 + gap); cand = [(ti, s) for ti, t in enumerate(tracks) for s in range(len(t[0]) - gap)]; rng.shuffle(cand)
    grid = centres(np.arange(G*G)); jobs = []
    for ti, s in cand[:n]:
        cr = tracks[ti][0]; pb, alive = chain(list(cr[s:s + gap + 1]), grid); B, pbj = shift_scale(cr[s + gap], pb, rng)
        alive = alive & (pbj >= 0).all(1) & (pbj < R).all(1); jobs.append((cr[s], cr[s + gap//2], B, pbj, alive))
    return jobs


def draw(A: np.ndarray, B: np.ndarray, ia: np.ndarray, ib: np.ndarray, ev: tuple, z: int = 3) -> np.ndarray:
    """A and B side by side; a dot per pair coloured by where it sits in A; apart events ringed white."""
    a = cv2.resize(A, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC); b = cv2.resize(B, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
    pa, pb = centres(ia)*z, centres(ib)*z; hot = set(ev[0].tolist()) | set(ev[1].tolist())
    for k in range(len(ia)):
        hsv = np.uint8([[[int(170*(pa[k, 1]/(R*z))), 255, 255 if (ia[k] % G) % 2 else 200]]]); hsv[0, 0, 1] = int(120 + 135*pa[k, 0]/(R*z))
        c = tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
        for im, p in ((a, pa[k]), (b, pb[k])):
            cv2.circle(im, (int(p[0]), int(p[1])), 6, c, -1, cv2.LINE_AA)
            if k in hot: cv2.circle(im, (int(p[0]), int(p[1])), 9, (255, 255, 255), 2, cv2.LINE_AA)
    return np.hstack([a, np.full((R*z, 8, 3), 255, np.uint8), b])


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--backbone", action="append", required=True); ap.add_argument("--src", default=f"{pd.H}/big")
    ap.add_argument("--gaps", default="4,10,20"); ap.add_argument("--pairs", type=int, default=120); ap.add_argument("--far", type=float, default=5.0)
    ap.add_argument("--holdout", type=float, default=0.12); ap.add_argument("--pic", default=""); ap.add_argument("--pic-rows", type=int, default=6)
    a = ap.parse_args(); tracks = heldout_tracks(a.src, a.holdout); gaps = [int(g) for g in a.gaps.split(",")]
    print(f"{len(tracks)} held-out tracks; grid {G}x{G}, one cell = {CELL:.0f} px of the 224 crop; far = {a.far} cells")
    jobs = {g: make_jobs(tracks, g, a.pairs) for g in gaps}
    c = centres(np.arange(G*G)); boat = torch.from_numpy((np.abs(c - R/2) < R*0.36).all(1)).cuda()
    print("per crop pair -> pairs: matched patches | agree: share within 2 cells of flow (where flow lived) | new: share of pairs where flow died")
    print("              -> ev: apart events from pairs | ev ok: share flow confirms (>= far/2) | flow ev: apart events flow alone gives")
    for bb in a.backbone:
        m = pd.load_backbone(bb); rows = []
        for g in gaps:
            S = dict(n=0, agree=0, lived=0, new=0, ev=0, evok=0, evlived=0, fev=0)
            for ji, (A, C, B, pbj, alive) in enumerate(jobs[g]):
                f = toks(m, np.stack([A, C, B])); ia, ib = mutual_pairs(f[0], f[2], G); k = boat[ia]; ia, ib = ia[k], ib[k]
                k = cycle_keep(f[0], f[2], f[1], ia, ib, G); ia, ib = ia[k], ib[k]; p, q = apart_events(ia, ib, G, a.far)
                ian, ibn = ia.cpu().numpy(), ib.cpu().numpy(); lv = alive[ian]; err = np.hypot(*(centres(ibn) - pbj[ian]).T)/CELL
                S["n"] += len(ian); S["lived"] += int(lv.sum()); S["agree"] += int((err[lv] <= 2).sum()); S["new"] += int((~lv).sum())
                pn, qn = p.cpu().numpy(), q.cpu().numpy(); both = lv[pn] & lv[qn]; fd = np.hypot(*(pbj[ian[pn]] - pbj[ian[qn]]).T)/CELL
                S["ev"] += len(pn); S["evlived"] += int(both.sum()); S["evok"] += int((fd[both] >= a.far/2).sum())
                fa_ = torch.from_numpy(np.nonzero(alive & boat.cpu().numpy())[0]).cuda()                       # flow's own apart events
                fb_ = torch.from_numpy(np.clip(pbj[fa_.cpu().numpy()]//CELL, 0, G - 1).astype(np.int64)).cuda(); fb_ = fb_[:, 1]*G + fb_[:, 0]
                S["fev"] += len(apart_events(fa_, fb_, G, a.far)[0])
                if a.pic and g == gaps[-1] and ji < a.pic_rows: rows.append(draw(A, B, ian, ibn, (pn, qn)))
            n = max(len(jobs[g]), 1)                                     # no track longer than this gap -> a row of zeros, not a crash
            print(f"{os.path.basename(bb):22s} {g*0.5:4.1f} s  pairs {S['n']/n:5.0f}  agree {S['agree']/max(S['lived'], 1):.3f}  new {S['new']/max(S['n'], 1):.3f}"
                  f"   ev {S['ev']/n:6.1f}  ev ok {S['evok']/max(S['evlived'], 1):.3f} (of {S['evlived']})  flow ev {S['fev']/n:6.1f}", flush=True)
        if rows:
            out = a.pic.replace(".jpg", f"_{os.path.basename(bb).replace('.pt', '')}.jpg"); cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]); print("wrote", out)


if __name__ == "__main__":
    main()
