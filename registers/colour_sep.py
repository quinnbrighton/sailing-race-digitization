"""Colour push-apart (label-free, no attention involved): two neighbouring patches whose OWN pixels look different
must not share a code.

patch_lab        mean CIE-Lab colour of every 14 px patch of a view: a description of the patch that looks at nothing
                 but the patch itself.
colour_sep_loss  hinge on neighbouring token pairs: cosine(z_i, z_j) <= 1 - gap * min(1, dE_ij / full), where dE is
                 the Lab distance of the two patches. Pairs that look alike (dE below `floor`) get NO term: same colour
                 does not mean same part (jib, main and hull are all white), so this only ever pushes.
Returns (loss, share of pairs active).   main() draws where the signal fires and how often the codes ignore it.
"""
import argparse
import torch
import torch.nn.functional as F


def rgb_to_lab(x: torch.Tensor) -> torch.Tensor:
    """(B,3,H,W) sRGB in 0..1 -> (B,3,H,W) CIE-Lab (D65)."""
    c = torch.where(x > 0.04045, ((x.clamp(min=0) + 0.055)/1.055)**2.4, x/12.92)
    M = torch.tensor([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]], device=x.device, dtype=x.dtype)
    xyz = torch.einsum("ij,bjhw->bihw", M, c)/torch.tensor([0.95047, 1.0, 1.08883], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    f = torch.where(xyz > 0.008856, xyz.clamp(min=1e-8)**(1/3), 7.787*xyz + 16/116)
    return torch.stack([116*f[:, 1] - 16, 500*(f[:, 0] - f[:, 1]), 200*(f[:, 1] - f[:, 2])], 1)


def patch_lab(rgb: torch.Tensor, patch: int = 14) -> torch.Tensor:
    """(B,3,H,W) sRGB 0..1 -> (B, T, 3) mean Lab per patch, row-major."""
    with torch.autocast("cuda", enabled=False): return F.avg_pool2d(rgb_to_lab(rgb.float()), patch).flatten(2).transpose(1, 2)   # Lab in full precision even inside the trainer's half-precision block


def colour_sep_loss(zs: torch.Tensor, lab: torch.Tensor, pairs: tuple, keep: torch.Tensor | None = None,
                    floor: float = 6.0, full: float = 30.0, gap: float = 0.5) -> tuple:
    """zs (B,T,D) student tokens, lab (B,T,3), pairs = (i, j) token index tensors, keep (B,T) bool. (loss, active share)."""
    i, j = pairs; z = F.normalize(zs.float(), dim=-1); cos = (z[:, i]*z[:, j]).sum(-1); dE = (lab[:, i] - lab[:, j]).norm(dim=-1)
    ok = dE >= floor
    if keep is not None: ok = ok & keep[:, i] & keep[:, j]
    if not ok.any(): return zs.sum()*0, 0.0
    over = F.relu(cos - (1 - gap*(dE/full).clamp(max=1)))[ok]
    return over.mean(), float((over > 0).float().mean())


def main() -> None:
    import os
    import numpy as np, cv2
    import pose_distill as pd
    from long_align import G, toks
    from learn_mask import tracks_of, boat_prob
    from kind_eval import up
    from eval_sheet import pick
    from sep_loss import neighbour_pairs
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", action="append", required=True); ap.add_argument("--kinds", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--src", default=f"{pd.H}/big"); ap.add_argument("--per", type=int, default=8); ap.add_argument("--floor", type=float, default=6.0)
    a = ap.parse_args(); z = np.load(a.kinds); w = torch.from_numpy(z["w"]).cuda(); b = torch.from_numpy(z["b"]).cuda(); stock = pd.load_backbone("stock"); crops = []
    pi, pj = neighbour_pairs(G, ((0, 1), (1, 0)), device="cuda")
    with torch.no_grad():
        for name in sorted(os.listdir(a.src)): crops += [c for _, c in pick(tracks_of(a.src, 0.12, True, 12, only=name), stock, w, b, a.per)]
        big = np.stack([up(c) for c in crops]); rgb = torch.from_numpy(np.ascontiguousarray(big[..., ::-1])).cuda().permute(0, 3, 1, 2).float()/255
        lab = patch_lab(rgb); dE = (lab[:, pi] - lab[:, pj]).norm(dim=-1); fg = boat_prob(toks(stock, np.stack(crops)), w, b) > 0.5; both = fg[:, pi] & fg[:, pj]
        print(f"{len(crops)} clean held-out boats; neighbouring boat-patch pairs: {int(both.sum())}; colour difference dE median {float(dE[both].median()):.1f}, share >= {a.floor:.0f}: {float((dE[both] >= a.floor).float().mean()):.2f}, share >= 30: {float((dE[both] >= 30).float().mean()):.2f}")
        for path in a.ckpt:
            t = toks(pd.load_backbone(path), np.stack(crops)); cos = (t[:, pi]*t[:, pj]).sum(-1); x = dE[both]; y = 1 - cos[both]
            r = float(torch.corrcoef(torch.stack([x, y]))[0, 1]); loss, act = colour_sep_loss(t, lab, (pi, pj), fg, a.floor)
            print(f"  {path.split('/')[-1]:24s} correlation of colour difference with code difference {r:.2f}; pairs that look different but break the hinge {act:.2f}; cosine of look-different pairs {float(cos[both & (dE >= 30)].mean()):.2f}, of look-alike pairs {float(cos[both & (dE < a.floor)].mean()):.2f}")
        tiles = []
        for n in range(0, len(crops), a.per):                                # first two boats of each video
            for q in (n, n + 1):
                img = big[q].copy(); d = dE[q].cpu().numpy(); ii = pi.cpu().numpy(); jj = pj.cpu().numpy(); ok = both[q].cpu().numpy()
                for e in np.nonzero(ok & (d >= a.floor))[0]:
                    y0, x0 = divmod(int(ii[e]), G); y1, x1 = divmod(int(jj[e]), G); s = min(1.0, d[e]/30); col = (0, int(255*(1 - s)), 255)
                    if y0 == y1: cv2.line(img, (x1*14, y0*14), (x1*14, y0*14 + 14), col, 2)
                    else: cv2.line(img, (x0*14, y1*14), (x0*14 + 14, y1*14), col, 2)
                tiles.append(img)
    cv2.imwrite(a.out, cv2.resize(np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:10])]), None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90]); print("wrote", a.out)


if __name__ == "__main__":
    main()
