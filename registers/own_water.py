"""Own-pixels water test (label-free): move the boat mask's edge to where the patches stop LOOKING like water.

The boat mask comes from the frozen stock model, whose token for a patch has looked at the whole crop, so plain water
next to the hull gets called boat (a ring 1-2 patches wide), and sometimes a thin part of the boat is missed.
Here every patch is described by nothing but its own pixels: mean Lab colour and brightness texture of the 14 px
patch. The open water of the SAME view (patches at least `far` tokens from the mask) gives the reference mean and
spread; d = RMS z-score of a patch against it. Then, `rounds` times:
  shrink   a mask patch on the mask's edge with d <  t_in   looks like water  -> open water
  grow     a water patch touching the mask   with d >  t_out  does not look like water -> boat
Only patches next to the current edge can change, so other boats and buoys elsewhere in the crop stay water and the
inside of the boat is never eroded. Views with too little reference water are left unchanged.
usage (picture): own_water.py --kinds ../harvest_run/kinds.npz --out p.jpg [--src DIR]
"""
import argparse
import torch
import torch.nn.functional as F
from colour_sep import rgb_to_lab


def patch_feats(rgb: torch.Tensor, patch: int = 14) -> torch.Tensor:
    """(B,3,H,W) sRGB 0..1 -> (B, T, 4): mean L, a, b and the standard deviation of L inside each patch."""
    with torch.autocast("cuda", enabled=False):
        lab = rgb_to_lab(rgb.float()); m = F.avg_pool2d(lab, patch); v = (F.avg_pool2d(lab[:, :1]**2, patch) - m[:, :1]**2).clamp(min=0).sqrt()
        return torch.cat([m, v], 1).flatten(2).transpose(1, 2)


def _grow(m: torch.Tensor, r: int) -> torch.Tensor:
    """(B,g,g) bool dilated by r tokens (square)."""
    return F.max_pool2d(m[:, None].float(), 2*r + 1, 1, r)[:, 0] > 0


def water_distance(feats: torch.Tensor, mask: torch.Tensor, g: int, far: int = 3, min_ref: int = 30,
                   floor: tuple = (2.0, 1.5, 1.5, 1.0)) -> tuple:
    """RMS z-score of every patch against this view's open water. feats (B,T,F), mask (B,T) bool = boat.
    Returns (d (B,T), valid (B,) bool = the view had at least min_ref reference patches)."""
    ref = ~_grow(mask.view(-1, g, g), far).flatten(1); n = ref.sum(1); w = ref.float()[..., None]
    mu = (feats*w).sum(1)/n.clamp(min=1)[:, None]; var = (((feats - mu[:, None])**2)*w).sum(1)/n.clamp(min=1)[:, None]
    sd = torch.maximum(var.sqrt(), torch.tensor(floor, device=feats.device, dtype=feats.dtype))
    return (((feats - mu[:, None])/sd[:, None])**2).mean(-1).sqrt(), n >= min_ref


def refine_mask(mask: torch.Tensor, d: torch.Tensor, valid: torch.Tensor, g: int, t_in: float = 2.0, t_out: float = 4.0, rounds: int = 2,
                t_hole: float = 0.0) -> torch.Tensor:
    """mask (B,T) bool, d (B,T), valid (B,). Returns the refined (B,T) bool mask (see the module docstring).
    t_hole > 0 also sends ANY mask patch with d < t_hole to water, wherever it is: water seen through a gap in the
    rig (between jib and main, under the boom) is water, not sail. Stricter than t_in because nothing anchors it to the edge."""
    m = mask.view(-1, g, g).clone(); dd = d.view(-1, g, g); ok = valid[:, None, None]
    for _ in range(rounds):
        edge_in = m & _grow(~m, 1); edge_out = ~m & _grow(m, 1)
        m = (m & ~(edge_in & (dd < t_in) & ok)) | (edge_out & (dd > t_out) & ok)
    if t_hole > 0: m = m & ~((dd < t_hole) & ok)
    return m.flatten(1)


def refine_fine(mask: torch.Tensor, rgb: torch.Tensor, g: int, t_in: float = 2.0, t_out: float = 4.0, rounds: int = 2, t_hole: float = 0.0,
                patch: int = 14, need: int = 3) -> tuple:
    """The same test on HALF-patch blocks (3.5 px of the crop): thin gaps and the true edge are found at twice the
    resolution. mask (B,T) bool on the g x g token grid, rgb (B,3,g*patch,g*patch). Returns (fine mask (B, 2g*2g) bool
    on the half-patch grid, token mask (B,T) bool). A token counts as WATER when at least `need` of its 4 blocks are water."""
    B = len(mask); up2 = mask.view(B, g, g).repeat_interleave(2, 1).repeat_interleave(2, 2).flatten(1); g2 = 2*g
    d, valid = water_distance(patch_feats(rgb, patch//2), up2, g2, far=6, min_ref=120)
    fine = refine_mask(up2, d, valid, g2, t_in, t_out, 2*rounds, t_hole)
    water_blocks = F.avg_pool2d((~fine).view(B, 1, g2, g2).float(), 2)[:, 0]*4                          # 0..4 water blocks per token
    return fine, (water_blocks < need - 0.5).flatten(1)


def kinds_own(stock_tokens: torch.Tensor, w: torch.Tensor, b: torch.Tensor, C: torch.Tensor, rgb: torch.Tensor, g: int,
              thr: float = 0.5, t_in: float = 2.0, t_out: float = 4.0, rounds: int = 2, t_hole: float = 0.0, fine: bool = False) -> torch.Tensor:
    """kind_loss.kinds_of with the mask edge moved by the own-pixels test. (B,T) long; len(C) = open water."""
    z = F.normalize(stock_tokens.float(), dim=-1); k = (z @ C.T).argmax(-1); mask = torch.sigmoid(z @ w + b) > thr
    if fine: keep = refine_fine(mask, rgb, g, t_in, t_out, rounds, t_hole)[1]
    else: d, valid = water_distance(patch_feats(rgb), mask, g); keep = refine_mask(mask, d, valid, g, t_in, t_out, rounds, t_hole)
    k[~keep] = len(C)
    return k


def main() -> None:
    import os
    import numpy as np, cv2
    import pose_distill as pd
    from long_align import G, toks
    from learn_mask import tracks_of, boat_prob
    from kind_eval import up
    from eval_sheet import pick
    ap = argparse.ArgumentParser(); ap.add_argument("--kinds", required=True); ap.add_argument("--out", required=True); ap.add_argument("--src", default=f"{pd.H}/big")
    ap.add_argument("--per", type=int, default=2); ap.add_argument("--random", type=int, default=2, help="random held-out crops per video, besides the clean ones")
    ap.add_argument("--t-in", type=float, default=2.0); ap.add_argument("--t-out", type=float, default=4.0); ap.add_argument("--rounds", type=int, default=2); ap.add_argument("--t-hole", type=float, default=0.0); ap.add_argument("--fine", action="store_true", help="test half-patch (3.5 px) blocks"); ap.add_argument("--stats", type=int, default=60)
    a = ap.parse_args(); z = np.load(a.kinds); w = torch.from_numpy(z["w"]).cuda(); b = torch.from_numpy(z["b"]).cuda(); stock = pd.load_backbone("stock"); rng = np.random.default_rng(5)
    shown, pool = [], []
    with torch.no_grad():
        for name in sorted(os.listdir(a.src)):
            te = tracks_of(a.src, 0.12, True, 12, only=name); shown += [c for _, c in pick(te, stock, w, b, a.per)]
            rnd = [te[i][rng.integers(len(te[i]))] for i in rng.choice(len(te), min(len(te), a.random + a.stats), replace=False)]; shown += rnd[:a.random]; pool += rnd[a.random:]
        crops = shown + pool; S = 448; before = []; after = []; tiles = []; holes = []
        for s in range(0, len(crops), 16):
            cs = crops[s:s + 16]; big = np.stack([up(c) for c in cs]); rgb = torch.from_numpy(np.ascontiguousarray(big[..., ::-1])).cuda().permute(0, 3, 1, 2).float()/255
            m0 = boat_prob(toks(stock, np.stack(cs)), w, b) > 0.5; d, valid = water_distance(patch_feats(rgb), m0, G); m1 = refine_mask(m0, d, valid, G, a.t_in, a.t_out, a.rounds, a.t_hole); mE = refine_mask(m0, d, valid, G, a.t_in, a.t_out, a.rounds)
            if a.fine: f1, m1 = refine_fine(m0, rgb, G, a.t_in, a.t_out, a.rounds, a.t_hole); fE, mE = refine_fine(m0, rgb, G, a.t_in, a.t_out, a.rounds, 0.0)
            holes.append(((fE & ~f1).float().sum(1)/4 if a.fine else (mE & ~m1).float().sum(1)).cpu())
            before.append(m0.cpu()); after.append(m1.cpu())
            for q in range(len(cs)):
                if s + q >= len(shown): continue
                img = big[q].copy(); a0 = m0[q].view(G, G).cpu().numpy(); a1 = m1[q].view(G, G).cpu().numpy()
                if a.fine:                                                        # draw the half-patch result itself
                    f0 = np.kron(a0, np.ones((2, 2), bool)); fa = f1[q].view(2*G, 2*G).cpu().numpy(); fh = (fE[q] & ~f1[q]).view(2*G, 2*G).cpu().numpy()
                    for mm, col in ((f0, (255, 255, 255)), (fa, (0, 255, 0))):
                        cnt = cv2.findContours(cv2.resize(mm.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
                        cv2.drawContours(img, cnt, -1, (0, 0, 0), 3, cv2.LINE_AA); cv2.drawContours(img, cnt, -1, col, 1, cv2.LINE_AA)
                    for y, x in zip(*np.nonzero(fh)): cv2.rectangle(img, (x*7, y*7), (x*7 + 6, y*7 + 6), (255, 0, 255), -1)
                    tiles.append(img); continue
                for mm, col, th in ((a0, (255, 255, 255), 2), (a1, (0, 255, 0), 2)):
                    cnt = cv2.findContours(cv2.resize(mm.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
                    cv2.drawContours(img, cnt, -1, (0, 0, 0), th + 2, cv2.LINE_AA); cv2.drawContours(img, cnt, -1, col, th, cv2.LINE_AA)
                aE = mE[q].view(G, G).cpu().numpy()
                for y, x in zip(*np.nonzero(a0 & ~a1)): cv2.circle(img, (x*14 + 7, y*14 + 7), 3, (255, 140, 0), -1)        # sent to water: blue
                for y, x in zip(*np.nonzero(aE & ~a1)): cv2.rectangle(img, (x*14, y*14), (x*14 + 13, y*14 + 13), (255, 0, 255), 2)   # interior hole sent to water: magenta box
                for y, x in zip(*np.nonzero(a1 & ~a0)): cv2.circle(img, (x*14 + 7, y*14 + 7), 3, (0, 0, 255), -1)          # added to the boat: red
                tiles.append(img)
    B0 = torch.cat(before).float(); B1 = torch.cat(after).float(); n = len(crops)
    print(f"{n} held-out crops: mask covers {float(B0.mean()):.3f} of the crop before, {float(B1.mean()):.3f} after; per crop, {float((B0*(1 - B1)).sum()/n):.1f} patches sent to water, {float((B1*(1 - B0)).sum()/n):.1f} added to the boat; crops changed {float(((B0 != B1).any(1)).float().mean()):.2f}")
    per_row = a.per + a.random; rows = [np.hstack(tiles[i:i + per_row]) for i in range(0, len(tiles) - per_row + 1, per_row)]; half = (len(rows) + 1)//2
    sheet = np.hstack([np.vstack(rows[:half]), np.vstack(rows[half:] + [np.zeros_like(rows[0])]*(half - (len(rows) - half)))]) if len(rows) > 1 else rows[0]
    cv2.imwrite(a.out, cv2.resize(sheet, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90]); print("wrote", a.out); H = torch.cat(holes); print(f"interior holes (t_hole {a.t_hole}): {float(H.mean()):.1f} patches per crop, crops with any {float((H > 0).float().mean()):.2f}")


if __name__ == "__main__":
    main()
