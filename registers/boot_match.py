"""Token matching where optical flow has died (label-free): more same-point pairs over longer gaps and bigger turns.

Flow chained over many frames loses most patches (a turning boat, a flapping sail). For a pair of views of one boat:
  1. the flow matches that survived fix a rough map of view A onto view B (a least-squares affine, mirror allowed);
  2. every other boat patch of A takes its nearest code in B (teacher tokens), kept only when B's nearest code back
     is the same patch (mutual), the cosine is high, and the partner lies within `radius` tokens of where the rough
     map puts it. The gate is loose enough for a sail to move, tight enough to refuse a match on the wrong end.
The result extends the flow matches; flow matches are never changed.   main() grades the new matches on held-out
tracks by hiding half the flow matches and checking them.
usage: boot_match.py --ckpt ../harvest_run/ibot_kp_s00500.pt --kinds ../harvest_run/kinds.npz [--gaps 4,10,20]
"""
import argparse
import torch


def token_xy(g: int, device: str | torch.device = "cpu") -> torch.Tensor:
    """(g*g, 2) float (x, y) grid coordinates of row-major tokens."""
    i = torch.arange(g*g, device=device); return torch.stack([(i % g).float(), (i//g).float()], 1)


def fit_affine(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Least-squares (3, 2) matrix M with [src, 1] @ M ~ dst."""
    X = torch.cat([src, torch.ones(len(src), 1, device=src.device)], 1)
    return torch.linalg.lstsq(X, dst).solution


def boot_matches(ta: torch.Tensor, tb: torch.Tensor, mt: torch.Tensor, g: int, allow_a: torch.Tensor | None = None, allow_b: torch.Tensor | None = None,
                 radius: float = 4.0, min_cos: float = 0.6, min_anchor: int = 12, gb: int | None = None) -> torch.Tensor:
    """ta (T, D) unit teacher tokens of view A on its g x g grid; tb unit tokens of view B on a gb x gb grid (gb = g
    unless given; gb = 2g for half-patch targets); mt (T,) long = flow partner in B of each A token, or -1.
    Returns (T,) long: mt with -1 entries filled by gated mutual-nearest matches where one exists (else still -1).
    `radius` is in A's token units whatever gb is."""
    gb = gb or g; out = mt.clone(); anc = mt >= 0
    if int(anc.sum()) < min_anchor: return out
    xy = token_xy(g, ta.device); xyb = token_xy(gb, ta.device)*(g/gb)
    M = fit_affine(xy[anc], xyb[mt[anc]]); pred = torch.cat([xy, torch.ones(len(xy), 1, device=xy.device)], 1) @ M
    sim = ta.float() @ tb.float().T
    if allow_b is not None: sim = sim.masked_fill(~allow_b[None, :], -2.0)
    best, nn_ab = sim.max(1); sim_ba = sim if allow_a is None else sim.masked_fill(~allow_a[:, None], -2.0); nn_ba = sim_ba.argmax(0)
    ok = (~anc) & (nn_ba[nn_ab] == torch.arange(len(ta), device=ta.device)) & (best >= min_cos) & ((xyb[nn_ab] - pred).norm(dim=1) <= radius)
    if allow_a is not None: ok = ok & allow_a
    taken = torch.zeros(len(tb), dtype=torch.bool, device=ta.device); taken[mt[anc]] = True; ok = ok & ~taken[nn_ab]     # never steal a flow partner
    out[ok] = nn_ab[ok]
    return out

def main() -> None:
    import numpy as np
    import pose_distill as pd
    from long_align import R, G, toks, chain, jitter, heldout_tracks
    from learn_mask import boat_prob
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--kinds", required=True); ap.add_argument("--src", default=f"{pd.H}/big")
    ap.add_argument("--gaps", default="4,10,20"); ap.add_argument("--pairs", type=int, default=120); ap.add_argument("--radius", type=float, default=4.0); ap.add_argument("--min-cos", type=float, default=0.6)
    a = ap.parse_args(); z = np.load(a.kinds); w = torch.from_numpy(z["w"]).cuda(); b = torch.from_numpy(z["b"]).cuda(); m = pd.load_backbone(a.ckpt); stock = pd.load_backbone("stock")
    tracks = heldout_tracks(a.src, 0.12); cell = R/G; c = (np.arange(G) + 0.5)*cell; qx, qy = np.meshgrid(c, c); grid = np.stack([qx.ravel(), qy.ravel()], 1)
    print(f"{len(tracks)} held-out tracks; per pair of views: flow = patches flow followed | new = extra matches where flow died | right = share of HIDDEN flow matches recovered within 2 tokens (of those given a match) | found = share of hidden given a match")
    for gp in [int(v) for v in a.gaps.split(",")]:
        rng = np.random.default_rng(gp); cand = [(ti, s) for ti, (cr, _, _) in enumerate(tracks) for s in range(len(cr) - gp)]; rng.shuffle(cand); nf = nn_ = hit = got = hid = npairs = 0
        for ti, s in cand:
            cr = tracks[ti][0]; pb, alive = chain(list(cr[s:s + gp + 1]), grid); B, pbj = jitter(cr[s + gp], pb, rng); alive = alive & (pbj >= 0).all(1) & (pbj < R).all(1)
            with torch.no_grad():
                f = toks(m, np.stack([cr[s], B])); fg = boat_prob(toks(stock, np.stack([cr[s], B])), w, b) > 0.5
            tgt = torch.from_numpy((np.clip(pbj[:, 1]//cell, 0, G - 1)*G + np.clip(pbj[:, 0]//cell, 0, G - 1)).astype(np.int64)).cuda(); al = torch.from_numpy(alive).cuda() & fg[0]
            if int(al.sum()) < 24: continue
            hide = al & (torch.rand(len(al), device="cuda", generator=torch.Generator("cuda").manual_seed(ti*131 + s)) < 0.5); mt = torch.where(al & ~hide, tgt, torch.full_like(tgt, -1))
            out = boot_matches(f[0], f[1], mt, G, fg[0], fg[1], a.radius, a.min_cos); new = (out >= 0) & (mt < 0); xy = token_xy(G, "cuda")
            h = new & hide; d = (xy[out[h]] - xy[tgt[h]]).norm(dim=1); hit += int((d <= 2).sum()); got += int(h.sum()); hid += int(hide.sum())
            nf += int(al.sum()); nn_ += int((new & ~al).sum()); npairs += 1
            if npairs >= a.pairs: break
        print(f"  gap {gp*0.5:4.1f} s  pairs {npairs:3d}  flow {nf/max(npairs, 1):5.0f}  new {nn_/max(npairs, 1):5.0f}  right {hit/max(got, 1):.3f}  found {got/max(hid, 1):.2f}", flush=True)


if __name__ == "__main__":
    main()
