"""Score and draw a kind-aware checkpoint (ibot_boats.py --kinds ...) on HELD-OUT tracks.

The snapshot carries the backbone plus the two linear heads trained with it (kind_head, off_head). Reported:
  kind agreement   share of patches where the model's own head names the same kind as the frozen stock recipe
                   (per kind too: can the crew and the water be read from the model's codes?)
  NOTE: snapshots hold the EMA teacher, the heads were trained on the student, so both numbers are a lower bound.
  water offset     mean abs error of "where am I relative to the boat", in boat sizes, on open-water patches
Picture: crop | kinds from the stock recipe (the target) | kinds read from the model at 7 px | at 3.5 px (dense).
usage: kind_eval.py --ckpt ../harvest_run/ibot_kind_s00500.pt --kinds ../harvest_run/kinds.npz --pic out.jpg
"""
import argparse
import numpy as np, cv2, torch
import pose_distill as pd
from long_align import R, G, RES
from learn_mask import tracks_of
from kinds import interleave, shifted, paint
from kind_loss import kinds_of, boat_offsets
from own_water import kinds_own

NAMES = ["sailcloth", "(tiny)", "water at hull", "numerals", "sail edge", "deck", "crew", "hull side", "open water"]


@torch.no_grad()
def raw_toks(m: torch.nn.Module, big: np.ndarray) -> torch.Tensor:
    """(N, 448, 448, 3) BGR uint8 -> (N, G*G, D) layer-normed patch tokens, NOT unit-normalised (what the heads were trained on)."""
    t = torch.from_numpy(np.ascontiguousarray(big[..., ::-1])).cuda().permute(0, 3, 1, 2).float()/255.0
    mean = torch.tensor(pd._MEAN, device="cuda").view(1, 3, 1, 1); std = torch.tensor(pd._STD, device="cuda").view(1, 3, 1, 1)
    with torch.autocast("cuda", dtype=torch.float16): f = m.forward_features((t - mean)/std)["x_norm_patchtokens"]
    return f.float()


def up(crop: np.ndarray) -> np.ndarray:
    return cv2.resize(crop, (RES, RES), interpolation=cv2.INTER_CUBIC)


def dense_raw(m: torch.nn.Module, crop: np.ndarray) -> torch.Tensor:
    """(2G*2G, D) raw tokens from four half-patch-shifted passes."""
    big = up(crop); return interleave(raw_toks(m, np.stack([shifted(big, dy, dx) for dy, dx in ((0, 0), (0, 7), (7, 0), (7, 7))])), G)


def to_paint(k: torch.Tensor, water: int) -> np.ndarray:
    k = k.clone(); k[k == water] = -1; return k.cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--kinds", required=True); ap.add_argument("--src", default=f"{pd.H}/big")
    ap.add_argument("--n", type=int, default=300); ap.add_argument("--pic", default=""); ap.add_argument("--shards", type=int, default=12); ap.add_argument("--own-fine", action="store_true"); ap.add_argument("--own-hole", type=float, default=0.0); ap.add_argument("--own-water", action="store_true", help="score against the mask refined by the own-pixels water test")
    a = ap.parse_args(); m = pd.load_backbone(a.ckpt); stock = pd.load_backbone("stock"); ck = torch.load(a.ckpt, map_location="cuda", weights_only=False)
    z = np.load(a.kinds); w = torch.from_numpy(z["w"]).cuda(); b = torch.from_numpy(z["b"]).cuda(); C = torch.from_numpy(z["C"]).cuda(); NK = len(C) + 1; water = NK - 1
    kh = torch.nn.Linear(384, NK).cuda(); kh.load_state_dict(ck["kind_head"]); oh = torch.nn.Linear(384, 2).cuda(); oh.load_state_dict(ck["off_head"])
    te = tracks_of(a.src, 0.12, True, a.shards); rng = np.random.default_rng(7); crops = []
    for _ in range(a.n): cr = te[rng.integers(len(te))]; crops.append(cr[rng.integers(len(cr))])
    hit = torch.zeros(NK); tot = torch.zeros(NK); werr = []; woff = []
    with torch.no_grad():
        for s in range(0, a.n, 20):
            big = np.stack([up(c) for c in crops[s:s + 20]]); rgb = torch.from_numpy(np.ascontiguousarray(big[..., ::-1])).cuda().permute(0, 3, 1, 2).float()/255; tgt = kinds_own(raw_toks(stock, big), w, b, C, rgb, G, t_hole=a.own_hole, fine=a.own_fine) if a.own_water else kinds_of(raw_toks(stock, big), w, b, C); f = raw_toks(m, big); pred = kh(f).argmax(-1)
            for k in range(NK): sel = tgt == k; tot[k] += float(sel.sum()); hit[k] += float((pred[sel] == k).sum())
            off, valid = boat_offsets(tgt, G, water); ok = (tgt == water) & valid[:, None]; werr.append((oh(f)[ok] - off[ok]).abs().mean(-1).cpu()); woff.append(off[ok].cpu())
    print(f"{a.ckpt}: held-out, {a.n} crops")
    print(f"  kind agreement overall {float(hit.sum()/tot.sum()):.3f}; mean over kinds {float((hit/tot.clamp(min=1))[tot > 50].mean()):.3f}")
    for k in range(NK):
        if tot[k] > 50: print(f"    {NAMES[k] if k < len(NAMES) else k:14s} {float(hit[k]/tot[k]):.3f}  ({int(tot[k])} patches)")
    we = torch.cat(werr); wo = torch.cat(woff); blind = float((wo - wo.mean(0)).abs().mean())      # same water tokens, always answering their mean offset
    print(f"  water offset: mean abs error {float(we.mean()):.3f} boat sizes (guessing the average offset would give {blind:.3f})")
    if a.pic:
        cols = []
        with torch.no_grad():
            for c in crops[:8]:
                big = up(c)[None]; tgt = kinds_of(raw_toks(stock, big), w, b, C)[0]; coarse = kh(raw_toks(m, big)).argmax(-1)[0]; dense = kh(dense_raw(m, c)).argmax(-1)
                cols.append(np.vstack([cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), paint(c, to_paint(tgt, water)), paint(c, to_paint(coarse, water)), paint(c, to_paint(dense, water))]))
        cv2.imwrite(a.pic, np.hstack(cols), [cv2.IMWRITE_JPEG_QUALITY, 88]); print("wrote", a.pic)


if __name__ == "__main__":
    main()
