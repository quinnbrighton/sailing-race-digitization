"""Learn a boat mask with no labels, from consistent visual pairs.

A patch of crop A gets one VOTE for every other crop of the same track (shifted and rescaled, so position cannot help)
in which it finds a consistent partner (visual_pairs: mutual nearest code that survives a detour through a third crop).
Boat patches keep finding partners; water does not. Patches with >= --pos votes are "boat", patches with none are "not
boat", the rest are left out. A linear head on FROZEN STOCK tokens is fitted to that, so the trainer (which already
computes stock tokens) and any other script can apply the mask to a single crop.
Trained on tracks from the training part of each video; scored on the held-out part against held-out votes.
usage: learn_mask.py --matcher ../harvest_run/ibot_sep2_s02000.pt --out ../harvest_run/mask_head.npz [--pic p.jpg]
"""
import argparse, glob, os
from track_filter import load_keep
import numpy as np, cv2, torch
import pose_distill as pd
from big_harvest import load_shard
from build_big_set import split_segments
from long_align import toks, R, G
from visual_pairs import mutual_pairs, cycle_keep, shift_scale


def tracks_of(src: str, holdout: float, held: bool, max_shards: int, seed: int = 0, only: str | None = None) -> list:
    """Crop arrays (time-ordered) of tracks with >= 12 crops, from the held-out or the training segments."""
    rng = np.random.default_rng(seed); out = []
    for name in sorted(os.listdir(src)):
        if only is not None and name != only: continue
        files = sorted(glob.glob(f"{src}/{name}/seg_*.npz")); seg = {f: int(np.load(f)["keys"][0, 0]) for f in files if len(np.load(f)["keys"])}
        hs = split_segments(list(seg.values()), holdout); use = [f for f in seg if (seg[f] in hs) == held]; rng.shuffle(use)
        for f in use[:max_shards]:
            crops, keys, box, _ = load_shard(f); ok = ((box[:, 3] - box[:, 1]) >= 1.2*(box[:, 2] - box[:, 0])) & load_keep(f, len(box))
            for t in np.unique(keys[ok, 2]):
                i = np.nonzero(ok & (keys[:, 2] == t))[0]; i = i[np.argsort(keys[i, 1])]
                if len(i) >= 12: out.append(crops[i])
    return out


def votes(fa: torch.Tensor, partners: torch.Tensor, g: int) -> torch.Tensor:
    """fa (T,D) codes of A; partners (K,T,D) codes of K other crops. Returns (T,) number of partners in which each
    patch of A has a consistent pair (the detour goes through the next partner in the list)."""
    v = torch.zeros(len(fa), device=fa.device); K = len(partners)
    for k in range(K):
        ia, ib = mutual_pairs(fa, partners[k], g); keep = cycle_keep(fa, partners[k], partners[(k + 1) % K], ia, ib, g); v[ia[keep]] += 1
    return v


def fit_logistic(X: torch.Tensor, y: torch.Tensor, steps: int = 400, wd: float = 1e-3) -> tuple:
    """Class-balanced logistic regression. X (N,D), y (N,) in {0,1}. Returns (w (D,), b) as tensors."""
    w = torch.zeros(X.shape[1], device=X.device, requires_grad=True); b = torch.zeros(1, device=X.device, requires_grad=True)
    pw = (1 - y).sum()/y.sum().clamp(min=1); opt = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(steps):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, y, pos_weight=pw) + wd*(w*w).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return w.detach(), b.detach()


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """Area under the ROC curve by ranks."""
    r = np.argsort(np.argsort(score)) + 1.0; n1 = float(y.sum()); n0 = len(y) - n1
    return float((r[y > 0].sum() - n1*(n1 + 1)/2)/max(n1*n0, 1))


def boat_prob(stock_tokens: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Boat probability per patch from unit-norm stock tokens (..., D)."""
    return torch.sigmoid(stock_tokens.float() @ w + b)


def collect(tracks: list, matcher: torch.nn.Module, stock: torch.nn.Module, n: int, k: int, seed: int) -> tuple:
    """(stock tokens of A (n,T,D), votes (n,T), crops A) for n anchors, each with k shifted partners >= 4 samples away."""
    rng = np.random.default_rng(seed); X, V, As = [], [], []
    for _ in range(n):
        cr = tracks[rng.integers(len(tracks))]; a = int(rng.integers(len(cr))); far = [j for j in range(len(cr)) if abs(j - a) >= 4]
        if len(far) < k: raise ValueError(f"a {len(cr)}-crop track has only {len(far)} crops at least 4 samples from the anchor; lower --k (asked for {k})")
        js = rng.choice(far, k, replace=False); P = np.stack([shift_scale(cr[j], np.zeros((1, 2)), rng)[0] for j in js])
        f = toks(matcher, np.concatenate([cr[a][None], P])); V.append(votes(f[0], f[1:], G)); X.append(toks(stock, cr[a][None])[0]); As.append(cr[a])
    return torch.stack(X), torch.stack(V), As


def overlay(A: np.ndarray, m: np.ndarray, z: int = 2) -> np.ndarray:
    """Crop with everything outside the mask (G,G in 0..1) dimmed and tinted blue."""
    a = cv2.resize(A, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC).astype(np.float32); mm = cv2.resize(m.astype(np.float32), (R*z, R*z), interpolation=cv2.INTER_LINEAR)[..., None]
    return (a*mm + (0.35*a + np.array([90, 40, 0], np.float32))*(1 - mm)).clip(0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--matcher", required=True); ap.add_argument("--src", default=f"{pd.H}/big"); ap.add_argument("--out", required=True)
    ap.add_argument("--anchors", type=int, default=600); ap.add_argument("--k", type=int, default=4); ap.add_argument("--pos", type=int, default=3)
    ap.add_argument("--holdout", type=float, default=0.12); ap.add_argument("--shards", type=int, default=12); ap.add_argument("--pic", default="")
    a = ap.parse_args(); matcher = pd.load_backbone(a.matcher); stock = pd.load_backbone("stock")
    tr = tracks_of(a.src, a.holdout, False, a.shards); te = tracks_of(a.src, a.holdout, True, a.shards)
    print(f"{len(tr)} training tracks, {len(te)} held-out tracks; {a.anchors} anchors x {a.k} partners")
    X, V, _ = collect(tr, matcher, stock, a.anchors, a.k, 0); pos = V >= a.pos; neg = V == 0; use = pos | neg
    print(f"votes: boat {float(pos.float().mean()):.3f} of patches, not boat {float(neg.float().mean()):.3f}, left out {float((~use).float().mean()):.3f}")
    w, b = fit_logistic(X[use], pos[use].float()); np.savez(a.out, w=w.cpu().numpy(), b=b.cpu().numpy())
    Xe, Ve, Ae = collect(te, matcher, stock, 150, a.k, 1); pe = boat_prob(Xe, w, b); pose = Ve >= a.pos; ue = pose | (Ve == 0)
    print(f"held-out: AUC against held-out votes {auc(pe[ue].cpu().numpy(), pose[ue].float().cpu().numpy()):.3f}; mask covers {float((pe > 0.5).float().mean()):.3f} of each crop "
          f"(the centre box used so far covers {0.72**2:.3f})")
    if a.pic:
        rows = []
        for r in range(3):
            tiles = []
            for i in range(r*6, r*6 + 6):
                A = Ae[i]; z = 2; raw = cv2.resize(A, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
                tiles.append(np.vstack([raw, overlay(A, (Ve[i]/a.k).reshape(G, G).cpu().numpy()), overlay(A, pe[i].reshape(G, G).cpu().numpy())]))
            rows.append(np.hstack(tiles))
        cv2.imwrite(a.pic, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 86]); print("wrote", a.pic)


if __name__ == "__main__":
    main()
