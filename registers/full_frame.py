"""Full-frame pictures of a kind-aware checkpoint: nothing dimmed or masked out, water included.

Rows per held-out crop: crop | code colours (PCA of every token, water too) for --ref | the same for --ckpt |
kinds read from --ckpt with open water as its own colour | where each open-water patch says it sits relative to the
boat (hue = direction from the boat, brightness = distance). All at 3.5 px tokens (dense).
usage: full_frame.py --ref ../harvest_run/ibot_sep2_s01000.pt --ckpt ../harvest_run/ibot_kind_s00500.pt --kinds K.npz --out p.jpg
"""
import argparse
import numpy as np, cv2, torch, torch.nn.functional as F
import pose_distill as pd
from long_align import R, G
from learn_mask import tracks_of
from kinds import PALETTE
from kind_eval import dense_raw

WATER_BGR = np.array([110, 60, 20], np.uint8)


def pca_basis(X: torch.Tensor) -> tuple:
    """Mean and top-3 directions of unit tokens X (N,D), plus per-component 2nd/98th percentiles for display."""
    mu = X.mean(0); _, _, V = torch.pca_lowrank(X - mu, q=3, center=False); P = (X - mu) @ V
    return mu, V, torch.quantile(P, 0.02, dim=0), torch.quantile(P, 0.98, dim=0)


def pca_colours(tok: torch.Tensor, basis: tuple) -> np.ndarray:
    """(n*n, D) unit tokens -> (n, n, 3) uint8 colours."""
    mu, V, lo, hi = basis; P = (((tok - mu) @ V) - lo)/(hi - lo).clamp(min=1e-6); n = int(np.sqrt(len(tok)))
    return (P.clamp(0, 1)*255).reshape(n, n, 3).cpu().numpy().astype(np.uint8)


def kind_colours(k: np.ndarray, water: int) -> np.ndarray:
    n = int(np.sqrt(len(k))); return np.where((k == water)[:, None], WATER_BGR, PALETTE[np.clip(k, 0, len(PALETTE) - 1)]).reshape(n, n, 3).astype(np.uint8)


def offset_colours(off: np.ndarray, k: np.ndarray, water: int) -> np.ndarray:
    """Open-water tokens coloured by predicted offset (hue = direction, value = distance up to 2 boat sizes); the rest grey."""
    n = int(np.sqrt(len(k))); ang = (np.degrees(np.arctan2(off[:, 1], off[:, 0])) % 360)/2; mag = np.clip(np.hypot(off[:, 0], off[:, 1])/2.0, 0, 1)
    hsv = np.stack([ang, np.full_like(ang, 230), 70 + 185*mag], 1).astype(np.uint8)[None]; col = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0]
    col[k != water] = 70
    return col.reshape(n, n, 3)


def big(img: np.ndarray, side: int) -> np.ndarray:
    return cv2.resize(img, (side, side), interpolation=cv2.INTER_NEAREST)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--ref", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--kinds", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--src", default=f"{pd.H}/big"); ap.add_argument("--n", type=int, default=8); ap.add_argument("--fit", type=int, default=40)
    a = ap.parse_args(); ref = pd.load_backbone(a.ref); m = pd.load_backbone(a.ckpt); ck = torch.load(a.ckpt, map_location="cuda", weights_only=False)
    NK = len(np.load(a.kinds)["C"]) + 1; water = NK - 1
    kh = torch.nn.Linear(384, NK).cuda(); kh.load_state_dict(ck["kind_head"]); oh = torch.nn.Linear(384, 2).cuda(); oh.load_state_dict(ck["off_head"])
    te = tracks_of(a.src, 0.12, True, 12); rng = np.random.default_rng(7); crops = []
    for _ in range(max(a.n, a.fit)): cr = te[rng.integers(len(te))]; crops.append(cr[rng.integers(len(cr))])
    with torch.no_grad():
        raw_r = [dense_raw(ref, c) for c in crops[:a.fit]]; raw_m = [dense_raw(m, c) for c in crops[:a.fit]]
        br = pca_basis(torch.cat([F.normalize(t, dim=-1)[::7] for t in raw_r])); bm = pca_basis(torch.cat([F.normalize(t, dim=-1)[::7] for t in raw_m]))
        cols = []; S = 2*R
        for i in range(a.n):
            k = kh(raw_m[i]).argmax(-1).cpu().numpy(); off = oh(raw_m[i]).cpu().numpy()
            cols.append(np.vstack([cv2.resize(crops[i], (S, S), interpolation=cv2.INTER_CUBIC), big(pca_colours(F.normalize(raw_r[i], dim=-1), br), S),
                                   big(pca_colours(F.normalize(raw_m[i], dim=-1), bm), S), big(kind_colours(k, water), S), big(offset_colours(off, k, water), S)]))
    cv2.imwrite(a.out, np.hstack(cols), [cv2.IMWRITE_JPEG_QUALITY, 90]); print("wrote", a.out)


if __name__ == "__main__":
    main()
