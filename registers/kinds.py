"""What kind of thing is each patch: water, or one of K kinds of foreground (hull, sail, crew, ...)? No labels.

1. The learned boat mask (learn_mask.py) splits foreground from water.
2. Foreground stock tokens from many crops are clustered (cosine k-means). Each cluster is one "kind".
3. For each kind, the VOTE RATE says how often its patches find a consistent partner in other frames of the track.
   Rigid boat parts pair often; things that move about on the boat (the crew) pair rarely. So the crew does not need a
   label: it should show up as a foreground kind with a low vote rate.
Dense tokens: the model is run on the crop shifted by half a patch in x, y and both, and the four token grids are
interleaved, giving a 2G x 2G grid (3.5 px of the 224 crop per token) with every token still a native 14 px patch.
usage: kinds.py --matcher M.pt --mask ../harvest_run/mask_head.npz --out ../harvest_run/kinds.npz --pic p.jpg [--k 6]
"""
import argparse
import numpy as np, cv2, torch, torch.nn.functional as F
import pose_distill as pd
from long_align import toks, R, G, RES
from learn_mask import tracks_of, collect, boat_prob

PALETTE = np.array([[60, 60, 230], [60, 200, 60], [230, 160, 40], [40, 200, 230], [200, 60, 200], [150, 150, 150], [40, 120, 255], [230, 230, 60]], np.uint8)  # BGR


def interleave(parts: torch.Tensor, g: int) -> torch.Tensor:
    """parts (4, g*g, D) = token grids at pixel offsets (0,0), (0,h), (h,0), (h,h) as (dy,dx), h = half a patch.
    Returns (2g*2g, D) row-major on the 2g x 2g grid."""
    d = parts.shape[-1]; out = torch.zeros(2*g, 2*g, d, device=parts.device, dtype=parts.dtype); p = parts.view(4, g, g, d)
    out[0::2, 0::2] = p[0]; out[0::2, 1::2] = p[1]; out[1::2, 0::2] = p[2]; out[1::2, 1::2] = p[3]
    return out.view(4*g*g, d)


def shifted(x: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Crop moved up/left by (dy, dx) pixels, edge replicated, same size."""
    return cv2.copyMakeBorder(x[dy:, dx:], 0, dy, 0, dx, cv2.BORDER_REPLICATE)


def dense_toks(m: torch.nn.Module, crop: np.ndarray) -> torch.Tensor:
    """(2G*2G, D) unit tokens of one 224 crop."""
    big = cv2.resize(crop, (RES, RES), interpolation=cv2.INTER_CUBIC); h = 7
    return F.normalize(interleave(toks(m, np.stack([shifted(big, dy, dx) for dy, dx in ((0, 0), (0, h), (h, 0), (h, h))])), G), dim=-1)


def kmeans_cos(X: torch.Tensor, k: int, iters: int = 30, seed: int = 0) -> torch.Tensor:
    """Cosine k-means on unit rows. Returns (k, D) unit centres. Farthest-point start, so it is deterministic."""
    g = torch.Generator(device="cpu").manual_seed(seed); C = [X[int(torch.randint(len(X), (1,), generator=g))]]
    for _ in range(k - 1): C.append(X[(X @ torch.stack(C).T).max(1).values.argmin()])
    C = torch.stack(C)
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        C = F.normalize(torch.stack([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)]), dim=-1)
    return C


def kind_map(stock_tokens: torch.Tensor, w: torch.Tensor, b: torch.Tensor, C: torch.Tensor, thr: float = 0.5) -> torch.Tensor:
    """Kind per token: -1 = water, else the index of the nearest foreground centre."""
    k = (stock_tokens.float() @ C.T).argmax(-1); k[boat_prob(stock_tokens, w, b) <= thr] = -1
    return k


def paint(crop: np.ndarray, kinds: np.ndarray, z: int = 2) -> np.ndarray:
    """Crop with each foreground kind tinted its colour and water darkened."""
    a = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC).astype(np.float32); n = int(np.sqrt(len(kinds)))
    col = np.where(kinds[:, None] >= 0, PALETTE[np.clip(kinds, 0, len(PALETTE) - 1)], 0).reshape(n, n, 3).astype(np.uint8)
    col = cv2.resize(col, (R*z, R*z), interpolation=cv2.INTER_NEAREST).astype(np.float32); fg = cv2.resize((kinds >= 0).reshape(n, n).astype(np.uint8), (R*z, R*z), interpolation=cv2.INTER_NEAREST)[..., None]
    return np.where(fg > 0, 0.45*a + 0.55*col, 0.4*a).clip(0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--matcher", required=True); ap.add_argument("--mask", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--src", default=f"{pd.H}/big"); ap.add_argument("--k", type=int, default=6); ap.add_argument("--anchors", type=int, default=500)
    ap.add_argument("--shards", type=int, default=12); ap.add_argument("--pic", default="")
    ap.add_argument("--split", type=int, default=-1, help="split this kind again into --split-k kinds"); ap.add_argument("--split-k", type=int, default=3)
    a = ap.parse_args(); matcher = pd.load_backbone(a.matcher); stock = pd.load_backbone("stock"); z = np.load(a.mask)
    w = torch.from_numpy(z["w"]).cuda(); b = torch.from_numpy(z["b"]).cuda()
    X, V, _ = collect(tracks_of(a.src, 0.12, False, a.shards), matcher, stock, a.anchors, 4, 0); fg = boat_prob(X, w, b) > 0.5
    C = kmeans_cos(X[fg].float(), a.k)
    if a.split >= 0:                                                   # a kind that lumps two things (hull + crew) gets its own clustering
        sub = kmeans_cos(X[fg].float()[(X[fg].float() @ C.T).argmax(1) == a.split], a.split_k); C = torch.cat([C[:a.split], C[a.split + 1:], sub]); a.k = len(C)
    kd = (X[fg].float() @ C.T).argmax(1); v = V[fg]/4.0
    yy = (torch.arange(G*G, device="cuda")//G).float().expand(len(X), -1)[fg]/G
    print(f"foreground = {float(fg.float().mean()):.3f} of patches. Water (outside the mask) pairs in {float((V[~fg]/4).mean()):.3f} of frames.")
    print("kind  share of foreground  pairs again in (share of other frames)  mean height in crop (0 top, 1 bottom)")
    for j in range(a.k): print(f"  {j}        {float((kd == j).float().mean()):.3f}                 {float(v[kd == j].mean()):.3f}                         {float(yy[kd == j].mean()):.2f}")
    np.savez(a.out, C=C.cpu().numpy(), w=z["w"], b=z["b"])
    if a.pic:
        te = tracks_of(a.src, 0.12, True, a.shards); rng = np.random.default_rng(5); cols = []
        for _ in range(8):
            cr = te[rng.integers(len(te))]; A = cr[rng.integers(len(cr))]
            coarse = kind_map(toks(stock, A[None])[0], w, b, C).cpu().numpy(); dense = kind_map(dense_toks(stock, A), w, b, C).cpu().numpy()
            cols.append(np.vstack([cv2.resize(A, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), paint(A, coarse), paint(A, dense)]))
        key = np.full((40, cols[0].shape[1]*8, 3), 255, np.uint8)
        for j in range(a.k): cv2.rectangle(key, (20 + j*150, 8), (50 + j*150, 32), tuple(int(c) for c in PALETTE[j]), -1); cv2.putText(key, f"kind {j}", (58 + j*150, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(a.pic, np.vstack([key, np.hstack(cols)]), [cv2.IMWRITE_JPEG_QUALITY, 88]); print("wrote", a.pic)


if __name__ == "__main__":
    main()
