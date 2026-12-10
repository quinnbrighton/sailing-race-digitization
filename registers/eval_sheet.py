"""Evaluation sheet at 3.5 px patches, nothing masked: clean held-out boats, the label-free mask drawn as a boundary.

Crops are PICKED, not sampled: one per held-out track, ranked by how cleanly the label-free boat mask (mask head on
frozen stock tokens) separates one boat: one connected blob, clear of the crop border, mid-sized, confident.
Rows per crop: crop | code colours for each --ckpt (PCA over every token, water included) | kinds read from the last
--ckpt (open water navy). Every cell is the 64 x 64 dense grid drawn as square patches, with the mask boundary on top.
usage: eval_sheet.py --ckpt A.pt --ckpt B.pt --kinds ../harvest_run/kinds.npz --out sheet.jpg [--n 6]
"""
import argparse, os
import numpy as np, cv2, torch, torch.nn.functional as F
import pose_distill as pd
from long_align import R, G, toks
from learn_mask import tracks_of, boat_prob
from kinds import dense_toks
from kind_eval import dense_raw, up
from full_frame import pca_basis, pca_colours, kind_colours


def clean_score(p: np.ndarray, lo: float = 0.10, hi: float = 0.45) -> float:
    """How cleanly a (g, g) boat-probability map shows ONE separable boat, in 0..1 (0 = reject).
    Product of: share of foreground in the largest blob, confidence (mean |p - 0.5| * 2); zero when the foreground
    touches the border ring or its area share is outside [lo, hi]."""
    m = (p > 0.5).astype(np.uint8); area = float(m.mean())
    if not lo <= area <= hi: return 0.0
    if m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any(): return 0.0
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    return float(stats[1:, cv2.CC_STAT_AREA].max()/m.sum()*np.abs(p - 0.5).mean()*2) if n > 1 else 0.0


def boundary(p: np.ndarray, side: int) -> list:
    """Contours of the p > 0.5 region of a (g, g) map, in a side x side picture."""
    m = (cv2.resize(p.astype(np.float32), (side, side), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
    return cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]


def cell(img: np.ndarray, cnt: list, side: int, patches: bool) -> np.ndarray:
    """img resized to side (square patches when `patches`), with the mask boundary drawn black-under-white."""
    out = cv2.resize(img, (side, side), interpolation=cv2.INTER_NEAREST if patches else cv2.INTER_CUBIC)
    cv2.drawContours(out, cnt, -1, (0, 0, 0), 4, cv2.LINE_AA); cv2.drawContours(out, cnt, -1, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def stack_rows(rows: list, labels: list, band: int = 76) -> np.ndarray:
    """Rows of equally sized cells -> one picture, each row under a dark band carrying its label."""
    out = []
    for r, lab in zip(rows, labels):
        img = np.hstack(r); bar = np.full((band, img.shape[1], 3), 28, np.uint8)
        cv2.putText(bar, lab, (16, int(band*0.72)), cv2.FONT_HERSHEY_SIMPLEX, band/50, (255, 255, 255), max(2, band//25), cv2.LINE_AA); out += [bar, img]
    return np.vstack(out)


def name_of(path: str) -> str:
    """Short checkpoint name for a row label."""
    return "stock DINOv2" if path == "stock" else os.path.basename(path).replace(".pt", "").replace("ibot_", "")


def otsu(v: np.ndarray, bins: int = 128) -> float:
    """Threshold that best splits values v into two groups (largest between-group variance)."""
    h, e = np.histogram(v, bins); p = h/h.sum(); c = (e[:-1] + e[1:])/2; w0 = np.cumsum(p); m0 = np.cumsum(p*c); mt = m0[-1]
    var = (mt*w0 - m0)**2/np.clip(w0*(1 - w0), 1e-9, None); return float(c[int(np.argmax(var[:-1]))])


def pick(tracks: list, stock: torch.nn.Module, w: torch.Tensor, b: torch.Tensor, n: int, per_track: int = 3, seed: int = 7) -> list:
    """The n cleanest crops, at most one per track. Returns [(score, crop)] best first."""
    rng = np.random.default_rng(seed); best = []
    for tr in tracks:
        cs = [tr[i] for i in rng.choice(len(tr), min(per_track, len(tr)), replace=False)]
        f = F.normalize(toks(stock, np.stack([up(c) for c in cs])), dim=-1); P = boat_prob(f, w, b).view(len(cs), G, G).cpu().numpy()
        s = [clean_score(p) for p in P]; i = int(np.argmax(s)); best.append((s[i], cs[i]))
    return sorted(best, key=lambda t: -t[0])[:n]


def code_masks(raw: list, null_dir: torch.Tensor, n: int, toward_water: float = 0.7, fixed: float = 0.0) -> tuple:
    """Boat masks drawn by the codes themselves. raw = [(n*n, D) tokens]. Cosine to the water code splits the tokens
    into a boat group and a water group (Otsu). The bare split cuts into the boat's own edge patches, which are part
    boat and part water, so the boundary is moved `toward_water` of the way from the split to the water group's
    median: a token is boat unless it is clearly water. 0 = the bare split. Returns ([(n, n) float 0/1], threshold)."""
    nd = F.normalize(null_dir.float().to(raw[0].device), dim=0); cs = [(F.normalize(r, dim=-1) @ nd).view(n, n).cpu().numpy() for r in raw]
    v = np.concatenate([c.ravel() for c in cs]); split = otsu(v[::5]); thr = fixed if fixed > 0 else split + toward_water*(float(np.median(v[v >= split])) - split)
    return [(c < thr).astype(np.float32) for c in cs], thr


def outline(img: np.ndarray, cnt: list, col: tuple) -> None:
    cv2.drawContours(img, cnt, -1, (0, 0, 0), 4, cv2.LINE_AA); cv2.drawContours(img, cnt, -1, col, 2, cv2.LINE_AA)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", action="append", required=True); ap.add_argument("--kinds", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--src", default=f"{pd.H}/big"); ap.add_argument("--n", type=int, default=6); ap.add_argument("--fit", type=int, default=40); ap.add_argument("--side", type=int, default=640)
    ap.add_argument("--token-thr", type=float, default=0.7, help="token boundary: a patch is water when its cosine to the water code is at or above this (the value run 8 trains with); 0 = choose automatically with --toward-water"); ap.add_argument("--toward-water", type=float, default=0.7, help="token boundary: how far from the two-group split toward the water code's typical cosine the cut-off sits (0 = bare split, tightest)"); ap.add_argument("--shards", type=int, default=12); ap.add_argument("--balanced", action="store_true", help="the cleanest boats of each video in --src")
    a = ap.parse_args(); z = np.load(a.kinds); w = torch.from_numpy(z["w"]).cuda(); b = torch.from_numpy(z["b"]).cuda(); NK = len(z["C"]) + 1; N = 2*G
    stock = pd.load_backbone("stock"); names = sorted(os.listdir(a.src)); te = [] if a.balanced else tracks_of(a.src, 0.12, True, a.shards)
    with torch.no_grad():
        if a.balanced:                                                   # the cleanest boats of EACH video
            per = [pick(tracks_of(a.src, 0.12, True, a.shards, only=name), stock, w, b, -(-max(a.n, a.fit)//len(names))) for name in names]
            ns = -(-a.n//len(names)); ranked = [t for p in per for t in p[:ns]][:a.n] + [t for p in per for t in p[ns:]]
        else: ranked = pick(te, stock, w, b, max(a.n, a.fit))
        crops = [c for _, c in ranked]; last = a.ckpt[-1]; ck = torch.load(last, map_location="cuda", weights_only=False) if last != "stock" else {}
        ref = [boat_prob(dense_toks(stock, c), w, b).view(N, N).cpu().numpy() for c in crops]; raws = {p: [dense_raw(pd.load_backbone(p), c) for c in crops] for p in a.ckpt}
        tight = ck.get("null_dir") is not None                           # the boundary every row uses: the codes' own, when the model has a water code
        if tight: code, thr = code_masks(raws[last], ck["null_dir"], N, a.toward_water, a.token_thr); cnts = [boundary(m, a.side) for m in code[:a.n]]; what = f"white = boat boundary from the DINO tokens of {name_of(last)} (code is not the water code)"
        else: code = [(r > 0.5).astype(np.float32) for r in ref]; cnts = [boundary(r, a.side) for r in ref[:a.n]]; what = "white = stock-recipe boat mask"
        rows = [[cell(c, k, a.side, False) for c, k in zip(crops, cnts)]]; labels = [f"Crop  |  {what}"]
        kh = None
        if "kind_head" in ck: kh = torch.nn.Linear(384, NK).cuda(); kh.load_state_dict(ck["kind_head"]); own = [(kh(r).argmax(-1) != NK - 1).view(N, N).float().cpu().numpy() for r in raws[last]]
        if tight:
            cmp_ = []
            for i in range(a.n):
                img = cv2.resize(crops[i], (a.side, a.side), interpolation=cv2.INTER_CUBIC); outline(img, boundary(ref[i], a.side), (0, 230, 255))
                if kh is not None: outline(img, boundary(own[i], a.side), (255, 160, 0))
                outline(img, cnts[i], (255, 255, 255)); cmp_.append(img)
            rows.append(cmp_); labels.append("The three masks: white = from the DINO tokens, yellow = stock recipe" + (", blue = kind head" if kh is not None else ""))
            iou = lambda A, B_: float(np.mean([((x > 0.5) & (y > 0.5)).sum()/max(((x > 0.5) | (y > 0.5)).sum(), 1) for x, y in zip(A, B_)]))
            print(f"{name_of(last)}, {len(crops)} clean held-out boats: token mask (cosine to the water code < {thr:.2f}) covers {np.mean([m.mean() for m in code]):.3f} of the crop; stock-recipe mask {np.mean([(r > 0.5).mean() for r in ref]):.3f}"
                  + (f"; kind-head mask {np.mean([o.mean() for o in own]):.3f}" if kh is not None else "") + f"; IoU token vs stock {iou(code, ref):.3f}" + (f", token vs kind head {iou(code, own):.3f}" if kh is not None else ""))
        for path in a.ckpt:
            raw = raws[path]; basis = pca_basis(torch.cat([F.normalize(t, dim=-1)[::7] for t in raw]))
            rows.append([cell(pca_colours(F.normalize(raw[i], dim=-1), basis), cnts[i], a.side, True) for i in range(a.n)]); labels.append(f"Code colours: {name_of(path)}  |  3.5 px patches")
        if kh is not None:                                               # kinds INSIDE the token mask (best non-water kind), water outside it
            krow = []
            for i in range(a.n):
                lg = kh(raws[last][i]); k = lg[:, :NK - 1].argmax(-1).cpu().numpy(); k[code[i].ravel() < 0.5] = NK - 1; krow.append(cell(kind_colours(k, NK - 1), cnts[i], a.side, True))
            rows.append(krow); labels.append(f"Kinds inside the token mask, {name_of(last)}  |  red sail, yellow numerals, purple sail edge, grey deck, orange crew, cyan hull, blue water at hull, navy water")
    cv2.imwrite(a.out, stack_rows(rows, labels), [cv2.IMWRITE_JPEG_QUALITY, 90]); print("wrote", a.out, f"({R} px crop -> {N} x {N} patches of 3.5 px)")


if __name__ == "__main__":
    main()
