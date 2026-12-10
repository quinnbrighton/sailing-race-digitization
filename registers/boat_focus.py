"""Make a boat's codes depend on the boat only (label-free).

Two penalties, used together on one extra student pass per step (ibot_boats.py --focus-w / --attn-w):
  background swap   keep the tracked boat's tokens of view b pixel for pixel, replace EVERYTHING else (water, other
                    boats) with the background of another view whose boats are filled in with blurred water. The
                    student's codes of the kept tokens on that composite must match the teacher's codes of the CLEAN
                    view, so nothing outside the boat may move them (boundary tokens included: their own pixels are
                    unchanged, only what surrounds them).
  attention         in every block, the share of attention that a tracked-boat token pays to tokens outside the
                    tracked boat (the class token stays allowed). Penalised directly.
Both act on the extra pass only; the model and its single-pass use at inference are unchanged.

As a script: measures both on held-out crops (tracked boat = the reference model's token boundary inside the tracked
boat's detector box and outside every other box), for any number of backbones.
usage: boat_focus.py --backbone stock --backbone a.pt --ref a.pt --src ../harvest_run/big5
"""
import argparse, glob, os
import numpy as np, torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

R = 224


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of (B, C, H, W), replicate padding."""
    r = max(1, int(3*sigma)); k = torch.exp(-(torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)**2)/(2*sigma*sigma)); k = (k/k.sum()); C = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(C, 1, 1, -1).contiguous(), groups=C)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).expand(C, 1, -1, 1).contiguous(), groups=C)


def fill_water(x: torch.Tensor, boat_px: torch.Tensor, sigma: float = 24.0) -> torch.Tensor:
    """Replace boat pixels (B, 1, H, W) of x (B, C, H, W) by a normalised blur of the water around them."""
    w = 1 - boat_px; num = _blur(x*w, sigma); den = _blur(w, sigma).clamp_min(1e-3)
    fill = num/den; fill = torch.where(den > 2e-3, fill, (x*w).sum((2, 3), keepdim=True)/w.sum((2, 3), keepdim=True).clamp_min(1))
    return x*w + fill*boat_px


def tok_to_px(tok: torch.Tensor, g: int, H: int, W: int) -> torch.Tensor:
    """(B, g*g) token mask -> (B, 1, H, W) float pixel mask (each token a full block)."""
    return F.interpolate(tok.float().view(-1, 1, g, g), size=(H, W), mode="nearest")


def swap_background(x: torch.Tensor, keep_tok: torch.Tensor, src_boat_tok: torch.Tensor, perm: torch.Tensor, g: int, sigma: float = 3.0) -> torch.Tensor:
    """x (B, 3, H, W); keep_tok (B, g*g) the tracked boat of each view (kept exactly); src_boat_tok (B, g*g) every boat
    token of each view (filled with water when that view lends its background); perm (B,) which view lends it.
    The seam is blended only OUTSIDE the kept tokens, so their pixels are untouched."""
    B, _, H, W = x.shape; keep = tok_to_px(keep_tok, g, H, W)
    bg = fill_water(x, tok_to_px(src_boat_tok, g, H, W))[perm]
    a = torch.maximum(keep, _blur(keep, sigma).clamp(0, 1))                                         # 1 on the boat, fading to 0 over a few px outside
    return x*a + bg*(1 - a)


def swap_loss(student_tok: torch.Tensor, clean_tok: torch.Tensor, keep_tok: torch.Tensor) -> tuple:
    """1 - cosine between the student's tokens on the composite and the detached clean tokens over the kept tokens.
    Returns (loss, mean cosine, tokens)."""
    if not keep_tok.any(): return student_tok.sum()*0, 1.0, 0
    cos = (F.normalize(student_tok.float(), dim=-1)*F.normalize(clean_tok.float().detach(), dim=-1)).sum(-1)[keep_tok]
    return (1 - cos).mean(), float(cos.mean()), int(keep_tok.sum())


def boundary_tokens(mask_tok: torch.Tensor, g: int) -> torch.Tensor:
    """(B, g*g) bool: mask tokens with at least one 4-neighbour outside the mask (or on the grid edge)."""
    m = mask_tok.view(-1, 1, g, g).float()
    cross = F.conv2d(F.pad(m, (1, 1, 1, 1), value=0), torch.tensor([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=m.dtype, device=m.device).view(1, 1, 3, 3))
    return (mask_tok.view(-1, g, g) & (cross[:, 0] < 5)).flatten(1)


class AttnFocus:
    """Context manager: blocks of a DINOv2 model compute attention explicitly and record, per block, the mean share of
    attention that the query tokens pay to disallowed keys. set(query (B, g*g), allowed (B, g*g)) before the forward;
    the class token (and any register tokens) is never a query, and the share is measured among PATCH keys only (so a
    model cannot lower it by parking attention on the class token); self.cls records the class token's own share."""

    def __init__(self, model: torch.nn.Module, blocks: list | None = None):
        self.model = model; self.blocks = blocks; self.out = []; self.cls = []; self._orig = []; self.q = self.allow = None

    def set(self, query: torch.Tensor, allowed: torch.Tensor) -> None:
        self.q = query.bool(); self.allow = allowed.bool(); self.out = []; self.cls = []

    def _wrap(self, attn: torch.nn.Module):
        def fwd(x: torch.Tensor, *args, **kw) -> torch.Tensor:
            B, N, C = x.shape; h = attn.num_heads
            qkv = attn.qkv(x).reshape(B, N, 3, h, C//h); q, k, v = [t.transpose(1, 2) for t in torch.unbind(qkv, 2)]
            if self.q is not None:                                                                     # share among PATCH keys that falls outside the allowed ones = exp(LSE bad - LSE patches)
                extra = N - self.q.shape[1]
                def leak(q_: torch.Tensor, k_: torch.Tensor, allow_: torch.Tensor) -> torch.Tensor:             # recomputed in backward (checkpoint): the N x N logits are never stored
                    lgp = (q_*attn.scale) @ k_[:, :, extra:].transpose(-2, -1); lse_p = torch.logsumexp(lgp, -1)
                    lse_bad = torch.logsumexp(lgp.masked_fill(allow_[:, None, None, :], float("-inf")), -1)
                    return torch.exp((lse_bad - lse_p).float()).nan_to_num(0.0).mean(1)[:, extra:]
                bad = checkpoint(leak, q, k, self.allow, use_reentrant=False) if torch.is_grad_enabled() else leak(q, k, self.allow)   # (B, g*g) per query, mean over heads
                nq = self.q.sum().clamp_min(1); self.out.append((bad*self.q).sum()/nq)
                if not torch.is_grad_enabled():                                                    # class-token share: reporting only
                    lg = (q*attn.scale) @ k.transpose(-2, -1); cls = torch.exp((torch.logsumexp(lg[..., :extra], -1) - torch.logsumexp(lg, -1)).float()).mean(1)[:, extra:]; self.cls.append(float((cls*self.q).sum()/nq))
            y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C); return attn.proj_drop(attn.proj(y))
        return fwd

    def __enter__(self):
        bl = list(self.model.blocks) if self.blocks is None else [self.model.blocks[i] for i in self.blocks]
        for b in bl: self._orig.append((b.attn, b.attn.forward)); b.attn.forward = self._wrap(b.attn)
        self.model._focus_active = True                       # a checkpointed block would recompute with the original attention after exit
        return self

    def __exit__(self, *exc):
        for a_, f in self._orig: a_.forward = f
        self.model._focus_active = False
        self._orig = []; return False

    def loss(self) -> torch.Tensor:
        return torch.stack(self.out).mean() if self.out else torch.zeros((), device=next(self.model.parameters()).device)


# ------------------------------------------------------------------ evaluation on held-out crops
def tracked_tokens(boat_tok: np.ndarray, box: np.ndarray, others: np.ndarray, g: int) -> np.ndarray:
    """(g*g,) bool: boat tokens whose centre is inside the tracked box (window px) and outside every other box."""
    c = (np.arange(g) + 0.5)*(R/g); qx, qy = np.meshgrid(c, c); p = np.stack([qx.ravel(), qy.ravel()], 1)
    ins = lambda b: (p[:, 0] >= b[0]) & (p[:, 0] <= b[2]) & (p[:, 1] >= b[1]) & (p[:, 1] <= b[3])
    out = boat_tok & ins(box)
    for o in others: out &= ~ins(o)
    return out


def main() -> None:
    import cv2
    import pose_distill as pd
    from big_harvest import load_shard
    from build_big_set import split_segments
    from crowded_align import others_in_window
    from long_align import G, RES
    ap = argparse.ArgumentParser(); ap.add_argument("--backbone", action="append", required=True); ap.add_argument("--ref", required=True); ap.add_argument("--src", required=True)
    ap.add_argument("--n", type=int, default=384); ap.add_argument("--thr", type=float, default=0.7); ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args(); rng = np.random.default_rng(0); pool = []
    for name in sorted(os.listdir(a.src)):
        files = sorted(glob.glob(f"{a.src}/{name}/seg_*.npz")); segs = {f: int(np.load(f)["keys"][0, 0]) for f in files if len(np.load(f)["keys"])}; held = split_segments(list(segs.values()), 0.12)
        for f in files:
            if segs.get(f) not in held: continue
            crops, keys, box, fr = load_shard(f); oth = others_in_window(box, fr); ok = (box[:, 3] - box[:, 1]) >= 1.2*(box[:, 2] - box[:, 0])
            for i in rng.choice(np.nonzero(ok)[0], min(12, int(ok.sum())), replace=False):
                b = box[i]; half = 0.5*1.25*max(b[2] - b[0], b[3] - b[1]); cx, cy = 0.5*(b[0] + b[2]), 0.5*(b[1] + b[3]); sc = R/(2*half)
                pool.append((crops[i], np.array([(b[0] - cx)*sc + R/2, (b[1] - cy)*sc + R/2, (b[2] - cx)*sc + R/2, (b[3] - cy)*sc + R/2]), oth[i]))
    rng.shuffle(pool); pool = pool[:a.n]
    mean = torch.tensor(pd._MEAN, device="cuda").view(1, 3, 1, 1); std = torch.tensor(pd._STD, device="cuda").view(1, 3, 1, 1)
    X = torch.from_numpy(np.ascontiguousarray(np.stack([cv2.resize(p[0], (RES, RES), interpolation=cv2.INTER_CUBIC) for p in pool])[..., ::-1])).permute(0, 3, 1, 2).float().div(255)
    ref = pd.load_backbone(a.ref); ck = torch.load(a.ref, map_location="cuda", weights_only=False); nd = F.normalize(ck["null_dir"].float().cuda(), dim=0)
    boat = []
    for s in range(0, len(X), a.bs):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16): f = ref.forward_features((X[s:s + a.bs].cuda() - mean)/std)["x_norm_patchtokens"]
        boat.append(((F.normalize(f.float(), dim=-1) @ nd) < a.thr).cpu())
    boat = torch.cat(boat).numpy(); keep = torch.from_numpy(np.stack([tracked_tokens(boat[i], pool[i][1], pool[i][2], G) for i in range(len(pool))]))
    good = keep.sum(1) >= 20; X, keep, boat = X[good], keep[good], torch.from_numpy(boat[good.numpy()]); del ref
    bnd = boundary_tokens(keep, G)
    print(f"{len(X)} held-out crops; tracked-boat tokens per crop median {int(keep.sum(1).median())}, of which on its boundary {float(bnd.sum()/keep.sum()):.2f}")
    chance = float(1 - keep.float().mean()); bs = a.bs if len(X) % a.bs != 1 else a.bs + 1          # never a batch of one (it would lend itself its own background)
    print(f"attention leaving the boat = share of a boat token's attention over the PATCHES that lands outside the tracked boat (uniform attention: {chance:.2f}); class token share shown separately")
    print("swap: everything outside the tracked boat replaced by another crop's background, either plain water (all its boats filled) or with its other boats kept as decoys")
    print("found = the swapped token's nearest clean code of the same boat sits on its own token (or a 4-neighbour): invariance that cannot be faked by codes that ignore the boat too")
    print(f"{'backbone':22s} {'leave all/last4':>16s} {'class tok':>9s} | {'water swap cos int/bnd':>23s} {'found int/bnd':>14s} | {'decoy swap cos int/bnd':>23s} {'found int/bnd':>14s}")
    for bb in a.backbone:
        m = pd.load_backbone(bb).eval(); att = []; att4 = []; clsr = []; res = {"w": ([], [], [], []), "d": ([], [], [], [])}
        for s in range(0, len(X), bs):
            x = (X[s:s + bs].cuda() - mean)/std; kp = keep[s:s + bs].cuda(); bt = boat[s:s + bs].cuda(); pr = torch.roll(torch.arange(len(x)), 1).cuda(); b_ = bnd[s:s + bs]; k_ = keep[s:s + bs]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16), AttnFocus(m) as fo:
                fo.set(kp, kp); clean = F.normalize(m.forward_features(x)["x_norm_patchtokens"].float(), dim=-1); per = [float(v) for v in fo.out]; clsr.append(np.mean(fo.cls))
                for key, src in (("w", bt), ("d", kp)):
                    sw = F.normalize(m.forward_features(swap_background(x, kp, src, pr, G))["x_norm_patchtokens"].float(), dim=-1)
                    cos = (sw*clean).sum(-1).cpu(); sim = (sw @ clean.transpose(1, 2)).masked_fill(~kp[:, None, :], -2).argmax(-1).cpu()
                    t = torch.arange(G*G); dy = (sim//G - t//G).abs(); dx = (sim % G - t % G).abs(); hit = (dx + dy) <= 1
                    for q_, sel in ((0, k_ & ~b_), (1, b_)): res[key][q_].append(cos[sel].numpy()); res[key][2 + q_].append(hit[sel].numpy())
            att.append(np.mean(per)); att4.append(np.mean(per[-4:]))
        f_ = lambda key: [float(np.mean(np.concatenate(v))) for v in res[key]]
        w_, d_ = f_("w"), f_("d")
        print(f"{os.path.basename(bb):22s} {np.mean(att):7.3f} / {np.mean(att4):.3f} {np.mean(clsr):9.3f} | {w_[0]:11.3f} / {w_[1]:.3f} {w_[2]:7.3f} / {w_[3]:.3f} | {d_[0]:11.3f} / {d_[1]:.3f} {d_[2]:7.3f} / {d_[3]:.3f}", flush=True)
        del m; torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
