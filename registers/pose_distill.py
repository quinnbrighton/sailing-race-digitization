"""Label-free boat POSE EMBEDDING by self-distillation on a frozen DINO backbone. No labels, no motion direction.

A small head maps the backbone's 16x16 tokens to a 64-d embedding e = [even (48) | odd (16)]. An EMA teacher sees a
clean crop; the student sees a harder view of the same boat and must reproduce the teacher's embedding:

  scale    the crop shrunk 1.4-5x and blown back up            (big boat teaches small boat)
  track    another frame of the same tracked boat, <= 8 frames  (good view teaches bad view; assumes only that the
                                                                 hull turns slowly, nothing about where it travels)
  mask     a block of tokens hidden                             (occlusion by crew / other boats)
  colour   grey / gain / gamma / channel shifts                 (pose, not livery)
  mirror   the student's crop flipped left-right: the target is the teacher's embedding with the ODD half negated

The mirror rule gives the embedding a designated handed subspace (everything that swaps when the picture is flipped:
bow left/right, tack). It does NOT name the bow: which sign is "bow" is one bit that a label fixes afterwards.
Collapse is prevented VICReg-style (per-dimension std >= 1, off-diagonal covariance -> 0) and scored on a fixed,
never-trained-on reference by pose_probe_eval.py.

Resumable: writes --out every --save-every steps (atomic) and exits cleanly at --time-budget seconds.
usage: pose_distill.py --out ../harvest_run/pose_distill.pt --steps 3000 --time-budget 500
"""
import os, argparse, collections, pickle, time
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F

os.environ.setdefault("XFORMERS_DISABLED", "1")
W = os.environ.get("SAILCV_ROOT", "/path/to/workspace"); H = os.environ.get("SAILCV_DATA", f"{W}/harvest_run")
HUB = os.environ.get("DINOV2_HUB", os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main"))
D_EVEN, D_ODD = 48, 16; D = D_EVEN + D_ODD; G = 16; RES = 224


# ---------------------------------------------------------------- pure pieces (unit-tested in tests/test_pose_distill.py)
def mirror_embed(e: torch.Tensor) -> torch.Tensor:
    """Embedding of the left-right mirrored picture: even half unchanged, odd half negated. An involution."""
    return torch.cat([e[..., :D_EVEN], -e[..., D_EVEN:]], dim=-1)


def build_tracks(keys: list, exclude=()) -> dict:
    """keys[i] = (window, FRAME, OBJECT). A track is (window, object), ordered by frame -- NOT (window, frame), which
    pairs different boats in one frame (the 2026-10-27 key-order bug). Returns {crop index: [(frame, crop index), ...]}
    holding the other usable crops of the same track."""
    ex = set(int(i) for i in exclude); by = collections.defaultdict(list)
    for i, k in enumerate(keys):
        if i not in ex: by[(k[0], k[2])].append((k[1], i))
    out = {}
    for members in by.values():
        members.sort()
        for f, i in members: out[i] = [(f2, j) for f2, j in members if j != i]
    return out


def shrink(img: np.ndarray, s: float) -> np.ndarray:
    """Simulate a boat s times smaller on screen: area-downsample, then cubic back up to the crop size (a small real
    boat reaches the network the same way, upsampled into its 224 crop)."""
    n = img.shape[0]; m = max(8, int(round(n*s)))
    small = cv2.resize(img, (m, m), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (n, n), interpolation=cv2.INTER_CUBIC)


def colour(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Appearance jitter that keeps geometry: grey, or per-channel gain + gamma."""
    x = img.astype(np.float32)/255.0
    if rng.random() < 0.3: x = np.repeat(x.mean(2, keepdims=True), 3, 2)
    else: x = x*rng.uniform(0.75, 1.25, (1, 1, 3)).astype(np.float32)
    x = np.clip(x, 0, 1)**rng.uniform(0.7, 1.4)
    return (x*255.0 + 0.5).astype(np.uint8)


def block_mask(rng: np.random.Generator, lo: float = 0.15, hi: float = 0.45, g: int = G) -> np.ndarray:
    """Boolean (g, g) grid, True = token hidden. One rectangle covering lo..hi of the grid."""
    frac = rng.uniform(lo, hi); ar = rng.uniform(0.5, 2.0)
    h = int(np.clip(round(np.sqrt(frac*g*g*ar)), 1, g)); w = int(np.clip(round(frac*g*g/h), 1, g))
    y0 = rng.integers(0, g - h + 1); x0 = rng.integers(0, g - w + 1)
    m = np.zeros((g, g), bool); m[y0:y0 + h, x0:x0 + w] = True
    return m


def vicreg_terms(z: torch.Tensor, eps: float = 1e-4) -> tuple:
    """(variance hinge, covariance penalty) of a batch of embeddings (B, d)."""
    z = z - z.mean(0); std = torch.sqrt(z.var(0) + eps)
    var = F.relu(1.0 - std).mean()
    cov = (z.T @ z)/(len(z) - 1); off = cov - torch.diag(torch.diag(cov))
    return var, (off**2).sum()/z.shape[1]


class PoseHead(nn.Module):
    """Tokens (B, 384, 16, 16) [+ hidden-token grid (B, 16, 16) bool] -> embedding (B, 64). Keeps the spatial layout
    (pose is a layout property) the way heading_probe.Head does."""
    def __init__(s, d_in=384):
        super().__init__()
        s.inp = nn.Conv2d(d_in, 128, 1); s.hole = nn.Parameter(torch.zeros(1, 128, 1, 1))
        s.body = nn.Sequential(nn.GELU(), nn.Conv2d(128, 96, 3, padding=1), nn.GELU(), nn.Conv2d(96, 64, 3, padding=1), nn.GELU())
        s.att = nn.Conv2d(64, 1, 1); s.emb = nn.Sequential(nn.Linear(64*16, 256), nn.GELU(), nn.Linear(256, D))

    def forward(s, f, hidden=None):
        h = s.inp(f.float())
        if hidden is not None: h = torch.where(hidden[:, None], s.hole.expand_as(h), h)
        h = s.body(h); a = s.att(h); w = torch.softmax(a.flatten(2), -1).view_as(a)
        return s.emb(F.adaptive_avg_pool2d(h*w*(G*G), (4, 4)).flatten(1))


# ---------------------------------------------------------------- backbone
_MEAN = (0.485, 0.456, 0.406); _STD = (0.229, 0.224, 0.225)


def load_backbone(ckpt: str, dev: str = "cuda") -> nn.Module:
    """DINOv2-S/14 from the local hub cache; ckpt = an ibot_*.pt (its 'teacher' weights) or 'stock'."""
    m = torch.hub.load(HUB, "dinov2_vits14", source="local", pretrained=(ckpt == "stock"), verbose=False)
    if ckpt != "stock": m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["teacher"])
    return m.to(dev).eval().requires_grad_(False)


@torch.no_grad()
def tokens(m: nn.Module, bgr: np.ndarray, dev: str = "cuda") -> torch.Tensor:
    """(N, 224, 224, 3) BGR uint8 array -> (N, 384, 16, 16) patch tokens (float16 on the GPU)."""
    t = torch.from_numpy(np.ascontiguousarray(bgr[..., ::-1])).to(dev).permute(0, 3, 1, 2).float()/255.0
    mean = torch.tensor(_MEAN, device=dev).view(1, 3, 1, 1); std = torch.tensor(_STD, device=dev).view(1, 3, 1, 1)
    with torch.autocast("cuda", dtype=torch.float16):
        f = m.forward_features((t - mean)/std)["x_norm_patchtokens"]
    return f.transpose(1, 2).reshape(len(bgr), -1, G, G)


# ---------------------------------------------------------------- training
def make_batch(X: np.ndarray, idx: np.ndarray, partners: dict, rng: np.random.Generator, a: argparse.Namespace) -> tuple:
    """Teacher crops (clean), student crops (hard views), which student crops are mirrored, hidden-token grids."""
    T = np.empty((len(idx), RES, RES, 3), np.uint8); S = np.empty_like(T)
    mir = rng.random(len(idx)) < 0.5; hid = np.zeros((len(idx), G, G), bool)
    for n, i in enumerate(idx):
        T[n] = X[i]
        j = i
        if rng.random() < a.p_track and partners.get(int(i)):
            c = partners[int(i)]; j = c[rng.integers(len(c))][1]
        v = np.ascontiguousarray(X[j])
        if rng.random() < a.p_shrink: v = shrink(v, rng.uniform(a.shrink_lo, a.shrink_hi))
        v = colour(v, rng)
        if mir[n]: v = v[:, ::-1]
        S[n] = v
        if rng.random() < a.p_mask: hid[n] = block_mask(rng)
    hid[mir] = hid[mir][:, :, ::-1]                               # the hidden block lives in the student's (flipped) frame
    return T, S, mir, hid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--backbone", default=f"{H}/ibot_rig_s02000.pt")
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--bs", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--p-track", type=float, default=0.5); ap.add_argument("--p-shrink", type=float, default=0.7)
    ap.add_argument("--shrink-lo", type=float, default=0.2); ap.add_argument("--shrink-hi", type=float, default=0.7)
    ap.add_argument("--p-mask", type=float, default=0.5)
    ap.add_argument("--w-inv", type=float, default=25.0); ap.add_argument("--w-var", type=float, default=25.0); ap.add_argument("--w-cov", type=float, default=1.0)
    ap.add_argument("--no-mirror", action="store_true", help="ablation: mirrored student must MATCH the teacher (no handed subspace)")
    ap.add_argument("--save-every", type=int, default=100); ap.add_argument("--time-budget", type=float, default=1e9)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); t0 = time.time(); dev = "cuda"
    cv2.setNumThreads(2); torch.manual_seed(a.seed)
    X = np.load(f"{H}/crops224.npy", mmap_mode="r"); K = pickle.load(open(f"{H}/crops224_keys.pkl", "rb"))
    ex = set(np.load(f"{H}/crops224_exclude_notip.npy").tolist())
    partners = build_tracks(K, ex); pool = np.array(sorted(partners)); print(f"{len(pool)} crops ({len(ex)} excluded), {sum(1 for v in partners.values() if v)} with a track partner", flush=True)
    m = load_backbone(a.backbone); head = PoseHead().to(dev); teach = PoseHead().to(dev); teach.load_state_dict(head.state_dict()); teach.requires_grad_(False)
    opt = torch.optim.AdamW(head.parameters(), a.lr, weight_decay=0.05); step = 0
    if os.path.exists(a.out):
        ck = torch.load(a.out, map_location=dev, weights_only=False); head.load_state_dict(ck["head"]); teach.load_state_dict(ck["teacher"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
        print(f"resumed at step {step}", flush=True)

    def save():
        tmp = a.out + ".tmp"; torch.save({"head": head.state_dict(), "teacher": teach.state_dict(), "opt": opt.state_dict(), "step": step, "args": vars(a)}, tmp); os.replace(tmp, a.out)

    while step < a.steps and time.time() - t0 < a.time_budget:
        rng = np.random.default_rng([a.seed, step])               # the batch depends only on (seed, step): resume is exact
        idx = rng.choice(pool, a.bs, replace=False); T, S, mir, hid = make_batch(X, idx, partners, rng, a)
        lr = a.lr*min(1.0, (step + 1)/100)*0.5*(1 + np.cos(np.pi*step/a.steps))
        for g in opt.param_groups: g["lr"] = lr
        with torch.no_grad():
            zt = teach(tokens(m, T)); mt = torch.from_numpy(mir).to(dev)
            if not a.no_mirror: zt = torch.where(mt[:, None], mirror_embed(zt), zt)
        zs = head(tokens(m, S), torch.from_numpy(hid).to(dev))
        inv = F.mse_loss(zs, zt); var, cov = vicreg_terms(zs); loss = a.w_inv*inv + a.w_var*var + a.w_cov*cov
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
        with torch.no_grad():
            for pt, ps in zip(teach.parameters(), head.parameters()): pt.mul_(a.ema).add_(ps.detach(), alpha=1 - a.ema)
        if step % 50 == 0:
            so = zs[:, D_EVEN:].std(0).mean().item(); se = zs[:, :D_EVEN].std(0).mean().item()
            print(f"step {step} loss {loss.item():.3f} inv {inv.item():.4f} var {var.item():.4f} cov {cov.item():.4f} std even {se:.2f} odd {so:.2f} lr {lr:.1e} {time.time() - t0:.0f}s", flush=True)
        if step % a.save_every == 0: save()
    save(); print(f"saved {a.out} at step {step}{' (done)' if step >= a.steps else ' (time budget; rerun to continue)'}", flush=True)


if __name__ == "__main__":
    main()
