"""Self-supervised continuation of DINOv2 on boat crops. No labels anywhere.

The objective is DINOv2's own: a student sees two augmented views of a crop
with 30-50% of patch tokens masked and must predict (a) the EMA teacher's
distribution for each MASKED patch from the visible context -- iBOT -- and
(b) the teacher's global [CLS] distribution of the OTHER view -- DINO.
Prototype heads, teacher centering and sharpening, EMA teacher, exactly as
in the paper, in a single file so it runs the same on the 3060 and an A100.

What this asks the network to learn is "given the rest of this boat, what
is at this patch" -- which is the question of part identity, posed without
a single part label. Labels are used afterwards, only to measure.
"""
from __future__ import annotations
import argparse, collections, copy, pickle, math, os, time
os.environ.setdefault("XFORMERS_DISABLED", "1")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--crops", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--unfreeze", type=int, default=12, help="trainable last-N blocks of the student")
ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--K", type=int, default=4096)
ap.add_argument("--mask-lo", type=float, default=0.3); ap.add_argument("--mask-hi", type=float, default=0.5)
ap.add_argument("--init", default="", help="start from this checkpoint's weights (student, teacher, heads, projector, centres) with a fresh schedule");
ap.add_argument("--resume", default=""); ap.add_argument("--save-every", type=int, default=500)
ap.add_argument("--amp", action="store_true")
ap.add_argument("--boat-masks", default="", help="packed per-crop boat masks (crops224_masks_dec.npy): correspondence positives AND negatives restricted to boat tokens")
ap.add_argument("--geo3d", default="", help="geo3d.npz: per-token 3D surface coords from the fits -> cross-boat pairs with SOFT targets by 3D distance")
ap.add_argument("--bg-weight", type=float, default=0.0, help="geo3d: weight of the background term (water/background tokens, part 0, must match background in the other view)")
ap.add_argument("--bg-candidates", action="store_true", help="flow correspondence: boat tokens as queries but ALL tokens (water too) as candidates/negatives")
ap.add_argument("--geo3d-bal", action="store_true", help="geo3d: sample views by heading bin (weight sqrt(n) per bin), second view from a different bin with p 0.7")
ap.add_argument("--rep-weight", type=float, default=0.0, help="misfire penalty: the true 3D match (same part, < 0.25 m) must beat far tokens (same part > --rep-far m, or another part) by --rep-margin in BACKBONE cosine")
ap.add_argument("--rep-far", type=float, default=1.0); ap.add_argument("--rep-margin", type=float, default=0.1); ap.add_argument("--rep-topk", type=int, default=8)
ap.add_argument("--rep-rung", type=float, default=2.0, help="extra weight on far tokens within 2 token rows of the query (same rung of the boat)")
ap.add_argument("--reg-weight", type=float, default=0.0, help="region SupCon: tokens of the same mesh region (geo3d reg ids, water = 0) pull together across boats, every other region / part / water pushes apart")
ap.add_argument("--reg-tau", type=float, default=0.1); ap.add_argument("--part-margin", type=float, default=0.0, help="weight of a hinge: tokens of DIFFERENT parts (or boat vs water) must have backbone cosine < --part-cos")
ap.add_argument("--part-cos", type=float, default=0.3)
ap.add_argument("--adjacency", default="", help="33x33 bool npy: mesh-neighbour regions (same part, 3 nearest centroids)")
ap.add_argument("--nbr-weight", type=float, default=0.0, help="ranking: own region > neighbours by --nbr-m1 (distinct), neighbours > far regions by --nbr-m2 (close); neighbours leave the SupCon denominator")
ap.add_argument("--nbr-m1", type=float, default=0.1); ap.add_argument("--nbr-m2", type=float, default=0.1)
ap.add_argument("--geo3d-p", type=float, default=0.35); ap.add_argument("--geo3d-sigma", type=float, default=0.25, help="metres")
ap.add_argument("--segments", default="", help="crops224_segment.npy: verified same-boat segments replace raw tracker ids for flow pairs")
ap.add_argument("--geo-pairs", default="", help="geo_pairs.npz: template hull points per pinned view (hull-crop pixels) for cross-boat, cross-heading pairs")
ap.add_argument("--geo-p", type=float, default=0.25, help="fraction of samples that are geometry pairs instead of flow pairs")
ap.add_argument("--geo-dyaw", type=float, default=25.0, help="minimum heading difference between the two views of a geometry pair (deg)")
ap.add_argument("--view-weights", default="", help="npy of per-crop sampling weights (heading balance); default uniform")
ap.add_argument("--exclude", default="", help="npy of crop indices never sampled (human-reviewed drops)")
ap.add_argument("--res", type=int, default=224, help="network input size; crops are 224 raw and are resized to this (448 -> 32x32 tokens)")
ap.add_argument("--freeze-last", type=int, default=300, help="steps with the prototype layer frozen (DINO freeze_last_layer)")
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--pair", choices=["aug", "track"], default="aug",
                help="aug: both views are augmentations of one crop (iBOT). track: the second view is a DIFFERENT "
                     "frame of the same tracked boat, so the global term asks for invariance to the boat's real "
                     "motion and viewpoint change, not to synthetic jitter")
ap.add_argument("--corr", action="store_true",
                help="dense correspondence term: tokens matched between the two frames by optical flow (forward-backward "
                     "checked) must agree, with the OTHER tokens of the same boat as negatives. Needs --pair track")
ap.add_argument("--corr-chain", action="store_true", help="partner anywhere in the track; matches by flow CHAINED through the intermediate frames (fb-checked per hop), for wide-baseline correspondence")
ap.add_argument("--corr-min", type=int, default=24, help="drop a pair whose flow leaves fewer surviving tokens: few survivors is the signature of a tracker identity switch")
ap.add_argument("--flow-cache", default="", help="npy of fb/bf DIS flows for every adjacent crop pair of every track (built if missing)")
ap.add_argument("--corr-tau", type=float, default=0.1, help="InfoNCE temperature of the correspondence term (lower = neighbours pushed apart harder = sharper)")
ap.add_argument("--anchor-stock", type=float, default=0.0, help="weight of a loss keeping unmasked student patch tokens close to FROZEN stock DINOv2 tokens through a linear adapter (keeps texture/sharpness)")
ap.add_argument("--corr-w", type=float, default=1.0); ap.add_argument("--corr-near", type=int, default=2, help="partner within this many frames (track order) when --corr")
ap.add_argument("--keys", default="", help="crops224_keys.pkl (window, track, frame) -- needed for --pair track")
a = ap.parse_args()
dev = "cuda"; P = 14; R = 224; S = a.res; G = S//P; t0 = time.time()   # R: raw crop size; S: network input size
X = np.load(a.crops, mmap_mode="r"); N = len(X)
EXCL = set(np.load(a.exclude).tolist()) if a.exclude else set(); ALLOWED = np.array([i for i in range(N) if i not in EXCL], np.int64)
VW = np.load(a.view_weights)[ALLOWED].astype(np.float64) if a.view_weights else np.ones(len(ALLOWED)); CUM = np.cumsum(VW/VW.sum())
print(f"{N} crops, {len(EXCL)} excluded -> sampling {len(ALLOWED)}", flush=True)
rng = np.random.default_rng(0)
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

def view(img):
    """One augmented 224 view: random resized crop, flip, colour jitter, blur."""
    s = rng.uniform(0.4, 1.0); ar = math.exp(rng.uniform(math.log(3/4), math.log(4/3)))
    w = int(np.clip(R*math.sqrt(s*ar), 32, R)); h = int(np.clip(R*math.sqrt(s/ar), 32, R))
    x0 = rng.integers(0, R-w+1); y0 = rng.integers(0, R-h+1)
    v = cv2.resize(img[y0:y0+h, x0:x0+w], (S, S), interpolation=cv2.INTER_LINEAR)
    flip = rng.random() < 0.5
    if flip: v = v[:, ::-1]
    geom = (x0, y0, w, h, int(flip))
    v = v.astype(np.float32)
    if rng.random() < 0.8:
        v = v*rng.uniform(0.6, 1.4) + rng.uniform(-30, 30)
        hsv = cv2.cvtColor(np.clip(v, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
        hsv[..., 0] = (hsv[..., 0].astype(int) + rng.integers(-20, 21)) % 180
        hsv[..., 1] = np.clip(hsv[..., 1]*rng.uniform(0.5, 1.5), 0, 255)
        v = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32)
    if rng.random() < 0.2: v = cv2.cvtColor(cv2.cvtColor(np.clip(v, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32)
    if rng.random() < 0.3: v = cv2.GaussianBlur(v, (0, 0), rng.uniform(0.3, 1.5))
    v = np.clip(v, 0, 255).astype(np.uint8)
    return (v, geom) if want_geom else v
want_geom = False

FLOW = None; HOP = {}
def build_flow_cache(path, tracks_sorted):
    """For each track, flows between consecutive crops, both directions: FLOW[h] = (fwd(A->B), bwd(B->A)) float16."""
    pairs = [(t[q], t[q+1]) for t in tracks_sorted for q in range(len(t)-1)]
    if not os.path.exists(path):
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(len(pairs), 2, R, R, 2))
        for h, (i, j) in enumerate(pairs):
            ga = cv2.cvtColor(np.ascontiguousarray(X[i]), cv2.COLOR_BGR2GRAY); gb = cv2.cvtColor(np.ascontiguousarray(X[j]), cv2.COLOR_BGR2GRAY)
            out[h, 0] = dis.calc(ga, gb, None); out[h, 1] = dis.calc(gb, ga, None)
            if h % 2000 == 0: print(f"  flow cache {h}/{len(pairs)}", flush=True)
        out.flush(); del out; np.save(path.replace(".npy", "_pairs.npy"), np.array(pairs, np.int64))
    side = path.replace(".npy", "_pairs.npy")
    if os.path.exists(side): cached = [tuple(int(v) for v in p) for p in np.load(side)]
    else:
        # legacy cache without a sidecar: it was written from RAW tracker tracks (window, object), not verified
        # segments. Indexing it with the segment pair list mis-assigned every flow (photometric check: warping made
        # frames match WORSE, 27.0 vs 17.5 grey levels). Rebuild its own pair order and store it.
        kk = pickle.load(open(a.keys, "rb")); byr = collections.defaultdict(list)
        for i_, k_ in enumerate(kk): byr[(k_[0], k_[2])].append(i_)
        tsr = [sorted(v, key=lambda q: kk[q][1]) for v in byr.values() if len(v) > 1]; cached = [(t[q], t[q+1]) for t in tsr for q in range(len(t)-1)]
        fl_ = np.load(path, mmap_mode="r")
        if len(cached) != fl_.shape[0]: raise SystemExit(f"flow cache {path} has {fl_.shape[0]} entries but its raw-track pair list has {len(cached)}: rebuild it")
        np.save(side, np.array(cached, np.int64))
    if not os.path.exists(side) and len(pairs): np.save(side, np.array(pairs, np.int64))
    hop = {(i, j): h for h, (i, j) in enumerate(cached)}
    miss = [p for p in pairs if p not in hop and (p[1], p[0]) not in hop]
    if miss: raise SystemExit(f"flow cache lacks {len(miss)} of the {len(pairs)} adjacent pairs needed: rebuild it")
    print(f"flow cache indexed by its own {len(cached)} pairs; all {len(pairs)} needed pairs present", flush=True)
    return np.load(path, mmap_mode="r"), hop
def hop_flows(i, j):
    """(flow i->j, flow j->i) for consecutive crops i, j of one track, from the cache (either order)."""
    if (i, j) in HOP: h = HOP[(i, j)]; return FLOW[h, 0].astype(np.float32), FLOW[h, 1].astype(np.float32)
    h = HOP[(j, i)]; return FLOW[h, 1].astype(np.float32), FLOW[h, 0].astype(np.float32)
def chain_map_idx(path, xa, ya):
    """chain_map over crop indices using cached hop flows."""
    ok = np.ones(len(xa), bool); x, y = xa.copy(), ya.copy()
    def samp(f, x, y): return cv2.remap(f, x.astype(np.float32).reshape(1, -1), y.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0]
    for i, j in zip(path[:-1], path[1:]):
        fab, fba = hop_flows(i, j)
        d = samp(fab, np.clip(x, 0, R-1), np.clip(y, 0, R-1)); xb = x+d[:, 0]; yb = y+d[:, 1]
        back = samp(fba, np.clip(xb, 0, R-1), np.clip(yb, 0, R-1))
        ok &= (np.hypot(xb+back[:, 0]-x, yb+back[:, 1]-y) < 2.0) & (xb >= 0) & (xb < R) & (yb >= 0) & (yb < R); x, y = xb, yb
    return x, y, ok
def chain_matches_idx(path, gA, gB):
    x0, y0, w, h, fl = gA; X0, Y0, W_, H_, FL = gB
    c = (np.arange(G)+0.5)*P; cy, cx = np.meshgrid(c, c, indexing="ij"); cx = cx.ravel(); cy = cy.ravel()
    if fl: cx = S-cx
    xb, yb, ok = chain_map_idx(path, x0 + cx*w/S, y0 + cy*h/S)
    u = (xb-X0)*S/W_; v_ = (yb-Y0)*S/H_
    if FL: u = S-u
    gx = np.floor(u/P).astype(int); gy = np.floor(v_/P).astype(int)
    ok &= (gx >= 0) & (gx < G) & (gy >= 0) & (gy < G)
    out = np.full(G*G, -1, np.int64)
    if ok.sum() >= a.corr_min: out[ok] = (gy*G+gx)[ok]
    return out
def chain_map(seq, xa, ya):
    """Carry raw-pixel points of seq[0] through every frame to seq[-1] by DIS flow, fb-checked on each hop."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); ok = np.ones(len(xa), bool); x, y = xa.copy(), ya.copy()
    def samp(f, x, y): return cv2.remap(f, x.astype(np.float32).reshape(1, -1), y.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0]
    for A, B in zip(seq[:-1], seq[1:]):
        ga, gb = cv2.cvtColor(A, cv2.COLOR_BGR2GRAY), cv2.cvtColor(B, cv2.COLOR_BGR2GRAY)
        fab = dis.calc(ga, gb, None); fba = dis.calc(gb, ga, None)
        d = samp(fab, np.clip(x, 0, R-1), np.clip(y, 0, R-1)); xb = x+d[:, 0]; yb = y+d[:, 1]
        back = samp(fba, np.clip(xb, 0, R-1), np.clip(yb, 0, R-1))
        ok &= (np.hypot(xb+back[:, 0]-x, yb+back[:, 1]-y) < 2.0) & (xb >= 0) & (xb < R) & (yb >= 0) & (yb < R); x, y = xb, yb
    return x, y, ok
def chain_matches(seq, gA, gB):
    x0, y0, w, h, fl = gA; X0, Y0, W_, H_, FL = gB
    c = (np.arange(G)+0.5)*P; cy, cx = np.meshgrid(c, c, indexing="ij"); cx = cx.ravel(); cy = cy.ravel()
    if fl: cx = S-cx
    xb, yb, ok = chain_map(seq, x0 + cx*w/S, y0 + cy*h/S)
    u = (xb-X0)*S/W_; v_ = (yb-Y0)*S/H_
    if FL: u = S-u
    gx = np.floor(u/P).astype(int); gy = np.floor(v_/P).astype(int)
    ok &= (gx >= 0) & (gx < G) & (gy >= 0) & (gy < G)
    out = np.full(G*G, -1, np.int64)
    if ok.sum() >= a.corr_min: out[ok] = (gy*G+gx)[ok]
    return out
track_of = None
BM = np.load(a.boat_masks, mmap_mode="r") if a.boat_masks else None
def view_token_mask(i, g):
    """Boat/not-boat per token of a view with geometry g over raw crop i (nearest sample of the packed mask)."""
    m = np.unpackbits(BM[i])[:R*R].reshape(R, R); x0, y0, w, h, fl = g
    c = (np.arange(G)+0.5)*P; cy, cx = np.meshgrid(c, c, indexing="ij"); cx = cx.ravel(); cy = cy.ravel()
    if fl: cx = S-cx
    xr = np.clip((x0 + cx*w/S).astype(int), 0, R-1); yr = np.clip((y0 + cy*h/S).astype(int), 0, R-1)
    return m[yr, xr].astype(bool)
def flow_matches(imA, imB, gA, gB):
    """For every token of view 1 (geometry gA over raw frame A) the index of the token of view 2 (gB over raw
    frame B) that shows the same physical point, by DIS optical flow A->B with a forward-backward check, or -1.
    Water fails the check (its texture moves), so matches land on the boat without any mask."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ga, gb = cv2.cvtColor(imA, cv2.COLOR_BGR2GRAY), cv2.cvtColor(imB, cv2.COLOR_BGR2GRAY)
    fab = dis.calc(ga, gb, None); fba = dis.calc(gb, ga, None)
    x0, y0, w, h, fl = gA; X0, Y0, W_, H_, FL = gB
    c = (np.arange(G)+0.5)*P; cy, cx = np.meshgrid(c, c, indexing="ij"); cx = cx.ravel(); cy = cy.ravel()
    if fl: cx = S-cx
    xa = x0 + cx*w/S; ya = y0 + cy*h/S
    def samp(f, x, y):
        return cv2.remap(f, x.astype(np.float32).reshape(1, -1), y.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0]
    d = samp(fab, xa, ya); xb = xa + d[:, 0]; yb = ya + d[:, 1]
    back = samp(fba, np.clip(xb, 0, R-1), np.clip(yb, 0, R-1)); err = np.hypot(xb+back[:, 0]-xa, yb+back[:, 1]-ya)
    ok = (err < 2.0) & (xb >= 0) & (xb < R) & (yb >= 0) & (yb < R)
    u = (xb-X0)*S/W_; v_ = (yb-Y0)*S/H_
    if FL: u = S-u
    gx = np.floor(u/P).astype(int); gy = np.floor(v_/P).astype(int)
    ok &= (gx >= 0) & (gx < G) & (gy >= 0) & (gy < G)
    out = np.full(G*G, -1, np.int64)
    if ok.sum() >= a.corr_min: out[ok] = (gy*G+gx)[ok]
    return out

def block_mask(n, lo, hi):
    """Block-wise token masks, (n, G*G) bool, iBOT style."""
    M = np.zeros((n, G, G), bool)
    for i in range(n):
        target = rng.uniform(lo, hi)*G*G
        while M[i].sum() < target:
            bh = rng.integers(2, 7); bw = rng.integers(2, 7)
            y = rng.integers(0, G-bh+1); x = rng.integers(0, G-bw+1); M[i, y:y+bh, x:x+bw] = True
    return M.reshape(n, -1)

class Head(nn.Module):
    def __init__(self, d=384, K=4096, bottleneck=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, 2048), nn.GELU(), nn.Linear(2048, 2048), nn.GELU(), nn.Linear(2048, bottleneck))
        self.proto = nn.utils.weight_norm(nn.Linear(bottleneck, K, bias=False)); self.proto.weight_g.data.fill_(1); self.proto.weight_g.requires_grad = False
    def forward(self, x): return self.proto(F.normalize(self.mlp(x), dim=-1))

def build():
    m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", source="github", verbose=False)
    return m
student = build().to(dev); teacher = build().to(dev)
teacher.load_state_dict(student.state_dict())
for p_ in teacher.parameters(): p_.requires_grad = False
for p_ in student.parameters(): p_.requires_grad = False
for blk in student.blocks[-a.unfreeze:]:
    for p_ in blk.parameters(): p_.requires_grad = True
for p_ in list(student.norm.parameters()) + [student.mask_token]: p_.requires_grad = True
hs_cls, hs_patch = Head(K=a.K).to(dev), Head(K=a.K).to(dev)
ht_cls, ht_patch = Head(K=a.K).to(dev), Head(K=a.K).to(dev)
ht_cls.load_state_dict(hs_cls.state_dict()); ht_patch.load_state_dict(hs_patch.state_dict())
for h in (ht_cls, ht_patch):
    for p_ in h.parameters(): p_.requires_grad = False
if a.anchor_stock > 0:
    stock = build().to(dev).eval()
    for p_ in stock.parameters(): p_.requires_grad = False
    adapter = nn.Linear(384, 384, bias=False).to(dev); nn.init.eye_(adapter.weight)
proj_s = nn.Sequential(nn.Linear(384, 384), nn.GELU(), nn.Linear(384, 128)).to(dev); proj_t = copy.deepcopy(proj_s)
for p_ in proj_t.parameters(): p_.requires_grad = False
params = [p_ for p_ in student.parameters() if p_.requires_grad] + list(hs_cls.parameters()) + list(hs_patch.parameters()) + list(proj_s.parameters()) + (list(adapter.parameters()) if a.anchor_stock > 0 else [])
# The first A100 run collapsed to exactly uniform output (loss = 2 ln K) within
# 150 steps: head lr 10x the backbone plus weight decay on the heads let the
# bottleneck shrink to zero while the teacher was still near-uniform, after
# which the gradient is zero and nothing recovers. DINO's recipe guards against
# exactly this: same lr everywhere, no decay on the head, prototype layer frozen
# for the first epoch.
opt = torch.optim.AdamW([{"params": [p_ for p_ in student.parameters() if p_.requires_grad], "lr": a.lr, "weight_decay": 0.04},
                         {"params": list(hs_cls.parameters()) + list(hs_patch.parameters()) + list(proj_s.parameters()) + (list(adapter.parameters()) if a.anchor_stock > 0 else []), "lr": a.lr, "weight_decay": 0.0}])
def geo3d_loss(zs, zt, pa, xa, pb, xb):
    """soft InfoNCE: target over view-B tokens ~ exp(-|xa - xb|^2 / 2 sigma^2) for the same part, 0 across parts.
    Far-apart points are explicit negatives even if they look alike; near points are soft positives."""
    xa = xa[..., :3]; xb = xb[..., :3]
    zs = F.normalize(zs.float(), dim=-1); zt = F.normalize(zt.float(), dim=-1); logits = torch.einsum("btd,bsd->bts", zs, zt)/a.corr_tau
    d2 = ((xa[:, :, None, :] - xb[:, None, :, :])**2).sum(-1); same = (pa[:, :, None] == pb[:, None, :]) & (pa[:, :, None] > 0)
    w = torch.exp(-d2/(2*a.geo3d_sigma**2))*same; ws = w.sum(-1); ok = ws > 0.05
    lsm = F.log_softmax(logits, -1); loss = logits.sum()*0; n_ = int(ok.sum())
    if ok.sum() > 0:
        tgt = w/ws.clamp(min=1e-6)[..., None]; loss = loss + (-(tgt*lsm).sum(-1))[ok].mean()
    if a.bg_weight > 0:   # background (water) queries: uniform target over the other view's background tokens
        bgb = (pb == 0).float(); okb = (pa == 0) & (bgb.sum(-1, keepdim=True) > 0)
        if okb.sum() > 0:
            tb = bgb/bgb.sum(-1, keepdim=True).clamp(min=1); loss = loss + a.bg_weight*(-(tb[:, None, :]*lsm).sum(-1))[okb].mean()
    return loss, n_
ROWS = torch.arange(G*G, device="cuda")//G
def rep_loss(fs, ft, pa, xa, pb, xb):
    """misfire penalty in backbone space: for each fitted query token, positive = its most similar TRUE match in the
    other view (same part, within 0.25 m); every far token (same part beyond rep_far, or a different part) must sit
    rep_margin below it. The top-k worst violations per query are averaged; same-rung far tokens weigh (1 + rep_rung)."""
    xa = xa[..., :3]; xb = xb[..., :3]
    fs = F.normalize(fs.float(), dim=-1); ft = F.normalize(ft.float(), dim=-1); sim = torch.einsum("btd,bsd->bts", fs, ft)
    d2 = ((xa[:, :, None, :] - xb[:, None, :, :])**2).sum(-1); va = pa > 0; vb = pb > 0
    samep = pa[:, :, None] == pb[:, None, :]
    near = samep & (d2 < 0.25**2) & va[:, :, None] & vb[:, None, :]
    far = ((~samep) | (d2 > a.rep_far**2)) & va[:, :, None] & vb[:, None, :]
    q = va & near.any(-1)
    if q.sum() == 0: return sim.sum()*0, 0.0
    pos = sim.masked_fill(~near, -2).max(-1).values
    rung = ((ROWS[:, None] - ROWS[None, :]).abs() <= 2).float()[None]
    viol = F.relu(sim - pos[..., None] + a.rep_margin)*far*(1 + a.rep_rung*rung)
    top = viol.topk(min(a.rep_topk, viol.shape[-1]), dim=-1).values.mean(-1)
    misfire = float(((sim.masked_fill(~far, -2).max(-1).values > pos) & q).float().sum()/q.sum())
    return top[q].mean(), misfire
ADJ = None
def region_loss(fs, ft, ra, rb, pa, pb):
    """SupCon over the WHOLE batch: anchors = labelled student tokens of view a (all boats), keys = labelled teacher tokens
    of view b (all boats; a different boat per pair). Positive = same mesh region (water = region 0). Plus a hinge that
    keeps different parts (and boat vs water) below part_cos."""
    fa = F.normalize(fs.float(), dim=-1).reshape(-1, fs.shape[-1]); fb = F.normalize(ft.float(), dim=-1).reshape(-1, ft.shape[-1])
    ra = ra.reshape(-1); rb = rb.reshape(-1); pa = pa.reshape(-1); pb = pb.reshape(-1)
    ia = (ra >= 0).nonzero()[:, 0]; ib_ = (rb >= 0).nonzero()[:, 0]
    if len(ia) < 16 or len(ib_) < 16: return fs.sum()*0, 0.0
    def sub(ix, r_, n):   # water capped at a third of the sample
        w = ix[r_[ix] == 0]; b = ix[r_[ix] > 0]; nw = min(len(w), n//3); w = w[torch.randperm(len(w), device=w.device)[:nw]]
        b = b[torch.randperm(len(b), device=b.device)[:n - nw]]; return torch.cat([b, w])
    ia = sub(ia, ra, 1536); ib_ = sub(ib_, rb, 4096)
    sim = fa[ia] @ fb[ib_].T; pos = (ra[ia][:, None] == rb[ib_][None, :]).float()
    nbr = ADJ[ra[ia]][:, rb[ib_]] if ADJ is not None else torch.zeros_like(pos, dtype=torch.bool)
    lsm = F.log_softmax((sim/a.reg_tau).masked_fill(nbr, -1e4), -1); npos = pos.sum(-1); ok = npos > 0
    l = (-(lsm*pos).sum(-1)/npos.clamp(min=1))[ok].mean() if ok.any() else sim.sum()*0
    acc = float(((sim.argmax(-1)[:, None] == torch.arange(len(ib_), device=sim.device)[None]) & (pos > 0)).any(-1).float()[ok].mean()) if ok.any() else 0.0
    if ADJ is not None and a.nbr_weight > 0:
        far = (1 - pos)*(~nbr).float(); nb_ = nbr.float()
        s_same = (sim*pos).sum(-1)/pos.sum(-1).clamp(min=1); s_nbr = (sim*nb_).sum(-1)/nb_.sum(-1).clamp(min=1); s_far = (sim*far).sum(-1)/far.sum(-1).clamp(min=1)
        has = ok & (nb_.sum(-1) > 0) & (far.sum(-1) > 0) & (ra[ia] > 0)
        if has.any(): l = l + a.nbr_weight*(F.relu(a.nbr_m1 - (s_same - s_nbr)) + F.relu(a.nbr_m2 - (s_nbr - s_far)))[has].mean()
    if a.part_margin > 0:
        diffp = (pa[ia][:, None] != pb[ib_][None, :]).float()
        l = l + a.part_margin*(F.relu(sim - a.part_cos)*diffp).sum()/diffp.sum().clamp(min=1)
    return l, acc
def corr_loss(zs, zt, mt, bq=None, bt=None):
    """zs: student tokens (B,T,D) of view a; zt: teacher tokens (B,T,D) of view b; mt: (B,T) index into view b or -1.
    Each matched student token must pick ITS match out of all tokens of the same boat in view b (InfoNCE, tau 0.1)."""
    zs = F.normalize(zs.float(), dim=-1); zt = F.normalize(zt.float(), dim=-1)
    logits = torch.einsum("btd,bsd->bts", zs, zt)/a.corr_tau
    ok = mt >= 0
    if bq is not None:   # only boat points as queries, only boat tokens as candidates (the true partner must be boat)
        ok = ok & bq & torch.gather(bt, 1, mt.clamp(min=0))
        if not a.bg_candidates: logits = logits.masked_fill(~bt[:, None, :], -1e4)
    if ok.sum() == 0: return logits.sum()*0, 0.0
    ce = F.cross_entropy(logits[ok], mt[ok]); return ce, float(ok.float().mean())
l_rep = torch.zeros(()); misf = 0.0; l_reg = torch.zeros(()); reg_acc = 0.0
center_c = torch.zeros(1, a.K, device=dev); center_p = torch.zeros(1, a.K, device=dev)
step0 = 0
if a.resume and os.path.exists(a.resume):
    ck = torch.load(a.resume, map_location=dev)
    student.load_state_dict(ck["student"]); teacher.load_state_dict(ck["teacher"]); hs_cls.load_state_dict(ck["hs_cls"]); hs_patch.load_state_dict(ck["hs_patch"])
    ht_cls.load_state_dict(ck["ht_cls"]); ht_patch.load_state_dict(ck["ht_patch"]); center_c = ck["center_c"]; center_p = ck["center_p"]; step0 = ck["step"]
    if "proj_s" in ck: proj_s.load_state_dict(ck["proj_s"]); proj_t.load_state_dict(ck["proj_t"])
    print(f"resumed at step {step0}", flush=True)
elif a.init and "student" not in torch.load(a.init, map_location="cpu"):
    ck = torch.load(a.init, map_location=dev); student.load_state_dict(ck["teacher"]); teacher.load_state_dict(ck["teacher"])
    print(f"initialised BACKBONE from teacher-only snapshot {a.init} (its step {ck.get('step')}); heads and projector fresh", flush=True)
elif a.init:
    ck = torch.load(a.init, map_location=dev)
    student.load_state_dict(ck["student"]); teacher.load_state_dict(ck["teacher"]); hs_cls.load_state_dict(ck["hs_cls"]); hs_patch.load_state_dict(ck["hs_patch"])
    ht_cls.load_state_dict(ck["ht_cls"]); ht_patch.load_state_dict(ck["ht_patch"]); center_c = ck["center_c"]; center_p = ck["center_p"]
    if "proj_s" in ck: proj_s.load_state_dict(ck["proj_s"]); proj_t.load_state_dict(ck["proj_t"])
    print(f"initialised from {a.init} (its step {ck['step']}); schedule starts at 0", flush=True)
scaler = torch.cuda.amp.GradScaler(enabled=a.amp)

partner = None
if a.pair == "track":
    import pickle, collections
    keys = pickle.load(open(a.keys, "rb")); by = collections.defaultdict(list)
    # keys are (window, frame, object): a TRACK is (window, object), ordered by frame. Grouping by (window, frame)
    # -- the first version -- paired different boats in the same frame.
    SEGA = np.load(a.segments) if a.segments else None
    for i_, k_ in enumerate(keys): by[(int(SEGA[i_]),) if SEGA is not None else (k_[0], k_[2])].append(i_)
    partner = []
    for i_, k_ in enumerate(keys):
        tr = sorted(by[(int(SEGA[i_]),) if SEGA is not None else (k_[0], k_[2])], key=lambda q: keys[q][1]); p_ = tr.index(i_)
        cand = [q for q in tr if q != i_] if (not a.corr or a.corr_chain) else [q for q in tr[max(0, p_-a.corr_near):p_+a.corr_near+1] if q != i_]
        partner.append(np.array([q for q in cand if q not in EXCL], dtype=np.int64))
    want_geom = a.corr
    track_of = {i_: sorted(by[(int(SEGA[i_]),) if SEGA is not None else (k_[0], k_[2])], key=lambda q: keys[q][1]) for i_, k_ in enumerate(keys)}
    if a.corr and a.flow_cache:
        FLOW, HOP = build_flow_cache(a.flow_cache, [sorted(v, key=lambda q: keys[q][1]) for v in by.values() if len(v) > 1])
        print(f"flow cache: {len(HOP)} adjacent pairs", flush=True)
    print(f"track pairs: {sum(len(p_) > 0 for p_ in partner)}/{N} crops have another frame of the same boat", flush=True)
def _worker_init(_):
    cv2.setNumThreads(1); torch.set_num_threads(1)
GEO = None
if a.geo_pairs:
    _g = np.load(a.geo_pairs); GEO = dict(crops=_g["crops"].astype(np.int64), pts=_g["pts"], yaw=_g["yaw"])
    _kk = pickle.load(open(a.keys, "rb")); GEO["track"] = np.array([hash((_kk[c][0], _kk[c][2])) for c in GEO["crops"]])
    print(f"geometry pairs: {len(GEO['crops'])} pinned views, p = {a.geo_p}", flush=True)
def raw_to_token(pts, g):
    """hull-crop pixels -> token index in a view with geometry g (-1 outside)."""
    x0, y0, w, h, fl = g; u = (pts[:, 0] - x0)*S/w; v_ = (pts[:, 1] - y0)*S/h
    if fl: u = S - u
    gx = np.floor(u/P).astype(int); gy = np.floor(v_/P).astype(int); okk = (gx >= 0) & (gx < G) & (gy >= 0) & (gy < G) & ~np.isnan(pts[:, 0])
    out = np.full(len(pts), -1, np.int64); out[okk] = (gy*G + gx)[okk]; return out
def geo_sample(r):
    n = len(GEO["crops"])
    for _ in range(20):
        i, j = int(r.integers(0, n)), int(r.integers(0, n))
        if GEO["track"][i] == GEO["track"][j]: continue
        dy = abs((GEO["yaw"][i] - GEO["yaw"][j] + 180) % 360 - 180)
        if dy >= a.geo_dyaw: break
    ci, cj = int(GEO["crops"][i]), int(GEO["crops"][j])
    (v1, g1), (v2, g2) = view(np.ascontiguousarray(X[ci])), view(np.ascontiguousarray(X[cj]))
    t1, t2 = raw_to_token(GEO["pts"][i], g1), raw_to_token(GEO["pts"][j], g2)
    m12 = np.full(G*G, -1, np.int64); m21 = np.full(G*G, -1, np.int64); both = (t1 >= 0) & (t2 >= 0)
    m12[t1[both]] = t2[both]; m21[t2[both]] = t1[both]
    out = (v1, v2, m12, m21)
    return out + ((view_token_mask(ci, g1), view_token_mask(cj, g2)) if BM is not None else ())
G3 = None
if a.geo3d:
    _z = np.load(a.geo3d); G3 = dict(crops=_z["crops"].astype(np.int64), part=_z["part"], xyz=_z["xyz"].astype(np.float32))
    _sg = np.load(a.segments) if a.segments else np.arange(N); G3["seg"] = _sg[G3["crops"]]
    if "reg" in _z.files: G3["reg"] = _z["reg"].astype(np.int16); print(f"geo3d region ids: {int(G3['reg'].max())} regions + water", flush=True)
    if a.adjacency: ADJ = torch.tensor(np.load(a.adjacency), device="cuda"); print(f"region adjacency: {int(ADJ.sum()) // 2} neighbour pairs", flush=True)
    if a.geo3d_bal:
        G3["bin"] = _z["bin"].astype(np.int64); G3["bins"] = sorted(set(G3["bin"].tolist())); _nb = np.array([np.sum(G3["bin"] == b) for b in G3["bins"]], float)
        G3["bw"] = np.sqrt(_nb)/np.sqrt(_nb).sum(); G3["byb"] = {b: np.nonzero(G3["bin"] == b)[0] for b in G3["bins"]}
        print("geo3d heading bins (deg: views, sample share): " + "  ".join(f"{b*30}: {int(n)} {w:.2f}" for b, n, w in zip(G3["bins"], _nb, G3["bw"])), flush=True)
    print(f"geo3d pairs: {len(G3['crops'])} fitted FJ views, p = {a.geo3d_p}, sigma {a.geo3d_sigma} m", flush=True)
def view_coords(n, g):
    """part / xyz for each token of a view with geometry g over raw crop G3 entry n (nearest raw token)."""
    x0, y0, w, h, fl = g; c_ = (np.arange(G) + 0.5)*P; cy, cx = np.meshgrid(c_, c_, indexing="ij"); cx = cx.ravel(); cy = cy.ravel()
    if fl: cx = S - cx
    rx = np.clip(((x0 + cx*w/S)/7.0).astype(int), 0, 31); ry = np.clip(((y0 + cy*h/S)/7.0).astype(int), 0, 31); k = ry*32 + rx
    rg = G3["reg"][n][k].astype(np.float32) if "reg" in G3 else -np.ones(len(k), np.float32)
    return G3["part"][n][k].astype(np.int64), np.concatenate([G3["xyz"][n][k].astype(np.float32), rg[:, None]], 1)
def geo3d_sample(r):
    n_ = len(G3["crops"])
    for _ in range(20):
        if a.geo3d_bal:
            bi = G3["bins"][r.choice(len(G3["bins"]), p=G3["bw"])]; i = int(r.choice(G3["byb"][bi]))
            if r.random() < 0.7 and len(G3["bins"]) > 1:
                ob = [b for b in G3["bins"] if b != bi]; w_ = np.array([G3["bw"][G3["bins"].index(b)] for b in ob]); bj = ob[r.choice(len(ob), p=w_/w_.sum())]
            else: bj = bi
            j = int(r.choice(G3["byb"][bj]))
        else: i, j = int(r.integers(0, n_)), int(r.integers(0, n_))
        if G3["seg"][i] != G3["seg"][j]: break
    (v1, g1), (v2, g2) = view(np.ascontiguousarray(X[G3["crops"][i]])), view(np.ascontiguousarray(X[G3["crops"][j]]))
    p1, x1 = view_coords(i, g1); p2, x2 = view_coords(j, g2); neg = -np.ones(G*G, np.int64)
    out = (v1, v2, neg, neg)
    if BM is not None: out = out + (view_token_mask(int(G3["crops"][i]), g1), view_token_mask(int(G3["crops"][j]), g2))
    return out + (p1, x1.astype(np.float32), p2, x2.astype(np.float32))
EMPTY_P = -np.ones(G*G, np.int64); EMPTY_X = np.concatenate([np.zeros((G*G, 3), np.float32), -np.ones((G*G, 1), np.float32)], 1)
class Views(torch.utils.data.Dataset):
    def __len__(self): return 10**9
    def __getitem__(self, i):
        out = self._get(i)
        if G3 is not None and len(out) < 10: out = tuple(out) + (EMPTY_P, EMPTY_X, EMPTY_P, EMPTY_X)
        return out
    def _get(self, i):
        r = np.random.default_rng((i*7919 + os.getpid()) % (2**32))
        global rng; rng = r
        if G3 is not None and a.corr and r.random() < a.geo3d_p: return geo3d_sample(r)
        if GEO is not None and a.corr and r.random() < a.geo_p: return geo_sample(r)
        j = int(ALLOWED[min(np.searchsorted(CUM, r.random()), len(ALLOWED)-1)]); j2 = j
        if partner is not None and len(partner[j]): j2 = int(r.choice(partner[j]))
        if not a.corr: return view(X[j]), view(X[j2])
        A = np.ascontiguousarray(X[j]); B = np.ascontiguousarray(X[j2])
        (v1, g1), (v2, g2) = view(A), view(B)
        if FLOW is not None and j2 != j:
            tr = track_of[j]; p1, p2 = tr.index(j), tr.index(j2); path = tr[min(p1, p2):max(p1, p2)+1]
            if p1 > p2: path = path[::-1]
            out = (v1, v2, chain_matches_idx(path, g1, g2), chain_matches_idx(path[::-1], g2, g1))
            return out + ((view_token_mask(j, g1), view_token_mask(j2, g2)) if BM is not None else ())
        if a.corr_chain and j2 != j:
            tr = track_of[j]; p1, p2 = tr.index(j), tr.index(j2); path = tr[min(p1, p2):max(p1, p2)+1]
            seq = [np.ascontiguousarray(X[q]) for q in path]
            if p1 > p2: seq = seq[::-1]
            out = (v1, v2, chain_matches(seq, g1, g2), chain_matches(seq[::-1], g2, g1))
            return out + ((view_token_mask(j, g1), view_token_mask(j2, g2)) if BM is not None else ())
        out = (v1, v2, flow_matches(A, B, g1, g2), flow_matches(B, A, g2, g1))
        return out + ((view_token_mask(j, g1), view_token_mask(j2, g2)) if BM is not None else ())
loader = iter(torch.utils.data.DataLoader(Views(), batch_size=a.bs, num_workers=a.workers, persistent_workers=a.workers > 0, worker_init_fn=_worker_init, prefetch_factor=4 if a.workers > 0 else None))
rng = np.random.default_rng(0)
def entropy(p): return float(-(p*torch.log(p.clamp_min(1e-9))).sum(-1).mean())
def prep(x): return (torch.from_numpy(np.ascontiguousarray(x[..., ::-1])).to(dev).permute(0, 3, 1, 2).float()/255.0 - mean)/std
def tdist(logits, center, temp): return F.softmax((logits - center)/temp, dim=-1)
def sdist(logits, temp): return F.log_softmax(logits/temp, dim=-1)

for step in range(step0, a.steps):
    batch = next(loader); b1, b2 = batch[0], batch[1]; v1 = b1.numpy(); v2 = b2.numpy()
    if a.corr: mt12 = batch[2].to(dev); mt21 = batch[3].to(dev)
    bm1 = batch[4].to(dev) if (a.corr and len(batch) > 4) else None; bm2 = batch[5].to(dev) if (a.corr and len(batch) > 5) else None
    if G3 is not None: gp1, gx1, gp2, gx2 = (batch[6].to(dev), batch[7].to(dev), batch[8].to(dev), batch[9].to(dev))
    m1 = torch.from_numpy(block_mask(a.bs, a.mask_lo, a.mask_hi)).to(dev); m2 = torch.from_numpy(block_mask(a.bs, a.mask_lo, a.mask_hi)).to(dev)
    x1, x2 = prep(v1), prep(v2)
    frac = (step-step0)/max(a.steps-step0, 1); mom = 0.996 + (1-0.996)*frac; tt = 0.04 + 0.03*min(1, step/1000)
    with torch.no_grad():
        teacher.eval()
        t1 = teacher.forward_features(x1); t2 = teacher.forward_features(x2)
        tc1, tc2 = ht_cls(t1["x_norm_clstoken"]), ht_cls(t2["x_norm_clstoken"])
        tp1, tp2 = ht_patch(t1["x_norm_patchtokens"]), ht_patch(t2["x_norm_patchtokens"])
        pc1, pc2 = tdist(tc1, center_c, tt), tdist(tc2, center_c, tt)
        pp1, pp2 = tdist(tp1, center_p, tt), tdist(tp2, center_p, tt)
    student.train()
    with torch.autocast("cuda", enabled=a.amp):
        s1 = student.forward_features(x1, masks=m1); s2 = student.forward_features(x2, masks=m2)
        sc1, sc2 = hs_cls(s1["x_norm_clstoken"]), hs_cls(s2["x_norm_clstoken"])
        sp1, sp2 = hs_patch(s1["x_norm_patchtokens"]), hs_patch(s2["x_norm_patchtokens"])
        # DINO: student view 1 predicts teacher view 2 and vice versa
        l_cls = -(pc2*sdist(sc1, 0.1)).sum(-1).mean() - (pc1*sdist(sc2, 0.1)).sum(-1).mean()
        # iBOT: masked student patches predict the teacher's SAME-view patch
        lp1 = -(pp1*sdist(sp1, 0.1)).sum(-1); lp2 = -(pp2*sdist(sp2, 0.1)).sum(-1)
        l_patch = (lp1*m1).sum()/m1.sum().clamp(min=1) + (lp2*m2).sum()/m2.sum().clamp(min=1)
        loss = 0.5*l_cls + 0.5*l_patch
        l_corr = torch.zeros((), device=dev); frac_m = 0.0
        if a.anchor_stock > 0:
            with torch.no_grad(): st1 = F.normalize(stock.forward_features(x1)["x_norm_patchtokens"].float(), dim=-1)
            sa = F.normalize(adapter(s1["x_norm_patchtokens"].float()), dim=-1); keep_ = ~m1
            l_anc = ((1 - (sa*st1).sum(-1))*keep_).sum()/keep_.sum().clamp(min=1); loss = loss + a.anchor_stock*l_anc
        if a.corr:
            with torch.no_grad(): zt1 = proj_t(t1["x_norm_patchtokens"]); zt2 = proj_t(t2["x_norm_patchtokens"])
            c12, f12 = corr_loss(proj_s(s1["x_norm_patchtokens"]), zt2, mt12, bm1, bm2); c21, f21 = corr_loss(proj_s(s2["x_norm_patchtokens"]), zt1, mt21, bm2, bm1)
            l_corr = 0.5*(c12+c21); frac_m = 0.5*(f12+f21); loss = loss + a.corr_w*l_corr
            if G3 is not None and (gp1 > 0).any():
                g12, n12 = geo3d_loss(proj_s(s1["x_norm_patchtokens"]), zt2, gp1, gx1, gp2, gx2); g21, n21 = geo3d_loss(proj_s(s2["x_norm_patchtokens"]), zt1, gp2, gx2, gp1, gx1)
                l_g3 = 0.5*(g12 + g21); loss = loss + a.corr_w*l_g3
                if a.rep_weight > 0:
                    r12, mf12 = rep_loss(s1["x_norm_patchtokens"], t2["x_norm_patchtokens"], gp1, gx1, gp2, gx2); r21, mf21 = rep_loss(s2["x_norm_patchtokens"], t1["x_norm_patchtokens"], gp2, gx2, gp1, gx1)
                    l_rep = 0.5*(r12 + r21); loss = loss + a.rep_weight*l_rep; misf = 0.5*(mf12 + mf21)
                if a.reg_weight > 0:
                    q12, ra12 = region_loss(s1["x_norm_patchtokens"], t2["x_norm_patchtokens"], gx1[..., 3].long(), gx2[..., 3].long(), gp1, gp2)
                    q21, ra21 = region_loss(s2["x_norm_patchtokens"], t1["x_norm_patchtokens"], gx2[..., 3].long(), gx1[..., 3].long(), gp2, gp1)
                    l_reg = 0.5*(q12 + q21); loss = loss + a.reg_weight*l_reg; reg_acc = 0.5*(ra12 + ra21)
            else: l_g3 = torch.zeros((), device=dev)
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
    if step < a.freeze_last:
        for h in (hs_cls, hs_patch):
            for p_ in h.proto.parameters(): p_.grad = None
    torch.nn.utils.clip_grad_norm_(params, 3.0); scaler.step(opt); scaler.update()
    with torch.no_grad():
        for ps, pt in zip(student.parameters(), teacher.parameters()): pt.mul_(mom).add_(ps.detach(), alpha=1-mom)
        for hs_, ht_ in ((hs_cls, ht_cls), (hs_patch, ht_patch), (proj_s, proj_t)):
            for ps, pt in zip(hs_.parameters(), ht_.parameters()): pt.mul_(mom).add_(ps.detach(), alpha=1-mom)
        center_c = 0.9*center_c + 0.1*torch.cat([tc1, tc2]).mean(0, keepdim=True)
        center_p = 0.9*center_p + 0.1*torch.cat([tp1, tp2]).reshape(-1, a.K).mean(0, keepdim=True)
    if step % 50 == 0:
        with torch.no_grad():
            Ht = entropy(pc1); Hs = entropy(F.softmax(sc1.float()/0.1, dim=-1)); zn = float(F.normalize(hs_cls.mlp(s1["x_norm_clstoken"].float()), dim=-1).norm(dim=-1).mean())
            bn = float(hs_cls.mlp(s1["x_norm_clstoken"].float()).norm(dim=-1).mean())
        print(f"step {step:5d}  loss {float(loss):.3f}  cls {float(l_cls):.3f}  patch {float(l_patch):.3f}  "
              f"H_teacher {Ht:.2f}  H_student {Hs:.2f} (lnK {math.log(a.K):.2f})  |bottleneck| {bn:.3f}  "
              + (f"corr {float(l_corr):.3f} matched {frac_m:.2f}  " if a.corr else "") + (f"anchor {float(l_anc):.3f}  " if a.anchor_stock > 0 else "") + (f"geo3d {float(l_g3):.3f}  " if G3 is not None else "") + (f"misfire-pen {float(l_rep):.3f} misfire {misf:.2f}  " if a.rep_weight > 0 else "") + (f"region {float(l_reg):.3f} region-nn-acc {reg_acc:.2f}  " if a.reg_weight > 0 else "") + f"mom {mom:.4f}  {time.time()-t0:.0f}s", flush=True)
    if (step+1) % a.save_every == 0 or step+1 == a.steps:
        torch.save(dict(student=student.state_dict(), teacher=teacher.state_dict(), hs_cls=hs_cls.state_dict(), hs_patch=hs_patch.state_dict(),
                        ht_cls=ht_cls.state_dict(), proj_s=proj_s.state_dict(), proj_t=proj_t.state_dict(), ht_patch=ht_patch.state_dict(), center_c=center_c, center_p=center_p, step=step+1), a.out)
        # numbered teacher-only snapshot too, so the embedding maps can be drawn per checkpoint afterwards
        torch.save(dict(teacher=teacher.state_dict(), step=step+1), a.out.replace(".pt", f"_s{step+1:05d}.pt"))
        print(f"saved {a.out} at step {step+1}", flush=True)
