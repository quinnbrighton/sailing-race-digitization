"""REGISTER VERSION of ibot_boats.py. Three of DINOv3's four register tokens are given meanings:
  slot 0 frame register  : log drone height, log focal length            (from the no-buoy camera solve)
  slot 1 position register: x, waterline y, log box height in the frame  (x mirrors with the view flip)
  slot 2 boat register   : the teacher's summary of ANOTHER frame of the same boat (a track memory)
  slot 3                 : left free, as in stock DINOv3
Each register is GIVEN on a random --reg-given share of student views (its value is added to the token through a
zero-initialised linear map) and HELD OUT on the rest (a learned "held out" vector is added instead). From its final
token the student must predict every held-out register with a confidence: frame and position as mean + log-variance
(Gaussian NLL), the boat as an embedding + log-scale on its cosine error. The teacher always gets frame and position;
its boat register comes from a third frame of the track. The numbered snapshot's "teacher" has the held-out vectors
folded into its register tokens, so it is a stock-format DINOv3 = "all registers held out" for every existing tool;
the register maps and heads are saved under "registers".

Original description:
Self-supervised continuation of DINOv2 on boat crops. No labels anywhere.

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
ap.add_argument("--mask-boat", type=float, default=0.0, help="extra masking aimed at the boat: add blocks centred on boat tokens until this share of each view's boat tokens is hidden (needs --boat-masks and --corr)")
ap.add_argument("--far-w", type=float, default=0.0, help="weight of the farthest-seen push: two boat tokens are followed through EVERY frame of the track (chained flow); their cosine must stay under exp(-d/--far-sigma), d = the LARGEST distance they are ever seen at, in boat heights (needs --flow-cache, --boat-masks)")
ap.add_argument("--far-sigma", type=float, default=0.25); ap.add_argument("--far-frames", type=int, default=24, help="most frames of the track a token is followed into")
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
ap.add_argument("--ref-arch", choices=["", "v2", "v3"], default="", help="architecture of the FROZEN stock reference used by --sep-local / --sep-track (default: same as --arch). v2 with --arch v3: the view is resized so both models give the same token grid")
ap.add_argument("--arch", choices=["v2", "v3"], default="v2", help="v2: DINOv2 ViT-S/14. v3: DINOv3 ViT-S/16 (4 register tokens, rotary positions) through dino_compat")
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
ap.add_argument("--sep-track", type=float, default=0.0, help="weight of sep_loss.seen_apart_loss: neighbours here whose flow partners are >= --sep-far tokens apart in the other frame must have codes at least as different as the teacher's there")
ap.add_argument("--metric-w", type=float, default=0.0, help="weight of sep_loss.track_metric_loss: always-adjacent tokens pull together, tokens seen far apart push apart, only along differences the FROZEN reference shows in both frames"); ap.add_argument("--metric-push", type=float, default=1.0); ap.add_argument("--metric-shrink", type=float, default=0.5); ap.add_argument("--metric-gain", type=float, default=1.0); ap.add_argument("--metric-reach", type=float, default=10.0); ap.add_argument("--metric-prior", type=float, default=0.0, help="weak prior: random token pairs keep the frozen model's cosine")
ap.add_argument("--sep-local", type=float, default=0.0, help="weight of sep_loss.local_structure_loss: neighbours the frozen stock model tells apart must stay at least that far apart (cannot be absorbed by an adapter)")
ap.add_argument("--colour-w", type=float, default=0.0, help="weight of colour_sep.colour_sep_loss: neighbouring patches whose own pixels differ in colour must not share a code"); ap.add_argument("--colour-floor", type=float, default=6.0); ap.add_argument("--colour-gap", type=float, default=0.5)
ap.add_argument("--boot", action="store_true", help="boot_match.boot_matches: where flow died, add mutual-nearest teacher matches gated by the affine map of the surviving flow matches"); ap.add_argument("--boot-radius", type=float, default=4.0); ap.add_argument("--boot-cos", type=float, default=0.6)
ap.add_argument("--freeze-mask-token", action="store_true", help="keep the mask token fixed so the backward pass stops at the first trainable block"); ap.add_argument("--own-fine", action="store_true", help="run the own-pixels test on half-patch (3.5 px) blocks; a token is water when >= 3 of its 4 blocks are"); ap.add_argument("--own-hole", type=float, default=0.0, help="> 0: any mask block this close to the open water's colour is water, even inside the boat (water seen through a gap)"); ap.add_argument("--own-water", action="store_true", help="own_water.kinds_own: shrink/grow the boat mask edge by each patch's own colour and texture against the view's open water"); ap.add_argument("--fine-match", action="store_true", help="fine_match.py: the teacher is run at 4 half-patch shifts and every student token picks its partner among 4096 teacher tokens 3.5 px apart (needs --flow-cache)"); ap.add_argument("--token-mask", default="", help="snapshot of a fine-tuned model, kept FROZEN: the boat/water boundary of the kinds is where ITS code stops being its water code (kind_loss.kinds_token)"); ap.add_argument("--token-thr", type=float, default=0.7, help="cosine to the water code at or above which a patch is open water"); ap.add_argument("--paste-w", type=float, default=0.0, help="paste_aug: lay another boat over / next to the tracked boat and ask the student's codes of the still-visible tracked boat to match the teacher's codes of the CLEAN view (needs --boat-masks)"); ap.add_argument("--paste-n", type=int, default=8, help="views per batch that get a pasted boat"); ap.add_argument("--early-lr-mult", type=float, default=1.0, help="learning-rate multiplier for the first --early-blocks student blocks (let them adapt without drifting)"); ap.add_argument("--early-blocks", type=int, default=6); ap.add_argument("--grad-ckpt", action="store_true", help="recompute each trainable student block's activations in the backward pass (less memory, slower; same maths)"); ap.add_argument("--focus-w", type=float, default=0.0, help="boat_focus: keep the tracked boat's tokens, swap everything else for another view's background (its tracked boat filled with water, other boats kept); the student's codes of the kept tokens must match the teacher's codes of the CLEAN view (needs --boat-masks)"); ap.add_argument("--attn-w", type=float, default=0.0, help="boat_focus: on the same pass, penalise the share of attention tracked-boat tokens pay to anything outside the tracked boat (trainable blocks only)"); ap.add_argument("--focus-n", type=int, default=8, help="views per batch in the background-swap pass"); ap.add_argument("--profile", action="store_true", help="time each part of a step (GPU-synchronised) and print the split every 50 steps")
ap.add_argument("--sep-far", type=float, default=5.0); ap.add_argument("--sep-margin", type=float, default=0.0)
ap.add_argument("--kinds", default="", help="kinds.npz (learn_mask.py + kinds.py): boat-mask head w, b and foreground kind centres C, all on stock tokens")
ap.add_argument("--kind-w", type=float, default=0.0, help="weight of kind_loss.kind_ce_loss: a linear head on student tokens names each patch's kind (crew and water included)")
ap.add_argument("--null-w", type=float, default=0.0, help="weight of kind_loss.null_loss: open water is pulled to ONE code; with it, the push-apart terms skip open-water tokens")
ap.add_argument("--null-tight", type=float, default=0.9)
ap.add_argument("--water-w", type=float, default=0.0, help="weight of kind_loss.water_offset_loss: water tokens say where they sit relative to the boat")
ap.add_argument("--reg-set", required=True, help="crops224_reg.npz (build_reg_set.py), rows in crop order")
ap.add_argument("--reg-given", type=float, default=0.5, help="share of student views in which each register is given")
ap.add_argument("--reg-w", type=float, default=0.2, help="weight of the held-out register prediction loss")
a = ap.parse_args()
dev = "cuda"; P = 16 if a.arch == "v3" else 14; R = 224; S = a.res; G = S//P; t0 = time.time()   # R: raw crop size; S: network input size
X = np.load(a.crops, mmap_mode="r"); N = len(X)
_rz = np.load(a.reg_set); assert len(_rz["cam_h"]) == N
_ex = set(np.load(a.exclude).tolist()) if a.exclude else set(); _tr = np.array([i not in _ex for i in range(N)])
_f = np.stack([np.log(_rz["cam_h"]), np.log(_rz["focal"])], 1).astype(np.float32)
REG_FM, REG_FS = _f[_tr].mean(0), _f[_tr].std(0) + 1e-6
_p = _rz["pos"].astype(np.float32); REG_PM, REG_PS = _p[_tr].mean(0), _p[_tr].std(0) + 1e-6; REG_PM[0] = 0.0   # x: scale only, so a flip is a sign change
REG_F = torch.from_numpy((_f - REG_FM)/REG_FS).cuda(); REG_P = torch.from_numpy((_p - REG_PM)/REG_PS).cuda()
print(f"registers: height {np.exp(REG_FM[0]):.1f} masts (sd x{np.exp(REG_FS[0]):.2f}), focal {np.exp(REG_FM[1]):.0f} px (sd x{np.exp(REG_FS[1]):.2f}); position sd {REG_PS.round(2).tolist()}", flush=True)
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
    if a.fine_match:                                                     # also the half-patch partner, packed with the coarse one
        fi, fok = fine_index(u, v_, G, P); ok &= fok
        if ok.sum() >= a.corr_min: out[ok] = pack(fi, gy*G+gx, G)[ok]
        return out
    if ok.sum() >= a.corr_min: out[ok] = (gy*G+gx)[ok]
    return out
HB = None
def boat_heights():
    """Height in raw pixels of the tracked boat's mask in every crop (rows it covers); the box height (0.8 of the crop) where the mask is nearly empty."""
    h = np.full(len(BM), 0.8*R, np.float32)
    for i in range(len(BM)):
        r = np.nonzero(np.unpackbits(BM[i])[:R*R].reshape(R, R).any(1))[0]
        if len(r) >= 28: h[i] = r[-1] - r[0] + 1
    return h
def track_coords(j, g, bm):
    """Where each boat token centre of a view of crop j sits in the frames of its track, walking outward both ways by chained flow
    (fb-checked on every hop): (far_frames, T, 2) in boat heights OF THAT FRAME (raw pixels / height of the tracked boat's mask there), NaN where lost. Slot 0 is the view's own frame."""
    x0, y0, w, h, fl = g; c = (np.arange(G)+0.5)*P; cy, cx = np.meshgrid(c, c, indexing="ij"); cx = cx.ravel(); cy = cy.ravel()
    if fl: cx = S-cx
    xa = x0 + cx*w/S; ya = y0 + cy*h/S; tr = track_of[j]; p = tr.index(j); out = np.full((a.far_frames, G*G, 2), np.nan, np.float32); out[0, :, 0] = xa; out[0, :, 1] = ya; n = 1
    sides = [tr[p:], tr[p::-1]]; live = [(xa.copy(), ya.copy(), bm.copy()), (xa.copy(), ya.copy(), bm.copy())]; q = [0, 0]
    while n < a.far_frames and (q[0] >= 0 or q[1] >= 0):                  # alternate sides so both directions get frames
        for s_ in (0, 1):
            if q[s_] < 0 or n >= a.far_frames: continue
            if q[s_]+1 >= len(sides[s_]): q[s_] = -1; continue
            x, y, ok = live[s_]; x, y, ok2 = chain_map_idx(sides[s_][q[s_]:q[s_]+2], x, y); ok = ok & ok2; live[s_] = (x, y, ok); q[s_] += 1
            if ok.sum() < 6: q[s_] = -1; continue
            out[n, ok, 0] = x[ok]/HB[sides[s_][q[s_]]]; out[n, ok, 1] = y[ok]/HB[sides[s_][q[s_]]]; n += 1
    out[0] /= HB[j]; return out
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
def boat_block_mask(M, bm, frac):
    """Add blocks centred on boat tokens until at least frac of each view's boat tokens is masked. M, bm: (n, G*G) bool."""
    M = M.reshape(-1, G, G).copy(); bm = bm.reshape(-1, G, G)
    for i in range(len(M)):
        ys, xs = np.nonzero(bm[i]); nb = len(ys)
        if nb < 4: continue
        for _ in range(200):
            if (M[i] & bm[i]).sum() >= frac*nb: break
            j = rng.integers(nb); bh = rng.integers(2, 7); bw = rng.integers(2, 7); y = int(np.clip(ys[j]-bh//2, 0, G-bh)); x = int(np.clip(xs[j]-bw//2, 0, G-bw)); M[i, y:y+bh, x:x+bw] = True
    return M.reshape(len(M), -1)

class Head(nn.Module):
    def __init__(self, d=384, K=4096, bottleneck=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, 2048), nn.GELU(), nn.Linear(2048, 2048), nn.GELU(), nn.Linear(2048, bottleneck))
        self.proto = nn.utils.weight_norm(nn.Linear(bottleneck, K, bias=False)); self.proto.weight_g.data.fill_(1); self.proto.weight_g.requires_grad = False
    def forward(self, x): return self.proto(F.normalize(self.mlp(x), dim=-1))

class RegIn(nn.Module):
    """Given value -> addition to register slots 0-2; zero-initialised, so step 0 is exactly stock DINOv3."""
    def __init__(self, d: int = 384):
        super().__init__()
        self.frame, self.pos, self.boat = nn.Linear(2, d), nn.Linear(3, d), nn.Linear(d, d)
        for l_ in (self.frame, self.pos, self.boat): nn.init.zeros_(l_.weight); nn.init.zeros_(l_.bias)
        self.held = nn.Parameter(torch.zeros(3, d))
    def forward(self, fv, pv, bv, gf, gp, gb):
        gs = [g_[:, None].float() for g_ in (gf, gp, gb)]
        parts = [g_*l_(v_.float()) + (1 - g_)*self.held[k] for k, (g_, l_, v_) in enumerate(zip(gs, (self.frame, self.pos, self.boat), (fv, pv, bv)))]
        return torch.stack(parts, 1)
def _prep_reg(self, x, masks=None):
    z = type(self).prepare_tokens_with_masks(self, x, masks)
    r = getattr(self, "_reg", None)
    if r is None: return z
    return torch.cat([z[:, :1], z[:, 1:4] + self.reg_in(*r).to(z.dtype), z[:, 4:]], 1)
def build():
    import dino_compat, types
    m = dino_compat.build(a.arch); m.reg_in = RegIn(); m._reg = None
    m.prepare_tokens_with_masks = types.MethodType(_prep_reg, m); return m
student = build().to(dev); teacher = build().to(dev)
teacher.load_state_dict(student.state_dict())
for p_ in teacher.parameters(): p_.requires_grad = False
for p_ in student.parameters(): p_.requires_grad = False
for blk in student.blocks[-a.unfreeze:]:
    for p_ in blk.parameters(): p_.requires_grad = True
if a.grad_ckpt:
    from torch.utils.checkpoint import checkpoint as _ckpt
    def _ckpt_fwd(blk_, f_):
        def g_(x_, *ar, **kw): return _ckpt(f_, x_, *ar, use_reentrant=False, **kw) if (torch.is_grad_enabled() and blk_.training and not getattr(student, '_focus_active', False)) else f_(x_, *ar, **kw)
        return g_
    for blk in student.blocks[-a.unfreeze:]: blk.forward = _ckpt_fwd(blk, blk.forward)
for p_ in student.reg_in.parameters(): p_.requires_grad = True
for p_ in list(student.norm.parameters()) + ([] if a.freeze_mask_token else [student.mask_token]): p_.requires_grad = True   # a trainable mask token sits at the INPUT, so its gradient drags the backward pass through every frozen block
hs_cls, hs_patch = Head(K=a.K).to(dev), Head(K=a.K).to(dev)
ht_cls, ht_patch = Head(K=a.K).to(dev), Head(K=a.K).to(dev)
ht_cls.load_state_dict(hs_cls.state_dict()); ht_patch.load_state_dict(hs_patch.state_dict())
for h in (ht_cls, ht_patch):
    for p_ in h.parameters(): p_.requires_grad = False
USE_KIND = bool(a.kinds) and (a.kind_w > 0 or a.water_w > 0 or a.null_w > 0)
if a.anchor_stock > 0 or a.sep_local > 0 or a.sep_track > 0 or a.metric_w > 0 or USE_KIND:
    import dino_compat as _dc
    REF_ARCH = a.ref_arch or a.arch; stock = _dc.build(REF_ARCH).to(dev).eval(); REF_S = G*_dc.PATCH[REF_ARCH]
    for p_ in stock.parameters(): p_.requires_grad = False
    def ref_tokens(x):
        """frozen reference patch tokens on the student's token grid"""
        if REF_S != S: x = F.interpolate(x, size=(REF_S, REF_S), mode="bilinear", align_corners=False, antialias=True)
        return stock.forward_features(x)["x_norm_patchtokens"]
if a.sep_track > 0 or a.sep_local > 0:
    from sep_loss import neighbour_pairs, seen_apart_loss, local_structure_loss
    SEP_PAIRS = neighbour_pairs(G, device=dev)
l_sept = torch.zeros(()); l_sepl = torch.zeros(()); sep_act = 0.0; sepl_act = 0.0
if a.focus_w > 0 or a.attn_w > 0:
    assert a.boat_masks, '--focus-w / --attn-w need --boat-masks'
    from boat_focus import AttnFocus, swap_background, swap_loss
    l_focus = torch.zeros(()); l_attn = torch.zeros(()); focus_cos = 1.0; attn_out = 0.0
if a.paste_w > 0:
    assert a.boat_masks, '--paste-w needs --boat-masks'
    from paste_aug import paste_boats, paste_loss
    l_paste = torch.zeros(()); paste_cos = 1.0; paste_n = 0; PGEN = torch.Generator().manual_seed(1)
if a.token_mask:
    assert USE_KIND, "--token-mask needs --kinds"
    _mk = torch.load(a.token_mask, map_location=dev, weights_only=False); assert _mk.get("null_dir") is not None, "--token-mask snapshot has no water code"
    maskmodel = build().to(dev).eval(); maskmodel.load_state_dict(_mk["teacher"]); MASK_DIR = F.normalize(_mk["null_dir"].float().to(dev), dim=0)
    for p_ in maskmodel.parameters(): p_.requires_grad = False
    print(f"token mask: frozen {a.token_mask} (step {_mk.get('step')}), open water = cosine to its water code >= {a.token_thr}", flush=True)
if a.fine_match:
    assert a.flow_cache and a.corr and a.corr_chain, '--fine-match needs --corr --corr-chain --flow-cache'
    from fine_match import fine_tokens, fine_index, pack, unpack
if a.boot:
    from boot_match import boot_matches
    boot_add = 0.0
if a.colour_w > 0:
    from colour_sep import colour_sep_loss, patch_lab
    from sep_loss import neighbour_pairs
    SEP_PAIRS = neighbour_pairs(G, device=dev); l_col = torch.zeros(()); col_act = 0.0
l_kind = torch.zeros(()); l_wat = torch.zeros(()); kind_acc = 0.0; wat_err = 0.0
if USE_KIND:
    from kind_loss import kinds_of, kind_ce_loss, water_offset_loss, null_loss
    from own_water import kinds_own
    from kind_loss import kinds_token
    from sep_loss import neighbour_pairs as _np2
    NULL_PAIRS = _np2(G, ((0, 1), (1, 0)), device=dev); NULL_DIR = None; l_null = torch.zeros(()); null_nb = 0.0
    assert a.res == 448, '--kinds: the mask head and kind centres were fitted on stock tokens at 448 px; run with --res 448'
    _kz = np.load(a.kinds); KW = torch.from_numpy(_kz['w']).to(dev); KB = torch.from_numpy(_kz['b']).to(dev); KC = torch.from_numpy(_kz['C']).to(dev); NK = len(KC) + 1
    kind_head = nn.Linear(384, NK).to(dev); off_head = nn.Linear(384, 2).to(dev)
if a.anchor_stock > 0:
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
_early = {id(p_) for blk in student.blocks[:a.early_blocks] for p_ in blk.parameters()} if a.early_lr_mult != 1.0 else set()
opt = torch.optim.AdamW([{"params": [p_ for p_ in student.parameters() if p_.requires_grad and id(p_) not in _early], "lr": a.lr, "weight_decay": 0.04},
                         *([{"params": [p_ for p_ in student.parameters() if p_.requires_grad and id(p_) in _early], "lr": a.lr*a.early_lr_mult, "weight_decay": 0.04}] if _early else []),
                         {"params": list(hs_cls.parameters()) + list(hs_patch.parameters()) + list(proj_s.parameters()) + (list(adapter.parameters()) if a.anchor_stock > 0 else []), "lr": a.lr, "weight_decay": 0.0}])
reg_out = nn.ModuleDict(dict(frame=nn.Linear(384, 4), pos=nn.Linear(384, 6), boat=nn.Linear(384, 384), boat_lv=nn.Linear(384, 1))).to(dev)
params += list(reg_out.parameters()); opt.add_param_group({"params": list(reg_out.parameters()), "lr": a.lr, "weight_decay": 0.0})
def reg_truth(ridx, rfl, k):
    i_ = ridx[:, k]; pv = REG_P[i_].clone(); pv[:, 0] = torch.where(rfl[:, k] > 0, -pv[:, 0], pv[:, 0]); return REG_F[i_], pv
def reg_loss(rt, fv, pv, bt, gf, gp, gb):
    """Held-out prediction with confidence from the student's register tokens rt (B,4,d). Returns loss, stats."""
    rt = rt.float(); o_f = reg_out["frame"](rt[:, 0]); o_p = reg_out["pos"](rt[:, 1])
    mf, lf = o_f[:, :2], o_f[:, 2:].clamp(-6, 6); mp, lp = o_p[:, :3], o_p[:, 3:].clamp(-6, 6)
    nf = 0.5*((fv - mf)**2*torch.exp(-lf) + lf).mean(1); np_ = 0.5*((pv - mp)**2*torch.exp(-lp) + lp).mean(1)
    eb = 1 - (F.normalize(reg_out["boat"](rt[:, 2]), dim=-1)*F.normalize(bt.float(), dim=-1)).sum(-1); lb = reg_out["boat_lv"](rt[:, 2])[:, 0].clamp(-6, 6)
    nb_ = eb*torch.exp(-lb) + lb
    hf, hp, hb = 1 - gf.float(), 1 - gp.float(), 1 - gb.float()
    w_ = lambda v_, h_: (v_*h_).sum()/h_.sum().clamp_min(1)
    loss_ = (w_(nf, hf) + w_(np_, hp) + w_(nb_, hb))/3
    st = dict(frame_err=float(w_((fv - mf).abs().mean(1), hf)), pos_err=float(w_((pv - mp).abs().mean(1), hp)), boat_err=float(w_(eb, hb)),
              frame_sd=float(w_(torch.exp(0.5*lf).mean(1), hf)), pos_sd=float(w_(torch.exp(0.5*lp).mean(1), hp)))
    return loss_, st
if USE_KIND:
    _kp = list(kind_head.parameters()) + list(off_head.parameters()); params += _kp; opt.add_param_group({"params": _kp, "lr": a.lr, "weight_decay": 0.0})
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
def far_apart_loss(zs, fc, bm, n_pairs=2048):
    """Farthest-seen push. zs (B,T,D) student backbone tokens; fc (B,K,T,2) position of each token in K frames of its track (in that
    frame's boat heights, NaN = lost; slot 0 = this frame); bm (B,T) boat tokens. For random pairs of boat tokens, d = the LARGEST distance over the
    frames where both are seen, each frame scaled by its own boat height. Hinge: cosine <= exp(-d/sigma). Never pulls.
    Returns loss, share of pairs active, mean d, mean (d - distance in this frame), share of pairs seen in another frame."""
    zs = F.normalize(zs.float(), dim=-1); B, T, D = zs.shape; K = fc.shape[1]; w = bm.float() + 1e-8
    i = torch.multinomial(w, n_pairs, replacement=True); j = torch.multinomial(w, n_pairs, replacement=True)
    pi = fc.gather(2, i[:, None, :, None].expand(-1, K, -1, 2)); pj = fc.gather(2, j[:, None, :, None].expand(-1, K, -1, 2))
    d = (pi - pj).norm(dim=-1); seen = ~torch.isnan(d); d0 = d[:, 0]; dmax = torch.where(seen, d, torch.full_like(d, -1.0)).amax(1)
    ok = bm.gather(1, i) & bm.gather(1, j) & (i != j) & (bm.sum(1, keepdim=True) >= 4)
    if not ok.any(): return zs.sum()*0, 0.0, 0.0, 0.0, 0.0
    cos = (zs.gather(1, i[..., None].expand(-1, -1, D))*zs.gather(1, j[..., None].expand(-1, -1, D))).sum(-1)
    v = F.relu(cos - torch.exp(-dmax/a.far_sigma))[ok]
    return v.mean(), float((v > 0).float().mean()), float(dmax[ok].mean()), float((dmax - d0)[ok].mean()), float((seen[:, 1:].any(1))[ok].float().mean())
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
    ck = torch.load(a.resume, map_location=dev, weights_only=False)
    student.load_state_dict(ck["student"]); teacher.load_state_dict(ck["teacher"]); hs_cls.load_state_dict(ck["hs_cls"]); hs_patch.load_state_dict(ck["hs_patch"])
    ht_cls.load_state_dict(ck["ht_cls"]); ht_patch.load_state_dict(ck["ht_patch"]); center_c = ck["center_c"]; center_p = ck["center_p"]; step0 = ck["step"]
    if "proj_s" in ck: proj_s.load_state_dict(ck["proj_s"]); proj_t.load_state_dict(ck["proj_t"])
    if "reg_out" in ck: reg_out.load_state_dict(ck["reg_out"])
    if USE_KIND and "kind_head" in ck: kind_head.load_state_dict(ck["kind_head"]); off_head.load_state_dict(ck["off_head"])
    if USE_KIND and ck.get("null_dir") is not None: NULL_DIR = ck["null_dir"].to(dev)
    print(f"resumed at step {step0}", flush=True)
elif a.init and "student" not in torch.load(a.init, map_location="cpu", weights_only=False):
    ck = torch.load(a.init, map_location=dev, weights_only=False); student.load_state_dict(ck["teacher"]); teacher.load_state_dict(ck["teacher"])
    if USE_KIND and "kind_head" in ck:
        kind_head.load_state_dict(ck["kind_head"]); off_head.load_state_dict(ck["off_head"])
        if ck.get("null_dir") is not None: NULL_DIR = ck["null_dir"].to(dev)
        print("  kind heads and null direction carried over from the snapshot", flush=True)
    print(f"initialised BACKBONE from teacher-only snapshot {a.init} (its step {ck.get('step')}); heads and projector fresh", flush=True)
elif a.init:
    ck = torch.load(a.init, map_location=dev, weights_only=False)
    student.load_state_dict(ck["student"]); teacher.load_state_dict(ck["teacher"]); hs_cls.load_state_dict(ck["hs_cls"]); hs_patch.load_state_dict(ck["hs_patch"])
    ht_cls.load_state_dict(ck["ht_cls"]); ht_patch.load_state_dict(ck["ht_patch"]); center_c = ck["center_c"]; center_p = ck["center_p"]
    if "proj_s" in ck: proj_s.load_state_dict(ck["proj_s"]); proj_t.load_state_dict(ck["proj_t"])
    if "reg_out" in ck: reg_out.load_state_dict(ck["reg_out"])
    if USE_KIND and "kind_head" in ck:
        kind_head.load_state_dict(ck["kind_head"]); off_head.load_state_dict(ck["off_head"])
        if ck.get("null_dir") is not None: NULL_DIR = ck["null_dir"].to(dev)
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
    if a.far_w > 0: assert BM is not None and a.flow_cache, '--far-w needs --boat-masks and --flow-cache'; HB = boat_heights(); print(f'boat height per crop: median {np.median(HB):.0f} px of {R}, 5-95% {np.percentile(HB, 5):.0f}-{np.percentile(HB, 95):.0f}', flush=True)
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
        out = tuple(self._get(i)) + REG_EXTRA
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
        others = [q for q in partner[j] if q != j2] if partner is not None else []
        j3 = int(r.choice(others)) if len(others) else j2
        v3, g3 = view(np.ascontiguousarray(X[j3])); global REG_EXTRA
        REG_EXTRA = (v3, np.array([j, j2, j3], np.int64), np.array([g1[4], g2[4], g3[4]], np.int64), np.int64(j3 == j2))
        if FLOW is not None and j2 != j:
            tr = track_of[j]; p1, p2 = tr.index(j), tr.index(j2); path = tr[min(p1, p2):max(p1, p2)+1]
            if p1 > p2: path = path[::-1]
            out = (v1, v2, chain_matches_idx(path, g1, g2), chain_matches_idx(path[::-1], g2, g1))
            if a.far_w > 0: m1_, m2_ = view_token_mask(j, g1), view_token_mask(j2, g2); return out + (m1_, m2_, track_coords(j, g1, m1_), track_coords(j2, g2, m2_))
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

PROF = {}; _pt = [time.time()]
def tick(name):
    """With --profile: add the GPU-synchronised time since the last tick to `name`."""
    if not a.profile: return
    torch.cuda.synchronize(); now = time.time(); PROF[name] = PROF.get(name, 0.0) + now - _pt[0]; _pt[0] = now
for step in range(step0, a.steps):
    batch = next(loader); b1, b2 = batch[0], batch[1]; v1 = b1.numpy(); v2 = b2.numpy()
    if a.corr: mt12 = batch[2].to(dev); mt21 = batch[3].to(dev)
    if a.corr and a.fine_match: mtf12, mt12 = unpack(mt12, G); mtf21, mt21 = unpack(mt21, G)      # fine partners for the matching loss, coarse ones for everything else
    bm1 = batch[4].to(dev) if (a.corr and len(batch) > 4) else None; bm2 = batch[5].to(dev) if (a.corr and len(batch) > 5) else None
    if G3 is not None: gp1, gx1, gp2, gx2 = (batch[6].to(dev), batch[7].to(dev), batch[8].to(dev), batch[9].to(dev))
    M1 = block_mask(a.bs, a.mask_lo, a.mask_hi); M2 = block_mask(a.bs, a.mask_lo, a.mask_hi)
    if a.mask_boat > 0 and bm1 is not None: M1 = boat_block_mask(M1, bm1.bool().cpu().numpy(), a.mask_boat); M2 = boat_block_mask(M2, bm2.bool().cpu().numpy(), a.mask_boat)
    if a.mask_boat > 0 and step % 500 == 0 and bm1 is not None: print(f"  masking: {M1.mean():.2f} of all tokens, {(M1 & bm1.bool().cpu().numpy().reshape(M1.shape)).sum()/max(bm1.bool().sum().item(), 1):.2f} of boat tokens", flush=True)
    m1 = torch.from_numpy(M1).to(dev); m2 = torch.from_numpy(M2).to(dev)
    x1, x2 = prep(v1), prep(v2)
    x3 = prep(batch[-4].numpy()); ridx = batch[-3].to(dev); rfl = batch[-2].to(dev); same3 = batch[-1].to(dev).bool()
    F1, P1 = reg_truth(ridx, rfl, 0); F2, P2 = reg_truth(ridx, rfl, 1); F3, P3 = reg_truth(ridx, rfl, 2)
    _on = torch.ones(a.bs, device=dev); _off = torch.zeros(a.bs, device=dev)
    g_ = lambda: (torch.rand(a.bs, device=dev) < a.reg_given).float()
    gf1, gp1_, gb1, gf2, gp2_, gb2 = g_(), g_(), g_()*(~same3), g_(), g_(), g_()*(~same3)    # boat never given when the third frame IS the partner
    tick('data + to GPU')
    frac = (step-step0)/max(a.steps-step0, 1); mom = 0.996 + (1-0.996)*frac; tt = 0.04 + 0.03*min(1, step/1000)
    mb1, mb2 = m1.bool(), m2.bool()
    with torch.no_grad(), torch.autocast("cuda", enabled=a.amp):       # the teacher in half precision too; its patch head only on the HIDDEN patches (the only ones the loss reads)
        teacher.eval()
        teacher._reg = (F3, P3, torch.zeros(a.bs, 384, device=dev), _on, _on, _off); boat_t = teacher.forward_features(x3)["x_norm_clstoken"].float()
        teacher._reg = (F1, P1, boat_t, _on, _on, _on); t1 = teacher.forward_features(x1)
        teacher._reg = (F2, P2, boat_t, _on, _on, _on); t2 = teacher.forward_features(x2); teacher._reg = None
        tc1, tc2 = ht_cls(t1["x_norm_clstoken"]).float(), ht_cls(t2["x_norm_clstoken"]).float()
        tp1, tp2 = ht_patch(t1["x_norm_patchtokens"][mb1]).float(), ht_patch(t2["x_norm_patchtokens"][mb2]).float()
        pc1, pc2 = tdist(tc1, center_c, tt), tdist(tc2, center_c, tt)
        pp1, pp2 = tdist(tp1, center_p, tt), tdist(tp2, center_p, tt)
        if a.fine_match: tf1 = fine_tokens(teacher, x1, t1["x_norm_patchtokens"], G); tf2 = fine_tokens(teacher, x2, t2["x_norm_patchtokens"], G)
    tick('teacher backbone + heads' + (' + 6 shifted passes' if a.fine_match else ''))
    student.train()
    with torch.autocast("cuda", enabled=a.amp):
        student._reg = (F1, P1, boat_t, gf1, gp1_, gb1); s1 = student.forward_features(x1, masks=m1)
        student._reg = (F2, P2, boat_t, gf2, gp2_, gb2); s2 = student.forward_features(x2, masks=m2); student._reg = None
        lr1, rs1 = reg_loss(s1["x_norm_regtokens"], F1, P1, boat_t, gf1, gp1_, gb1); lr2, rs2 = reg_loss(s2["x_norm_regtokens"], F2, P2, boat_t, gf2, gp2_, gb2)
        l_reg = 0.5*(lr1 + lr2)
        tick('student backbone')
        sc1, sc2 = hs_cls(s1["x_norm_clstoken"]), hs_cls(s2["x_norm_clstoken"])
        sp1, sp2 = hs_patch(s1["x_norm_patchtokens"][mb1]), hs_patch(s2["x_norm_patchtokens"][mb2])
        # DINO: student view 1 predicts teacher view 2 and vice versa
        l_cls = -(pc2*sdist(sc1, 0.1)).sum(-1).mean() - (pc1*sdist(sc2, 0.1)).sum(-1).mean()
        # iBOT: masked student patches predict the teacher's SAME-view patch
        lp1 = -(pp1*sdist(sp1.float(), 0.1)).sum(-1); lp2 = -(pp2*sdist(sp2.float(), 0.1)).sum(-1)
        l_patch = (lp1.mean() if len(lp1) else sp1.sum()*0) + (lp2.mean() if len(lp2) else sp2.sum()*0)
        loss = 0.5*l_cls + 0.5*l_patch + a.reg_w*l_reg
        tick('student heads + DINO/iBOT loss')
        l_corr = torch.zeros((), device=dev); frac_m = 0.0
        if a.anchor_stock > 0:
            with torch.no_grad(): st1 = F.normalize(stock.forward_features(x1)["x_norm_patchtokens"].float(), dim=-1)
            sa = F.normalize(adapter(s1["x_norm_patchtokens"].float()), dim=-1); keep_ = ~m1
            l_anc = ((1 - (sa*st1).sum(-1))*keep_).sum()/keep_.sum().clamp(min=1); loss = loss + a.anchor_stock*l_anc
        need_r = ((a.sep_track > 0 or a.metric_w > 0) and a.corr) or USE_KIND
        if need_r:
            with torch.no_grad(): r1 = ref_tokens(x1); r2 = ref_tokens(x2)   # FROZEN reference: a moving teacher ratchets codes into noise
        tick('stock backbone')
        kp1, kp2 = ~m1.bool(), ~m2.bool()
        if bm1 is not None: kp1 = kp1 & bm1.bool(); kp2 = kp2 & bm2.bool()      # push-apart and colour terms only on the tracked boat's own tokens
        if USE_KIND:
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                if a.token_mask:
                    with torch.autocast("cuda", enabled=a.amp): q1 = maskmodel.forward_features(x1)["x_norm_patchtokens"]; q2 = maskmodel.forward_features(x2)["x_norm_patchtokens"]
                    kd1 = kinds_token(r1, KC, q1, MASK_DIR, a.token_thr); kd2 = kinds_token(r2, KC, q2, MASK_DIR, a.token_thr)
                elif a.own_water: kd1 = kinds_own(r1, KW, KB, KC, (x1*std + mean).clamp(0, 1), G, t_hole=a.own_hole, fine=a.own_fine); kd2 = kinds_own(r2, KW, KB, KC, (x2*std + mean).clamp(0, 1), G, t_hole=a.own_hole, fine=a.own_fine)   # mask edge moved to where patches stop looking like water
                else: kd1 = kinds_of(r1, KW, KB, KC); kd2 = kinds_of(r2, KW, KB, KC)   # fp32, same as the offline recipe
            if a.null_w > 0: kp1 = kp1 & (kd1 != NK - 1); kp2 = kp2 & (kd2 != NK - 1)      # push-apart never acts on open water (stock water codes are noise)
        if a.sep_track > 0 and a.corr:
            q12, a12 = seen_apart_loss(s1["x_norm_patchtokens"], r2, mt12, G, SEP_PAIRS, a.sep_far, a.sep_margin, kp1)
            q21, a21 = seen_apart_loss(s2["x_norm_patchtokens"], r1, mt21, G, SEP_PAIRS, a.sep_far, a.sep_margin, kp2)
            l_sept = 0.5*(q12 + q21); sep_act = 0.5*(a12 + a21); loss = loss + a.sep_track*l_sept
        if a.metric_w > 0 and a.corr:
            from sep_loss import track_metric_loss, neighbour_pairs as _np, NEAR_OFFSETS
            if "MET_PAIRS" not in globals(): globals()["MET_PAIRS"] = _np(G, NEAR_OFFSETS, dev)
            mk = dict(shrink=a.metric_shrink, gain=a.metric_gain, reach=a.metric_reach, prior=a.metric_prior)
            pl1, ph1, pr1, ap1, ah1 = track_metric_loss(s1["x_norm_patchtokens"], mt12, r1, r2, G, MET_PAIRS, kp1, **mk)
            pl2, ph2, pr2, ap2, ah2 = track_metric_loss(s2["x_norm_patchtokens"], mt21, r2, r1, G, MET_PAIRS, kp2, **mk)
            l_mpull = 0.5*(pl1 + pl2); l_mpush = 0.5*(ph1 + ph2); l_mpri = 0.5*(pr1 + pr2); loss = loss + a.metric_w*(l_mpull + a.metric_push*l_mpush) + a.metric_prior*l_mpri
            if step % 50 == 0:
                with torch.no_grad(): zz_ = F.normalize(s1["x_norm_patchtokens"].float(), dim=-1); nb_ = float((zz_[:, MET_PAIRS[0]]*zz_[:, MET_PAIRS[1]]).sum(-1).mean())
                print(f"           metric pull {float(l_mpull):.4f} (active {0.5*(ap1+ap2):.2f})  push {float(l_mpush):.4f} (active {0.5*(ah1+ah2):.2f})  prior {float(l_mpri):.4f}  neighbour cosine {nb_:.3f}", flush=True)
        if a.far_w > 0 and bm1 is not None:
            fc1 = batch[6].to(dev); fc2 = batch[7].to(dev)
            f1_, fa1, fd1, fg1, fs1 = far_apart_loss(s1["x_norm_patchtokens"], fc1, bm1.bool()); f2_, fa2, fd2, fg2, fs2 = far_apart_loss(s2["x_norm_patchtokens"], fc2, bm2.bool())
            l_far = 0.5*(f1_ + f2_); loss = loss + a.far_w*l_far
            if step % 50 == 0: print(f"           farthest-seen push {float(l_far):.4f} (active {0.5*(fa1+fa2):.2f})  mean farthest distance {0.5*(fd1+fd2):.3f} boat heights, {0.5*(fg1+fg2):.3f} more than in this frame; pairs followed into another frame {0.5*(fs1+fs2):.2f}", flush=True)
        if a.sep_local > 0:
            with torch.no_grad(): k1 = r1 if need_r else ref_tokens(x1)
            l_sepl, sepl_act = local_structure_loss(s1["x_norm_patchtokens"], k1, SEP_PAIRS, 0.0, kp1); loss = loss + a.sep_local*l_sepl
        if a.colour_w > 0:                                                  # neighbours whose own pixels differ in colour must not share a code
            c1_, ca1 = colour_sep_loss(s1["x_norm_patchtokens"], patch_lab((x1*std + mean).clamp(0, 1)), SEP_PAIRS, kp1, a.colour_floor, 30.0, a.colour_gap)
            c2_, ca2 = colour_sep_loss(s2["x_norm_patchtokens"], patch_lab((x2*std + mean).clamp(0, 1)), SEP_PAIRS, kp2, a.colour_floor, 30.0, a.colour_gap)
            l_col = 0.5*(c1_ + c2_); col_act = 0.5*(ca1 + ca2); loss = loss + a.colour_w*l_col
        if USE_KIND:
            if a.null_w > 0:
                n1_, nb1, mu1 = null_loss(s1["x_norm_patchtokens"], kd1, NK - 1, NULL_DIR, NULL_PAIRS, ~m1.bool(), a.null_tight); n2_, nb2, mu2 = null_loss(s2["x_norm_patchtokens"], kd2, NK - 1, NULL_DIR, NULL_PAIRS, ~m2.bool(), a.null_tight)
                l_null = 0.5*(n1_ + n2_); null_nb = 0.5*(nb1 + nb2); loss = loss + a.null_w*l_null
                mus = [u for u in (mu1, mu2) if u is not None]
                if mus: mu_ = F.normalize(torch.stack(mus).mean(0), dim=0); NULL_DIR = mu_ if NULL_DIR is None else F.normalize(0.98*NULL_DIR + 0.02*mu_, dim=0)   # slow running mean: a target that only drifts with the water itself
            if a.kind_w > 0:
                k1_, ka1 = kind_ce_loss(s1["x_norm_patchtokens"], kd1, kind_head, NK, ~m1.bool()); k2_, ka2 = kind_ce_loss(s2["x_norm_patchtokens"], kd2, kind_head, NK, ~m2.bool())
                l_kind = 0.5*(k1_ + k2_); kind_acc = 0.5*(ka1 + ka2); loss = loss + a.kind_w*l_kind
            if a.water_w > 0:
                w1_, we1 = water_offset_loss(s1["x_norm_patchtokens"], kd1, off_head, G, NK - 1, ~m1.bool()); w2_, we2 = water_offset_loss(s2["x_norm_patchtokens"], kd2, off_head, G, NK - 1, ~m2.bool())
                l_wat = 0.5*(w1_ + w2_); wat_err = 0.5*(we1 + we2); loss = loss + a.water_w*l_wat
        tick('push-apart, colour, kind, water, null')
        if a.corr:
            with torch.no_grad(): zt1 = proj_t(tf1 if a.fine_match else t1["x_norm_patchtokens"]); zt2 = proj_t(tf2 if a.fine_match else t2["x_norm_patchtokens"])
            if a.boot:                                                      # extend flow matches with gated mutual-nearest teacher matches where flow died
                with torch.no_grad():
                    tz1 = F.normalize(t1["x_norm_patchtokens"].float(), dim=-1); tz2 = F.normalize(t2["x_norm_patchtokens"].float(), dim=-1)
                    al1 = (kd1 != NK - 1) if USE_KIND else torch.ones_like(mt12, dtype=torch.bool); al2 = (kd2 != NK - 1) if USE_KIND else al1
                    if bm1 is not None: al1 = al1 & bm1.bool(); al2 = al2 & bm2.bool()      # never add a match on another boat
                    if a.fine_match:                                         # partners on the half-patch grid of the other view
                        up_ = lambda m_: m_.view(-1, G, G).repeat_interleave(2, 1).repeat_interleave(2, 2).flatten(1)
                        zf1 = F.normalize(tf1.float(), dim=-1); zf2 = F.normalize(tf2.float(), dim=-1); af1, af2 = up_(al1), up_(al2); n0 = float((mtf12 >= 0).float().mean())
                        mtf12 = torch.stack([boot_matches(tz1[q], zf2[q], mtf12[q], G, al1[q], af2[q], a.boot_radius, a.boot_cos, gb=2*G) for q in range(len(mtf12))])
                        mtf21 = torch.stack([boot_matches(tz2[q], zf1[q], mtf21[q], G, al2[q], af1[q], a.boot_radius, a.boot_cos, gb=2*G) for q in range(len(mtf21))])
                        boot_add = float((mtf12 >= 0).float().mean()) - n0
                    else:
                        n0 = float((mt12 >= 0).float().mean())
                        mt12 = torch.stack([boot_matches(tz1[q], tz2[q], mt12[q], G, al1[q], al2[q], a.boot_radius, a.boot_cos) for q in range(len(mt12))])
                        mt21 = torch.stack([boot_matches(tz2[q], tz1[q], mt21[q], G, al2[q], al1[q], a.boot_radius, a.boot_cos) for q in range(len(mt21))])
                        boot_add = float((mt12 >= 0).float().mean()) - n0
            tick('boot matching')
            up2 = (lambda m_: m_.view(-1, G, G).repeat_interleave(2, 1).repeat_interleave(2, 2).flatten(1)) if a.fine_match else (lambda m_: m_)
            cb1 = None if bm1 is None else bm1.bool(); cb2 = None if bm2 is None else bm2.bool()            # queries on the coarse grid, candidates on the (maybe fine) target grid
            cc1 = None if cb1 is None else (cb1 | (kd1 == NK - 1) if USE_KIND else cb1); cc2 = None if cb2 is None else (cb2 | (kd2 == NK - 1) if USE_KIND else cb2)   # candidates: the tracked boat AND open water (water stays a negative); other boats are dropped
            c12, f12 = corr_loss(proj_s(s1["x_norm_patchtokens"]), zt2, mtf12 if a.fine_match else mt12, cb1, None if cc2 is None else up2(cc2)); c21, f21 = corr_loss(proj_s(s2["x_norm_patchtokens"]), zt1, mtf21 if a.fine_match else mt21, cb2, None if cc1 is None else up2(cc1))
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
        if a.paste_w > 0 and bm1 is not None:                                    # a neighbouring boat must not change this boat's codes
            n_ = min(a.paste_n, len(x1)); comp, cover = paste_boats(x1, bm1.bool(), torch.roll(torch.arange(len(x1), device=dev), 1), G, PGEN)    # each view gets the next view's boat
            comp, cover = comp[:n_], cover[:n_]
            sp_ = student.forward_features(comp)["x_norm_patchtokens"]; l_paste, paste_cos, paste_n = paste_loss(sp_, t1["x_norm_patchtokens"][:n_], bm1[:n_].bool(), cover); loss = loss + a.paste_w*l_paste
        if (a.focus_w > 0 or a.attn_w > 0) and bm1 is not None:                # nothing outside the tracked boat may change its codes or draw its attention
            n_ = min(a.focus_n, len(x1)); kb_ = bm1[:n_].bool(); comp = swap_background(x1[:n_], kb_, kb_, torch.roll(torch.arange(n_, device=dev), 1), G)
            with AttnFocus(student, list(range(len(student.blocks) - a.unfreeze, len(student.blocks))) if a.unfreeze else None) as fo_:
                fo_.set(kb_, kb_); spf = student.forward_features(comp)["x_norm_patchtokens"]; l_attn = fo_.loss()
            l_focus, focus_cos, _ = swap_loss(spf, t1["x_norm_patchtokens"][:n_], kb_); attn_out = float(l_attn)
            loss = loss + a.focus_w*l_focus + a.attn_w*l_attn
    tick('matching loss')
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
    if step < a.freeze_last:
        for h in (hs_cls, hs_patch):
            for p_ in h.proto.parameters(): p_.grad = None
    torch.nn.utils.clip_grad_norm_(params, 3.0); scaler.step(opt); scaler.update()
    tick('backward + optimiser')
    with torch.no_grad():
        for ps, pt in zip(student.parameters(), teacher.parameters()): pt.mul_(mom).add_(ps.detach(), alpha=1-mom)
        for hs_, ht_ in ((hs_cls, ht_cls), (hs_patch, ht_patch), (proj_s, proj_t)):
            for ps, pt in zip(hs_.parameters(), ht_.parameters()): pt.mul_(mom).add_(ps.detach(), alpha=1-mom)
        center_c = 0.9*center_c + 0.1*torch.cat([tc1, tc2]).mean(0, keepdim=True)
        if len(tp1) + len(tp2): center_p = 0.9*center_p + 0.1*torch.cat([tp1, tp2]).reshape(-1, a.K).mean(0, keepdim=True)
    tick('EMA + centres')
    if a.profile and step % 50 == 0 and step > step0:
        tot = sum(PROF.values()); print('PROFILE  ' + '  |  '.join(f'{k} {v/tot:.0%} ({1000*v/50:.0f} ms)' for k, v in sorted(PROF.items(), key=lambda t: -t[1])) + f'  |  total {tot/50:.2f} s/step, peak GPU memory {torch.cuda.max_memory_allocated()/2**30:.1f} GB', flush=True); PROF.clear()
    if step % 50 == 0:
        with torch.no_grad():
            Ht = entropy(pc1); Hs = entropy(F.softmax(sc1.float()/0.1, dim=-1)); zn = float(F.normalize(hs_cls.mlp(s1["x_norm_clstoken"].float()), dim=-1).norm(dim=-1).mean())
            bn = float(hs_cls.mlp(s1["x_norm_clstoken"].float()).norm(dim=-1).mean())
        print(f"step {step:5d}  loss {float(loss):.3f}  cls {float(l_cls):.3f}  patch {float(l_patch):.3f}  "
              f"H_teacher {Ht:.2f}  H_student {Hs:.2f} (lnK {math.log(a.K):.2f})  |bottleneck| {bn:.3f}  "
              + (f"corr {float(l_corr):.3f} matched {frac_m:.2f}  " if a.corr else "") + (f"anchor {float(l_anc):.3f}  " if a.anchor_stock > 0 else "") + (f"geo3d {float(l_g3):.3f}  " if G3 is not None else "") + (f"misfire-pen {float(l_rep):.3f} misfire {misf:.2f}  " if a.rep_weight > 0 else "") + (f"region {float(l_reg):.3f} region-nn-acc {reg_acc:.2f}  " if a.reg_weight > 0 else "") + f"mom {mom:.4f}  {time.time()-t0:.0f}s", flush=True)
    if step % 50 == 0:
        print(f"           registers {float(l_reg):.3f}  held-out error (sd units): frame {rs1['frame_err']:.2f} (says {rs1['frame_sd']:.2f})  position {rs1['pos_err']:.2f} (says {rs1['pos_sd']:.2f})  boat cosine error {rs1['boat_err']:.3f}", flush=True)
    if step % 50 == 0 and (a.sep_track > 0 or a.sep_local > 0):
        with torch.no_grad():
            zz = F.normalize(s1["x_norm_patchtokens"].float(), dim=-1); nb = float((zz[:, SEP_PAIRS[0]]*zz[:, SEP_PAIRS[1]]).sum(-1).mean())
        print(f"           seen-apart {float(l_sept):.4f} (active {sep_act:.2f})  local-structure {float(l_sepl):.4f} (active {sepl_act:.2f})  neighbour cosine {nb:.3f}", flush=True)
    if step % 50 == 0 and a.colour_w > 0: print(f"           colour-apart {float(l_col):.4f} (active {col_act:.2f})", flush=True)
    if step % 50 == 0 and a.paste_w > 0: print(f"           paste {float(l_paste):.4f} (codes of the visible tracked boat next to a pasted boat vs clean: cosine {paste_cos:.3f} over {paste_n} tokens)", flush=True)
    if step % 50 == 0 and (a.focus_w > 0 or a.attn_w > 0): print(f"           focus {float(l_focus):.4f} (tracked-boat codes on a swapped background vs clean: cosine {focus_cos:.3f})  attention leaving the boat {attn_out:.3f}", flush=True)
    if step % 50 == 0 and a.boot: print(f"           boot matches added {boot_add:.3f} of tokens", flush=True)
    if step % 50 == 0 and USE_KIND: print(f"           kind {float(l_kind):.4f} (head accuracy {kind_acc:.2f})  water-offset {float(l_wat):.4f} (mean abs error {wat_err:.2f} boat sizes)" + (f"  null {float(l_null):.4f} (water neighbour cosine {null_nb:.3f})" if a.null_w > 0 else ""), flush=True)
    if (step+1) % a.save_every == 0 or step+1 == a.steps:
        torch.save(dict(student=student.state_dict(), teacher=teacher.state_dict(), hs_cls=hs_cls.state_dict(), hs_patch=hs_patch.state_dict(),
                        ht_cls=ht_cls.state_dict(), proj_s=proj_s.state_dict(), proj_t=proj_t.state_dict(), ht_patch=ht_patch.state_dict(), reg_out=reg_out.state_dict(), center_c=center_c, center_p=center_p, step=step+1, **(dict(kind_head=kind_head.state_dict(), off_head=off_head.state_dict(), null_dir=NULL_DIR) if USE_KIND else {})), a.out)
        # numbered teacher-only snapshot too, so the embedding maps can be drawn per checkpoint afterwards
        _td = {k_: v_.clone() for k_, v_ in teacher.state_dict().items() if not k_.startswith("reg_in.")}
        _td["reg_token"][0, :3] += teacher.reg_in.held.detach()      # stock-format backbone = all registers held out
        _rg = dict(reg_in=teacher.reg_in.state_dict(), reg_out=reg_out.state_dict(), norm=dict(fm=REG_FM, fs=REG_FS, pm=REG_PM, ps=REG_PS), slots=["frame", "position", "boat", "free"])
        torch.save(dict(teacher=_td, registers=_rg, step=step+1, **(dict(kind_head=kind_head.state_dict(), off_head=off_head.state_dict(), null_dir=NULL_DIR) if USE_KIND else {})), a.out.replace(".pt", f"_s{step+1:05d}.pt"))
        print(f"saved {a.out} at step {step+1}", flush=True)
