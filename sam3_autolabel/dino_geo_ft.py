"""Fine-tune DINO's last FT_BLOCKS blocks on GEOMETRY + IDENTITY (not just 'sailboat'): heading (image direction), log mast
length, heel, viewing elevation, heading vs wind (sin/cos); plus a contrastive identity loss (same track = same boat,
other boats in the same frame = negatives). FT_BLOCKS=0 trains the same heads on frozen DINO (the baseline).
Held-out segments: errors per target and identity nearest-neighbour accuracy."""
import os, glob, pickle, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F, sys, copy
FTB = int(os.environ.get("FT_BLOCKS", "4")); ITERS = int(os.environ.get("ITERS", "3000")); sys.argv = ["x"]
src = open("heading_probe.py").read(); exec(compile(src[:src.index("lab = np.full")], "hp0", "exec")); exec(compile(src[src.index("m = torch.hub.load"):src.index("def jitter")], "hp1", "exec"))
N = f"{W}/harvest_night"; A = pickle.load(open(f"{N}/atlas_rows.pkl", "rb")); CACHE = {}
def crop(seq, c):
    if seq not in CACHE: CACHE[seq] = np.load(f"{seq}/crops224.npy", mmap_mode="r")
    return np.ascontiguousarray(CACHE[seq][c])
LB = {}
for r in A:                                                                            # heading image direction from the segment's labels
    if r["seq"] not in LB:
        lf = f"{r['seq']}/labels.pkl" if os.path.exists(f"{r['seq']}/labels.pkl") else f"{r['seq']}/labels_shot2.pkl"; LB[r["seq"]] = {d["crop"]: (d["dx"], d["dy"], d["track"], d["t"]) for d in pickle.load(open(lf, "rb"))}
A = [dict(r, img_dir=LB[r["seq"]][r["crop"]][:2], track=LB[r["seq"]][r["crop"]][2], t=LB[r["seq"]][r["crop"]][3]) for r in A if r["crop"] in LB[r["seq"]]]
segs = sorted(set(r["seq"] for r in A)); rr = np.random.default_rng(5); test = set(rr.choice(segs, max(3, len(segs)//4), replace=False))
tr = [r for r in A if r["seq"] not in test]; te = [r for r in A if r["seq"] in test]; print(f"train {len(tr)} / test {len(te)} boat-frames ({len(test)} held-out segments)", flush=True)
by_frame = {}
for i, r in enumerate(tr): by_frame.setdefault((r["seq"], r["t"]), []).append(i)
by_track = {}
for i, r in enumerate(tr): by_track.setdefault((r["seq"], r["track"]), []).append(i)
BASE = copy.deepcopy(m.state_dict())
def toks(bgr, grad):
    x = np.stack([cv2.resize(b, (224, 224)) for b in bgr]); t = torch.from_numpy(np.ascontiguousarray(x[..., ::-1])).to(dev).permute(0, 3, 1, 2).float()/255.0
    if not grad or FTB == 0:
        with torch.no_grad(): return m.forward_features((t - mean)/std)["x_norm_patchtokens"].transpose(1, 2).reshape(len(bgr), 384, 16, 16)
    with torch.no_grad():
        z = m.prepare_tokens_with_masks((t - mean)/std)
        for blk in m.blocks[:-FTB]: z = blk(z)
    for blk in m.blocks[-FTB:]: z = blk(z)
    return m.norm(z)[:, 1:].transpose(1, 2).reshape(len(bgr), 384, 16, 16)
class GeoHead(nn.Module):
    def __init__(s):
        super().__init__(); s.a = nn.Sequential(nn.Conv2d(384, 128, 1), nn.GELU(), nn.Conv2d(128, 64, 3, padding=1), nn.GELU()); s.att = nn.Conv2d(64, 1, 1); s.emb = nn.Linear(64*16, 128)
        s.out = nn.Linear(128, 2 + 1 + 1 + 1 + 2); s.idp = nn.Linear(384, 64)
    def forward(s, f):
        h = s.a(f); w = torch.softmax(s.att(h).flatten(2), -1).view_as(s.att(h)); h = F.adaptive_avg_pool2d(h*w*256, (4, 4)).flatten(1); e = F.gelu(s.emb(h))
        return s.out(e), F.normalize(s.idp(f.mean((2, 3))), dim=-1)
def targets(r, flip):
    d = np.array(r["img_dir"]); tw = np.radians(r["twa"]); hl = r["heel"]
    if flip: d = d*np.array([-1, 1]); tw = -tw; hl = -hl                                   # mirror: left/right swaps, tack swaps, heel swaps
    return np.array([d[0], d[1], np.log(r["mast_px"]), hl/10, r["elev"]/10, np.sin(tw), np.cos(tw)], np.float32)
m.load_state_dict(BASE); net = GeoHead().to(dev); groups = [{"params": net.parameters(), "lr": 3e-4}]
if FTB: groups.append({"params": [q for blk in m.blocks[-FTB:] for q in blk.parameters()] + list(m.norm.parameters()), "lr": 1e-5}); [blk.train() for blk in m.blocks[-FTB:]]
opt = torch.optim.AdamW(groups, weight_decay=0.05)
for it in range(ITERS):
    fr = [k for k, v in by_frame.items() if len(v) >= 2]; picks = []
    for k in [fr[j] for j in rng.integers(0, len(fr), 8)]:                              # 8 frames x 2 boats, each boat with a second frame of its own track
        for i in rng.choice(by_frame[k], 2, replace=False):
            tk = by_track[(tr[i]["seq"], tr[i]["track"])]; j = tk[rng.integers(0, len(tk))]; picks += [i, j]
    flips = rng.random(len(picks)) < 0.5; ims = [crop(tr[i]["seq"], tr[i]["crop"])[:, ::-1].copy() if f else crop(tr[i]["seq"], tr[i]["crop"]) for i, f in zip(picks, flips)]
    out, idv = net(toks(ims, True)); y = torch.tensor(np.stack([targets(tr[i], f) for i, f in zip(picks, flips)]), device=dev)
    l_hd = (1 - F.cosine_similarity(out[:, :2], y[:, :2])).mean(); l_sc = F.smooth_l1_loss(out[:, 2], y[:, 2], beta=0.05)*10
    l_hl = F.smooth_l1_loss(out[:, 3], y[:, 3]); l_el = F.smooth_l1_loss(out[:, 4], y[:, 4]); l_tw = (1 - F.cosine_similarity(out[:, 5:7], y[:, 5:7])).mean()
    S = idv[0::2] @ idv[1::2].T/0.1; l_id = F.cross_entropy(S, torch.arange(len(S), device=dev))      # each crop must find its own boat among the batch
    loss = l_hd + l_sc + l_hl + l_el + l_tw + 0.5*l_id; opt.zero_grad(); loss.backward(); opt.step()
m.eval(); net.eval(); O, I = [], []
with torch.no_grad():
    for i in range(0, len(te), 48):
        o, iv = net(toks([crop(r["seq"], r["crop"]) for r in te[i:i + 48]], False)); O.append(o.cpu().numpy()); I.append(iv.cpu().numpy())
O, I = np.concatenate(O), np.concatenate(I); Y = np.stack([targets(r, False) for r in te])
hd = np.degrees(np.arccos(np.clip((O[:, :2]/np.linalg.norm(O[:, :2], axis=1, keepdims=True)*Y[:, :2]).sum(1), -1, 1)))
tw = np.degrees(np.abs(np.angle(np.exp(1j*(np.arctan2(O[:, 5], O[:, 6]) - np.arctan2(Y[:, 5], Y[:, 6]))))))
idok = []
for i, r in enumerate(te):
    cand = [j for j, q in enumerate(te) if q["seq"] == r["seq"] and abs(q["t"] - r["t"]) >= 2]
    if cand: j = cand[int(np.argmax(I[cand] @ I[i]))]; idok.append(te[j]["track"] == r["track"])
print(f"FT_BLOCKS={FTB}: held-out | heading median {np.median(hd):.1f} deg (within 45: {np.mean(hd < 45):.2f}) | mast length {np.median(np.abs(np.exp(O[:, 2] - Y[:, 2]) - 1))*100:.1f}% | heel {np.median(np.abs(O[:, 3] - Y[:, 3]))*10:.1f} deg | "
      f"viewing elevation {np.median(np.abs(O[:, 4] - Y[:, 4]))*10:.1f} deg | heading vs wind {np.median(tw):.0f} deg | identity NN same boat {np.mean(idok):.2f}", flush=True)
torch.save(dict(head=net.state_dict(), dino=m.state_dict() if FTB else None), f"{N}/dino_geo_ft{FTB}.pt")
