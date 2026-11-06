"""Retrain the DINO heading head with DISCOVERED labels (buoy-anchored solves, gated) and compare, on the user's 43 picks
(5 folds by boat group: no model sees labels from the boat group it is scored on), against approved-only and approved+user.
usage: heading_discovered.py LABELS.pkl [LABELS2.pkl ...]"""
import sys, os, json, glob, pickle, numpy as np, torch, torch.nn.functional as F
LABF = sys.argv[1:]; sys.argv = sys.argv[:1]; FTB = int(os.environ.get("FT_BLOCKS", "0")); CONFIGS = os.environ.get("CONFIGS", "approved,approved+user,approved+discovered,approved+discovered+user").split(",")
src = open("heading_probe.py").read(); exec(compile(src[:src.index("hd = Head().to(dev); opt")], "hp_setup", "exec"))
def ang_err(p, v): return np.degrees(np.arccos(np.clip((p*v).sum(1)/np.maximum(np.linalg.norm(p, axis=1), 1e-9), -1, 1)))
XR = np.load(f"{H}/crops224.npy", mmap_mode="r"); CACHE = {}
def crop(seq, c):
    if seq not in CACHE: CACHE[seq] = np.load(f"{seq}/crops224.npy", mmap_mode="r")
    return CACHE[seq][c]
SEQ0 = os.path.realpath(f"{W}/harvest_seq"); KR = pickle.load(open(f"{H}/crops224_keys.pkl", "rb")); MS = pickle.load(open(f"{SEQ0}/seq_meta.pkl", "rb"))
U = [json.loads(l) for l in open(f"{H}/heading_user_labels.jsonl") if l.strip()]; U = [l for l in U if l["verdict"] != "skip"]
ukey = lambda l: (SEQ0, l["crop"]) if l["src"] == "seq" else (H, l["crop"])
ugrp = [("seq", MS[l["crop"]]["track"]) if l["src"] == "seq" else ("run", KR[l["crop"]][0]) for l in U]; ug = sorted(set(ugrp))
r2 = np.random.default_rng(1); gfold = {g: i % 5 for i, g in enumerate(r2.permutation(len(ug)))}; ufold = np.array([gfold[ug.index(g)] for g in ugrp])
DL = [d for f in LABF for d in pickle.load(open(f, "rb")) if d["ok"]]
_tips = {}
def has_mast(d):                                                                      # SAM's 'sailboat' prompt also catches motorboats: require a visible masthead
    if d["seq"] not in _tips: _tips[d["seq"]] = np.load(f"{d['seq']}/crops224_tips.npy")
    return _tips[d["seq"]][d["crop"], 2] >= 0.6
n0 = len(DL); DL = [d for d in DL if has_mast(d)]; print(f"masthead gate: kept {len(DL)} of {n0} discovered labels")
for d in DL: d["seq"] = os.path.realpath(d["seq"]); d["grp"] = ("seq", d["track"]) if d["seq"] == SEQ0 else (d["seq"], d["track"])
print(f"{len(DL)} discovered labels from {len(set(d['seq'] for d in DL))} segments; {len(U)} user picks in {len(ug)} groups")
def cam_h(v, e=15): return (np.degrees(np.arctan2(v[0], -v[1]/np.sin(np.radians(e)))) + 180) % 360 - 180
import copy
BASE_SD = copy.deepcopy(m.state_dict())
def tokens_ft(bgr):                                                                   # frozen early blocks, last FTB blocks trainable
    x = np.stack([cv2.resize(np.ascontiguousarray(b), (224, 224), interpolation=cv2.INTER_CUBIC) for b in bgr])
    t = torch.from_numpy(np.ascontiguousarray(x[..., ::-1])).to(dev).permute(0, 3, 1, 2).float()/255.0
    with torch.no_grad():
        z = m.prepare_tokens_with_masks((t - mean)/std)
        for blk in m.blocks[:-FTB]: z = blk(z)
    for blk in m.blocks[-FTB:]: z = blk(z)
    z = m.norm(z)[:, 1:]; return z.transpose(1, 2).reshape(len(bgr), 384, 16, 16)
def train(items, ep=15):
    m.load_state_dict(BASE_SD); m.eval()
    net = Head().to(dev); net.load_state_dict(torch.load(f"{H}/heading_probe.pt")); groups = [{"params": net.parameters(), "lr": 3e-4}]
    if FTB and ep:
        for blk in m.blocks[-FTB:]: blk.train()
        groups.append({"params": [q for blk in m.blocks[-FTB:] for q in blk.parameters()] + list(m.norm.parameters()), "lr": 1e-5})
    opt = torch.optim.AdamW(groups, weight_decay=0.05); net.train()
    for e in range(ep):
        perm = rng.permutation(len(items))
        for b in range(0, len(perm), 32):
            ims, ys = [], []
            for j in perm[b:b + 32]:
                im, v = items[j]; im, v = jitter(im, v); ims.append(im); ys.append(v)
            p, _ = net(tokens_ft(ims) if FTB else tokens(ims)); y = torch.tensor(np.array(ys), dtype=torch.float32, device=dev)
            loss = (1 - F.cosine_similarity(p, y)).mean() + 0.1*((p.norm(dim=1) - 1)**2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return net.eval()
def run(net, ims):
    with torch.no_grad(): return np.concatenate([net(tokens(ims[b:b + 64]))[0].cpu().numpy() for b in range(0, len(ims), 64)])
truth = np.array([l["cam"] if "cam" in l else cam_h([l["dx"], l["dy"]]) for l in U]); elv = np.array([l.get("elev", 15) for l in U])
uim = [crop(*ukey(l)) for l in U]
appr = [(IMG[i], lab[i]) for i in tr]
res = {}
src_ = np.array([l["src"] for l in U])
for nm in CONFIGS:
    err = np.zeros(len(U)); bsl = []
    for f in range(5):
        te_i = np.nonzero(ufold == f)[0]; held = {ugrp[i] for i in te_i}; held_keys = {ukey(U[i]) for i in te_i}
        items = list(appr)*2
        if "user" in nm: items += [(uim[i], np.array([U[i]["dx"], U[i]["dy"]])/np.hypot(U[i]["dx"], U[i]["dy"])) for i in np.nonzero(ufold != f)[0]]*3
        if "discovered" in nm: items += [(crop(d["seq"], d["crop"]), np.array([d["dx"], d["dy"]])) for d in DL if d["grp"] not in held and (d["seq"], d["crop"]) not in held_keys]
        net = train(items) if nm != "approved" else train(items, ep=0)
        p = run(net, [uim[i] for i in te_i])
        for j, i in enumerate(te_i): err[i] = abs((cam_h(p[j], elv[i]) - truth[i] + 180) % 360 - 180)
        pa = run(net, [IMG[i] for i in te]); bsl.append(np.mean(np.sign(pa[:, 0]) == np.sign(lab[te, 0])))
    res[nm] = err
    aw = np.abs(truth) < 60
    rr = src_ == "run"
    print(f"{nm + (f' [DINO last {FTB} blocks tuned]' if FTB else ''):26s} user picks within 45: all {np.mean(err < 45):.2f} | away {np.mean(err[aw] < 45):.2f} (n {aw.sum()}) | side/toward {np.mean(err[~aw] < 45):.2f} | main-harvest picks {np.mean(err[rr] < 45):.2f} (n {rr.sum()}), this-clip picks {np.mean(err[~rr] < 45):.2f}; median {np.median(err):.0f} deg; approved held-out bow side {np.mean(bsl):.3f}", flush=True)
