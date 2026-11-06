"""Learn headings as we go: the smoothed heading (= direction of travel) of every tracked boat-frame becomes a label for the
DINO heading head, together with the approved fits (mirror flips keep left/right balanced). CROSS-FITTED by track: crops of
fold A get predictions from a head trained on fold B's motion labels (+ approved), and vice versa, so no crop is labelled
by a model that saw its own boat. Guard: the approved held-out bow-side score.
usage: heading_learn.py OBS.pkl TRACK_PREFIX OUT_OBS.pkl"""
import sys, os, pickle, numpy as np, torch, torch.nn.functional as F
OBS_IN, TRK, OBS_OUT = sys.argv[1], sys.argv[2], sys.argv[3]
src = open("heading_probe.py").read(); exec(compile(src[:src.index("hd = Head().to(dev); opt")], "hp_setup", "exec"))
def ang_err(p, v): return np.degrees(np.arccos(np.clip((p*v).sum(1)/np.maximum(np.linalg.norm(p, axis=1), 1e-9), -1, 1)))
meta = pickle.load(open(f"{HS}/seq_meta.pkl", "rb")); R = pickle.load(open(OBS_IN, "rb")); hp = pickle.load(open(f"{TRK}_heading_prior.pkl", "rb"))
X = np.load(f"{HS}/crops224.npy", mmap_mode="r"); SE = np.sin(np.radians(15.0))
cs = [r["c"] for r in R if r["c"] in hp]; ML = {}
for c in cs: g = hp[c]; v = np.array([g[0], -g[1]*SE]); ML[c] = v/np.linalg.norm(v)            # motion label as an image direction
trk = {c: meta[c]["track"] for c in cs}; long_ = sorted({t for t in trk.values() if sum(1 for q in trk.values() if q == t) >= 20})
fold = {t: i % 2 for i, t in enumerate(long_)}; fc = {c: fold.get(trk[c], (trk[c] % 2)) for c in cs}
print(f"motion labels for {len(cs)} crops; folds by track: A {[t for t in long_ if fold[t] == 0]}, B {[t for t in long_ if fold[t] == 1]}")
def predict(hd, imgs):
    out = []
    with torch.no_grad():
        for b in range(0, len(imgs), 64): out.append(hd(tokens(imgs[b:b + 64]))[0].cpu().numpy())
    return np.concatenate(out)
def score_clip(hd, cl):
    p = predict(hd, [X[c] for c in cl]); v = np.array([ML[c] for c in cl]); return np.median(ang_err(p, v)), np.mean(ang_err(p, v) < 30), p
def score_appr(hd):
    p = predict(hd, [IMG[i] for i in te]); return np.mean(np.sign(p[:, 0]) == np.sign(lab[te, 0])), np.median(ang_err(p, lab[te]))
newdir = {}
for f in (0, 1):
    tr_c = [c for c in cs if fc[c] != f]; te_c = [c for c in cs if fc[c] == f]
    hd = Head().to(dev); hd.load_state_dict(torch.load(f"{H}/heading_probe.pt")); hd.eval()
    e0, w0, _ = score_clip(hd, te_c); a0 = score_appr(hd)
    opt = torch.optim.AdamW(hd.parameters(), 3e-4, weight_decay=0.05); hd.train()
    items = [("a", i) for i in tr]*3 + [("m", c) for c in tr_c]                             # approved weighted x3 against ~400 motion labels
    for ep in range(15):
        perm = rng.permutation(len(items))
        for b in range(0, len(perm), 32):
            ims, ys = [], []
            for j in perm[b:b + 32]:
                kd, i = items[j]; im, v = (IMG[i], lab[i]) if kd == "a" else (X[i], ML[i]); im, v = jitter(im, v); ims.append(im); ys.append(v)
            p, _ = hd(tokens(ims)); y = torch.tensor(np.array(ys), dtype=torch.float32, device=dev)
            loss = (1 - F.cosine_similarity(p, y)).mean() + 0.1*((p.norm(dim=1) - 1)**2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    hd.eval(); e1, w1, p1 = score_clip(hd, te_c); a1 = score_appr(hd)
    print(f"fold {'AB'[f]} held out ({len(te_c)} crops, boats never trained on): DINO vs direction of travel median {e0:.1f} -> {e1:.1f} deg, within 30 {w0:.2f} -> {w1:.2f};  approved held-out bow side {a0[0]:.3f} -> {a1[0]:.3f} (angle {a0[1]:.1f} -> {a1[1]:.1f})", flush=True)
    for c, pv in zip(te_c, p1): newdir[c] = pv/max(np.linalg.norm(pv), 1e-9)
out = []
for r in R:
    r = dict(r)
    if r["c"] in newdir:
        v = newdir[r["c"]]; g = np.array([v[0], -v[1]/SE]); g /= np.linalg.norm(g); e = np.radians(15.0); r["fwd_cam"] = [float(g[0]), 0.0, float(g[1]/np.cos(e))]
    out.append(r)
pickle.dump(out, open(OBS_OUT, "wb")); print(f"wrote {OBS_OUT}: {len(newdir)} headings re-predicted (cross-fitted)")
