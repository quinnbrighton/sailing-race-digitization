"""Heading-balanced 3D pairing data from the corrected FJ fits (pin_fj_final.pkl), WITH water as background.
Per token: -1 unknown, 0 background (outside the boat mask grown by one token AND outside every projected part),
1 hull, 2 main, 3 jib (+ mesh-frame xyz in metres for parts; nearest visible model point within 5 px, depth-ordered).
Split by VERIFIED SEGMENT (crops224_segment.npy): ~20% of segments held out entirely (any fit with hull >= 0.4 and
sail >= 0.6); training keeps, per 30-deg heading bin, the best fits (hull >= 0.5, sail >= 0.7, top PER_BIN by
hull+sail IoU) from the remaining segments.
Writes geo3d_bal.npz (train: crops, part, xyz, bin) and geo3d_bal_heldout.npz."""
import sys, pickle, numpy as np, cv2
PER_BIN = int(sys.argv[1]) if len(sys.argv) > 1 else 80
sys.argv = ["x", "--cls", "0", "--anchor", "tack_up1ft", "--layout", "../harvest_run/main_layout_v2_cls0_lufw.npz", "--out", "/dev/null", "--limit", "1"]
src = open("pin_main_fit.py").read(); exec(compile(src[:src.index("BMk = np.load")] + "\n" + src[src.index("Vcache = {}"):src.index("FS = pickle.load")], "pin_head", "exec"))
BMk = np.load(f"{H}/crops224_masks_dec.npy", mmap_mode="r"); SEG = np.load(f"{H}/crops224_segment.npy")
allr = pickle.load(open(f"{H}/pin_fj_final.pkl", "rb"))
segs = sorted({int(SEG[r["c"]]) for r in allr}); rs = np.random.default_rng(7); hold = set(rs.choice(segs, int(0.2*len(segs)), replace=False).tolist())
binof = lambda r: int((r["yaw"] % 360)//30)
held = [r for r in allr if int(SEG[r["c"]]) in hold and r["hull_iou"] >= 0.4 and r["sail_iou"] >= 0.6]
cand = [r for r in allr if int(SEG[r["c"]]) not in hold and r["hull_iou"] >= 0.5 and r["sail_iou"] >= 0.7]
train = []
for b in range(12):
    rb = sorted([r for r in cand if binof(r) == b], key=lambda r: -(r["hull_iou"] + r["sail_iou"])); train += rb[:PER_BIN]
    print(f"  heading bin {b*30:3d}-{b*30+30:3d} deg: {len(rb):3d} good fits, kept {min(len(rb), PER_BIN)}")
V0m = mesh_V(0.0); hullV, jibV = V0m[hlo:hhi], V0m[jlo:jhi]
c_ = (np.arange(32) + 0.5)*7.0; gy, gx = np.meshgrid(c_, c_, indexing="ij"); TC = np.stack([gx.ravel(), gy.ravel()], 1); TI = TC.astype(int)
ker = np.ones((15, 15), np.uint8)
def build(res):
    out_c, out_p, out_x, out_b = [], [], [], []
    for r in res:
        f_, c = r["f"], r["c"]; TILT[f_] = r.get("tilt", 0.0); ZC[f_] = r.get("zc", 1); KCH[f_] = r.get("kch", 1.0)
        Vl = to_layout(Vt_(0.0), r["psi"], 0.0); P2 = proj(f_, Vl); Sm = S_of(f_); Pm = proj(f_, Sm)
        R3 = cam(f_); flv = np.array([1, -1 if flip[f_] else 1, 1]); dep = lambda P: (R3 @ (P*flv).T)[2]
        pts = [(1, P2[hlo:hhi], dep(Vl[hlo:hhi]), hullV), (2, Pm, dep(Sm), Sm*UNIT), (3, P2[jlo:jhi], dep(Vl[jlo:jhi]), jibV)]
        masks = {k: fill(p2) for k, p2, _, _ in pts}; dmean = {k: float(np.mean(d)) for k, _, d, _ in pts}
        boat = np.unpackbits(BMk[c])[:R*R].reshape(R, R).astype(bool)
        part = np.full(1024, -1, np.int8); xyz = np.zeros((1024, 3), np.float16); taken = np.zeros((R, R), bool)
        for k in sorted(masks, key=lambda k: dmean[k]):
            vis = masks[k] & ~taken & boat; taken |= masks[k]
            p2 = [p for p in pts if p[0] == k][0]; P_, X_ = p2[1], p2[3]
            ti = np.nonzero(vis[TI[:, 1], TI[:, 0]] & (part < 0))[0]
            if len(ti) == 0: continue
            d = np.linalg.norm(TC[ti, None, :] - P_[None, :, :], axis=2); j = d.argmin(1); okk = d[np.arange(len(ti)), j] < 5.0
            part[ti[okk]] = k; xyz[ti[okk]] = X_[j[okk]]
        anyb = cv2.dilate((boat | taken).astype(np.uint8), ker) > 0          # one token of margin around boat and model
        bg = ~anyb[TI[:, 1], TI[:, 0]]; part[bg & (part < 0)] = 0
        if (part > 0).sum() >= 20: out_c.append(c); out_p.append(part); out_x.append(xyz); out_b.append(binof(r))
    return np.array(out_c), np.array(out_p), np.array(out_x), np.array(out_b)
for nm, res in (("geo3d_bal", train), ("geo3d_bal_heldout", held)):
    c, p, x, b = build(res); np.savez_compressed(f"{H}/{nm}.npz", crops=c, part=p, xyz=x, bin=b)
    print(f"{nm}: {len(c)} views from {len({int(SEG[q]) for q in c})} segments; tokens per view: background {np.mean((p == 0).sum(1)):.0f}, hull {np.mean((p == 1).sum(1)):.0f}, main {np.mean((p == 2).sum(1)):.0f}, jib {np.mean((p == 3).sum(1)):.0f}; heading bins used {len(set(b.tolist()))}")
print("train/held-out segments overlap:", len({int(SEG[q]) for q in np.load(f'{H}/geo3d_bal.npz')['crops']} & {int(SEG[q]) for q in np.load(f'{H}/geo3d_bal_heldout.npz')['crops']}))
