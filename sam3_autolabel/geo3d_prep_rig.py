"""Region labels from ALL rig-check good fits (pin_main_fit 'good': mast <= 6 px, >= 3 forestay kps within 8 px, bow or
stern region within 12 px) instead of the top-80-per-heading-bin IoU pick. Same held-out segments as geo3d_bal (seed 7
over pin_fj_final's segments), same token labelling (depth-ordered visible model points within 5 px, inside the decoder
mask), tight water (outside the decoder mask grown 2 px), and the SAME 32 mesh regions (region_centroids.npz) so the
old and new label sets are comparable. usage: geo3d_prep_rig.py FITS.pkl OUT_NAME"""
import sys, pickle, numpy as np, cv2
FITS, OUTN = sys.argv[1], sys.argv[2]; MODE = sys.argv[3] if len(sys.argv) > 3 else "good"
sys.argv = ["x", "--cls", "0", "--anchor", "tack_up1ft", "--layout", __import__("os").environ.get("LAYOUT", "../harvest_run/main_layout_v2_cls0_lufw.npz"), "--out", "/dev/null", "--limit", "1"]
src = open("pin_main_fit.py").read(); exec(compile(src[:src.index("BMk = np.load")] + "\n" + src[src.index("Vcache = {}"):src.index("FS = pickle.load")], "pin_head", "exec"))
BMk = np.load(f"{H}/crops224_masks_dec.npy", mmap_mode="r"); SEG = np.load(f"{H}/crops224_segment.npy")
old = pickle.load(open(f"{H}/pin_fj_final.pkl", "rb")); segs = sorted({int(SEG[r["c"]]) for r in old})
hold = set(np.random.default_rng(7).choice(segs, int(0.2*len(segs)), replace=False).tolist())
hold |= {int(SEG[int(c)]) for c in np.load(f"{H}/geo3d_bal_heldout.npz")["crops"]}
fits = pickle.load(open(FITS, "rb"))
sel_ = (lambda r: r.get("good")) if MODE == "good" else (lambda r: r["hull_iou"] >= 0.5 and r["sail_iou"] >= 0.7)
good = [r for r in fits if sel_(r) and int(SEG[r["c"]]) not in hold]
binof = lambda r: int((r["yaw"] % 360)//30)
print(f"{len(fits)} fits; selection {MODE}: {len(good)} off the held-out segments")
print("heading bins (30 deg): " + "  ".join(f"{b*30}:{sum(binof(r) == b for r in good)}" for b in range(12)))
RCn = np.load(f"{H}/region_centroids.npz"); cent = {1: RCn["hull"], 2: RCn["main"], 3: RCn["jib"]}; OFF = {1: 1, 2: 9, 3: 25}
V0m = mesh_V(0.0); hullV, jibV = V0m[hlo:hhi], V0m[jlo:jhi]
c_ = (np.arange(32) + 0.5)*7.0; gy, gx = np.meshgrid(c_, c_, indexing="ij"); TC = np.stack([gx.ravel(), gy.ravel()], 1); TI = TC.astype(int)
out_c, out_p, out_x, out_b, out_r = [], [], [], [], []
for r in good:
    f_, c = r["f"], r["c"]; TILT[f_] = r.get("tilt", 0.0); ZC[f_] = r.get("zc", 1); KCH[f_] = r.get("kch", 1.0); JC[f_] = r.get("jc", 0.0)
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
    grown = cv2.dilate(boat.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; part[(part < 0) & ~grown[TI[:, 1], TI[:, 0]]] = 0
    if (part > 0).sum() < 20: continue
    reg = np.full(1024, -1, np.int16); reg[part == 0] = 0
    for k in (1, 2, 3):
        s = part == k
        if s.any(): reg[s] = OFF[k] + np.linalg.norm(xyz[s][:, None].astype(np.float32) - cent[k][None], axis=-1).argmin(1)
    out_c.append(c); out_p.append(part); out_x.append(xyz); out_b.append(binof(r)); out_r.append(reg)
P = np.array(out_p); np.savez_compressed(f"{H}/{OUTN}.npz", crops=np.array(out_c), part=P, xyz=np.array(out_x), bin=np.array(out_b), reg=np.array(out_r))
print(f"{OUTN}: {len(out_c)} views from {len({int(SEG[q]) for q in out_c})} segments (old set: 360 views, 186 segments); tokens/view water {np.mean((P == 0).sum(1)):.0f} hull {np.mean((P == 1).sum(1)):.0f} main {np.mean((P == 2).sum(1)):.0f} jib {np.mean((P == 3).sum(1)):.0f}")
