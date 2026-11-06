"""Per-token 3D surface coordinates from the corrected FJ fits (pin_fj_final.pkl; hull IoU >= 0.5, sail IoU >= 0.7):
for each crop224 token centre, the nearest VISIBLE projected model point (depth-ordered parts) within 5 px gives
(part, x, y, z) in metres -- hull/jib in the cfj mesh frame, main in the measured-sail frame (layout x UNIT).
Writes geo3d.npz: crops, part (n, 32*32) int8 (-1 none, 1 hull, 2 main, 3 jib), xyz (n, 1024, 3) float16."""
import sys, pickle, numpy as np, cv2
sys.argv = ["x", "--cls", "0", "--anchor", "tack_up1ft", "--layout", "../harvest_run/main_layout_v2_cls0_lufw.npz", "--out", "/dev/null", "--limit", "1"]
src = open("pin_main_fit.py").read(); exec(compile(src[:src.index("BMk = np.load")] + "\n" + src[src.index("Vcache = {}"):src.index("FS = pickle.load")], "pin_head", "exec"))
BMk = np.load(f"{H}/crops224_masks_dec.npy", mmap_mode="r")
res = [r for r in pickle.load(open(f"{H}/pin_fj_final.pkl", "rb")) if r["hull_iou"] >= 0.5 and r["sail_iou"] >= 0.7]
V0m = mesh_V(0.0); hullV, jibV = V0m[hlo:hhi], V0m[jlo:jhi]
c_ = (np.arange(32) + 0.5)*7.0; gy, gx = np.meshgrid(c_, c_, indexing="ij"); TC = np.stack([gx.ravel(), gy.ravel()], 1)
out_c, out_p, out_x = [], [], []
for r in res:
    f_, c = r["f"], r["c"]; TILT[f_] = r.get("tilt", 0.0); ZC[f_] = r.get("zc", 1); KCH[f_] = r.get("kch", 1.0)
    Vl = to_layout(Vt_(0.0), r["psi"], 0.0); P2 = proj(f_, Vl); Sm = S_of(f_); Pm = proj(f_, Sm)
    R3 = cam(f_); flv = np.array([1, -1 if flip[f_] else 1, 1]); dep = lambda P: (R3 @ (P*flv).T)[2]
    pts = [(1, P2[hlo:hhi], dep(Vl[hlo:hhi]), hullV), (2, Pm, dep(Sm), Sm*UNIT), (3, P2[jlo:jhi], dep(Vl[jlo:jhi]), jibV)]
    masks = {k: fill(p2) for k, p2, _, _ in pts}; dmean = {k: float(np.mean(d)) for k, _, d, _ in pts}
    boat = np.unpackbits(BMk[c])[:R*R].reshape(R, R).astype(bool)
    part = np.full(1024, -1, np.int8); xyz = np.zeros((1024, 3), np.float16); taken = np.zeros((R, R), bool)
    for k in sorted(masks, key=lambda k: dmean[k]):                                  # nearest part first: occlusion
        vis = masks[k] & ~taken & boat; taken |= masks[k]
        p2 = [p for p in pts if p[0] == k][0]; P_, X_ = p2[1], p2[3]
        ti = np.nonzero(vis[TC[:, 1].astype(int), TC[:, 0].astype(int)] & (part < 0))[0]
        if len(ti) == 0: continue
        d = np.linalg.norm(TC[ti, None, :] - P_[None, :, :], axis=2); j = d.argmin(1); okk = d[np.arange(len(ti)), j] < 5.0
        part[ti[okk]] = k; xyz[ti[okk]] = X_[j[okk]]
    if (part > 0).sum() >= 20: out_c.append(c); out_p.append(part); out_x.append(xyz)
P = np.array(out_p); np.savez_compressed(f"{H}/geo3d.npz", crops=np.array(out_c), part=P, xyz=np.array(out_x))
print(f"{len(out_c)} FJ views with per-token 3D coordinates; tokens per view: hull {np.mean((P == 1).sum(1)):.0f}, main {np.mean((P == 2).sum(1)):.0f}, jib {np.mean((P == 3).sum(1)):.0f}")
