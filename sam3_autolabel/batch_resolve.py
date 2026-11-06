"""Re-solve many windows with the full pipeline and keep the confident ones.

Selection uses AGREEMENT between two independent estimators: the silhouette
objective picks an orientation, the CNN picks one from its own
correspondences, and only boats where they AGREE are offered for approval.
Agreement is a meaningful filter precisely because the two see different
evidence -- the silhouette sees an outline, the CNN sees where each pixel
sits on the boat -- so concurrence is unlikely to be a shared mistake.

Everything is binned by heading so the next training round is balanced by
construction, which is what made the current CNN work at all.
"""
from __future__ import annotations

import argparse, glob, json, pickle, time

import cv2
import numpy as np
import torch

import part_seg as PS, mask_keypoints as MK, seed_pose as SP
import fit_mesh_to_mask as FM, build_boat_mesh as BM
from csm_data import denormalise
from csm_infer import affine_camera, bow_dir
from csm_train import UNet, N_REGION


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--train-npz", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-windows", type=int, default=400)
    ap.add_argument("--min-px", type=int, default=1200)
    ap.add_argument("--per-window", type=int, default=6,
                    help="largest N boats per window. Diversity across the "
                         "race matters more than completeness within one "
                         "3-second window, where boats are near-duplicates "
                         "of each other anyway -- and the largest are the "
                         "ones worth training on.")
    a = ap.parse_args()

    d = np.load(a.train_npz, allow_pickle=True)
    tr = np.array(json.load(open(a.split))["train_idx"])
    cen = np.full((N_REGION, 3), np.nan, np.float32)
    for k in range(N_REGION):
        s = d["msk"][tr] & (d["reg"][tr] == k)
        if s.sum() >= 30:
            cen[k] = denormalise(d["tgt"][tr][s]).mean(0)
    ok = np.isfinite(cen).all(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = UNet().to(dev)
    net.load_state_dict(torch.load(a.model, map_location="cpu",
                                   weights_only=False)["model"])
    net.eval()
    _, _, _, K0, _ = BM.build()
    rng = np.random.default_rng(0)

    def fit_bow(p):
        ux, vy = FM.project_points(p, [K0["stern"], K0["bow"]])
        v = np.array([ux[1] - ux[0], vy[1] - vy[0]])
        return v / max(np.linalg.norm(v), 1e-9)

    files = sorted(glob.glob(a.shards + "/*.pkl"))[:a.max_windows]
    # Per-window shards and a done-set, so this is RESUMABLE. The previous
    # version accumulated everything in memory and wrote once at the end --
    # a 2.5 hour job with a single write, on a machine that kills long
    # processes. One kill would have lost the lot.
    from pathlib import Path as _P
    odir = _P(a.out + ".parts"); odir.mkdir(parents=True, exist_ok=True)
    done = {q.stem for q in odir.glob("*.pkl")}
    out, t0, nseen, nskip_sail = [], time.time(), 0, 0
    for fi, f in enumerate(files):
        stem = _P(f).stem
        if stem in done:
            continue
        try:
            recs = pickle.load(open(f, "rb"))
        except Exception:
            continue
        wout = []
        recs = sorted(recs, key=lambda r: -int(
            np.unpackbits(r["boat"])[:int(np.prod(r["shape"]))].sum()))[:a.per_window]
        for rr in recs:
            shp = tuple(rr["shape"]); n = int(np.prod(shp))
            boat = np.unpackbits(rr["boat"])[:n].reshape(shp).astype(bool)
            if boat.sum() < a.min_px:
                continue
            nseen += 1
            ign = np.unpackbits(rr["ign"])[:n].reshape(shp).astype(bool)
            hull = rr["hull_u8"].astype(np.float32) / 255.
            sail = rr["sail_u8"].astype(np.float32) / 255.
            issail, frac = FM.is_sailboat(boat, sail)
            if not issail:
                nskip_sail += 1
                continue
            seg = PS.segment_boat(boat, hull, sail, None)
            oh, os_ = (seg["label"] == 0), (seg["label"] == 1)
            if oh.sum() < 60 or os_.sum() < 60:
                continue
            kp = MK.keypoints(boat)
            if kp is None:
                continue
            p0 = SP.seed(kp)
            if p0 is None:
                continue
            im = cv2.imdecode(np.frombuffer(rr["jpg"], np.uint8), cv2.IMREAD_COLOR)
            ys, xs = np.nonzero(boat)
            cy_, cx_ = (ys.min()+ys.max())/2, (xs.min()+xs.max())/2
            half = max(ys.max()-ys.min(), xs.max()-xs.min()) * 0.62
            a0, a1, b0, b1 = int(cy_-half), int(cy_+half), int(cx_-half), int(cx_+half)
            pad = np.zeros((a1-a0, b1-b0, 3), np.uint8)
            sy0, sx0 = max(a0, 0), max(b0, 0)
            sy1, sx1 = min(a1, shp[0]), min(b1, shp[1])
            pad[sy0-a0:sy1-a0, sx0-b0:sx1-b0] = im[sy0:sy1, sx0:sx1]
            crop = cv2.cvtColor(cv2.resize(pad, (128, 128), interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(crop.astype(np.float32)/255.)[None].permute(0,3,1,2).to(dev)
            with torch.no_grad():
                pc, pf, prl = net(x)
            fg = torch.sigmoid(pf)[0].cpu().numpy() > 0.5
            if fg.sum() < 60:
                continue
            canon = denormalise(pc[0].permute(1,2,0).cpu().numpy())
            lab = prl[0].argmax(0).cpu().numpy()
            P3, P2 = [], []
            for k in range(N_REGION):
                if not ok[k]:
                    continue
                s = fg & (lab == k)
                if s.sum() < 25:
                    continue
                yy, xx = np.nonzero(s)
                P3.append(cen[k]); P2.append([xx.mean(), yy.mean()])
            if len(P3) < 4:
                continue
            R_, s_, _ = affine_camera(np.array(P3), np.array(P2))
            cbow = bow_dir(R_, s_)
            yy, xx = np.nonzero(fg)
            k2 = rng.permutation(len(yy))[:120]
            cnn = (canon[yy[k2], xx[k2]],
                   np.stack([b0 + xx[k2]*(b1-b0)/128., a0 + yy[k2]*(a1-a0)/128.], -1).astype(float))
            cands = []
            for dy in (0.0, np.pi):
                q = p0.copy(); q[0] += dy
                p, sc = FM.fit_seeded(boat, q, obs_hull=oh, obs_sail=os_,
                                      obs_any=boat, ignore=ign, cnn_pts=cnn)
                cands.append((p, sc))
            by_obj, obj_sc = max(cands, key=lambda t: t[1])
            agree = float(fit_bow(by_obj) @ cbow) > 0        # the two estimators concur
            p = by_obj if agree else max(
                [c for c in cands if float(fit_bow(c[0]) @ cbow) > 0] or cands,
                key=lambda t: t[1])[0]
            pr = FM.silhouette_parts(p, shp, exact=True, split=True)
            cov = float((boat & (pr["hull"] | pr["sail"])).sum()) / max(int(boat.sum()), 1)
            bw = fit_bow(p)
            wout.append(dict(win=rr["win"], frame=rr["frame"], obj=rr["obj"], t=rr["t"],
                            box=rr["box"], jpg=rr["jpg"], boat=rr["boat"], ign=rr["ign"],
                            shape=rr["shape"], p=p.astype(np.float32), score=float(obj_sc),
                            agree=bool(agree), cover=float(cov),
                            hull_iou=float(FM.iou(pr["hull"], oh, ign)),
                            sail_iou=float(FM.iou(pr["sail"], os_, ign)),
                            sail_frac=float(frac),
                            bow_deg=float(np.degrees(np.arctan2(bw[1], bw[0])) % 360),
                            near_heldout=bool(rr["near_heldout"])))
        pickle.dump(wout, open(odir / f"{stem}.pkl", "wb"))
        out.extend(wout)
        if (fi+1) % 10 == 0:
            ag = sum(o["agree"] for o in out)
            print(f"  {fi+1}/{len(files)} windows  {len(out)} solved  "
                  f"agree {ag} ({100*ag/max(len(out),1):.0f}%)  "
                  f"{(time.time()-t0)/60:.1f} min", flush=True)
    allout = []
    for q in sorted(odir.glob("*.pkl")):
        try: allout.extend(pickle.load(open(q, "rb")))
        except Exception: pass
    out = allout
    pickle.dump(out, open(a.out, "wb"))
    ag = np.array([o["agree"] for o in out]) if out else np.array([False])
    print(f"\n{nseen} boats seen, {nskip_sail} rejected as not-a-sailboat, {len(out)} solved")
    print(f"objective and CNN agree on orientation: {int(ag.sum())}/{len(ag)} "
          f"= {100*ag.mean():.0f}%")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
